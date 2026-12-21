//! Per-request router-v2 routing for `serve` (spec §9.4).
//!
//! A file with a router policy (bit ROUTER_V2) decides every request on its
//! LAST user message with the backbone-gated rule. The backbone lane is the
//! server's ordinary slot pool; each routed skill gets its own lane — a
//! [`PipelinePool`] of pipelines loaded WITH that skill
//! (`Pipeline::from_model_with_skill`), created on first use and then kept.
//! Nothing ever calls `set_active_skill`: switching the overlay of a slot
//! would invalidate its sequence state, while separate lanes each keep their
//! own KV / ring / recurrent state and their own `kv_prefix` reuse.
//!
//! φ is computed on a DEDICATED backbone pipeline: the φ prefill resets
//! the sequence state of the pipeline it runs on, and doing that on a
//! generation slot would throw away its conversation prefix.

use crate::PipelinePool;
use cortiq_core::CmfModel;
use cortiq_engine::chat_memory::ChatMemory;
use cortiq_engine::{Pipeline, ProbePrefix};
use cortiq_engine::lookup::{self, LookupMode, LookupOutcome, LookupTable, LookupTables};
use cortiq_engine::router::{self, RouteDecision, RouteOptions, RouteTarget};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Builds a generation pipeline with a skill overlaid (the server applies
/// its own `--o1` / multi-GPU plan here).
pub type LaneFactory = Box<dyn Fn(&str) -> Result<Pipeline, String> + Send + Sync>;

pub struct SkillRouter {
    model: Arc<CmfModel>,
    probe: Mutex<Pipeline>,
    lanes: Mutex<BTreeMap<String, Arc<PipelinePool>>>,
    factory: LaneFactory,
    opts: RouteOptions,
    /// The file's `lookup` records (spec §9.5.2), opened on first use. A
    /// lookup target never gets a lane: the table answers, or the
    /// backbone slots run (with the card prepended in `context` mode).
    lookups: LookupTables,
    lookup_mode: LookupMode,
    /// The file's cards and, with `CMF_FIELD_PROJECT`, its table memory. The
    /// model is immutable while it is served.
    memory: Option<ChatMemory>,
    /// Report what a routed request asks its skill for (`--request-kinds`).
    request_kinds: bool,
}

impl SkillRouter {
    /// `probe` must be a plain backbone pipeline of `model` that serves
    /// nothing else.
    pub fn new(
        model: Arc<CmfModel>,
        probe: Pipeline,
        factory: LaneFactory,
        include_quarantine: bool,
    ) -> Self {
        let mut probe = probe;
        // The probe's layers 0..=phi.layer are the lane's too: keep them
        // for `decide_framed_system_prefix`.
        probe.set_probe_keep(true);
        Self {
            lookups: LookupTables::new(model.clone()),
            model,
            probe: Mutex::new(probe),
            lanes: Mutex::new(BTreeMap::new()),
            factory,
            opts: RouteOptions { include_quarantine },
            lookup_mode: LookupMode::default(),
            memory: None,
            request_kinds: false,
        }
    }

    /// Report in `x_cortiq_route.request` what a request asks the chosen skill
    /// for, when the skill carries the topologies
    /// ([`cortiq_core::knowledge::RequestKinds`]). One more φ walk over the
    /// last user message; the answer itself does not change.
    pub fn with_request_kinds(mut self, on: bool) -> Self {
        self.request_kinds = on;
        self
    }

    /// Ids of the skills that carry request kinds.
    pub fn request_kind_skills(&self) -> Vec<String> {
        self.model.header.skills.iter().filter(|s| s.requests.is_some()).map(|s| s.id.clone()).collect()
    }

    fn read_request(&self, d: &mut RouteDecision, user_text: &str) {
        if let Some(id) = d.skill().filter(|_| self.request_kinds).map(str::to_string) {
            let mut probe = self.probe.lock().unwrap_or_else(|e| e.into_inner());
            d.request = router::request_kind(&self.model, &mut probe, &id, user_text);
        }
    }

    /// What a request routed to a lookup record does (`--lookup-mode`,
    /// `CMF_LOOKUP_MODE`; default `answer`).
    pub fn with_lookup_mode(mut self, mode: LookupMode) -> Self {
        self.lookup_mode = mode;
        self
    }

    /// Validate portable cards once, never on individual HTTP requests.
    pub fn with_portable_memory(mut self) -> Result<Self, String> {
        if self.lookup_mode == LookupMode::Answer {
            self.memory = ChatMemory::open(&self.model)
                .map_err(|e| format!("invalid portable memory: {e}"))?;
            if self.memory.is_some() && !self.model.verify().is_empty() {
                return Err("portable CMF integrity check failed".into());
            }
        }
        if let Ok(project) = std::env::var("CMF_FIELD_PROJECT") {
            let Some(memory) = &mut self.memory else {
                return Err("CMF_FIELD_PROJECT requires portable memory in answer mode".into());
            };
            let mut p = self.probe.lock().map_err(|_| "field unavailable")?;
            memory.set_project(&mut p, Some(&project)).map_err(|e| e.to_string())?;
            if !memory.book().has_project(&project) {
                return Err("unknown or empty CMF_FIELD_PROJECT".into());
            }
        }
        Ok(self)
    }

    /// The approved cards and tool proposals of the file.
    pub(crate) fn cards(&self) -> Option<&cortiq_engine::portable::Memory> {
        Some(self.memory.as_ref()?.cards())
    }

    pub(crate) fn field_project(&self) -> Option<&str> {
        self.memory.as_ref()?.project()
    }

    pub(crate) fn field_knows(&self, csv: &str) -> bool {
        self.memory.as_ref().is_some_and(|m| m.knows(csv))
    }

    /// Ask a table of the served project, or without one propose the call.
    pub(crate) fn field_request(&self, question: &str, table: Option<(Option<&str>, &str)>) -> anyhow::Result<Option<serde_json::Value>> {
        let Some(memory) = self.memory.as_ref().filter(|m| m.project().is_some()) else { return Ok(None) };
        let mut p = self.probe.lock().map_err(|_| anyhow::anyhow!("field unavailable"))?;
        match table {
            Some((topic, csv)) => memory.ask(&mut p, topic, question, csv).map(Some),
            None => memory.proposal(&mut p, question),
        }
    }

    pub fn lookup_mode(&self) -> LookupMode {
        self.lookup_mode
    }

    /// Does the file carry at least one lookup record? Then every routed
    /// request takes the lookup pre-pass ([`Self::decide_lookup`]).
    /// Open every lookup table now instead of on the first question that needs it.
    pub fn warm_lookups(&self) {
        for id in self.lookups.ids() {
            let _ = self.lookups.get(&id);
        }
    }

    /// The messages of a conversation the network reads
    /// ([`LookupTables::network_turns`]).
    pub(crate) fn network_turns(&self, messages: &[(&str, &str)]) -> Vec<bool> {
        self.lookups.network_turns(messages)
    }

    pub fn has_lookups(&self) -> bool {
        self.lookups.any()
    }

    /// Ids of the file's lookup records.
    pub fn lookup_ids(&self) -> Vec<String> {
        self.lookups.ids()
    }

    /// The table of lookup record `id` (opened on first use); `None` when
    /// `id` is not a lookup record.
    pub fn lookup_table(&self, id: &str) -> Result<Option<Arc<LookupTable>>, String> {
        self.lookups.get(id)
    }

    /// [`Self::decide_framed`], then the lookup step: a decision for a
    /// lookup record becomes its outcome (`lookup::resolve_lookup`) — no
    /// key in the message sends the request to the backbone unchanged.
    pub fn decide_lookup(
        &self,
        user_text: &str,
        frame: router::PromptFrame,
    ) -> Result<(RouteDecision, LookupOutcome), String> {
        self.decide_lookup_turns(&[user_text], frame)
    }

    /// [`Self::decide_lookup`] with conversation memory: `turns` are the
    /// user messages, the LAST one first — the routing decision (φ) is
    /// made on it alone — then the earlier ones back in time (the chat
    /// endpoint passes up to `lookup::MEMORY_TURNS`); the key comes from
    /// the most recent turn that holds one, the field and the language
    /// from the last (`lookup::resolve_lookup_gated`). The decision is the
    /// router's, so a `key_first` record may take a backbone decision on
    /// a STRONG key of the last message (never of an earlier turn) —
    /// `decided_by: "key_first"` in `x_cortiq_route`. Empty `turns` = the
    /// backbone, nothing looked up.
    pub fn decide_lookup_turns(
        &self,
        turns: &[&str],
        frame: router::PromptFrame,
    ) -> Result<(RouteDecision, LookupOutcome), String> {
        self.decide_lookup_turns_system(None, turns, frame).map(|(d, o, _)| (d, o))
    }

    /// [`Self::decide_lookup_turns`] with the request's system text: under
    /// `router.phi.system` the one decision of the request is made on the
    /// system turn and the last message, whatever records the file holds
    /// (a skill beside a lookup record still routes on the functions it is
    /// offered). The probe's prefix comes back for the chosen lane, as
    /// from [`Self::decide_framed_system_prefix`].
    pub fn decide_lookup_turns_system(
        &self,
        system: Option<&str>,
        turns: &[&str],
        frame: router::PromptFrame,
    ) -> Result<(RouteDecision, LookupOutcome, Option<ProbePrefix>), String> {
        let (d, prefix) = match turns.first() {
            Some(last) if self.reads_system() => self.decide_framed_system_prefix(system, last, frame),
            _ => {
                let mut probe = self.probe.lock().unwrap_or_else(|e| e.into_inner());
                let d = router::route_turns_keyed(&self.model, &mut probe, turns, self.opts);
                drop(probe);
                (router::enforce_prompt_contract(&self.model.header, d, frame, false).0, None)
            }
        };
        let gate = lookup::KeyFirstGate::new(self.opts, frame);
        let (mut d, outcome) = lookup::resolve_lookup_gated(&self.lookups, d, Some(gate), turns, self.lookup_mode)?;
        if d.request.is_none() {
            self.read_request(&mut d, turns.first().copied().unwrap_or(""));
        }
        Ok((d, outcome, prefix))
    }

    pub fn model(&self) -> &Arc<CmfModel> {
        &self.model
    }

    /// The decision for one user message (blocking: a φ prefill up to
    /// `router.phi.layer`). Concurrent requests serialize on the probe.
    pub fn decide(&self, user_text: &str) -> RouteDecision {
        let mut probe = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        router::route_request_keyed(&self.model, &mut probe, user_text, self.opts)
    }

    /// Does the router's φ read the leading system turn
    /// (`router.phi.system`)?
    pub fn reads_system(&self) -> bool {
        self.model.header.router.as_ref().is_some_and(|p| p.phi.system.is_some())
    }

    /// The lane of a skill target (blocking on first use: loads one
    /// pipeline with the skill overlaid). `None` for the backbone — the
    /// caller's own slot pool.
    pub fn lane(&self, target: &RouteTarget) -> Result<Option<Arc<PipelinePool>>, String> {
        let RouteTarget::Skill(id) = target else {
            return Ok(None);
        };
        // A lookup record has no lane: the backbone slots serve it (the
        // table never touches the network).
        if LookupTable::is_lookup(&self.model, id) {
            return Ok(None);
        }
        let mut lanes = self.lanes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = lanes.get(id) {
            return Ok(Some(pool.clone()));
        }
        let pipeline = (self.factory)(id).map_err(|e| format!("skill lane '{id}': {e}"))?;
        tracing::info!("route: skill lane '{id}' loaded (first request routed to it)");
        let pool = Arc::new(PipelinePool::new(vec![pipeline]));
        lanes.insert(id.clone(), pool.clone());
        Ok(Some(pool))
    }

    /// Skill lanes loaded so far (sorted ids).
    pub fn loaded_lanes(&self) -> Vec<String> {
        self.lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .cloned()
            .collect()
    }

    /// Skills the decision can pick (auto-routable, or any non-retired
    /// class with the debug flag) — the engine's own rule.
    pub fn routable_skills(&self) -> Vec<String> {
        router::routable_skills(&self.model.header, self.opts)
            .into_iter()
            .map(|s| s.id.clone())
            .collect()
    }

    /// The decision for one request with its prompt frame: [`Self::decide`]
    /// on `user_text`, then the chosen skill's prompt contract against the
    /// `frame` the lane will generate with (`serve` never re-renders: a
    /// skill whose contract the frame does not satisfy runs the backbone).
    pub fn decide_framed(&self, user_text: &str, frame: router::PromptFrame) -> RouteDecision {
        let d = self.decide(user_text);
        router::enforce_prompt_contract(&self.model.header, d, frame, false).0
    }

    /// [`Self::decide_framed`] with the request's system text: a policy with
    /// `router.phi.system` computes φ on it and the user message (a tool
    /// list in the system turn is what a tool-calling task routes on).
    pub fn decide_framed_system(
        &self,
        system: Option<&str>,
        user_text: &str,
        frame: router::PromptFrame,
    ) -> RouteDecision {
        self.decide_framed_system_prefix(system, user_text, frame).0
    }

    /// [`Self::decide_framed_system`] and the probe's prefix (layers
    /// `0..=phi.layer` of the φ input, which a cmf-im-v1 prompt starts
    /// with) when the chosen lane shares those layers: the lane adopts it
    /// (`Pipeline::adopt_probe_prefix`) and prefills only the layers above
    /// φ, instead of the whole prompt again. `None` after a device-graph
    /// probe, or when the lane's record reaches down to φ's layers.
    pub fn decide_framed_system_prefix(
        &self,
        system: Option<&str>,
        user_text: &str,
        frame: router::PromptFrame,
    ) -> (RouteDecision, Option<ProbePrefix>) {
        let (d, prefix) = {
            let mut probe = self.probe.lock().unwrap_or_else(|e| e.into_inner());
            let d = router::route_request_system(&self.model, &mut probe, system, user_text, self.opts);
            (d, probe.take_probe_prefix())
        };
        let mut d = router::enforce_prompt_contract(&self.model.header, d, frame, false).0;
        self.read_request(&mut d, user_text);
        let prefix = prefix.filter(|p| self.lane_shares_layers(&d.target, p.layer()));
        (d, prefix)
    }

    /// Do the lane of `target` and the backbone share layers `0..=layer`?
    /// The backbone (and a lookup record, which runs on the backbone slots)
    /// does; a skill lane when its record replaces only layers above it —
    /// what the spec requires of every routed record (§9.4).
    fn lane_shares_layers(&self, target: &RouteTarget, layer: usize) -> bool {
        match target {
            RouteTarget::Skill(id) if !LookupTable::is_lookup(&self.model, id) => self
                .model
                .header
                .skills
                .iter()
                .find(|s| &s.id == id)
                .is_some_and(|s| s.layers.iter().all(|&l| l > layer)),
            _ => true,
        }
    }
}

/// What a `/v1/completions` prompt routes on: `(system, user)` of a
/// prompt that is EXACTLY one cmf-im-v1 user turn + generation prompt, or
/// — when the router's φ reads the system turn (`reads_system`,
/// `router.phi.system`) — one system turn + one user turn + generation
/// prompt, the frame the chat route renders for the same request (its
/// frame then satisfies a cmf-im-v1 skill's contract and φ is the one the
/// router was calibrated on); anything else — raw text, a pre-rendered
/// history, a system turn the router does not read — has no single user
/// turn to route on and runs the backbone (R5/PHI-2: never a φ over a
/// whole transcript under one probe lock, never a skill on a prompt
/// outside its contract).
pub fn completions_route_text(prompt: &str, reads_system: bool) -> Option<(Option<String>, String)> {
    if let Some(q) = router::cmf_im_v1_single_user_turn(prompt) {
        return Some((None, q.to_string()));
    }
    let (s, q) = reads_system
        .then(|| router::cmf_im_v1_system_user_turn(prompt))
        .flatten()?;
    Some((Some(s.to_string()), q.to_string()))
}

/// Reason reported when a `/v1/completions` prompt is not routed.
pub const COMPLETIONS_NO_USER_TURN: &str =
    "completions: no user turn (the prompt is not exactly one cmf-im-v1 user turn, or a \
     system turn + one user turn under router.phi.system) — the backbone runs";

/// The text a chat request is routed on: the LAST `user` message.
pub fn last_user_text<'a>(
    messages: impl DoubleEndedIterator<Item = (&'a str, String)>,
) -> Option<String> {
    messages
        .rev()
        .find(|(role, _)| *role == "user")
        .map(|(_, text)| text)
}

/// The system text a chat request routes on under `router.phi.system`: the
/// FIRST message when it is a non-empty `system` turn (the system turn the
/// chat frame renders first), else none.
pub fn leading_system_text<'a>(
    mut messages: impl Iterator<Item = (&'a str, String)>,
) -> Option<String> {
    messages
        .next()
        .filter(|(role, text)| *role == "system" && !text.is_empty())
        .map(|(_, text)| text)
}

/// The system turn of a chat request that offers functions, as the file's
/// template writes it: a client sends the list in `tools`, not in a message,
/// and a tool-calling task routes on that list. A template that leaves the
/// list out (or is not cmf-im-v1) keeps the message's own text.
pub fn system_text_with_tools(
    tokenizer: &cortiq_engine::tokenizer::Tokenizer,
    leading: Option<String>,
    tools: &[serde_json::Value],
) -> Option<String> {
    let mut messages = Vec::with_capacity(2);
    if let Some(text) = &leading {
        messages.push(serde_json::json!({"role": "system", "content": text}));
    }
    messages.push(serde_json::json!({"role": "user", "content": "x"}));
    tokenizer
        .render_chat_json(&messages, Some(tools), None)
        .as_deref()
        .and_then(router::cmf_im_v1_system_user_turn)
        .map(|(system, _)| system.to_owned())
        .or(leading)
}

/// The last `max` `user` messages of a chat, the LAST one first (the
/// lookup pre-pass routes on `[0]` and remembers the key of an earlier
/// turn: `lookup::MEMORY_TURNS`).
pub fn recent_user_texts<'a>(
    messages: impl DoubleEndedIterator<Item = (&'a str, String)>,
    max: usize,
) -> Vec<String> {
    messages
        .rev()
        .filter(|(role, _)| *role == "user")
        .map(|(_, text)| text)
        .take(max)
        .collect()
}
