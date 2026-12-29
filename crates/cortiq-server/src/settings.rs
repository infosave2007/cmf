//! What a person changes on the Settings page of `cortiq serve`.
//!
//! [`Answers`] fill what a request leaves out and apply at once. [`Engine`]
//! is read when the model is loaded, so it applies with a restart: the page
//! sends it to `POST /v1/cortiq/restart`, the server closes and hands the new
//! [`Plan`] to whoever started it (`cortiq serve` starts itself again).
//!
//! Anyone on the network may read the page; only this computer may change
//! the server, unless it was started with `--allow-settings`.

use crate::AppState;
use crate::tuning::{Desk, Job};
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use tokio::sync::oneshot;

/// Values of the requests that name none. They go between the file's own
/// defaults and the request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Answers {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

impl Answers {
    /// The first value out of its range, as a sentence.
    fn fault(&self) -> Option<String> {
        let out = |name: &str, v: Option<f32>, lo: f32, hi: f32| {
            v.filter(|v| !(lo..=hi).contains(v)).map(|v| format!("{name}: {v} is not between {lo} and {hi}"))
        };
        out("temperature", self.temperature, 0.0, 2.0)
            .or_else(|| out("top_p", self.top_p, 0.01, 1.0))
            .or_else(|| out("repetition_penalty", self.repetition_penalty, 0.5, 2.0))
            .or_else(|| (self.max_tokens == Some(0)).then(|| "max_tokens: at least 1".into()))
    }

    /// An empty instruction is none.
    fn tidy(mut self) -> Self {
        self.system = self.system.filter(|s| !s.trim().is_empty());
        self
    }

    pub fn over(&self, mut c: cortiq_engine::SamplerConfig) -> cortiq_engine::SamplerConfig {
        c.temperature = self.temperature.unwrap_or(c.temperature);
        c.top_p = self.top_p.unwrap_or(c.top_p);
        c.top_k = self.top_k.unwrap_or(c.top_k);
        c.repetition_penalty = self.repetition_penalty.unwrap_or(c.repetition_penalty);
        c
    }
}

/// What the engine reads when a model is loaded. An absent value is the
/// engine's own choice.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Engine {
    /// Positions of the context window (`CMF_MAX_SEQ`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<usize>,
    /// `CMF_GPU`: cuda, wgpu or 0 (the processor).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    /// The ceiling on the card's memory (`CMF_GPU_VRAM_MB`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_mb: Option<u64>,
    /// Selected CUDA card ordinals (`CMF_CUDA_DEVICES`, e.g. `"0,1,2,3"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cards: Option<String>,
    /// Drafted tokens: dflash, mtp, lookup or off (`CMF_DFLASH`, `CMF_MTP`, `CMF_NC_SPEC`, `CMF_NC_MTP`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drafts: Option<String>,
    /// MTP draft tokens proposed per round (`CMF_NC_MTP_K`, 1..=7).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_depth: Option<usize>,
    /// Vision sidecar (`CMF_NEMOCHONK_VISION`): on or off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<String>,
    /// Requests answered at once (`CMF_SERVE_SLOTS`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slots: Option<usize>,
    /// Threads of the processor for one answer (`CMF_THREADS`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    /// O(1) attention (`--o1`): off, all, or the layers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention: Option<String>,
    /// The skill over every request (`--skill`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skill: Option<String>,
}

/// The start the page asks for.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub model: PathBuf,
    pub engine: Engine,
    /// Settings only tried out: they are not saved, and a server that falls
    /// over with them goes back to the ones before.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub trial: bool,
    /// The auto-tune this start belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tuning: Option<Box<Job>>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CardChoice {
    pub index: usize,
    pub name: String,
    pub memory_total_mb: u64,
}

/// What this start can offer for a value of [`Engine`]; an empty list hides
/// the field.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Choices {
    pub device: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cards: Vec<CardChoice>,
    pub drafts: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub draft_depth: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub vision: Vec<String>,
    pub attention: Vec<String>,
    pub skill: Vec<String>,
    /// The card's memory is counted, so a ceiling means something.
    pub memory: bool,
    /// Memory of the card, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_total_mb: Option<u64>,
    pub threads: usize,
}

/// The side that started the server: it keeps the values between starts.
pub trait Host: Send + Sync {
    /// Write the answers' values down for the next start of this model.
    fn save(&self, model: &Path, answers: &Answers) -> Result<(), String>;
    /// What was saved for a model, if anything.
    fn saved(&self, model: &Path) -> Option<Engine>;
    /// The start as a command line.
    fn command(&self, plan: &Plan) -> String;
    /// Write down the engine's settings the server runs with.
    fn keep(&self, _model: &Path, _engine: &Engine) -> Result<(), String> {
        Err("this server keeps no settings".into())
    }
    /// The settings that run are no trial any more: from now on a server that
    /// ends stays ended.
    fn settled(&self) {}
}

/// What the server runs and how to run it anew.
pub struct Control {
    pub plan: Plan,
    pub choices: Choices,
    /// Changes are accepted from other computers too.
    pub open: bool,
    /// Why the settings asked for were given up.
    pub trouble: Option<String>,
    pub host: Box<dyn Host>,
    /// From the program's start to the open port.
    pub load_ms: u64,
    restart: Mutex<Option<oneshot::Sender<Plan>>>,
}

impl Control {
    /// The receiver gets the plan the page asks for, once.
    pub fn new(plan: Plan, choices: Choices, host: Box<dyn Host>) -> (Self, oneshot::Receiver<Plan>) {
        let (tx, rx) = oneshot::channel();
        (Self { plan, choices, open: false, trouble: None, host, load_ms: 0, restart: Mutex::new(Some(tx)) }, rx)
    }

    /// Close the server for one that runs `plan`.
    pub(crate) fn again(&self, plan: Plan) -> Result<(), &'static str> {
        let tx = self.restart.lock().unwrap_or_else(|e| e.into_inner()).take().ok_or("the server is already restarting")?;
        tx.send(plan).map_err(|_| "the server is already closing")
    }

    /// The server is on its way to another start.
    pub(crate) fn closing(&self) -> bool {
        self.restart.lock().unwrap_or_else(|e| e.into_inner()).is_none()
    }
}

/// The settings of a running server; `Default` is one nobody can change.
pub struct Settings {
    answers: RwLock<Answers>,
    control: Option<Control>,
    /// Tells one start from the next for a page that waits for it.
    start: String,
    /// The auto-tune, when there is one.
    pub(crate) desk: Desk,
}

impl Default for Settings {
    fn default() -> Self {
        Self::new(Answers::default(), None)
    }
}

impl Settings {
    pub fn new(answers: Answers, control: Option<Control>) -> Self {
        let desk = Desk::new(control.as_ref().and_then(|c| c.plan.tuning.as_deref().cloned()));
        Self { answers: RwLock::new(answers.tidy()), control, start: uuid::Uuid::new_v4().to_string(), desk }
    }

    pub(crate) fn control(&self) -> Option<&Control> {
        self.control.as_ref()
    }

    pub(crate) fn start(&self) -> &str {
        &self.start
    }

    pub fn answers(&self) -> Answers {
        self.answers.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

pub fn routes() -> Router<Arc<AppState>> {
    Router::new().route("/v1/cortiq/settings", get(read).post(change)).route("/v1/cortiq/restart", post(restart))
}

pub(crate) type Peer = Option<Extension<ConnectInfo<SocketAddr>>>;

/// The host of `Host` or of an `Origin`, without its port.
fn host_of(authority: &str) -> &str {
    if let Some(v6) = authority.strip_prefix('[') {
        return v6.split(']').next().unwrap_or("");
    }
    authority.split(':').next().unwrap_or("")
}

/// Why the caller may not change the server: a word the page has a text for.
pub(crate) fn refusal(settings: &Settings, headers: &HeaderMap, peer: &Peer) -> Option<&'static str> {
    let Some(control) = &settings.control else { return Some("fixed") };
    stranger(control.open, headers, peer)
}

/// The same for a server that can be changed; `open`: from anywhere.
pub(crate) fn stranger(open: bool, headers: &HeaderMap, peer: &Peer) -> Option<&'static str> {
    if foreign(headers) {
        return Some("site");
    }
    if open {
        return None;
    }
    // The name too: a foreign name that resolves to this computer is a trick.
    let name = host_of(text(headers, header::HOST).unwrap_or(""));
    let own = name.eq_ignore_ascii_case("localhost") || name.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
    (!(near(peer) && own)).then_some("remote")
}

fn text(headers: &HeaderMap, h: header::HeaderName) -> Option<&str> {
    headers.get(h).and_then(|v| v.to_str().ok())
}

/// A page of another site must not reach the server through the visitor's
/// browser; CORS is open here for the sake of the chat endpoints.
pub(crate) fn foreign(headers: &HeaderMap) -> bool {
    let host = text(headers, header::HOST).unwrap_or("");
    text(headers, header::ORIGIN).is_some_and(|o| o.split_once("://").map(|(_, a)| a) != Some(host))
}

/// The caller is on this computer.
pub(crate) fn near(peer: &Peer) -> bool {
    peer.as_ref().is_some_and(|p| p.0.0.ip().to_canonical().is_loopback())
}

pub(crate) fn refuse(status: StatusCode, message: &str) -> Response {
    let body = serde_json::json!({"error": {"message": message, "type": "invalid_request_error"}});
    (status, Json(body)).into_response()
}

pub(crate) fn forbidden(why: &str) -> Response {
    refuse(StatusCode::FORBIDDEN, match why {
        "fixed" => "this server was not started by `cortiq serve`: its settings are fixed",
        "site" => "a page of another site may not change this server",
        _ => "the settings change from the server's own computer; start it with --allow-settings to change them from others",
    })
}

async fn read(State(st): State<Arc<AppState>>, headers: HeaderMap, peer: Peer) -> Json<serde_json::Value> {
    Json(describe(&st, refusal(&st.settings, &headers, &peer)).await)
}

/// Compact architecture-aware memory model so `/settings` can estimate VRAM
/// usage across context window, concurrent slots, and selected GPUs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VramModel {
    pub model_bytes: u64,
    pub dense_base_bytes: u64,
    pub kv_bytes_per_token: u64,
    pub fixed_state_bytes: u64,
    pub single_gpu_slot: bool,
    /// Whole contexts the slots share; 0: each has its own.
    pub shared_contexts: u64,
    pub is_moe: bool,
}

fn is_routed_expert_tensor(name: &str) -> bool {
    name.contains(".experts.")
        || name.contains(".exps.")
        || name.contains("gate_exps")
        || name.contains("up_exps")
        || name.contains("down_exps")
        || name.contains("gate_up_exps")
        || name.contains("block_sparse_moe.experts")
}

fn estimate_nemochonk_kv(
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    prov: Option<&serde_json::Value>,
    has_mtp: bool,
) -> (u64, u64) {
    let ml = prov.and_then(|p| p.get("mistral_large5"));
    let params = ml.and_then(|p| p.get("params"));
    let u = |v: Option<&serde_json::Value>, k: &str, d: usize| -> usize {
        v.and_then(|o| o.get(k))
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(d)
    };
    let mqa_kv_heads = u(params, "n_kv_heads", num_kv_heads.max(1));
    let mqa_hd = u(params, "head_dim", head_dim);
    let dsa_j = params.and_then(|p| p.get("dsa"));
    let ix_hd = u(dsa_j, "head_dim", 128);
    let gdp_j = params.and_then(|p| p.get("gdp"));
    let gdp_qk_heads = u(gdp_j, "n_qk_heads", 40);
    let gdp_v_heads = u(gdp_j, "n_v_heads", 40);
    let gdp_qk_hd = u(gdp_j, "qk_head_dim", 128);
    let gdp_v_hd = u(gdp_j, "v_head_dim", 64);
    let gdp_conv_k = u(gdp_j, "conv_kernel_size", 4);
    let gdp_nh = u(gdp_j, "num_householder", 3);

    let q_dim = gdp_qk_heads.saturating_mul(gdp_qk_hd);
    let k_dim = gdp_qk_heads.saturating_mul(gdp_nh).saturating_mul(gdp_qk_hd);
    let v_dim = gdp_v_heads.saturating_mul(gdp_nh).saturating_mul(gdp_v_hd);
    let conv_hist = gdp_conv_k.saturating_sub(1);
    let gdp_state_per_layer = (gdp_v_heads
        .saturating_mul(gdp_v_hd)
        .saturating_mul(gdp_qk_hd)
        .saturating_mul(4)
        + conv_hist
            .saturating_mul(q_dim + k_dim + v_dim)
            .saturating_mul(4)) as u64;
    let mqa_kv_per_tok = (2usize.saturating_mul(mqa_kv_heads).saturating_mul(mqa_hd) * 2) as u64;
    let ix_per_tok = (ix_hd * 2) as u64;

    let mut kv_per_tok = 0u64;
    let mut fixed = 0u64;
    if let Some(blocks) = ml.and_then(|p| p.get("blocks")).and_then(|b| b.as_array()) {
        for blk in blocks {
            match blk.get("mixer_type").and_then(|x| x.as_str()) {
                Some("dsa") => {
                    let has_ix = blk.get("has_indexer").and_then(|x| x.as_bool()).unwrap_or(false);
                    kv_per_tok += mqa_kv_per_tok + if has_ix { ix_per_tok } else { 0 };
                }
                Some("gdp") => {
                    fixed += gdp_state_per_layer;
                }
                _ => {}
            }
        }
    } else {
        kv_per_tok += num_layers as u64 * (mqa_kv_per_tok + ix_per_tok);
    }
    if has_mtp {
        kv_per_tok += mqa_kv_per_tok + ix_per_tok;
    }
    (kv_per_tok, fixed)
}

pub(crate) fn estimate_vram_model(model: &cortiq_core::CmfModel) -> VramModel {
    let model_bytes: u64 = model.tensors.iter().map(|t| t.nbytes).sum();
    let dense_base_bytes: u64 = model
        .tensors
        .iter()
        .filter(|t| !is_routed_expert_tensor(&t.name))
        .map(|t| t.nbytes)
        .sum();
    let is_moe = dense_base_bytes < model_bytes;
    let arch = model.arch();
    // on CUDA its conversations share the caches, elsewhere the card keeps one of them
    let nemochonk = arch.arch_name == "mistral_large5";
    let single_gpu_slot = nemochonk && !cortiq_engine::gpu::cuda_active();

    let (kv_bytes_per_token, fixed_state_bytes) = if nemochonk {
        let has_mtp = cortiq_engine::nemochonk::mtp_sidecar_path(&model.path).is_some();
        estimate_nemochonk_kv(
            arch.num_layers,
            arch.num_kv_heads,
            arch.head_dim,
            model.header.provenance.as_ref(),
            has_mtp,
        )
    } else {
        use cortiq_core::LayerType;
        let mut kv_per_tok = 0u64;
        let mut fixed = 0u64;
        for i in 0..arch.num_layers {
            let lt = arch
                .layer_types
                .get(i)
                .copied()
                .unwrap_or(LayerType::FullAttention);
            if !matches!(lt, LayerType::FullAttention | LayerType::SlidingAttention) {
                continue;
            }
            let per_tok = if let Some(mla) = &arch.mla {
                ((mla.kv_lora_rank + mla.qk_rope_head_dim) * 2) as u64
            } else {
                let is_global = match (lt, arch.sliding_window_pattern) {
                    (LayerType::FullAttention, Some(pat)) if pat > 0 => (i + 1) % pat == 0,
                    (LayerType::FullAttention, _) => true,
                    _ => false,
                };
                let kvh = arch
                    .kv_heads_per_layer
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .or(if is_global { arch.num_global_kv_heads } else { None })
                    .unwrap_or(arch.num_kv_heads);
                let kd = if is_global {
                    arch.global_head_dim.unwrap_or(arch.head_dim)
                } else {
                    arch.head_dim
                };
                let vd = arch.v_head_dim.unwrap_or(kd);
                (kvh.saturating_mul(kd + vd) * 2) as u64
            };
            let sw = match (lt, arch.sliding_window, arch.sliding_window_pattern) {
                (LayerType::SlidingAttention, Some(w), _) => Some(w),
                (LayerType::FullAttention, Some(w), Some(pat)) if pat > 0 && (i + 1) % pat != 0 => {
                    Some(w)
                }
                _ => None,
            };
            if let Some(w) = sw {
                fixed += w as u64 * per_tok;
            } else {
                kv_per_tok += per_tok;
            }
        }
        (kv_per_tok, fixed)
    };

    VramModel {
        model_bytes,
        dense_base_bytes,
        kv_bytes_per_token,
        fixed_state_bytes,
        single_gpu_slot,
        shared_contexts: u64::from(nemochonk && !single_gpu_slot),
        is_moe,
    }
}

/// The processor's threads at work for the model: beside a card, those that compute what the card does not hold.
pub(crate) fn workers(model: &cortiq_core::CmfModel) -> usize {
    if model.arch().arch_name == cortiq_engine::nemochonk::ARCH_NAME && cortiq_engine::gpu::active_device_label().is_some() {
        return cortiq_engine::nemochonk::host_threads();
    }
    cortiq_engine::pool::Pool::effective_threads()
}

async fn describe(st: &AppState, refused: Option<&str>) -> serde_json::Value {
    let model = st.runtime.model();
    let file = cortiq_engine::SamplerConfig::from_provenance(model.header.provenance.as_ref());
    let mut v = serde_json::json!({
        "start": st.settings.start,
        "refused": refused,
        // What a request gets with nothing set here.
        "model_answers": {
            "temperature": file.temperature, "top_p": file.top_p, "top_k": file.top_k,
            "repetition_penalty": file.repetition_penalty, "max_tokens": crate::openai::default_budget(model, st.info.context_window),
        },
        "now": {
            "context": st.info.context_window, "model_context": st.info.model_context,
            "slots": st.slots.n_slots(), "threads": workers(st.runtime.model()),
        },
        "vram_model": estimate_vram_model(model),
    });
    // The instruction and the folder are the owner's: not for the network.
    let mut answers = st.settings.answers();
    if refused.is_some() {
        answers.system = None;
    }
    v["answers"] = serde_json::json!(answers);
    if let Some(c) = &st.settings.control {
        v["engine"] = serde_json::json!(c.plan.engine);
        v["choices"] = serde_json::json!(c.choices);
        v["trouble"] = serde_json::json!(c.trouble);
        if refused.is_none() {
            let path = c.plan.model.clone();
            v["models"] = tokio::task::spawn_blocking(move || serde_json::json!(models_beside(&path))).await.unwrap_or_default();
            v["command"] = serde_json::json!(c.host.command(&c.plan));
        }
    }
    v
}

/// `POST /v1/cortiq/settings`: the whole of [`Answers`], in force for the
/// next request.
async fn change(State(st): State<Arc<AppState>>, headers: HeaderMap, peer: Peer, Json(new): Json<Answers>) -> Response {
    if let Some(why) = refusal(&st.settings, &headers, &peer) {
        return forbidden(why);
    }
    if let Some(fault) = new.fault() {
        return refuse(StatusCode::BAD_REQUEST, &fault);
    }
    let new = new.tidy();
    *st.settings.answers.write().unwrap_or_else(|e| e.into_inner()) = new.clone();
    let mut v = describe(&st, None).await;
    if let Some(c) = &st.settings.control
        && let Err(e) = c.host.save(&c.plan.model, &new)
    {
        v["not_saved"] = serde_json::json!(e);
    }
    Json(v).into_response()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Restart {
    /// A file of the list `GET /v1/cortiq/settings` gives; absent: the same.
    #[serde(default)]
    model: Option<String>,
    /// Absent: what was saved for that model, or the engine's own choices.
    #[serde(default)]
    engine: Option<Engine>,
}

/// The first value of the engine's settings out of its range, as a sentence.
pub(crate) fn check(e: &Engine, choices: &Choices, context: usize) -> Result<(), String> {
    if e.context.is_some_and(|n| n < 256 || n > context) {
        return Err(format!("context: from 256 to {context} tokens for this model"));
    }
    if e.slots.is_some_and(|n| !(1..=64).contains(&n)) || e.threads.is_some_and(|n| !(1..=1024).contains(&n)) {
        return Err("slots: from 1 to 64; threads: from 1 to 1024".into());
    }
    if e.memory_mb.is_some_and(|n| n < 256) {
        return Err("memory_mb: at least 256".into());
    }
    if e.device.as_ref().is_some_and(|d| !choices.device.contains(d)) {
        return Err(format!("device: one of {:?}", choices.device));
    }
    if !choices.drafts.is_empty() && e.drafts.as_ref().is_some_and(|d| !choices.drafts.contains(d)) {
        return Err(format!("drafts: one of {:?}", choices.drafts));
    }
    if e.draft_depth.is_some_and(|n| !(1..=7).contains(&n)) {
        return Err("draft_depth: from 1 to 7".into());
    }
    if e.vision.as_deref().is_some_and(|v| !matches!(v, "on" | "off")) {
        return Err("vision: on or off".into());
    }
    if let Some(cards) = &e.cards
        && cards.split(',').any(|p| p.trim().parse::<usize>().is_err())
    {
        return Err("cards: comma-separated GPU indices".into());
    }
    Ok(())
}

/// `POST /v1/cortiq/restart`: load the model anew with these settings.
async fn restart(State(st): State<Arc<AppState>>, headers: HeaderMap, peer: Peer, Json(new): Json<Restart>) -> Response {
    if let Some(why) = refusal(&st.settings, &headers, &peer) {
        return forbidden(why);
    }
    let Some(c) = &st.settings.control else { return forbidden("fixed") };
    if st.settings.desk.running() {
        return refuse(StatusCode::CONFLICT, "auto-tune is changing the settings now: stop it first");
    }
    let mut plan = c.plan.clone();
    if let Some(name) = &new.model {
        // Only a file of the list: the address must not open any path.
        let from = plan.model.clone();
        let list = tokio::task::spawn_blocking(move || models_beside(&from)).await.unwrap_or_default();
        let Some(m) = list.iter().find(|m| m.file == *name) else {
            return refuse(StatusCode::BAD_REQUEST, &format!("no model {name} beside the one that runs"));
        };
        plan.model = plan.model.with_file_name(&m.file);
    }
    let same = plan.model == c.plan.model;
    if let Some(engine) = new.engine {
        plan.engine = engine;
    } else if !same {
        // Another model keeps the card; the rest is its own.
        let here = Engine { device: plan.engine.device.take(), memory_mb: plan.engine.memory_mb, ..Engine::default() };
        plan.engine = c.host.saved(&plan.model).unwrap_or(here);
    }
    if plan.engine.cards.is_some()
        && plan.engine.device.is_none()
        && c.choices.device.iter().any(|d| d == "cuda")
    {
        plan.engine.device = Some("cuda".into());
    }
    let limit = if same { st.info.model_context } else { usize::MAX };
    // Another model has drafts of its own, not known here.
    let free = Choices { drafts: Vec::new(), ..c.choices.clone() };
    if let Err(fault) = check(&plan.engine, if same { &c.choices } else { &free }, limit) {
        return refuse(StatusCode::BAD_REQUEST, &fault);
    }
    (plan.trial, plan.tuning) = (false, None);
    if let Err(why) = c.again(plan) {
        return refuse(StatusCode::CONFLICT, why);
    }
    (StatusCode::ACCEPTED, Json(serde_json::json!({"restarting": true, "start": st.settings.start}))).into_response()
}

/// A model file the page offers.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ModelFile {
    pub file: String,
    /// Its name in the API.
    pub id: String,
    pub bytes: u64,
    pub current: bool,
    /// What a generator makes; a language model has none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub makes: Vec<crate::media::makers::Kind>,
}

/// Whether the chat server can run the file: a language model with a
/// tokenizer, not a sidecar, an encoder, a recogniser or a picture model.
fn speaks(path: &Path) -> bool {
    let Ok(m) = cortiq_core::CmfModel::open_sharded(path) else { return false };
    let a = m.arch();
    !cortiq_core::format::is_decision_profile(&a.arch_name)
        && !cortiq_engine::egemma2::is_embedding_gemma2(&m)
        && !cortiq_engine::gigaam::is_gigaam(&m)
        && !cortiq_engine::tinyasr::is_tinyasr(&m)
        && a.num_layers > 0
        && a.vocab_size > 0
        && m.vocab.is_some()
}

/// The language models and the generators of the running one's folder, by name.
pub fn models_beside(path: &Path) -> Vec<ModelFile> {
    // A header is read once: opening a large file's takes a while.
    static SEEN: Mutex<Option<HashMap<(PathBuf, u64), bool>>> = Mutex::new(None);
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mine = name(path);
    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    let files: Vec<(String, u64)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Some((e.file_name().to_string_lossy().into_owned(), std::fs::metadata(e.path()).ok().filter(|m| m.is_file())?.len())))
        .filter(|(n, _)| n.ends_with(".cmf"))
        .collect();
    let mut out = Vec::new();
    for (file, len) in &files {
        let id = crate::model_id_of(file);
        let whole = file.strip_suffix(".cmf").unwrap_or(file);
        // `model.dflash.cmf`, `model.mtp.cmf`, `model.vision.cmf`, … go with `model.cmf`.
        let sidecar = ["skill", "dflash", "mtp", "loop", "dspark", "vision", "vis"].iter().any(|s| whole.ends_with(&format!(".{s}")));
        let shards: Vec<&(String, u64)> = files.iter().filter(|(n, _)| id != whole && n != file && crate::model_id_of(n) == id && n.contains("-of-")).collect();
        if sidecar || (id != whole && !whole.contains("-00001-of-")) {
            continue;
        }
        let path = dir.join(file);
        let key = (path.clone(), *len);
        let known = SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().get(&key).copied();
        let ok = *file == mine || known.unwrap_or_else(|| {
            let ok = speaks(&path);
            SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(key, ok);
            ok
        });
        let makes: Vec<_> = crate::media::recipes_of(&dir.join(file)).iter().map(|r| r.kind).collect();
        if ok || !makes.is_empty() {
            out.push(ModelFile { file: file.clone(), id, bytes: len + shards.iter().map(|s| s.1).sum::<u64>(), current: *file == mine, makes });
        }
    }
    out.sort_by_key(|m| m.file.to_lowercase());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_host_loses_its_port() {
        for (a, h) in [("localhost:8080", "localhost"), ("127.0.0.1", "127.0.0.1"), ("[::1]:8080", "::1"), ("", "")] {
            assert_eq!(host_of(a), h, "{a}");
        }
    }

    #[test]
    fn values_out_of_range_are_named() {
        let ok = Answers { temperature: Some(0.0), top_p: Some(1.0), max_tokens: Some(1), ..Default::default() };
        assert_eq!(ok.fault(), None);
        for (a, word) in [
            (Answers { temperature: Some(2.5), ..Default::default() }, "temperature"),
            (Answers { temperature: Some(f32::NAN), ..Default::default() }, "temperature"),
            (Answers { top_p: Some(0.0), ..Default::default() }, "top_p"),
            (Answers { repetition_penalty: Some(9.0), ..Default::default() }, "repetition_penalty"),
            (Answers { max_tokens: Some(0), ..Default::default() }, "max_tokens"),
        ] {
            assert!(a.fault().unwrap().starts_with(word), "{a:?}");
        }
    }

    #[test]
    fn the_folder_lists_whole_models_only() {
        let dir = std::env::temp_dir().join(format!("cmf-models-beside-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["a.cmf", "a.dflash.cmf", "a.mtp.cmf", "broken.cmf", "b-00001-of-00002.cmf", "b-00002-of-00002.cmf", "notes.txt"] {
            std::fs::write(dir.join(f), b"not a model").unwrap();
        }
        // The running model is listed whatever its file holds; the others must open.
        let only = |run: &str| models_beside(&dir.join(run)).into_iter().map(|m| (m.file, m.id, m.bytes, m.current)).collect::<Vec<_>>();
        assert_eq!(only("a.cmf"), [("a.cmf".to_string(), "a".to_string(), 11, true)]);
        assert_eq!(only("b-00001-of-00002.cmf"), [("b-00001-of-00002.cmf".to_string(), "b".to_string(), 22, true)]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn routed_expert_names_are_split_from_dense_base() {
        for expert in [
            "model.layers.0.mlp.experts.5.w1.weight",
            "model.layers.1.mlp.exps.0.down",
            "blk.2.ffn_gate_exps.weight",
            "blk.2.ffn_up_exps.weight",
            "blk.2.ffn_down_exps.weight",
            "model.layers.3.block_sparse_moe.experts.7.w2.weight",
        ] {
            assert!(is_routed_expert_tensor(expert), "{expert}");
        }
        for dense in [
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "lm_head.weight",
        ] {
            assert!(!is_routed_expert_tensor(dense), "{dense}");
        }
    }

    #[test]
    fn nemochonk_kv_estimate_counts_dsa_indexer_and_gdp() {
        let prov = serde_json::json!({
            "mistral_large5": {
                "params": {
                    "n_kv_heads": 1,
                    "head_dim": 256,
                    "dsa": { "head_dim": 128 },
                    "gdp": {
                        "n_qk_heads": 4,
                        "n_v_heads": 4,
                        "qk_head_dim": 16,
                        "v_head_dim": 8,
                        "conv_kernel_size": 4,
                        "num_householder": 2
                    }
                },
                "blocks": [
                    { "mixer_type": "dsa", "has_indexer": true },
                    { "mixer_type": "dsa", "has_indexer": false },
                    { "mixer_type": "gdp" }
                ]
            }
        });
        let (kv_no_mtp, fixed) = estimate_nemochonk_kv(3, 1, 256, Some(&prov), false);
        // DSA+ix: (2*1*256 + 128)*2 = 1280; DSA no-ix: (2*1*256)*2 = 1024
        assert_eq!(kv_no_mtp, 1280 + 1024);
        // GDP: state 4*8*16*4 = 2048; conv_hist=3, q=64, k=128, v=64 => 3*256*4 = 3072
        assert_eq!(fixed, 2048 + 3072);
        let (kv_mtp, _) = estimate_nemochonk_kv(3, 1, 256, Some(&prov), true);
        assert_eq!(kv_mtp, kv_no_mtp + 1280);
    }
}
