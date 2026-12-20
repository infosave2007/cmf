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
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct CardChoice {
    pub index: usize,
    pub name: String,
    pub memory_total_mb: u64,
}

/// What this start can offer for a value of [`Engine`]; an empty list hides
/// the field.
#[derive(Debug, Clone, Default, Serialize)]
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
    restart: Mutex<Option<oneshot::Sender<Plan>>>,
}

impl Control {
    /// The receiver gets the plan the page asks for, once.
    pub fn new(plan: Plan, choices: Choices, host: Box<dyn Host>) -> (Self, oneshot::Receiver<Plan>) {
        let (tx, rx) = oneshot::channel();
        (Self { plan, choices, open: false, trouble: None, host, restart: Mutex::new(Some(tx)) }, rx)
    }
}

/// The settings of a running server; `Default` is one nobody can change.
pub struct Settings {
    answers: RwLock<Answers>,
    control: Option<Control>,
    /// Tells one start from the next for a page that waits for it.
    start: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self::new(Answers::default(), None)
    }
}

impl Settings {
    pub fn new(answers: Answers, control: Option<Control>) -> Self {
        Self { answers: RwLock::new(answers.tidy()), control, start: uuid::Uuid::new_v4().to_string() }
    }

    pub fn answers(&self) -> Answers {
        self.answers.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

pub fn routes() -> Router<Arc<AppState>> {
    Router::new().route("/v1/cortiq/settings", get(read).post(change)).route("/v1/cortiq/restart", post(restart))
}

type Peer = Option<Extension<ConnectInfo<SocketAddr>>>;

/// The host of `Host` or of an `Origin`, without its port.
fn host_of(authority: &str) -> &str {
    if let Some(v6) = authority.strip_prefix('[') {
        return v6.split(']').next().unwrap_or("");
    }
    authority.split(':').next().unwrap_or("")
}

/// Why the caller may not change the server: a word the page has a text for.
fn refusal(st: &AppState, headers: &HeaderMap, peer: &Peer) -> Option<&'static str> {
    let Some(control) = &st.settings.control else { return Some("fixed") };
    let text = |h: header::HeaderName| headers.get(h).and_then(|v| v.to_str().ok());
    let host = text(header::HOST).unwrap_or("");
    // A page of another site must not reach the server through the visitor's
    // browser; CORS is open here for the sake of the chat endpoints.
    if let Some(origin) = text(header::ORIGIN)
        && origin.split_once("://").map(|(_, a)| a) != Some(host)
    {
        return Some("site");
    }
    if control.open {
        return None;
    }
    let near = peer.as_ref().is_some_and(|p| p.0.0.ip().to_canonical().is_loopback());
    // The name too: a foreign name that resolves to this computer is a trick.
    let name = host_of(host);
    let own = name.eq_ignore_ascii_case("localhost") || name.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
    (!(near && own)).then_some("remote")
}

fn refuse(status: StatusCode, message: &str) -> Response {
    let body = serde_json::json!({"error": {"message": message, "type": "invalid_request_error"}});
    (status, Json(body)).into_response()
}

fn forbidden(why: &str) -> Response {
    refuse(StatusCode::FORBIDDEN, match why {
        "fixed" => "this server was not started by `cortiq serve`: its settings are fixed",
        "site" => "a page of another site may not change this server",
        _ => "the settings change from the server's own computer; start it with --allow-settings to change them from others",
    })
}

async fn read(State(st): State<Arc<AppState>>, headers: HeaderMap, peer: Peer) -> Json<serde_json::Value> {
    Json(describe(&st, refusal(&st, &headers, &peer)).await)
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
            "slots": st.slots.n_slots(), "threads": cortiq_engine::pool::Pool::effective_threads(),
        },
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
    if let Some(why) = refusal(&st, &headers, &peer) {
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

/// `POST /v1/cortiq/restart`: load the model anew with these settings.
async fn restart(State(st): State<Arc<AppState>>, headers: HeaderMap, peer: Peer, Json(new): Json<Restart>) -> Response {
    if let Some(why) = refusal(&st, &headers, &peer) {
        return forbidden(why);
    }
    let Some(c) = &st.settings.control else { return forbidden("fixed") };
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
    let e = &plan.engine;
    let limit = if same { st.info.model_context } else { usize::MAX };
    if e.context.is_some_and(|n| n < 256 || n > limit) {
        return refuse(StatusCode::BAD_REQUEST, &format!("context: from 256 to {limit} tokens for this model"));
    }
    if e.slots.is_some_and(|n| !(1..=64).contains(&n)) || e.threads.is_some_and(|n| !(1..=1024).contains(&n)) {
        return refuse(StatusCode::BAD_REQUEST, "slots: from 1 to 64; threads: from 1 to 1024");
    }
    if e.memory_mb.is_some_and(|n| n < 256) {
        return refuse(StatusCode::BAD_REQUEST, "memory_mb: at least 256");
    }
    if e.device.as_ref().is_some_and(|d| !c.choices.device.contains(d)) {
        return refuse(StatusCode::BAD_REQUEST, &format!("device: one of {:?}", c.choices.device));
    }
    if same
        && !c.choices.drafts.is_empty()
        && e.drafts.as_ref().is_some_and(|d| !c.choices.drafts.contains(d))
    {
        return refuse(StatusCode::BAD_REQUEST, &format!("drafts: one of {:?}", c.choices.drafts));
    }
    if e.draft_depth.is_some_and(|n| !(1..=7).contains(&n)) {
        return refuse(StatusCode::BAD_REQUEST, "draft_depth: from 1 to 7");
    }
    if e.vision.as_deref().is_some_and(|v| !matches!(v, "on" | "off")) {
        return refuse(StatusCode::BAD_REQUEST, "vision: on or off");
    }
    if let Some(cards) = &e.cards {
        let mut seen = Vec::new();
        for p in cards.split(',').map(str::trim) {
            let Ok(idx) = p.parse::<usize>() else {
                return refuse(StatusCode::BAD_REQUEST, "cards: comma-separated GPU indices");
            };
            if !seen.contains(&idx) {
                seen.push(idx);
            }
        }
        if seen.is_empty() {
            return refuse(StatusCode::BAD_REQUEST, "cards: select at least one GPU");
        }
    }
    let Some(tx) = c.restart.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return refuse(StatusCode::CONFLICT, "the server is already restarting");
    };
    if tx.send(plan).is_err() {
        return refuse(StatusCode::CONFLICT, "the server is already closing");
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
}

/// Whether the chat server can run the file: a language model with a
/// tokenizer, not a sidecar, an encoder, a recogniser or a picture model.
fn speaks(path: &Path) -> bool {
    let Ok(m) = cortiq_core::CmfModel::open_sharded(path) else { return false };
    let a = m.arch();
    !cortiq_core::format::is_decision_profile(&a.arch_name)
        && !cortiq_engine::egemma2::is_embedding_gemma2(&m)
        && !cortiq_engine::gigaam::is_gigaam(&m)
        && a.num_layers > 0
        && a.vocab_size > 0
        && m.vocab.is_some()
}

/// The language models of the running one's folder, by name.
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
        if ok {
            out.push(ModelFile { file: file.clone(), id, bytes: len + shards.iter().map(|s| s.1).sum::<u64>(), current: *file == mine });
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
}
