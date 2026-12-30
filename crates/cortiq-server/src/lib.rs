//! Cortiq Server — OpenAI-compatible API + web management dashboard.

// Decision Vulkan adds a deep wgpu auto-trait graph to spawned server futures.
// This also covers the library's own async integration-style tests.
#![recursion_limit = "256"]

pub mod api;
pub mod banner;
pub mod dashboard;
pub mod decisions;
pub mod embeddings;
pub mod media;
pub mod monitor;
pub mod ood;
pub mod openai;
pub mod responses;
mod realtime;
pub mod route;
pub mod settings;
pub mod streaming;
pub mod tool_calls;
pub mod transcriptions;
pub mod tuning;

pub use route::SkillRouter;

use axum::extract::State;
use axum::{Json, Router, routing::get};
use cortiq_engine::{CortiqRuntime, Pipeline};
use std::sync::Arc;
use tokio::sync::{Mutex, OwnedMutexGuard, OwnedSemaphorePermit, Semaphore};
use tower_http::cors::CorsLayer;

/// Fixed pool of pipeline slots over ONE shared mmap'd model (roadmap
/// §3 «serving полностью сериализован», этап 5.1): the weights are
/// zero-copy shared through `Arc<CmfModel>`, each slot owns its
/// KV-cache / recurrent state / sampler / workspace. A request checks a
/// slot out for the duration of one generation, so up to `slots`
/// requests decode CONCURRENTLY; excess requests queue fairly on the
/// semaphore. This is bounded-concurrency serving, not yet continuous
/// batching (этап 5.2+).
pub struct PipelinePool {
    slots: Vec<Arc<Mutex<Pipeline>>>,
    /// GPU each slot's weights live on (replica mode: slot i → card i).
    /// Empty = single-device, every slot on the process default.
    devices: Vec<usize>,
    sem: Arc<Semaphore>,
    /// Held while a request looks for its slot.
    pick: std::sync::Mutex<()>,
}

/// A checked-out slot: holds both the concurrency permit and the
/// pipeline lock until dropped.
pub struct SlotGuard {
    pub pipe: OwnedMutexGuard<Pipeline>,
    /// The card this slot's weights are on. The handler thread is
    /// pinned to it for the whole request — the engine resolves its
    /// device context (and therefore its weight cache) through that pin.
    pub device: usize,
    // Keep the permit after the mutex guard so drop glue unlocks the
    // pipeline before another waiter can acquire the permit.
    _permit: OwnedSemaphorePermit,
}

/// A guard with drop glue of its own cannot be taken apart: a `move` closure
/// that reads `slot.pipe` captures the whole guard, permit included. Without
/// it, edition 2021's disjoint capture moved only `pipe` and `device` into a
/// generation's `spawn_blocking`, and the permit stayed in the handler: a
/// client that hung up mid-prompt dropped the handler, freed the permit while
/// the pipeline was still locked, and the next request hit the `unreachable!`
/// in `acquire`.
impl Drop for SlotGuard {
    fn drop(&mut self) {}
}

/// With a copy of the model on several cards the slots of the least busy card come first, so that no card answers two while
/// another one stands idle.
fn least_busy_first(devices: &[usize], taken: &[bool]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..devices.len()).collect();
    order.sort_by_key(|&i| devices.iter().zip(taken).filter(|(d, t)| **t && **d == devices[i]).count());
    order
}

impl PipelinePool {
    pub fn new(pipelines: Vec<Pipeline>) -> Self {
        let n = pipelines.len();
        Self::with_devices(pipelines, vec![cortiq_engine::gpu::default_device(); n])
    }

    /// Replica mode: `devices[i]` is the card slot i was loaded on.
    pub fn with_devices(pipelines: Vec<Pipeline>, devices: Vec<usize>) -> Self {
        assert!(
            !pipelines.is_empty(),
            "pipeline pool needs at least one slot"
        );
        assert_eq!(
            pipelines.len(),
            devices.len(),
            "one device per slot: {} pipelines, {} devices",
            pipelines.len(),
            devices.len()
        );
        let sem = Arc::new(Semaphore::new(pipelines.len()));
        Self {
            slots: pipelines
                .into_iter()
                .map(|p| Arc::new(Mutex::new(p)))
                .collect(),
            devices,
            sem,
            pick: std::sync::Mutex::new(()),
        }
    }

    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Slots a request holds now.
    pub fn busy(&self) -> usize {
        self.slots.len().saturating_sub(self.sem.available_permits())
    }

    pub fn replica_devices(&self) -> &[usize] {
        &self.devices
    }

    /// Snapshot each lane's cache and recurrent-state allocation.  The
    /// locks are intentionally taken only for diagnostics; generation keeps
    /// its lane lock for the full request, so a snapshot waits for in-flight
    /// work and cannot observe a half-updated state.
    pub async fn slot_memory_bytes(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            let pipe = slot.lock().await;
            out.push((
                pipe.kv_cache.attention_state_bytes(),
                pipe.kv_cache.recurrent_state_bytes(),
            ));
        }
        out
    }

    /// The slots in the order a request tries them (`least_busy_first`).
    fn order(&self) -> Vec<usize> {
        if self.devices.iter().all(|d| *d == self.devices[0]) {
            return (0..self.slots.len()).collect();
        }
        let taken: Vec<bool> = self.slots.iter().map(|s| s.try_lock().is_err()).collect();
        least_busy_first(&self.devices, &taken)
    }

    /// Wait for a free slot and check it out. With `permits == slots`,
    /// holding a permit guarantees the try_lock scan finds a free slot.
    pub async fn acquire(&self) -> SlotGuard {
        let permit = self
            .sem
            .clone()
            .acquire_owned()
            .await
            .expect("slot semaphore closed");
        // one at a time: the scan below holds the free slots for a moment
        let _one = self.pick.lock().unwrap_or_else(|e| e.into_inner());
        for i in self.order() {
            if let Ok(pipe) = self.slots[i].clone().try_lock_owned() {
                let device = self.devices[i];
                // Pin the caller's thread: everything this request does
                // downstream — including the worker pool, which carries
                // the pin with each dispatch — addresses this card.
                cortiq_engine::gpu::set_current_device(device);
                return SlotGuard {
                    pipe,
                    device,
                    _permit: permit,
                };
            }
        }
        unreachable!("semaphore permit held but every slot is locked")
    }
}

/// The key the settings name. The chat server checks no key; clients that
/// insist on one are given this.
pub const API_KEY: &str = "local";

/// What a client needs to know of this server and its model.
#[derive(Debug, Clone, Default)]
pub struct ServerInfo {
    /// The model's name in the API: the file's name without its extension.
    /// Empty: the architecture's name. Requests may name any model.
    pub model_id: String,
    /// Positions the server keeps (prompt and answer together).
    pub context_window: usize,
    /// The card's caches end with the context: a longer request is refused before anything is read.
    pub hard_window: bool,
    /// Positions the model was made for; more than `context_window` when
    /// `CMF_MAX_SEQ` (or its default) caps it.
    pub model_context: usize,
    /// The answer's limit of a request that names none.
    pub default_max_tokens: usize,
}

/// An answer's limit in a context of so many positions: 32768, or a quarter of a smaller context, so that the request
/// and the history keep their room.
pub(crate) fn recommended_output(context: usize) -> usize {
    (context / 4).clamp(1, 32_768)
}

impl ServerInfo {
    /// The facts of a loaded model: `path` as given to `serve`, `context`
    /// as the pipeline holds it.
    pub fn new(model: &cortiq_core::CmfModel, path: &str, context: usize) -> Self {
        Self {
            model_id: model_id_of(path),
            context_window: context,
            hard_window: ["glm_loop", "bailing_hybrid", "hy_v4_flash", "mistral_large5", "dory2", "muse_glimmer"].contains(&model.arch().arch_name.as_str()),
            model_context: model.arch().max_position_embeddings,
            default_max_tokens: openai::default_budget(model, context),
        }
    }

    /// An answer limit to set in a client.
    pub fn max_output(&self) -> usize {
        recommended_output(self.context_window)
    }

    fn connection(&self, state: &AppState) -> serde_json::Value {
        serde_json::json!({
            "base_path": "/v1",
            "api_format": "chat_completions",
            "api_key": API_KEY,
            "api_key_checked": false,
            "model_id": state.model_id(),
            "context_window": self.context_window,
            "model_context": self.model_context,
            "max_output_tokens": self.max_output(),
            "default_max_tokens": state.settings.answers().max_tokens.map_or(self.default_max_tokens, |n| n as usize),
        })
    }
}

/// A file's name as a Model ID: no directory, no `.cmf`, no shard number.
pub fn model_id_of(path: &str) -> String {
    let name = std::path::Path::new(path).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let name = name.strip_suffix(".cmf").unwrap_or(&name);
    // name-00001-of-00004
    let mut parts = name.rsplitn(4, '-');
    if let (Some(n), Some("of"), Some(i), Some(rest)) = (parts.next(), parts.next(), parts.next(), parts.next()) {
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        if digits(n) && digits(i) {
            return rest.to_string();
        }
    }
    name.to_string()
}

/// Shared application state: runtime (masks, metrics), a tokenizer
/// handle that never blocks on generation, and the slot pool.
pub struct AppState {
    pub runtime: CortiqRuntime,
    pub tokenizer: Arc<cortiq_engine::tokenizer::Tokenizer>,
    pub slots: PipelinePool,
    /// Network pipeline-split worker (serve --peer). One worker holds one
    /// KV session, so peer mode runs with exactly one slot; the mutex is
    /// never contended (the slot semaphore already serializes) but keeps
    /// the type honest.
    pub remote: Option<Arc<std::sync::Mutex<cortiq_net::RemoteSegment>>>,
    /// Router v2 (`header.router`): per-request backbone-gated routing on
    /// the last user message, one lazily loaded lane per routed skill;
    /// `slots` is the backbone lane. `None` = every request runs `slots`.
    pub routing: Option<Arc<SkillRouter>>,
    /// The model's name, its context and the limits a client asks for.
    pub info: ServerInfo,
    /// The last requests, for the API monitor.
    pub monitor: monitor::Monitor,
    /// What the Settings page shows and changes.
    pub settings: settings::Settings,
    /// The generators the chat can use: pictures, 3-D, sound, video.
    pub studio: Arc<media::Studio>,
}

impl AppState {
    /// The model's name in the API.
    pub fn model_id(&self) -> String {
        if self.info.model_id.is_empty() {
            self.runtime.model().arch().arch_name.clone()
        } else {
            self.info.model_id.clone()
        }
    }
}

/// What the loaded model takes beside text.
fn capabilities(st: &AppState) -> serde_json::Value {
    let dsv41 = st.runtime.model().arch().deepseek_v41.is_some();
    let qwen4_vis = cortiq_engine::qwen4_vision::has_vision(st.runtime.model());
    let nc_vis = cortiq_engine::nemochonk_vision::has_vision(st.runtime.model());
    let mg_vis = cortiq_engine::muse_vision::has_vision(st.runtime.model());
    let glm_vis = cortiq_engine::glm_loop_vision::has_vision(st.runtime.model());
    let omni = st.remote.is_none() && cortiq_engine::minicpmo::is_omni(st.runtime.model());
    let other_vis = omni || cortiq_engine::lfm3_vl::has_vision(st.runtime.model()) || cortiq_engine::sensenova::has_vision(st.runtime.model());
    let template = |word: &str| st.tokenizer.chat_template.as_deref().is_some_and(|t| t.contains(word));
    let tekken_chat = st.tokenizer.is_tekken() && st.tokenizer.token_to_id("[INST]").is_some();
    let tekken_tools = tekken_chat && st.tokenizer.token_to_id("[TOOL_CALLS]").is_some();
    let tekken_think = tekken_chat
        && st.tokenizer.token_to_id("[THINK]").is_some()
        && st.tokenizer.token_to_id("[/THINK]").is_some();
    let tekken_effort = tekken_chat && st.tokenizer.token_to_id("[MODEL_SETTINGS]").is_some();
    let tools = dsv41 || tekken_tools || template("tool");
    serde_json::json!({
        "chat": true,
        "tools": tools,
        "responses": true,
        "vision": dsv41 || qwen4_vis || nc_vis || mg_vis || glm_vis || other_vis,
        // A recording goes to the model itself (`input_audio`).
        "hearing": omni || cortiq_engine::lfm3_audio::has_audio(st.runtime.model()),
        "live_duplex": realtime::available(st),
        "spoken_replies": omni && st.routing.is_none() && cortiq_engine::minicpmo::can_speak(st.runtime.model()),
        "reasoning_effort": dsv41 || tekken_effort,
        // `enable_thinking: false` is an answer at once, not a reasoning
        // model with its first word taken away.
        "thinking_switch": dsv41 || tekken_think || template("enable_thinking"),
        "dsml": dsv41
    })
}

/// What the model runs on, for `/health` and the overview: the card(s) and
/// API with the memory used, or the processor and its threads.
pub(crate) fn device(st: &AppState, status: &cortiq_engine::runtime::RuntimeStatus) -> serde_json::Value {
    let Some(label) = cortiq_engine::gpu::active_device_label() else {
        return serde_json::json!({"kind": "cpu", "threads": cortiq_engine::pool::Pool::effective_threads()});
    };
    let (name, api) = label.rsplit_once(" / ").unwrap_or((&label, ""));
    let mut v = serde_json::json!({"kind": "gpu", "name": name, "api": api});
    // Memory is counted only where the weights are copied to the card.
    if let cortiq_core::types::ExecutionMode::Gpu { budget_mb, .. } = &status.execution_mode {
        v["memory_used_mb"] = serde_json::json!(status.performance.vram_used_mb);
        v["memory_limit_mb"] = serde_json::json!(budget_mb);
    }
    let inv = cortiq_engine::gpu::cards_info(st.runtime.model().arch().num_layers, st.slots.replica_devices());
    if !inv.cards.is_empty() {
        let active: Vec<&cortiq_engine::gpu::GpuCardInfo> = inv.cards.iter().filter(|c| c.active).collect();
        let active_count = active.len();
        v["cards"] = serde_json::json!(inv.cards);
        v["mode"] = serde_json::json!(inv.mode);
        v["peer_p2p"] = serde_json::json!(inv.peer_p2p);
        v["active_count"] = serde_json::json!(active_count);
        if active_count > 1 {
            let used_sum: u64 = active.iter().filter_map(|c| c.memory_used_mb).sum();
            let used_cnt = active.iter().filter(|c| c.memory_used_mb.is_some()).count();
            if used_cnt == active_count && used_sum > 0 {
                v["memory_used_mb"] = serde_json::json!(used_sum);
            }
            let limit_sum: u64 = active.iter().filter_map(|c| c.memory_limit_mb.or(c.memory_total_mb)).sum();
            if limit_sum > 0 {
                v["memory_limit_mb"] = serde_json::json!(limit_sum);
            }
        }
    }
    v
}

/// Liveness probe — returns 200 as soon as the server is accepting
/// connections. Used by process managers that embed `cortiq serve` (e.g.
/// a gateway spawning it as a local model server) to know when it is ready.
/// Also advertises the loaded model's capabilities so managers can route
/// capability-gated traffic (tool calling) without manual configuration:
/// tools are "supported" when the model's chat template has a tools branch.
async fn healthz(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({"status": "ok", "capabilities": capabilities(&st)}))
}

/// The server's state for a person or a script: the model, its context, what
/// runs now and since when. Never waits for a running generation.
async fn health(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let status = st.runtime.status().await;
    let totals = st.monitor.snapshot();
    Json(serde_json::json!({
        "status": "ok",
        "loaded": true,
        "version": env!("CARGO_PKG_VERSION"),
        "model": st.model_id(),
        "context_window": st.info.context_window,
        "device": device(&st, &status),
        "uptime_seconds": status.performance.uptime_seconds,
        "slots": {"total": st.slots.n_slots(), "busy": st.slots.busy(), "waiting": (totals.running as usize).saturating_sub(st.slots.busy())},
        "requests": {"running": totals.running, "total": totals.totals.requests, "failed": totals.totals.failed},
        "capabilities": capabilities(&st)
    }))
}

/// llama-server's `/props`, which its clients ask for the window, the slots and the chat template.
async fn props(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "default_generation_settings": {"n_ctx": st.info.context_window},
        "total_slots": st.slots.n_slots(),
        "model_alias": st.model_id(),
        "chat_template": st.tokenizer.chat_template,
        "build_info": format!("cortiq {}", env!("CARGO_PKG_VERSION")),
        "capabilities": capabilities(&st),
    }))
}

/// An unknown address, with the one the client most likely meant: a base URL
/// without `/v1` (or with it twice) is the usual slip.
async fn no_such_address(uri: axum::http::Uri) -> axum::response::Response {
    use axum::response::IntoResponse;
    let path = uri.path();
    let known = ["/chat/completions", "/completions", "/responses", "/conversations", "/models"];
    let hint = match known.iter().find(|k| path.ends_with(*k)) {
        Some(k) => format!("; did you mean /v1{k}? The client's base URL ends in /v1"),
        None => String::new(),
    };
    let body = serde_json::json!({"error": {
        "message": format!("no address {path} on this server{hint}"),
        "type": "invalid_request_error",
    }});
    (axum::http::StatusCode::NOT_FOUND, Json(body)).into_response()
}

/// The largest request: a conversation carries its pictures in every turn, and axum's own limit is 2 MB.
const REQUEST_BODY: usize = 64 << 20;

/// Build the full router with all endpoints.
pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/health", get(health))
        .route("/props", get(props))
        .route("/v1/realtime", get(realtime::upgrade))
        .merge(openai::routes().merge(responses::routes()).layer(axum::extract::DefaultBodyLimit::max(REQUEST_BODY)))
        .merge(api::routes())
        .merge(dashboard::routes())
        .merge(settings::routes())
        .merge(tuning::routes())
        .merge(media::routes(state.studio.clone()))
        .fallback(no_such_address)
        .layer(axum::middleware::from_fn_with_state(state.clone(), monitor::watch))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

#[cfg(test)]
mod info_tests {
    use super::*;

    #[test]
    fn a_model_id_is_the_file_name() {
        for (path, id) in [
            ("models/Qwen4-35B-A3B-q4tp.cmf", "Qwen4-35B-A3B-q4tp"),
            ("/a/b/big-00001-of-00004.cmf", "big"),
            ("one-of-us.cmf", "one-of-us"),
            ("plain", "plain"),
        ] {
            assert_eq!(model_id_of(path), id, "{path}");
        }
    }

    #[test]
    fn the_recommended_answer_leaves_room() {
        let out = |context_window| ServerInfo { context_window, ..ServerInfo::default() }.max_output();
        assert_eq!((out(200_000), out(32_768), out(8_192), out(0)), (32_768, 8_192, 2_048, 1));
    }
}

#[cfg(test)]
mod pool_tests {
    use super::least_busy_first;

    #[test]
    fn a_request_goes_to_the_least_busy_card() {
        let cards = [0, 1, 0, 1];
        assert_eq!(least_busy_first(&cards, &[false; 4]), [0, 1, 2, 3]);
        assert_eq!(least_busy_first(&cards, &[false, false, true, false]), [1, 3, 0, 2]);
        assert_eq!(least_busy_first(&cards, &[true, true, false, false]), [0, 1, 2, 3]);
    }
}
