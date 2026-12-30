//! OpenAI-compatible API endpoints, backed by the real inference
//! pipeline. Generation runs in `spawn_blocking` behind a Mutex — a
//! panic inside the pipeline becomes a 500, never a dead process.

#[path = "field_chat.rs"]
mod field_chat;

use crate::AppState;
use crate::monitor::Ticket;
use crate::streaming::{self, ChatStream};
use crate::tool_calls::{
    MiniMaxM3Stream, ToolHoldback, call_arguments, extract_minimax_m3_response, extract_tool_calls,
};
use axum::{
    Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Json, Response},
    routing::{get, post},
};
use cortiq_core::TaskMask;
use cortiq_engine::SamplerConfig;
use cortiq_engine::dsv41_encoding::{self, EncodeOptions, ReasoningEffort, ThinkingMode};
use cortiq_engine::dsv41_vision::{self, VisionConfig};
use cortiq_engine::lookup::{LookupAnswer, LookupMode, LookupOutcome};
use cortiq_engine::pipeline::GenerateResult;
use cortiq_engine::router::{PromptFrame, RouteDecision};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Register OpenAI-compatible routes.
pub fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/system_one", post(system_one))
}

// ─── d1 System One ─────────────────────────────────────────

/// One media item of a System One request as a source record: a string (a
/// path, URL or `data:` URL), `{"type": "image", "url" | "path" | "image": ..}`
/// or the OpenAI `{"type": "image_url", "image_url": {"url": ..}}`.
fn system_one_media(item: &serde_json::Value) -> Result<serde_json::Value, String> {
    if let Some(s) = item.as_str() {
        return Ok(serde_json::json!({"url": s}));
    }
    let kind = item.get("type").and_then(|v| v.as_str()).unwrap_or("image");
    if kind != "image" && kind != "image_url" {
        return Err(format!("media of type {kind:?} are not supported (pictures and audio clips)"));
    }
    let src = item
        .get("image_url")
        .and_then(|v| v.get("url").or(Some(v)))
        .or_else(|| item.get("url"))
        .or_else(|| item.get("path"))
        .or_else(|| item.get("image"))
        .and_then(|v| v.as_str())
        .ok_or("a picture needs a url, path or image field")?;
    Ok(serde_json::json!({"url": src}))
}

/// d1 decision models (Liquid's System One API): `{"state": text | JSON |
/// null, "questions": {name: question}, "media": [picture, ...]}` →
/// `{"answers": {name: answer}, "usage": {...}}`, one forward pass.
async fn system_one(State(state): State<Arc<AppState>>, Json(body): Json<serde_json::Value>) -> Response {
    let model = state.runtime.model();
    if !cortiq_engine::d1::is_d1(model) {
        return error_response(StatusCode::BAD_REQUEST, "this model is not a d1 decision model");
    }
    let d1 = match cortiq_engine::d1::D1::shared(model) {
        Ok(d) => d,
        Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    let Some(questions) = body.get("questions").and_then(|v| v.as_object()).cloned() else {
        return error_response(StatusCode::BAD_REQUEST, "\"questions\" is an object of named questions");
    };
    let (mut images, mut audios) = (Vec::new(), Vec::new());
    for item in body.get("media").and_then(|v| v.as_array()).into_iter().flatten() {
        let kind = item.get("type").and_then(|v| v.as_str()).unwrap_or("image");
        if matches!(kind, "audio" | "input_audio" | "audio_url") {
            let src = item.get("input_audio").or_else(|| item.get("audio_url")).or_else(|| item.get("audio"));
            audios.push(src.cloned().unwrap_or_else(|| item.clone()));
            continue;
        }
        match system_one_media(item) {
            Ok(v) => images.push(v),
            Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
        }
    }
    let req = cortiq_engine::d1::Request {
        state: body.get("state").cloned().unwrap_or(serde_json::Value::Null),
        questions,
        images,
        audios,
    };
    let slot = state.slots.acquire().await;
    let out = tokio::task::spawn_blocking(move || {
        cortiq_engine::gpu::set_current_device(slot.device);
        d1.system_one(&slot.pipe, &req)
    })
    .await;
    match out {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => error_response(StatusCode::BAD_REQUEST, e),
        Err(e) => {
            tracing::error!("system_one failed: {e}");
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "system_one failed")
        }
    }
}

// ─── Models ──────────────────────────────────────────────

#[derive(Serialize)]
struct ModelsResponse {
    object: String,
    data: Vec<ModelEntry>,
}

#[derive(Serialize)]
struct ModelEntry {
    id: String,
    object: String,
    created: u64,
    owned_by: String,
    /// The server's context, under the two names clients look for
    /// (OpenRouter's and vLLM's).
    context_length: usize,
    max_model_len: usize,
    max_output_tokens: usize,
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list".to_string(),
        data: vec![ModelEntry {
            id: state.model_id(),
            object: "model".to_string(),
            created: chrono::Utc::now().timestamp() as u64,
            owned_by: "cortiq".to_string(),
            context_length: state.info.context_window,
            max_model_len: state.info.context_window,
            max_output_tokens: state.info.max_output(),
        }],
    })
}

// ─── Shared types ────────────────────────────────────────

#[derive(Default, Deserialize, Serialize, Clone)]
pub(crate) struct ChatMessage {
    pub(crate) role: String,
    /// Nullable: an assistant turn that made tool calls has
    /// `content: null` in the OpenAI shape, and a required field here
    /// 422'd the whole conversation on the SECOND request of every
    /// agent loop — the one that carries the history.
    #[serde(default)]
    pub(crate) content: Option<MessageContent>,
    /// Assistant history: the calls it made, echoed back by the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tool_calls: Option<serde_json::Value>,
    /// `role: "tool"` results reference the call they answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
    /// Harmony/V4.1 assistant history carries reasoning separately from its
    /// user-visible summary. Preserve it across the next request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) response_format: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) task: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) wo_eos: Option<bool>,
}

impl ChatMessage {
    pub(crate) fn system(text: &str) -> Self {
        Self { role: "system".into(), content: Some(MessageContent::Text(text.into())), ..Self::default() }
    }
}

/// `content` in the shape clients actually send it.
///
/// The OpenAI schema allows a bare string OR an array of typed blocks, and
/// coding assistants (Cline, Roo/Zoo Code) switch to the array form as soon
/// as they attach file context or a system preamble. A `String`-only field
/// rejected those with `422 Failed to deserialize the JSON body ... expected
/// a string` before the model was ever reached — which is why the admin
/// playground worked (flat prompt) and the IDE did not.
///
/// Untagged: serde tries the string first, then the block list.
#[derive(Deserialize, Serialize, Clone)]
#[serde(untagged)]
pub(crate) enum MessageContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

/// One block of a structured `content` array. Deliberately permissive —
/// every field optional, unknown fields ignored — so a new block type from
/// some future client degrades to "no text" instead of a 422.
#[derive(Deserialize, Serialize, Clone)]
pub(crate) struct ContentBlock {
    #[serde(default, rename = "type", skip_serializing_if = "Option::is_none")]
    pub(crate) kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) text: Option<String>,
    /// Image URL/source and future content block fields survive the initial
    /// deserialization; the V4.1 encoder consumes these records verbatim.
    #[serde(flatten)]
    pub(crate) extra: serde_json::Map<String, serde_json::Value>,
}

impl MessageContent {
    /// Flatten to the plain prompt text the pipeline consumes. Text blocks
    /// join with newlines, in order; non-text blocks (images and friends)
    /// contribute nothing rather than failing the turn.
    pub(crate) fn text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Blocks(bs) => bs
                .iter()
                .filter_map(|b| b.text.as_deref())
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    pub(crate) fn to_value(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or_else(|_| serde_json::Value::String(self.text()))
    }
}

impl From<String> for MessageContent {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

#[derive(Deserialize)]
pub(crate) struct CortiqExtension {
    pub(crate) task: Option<String>,
    /// Cortiq classifier mode: score these single-token labels at the next
    /// position and normalize only across them. This is the exact confidence
    /// used by binary/multiclass skills; no sampled generation is involved.
    #[serde(default)]
    pub(crate) class_tokens: Option<Vec<String>>,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

#[derive(Serialize)]
struct CortiqResponseMeta {
    task_used: String,
    sparsity: f32,
    active_layers: usize,
    execution_mode: String,
    tokens_per_second: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    classification: Option<ClassTokenClassification>,
}

#[derive(Serialize)]
struct ClassTokenScore {
    token: String,
    token_id: u32,
    logit: f32,
    probability: f32,
}

#[derive(Serialize)]
struct ClassTokenClassification {
    label: String,
    confidence: f32,
    scores: Vec<ClassTokenScore>,
}

/// Read a binary decision policy carried by the loaded CMF skill record.
/// A model with several skills is only unambiguous when every declared
/// threshold agrees; otherwise the endpoint keeps its historical argmax.
fn model_decision_threshold(state: &AppState) -> Option<f32> {
    let mut thresholds = state
        .runtime
        .model()
        .header
        .skills
        .iter()
        .filter_map(|skill| {
            skill
                .quality
                .as_ref()
                .and_then(|quality| quality.get("decision_threshold"))
                .and_then(serde_json::Value::as_f64)
                .map(|value| value as f32)
        });
    let first = thresholds.next()?;
    if !first.is_finite() || !(0.0..=1.0).contains(&first) {
        return None;
    }
    if thresholds.all(|value| value.is_finite() && (0.0..=1.0).contains(&value) && value == first) {
        Some(first)
    } else {
        None
    }
}

#[derive(Serialize)]
struct ApiError {
    error: ApiErrorBody,
}

#[derive(Serialize)]
struct ApiErrorBody {
    message: String,
    r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    code: Option<&'static str>,
}

pub(crate) fn error_response(status: StatusCode, message: impl Into<String>) -> Response {
    coded_error(status, message, None)
}

/// 400 for a prompt that fills the context, where the context is what the card has room for. Nothing is allocated for it.
pub(crate) fn too_long(info: &crate::ServerInfo, tokens: usize) -> Option<Response> {
    (info.hard_window && tokens >= info.context_window).then(|| {
        let message = format!("This model's maximum context length is {} tokens. However, your messages resulted in {tokens} tokens.", info.context_window);
        coded_error(StatusCode::BAD_REQUEST, message, Some("context_length_exceeded"))
    })
}

/// 429 when `CMF_SERVE_QUEUE` requests (64) wait for a slot already: better said at once than after minutes in the line.
pub(crate) fn crowded(state: &AppState) -> Option<Response> {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("CMF_SERVE_QUEUE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64));
    // this one is counted already
    let waiting = state.monitor.running().saturating_sub(1).saturating_sub(state.slots.busy());
    (waiting >= most).then(|| {
        let message = format!("{waiting} requests wait for {} slots already, try again later", state.slots.n_slots());
        let mut resp = coded_error(StatusCode::TOO_MANY_REQUESTS, message, Some("server_busy"));
        resp.headers_mut().insert(axum::http::header::RETRY_AFTER, axum::http::HeaderValue::from_static("5"));
        resp
    })
}

fn coded_error(status: StatusCode, message: impl Into<String>, code: Option<&'static str>) -> Response {
    (
        status,
        Json(ApiError {
            error: ApiErrorBody {
                message: message.into(),
                r#type: "invalid_request_error".to_string(),
                code,
            },
        }),
    )
        .into_response()
}

/// `CMF_ROUTE_PROFILE=1`: stage times of a routed request on stderr.
fn route_profile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_ROUTE_PROFILE").as_deref() == Ok("1"))
}

/// The router-v2 decision of a request and the lane that runs it
/// (`None` lane = the backbone slots). Without a router policy, or without
/// a text to route on, nothing is decided.
/// A routed request's decision, the lane that runs it (`None` = the
/// backbone slots) and the φ probe's prefix the lane may start from.
type Routed = (Option<RouteDecision>, Option<Arc<crate::PipelinePool>>, Option<cortiq_engine::ProbePrefix>);

/// What the lookup pre-pass decided before the prompt was rendered, with
/// the φ probe's prefix for the lane.
pub(crate) type PreDecision = (RouteDecision, Option<cortiq_engine::ProbePrefix>);

async fn route_request(
    state: &Arc<AppState>,
    route_text: Option<(String, PromptFrame)>,
    route_system: Option<String>,
    pre: Option<PreDecision>,
) -> Result<Routed, Response> {
    let Some(router) = state.routing.clone() else {
        return Ok((None, None, None));
    };
    let decided_here = pre.is_none();
    let outcome = match (pre, route_text) {
        // Decided by the lookup pre-pass (before the prompt was rendered):
        // only the lane is looked up here.
        (Some((d, prefix)), _) => {
            tokio::task::spawn_blocking(move || {
                let lane = router.lane(&d.target);
                (d, lane, prefix)
            })
            .await
        }
        (None, Some((text, frame))) => {
            tokio::task::spawn_blocking(move || {
                // The decision, then the chosen skill's prompt contract
                // against the frame this request generates in (PHI-1/PHI-2).
                let t0 = std::time::Instant::now();
                let (d, prefix) = router.decide_framed_system_prefix(route_system.as_deref(), &text, frame);
                let t1 = t0.elapsed();
                let lane = router.lane(&d.target);
                if route_profile() {
                    eprintln!(
                        "route-profile: decide {:.1} ms, lane {:.1} ms, probe prefix {}",
                        t1.as_secs_f64() * 1e3,
                        (t0.elapsed() - t1).as_secs_f64() * 1e3,
                        prefix.as_ref().map_or(0, |p| p.len())
                    );
                }
                (d, lane, prefix)
            })
            .await
        }
        (None, None) => return Ok((None, None, None)),
    };
    match outcome {
        Ok((d, Ok(lane), prefix)) => {
            if decided_here {
                tracing::info!("{}", d.describe());
            }
            Ok((Some(d), lane, prefix))
        }
        Ok((d, Err(e), _)) => {
            tracing::error!("{} — lane failed: {e}", d.describe());
            Err(error_response(StatusCode::INTERNAL_SERVER_ERROR, e))
        }
        Err(join_err) => {
            tracing::error!("routing task panicked: {join_err}");
            Err(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "routing failed",
            ))
        }
    }
}

/// The lookup mode the server runs under (`serve --lookup-mode`,
/// `CMF_LOOKUP_MODE`; `answer` without a router).
pub(crate) fn lookup_mode_of(state: &AppState) -> LookupMode {
    state
        .routing
        .as_ref()
        .map(|r| r.lookup_mode())
        .unwrap_or_default()
}

/// `x_cortiq_route`: the decision's summary, plus the lookup fields
/// (`lookup_hit`, `lookup_key`, `field`, `lookup_lang`, `lookup_mode`)
/// when the request took the lookup pre-pass.
pub(crate) fn route_json(
    decision: Option<&RouteDecision>,
    lookup: Option<&LookupOutcome>,
    mode: LookupMode,
) -> Option<serde_json::Value> {
    let mut v = decision?.summary_json();
    if let Some(o) = lookup {
        o.annotate(&mut v, mode);
    }
    Some(v)
}

/// The lookup pre-pass of a routed request (spec §9.5.2): when the file
/// carries a `lookup` record, the decision is made HERE — before the
/// prompt is rendered — so that a hit can answer from the table (`answer`)
/// or prepend the card to the last user message (`context`). The
/// decision (φ) is made on `route_text` — the last user message — and, for
/// a router that reads it, on the system turn (`route_system`); the key
/// is searched in it first and then in `earlier` — the previous user
/// turns, most recent first (the chat endpoint passes up to
/// `lookup::MEMORY_TURNS - 1`; `/v1/completions` none): a chat that named
/// the plant two turns ago still answers about it (`lookup_turn`). `None`
/// = nothing to pre-decide: no router, no text to route on, no lookup
/// record, or a V4.1 file (which never routes) — the decision then
/// happens in [`run_generation`] as before.
async fn lookup_prepass(
    state: &Arc<AppState>,
    route_text: Option<&(String, PromptFrame)>,
    route_system: Option<&str>,
    earlier: &[String],
) -> Result<Option<(PreDecision, LookupOutcome)>, Response> {
    let (Some(router), Some((text, frame))) = (state.routing.clone(), route_text) else {
        return Ok(None);
    };
    if !router.has_lookups() || state.runtime.model().arch().deepseek_v41.is_some() {
        return Ok(None);
    }
    let (text, frame) = (text.clone(), *frame);
    let system = route_system.map(str::to_string);
    let earlier: Vec<String> = earlier.to_vec();
    match tokio::task::spawn_blocking(move || {
        let turns: Vec<&str> = std::iter::once(text.as_str())
            .chain(earlier.iter().map(String::as_str))
            .collect();
        router.decide_lookup_turns_system(system.as_deref(), &turns, frame)
    })
    .await
    {
        Ok(Ok((d, o, prefix))) => {
            tracing::info!("{}", d.describe());
            if let Some(line) = o.describe() {
                tracing::info!("{line}");
            }
            Ok(Some(((d, prefix), o)))
        }
        Ok(Err(e)) => {
            tracing::error!("lookup: {e}");
            Err(error_response(StatusCode::INTERNAL_SERVER_ERROR, e))
        }
        Err(join_err) => {
            tracing::error!("routing task panicked: {join_err}");
            Err(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "routing failed",
            ))
        }
    }
}

/// `context` mode: the reference card goes in front of the LAST user
/// message (the one the request was routed on).
fn prepend_card_to_last_user(messages: &mut [ChatMessage], card: &str) {
    if let Some(m) = messages.iter_mut().rev().find(|m| m.role == "user") {
        let text = m.content.as_ref().map(MessageContent::text).unwrap_or_default();
        m.content = Some(MessageContent::Text(cortiq_engine::lookup::context_prompt(
            card, &text,
        )));
    }
}

enum DirectReply<'a> {
    Text(&'a str),
    Proposal(serde_json::Value),
}

// The file can supply text or a proposed call, never an implementation. Only
// consider the current, plain user turn (never a tool result or a past turn).
fn portable_reply<'a>(
    memory: &'a cortiq_engine::portable::Memory,
    req: &ChatCompletionsRequest,
) -> Option<DirectReply<'a>> {
    let last = req.messages.last()?;
    if last.role != "user" || last.tool_calls.is_some() || req.cortiq.is_some() {
        return None;
    }
    let MessageContent::Text(text) = last.content.as_ref()? else {
        return None;
    };
    if !matches!(req.tool_choice.as_ref(), None | Some(serde_json::Value::String(_)))
        || !matches!(req.tool_choice.as_ref().and_then(|v| v.as_str()), None | Some("none" | "auto"))
    {
        return None;
    }
    if let Some(answer) = memory.answer(text) {
        return Some(DirectReply::Text(answer));
    }
    let (tool, args) = memory.proposal(text)?;
    tool.accepts(req.effective_tools()?).then(|| DirectReply::Proposal(serde_json::json!({
        "type":"function", "id":format!("call_{}",uuid::Uuid::new_v4().simple()),
        "function":{"name":tool.name, "arguments":args.to_string()}
    })))
}

/// `answer` mode: the table's text is the assistant message — nothing is
/// generated. Streams as the four-chunk SSE shape (role, content, usage
/// with `x_cortiq_route`, finish) when the client asked to stream.
async fn lookup_answer_response(
    req: &ChatCompletionsRequest,
    request_id: String,
    created: u64,
    route: Option<serde_json::Value>,
    answer: DirectReply<'_>,
    prompt_tokens: u32,
) -> Response {
    let finish = match answer {
        DirectReply::Text(_) => "stop",
        DirectReply::Proposal(_) => "tool_calls",
    };
    if req.stream {
        let (tx, stream) = ChatStream::new(8);
        let _ = tx
            .send(streaming::StreamChunk {
                id: request_id.clone(),
                object: "chat.completion.chunk".to_string(),
                created,
                model: req.model.clone(),
                choices: vec![streaming::StreamChoice {
                    index: 0,
                    delta: streaming::StreamDelta {
                        role: Some("assistant".to_string()),
                        content: None,
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
                x_cortiq_route: None,
                timings: None,
            })
            .await;
        let delta = match answer {
            DirectReply::Text(text) => streaming::token_chunk(&request_id, &req.model, text, created),
            DirectReply::Proposal(mut call) => {
                call["index"] = serde_json::json!(0);
                streaming::tool_calls_chunk(&request_id, &req.model, serde_json::json!([call]), created)
            }
        };
        let _ = tx.send(delta).await;
        let mut usage = streaming::usage_chunk(&request_id, &req.model, created, prompt_tokens, 0);
        usage.x_cortiq_route = route;
        let _ = tx.send(usage).await;
        let _ = tx
            .send(streaming::finish_chunk(&request_id, &req.model, finish, created))
            .await;
        drop(tx);
        return stream.into_sse().into_response();
    }
    Json(ChatCompletionsResponse {
        id: request_id,
        object: "chat.completion".to_string(),
        created,
        model: req.model.clone(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content: match answer {
                    DirectReply::Text(text) => Some(text.to_string().into()),
                    DirectReply::Proposal(_) => None,
                },
                tool_calls: match answer {
                    DirectReply::Text(_) => None,
                    DirectReply::Proposal(call) => Some(serde_json::json!([call])),
                },
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                response_format: None,
                task: None,
                wo_eos: None,
            },
            finish_reason: finish.to_string(),
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens: 0,
            total_tokens: prompt_tokens,
        },
        timings: None,
        cortiq: None,
        x_cortiq_route: route,
    })
    .into_response()
}

/// Cooperative cancellation guard: if the request handler future is dropped
/// (e.g., client disconnected mid-prefill or mid-decode) before `spawn_blocking`
/// completes, signal the pipeline to abort instead of finishing orphaned work.
struct CancelOnDrop {
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    armed: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Check whether CUDA entered an unrecoverable sticky error state (e.g.
/// `CUDA_ERROR_ILLEGAL_ADDRESS`). When fatal, schedule a clean non-zero exit
/// so a supervisor (`systemd` `Restart=on-failure`) restarts the server instead
/// of leaving it hung at GPU 0%.
fn maybe_exit_on_poisoned_cuda(ticket: Option<&Ticket>) -> Option<Response> {
    let reason = cortiq_engine::gpu::cuda_poisoned()?;
    let msg = format!("CUDA context entered an unrecoverable error state ({reason}); restarting server");
    tracing::error!("{msg}");
    if let Some(t) = ticket {
        t.failed(&msg);
    }
    if std::env::var("CMF_CUDA_EXIT_ON_FATAL").as_deref() != Ok("0") {
        static EXIT_ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        EXIT_ONCE.get_or_init(|| {
            let _ = std::thread::Builder::new()
                .name("cuda-fatal-exit".into())
                .spawn(|| {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    std::process::exit(70);
                });
        });
    }
    Some(error_response(StatusCode::INTERNAL_SERVER_ERROR, msg))
}

/// Run one generation on the shared pipeline (blocking thread).
/// Returns the result, wall-clock milliseconds and the router-v2 decision
/// (`route_text` = the text a router-v2 file routes on: the last user
/// message; `pre_decision` = the decision the lookup pre-pass already
/// made, when the file carries a lookup record). Multimodal requests
/// (V4.1 image prompts, MiMo media rows) never route.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_generation(
    state: Arc<AppState>,
    prompt_ids: Vec<u32>,
    vl_inputs: Option<dsv41_vision::PreparedVlInputs>,
    mimo_rows: Option<Vec<f32>>,
    // SenseNova-Loop image prompt: the rows' MRoPE positions.
    mrope: Option<Vec<[i64; 3]>>,
    // Qwen4-35B-A3B image prompt: the tower's rows of its pads and the prompt's MRoPE positions.
    q4_media: Option<std::sync::Arc<cortiq_engine::qwen4_vision::Media>>,
    nc_media: Option<std::sync::Arc<cortiq_engine::nemochonk_vision::Media>>,
    // GLM-5.4 and Hy4-flash: a prompt's picture rows and positions.
    glm_media: Option<std::sync::Arc<cortiq_engine::glm_loop::Media>>,
    max_tokens: usize,
    mask: Option<TaskMask>,
    sampler_config: SamplerConfig,
    // The functions the request offers: an Embryo reply calls only these.
    tools: Option<Vec<serde_json::Value>>,
    on_token: Option<cortiq_engine::TokenCallback>,
    route_text: Option<(String, PromptFrame)>,
    route_system: Option<String>,
    pre_decision: Option<PreDecision>,
    ticket: Option<Ticket>,
) -> Result<(GenerateResult, f64, Option<RouteDecision>, streaming::Timings), Response> {
    if let Some(resp) = maybe_exit_on_poisoned_cuda(ticket.as_ref()) {
        return Err(resp);
    }
    let started = std::time::Instant::now();
    let think_close = think_limit(&state, &prompt_ids, max_tokens);
    // The first new token closes the prompt's time, as llama-server counts it.
    let first = std::sync::Arc::new(std::sync::OnceLock::<std::time::Instant>::new());
    let mut inner = on_token;
    let first_cb = first.clone();
    let seen = ticket.clone();
    if let Some(t) = &ticket {
        t.prompt(prompt_ids.len());
    }
    let on_token: Option<cortiq_engine::TokenCallback> = Some(Box::new(move |t: &str| {
        let _ = first_cb.get_or_init(std::time::Instant::now);
        if let Some(s) = &seen {
            s.token();
        }
        inner.as_mut().map_or(true, |cb| cb(t))
    }));
    // The organism's day side: idle marker + OOD buffer (CMF_OOD_DIR).
    crate::ood::touch_last_request();
    let ood_on = crate::ood::ood_dir().is_some();
    let ood_state = state.clone();

    // Router v2: decide on the dedicated probe pipeline, then run on the
    // chosen lane (a skill lane is a pool of pipelines loaded with the
    // skill; the backbone lane is `slots`). No slot ever switches skills.
    let (route_text, pre_decision) = if vl_inputs.is_none() && mimo_rows.is_none() && q4_media.is_none() && nc_media.is_none() && glm_media.is_none() {
        (route_text, pre_decision)
    } else {
        (None, None)
    };
    let routing = std::time::Instant::now();
    let (decision, lane, probe_prefix) = route_request(&state, route_text, route_system, pre_decision).await?;
    let routing = routing.elapsed();
    let ood_decision = decision.clone();

    // Check a pipeline slot out for this generation: up to
    // `slots` requests decode concurrently, the rest queue here.
    let mut slot = match &lane {
        Some(pool) => pool.acquire().await,
        None => state.slots.acquire().await,
    };
    let remote = if lane.is_some() {
        None
    } else {
        state.remote.clone()
    };
    let cancel = std::sync::Arc::clone(&slot.pipe.cancel);
    cancel.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut cancel_guard = CancelOnDrop { cancel, armed: true };
    let outcome = tokio::task::spawn_blocking(move || {
        if ood_on {
            let text = ood_state.tokenizer.decode(&prompt_ids);
            match &ood_decision {
                // Decided already: no second φ prefill on this slot.
                Some(d) => crate::ood::record_decision(d, &prompt_ids, &text),
                None if ood_state.routing.is_some() => {}
                None => {
                    let p = &mut *slot.pipe;
                    crate::ood::record_if_ood(ood_state.runtime.model(), p, &prompt_ids, &text);
                }
            }
        }
        // Replica mode: the compute happens HERE, on a blocking-pool
        // thread that never saw the pin `acquire` set on the async
        // thread. Pin it again or every replica quietly shares card 0
        // (measured: 400 tokens across two "replicas" ran 103 tok/s,
        // exactly one card's worth, with the second card at 17 MB).
        cortiq_engine::gpu::set_current_device(slot.device);
        let p = &mut *slot.pipe;
        // A pooled pipeline must not inherit sampling state or RNG position
        // from the request that previously occupied this slot.
        p.set_sampler_config(sampler_config);
        p.set_think_close(think_close.map(|c| c.0), think_close.and_then(|c| c.1));
        if let Some(tools) = &tools {
            p.set_call_guard(tools);
        }
        let mut read_from = std::time::Instant::now();
        // Positions whose first layers the router's probe read for this very request.
        let mut probed = 0;
        // A path that does not count its prompt rows reads them all.
        p.last_prefill_tokens = usize::MAX;
        let out = match remote {
            Some(rm) => {
                if vl_inputs.is_some() || mimo_rows.is_some() || q4_media.is_some() || nc_media.is_some() || glm_media.is_some() {
                    return Err(
                        "V4.1 multimodal generation is not supported with a network-split pipeline"
                            .to_string(),
                    );
                }
                // Task masks would apply to this side's layers only —
                // refuse rather than run half a mask (same rule as
                // `run --peer`).
                if mask.is_some() {
                    return Err(
                        "this server runs a network split (--peer): task masks are not \
                         supported yet — use task 'general'"
                            .to_string(),
                    );
                }
                let mut rm = rm.lock().expect("remote segment mutex");
                cortiq_net::generate_split(p, &mut rm, &prompt_ids, max_tokens, None, on_token)
                    .map(
                    |(r, st)| {
                        if st.remote_steps > 0 {
                            tracing::info!(
                                "net: prefill {:.0} ms ({} of {} pos) · {} trips · {:.2} ms avg · {:.0}% of decode",
                                st.prefill_s * 1e3,
                                st.prefilled,
                                r.prompt_tokens,
                                st.remote_steps,
                                st.net_s * 1e3 / st.remote_steps as f64,
                                100.0 * st.net_s / st.decode_s.max(1e-9),
                            );
                        }
                        r
                    },
                )
            }
            None => match vl_inputs.as_ref() {
                Some(inputs) => p.generate_from_vl(inputs, max_tokens, mask.as_ref(), on_token),
                None if q4_media.is_some() => {
                    let media = q4_media.clone().expect("checked");
                    p.generate_qwen4_media(&prompt_ids, media, max_tokens, mask.as_ref(), on_token)
                }
                None if nc_media.is_some() => {
                    let media = nc_media.clone().expect("checked");
                    p.generate_nemochonk_media(&prompt_ids, media, max_tokens, mask.as_ref(), on_token)
                }
                None if glm_media.is_some() => {
                    let media = glm_media.clone().expect("checked");
                    p.generate_glm_media(&prompt_ids, media, max_tokens, mask.as_ref(), on_token)
                }
                None => match mimo_rows.as_deref() {
                    Some(rows) => {
                        p.prompt_mrope = mrope.clone();
                        p.generate_from_embeds(&prompt_ids, rows, max_tokens, mask.as_ref(), on_token)
                    }
                    None => {
                        // The φ probe ran this prompt's head through the
                        // layers every lane shares: start from there.
                        if let Some(pp) = probe_prefix.as_ref().filter(|_| mask.is_none()) {
                            let t0 = std::time::Instant::now();
                            let took = p.adopt_probe_prefix(pp, &prompt_ids);
                            if took {
                                probed = pp.len();
                                read_from = read_from.checked_sub(routing).unwrap_or(read_from);
                            }
                            if route_profile() {
                                eprintln!(
                                    "route-profile: probe prefix {} of {} positions {} ({:.1} ms)",
                                    pp.len(),
                                    prompt_ids.len(),
                                    if took { "adopted" } else { "not adopted" },
                                    t0.elapsed().as_secs_f64() * 1e3
                                );
                            }
                        }
                        p.generate_from_ids(&prompt_ids, max_tokens, mask.as_ref(), on_token)
                    }
                },
            },
        };
        let end = std::time::Instant::now();
        out.map(|r| {
            // They were read now, not found in the cache.
            let read = p.last_prefill_tokens.saturating_add(probed).min(r.prompt_tokens);
            let first = first.get().copied().unwrap_or(end);
            let ms = |a: std::time::Instant, b: std::time::Instant| b.duration_since(a).as_secs_f64() * 1000.0;
            let mut t = streaming::Timings::new(r.prompt_tokens - read, read, ms(read_from, first), r.tokens_generated, ms(first, end));
            t.queue_ms = read_from.saturating_duration_since(started).as_secs_f64() * 1000.0;
            (r, t)
        })
    })
    .await;
    cancel_guard.armed = false;

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if let Some(resp) = maybe_exit_on_poisoned_cuda(ticket.as_ref()) {
        return Err(resp);
    }
    match outcome {
        Ok(Ok((mut result, timings))) => {
            for line in timings.lines() {
                tracing::info!("{line}");
            }
            // The API's word for a reply cut at its limit: a client that looks
            // for a truncated answer knows no other.
            if result.finish_reason == "max_tokens" {
                result.finish_reason = "length".into();
            }
            if let Some(t) = &ticket {
                t.generated(result.prompt_tokens, &timings, &result.finish_reason);
            }
            Ok((result, elapsed_ms, decision, timings))
        }
        Ok(Err(e)) => {
            if let Some(t) = &ticket {
                t.failed(&e);
            }
            Err(error_response(StatusCode::BAD_REQUEST, e))
        }
        Err(join_err) => {
            tracing::error!("generation task panicked: {join_err}");
            if let Some(t) = &ticket {
                t.failed("generation failed");
            }
            Err(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "generation failed",
            ))
        }
    }
}

/// One prefill, then an exact softmax restricted to caller-declared labels.
/// A market skill can therefore return both UP/DOWN and a reproducible
/// confidence coefficient without sampling or parsing free-form text.
async fn run_classification(
    state: Arc<AppState>,
    prompt_ids: Vec<u32>,
    mask: Option<TaskMask>,
    labels: Vec<(String, u32)>,
    decision_threshold: Option<f32>,
) -> Result<(ClassTokenClassification, f64), Response> {
    if state.remote.is_some() {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "class-token scoring is not available with --peer",
        ));
    }
    let started = std::time::Instant::now();
    let mut slot = state.slots.acquire().await;
    let cancel = std::sync::Arc::clone(&slot.pipe.cancel);
    cancel.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut cancel_guard = CancelOnDrop { cancel, armed: true };
    let outcome = tokio::task::spawn_blocking(move || {
        cortiq_engine::gpu::set_current_device(slot.device);
        // generation's batched prompt path; the per-position walk if it declines
        let logits = match slot.pipe.prompt_next_logits(&prompt_ids, mask.as_ref()) {
            Ok(l) => l,
            Err(e) => {
                tracing::warn!("class-token scoring: {e}; walking the prompt per position");
                slot.pipe.prefill_next_logits(&prompt_ids, mask.as_ref())
            }
        };
        let selected: Vec<f32> = labels.iter().map(|(_, id)| logits[*id as usize]).collect();
        let max = selected.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let denom: f32 = selected.iter().map(|value| (*value - max).exp()).sum();
        let probabilities: Vec<f32> = selected
            .iter()
            .map(|logit| (*logit - max).exp() / denom)
            .collect();
        let chosen_index = if let Some(threshold) = decision_threshold.filter(|_| labels.len() == 2)
        {
            if probabilities[1] >= threshold { 1 } else { 0 }
        } else {
            probabilities
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .map(|(index, _)| index)
                .unwrap_or(0)
        };
        let chosen_label = labels[chosen_index].0.clone();
        let chosen_confidence = probabilities[chosen_index];
        let mut scores: Vec<ClassTokenScore> = labels
            .into_iter()
            .zip(selected)
            .zip(probabilities)
            .map(
                |(((token, token_id), logit), probability)| ClassTokenScore {
                    token,
                    token_id,
                    logit,
                    probability,
                },
            )
            .collect();
        scores.sort_by(|left, right| right.probability.total_cmp(&left.probability));
        ClassTokenClassification {
            label: chosen_label,
            confidence: chosen_confidence,
            scores,
        }
    })
    .await;
    cancel_guard.armed = false;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if let Some(resp) = maybe_exit_on_poisoned_cuda(None) {
        return Err(resp);
    }
    match outcome {
        Ok(classification) => Ok((classification, elapsed_ms)),
        Err(join_err) => {
            tracing::error!("classification task panicked: {join_err}");
            Err(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "classification failed",
            ))
        }
    }
}

/// Per-request sampler options (vLLM-style extras on top of the OpenAI
/// fields). `temperature: 0` means GREEDY in the `cortiq run --greedy`
/// sense — repetition penalty 1.0 unless the request sets one — so a
/// greedy request takes the speculative fast path (the engine keeps
/// penalized rows on the plain path: a 1.1 penalty measured 2 of 16
/// drafts accepted).
#[derive(Default, Clone, Copy)]
pub(crate) struct SamplerOptions {
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    /// vLLM / llama.cpp extras: top-k (0 or negative = off) and the
    /// min-p floor (0 = off).
    pub(crate) top_k: Option<i64>,
    pub(crate) min_p: Option<f32>,
    pub(crate) seed: Option<u64>,
    pub(crate) repetition_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
}

/// The sampler a request starts from: the engine defaults, overlaid with
/// the file's own recommendation (`header.provenance.sampling`, written by
/// `cortiq convert --sampling`) and the Settings page over it.
pub(crate) fn file_sampler(state: &AppState) -> SamplerConfig {
    let file = SamplerConfig::from_provenance(state.runtime.model().header.provenance.as_ref());
    state.settings.answers().over(file)
}

#[cfg(test)]
fn request_sampler(opts: SamplerOptions) -> Result<SamplerConfig, Response> {
    request_sampler_from(SamplerConfig::default(), opts)
}

pub(crate) fn request_sampler_from(
    base: SamplerConfig,
    opts: SamplerOptions,
) -> Result<SamplerConfig, Response> {
    let SamplerOptions {
        temperature,
        top_p,
        top_k,
        min_p,
        seed,
        repetition_penalty,
        presence_penalty,
    } = opts;
    if temperature.is_some_and(|v| !v.is_finite() || v < 0.0) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "temperature must be finite and >= 0",
        ));
    }
    if top_p.is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v)) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "top_p must be finite and between 0 and 1",
        ));
    }
    if repetition_penalty.is_some_and(|v| !v.is_finite() || v <= 0.0) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "repetition_penalty must be finite and > 0",
        ));
    }
    if presence_penalty.is_some_and(|v| !v.is_finite()) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "presence_penalty must be finite",
        ));
    }
    if min_p.is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v)) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "min_p must be finite and between 0 and 1",
        ));
    }
    let mut config = base;
    if let Some(k) = top_k {
        config.top_k = k.clamp(0, u32::MAX as i64) as u32;
    }
    if let Some(v) = min_p {
        config.min_p = v;
    }
    if let Some(v) = temperature {
        config.temperature = v;
        if v < 1e-6 {
            config.repetition_penalty = 1.0;
        }
    }
    if let Some(v) = top_p {
        config.top_p = v;
    }
    if let Some(v) = repetition_penalty {
        config.repetition_penalty = v;
    }
    if let Some(v) = presence_penalty {
        config.presence_penalty = v;
    }
    config.seed = seed;
    Ok(config)
}

// ─── Chat Completions ────────────────────────────────────

// Audio output belongs only to the chat wire format, not the internal
// request also constructed by /v1/responses.
#[derive(Deserialize)]
struct ChatRequest {
    #[serde(flatten)]
    chat: ChatCompletionsRequest,
    modalities: Option<Vec<String>>,
    audio: Option<serde_json::Value>,
}

impl ChatRequest {
    fn speech(&self) -> Result<bool, &'static str> {
        let modes = self.modalities.as_deref();
        if self.audio.is_none() && (modes.is_none() || modes.is_some_and(|m| m == ["text"])) {
            return Ok(false);
        }
        if !modes.is_some_and(|m| m == ["text", "audio"] || m == ["audio", "text"]) {
            return Err("speech output requires modalities: [\"text\", \"audio\"]");
        }
        // The sole voice is embedded in the model. No custom references,
        // private paths, URLs or output destinations are accepted.
        if self.audio.as_ref() != Some(&serde_json::json!({"voice":"default", "format":"wav"})) {
            return Err("audio must be {\"voice\":\"default\", \"format\":\"wav\"}");
        }
        if self.chat.stream {
            return Err("MiniCPM-o speech does not support stream=true");
        }
        if self.chat.effective_tools().is_some() {
            return Err("MiniCPM-o speech does not support tool calls");
        }
        if self.chat.thinking() == Some(true)
            || self.chat.reasoning_effort.as_ref().is_some_and(|v| {
                !v.as_str().is_some_and(cortiq_engine::dsv41_encoding::effort_asks_for_no_reasoning)
            })
        {
            return Err("MiniCPM-o speech requires direct answer mode (enable_thinking=false)");
        }
        Ok(true)
    }
}

#[derive(Default, Deserialize)]
pub(crate) struct ChatCompletionsRequest {
    pub(crate) model: String,
    pub(crate) messages: Vec<ChatMessage>,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) seed: Option<u64>,
    /// vLLM / llama.cpp extras: top-k (0 or negative = off) and the min-p
    /// floor (0 = off). Absent = the file's sampling defaults, else the
    /// engine's (top-k 40, min-p 0.05).
    #[serde(default)]
    pub(crate) top_k: Option<i64>,
    #[serde(default)]
    pub(crate) min_p: Option<f32>,
    /// vLLM-style extras: multiplicative repetition penalty (the engine
    /// default is 1.1; `temperature: 0` alone makes it 1.0) and a flat
    /// presence penalty on every seen token. llama.cpp's spelling
    /// `repeat_penalty` is accepted too.
    #[serde(default, alias = "repeat_penalty")]
    pub(crate) repetition_penalty: Option<f32>,
    #[serde(default)]
    pub(crate) presence_penalty: Option<f32>,
    /// Absent (and no `max_completion_tokens`): the file's own default
    /// (`convert --sampling max_tokens=N`), else [`default_budget`].
    #[serde(default)]
    pub(crate) max_tokens: Option<u32>,
    /// OpenAI's newer spelling; wins over `max_tokens` when both are sent.
    #[serde(default)]
    pub(crate) max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub(crate) stream: bool,
    /// Reasoning-model switch: `false` renders the chat template with
    /// `enable_thinking=false` (e.g. Qwen3/3.5 prefill an empty <think> block,
    /// so the model answers directly). Absent = the template's default.
    #[serde(default)]
    pub(crate) enable_thinking: Option<bool>,
    /// DeepSeek-V4.1 accepts an integer budget 1..=100 or low/high/max; a
    /// chat template that reads `reasoning_effort` (MiniMax M3, Minico-M1)
    /// gets a string verbatim. Keep JSON at the protocol edge so numeric
    /// values remain integers.
    #[serde(default)]
    pub(crate) reasoning_effort: Option<serde_json::Value>,
    /// vLLM-style alternative: {"enable_thinking": false} — the explicit
    /// top-level field above wins when both are present.
    #[serde(default)]
    pub(crate) chat_template_kwargs: Option<serde_json::Value>,
    /// llama.cpp's switch for where the generic `<think>` dialect's
    /// reasoning goes: `"none"` keeps it inline in `content` as
    /// `<think>…</think>` (the server's behaviour before
    /// `reasoning_content`); anything else or absent ships it as
    /// `reasoning_content`.
    #[serde(default)]
    pub(crate) reasoning_format: Option<String>,
    /// Cortiq extension: task routing
    #[serde(default)]
    pub(crate) cortiq: Option<CortiqExtension>,
    /// OpenAI function calling. Passed through to the FILE's chat
    /// template, whose `{%- if tools %}` branch has been waiting for
    /// them since the first Qwen-family convert.
    #[serde(default)]
    pub(crate) tools: Option<Vec<serde_json::Value>>,
    /// "none" suppresses the tool prompt; "auto"/absent lets the model
    /// decide. A forced {"function": {...}} is honoured as "auto" —
    /// grammar-constrained forcing is not implemented, and pretending
    /// otherwise would be worse than saying so.
    #[serde(default)]
    pub(crate) tool_choice: Option<serde_json::Value>,
}

impl ChatCompletionsRequest {
    /// Tools the template should see: none when absent, empty, or
    /// explicitly refused via tool_choice: "none".
    pub(crate) fn effective_tools(&self) -> Option<&[serde_json::Value]> {
        if matches!(
            self.tool_choice.as_ref().and_then(|v| v.as_str()),
            Some("none")
        ) {
            return None;
        }
        match self.tools.as_deref() {
            Some([]) | None => None,
            Some(ts) => Some(ts),
        }
    }

    /// The Settings page's instruction and reasoning switch, where the
    /// request says nothing of its own. An effort asks for reasoning.
    pub(crate) fn fill(&mut self, set: &crate::settings::Answers) {
        if self.thinking().is_none() && self.reasoning_effort.is_none() {
            self.enable_thinking = set.thinking;
        }
        if let Some(text) = &set.system
            && !self.messages.is_empty()
            && !self.messages.iter().any(|m| m.role == "system" || m.role == "developer")
        {
            self.messages.insert(0, ChatMessage::system(text));
        }
    }

    /// `reasoning_format: "none"`: the generic dialect's thinking stays
    /// inline in `content` instead of `reasoning_content`.
    pub(crate) fn reasoning_inline(&self) -> bool {
        self.reasoning_format.as_deref() == Some("none")
    }

    /// Effective enable_thinking: top-level field, else chat_template_kwargs, else OpenAI's
    /// `reasoning_effort: "none"` or "off" (a client that asks for no reasoning that way gets none).
    pub(crate) fn thinking(&self) -> Option<bool> {
        self.enable_thinking
            .or_else(|| {
                self.chat_template_kwargs
                    .as_ref()
                    .and_then(|k| k.get("enable_thinking"))
                    .and_then(|v| v.as_bool())
            })
            .or_else(|| {
                let effort = self.reasoning_effort.as_ref().and_then(|v| v.as_str())?;
                cortiq_engine::dsv41_encoding::effort_asks_for_no_reasoning(effort).then_some(false)
            })
    }
}

/// Prompt payload produced by the protocol layer. Text-only models use just
/// `token_ids`; V4.1 image requests additionally carry per-position types and
/// decoded image patches for the engine's vision-aware prefill.
#[derive(Debug)]
pub struct PromptIngress {
    pub token_ids: Vec<u32>,
    pub token_types: Vec<i8>,
    pub images: Vec<dsv41_vision::ImageInput>,
    pub dsv41: bool,
}

fn message_to_json(message: &ChatMessage) -> serde_json::Value {
    let content = message
        .content
        .as_ref()
        .map(MessageContent::to_value)
        .unwrap_or_else(|| serde_json::Value::String(String::new()));
    let mut object = serde_json::json!({
        "role": message.role,
        "content": content,
    });
    if let Some(tool_calls) = &message.tool_calls {
        let mut tool_calls = tool_calls.clone();
        // Some chat templates iterate arguments as an object while the
        // OpenAI wire format sends them as a JSON string. Preserve the
        // historical normalization for those templates; V4.1 accepts both
        // forms when rendering DSML.
        if let Some(calls) = tool_calls.as_array_mut() {
            for call in calls {
                if let Some(arguments) = call
                    .get_mut("function")
                    .and_then(|function| function.get_mut("arguments"))
                {
                    if let Some(string) = arguments.as_str() {
                        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(string) {
                            if parsed.is_object() {
                                *arguments = parsed;
                            }
                        }
                    }
                }
            }
        }
        object["tool_calls"] = tool_calls;
    }
    if let Some(tool_call_id) = &message.tool_call_id {
        object["tool_call_id"] = serde_json::Value::String(tool_call_id.clone());
    }
    if let Some(name) = &message.name {
        object["name"] = serde_json::Value::String(name.clone());
    }
    if let Some(reasoning) = &message.reasoning_content {
        object["reasoning_content"] = serde_json::Value::String(reasoning.clone());
    }
    if let Some(response_format) = &message.response_format {
        object["response_format"] = response_format.clone();
    }
    if let Some(task) = &message.task {
        object["task"] = serde_json::Value::String(task.clone());
    }
    if let Some(wo_eos) = message.wo_eos {
        object["wo_eos"] = serde_json::Value::Bool(wo_eos);
    }
    object
}

/// The 5.5 template accepts one leading system message. Responses clients
/// can send both instructions and developer content. Join the prefix only,
/// preserving each typed part (including a reference recording) in order.
fn minicpmo_messages(messages: &[ChatMessage]) -> Vec<serde_json::Value> {
    let prefix = messages.iter()
        .take_while(|m| matches!(m.role.as_str(), "system" | "developer"))
        .count();
    let mut result = Vec::with_capacity(messages.len());
    if prefix != 0 {
        let mut parts = Vec::new();
        for m in &messages[..prefix] {
            match &m.content {
                Some(MessageContent::Blocks(blocks)) => {
                    parts.extend(blocks.iter().map(|b| serde_json::json!(b)));
                }
                Some(MessageContent::Text(text)) => {
                    parts.push(serde_json::json!({"type": "text", "text": text}));
                }
                None => {}
            }
        }
        result.push(serde_json::json!({"role": "system", "content": parts}));
    }
    result.extend(messages[prefix..].iter().map(message_to_json));
    result
}

fn request_messages_json(
    messages: &[ChatMessage],
    parse_dsv41_images: bool,
) -> Result<Vec<serde_json::Value>, String> {
    messages
        .iter()
        .map(|message| {
            let mut value = message_to_json(message);
            if !parse_dsv41_images {
                // Preserve the public template path: structured OpenAI
                // blocks are flattened to text for non-V4.1 models.
                value["content"] = serde_json::Value::String(
                    message
                        .content
                        .as_ref()
                        .map(|content| content.text())
                        .unwrap_or_default(),
                );
            }
            // Compact `<image>...</image>` notation is converted before the
            // image walker so it shares the OpenAI content-block path.
            if parse_dsv41_images {
                if let Some(text) = value.get("content").and_then(|v| v.as_str()) {
                    let blocks = dsv41_encoding::parse_tagged_text(text)
                        .map_err(|error| error.to_string())?;
                    if blocks.is_array() {
                        value["content"] = blocks;
                    }
                }
            }
            Ok(value)
        })
        .collect()
}

const MINIMAX_M3_TEMPLATE_REQUIRED: &str =
    "MiniMax M3 CMF requires its native chat template; refusing generic ChatML fallback";

fn require_minimax_m3_native_template(
    tokenizer: &cortiq_engine::tokenizer::Tokenizer,
) -> Result<(), &'static str> {
    tokenizer
        .chat_template
        .as_deref()
        .filter(|template| !template.trim().is_empty())
        .map(|_| ())
        .ok_or(MINIMAX_M3_TEMPLATE_REQUIRED)
}

/// M3's upstream template knows image/video sentinel tokens, but this CMF
/// package contains only its text backbone. Reject media at the HTTP edge
/// instead of flattening a request into unrelated text and pretending it ran.
/// Use the shared JSON conversion afterward so assistant `reasoning_content`
/// and tool-call history reach the template intact.
fn minimax_m3_messages(messages: &[ChatMessage]) -> Result<Vec<serde_json::Value>, String> {
    for (message_index, message) in messages.iter().enumerate() {
        let Some(MessageContent::Blocks(blocks)) = &message.content else {
            continue;
        };
        for (block_index, block) in blocks.iter().enumerate() {
            if block.kind.as_deref() != Some("text") {
                let kind = block.kind.as_deref().unwrap_or("untyped");
                return Err(format!(
                    "MiniMax M3 CMF is text-only; messages[{message_index}].content[{block_index}] has unsupported {kind:?} content"
                ));
            }
        }
    }
    request_messages_json(messages, false)
}

/// The M3 template serializes this value in its native `<effort>` field. It
/// does not define a closed enum, so keep a caller-supplied non-empty string
/// verbatim rather than guessing a vendor-specific set of levels.
fn minimax_m3_reasoning_effort(
    effort: Option<&serde_json::Value>,
) -> Result<Option<String>, String> {
    match effort {
        None => Ok(None),
        Some(serde_json::Value::String(value)) if !value.trim().is_empty() => {
            Ok(Some(value.clone()))
        }
        Some(serde_json::Value::String(_)) => {
            Err("MiniMax M3 reasoning_effort must be a non-empty string".to_string())
        }
        Some(_) => Err("MiniMax M3 reasoning_effort must be a string".to_string()),
    }
}

/// A chat template with its own effort dial (Minico-M1: off, low, medium,
/// high, max) reads the OpenAI `reasoning_effort` field, or
/// `chat_template_kwargs.reasoning_effort` as llama.cpp clients send it,
/// verbatim. Other templates never see the field.
fn template_reasoning_effort(
    tokenizer: &cortiq_engine::tokenizer::Tokenizer,
    req: &ChatCompletionsRequest,
) -> Option<String> {
    let reads_effort = tokenizer
        .chat_template
        .as_deref()
        .is_some_and(cortiq_engine::tokenizer::template_reads_reasoning_effort)
        || (tokenizer.chat_template.is_none()
            && tokenizer.is_tekken()
            && tokenizer.token_to_id("[INST]").is_some()
            && tokenizer.token_to_id("[MODEL_SETTINGS]").is_some());
    if !reads_effort {
        return None;
    }
    req.reasoning_effort
        .as_ref()
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.get("reasoning_effort"))
        })
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Encode OpenAI messages with the pinned V4.1 harmony formatter and image
/// processor. This is public so the CLI/server protocol layers share the same
/// image-span normalization without duplicating it in the runtime.
pub fn encode_dsv41_messages(
    messages: &[serde_json::Value],
    tools: Option<&[serde_json::Value]>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&serde_json::Value>,
    tokenizer: &cortiq_engine::tokenizer::Tokenizer,
    config: &VisionConfig,
) -> Result<PromptIngress, String> {
    let mut messages = messages.to_vec();
    if let Some(tools) = tools.filter(|items| !items.is_empty()) {
        let tools_value = serde_json::Value::Array(tools.to_vec());
        if messages
            .first()
            .and_then(|message| message.get("role"))
            .and_then(|role| role.as_str())
            == Some("system")
        {
            messages[0]["tools"] = tools_value;
        } else {
            messages.insert(
                0,
                serde_json::json!({"role":"system", "content":"", "tools":tools_value}),
            );
        }
    }
    let (mode, effort) = match reasoning_effort {
        Some(effort) => ReasoningEffort::from_client(effort).map_err(|error| error.to_string())?,
        None => (None, None),
    };
    let thinking_mode = if enable_thinking == Some(true)
        || (enable_thinking.is_none() && reasoning_effort.is_some() && mode != Some(ThinkingMode::Chat))
    {
        ThinkingMode::Thinking
    } else {
        ThinkingMode::Chat
    };
    let encoded = dsv41_encoding::encode_messages(
        &messages,
        &EncodeOptions {
            thinking_mode,
            reasoning_effort: effort,
            ..EncodeOptions::default()
        },
    )
    .map_err(|error| error.to_string())?;
    let prepared =
        dsv41_vision::prepare_vl_inputs(&encoded, tokenizer, config)
            .map_err(|error| error.to_string())?;
    Ok(PromptIngress {
        token_ids: prepared.token_ids,
        token_types: prepared.token_types,
        images: prepared.images,
        dsv41: true,
    })
}

#[derive(Serialize)]
struct ChatCompletionsResponse {
    id: String,
    object: String,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
    /// Prompt and decode speed (llama-server's `timings`).
    #[serde(skip_serializing_if = "Option::is_none")]
    timings: Option<streaming::Timings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cortiq: Option<CortiqResponseMeta>,
    /// Router-v2 decision (`{target, novelty, e_base, e_skill, reason}`);
    /// present only when the file declares a router policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    x_cortiq_route: Option<serde_json::Value>,
}

#[derive(Serialize)]
struct ChatChoice {
    index: u32,
    message: ChatMessage,
    finish_reason: String,
}

pub(crate) struct PreparedChat {
    pub(crate) prompt_ids: Vec<u32>,
    pub(crate) vl_inputs: Option<dsv41_vision::PreparedVlInputs>,
    pub(crate) mimo_rows: Option<Vec<f32>>,
    pub(crate) sn_mrope: Option<Vec<[i64; 3]>>,
    pub(crate) q4_media: Option<std::sync::Arc<cortiq_engine::qwen4_vision::Media>>,
    pub(crate) nc_media: Option<std::sync::Arc<cortiq_engine::nemochonk_vision::Media>>,
    pub(crate) glm_media: Option<std::sync::Arc<cortiq_engine::glm_loop::Media>>,
    pub(crate) max_tokens: usize,
    pub(crate) request_mask: Option<TaskMask>,
    pub(crate) sampler_config: SamplerConfig,
    pub(crate) route_text: Option<(String, PromptFrame)>,
    pub(crate) route_system: Option<String>,
    pub(crate) pre_decision: Option<PreDecision>,
    pub(crate) lookup_outcome: Option<LookupOutcome>,
    pub(crate) lookup_mode: LookupMode,
    pub(crate) minimax_m3: bool,
    pub(crate) dsv41: bool,
    pub(crate) dsv41_thinking: bool,
    pub(crate) think_opened: bool,
    pub(crate) think_prefilled: bool,
    pub(crate) tools_owned: Option<Vec<serde_json::Value>>,
    pub(crate) tool_names: Vec<String>,
    pub(crate) tools_active: bool,
    pub(crate) thinking: Option<bool>,
    pub(crate) reasoning_inline: bool,
    pub(crate) task_used: String,
}

pub(crate) enum ChatPrepOutcome {
    Ready(PreparedChat),
    LookupAnswer {
        answer: LookupAnswer,
        decision: RouteDecision,
        outcome: LookupOutcome,
        lookup_mode: LookupMode,
        prompt_tokens: u32,
    },
    Error(Response),
}

pub(crate) async fn prepare_chat(
    state: &Arc<AppState>,
    req: &mut ChatCompletionsRequest,
    ticket: Option<&Ticket>,
) -> ChatPrepOutcome {
    prepare_chat_for_output(state, req, ticket, false).await
}

async fn prepare_chat_for_output(
    state: &Arc<AppState>,
    req: &mut ChatCompletionsRequest,
    ticket: Option<&Ticket>,
    speech: bool,
) -> ChatPrepOutcome {
    macro_rules! bail_prep {
        ($resp:expr) => {
            return ChatPrepOutcome::Error($resp)
        };
    }

    if let Some(resp) = maybe_exit_on_poisoned_cuda(ticket) {
        bail_prep!(resp);
    }

    req.fill(&state.settings.answers());
    if let Some(t) = ticket {
        let limit = effective_max_tokens(state, req.max_completion_tokens.or(req.max_tokens)) as usize;
        t.asked(req.stream, Some(req.messages.len()), req.tools.as_ref().map(Vec::len), limit);
    }
    if route_profile() {
        eprintln!("route-profile: chat request in");
    }
    if req.messages.is_empty() {
        bail_prep!(error_response(StatusCode::BAD_REQUEST, "messages must not be empty"));
    }

    let minimax_m3 = state.runtime.model().arch().arch_name == "minimax_m3_vl";
    let template_effort = if minimax_m3 {
        // Unlike an ordinary text model, M3's wire grammar and adaptive
        // thinking are defined by its bundled Jinja template.  Running its
        // text backbone in generic ChatML is a different protocol, not a
        // recoverable approximation.
        if let Err(error) = require_minimax_m3_native_template(&state.tokenizer) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, error));
        }
        // Do this before routing/lookup: an image or malformed effort must
        // never receive an unrelated table answer from a text-only package.
        if let Err(error) = minimax_m3_messages(&req.messages) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, error));
        }
        match minimax_m3_reasoning_effort(req.reasoning_effort.as_ref()) {
            Ok(effort) => effort,
            Err(error) => bail_prep!(error_response(StatusCode::BAD_REQUEST, error)),
        }
    } else {
        template_reasoning_effort(&state.tokenizer, req)
    };

    // Resolve task selection into request-local state. Mutating the runtime's
    // global active task here made concurrent requests use each other's mask.
    let (task_used, request_mask) =
        if let Some(task) = req.cortiq.as_ref().and_then(|c| c.task.as_deref()) {
            let Some(mask) = state.runtime.masks().get(task).cloned() else {
                bail_prep!(error_response(
                    StatusCode::NOT_FOUND,
                    format!("Task mask '{task}' not found"),
                ));
            };
            (task.to_string(), Some(mask))
        } else {
            state.runtime.active_selection().await
        };
    let mut sampler_config = match request_sampler_from(
        file_sampler(state),
        SamplerOptions {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            seed: req.seed,
            repetition_penalty: req.repetition_penalty,
            presence_penalty: req.presence_penalty,
        },
    ) {
        Ok(config) => config,
        Err(response) => bail_prep!(response),
    };
    if !minimax_m3 && req.thinking() == Some(false) {
        // One token, or nothing: where the text is several ordinary ones, this took `<` and `>` from the whole answer.
        let think_tokens = state.tokenizer.encode("<think>");
        sampler_config.suppress_tokens.extend(think_tokens.first().filter(|_| think_tokens.len() == 1));
        sampler_config.suppress_tokens.extend(["<think:opensource>", "</think:opensource>"].iter().filter_map(|t| state.tokenizer.token_to_id(t)));
        // The templates of GLM-5.4 and Ling-3.3-flash close the block themselves. A second closer after a sentence of thought reached
        // the stream as text.
        if cortiq_engine::glm_loop::runs(&state.runtime.model().arch().arch_name) {
            sampler_config.suppress_tokens.extend(state.tokenizer.token_to_id("</think>"));
        }
    }
    // A speech model answers in text here: no speech or mixed turn.
    if cortiq_engine::lfm3_audio::has_audio(state.runtime.model()) {
        sampler_config
            .suppress_tokens
            .extend(cortiq_engine::lfm3_audio::text_only_suppress(&state.tokenizer));
    }

    // Router v2 routes a chat on its LAST user message; the lane generates
    // in the tokenizer's chat frame (its template, or the ChatML fallback).
    // The earlier user turns (up to MEMORY_TURNS in all) feed only the
    // lookup pre-pass's conversation memory.
    let chat_frame = cortiq_engine::router::chat_frame(&state.tokenizer);
    let user_turns: Vec<String> = match state.routing.as_ref() {
        Some(_) => crate::route::recent_user_texts(
            req.messages.iter().map(|m| {
                (
                    m.role.as_str(),
                    m.content
                        .as_ref()
                        .map(MessageContent::text)
                        .unwrap_or_default(),
                )
            }),
            cortiq_engine::lookup::MEMORY_TURNS,
        ),
        None => Vec::new(),
    };
    let route_text = user_turns.first().map(|t| (t.clone(), chat_frame));
    // `router.phi.system`: φ also reads the leading system turn, with the
    // functions the chat template writes into it.
    let route_system: Option<String> = state.routing.as_ref().and_then(|r| {
        let leading = crate::route::leading_system_text(req.messages.iter().map(|m| {
            (
                m.role.as_str(),
                m.content
                    .as_ref()
                    .map(MessageContent::text)
                    .unwrap_or_default(),
            )
        }));
        match req.effective_tools().filter(|_| r.reads_system()) {
            Some(tools) => crate::route::system_text_with_tools(&state.tokenizer, leading, tools),
            None => leading,
        }
    });

    // The lookup pre-pass (spec §9.5.2): on a file with a lookup record the
    // decision is made BEFORE the prompt is rendered. A hit answers from
    // the table (`answer`) or prepends the card to the last user message
    // (`context`); no key, `off`, or another target — the request goes on
    // as decided and nothing else changes.
    let lookup_mode = lookup_mode_of(state);
    let mut pre_decision: Option<PreDecision> = None;
    let mut lookup_outcome: Option<LookupOutcome> = None;
    match lookup_prepass(state, route_text.as_ref(), route_system.as_deref(), user_turns.get(1..).unwrap_or(&[])).await {
        Err(resp) => bail_prep!(resp),
        Ok(None) => {}
        Ok(Some(((d, prefix), outcome))) => {
            match &outcome {
                LookupOutcome::Answer(a) => {
                    let prompt_tokens = route_text
                        .as_ref()
                        .map(|(t, _)| state.tokenizer.encode(t).len() as u32)
                        .unwrap_or(0);
                    return ChatPrepOutcome::LookupAnswer {
                        answer: a.clone(),
                        decision: d,
                        outcome,
                        lookup_mode,
                        prompt_tokens,
                    };
                }
                LookupOutcome::Context(a) => prepend_card_to_last_user(&mut req.messages, &a.card),
                _ => {}
            }
            pre_decision = Some((d, prefix));
            lookup_outcome = Some(outcome);
        }
    }

    let mut mimo_rows = None;
    let mut sn_mrope: Option<Vec<[i64; 3]>> = None;
    let mut q4_media: Option<std::sync::Arc<cortiq_engine::qwen4_vision::Media>> = None;
    let mut nc_media: Option<std::sync::Arc<cortiq_engine::nemochonk_vision::Media>> = None;
    let mut glm_media: Option<std::sync::Arc<cortiq_engine::glm_loop::Media>> = None;
    // MiniMax's native template deliberately has adaptive thinking and only
    // consumes the explicit `reasoning_effort` variable.  Do not smuggle the
    // server's generic `thinking=false` -> `reasoning_effort=low` convention
    // into that template.
    let template_thinking = if minimax_m3 { None } else { req.thinking() };

    // An LFM3-VL file with image parts in the request: the messages as JSON,
    // content parts intact (the text path below flattens them).
    let lfm3_vl_messages = if cortiq_engine::lfm3_vl::has_vision(state.runtime.model()) {
        let messages: Vec<_> = req.messages.iter().map(message_to_json).collect();
        match cortiq_engine::lfm3_vl::has_media(&messages) {
            Ok(true) => Some(messages),
            Ok(false) => None,
            Err(e) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
        }
    } else {
        None
    };
    let (omni_messages, omni_text) = if cortiq_engine::minicpmo::is_omni(state.runtime.model()) {
        let messages = minicpmo_messages(&req.messages);
        if speech || cortiq_engine::minicpmo::has_media(&messages) {
            (Some(messages), None)
        } else {
            (None, Some(messages))
        }
    } else {
        (None, None)
    };
    // A SenseNova-Loop file with image parts in the request.
    let sn_messages = if cortiq_engine::sensenova::has_vision(state.runtime.model()) {
        let messages: Vec<_> = req.messages.iter().map(message_to_json).collect();
        match cortiq_engine::sensenova::has_media(&messages) {
            Ok(true) => Some(messages),
            Ok(false) => None,
            Err(e) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
        }
    } else {
        None
    };
    // A Qwen4-35B-A3B file with its vision sidecar beside it and image parts in the request.
    let q4_messages = if cortiq_engine::qwen4_vision::has_vision(state.runtime.model()) {
        let messages: Vec<_> = req.messages.iter().map(message_to_json).collect();
        match cortiq_engine::qwen4_vision::has_media(&messages) {
            Ok(true) => Some(messages),
            Ok(false) => None,
            Err(e) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
        }
    } else {
        None
    };
    // A NemoChonk file with its vision sidecar beside it and image parts in the request.
    let nc_messages = if cortiq_engine::nemochonk_vision::has_vision(state.runtime.model()) {
        let messages: Vec<_> = req.messages.iter().map(message_to_json).collect();
        match cortiq_engine::nemochonk_vision::has_media(&messages) {
            Ok(true) => Some(messages),
            Ok(false) => None,
            Err(e) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
        }
    } else {
        None
    };
    // A GLM-5.4, Hy4-flash or Ling-3.3-flash file with image parts in the request.
    let glm_messages = if cortiq_engine::glm_loop_vision::has_vision(state.runtime.model()) {
        let messages: Vec<_> = req.messages.iter().map(message_to_json).collect();
        match cortiq_engine::glm_loop_vision::has_media(&messages) {
            Ok(true) => Some(messages),
            Ok(false) => None,
            Err(e) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
        }
    } else {
        None
    };
    // A Muse Glimmer file with its vision sidecar beside it and image parts in the request.
    let mg_messages = if cortiq_engine::muse_vision::has_vision(state.runtime.model()) {
        let messages: Vec<_> = req.messages.iter().map(message_to_json).collect();
        match cortiq_engine::muse_vision::has_media(&messages) {
            Ok(true) => Some(messages),
            Ok(false) => None,
            Err(e) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
        }
    } else {
        None
    };
    // A Mage-VL file with image parts in the request.
    let ov2_messages = if cortiq_engine::onevision2::has_vision(state.runtime.model()) {
        let messages: Vec<_> = req.messages.iter().map(message_to_json).collect();
        match cortiq_engine::onevision2::has_media(&messages) {
            Ok(true) => Some(messages),
            Ok(false) => None,
            Err(e) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
        }
    } else {
        None
    };
    // Unlimited-OCR: images and an instruction, always (no chat template).
    let uocr_messages = cortiq_engine::uocr::is_uocr(state.runtime.model())
        .then(|| req.messages.iter().map(message_to_json).collect::<Vec<_>>());
    // A MiniCPM-OCR file with image parts in the request.
    let ocr_messages = if cortiq_engine::minicpm_ocr::has_vision(state.runtime.model()) {
        let messages: Vec<_> = req.messages.iter().map(message_to_json).collect();
        match cortiq_engine::minicpm_ocr::has_media(&messages) {
            Ok(true) => Some(messages),
            Ok(false) => None,
            Err(e) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
        }
    } else {
        None
    };
    // An LFM3-Audio file with audio parts (`input_audio`, `audio`).
    let lfm3_audio_messages = if cortiq_engine::lfm3_audio::has_audio(state.runtime.model()) {
        let messages: Vec<_> = req.messages.iter().map(message_to_json).collect();
        cortiq_engine::lfm3_audio::has_audio_parts(&messages).then_some(messages)
    } else {
        None
    };

    // Chat template → prompt ids (uses real special tokens).
    let (prompt_ids, prompt_ingress) = if let Some(source) =
        state.runtime.model().arch().deepseek_v41.as_ref()
    {
        let config = match VisionConfig::from_source(source) {
            Ok(config) => config,
            Err(error) => bail_prep!(error_response(StatusCode::BAD_REQUEST, error)),
        };
        let messages = match request_messages_json(&req.messages, true) {
            Ok(messages) => messages,
            Err(error) => bail_prep!(error_response(StatusCode::BAD_REQUEST, error)),
        };
        let ingress = match encode_dsv41_messages(
            &messages,
            req.effective_tools(),
            req.thinking(),
            req.reasoning_effort.as_ref(),
            &state.tokenizer,
            &config,
        ) {
            Ok(ingress) => ingress,
            Err(error) => bail_prep!(error_response(StatusCode::BAD_REQUEST, error)),
        };
        (ingress.token_ids.clone(), Some(ingress))
    } else if state.runtime.model().arch().arch_name == "mimo_v2" {
        let messages: Vec<_> = req.messages.iter().map(message_to_json).collect();
        let media = match cortiq_engine::mimo_ingress::has_media(&messages) {
            Ok(v) => v,
            Err(e) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
        };
        let ids = if media {
            if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
                bail_prep!(error_response(StatusCode::BAD_REQUEST, "MiMo media cannot use a network split or cortiq.class_tokens"));
            }
            // Decode and run towers before opening the SSE stream so malformed
            // media and placeholder mismatches are HTTP 400, never silent text.
            // The slot pins the proper replica device and bounds concurrent
            // tower work. Its text-only fast path above never loads towers.
            let slot = state.slots.acquire().await;
            let tools = req.effective_tools().map(|t| t.to_vec());
            let thinking = req.thinking();
            let prepared = tokio::task::spawn_blocking(move || {
                cortiq_engine::gpu::set_current_device(slot.device);
                cortiq_engine::mimo_ingress::prepare_for_pipeline(&slot.pipe, &messages,
                    tools.as_deref(), thinking, &Default::default())
            }).await;
            let prepared = match prepared {
                Ok(Ok(p)) => p,
                Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
                Err(e) => {
                    tracing::error!("MiMo media preparation failed: {e}");
                    bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "MiMo media preparation failed"));
                }
            };
            mimo_rows = prepared.rows;
            prepared.token_ids
        } else {
            match cortiq_engine::mimo_ingress::text_ids(&state.tokenizer, &messages, req.effective_tools(), req.thinking()) {
                Ok(ids) => ids,
                Err(e) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            }
        };
        (ids, None)
    } else if let Some(messages) = lfm3_vl_messages {
        // LFM3-VL with images: run the tower before the stream opens, so a
        // bad image is an HTTP 400. Text-only requests take the path below.
        if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, "LFM3-VL images cannot use a network split or cortiq.class_tokens"));
        }
        let slot = state.slots.acquire().await;
        let tools = req.effective_tools().map(|t| t.to_vec());
        let thinking = template_thinking;
        let prepared = tokio::task::spawn_blocking(move || {
            cortiq_engine::gpu::set_current_device(slot.device);
            cortiq_engine::lfm3_vl::prepare_for_pipeline(&slot.pipe, &messages,
                tools.as_deref(), thinking, &Default::default())
        }).await;
        let prepared = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            Err(e) => {
                tracing::error!("LFM3-VL image preparation failed: {e}");
                bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "LFM3-VL image preparation failed"));
            }
        };
        mimo_rows = prepared.rows;
        (prepared.token_ids, None)
    } else if let Some(messages) = omni_messages {
        if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, "MiniCPM-o media cannot use a network split or cortiq.class_tokens"));
        }
        let slot = state.slots.acquire().await;
        let tools = req.effective_tools().map(|t| t.to_vec());
        let thinking = template_thinking;
        let prepared = tokio::task::spawn_blocking(move || {
            cortiq_engine::gpu::set_current_device(slot.device);
            cortiq_engine::minicpmo::prepare(&slot.pipe, &messages, tools.as_deref(), thinking, false, None, speech)
        }).await;
        let prepared = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            Err(e) => {
                tracing::error!("MiniCPM-o media processing failed: {e}");
                bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "MiniCPM-o media processing failed"));
            }
        };
        mimo_rows = prepared.rows;
        sn_mrope = prepared.mrope;
        (prepared.token_ids, None)
    } else if let Some(messages) = sn_messages {
        // SenseNova-Loop with images: the tower runs before the stream
        // opens, so a bad image is an HTTP 400.
        if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, "SenseNova-Loop images cannot use a network split or cortiq.class_tokens"));
        }
        let slot = state.slots.acquire().await;
        let tools = req.effective_tools().map(|t| t.to_vec());
        let thinking = template_thinking;
        let prepared = tokio::task::spawn_blocking(move || {
            cortiq_engine::gpu::set_current_device(slot.device);
            cortiq_engine::sensenova::prepare_for_pipeline(&slot.pipe, &messages, tools.as_deref(), thinking, None)
        }).await;
        let prepared = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            Err(e) => {
                tracing::error!("SenseNova-Loop image preparation failed: {e}");
                bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "SenseNova-Loop image preparation failed"));
            }
        };
        mimo_rows = prepared.rows;
        sn_mrope = prepared.mrope;
        (prepared.token_ids, None)
    } else if let Some(messages) = q4_messages {
        // Qwen4 with images: the tower runs before the stream opens (a bad image is an HTTP 400), on the card the
        // model's expert arena makes room on; the prompt then runs with the image rows on the CUDA path.
        if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, "Qwen4 images cannot use a network split or cortiq.class_tokens"));
        }
        let mut slot = state.slots.acquire().await;
        let tools = req.effective_tools().map(|t| t.to_vec());
        let thinking = template_thinking;
        let prepared = tokio::task::spawn_blocking(move || {
            cortiq_engine::gpu::set_current_device(slot.device);
            cortiq_engine::qwen4_vision::prepare_for_pipeline(&mut slot.pipe, &messages, tools.as_deref(), thinking, None)
        }).await;
        let prepared = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            Err(e) => {
                tracing::error!("Qwen4 image preparation failed: {e}");
                bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "Qwen4 image preparation failed"));
            }
        };
        q4_media = prepared.media;
        (prepared.token_ids, None)
    } else if let Some(messages) = nc_messages {
        if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, "NemoChonk images cannot use a network split or cortiq.class_tokens"));
        }
        let mut slot = state.slots.acquire().await;
        let tools = req.effective_tools().map(|t| t.to_vec());
        let thinking = template_thinking;
        let effort = template_effort.clone();
        let prepared = tokio::task::spawn_blocking(move || {
            cortiq_engine::gpu::set_current_device(slot.device);
            cortiq_engine::nemochonk_vision::prepare_for_pipeline(
                &mut slot.pipe,
                &messages,
                tools.as_deref(),
                thinking,
                effort.as_deref(),
                None,
            )
        }).await;
        let prepared = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            Err(e) => {
                tracing::error!("NemoChonk image preparation failed: {e}");
                bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "NemoChonk image preparation failed"));
            }
        };
        nc_media = prepared.media;
        (prepared.token_ids, None)
    } else if let Some(messages) = glm_messages {
        if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, "images cannot use a network split or cortiq.class_tokens with this model"));
        }
        let slot = state.slots.acquire().await;
        let tools = req.effective_tools().map(|t| t.to_vec());
        let (thinking, effort) = (template_thinking, template_effort.clone());
        let prepared = tokio::task::spawn_blocking(move || {
            cortiq_engine::gpu::set_current_device(slot.device);
            cortiq_engine::glm_loop_vision::prepare(&slot.pipe, &messages, tools.as_deref(), thinking, effort.as_deref(), None)
        }).await;
        let prepared = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            Err(e) => {
                tracing::error!("image preparation failed: {e}");
                bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "image preparation failed"));
            }
        };
        glm_media = prepared.media;
        (prepared.token_ids, None)
    } else if let Some(messages) = mg_messages {
        // Muse Glimmer with images: the tower runs before the stream opens, so a bad image is an HTTP 400.
        if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, "Muse Glimmer images cannot use a network split or cortiq.class_tokens"));
        }
        let slot = state.slots.acquire().await;
        let tools = req.effective_tools().map(|t| t.to_vec());
        let thinking = template_thinking;
        let prepared = tokio::task::spawn_blocking(move || {
            cortiq_engine::gpu::set_current_device(slot.device);
            cortiq_engine::muse_vision::prepare_for_pipeline(&slot.pipe, &messages, tools.as_deref(), thinking, None)
        }).await;
        let prepared = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            Err(e) => {
                tracing::error!("Muse Glimmer image preparation failed: {e}");
                bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "Muse Glimmer image preparation failed"));
            }
        };
        mimo_rows = prepared.rows;
        (prepared.token_ids, None)
    } else if let Some(messages) = ov2_messages {
        // Mage-VL with images: the tower runs before the stream opens, so a
        // bad image is an HTTP 400. Text-only requests take the path below.
        if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, "Mage-VL images cannot use a network split or cortiq.class_tokens"));
        }
        let slot = state.slots.acquire().await;
        let tools = req.effective_tools().map(|t| t.to_vec());
        let thinking = template_thinking;
        let prepared = tokio::task::spawn_blocking(move || {
            cortiq_engine::gpu::set_current_device(slot.device);
            cortiq_engine::onevision2::prepare_for_pipeline(&slot.pipe, &messages,
                tools.as_deref(), thinking, None)
        }).await;
        let prepared = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            Err(e) => {
                tracing::error!("Mage-VL image preparation failed: {e}");
                bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "Mage-VL image preparation failed"));
            }
        };
        mimo_rows = prepared.rows;
        (prepared.token_ids, None)
    } else if let Some(messages) = uocr_messages {
        // Unlimited-OCR: the tower runs before the stream opens, so a bad image
        // is an HTTP 400.
        if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, "Unlimited-OCR cannot use a network split or cortiq.class_tokens"));
        }
        let (sources, text) = match cortiq_engine::uocr::request_parts(&messages) {
            Ok(parts) => parts,
            Err(e) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
        };
        let slot = state.slots.acquire().await;
        let prepared = tokio::task::spawn_blocking(move || {
            cortiq_engine::gpu::set_current_device(slot.device);
            cortiq_engine::uocr::prepare_for_pipeline(&slot.pipe, &sources, text.as_deref())
        }).await;
        let prepared = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            Err(e) => {
                tracing::error!("Unlimited-OCR image preparation failed: {e}");
                bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "Unlimited-OCR image preparation failed"));
            }
        };
        mimo_rows = Some(prepared.rows);
        (prepared.token_ids, None)
    } else if let Some(messages) = ocr_messages {
        // MiniCPM-OCR with images: the tower runs before the stream opens, so
        // a bad image is an HTTP 400. Text-only requests take the path below.
        if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, "MiniCPM-OCR images cannot use a network split or cortiq.class_tokens"));
        }
        let slot = state.slots.acquire().await;
        let tools = req.effective_tools().map(|t| t.to_vec());
        let thinking = template_thinking;
        let prepared = tokio::task::spawn_blocking(move || {
            cortiq_engine::gpu::set_current_device(slot.device);
            cortiq_engine::minicpm_ocr::prepare_for_pipeline(&slot.pipe, &messages, tools.as_deref(), thinking)
        }).await;
        let prepared = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            Err(e) => {
                tracing::error!("MiniCPM-OCR image preparation failed: {e}");
                bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "MiniCPM-OCR image preparation failed"));
            }
        };
        mimo_rows = prepared.rows;
        (prepared.token_ids, None)
    } else if let Some(messages) = lfm3_audio_messages {
        // LFM3-Audio clips: the encoder runs before the stream opens, so a
        // bad clip is an HTTP 400.
        if state.remote.is_some() || req.cortiq.as_ref().is_some_and(|c| c.class_tokens.is_some()) {
            bail_prep!(error_response(StatusCode::BAD_REQUEST, "LFM3-Audio clips cannot use a network split or cortiq.class_tokens"));
        }
        let slot = state.slots.acquire().await;
        let tools = req.effective_tools().map(|t| t.to_vec());
        let thinking = template_thinking;
        let prepared = tokio::task::spawn_blocking(move || {
            cortiq_engine::gpu::set_current_device(slot.device);
            cortiq_engine::lfm3_audio::prepare_for_pipeline(&slot.pipe, &messages, tools.as_deref(), thinking)
        }).await;
        let prepared = match prepared {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => bail_prep!(error_response(StatusCode::BAD_REQUEST, e)),
            Err(e) => {
                tracing::error!("LFM3-Audio clip preparation failed: {e}");
                bail_prep!(error_response(StatusCode::INTERNAL_SERVER_ERROR, "LFM3-Audio clip preparation failed"));
            }
        };
        mimo_rows = prepared.rows;
        (prepared.token_ids, None)
    } else {
        let prompt_ids = {
            let omni = omni_text.is_some();
            let mut msgs: Vec<serde_json::Value> = if let Some(messages) = omni_text {
                messages
            } else if minimax_m3 {
                match minimax_m3_messages(&req.messages) {
                    Ok(messages) => messages,
                    Err(error) => bail_prep!(error_response(StatusCode::BAD_REQUEST, error)),
                }
            } else {
                req.messages.iter().map(|m| {
                    let mut o = serde_json::json!({
                        "role": m.role,
                        "content": m.content.as_ref().map(|c| c.text()).unwrap_or_default(),
                    });
                    if let Some(tc) = &m.tool_calls {
                        // OpenAI sends function.arguments as a STRING of
                        // JSON; some templates (Nanbeige's XML history
                        // branch) iterate it as an object. Normalise:
                        // parseable strings become objects, everything else
                        // passes through untouched. Qwen-style templates
                        // tojson the object back to the identical text.
                        let mut tc = tc.clone();
                        if let Some(arr) = tc.as_array_mut() {
                            for call in arr {
                                if let Some(args) = call
                                    .get_mut("function")
                                    .and_then(|f| f.get_mut("arguments"))
                                {
                                    if let Some(s) = args.as_str() {
                                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(s)
                                        {
                                            if v.is_object() {
                                                *args = v;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        o["tool_calls"] = tc;
                    }
                    if let Some(id) = &m.tool_call_id {
                        o["tool_call_id"] = serde_json::json!(id);
                    }
                    if let Some(n) = &m.name {
                        o["name"] = serde_json::json!(n);
                    }
                    o
                }).collect()
            };
            // Hard thinking suppression: when enable_thinking=false, inject a
            // system-level directive so even models that ignore the empty
            //  block still produce direct answers.
            // Not with tools: "output ONLY the final answer" talks a model
            // out of calling them (Spark-X2.5 answered 4 of 6 tool requests
            // with invented results under it, and called the tool in all
            // 6 without it). Nor in place of a system prompt the template
            // writes itself when there is none: CherryPit-1.2's identity
            // prompt went, and "Who are you?" came back as "a MiniCPM
            // series model". Nor where the template says it itself: under
            // the directive Qwen4-35B-A3B dated the French Revolution to
            // 1989, and without it to 1789.
            eprintln!("[serve] thinking={:?}", req.thinking());
            if !omni && !minimax_m3 && req.thinking() == Some(false) && req.effective_tools().is_none() && !state.tokenizer.template_says_thinking_off() {
                let has_system = msgs.iter().any(|m| m["role"] == "system");
                let directive = "Answer directly and concisely. Do NOT reason, think step-by-step, or explain your process. Output ONLY the final answer.";
                if has_system {
                    // Prepend to existing system message
                    if let Some(m) = msgs.iter_mut().find(|m| m["role"] == "system") {
                        let cur = m["content"].as_str().unwrap_or_default();
                        m["content"] = serde_json::json!(format!("{directive}\n\n{cur}"));
                    }
                } else if !state.tokenizer.template_has_default_system() {
                    msgs.insert(
                        0,
                        serde_json::json!({"role": "system", "content": directive}),
                    );
                }
            }
            if let Some(router) = state.routing.as_ref().filter(|r| r.has_lookups()) {
                let turns: Vec<(&str, &str)> = msgs
                    .iter()
                    .map(|m| (m["role"].as_str().unwrap_or(""), m["content"].as_str().unwrap_or("")))
                    .collect();
                let mut keep = router.network_turns(&turns).into_iter();
                msgs.retain(|_| keep.next().unwrap_or(true));
            }
            if let Some(n) = cortiq_engine::sampler::file_history_turns(state.runtime.model().header.provenance.as_ref()) {
                let start = cortiq_engine::sampler::last_turns_start(
                    msgs.iter().map(|m| m["role"].as_str().unwrap_or("")).collect::<Vec<_>>().into_iter(),
                    n,
                );
                let mut i = 0;
                msgs.retain(|m| {
                    let keep = i >= start || m["role"] == "system";
                    i += 1;
                    keep
                });
            }
            match req.effective_tools() {
                // With tools a failed render is an ERROR: the ChatML
                // fallback has no place for them, and the model would
                // answer as if no functions were offered — silently.
                Some(tools) => match state
                    .tokenizer
                    .try_apply_chat_template_json_with_reasoning_effort(
                        &msgs,
                        Some(tools),
                        template_thinking,
                        template_effort.as_deref(),
                    )
                {
                    Ok(ids) => ids,
                    Err(e) => {
                        tracing::error!("chat template render failed with tools: {e}");
                        bail_prep!(error_response(
                            StatusCode::BAD_REQUEST,
                            format!(
                                "the model's chat template failed to render this request with tools ({e}); \
                                 refusing to run it without them"
                            ),
                        ));
                    }
                },
                // M3's template is mandatory and its history syntax is
                // protocol-bearing (`reasoning_content`, namespaced calls).
                // A Jinja failure must not quietly fall back to ChatML.
                None if minimax_m3 => match state
                    .tokenizer
                    .try_apply_chat_template_json_with_reasoning_effort(
                        &msgs,
                        None,
                        template_thinking,
                        template_effort.as_deref(),
                    )
                {
                    Ok(ids) => ids,
                    Err(e) => {
                        tracing::error!("MiniMax M3 chat template render failed: {e}");
                        bail_prep!(error_response(
                            StatusCode::BAD_REQUEST,
                            format!(
                                "the MiniMax M3 chat template failed to render this request ({e}); \
                                 refusing generic ChatML fallback"
                            ),
                        ));
                    }
                },
                None => state
                    .tokenizer
                    .apply_chat_template_json_with_reasoning_effort(
                        &msgs,
                        None,
                        template_thinking,
                        template_effort.as_deref(),
                    ),
            }
        };
        (prompt_ids, None)
    };
    if let Some(resp) = too_long(&state.info, prompt_ids.len()).or_else(|| crowded(&state)) {
        bail_prep!(resp);
    }

    // Runtime integration consumes this payload for V4.1 image-aware prefill.
    let vl_inputs = prompt_ingress.map(|ingress| dsv41_vision::PreparedVlInputs {
        token_ids: ingress.token_ids,
        token_types: ingress.token_types,
        images: ingress.images,
    });
    let dsv41 = vl_inputs.is_some();

    let max_tokens =
        effective_max_tokens(state, req.max_completion_tokens.or(req.max_tokens)) as usize;
    let dsv41_thinking = dsv41
        && req.thinking() != Some(false)
        && (req.thinking() == Some(true) || req.reasoning_effort.is_some());
    // A template that opens the reasoning block itself (Spark-X2.5: the
    // generation prompt ends in `<think>`) leaves the reply holding only
    // the closing tag. The opener is put back, so the reply has the same
    // `<think>…</think>answer` shape as the other thinking models.
    let think_prefilled = prompt_ends_in_think(&state.tokenizer, &prompt_ids);
    let think_opened = !dsv41 && req.thinking() != Some(false) && think_prefilled;
    let tools_owned: Option<Vec<serde_json::Value>> = req.effective_tools().map(|t| t.to_vec());
    let tool_names: Vec<String> = tools_owned
        .as_deref()
        .map(|ts| {
            ts.iter()
                .filter_map(|t| t["function"]["name"].as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let tools_active = tools_owned.is_some();

    ChatPrepOutcome::Ready(PreparedChat {
        prompt_ids,
        vl_inputs,
        mimo_rows,
        sn_mrope,
        q4_media,
        nc_media,
        glm_media,
        max_tokens,
        request_mask,
        sampler_config,
        route_text,
        route_system,
        pre_decision,
        lookup_outcome,
        lookup_mode,
        minimax_m3,
        dsv41,
        dsv41_thinking,
        think_opened,
        think_prefilled,
        tools_owned,
        tool_names,
        tools_active,
        thinking: req.thinking(),
        reasoning_inline: req.reasoning_inline(),
        task_used,
    })
}

pub(crate) fn finalize_nonstream_output(
    state: &AppState,
    prep: &PreparedChat,
    result: &GenerateResult,
) -> (String, Vec<serde_json::Value>, Option<String>) {
    let (mut plain, mut calls, reasoning_content) = if prep.dsv41 {
        extract_dsv41_result(result, prep.dsv41_thinking, &state.tokenizer)
    } else if prep.minimax_m3 {
        // M3's adaptive reasoning and namespaced XML tool grammar are
        // distinct from the generic `<think>` / `<tool_call>` families.
        // Parse them before generic thinking suppression can expose its
        // internal markers as user-visible content.
        extract_minimax_m3_response(&result.text, prep.tools_owned.as_deref())
    } else if prep.thinking == Some(false) {
        let content = strip_think_block(&result.text);
        let (plain, calls) = extract_tool_calls(&content, prep.tools_owned.as_deref());
        (plain, calls, None)
    } else if prep.reasoning_inline {
        // `reasoning_format: "none"`: the thinking stays inline in
        // `content`, with a template-opened block's opener put back.
        let text = if prep.think_opened {
            format!("<think>{}", result.text)
        } else {
            result.text.clone()
        };
        let (plain, calls) = extract_tool_calls(&text, prep.tools_owned.as_deref());
        (plain, calls, None)
    } else if prep.think_opened {
        // A template that opened the block itself: put the opener
        // back, then route like any other thinking reply.
        let text = format!("<think>{}", result.text);
        split_think_reply(&text, prep.tools_owned.as_deref())
    } else {
        split_think_reply(&result.text, prep.tools_owned.as_deref())
    };
    if calls.is_empty()
        && !prep.minimax_m3
        && let Some(c) = bare_call_fallback(&plain, &prep.tool_names)
    {
        calls = vec![c];
        plain = String::new();
    }
    (plain, calls, reasoning_content)
}

// Mono 24 kHz PCM16, matching the native CLI. Encode in memory on the
// blocking worker; the server never creates a file for a spoken reply.
fn speech_wav(samples: &[f32]) -> Result<String, String> {
    use base64::Engine as _;
    if samples.is_empty() || samples.len() > (u32::MAX as usize - 44) / 2 {
        return Err("invalid speech waveform length".into());
    }
    let data_len = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // channels
    wav.extend_from_slice(&24_000u32.to_le_bytes());
    wav.extend_from_slice(&48_000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for &v in samples {
        if !v.is_finite() {
            return Err("non-finite speech waveform".into());
        }
        wav.extend_from_slice(&((v.clamp(-1., 1.) * 32767.) as i16).to_le_bytes());
    }
    Ok(base64::engine::general_purpose::STANDARD.encode(wav))
}

async fn spoken_chat(
    state: Arc<AppState>,
    prep: PreparedChat,
    model: String,
    id: String,
    created: u64,
    ticket: Option<Ticket>,
) -> Response {
    let PreparedChat {
        prompt_ids, mimo_rows, sn_mrope, request_mask, max_tokens, sampler_config, ..
    } = prep;
    let Some(rows) = mimo_rows else {
        return error_response(StatusCode::INTERNAL_SERVER_ERROR, "MiniCPM-o speech prompt missing");
    };
    let prompt_tokens = prompt_ids.len();
    if let Some(t) = &ticket {
        t.prompt(prompt_tokens);
    }
    crate::ood::touch_last_request();
    let started = std::time::Instant::now();
    let mut slot = state.slots.acquire().await;
    let cancel = Arc::clone(&slot.pipe.cancel);
    cancel.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut cancel_guard = CancelOnDrop { cancel, armed: true };
    let result = tokio::task::spawn_blocking(move || {
        cortiq_engine::gpu::set_current_device(slot.device);
        let pipe = &mut *slot.pipe;
        let seed = sampler_config.seed.unwrap_or_else(|| {
            cortiq_engine::sampler::SplitMix64::from_entropy().next_u64()
        });
        pipe.set_sampler_config(sampler_config);
        pipe.set_think_close(None, None);
        pipe.prompt_mrope = sn_mrope;
        let answer = cortiq_engine::minicpmo::speak(
            pipe, &prompt_ids, &rows, max_tokens, request_mask.as_ref(), seed,
        );
        pipe.prompt_mrope = None;
        let (text, pcm, generated) = answer?;
        Ok::<_, String>((text, speech_wav(&pcm)?, generated))
    }).await;
    cancel_guard.armed = false;
    if let Some(resp) = maybe_exit_on_poisoned_cuda(ticket.as_ref()) {
        return resp;
    }
    let (text, data, completion_tokens) = match result {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            if let Some(t) = &ticket { t.failed(&e); }
            return error_response(StatusCode::BAD_REQUEST, e);
        }
        Err(e) => {
            tracing::error!("MiniCPM-o speech generation failed: {e}");
            if let Some(t) = &ticket { t.failed("speech generation failed"); }
            return error_response(StatusCode::INTERNAL_SERVER_ERROR, "speech generation failed");
        }
    };
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.;
    state.runtime.record_generation(completion_tokens, elapsed_ms, elapsed_ms).await;
    if let Some(t) = &ticket {
        // The speech call includes waveform synthesis; don't report that
        // time as decoder throughput or invent a first-token timestamp.
        t.generated(prompt_tokens, &streaming::Timings::new(0, prompt_tokens, 0., completion_tokens, 0.), "stop");
    }
    Json(serde_json::json!({
        "id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {
                "role": "assistant", "content": text,
                "audio": {
                    "id": format!("audio-{}", uuid::Uuid::new_v4()),
                    // Inline only. No retained audio to reference in subsequent turns.
                    "expires_at": chrono::Utc::now().timestamp(),
                    "transcript": text, "data": data,
                }
            }
        }],
        "usage": {
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    })).into_response()
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    ticket: Option<axum::Extension<Ticket>>,
    Json(input): Json<ChatRequest>,
) -> Response {
    let speech = match input.speech() {
        Ok(v) => v,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    };
    let mut req = input.chat;
    if speech {
        if !cortiq_engine::minicpmo::can_speak(state.runtime.model()) {
            return error_response(StatusCode::BAD_REQUEST, "audio output requires a MiniCPM-o CMF with the Token2wav voice pack");
        }
        if state.routing.is_some() || state.remote.is_some() {
            return error_response(StatusCode::BAD_REQUEST, "MiniCPM-o speech cannot use routing or a network split");
        }
        req.enable_thinking = Some(false);
    }
    let ticket = ticket.map(|t| t.0);
    let called = ticket.clone();
    let request_id = format!("cmf-{}", uuid::Uuid::new_v4());
    let created = chrono::Utc::now().timestamp() as u64;

    let prep = match prepare_chat_for_output(&state, &mut req, ticket.as_ref(), speech).await {
        ChatPrepOutcome::Ready(prep) => prep,
        ChatPrepOutcome::LookupAnswer { .. } if speech => {
            return error_response(StatusCode::BAD_REQUEST, "lookup replies do not include speech");
        }
        ChatPrepOutcome::LookupAnswer {
            answer,
            decision,
            outcome,
            lookup_mode,
            prompt_tokens,
        } => {
            let route = route_json(Some(&decision), Some(&outcome), lookup_mode);
            return lookup_answer_response(
                &req, request_id, created, route, DirectReply::Text(&answer.text), prompt_tokens,
            ).await;
        }
        ChatPrepOutcome::Error(resp) => return resp,
    };
    if speech {
        return spoken_chat(state, prep, req.model, request_id, created, ticket).await;
    }

    // Respect the usual request validation and native lookup first.
    if prep.lookup_mode == LookupMode::Answer && let Some(router) = &state.routing {
        match field_chat::route(router, &req).await {
            Ok(Some(reply)) => {
                let (kind, answer) = match &reply {
                    field_chat::Reply::Text(kind, text) => (*kind, DirectReply::Text(text)),
                    field_chat::Reply::Proposal(call) => ("field_proposal", DirectReply::Proposal(call.clone())),
                };
                if let Some(t) = &called { t.finish(kind); }
                let route = Some(serde_json::json!({"target":kind,"generated":false}));
                return lookup_answer_response(
                    &req, request_id, created, route, answer, prep.prompt_ids.len() as u32,
                ).await;
            }
            Ok(None) => {}
            Err(_) => return error_response(StatusCode::BAD_REQUEST, "invalid field request or tool result"),
        }
    }

    if prep.lookup_mode == LookupMode::Answer
        && let Some(memory) = state.routing.as_ref().and_then(|r| r.cards())
        && let Some(answer) = portable_reply(memory, &req)
    {
        let kind = match answer {
            DirectReply::Text(_) => "portable_card",
            DirectReply::Proposal(_) => "portable_proposal",
        };
        if let Some(t) = &called {
            t.finish(kind);
        }
        let route = Some(serde_json::json!({"target":kind, "generated":false}));
        return lookup_answer_response(
            &req, request_id, created, route, answer, prep.prompt_ids.len() as u32,
        ).await;
    }

    let PreparedChat {
        prompt_ids,
        vl_inputs,
        mimo_rows,
        sn_mrope,
        q4_media,
        nc_media,
        glm_media,
        max_tokens,
        request_mask,
        sampler_config,
        route_text,
        route_system,
        pre_decision,
        lookup_outcome,
        lookup_mode,
        minimax_m3,
        dsv41,
        dsv41_thinking,
        think_opened,
        think_prefilled,
        tools_owned,
        tool_names,
        tools_active,
        thinking: prep_thinking,
        reasoning_inline: prep_reasoning_inline,
        task_used,
    } = prep;

    if let Some(class_tokens) = req
        .cortiq
        .as_ref()
        .and_then(|extension| extension.class_tokens.clone())
    {
        if vl_inputs
            .as_ref()
            .is_some_and(|inputs| !inputs.images.is_empty())
        {
            return error_response(
                StatusCode::BAD_REQUEST,
                "cortiq.class_tokens does not support image prompts",
            );
        }
        if req.stream {
            return error_response(
                StatusCode::BAD_REQUEST,
                "cortiq.class_tokens does not support stream=true",
            );
        }
        if !(2..=32).contains(&class_tokens.len()) {
            return error_response(
                StatusCode::BAD_REQUEST,
                "cortiq.class_tokens must contain 2..32 labels",
            );
        }
        let mut labels = Vec::with_capacity(class_tokens.len());
        for token in class_tokens {
            let ids = state.tokenizer.encode(&token);
            if ids.len() != 1 {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    format!("class label {token:?} must encode to exactly one token, got {ids:?}"),
                );
            }
            labels.push((token, ids[0]));
        }
        let prompt_tokens = prompt_ids.len() as u32;
        let (classification, elapsed_ms) = match run_classification(
            state.clone(),
            prompt_ids,
            request_mask,
            labels,
            model_decision_threshold(&state),
        )
        .await
        {
            Ok(result) => result,
            Err(response) => return response,
        };
        let status = state.runtime.status().await;
        let task_mask = state.runtime.masks().get(&task_used);
        return Json(ChatCompletionsResponse {
            id: request_id,
            object: "chat.completion".to_string(),
            created,
            model: req.model,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: Some(classification.label.clone().into()),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    reasoning_content: None,
                    response_format: None,
                    task: None,
                    wo_eos: None,
                },
                finish_reason: "stop".to_string(),
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens: 0,
                total_tokens: prompt_tokens,
            },
            timings: None,
            cortiq: Some(CortiqResponseMeta {
                task_used,
                sparsity: task_mask.map(|mask| mask.sparsity).unwrap_or(0.0),
                active_layers: task_mask
                    .map(|mask| mask.active_layer_count())
                    .unwrap_or(state.runtime.model().arch().num_layers),
                execution_mode: format!("{:?}", status.execution_mode),
                tokens_per_second: prompt_tokens as f64 / (elapsed_ms / 1000.0).max(1e-9),
                classification: Some(classification),
            }),
            x_cortiq_route: None,
        })
        .into_response();
    }

    if req.stream {
        let (tx, stream) = ChatStream::new(64);
        let model = req.model.clone();
        let id = request_id.clone();
        let state2 = state.clone();
        let thinking = req.thinking();
        let reasoning_inline = req.reasoning_inline();

        tokio::spawn(async move {
            // Role prelude chunk.
            let _ = tx
                .send(streaming::StreamChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model.clone(),
                    choices: vec![streaming::StreamChoice {
                        index: 0,
                        delta: streaming::StreamDelta {
                            role: Some("assistant".to_string()),
                            content: None,
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                    x_cortiq_route: None,
                    timings: None,
                })
                .await;

            // Real tokens flow from the generation thread through the
            // channel; a closed channel (client gone) cancels generation.
            let tx_tokens = tx.clone();
            let id2 = id.clone();
            let model2 = model.clone();
            // M3 emits its own namespaced protocol instead of the generic
            // `<think>` / `<tool_call>` dialect. Keep a small state machine
            // next to the token callback so a marker split across decoded
            // tokens can never leak into an SSE content delta.
            let minimax_m3_stream = minimax_m3.then(|| {
                let parser = if tools_owned.as_ref().is_some_and(|tools| !tools.is_empty()) {
                    MiniMaxM3Stream::with_declared_tools()
                } else {
                    MiniMaxM3Stream::new()
                };
                std::sync::Arc::new(std::sync::Mutex::new(parser))
            });
            let minimax_m3_stream_cb = minimax_m3_stream.clone();
            // Generic `<think>` / `</think>` dialect router, in place of
            // the old pass-through filter: thinking ships as
            // `reasoning_content` deltas — private, never user content —
            // while the answer streams as it decodes.
            // `reasoning_format: "none"` keeps the thinking inline in
            // `content`, with a template-opened block's opener put back.
            let think_stream = if thinking != Some(false) && reasoning_inline {
                ThinkStream::inline(think_opened)
            } else {
                ThinkStream::new(thinking != Some(false), think_prefilled)
            };
            let think = std::sync::Arc::new(std::sync::Mutex::new(think_stream));
            // Tool-call holdback: once the model opens a call (any grammar
            // the parser knows), nothing more goes out as content — the
            // calls are parsed whole at the end and shipped as a
            // tool_calls delta; text that turns out not to be a call is
            // flushed then, never dropped.
            let holdback = std::sync::Arc::new(std::sync::Mutex::new(ToolHoldback::new()));
            let holdback_cb = holdback.clone();

            let callback: cortiq_engine::TokenCallback = {
                let think = think.clone();
                Box::new(move |token: &str| {
                    if let Some(stream) = &minimax_m3_stream_cb {
                        let out = stream.lock().expect("MiniMax M3 stream").push(token);
                        if out.is_empty() {
                            return !tx_tokens.is_closed();
                        }
                        let chunk = streaming::token_chunk(&id2, &model2, &out, created);
                        return tx_tokens.blocking_send(chunk).is_ok();
                    }
                    let release = think.lock().expect("think router").push(token);
                    if let Some(reasoning) = release.reasoning {
                        let chunk = streaming::reasoning_chunk(&id2, &model2, &reasoning, created);
                        if tx_tokens.blocking_send(chunk).is_err() {
                            return false;
                        }
                    }
                    let Some(content) = release.content else {
                        return !tx_tokens.is_closed();
                    };
                    // Every piece of content goes out through the tool
                    // holdback, so a call grammar opening in the answer is
                    // held whole.
                    let out = if tools_active {
                        holdback_cb.lock().expect("tool holdback").push(&content)
                    } else {
                        content
                    };
                    if out.is_empty() {
                        return !tx_tokens.is_closed();
                    }
                    let chunk = streaming::token_chunk(&id2, &model2, &out, created);
                    tx_tokens.blocking_send(chunk).is_ok()
                })
            };

            let generation = run_generation(
                state2.clone(),
                prompt_ids,
                vl_inputs,
                mimo_rows,
                sn_mrope,
                q4_media,
                nc_media,
                glm_media,
                max_tokens,
                request_mask,
                sampler_config,
                tools_owned.clone(),
                Some(callback),
                route_text,
                route_system,
                pre_decision,
                ticket,
            );
            // a client that leaves while its request waits or is read ends it there
            let outcome = tokio::select! {
                out = generation => out,
                _ = tx.closed() => return,
            };

            match outcome {
                Ok((result, elapsed_ms, decision, timings)) => {
                    if minimax_m3 {
                        state2
                            .runtime
                            .record_generation(result.tokens_generated, elapsed_ms, elapsed_ms)
                            .await;
                        // The strict whole-response parser remains the
                        // authority for recursive arguments and malformed
                        // XML. The incremental parser has only released a
                        // verified prefix of its public content.
                        let (plain, calls, _) =
                            extract_minimax_m3_response(&result.text, tools_owned.as_deref());
                        let tail = minimax_m3_stream
                            .as_ref()
                            .expect("MiniMax M3 parser")
                            .lock()
                            .expect("MiniMax M3 stream")
                            .finish(&plain);
                        if !tail.is_empty() {
                            let _ = tx
                                .send(streaming::token_chunk(&id, &model, &tail, created))
                                .await;
                        }
                        let finish = if calls.is_empty() {
                            result.finish_reason.clone()
                        } else {
                            let _ = tx
                                .send(streaming::tool_calls_chunk(
                                    &id,
                                    &model,
                                    serde_json::Value::Array(
                                        calls
                                            .into_iter()
                                            .enumerate()
                                            .map(|(index, mut call)| {
                                                call["index"] = serde_json::json!(index);
                                                call
                                            })
                                            .collect(),
                                    ),
                                    created,
                                ))
                                .await;
                            if let Some(t) = &called {
                                t.finish("tool_calls");
                            }
                            "tool_calls".to_string()
                        };
                        let mut usage = streaming::usage_chunk(
                            &id,
                            &model,
                            created,
                            result.prompt_tokens as u32,
                            result.tokens_generated as u32,
                        );
                        usage.x_cortiq_route =
                            route_json(decision.as_ref(), lookup_outcome.as_ref(), lookup_mode);
                        usage.timings = Some(timings);
                        let _ = tx.send(usage).await;
                        let mut fin = streaming::finish_chunk(&id, &model, &finish, created);
                        fin.timings = Some(timings);
                        let _ = tx.send(fin).await;
                        return;
                    }
                    // End-of-generation flush of the think router, by its
                    // own rules: a reply that never opened a block IS the
                    // answer; an unterminated block ships as
                    // reasoning_content — private thinking, never content.
                    let leftover = think.lock().expect("think router").finish();
                    if let Some(reasoning) = leftover.reasoning {
                        let _ = tx
                            .send(streaming::reasoning_chunk(&id, &model, &reasoning, created))
                            .await;
                    }
                    if let Some(out) = leftover.content {
                        let out = if tools_active {
                            holdback.lock().expect("tool holdback").push(&out)
                        } else {
                            out
                        };
                        if !out.is_empty() {
                            let _ = tx
                                .send(streaming::token_chunk(&id, &model, &out, created))
                                .await;
                        }
                    }
                    state2
                        .runtime
                        .record_generation(result.tokens_generated, elapsed_ms, elapsed_ms)
                        .await;
                    // Held tool markup: calls out, the rest back as content.
                    let (held_text, held_calls) =
                        std::mem::take(&mut *holdback.lock().expect("tool holdback"))
                            .finish(tools_owned.as_deref());
                    if !held_text.is_empty() {
                        let _ = tx
                            .send(streaming::token_chunk(&id, &model, &held_text, created))
                            .await;
                    }
                    let (plain2, mut calls, _) = if dsv41 {
                        extract_dsv41_result(&result, dsv41_thinking, &state2.tokenizer)
                    } else {
                        let (plain, _) = extract_tool_calls(&result.text, tools_owned.as_deref());
                        (plain, held_calls, None)
                    };
                    if calls.is_empty() {
                        if let Some(c) = bare_call_fallback(&plain2, &tool_names) {
                            calls = vec![c];
                        }
                    }
                    let finish = if calls.is_empty() {
                        result.finish_reason.clone()
                    } else {
                        let _ = tx
                            .send(streaming::tool_calls_chunk(
                                &id,
                                &model,
                                serde_json::Value::Array(
                                    calls
                                        .into_iter()
                                        .enumerate()
                                        .map(|(i, mut c)| {
                                            c["index"] = serde_json::json!(i);
                                            c
                                        })
                                        .collect(),
                                ),
                                created,
                            ))
                            .await;
                        if let Some(t) = &called {
                            t.finish("tool_calls");
                        }
                        "tool_calls".to_string()
                    };
                    // exact counts ahead of the finish chunk (OpenAI include_usage shape)
                    let mut usage = streaming::usage_chunk(
                        &id,
                        &model,
                        created,
                        result.prompt_tokens as u32,
                        result.tokens_generated as u32,
                    );
                    usage.x_cortiq_route =
                        route_json(decision.as_ref(), lookup_outcome.as_ref(), lookup_mode);
                    usage.timings = Some(timings);
                    let _ = tx.send(usage).await;
                    let mut fin = streaming::finish_chunk(&id, &model, &finish, created);
                    fin.timings = Some(timings);
                    let _ = tx.send(fin).await;
                }
                Err(_) => {
                    let _ = tx
                        .send(streaming::finish_chunk(&id, &model, "error", created))
                        .await;
                }
            }
        });

        stream.into_sse().into_response()
    } else {
        let prep_for_final = PreparedChat {
            prompt_ids: prompt_ids.clone(),
            vl_inputs: None,
            mimo_rows: None,
            sn_mrope: None,
            q4_media: None,
            nc_media: None,
            glm_media: None,
            max_tokens,
            request_mask: None,
            sampler_config: sampler_config.clone(),
            route_text: None,
            route_system: None,
            pre_decision: None,
            lookup_outcome: None,
            lookup_mode,
            minimax_m3,
            dsv41,
            dsv41_thinking,
            think_opened,
            think_prefilled,
            tools_owned: tools_owned.clone(),
            tool_names,
            tools_active,
            thinking: prep_thinking,
            reasoning_inline: prep_reasoning_inline,
            task_used: task_used.clone(),
        };
        let (result, elapsed_ms, decision, timings) = match run_generation(
            state.clone(),
            prompt_ids,
            vl_inputs,
            mimo_rows,
            sn_mrope,
            q4_media,
            nc_media,
            glm_media,
            max_tokens,
            request_mask,
            sampler_config,
            tools_owned.clone(),
            None,
            route_text,
            route_system,
            pre_decision,
            ticket,
        )
        .await
        {
            Ok(r) => r,
            Err(resp) => return resp,
        };

        state
            .runtime
            .record_generation(result.tokens_generated, elapsed_ms, elapsed_ms)
            .await;
        let status = state.runtime.status().await;
        let task_mask = state.runtime.masks().get(&task_used);

        let cortiq_meta = req.cortiq.as_ref().map(|_| CortiqResponseMeta {
            task_used,
            sparsity: task_mask.map(|m| m.sparsity).unwrap_or(0.0),
            active_layers: task_mask
                .map(|m| m.active_layer_count())
                .unwrap_or(state.runtime.model().arch().num_layers),
            execution_mode: format!("{:?}", status.execution_mode),
            tokens_per_second: result.tokens_generated as f64 / (elapsed_ms / 1000.0).max(1e-9),
            classification: None,
        });

        let (plain, calls, reasoning_content) =
            finalize_nonstream_output(&state, &prep_for_final, &result);
        let made_calls = !calls.is_empty();
        Json(ChatCompletionsResponse {
            id: request_id,
            object: "chat.completion".to_string(),
            created,
            model: req.model,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    // OpenAI shape: a pure tool-call turn has null content.
                    content: if made_calls && plain.is_empty() {
                        None
                    } else {
                        Some(plain.into())
                    },
                    tool_calls: made_calls.then_some(serde_json::Value::Array(calls)),
                    tool_call_id: None,
                    name: None,
                    reasoning_content,
                    response_format: None,
                    task: None,
                    wo_eos: None,
                },
                finish_reason: if made_calls {
                    if let Some(t) = &called {
                        t.finish("tool_calls");
                    }
                    "tool_calls".to_string()
                } else {
                    result.finish_reason.clone()
                },
            }],
            usage: Usage {
                prompt_tokens: result.prompt_tokens as u32,
                completion_tokens: result.tokens_generated as u32,
                total_tokens: (result.prompt_tokens + result.tokens_generated) as u32,
            },
            timings: Some(timings),
            cortiq: cortiq_meta,
            x_cortiq_route: route_json(decision.as_ref(), lookup_outcome.as_ref(), lookup_mode),
        })
        .into_response()
    }
}

/// Small-model fallback: the whole reply is ONE bare JSON object that
/// names a REQUESTED tool. Qwen-family minis often emit the call
/// without its <tool_call> wrapper; vLLM and llama.cpp both accept
/// this shape, and refusing it here would fail every agent loop on a
/// small model while a human can see the call sitting in the text.
/// Conditions are strict on purpose: tools were requested, the text
/// parses as a single object, `name` is a string matching a declared
/// tool, and `arguments` (when present) is an object.
pub(crate) fn bare_call_fallback(text: &str, allowed: &[String]) -> Option<serde_json::Value> {
    let t = text.trim();
    if !t.starts_with('{') || !t.ends_with('}') {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(t).ok()?;
    let name = v.get("name")?.as_str()?;
    if !allowed.iter().any(|a| a == name) {
        return None;
    }
    let args = call_arguments(&v);
    if !args.is_object() {
        return None;
    }
    Some(serde_json::json!({
        "id": format!("call_{}", uuid::Uuid::new_v4().simple()),
        "type": "function",
        "function": {
            "name": name,
            "arguments": serde_json::to_string(&args).unwrap_or_else(|_| "{}".into()),
        }
    }))
}

/// Parse a DeepSeek-V4.1 harmony completion. The engine normally decodes the
/// EOS marker, but a tokenizer configured to skip special tokens may omit it;
/// append one only for this strict parser and preserve raw text when malformed
/// or truncated.
fn extract_dsv41_completion(
    text: &str,
    thinking: bool,
) -> (String, Vec<serde_json::Value>, Option<String>) {
    let mode = if thinking {
        ThinkingMode::Thinking
    } else {
        ThinkingMode::Chat
    };
    let mut wire = text.to_string();
    if !wire.contains(dsv41_encoding::EOS_TOKEN) {
        wire.push_str(dsv41_encoding::EOS_TOKEN);
    }
    let Ok(message) = dsv41_encoding::parse_message_from_completion_text(&wire, mode) else {
        return (text.to_string(), Vec::new(), None);
    };
    let content = message
        .get("content")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string();
    let reasoning = message
        .get("reasoning_content")
        .and_then(serde_json::Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    let calls = message
        .get("tool_calls")
        .and_then(serde_json::Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .enumerate()
                .map(|(index, call)| {
                    let mut call = call.clone();
                    if call.get("id").is_none() {
                        call["id"] = serde_json::json!(format!("call_dsv41_{index}"));
                    }
                    call
                })
                .collect()
        })
        .unwrap_or_default();
    (content, calls, reasoning)
}

pub(crate) fn extract_dsv41_result(
    result: &GenerateResult,
    thinking: bool,
    tokenizer: &cortiq_engine::tokenizer::Tokenizer,
) -> (String, Vec<serde_json::Value>, Option<String>) {
    // `GenerateResult::text` uses the normal user-facing decoder, which may
    // drop special tokens. Reconstruct the harmony wire text from ids so EOS,
    // thinking markers, and DSML tags reach the strict parser.
    if !result.token_ids.is_empty() {
        let wire = tokenizer.decode_for_protocol(&result.token_ids);
        return extract_dsv41_completion(&wire, thinking);
    }
    extract_dsv41_completion(&result.text, thinking)
}

const THINK_PAIRS: &[(&str, &str)] = &[("<think>", "</think>"), ("[THINK]", "[/THINK]")];

fn find_first_tag(text: &str, tags: &[&str]) -> Option<(usize, &'static str)> {
    let mut best: Option<(usize, &'static str)> = None;
    for &tag in tags {
        if let Some(p) = text.find(tag) {
            let static_tag = THINK_PAIRS
                .iter()
                .flat_map(|&(o, c)| [o, c])
                .find(|&t| t == tag)
                .unwrap_or("");
            if best.is_none_or(|(bp, _)| p < bp) {
                best = Some((p, static_tag));
            }
        }
    }
    best
}

fn find_first_closer(text: &str, close_tag: Option<&'static str>) -> Option<(usize, &'static str)> {
    match close_tag {
        Some(tag) => text.find(tag).map(|p| (p, tag)),
        None => find_first_tag(text, &["</think>", "[/THINK]"]),
    }
}

/// Whether the rendered prompt ends in an opened `<think>` or `[THINK]` block.
fn prompt_ends_in_think(tok: &cortiq_engine::tokenizer::Tokenizer, ids: &[u32]) -> bool {
    let tail = &ids[ids.len().saturating_sub(4)..];
    let text = tok.decode_for_protocol(tail);
    let trimmed = text.trim_end();
    THINK_PAIRS.iter().any(|&(open, _)| trimmed.ends_with(open))
}

/// Where the reasoning of GLM-5.4, Ling-3.3-flash, Hy4-flash and NemoChonk is closed if it is still open, and with which token: a quarter of the answer's
/// budget (at most 4,096 tokens) is left for the answer itself, which would otherwise be empty. `.1`: the token with which the
/// answer opens its reasoning, where the prompt has not.
fn think_limit(state: &AppState, ids: &[u32], max_tokens: usize) -> Option<((u32, usize), Option<u32>)> {
    let opened = prompt_ends_in_think(&state.tokenizer, ids);
    let (open, close) = match state.runtime.model().arch().arch_name.as_str() {
        name if opened && cortiq_engine::glm_loop::runs(name) => THINK_PAIRS[0],
        "hy_v4_flash" if opened => ("<think:opensource>", "</think:opensource>"),
        "mistral_large5" => THINK_PAIRS[1],
        _ => return None,
    };
    let one = |t: &str| state.tokenizer.token_to_id(t);
    let open = if opened { None } else { Some(one(open)?) };
    Some(((one(close)?, max_tokens - (max_tokens / 4).min(4096)), open))
}

/// Whether the first text of a reply can still turn out to be an opening
/// `<think>` or `[THINK]` tag: nothing but whitespace yet, a prefix of a tag, or a tag.
fn may_open_think(buf: &str) -> bool {
    let t = buf.trim_start();
    t.is_empty() || THINK_PAIRS.iter().any(|&(open, _)| open.starts_with(t) || t.starts_with(open))
}

pub(crate) fn strip_think_block(s: &str) -> String {
    let mut rest = s;
    if let Some((pos, close)) = find_first_closer(rest, None) {
        rest = &rest[pos + close.len()..];
    } else if THINK_PAIRS.iter().any(|&(open, _)| rest.trim_start().starts_with(open)) {
        return String::new();
    }
    rest.trim_start_matches('\n').to_string()
}

/// What one step of the generic `<think>` / `[THINK]` router releases: thinking goes
/// to `reasoning_content`, the answer to `content`, either or both (one
/// step may carry the block closer together with the first answer text).
#[derive(Debug, Default, PartialEq)]
pub(crate) struct ThinkRelease {
    pub(crate) reasoning: Option<String>,
    pub(crate) content: Option<String>,
}

/// Incremental router for `<think>`/`</think>` and `[THINK]`/`[/THINK]`, the
/// same families `strip_think_block` handles whole. It replaces the old
/// pass-through filter: thinking is released as `reasoning_content` deltas
/// — never as user content — while the answer streams as it decodes.
/// A marker split across decoded tokens can never leak into a delta.
pub(crate) struct ThinkStream {
    phase: ThinkPhase,
    /// Text held back while a marker decision or a closer is pending.
    pending: String,
    /// Matched closing tag once an opener is seen (`None` matches either closer).
    close_tag: Option<&'static str>,
    /// A prompt ending inside an opened block (the template prefilled the
    /// opener): the reply is thinking from its first token.
    opener_prefilled: bool,
    /// Whether any reasoning text has shipped yet; the newline the
    /// template opens the block with is not worth a delta.
    reasoning_opened: bool,
    /// The closer came without answer text after it: the newlines that
    /// lead the answer are dropped, as the non-streaming split drops them
    /// (otherwise a lone `"\n\n"` delta precedes the answer or a call).
    trim_answer_lead: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ThinkPhase {
    /// Thinking requested: hold the first tokens until an opener is
    /// decided, then route. `pending` carries the undecided text.
    Deciding,
    /// Inside the block: release reasoning, watch for the closer.
    Reasoning,
    /// Block closed or never opened: plain answer pass-through.
    Answer,
    /// Thinking disabled: the old privacy filter — a prefilled empty
    /// block strips away, thinking never reaches the client.
    Stripping,
    /// `reasoning_format: "none"`: everything is content, thinking
    /// inline; `pending` holds a template-opened block's opener until the
    /// first token carries it out.
    Inline,
}

impl ThinkStream {
    pub(crate) fn new(thinking_on: bool, opener_prefilled: bool) -> Self {
        let phase = if !thinking_on {
            ThinkPhase::Stripping
        } else if opener_prefilled {
            ThinkPhase::Reasoning
        } else {
            ThinkPhase::Deciding
        };
        Self {
            phase,
            pending: String::new(),
            close_tag: None,
            opener_prefilled,
            reasoning_opened: false,
            trim_answer_lead: false,
        }
    }

    /// The inline router for `reasoning_format: "none"`: thinking stays in
    /// `content` as `<think>…</think>`; `opener` puts back the opener a
    /// template wrote into the prompt.
    pub(crate) fn inline(opener: bool) -> Self {
        Self {
            phase: ThinkPhase::Inline,
            pending: if opener { "<think>".to_string() } else { String::new() },
            close_tag: None,
            opener_prefilled: opener,
            reasoning_opened: false,
            trim_answer_lead: false,
        }
    }

    pub(crate) fn push(&mut self, token: &str) -> ThinkRelease {
        match self.phase {
            ThinkPhase::Answer if self.trim_answer_lead => {
                let text = token.trim_start_matches('\n');
                if text.is_empty() {
                    return ThinkRelease::default();
                }
                self.trim_answer_lead = false;
                ThinkRelease { reasoning: None, content: Some(text.to_string()) }
            }
            ThinkPhase::Answer => {
                ThinkRelease { reasoning: None, content: Some(token.to_string()) }
            }
            ThinkPhase::Inline => {
                let mut content = std::mem::take(&mut self.pending);
                content.push_str(token);
                ThinkRelease { reasoning: None, content: Some(content) }
            }
            ThinkPhase::Reasoning => self.reasoning_step(token),
            ThinkPhase::Deciding => {
                self.pending.push_str(token);
                if self.take_opener() {
                    return self.reasoning_step("");
                }
                self.decide_or_hold()
            }
            ThinkPhase::Stripping => {
                self.pending.push_str(token);
                self.strip_step()
            }
        }
    }

    /// Flush at end of generation, by the filter's own rules: a reply
    /// that never opened a block IS the answer; a stripping buffer that
    /// did open one stays private; an unterminated reasoning block ships
    /// as `reasoning_content` — private thinking, never user content.
    pub(crate) fn finish(&mut self) -> ThinkRelease {
        let pending = std::mem::take(&mut self.pending);
        match self.phase {
            ThinkPhase::Reasoning if !pending.is_empty() => {
                ThinkRelease { reasoning: Some(pending), content: None }
            }
            ThinkPhase::Stripping
                if THINK_PAIRS.iter().any(|&(open, _)| pending.contains(open)) =>
            {
                ThinkRelease::default()
            }
            ThinkPhase::Deciding | ThinkPhase::Stripping if !pending.is_empty() => {
                ThinkRelease { reasoning: None, content: Some(pending) }
            }
            _ => ThinkRelease::default(),
        }
    }

    /// Deciding text that opens with the marker enters Reasoning. Earlier
    /// non-whitespace text is ordinary content, as the old filter judged
    /// it; a marker elsewhere in the text never counts.
    fn take_opener(&mut self) -> bool {
        let lead = self.pending.len() - self.pending.trim_start().len();
        let Some(&(open, close)) = THINK_PAIRS
            .iter()
            .find(|&&(open, _)| self.pending[lead..].starts_with(open))
        else {
            return false;
        };
        self.pending = self.pending[lead + open.len()..].to_string();
        self.close_tag = Some(close);
        self.phase = ThinkPhase::Reasoning;
        true
    }

    /// A Deciding buffer that cannot open a block any more is the answer,
    /// in full, at once — a marker elsewhere in the text never counts.
    fn decide_or_hold(&mut self) -> ThinkRelease {
        let has_open = THINK_PAIRS.iter().any(|&(open, _)| self.pending.contains(open));
        let has_close = THINK_PAIRS.iter().any(|&(_, close)| self.pending.contains(close));
        let decided = (self.pending.len() > 100 && !has_open)
            || (!self.opener_prefilled && !may_open_think(&self.pending))
            || has_close;
        if !decided {
            return ThinkRelease::default();
        }
        let held = std::mem::take(&mut self.pending);
        self.phase = ThinkPhase::Answer;
        ThinkRelease { reasoning: None, content: Some(held) }
    }

    /// Reasoning ready to ship, with the template's opener newline and
    /// any empty lead dropped.
    fn ship_reasoning(&mut self, text: String) -> Option<String> {
        let text =
            if self.reasoning_opened { text } else { text.trim_start_matches('\n').to_string() };
        if text.is_empty() {
            return None;
        }
        self.reasoning_opened = true;
        Some(text)
    }

    /// One step in Reasoning: release everything but a suffix that could
    /// still grow into the closer; on the closer, the tail becomes the
    /// first answer text.
    fn reasoning_step(&mut self, token: &str) -> ThinkRelease {
        self.pending.push_str(token);
        if let Some((pos, close)) = find_first_closer(&self.pending, self.close_tag) {
            let whole = std::mem::take(&mut self.pending);
            let head = self.ship_reasoning(whole[..pos].to_string());
            let tail = whole[pos + close.len()..].trim_start_matches('\n').to_string();
            self.phase = ThinkPhase::Answer;
            self.trim_answer_lead = tail.is_empty();
            return ThinkRelease { reasoning: head, content: (!tail.is_empty()).then_some(tail) };
        }
        // Hold back the longest suffix that is still a prefix of any active
        // closer, so a marker split across tokens stays whole.
        let mut hold = self.pending.len();
        for (i, _) in self.pending.char_indices() {
            let suffix = &self.pending[i..];
            let matches_prefix = match self.close_tag {
                Some(close) => close.starts_with(suffix),
                None => THINK_PAIRS.iter().any(|&(_, close)| close.starts_with(suffix)),
            };
            if matches_prefix {
                hold = i;
                break;
            }
        }
        let reasoning = self.pending[..hold].to_string();
        self.pending = self.pending[hold..].to_string();
        ThinkRelease { reasoning: self.ship_reasoning(reasoning), content: None }
    }

    /// The privacy filter for thinking-disabled requests, exactly as the
    /// old filter behaved: a prefilled empty block strips away, a reply
    /// that cannot open one goes out at once, an unterminated block stays
    /// private.
    fn strip_step(&mut self) -> ThinkRelease {
        if let Some((pos, close)) = find_first_closer(&self.pending, self.close_tag) {
            let tail = self.pending[pos + close.len()..].trim_start_matches('\n').to_string();
            self.pending.clear();
            self.phase = ThinkPhase::Answer;
            self.trim_answer_lead = tail.is_empty();
            return ThinkRelease { reasoning: None, content: (!tail.is_empty()).then_some(tail) };
        }
        let has_open = THINK_PAIRS.iter().any(|&(open, _)| self.pending.contains(open));
        let decided = (self.pending.len() > 100 && !has_open)
            || (!self.opener_prefilled && !may_open_think(&self.pending));
        if !decided {
            return ThinkRelease::default();
        }
        let held = std::mem::take(&mut self.pending);
        self.phase = ThinkPhase::Answer;
        ThinkRelease { reasoning: None, content: Some(held) }
    }
}

/// Whole-reply routing for `<think>` and `[THINK]` dialects on the
/// non-streaming path, mirroring `ThinkStream`: a reply opening with the
/// block releases the body as `reasoning_content`; a block that never
/// closes is all reasoning; anything else stays ordinary content.
pub(crate) fn split_think_reply(
    text: &str,
    tools: Option<&[serde_json::Value]>,
) -> (String, Vec<serde_json::Value>, Option<String>) {
    let trimmed = text.trim_start();
    let Some(&(open, close)) = THINK_PAIRS
        .iter()
        .find(|&&(open, _)| trimmed.starts_with(open))
    else {
        let (plain, calls) = extract_tool_calls(text, tools);
        return (plain, calls, None);
    };
    let body = &trimmed[open.len()..];
    let Some(pos) = body.find(close) else {
        return (String::new(), Vec::new(), Some(body.to_string()));
    };
    let reasoning = body[..pos].trim_start_matches('\n').to_string();
    let plain = body[pos + close.len()..].trim_start_matches('\n').to_string();
    let (plain, calls) = extract_tool_calls(&plain, tools);
    (plain, calls, (!reasoning.is_empty()).then_some(reasoning))
}

// ─── Completions (legacy) ────────────────────────────────

#[derive(Deserialize)]
struct CompletionsRequest {
    model: String,
    prompt: String,
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default, alias = "repeat_penalty")]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    /// Absent: the file's own default, else [`default_budget`].
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    /// Run the engine's built-in tools (`calc`, `table`; `cortiq_engine::tools`)
    /// inside the completion: when the model's turn calls only built-in tools,
    /// the server answers them in tool turns and generates on, up to
    /// [`BUILTIN_ROUNDS`] times. `text` is then the last turn; the rounds are
    /// in `x_cortiq_tools` (`calls`, and `transcript`: what was inserted
    /// between the prompt and `text`). Off unless asked.
    #[serde(default)]
    builtin_tools: Option<bool>,
}

/// Built-in tool rounds one completion may run.
const BUILTIN_ROUNDS: usize = 4;

#[derive(Serialize)]
struct CompletionsResponse {
    id: String,
    object: String,
    created: u64,
    model: String,
    choices: Vec<CompletionChoice>,
    usage: Usage,
    #[serde(skip_serializing_if = "Option::is_none")]
    timings: Option<streaming::Timings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    x_cortiq_route: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    x_cortiq_tools: Option<serde_json::Value>,
}

#[derive(Serialize)]
struct CompletionChoice {
    text: String,
    index: u32,
    finish_reason: String,
}

async fn completions(
    State(state): State<Arc<AppState>>,
    ticket: Option<axum::Extension<Ticket>>,
    Json(req): Json<CompletionsRequest>,
) -> Response {
    let ticket = ticket.map(|t| t.0);
    if let Some(t) = &ticket {
        let limit = effective_max_tokens(&state, req.max_completion_tokens.or(req.max_tokens)) as usize;
        t.asked(false, None, None, limit);
    }
    let sampler_config = match request_sampler_from(
        file_sampler(&state),
        SamplerOptions {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            seed: req.seed,
            repetition_penalty: req.repetition_penalty,
            presence_penalty: req.presence_penalty,
        },
    ) {
        Ok(config) => config,
        Err(response) => return response,
    };
    let (_, request_mask) = state.runtime.active_selection().await;
    // Router v2 on /v1/completions: only a prompt that is exactly one
    // cmf-im-v1 user turn routes (on that turn's text; the lane generates
    // from the very same prompt, whose frame is the skill's contract) —
    // or, under `router.phi.system`, one system turn + one user turn (φ on
    // both, as the chat route). Raw text or a client-rendered transcript
    // runs the backbone — no φ over a whole history on every turn, no
    // skill outside its contract (R5/PHI-2).
    let routed = state
        .routing
        .as_ref()
        .and_then(|r| crate::route::completions_route_text(&req.prompt, r.reads_system()));
    let route_system: Option<String> = routed.as_ref().and_then(|(s, _)| s.clone());
    let route_text = routed.map(|(_, q)| (q, PromptFrame::CmfImV1));
    let not_routed = (state.routing.is_some() && route_text.is_none()).then(|| {
        RouteDecision::forced(
            cortiq_engine::router::RouteTarget::Backbone,
            crate::route::COMPLETIONS_NO_USER_TURN,
        )
    });
    // The lookup pre-pass (see chat_completions): a hit answers from the
    // table, or the user turn is re-rendered with the card prepended.
    let lookup_mode = lookup_mode_of(&state);
    let mut prompt = req.prompt.clone();
    let mut pre_decision: Option<PreDecision> = None;
    let mut lookup_outcome: Option<LookupOutcome> = None;
    match lookup_prepass(&state, route_text.as_ref(), route_system.as_deref(), &[]).await {
        Err(resp) => return resp,
        Ok(None) => {}
        Ok(Some(((d, prefix), outcome))) => {
            match &outcome {
                LookupOutcome::Answer(a) => {
                    let prompt_tokens = state
                        .tokenizer
                        .with_bos(state.tokenizer.encode(&req.prompt))
                        .len() as u32;
                    return Json(CompletionsResponse {
                        id: format!("cmf-{}", uuid::Uuid::new_v4()),
                        object: "text_completion".to_string(),
                        created: chrono::Utc::now().timestamp() as u64,
                        model: req.model,
                        choices: vec![CompletionChoice {
                            text: a.text.clone(),
                            index: 0,
                            finish_reason: "stop".to_string(),
                        }],
                        usage: Usage {
                            prompt_tokens,
                            completion_tokens: 0,
                            total_tokens: prompt_tokens,
                        },
                        timings: None,
                        x_cortiq_route: route_json(Some(&d), Some(&outcome), lookup_mode),
                        x_cortiq_tools: None,
                    })
                    .into_response();
                }
                LookupOutcome::Context(a) => {
                    if let Some((q, _)) = &route_text {
                        let user = cortiq_engine::lookup::context_prompt(&a.card, q);
                        prompt = match &route_system {
                            Some(sys) => cortiq_engine::router::render_cmf_im_v1_system(sys, &user),
                            None => cortiq_engine::router::render_cmf_im_v1(&user),
                        };
                    }
                }
                _ => {}
            }
            pre_decision = Some((d, prefix));
            lookup_outcome = Some(outcome);
        }
    }
    // A raw completion starts a fresh context: the tokenizer's BOS contract
    // holds here as in `run --raw` and the chat template. Without it a
    // Gemma prompt is one token short of what the model was trained on
    // (the humanizer's raw-prompt rewrite drifted from the chat one).
    let prompt_ids = state.tokenizer.with_bos(state.tokenizer.encode(&prompt));
    if let Some(resp) = too_long(&state.info, prompt_ids.len()).or_else(|| crowded(&state)) {
        return resp;
    }
    let max_new = effective_max_tokens(&state, req.max_completion_tokens.or(req.max_tokens)) as usize;

    let (mut result, mut elapsed_ms, decision, mut timings) = match run_generation(
        state.clone(),
        prompt_ids,
        None,
        None,
        None,
        None,
        None,
        None,
        max_new,
        request_mask.clone(),
        sampler_config.clone(),
        None,
        None,
        route_text,
        route_system,
        pre_decision,
        ticket.clone(),
    )
    .await
    {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    // Built-in tools: a turn that calls only `calc` / `table` is answered here
    // and the model goes on from the tool turns (the backbone, no routing).
    let (mut prompt_total, mut generated_total) = (result.prompt_tokens, result.tokens_generated);
    let mut tool_calls = Vec::new();
    let mut transcript = String::new();
    if req.builtin_tools.unwrap_or(false) {
        let mut so_far = prompt.clone();
        for _ in 0..BUILTIN_ROUNDS {
            let Some(round) = cortiq_engine::tools::round(&so_far, &result.text) else {
                break;
            };
            let next = cortiq_engine::tools::continue_prompt(&so_far, &result.text, &round);
            transcript.push_str(&next[so_far.len()..]);
            for (name, arguments, out) in &round.calls {
                tool_calls.push(serde_json::json!({"name": name, "arguments": arguments, "result": out}));
            }
            so_far = next;
            let ids = state.tokenizer.with_bos(state.tokenizer.encode(&so_far));
            let (r, ms, _, t) = match run_generation(
                state.clone(),
                ids,
                None,
                None,
                None,
                None,
                None,
                None,
                max_new,
                request_mask.clone(),
                sampler_config.clone(),
                None,
                None,
                None,
                None,
                None,
                ticket.clone(),
            )
            .await
            {
                Ok(r) => r,
                Err(resp) => return resp,
            };
            prompt_total += r.prompt_tokens;
            generated_total += r.tokens_generated;
            elapsed_ms += ms;
            timings = t;
            result = r;
        }
    }
    if let Some(d) = &not_routed {
        tracing::info!("{}", d.describe());
    }
    let decision = decision.or(not_routed);

    state
        .runtime
        .record_generation(generated_total, elapsed_ms, elapsed_ms)
        .await;

    Json(CompletionsResponse {
        id: format!("cmf-{}", uuid::Uuid::new_v4()),
        object: "text_completion".to_string(),
        created: chrono::Utc::now().timestamp() as u64,
        model: req.model,
        choices: vec![CompletionChoice {
            text: result.text,
            index: 0,
            finish_reason: result.finish_reason,
        }],
        usage: Usage {
            prompt_tokens: prompt_total as u32,
            completion_tokens: generated_total as u32,
            total_tokens: (prompt_total + generated_total) as u32,
        },
        timings: Some(timings),
        x_cortiq_route: route_json(decision.as_ref(), lookup_outcome.as_ref(), lookup_mode),
        x_cortiq_tools: (!tool_calls.is_empty())
            .then(|| serde_json::json!({"calls": tool_calls, "transcript": transcript})),
    })
    .into_response()
}

/// The answer's limit of a request that names none, on this file: the file's own, else the recommended one for a
/// context of so many positions ([`crate::recommended_output`]; 256 where the context is not known).
pub(crate) fn default_budget(model: &cortiq_core::CmfModel, context: usize) -> usize {
    match cortiq_engine::sampler::file_max_tokens(model.header.provenance.as_ref()) {
        Some(n) => n as usize,
        None if context == 0 => 256,
        None => crate::recommended_output(context),
    }
}

/// The completion budget of a request: the client's own number when it
/// sent one, else the Settings page's, else the file's recommendation (`header.provenance.sampling.
/// max_tokens`, written by `convert --sampling max_tokens=N`), else a quarter of the context, at most 32768.
pub(crate) fn effective_max_tokens(state: &AppState, requested: Option<u32>) -> u32 {
    requested
        .or_else(|| state.settings.answers().max_tokens)
        .unwrap_or_else(|| default_budget(state.runtime.model(), state.info.context_window) as u32)
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn minicpmo_merges_only_leading_instructions_without_losing_audio() {
        let messages: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
            {"role":"system", "content":"Start"},
            {"role":"developer", "content":[
                {"type":"input_audio", "input_audio":{"format":"wav","data":"AA=="}},
                {"type":"text","text":"Next"}
            ]},
            {"role":"user","content":"Hi"},
            {"role":"system","content":"Later"}
        ])).unwrap();
        let m = minicpmo_messages(&messages);
        assert_eq!(m.len(), 3);
        assert_eq!(m[0]["role"], "system");
        assert_eq!(m[0]["content"][0]["text"], "Start");
        assert_eq!(m[0]["content"][1]["input_audio"]["data"], "AA==");
        assert_eq!(m[0]["content"][2]["text"], "Next");
        assert_eq!(m[1]["role"], "user");
        assert_eq!(m[2]["content"], "Later");
    }

    #[test]
    fn chat_speech_is_explicit_and_preserves_request_fields() {
        let mut json = serde_json::json!({
            "model": "test", "seed": 73, "max_completion_tokens": 128,
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"format": "wav", "data": "AA=="}}
            ]}]
        });
        let parse = |v: &serde_json::Value| serde_json::from_value::<ChatRequest>(v.clone()).unwrap();
        // Input audio alone must not turn a transcription request into TTS.
        assert!(!parse(&json).speech().unwrap());
        json["modalities"] = serde_json::json!(["text"]);
        assert!(!parse(&json).speech().unwrap());
        json["modalities"] = serde_json::json!(["text", "audio"]);
        assert!(parse(&json).speech().is_err());
        json["audio"] = serde_json::json!({"voice": "default", "format": "wav"});
        let request = parse(&json);
        assert!(request.speech().unwrap());
        assert_eq!(request.chat.seed, Some(73));
        assert_eq!(request.chat.max_completion_tokens, Some(128));
        assert_eq!(message_to_json(&request.chat.messages[0]), json["messages"][0]);
        for (key, value) in [
            ("stream", serde_json::json!(true)),
            ("modalities", serde_json::json!(["audio"])),
            ("enable_thinking", serde_json::json!(true)),
            ("reasoning_effort", serde_json::json!("high")),
            ("tools", serde_json::json!([{"type": "function"}])),
            ("audio", serde_json::json!({"voice": "default", "format": "mp3"})),
            ("audio", serde_json::json!({"voice": "/private/voice.wav", "format": "wav"})),
            ("audio", serde_json::json!({"voice": "default", "url": "https://example.org", "format": "wav"})),
        ] {
            let mut bad = json.clone();
            bad[key] = value;
            assert!(parse(&bad).speech().is_err(), "{key}");
        }
    }

    #[test]
    fn chat_speech_wav_roundtrips_as_mono_pcm16() {
        use base64::Engine as _;
        let encoded = speech_wav(&[-2., -0.5, 0., 0.5, 2.]).unwrap();
        let bytes = base64::engine::general_purpose::STANDARD.decode(encoded).unwrap();
        assert_eq!(bytes.len(), 44 + 5 * 2);
        assert_eq!(&bytes[4..8], &46u32.to_le_bytes());
        assert_eq!(&bytes[34..36], &16u16.to_le_bytes());
        let wav = cortiq_engine::mimo_audio::decode_wav(&bytes).unwrap();
        assert_eq!(wav.sample_rate, 24_000);
        assert_eq!(wav.channels.len(), 1);
        assert_eq!(wav.frames(), 5);
        for (value, expected) in wav.channels[0].iter().zip([-1., -0.5, 0., 0.5, 1.]) {
            assert!((*value - expected).abs() < 0.0001);
        }
        assert!(speech_wav(&[]).is_err());
        assert!(speech_wav(&[f32::NAN]).is_err());
    }

    #[test]
    fn a_prompt_that_fills_the_card_is_refused() {
        let info = |hard_window| crate::ServerInfo { context_window: 100, hard_window, ..Default::default() };
        assert!(too_long(&info(true), 99).is_none());
        assert!(too_long(&info(false), 200).is_none());
        assert_eq!(too_long(&info(true), 100).unwrap().status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn first_text_is_held_only_while_it_can_open_a_think_block() {
        for held in ["", "\n", "<", "<thi", "\n<think>", "<think>\nplan"] {
            assert!(may_open_think(held), "{held:?}");
        }
        for free in ["Here", "\n```python", "<tool_call>", "</think>"] {
            assert!(!may_open_think(free), "{free:?}");
        }
    }

    #[test]
    fn think_stream_releases_reasoning_then_answer() {
        let mut stream = ThinkStream::new(true, false);
        let mut reasoning = String::new();
        let mut answer = String::new();
        // Both markers split across decoded tokens.
        for token in ["<th", "ink>plan t", "he step", "s\n</th", "ink>Hello", "!"] {
            let release = stream.push(token);
            reasoning += release.reasoning.as_deref().unwrap_or("");
            answer += release.content.as_deref().unwrap_or("");
        }
        assert_eq!(reasoning, "plan the steps\n");
        assert_eq!(answer, "Hello!");
    }

    #[test]
    fn think_stream_answer_without_a_block_never_waits() {
        let mut stream = ThinkStream::new(true, false);
        assert_eq!(stream.push("Sure").content.as_deref(), Some("Sure"));
        assert_eq!(stream.push(" thing").content.as_deref(), Some(" thing"));
        assert_eq!(stream.finish(), ThinkRelease::default());
    }

    #[test]
    fn think_stream_prefilled_opener_starts_in_reasoning() {
        let mut stream = ThinkStream::new(true, true);
        assert_eq!(stream.push("\nprivate").reasoning.as_deref(), Some("private"));
        let release = stream.push("</think>public");
        assert_eq!(release.reasoning, None);
        assert_eq!(release.content.as_deref(), Some("public"));
        assert_eq!(stream.push(" tail").content.as_deref(), Some(" tail"));
    }

    #[test]
    fn think_stream_unclosed_block_ships_reasoning_at_finish() {
        let mut stream = ThinkStream::new(true, false);
        assert_eq!(stream.push("<think>thin").reasoning.as_deref(), Some("thin"));
        // A closer split across tokens stays held, then ships as reasoning.
        assert_eq!(stream.push("</th").reasoning, None);
        let release = stream.finish();
        assert_eq!(release.reasoning.as_deref(), Some("</th"));
        assert_eq!(release.content, None);
    }

    #[test]
    fn think_stream_thinking_disabled_stays_private() {
        // A prefilled empty block strips to nothing.
        let mut stream = ThinkStream::new(false, false);
        assert_eq!(stream.push("</think>Hello").content.as_deref(), Some("Hello"));
        // An unterminated block never reaches the client.
        let mut stream = ThinkStream::new(false, false);
        let _ = stream.push("<think>private");
        assert_eq!(stream.finish(), ThinkRelease::default());
    }

    #[test]
    fn think_stream_drops_newlines_leading_the_answer() {
        // The closer arrives alone, the newlines in the next token: the
        // stream starts the answer where the non-streaming split does.
        let mut stream = ThinkStream::new(true, true);
        assert_eq!(stream.push("plan").reasoning.as_deref(), Some("plan"));
        assert_eq!(stream.push("</think>"), ThinkRelease::default());
        assert_eq!(stream.push("\n\n"), ThinkRelease::default());
        assert_eq!(stream.push("\nHi").content.as_deref(), Some("Hi"));
        assert_eq!(stream.push("\n\nmore").content.as_deref(), Some("\n\nmore"));
        // The same for the disabled-thinking strip of a prefilled empty block.
        let mut stream = ThinkStream::new(false, false);
        assert_eq!(stream.push("</think>"), ThinkRelease::default());
        assert_eq!(stream.push("\n\nOk").content.as_deref(), Some("Ok"));
    }

    #[test]
    fn think_stream_inline_keeps_thinking_in_content() {
        // A template-opened block: the opener comes back with the first token.
        let mut stream = ThinkStream::inline(true);
        assert_eq!(stream.push("\nplan").content.as_deref(), Some("<think>\nplan"));
        let release = stream.push("</think>Hi");
        assert_eq!(release.reasoning, None);
        assert_eq!(release.content.as_deref(), Some("</think>Hi"));
        assert_eq!(stream.finish(), ThinkRelease::default());
        // A reply that opens its own block passes through untouched.
        let mut stream = ThinkStream::inline(false);
        assert_eq!(stream.push("<think>x").content.as_deref(), Some("<think>x"));
    }

    #[test]
    fn reasoning_format_none_selects_inline() {
        let req: ChatCompletionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [],
            "reasoning_format": "none"
        }))
        .unwrap();
        assert!(req.reasoning_inline());
        let req: ChatCompletionsRequest =
            serde_json::from_value(serde_json::json!({"model": "m", "messages": []})).unwrap();
        assert!(!req.reasoning_inline());
    }

    #[test]
    fn split_think_reply_routes_block_and_answer() {
        let (plain, calls, reasoning) =
            split_think_reply("<think>\nreason it\n</think>\nAnswer.", None);
        assert_eq!(reasoning.as_deref(), Some("reason it\n"));
        assert_eq!(plain, "Answer.");
        assert!(calls.is_empty());

        let (_, _, reasoning) = split_think_reply("<think>never closed", None);
        assert_eq!(reasoning.as_deref(), Some("never closed"));

        let (plain, _, reasoning) = split_think_reply("Just an answer.", None);
        assert_eq!(plain, "Just an answer.");
        assert_eq!(reasoning, None);

        let (plain, calls, reasoning) = split_think_reply(
            "[THINK]check weather[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}",
            None,
        );
        assert_eq!(reasoning.as_deref(), Some("check weather"));
        assert_eq!(plain, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
    }

    #[test]
    fn think_stream_handles_tekken_split_tokens() {
        let mut s = ThinkStream::new(true, false);
        let mut r = String::new();
        let mut c = String::new();
        for tok in ["[TH", "INK]plan ", "it[/TH", "INK]Apple\n", "Banana"] {
            let rel = s.push(tok);
            if let Some(x) = rel.reasoning { r.push_str(&x); }
            if let Some(x) = rel.content { c.push_str(&x); }
        }
        let end = s.finish();
        if let Some(x) = end.reasoning { r.push_str(&x); }
        if let Some(x) = end.content { c.push_str(&x); }
        assert_eq!(r, "plan it");
        assert_eq!(c, "Apple\nBanana");

        let mut st = ThinkStream::new(false, false);
        let mut out = String::new();
        for tok in ["[TH", "INK]secret[/TH", "INK]{\"city\":\"Lisbon\"}"] {
            let rel = st.push(tok);
            assert!(rel.reasoning.is_none());
            if let Some(x) = rel.content { out.push_str(&x); }
        }
        if let Some(x) = st.finish().content { out.push_str(&x); }
        assert_eq!(out, "{\"city\":\"Lisbon\"}");
    }

    #[test]
    fn minimax_m3_requires_a_native_template() {
        let tok = cortiq_engine::tokenizer::Tokenizer::byte_level();
        assert_eq!(
            require_minimax_m3_native_template(&tok).unwrap_err(),
            MINIMAX_M3_TEMPLATE_REQUIRED
        );
        let mut blank = cortiq_engine::tokenizer::Tokenizer::byte_level();
        blank.chat_template = Some(" \n\t ".to_string());
        assert_eq!(
            require_minimax_m3_native_template(&blank).unwrap_err(),
            MINIMAX_M3_TEMPLATE_REQUIRED
        );
    }

    #[test]
    fn minimax_m3_text_only_ingress_rejects_media_and_keeps_history_reasoning() {
        let image: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]
        }))
        .unwrap();
        let error = minimax_m3_messages(&[image]).unwrap_err();
        assert!(error.contains("text-only"), "{error}");
        assert!(error.contains("image_url"), "{error}");
        for kind in ["input_audio", "video"] {
            let message: ChatMessage = serde_json::from_value(serde_json::json!({
                "role": "user",
                "content": [{"type": kind, "data": "AA=="}]
            }))
            .unwrap();
            let error = minimax_m3_messages(&[message]).unwrap_err();
            assert!(error.contains("text-only"), "{error}");
            assert!(error.contains(kind), "{error}");
        }

        let messages: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
            {
                "role": "assistant",
                "content": "I'll look it up.",
                "reasoning_content": "Need the weather tool.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                }]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "text", "text": "sunny"}]
            }
        ]))
        .unwrap();
        let rendered = minimax_m3_messages(&messages).unwrap();
        assert_eq!(rendered[0]["reasoning_content"], "Need the weather tool.");
        assert_eq!(rendered[0]["tool_calls"][0]["function"]["arguments"], serde_json::json!({"city": "Paris"}));
        assert_eq!(rendered[1]["content"], "sunny");
    }

    #[test]
    fn minimax_m3_reasoning_effort_is_a_template_string() {
        let high = serde_json::json!("high");
        assert_eq!(
            minimax_m3_reasoning_effort(Some(&high)).unwrap().as_deref(),
            Some("high")
        );
        let numeric = serde_json::json!(32);
        assert!(minimax_m3_reasoning_effort(Some(&numeric)).is_err());
        let blank = serde_json::json!("  ");
        assert!(minimax_m3_reasoning_effort(Some(&blank)).is_err());
    }

    #[test]
    fn reasoning_effort_reaches_only_templates_that_read_it() {
        let req = |extra: serde_json::Value| -> ChatCompletionsRequest {
            let mut body = serde_json::json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}]
            });
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            serde_json::from_value(body).unwrap()
        };
        let field = req(serde_json::json!({"reasoning_effort": "high"}));
        let kwargs = req(serde_json::json!({"chat_template_kwargs": {"reasoning_effort": "low"}}));
        let mut tok = cortiq_engine::tokenizer::Tokenizer::byte_level();
        tok.chat_template = Some("{{ messages[0].content }}".to_string());
        assert_eq!(template_reasoning_effort(&tok, &field), None);
        tok.chat_template = Some("{{ reasoning_effort | default('medium', true) }}".to_string());
        assert_eq!(template_reasoning_effort(&tok, &field).as_deref(), Some("high"));
        assert_eq!(template_reasoning_effort(&tok, &kwargs).as_deref(), Some("low"));
        assert_eq!(template_reasoning_effort(&tok, &req(serde_json::json!({}))), None);
    }

    #[test]
    fn reasoning_effort_reaches_tekken_model_settings() {
        let req = |extra: serde_json::Value| -> ChatCompletionsRequest {
            let mut body = serde_json::json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}]
            });
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            serde_json::from_value(body).unwrap()
        };
        let tk = serde_json::json!({
            "config": {
                "pattern": "\\s+|[^\\s]+",
                "default_num_special_tokens": 16,
                "num_vocab_tokens": 32,
                "version": "v15"
            },
            "vocab": [
                {"rank": 0, "token_bytes": "YQ==", "token_str": "a"}
            ],
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": true},
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
                {"rank": 3, "token_str": "[INST]", "is_control": true},
                {"rank": 4, "token_str": "[/INST]", "is_control": true},
                {"rank": 5, "token_str": "[MODEL_SETTINGS]", "is_control": true},
                {"rank": 6, "token_str": "[/MODEL_SETTINGS]", "is_control": true}
            ]
        });
        let tok = cortiq_engine::tokenizer::Tokenizer::from_json(&tk.to_string()).unwrap();
        let field = req(serde_json::json!({"reasoning_effort": "medium"}));
        let kwargs = req(serde_json::json!({"chat_template_kwargs": {"reasoning_effort": "xhigh"}}));
        assert_eq!(template_reasoning_effort(&tok, &field).as_deref(), Some("medium"));
        assert_eq!(template_reasoning_effort(&tok, &kwargs).as_deref(), Some("xhigh"));
        assert_eq!(template_reasoning_effort(&tok, &req(serde_json::json!({}))), None);

        // Tekken without [MODEL_SETTINGS] ignores reasoning_effort.
        let tk_no_ms = serde_json::json!({
            "config": {
                "pattern": "\\s+|[^\\s]+",
                "default_num_special_tokens": 16,
                "num_vocab_tokens": 32,
                "version": "v15"
            },
            "vocab": [
                {"rank": 0, "token_bytes": "YQ==", "token_str": "a"}
            ],
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": true},
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
                {"rank": 3, "token_str": "[INST]", "is_control": true},
                {"rank": 4, "token_str": "[/INST]", "is_control": true}
            ]
        });
        let tok_no_ms = cortiq_engine::tokenizer::Tokenizer::from_json(&tk_no_ms.to_string()).unwrap();
        assert_eq!(template_reasoning_effort(&tok_no_ms, &field), None);
    }

    #[test]
    fn mimo_content_blocks_reach_shared_ingress_without_flattening() {
        let wire = serde_json::json!({"role":"user", "content":[
            {"type":"text", "text":"before"},
            {"type":"image_url", "image_url":{"url":"x.png"}},
            {"type":"text", "text":"after"},
            {"type":"input_audio", "input_audio":{"data":"AA==", "format":"wav"}},
            {"type":"video", "video":{"path":"clip.y4m"}}]});
        let msg: ChatMessage = serde_json::from_value(wire.clone()).unwrap();
        let preserved = message_to_json(&msg);
        assert_eq!(preserved["content"], wire["content"]);
        assert!(cortiq_engine::mimo_ingress::has_media(&[preserved]).unwrap());
    }

    #[test]
    fn sampler_options_start_from_defaults_and_validate_ranges() {
        let opts = |temperature, top_p, seed| SamplerOptions {
            temperature,
            top_p,
            seed,
            ..Default::default()
        };
        let changed = request_sampler(opts(Some(0.2), Some(0.5), Some(7))).unwrap();
        assert_eq!(changed.temperature, 0.2);
        assert_eq!(changed.top_p, 0.5);
        assert_eq!(changed.seed, Some(7));
        assert_eq!(changed.repetition_penalty, SamplerConfig::default().repetition_penalty);

        let fresh = request_sampler(opts(None, None, None)).unwrap();
        let defaults = SamplerConfig::default();
        assert_eq!(fresh.temperature, defaults.temperature);
        assert_eq!(fresh.top_p, defaults.top_p);
        assert_eq!(fresh.seed, None);

        assert!(request_sampler(opts(Some(-1.0), None, None)).is_err());
        assert!(request_sampler(opts(None, Some(1.1), None)).is_err());
        assert!(request_sampler(SamplerOptions {
            repetition_penalty: Some(0.0),
            ..Default::default()
        })
        .is_err());
        assert!(request_sampler(SamplerOptions {
            min_p: Some(1.5),
            ..Default::default()
        })
        .is_err());
    }

    /// A file's sampling recommendation is the base; request fields win,
    /// and `top_k: -1` (vLLM's "off") means off.
    #[test]
    fn file_sampling_is_the_base_and_requests_override_it() {
        let base = SamplerConfig::from_provenance(Some(&serde_json::json!({"sampling": {
            "temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0
        }})));
        let plain = request_sampler_from(base.clone(), SamplerOptions::default()).unwrap();
        assert_eq!(
            (plain.temperature, plain.top_p, plain.top_k, plain.min_p, plain.repetition_penalty),
            (1.0, 0.95, 0, 0.0, 1.0)
        );
        let req: ChatCompletionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "x"}],
            "top_k": -1, "min_p": 0.1, "repeat_penalty": 1.05
        }))
        .unwrap();
        let over = request_sampler_from(
            base,
            SamplerOptions {
                top_k: req.top_k,
                min_p: req.min_p,
                repetition_penalty: req.repetition_penalty,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((over.top_k, over.min_p, over.repetition_penalty), (0, 0.1, 1.05));
    }

    /// `temperature: 0` is greedy in the CLI's `--greedy` sense: no
    /// repetition penalty unless the request sets one, so the request
    /// takes the engine's speculative fast path.
    #[test]
    fn greedy_request_drops_the_repetition_penalty_unless_set() {
        let greedy = request_sampler(SamplerOptions {
            temperature: Some(0.0),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(greedy.repetition_penalty, 1.0);
        assert_eq!(greedy.presence_penalty, 0.0);
        let pinned = request_sampler(SamplerOptions {
            temperature: Some(0.0),
            repetition_penalty: Some(1.1),
            presence_penalty: Some(1.5),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(pinned.repetition_penalty, 1.1);
        assert_eq!(pinned.presence_penalty, 1.5);
    }

    /// Cline / Roo-style clients send `content` as a block array once they
    /// attach file context. Both shapes must deserialize, and the array must
    /// flatten to the same prompt text a flat string would give.
    #[test]
    fn content_accepts_both_a_string_and_a_block_array() {
        let flat: ChatMessage =
            serde_json::from_str(r#"{"role":"user","content":"hello"}"#).unwrap();
        assert_eq!(flat.content.as_ref().unwrap().text(), "hello");

        let blocks: ChatMessage = serde_json::from_str(
            r#"{"role":"user","content":[
                 {"type":"text","text":"file context"},
                 {"type":"text","text":"the question"}]}"#,
        )
        .unwrap();
        assert_eq!(
            blocks.content.as_ref().unwrap().text(),
            "file context\nthe question"
        );

        // A non-text block must not fail the turn — it contributes nothing.
        let mixed: ChatMessage = serde_json::from_str(
            r#"{"role":"user","content":[
                 {"type":"image_url","image_url":{"url":"data:x"}},
                 {"type":"text","text":"describe"}]}"#,
        )
        .unwrap();
        assert_eq!(mixed.content.as_ref().unwrap().text(), "describe");

        // And a whole request round-trips, which is what 422'd before.
        let req: ChatCompletionsRequest = serde_json::from_str(
            r#"{"model":"m","messages":[
                 {"role":"system","content":[{"type":"text","text":"sys"}]},
                 {"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(req.messages[0].content.as_ref().unwrap().text(), "sys");
        assert_eq!(req.messages[1].content.as_ref().unwrap().text(), "hi");
    }

    #[test]
    fn cancel_on_drop_sets_flag_only_while_armed() {
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let mut guard = CancelOnDrop {
                cancel: std::sync::Arc::clone(&flag),
                armed: true,
            };
            guard.armed = false;
        }
        assert!(!flag.load(std::sync::atomic::Ordering::Relaxed));

        {
            let _guard = CancelOnDrop {
                cancel: std::sync::Arc::clone(&flag),
                armed: true,
            };
        }
        assert!(flag.load(std::sync::atomic::Ordering::Relaxed));
    }
}
