//! OpenAI Responses API (`/v1/responses` + `/v1/conversations`), translated onto
//! the server's shared inference, tool-calling, routing, and multimodal pipeline.

use crate::AppState;
use crate::monitor::Ticket;
use crate::openai::{
    ChatCompletionsRequest, ChatMessage, ChatPrepOutcome, ContentBlock, CortiqExtension,
    MessageContent, PreparedChat, ThinkStream, bare_call_fallback, effective_max_tokens,
    error_response, extract_dsv41_result, finalize_nonstream_output, prepare_chat, route_json,
    run_generation,
};
use crate::tool_calls::{MiniMaxM3Stream, ToolHoldback, extract_minimax_m3_response, extract_tool_calls};
use axum::{
    Extension, Router,
    extract::{Path, Query, State},
    http::StatusCode,
    response::{
        IntoResponse, Json, Response,
        sse::{Event, Sse},
    },
    routing::{get, post},
};
use futures::stream::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use tokio::sync::mpsc;

const STORE_CAPACITY: usize = 1024;
const CONV_CAPACITY: usize = 256;
/// Default memory budget of each store (responses, conversations), MiB; `CMF_RESPONSES_STORE_MB` sets it.
const STORE_MB_DEFAULT: usize = 128;

/// The memory budget of each store in bytes: `CMF_RESPONSES_STORE_MB` (MiB), else [`STORE_MB_DEFAULT`].
fn store_budget() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let mb = std::env::var("CMF_RESPONSES_STORE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(STORE_MB_DEFAULT);
        mb.saturating_mul(1 << 20)
    })
}

/// Register OpenAI Responses & Conversations API routes with isolated per-router stores.
pub fn routes() -> Router<Arc<AppState>> {
    let store = Arc::new(ResponseStore::default());
    Router::new()
        .route("/v1/responses", post(create_response))
        .route("/v1/responses/input_tokens", post(count_input_tokens))
        .route("/v1/responses/{id}", get(get_response).delete(delete_response))
        .route("/v1/responses/{id}/input_items", get(list_input_items))
        .route("/v1/responses/{id}/cancel", post(cancel_response))
        .route("/v1/conversations", post(create_conversation))
        .route(
            "/v1/conversations/{id}",
            get(get_conversation).delete(delete_conversation),
        )
        .route("/v1/conversations/{id}/items", get(list_conversation_items))
        .layer(Extension(store))
}

// ─── Bounded in-memory stores ────────────────────────────

/// A stored entry's approximate memory: the length of its JSON form. An `input_image` sent as a `data:` URL is
/// stored whole, and every response of a `previous_response_id` chain keeps the chain's history again, so a count
/// alone does not bound the stores.
trait Weigh {
    fn bytes(&self) -> usize;
}

/// The length of `v` serialized as JSON, without building the text.
fn json_len<V: Serialize + ?Sized>(v: &V) -> usize {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut c = Count(0);
    let _ = serde_json::to_writer(&mut c, v);
    c.0
}

/// Oldest-first eviction by count (`cap`) and by memory (`budget` bytes). The entry just written is never the one
/// evicted, so one entry larger than the budget stays alone until the next write.
struct BoundedMap<T> {
    cap: usize,
    budget: usize,
    bytes: usize,
    order: VecDeque<String>,
    items: HashMap<String, (T, usize)>,
}

impl<T: Weigh> BoundedMap<T> {
    fn new(cap: usize, budget: usize) -> Self {
        Self {
            cap,
            budget,
            bytes: 0,
            order: VecDeque::new(),
            items: HashMap::new(),
        }
    }

    fn insert(&mut self, id: String, entry: T) {
        let size = entry.bytes();
        if let Some((_, old)) = self.items.insert(id.clone(), (entry, size)) {
            self.bytes -= old;
        } else {
            self.order.push_back(id.clone());
        }
        self.bytes += size;
        self.evict(&id);
    }

    /// Drop the oldest entries other than `keep` while the map is over its count or its budget.
    fn evict(&mut self, keep: &str) {
        while self.items.len() > self.cap || self.bytes > self.budget {
            let Some(pos) = self.order.iter().position(|k| k != keep) else { break };
            let Some(oldest) = self.order.remove(pos) else { break };
            if let Some((_, size)) = self.items.remove(&oldest) {
                self.bytes -= size;
            }
        }
    }

    fn get(&self, id: &str) -> Option<&T> {
        self.items.get(id).map(|(t, _)| t)
    }

    /// Change an entry in place; its size is measured again and the map evicted back within its budget.
    fn update(&mut self, id: &str, f: impl FnOnce(&mut T)) -> bool {
        let Some((entry, size)) = self.items.get_mut(id) else {
            return false;
        };
        f(entry);
        let now = entry.bytes();
        self.bytes = self.bytes - *size + now;
        *size = now;
        self.evict(id);
        true
    }

    fn delete(&mut self, id: &str) -> bool {
        let Some((_, size)) = self.items.remove(id) else {
            return false;
        };
        self.bytes -= size;
        self.order.retain(|x| x != id);
        true
    }
}

#[derive(Clone)]
pub(crate) struct StoredResponse {
    pub(crate) response: Value,
    pub(crate) messages: Vec<ChatMessage>,
    pub(crate) had_instructions: bool,
    pub(crate) input_items: Vec<Value>,
    pub(crate) cancel: Option<Arc<AtomicBool>>,
}

#[derive(Clone)]
pub(crate) struct StoredConversation {
    pub(crate) id: String,
    pub(crate) created_at: u64,
    pub(crate) metadata: Value,
    pub(crate) messages: Vec<ChatMessage>,
    pub(crate) items: Vec<Value>,
}

impl Weigh for StoredResponse {
    fn bytes(&self) -> usize {
        json_len(&self.response) + json_len(&self.messages) + json_len(&self.input_items)
    }
}

impl Weigh for StoredConversation {
    fn bytes(&self) -> usize {
        json_len(&self.metadata) + json_len(&self.messages) + json_len(&self.items)
    }
}

impl StoredConversation {
    fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "object": "conversation",
            "created_at": self.created_at,
            "metadata": self.metadata,
        })
    }
}

struct StoreInner {
    responses: BoundedMap<StoredResponse>,
    conversations: BoundedMap<StoredConversation>,
}

impl Default for StoreInner {
    fn default() -> Self {
        Self::with_budget(store_budget())
    }
}

impl StoreInner {
    fn with_budget(budget: usize) -> Self {
        Self {
            responses: BoundedMap::new(STORE_CAPACITY, budget),
            conversations: BoundedMap::new(CONV_CAPACITY, budget),
        }
    }
}

#[derive(Default)]
pub(crate) struct ResponseStore {
    inner: Mutex<StoreInner>,
}

impl ResponseStore {
    /// A store whose responses and conversations each keep within `budget` bytes.
    #[cfg(test)]
    fn with_budget(budget: usize) -> Self {
        Self { inner: Mutex::new(StoreInner::with_budget(budget)) }
    }

    pub(crate) fn insert(&self, id: String, entry: StoredResponse) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .responses
            .insert(id, entry);
    }

    pub(crate) fn get(&self, id: &str) -> Option<StoredResponse> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .responses
            .get(id)
            .cloned()
    }

    pub(crate) fn update(&self, id: &str, f: impl FnOnce(&mut StoredResponse)) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .responses
            .update(id, f)
    }

    pub(crate) fn delete(&self, id: &str) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .responses
            .delete(id)
    }

    pub(crate) fn insert_conversation(&self, conv: StoredConversation) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .conversations
            .insert(conv.id.clone(), conv);
    }

    pub(crate) fn get_conversation(&self, id: &str) -> Option<StoredConversation> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .conversations
            .get(id)
            .cloned()
    }

    pub(crate) fn update_conversation(&self, id: &str, f: impl FnOnce(&mut StoredConversation)) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .conversations
            .update(id, f)
    }

    pub(crate) fn delete_conversation(&self, id: &str) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .conversations
            .delete(id)
    }
}

// ─── Request & response schemas ──────────────────────────

#[derive(Deserialize, Serialize, Clone, Default)]
pub(crate) struct ResponseReasoning {
    #[serde(default)]
    pub(crate) effort: Option<Value>,
    #[serde(default)]
    pub(crate) summary: Option<String>,
}

#[derive(Deserialize, Clone)]
#[serde(untagged)]
pub(crate) enum ResponseInput {
    Text(String),
    Items(Vec<Value>),
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct ResponsesRequest {
    pub(crate) model: String,
    pub(crate) input: Option<ResponseInput>,
    pub(crate) instructions: Option<String>,
    pub(crate) previous_response_id: Option<String>,
    pub(crate) conversation: Option<Value>,
    pub(crate) tools: Option<Vec<Value>>,
    pub(crate) tool_choice: Option<Value>,
    pub(crate) reasoning: Option<ResponseReasoning>,
    pub(crate) max_output_tokens: Option<u32>,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) seed: Option<u64>,
    pub(crate) top_k: Option<i64>,
    pub(crate) min_p: Option<f32>,
    #[serde(alias = "repeat_penalty")]
    pub(crate) repetition_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) enable_thinking: Option<bool>,
    pub(crate) chat_template_kwargs: Option<Value>,
    pub(crate) reasoning_format: Option<String>,
    pub(crate) stream: bool,
    pub(crate) background: Option<bool>,
    pub(crate) store: Option<bool>,
    pub(crate) parallel_tool_calls: Option<bool>,
    pub(crate) truncation: Option<String>,
    pub(crate) text: Option<Value>,
    pub(crate) metadata: Option<Value>,
    pub(crate) user: Option<String>,
    pub(crate) cortiq: Option<CortiqExtension>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct CreateConversationRequest {
    items: Option<Vec<Value>>,
    metadata: Option<Value>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ListQuery {
    limit: Option<usize>,
    order: Option<String>,
}

#[derive(Clone)]
struct ExtractedCall {
    item_id: String,
    call_id: String,
    name: String,
    arguments: String,
}

#[derive(Clone)]
struct ResponseMeta {
    id: String,
    created_at: u64,
    model: String,
    instructions: Option<String>,
    max_output_tokens: u32,
    parallel_tool_calls: bool,
    previous_response_id: Option<String>,
    conversation_id: Option<String>,
    background: bool,
    reasoning: Value,
    store: bool,
    temperature: Option<f32>,
    text: Value,
    tool_choice: Value,
    tools: Vec<Value>,
    top_p: Option<f32>,
    truncation: String,
    user: Option<String>,
    metadata: Value,
}

// ─── Tool, input, and structured-output translation ─────

pub(crate) fn extract_conversation_id(raw: Option<&Value>) -> Result<Option<String>, String> {
    let Some(v) = raw else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    if let Some(s) = v.as_str() {
        if s.trim().is_empty() {
            return Err("\"conversation\" string must not be empty".into());
        }
        return Ok(Some(s.to_string()));
    }
    if let Some(id) = v.get("id").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
        return Ok(Some(id.to_string()));
    }
    Err("\"conversation\" must be a conversation id string or {\"id\": \"...\"}".into())
}

/// Normalize Responses API tool declarations and `tool_choice` into the
/// nested OpenAI Chat Completions shape expected by local Jinja templates.
pub(crate) fn normalize_response_tools(
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
) -> Result<(Option<Vec<Value>>, Option<Value>), String> {
    let mut normalized = Vec::new();
    if let Some(items) = tools {
        for item in items {
            let kind = item.get("type").and_then(Value::as_str).unwrap_or("function");
            if kind != "function" {
                return Err(format!(
                    "built-in Responses API tool type {kind:?} is not supported on this local server; only function/MCP tools (type \"function\") are supported"
                ));
            }
            if let Some(func) = item.get("function").filter(|f| f.is_object()) {
                let mut f = func.clone();
                if f.get("name").and_then(Value::as_str).is_none_or(str::is_empty) {
                    return Err("function tool must specify a non-empty \"name\"".into());
                }
                if f.get("parameters").is_none() {
                    f["parameters"] = json!({"type": "object", "properties": {}});
                }
                normalized.push(json!({"type": "function", "function": f}));
            } else {
                let Some(name) = item.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                    return Err("function tool must specify a non-empty \"name\"".into());
                };
                let mut f = Map::new();
                f.insert("name".into(), Value::String(name.to_string()));
                if let Some(desc) = item.get("description") {
                    f.insert("description".into(), desc.clone());
                }
                let params = item
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                f.insert("parameters".into(), params);
                if let Some(strict) = item.get("strict") {
                    f.insert("strict".into(), strict.clone());
                }
                normalized.push(json!({"type": "function", "function": Value::Object(f)}));
            }
        }
    }

    let Some(choice) = tool_choice else {
        return Ok(((!normalized.is_empty()).then_some(normalized), None));
    };

    if let Some(s) = choice.as_str() {
        return match s {
            "none" => Ok((None, Some(Value::String("none".into())))),
            "auto" | "required" => Ok(((!normalized.is_empty()).then_some(normalized), Some(Value::String(s.into())))),
            other => Err(format!("unsupported tool_choice string {other:?}")),
        };
    }

    let Some(obj) = choice.as_object() else {
        return Err("tool_choice must be a string or object".into());
    };
    let kind = obj.get("type").and_then(Value::as_str).unwrap_or("function");
    match kind {
        "function" => {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| obj.get("function").and_then(|f| f.get("name")).and_then(Value::as_str))
                .ok_or("function tool_choice must specify \"name\"")?;
            let mapped = json!({"type": "function", "function": {"name": name}});
            Ok(((!normalized.is_empty()).then_some(normalized), Some(mapped)))
        }
        "allowed_tools" => {
            let mode = obj.get("mode").and_then(Value::as_str).unwrap_or("auto");
            if mode == "none" {
                return Ok((None, Some(Value::String("none".into()))));
            }
            let allowed_names: Vec<String> = obj
                .get("tools")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|t| {
                            t.get("name")
                                .and_then(Value::as_str)
                                .or_else(|| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str))
                                .map(str::to_string)
                        })
                        .collect()
                })
                .unwrap_or_default();
            if !allowed_names.is_empty() {
                normalized.retain(|t| {
                    t["function"]["name"]
                        .as_str()
                        .is_some_and(|n| allowed_names.iter().any(|a| a == n))
                });
            }
            Ok(((!normalized.is_empty()).then_some(normalized), Some(Value::String(mode.into()))))
        }
        other => Err(format!(
            "unsupported tool_choice type {other:?}; only \"function\" and \"allowed_tools\" are supported"
        )),
    }
}

fn convert_content_part(part: &Value) -> Result<Option<ContentBlock>, String> {
    if let Some(s) = part.as_str() {
        return Ok(Some(ContentBlock {
            kind: Some("text".into()),
            text: Some(s.to_string()),
            extra: Map::new(),
        }));
    }
    let Some(obj) = part.as_object() else {
        return Ok(None);
    };
    let kind = obj.get("type").and_then(Value::as_str).unwrap_or("text");
    match kind {
        "input_text" | "output_text" | "text" | "refusal" => {
            let text = obj
                .get("text")
                .or_else(|| obj.get("refusal"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            Ok(Some(ContentBlock {
                kind: Some("text".into()),
                text: Some(text),
                extra: Map::new(),
            }))
        }
        "input_image" | "image_url" => {
            let url = obj
                .get("image_url")
                .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                .or_else(|| obj.get("url").and_then(Value::as_str));
            let Some(url) = url else {
                return Err("input_image block requires an \"image_url\" or \"url\" string".into());
            };
            let mut img = Map::new();
            img.insert("url".into(), Value::String(url.to_string()));
            if let Some(detail) = obj
                .get("detail")
                .or_else(|| obj.get("image_url").and_then(|v| v.get("detail")))
            {
                img.insert("detail".into(), detail.clone());
            }
            let mut extra = Map::new();
            extra.insert("image_url".into(), Value::Object(img));
            Ok(Some(ContentBlock {
                kind: Some("image_url".into()),
                text: None,
                extra,
            }))
        }
        _ => {
            let mut extra = Map::new();
            for (k, v) in obj {
                if k != "type" && k != "text" {
                    extra.insert(k.clone(), v.clone());
                }
            }
            Ok(Some(ContentBlock {
                kind: Some(kind.to_string()),
                text: obj.get("text").and_then(Value::as_str).map(str::to_string),
                extra,
            }))
        }
    }
}

fn convert_message_content(raw: Option<&Value>) -> Result<Option<MessageContent>, String> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    if let Some(s) = raw.as_str() {
        return Ok(Some(MessageContent::Text(s.to_string())));
    }
    let Some(arr) = raw.as_array() else {
        return Err("message \"content\" must be a string, array, or null".into());
    };
    let mut blocks = Vec::with_capacity(arr.len());
    for part in arr {
        if let Some(b) = convert_content_part(part)? {
            blocks.push(b);
        }
    }
    if blocks
        .iter()
        .all(|b| b.kind.as_deref() == Some("text") && b.extra.is_empty())
    {
        let joined = blocks
            .iter()
            .filter_map(|b| b.text.as_deref())
            .collect::<Vec<_>>()
            .join("\n");
        return Ok(Some(MessageContent::Text(joined)));
    }
    Ok(Some(MessageContent::Blocks(blocks)))
}

fn extract_reasoning_item_text(obj: &Map<String, Value>) -> Option<String> {
    let collect_parts = |arr: &Vec<Value>| -> String {
        arr.iter()
            .filter_map(|v| v.get("text").and_then(Value::as_str).or_else(|| v.as_str()))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let content = obj
        .get("content")
        .and_then(Value::as_array)
        .map(collect_parts)
        .filter(|s| !s.is_empty());
    let summary = obj
        .get("summary")
        .and_then(Value::as_array)
        .map(collect_parts)
        .filter(|s| !s.is_empty());
    content.or(summary).or_else(|| {
        obj.get("text")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    })
}

fn extract_tool_output_text(raw: Option<&Value>) -> String {
    let Some(v) = raw else {
        return String::new();
    };
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    if let Some(arr) = v.as_array() {
        let mut out = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push(s.to_string());
            } else if let Some(s) = item.get("text").and_then(Value::as_str) {
                out.push(s.to_string());
            } else {
                out.push(item.to_string());
            }
        }
        return out.join("\n");
    }
    if v.is_null() {
        String::new()
    } else {
        v.to_string()
    }
}

fn push_tool_call_to_assistant(
    out: &mut Vec<ChatMessage>,
    call_id: String,
    name: String,
    arguments: String,
) {
    let tc = json!({
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments,
        }
    });
    if let Some(last) = out.last_mut().filter(|m| m.role == "assistant") {
        if let Some(Value::Array(arr)) = &mut last.tool_calls {
            arr.push(tc);
        } else {
            last.tool_calls = Some(Value::Array(vec![tc]));
        }
    } else {
        out.push(ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_calls: Some(Value::Array(vec![tc])),
            ..ChatMessage::default()
        });
    }
}

/// Produce canonical Responses API item objects (with stable IDs) for
/// `GET /v1/responses/{id}/input_items` and `GET /v1/conversations/{id}/items`.
pub(crate) fn normalize_input_items(input: Option<&ResponseInput>) -> Result<Vec<Value>, String> {
    let Some(input) = input else {
        return Ok(Vec::new());
    };
    match input {
        ResponseInput::Text(s) => Ok(vec![json!({
            "id": format!("msg_{}", uuid::Uuid::new_v4().simple()),
            "type": "message",
            "status": "completed",
            "role": "user",
            "content": [{"type": "input_text", "text": s}],
        })]),
        ResponseInput::Items(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(obj) = item.as_object() else {
                    return Err("each entry in \"input\" array must be an object".into());
                };
                let mut cloned = obj.clone();
                let kind_opt = cloned.get("type").and_then(Value::as_str);
                let is_message = kind_opt.is_none() || kind_opt == Some("message");
                let prefix = match kind_opt.unwrap_or("message") {
                    "reasoning" => "rs",
                    "function_call" => "fc",
                    "function_call_output" => "fco",
                    "message" => "msg",
                    _ => "item",
                };
                if cloned.get("id").and_then(Value::as_str).is_none_or(str::is_empty) {
                    cloned.insert(
                        "id".into(),
                        Value::String(format!("{prefix}_{}", uuid::Uuid::new_v4().simple())),
                    );
                }
                if is_message && !cloned.contains_key("type") {
                    cloned.insert("type".into(), Value::String("message".into()));
                }
                out.push(Value::Object(cloned));
            }
            Ok(out)
        }
    }
}

/// Translate `previous_response_id` / `conversation` history + `instructions` +
/// `input` into Chat Completions messages, returning `(messages, had_instructions)`.
pub(crate) fn translate_input_items(
    mut base_messages: Vec<ChatMessage>,
    had_prev_instructions: bool,
    instructions: Option<&str>,
    input: Option<&ResponseInput>,
) -> Result<(Vec<ChatMessage>, bool), String> {
    if had_prev_instructions && base_messages.first().is_some_and(|m| m.role == "system") {
        base_messages.remove(0);
    }

    let mut call_names: HashMap<String, String> = HashMap::new();
    for m in &base_messages {
        if let Some(Value::Array(arr)) = &m.tool_calls {
            for call in arr {
                if let (Some(id), Some(name)) = (
                    call.get("id").and_then(Value::as_str),
                    call.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str),
                ) {
                    call_names.insert(id.to_string(), name.to_string());
                }
            }
        }
    }

    let mut out = base_messages;
    match input {
        None => {}
        Some(ResponseInput::Text(s)) => {
            out.push(ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text(s.clone())),
                ..ChatMessage::default()
            });
        }
        Some(ResponseInput::Items(items)) => {
            let mut pending_reasoning: Option<String> = None;
            for item in items {
                let Some(obj) = item.as_object() else {
                    return Err("each entry in \"input\" array must be an object".into());
                };
                let kind = obj.get("type").and_then(Value::as_str);
                match kind {
                    Some("reasoning") => {
                        if let Some(r) = extract_reasoning_item_text(obj) {
                            match &mut pending_reasoning {
                                Some(prev) => {
                                    prev.push('\n');
                                    prev.push_str(&r);
                                }
                                None => pending_reasoning = Some(r),
                            }
                        }
                    }
                    Some("function_call") => {
                        let name = obj
                            .get("name")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .ok_or("function_call item requires a non-empty \"name\"")?
                            .to_string();
                        let call_id = obj
                            .get("call_id")
                            .or_else(|| obj.get("id"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4().simple()));
                        let arguments = match obj.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                            None => "{}".into(),
                        };
                        call_names.insert(call_id.clone(), name.clone());
                        if let Some(r) = pending_reasoning.take() {
                            if let Some(last) = out.last_mut().filter(|m| m.role == "assistant") {
                                if last.reasoning_content.is_none() {
                                    last.reasoning_content = Some(r);
                                }
                            } else {
                                out.push(ChatMessage {
                                    role: "assistant".into(),
                                    reasoning_content: Some(r),
                                    ..ChatMessage::default()
                                });
                            }
                        }
                        push_tool_call_to_assistant(&mut out, call_id, name, arguments);
                    }
                    Some("function_call_output") => {
                        pending_reasoning = None;
                        let call_id = obj
                            .get("call_id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .ok_or("function_call_output item requires \"call_id\"")?
                            .to_string();
                        let name = call_names.get(&call_id).cloned();
                        let output_text = extract_tool_output_text(obj.get("output"));
                        out.push(ChatMessage {
                            role: "tool".into(),
                            content: Some(MessageContent::Text(output_text)),
                            tool_call_id: Some(call_id),
                            name,
                            ..ChatMessage::default()
                        });
                    }
                    Some("item_reference") => {}
                    Some("message") | None => {
                        let role = obj
                            .get("role")
                            .and_then(Value::as_str)
                            .ok_or("message input item requires \"role\"")?;
                        let mapped_role = if role == "developer" { "system" } else { role };
                        let content = convert_message_content(obj.get("content"))?;
                        if mapped_role == "assistant"
                            && let Some(last) = out
                                .last_mut()
                                .filter(|m| m.role == "assistant" && m.content.is_none() && m.tool_calls.is_none())
                        {
                            last.content = content;
                            if let Some(r) = pending_reasoning.take() {
                                last.reasoning_content = Some(r);
                            }
                        } else {
                            let reasoning_content = if mapped_role == "assistant" {
                                pending_reasoning.take()
                            } else {
                                pending_reasoning = None;
                                None
                            };
                            out.push(ChatMessage {
                                role: mapped_role.to_string(),
                                content,
                                reasoning_content,
                                ..ChatMessage::default()
                            });
                        }
                    }
                    Some(other) => {
                        return Err(format!("unsupported input item type {other:?}"));
                    }
                }
            }
        }
    }

    let had_instructions = instructions.is_some_and(|s| !s.trim().is_empty());
    if had_instructions {
        out.insert(0, ChatMessage::system(instructions.unwrap_or_default()));
    }
    if out.is_empty() {
        return Err("input must not be empty".into());
    }
    Ok((out, had_instructions))
}

/// Apply `text.format` (`text` / `json_object` / `json_schema`) to prompt messages
/// without mutating stored conversation history.
pub(crate) fn apply_text_format(
    text_cfg: Option<&Value>,
    messages: &mut Vec<ChatMessage>,
) -> Result<(), String> {
    let Some(format) = text_cfg.and_then(|t| t.get("format")) else {
        return Ok(());
    };
    let Some(obj) = format.as_object() else {
        return Err("text.format must be an object".into());
    };
    let kind = obj.get("type").and_then(Value::as_str).unwrap_or("text");
    let directive = match kind {
        "text" => return Ok(()),
        "json_object" => "Respond with valid JSON only, with no markdown fences or surrounding commentary.".to_string(),
        "json_schema" => {
            let schema = obj
                .get("schema")
                .ok_or("text.format with type \"json_schema\" requires a \"schema\" object")?;
            let name = obj.get("name").and_then(Value::as_str).unwrap_or("response");
            format!(
                "Respond with valid JSON only (no markdown fences or commentary) matching JSON Schema \"{name}\":\n{}",
                serde_json::to_string(schema).unwrap_or_else(|_| schema.to_string())
            )
        }
        other => {
            return Err(format!(
                "unsupported text.format.type {other:?}; expected \"text\", \"json_object\", or \"json_schema\""
            ));
        }
    };
    if let Some(sys) = messages.iter_mut().find(|m| m.role == "system") {
        let cur = sys.content.as_ref().map(MessageContent::text).unwrap_or_default();
        let next = if cur.is_empty() {
            directive
        } else {
            format!("{cur}\n\n{directive}")
        };
        sys.content = Some(MessageContent::Text(next));
    } else {
        messages.insert(0, ChatMessage::system(&directive));
    }
    if let Some(last_user) = messages.iter_mut().rev().find(|m| m.role == "user") {
        last_user.response_format = Some(format.clone());
    }
    Ok(())
}

// ─── Response JSON & list builders ───────────────────────

fn calls_to_extracted(calls: Vec<Value>) -> Vec<ExtractedCall> {
    calls
        .into_iter()
        .map(|call| {
            let call_id = call
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4().simple()));
            let name = call
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let arguments = match call.get("function").and_then(|f| f.get("arguments")) {
                Some(Value::String(s)) => s.clone(),
                Some(v) => v.to_string(),
                None => "{}".into(),
            };
            ExtractedCall {
                item_id: format!("fc_{}", uuid::Uuid::new_v4().simple()),
                call_id,
                name,
                arguments,
            }
        })
        .collect()
}

fn extracted_to_chat_tool_calls(calls: &[ExtractedCall]) -> Option<Value> {
    if calls.is_empty() {
        return None;
    }
    Some(Value::Array(
        calls
            .iter()
            .map(|c| {
                json!({
                    "id": c.call_id,
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": c.arguments,
                    }
                })
            })
            .collect(),
    ))
}

fn build_output_items(
    plain: &str,
    calls: &[ExtractedCall],
    reasoning: Option<&str>,
) -> Vec<Value> {
    let mut output = Vec::new();
    if let Some(r) = reasoning.filter(|s| !s.is_empty()) {
        output.push(json!({
            "id": format!("rs_{}", uuid::Uuid::new_v4().simple()),
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": r}],
            "content": [{"type": "reasoning_text", "text": r}],
        }));
    }
    if !plain.is_empty() || calls.is_empty() {
        output.push(json!({
            "id": format!("msg_{}", uuid::Uuid::new_v4().simple()),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": plain,
                "annotations": [],
            }],
        }));
    }
    for call in calls {
        output.push(json!({
            "id": call.item_id,
            "type": "function_call",
            "status": "completed",
            "call_id": call.call_id,
            "name": call.name,
            "arguments": call.arguments,
        }));
    }
    output
}

#[allow(clippy::too_many_arguments)]
fn build_response_json(
    meta: &ResponseMeta,
    status: &str,
    completed_at: Option<u64>,
    output: Vec<Value>,
    usage: Option<(u32, u32, u32, u32)>,
    incomplete_reason: Option<&str>,
    error: Option<(&str, &str)>,
    timings: Option<&crate::streaming::Timings>,
    x_cortiq_route: Option<Value>,
) -> Value {
    let usage_json = match usage {
        Some((input_tokens, output_tokens, cached_tokens, reasoning_tokens)) => json!({
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "total_tokens": input_tokens + output_tokens,
        }),
        None => Value::Null,
    };
    let incomplete_details = incomplete_reason.map(|reason| json!({"reason": reason}));
    let error_json = error.map(|(code, message)| json!({"code": code, "message": message}));
    let mut obj = Map::new();
    obj.insert("id".into(), Value::String(meta.id.clone()));
    obj.insert("object".into(), Value::String("response".into()));
    obj.insert("created_at".into(), json!(meta.created_at));
    obj.insert("completed_at".into(), json!(completed_at));
    obj.insert("status".into(), Value::String(status.into()));
    obj.insert("error".into(), error_json.unwrap_or(Value::Null));
    obj.insert("incomplete_details".into(), incomplete_details.unwrap_or(Value::Null));
    obj.insert("instructions".into(), json!(meta.instructions));
    obj.insert("max_output_tokens".into(), json!(meta.max_output_tokens));
    obj.insert("model".into(), Value::String(meta.model.clone()));
    obj.insert("output".into(), Value::Array(output));
    obj.insert("parallel_tool_calls".into(), json!(meta.parallel_tool_calls));
    obj.insert("previous_response_id".into(), json!(meta.previous_response_id));
    if let Some(cid) = &meta.conversation_id {
        obj.insert("conversation".into(), json!({"id": cid}));
    }
    obj.insert("background".into(), json!(meta.background));
    obj.insert("reasoning".into(), meta.reasoning.clone());
    obj.insert("store".into(), json!(meta.store));
    obj.insert("temperature".into(), json!(meta.temperature));
    obj.insert("text".into(), meta.text.clone());
    obj.insert("tool_choice".into(), meta.tool_choice.clone());
    obj.insert("tools".into(), Value::Array(meta.tools.clone()));
    obj.insert("top_p".into(), json!(meta.top_p));
    obj.insert("truncation".into(), Value::String(meta.truncation.clone()));
    obj.insert("usage".into(), usage_json);
    obj.insert("user".into(), json!(meta.user));
    obj.insert("metadata".into(), meta.metadata.clone());
    if let Some(t) = timings {
        obj.insert("timings".into(), json!(t));
    }
    if let Some(r) = x_cortiq_route {
        obj.insert("x_cortiq_route".into(), r);
    }
    Value::Object(obj)
}

fn paginate_items(items: &[Value], q: &ListQuery) -> Value {
    let limit = q.limit.unwrap_or(20).clamp(1, 100);
    let desc = q.order.as_deref() != Some("asc");
    let ordered: Vec<Value> = if desc {
        items.iter().rev().cloned().collect()
    } else {
        items.to_vec()
    };
    let has_more = ordered.len() > limit;
    let data: Vec<Value> = ordered.into_iter().take(limit).collect();
    let first_id = data.first().and_then(|v| v.get("id").cloned()).unwrap_or(Value::Null);
    let last_id = data.last().and_then(|v| v.get("id").cloned()).unwrap_or(Value::Null);
    json!({
        "object": "list",
        "data": data,
        "first_id": first_id,
        "last_id": last_id,
        "has_more": has_more,
    })
}

// ─── SSE event stream ────────────────────────────────────

struct ResponseEvent {
    event_type: &'static str,
    data: Value,
}

struct ResponseSseStream {
    rx: mpsc::Receiver<ResponseEvent>,
    done: bool,
}

impl Stream for ResponseSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(ev)) => {
                let json = serde_json::to_string(&ev.data).unwrap_or_default();
                Poll::Ready(Some(Ok(Event::default().event(ev.event_type).data(json))))
            }
            Poll::Ready(None) => {
                self.done = true;
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

struct SseEmitter {
    tx: mpsc::Sender<ResponseEvent>,
    seq: u64,
    output_index: usize,
    reasoning_open: Option<(String, String)>,
    message_open: Option<(String, String)>,
    completed_items: Vec<Value>,
}

impl SseEmitter {
    fn new(tx: mpsc::Sender<ResponseEvent>) -> Self {
        Self {
            tx,
            seq: 0,
            output_index: 0,
            reasoning_open: None,
            message_open: None,
            completed_items: Vec::new(),
        }
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.seq;
        self.seq += 1;
        s
    }

    async fn emit(&mut self, event_type: &'static str, mut data: Value) -> bool {
        let seq = self.next_seq();
        if let Some(obj) = data.as_object_mut() {
            obj.insert("type".into(), Value::String(event_type.into()));
            obj.insert("sequence_number".into(), json!(seq));
        }
        self.tx.send(ResponseEvent { event_type, data }).await.is_ok()
    }

    async fn open_reasoning(&mut self) -> bool {
        if self.reasoning_open.is_some() {
            return true;
        }
        let item_id = format!("rs_{}", uuid::Uuid::new_v4().simple());
        let idx = self.output_index;
        let ok = self
            .emit(
                "response.output_item.added",
                json!({
                    "output_index": idx,
                    "item": {
                        "id": item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": [],
                        "content": [],
                    }
                }),
            )
            .await
            && self
                .emit(
                    "response.content_part.added",
                    json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "content_index": 0,
                        "part": {"type": "reasoning_text", "text": ""},
                    }),
                )
                .await;
        if ok {
            self.reasoning_open = Some((item_id, String::new()));
        }
        ok
    }

    async fn push_reasoning(&mut self, delta: &str) -> bool {
        if delta.is_empty() {
            return true;
        }
        if !self.open_reasoning().await {
            return false;
        }
        let idx = self.output_index;
        let item_id = {
            let (id, acc) = self.reasoning_open.as_mut().expect("opened");
            acc.push_str(delta);
            id.clone()
        };
        self.emit(
            "response.reasoning_text.delta",
            json!({
                "item_id": item_id,
                "output_index": idx,
                "content_index": 0,
                "delta": delta,
            }),
        )
        .await
    }

    async fn close_reasoning(&mut self) -> bool {
        let Some((item_id, text)) = self.reasoning_open.take() else {
            return true;
        };
        let idx = self.output_index;
        let done_item = json!({
            "id": item_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": text}],
            "content": [{"type": "reasoning_text", "text": text}],
        });
        let ok = self
            .emit(
                "response.reasoning_text.done",
                json!({
                    "item_id": item_id,
                    "output_index": idx,
                    "content_index": 0,
                    "text": text,
                }),
            )
            .await
            && self
                .emit(
                    "response.content_part.done",
                    json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "content_index": 0,
                        "part": {"type": "reasoning_text", "text": text},
                    }),
                )
                .await
            && self
                .emit(
                    "response.output_item.done",
                    json!({
                        "output_index": idx,
                        "item": done_item,
                    }),
                )
                .await;
        self.completed_items.push(done_item);
        self.output_index += 1;
        ok
    }

    async fn open_message(&mut self) -> bool {
        if !self.close_reasoning().await {
            return false;
        }
        if self.message_open.is_some() {
            return true;
        }
        let item_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
        let idx = self.output_index;
        let ok = self
            .emit(
                "response.output_item.added",
                json!({
                    "output_index": idx,
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    }
                }),
            )
            .await
            && self
                .emit(
                    "response.content_part.added",
                    json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    }),
                )
                .await;
        if ok {
            self.message_open = Some((item_id, String::new()));
        }
        ok
    }

    async fn push_text(&mut self, delta: &str) -> bool {
        if delta.is_empty() {
            return true;
        }
        if !self.open_message().await {
            return false;
        }
        let idx = self.output_index;
        let item_id = {
            let (id, acc) = self.message_open.as_mut().expect("opened");
            acc.push_str(delta);
            id.clone()
        };
        self.emit(
            "response.output_text.delta",
            json!({
                "item_id": item_id,
                "output_index": idx,
                "content_index": 0,
                "delta": delta,
            }),
        )
        .await
    }

    async fn close_message(&mut self) -> bool {
        let Some((item_id, text)) = self.message_open.take() else {
            return true;
        };
        let idx = self.output_index;
        let done_item = json!({
            "id": item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        });
        let ok = self
            .emit(
                "response.output_text.done",
                json!({
                    "item_id": item_id,
                    "output_index": idx,
                    "content_index": 0,
                    "text": text,
                }),
            )
            .await
            && self
                .emit(
                    "response.content_part.done",
                    json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": text, "annotations": []},
                    }),
                )
                .await
            && self
                .emit(
                    "response.output_item.done",
                    json!({
                        "output_index": idx,
                        "item": done_item,
                    }),
                )
                .await;
        self.completed_items.push(done_item);
        self.output_index += 1;
        ok
    }

    async fn emit_function_call(&mut self, call: &ExtractedCall) -> bool {
        if !self.close_reasoning().await || !self.close_message().await {
            return false;
        }
        let idx = self.output_index;
        let done_item = json!({
            "id": call.item_id,
            "type": "function_call",
            "status": "completed",
            "call_id": call.call_id,
            "name": call.name,
            "arguments": call.arguments,
        });
        let ok = self
            .emit(
                "response.output_item.added",
                json!({
                    "output_index": idx,
                    "item": {
                        "id": call.item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": call.call_id,
                        "name": call.name,
                        "arguments": "",
                    }
                }),
            )
            .await
            && self
                .emit(
                    "response.function_call_arguments.delta",
                    json!({
                        "item_id": call.item_id,
                        "output_index": idx,
                        "delta": call.arguments,
                    }),
                )
                .await
            && self
                .emit(
                    "response.function_call_arguments.done",
                    json!({
                        "item_id": call.item_id,
                        "output_index": idx,
                        "name": call.name,
                        "arguments": call.arguments,
                    }),
                )
                .await
            && self
                .emit(
                    "response.output_item.done",
                    json!({
                        "output_index": idx,
                        "item": done_item,
                    }),
                )
                .await;
        self.completed_items.push(done_item);
        self.output_index += 1;
        ok
    }
}

enum DeltaItem {
    Reasoning(String),
    Text(String),
}

// ─── Shared preparation & completion helpers ─────────────

fn clone_prep_for_final(prep: &PreparedChat) -> PreparedChat {
    PreparedChat {
        prompt_ids: prep.prompt_ids.clone(),
        vl_inputs: None,
        mimo_rows: None,
        sn_mrope: None,
        q4_media: None,
        nc_media: None,
        glm_media: None,
        max_tokens: prep.max_tokens,
        request_mask: None,
        sampler_config: prep.sampler_config.clone(),
        route_text: None,
        route_system: None,
        pre_decision: None,
        lookup_outcome: None,
        lookup_mode: prep.lookup_mode,
        minimax_m3: prep.minimax_m3,
        dsv41: prep.dsv41,
        dsv41_thinking: prep.dsv41_thinking,
        think_opened: prep.think_opened,
        think_prefilled: prep.think_prefilled,
        tools_owned: prep.tools_owned.clone(),
        tool_names: prep.tool_names.clone(),
        tools_active: prep.tools_active,
        thinking: prep.thinking,
        reasoning_inline: prep.reasoning_inline,
        task_used: prep.task_used.clone(),
    }
}

fn persist_completion(
    store: &ResponseStore,
    meta: &ResponseMeta,
    final_json: &Value,
    mut conv_messages: Vec<ChatMessage>,
    had_instructions: bool,
    new_input_items: Vec<Value>,
    out_items: &[Value],
    assistant_msg: ChatMessage,
) {
    conv_messages.push(assistant_msg);
    if meta.store {
        store.insert(
            meta.id.clone(),
            StoredResponse {
                response: final_json.clone(),
                messages: conv_messages.clone(),
                had_instructions,
                input_items: new_input_items.clone(),
                cancel: None,
            },
        );
    }
    if let Some(cid) = &meta.conversation_id {
        store.update_conversation(cid, |c| {
            c.messages = conv_messages;
            c.items.extend(new_input_items);
            c.items.extend(out_items.iter().cloned());
        });
    }
}

fn build_request_chat_and_meta(
    state: &Arc<AppState>,
    store: &ResponseStore,
    req: ResponsesRequest,
    resp_id: &str,
    created_at: u64,
) -> Result<(ChatCompletionsRequest, ResponseMeta, Vec<ChatMessage>, bool, Vec<Value>), Response> {
    let conversation_id = match extract_conversation_id(req.conversation.as_ref()) {
        Ok(v) => v,
        Err(e) => return Err(error_response(StatusCode::BAD_REQUEST, e)),
    };
    if conversation_id.is_some() && req.previous_response_id.is_some() {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "cannot specify both \"conversation\" and \"previous_response_id\"",
        ));
    }
    let background = req.background.unwrap_or(false);
    if background && req.stream {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "background responses do not support stream=true",
        ));
    }

    let (base_messages, had_prev_instructions) = match (
        req.previous_response_id.as_deref(),
        conversation_id.as_deref(),
    ) {
        (Some(prev_id), _) => {
            let Some(prev) = store.get(prev_id) else {
                return Err(error_response(
                    StatusCode::NOT_FOUND,
                    format!("Previous response {prev_id:?} not found"),
                ));
            };
            (prev.messages, prev.had_instructions)
        }
        (None, Some(cid)) => {
            let Some(conv) = store.get_conversation(cid) else {
                return Err(error_response(
                    StatusCode::NOT_FOUND,
                    format!("Conversation {cid:?} not found"),
                ));
            };
            (conv.messages, false)
        }
        (None, None) => (Vec::new(), false),
    };

    let new_input_items = match normalize_input_items(req.input.as_ref()) {
        Ok(items) => items,
        Err(e) => return Err(error_response(StatusCode::BAD_REQUEST, e)),
    };

    let (conv_base, had_instructions) = match translate_input_items(
        base_messages,
        had_prev_instructions,
        req.instructions.as_deref(),
        req.input.as_ref(),
    ) {
        Ok(v) => v,
        Err(e) => return Err(error_response(StatusCode::BAD_REQUEST, e)),
    };

    let mut prompt_messages = conv_base.clone();
    if let Err(e) = apply_text_format(req.text.as_ref(), &mut prompt_messages) {
        return Err(error_response(StatusCode::BAD_REQUEST, e));
    }

    let (norm_tools, norm_tool_choice) =
        match normalize_response_tools(req.tools.as_deref(), req.tool_choice.as_ref()) {
            Ok(v) => v,
            Err(e) => return Err(error_response(StatusCode::BAD_REQUEST, e)),
        };

    let model = if req.model.trim().is_empty() {
        state.model_id()
    } else {
        req.model.clone()
    };
    let max_output_tokens = effective_max_tokens(state, req.max_output_tokens);
    let store_enabled = if background { true } else { req.store.unwrap_or(true) };
    let reasoning_effort = req.reasoning.as_ref().and_then(|r| r.effort.clone());

    let meta = ResponseMeta {
        id: resp_id.to_string(),
        created_at,
        model: model.clone(),
        instructions: req.instructions.clone(),
        max_output_tokens,
        parallel_tool_calls: req.parallel_tool_calls.unwrap_or(true),
        previous_response_id: req.previous_response_id.clone(),
        conversation_id,
        background,
        reasoning: req
            .reasoning
            .as_ref()
            .and_then(|r| serde_json::to_value(r).ok())
            .unwrap_or_else(|| json!({"effort": null, "summary": null})),
        store: store_enabled,
        temperature: req.temperature,
        text: req
            .text
            .clone()
            .unwrap_or_else(|| json!({"format": {"type": "text"}})),
        tool_choice: req.tool_choice.clone().unwrap_or_else(|| json!("auto")),
        tools: req.tools.clone().unwrap_or_default(),
        top_p: req.top_p,
        truncation: req.truncation.clone().unwrap_or_else(|| "disabled".into()),
        user: req.user.clone(),
        metadata: req.metadata.clone().unwrap_or_else(|| json!({})),
    };

    let chat_req = ChatCompletionsRequest {
        model,
        messages: prompt_messages,
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        top_k: req.top_k,
        min_p: req.min_p,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        max_tokens: Some(max_output_tokens),
        max_completion_tokens: Some(max_output_tokens),
        stream: req.stream,
        enable_thinking: req.enable_thinking,
        reasoning_effort,
        chat_template_kwargs: req.chat_template_kwargs.clone(),
        reasoning_format: req.reasoning_format.clone(),
        cortiq: req.cortiq,
        tools: norm_tools,
        tool_choice: norm_tool_choice,
    };

    Ok((chat_req, meta, conv_base, had_instructions, new_input_items))
}

#[allow(clippy::too_many_arguments)]
async fn run_and_finalize_response(
    state: Arc<AppState>,
    store: Arc<ResponseStore>,
    prep: PreparedChat,
    meta: ResponseMeta,
    conv_base: Vec<ChatMessage>,
    had_instructions: bool,
    new_input_items: Vec<Value>,
    ticket: Option<Ticket>,
    cancel_flag: Option<Arc<AtomicBool>>,
) -> Result<Value, Response> {
    let called = ticket.clone();
    let prep_for_final = clone_prep_for_final(&prep);
    let callback: Option<cortiq_engine::TokenCallback> = cancel_flag.clone().map(|flag| {
        let cb: cortiq_engine::TokenCallback = Box::new(move |_t: &str| !flag.load(Ordering::Acquire));
        cb
    });
    let (result, elapsed_ms, decision, timings) = run_generation(
        state.clone(),
        prep.prompt_ids,
        prep.vl_inputs,
        prep.mimo_rows,
        prep.sn_mrope,
        prep.q4_media,
        prep.nc_media,
        prep.glm_media,
        prep.max_tokens,
        prep.request_mask,
        prep.sampler_config,
        prep.tools_owned.clone(),
        callback,
        prep.route_text,
        prep.route_system,
        prep.pre_decision,
        ticket,
    )
    .await?;

    state
        .runtime
        .record_generation(result.tokens_generated, elapsed_ms, elapsed_ms)
        .await;

    let was_cancelled = cancel_flag
        .as_ref()
        .is_some_and(|f| f.load(Ordering::Acquire));

    let (plain, raw_calls, reasoning_content) =
        finalize_nonstream_output(&state, &prep_for_final, &result);
    let calls = if was_cancelled {
        Vec::new()
    } else {
        calls_to_extracted(raw_calls)
    };
    if !calls.is_empty()
        && let Some(t) = &called
    {
        t.finish("tool_calls");
    }

    let status_str = if was_cancelled {
        "cancelled"
    } else if calls.is_empty() && result.finish_reason == "length" {
        "incomplete"
    } else {
        "completed"
    };
    let incomplete_reason = (status_str == "incomplete").then_some("max_output_tokens");
    let completed_at = (status_str == "completed" || status_str == "incomplete")
        .then(|| chrono::Utc::now().timestamp() as u64);
    let reasoning_tokens = reasoning_content
        .as_deref()
        .map(|r| state.tokenizer.encode(r).len() as u32)
        .unwrap_or(0);
    let out_items = build_output_items(&plain, &calls, reasoning_content.as_deref());
    let route = route_json(decision.as_ref(), prep.lookup_outcome.as_ref(), prep.lookup_mode);
    let final_json = build_response_json(
        &meta,
        status_str,
        completed_at,
        out_items.clone(),
        Some((
            result.prompt_tokens as u32,
            result.tokens_generated as u32,
            timings.cache_n as u32,
            reasoning_tokens,
        )),
        incomplete_reason,
        None,
        Some(&timings),
        route,
    );

    if was_cancelled {
        store.update(&meta.id, |entry| {
            entry.response = final_json.clone();
            entry.cancel = None;
        });
        return Ok(final_json);
    }

    let assistant_msg = ChatMessage {
        role: "assistant".into(),
        content: if !calls.is_empty() && plain.is_empty() {
            None
        } else {
            Some(MessageContent::Text(plain))
        },
        tool_calls: extracted_to_chat_tool_calls(&calls),
        reasoning_content,
        ..ChatMessage::default()
    };
    persist_completion(
        &store,
        &meta,
        &final_json,
        conv_base,
        had_instructions,
        new_input_items,
        &out_items,
        assistant_msg,
    );
    Ok(final_json)
}

// ─── HTTP Handlers ───────────────────────────────────────

async fn get_response(
    Extension(store): Extension<Arc<ResponseStore>>,
    Path(id): Path<String>,
) -> Response {
    match store.get(&id) {
        Some(stored) => Json(stored.response).into_response(),
        None => error_response(StatusCode::NOT_FOUND, format!("Response {id:?} not found")),
    }
}

async fn delete_response(
    Extension(store): Extension<Arc<ResponseStore>>,
    Path(id): Path<String>,
) -> Response {
    if store.delete(&id) {
        Json(json!({
            "id": id,
            "object": "response",
            "deleted": true,
        }))
        .into_response()
    } else {
        error_response(StatusCode::NOT_FOUND, format!("Response {id:?} not found"))
    }
}

async fn list_input_items(
    Extension(store): Extension<Arc<ResponseStore>>,
    Path(id): Path<String>,
    Query(q): Query<ListQuery>,
) -> Response {
    let Some(stored) = store.get(&id) else {
        return error_response(StatusCode::NOT_FOUND, format!("Response {id:?} not found"));
    };
    Json(paginate_items(&stored.input_items, &q)).into_response()
}

async fn cancel_response(
    Extension(store): Extension<Arc<ResponseStore>>,
    Path(id): Path<String>,
) -> Response {
    let mut updated_json: Option<Value> = None;
    let mut not_in_progress: Option<String> = None;
    let found = store.update(&id, |entry| {
        let status = entry
            .response
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("completed");
        if status != "in_progress" && status != "queued" {
            not_in_progress = Some(status.to_string());
            return;
        }
        if let Some(flag) = &entry.cancel {
            flag.store(true, Ordering::Release);
        }
        if let Some(obj) = entry.response.as_object_mut() {
            obj.insert("status".into(), Value::String("cancelled".into()));
        }
        updated_json = Some(entry.response.clone());
    });
    if !found {
        return error_response(StatusCode::NOT_FOUND, format!("Response {id:?} not found"));
    }
    if let Some(st) = not_in_progress {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!("cannot cancel response {id:?} in terminal status {st:?}"),
        );
    }
    Json(updated_json.unwrap_or(Value::Null)).into_response()
}

async fn create_conversation(
    Extension(store): Extension<Arc<ResponseStore>>,
    Json(req): Json<CreateConversationRequest>,
) -> Response {
    let items = req.items.unwrap_or_default();
    let (messages, norm_items) = if items.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let input = ResponseInput::Items(items);
        let norm = match normalize_input_items(Some(&input)) {
            Ok(v) => v,
            Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
        };
        let (msgs, _) = match translate_input_items(Vec::new(), false, None, Some(&input)) {
            Ok(v) => v,
            Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
        };
        (msgs, norm)
    };
    let conv = StoredConversation {
        id: format!("conv_{}", uuid::Uuid::new_v4().simple()),
        created_at: chrono::Utc::now().timestamp() as u64,
        metadata: req.metadata.unwrap_or_else(|| json!({})),
        messages,
        items: norm_items,
    };
    let out = conv.to_json();
    store.insert_conversation(conv);
    Json(out).into_response()
}

async fn get_conversation(
    Extension(store): Extension<Arc<ResponseStore>>,
    Path(id): Path<String>,
) -> Response {
    match store.get_conversation(&id) {
        Some(c) => Json(c.to_json()).into_response(),
        None => error_response(StatusCode::NOT_FOUND, format!("Conversation {id:?} not found")),
    }
}

async fn delete_conversation(
    Extension(store): Extension<Arc<ResponseStore>>,
    Path(id): Path<String>,
) -> Response {
    if store.delete_conversation(&id) {
        Json(json!({
            "id": id,
            "object": "conversation.deleted",
            "deleted": true,
        }))
        .into_response()
    } else {
        error_response(StatusCode::NOT_FOUND, format!("Conversation {id:?} not found"))
    }
}

async fn list_conversation_items(
    Extension(store): Extension<Arc<ResponseStore>>,
    Path(id): Path<String>,
    Query(q): Query<ListQuery>,
) -> Response {
    let Some(c) = store.get_conversation(&id) else {
        return error_response(StatusCode::NOT_FOUND, format!("Conversation {id:?} not found"));
    };
    Json(paginate_items(&c.items, &q)).into_response()
}

async fn count_input_tokens(
    State(state): State<Arc<AppState>>,
    Extension(store): Extension<Arc<ResponseStore>>,
    Json(req): Json<ResponsesRequest>,
) -> Response {
    let created_at = chrono::Utc::now().timestamp() as u64;
    let resp_id = format!("resp_cnt_{}", uuid::Uuid::new_v4().simple());
    let (mut chat_req, _, _, _, _) =
        match build_request_chat_and_meta(&state, &store, req, &resp_id, created_at) {
            Ok(v) => v,
            Err(resp) => return resp,
        };
    match prepare_chat(&state, &mut chat_req, None).await {
        ChatPrepOutcome::Ready(prep) => Json(json!({
            "object": "response.input_tokens",
            "input_tokens": prep.prompt_ids.len(),
        }))
        .into_response(),
        ChatPrepOutcome::LookupAnswer { prompt_tokens, .. } => Json(json!({
            "object": "response.input_tokens",
            "input_tokens": prompt_tokens,
        }))
        .into_response(),
        ChatPrepOutcome::Error(resp) => resp,
    }
}

async fn create_response(
    State(state): State<Arc<AppState>>,
    Extension(store): Extension<Arc<ResponseStore>>,
    ticket: Option<axum::Extension<Ticket>>,
    Json(req): Json<ResponsesRequest>,
) -> Response {
    let ticket = ticket.map(|t| t.0);
    let called = ticket.clone();
    let created_at = chrono::Utc::now().timestamp() as u64;
    let resp_id = format!("resp_{}", uuid::Uuid::new_v4().simple());

    let (mut chat_req, meta, conv_base, had_instructions, new_input_items) =
        match build_request_chat_and_meta(&state, &store, req, &resp_id, created_at) {
            Ok(v) => v,
            Err(resp) => return resp,
        };

    let prep = match prepare_chat(&state, &mut chat_req, ticket.as_ref()).await {
        ChatPrepOutcome::Ready(prep) => prep,
        ChatPrepOutcome::LookupAnswer {
            answer,
            decision,
            outcome,
            lookup_mode,
            prompt_tokens,
        } => {
            let route = route_json(Some(&decision), Some(&outcome), lookup_mode);
            let completed_at = chrono::Utc::now().timestamp() as u64;
            let out_items = build_output_items(&answer.text, &[], None);
            let final_json = build_response_json(
                &meta,
                "completed",
                Some(completed_at),
                out_items.clone(),
                Some((prompt_tokens, 0, 0, 0)),
                None,
                None,
                None,
                route,
            );
            let assistant_msg = ChatMessage {
                role: "assistant".into(),
                content: Some(MessageContent::Text(answer.text.clone())),
                ..ChatMessage::default()
            };
            persist_completion(
                &store,
                &meta,
                &final_json,
                conv_base,
                had_instructions,
                new_input_items,
                &out_items,
                assistant_msg,
            );
            if chat_req.stream {
                let (tx, rx) = mpsc::channel::<ResponseEvent>(32);
                tokio::spawn(async move {
                    let mut emitter = SseEmitter::new(tx);
                    let in_prog = build_response_json(&meta, "in_progress", None, vec![], None, None, None, None, None);
                    let _ = emitter.emit("response.created", json!({"response": in_prog})).await;
                    let _ = emitter.emit("response.in_progress", json!({"response": in_prog})).await;
                    let _ = emitter.push_text(&answer.text).await;
                    let _ = emitter.close_message().await;
                    let _ = emitter.emit("response.completed", json!({"response": final_json})).await;
                });
                return Sse::new(ResponseSseStream { rx, done: false }).keep_alive(crate::streaming::alive()).into_response();
            }
            return Json(final_json).into_response();
        }
        ChatPrepOutcome::Error(resp) => return resp,
    };

    if meta.background {
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let in_prog = build_response_json(&meta, "in_progress", None, vec![], None, None, None, None, None);
        store.insert(
            meta.id.clone(),
            StoredResponse {
                response: in_prog.clone(),
                messages: conv_base.clone(),
                had_instructions,
                input_items: new_input_items.clone(),
                cancel: Some(cancel_flag.clone()),
            },
        );
        let state_bg = state.clone();
        let store_bg = store.clone();
        let meta_bg = meta.clone();
        tokio::spawn(async move {
            let outcome = run_and_finalize_response(
                state_bg,
                store_bg.clone(),
                prep,
                meta_bg.clone(),
                conv_base,
                had_instructions,
                new_input_items,
                ticket,
                Some(cancel_flag),
            )
            .await;
            if outcome.is_err() {
                let fail_json = build_response_json(
                    &meta_bg,
                    "failed",
                    None,
                    Vec::new(),
                    None,
                    None,
                    Some(("server_error", "generation failed")),
                    None,
                    None,
                );
                store_bg.update(&meta_bg.id, |e| {
                    e.response = fail_json;
                    e.cancel = None;
                });
            }
        });
        return Json(in_prog).into_response();
    }

    if chat_req.stream {
        let (tx_ev, rx_ev) = mpsc::channel::<ResponseEvent>(64);
        let state2 = state.clone();
        let store2 = store.clone();

        tokio::spawn(async move {
            let mut emitter = SseEmitter::new(tx_ev);
            let in_prog = build_response_json(&meta, "in_progress", None, vec![], None, None, None, None, None);
            if !emitter.emit("response.created", json!({"response": in_prog})).await {
                return;
            }
            if !emitter.emit("response.in_progress", json!({"response": in_prog})).await {
                return;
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
                thinking,
                reasoning_inline,
                ..
            } = prep;

            let (tx_tok, mut rx_tok) = mpsc::channel::<DeltaItem>(128);
            let minimax_m3_stream = minimax_m3.then(|| {
                let parser = if tools_owned.as_ref().is_some_and(|t| !t.is_empty()) {
                    MiniMaxM3Stream::with_declared_tools()
                } else {
                    MiniMaxM3Stream::new()
                };
                Arc::new(Mutex::new(parser))
            });
            let minimax_m3_stream_cb = minimax_m3_stream.clone();
            let think_stream = if thinking != Some(false) && reasoning_inline {
                ThinkStream::inline(think_opened)
            } else {
                ThinkStream::new(thinking != Some(false), think_prefilled)
            };
            let think = Arc::new(Mutex::new(think_stream));
            let holdback = Arc::new(Mutex::new(ToolHoldback::new()));

            let tx_cb = tx_tok.clone();
            let think_cb = think.clone();
            let holdback_cb = holdback.clone();
            let callback: cortiq_engine::TokenCallback = Box::new(move |token: &str| {
                if let Some(stream) = &minimax_m3_stream_cb {
                    let out = stream.lock().expect("MiniMax M3 stream").push(token);
                    if out.is_empty() {
                        return !tx_cb.is_closed();
                    }
                    return tx_cb.blocking_send(DeltaItem::Text(out)).is_ok();
                }
                let release = think_cb.lock().expect("think router").push(token);
                if let Some(r) = release.reasoning
                    && tx_cb.blocking_send(DeltaItem::Reasoning(r)).is_err()
                {
                    return false;
                }
                let Some(content) = release.content else {
                    return !tx_cb.is_closed();
                };
                let out = if tools_active {
                    holdback_cb.lock().expect("tool holdback").push(&content)
                } else {
                    content
                };
                if out.is_empty() {
                    return !tx_cb.is_closed();
                }
                tx_cb.blocking_send(DeltaItem::Text(out)).is_ok()
            });
            drop(tx_tok);

            let mut gen_fut = Box::pin(run_generation(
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
            ));

            let outcome = loop {
                tokio::select! {
                    maybe = rx_tok.recv() => {
                        match maybe {
                            Some(DeltaItem::Reasoning(r)) => {
                                if !emitter.push_reasoning(&r).await {
                                    drop(rx_tok);
                                    return;
                                }
                            }
                            Some(DeltaItem::Text(t)) => {
                                if !emitter.push_text(&t).await {
                                    drop(rx_tok);
                                    return;
                                }
                            }
                            None => break gen_fut.await,
                        }
                    }
                    // the client has left while its request waited or was read
                    _ = emitter.tx.closed() => return,
                    res = &mut gen_fut => {
                        while let Ok(item) = rx_tok.try_recv() {
                            match item {
                                DeltaItem::Reasoning(r) => { let _ = emitter.push_reasoning(&r).await; }
                                DeltaItem::Text(t) => { let _ = emitter.push_text(&t).await; }
                            }
                        }
                        break res;
                    }
                }
            };

            match outcome {
                Ok((result, elapsed_ms, decision, timings)) => {
                    state2
                        .runtime
                        .record_generation(result.tokens_generated, elapsed_ms, elapsed_ms)
                        .await;
                    let (final_plain, raw_calls, final_reasoning) = if minimax_m3 {
                        let (plain, calls, reasoning) =
                            extract_minimax_m3_response(&result.text, tools_owned.as_deref());
                        let tail = minimax_m3_stream
                            .as_ref()
                            .expect("MiniMax M3 parser")
                            .lock()
                            .expect("MiniMax M3 stream")
                            .finish(&plain);
                        if !tail.is_empty() {
                            let _ = emitter.push_text(&tail).await;
                        }
                        (plain, calls, reasoning)
                    } else {
                        let leftover = think.lock().expect("think router").finish();
                        if let Some(r) = leftover.reasoning {
                            let _ = emitter.push_reasoning(&r).await;
                        }
                        if let Some(c) = leftover.content {
                            let out = if tools_active {
                                holdback.lock().expect("tool holdback").push(&c)
                            } else {
                                c
                            };
                            if !out.is_empty() {
                                let _ = emitter.push_text(&out).await;
                            }
                        }
                        let (held_text, held_calls) =
                            std::mem::take(&mut *holdback.lock().expect("tool holdback"))
                                .finish(tools_owned.as_deref());
                        if !held_text.is_empty() {
                            let _ = emitter.push_text(&held_text).await;
                        }
                        if dsv41 {
                            extract_dsv41_result(&result, dsv41_thinking, &state2.tokenizer)
                        } else {
                            let (plain, _) = extract_tool_calls(&result.text, tools_owned.as_deref());
                            let mut calls = held_calls;
                            let mut plain2 = plain;
                            if calls.is_empty()
                                && let Some(c) = bare_call_fallback(&plain2, &tool_names)
                            {
                                calls = vec![c];
                                plain2 = String::new();
                            }
                            (plain2, calls, None)
                        }
                    };

                    let _ = emitter.close_reasoning().await;
                    let calls = calls_to_extracted(raw_calls);

                    if calls.is_empty() && emitter.message_open.is_none() {
                        let _ = emitter.open_message().await;
                    }
                    let _ = emitter.close_message().await;
                    for call in &calls {
                        let _ = emitter.emit_function_call(call).await;
                    }
                    if !calls.is_empty()
                        && let Some(t) = &called
                    {
                        t.finish("tool_calls");
                    }

                    let status_str = if calls.is_empty() && result.finish_reason == "length" {
                        "incomplete"
                    } else {
                        "completed"
                    };
                    let incomplete_reason = (status_str == "incomplete").then_some("max_output_tokens");
                    let completed_at = chrono::Utc::now().timestamp() as u64;
                    let reasoning_tokens = final_reasoning
                        .as_deref()
                        .or_else(|| {
                            emitter
                                .completed_items
                                .iter()
                                .find(|v| v["type"] == "reasoning")
                                .and_then(|v| v["content"][0]["text"].as_str())
                        })
                        .map(|r| state2.tokenizer.encode(r).len() as u32)
                        .unwrap_or(0);
                    let route = route_json(decision.as_ref(), lookup_outcome.as_ref(), lookup_mode);
                    let output_items = emitter.completed_items.clone();
                    let final_json = build_response_json(
                        &meta,
                        status_str,
                        Some(completed_at),
                        output_items.clone(),
                        Some((
                            result.prompt_tokens as u32,
                            result.tokens_generated as u32,
                            timings.cache_n as u32,
                            reasoning_tokens,
                        )),
                        incomplete_reason,
                        None,
                        Some(&timings),
                        route,
                    );
                    let assistant_text = emitter
                        .completed_items
                        .iter()
                        .find(|v| v["type"] == "message")
                        .and_then(|v| v["content"][0]["text"].as_str())
                        .unwrap_or(&final_plain)
                        .to_string();
                    let assistant_msg = ChatMessage {
                        role: "assistant".into(),
                        content: if !calls.is_empty() && assistant_text.is_empty() {
                            None
                        } else {
                            Some(MessageContent::Text(assistant_text))
                        },
                        tool_calls: extracted_to_chat_tool_calls(&calls),
                        reasoning_content: final_reasoning,
                        ..ChatMessage::default()
                    };
                    persist_completion(
                        &store2,
                        &meta,
                        &final_json,
                        conv_base,
                        had_instructions,
                        new_input_items,
                        &output_items,
                        assistant_msg,
                    );
                    let ev_name = if status_str == "incomplete" {
                        "response.incomplete"
                    } else {
                        "response.completed"
                    };
                    let _ = emitter.emit(ev_name, json!({"response": final_json})).await;
                }
                Err(_) => {
                    let _ = emitter.close_reasoning().await;
                    let _ = emitter.close_message().await;
                    let fail_json = build_response_json(
                        &meta,
                        "failed",
                        None,
                        emitter.completed_items.clone(),
                        None,
                        None,
                        Some(("server_error", "generation failed")),
                        None,
                        None,
                    );
                    let _ = emitter
                        .emit("response.failed", json!({"response": fail_json}))
                        .await;
                }
            }
        });

        Sse::new(ResponseSseStream { rx: rx_ev, done: false }).keep_alive(crate::streaming::alive()).into_response()
    } else {
        match run_and_finalize_response(
            state,
            store,
            prep,
            meta,
            conv_base,
            had_instructions,
            new_input_items,
            ticket,
            None,
        )
        .await
        {
            Ok(final_json) => Json(final_json).into_response(),
            Err(resp) => resp,
        }
    }
}

// ─── Unit tests ──────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_flat_and_nested_function_tools_and_rejects_builtins() {
        let tools = vec![
            json!({
                "type": "function",
                "name": "get_weather",
                "description": "City weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                "strict": true
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "list_files",
                    "parameters": {"type": "object", "properties": {}}
                }
            }),
        ];
        let (norm, choice) = normalize_response_tools(Some(&tools), Some(&json!("auto"))).unwrap();
        let norm = norm.unwrap();
        assert_eq!(norm.len(), 2);
        assert_eq!(norm[0]["function"]["name"], "get_weather");
        assert_eq!(norm[0]["function"]["strict"], true);
        assert_eq!(norm[1]["function"]["name"], "list_files");
        assert_eq!(choice, Some(json!("auto")));

        let (filtered, mode) = normalize_response_tools(
            Some(&tools),
            Some(&json!({"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "list_files"}]})),
        )
        .unwrap();
        let filtered = filtered.unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0]["function"]["name"], "list_files");
        assert_eq!(mode, Some(json!("required")));

        let (none_tools, none_mode) =
            normalize_response_tools(Some(&tools), Some(&json!("none"))).unwrap();
        assert!(none_tools.is_none());
        assert_eq!(none_mode, Some(json!("none")));

        let err = normalize_response_tools(Some(&[json!({"type": "web_search_preview"})]), None)
            .unwrap_err();
        assert!(err.contains("web_search_preview"), "{err}");
    }

    #[test]
    fn translates_input_items_coalesces_tool_calls_and_replaces_instructions() {
        let input = ResponseInput::Items(vec![
            json!({"type": "message", "role": "developer", "content": "Follow JSON."}),
            json!({"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Inspect"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAA="}
            ]}),
            json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": "Need two tools"}]}),
            json!({"type": "function_call", "call_id": "call_1", "name": "read", "arguments": "{\"path\":\"a\"}"}),
            json!({"type": "function_call", "call_id": "call_2", "name": "stat", "arguments": {"path": "b"}}),
            json!({"type": "function_call_output", "call_id": "call_1", "output": "ok"}),
            json!({"type": "function_call_output", "call_id": "call_2", "output": [{"type": "output_text", "text": "size=4"}]}),
        ]);
        let (msgs, had_inst) =
            translate_input_items(Vec::new(), false, Some("Sys 1"), Some(&input)).unwrap();
        assert!(had_inst);
        assert_eq!(msgs.len(), 6);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content.as_ref().unwrap().text(), "Sys 1");
        assert_eq!(msgs[1].role, "system");
        assert_eq!(msgs[1].content.as_ref().unwrap().text(), "Follow JSON.");
        assert_eq!(msgs[2].role, "user");
        let user_json = serde_json::to_value(msgs[2].content.as_ref().unwrap()).unwrap();
        assert_eq!(user_json[0]["type"], "text");
        assert_eq!(user_json[1]["type"], "image_url");
        assert_eq!(user_json[1]["image_url"]["url"], "data:image/png;base64,AAA=");
        assert_eq!(msgs[3].role, "assistant");
        assert_eq!(msgs[3].reasoning_content.as_deref(), Some("Need two tools"));
        assert_eq!(msgs[3].tool_calls.as_ref().unwrap().as_array().unwrap().len(), 2);
        assert_eq!(msgs[4].role, "tool");
        assert_eq!(msgs[4].name.as_deref(), Some("read"));
        assert_eq!(msgs[4].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(msgs[5].role, "tool");
        assert_eq!(msgs[5].name.as_deref(), Some("stat"));
        assert_eq!(msgs[5].content.as_ref().unwrap().text(), "size=4");

        let (msgs2, had_inst2) = translate_input_items(
            msgs,
            had_inst,
            Some("Sys 2"),
            Some(&ResponseInput::Text("Done?".into())),
        )
        .unwrap();
        assert!(had_inst2);
        assert_eq!(msgs2[0].role, "system");
        assert_eq!(msgs2[0].content.as_ref().unwrap().text(), "Sys 2");
        assert!(!msgs2.iter().any(|m| m.content.as_ref().is_some_and(|c| c.text() == "Sys 1")));
    }

    #[test]
    fn applies_text_format_json_object_and_json_schema() {
        let mut msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Text("Answer".into())),
            ..ChatMessage::default()
        }];
        apply_text_format(
            Some(&json!({"format": {"type": "json_schema", "name": "city_info", "schema": {"type": "object", "properties": {"city": {"type": "string"}}}}})),
            &mut msgs,
        )
        .unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "system");
        let sys = msgs[0].content.as_ref().unwrap().text();
        assert!(sys.contains("city_info"), "{sys}");
        assert!(msgs[1].response_format.is_some());

        let mut msgs_obj = vec![
            ChatMessage::system("Existing."),
            ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text("Go".into())),
                ..ChatMessage::default()
            },
        ];
        apply_text_format(Some(&json!({"format": {"type": "json_object"}})), &mut msgs_obj).unwrap();
        assert!(msgs_obj[0].content.as_ref().unwrap().text().contains("Existing."));
        assert!(msgs_obj[0].content.as_ref().unwrap().text().contains("valid JSON"));
    }

    #[test]
    fn normalizes_input_items_with_ids_and_manages_conversations_store() {
        let norm = normalize_input_items(Some(&ResponseInput::Text("Hello".into()))).unwrap();
        assert_eq!(norm.len(), 1);
        assert!(norm[0]["id"].as_str().unwrap().starts_with("msg_"));

        let store = ResponseStore::default();
        for i in 0..(STORE_CAPACITY + 5) {
            store.insert(
                format!("resp_{i}"),
                StoredResponse {
                    response: json!({"id": format!("resp_{i}")}),
                    messages: Vec::new(),
                    had_instructions: false,
                    input_items: Vec::new(),
                    cancel: None,
                },
            );
        }
        assert!(store.get("resp_0").is_none());
        assert!(store.get(&format!("resp_{STORE_CAPACITY}")).is_some());
        assert!(store.delete(&format!("resp_{STORE_CAPACITY}")));

        for i in 0..(CONV_CAPACITY + 3) {
            store.insert_conversation(StoredConversation {
                id: format!("conv_{i}"),
                created_at: 100,
                metadata: json!({}),
                messages: Vec::new(),
                items: Vec::new(),
            });
        }
        assert!(store.get_conversation("conv_0").is_none());
        assert!(store.get_conversation(&format!("conv_{CONV_CAPACITY}")).is_some());
        assert!(store.delete_conversation(&format!("conv_{CONV_CAPACITY}")));
    }

    fn sized_response(id: &str, payload: usize) -> StoredResponse {
        StoredResponse {
            response: json!({"id": id}),
            messages: Vec::new(),
            had_instructions: false,
            input_items: vec![json!({"type": "input_image", "image_url": "x".repeat(payload)})],
            cancel: None,
        }
    }

    #[test]
    fn stores_evict_the_oldest_by_memory_and_keep_the_newest() {
        let one = sized_response("r", 10_000).bytes();
        // Room for three such entries, not four.
        let store = ResponseStore::with_budget(one * 3 + one / 2);
        for i in 0..4 {
            store.insert(format!("resp_{i}"), sized_response(&format!("resp_{i}"), 10_000));
        }
        assert!(store.get("resp_0").is_none(), "the oldest leaves when the fourth does not fit");
        for i in 1..4 {
            assert!(store.get(&format!("resp_{i}")).is_some());
        }

        // An update that grows an entry is measured again: the older ones make room for it.
        assert!(store.update("resp_3", |e| e.input_items.push(json!("y".repeat(20_000)))));
        assert!(store.get("resp_1").is_none() && store.get("resp_2").is_none());
        assert!(store.get("resp_3").is_some());

        // One entry larger than the whole budget stays alone (it is the one just written).
        store.insert("big".into(), sized_response("big", one * 4));
        assert!(store.get("big").is_some());
        assert!(store.get("resp_3").is_none());
        let g = store.inner.lock().unwrap();
        assert_eq!(g.responses.items.len(), 1);
        assert_eq!(g.responses.bytes, g.responses.items["big"].1);
        drop(g);

        // Deleting returns its bytes; a rewrite of the same id is not counted twice.
        assert!(store.delete("big"));
        store.insert("a".into(), sized_response("a", 100));
        store.insert("a".into(), sized_response("a", 100));
        let g = store.inner.lock().unwrap();
        assert_eq!(g.responses.order.len(), 1);
        assert_eq!(g.responses.bytes, g.responses.items["a"].1);
    }

    #[test]
    fn conversations_keep_within_their_budget() {
        let conv = |i: usize, n: usize| StoredConversation {
            id: format!("conv_{i}"),
            created_at: 1,
            metadata: json!({}),
            messages: Vec::new(),
            items: vec![json!("z".repeat(n))],
        };
        let one = conv(0, 5_000).bytes();
        let store = ResponseStore::with_budget(one * 2 + 10);
        for i in 0..3 {
            store.insert_conversation(conv(i, 5_000));
        }
        assert!(store.get_conversation("conv_0").is_none());
        assert!(store.get_conversation("conv_2").is_some());
        assert!(store.update_conversation("conv_2", |c| c.items.push(json!("w".repeat(5_000)))));
        assert!(store.get_conversation("conv_1").is_none());
    }

    #[test]
    fn response_json_omits_wire_output_text_and_formats_output_items() {
        let meta = ResponseMeta {
            id: "resp_123".into(),
            created_at: 100,
            model: "qwen4".into(),
            instructions: None,
            max_output_tokens: 256,
            parallel_tool_calls: true,
            previous_response_id: None,
            conversation_id: Some("conv_1".into()),
            background: false,
            reasoning: json!({"effort": null, "summary": null}),
            store: true,
            temperature: Some(0.0),
            text: json!({"format": {"type": "text"}}),
            tool_choice: json!("auto"),
            tools: Vec::new(),
            top_p: None,
            truncation: "disabled".into(),
            user: None,
            metadata: json!({}),
        };
        let calls = vec![ExtractedCall {
            item_id: "fc_1".into(),
            call_id: "call_1".into(),
            name: "ping".into(),
            arguments: "{}".into(),
        }];
        let out = build_output_items("hi", &calls, Some("thought"));
        let v = build_response_json(&meta, "completed", Some(101), out, Some((10, 5, 2, 1)), None, None, None, None);
        assert!(v.get("output_text").is_none());
        assert_eq!(v["object"], "response");
        assert_eq!(v["conversation"]["id"], "conv_1");
        assert_eq!(v["output"][0]["type"], "reasoning");
        assert_eq!(v["output"][1]["type"], "message");
        assert_eq!(v["output"][2]["type"], "function_call");
        assert_eq!(v["usage"]["input_tokens"], 10);
        assert_eq!(v["usage"]["output_tokens"], 5);
        assert_eq!(v["usage"]["input_tokens_details"]["cached_tokens"], 2);
        assert_eq!(v["usage"]["output_tokens_details"]["reasoning_tokens"], 1);
    }
}
