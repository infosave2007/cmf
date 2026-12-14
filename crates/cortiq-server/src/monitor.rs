//! The API request monitor: the last requests of this server, for the web
//! page at `/api-monitor` (data: `GET /v1/cortiq/requests`).
//!
//! What is kept is how a request went, never what it said: no prompt, no
//! answer, no key. The server listens on every interface by default and
//! answers any origin, so a page that repeated the texts would hand one
//! client's conversation to the next one.
//!
//! A client that uses a wrong address shows up here too: every request that
//! is not a page of this server is listed, unknown paths included.

use crate::AppState;
use crate::streaming::Timings;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{Method, Response, header};
use axum::middleware::Next;
use futures::stream::Stream;
use serde::Serialize;
use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Requests kept.
pub const KEPT: usize = 200;
/// The largest error body read for its message.
const ERROR_BODY: usize = 64 << 10;
/// Characters kept of an error message and of the client's name.
const ERROR_CHARS: usize = 400;
const CLIENT_CHARS: usize = 80;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Accepted; no token of the answer yet (queued, or reading the prompt).
    Waiting,
    /// The answer is being written.
    Writing,
    Done,
    /// The server refused it, or the generation failed.
    Failed,
    /// The client hung up before the answer ended.
    Cancelled,
}

impl Phase {
    fn open(self) -> bool {
        matches!(self, Self::Waiting | Self::Writing)
    }
}

/// One request.
#[derive(Debug, Clone, Serialize)]
pub struct Entry {
    pub id: u64,
    /// Unix time, milliseconds.
    pub started_ms: u64,
    pub method: String,
    pub path: String,
    /// The client's `User-Agent` (the page's own chat names itself in
    /// `x-cortiq-client`).
    pub client: String,
    pub phase: Phase,
    /// HTTP status; 0 until the answer starts.
    pub status: u16,
    pub stream: bool,
    pub messages: Option<usize>,
    pub tools: Option<usize>,
    pub max_tokens: Option<usize>,
    pub prompt_tokens: Option<usize>,
    /// Prompt tokens taken from the previous request's prefix.
    pub cached_tokens: Option<usize>,
    pub output_tokens: usize,
    pub first_token_ms: Option<f64>,
    pub duration_ms: f64,
    pub prompt_per_second: Option<f64>,
    pub decode_per_second: Option<f64>,
    pub finish: Option<String>,
    pub error: Option<String>,
}

struct Record {
    entry: Entry,
    started: Instant,
    /// Tokens of an answer still being written.
    live: Arc<AtomicU32>,
    first: Option<Instant>,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Totals {
    pub requests: u64,
    pub failed: u64,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub best_decode_per_second: f64,
    pub best_prompt_per_second: f64,
}

#[derive(Default)]
struct Inner {
    next_id: u64,
    records: VecDeque<Record>,
    totals: Totals,
}

/// The last [`KEPT`] requests and the totals since the start.
#[derive(Default, Clone)]
pub struct Monitor {
    inner: Arc<Mutex<Inner>>,
}

/// What the page reads.
#[derive(Debug, Serialize)]
pub struct Snapshot {
    pub running: usize,
    pub totals: Totals,
    /// Newest first.
    pub requests: Vec<Entry>,
}

impl Monitor {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn open(&self, method: &Method, path: &str, client: &str) -> Ticket {
        let mut g = self.lock();
        g.next_id += 1;
        let id = g.next_id;
        g.totals.requests += 1;
        let live = Arc::new(AtomicU32::new(0));
        // A request still running is never dropped for a newer one.
        while g.records.len() >= KEPT {
            let Some(old) = g.records.iter().position(|r| !r.entry.phase.open()) else { break };
            g.records.remove(old);
        }
        g.records.push_back(Record {
            entry: Entry {
                id,
                started_ms: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64),
                method: method.to_string(),
                path: path.chars().take(200).collect(),
                client: client.chars().take(CLIENT_CHARS).collect(),
                phase: Phase::Waiting,
                status: 0,
                stream: false,
                messages: None,
                tools: None,
                max_tokens: None,
                prompt_tokens: None,
                cached_tokens: None,
                output_tokens: 0,
                first_token_ms: None,
                duration_ms: 0.0,
                prompt_per_second: None,
                decode_per_second: None,
                finish: None,
                error: None,
            },
            started: Instant::now(),
            live: live.clone(),
            first: None,
        });
        Ticket { monitor: self.clone(), id, live }
    }

    fn with(&self, id: u64, f: impl FnOnce(&mut Record, &mut Totals)) {
        let mut g = self.lock();
        let Inner { records, totals, .. } = &mut *g;
        if let Some(r) = records.iter_mut().rev().find(|r| r.entry.id == id) {
            f(r, totals);
        }
    }

    /// Requests that have not ended.
    pub fn running(&self) -> usize {
        self.lock().records.iter().filter(|r| r.entry.phase.open()).count()
    }

    pub fn snapshot(&self) -> Snapshot {
        let g = self.lock();
        let requests: Vec<Entry> = g
            .records
            .iter()
            .rev()
            .map(|r| {
                let mut e = r.entry.clone();
                if e.phase.open() {
                    e.duration_ms = r.started.elapsed().as_secs_f64() * 1e3;
                    e.output_tokens = r.live.load(Ordering::Relaxed) as usize;
                    e.decode_per_second = r.first.and_then(|t| rate(e.output_tokens, t));
                }
                e
            })
            .collect();
        Snapshot { running: requests.iter().filter(|e| e.phase.open()).count(), totals: g.totals, requests }
    }
}

/// Tokens a second since the first of `n` tokens.
fn rate(n: usize, first: Instant) -> Option<f64> {
    let s = first.elapsed().as_secs_f64();
    (n > 1 && s > 0.05).then(|| (n - 1) as f64 / s)
}

/// The handler's side of one request (a request extension).
#[derive(Clone)]
pub struct Ticket {
    monitor: Monitor,
    id: u64,
    live: Arc<AtomicU32>,
}

impl Ticket {
    /// What the client asked for.
    pub fn asked(&self, stream: bool, messages: Option<usize>, tools: Option<usize>, max_tokens: usize) {
        self.monitor.with(self.id, |r, _| {
            r.entry.stream = stream;
            r.entry.messages = messages;
            r.entry.tools = tools;
            r.entry.max_tokens = Some(max_tokens);
        });
    }

    /// The prompt as the model reads it.
    pub fn prompt(&self, tokens: usize) {
        self.monitor.with(self.id, |r, _| r.entry.prompt_tokens = Some(tokens));
    }

    /// One more piece of the answer.
    pub fn token(&self) {
        if self.live.fetch_add(1, Ordering::Relaxed) == 0 {
            self.monitor.with(self.id, |r, _| {
                r.first = Some(Instant::now());
                r.entry.first_token_ms = Some(r.started.elapsed().as_secs_f64() * 1e3);
                if r.entry.phase.open() {
                    r.entry.phase = Phase::Writing;
                }
            });
        }
    }

    /// The generation ended by itself.
    pub fn generated(&self, prompt_tokens: usize, t: &Timings, finish: &str) {
        self.monitor.with(self.id, |r, totals| {
            let e = &mut r.entry;
            e.prompt_tokens = Some(prompt_tokens);
            e.cached_tokens = Some(t.cache_n);
            e.output_tokens = t.generated;
            e.prompt_per_second = (t.prompt_per_second > 0.0).then_some(t.prompt_per_second);
            e.decode_per_second = (t.predicted_per_second > 0.0).then_some(t.predicted_per_second);
            e.finish = Some(finish.to_string());
            r.live.store(t.generated as u32, Ordering::Relaxed);
            totals.prompt_tokens += prompt_tokens as u64;
            totals.output_tokens += t.generated as u64;
            // A handful of tokens is no measurement.
            if t.predicted_n >= 8 {
                totals.best_decode_per_second = totals.best_decode_per_second.max(t.predicted_per_second);
            }
            if t.prompt_n >= 64 {
                totals.best_prompt_per_second = totals.best_prompt_per_second.max(t.prompt_per_second);
            }
        });
    }

    /// What the answer told the client, where it is not how the generation ended.
    pub fn finish(&self, reason: &str) {
        self.monitor.with(self.id, |r, _| r.entry.finish = Some(reason.to_string()));
    }

    /// The generation failed with `message`.
    pub fn failed(&self, message: &str) {
        self.monitor.with(self.id, |r, _| r.entry.error = Some(message.chars().take(ERROR_CHARS).collect()));
    }

    fn started(&self, status: u16) {
        self.monitor.with(self.id, |r, _| r.entry.status = status);
    }

    /// The answer has left the server, or the client has.
    fn close(&self, whole: bool) {
        self.monitor.with(self.id, |r, totals| {
            let e = &mut r.entry;
            if !e.phase.open() {
                return;
            }
            e.duration_ms = r.started.elapsed().as_secs_f64() * 1e3;
            e.output_tokens = e.output_tokens.max(r.live.load(Ordering::Relaxed) as usize);
            e.phase = if e.error.is_some() || e.status >= 400 {
                totals.failed += 1;
                Phase::Failed
            } else if whole || e.finish.is_some() {
                Phase::Done
            } else {
                if e.decode_per_second.is_none() {
                    e.decode_per_second = r.first.and_then(|t| rate(e.output_tokens, t));
                }
                Phase::Cancelled
            };
        });
    }
}

/// Closes the ticket when the request ends in any way, a dropped connection
/// included.
struct Closer {
    ticket: Ticket,
    whole: bool,
}

impl Drop for Closer {
    fn drop(&mut self) {
        self.ticket.close(self.whole);
    }
}

/// An answer's body that closes the ticket with its last byte.
struct Watched<S> {
    body: S,
    closer: Closer,
}

impl<S> Stream for Watched<S>
where
    S: Stream<Item = Result<Bytes, axum::Error>> + Unpin,
{
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let next = Pin::new(&mut self.body).poll_next(cx);
        if matches!(next, Poll::Ready(None)) {
            self.closer.whole = true;
        }
        next
    }
}

/// This server's own pages and probes are not API requests.
fn own(method: &Method, path: &str) -> bool {
    *method == Method::OPTIONS
        || (*method == Method::GET
            && (crate::dashboard::is_page(path)
                || path.starts_with("/assets/")
                || matches!(path, "/favicon.ico" | "/health" | "/healthz")))
        || path.starts_with("/v1/cortiq/")
}

/// The message of an error body: OpenAI's `error.message`, else its text.
fn error_text(body: &[u8]) -> Option<String> {
    let text = serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| {
            let e = v.get("error")?;
            e.get("message").and_then(|m| m.as_str()).or_else(|| e.as_str()).map(str::to_string)
        })
        .unwrap_or_else(|| String::from_utf8_lossy(body).trim().to_string());
    (!text.is_empty()).then_some(text)
}

/// The layer that lists every API request.
pub async fn watch(State(state): State<Arc<AppState>>, mut req: Request, next: Next) -> Response<Body> {
    let path = req.uri().path().to_string();
    // The web page marks its own polls; its chat is a client like any other.
    if own(req.method(), &path) || req.headers().contains_key("x-cortiq-page") {
        return next.run(req).await;
    }
    let client = req
        .headers()
        .get("x-cortiq-client")
        .or_else(|| req.headers().get(header::USER_AGENT))
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let ticket = state.monitor.open(req.method(), &path, &client);
    req.extensions_mut().insert(ticket.clone());
    let mut closer = Closer { ticket: ticket.clone(), whole: false };
    let resp = next.run(req).await;
    ticket.started(resp.status().as_u16());
    let events = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/event-stream"));
    if events {
        let (parts, body) = resp.into_parts();
        return Response::from_parts(parts, Body::from_stream(Watched { body: body.into_data_stream(), closer }));
    }
    closer.whole = true;
    if resp.status().as_u16() < 400 {
        return resp;
    }
    let (parts, body) = resp.into_parts();
    let bytes = axum::body::to_bytes(body, ERROR_BODY).await.unwrap_or_default();
    match error_text(&bytes) {
        Some(text) => ticket.failed(&text),
        None if parts.status.as_u16() == 404 => ticket.failed("no such address on this server"),
        None => {}
    }
    Response::from_parts(parts, Body::from(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opened(m: &Monitor) -> Ticket {
        m.open(&Method::POST, "/v1/chat/completions", "test/1")
    }

    #[test]
    fn a_finished_request_carries_its_speed() {
        let m = Monitor::default();
        let t = opened(&m);
        assert_eq!(m.running(), 1);
        assert_eq!(m.snapshot().requests[0].phase, Phase::Waiting);
        t.asked(true, Some(3), None, 512);
        t.started(200);
        t.token();
        assert_eq!(m.snapshot().requests[0].phase, Phase::Writing);
        t.generated(120, &Timings::new(20, 100, 50.0, 41, 400.0), "stop");
        t.close(true);
        let s = m.snapshot();
        let e = &s.requests[0];
        assert_eq!((s.running, e.phase, e.status), (0, Phase::Done, 200));
        assert_eq!((e.prompt_tokens, e.cached_tokens, e.output_tokens), (Some(120), Some(20), 41));
        assert_eq!(e.decode_per_second, Some(100.0));
        assert_eq!((s.totals.requests, s.totals.failed, s.totals.output_tokens), (1, 0, 41));
        assert_eq!(s.totals.best_decode_per_second, 100.0);
    }

    #[test]
    fn a_client_that_hangs_up_is_cancelled_and_an_error_is_failed() {
        let m = Monitor::default();
        let t = opened(&m);
        t.started(200);
        t.token();
        drop(Closer { ticket: t, whole: false });
        let t = opened(&m);
        t.started(422);
        t.failed("bad field");
        drop(Closer { ticket: t, whole: true });
        let s = m.snapshot();
        assert_eq!(s.requests[0].phase, Phase::Failed);
        assert_eq!(s.requests[0].error.as_deref(), Some("bad field"));
        assert_eq!(s.requests[1].phase, Phase::Cancelled);
        assert_eq!(s.totals.failed, 1);
    }

    #[test]
    fn the_list_is_bounded_and_keeps_what_runs() {
        let m = Monitor::default();
        let running = opened(&m);
        for _ in 0..KEPT + 10 {
            opened(&m).close(true);
        }
        let s = m.snapshot();
        assert_eq!(s.requests.len(), KEPT);
        assert_eq!(s.running, 1);
        assert_eq!(s.requests.last().unwrap().id, running.id);
        assert_eq!(s.totals.requests, KEPT as u64 + 11);
    }

    #[test]
    fn error_text_reads_both_shapes() {
        assert_eq!(error_text(br#"{"error":{"message":"no"}}"#).as_deref(), Some("no"));
        assert_eq!(error_text(b"missing field `model`").as_deref(), Some("missing field `model`"));
        assert_eq!(error_text(b""), None);
    }

    #[test]
    fn pages_and_probes_are_not_requests() {
        for p in ["/", "/chat", "/test", "/settings", "/api-monitor", "/connect", "/dashboard", "/assets/app.js", "/health", "/v1/cortiq/status"] {
            assert!(own(&Method::GET, p), "{p}");
        }
        assert!(!own(&Method::POST, "/chat/completions"));
        assert!(!own(&Method::GET, "/v1/models"));
        assert!(!own(&Method::POST, "/v1/chat/completions"));
    }
}
