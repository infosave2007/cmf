//! The server of a generator file with no chat model beside it: the same
//! page, with the views a generator has a use for. It loads nothing itself;
//! every job does.

use super::Studio;
use crate::settings::{Engine, ModelFile, Peer, Settings, forbidden, models_beside, refusal, refuse};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use std::sync::Arc;

pub struct Alone {
    pub model: Arc<cortiq_core::CmfModel>,
    pub model_id: String,
    pub studio: Arc<Studio>,
    pub settings: Settings,
    pub began: std::time::Instant,
}

type St = State<Arc<Alone>>;

/// `speech`: the recognizer that answers `/v1/audio/transcriptions` and
/// speaks for the server's state too.
pub fn build_router(state: Arc<Alone>, speech: Option<Arc<crate::transcriptions::AsrState>>) -> Router {
    // (a recognizer has its model in this process, so its device is up anyway)
    if speech.is_none() {
        super::resources::loads_nothing();
    }
    let own = match speech {
        Some(s) => crate::transcriptions::router(s),
        None => Router::new()
            .route("/health", get(health))
            .route("/healthz", get(health))
            .route("/v1/models", get(models))
            .with_state(state.clone()),
    };
    Router::new()
        .merge(crate::dashboard::page_routes())
        .route("/v1/cortiq/overview", get(overview))
        .route("/v1/cortiq/requests", get(requests))
        .route("/v1/cortiq/settings", get(read))
        .route("/v1/cortiq/restart", post(restart))
        .merge(super::routes(state.studio.clone()))
        .fallback(no_such_address)
        .layer(tower_http::cors::CorsLayer::permissive())
        .with_state(state)
        .merge(own)
}

fn abilities() -> Value {
    // `chat: false` is what the page goes by.
    json!({"chat": false, "tools": false, "vision": false, "responses": false, "reasoning_effort": false, "thinking_switch": false})
}

async fn health(State(st): St) -> Json<Value> {
    Json(json!({
        "status": "ok", "loaded": true, "version": env!("CARGO_PKG_VERSION"), "model": st.model_id,
        "uptime_seconds": st.began.elapsed().as_secs(), "jobs": st.studio.running(), "capabilities": abilities(),
    }))
}

async fn models(State(st): St) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": st.model_id, "object": "model", "owned_by": "cortiq"}]}))
}

async fn overview(State(st): St) -> Json<Value> {
    let arch = st.model.arch();
    let kinds: Vec<_> = super::makers::recipes(&st.model).iter().map(|r| r.kind).collect();
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "model": {
            "id": st.model_id, "file": st.model.path.file_name().map(|n| n.to_string_lossy().into_owned()),
            "architecture": arch.arch_name, "layers": arch.num_layers, "params": st.model.total_param_count(),
            "weights": crate::dashboard::weights(&st.model), "skills": [], "makes": kinds,
        },
        "connection": {
            "base_path": "/v1", "api_format": "", "api_key": crate::API_KEY, "model_id": st.model_id,
            "context_window": 0, "model_context": 0, "max_output_tokens": 0, "default_max_tokens": 0,
        },
        "capabilities": abilities(),
        "slots": {"total": 1, "busy": st.studio.running().min(1)},
        "device": {"kind": if std::env::var("CMF_GPU").is_ok_and(|v| v == "0") { "cpu" } else { "gpu" }, "name": "", "api": ""},
        "performance": {"uptime_seconds": st.began.elapsed().as_secs()},
        "active_task": null,
        "monitor": {"running": 0},
        "tuning": null,
    }))
}

/// No model answers requests here, so there are none to show.
async fn requests() -> Json<crate::monitor::Snapshot> {
    Json(crate::monitor::Monitor::default().snapshot())
}

async fn read(State(st): St, headers: HeaderMap, peer: Peer) -> Json<Value> {
    let refused = refusal(&st.settings, &headers, &peer);
    let mut v = json!({"start": st.settings.start(), "refused": refused, "answers": {}, "alone": true});
    if let Some(c) = st.settings.control() {
        v["engine"] = json!(c.plan.engine);
        v["choices"] = json!(c.choices);
        v["trouble"] = json!(c.trouble);
        if refused.is_none() {
            v["models"] = json!(beside(&st).await);
            v["command"] = json!(c.host.command(&c.plan));
        }
    }
    Json(v)
}

async fn beside(st: &Alone) -> Vec<ModelFile> {
    let Some(c) = st.settings.control() else { return Vec::new() };
    let path = c.plan.model.clone();
    tokio::task::spawn_blocking(move || models_beside(&path)).await.unwrap_or_default()
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Restart {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    engine: Option<Engine>,
}

/// As the chat server's: another file of the folder, or this one with
/// another device.
async fn restart(State(st): St, headers: HeaderMap, peer: Peer, Json(new): Json<Restart>) -> Response {
    if let Some(why) = refusal(&st.settings, &headers, &peer) {
        return forbidden(why);
    }
    let Some(c) = st.settings.control() else { return forbidden("fixed") };
    let mut plan = c.plan.clone();
    if let Some(name) = &new.model {
        let list = beside(&st).await;
        let Some(m) = list.iter().find(|m| m.file == *name) else {
            return refuse(StatusCode::BAD_REQUEST, &format!("no model {name} beside the one that runs"));
        };
        plan.model = plan.model.with_file_name(&m.file);
        if plan.model != c.plan.model {
            plan.engine = c.host.saved(&plan.model).unwrap_or(Engine { device: plan.engine.device.take(), ..Engine::default() });
        }
    }
    if let Some(engine) = new.engine {
        if let Err(fault) = crate::settings::check(&engine, &c.choices, usize::MAX) {
            return refuse(StatusCode::BAD_REQUEST, &fault);
        }
        plan.engine = engine;
    }
    (plan.trial, plan.tuning) = (false, None);
    match c.again(plan) {
        Ok(()) => (StatusCode::ACCEPTED, Json(json!({"restarting": true, "start": st.settings.start()}))).into_response(),
        Err(why) => refuse(StatusCode::CONFLICT, why),
    }
}

async fn no_such_address(uri: axum::http::Uri) -> Response {
    let path = uri.path();
    let chat = ["/chat/completions", "/completions", "/responses"].iter().any(|k| path.ends_with(k));
    refuse(StatusCode::NOT_FOUND, &if chat {
        "this server has a generator model only: it answers no chat requests".to_string()
    } else {
        format!("no address {path} on this server")
    })
}
