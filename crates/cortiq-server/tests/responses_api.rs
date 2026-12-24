//! End-to-end integration tests for OpenAI Responses API (`/v1/responses`),
//! covering non-streaming, SSE event sequencing, `previous_response_id` state
//! chaining, stateless multi-turn tool-call history, GET/DELETE lifecycle,
//! `/v1` missing-prefix hints, and API monitor accounting.

#[path = "../../cortiq-engine/tests/common/embryo_synth.rs"]
mod embryo_synth;
#[path = "../../cortiq-engine/tests/common/knowledge_synth.rs"]
mod knowledge_synth;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use cortiq_core::CmfModel;
use cortiq_engine::{CortiqRuntime, Pipeline, SamplerConfig};
use cortiq_server::{AppState, PipelinePool, ServerInfo, build_router};
use serde_json::{Value, json};
use std::sync::Arc;
use tower::ServiceExt;

struct Server {
    app: axum::Router,
    dir: std::path::PathBuf,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn server(tag: &str) -> Server {
    // SAFETY: single test process setting; every test picks the same backend.
    unsafe { std::env::set_var("CMF_GPU", "0") };
    let dir = std::env::temp_dir().join(format!("cmf-serve-resp-{tag}-{}", std::process::id()));
    let files = knowledge_synth::write_knowledge_pair(
        &dir,
        &embryo_synth::SynthGeom::tiny_gdn_bounded(),
        "active",
    );
    let model = Arc::new(CmfModel::open(&files.f1).unwrap());
    let pipe = Pipeline::from_model(&model, SamplerConfig::default()).unwrap();
    let info = ServerInfo::new(&model, "/models/Tiny-Model.cmf", pipe.kv_cache.max_seq_len);
    let app = build_router(Arc::new(AppState {
        runtime: CortiqRuntime::new(model),
        tokenizer: pipe.tokenizer.clone(),
        slots: PipelinePool::new(vec![pipe]),
        remote: None,
        routing: None,
        info,
        monitor: Default::default(),
        settings: Default::default(),
        studio: Default::default(),
    }));
    Server { app, dir }
}

impl Server {
    async fn send(&self, req: Request<Body>) -> (StatusCode, String, String) {
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let kind = resp
            .headers()
            .get(header::CONTENT_TYPE)
            .map(|v| v.to_str().unwrap().to_string())
            .unwrap_or_default();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 22).await.unwrap();
        (status, kind, String::from_utf8(bytes.to_vec()).unwrap())
    }

    async fn post_json(&self, path: &str, body: Value) -> (StatusCode, String, String) {
        let req = Request::post(path)
            .header("content-type", "application/json")
            .header("user-agent", "Codex/1.0")
            .body(Body::from(body.to_string()))
            .unwrap();
        self.send(req).await
    }
}

#[tokio::test]
async fn create_get_delete_response_and_monitor_accounting() {
    let s = server("crud");
    let (status, kind, body) = s
        .post_json(
            "/v1/responses",
            json!({
                "model": "Tiny-Model",
                "instructions": "Be concise.",
                "input": "Hello",
                "max_output_tokens": 8,
                "temperature": 0.0,
            }),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert!(kind.starts_with("application/json"), "{kind}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let id = v["id"].as_str().unwrap();
    assert!(id.starts_with("resp_"), "{id}");
    assert_eq!(v["object"], "response");
    assert!(v.get("output_text").is_none(), "wire JSON omits SDK property output_text");
    assert!(matches!(v["status"].as_str(), Some("completed" | "incomplete")));
    assert_eq!(v["instructions"], "Be concise.");
    assert_eq!(v["usage"]["input_tokens"].as_u64().unwrap() > 0, true);
    assert!(v["output"].as_array().unwrap().iter().any(|it| it["type"] == "message"));

    let (st_get, _, get_body) = s
        .send(Request::get(format!("/v1/responses/{id}")).body(Body::empty()).unwrap())
        .await;
    assert_eq!(st_get, 200, "{get_body}");
    let g: Value = serde_json::from_str(&get_body).unwrap();
    assert_eq!(g["id"], id);

    let (st_del, _, del_body) = s
        .send(Request::delete(format!("/v1/responses/{id}")).body(Body::empty()).unwrap())
        .await;
    assert_eq!(st_del, 200, "{del_body}");
    let d: Value = serde_json::from_str(&del_body).unwrap();
    assert_eq!(d, json!({"id": id, "object": "response", "deleted": true}));

    let (st_gone, _, _) = s
        .send(Request::get(format!("/v1/responses/{id}")).body(Body::empty()).unwrap())
        .await;
    assert_eq!(st_gone, 404);

    let (st_mon, _, mon_body) = s
        .send(Request::get("/v1/cortiq/requests").body(Body::empty()).unwrap())
        .await;
    assert_eq!(st_mon, 200, "{mon_body}");
    let mon: Value = serde_json::from_str(&mon_body).unwrap();
    let reqs = mon["requests"].as_array().unwrap();
    assert!(
        reqs.iter().any(|r| r["path"] == "/v1/responses" && r["status"] == 200),
        "{reqs:?}"
    );
}

#[tokio::test]
async fn streaming_responses_emits_monotonic_events_without_done_marker() {
    let s = server("stream");
    let (status, kind, body) = s
        .post_json(
            "/v1/responses",
            json!({
                "model": "Tiny-Model",
                "input": "Count one two",
                "max_output_tokens": 6,
                "temperature": 0.0,
                "stream": true,
            }),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert!(kind.starts_with("text/event-stream"), "{kind}");
    assert!(!body.contains("data: [DONE]"), "Responses SSE must not emit [DONE]: {body}");

    let mut events = Vec::new();
    let mut seqs = Vec::new();
    for block in body.split("\n\n").filter(|b| !b.trim().is_empty()) {
        let mut ev_name = None;
        let mut data_line = None;
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                ev_name = Some(rest.trim().to_string());
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_line = Some(rest.trim().to_string());
            }
        }
        let ev = ev_name.expect("event header missing");
        let parsed: Value = serde_json::from_str(data_line.as_deref().unwrap()).unwrap();
        assert_eq!(parsed["type"].as_str(), Some(ev.as_str()));
        seqs.push(parsed["sequence_number"].as_u64().unwrap());
        events.push((ev, parsed));
    }
    assert!(events.len() >= 4, "{events:?}");
    assert_eq!(events[0].0, "response.created");
    assert_eq!(events[1].0, "response.in_progress");
    assert!(matches!(
        events.last().unwrap().0.as_str(),
        "response.completed" | "response.incomplete"
    ));
    let expected: Vec<u64> = (0..seqs.len() as u64).collect();
    assert_eq!(seqs, expected, "sequence_number must be strictly monotonic from 0");
}

#[tokio::test]
async fn previous_response_id_chains_history_and_stateless_tools_work() {
    let s = server("chain");
    // Turn 1 with store=true
    let (st1, _, b1) = s
        .post_json(
            "/v1/responses",
            json!({
                "model": "Tiny-Model",
                "instructions": "System A",
                "input": "First turn",
                "max_output_tokens": 4,
                "temperature": 0.0,
            }),
        )
        .await;
    assert_eq!(st1, 200, "{b1}");
    let r1: Value = serde_json::from_str(&b1).unwrap();
    let id1 = r1["id"].as_str().unwrap();

    // Turn 2 chaining via previous_response_id
    let (st2, _, b2) = s
        .post_json(
            "/v1/responses",
            json!({
                "model": "Tiny-Model",
                "previous_response_id": id1,
                "instructions": "System B",
                "input": "Follow up",
                "max_output_tokens": 4,
                "temperature": 0.0,
                "store": false,
            }),
        )
        .await;
    assert_eq!(st2, 200, "{b2}");
    let r2: Value = serde_json::from_str(&b2).unwrap();
    assert_eq!(r2["previous_response_id"], id1);
    assert_eq!(r2["store"], false);
    let id2 = r2["id"].as_str().unwrap();
    // store: false must not persist
    let (st_get2, _, _) = s
        .send(Request::get(format!("/v1/responses/{id2}")).body(Body::empty()).unwrap())
        .await;
    assert_eq!(st_get2, 404);

    // Unknown previous_response_id returns 404
    let (st_bad_prev, _, _) = s
        .post_json(
            "/v1/responses",
            json!({
                "model": "Tiny-Model",
                "previous_response_id": "resp_does_not_exist",
                "input": "Hi",
            }),
        )
        .await;
    assert_eq!(st_bad_prev, 404);

    // Stateless multi-turn tool call + function_call_output
    let (st_tools, _, b_tools) = s
        .post_json(
            "/v1/responses",
            json!({
                "model": "Tiny-Model",
                "tools": [{
                    "type": "function",
                    "name": "lookup_doc",
                    "description": "Lookup a document",
                    "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
                }],
                "input": [
                    {"type": "message", "role": "user", "content": "Read doc 42"},
                    {"type": "function_call", "call_id": "call_42", "name": "lookup_doc", "arguments": "{\"id\":\"42\"}"},
                    {"type": "function_call_output", "call_id": "call_42", "output": "Document 42 says OK"}
                ],
                "max_output_tokens": 4,
                "temperature": 0.0,
            }),
        )
        .await;
    assert_eq!(st_tools, 200, "{b_tools}");

    // Capabilities and 404 hint
    let (st_h, _, h_body) = s
        .send(Request::get("/healthz").body(Body::empty()).unwrap())
        .await;
    assert_eq!(st_h, 200, "{h_body}");
    let h: Value = serde_json::from_str(&h_body).unwrap();
    assert_eq!(h["capabilities"]["responses"], true);

    let (st_hint, _, hint_body) = s.post_json("/responses", json!({"input": "hi"})).await;
    assert_eq!(st_hint, 404);
    assert!(hint_body.contains("/v1/responses"), "{hint_body}");

    let (st_js, _, js_body) = s
        .send(Request::get("/assets/app.js").body(Body::empty()).unwrap())
        .await;
    assert_eq!(st_js, 200);
    assert!(js_body.contains("/v1/responses"), "web UI app.js must list /v1/responses");
    assert!(js_body.contains("Responses API"), "web UI app.js must label Responses API");

    let (st_i18n, _, i18n_body) = s
        .send(Request::get("/assets/i18n.json").body(Body::empty()).unwrap())
        .await;
    assert_eq!(st_i18n, 200);
    let i18n: Value = serde_json::from_str(&i18n_body).unwrap();
    for lang in ["en", "ru", "zh"] {
        assert!(i18n[lang].get("conn.responses").is_some(), "{lang} missing conn.responses");
        assert!(i18n[lang].get("addr.responses").is_some(), "{lang} missing addr.responses");
    }
}

#[tokio::test]
async fn input_tokens_input_items_background_conversations_and_text_format() {
    let s = server("full");

    // 1. /v1/responses/input_tokens
    let (st_cnt, _, cnt_body) = s
        .post_json(
            "/v1/responses/input_tokens",
            json!({
                "model": "Tiny-Model",
                "instructions": "Count me.",
                "input": "Hello world",
            }),
        )
        .await;
    assert_eq!(st_cnt, 200, "{cnt_body}");
    let cnt: Value = serde_json::from_str(&cnt_body).unwrap();
    assert_eq!(cnt["object"], "response.input_tokens");
    assert!(cnt["input_tokens"].as_u64().unwrap() > 0, "{cnt}");

    // 2. input_items + text.format json_schema
    let (st_r, _, r_body) = s
        .post_json(
            "/v1/responses",
            json!({
                "model": "Tiny-Model",
                "input": [
                    {"type": "message", "role": "user", "content": "Emit city JSON"},
                ],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "city",
                        "schema": {"type": "object", "properties": {"name": {"type": "string"}}},
                    }
                },
                "max_output_tokens": 4,
                "temperature": 0.0,
            }),
        )
        .await;
    assert_eq!(st_r, 200, "{r_body}");
    let r: Value = serde_json::from_str(&r_body).unwrap();
    let rid = r["id"].as_str().unwrap();

    let (st_items, _, items_body) = s
        .send(
            Request::get(format!("/v1/responses/{rid}/input_items?limit=1&order=asc"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(st_items, 200, "{items_body}");
    let items: Value = serde_json::from_str(&items_body).unwrap();
    assert_eq!(items["object"], "list");
    assert_eq!(items["data"].as_array().unwrap().len(), 1);
    assert_eq!(items["data"][0]["role"], "user");

    // 3. Conversations API: create -> 2 turns -> list items -> delete
    let (st_c, _, c_body) = s
        .post_json(
            "/v1/conversations",
            json!({"metadata": {"agent": "codex"}}),
        )
        .await;
    assert_eq!(st_c, 200, "{c_body}");
    let conv: Value = serde_json::from_str(&c_body).unwrap();
    let cid = conv["id"].as_str().unwrap();
    assert!(cid.starts_with("conv_"), "{cid}");

    let (st_t1, _, b_t1) = s
        .post_json(
            "/v1/responses",
            json!({
                "model": "Tiny-Model",
                "conversation": cid,
                "input": "Turn 1",
                "max_output_tokens": 4,
                "temperature": 0.0,
            }),
        )
        .await;
    assert_eq!(st_t1, 200, "{b_t1}");
    let t1: Value = serde_json::from_str(&b_t1).unwrap();
    assert_eq!(t1["conversation"]["id"], cid);
    let t1_id = t1["id"].as_str().unwrap().to_string();

    // Mutually exclusive: conversation + previous_response_id -> 400
    let (st_excl, _, _) = s
        .post_json(
            "/v1/responses",
            json!({
                "model": "Tiny-Model",
                "conversation": cid,
                "previous_response_id": t1_id,
                "input": "Conflict",
            }),
        )
        .await;
    assert_eq!(st_excl, 400);

    let (st_t2, _, b_t2) = s
        .post_json(
            "/v1/responses",
            json!({
                "model": "Tiny-Model",
                "conversation": {"id": cid},
                "input": "Turn 2",
                "max_output_tokens": 4,
                "temperature": 0.0,
            }),
        )
        .await;
    assert_eq!(st_t2, 200, "{b_t2}");

    let (st_ci, _, ci_body) = s
        .send(
            Request::get(format!("/v1/conversations/{cid}/items?order=asc&limit=10"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(st_ci, 200, "{ci_body}");
    let ci: Value = serde_json::from_str(&ci_body).unwrap();
    assert_eq!(ci["data"].as_array().unwrap().len(), 4);

    let (st_cd, _, cd_body) = s
        .send(Request::delete(format!("/v1/conversations/{cid}")).body(Body::empty()).unwrap())
        .await;
    assert_eq!(st_cd, 200, "{cd_body}");
    let cd: Value = serde_json::from_str(&cd_body).unwrap();
    assert_eq!(cd["object"], "conversation.deleted");
    assert_eq!(cd["deleted"], true);

    // 4. background=true + poll until terminal + cancel check
    let (st_bg, _, bg_body) = s
        .post_json(
            "/v1/responses",
            json!({
                "model": "Tiny-Model",
                "input": "Run async",
                "max_output_tokens": 4,
                "temperature": 0.0,
                "background": true,
            }),
        )
        .await;
    assert_eq!(st_bg, 200, "{bg_body}");
    let bg: Value = serde_json::from_str(&bg_body).unwrap();
    let bg_id = bg["id"].as_str().unwrap();
    assert_eq!(bg["status"], "in_progress");

    let mut final_bg = Value::Null;
    for _ in 0..50 {
        let (_, _, poll_body) = s
            .send(Request::get(format!("/v1/responses/{bg_id}")).body(Body::empty()).unwrap())
            .await;
        let pv: Value = serde_json::from_str(&poll_body).unwrap();
        if matches!(pv["status"].as_str(), Some("completed" | "incomplete" | "failed" | "cancelled")) {
            final_bg = pv;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(
        matches!(final_bg["status"].as_str(), Some("completed" | "incomplete")),
        "{final_bg}"
    );

    // Cancel after completion returns 400; unknown returns 404
    let (st_can_done, _, _) = s
        .send(Request::post(format!("/v1/responses/{bg_id}/cancel")).body(Body::empty()).unwrap())
        .await;
    assert_eq!(st_can_done, 400);
    let (st_can_miss, _, _) = s
        .send(Request::post("/v1/responses/resp_missing/cancel").body(Body::empty()).unwrap())
        .await;
    assert_eq!(st_can_miss, 404);
}
