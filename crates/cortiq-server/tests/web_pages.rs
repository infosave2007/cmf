//! What `cortiq serve` prints and shows: every address of the block opens,
//! the settings in it are the running server's, and the API monitor records
//! how a request went without its text. CPU, a synthetic model.

#[path = "../../cortiq-engine/tests/common/embryo_synth.rs"]
mod embryo_synth;
#[path = "../../cortiq-engine/tests/common/knowledge_synth.rs"]
mod knowledge_synth;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use cortiq_core::CmfModel;
use cortiq_engine::{CortiqRuntime, Pipeline, SamplerConfig};
use cortiq_server::settings::{self, Control, Engine, Plan};
use cortiq_server::{AppState, PipelinePool, ServerInfo, banner, build_router};
use serde_json::{Value, json};
use std::sync::Arc;
use tower::ServiceExt;

struct Server {
    app: axum::Router,
    state: Arc<AppState>,
    info: ServerInfo,
    dir: std::path::PathBuf,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn server(tag: &str) -> Server {
    server_with(tag, Default::default())
}

fn server_with(tag: &str, settings: settings::Settings) -> Server {
    // SAFETY: set before any pipeline of this test binary exists; every
    // test sets the same value.
    unsafe { std::env::set_var("CMF_GPU", "0") };
    let dir = std::env::temp_dir().join(format!("cmf-serve-web-{tag}-{}", std::process::id()));
    let files = knowledge_synth::write_knowledge_pair(
        &dir,
        &embryo_synth::SynthGeom::tiny_gdn_bounded(),
        "active",
    );
    let model = Arc::new(CmfModel::open(&files.f1).unwrap());
    let pipe = Pipeline::from_model(&model, SamplerConfig::default()).unwrap();
    let info = ServerInfo::new(&model, "/models/Tiny-Model.cmf", pipe.kv_cache.max_seq_len);
    let state = Arc::new(AppState {
        runtime: CortiqRuntime::new(model.clone()),
        tokenizer: pipe.tokenizer.clone(),
        slots: PipelinePool::new(vec![pipe]),
        remote: None,
        routing: None,
        info: info.clone(),
        monitor: Default::default(),
        settings,
        studio: Default::default(),
    });
    Server { app: build_router(state.clone()), state, info, dir }
}

impl Server {
    async fn send(&self, req: Request<Body>) -> (StatusCode, String, String) {
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let kind = resp.headers().get(header::CONTENT_TYPE).map(|v| v.to_str().unwrap().to_string());
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 22).await.unwrap();
        (status, kind.unwrap_or_default(), String::from_utf8(bytes.to_vec()).unwrap())
    }

    async fn get(&self, path: &str) -> (StatusCode, String, String) {
        self.send(Request::get(path).body(Body::empty()).unwrap()).await
    }

    async fn json(&self, path: &str) -> Value {
        let (status, _, text) = self.get(path).await;
        assert_eq!(status, 200, "{path}: {text}");
        serde_json::from_str(&text).unwrap()
    }

    async fn chat(&self, body: Value) -> (StatusCode, String) {
        let req = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("user-agent", "ZCode/1.0")
            .body(Body::from(body.to_string()))
            .unwrap();
        let (status, _, text) = self.send(req).await;
        (status, text)
    }
}

#[tokio::test]
async fn every_printed_address_opens() {
    let s = server("addresses");
    let block = banner::language_model("127.0.0.1:8080".parse().unwrap(), &s.info, &s.info.model_id);
    let urls = block.urls();
    assert!(urls.len() >= 4, "{urls:?}");
    for url in urls {
        let path = url.strip_prefix("http://127.0.0.1:8080").unwrap();
        // The base URL itself is for the client, which appends to it.
        let path = if path == "/v1" { "/v1/models" } else { path };
        let (status, kind, text) = s.get(path).await;
        assert_eq!(status, 200, "{url}: {text}");
        let want = if matches!(path, "/" | "/api-monitor") { "text/html" } else { "application/json" };
        assert!(kind.starts_with(want), "{url}: {kind}");
    }
    for page in [
        "/dashboard", "/chat", "/test", "/settings", "/connect", "/assets/app.js", "/assets/test.js",
        "/assets/settings.js", "/assets/tuning.js", "/assets/studio.js", "/assets/viewers.js", "/assets/cutout.js",
        "/v1/cortiq/media", "/assets/app.css", "/assets/i18n.json", "/favicon.ico",
    ] {
        assert_eq!(s.get(page).await.0, 200, "{page}");
    }
}

#[tokio::test]
async fn the_settings_are_the_servers_own() {
    let s = server("settings");
    let (models, health, over) =
        (s.json("/v1/models").await, s.json("/health").await, s.json("/v1/cortiq/overview").await);
    assert_eq!(models["data"][0]["id"], "Tiny-Model");
    assert_eq!(models["data"][0]["context_length"], s.info.context_window);
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model"], "Tiny-Model");
    assert_eq!(health["context_window"], s.info.context_window);
    assert_eq!(health["device"]["kind"], "cpu");
    let c = &over["connection"];
    assert_eq!(c["model_id"], "Tiny-Model");
    assert_eq!(c["context_window"], s.info.context_window);
    assert_eq!(c["max_output_tokens"], s.info.max_output());
    // A request that names no limit gets the recommended one.
    assert_eq!(c["default_max_tokens"], s.info.max_output());
    let share: f64 = over["model"]["weights"].as_array().unwrap().iter().map(|w| w["share"].as_f64().unwrap()).sum();
    assert!((0.9..=1.0001).contains(&share), "{over}");

    // The printed model and key work, and so does any other model name.
    for model in ["Tiny-Model", "gpt-4o"] {
        let (status, text) =
            s.chat(json!({"model": model, "max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]})).await;
        assert_eq!(status, 200, "{text}");
    }
    let (status, _, text) = s.get("/chat/completions").await;
    assert_eq!(status, 404);
    assert!(text.contains("/v1/chat/completions"), "{text}");
}

/// A server nobody started with a way to change it stays as it is, and its
/// saved answers fill in what a request leaves out.
#[tokio::test]
async fn saved_answers_fill_a_request_and_strangers_change_nothing() {
    let answers = serde_json::from_value(json!({"max_tokens": 3, "temperature": 0.0})).unwrap();
    let s = server_with("answers", settings::Settings::new(answers, None));
    let ask = |extra: Value| {
        let mut body = json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };
    let tokens = |text: &str| serde_json::from_str::<Value>(text).unwrap()["usage"]["completion_tokens"].clone();
    let (status, text) = s.chat(ask(json!({}))).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(tokens(&text), 3);
    assert_eq!(tokens(&s.chat(ask(json!({"max_tokens": 2}))).await.1), 2);

    let cfg = s.json("/v1/cortiq/settings").await;
    assert_eq!(cfg["answers"]["max_tokens"], 3);
    assert!(cfg["vram_model"]["model_bytes"].as_u64().unwrap() > 0, "{cfg}");
    assert!(cfg["vram_model"]["dense_base_bytes"].as_u64().unwrap() > 0, "{cfg}");
    assert!(cfg["vram_model"]["is_moe"].is_boolean(), "{cfg}");
    assert!(cfg["vram_model"]["single_gpu_slot"].is_boolean(), "{cfg}");
    for (path, body) in [("/v1/cortiq/settings", json!({"max_tokens": 9})), ("/v1/cortiq/restart", json!({}))] {
        let req = Request::post(path)
            .header("content-type", "application/json")
            .header("host", "127.0.0.1:8080")
            .body(Body::from(body.to_string()))
            .unwrap();
        let (status, _, text) = s.send(req).await;
        assert!(status.is_client_error(), "{path}: {status} {text}");
    }
    let cfg = s.json("/v1/cortiq/settings").await;
    assert_eq!(cfg["answers"]["max_tokens"], 3);
    assert!(cfg["vram_model"]["model_bytes"].as_u64().unwrap() > 0, "{cfg}");
    assert!(cfg["vram_model"]["dense_base_bytes"].as_u64().unwrap() > 0, "{cfg}");
    assert!(cfg["vram_model"]["is_moe"].is_boolean(), "{cfg}");
    assert!(cfg["vram_model"]["single_gpu_slot"].is_boolean(), "{cfg}");
}

/// Keeps what it is told to, in memory.
#[derive(Clone, Default)]
struct Shelf(Arc<std::sync::Mutex<Vec<Engine>>>);

impl settings::Host for Shelf {
    fn save(&self, _: &std::path::Path, _: &settings::Answers) -> Result<(), String> {
        Ok(())
    }
    fn saved(&self, _: &std::path::Path) -> Option<Engine> {
        None
    }
    fn command(&self, _: &Plan) -> String {
        String::new()
    }
    fn keep(&self, _: &std::path::Path, engine: &Engine) -> Result<(), String> {
        self.0.lock().unwrap().push(engine.clone());
        Ok(())
    }
}

/// The search goes from one start of the server to the next, ends on a
/// variant that runs unsaved, and saves only the one the person takes.
#[tokio::test]
async fn auto_tune_goes_from_start_to_start_and_saves_only_what_is_taken() {
    let shelf = Shelf::default();
    let choices = settings::Choices { threads: 8, ..Default::default() };
    let begin = |plan: Plan| {
        let (mut c, next) = Control::new(plan.clone(), choices.clone(), Box::new(shelf.clone()));
        c.open = true;
        (server_with("tuning", settings::Settings::new(Default::default(), Some(c))), next)
    };
    async fn post(s: &Server, path: &str, body: Value) -> (StatusCode, Value) {
        let req = Request::post(path).header("content-type", "application/json").header("host", "127.0.0.1:8080");
        let (status, _, text) = s.send(req.body(Body::from(body.to_string())).unwrap()).await;
        (status, serde_json::from_str(&text).unwrap_or(json!(text)))
    }
    let wish = json!({"goal": "chat", "trials": 1, "wishes": "Please hurry.", "lang": "en"});
    let (mut s, mut next) = begin(Plan { model: "/models/Tiny-Model.cmf".into(), ..Default::default() });
    let (status, v) = post(&s, "/v1/cortiq/tuning/prompt", wish.clone()).await;
    assert!(status == 200 && v["prompt"].as_str().unwrap().contains("Please hurry."), "{status} {v}");
    for (path, body) in [("", json!({"goal": "chat", "trials": 99})), ("/stop", json!({})), ("/apply", json!({"trial": 0}))] {
        let (status, v) = post(&s, &format!("/v1/cortiq/tuning{path}"), body).await;
        assert!(status.is_client_error(), "{path}: {status} {v}");
    }
    let (status, v) = post(&s, "/v1/cortiq/tuning", wish.clone()).await;
    assert_eq!(status, 202, "{v}");
    // Nothing else changes the server meanwhile.
    assert_eq!(post(&s, "/v1/cortiq/tuning", wish).await.0, 409);
    assert_eq!(post(&s, "/v1/cortiq/restart", json!({"engine": {}})).await.0, 409);

    let mut starts = 1;
    let end = loop {
        tokio::select! {
            plan = &mut next => {
                let plan = plan.unwrap();
                assert!(plan.trial && plan.tuning.is_some(), "{plan:?}");
                starts += 1;
                assert!(starts < 9, "the search does not end");
                (s, next) = begin(plan);
                cortiq_server::tuning::resume(&s.state, None);
            }
            _ = tokio::time::sleep(std::time::Duration::from_millis(20)) => {
                let v = s.json("/v1/cortiq/tuning").await;
                if v["job"]["end"].is_string() && v["live"]["step"] == "" {
                    break v["job"].clone();
                }
            }
        }
    };
    assert_eq!(end["end"], "done", "{end}");
    assert_eq!(end["on"], end["best"], "{end}");
    assert_eq!(end["trials"].as_array().unwrap().len(), 2, "{end}");
    assert!(starts >= 2, "a variant takes a start of its own: {end}");
    assert!(shelf.0.lock().unwrap().is_empty(), "nothing is saved before it is taken");
    assert!(s.json("/v1/cortiq/overview").await["tuning"].is_null());

    // The one that runs is only saved; another one takes a start.
    let on = end["on"].as_u64().unwrap();
    let (status, v) = post(&s, "/v1/cortiq/tuning/apply", json!({"trial": on})).await;
    assert_eq!((status.as_u16(), &v["job"]["kept"]), (200, &json!(on)), "{v}");
    assert_eq!(shelf.0.lock().unwrap().len(), usize::from(on != 0));
    let other = 1 - on;
    assert_eq!(end["trials"][other as usize]["state"], "measured", "{end}");
    let (status, v) = post(&s, "/v1/cortiq/tuning/apply", json!({"trial": other})).await;
    assert_eq!(status, 200, "{v}");
    let plan = next.await.unwrap();
    // A variant that is taken is saved by its start, and so are the settings of before over one that was.
    assert!(!plan.trial, "{plan:?}");
    assert_eq!(json!(plan.engine), end["trials"][other as usize]["engine"]);
}

/// A conversation sends its pictures with every turn: more than axum's own 2 MB goes through.
#[tokio::test]
async fn a_request_of_several_megabytes_is_answered() {
    let s = server("large");
    let (status, text) = s
        .chat(json!({"model": "x", "max_tokens": 2, "user": "a".repeat(5 << 20), "messages": [{"role": "user", "content": "hi"}]}))
        .await;
    assert_eq!(status, 200, "{text}");
}

#[tokio::test]
async fn the_monitor_records_how_a_request_went_and_never_its_text() {
    let s = server("monitor");
    let secret = "the blue heron at dawn";
    let ask = |stream: bool| {
        json!({"model": "x", "stream": stream, "max_tokens": 4, "temperature": 0.0,
               "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": secret}]})
    };
    assert_eq!(s.chat(ask(false)).await.0, 200);
    let (status, sse) = s.chat(ask(true)).await;
    assert_eq!(status, 200);
    assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
    // Cut at `max_tokens`: the word a client looks for.
    assert!(sse.contains(r#""finish_reason":"length""#), "{sse}");
    assert!(s.chat(json!({"model": "x"})).await.0.is_client_error());
    s.get("/health").await; // Not a request of a client.

    let (_, _, text) = s.get("/v1/cortiq/requests").await;
    assert!(!text.contains("heron"), "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["running"], 0, "{v}");
    assert_eq!(v["totals"]["requests"], 3, "{v}");
    assert_eq!(v["totals"]["failed"], 1, "{v}");
    let list = v["requests"].as_array().unwrap();
    assert_eq!(list.len(), 3);
    assert_eq!(list[0]["phase"], "failed");
    assert!(list[0]["status"].as_u64().unwrap() >= 400);
    for (r, stream) in [(&list[1], true), (&list[2], false)] {
        assert_eq!(r["phase"], "done", "{r}");
        assert_eq!(r["stream"], stream, "{r}");
        assert_eq!(r["client"], "ZCode/1.0");
        assert_eq!(r["messages"], 2);
        assert_eq!(r["max_tokens"], 4);
        assert!(r["prompt_tokens"].as_u64().unwrap() > 0, "{r}");
        assert!(r["output_tokens"].as_u64().unwrap() > 0, "{r}");
        assert_eq!(r["finish"], "length", "{r}");
    }
}

/// A server of a generator file alone: the page knows there is nobody to talk to.
#[tokio::test]
async fn a_generator_is_served_without_a_chat() {
    use cortiq_server::media::{Config, Studio, alone};
    let s = server("alone");
    let control = Control::new(Plan::default(), Default::default(), Box::new(Shelf(Default::default()))).0;
    let file = std::fs::read_dir(&s.dir).unwrap().map(|f| f.unwrap().path()).find(|f| f.extension().is_some_and(|e| e == "cmf")).unwrap();
    let state = Arc::new(alone::Alone {
        model: Arc::new(CmfModel::open(&file).unwrap()),
        model_id: "Tiny".into(),
        studio: Arc::new(Studio::new(Config { model: s.dir.join("none.cmf"), dir: s.dir.join("results"), ..Config::default() })),
        settings: settings::Settings::new(Default::default(), Some(control)),
        began: std::time::Instant::now(),
    });
    let app = alone::build_router(state, None);
    let ask = |req: Request<Body>| {
        let app = app.clone();
        async move {
            let r = app.oneshot(req).await.unwrap();
            let status = r.status().as_u16();
            let b = axum::body::to_bytes(r.into_body(), 1 << 22).await.unwrap();
            (status, serde_json::from_slice::<Value>(&b).unwrap_or(Value::Null))
        }
    };
    let get = |p: &str| ask(Request::get(p).body(Body::empty()).unwrap());
    let post = |p: &str, v: Value| ask(Request::post(p).header("Content-Type", "application/json").body(Body::from(v.to_string())).unwrap());
    for p in ["/", "/chat", "/settings", "/assets/app.js", "/assets/studio.js", "/health", "/v1/models", "/v1/cortiq/requests"] {
        assert_eq!(get(p).await.0, 200, "{p}");
    }
    let (_, v) = get("/v1/cortiq/overview").await;
    assert_eq!((&v["capabilities"]["chat"], &v["model"]["id"], &v["tuning"]), (&json!(false), &json!("Tiny"), &Value::Null));
    let (_, v) = get("/v1/cortiq/settings").await;
    assert_eq!(v["alone"], true);
    let (_, v) = get("/v1/cortiq/media").await;
    assert_eq!((&v["makers"], &v["kept"]), (&json!([]), &json!(false)));
    assert!(v["resources"].is_object(), "media response must include resources snapshot: {v}");
    // Files are installed from this computer; who asks here is unknown.
    let (_, v) = get("/v1/cortiq/media/shelf").await;
    assert_eq!((&v["refused"], &v["folder"], &v["files"][0]["state"]), (&json!("remote"), &Value::Null, &json!("absent")), "{v}");
    assert!(v["resources"].is_object(), "shelf response must include resources snapshot: {v}");
    assert!(v["files"][0]["memory"].is_object(), "shelf items must include memory spec: {v}");
    let file = v["files"][0]["file"].as_str().unwrap();
    assert_eq!(post(&format!("/v1/cortiq/media/shelf/{file}/install"), json!({})).await.0, 403);
    assert_eq!(post(&format!("/v1/cortiq/media/shelf/{file}/remove"), json!({})).await.0, 403);
    // What a chat program or the page of a chat model would ask for.
    let (status, v) = post("/v1/chat/completions", json!({"messages": []})).await;
    assert_eq!(status, 404);
    assert!(v["error"]["message"].as_str().unwrap().contains("generator"), "{v}");
    assert_eq!(get("/v1/cortiq/tuning").await.0, 404);
    assert_eq!(post("/v1/cortiq/media/jobs", json!({"maker": "none.cmf", "prompt": "a cat"})).await.0, 404);
    assert_eq!(get("/v1/cortiq/media/jobs/0123456789abcdef0123456789abcdef").await.0, 404);
}

#[test]
fn static_js_has_no_duplicate_function_declarations() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("static");
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("js") {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        let mut seen: std::collections::HashMap<(usize, String), Vec<usize>> = std::collections::HashMap::new();
        for (idx, line) in src.lines().enumerate() {
            let trimmed = line.trim_start();
            let indent = line.len() - trimmed.len();
            let rest = trimmed.strip_prefix("async function ").or_else(|| trimmed.strip_prefix("function "));
            let Some(rest) = rest else { continue };
            let name: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$').collect();
            if !name.is_empty() {
                seen.entry((indent, name)).or_default().push(idx + 1);
            }
        }
        for ((indent, name), lines) in seen {
            assert!(
                lines.len() == 1,
                "{}: duplicate function `{name}` at indent {indent} on lines {lines:?}",
                path.file_name().unwrap().to_string_lossy()
            );
        }
    }
}
