//! The web interface: one page with six views (overview, chat, model test,
//! settings, API monitor, connection) in English, Russian and Chinese. Everything is in the
//! binary; the page loads nothing from other hosts.

use crate::AppState;
use axum::http::header;
use axum::response::{Html, IntoResponse, Response};
use axum::{Json, Router, extract::State, routing::get};
use std::sync::Arc;

/// The addresses of the page; the view is picked from the path in the browser.
pub const PAGES: [&str; 7] = ["/", "/dashboard", "/chat", "/test", "/settings", "/api-monitor", "/connect"];

const INDEX: &str = include_str!("../static/index.html");
const CSS: &str = include_str!("../static/app.css");
const JS: &str = include_str!("../static/app.js");
const LIVE_JS: &str = include_str!("../static/live.js");
const LIVE_CAPTURE_JS: &str = include_str!("../static/live-capture.js");
const TEST_JS: &str = include_str!("../static/test.js");
const SETTINGS_JS: &str = include_str!("../static/settings.js");
const TUNING_JS: &str = include_str!("../static/tuning.js");
const STUDIO_JS: &str = include_str!("../static/studio.js");
const VIEWERS_JS: &str = include_str!("../static/viewers.js");
const CUTOUT_JS: &str = include_str!("../static/cutout.js");
const I18N: &str = include_str!("../static/i18n.json");
const ICON: &str = include_str!("../static/icon.svg");

pub fn is_page(path: &str) -> bool {
    PAGES.contains(&path)
}

/// Register the page, its files and the data it reads.
pub fn routes() -> Router<Arc<AppState>> {
    page_routes().route("/v1/cortiq/overview", get(overview)).route("/v1/cortiq/requests", get(requests))
}

/// The page and its files: the same for a chat model and for a generator.
pub(crate) fn page_routes<S: Clone + Send + Sync + 'static>() -> Router<S> {
    let mut r = Router::new();
    for p in PAGES {
        r = r.route(p, get(|| async { page() }));
    }
    r.route("/assets/app.css", get(|| async { file("text/css; charset=utf-8", CSS) }))
        .route("/assets/app.js", get(|| async { file("text/javascript; charset=utf-8", JS) }))
        .route("/assets/live.js", get(|| async { file("text/javascript; charset=utf-8", LIVE_JS) }))
        .route("/assets/live-capture.js", get(|| async { file("text/javascript; charset=utf-8", LIVE_CAPTURE_JS) }))
        .route("/assets/test.js", get(|| async { file("text/javascript; charset=utf-8", TEST_JS) }))
        .route("/assets/settings.js", get(|| async { file("text/javascript; charset=utf-8", SETTINGS_JS) }))
        .route("/assets/tuning.js", get(|| async { file("text/javascript; charset=utf-8", TUNING_JS) }))
        .route("/assets/studio.js", get(|| async { file("text/javascript; charset=utf-8", STUDIO_JS) }))
        .route("/assets/viewers.js", get(|| async { file("text/javascript; charset=utf-8", VIEWERS_JS) }))
        .route("/assets/cutout.js", get(|| async { file("text/javascript; charset=utf-8", CUTOUT_JS) }))
        .route("/assets/i18n.json", get(|| async { file("application/json; charset=utf-8", I18N) }))
        .route("/assets/icon.svg", get(|| async { file("image/svg+xml", ICON) }))
        .route("/favicon.ico", get(|| async { file("image/svg+xml", ICON) }))
}

/// The page talks to this server only; the model's text is never a script.
const POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; \
                      media-src 'self' blob:; connect-src 'self'; base-uri 'none'; form-action 'none'";

fn page() -> Response {
    ([(header::CACHE_CONTROL, "no-cache"), (header::CONTENT_SECURITY_POLICY, POLICY)], Html(INDEX)).into_response()
}

fn file(kind: &'static str, body: &'static str) -> Response {
    ([(header::CONTENT_TYPE, kind), (header::CACHE_CONTROL, "no-cache")], body).into_response()
}

/// What the overview shows. Unlike `/v1/cortiq/status` it never waits for a
/// running generation.
async fn overview(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let status = state.runtime.status().await;
    let arch = state.runtime.model().arch();
    let i = &state.info;
    let mut v = serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "model": {
            "id": state.model_id(),
            "file": std::path::Path::new(&status.model_path).file_name().map(|n| n.to_string_lossy().into_owned()),
            "architecture": arch.arch_name,
            "layers": arch.num_layers,
            "params": state.runtime.model().total_param_count(),
            "weights": weights(state.runtime.model()),
            "skills": state.runtime.model().header.skills.iter().map(|s| s.name.clone().unwrap_or_else(|| s.id.clone())).collect::<Vec<_>>(),
        },
        "connection": i.connection(&state),
        "capabilities": crate::capabilities(&state),
        "slots": {"total": state.slots.n_slots(), "busy": state.slots.busy()},
        "device": crate::device(&state, &status),
        "performance": status.performance,
        "active_task": status.active_task,
        "monitor": {"running": state.monitor.running()},
        "tuning": state.settings.desk.brief(),
    });
    if let Some(r) = &state.routing {
        v["routable_skills"] = serde_json::json!(r.routable_skills());
    }
    Json(v)
}

/// The formats the weights are stored in, by their share of the bytes; the
/// ones under 1 % are left out. The header's `quant_type` names only the
/// conversion's base format.
pub(crate) fn weights(model: &cortiq_core::CmfModel) -> serde_json::Value {
    let mut bytes = std::collections::BTreeMap::<&str, u64>::new();
    for t in &model.tensors {
        *bytes.entry(t.dtype.name()).or_default() += t.nbytes;
    }
    let total = bytes.values().sum::<u64>().max(1) as f64;
    let mut list: Vec<(&str, f64)> = bytes.into_iter().map(|(k, n)| (k, n as f64 / total)).filter(|x| x.1 >= 0.01).collect();
    list.sort_by(|a, b| b.1.total_cmp(&a.1));
    list.iter().map(|(k, share)| serde_json::json!({"format": k, "share": share})).collect()
}

/// The API monitor's data: how the last requests went, without their texts.
async fn requests(State(state): State<Arc<AppState>>) -> Json<crate::monitor::Snapshot> {
    Json(state.monitor.snapshot())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    fn texts() -> BTreeMap<String, BTreeMap<String, String>> {
        serde_json::from_str(I18N).expect("i18n.json is {language: {key: text}}")
    }

    /// `{name}` places of a text.
    fn places(s: &str) -> BTreeSet<String> {
        s.split('{').skip(1).filter_map(|p| p.split_once('}').map(|(n, _)| n.to_string())).collect()
    }

    #[test]
    fn every_language_has_every_text() {
        let t = texts();
        assert_eq!(t.keys().map(String::as_str).collect::<Vec<_>>(), ["en", "ru", "zh"]);
        let en = &t["en"];
        for (lang, map) in &t {
            let (a, b): (BTreeSet<_>, BTreeSet<_>) = (en.keys().collect(), map.keys().collect());
            assert_eq!(a, b, "keys of {lang}");
            for (k, v) in map {
                assert!(!v.trim().is_empty(), "{lang}.{k} is empty");
                assert_eq!(places(v), places(&en[k]), "places of {lang}.{k}");
            }
        }
    }

    /// Texts named in the page and the script exist, and none is left over.
    #[test]
    fn the_page_and_the_texts_agree() {
        let en = texts().remove("en").unwrap();
        let mut used = BTreeSet::new();
        // data-t="key", data-t-title="key", data-t-placeholder="key", data-t-label="key"
        for attr in ["data-t=\"", "data-t-title=\"", "data-t-placeholder=\"", "data-t-label=\""] {
            used.extend(INDEX.split(attr).skip(1).map(|p| p.split('"').next().unwrap().to_string()));
        }
        // Script keys are written whole, in quotes, and have a dot.
        let js = [JS, LIVE_JS, TEST_JS, SETTINGS_JS, TUNING_JS, STUDIO_JS, VIEWERS_JS, CUTOUT_JS].concat();
        for part in js.split(['"', '\'', '`']) {
            if en.contains_key(part) {
                used.insert(part.to_string());
            }
        }
        for call in js.split(" t(\"").chain(js.split("(t(\"")).chain(js.split("[t(\"")) {
            let k = call.split('"').next().unwrap();
            if k.contains('.') && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.') {
                assert!(en.contains_key(k), "the script names a missing text {k:?}");
            }
        }
        for k in &used {
            assert!(en.contains_key(k), "the page names a missing text {k:?}");
        }
        let left: Vec<_> = en.keys().filter(|k| !used.contains(*k)).collect();
        assert!(left.is_empty(), "texts nothing uses: {left:?}");
    }

    #[test]
    fn the_page_loads_nothing_from_other_hosts() {
        for (name, s) in [("index.html", INDEX), ("app.css", CSS)] {
            assert!(!s.contains("http://") && !s.contains("https://"), "{name} names another host");
        }
    }
}
