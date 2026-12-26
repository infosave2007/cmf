//! Pictures, 3-D objects, speech, music, video and recordings in words in
//! the chat of `cortiq serve`.
//!
//! The generator files lie beside the chat model or where `--media` says.
//! Only their headers are read until something is asked of them; then a
//! `cortiq` process of its own does it ([`jobs`]), one at a time, and leaves
//! the files the page shows. A generator file can be served by itself too
//! ([`alone`]).
//!
//! * `GET /v1/cortiq/media`: what there is and what may be asked of it;
//! * `POST /v1/cortiq/media/jobs`: ask for something;
//! * `GET /v1/cortiq/media/jobs/{id}`, `POST …/cancel`;
//! * `GET /v1/cortiq/media/files/{id}/{name}`: a file of a result;
//! * `/v1/cortiq/media/shelf`: files to install with a click ([`shelf`]).

pub mod alone;
pub mod jobs;
pub mod makers;
pub mod resources;
pub mod shelf;
pub mod splat;

use crate::settings::{foreign, refuse};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path as Of, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use jobs::{Jobs, Tools};
use makers::{Kind, Order, Recipe};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use shelf::Shelf;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

/// Files a person gave a job: named so, they are not part of its result.
const GIVEN: &str = "given-";
/// The largest request: a few pictures, or a recording of an hour and a half.
const BODY: usize = 256 << 20;

/// Where generators are looked for and how they are run.
#[derive(Debug, Clone, Default)]
pub struct Config {
    /// The model that is served; its folder is looked through.
    pub model: PathBuf,
    /// `--media`: more files and folders.
    pub more: Vec<PathBuf>,
    /// The results' folder.
    pub dir: PathBuf,
    /// The results are kept for good, not for a week.
    pub keep: bool,
    pub tools: Tools,
    /// Files are installed for other computers too (`--allow-settings`).
    pub open: bool,
    /// Where the files of the shelf come from; none: the Hub.
    pub hub: Option<String>,
}

/// A generator file.
#[derive(Debug, Clone)]
pub struct Maker {
    pub path: PathBuf,
    pub file: String,
    pub bytes: u64,
    pub recipes: Vec<Recipe>,
}

impl Maker {
    pub fn kinds(&self) -> impl Iterator<Item = Kind> + '_ {
        self.recipes.iter().map(|r| r.kind)
    }
}

/// The side of the server that makes things; `Default` makes nothing.
#[derive(Default)]
pub struct Studio {
    inner: Option<Inner>,
}

struct Inner {
    config: Config,
    jobs: Arc<Jobs>,
    shelf: Arc<Shelf>,
}

impl Studio {
    pub fn new(config: Config) -> Self {
        let jobs = Jobs::new(config.dir.clone(), config.tools.clone());
        if !config.keep {
            let old = jobs.clone();
            std::thread::spawn(move || old.tidy(Duration::from_secs(7 * 24 * 3600)));
        }
        // Beside the model, or in the first folder of `--media` that takes files.
        let whole = |d: PathBuf| std::path::absolute(&d).unwrap_or(d);
        let beside = whole(folder_of(&config.model).unwrap_or_else(|| ".".into()));
        let folder = std::iter::once(beside.clone()).chain(config.more.iter().cloned().map(whole)).find(|d| shelf::writable(d)).unwrap_or(beside);
        let shelf = Shelf::new(config.hub.clone(), folder, config.dir.clone());
        Self { inner: Some(Inner { config, jobs, shelf }) }
    }

    /// End the job that runs: the server closes.
    pub fn close(&self) {
        if let Some(i) = &self.inner {
            i.jobs.close();
        }
    }

    /// How its commands are started.
    pub fn tools(&self) -> Option<&Tools> {
        self.inner.as_ref().map(|i| &i.config.tools)
    }

    pub fn shelf(&self) -> Option<&Arc<Shelf>> {
        self.inner.as_ref().map(|i| &i.shelf)
    }

    /// The file that is served.
    fn model(&self) -> Option<&Path> {
        self.inner.as_ref().map(|i| i.config.model.as_path())
    }

    /// A job that runs or waits needs this generator file.
    fn busy(&self, maker: &str) -> bool {
        self.inner.as_ref().is_some_and(|i| i.jobs.uses(maker))
    }

    /// Other computers may install files too.
    fn open(&self) -> bool {
        self.inner.as_ref().is_some_and(|i| i.config.open)
    }

    pub fn running(&self) -> usize {
        self.inner.as_ref().map_or(0, |i| i.jobs.running())
    }

    /// The generators there are now: a file downloaded meanwhile counts.
    pub fn makers(&self) -> Vec<Maker> {
        let Some(i) = &self.inner else { return Vec::new() };
        let mut files = Vec::new();
        for p in folder_of(&i.config.model).into_iter().chain(i.config.more.iter().cloned()) {
            if p.is_dir() {
                files.extend(std::fs::read_dir(&p).into_iter().flatten().flatten().map(|e| e.path()));
            } else {
                files.push(p);
            }
        }
        files.retain(|p| p.extension().is_some_and(|x| x == "cmf"));
        // One entry a name: a request names a file, not a path.
        let mut seen = BTreeMap::new();
        for path in files {
            let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            seen.entry(name.to_lowercase()).or_insert((name, path));
        }
        seen.into_values()
            .filter_map(|(file, path)| {
                let recipes = recipes_of(&path);
                (!recipes.is_empty()).then(|| Maker { bytes: std::fs::metadata(&path).map_or(0, |m| m.len()), path, file, recipes })
            })
            .collect()
    }
}

/// The folder a model lies in.
fn folder_of(model: &Path) -> Option<PathBuf> {
    match model.parent() {
        Some(d) if !d.as_os_str().is_empty() => Some(d.into()),
        Some(_) => Some(".".into()),
        None => None,
    }
}

/// What a file makes. A header is read once, however often the page asks:
/// opening a large file's takes a while.
pub fn recipes_of(path: &Path) -> Vec<Recipe> {
    type Seen = HashMap<(PathBuf, u64, Option<SystemTime>), Vec<Recipe>>;
    static SEEN: Mutex<Option<Seen>> = Mutex::new(None);
    let Ok(meta) = std::fs::metadata(path) else { return Vec::new() };
    let key = (path.to_path_buf(), meta.len(), meta.modified().ok());
    if let Some(known) = SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().get(&key) {
        return known.clone();
    }
    let found = cortiq_core::CmfModel::open(path).map(|m| makers::recipes(&m)).unwrap_or_default();
    SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(key, found.clone());
    found
}

/// The addresses; they answer beside any other state of the server.
pub fn routes<S: Clone + Send + Sync + 'static>(studio: Arc<Studio>) -> Router<S> {
    Router::new()
        .route("/v1/cortiq/media", get(list))
        .route("/v1/cortiq/media/jobs", post(start).layer(DefaultBodyLimit::max(BODY)))
        .route("/v1/cortiq/media/jobs/{id}", get(look))
        .route("/v1/cortiq/media/jobs/{id}/cancel", post(cancel))
        .route("/v1/cortiq/media/files/{id}/{name}", get(file))
        .merge(shelf::routes())
        .with_state(studio)
}

/// What there is to make things with.
fn describe(studio: &Studio) -> Value {
    let makers: Vec<Value> = studio
        .makers()
        .iter()
        .flat_map(|m| {
            m.recipes.iter().map(|r| {
                let mut v = json!(r);
                v["file"] = json!(m.file);
                v["name"] = json!(crate::model_id_of(&m.file));
                v["bytes"] = json!(m.bytes);
                v["memory"] = json!(resources::estimate_spec(r.kind, m.bytes));
                v
            })
        })
        .collect();
    let mut v = json!({"makers": makers, "running": studio.running(), "resources": resources::snapshot()});
    if let Some(i) = &studio.inner {
        v["player"] = json!(i.jobs.has_ffmpeg());
        v["kept"] = json!(i.config.keep);
        v["installing"] = json!(i.shelf.running());
    }
    v
}

async fn list(State(st): State<Arc<Studio>>) -> Json<Value> {
    Json(tokio::task::spawn_blocking(move || describe(&st)).await.unwrap_or_default())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ask {
    /// The generator's file name.
    maker: String,
    /// Which of its abilities, when it has several.
    #[serde(default)]
    kind: Option<Kind>,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    options: Map<String, Value>,
    #[serde(default)]
    images: Vec<Given>,
    #[serde(default)]
    audio: Option<Given>,
}

/// A picture or a recording: its bytes, or a file of an earlier result.
#[derive(Deserialize)]
#[serde(untagged)]
enum Given {
    Made { job: String, file: String },
    /// A `data:` URL.
    Data(String),
}

impl Given {
    /// Put it into the job's folder, with the name its content deserves.
    fn put(&self, jobs: &Jobs, dir: &Path, name: &str, audio: bool) -> Result<PathBuf, String> {
        let what = if audio { "audio" } else { "image" };
        let bytes = match self {
            Self::Made { job, file } => {
                let (path, _) = jobs.file(job, file).ok_or_else(|| format!("{what}: no {file} in that result"))?;
                std::fs::read(path).map_err(|e| format!("{what}: {e}"))?
            }
            Self::Data(url) => {
                let data = url.strip_prefix("data:").and_then(|u| u.split_once(";base64,")).ok_or_else(|| format!("{what}: a data: URL in base64"))?.1;
                base64::engine::general_purpose::STANDARD.decode(data.trim()).map_err(|e| format!("{what}: {e}"))?
            }
        };
        let kind = match bytes.as_slice() {
            [0x89, b'P', b'N', b'G', ..] if !audio => "png",
            [0xff, 0xd8, 0xff, ..] if !audio => "jpg",
            [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] if !audio => "webp",
            [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'A', b'V', b'E', ..] if audio => "wav",
            _ if audio => return Err("audio: a WAV recording".into()),
            _ => return Err("image: a PNG, JPEG or WebP picture".into()),
        };
        let path = dir.join(format!("{GIVEN}{name}.{kind}"));
        std::fs::write(&path, bytes).map_err(|e| format!("{what}: {e}"))?;
        Ok(path)
    }
}

/// `POST /v1/cortiq/media/jobs`: 202 with the job, waiting or running.
async fn start(State(st): State<Arc<Studio>>, headers: HeaderMap, Json(ask): Json<Ask>) -> Response {
    if foreign(&headers) {
        return refuse(StatusCode::FORBIDDEN, "a page of another site may not start jobs here");
    }
    match tokio::task::spawn_blocking(move || begin(&st, &ask)).await {
        Ok(Ok(report)) => (StatusCode::ACCEPTED, Json(report)).into_response(),
        Ok(Err((status, e))) => refuse(status, &e),
        Err(e) => refuse(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

fn begin(st: &Studio, ask: &Ask) -> Result<jobs::Report, (StatusCode, String)> {
    let bad = |e: String| (StatusCode::BAD_REQUEST, e);
    let nothing = || (StatusCode::NOT_FOUND, format!("no generator {} here", ask.maker));
    let i = st.inner.as_ref().ok_or_else(nothing)?;
    let maker = st.makers().into_iter().find(|m| m.file == ask.maker || crate::model_id_of(&m.file) == ask.maker).ok_or_else(nothing)?;
    let recipe = maker.recipes.iter().find(|r| ask.kind.is_none_or(|k| k == r.kind)).ok_or_else(nothing)?;
    let (id, dir) = i.jobs.folder().map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("the results' folder: {e}")))?;
    // The command runs from the server's folder; what it is told holds anywhere.
    let whole = |p: PathBuf| std::path::absolute(&p).unwrap_or(p);
    let dir = whole(dir);
    let make = || {
        let mut order = Order { prompt: ask.prompt.clone(), options: ask.options.clone(), ..Order::default() };
        for (n, g) in ask.images.iter().enumerate() {
            order.images.push(g.put(&i.jobs, &dir, &(n + 1).to_string(), false)?);
        }
        order.audio = ask.audio.as_ref().map(|g| g.put(&i.jobs, &dir, "voice", true)).transpose()?;
        recipe.work(&whole(maker.path.clone()), &order, &dir)
    };
    let done = make().map_err(bad).and_then(|work| {
        i.jobs.add(id, dir.clone(), maker.file.clone(), recipe.kind, work).map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e))
    });
    if done.is_err() {
        let _ = std::fs::remove_dir_all(&dir);
    }
    done
}

async fn look(State(st): State<Arc<Studio>>, Of(id): Of<String>) -> Response {
    match st.inner.as_ref().and_then(|i| i.jobs.look(&id)) {
        Some((report, ahead)) => {
            let mut v = json!(report);
            v["ahead"] = json!(ahead);
            Json(v).into_response()
        }
        None => refuse(StatusCode::NOT_FOUND, "no such job: its files may have been removed"),
    }
}

async fn cancel(State(st): State<Arc<Studio>>, headers: HeaderMap, Of(id): Of<String>) -> Response {
    if foreign(&headers) {
        return refuse(StatusCode::FORBIDDEN, "a page of another site may not stop jobs here");
    }
    match st.inner.as_ref().and_then(|i| i.jobs.cancel(&id)) {
        Some(report) => {
            let mut v = json!(report);
            v["cancelled"] = json!(id);
            Json(v).into_response()
        }
        None => refuse(StatusCode::NOT_FOUND, "no such job"),
    }
}

/// `bytes=a-b`, `bytes=a-` or `bytes=-n` within `len`; Err: past the end.
/// A player asks for a part at a time, and Safari plays nothing without it.
fn part(range: &str, len: u64) -> Option<Result<(u64, u64), ()>> {
    let (a, b) = range.strip_prefix("bytes=")?.split_once('-')?;
    let (from, to) = match (a.parse::<u64>(), b.parse::<u64>()) {
        (Ok(a), Ok(b)) if a <= b => (a, b.min(len.saturating_sub(1))),
        (Ok(a), Err(_)) if b.is_empty() => (a, len.saturating_sub(1)),
        (Err(_), Ok(n)) if a.is_empty() && n > 0 => (len.saturating_sub(n), len.saturating_sub(1)),
        _ => return None,
    };
    Some(if from < len { Ok((from, to)) } else { Err(()) })
}

async fn file(State(st): State<Arc<Studio>>, headers: HeaderMap, Of((id, name)): Of<(String, String)>) -> Response {
    use tokio::io::{AsyncReadExt, AsyncSeekExt};
    let gone = || refuse(StatusCode::NOT_FOUND, "no such file: it may have been removed");
    let Some((path, out)) = st.inner.as_ref().and_then(|i| i.jobs.file(&id, &name)) else { return gone() };
    let Ok(mut f) = tokio::fs::File::open(&path).await else { return gone() };
    let Ok(len) = f.metadata().await.map(|m| m.len()) else { return gone() };
    let asked = headers.get(header::RANGE).and_then(|v| v.to_str().ok()).and_then(|r| part(r, len));
    let (from, to, status) = match asked {
        Some(Err(())) => return (StatusCode::RANGE_NOT_SATISFIABLE, [(header::CONTENT_RANGE, format!("bytes */{len}"))]).into_response(),
        Some(Ok((a, b))) => (a, b + 1, StatusCode::PARTIAL_CONTENT),
        None => (0, len, StatusCode::OK),
    };
    if from > 0 && f.seek(std::io::SeekFrom::Start(from)).await.is_err() {
        return gone();
    }
    let body = Body::from_stream(futures::stream::unfold((f, to - from), |(mut f, left)| async move {
        if left == 0 {
            return None;
        }
        let mut buf = vec![0u8; left.min(256 << 10) as usize];
        match f.read(&mut buf).await {
            Ok(0) => None,
            Ok(n) => {
                buf.truncate(n);
                Some((Ok::<_, std::io::Error>(buf), (f, left - n as u64)))
            }
            Err(e) => Some((Err(e), (f, 0))),
        }
    }));
    let mut r = (status, body).into_response();
    let h = r.headers_mut();
    let mut put = |k, v: String| {
        if let Ok(v) = v.parse() {
            h.insert(k, v);
        }
    };
    put(header::CONTENT_TYPE, out.kind);
    put(header::CONTENT_LENGTH, (to - from).to_string());
    put(header::ACCEPT_RANGES, "bytes".into());
    // A result never changes; the browser keeps it for as long as it likes.
    put(header::CACHE_CONTROL, "private, max-age=31536000, immutable".into());
    put(header::X_CONTENT_TYPE_OPTIONS, "nosniff".into());
    if status == StatusCode::PARTIAL_CONTENT {
        put(header::CONTENT_RANGE, format!("bytes {from}-{}/{len}", to - 1));
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_of_a_file_stays_within_it() {
        for (range, want) in [
            ("bytes=0-", Some(Ok((0, 99)))),
            ("bytes=0-1", Some(Ok((0, 1)))),
            ("bytes=90-200", Some(Ok((90, 99)))),
            ("bytes=-10", Some(Ok((90, 99)))),
            ("bytes=-500", Some(Ok((0, 99)))),
            ("bytes=100-", Some(Err(()))),
            ("bytes=5-2", None),
            ("bytes=a-b", None),
            ("items=0-1", None),
        ] {
            assert_eq!(part(range, 100), want, "{range}");
        }
        assert_eq!(part("bytes=0-", 0), Some(Err(())));
    }

    #[test]
    fn only_pictures_and_recordings_are_taken() {
        let dir = tempfile::tempdir().unwrap();
        let jobs = Jobs::new(dir.path().into(), Tools::default());
        let data = |b: &[u8]| Given::Data(format!("data:x/y;base64,{}", base64::engine::general_purpose::STANDARD.encode(b)));
        let png = data(b"\x89PNG\r\n\x1a\n");
        assert!(png.put(&jobs, dir.path(), "1", false).unwrap().ends_with("given-1.png"));
        assert!(png.put(&jobs, dir.path(), "1", true).is_err());
        assert!(data(b"RIFF\0\0\0\0WAVEfmt ").put(&jobs, dir.path(), "voice", true).unwrap().ends_with("given-voice.wav"));
        assert!(data(b"#!/bin/sh").put(&jobs, dir.path(), "1", false).is_err());
        assert!(Given::Data("/etc/passwd".into()).put(&jobs, dir.path(), "1", false).is_err());
        assert!(Given::Made { job: "..".into(), file: "x".into() }.put(&jobs, dir.path(), "1", false).is_err());
    }
}
