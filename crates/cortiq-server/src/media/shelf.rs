//! The shelf: files of ours a person installs with a click. The server
//! fetches them itself into the folder of the model, one at a time, so that
//! nobody needs a terminal or a program of the Hub.
//!
//! What has come lies in `NAME.SUM.part`, always whole from the beginning:
//! a stop, a lost connection or a new start of the server goes on from its
//! end. The file gets its name when its SHA-256 is the one the Hub gives.
//!
//! * `GET /v1/cortiq/media/shelf`: the files, how far each is, the disk;
//! * `POST /v1/cortiq/media/shelf/{file}/install`, `…/stop`, `…/discard`,
//!   `…/remove`: the last deletes an installed file.
//!
//! Only names of [`WARES`] are taken: a request cannot name an address.

use super::Studio;
use super::makers::Kind;
use crate::settings::{Peer, forbidden, refuse, stranger};
use axum::extract::{Path as Of, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Where the files are, unless `HF_ENDPOINT` names a mirror.
pub const HUB: &str = "https://huggingface.co";
/// One request's share, how many go at once and how far they run ahead of
/// what is written: the memory a download takes, and the most that has to
/// come again when the server is killed.
const PIECE: u64 = 4 << 20;
const LINES: usize = 6;
const AHEAD: u64 = 16 * PIECE;
/// Left free on the disk.
const SPARE: u64 = 512 << 20;
/// The names of the downloads that go on after a new start.
const WANTED: &str = "wanted.json";

/// A file that can be installed.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Ware {
    pub kind: Kind,
    pub name: &'static str,
    pub repo: &'static str,
    pub file: &'static str,
    /// Its size when this was written; the Hub's own counts.
    pub bytes: u64,
}

const fn ware(kind: Kind, name: &'static str, repo: &'static str, file: &'static str, bytes: u64) -> Ware {
    Ware { kind, name, repo, file, bytes }
}

pub const WARES: [Ware; 9] = [
    ware(Kind::Picture, "Lumina-Image 2.0", "infosave/Lumina-Image-2.0cmf", "lumina-q4tp.cmf", 3_268_006_509),
    ware(Kind::Picture, "Z-Image-Turbo", "infosave/Z-Image-Turbo-cmf", "z-image-turbo.cmf", 10_460_218_302),
    ware(Kind::Model3d, "FLiTo", "infosave/FLiTo-cmf", "FLiTo-1step-f16.cmf", 2_503_917_056),
    ware(Kind::Speech, "Qwen3-TTS 0.6B", "infosave/qwen3-tts-12hz-0.6b-customvoice-cmf", "qwen3-tts-12hz-0.6b-customvoice-q8_2f.cmf", 1_545_996_457),
    ware(Kind::Speech, "OmniVoice", "infosave/OmniVoice-cmf", "omnivoice-q8_2f.cmf", 1_173_250_290),
    ware(Kind::Transcript, "GigaAM v4", "infosave/GigaAM-v4-cmf", "GigaAM-v4-rnnt-q8_2f.cmf", 260_249_088),
    ware(Kind::Upscale, "Kandinsky-ImageSR 2.0", "infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf", "Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf", 2_337_284_096),
    ware(Kind::Music, "MiniMax-Music 3", "infosave/MiniMax-Music-3-cmf", "minimax-music3-q4tp.cmf", 5_964_483_710),
    ware(Kind::Video, "MiniMax-H3 Tiny", "infosave/MiniMax-H3-Tiny-FewStep-cmf", "h3tiny-17b-fewstep-clipproj4b-q4tp.cmf", 12_995_518_035),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    Waiting,
    /// Bytes come.
    Running,
    /// What is on the disk is read again.
    Checking,
    /// Stopped by a person; what has come stays.
    Stopped,
    Failed,
}

/// Why it failed: the page has a sentence for each.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "code", rename_all = "lowercase")]
pub enum Fault {
    /// Not enough room on the disk.
    Space { need: u64, free: u64 },
    /// The network, after a few minutes of trying.
    Net { text: String },
    /// The Hub does not give the file.
    Gone { text: String },
    /// The folder.
    Write { text: String },
    /// The bytes are not the file's.
    Sum,
    /// Not removed: a job needs it.
    Busy,
}

enum End {
    Stopped,
    Fault(Fault),
}

impl From<Fault> for End {
    fn from(f: Fault) -> Self {
        Self::Fault(f)
    }
}

fn disk(e: std::io::Error) -> Fault {
    Fault::Write { text: e.to_string() }
}

/// One press of the button.
struct Run {
    /// Bytes that have come, those not written yet too.
    at: AtomicU64,
    bytes: AtomicU64,
    stop: AtomicBool,
    /// The connection is lost; it is tried again.
    lost: AtomicBool,
}

struct Entry {
    stage: Stage,
    fault: Option<Fault>,
    run: Arc<Run>,
}

#[derive(Default)]
struct Line {
    entries: HashMap<&'static str, Entry>,
    waiting: VecDeque<&'static Ware>,
    worker: bool,
}

/// What the Hub says of a file.
struct Lot {
    url: String,
    /// Where the bytes are; the address is good for an hour or so.
    direct: Mutex<Option<String>>,
    size: u64,
    sum: String,
}

pub struct Shelf {
    hub: String,
    wares: &'static [Ware],
    /// The files go here.
    pub folder: PathBuf,
    /// The names of the downloads to go on with are kept here.
    notes: PathBuf,
    /// How long the network may be silent.
    patience: Duration,
    line: Mutex<Line>,
    agent: ureq::Agent,
}

fn hold<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes a user may still write into the folder.
#[cfg(unix)]
fn free(dir: &Path) -> Option<u64> {
    let path = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(dir.as_os_str())).ok()?;
    let mut s = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
    // SAFETY: a path that ends with a zero, and room for the answer.
    let s = unsafe { (libc::statvfs(path.as_ptr(), s.as_mut_ptr()) == 0).then(|| s.assume_init()) }?;
    #[allow(clippy::unnecessary_cast)] // the widths differ from system to system
    Some(s.f_bavail as u64 * s.f_frsize as u64)
}

#[cfg(windows)]
fn free(dir: &Path) -> Option<u64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(dir: *const u16, mine: *mut u64, all: *mut u64, left: *mut u64) -> i32;
    }
    let wide: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(dir.as_os_str()).chain([0]).collect();
    let mut mine = 0u64;
    // SAFETY: a path that ends with a zero, and room for the one answer asked for.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut mine, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then_some(mine)
}

#[cfg(not(any(unix, windows)))]
fn free(_: &Path) -> Option<u64> {
    None
}

/// Whether files can be put there.
pub fn writable(dir: &Path) -> bool {
    #[cfg(unix)]
    {
        let path = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(dir.as_os_str()));
        // SAFETY: a path that ends with a zero.
        dir.is_dir() && path.is_ok_and(|p| unsafe { libc::access(p.as_ptr(), libc::W_OK) } == 0)
    }
    #[cfg(not(unix))]
    dir.is_dir()
}

fn is_sum(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

impl Shelf {
    pub fn new(hub: Option<String>, folder: PathBuf, notes: PathBuf) -> Arc<Self> {
        Self::with(hub, folder, notes, &WARES, Duration::from_secs(180))
    }

    fn with(hub: Option<String>, folder: PathBuf, notes: PathBuf, wares: &'static [Ware], patience: Duration) -> Arc<Self> {
        let hub = hub.filter(|h| !h.trim().is_empty()).unwrap_or_else(|| HUB.into());
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(20))
            .timeout_read(Duration::from_secs(30))
            .user_agent(concat!("cortiq/", env!("CARGO_PKG_VERSION")))
            .try_proxy_from_env(true)
            .redirects(0)
            // Or each piece would shake hands anew.
            .max_idle_connections_per_host(LINES)
            .build();
        let me = Arc::new(Self { hub: hub.trim_end_matches('/').into(), wares, folder, notes, patience, line: Mutex::default(), agent });
        for file in me.wanted(|_| {}).into_iter().filter(|(d, _)| *d == me.folder).map(|(_, f)| f) {
            me.install(&file);
        }
        me
    }

    /// The downloads to go on with after a new start, of every folder;
    /// `change` may change the list.
    fn wanted(&self, change: impl FnOnce(&mut Vec<(PathBuf, String)>)) -> Vec<(PathBuf, String)> {
        static ONE: Mutex<()> = Mutex::new(());
        let _one = hold(&ONE);
        let path = self.notes.join(WANTED);
        let old: Vec<(PathBuf, String)> = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let mut new = old.clone();
        change(&mut new);
        if new.is_empty() && !old.is_empty() {
            let _ = std::fs::remove_file(&path);
        } else if new != old {
            let _ = std::fs::create_dir_all(&self.notes).and_then(|()| std::fs::write(&path, serde_json::to_vec(&new).unwrap_or_default()));
        }
        new
    }

    fn want(&self, file: &str, yes: bool) {
        self.wanted(|list| {
            list.retain(|(d, f)| !(*d == self.folder && f == file));
            if yes {
                list.push((self.folder.clone(), file.into()));
            }
        });
    }

    fn ware(&self, file: &str) -> Option<&'static Ware> {
        self.wares.iter().find(|w| w.file == file)
    }

    /// What has come of a file: `NAME.SUM.part`.
    fn parts(&self, file: &str) -> Vec<PathBuf> {
        let ours = |n: &str| n.strip_prefix(file).and_then(|r| r.strip_prefix('.')?.strip_suffix(".part")).is_some_and(|s| s.len() == 12 && s.bytes().all(|b| b.is_ascii_hexdigit()));
        std::fs::read_dir(&self.folder).into_iter().flatten().flatten().filter(|e| ours(&e.file_name().to_string_lossy())).map(|e| e.path()).collect()
    }

    pub fn running(&self) -> usize {
        hold(&self.line).entries.values().filter(|e| matches!(e.stage, Stage::Waiting | Stage::Running | Stage::Checking)).count()
    }

    /// Put a file into the line. What is there or on its way stays as it is;
    /// false: no such file on the shelf.
    pub fn install(self: &Arc<Self>, file: &str) -> bool {
        let Some(w) = self.ware(file) else { return false };
        if self.folder.join(file).exists() {
            self.want(file, false);
            return true;
        }
        let come = self.parts(file).iter().filter_map(|p| p.metadata().ok()).map(|m| m.len()).max().unwrap_or(0);
        // Said at once, not after the files before it.
        let fault = match writable(&self.folder) {
            false => Some(Fault::Write { text: format!("{}: no right to write there", self.folder.display()) }),
            true => self.room(w.bytes.saturating_sub(come)).err(),
        };
        let mut line = hold(&self.line);
        if line.entries.get(w.file).is_some_and(|e| matches!(e.stage, Stage::Waiting | Stage::Running | Stage::Checking)) {
            return true;
        }
        let run = Arc::new(Run { at: AtomicU64::new(come), bytes: AtomicU64::new(w.bytes), stop: AtomicBool::new(false), lost: AtomicBool::new(false) });
        let refused = fault.is_some();
        line.entries.insert(w.file, Entry { stage: if refused { Stage::Failed } else { Stage::Waiting }, fault, run });
        if refused {
            drop(line);
            self.want(file, false);
            return true;
        }
        line.waiting.push_back(w);
        if !std::mem::replace(&mut line.worker, true) {
            let me = self.clone();
            std::thread::spawn(move || me.work());
        }
        drop(line);
        self.want(file, true);
        true
    }

    fn room(&self, need: u64) -> Result<(), Fault> {
        match free(&self.folder) {
            Some(free) if free < need + SPARE => Err(Fault::Space { need: need + SPARE, free }),
            _ => Ok(()),
        }
    }

    /// Stop it; what has come stays for later.
    pub fn stop(&self, file: &str) -> bool {
        let mut line = hold(&self.line);
        let Some(e) = line.entries.get_mut(file) else { return false };
        e.run.stop.store(true, Relaxed);
        (e.stage, e.fault) = (Stage::Stopped, None);
        line.waiting.retain(|w| w.file != file);
        drop(line);
        self.want(file, false);
        true
    }

    /// Stop it and remove what has come.
    pub fn discard(&self, file: &str) -> bool {
        if self.ware(file).is_none() {
            return false;
        }
        self.stop(file);
        hold(&self.line).entries.remove(file);
        for p in self.parts(file) {
            let _ = std::fs::remove_file(p);
        }
        true
    }

    /// The files with how far they are; `have` knows those of other folders.
    pub fn list(&self, have: impl Fn(&str) -> bool) -> Vec<Value> {
        let line = hold(&self.line);
        self.wares
            .iter()
            .map(|w| {
                let mut v = json!(w);
                v["page"] = json!(format!("{}/{}", self.hub, w.repo));
                let entry = line.entries.get(w.file);
                if have(w.file) || self.folder.join(w.file).exists() {
                    v["state"] = json!("have");
                } else if let Some(e) = entry {
                    let r = &e.run;
                    v["state"] = json!(e.stage);
                    v["at"] = json!(r.at.load(Relaxed));
                    v["bytes"] = json!(r.bytes.load(Relaxed));
                    v["lost"] = json!(r.lost.load(Relaxed));
                    v["fault"] = json!(e.fault);
                } else if let Some(come) = self.parts(w.file).iter().filter_map(|p| p.metadata().ok()).map(|m| m.len()).max() {
                    v["state"] = json!(Stage::Stopped);
                    v["at"] = json!(come);
                } else {
                    v["state"] = json!("absent");
                }
                v
            })
            .collect()
    }

    /// One file after another: two at once would only share the line.
    fn work(self: Arc<Self>) {
        loop {
            let (w, run) = {
                let mut line = hold(&self.line);
                let Some(w) = line.waiting.pop_front() else {
                    line.worker = false;
                    return;
                };
                let Some(e) = line.entries.get(w.file) else { continue };
                (w, e.run.clone())
            };
            self.stage(w, &run, Stage::Running);
            let end = self.fetch(w, &run);
            let mut line = hold(&self.line);
            // A person may have stopped it and begun again meanwhile.
            let mine = line.entries.get(w.file).is_some_and(|e| Arc::ptr_eq(&e.run, &run));
            match end {
                Err(End::Fault(f)) if mine && !run.stop.load(Relaxed) => {
                    tracing::warn!("download of {} failed: {f:?}", w.file);
                    if let Some(e) = line.entries.get_mut(w.file) {
                        (e.stage, e.fault) = (Stage::Failed, Some(f));
                    }
                }
                Ok(()) if mine => {
                    line.entries.remove(w.file);
                }
                // Discarded while its last bytes came.
                Err(End::Stopped) if !line.entries.contains_key(w.file) => {
                    for p in self.parts(w.file) {
                        let _ = std::fs::remove_file(p);
                    }
                }
                _ => {}
            }
            drop(line);
            if mine {
                self.want(w.file, false);
            }
        }
    }

    fn stage(&self, w: &Ware, run: &Arc<Run>, stage: Stage) {
        if let Some(e) = hold(&self.line).entries.get_mut(w.file)
            && Arc::ptr_eq(&e.run, run)
            && !run.stop.load(Relaxed)
        {
            e.stage = stage;
        }
    }

    /// Size, sum and address of a file: the Hub gives them with the way to
    /// the bytes, and a mirror may send on to the Hub first.
    fn ask(&self, w: &Ware, run: &Run) -> Result<Lot, End> {
        let first = format!("{}/{}/resolve/main/{}", self.hub, w.repo, w.file);
        self.patient(run, &|| false, |_| {
            let mut url = first.clone();
            for _ in 0..5 {
                let r = match self.agent.head(&url).call() {
                    Ok(r) => r,
                    Err(e) => return Err(trouble(e, false)),
                };
                let number = |h: &str| r.header(h).and_then(|v| v.parse::<u64>().ok());
                let sum = r.header("x-linked-etag").or(r.header("etag")).map(|s| s.trim_start_matches("W/").trim_matches('"').to_lowercase()).filter(|s| is_sum(s));
                if let (Some(sum), Some(size)) = (sum, number("x-linked-size").or_else(|| number("content-length")).filter(|n| *n > 0)) {
                    // The same commit to the end, whatever is uploaded meanwhile.
                    let url = match r.header("x-repo-commit").filter(|c| c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit())) {
                        Some(c) => url.replacen("/resolve/main/", &format!("/resolve/{c}/"), 1),
                        None => url,
                    };
                    return Ok(Lot { url, direct: Mutex::new(None), size, sum });
                }
                match r.header("location") {
                    Some(to) => url = join(&url, to),
                    None => break,
                }
            }
            Err(Try::Never(Fault::Gone { text: "no size and SHA-256 in the answer".into() }))
        })
    }

    /// Try until it works, with pauses, while the network may come back.
    /// `f` gets whether bytes have come since: then the patience starts anew.
    fn patient<T>(&self, run: &Run, halt: &dyn Fn() -> bool, mut f: impl FnMut(&mut bool) -> Result<T, Try>) -> Result<T, End> {
        let (mut since, mut pause) = (Instant::now(), Duration::from_millis(500));
        loop {
            if run.stop.load(Relaxed) || halt() {
                return Err(End::Stopped);
            }
            let mut moved = false;
            match f(&mut moved) {
                Ok(v) => {
                    run.lost.store(false, Relaxed);
                    return Ok(v);
                }
                Err(Try::Never(f)) => return Err(f.into()),
                Err(Try::Again(text)) => {
                    if moved {
                        (since, pause) = (Instant::now(), Duration::from_millis(500));
                    } else if since.elapsed() > self.patience {
                        return Err(Fault::Net { text }.into());
                    }
                    run.lost.store(true, Relaxed);
                    let till = Instant::now() + pause.min(self.patience);
                    while Instant::now() < till && !run.stop.load(Relaxed) && !halt() {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    pause = (pause * 2).min(Duration::from_secs(15));
                }
            }
        }
    }

    /// The bytes from `from` up to `to`, however many connections it takes.
    fn piece(&self, lot: &Lot, run: &Run, halt: &dyn Fn() -> bool, from: u64, to: u64) -> Result<Vec<u8>, End> {
        let mut buf = Vec::with_capacity((to - from) as usize);
        self.patient(run, halt, |moved| {
            let known = hold(&lot.direct).clone();
            let mut url = known.clone().unwrap_or_else(|| lot.url.clone());
            let want = format!("bytes={}-{}", from + buf.len() as u64, to - 1);
            let mut hops = 0;
            let r = loop {
                let r = self.agent.get(&url).set("Range", &want).set("Accept-Encoding", "identity").call().map_err(|e| {
                    // The short-lived address may have run out; the Hub gives another.
                    *hold(&lot.direct) = None;
                    trouble(e, known.is_some() || hops > 0)
                })?;
                match r.header("location") {
                    Some(on) if (300..400).contains(&r.status()) && hops < 5 => (url, hops) = (join(&url, on), hops + 1),
                    _ => break r,
                }
            };
            if r.status() != 206 {
                return Err(Try::Never(Fault::Gone { text: format!("HTTP {} to a request for a part", r.status()) }));
            }
            if hops > 0 {
                *hold(&lot.direct) = Some(url);
            }
            let mut body = r.into_reader().take(to - from - buf.len() as u64);
            let mut some = [0u8; 64 << 10];
            loop {
                if run.stop.load(Relaxed) || halt() {
                    return Err(Try::Again("stopped".into()));
                }
                match body.read(&mut some) {
                    Ok(0) if buf.len() as u64 == to - from => return Ok(()),
                    Ok(0) => return Err(Try::Again("the connection was closed".into())),
                    Ok(n) => {
                        buf.extend_from_slice(&some[..n]);
                        run.at.fetch_add(n as u64, Relaxed);
                        run.lost.store(false, Relaxed);
                        *moved = true;
                    }
                    Err(e) => return Err(Try::Again(e.to_string())),
                }
            }
        })?;
        Ok(buf)
    }

    fn fetch(&self, w: &'static Ware, run: &Arc<Run>) -> Result<(), End> {
        let lot = self.ask(w, run)?;
        run.bytes.store(lot.size, Relaxed);
        let part = self.folder.join(format!("{}.{}.part", w.file, &lot.sum[..12]));
        // The beginning of another edition of the file is of no use.
        for old in self.parts(w.file).into_iter().filter(|p| *p != part) {
            let _ = std::fs::remove_file(old);
        }
        let mut f = OpenOptions::new().create(true).truncate(false).read(true).write(true).open(&part).map_err(disk)?;
        let mut come = f.metadata().map_err(disk)?.len();
        if come > lot.size {
            f.set_len(0).map_err(disk)?;
            come = 0;
        }
        self.room(lot.size - come)?;
        run.at.store(come, Relaxed);
        let mut sum = Sha256::new();
        if come > 0 {
            self.stage(w, run, Stage::Checking);
            read_into(&mut f, come, &mut sum, run)?;
            self.stage(w, run, Stage::Running);
        }
        let done = self.pour(&lot, run, &mut f, come, &mut sum);
        // What was on its way and is not written has to come again.
        run.at.store(f.metadata().map_or(0, |m| m.len()), Relaxed);
        done?;
        f.sync_all().map_err(disk)?;
        drop(f);
        if format!("{:x}", sum.finalize()) != lot.sum {
            let _ = std::fs::remove_file(&part);
            run.at.store(0, Relaxed);
            return Err(Fault::Sum.into());
        }
        if run.stop.load(Relaxed) {
            return Err(End::Stopped);
        }
        let whole = self.folder.join(w.file);
        // Somebody may have put it there meanwhile; theirs stays.
        if whole.exists() { std::fs::remove_file(&part) } else { std::fs::rename(&part, &whole) }.map_err(disk)?;
        tracing::info!("installed {}", whole.display());
        Ok(())
    }

    /// Get the rest of the file over several connections and write it in
    /// its order, so that what is written is whole from the beginning.
    fn pour(&self, lot: &Lot, run: &Run, f: &mut File, come: u64, sum: &mut Sha256) -> Result<(), End> {
        #[derive(Default)]
        struct Table {
            pieces: BTreeMap<u64, Vec<u8>>,
            written: u64,
            end: Option<End>,
        }
        let table = Mutex::new(Table { written: come, ..Table::default() });
        let (bell, next, halt) = (Condvar::new(), AtomicU64::new(come), AtomicBool::new(false));
        let stopped = || halt.load(Relaxed);
        let tick = Duration::from_millis(200);
        f.seek(SeekFrom::Start(come)).map_err(disk)?;
        std::thread::scope(|s| {
            for _ in 0..LINES {
                s.spawn(|| {
                    loop {
                        let from = next.fetch_add(PIECE, Relaxed);
                        if from >= lot.size {
                            return;
                        }
                        let mut t = hold(&table);
                        while from >= t.written + AHEAD && !stopped() {
                            t = bell.wait_timeout(t, tick).unwrap_or_else(|e| e.into_inner()).0;
                        }
                        drop(t);
                        let got = self.piece(lot, run, &stopped, from, (from + PIECE).min(lot.size));
                        let mut t = hold(&table);
                        match got {
                            Ok(b) => {
                                t.pieces.insert(from, b);
                            }
                            Err(e) => {
                                t.end.get_or_insert(e);
                                halt.store(true, Relaxed);
                            }
                        }
                        drop(t);
                        bell.notify_all();
                        if stopped() {
                            return;
                        }
                    }
                });
            }
            let out = loop {
                let mut t = hold(&table);
                if t.written == lot.size {
                    break Ok(());
                }
                if run.stop.load(Relaxed) {
                    break Err(End::Stopped);
                }
                let at = t.written;
                let Some(b) = t.pieces.remove(&at) else {
                    if let Some(e) = t.end.take() {
                        break Err(e);
                    }
                    drop(bell.wait_timeout(t, tick).unwrap_or_else(|e| e.into_inner()));
                    continue;
                };
                drop(t);
                if let Err(e) = f.write_all(&b) {
                    // A torn end must not stay: the rest goes on from it.
                    let _ = f.set_len(at);
                    break Err(match self.room(lot.size - at) {
                        Err(full) => full.into(),
                        Ok(()) => disk(e).into(),
                    });
                }
                sum.update(&b);
                hold(&table).written = at + b.len() as u64;
                bell.notify_all();
            };
            halt.store(true, Relaxed);
            bell.notify_all();
            out
        })
    }
}

/// Whether to try again.
enum Try {
    Again(String),
    Never(Fault),
}

/// `passing`: the address was a short-lived one, so a refusal means little.
fn trouble(e: ureq::Error, passing: bool) -> Try {
    match e {
        ureq::Error::Status(code @ (400..=428 | 430..=499), _) if !passing => Try::Never(Fault::Gone { text: format!("HTTP {code}") }),
        ureq::Error::Status(code, _) => Try::Again(format!("HTTP {code}")),
        // Its own words name the address with its signature: the kind is enough.
        ureq::Error::Transport(t) => Try::Again(t.kind().to_string()),
    }
}

/// An address of a `Location`, which may be a path of the same host.
fn join(from: &str, to: &str) -> String {
    if !to.starts_with('/') {
        return to.into();
    }
    let host = from.find("://").map_or(0, |i| i + 3);
    let end = from[host..].find('/').map_or(from.len(), |i| host + i);
    format!("{}{to}", &from[..end])
}

fn read_into(f: &mut File, len: u64, sum: &mut Sha256, run: &Run) -> Result<(), End> {
    f.seek(SeekFrom::Start(0)).map_err(disk)?;
    let (mut buf, mut left) = (vec![0u8; 1 << 20], len);
    while left > 0 {
        if run.stop.load(Relaxed) {
            return Err(End::Stopped);
        }
        let n = left.min(buf.len() as u64) as usize;
        f.read_exact(&mut buf[..n]).map_err(disk)?;
        sum.update(&buf[..n]);
        left -= n as u64;
    }
    Ok(())
}

pub fn routes() -> Router<Arc<Studio>> {
    Router::new().route("/v1/cortiq/media/shelf", get(list)).route("/v1/cortiq/media/shelf/{file}/{act}", post(act))
}

/// An installed file that may be deleted: not the one that is served, and in
/// a folder that lets it go.
fn removable(st: &Studio, shelf: &Shelf, makers: &[super::Maker], file: &str) -> Option<PathBuf> {
    let found = makers.iter().find(|m| m.file.eq_ignore_ascii_case(file)).map(|m| m.path.clone());
    let path = std::path::absolute(found.unwrap_or_else(|| shelf.folder.join(file))).ok()?;
    let real = path.canonicalize().ok()?;
    let served = st.model().and_then(|m| m.canonicalize().ok());
    (served.as_ref() != Some(&real) && path.parent().is_some_and(writable)).then_some(path)
}

/// Delete an installed file. One that is gone already is no trouble.
fn remove(st: &Studio, shelf: &Shelf, file: &str) -> Result<(), Fault> {
    let makers = st.makers();
    if !makers.iter().any(|m| m.file.eq_ignore_ascii_case(file)) && !shelf.folder.join(file).exists() {
        return Ok(());
    }
    if st.busy(file) {
        return Err(Fault::Busy);
    }
    let path = removable(st, shelf, &makers, file).ok_or_else(|| Fault::Write { text: format!("{file} is served, or its folder is read-only") })?;
    std::fs::remove_file(&path).map_err(disk)?;
    tracing::info!("removed {}", path.display());
    Ok(())
}

fn describe(st: &Studio, refused: Option<&str>) -> Value {
    let Some(shelf) = st.shelf() else { return json!({"refused": "fixed", "files": []}) };
    let makers = st.makers();
    let mut v = json!({
        "refused": refused,
        "files": shelf.list(|f| makers.iter().any(|m| m.file.eq_ignore_ascii_case(f))),
        "resources": super::resources::snapshot(),
    });
    for f in v["files"].as_array_mut().into_iter().flatten() {
        if let Some(w) = f["file"].as_str().and_then(|n| shelf.ware(n)) {
            let bytes = f["bytes"].as_u64().unwrap_or(w.bytes);
            f["memory"] = json!(super::resources::estimate_spec(w.kind, bytes));
        }
    }
    // The disk is the owner's business.
    if refused.is_none() {
        for f in v["files"].as_array_mut().into_iter().flatten() {
            if let Some(p) = f["file"].as_str().and_then(|n| removable(st, shelf, &makers, n)) {
                f["path"] = json!(p);
            }
        }
        v["folder"] = json!(shelf.folder);
        v["free"] = json!(free(&shelf.folder));
    }
    v
}

async fn list(State(st): State<Arc<Studio>>, headers: HeaderMap, peer: Peer) -> Json<Value> {
    let refused = stranger(st.open(), &headers, &peer);
    Json(tokio::task::spawn_blocking(move || describe(&st, refused)).await.unwrap_or_default())
}

/// `POST /v1/cortiq/media/shelf/{file}/{install|stop|discard|remove}`: the
/// shelf as it is after it. A file that cannot be installed is `failed`
/// there; one that cannot be removed answers 409 with the `fault`.
async fn act(State(st): State<Arc<Studio>>, headers: HeaderMap, peer: Peer, Of((file, act)): Of<(String, String)>) -> Response {
    if let Some(why) = stranger(st.open(), &headers, &peer) {
        return forbidden(why);
    }
    let done = tokio::task::spawn_blocking(move || {
        let nothing = || refuse(StatusCode::NOT_FOUND, &format!("no file {file} on the shelf"));
        let shelf = st.shelf().ok_or_else(nothing)?;
        match act.as_str() {
            "install" if shelf.install(&file) => {}
            "stop" if shelf.stop(&file) => {}
            "discard" if shelf.discard(&file) => {}
            "remove" if shelf.ware(&file).is_some() => remove(&st, shelf, &file).map_err(|f| {
                let e = json!({"message": "the file cannot be removed", "type": "invalid_request_error", "fault": f});
                (StatusCode::CONFLICT, Json(json!({"error": e}))).into_response()
            })?,
            _ => return Err(nothing()),
        }
        Ok(describe(&st, None))
    });
    match done.await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(no)) => no,
        Err(e) => refuse(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::AtomicUsize;

    /// A Hub of one file on this computer: it sends on to short-lived
    /// addresses, closes connections early and may lie about the bytes.
    struct Hub {
        url: String,
        sum: String,
        /// Bytes given away.
        sent: AtomicU64,
        /// Requests for a part that are cut in the middle.
        cuts: Mutex<usize>,
        /// The number of the address that works now.
        address: AtomicUsize,
        damaged: AtomicBool,
        /// Milliseconds between 64 KB.
        slow: AtomicU64,
    }

    const FILE: &str = "a.cmf";

    fn hub(data: Vec<u8>) -> Arc<Hub> {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let hub = Arc::new(Hub {
            url: format!("http://{}", l.local_addr().unwrap()),
            sum: format!("{:x}", Sha256::digest(&data)),
            sent: AtomicU64::new(0),
            cuts: Mutex::new(0),
            address: AtomicUsize::new(1),
            damaged: AtomicBool::new(false),
            slow: AtomicU64::new(0),
        });
        let (me, data) = (hub.clone(), Arc::new(data));
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let (me, data) = (me.clone(), data.clone());
                std::thread::spawn(move || me.talk(s, &data));
            }
        });
        hub
    }

    impl Hub {
        fn talk(&self, mut s: TcpStream, data: &[u8]) {
            let (mut head, mut b) = (Vec::new(), [0u8; 1]);
            while !head.ends_with(b"\r\n\r\n") {
                if s.read(&mut b).unwrap_or(0) == 0 {
                    return;
                }
                head.push(b[0]);
            }
            let head = String::from_utf8(head).unwrap();
            let path = head.split(' ').nth(1).unwrap().to_string();
            let end = "Content-Length: 0\r\nConnection: close\r\n\r\n";
            let now = self.address.load(Relaxed);
            if path.contains("/resolve/") {
                let known = path.starts_with("/own/a/resolve/") && path.ends_with(FILE);
                let sum = &self.sum;
                let _ = match known {
                    true => write!(s, "HTTP/1.1 302 Found\r\nX-Repo-Commit: {}\r\nX-Linked-Size: {}\r\nX-Linked-ETag: \"{sum}\"\r\nLocation: /cdn/{now}\r\n{end}", "a".repeat(40), data.len()),
                    false => write!(s, "HTTP/1.1 404 Not Found\r\n{end}"),
                };
                return;
            }
            if path != format!("/cdn/{now}") {
                let _ = write!(s, "HTTP/1.1 403 Forbidden\r\n{end}");
                return;
            }
            let range = head.lines().find_map(|l| l.strip_prefix("Range: bytes=")).unwrap();
            let (a, z) = range.split_once('-').unwrap();
            let (a, z): (usize, usize) = (a.parse().unwrap(), z.parse::<usize>().unwrap() + 1);
            let _ = write!(s, "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", z - a);
            let cut = {
                let mut n = hold(&self.cuts);
                let cut = *n > 0;
                *n -= usize::from(cut);
                cut
            };
            let mut part = data[a..if cut { (a + z) / 2 } else { z }].to_vec();
            if self.damaged.load(Relaxed) {
                part[0] ^= 1;
            }
            for some in part.chunks(64 << 10) {
                std::thread::sleep(Duration::from_millis(self.slow.load(Relaxed)));
                if s.write_all(some).is_err() {
                    return;
                }
                self.sent.fetch_add(some.len() as u64, Relaxed);
            }
        }
    }

    fn data() -> Vec<u8> {
        (0..(10 * PIECE + PIECE / 2 + 123) as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect()
    }

    fn shelf(hub: &Hub, dir: &Path) -> Arc<Shelf> {
        let wares: &'static [Ware] = Box::leak(Box::new([ware(Kind::Picture, "A", "own/a", FILE, 1), ware(Kind::Speech, "B", "own/b", "b.cmf", 1)]));
        Shelf::with(Some(hub.url.clone()), dir.join("models"), dir.join("notes"), wares, Duration::from_secs(5))
    }

    fn place() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("models")).unwrap();
        dir
    }

    /// Wait for a state of the first file; the list then.
    fn until(s: &Shelf, state: &str) -> Value {
        let begin = Instant::now();
        loop {
            let v = s.list(|_| false).remove(0);
            if v["state"] == state {
                return v;
            }
            assert!(begin.elapsed() < Duration::from_secs(60), "not {state}: {v}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn a_file_comes_whole_over_a_bad_line() {
        let (dir, data) = (place(), data());
        let hub = hub(data.clone());
        *hold(&hub.cuts) = 3;
        hub.slow.store(1, Relaxed);
        let s = shelf(&hub, dir.path());
        assert_eq!(s.list(|_| false)[0]["state"], "absent");
        assert!(s.install(FILE));
        assert!(s.install(FILE), "a second press changes nothing");
        // The address runs out on the way.
        while hub.sent.load(Relaxed) == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        hub.address.store(2, Relaxed);
        until(&s, "have");
        assert!(std::fs::read(s.folder.join(FILE)).unwrap() == data);
        assert_eq!(std::fs::read_dir(&s.folder).unwrap().count(), 1, "nothing else is left");
        assert_eq!(s.running(), 0);
        assert!(!s.install("../a.cmf") && !s.stop("c.cmf") && !s.discard("c.cmf"));
    }

    #[test]
    fn a_stopped_one_goes_on_from_its_end() {
        let (dir, data) = (place(), data());
        let hub = hub(data.clone());
        hub.slow.store(4, Relaxed);
        let s = shelf(&hub, dir.path());
        s.install(FILE);
        while s.parts(FILE).first().and_then(|p| p.metadata().ok()).is_none_or(|m| m.len() < PIECE) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(s.stop(FILE));
        let v = until(&s, "stopped");
        assert!(v["at"].as_u64().unwrap() >= PIECE, "{v}");
        while hold(&s.line).worker {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(s.wanted(|_| {}).is_empty());
        // Another start of the server knows it from the folder.
        let kept = s.parts(FILE)[0].metadata().unwrap().len();
        let again = shelf(&hub, dir.path());
        assert_eq!(until(&again, "stopped")["at"], kept);
        hub.slow.store(0, Relaxed);
        hub.sent.store(0, Relaxed);
        again.install(FILE);
        until(&again, "have");
        assert_eq!(hub.sent.load(Relaxed), data.len() as u64 - kept, "only the rest is fetched");
        assert!(std::fs::read(s.folder.join(FILE)).unwrap() == data);
    }

    #[test]
    fn a_new_start_goes_on_by_itself_and_a_discarded_one_leaves_nothing() {
        let dir = place();
        let hub = hub(data());
        hub.slow.store(20, Relaxed);
        let s = shelf(&hub, dir.path());
        s.install(FILE);
        assert_eq!(s.wanted(|_| {}), [(s.folder.clone(), FILE.to_string())]);
        let next = shelf(&hub, dir.path());
        assert_eq!(next.running(), 1);
        for s in [&s, &next] {
            assert!(s.discard(FILE));
            while hold(&s.line).worker {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert_eq!(until(&next, "absent")["at"], Value::Null);
        assert_eq!(std::fs::read_dir(&s.folder).unwrap().count(), 0);
        assert!(!dir.path().join("notes").join(WANTED).exists());
    }

    #[test]
    fn what_fails_says_why() {
        let dir = place();
        let hub = hub(data());
        hub.damaged.store(true, Relaxed);
        let s = shelf(&hub, dir.path());
        s.install(FILE);
        assert_eq!(until(&s, "failed")["fault"], json!({"code": "sum"}));
        assert!(s.parts(FILE).is_empty());
        s.install("b.cmf");
        while hold(&s.line).worker {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(s.list(|_| false)[1]["fault"], json!({"code": "gone", "text": "HTTP 404"}));
        // More than any disk has.
        assert!(matches!(s.room(1 << 60), Err(Fault::Space { .. })));
    }

    #[test]
    fn an_installed_file_is_removed_unless_it_is_served_or_busy() {
        use super::super::{Config, Studio, jobs::Tools, makers::Work};
        let dir = place();
        let (models, [a, b, ..]) = (dir.path().join("models"), WARES);
        let served = models.join(b.file);
        for f in [a.file, b.file, "mine.cmf"] {
            std::fs::write(models.join(f), b"x").unwrap();
        }
        let tools = Tools { program: "/bin/sh".into(), ..Tools::default() };
        let st = Studio::new(Config { model: served.clone(), dir: dir.path().join("notes"), open: true, tools, ..Config::default() });
        let shelf = st.shelf().unwrap();
        let look = |i: usize| describe(&st, None)["files"][i].clone();
        assert_eq!((look(0)["state"].clone(), look(0)["path"].clone()), (json!("have"), json!(std::path::absolute(models.join(a.file)).unwrap())));
        assert_eq!((look(1)["state"].clone(), look(1)["path"].clone()), (json!("have"), Value::Null), "the served one stays");
        assert_eq!(describe(&st, Some("remote"))["files"][0]["path"], Value::Null, "nobody else learns the folder");
        assert!(matches!(remove(&st, shelf, b.file), Err(Fault::Write { .. })) && served.exists());
        #[cfg(unix)]
        {
            let jobs = &st.inner.as_ref().unwrap().jobs;
            let (id, to) = jobs.folder().unwrap();
            let work = Work { args: vec!["-c".into(), "sleep 20".into()], values: Default::default() };
            jobs.add(id.clone(), to, a.file.into(), Kind::Picture, work).unwrap();
            assert_eq!(remove(&st, shelf, a.file), Err(Fault::Busy));
            assert!(models.join(a.file).exists());
            jobs.cancel(&id);
            let begin = Instant::now();
            while st.busy(a.file) {
                assert!(begin.elapsed() < Duration::from_secs(10));
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        assert_eq!(remove(&st, shelf, a.file), Ok(()));
        assert_eq!(remove(&st, shelf, a.file), Ok(()), "gone already");
        assert_eq!(look(0)["state"], "absent");
        assert!(!models.join(a.file).exists() && models.join("mine.cmf").exists());
    }

    #[test]
    fn a_way_on_may_be_a_path() {
        assert_eq!(join("https://h.co/a/b", "/c/d"), "https://h.co/c/d");
        assert_eq!(join("https://h.co", "/c"), "https://h.co/c");
        assert_eq!(join("https://h.co/a", "https://x.co/y?z=1"), "https://x.co/y?z=1");
    }
}
