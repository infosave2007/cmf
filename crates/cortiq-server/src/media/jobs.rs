//! The jobs: one at a time, each a `cortiq` process of its own, so that its
//! memory goes back when it ends and a fault takes nothing else down.

use super::makers::{Kind, Work};
use super::splat;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Jobs that may wait.
const QUEUE: usize = 16;
/// Jobs kept in memory; the older ones are read from their folders.
const KEPT: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Waiting,
    Running,
    Done,
    Failed,
    Cancelled,
}

/// A file of the result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Output {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub bytes: u64,
}

/// A job as the page sees it, and as its folder keeps it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub id: String,
    /// The file that makes it.
    pub maker: String,
    pub kind: Kind,
    pub state: State,
    /// What the command got.
    pub values: Map<String, Value>,
    /// The command's own word for what it does now, and how far it is.
    #[serde(default)]
    pub stage: String,
    /// Optional human-readable detail line for the current stage.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
    /// Device selected for this job (e.g. "GPU 3 · Tesla V100-SXM2-32GB").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(default)]
    pub at: usize,
    #[serde(default)]
    pub of: usize,
    pub seconds: f64,
    /// How long the last one like it took.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usual: Option<f64>,
    #[serde(default)]
    pub files: Vec<Output>,
    /// What a person gave it: shown beside the result and used again.
    #[serde(default)]
    pub given: Vec<Output>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

struct Job {
    report: Mutex<Report>,
    work: Work,
    dir: PathBuf,
    began: Mutex<Option<Instant>>,
    cancel: AtomicBool,
}

fn hold<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Job {
    fn report(&self) -> Report {
        let mut r = hold(&self.report).clone();
        if r.state == State::Running
            && let Some(t) = *hold(&self.began)
        {
            r.seconds = t.elapsed().as_secs_f64();
        }
        r
    }

    fn end(&self, state: State, files: Vec<Output>, error: Option<String>) {
        let took = hold(&self.began).map_or(0.0, |t| t.elapsed().as_secs_f64());
        let mut r = hold(&self.report);
        (r.state, r.files, r.error, r.seconds) = (state, files, error, took);
        // The answer to a page that comes back after the server has started anew.
        let _ = serde_json::to_vec(&*r).map(|b| std::fs::write(self.dir.join(REPORT), b));
    }
}

const REPORT: &str = "job.json";
const TIMES: &str = "times.json";

#[derive(Default)]
struct Line {
    waiting: VecDeque<Arc<Job>>,
    running: Option<Arc<Job>>,
    known: HashMap<String, Arc<Job>>,
    order: VecDeque<String>,
    /// How long jobs took, by the file and the settings that matter.
    times: HashMap<String, f64>,
    worker: bool,
    closed: bool,
}

/// How to start a command.
#[derive(Debug, Clone, Default)]
pub struct Tools {
    /// The `cortiq` program.
    pub program: PathBuf,
    /// Names of the server's own environment a command must not see, and
    /// those it gets.
    pub clear: Vec<String>,
    pub set: Vec<(String, String)>,
    /// `ffmpeg`, when there is one: a browser plays its .mp4 by itself.
    pub ffmpeg: Option<PathBuf>,
}

pub struct Jobs {
    dir: PathBuf,
    tools: Tools,
    line: Mutex<Line>,
    bell: Condvar,
}

impl Jobs {
    pub fn new(dir: PathBuf, tools: Tools) -> Arc<Self> {
        let times = std::fs::read(dir.join(TIMES)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        Arc::new(Self { dir, tools, line: Mutex::new(Line { times, ..Line::default() }), bell: Condvar::new() })
    }

    pub fn has_ffmpeg(&self) -> bool {
        self.tools.ffmpeg.is_some()
    }

    /// A folder for a new job, open to this user only.
    pub fn folder(&self) -> std::io::Result<(String, PathBuf)> {
        let id = uuid::Uuid::new_v4().simple().to_string();
        let dir = self.dir.join(&id);
        let mut make = std::fs::DirBuilder::new();
        make.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut make, 0o700);
        make.create(&dir)?;
        Ok((id, dir))
    }

    /// Put a job in the line.
    pub fn add(self: &Arc<Self>, id: String, dir: PathBuf, maker: String, kind: Kind, work: Work) -> Result<Report, String> {
        let mut line = hold(&self.line);
        if line.closed || line.waiting.len() >= QUEUE {
            return Err(if line.closed { "the server is closing" } else { "too many jobs are waiting" }.into());
        }
        let usual = line.times.get(&alike(&maker, &work.values)).copied();
        let report = Report {
            id: id.clone(),
            maker,
            kind,
            state: State::Waiting,
            values: work.values.clone(),
            stage: String::new(),
            detail: String::new(),
            device: None,
            at: 0,
            of: 0,
            seconds: 0.0,
            usual,
            files: Vec::new(),
            given: outputs(&dir, |n| n.starts_with(super::GIVEN)).unwrap_or_default(),
            error: None,
        };
        let job = Arc::new(Job { report: Mutex::new(report.clone()), work, dir, began: Mutex::new(None), cancel: AtomicBool::new(false) });
        line.waiting.push_back(job.clone());
        line.known.insert(id.clone(), job);
        line.order.push_back(id);
        while line.order.len() > KEPT {
            // Only the ended ones leave; they stay on the disk.
            let Some(i) = line.order.iter().position(|id| line.known.get(id).is_none_or(|j| over(hold(&j.report).state))) else { break };
            if let Some(id) = line.order.remove(i) {
                line.known.remove(&id);
            }
        }
        if !line.worker {
            line.worker = true;
            let me = self.clone();
            std::thread::spawn(move || me.work());
        }
        drop(line);
        self.bell.notify_all();
        Ok(report)
    }

    /// A job and how many are before it.
    pub fn look(&self, id: &str) -> Option<(Report, usize)> {
        let line = hold(&self.line);
        if let Some(job) = line.known.get(id) {
            let ahead = line.waiting.iter().position(|j| Arc::ptr_eq(j, job)).map_or(0, |i| i + usize::from(line.running.is_some()));
            return Some((job.report(), ahead));
        }
        drop(line);
        let mut r: Report = serde_json::from_slice(&std::fs::read(self.path(id, REPORT)?).ok()?).ok()?;
        r.id = id.into();
        Some((r, 0))
    }

    pub fn running(&self) -> usize {
        let line = hold(&self.line);
        line.waiting.len() + usize::from(line.running.is_some())
    }

    /// Whether a job that runs or waits needs this generator file.
    pub fn uses(&self, maker: &str) -> bool {
        let line = hold(&self.line);
        line.waiting.iter().chain(&line.running).any(|j| hold(&j.report).maker.eq_ignore_ascii_case(maker))
    }

    /// Where a result's file lies; only what the job names is given out.
    pub fn file(&self, id: &str, name: &str) -> Option<(PathBuf, Output)> {
        let (r, _) = self.look(id)?;
        let out = r.files.into_iter().chain(r.given).find(|f| f.name == name)?;
        Some((self.path(id, &out.name)?, out))
    }

    /// `id` comes from an address: it names a folder of this one or nothing.
    fn path(&self, id: &str, name: &str) -> Option<PathBuf> {
        let own = id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()) && !name.contains(['/', '\\']);
        own.then(|| self.dir.join(id).join(name))
    }

    pub fn cancel(&self, id: &str) -> Option<Report> {
        let mut line = hold(&self.line);
        let Some(job) = line.known.get(id).cloned() else {
            drop(line);
            return self.look(id).map(|(r, _)| r);
        };
        let state = hold(&job.report).state;
        if over(state) {
            return Some(job.report());
        }
        job.cancel.store(true, Ordering::SeqCst);
        if let Some(i) = line.waiting.iter().position(|j| Arc::ptr_eq(j, &job)) {
            line.waiting.remove(i);
            job.end(State::Cancelled, Vec::new(), None);
            clean_outputs(&job.dir);
            return Some(job.report());
        }
        if state == State::Running {
            let mut r = hold(&job.report);
            r.stage = "cancelling".into();
            r.detail.clear();
        }
        Some(job.report())
    }

    /// End what runs and take no more: the server closes.
    pub fn close(&self) {
        let mut line = hold(&self.line);
        line.closed = true;
        for job in line.waiting.drain(..).collect::<Vec<_>>() {
            job.end(State::Cancelled, Vec::new(), None);
        }
        let running = line.running.clone();
        drop(line);
        self.bell.notify_all();
        if let Some(job) = running {
            job.cancel.store(true, Ordering::SeqCst);
            let t = Instant::now();
            while !over(hold(&job.report).state) && t.elapsed() < Duration::from_secs(3) {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }

    /// Remove the folders nobody has touched for so long.
    pub fn tidy(&self, age: Duration) {
        for e in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let old = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|t| t > age);
            if old && self.path(&name, REPORT).is_some_and(|p| p.is_file()) {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }

    fn work(&self) {
        loop {
            let job = {
                let mut line = hold(&self.line);
                loop {
                    if line.closed {
                        return;
                    }
                    if let Some(job) = line.waiting.pop_front() {
                        line.running = Some(job.clone());
                        break job;
                    }
                    line = self.bell.wait(line).unwrap_or_else(|e| e.into_inner());
                }
            };
            if job.cancel.load(Ordering::SeqCst) {
                job.end(State::Cancelled, Vec::new(), None);
                clean_outputs(&job.dir);
                hold(&self.line).running = None;
                continue;
            }
            *hold(&job.began) = Some(Instant::now());
            {
                let mut r = hold(&job.report);
                r.state = State::Running;
                r.stage = "loading".into();
            }
            let done = self.run(&job);
            let cancelled = job.cancel.load(Ordering::SeqCst);
            match done {
                Ok(files) if !cancelled => {
                    job.end(State::Done, files, None);
                    let r = hold(&job.report).clone();
                    tracing::info!("{} made in {:.1} s ({})", r.files.first().map_or("a file", |f| f.name.as_str()), r.seconds, r.maker);
                    let mut line = hold(&self.line);
                    line.times.insert(alike(&r.maker, &r.values), r.seconds);
                    let _ = serde_json::to_vec(&line.times).map(|b| std::fs::write(self.dir.join(TIMES), b));
                }
                Err(e) if !cancelled => {
                    tracing::warn!("{}: {e}", hold(&job.report).maker);
                    clean_outputs(&job.dir);
                    job.end(State::Failed, Vec::new(), Some(e));
                }
                _ => {
                    clean_outputs(&job.dir);
                    job.end(State::Cancelled, Vec::new(), None);
                }
            }
            hold(&self.line).running = None;
        }
    }

    /// Run the command of a job to its end; the files it leaves.
    fn run(&self, job: &Arc<Job>) -> Result<Vec<Output>, String> {
        let (cuda_card, dev_label) = super::resources::pick_device_for_job();
        {
            let mut r = hold(&job.report);
            if !job.cancel.load(Ordering::SeqCst) {
                r.stage = "loading".into();
            }
            r.device = Some(dev_label);
        }
        let mut cmd = Command::new(&self.tools.program);
        cmd.args(&job.work.args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        for k in &self.tools.clear {
            cmd.env_remove(k);
        }
        cmd.envs(self.tools.set.iter().map(|(k, v)| (k, v)));
        if let Some(card) = cuda_card {
            cmd.env("CMF_CUDA_DEVICES", card.to_string()).env("CMF_CUDA_DEVICE", card.to_string());
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let mut child = cmd.spawn().map_err(|e| format!("{}: {e}", self.tools.program.display()))?;
        // Held until the end: the command ends when its server is gone.
        let line = child.stdin.take();
        let said = Arc::new(Mutex::new(VecDeque::<String>::new()));
        let ears: Vec<_> = [
            child.stdout.take().map(|s| Box::new(s) as Box<dyn Read + Send>),
            child.stderr.take().map(|s| Box::new(s) as Box<dyn Read + Send>),
        ]
        .into_iter()
        .flatten()
        .map(|s| {
            let (job, said) = (job.clone(), said.clone());
            std::thread::spawn(move || listen(s, &job, &said))
        })
        .collect();
        let status = wait(&mut child, &job.cancel);
        drop(line);
        for e in ears {
            let _ = e.join();
        }
        let status = status.map_err(|e| e.to_string())?.ok_or("cancelled")?;
        if !status.success() {
            return Err(trouble(&status, &hold(&said)));
        }
        self.finish(job)
    }

    /// Make the files a browser shows from the command's, and list them all.
    fn finish(&self, job: &Job) -> Result<Vec<Output>, String> {
        let at = |n: &str| job.dir.join(n);
        if at("object.ply").is_file() {
            if !job.cancel.load(Ordering::SeqCst) {
                let mut r = hold(&job.report);
                r.stage = "saving".into();
                r.at = 0;
                r.of = 0;
                r.detail.clear();
            }
            splat::convert(&at("object.ply"), &at("object.splat")).map_err(|e| format!("object.ply: {e}"))?;
        }
        if let Some(ffmpeg) = self.tools.ffmpeg.as_ref().filter(|_| at("clip.avi").is_file()) {
            if !job.cancel.load(Ordering::SeqCst) {
                let mut r = hold(&job.report);
                r.stage = "encoding".into();
                r.at = 0;
                r.of = 0;
                r.detail.clear();
            }
            let mut c = Command::new(ffmpeg);
            c.args(["-v", "error", "-nostdin", "-y", "-i"]).arg(at("clip.avi"));
            c.args(["-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]);
            c.arg(at("clip.mp4")).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                c.process_group(0);
            }
            let ok = c.spawn().and_then(|mut c| wait(&mut c, &job.cancel)).is_ok_and(|s| s.is_some_and(|s| s.success()));
            if !ok {
                // The page plays the .avi itself.
                let _ = std::fs::remove_file(at("clip.mp4"));
            }
        }
        let files = outputs(&job.dir, |n| n != REPORT && !n.starts_with(super::GIVEN)).map_err(|e| e.to_string())?;
        if files.is_empty() {
            return Err("the command left no file".into());
        }
        Ok(files)
    }
}

/// The files of a job's folder a browser has a use for, in their order.
fn outputs(dir: &Path, wanted: impl Fn(&str) -> bool) -> std::io::Result<Vec<Output>> {
    let mut names: Vec<String> = std::fs::read_dir(dir)?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| wanted(n)).collect();
    names.sort_by_key(|n| (RANK.iter().position(|(ext, _)| n.ends_with(ext)).unwrap_or(RANK.len()), n.len(), n.clone()));
    Ok(names
        .into_iter()
        .filter_map(|name| {
            let kind = RANK.iter().find(|(ext, _)| name.ends_with(ext))?.1.to_string();
            let bytes = std::fs::metadata(dir.join(&name)).ok()?.len();
            Some(Output { name, kind, bytes })
        })
        .collect())
}

/// The files a result may hold, the one to show first.
const RANK: [(&str, &str); 10] = [
    (".splat", "model/x-splat"),
    (".mp4", "video/mp4"),
    (".avi", "video/x-msvideo"),
    (".ply", "model/x-ply"),
    (".png", "image/png"),
    (".wav", "audio/wav"),
    (".jpg", "image/jpeg"),
    (".webp", "image/webp"),
    (".txt", "text/plain; charset=utf-8"),
    (".srt", "application/x-subrip; charset=utf-8"),
];

fn over(s: State) -> bool {
    !matches!(s, State::Waiting | State::Running)
}

/// Jobs that take as long as each other.
fn alike(maker: &str, values: &Map<String, Value>) -> String {
    let of = |k: &str| values.get(k).and_then(Value::as_str).unwrap_or("-").to_string();
    json!([maker, of("size"), of("steps"), of("count"), of("seconds"), of("scale")]).to_string()
}

/// Remove partial or generated output files left behind by a failed/cancelled
/// job, preserving `job.json` and uploaded `given-*` inputs.
fn clean_outputs(dir: &Path) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name != REPORT && !name.starts_with(super::GIVEN) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// None: the job was cancelled and the process ended.
fn wait(child: &mut Child, cancel: &AtomicBool) -> std::io::Result<Option<ExitStatus>> {
    loop {
        if let Some(s) = child.try_wait()? {
            return Ok(Some(s));
        }
        if cancel.load(Ordering::SeqCst) {
            #[cfg(unix)]
            {
                let pgid = -(child.id() as libc::pid_t);
                // Give the process group a brief window for clean CUDA teardown.
                unsafe { libc::kill(pgid, libc::SIGTERM) };
                let t = Instant::now();
                while t.elapsed() < Duration::from_millis(300) {
                    if child.try_wait()?.is_some() {
                        return Ok(None);
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
                unsafe { libc::kill(pgid, libc::SIGKILL) };
            }
            let _ = child.kill();
            child.wait()?;
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(40));
    }
}

/// Parse an explicit `[cortiq:stage] <stage>` line (with optional `| <detail>`).
fn stage_marker(line: &str) -> Option<(String, String)> {
    let rest = line.strip_prefix("[cortiq:stage]")?.trim();
    if rest.is_empty() {
        return None;
    }
    let (stage, detail) = match rest.split_once('|') {
        Some((s, d)) => (s.trim(), d.trim()),
        None => (rest, ""),
    };
    (!stage.is_empty()).then(|| (stage.to_string(), detail.to_string()))
}

/// Read what a command says: the last lines are kept, the progress goes to
/// the job.
fn listen(mut from: Box<dyn Read + Send>, job: &Job, said: &Mutex<VecDeque<String>>) {
    let (mut buf, mut rest) = ([0u8; 4096], Vec::<u8>::new());
    let take = |bytes: &[u8]| {
        let text = String::from_utf8_lossy(bytes).trim().to_string();
        if text.is_empty() {
            return;
        }
        if let Some((stage, detail)) = stage_marker(&text) {
            if !job.cancel.load(Ordering::SeqCst) {
                let mut r = hold(&job.report);
                r.stage = stage;
                r.at = 0;
                r.of = 0;
                if !detail.is_empty() {
                    r.detail = detail;
                }
            }
            return;
        }
        if let Some((stage, at, of)) = progress(&text) {
            if !job.cancel.load(Ordering::SeqCst) {
                let mut r = hold(&job.report);
                (r.stage, r.at, r.of) = (stage, at, of);
                r.detail = text;
            }
            return;
        }
        if text.contains("Opened CMF v2:") && !job.cancel.load(Ordering::SeqCst) {
            let mut r = hold(&job.report);
            if r.stage.is_empty() {
                r.stage = "loading".into();
            }
        }
        let mut s = hold(said);
        if s.len() == 60 {
            s.pop_front();
        }
        s.push_back(text);
    };
    while let Ok(n) = from.read(&mut buf) {
        if n == 0 {
            break;
        }
        for b in &buf[..n] {
            // A line that is written over ends in \r.
            if matches!(b, b'\n' | b'\r') {
                take(&rest);
                rest.clear();
            } else if rest.len() < 1 << 16 {
                rest.push(*b);
            }
        }
        // …or begins with it, and then nothing ends the last one.
        if progress(&String::from_utf8_lossy(&rest)).is_some() {
            take(&rest);
            rest.clear();
        }
    }
    take(&rest);
}

/// `image 1/2: step 3/8 (1.2s)` → ("step", 3, 16).
fn progress(line: &str) -> Option<(String, usize, usize)> {
    let line = line.split(" (").next().unwrap_or("").trim_end();
    let pair = |w: &str| {
        let (a, b) = w.trim_end_matches([':', ',']).split_once('/')?;
        let (a, b) = (a.parse::<usize>().ok()?, b.parse::<usize>().ok()?);
        (b > 0 && a <= b).then_some((a, b))
    };
    let words: Vec<&str> = line.split_whitespace().take(9).collect();
    // `step 3/8  1.2s`: the time may stand after it.
    let last = words.iter().rposition(|w| pair(w).is_some())?;
    if words.len() > last + 2 || last > 4 {
        return None;
    }
    let (at, of) = pair(words[last])?;
    let before = words[..last].iter().rposition(|w| pair(w).is_some());
    let stage = words[before.map_or(0, |i| i + 1)..last].join(" ").trim_end_matches(':').to_string();
    Some(match before.and_then(|i| pair(words[i])) {
        Some((i, n)) if i > 0 => (stage, (i - 1) * of + at, n * of),
        _ => (stage, at, of),
    })
}

/// The end of a command that failed, in its own words.
fn trouble(status: &ExitStatus, said: &VecDeque<String>) -> String {
    let own = said.iter().rposition(|l| l.starts_with("Error:")).map(|i| {
        let mut lines = vec![said[i].trim_start_matches("Error:").trim().to_string()];
        lines.extend(said.iter().skip(i + 1).filter(|l| *l != "Caused by:").take(3).cloned());
        lines.join(" · ")
    });
    let panic = || said.iter().rposition(|l| l.contains("panicked at")).map(|i| said.iter().skip(i).take(2).cloned().collect::<Vec<_>>().join(" · "));
    let memory = || status.code().is_none().then(|| "the system stopped the program: most likely there was not enough memory".to_string());
    let last = || said.back().cloned().unwrap_or_else(|| format!("the program ended with {status}"));
    own.or_else(panic).or_else(memory).unwrap_or_else(last)
}

/// `ffmpeg` of the PATH.
pub fn find_ffmpeg() -> Option<PathBuf> {
    let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    std::env::split_paths(&std::env::var_os("PATH")?).map(|d: PathBuf| d.join(name)).find(|p: &PathBuf| Path::is_file(p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_is_read_from_every_command() {
        for (line, want) in [
            ("image 1/1: step 3/8 (1.2s)", ("step", 3, 8)),
            ("image 2/2: step 3/8 (1.2s)", ("step", 11, 16)),
            ("step 7/30 (4.0s)", ("step", 7, 30)),
            ("step 1/8  3.2s", ("step", 1, 8)),
            ("denoise 2/4 (9.1s)", ("denoise", 2, 4)),
            ("text encoder: 0/40 (0.0s)", ("text encoder", 0, 40)),
            ("upscale: tile 3/9", ("upscale: tile", 3, 9)),
            ("  ar 120/750 (3.1s)", ("ar", 120, 750)),
        ] {
            assert_eq!(progress(line), Some((want.0.to_string(), want.1, want.2)), "{line}");
        }
        for line in ["", "loaded 3 of 4", "/tmp/1/2/out.png: 3 tiles", "9/8", "the file has 2/3 of its tensors and that is all it holds now", "1/0"] {
            assert_eq!(progress(line), None, "{line}");
        }
    }

    #[test]
    fn only_a_jobs_own_files_are_given_out() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("secret"), b"x").unwrap();
        let jobs = Jobs::new(dir.path().into(), Tools::default());
        for (id, name) in [("..", "secret"), ("", "secret"), ("0123456789abcdef0123456789abcdef", "../secret")] {
            assert!(jobs.path(id, name).is_none(), "{id}/{name}");
        }
    }

    #[cfg(unix)]
    mod run {
        use super::*;
        use std::ffi::OsString;

        fn jobs(dir: &Path) -> Arc<Jobs> {
            Jobs::new(dir.into(), Tools { program: "/bin/sh".into(), ..Tools::default() })
        }

        fn start(jobs: &Arc<Jobs>, script: &str) -> String {
            let (id, dir) = jobs.folder().unwrap();
            let args = [OsString::from("-c"), script.replace("$OUT", &dir.to_string_lossy()).into()];
            let work = Work { args: args.into(), values: Map::new() };
            jobs.add(id.clone(), dir, "m.cmf".into(), Kind::Picture, work).unwrap();
            id
        }

        fn end(jobs: &Jobs, id: &str) -> Report {
            let t = Instant::now();
            loop {
                let (r, _) = jobs.look(id).unwrap();
                if over(r.state) {
                    return r;
                }
                assert!(t.elapsed() < Duration::from_secs(20), "{r:?}");
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        #[test]
        fn a_job_leaves_its_files_and_the_next_one_waits() {
            let dir = tempfile::tempdir().unwrap();
            let j = jobs(dir.path());
            let a = start(&j, "echo 'step 1/2 (0.1s)' >&2; sleep 0.3; printf png > $OUT/picture.png; printf x > $OUT/given-1.png");
            let b = start(&j, "echo 'Error: no room' >&2; echo 'the card is full' >&2; exit 1");
            assert_eq!(j.look(&b).unwrap().0.state, State::Waiting);
            assert!(j.look(&b).unwrap().1 <= 1);
            assert!(j.uses("m.cmf") && !j.uses("n.cmf"));
            let r = end(&j, &a);
            assert_eq!((r.state, r.at, r.of), (State::Done, 1, 2));
            assert_eq!(r.files, [Output { name: "picture.png".into(), kind: "image/png".into(), bytes: 3 }]);
            assert!(j.file(&a, "picture.png").is_some());
            assert!(j.file(&a, "given-1.png").is_none());
            let r = end(&j, &b);
            assert_eq!((r.state, r.error.as_deref()), (State::Failed, Some("no room · the card is full")));
            // The next start of the server still knows them, and how long they took.
            let later = jobs(dir.path());
            assert_eq!(later.look(&a).unwrap().0.state, State::Done);
            assert!(later.file(&a, "picture.png").is_some());
            let c = start(&later, "printf png > $OUT/picture.png");
            assert!(later.look(&c).unwrap().0.usual.is_some_and(|s| s >= 0.3));
            end(&later, &c);
        }

        #[test]
        fn a_job_can_be_cancelled_and_a_server_closed() {
            let dir = tempfile::tempdir().unwrap();
            let j = jobs(dir.path());
            let t = Instant::now();
            let (a, b, c) = (start(&j, "exec sleep 30"), start(&j, "exec sleep 30"), start(&j, "exec sleep 30"));
            std::thread::sleep(Duration::from_millis(120));
            let cb = j.cancel(&b).expect("waiting job cancel returns report");
            assert_eq!(cb.state, State::Cancelled);
            let ca = j.cancel(&a).expect("running job cancel returns report");
            assert_eq!(ca.stage, "cancelling");
            assert_eq!(end(&j, &b).state, State::Cancelled);
            assert_eq!(end(&j, &a).state, State::Cancelled);
            assert_eq!(j.cancel(&a).expect("repeat cancel is idempotent").state, State::Cancelled);
            assert!(j.cancel("00000000000000000000000000000000").is_none());
            j.close();
            assert_eq!(end(&j, &c).state, State::Cancelled);
            assert!(t.elapsed() < Duration::from_secs(10));
            let (id, d) = j.folder().unwrap();
            assert!(j.add(id, d, "m".into(), Kind::Music, Work { args: Vec::new(), values: Map::new() }).is_err());
        }

        #[test]
        fn stage_markers_update_report_and_cancel_cleans_partial_outputs_and_children() {
            let dir = tempfile::tempdir().unwrap();
            let j = jobs(dir.path());
            let pid_file = dir.path().join("grandchild.pid");
            let script = format!(
                "echo '[cortiq:stage] transcribing | audio 7s' >&2; \
                 printf partial > $OUT/picture.png; \
                 printf keep > $OUT/given-1.png; \
                 (sleep 30) & echo $! > {}; \
                 wait",
                pid_file.display()
            );
            let id = start(&j, &script);
            let t = Instant::now();
            while !pid_file.exists() || j.look(&id).unwrap().0.stage != "transcribing" {
                assert!(t.elapsed() < Duration::from_secs(5), "{:?}", j.look(&id));
                std::thread::sleep(Duration::from_millis(20));
            }
            assert_eq!(j.look(&id).unwrap().0.detail, "audio 7s");
            let pid: libc::pid_t = std::fs::read_to_string(&pid_file).unwrap().trim().parse().unwrap();
            assert_eq!(j.cancel(&id).unwrap().stage, "cancelling");
            assert_eq!(end(&j, &id).state, State::Cancelled);
            let job_dir = j.dir.join(&id);
            assert!(!job_dir.join("picture.png").exists(), "partial output must be cleaned");
            assert!(job_dir.join("given-1.png").exists(), "input file must be kept");
            assert!(job_dir.join("job.json").exists(), "job report must be kept");
            // Wait briefly for OS to reap killed grandchild.
            let t2 = Instant::now();
            while t2.elapsed() < Duration::from_secs(2) {
                if unsafe { libc::kill(pid, 0) } != 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            assert_ne!(unsafe { libc::kill(pid, 0) }, 0, "grandchild process must be killed with process group");
        }
    }
}
