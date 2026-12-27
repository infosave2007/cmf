//! `cortiq serve` and the Settings page: the values saved for a model, and
//! the restart the page asks for.
//!
//! The engine reads its settings once a process, so new ones need a new
//! process. The first restart turns this process into a keeper (the same
//! process id, and nothing left on the card): it starts the server as a
//! child, starts it again when the page asks, and goes back to the settings
//! that worked when the new ones do not. A server nobody restarts from the
//! page stays the one process it was.

use cortiq_server::media::{Config, Studio, jobs};
use cortiq_server::settings::{Answers, CardChoice, Choices, Engine, Host, Plan};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};

const ROLE: &str = "CMF_SERVE_ROLE";
const PLAN: &str = "CMF_SERVE_PLAN";
const NOTES: &str = "CMF_SERVE_NOTES";
/// A child's exit code: the plan in the notes is the next one.
const AGAIN: i32 = 75;

// ── The settings as the engine reads them ──────────────────────────

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// Models with a name of their own for the window, which goes before `CMF_MAX_SEQ`.
const WINDOWS: [(&str, &str); 4] =
    [("mistral_large5", "CMF_NC_CTX"), ("glm_loop", "CMF_GLM_CTX"), ("bailing_hybrid", "CMF_GLM_CTX"), ("deepseek_v41", "CMF_DSV41_CTX")];

/// The window the environment gives a model of this kind.
fn window(kind: Option<&str>, var: impl Fn(&str) -> Option<String>) -> Option<usize> {
    let own = WINDOWS.iter().find(|(k, _)| Some(*k) == kind).map(|(_, name)| *name);
    own.into_iter().chain(["CMF_MAX_SEQ"]).find_map(|name| var(name)?.parse().ok())
}

/// What this start was given by the environment.
fn given(model: &Path) -> Engine {
    let is = |k: &str, want: &str| var(k).as_deref() == Some(want);
    let drafts = if is("CMF_DFLASH", "1") || (is("CMF_DFLASH_PICK", "dflash") && !is("CMF_DFLASH", "0")) {
        Some("dflash")
    } else if is("CMF_NC_SPEC", "0") || is("CMF_MTP", "0") || is("CMF_QWEN_MTP", "0") {
        Some("off")
    } else if is("CMF_NC_MTP", "0") && is("CMF_NC_SPEC", "1") {
        Some("lookup")
    } else if is("CMF_DFLASH", "0") || is("CMF_DFLASH_PICK", "mtp") || is("CMF_NC_SPEC", "1") {
        Some("mtp")
    } else {
        None
    };
    let vision = std::env::var("CMF_NEMOCHONK_VISION").ok().and_then(|v| {
        let t = v.trim();
        (t.is_empty() || t == "0" || t.eq_ignore_ascii_case("off")).then(|| "off".to_string())
    });
    // (the file is looked at only when it matters)
    let kind = WINDOWS.iter().any(|(_, name)| var(name).is_some()).then(|| cortiq_core::format::peek_header(model).ok().flatten()).flatten();
    let kind = kind.as_ref().and_then(|(_, h)| h["arch"]["arch_name"].as_str());
    Engine {
        context: window(kind, var),
        device: var("CMF_GPU").map(|v| if v == "off" { "0".into() } else { v }),
        memory_mb: var("CMF_GPU_VRAM_MB").and_then(|v| v.parse().ok()),
        cards: var("CMF_CUDA_DEVICES"),
        drafts: drafts.map(str::to_string),
        draft_depth: var("CMF_NC_MTP_K").and_then(|v| v.parse().ok()),
        vision,
        slots: var("CMF_SERVE_SLOTS").and_then(|v| v.parse().ok()),
        threads: var("CMF_THREADS").and_then(|v| v.parse().ok()),
        attention: var("CMF_O1"),
        skill: None,
    }
}

/// The environment that gives an engine these settings. A name without a
/// value is one to clear.
fn environment(e: &Engine) -> Vec<(&'static str, Option<String>)> {
    let text = |n: Option<usize>| n.map(|n| n.to_string());
    let zero = || Some("0".to_string());
    let one = || Some("1".to_string());
    let (mtp, flash, nc_spec, nc_mtp) = match e.drafts.as_deref() {
        Some("off") => (zero(), zero(), None, None),
        Some("lookup") => (None, zero(), one(), zero()),
        Some("mtp") => (None, zero(), None, None),
        Some("dflash") => (None, one(), None, None),
        _ => (None, None, None, None),
    };
    let mut out = vec![
        ("CMF_MAX_SEQ", text(e.context)),
        ("CMF_GPU", e.device.clone()),
        ("CMF_GPU_VRAM_MB", e.memory_mb.map(|n| n.to_string())),
        ("CMF_CUDA_DEVICES", e.cards.clone()),
        ("CMF_MTP", mtp.clone()),
        ("CMF_QWEN_MTP", mtp),
        ("CMF_DFLASH", flash),
        ("CMF_DFLASH_PICK", None),
        ("CMF_NC_SPEC", nc_spec),
        ("CMF_NC_MTP", nc_mtp),
        ("CMF_NC_MTP_K", text(e.draft_depth)),
        ("CMF_NEMOCHONK_VISION", (e.vision.as_deref() == Some("off")).then(|| "0".to_string())),
        ("CMF_SERVE_SLOTS", text(e.slots)),
        ("CMF_THREADS", text(e.threads)),
        // `turbo` is read when the model loads, the other modes come with `--o1`
        ("CMF_O1", e.attention.clone().filter(|a| cortiq_engine::nystrom::turbo_spec(a).is_some())),
    ];
    // the page has one field for the window: a service's own name for it would stay above that
    out.extend(WINDOWS.map(|(_, name)| (name, None)));
    out
}

/// The first value over the second.
fn over(a: Engine, b: Engine) -> Engine {
    Engine {
        context: a.context.or(b.context),
        device: a.device.or(b.device),
        memory_mb: a.memory_mb.or(b.memory_mb),
        cards: a.cards.or(b.cards),
        drafts: a.drafts.or(b.drafts),
        draft_depth: a.draft_depth.or(b.draft_depth),
        vision: a.vision.or(b.vision),
        slots: a.slots.or(b.slots),
        threads: a.threads.or(b.threads),
        attention: a.attention.or(b.attention),
        skill: a.skill.or(b.skill),
    }
}

// ── The file of saved values ───────────────────────────────────────

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct Saved {
    answers: Answers,
    engine: Engine,
}

/// Where the values are kept; None: there is no home to keep them in.
fn file() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        PathBuf::from(std::env::var_os("APPDATA")?)
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?
    };
    Some(base.join("cortiq").join("serve.json"))
}

fn read_all(file: &Path) -> BTreeMap<String, Saved> {
    let Ok(bytes) = std::fs::read(file) else { return BTreeMap::new() };
    serde_json::from_slice(&bytes).unwrap_or_else(|e| {
        eprintln!("  note: {} is not read: {e}", file.display());
        BTreeMap::new()
    })
}

/// Change the entry of a model; an entry without values is dropped.
fn update(file: &Path, model: &Path, change: impl FnOnce(&mut Saved)) -> Result<(), String> {
    let id = cortiq_server::model_id_of(&model.to_string_lossy());
    let mut all = read_all(file);
    let mut one = all.remove(&id).unwrap_or_default();
    change(&mut one);
    if one != Saved::default() {
        all.insert(id, one);
    }
    let write = || -> std::io::Result<()> {
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let new = file.with_extension(format!("{}.tmp", std::process::id()));
        private(&new, &serde_json::to_vec_pretty(&all)?)?;
        std::fs::rename(&new, file)
    };
    write().map_err(|e| format!("{}: {e}", file.display()))
}

/// Write a file only its owner reads: it may hold an instruction's text.
fn private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut open = std::fs::OpenOptions::new();
    open.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut open, 0o600);
    open.open(path)?.write_all(bytes)
}

fn saved(model: &Path) -> Option<Saved> {
    read_all(&file()?).remove(&cortiq_server::model_id_of(&model.to_string_lossy()))
}

/// The page's way to this module.
pub struct Keeper;

impl Host for Keeper {
    fn save(&self, model: &Path, answers: &Answers) -> Result<(), String> {
        let file = file().ok_or("no home directory to keep the settings in")?;
        update(&file, model, |s| s.answers = answers.clone())
    }

    fn saved(&self, model: &Path) -> Option<Engine> {
        saved(model).map(|s| s.engine).filter(|e| *e != Engine::default())
    }

    fn command(&self, plan: &Plan) -> String {
        command_line(std::env::args_os().skip(1).collect(), plan, cfg!(windows))
    }

    fn keep(&self, model: &Path, engine: &Engine) -> Result<(), String> {
        let file = file().ok_or("no home directory to keep the settings in")?;
        update(&file, model, |s| s.engine = engine.clone())
    }

    fn settled(&self) {
        if role().as_deref() == Some("child") {
            note(&Notes { ready: true, open: true, ..Notes::default() });
        }
    }
}

/// The command that starts the server as it runs: this start's own arguments
/// with the page's values in place of theirs.
fn command_line(args: Vec<OsString>, plan: &Plan, windows: bool) -> String {
    let quote = |s: &str| {
        let safe = |c: char| c.is_alphanumeric() || "-_./:=,@%+\\".contains(c);
        match (s.is_empty() || !s.chars().all(safe), windows) {
            (false, _) => s.to_string(),
            (true, true) => format!("'{}'", s.replace('\'', "''")),
            (true, false) => format!("'{}'", s.replace('\'', "'\\''")),
        }
    };
    let mut out: Vec<String> = environment(&plan.engine)
        .into_iter()
        // (written as `--o1` below)
        .filter(|(k, _)| *k != "CMF_O1")
        .filter_map(|(k, v)| v.map(|v| if windows { format!("$env:{k}='{v}';") } else { format!("{k}={}", quote(&v)) }))
        .collect();
    out.push("cortiq".into());
    let mut args = args.into_iter().map(|a| a.to_string_lossy().into_owned());
    // The model is the first word after `serve` that is not an option or its value.
    let mut model = false;
    while let Some(a) = args.next() {
        let name = a.split('=').next().unwrap_or("").to_string();
        if matches!(name.as_str(), "--skill" | "--o1") {
            if !a.contains('=') {
                args.next();
            }
        } else if a.ends_with(".cmf") && !model {
            model = true;
            out.push(quote(&plan.model.to_string_lossy()));
        } else {
            out.push(quote(&a));
        }
    }
    for (flag, v) in [("--skill", &plan.engine.skill), ("--o1", &plan.engine.attention)] {
        if let Some(v) = v {
            out.push(flag.into());
            out.push(quote(v));
        }
    }
    out.join(" ")
}

// ── One start ──────────────────────────────────────────────────────

#[derive(Debug, Default, Serialize, Deserialize)]
struct Order {
    plan: Plan,
    trouble: Option<String>,
}

/// What a child leaves for its keeper.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Notes {
    /// The settings work: a server that ends now stays ended.
    ready: bool,
    /// The port is open. With settings only tried out this is not `ready` yet.
    open: bool,
    error: Option<String>,
    next: Option<Plan>,
}

pub struct Start {
    pub plan: Plan,
    pub answers: Answers,
    pub trouble: Option<String>,
    child: bool,
    began: std::time::Instant,
    /// Names this start set for itself, not for the next one.
    own: Vec<&'static str>,
}

/// Settle the settings of this start, before anything reads them: the page's
/// when it asked for the start; else the command line's and, where it says
/// nothing, the saved ones.
pub fn prepare(model: &mut String, skill: &mut Option<String>, o1: &mut Option<String>, use_saved: bool) -> Start {
    let began = std::time::Instant::now();
    let order = (role().as_deref() == Some("child")).then(|| var(PLAN)).flatten().and_then(|p| serde_json::from_str::<Order>(&p).ok());
    let own = ["CMF_EMBRYO_RESIDENT"].into_iter().filter(|k| std::env::var_os(k).is_none()).collect();
    // SAFETY (the set_var of both arms): startup, before any pipeline or pool exists.
    if let Some(Order { plan, trouble }) = order {
        for (k, v) in environment(&plan.engine) {
            match v {
                Some(v) => unsafe { std::env::set_var(k, v) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
        *model = plan.model.to_string_lossy().into_owned();
        *skill = plan.engine.skill.clone();
        *o1 = plan.engine.attention.clone();
        // The keeper holds the other end for as long as it lives.
        std::thread::spawn(|| {
            let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
            std::process::exit(0);
        });
        let answers = saved(&plan.model).map(|s| s.answers).unwrap_or_default();
        return Start { plan, answers, trouble, child: true, began, own };
    }
    let mut asked = given(Path::new(model));
    asked.skill = skill.clone();
    asked.attention = o1.clone().or(asked.attention);
    let kept = if use_saved { saved(Path::new(model)).unwrap_or_default() } else { Saved::default() };
    let engine = over(asked.clone(), kept.engine.clone());
    if engine != asked {
        for ((k, v), (_, was)) in environment(&engine).into_iter().zip(environment(&asked)) {
            if let Some(v) = v.filter(|v| was.as_ref() != Some(v)) {
                unsafe { std::env::set_var(k, v) };
            }
        }
        *skill = engine.skill.clone();
        *o1 = o1.clone().or(if asked.attention.is_none() { engine.attention.clone() } else { None });
    }
    if kept != Saved::default()
        && let Some(f) = file()
    {
        println!("  Settings saved on the web page: in force ({}; --no-saved leaves them out)", f.display());
    }
    let plan = Plan { model: PathBuf::from(&*model), engine, ..Plan::default() };
    Start { plan, answers: kept.answers, trouble: None, child: false, began, own }
}

impl Start {
    /// How long the start has taken so far.
    pub fn took_ms(&self) -> u64 {
        self.began.elapsed().as_millis() as u64
    }

    /// The port is open: these settings work, and are kept when they came
    /// from the page and are no trial.
    pub fn ready(&self) {
        if !self.child {
            return;
        }
        note(&Notes { ready: !self.plan.trial, open: true, ..Notes::default() });
        if self.plan.trial {
            return;
        }
        if let Some(f) = file()
            && let Err(e) = update(&f, &self.plan.model, |s| s.engine = self.plan.engine.clone())
        {
            eprintln!("  note: the settings are not saved: {e}");
        }
    }

    /// The start failed before the port was open.
    pub fn failed(&self, e: &anyhow::Error) {
        if self.child {
            note(&Notes { error: Some(format!("{e:#}")), ..Notes::default() });
        }
    }

    /// Close this process for one that runs `next`.
    pub fn hand_over(self, next: Plan) -> anyhow::Error {
        println!();
        if next.trial {
            println!("  Auto-tune: starting again with {}", serde_json::to_string(&next.engine).unwrap_or_default());
        } else {
            println!("  New settings from the web page: starting again");
        }
        if self.child {
            note(&Notes { ready: true, open: true, next: Some(next), ..Notes::default() });
            leave(AGAIN);
        }
        match self.become_keeper(next) {
            Ok(never) => match never {},
            Err(e) => anyhow::anyhow!("cannot start again: {e}"),
        }
    }

    fn become_keeper(self, next: Plan) -> std::io::Result<std::convert::Infallible> {
        let dir = std::env::temp_dir().join(format!("cortiq-serve-{}-{}", std::process::id(), uuid()));
        std::fs::create_dir(&dir)?;
        let notes = dir.join("notes.json");
        private(&notes, &serde_json::to_vec(&[next, self.plan])?)?;
        let mut cmd = Command::new(program()?);
        cmd.args(std::env::args_os().skip(1)).env(ROLE, "keeper").env(NOTES, &notes);
        for k in self.own {
            cmd.env_remove(k);
        }
        #[cfg(unix)]
        {
            close_on_exec();
            Err(std::os::unix::process::CommandExt::exec(&mut cmd))
        }
        #[cfg(not(unix))]
        {
            cmd.spawn()?;
            std::process::exit(0)
        }
    }
}

fn uuid() -> u128 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or_default()
}

fn role() -> Option<String> {
    var(ROLE)
}

fn note(n: &Notes) {
    if let Some(p) = var(NOTES) {
        let _ = private(Path::new(&p), &serde_json::to_vec(n).unwrap_or_default());
    }
}

/// What the page can offer for this model on this machine.
pub fn choices(model: &cortiq_core::CmfModel, pipe: &cortiq_engine::Pipeline, now: &Engine) -> Choices {
    let mut device: Vec<String> = Vec::new();
    if cfg!(feature = "cuda") {
        device.push("cuda".into());
    }
    if cfg!(feature = "gpu") {
        device.push("wgpu".into());
    }
    device.push("0".into());
    let beside = |kind: &str| model.path.with_extension(format!("{kind}.cmf")).exists();
    let is_nc = pipe.nemochonk.is_some();
    let nc_mtp = is_nc && cortiq_engine::nemochonk::mtp_sidecar_beside(&model.path).is_some();
    let nc_vis = is_nc && cortiq_engine::nemochonk_vision::sidecar_beside(&model.path).is_some();
    let mut drafts = Vec::new();
    if beside("dflash") {
        drafts.push("dflash".to_string());
    }
    if pipe.mtp.is_some() || beside("mtp") || nc_mtp {
        drafts.push("mtp".into());
    }
    if is_nc {
        drafts.push("lookup".into());
    }
    if !drafts.is_empty() {
        drafts.push("off".into());
    }
    let draft_depth = if nc_mtp {
        let mut d = vec![1, 2, 3, 4, 5];
        if let Some(k) = now.draft_depth
            && !d.contains(&k)
        {
            d.push(k);
            d.sort();
        }
        d
    } else {
        Vec::new()
    };
    let vision = if nc_vis { vec!["on".to_string(), "off".into()] } else { Vec::new() };
    let attention = if pipe.o1_refusal().is_none() { vec!["off".to_string(), "all".into()] } else { Vec::new() };
    // A value of the command line the lists do not have stays choosable.
    let with = |mut list: Vec<String>, now: &Option<String>| {
        if let Some(v) = now.as_ref().filter(|v| !list.contains(v)) {
            list.push(v.clone());
        }
        list
    };
    // Apple's Metal path shares the computer's memory and keeps no count.
    let metal = cortiq_engine::gpu::backend_name() == "metal";
    let cards: Vec<CardChoice> = if cfg!(feature = "cuda") {
        cortiq_engine::gpu::cuda_card_choices()
            .into_iter()
            .map(|(index, name, memory_total_mb)| CardChoice { index, name, memory_total_mb })
            .collect()
    } else {
        Vec::new()
    };
    Choices {
        device: with(device, &now.device),
        cards,
        drafts: with(drafts, &now.drafts),
        draft_depth,
        vision: with(vision, &now.vision),
        attention: with(attention, &now.attention),
        skill: model.header.skills.iter().map(|s| s.id.clone()).collect(),
        memory: !metal && cortiq_engine::gpu::active_device_label().is_some(),
        threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        ..Choices::default()
    }
}

/// What the page can offer for a generator: its jobs start with these.
pub fn generator_choices(now: &Engine) -> Choices {
    let mut device: Vec<String> = Vec::new();
    if cfg!(feature = "cuda") {
        device.push("cuda".into());
    }
    if cfg!(feature = "gpu") {
        device.push("wgpu".into());
    }
    device.push("0".into());
    if let Some(d) = now.device.as_ref().filter(|d| !device.contains(d)) {
        device.push(d.clone());
    }
    Choices {
        device,
        memory: !cfg!(target_os = "macos"),
        threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        ..Choices::default()
    }
}

// ── The generators ─────────────────────────────────────────────────

/// Pictures, 3-D objects, speech, music, video and transcripts in the chat.
#[derive(clap::Args, Debug, Clone, Default)]
pub struct MediaArgs {
    /// A generator file (pictures, 3-D objects, speech, music, video,
    /// transcripts) or a folder of them for the chat of the web page. The
    /// files beside the model are found without it. May be given several
    /// times
    #[arg(long, value_name = "PATH")]
    media: Vec<PathBuf>,
    /// Keep what the chat makes in this folder. Without it the results are
    /// kept for a week in the user's cache folder
    #[arg(long, value_name = "DIR")]
    media_dir: Option<PathBuf>,
}

/// The program of a job ends when the server that asked for it is gone.
const LEASH: &str = "CMF_JOB_OF_SERVER";

/// In a job's process: end when the server does.
pub fn heed_the_leash() {
    if var(LEASH).is_some() {
        std::thread::spawn(|| {
            let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
            leave(1);
        });
    }
}

/// Tell the page how far a job is; a terminal needs no such line.
pub fn tell_the_page(stage: &str, at: usize, of: usize) {
    if var(LEASH).is_some() {
        eprintln!("{stage} {at}/{of}");
    }
}

/// This process is a job of a server's page.
pub fn for_a_page() -> bool {
    var(LEASH).is_some()
}

/// Tell the page which phase a silent job has entered.
pub fn tell_the_stage(stage: &str) {
    if var(LEASH).is_some() {
        eprintln!("[cortiq:stage] {stage}");
    }
}

/// Where the results go when nobody says it.
fn cache() -> PathBuf {
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches"))
    } else {
        let xdg = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()).map(PathBuf::from);
        xdg.or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
    };
    base.unwrap_or_else(std::env::temp_dir).join("cortiq").join("media")
}

/// The generators of the page: they get the server's card and its memory
/// ceiling, and none of what is meant for the chat model.
/// `open`: files are installed for other computers too.
pub fn studio(plan: &Plan, args: &MediaArgs, open: bool) -> anyhow::Result<Studio> {
    for p in &args.media {
        anyhow::ensure!(p.exists(), "--media {}: no such file or folder", p.display());
    }
    let shared = ["CMF_GPU", "CMF_GPU_VRAM_MB", "CMF_CUDA_DEVICES"];
    let mut clear: Vec<String> = environment(&Engine::default()).into_iter().map(|(k, _)| k).filter(|k| !shared.contains(k)).map(str::to_string).collect();
    clear.extend([ROLE, PLAN, NOTES, "CMF_EMBRYO_RESIDENT"].map(str::to_string));
    let mut set = vec![(LEASH.to_string(), "1".to_string())];
    // The server divides the threads between its slots; a job is alone.
    set.extend(plan.engine.threads.map(|n| ("CMF_THREADS".to_string(), n.to_string())));
    Ok(Studio::new(Config {
        model: plan.model.clone(),
        more: args.media.clone(),
        dir: args.media_dir.clone().unwrap_or_else(cache),
        keep: args.media_dir.is_some(),
        tools: jobs::Tools { program: program()?, clear, set, ffmpeg: jobs::find_ffmpeg() },
        open,
        // The variable the Hub's own programs read for a mirror.
        hub: var("HF_ENDPOINT"),
    }))
}

// ── The keeper ─────────────────────────────────────────────────────

pub fn is_keeper() -> bool {
    role().as_deref() == Some("keeper")
}

/// Run the server as a child, again and again, until it ends by itself.
pub fn keep() -> anyhow::Result<()> {
    let notes = PathBuf::from(var(NOTES).ok_or_else(|| anyhow::anyhow!("{NOTES} is not set"))?);
    let [mut plan, good]: [Plan; 2] = serde_json::from_slice(&std::fs::read(&notes)?)?;
    let mut good = Some(good);
    let mut trouble = None;
    loop {
        let _ = std::fs::remove_file(&notes);
        let order = serde_json::to_string(&Order { plan: plan.clone(), trouble: trouble.take() })?;
        let mut child = Command::new(program()?)
            .args(std::env::args_os().skip(1))
            .env(ROLE, "child")
            .env(PLAN, order)
            .stdin(Stdio::piped())
            .spawn()?;
        // Held until the child ends: it closes when its keeper is gone.
        let line = child.stdin.take();
        let status = child.wait()?;
        drop(line);
        let left: Notes = std::fs::read(&notes).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        match after(status, left, &mut plan, &mut good) {
            Next::Run(why) => trouble = why,
            Next::End => {
                if let Some(dir) = notes.parent() {
                    let _ = std::fs::remove_dir_all(dir);
                }
                std::process::exit(status.code().unwrap_or(1));
            }
        }
    }
}

#[derive(Debug, PartialEq)]
enum Next {
    /// Start `plan`, with what went wrong before it.
    Run(Option<String>),
    End,
}

/// What to do once a child has ended: `plan` is what it ran, `good` the
/// settings before them.
fn after(status: ExitStatus, left: Notes, plan: &mut Plan, good: &mut Option<Plan>) -> Next {
    // Written down as the last thing before the end: how the process then ended does not matter, and a graphics
    // driver may well fall over while it is taken down.
    if let Some(next) = left.next {
        *good = Some(std::mem::replace(plan, next));
        return Next::Run(None);
    }
    // Closed by a person while settings were tried out: closed for good.
    let closed = left.open && (status.code() == Some(0) || asked_to_end(&status));
    if !left.ready
        && !closed
        && let Some(back) = good.take()
    {
        let why = left.error.unwrap_or_else(|| match status.code() {
            Some(c) => format!("the program ended with code {c}"),
            None => "the system stopped the program: most likely there was not enough memory".into(),
        });
        // An auto-tune goes on with what it has learnt; its first settings are the last resort.
        let job = plan.tuning.take();
        let first = job.as_ref().and_then(|j| j.trials.first()).map(|t| t.engine.clone());
        eprintln!("  The new settings do not work: {why}");
        eprintln!("  Going back to the ones before");
        if let Some(engine) = first.filter(|e| *e != back.engine) {
            *good = Some(Plan { engine, ..back.clone() });
        }
        *plan = back;
        (plan.trial, plan.tuning) = (plan.trial || job.is_some(), job);
        return Next::Run(Some(why));
    }
    Next::End
}

/// Ended by a person or a supervisor (Ctrl+C, `kill`), not by a fault.
#[cfg(unix)]
fn asked_to_end(status: &ExitStatus) -> bool {
    use std::os::unix::process::ExitStatusExt;
    matches!(status.signal(), Some(libc::SIGINT | libc::SIGTERM | libc::SIGHUP))
}

#[cfg(not(unix))]
fn asked_to_end(status: &ExitStatus) -> bool {
    // STATUS_CONTROL_C_EXIT
    status.code() == Some(0xC000_013Au32 as i32)
}

/// This program's file. An update may have taken its place on the disk since the start; Linux still runs the old one.
fn program() -> std::io::Result<PathBuf> {
    let own = PathBuf::from("/proc/self/exe");
    std::env::current_exe().map(|p| if cfg!(target_os = "linux") && !p.exists() { own } else { p })
}

/// End at once, as `exec` does for the first process: the drivers' own farewells take time and can crash.
fn leave(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: ends the process; nothing after it runs, and the system takes back what it held.
    #[cfg(unix)]
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(unix))]
    std::process::exit(code)
}

/// Nothing of this process goes into the keeper: a driver's handle left open
/// would keep its memory on the card for as long as the keeper lives.
#[cfg(unix)]
fn close_on_exec() {
    let open: Vec<i32> = std::fs::read_dir("/dev/fd")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().to_string_lossy().parse().ok())
        .filter(|fd| *fd > 2)
        .collect();
    for fd in open {
        // SAFETY: a flag on a descriptor number; a closed one is an error, ignored.
        unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> Engine {
        Engine { context: Some(65536), device: Some("cuda".into()), drafts: Some("off".into()), ..Engine::default() }
    }

    fn plan(name: &str, engine: Engine) -> Plan {
        Plan { model: name.into(), engine, ..Plan::default() }
    }

    #[test]
    fn what_the_command_line_gives_wins() {
        let typed = Engine { context: Some(8192), ..Engine::default() };
        let both = over(typed, Engine { skill: Some("1c".into()), ..engine() });
        assert_eq!((both.context, both.device.as_deref(), both.skill.as_deref()), (Some(8192), Some("cuda"), Some("1c")));
    }

    #[test]
    fn the_command_repeats_the_start() {
        let words = |s: &str| s.split(' ').map(OsString::from).collect::<Vec<_>>();
        let p = plan("/m/My model.cmf", Engine { skill: Some("1c".into()), attention: Some("all".into()), ..engine() });
        let typed = words("serve old.cmf --port 9000 --skill x --o1=off --host 127.0.0.1");
        assert_eq!(
            command_line(typed.clone(), &p, false),
            "CMF_MAX_SEQ=65536 CMF_GPU=cuda CMF_MTP=0 CMF_QWEN_MTP=0 CMF_DFLASH=0 cortiq serve '/m/My model.cmf' --port 9000 --host 127.0.0.1 --skill 1c --o1 all"
        );
        assert!(command_line(typed, &p, true).starts_with("$env:CMF_MAX_SEQ='65536'; $env:CMF_GPU='cuda';"));
        assert_eq!(command_line(words("serve a.cmf"), &plan("a.cmf", Engine::default()), false), "cortiq serve a.cmf");
    }

    /// A service gives the window by the model's own name for it: the page shows that value, and another one takes its place.
    #[test]
    fn the_window_of_the_page_goes_before_the_models_own_name() {
        let service = |name: &str| match name {
            "CMF_NC_CTX" => Some("16384".to_string()),
            "CMF_MAX_SEQ" => Some("65536".to_string()),
            _ => None,
        };
        assert_eq!([Some("mistral_large5"), Some("glm_loop"), None].map(|k| window(k, service)), [Some(16384), Some(65536), Some(65536)]);
        let env = environment(&Engine { context: Some(524_288), ..Engine::default() });
        let of = |k: &str| env.iter().find(|(n, _)| *n == k).map(|(_, v)| v.as_deref());
        assert_eq!(of("CMF_MAX_SEQ"), Some(Some("524288")));
        for (_, name) in WINDOWS {
            assert_eq!(of(name), Some(None), "{name} stays in force");
        }
    }

    /// `--o1 turbo` is read when the model loads, which is before a restart's `--o1` counts: it has to be in the environment.
    #[test]
    fn a_restart_keeps_the_far_field_for_long_prompts() {
        let of = |attention: Option<&str>| environment(&Engine { attention: attention.map(str::to_string), ..Engine::default() }).into_iter().find(|(k, _)| *k == "CMF_O1").and_then(|(_, v)| v);
        assert_eq!(of(Some("turbo")).as_deref(), Some("turbo"));
        assert_eq!(of(Some("turbo:4096")).as_deref(), Some("turbo:4096"));
        assert_eq!([of(Some("all")), of(Some("off")), of(None)], [None, None, None]);
        let p = plan("a.cmf", Engine { attention: Some("turbo".into()), ..Engine::default() });
        let typed = "serve a.cmf --o1 off".split(' ').map(OsString::from).collect();
        assert_eq!(command_line(typed, &p, false), "cortiq serve a.cmf --o1 turbo");
    }

    #[test]
    fn nemochonk_settings_map_to_env_and_command_line() {
        let words = |s: &str| s.split(' ').map(OsString::from).collect::<Vec<_>>();
        let e = Engine {
            drafts: Some("lookup".into()),
            draft_depth: Some(3),
            vision: Some("off".into()),
            ..Engine::default()
        };
        let env = environment(&e);
        let get = |k: &str| env.iter().find(|(n, _)| *n == k).and_then(|(_, v)| v.as_deref());
        assert_eq!(get("CMF_DFLASH"), Some("0"));
        assert_eq!(get("CMF_NC_SPEC"), Some("1"));
        assert_eq!(get("CMF_NC_MTP"), Some("0"));
        assert_eq!(get("CMF_NC_MTP_K"), Some("3"));
        assert_eq!(get("CMF_NEMOCHONK_VISION"), Some("0"));
        assert_eq!(
            command_line(words("serve nc.cmf"), &plan("nc.cmf", e), false),
            "CMF_DFLASH=0 CMF_NC_SPEC=1 CMF_NC_MTP=0 CMF_NC_MTP_K=3 CMF_NEMOCHONK_VISION=0 cortiq serve nc.cmf"
        );
    }

    #[test]
    fn values_are_kept_by_model() {
        let dir = std::env::temp_dir().join(format!("cmf-serve-settings-{}", std::process::id()));
        let file = dir.join("cortiq/serve.json");
        let (a, b) = (Path::new("/x/a.cmf"), Path::new("b.cmf"));
        update(&file, a, |s| s.engine = engine()).unwrap();
        update(&file, b, |s| s.answers.temperature = Some(0.5)).unwrap();
        update(&file, a, |s| s.answers.system = Some("Be brief".into())).unwrap();
        let all = read_all(&file);
        assert_eq!(all["a"], Saved { engine: engine(), answers: Answers { system: Some("Be brief".into()), ..Answers::default() } });
        assert_eq!(all["b"].answers.temperature, Some(0.5));
        // The last value gone, the model is gone.
        update(&file, b, |s| *s = Saved::default()).unwrap();
        assert_eq!(read_all(&file).keys().collect::<Vec<_>>(), ["a"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn settings_that_do_not_work_give_way_to_the_ones_before() {
        use std::os::unix::process::ExitStatusExt;
        let (first, second) = (plan("a.cmf", Engine::default()), plan("a.cmf", engine()));
        let code = |c: i32| ExitStatus::from_raw(c << 8);
        let (mut now, mut good) = (first.clone(), None);
        // The page asks for other settings.
        let left = Notes { ready: true, open: true, next: Some(second.clone()), error: None };
        assert_eq!(after(code(AGAIN), left, &mut now, &mut good), Next::Run(None));
        assert_eq!((&now, good.as_ref()), (&second, Some(&first)));
        // The old process fell over on its way out, a driver's fault: the next one starts all the same.
        let left = Notes { ready: true, open: true, next: Some(second.clone()), error: None };
        assert_eq!(after(ExitStatus::from_raw(11), left, &mut first.clone(), &mut None), Next::Run(None));
        // They fail to start: the ones before, with the reason.
        let left = Notes { error: Some("no room".into()), ..Notes::default() };
        assert_eq!(after(code(1), left, &mut now, &mut good), Next::Run(Some("no room".into())));
        assert_eq!((&now, &good), (&first, &None));
        // Those fail too: nothing to go back to.
        assert_eq!(after(code(1), Notes::default(), &mut now, &mut good), Next::End);
        // Killed for its memory while loading.
        let (mut now, mut good) = (second.clone(), Some(first.clone()));
        assert!(matches!(after(ExitStatus::from_raw(9), Notes::default(), &mut now, &mut good), Next::Run(Some(w)) if w.contains("memory")));
        // A server that worked and was stopped stays stopped.
        let (mut now, mut good) = (second, Some(first));
        assert_eq!(after(code(0), Notes { ready: true, ..Notes::default() }, &mut now, &mut good), Next::End);
    }

    /// Settings only tried out: a server that opened its port and fell over is a failed trial, one that was
    /// closed is closed, and the search goes on in the start after it.
    #[cfg(unix)]
    #[test]
    fn a_trial_that_falls_over_gives_way_and_the_search_goes_on() {
        use cortiq_server::tuning::{Job, Trial};
        use std::os::unix::process::ExitStatusExt;
        let tried = Engine { context: Some(4096), ..Engine::default() };
        let trial = |e: &Engine| Trial { engine: e.clone(), ..Trial::default() };
        let mut job = Job::default();
        (job.trials, job.on) = (vec![trial(&Engine::default()), trial(&tried), trial(&engine())], 2);
        let search = Plan { trial: true, tuning: Some(Box::new(job.clone())), ..plan("a.cmf", engine()) };
        let before = Plan { trial: true, ..plan("a.cmf", tried.clone()) };
        let open = || Notes { open: true, ..Notes::default() };
        // Killed for its memory while it was measured.
        let (mut now, mut good) = (search.clone(), Some(before.clone()));
        assert!(matches!(after(ExitStatus::from_raw(9), open(), &mut now, &mut good), Next::Run(Some(w)) if w.contains("memory")));
        assert_eq!((&now.engine, now.trial, now.tuning.as_deref()), (&tried, true, Some(&job)));
        // The variant that worked before does not either: the settings of the beginning.
        assert_eq!(good.as_ref().map(|p| &p.engine), Some(&Engine::default()));
        assert!(matches!(after(ExitStatus::from_raw(11), open(), &mut now, &mut good), Next::Run(Some(_))));
        assert_eq!((&now.engine, now.tuning.is_some(), good.is_none()), (&Engine::default(), true, true));
        // Closed with Ctrl+C or by its supervisor in the middle of a trial.
        for end in [code_of(0), ExitStatus::from_raw(2), ExitStatus::from_raw(15)] {
            let (mut now, mut good) = (search.clone(), Some(before.clone()));
            assert_eq!(after(end, open(), &mut now, &mut good), Next::End);
        }
    }

    #[cfg(unix)]
    fn code_of(c: i32) -> ExitStatus {
        std::os::unix::process::ExitStatusExt::from_raw(c << 8)
    }

    /// The page asks for its pictures, speech and the rest with the words
    /// this program understands.
    #[test]
    fn every_job_of_the_page_is_a_command_of_this_program() {
        use clap::Parser;
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                for (name, recipe, order) in cortiq_server::media::makers::samples() {
                    let work = recipe.work(Path::new("/models/a model.cmf"), &order, Path::new("/tmp/out")).unwrap();
                    let line = std::iter::once(OsString::from("cortiq")).chain(work.args.clone());
                    if let Err(e) = crate::Cli::try_parse_from(line) {
                        panic!("{name}: {e}\n{:?}", work.args);
                    }
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn a_job_gets_the_card_and_not_the_chat_models_settings() {
        let plan = plan("m.cmf", Engine { threads: Some(4), device: Some("cuda".into()), ..Engine::default() });
        assert!(studio(&plan, &MediaArgs { media: vec!["/no/such/file.cmf".into()], media_dir: None }, false).is_err());
        let dir = tempfile::tempdir().unwrap();
        let s = studio(&plan, &MediaArgs { media: Vec::new(), media_dir: Some(dir.path().into()) }, false).unwrap();
        let tools = s.tools().unwrap();
        for k in ["CMF_MAX_SEQ", "CMF_THREADS", "CMF_SERVE_SLOTS", ROLE, PLAN, NOTES] {
            assert!(tools.clear.iter().any(|c| c == k), "{k}");
        }
        for k in ["CMF_GPU", "CMF_GPU_VRAM_MB", "CMF_CUDA_DEVICES"] {
            assert!(!tools.clear.iter().any(|c| c == k), "{k}");
        }
        assert!(tools.set.contains(&("CMF_THREADS".into(), "4".into())));
    }
}
