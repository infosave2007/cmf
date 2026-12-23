//! Auto-tune: the button of the Settings page that finds the fastest settings
//! for this model on this computer.
//!
//! The model is told what computer it runs on, what can be changed, what was
//! measured so far and what the person wishes, and suggests settings; the
//! engine has a list of its own. Each suggestion is a start of the server
//! with these settings and a measurement of it, so nothing is taken on
//! trust: the measured result wins. The best one is measured twice.
//!
//! The search outlives the starts it asks for: a [`Job`] travels with the
//! [`Plan`] from one process to the next, and settings that do not start, or
//! fall over while they are measured, are a failed trial. Nothing is saved
//! until the person keeps a variant, and a stop brings the settings back that
//! were there before.

mod ideas;
mod machine;
mod measure;

pub use machine::Facts;

use crate::AppState;
use crate::settings::{Control, Engine, Peer, Plan, forbidden, refusal, refuse};
use axum::extract::State as Extract;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Two variants closer than this are equal: a measurement repeats no better.
const EQUAL: f64 = 1.05;
/// Times the model is asked for suggestions.
const ROUNDS: u32 = 5;
/// Answers without a usable suggestion after which the model is not asked again.
const DEAF: u32 = 2;
/// A model slower than this answers for minutes: the engine's list goes on alone.
const SPEAKS: f64 = 2.5;
/// The longest answer to a question about settings.
const THINK: Duration = Duration::from_secs(90);
const ANSWER_TOKENS: usize = 420;
/// Characters kept of the wishes and of an error.
const WISHES: usize = 2000;
const ERROR: usize = 300;

/// What the person does most with the model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Goal {
    /// Short questions, answers of a page.
    #[default]
    Chat,
    /// Documents and agents: a long text to read first.
    Long,
    /// Several people or programs at once.
    Many,
}

/// The form of the page.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Wish {
    pub goal: Goal,
    /// The least context; absent: no less than now.
    pub context: Option<usize>,
    /// Answers at once; absent: no fewer than now.
    pub people: Option<usize>,
    /// Settings that take something away, which the search may touch:
    /// `vision`, `attention`.
    pub allow: Vec<String>,
    /// In the person's own words; goes into the model's task.
    pub wishes: String,
    /// Variants to try beside the settings of now.
    pub trials: usize,
    /// The language of the model's reasons.
    pub lang: String,
}

/// What every variant keeps to.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Limits {
    pub context: usize,
    pub people: usize,
    /// The most memory of a card the person lets the model take.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_mb: Option<u64>,
    /// Settings left as they are.
    pub keep: Vec<String>,
    pub allow: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The settings of now.
    #[default]
    Start,
    Engine,
    Model,
    /// JSON the person put into the wishes.
    Person,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// Loading, or being measured.
    #[default]
    Running,
    Measured,
    Failed,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Measure {
    /// Tokens a second of an answer, and of a text read.
    pub write: f64,
    pub read: Option<f64>,
    pub read_tokens: usize,
    pub first_ms: f64,
    /// All answers together, where several were asked at once.
    pub many: Option<f64>,
    /// The fact in the text was found.
    pub right: Option<bool>,
    pub memory_mb: Option<u64>,
    pub load_ms: u64,
    pub context: usize,
    pub slots: usize,
    /// CUDA, Vulkan, Metal; empty: the processor.
    pub api: String,
    /// Other requests ran at the same time.
    pub others: bool,
    pub runs: u32,
}

impl Measure {
    /// The mean of two measurements of the same settings.
    fn with(self, new: Measure) -> Self {
        let mean = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(a), Some(b)) => Some((a + b) / 2.0),
            (a, b) => b.or(a),
        };
        Self {
            write: (self.write + new.write) / 2.0,
            read: mean(self.read, new.read),
            first_ms: (self.first_ms + new.first_ms) / 2.0,
            many: mean(self.many, new.many),
            right: if self.right == Some(false) { self.right } else { new.right },
            others: self.others || new.others,
            runs: self.runs + 1,
            ..new
        }
    }

    /// How long the goal's job takes with these speeds.
    fn job_ms(&self, goal: Goal, people: usize) -> f64 {
        let read = |n: f64| self.read.map_or(0.0, |v| n / v.max(1e-6));
        let write = |n: f64| n / self.write.max(1e-6);
        1e3 * match goal {
            Goal::Chat => read(500.0) + write(400.0),
            Goal::Long => read(12_000.0) + write(400.0),
            Goal::Many => people as f64 * 400.0 / self.many.unwrap_or(self.write).max(1e-6),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Trial {
    pub engine: Engine,
    pub from: Source,
    /// A word of the engine's, a sentence of the model's.
    pub why: String,
    pub state: State,
    pub error: Option<String>,
    pub measure: Option<Measure>,
}

/// A suggestion not tried yet.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Idea {
    pub engine: Engine,
    pub from: Source,
    pub why: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    Done,
    Stopped,
    /// The settings of now could not be measured.
    Failed,
}

/// One search, from the button to the person's choice.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Job {
    pub wish: Wish,
    pub limits: Limits,
    pub facts: Facts,
    /// The first is the settings of now.
    pub trials: Vec<Trial>,
    queue: Vec<Idea>,
    /// The trial that runs, or is being started.
    pub on: usize,
    /// The wishes were read by the model; Some(false): it could not.
    pub heard: Option<bool>,
    /// Questions for suggestions asked, how many were answered in vain, and
    /// how many trials were known at the last one.
    pub rounds: u32,
    pub deaf: u32,
    asked_at: usize,
    pub end: Option<End>,
    pub error: Option<String>,
    /// The variant the person chose.
    pub kept: Option<usize>,
    /// A variant is written down in place of the settings of before.
    saved: bool,
    pub started_ms: u64,
    pub ended_ms: Option<u64>,
    /// When the present step began.
    pub step_ms: u64,
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// What the search does next.
#[derive(Debug, PartialEq)]
enum Step {
    Measure,
    /// Ask the model what the wishes mean.
    Listen,
    /// Ask the model for suggestions.
    Ask,
    /// Start the server with a new variant.
    Try(Idea),
    /// Start it with one that was measured.
    Go(usize),
    /// Measure the best one again, where it runs.
    Again,
    Finish,
    /// Nothing left to do: the right settings run.
    Rest,
}

impl Job {
    fn new(wish: Wish, facts: Facts, engine: Engine) -> Self {
        let limits = Limits {
            context: wish.context.unwrap_or(facts.context).min(facts.model_context),
            people: wish.people.unwrap_or(if wish.goal == Goal::Many { facts.slots.max(2) } else { facts.slots }),
            memory_mb: None,
            keep: Vec::new(),
            allow: wish.allow.clone(),
        };
        let first = Trial { engine: engine.clone(), ..Trial::default() };
        let mut job = Self { limits, facts, trials: vec![first], started_ms: now_ms(), step_ms: now_ms(), wish, ..Self::default() };
        // Variants another model wrote, pasted into the wishes.
        for (set, why) in ideas::parse(&job.wish.wishes) {
            if let Some(e) = ideas::over(&job.facts, &job.limits, &engine, &engine, &set) {
                job.queue.push(Idea { engine: e, from: Source::Person, why });
            }
        }
        job
    }

    pub fn running(&self) -> bool {
        self.end.is_none()
    }

    fn start(&self) -> &Engine {
        &self.trials[0].engine
    }

    /// The variant lost the fact the first settings found: faster and wrong is not better.
    fn changed_answers(&self, t: &Trial) -> bool {
        let right = |t: &Trial| t.measure.as_ref().and_then(|m| m.right);
        right(&self.trials[0]) == Some(true) && right(t) == Some(false)
    }

    /// The variant's figures count for a choice: it runs, its answers are
    /// right, it keeps the limits.
    fn sound(&self, t: &Trial) -> bool {
        let kept = |m: &Measure| m.context >= self.limits.context && (m.slots >= self.limits.people || self.facts.size.single_gpu_slot);
        let capped = self.limits.memory_mb.is_none_or(|most| t.engine.memory_mb.is_some_and(|n| n <= most) || t.engine.device.as_deref() == Some("0"));
        t.state != State::Failed && t.measure.as_ref().is_some_and(kept) && capped && !self.changed_answers(t)
    }

    fn job_ms(&self, t: &Trial) -> Option<f64> {
        t.measure.as_ref().map(|m| m.job_ms(self.wish.goal, self.limits.people))
    }

    /// The best variant. The settings of now stay the best until another one
    /// beats them by more than the measurement's own spread.
    pub fn best(&self) -> usize {
        let ms = |n: usize| self.job_ms(&self.trials[n]).unwrap_or(f64::MAX);
        let all: Vec<usize> = (0..self.trials.len()).filter(|n| self.sound(&self.trials[*n])).collect();
        let Some(&fast) = all.iter().min_by(|a, b| ms(**a).total_cmp(&ms(**b))) else { return 0 };
        if all.contains(&0) && ms(0) <= ms(fast) * EQUAL { 0 } else { fast }
    }

    fn known(&self) -> usize {
        self.trials.iter().filter(|t| t.state != State::Running).count()
    }

    fn tried(&self, e: &Engine) -> bool {
        let kind = |e: &Engine| ideas::kind(&self.facts, &self.limits, self.start(), e);
        let new = kind(e);
        self.trials.iter().any(|t| kind(&t.engine) == new)
    }

    /// A backend that never started is not tried with other values.
    fn dead(&self, e: &Engine) -> bool {
        let on = |e: &Engine| ideas::plain(&self.facts, self.start(), e).device;
        let mut same = self.trials.iter().filter(|t| on(&t.engine) == on(e)).peekable();
        same.peek().is_some() && same.all(|t| t.state == State::Failed)
    }

    fn fresh(&self, i: &Idea) -> bool {
        !self.tried(&i.engine) && !self.dead(&i.engine)
    }

    /// The next variant: the person's first, then what the limits ask for,
    /// then the model's and the engine's in turn.
    fn pick(&self) -> Option<Idea> {
        let from = |f: Source| self.queue.iter().find(|i| i.from == f && self.fresh(i)).cloned();
        if let Some(i) = from(Source::Person) {
            return Some(i);
        }
        let best = &self.trials[self.best()].engine;
        let own = ideas::own(&self.facts, &self.limits, self.wish.goal, self.start(), best);
        let own = own.into_iter().map(|(engine, why)| Idea { engine, from: Source::Engine, why: why.into() }).find(|i| self.fresh(i));
        if own.as_ref().is_some_and(|i| i.why == "limits") {
            return own;
        }
        let model = from(Source::Model);
        let last = self.trials.last().map(|t| t.from);
        if last == Some(Source::Model) { own.or(model) } else { model.or(own) }
    }

    /// Whether the model is worth a question now.
    fn askable(&self) -> bool {
        let speaks = self.trials[self.on].measure.as_ref().is_some_and(|m| m.write >= SPEAKS);
        let waiting = self.queue.iter().any(|i| i.from == Source::Model && self.fresh(i));
        speaks && !waiting && self.rounds < ROUNDS && self.deaf < DEAF && (self.rounds == 0 || self.known() >= self.asked_at + 2)
    }

    fn next(&self) -> Step {
        if self.end.is_some() {
            let want = self.kept.unwrap_or_else(|| if self.end == Some(End::Done) { self.best() } else { 0 });
            return if self.on == want { Step::Rest } else { Step::Go(want) };
        }
        if self.trials[self.on].state == State::Running {
            return Step::Measure;
        }
        if self.trials[0].state == State::Failed {
            return Step::Finish;
        }
        if self.heard.is_none() && !self.wish.wishes.trim().is_empty() && self.trials[self.on].measure.as_ref().is_some_and(|m| m.write >= SPEAKS) {
            return Step::Listen;
        }
        if self.trials.len() <= self.wish.trials {
            if self.askable() {
                return Step::Ask;
            }
            if let Some(i) = self.pick() {
                return Step::Try(i);
            }
        }
        // The winner's figures are checked once more; so is the next one, if it falls behind.
        let best = self.best();
        let again = self.trials.iter().filter(|t| t.measure.as_ref().is_some_and(|m| m.runs > 1)).count();
        if best == 0 || again >= 2 || self.trials[best].measure.as_ref().is_some_and(|m| m.runs > 1) {
            return Step::Finish;
        }
        if self.on == best { Step::Again } else { Step::Go(best) }
    }

    /// The variants worth a choice, each with the words it is best for.
    fn variants(&self) -> Vec<(usize, Vec<&'static str>)> {
        let mut out: Vec<(usize, Vec<&'static str>)> = Vec::new();
        let mut add = |n: usize, word: &'static str| match out.iter_mut().find(|v| v.0 == n) {
            Some(v) => v.1.push(word),
            None => out.push((n, vec![word])),
        };
        let best = self.best();
        add(best, "best");
        let all: Vec<(usize, &Measure)> =
            self.trials.iter().enumerate().filter(|(_, t)| self.sound(t)).filter_map(|(n, t)| Some((n, t.measure.as_ref()?))).collect();
        let Some(&(_, top)) = all.iter().find(|v| v.0 == best) else {
            if best != 0 {
                add(0, "start");
            }
            return out;
        };
        // Worth a line of its own only when it beats the best one clearly.
        let ahead = |f: &dyn Fn(&Measure) -> f64| all.iter().max_by(|a, b| f(a.1).total_cmp(&f(b.1))).filter(|v| f(v.1) > f(top) * 1.05).map(|v| v.0);
        if let Some(n) = ahead(&|m| m.write) {
            add(n, "write");
        }
        if let Some(n) = ahead(&|m| m.read.unwrap_or(0.0)) {
            add(n, "read");
        }
        let near = |m: &Measure| m.job_ms(self.wish.goal, self.limits.people) <= top.job_ms(self.wish.goal, self.limits.people) * 1.1;
        if let Some(v) = all.iter().filter(|v| near(v.1) && v.1.context > top.context).max_by_key(|v| v.1.context) {
            add(v.0, "context");
        }
        let used = |m: &Measure| m.memory_mb.unwrap_or(u64::MAX);
        if let Some(v) = all.iter().filter(|v| near(v.1) && used(v.1) < used(top) / 10 * 9).min_by_key(|v| used(v.1)) {
            add(v.0, "memory");
        }
        if best != 0 {
            add(0, "start");
        }
        out
    }

    /// The start failed with `why`: the trial is lost, and `now` runs.
    fn lost(&mut self, why: &str, now: &Engine) {
        let n = self.on;
        self.trials[n].state = State::Failed;
        self.trials[n].error = Some(cut(why, ERROR));
        if self.kept == Some(n) {
            (self.kept, self.saved) = (None, false);
        }
        self.on = self.trials.iter().position(|t| t.engine == *now && t.state != State::Failed).unwrap_or(0);
    }
}

/// What the page shows of the step in progress.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Live {
    pub step: &'static str,
    pub text: String,
    pub speed: Option<f64>,
    /// The last question to the model and its answer.
    pub prompt: String,
    pub answer: String,
}

/// The auto-tune of one running server.
#[derive(Default)]
pub struct Desk {
    job: Mutex<Option<Job>>,
    live: Mutex<Live>,
    task: Mutex<Option<tokio::task::AbortHandle>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Desk {
    pub fn new(job: Option<Job>) -> Self {
        Self { job: Mutex::new(job), ..Self::default() }
    }

    /// A search is on: the settings are its own until it ends.
    pub fn running(&self) -> bool {
        lock(&self.job).as_ref().is_some_and(Job::running)
    }

    /// For the state line of every page.
    pub fn brief(&self) -> Option<serde_json::Value> {
        let g = lock(&self.job);
        let j = g.as_ref().filter(|j| j.running())?;
        Some(json!({"at": j.trials.len() - 1, "of": j.wish.trials}))
    }

    fn job(&self) -> Option<Job> {
        lock(&self.job).clone()
    }

    fn change<T>(&self, f: impl FnOnce(&mut Job) -> T) -> Option<T> {
        lock(&self.job).as_mut().map(f)
    }

    fn step(&self, name: &'static str) {
        {
            let mut l = lock(&self.live);
            (l.step, l.speed) = (name, None);
            l.text.clear();
        }
        self.change(|j| j.step_ms = now_ms());
    }
}

// ── The search ─────────────────────────────────────────────────────

/// Take the search up where the start before this one left it. Called when
/// the port is open; `trouble` is why the settings asked for were given up.
pub fn resume(st: &Arc<AppState>, trouble: Option<&str>) {
    let Some(c) = st.settings.control() else { return };
    let desk = &st.settings.desk;
    let there = desk.change(|j| {
        if let Some(why) = trouble {
            j.lost(why, &c.plan.engine);
        }
    });
    match there {
        Some(()) => begin(st),
        None => c.host.settled(),
    }
}

fn begin(st: &Arc<AppState>) {
    let run = tokio::spawn(run(st.clone()));
    *lock(&st.settings.desk.task) = Some(run.abort_handle());
}

/// Start the server anew with the settings of trial `n`; `keep` saves them.
fn go(st: &AppState, c: &Control, n: usize, keep: bool) -> Result<(), &'static str> {
    let desk = &st.settings.desk;
    let Some(job) = desk.change(|j| {
        j.on = n;
        j.step_ms = now_ms();
        j.clone()
    }) else {
        return Err("no auto-tune");
    };
    lock(&desk.live).step = "load";
    c.again(Plan { model: c.plan.model.clone(), engine: job.trials[n].engine.clone(), trial: !keep, tuning: Some(Box::new(job)) })
}

async fn run(st: Arc<AppState>) {
    let Some(c) = st.settings.control() else { return };
    let desk = &st.settings.desk;
    let client = measure::Client {
        app: crate::build_router(st.clone()),
        model: st.model_id(),
        switch: crate::capabilities(&st)["thinking_switch"] == true,
        sent: Default::default(),
    };
    loop {
        let Some(job) = desk.job() else { return };
        match job.next() {
            Step::Measure | Step::Again => {
                desk.step("warm");
                let (n, runs) = (job.on, job.trials[job.on].measure.as_ref().map_or(0, |m| m.runs));
                let mark = format!("{}-{n}-{runs}", job.started_ms);
                let count = || (st.monitor.snapshot().totals.requests, client.sent.load(Ordering::Relaxed));
                let before = count();
                let (goal, people, room) = (job.wish.goal, job.limits.people, st.info.context_window);
                let got = measure::measure(&client, goal, people, room, &job.wish.lang, &mark, &desk.live).await;
                let after = count();
                let others = after.0.saturating_sub(before.0) > after.1 - before.1;
                let memory_mb = machine::card_memory_mb(&st).await;
                desk.change(|j| match got {
                    Ok(m) => {
                        let m = Measure {
                            memory_mb,
                            load_ms: c.load_ms,
                            context: st.info.context_window,
                            slots: st.slots.n_slots(),
                            api: cortiq_engine::gpu::active_device_label().and_then(|l| l.rsplit_once(" / ").map(|x| x.1.to_string())).unwrap_or_default(),
                            others,
                            ..m
                        };
                        let t = &mut j.trials[n];
                        t.measure = Some(match t.measure.take() {
                            Some(old) => old.with(m),
                            None => m,
                        });
                        t.state = State::Measured;
                    }
                    Err(e) => {
                        let t = &mut j.trials[n];
                        t.state = State::Failed;
                        t.error = Some(cut(&e, ERROR));
                    }
                });
            }
            Step::Listen => {
                desk.step("listen");
                let prompt = ideas::listen_prompt(&job.facts, job.wish.wishes.trim());
                let answer = ask(&client, desk, &prompt, 160).await;
                desk.change(|j| {
                    let found = ideas::heard(&j.facts, &j.wish.wishes, &answer);
                    j.heard = Some(found.is_some());
                    let Some(l) = found else { return };
                    // The form's own fields are never loosened by a guess.
                    j.limits.context = if j.wish.context.is_some() { j.limits.context.max(l.context) } else if l.context > 0 { l.context } else { j.limits.context };
                    j.limits.people = j.limits.people.max(l.people);
                    (j.limits.keep, j.limits.memory_mb) = (l.keep, l.memory_mb);
                });
            }
            Step::Ask => {
                desk.step("ask");
                let prompt = ideas::prompt(&job);
                let answer = ask(&client, desk, &prompt, ANSWER_TOKENS).await;
                desk.change(|j| {
                    let base = j.trials[j.best()].engine.clone();
                    let mut new = 0;
                    for (set, why) in ideas::parse(&answer).into_iter().take(4) {
                        let Some(engine) = ideas::over(&j.facts, &j.limits, j.start(), &base, &set) else { continue };
                        let idea = Idea { engine, from: Source::Model, why };
                        if j.fresh(&idea) && !j.queue.contains(&idea) {
                            j.queue.push(idea);
                            new += 1;
                        }
                    }
                    j.rounds += 1;
                    j.deaf = if new == 0 { j.deaf + 1 } else { 0 };
                    j.asked_at = j.known();
                });
            }
            Step::Try(idea) => {
                let n = desk.change(|j| {
                    j.queue.retain(|i| *i != idea);
                    j.trials.push(Trial { engine: idea.engine, from: idea.from, why: idea.why, ..Trial::default() });
                    j.trials.len() - 1
                });
                let _ = go(&st, c, n.unwrap_or(0), false);
                return;
            }
            Step::Go(n) => {
                // During the search the best one is started to be measured again.
                desk.change(|j| if j.running() { j.trials[n].state = State::Running });
                let _ = go(&st, c, n, false);
                return;
            }
            Step::Finish => {
                desk.change(|j| {
                    let failed = j.trials[0].state == State::Failed;
                    j.error = j.trials[0].error.clone();
                    j.end = Some(if failed { End::Failed } else { End::Done });
                    j.ended_ms = Some(now_ms());
                    j.queue.clear();
                });
            }
            Step::Rest => {
                lock(&desk.live).step = "";
                c.host.settled();
                return;
            }
        }
    }
}

/// A question to the model; what came before the deadline is the answer.
async fn ask(client: &measure::Client, desk: &Desk, prompt: &str, limit: usize) -> String {
    {
        let mut l = lock(&desk.live);
        l.prompt = prompt.to_string();
        l.answer.clear();
    }
    // A model that reasons whatever it is asked needs room for that first.
    let limit = if client.switch { limit } else { limit * 3 };
    let text = match client.send(Some(ideas::ROLE), prompt, measure::Take::Exact(limit), THINK, THINK, Some(&desk.live)).await {
        Ok(a) if a.text.trim().is_empty() => a.thought,
        Ok(a) => a.text,
        Err(e) => {
            tracing::warn!("auto-tune: the model gave no suggestions: {e}");
            String::new()
        }
    };
    lock(&desk.live).answer = text.clone();
    text
}

// ── The page's side ────────────────────────────────────────────────

pub fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/v1/cortiq/tuning", get(read).post(start))
        .route("/v1/cortiq/tuning/prompt", post(preview))
        .route("/v1/cortiq/tuning/stop", post(stop))
        .route("/v1/cortiq/tuning/apply", post(apply))
}

async fn describe(st: &AppState, refused: Option<&str>) -> serde_json::Value {
    let desk = &st.settings.desk;
    let mut v = json!({"start": st.settings.start(), "refused": refused, "now_ms": now_ms()});
    let Some(c) = st.settings.control() else { return v };
    v["possible"] = json!(st.remote.is_none());
    let Some(job) = desk.job() else {
        v["facts"] = json!(machine::facts(st, c).await);
        return v;
    };
    let first = job.job_ms(&job.trials[0]);
    let trials: Vec<serde_json::Value> = job
        .trials
        .iter()
        .map(|t| {
            let mut v = json!(t);
            v["gain"] = json!(first.zip(job.job_ms(t)).map(|(a, b)| a / b.max(1e-6)));
            v["sound"] = json!(job.sound(t));
            v["wrong"] = json!(job.changed_answers(t));
            if refused.is_some() && t.from == Source::Model {
                v["why"] = json!("");
            }
            v
        })
        .collect();
    let mut wish = json!(job.wish);
    // The person's words are not for the network.
    if refused.is_some() {
        wish["wishes"] = json!("");
    }
    let variants: Vec<_> = job.variants().into_iter().map(|(n, good)| json!({"trial": n, "for": good})).collect();
    v["facts"] = json!(job.facts);
    v["job"] = json!({
        "wish": wish, "limits": job.limits, "trials": trials, "on": job.on, "heard": job.heard, "rounds": job.rounds, "deaf": job.deaf >= DEAF,
        "end": job.end, "error": job.error, "kept": job.kept, "best": job.best(), "variants": variants,
        "started_ms": job.started_ms, "ended_ms": job.ended_ms, "step_ms": job.step_ms,
    });
    let live = lock(&desk.live).clone();
    v["live"] = if refused.is_none() { json!(live) } else { json!({"step": live.step, "speed": live.speed}) };
    v
}

async fn read(Extract(st): Extract<Arc<AppState>>, headers: HeaderMap, peer: Peer) -> Json<serde_json::Value> {
    Json(describe(&st, refusal(&st.settings, &headers, &peer)).await)
}

/// The form with its values in their ranges, or what is wrong with it.
fn tidy(mut w: Wish, facts: &Facts) -> Result<Wish, String> {
    if w.context.is_some_and(|n| n < 256 || n > facts.model_context) {
        return Err(format!("context: from 256 to {} tokens for this model", facts.model_context));
    }
    if w.people.is_some_and(|n| !(1..=16).contains(&n)) {
        return Err("people: from 1 to 16".into());
    }
    if !(1..=24).contains(&w.trials) {
        return Err("trials: from 1 to 24".into());
    }
    if let Some(a) = w.allow.iter().find(|a| !matches!(a.as_str(), "vision" | "attention")) {
        return Err(format!("allow: vision or attention, not {a}"));
    }
    w.wishes = cut(w.wishes.trim(), WISHES);
    Ok(w)
}

/// `POST /v1/cortiq/tuning/prompt`: the model's task for these wishes, as it
/// would be sent now.
async fn preview(Extract(st): Extract<Arc<AppState>>, headers: HeaderMap, peer: Peer, Json(w): Json<Wish>) -> Response {
    if let Some(why) = refusal(&st.settings, &headers, &peer) {
        return forbidden(why);
    }
    let Some(c) = st.settings.control() else { return forbidden("fixed") };
    let facts = machine::facts(&st, c).await;
    match tidy(w, &facts) {
        Ok(w) => Json(json!({"prompt": ideas::prompt(&Job::new(w, facts, c.plan.engine.clone()))})).into_response(),
        Err(e) => refuse(StatusCode::BAD_REQUEST, &e),
    }
}

/// `POST /v1/cortiq/tuning`: begin a search.
async fn start(Extract(st): Extract<Arc<AppState>>, headers: HeaderMap, peer: Peer, Json(w): Json<Wish>) -> Response {
    if let Some(why) = refusal(&st.settings, &headers, &peer) {
        return forbidden(why);
    }
    let Some(c) = st.settings.control() else { return forbidden("fixed") };
    if st.remote.is_some() {
        return refuse(StatusCode::CONFLICT, "auto-tune does not run a model split between computers (--peer)");
    }
    let facts = machine::facts(&st, c).await;
    let w = match tidy(w, &facts) {
        Ok(w) => w,
        Err(e) => return refuse(StatusCode::BAD_REQUEST, &e),
    };
    {
        let mut g = lock(&st.settings.desk.job);
        if g.as_ref().is_some_and(Job::running) {
            return refuse(StatusCode::CONFLICT, "auto-tune is already running");
        }
        *g = Some(Job::new(w, facts, c.plan.engine.clone()));
    }
    *lock(&st.settings.desk.live) = Live::default();
    begin(&st);
    (StatusCode::ACCEPTED, Json(describe(&st, None).await)).into_response()
}

/// `POST /v1/cortiq/tuning/stop`: end the search and bring the settings back
/// that were there before it.
async fn stop(Extract(st): Extract<Arc<AppState>>, headers: HeaderMap, peer: Peer) -> Response {
    if let Some(why) = refusal(&st.settings, &headers, &peer) {
        return forbidden(why);
    }
    let desk = &st.settings.desk;
    if !desk.running() {
        return refuse(StatusCode::CONFLICT, "no auto-tune is running");
    }
    if st.settings.control().is_some_and(Control::closing) {
        return refuse(StatusCode::CONFLICT, "the server is starting again; stop it in a moment");
    }
    // The answer in progress goes with the task.
    if let Some(t) = lock(&desk.task).take() {
        t.abort();
    }
    desk.change(|j| {
        if j.trials[j.on].state == State::Running {
            // Its half of a measurement says nothing.
            if j.trials[j.on].measure.is_some() || j.on == 0 {
                j.trials[j.on].state = State::Measured;
            } else {
                j.trials.truncate(j.on);
            }
        }
        (j.end, j.ended_ms) = (Some(End::Stopped), Some(now_ms()));
        j.queue.clear();
    });
    begin(&st);
    (StatusCode::ACCEPTED, Json(describe(&st, None).await)).into_response()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Apply {
    trial: usize,
}

/// `POST /v1/cortiq/tuning/apply`: keep a variant. The one that runs is only
/// saved; another one, and the settings of before, take a start.
async fn apply(Extract(st): Extract<Arc<AppState>>, headers: HeaderMap, peer: Peer, Json(a): Json<Apply>) -> Response {
    if let Some(why) = refusal(&st.settings, &headers, &peer) {
        return forbidden(why);
    }
    let Some(c) = st.settings.control() else { return forbidden("fixed") };
    let desk = &st.settings.desk;
    let Some(job) = desk.job().filter(|j| !j.running()) else {
        return refuse(StatusCode::CONFLICT, "auto-tune has no result yet");
    };
    let n = a.trial;
    if job.trials.get(n).is_none_or(|t| t.state == State::Failed) {
        return refuse(StatusCode::BAD_REQUEST, "no such variant, or it did not work");
    }
    let mut v = json!({});
    if job.on != n {
        // The settings of before are written down only over a variant that was.
        let keep = n != 0 || job.saved;
        desk.change(|j| (j.kept, j.saved) = (Some(n), n != 0));
        if let Err(e) = go(&st, c, n, keep) {
            return refuse(StatusCode::CONFLICT, e);
        }
        v["restarting"] = json!(true);
    } else {
        if n != 0
            && let Err(e) = c.host.keep(&c.plan.model, &job.trials[n].engine)
        {
            v["not_saved"] = json!(e);
        }
        desk.change(|j| (j.kept, j.saved) = (Some(n), n != 0));
    }
    let mut d = describe(&st, None).await;
    if let (Some(d), Some(v)) = (d.as_object_mut(), v.as_object()) {
        d.extend(v.clone());
    }
    Json(d).into_response()
}

#[cfg(test)]
mod tests;
