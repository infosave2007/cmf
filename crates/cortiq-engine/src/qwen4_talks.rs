//! Several conversations on one Qwen4 card (`serve --slots`, `CMF_QWEN_TALKS`): who has the card, and whose tokens go in the
//! next window.
//!
//! Every slot of the server has a `State` of its own and a seat on the card (`Seat`); the device itself (`Dev`) is one. A
//! prompt, a round of a conversation that is answered alone, a score take the whole device for a call: they stand in a line
//! (`Seat::enter`, `Back`). The tokens of conversations that are answered at the same time go in common windows
//! instead: each posts its `Step`, whoever finds a window due runs it for all (`Seat::step`), and every conversation then
//! draws from its own rows on its own thread and says how many of them stand (`Seat::keep`). The next one on the card
//! settles them first.

use super::*;
use crate::gpu_cuda::qwen4::talks::{MOST, NO_GRAPH, Rows, Want, talks_asked};
use crate::gpu_cuda::qwen4::dflash::Drafted;
use crate::gpu_cuda::qwen4::{Dev, DraftDraw, Penalty, Read, TopAsk};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

/// A conversation's next token and what it wants of the window.
pub(super) struct Step {
    pub pos: usize,
    pub anchor: u32,
    /// Drafts of its own (a copy it follows); empty: the MTP head's, `kmax` at the most.
    pub drafts: Vec<u32>,
    pub kmax: usize,
    /// How the block drafter's drafts are drawn (`Dev::flash_draft`), and how many a request still takes.
    pub draw: Option<DraftDraw>,
    pub budget: usize,
    /// The last tokens, `anchor` among them: they pick the draft's vocabulary.
    pub recent: Vec<u32>,
    /// The tokens before `anchor` the n-gram tables hash.
    pub tail: Vec<u32>,
    pub ask: Option<TopAsk>,
    /// Its penalties, where the card cuts the rows for `ask`; the drafts are the window's to add.
    pub pen: Option<Penalty>,
    /// It draws from whole rows.
    pub whole: bool,
}

pub(super) enum Said {
    /// Its rows start at `row0` of the window: `anchor`'s, then the drafts'; `ids`: the most likely token after each.
    /// `drawn`: what each draft was drawn from, where they were drawn. `head`: they are the MTP head's.
    Rows { row0: usize, drafts: Vec<u32>, ids: Vec<u32>, drawn: Vec<crate::sampler::Sparse>, head: bool },
    /// Not in a common window: it takes the card alone.
    Alone,
    Failed(String),
}

/// What a window reads of the model, the same whoever runs it.
pub(super) struct Model<'a> {
    pub globals: &'a Globals,
    pub layers: &'a [Layer],
    pub cfg: &'a Cfg,
    pub head: Option<&'a MtpHead>,
    pub pool: Option<&'a Pool>,
}

#[derive(Default)]
struct Inner {
    /// None: somebody has it (`out`), nobody has made it yet, or it is lost (`dead`).
    dev: Option<Dev>,
    out: bool,
    dead: bool,
    /// The states the card holds, and whether common windows run on it.
    talks: usize,
    joins: bool,
    /// How many `State`s sit on each seat, and whose state the card holds there.
    seats: Vec<usize>,
    owner: Vec<u64>,
    uids: u64,
    /// Those who wait for the whole card, in order.
    line: VecDeque<u64>,
    tickets: u64,
    /// The steps that wait for a window: the seat and since when.
    steps: Vec<(usize, Instant, Step)>,
    said: Vec<Option<Said>>,
    /// Conversations with rows in the last window, and what those that have drawn keep of them.
    open: usize,
    marks: Vec<(usize, usize)>,
    /// When a conversation last asked for a token or was given the rows of one.
    last: Vec<Option<Instant>>,
    /// A window takes about so long, and when the last one was through.
    pass: Duration,
    ended: Option<Instant>,
    /// The last on the card was a window: those in the line go first.
    window_last: bool,
    /// Prompts of those in the line: whoever reads one takes them along (`read_beside`), where the card does so (`reads`).
    waits: Vec<Wait>,
    reads: bool,
    /// The last logits of prompts read that way, by whose they are.
    read: Vec<(u64, Vec<f32>)>,
    /// The card has the MTP head.
    mtp: bool,
    /// Whether drafts pay in windows of so many conversations, and the last window: since when, of how many, drafted or
    /// not, and whether it was a graph started again.
    pace: [Pace; MOST + 1],
    began: Option<(Instant, usize, bool, bool)>,
}

/// Tokens that stood and milliseconds of the common windows of one number of conversations, without the drafters' drafts
/// `[0]` and with them `[1]`. A drafted window is longer: its conversations' drafts take a pass of the drafter (one for all
/// of them where it can, `drafts_together`), and it has more rows. Whether the tokens that stand make up for it goes by the
/// text and by how many share the window (an A100, essays, `q4tp`: two together 195 tok/s with drafts and 226 without, four
/// 260 and 292), so both ways are timed, the faster one is kept, and the other tried again now and then.
#[derive(Clone, Copy, Default)]
struct Pace {
    tokens: [f64; 2],
    ms: [f64; 2],
    seen: [u32; 2],
    /// Windows left out of the count while their graphs were being recorded.
    spared: [u32; 2],
    /// The way of the windows in hand, how many more of them, and whether they are a try; the windows of the last long stretch.
    way: usize,
    left: u32,
    trying: bool,
    stretch: u32,
}

impl Pace {
    /// Windows of a try, and the shortest and the longest stretch of the faster way between two tries.
    const TRY: u32 = 8;
    const HOLD: (u32, u32) = (128, 512);
    /// Most windows of a way left out for their graphs (each shape of a window has its own).
    const SPARE: u32 = 40;

    /// Whether the next window drafts.
    fn next(&mut self) -> bool {
        if self.left == 0 {
            let best = usize::from(self.rate(1) >= self.rate(0));
            (self.way, self.left, self.trying) = if self.seen.contains(&0) {
                (usize::from(self.seen[1] == 0), Self::TRY, true)
            } else if self.trying {
                self.stretch = if self.stretch > 0 && best != self.way { (self.stretch * 2).min(Self::HOLD.1) } else { Self::HOLD.0 };
                (best, self.stretch, false)
            } else {
                (1 - self.way, Self::TRY, true)
            };
        }
        self.left -= 1;
        self.way == 1
    }

    fn rate(&self, way: usize) -> f64 {
        self.tokens[way] / self.ms[way].max(1e-9)
    }

    /// A window of way `drafted` gave `tokens` in `ms`, from its start to the next one's; `graph`: a recorded one.
    fn note(&mut self, drafted: bool, tokens: usize, ms: f64, graph: bool) {
        let w = usize::from(drafted);
        if !graph && self.spared[w] < Self::SPARE {
            self.spared[w] += 1;
            self.left += u32::from(self.trying && self.way == w);
            return;
        }
        // (a thread that slept: one long window is not the way's fault)
        let ms = if self.seen[w] > 0 { ms.min(3.0 * self.ms[w]) } else { ms };
        self.seen[w] = (self.seen[w] + 1).min(16);
        let part = 1.0 / f64::from(self.seen[w]);
        self.tokens[w] += (tokens as f64 - self.tokens[w]) * part;
        self.ms[w] += (ms - self.ms[w]) * part;
    }

    /// A prompt was read: another text may follow, the next try comes soon.
    fn fresh(&mut self) {
        self.stretch = 0;
        self.left = self.left.min(Self::HOLD.0);
    }
}

/// `CMF_QWEN_TALKS_PACE=0`: common windows draft whenever they can.
fn pace_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_TALKS_PACE").map_or(true, |v| v.trim() != "0"))
}

/// A prompt, or the next part of one, that waits for the card.
struct Wait {
    talk: usize,
    uid: u64,
    pos0: usize,
    /// The tokens before it the n-gram tables hash.
    tail: Vec<u32>,
    ids: Vec<u32>,
    want: bool,
}

/// The fewest tokens of a prompt read beside others (fewer go the way of a decode step), and the most of all of them together
/// beside the first one's.
const READ_MIN: usize = 16;
const READ_MOST: usize = 16384;

pub(super) struct Card {
    /// The model, and the card of a server's copy of it (`serve --gpus N`: a slot's thread is pinned to its card).
    model: (usize, Option<usize>),
    q: Mutex<Inner>,
    bell: Condvar,
}

static CARDS: Mutex<Vec<Weak<Card>>> = Mutex::new(Vec::new());

/// A `State`'s place on the card.
pub(super) struct Seat {
    card: Arc<Card>,
    talk: usize,
    uid: u64,
}

/// What `Seat::enter` found.
pub(super) enum Entered {
    Dev(Box<Dev>),
    /// Nobody has made the device: it is this one's to make.
    Make,
    Dead,
    /// Its prompt has been read beside another one: the last logits (empty: none were asked for).
    Read(Vec<f32>),
}

/// `CMF_QWEN_TALKS_LOG=1`: where the time of the common windows goes, a line every 64 of them.
fn log_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_TALKS_LOG").is_ok_and(|v| v.trim() == "1"))
}

/// Milliseconds of 64 windows: between two of them, inside, of that before the launch and launching; the rows' way to
/// their conversations; and from there to the next step, which is the draw and the answer's stream.
#[derive(Default)]
struct Told {
    windows: usize,
    rows: usize,
    talks: usize,
    gap: f64,
    inside: f64,
    before: f64,
    launch: f64,
    peek: f64,
    draw: (usize, f64),
    replays: usize,
    drafted: usize,
    parts: [f64; 3],
    /// Tokens the windows gave.
    stood: usize,
}

static TOLD: Mutex<Option<Told>> = Mutex::new(None);

fn tell(f: impl FnOnce(&mut Told)) {
    if !log_on() {
        return;
    }
    let mut t = TOLD.lock().unwrap_or_else(|e| e.into_inner());
    let t = t.get_or_insert_default();
    f(t);
    if t.windows == 64 {
        let n = 64.0;
        eprintln!(
            "qwen4 cuda: 64 common windows ({} with drafts): {:.1} rows of {:.1} conversations, {:.2} tokens; {:.2} ms between, {:.2} inside ({:.2} before the launch, {:.2} launching, {} as a graph again: inputs {:.2}, n-gram rows {:.2}, the graph {:.2}); rows out {:.2}, draw and stream {:.2} a conversation",
            t.drafted, t.rows as f64 / n, t.talks as f64 / n, t.stood as f64 / n, t.gap / n, t.inside / n, t.before / n, t.launch / n, t.replays, t.parts[0] / n, t.parts[1] / n, t.parts[2] / n, t.peek / n, t.draw.1 / t.draw.0.max(1) as f64
        );
        *t = Told::default();
    }
}

impl Inner {
    fn settled(&self) -> bool {
        !self.out && self.marks.len() == self.open
    }

    /// A conversation that asked within this time is likely to ask again.
    fn window(&self) -> Duration {
        self.pass * 2 + Duration::from_millis(20)
    }

    fn lately(&self, t: usize) -> bool {
        self.last[t].is_some_and(|l| l.elapsed() < self.window())
    }

    /// How long the steps that wait are to wait on for others that are likely to come.
    fn left(&self) -> Duration {
        let Some(first) = self.steps.iter().map(|s| s.1).min() else { return Duration::from_millis(5) };
        if self.steps.len() >= MOST || (0..self.last.len()).all(|t| !self.lately(t) || self.steps.iter().any(|s| s.0 == t)) {
            return Duration::ZERO;
        }
        let patience = (self.pass / 4).clamp(Duration::from_micros(300), Duration::from_millis(25));
        patience.saturating_sub(self.ended.map_or(first, |e| e.max(first)).elapsed())
    }
}

/// Whoever has the device and does not bring it back (a panic) leaves the card to nobody.
struct Out<'a>(&'a Card, bool);

impl Drop for Out<'_> {
    fn drop(&mut self) {
        if !self.1 {
            let mut q = self.0.lock();
            (q.out, q.dead) = (false, true);
            drop(q);
            self.0.bell.notify_all();
        }
    }
}

impl Card {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.q.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(&self, q: MutexGuard<'a, Inner>, t: Duration) -> MutexGuard<'a, Inner> {
        self.bell.wait_timeout(q, t).unwrap_or_else(|e| e.into_inner()).0
    }

    /// The window that is due, for all whose steps wait.
    fn lead<'a>(&'a self, mut q: MutexGuard<'a, Inner>, m: &Model) -> MutexGuard<'a, Inner> {
        let Some(mut dev) = q.dev.take() else {
            q.dead = true;
            return q;
        };
        q.out = true;
        let gap = q.ended.map_or(0.0, |e| e.elapsed().as_secs_f64() * 1e3).min(100.0);
        let marks = std::mem::take(&mut q.marks);
        q.open = 0;
        let n = q.steps.len().min(MOST);
        let mut steps: Vec<(usize, Step)> = q.steps.drain(..n).map(|(t, _, s)| (t, s)).collect();
        let now = Instant::now();
        let before = q.began.take();
        if let Some((since, of, drafted, graph)) = before.filter(|_| q.window_last) {
            q.pace[of].note(drafted, marks.iter().map(|m| m.1).sum(), (now - since).as_secs_f64() * 1e3, graph);
        }
        let drafter = |s: &Step| s.drafts.is_empty() && s.budget > 0 && (dev.flash_len() > 0 && !dev.flash_behind() || s.kmax > 0 && dev.has_mtp());
        let drafts = pace_on() && steps.iter().any(|(_, s)| drafter(s));
        let mut rest = false;
        if drafts {
            let on = q.pace[n].next();
            rest = !on;
            q.began = Some((now, n, on, false));
            if !on {
                for (_, s) in steps.iter_mut().filter(|(_, s)| s.drafts.is_empty()) {
                    (s.budget, s.kmax) = (0, 0);
                }
            }
        }
        // in one order whoever came first: a window's graph stands for the places of its rows
        steps.sort_unstable_by_key(|s| s.0);
        let talks: Vec<usize> = steps.iter().map(|s| s.0).collect();
        drop(q);
        let mut out = Out(self, false);
        let t0 = Instant::now();
        let r = window(&mut dev, &marks, steps, rest, m);
        tell(|t| {
            t.windows += 1;
            t.stood += marks.iter().map(|m| m.1).sum::<usize>();
            t.talks += talks.len();
            t.gap += gap;
            t.inside += t0.elapsed().as_secs_f64() * 1e3;
            t.launch += dev.launch_ms;
            t.replays += usize::from(dev.joint_replayed());
            for (a, b) in t.parts.iter_mut().zip(dev.joint_spent()) {
                *a += b;
            }
        });
        if let Err(e) = &r {
            host_fallback_or_exit(e);
        }
        let mut q = self.lock();
        out.1 = true;
        q.out = false;
        q.window_last = true;
        q.pass = (q.pass * 3 + t0.elapsed()) / 4;
        q.ended = Some(Instant::now());
        for &t in &talks {
            q.last[t] = q.ended;
        }
        match r {
            Ok(said) => {
                if let Some(b) = &mut q.began {
                    b.3 = dev.joint_replayed();
                }
                q.dev = Some(dev);
                for (t, s) in said {
                    q.open += usize::from(matches!(s, Said::Rows { .. }));
                    q.said[t] = Some(s);
                }
            }
            Err(e) => {
                q.dead = true;
                for t in talks {
                    q.said[t] = Some(Said::Failed(e.clone()));
                }
            }
        }
        self.bell.notify_all();
        q
    }
}

/// The block drafter's drafts for all of `steps` that want them, out of one pass, where the card has one (`Dev::flash_joins`):
/// whose they are, and what `Dev::flash_draft` gives. The others are drafted for one after another.
fn drafts_together(dev: &mut Dev, steps: &[(usize, Step)], h: usize, embed: &dyn Fn(u32, &mut [f32])) -> Vec<(usize, Drafted)> {
    if !dev.flash_joins() || dev.flash_behind() {
        return Vec::new();
    }
    // every conversation's share of the rows as `window` counts it, were each to fill its own
    let (mut rows, mut rest, mut wants) = (MOST, steps.len(), Vec::new());
    for (t, s) in steps {
        let most = (rows / rest).max(1);
        rest -= 1;
        if dev.pos_of(*t) != s.pos || !dev.reaches(s.pos + most, most) {
            continue;
        }
        let k = if s.drafts.is_empty() { dev.flash_len().min(most - 1).min(s.budget) } else { 0 };
        rows -= 1 + if k > 0 { k } else { s.drafts.len().min(most - 1) };
        if k > 0 {
            let mut emb = vec![0f32; h];
            embed(s.anchor, &mut emb);
            wants.push(Want { talk: *t, anchor: s.anchor, pos: s.pos, kmax: k, recent: &s.recent, draw: s.draw.as_ref(), emb });
        }
    }
    if wants.len() < 2 {
        return Vec::new();
    }
    let made = match dev.flash_joint(&wants) {
        Ok(made) => made,
        Err(e) => {
            eprintln!("qwen4 cuda: the DFlash drafter failed ({e}); it stays off");
            dev.flash_off();
            return Vec::new();
        }
    };
    if check_mode() == 1 {
        // the same blocks one after another
        for (w, j) in wants.iter().zip(&made) {
            let (mut out, mut conf, mut dist) = (Vec::new(), Vec::new(), Vec::new());
            let one = dev.select(w.talk).and_then(|()| dev.flash_draft(w.anchor, &w.emb, w.pos, w.kmax, w.recent, w.draw, &mut out, &mut conf, &mut dist));
            let far = j.iter().flat_map(|j| j.1.iter().zip(&conf)).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let ids = j.as_ref().map(|j| &j.0);
            eprintln!("talks check: {} drafts of conversation {} at {}: alone {one:?} {out:?}, together {ids:?}, shares {far:.4} apart at most", w.kmax, w.talk, w.pos);
        }
    }
    wants.iter().map(|w| w.talk).zip(made).filter_map(|(t, d)| Some((t, d?))).collect()
}

/// The marks of the window before, then one window of `steps`. `rest`: the block drafter has no part in it.
fn window(dev: &mut Dev, marks: &[(usize, usize)], steps: Vec<(usize, Step)>, rest: bool, m: &Model) -> Result<Vec<(usize, Said)>, String> {
    let t0 = Instant::now();
    for &(t, n) in marks {
        // (a drafter that has nothing to do in this window takes its rows up later, eight at a time)
        dev.select(t)?;
        dev.flash_rest(rest);
        dev.settle_part(t, n)?;
    }
    let (g, h) = (m.globals, m.cfg.hidden);
    let embed = |id: u32, row: &mut [f32]| {
        if (id as usize) < g.embed.rows() {
            g.embed.row_f32(id as usize, row);
        }
    };
    let (mut said, mut go): (Vec<(usize, Said)>, Vec<(usize, Step, Vec<u32>)>) = (Vec::new(), Vec::new());
    let (mut rows, mut rest, mut from) = (MOST, steps.len(), Vec::new());
    let mut ready = drafts_together(dev, &steps, h, &embed);
    for (t, mut s) in steps {
        let most = (rows / rest).max(1);
        rest -= 1;
        if dev.pos_of(t) != s.pos || !dev.reaches(s.pos + most, most) {
            said.push((t, Said::Alone));
            continue;
        }
        s.drafts.truncate(most - 1);
        let (mut drawn, mut by_head) = (Vec::new(), false);
        let sharp = s.draw.as_ref().map_or(1.0, |d| d.sharp);
        let kflash = dev.flash_len().min(most - 1).min(s.budget);
        if let Some(i) = ready.iter().position(|r| r.0 == t) {
            let (mut out, conf, dist) = ready.swap_remove(i).1;
            out.truncate(flash_keep(&conf, &dist, sharp));
            (s.drafts, drawn) = (out, dist);
        } else if s.drafts.is_empty() && kflash > 0 && !dev.flash_behind() {
            dev.select(t)?;
            let (mut row, mut conf, mut out) = (vec![0f32; h], Vec::new(), Vec::new());
            embed(s.anchor, &mut row);
            match dev.flash_draft(s.anchor, &row, s.pos, kflash, &s.recent, s.draw.as_ref(), &mut out, &mut conf, &mut drawn) {
                Ok(true) => {
                    out.truncate(flash_keep(&conf, &drawn, sharp));
                    s.drafts = out;
                }
                Ok(false) => {}
                Err(e) => {
                    eprintln!("qwen4 cuda: the DFlash drafter failed ({e}); it stays off");
                    dev.flash_off();
                }
            }
        }
        let kmax = s.kmax.min(most - 1);
        if s.drafts.is_empty()
            && kmax > 0
            && let Some(head) = m.head
            && dev.has_mtp()
        {
            dev.select(t)?;
            let mut out = Vec::new();
            match dev.draft(&head.layer, &embed, s.anchor, s.pos, kmax, &s.recent, &mut out) {
                Ok(true) => (s.drafts, by_head) = (out, true),
                Ok(false) => {}
                Err(e) => {
                    eprintln!("qwen4 cuda: the MTP head failed ({e}); it stays off");
                    dev.mtp_off();
                }
            }
        }
        if let Err(e) = dev.room(t, s.pos + 1 + s.drafts.len()) {
            said.push((t, Said::Failed(e)));
            continue;
        }
        let ids: Vec<u32> = std::iter::once(s.anchor).chain(s.drafts.iter().copied()).collect();
        if let Some(p) = &mut s.pen {
            p.held.clone_from(&s.drafts);
        }
        rows -= ids.len();
        go.push((t, s, ids));
        from.push((drawn, by_head));
    }
    if go.is_empty() {
        return Ok(said);
    }
    let no_ple = std::env::var_os("CMF_QWEN_NO_PLE").is_some();
    if !no_ple && !ple_host_pinned() && !PLE_IN_RAM.load(std::sync::atomic::Ordering::Relaxed) {
        for (_, s, ids) in &go {
            ple_prefetch_min(m.layers, m.cfg, &s.tail, ids, 1);
        }
    }
    let n: usize = go.iter().map(|g| g.2.len()).sum();
    let mut emb = vec![0f32; n * h];
    for (row, &id) in emb.chunks_exact_mut(h).zip(go.iter().flat_map(|g| &g.2)) {
        embed(id, row);
    }
    let parts: Vec<Rows> = go.iter().map(|(t, s, ids)| Rows { talk: *t, pos0: s.pos, n: ids.len(), ask: s.ask, pen: s.pen.as_ref(), whole: s.whole }).collect();
    let ple = |li: usize| -> Vec<Vec<f32>> {
        if no_ple {
            return Vec::new();
        }
        let parts: Vec<(&[u32], &[u32])> = go.iter().map(|(_, s, ids)| (&s.tail[..], &ids[..])).collect();
        ple_rows_beside(&m.layers[li], m.cfg, &parts, m.pool)
    };
    let mut ids = Vec::new();
    tell(|t| {
        t.before += t0.elapsed().as_secs_f64() * 1e3;
        t.rows += n;
        t.drafted += usize::from(n > go.len());
    });
    if check_mode() == 3 {
        // the window as launches one by one, then as a graph once it has one: the same rows, bit for bit
        let mut buf = Vec::new();
        let mut rows = |dev: &mut Dev| (0..n).map(|r| dev.window_row(r, &mut buf).map(<[f32]>::to_vec)).collect::<Result<Vec<_>, _>>();
        NO_GRAPH.store(true, std::sync::atomic::Ordering::Relaxed);
        let plain = dev.joint(m.layers, &emb, &ple, &parts, &mut ids);
        NO_GRAPH.store(false, std::sync::atomic::Ordering::Relaxed);
        plain?;
        let one = rows(dev)?;
        for run in 0..3 {
            for g in &go {
                dev.settle_part(g.0, 0)?;
            }
            dev.joint(m.layers, &emb, &ple, &parts, &mut ids)?;
            let two = rows(dev)?;
            let off = one.iter().flatten().zip(two.iter().flatten()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let far = one.iter().flatten().zip(two.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            eprintln!("talks check: {n} rows of {} conversations again, run {run}: {off} other values, {far:.4} apart at most; {} graphs", go.len(), dev.joint_graphs());
        }
    } else {
        dev.joint(m.layers, &emb, &ple, &parts, &mut ids)?;
    }
    if (1..3).contains(&check_mode()) {
        check(dev, m, &go, &emb, &ids)?;
        dev.joint(m.layers, &emb, &ple, &parts, &mut ids)?;
    }
    if ids.len() != n {
        return Err("qwen4 cuda: a common window came back short".into());
    }
    let mut row0 = 0;
    for ((t, s, own), (drawn, head)) in go.into_iter().zip(from) {
        let k = own.len();
        said.push((t, Said::Rows { row0, drafts: s.drafts, ids: ids[row0..row0 + k].to_vec(), drawn, head }));
        row0 += k;
    }
    Ok(said)
}

/// `CMF_QWEN_TALKS_CHECK=1`: every common window's rows, and those of prompts read together, against the same tokens run alone (slow). `=2`: the rows
/// run alone against themselves with inputs a last bit or two apart, which is how far rounding alone takes them. `=3`: every
/// common window as launches one by one against the same window as a graph, which has to give the same bits.
fn check_mode() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_TALKS_CHECK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Leaves no rows open: the window runs again after it.
fn check(dev: &mut Dev, m: &Model, go: &[(usize, Step, Vec<u32>)], emb: &[f32], ids: &[u32]) -> Result<(), String> {
    let h = m.cfg.hidden;
    let mut buf = Vec::new();
    let mut rows: Vec<Vec<f32>> = (0..ids.len()).map(|r| dev.window_row(r, &mut buf).map(<[f32]>::to_vec)).collect::<Result<_, _>>()?;
    for g in go {
        dev.settle_part(g.0, 0)?;
    }
    let mut row0 = 0;
    for (t, s, own) in go {
        dev.select(*t)?;
        let ple = |li: usize| ple_rows_of(m.layers, m.cfg, &s.tail, own, m.pool, Some(li)).into_iter().nth(li).unwrap_or_default();
        let mut alone = Vec::new();
        dev.rows_ahead(false, None, None);
        let mut ids = ids[row0..row0 + own.len()].to_vec();
        if check_mode() == 2 {
            let off: Vec<f32> = emb[row0 * h..(row0 + own.len()) * h].iter().enumerate().map(|(i, v)| if i % 3 == 0 { v * (1.0 + 2.4e-7) } else { *v }).collect();
            dev.spec(m.layers, &off, &ple, s.pos, &mut ids)?;
            for r in 0..own.len() {
                rows[row0 + r] = dev.window_row(r, &mut buf)?.to_vec();
            }
            dev.drop_window();
            dev.rows_ahead(false, None, None);
        }
        dev.spec(m.layers, &emb[row0 * h..(row0 + own.len()) * h], &ple, s.pos, &mut alone)?;
        for r in 0..own.len() {
            let one = dev.window_row(r, &mut buf)?;
            let two = &rows[row0 + r];
            let far = one.iter().zip(two).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let mean = one.iter().zip(two).map(|(a, b)| f64::from((a - b).abs())).sum::<f64>() / one.len() as f64;
            let (a, b) = (alone[r] as usize, ids[r] as usize);
            eprintln!(
                "talks check: {} of {} rows, conversation {t} at {} row {r}: logits apart by {mean:.4} on average, {far:.3} at most; best {a} / {b}, ahead by {:.3} / {:.3}",
                own.len(),
                rows.len(),
                s.pos,
                one[a] - one[b],
                two[b] - two[a]
            );
        }
        dev.drop_window();
        row0 += own.len();
    }
    Ok(())
}

/// A seat on the card of this model, where the server has asked for several conversations (`CMF_QWEN_TALKS`). `None`: the
/// `State` has a device of its own.
pub(super) fn sit(globals: &Globals, layers: &[Layer]) -> Option<Seat> {
    if talks_asked() < 2 || globals.looped.is_some() || layers.iter().any(|l| l.latent.is_some()) || cuda_check_on() {
        return None;
    }
    let model = (Arc::as_ptr(&model_of(layers)?) as usize, crate::gpu::pinned_device());
    let mut cards = CARDS.lock().unwrap_or_else(|e| e.into_inner());
    cards.retain(|c| c.strong_count() > 0);
    let card = match cards.iter().filter_map(Weak::upgrade).find(|c| c.model == model) {
        Some(c) => c,
        None => {
            let n = talks_asked();
            let q = Inner {
                talks: n,
                seats: vec![0; n],
                owner: vec![0; n],
                said: (0..n).map(|_| None).collect(),
                last: vec![None; n],
                pass: Duration::from_millis(5),
                ..Inner::default()
            };
            let c = Arc::new(Card { model, q: Mutex::new(q), bell: Condvar::new() });
            cards.push(Arc::downgrade(&c));
            c
        }
    };
    let mut q = card.lock();
    q.uids += 1;
    let uid = q.uids;
    // (more `State`s than seats share them: whoever comes back to a seat another one had reads its tokens again)
    let talk = (0..q.seats.len()).min_by_key(|&t| q.seats[t])?;
    q.seats[talk] += 1;
    drop(q);
    Some(Seat { card, talk, uid })
}

impl Drop for Seat {
    fn drop(&mut self) {
        let mut q = self.card.lock();
        q.seats[self.talk] -= 1;
        if q.seats[self.talk] == 0 {
            q.last[self.talk] = None;
        }
    }
}

impl Seat {
    /// Others are answered now: this one's token goes in a window with theirs. `alone`: in one of its own as well.
    pub(super) fn beside(&self, alone: bool) -> bool {
        let mut q = self.card.lock();
        q.last[self.talk] = Some(Instant::now());
        let others = alone || q.out || !q.steps.is_empty() || !q.line.is_empty() || (0..q.last.len()).any(|t| t != self.talk && q.lately(t));
        q.joins && !q.dead && self.talk < q.talks && q.owner[self.talk] == self.uid && others
    }

    /// Before `enter`: the prompt it comes with, for whoever reads one meanwhile.
    pub(super) fn offer(&self, history: &[u32], ids: &[u32], pos0: usize, want: bool, cfg: &Cfg) {
        let mut q = self.card.lock();
        if !q.reads || ids.len() < READ_MIN || self.talk >= q.talks {
            return;
        }
        let tail = history[history.len().saturating_sub(cfg.ngram_size)..].to_vec();
        q.waits.push(Wait { talk: self.talk, uid: self.uid, pos0, tail, ids: ids.to_vec(), want });
        drop(q);
        self.card.bell.notify_all();
    }

    /// The card to take others' prompts from, and this one's place on it.
    pub(super) fn place(&self) -> (Arc<Card>, usize) {
        (self.card.clone(), self.talk)
    }

    pub(super) fn has_mtp(&self) -> bool {
        self.card.lock().mtp
    }

    /// The whole card, once those before in the line are through; `Back` gives it back.
    pub(super) fn enter(&self) -> Entered {
        let card = &*self.card;
        let mut q = card.lock();
        q.tickets += 1;
        let mine = q.tickets;
        q.line.push_back(mine);
        loop {
            if let Some(i) = q.read.iter().position(|r| r.0 == self.uid) {
                q.line.retain(|&t| t != mine);
                let logits = q.read.swap_remove(i).1;
                drop(q);
                card.bell.notify_all();
                return Entered::Read(logits);
            }
            if q.dead {
                q.line.retain(|&t| t != mine);
                q.waits.retain(|w| w.uid != self.uid);
                return Entered::Dead;
            }
            if q.settled() && q.line.front() == Some(&mine) && (q.steps.is_empty() || q.window_last || !q.left().is_zero()) {
                break;
            }
            q = card.wait(q, Duration::from_millis(2));
        }
        q.line.pop_front();
        q.waits.retain(|w| w.uid != self.uid);
        q.out = true;
        q.window_last = false;
        q.pace.iter_mut().for_each(Pace::fresh);
        let marks = std::mem::take(&mut q.marks);
        q.open = 0;
        // (seats past the states a card has room for share its last one)
        let talk = self.talk.min(q.talks.max(1) - 1);
        let same = std::mem::replace(&mut q.owner[talk], self.uid) == self.uid;
        let dev = q.dev.take();
        drop(q);
        let Some(mut dev) = dev else { return Entered::Make };
        let mut out = Out(card, false);
        let made = (|| {
            for (t, n) in marks {
                dev.settle_part(t, n)?;
            }
            dev.select(talk)?;
            dev.flash_rest(false);
            if same { Ok(()) } else { dev.reset() }
        })();
        if let Err(e) = made {
            host_fallback_or_exit(&e);
            eprintln!("{e}");
            return Entered::Dead;
        }
        out.1 = true;
        Entered::Dev(Box::new(dev))
    }

    /// This conversation's token in a window with the others'. After `Said::Rows` the card waits for `keep`.
    pub(super) fn step(&self, step: Step, m: &Model) -> Said {
        let card = &*self.card;
        let mut q = card.lock();
        if let Some(l) = q.last[self.talk].map(|l| l.elapsed().as_secs_f64() * 1e3).filter(|&l| l < 100.0) {
            tell(|t| t.draw = (t.draw.0 + 1, t.draw.1 + l));
        }
        q.said[self.talk] = None;
        q.steps.push((self.talk, Instant::now(), step));
        card.bell.notify_all();
        loop {
            if let Some(s) = q.said[self.talk].take() {
                return s;
            }
            if q.dead {
                q.steps.retain(|s| s.0 != self.talk);
                return Said::Failed("qwen4 cuda: the card is lost".into());
            }
            let mut nap = Duration::from_millis(2);
            if q.settled() && !q.steps.is_empty() && (q.line.is_empty() || !q.window_last) {
                let left = q.left();
                if left.is_zero() {
                    q = card.lead(q, m);
                    continue;
                }
                nap = nap.min(left);
            }
            q = card.wait(q, nap);
        }
    }

    /// The device while this conversation's rows are open: nobody else has it.
    pub(super) fn peek<T>(&self, f: impl FnOnce(&mut Dev) -> T) -> Option<T> {
        let t0 = Instant::now();
        let r = self.card.lock().dev.as_mut().map(f);
        tell(|t| t.peek += t0.elapsed().as_secs_f64() * 1e3);
        r
    }

    /// The first `n` of this conversation's rows stand.
    fn keep(&self, n: usize) {
        let mut q = self.card.lock();
        q.last[self.talk] = Some(Instant::now());
        q.marks.push((self.talk, n));
        let all = q.marks.len() == q.open;
        drop(q);
        if all {
            self.card.bell.notify_all();
        }
    }
}

/// The conversation that has the card (`talk`) reads `ids`, and with them the prompts that wait in the line: on a card that does
/// not hold every expert each layer's experts then come up once for all of them. A prompt much longer than its own stays
/// where it is. `Ok(false)`: nothing has run.
#[allow(clippy::too_many_arguments)]
pub(super) fn read_beside(
    card: &Card,
    talk: usize,
    dev: &mut Dev,
    m: &Model,
    history: &[u32],
    ids: &[u32],
    pos0: usize,
    want: bool,
    logits: &mut Vec<f32>,
) -> Result<bool, String> {
    if ids.len() < READ_MIN || dev.talks().0 < 2 || !dev.takes_layer_major() {
        return Ok(false);
    }
    // questions asked at once arrive within a few milliseconds of each other, long ones within more: about a hundredth of
    // the time this one takes to read
    let (mut others, until) = (Vec::<Wait>::new(), Instant::now() + Duration::from_millis(3 + (ids.len() as u64 / 100).min(27)));
    {
        let mut q = card.lock();
        while let left = until.saturating_duration_since(Instant::now())
            && !left.is_zero()
            && q.waits.len() + 1 < q.talks
        {
            q = card.wait(q, left);
        }
        let (longest, mut rows) = ((2 * ids.len()).max(1024), ids.len());
        for w in std::mem::take(&mut q.waits) {
            let stands = w.pos0 == 0 || q.owner[w.talk] == w.uid && dev.pos_of(w.talk) == w.pos0;
            if w.talk != talk && stands && w.ids.len() <= longest && rows + w.ids.len() <= READ_MOST && others.iter().all(|o| o.talk != w.talk) {
                rows += w.ids.len();
                q.owner[w.talk] = w.uid;
                others.push(w);
            } else {
                q.waits.push(w);
            }
        }
        // short ones one after another: see `LAYER_MAJOR_LEAST`
        if rows <= crate::gpu_cuda::qwen4::LAYER_MAJOR_LEAST {
            q.waits.append(&mut others);
        }
    }
    if others.is_empty() {
        return Ok(false);
    }
    dev.set_mrope(0, None)?;
    for w in &others {
        if w.pos0 == 0 {
            dev.select(w.talk)?;
            dev.reset()?;
        }
    }
    dev.select(talk)?;
    let h = m.cfg.hidden;
    let no_ple = std::env::var_os("CMF_QWEN_NO_PLE").is_some();
    let all: Vec<(&[u32], &[u32])> = std::iter::once((history, ids)).chain(others.iter().map(|w| (&w.tail[..], &w.ids[..]))).collect();
    if !no_ple && !ple_host_pinned() {
        for (history, ids) in &all {
            ple_prefetch(m.layers, m.cfg, history, ids);
        }
    }
    let rows: Vec<(Vec<f32>, Vec<Vec<Vec<f32>>>)> = all
        .iter()
        .map(|(history, ids)| {
            let mut emb = vec![0f32; ids.len() * h];
            fill_embed_rows(&m.globals.embed, ids, &mut emb, h, m.pool);
            (emb, if no_ple { Vec::new() } else { ple_frame_rows(m.layers, m.cfg, history, ids, m.pool) })
        })
        .collect();
    let mut last: Vec<Vec<f32>> = vec![Vec::new(); all.len()];
    let places = std::iter::once((talk, pos0, want)).chain(others.iter().map(|w| (w.talk, w.pos0, w.want)));
    let mut reads: Vec<Read> = places
        .zip(&rows)
        .zip(&mut last)
        .map(|(((talk, pos0, want), (emb, ple)), lg)| Read { talk, pos0, emb, ple, logits: want.then_some(lg) })
        .collect();
    let ok = dev.read_together(m.layers, &mut reads)?;
    drop(reads);
    if ok && check_mode() > 0 {
        // each new one again by itself: the same rows, the same state
        let mut again = Vec::new();
        let places = std::iter::once((talk, pos0, want)).chain(others.iter().map(|w| (w.talk, w.pos0, w.want)));
        for (((t, p, w), (emb, ple)), lg) in places.zip(&rows).zip(&last).filter(|(((_, p, w), _), _)| *p == 0 && *w) {
            dev.select(t)?;
            dev.reset()?;
            let mut one = Vec::new();
            dev.read_together(m.layers, &mut [Read { talk: t, pos0: p, emb, ple, logits: w.then_some(&mut one) }])?;
            let apart = one.iter().zip(lg).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            again.push((emb.len() / h, one.len() == lg.len(), apart));
        }
        dev.select(talk)?;
        eprintln!("talks check: {} prompts read together, each new one again alone (tokens, same length, apart at most): {again:?}", rows.len());
    }
    let mut q = card.lock();
    if ok {
        let mut last = last.into_iter();
        *logits = last.next().unwrap_or_default();
        q.read.extend(others.iter().map(|w| w.uid).zip(last));
        if std::env::var_os("CMF_QWEN_PROF").is_some() {
            eprintln!("qwen4 cuda: {} prompts read in one pass, {} tokens", others.len() + 1, rows.iter().map(|r| r.0.len() / h).sum::<usize>());
        }
    } else {
        q.waits.append(&mut others);
    }
    drop(q);
    card.bell.notify_all();
    Ok(ok)
}

/// The way back of a device `Seat::enter` gave: dropped without `leave` (a panic) the card is lost.
pub(super) struct Back<'a>(&'a Seat, Out<'a>);

impl<'a> Back<'a> {
    pub(super) fn new(seat: &'a Seat) -> Self {
        Self(seat, Out(&seat.card, false))
    }

    /// The device, or `None`: with `lost` it is no more, else nobody has made it.
    pub(super) fn leave(mut self, dev: Option<Dev>, lost: bool) {
        self.1.1 = true;
        let card = &*self.0.card;
        let mut q = card.lock();
        q.out = false;
        // it draws its token now and comes back: a window waits for it as for those of the window before
        q.ended = Some(Instant::now());
        q.last[self.0.talk] = q.ended;
        if let Some(d) = &dev {
            (q.talks, q.joins) = d.talks();
            (q.reads, q.mtp) = (q.joins && d.takes_layer_major(), d.has_mtp());
        }
        q.dead |= lost && dev.is_none();
        q.dev = dev;
        drop(q);
        card.bell.notify_all();
    }
}

/// A conversation's open rows: dropped without `keep`, none of them stand.
pub(super) struct Open<'a>(pub &'a Seat, pub usize);

impl Drop for Open<'_> {
    fn drop(&mut self) {
        self.0.keep(self.1);
    }
}

#[cfg(test)]
mod tests {
    use super::Pace;

    /// 1200 windows of four conversations: how many drafted. A drafted window takes 13 ms and gives `tokens`, a plain one 8.2 ms
    /// and four; the first ones of either way are long, their graphs being recorded.
    fn drafted(tokens: usize) -> usize {
        let (mut p, mut made, mut n) = (Pace::default(), [0; 2], 0);
        for _ in 0..1200 {
            let on = p.next();
            let w = usize::from(on);
            made[w] += 1;
            let graph = made[w] > 6;
            let ms = [8.2, 13.0][w] + if graph { 0.0 } else { 60.0 };
            p.note(on, if on { tokens } else { 4 }, ms, graph);
            n += w;
        }
        n
    }

    #[test]
    fn windows_draft_where_it_pays() {
        let (essay, json) = (drafted(6), drafted(8));
        assert!(essay < 120, "{essay} of 1200 drafted at a loss");
        assert!(json > 1080, "only {json} of 1200 drafted at a gain");
    }

    #[test]
    fn a_new_text_is_tried_soon() {
        let mut p = Pace::default();
        let run = |p: &mut Pace, tokens: usize, n: usize| {
            (0..n)
                .filter(|_| {
                    let on = p.next();
                    p.note(on, if on { tokens } else { 4 }, if on { 13.0 } else { 8.2 }, true);
                    on
                })
                .count()
        };
        run(&mut p, 6, 2000);
        p.fresh();
        assert!(run(&mut p, 8, 1000) > 700);
    }
}
