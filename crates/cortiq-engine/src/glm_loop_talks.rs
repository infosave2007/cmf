//! Several GLM-5.4 conversations on one card (`glm_loop` on CUDA and Vulkan): whose keys and values lie where (`Seats`), and
//! the steps of those that answer at the same time, and the prompts that wait together, in common passes (`Queue`).

use crate::glm_loop::{Cfg, Globals, Layer, Media, No};
use crate::pool::Pool;
use std::collections::HashMap;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const NOBODY: u64 = 0;
/// Positions a seat grows by.
const UNIT: usize = 2048;
/// A conversation nobody has asked for so long is not being answered now.
const IDLE: Duration = Duration::from_secs(2);

/// Rows of prompts that go before the answers beside them: their conversations wait for a first word.
const SHORT: usize = 512;
/// A pass of such a prompt works so many times as long as the last pass of the answers did before the next one of these.
const LEAD: u32 = 3;
/// How long the first prompt waits for others that came with it.
const TOGETHER: Duration = Duration::from_millis(10);
/// A prompt that waits so long goes before shorter ones.
const OLD: Duration = Duration::from_secs(4);

/// Conversations at once: `CMF_GLM_TALKS`, which `cortiq serve` sets to its slots; 1 by default.
pub(crate) fn talks() -> usize {
    std::env::var("CMF_GLM_TALKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1usize).clamp(1, 8)
}

/// The threads that draw a token: those that work the experts, awake between two steps. They take one job at a time, and with
/// several conversations another one's experts may be on them now; then `own`, the conversation's.
pub(crate) fn sampler(talks: usize, own: Option<&Pool>) -> Option<&Pool> {
    if talks == 1 { Some(crate::nemochonk_host::host_pool()) } else { own }
}

/// Positions of all conversations together, `ctx` those of one at most: `CMF_GLM_POOL`, by default one full one, since its
/// caches take the places of experts (4 GB of 32,768 positions are 300 of them).
pub(crate) fn pool(ctx: usize) -> usize {
    let n = std::env::var("CMF_GLM_POOL").ok().and_then(|v| v.trim().parse::<usize>().ok());
    n.unwrap_or(ctx).max(ctx).next_multiple_of(UNIT)
}

#[derive(Clone)]
struct Seat {
    seq: u64,
    base: usize,
    cap: usize,
    used: Option<Instant>,
}

/// What has to be copied before a conversation goes on: `len` positions from `from` to `to`, which may overlap when `to` is lower.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Move {
    pub from: usize,
    pub to: usize,
    pub len: usize,
}

/// The positions of the caches, shared by the conversations: each has a stretch of its own, which grows with it.
pub(crate) struct Seats {
    list: Vec<Seat>,
    pool: usize,
    ctx: usize,
}

impl Seats {
    pub fn new(count: usize, pool: usize, ctx: usize) -> Self {
        Self { list: vec![Seat { seq: NOBODY, base: 0, cap: 0, used: None }; count.max(1)], pool, ctx }
    }

    pub fn of(&self, seq: u64) -> Option<usize> {
        self.list.iter().position(|s| s.seq == seq && seq != NOBODY)
    }

    /// Positions of one conversation at most.
    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn base(&self, i: usize) -> usize {
        self.list[i].base
    }

    /// The position behind the last one that is somebody's.
    pub fn high(&self) -> usize {
        self.list.iter().map(|s| s.base + s.cap).max().unwrap_or(0)
    }

    pub fn held(&self) -> Vec<u64> {
        self.list.iter().map(|s| s.seq).filter(|&s| s != NOBODY).collect()
    }

    /// Whoever has the card frees the seats of those that are [`over`].
    pub fn tidy(&mut self) {
        let gone = std::mem::take(&mut *OVER.lock().unwrap());
        gone.into_iter().for_each(|s| self.leave(s));
    }

    pub fn leave(&mut self, seq: u64) {
        for s in self.list.iter_mut().filter(|s| s.seq == seq) {
            (s.seq, s.cap, s.used) = (NOBODY, 0, None);
        }
    }

    /// Somebody who is being answered now would have to go for `end` positions of `seq`; `more`: the seats and positions of
    /// others that come with it.
    pub fn crowded(&self, seq: u64, end: usize, more: (usize, usize)) -> bool {
        let busy = |s: &&Seat| s.seq != NOBODY && s.seq != seq && (reading(s.seq) || s.used.is_some_and(|t| t.elapsed() < IDLE) && !parked(s.seq));
        let mut stay: Vec<(usize, usize)> = self.list.iter().filter(busy).map(|s| (s.base, s.base + s.cap)).collect();
        let n = stay.len() + more.0;
        stay.retain(|s| s.0 < s.1);
        stay.push((self.pool, self.pool));
        stay.sort_unstable();
        let (mut from, mut most) = (0, 0);
        for (a, z) in stay {
            most = most.max(a - from);
            from = z;
        }
        n >= self.list.len() || (n > 0 && more.1 + end > most)
    }

    /// `seq` has a seat, and it is too small for `end` positions.
    fn short(&self, seq: u64, end: usize) -> bool {
        self.of(seq).is_some_and(|i| self.list[i].cap < end)
    }

    pub fn wish(&self, end: usize) -> usize {
        (end + UNIT / 2).next_multiple_of(UNIT).min(self.ctx.max(end))
    }

    /// The seat of `seq` with room for `end` positions, and what must be copied first. `fresh`: it begins anew, and gets the
    /// seat of the one idle longest if there is no other. None: it has no seat, or no room even without those not in `keep`.
    pub fn take(&mut self, seq: u64, fresh: bool, end: usize, keep: &[u64]) -> Option<(usize, Option<Move>)> {
        if end > self.ctx {
            tracing::warn!("position {end} is past the context of {}", self.ctx);
            return None;
        }
        let i = match self.of(seq) {
            Some(i) => i,
            None if fresh => {
                let i = (0..self.list.len()).filter(|&i| self.list[i].seq == NOBODY || !keep.contains(&self.list[i].seq)).min_by_key(|&i| (self.list[i].seq != NOBODY, !parked(self.list[i].seq), reading(self.list[i].seq), self.list[i].used))?;
                self.list[i] = Seat { seq, base: 0, cap: 0, used: None };
                i
            }
            None => return None,
        };
        self.list[i].used = Some(Instant::now());
        let (base, cap) = (self.list[i].base, self.list[i].cap);
        let wish = self.wish(end);
        if cap >= end {
            // a short talk that goes on in the seat of a long one, from the few positions they have in common, gives the rest
            // back: while it kept all of them nobody could come beside it
            if cap > wish + UNIT {
                self.list[i].cap = wish;
            }
            return Some((i, None));
        }
        loop {
            // the stretches of the others, and the gaps between them
            let mut own: Vec<(usize, usize)> = self.list.iter().enumerate().filter(|(j, s)| *j != i && s.cap > 0).map(|(_, s)| (s.base, s.base + s.cap)).collect();
            own.sort_unstable();
            own.push((self.pool, self.pool));
            let mut from = 0;
            let mut gaps = Vec::new();
            for (a, z) in own {
                gaps.push((from, a));
                from = z;
            }
            let here = gaps.iter().find(|g| cap > 0 && g.0 <= base && base + cap <= g.1).copied();
            // where it is
            if let Some((_, z)) = here.filter(|g| g.1 - base >= end) {
                self.list[i].cap = wish.min(z - base);
                return Some((i, None));
            }
            // elsewhere, or lower in the gap it stands in
            for room in [wish, end] {
                if let Some(&(a, z)) = gaps.iter().find(|g| g.1 - g.0 >= room) {
                    self.list[i].base = a;
                    self.list[i].cap = wish.min(z - a);
                    return Some((i, (cap > 0 && !fresh).then_some(Move { from: base, to: a, len: cap })));
                }
            }
            // the one idle longest goes
            let gone = (0..self.list.len()).filter(|&j| j != i && self.list[j].cap > 0 && !keep.contains(&self.list[j].seq)).min_by_key(|&j| (!parked(self.list[j].seq), reading(self.list[j].seq), self.list[j].used));
            match gone {
                Some(j) => self.list[j] = Seat { seq: NOBODY, base: 0, cap: 0, used: None },
                None => {
                    // what never had room is not held
                    if cap == 0 {
                        self.leave(seq);
                    }
                    return None;
                }
            }
        }
    }
}

/// A step, or a part of a prompt, a conversation waits for: `n` rows from position `pos0` on, their embeddings and angles.
pub(crate) struct Step {
    pub seq: u64,
    pub pos0: usize,
    pub n: usize,
    pub first: u32,
    /// The position behind the last one its conversation wants room for now; the rows with logits, the last ones.
    pub end: usize,
    pub want: usize,
    pub rows: Vec<f32>,
    pub cs: Vec<f32>,
    /// It ends a prompt, and the model has a state no position keeps: the conversation will want to come back here.
    pub mark: bool,
    /// Set once nobody waits for it.
    pub stop: Option<Arc<AtomicBool>>,
    /// Of a short prompt that does not wait for the end of another one's long pass: it goes with the steps, between two layers.
    pub aside: bool,
}

/// Why a pass has ended before its last layer: nobody waits for any of its prompts any more.
pub(crate) const LEFT: &str = "nobody waits for it any more";

/// Whether that is so: a pass that reads experts from the disk takes minutes.
pub(crate) fn all_left(batch: &[(u64, Step)]) -> bool {
    batch.iter().all(|(_, s)| s.stop.as_ref().is_some_and(|s| s.load(Ordering::Relaxed)))
}

/// The logits of the rows that have them.
pub(crate) type Said = Result<Vec<f32>, No>;

/// What a conversation asks the card for.
pub(crate) trait Asks {
    fn seq(&self) -> u64;
    fn rows(&self) -> usize;
    /// Rows with logits.
    fn wants(&self) -> usize {
        0
    }
}

impl Asks for Step {
    fn seq(&self) -> u64 {
        self.seq
    }
    fn rows(&self) -> usize {
        self.n
    }
    fn wants(&self) -> usize {
        self.want
    }
}

thread_local! {
    /// Set once nobody waits for what this thread reads.
    static STOP: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// `f`, whose prompt is read no further once `stop` is set.
pub(crate) fn until<T>(stop: &Arc<AtomicBool>, f: impl FnOnce() -> T) -> T {
    STOP.set(Some(Arc::clone(stop)));
    let out = f();
    STOP.set(None);
    out
}

pub(crate) fn stopped() -> bool {
    STOP.with_borrow(|s| s.as_ref().is_some_and(|s| s.load(Ordering::Relaxed)))
}

/// The flag of [`until`], for a thread that works for this one, or whoever runs its step.
pub(crate) fn stop_flag() -> Option<Arc<AtomicBool>> {
    STOP.with_borrow(|s| s.clone())
}

pub(crate) enum Turn<R = Vec<f32>> {
    Done(Result<R, No>),
    /// A pass is due, and nobody runs one.
    Lead,
}

struct Inner<A, R> {
    waiting: Vec<(u64, Instant, A)>,
    done: HashMap<u64, Result<R, No>>,
    /// Who took part in the last passes, and when.
    recent: Vec<(u64, Instant)>,
    /// A pass takes about so long.
    pass: Duration,
    /// Somebody runs a pass.
    busy: bool,
    /// When the last pass was through.
    ended: Option<Instant>,
    /// The rows of the pass that runs, or of the last one.
    running: usize,
    tickets: u64,
    most: usize,
}

impl<A: Asks, R> Inner<A, R> {
    /// How long those that wait are to wait on for others that are likely to come.
    fn left(&mut self, prompts: bool, talks: usize) -> Duration {
        let Some(first) = self.waiting.iter().map(|w| w.1).min() else { return Duration::from_millis(1) };
        if prompts {
            return if talks == 1 { Duration::ZERO } else { TOGETHER.saturating_sub(first.elapsed()) };
        }
        let window = self.pass * 2 + Duration::from_millis(20);
        self.recent.retain(|r| r.1.elapsed() < window);
        let here = |seq: u64| self.waiting.iter().any(|w| w.2.seq() == seq);
        if self.waiting.iter().map(|w| w.2.rows()).sum::<usize>() >= self.most || self.recent.iter().all(|r| here(r.0)) {
            return Duration::ZERO;
        }
        // counted from the end of the last pass: whoever waited while it ran has not waited for those who were in it, and they
        // come back a moment after it. Counted from the first one's coming the conversations went one by one, past each other
        let patience = (self.pass / 4).clamp(Duration::from_micros(300), Duration::from_millis(25));
        patience.saturating_sub(self.ended.map_or(first, |e| e.max(first)).elapsed())
    }
}

/// What waits for the card. Whoever finds a pass due and the card free runs it for all of them.
pub(crate) struct Queue<A = Step, R = Vec<f32>> {
    prompts: bool,
    talks: fn() -> usize,
    inner: Mutex<Option<Inner<A, R>>>,
    bell: Condvar,
}

/// What the card's stack waits by when somebody else has the card.
pub(crate) const NAP: Duration = Duration::from_micros(200);

/// The steps for the card.
pub(crate) static STEPS: Queue = Queue::new(false, talks);
/// The parts of prompts for the card.
static READS: Queue = Queue::new(true, talks);
/// Prompts that are about to take the card: nobody else starts anything on it.
static FIRST: AtomicUsize = AtomicUsize::new(0);
/// Whose caches the card holds, readable while a pass runs.
pub(crate) static HELD: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Conversations that are over: their seats are free.
static OVER: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Conversations nobody is answering now, with their tokens, the last one at the end: while the card keeps their caches,
/// a request that goes on with one of them reads only what is new, whichever slot it has come to.
static PARKED: Mutex<Vec<(u64, Vec<u32>)>> = Mutex::new(Vec::new());
/// Seats beside those of the conversations that are answered at once.
pub(crate) const SPARE: usize = 4;

/// The card holds the caches of `seqs` now.
pub(crate) fn hold(seqs: Vec<u64>) {
    *HELD.lock().unwrap() = seqs;
}

pub(crate) fn park(seq: u64, tokens: Vec<u32>) {
    let mut p = PARKED.lock().unwrap();
    p.push((seq, tokens));
    if p.len() > SPARE {
        over(p.remove(0).0);
    }
}

/// The parked conversation `ids` go on with, if they share more than `own` tokens with it and most of its text.
pub(crate) fn unpark(ids: &[u32], own: usize) -> Option<(u64, Vec<u32>)> {
    let mut p = PARKED.lock().unwrap();
    let held = HELD.lock().unwrap().clone();
    p.retain(|t| held.contains(&t.0));
    let same = |t: &[u32]| t.iter().zip(ids).take_while(|(a, b)| a == b).count();
    let (i, n) = p.iter().enumerate().map(|(i, t)| (i, same(&t.1))).max_by_key(|t| t.1)?;
    (n > own && n * 4 >= p[i].1.len() * 3).then(|| p.remove(i))
}

/// The parked conversation of which `reach` says it goes furthest on with, if that is further than `own`: its tokens and how
/// far that is.
pub(crate) fn unpark_by(own: usize, reach: impl Fn(u64, &[u32]) -> usize) -> Option<(u64, Vec<u32>, usize)> {
    let mut p = PARKED.lock().unwrap();
    let held = HELD.lock().unwrap().clone();
    p.retain(|t| held.contains(&t.0));
    let (i, n) = p.iter().enumerate().map(|(i, t)| (i, reach(t.0, &t.1))).max_by_key(|t| t.1)?;
    (n > own).then(|| p.remove(i)).map(|(seq, tokens)| (seq, tokens, n))
}

fn parked(seq: u64) -> bool {
    PARKED.lock().unwrap().iter().any(|p| p.0 == seq)
}

/// Conversations whose prompt is being read, from its first part on the card to the last. A part of 8,192 rows takes longer
/// than [`IDLE`], and two long prompts without room for both took each other's seat over and over. One that still waits for
/// room is not here: two of them would wait for each other.
static READING: Mutex<Vec<u64>> = Mutex::new(Vec::new());

fn reading(seq: u64) -> bool {
    READING.lock().unwrap().contains(&seq)
}

/// Until it is dropped the prompt of this conversation goes on.
struct Reads(u64);

impl Drop for Reads {
    fn drop(&mut self) {
        READING.lock().unwrap_or_else(|e| e.into_inner()).retain(|&s| s != self.0);
    }
}

/// Nobody goes on with this conversation.
pub(crate) fn over(seq: u64) {
    let mut held = HELD.lock().unwrap();
    if let Some(i) = held.iter().position(|&s| s == seq) {
        held.swap_remove(i);
        OVER.lock().unwrap().push(seq);
    }
}

impl<A: Asks, R> Queue<A, R> {
    pub const fn new(prompts: bool, talks: fn() -> usize) -> Self {
        Self { prompts, talks, inner: Mutex::new(None), bell: Condvar::new() }
    }

    fn with<T>(&self, f: impl FnOnce(&mut Inner<A, R>) -> T) -> T {
        let mut q = self.inner.lock().unwrap();
        f(q.get_or_insert_with(|| Inner { waiting: Vec::new(), done: HashMap::new(), recent: Vec::new(), pass: Duration::from_millis(5), busy: false, ended: None, running: 0, tickets: 0, most: usize::MAX }))
    }

    /// `most`: the rows of a pass.
    pub fn put(&self, step: A, most: usize) -> u64 {
        let t = self.with(|q| {
            q.most = most;
            q.tickets += 1;
            q.waiting.push((q.tickets, Instant::now(), step));
            q.tickets
        });
        self.bell.notify_all();
        t
    }

    pub fn turn(&self, ticket: u64) -> Turn<R> {
        self.turn_beside(ticket, usize::MAX).unwrap_or(Turn::Lead)
    }

    /// [`Self::turn`]. None: a pass of more than `most` rows runs without it, and it is no longer among those that wait.
    pub fn turn_beside(&self, ticket: u64, most: usize) -> Option<Turn<R>> {
        loop {
            let left = match self.with(|q| {
                if let Some(d) = q.done.remove(&ticket) {
                    return Err(Some(Turn::Done(d)));
                }
                if q.busy && q.running > most {
                    if let Some(i) = q.waiting.iter().position(|w| w.0 == ticket) {
                        q.waiting.remove(i);
                        return Err(None);
                    }
                }
                Ok(if q.busy { NAP * 5 } else { q.left(self.prompts, (self.talks)()) })
            }) {
                Err(d) => return d,
                Ok(l) => l,
            };
            if left.is_zero() {
                return Some(Turn::Lead);
            }
            self.nap(left.min(NAP * 5));
        }
    }

    /// A pass of more than `most` rows runs.
    pub fn long(&self, most: usize) -> bool {
        self.with(|q| q.busy && q.running > most)
    }

    /// Those of a pass that has not taken them: they are told so.
    fn refuse(&self, tickets: impl Iterator<Item = u64>) {
        self.with(|q| {
            q.busy = false;
            tickets.for_each(|t| drop(q.done.insert(t, Err(No::Busy))));
        });
        self.bell.notify_all();
    }

    pub fn nap(&self, t: Duration) {
        let q = self.inner.lock().unwrap();
        drop(self.bell.wait_timeout(q, t));
    }

    /// Somebody runs a pass.
    pub fn runs(&self) -> bool {
        self.with(|q| q.busy)
    }

    /// Somebody waits with `most` rows or fewer.
    pub fn waits(&self, most: usize) -> bool {
        self.with(|q| q.waiting.iter().any(|w| w.2.rows() <= most))
    }

    /// Somebody who took part in the last passes is likely to come again.
    pub fn expects(&self) -> bool {
        self.with(|q| {
            let window = q.pass + Duration::from_millis(5);
            q.recent.iter().any(|r| r.1.elapsed() < window && !q.waiting.iter().any(|w| w.2.seq() == r.0))
        })
    }

    /// A short prompt that has the card goes on: the last pass ended less than [`LEAD`] of them ago.
    pub fn rests(&self) -> bool {
        self.with(|q| q.ended.is_some_and(|t| t.elapsed() < q.pass * LEAD))
    }

    /// A pass is due beside `n` rows of prompts that have the card.
    pub fn due(&self, n: usize) -> bool {
        let rests = n <= SHORT && self.rests();
        self.with(|q| {
            !q.busy && !rests && !q.waiting.is_empty() && q.left(self.prompts, (self.talks)()).is_zero()
        })
    }

    /// The steps of the next pass, `most` rows together, of those that `may` go; `give` ends it. Of prompts the short ones
    /// go first.
    pub fn take(&self, most: usize, mut may: impl FnMut(&A) -> bool) -> Vec<(u64, A)> {
        self.with(|q| {
            if self.prompts {
                q.waiting.sort_by_cached_key(|w| (w.1.elapsed() < OLD, w.2.rows(), w.0));
            }
            let (mut rows, mut wants, mut out, mut rest) = (0, 0, Vec::new(), Vec::new());
            for (t, at, s) in q.waiting.drain(..) {
                if rows + s.rows() <= most && wants + s.wants() <= STEP && may(&s) {
                    (rows, wants) = (rows + s.rows(), wants + s.wants());
                    out.push((t, s));
                } else {
                    rest.push((t, at, s));
                }
            }
            q.waiting = rest;
            if !out.is_empty() {
                (q.busy, q.running) = (true, rows);
            }
            out
        })
    }

    /// Nobody waits for `ticket` any more. False: a pass has it already.
    pub fn withdraw(&self, ticket: u64) -> bool {
        self.with(|q| {
            let n = q.waiting.len();
            q.waiting.retain(|w| w.0 != ticket);
            q.waiting.len() < n
        })
    }

    pub fn give(&self, said: Vec<(u64, u64, Result<R, No>)>, took: Duration) {
        self.tell(said, took, false);
    }

    /// The answers of a pass; `busy`: it ran in the middle of another one, which goes on.
    pub fn tell(&self, said: Vec<(u64, u64, Result<R, No>)>, took: Duration, busy: bool) {
        self.with(|q| {
            q.busy = busy;
            q.ended = Some(Instant::now());
            q.pass = (q.pass * 3 + took) / 4;
            for (ticket, seq, s) in said {
                q.recent.retain(|r| r.0 != seq);
                q.recent.push((seq, Instant::now()));
                q.done.insert(ticket, s);
            }
        });
        self.bell.notify_all();
    }

    /// Conversations that are being answered now, `seq` among them.
    pub fn talking(&self, seq: u64) -> usize {
        self.with(|q| {
            let window = q.pass * 2 + Duration::from_millis(20);
            1 + q.recent.iter().filter(|r| r.0 != seq && r.1.elapsed() < window).count()
        })
    }
}

type Res<T> = Result<T, String>;
/// The rows of a pass of steps.
const STEP: usize = crate::gpu::GLM_LOOP_STEP;

/// A loaded model, and the pictures of the conversation that asks.
#[derive(Clone, Copy)]
pub(crate) struct Model<'a> {
    pub g: &'a Globals,
    pub layers: &'a [Layer],
    pub cfg: &'a Cfg,
    pub pics: Option<&'a Media>,
}

/// A model's layers and caches on a card.
pub(crate) trait Stack: Sized {
    const NAME: &'static str;
    fn build(m: &Model) -> Res<Self>;
    fn seats(&mut self) -> &mut Seats;
    /// The rows of a prompt's pass.
    fn rows(&self) -> usize;
    /// One pass for all of `batch`, [`STEP`] rows at most; [`No::Seat`] where a conversation has lost its caches.
    fn steps(&mut self, m: &Model, batch: &[(u64, Step)]) -> Res<Vec<Said>>;
    /// The same for parts of prompts, [`Self::rows`] at most. Between two layers it lets [`pass`] run when a pass is due.
    fn read(&mut self, m: &Model, batch: &[(u64, Step)]) -> Res<Vec<Said>>;
    /// Uses of experts, and those of them the host computed.
    fn uses(&self) -> [u64; 2];
    /// After a call that failed: nothing runs any more.
    fn rest(&mut self);
}

/// The one stack on the card, for whoever locks it, and the models the card does not take.
pub(crate) struct Card<S> {
    dev: Mutex<Option<(u64, S)>>,
    /// The rows of a prompt's pass and the positions of a conversation; 0: there is no stack yet.
    size: [AtomicUsize; 2],
    declined: Mutex<Vec<u64>>,
}

/// A call that failed: its conversations have no caches any more.
fn failed<S: Stack>(d: &mut S, e: &str, seqs: impl Iterator<Item = u64>) {
    tracing::error!("{}: {e}", S::NAME);
    d.rest();
    seqs.for_each(|s| d.seats().leave(s));
    *HELD.lock().unwrap() = d.seats().held();
}

/// The steps that wait, those of several conversations in one pass.
pub(crate) fn pass<S: Stack>(d: &mut S, m: &Model) {
    let batch = STEPS.take(STEP, |_| true);
    let mut room = Room::new(d.seats());
    // a prompt that comes in between takes nobody's seat
    let (batch, late): (Vec<_>, Vec<_>) = batch.into_iter().partition(|(_, s)| !s.aside || room.for_one(s));
    ASIDE.fetch_add(batch.iter().filter(|(_, s)| s.aside).count() as u64, Ordering::Relaxed);
    go(d, m, &STEPS, batch);
    if !late.is_empty() {
        STEPS.refuse(late.iter().map(|l| l.0));
    }
}

/// Parts of short prompts that were read between two layers of a longer one, since the start.
pub(crate) static ASIDE: AtomicU64 = AtomicU64::new(0);

/// Short prompts that are read beside a long one's pass now.
static BESIDE: AtomicUsize = AtomicUsize::new(0);

/// Those that `may` go in one pass of prompts: short ones that would not wait for a long one do not go with others either.
fn apart(mut may: impl FnMut(&Step) -> bool) -> impl FnMut(&Step) -> bool {
    let mut first = None;
    move |s| first.is_none_or(|aside| aside == s.aside) && may(s) && *first.get_or_insert(s.aside) == s.aside
}

/// Until it is dropped one of [`BESIDE`].
struct Beside;

impl Beside {
    fn begin() -> Self {
        BESIDE.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

impl Drop for Beside {
    fn drop(&mut self) {
        BESIDE.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Between two layers of a prompt when steps are due: they run, and short prompts go on for as long as the prompt itself has
/// since `since`, the end of the last such stop.
pub(crate) fn between<S: Stack>(d: &mut S, m: &Model, since: &mut Instant) {
    let (worked, t0) = (since.elapsed().min(Duration::from_secs(1)), Instant::now());
    pass(d, m);
    while BESIDE.load(Ordering::Relaxed) > 0 && t0.elapsed() < worked {
        if STEPS.due(usize::MAX) {
            pass(d, m);
        } else {
            STEPS.nap(NAP);
        }
    }
    *since = Instant::now();
}

/// The seats for the prompts of a pass, one prompt after another.
struct Room<'a> {
    seats: &'a Seats,
    /// The seats and positions of those before.
    more: (usize, usize),
}

impl<'a> Room<'a> {
    fn new(seats: &'a Seats) -> Self {
        Self { seats, more: (0, 0) }
    }

    /// Nobody who is being answered makes room for a prompt, a new one or one that goes on with a talk: it waits.
    fn for_one(&mut self, s: &Step) -> bool {
        if s.pos0 > 0 && !self.seats.short(s.seq, s.end) {
            return true;
        }
        let room = !self.seats.crowded(s.seq, s.end, self.more);
        if room {
            self.more = (self.more.0 + 1, self.more.1 + self.seats.wish(s.end));
        }
        room
    }
}

/// The prompts that wait, as many together as a pass takes. False: whoever waits has to wait for a seat.
fn read<S: Stack>(d: &mut S, m: &Model) -> bool {
    let rows = d.rows();
    let mut room = Room::new(d.seats());
    let batch = READS.take(rows, apart(|s| room.for_one(s)));
    let some = !batch.is_empty();
    READING.lock().unwrap().extend(batch.iter().map(|b| b.1.seq));
    go(d, m, &READS, batch);
    some
}

fn go<S: Stack>(d: &mut S, m: &Model, q: &Queue, batch: Vec<(u64, Step)>) {
    if batch.is_empty() {
        return;
    }
    let (t0, before) = (Instant::now(), d.uses());
    let said = if q.prompts { d.read(m, &batch) } else { d.steps(m, &batch) };
    let said = said.unwrap_or_else(|e| {
        if e == LEFT {
            batch.iter().for_each(|b| d.seats().leave(b.1.seq));
            *HELD.lock().unwrap() = d.seats().held();
            return batch.iter().map(|_| Err(No::Left)).collect();
        }
        failed(d, &e, batch.iter().map(|b| b.1.seq));
        batch.iter().map(|_| Err(No::Failed)).collect()
    });
    let (rows, now) = (batch.iter().map(|b| b.1.n).sum::<usize>(), d.uses());
    let what = if q.prompts { "prompts" } else { "steps" };
    tracing::debug!("{}: {what} of {}, {rows} rows in {:.1} ms, {} of {} experts without a place", S::NAME, batch.len(), t0.elapsed().as_secs_f32() * 1e3, now[1] - before[1], now[0] - before[0]);
    q.give(batch.iter().zip(said).map(|((t, s), said)| (*t, s.seq, said)).collect(), t0.elapsed());
}

impl<S: Stack> Card<S> {
    pub const fn new() -> Self {
        Self { dev: Mutex::new(None), size: [const { AtomicUsize::new(0) }; 2], declined: Mutex::new(Vec::new()) }
    }

    /// The stack of this model, built if it is not there yet. None: the card does not take it.
    fn stack<'a>(&self, dev: &'a mut Option<(u64, S)>, m: &Model) -> Option<&'a mut S> {
        let uid = m.g.model.uid();
        if self.declined.lock().unwrap().contains(&uid) {
            return None;
        }
        if dev.as_ref().is_none_or(|d| d.0 != uid) {
            *dev = None;
            HELD.lock().unwrap().clear();
            self.size[0].store(0, Ordering::Relaxed);
            match S::build(m) {
                Ok(mut d) => {
                    self.size[1].store(d.seats().ctx, Ordering::Relaxed);
                    self.size[0].store(d.rows(), Ordering::Release);
                    *dev = Some((uid, d));
                }
                Err(e) => {
                    tracing::warn!("{} declined: {e}; the processor goes on", S::NAME);
                    crate::nemochonk_host::release_experts(uid);
                    self.declined.lock().unwrap().push(uid);
                    return None;
                }
            }
        }
        let (_, d) = dev.as_mut()?;
        d.seats().tidy();
        Some(d)
    }

    /// The card, if nobody has it now or is about to read a prompt on it.
    fn free(&self) -> Option<std::sync::MutexGuard<'_, Option<(u64, S)>>> {
        if FIRST.load(Ordering::Relaxed) > 0 {
            return None;
        }
        match self.dev.try_lock() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::WouldBlock) => None,
            Err(e) => panic!("{e}"),
        }
    }

    /// The card for a prompt, before everybody else.
    fn first(&self) -> std::sync::MutexGuard<'_, Option<(u64, S)>> {
        FIRST.fetch_add(1, Ordering::Relaxed);
        let g = self.dev.lock().unwrap();
        FIRST.fetch_sub(1, Ordering::Relaxed);
        g
    }

    /// [`Self::first`] for a prompt of `q`. None: another one has begun a pass meanwhile, and may have it in there; waiting
    /// for the card itself, it would learn of its answer only when a long pass is over.
    fn first_of(&self, q: &Queue) -> Option<std::sync::MutexGuard<'_, Option<(u64, S)>>> {
        FIRST.fetch_add(1, Ordering::Relaxed);
        let g = loop {
            match self.dev.try_lock() {
                Ok(g) => break Some(g),
                Err(std::sync::TryLockError::WouldBlock) if q.runs() => break None,
                Err(std::sync::TryLockError::WouldBlock) => q.nap(NAP),
                Err(e) => panic!("{e}"),
            }
        };
        FIRST.fetch_sub(1, Ordering::Relaxed);
        g
    }

    /// `s` in one of the passes of `q`, with whoever waits as well.
    fn ask(&self, q: &Queue, m: &Model, s: Step, most: usize) -> Said {
        let long = if q.prompts && s.aside { SHORT } else { usize::MAX };
        let ticket = q.put(s, most);
        let mut seated = true;
        loop {
            match q.turn_beside(ticket, long) {
                Some(Turn::Done(said)) => return said,
                Some(Turn::Lead) => {}
                None => return Err(No::Busy),
            }
            if stopped() && q.withdraw(ticket) {
                return Err(No::Left);
            }
            // a prompt that has the card runs the steps between two of its layers
            let mut dev = if q.prompts && seated {
                let Some(g) = self.first_of(q) else { continue };
                g
            } else if let Some(g) = self.free() {
                g
            } else {
                q.nap(NAP);
                continue;
            };
            match self.stack(&mut dev, m) {
                Some(d) if !q.prompts => pass(d, m),
                Some(d) => {
                    // without a seat it looks again now and then, and nobody waits for it
                    seated = read(d, m);
                    if !seated {
                        drop(dev);
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                None => q.give(q.take(usize::MAX, |_| true).into_iter().map(|(t, s)| (t, s.seq, Err(No::Card))).collect(), NAP),
            }
        }
    }

    /// `ids` at `pos0` of conversation `seq`; the logits of the last `want` rows (at most [`STEP`]).
    pub fn forward(&self, m: &Model, seq: u64, ids: &[u32], pos0: usize, want: usize, logits: &mut Vec<f32>) -> Result<(), No> {
        if ids.is_empty() || want > STEP.min(ids.len()) {
            return Err(No::Card);
        }
        let cfg = m.cfg;
        let all = ids.len();
        let step = |ids: &[u32], pos0: usize, end: usize, want: usize, aside: bool| {
            let n = ids.len();
            let mark = cfg.kda.is_some() && want == 1 && all > 1;
            let mut s = Step { seq, pos0, n, first: ids[0], end, want, mark, rows: vec![0.0; n * cfg.dim], cs: vec![0.0; n * cfg.rope], stop: stop_flag(), aside };
            crate::glm_loop::enter(m.g, cfg, ids, pos0, m.pics, &mut s.rows, &mut s.cs);
            s
        };
        let (mut at, end, mut lost) = (0, pos0 + ids.len(), 0);
        let _reads = Reads(seq);
        // a short prompt does not wait for the end of another one's long pass
        let (mut aside, mut beside) = (talks() > 1 && all <= SHORT, None);
        while at < ids.len() {
            let left = ids.len() - at;
            if left <= STEP {
                match self.ask(&STEPS, m, step(&ids[at..], pos0 + at, end, want, false), STEP) {
                    Ok(l) => {
                        if want > 0 {
                            *logits = l;
                        }
                        return Ok(());
                    }
                    Err(No::Seat) if pos0 == 0 && at > 0 && lost < 8 => {
                        (at, lost) = (0, lost + 1);
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
            let [mut rows, ctx] = [0, 1].map(|i| self.size[i].load(Ordering::Acquire));
            if rows == 0 {
                let mut dev = self.first();
                let Some(d) = self.stack(&mut dev, m) else { return Err(No::Card) };
                rows = d.rows();
            } else if end > ctx {
                tracing::error!("{}: {end} positions, and the card has room for {ctx}", S::NAME);
                return Err(No::Failed);
            }
            if aside && READS.long(SHORT) {
                beside.get_or_insert_with(Beside::begin);
                let n = STEP.min(left - STEP);
                match self.ask(&STEPS, m, step(&ids[at..at + n], pos0 + at, end, 0, true), STEP) {
                    Ok(_) => at += n,
                    // all seats are somebody's: it waits like the others
                    Err(No::Busy) => (aside, beside) = (false, None),
                    Err(No::Seat) if pos0 == 0 && lost < 8 => (at, lost) = (0, lost + 1),
                    Err(e) => return Err(e),
                }
                continue;
            }
            // the rows with logits stay together
            let n = if left <= rows { left } else { rows.min(left - STEP) };
            let want = if n == left { want } else { 0 };
            match self.ask(&READS, m, step(&ids[at..at + n], pos0 + at, end, want, aside), rows) {
                Ok(l) => {
                    at += n;
                    if want > 0 {
                        *logits = l;
                    }
                }
                Err(No::Busy) => {}
                // another one has taken its seat between two parts: from the start again
                Err(No::Seat) if pos0 == 0 && lost < 8 => (at, lost) = (0, lost + 1),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// `f` on the stack while it holds conversation `seq`, for its drafts: nothing when somebody else has the card for longer
    /// than they are worth.
    pub fn draft(&self, m: &Model, seq: u64, f: impl FnOnce(&mut S) -> Res<()>) -> bool {
        let t0 = Instant::now();
        let mut dev = loop {
            match self.free() {
                Some(g) => break g,
                None if t0.elapsed() >= Duration::from_millis(4) => return false,
                None => std::thread::sleep(Duration::from_micros(30)),
            }
        };
        let Some(d) = self.stack(&mut dev, m).filter(|_| HELD.lock().unwrap().contains(&seq)) else { return false };
        match f(d) {
            Ok(()) => true,
            Err(e) => {
                failed(d, &e, std::iter::once(seq));
                false
            }
        }
    }

    pub fn look<T>(&self, f: impl FnOnce(&S) -> T) -> Option<T> {
        self.dev.lock().unwrap().as_ref().map(|(_, d)| f(d))
    }
}

pub(crate) fn holds(seq: u64) -> bool {
    HELD.lock().unwrap().contains(&seq)
}

/// The tests that say who has a seat: one at a time.
#[cfg(test)]
pub(crate) static SEATED: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    /// Two conversations at once: one's experts on the threads they share while the other draws its tokens. Both on the same
    /// threads waited for each other for ever.
    #[test]
    fn a_token_is_drawn_beside_the_experts_of_another_conversation() {
        use crate::nemochonk_host::host_pool;
        let (done, all) = std::sync::mpsc::channel();
        let jobs = |pool: Option<&Pool>| {
            let sum = std::sync::atomic::AtomicUsize::new(0);
            for _ in 0..3000 {
                match pool {
                    Some(p) => p.run_rows(256, &|a, b| drop(sum.fetch_add(b - a, std::sync::atomic::Ordering::Relaxed))),
                    None => drop(sum.fetch_add(256, std::sync::atomic::Ordering::Relaxed)),
                }
            }
            sum.into_inner()
        };
        for draws in [false, true] {
            let done = done.clone();
            std::thread::spawn(move || {
                let own = Pool::new(2);
                done.send(jobs(if draws { sampler(2, Some(&own)) } else { Some(host_pool()) })).unwrap();
            });
        }
        for _ in 0..2 {
            assert_eq!(all.recv_timeout(std::time::Duration::from_secs(60)), Ok(3000 * 256));
        }
    }

    #[test]
    fn seats_never_overlap_and_keep_what_they_move() {
        let (pool, ctx) = (24 * UNIT, 12 * UNIT);
        let mut s = Seats::new(5, pool, ctx);
        // the positions as the card has them: (whose, which)
        let mut card = vec![(0u64, 0usize); pool];
        let mut len: HashMap<u64, usize> = HashMap::new();
        let (mut x, mut next, mut moved) = (12345u64, 1u64, 0);
        let mut rnd = |n: usize| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as usize % n
        };
        for _ in 0..20_000 {
            let held = s.held();
            let fresh = held.is_empty() || rnd(12) == 0;
            let seq = if fresh { next } else { held[rnd(held.len())] };
            next += u64::from(fresh);
            let from = if fresh { 0 } else { len[&seq] };
            let end = from + 1 + if rnd(9) == 0 { rnd(4 * UNIT) } else { rnd(300) };
            let Some((i, mv)) = s.take(seq, fresh, end, &[NOBODY]) else {
                assert!(end > ctx, "no room for {end}");
                s.leave(seq);
                continue;
            };
            if let Some(m) = mv {
                moved += 1;
                card.copy_within(m.from..m.from + m.len, m.to);
            }
            let b = s.base(i);
            assert!(b + end <= pool && s.list[i].cap >= end);
            assert!((0..from).all(|p| card[b + p] == (seq, p)), "conversation {seq} lost something");
            (from..end).for_each(|p| card[b + p] = (seq, p));
            len.insert(seq, end);
            let mut all: Vec<_> = s.list.iter().filter(|q| q.cap > 0).map(|q| (q.base, q.base + q.cap)).collect();
            all.sort_unstable();
            assert!(all.windows(2).all(|w| w[0].1 <= w[1].0));
        }
        assert!(moved > 100, "{moved}");
    }

    #[test]
    fn a_short_talk_gives_back_the_room_of_a_long_one() {
        let mut s = Seats::new(4, 8 * UNIT, 8 * UNIT);
        assert!(s.take(931, true, 7 * UNIT, &[931]).is_some());
        assert!(s.crowded(932, 100, (0, 0)), "the long one has all positions");
        // the next question in its slot begins with the same few tokens
        assert_eq!(s.take(931, false, 60, &[931]), Some((s.of(931).unwrap(), None)));
        assert!(!s.crowded(932, 100, (0, 0)), "there is room beside a short one");
        assert!(s.take(932, true, 100, &[931, 932]).is_some_and(|(i, mv)| mv.is_none() && s.base(i) >= UNIT));
        // a step back by a few tokens changes nothing
        let cap = |s: &Seats| s.list[s.of(931).unwrap()].cap;
        assert!(s.take(931, false, UNIT / 2 + 1, &[931, 932]).is_some());
        let had = cap(&s);
        assert!(s.take(931, false, UNIT / 2 - 3, &[931, 932]).is_some() && cap(&s) == had);
    }

    #[test]
    fn a_prompt_that_is_read_keeps_its_seat() {
        let old = || Instant::now().checked_sub(IDLE * 8);
        let mut s = Seats::new(4, 8 * UNIT, 8 * UNIT);
        // two talks that stand still, and both go on with a long prompt
        for seq in [911, 912] {
            assert!(s.take(seq, true, 2 * UNIT, &[seq]).is_some());
        }
        s.list.iter_mut().filter(|q| q.seq != NOBODY).for_each(|q| q.used = old());
        assert!(s.short(911, 6 * UNIT) && !s.short(911, UNIT) && !s.short(913, UNIT));
        assert!(!s.crowded(911, 6 * UNIT, (0, 0)), "they do not wait for each other");
        assert!(s.take(911, false, 6 * UNIT, &[911]).is_some());
        READING.lock().unwrap().push(911);
        let reads = Reads(911);
        // a part of it took longer than anybody is waited for
        s.list.iter_mut().filter(|q| q.seq == 911).for_each(|q| q.used = old());
        assert!(s.crowded(912, 6 * UNIT, (0, 0)) && s.crowded(913, 6 * UNIT, (0, 0)), "the second one waits, new or not");
        assert!(!s.crowded(913, UNIT / 4, (0, 0)), "a short one fits beside it");
        assert!(s.crowded(913, UNIT / 4, (1, 2 * UNIT)), "but not with others that come at once");
        assert!(s.take(913, true, UNIT / 4, &[913]).is_some() && s.held().contains(&911));
        drop(reads);
        s.leave(913);
        assert!(!s.crowded(912, 6 * UNIT, (0, 0)), "read and left alone");
    }

    #[test]
    fn room_in_pieces_is_not_room() {
        let mut s = Seats::new(4, 8 * UNIT, 8 * UNIT);
        for (seq, n) in [(921, 2), (922, 3), (923, 1)] {
            assert!(s.take(seq, true, n * UNIT, &[seq]).is_some(), "{seq}");
        }
        s.leave(921);
        s.list.iter_mut().filter(|q| q.seq != NOBODY).for_each(|q| q.used = Some(Instant::now()));
        let most = (1..=8 * UNIT).rev().find(|&n| !s.crowded(924, n, (0, 0))).unwrap();
        let held = s.held();
        assert!(s.take(924, true, most, &[924]).is_some());
        assert!(held.iter().all(|q| s.held().contains(q)), "nobody had to go for {most}");
    }

    #[test]
    fn a_conversation_alone_gets_all_of_the_window() {
        let mut s = Seats::new(1, 4 * UNIT, 4 * UNIT);
        let mut at = 1;
        while at <= 4 * UNIT {
            assert_eq!(s.take(7, at == 1, at, &[]), Some((0, None)));
            at += 500;
        }
        assert!(s.take(7, false, 4 * UNIT + 1, &[]).is_none());
        assert!(s.take(8, false, 5, &[]).is_none(), "nobody's");
    }

    #[test]
    fn a_parked_conversation_goes_on() {
        let _alone = SEATED.lock().unwrap_or_else(|e| e.into_inner());
        HELD.lock().unwrap().extend([901, 902]);
        park(901, (0..100).collect());
        park(902, (0..40).chain(500..600).collect());
        park(903, (0..400).collect());
        assert!(unpark(&[0, 1, 2], 0).is_none(), "three tokens of a hundred");
        let ids: Vec<u32> = (0..150).collect();
        assert!(unpark(&ids, 100).is_none(), "its own is as long");
        assert_eq!(unpark(&ids, 10).unwrap().0, 901, "903 has lost its seat");
        assert!(unpark(&ids, 10).is_none());
        over(902);
        assert!(!HELD.lock().unwrap().contains(&902));
    }

    #[test]
    fn a_pass_goes_on_while_somebody_waits_for_it() {
        let [a, b] = [(); 2].map(|_| Arc::new(AtomicBool::new(false)));
        let step = |seq, stop: Option<&Arc<AtomicBool>>| (seq, Step { seq, pos0: 0, n: 9, first: 0, end: 9, want: 1, rows: Vec::new(), cs: Vec::new(), mark: false, stop: stop.cloned(), aside: false });
        let two = [step(1, Some(&a)), step(2, Some(&b))];
        a.store(true, Ordering::Relaxed);
        assert!(!all_left(&two), "the second one still waits");
        b.store(true, Ordering::Relaxed);
        assert!(all_left(&two));
        assert!(!all_left(&[step(1, Some(&a)), step(3, None)]), "a call nobody can end");
        assert!(until(&a, || stop_flag().is_some_and(|s| Arc::ptr_eq(&s, &a))) && stop_flag().is_none());
    }

    #[test]
    fn short_prompts_go_first_and_together() {
        let q: Queue = Queue::new(true, || 4);
        let ask = |seq: u64, n: usize| q.put(Step { seq, pos0: 0, n, first: 0, end: n, want: 1, rows: Vec::new(), cs: Vec::new(), mark: false, stop: None, aside: false }, 2048);
        let long = ask(1, 2048);
        let short = [ask(2, 60), ask(3, 900), ask(4, 30)];
        let who = |b: &[(u64, Step)]| b.iter().map(|b| b.0).collect::<Vec<_>>();
        let first = q.take(2048, |_| true);
        assert_eq!(who(&first), [short[2], short[0], short[1]]);
        q.give(first.iter().map(|(t, s)| (*t, s.seq, Err(No::Seat))).collect(), NAP);
        assert!(q.take(2048, |_| false).is_empty());
        // one whose client has left is not read; one that is being read is waited for
        let gone = ask(5, 700);
        assert!(q.withdraw(gone));
        assert_eq!(who(&q.take(2048, |_| true)), [long]);
        assert!(!q.withdraw(long));
    }

    #[test]
    fn a_short_prompt_leaves_the_queue_of_a_long_pass() {
        let q: Queue = Queue::new(true, || 4);
        let ask = |seq: u64, n: usize| q.put(Step { seq, pos0: 0, n, first: 0, end: n, want: 1, rows: Vec::new(), cs: Vec::new(), mark: false, stop: None, aside: true }, 2048);
        let with = ask(1, 900);
        assert!(!q.long(SHORT), "nothing runs yet");
        let batch = q.take(2048, |_| true);
        assert!(q.long(SHORT) && !q.long(900));
        let late = ask(2, 60);
        assert!(q.turn_beside(late, SHORT).is_none(), "it waits for the end of the long pass");
        assert!(!q.withdraw(late), "it still waits there");
        q.give(batch.iter().map(|(t, s)| (*t, s.seq, Ok(vec![1.0]))).collect(), NAP);
        assert!(matches!(q.turn_beside(with, SHORT), Some(Turn::Done(Ok(_)))), "the one that was in the pass has its answer");
        // beside a pass of short ones it stays
        let one = ask(3, 60);
        let batch = q.take(2048, |_| true);
        let two = ask(4, 60);
        assert!(!q.long(SHORT));
        q.give(batch.iter().map(|(t, s)| (*t, s.seq, Ok(Vec::new()))).collect(), NAP);
        assert!(matches!(q.turn(one), Turn::Done(Ok(_))) && q.withdraw(two));
        // a long one goes in a pass of its own, after those that wait or, when it has waited too long, before them
        let step = |seq, n, aside| Step { seq, pos0: 0, n, first: 0, end: n, want: 1, rows: Vec::new(), cs: Vec::new(), mark: false, stop: None, aside };
        for (seq, n, aside) in [(6, 1500, false), (7, 50, true), (8, 70, true)] {
            q.put(step(seq, n, aside), 2048);
        }
        let who = |b: &[(u64, Step)]| b.iter().map(|b| b.1.seq).collect::<Vec<_>>();
        let batch = q.take(2048, apart(|_| true));
        assert_eq!(who(&batch), [7, 8]);
        q.give(batch.iter().map(|(t, s)| (*t, s.seq, Ok(Vec::new()))).collect(), NAP);
        let batch = q.take(2048, apart(|_| true));
        assert_eq!(who(&batch), [6]);
        q.give(batch.iter().map(|(t, s)| (*t, s.seq, Ok(Vec::new()))).collect(), NAP);
        // told that there is no seat for it
        let three = ask(5, 8);
        let batch = q.take(2048, |_| true);
        q.refuse(batch.iter().map(|b| b.0));
        assert!(!q.runs() && matches!(q.turn(three), Turn::Done(Err(No::Busy))));
    }

    /// One conversation waits while the card runs the other's step: at the end of that pass it waits a little for the other one.
    #[test]
    fn a_step_waits_for_those_of_the_last_pass() {
        let step = |seq| Step { seq, pos0: 0, n: 1, first: 0, end: 1, want: 1, rows: Vec::new(), cs: Vec::new(), mark: false, stop: None, aside: false };
        let ago = |ms| Instant::now().checked_sub(Duration::from_millis(ms)).unwrap();
        let q = |ended: u64| Inner::<Step, Vec<f32>> {
            waiting: vec![(1, ago(90), step(1))],
            done: HashMap::new(),
            recent: vec![(1, ago(95)), (2, ago(ended))],
            pass: Duration::from_millis(100),
            busy: false,
            ended: Some(ago(ended)),
            running: 1,
            tickets: 1,
            most: 8,
        };
        assert!((0..5).any(|_| q(0).left(false, 4) > Duration::ZERO), "it does not wait for the one that was in the last pass");
        assert_eq!(q(40).left(false, 4), Duration::ZERO, "nor does it wait for ever");
        let mut both = q(0);
        both.waiting.push((2, Instant::now(), step(2)));
        assert_eq!(both.left(false, 4), Duration::ZERO, "nobody is missing");
    }

    #[test]
    fn two_conversations_share_their_passes() {
        static Q: Queue = Queue::new(false, || 2);
        static CARD: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let one = |seq: u64| {
            for p in 0..20usize {
                let t = Q.put(Step { seq, pos0: p, n: 1, first: 0, end: p + 1, want: 1, rows: Vec::new(), cs: Vec::new(), mark: false, stop: None, aside: false }, 8);
                loop {
                    if let Turn::Done(s) = Q.turn(t) {
                        assert_eq!(s, Ok(Vec::new()));
                        break;
                    }
                    let Ok(mut card) = CARD.try_lock() else {
                        Q.nap(NAP);
                        continue;
                    };
                    let batch = Q.take(8, |_| true);
                    if !batch.is_empty() {
                        let at = Instant::now();
                        std::thread::sleep(Duration::from_millis(24));
                        card.push(batch.len());
                        Q.give(batch.into_iter().map(|(t, s)| (t, s.seq, Ok(Vec::new()))).collect(), at.elapsed());
                    }
                }
                // the token is chosen and written out
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        std::thread::scope(|s| (1..=2).for_each(|i| drop(s.spawn(move || one(i)))));
        let passes = CARD.lock().unwrap();
        assert_eq!(passes.iter().sum::<usize>(), 40);
        assert!(passes.len() < 30, "{} passes for 2 x 20 steps", passes.len());
    }

    #[test]
    fn steps_of_several_come_together() {
        static Q: Queue = Queue::new(false, || 4);
        static CARD: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let one = |seq: u64| {
            for p in 0..60usize {
                let t = Q.put(Step { seq, pos0: p, n: 1 + (seq as usize + p) % 2, first: 0, end: p + 2, want: 1, rows: vec![seq as f32], cs: Vec::new(), mark: false, stop: None, aside: false }, 8);
                let said = loop {
                    match Q.turn(t) {
                        Turn::Done(s) => break s,
                        Turn::Lead => {}
                    }
                    let Ok(mut card) = CARD.try_lock() else {
                        Q.nap(NAP);
                        continue;
                    };
                    let batch = Q.take(8, |_| true);
                    if batch.is_empty() {
                        continue;
                    }
                    let at = Instant::now();
                    std::thread::sleep(Duration::from_millis(4));
                    assert!(batch.iter().map(|b| b.1.n).sum::<usize>() <= 8);
                    card.push(batch.len());
                    Q.give(batch.into_iter().map(|(t, s)| (t, s.seq, Ok(vec![s.rows[0], s.pos0 as f32]))).collect(), at.elapsed());
                };
                assert_eq!(said, Ok(vec![seq as f32, p as f32]));
            }
        };
        std::thread::scope(|s| (1..=4).for_each(|i| drop(s.spawn(move || one(i)))));
        let passes = CARD.lock().unwrap();
        assert_eq!(passes.iter().sum::<usize>(), 240);
        assert!(passes.len() < 110, "{} passes for 4 x 60 steps", passes.len());
    }
}
