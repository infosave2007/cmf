//! Several GLM-5.4 conversations on one card (`glm_loop` on CUDA and Vulkan): whose keys and values lie where (`Seats`), and
//! the steps of those that answer at the same time in common passes (`Queue`).

use crate::glm_loop::{Cfg, Globals, Layer, Media};
use std::collections::HashMap;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

const NOBODY: u64 = 0;
/// Positions a seat grows by.
const UNIT: usize = 2048;
/// A conversation nobody has asked for so long is not being answered now.
const IDLE: Duration = Duration::from_secs(2);

/// Conversations at once: `CMF_GLM_TALKS`, which `cortiq serve` sets to its slots; 1 by default.
pub(crate) fn talks() -> usize {
    std::env::var("CMF_GLM_TALKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1usize).clamp(1, 8)
}

/// Positions of all conversations together, `ctx` those of one at most: `CMF_GLM_POOL`, by default two full ones.
pub(crate) fn pool(ctx: usize) -> usize {
    let n = std::env::var("CMF_GLM_POOL").ok().and_then(|v| v.trim().parse::<usize>().ok());
    n.unwrap_or(ctx * talks().min(2)).max(ctx).next_multiple_of(UNIT)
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

    pub fn base(&self, i: usize) -> usize {
        self.list[i].base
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

    /// Somebody who is being answered now would have to go for a new conversation of `end` positions.
    pub fn crowded(&self, seq: u64, end: usize) -> bool {
        let busy = |s: &&Seat| s.seq != NOBODY && s.seq != seq && s.used.is_some_and(|t| t.elapsed() < IDLE) && !parked(s.seq);
        let (n, took) = self.list.iter().filter(busy).fold((0, 0), |(n, c), s| (n + 1, c + s.cap));
        n >= self.list.len() || (n > 0 && took + self.wish(end) > self.pool)
    }

    fn wish(&self, end: usize) -> usize {
        (end + UNIT / 2).next_multiple_of(UNIT).min(self.ctx.max(end))
    }

    /// The seat of `seq` with room for `end` positions, and what must be copied first. `fresh`: it begins anew, and gets the
    /// seat of the one idle longest if there is no other. None: it has no seat, or no room even without those not in `keep`.
    pub fn take(&mut self, seq: u64, fresh: bool, end: usize, keep: &[u64]) -> Option<(usize, Option<Move>)> {
        if end > self.ctx {
            tracing::warn!("glm_loop: position {end} of {} (CMF_GLM_CTX)", self.ctx);
            return None;
        }
        let i = match self.of(seq) {
            Some(i) => i,
            None if fresh => {
                let i = (0..self.list.len()).filter(|&i| self.list[i].seq == NOBODY || !keep.contains(&self.list[i].seq)).min_by_key(|&i| (self.list[i].seq != NOBODY, !parked(self.list[i].seq), self.list[i].used))?;
                self.list[i] = Seat { seq, base: 0, cap: 0, used: None };
                i
            }
            None => return None,
        };
        self.list[i].used = Some(Instant::now());
        let (base, cap) = (self.list[i].base, self.list[i].cap);
        if cap >= end {
            return Some((i, None));
        }
        let wish = self.wish(end);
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
            let gone = (0..self.list.len()).filter(|&j| j != i && self.list[j].cap > 0 && !keep.contains(&self.list[j].seq)).min_by_key(|&j| (!parked(self.list[j].seq), self.list[j].used));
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

/// A step a conversation waits for: `n` rows from position `pos0` on, their embeddings and angles.
pub(crate) struct Step {
    pub seq: u64,
    pub pos0: usize,
    pub n: usize,
    pub first: u32,
    pub rows: Vec<f32>,
    pub cs: Vec<f32>,
}

/// The logits of a step's rows; None: the card did not run it.
pub(crate) type Said = Option<Vec<f32>>;

pub(crate) enum Turn {
    Done(Said),
    /// A pass is due, and nobody runs one.
    Lead,
}

struct Inner {
    waiting: Vec<(u64, Instant, Step)>,
    done: HashMap<u64, Said>,
    /// Who took part in the last passes, and when.
    recent: Vec<(u64, Instant)>,
    /// A pass takes about so long.
    pass: Duration,
    /// Somebody runs a pass.
    busy: bool,
    tickets: u64,
    most: usize,
}

impl Inner {
    /// How long the steps that wait are to wait on for others that are likely to come.
    fn left(&mut self) -> Duration {
        let Some(first) = self.waiting.iter().map(|w| w.1).min() else { return Duration::from_millis(1) };
        let window = self.pass * 2 + Duration::from_millis(20);
        self.recent.retain(|r| r.1.elapsed() < window);
        let here = |seq: u64| self.waiting.iter().any(|w| w.2.seq == seq);
        if self.waiting.iter().map(|w| w.2.n).sum::<usize>() >= self.most || self.recent.iter().all(|r| here(r.0)) {
            return Duration::ZERO;
        }
        let patience = (self.pass / 4).clamp(Duration::from_micros(300), Duration::from_millis(25));
        patience.saturating_sub(first.elapsed())
    }
}

/// The steps that wait for the card. Whoever finds a pass due and the card free runs it for all of them.
pub(crate) struct Queue {
    inner: Mutex<Option<Inner>>,
    bell: Condvar,
}

/// What the card's stack waits by when somebody else has the card.
pub(crate) const NAP: Duration = Duration::from_micros(200);

/// The steps for the card.
pub(crate) static STEPS: Queue = Queue::new();
/// Whose caches the card holds, readable while a pass runs.
pub(crate) static HELD: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Conversations that are over: their seats are free.
static OVER: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Conversations nobody is answering now, with their tokens, the last one at the end: while the card keeps their caches,
/// a request that goes on with one of them reads only what is new, whichever slot it has come to.
static PARKED: Mutex<Vec<(u64, Vec<u32>)>> = Mutex::new(Vec::new());
/// Seats beside those of the conversations that are answered at once.
pub(crate) const SPARE: usize = 4;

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

fn parked(seq: u64) -> bool {
    PARKED.lock().unwrap().iter().any(|p| p.0 == seq)
}

/// Nobody goes on with this conversation.
pub(crate) fn over(seq: u64) {
    let mut held = HELD.lock().unwrap();
    if let Some(i) = held.iter().position(|&s| s == seq) {
        held.swap_remove(i);
        OVER.lock().unwrap().push(seq);
    }
}

impl Queue {
    pub const fn new() -> Self {
        Self { inner: Mutex::new(None), bell: Condvar::new() }
    }

    fn with<T>(&self, f: impl FnOnce(&mut Inner) -> T) -> T {
        let mut q = self.inner.lock().unwrap();
        f(q.get_or_insert_with(|| Inner { waiting: Vec::new(), done: HashMap::new(), recent: Vec::new(), pass: Duration::from_millis(5), busy: false, tickets: 0, most: usize::MAX }))
    }

    /// `most`: the rows of a pass.
    pub fn put(&self, step: Step, most: usize) -> u64 {
        let t = self.with(|q| {
            q.most = most;
            q.tickets += 1;
            q.waiting.push((q.tickets, Instant::now(), step));
            q.tickets
        });
        self.bell.notify_all();
        t
    }

    pub fn turn(&self, ticket: u64) -> Turn {
        loop {
            let left = match self.with(|q| {
                if let Some(d) = q.done.remove(&ticket) {
                    return Err(d);
                }
                Ok(if q.busy { NAP * 5 } else { q.left() })
            }) {
                Err(d) => return Turn::Done(d),
                Ok(l) => l,
            };
            if left.is_zero() {
                return Turn::Lead;
            }
            self.nap(left.min(NAP * 5));
        }
    }

    pub fn nap(&self, t: Duration) {
        let q = self.inner.lock().unwrap();
        drop(self.bell.wait_timeout(q, t));
    }

    /// A pass is due: for who holds the card with something longer.
    pub fn due(&self) -> bool {
        self.with(|q| !q.busy && !q.waiting.is_empty() && q.left().is_zero())
    }

    /// The steps of the next pass, `most` rows together; `give` ends it.
    pub fn take(&self, most: usize) -> Vec<(u64, Step)> {
        self.with(|q| {
            let (mut rows, mut out, mut rest) = (0, Vec::new(), Vec::new());
            for (t, at, s) in q.waiting.drain(..) {
                if rows + s.n <= most {
                    rows += s.n;
                    out.push((t, s));
                } else {
                    rest.push((t, at, s));
                }
            }
            q.waiting = rest;
            q.busy = !out.is_empty();
            out
        })
    }

    pub fn give(&self, said: Vec<(u64, u64, Said)>, took: Duration) {
        self.with(|q| {
            q.busy = false;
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

/// Some rows of a prompt: `end` the position behind the prompt's last one, `want` of them have logits.
pub(crate) struct Chunk<'a> {
    pub seq: u64,
    pub ids: &'a [u32],
    pub pos0: usize,
    pub end: usize,
    pub want: usize,
}

/// A model's layers and caches on a card.
pub(crate) trait Stack: Sized {
    const NAME: &'static str;
    fn build(m: &Model) -> Res<Self>;
    fn seats(&mut self) -> &mut Seats;
    /// The rows of a prompt's pass.
    fn rows(&self) -> usize;
    /// One pass for all of `batch`; None where a conversation has lost its caches.
    fn steps(&mut self, m: &Model, batch: &[(u64, Step)]) -> Res<Vec<Said>>;
    /// False: the conversation has lost its caches. Between two layers it lets [`pass`] run when a pass is due.
    fn chunk(&mut self, m: &Model, c: &Chunk, logits: &mut Vec<f32>) -> Res<bool>;
    /// After a call that failed: nothing runs any more.
    fn rest(&mut self);
}

/// The one stack on the card, for whoever locks it, and the models the card does not take.
pub(crate) struct Card<S> {
    dev: Mutex<Option<(u64, S)>>,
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
    let batch = STEPS.take(STEP);
    if batch.is_empty() {
        return;
    }
    let t0 = Instant::now();
    let said = d.steps(m, &batch).unwrap_or_else(|e| {
        failed(d, &e, batch.iter().map(|b| b.1.seq));
        batch.iter().map(|_| None).collect()
    });
    STEPS.give(batch.iter().zip(said).map(|((t, s), said)| (*t, s.seq, said)).collect(), t0.elapsed());
}

impl<S: Stack> Card<S> {
    pub const fn new() -> Self {
        Self { dev: Mutex::new(None), declined: Mutex::new(Vec::new()) }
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
            match S::build(m) {
                Ok(d) => *dev = Some((uid, d)),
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

    /// The card, if nobody has it now.
    fn free(&self) -> Option<std::sync::MutexGuard<'_, Option<(u64, S)>>> {
        match self.dev.try_lock() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::WouldBlock) => None,
            Err(e) => panic!("{e}"),
        }
    }

    /// `ids` at `pos0` of conversation `seq`; the logits of the last `want` rows (at most [`STEP`]). False: the card has not
    /// run them; if it does not hold the conversation any more, its text has to be read again.
    pub fn forward(&self, m: &Model, seq: u64, ids: &[u32], pos0: usize, want: usize, logits: &mut Vec<f32>) -> bool {
        if ids.is_empty() || want > STEP.min(ids.len()) {
            return false;
        }
        if ids.len() > STEP {
            return self.prompt(m, seq, ids, pos0, want, logits);
        }
        let (n, cfg) = (ids.len(), m.cfg);
        let mut s = Step { seq, pos0, n, first: ids[0], rows: vec![0.0; n * cfg.dim], cs: vec![0.0; n * cfg.rope] };
        crate::glm_loop::enter(m.g, cfg, ids, pos0, m.pics, &mut s.rows, &mut s.cs);
        let ticket = STEPS.put(s, STEP);
        loop {
            match STEPS.turn(ticket) {
                Turn::Done(None) => return false,
                Turn::Done(Some(mut l)) => {
                    l.drain(..(n - want) * (l.len() / n));
                    if want > 0 {
                        *logits = l;
                    }
                    return true;
                }
                Turn::Lead => {}
            }
            // a prompt that has the card runs the pass between two of its layers
            let Some(mut dev) = self.free() else {
                STEPS.nap(NAP);
                continue;
            };
            match self.stack(&mut dev, m) {
                Some(d) => pass(d, m),
                None => STEPS.give(STEPS.take(STEP).into_iter().map(|(t, s)| (t, s.seq, None)).collect(), NAP),
            }
        }
    }

    /// [`Self::forward`] of many rows, a pass after another; between them the card is free for other prompts.
    fn prompt(&self, m: &Model, seq: u64, ids: &[u32], pos0: usize, want: usize, logits: &mut Vec<f32>) -> bool {
        let (mut at, end, mut lost) = (0, pos0 + ids.len(), 0);
        while at < ids.len() {
            let left = ids.len() - at;
            if left <= STEP {
                return self.forward(m, seq, &ids[at..], pos0 + at, want, logits);
            }
            let mut dev = self.dev.lock().unwrap();
            let Some(d) = self.stack(&mut dev, m) else { return false };
            // nobody who is being answered makes room for a new prompt: it waits
            if pos0 + at == 0 && d.seats().crowded(seq, end) {
                drop(dev);
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            // the rows with logits stay together
            let n = if left <= d.rows() { left } else { d.rows().min(left - STEP) };
            let c = Chunk { seq, ids: &ids[at..at + n], pos0: pos0 + at, end, want: if n == left { want } else { 0 } };
            match d.chunk(m, &c, logits) {
                Ok(true) => at += n,
                // another one has taken its seat between two parts: from the start again
                Ok(false) if pos0 == 0 && lost < 8 && end <= d.seats().ctx => (at, lost) = (0, lost + 1),
                Ok(false) => return false,
                Err(e) => {
                    failed(d, &e, std::iter::once(seq));
                    return false;
                }
            }
            drop(dev);
            std::thread::yield_now();
        }
        true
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn steps_of_several_come_together() {
        static Q: Queue = Queue::new();
        static CARD: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let one = |seq: u64| {
            for p in 0..60usize {
                let t = Q.put(Step { seq, pos0: p, n: 1 + (seq as usize + p) % 2, first: 0, rows: vec![seq as f32], cs: Vec::new() }, 8);
                let said = loop {
                    match Q.turn(t) {
                        Turn::Done(s) => break s,
                        Turn::Lead => {}
                    }
                    let Ok(mut card) = CARD.try_lock() else {
                        Q.nap(NAP);
                        continue;
                    };
                    let batch = Q.take(8);
                    if batch.is_empty() {
                        continue;
                    }
                    let at = Instant::now();
                    std::thread::sleep(Duration::from_millis(4));
                    assert!(batch.iter().map(|b| b.1.n).sum::<usize>() <= 8);
                    card.push(batch.len());
                    Q.give(batch.into_iter().map(|(t, s)| (t, s.seq, Some(vec![s.rows[0], s.pos0 as f32]))).collect(), at.elapsed());
                };
                assert_eq!(said, Some(vec![seq as f32, p as f32]));
            }
        };
        std::thread::scope(|s| (1..=4).for_each(|i| drop(s.spawn(move || one(i)))));
        let passes = CARD.lock().unwrap();
        assert_eq!(passes.iter().sum::<usize>(), 240);
        assert!(passes.len() < 110, "{} passes for 4 x 60 steps", passes.len());
    }
}
