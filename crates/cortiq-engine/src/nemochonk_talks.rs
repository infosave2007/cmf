//! Several NemoChonk conversations on one card (`nemochonk` on CUDA and Vulkan). Those that answer at the same time go in
//! common passes: a round drafts for all of them, checks all their rows at once, and each then draws its own tokens. Prompts
//! are read in parts, the short ones first; between two layers of a long one the answers go on. Where a conversation's keys
//! and values lie is `glm_loop_talks::Seats`' matter; its recurrent state has a place of its own in every seat.

use crate::glm_loop::No;
use crate::glm_loop_talks::{self as seats, Asks, NAP, Queue, Seats, Turn};
use crate::nemochonk::{Cfg, Check, DraftCost, Globals, Layer, LogitRows, Round};
use crate::nemochonk_vision::Media;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant};

pub(crate) type Res<T> = Result<T, String>;

/// Conversations at once: `CMF_NC_TALKS`, which `cortiq serve` sets to its slots; 1 by default.
pub(crate) fn talks() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    let one = if cfg!(test) { 4 } else { 1 };
    *N.get_or_init(|| std::env::var("CMF_NC_TALKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(one).clamp(1, 8))
}

/// Conversations whose caches the card keeps: some that nobody is answering now go on at once when their next turn comes.
pub(crate) fn seats() -> usize {
    if talks() == 1 { 1 } else { talks() + seats::SPARE }
}

/// The most rows of a round.
pub(crate) fn rows() -> usize {
    if talks() == 1 { 8 } else { 16 }
}

/// Positions of all conversations together, `ctx` those of one at most: `CMF_NC_POOL`; by default two full ones, or one where
/// the memory `grows` with what is used of it.
pub(crate) fn pool(ctx: usize, grows: bool) -> usize {
    if talks() == 1 {
        return ctx;
    }
    let n = std::env::var("CMF_NC_POOL").ok().and_then(|v| v.trim().parse::<usize>().ok());
    n.unwrap_or(if grows { ctx } else { ctx * 2 }).max(ctx).next_multiple_of(2048)
}

/// A loaded model.
#[derive(Clone, Copy)]
pub(crate) struct Model<'a> {
    pub g: &'a Globals,
    pub layers: &'a [Layer],
    pub cfg: &'a Cfg,
}

/// What the front has to know of a model.
pub(crate) trait Loaded: Copy {
    fn uid(&self) -> u64;
    /// Logits of a row.
    fn vocab(&self) -> usize;
}

impl Loaded for Model<'_> {
    fn uid(&self) -> u64 {
        self.g.model.uid()
    }
    fn vocab(&self) -> usize {
        self.g.lm_head.rows()
    }
}

impl Model<'_> {
    /// The embedding of `id`.
    pub fn embed(&self, id: u32, row: &mut [f32]) {
        row.fill(0.0);
        if (id as usize) < self.g.embed.rows() {
            self.g.embed.row_f32(id as usize, row);
        }
    }
}

/// `n` rows of one conversation in a pass, from its row `row` on: at `pos` of the conversation in seat `seat`, whose keys and
/// values begin at position `base` of the caches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Seg {
    pub seat: usize,
    pub base: usize,
    pub row: usize,
    pub n: usize,
    pub pos: usize,
}

/// A row of the draft layer: `token` at `pos` after the last hidden row of the conversation, or after row `after` of the
/// draft step before this one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Draft {
    pub seat: usize,
    pub base: usize,
    pub pos: usize,
    pub token: u32,
    pub after: Option<usize>,
}

impl Asks for Round {
    fn seq(&self) -> u64 {
        self.seq
    }
    /// It takes one row at least, and what the others leave.
    fn rows(&self) -> usize {
        1
    }
}

/// A part of a prompt.
pub(crate) struct Part {
    pub seq: u64,
    pub pos: usize,
    pub ids: Vec<u32>,
    /// Rows of pictures, by their place in `ids`.
    pub pics: Vec<(usize, Vec<f32>)>,
    /// The position behind the prompt's last one.
    pub end: usize,
    /// The logits after the last row; the conversation can come back to here.
    pub want: bool,
}

impl Asks for Part {
    fn seq(&self) -> u64 {
        self.seq
    }
    fn rows(&self) -> usize {
        self.ids.len()
    }
}

/// The model on a card. Every call that fails leaves the seats it was for without anything of worth.
pub(crate) trait Stack: Sized {
    const NAME: &'static str;
    type M<'a>: Loaded;
    fn build(m: &Self::M<'_>) -> Res<Self>;
    fn seats(&mut self) -> &mut Seats;
    /// The rows of prompts read in one go at most, and those of a block of them.
    fn spans(&self) -> [usize; 2];
    /// The draft layer is there.
    fn drafts(&self) -> bool;
    /// The seat of `seq` with room for `end` positions, its keys and values where the seat has them now; `keep`: who must not
    /// lose theirs for it. A `fresh` one begins with empty states. None: it has lost its place, or there is no room.
    fn sit(&mut self, m: &Self::M<'_>, seq: u64, fresh: bool, end: usize, keep: &[u64]) -> Res<Option<usize>>;
    /// The position a seat's recurrent state stands at.
    fn stands(&self, seat: usize) -> usize;
    /// Back to where the last prompt ended, if that is `pos`.
    fn back(&mut self, m: &Self::M<'_>, seat: usize, pos: usize) -> Res<bool>;
    /// One step of the draft layer: a token and its chance after each row.
    fn draft(&mut self, m: &Self::M<'_>, rows: &[Draft]) -> Res<Vec<(u32, f32)>>;
    /// The rows `ids` of `segs` through the model; each row's pick, or its logits.
    fn check(&mut self, m: &Self::M<'_>, segs: &[Seg], ids: &[u32], greedy: bool) -> Res<(Vec<u32>, LogitRows)>;
    /// Of the rows of `seg`, the last check's segment `at`, the first `keep` hold. `own`: the draft layer has seen the token at
    /// hand.
    fn keep(&mut self, m: &Self::M<'_>, seg: &Seg, at: usize, keep: usize, own: bool) -> Res<()>;
    /// Parts of prompts, each `(seat, base, part)`, and the logits after those that want them. `between` is called where the
    /// card can do something else in between.
    fn read(&mut self, m: &Self::M<'_>, parts: &[(usize, usize, &Part)], between: &mut dyn FnMut(&mut Self) -> Res<()>) -> Res<Vec<Vec<f32>>>;
    /// Nothing runs any more.
    fn rest(&mut self);
}

/// Who waits for the card, and for what.
struct Lines {
    rounds: Queue<Round, Check>,
    reads: Queue<Part, Vec<f32>>,
    /// Prompts that are about to take the card: nobody else starts anything on it.
    first: AtomicUsize,
    /// Of the rows of whose round how many hold: said by who drew the tokens, done by who has the card.
    drawn: Mutex<Vec<(u64, usize)>>,
    bell: Condvar,
}

/// A prompt this short is read between two layers of a long one.
const ASIDE: usize = 1024;
/// A conversation whose tokens are not drawn by then never comes back.
const LOST: Duration = Duration::from_secs(20);

/// What draft checks cost, of one conversation and of several.
static COST: Mutex<[DraftCost; 2]> = Mutex::new([DraftCost::NONE, DraftCost::MANY]);

/// The last round until all its tokens are drawn.
#[derive(Default)]
struct Last {
    open: Vec<(u64, Seg, usize, bool)>,
    /// Which cost model chose these drafts, even after all but one conversation have drawn.
    several: bool,
    /// When its check began, and what it had: rows, drafts of the draft layer and their milliseconds, tokens so far.
    began: Option<Instant>,
    rows: usize,
    drafts: usize,
    draft_ms: f32,
    tokens: usize,
    /// Whose prompt has the card: they keep their seats while the others' rounds go in between.
    reading: Vec<u64>,
}

struct On<S> {
    uid: u64,
    d: S,
    last: Last,
}

/// The one stack on the card, for whoever locks it, and the models the card does not take.
pub(crate) struct Card<S> {
    lines: Lines,
    dev: Mutex<Option<On<S>>>,
    /// Positions of a conversation at most, rows of a prompt's part and of a block; 0: there is no stack yet.
    size: [AtomicUsize; 3],
    /// The draft layer is on the card.
    drafts: AtomicBool,
    declined: Mutex<Vec<u64>>,
}

fn free_seats<S: Stack>(d: &mut S, seqs: impl IntoIterator<Item = u64>) {
    seqs.into_iter().for_each(|s| d.seats().leave(s));
    seats::hold(d.seats().held());
}

/// The rows of the last round that hold stay, the others go: for everybody, waiting for those who are still drawing.
fn settle<S: Stack>(q: &Lines, d: &mut S, last: &mut Last, m: &S::M<'_>, wait: bool) {
    let t0 = Instant::now();
    // whose round is gone by now has nothing to say any more
    q.drawn.lock().unwrap().retain(|w| last.open.iter().any(|o| o.0 == w.0));
    while !last.open.is_empty() {
        let mut drawn = q.drawn.lock().unwrap();
        let Some(i) = drawn.iter().position(|w| last.open.iter().any(|o| o.0 == w.0)) else {
            if !wait {
                return;
            }
            if t0.elapsed() > LOST {
                tracing::error!("{}: tokens of {} conversations were never drawn", S::NAME, last.open.len());
                drop(drawn);
                free_seats(d, last.open.drain(..).map(|o| o.0));
                return;
            }
            drop(q.bell.wait_timeout(drawn, Duration::from_millis(1)));
            continue;
        };
        let (seq, keep) = drawn.swap_remove(i);
        drop(drawn);
        let i = last.open.iter().position(|o| o.0 == seq).expect("found above");
        let (_, seg, at, own) = last.open.remove(i);
        last.tokens += keep;
        // its place may have gone since
        let here = d.seats().of(seq) == Some(seg.seat);
        if here && let Err(e) = d.keep(m, &seg, at, keep, own) {
            tracing::error!("{}: {e}", S::NAME);
            free_seats(d, [seq]);
        }
        if last.open.is_empty() && let Some(t) = last.began.take() {
            if last.drafts > 0 || last.several {
                let ms = t.elapsed().as_secs_f32() * 1e3;
                COST.lock().unwrap()[last.several as usize].add(last.rows, ms, last.drafts, last.draft_ms, last.tokens);
            }
        }
    }
}

/// The rounds that wait, in one pass.
fn rounds<S: Stack>(q: &Lines, d: &mut S, last: &mut Last, m: &S::M<'_>) {
    settle(q, d, last, m, true);
    let batch = q.rounds.take(talks().max(1), |_| true);
    if batch.is_empty() {
        return;
    }
    let t0 = Instant::now();
    let (tickets, batch): (Vec<(u64, u64)>, Vec<Round>) = batch.into_iter().map(|(t, r)| ((t, r.seq), r)).unzip();
    let said = round(d, last, m, batch).unwrap_or_else(|e| {
        tracing::error!("{}: {e}", S::NAME);
        d.rest();
        last.open.clear();
        free_seats(d, tickets.iter().map(|t| t.1));
        tickets.iter().map(|_| Err(No::Failed)).collect()
    });
    q.rounds.give(tickets.into_iter().zip(said).map(|((t, seq), s)| (t, seq, s)).collect(), t0.elapsed());
}

fn round<S: Stack>(d: &mut S, last: &mut Last, m: &S::M<'_>, mut batch: Vec<Round>) -> Res<Vec<Result<Check, No>>> {
    let most = rows();
    // who has given more drafts than there is room for gives the last ones up
    while batch.iter().map(|r| r.ids.len()).sum::<usize>() > most {
        let i = (0..batch.len()).max_by_key(|&i| batch[i].ids.len()).expect("not empty");
        batch[i].ids.pop();
    }
    let keep: Vec<u64> = batch.iter().map(|r| r.seq).chain(last.reading.iter().copied()).collect();
    let mut seat = vec![None; batch.len()];
    for (r, at) in batch.iter_mut().zip(&mut seat) {
        let window = d.seats().ctx();
        r.ids.truncate(window.saturating_sub(r.pos).max(1));
        r.own = if r.ids.len() > 1 || !d.drafts() { 0 } else { r.own.min(window.saturating_sub(r.pos + 1)) };
        let end = r.pos + r.ids.len().max(1 + r.own);
        *at = d.sit(m, r.seq, false, end, &keep)?;
        if let Some(s) = *at && d.stands(s) != r.pos {
            tracing::debug!("{}: a conversation goes on at {} and stands at {}", S::NAME, r.pos, d.stands(s));
            free_seats(d, [r.seq]);
            *at = None;
        }
    }
    seats::hold(d.seats().held());
    // Only conversations in this check share its cost, not idle slots or requests without a seat.
    let several = seat.iter().flatten().count() > 1;
    // the draft layer's, one more for each of them as long as it is likely enough to hold
    let (row, draft, step) = COST.lock().unwrap()[several as usize].shares();
    let go_on = (row + draft) / 0.75;
    let t_draft = Instant::now();
    let mut chances: Vec<Vec<(u32, f32)>> = vec![Vec::new(); batch.len()];
    let mut went: Vec<(usize, usize)> = (0..batch.len()).filter(|&i| seat[i].is_some() && batch[i].own > 0).map(|i| (i, 0)).collect();
    let mut first = true;
    while !went.is_empty() {
        let asked: Vec<Draft> = went
            .iter()
            .map(|&(i, after)| {
                let (r, s) = (&batch[i], seat[i].expect("seated"));
                let (j, base) = (chances[i].len(), d.seats().base(s));
                Draft { seat: s, base, pos: r.pos + j - 1, token: chances[i].last().map_or(r.ids[0], |c| c.0), after: (!first).then_some(after) }
            })
            .collect();
        first = false;
        let got = d.draft(m, &asked)?;
        let mut on = Vec::new();
        for (at, (&(i, _), (t, p))) in went.iter().zip(got).enumerate() {
            let chance = p * chances[i].last().map_or(1.0, |c| c.1);
            chances[i].push((t, chance));
            if chances[i].len() < batch[i].own && (batch[i].fixed || chance >= go_on) {
                on.push((i, at));
            }
        }
        went = on;
    }
    let drafted: usize = chances.iter().map(Vec::len).sum();
    let draft_ms = t_draft.elapsed().as_secs_f32() * 1e3;
    // those worth a row, the likeliest first while there is room
    if !several {
        for (r, c) in batch.iter_mut().zip(&mut chances).filter(|(_, c)| !c.is_empty()) {
            let all: Vec<f32> = c.iter().map(|c| c.1).collect();
            c.truncate(if r.fixed { all.len() } else { DraftCost::worth(&all, row, step) });
        }
    } else {
        let free = most - (0..batch.len()).filter(|&i| seat[i].is_some()).map(|i| batch[i].ids.len()).sum::<usize>();
        let mut all: Vec<(f32, usize)> = chances.iter().enumerate().flat_map(|(i, c)| c.iter().map(move |c| (c.1, i))).collect();
        all.retain(|&(p, i)| p > row || batch[i].fixed);
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        all.truncate(free);
        for (i, c) in chances.iter_mut().enumerate() {
            c.truncate(all.iter().filter(|a| a.1 == i).count());
        }
    }
    for (r, c) in batch.iter_mut().zip(&chances) {
        r.ids.extend(c.iter().map(|c| c.0));
    }
    let (mut segs, mut ids, mut whose) = (Vec::new(), Vec::new(), Vec::new());
    for (i, r) in batch.iter().enumerate() {
        let Some(s) = seat[i] else { continue };
        segs.push(Seg { seat: s, base: d.seats().base(s), row: ids.len(), n: r.ids.len(), pos: r.pos });
        ids.extend_from_slice(&r.ids);
        whose.push(i);
    }
    let mut out: Vec<Result<Check, No>> = batch.iter().map(|_| Err(No::Seat)).collect();
    if segs.is_empty() {
        return Ok(out);
    }
    let began = Instant::now();
    let greedy = whose.iter().all(|&i| batch[i].greedy);
    let (picks, logits) = d.check(m, &segs, &ids, greedy)?;
    let vocab = m.vocab();
    let reading = std::mem::take(&mut last.reading);
    *last = Last { open: Vec::new(), several, began: Some(began), rows: ids.len(), drafts: drafted, draft_ms, tokens: 0, reading };
    for (at, (seg, &i)) in segs.iter().zip(&whose).enumerate() {
        let r = &mut batch[i];
        let logits = logits.part(seg.row * vocab, seg.n * vocab);
        let picks = match greedy {
            true => picks[seg.row..seg.row + seg.n].to_vec(),
            // beside others that draw from their logits
            false if r.greedy => logits.chunks_exact(vocab).map(|l| crate::sampler::argmax(l)).collect(),
            false => Vec::new(),
        };
        last.open.push((r.seq, *seg, at, !chances[i].is_empty()));
        out[i] = Ok(Check { ids: std::mem::take(&mut r.ids), picks, logits, chances: chances[i].iter().map(|c| c.1).collect() });
    }
    Ok(out)
}

/// The prompts that wait, as many together as go in one: the short ones, or parts of long ones. A short one among those
/// would have its answer only when they are read; it goes before them or between two of their layers. `short`: no others are
/// read. False: whoever waits has to wait for a seat.
fn read<S: Stack>(q: &Lines, d: &mut S, last: &mut Last, m: &S::M<'_>, aside: bool, short: bool) -> bool {
    settle(q, d, last, m, true);
    let (most, mut more, mut short) = (if aside { ASIDE } else { d.spans()[0] }, (0, 0), short.then_some(true));
    let batch = {
        let seats = d.seats();
        q.reads.take(most, |s: &Part| {
            if short.is_some_and(|short| short != (s.rows() <= ASIDE)) {
                return false;
            }
            if !(s.pos > 0 && seats.of(s.seq).is_some()) {
                // nobody who is being answered makes room for a new prompt: it waits
                if seats.crowded(s.seq, s.end, more) {
                    return false;
                }
                more = (more.0 + 1, more.1 + seats.wish(s.end));
            }
            short = Some(s.rows() <= ASIDE);
            true
        })
    };
    if batch.is_empty() {
        return false;
    }
    let t0 = Instant::now();
    let said = read_parts(q, d, last, m, &batch, aside).unwrap_or_else(|e| {
        tracing::error!("{}: {e}", S::NAME);
        d.rest();
        last.open.clear();
        free_seats(d, batch.iter().map(|b| b.1.seq));
        batch.iter().map(|_| Err(No::Failed)).collect()
    });
    q.reads.tell(batch.iter().zip(said).map(|((t, p), s)| (*t, p.seq, s)).collect(), t0.elapsed(), aside);
    true
}

fn read_parts<S: Stack>(q: &Lines, d: &mut S, last: &mut Last, m: &S::M<'_>, batch: &[(u64, Part)], aside: bool) -> Res<Vec<Result<Vec<f32>, No>>> {
    let own: Vec<u64> = batch.iter().map(|b| b.1.seq).collect();
    let keep: Vec<u64> = own.iter().chain(&last.reading).copied().collect();
    let (mut parts, mut whose) = (Vec::new(), Vec::new());
    for (i, (_, p)) in batch.iter().enumerate() {
        let Some(s) = d.sit(m, p.seq, p.pos == 0, p.end, &keep)? else { continue };
        if d.stands(s) != p.pos && !d.back(m, s, p.pos)? {
            free_seats(d, [p.seq]);
            continue;
        }
        parts.push((s, 0, p));
        whose.push(i);
    }
    // a seat may have moved for the next one
    for p in &mut parts {
        p.1 = d.seats().base(p.0);
    }
    seats::hold(d.seats().held());
    let mut out: Vec<Result<Vec<f32>, No>> = batch.iter().map(|_| Err(No::Seat)).collect();
    if parts.is_empty() {
        return Ok(out);
    }
    if !aside {
        last.reading = own;
    }
    // the answers of the others, and short prompts, take turns with this one's layers; a short one, whose layers take less
    // than a round does, goes first, and what came meanwhile is read after it, together
    let short = parts.iter().map(|p| p.2.ids.len()).sum::<usize>() <= ASIDE;
    let mut since = Instant::now();
    let mut between = |d: &mut S| -> Res<()> {
        if aside || talks() == 1 || (short && (q.rounds.rests() || !q.rounds.due(usize::MAX))) {
            return Ok(());
        }
        if short {
            rounds(q, d, last, m);
            settle(q, d, last, m, true);
            return Ok(());
        }
        let (worked, t0) = (since.elapsed(), Instant::now());
        loop {
            if q.reads.waits(ASIDE) {
                read(q, d, last, m, true, true);
            }
            if q.rounds.due(usize::MAX) {
                rounds(q, d, last, m);
            } else if t0.elapsed() > worked.min(NAP * 10) && !q.rounds.expects() {
                break;
            } else {
                q.rounds.nap(NAP);
            }
            if t0.elapsed() >= worked {
                break;
            }
        }
        // the layer writes over what the last round has left
        settle(q, d, last, m, true);
        since = Instant::now();
        Ok(())
    };
    let said = d.read(m, &parts, &mut between);
    if !aside {
        last.reading.clear();
    }
    let said = said?;
    for (i, s) in whose.into_iter().zip(said) {
        out[i] = Ok(s);
    }
    Ok(out)
}

impl<S: Stack> Card<S> {
    pub const fn new() -> Self {
        let lines = Lines {
            rounds: Queue::new(false, talks),
            reads: Queue::new(true, talks),
            first: AtomicUsize::new(0),
            drawn: Mutex::new(Vec::new()),
            bell: Condvar::new(),
        };
        Self { lines, dev: Mutex::new(None), size: [const { AtomicUsize::new(0) }; 3], drafts: AtomicBool::new(false), declined: Mutex::new(Vec::new()) }
    }

    /// The stack of this model, built if it is not there yet. None: the card does not take it.
    fn stack<'a>(&self, dev: &'a mut Option<On<S>>, m: &S::M<'_>) -> Option<&'a mut On<S>> {
        let uid = m.uid();
        if self.declined.lock().unwrap().contains(&uid) {
            return None;
        }
        if dev.as_ref().is_none_or(|d| d.uid != uid) {
            *dev = None;
            seats::hold(Vec::new());
            self.size[0].store(0, Ordering::Relaxed);
            match S::build(m) {
                Ok(mut d) => {
                    let [part, block] = d.spans();
                    self.size[1].store(part, Ordering::Relaxed);
                    self.size[2].store(block, Ordering::Relaxed);
                    self.drafts.store(d.drafts(), Ordering::Relaxed);
                    self.size[0].store(d.seats().ctx(), Ordering::Release);
                    *dev = Some(On { uid, d, last: Last::default() });
                }
                Err(e) => {
                    if std::env::var("CMF_NC_DEBUG").is_ok() {
                        eprintln!("[{}] build declined: {e}", S::NAME);
                    }
                    tracing::warn!("{} declined: {e}; the processor goes on", S::NAME);
                    crate::nemochonk_host::release_experts(uid);
                    self.declined.lock().unwrap().push(uid);
                    return None;
                }
            }
        }
        let on = dev.as_mut()?;
        on.d.seats().tidy();
        Some(on)
    }

    /// The card, if nobody has it now or is about to read a prompt on it.
    fn free(&self) -> Option<MutexGuard<'_, Option<On<S>>>> {
        if self.lines.first.load(Ordering::Relaxed) > 0 {
            return None;
        }
        match self.dev.try_lock() {
            Ok(g) => Some(g),
            Err(TryLockError::WouldBlock) => None,
            Err(e) => panic!("{e}"),
        }
    }

    /// The card for a prompt, before everybody else.
    fn first(&self) -> MutexGuard<'_, Option<On<S>>> {
        self.lines.first.fetch_add(1, Ordering::Relaxed);
        let g = self.dev.lock().unwrap();
        self.lines.first.fetch_sub(1, Ordering::Relaxed);
        g
    }

    /// [`Self::first`] for a part of a prompt. None: another one has begun to read meanwhile, and may have this one between two
    /// of its layers; waiting for the card itself, it would learn of its answer only when that long prompt's part is over.
    fn first_to_read(&self) -> Option<MutexGuard<'_, Option<On<S>>>> {
        self.lines.first.fetch_add(1, Ordering::Relaxed);
        let g = loop {
            match self.dev.try_lock() {
                Ok(g) => break Some(g),
                Err(TryLockError::WouldBlock) if self.lines.reads.runs() => break None,
                Err(TryLockError::WouldBlock) => self.lines.reads.nap(NAP),
                Err(e) => panic!("{e}"),
            }
        };
        self.lines.first.fetch_sub(1, Ordering::Relaxed);
        g
    }

    /// The token at hand and its drafts in the next common pass. Whoever gets an answer says how much of it holds: [`Self::drew`].
    pub fn round(&self, m: &S::M<'_>, r: Round) -> Result<Check, No> {
        let ticket = self.lines.rounds.put(r, talks());
        loop {
            if let Turn::Done(said) = self.lines.rounds.turn(ticket) {
                return said;
            }
            let Some(mut dev) = self.free() else {
                self.lines.rounds.nap(NAP);
                continue;
            };
            match self.stack(&mut dev, m) {
                Some(on) => rounds(&self.lines, &mut on.d, &mut on.last, m),
                None => self.lines.rounds.give(self.lines.rounds.take(usize::MAX, |_| true).into_iter().map(|(t, r)| (t, r.seq, Err(No::Card))).collect(), NAP),
            }
        }
    }

    /// The first `keep` rows of the last round of `seq` hold.
    pub fn drew(&self, m: &S::M<'_>, seq: u64, keep: usize) {
        self.lines.drawn.lock().unwrap().push((seq, keep));
        self.lines.bell.notify_all();
        // the card can begin with it while the token goes out
        if let Some(mut dev) = self.free()
            && let Some(on) = dev.as_mut().filter(|on| on.uid == m.uid())
        {
            settle(&self.lines, &mut on.d, &mut on.last, m, false);
        }
    }

    fn ask(&self, m: &S::M<'_>, p: Part) -> Result<Vec<f32>, No> {
        // whoever reads for others comes back when all of it is read: a short prompt never does that for a long one
        let short = p.rows() <= ASIDE;
        let ticket = self.lines.reads.put(p, usize::MAX);
        let mut seated = true;
        loop {
            if let Turn::Done(said) = self.lines.reads.turn(ticket) {
                return said;
            }
            if seats::stopped() && self.lines.reads.withdraw(ticket) {
                return Err(No::Left);
            }
            // a prompt that has the card runs the others' rounds between two of its layers
            let mut dev = if seated {
                let Some(g) = self.first_to_read() else { continue };
                g
            } else if let Some(g) = self.free() {
                g
            } else {
                self.lines.reads.nap(NAP);
                continue;
            };
            match self.stack(&mut dev, m) {
                Some(on) => {
                    // without a seat it looks again now and then, and nobody waits for it
                    seated = read(&self.lines, &mut on.d, &mut on.last, m, false, short);
                    if !seated {
                        drop(dev);
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                None => self.lines.reads.give(self.lines.reads.take(usize::MAX, |_| true).into_iter().map(|(t, p)| (t, p.seq, Err(No::Card))).collect(), NAP),
            }
        }
    }

    /// `ids` at `pos` of conversation `seq`; the logits after the last one when `want`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, m: &S::M<'_>, seq: u64, ids: &[u32], pos: usize, want: bool, logits: &mut Vec<f32>, media: Option<&Media>) -> Result<(), No> {
        if ids.is_empty() {
            return Err(No::Card);
        }
        let end = pos + ids.len();
        if self.size[0].load(Ordering::Acquire) == 0 || pos == 0 {
            // whoever has the card has it for this model, or this one is put on it now
            let free = self.dev.try_lock();
            match free {
                Ok(mut dev) => drop(self.stack(&mut dev, m).ok_or(No::Card)?),
                Err(TryLockError::WouldBlock) if self.size[0].load(Ordering::Acquire) > 0 => {}
                Err(_) => drop(self.stack(&mut self.first(), m).ok_or(No::Card)?),
            }
        }
        let [window, span, block] = [0, 1, 2].map(|i| self.size[i].load(Ordering::Acquire));
        if end > window {
            tracing::error!("{}: {end} positions, and the card has room for {window}", S::NAME);
            return Err(No::Failed);
        }
        if let [token] = *ids
            && pos > 0
            && want
            && media.and_then(|p| p.row(pos)).is_none()
        {
            let said = self.round(m, Round { seq, pos, ids: vec![token], own: 0, fixed: false, greedy: false })?;
            logits.clear();
            logits.extend_from_slice(&said.logits);
            drop(said);
            self.drew(m, seq, 1);
            return Ok(());
        }
        let (mut at, mut lost) = (0, 0);
        while at < ids.len() {
            let left = ids.len() - at;
            // equal parts: a short last one would need nearly as many experts as a long one
            let n = left.div_ceil(left.div_ceil(span)).next_multiple_of(block).min(span).min(left);
            let ids = &ids[at..at + n];
            let pics = (0..n).filter_map(|i| Some((i, media?.row(pos + at + i)?.to_vec()))).collect();
            match self.ask(m, Part { seq, pos: pos + at, ids: ids.to_vec(), pics, end, want: want && n == left }) {
                Ok(l) => {
                    at += n;
                    if want && n == left {
                        *logits = l;
                    }
                }
                // another one has taken its seat between two parts: from the start again
                Err(No::Seat) if pos == 0 && at > 0 && lost < 8 => (at, lost) = (0, lost + 1),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// `f` on the stack of this model, if it is on the card.
    pub fn with<T>(&self, uid: u64, f: impl FnOnce(&mut S) -> T) -> Option<T> {
        self.first().as_mut().filter(|on| on.uid == uid).map(|on| f(&mut on.d))
    }

    /// Whether the draft layer is on the card, without waiting for it.
    pub fn has_drafts(&self) -> bool {
        self.drafts.load(Ordering::Relaxed)
    }

    pub fn look<T>(&self, f: impl FnOnce(&S) -> T) -> Option<T> {
        self.first().as_ref().map(|on| f(&on.d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm_loop_talks::Move;

    const CTX: usize = 6000;
    const VOCAB: usize = 64;

    #[derive(Clone, Copy)]
    struct Toy;
    impl Loaded for Toy {
        fn uid(&self) -> u64 {
            7
        }
        fn vocab(&self) -> usize {
            VOCAB
        }
    }

    fn mix(state: u64, token: u32) -> u64 {
        (state ^ u64::from(token) ^ 0x9e37).wrapping_mul(0x100_0000_01b3).rotate_left(17)
    }

    /// What follows a text: its recurrent state and every token of it have a part.
    fn next(state: u64, keys: &[u32]) -> u32 {
        (keys.iter().fold(state, |s, &k| s.rotate_left(5) ^ u64::from(k)) % VOCAB as u64) as u32
    }

    /// A model whose caches are plain numbers, kept the way a card keeps them.
    struct Desk {
        seats: Seats,
        keys: Vec<u32>,
        state: Vec<(u64, usize)>,
        marks: Vec<(u64, usize)>,
        snap: Vec<(Vec<u64>, usize)>,
        reading: bool,
        draft_chance: f32,
        /// The rows of the prompts read together, pass by pass.
        passes: Vec<Vec<usize>>,
    }

    impl Desk {
        fn rows(&mut self, seat: usize, base: usize, pos: usize, ids: &[u32]) -> (Vec<u64>, Vec<u32>) {
            assert_eq!(self.state[seat].1, pos, "the state stands elsewhere");
            assert_eq!(self.seats.base(seat), base);
            let (mut after, mut said) = (Vec::new(), Vec::new());
            for (i, &t) in ids.iter().enumerate() {
                self.keys[base + pos + i] = t;
                self.state[seat] = (mix(self.state[seat].0, t), pos + i + 1);
                after.push(self.state[seat].0);
                said.push(next(self.state[seat].0, &self.keys[base..base + pos + i + 1]));
            }
            (after, said)
        }
    }

    fn row(best: u32) -> impl Iterator<Item = f32> {
        (0..VOCAB as u32).map(move |i| f32::from(u8::from(i == best)))
    }

    impl Stack for Desk {
        const NAME: &'static str = "a desk";
        type M<'a> = Toy;
        fn build(_: &Toy) -> Res<Self> {
            let (n, pool) = (seats(), CTX * 2);
            Ok(Self { seats: Seats::new(n, pool, CTX), keys: vec![0; pool], state: vec![(0, 0); n], marks: vec![(0, 0); n], snap: Vec::new(), reading: false, draft_chance: 0.9, passes: Vec::new() })
        }
        fn seats(&mut self) -> &mut Seats {
            &mut self.seats
        }
        fn spans(&self) -> [usize; 2] {
            [2048, 256]
        }
        fn drafts(&self) -> bool {
            true
        }
        fn sit(&mut self, _: &Toy, seq: u64, fresh: bool, end: usize, keep: &[u64]) -> Res<Option<usize>> {
            let Some((i, mv)) = self.seats.take(seq, fresh, end, keep) else { return Ok(None) };
            if let Some(Move { from, to, len }) = mv {
                self.keys.copy_within(from..from + len, to);
            }
            if fresh {
                (self.state[i], self.marks[i]) = ((0, 0), (0, 0));
            }
            Ok(Some(i))
        }
        fn stands(&self, seat: usize) -> usize {
            self.state[seat].1
        }
        fn back(&mut self, _: &Toy, seat: usize, pos: usize) -> Res<bool> {
            let there = pos > 0 && self.marks[seat].1 == pos;
            if there {
                self.state[seat] = self.marks[seat];
            }
            Ok(there)
        }
        /// Right every second time.
        fn draft(&mut self, _: &Toy, rows: &[Draft]) -> Res<Vec<(u32, f32)>> {
            Ok(rows.iter().map(|r| ((r.token * 7 + r.pos as u32) % VOCAB as u32, self.draft_chance)).collect())
        }
        fn check(&mut self, _: &Toy, segs: &[Seg], ids: &[u32], greedy: bool) -> Res<(Vec<u32>, LogitRows)> {
            assert!(ids.len() <= rows(), "{} rows", ids.len());
            std::thread::sleep(Duration::from_micros(300));
            self.snap.clear();
            let (mut picks, mut logits) = (Vec::new(), Vec::new());
            for s in segs {
                let (after, said) = self.rows(s.seat, s.base, s.pos, &ids[s.row..s.row + s.n]);
                self.snap.push((after, s.seat));
                logits.extend(said.iter().flat_map(|&t| row(t)));
                picks.extend(said);
            }
            Ok(if greedy { (picks, LogitRows::None) } else { (Vec::new(), LogitRows::Own(logits)) })
        }
        fn keep(&mut self, _: &Toy, seg: &Seg, at: usize, keep: usize, _: bool) -> Res<()> {
            assert_eq!(self.snap[at].1, seg.seat);
            self.state[seg.seat] = (self.snap[at].0[keep - 1], seg.pos + keep);
            Ok(())
        }
        fn read(&mut self, _: &Toy, parts: &[(usize, usize, &Part)], between: &mut dyn FnMut(&mut Self) -> Res<()>) -> Res<Vec<Vec<f32>>> {
            self.passes.push(parts.iter().map(|p| p.2.ids.len()).collect());
            // a long one has the card for some layers, and the others go in between
            if !self.reading {
                self.reading = true;
                for _ in 0..6 {
                    std::thread::sleep(Duration::from_micros(500));
                    between(self)?;
                }
                self.reading = false;
            }
            Ok(parts
                .iter()
                .map(|&(seat, base, p)| {
                    let (_, said) = self.rows(seat, base, p.pos, &p.ids);
                    if p.want {
                        self.marks[seat] = self.state[seat];
                    }
                    if p.want { row(*said.last().unwrap()).collect() } else { Vec::new() }
                })
                .collect())
        }
        fn rest(&mut self) {
            self.reading = false;
        }
    }

    /// The text goes on by `n` tokens at least, from drafts of the text itself, of the draft layer, or none.
    fn answer(card: &Card<Desk>, seq: u64, text: &mut Vec<u32>, n: usize) {
        let (from, end) = (text.len(), text.len() + n);
        let mut round = 0;
        while text.len() < end {
            round += 1;
            let pos = text.len() - 1;
            let mut ids = vec![text[pos]];
            if round % 3 == 0 {
                // two that hold and one that may not
                let mut state = text.iter().fold(0, |s, &t| mix(s, t));
                let mut all = text.clone();
                for _ in 0..2 {
                    let t = next(state, &all);
                    all.push(t);
                    state = mix(state, t);
                    ids.push(t);
                }
                ids.push(5);
            }
            let own = if round % 3 == 1 { 4 } else { 0 };
            let said = card.round(&Toy, Round { seq, pos, ids, own, fixed: false, greedy: round % 2 == 0 }).unwrap();
            let pick = |i: usize| if said.picks.is_empty() { crate::sampler::argmax(&said.logits[i * VOCAB..(i + 1) * VOCAB]) } else { said.picks[i] };
            let mut held = 0;
            while held + 1 < said.ids.len() && pick(held) == said.ids[held + 1] {
                held += 1;
            }
            text.extend_from_slice(&said.ids[1..held + 1]);
            text.push(pick(held));
            drop(said);
            card.drew(&Toy, seq, held + 1);
        }
        // every token is the one this text alone gives
        let mut state = text[..from].iter().fold(0, |s, &t| mix(s, t));
        for i in from..text.len() {
            assert_eq!(text[i], next(state, &text[..i]), "conversation {seq}, token {i} of {}", text.len());
            state = mix(state, text[i]);
        }
    }

    #[test]
    fn draft_cost_counts_only_conversations_that_reach_the_check() {
        let _alone = seats::SEATED.lock().unwrap_or_else(|e| e.into_inner());
        if talks() < 2 {
            return;
        }
        for (asked, seated) in [(1, 1), (2, 1), (2, 2)] {
            let mut d = Desk::build(&Toy).unwrap();
            d.draft_chance = 0.01; // below the price of a row, even on a warm card
            let mut last = Last::default();
            let mut batch = Vec::new();
            for i in 0..asked {
                let seq = 9500 + i as u64;
                if i < seated {
                    let s = d.sit(&Toy, seq, true, 1, &[]).unwrap().unwrap();
                    d.rows(s, d.seats.base(s), 0, &[4]);
                }
                batch.push(Round { seq, pos: 1, ids: vec![5], own: 3, fixed: false, greedy: true });
            }
            let out = round(&mut d, &mut last, &Toy, batch).unwrap();
            assert_eq!(last.several, seated > 1);
            assert_eq!(last.drafts, seated);
            for result in &out[..seated] {
                // Only a conversation alone is guaranteed the first draft.
                assert_eq!(result.as_ref().unwrap().chances.len(), usize::from(seated == 1));
            }
            assert!(out[seated..].iter().all(|r| matches!(r, Err(No::Seat))));
            seats::hold(Vec::new());
        }
    }

    #[test]
    fn conversations_that_answer_together_say_what_they_say_alone() {
        let _alone = seats::SEATED.lock().unwrap_or_else(|e| e.into_inner());
        static CARD: Card<Desk> = Card::new();
        std::thread::scope(|s| {
            for k in 0..4u64 {
                s.spawn(move || {
                    let mut text: Vec<u32> = (0..[40, 5000, 300, 90][k as usize]).map(|i| (i * 7 + k as u32 * 11) % VOCAB as u32).collect();
                    for turn in 0..3 {
                        let seq = 9000 + k * 10 + turn;
                        let mut logits = Vec::new();
                        CARD.forward(&Toy, seq, &text, 0, true, &mut logits, None).unwrap();
                        assert_eq!(crate::sampler::argmax(&logits), next(text.iter().fold(0, |s, &t| mix(s, t)), &text));
                        text.push(crate::sampler::argmax(&logits));
                        answer(&CARD, seq, &mut text, 60);
                        seats::over(seq);
                    }
                });
            }
        });
    }

    #[test]
    fn a_conversation_goes_back_to_where_its_prompt_ended() {
        let _alone = seats::SEATED.lock().unwrap_or_else(|e| e.into_inner());
        static CARD: Card<Desk> = Card::new();
        let (seq, mut logits) = (9100, Vec::new());
        let prompt: Vec<u32> = (0..700).map(|i| i % 50).collect();
        CARD.forward(&Toy, seq, &prompt, 0, true, &mut logits, None).unwrap();
        let mut text = prompt.clone();
        text.push(crate::sampler::argmax(&logits));
        answer(&CARD, seq, &mut text, 30);
        // the answer comes back in other words
        let mut again = prompt.clone();
        again.extend([3, 1, 4, 1, 5]);
        CARD.forward(&Toy, seq, &again[700..], 700, true, &mut logits, None).unwrap();
        assert_eq!(crate::sampler::argmax(&logits), next(again.iter().fold(0, |s, &t| mix(s, t)), &again));
        again.push(crate::sampler::argmax(&logits));
        answer(&CARD, seq, &mut again, 30);
        // from anywhere else it has to be read again
        assert_eq!(CARD.forward(&Toy, seq, &again[600..], 600, true, &mut logits, None), Err(No::Seat));
        // and past the window nothing goes
        assert_eq!(CARD.forward(&Toy, seq, &vec![1; CTX + 1], 0, true, &mut logits, None), Err(No::Failed));
        seats::over(seq);
    }

    #[test]
    fn a_short_prompt_goes_before_the_answers() {
        let _alone = seats::SEATED.lock().unwrap_or_else(|e| e.into_inner());
        static CARD: Card<Desk> = Card::new();
        let rounds = &CARD.lines.rounds;
        let round = |seq: u64| Round { seq, pos: 1, ids: vec![1], own: 0, fixed: false, greedy: true };
        assert!(!rounds.rests(), "nothing has run yet");
        let t = rounds.put(round(9300), 1);
        assert_eq!(rounds.take(1, |_| true).len(), 1);
        rounds.tell(vec![(t, 9300, Err(No::Failed))], Duration::from_millis(400), false);
        // the next one waits already, and is due beside a long prompt, not beside a short one
        rounds.put(round(9300), 1);
        assert!(rounds.rests() && rounds.due(usize::MAX) && !rounds.due(10));
        while rounds.rests() {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(rounds.due(10));
    }

    #[test]
    fn a_question_is_not_read_together_with_a_long_prompt() {
        let _alone = seats::SEATED.lock().unwrap_or_else(|e| e.into_inner());
        static CARD: Card<Desk> = Card::new();
        let part = |seq: u64, n: usize| Part { seq, pos: 0, ids: vec![1; n], pics: Vec::new(), end: n, want: true };
        let (q, mut dev) = (&CARD.lines, CARD.dev.lock().unwrap());
        let on = CARD.stack(&mut dev, &Toy).unwrap();
        // there is room for all of them in one pass
        let long = q.reads.put(part(9400, 1500), usize::MAX);
        // who has asked for a short one does not read a long one for somebody else
        assert!(!read(q, &mut on.d, &mut on.last, &Toy, false, true));
        let short = [9401, 9402].map(|seq| q.reads.put(part(seq, 10), usize::MAX));
        assert!(read(q, &mut on.d, &mut on.last, &Toy, false, false));
        assert_eq!(on.d.passes, [vec![10, 10]]);
        for t in short {
            assert!(matches!(q.reads.turn(t), Turn::Done(Ok(_))));
        }
        assert!(read(q, &mut on.d, &mut on.last, &Toy, false, false));
        assert_eq!(on.d.passes, [vec![10, 10], vec![1500]]);
        assert!(matches!(q.reads.turn(long), Turn::Done(Ok(_))));
        [9400, 9401, 9402].into_iter().for_each(seats::over);
    }

    #[test]
    fn a_question_does_not_wait_for_the_card_while_another_prompt_is_read() {
        let _alone = seats::SEATED.lock().unwrap_or_else(|e| e.into_inner());
        static CARD: Card<Desk> = Card::new();
        let part = |seq: u64, n: usize| Part { seq, pos: 0, ids: vec![1; n], pics: Vec::new(), end: n, want: true };
        // the long one has the card, and has taken the short one between two of its layers
        let card = CARD.dev.lock().unwrap();
        let reads = &CARD.lines.reads;
        let long = reads.put(part(9200, 5000), usize::MAX);
        let short = reads.put(part(9201, 10), usize::MAX);
        let taken = reads.take(usize::MAX, |_| true);
        assert_eq!(taken.len(), 2);
        std::thread::scope(|s| {
            // it comes back, though the card stays taken
            assert!(s.spawn(|| CARD.first_to_read().is_none()).join().unwrap());
            reads.tell(vec![(short, 9201, Ok(vec![2.0]))], NAP, true);
            assert!(matches!(reads.turn(short), Turn::Done(Ok(l)) if l == [2.0]));
            // a card taken by a round of tokens is worth the wait
            reads.tell(vec![(long, 9200, Ok(Vec::new()))], NAP, false);
            let waits = s.spawn(|| CARD.first_to_read().is_some());
            std::thread::sleep(Duration::from_millis(20));
            assert!(!waits.is_finished());
            drop(card);
            assert!(waits.join().unwrap());
        });
        assert_eq!(CARD.lines.first.load(Ordering::Relaxed), 0);
    }
}
