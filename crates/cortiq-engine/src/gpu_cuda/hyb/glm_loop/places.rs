//! Which experts are on the card. A place belongs to no layer: after every step the experts it asked for in vain take the
//! places of the coldest ones of all the layers, brought by a thread of their own while the next steps run. An expert is as
//! warm as it was often asked for, a use of long ago counting less.

use super::super::super::{CardGuard, Ctx};
use super::super::super::qwen4::VmMem;
use super::super::*;
use crate::expert_shelf::{Loan, Room, Shelf};
use crate::nemochonk_host::ExpertBytes;
use cortiq_core::quant::{q2tp_sections, q4tp_sections};
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

pub(super) const NONE: u32 = u32::MAX;
/// Tokens after which a use counts half: what a conversation asks for changes sooner than what the model does.
const HALF_LIFE: f32 = 60.0;
/// How much warmer the expert that comes must be than the one that goes (`CMF_GLM_MARGIN`, percent).
fn margin() -> f32 {
    static M: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *M.get_or_init(|| env("CMF_GLM_MARGIN", 115).max(100) as f32 / 100.0)
}
/// The coldest places looked at after a step.
const COLD: usize = 64;

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// The matrices of one expert in the file: gate, up, down.
pub(super) type Ids = [usize; 3];

/// A matrix of an expert as the card has it: tiles of `rows` x `cols`, two or four bits.
#[derive(Clone, Copy)]
struct Plane {
    two_bits: bool,
    rows: usize,
    cols: usize,
    /// From the start of the expert's place.
    tiles: usize,
    rungs: usize,
    ladder: usize,
    end: usize,
}

impl Plane {
    fn new(two_bits: bool, rows: usize, cols: usize, at: usize) -> Self {
        let groups = rows.div_ceil(16) * (cols / 32);
        let (cc, lad) = plane_offsets(groups * if two_bits { 128 } else { 256 }, groups * cc_bytes());
        Self { two_bits, rows, cols, tiles: at, rungs: at + cc, ladder: at + lad, end: (at + lad + rows * 8 + 64).next_multiple_of(256) }
    }

    fn job(&self, base: u64, kind: i32) -> HyJob {
        let at = |o: usize| base + o as u64;
        HyJob { w: at(self.tiles), aux0: at(self.rungs), aux1: at(self.ladder), rows: self.rows as i32, kind: kind | if self.two_bits { 1 } else { 6 }, ..job_zero() }
    }
}

/// The gate/up pair and the down matrix of an expert in its place.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pair: Plane,
    down: Plane,
    /// `Moe::limit`
    limit: f32,
}

/// An expert's place in the ring by its number, its bytes there as the file has them (`hy_gl_raw_*`).
pub(super) const RAW: usize = 1 << 40;

impl Shape {
    pub(super) fn of(model: &CmfModel, ids: Ids, inter: usize, dim: usize) -> Res<Self> {
        use cortiq_core::TensorDtype as D;
        let two = |i: usize| match model.tensors.get(i).map(|t| t.dtype) {
            Some(D::Q2TiledP) => Ok(true),
            Some(D::Q4TiledP) => Ok(false),
            other => Err(format!("an expert's matrix in {other:?}")),
        };
        let (g, u, d) = (two(ids[0])?, two(ids[1])?, two(ids[2])?);
        if g != u || dim % 32 != 0 || inter % 32 != 0 {
            return Err("an expert's gate and up in different codecs".into());
        }
        let pair = Plane::new(g, 2 * inter, dim, 0);
        Ok(Self { pair, down: Plane::new(d, dim, inter, pair.end), limit: 0.0 })
    }

    pub(super) fn bound(self, limit: f32) -> Self {
        Self { limit, ..self }
    }

    pub(super) fn bytes(&self) -> usize {
        self.down.end
    }

    /// Bytes of the file's planes on the card while they become tiles.
    fn stage(&self) -> usize {
        let one = |two: bool, rows: usize, cols: usize| {
            let (params, _, stride) = if two { q2tp_sections(rows, cols) } else { q4tp_sections(rows, cols) };
            (params + rows * 4 + 64).next_multiple_of(256) + (rows * stride + 64).next_multiple_of(256)
        };
        2 * one(self.pair.two_bits, self.pair.rows / 2, self.pair.cols) + one(self.down.two_bits, self.down.rows, self.down.cols)
    }

    /// The expert's jobs from its place at `base`.
    pub(super) fn jobs(&self, base: u64) -> [HyJob; 2] {
        [HyJob { lim: self.limit, ..self.pair.job(base, 0x100) }, self.down.job(base, 0)]
    }

    /// Where gate, up and down begin in a place that has them as the file does, and the bytes of each. None: they do not fit.
    fn raw(&self) -> Option<[(usize, usize); 3]> {
        let one = |p: &Plane, rows: usize| {
            let (_, codes, stride) = if p.two_bits { q2tp_sections(rows, p.cols) } else { q4tp_sections(rows, p.cols) };
            codes + rows * stride
        };
        let (g, d) = (one(&self.pair, self.pair.rows / 2), one(&self.down, self.down.rows));
        // a word behind the last rung may be read with it
        let step = |n: usize| (n + 4).next_multiple_of(256);
        (2 * step(g) + step(d) <= self.bytes()).then(|| [(0, g), (step(g), g), (2 * step(g), d)])
    }

    /// [`Self::jobs`] of an expert brought by [`Ring::bring_raw`], and the bits of its two launches.
    pub(super) fn raw_jobs(&self, base: u64) -> Option<([HyJob; 2], [usize; 2])> {
        let at = self.raw()?.map(|r| base + r.0 as u64);
        let stride = |p: &Plane| if p.two_bits { q2tp_sections(1, p.cols).2 } else { q4tp_sections(1, p.cols).2 } as i32;
        let pair = HyJob { w: at[0], aux0: at[1], rows: self.pair.rows as i32, kind: 0x100, pad: stride(&self.pair), lim: self.limit, ..job_zero() };
        let down = HyJob { w: at[2], rows: self.down.rows as i32, pad: stride(&self.down), ..job_zero() };
        Some(([pair, down], [&self.pair, &self.down].map(|p| if p.two_bits { 2 } else { 4 })))
    }

    /// The `KDS` index of the two launches.
    pub(super) fn kds(&self) -> [Option<usize>; 2] {
        [self.pair, self.down].map(|p| kd_of(if p.two_bits { 1 } else { 6 }))
    }
}

enum Op {
    /// Bytes `from..to` of a tensor, `at` of them on their way already; `seen`: the card reads them where the host keeps them.
    Put { dst: u64, idx: usize, from: usize, to: usize, seen: bool, at: usize },
    /// The staged planes of a matrix, or of a gate/up pair, into its ladders and tiles; the ladders begin `own` bytes into `a.0`, `b.0`.
    Tile { two_bits: bool, a: (u64, u64), b: (u64, u64), own: u64, stride: i32, ladder: u64, tiles: u64, rungs: u64, rows: i32, cols: i32 },
}

/// What brings an expert from the host to `base` through the staging memory at `stage`.
fn plan(held: &ExpertBytes<'_>, ids: Ids, s: &Shape, base: u64, stage: u64) -> Res<VecDeque<Op>> {
    let mut ops = VecDeque::new();
    let mut at = stage;
    for (p, idxs) in [(&s.pair, &ids[..2]), (&s.down, &ids[2..])] {
        let rows = p.rows / idxs.len();
        let (params, codes, stride) = if p.two_bits { q2tp_sections(rows, p.cols) } else { q4tp_sections(rows, p.cols) };
        let end = codes + rows * stride;
        let mut raw = [(0u64, 0u64); 2];
        for (i, &idx) in idxs.iter().enumerate() {
            if held.get(idx).len() < end {
                return Err("an expert's matrix is short".into());
            }
            let seen = held.pinned(idx).is_some();
            let nib = at;
            // with the rows' ladders behind the planes
            let code = nib + (params + rows * 4 + 64).next_multiple_of(256) as u64;
            at = code + (rows * stride + 64).next_multiple_of(256) as u64;
            raw[i] = (nib, code);
            ops.push_back(Op::Put { dst: nib, idx, from: 0, to: params + rows * 4, seen, at: 0 });
            ops.push_back(Op::Put { dst: code, idx, from: codes, to: end, seen, at: 0 });
        }
        if idxs.len() == 1 {
            raw[1] = raw[0];
        }
        ops.push_back(Op::Tile {
            two_bits: p.two_bits,
            a: raw[0],
            b: raw[1],
            own: params as u64,
            stride: stride as i32,
            ladder: base + p.ladder as u64,
            tiles: base + p.tiles as u64,
            rungs: base + p.rungs as u64,
            rows: p.rows as i32,
            cols: p.cols as i32,
        });
    }
    Ok(ops)
}

/// What turns an expert's staged bytes into tiles.
#[derive(Clone)]
pub(super) struct Packers {
    pub(super) hfx: Arc<HFuncs>,
    pub(super) ladder: cs::CUfunction,
    /// The ways back: the codes of four bits, of two; the ladders and the scales' codes.
    pub(super) unpack: cs::CUfunction,
    pub(super) unpack2: cs::CUfunction,
    pub(super) unrung: cs::CUfunction,
}

unsafe fn tile(c: &Ctx, fx: &Packers, stream: cs::CUstream, op: &Op) -> Res<()> {
    let Op::Tile { two_bits, a, b, own, stride, ladder, tiles, rungs, rows, cols } = op else { return Ok(()) };
    let f = if *two_bits { fx.hfx.repack2 } else { fx.hfx.repack };
    let lanes = (*rows as u64).div_ceil(16) * *cols as u64;
    let pair = i32::from(a != b);
    let (la, lb) = (a.0 + own, b.0 + own);
    unsafe {
        c.launch_on(stream, fx.ladder, ((*rows as u32).div_ceil(256), 1), 256, 0, kargs!(la, lb, *rows, pair, *ladder))?;
        c.launch_on(stream, f, (lanes.div_ceil(256) as u32, 1), 256, 0, kargs!(a.0, a.1, b.0, b.1, *stride, pair, *tiles, *rungs, *rows, *cols))
    }
}

/// Whole experts on their way at once, for the first fill and for a prompt's guests: what one call of [`Bus::send`] queues
/// is there after the event or the wait that follows it on `pack`. The copies have a stream of their own, so that the bus
/// goes on while the card lays out what has come.
pub(super) struct Bus {
    copy: cs::CUstream,
    pub(super) pack: cs::CUstream,
    stage: Buf,
    /// By stage: its bytes have landed; its tiles are done.
    landed: Vec<cs::CUevent>,
    packed: Vec<cs::CUevent>,
    room: usize,
    turn: usize,
    many: usize,
    /// Experts of the host's shelf whose bytes are being copied, each until its event; events to use again.
    lent: VecDeque<(Loan, cs::CUevent)>,
    idle: Vec<cs::CUevent>,
}

// SAFETY: a plain driver handle, used by the thread that holds the device's lock.
unsafe impl Send for Bus {}

impl Bus {
    pub(super) fn new(shape: &Shape, many: usize) -> Res<Self> {
        let room = shape.stage();
        let stage = Buf::direct(room * many)?;
        let stream = || cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr);
        let events = || (0..many).map(|_| cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)).collect::<Res<Vec<_>>>();
        Ok(Self { copy: stream()?, pack: stream()?, stage, landed: events()?, packed: events()?, room, turn: 0, many, lent: VecDeque::new(), idle: Vec::new() })
    }

    pub(super) fn send(&mut self, c: &Ctx, fx: &Packers, held: &ExpertBytes<'_>, ids: Ids, s: &Shape, base: u64) -> Res<()> {
        if s.stage() > self.room {
            return Err("an expert larger than the others".into());
        }
        let at = self.turn;
        self.turn = (at + 1) % self.many;
        let ops = plan(held, ids, s, base, self.stage.ptr + (at * self.room) as u64)?;
        // SAFETY: the bus's own events and streams; an event nobody has recorded yet is no wait.
        let wait = |stream, e| unsafe { cs::cuStreamWaitEvent(stream, e, 0) }.result().map_err(derr);
        wait(self.copy, self.packed[at])?;
        for op in &ops {
            if let Op::Put { dst, idx, from, to, .. } = op {
                let b = &held.get(*idx)[*from..*to];
                // SAFETY: `plan` made room at `dst`. What the card cannot read by itself the driver has copied when the
                // call returns; pinned memory stays as long as the store.
                unsafe { put_async(*dst, b, self.copy)? };
            }
        }
        unsafe { cu::event::record(self.landed[at], self.copy) }.map_err(derr)?;
        self.keep(held, ids[0])?;
        wait(self.pack, self.landed[at])?;
        for op in &ops {
            unsafe { tile(c, fx, self.pack, op)? };
        }
        unsafe { cu::event::record(self.packed[at], self.pack) }.map_err(derr)
    }

    /// An expert's three matrices as they are into the places `to`, (address, bytes); `after`: once that has happened.
    fn send_raw(&mut self, held: &ExpertBytes<'_>, ids: Ids, to: [(u64, usize); 3], after: cs::CUevent, here: cs::CUevent) -> Res<()> {
        // SAFETY: the bus's own stream; an event nobody has recorded yet is no wait. The bytes stay as they are until they are read:
        // the store's and the file's as long as the model, those of the shelf as long as the loan below.
        unsafe { cs::cuStreamWaitEvent(self.copy, after, 0) }.result().map_err(derr)?;
        for (idx, (dst, n)) in ids.into_iter().zip(to) {
            let b = held.get(idx).get(..n).ok_or("an expert's matrix is short")?;
            unsafe { put_async(dst, b, self.copy)? };
        }
        self.keep(held, ids[0])?;
        unsafe { cu::event::record(here, self.copy) }.map_err(derr)
    }

    /// The expert of tensor `idx`, if it is on the host's shelf, stays there until what is queued has read it.
    fn keep(&mut self, held: &ExpertBytes<'_>, idx: usize) -> Res<()> {
        // SAFETY: the bus's own events.
        while self.lent.front().is_some_and(|l| unsafe { cs::cuEventQuery(l.1) } != cs::cudaError_enum::CUDA_ERROR_NOT_READY) {
            self.idle.extend(self.lent.pop_front().map(|l| l.1));
        }
        let Some(loan) = held.lend(idx) else { return Ok(()) };
        let e = match self.idle.pop() {
            Some(e) => e,
            None => cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?,
        };
        self.lent.push_back((loan, e));
        unsafe { cu::event::record(e, self.copy) }.map_err(derr)
    }

    pub(super) fn sync(&mut self) -> Res<()> {
        for s in [self.copy, self.pack] {
            unsafe { cu::stream::synchronize(s) }.map_err(derr)?;
        }
        self.idle.extend(self.lent.drain(..).map(|l| l.1));
        Ok(())
    }
}

impl Drop for Bus {
    fn drop(&mut self) {
        let _ = self.sync();
        // SAFETY: the bus's own streams and events; nothing runs on them afterwards.
        unsafe {
            for s in [self.copy, self.pack] {
                let _ = cu::stream::destroy(s);
            }
            for e in self.landed.drain(..).chain(self.packed.drain(..)).chain(self.idle.drain(..)).chain(self.lent.drain(..).map(|l| l.1)) {
                let _ = cu::event::destroy(e);
            }
        }
    }
}

/// Experts on their way over the bus at once.
pub(super) const STAGES: usize = 6;

/// Places for experts that only pass through: brought for the layer that asks for them now or next, there until the place
/// is the one longest out of use. Everything is queued: a copy waits for the last launch that read what was there, a launch
/// for the copy.
pub(super) struct Ring {
    pub(super) bus: Bus,
    mem: Buf,
    slot: usize,
    /// By place: the expert is there; whoever computed with it is through.
    here: Vec<cs::CUevent>,
    through: Vec<cs::CUevent>,
    /// By place: who is in it, whether a launch with it is still to be queued, when it was last of use.
    who: Vec<usize>,
    busy: Vec<bool>,
    used: Vec<u64>,
    clock: u64,
    /// Experts asked for, and those of them that were here already.
    pub(super) asked: (u64, u64),
    pub(super) pace: Pace,
    /// How many times the bus has been timed.
    pub(super) tried: usize,
    /// When the bus will be through with what is queued, by its pace.
    clear: std::time::Instant,
    /// The place of the last one queued, while nobody has seen it land.
    last: Option<usize>,
}

// SAFETY: plain driver handles, used by the thread that holds the device's lock.
unsafe impl Send for Ring {}

impl Ring {
    pub(super) fn new(shape: &Shape, slot: usize, count: usize) -> Res<Self> {
        let events = || (0..count).map(|_| cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)).collect::<Res<Vec<_>>>();
        Ok(Self {
            bus: Bus::new(shape, STAGES)?,
            mem: Buf::direct(count * slot)?,
            slot,
            here: events()?,
            through: events()?,
            who: vec![usize::MAX; count],
            busy: vec![false; count],
            used: vec![0; count],
            clock: 0,
            asked: (0, 0),
            pace: Pace::of(shape.bytes()),
            tried: 0,
            clear: std::time::Instant::now(),
            last: None,
        })
    }

    pub(super) fn count(&self) -> usize {
        self.busy.len()
    }

    /// Places nobody waits for.
    pub(super) fn room(&self) -> usize {
        self.busy.iter().filter(|b| !**b).count()
    }

    pub(super) fn base(&self, at: usize) -> u64 {
        self.mem.ptr + (at * self.slot) as u64
    }

    fn touch(&mut self, at: usize) {
        self.clock += 1;
        self.used[at] = self.clock;
    }

    /// Where expert `key` is, if it is still here (or on its way); the place is kept until [`Self::leave`].
    pub(super) fn find(&mut self, key: usize) -> Option<usize> {
        self.asked.0 += 1;
        if self.asked.0 % 50_000 == 0 {
            tracing::debug!("glm_loop on CUDA: of 50000 experts without a place {} were here in passing; {:?}", self.asked.1, self.pace);
            self.asked = (0, 0);
        }
        let at = self.who.iter().position(|&w| w == key)?;
        self.asked.1 += 1;
        self.busy[at] = true;
        self.touch(at);
        Some(at)
    }

    /// Expert `key` on its way to a place nobody waits for; none: there is no such place. The place is kept as in [`Self::find`].
    pub(super) fn bring(&mut self, c: &Ctx, fx: &Packers, held: &ExpertBytes<'_>, key: usize, ids: Ids, s: &Shape) -> Res<Option<usize>> {
        let Some(at) = (0..self.count()).filter(|&i| !self.busy[i]).min_by_key(|&i| self.used[i]) else { return Ok(None) };
        self.who[at] = usize::MAX;
        // SAFETY: the ring's own events and stream; an event nobody has recorded yet is no wait.
        unsafe { cs::cuStreamWaitEvent(self.bus.pack, self.through[at], 0) }.result().map_err(derr)?;
        self.bus.send(c, fx, held, ids, s, self.base(at))?;
        unsafe { cu::event::record(self.here[at], self.bus.pack) }.map_err(derr)?;
        self.sent(at, key);
        Ok(Some(at))
    }

    /// [`Self::bring`] of the bytes as they are, for [`Shape::raw_jobs`]; the expert is `key + RAW` here.
    pub(super) fn bring_raw(&mut self, held: &ExpertBytes<'_>, key: usize, ids: Ids, s: &Shape) -> Res<Option<usize>> {
        let parts = s.raw().ok_or("an expert the raw kernels do not read")?;
        let Some(at) = (0..self.count()).filter(|&i| !self.busy[i]).min_by_key(|&i| self.used[i]) else { return Ok(None) };
        self.who[at] = usize::MAX;
        let base = self.base(at);
        self.bus.send_raw(held, ids, parts.map(|(o, n)| (base + o as u64, n)), self.through[at], self.here[at])?;
        self.sent(at, key + RAW);
        Ok(Some(at))
    }

    fn sent(&mut self, at: usize, key: usize) {
        (self.who[at], self.busy[at]) = (key, true);
        self.touch(at);
        let now = std::time::Instant::now();
        self.clear = self.clear.max(now) + std::time::Duration::from_secs_f32(self.pace.bus * 1e-3);
        self.last = Some(at);
    }

    /// Looks whether the last one queued has landed, and sets the bus's pace by it: the host's own experts and its share one
    /// memory, so that it is slower than when it was timed alone.
    pub(super) fn look(&mut self) {
        let Some(at) = self.last else { return };
        // SAFETY: the ring's own event, recorded when the expert was queued.
        let landed = unsafe { cs::cuEventQuery(self.here[at]) } == cs::cudaError_enum::CUDA_SUCCESS;
        let now = std::time::Instant::now();
        match (landed, now >= self.clear) {
            (true, false) => self.pace.bus *= 0.99,
            (false, true) => {
                self.pace.bus *= 1.01;
                self.clear = now + std::time::Duration::from_secs_f32(self.pace.bus * 0.5e-3);
            }
            _ => {}
        }
        if landed {
            (self.last, self.clear) = (None, now);
        }
    }

    /// For how many ms the bus is still busy with what is queued.
    pub(super) fn behind(&self) -> f32 {
        self.clear.saturating_duration_since(std::time::Instant::now()).as_secs_f32() * 1e3
    }

    /// What is queued on the card's own stream from now on finds the expert at `at`.
    pub(super) fn meet(&self, c: &Ctx, at: usize) -> Res<()> {
        c.wait_event(self.here[at])
    }

    /// Everything that computes with the expert at `at` is queued.
    pub(super) fn leave(&mut self, c: &Ctx, at: usize) -> Res<()> {
        self.busy[at] = false;
        c.record_event(self.through[at])
    }

    /// An expert took `ms` over an otherwise idle bus; the best of the trials counts.
    pub(super) fn tried_in(&mut self, ms: f32) {
        self.pace.bus = if self.tried == 0 { ms } else { self.pace.bus.min(ms) };
        self.tried += 1;
        tracing::debug!("glm_loop on CUDA: an expert came over the bus in {ms:.3} ms");
    }

    /// Nobody waits for the expert at `at` yet: it was brought ahead.
    pub(super) fn free(&mut self, at: usize) {
        self.busy[at] = false;
    }

    /// Forgets the key held in place `at` (for a helper card borrowing its ring for another card's layer).
    pub(super) fn forget(&mut self, at: usize) {
        self.who[at] = usize::MAX;
    }

    pub(super) fn holds(&self, key: usize) -> bool {
        self.who.contains(&key)
    }

    /// After a failure: nothing in the ring counts any more.
    pub(super) fn reset(&mut self) {
        let _ = self.bus.sync();
        self.busy.fill(false);
        self.who.fill(usize::MAX);
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        let _ = self.bus.sync();
        for e in self.here.drain(..).chain(self.through.drain(..)) {
            // SAFETY: the ring's own; nothing waits for them any more.
            let _ = unsafe { cu::event::destroy(e) };
        }
    }
}

/// What an expert without a place costs, in ms: a first launch behind the bus, bringing one; a row of one on the host, a
/// further row of the same one there.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu_cuda) struct Pace {
    pub(super) start: f32,
    pub(super) bus: f32,
    pub(super) host: f32,
    pub(super) row: f32,
    /// The host's times are given, not measured.
    given: bool,
    /// Whether multi-row experts have been timed yet (so `row` is learned independently of `host`).
    row_seen: bool,
}

impl Pace {
    /// First guesses for an expert of so many bytes: a bus of 50 GB/s, a memory of 110. `CMF_GLM_HOST_US`: what the host takes
    /// for a row, for tests of one way or the other.
    fn of(bytes: usize) -> Self {
        let ms = |gbs: f32| bytes as f32 / gbs / 1e6;
        let given = std::env::var("CMF_GLM_HOST_US").ok().and_then(|v| v.trim().parse::<f32>().ok()).map(|us| us * 1e-3);
        let host = given.unwrap_or(ms(110.0));
        Self { start: 0.05, bus: ms(50.0), host, row: host * 0.25, given: given.is_some(), row_seen: false }
    }

    /// First guesses in ms, before either way has been timed.
    pub(in crate::gpu_cuda) fn guess(bus: f32, host: f32) -> Self {
        Self { start: 0.02, bus, host, row: host * 0.25, given: false, row_seen: false }
    }

    /// The bus took `ms` for `n` experts.
    pub(in crate::gpu_cuda) fn bus_took(&mut self, n: usize, ms: f32) {
        if n > 0 && ms > 0.0 {
            self.bus *= (ms / (self.start + self.bus * n as f32)).clamp(0.5, 2.0).powf(0.1);
        }
    }

    /// A way that got nothing of a layer looks a little better by the next, until it is timed again.
    pub(in crate::gpu_cuda) fn idle(&mut self, host: bool, bus: bool) {
        if host && !self.given {
            self.host *= 0.9998;
            self.row *= 0.9998;
        }
        if bus {
            self.bus *= 0.9998;
        }
    }

    pub(super) fn on_host(&self, rows: usize) -> f32 {
        self.host + self.row * (rows - 1) as f32
    }

    /// Of experts with `rows` rows each, the fewest first, how many the host takes, so that it and the bus end early; the
    /// bus takes `most` at most, and only after the `behind` ms it is busy already.
    pub(in crate::gpu_cuda) fn share(&self, rows: &[usize], most: usize, behind: f32) -> usize {
        let (mut best, mut host) = ((f32::INFINITY, rows.len()), 0.0f32);
        for n in 0..=rows.len() {
            let over = rows.len() - n;
            let bus = if over == 0 { 0.0 } else { behind + self.start + self.bus * over as f32 };
            let ends = host.max(bus);
            if over <= most && ends < best.0 {
                best = (ends, n);
            }
            if n < rows.len() {
                host += self.on_host(rows[n]);
            }
        }
        best.1
    }

    /// The host took `ms` for experts with `rows` rows each.
    pub(in crate::gpu_cuda) fn took(&mut self, rows: impl Iterator<Item = usize>, ms: f32) {
        if self.given || ms <= 0.0 {
            return;
        }
        let (mut count, mut extra) = (0usize, 0usize);
        for r in rows {
            count += 1;
            extra += r.saturating_sub(1);
        }
        if count == 0 {
            return;
        }
        if extra == 0 {
            let want = count as f32 * self.host;
            let by = (ms / want).clamp(0.5, 2.0).powf(0.05);
            self.host *= by;
            if !self.row_seen {
                self.row = self.host * 0.25;
            }
        } else {
            self.row_seen = true;
            let want = count as f32 * self.host + extra as f32 * self.row;
            let by_h = (ms / want).clamp(0.5, 2.0).powf(0.03);
            self.host *= by_h;
            let per_extra = ((ms - count as f32 * self.host).max(0.1 * ms)) / extra as f32;
            let by_r = (per_extra / self.row.max(1e-6)).clamp(0.5, 2.0).powf(0.15);
            self.row = (self.row * by_r).clamp(0.15 * self.host, 4.0 * self.host);
        }
    }
}

struct Task {
    key: u32,
    slot: u32,
    base: u64,
    ids: Ids,
    shape: Shape,
    /// The last launch that may read what is there now.
    after: cs::CUevent,
    /// Its place on the host's shelf until it has come.
    _loan: Option<Loan>,
    /// The expert whose place it takes goes there first, when the host does not have it.
    back: Option<(Room, Ids, Shape)>,
}

// SAFETY: the event is a driver handle any thread may use; it goes over with the task.
unsafe impl Send for Task {}

struct Done {
    key: u32,
    slot: u32,
    ok: bool,
}

/// `CMF_GLM_PROVE=1`: what a card gives back is compared with the file.
fn prove() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env("CMF_GLM_PROVE", 0) == 1)
}

/// How long a piece may hold the bus: what a launch behind it waits.
const PIECE_US: f64 = 40.0;
const PIECE: usize = 32 << 10;
const ROOM: usize = 512 << 10;

/// The thread that brings experts beside the steps, a small piece at a time: what the card is told to do comes over the
/// same bus, behind the copy on its way.
struct Mover {
    c: &'static Ctx,
    fx: Packers,
    stream: cs::CUstream,
    ev: cs::CUevent,
    stage: Buf,
    host: HostArena,
    piece: usize,
}

// SAFETY: plain driver handles of a context that outlives it, used by its thread alone.
unsafe impl Send for Mover {}

impl Mover {
    fn new(c: &'static Ctx, fx: Packers, shape: &Shape) -> Res<Self> {
        let (stage, host) = (Buf::direct(shape.stage())?, HostArena::new(ROOM)?);
        let ev = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
        let stream = cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?;
        let mut m = Self { c, fx, stream, ev, stage, host, piece: PIECE };
        // as much as the bus takes in `PIECE_US`
        let n = ROOM.min(m.stage.bytes);
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            for _ in 0..4 {
                // SAFETY: both ends are the mover's own and hold nothing yet.
                unsafe { put_async(m.stage.ptr, m.host.host_read(0, n).ok_or("no room for a trial")?, m.stream)? };
            }
            unsafe { cu::stream::synchronize(m.stream) }.map_err(derr)?;
            best = best.min(t.elapsed().as_secs_f64() * 1e6);
        }
        m.piece = ((PIECE_US * (4 * n) as f64 / best.max(1.0)) as usize / PIECE * PIECE).clamp(PIECE, ROOM);
        Ok(m)
    }

    fn arrived(&self) -> bool {
        // SAFETY: the mover's own event.
        unsafe { cs::cuEventQuery(self.ev) != cs::cudaError_enum::CUDA_ERROR_NOT_READY }
    }

    fn wait(&self, stop: &std::sync::atomic::AtomicBool) -> Res<()> {
        let mut spins = 0u32;
        while !self.arrived() {
            if stop.load(Ordering::Relaxed) {
                return Err("the model is gone".into());
            }
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        }
        Ok(())
    }

    /// The expert at `base` as the file has it into its room in the host's memory.
    fn give_back(&mut self, room: &Room, s: &Shape, base: u64, stop: &std::sync::atomic::AtomicBool) -> Res<()> {
        let mut out: Vec<(u64, *mut u8, usize)> = Vec::new();
        let (mut at, mut j) = (self.stage.ptr, 0);
        for (p, n) in [(&s.pair, 2usize), (&s.down, 1)] {
            let rows = p.rows / n;
            let (params, codes, stride) = if p.two_bits { q2tp_sections(rows, p.cols) } else { q4tp_sections(rows, p.cols) };
            let unpack = if p.two_bits { self.fx.unpack2 } else { self.fx.unpack };
            let mut raw = [(0u64, 0u64); 2];
            for r in &mut raw[..n] {
                let (to, len) = room.matrix(j);
                j += 1;
                let end = codes + rows * stride;
                if len < end || at + (end as u64).next_multiple_of(256) > self.stage.ptr + self.stage.bytes as u64 {
                    return Err("an expert's matrix does not fit".into());
                }
                *r = (at, at + codes as u64);
                out.push((at, to, end));
                at += (end as u64).next_multiple_of(256);
            }
            if n == 1 {
                raw[1] = raw[0];
            }
            let ([a, b], pair, job) = (raw, i32::from(n == 2), p.job(base, 0));
            let (la, lb) = (a.0 + params as u64, b.0 + params as u64);
            let (rows_i, cols_i, stride_i, ccb) = (p.rows as i32, p.cols as i32, stride as i32, cc_bytes() as i32);
            let lanes = (p.rows as u64).div_ceil(16) * p.cols as u64;
            unsafe {
                self.c.launch_on(self.stream, unpack, (lanes.div_ceil(256) as u32, 1), 256, 0, kargs!(job.w, a.0, b.0, pair, rows_i, cols_i))?;
                self.c.launch_on(self.stream, self.fx.unrung, (p.rows as u32, 1), 256, 0, kargs!(job.aux0, job.aux1, la, lb, a.1, b.1, stride_i, pair, rows_i, cols_i, ccb))?;
            }
        }
        let pinned = room.pinned();
        let step = if pinned { self.piece.max(1 << 20) } else { self.piece };
        for (from, to, len) in out {
            for i in (0..len).step_by(step) {
                let n = step.min(len - i);
                // SAFETY: within the matrix, which is this room's alone until it has landed; the bytes that go through the mover's
                // own piece of memory are there after the event.
                unsafe {
                    let to = std::slice::from_raw_parts_mut(to.add(i), n);
                    if pinned {
                        get_async(to, from + i as u64, self.stream)?;
                    } else {
                        get_async(self.host.host_mut(0, n).ok_or("a piece without room")?, from + i as u64, self.stream)?;
                    }
                    cu::event::record(self.ev, self.stream).map_err(derr)?;
                    self.wait(stop)?;
                    if !pinned {
                        to.copy_from_slice(self.host.host_read(0, n).ok_or("a piece without room")?);
                    }
                }
            }
        }
        Ok(())
    }

    fn bring(&mut self, model: &CmfModel, t: &mut Task, stop: &std::sync::atomic::AtomicBool) -> Res<()> {
        let _on = CardGuard::enter(self.c);
        // SAFETY: the task's event, used up here.
        let after = unsafe { cs::cuStreamWaitEvent(self.stream, t.after, 0) }.result().map_err(derr);
        unsafe {
            let _ = cu::event::destroy(t.after);
        }
        after?;
        let held = ExpertBytes::of(model);
        if let Some((room, ids, shape)) = t.back.take() {
            self.give_back(&room, &shape, t.base, stop)?;
            if prove() {
                for (j, &idx) in ids.iter().enumerate() {
                    let (at, n) = room.matrix(j);
                    // SAFETY: this room's alone until it has landed; until then `held` has the file's own bytes.
                    let same = unsafe { std::slice::from_raw_parts(at, n) } == held.get(idx);
                    assert!(same, "matrix {j} of an expert came back from the card changed");
                }
            }
            room.landed();
        }
        for mut op in plan(&held, t.ids, &t.shape, t.base, self.stage.ptr)? {
            if let Op::Put { dst, idx, from, to, seen, at } = &mut op {
                loop {
                    let (left, seen) = (&held.get(*idx)[*from + *at..*to], *seen);
                    if left.is_empty() {
                        break;
                    }
                    let n = left.len().min(if seen { self.piece.max(1 << 20) } else { self.piece });
                    let src = if seen {
                        &left[..n]
                    } else {
                        self.host.host_mut(0, n).ok_or("a piece without room")?.copy_from_slice(&left[..n]);
                        self.host.host_read(0, n).ok_or("a piece without room")?
                    };
                    // SAFETY: `plan` made room at `dst`; the host's side stays until the event is through.
                    unsafe {
                        put_async(*dst + *at as u64, src, self.stream)?;
                        cu::event::record(self.ev, self.stream).map_err(derr)?;
                    }
                    *at += n;
                    self.wait(stop)?;
                }
            } else {
                unsafe {
                    tile(self.c, &self.fx, self.stream, &op)?;
                    cu::event::record(self.ev, self.stream).map_err(derr)?;
                }
                self.wait(stop)?;
            }
        }
        Ok(())
    }

    fn run(mut self, model: &CmfModel, rx: &Receiver<Task>, tx: &Sender<Done>, stop: &std::sync::atomic::AtomicBool) {
        while let Ok(mut t) = rx.recv() {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let ok = match self.bring(model, &mut t, stop) {
                Ok(()) => true,
                Err(e) => {
                    let _on = CardGuard::enter(self.c);
                    // SAFETY: nothing of the failed expert is on its way afterwards.
                    let _ = unsafe { cu::stream::synchronize(self.stream) };
                    tracing::warn!("glm_loop: an expert did not get to the card: {e}");
                    false
                }
            };
            if tx.send(Done { key: t.key, slot: t.slot, ok }).is_err() {
                break;
            }
        }
    }
}

impl Drop for Mover {
    fn drop(&mut self) {
        let _on = CardGuard::enter(self.c);
        // SAFETY: the mover's own; nothing runs on the stream afterwards.
        unsafe {
            let _ = cu::stream::synchronize(self.stream);
            let _ = cu::event::destroy(self.ev);
            let _ = cu::stream::destroy(self.stream);
        }
    }
}

struct Thread {
    to: Option<Sender<Task>>,
    from: Receiver<Done>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    on: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Thread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.to = None;
        if let Some(t) = self.on.take() {
            let _ = t.join();
        }
    }
}

/// The experts of all the routed layers by number: layer (of those with experts) * `each` + expert.
pub(super) struct Places {
    // before the memory it writes to
    thread: Option<Thread>,
    mover: Option<Mover>,
    pub(super) each: usize,
    pub(super) ids: Vec<Ids>,
    pub(super) shapes: Vec<Shape>,
    pub(super) slot_of: Vec<u32>,
    heat: Vec<f32>,
    step: f32,
    base: Vec<u64>,
    owner: Vec<u32>,
    used: Vec<u32>,
    tick: u32,
    coming: usize,
    line: usize,
    /// By expert, whether it may give its place up; empty until the first one is to.
    goes: Vec<bool>,
    /// Experts that are not in the file (a cut one's layers may differ in number).
    none: usize,
    gu_t: u64,
    dn_t: u64,
    /// The host's shelf, and the number of this card's first expert there.
    shelf: Option<(Arc<Shelf>, usize)>,
    /// Uses, uses in vain, experts brought.
    pub(super) seen: [u64; 3],
    /// Permanent slots (backed by `Buf::direct`), currently mapped slots (`perm..=base.len()`), bytes per slot, and optional elastic tail.
    perm: usize,
    active: usize,
    slot_bytes: usize,
    tail_vm: Option<VmMem>,
    _mem: Vec<Buf>,
}

impl Places {
    /// `perm_mem` + optional `tail_vm` of `slot` bytes each; nobody is there yet. The jobs of expert `key` are at
    /// `gu_t`, `dn_t` + (key + layer) jobs: a layer's table ends with its shared expert.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(each: usize, ids: Vec<Ids>, shapes: Vec<Shape>, heat: Vec<f32>, perm_mem: Vec<Buf>, tail_vm: Option<VmMem>, slot: usize, tables: (u64, u64)) -> Self {
        let mut base: Vec<u64> = perm_mem.iter().flat_map(|b| (0..b.bytes / slot).map(move |i| b.ptr + (i * slot) as u64)).collect();
        let perm = base.len();
        if let Some(vm) = &tail_vm {
            let tail_slots = vm.mapped() / slot;
            base.extend((0..tail_slots).map(|i| vm.ptr() + (i * slot) as u64));
        }
        let active = base.len();
        let none = ids.iter().filter(|i| i[0] == usize::MAX).count();
        Self {
            thread: None,
            mover: None,
            each,
            slot_of: vec![NONE; ids.len()],
            ids,
            shapes,
            heat,
            step: 1.0,
            owner: vec![NONE; base.len()],
            used: vec![0; base.len()],
            base,
            tick: 1,
            coming: 0,
            line: env("CMF_GLM_MOVES", 12),
            goes: Vec::new(),
            none,
            gu_t: tables.0,
            dn_t: tables.1,
            shelf: None,
            seen: [0; 3],
            perm,
            active,
            slot_bytes: slot,
            tail_vm,
            _mem: perm_mem,
        }
    }

    pub(super) fn slots(&self) -> usize {
        self.base.len()
    }

    /// Experts there are.
    pub(super) fn count(&self) -> usize {
        self.ids.len() - self.none
    }

    pub(super) fn heat_of(&self, key: usize) -> f32 {
        self.heat[key]
    }

    /// Whether every expert has a place, for good.
    pub(super) fn all(&self) -> bool {
        self.base.len() >= self.count()
    }

    fn entry(&self, key: usize) -> u64 {
        ((key + key / self.each) * std::mem::size_of::<HyJob>()) as u64
    }

    /// The jobs of expert `key`, or empty ones, into the tables, behind what is queued.
    fn tell(&self, c: &Ctx, key: usize, jobs: [HyJob; 2]) -> Res<()> {
        for (t, j) in [self.gu_t, self.dn_t].into_iter().zip(&jobs) {
            // SAFETY: plain numbers, copied by the driver before the call returns.
            unsafe { put_async(t + self.entry(key), std::slice::from_raw_parts(std::ptr::from_ref(j).cast::<u8>(), std::mem::size_of::<HyJob>()), c.stream)? };
        }
        Ok(())
    }

    /// Expert numbers from the warmest on.
    pub(super) fn ranked(&self) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.ids.len()).filter(|&k| self.ids[k][0] != usize::MAX).collect();
        // of equals the first of every layer before the second
        v.sort_by(|&a, &b| self.heat[b].total_cmp(&self.heat[a]).then((a % self.each).cmp(&(b % self.each))).then(a.cmp(&b)));
        v
    }

    /// The first fill: hottest experts in permanent slots `0..perm`, next hottest in elastic tail `perm..total`.
    pub(super) fn fill(&mut self, c: &Ctx, fx: &Packers, model: &Arc<CmfModel>) -> Res<()> {
        let mut first = self.ranked();
        first.truncate(self.base.len());
        let off = |k: &usize| model.tensors.get(self.ids[*k][0]).map_or((usize::MAX, u64::MAX), |t| (t.shard, t.off));
        let split = self.perm.min(first.len());
        first[..split].sort_by_key(off);
        if split < first.len() {
            first[split..].sort_by_key(off);
        }
        let Some(&one) = first.first() else { return Ok(()) };
        let mut bus = Bus::new(&self.shapes[one], 8)?;
        let batches: Vec<&[usize]> = first.chunks(128).collect();
        let reads: Vec<Vec<usize>> = batches.iter().map(|b| b.iter().flat_map(|&k| self.ids[k]).collect()).collect();
        let file = std::fs::File::open(&model.path).ok();
        let (mut slot, mut went) = (0usize, Ok(()));
        crate::nemochonk_host::stage_in_turn(model, file.as_ref(), &reads, |i| {
            if went.is_ok() {
                went = self.fill_some(c, fx, model, batches[i], &mut slot, &mut bus);
            }
        });
        crate::nemochonk_host::release_experts(model.uid());
        went
    }

    fn fill_some(&mut self, c: &Ctx, fx: &Packers, model: &CmfModel, keys: &[usize], slot: &mut usize, bus: &mut Bus) -> Res<()> {
        let held = ExpertBytes::of(model);
        for &k in keys {
            bus.send(c, fx, &held, self.ids[k], &self.shapes[k], self.base[*slot])?;
            (self.slot_of[k], self.owner[*slot]) = (*slot as u32, k as u32);
            *slot += 1;
        }
        bus.sync()?;
        for &k in keys {
            self.tell(c, k, self.shapes[k].jobs(self.base[self.slot_of[k] as usize]))?;
        }
        Ok(())
    }

    /// The experts without a place are on `shelf` or come over it, this card's from number `first` on.
    pub(super) fn beside(&mut self, shelf: Arc<Shelf>, first: usize) {
        self.shelf = Some((shelf, first));
    }

    pub(super) fn shelved(&self) -> bool {
        self.shelf.is_some()
    }

    /// All heats times `by`: the first ones weigh less against what is asked for from now on.
    pub(super) fn cool(&mut self, by: f32) {
        self.heat.iter_mut().for_each(|h| *h *= by);
    }

    /// A prompt will still come by the experts of the layer whose numbers begin at `from`, or not any more; None: by all of them.
    pub(super) fn due(&self, from: Option<usize>, on: bool) {
        if let Some((shelf, first)) = &self.shelf {
            let all = from.map_or(0..self.ids.len(), |f| f..f + self.each);
            shelf.due(first + all.start..first + all.end, on);
        }
    }

    /// Whether each expert has a permanent (non-elastic) place on the card (so the RAM shelf keeps a backup copy of elastic-tail experts).
    pub(super) fn permanent_placed(&self) -> impl Iterator<Item = bool> {
        let perm = self.perm as u32;
        self.slot_of.iter().map(move |&s| s != NONE && s < perm)
    }

    /// Waits for all in-flight expert moves to finish and updates tables/shelf.
    pub(super) fn drain(&mut self, c: &Ctx) -> Res<()> {
        let tell_shelf = |shelf: &Option<(Arc<Shelf>, usize)>, key: usize, on: bool| {
            if let Some((shelf, first)) = shelf {
                shelf.on_card(first + key, on);
            }
        };
        if let Some(thread) = &self.thread {
            while self.coming > 0 {
                match thread.from.recv() {
                    Ok(d) => {
                        self.coming -= 1;
                        let (key, slot) = (d.key as usize, d.slot as usize);
                        if d.ok {
                            (self.owner[slot], self.slot_of[key]) = (d.key, d.slot);
                            self.used[slot] = self.tick;
                            self.seen[2] += 1;
                            self.tell(c, key, self.shapes[key].jobs(self.base[slot]))?;
                            if slot < self.perm {
                                tell_shelf(&self.shelf, key, true);
                            }
                        } else {
                            (self.owner[slot], self.slot_of[key]) = (NONE, NONE);
                        }
                    }
                    Err(_) => return Err("the thread that brings experts is gone".into()),
                }
            }
        }
        c.sync()
    }

    /// Unmaps enough of the elastic tail to leave `need + reserve` bytes free on the card.
    pub(super) fn shrink(&mut self, c: &Ctx, need: usize, reserve: usize) -> Res<()> {
        if need == 0 || self.tail_vm.is_none() {
            return Ok(());
        }
        let short = (need + reserve).saturating_sub(super::super::super::card_free());
        if short == 0 {
            return Ok(());
        }
        self.drain(c)?;
        let cur_mapped = self.tail_vm.as_ref().unwrap().mapped();
        let new_mapped = cur_mapped.saturating_sub(short.next_multiple_of(32 << 20));
        let new_active = (self.perm + new_mapped / self.slot_bytes).min(self.base.len());
        if new_active >= self.active {
            return Ok(());
        }
        let tell_shelf = |shelf: &Option<(Arc<Shelf>, usize)>, key: usize, on: bool| {
            if let Some((shelf, first)) = shelf {
                shelf.on_card(first + key, on);
            }
        };
        for s in new_active..self.active {
            let e = self.owner[s];
            if e == NONE {
                continue;
            }
            let e = e as usize;
            let must_keep = self.shelf.as_ref().is_some_and(|(sh, f)| !sh.spares(f + e));
            if must_keep {
                let target = (0..new_active)
                    .filter(|&p| {
                        let o = self.owner[p];
                        o == NONE || self.shelf.as_ref().is_some_and(|(sh, f)| sh.spares(f + o as usize))
                    })
                    .min_by(|&a, &b| {
                        let score = |p: usize| {
                            let o = self.owner[p];
                            if o == NONE {
                                (0u8, 0.0f32)
                            } else {
                                (1u8, self.heat[o as usize])
                            }
                        };
                        let (sa, sb) = (score(a), score(b));
                        sa.0.cmp(&sb.0).then(sa.1.total_cmp(&sb.1))
                    });
                if let Some(p) = target {
                    let old = self.owner[p];
                    if old != NONE {
                        self.slot_of[old as usize] = NONE;
                        if p < self.perm {
                            tell_shelf(&self.shelf, old as usize, false);
                        }
                        self.tell(c, old as usize, [job_zero(), job_zero()])?;
                    }
                    unsafe { cu::memcpy_dtod_async(self.base[p], self.base[s], self.slot_bytes, c.stream).map_err(derr)? };
                    (self.owner[p], self.slot_of[e], self.used[p]) = (e as u32, p as u32, self.tick);
                    self.tell(c, e, self.shapes[e].jobs(self.base[p]))?;
                    if p < self.perm {
                        tell_shelf(&self.shelf, e, true);
                    }
                    self.owner[s] = NONE;
                    continue;
                }
            }
            self.slot_of[e] = NONE;
            if s < self.perm {
                tell_shelf(&self.shelf, e, false);
            }
            self.tell(c, e, [job_zero(), job_zero()])?;
            self.owner[s] = NONE;
        }
        c.sync()?;
        self.tail_vm.as_mut().unwrap().unmap_to(new_mapped);
        self.active = new_active;
        Ok(())
    }

    /// Maps free card memory (above `reserve`) back into the elastic tail for future expert promotions.
    pub(super) fn grow(&mut self, reserve: usize) {
        let Some(vm) = self.tail_vm.as_mut() else { return };
        let avail = super::super::super::card_free().saturating_sub(reserve) / (32 << 20) * (32 << 20);
        let target = (vm.mapped() + avail).min(vm.size());
        if target > vm.mapped() && vm.map_to(target).is_ok() {
            self.active = (self.perm + vm.mapped() / self.slot_bytes).min(self.base.len());
        }
    }

    /// What brings experts later; none when they all have a place. It tries the bus, so before anything else is on it.
    pub(super) fn try_bus(&mut self, c: &'static Ctx, fx: &Packers) -> Res<()> {
        if !self.all() && self.line > 0 && !self.base.is_empty() {
            let largest = self.shapes.iter().max_by_key(|s| s.stage()).ok_or("no experts")?;
            self.mover = Some(Mover::new(c, fx.clone(), largest)?);
        }
        Ok(())
    }

    /// The thread that brings experts from now on.
    pub(super) fn start(&mut self, model: &Arc<CmfModel>) -> Res<()> {
        let Some(mover) = self.mover.take() else { return Ok(()) };
        tracing::info!("glm_loop: experts go to the card in pieces of {} KB", mover.piece >> 10);
        let ((to, rx), (tx, from)) = (channel::<Task>(), channel::<Done>());
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (model, halt) = (model.clone(), stop.clone());
        let on = std::thread::Builder::new().name("glm-move".into()).spawn(move || mover.run(&model, &rx, &tx, &halt)).map_err(|e| e.to_string())?;
        self.thread = Some(Thread { to: Some(to), from, stop, on: Some(on) });
        Ok(())
    }

    /// The experts of the layer whose numbers begin at `from` that have no place, the warmest first, `most` at most.
    pub(super) fn absent(&self, from: usize, most: usize) -> Vec<usize> {
        let here = |k: usize| self.slot_of[k] != NONE && self.owner[self.slot_of[k] as usize] == k as u32;
        let mut v: Vec<usize> = (from..from + self.each).filter(|&k| self.ids[k][0] != usize::MAX && !here(k)).collect();
        v.sort_by(|&a, &b| self.heat[b].total_cmp(&self.heat[a]).then(a.cmp(&b)));
        v.truncate(most);
        v
    }

    /// Where expert `key` is, for a launch of now.
    pub(super) fn at(&mut self, key: usize) -> Option<[HyJob; 2]> {
        let s = self.slot_of[key];
        if s == NONE || self.owner[s as usize] != key as u32 {
            return None;
        }
        self.used[s as usize] = self.tick;
        Some(self.shapes[key].jobs(self.base[s as usize]))
    }

    /// `uses` of expert `key` in this step.
    pub(super) fn ask(&mut self, key: usize, uses: f32) {
        self.heat[key] += self.step * uses;
        if let Some((shelf, first)) = &self.shelf {
            shelf.ask(first + key, uses);
        }
        let s = self.slot_of[key];
        self.seen[0] += 1;
        if s == NONE {
            self.seen[1] += 1;
        } else {
            self.used[s as usize] = self.tick;
        }
    }

    /// After a step of `tokens` tokens: the experts that have come are told to the card; `missed` ones, the warmest first,
    /// start on their way to the places of colder ones.
    pub(super) fn turn(&mut self, c: &Ctx, model: &CmfModel, tokens: usize, missed: &mut Vec<usize>) -> Res<()> {
        self.tick += 1;
        self.step *= (0.5f32).powf(-(tokens as f32) / HALF_LIFE);
        if self.step > 1e20 {
            let down = 1.0 / self.step;
            self.heat.iter_mut().for_each(|h| *h *= down);
            self.step = 1.0;
        }
        let Some(thread) = &self.thread else { return Ok(()) };
        let tell_shelf = |key: usize, on: bool| {
            if let Some((shelf, first)) = &self.shelf {
                shelf.on_card(first + key, on);
            }
        };
        loop {
            match thread.from.try_recv() {
                Ok(d) => {
                    self.coming -= 1;
                    let (key, slot) = (d.key as usize, d.slot as usize);
                    if d.ok {
                        (self.owner[slot], self.slot_of[key]) = (d.key, d.slot);
                        self.used[slot] = self.tick;
                        self.seen[2] += 1;
                        self.tell(c, key, self.shapes[key].jobs(self.base[slot]))?;
                        if slot < self.perm {
                            tell_shelf(key, true);
                        }
                    } else {
                        (self.owner[slot], self.slot_of[key]) = (NONE, NONE);
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err("the thread that brings experts is gone".into()),
            }
        }
        if self.coming >= self.line || (missed.is_empty() && !(0..self.active).any(|s| self.owner[s] == NONE)) {
            return Ok(());
        }
        missed.sort_unstable_by(|&a, &b| self.heat[b].total_cmp(&self.heat[a]).then(a.cmp(&b)));
        missed.dedup();
        let held = ExpertBytes::of(model);
        // one that goes must be in the host's memory: it may be asked for again at once; the shelf changes and is asked below
        if self.goes.is_empty() && self.shelf.is_none() {
            self.goes = self.ids.iter().map(|ids| ids[0] != usize::MAX && ids.iter().all(|&i| held.spares(i))).collect();
        }
        // a place nobody owns is the coldest; COMING marks one on whose way somebody is
        let mut cold: Vec<(f32, usize)> = (0..self.active)
            .filter(|&s| self.owner[s] != COMING && self.used[s] + 8 <= self.tick && (self.owner[s] == NONE || self.shelf.is_some() || self.goes[self.owner[s] as usize]))
            .map(|s| (if self.owner[s] == NONE { -1.0 } else { self.heat[self.owner[s] as usize] }, s))
            .collect();
        if cold.len() > COLD {
            cold.select_nth_unstable_by(COLD, |a, b| a.0.total_cmp(&b.0));
            cold.truncate(COLD);
        }
        cold.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut places = cold.into_iter();
        for &key in missed.iter() {
            if self.coming >= self.line {
                break;
            }
            if self.slot_of[key] != NONE {
                continue;
            }
            // from the memory only: the disk has enough to do
            let loan = self.shelf.as_ref().map(|(s, first)| s.lend(first + key));
            if matches!(loan, Some(None)) {
                continue;
            }
            let mut found = None;
            for (cold, slot) in places.by_ref() {
                if self.heat[key] <= cold * margin() {
                    break;
                }
                let old = self.owner[slot];
                let Some((shelf, first)) = self.shelf.as_ref().filter(|(s, first)| old != NONE && !s.spares(first + old as usize)) else {
                    found = Some((slot, None));
                    break;
                };
                // it goes to the shelf, where the one that comes leaves its place to somebody
                let shape = self.shapes[old as usize];
                if let Some(room) = shelf.take_back(first + old as usize) {
                    found = Some((slot, Some((room, self.ids[old as usize], shape))));
                    break;
                }
            }
            let Some((slot, back)) = found else { break };
            let old = self.owner[slot];
            if old != NONE {
                self.slot_of[old as usize] = NONE;
                if slot < self.perm {
                    tell_shelf(old as usize, false);
                }
                self.tell(c, old as usize, [job_zero(), job_zero()])?;
            }
            let after = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
            c.record_event(after)?;
            (self.owner[slot], self.slot_of[key]) = (COMING, slot as u32);
            let task = Task { key: key as u32, slot: slot as u32, base: self.base[slot], ids: self.ids[key], shape: self.shapes[key], after, _loan: loan.flatten(), back };
            if thread.to.as_ref().is_none_or(|t| t.send(task).is_err()) {
                return Err("the thread that brings experts is gone".into());
            }
            self.coming += 1;
        }
        // refill empty slots (e.g. after elastic tail regrows post-prompt) from the RAM shelf without evictions or disk I/O
        if self.coming < self.line {
            let empty: Vec<usize> = (0..self.active).filter(|&s| self.owner[s] == NONE).take(self.line - self.coming).collect();
            if !empty.is_empty() {
                let mut cand: Vec<usize> = (0..self.ids.len()).filter(|&k| self.slot_of[k] == NONE && self.ids[k][0] != usize::MAX).collect();
                cand.sort_unstable_by(|&a, &b| self.heat[b].total_cmp(&self.heat[a]).then(a.cmp(&b)));
                let mut slots = empty.into_iter();
                for key in cand {
                    if self.coming >= self.line {
                        break;
                    }
                    let loan = self.shelf.as_ref().map(|(s, first)| s.lend(first + key));
                    if matches!(loan, Some(None)) {
                        continue;
                    }
                    let Some(slot) = slots.next() else { break };
                    let after = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
                    c.record_event(after)?;
                    (self.owner[slot], self.slot_of[key]) = (COMING, slot as u32);
                    let task = Task { key: key as u32, slot: slot as u32, base: self.base[slot], ids: self.ids[key], shape: self.shapes[key], after, _loan: loan.flatten(), back: None };
                    if thread.to.as_ref().is_none_or(|t| t.send(task).is_err()) {
                        return Err("the thread that brings experts is gone".into());
                    }
                    self.coming += 1;
                }
            }
        }
        Ok(())
    }
}

/// The owner of a place somebody is on the way to.
const COMING: u32 = u32::MAX - 1;

#[cfg(test)]
mod tests {
    use super::Pace;

    #[test]
    fn the_bus_and_the_host_end_together() {
        let p = Pace { start: 0.05, bus: 0.25, host: 0.12, row: 0.03, given: false, row_seen: false };
        // one is the host's, whose memory is faster than the bus
        assert_eq!(p.share(&[1], 8, 0.0), 1);
        assert_eq!(p.share(&[1, 1], 8, 0.0), 2);
        // of nine a third takes the bus
        assert_eq!(p.share(&[1; 9], 8, 0.0), 6);
        // the bus takes those with many rows
        let n = p.share(&[1, 1, 1, 60, 60], 8, 0.0);
        assert_eq!(n, 3);
        assert_eq!(p.share(&[1; 9], 1, 0.0), 8);
        assert_eq!(p.share(&[1; 9], 0, 0.0), 9);
        assert_eq!(p.share(&[], 8, 0.0), 0);
        // a busy bus takes fewer
        assert_eq!(p.share(&[1; 9], 8, 0.3), 7);
        assert_eq!(p.share(&[1; 9], 8, 2.0), 9);
    }

    #[test]
    fn the_hosts_pace_follows_what_it_takes() {
        let mut p = Pace { start: 0.05, bus: 0.25, host: 0.12, row: 0.03, given: false, row_seen: false };
        for _ in 0..400 {
            p.took([1usize, 1, 3].into_iter(), 2.0 * (3.0 * 0.12 + 2.0 * 0.03));
        }
        // one time says nothing of the split between the experts and their rows: the two together tell it
        assert!((3.0 * p.host + 2.0 * p.row - 0.84).abs() < 0.02 && p.host > 0.12 && p.row > 0.05 && p.row < 0.25, "{p:?}");
        // experts with a row each do
        for _ in 0..400 {
            p.took([1usize; 3].into_iter(), 3.0 * 0.24);
        }
        assert!((p.host - 0.24).abs() < 0.01, "{p:?}");
    }
}
