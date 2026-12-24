//! Which experts are on the card. A place belongs to no layer: after every step the experts it asked for in vain take the
//! places of the coldest ones of all the layers, brought by a thread of their own while the next steps run. An expert is as
//! warm as it was often asked for, a use of long ago counting less.

use super::super::super::{CardGuard, Ctx};
use super::super::*;
use crate::nemochonk_host::ExpertBytes;
use cortiq_core::quant::{f16_to_f32, q2tp_sections, q4tp_sections};
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

pub(super) const NONE: u32 = u32::MAX;
/// Tokens after which a use counts half.
const HALF_LIFE: f32 = 200.0;
/// How much warmer the expert that comes must be than the one that goes.
const MARGIN: f32 = 1.25;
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
}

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
        Ok(Self { pair, down: Plane::new(d, dim, inter, pair.end) })
    }

    pub(super) fn bytes(&self) -> usize {
        self.down.end
    }

    /// Bytes of the file's planes on the card while they become tiles.
    fn stage(&self) -> usize {
        let one = |two: bool, rows: usize, cols: usize| {
            let (params, _, stride) = if two { q2tp_sections(rows, cols) } else { q4tp_sections(rows, cols) };
            (params + 64).next_multiple_of(256) + (rows * stride + 64).next_multiple_of(256)
        };
        (2 * one(self.pair.two_bits, self.pair.rows / 2, self.pair.cols)).max(one(self.down.two_bits, self.down.rows, self.down.cols))
    }

    /// The expert's jobs from its place at `base`.
    pub(super) fn jobs(&self, base: u64) -> [HyJob; 2] {
        [self.pair.job(base, 0x100), self.down.job(base, 0)]
    }

    /// The `KDS` index of the two launches.
    pub(super) fn kds(&self) -> [Option<usize>; 2] {
        [self.pair, self.down].map(|p| kd_of(if p.two_bits { 1 } else { 6 }))
    }
}

enum Part {
    /// Bytes `from..to` of a tensor; `seen`: the card reads them where the host keeps them.
    Tensor { idx: usize, from: usize, to: usize, seen: bool },
    Own(Vec<u8>),
}

enum Op {
    Put { dst: u64, part: Part, at: usize },
    /// The staged planes of a matrix, or of a gate/up pair, into tiles.
    Tile { two_bits: bool, a: (u64, u64), b: (u64, u64), stride: i32, tiles: u64, rungs: u64, rows: i32, cols: i32 },
}

/// What brings an expert from the host to `base` through the staging memory at `stage`.
fn plan(held: &ExpertBytes<'_>, ids: Ids, s: &Shape, base: u64, stage: u64) -> Res<VecDeque<Op>> {
    let mut ops = VecDeque::new();
    for (p, idxs) in [(&s.pair, &ids[..2]), (&s.down, &ids[2..])] {
        let rows = p.rows / idxs.len();
        let (params, codes, stride) = if p.two_bits { q2tp_sections(rows, p.cols) } else { q4tp_sections(rows, p.cols) };
        let end = codes + rows * stride;
        let mut at = stage;
        let mut raw = [(0u64, 0u64); 2];
        let mut ladders = vec![0f32; p.rows * 2];
        for (i, &idx) in idxs.iter().enumerate() {
            let b = held.get(idx);
            let b = b.get(params..end).ok_or("an expert's matrix is short")?;
            for (r, v) in b[..rows * 4].chunks_exact(4).enumerate() {
                // of a pair, a tile has eight rows of the gate, then the same eight of up
                let to = if idxs.len() == 2 { (r >> 3) * 16 + i * 8 + (r & 7) } else { r };
                ladders[to * 2] = f16_to_f32(u16::from_le_bytes([v[0], v[1]]));
                ladders[to * 2 + 1] = f16_to_f32(u16::from_le_bytes([v[2], v[3]]));
            }
            let seen = held.pinned(idx).is_some();
            let nib = at;
            let code = nib + (params + 64).next_multiple_of(256) as u64;
            at = code + (rows * stride + 64).next_multiple_of(256) as u64;
            raw[i] = (nib, code);
            ops.push_back(Op::Put { dst: nib, part: Part::Tensor { idx, from: 0, to: params, seen }, at: 0 });
            ops.push_back(Op::Put { dst: code, part: Part::Tensor { idx, from: codes, to: end, seen }, at: 0 });
        }
        if idxs.len() == 1 {
            raw[1] = raw[0];
        }
        let ladders = ladders.iter().flat_map(|v| v.to_le_bytes()).collect();
        ops.push_back(Op::Put { dst: base + p.ladder as u64, part: Part::Own(ladders), at: 0 });
        ops.push_back(Op::Tile {
            two_bits: p.two_bits,
            a: raw[0],
            b: raw[1],
            stride: stride as i32,
            tiles: base + p.tiles as u64,
            rungs: base + p.rungs as u64,
            rows: p.rows as i32,
            cols: p.cols as i32,
        });
    }
    Ok(ops)
}

unsafe fn tile(c: &Ctx, fx: &HFuncs, stream: cs::CUstream, op: &Op) -> Res<()> {
    let Op::Tile { two_bits, a, b, stride, tiles, rungs, rows, cols } = op else { return Ok(()) };
    let f = if *two_bits { fx.repack2 } else { fx.repack };
    let lanes = (*rows as u64).div_ceil(16) * *cols as u64;
    let pair = i32::from(a != b);
    unsafe { c.launch_on(stream, f, (lanes.div_ceil(256) as u32, 1), 256, 0, kargs!(a.0, a.1, b.0, b.1, *stride, pair, *tiles, *rungs, *rows, *cols)) }
}

/// Whole experts on their way at once, for the first fill and for a prompt's guests: what one call of [`Bus::send`] queues
/// is there after the event or the wait that follows it on `stream`.
pub(super) struct Bus {
    pub(super) stream: cs::CUstream,
    stage: Buf,
    room: usize,
    turn: usize,
    many: usize,
}

// SAFETY: a plain driver handle, used by the thread that holds the device's lock.
unsafe impl Send for Bus {}

impl Bus {
    pub(super) fn new(shape: &Shape, many: usize) -> Res<Self> {
        let room = shape.stage();
        let stage = Buf::direct(room * many)?;
        let stream = cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?;
        Ok(Self { stream, stage, room, turn: 0, many })
    }

    pub(super) fn send(&mut self, c: &Ctx, fx: &HFuncs, held: &ExpertBytes<'_>, ids: Ids, s: &Shape, base: u64) -> Res<()> {
        if s.stage() > self.room {
            return Err("an expert larger than the others".into());
        }
        let stage = self.stage.ptr + (self.turn * self.room) as u64;
        self.turn = (self.turn + 1) % self.many;
        for op in plan(held, ids, s, base, stage)? {
            match &op {
                Op::Put { dst, part, .. } => {
                    let b = match part {
                        Part::Tensor { idx, from, to, .. } => &held.get(*idx)[*from..*to],
                        Part::Own(v) => &v[..],
                    };
                    // SAFETY: `plan` made room at `dst`. What the card cannot read by itself the driver has copied when the
                    // call returns; pinned memory stays as long as the store.
                    unsafe { put_async(*dst, b, self.stream)? };
                }
                Op::Tile { .. } => unsafe { tile(c, fx, self.stream, &op)? },
            }
        }
        Ok(())
    }

    pub(super) fn sync(&self) -> Res<()> {
        unsafe { cu::stream::synchronize(self.stream) }.map_err(derr)
    }
}

impl Drop for Bus {
    fn drop(&mut self) {
        // SAFETY: the bus's own stream; nothing runs on it afterwards.
        unsafe {
            let _ = cu::stream::synchronize(self.stream);
            let _ = cu::stream::destroy(self.stream);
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
}

// SAFETY: the event is a driver handle any thread may use; it goes over with the task.
unsafe impl Send for Task {}

struct Done {
    key: u32,
    slot: u32,
    ok: bool,
}

/// How long a piece may hold the bus: what a launch behind it waits.
const PIECE_US: f64 = 5.0;
const PIECE: usize = 32 << 10;
const ROOM: usize = 512 << 10;

/// The thread that brings experts beside the steps, a small piece at a time: what the card is told to do comes over the
/// same bus, behind the copy on its way.
struct Mover {
    c: &'static Ctx,
    fx: Arc<HFuncs>,
    stream: cs::CUstream,
    ev: cs::CUevent,
    stage: Buf,
    host: HostArena,
    piece: usize,
}

// SAFETY: plain driver handles of a context that outlives it, used by its thread alone.
unsafe impl Send for Mover {}

impl Mover {
    fn new(c: &'static Ctx, fx: Arc<HFuncs>, shape: &Shape) -> Res<Self> {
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
        while !self.arrived() {
            if stop.load(Ordering::Relaxed) {
                return Err("the model is gone".into());
            }
            std::hint::spin_loop();
        }
        Ok(())
    }

    fn bring(&mut self, model: &CmfModel, t: &Task, stop: &std::sync::atomic::AtomicBool) -> Res<()> {
        let _on = CardGuard::enter(self.c);
        // SAFETY: the task's event, used up here.
        let after = unsafe { cs::cuStreamWaitEvent(self.stream, t.after, 0) }.result().map_err(derr);
        unsafe {
            let _ = cu::event::destroy(t.after);
        }
        after?;
        let held = ExpertBytes::of(model);
        for mut op in plan(&held, t.ids, &t.shape, t.base, self.stage.ptr)? {
            if let Op::Put { dst, part, at } = &mut op {
                loop {
                    let (left, seen) = match part {
                        Part::Tensor { idx, from, to, seen } => (&held.get(*idx)[*from + *at..*to], *seen),
                        Part::Own(v) => (&v[*at..], false),
                    };
                    if left.is_empty() {
                        break;
                    }
                    let n = left.len().min(self.piece);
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
        while let Ok(t) = rx.recv() {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let ok = match self.bring(model, &t, stop) {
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
    /// Experts that are not in the file (a cut one's layers may differ in number).
    pub(super) none: usize,
    gu_t: u64,
    dn_t: u64,
    /// Uses, uses in vain, experts brought.
    pub(super) seen: [u64; 3],
    _mem: Vec<Buf>,
}

impl Places {
    /// `slots` places of `slot` bytes each in `mem`; nobody is there yet. The jobs of expert `key` are at
    /// `gu_t`, `dn_t` + (key + layer) jobs: a layer's table ends with its shared expert.
    pub(super) fn new(each: usize, ids: Vec<Ids>, shapes: Vec<Shape>, heat: Vec<f32>, mem: Vec<Buf>, slot: usize, tables: (u64, u64)) -> Self {
        let base: Vec<u64> = mem.iter().flat_map(|b| (0..b.bytes / slot).map(move |i| b.ptr + (i * slot) as u64)).collect();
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
            line: env("CMF_GLM_MOVES", 16),
            none,
            gu_t: tables.0,
            dn_t: tables.1,
            seen: [0; 3],
            _mem: mem,
        }
    }

    pub(super) fn slots(&self) -> usize {
        self.base.len()
    }

    /// Whether every expert has a place, for good.
    pub(super) fn all(&self) -> bool {
        self.base.len() >= self.ids.len() - self.none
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

    /// The first fill: the warmest experts, in the file's order.
    pub(super) fn fill(&mut self, c: &Ctx, fx: &HFuncs, model: &Arc<CmfModel>) -> Res<()> {
        let mut first = self.ranked();
        first.truncate(self.base.len());
        let off = |k: &usize| model.tensors.get(self.ids[*k][0]).map_or((usize::MAX, u64::MAX), |t| (t.shard, t.off));
        first.sort_by_key(off);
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

    fn fill_some(&mut self, c: &Ctx, fx: &HFuncs, model: &CmfModel, keys: &[usize], slot: &mut usize, bus: &mut Bus) -> Res<()> {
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

    /// What brings experts later; none when they all have a place. It tries the bus, so before anything else is on it.
    pub(super) fn try_bus(&mut self, c: &'static Ctx, fx: &Arc<HFuncs>) -> Res<()> {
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
                    } else {
                        (self.owner[slot], self.slot_of[key]) = (NONE, NONE);
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err("the thread that brings experts is gone".into()),
            }
        }
        if missed.is_empty() || self.coming >= self.line {
            return Ok(());
        }
        missed.sort_unstable_by(|&a, &b| self.heat[b].total_cmp(&self.heat[a]).then(a.cmp(&b)));
        missed.dedup();
        let held = ExpertBytes::of(model);
        // a place nobody owns is the coldest; COMING marks one on whose way somebody is
        let mut cold: Vec<(f32, usize)> = (0..self.base.len())
            .filter(|&s| self.owner[s] != COMING && self.used[s] + 2 <= self.tick)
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
            // the one that goes must be in the host's memory: it may be asked for again at once
            let Some((cold, slot)) = places.by_ref().find(|&(_, s)| self.owner[s] == NONE || self.ids[self.owner[s] as usize].iter().all(|&i| held.spares(i))) else { break };
            if self.heat[key] <= cold * MARGIN {
                break;
            }
            let old = self.owner[slot];
            if old != NONE {
                self.slot_of[old as usize] = NONE;
                self.tell(c, old as usize, [job_zero(), job_zero()])?;
            }
            let after = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
            c.record_event(after)?;
            (self.owner[slot], self.slot_of[key]) = (COMING, slot as u32);
            let task = Task { key: key as u32, slot: slot as u32, base: self.base[slot], ids: self.ids[key], shape: self.shapes[key], after };
            if thread.to.as_ref().is_none_or(|t| t.send(task).is_err()) {
                return Err("the thread that brings experts is gone".into());
            }
            self.coming += 1;
        }
        Ok(())
    }
}

/// The owner of a place somebody is on the way to.
const COMING: u32 = u32::MAX - 1;
