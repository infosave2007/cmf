//! Experts on their way to the cards beside the steps. One thread sees to all the cards, and an expert goes in small pieces,
//! the next once the one before is there.
//!
//! What a card is told to do comes over the bus its copies come over, behind the one on its way. Four V100 on one switch,
//! twenty-five launches on one of them: 0.12 ms alone; 0.60 ms while each card gets copies of 5 MB; 0.12 ms with pieces of
//! 32 KB, which still fill four fifths of the bus. A faster bus takes larger ones in the same time.

use super::super::super::{CardGuard, Ctx};
use super::*;
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, TryRecvError};

/// Whether the processor is at its own experts, and nobody waits for the cards.
static FREE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `CMF_NC_STAT=2`: bytes sent; nanoseconds of all the cards with an expert on its way there, and of them those before its first
/// piece was there; pieces.
pub(super) static SENT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub(super) fn free(on: bool) {
    FREE.store(on, Ordering::Relaxed);
}

/// How long a piece may hold the bus: what a launch behind it waits.
const PIECE_US: f64 = 5.0;
/// The smallest piece, and the step to larger ones.
const PIECE: usize = 32 << 10;

/// A part of an expert.
enum Part {
    /// Bytes `from..to` of tensor `idx`; `seen`: the card reads them where the host keeps them.
    Tensor { idx: usize, from: usize, to: usize, seen: bool },
    Own(Vec<u8>),
}

enum Op {
    /// `part` to `dst`, its first `at` bytes gone.
    Put { dst: u64, part: Part, at: usize },
    /// The stage's nibbles and codes into the card's tiles.
    Tile { two_bits: bool, nib: u64, codes: u64, stride: i32, tiles: u64, rungs: u64, rows: i32, cols: i32 },
}

struct Move<'a> {
    task: PromoTask,
    held: ExpertBytes<'a>,
    ops: VecDeque<Op>,
    jobs: [HyJob; 2],
    begun: std::time::Instant,
    first: bool,
}

/// A card's side of it.
struct Lane<'a> {
    c: &'static Ctx,
    hfx: Arc<HFuncs>,
    stream: cs::CUstream,
    /// After the last piece.
    ev: cs::CUevent,
    /// The weights as the file has them, on the card.
    stage: Buf,
    /// For pieces the card cannot read where the host keeps them.
    host: HostArena,
    /// Bytes of a piece while somebody waits for the cards; twice as many while nobody does.
    piece: usize,
    line: VecDeque<PromoTask>,
    now: Option<Move<'a>>,
}

/// Room for the largest piece out of [`Lane::host`].
const ROOM: usize = 512 << 10;

impl<'a> Lane<'a> {
    fn new(c: &'static Ctx, hfx: Arc<HFuncs>, stage: usize) -> Res<Self> {
        let _on = CardGuard::enter(c);
        let (stage, host) = (Buf::direct(stage)?, HostArena::new(ROOM)?);
        let ev = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
        let stream = cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?;
        let mut lane = Self { c, hfx, stream, ev, stage, host, piece: PIECE, line: VecDeque::new(), now: None };
        lane.piece = lane.piece_of_the_bus()?;
        Ok(lane)
    }

    /// As much as the card's bus takes in [`PIECE_US`]: 32 KB on eight lanes of PCIe 3, 256 on sixteen of PCIe 5.
    fn piece_of_the_bus(&self) -> Res<usize> {
        let n = ROOM.min(self.stage.bytes);
        let src = self.host.host_read(0, n).ok_or("no room for a trial")?;
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            for _ in 0..4 {
                // SAFETY: both ends are the lane's own, and hold nothing yet.
                unsafe { put_async(self.stage.ptr, src, self.stream)? };
            }
            unsafe { cu::stream::synchronize(self.stream) }.map_err(derr)?;
            best = best.min(t.elapsed().as_secs_f64() * 1e6);
        }
        let us = PIECE_US * (4 * n) as f64 / best.max(1.0);
        Ok((us as usize / PIECE * PIECE).clamp(PIECE, ROOM / 2))
    }

    fn idle(&self) -> bool {
        self.now.is_none() && self.line.is_empty()
    }

    /// Whether the last piece is there.
    fn arrived(&self) -> bool {
        // SAFETY: the lane's own event.
        let rc = unsafe { cs::cuEventQuery(self.ev) };
        rc != cs::cudaError_enum::CUDA_ERROR_NOT_READY
    }

    /// The parts of `task`'s expert, and its jobs once they are all there.
    fn plan(&self, model: &'a CmfModel, task: &PromoTask) -> Res<(ExpertBytes<'a>, VecDeque<Op>, [HyJob; 2])> {
        use cortiq_core::quant::{GROUP_SIZE, f16_to_f32, q2tp_sections, q4tp_sections};
        let held = ExpertBytes::of(model);
        let (mut used, mut ops, mut jobs) = (0usize, VecDeque::new(), [job_zero(), job_zero()]);
        let mats = [(task.ew1_idx, task.ew1_rows, task.ew1_cols), (task.ew2_idx, task.ew2_rows, task.ew2_cols)];
        for (job, (idx, rows, cols)) in jobs.iter_mut().zip(mats) {
            if cols % GROUP_SIZE != 0 {
                return Err(format!("{cols} columns are no whole groups"));
            }
            let groups = cols / GROUP_SIZE;
            let entry = model.tensors.get(idx).ok_or("no such tensor")?;
            // a group's weights: 16 bytes in q4tp, 8 in q2tp; the tiles of `repack_on_card` / `repack2_on_card`
            let (two_bits, (params, codes, stride)) = match entry.dtype {
                cortiq_core::TensorDtype::Q4TiledP => (false, q4tp_sections(rows, cols)),
                cortiq_core::TensorDtype::Q2TiledP => (true, q2tp_sections(rows, cols)),
                other => return Err(format!("a {other:?} expert has no background upload")),
            };
            let end = codes + rows * stride;
            let ladders: Vec<u8> = {
                let b = held.get(idx).get(params..end).ok_or("the tensor is short")?;
                b[..rows * 4].chunks_exact(2).flat_map(|h| f16_to_f32(u16::from_le_bytes([h[0], h[1]])).to_le_bytes()).collect()
            };
            let ntile = rows.div_ceil(16);
            let (t_bytes, cc_bytes) = (ntile * groups * if two_bits { 128 } else { 256 }, ntile * groups * 16);
            let (cc_at, lad_at) = plane_offsets(t_bytes, cc_bytes);
            let base = task.base_ptr + used as u64;
            used += (lad_at + rows * 8 + 64).next_multiple_of(256);
            let nib_room = (params + 64).next_multiple_of(256);
            if used > task.slot_bytes || nib_room + rows * stride + 64 > self.stage.bytes {
                return Err("the expert is larger than its place".into());
            }
            let (nib, code) = (self.stage.ptr, self.stage.ptr + nib_room as u64);
            let seen = held.pinned(idx).is_some();
            let put = |dst, part| Op::Put { dst, part, at: 0 };
            ops.push_back(put(nib, Part::Tensor { idx, from: 0, to: params, seen }));
            ops.push_back(put(code, Part::Tensor { idx, from: codes, to: end, seen }));
            ops.push_back(put(base + lad_at as u64, Part::Own(ladders)));
            let (tiles, rungs) = (base, base + cc_at as u64);
            ops.push_back(Op::Tile { two_bits, nib, codes: code, stride: stride as i32, tiles, rungs, rows: rows as i32, cols: cols as i32 });
            *job = HyJob { w: tiles, aux0: rungs, aux1: base + lad_at as u64, rows: rows as i32, kind: if two_bits { 1 } else { 6 }, ..job_zero() };
        }
        jobs[1] = own_cols(jobs[1], task.ew2_cols, task.exp_dim);
        Ok((held, ops, jobs))
    }

    /// The next piece on its way, with the launches before it. False: the last one is there.
    fn step(&mut self) -> Res<bool> {
        let Some(m) = &mut self.now else { return Ok(false) };
        while let Some(op) = m.ops.front_mut() {
            match op {
                Op::Put { dst, part, at } => {
                    let (left, seen) = match part {
                        Part::Tensor { idx, from, to, seen } => (&m.held.get(*idx)[*from + *at..*to], *seen),
                        Part::Own(v) => (&v[*at..], false),
                    };
                    let n = left.len().min(self.piece << usize::from(FREE.load(Ordering::Relaxed)));
                    let to = *dst + *at as u64;
                    let src = if seen {
                        &left[..n]
                    } else {
                        self.host.host_mut(0, n).ok_or("the piece has no room")?.copy_from_slice(&left[..n]);
                        self.host.host_read(0, n).ok_or("the piece has no room")?
                    };
                    let last = n == left.len();
                    // SAFETY: `plan` made room for the part at `dst`; the bytes stay as they are until the event is through: the
                    // host's room is written again only then, and `held` keeps the store.
                    unsafe {
                        put_async(to, src, self.stream)?;
                        cu::event::record(self.ev, self.stream).map_err(derr)?;
                    }
                    *at += n;
                    SENT[0].fetch_add(n as u64, Ordering::Relaxed);
                    SENT[3].fetch_add(1, Ordering::Relaxed);
                    if last {
                        m.ops.pop_front();
                    }
                    return Ok(true);
                }
                Op::Tile { two_bits, nib, codes, stride, tiles, rungs, rows, cols } => {
                    let f = if *two_bits { self.hfx.repack2 } else { self.hfx.repack };
                    let lanes = (*rows as u64).div_ceil(16) * *cols as u64;
                    let grid = (lanes.div_ceil(256) as u32, 1);
                    let (nib, codes, stride, tiles, rungs, rows, cols, pair) = (*nib, *codes, *stride, *tiles, *rungs, *rows, *cols, 0i32);
                    // SAFETY: the stage and the place hold what the kernel reads and writes, behind the copies on this stream.
                    unsafe {
                        self.c.launch_on(self.stream, f, grid, 256, 0, kargs!(nib, codes, nib, codes, stride, pair, tiles, rungs, rows, cols))?;
                        cu::event::record(self.ev, self.stream).map_err(derr)?;
                    }
                    m.ops.pop_front();
                    if m.ops.is_empty() {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Goes on with the card's experts; what has become of one that is done with.
    fn turn(&mut self, model: &'a CmfModel) -> Option<ReadyPromo> {
        if self.idle() || self.now.is_some() && !self.arrived() {
            return None;
        }
        let _on = CardGuard::enter(self.c);
        if self.now.is_none() {
            let mut task = self.line.pop_front()?;
            let ev = task.wait_ev.take();
            // SAFETY: the event is the task's, and the stream the lane's.
            let after = ev.map_or(Ok(()), |ev| unsafe { cs::cuStreamWaitEvent(self.stream, ev, 0) }.result().map_err(derr));
            destroy_event(ev);
            match after.and_then(|()| self.plan(model, &task)) {
                Ok((held, ops, jobs)) => self.now = Some(Move { task, held, ops, jobs, begun: std::time::Instant::now(), first: true }),
                Err(e) => return Some(self.over(&task, Err(e))),
            }
        } else if let Some(m) = self.now.as_mut().filter(|m| m.first) {
            m.first = false;
            SENT[2].fetch_add(m.begun.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let went = self.step();
        if let Ok(true) = went {
            return None;
        }
        let m = self.now.take()?;
        SENT[1].fetch_add(m.begun.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Some(self.over(&m.task, went.map(|_| m.jobs)))
    }

    fn over(&self, task: &PromoTask, jobs: Res<[HyJob; 2]>) -> ReadyPromo {
        if let Err(e) = &jobs {
            // SAFETY: the lane's own stream: nothing of the failed expert is on its way any more.
            let _ = unsafe { cu::stream::synchronize(self.stream) };
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 20 {
                tracing::warn!("mistral_large5: an expert did not get to card {}: {e}", task.card);
            }
        }
        let ok = jobs.is_ok();
        let [j1, j2] = jobs.unwrap_or_else(|_| [job_zero(), job_zero()]);
        let idx = |i: usize| if ok { i } else { usize::MAX };
        ReadyPromo {
            ok,
            li: task.li,
            card: task.card,
            slot_idx: task.slot_idx,
            new_e: task.new_e,
            ew1_idx: idx(task.ew1_idx),
            ew2_idx: idx(task.ew2_idx),
            j1,
            j2,
            is_prefetch: task.is_prefetch,
        }
    }
}

impl Drop for Lane<'_> {
    fn drop(&mut self) {
        let _on = CardGuard::enter(self.c);
        // SAFETY: the lane's own; nothing runs on the stream afterwards.
        unsafe {
            let _ = cu::stream::synchronize(self.stream);
            let _ = cu::event::destroy(self.ev);
            let _ = cu::stream::destroy(self.stream);
        }
    }
}

/// Takes experts until nobody can send any more. `done` hears of each.
pub(super) fn run(cards: Vec<(&'static Ctx, Arc<HFuncs>)>, stage: usize, model: &CmfModel, rx: &Receiver<PromoTask>, done: impl Fn(ReadyPromo)) -> Res<()> {
    let mut lanes = cards.into_iter().map(|(c, hfx)| Lane::new(c, hfx, stage)).collect::<Res<Vec<_>>>()?;
    tracing::info!("mistral_large5: experts go to the cards in pieces of {:?} KB", lanes.iter().map(|l| l.piece >> 10).collect::<Vec<_>>());
    loop {
        if lanes.iter().all(Lane::idle) {
            let Ok(task) = rx.recv() else { return Ok(()) };
            lanes[task.card].line.push_back(task);
        }
        loop {
            match rx.try_recv() {
                Ok(task) => lanes[task.card].line.push_back(task),
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
        let mut quiet = true;
        for lane in &mut lanes {
            if let Some(r) = lane.turn(model) {
                quiet = false;
                done(r);
            }
        }
        if quiet {
            std::hint::spin_loop();
        }
    }
}
