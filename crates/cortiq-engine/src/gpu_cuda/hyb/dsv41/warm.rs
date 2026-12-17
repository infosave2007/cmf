//! Opt-in multi-GPU conversation cache for repeated host picks. One upload
//! in flight per dynamic card pump, never a transfer queue: when all pumps are
//! busy the remaining picks stay on CPU. Only the main stream owns slots and job
//! tables; each copy stream uses private buffers so evictions cannot race.

use super::*;
use crate::gpu_cuda::CardGuard;
use cortiq_core::quant::{q2tp_sections, q4tp_sections};
use std::sync::atomic::Ordering;

#[derive(Clone, Copy, Default)]
struct Heat {
    last: u64,
    count: u32,
}

impl Heat {
    fn pick(&mut self, tick: u64, window: u64) -> u32 {
        if tick.saturating_sub(self.last) > window {
            self.count = 0;
        }
        self.count = self.count.saturating_add(1);
        self.last = tick;
        self.count
    }
}

struct Pending {
    li: usize,
    e: usize,
    jobs: (HyJob, HyJob),
}

struct Pump {
    /// `None` for the primary card (GPU 0), `Some(r)` for `d.remotes[r]`.
    target: Option<usize>,
    ctx: Option<&'static Ctx>,
    copy: cs::CUstream,
    host: Option<HostArena>,
    // Retain an immutable tier through any outstanding DMA, even on error.
    source: Option<Arc<HostArena>>,
    raw: Buf,
    packed: Buf,
    consumed: CardEvent,
    pending: Option<Pending>,
}

impl Drop for Pump {
    fn drop(&mut self) {
        let _on = self.ctx.map(CardGuard::enter);
        // SAFETY: includes the wait for the last copy out of packed.
        unsafe {
            let _ = cu::stream::synchronize(self.copy);
            let _ = cu::stream::destroy(self.copy);
        }
    }
}

impl Pump {
    fn new(ctx: Option<&'static Ctx>, target: Option<usize>, slot: usize, need_host_stage: bool) -> Res<Self> {
        let _on = ctx.map(CardGuard::enter);
        Ok(Self {
            target,
            ctx,
            copy: cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?,
            host: need_host_stage.then(|| HostArena::new(slot)).transpose()?,
            source: None,
            raw: Buf::direct(slot)?,
            packed: Buf::direct(slot)?,
            consumed: CardEvent::new()?,
            pending: None,
        })
    }

    fn key(&self) -> Option<(usize, usize)> {
        self.pending.as_ref().map(|p| (p.li, p.e))
    }
}

pub(super) struct Cache {
    threshold: u32,
    heat: Vec<Vec<Heat>>,
    pumps: Vec<Pump>,
    next_pump: usize,
    prefer_remotes: bool,
    promoted: usize,
}

impl Cache {
    pub(super) fn new(_c: &Ctx, slot: usize, nl: usize, e: usize, remotes: &[Remote], has_card0_lru: bool) -> Option<Self> {
        let threshold = match std::env::var("CMF_DSV41_HOT") {
            Ok(v) => v.parse::<u32>().ok().filter(|&n| n > 0)?,
            Err(_) if super::super::super::card_total() <= (24 << 30) => 2,
            Err(_) => return None,
        };
        let ram_only = std::env::var("CMF_DSV41_HOT_RAM_ONLY").as_deref() != Ok("0");
        let card0_too = std::env::var("CMF_DSV41_HOT_CARD0").as_deref() == Ok("1");
        let make = || -> Res<Self> {
            let mut pumps = Vec::new();
            for (r, rm) in remotes.iter().enumerate() {
                if rm.dynamic_slots() > 0 {
                    pumps.push(Pump::new(Some(rm.c), Some(r), slot, true)?);
                }
            }
            let has_remote = !pumps.is_empty();
            if has_card0_lru && (!has_remote || card0_too) {
                pumps.push(Pump::new(None, None, slot, true)?);
            }
            if pumps.is_empty() {
                return Err("no dynamic LRU slots available".into());
            }
            let prefer_remotes = has_remote && !card0_too;
            Ok(Self {
                threshold,
                heat: vec![vec![Heat::default(); e]; nl],
                pumps,
                next_pump: 0,
                prefer_remotes,
                promoted: 0,
            })
        };
        match make() {
            Ok(cache) => {
                tracing::info!(
                    "deepseek_v41 on CUDA: async admission after {threshold} host picks across {} pump(s)",
                    cache.pumps.len()
                );
                Some(cache)
            }
            Err(err) => {
                tracing::warn!("deepseek_v41 on CUDA: async cache disabled: {err}");
                None
            }
        }
    }

    pub(super) fn take_count(&mut self) -> usize {
        std::mem::take(&mut self.promoted)
    }

    /// After the CPU has consumed these weights, their pages are hot. A
    /// frozen tier can feed DMA directly. Other sources use a pinned snapshot.
    pub(super) fn offer(&mut self, c: &Ctx, d: &Dev, es: &ExpertStream, li: usize, experts: &[usize]) -> Res<()> {
        let window = 32 * self.heat.len() as u64;
        let mut cands: Vec<(u32, usize)> = Vec::new();
        for &e in experts {
            let score = self.heat[li][e].pick(es.tick, window);
            if score >= self.threshold {
                cands.push((score, e));
            }
        }
        if cands.is_empty() {
            return Ok(());
        }
        cands.sort_unstable_by(|a, b| b.cmp(a));
        cands.dedup_by_key(|x| x.1);

        let layer = &es.layers[li];
        let (inter, dim) = (layer.inter, layer.hidden);
        let (gu, dn) = layer.marker;
        let is_q4_marker = gu.kind & 255 == 6 && dn.kind & 255 == 6;
        let is_q2_marker = matches!(gu.kind & 255, 1 | 9) && matches!(dn.kind & 255, 1 | 9);
        if (!is_q4_marker && !is_q2_marker) || inter % 32 != 0 || dim % 32 != 0 {
            return Ok(());
        }
        let ram_only = std::env::var("CMF_DSV41_HOT_RAM_ONLY").as_deref() != Ok("0");
        let n_pumps = self.pumps.len();

        for (_, e) in cands {
            if es.layers[li].slot_of[e].is_some()
                || d.home.get(li * d.e + e).is_some_and(|h| h.load(Ordering::Relaxed) != 0)
                || self.pumps.iter().any(|p| p.key() == Some((li, e)))
            {
                continue;
            }
            let pump_idx = (0..n_pumps).map(|off| (self.next_pump + off) % n_pumps).find(|&idx| {
                let p = &self.pumps[idx];
                p.pending.is_none() && (!self.prefer_remotes || p.target.is_some())
            });
            let Some(pump_idx) = pump_idx else { break };

            let (src, dt) = host_bytes(es, li, e).ok_or("hot cache: invalid expert")?;
            let is_q2 = is_q2_marker && dt == [TensorDtype::Q2TiledP; 3];
            let is_q4 = is_q4_marker && dt == [TensorDtype::Q4TiledP; 3];
            if !is_q2 && !is_q4 {
                continue;
            }
            let (g, u, down) = layer.experts[e];
            let mut offsets = [0usize; 3];
            let mut size = 0;
            for (i, (idx, rows, cols)) in [(g, inter, dim), (u, inter, dim), (down, dim, inter)].into_iter().enumerate() {
                let (_, codes, stride) = if is_q2 { q2tp_sections(rows, cols) } else { q4tp_sections(rows, cols) };
                let shape = &es.model.tensors[idx].shape;
                if shape.first() != Some(&rows) || shape.get(1) != Some(&cols) || src[i].len() < codes + rows * stride {
                    return Err("hot cache: invalid tiledp shape or payload".into());
                }
                offsets[i] = size;
                size += src[i].len().next_multiple_of(256);
            }
            let pair_bytes = if is_q2 { q2_bytes(2 * inter, dim) } else { planes_bytes(2 * inter, dim) };
            let down_bytes = if is_q2 { q2_bytes(dim, inter) } else { planes_bytes(dim, inter) };
            if size > es.slot || pair_bytes + down_bytes > es.slot {
                continue;
            }
            let in_ram = es.ram.as_ref().is_some_and(|r| r.at.contains_key(&(li, e)));
            if ram_only && es.ram.is_some() && !in_ram {
                continue;
            }

            let pump = &mut self.pumps[pump_idx];
            let _on = pump.ctx.map(CardGuard::enter);
            let launch_ctx: &Ctx = pump.ctx.unwrap_or(c);
            let frozen = es
                .ram
                .as_ref()
                .filter(|r| es.keep_raw && r.frozen && r.at.len() == r.owner.len() && r.at.get(&(li, e)).is_some_and(|s| !r.packed.contains_key(s)));
            if let Some(r) = frozen {
                pump.source = Some(r.arena.clone());
                for (i, bytes) in src.iter().enumerate() {
                    // SAFETY: full frozen raw slots cannot be replaced or packed.
                    // The allocation lives until completion or Drop drains the copy.
                    unsafe { put_async(pump.raw.ptr + offsets[i] as u64, bytes, pump.copy)? };
                }
            } else {
                let Some(host_stage) = pump.host.as_ref() else { continue };
                let stage = host_stage.host_mut(0, size).ok_or("hot cache: staging overflow")?;
                let dst = crate::pool::SendMutT::new(stage.as_mut_ptr());
                let chunks = (size / (256 << 10)).clamp(1, 64);
                host_pool().run_rows(chunks, &|start, end| {
                    for (i, bytes) in src.iter().enumerate() {
                        let (a, b) = (start * bytes.len() / chunks, end * bytes.len() / chunks);
                        // SAFETY: source payloads are disjoint from the private snapshot.
                        // Each worker writes only its slice, and dispatch joins before DMA.
                        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().add(a), dst.at(offsets[i] + a), b - a) };
                    }
                });
                // SAFETY: the snapshot is not reused until publish observes completion.
                unsafe { put_async(pump.raw.ptr, stage, pump.copy)? };
            }

            let (hfx, ladder_fn): (&HFuncs, cs::CUfunction) = match pump.target {
                None => (&d.hfx, d.fx.ladder),
                Some(r) => (&d.remotes[r].hfx, d.remotes[r].ladder),
            };
            let [a, b, z] = offsets.map(|off| pump.raw.ptr + off as u64);
            let copy_stream = pump.copy;
            let raw_ptr = pump.packed.ptr;
            let pack = |a: u64, b: u64, rows: usize, cols: usize, dst: u64, marker: HyJob| -> Res<HyJob> {
                let pair = i32::from(a != b);
                let (params, codes, stride) = if is_q2 {
                    q2tp_sections(if pair != 0 { rows / 2 } else { rows }, cols)
                } else {
                    q4tp_sections(if pair != 0 { rows / 2 } else { rows }, cols)
                };
                let tiles = rows.div_ceil(16) * (cols / 32);
                let t_bytes = tiles * if is_q2 { 128 } else { 256 };
                let (cc, ld) = plane_offsets(t_bytes, tiles * 16);
                let job = HyJob {
                    w: dst,
                    aux0: dst + cc as u64,
                    aux1: dst + ld as u64,
                    ..marker
                };
                let (m, k, st) = (rows as i32, cols as i32, stride as i32);
                let (ca, cb) = (a + codes as u64, b + codes as u64);
                let (pa, pb) = (a + params as u64, b + params as u64);
                let repack_fn = if is_q2 { hfx.repack2 } else { hfx.repack };
                // SAFETY: same checked tiledp extents and plane offsets as repack_on_card / repack2_on_card.
                unsafe {
                    launch_ctx.launch_on(
                        copy_stream,
                        repack_fn,
                        ((tiles * 32).div_ceil(256) as u32, 1),
                        256,
                        0,
                        kargs!(a, ca, b, cb, st, pair, dst, job.aux0, m, k),
                    )?;
                    launch_ctx.launch_on(
                        copy_stream,
                        ladder_fn,
                        (rows.div_ceil(256) as u32, 1),
                        256,
                        0,
                        kargs!(pa, pb, job.aux1, m, pair),
                    )?;
                }
                Ok(rel_job(job, raw_ptr))
            };
            let gate = pack(a, b, 2 * inter, dim, raw_ptr, gu)?;
            let down = pack(z, z, dim, inter, raw_ptr + pair_bytes as u64, dn)?;
            pump.pending = Some(Pending { li, e, jobs: (gate, down) });
            self.heat[li][e].count = 0;
            self.next_pump = (pump_idx + 1) % n_pumps;
        }
        let _ = c.current();
        Ok(())
    }

    /// Poll all active pumps without waiting for PCIe. Only ready copies enter
    /// their destination card's decode stream.
    pub(super) fn publish(&mut self, c: &Ctx, d: &Dev, es: &mut ExpertStream) -> Res<()> {
        for pump in &mut self.pumps {
            if pump.pending.is_none() {
                continue;
            }
            let _on = pump.ctx.map(CardGuard::enter);
            match unsafe { cs::cuStreamQuery(pump.copy) }.result() {
                Ok(()) => {}
                Err(e) if e.0 == cs::CUresult::CUDA_ERROR_NOT_READY => continue,
                Err(e) => return Err(derr(e)),
            }
            pump.source = None;
            let Some(Pending { li, e, jobs }) = pump.pending.take() else {
                continue;
            };
            if es.layers[li].slot_of[e].is_some()
                || d.home.get(li * d.e + e).is_some_and(|h| h.load(Ordering::Relaxed) != 0)
            {
                continue;
            }
            match pump.target {
                None => {
                    let s = es.claim_slot(c)?;
                    let dst = es.pool.ptr + (s * es.slot) as u64;
                    // SAFETY: claim_slot excludes every slot used by this layer. The
                    // wait is on the copy stream, not the compute stream.
                    unsafe { cu::memcpy_dtod_async(dst, pump.packed.ptr, es.slot, c.stream) }.map_err(derr)?;
                    c.record_event(pump.consumed.0)?;
                    unsafe { cs::cuStreamWaitEvent(pump.copy, pump.consumed.0, 0) }.result().map_err(derr)?;
                    es.publish_slot(c, li, e, s, (at_job(jobs.0, dst), at_job(jobs.1, dst)))?;
                    self.promoted += 1;
                }
                Some(r) => {
                    let Some(rm) = d.remotes.get(r) else { continue };
                    let Some(ref rm_es_cell) = rm.es else { continue };
                    let mut rm_es = rm_es_cell.borrow_mut();
                    let Some((s, evicted)) = rm_es.try_claim_slot_local() else {
                        pump.pending = Some(Pending { li, e, jobs });
                        continue;
                    };
                    if let Some((l2, e2)) = evicted {
                        if let Some(h) = d.home.get(l2 * d.e + e2) {
                            h.store(0, Ordering::Relaxed);
                        }
                    }
                    let dst = rm_es.pool.ptr + (s * rm_es.slot) as u64;
                    unsafe { cu::memcpy_dtod_async(dst, pump.packed.ptr, rm_es.slot, rm.c.stream) }.map_err(derr)?;
                    rm.c.record_event(pump.consumed.0)?;
                    unsafe { cs::cuStreamWaitEvent(pump.copy, pump.consumed.0, 0) }.result().map_err(derr)?;
                    rm_es.publish_slot_local(li, e, s, (at_job(jobs.0, dst), at_job(jobs.1, dst)));
                    if let Some(h) = d.home.get(li * d.e + e) {
                        h.store(r as u8 + 1, Ordering::Relaxed);
                    }
                    self.promoted += 1;
                }
            }
        }
        let _ = c.current();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_counts_recent_repeats_only() {
        let mut heat = Heat::default();
        assert_eq!(heat.pick(1, 32), 1);
        assert_eq!(heat.pick(33, 32), 2);
        assert_eq!(heat.pick(66, 32), 1);
    }
}
