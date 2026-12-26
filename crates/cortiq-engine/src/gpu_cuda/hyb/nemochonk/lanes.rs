//! Two groups of a round's conversations take turns.
//!
//! Where a part of the experts stays with the host, a step has the cards wait for the host's sums in every layer, and the
//! host for the next layer's choice. In two lanes the cards have the launches of one group while the host is at the
//! experts of the other. Each lane goes through every layer by itself, so the first card has its fixed work twice, and
//! an expert both groups chose is computed twice.
//!
//! The first card's stream takes the lanes' launches in turn, so most of the scratch serves both. What a lane keeps of its
//! own ([`Lane`]) is what its launches leave for after the host's sums, and what the other cards still read when the other
//! lane's launches begin. `CMF_NC_LANES=0`: every round in one pass.

use super::super::super::Ctx;
use super::*;
use std::sync::mpsc::{Sender, TryRecvError};

/// Where the rows of a group are between their launches in a layer and its sums.
#[derive(Clone, Copy)]
pub(super) struct Lane<'a> {
    pub(super) id: usize,
    /// Two of them take turns.
    pub(super) two: bool,
    /// The group's first row in the round.
    pub(super) row: usize,
    /// `[pos, n]` of its conversations.
    pub(super) cr: u64,
    pub(super) streams: u64,
    pub(super) xp: [u64; 2],
    pub(super) pidx: u64,
    pub(super) pwt: u64,
    pub(super) lat_f: u64,
    pub(super) lat_p: [u64; 2],
    pub(super) y2: &'a Buf,
    pub(super) dec_pos: &'a Buf,
    pub(super) sh_p: [u64; 2],
    pub(super) sh_out: u64,
    pub(super) extra: u64,
    pub(super) scr: &'a Mutex<CpuOverflowScratch>,
    pub(super) stage: Option<&'a HostArena>,
    pub(super) stage_rows: usize,
    pub(super) ev_cpu: cs::CUevent,
    sets: Option<&'a [Option<(MmaSet, SharedD)>]>,
}

impl<'a> Lane<'a> {
    /// Waits until the rows of [`enqueue_cpu_overflow_inputs`] are here: for the last word of them in memory, then for the
    /// event behind it. The driver is asked only when there is something to hear, or it would hold up the thread that is at
    /// the launches.
    pub(super) fn arrived(&self, bytes: usize) -> Res<()> {
        let st = self.stage.filter(|s| bytes <= s.len).ok_or("cpu_stage payload")?;
        let at = bytes.checked_sub(4).ok_or("empty cpu_stage payload")?;
        // SAFETY: pinned, aligned storage, with a whole final f32. Do not
        // borrow it as a slice until the DMA has actually completed.
        debug_assert_eq!(at % 4, 0);
        let word = unsafe { st.host.cast::<u8>().add(at).cast::<u32>() };
        let mut spins = 0u64;
        loop {
            // SAFETY: the lane keeps this driver's allocation alive. This
            // is only a hint: the card may write the last word early, or
            // even write the sentinel (a NaN). Always check the event.
            let here = unsafe { word.read_volatile() } != u32::MAX;
            if here || spins % (1 << 20) == (1 << 20) - 1 {
                match unsafe { cs::cuEventQuery(self.ev_cpu) } {
                    cs::cudaError_enum::CUDA_ERROR_NOT_READY => {}
                    cs::cudaError_enum::CUDA_SUCCESS => return Ok(()),
                    _ => return unsafe { cu::event::synchronize(self.ev_cpu) }.map_err(derr),
                }
            }
            spins += 1;
            std::hint::spin_loop();
        }
    }

    /// The way down of layer `li`, into the lane's `lat_f`.
    pub(super) fn down(&self, li: usize, m: &'a MoeD) -> &'a MmaSet {
        self.sets.and_then(|s| s[li].as_ref()).map_or(&m.down, |s| &s.0)
    }

    /// The shared expert of layer `li`, into the lane's `sh_p` and `sh_out`.
    pub(super) fn shared(&self, li: usize, m: &'a MoeD) -> &'a SharedD {
        self.sets.and_then(|s| s[li].as_ref()).map_or(&m.shared, |s| &s.1)
    }
}

impl Dev {
    /// Only the last NMAX rows' worth of space before lat_f is needed in a
    /// check. Keep the DMA short even when the prompt buffers have 2048 rows.
    /// The down projection always targets the same lat_f address.
    pub(super) fn check_lane(&self, cfg: &Cfg) -> Lane<'_> {
        let mut ln = self.lane();
        let (_, w, lat, ..) = cpu_stage_offsets(NMAX, cfg);
        debug_assert!(ln.stage_rows >= NMAX && ln.lat_f >= ln.pidx + lat as u64);
        ln.pidx = ln.lat_f - lat as u64;
        ln.pwt = ln.pidx + w as u64;
        ln.stage_rows = NMAX;
        ln
    }

    /// The lane of a pass by itself, the first of two.
    pub(super) fn lane(&self) -> Lane<'_> {
        Lane {
            id: 0,
            two: false,
            row: 0,
            cr: self.cr.ptr,
            streams: self.streams.ptr,
            xp: [self.xp[0].ptr, self.xp[1].ptr],
            pidx: self.pidx.ptr,
            pwt: self.pwt.ptr,
            lat_f: self.lat_f.ptr,
            lat_p: [self.lat_p[0].ptr, self.lat_p[1].ptr],
            y2: &self.y2,
            dec_pos: &self.dec_pos,
            sh_p: [self.sh_p[0].ptr, self.sh_p[1].ptr],
            sh_out: self.sh_out.ptr,
            extra: self.extra_acc.ptr,
            scr: &self.cpu_scr,
            stage: self.cpu_stage.as_ref(),
            stage_rows: self.rows,
            ev_cpu: self.ev_cpu,
            sets: None,
        }
    }
}

/// The second lane's buffers, for [`NMAX`] rows.
pub(super) struct Second {
    streams: Buf,
    xp: [Buf; 2],
    pidx: Buf,
    pwt: Buf,
    lat_f: Buf,
    lat_p: [Buf; 2],
    y2: Buf,
    dec_pos: Buf,
    sh_p: [Buf; 2],
    sh_out: Buf,
    extra: Buf,
    scr: Mutex<CpuOverflowScratch>,
    stage: HostArena,
    ev_cpu: cs::CUevent,
    /// By layer: the matrices that write into these buffers.
    sets: Vec<Option<(MmaSet, SharedD)>>,
}

impl Drop for Second {
    fn drop(&mut self) {
        let _ = unsafe { cu::event::destroy(self.ev_cpu) };
    }
}

impl Second {
    fn new(c: &Ctx, d: &Dev, cfg: &Cfg) -> Res<Self> {
        c.current()?;
        let f4 = |n: usize| Buf::new(n.max(16) * 4);
        let h2 = |n: usize| -> Res<[Buf; 2]> { Ok([Buf::new(n.max(16) * 2 + 64)?, Buf::new(n.max(16) * 2 + 64)?]) };
        let (dim, lat, top_k) = (cfg.dim, cfg.latent_dim, cfg.top_k);
        let (pidx, pwt, lat_f) = route_buffers(NMAX, cfg)?;
        let (sh_p, sh_out) = (h2(NMAX * cfg.exp_hidden_dim)?, f4(NMAX * dim)?);
        let mut sets = Vec::with_capacity(d.layers.len());
        for l in &d.layers {
            let FfnD::Moe(m) = &l.ffn else {
                sets.push(None);
                continue;
            };
            let shared = match &m.shared {
                SharedD::Whole { mats: [m0, m1], .. } => shared_whole(m0.clone(), m1.clone(), &sh_p, sh_out.ptr, cfg)?,
                SharedD::Split(s) => {
                    let planes = (sh_p[0].ptr, sh_p[1].ptr, cfg.clamp_scale);
                    SharedD::Split(Box::new([s[0].beside(0, Some(planes))?, s[1].beside(sh_out.ptr, None)?]))
                }
            };
            c.current()?;
            sets.push(Some((mmaset(&[(&m.mats[0], lat_f.ptr, 0, lat, lat)])?, shared)));
        }
        Ok(Self {
            streams: f4(NMAX * cfg.num_residuals * dim)?,
            xp: h2(NMAX * dim)?,
            pidx,
            pwt,
            lat_p: h2(NMAX * lat)?,
            y2: f4(NMAX * top_k * lat)?,
            dec_pos: f4(NMAX * top_k)?,
            extra: f4(NMAX * lat)?,
            stage: HostArena::new(cpu_stage_bytes(NMAX, cfg))?,
            ev_cpu: cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?,
            scr: Mutex::default(),
            lat_f,
            sh_p,
            sh_out,
            sets,
        })
    }

    /// The lane of the round's rows from `row` on, those of its conversations from `seg` on.
    fn lane(&self, d: &Dev, row: usize, seg: usize) -> Lane<'_> {
        Lane {
            id: 1,
            two: true,
            row,
            cr: d.cr.ptr + (seg * 8) as u64,
            streams: self.streams.ptr,
            xp: [self.xp[0].ptr, self.xp[1].ptr],
            pidx: self.pidx.ptr,
            pwt: self.pwt.ptr,
            lat_f: self.lat_f.ptr,
            lat_p: [self.lat_p[0].ptr, self.lat_p[1].ptr],
            y2: &self.y2,
            dec_pos: &self.dec_pos,
            sh_p: [self.sh_p[0].ptr, self.sh_p[1].ptr],
            sh_out: self.sh_out.ptr,
            extra: self.extra.ptr,
            scr: &self.scr,
            stage: Some(&self.stage),
            stage_rows: NMAX,
            ev_cpu: self.ev_cpu,
            sets: Some(&self.sets),
        }
    }
}

/// Room for a second lane, where several conversations may talk at once and the host has a part of the experts.
pub(super) fn second(c: &Ctx, d: &Dev, cfg: &Cfg) -> Option<Second> {
    if std::env::var("CMF_NC_LANES").as_deref() == Ok("0") || talks::talks() < 2 || d.host.is_none() {
        return None;
    }
    Second::new(c, d, cfg).map_err(|e| tracing::warn!("mistral_large5 on CUDA: every round goes in one pass ({e})")).ok()
}

/// The conversation of `segs` the second lane begins with, the rows as even as they come. `None`: one pass is as good.
pub(super) fn cut(d: &Dev, segs: &[Seg]) -> Option<usize> {
    let n = rows_of(segs);
    if d.second.is_none() || n > NMAX {
        return None;
    }
    (1..segs.len()).min_by_key(|&i| (2 * segs[i].row).abs_diff(n))
}

/// The thread for the host's experts, where the host has some. `CMF_NC_HOST_THREAD=0`: the step's own thread.
pub(super) fn host(d: &Dev) -> Option<Host> {
    let some = d.layers.iter().any(|l| matches!(&l.ffn, FfnD::Moe(m) if m.has_cpu_dec));
    let on = some && moe_overlap_on() && std::env::var("CMF_NC_HOST_THREAD").as_deref() != Ok("0");
    on.then(Host::new).flatten()
}

/// A layer's experts for the host. The pointers are good until [`Idle`] of the step that sent them is dropped.
pub(super) struct Job {
    pub(super) lane: usize,
    pub(super) c: *const Ctx,
    pub(super) d: *const Dev,
    pub(super) ln: *const Lane<'static>,
    pub(super) li: usize,
    pub(super) m: *const MoeD,
    pub(super) m_cpu: *const crate::nemochonk::MoeLayer,
    pub(super) cfg: *const Cfg,
    pub(super) n: usize,
    pub(super) gpu_runs_host: bool,
}

// SAFETY: the step keeps what the pointers name alive until the thread is through; the scratch is behind its lock.
unsafe impl Send for Job {}

impl Job {
    fn work(&self) -> Res<(Picked, bool)> {
        // SAFETY: see `Job`
        let (c, d, ln, m, m_cpu, cfg) = unsafe { (&*self.c, &*self.d, &*self.ln, &*self.m, &*self.m_cpu, &*self.cfg) };
        c.current()?;
        let p = take_picks(c, ln, self.li, m, cfg, self.n, true, self.gpu_runs_host)?;
        let summed = p.host && host_sums(d, ln.scr, m, m_cpu, cfg, self.n, self.gpu_runs_host);
        Ok((p, summed))
    }
}

/// What the thread has to say of a lane's layer.
#[derive(Default)]
struct Said {
    at_work: std::sync::atomic::AtomicBool,
    what: Mutex<Option<Res<(Picked, bool)>>>,
}

/// The thread that takes the host's share of a layer's experts from the moment they are chosen, while the step's thread goes
/// on with the launches: a layer has some eighty of them over four cards, a quarter of a millisecond.
pub(super) struct Host {
    tx: Option<Sender<Job>>,
    lanes: Arc<[Said; 2]>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Host {
    fn new() -> Option<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let lanes = Arc::<[Said; 2]>::default();
        let says = lanes.clone();
        let work = move || {
            loop {
                // awake for the length of a few layers: a thread that sleeps comes late to each of them
                let t = std::time::Instant::now();
                let job = loop {
                    match rx.try_recv() {
                        Ok(job) => break job,
                        Err(TryRecvError::Disconnected) => return,
                        Err(TryRecvError::Empty) if t.elapsed().as_millis() < 3 => (0..32).for_each(|_| std::hint::spin_loop()),
                        Err(TryRecvError::Empty) => match rx.recv() {
                            Ok(job) => break job,
                            Err(_) => return,
                        },
                    }
                };
                let what = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.work()));
                let said = &says[job.lane];
                *said.what.lock().unwrap() = Some(what.unwrap_or_else(|_| Err("the host's experts failed".into())));
                said.at_work.store(false, Ordering::Release);
            }
        };
        let handle = std::thread::Builder::new().name("nc-host".into()).spawn(work).ok()?;
        Some(Self { tx: Some(tx), lanes, handle: Some(handle) })
    }

    /// The lane's next layer; [`Self::said`] has the answer to it.
    pub(super) fn ask(&self, job: Job) -> Res<()> {
        let said = &self.lanes[job.lane];
        said.at_work.store(true, Ordering::Relaxed);
        self.tx.as_ref().and_then(|tx| tx.send(job).ok()).ok_or_else(|| {
            said.at_work.store(false, Ordering::Relaxed);
            "the host's thread is gone".into()
        })
    }

    fn wait(&self, lane: usize) {
        let mut spins = 0u32;
        while self.lanes[lane].at_work.load(Ordering::Acquire) {
            spins = spins.saturating_add(1);
            if spins < 200_000 { std::hint::spin_loop() } else { std::thread::yield_now() }
        }
    }

    pub(super) fn said(&self, lane: usize) -> Res<(Picked, bool)> {
        let t = std::time::Instant::now();
        self.wait(lane);
        stat_ns(8, t);
        self.lanes[lane].what.lock().unwrap().take().unwrap_or_else(|| Err("the host was not asked".into()))
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Waits at the end of a step, an early one as well, for the host's thread.
pub(super) struct Idle<'a>(pub(super) &'a Host);

impl Drop for Idle<'_> {
    fn drop(&mut self) {
        for lane in 0..2 {
            self.0.wait(lane);
        }
    }
}

/// The rows of `segs` through the model and the head, those from conversation `cut` on in the second lane.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn take_turns(c: &Ctx, d: &Dev, layers: &[Layer], cfg: &Cfg, segs: &[Seg], cut: usize, record_tape: bool) -> Res<()> {
    let second = d.second.as_ref().ok_or("no second lane")?;
    let (first, rest) = segs.split_at(cut);
    let row = rest[0].row;
    let rest: Vec<Seg> = rest.iter().map(|s| Seg { row: s.row - row, ..*s }).collect();
    let lanes = [(Lane { two: true, ..d.check_lane(cfg) }, first), (second.lane(d, row, cut), &rest[..])];
    let _idle = d.host.as_ref().map(Idle);
    let mut tp = std::time::Instant::now();
    let mut launch = |i: usize, from: usize| {
        let (ln, segs) = &lanes[i];
        unsafe { go(c, d, ln, layers, cfg, segs, None, record_tape, from, &mut tp) }
    };
    let mut turns = [launch(0, 0)?, launch(1, 0)?];
    let mut both = Picked::default();
    for i in (0..2).cycle() {
        let Some((li, ov)) = turns[i].take() else { break };
        let (FfnD::Moe(m), FfnBlock::Moe(m_cpu), Some(wr)) = (&d.layers[li].ffn, &layers[li].ffn, &d.layers[li].ffn_wr) else {
            return Err(format!("layer {li} has no experts"));
        };
        let (ln, segs) = &lanes[i];
        let n = rows_of(segs);
        let (picked, summed) = host_part(c, d, ln, li, m, m_cpu, layers, cfg, n, &ov)?;
        unsafe { combine(c, d, ln, li, m, cfg, n, &ov, summed)? };
        wait_shared(c, d, ln, li, m)?;
        unsafe { write_back(c, d, ln, cfg, n, d.ffn_out.ptr, ln.sh_out, wr)? };
        // a layer's experts are counted, and moved, once a round: what one lane has launched the other may still need
        let len = picked.len.min(both.picks.len() - both.len);
        both.picks[both.len..both.len + len].copy_from_slice(&picked.picks[..len]);
        both.len += len;
        turns[i] = launch(i, li + 1)?;
        if i == 1 {
            count_picks(c, d, li, m, m_cpu, layers, cfg, &both.picks[..both.len], row + n)?;
            both.len = 0;
        }
    }
    unsafe {
        for (ln, segs) in &lanes {
            last_norm(c, d, cfg, ln.streams, 0, rows_of(segs), ln.row)?;
        }
        head(c, d, cfg, row + rows_of(&rest))
    }
}
