//! Nemotron-H (Nemotron-Labs Cascade-3, Nemotron-3-Nano) on CUDA: the
//! decoder a position at a time on the card (`nemotron.cu`), the twin of the
//! wgpu frame (`gpu_wgpu::nemotron`, built from the same [`NemoDesc`]).
//!
//! The dense weights (Mamba, attention, shared experts, router, head) live on
//! the card in their file forms. The routed experts go into a per-layer
//! arena as the card's room allows, the most used first (the routing profile
//! `CMF_NEMO_PROFILE` sizes each layer's share, as the wgpu bank does). A
//! MoE layer's picks come back to the host; the card runs the held experts
//! while the host's cores compute the missing ones (Qwen4's CUDA split,
//! `CMF_QWEN_CPU_EXPERTS`: only an expert's input and output cross the bus,
//! a few KB instead of its 5 MB), and the layer's sum takes both.

use super::*;
use crate::gpu_wgpu::nemotron::{ExpertCodec, NemoBlockDesc, NemoDesc};
use std::time::Instant;

const SRC: &str = include_str!("nemotron.cu");

#[derive(Clone, Copy)]
struct F {
    rms: cs::CUfunction,
    q8: cs::CUfunction,
    f32mv: cs::CUfunction,
    route: cs::CUfunction,
    scan: cs::CUfunction,
    gnorm: cs::CUfunction,
    attn: cs::CUfunction,
    merge: cs::CUfunction,
    bank4: cs::CUfunction,
    bank4p: cs::CUfunction,
    bank8: cs::CUfunction,
    deq8: cs::CUfunction,
    relu2: cs::CUfunction,
    conv_n: cs::CUfunction,
    ring_n: cs::CUfunction,
    scan_n: cs::CUfunction,
    bank4_n: cs::CUfunction,
    bank8_n: cs::CUfunction,
    scatter: cs::CUfunction,
    moe_sum: cs::CUfunction,
}

/// A prompt chunk's buffers (`pb` rows).
struct Pre {
    h: Buf,
    xn: Buf,
    zx: Buf,
    xbc: Buf,
    y: Buf,
    yg: Buf,
    q: Buf,
    att: Buf,
    part: Buf,
    lg: Buf,
    sel: Buf,
    sw: Buf,
    smid: Buf,
    mid: Buf,
    eo: Buf,
    ehost: Buf,
    ed_up: Buf,
    ed_dn: Buf,
    list: Buf,
    idx: Buf,
    /// a q8_2f matrix's rows widened to f32 for cuBLAS, a piece at a time
    deq: Buf,
}

/// The experts of one `nm_bank4` call: matrix addresses and the pick each
/// one answers for (`Ex` of `nemotron.cu`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Ex {
    w: [u64; 8],
    at: [i32; 8],
}

enum Blk {
    Mamba {
        norm: Buf,
        inp: Buf,
        out: Buf,
        cw: Buf,
        cb: Buf,
        par: Buf,
        gn: Buf,
        ring: Buf,
        st: Buf,
    },
    Attn {
        norm: Buf,
        q: Buf,
        k: Buf,
        v: Buf,
        o: Buf,
        kc: Buf,
        vc: Buf,
    },
    Moe {
        norm: Buf,
        router: Buf,
        bias: Buf,
        sh_up: Buf,
        sh_down: Buf,
        moe: usize,
    },
}

/// One MoE layer's arena: `slot_of[e]` is expert e's slot or `MISS`.
///
/// The arena is NemoChonk's decode cache (`update_cache_decode`): TinyLFU
/// counts with aging; a miss used at least `CMF_NEMO_CACHE_ADMIT` times
/// takes the slot of the least used expert idle for two visits, when it is
/// used more (or as much and that one is idle for 16), one copy a layer in
/// flight on the copy stream; the slot goes live once its copy is done.
struct Bank {
    buf: Option<Buf>,
    slot_of: Vec<u32>,
    /// the expert in each slot (`MISS`: none), its last visit
    res: Vec<u32>,
    last: Vec<u64>,
    freq: Vec<u16>,
    tick: u64,
    ops: u32,
    /// (expert, slot) of the copy in flight, done at `ev`
    pending: Option<(usize, usize)>,
    ev: cs::CUevent,
}

impl Bank {
    /// A finished copy's slot goes live.
    fn commit(&mut self) {
        if let Some((e, s)) = self.pending
            && unsafe { cs::cuEventQuery(self.ev) }.result().is_ok()
        {
            self.slot_of[e] = s as u32;
            self.res[s] = e as u32;
            self.pending = None;
        }
    }

    /// A visit: the picks counted (halved every `slots · 160` counts, at
    /// least 512), the held ones marked used.
    fn touch(&mut self, picks: &[i32]) {
        self.tick += 1;
        let ne = self.slot_of.len();
        for &p in picks {
            let e = (p.max(0) as usize).min(ne - 1);
            self.freq[e] = self.freq[e].saturating_add(1);
            let s = self.slot_of[e];
            if s != MISS {
                self.last[s as usize] = self.tick;
            }
        }
        self.ops += picks.len() as u32;
        if self.ops >= (self.res.len() as u32 * 160).max(512) {
            self.ops = 0;
            for f in &mut self.freq {
                *f >>= 1;
            }
        }
    }

    /// One promotion of the most used of `misses` whose file pages are
    /// pinned (`src`: its up and down matrices; `picked`: the visit's experts,
    /// kept): its two copies queued on `stream`.
    #[allow(clippy::too_many_arguments)]
    fn promote(
        &mut self,
        pins: &FilePins,
        srcs: &[[(usize, usize); 2]],
        up_pad: usize,
        misses: &[usize],
        picked: impl Fn(usize) -> bool,
        stride: usize,
        stream: cs::CUstream,
        admit: u16,
    ) -> Res<Option<(usize, usize)>> {
        if self.pending.is_some() || self.ev.is_null() {
            return Ok(None);
        }
        let Some(buf) = self.buf.as_ref() else { return Ok(None) };
        let Some(&m) = misses.iter().filter(|&&e| pins.has(srcs[e][0]) && pins.has(srcs[e][1])).max_by_key(|&&e| self.freq[e]) else {
            return Ok(None);
        };
        let [up, dn] = srcs[m];
        if self.freq[m] < admit {
            return Ok(None);
        }
        let tick = self.tick;
        let used = |s: usize| if self.res[s] == MISS { 0 } else { u32::from(self.freq[self.res[s] as usize]) + 1 };
        let Some(s) = (0..self.res.len())
            .filter(|&s| self.last[s] + 2 <= tick && (self.res[s] == MISS || !picked(self.res[s] as usize)))
            .min_by_key(|&s| (used(s), self.last[s]))
        else {
            return Ok(None);
        };
        if self.res[s] != MISS {
            let prev = self.res[s] as usize;
            let stale = tick.saturating_sub(self.last[s]) >= 16;
            if !(self.freq[m] > self.freq[prev] || (self.freq[m] == self.freq[prev] && stale)) {
                return Ok(None);
            }
            self.slot_of[prev] = MISS;
            self.res[s] = MISS;
        }
        let at = buf.ptr + (s * stride) as u64;
        pins.copy(at, up, stream)?;
        pins.copy(at + up_pad as u64, dn, stream)?;
        unsafe { cu::event::record(self.ev, stream) }.map_err(derr)?;
        self.last[s] = tick;
        self.pending = Some((m, s));
        Ok(Some((m, s)))
    }

    /// The copy in flight's slot goes live at once: the caller orders every
    /// reader after the copy on the stream (Qwen4's decode overlap).
    fn live(&mut self) {
        if let Some((e, s)) = self.pending.take() {
            self.slot_of[e] = s as u32;
            self.res[s] = e as u32;
        }
    }
}
const MISS: u32 = u32::MAX;

/// Page-locked host memory (the readbacks and the host's expert rows).
struct Pin {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for Pin {}
impl Pin {
    fn new(len: usize) -> Res<Self> {
        let ptr = unsafe { cu::malloc_host(len, 0) }.map_err(|e| format!("page-locked host memory of {len} bytes: {e:?}"))? as *mut u8;
        if ptr.is_null() {
            return Err("page-locked host memory: null".into());
        }
        Ok(Self { ptr, len })
    }
    /// A region of the block: the callers keep the regions apart, one writer
    /// each (the host or a copy the stream has finished).
    #[allow(clippy::mut_from_ref)]
    fn f32s(&self, off: usize, n: usize) -> &mut [f32] {
        assert!(off + n * 4 <= self.len && off.is_multiple_of(4));
        // SAFETY: inside the allocation, aligned; regions kept apart by the layout
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off) as *mut f32, n) }
    }
    #[allow(clippy::mut_from_ref)]
    fn i32s(&self, off: usize, n: usize) -> &mut [i32] {
        assert!(off + n * 4 <= self.len && off.is_multiple_of(4));
        // SAFETY: as `f32s`
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off) as *mut i32, n) }
    }
}
impl Drop for Pin {
    fn drop(&mut self) {
        let _ = unsafe { cu::free_host(self.ptr as *mut c_void) };
    }
}

#[derive(Default)]
struct Stats {
    steps: u64,
    picks: u64,
    misses: u64,
    /// misses of the decode steps that ran on the card
    bus: u64,
    promos: u64,
    staged: u64,
    host_s: f64,
    wait_s: f64,
    step_s: f64,
}

/// What computes the routed experts the arena does not hold: `(moe layer,
/// experts, rows of each, their normed input rows [Σ rows · hidden], out
/// [Σ rows · hidden])`, unweighted outputs.
pub(crate) type HostExperts<'a> = dyn FnMut(usize, &[usize], &[usize], &[f32], &mut [f32]) + 'a;

pub(crate) struct CudaNemo {
    f: F,
    hid: usize,
    vocab: usize,
    eps: f32,
    m_heads: usize,
    m_hd: usize,
    m_groups: usize,
    m_state: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    n_exp: usize,
    top_k: usize,
    inter: usize,
    sh_inter: usize,
    scale: f32,
    norm_topk: bool,
    inner: usize,
    cdim: usize,
    in_rows: usize,
    up_pad: usize,
    /// bytes a slot: up then down, each padded
    slot_stride: usize,
    /// the routed experts are q8_2f (else q4tp)
    q8x: bool,
    blocks: Vec<Blk>,
    banks: Vec<Bank>,
    fnorm: Buf,
    head: Buf,
    h: Buf,
    xn: Buf,
    zx: Buf,
    y: Buf,
    yg: Buf,
    qb: Buf,
    att: Buf,
    part: Buf,
    lg: Buf,
    sel: Buf,
    sw: Buf,
    smid: Buf,
    mid: Buf,
    eo: Buf,
    logits: Buf,
    pin: Pin,
    /// pinned layout (regions for `pb` rows): picks, normed rows, the host's
    /// expert rows, input rows, the host's expert inputs, expert
    /// descriptors, place lists, logits
    p_xn: usize,
    p_rows: usize,
    p_row: usize,
    p_hx: usize,
    p_ed: usize,
    p_list: usize,
    p_idx: usize,
    p_lg: usize,
    /// prompt rows a chunk, and the chunk's buffers
    pb: usize,
    pre: Pre,
    /// recorded after a MoE layer's readback of its picks
    picked: cs::CUevent,
    /// recorded after the copies of a step's misses that run on the card
    staged: cs::CUevent,
    bus_ratio: f32,
    /// the prompt's staging slots in two sides: a side's copies are done,
    /// the kernels that read it are done
    ready: [cs::CUevent; 2],
    freed: [cs::CUevent; 2],
    /// the cache's copies
    copy: cs::CUstream,
    admit: u16,
    /// every routed expert's up and down matrices in the mapped file
    /// `[moe][e]`, and their pages pinned where they lie
    srcs: Vec<Vec<[(usize, usize); 2]>>,
    pins: Option<FilePins>,
    /// a chunk's misses of at least `dma_min` rows copied from their pinned
    /// pages into these `stage_n` slots and run on the card (NemoChonk's
    /// prompt path: an expert crosses the bus once, not once a row)
    stage: Option<Buf>,
    stage_n: usize,
    dma_min: usize,
    /// Positions the card holds.
    pub pos: usize,
    kv_cap: usize,
    cap: usize,
    counts: Vec<u32>,
    held: usize,
    stats: Stats,
    /// Device bytes resident.
    pub bytes: u64,
    /// the file the pins and `srcs` point into, kept mapped until they are
    /// gone (declared after `pins`: dropped after them)
    _keep: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

impl Drop for CudaNemo {
    fn drop(&mut self) {
        if let Some(c) = ctx() {
            let _ = c.current();
        }
        let _ = unsafe { cs::cuEventDestroy_v2(self.picked) };
        for ev in [self.staged, self.ready[0], self.ready[1], self.freed[0], self.freed[1]] {
            let _ = unsafe { cs::cuEventDestroy_v2(ev) };
        }
        for b in &self.banks {
            if !b.ev.is_null() {
                let _ = unsafe { cs::cuEventDestroy_v2(b.ev) };
            }
        }
        let _ = unsafe { cu::stream::destroy(self.copy) };
    }
}

// SAFETY: the kernels' handles and the device addresses are used under the
// owner's lock, with the context made current on the calling thread first.
unsafe impl Send for CudaNemo {}

const ATT_SPLITS: usize = 64;

fn prof() -> bool {
    std::env::var("CMF_NEMO_PROF").as_deref() == Ok("1")
}

/// The bytes of a mapped file's range.
fn file_bytes((at, len): (usize, usize)) -> &'static [u8] {
    // SAFETY: a range of the model's mapped file, kept mapped by `CudaNemo::_keep`
    unsafe { std::slice::from_raw_parts(at as *const u8, len) }
}

/// The file pages of every routed expert pinned where they lie (Qwen4's
/// `Pins`: `cuMemHostRegister`, read-only, from a thread of its own, 1 GiB at
/// a time, in file order): the cache's copies and the prompt's staged
/// experts are each one DMA straight from the file, with no copy through the
/// host and no second copy of the experts in RAM. `upto` is the end of the
/// pinned span so far; unregistered on drop.
struct FilePins {
    /// the first pinned page: the pieces start at `lo + k · PIN_PIECE`
    lo: usize,
    upto: Arc<std::sync::atomic::AtomicUsize>,
    done: Arc<Mutex<Vec<usize>>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FilePins {
    fn start(lo: usize, hi: usize, keep: Arc<dyn std::any::Any + Send + Sync>) -> Option<Self> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let c = ctx()?;
        let (lo, hi) = (lo & !4095, (hi + 4095) & !4095);
        // pinned pages stay in RAM for good: a quarter of it (8 GB at least)
        // is left to everything else
        if let Some(total) = mem_total()
            && (hi - lo) as u64 > total.saturating_sub((total / 4).max(8 << 30))
        {
            tracing::info!(
                "nemotron cuda: the experts' {:.1} GB of file pages leave less than a quarter of the RAM; unpinned, the host's cores take the misses",
                (hi - lo) as f64 / 1e9
            );
            return None;
        }
        let upto = Arc::new(AtomicUsize::new(lo));
        let done = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (u2, d2, s2) = (upto.clone(), done.clone(), stop.clone());
        let thread = std::thread::Builder::new()
            .name("cmf-nemo-pin".into())
            .spawn(move || {
                let _keep = keep;
                if c.current().is_err() {
                    return;
                }
                let t0 = Instant::now();
                let mut at = lo;
                while at < hi && !s2.load(Ordering::Acquire) {
                    let n = (hi - at).min(PIN_PIECE);
                    // flag 8: the pages are read-only to the card
                    let rc = unsafe { cs::cuMemHostRegister_v2(at as *mut std::ffi::c_void, n, 8) };
                    if rc != cs::cudaError_enum::CUDA_SUCCESS {
                        tracing::warn!("nemotron cuda: pinning the experts' file pages stopped at {:.1} GB ({rc:?}); the host's cores take the rest", (at - lo) as f64 / 1e9);
                        break;
                    }
                    d2.lock().unwrap().push(at);
                    at += n;
                    u2.store(at, Ordering::Release);
                }
                tracing::info!("nemotron cuda: {:.1} GB of expert file pages pinned in {:.1}s", (at - lo) as f64 / 1e9, t0.elapsed().as_secs_f64());
            })
            .ok()?;
        Some(Self { lo, upto, done, stop, thread: Some(thread) })
    }

    /// Whether `(at, len)` lies in the pinned span.
    fn has(&self, (at, len): (usize, usize)) -> bool {
        at + len <= self.upto.load(std::sync::atomic::Ordering::Acquire)
    }

    /// `(at, len)` of the file to the card at `dst` on `stream`: a copy for
    /// each piece it lies in (the driver refuses one that spans two
    /// registrations).
    fn copy(&self, dst: u64, (at, len): (usize, usize), stream: cs::CUstream) -> Res<()> {
        let (mut a, end) = (at, at + len);
        while a < end {
            let piece_end = self.lo + ((a - self.lo) / PIN_PIECE + 1) * PIN_PIECE;
            let n = end.min(piece_end) - a;
            unsafe { cu::memcpy_htod_async(dst + (a - at) as u64, file_bytes((a, n)), stream) }.map_err(derr)?;
            a += n;
        }
        Ok(())
    }
}

/// The host's RAM (`/proc/meminfo`), where it can be read.
fn mem_total() -> Option<u64> {
    let m = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = m.lines().find_map(|l| l.strip_prefix("MemTotal:"))?.split_whitespace().next()?.parse::<u64>().ok()?;
    Some(kb * 1024)
}

/// The pieces the file pages are pinned in.
const PIN_PIECE: usize = 1 << 30;

impl Drop for FilePins {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        for &at in self.done.lock().unwrap().iter() {
            let _ = unsafe { cs::cuMemHostUnregister(at as *mut std::ffi::c_void) };
        }
    }
}

/// NemoChonk's decode cache over the arena (`CMF_NEMO_CACHE=0`: the arena
/// stays as placed).
fn cache_on() -> bool {
    std::env::var("CMF_NEMO_CACHE").as_deref() != Ok("0")
}

fn bank_pre() -> bool {
    std::env::var("CMF_NEMO_BANK").as_deref() != Ok("loop")
}

/// `CMF_NEMO_KT=chunk`: the kernel times of each full chunk of a prompt.
fn kt_chunk() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NEMO_KT").as_deref() == Ok("chunk"))
}

/// `CMF_NEMO_KT=<n>`: the kernel times of decode step n (the engine's
/// `kt_start` / `kt_stop` table).
fn kt_step() -> Option<u64> {
    static AT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *AT.get_or_init(|| std::env::var("CMF_NEMO_KT").ok().and_then(|v| v.trim().parse::<u64>().ok()))
}

/// Wait for the stream's work by asking the driver in a loop (Qwen4's
/// `CMF_QWEN_WAIT=poll`): a layer's wait is a few hundred microseconds.
fn wait(c: &Ctx) -> Res<()> {
    loop {
        match unsafe { cs::cuStreamQuery(c.stream) }.result() {
            Ok(()) => return Ok(()),
            Err(e) if e.0 == cs::CUresult::CUDA_ERROR_NOT_READY => std::hint::spin_loop(),
            Err(e) => return Err(derr(e)),
        }
    }
}

/// Wait for `ev` (recorded after a readback) by asking the driver in a loop:
/// the work queued behind it (the shared expert) runs on while the host
/// reads the picks.
fn wait_event(ev: cs::CUevent) -> Res<()> {
    loop {
        match unsafe { cs::cuEventQuery(ev) }.result() {
            Ok(()) => return Ok(()),
            Err(e) if e.0 == cs::CUresult::CUDA_ERROR_NOT_READY => std::hint::spin_loop(),
            Err(e) => return Err(derr(e)),
        }
    }
}

fn event() -> Res<cs::CUevent> {
    cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)
}

/// Whether the decoder fits these kernels.
pub(crate) fn admits(d: &NemoDesc) -> bool {
    let inner = d.m_heads * d.m_head_dim;
    d.m_head_dim == 64
        && d.m_state <= 256
        && d.m_state.is_multiple_of(4)
        && d.m_groups > 0
        && d.m_heads.is_multiple_of(d.m_groups)
        && d.hd == 128
        && d.nkv > 0
        && d.nh.is_multiple_of(d.nkv)
        && (d.nh / d.nkv).is_multiple_of(4)
        && d.n_exp <= 256
        && d.top_k <= 8
        && d.hidden.is_multiple_of(32)
        && d.moe_inter.is_multiple_of(32)
        && inner.is_multiple_of(16)
        && d.shared_inter.is_multiple_of(16)
        && d.hidden <= 8192
        && inner <= 8192
        && expert_q8(d).is_some()
}

/// Whether the routed experts are q8_2f (`Some(false)`: q4tp); `None` when
/// the layers mix the two.
fn expert_q8(d: &NemoDesc) -> Option<bool> {
    let mut codecs = d.blocks.iter().filter_map(|b| match b {
        NemoBlockDesc::Moe { codec, .. } => Some(*codec == ExpertCodec::Q8),
        _ => None,
    });
    let first = codecs.next().unwrap_or(false);
    codecs.all(|q| q == first).then_some(first)
}

fn up<T: Copy>(v: &[T], bytes: &mut u64) -> Res<Buf> {
    let b = Buf::from_slice(v)?;
    *bytes += b.bytes as u64;
    Ok(b)
}

fn zeros(n: usize, bytes: &mut u64) -> Res<Buf> {
    up(&vec![0f32; n], bytes)
}

impl CudaNemo {
    /// `keep` holds the mapped file the expert matrices of `d` lie in: with
    /// it, their pages are pinned for the decode cache and the prompt's
    /// staging (none: the arena stays as placed, the host takes every miss).
    pub(crate) fn build(d: &NemoDesc, keep: Option<Arc<dyn std::any::Any + Send + Sync>>) -> Res<Self> {
        let c = ctx().ok_or("no CUDA context")?;
        c.current()?;
        if !admits(d) {
            return Err("the decoder is outside the CUDA kernels' shapes".into());
        }
        let t0 = Instant::now();
        let module = compile(SRC, vec![format!("-DSQ={}", (d.m_state / 4).max(1))], c.arch)?;
        let f = F {
            rms: func(module, "nm_rms")?,
            q8: func(module, "nm_q8")?,
            f32mv: func(module, "nm_f32mv")?,
            route: func(module, "nm_route")?,
            scan: func(module, "nm_scan")?,
            gnorm: func(module, "nm_gnorm")?,
            attn: func(module, "nm_attn")?,
            merge: func(module, "nm_attn_merge")?,
            bank4: func(module, "nm_bank4")?,
            bank4p: func(module, "nm_bank4p")?,
            bank8: func(module, "nm_bank8")?,
            deq8: func(module, "nm_deq8")?,
            relu2: func(module, "nm_relu2")?,
            conv_n: func(module, "nm_conv_n")?,
            ring_n: func(module, "nm_ring_n")?,
            scan_n: func(module, "nm_scan_n")?,
            bank4_n: func(module, "nm_bank4_n")?,
            bank8_n: func(module, "nm_bank8_n")?,
            scatter: func(module, "nm_scatter")?,
            moe_sum: func(module, "nm_moe_sum_n")?,
        };
        let hid = d.hidden;
        let inner = d.m_heads * d.m_head_dim;
        let cdim = inner + 2 * d.m_groups * d.m_state;
        let in_rows = inner + cdim + d.m_heads;
        let kvw = d.nkv * d.hd;
        let cap = d.cap.max(64);
        let kv_cap = cap.min(4096);
        let mut bytes = 0u64;
        let mut blocks = Vec::with_capacity(d.blocks.len());
        let mut moe_n = 0usize;
        let (mut up_bytes, mut down_bytes) = (0usize, 0usize);
        for b in &d.blocks {
            blocks.push(match b {
                NemoBlockDesc::Mamba { norm, in_proj, out_proj, conv_w, conv_b, par, gnorm } => Blk::Mamba {
                    norm: up(norm, &mut bytes)?,
                    inp: up(in_proj, &mut bytes)?,
                    out: up(out_proj, &mut bytes)?,
                    cw: up(conv_w, &mut bytes)?,
                    cb: up(conv_b, &mut bytes)?,
                    par: up(par, &mut bytes)?,
                    gn: up(gnorm, &mut bytes)?,
                    ring: zeros(3 * cdim, &mut bytes)?,
                    st: zeros(d.m_heads * d.m_head_dim * d.m_state, &mut bytes)?,
                },
                NemoBlockDesc::Attn { norm, q, k, v, o } => Blk::Attn {
                    norm: up(norm, &mut bytes)?,
                    q: up(q, &mut bytes)?,
                    k: up(k, &mut bytes)?,
                    v: up(v, &mut bytes)?,
                    o: up(o, &mut bytes)?,
                    kc: Buf::direct(kv_cap * kvw * 4)?,
                    vc: Buf::direct(kv_cap * kvw * 4)?,
                },
                NemoBlockDesc::Moe { norm, router, bias, up: ups, down: downs, sh_up, sh_down, .. } => {
                    let (u, dn) = (ups.first().ok_or("no experts")?.len(), downs.first().ok_or("no experts")?.len());
                    if ups.len() != d.n_exp || downs.len() != d.n_exp || ups.iter().any(|m| m.len() != u) || downs.iter().any(|m| m.len() != dn) {
                        return Err("experts of unequal sizes".into());
                    }
                    (up_bytes, down_bytes) = (u, dn);
                    moe_n += 1;
                    Blk::Moe {
                        norm: up(norm, &mut bytes)?,
                        router: up(router, &mut bytes)?,
                        bias: up(bias, &mut bytes)?,
                        sh_up: up(sh_up, &mut bytes)?,
                        sh_down: up(sh_down, &mut bytes)?,
                        moe: moe_n - 1,
                    }
                }
            });
        }
        bytes += 2 * (kv_cap * kvw * 4 * blocks.iter().filter(|b| matches!(b, Blk::Attn { .. })).count()) as u64;
        let fnorm = up(d.final_norm, &mut bytes)?;
        let head = up(d.lm_head, &mut bytes)?;
        let k = d.top_k;
        let h = zeros(hid, &mut bytes)?;
        let xn = zeros(hid, &mut bytes)?;
        let zx = zeros(in_rows, &mut bytes)?;
        let y = zeros(inner, &mut bytes)?;
        let yg = zeros(inner, &mut bytes)?;
        let qb = zeros(d.nh * d.hd, &mut bytes)?;
        let att = zeros(d.nh * d.hd, &mut bytes)?;
        let part = zeros(ATT_SPLITS * 8 * d.nh * (d.hd + 2), &mut bytes)?;
        let lg = zeros(d.n_exp.max(64), &mut bytes)?;
        let sel = up(&[0i32; 16], &mut bytes)?;
        let sw = zeros(16, &mut bytes)?;
        let smid = zeros(d.shared_inter, &mut bytes)?;
        let mid = zeros(k * d.moe_inter, &mut bytes)?;
        let eo = zeros(k * hid, &mut bytes)?;
        let logits = zeros(d.vocab, &mut bytes)?;
        // a prompt's chunk: `CMF_NEMO_CUDA_PB` rows (default 1024)
        let pb = std::env::var("CMF_NEMO_CUDA_PB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1024).clamp(1, 2048);
        let pk = pb * k;
        let att_splits = 1usize;
        let pre = Pre {
            h: zeros(pb * hid, &mut bytes)?,
            xn: zeros(pb * hid, &mut bytes)?,
            zx: zeros(pb * in_rows, &mut bytes)?,
            xbc: zeros(pb * cdim, &mut bytes)?,
            y: zeros(pb * inner, &mut bytes)?,
            yg: zeros(pb * inner, &mut bytes)?,
            q: zeros(pb * d.nh * d.hd, &mut bytes)?,
            att: zeros(pb * d.nh * d.hd, &mut bytes)?,
            part: zeros(pb * att_splits * 8 * d.nh * (d.hd + 2), &mut bytes)?,
            lg: zeros(pb * d.n_exp, &mut bytes)?,
            sel: up(&vec![0i32; pk], &mut bytes)?,
            sw: zeros(pk, &mut bytes)?,
            smid: zeros(pb * d.shared_inter, &mut bytes)?,
            mid: zeros(pk * d.moe_inter, &mut bytes)?,
            eo: zeros(pk * hid, &mut bytes)?,
            ehost: zeros(pk * hid, &mut bytes)?,
            ed_up: up(&vec![0u8; d.n_exp * 16], &mut bytes)?,
            ed_dn: up(&vec![0u8; d.n_exp * 16], &mut bytes)?,
            list: up(&vec![0i32; pk], &mut bytes)?,
            idx: up(&vec![0i32; pk], &mut bytes)?,
            deq: Buf::direct(32 << 20)?,
        };
        bytes += 32 << 20;
        // pinned, regions for pb rows: picks, normed rows, host rows, input
        // rows, host inputs, descriptors, lists, logits
        let r = |n: usize| (n * 4).div_ceil(256) * 256;
        let p_xn = r(pk);
        let p_rows = p_xn + r(pb * hid);
        let p_row = p_rows + r(pk * hid);
        let p_hx = p_row + r(pb * hid);
        let p_ed = p_hx + r(pk * hid);
        let p_list = p_ed + r(2 * d.n_exp * 4);
        let p_idx = p_list + r(pk);
        let p_lg = p_idx + r(pk);
        let pin = Pin::new(p_lg + d.vocab * 4)?;

        // the routed experts: as many slots as the card's room allows
        let pad = |n: usize| n.div_ceil(256) * 256 + 256;
        let (up_pad, down_pad) = (pad(up_bytes), pad(down_bytes));
        let per = up_pad + down_pad;
        // the prompt's staging slots (`CMF_NEMO_STAGE`, default 16; 0: none),
        // when the experts' pages can be pinned
        let pin_on = cache_on() && keep.is_some();
        let stage_n = if pin_on {
            std::env::var("CMF_NEMO_STAGE").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(16).min(d.n_exp)
        } else {
            0
        };
        let stage = if stage_n > 0 { Some(Buf::direct(stage_n * per)?) } else { None };
        bytes += (stage_n * per) as u64;
        let reserve: usize = std::env::var("CMF_NEMO_CUDA_RESERVE_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(768) << 20;
        let free = card_free().saturating_sub(reserve);
        let room = match std::env::var("CMF_NEMO_EXPERT_GB").ok().and_then(|v| v.trim().parse::<f64>().ok()) {
            Some(gb) => ((gb * 1e9) as usize).min(free),
            None => free,
        };
        let total = (room / per.max(1)).min(moe_n * d.n_exp);
        let slots: Vec<usize> = match d.route_counts.as_ref().filter(|c| c.len() == moe_n * d.n_exp) {
            Some(cn) => crate::gpu_wgpu::nemotron::slots_by_use(cn, moe_n, d.n_exp, total, 0, d.n_exp),
            None => (0..moe_n).map(|l| total / moe_n.max(1) + usize::from(l < total % moe_n.max(1))).collect(),
        };
        // every expert's matrices in the file, for the cache (`CMF_NEMO_CACHE=0`:
        // none) and the prompt's staging
        let mut srcs: Vec<Vec<[(usize, usize); 2]>> = Vec::new();
        let mut banks = Vec::with_capacity(moe_n);
        let mut held = 0usize;
        let mut mi = 0usize;
        for b in &d.blocks {
            let NemoBlockDesc::Moe { up: ups, down: downs, hot, .. } = b else { continue };
            let n = slots[mi].min(d.n_exp);
            let mut order: Vec<usize> = hot.clone().unwrap_or_default();
            order.retain(|&e| e < d.n_exp);
            for e in 0..d.n_exp {
                if !order.contains(&e) {
                    order.push(e);
                }
            }
            let mut slot_of = vec![MISS; d.n_exp];
            let buf = if n > 0 {
                let buf = Buf::direct(n * per)?;
                for (s, &e) in order.iter().take(n).enumerate() {
                    let at = buf.ptr + (s * per) as u64;
                    unsafe { htod(at, ups[e]) }?;
                    unsafe { htod(at + up_pad as u64, downs[e]) }?;
                    slot_of[e] = s as u32;
                }
                bytes += (n * per) as u64;
                Some(buf)
            } else {
                None
            };
            held += n;
            let mut res = vec![MISS; n];
            for (s, &e) in order.iter().take(n).enumerate() {
                res[s] = e as u32;
            }
            srcs.push(ups.iter().zip(downs.iter()).map(|(u, dn)| [(u.as_ptr() as usize, u.len()), (dn.as_ptr() as usize, dn.len())]).collect());
            let ev = if pin_on && n > 0 {
                cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?
            } else {
                std::ptr::null_mut()
            };
            banks.push(Bank {
                buf,
                slot_of,
                res,
                last: vec![0; n],
                freq: vec![0; d.n_exp],
                tick: 0,
                ops: 0,
                pending: None,
                ev,
            });
            mi += 1;
        }
        tracing::info!(
            "nemotron cuda: {:.2} GB resident, {held} of {} routed experts on the card ({:.1} GB), {:.1}s",
            bytes as f64 / 1e9,
            moe_n * d.n_exp,
            (held * per) as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
        // the experts' pages, pinned from a thread while the model answers
        let pins = if pin_on {
            let all = srcs.iter().flatten().flatten();
            let lo = all.clone().map(|&(a, _)| a).min().unwrap_or(0);
            let hi = all.map(|&(a, n)| a + n).max().unwrap_or(0);
            keep.clone().and_then(|k| FilePins::start(lo, hi, k))
        } else {
            None
        };
        Ok(Self {
            srcs,
            pins,
            _keep: keep,
            f,
            hid,
            vocab: d.vocab,
            eps: d.eps,
            m_heads: d.m_heads,
            m_hd: d.m_head_dim,
            m_groups: d.m_groups,
            m_state: d.m_state,
            nh: d.nh,
            nkv: d.nkv,
            hd: d.hd,
            n_exp: d.n_exp,
            top_k: k,
            inter: d.moe_inter,
            sh_inter: d.shared_inter,
            scale: d.route_scale,
            norm_topk: d.norm_topk,
            inner,
            cdim,
            in_rows,
            up_pad,
            slot_stride: per,
            q8x: expert_q8(d) == Some(true),
            blocks,
            banks,
            fnorm,
            head,
            h,
            xn,
            zx,
            y,
            yg,
            qb,
            att,
            part,
            lg,
            sel,
            sw,
            smid,
            mid,
            eo,
            logits,
            pin,
            p_xn,
            p_rows,
            p_row,
            p_hx,
            p_ed,
            p_list,
            p_idx,
            p_lg,
            pb,
            pre,
            picked: event()?,
            staged: event()?,
            ready: [event()?, event()?],
            freed: [event()?, event()?],
            bus_ratio: std::env::var("CMF_NEMO_BUS_RATIO").ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(1.5),
            copy: cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?,
            admit: std::env::var("CMF_NEMO_CACHE_ADMIT").ok().and_then(|v| v.trim().parse::<u16>().ok()).unwrap_or(2).clamp(1, 8),
            stage,
            stage_n,
            dma_min: std::env::var("CMF_NEMO_PB_DMA_MIN").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(2).max(1),
            pos: 0,
            kv_cap,
            cap,
            counts: vec![0; moe_n * d.n_exp],
            held,
            stats: Stats::default(),
            bytes,
        })
    }

    /// Whether every routed expert is on the card.
    pub(crate) fn full(&self) -> bool {
        self.held == self.counts.len()
    }

    /// The routing counts since the build, `[moe · n_exp]`.
    pub(crate) fn route_counts(&self) -> &[u32] {
        &self.counts
    }

    /// Forget the sequence: zero state, position 0.
    pub(crate) fn reset(&mut self) -> bool {
        let Some(c) = ctx() else { return false };
        if c.current().is_err() {
            return false;
        }
        let r: Res<()> = (|| {
            for b in &self.blocks {
                if let Blk::Mamba { ring, st, .. } = b {
                    unsafe {
                        cu::memset_d8_async(ring.ptr, 0, ring.bytes, c.stream).map_err(derr)?;
                        cu::memset_d8_async(st.ptr, 0, st.bytes, c.stream).map_err(derr)?;
                    }
                }
            }
            c.sync()
        })();
        self.pos = 0;
        r.is_ok()
    }

    /// The routed experts `up` / `dn` name (`n` of them) for one row on the
    /// card: `mid = relu²(up · xn)`, `eo = down · mid`, each at its pick.
    #[allow(clippy::too_many_arguments)]
    fn bank_step(&self, c: &Ctx, up: Ex, dn: Ex, n: usize, xn: u64, mid: u64, eo: u64) -> Res<()> {
        if n == 0 {
            return Ok(());
        }
        let (hid, inter) = (self.hid, self.inter);
        // q8_2f: 16 rows a block, widths in columns; q4tp: 32 rows, widths in
        // groups of 32, every load of a warp first when the rows are short
        // (`CMF_NEMO_BANK=loop`: the plain loop)
        let (f, rows, w_up, w_dn) = if self.q8x {
            (self.f.bank8, 16, hid, inter)
        } else if (hid / 32).max(inter / 32) <= 96 && bank_pre() {
            (self.f.bank4p, 32, hid / 32, inter / 32)
        } else {
            (self.f.bank4, 32, hid / 32, inter / 32)
        };
        unsafe {
            c.launch(
                f,
                (inter.div_ceil(rows) as u32, n as u32),
                256,
                hid * 4,
                kargs!(up, xn, 0i32, mid, inter as i32, inter as i32, w_up as i32, 1i32, 1i32),
            )?;
            c.launch(
                f,
                (hid.div_ceil(rows) as u32, n as u32),
                256,
                inter * 4,
                kargs!(dn, mid, inter as i32, eo, hid as i32, hid as i32, w_dn as i32, 0i32, 1i32),
            )
        }
    }

    /// Of `m` misses of a layer's step, how many cross the bus to the card
    /// while the host computes the others: the split that ends first, an
    /// expert over the bus taking `CMF_NEMO_BUS_RATIO` of the host's time for
    /// one (0: none).
    fn bus_share(&self, m: usize) -> usize {
        if self.bus_ratio <= 0.0 {
            return 0;
        }
        let end = |d: usize| ((m - d) as f32).max(d as f32 * self.bus_ratio);
        (0..=m).min_by(|&a, &b| end(a).total_cmp(&end(b))).unwrap_or(0)
    }

    fn q8(&self, c: &Ctx, w: u64, rows: usize, cols: usize, x: u64, y: u64, epi: i32) -> Res<()> {
        let rpw = if rows >= 32768 { 8 } else if rows >= 8192 { 2 } else { 1 };
        let blocks = rows.div_ceil(16 * rpw);
        let (eo, sw, k) = (self.eo.ptr, self.sw.ptr, self.top_k as i32);
        unsafe {
            c.launch(
                self.f.q8,
                (blocks as u32, 1),
                256,
                cols * 4,
                kargs!(w, x, y, rows as i32, cols as i32, rpw as i32, epi, eo, sw, k),
            )
        }
    }

    fn rms(&self, c: &Ctx, h: u64, w: u64, y: u64) -> Res<()> {
        unsafe { c.launch(self.f.rms, (1, 1), 256, 0, kargs!(h, w, y, self.hid as i32, self.eps)) }
    }

    /// The KV rows for `need` positions (doubling, the rows so far copied).
    fn grow_kv(&mut self, c: &Ctx, need: usize) -> Res<()> {
        if need <= self.kv_cap {
            return Ok(());
        }
        if need > self.cap {
            return Err(format!("nemotron cuda: position {need} past the context of {}", self.cap));
        }
        let cap = (self.kv_cap * 2).max(need).min(self.cap);
        let kvw = self.nkv * self.hd;
        let keep = self.pos * kvw * 4;
        for b in self.blocks.iter_mut() {
            if let Blk::Attn { kc, vc, .. } = b {
                let (nk, nv) = (Buf::direct(cap * kvw * 4)?, Buf::direct(cap * kvw * 4)?);
                if keep > 0 {
                    unsafe {
                        cu::memcpy_dtod_async(nk.ptr, kc.ptr, keep, c.stream).map_err(derr)?;
                        cu::memcpy_dtod_async(nv.ptr, vc.ptr, keep, c.stream).map_err(derr)?;
                    }
                }
                c.sync()?;
                *kc = nk;
                *vc = nv;
            }
        }
        self.bytes += (2 * (cap - self.kv_cap) * kvw * 4) as u64;
        self.kv_cap = cap;
        Ok(())
    }

    /// One position: `row` (the input embedding) through every block; the
    /// logits into `out` when `head`.
    fn step(&mut self, c: &Ctx, row: &[f32], out: Option<&mut Vec<f32>>, host: &mut HostExperts) -> Res<()> {
        let t_step = Instant::now();
        let hid = self.hid;
        if row.len() != hid {
            return Err("nemotron cuda: a row of the wrong width".into());
        }
        self.grow_kv(c, self.pos + 1)?;
        let kt = kt_step() == Some(self.stats.steps);
        if kt {
            c.sync()?;
            kt_start();
        }
        let pos = self.pos;
        let prow = self.pin.f32s(self.p_row, hid);
        prow.copy_from_slice(row);
        unsafe { cu::memcpy_htod_async(self.h.ptr, &*prow, c.stream) }.map_err(derr)?;
        let (h, xn) = (self.h.ptr, self.xn.ptr);
        let kvw = self.nkv * self.hd;
        for bi in 0..self.blocks.len() {
            match &self.blocks[bi] {
                Blk::Mamba { norm, inp, out, cw, cb, par, gn, ring, st } => {
                    let (inner, cdim) = (self.inner, self.cdim);
                    self.rms(c, h, norm.ptr, xn)?;
                    self.q8(c, inp.ptr, self.in_rows, hid, xn, self.zx.ptr, 0)?;
                    let (zx, y, yg) = (self.zx.ptr, self.y.ptr, self.yg.ptr);
                    unsafe {
                        c.launch(
                            self.f.scan,
                            (self.m_heads as u32, 1),
                            256,
                            0,
                            kargs!(
                                zx,
                                cw.ptr,
                                cb.ptr,
                                ring.ptr,
                                st.ptr,
                                par.ptr,
                                y,
                                inner as i32,
                                (inner + cdim) as i32,
                                self.m_groups as i32,
                                self.m_state as i32,
                                (self.m_heads / self.m_groups) as i32,
                                self.m_hd as i32,
                                self.m_heads as i32,
                                cdim as i32
                            ),
                        )
                    }?;
                    let gs = inner / self.m_groups;
                    unsafe {
                        c.launch(
                            self.f.gnorm,
                            (self.m_groups as u32, 1),
                            256,
                            0,
                            kargs!(y, zx, gn.ptr, yg, gs as i32, self.eps, ring.ptr, inner as i32, cdim as i32, cdim as i32, inner as i32, self.in_rows as i32),
                        )
                    }?;
                    self.q8(c, out.ptr, hid, inner, yg, h, 2)?;
                }
                Blk::Attn { norm, q, k, v, o, kc, vc } => {
                    let (nh, hd, nkv) = (self.nh, self.hd, self.nkv);
                    self.rms(c, h, norm.ptr, xn)?;
                    self.q8(c, q.ptr, nh * hd, hid, xn, self.qb.ptr, 0)?;
                    self.q8(c, k.ptr, kvw, hid, xn, kc.ptr + (pos * kvw * 4) as u64, 0)?;
                    self.q8(c, v.ptr, kvw, hid, xn, vc.ptr + (pos * kvw * 4) as u64, 0)?;
                    let npos = pos + 1;
                    let splits = npos.div_ceil(64).clamp(1, ATT_SPLITS);
                    let scale = 1.0f32 / (hd as f32).sqrt();
                    let (qb, part, att) = (self.qb.ptr, self.part.ptr, self.att.ptr);
                    unsafe {
                        c.launch_3d(
                            self.f.attn,
                            ((nh / 4) as u32, splits as u32, 1),
                            256,
                            0,
                            kargs!(qb, kc.ptr, vc.ptr, part, nh as i32, nkv as i32, hd as i32, pos as i32, scale),
                        )
                    }?;
                    unsafe { c.launch(self.f.merge, (nh as u32, 1), hd as u32, 0, kargs!(part, att, nh as i32, hd as i32, splits as i32)) }?;
                    self.q8(c, o.ptr, hid, nh * hd, att, h, 2)?;
                }
                Blk::Moe { norm, router, bias, sh_up, sh_down, moe } => {
                    let moe = *moe;
                    let sh_down = sh_down.ptr;
                    let (k, ne) = (self.top_k, self.n_exp);
                    self.rms(c, h, norm.ptr, xn)?;
                    let (lg, sel, sw) = (self.lg.ptr, self.sel.ptr, self.sw.ptr);
                    unsafe { c.launch(self.f.f32mv, (ne.div_ceil(8) as u32, 1), 256, 0, kargs!(router.ptr, xn, lg, ne as i32, hid as i32)) }?;
                    unsafe {
                        c.launch(
                            self.f.route,
                            (1, 1),
                            256,
                            0,
                            kargs!(lg, bias.ptr, ne as i32, k as i32, self.scale, i32::from(self.norm_topk), sel, sw),
                        )
                    }?;
                    // the picks and the normed row to the host; the shared expert's
                    // up projection runs while the host reads them
                    let picks = self.pin.i32s(0, k);
                    let xh = self.pin.f32s(self.p_xn, hid);
                    unsafe {
                        cu::memcpy_dtoh_async(&mut *picks, sel, c.stream).map_err(derr)?;
                        cu::memcpy_dtoh_async(&mut *xh, xn, c.stream).map_err(derr)?;
                        cu::event::record(self.picked, c.stream).map_err(derr)?;
                    }
                    self.q8(c, sh_up.ptr, self.sh_inter, hid, xn, self.smid.ptr, 1)?;
                    let tw = Instant::now();
                    wait_event(self.picked)?;
                    self.stats.wait_s += tw.elapsed().as_secs_f64();
                    self.banks[moe].commit();
                    self.banks[moe].touch(picks);
                    let bank = &self.banks[moe];
                    let (mut ex_up, mut ex_dn) = (Ex::default(), Ex::default());
                    let mut n_held = 0usize;
                    let mut miss: Vec<(usize, usize)> = Vec::new();
                    // the misses that come over the bus and run on the card
                    let (mut bus_up, mut bus_dn, mut n_bus) = (Ex::default(), Ex::default(), 0usize);
                    for (i, &e) in picks.iter().enumerate() {
                        let e = (e.max(0) as usize).min(ne - 1);
                        self.counts[moe * ne + e] += 1;
                        match (bank.slot_of[e], bank.buf.as_ref()) {
                            (s, Some(b)) if s != MISS => {
                                let at = b.ptr + (s as usize * self.slot_stride) as u64;
                                ex_up.w[n_held] = at;
                                ex_dn.w[n_held] = at + self.up_pad as u64;
                                ex_up.at[n_held] = i as i32;
                                ex_dn.at[n_held] = i as i32;
                                n_held += 1;
                            }
                            _ => miss.push((i, e)),
                        }
                    }
                    self.stats.picks += k as u64;
                    self.stats.misses += miss.len() as u64;
                    if !miss.is_empty()
                        && let Some(pins) = self.pins.as_ref()
                    {
                        let es: Vec<usize> = miss.iter().map(|&(_, e)| e).collect();
                        let (stride, copy, admit, up_pad) = (self.slot_stride, self.copy, self.admit, self.up_pad);
                        let want = self.bus_share(miss.len());
                        let moved = self.banks[moe].promote(pins, &self.srcs[moe], up_pad, &es, |e| picks.iter().any(|&p| p as usize == e), stride, copy, admit)?;
                        self.stats.promos += u64::from(moved.is_some());
                        // the promoted miss runs from its slot this very step,
                        // more of them from the staging slots
                        let mut take = |e: usize, at: u64, miss: &mut Vec<(usize, usize)>| {
                            if let Some(j) = miss.iter().position(|&(_, m)| m == e) {
                                let (i, _) = miss.remove(j);
                                bus_up.w[n_bus] = at;
                                bus_dn.w[n_bus] = at + up_pad as u64;
                                bus_up.at[n_bus] = i as i32;
                                bus_dn.at[n_bus] = i as i32;
                                n_bus += 1;
                            }
                        };
                        if want > 0
                            && let Some((e, s)) = moved
                            && let Some(b) = self.banks[moe].buf.as_ref()
                        {
                            take(e, b.ptr + (s * stride) as u64, &mut miss);
                            self.banks[moe].live();
                        }
                        if let Some(st) = self.stage.as_ref() {
                            for j in usize::from(moved.is_some())..want.min(self.stage_n) {
                                let Some(&(_, e)) = miss.iter().rev().find(|&&(_, e)| pins.has(self.srcs[moe][e][0]) && pins.has(self.srcs[moe][e][1])) else {
                                    break;
                                };
                                let at = st.ptr + (j * stride) as u64;
                                pins.copy(at, self.srcs[moe][e][0], copy)?;
                                pins.copy(at + up_pad as u64, self.srcs[moe][e][1], copy)?;
                                take(e, at, &mut miss);
                            }
                        }
                        if n_bus > 0 {
                            self.stats.bus += n_bus as u64;
                            unsafe { cu::event::record(self.staged, copy) }.map_err(derr)?;
                        }
                    }
                    let (mid, eo) = (self.mid.ptr, self.eo.ptr);
                    self.bank_step(c, ex_up, ex_dn, n_held, xn, mid, eo)?;
                    if n_bus > 0 {
                        unsafe { cs::cuStreamWaitEvent(c.stream, self.staged, 0) }.result().map_err(derr)?;
                        self.bank_step(c, bus_up, bus_dn, n_bus, xn, mid, eo)?;
                    }
                    if !miss.is_empty() {
                        // the card runs the held experts meanwhile
                        let th = Instant::now();
                        let es: Vec<usize> = miss.iter().map(|&(_, e)| e).collect();
                        let rows = self.pin.f32s(self.p_rows, miss.len() * hid);
                        let xs = self.pin.f32s(self.p_hx, miss.len() * hid);
                        for x in xs.chunks_exact_mut(hid) {
                            x.copy_from_slice(xh);
                        }
                        host(moe, &es, &vec![1; es.len()], &*xs, rows);
                        for (j, &(i, _)) in miss.iter().enumerate() {
                            let r = &rows[j * hid..(j + 1) * hid];
                            unsafe { cu::memcpy_htod_async(eo + (i * hid * 4) as u64, r, c.stream) }.map_err(derr)?;
                        }
                        self.stats.host_s += th.elapsed().as_secs_f64();
                    }
                    self.q8(c, sh_down, hid, self.sh_inter, self.smid.ptr, h, 3)?;
                }
            }
        }
        if let Some(out) = out {
            self.rms(c, h, self.fnorm.ptr, xn)?;
            self.q8(c, self.head.ptr, self.vocab, hid, xn, self.logits.ptr, 0)?;
            let lh = self.pin.f32s(self.p_lg, self.vocab);
            unsafe { cu::memcpy_dtoh_async(&mut *lh, self.logits.ptr, c.stream) }.map_err(derr)?;
            wait(c)?;
            out.clear();
            out.extend_from_slice(lh);
        }
        if kt {
            c.sync()?;
            kt_stop_as("nemotron cuda");
            eprintln!("nemotron cuda: step {} at position {} took {:.2} ms", self.stats.steps, self.pos, t_step.elapsed().as_secs_f64() * 1e3);
        }
        self.pos += 1;
        self.stats.steps += 1;
        self.stats.step_s += t_step.elapsed().as_secs_f64();
        if prof() && self.stats.steps.is_multiple_of(64) {
            let s = &self.stats;
            eprintln!(
                "nemotron cuda: {} steps, {:.2} ms a step: misses {}/{} ({:.1} %, {} copied in, {} run over the bus), host experts {:.2} ms, waits {:.2} ms a step",
                s.steps,
                s.step_s * 1e3 / s.steps as f64,
                s.misses,
                s.picks,
                100.0 * s.misses as f64 / s.picks.max(1) as f64,
                s.promos,
                s.bus,
                s.host_s * 1e3 / s.steps as f64,
                s.wait_s * 1e3 / s.steps as f64
            );
        }
        Ok(())
    }

    /// `rows` (input embeddings) through the card, no readback.
    pub(crate) fn feed(&mut self, rows: &[f32], host: &mut HostExperts) -> bool {
        let Some(c) = ctx() else { return false };
        if c.current().is_err() || !rows.len().is_multiple_of(self.hid) {
            return false;
        }
        // a chunk of fewer rows than `CMF_NEMO_CUDA_PB_MIN` (default 8) goes
        // a position at a time: a chunk widens every dense matrix once
        let min = std::env::var("CMF_NEMO_CUDA_PB_MIN").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(8);
        for ch in rows.chunks(self.pb * self.hid) {
            let n = ch.len() / self.hid;
            let r = if n >= min.max(2) {
                self.chunk(c, ch, host)
            } else {
                ch.chunks_exact(self.hid).try_for_each(|r| self.step(c, r, None, host))
            };
            if let Err(e) = r {
                tracing::error!("nemotron cuda: {e}");
                return false;
            }
        }
        true
    }

    /// `y[n][ldc] (+)= x[n][cols] · Wᵀ` for a q8_2f `W [rows][cols]`: its
    /// rows widened to f32 a piece at a time, cuBLAS's f32 GEMM on each.
    #[allow(clippy::too_many_arguments)]
    fn gemm_q8(&self, c: &Ctx, w: u64, rows: usize, cols: usize, x: u64, n: usize, y: u64, ldc: usize, beta: f32) -> Res<()> {
        let deq = self.pre.deq.ptr;
        let piece = (self.pre.deq.bytes / (cols * 4)).clamp(1, rows);
        let mut lo = 0usize;
        while lo < rows {
            let m = piece.min(rows - lo);
            let blocks = (m * cols).div_ceil(256).min(8192) as u32;
            unsafe { c.launch(self.f.deq8, (blocks, 1), 256, 0, kargs!(w, deq, rows as i32, cols as i32, lo as i32, m as i32)) }?;
            unsafe { c.gemm(true, false, m, n, cols, 1.0, deq, cols, x, cols, beta, y + (lo * 4) as u64, ldc, Gemm::F32) }?;
            lo += m;
        }
        Ok(())
    }

    /// A prompt's chunk of `rows` (n ≤ pb input embeddings) through every
    /// block, no readback.
    fn chunk(&mut self, c: &Ctx, rows: &[f32], host: &mut HostExperts) -> Res<()> {
        let t_chunk = Instant::now();
        let hid = self.hid;
        let n = rows.len() / hid;
        if n == 0 || n > self.pb || rows.len() != n * hid {
            return Err("nemotron cuda: a chunk of the wrong size".into());
        }
        self.grow_kv(c, self.pos + n)?;
        let kt = n == self.pb && kt_chunk();
        if kt {
            c.sync()?;
            kt_start();
        }
        let pos = self.pos;
        let pin_in = self.pin.f32s(self.p_row, n * hid);
        pin_in.copy_from_slice(rows);
        let pr = &self.pre;
        let (h, xn) = (pr.h.ptr, pr.xn.ptr);
        unsafe { cu::memcpy_htod_async(h, &*pin_in, c.stream) }.map_err(derr)?;
        let kvw = self.nkv * self.hd;
        let (inner, cdim, zs) = (self.inner, self.cdim, self.in_rows);
        let rms = |norm: u64| unsafe { c.launch(self.f.rms, (n as u32, 1), 256, 0, kargs!(h, norm, xn, hid as i32, self.eps)) };
        for bi in 0..self.blocks.len() {
            match &self.blocks[bi] {
                Blk::Mamba { norm, inp, out, cw, cb, par, gn, ring, st } => {
                    rms(norm.ptr)?;
                    self.gemm_q8(c, inp.ptr, zs, hid, xn, n, pr.zx.ptr, zs, 0.0)?;
                    let (zx, xbc, y, yg) = (pr.zx.ptr, pr.xbc.ptr, pr.y.ptr, pr.yg.ptr);
                    let cb4 = cdim.div_ceil(256) as u32;
                    unsafe {
                        c.launch(
                            self.f.conv_n,
                            (cb4, n as u32),
                            256,
                            0,
                            kargs!(zx, cw.ptr, cb.ptr, ring.ptr, xbc, n as i32, inner as i32, cdim as i32, zs as i32),
                        )
                    }?;
                    unsafe { c.launch(self.f.ring_n, (cb4, 1), 256, 0, kargs!(zx, ring.ptr, n as i32, inner as i32, cdim as i32, zs as i32)) }?;
                    unsafe {
                        c.launch(
                            self.f.scan_n,
                            (self.m_heads as u32, 1),
                            256,
                            0,
                            kargs!(
                                zx,
                                xbc,
                                st.ptr,
                                par.ptr,
                                y,
                                n as i32,
                                inner as i32,
                                (inner + cdim) as i32,
                                self.m_groups as i32,
                                self.m_state as i32,
                                (self.m_heads / self.m_groups) as i32,
                                self.m_hd as i32,
                                self.m_heads as i32,
                                cdim as i32,
                                zs as i32
                            ),
                        )
                    }?;
                    let gs = inner / self.m_groups;
                    unsafe {
                        c.launch(
                            self.f.gnorm,
                            (self.m_groups as u32, n as u32),
                            256,
                            0,
                            kargs!(y, zx, gn.ptr, yg, gs as i32, self.eps, ring.ptr, 0i32, 0i32, cdim as i32, inner as i32, zs as i32),
                        )
                    }?;
                    self.gemm_q8(c, out.ptr, hid, inner, yg, n, h, hid, 1.0)?;
                }
                Blk::Attn { norm, q, k, v, o, kc, vc } => {
                    let (nh, hd, nkv) = (self.nh, self.hd, self.nkv);
                    rms(norm.ptr)?;
                    self.gemm_q8(c, q.ptr, nh * hd, hid, xn, n, pr.q.ptr, nh * hd, 0.0)?;
                    self.gemm_q8(c, k.ptr, kvw, hid, xn, n, kc.ptr + (pos * kvw * 4) as u64, kvw, 0.0)?;
                    self.gemm_q8(c, v.ptr, kvw, hid, xn, n, vc.ptr + (pos * kvw * 4) as u64, kvw, 0.0)?;
                    let scale = 1.0f32 / (hd as f32).sqrt();
                    let (qp, part, att) = (pr.q.ptr, pr.part.ptr, pr.att.ptr);
                    unsafe {
                        c.launch_3d(
                            self.f.attn,
                            ((nh / 4) as u32, 1, n as u32),
                            256,
                            0,
                            kargs!(qp, kc.ptr, vc.ptr, part, nh as i32, nkv as i32, hd as i32, pos as i32, scale),
                        )
                    }?;
                    unsafe { c.launch(self.f.merge, (nh as u32, n as u32), hd as u32, 0, kargs!(part, att, nh as i32, hd as i32, 1i32)) }?;
                    self.gemm_q8(c, o.ptr, hid, nh * hd, att, n, h, hid, 1.0)?;
                }
                Blk::Moe { norm, router, bias, sh_up, sh_down, moe } => {
                    let moe = *moe;
                    let (k, ne, inter, shi) = (self.top_k, self.n_exp, self.inter, self.sh_inter);
                    let pk = n * k;
                    rms(norm.ptr)?;
                    unsafe { c.gemm(true, false, ne, n, hid, 1.0, router.ptr, hid, xn, hid, 0.0, pr.lg.ptr, ne, Gemm::F32) }?;
                    let (lg, sel, sw) = (pr.lg.ptr, pr.sel.ptr, pr.sw.ptr);
                    unsafe {
                        c.launch(
                            self.f.route,
                            (n as u32, 1),
                            256,
                            0,
                            kargs!(lg, bias.ptr, ne as i32, k as i32, self.scale, i32::from(self.norm_topk), sel, sw),
                        )
                    }?;
                    let smid = pr.smid.ptr;
                    let picks = self.pin.i32s(0, pk);
                    let xh = self.pin.f32s(self.p_xn, n * hid);
                    unsafe {
                        cu::memcpy_dtoh_async(&mut *picks, sel, c.stream).map_err(derr)?;
                        cu::memcpy_dtoh_async(&mut *xh, xn, c.stream).map_err(derr)?;
                        cu::event::record(self.picked, c.stream).map_err(derr)?;
                    }
                    self.gemm_q8(c, sh_up.ptr, shi, hid, xn, n, smid, shi, 0.0)?;
                    unsafe { c.launch(self.f.relu2, (((n * shi).div_ceil(256)).min(4096) as u32, 1), 256, 0, kargs!(smid, (n * shi) as i32)) }?;
                    let tw = Instant::now();
                    wait_event(self.picked)?;
                    self.stats.wait_s += tw.elapsed().as_secs_f64();
                    // places by expert (place p = row · k + pick)
                    let mut by: Vec<Vec<i32>> = vec![Vec::new(); ne];
                    for (p, &e) in picks.iter().enumerate() {
                        let e = (e.max(0) as usize).min(ne - 1);
                        self.counts[moe * ne + e] += 1;
                        by[e].push(p as i32);
                    }
                    self.banks[moe].commit();
                    self.banks[moe].touch(picks);
                    let bank = &self.banks[moe];
                    // the experts' descriptors (`Ed` of `nemotron.cu`: address,
                    // list offset, places), up at 0 and down at ne
                    let eds = self.pin.i32s(self.p_ed, 2 * ne * 4);
                    let list = self.pin.i32s(self.p_list, pk);
                    let (mut nd, mut nl) = (0usize, 0usize);
                    let mut miss: Vec<usize> = Vec::new();
                    for (e, ps) in by.iter().enumerate() {
                        if ps.is_empty() {
                            continue;
                        }
                        match (bank.slot_of[e], bank.buf.as_ref()) {
                            (s, Some(b)) if s != MISS => {
                                let at = b.ptr + (s as usize * self.slot_stride) as u64;
                                let dn = at + self.up_pad as u64;
                                for (j, w) in [(0usize, at), (ne, dn)] {
                                    let o = (j + nd) * 4;
                                    eds[o] = w as u32 as i32;
                                    eds[o + 1] = (w >> 32) as u32 as i32;
                                    eds[o + 2] = nl as i32;
                                    eds[o + 3] = ps.len() as i32;
                                }
                                list[nl..nl + ps.len()].copy_from_slice(ps);
                                nl += ps.len();
                                nd += 1;
                            }
                            _ => miss.push(e),
                        }
                    }
                    self.stats.picks += pk as u64;
                    self.stats.misses += miss.iter().map(|&e| by[e].len() as u64).sum::<u64>();
                    if !miss.is_empty()
                        && let Some(pins) = self.pins.as_ref()
                    {
                        let (stride, copy, admit, up_pad) = (self.slot_stride, self.copy, self.admit, self.up_pad);
                        if self.banks[moe].promote(pins, &self.srcs[moe], up_pad, &miss, |e| !by[e].is_empty(), stride, copy, admit)?.is_some() {
                            self.stats.promos += 1;
                        }
                    }
                    let (mid, eo) = (pr.mid.ptr, pr.eo.ptr);
                    // the misses of `dma_min` rows or more cross the bus once
                    // each into the staging slots and run on the card; the
                    // host's cores take the rest meanwhile
                    let mut dma: Vec<usize> = Vec::new();
                    // a batch is one side of the slots: its copies run on the
                    // copy stream while the card works on the last batch
                    let two = self.stage_n >= 2;
                    let side = if two { self.stage_n / 2 } else { self.stage_n.max(1) };
                    let slot_at = |j: usize| (j % side + if two { (j / side % 2) * side } else { 0 }) * self.slot_stride;
                    if let (Some(st), Some(pins)) = (self.stage.as_ref(), self.pins.as_ref()) {
                        let dmin = self.dma_min;
                        let srcs = &self.srcs[moe];
                        miss.retain(|&e| {
                            if by[e].len() >= dmin && pins.has(srcs[e][0]) && pins.has(srcs[e][1]) {
                                dma.push(e);
                                false
                            } else {
                                true
                            }
                        });
                        for (j, &e) in dma.iter().enumerate() {
                            let ps = &by[e];
                            let at = st.ptr + slot_at(j) as u64;
                            let dn = at + self.up_pad as u64;
                            for (jj, w) in [(0usize, at), (ne, dn)] {
                                let o = (jj + nd + j) * 4;
                                eds[o] = w as u32 as i32;
                                eds[o + 1] = (w >> 32) as u32 as i32;
                                eds[o + 2] = nl as i32;
                                eds[o + 3] = ps.len() as i32;
                            }
                            list[nl..nl + ps.len()].copy_from_slice(ps);
                            nl += ps.len();
                        }
                    }
                    let ntot = nd + dma.len();
                    if ntot > 0 {
                        let (ed_up, ed_dn, lp) = (pr.ed_up.ptr, pr.ed_dn.ptr, pr.list.ptr);
                        unsafe {
                            cu::memcpy_htod_async(ed_up, &eds[..ntot * 4], c.stream).map_err(derr)?;
                            cu::memcpy_htod_async(ed_dn, &eds[ne * 4..(ne + ntot) * 4], c.stream).map_err(derr)?;
                            cu::memcpy_htod_async(lp, &list[..nl], c.stream).map_err(derr)?;
                        }
                        // the held experts, then the staged ones a batch at
                        // a time
                        let mut runs: Vec<(usize, usize)> = Vec::new();
                        if nd > 0 {
                            runs.push((0, nd));
                        }
                        let mut b0 = 0usize;
                        while b0 < dma.len() {
                            runs.push((nd + b0, (dma.len() - b0).min(side)));
                            b0 += side;
                        }
                        for &(d0, dn) in &runs {
                            let sd = if two { d0.wrapping_sub(nd) / side % 2 } else { 0 };
                            if d0 >= nd {
                                let (st, pins) = (self.stage.as_ref().ok_or("stage")?, self.pins.as_ref().ok_or("pins")?);
                                unsafe { cs::cuStreamWaitEvent(self.copy, self.freed[sd], 0) }.result().map_err(derr)?;
                                for (j, &e) in dma.iter().enumerate().skip(d0 - nd).take(dn) {
                                    let [u, dm] = self.srcs[moe][e];
                                    let at = st.ptr + slot_at(j) as u64;
                                    pins.copy(at, u, self.copy)?;
                                    pins.copy(at + self.up_pad as u64, dm, self.copy)?;
                                }
                                unsafe { cu::event::record(self.ready[sd], self.copy) }.map_err(derr)?;
                                unsafe { cs::cuStreamWaitEvent(c.stream, self.ready[sd], 0) }.result().map_err(derr)?;
                                self.stats.staged += dn as u64;
                            }
                            let (eu, edd) = (ed_up + (d0 * 16) as u64, ed_dn + (d0 * 16) as u64);
                            // q8_2f: the matrices' widths; q4tp: their groups of 32
                            // and the rows a block takes (`Q8R`, `NREP`)
                            let (bank, w_up, w_dn, rpb) = if self.q8x {
                                (self.f.bank8_n, hid, inter, 64)
                            } else {
                                (self.f.bank4_n, hid / 32, inter / 32, 128)
                            };
                            // q8_2f stages 8 places over column tiles of 32 groups
                            let smem = |cols: usize| if self.q8x { (cols * 16).max((cols / 16).div_ceil(64) * 32 * 512) } else { cols * 16 };
                            unsafe {
                                c.launch(
                                    bank,
                                    (inter.div_ceil(rpb) as u32, dn as u32),
                                    256,
                                    smem(hid),
                                    kargs!(eu, lp, xn, k as i32, mid, inter as i32, w_up as i32, 1i32),
                                )
                            }?;
                            unsafe {
                                c.launch(
                                    bank,
                                    (hid.div_ceil(rpb) as u32, dn as u32),
                                    256,
                                    smem(inter),
                                    kargs!(edd, lp, mid, 1i32, eo, hid as i32, w_dn as i32, 0i32),
                                )
                            }?;
                            if d0 >= nd {
                                unsafe { cu::event::record(self.freed[sd], c.stream) }.map_err(derr)?;
                            }
                        }
                    }
                    if !miss.is_empty() {
                        // the card runs the held experts meanwhile
                        let th = Instant::now();
                        let lens: Vec<usize> = miss.iter().map(|&e| by[e].len()).collect();
                        let m: usize = lens.iter().sum();
                        let xs = self.pin.f32s(self.p_hx, m * hid);
                        let idx = self.pin.i32s(self.p_idx, m);
                        let mut j = 0usize;
                        for &e in &miss {
                            for &p in &by[e] {
                                let t = p as usize / k;
                                xs[j * hid..(j + 1) * hid].copy_from_slice(&xh[t * hid..(t + 1) * hid]);
                                idx[j] = p;
                                j += 1;
                            }
                        }
                        let out = self.pin.f32s(self.p_rows, m * hid);
                        host(moe, &miss, &lens, &*xs, out);
                        let (eh, ip) = (pr.ehost.ptr, pr.idx.ptr);
                        unsafe {
                            cu::memcpy_htod_async(eh, &*out, c.stream).map_err(derr)?;
                            cu::memcpy_htod_async(ip, &*idx, c.stream).map_err(derr)?;
                        }
                        unsafe {
                            c.launch(self.f.scatter, (hid.div_ceil(256) as u32, m as u32), 256, 0, kargs!(eh, ip, eo, m as i32, hid as i32))
                        }?;
                        self.stats.host_s += th.elapsed().as_secs_f64();
                    }
                    self.gemm_q8(c, sh_down.ptr, hid, shi, smid, n, h, hid, 1.0)?;
                    unsafe { c.launch(self.f.moe_sum, (hid.div_ceil(256) as u32, n as u32), 256, 0, kargs!(eo, sw, h, k as i32, hid as i32)) }?;
                }
            }
        }
        self.pos += n;
        if kt {
            c.sync()?;
            kt_stop_as("nemotron cuda chunk");
        }
        if prof() {
            wait(c)?;
            eprintln!(
                "nemotron cuda: chunk of {n} rows at {pos} in {:.1} ms (host experts {:.1} ms, {} experts staged so far)",
                t_chunk.elapsed().as_secs_f64() * 1e3,
                self.stats.host_s * 1e3,
                self.stats.staged
            );
        }
        Ok(())
    }

    /// One position with its logits read back into `out`.
    pub(crate) fn logits(&mut self, row: &[f32], out: &mut Vec<f32>, host: &mut HostExperts) -> bool {
        let Some(c) = ctx() else { return false };
        if c.current().is_err() {
            return false;
        }
        match self.step(c, row, Some(out), host) {
            Ok(()) => true,
            Err(e) => {
                tracing::error!("nemotron cuda: {e}");
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cortiq_core::quant::{f16_to_f32, f32_to_f16, q4tp_sections};

    /// The routed experts' kernels, a step's and a prompt's, against the
    /// matrices' plain products, at Cascade-3's two shapes and at every count
    /// of places a pass can end with.
    #[test]
    fn expert_kernels_match_the_plain_products() {
        let Some(c) = ctx() else {
            eprintln!("no CUDA — skipped");
            return;
        };
        c.current().unwrap();
        let module = compile(SRC, vec!["-DSQ=4".into()], c.arch).unwrap();
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u32
        };
        let half = |v: f32| f32_to_f16(v).to_le_bytes();
        for (rows, cols) in [(1856usize, 2688usize), (2688, 1856)] {
            // the experts' places: 1..=9 and 17 of them, scattered over `np`
            let counts = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 17];
            let np: usize = counts.iter().sum();
            let x: Vec<f32> = (0..np * cols).map(|_| rnd() as f32 / u32::MAX as f32 * 2.0 - 1.0).collect();
            let mut list: Vec<i32> = (0..np as i32).collect();
            for i in (1..np).rev() {
                list.swap(i, rnd() as usize % (i + 1));
            }
            let bx = Buf::from_slice(&x).unwrap();
            let bl = Buf::from_slice(&list).unwrap();
            for q8 in [true, false] {
                let mut want = vec![0f32; np * rows];
                let (mut bufs, mut eds) = (Vec::new(), Vec::new());
                let mut off = 0usize;
                for &n in &counts {
                    let mut b: Vec<u8> = Vec::new();
                    let mut w = vec![0f32; rows * cols];
                    if q8 {
                        b.extend((0..rows * cols).map(|_| (rnd() % 255) as u8));
                        b.iter_mut().for_each(|v| *v = v.wrapping_sub(127));
                        let sc: Vec<f32> = (0..rows + cols).map(|_| 0.01 + (rnd() % 1000) as f32 * 1e-4).collect();
                        let f = |i: usize| f16_to_f32(f32_to_f16(sc[i]));
                        for r in 0..rows {
                            for q in 0..cols {
                                w[r * cols + q] = f32::from(b[r * cols + q] as i8) * f(r) * f(rows + q);
                            }
                        }
                        sc.iter().for_each(|&v| b.extend(half(v)));
                    } else {
                        let (po, co, stride) = q4tp_sections(rows, cols);
                        b = (0..co + rows * stride).map(|_| rnd() as u8).collect();
                        for r in 0..rows {
                            let (lo, st) = (-8.0 + (rnd() % 100) as f32 * 0.02, (rnd() % 100) as f32 * 0.001);
                            b[po + r * 4..po + r * 4 + 2].copy_from_slice(&half(lo));
                            b[po + r * 4 + 2..po + r * 4 + 4].copy_from_slice(&half(st));
                            let (lo, st) = (f16_to_f32(f32_to_f16(lo)), f16_to_f32(f32_to_f16(st)));
                            for q in 0..cols {
                                let bit = q / 32 * 5;
                                let at = co + r * stride + bit / 8;
                                let code = (u32::from(b[at]) | u32::from(*b.get(at + 1).unwrap_or(&0)) << 8) >> (bit % 8) & 31;
                                let nib = (b[(r * cols + q) / 2] >> (4 * (q % 2))) & 15;
                                w[r * cols + q] = (f32::from(nib) - 8.0) * (lo + code as f32 * st).exp2();
                            }
                        }
                    }
                    for &p in &list[off..off + n] {
                        let xr = &x[p as usize * cols..(p as usize + 1) * cols];
                        for r in 0..rows {
                            want[p as usize * rows + r] = w[r * cols..(r + 1) * cols].iter().zip(xr).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32;
                        }
                    }
                    b.resize(b.len().div_ceil(256) * 256 + 256, 0);
                    let d = Buf::from_slice(&b).unwrap();
                    eds.extend([d.ptr as u32 as i32, (d.ptr >> 32) as u32 as i32, off as i32, n as i32]);
                    bufs.push(d);
                    off += n;
                }
                let bd = Buf::from_slice(&eds).unwrap();
                let check = |what: &str, y: &Buf| {
                    let mut got = vec![0f32; np * rows];
                    unsafe { cu::memcpy_dtoh_async(&mut got, y.ptr, c.stream) }.unwrap();
                    c.sync().unwrap();
                    let scale = (want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
                    let worst = want.iter().zip(&got).map(|(a, b)| f64::from((a - b).abs())).fold(0.0, f64::max) / scale;
                    eprintln!("{what} {rows}x{cols}: worst error {worst:.2e} of the rms");
                    assert!(worst < 1e-4, "{what} {rows}x{cols}: {worst:.2e}");
                };
                // a prompt's kernel over all the experts at once
                let y = Buf::from_slice(&vec![f32::NAN; np * rows]).unwrap();
                let (f, w, rpb) = if q8 { ("nm_bank8_n", cols, 64) } else { ("nm_bank4_n", cols / 32, 128) };
                let smem = if q8 { (cols * 16).max((cols / 16).div_ceil(64) * 32 * 512) } else { cols * 16 };
                unsafe {
                    c.launch(
                        func(module, f).unwrap(),
                        (rows.div_ceil(rpb) as u32, counts.len() as u32),
                        256,
                        smem,
                        kargs!(bd.ptr, bl.ptr, bx.ptr, 1i32, y.ptr, rows as i32, w as i32, 0i32),
                    )
                }
                .unwrap();
                check(f, &y);
                // a step's kernels, a place at a time
                let step: &[(&str, usize)] = if q8 { &[("nm_bank8", 16)] } else { &[("nm_bank4", 32), ("nm_bank4p", 32)] };
                for &(f, rpb) in step {
                    let y = Buf::from_slice(&vec![f32::NAN; np * rows]).unwrap();
                    let k = func(module, f).unwrap();
                    let mut off = 0usize;
                    for (d, &n) in bufs.iter().zip(&counts) {
                        for &p in &list[off..off + n] {
                            let mut ex = Ex::default();
                            ex.w[0] = d.ptr;
                            let xp = bx.ptr + (p as usize * cols * 4) as u64;
                            let yp = y.ptr + (p as usize * rows * 4) as u64;
                            unsafe {
                                c.launch(
                                    k,
                                    (rows.div_ceil(rpb) as u32, 1),
                                    256,
                                    cols * 4,
                                    kargs!(ex, xp, 0i32, yp, rows as i32, rows as i32, w as i32, 0i32, 1i32),
                                )
                            }
                            .unwrap();
                        }
                        off += n;
                    }
                    check(f, &y);
                }
            }
        }
    }
}
