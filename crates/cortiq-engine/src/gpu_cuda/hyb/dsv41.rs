//! DeepSeek-V4.1 on CUDA, beside the hybrid arm whose matvecs, routed-expert
//! launches and expert stream it borrows (`dsv41` has the semantics).
//!
//! A whole token runs on the card: the hyper-connection mixes, the shared
//! key/value window, the compressed keys and their index, the attention, the
//! router and the experts; the host keeps the n-gram memory's rows (two tables
//! of ~100 GB read in the file's pages) and sends the ones a token hashes to.
//! A one-row call is recorded once and replayed (a CUDA graph). A prompt goes
//! up to `CMF_DSV41_ROWS` (512) rows a call: the dense weights expanded to f16
//! and multiplied by cuBLAS, the experts' rows grouped by expert, so a call
//! reads each expert once.
//!
//! Experts the card has no room for stream through card slots
//! (`ExpertStream`): a layer's picks are read back, the missing ones come from
//! page-locked host memory or the file, the least recently used slots giving
//! way.
//!
//! Every state a later token reads is stored by position, so a sequence steps
//! back (by less than a call's rows) by its position alone.
//!
//! The file's drafter (DSpark) runs beside the stack: every call leaves its
//! context (the target's last layers, through `main_proj`) in the drafter's
//! window rings, and `draft` proposes the tokens after the last one.

use super::super::htod;
use super::*;
use crate::dsv41::card_call::{Call, Ran, Want};
use crate::dsv41::{Dsv41Cfg as Cfg, Dsv41Draft, Dsv41Expert, Dsv41Globals as Globals, Dsv41Layer as Layer};
use crate::qtensor::QTensor;
use cortiq_core::types::TensorDtype;
use std::sync::Mutex;

mod warm;

const SRC: &str = include_str!("../dsv41.cu");
/// Keys an attention tile takes (`KT` in `dsv41.cu`).
const KT: usize = 128;
/// Compressed rows an index block scores (`IT` in `dsv41.cu`).
const IT: usize = 64;
/// Rows one attention launch of a prompt call takes (its tiles' partial sums).
const ATT_ROWS: usize = 64;
/// Bytes of a prompt call's index keys (rows x compressed capacity x 2).
fn keys_cap() -> usize {
    if super::super::card_total() <= (24 << 30) { 64 << 20 } else { 256 << 20 }
}
/// `kind` bit of a matvec whose rows go out as the next one's bf16 plane.
const PLANE_OUT: i32 = 0x4000;
/// A call of this many rows or fewer is recorded as a graph (a token, a
/// token with its drafts).
const GRAPH_ROWS: usize = 8;

/// Rows of a prompt call (`CMF_DSV41_ROWS`, default 512; 16 turns the prompt
/// path off).
pub(in crate::gpu_cuda) fn bmax() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_DSV41_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).map_or(512, |n| n.clamp(NMAX, 1024)))
}

/// The positions the card keeps caches for (`CMF_DSV41_CTX`, else
/// `CMF_MAX_SEQ`, default 32768).
fn context() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        ["CMF_DSV41_CTX", "CMF_MAX_SEQ"]
            .iter()
            .find_map(|k| std::env::var(k).ok()?.trim().parse::<usize>().ok())
            .map_or(32768, |n| n.clamp(1024, 1 << 20))
            .next_multiple_of(1024)
    })
}

struct Fx {
    ladder: cs::CUfunction,
    input: cs::CUfunction,
    fold: cs::CUfunction,
    out: cs::CUfunction,
    fmv: cs::CUfunction,
    verify_gather: cs::CUfunction,
    qkv: cs::CUfunction,
    comp: cs::CUfunction,
    iscore: cs::CUfunction,
    isel: cs::CUfunction,
    cand: cs::CUfunction,
    attn: cs::CUfunction,
    merge: cs::CUfunction,
    route1: cs::CUfunction,
    topk: cs::CUfunction,
    engram: cs::CUfunction,
    h16: cs::CUfunction,
    tap: cs::CUfunction,
    rms: cs::CUfunction,
    mkrow: cs::CUfunction,
    pick: cs::CUfunction,
    conf: cs::CUfunction,
}

struct EngD {
    wkv: Arc<DevMat>,
    /// The projection, `NMAX` rows of a call a set.
    sets: Vec<MmaSet>,
    qw: Buf,
    kw: Buf,
    /// The call's looked-up rows (bf16: the first plane), and a second plane of zeros.
    rows: [Buf; 2],
}

struct IdxD {
    wq: Arc<DevMat>,
    wp: Buf,
}

struct CompD {
    wkv: Buf,
    wgate: Option<Buf>,
    norm: Buf,
    wk: Option<Buf>,
    kn: Option<Buf>,
    /// The raw rows' rings (key, gate) of a pooling compressor.
    rk: Buf,
    rg: Buf,
}

struct LayerD {
    ratio: usize,
    /// Routed experts and the picks of a row.
    e: usize,
    k: usize,
    /// The KV source this layer reads (its slot), when it reads one.
    src: Option<usize>,
    attn_norm: Buf,
    ffn_norm: Buf,
    q_norm: Buf,
    kv_norm: Buf,
    sink: Buf,
    hc: [Buf; 2],
    hc_sb: [Buf; 2],
    wq_a: Arc<DevMat>,
    wkv: Arc<DevMat>,
    wq_b: Arc<DevMat>,
    wo_b: Arc<DevMat>,
    /// `wo_a`'s groups: views of one matrix, each over its own heads' rows.
    groups: Vec<DevMat>,
    set_a: MmaSet,
    set_b: MmaSet,
    set_oa: MmaSet,
    set_ob: MmaSet,
    ring: Buf,
    comp: Option<CompD>,
    idx: Option<IdxD>,
    eng: Option<EngD>,
    router: Buf,
    bias: Buf,
    /// Gate/up and down jobs by expert, the shared expert behind the routed ones.
    gu_t: Buf,
    dn_t: Buf,
    /// One codec for every job of a table: the one-codec kernels' index.
    kd: (Option<usize>, Option<usize>),
    /// Expert `e` of each layer's gate/up and down jobs for the shared expert (`e`), used when compacting `moe_rows`.
    shared_jobs: (HyJob, HyJob),
    _mats: Vec<Arc<DevMat>>,
}

/// A KV source's caches: the compressed keys and the index keys by row.
struct SrcD {
    ck: Buf,
    ik: Buf,
    cap: usize,
}

/// The file's drafter: its blocks, the context rows a call leaves for them,
/// and what a round of drafts writes.
struct DraftD {
    layers: Vec<LayerD>,
    /// Every block's `wkv` over the context, `NMAX` rows of a call a set.
    ctx: Vec<Vec<MmaSet>>,
    targets: Vec<usize>,
    /// The target layers' mean streams (bf16: the first plane), a plane of zeros.
    taps: [Buf; 2],
    proj: Vec<MmaSet>,
    yp: Buf,
    main_norm: Buf,
    norm: Buf,
    /// The Markov head: a row a token (f16), and its product's bias.
    embed: Buf,
    rank: usize,
    latp: [Buf; 2],
    bias_set: MmaSet,
    bias: Buf,
    conf_w: Buf,
    conf: Buf,
    /// The last token, then a round's drafts.
    ids: Buf,
    block: usize,
    noise: Vec<f32>,
    _mats: Vec<Arc<DevMat>>,
}

/// The blocks a call runs.
#[derive(Clone, Copy)]
enum Stack<'a> {
    Target,
    Draft(&'a DraftD),
}

/// The buffers only a prompt call uses.
struct Big {
    x16: Buf,
    q16: Buf,
    o16: Buf,
    m16: Buf,
    mid: Buf,
    wd: Buf,
    wd_elems: usize,
}

struct Dev {
    fx: Fx,
    hfx: Arc<HFuncs>,
    layers: Vec<LayerD>,
    srcs: Vec<SrcD>,
    rows: usize,
    ctx: usize,
    ringlen: usize,
    big: Option<Big>,
    stream: Option<ExpertStream>,
    /// The expert cards past the primary one (`Remote`).
    remotes: Vec<Remote>,
    /// Where a streamed expert is held for good: `home[layer * e + expert]` =
    /// r + 1 on expert card r; 0 elsewhere (the primary card, the RAM tier,
    /// the file).
    home: Vec<std::sync::atomic::AtomicU8>,
    host: Option<HostTier>,
    /// A decode row's picks and the shared expert (`k + 1`).
    k1: usize,
    /// The primary card's event after a prompt call's gathered rows (`spread_on`
    /// with expert cards).
    ev0: Option<CardEvent>,
    /// Positions of the running sequence the caches hold.
    end: usize,
    invf_w: Buf,
    invf_c: Buf,
    h: Buf,
    /// The coefficients of the attention half and of the experts' half.
    coef: [Buf; 2],
    first: Buf,
    x: Buf,
    p: [Buf; 2],
    dots: Buf,
    cnt: Buf,
    yqa: Buf,
    ykv: Buf,
    q: [Buf; 2],
    yq: Buf,
    yck: Buf,
    ycg: Buf,
    yiq: Buf,
    yiw: Buf,
    keys: Buf,
    key_rows: usize,
    topk: Buf,
    tcnt: Buf,
    cand: Option<Buf>,
    part: Buf,
    po: [Buf; 2],
    mp: [Buf; 2],
    ya: Buf,
    logits_e: Buf,
    rcnt: Buf,
    wsel: Buf,
    gu_a: Buf,
    dn_a: Buf,
    qq: [Buf; 2],
    dns: Buf,
    pidx: Buf,
    pwt: Buf,
    pos: Buf,
    srow: Buf,
    xg: [Buf; 2],
    ys: Buf,
    y: Buf,
    eng_y: Option<Buf>,
    norm: Buf,
    vocab: usize,
    head_set: MmaSet,
    pf: [Buf; 2],
    logits: Buf,
    cr: Buf,
    flag: Buf,
    e: usize,
    inter: usize,
    draft: Option<DraftD>,
    /// Page-locked single-row staging for `stream_row` (`ga`, `da`, `x`) and overlapped `d.x` DtoH copy.
    row_jobs: HostArena,
    row_x: HostArena,
    copy_x: cs::CUstream,
    ev_x_ready: CardEvent,
    ev_x_done: CardEvent,
    /// Page-locked verify staging for `stream_rows` / `moe_rows` compaction.
    verify_jobs: HostArena,
    verify_ids: HostArena,
    /// Short calls, recorded, by their rows and the head's; `(0, 0)`: a round of drafts.
    graphs: std::collections::HashMap<(usize, usize), GraphRec>,
    /// True when every streamed expert is either pinned on GPU or mapped in device-visible host RAM (`CMF_DSV41_ZERO_COPY`).
    zc_graph: bool,
    /// Per-layer expert hit counters on device for `CMF_DSV41_ZC_SWAPS=1` (`[nl * e]` u32).
    zc_hits: Option<Buf>,
    /// Host-mapped (`r.arena.dev`) jobs per `(layer, expert)` so evicted swap slots restore cleanly.
    zc_host_jobs: Vec<Vec<Option<(HyJob, HyJob)>>>,
    /// Decode step counter for `zc_every()`.
    zc_step: usize,
}
unsafe impl Send for Dev {}

impl Drop for Dev {
    fn drop(&mut self) {
        if let Some(c) = super::super::ctx() {
            let _ = c.current();
            let _ = c.sync();
        }
        unsafe {
            let _ = cu::stream::synchronize(self.copy_x);
            let _ = cu::stream::destroy(self.copy_x);
        }
        // The host owns the verification input buffer used by copy_x.
        self.host = None;
    }
}

/// (model, sequence, the stack on the card)
static DEVICES: Mutex<Option<(u64, u64, Dev)>> = Mutex::new(None);
static DECLINED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Whether the cards of `CMF_CUDA_DEVICES` past the first hold experts for
/// good when the experts stream (`Remote`): on when it lists several,
/// `CMF_DSV41_CARDS=0` keeps them out.
fn cards_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_DSV41_CARDS").as_deref() != Ok("0"))
}

fn small_card() -> bool {
    super::super::card_total() <= (24 << 30)
}

/// Whether a decode row's picks that no card holds are computed on the host's
/// cores beside the cards (`HostTier`, `CMF_DSV41_HOST=1`; default on for `<= 24 GiB`
/// cards unless `CMF_DSV41_ZERO_COPY=1`) instead of built into the primary card's slots.
fn host_on() -> bool {
    match std::env::var("CMF_DSV41_HOST").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => small_card() && !zc_on(),
    }
}

/// Whether host-tier experts stay raw in pinned RAM without eager CUDA repacking.
fn ram_raw_on(host_active: bool) -> bool {
    match std::env::var("CMF_DSV41_RAM_RAW").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => host_active && small_card(),
    }
}

/// Whether non-pinned experts in `RamTier` are mapped into the GPU's address
/// space for zero-copy CUDA Graph decode (`CMF_DSV41_ZERO_COPY=1`).
fn zc_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_DSV41_ZERO_COPY").as_deref() == Ok("1"))
}

/// Whether zero-copy also bypasses `ExpertStream` during prompt prefill (`CMF_DSV41_ZC_PROMPT`, default on).
fn zc_prompt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_DSV41_ZC_PROMPT").as_deref() != Ok("0"))
}

/// Whether zero-copy dynamically promotes hot session experts into GPU swap slots (`CMF_DSV41_ZC_SWAPS=1`).
fn zc_swaps_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| zc_on() && std::env::var("CMF_DSV41_ZC_SWAPS").as_deref() == Ok("1"))
}

fn zc_swap_slots() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_DSV41_ZC_SWAP_SLOTS").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(96, |v| v.max(16)))
}

fn zc_every() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_DSV41_ZC_EVERY").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(4, |v| v.max(1)))
}

fn zc_swap_n() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_DSV41_ZC_SWAP_N").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(8, |v| v.max(1)))
}

fn zc_min() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_DSV41_ZC_MIN").ok().and_then(|v| v.trim().parse::<u32>().ok()).map_or(2, |v| v.max(1)))
}

/// Whether a prompt call's experts run where they are held (`CMF_DSV41_SPREAD`,
/// on by default; `0` builds every pick into the primary card's slots): each
/// layer's most picked (its share of the slots) into the primary card's
/// slots, which keep them for the answer's rows, wherever they are held; of
/// the others an expert card's on that card, on the call's gathered rows
/// copied over, the host tier's with at most `CMF_DSV41_HOST_ROWS` (64) rows on
/// the host's cores, the rest into the primary card's slots. A cold expert costs the
/// same read from disk wherever it runs (4x V100, a 512-row call's experts:
/// 58 s all on the primary card, 20 s at 64 rows, 26 s at 24 or 512).
fn spread_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_DSV41_SPREAD").as_deref() != Ok("0"))
}

fn host_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CMF_DSV41_HOST_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| if small_card() { 8 } else { 64 })
    })
}

/// An event of the primary card (a prompt call's gathered rows, which the
/// expert cards copy), destroyed with the device.
struct CardEvent(cs::CUevent);

impl CardEvent {
    fn new() -> Res<Self> {
        cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map(CardEvent).map_err(derr)
    }
}

impl Drop for CardEvent {
    fn drop(&mut self) {
        // SAFETY: created by `new`, recorded only on the primary card's stream, which the device drains first
        unsafe {
            let _ = cu::event::destroy(self.0);
        }
    }
}

/// A decode row's host picks in two dispatches of the host's pool, every
/// gate and up then every down (`CMF_DSV41_HOST_BATCH=0`: three a pick),
/// the same rows' sums as one at a time.
fn host_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_DSV41_HOST_BATCH").as_deref() != Ok("0"))
}

/// The host tier's threads (`CMF_DSV41_HOST_THREADS`, default the cores past
/// one; on a host of 16 threads or more, half of them: the rows are read at the
/// memory bus's speed, a core's second thread adds nothing) spinning between
/// a token's layers (`CMF_DSV41_HOST_SPIN`, default 400 000).
fn host_pool() -> &'static crate::pool::Pool {
    static P: std::sync::OnceLock<crate::pool::Pool> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let n = std::env::var("CMF_DSV41_HOST_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or_else(|| {
            let n = std::thread::available_parallelism().map_or(1, |n| n.get());
            if n >= 16 { n / 2 } else { n.saturating_sub(1) }
        });
        let spin = std::env::var("CMF_DSV41_HOST_SPIN").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(400_000);
        crate::pool::Pool::with_spin(n.max(1), spin)
    })
}

/// A card past the primary one that holds experts for good: a decode row's
/// picks among them run there, on the row's input planes copied over, their
/// down rows written straight into the primary card's `dns` (peer access);
/// a prompt call copies them over into the primary card's slots
/// (`ExpertStream::peers`). Its buffers are freed with its card current.
const LADDER_SRC: &str = r#"
typedef unsigned short u16;
__device__ __forceinline__ float h2f(u16 h) { float f; asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h)); return f; }
extern "C" __global__ void hy_d4_ladder(const u16* a, const u16* b, float* dst, int rows, int pair) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int sr = pair ? (r >> 4) * 8 + (r & 7) : r;
    const u16* src = pair && (r & 8) ? b : a;
    dst[2 * r] = h2f(src[2 * sr]);
    dst[2 * r + 1] = h2f(src[2 * sr + 1]);
}
"#;

/// Dynamic LRU slots reserved per remote expert card (`CMF_DSV41_REMOTE_LRU`, default 0).
fn remote_lru() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_DSV41_REMOTE_LRU").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0))
}

struct Remote {
    c: &'static Ctx,
    hfx: Arc<HFuncs>,
    ladder: cs::CUfunction,
    es: Option<std::cell::RefCell<ExpertStream>>,
    bufs: Option<RemoteBufs>,
    /// Page-locked job staging: a stream layer's gate/up jobs, then its down
    /// jobs, `k + 1` of each.
    jh: Option<HostArena>,
    /// Recorded after a row's launches there; the primary card waits for it.
    ev: cs::CUevent,
    picks: std::sync::atomic::AtomicU64,
    /// A prompt call's buffers there (`spread_on`) and its page-locked job
    /// staging, `2 * pjmax` jobs a stream layer.
    pb: Option<RemoteBufs>,
    pjh: Option<HostArena>,
    pjmax: usize,
    /// Prompt-call experts run there.
    pexp: std::sync::atomic::AtomicU64,
}

/// An expert card's row buffers: the input planes, the gate/up products'
/// planes and the jobs.
struct RemoteBufs {
    xp: [Buf; 2],
    qq: [Buf; 2],
    ja: Buf,
}

// SAFETY: the event and the buffers are used under the device's lock, with
// their card made current first (`CardGuard`).
unsafe impl Send for Remote {}

impl Drop for Remote {
    fn drop(&mut self) {
        let _on = super::super::CardGuard::enter(self.c);
        let _ = self.c.sync();
        if prof() {
            eprintln!("deepseek_v41 expert card {}: {} picks", self.c.ordinal, self.picks.load(Ordering::Relaxed));
        }
        if prof() {
            eprintln!("deepseek_v41 expert card {}: {} prompt experts", self.c.ordinal, self.pexp.load(Ordering::Relaxed));
        }
        self.es = None;
        self.bufs = None;
        self.jh = None;
        self.pb = None;
        self.pjh = None;
        // SAFETY: made on this card; its stream drained above
        unsafe {
            let _ = cu::event::destroy(self.ev);
        }
    }
}

impl Remote {
    /// Card `rc`'s kernels, row buffers and a stream of as many slots as its
    /// free memory holds past `CMF_DSV41_CARD_RESERVE_MB` (default 768).
    #[allow(clippy::too_many_arguments)]
    fn new(rc: &'static Ctx, model: &Arc<CmfModel>, layers: &[StreamLayer], slot: usize, k: usize, dim: usize, inter: usize, rows: usize, e: usize) -> Res<Self> {
        let _on = super::super::CardGuard::enter(rc);
        let hfx = Arc::new(load_funcs(rc, 1, 128)?);
        let ladder_mod = compile(LADDER_SRC, Vec::new(), rc.arch)?;
        let ladder = func(ladder_mod, "hy_d4_ladder")?;
        let hj = std::mem::size_of::<HyJob>();
        let bufs = RemoteBufs {
            xp: [Buf::direct(dim * 2 + 64)?, Buf::direct(dim * 2 + 64)?],
            qq: [Buf::direct((k + 1) * inter * 2 + 64)?, Buf::direct((k + 1) * inter * 2 + 64)?],
            ja: Buf::direct(2 * (k + 1) * hj + 64)?,
        };
        let jh = HostArena::new(layers.len().max(1) * 2 * (k + 1) * hj)?;
        // a prompt call's gathered rows, gate/up planes and jobs (`hy_moe_group`'s bound)
        let nk = rows * (k + 1);
        let pjmax = e + 1 + nk.div_ceil(64) + 1;
        let (pb, pjh) = if spread_on() && rows > 1 {
            let pb = RemoteBufs {
                xp: [Buf::direct(nk * dim * 2 + 64)?, Buf::direct(nk * dim * 2 + 64)?],
                qq: [Buf::direct(nk * inter * 2 + 64)?, Buf::direct(nk * inter * 2 + 64)?],
                ja: Buf::direct(2 * pjmax * hj + 64)?,
            };
            (Some(pb), Some(HostArena::new(layers.len().max(1) * 2 * pjmax * hj)?))
        } else {
            (None, None)
        };
        let reserve = std::env::var("CMF_DSV41_CARD_RESERVE_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(768) << 20;
        let total: usize = layers.iter().map(|l| l.experts.len()).sum();
        // `CMF_DSV41_CARD_SLOTS`: at most that many a card (a test's mix of homes)
        let cap = std::env::var("CMF_DSV41_CARD_SLOTS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(usize::MAX);
        let n = (super::super::card_free().saturating_sub(reserve + slot) / slot.max(1)).min(total).min(cap);
        if n == 0 {
            return Err(format!("room for no expert of {} MB", slot >> 20));
        }
        let pool = Buf::direct(n * slot)?;
        rc.resident.fetch_add(pool.bytes as u64, Ordering::Relaxed);
        let es = ExpertStream {
            model: model.clone(),
            pool,
            stage: Buf::direct(slot)?,
            slot,
            owner: vec![None; n],
            jobs: vec![(job_zero(), job_zero()); n],
            last: vec![0; n],
            lru: (0..n).map(|s| std::cmp::Reverse((false, 0, s))).collect(),
            tick: 0,
            index: HashMap::new(),
            layers: layers
                .iter()
                .map(|l| StreamLayer {
                    experts: l.experts.clone(),
                    inter: l.inter,
                    hidden: l.hidden,
                    tables: Vec::new(),
                    act: l.act,
                    marker: (job_zero(), job_zero()),
                    slot_of: vec![None; l.experts.len()],
                    fixed: vec![None; l.experts.len()],
                })
                .collect(),
            ram: None,
            loads: 0,
            hits: 0,
            load_ns: 0,
            packed: 0,
            ring: None,
            ring_at: 0,
            pack_left: 0,
            ring_stream: 0,
            sm_seen: 0,
            sm_built: 0,
            pinned: 0,
            peers: Vec::new(),
            keep_raw: false,
        };
        let ev = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
        Ok(Remote {
            c: rc,
            hfx,
            ladder,
            es: Some(std::cell::RefCell::new(es)),
            bufs: Some(bufs),
            jh: Some(jh),
            ev,
            picks: std::sync::atomic::AtomicU64::new(0),
            pb,
            pjh,
            pjmax,
            pexp: std::sync::atomic::AtomicU64::new(0),
        })
    }

    fn slots(&self) -> usize {
        self.es.as_ref().map_or(0, |es| es.borrow().slots())
    }

    fn dynamic_slots(&self) -> usize {
        self.es.as_ref().map_or(0, |es| {
            let es = es.borrow();
            es.slots().saturating_sub(es.pinned)
        })
    }

    /// Touch dynamic LRU timestamps for experts this card is about to execute.
    fn touch_picks(&self, li: usize, picks: &[(usize, usize)]) {
        if let Some(es) = &self.es {
            let mut es = es.borrow_mut();
            es.tick += 1;
            let tick = es.tick;
            for &(_, e) in picks {
                if let Some(s) = es.layers[li].slot_of[e] {
                    es.touch(s, tick);
                }
            }
        }
    }

    /// Touch dynamic LRU timestamps for verified/prompt experts this card is about to execute.
    fn touch_experts(&self, li: usize, experts: &[usize]) {
        if let Some(es) = &self.es {
            let mut es = es.borrow_mut();
            es.tick += 1;
            let tick = es.tick;
            for &e in experts {
                if let Some(s) = es.layers[li].slot_of[e] {
                    es.touch(s, tick);
                }
            }
        }
    }

    /// The experts `list` built into the card's slots for good, from the file.
    fn fill(&mut self, list: &[(usize, usize)]) -> Res<()> {
        let _on = super::super::CardGuard::enter(self.c);
        let es_cell = self.es.as_mut().ok_or("expert card: no stream")?;
        fill_fixed(self.c, &self.hfx, es_cell.get_mut(), list)?;
        self.c.sync()
    }

    /// What the primary card's stream copies from: the experts of `list`, their
    /// slots and jobs relative to them.
    fn peer_slots(&self, list: &[(usize, usize)]) -> Option<PeerSlots> {
        let es = self.es.as_ref()?.borrow();
        let at = list
            .iter()
            .filter_map(|&(li, x)| {
                let s = es.layers[li].slot_of[x]?;
                let base = es.pool.ptr + (s * es.slot) as u64;
                let (g, d) = es.jobs[s];
                Some(((li, x), (s, rel_job(g, base), rel_job(d, base))))
            })
            .collect();
        Some(PeerSlots { c: self.c, base: es.pool.ptr, slot: es.slot, at })
    }
}

/// Read in file order only *after* profile selection and card assignment.
/// Slots and peer addresses are collected by expert ID, not profile rank.
fn file_order(model: &CmfModel, gate: usize) -> (usize, u64) {
    model.tensors.get(gate).map_or((usize::MAX, u64::MAX), |t| (t.shard, t.off))
}

fn tail_warm_gb() -> f64 {
    std::env::var("CMF_DSV41_TAIL_WARM_GB").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|&g| g > 0.0 && g.is_finite()).unwrap_or(0.0)
}

fn evict_loaded_on() -> bool {
    match std::env::var("CMF_DSV41_EVICT_LOADED").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => tail_warm_gb() > 0.0 || ram_raw_on(host_on()),
    }
}

fn disk_prefault_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_DSV41_DISK_PREFAULT").as_deref() != Ok("0"))
}

/// Advise the OS page cache to drop clean file pages for experts that are
/// already permanently copied into GPU VRAM or frozen pinned host RAM.
fn evict_triples(model: &CmfModel, triples: &[(usize, usize, usize)]) {
    let mut ranges = Vec::with_capacity(triples.len() * 3);
    for &(g, u, d) in triples {
        for idx in [g, u, d] {
            if let Some(entry) = model.tensors.get(idx) {
                if let Some(abs) = model.entry_abs_offset(entry) {
                    ranges.push((abs, entry.nbytes as usize));
                }
            }
        }
    }
    if !ranges.is_empty() {
        model.evict_ranges(&ranges);
    }
}

/// Warm the hottest remaining disk-only experts into the OS page cache in
/// sequential file order while preserving at least 20 GiB `MemAvailable`.
fn warm_tail_pagecache(model: &CmfModel, layers: &[StreamLayer], ranked: &[(usize, usize)], taken: &[bool], e: usize, ram: Option<&RamTier>, gb: f64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::FileExt;
        const MIN_AVAIL: usize = 20 << 30;
        let t = std::time::Instant::now();
        let avail0 = host_room();
        if avail0 < MIN_AVAIL {
            tracing::info!("deepseek_v41 tail warmer skipped: MemAvailable {:.1} GiB < 20.0 GiB", avail0 as f64 / (1u64 << 30) as f64);
            return;
        }
        let budget = ((gb * 1e9) as usize).min(avail0.saturating_sub(8 << 30));
        if budget == 0 {
            return;
        }
        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
        let mut total = 0usize;
        let mut warmed_experts = 0usize;
        for &(li, x) in ranked {
            let Some(l) = layers.get(li) else { continue };
            if x >= l.experts.len() || taken[li * e + x] || ram.is_some_and(|r| r.at.contains_key(&(li, x))) {
                continue;
            }
            let (g, u, d) = l.experts[x];
            let mut esize = 0usize;
            let mut tmp = [(0usize, 0usize, 0usize); 3];
            let mut ok = true;
            for (k, &idx) in [g, u, d].iter().enumerate() {
                let Some(entry) = model.tensors.get(idx) else { ok = false; break };
                let Some(abs) = model.entry_abs_offset(entry) else { ok = false; break };
                let len = entry.nbytes as usize;
                esize += len;
                tmp[k] = (abs, len, idx);
            }
            if !ok || esize == 0 {
                continue;
            }
            if total + esize > budget {
                break;
            }
            total += esize;
            warmed_experts += 1;
            spans.extend_from_slice(&tmp);
        }
        if spans.is_empty() {
            return;
        }
        let Ok(file) = std::fs::File::open(&model.path) else { return };
        spans.sort_unstable_by_key(|&(off, _, _)| off);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let read_bytes = std::sync::atomic::AtomicUsize::new(0);
        let stop = std::sync::atomic::AtomicBool::new(false);
        let workers = fill_pool().n_workers().clamp(1, 4);
        std::thread::scope(|sc| {
            for tid in 0..workers {
                let (next, read_bytes, stop, spans, file, model) = (&next, &read_bytes, &stop, &spans, &file, model);
                sc.spawn(move || {
                    let mut scratch = vec![0u8; 2 << 20];
                    loop {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(off, len, idx)) = spans.get(i) else { break };
                        if tid == 0 && i % 24 == 0 && host_room() < MIN_AVAIL {
                            stop.store(true, Ordering::Relaxed);
                            break;
                        }
                        let mut pos = 0usize;
                        let mut ok = true;
                        while pos < len {
                            let n = (len - pos).min(scratch.len());
                            if file.read_exact_at(&mut scratch[..n], (off + pos) as u64).is_err() {
                                ok = false;
                                break;
                            }
                            pos += n;
                        }
                        if ok {
                            // Touch one byte per page on the read-only mmap so PTEs are wired too.
                            let mapped = model.entry_bytes(&model.tensors[idx]);
                            let mut p = 0usize;
                            while p < mapped.len() {
                                // SAFETY: `p < mapped.len()` in bounds of read-only mapping.
                                let _ = unsafe { std::ptr::read_volatile(mapped.as_ptr().add(p)) };
                                p += 4096;
                            }
                            read_bytes.fetch_add(len, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        tracing::info!(
            "deepseek_v41 on CUDA: tail page-cache warmed {:.2} GB ({warmed_experts} disk experts, requested {:.2} GB) in {:.2} s (MemAvailable {:.1} GiB)",
            read_bytes.load(Ordering::Relaxed) as f64 / 1e9,
            total as f64 / 1e9,
            t.elapsed().as_secs_f64(),
            host_room() as f64 / (1u64 << 30) as f64
        );
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (model, layers, ranked, taken, e, ram, gb);
}

fn fill_fixed(c: &Ctx, fx: &HFuncs, es: &mut ExpertStream, list: &[(usize, usize)]) -> Res<()> {
    let mut order = list.to_vec();
    order.sort_unstable_by_key(|&(li, x)| file_order(&es.model, es.layers[li].experts[x].0));
    // Only a few experts in flight per card: let the NVMe queue run ahead
    // of synchronous staging without prefetching the whole model.
    const AHEAD: usize = 4;
    let prefetch = |es: &ExpertStream, &(li, x): &(usize, usize)| stream_will_need(&es.model, &es.layers[li], &[x], None);
    for entry in order.iter().take(AHEAD) {
        prefetch(es, entry);
    }
    let evict = evict_loaded_on();
    let mut evict_batch = Vec::with_capacity(64);
    for (i, &(li, x)) in order.iter().enumerate() {
        if let Some(next) = order.get(i + AHEAD) {
            prefetch(es, next);
        }
        es.tick += 1;
        let jobs = es.ensure(c, fx, li, x)?;
        es.layers[li].fixed[x] = Some(jobs);
        if evict {
            evict_batch.push(es.layers[li].experts[x]);
            if evict_batch.len() >= 64 {
                evict_triples(&es.model, &evict_batch);
                evict_batch.clear();
            }
        }
    }
    if evict && !evict_batch.is_empty() {
        evict_triples(&es.model, &evict_batch);
    }
    es.pinned = list.len().min(es.slots());
    Ok(())
}

/// The expert cards: every card of `CMF_CUDA_DEVICES` past the first that
/// reaches the primary one directly (each card's memory open to the other).
#[allow(clippy::too_many_arguments)]
fn remote_cards(c: &Ctx, model: &Arc<CmfModel>, layers: &[StreamLayer], slot: usize, k: usize, dim: usize, inter: usize, rows: usize, e: usize) -> Vec<Remote> {
    let mut out = Vec::new();
    for &o in super::super::device_list().iter().skip(1) {
        if o == c.ordinal {
            continue;
        }
        let rc = match super::super::ctx_at(o) {
            Ok(rc) => rc,
            Err(e) => {
                tracing::warn!("deepseek_v41 on CUDA: card {o} left out of the experts: {e}");
                continue;
            }
        };
        let _ = c.current();
        if !c.peer_with(rc) {
            tracing::warn!("deepseek_v41 on CUDA: card {o} left out of the experts: no direct access between it and card {}", c.ordinal);
            continue;
        }
        match Remote::new(rc, model, layers, slot, k, dim, inter, rows, e) {
            Ok(r) => out.push(r),
            Err(e) => tracing::warn!("deepseek_v41 on CUDA: card {o} left out of the experts: {e}"),
        }
    }
    let _ = c.current();
    out
}

#[derive(Default)]
struct HostScratch {
    gu: Vec<f32>,
    x_offs: Vec<usize>,
    ranges: Vec<(usize, usize)>,
    cold: Vec<usize>,
}

/// The host's share of a decode row's experts (`host_on`): the picks no card
/// holds, computed on the host's cores from the RAM tier's raw bytes (the
/// file's pages for the ones it lacks) while the cards run theirs, as the
/// card computes them (float input, clamped SwiGLU, the down row unweighted);
/// the rows queued into the primary card's `dns` from page-locked memory.
struct HostTier {
    warm: Option<std::cell::RefCell<warm::Cache>>,
    file: Option<std::fs::File>,
    scratch: std::cell::RefCell<HostScratch>,
    /// A stream layer's `k + 1` rows of `dim` floats each.
    out: HostArena,
    rows_per_layer: usize,
    dim: usize,
    /// The float row kernels (`CMF_DSV41_HOST_EXACT=0`: the int8 ones).
    exact: bool,
    picks: std::sync::atomic::AtomicU64,
    ns: std::sync::atomic::AtomicU64,
    /// A prompt call's input rows read back, and its host experts' rows out
    /// at their expert-sorted places (`spread_on`).
    px: Option<HostArena>,
    py: Option<HostArena>,
    /// Prompt-call experts and their rows computed here, and the time.
    pexp: std::sync::atomic::AtomicU64,
    prows: std::sync::atomic::AtomicU64,
    pns: std::sync::atomic::AtomicU64,
}

impl Drop for HostTier {
    fn drop(&mut self) {
        if prof() {
            if let Some(cache) = &self.warm {
                eprintln!("deepseek_v41 host tier: {} async promotions since last report", cache.borrow_mut().take_count());
            }
            let n = self.picks.load(Ordering::Relaxed);
            eprintln!(
                "deepseek_v41 host tier: {n} picks, {:.3} ms each",
                self.ns.load(Ordering::Relaxed) as f64 / 1e6 / n.max(1) as f64
            );
            eprintln!(
                "deepseek_v41 host tier: {} prompt experts, {} rows, {:.1} ms",
                self.pexp.load(Ordering::Relaxed),
                self.prows.load(Ordering::Relaxed),
                self.pns.load(Ordering::Relaxed) as f64 / 1e6
            );
        }
    }
}

/// A decode row's picks the primary card's slots do not take: by expert card
/// and on the host, each `(pick, expert)`; `n0` active jobs remaining on card 0
/// after optional compaction.
#[derive(Default)]
struct Split {
    cards: Vec<Vec<(usize, usize)>>,
    host: Vec<(usize, usize)>,
    n0: usize,
}

fn compact0_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_DSV41_COMPACT0").as_deref() != Ok("0"))
}

fn verify_vdot_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("CMF_DSV41_VERIFY_VDOT").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => super::super::cc_major() < 8,
    })
}

/// Expert `e` of stream layer `li`'s three payloads (gate, up, down) as the
/// file holds them: from the RAM tier when it keeps them raw, else the file's
/// pages.
fn host_bytes(es: &ExpertStream, li: usize, e: usize) -> Option<([&[u8]; 3], [TensorDtype; 3])> {
    let (g, u, d) = es.layers[li].experts[e];
    let m = &es.model;
    let ids = [g, u, d];
    let dt = [m.tensors.get(g)?.dtype, m.tensors.get(u)?.dtype, m.tensors.get(d)?.dtype];
    if let Some(r) = es.ram.as_ref() {
        if let Some(&t) = r.at.get(&(li, e)).filter(|t| !r.packed.contains_key(t)) {
            let mut off = t * r.slot;
            let mut out: [&[u8]; 3] = [&[]; 3];
            let mut ok = true;
            for (k, &i) in ids.iter().enumerate() {
                let len = m.tensors.get(i)?.nbytes as usize;
                match r.arena.host_read(off, len) {
                    Some(b) => out[k] = b,
                    None => ok = false,
                }
                off += len.next_multiple_of(256);
            }
            if ok {
                return Some((out, dt));
            }
        }
    }
    Some(([m.entry_bytes(m.tensors.get(g)?), m.entry_bytes(m.tensors.get(u)?), m.entry_bytes(m.tensors.get(d)?)], dt))
}

/// A decode row's picks on expert card `r`: the input planes copied over, the
/// jobs from its slots (their down rows into the primary card's `dns` at
/// their picks), gate/up and down launched there, its event recorded.
#[allow(clippy::too_many_arguments)]
unsafe fn remote_row(c: &Ctx, d: &Dev, dim: usize, r: usize, li: usize, picks: &[(usize, usize)], px: &Planes, kd: (Option<usize>, Option<usize>)) -> Res<()> {
    let rm = d.remotes.get(r).ok_or("expert card: none such")?;
    let (es_cell, b, jh) = (rm.es.as_ref().ok_or("expert card: no stream")?, rm.bufs.as_ref().ok_or("expert card: no buffers")?, rm.jh.as_ref().ok_or("expert card: no staging")?);
    let es = es_cell.borrow();
    let (inter, kk, sk) = (d.inter, picks.len(), d.k1);
    let (bpg, bpd) = ((2 * inter).div_ceil(16), dim.div_ceil(16));
    let hj = std::mem::size_of::<HyJob>();
    let mut jobs = vec![job_zero(); 2 * kk];
    for (i, &(s, e)) in picks.iter().enumerate() {
        let slot = es.layers[li].slot_of[e].ok_or("expert card: a pick it does not hold")?;
        let (mut g, mut dj) = es.jobs[slot];
        (g.y, g.res, g.ystride, g.blk0, g.xoff) = (b.qq[0].ptr + (i * inter * 2) as u64, b.qq[1].ptr + (i * inter * 2) as u64, inter as i32, (i * bpg) as i32, 0);
        (dj.y, dj.res, dj.ystride, dj.blk0, dj.xoff) = (d.dns.ptr + (s * dim * 4) as u64, 0, dim as i32, (i * bpd) as i32, (i * inter) as i32);
        jobs[i] = g;
        jobs[kk + i] = dj;
    }
    let stage = jh.host_mut(li * 2 * sk * hj, 2 * kk * hj).ok_or("expert card: staging past its block")?;
    // SAFETY: HyJob is repr(C) plain data
    stage.copy_from_slice(unsafe { std::slice::from_raw_parts(jobs.as_ptr().cast::<u8>(), 2 * kk * hj) });
    let _on = super::super::CardGuard::enter(rm.c);
    let rc = rm.c;
    rc.copy_from(b.xp[0].ptr, c, px.p0, dim * 2)?;
    rc.copy_from(b.xp[1].ptr, c, px.p1, dim * 2)?;
    unsafe { put_async(b.ja.ptr, stage, rc.stream)? };
    let (ga, da) = (b.ja.ptr, b.ja.ptr + (kk * hj) as u64);
    let (n_i, hi, in_i, one) = (kk as i32, dim as i32, inter as i32, 1i32);
    let (x0, x1, q0, q1) = (b.xp[0].ptr, b.xp[1].ptr, b.qq[0].ptr, b.qq[1].ptr);
    // the layer's one codec when it has one, as the primary card launches its own
    let (k16, ks) = (moe_k16(), if moe_k16() == 1 { 16 } else { 8 });
    let f = |q: Option<usize>| q.map_or(rm.hfx.mmp[0][0][k16], |q| rm.hfx.mmpk[0][0][k16][q]);
    unsafe {
        rc.launch(f(kd.0), ((kk * bpg) as u32, 1), 32 * ks, 0, kargs!(ga, n_i, x0, x1, x1, hi, one, hi))?;
        rc.launch(f(kd.1), ((kk * bpd) as u32, 1), 32 * ks, 0, kargs!(da, n_i, q0, q1, q1, in_i, one, in_i))?;
    }
    rc.record_event(rm.ev)?;
    rm.picks.fetch_add(kk as u64, Ordering::Relaxed);
    Ok(())
}

/// The RAM tier filled with its ranked experts' raw bytes, a layer at a time
/// (the host tier reads them; no layout is built into it).
fn host_fill(es: &mut ExpertStream) {
    let t = std::time::Instant::now();
    let Some(rank) = es.ram.as_ref().and_then(|r| r.rank.clone()) else { return };
    let evict = evict_loaded_on() && es.ram.as_ref().is_some_and(|r| r.frozen);
    let mut evict_buf = Vec::new();
    for (li, ids) in rank.iter().enumerate().take(es.layers.len()) {
        es.tick += 1;
        let mut want: Vec<_> = ids.iter().filter_map(|&x| es.layers[li].experts.get(x).map(|&ids| (x, ids))).collect();
        want.sort_unstable_by_key(|&(_, (gate, _, _))| file_order(&es.model, gate));
        let (model, tick) = (es.model.clone(), es.tick);
        let batch = es.ram.as_ref().map_or(1, |r| (r.owner.len() / 2).clamp(1, 64));
        for part in want.chunks(batch) {
            if let Some(r) = es.ram.as_mut() {
                r.fill_many(&model, li, part, tick);
            }
            if evict {
                evict_buf.clear();
                evict_buf.extend(part.iter().map(|&(_, ids)| ids));
                evict_triples(&model, &evict_buf);
            }
        }
    }
    tracing::info!(
        "deepseek_v41 on CUDA: host memory tier filled with {} experts in {:.1} s",
        es.ram.as_ref().map_or(0, |r| r.at.len()),
        t.elapsed().as_secs_f64()
    );
}

/// Pre-fault and concurrently `pread` any non-resident cold-disk expert pages
/// across `host_pool()` before matvec kernels run, turning serialized 4 KiB page
/// faults into parallel high-QD NVMe reads while skipping warm cache in microseconds.
fn prefault_cold_experts(es: &ExpertStream, h: &HostTier, li: usize, cold: &[usize]) {
    if cold.is_empty() || !disk_prefault_on() {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::FileExt;
        let Some(file) = h.file.as_ref() else { return };
        let mut tensors: Vec<(usize, usize, usize)> = Vec::with_capacity(cold.len() * 3);
        for &e in cold {
            let Some(&(g, u, d)) = es.layers[li].experts.get(e) else { continue };
            for idx in [g, u, d] {
                if let Some(entry) = es.model.tensors.get(idx) {
                    if let Some(abs) = es.model.entry_abs_offset(entry) {
                        tensors.push((abs, entry.nbytes as usize, idx));
                    }
                }
            }
        }
        if tensors.is_empty() {
            return;
        }
        tensors.sort_unstable_by_key(|&(abs, _, _)| abs);
        let model = &es.model;
        let run = |i: usize| {
            let (abs, len, idx) = tensors[i];
            let b = model.entry_bytes(&model.tensors[idx]);
            if b.is_empty() {
                return;
            }
            const PAGE: usize = 4096;
            let ptr = b.as_ptr() as usize;
            let page_start = ptr & !(PAGE - 1);
            let span = (ptr + b.len()).div_ceil(PAGE) * PAGE - page_start;
            let n_pages = span / PAGE;
            let mut state = vec![0u8; n_pages];
            // SAFETY: aligned page span inside the read-only mmap.
            let known = unsafe { libc::mincore(page_start as *mut libc::c_void, span, state.as_mut_ptr().cast()) } == 0;
            if known && state.iter().any(|&s| (s & 1) == 0) {
                let mut scratch = vec![0u8; 2 << 20];
                let mut pi = 0usize;
                while pi < n_pages {
                    if (state[pi] & 1) != 0 {
                        pi += 1;
                        continue;
                    }
                    let mut end = pi + 1;
                    // Coalesce across up to 16 warm pages (64 KiB) for large sequential NVMe reads.
                    while end < n_pages {
                        if (state[end] & 1) == 0 {
                            end += 1;
                        } else if let Some(rel) = (end + 1..n_pages.min(end + 16)).position(|q| (state[q] & 1) == 0) {
                            end += 1 + rel + 1;
                        } else {
                            break;
                        }
                    }
                    let byte_s = (pi * PAGE).saturating_sub(ptr - page_start);
                    let byte_e = (end * PAGE).saturating_sub(ptr - page_start).min(len);
                    let mut pos = byte_s;
                    while pos < byte_e {
                        let n = (byte_e - pos).min(scratch.len());
                        let _ = file.read_exact_at(&mut scratch[..n], (abs + pos) as u64);
                        pos += n;
                    }
                    pi = end;
                }
                // Touch 1 byte per page on the mmap so PTEs are wired before matvec workers read them.
                let mut p = 0usize;
                while p < b.len() {
                    // SAFETY: `p < b.len()` inside read-only mmap.
                    let _ = unsafe { std::ptr::read_volatile(b.as_ptr().add(p)) };
                    p += PAGE;
                }
            }
        };
        if tensors.len() == 1 {
            run(0);
        } else {
            host_pool().run_rows(tensors.len(), &|a, b| (a..b).for_each(run));
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (es, h, li, cold);
}

/// A decode row's picks on the host: each expert's gate and up rows, the
/// clamped SwiGLU, its down row, queued into the primary card's `dns`.
unsafe fn host_row(c: &Ctx, d: &Dev, h: &HostTier, es: &ExpertStream, li: usize, picks: &[(usize, usize)], x: &[f32]) -> Res<()> {
    let t = std::time::Instant::now();
    let (dim, inter, lim) = (h.dim, d.inter, es.layers[li].act.1);
    let pool = Some(host_pool());
    let _float = h.exact.then(crate::qtensor::enter_float_activations_scope);
    if let Ok(mut sc) = h.scratch.try_borrow_mut() {
        sc.cold.clear();
        for &(_, e) in picks {
            if es.ram.as_ref().is_none_or(|r| !r.at.contains_key(&(li, e))) {
                sc.cold.push(e);
            }
        }
        if !sc.cold.is_empty() {
            prefault_cold_experts(es, h, li, &sc.cold);
        }
    }
    if stats() {
        if let Ok(mut g) = HOST_SEEN.lock() {
            let m = g.get_or_insert_with(Default::default);
            for &(_, e) in picks {
                *m.entry((li as u16, e as u16)).or_insert(0) += 1;
                if es.ram.as_ref().is_none_or(|r| !r.at.contains_key(&(li, e))) {
                    HOST_FILE.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
    // Batched host dispatch: strictly exact float path for q4tp, or batched i8
    // path for q2tp when a8w8 is enabled. Mixed codecs retain the per-expert fallback.
    let batch_exact = if h.exact {
        if picks.iter().all(|&(_, e)| {
            let (g, u, d) = es.layers[li].experts[e];
            [g, u, d].iter().all(|&i| es.model.tensors[i].dtype == TensorDtype::Q4TiledP)
        }) {
            Some(true)
        } else if crate::qtensor::a8w8_enabled()
            && picks.iter().all(|&(_, e)| {
                let (g, u, d) = es.layers[li].experts[e];
                [g, u, d].iter().all(|&i| es.model.tensors[i].dtype == TensorDtype::Q2TiledP)
            })
        {
            Some(false)
        } else {
            None
        }
    } else if crate::qtensor::a8w8_enabled() {
        Some(false)
    } else {
        None
    };
    if let Some(use_exact) = batch_exact.filter(|_| host_batch()) {
        // every pick's gate and up in one dispatch of the pool, then every down
        let ws = picks.iter().map(|&(_, e)| host_bytes(es, li, e).ok_or("host tier: an expert outside the file")).collect::<Result<Vec<_>, _>>()?;
        let n = picks.len();
        let mut gu = vec![0f32; 2 * n * inter];
        let (gs, us) = gu.split_at_mut(n * inter);
        {
            let mut sets: Vec<crate::qtensor::HostRows<'_>> = Vec::with_capacity(2 * n);
            for ((w, dt), (gc, uc)) in ws.iter().zip(gs.chunks_mut(inter).zip(us.chunks_mut(inter))) {
                sets.push(crate::qtensor::HostRows { dtype: dt[0], bytes: w[0], rows: inter, x: 0, out: gc });
                sets.push(crate::qtensor::HostRows { dtype: dt[1], bytes: w[1], rows: inter, x: 0, out: uc });
            }
            if !crate::qtensor::tiledp_rows_host_many(&mut sets, &[x], dim, pool, use_exact) {
                return Err("host tier: experts outside the host's batched kernels".into());
            }
        }
        for (a, &b) in gs.iter_mut().zip(us.iter()) {
            let (gv, uv) = if lim > 0.0 { (a.min(lim), b.clamp(-lim, lim)) } else { (*a, b) };
            *a = gv / (1.0 + (-gv).exp()) * uv;
        }
        let mut ptrs = Vec::with_capacity(n);
        {
            let xs: Vec<&[f32]> = gs.chunks(inter).collect();
            let mut sets: Vec<crate::qtensor::HostRows<'_>> = Vec::with_capacity(n);
            for (i, (&(s, _), (w, dt))) in picks.iter().zip(&ws).enumerate() {
                let at = (li * h.rows_per_layer + s) * dim * 4;
                let row = h.out.host_mut(at, dim * 4).ok_or("host tier: a row past its block")?.as_mut_ptr();
                ptrs.push((s, row));
                // SAFETY: page-locked bytes of this pick alone (picks' places differ), 4-aligned
                let out = unsafe { std::slice::from_raw_parts_mut(row.cast::<f32>(), dim) };
                sets.push(crate::qtensor::HostRows { dtype: dt[2], bytes: w[2], rows: dim, x: i, out });
            }
            if !crate::qtensor::tiledp_rows_host_many(&mut sets, &xs, inter, pool, use_exact) {
                return Err("host tier: experts outside the host's batched kernels".into());
            }
        }
        for (s, row) in ptrs {
            // SAFETY: the row written above; the next write of it is a token later,
            // after the card's wait in `stream_row`
            unsafe { put_async(d.dns.ptr + (s * dim * 4) as u64, std::slice::from_raw_parts(row, dim * 4), c.stream)? };
        }
        h.picks.fetch_add(n as u64, Ordering::Relaxed);
        h.ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        return Ok(());
    }
    let (mut g, mut u) = (vec![0f32; inter], vec![0f32; inter]);
    for &(s, e) in picks {
        let (w, [dt, dtu, dt2]) = host_bytes(es, li, e).ok_or("host tier: an expert outside the file")?;
        let at = (li * h.rows_per_layer + s) * dim * 4;
        let row = h.out.host_mut(at, dim * 4).ok_or("host tier: a row past its block")?.as_mut_ptr();
        // SAFETY: page-locked bytes of this pick alone, 4-aligned (`at` a
        // multiple of 4 in a page-aligned block)
        let out = unsafe { std::slice::from_raw_parts_mut(row.cast::<f32>(), dim) };
        let ok = crate::qtensor::tiledp_rows_host(dt, w[0], x, inter, dim, &mut g, pool, h.exact)
            && crate::qtensor::tiledp_rows_host(dtu, w[1], x, inter, dim, &mut u, pool, h.exact);
        if !ok {
            return Err(format!("host tier: an expert of {dt:?} outside the host's kernels"));
        }
        for (a, &b) in g.iter_mut().zip(&u) {
            let (gv, uv) = if lim > 0.0 { (a.min(lim), b.clamp(-lim, lim)) } else { (*a, b) };
            *a = gv / (1.0 + (-gv).exp()) * uv;
        }
        if !crate::qtensor::tiledp_rows_host(dt2, w[2], &g, dim, inter, out, pool, h.exact) {
            return Err(format!("host tier: an expert of {dt2:?} outside the host's kernels"));
        }
        // SAFETY: the row written above; the next write of it is a token later,
        // after the card's wait in `stream_row`
        unsafe { put_async(d.dns.ptr + (s * dim * 4) as u64, std::slice::from_raw_parts(row, dim * 4), c.stream)? };
    }
    h.picks.fetch_add(picks.len() as u64, Ordering::Relaxed);
    h.ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Ok(())
}

const STAGES: [&str; 12] = ["engram", "mixes in", "q/kv", "compress", "index", "attention", "out proj", "streams", "router", "stream fix", "gate/up", "down"];
static STAGE_NS: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];
static PROF_ROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The streamed experts hottest first, `(layer, expert)`: the routing profile
/// of `CMF_DSV41_PROFILE`, else the one beside the file (`<file>.profile`, the
/// layout `CMF_QWEN_PROFILE` reads), then every expert not named, the first of
/// each layer before the second (an even share by index when there is no
/// profile); each expert's count in the profile (0: not in it); whether a
/// profile was read.
fn expert_rank_counts(model: &CmfModel, nl: usize, ne: usize) -> (Vec<(usize, usize)>, Vec<u32>, bool) {
    let path = std::env::var("CMF_DSV41_PROFILE").unwrap_or_else(|_| model.path.with_extension("profile").to_string_lossy().into_owned());
    let prof = crate::qwen4_exp::ExpertProfile::load(&path, nl, ne);
    let (mut list, counts) = prof.map(|p| (p.ranked(), p.ranked_counts())).unwrap_or_default();
    let profiled = !list.is_empty();
    let mut chosen = vec![false; nl * ne];
    let mut cnt = Vec::with_capacity(nl * ne);
    let mut kept = Vec::with_capacity(nl * ne);
    for (i, &(l, x)) in list.iter().enumerate() {
        if l < nl && x < ne && !std::mem::replace(&mut chosen[l * ne + x], true) {
            kept.push((l, x));
            cnt.push(counts.get(i).copied().unwrap_or(0));
        }
    }
    list = kept;
    for x in 0..ne {
        for l in 0..nl {
            if !chosen[l * ne + x] {
                chosen[l * ne + x] = true;
                list.push((l, x));
                cnt.push(0);
            }
        }
    }
    (list, cnt, profiled)
}

/// `CMF_DSV41_DEAL=w`: the profile's hottest experts dealt over the cards by
/// their picks, this card taking w of an expert card's share (it also runs the
/// dense layers and caches a call's picks); unset or 0, this card pins the
/// hottest and the expert cards the next in turn.
fn deal_weight() -> Option<f64> {
    std::env::var("CMF_DSV41_DEAL").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|&w| w > 0.0 && w.is_finite())
}

/// The top of `ranked` dealt over cards of capacities `cap` (this card first)
/// so that each card's picks over its weight `wt` stay even: each expert,
/// hottest first, to the card lowest by that measure with room left.
fn deal_cards(ranked: &[(usize, usize)], counts: &[u32], cap: &[usize], wt: &[f64]) -> Vec<Vec<(usize, usize)>> {
    let mut got: Vec<Vec<(usize, usize)>> = cap.iter().map(|&c| Vec::with_capacity(c)).collect();
    let mut load = vec![0f64; cap.len()];
    let room: usize = cap.iter().sum();
    for (i, &lx) in ranked.iter().enumerate().take(room) {
        let Some(c) = (0..cap.len()).filter(|&c| got[c].len() < cap[c]).min_by(|&a, &b| (load[a] / wt[a]).total_cmp(&(load[b] / wt[b])).then(wt[b].total_cmp(&wt[a])).then(a.cmp(&b))) else { break };
        got[c].push(lx);
        load[c] += counts.get(i).copied().unwrap_or(0).max(1) as f64;
    }
    got
}

/// Whether a streaming card pins experts for good in the slots a call does
/// not need (`CMF_DSV41_PIN=0`: every slot a cache of the last picks, the
/// RAM tier sized for all the experts).
fn pin_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_DSV41_PIN").as_deref() != Ok("0"))
}

/// Warps a tile of a decode row's expert launches (`CMF_DSV41_KS=8|16`): the
/// `k16` index of `mmpk`. 8 below sm_80, where a row's sums are the lanes' own
/// (`CMF_HYB_VDOT`; 4x V100, q4tp: 12.9 against 12.4 tok/s), else 16.
fn moe_k16() -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| match std::env::var("CMF_DSV41_KS").as_deref() {
        Ok("8") => 0,
        Ok("16") => 1,
        _ => (super::super::cc_major() >= 8) as usize,
    })
}

fn prof() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_DSV41_PROF").as_deref() == Ok("1"))
}

/// Where the decode rows' picks ran, every 64 rows, with no syncs added
/// (`CMF_DSV41_STATS=1`; `CMF_DSV41_PROF=1` too).
fn stats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| prof() || std::env::var("CMF_DSV41_STATS").as_deref() == Ok("1"))
}

/// Decode picks the primary card ran from its slots, and the ones read into
/// them for the row.
static PICKS0: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
static STAT_ROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The host's decode picks since the last report (`stats`): each expert's
/// count, and the picks read from the file rather than the RAM tier.
static HOST_SEEN: Mutex<Option<std::collections::HashMap<(u16, u16), u32>>> = Mutex::new(None);
static HOST_FILE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(target_os = "linux")]
static STORAGE_READ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Linux accounting for actual storage reads, not mmap accesses in the page cache.
#[cfg(target_os = "linux")]
fn read_bytes() -> Option<u64> {
    std::fs::read_to_string("/proc/self/io").ok()?.lines().find_map(|l| l.strip_prefix("read_bytes: ")?.parse().ok())
}

fn picks_report(d: &Dev, rows: u64) {
    let take = |a: &std::sync::atomic::AtomicU64| a.swap(0, Ordering::Relaxed);
    let mut line = format!("card 0 {} (+{} read in)", take(&PICKS0[0]), take(&PICKS0[1]));
    for r in &d.remotes {
        line += &format!(", card {} {}", r.c.ordinal, take(&r.picks));
    }
    if let Some(h) = &d.host {
        let (n, ns) = (take(&h.picks), take(&h.ns));
        line += &format!(", host {n} ({:.3} ms each)", ns as f64 / 1e6 / n.max(1) as f64);
        let seen = HOST_SEEN.lock().ok().and_then(|mut g| g.take()).unwrap_or_default();
        let again: u32 = seen.values().map(|&c| c - 1).sum();
        let hot = seen.values().filter(|&&c| c >= 4).count();
        line += &format!(" [{} from the file, {} experts, {again} picks again, {hot} picked 4+ times]", take(&HOST_FILE), seen.len());
    }
    if let Some(warm) = d.host.as_ref().and_then(|h| h.warm.as_ref()) {
        line += &format!(", {} async promotions", warm.borrow_mut().take_count());
    }
    #[cfg(target_os = "linux")]
    {
        let bytes = take(&STORAGE_READ);
        if bytes != u64::MAX {
            line += &format!(", {:.2} MB storage read/row", bytes as f64 / (rows * 1_000_000) as f64);
        }
    }
    tracing::info!("deepseek_v41 CUDA picks of {rows} decode rows: {line}");
}

/// Closes stage `i` when profiling: syncs and adds its time.
fn st(c: &Ctx, i: usize, t: &mut std::time::Instant) -> Res<()> {
    if prof() {
        c.sync()?;
        STAGE_NS[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        *t = std::time::Instant::now();
    }
    Ok(())
}

/// The stage table of the calls since the last one (`CMF_DSV41_PROF=1`).
fn prof_report(calls: &str, rows: u64) {
    let row: Vec<String> = STAGES.iter().zip(&STAGE_NS).map(|(n, v)| format!("{n} {:.2}", v.swap(0, Ordering::Relaxed) as f64 / 1e6)).collect();
    tracing::info!("deepseek_v41 CUDA {calls}, {rows} rows, ms: {}", row.join(", "));
}

/// The matrix of the file behind `t`, when the arm has tiles for its codec.
fn gw_of(t: &QTensor) -> Option<(Arc<CmfModel>, GraphW<'static>)> {
    use cortiq_core::TensorDtype as D;
    let idx = t.model_idx()?;
    let model = t.model_arc()?;
    let dtype = model.tensors.get(idx)?.dtype;
    if !matches!(dtype, D::Q4TiledP | D::Q2TiledP | D::Q8_2f | D::Q8Row | D::Q4Tiled) || t.cols() % 32 != 0 {
        return None;
    }
    let kind = if matches!(dtype, D::Q8_2f | D::Q8Row) { 7 } else { 6 };
    Some((model, GraphW { idx, kind, row_scale: &[], data: &[], prism: crate::gpu::GraphPrismOp::None, affine: false }))
}

fn f32b(v: &[f32]) -> Res<Buf> {
    Buf::from_slice(v)
}

/// Every row of a matrix as f32 on the card.
fn rows_f32(t: &QTensor) -> Res<Buf> {
    let (r, n) = (t.rows(), t.cols());
    let mut v = vec![0f32; r * n];
    for (i, o) in v.chunks_mut(n).enumerate() {
        t.row_f32(i, o);
    }
    f32b(&v)
}

fn tiles(c: &Ctx, st: &mut State, t: &QTensor) -> Res<Arc<DevMat>> {
    let (model, gw) = gw_of(t).ok_or("a dense weight outside the arm's codecs")?;
    hmat(c, st, &model, &gw, t.rows(), t.cols())
}

/// A tile matrix's rows `r0 .. r0 + rows` (r0 a multiple of 16) as a matrix.
fn sub_rows(m: &DevMat, r0: usize, rows: usize) -> Res<DevMat> {
    let (t, gpr) = (r0 / 16, m.cols / 32);
    let at = |b: &Buf, off: usize| Buf { ptr: b.ptr + off as u64, bytes: b.bytes.saturating_sub(off), owned: false, slab: None };
    // bytes a tile group of the body, then of the two side planes' rows
    let (w, a0, a1) = match m.kind {
        6 => (256, t * gpr * 16, r0 * 8),
        1 => (128, t * gpr * 16, r0 * 8),
        10 => (256, t * gpr * 32, 0),
        k => return Err(format!("a grouped projection of tile kind {k}")),
    };
    Ok(DevMat { kind: m.kind, rows, cols: m.cols, w: Arc::new(at(&m.w, t * gpr * w)), aux0: m.aux0.as_ref().map(|b| at(b, a0)), aux1: m.aux1.as_ref().map(|b| at(b, a1)), held: 0 })
}

/// `y[r] = W x[r]` for a small f32 matrix: a launch for a few rows, cuBLAS past that.
#[allow(clippy::too_many_arguments)]
unsafe fn fmv(c: &Ctx, f: &Fx, w: u64, rows: usize, cols: usize, x: u64, y: u64, n: usize) -> Res<()> {
    unsafe {
        if n > NMAX {
            return c.gemm(true, false, rows, n, cols, 1.0, w, cols, x, cols, 0.0, y, rows, Gemm::F32);
        }
        let (r_i, c_i) = (rows as i32, cols as i32);
        c.launch(f.fmv, (rows.div_ceil(8) as u32, n as u32), 256, 0, kargs!(w, r_i, c_i, x, c_i, y, r_i))
    }
}

/// `y [n][ldy] = W x` for a prompt call's rows (`x` f16 `[n][ldx]`): the
/// weight's tiles expanded to f16, a band at a time, and cuBLAS.
#[allow(clippy::too_many_arguments)]
unsafe fn wmul(c: &Ctx, fx: &HFuncs, b: &Big, m: &DevMat, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Res<()> {
    let (rows_i, cols_i, wd) = (m.rows as i32, m.cols as i32, b.wd.ptr);
    let ntile = m.rows.div_ceil(16);
    let band = (b.wd_elems / m.cols / 16).max(1);
    let mut t0 = 0usize;
    unsafe {
        while t0 < ntile {
            let nt = band.min(ntile - t0);
            let (r0, nr) = (t0 * 16, (nt * 16).min(m.rows - t0 * 16));
            let threads = (nt * (m.cols / 32) * 32) as u64;
            let (t0_i, nt_i) = (t0 as i32, nt as i32);
            if m.kind == 5 {
                let dual_i = 0i32;
                c.launch(fx.expand_i8, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(m.w.ptr, m.aux1(), m.aux0(), wd, rows_i, cols_i, t0_i, nt_i, dual_i))?;
            } else {
                c.launch(fx.expand_pr, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(m.w.ptr, m.aux0(), m.aux1(), wd, rows_i, cols_i, t0_i, nt_i))?;
            }
            c.gemm(true, false, nr, n, m.cols, 1.0, wd, m.cols, x, ldx, 0.0, y + (r0 * 4) as u64, ldy, Gemm::Half)?;
            t0 += nt;
        }
    }
    Ok(())
}

fn job(m: &DevMat, rows: usize, kind: i32, lim: f32) -> HyJob {
    HyJob { w: m.w.ptr, aux0: m.aux0(), aux1: m.aux1(), rows: rows as i32, kind, lim, ..job_zero() }
}

/// The card bytes of one matrix (0: not a tile matrix).
fn tile_bytes(t: &QTensor, rows: usize) -> usize {
    gw_of(t).map_or(0, |(m, g)| card_bytes(&m, g.idx, rows, t.cols()))
}

/// The card bytes of one expert's slot: the gate/up pair and the down tiles.
fn expert_bytes(x: &Dsv41Expert, inter: usize, dim: usize) -> usize {
    tile_bytes(&x.w1, 2 * inter) + tile_bytes(&x.w2, dim) + 512
}

/// The stack fits the arm: its geometry and the codecs of its matrices.
fn admits(g: &Globals, layers: &[Layer], cfg: &Cfg, draft: Option<&Dsv41Draft>) -> Res<()> {
    let geom = cfg.hc_mult == 4
        && cfg.dim % 64 == 0
        && cfg.head_dim % 64 == 0
        && cfg.head_dim <= 512
        && cfg.rope_head_dim <= cfg.head_dim
        && cfg.index_head_dim % 32 == 0
        && cfg.index_head_dim <= 256
        && cfg.index_heads <= 32
        && cfg.q_lora_rank % 32 == 0
        && cfg.moe_inter % 32 == 0
        && cfg.o_lora_rank % 16 == 0
        && (cfg.o_groups * cfg.o_lora_rank) % 32 == 0
        && cfg.n_routed_experts <= 1023
        && (1..=31).contains(&cfg.top_k);
    if !geom {
        return Err("a geometry outside the arm's".into());
    }
    let tiled = |t: &QTensor, what: &str| if gw_of(t).is_some() { Ok(()) } else { Err(format!("{what} is not in a codec with tiles")) };
    tiled(&g.head, "the head")?;
    for (li, l) in layers.iter().chain(draft.iter().flat_map(|d| &d.layers)).enumerate() {
        for (t, what) in [(&l.wq_a, "wq_a"), (&l.wkv, "wkv"), (&l.wq_b, "wq_b"), (&l.wo_a, "wo_a"), (&l.wo_b, "wo_b")] {
            tiled(t, &format!("layer {li} {what}"))?;
        }
        if let Some(i) = &l.indexer {
            tiled(&i.wq_b, &format!("layer {li} indexer.wq_b"))?;
        }
        if let Some(e) = &l.engram {
            tiled(&e.wkv, &format!("layer {li} engram.wkv"))?;
        }
        for x in l.experts.iter().chain(std::iter::once(&l.shared)) {
            for t in [&x.w1, &x.w2, &x.w3] {
                tiled(t, &format!("layer {li}: an expert"))?;
            }
        }
    }
    if let Some(d) = draft {
        tiled(&d.main_proj, "the drafter's main_proj")?;
        tiled(&d.markov_head, "the drafter's Markov head")?;
        let rank = d.markov_embed.cols();
        if d.main_proj.cols() != d.targets.len() * cfg.dim || d.markov_head.cols() != rank || rank > 1024 || d.confidence.len() != cfg.dim + rank || d.block > NMAX || d.block == 0 || d.cfg.top_k > cfg.top_k || d.cfg.n_routed_experts > cfg.n_routed_experts {
            return Err("a drafter outside the arm's geometry".into());
        }
    }
    Ok(())
}

/// What the drafter takes on the card.
fn draft_bytes(d: &Dsv41Draft, cfg: &Cfg, rows: usize) -> usize {
    let whole = |t: &QTensor| tile_bytes(t, t.rows());
    let blocks: usize = d
        .layers
        .iter()
        .map(|l| {
            [&l.wq_a, &l.wkv, &l.wq_b, &l.wo_a, &l.wo_b].into_iter().map(whole).sum::<usize>()
                + l.experts.iter().chain(std::iter::once(&l.shared)).map(|x| expert_bytes(x, cfg.moe_inter, cfg.dim)).sum::<usize>()
                + (cfg.window + rows) * cfg.head_dim * 2
                + (8 << 20)
        })
        .sum();
    blocks + whole(&d.main_proj) + whole(&d.markov_head) + d.markov_embed.rows() * d.markov_embed.cols() * 2 + rows * cfg.dim * (2 * d.targets.len() + 4) + (16 << 20)
}

fn funcs(c: &Ctx, cfg: &Cfg) -> Res<Fx> {
    let module = compile(
        SRC,
        vec![
            format!("-DH={}", cfg.dim),
            format!("-DNS={}", cfg.hc_mult),
            format!("-DNH={}", cfg.n_heads),
            format!("-DHD={}", cfg.head_dim),
            format!("-DRD={}", cfg.rope_head_dim),
            format!("-DNI={}", cfg.index_heads),
            format!("-DID={}", cfg.index_head_dim),
            format!("-DQL={}", cfg.q_lora_rank),
            "-std=c++17".into(),
        ],
        c.arch,
    )?;
    Ok(Fx {
        ladder: func(module, "hy_d4_ladder")?,
        input: func(module, "hy_d4_in")?,
        fold: func(module, "hy_d4_fold")?,
        out: func(module, "hy_d4_out")?,
        fmv: func(module, "hy_d4_fmv")?,
        verify_gather: func(module, "hy_d4_verify_gather")?,
        qkv: func(module, "hy_d4_qkv")?,
        comp: func(module, "hy_d4_comp")?,
        iscore: func(module, "hy_d4_iscore")?,
        isel: func(module, "hy_d4_isel")?,
        cand: func(module, "hy_d4_cand")?,
        attn: func(module, "hy_d4_attn")?,
        merge: func(module, "hy_d4_merge")?,
        route1: func(module, "hy_d4_route1")?,
        topk: func(module, "hy_d4_topk")?,
        engram: func(module, "hy_d4_engram")?,
        h16: func(module, "hy_d4_h16")?,
        tap: func(module, "hy_d4_tap")?,
        rms: func(module, "hy_d4_rms")?,
        mkrow: func(module, "hy_d4_mkrow")?,
        pick: func(module, "hy_d4_pick")?,
        conf: func(module, "hy_d4_conf")?,
    })
}

/// What the stack takes beside its experts, for calls of `rows` rows.
struct Plan {
    dense: usize,
    caches: usize,
    spare: usize,
}

impl Plan {
    fn new(g: &Globals, layers: &[Layer], cfg: &Cfg, ctx: usize, rows: usize) -> Self {
        let nm = (2 + cfg.hc_mult) * cfg.hc_mult;
        let whole = |t: &QTensor| tile_bytes(t, t.rows());
        let dense = layers
            .iter()
            .map(|l| {
                [&l.wq_a, &l.wkv, &l.wq_b, &l.wo_a, &l.wo_b].into_iter().map(whole).sum::<usize>()
                    + l.indexer.as_ref().map_or(0, |i| whole(&i.wq_b))
                    + l.engram.as_ref().map_or(0, |e| whole(&e.wkv))
                    + l.compressor.as_ref().map_or(0, |_| 2 * cfg.head_dim * cfg.dim * 4)
                    + expert_bytes(&l.shared, cfg.moe_inter, cfg.dim)
                    + 2 * nm * cfg.hc_mult * cfg.dim * 4
                    + l.gate.rows() * cfg.dim * 4
                    + (256 << 10)
            })
            .sum::<usize>()
            + whole(&g.head);
        // a window ring a layer, the compressed and the index keys a source
        let caches = layers.len() * (cfg.window + rows) * cfg.head_dim * 2 + cfg.kv_sources.iter().map(|&s| ctx / cfg.ratio(s).max(1) * (cfg.head_dim + cfg.index_head_dim) * 2).sum::<usize>();
        let default_spare = if super::super::card_total() <= (24 << 30) { 640 << 20 } else { 1 << 30 };
        let spare = std::env::var("CMF_HYB_RESERVE_MB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(default_spare, |mb| mb << 20);
        Self { dense: dense + dense / 64, caches, spare }
    }

    /// The buffers of calls of `r` rows.
    fn call(cfg: &Cfg, ctx: usize, r: usize) -> usize {
        let (dim, hd, qs) = (cfg.dim, cfg.head_dim, cfg.n_heads * cfg.head_dim);
        let mid = cfg.o_groups * cfg.o_lora_rank;
        let nk = r.max(NMAX) * (cfg.top_k + 1);
        r * (cfg.hc_mult * dim * 4 + dim * 24 + qs * 12 + mid * 10 + (cfg.q_lora_rank + 2 * hd) * 8 + cfg.index_heads * cfg.index_head_dim * 4 + cfg.n_routed_experts * 4 + cfg.index_topk * 4)
            + r * (cfg.hc_mult + 1) * dim * 4
            + nk * (dim * 8 + cfg.moe_inter * 4)
            + keys_cap().min(r * ctx * 2)
            + ATT_ROWS.min(r) * cfg.n_heads * (cfg.window.div_ceil(KT) + cfg.index_topk.div_ceil(KT)) * (hd + 2) * 4
            + if r > NMAX { wd_bytes_cap() } else { 0 }
    }

    fn beside(&self, cfg: &Cfg, ctx: usize, r: usize) -> usize {
        self.dense + self.caches + self.spare + Self::call(cfg, ctx, r)
    }
}

fn wd_bytes_cap() -> usize {
    let cap = if super::super::card_total() <= (24 << 30) { 64 << 20 } else { 128 << 20 };
    wd_cap().max(cap)
}

#[allow(clippy::too_many_lines)]
fn build(c: &Ctx, st: &mut State, model: &Arc<CmfModel>, g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<Dev> {
    use cortiq_core::TensorDtype as D;
    let t0 = std::time::Instant::now();
    admits(g, layers, cfg, None)?;
    let mut drafter = g.draft.as_ref().filter(|d| match admits(g, &[], cfg, Some(d)) {
        Ok(()) => true,
        Err(e) => {
            tracing::info!("deepseek_v41 on CUDA: no drafts ({e})");
            false
        }
    });
    let slabs = super::super::SlabScope::enter();
    let hfx = match st.hyb.funcs.values().next() {
        Some(f) => f.clone(),
        None => {
            let f = Arc::new(load_funcs(c, 1, 128)?);
            st.hyb.funcs.insert((1, 128), f.clone());
            f
        }
    };
    let fx = funcs(c, cfg)?;
    let f4 = |n: usize| Buf::new(n * 4);
    let h2 = |n: usize| Buf::new(n * 2 + 64);
    let zeroed = |bytes: usize| -> Res<Buf> {
        let b = Buf::new(bytes + 64)?;
        unsafe { cu::memset_d8_async(b.ptr, 0, b.bytes, c.stream).map_err(derr)? };
        Ok(b)
    };
    let (dim, nh, hd, ql, ns) = (cfg.dim, cfg.n_heads, cfg.head_dim, cfg.q_lora_rank, cfg.hc_mult);
    let (ni, id, qs) = (cfg.index_heads, cfg.index_head_dim, nh * hd);
    let (og, ol) = (cfg.o_groups, cfg.o_lora_rank);
    let mid = og * ol;
    let (e, k, inter) = (cfg.n_routed_experts, cfg.top_k, cfg.moe_inter);
    let nm = (2 + ns) * ns;
    let ctx = context();
    let mut graph_layers = layers.iter().map(|l| (l, cfg, true)).collect::<Vec<_>>();

    // the prompt path expands every dense weight to f16
    let wide = |t: &QTensor| gw_of(t).is_some_and(|(m, g)| matches!(m.tensors[g.idx].dtype, D::Q4TiledP | D::Q8_2f | D::Q8Row));
    let big_on = bmax() > NMAX
        && prec().0 == Gemm::Half
        && layers.iter().all(|l| [&l.wq_a, &l.wkv, &l.wq_b, &l.wo_a, &l.wo_b].into_iter().all(wide) && l.indexer.as_ref().is_none_or(|i| wide(&i.wq_b)));

    // what the weights take, and whether the experts all stay on the card
    let slot = layers.iter().flat_map(|l| &l.experts).map(|x| expert_bytes(x, inter, dim)).max().unwrap_or(0).next_multiple_of(1 << 16);
    let need_exp: usize = layers.iter().flat_map(|l| &l.experts).map(|x| expert_bytes(x, inter, dim)).sum();
    let mut rows = if big_on { bmax() } else { NMAX };
    let mut plan = Plan::new(g, layers, cfg, ctx, rows);
    let all = need_exp + need_exp / 256;
    if super::super::card_total() <= (24 << 30) || std::env::var("CMF_DSV41_STREAM").as_deref() == Ok("1") || plan.beside(cfg, ctx, rows.min(128)) + all > super::super::card_free() {
        super::super::dsv41_vit::release_locked(c);
    }
    let free = super::super::card_free();
    let streamed = std::env::var("CMF_DSV41_STREAM").as_deref() == Ok("1") || plan.beside(cfg, ctx, rows.min(128)) + all > free;
    let zc = zc_on() && !host_on();
    let zc_swaps = zc && zc_swaps_on();
    let call_slots_want = std::env::var("CMF_DSV41_CALL_SLOTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or_else(
            || {
                if zc_swaps {
                    zc_swap_slots()
                } else if zc {
                    if small_card() { 2 * k + 16 } else { 0 }
                } else if small_card() {
                    (GRAPH_ROWS * k + 16).max(64)
                } else {
                    2 * e.min(rows * k).max(k) + 16
                }
            },
            |v| if zc && !zc_swaps { v } else { v.max(2 * k + 16) },
        );
    // the drafter beside experts that all stay; on a streaming card only when
    // asked for (`CMF_DSV41_SPEC=N`): its room holds experts, and a round's
    // rows pick more of them, so the misses grow faster than the tokens (an
    // RTX PRO 6000 with the 128-expert cut: 60.7 tok/s without, 20.5 with)
    if let Some(d) = drafter {
        let need = draft_bytes(d, cfg, rows);
        // `CMF_DSV41_SPEC=auto` loads it and lets the timed rounds pick the drafts.
        // Leave room for one call's picks plus pinned slots on the primary card.
        let asked = std::env::var("CMF_DSV41_SPEC").is_ok_and(|v| v.trim() == "auto" || v.trim().parse::<usize>().is_ok_and(|n| n > 0));
        let fits = if streamed { asked && plan.beside(cfg, ctx, rows.min(128)) + need + (call_slots_want.min(e.min(NMAX * k) + 64)) * slot <= free } else { plan.beside(cfg, ctx, rows.min(128)) + all + need <= free };
        if fits {
            plan.dense += need;
            graph_layers.extend(d.layers.iter().map(|l| (l, &d.cfg, false)));
        } else if streamed {
            tracing::info!("deepseek_v41 on CUDA: the drafter left out, its {:.1} GB hold experts instead (CMF_DSV41_SPEC=N or auto loads it)", need as f64 / 1e9);
            drafter = None;
        } else {
            tracing::info!("deepseek_v41 on CUDA: no room for the drafter ({:.1} GB)", need as f64 / 1e9);
            drafter = None;
        }
    }
    if !streamed {
        while rows > NMAX && plan.beside(cfg, ctx, rows) + all > free {
            rows = (rows / 2).max(NMAX);
        }
    } else {
        // Wave-streamed prefill needs only `call_slots_want` dynamic slots (min 2*k + 16)
        // for any `rows`, instead of holding all `2 * e` call picks at once.
        let min_wave_slots = if call_slots_want == 0 { 1 } else if rows > NMAX { call_slots_want.max(2 * k + 16) } else { e.min(NMAX * k) + 2 };
        loop {
            let slots = free.saturating_sub(plan.beside(cfg, ctx, rows)) / slot.max(1);
            if slots >= min_wave_slots {
                break;
            }
            if rows <= NMAX {
                if slots < e.min(NMAX * k) + 2 {
                    return Err(format!(
                        "{:.1} GB of dense weights, caches and buffers leave room for {slots} experts of {} MB on the card (CMF_DSV41_CTX, CMF_HYB_RESERVE_MB)",
                        plan.beside(cfg, ctx, rows) as f64 / 1e9,
                        slot >> 20
                    ));
                }
                break;
            }
            rows = (rows / 2).max(NMAX);
        }
    }
    let small = rows.min(NMAX);
    let nk = rows.max(NMAX) * (k + 1);
    let jmax = e + 1 + nk.div_ceil(64) + 1;
    let hj = std::mem::size_of::<HyJob>();
    let ringlen = cfg.window + rows;

    // the call's buffers the layers' jobs name
    let (yqa, ykv, yq) = (f4(rows * ql)?, f4(rows * hd)?, f4(rows * qs)?);
    let yiq = f4(rows * ni * id)?;
    let po = [zeroed(small * qs * 2)?, zeroed(small * qs * 2)?];
    let mp = [zeroed(small * mid * 2)?, zeroed(small * mid * 2)?];
    let ya = f4(rows * dim)?;
    let eng_y = if layers.iter().any(|l| l.engram.is_some()) { Some(f4(rows * (ns + 1) * dim)?) } else { None };

    let mut srcs = Vec::with_capacity(cfg.kv_sources.len());
    for &s in &cfg.kv_sources {
        let cap = (ctx / cfg.ratio(s).max(1)).next_multiple_of(IT);
        let d = SrcD { ck: h2(cap * hd)?, ik: h2(cap * id)?, cap };
        c.kv_bytes.fetch_add((d.ck.bytes + d.ik.bytes) as u64, Ordering::Relaxed);
        srcs.push(d);
    }
    let max_cap = srcs.iter().map(|s| s.cap).max().unwrap_or(IT);
    let key_rows = (keys_cap() / (max_cap * 2)).clamp(1, rows);

    let lim = cfg.swiglu_limit.max(0.0);
    let mut dl: Vec<LayerD> = Vec::with_capacity(graph_layers.len());
    let mut stream_layers: Vec<StreamLayer> = Vec::new();
    for (li, &(l, cfg, main)) in graph_layers.iter().enumerate() {
        let (e, k, streamed) = (cfg.n_routed_experts, cfg.top_k, streamed && main);
        let (wq_a, wkv, wq_b) = (tiles(c, st, &l.wq_a)?, tiles(c, st, &l.wkv)?, tiles(c, st, &l.wq_b)?);
        let (wo_a, wo_b) = (tiles(c, st, &l.wo_a)?, tiles(c, st, &l.wo_b)?);
        if wo_a.rows != mid || wo_a.cols * og != qs || wo_b.cols != mid || wq_b.rows != qs || wkv.rows != hd {
            return Err(format!("layer {li}: attention projections outside the geometry"));
        }
        let ratio = if main { cfg.ratio(li) } else { 0 };
        let src = if ratio > 0 {
            let s = cfg.kv_source(li).and_then(|s| cfg.kv_sources.iter().position(|&x| x == s));
            Some(s.ok_or_else(|| format!("layer {li}: no KV source"))?)
        } else {
            None
        };
        let idx = match &l.indexer {
            Some(ix) => Some(IdxD { wq: tiles(c, st, &ix.wq_b)?, wp: rows_f32(&ix.weights_proj)? }),
            None => None,
        };
        let opt = |t: Option<&QTensor>| t.map(rows_f32).transpose();
        let comp = match &l.compressor {
            Some(cp) => {
                let raw = if cp.ratio > 1 { (rows + 8) * hd } else { 1 };
                Some(CompD {
                    wkv: rows_f32(&cp.wkv)?,
                    wgate: opt(cp.wgate.as_ref())?,
                    norm: f32b(&cp.norm)?,
                    wk: opt(l.indexer.as_ref().and_then(|i| i.wk.as_ref()))?,
                    kn: l.indexer.as_ref().and_then(|i| i.k_norm.as_ref()).map(|v| f32b(v)).transpose()?,
                    rk: f4(raw)?,
                    rg: f4(raw)?,
                })
            }
            None => None,
        };
        let eng = match (&l.engram, &eng_y) {
            (Some(en), Some(y)) => {
                let wkv = tiles(c, st, &en.wkv)?;
                let cols = wkv.cols;
                if wkv.rows != (ns + 1) * dim || en.q_weight.len() != ns * dim || en.k_weight.len() != ns * dim {
                    return Err(format!("layer {li}: an n-gram projection of {} rows", wkv.rows));
                }
                let sets = (0..rows.div_ceil(NMAX)).map(|q| mmaset(&[(&wkv, y.ptr + (q * NMAX * wkv.rows * 4) as u64, 0, wkv.rows, wkv.rows)])).collect::<Res<Vec<_>>>()?;
                Some(EngD { sets, qw: f32b(&en.q_weight)?, kw: f32b(&en.k_weight)?, rows: [h2(rows * cols)?, zeroed(small * cols * 2)?], wkv })
            }
            _ => None,
        };
        let set_a = mmaset(&[(&wq_a, yqa.ptr, 0, ql, ql), (&wkv, ykv.ptr, 0, hd, hd)])?;
        let mut jb: Vec<JobSpec> = vec![(&wq_b, yq.ptr, 0, qs, qs)];
        if let Some(i) = &idx {
            jb.push((&i.wq, yiq.ptr, 0, ni * id, ni * id));
        }
        let set_b = mmaset(&jb)?;
        // the output's groups: each takes its own heads' rows
        let groups = (0..og).map(|q| sub_rows(&wo_a, q * ol, ol)).collect::<Res<Vec<_>>>()?;
        let jobs: Vec<JobSpec> = groups.iter().enumerate().map(|(q, v)| (v, mp[0].ptr + (q * ol * 2) as u64, 0, mid, ol)).collect();
        let offs: Vec<i32> = (0..og).map(|q| (q * wo_a.cols) as i32).collect();
        let set_oa = mmaset_core(&jobs, 6 | PLANE_OUT, Some(&offs), 0.0, 0)?;
        let set_ob = mmaset(&[(&wo_b, ya.ptr, 0, dim, dim)])?;

        // the experts, the shared one behind the routed ones in the tables
        let mut mats = vec![wo_a];
        let mut one = |st: &mut State, x: &Dsv41Expert| -> Res<(HyJob, HyJob)> {
            let codec = "an expert outside the arm's codecs";
            let ((m, gg), (_, gu), (_, gd)) = (gw_of(&x.w1).ok_or(codec)?, gw_of(&x.w3).ok_or(codec)?, gw_of(&x.w2).ok_or(codec)?);
            let pm = hmat_pair(c, st, &m, &gg, &gu, inter, dim)?;
            let dm = hmat(c, st, &m, &gd, dim, inter)?;
            let j = (job(&pm, 2 * inter, pm.kind as i32 | 0x100, lim), job(&dm, dim, dm.kind as i32, 0.0));
            mats.push(pm);
            mats.push(dm);
            Ok(j)
        };
        let mut table = Vec::with_capacity(e + 1);
        if streamed {
            let ids = l.experts.iter().map(|x| Some((x.w1.model_idx()?, x.w3.model_idx()?, x.w2.model_idx()?))).collect::<Option<Vec<_>>>().ok_or("an expert outside the file")?;
            stream_layers.push(StreamLayer {
                slot_of: vec![None; ids.len()],
                fixed: vec![None; ids.len()],
                experts: ids,
                inter,
                hidden: dim,
                tables: Vec::new(),
                act: (0, lim),
                marker: (job_zero(), job_zero()),
            });
            table.resize(e, (job_zero(), job_zero()));
        } else {
            for x in &l.experts {
                table.push(one(st, x)?);
            }
        }
        table.push(one(st, &l.shared)?);
        let shared_jobs = *table.last().ok_or("missing shared expert job")?;
        let (gu_t, dn_t): (Vec<HyJob>, Vec<HyJob>) = table.into_iter().unzip();
        // a streamed layer's slots are built in the file's codec: the shared
        // expert's when every routed one has it (`CMF_DSV41_STREAM_KD=0`: the
        // all-codec kernels)
        let dt = |x: &Dsv41Expert| [x.w1.model_dtype(), x.w3.model_dtype(), x.w2.model_dtype()];
        let uniform = streamed && std::env::var("CMF_DSV41_STREAM_KD").as_deref() != Ok("0") && dt(&l.shared).iter().all(Option::is_some) && l.experts.iter().all(|x| dt(x) == dt(&l.shared));
        let one_kd = |t: &[HyJob]| {
            let d = t.last().and_then(|j| kd_of(j.kind & 0xFF))?;
            (if streamed { uniform } else { t.iter().all(|j| kd_of(j.kind & 0xFF) == Some(d)) }).then_some(d)
        };
        let mut bias = l.gate_bias.clone();
        bias.extend_from_slice(l.gate_bias_vl.as_deref().unwrap_or(&l.gate_bias));
        if bias.len() != 2 * e || l.gate.rows() != e || l.experts.len() != e {
            return Err(format!("layer {li}: a router of {} rows and {} biases for {} experts", l.gate.rows(), bias.len() / 2, l.experts.len()));
        }
        let scale_base = |s: &[f32; 3], b: &[f32]| f32b(&s.iter().chain(b).copied().collect::<Vec<f32>>());
        dl.push(LayerD {
            ratio,
            e,
            k,
            src,
            attn_norm: f32b(&l.attn_norm)?,
            ffn_norm: f32b(&l.ffn_norm)?,
            q_norm: f32b(&l.q_norm)?,
            kv_norm: f32b(&l.kv_norm)?,
            sink: f32b(&l.attn_sink)?,
            hc: [f32b(&l.hc_attn_fn)?, f32b(&l.hc_ffn_fn)?],
            hc_sb: [scale_base(&l.hc_attn_scale, &l.hc_attn_base)?, scale_base(&l.hc_ffn_scale, &l.hc_ffn_base)?],
            wq_a,
            wkv,
            wq_b,
            wo_b,
            groups,
            set_a,
            set_b,
            set_oa,
            set_ob,
            ring: h2(ringlen * hd)?,
            comp,
            idx,
            eng,
            router: rows_f32(&l.gate)?,
            bias: f32b(&bias)?,
            kd: (one_kd(&gu_t), one_kd(&dn_t)),
            gu_t: Buf::from_slice(&gu_t)?,
            dn_t: Buf::from_slice(&dn_t)?,
            shared_jobs,
            _mats: mats,
        });
    }
    let head = tiles(c, st, &g.head)?;
    let vocab = head.rows;
    let logits = f4(NMAX * vocab)?;
    let head_set = mmaset(&[(&head, logits.ptr, 0, vocab, vocab)])?;
    let blocks = dl.split_off(layers.len());
    let draft = match drafter {
        Some(dr) => {
            let (rank, nt) = (dr.markov_embed.cols(), dr.targets.len());
            let (proj, mk) = (tiles(c, st, &dr.main_proj)?, tiles(c, st, &dr.markov_head)?);
            let taps = [h2(rows * nt * dim)?, zeroed(small * nt * dim * 2)?];
            let yp = f4(rows * dim)?;
            let bias = f4(mk.rows)?;
            let of = |m: &DevMat, y: u64| (0..rows.div_ceil(NMAX)).map(|q| mmaset(&[(m, y + (q * NMAX * m.rows * 4) as u64, 0, m.rows, m.rows)])).collect::<Res<Vec<_>>>();
            let mut rows16 = vec![0u16; dr.markov_embed.rows() * rank];
            let mut row = vec![0f32; rank];
            for (i, o) in rows16.chunks_mut(rank).enumerate() {
                dr.markov_embed.row_f32(i, &mut row);
                o.iter_mut().zip(&row).for_each(|(o, &v)| *o = cortiq_core::quant::f32_to_f16(v));
            }
            let mut noise = vec![0f32; dim];
            g.embed.row_f32((dr.noise as usize).min(g.embed.rows().saturating_sub(1)), &mut noise);
            Some(DraftD {
                ctx: blocks.iter().map(|l| of(&l.wkv, ykv.ptr)).collect::<Res<_>>()?,
                targets: dr.targets.clone(),
                taps,
                proj: of(&proj, yp.ptr)?,
                yp,
                main_norm: f32b(&dr.main_norm)?,
                norm: f32b(&dr.norm)?,
                embed: Buf::from_slice(&rows16)?,
                rank,
                latp: [h2(rank)?, h2(rank)?],
                bias_set: mmaset(&[(&mk, bias.ptr, 0, mk.rows, mk.rows)])?,
                bias,
                conf_w: f32b(&dr.confidence)?,
                conf: f4(dr.block)?,
                ids: zeroed((dr.block + 1) * 4)?,
                block: dr.block,
                noise,
                layers: blocks,
                _mats: vec![proj, mk],
            })
        }
        None => None,
    };
    dl.last_mut().ok_or("a stack without layers")?._mats.push(head);
    let big = if rows > NMAX {
        let wmax = layers.iter().flat_map(|l| [&l.wq_a, &l.wkv, &l.wq_b, &l.wo_a, &l.wo_b]).map(|t| t.rows() * t.cols()).max().unwrap_or(0);
        let bytes = (wmax * 2).min(wd_bytes_cap());
        Some(Big { x16: h2(rows * dim)?, q16: h2(rows * ql)?, o16: h2(rows * qs)?, m16: h2(rows * mid)?, mid: f4(rows * mid)?, wd: Buf::new(bytes + 64)?, wd_elems: bytes / 2 })
    } else {
        None
    };
    // before any half: the first stream alone
    let mut first = vec![0f32; rows * nm];
    for r in first.chunks_mut(nm) {
        r[0] = 1.0;
    }
    let nt = cfg.window.div_ceil(KT) + cfg.index_topk.div_ceil(KT);
    let mut d = Dev {
        fx,
        hfx,
        layers: dl,
        srcs,
        rows,
        ctx,
        ringlen,
        big,
        stream: None,
        remotes: Vec::new(),
        home: Vec::new(),
        host: None,
        k1: k + 1,
        ev0: None,
        end: 0,
        invf_w: f32b(&g.inv_freq_window)?,
        invf_c: f32b(&g.inv_freq_compress)?,
        h: f4(rows * ns * dim)?,
        coef: [f4(rows * nm)?, f4(rows * nm)?],
        first: f32b(&first)?,
        x: f4(rows * dim)?,
        p: [h2(rows * dim)?, h2(rows * dim)?],
        dots: f4(rows * (nm + 1))?,
        cnt: zeroed(rows * 4)?,
        yqa,
        ykv,
        q: [h2(rows * ql)?, h2(rows * ql)?],
        yq,
        yck: f4(rows * hd)?,
        ycg: f4(rows * hd)?,
        yiq,
        yiw: f4(rows * ni)?,
        keys: Buf::new(key_rows * max_cap * 2)?,
        key_rows,
        topk: f4(rows * cfg.index_topk)?,
        tcnt: zeroed(rows * 4)?,
        cand: match cfg.candidate_source {
            Some(_) => Some(Buf::new(rows * max_cap.div_ceil(cfg.candidate_block_size.max(1)))?),
            None => None,
        },
        part: f4(ATT_ROWS.min(rows) * nh.next_multiple_of(4) * nt * (hd + 2))?,
        po,
        mp,
        ya,
        logits_e: f4(rows * e)?,
        rcnt: zeroed(4)?,
        wsel: f4(k + 1)?,
        gu_a: Buf::new(jmax * hj)?,
        dn_a: Buf::new(jmax * hj)?,
        qq: [h2(nk * inter)?, h2(nk * inter)?],
        dns: f4((k + 1) * dim)?,
        pidx: f4(nk)?,
        pwt: f4(nk)?,
        pos: f4(nk)?,
        srow: f4(nk)?,
        xg: [h2(nk * dim)?, h2(nk * dim)?],
        ys: f4(nk * dim)?,
        y: f4(rows * dim)?,
        eng_y,
        norm: f32b(&g.norm)?,
        vocab,
        head_set,
        pf: [h2(NMAX * dim)?, h2(NMAX * dim)?],
        logits,
        cr: Buf::new(64)?,
        flag: zeroed(rows * 4)?,
        e,
        inter,
        draft,
        row_jobs: HostArena::new(2 * (k + 1) * hj)?,
        row_x: HostArena::new(dim * 4)?,
        copy_x: cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?,
        ev_x_ready: CardEvent::new()?,
        ev_x_done: CardEvent::new()?,
        verify_jobs: HostArena::new(2 * (GRAPH_ROWS * (k + 1) + 1) * hj)?,
        verify_ids: HostArena::new(NMAX * (k + 1) * 4)?,
        graphs: std::collections::HashMap::new(),
        zc_graph: false,
        zc_hits: None,
        zc_host_jobs: Vec::new(),
        zc_step: 0,
    };
    c.sync()?;
    if streamed {
        // `CMF_DSV41_SLOTS`: at most that many here (a test's small card)
        let cap = std::env::var("CMF_DSV41_SLOTS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(usize::MAX);
        let n = (super::super::card_free().saturating_sub(plan.spare) / slot).min(e * layers.len() + 1).min(cap);
        let min_n = if call_slots_want == 0 { 1 } else if rows > NMAX { call_slots_want.min(e.min(NMAX * k) + 2) } else { e.min(NMAX * k) + 2 };
        if n < min_n {
            return Err(format!("expert stream: room for {n} slots of {} MB", slot >> 20));
        }
        let pool = Buf::direct(n * slot)?;
        c.resident.fetch_add(pool.bytes as u64, Ordering::Relaxed);
        let kinds = stream_layers[0].experts.clone();
        // the slots past a call's picks pin experts for good, the hottest by
        // the routing profile first (as Qwen4's bank fills); the RAM tier is
        // sized for the others alone and holds the next hottest
        let nl = stream_layers.len().max(1);
        let total = stream_layers.iter().map(|l| l.experts.len()).sum::<usize>();
        // the host tier: every streamed expert of one codec its kernels take
        let host_able = host_on() && {
            let dt = stream_layers.iter().flat_map(|l| &l.experts).map(|&(g, u, dd)| [g, u, dd].map(|i| model.tensors.get(i).map(|t| t.dtype)));
            dt.flatten().collect::<Option<Vec<_>>>().is_some_and(|v| v.iter().all(|t| matches!(t, D::Q4TiledP | D::Q2TiledP)))
        };
        // the slots a call builds into; with the experts spread they cache each
        // layer's most picked of the prompt that no card holds, which the answer
        // picks again (4x V100: 75 % of a decode row's picks on this card with
        // them, 25 % with the slots pinned by the profile instead)
        // `CMF_DSV41_CALL_SLOTS`: that many, the rest pinned by the profile
        let calls = call_slots_want;
        let (ranked, counts, profiled) = expert_rank_counts(model, nl, e);
        let room = if pin_on() { n.saturating_sub(calls).min(total) } else { 0 };
        let mut pins: Vec<(usize, usize)> = ranked.iter().copied().filter(|&(l, x)| x < stream_layers[l].experts.len()).take(room).collect();
        // the expert cards: the next hottest, each as many as its slots hold
        let remotes = if cards_on() { remote_cards(c, model, &stream_layers, slot, k, dim, inter, rows, e) } else { Vec::new() };
        let mut taken = vec![false; nl * e];
        let mut home: Vec<std::sync::atomic::AtomicU8> = (0..nl * e).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        let rlru = remote_lru();
        let remote_caps: Vec<usize> = remotes.iter().map(|rm| rm.slots().saturating_sub(rlru.min(rm.slots() / 2))).collect();
        let mut remotes = remotes;
        let mut assign: Vec<Vec<(usize, usize)>> = vec![Vec::new(); remotes.len()];
        if let Some(w0) = deal_weight().filter(|_| profiled && !remotes.is_empty()) {
            let (list, cnt): (Vec<(usize, usize)>, Vec<u32>) = ranked.iter().zip(&counts).filter(|&(&(l, x), _)| x < stream_layers[l].experts.len()).map(|(&lx, &c)| (lx, c)).unzip();
            let cap: Vec<usize> = std::iter::once(room).chain(remote_caps.iter().copied()).collect();
            let wt: Vec<f64> = std::iter::once(w0).chain(remotes.iter().map(|_| 1.0)).collect();
            let mut got = deal_cards(&list, &cnt, &cap, &wt).into_iter();
            pins = got.next().unwrap_or_default();
            for (r, g) in got.enumerate() {
                assign[r] = g;
            }
            let share = |v: &[(usize, usize)]| v.iter().map(|&(l, x)| list.iter().position(|&y| y == (l, x)).map_or(0, |i| cnt[i] as u64)).sum::<u64>();
            let all = cnt.iter().map(|&c| c as u64).sum::<u64>().max(1);
            tracing::info!(
                "deepseek_v41 on CUDA: the profile's experts dealt over the cards (this one at {w0} of a share): {:.1} % of picks here, {} on the expert cards (remote_lru={rlru})",
                100.0 * share(&pins) as f64 / all as f64,
                assign.iter().map(|a| format!("{:.1} %", 100.0 * share(a) as f64 / all as f64)).collect::<Vec<_>>().join(", ")
            );
        }
        for &(l, x) in &pins {
            taken[l * e + x] = true;
        }
        if assign.iter().any(|a| !a.is_empty()) {
            for (r, a) in assign.iter().enumerate() {
                for &(l, x) in a {
                    taken[l * e + x] = true;
                    home[l * e + x].store(r as u8 + 1, Ordering::Relaxed);
                }
            }
        } else {
            let rest: Vec<(usize, usize)> = ranked.iter().copied().filter(|&(l, x)| x < stream_layers[l].experts.len() && !taken[l * e + x]).collect();
            let mut at = 0;
            for (r, &rcap) in remote_caps.iter().enumerate() {
                for &(l, x) in rest.iter().skip(at).take(rcap) {
                    taken[l * e + x] = true;
                    home[l * e + x].store(r as u8 + 1, Ordering::Relaxed);
                    assign[r].push((l, x));
                }
                at += assign[r].len();
            }
        }
        let on_cards = pins.len() + assign.iter().map(Vec::len).sum::<usize>();
        let host = if host_on() {
            if host_able {
                let prompt = spread_on() && rows > 1;
                Some(HostTier {
                    warm: None,
                    file: std::fs::File::open(&model.path).ok(),
                    scratch: std::cell::RefCell::new(HostScratch::default()),
                    out: HostArena::new(nl * (k + 1) * dim * 4)?,
                    rows_per_layer: k + 1,
                    dim,
                    exact: match std::env::var("CMF_DSV41_HOST_EXACT").as_deref() {
                        Ok("1") => true,
                        Ok("0") => false,
                        _ => !small_card(),
                    },
                    picks: std::sync::atomic::AtomicU64::new(0),
                    ns: std::sync::atomic::AtomicU64::new(0),
                    px: if prompt { Some(HostArena::new(rows * dim * 4)?) } else { None },
                    py: if prompt { Some(HostArena::new(rows * k * dim * 4)?) } else { None },
                    pexp: std::sync::atomic::AtomicU64::new(0),
                    prows: std::sync::atomic::AtomicU64::new(0),
                    pns: std::sync::atomic::AtomicU64::new(0),
                })
            } else {
                tracing::info!("deepseek_v41 on CUDA: no host tier (experts outside q4tp and q2tp)");
                None
            }
        } else {
            None
        };
        // the RAM tier: what the cards leave, or `CMF_DSV41_RAM_GB`
        let tier_cap = match std::env::var("CMF_DSV41_RAM_GB").ok().and_then(|v| v.trim().parse::<f64>().ok()) {
            Some(gb) => (gb * 1e9) as usize,
            None => need_exp / total.max(1) * total.saturating_sub(on_cards),
        };
        let mut es = ExpertStream {
            model: model.clone(),
            pool,
            stage: Buf::direct(slot)?,
            slot,
            owner: vec![None; n],
            jobs: vec![(job_zero(), job_zero()); n],
            last: vec![0; n],
            lru: (0..n).map(|s| std::cmp::Reverse((false, 0, s))).collect(),
            tick: 0,
            index: stream_layers.iter().enumerate().map(|(i, l)| (l.experts[0].0, i)).collect(),
            layers: stream_layers,
            ram: None,
            loads: 0,
            hits: 0,
            load_ns: 0,
            packed: 0,
            ring: HostArena::new(JOB_RING * hj).ok(),
            ring_at: 0,
            pack_left: usize::MAX,
            ring_stream: 0,
            sm_seen: 0,
            sm_built: 0,
            pinned: 0,
            peers: Vec::new(),
            keep_raw: host.is_some(),
        };
        // pinned first, into the lowest slots, read from the file (the tier
        // is made after them and never holds them), the expert cards' at once
        // on their own threads; then the tier
        let t_pin = std::time::Instant::now();
        let built: Res<()> = std::thread::scope(|sc| {
            let hs: Vec<_> = remotes.iter_mut().zip(&assign).map(|(rm, a)| sc.spawn(move || rm.fill(a))).collect();
            let mut r0 = fill_fixed(c, &d.hfx, &mut es, &pins);
            for h in hs {
                let r = h.join().map_err(|_| "expert card: its builder panicked".to_string()).and_then(|r| r);
                if r0.is_ok() {
                    r0 = r;
                }
            }
            r0
        });
        let _ = c.current();
        built?;
        for (rm, a) in remotes.iter().zip(&assign) {
            es.peers.extend(rm.peer_slots(a));
            tracing::info!(
                "deepseek_v41 on CUDA: card {} holds {} experts ({:.1} GB) for good (+{} dynamic LRU), the hottest after card {}'s",
                rm.c.ordinal,
                a.len(),
                (a.len() * slot) as f64 / 1e9,
                rm.dynamic_slots(),
                c.ordinal
            );
        }
        if !remotes.is_empty() {
            tracing::info!("deepseek_v41 on CUDA: the cards' experts built in {:.1} s", t_pin.elapsed().as_secs_f64());
        }
        let raw_only = ram_raw_on(host.is_some());
        es.ram = ram_tier_sized(model, &kinds, tier_cap, raw_only).map(|mut r| {
            r.frozen = on_cards > 0;
            // host_fill needs an explicit list even without a profile or if
            // all remaining experts fit. The unprofiled rank is round-robin.
            if host.is_some() || (r.frozen && profiled && r.owner.len() < total - on_cards) {
                let mut rank = vec![Vec::new(); nl];
                for &(l, x) in ranked.iter().filter(|&&(l, x)| x < e && !taken[l * e + x]).take(r.owner.len()) {
                    rank[l].push(x);
                }
                r.rank = Some(rank);
            }
            r
        });
        // Fill before registering the tables: building the marker for
        // expert zero must not displace ranked entries in a frozen tier.
        if host.is_some() {
            host_fill(&mut es);
            let warm_gb = tail_warm_gb();
            if warm_gb > 0.0 {
                warm_tail_pagecache(model, &es.layers, &ranked, &taken, e, es.ram.as_ref(), warm_gb);
            }
        }
        let bare = |j: HyJob| HyJob { w: 0, aux0: 0, aux1: 0, ..j };
        for li in 0..es.layers.len() {
            if !zc && es.slots() > es.pinned {
                es.tick += 1;
                let (gj, dj) = es.ensure(c, &d.hfx, li, 0)?;
                es.layers[li].marker = (bare(gj), bare(dj));
            } else {
                let (gj, dj) = d.layers[li].shared_jobs;
                es.layers[li].marker = (bare(gj), bare(dj));
            }
            es.register(li, d.layers[li].gu_t.ptr, d.layers[li].dn_t.ptr)?;
        }
        tracing::info!(
            "deepseek_v41 on CUDA: {:.1} GB of experts through {n} card slots of {:.1} MB ({:.1} GB), {} of them pinned{}; host memory tier {}",
            need_exp as f64 / 1e9,
            slot as f64 / 1e6,
            (n * slot) as f64 / 1e9,
            es.pinned,
            if profiled { " (hottest first by the routing profile)" } else { "" },
            es.ram.as_ref().map_or("off".into(), |r| format!("of {} experts", r.owner.len()))
        );
        let mut host = host;
        if let Some(ref mut h) = host {
            h.warm = warm::Cache::new(c, slot, nl, e, &remotes, es.slots() > es.pinned).map(std::cell::RefCell::new);
        }
        if host.is_none() {
            es.prepack(c, &d.hfx)?;
        }
        if zc && host.is_none() && remotes.is_empty() {
            let mut mapped_cnt = 0usize;
            let mut covered_cnt = 0usize;
            let mut host_jobs = vec![vec![None; e]; nl];
            for li in 0..es.layers.len() {
                let mut layer_updates = Vec::new();
                if let Some(r) = es.ram.as_ref() {
                    let l = &es.layers[li];
                    for e_idx in 0..l.experts.len() {
                        if l.fixed[e_idx].is_some() {
                            covered_cnt += 1;
                            continue;
                        }
                        if let Some(&t) = r.at.get(&(li, e_idx)) {
                            if let Some(&(jg, jd, _)) = r.packed.get(&t) {
                                let base = r.arena.dev + (t * r.slot) as u64;
                                let jobs = (at_job(jg, base), at_job(jd, base));
                                host_jobs[li][e_idx] = Some(jobs);
                                layer_updates.push((e_idx, jobs));
                                mapped_cnt += 1;
                                covered_cnt += 1;
                            }
                        }
                    }
                }
                if !layer_updates.is_empty() {
                    for (e_idx, jobs) in layer_updates {
                        es.layers[li].fixed[e_idx] = Some(jobs);
                    }
                    es.register(li, d.layers[li].gu_t.ptr, d.layers[li].dn_t.ptr)?;
                }
            }
            d.zc_graph = covered_cnt == total;
            if zc_swaps && d.zc_graph && es.slots() > es.pinned {
                d.zc_hits = Some(zeroed(nl * e * 4)?);
                d.zc_host_jobs = host_jobs;
            }
            tracing::info!(
                "deepseek_v41 on CUDA: zero-copy mapped {mapped_cnt} experts in host memory ({covered_cnt}/{total} covered, CUDA graph {}, swaps {})",
                if d.zc_graph { "on" } else { "off" },
                if d.zc_hits.is_some() { format!("on ({} slots)", es.slots() - es.pinned) } else { "off".into() }
            );
            if !d.zc_graph && es.slots() <= es.pinned {
                return Err("zero-copy did not cover all experts and 0 dynamic slots remain (unset CMF_DSV41_ZERO_COPY or raise CMF_DSV41_CALL_SLOTS)".into());
            }
        }
        tracing::info!(
            "deepseek_v41 on CUDA: {} experts on the cards for good, {} in host memory; a decode row's others {}",
            on_cards,
            es.ram.as_ref().map_or(0, |r| r.owner.len()),
            if host.is_some() { format!("on the host's cores ({} threads)", host_pool().n_workers()) } else { "built into the primary card's slots".into() }
        );
        d.stream = Some(es);
        if spread_on() && remotes.iter().any(|r| r.pb.is_some()) {
            d.ev0 = Some(CardEvent::new()?);
        }
        d.remotes = remotes;
        d.home = home;
        d.host = host;
    }
    tracing::info!(
        "deepseek_v41 on CUDA: {} layers of {e} experts{}, {:.1} GB on the card, {:.2} GB of caches for {ctx} positions, prompt calls of {rows} rows, built in {:.1} s; {}",
        layers.len(),
        d.draft.as_ref().map_or(String::new(), |dr| format!(" and a drafter of {} blocks", dr.layers.len())),
        c.resident.load(Ordering::Relaxed) as f64 / 1e9,
        plan.caches as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
        slabs.report()
    );
    Ok(d)
}

/// Runs the call on the card; the logits it was asked for in `logits`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward(id: u64, model: &Arc<CmfModel>, g: &Globals, layers: &[Layer], cfg: &Cfg, call: &Call, want: Want, logits: &mut Vec<f32>) -> Ran {
    let Some(c) = super::super::ctx() else { return Ran::No };
    if DECLINED.lock().unwrap().contains(&model.uid()) || c.current().is_err() {
        return Ran::No;
    }
    static PDL: std::sync::Once = std::sync::Once::new();
    PDL.call_once(|| {
        let on = match std::env::var("CMF_DSV41_PDL").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => super::super::cc_major() >= 9,
        };
        if on {
            super::super::pdl_set(true);
        }
    });
    let mut guard = DEVICES.lock().unwrap();
    if guard.as_ref().is_none_or(|(uid, _, _)| *uid != model.uid()) {
        *guard = None;
        let built = {
            let mut st = c.st.lock().unwrap();
            build(c, &mut st, model, g, layers, cfg)
        };
        match built {
            Ok(d) => *guard = Some((model.uid(), id, d)),
            Err(e) => {
                tracing::warn!("deepseek_v41 on CUDA declined: {e}; the host runs the stack");
                DECLINED.lock().unwrap().push(model.uid());
                return Ran::No;
            }
        }
    }
    let (_, owner, d) = guard.as_mut().expect("device");
    let n = call.flags.len();
    if call.pos + n > d.ctx {
        tracing::warn!("deepseek_v41 on CUDA: {} positions, caches for {} (CMF_DSV41_CTX)", call.pos + n, d.ctx);
        return Ran::No;
    }
    if call.pos == 0 {
        (*owner, d.end) = (id, 0);
    } else if *owner != id || call.pos > d.end || call.pos + d.rows < d.end {
        return Ran::Restart;
    }
    match forward_(c, d, cfg, call, want, logits) {
        Ok(()) => {
            d.end = call.pos + n;
            Ran::Yes
        }
        Err(e) => {
            tracing::error!("deepseek_v41 on CUDA: {e}; the host runs the stack");
            *guard = None;
            DECLINED.lock().unwrap().push(model.uid());
            Ran::No
        }
    }
}

/// Row `r` of the logits a `Want::Keep` call of this sequence left on the card.
pub(crate) fn row(id: u64, r: usize, logits: &mut Vec<f32>) -> bool {
    let Some(c) = super::super::ctx() else { return false };
    let guard = DEVICES.lock().unwrap();
    let Some((_, owner, d)) = guard.as_ref() else { return false };
    if *owner != id || r >= NMAX || c.current().is_err() {
        return false;
    }
    logits.clear();
    logits.resize(d.vocab, 0.0);
    unsafe { cu::memcpy_dtoh_async(&mut logits[..], d.logits.ptr + (r * d.vocab * 4) as u64, c.stream).is_ok() && c.sync().is_ok() }
}

/// The drafter's tokens after `anchor`, the sequence's token at `pos` (not
/// yet through the stack), and how sure it is of each.
pub(crate) fn draft(id: u64, g: &Globals, cfg: &Cfg, anchor: u32, pos: usize) -> Option<(Vec<u32>, Vec<f32>)> {
    let c = super::super::ctx()?;
    let mut guard = DEVICES.lock().unwrap();
    let (_, owner, d) = guard.as_mut()?;
    let dr = d.draft.as_ref()?;
    if *owner != id || pos == 0 || pos > d.end || pos + d.rows < d.end || pos + dr.block > d.ctx || c.current().is_err() {
        return None;
    }
    match draft_(c, d, g, cfg, anchor, pos) {
        Ok(v) => Some(v),
        Err(e) => {
            tracing::warn!("deepseek_v41 on CUDA: a round of drafts failed ({e}); plain decoding");
            d.draft = None;
            None
        }
    }
}

fn draft_(c: &Ctx, d: &mut Dev, g: &Globals, cfg: &Cfg, anchor: u32, pos: usize) -> Res<(Vec<u32>, Vec<f32>)> {
    let (dim, ns) = (cfg.dim, cfg.hc_mult);
    {
        let dr = d.draft.as_ref().ok_or("no drafter")?;
        let n = dr.block;
        let mut e = vec![0f32; dim];
        g.embed.row_f32((anchor as usize).min(g.embed.rows().saturating_sub(1)), &mut e);
        let mut h = Vec::with_capacity(n * ns * dim);
        for r in 0..n {
            for _ in 0..ns {
                h.extend_from_slice(if r == 0 { &e } else { &dr.noise });
            }
        }
        unsafe {
            htod(d.h.ptr, &h)?;
            htod(d.cr.ptr, &[pos as i32, n as i32])?;
            htod(d.flag.ptr, &vec![0i32; n])?;
            htod(dr.ids.ptr, &[anchor as i32])?;
        }
    }
    if graphs_on() && !prof() {
        if !d.graphs.contains_key(&(0, 0)) {
            let dd: &Dev = d;
            let dr = dd.draft.as_ref().ok_or("no drafter")?;
            let exec = unsafe { capture(c, || run(c, dd, cfg, None, dr.block, 0, Stack::Draft(dr)))? };
            d.graphs.insert((0, 0), GraphRec { exec, sig: Vec::new() });
        }
        unsafe { curesult(cs::cuGraphLaunch(d.graphs[&(0, 0)].exec, c.stream), "graph launch")? };
    } else {
        let dr = d.draft.as_ref().ok_or("no drafter")?;
        unsafe { run(c, d, cfg, None, dr.block, 0, Stack::Draft(dr))? };
    }
    let dr = d.draft.as_ref().ok_or("no drafter")?;
    let (mut ids, mut conf) = (vec![0i32; dr.block], vec![0f32; dr.block]);
    unsafe {
        cu::memcpy_dtoh_async(&mut ids, dr.ids.ptr + 4, c.stream).map_err(derr)?;
        cu::memcpy_dtoh_async(&mut conf, dr.conf.ptr, c.stream).map_err(derr)?;
    }
    c.sync()?;
    Ok((ids.into_iter().map(|v| v.max(0) as u32).collect(), conf))
}

/// The call's rows into the drafter's context: the target's mean streams
/// through `main_proj`, normed, and every block's key/value of them by position.
unsafe fn context_rows(c: &Ctx, d: &Dev, cfg: &Cfg, dr: &DraftD, n: usize) -> Res<()> {
    let (f, dim, hd) = (&d.fx, cfg.dim, cfg.head_dim);
    let (cols, nul, rl_i) = (dr.targets.len() * dim, 0u64, d.ringlen as i32);
    unsafe {
        for (q, set) in dr.proj.iter().enumerate().take(n.div_ceil(NMAX)) {
            let p = Planes { p0: dr.taps[0].ptr + (q * NMAX * cols * 2) as u64, p1: dr.taps[1].ptr, p2: dr.taps[1].ptr, stride: cols };
            set.run(c, &d.hfx, &p, cols, (n - q * NMAX).min(NMAX))?;
        }
        c.launch(f.rms, (n as u32, 1), 256, 0, kargs!(dr.yp.ptr, dr.main_norm.ptr, d.p[0].ptr, d.p[1].ptr, cfg.norm_eps))?;
        for (l, sets) in dr.layers.iter().zip(&dr.ctx) {
            for (q, set) in sets.iter().enumerate().take(n.div_ceil(NMAX)) {
                let at = (q * NMAX * dim * 2) as u64;
                let p = Planes { p0: d.p[0].ptr + at, p1: d.p[1].ptr + at, p2: d.p[1].ptr + at, stride: dim };
                set.run(c, &d.hfx, &p, dim, (n - q * NMAX).min(NMAX))?;
            }
            c.launch(f.qkv, (2, n as u32), 256, 0, kargs!(nul, nul, nul, nul, nul, d.ykv.ptr, l.kv_norm.ptr, d.invf_w.ptr, l.ring.ptr, rl_i, d.cr.ptr, cfg.norm_eps))?;
        }
    }
    debug_assert!(hd > 0);
    Ok(())
}

/// The drafts of a block that ran: the head over its places, then place by
/// place the bias of the token before it and the pick; how sure each is.
unsafe fn chain(c: &Ctx, d: &Dev, cfg: &Cfg, dr: &DraftD) -> Res<()> {
    let f = &d.fx;
    let (rk, v) = (dr.rank as i32, d.vocab as i32);
    let p = Planes { p0: dr.latp[0].ptr, p1: dr.latp[1].ptr, p2: dr.latp[1].ptr, stride: dr.rank };
    unsafe {
        head(c, d, cfg, &dr.norm, 0, dr.block)?;
        for i in 0..dr.block {
            let i_i = i as i32;
            c.launch(f.mkrow, (1, 1), (dr.rank as u32).next_multiple_of(32), 0, kargs!(dr.embed.ptr, rk, dr.ids.ptr, i_i, p.p0, p.p1))?;
            dr.bias_set.run(c, &d.hfx, &p, dr.rank, 1)?;
            c.launch(f.pick, (1, 1), 1024, 0, kargs!(d.logits.ptr, dr.bias.ptr, v, dr.ids.ptr, i_i))?;
        }
        c.launch(f.conf, (dr.block as u32, 1), 256, 0, kargs!(d.h.ptr, d.coef[1].ptr, dr.conf_w.ptr, dr.embed.ptr, rk, dr.ids.ptr, dr.conf.ptr))
    }
}

fn zc_swap_round(c: &Ctx, d: &mut Dev) -> Res<()> {
    let (Some(hits_buf), Some(es)) = (d.zc_hits.as_ref(), d.stream.as_mut()) else {
        return Ok(());
    };
    let nl = es.layers.len();
    let ne = d.e;
    let mut hits = vec![0u32; nl * ne];
    unsafe {
        cu::memcpy_dtoh_sync(&mut hits, hits_buf.ptr).map_err(derr)?;
        cu::memset_d8_async(hits_buf.ptr, 0, nl * ne * 4, c.stream).map_err(derr)?;
    }
    es.tick += 1;
    let keep_tick = es.tick;
    for s in es.pinned..es.slots() {
        if let Some((li, e)) = es.owner[s] {
            if hits.get(li * ne + e).copied().unwrap_or(0) > 0 {
                es.touch(s, keep_tick);
            }
        }
    }
    // Advance past `keep_tick` so `victim()` can evict older dynamic slots without
    // treating any slot touched in this window as un-evictable for the whole batch.
    es.tick += 1;
    let min_hits = zc_min();
    let mut cands: Vec<(u32, usize, usize)> = Vec::new();
    for li in 0..nl {
        for e in 0..ne {
            let h = hits[li * ne + e];
            if h >= min_hits && es.layers[li].slot_of[e].is_none() && d.zc_host_jobs[li][e].is_some() {
                cands.push((h, li, e));
            }
        }
    }
    if cands.is_empty() {
        return Ok(());
    }
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut swaps = 0usize;
    let limit = zc_swap_n();
    for (_, li, e) in cands {
        if swaps >= limit {
            break;
        }
        let info = es.ram.as_ref().and_then(|r| {
            let &t = r.at.get(&(li, e))?;
            let &(jg, jd, used) = r.packed.get(&t)?;
            Some((t, jg, jd, used))
        });
        let Some((t, jg, jd, used)) = info else { continue };
        let Some(s) = es.victim() else { break };
        if let Some((l2, e2)) = es.owner[s].take() {
            es.layers[l2].slot_of[e2] = None;
            if let Some((hg, hd)) = d.zc_host_jobs[l2][e2] {
                es.put_jobs(c, l2, e2, hg, hd)?;
            }
        }
        let dst = es.pool.ptr + (s * es.slot) as u64;
        {
            let r = es.ram.as_ref().ok_or("zc swap: no ram tier")?;
            let src = r.arena.host_read(t * r.slot, used).ok_or("zc swap: ram slice out of bounds")?;
            unsafe { put_async(dst, src, c.stream)? };
        }
        es.publish_slot(c, li, e, s, (at_job(jg, dst), at_job(jd, dst)))?;
        swaps += 1;
    }
    Ok(())
}

fn forward_(c: &Ctx, d: &mut Dev, cfg: &Cfg, call: &Call, want: Want, logits: &mut Vec<f32>) -> Res<()> {
    let (dim, ns) = (cfg.dim, cfg.hc_mult);
    let total = call.flags.len();
    logits.clear();
    let mut at = 0usize;
    while at < total {
        let left = total - at;
        let n = if left > NMAX && d.big.is_some() { left.min(d.rows) } else { left.min(NMAX) };
        #[cfg(target_os = "linux")]
        let io_before = (n <= GRAPH_ROWS && stats() && d.stream.is_some()).then(read_bytes).flatten();
        let lrows = if matches!(want, Want::All | Want::Keep) { n } else { usize::from(want == Want::Last && at + n == total) };
        let mut h = vec![0f32; n * ns * dim];
        for (r, e) in call.embeds[at * dim..(at + n) * dim].chunks(dim).enumerate() {
            for s in 0..ns {
                h[(r * ns + s) * dim..(r * ns + s + 1) * dim].copy_from_slice(e);
            }
        }
        unsafe {
            htod(d.h.ptr, &h)?;
            htod(d.cr.ptr, &[(call.pos + at) as i32, n as i32])?;
            htod(d.flag.ptr, &call.flags[at..at + n])?;
            for (en, rows) in d.layers.iter().filter_map(|l| l.eng.as_ref()).zip(call.engram) {
                htod(en.rows[0].ptr, &rows[at * en.wkv.cols..(at + n) * en.wkv.cols])?;
            }
        }
        let use_zc = d.zc_graph && (n <= GRAPH_ROWS || zc_prompt_on());
        if n <= GRAPH_ROWS && (d.stream.is_none() || d.zc_graph) && graphs_on() && !prof() {
            if !d.graphs.contains_key(&(n, lrows)) {
                let dd: &Dev = d;
                let exec = unsafe { capture(c, || run(c, dd, cfg, None, n, lrows, Stack::Target))? };
                d.graphs.insert((n, lrows), GraphRec { exec, sig: Vec::new() });
            }
            unsafe { curesult(cs::cuGraphLaunch(d.graphs[&(n, lrows)].exec, c.stream), "graph launch")? };
        } else {
            // the call holds the expert stream beside the rest of the device
            let mut es = if use_zc { None } else { d.stream.take() };
            let r = unsafe { run(c, d, cfg, es.as_mut(), n, if n > NMAX { 0 } else { lrows }, Stack::Target) };
            if !use_zc {
                d.stream = es;
            }
            r?;
        }
        if want == Want::Keep {
            if n != total || n > NMAX {
                return Err(format!("{total} rows of logits kept on the card"));
            }
        } else if n <= NMAX {
            take_logits(c, d, lrows, logits)?;
        } else {
            for r0 in (n - lrows..n).step_by(NMAX) {
                let m = (n - r0).min(NMAX);
                unsafe { head(c, d, cfg, &d.norm, r0, m)? };
                take_logits(c, d, m, logits)?;
            }
        }
        c.sync()?;
        if n == 1 && d.zc_graph && d.zc_hits.is_some() {
            d.zc_step += 1;
            if d.zc_step.is_multiple_of(zc_every()) {
                zc_swap_round(c, d)?;
            }
        }
        if (n <= GRAPH_ROWS) && stats() && d.stream.is_some() {
            #[cfg(target_os = "linux")]
            {
                let bytes = io_before.zip(read_bytes()).map_or(u64::MAX, |(a, b)| b.saturating_sub(a));
                let _ = STORAGE_READ.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_add(bytes)));
            }
            let seen = STAT_ROWS.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
            if seen >= 64 {
                picks_report(d, STAT_ROWS.swap(0, Ordering::Relaxed));
            }
        }
        if prof() {
            let seen = PROF_ROWS.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
            if n > 1 || seen % 32 == 0 {
                prof_report(if n > 1 { "prompt call" } else { "decode" }, if n > 1 { n as u64 } else { 32 });
                if n > 1 && (d.host.is_some() || !d.remotes.is_empty()) {
                    // so far (the device's drop says the totals too)
                    let take = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
                    let mut line: Vec<String> = d.remotes.iter().map(|r| format!("card {} {}", r.c.ordinal, take(&r.pexp))).collect();
                    if let Some(h) = &d.host {
                        line.push(format!("host {} ({} rows, {:.1} ms)", take(&h.pexp), take(&h.prows), take(&h.pns) as f64 / 1e6));
                    }
                    tracing::info!("deepseek_v41 CUDA prompt experts off the card so far: {}", line.join(", "));
                }
                if let Some(es) = &d.stream {
                    tracing::info!("deepseek_v41 CUDA experts: {} hits, {} loads, {:.2} s of loading", es.hits, es.loads, es.load_ns as f64 / 1e9);
                }
            }
        }
        at += n;
    }
    Ok(())
}

fn take_logits(c: &Ctx, d: &Dev, rows: usize, out: &mut Vec<f32>) -> Res<()> {
    if rows == 0 {
        return Ok(());
    }
    let at = out.len();
    out.resize(at + rows * d.vocab, 0.0);
    unsafe { cu::memcpy_dtoh_async(&mut out[at..], d.logits.ptr, c.stream).map_err(derr)? };
    c.sync()
}

/// The last fold, its norm and the head for rows `r0 .. r0 + m` (at most `NMAX`).
unsafe fn head(c: &Ctx, d: &Dev, cfg: &Cfg, norm: &Buf, r0: usize, m: usize) -> Res<()> {
    let (eps, r0_i) = (cfg.norm_eps, r0 as i32);
    let p = Planes { p0: d.pf[0].ptr, p1: d.pf[1].ptr, p2: d.pf[1].ptr, stride: cfg.dim };
    unsafe {
        c.launch(d.fx.fold, (m as u32, 1), 256, 0, kargs!(d.h.ptr, d.coef[1].ptr, norm.ptr, p.p0, p.p1, eps, r0_i))?;
        d.head_set.run(c, &d.hfx, &p, cfg.dim, m)
    }
}

/// The launches of one call of `n` rows, the head of its last `lrows`; over
/// the drafter's blocks, of a round of drafts (`n` its block).
#[allow(clippy::too_many_lines)]
unsafe fn run(c: &Ctx, d: &Dev, cfg: &Cfg, mut es: Option<&mut ExpertStream>, n: usize, lrows: usize, stack: Stack) -> Res<()> {
    let (ls, blk, dr) = match stack {
        Stack::Target => (&d.layers, 0i32, d.draft.as_ref()),
        Stack::Draft(dr) => (&dr.layers, n as i32, None),
    };
    let (f, fx) = (&d.fx, &d.hfx);
    let (dim, nh, hd, ql, ns) = (cfg.dim, cfg.n_heads, cfg.head_dim, cfg.q_lora_rank, cfg.hc_mult);
    let (ni, id, qs) = (cfg.index_heads, cfg.index_head_dim, nh * hd);
    let (og, ol) = (cfg.o_groups, cfg.o_lora_rank);
    let mid = og * ol;
    let nm = ns * (2 + ns);
    let nu = n as u32;
    let big = if n > NMAX { Some(d.big.as_ref().ok_or("a prompt call without its buffers")?) } else { None };
    let (eps, heps, iters) = (cfg.norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters as i32);
    let (nul, zero) = (0u64, 0i32);
    let planes = |p: &[Buf; 2], stride: usize| Planes { p0: p[0].ptr, p1: p[1].ptr, p2: p[1].ptr, stride };
    let (px, pq, po, pm) = (planes(&d.p, dim), planes(&d.q, ql), planes(&d.po, qs), planes(&d.mp, mid));
    let h16 = |x: u64, o: u64, tot: usize, bf: i32| -> Res<()> {
        let t = tot as u64;
        unsafe { c.launch(f.h16, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(x, o, t, bf)) }
    };
    // the coefficients a half's fold reads: the half before it
    let halves = |pre: u64, norm: &Buf, w: &Buf, sb: &Buf, coef: u64| -> Res<()> {
        unsafe {
            c.launch(
                f.input,
                (nm as u32 + 1, nu),
                256,
                0,
                kargs!(d.h.ptr, pre, norm.ptr, w.ptr, sb.ptr, coef, d.x.ptr, d.p[0].ptr, d.p[1].ptr, d.dots.ptr, d.cnt.ptr, eps, heps, iters),
            )
        }
    };
    let (w_i, rl_i, pr_i) = (cfg.window as i32, d.ringlen as i32, d.rows as i32 + 8);
    let wt = (cfg.window + blk as usize).div_ceil(KT);
    let scale = (hd as f32).powf(-0.5);
    let topk = cfg.index_topk as i32;
    let fp8 = crate::dsv41::o_fp8_enabled() as i32;
    let (cb, cbs) = (cfg.candidate_topk_blocks as i32, cfg.candidate_block_size.max(1) as i32);
    let hb = dim.div_ceil(256) as u32;
    let (ca, cf) = (d.coef[0].ptr, d.coef[1].ptr);
    let mut tp = std::time::Instant::now();
    for (li, l) in ls.iter().enumerate() {
        unsafe {
            // 0. the n-gram memory onto the streams
            if let (Some(en), Some(y)) = (&l.eng, &d.eng_y) {
                let cols = en.wkv.cols;
                for (q, set) in en.sets.iter().enumerate().take(n.div_ceil(NMAX)) {
                    let p = Planes { p0: en.rows[0].ptr + (q * NMAX * cols * 2) as u64, p1: en.rows[1].ptr, p2: en.rows[1].ptr, stride: cols };
                    set.run(c, fx, &p, cols, (n - q * NMAX).min(NMAX))?;
                }
                c.launch(f.engram, (ns as u32, nu), 256, 0, kargs!(d.h.ptr, y.ptr, en.qw.ptr, en.kw.ptr, d.flag.ptr, eps))?;
                st(c, 0, &mut tp)?;
            }
            // the drafter's context: the streams that enter its target layers
            if let Some((dr, j)) = dr.and_then(|dr| Some((dr, dr.targets.iter().position(|&t| t == li)?))) {
                let (j_i, ldo) = (j as i32, (dr.targets.len() * dim) as i32);
                c.launch(f.tap, (hb, nu), 256, 0, kargs!(d.h.ptr, dr.taps[0].ptr, j_i, ldo))?;
            }
            // 1. this half's mixes, the attention's input
            halves(if li == 0 { d.first.ptr } else { cf }, &l.attn_norm, &l.hc[0], &l.hc_sb[0], ca)?;
            st(c, 1, &mut tp)?;
            // 2. the low-rank query and the shared key/value, the window
            let invf = if l.ratio > 0 { d.invf_c.ptr } else { d.invf_w.ptr };
            let q16 = big.map_or(0, |b| b.q16.ptr);
            match big {
                Some(b) => {
                    h16(d.x.ptr, b.x16.ptr, n * dim, 0)?;
                    wmul(c, fx, b, &l.wq_a, b.x16.ptr, dim, d.yqa.ptr, ql, n)?;
                    wmul(c, fx, b, &l.wkv, b.x16.ptr, dim, d.ykv.ptr, hd, n)?;
                }
                None => l.set_a.run(c, fx, &px, dim, n)?,
            }
            c.launch(f.qkv, (2, nu), 256, 0, kargs!(d.yqa.ptr, l.q_norm.ptr, pq.p0, pq.p1, q16, d.ykv.ptr, l.kv_norm.ptr, invf, l.ring.ptr, rl_i, d.cr.ptr, eps))?;
            st(c, 2, &mut tp)?;
            // 3. a source's compressed rows
            let src = l.src.map(|s| &d.srcs[s]);
            if let (Some(cp), Some(s)) = (&l.comp, src) {
                fmv(c, f, cp.wkv.ptr, hd, dim, d.x.ptr, d.yck.ptr, n)?;
                if let Some(w) = &cp.wgate {
                    fmv(c, f, w.ptr, hd, dim, d.x.ptr, d.ycg.ptr, n)?;
                }
                let ptr = |b: &Option<Buf>| b.as_ref().map_or(0, |b| b.ptr);
                let (wk, kn, ratio) = (ptr(&cp.wk), ptr(&cp.kn), l.ratio as i32);
                c.launch(f.comp, (nu, 1), 256, 0, kargs!(d.yck.ptr, d.ycg.ptr, cp.norm.ptr, wk, kn, invf, ratio, cp.rk.ptr, cp.rg.ptr, pr_i, s.ck.ptr, s.ik.ptr, d.cr.ptr, eps))?;
                st(c, 3, &mut tp)?;
            }
            // 4. the full queries; an index layer's picks
            match big {
                Some(b) => {
                    wmul(c, fx, b, &l.wq_b, q16, ql, d.yq.ptr, qs, n)?;
                    if let Some(ix) = &l.idx {
                        wmul(c, fx, b, &ix.wq, q16, ql, d.yiq.ptr, ni * id, n)?;
                    }
                }
                None => l.set_b.run(c, fx, &pq, ql, n)?,
            }
            if let (Some(ix), Some(s)) = (&l.idx, src) {
                fmv(c, f, ix.wp.ptr, ni, dim, d.x.ptr, d.yiw.ptr, n)?;
                let (ratio, cap_i) = (l.ratio as i32, s.cap as i32);
                let cand = match (&d.cand, cfg.candidate_source) {
                    (Some(b), Some(cs)) if li >= cs => Some((b.ptr, li == cs)),
                    _ => None,
                };
                let masked = cand.filter(|c| !c.1).map_or(0, |c| c.0);
                for r0 in (0..n).step_by(d.key_rows) {
                    let m = (n - r0).min(d.key_rows) as u32;
                    let r0_i = r0 as i32;
                    c.launch(f.iscore, (s.cap.div_ceil(IT) as u32, m), 256, 0, kargs!(d.yiq.ptr, d.yiw.ptr, s.ik.ptr, invf, ratio, d.keys.ptr, cap_i, d.cr.ptr, r0_i))?;
                    if let Some((b, true)) = cand {
                        c.launch(f.cand, (m, 1), 1024, 0, kargs!(d.keys.ptr, cap_i, ratio, b, cb, cbs, d.cr.ptr, r0_i))?;
                    }
                    c.launch(f.isel, (m, 1), 1024, 0, kargs!(d.keys.ptr, cap_i, ratio, topk, d.topk.ptr, d.tcnt.ptr, masked, cb, cbs, d.cr.ptr, r0_i))?;
                }
            }
            st(c, 4, &mut tp)?;
            // 5. the attention over the window and the picked rows
            let (ck, nt) = src.map_or((0, wt), |s| (s.ck.ptr, wt + cfg.index_topk.div_ceil(KT)));
            let (wt_i, nt_i, o16) = (wt as i32, nt as i32, big.map_or(0, |b| b.o16.ptr));
            for r0 in (0..n).step_by(ATT_ROWS) {
                let m = (n - r0).min(ATT_ROWS) as u32;
                let r0_i = r0 as i32;
                c.launch_3d(
                    f.attn,
                    (nh.div_ceil(4) as u32, m, nt as u32),
                    256,
                    0,
                    kargs!(d.yq.ptr, l.ring.ptr, rl_i, w_i, wt_i, ck, d.topk.ptr, d.tcnt.ptr, topk, invf, scale, d.part.ptr, nt_i, d.cr.ptr, r0_i, blk),
                )?;
                c.launch(f.merge, (nh as u32, m), 256, 0, kargs!(d.part.ptr, nt_i, l.sink.ptr, invf, fp8, po.p0, o16, d.cr.ptr, r0_i))?;
            }
            st(c, 5, &mut tp)?;
            // 6. the output projection: a group its own heads, then all of them
            match big {
                Some(b) => {
                    for (q, v) in l.groups.iter().enumerate() {
                        wmul(c, fx, b, v, o16 + (q * v.cols * 2) as u64, qs, b.mid.ptr + (q * ol * 4) as u64, mid, n)?;
                    }
                    h16(b.mid.ptr, b.m16.ptr, n * mid, 1)?;
                    wmul(c, fx, b, &l.wo_b, b.m16.ptr, mid, d.ya.ptr, dim, n)?;
                }
                None => {
                    l.set_oa.run(c, fx, &po, qs / og, n)?;
                    l.set_ob.run(c, fx, &pm, mid, n)?;
                }
            }
            st(c, 6, &mut tp)?;
            c.launch(f.out, (hb, nu), 256, 0, kargs!(d.h.ptr, d.ya.ptr, nul, zero, ca))?;
            st(c, 7, &mut tp)?;
            // 7. the other half's mixes, the experts' input (folded under the attention's `pre`)
            halves(ca, &l.ffn_norm, &l.hc[1], &l.hc_sb[1], cf)?;
            st(c, 1, &mut tp)?;
            // 8. the experts into the streams
            if n == 1 {
                let s_n = l.k as i32 + 1;
                moe1(c, d, cfg, l, li, es.as_deref_mut(), &px, &mut tp)?;
                c.launch(f.out, (hb, 1), 256, 0, kargs!(d.h.ptr, d.dns.ptr, d.wsel.ptr, s_n, cf))?;
            } else {
                moe_rows(c, d, cfg, l, li, es.as_deref_mut(), n, &mut tp)?;
                c.launch(f.out, (hb, nu), 256, 0, kargs!(d.h.ptr, d.y.ptr, nul, zero, cf))?;
            }
            st(c, 7, &mut tp)?;
        }
    }
    unsafe {
        if lrows > 0 {
            head(c, d, cfg, &d.norm, n - lrows, lrows)?;
        }
        match stack {
            Stack::Target => dr.map_or(Ok(()), |dr| context_rows(c, d, cfg, dr, n)),
            Stack::Draft(dr) => chain(c, d, cfg, dr),
        }
    }
}

/// Queue the host input alongside routing. The job/ID readback joins this
/// stream even when there are no host picks: the next half rewrites d.x.
unsafe fn copy_host_input(c: &Ctx, d: &Dev, dst: &mut [u8]) -> Res<()> {
    c.record_event(d.ev_x_ready.0)?;
    unsafe {
        cs::cuStreamWaitEvent(d.copy_x, d.ev_x_ready.0, 0).result().map_err(derr)?;
        get_async(dst, d.x.ptr, d.copy_x)?;
        cs::cuEventRecord(d.ev_x_done.0, d.copy_x).result().map_err(derr)
    }
}

/// A decode row's experts: the router and the picks in one launch, the missing
/// ones brought to the card when they stream, gate/up (the clamped SwiGLU in
/// the epilogue) and down; their rows are left for the streams' launch.
#[allow(clippy::too_many_arguments)]
unsafe fn moe1(c: &Ctx, d: &Dev, cfg: &Cfg, l: &LayerD, li: usize, es: Option<&mut ExpertStream>, px: &Planes, tp: &mut std::time::Instant) -> Res<()> {
    let (f, fx) = (&d.fx, &d.hfx);
    let (dim, inter) = (cfg.dim, d.inter);
    let s_n = l.k + 1;
    let (e_i, k_i, _si, in_i, hi, one, norm) = (l.e as i32, l.k as i32, s_n as i32, inter as i32, dim as i32, 1i32, cfg.norm_topk_prob as i32);
    let (bpg, bpd) = ((2 * inter).div_ceil(16) as u32, dim.div_ceil(16) as u32);
    let (bg, bd) = (bpg as i32, bpd as i32);
    unsafe {
        if es.is_some() && d.host.is_some() {
            copy_host_input(c, d, d.row_x.host_mut(0, dim * 4).ok_or("row_x overflow")?)?;
        }
        let zc_hits_ptr = d.zc_hits.as_ref().filter(|_| d.zc_graph).map_or(0u64, |b| b.ptr + (li * d.e * 4) as u64);
        c.launch(
            f.route1,
            (l.e as u32, 1),
            128,
            0,
            kargs!(
                d.x.ptr, l.router.ptr, d.logits_e.ptr, e_i, l.bias.ptr, d.flag.ptr, k_i, cfg.route_scale, norm, l.gu_t.ptr, l.dn_t.ptr, d.gu_a.ptr, d.dn_a.ptr, d.wsel.ptr, d.qq[0].ptr, d.qq[1].ptr,
                in_i, d.dns.ptr, bg, bd, d.rcnt.ptr, zc_hits_ptr
            ),
        )?;
        st(c, 8, tp)?;
        let mut es = es;
        let split = match es.as_deref_mut() {
            Some(es) => {
                let sp = stream_row(c, fx, es, li, d, s_n, dim, inter, bpg as usize, bpd as usize)?;
                st(c, 9, tp)?;
                sp
            }
            None => Split { n0: s_n, ..Split::default() },
        };
        // the expert cards' picks first: they run there while this card runs its own
        for (r, picks) in split.cards.iter().enumerate() {
            if !picks.is_empty() {
                remote_row(c, d, dim, r, li, picks, px, l.kd)?;
            }
        }
        let n0 = split.n0;
        let (k16, ks) = (moe_k16(), if moe_k16() == 1 { 16 } else { 8 });
        let go = |kd: Option<usize>, jobs: u64, p: (u64, u64), stride: i32, blocks: u32| -> Res<()> {
            if blocks == 0 {
                return Ok(());
            }
            let k = kd.map_or(fx.mmp[0][0][k16], |q| fx.mmpk[0][0][k16][q]);
            c.launch(k, (blocks, 1), 32 * ks, 0, kargs!(jobs, n0 as i32, p.0, p.1, p.1, stride, one, stride))
        };
        go(l.kd.0, d.gu_a.ptr, (px.p0, px.p1), hi, n0 as u32 * bpg)?;
        st(c, 10, tp)?;
        go(l.kd.1, d.dn_a.ptr, (d.qq[0].ptr, d.qq[1].ptr), in_i, n0 as u32 * bpd)?;
        // the host's picks meanwhile; their rows queued behind this card's
        if !split.host.is_empty() {
            let (h, es) = (d.host.as_ref().ok_or("host tier: none")?, es.as_deref().ok_or("host tier: no stream")?);
            let ids: Vec<usize> = split.host.iter().map(|&(_, e)| e).collect();
            stream_will_need(&es.model, &es.layers[li], &ids, es.ram.as_ref().map(|r| (r, li)));
            let x_buf = d.row_x.host_mut(0, dim * 4).ok_or("row_x overflow")?;
            let x_slice = std::slice::from_raw_parts(x_buf.as_ptr().cast::<f32>(), dim);
            host_row(c, d, h, es, li, &split.host, x_slice)?;
            if let Some(warm) = &h.warm {
                warm.borrow_mut().offer(c, d, es, li, &ids)?;
            }
        }
        for (r, picks) in split.cards.iter().enumerate() {
            if !picks.is_empty() {
                c.wait_event(d.remotes[r].ev)?;
            }
        }
        st(c, 11, tp)
    }
}

/// The experts of layer `li` a call misses, their bytes asked for at once.
fn stream_fetch(es: &mut ExpertStream, li: usize, missing: &[usize]) {
    stream_will_need(&es.model, &es.layers[li], missing, es.ram.as_ref().map(|r| (r, li)));
    if missing.len() > 1 {
        let want: Vec<(usize, (usize, usize, usize))> = missing.iter().map(|&e| (e, es.layers[li].experts[e])).collect();
        let (model, tick) = (es.model.clone(), es.tick);
        if let Some(r) = es.ram.as_mut() {
            r.fill_many(&model, li, &want, tick);
        }
    }
}

/// After a decode row's picks: the ones an expert card holds and, with the
/// host tier, the ones no card holds left to them (their jobs here emptied);
/// the other missing experts into slots, their jobs written over the call's.
#[allow(clippy::too_many_arguments)]
unsafe fn stream_row(c: &Ctx, fx: &HFuncs, es: &mut ExpertStream, li: usize, d: &Dev, s_n: usize, dim: usize, inter: usize, bpg: usize, bpd: usize) -> Res<Split> {
    let hj = std::mem::size_of::<HyJob>();
    let jbytes = s_n * hj;
    let mut sp = Split { cards: vec![Vec::new(); d.remotes.len()], n0: s_n, ..Split::default() };
    let ga_buf = d.row_jobs.host_mut(0, jbytes).ok_or("row_jobs ga overflow")?;
    let da_buf = d.row_jobs.host_mut(jbytes, jbytes).ok_or("row_jobs da overflow")?;
    unsafe {
        get_async(ga_buf, d.gu_a.ptr, c.stream)?;
        get_async(da_buf, d.dn_a.ptr, c.stream)?;
    }
    if d.host.is_some() {
        c.wait_event(d.ev_x_done.0)?;
    }
    c.sync()?;
    // SAFETY: `ga_buf` and `da_buf` are 8-aligned page-locked buffers of `s_n` `HyJob`s.
    let ga = unsafe { std::slice::from_raw_parts_mut(ga_buf.as_mut_ptr().cast::<HyJob>(), s_n) };
    let da = unsafe { std::slice::from_raw_parts_mut(da_buf.as_mut_ptr().cast::<HyJob>(), s_n) };
    es.tick += 1;
    let mut missing = Vec::new();
    for (s, j) in ga[..s_n - 1].iter().enumerate() {
        if j.w != 0 {
            PICKS0[0].fetch_add(1, Ordering::Relaxed);
            if let Some(s) = es.slot_at(j.w) {
                es.touch(s, es.tick);
                es.hits += 1;
            }
        } else {
            let e = (j.pad - 1) as usize;
            if e >= es.layers[li].experts.len() {
                return Err("expert stream: a pick past the layer's experts".into());
            }
            match d.home.get(li * d.e + e).map_or(0, |h| h.load(Ordering::Relaxed)) {
                r @ 1.. if (r as usize) <= sp.cards.len() => sp.cards[r as usize - 1].push((s, e)),
                _ if d.host.is_some() => sp.host.push((s, e)),
                _ => missing.push(e),
            }
        }
    }
    for (r, picks) in sp.cards.iter().enumerate() {
        // Even an idle card must advance past the previous row's LRU tick.
        d.remotes[r].touch_picks(li, picks);
    }
    // Only after every job of this row (local & remote) has touched its slot:
    // no eviction can overwrite a weight this row is about to read.
    if let Some(warm) = d.host.as_ref().and_then(|h| h.warm.as_ref()) {
        warm.borrow_mut().publish(c, d, es)?;
    }
    let compact = compact0_on() && (!sp.cards.iter().all(Vec::is_empty) || !sp.host.is_empty());
    if missing.is_empty() && sp.cards.iter().all(Vec::is_empty) && sp.host.is_empty() {
        return Ok(sp);
    }
    // the picks run elsewhere: no blocks here, their rows written into `dns` there
    for &(s, _) in sp.cards.iter().flatten().chain(&sp.host) {
        ga[s].rows = 0;
        da[s].rows = 0;
    }
    if !missing.is_empty() {
        PICKS0[1].fetch_add(missing.len() as u64, Ordering::Relaxed);
        stream_fetch(es, li, &missing);
        for (g, dn) in ga.iter_mut().zip(da.iter_mut()).take(s_n - 1).filter(|(g, _)| g.w == 0 && g.rows > 0) {
            let (gj, dj) = es.ensure(c, fx, li, (g.pad - 1) as usize)?;
            for (j, s) in [(g, gj), (dn, dj)] {
                (j.w, j.aux0, j.aux1, j.kind, j.lim, j.pad) = (s.w, s.aux0, s.aux1, s.kind, s.lim, 0);
            }
        }
    }
    if compact {
        let mut n0 = 0usize;
        for s in 0..s_n {
            if ga[s].rows > 0 {
                let mut g = ga[s];
                let mut dn = da[s];
                g.blk0 = (n0 * bpg) as i32;
                g.y = d.qq[0].ptr + (n0 * inter * 2) as u64;
                g.res = d.qq[1].ptr + (n0 * inter * 2) as u64;
                dn.blk0 = (n0 * bpd) as i32;
                dn.xoff = (n0 * inter) as i32;
                // Keep dn.y at original d.dns + s * dim * 4 so `f.out` sums exact slot weights.
                ga[n0] = g;
                da[n0] = dn;
                n0 += 1;
            }
        }
        sp.n0 = n0;
        if n0 > 0 {
            let bytes = n0 * hj;
            unsafe {
                put_async(d.gu_a.ptr, std::slice::from_raw_parts(ga.as_ptr().cast::<u8>(), bytes), c.stream)?;
                put_async(d.dn_a.ptr, std::slice::from_raw_parts(da.as_ptr().cast::<u8>(), bytes), c.stream)?;
            }
        }
    } else {
        unsafe {
            put_async(d.gu_a.ptr, std::slice::from_raw_parts(ga.as_ptr().cast::<u8>(), jbytes), c.stream)?;
            put_async(d.dn_a.ptr, std::slice::from_raw_parts(da.as_ptr().cast::<u8>(), jbytes), c.stream)?;
        }
    }
    let _ = dim;
    Ok(sp)
}

/// The experts of `n` rows, grouped by expert, into `y`: the router, every
/// row's picks and the shared expert, one launch over every expert's gate/up
/// pair and one over its down (64 rows a job), the weighted sums.
#[allow(clippy::too_many_arguments)]
unsafe fn moe_rows(c: &Ctx, d: &Dev, cfg: &Cfg, l: &LayerD, li: usize, es: Option<&mut ExpertStream>, n: usize, tp: &mut std::time::Instant) -> Res<()> {
    let (f, fx) = (&d.fx, &d.hfx);
    let (dim, inter, e, kk) = (cfg.dim, d.inter, l.e, l.k + 1);
    let use_vdot = n <= GRAPH_ROWS && verify_vdot_on();
    let (nt_idx, rmax) = if use_vdot {
        let ni = usize::from(n > 4);
        (ni, if ni == 0 { 4usize } else { 8usize })
    } else {
        (0usize, 64usize)
    };
    let nk = n * kk;
    // an expert of a short call takes one job
    let jmax = if n <= rmax { (e + 1).min(nk) } else { e + 1 + nk.div_ceil(rmax) + 1 };
    let (n_i, e_i, e1_i, k_i, kk_i, nk_i) = (n as i32, e as i32, e as i32 + 1, l.k as i32, kk as i32, nk as i32);
    let (rmax_i, jmax_i, in_i, hi, norm) = (rmax as i32, jmax as i32, inter as i32, dim as i32, cfg.norm_topk_prob as i32);
    let (bpg, bpd) = ((2 * inter).div_ceil(16) as u32, dim.div_ceil(16) as u32);
    let (bg, bd) = (bpg as i32, bpd as i32);
    let (nul, zero) = (0u64, 0i32);
    unsafe {
        if es.is_some() && n <= NMAX {
            if let Some(px) = d.host.as_ref().and_then(|h| h.px.as_ref()) {
                copy_host_input(c, d, px.host_mut(0, n * dim * 4).ok_or("host tier: a call past its input rows")?)?;
            }
        }
        fmv(c, f, l.router.ptr, e, dim, d.x.ptr, d.logits_e.ptr, n)?;
        c.launch(f.topk, (n.div_ceil(8) as u32, 1), 256, 0, kargs!(d.logits_e.ptr, l.bias.ptr, d.flag.ptr, n_i, e_i, k_i, cfg.route_scale, norm, d.pidx.ptr, d.pwt.ptr))?;
        st(c, 8, tp)?;
        let compact = use_vdot && es.is_some() && compact0_on();
        let mut es = es;
        let sp = match es.as_deref_mut() {
            Some(es) => {
                let sp = stream_rows(c, fx, es, li, d, nk, kk)?;
                st(c, 9, tp)?;
                sp
            }
            None => PSplit::default(),
        };
        if compact {
            c.launch(f.verify_gather, (nk as u32, 1), 256, 0, kargs!(d.pidx.ptr, nk_i, kk_i, d.p[0].ptr, d.p[1].ptr, d.pos.ptr, d.xg[0].ptr, d.xg[1].ptr))?;
        } else {
            c.launch(
                if e < 256 { fx.moe_group2 } else { fx.moe_group },
                (1, 1),
                1024,
                0,
                kargs!(d.pidx.ptr, nk_i, kk_i, e1_i, rmax_i, jmax_i, l.gu_t.ptr, l.dn_t.ptr, d.gu_a.ptr, d.dn_a.ptr, d.pos.ptr, d.srow.ptr, d.qq[0].ptr, d.qq[1].ptr, hi, in_i, d.ys.ptr, bg, bd),
            )?;
            let tot = (nk * dim) as u64;
            c.launch(fx.moe_gather, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(d.x.ptr, d.srow.ptr, nk_i, hi, d.xg[0].ptr, d.xg[1].ptr, d.xg[1].ptr))?;
        }
        // the expert cards' experts: on the gathered rows, copied over once they are here
        let used: Vec<usize> = (0..sp.cards.len()).filter(|&r| !sp.cards[r].is_empty()).collect();
        if !used.is_empty() {
            c.record_event(d.ev0.as_ref().ok_or("expert card: no event of the primary card")?.0)?;
            for &r in &used {
                remote_rows(c, d, li, r, &sp, nk, dim, rmax, l.kd, use_vdot.then_some(nt_idx))?;
            }
        }
        if use_vdot {
            let (k16, ks) = (moe_k16(), if moe_k16() == 1 { 16 } else { 8 });
            let fn_of = |q: Option<usize>| q.map_or(fx.mmp[nt_idx][0][k16], |q| fx.mmpk[nt_idx][0][k16][q]);
            let mut launch_j = jmax;
            if compact {
                let hj = std::mem::size_of::<HyJob>();
                let es_ref = es.as_deref().ok_or("expert stream: none")?;
                let (mut gj0, mut dj0) = (Vec::new(), Vec::new());
                for &exp in &sp.card0 {
                    let slot = es_ref.layers[li].slot_of[exp].ok_or("card 0: a pick it does not hold")?;
                    let (g0, d0) = es_ref.jobs[slot];
                    let c_e = sp.cnt[exp] as usize;
                    let r0 = sp.off[exp];
                    let (mut g, mut dn) = (g0, d0);
                    let j = gj0.len();
                    (g.y, g.res, g.ystride, g.blk0, g.xoff, g.nr) = (d.qq[0].ptr + (r0 * inter * 2) as u64, d.qq[1].ptr + (r0 * inter * 2) as u64, inter as i32, (j * bpg as usize) as i32, (r0 * dim) as i32, c_e as i32);
                    (dn.y, dn.res, dn.ystride, dn.blk0, dn.xoff, dn.nr) = (d.ys.ptr + (r0 * dim * 4) as u64, 0, dim as i32, (j * bpd as usize) as i32, (r0 * inter) as i32, c_e as i32);
                    gj0.push(g);
                    dj0.push(dn);
                }
                // Shared expert e sits at sp.off[e] with count n (<= rmax = 4 or 8).
                if let Some(&r0) = sp.off.get(e) {
                    let (mut g, mut dn) = l.shared_jobs;
                    let j = gj0.len();
                    (g.y, g.res, g.ystride, g.blk0, g.xoff, g.nr) = (d.qq[0].ptr + (r0 * inter * 2) as u64, d.qq[1].ptr + (r0 * inter * 2) as u64, inter as i32, (j * bpg as usize) as i32, (r0 * dim) as i32, n as i32);
                    (dn.y, dn.res, dn.ystride, dn.blk0, dn.xoff, dn.nr) = (d.ys.ptr + (r0 * dim * 4) as u64, 0, dim as i32, (j * bpd as usize) as i32, (r0 * inter) as i32, n as i32);
                    gj0.push(g);
                    dj0.push(dn);
                }
                let n0 = gj0.len();
                launch_j = n0;
                if n0 > 0 {
                    let bytes = n0 * hj;
                    let g_stage = d.verify_jobs.host_mut(0, bytes).ok_or("verify_jobs g overflow")?;
                    g_stage.copy_from_slice(std::slice::from_raw_parts(gj0.as_ptr().cast::<u8>(), bytes));
                    let d_stage = d.verify_jobs.host_mut(bytes, bytes).ok_or("verify_jobs d overflow")?;
                    d_stage.copy_from_slice(std::slice::from_raw_parts(dj0.as_ptr().cast::<u8>(), bytes));
                    put_async(d.gu_a.ptr, g_stage, c.stream)?;
                    put_async(d.dn_a.ptr, d_stage, c.stream)?;
                }
            }
            if launch_j > 0 {
                c.launch(fn_of(l.kd.0), (launch_j as u32 * bpg, 1), 32 * ks, 0, kargs!(d.gu_a.ptr, launch_j as i32, d.xg[0].ptr, d.xg[1].ptr, d.xg[1].ptr, hi, rmax_i, hi))?;
            }
            st(c, 10, tp)?;
            if launch_j > 0 {
                c.launch(fn_of(l.kd.1), (launch_j as u32 * bpd, 1), 32 * ks, 0, kargs!(d.dn_a.ptr, launch_j as i32, d.qq[0].ptr, d.qq[1].ptr, d.qq[1].ptr, in_i, rmax_i, in_i))?;
            }
        } else {
            c.launch(fx.mmp_g[1], (jmax as u32 * bpg, 1), 32 * 8, 0, kargs!(d.gu_a.ptr, jmax_i, d.xg[0].ptr, d.xg[1].ptr, d.xg[1].ptr, hi, rmax_i, hi))?;
            st(c, 10, tp)?;
            c.launch(fx.mmp_g[1], (jmax as u32 * bpd, 1), 32 * 8, 0, kargs!(d.dn_a.ptr, jmax_i, d.qq[0].ptr, d.qq[1].ptr, d.qq[1].ptr, in_i, rmax_i, in_i))?;
        }
        // the host's meanwhile, its rows queued behind this card's
        if !sp.host.is_empty() {
            let (h, es_ref) = (d.host.as_ref().ok_or("host tier: none")?, es.as_deref().ok_or("host tier: no stream")?);
            host_rows_call(c, d, es_ref, li, &sp, n)?;
            if n <= GRAPH_ROWS {
                if let Some(warm) = &h.warm {
                    let host_ids: Vec<usize> = sp.host.iter().map(|&(e, _)| e).collect();
                    warm.borrow_mut().offer(c, d, es_ref, li, &host_ids)?;
                }
            }
        }
        if !sp.wave.is_empty() {
            let es_ref = es.as_deref_mut().ok_or("expert stream: none")?;
            let unpinned = es_ref.slots().saturating_sub(es_ref.pinned).max(1);
            let mut gj = Vec::new();
            let mut dj = Vec::new();
            for chunk in sp.wave.chunks(unpinned) {
                // Drain Wave 0 / prior wave reads before evicting unpinned slots and reusing gu_a/dn_a.
                c.sync()?;
                es_ref.tick += 1;
                let fetch: Vec<usize> = chunk.iter().copied().filter(|&exp| !es_ref.on_peer(li, exp)).collect();
                stream_fetch(es_ref, li, &fetch);
                gj.clear();
                dj.clear();
                for &exp in chunk {
                    let (g0, d0) = es_ref.ensure(c, fx, li, exp)?;
                    let c_e = sp.cnt[exp] as usize;
                    for ps in 0..c_e.div_ceil(rmax) {
                        let (r0, nr, j) = (sp.off[exp] + ps * rmax, rmax.min(c_e - ps * rmax), gj.len());
                        let (mut g, mut dn) = (g0, d0);
                        (g.y, g.res, g.ystride, g.blk0, g.xoff, g.nr) = (
                            d.qq[0].ptr + (r0 * inter * 2) as u64,
                            d.qq[1].ptr + (r0 * inter * 2) as u64,
                            inter as i32,
                            (j * bpg as usize) as i32,
                            (r0 * dim) as i32,
                            nr as i32,
                        );
                        (dn.y, dn.res, dn.ystride, dn.blk0, dn.xoff, dn.nr) = (
                            d.ys.ptr + (r0 * dim * 4) as u64,
                            0,
                            dim as i32,
                            (j * bpd as usize) as i32,
                            (r0 * inter) as i32,
                            nr as i32,
                        );
                        gj.push(g);
                        dj.push(dn);
                    }
                }
                if !gj.is_empty() {
                    let wj = gj.len() as i32;
                    c.sync()?;
                    super::super::htod(d.gu_a.ptr, &gj)?;
                    super::super::htod(d.dn_a.ptr, &dj)?;
                    c.launch(fx.mmp_g[1], (gj.len() as u32 * bpg, 1), 32 * 8, 0, kargs!(d.gu_a.ptr, wj, d.xg[0].ptr, d.xg[1].ptr, d.xg[1].ptr, hi, rmax_i, hi))?;
                    c.launch(fx.mmp_g[1], (dj.len() as u32 * bpd, 1), 32 * 8, 0, kargs!(d.dn_a.ptr, wj, d.qq[0].ptr, d.qq[1].ptr, d.qq[1].ptr, in_i, rmax_i, in_i))?;
                }
            }
        }
        for &r in &used {
            c.wait_event(d.remotes[r].ev)?;
        }
        cu::memset_d8_async(d.y.ptr, 0, n * dim * 4, c.stream).map_err(derr)?;
        c.launch(fx.moe_gcombine, (dim.div_ceil(256) as u32, n as u32), 256, 0, kargs!(d.y.ptr, d.ys.ptr, d.pos.ptr, d.pwt.ptr, nul, nul, zero, n_i, kk_i, hi))?;
        st(c, 11, tp)
    }
}

fn unique_slots() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_DSV41_UNIQUE").as_deref() == Ok("1"))
}

/// Sort a call's picks by frequency, keeping the host-only set first
/// when slots should not duplicate a permanent home. Ties retain expert order.
fn prompt_slots(count: &[u32], keep: usize, resident: impl Fn(usize) -> bool) -> (Vec<usize>, usize) {
    let mut picked: Vec<usize> = (0..count.len()).filter(|&e| count[e] > 0).collect();
    picked.sort_by_key(|&e| (resident(e), std::cmp::Reverse(count[e])));
    let admit = picked.iter().take(keep).take_while(|&&e| !resident(e)).count();
    (picked, admit)
}

/// A prompt call's streamed layer after its picks: every picked expert on the
/// card, the ones the call reads most kept for the tokens after it.
unsafe fn stream_rows(c: &Ctx, fx: &HFuncs, es: &mut ExpertStream, li: usize, d: &Dev, nk: usize, kk: usize) -> Res<PSplit> {
    let n = nk / kk.max(1);
    let mut ids_vec;
    let ids: &[i32] = if n <= NMAX {
        let id_bytes = nk * 4;
        let id_buf = d.verify_ids.host_mut(0, id_bytes).ok_or("verify_ids overflow")?;
        unsafe { get_async(id_buf, d.pidx.ptr, c.stream)? };
        if d.host.as_ref().is_some_and(|h| h.px.is_some()) {
            c.wait_event(d.ev_x_done.0)?;
        }
        c.sync()?;
        unsafe { std::slice::from_raw_parts(id_buf.as_ptr().cast::<i32>(), nk) }
    } else {
        ids_vec = vec![0i32; nk];
        let px = d.host.as_ref().and_then(|h| h.px.as_ref()).filter(|_| spread_on());
        unsafe {
            cu::memcpy_dtoh_async(&mut ids_vec, d.pidx.ptr, c.stream).map_err(derr)?;
            if let Some(px) = px {
                let dst = px.host_mut(0, n * d.host.as_ref().map_or(0, |h| h.dim) * 4).ok_or("host tier: a call past its input rows")?;
                get_async(dst, d.x.ptr, c.stream)?;
            }
        }
        c.sync()?;
        &ids_vec
    };
    let px = d.host.as_ref().and_then(|h| h.px.as_ref()).filter(|_| spread_on());
    let mut count = vec![0u32; d.e];
    for r in ids.chunks(kk) {
        for &e in &r[..kk - 1] {
            *count.get_mut(e as usize).ok_or("expert stream: a pick past the layer's experts")? += 1;
        }
    }
    es.tick += 1;
    let mut sp = PSplit { cards: vec![Vec::new(); d.remotes.len()], ..PSplit::default() };
    let spread = spread_on() && n > 1;
    let mut missing = Vec::new();
    let mut held = 0usize;
    // the layer's share of the slots not pinned: its most picked experts (most first)
    // into this card's slots, wherever they are held, where they stay for the
    // answer's rows; the call's others run where they are
    let keep = (es.slots().saturating_sub(es.pinned) / es.layers.len().max(1)).max(2);
    // Do not spend prompt slots on pinned or peer-resident experts.
    // A short draft verification must never become synchronous promotion.
    let unique = spread && px.is_some() && unique_slots();
    let verify = spread && px.is_some() && d.draft.is_some() && n <= NMAX;
    let keep = if verify { 0 } else { keep };
    let card_of = |e: usize| match d.home.get(li * d.e + e).map_or(0, |h| h.load(Ordering::Relaxed)) {
        r @ 1.. if (r as usize) <= d.remotes.len() && d.remotes[r as usize - 1].pb.is_some() => Some(r as usize - 1),
        _ => None,
    };
    let (picked, admit) = prompt_slots(&count, keep, |e| unique && (es.layers[li].fixed[e].is_some() || card_of(e).is_some()));
    let record_stats = verify && n <= GRAPH_ROWS && stats();
    for (rank, &e) in picked.iter().enumerate() {
        let ce = count[e] as u64;
        match es.layers[li].slot_of[e] {
            Some(s) => {
                es.touch(s, es.tick);
                es.hits += 1;
                held += es.layers[li].fixed[e].is_none() as usize;
                if n <= GRAPH_ROWS {
                    sp.card0.push(e);
                }
                if record_stats {
                    PICKS0[0].fetch_add(ce, Ordering::Relaxed);
                }
            }
            None if !spread || rank < admit => missing.push(e),
            None => match card_of(e) {
                Some(r) => {
                    sp.cards[r].push(e);
                    if record_stats {
                        d.remotes[r].picks.fetch_add(ce, Ordering::Relaxed);
                    }
                }
                None if px.is_some() && (verify || count[e] as usize <= host_rows()) => {
                    sp.host.push((e, Vec::new()));
                    if record_stats {
                        if let Ok(mut g) = HOST_SEEN.lock() {
                            let m = g.get_or_insert_with(Default::default);
                            *m.entry((li as u16, e as u16)).or_insert(0) += ce as u32;
                        }
                        if es.ram.as_ref().is_none_or(|r| !r.at.contains_key(&(li, e))) {
                            HOST_FILE.fetch_add(ce, Ordering::Relaxed);
                        }
                    }
                }
                None => missing.push(e),
            },
        }
    }
    for (r, card_exps) in sp.cards.iter().enumerate() {
        d.remotes[r].touch_experts(li, card_exps);
    }
    if n <= GRAPH_ROWS {
        if let Some(warm) = d.host.as_ref().and_then(|h| h.warm.as_ref()) {
            warm.borrow_mut().publish(c, d, es)?;
        }
    }
    // the slots this call can build into: the ones it holds no pick of;
    // when a prompt call misses more experts than fit in unpinned slots,
    // process the remainder in GPU waves (`sp.wave`) instead of spilling
    // heavy experts to CPU or reserving 400 slots.
    let room = es.slots().saturating_sub(es.pinned).saturating_sub(held);
    if missing.len() > room {
        if n > GRAPH_ROWS {
            sp.wave = missing.split_off(room);
        } else if spread && px.is_some() {
            for e in missing.split_off(room) {
                match card_of(e) {
                    Some(r) => sp.cards[r].push(e),
                    None => sp.host.push((e, Vec::new())),
                }
            }
        }
    }
    if sp.any() || n <= GRAPH_ROWS {
        // the places `hy_moe_group` gives the rows: by expert, a row's entries in row order
        let mut off = vec![0usize; d.e + 1];
        for e in 0..d.e {
            off[e + 1] = off[e] + count[e] as usize;
        }
        let mut at = vec![usize::MAX; d.e];
        for (i, (x, _)) in sp.host.iter().enumerate() {
            at[*x] = i;
        }
        for (i, &e) in ids.iter().enumerate() {
            if i % kk < kk - 1 && at[e as usize] != usize::MAX {
                sp.host[at[e as usize]].1.push((i / kk) as u32);
            }
        }
        sp.off = off;
        sp.cnt = count.clone();
        if !sp.host.is_empty() {
            let hl: Vec<usize> = sp.host.iter().map(|&(e, _)| e).collect();
            stream_will_need(&es.model, &es.layers[li], &hl, es.ram.as_ref().map(|r| (r, li)));
        }
    }
    if !missing.is_empty() {
        // the expert cards' own come over from them, not from the file
        let fetch: Vec<usize> = missing.iter().copied().filter(|&e| !es.on_peer(li, e)).collect();
        stream_fetch(es, li, &fetch);
        for e in missing {
            es.ensure(c, fx, li, e)?;
            if n <= GRAPH_ROWS {
                sp.card0.push(e);
            }
        }
    }
    // a layer keeps its share of the slots; what it picked past that gives way first
    let share = if verify { picked.len() } else if unique { admit } else { (es.slots() / es.layers.len().max(1)).max(16) };
    for &e in picked.iter().skip(share) {
        if let Some(s) = es.layers[li].slot_of[e] {
            es.touch(s, 1);
        }
    }
    Ok(sp)
}

/// A prompt call's experts run off the primary card (`spread_on`): by expert
/// card, card 0's resident experts (when compacting `n <= GRAPH_ROWS`), the host's
/// with their rows (row order), and each expert's rows' first place and count.
#[derive(Default)]
struct PSplit {
    card0: Vec<usize>,
    cards: Vec<Vec<usize>>,
    host: Vec<(usize, Vec<u32>)>,
    wave: Vec<usize>,
    off: Vec<usize>,
    cnt: Vec<u32>,
}

impl PSplit {
    fn any(&self) -> bool {
        !self.host.is_empty() || !self.wave.is_empty() || self.cards.iter().any(|v| !v.is_empty())
    }
}

/// Expert card `r`'s experts of a prompt call: the gathered rows copied over
/// once the primary card has them (`ev0`), a job per 64 rows of an expert from
/// its slot, gate/up and down launched there, the down rows written straight
/// into the primary card's `ys` at their places; its event recorded.
#[allow(clippy::too_many_arguments)]
unsafe fn remote_rows(c: &Ctx, d: &Dev, li: usize, r: usize, sp: &PSplit, nk: usize, dim: usize, rmax: usize, kd: (Option<usize>, Option<usize>), nt_vdot: Option<usize>) -> Res<()> {
    let rm = d.remotes.get(r).ok_or("expert card: none such")?;
    let (es_cell, pb, pjh) = (rm.es.as_ref().ok_or("expert card: no stream")?, rm.pb.as_ref().ok_or("expert card: no prompt buffers")?, rm.pjh.as_ref().ok_or("expert card: no prompt staging")?);
    let es = es_cell.borrow();
    let ev0 = d.ev0.as_ref().ok_or("expert card: no event of the primary card")?;
    let inter = d.inter;
    let (bpg, bpd) = ((2 * inter).div_ceil(16), dim.div_ceil(16));
    let hj = std::mem::size_of::<HyJob>();
    let (mut gj, mut dj) = (Vec::new(), Vec::new());
    for &e in &sp.cards[r] {
        let slot = es.layers[li].slot_of[e].ok_or("expert card: a pick it does not hold")?;
        let (g0, d0) = es.jobs[slot];
        let c_e = sp.cnt[e] as usize;
        for ps in 0..c_e.div_ceil(rmax) {
            let (r0, nr, j) = (sp.off[e] + ps * rmax, rmax.min(c_e - ps * rmax), gj.len());
            let (mut g, mut dn) = (g0, d0);
            (g.y, g.res, g.ystride, g.blk0, g.xoff, g.nr) = (pb.qq[0].ptr + (r0 * inter * 2) as u64, pb.qq[1].ptr + (r0 * inter * 2) as u64, inter as i32, (j * bpg) as i32, (r0 * dim) as i32, nr as i32);
            (dn.y, dn.res, dn.ystride, dn.blk0, dn.xoff, dn.nr) = (d.ys.ptr + (r0 * dim * 4) as u64, 0, dim as i32, (j * bpd) as i32, (r0 * inter) as i32, nr as i32);
            gj.push(g);
            dj.push(dn);
        }
    }
    let nj = gj.len();
    if nj == 0 {
        return Ok(());
    }
    if nj > rm.pjmax {
        return Err(format!("expert card: {nj} prompt jobs past {}", rm.pjmax));
    }
    gj.extend(dj);
    let stage = pjh.host_mut(li * 2 * rm.pjmax * hj, 2 * nj * hj).ok_or("expert card: prompt staging past its block")?;
    // SAFETY: HyJob is repr(C) plain data
    stage.copy_from_slice(unsafe { std::slice::from_raw_parts(gj.as_ptr().cast::<u8>(), 2 * nj * hj) });
    let _on = super::super::CardGuard::enter(rm.c);
    let rc = rm.c;
    rc.wait_event(ev0.0)?;
    rc.copy_from(pb.xp[0].ptr, c, d.xg[0].ptr, nk * dim * 2)?;
    rc.copy_from(pb.xp[1].ptr, c, d.xg[1].ptr, nk * dim * 2)?;
    unsafe { put_async(pb.ja.ptr, stage, rc.stream)? };
    let (ga, da) = (pb.ja.ptr, pb.ja.ptr + (nj * hj) as u64);
    let (nj_i, hi, in_i, rmax_i) = (nj as i32, dim as i32, inter as i32, rmax as i32);
    if let Some(nt_idx) = nt_vdot {
        let (k16, ks) = (moe_k16(), if moe_k16() == 1 { 16 } else { 8 });
        let fn_of = |q: Option<usize>| q.map_or(rm.hfx.mmp[nt_idx][0][k16], |q| rm.hfx.mmpk[nt_idx][0][k16][q]);
        unsafe {
            rc.launch(fn_of(kd.0), ((nj * bpg) as u32, 1), 32 * ks, 0, kargs!(ga, nj_i, pb.xp[0].ptr, pb.xp[1].ptr, pb.xp[1].ptr, hi, rmax_i, hi))?;
            rc.launch(fn_of(kd.1), ((nj * bpd) as u32, 1), 32 * ks, 0, kargs!(da, nj_i, pb.qq[0].ptr, pb.qq[1].ptr, pb.qq[1].ptr, in_i, rmax_i, in_i))?;
        }
    } else {
        // the grouped launches the primary card runs its own with
        let f = rm.hfx.mmp_g[1];
        unsafe {
            rc.launch(f, ((nj * bpg) as u32, 1), 32 * 8, 0, kargs!(ga, nj_i, pb.xp[0].ptr, pb.xp[1].ptr, pb.xp[1].ptr, hi, rmax_i, hi))?;
            rc.launch(f, ((nj * bpd) as u32, 1), 32 * 8, 0, kargs!(da, nj_i, pb.qq[0].ptr, pb.qq[1].ptr, pb.qq[1].ptr, in_i, rmax_i, in_i))?;
        }
    }
    rc.record_event(rm.ev)?;
    rm.pexp.fetch_add(sp.cards[r].len() as u64, Ordering::Relaxed);
    Ok(())
}

/// The host's experts of a prompt/verify call (`PSplit::host`): each one's rows of
/// the call's input (read back with the picks) through gate/up, the clamped
/// SwiGLU and down on the host's cores, out at their places of the primary
/// card's `ys`, queued behind its launches.
unsafe fn host_rows_call(c: &Ctx, d: &Dev, es: &ExpertStream, li: usize, sp: &PSplit, n: usize) -> Res<()> {
    let h = d.host.as_ref().ok_or("host tier: none")?;
    // Prompt and draft verification must honor HOST_EXACT just like decode.
    let _float = h.exact.then(crate::qtensor::enter_float_activations_scope);
    let (px, py) = (h.px.as_ref().ok_or("host tier: no prompt rows")?, h.py.as_ref().ok_or("host tier: no prompt rows")?);
    let t = std::time::Instant::now();
    let (dim, inter, lim) = (h.dim, d.inter, es.layers[li].act.1);
    let pool = Some(host_pool());
    let mut rows_done = 0u64;
    let active: Vec<(usize, &[u32])> = sp.host.iter().filter(|(_, rows)| !rows.is_empty()).map(|(e, rows)| (*e, rows.as_slice())).collect();
    if active.is_empty() {
        return Ok(());
    }
    let record = |rows: u64| {
        let ns = t.elapsed().as_nanos() as u64;
        h.pexp.fetch_add(active.len() as u64, Ordering::Relaxed);
        h.prows.fetch_add(rows, Ordering::Relaxed);
        h.pns.fetch_add(ns, Ordering::Relaxed);
        // Match the row-weighted file and card counters in stream_rows.
        if n <= GRAPH_ROWS && d.draft.is_some() && stats() {
            h.picks.fetch_add(rows, Ordering::Relaxed);
            h.ns.fetch_add(ns, Ordering::Relaxed);
        }
    };
    let batch_all = host_batch() && ((h.exact && crate::qtensor::q4tp_host_groups_enabled(dim) && crate::qtensor::q4tp_host_groups_enabled(inter)) || crate::qtensor::a8w8_enabled());
    if batch_all {
        let mut sc = h.scratch.borrow_mut();
        sc.cold.clear();
        for &(ex, _) in &active {
            if es.ram.as_ref().is_none_or(|r| !r.at.contains_key(&(li, ex))) {
                sc.cold.push(ex);
            }
        }
        if !sc.cold.is_empty() {
            prefault_cold_experts(es, h, li, &sc.cold);
        }
        let ws = active.iter().map(|&(ex, _)| host_bytes(es, li, ex).ok_or("host tier: an expert outside the file")).collect::<Result<Vec<_>, _>>()?;
        let use_exact = if h.exact && ws.iter().all(|(_, dt)| *dt == [TensorDtype::Q4TiledP; 3]) && crate::qtensor::q4tp_host_groups_enabled(dim) && crate::qtensor::q4tp_host_groups_enabled(inter) {
            Some(true)
        } else if crate::qtensor::a8w8_enabled() && ws.iter().all(|(_, dt)| *dt == [TensorDtype::Q2TiledP; 3]) {
            Some(false)
        } else {
            None
        };
        if let Some(batch_exact) = use_exact {
            let xs_all: Vec<&[f32]> = (0..n)
                .map(|r| {
                    let src = px.host_mut(r * dim * 4, dim * 4).ok_or("host tier: a row past the call")?;
                    Ok(unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<f32>(), dim) })
                })
                .collect::<Res<_>>()?;
            let HostScratch { gu, x_offs, ranges, .. } = &mut *sc;
            let mut ai = 0usize;
            while ai < active.len() {
                let mut aj = ai;
                let mut total_rows = 0usize;
                while aj < active.len() && (total_rows == 0 || total_rows + active[aj].1.len() <= 256) {
                    total_rows += active[aj].1.len();
                    aj += 1;
                }
                let sub_active = &active[ai..aj];
                let sub_ws = &ws[ai..aj];
                x_offs.clear();
                ranges.clear();
                for (_, rows) in sub_active {
                    let s = x_offs.len();
                    x_offs.extend(rows.iter().map(|&r| r as usize));
                    ranges.push((s, x_offs.len()));
                }
                let need_gu = 2 * total_rows * inter;
                if gu.len() < need_gu {
                    gu.resize(need_gu, 0.0);
                }
                let (gs, us_all) = gu.split_at_mut(total_rows * inter);
                let us = &mut us_all[..total_rows * inter];
                {
                    let mut g_slices = Vec::with_capacity(sub_active.len());
                    let mut u_slices = Vec::with_capacity(sub_active.len());
                    let (mut grem, mut urem) = (&mut *gs, &mut *us);
                    for (_, rows) in sub_active {
                        let span = rows.len() * inter;
                        let (ga, gb) = grem.split_at_mut(span);
                        let (ua, ub) = urem.split_at_mut(span);
                        g_slices.push(ga);
                        u_slices.push(ua);
                        (grem, urem) = (gb, ub);
                    }
                    let mut batches = Vec::with_capacity(2 * sub_active.len());
                    for (i, ((w, dt), &(a, b))) in sub_ws.iter().zip(ranges.iter()).enumerate() {
                        let (ga, ua) = (std::mem::take(&mut g_slices[i]), std::mem::take(&mut u_slices[i]));
                        batches.push(crate::qtensor::HostBatch { dtype: dt[0], bytes: w[0], rows: inter, x_offs: &x_offs[a..b], out: ga });
                        batches.push(crate::qtensor::HostBatch { dtype: dt[1], bytes: w[1], rows: inter, x_offs: &x_offs[a..b], out: ua });
                    }
                    if !crate::qtensor::tiledp_matmat_host_many(&mut batches, &xs_all, dim, pool, batch_exact) {
                        return Err("host tier: verify experts outside multi-row host kernels".into());
                    }
                }
                for (a, &bv) in gs.iter_mut().zip(us.iter()) {
                    let (gv, uv) = if lim > 0.0 { (a.min(lim), bv.clamp(-lim, lim)) } else { (*a, bv) };
                    *a = gv / (1.0 + (-gv).exp()) * uv;
                }
                let dn_xs: Vec<&[f32]> = gs.chunks_exact(inter).collect();
                let mut dn_seq_offs = Vec::with_capacity(sub_active.len());
                let mut dn_ptrs = Vec::with_capacity(sub_active.len());
                let mut off_i = 0usize;
                {
                    let mut batches = Vec::with_capacity(sub_active.len());
                    x_offs.clear();
                    for &(ex, rows) in sub_active {
                        let b = rows.len();
                        let range = off_i..off_i + b;
                        dn_seq_offs.push((range, ex, b));
                        x_offs.extend(off_i..off_i + b);
                        off_i += b;
                    }
                    let mut base = 0usize;
                    let mut out_slices = Vec::with_capacity(sub_active.len());
                    for (_, ex, b) in &dn_seq_offs {
                        let at = sp.off[*ex] * dim * 4;
                        let dst = py.host_mut(at, *b * dim * 4).ok_or("host tier: rows past the call")?;
                        dn_ptrs.push((at, *b, dst.as_ptr()));
                        let out = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f32>(), *b * dim) };
                        out_slices.push(out);
                    }
                    for (i, ((w, dt), (range, _, _))) in sub_ws.iter().zip(&dn_seq_offs).enumerate() {
                        let offs = &x_offs[base..base + range.len()];
                        base += range.len();
                        let out = std::mem::take(&mut out_slices[i]);
                        batches.push(crate::qtensor::HostBatch { dtype: dt[2], bytes: w[2], rows: dim, x_offs: offs, out });
                    }
                    if !crate::qtensor::tiledp_matmat_host_many(&mut batches, &dn_xs, inter, pool, batch_exact) {
                        return Err("host tier: verify down experts outside multi-row host kernels".into());
                    }
                }
                for (at, b, ptr) in dn_ptrs {
                    unsafe { put_async(d.ys.ptr + at as u64, std::slice::from_raw_parts(ptr, b * dim * 4), c.stream)? };
                    rows_done += b as u64;
                }
                ai = aj;
            }
            record(rows_done);
            return Ok(());
        }
    }
    let (mut xs, mut g, mut u) = (Vec::new(), Vec::new(), Vec::new());
    for (e, rows) in sp.host.iter() {
        let (e, b) = (*e, rows.len());
        if b == 0 {
            continue;
        }
        let (w, [dt, dtu, dt2]) = host_bytes(es, li, e).ok_or("host tier: an expert outside the file")?;
        xs.clear();
        for &r in rows {
            let src = px.host_mut(r as usize * dim * 4, dim * 4).ok_or("host tier: a row past the call")?;
            // SAFETY: f32 rows read back from the card, 4-aligned in a page-aligned block
            xs.extend_from_slice(unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<f32>(), dim) });
        }
        g.resize(b * inter, 0.0);
        u.resize(b * inter, 0.0);
        let ok = crate::qtensor::tiledp_matmat_host(dt, w[0], &xs, b, inter, dim, &mut g, pool) && crate::qtensor::tiledp_matmat_host(dtu, w[1], &xs, b, inter, dim, &mut u, pool);
        if !ok {
            return Err(format!("host tier: an expert of {dt:?} outside the host's kernels"));
        }
        for (a, &bv) in g.iter_mut().zip(&u) {
            let (gv, uv) = if lim > 0.0 { (a.min(lim), bv.clamp(-lim, lim)) } else { (*a, bv) };
            *a = gv / (1.0 + (-gv).exp()) * uv;
        }
        let at = sp.off[e] * dim * 4;
        let dst = py.host_mut(at, b * dim * 4).ok_or("host tier: rows past the call")?;
        // SAFETY: page-locked f32 rows of this expert alone, 4-aligned
        let out = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f32>(), b * dim) };
        if !crate::qtensor::tiledp_matmat_host(dt2, w[2], &g, b, dim, inter, out, pool) {
            return Err(format!("host tier: an expert of {dt2:?} outside the host's kernels"));
        }
        // SAFETY: the rows written above; rewritten a layer later, after `stream_rows`' wait
        unsafe { put_async(d.ys.ptr + at as u64, std::slice::from_raw_parts(dst.as_ptr(), b * dim * 4), c.stream)? };
        rows_done += b as u64;
    }
    record(rows_done);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{deal_cards, prompt_slots};

    #[test]
    fn prompt_cache_counts_only_host_candidates() {
        let count = [9, 1, 8, 3, 3, 0];
        let resident = |e| e == 0 || e == 2;
        assert_eq!(prompt_slots(&count, 2, resident), (vec![3, 4, 1, 0, 2], 2));
        assert_eq!(prompt_slots(&count, 8, resident).1, 3);
        assert_eq!(prompt_slots(&count, 0, resident).1, 0);
        assert_eq!(prompt_slots(&count, 2, |_| true).1, 0);
        assert_eq!(prompt_slots(&count, 2, |_| false), (vec![0, 2, 3, 4, 1], 2));
    }

    /// The dealt cards' picks over their weights stay even, every card full.
    #[test]
    fn deal_cards_balances_picks() {
        // a steep profile: count of rank i ~ 1e6 / (i + 10)
        let ranked: Vec<(usize, usize)> = (0..4000).map(|i| (i / 100, i % 100)).collect();
        let counts: Vec<u32> = (0..4000u32).map(|i| 1_000_000 / (i + 10)).collect();
        let (cap, wt) = ([600usize, 1000, 1000, 1000], [0.4f64, 1.0, 1.0, 1.0]);
        let got = deal_cards(&ranked, &counts, &cap, &wt);
        assert_eq!(got.iter().map(Vec::len).collect::<Vec<_>>(), cap);
        let pos = |lx: &(usize, usize)| lx.0 * 100 + lx.1;
        let load: Vec<f64> = got.iter().map(|g| g.iter().map(|lx| counts[pos(lx)] as f64).sum()).collect();
        let r: Vec<f64> = load.iter().zip(wt).map(|(l, w)| l / w).collect();
        let (lo, hi) = (r.iter().copied().fold(f64::MAX, f64::min), r.iter().copied().fold(0.0, f64::max));
        // within a tenth: this card's room fills last, with the coldest
        assert!(hi / lo < 1.1, "picks over weights {r:?}");
        assert!((r[1] - r[3]).abs() / r[1] < 0.01, "the expert cards apart: {r:?}");
        // the hottest go out once each, the top of the ranking only
        let mut all: Vec<usize> = got.iter().flatten().map(pos).collect();
        all.sort_unstable();
        assert_eq!(all, (0..3600).collect::<Vec<_>>());
    }
}
