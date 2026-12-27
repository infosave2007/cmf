//! GLM-5.4 (`glm_loop`) on CUDA, beside the hybrid arm whose matvecs and routed-expert launches it borrows
//! (`crate::glm_loop` has the semantics).
//!
//! A whole token runs on the card: the latent attention with its index, the loop's gate, the router and the experts. An
//! expert the card does not hold is computed by the host while the card is at the others (its router tells the host by
//! mapped memory), and starts on its way to the card after the step (`places`). A prompt goes a visit of a layer at a time
//! over up to `CMF_GLM_ROWS` rows: the dense weights expanded to f16 and multiplied by cuBLAS, the experts' rows grouped by
//! expert, those without a place brought over the bus for the visit.
//!
//! Every state a later token reads is stored by position, so a sequence goes back by its position alone. Not so with the delta
//! layers of Ling-3.3-flash, which runs here as well (`delta`).
//!
//! The file's draft layer keeps its keys and values beside the stack's: a pass leaves its hidden rows, the draft layer reads
//! them with the next tokens, and `draft` goes on from the last one.
//!
//! Over several cards (`CMF_CUDA_DEVICES`) each has a run of the layers, their caches and their experts; the stream goes from
//! one to the next, and back for the region's second cycle. The draft layer and the head are on the last one.

use super::super::{CardGuard, Ctx};
use super::super::qwen4::VmMem;
use super::*;
use crate::glm_loop::{Attn, Cfg, Ffn, Globals, Glu, Layer, Maps, Media, Mix, Moe, No};
use crate::expert_shelf::{FREE, Keep, stay};
use crate::glm_loop_talks::{Card, HELD, LEFT, Model, Move, SPARE, STEPS, Said, Seats, Stack, Step as Asked, all_left, between, holds as held};
use crate::nemochonk_host::ExpertBytes;
use crate::qtensor::QTensor;

mod ahead;
mod delta;
mod places;
use ahead::{NEAR, Odds};
use delta::{BlockD, DeltaD, DeskD, Fd, Stands};
pub(in crate::gpu_cuda) use places::Pace;
use places::{Packers, Places, RAW, Ring, STAGES, Shape};

const SRC: &str = include_str!("../glm_loop.cu");
/// Rows of a decode step: a token and its drafts.
pub(in crate::gpu_cuda) const STEP: usize = 8;
/// Keys an attention tile takes, heads a block of it, positions an index block scores (`KT`, `IT` in `glm_loop.cu`).
const KT: usize = 128;
const HG: usize = 4;
/// `RT` of glm_loop.cu: the threads of a block that holds a row.
const RT: u32 = 1024;
const IT: usize = 64;
/// Rows of a prompt whose queries are on the card at once, and rows of one attention launch.
const ATT: usize = 512;
const PART: usize = 32;
/// Positions the index scores at once for them.
const BAND: usize = 8192;
/// Positions up to which a prompt's rows are scored against all of their keys (`CMF_GLM_DENSE`, 0: never; `ALLK` in
/// `glm_loop.cu`), and the memory the scores take at once.
const DENSE: usize = 12288;
const ALLK: usize = 16384;
/// Mebibytes (`CMF_GLM_SCORES_MB`): what the card's cache holds.
const SCORES: usize = 64;
/// Rows of a prompt whose picks are read together from there on: rows side by side pick much the same.
const TOGETHER: usize = 128;
/// Rows of a prompt's expert batch, and rows of one of its jobs.
const LOT: usize = 2048;
const JOB: usize = 64;
/// Rows from which a prompt's expert is worth expanding to f16 for cuBLAS (`CMF_GLM_MANY`): its launches cost the same whatever the
/// size, the reading of the weights does not. Measured on experts of 5 and of 12 million weights a matrix.
fn many_rows(weights: usize) -> usize {
    if weights > 8 << 20 { 8 } else { 64 }
}
/// Experts without a place that are on the card in passing: at least so many, up to four times that on a card with room for
/// thousands (`CMF_GLM_GUESTS`); and how many of them a launch waits for.
const GUESTS: usize = 64;
const GROUP: usize = 8;
/// Steps that send all of theirs over the bus, for its pace.
const TRIALS: usize = 4;
/// Rows of a prompt that the host takes a part in, for one layer.
const HOSTED: usize = 1024;
/// Experts on their way from the disk at once for a prompt's layer.
const READ_AHEAD: usize = 24;
/// Rows of a prompt from which the experts of its next layer come before its router has named them: most are asked for.
const AHEAD: usize = 512;
/// `Told` in `glm_loop.cu`: a sequence number, then (expert, weight) pairs.
const TOLD: usize = 64 + 64 * 8;
/// `Ahead` there, by visit.
const GUESSED: usize = 64 + STEP * NEAR * 8;
/// How sure a guess about the next visit must be for its expert to be read from the disk or brought over the bus ahead, in
/// percent (`CMF_GLM_SURE`; above 100: none is).
const SURE: usize = 60;
/// As sure when experts come from the disk: that is what a token waits for, and a wrong guess reads 20 MB for nothing (GLM-5.4
/// q4tp on four V100: 1.62 tok/s at 50, 1.74 at 70, 1.69 at 85).
const SURE_ON_DISK: usize = 70;

fn env(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// Whether elastic CUDA virtual memory (`VmMem`) is used for `Big`, KV `banks`/`ix.keys`, and `Places` tail.
fn elastic_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("CMF_GLM_ELASTIC").as_deref().map(str::trim) {
        Ok("0") => false,
        Ok("1") => true,
        _ => super::super::cc_major() >= 7,
    })
}

/// Positions of KV (`banks` + `ix.keys`) kept mapped initially and step size when growing under elastic `VmMem`.
const KV_STEP: usize = 8192;

/// Allocator backing `Big` buffers: normal `Buf::new`, dry-run byte sizing, or slicing one `VmMem` arena.
enum BufPool {
    Direct,
    Count(usize),
    Slice { base: u64, off: usize },
}

impl BufPool {
    fn alloc(&mut self, bytes: usize) -> Res<Buf> {
        match self {
            BufPool::Direct => Buf::new(bytes),
            BufPool::Count(off) => {
                let cur = *off;
                *off = cur + bytes.next_multiple_of(256);
                Ok(Buf { ptr: cur as u64, bytes, owned: false, slab: None })
            }
            BufPool::Slice { base, off } => {
                let ptr = *base + *off as u64;
                *off += bytes.next_multiple_of(256);
                Ok(Buf { ptr, bytes, owned: false, slab: None })
            }
        }
    }
}

fn span_rows() -> usize {
    // every pass brings the experts without a place anew, and expands each of them: the more rows it has, the less each row pays
    let own = if super::super::card_total() >= 40 << 30 { 16384 } else { 8192 };
    env("CMF_GLM_ROWS").unwrap_or(own).clamp(STEP, 16384).min(context().max(STEP))
}

struct Fx {
    norm: cs::CUfunction,
    out: cs::CUfunction,
    gate: cs::CUfunction,
    pair: cs::CUfunction,
    fmv: cs::CUfunction,
    lat: cs::CUfunction,
    iscore: cs::CUfunction,
    isel: cs::CUfunction,
    kvb: cs::CUfunction,
    qhalf: cs::CUfunction,
    iq: cs::CUfunction,
    iband: cs::CUfunction,
    join: cs::CUfunction,
    half: cs::CUfunction,
    qlat_few: cs::CUfunction,
    attn: cs::CUfunction,
    attn_few: cs::CUfunction,
    merge: cs::CUfunction,
    route: cs::CUfunction,
    gather: cs::CUfunction,
    /// Below sm_80 (`CMF_GLM_DUO=0`: `hy_mmpk` there too): a few rows' experts of two bits and of four, the attention's output
    /// product of four, and the rows they read.
    duo: Option<([cs::CUfunction; 3], cs::CUfunction)>,
    topk: cs::CUfunction,
    rows: cs::CUfunction,
    take: cs::CUfunction,
    scaled: cs::CUfunction,
    mark: cs::CUfunction,
    rank: cs::CUfunction,
    pack: cs::CUfunction,
    soft: cs::CUfunction,
    even: cs::CUfunction,
    ladder: cs::CUfunction,
    unpack: cs::CUfunction,
    unpack2: cs::CUfunction,
    unrung: cs::CUfunction,
    sum: cs::CUfunction,
    add: cs::CUfunction,
    pick: cs::CUfunction,
    /// None before sm_80, or under `CMF_GLM_RAW=0`.
    raw: Option<RawFns>,
    own: Fd,
}

/// The kernels of experts as the file has them, by [2 bits, 4].
struct RawFns {
    /// By [up to 4 rows, up to 8].
    few: [[cs::CUfunction; 2]; 2],
    /// Into f16 rows.
    open: [cs::CUfunction; 2],
}

struct IdxD {
    wq: Arc<DevMat>,
    wk: Arc<DevMat>,
    set_q: MmaSet,
    set_k: MmaSet,
    wp: Buf,
    kn_w: Buf,
    kn_b: Buf,
    /// The index keys by position (by block), f16.
    keys: Buf,
    blocks: Option<BlockD>,
}

struct MoeD {
    /// The layer's number among those with experts.
    at: usize,
    e: usize,
    router: Buf,
    bias: Buf,
    pair: Arc<DevMat>,
    down: Arc<DevMat>,
    /// `Moe::limit`. The kernels bound the gate before its SiLU: 9.9995 for 10.
    limit: f32,
    /// The `KDS` index of the launches of the routed experts and of the shared one.
    kd: [Option<usize>; 2],
    kd_shared: [Option<usize>; 2],
}

struct DenseD {
    pair: Arc<DevMat>,
    down: Arc<DevMat>,
    set_gu: MmaSet,
    set_dn: MmaSet,
}

enum FfnD {
    Dense(DenseD),
    Moe(MoeD),
}

enum MixD {
    Latent(Box<LatentD>),
    Delta(Box<DeltaD>),
}

struct LayerD {
    in_norm: Buf,
    post_norm: Buf,
    mix: MixD,
    ffn: FfnD,
}

impl LayerD {
    fn latent(&self) -> Option<&LatentD> {
        if let MixD::Latent(l) = &self.mix { Some(l) } else { None }
    }

    fn index(&self) -> Option<&IdxD> {
        self.latent()?.ix.as_ref()
    }

    /// The matrices a prompt's rows go through expanded.
    fn mats(&self) -> Vec<&DevMat> {
        match &self.mix {
            MixD::Latent(l) => vec![&l.qa, &l.kva, &l.qb, &l.o],
            MixD::Delta(l) => l.mats(),
        }
    }
}

struct LatentD {
    qn: Buf,
    kvn: Buf,
    qa: Arc<DevMat>,
    kva: Arc<DevMat>,
    qb: Arc<DevMat>,
    o: Arc<DevMat>,
    /// kv_b as the file has it: a row's nibbles, a scale a group of 32. Of maps apart: f16 rows, and nothing.
    kvb: (Buf, Buf),
    /// `[heads, H]`
    gate: Option<Buf>,
    set_a: MmaSet,
    set_b: MmaSet,
    set_o: MmaSet,
    ix: Option<IdxD>,
}

struct MtpD {
    eh: Arc<DevMat>,
    set_eh: MmaSet,
    enorm: Buf,
    hnorm: Buf,
    norm: Buf,
    layer: LayerD,
    pair: [Buf; 2],
}

/// What the rows of a pass lie on, from their embeddings to the stream: one for a few rows, one for a prompt's, so that a step
/// can run between two layers of a prompt.
struct Desk {
    h: Buf,
    start: Buf,
    /// The pass's embeddings as they came, for the draft layer, and the normed hidden row before each.
    emb: Option<Buf>,
    hid: Option<Buf>,
    x: Buf,
    ya: Buf,
    yqa: Buf,
    ykv: Buf,
    yk: Buf,
    yq: Buf,
    yiq: Buf,
    yw: Buf,
    ql: Buf,
    score: Buf,
    part: Buf,
    /// The index's picks of a pass: for the layers outside the region, then for each layer of the region with an index.
    picks: Vec<Buf>,
    /// By row: where its conversation's caches begin and its position there; the same for the draft layer; its angles.
    cr: Buf,
    mcr: Buf,
    cs: Buf,
    /// The draft layer's stream.
    mh: Option<Buf>,
    /// The gates of the index over blocks, those of the heads, what a delta layer lies on, and [`delta::table`].
    ykg: Option<Buf>,
    yg: Option<Buf>,
    delta: Option<DeskD>,
    sr: Option<Buf>,
    up: HostArena,
}

impl Desk {
    fn new(cfg: &Cfg, rows: usize, ctx: usize, ixs: usize, spec: bool) -> Res<Self> {
        let up = HostArena::new(Self::up_bytes(cfg, rows))?;
        Self::new_in(cfg, rows, ctx, ixs, spec, &mut BufPool::Direct, up)
    }

    fn up_bytes(cfg: &Cfg, rows: usize) -> usize {
        rows * ((cfg.dim + cfg.rope) * 4 + 16) + delta::table_bytes(rows) + 4096
    }

    fn new_in(cfg: &Cfg, rows: usize, ctx: usize, ixs: usize, spec: bool, pool: &mut BufPool, up: HostArena) -> Res<Self> {
        let (dim, nh, d) = (cfg.dim, cfg.nh, cfg.lora + cfg.rope);
        // rows whose queries are there at once, rows of one launch
        let (att, part) = (rows.min(ATT).max(STEP), rows.min(PART).max(STEP));
        let tiles = cfg.reads().div_ceil(KT) + cfg.window.div_ceil(KT);
        let h = pool.alloc(rows * dim * 4 + 64)?;
        let start = pool.alloc(rows * dim * 4 + 64)?;
        let emb = if spec { Some(pool.alloc(rows * dim * 4 + 64)?) } else { None };
        let hid = if spec { Some(pool.alloc((rows + 1) * dim * 4 + 64)?) } else { None };
        let x = pool.alloc(rows * dim * 4 + 64)?;
        let ya = pool.alloc(rows * dim * 4 + 64)?;
        let yqa = pool.alloc(rows * cfg.q_lora * 4 + 64)?;
        let ykv = pool.alloc(rows * d * 4 + 64)?;
        let yk = pool.alloc(rows * cfg.ix_hd * 4 + 64)?;
        let yq = pool.alloc(att * nh * cfg.hd() * 4 + 64)?;
        let yiq = pool.alloc(att * cfg.ix_nh * cfg.ix_hd * 4 + 64)?;
        let yw = pool.alloc(att * cfg.ix_nh * 4 + 64)?;
        let ql = pool.alloc(att * nh * d * 4 + 64)?;
        let score = pool.alloc(part * ctx * 4 + 64)?;
        let part_b = pool.alloc(part * nh * tiles * (cfg.lora + 2) * 4 + 64)?;
        let mut picks = Vec::with_capacity(ixs);
        for _ in 0..ixs {
            picks.push(pool.alloc(rows * cfg.reads() * 4 + 64)?);
        }
        let cr = pool.alloc(rows * 2 * 4 + 64)?;
        let mcr = pool.alloc(rows * 2 * 4 + 64)?;
        let cs = pool.alloc(rows * cfg.rope * 4 + 64)?;
        let mh = if spec { Some(pool.alloc(rows.min(ATT) * dim * 4 + 64)?) } else { None };
        let ykg = if cfg.block > 1 { Some(pool.alloc(rows * cfg.ix_hd * 4 + 64)?) } else { None };
        let yg = if cfg.kda.is_some() { Some(pool.alloc(att * nh * 4 + 64)?) } else { None };
        let delta = DeskD::new(cfg, rows, pool)?;
        let sr = if cfg.kda.is_some() || cfg.block > 1 { Some(pool.alloc(delta::table_bytes(rows))?) } else { None };
        Ok(Self { h, start, emb, hid, x, ya, yqa, ykv, yk, yq, yiq, yw, ql, score, part: part_b, picks, cr, mcr, cs, mh, ykg, yg, delta, sr, up })
    }
}

/// What the draft layer needs of a conversation: the normed hidden rows of its last positions, (the first, how many), and
/// whom it has read as the token at a position: (position, token).
struct Talk {
    hid: Option<Buf>,
    hid_at: Option<(usize, usize)>,
    read: Option<(usize, u32)>,
}

/// What only a prompt's passes need.
struct Big {
    desk: Desk,
    x16: Buf,
    q16: Buf,
    o16: Buf,
    wd: Buf,
    wd_elems: usize,
    yp: Buf,
    xh: Buf,
    kit: Kit,
    logits: Buf,
    pidx: Buf,
    pwt: Buf,
    /// Of the experts that go through cuBLAS: their rows, then the weights of those, then 0, 1, 2, ..
    many: Buf,
    pair16: Option<Buf>,
    /// The host's rows of a layer: what goes in, what comes out.
    ask: HostArena,
    answer: HostArena,
    asked: cs::CUevent,
    /// kv_b of the layer at work, the heads' mixed latents (before them, their queries), the index's queries and products.
    kvb: Buf,
    mix: Buf,
    iq: Buf,
    prod: Buf,
    all: Option<All>,
    /// Elastic virtual memory backing all device buffers of `Big` (0 bytes mapped between prompts).
    vm: Option<VmMem>,
    mapped: bool,
}

impl Big {
    /// Bytes needed to map `Big` if it is currently unmapped.
    fn lacks(&self) -> usize {
        self.vm.as_ref().map_or(0, |vm| vm.lacks(vm.size()))
    }

    /// Maps `Big`'s virtual memory and re-initializes the `many` count array (`0..=LOT`).
    fn map(&mut self, c: &Ctx, count_off: usize) -> Res<()> {
        if self.mapped {
            return Ok(());
        }
        if let Some(vm) = self.vm.as_mut() {
            vm.map_to(vm.size())?;
            let count: Vec<u8> = (0..=LOT as i32).flat_map(i32::to_le_bytes).collect();
            unsafe { put_async(self.many.ptr + count_off as u64, &count, c.stream)? };
        }
        self.mapped = true;
        Ok(())
    }

    /// Unmaps `Big`'s virtual memory so the card can reclaim it for expert slots.
    fn unmap(&mut self) {
        if let Some(vm) = self.vm.as_mut()
            && self.mapped
        {
            vm.unmap_to(0);
            self.mapped = false;
        }
    }
}

/// What a prompt's rows against all their keys at once take.
struct All {
    /// Positions up to which the bank is read as it is.
    most: usize,
    /// Every row's and head's scores, then its weights.
    s: Buf,
    /// The rows' queries, the latents under the weights, the weights' sums.
    qh: Buf,
    y: Buf,
    inv: Buf,
    /// For each `TOGETHER` rows of a launch's: the positions they read, how many of them are before each 32.
    bits: Buf,
    rank: Buf,
    words: usize,
    /// The rows of the bank they read.
    keys: Buf,
}

/// What a batch of experts lies on while it is computed: rows and their planes, the products, the lists of jobs, rows, sums.
struct Kit {
    xg: [Buf; 2],
    qq: [Buf; 2],
    ys: Buf,
    list: Buf,
}

impl Kit {
    fn new(cfg: &Cfg, rows: usize, jobs: usize) -> Res<Self> {
        Self::new_in(cfg, rows, jobs, &mut BufPool::Direct)
    }

    fn new_in(cfg: &Cfg, rows: usize, jobs: usize, pool: &mut BufPool) -> Res<Self> {
        let xg0 = pool.alloc(rows * cfg.dim * 2 + 64)?;
        let xg1 = pool.alloc(rows * cfg.dim * 2 + 64)?;
        let qq0 = pool.alloc(rows * cfg.moe_inter * 2 + 64)?;
        let qq1 = pool.alloc(rows * cfg.moe_inter * 2 + 64)?;
        let ys = pool.alloc(rows * cfg.dim * 4 + 64)?;
        let list = pool.alloc(jobs * 2 * std::mem::size_of::<HyJob>() + rows * 24 + 4096)?;
        Ok(Self { xg: [xg0, xg1], qq: [qq0, qq1], ys, list })
    }
}

/// The experts that pass through the card, and what a step computes them on.
struct Passing {
    ring: Ring,
    fx: Packers,
    few: Kit,
}

/// The guesses about the next visit's experts.
struct Hint {
    /// By visit: the next one's layer, and its norm's weights over the visit's own. None: the next one is on another card, or has
    /// no experts.
    to: Vec<Option<(usize, Buf)>>,
    logits: Buf,
    counter: Buf,
    told: HostArena,
    odds: Odds,
    sure: f32,
    /// The experts the next visit will most likely ask for in vain, the surest first, and which visit said so.
    of: (usize, Vec<(usize, f32)>),
    /// Those on their way from the disk because of it.
    early: Vec<crate::expert_shelf::Loan>,
    /// When the host was through with its last experts; how long it takes from there to the next visit's picks, in ms.
    since: Option<(usize, std::time::Instant)>,
    gap: f32,
}

impl Hint {
    fn new(d: &Dev, layers: &[Layer], cfg: &Cfg) -> Res<Option<Self>> {
        let sure = env("CMF_GLM_SURE").unwrap_or(if d.places.shelved() { SURE_ON_DISK } else { SURE });
        // the cut lies between the last pick and the one after it
        if sure > 100 || cfg.top_k >= NEAR.min(d.places.each) {
            return Ok(None);
        }
        let moe = |vi: usize| cfg.visits.get(vi).map(|v| v.0).filter(|&l| d.layers[l].is_some() && matches!(layers[l].ffn, Ffn::Moe(_)));
        let to = (0..cfg.visits.len()).map(|vi| {
            let (Some(l), Some(next)) = (moe(vi), moe(vi + 1)) else { return Ok(None) };
            let by: Vec<f32> = layers[next].post_norm.iter().zip(&layers[l].post_norm).map(|(&b, &a)| if a.abs() > 1e-12 { b / a } else { 0.0 }).collect();
            Ok(Some((next, f32b(&by)?)))
        });
        let to = to.collect::<Res<Vec<_>>>()?;
        let told = HostArena::new(to.len() * GUESSED)?;
        told.host_mut(0, to.len() * GUESSED).ok_or("no room for the guesses")?.fill(0);
        let counter = Buf::new(64)?;
        unsafe { cu::memset_d8_async(counter.ptr, 0, 64, d.c.stream).map_err(derr)? };
        let odds = Odds::new(to.len());
        Ok(Some(Self {
            to,
            logits: Buf::new(STEP * d.places.each * 4)?,
            counter,
            told,
            odds,
            sure: sure as f32 / 100.0,
            of: (usize::MAX, Vec::new()),
            early: Vec::new(),
            since: None,
            gap: 0.2,
        }))
    }
}

/// One card's part of the stack.
struct Dev {
    c: &'static Ctx,
    /// When the stream has left for another card.
    gone: cs::CUevent,
    // before the memory its thread writes to
    places: Places,
    fx: Fx,
    hfx: Arc<HFuncs>,
    /// By number; none: the layer is on another card.
    layers: Vec<Option<LayerD>>,
    /// The layers with an index, wherever they are, and those that read no keys at all.
    indexed: Vec<bool>,
    deltas: Vec<bool>,
    mtp: Option<MtpD>,
    norm: Buf,
    gates: Vec<(Buf, f32)>,
    head_set: Option<MmaSet>,
    vocab: usize,
    ctx: usize,
    rows: usize,
    /// The keys and values of a visit by position, those of all conversations; the draft layer's last. Empty for the visits of
    /// another card.
    banks: Vec<Buf>,
    /// Elastic KV virtual memory backing `banks` and `ix.keys`, each paired with bytes per position.
    kv_vm: Vec<(VmMem, usize)>,
    kv_mapped: usize,
    /// Minimum VRAM kept free on this card beside elastic pools.
    reserve: usize,
    few: Desk,
    p: [Buf; 2],
    q: [Buf; 2],
    po: [Buf; 2],
    xg: [Buf; 2],
    /// `Fx::duo`'s rows, f32.
    xf: Option<Buf>,
    qq: [Buf; 2],
    ys: Buf,
    logits_e: Buf,
    pwt: Buf,
    pos: Buf,
    src: Buf,
    gu_a: Buf,
    dn_a: Buf,
    gu_t: Buf,
    dn_t: Buf,
    counter: Buf,
    logits: Buf,
    picked: Buf,
    big: Option<Big>,
    /// None when every expert has a place.
    passing: std::cell::RefCell<Option<Passing>>,
    hint: std::cell::RefCell<Option<Hint>>,
    // memory both sides see
    hx: HostArena,
    extra: HostArena,
    told: HostArena,
    out: HostArena,
    seq: u32,
}

// SAFETY: driver handles and memory of one context, used under the lock of `CARD`.
unsafe impl Send for Dev {}

impl Drop for Dev {
    fn drop(&mut self) {
        // what is let go after this belongs to this card
        let _ = self.c.current();
        // SAFETY: the card's own event; whoever waits for it has it already.
        let _ = unsafe { cu::event::destroy(self.gone) };
    }
}

impl Dev {
    fn kv_lacks(&self, want_pos: usize) -> usize {
        self.kv_vm.iter().map(|(vm, per)| vm.lacks(want_pos * *per + 4096)).sum()
    }

    fn kv_map_to(&mut self, want_pos: usize) -> Res<()> {
        for (vm, per) in &mut self.kv_vm {
            vm.map_to(want_pos * *per + 4096)?;
        }
        self.kv_mapped = want_pos;
        Ok(())
    }

    fn kv_unmap_to(&mut self, want_pos: usize) {
        if self.kv_vm.is_empty() {
            return;
        }
        let _ = self.c.sync();
        for (vm, per) in &mut self.kv_vm {
            vm.unmap_to(want_pos * *per + 4096);
        }
        self.kv_mapped = want_pos;
    }
}

/// The stack over its cards, in the order of the layers.
struct Cards {
    devs: Vec<Dev>,
    /// By visit: whose it is.
    of: Vec<usize>,
    /// Whose positions are where, on every card alike, and what else belongs to each of them, on the last one.
    seats: Seats,
    talks: Vec<Talk>,
    stands: Stands,
    /// Whose prompts are being read.
    reading: Vec<u64>,
    kv_cap: usize,
}

/// The card this thread's calls go to while the visits stay there.
struct On(Option<CardGuard>);

impl On {
    fn go(&mut self, c: &'static Ctx) {
        // the one before puts back what was before it: first of all
        self.0 = None;
        self.0 = Some(CardGuard::enter(c));
    }
}

static CARD: Card<Cards> = Card::new();

/// The positions the caches hold: `CMF_GLM_CTX`, else `CMF_MAX_SEQ`, 32768 by default.
fn context() -> usize {
    crate::glm_loop::context().next_multiple_of(1024)
}

fn f32b(v: &[f32]) -> Res<Buf> {
    Buf::from_slice(v)
}

fn gw_of(t: &QTensor) -> Res<(Arc<CmfModel>, GraphW<'static>)> {
    use cortiq_core::TensorDtype as D;
    let idx = t.model_idx().ok_or("a weight outside the file")?;
    let model = t.model_arc().ok_or("a weight outside the file")?;
    let dtype = model.tensors.get(idx).ok_or("a weight outside the file")?.dtype;
    if !matches!(dtype, D::Q4TiledP | D::Q2TiledP | D::Q8_2f | D::Q8Row) || t.cols() % 32 != 0 {
        return Err(format!("{} is in {dtype:?}, {} columns", model.tensors[idx].name, t.cols()));
    }
    let kind = if matches!(dtype, D::Q8_2f | D::Q8Row) { 7 } else { 6 };
    Ok((model, GraphW { idx, kind, row_scale: &[], data: &[], prism: crate::gpu::GraphPrismOp::None, affine: false }))
}

fn tiles(c: &Ctx, st: &mut State, t: &QTensor) -> Res<Arc<DevMat>> {
    let (model, gw) = gw_of(t)?;
    hmat(c, st, &model, &gw, t.rows(), t.cols())
}

fn pair(c: &Ctx, st: &mut State, w: &Glu) -> Res<Arc<DevMat>> {
    let ((model, g), (_, u)) = (gw_of(&w[0])?, gw_of(&w[1])?);
    hmat_pair(c, st, &model, &g, &u, w[0].rows(), w[0].cols())
}

fn job(m: &DevMat, kind: i32, lim: f32) -> HyJob {
    HyJob { lim, w: m.w.ptr, aux0: m.aux0(), aux1: m.aux1(), rows: m.rows as i32, kind: m.kind as i32 | kind, ..job_zero() }
}

/// kv_b for the kernels that read it by head: its nibbles as they are, its scales out of their ladders.
fn kvb(t: &QTensor) -> Res<(Buf, Buf)> {
    use cortiq_core::quant::{q4tp_code, q4tp_ladder, q4tp_sections};
    let (model, gw) = gw_of(t)?;
    let e = &model.tensors[gw.idx];
    if e.dtype != cortiq_core::TensorDtype::Q4TiledP {
        return Err(format!("{} is in {:?}, not q4tp", e.name, e.dtype));
    }
    let (rows, groups) = (t.rows(), t.cols() / 32);
    let b = model.entry_bytes(e);
    let (params, codes, stride) = q4tp_sections(rows, t.cols());
    let b = b.get(..codes + rows * stride).ok_or("kv_b is short")?;
    let mut sc = vec![0f32; rows * groups];
    for (r, sc) in sc.chunks_exact_mut(groups).enumerate() {
        let ladder = q4tp_ladder(&b[params..], r);
        for (g, s) in sc.iter_mut().enumerate() {
            *s = ladder[q4tp_code(&b[codes + r * stride..codes + (r + 1) * stride], g)];
        }
    }
    Ok((Buf::from_slice(&b[..params])?, f32b(&sc)?))
}

/// The stack fits the kernels.
fn admits(g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<()> {
    delta::admits(cfg, layers)?;
    let d = cfg.lora + cfg.rope;
    let geom = cfg.dim % 64 == 0
        && (32..=2048).contains(&cfg.lora)
        && cfg.lora.is_power_of_two()
        && d % 64 == 0
        && cfg.nh % HG == 0
        && cfg.q_lora % 32 == 0
        && cfg.nh * cfg.v % 32 == 0
        && cfg.ix_nh <= 32
        && cfg.ix_hd <= 256
        && cfg.rope <= cfg.ix_hd
        && cfg.experts <= 1024
        && cfg.top_k * STEP <= 64
        && cfg.topk % cfg.block == 0
        && cfg.window % KT == 0
        && cfg.dim.div_ceil(256) <= 64;
    if !geom {
        return Err("a geometry outside the kernels'".into());
    }
    for l in layers.iter().chain(g.mtp.iter().map(|m| &m.layer)) {
        if let Ffn::Moe(m) = &l.ffn
            && (m.gate.len() != m.experts.len() * cfg.dim || m.bias.len() != m.experts.len() || m.experts.len() > cfg.experts)
        {
            return Err(format!("a router of {} numbers for {} experts", m.gate.len(), m.experts.len()));
        }
    }
    Ok(())
}

fn funcs(c: &Ctx, cfg: &Cfg, maps: bool) -> Res<Fx> {
    let defs = [("H", cfg.dim), ("NH", cfg.nh), ("NP", cfg.nope), ("RD", cfg.rope), ("VD", cfg.v), ("LR", cfg.lora), ("QL", cfg.q_lora), ("NI", cfg.ix_nh), ("ID", cfg.ix_hd), ("EI", cfg.moe_inter)];
    let defs = defs.iter().chain(&delta::defs(cfg, maps)).map(|(k, v)| format!("-D{k}={v}")).chain(["-std=c++17".to_string()]).collect();
    let m = compile(SRC, defs, c.arch)?;
    // a kernel starts while the one before it ends; `CMF_GLM_PDL=0` turns it off
    if super::super::cc_major() >= 9 && env("CMF_GLM_PDL") != Some(0) {
        super::super::pdl_set(true);
    }
    let f = |n: &str| func(m, &format!("hy_gl_{n}"));
    Ok(Fx {
        norm: f("norm")?,
        out: f("out")?,
        gate: f("gate")?,
        pair: f("pair")?,
        fmv: f("fmv")?,
        lat: f("lat")?,
        iscore: f("iscore")?,
        isel: f("isel")?,
        kvb: f("kvb")?,
        qhalf: f("qhalf")?,
        iq: f("iq")?,
        iband: f("iband")?,
        join: f("join")?,
        half: f("half")?,
        qlat_few: f("qlat_few")?,
        attn: f("attn")?,
        attn_few: f("attn_few")?,
        merge: f("merge")?,
        route: f("route")?,
        gather: f("gather")?,
        duo: if super::super::cc_major() < 8 && env("CMF_GLM_DUO") != Some(0) { Some(([f("duo2")?, f("duo4")?, f("duo_out")?], f("both")?)) } else { None },
        topk: f("topk")?,
        rows: f("rows")?,
        take: f("take")?,
        scaled: f("scaled")?,
        mark: f("mark")?,
        rank: f("rank")?,
        pack: f("pack")?,
        soft: f("soft")?,
        even: f("even")?,
        ladder: f("ladder")?,
        unpack: f("unpack")?,
        unpack2: f("unpack2")?,
        unrung: f("unrung")?,
        sum: f("sum")?,
        add: f("add")?,
        pick: f("pick")?,
        raw: if super::super::cc_major() >= 8 && env("CMF_GLM_RAW") != Some(0) {
            Some(RawFns { few: [[f("raw_1_2")?, f("raw_1_4")?], [f("raw_2_2")?, f("raw_2_4")?]], open: [f("open_2")?, f("open_4")?] })
        } else {
            None
        },
        own: Fd::new(m, cfg)?,
    })
}

/// The buffers the layers' own launches write to.
struct Outs {
    yqa: u64,
    ykv: u64,
    yk: u64,
    ykg: u64,
    yq: u64,
    yiq: u64,
    ya: u64,
    qq: [u64; 2],
}

#[allow(clippy::too_many_arguments)]
fn attn_dev(c: &Ctx, st: &mut State, a: &Attn, cfg: &Cfg, ctx: usize, o: &Outs, kv_vm: Option<&mut Vec<(VmMem, usize)>>, kv_first: usize) -> Res<LatentD> {
    let d = cfg.lora + cfg.rope;
    let mats = [tiles(c, st, &a.qa)?, tiles(c, st, &a.kva)?, tiles(c, st, &a.qb)?, tiles(c, st, &a.o)?];
    let [qa, kva, qb, out] = &mats;
    let heads = match &a.kvb {
        Maps::Joined(t) if t.rows() == cfg.nh * (cfg.nope + cfg.v) && t.cols() == cfg.lora => kvb(t)?,
        Maps::Joined(_) => return Err("the heads' maps outside the geometry".into()),
        Maps::Apart(..) => (delta::maps(a, cfg)?, Buf::new(64)?),
    };
    let hk = cfg.nh * cfg.hd();
    if qa.rows != cfg.q_lora || kva.rows != d || qb.rows != hk || out.rows != cfg.dim || out.cols != cfg.nh * cfg.v || a.gate.as_ref().is_some_and(|g| g.len() != cfg.nh * cfg.dim) {
        return Err("attention matrices outside the geometry".into());
    }
    let sets = [
        mmaset(&[(qa, o.yqa, 0, cfg.q_lora, cfg.q_lora), (kva, o.ykv, 0, d, d)])?,
        mmaset(&[(qb, o.yq, 0, hk, hk)])?,
        mmaset(&[(out, o.ya, 0, cfg.dim, cfg.dim)])?,
    ];
    let ix = match &a.ix {
        Some(i) => {
            let (wq, wk) = (tiles(c, st, &i.wq)?, tiles(c, st, &i.wk)?);
            let nq = cfg.ix_nh * cfg.ix_hd;
            if wq.rows != nq || wk.rows != cfg.ix_hd || i.wp.len() != cfg.ix_nh * cfg.dim {
                return Err("index matrices outside the geometry".into());
            }
            let per = cfg.ix_hd * 2;
            let keys = match kv_vm {
                Some(list) => {
                    let vm = VmMem::sized(ctx * per + 4096, kv_first * per + 4096, c.ordinal, 2 << 20, &[c.ordinal])?;
                    let b = Buf { ptr: vm.ptr(), bytes: ctx * per, owned: false, slab: None };
                    list.push((vm, per));
                    b
                }
                None => Buf::new(ctx * per + 64)?,
            };
            let blocks = match &i.blocks {
                Some(b) => Some(BlockD::new(c, st, b, cfg)?),
                None => None,
            };
            let mut of = vec![(&*wk, o.yk, 0, cfg.ix_hd, cfg.ix_hd)];
            of.extend(blocks.iter().map(|b| (&*b.gate, o.ykg, 0, cfg.ix_hd, cfg.ix_hd)));
            Some(IdxD {
                set_q: mmaset(&[(&wq, o.yiq, 0, nq, nq)])?,
                set_k: mmaset(&of)?,
                wq,
                wk,
                wp: f32b(&i.wp)?,
                kn_w: f32b(&i.kn_w)?,
                kn_b: f32b(&i.kn_b)?,
                keys,
                blocks,
            })
        }
        None => None,
    };
    let ([qa, kva, qb, o], [set_a, set_b, set_o]) = (mats, sets);
    // below sm_80 over 16 warps, as `Fx::duo` sums it: a row's bits do not depend on how many go together
    let set_o = MmaSet { ks16: set_o.ks16 || super::super::cc_major() < 8, ..set_o };
    let gate = a.gate.as_deref().map(f32b).transpose()?;
    Ok(LatentD { qn: f32b(&a.qn)?, kvn: f32b(&a.kvn)?, qa, kva, qb, o, kvb: heads, gate, set_a, set_b, set_o, ix })
}

#[allow(clippy::too_many_arguments)]
fn layer_dev(c: &Ctx, st: &mut State, l: &Layer, cfg: &Cfg, ctx: usize, o: &Outs, desk: &Desk, moes: &mut usize, kv_vm: Option<&mut Vec<(VmMem, usize)>>, kv_first: usize) -> Res<LayerD> {
    let mix = match &l.mix {
        Mix::Latent(a) => MixD::Latent(Box::new(attn_dev(c, st, a, cfg, ctx, o, kv_vm, kv_first)?)),
        Mix::Delta(w) => MixD::Delta(Box::new(delta::delta_dev(c, st, w, cfg, desk.delta.as_ref(), o.ya)?)),
    };
    let ffn = match &l.ffn {
        Ffn::Dense(w) => {
            let (pm, dm) = (pair(c, st, w)?, tiles(c, st, &w[2])?);
            let inter = dm.cols;
            FfnD::Dense(DenseD { set_gu: mmaset_pair(&pm, o.qq[0], o.qq[1], inter)?, set_dn: mmaset(&[(&dm, o.ya, 0, cfg.dim, cfg.dim)])?, pair: pm, down: dm })
        }
        Ffn::Moe(m) => {
            let (pm, dm) = (pair(c, st, &m.shared)?, tiles(c, st, &m.shared[2])?);
            let kd_shared = [kd_of(pm.kind as i32), kd_of(dm.kind as i32)];
            *moes += 1;
            FfnD::Moe(MoeD { at: *moes - 1, e: m.experts.len(), router: f32b(&m.gate)?, bias: f32b(&m.bias)?, pair: pm, down: dm, limit: m.limit, kd: kd_shared, kd_shared })
        }
    };
    Ok(LayerD { in_norm: f32b(&l.in_norm)?, post_norm: f32b(&l.post_norm)?, mix, ffn })
}

fn event() -> Res<cs::CUevent> {
    cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)
}

/// The routed layers of a run, then the draft layer, each with its number among all of them.
fn moes<'a>(layers: &'a [Layer], run: &std::ops::Range<usize>, draft: Option<&'a Layer>) -> Vec<(usize, &'a Moe)> {
    let all = layers.iter().enumerate().map(|(i, l)| (run.contains(&i), l)).chain(draft.map(|l| (true, l)));
    let routed = all.filter_map(|(own, l)| if let Ffn::Moe(m) = &l.ffn { Some((own, m)) } else { None });
    routed.enumerate().filter(|(_, m)| m.0).map(|(i, m)| (i, m.1)).collect()
}

/// The most experts a layer has.
fn most_experts(g: &Globals, layers: &[Layer]) -> usize {
    moes(layers, &(0..layers.len()), g.mtp.as_ref().map(|m| &m.layer)).iter().map(|m| m.1.experts.len()).max().unwrap_or(1)
}

/// How often each expert was chosen (`CMF_GLM_PROFILE`, else `<model>.profile`), as the first warmth of the places.
fn profile(model: &CmfModel, n: usize, each: usize) -> Vec<f32> {
    let path = std::env::var("CMF_GLM_PROFILE").map_or_else(|_| model.path.with_extension("profile"), std::path::PathBuf::from);
    let Some(counts) = crate::nemochonk_host::load_nc_profile(&path, n, each) else { return vec![0.0; n * each] };
    // as warm as after a few half-lives of such picks; the looped layers are asked twice a token and stay twice as warm
    let mean = (counts.iter().flatten().sum::<u64>() as f32 / n as f32).max(1.0);
    counts.iter().flatten().map(|&k| k as f32 / mean * 2000.0).collect()
}

#[allow(clippy::too_many_lines)]
fn build(c: &'static Ctx, st: &mut State, g: &Globals, layers: &[Layer], cfg: &Cfg, own: std::ops::Range<usize>, heat: &[f32]) -> Res<Dev> {
    let t0 = std::time::Instant::now();
    let last = own.end == layers.len();
    // every byte less an expert is places more
    crate::gpu::note_packed_codes();
    let slabs = super::super::SlabScope::enter();
    let hfx = match st.hyb.funcs.values().next() {
        Some(f) => f.clone(),
        None => {
            let f = Arc::new(load_funcs(c, 1, 128)?);
            st.hyb.funcs.insert((1, 128), f.clone());
            f
        }
    };
    let fx = funcs(c, cfg, layers.iter().any(|l| l.latent().is_some_and(|a| matches!(a.kvb, Maps::Apart(..)))))?;
    let f4 = |n: usize| Buf::new(n * 4 + 64);
    let h2 = |n: usize| Buf::new(n * 2 + 64);
    let (dim, nh, v, d, ql, k) = (cfg.dim, cfg.nh, cfg.v, cfg.lora + cfg.rope, cfg.q_lora, cfg.top_k);
    let (ctx, rows) = (context(), span_rows());
    let pool = crate::glm_loop_talks::pool(ctx);
    let spec = last && g.mtp.is_some() && spec_on();
    // rows whose queries are there at once
    let att = rows.min(ATT).max(STEP);
    let nk = STEP * (k + 1);
    let mid = (STEP * cfg.inter).max(nk * cfg.moe_inter);
    let qq = [h2(mid)?, h2(mid)?];
    let ixs = 1 + (cfg.prelude..cfg.prelude + cfg.region).filter(|&l| layers[l].index().is_some()).count();
    let few = Desk::new(cfg, STEP, ctx, ixs, spec)?;
    let outs = Outs { yqa: few.yqa.ptr, ykv: few.ykv.ptr, yk: few.yk.ptr, ykg: few.ykg.as_ref().map_or(0, |b| b.ptr), yq: few.yq.ptr, yiq: few.yiq.ptr, ya: few.ya.ptr, qq: [qq[0].ptr, qq[1].ptr] };

    let mut kv_vm: Vec<(VmMem, usize)> = Vec::new();
    let use_elastic = elastic_on();
    let kv_first = if use_elastic { KV_STEP.min(pool) } else { pool };
    let mut nmoe = 0usize;
    let mut dl = layers
        .iter()
        .enumerate()
        .map(|(i, l)| own.contains(&i).then(|| layer_dev(c, st, l, cfg, pool, &outs, &few, &mut nmoe, use_elastic.then_some(&mut kv_vm), kv_first)).transpose())
        .collect::<Res<Vec<_>>>()?;
    let mut mtp = match g.mtp.as_ref().filter(|_| spec) {
        Some(m) => {
            let eh = tiles(c, st, &m.eh)?;
            let h = few.mh.as_ref().ok_or("no draft layer")?.ptr;
            if eh.rows != dim || eh.cols != 2 * dim {
                return Err("the draft layer's input outside the geometry".into());
            }
            Some(MtpD {
                set_eh: mmaset(&[(&eh, h, 0, dim, dim)])?,
                eh,
                enorm: f32b(&m.enorm)?,
                hnorm: f32b(&m.hnorm)?,
                norm: f32b(&m.norm)?,
                layer: layer_dev(c, st, &m.layer, cfg, pool, &outs, &few, &mut nmoe, use_elastic.then_some(&mut kv_vm), kv_first)?,
                pair: [h2(STEP * 2 * dim)?, h2(STEP * 2 * dim)?],
            })
        }
        None => None,
    };
    let vocab = g.lm_head.rows();
    let logits = f4(if last { STEP * vocab } else { 1 })?;
    let head_set = match last.then(|| tiles(c, st, &g.lm_head)).transpose()? {
        Some(head) => Some(mmaset(&[(&head, logits.ptr, 0, vocab, vocab)])?),
        None => None,
    };
    let mine = cfg.visits.iter().map(|v| own.contains(&v.0) && !delta::is_delta(&layers[v.0])).chain(mtp.iter().map(|_| true));
    let banks = mine
        .map(|here| {
            if !here {
                Ok(Buf { ptr: 0, bytes: 0, owned: false, slab: None })
            } else if use_elastic {
                let per = d * 2;
                let vm = VmMem::sized(pool * per + 4096, kv_first * per + 4096, c.ordinal, 2 << 20, &[c.ordinal])?;
                let b = Buf { ptr: vm.ptr(), bytes: pool * per, owned: false, slab: None };
                kv_vm.push((vm, per));
                Ok(b)
            } else {
                h2(pool * d)
            }
        })
        .collect::<Res<Vec<_>>>()?;

    // the experts: their numbers in the file, how they lie on the card
    let each = most_experts(g, layers);
    let list = moes(layers, &own, g.mtp.as_ref().filter(|_| spec).map(|m| &m.layer));
    let heat: Vec<f32> = list.iter().flat_map(|m| heat[m.0 * each..(m.0 + 1) * each].iter().copied()).collect();
    let (mut ids, mut shapes) = (Vec::with_capacity(nmoe * each), Vec::with_capacity(nmoe * each));
    for (_, m) in list {
        for e in 0..each {
            match m.experts.get(e) {
                Some(w) => {
                    let i = [0, 1, 2].map(|j| w[j].model_idx().unwrap_or(usize::MAX));
                    if w[0].rows() != cfg.moe_inter || i.contains(&usize::MAX) {
                        return Err("an expert outside the file or the geometry".into());
                    }
                    ids.push(i);
                    shapes.push(Shape::of(&g.model, i, cfg.moe_inter, dim)?.bound(m.limit));
                }
                None => {
                    ids.push([usize::MAX; 3]);
                    shapes.push(*shapes.last().ok_or("a layer without experts")?);
                }
            }
        }
    }
    // a card may have none: its layers are dense
    let slot = shapes.iter().map(Shape::bytes).max().unwrap_or(256);
    // one codec a launch when all of a layer's experts have it
    for f in dl.iter_mut().flatten().chain(mtp.iter_mut().map(|m| &mut m.layer)) {
        if let FfnD::Moe(m) = &mut f.ffn {
            let s = &shapes[m.at * each..m.at * each + m.e];
            m.kd = [0, 1].map(|i| s[0].kds()[i].filter(|_| s.iter().all(|x| x.kds()[i] == s[0].kds()[i])));
        }
    }
    let hj = std::mem::size_of::<HyJob>();
    let table = nmoe * (each + 1);
    let (mut gu_t, mut dn_t) = (vec![job_zero(); table], vec![job_zero(); table]);
    for f in dl.iter().flatten().chain(mtp.iter().map(|m| &m.layer)) {
        if let FfnD::Moe(m) = &f.ffn {
            (gu_t[m.at * (each + 1) + m.e], dn_t[m.at * (each + 1) + m.e]) = (job(&m.pair, 0x100, m.limit), job(&m.down, 0, 0.0));
        }
    }
    let (gu_t, dn_t) = (Buf::from_slice(&gu_t)?, Buf::from_slice(&dn_t)?);
    let want = ids.iter().filter(|i| i[0] != usize::MAX).count();

    let big = if rows > STEP {
        let widest = dl.iter().flatten().flat_map(LayerD::mats).map(|m| m.rows * m.cols * 2).max().ok_or("a card without layers")?;
        let wd = widest.min(128 << 20);
        let inter = cfg.inter.max(cfg.moe_inter);
        let most_all = env("CMF_GLM_DENSE").unwrap_or(DENSE).min(ALLK);
        let room_all = (env("CMF_GLM_SCORES_MB").unwrap_or(SCORES) << 20).max(4 * nh * (ALLK + 2 * cfg.window));
        let (words_all, sets_all) = (ctx.div_ceil(32), att.div_ceil(TOGETHER));
        let alloc_big_bufs = |bp: &mut BufPool| -> Res<_> {
            let up_dummy = HostArena::new(16)?;
            let desk = Desk::new_in(cfg, rows, ctx, ixs, mtp.is_some(), bp, up_dummy)?;
            let x16 = bp.alloc(rows * dim * 2 + 64)?;
            let q16 = bp.alloc(rows * ql * 2 + 64)?;
            let o16 = bp.alloc((att * nh * v).max(rows.min(delta::TOGETHER) * delta::said(cfg)) * 2 + 64)?;
            let wd_b = bp.alloc(wd + 64)?;
            let yp = bp.alloc(att * 2 * inter * 4 + 64)?;
            let xh = bp.alloc(att * inter * 2 + 64)?;
            let kit = Kit::new_in(cfg, LOT, each + LOT / JOB + 2, bp)?;
            let logits = bp.alloc(rows * each * 4 + 64)?;
            let pidx = bp.alloc(rows * k * 4 + 64)?;
            let pwt = bp.alloc(rows * k * 4 + 64)?;
            let many = bp.alloc((rows * k * 2 + LOT + 1) * 4 + 64)?;
            let pair16 = if mtp.is_some() { Some(bp.alloc(ATT * 2 * dim * 2 + 64)?) } else { None };
            let all = if most_all == 0 {
                None
            } else {
                Some(All {
                    most: most_all,
                    s: bp.alloc(room_all)?,
                    qh: bp.alloc(att * nh * (cfg.lora + cfg.rope) * 2 + 64)?,
                    y: bp.alloc(att * nh * cfg.lora * 4 + 64)?,
                    inv: bp.alloc(att * nh * 4 + 64)?,
                    bits: bp.alloc(sets_all * words_all * 4 + 64)?,
                    rank: bp.alloc(sets_all * (words_all + 1) * 4 + 64)?,
                    words: words_all,
                    keys: bp.alloc(ctx.min(ALLK) * (cfg.lora + cfg.rope) * 2 + 64)?,
                })
            };
            let kvb = bp.alloc(nh * (cfg.nope + v) * cfg.lora * 2 + 64)?;
            let mix = bp.alloc(att * nh * cfg.lora.max(cfg.nope) * 2 + 64)?;
            let iq = bp.alloc(att * cfg.ix_nh * cfg.ix_hd * 2 + 64)?;
            let prod = bp.alloc(rows.min(PART) * cfg.ix_nh * BAND.min(ctx.next_multiple_of(IT)) * 4 + 64)?;
            Ok((desk, x16, q16, o16, wd_b, yp, xh, kit, logits, pidx, pwt, many, pair16, all, kvb, mix, iq, prod))
        };
        let (big_vm, mapped, (mut desk, x16, q16, o16, wd_b, yp, xh, kit, logits, pidx, pwt, many, pair16, all, kvb, mix, iq, prod)) = if use_elastic {
            let mut cnt = BufPool::Count(0);
            let _ = alloc_big_bufs(&mut cnt)?;
            let BufPool::Count(total) = cnt else { unreachable!() };
            // the cards the stack may lie on (`cards`): `--gpus N` takes more than `CMF_CUDA_DEVICES` lists
            let (peers, _) = super::super::spread_ords();
            let vm = VmMem::sized(total, 0, c.ordinal, 32 << 20, &peers)?;
            let mut sl = BufPool::Slice { base: vm.ptr(), off: 0 };
            let bufs = alloc_big_bufs(&mut sl)?;
            (Some(vm), false, bufs)
        } else {
            let mut dir = BufPool::Direct;
            let bufs = alloc_big_bufs(&mut dir)?;
            (None, true, bufs)
        };
        desk.up = HostArena::new(Desk::up_bytes(cfg, rows))?;
        if mapped {
            let count: Vec<u8> = (0..=LOT as i32).flat_map(i32::to_le_bytes).collect();
            unsafe { put_async(many.ptr + (rows * k * 8) as u64, &count, c.stream)? };
        }
        Some(Big {
            desk,
            x16,
            q16,
            o16,
            wd: wd_b,
            wd_elems: wd / 2,
            yp,
            xh,
            kit,
            logits,
            pidx,
            pwt,
            many,
            pair16,
            ask: HostArena::new(HOSTED * (dim + 1) * 4)?,
            answer: {
                // behind the rows their weights, all 1
                let a = HostArena::new(HOSTED * (dim + 1) * 4)?;
                a.host_mut(HOSTED * dim * 4, HOSTED * 4).ok_or("no room for the host's rows")?.chunks_exact_mut(4).for_each(|w| w.copy_from_slice(&1f32.to_le_bytes()));
                a
            },
            asked: event()?,
            all,
            kvb,
            mix,
            iq,
            prod,
            vm: big_vm,
            mapped,
        })
    } else {
        None
    };
    let counter = Buf::new(64)?;
    unsafe { cu::memset_d8_async(counter.ptr, 0, 64, c.stream).map_err(derr)? };
    let two = |n: usize| -> Res<[Buf; 2]> { Ok([h2(n)?, h2(n)?]) };
    let (p, q, po, xg) = (two(STEP * dim)?, two(STEP * ql)?, two(STEP * (nh * v).max(delta::said(cfg)))?, two(nk * dim)?);
    let xf = fx.duo.map(|_| Buf::new((nk * dim).max(4 * nh * v) * 4)).transpose()?;
    let (ys, logits_e, pwt, pos, src) = (f4(nk * dim)?, f4(STEP * each)?, f4(nk)?, f4(nk)?, f4(nk)?);
    let (gu_a, dn_a) = (Buf::new((nk + 1) * hj)?, Buf::new((nk + 1) * hj)?);
    let picked = Buf::new(STEP * 8)?;
    let norm = f32b(&g.norm)?;
    let gates = g.gates.iter().map(|(w, b)| Ok((f32b(w)?, *b))).collect::<Res<Vec<_>>>()?;
    c.sync()?;
    drop(slabs);

    // the places take what is left; under elastic VmMem the tail covers `Big` + KV growth so decode keeps them as expert slots
    let spare = env("CMF_HYB_RESERVE_MB").map_or(1 << 30, |mb| mb << 20);
    let few_kit = |c: &Cfg| Kit::new(c, STEP * k, STEP * k);
    let free = super::super::card_free().saturating_sub(spare);
    // the bus goes on through a layer's attention while there are places for the next one's experts
    let passing = env("CMF_GLM_GUESTS").unwrap_or((free / slot / 64).clamp(GUESTS, 4 * GUESTS)).clamp(GROUP, 512);
    let cap = env("CMF_GLM_SLOTS").unwrap_or(usize::MAX);
    let mut n = (free / slot).min(want).min(cap);
    if n < want {
        // with what the experts in passing lie on, and what they are staged on
        n = (free.saturating_sub((passing + STAGES) * slot + (64 << 20)) / slot).min(cap);
    }
    let big_need = big.as_ref().map_or(0, Big::lacks);
    let kv_extra: usize = kv_vm.iter().map(|(vm, per)| vm.lacks(pool * *per + 4096)).sum();
    let tail_want = if use_elastic && n < want { (big_need + kv_extra).next_multiple_of(32 << 20).min(n * slot) } else { 0 };
    let (tail_vm, tail_slots) = if tail_want > 0 {
        match VmMem::sized(tail_want, tail_want, c.ordinal, 32 << 20, &[c.ordinal]) {
            Ok(vm) => {
                let ts = vm.mapped() / slot;
                (Some(vm), ts)
            }
            Err(e) => {
                tracing::warn!("glm_loop on CUDA: elastic tail of {} MB refused ({e})", tail_want >> 20);
                (None, 0)
            }
        }
    } else {
        (None, 0)
    };
    // several blocks: the driver gives no single one of most of the card
    let mut mem = Vec::new();
    let mut left = n.saturating_sub(tail_slots);
    while left > 0 {
        let m = left.min(((8usize << 30) / slot).max(1));
        match Buf::direct(m * slot) {
            Ok(b) => mem.push(b),
            Err(e) => {
                tracing::warn!("glm_loop on CUDA: places for {left} more experts refused ({e})");
                break;
            }
        }
        left -= m;
    }
    let reserve = spare.min(super::super::card_free());
    let packers = Packers { hfx: hfx.clone(), ladder: fx.ladder, unpack: fx.unpack, unpack2: fx.unpack2, unrung: fx.unrung };
    let mut places = Places::new(each, ids, shapes, heat, mem, tail_vm, slot, (gu_t.ptr, dn_t.ptr));
    places.fill(c, &packers, &g.model)?;
    // before anything else is on it
    places.try_bus(c, &packers)?;
    let through = if places.all() {
        None
    } else {
        let shape = places.shapes.iter().max_by_key(|s| s.bytes()).ok_or("no experts")?;
        Some(Passing { ring: Ring::new(shape, slot, passing)?, fx: packers, few: few_kit(cfg)? })
    };
    let nvis = cfg.visits.len() + 1;
    let told = HostArena::new(nvis * TOLD)?;
    told.host_mut(0, nvis * TOLD).ok_or("no room for the picks")?.fill(0);
    let dev = Dev {
        c,
        gone: event()?,
        places,
        fx,
        hfx,
        layers: dl,
        indexed: layers.iter().map(|l| l.index().is_some()).collect(),
        deltas: layers.iter().map(delta::is_delta).collect(),
        mtp,
        norm,
        gates,
        head_set,
        vocab,
        ctx,
        rows,
        banks,
        kv_vm,
        kv_mapped: kv_first,
        reserve,
        few,
        p,
        q,
        po,
        xg,
        xf,
        qq,
        ys,
        logits_e,
        pwt,
        pos,
        src,
        gu_a,
        dn_a,
        gu_t,
        dn_t,
        counter,
        logits,
        picked,
        big,
        passing: std::cell::RefCell::new(through),
        hint: std::cell::RefCell::new(None),
        hx: HostArena::new(STEP * dim * 4)?,
        extra: HostArena::new(STEP * dim * 4)?,
        told,
        out: HostArena::new(STEP * vocab * 4)?,
        seq: 0,
    };
    tracing::debug!(
        "glm_loop on CUDA: card {} banks {:.0} MB, big {:.0} MB (ctx {ctx}, rows {rows}, pool {pool}, ixs {ixs})",
        c.ordinal,
        dev.banks.iter().map(|b| b.bytes).sum::<usize>() as f64 / 1e6,
        dev.big.as_ref().map_or(0usize, |b| b.x16.bytes + b.q16.bytes + b.o16.bytes + b.wd.bytes + b.yp.bytes + b.xh.bytes + b.logits.bytes + b.pidx.bytes + b.pwt.bytes + b.many.bytes + b.kvb.bytes + b.mix.bytes + b.iq.bytes + b.prod.bytes + b.desk.h.bytes + b.desk.start.bytes + b.desk.x.bytes + b.desk.ya.bytes + b.desk.yqa.bytes + b.desk.ykv.bytes + b.desk.yk.bytes + b.desk.yq.bytes + b.desk.yiq.bytes + b.desk.yw.bytes + b.desk.ql.bytes + b.desk.score.bytes + b.desk.part.bytes + b.desk.picks.iter().map(|p| p.bytes).sum::<usize>() + b.all.as_ref().map_or(0, |a| a.s.bytes + a.qh.bytes + a.y.bytes + a.keys.bytes)) as f64 / 1e6
    );
    tracing::info!(
        "glm_loop on CUDA: card {}: layers {} to {}, {} of their {want} experts there ({:.1} MB each) and room for {passing} in passing, in {:.0} s",
        c.ordinal,
        own.start,
        own.end - 1,
        dev.places.slots().min(want),
        slot as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
    Ok(dev)
}

/// The cards the stack lies on: as many of `CMF_CUDA_DEVICES` as its weights need (`CMF_CUDA_SPREAD=all`: all of them). A server's
/// thread keeps to the first card; the stack is one for all of them.
fn cards(model: &CmfModel, layers: usize) -> Res<Vec<&'static Ctx>> {
    let first = super::super::ctx().ok_or("no card")?;
    let (list, forced) = super::super::spread_ords();
    let n = match forced {
        true => list.len(),
        false => super::super::spread_cards(model, first, list.len()),
    };
    if n.min(layers) < 2 {
        return Ok(vec![first]);
    }
    list[..n.min(layers)].iter().map(|&o| super::super::ctx_at(o)).collect()
}

/// Bytes a layer takes beside its experts: its weights and its caches.
fn dense_bytes(l: &Layer, visits: usize, cfg: &Cfg, pool: usize) -> usize {
    let (mut w, mut keys, mut more) = (Vec::new(), 0, 0);
    match &l.mix {
        Mix::Latent(a) => {
            w.extend([&a.qa, &a.kva, &a.qb, &a.o]);
            match &a.kvb {
                Maps::Joined(t) => w.push(t),
                Maps::Apart(..) => more = cfg.nh * (cfg.nope + cfg.v) * cfg.lora * 2,
            }
            keys = visits * (cfg.lora + cfg.rope);
            if let Some(i) = &a.ix {
                w.extend([&i.wq, &i.wk]);
                w.extend(i.blocks.iter().map(|b| &b.gate));
                keys += cfg.ix_hd;
            }
        }
        Mix::Delta(k) => {
            w.extend(delta::mats_of(k));
            more = delta::states(cfg);
        }
    }
    match &l.ffn {
        Ffn::Dense(m) => w.extend(m),
        Ffn::Moe(m) => w.extend(&m.shared),
    }
    // the tiles are a little larger than the file's planes
    w.iter().filter_map(|t| Some(t.model_arc()?.tensors.get(t.model_idx()?)?.nbytes as usize)).sum::<usize>() * 11 / 10 + pool * keys * 2 + more
}

/// What a card with `free` bytes keeps for everything that is not a layer's.
const FIXED: usize = 3 << 30;

/// Where the layers are cut for cards with `free` bytes each: so that the experts asked for most often find a place on their
/// card (`heat`, by layer with experts; the looped layers are asked twice). `CMF_CUDA_SPLIT` names the cuts itself.
fn cuts(g: &Globals, layers: &[Layer], cfg: &Cfg, heat: &[f32], each: usize, free: &[usize]) -> Res<Vec<usize>> {
    let (nl, n) = (layers.len(), free.len());
    if n == 1 {
        return Ok(vec![0, nl]);
    }
    if std::env::var_os("CMF_CUDA_SPLIT").is_some() || heat.iter().all(|&h| h == 0.0) {
        return Ok(super::super::layer_cut(nl, n));
    }
    let pool = crate::glm_loop_talks::pool(context());
    let el = elastic_on();
    let kv_pos = if el { KV_STEP.min(pool) } else { pool };
    let fixed = if el { 1 << 30 } else { FIXED };
    let slot = {
        let m = moes(layers, &(0..nl), None);
        let w = m.first().and_then(|m| m.1.experts.first()).ok_or("no experts")?;
        Shape::of(&g.model, [0, 1, 2].map(|j| w[j].model_idx().unwrap_or(usize::MAX)), cfg.moe_inter, cfg.dim)?.bytes()
    };
    let visits = |l: usize| cfg.visits.iter().filter(|v| v.0 == l).count();
    let draft = g.mtp.as_ref().filter(|_| spec_on()).map(|m| &m.layer);
    let mut bytes: Vec<usize> = layers.iter().enumerate().map(|(i, l)| dense_bytes(l, visits(i), cfg, kv_pos)).collect();
    // with the last layer go the head and the draft layer
    bytes[nl - 1] += g.lm_head.rows() * g.lm_head.cols() + draft.map_or(0, |l| dense_bytes(l, 1, cfg, kv_pos));
    let mut numbers = moes(layers, &(0..nl), None).into_iter().map(|m| m.0);
    let mut of: Vec<Vec<usize>> = layers.iter().map(|l| if matches!(l.ffn, Ffn::Moe(_)) { numbers.next().into_iter().collect() } else { Vec::new() }).collect();
    if draft.is_some_and(|l| matches!(l.ffn, Ffn::Moe(_))) {
        let k = of.iter().flatten().count();
        of[nl - 1].push(k);
    }
    Ok(best_cuts(&bytes, &of.iter().map(|m| m.iter().flat_map(|&k| heat[k * each..(k + 1) * each].iter().copied()).collect()).collect::<Vec<Vec<f32>>>(), slot, free, fixed))
}

/// The bounds of the runs of layers, one for each of `free`, whose warmest experts that fit are warmest in sum.
fn best_cuts(bytes: &[usize], heat: &[Vec<f32>], slot: usize, free: &[usize], fixed: usize) -> Vec<usize> {
    let (nl, n) = (bytes.len(), free.len());
    let warm = |from: usize, to: usize, free: usize| -> f64 {
        let room = free.saturating_sub(fixed + bytes[from..to].iter().sum::<usize>()) / slot;
        let mut v: Vec<f32> = heat[from..to].iter().flatten().copied().collect();
        if room < v.len() {
            if room == 0 {
                return 0.0;
            }
            v.select_nth_unstable_by(room - 1, |a, b| b.total_cmp(a));
            v.truncate(room);
        }
        v.iter().map(|&h| f64::from(h)).sum()
    };
    // the best sum of the first cards over the first layers, and where the last of these cards begins
    let mut best = vec![vec![(f64::NEG_INFINITY, 0usize); nl + 1]; n + 1];
    best[0][0].0 = 0.0;
    for k in 1..=n {
        for to in k..=nl - (n - k) {
            for from in k - 1..to {
                let before = best[k - 1][from].0;
                if before > f64::NEG_INFINITY {
                    let sum = before + warm(from, to, free[k - 1]);
                    if sum > best[k][to].0 {
                        best[k][to] = (sum, from);
                    }
                }
            }
        }
    }
    let mut out = vec![nl];
    for k in (1..=n).rev() {
        out.push(best[k][out[out.len() - 1]].1);
    }
    out.reverse();
    out
}

/// With experts on the disk: what is left of the warmth the profile gives, some thirty tokens of picks. The text itself says
/// better whom it will ask for: over 200 tokens after a prompt 1.5 GB a token are read instead of 2.0 (two texts of 3,000 tokens).
const WARM: f32 = 1.0 / 6.0;
/// What a prompt's row counts there, against a token of the answer; and where the memory holds them all.
const PROMPT_USE: [f32; 2] = [0.3, 0.1];

/// The routers of all cards choose among the experts [`Keep`] says from now on: the others' bias is lower by
/// `CMF_GLM_KEEP_COST` hundredths of a score (from 100 on out of reach), so that one a router wants by that much more than the next
/// still comes from the disk. On six texts of 256 tokens of code, CAD and Russian with 60 % of the experts of `glm54-q4tp.cmf` the
/// perplexity was 10.02 without any of the others, 8.23 at 30, 7.95 at 15, 7.86 at 5 and 7.56 with all; read were 0, 5, 13, 37
/// experts a row. With [`Keep::Card`] the others are in memory and cost less: 10 there. `glm54-code-q2tp.cmf` on a 96 GB card then
/// answers questions about code at 38 tok/s for 28, and the perplexity of 8 texts of 512 tokens of code is 4.59 for 4.57.
fn keep_to(devs: &mut [Dev], g: &Globals, layers: &[Layer], cfg: &Cfg, keep: Keep) -> Res<()> {
    let (keep, cost) = match keep {
        Keep::Card => (Keep::Most(devs.iter().map(|d| d.places.slots().min(d.places.count())).sum()), 0.1),
        k => (k, 0.3),
    };
    let heat: Vec<f32> = devs.iter().flat_map(|d| (0..d.places.ids.len()).map(|e| d.places.heat_of(e))).collect();
    let mut home: Vec<bool> = devs.iter().flat_map(|d| d.places.permanent_placed()).collect();
    if let Some(kept) = crate::expert_shelf::of(g.model.uid()) {
        home.iter_mut().zip(kept.shelf.holds()).for_each(|(h, s)| *h |= s);
    } else if keep == Keep::Fit {
        // the memory holds them all
        return Ok(());
    }
    let each = devs.first().map_or(1, |d| d.places.each);
    let stays = stay(keep, &heat, &home, each, cfg.top_k)?;
    if keep == Keep::Fit
        && let Some(kept) = crate::expert_shelf::of(g.model.uid())
    {
        kept.shelf.protect(&stays);
    }
    let cost = env("CMF_GLM_KEEP_COST").map_or(cost, |c| if c < 100 { c as f32 / 100.0 } else { 1e9 });
    let mut first = 0;
    for d in devs.iter() {
        let _on = CardGuard::enter(d.c);
        let of = d.layers.iter().zip(layers).filter_map(|(l, host)| Some((l.as_ref()?, host))).chain(d.mtp.iter().map(|m| &m.layer).zip(g.mtp.iter().map(|m| &m.layer)));
        for (l, host) in of {
            let (FfnD::Moe(m), Ffn::Moe(h)) = (&l.ffn, &host.ffn) else { continue };
            let at = first + m.at * each;
            let bias: Vec<u8> = h.bias.iter().enumerate().flat_map(|(e, &b)| if stays[at + e] { b } else { b - cost }.to_le_bytes()).collect();
            // SAFETY: as long as the buffer, and there until the card has them.
            unsafe { put_async(m.bias.ptr, &bias, d.c.stream)? };
            d.c.sync()?;
        }
        first += d.places.ids.len();
    }
    let a_layer = || stays.chunks(each).map(|l| l.iter().filter(|&&s| s).count());
    let (warm, all) = heat.iter().zip(&stays).fold((0.0f64, 0.0f64), |n, (&h, &s)| (n.0 + if s { f64::from(h) } else { 0.0 }, n.1 + f64::from(h)));
    tracing::info!(
        "glm_loop on CUDA: the routers choose among {} of {} experts, {} to {} a layer, who had {:.1} % of the profile's picks (CMF_GLM_KEEP)",
        stays.iter().filter(|&&s| s).count(),
        stays.len(),
        a_layer().min().unwrap_or(0),
        a_layer().max().unwrap_or(0),
        100.0 * warm / all.max(1e-30)
    );
    Ok(())
}

/// The memory cannot hold all the experts the cards do not: a shelf of `budget` bytes for the warmest of these `need` bytes, and
/// the disk behind it.
fn on_shelf(model: &Arc<CmfModel>, devs: &mut [Dev], budget: u64, need: u64) -> Res<()> {
    let ids: Vec<[usize; 3]> = devs.iter().flat_map(|d| d.places.ids.iter().copied()).collect();
    devs.iter_mut().for_each(|d| d.places.cool(env("CMF_GLM_WARM").map_or(WARM, |p| p as f32 / 100.0)));
    let heat = devs.iter().flat_map(|d| (0..d.places.ids.len()).map(|k| d.places.heat_of(k))).collect();
    let on_card = devs.iter().flat_map(|d| d.places.permanent_placed()).collect();
    let spare = if matches!(Keep::asked()?, Some(Keep::Fit)) { FREE } else { 0 };
    let Some(kept) = crate::expert_shelf::set_up(model, &ids, heat, on_card, budget, spare) else {
        tracing::warn!("glm_loop on CUDA: no room for a shelf of experts, the page cache serves");
        return Ok(());
    };
    let mut first = 0;
    for d in devs {
        d.places.beside(kept.shelf.clone(), first);
        first += d.places.ids.len();
    }
    tracing::info!(
        "glm_loop on CUDA: the cards leave {:.0} GB of experts to the memory, which keeps {} of them ({:.0} GB); the others come from the disk",
        need as f64 / 1e9,
        kept.shelf.places(),
        kept.shelf.bytes() as f64 / 1e9
    );
    if Keep::asked()?.is_none() {
        tracing::info!(
            "glm_loop on CUDA: new subjects wait for the disk; with CMF_GLM_KEEP=fit the routers choose among the experts on the cards and in memory"
        );
    }
    Ok(())
}

fn build_all(g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<Cards> {
    let t0 = std::time::Instant::now();
    admits(g, layers, cfg)?;
    let on = cards(&g.model, layers.len())?;
    let each = most_experts(g, layers);
    let heat = profile(&g.model, moes(layers, &(0..layers.len()), g.mtp.as_ref().map(|m| &m.layer)).len(), each);
    let free = on.iter().map(|&c| super::super::on_card(c, super::super::card_free)).collect::<Vec<_>>();
    let cut = cuts(g, layers, cfg, &heat, each, &free)?;
    let mut devs = Vec::new();
    for (&c, run) in on.iter().zip(cut.windows(2)) {
        let _on = CardGuard::enter(c);
        devs.push(build(c, &mut c.st.lock().unwrap(), g, layers, cfg, run[0]..run[1], &heat)?);
    }
    for (i, a) in on.iter().enumerate() {
        for b in &on[..i] {
            if !a.peer_with(b) {
                tracing::info!("glm_loop on CUDA: cards {} and {} reach each other through the host's memory only", b.ordinal, a.ordinal);
            }
        }
    }
    // what has no place on its card goes into the host's memory, the warmest first, then what may leave its card first
    let (mut away, mut spare) = (Vec::new(), Vec::new());
    for p in devs.iter().map(|d| &d.places) {
        let ranked = p.ranked();
        let (here, gone) = ranked.split_at(p.slots().min(ranked.len()));
        away.extend(gone.iter().map(|&k| (p.heat_of(k), p.ids[k])));
        spare.extend(here.iter().map(|&k| (p.heat_of(k), p.ids[k])));
    }
    if !away.is_empty() {
        away.sort_by(|a, b| b.0.total_cmp(&a.0));
        spare.sort_by(|a, b| a.0.total_cmp(&b.0));
        let flat = |v: &[(f32, [usize; 3])]| v.iter().flat_map(|x| x.1).collect::<Vec<_>>();
        let need = flat(&away).iter().filter_map(|&i| g.model.tensors.get(i)).map(|t| t.nbytes).sum::<u64>();
        match crate::nemochonk_host::shelf_budget(need) {
            Some(budget) => on_shelf(&g.model, &mut devs, budget, need)?,
            None => crate::nemochonk_host::hold_tensors(&g.model, &flat(&away), &flat(&spare), true),
        }
        if let Some(keep) = Keep::asked()? {
            keep_to(&mut devs, g, layers, cfg, keep)?;
        }
        super::nemochonk::pin_held(&g.model);
        for d in &mut devs {
            let _on = CardGuard::enter(d.c);
            if !d.places.all() {
                let hint = Hint::new(d, layers, cfg)?;
                d.hint.replace(hint);
            }
            d.places.start(&g.model)?;
        }
    }
    let (ctx, talks) = (context(), crate::glm_loop_talks::talks());
    let pool = crate::glm_loop_talks::pool(ctx);
    let last = devs.last().ok_or("no card")?;
    let hid = || -> Res<Option<Buf>> {
        let _on = CardGuard::enter(last.c);
        last.mtp.as_ref().map(|_| Buf::new(STEP * cfg.dim * 4 + 64)).transpose()
    };
    let kept = (0..delta::seats(cfg)).map(|_| Ok(Talk { hid: hid()?, hid_at: None, read: None })).collect::<Res<Vec<_>>>()?;
    let (here, want) = devs.iter().fold((0, 0), |n, d| (n.0 + d.places.slots().min(d.places.count()), n.1 + d.places.count()));
    tracing::info!(
        "glm_loop on CUDA: {here} of {want} experts on {} card{}, {talks} conversations at once, {ctx} positions each and {pool} together, prompts by {} rows, drafts {}, ready in {:.0} s",
        devs.len(),
        if devs.len() == 1 { "" } else { "s" },
        last.rows,
        if last.mtp.is_some() { "on" } else { "off" },
        t0.elapsed().as_secs_f64()
    );
    let of = cfg.visits.iter().map(|v| cut[1..].iter().filter(|&&end| end <= v.0).count()).collect();
    Ok(Cards { devs, of, seats: Seats::new(delta::seats(cfg), pool, ctx), talks: kept, stands: Stands::new(cfg), reading: Vec::new(), kv_cap: pool })
}

/// `CMF_GLM_SPEC=0` or `CMF_MTP=0`: the draft layer stays off the card.
pub(crate) fn spec_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_GLM_SPEC").as_deref() != Ok("0") && std::env::var("CMF_MTP").as_deref() != Ok("0"))
}

/// Tiles a decode row's expert launches sum over: 16 warps from Turing on.
fn k16() -> usize {
    (super::super::cc_major() >= 7) as usize
}

/// Where a pass's rows are: the stream they add to, their places and angles; the position behind the last of all.
#[derive(Clone, Copy)]
struct Pass {
    h: u64,
    cr: u64,
    cs: u64,
    /// `sr` and `sg` of `glm_loop.cu` (0: this model asks for neither), the conversations of the pass; one of them completes a block.
    sr: u64,
    sg: u64,
    segs: usize,
    whole: bool,
    end: usize,
    n: usize,
}

/// The rows of one conversation in a pass.
#[derive(Clone, Copy)]
struct Part {
    seat: usize,
    base: usize,
    pos0: usize,
    n: usize,
    /// Which of the conversation's kept hidden rows is of the position before; None: it is not there.
    before: Option<usize>,
    /// The draft layer has read the first row's token already, when it drafted from it.
    read: bool,
}

/// A layer asked for on a card that does not have it.
const ELSEWHERE: &str = "a layer of another card";

/// The banks and picks a visit reads.
#[derive(Clone, Copy)]
struct Reads {
    own: u64,
    /// The first cycle's bank, for a later cycle's visit.
    first: Option<u64>,
    picks: u64,
    /// The visit makes the picks with its layer's index.
    choose: bool,
}

/// What the row's next stage takes: its norm's weights.
type Next<'a> = Option<&'a Buf>;

impl Dev {
    fn px(&self, dim: usize) -> Planes {
        Planes { p0: self.p[0].ptr, p1: self.p[1].ptr, p2: self.p[1].ptr, stride: dim }
    }

    fn table(&self, m: &MoeD) -> u64 {
        (m.at * (self.places.each + 1) * std::mem::size_of::<HyJob>()) as u64
    }
}

/// Rows `r0 .. r0 + n` of a pass in pieces of one conversation, `most` rows at most: (the first row after `r0`, how many, where
/// their caches begin, the position behind the last one).
fn pieces(parts: &[Part], r0: usize, n: usize, most: usize) -> Vec<(usize, usize, usize, usize)> {
    let (mut out, mut from) = (Vec::new(), 0);
    for p in parts {
        let (mut r, to) = (from.max(r0), (from + p.n).min(r0 + n));
        while r < to {
            let k = most.min(to - r);
            out.push((r - r0, k, p.base, p.pos0 + r + k - from));
            r += k;
        }
        from += p.n;
    }
    out
}

/// Tiles of keys the rows up to position `end` (exclusive) read: of the picked bank, of all.
fn tiles_of(cfg: &Cfg, end: usize, first: bool) -> (i32, i32) {
    let wt = end.min(cfg.reads()).div_ceil(KT);
    (wt as i32, (wt + if first { cfg.window.div_ceil(KT) } else { 0 }) as i32)
}

/// h += y (none: as it is), then its norm into x, the planes, f16 rows and the host's memory (0: not there).
#[allow(clippy::too_many_arguments)]
unsafe fn norm(c: &Ctx, d: &Dev, cfg: &Cfg, h: u64, y: u64, w: Next, x: u64, p: [u64; 2], x16: u64, hx: u64, n: usize) -> Res<()> {
    let (nw, eps) = (w.map_or(0, |b| b.ptr), cfg.eps as f32);
    unsafe { c.launch(d.fx.norm, (n as u32, 1), RT, 0, kargs!(h, y, nw, eps, x, p[0], p[1], x16, hx)) }
}

/// The attention of a few rows, from their planes `p`; what it adds to the stream is left in `ya`.
unsafe fn attend(c: &Ctx, d: &Dev, cfg: &Cfg, l: &LayerD, at: &Pass, r: &Reads) -> Res<()> {
    let l = match &l.mix {
        MixD::Latent(l) => l,
        MixD::Delta(l) => return unsafe { delta::delta(c, d, cfg, l, at) },
    };
    let (f, fx, n, o) = (&d.fx, &d.hfx, at.n, &d.few);
    let (dim, nu, end) = (cfg.dim, n as u32, at.end);
    let px = d.px(dim);
    let ix = l.ix.as_ref().filter(|_| r.choose);
    let choose = ix.filter(|_| end > cfg.reads());
    let (eps, zero, nul, most) = (cfg.eps as f32, 0i32, 0u64, (cfg.topk / cfg.block) as i32);
    unsafe {
        l.set_a.run(c, fx, &px, dim, n)?;
        let (mut yk, mut iw, mut ib, mut keys) = (0, 0, 0, 0);
        if let Some(i) = ix {
            i.set_k.run(c, fx, &px, dim, n)?;
            if i.blocks.is_none() {
                (yk, iw, ib, keys) = (o.yk.ptr, i.kn_w.ptr, i.kn_b.ptr, i.keys.ptr);
            }
        }
        let blocks = 2 + u32::from(yk != 0);
        c.launch(f.lat, (blocks, nu), RT, 0, kargs!(o.yqa.ptr, l.qn.ptr, d.q[0].ptr, d.q[1].ptr, nul, o.ykv.ptr, l.kvn.ptr, r.own, yk, iw, ib, keys, at.cs, at.cr, eps, zero))?;
        if let Some((i, b)) = ix.and_then(|i| Some((i, i.blocks.as_ref()?))) {
            delta::blocks(c, d, o, i, b, at)?;
        }
        let pq = Planes { p0: d.q[0].ptr, p1: d.q[1].ptr, p2: d.q[1].ptr, stride: cfg.q_lora };
        if let Some(i) = choose {
            i.set_q.run(c, fx, &pq, cfg.q_lora, n)?;
            let (ni, di, cap) = (cfg.ix_nh as i32, dim as i32, d.ctx as i32);
            c.launch(f.fmv, (cfg.ix_nh.div_ceil(8) as u32, nu), 256, 0, kargs!(i.wp.ptr, ni, di, o.x.ptr, o.yw.ptr))?;
            c.launch(f.iscore, ((end / cfg.block).div_ceil(IT) as u32, nu), 256, 0, kargs!(o.yiq.ptr, o.yw.ptr, i.keys.ptr, at.cs, o.score.ptr, cap, at.cr, zero, zero))?;
            c.launch(f.isel, (nu, 1), 1024, 0, kargs!(o.score.ptr, cap, most, r.picks, at.cr, zero))?;
        }
        l.set_b.run(c, fx, &pq, cfg.q_lora, n)?;
        c.launch(f.qlat_few, (cfg.nh as u32, nu), 1024, 0, kargs!(o.yq.ptr, l.kvb.0.ptr, l.kvb.1.ptr, at.cs, o.ql.ptr, zero))?;
        look(c, d, o, cfg, at, r, end, (0, n), 0)?;
        let (_, nt) = tiles_of(cfg, end, r.first.is_some());
        let yg = gates(c, d, o, cfg, l, nu)?;
        c.launch(f.merge, (cfg.nh as u32, nu), 1024, 0, kargs!(o.part.ptr, nt, l.kvb.0.ptr, l.kvb.1.ptr, d.po[0].ptr, d.po[1].ptr, nul, zero, yg))?;
        let qs = cfg.nh * cfg.v;
        if let Some(((duo, both), xf)) = f.duo.zip(d.xf.as_ref()).filter(|_| n <= 4 && kd_of(l.o.kind as i32) == kd_of(6)) {
            c.launch(both, (nu, 1), 256, 0, kargs!(d.po[0].ptr, d.po[1].ptr, nul, zero, xf.ptr, qs as i32))?;
            return c.launch(duo[2], (l.set_o.blocks[0], 1), 512, 0, kargs!(l.set_o.bufs[0].ptr, l.set_o.n, xf.ptr, qs as i32, n as i32, cc_bytes() as i32));
        }
        l.set_o.run(c, fx, &Planes { p0: d.po[0].ptr, p1: d.po[1].ptr, p2: d.po[1].ptr, stride: qs }, qs, n)
    }
}

/// What the heads' gates say of a few rows (0: they have none).
unsafe fn gates(c: &Ctx, d: &Dev, o: &Desk, cfg: &Cfg, l: &LatentD, n: u32) -> Res<u64> {
    let Some((w, y)) = l.gate.as_ref().zip(o.yg.as_ref()) else { return Ok(0) };
    let (nh, dim) = (cfg.nh as i32, cfg.dim as i32);
    unsafe { c.launch(d.fx.fmv, (cfg.nh.div_ceil(8) as u32, n), 256, 0, kargs!(w.ptr, nh, dim, o.x.ptr, y.ptr))? };
    Ok(y.ptr)
}

/// The keys of rows `r0 .. r0 + n` of a pass, whose queries begin with row `q0` in `ql`, up to position `end`.
#[allow(clippy::too_many_arguments)]
unsafe fn look(c: &Ctx, d: &Dev, o: &Desk, cfg: &Cfg, at: &Pass, r: &Reads, end: usize, (r0, n): (usize, usize), q0: usize) -> Res<()> {
    let scale = (cfg.hd() as f32).powf(-0.5);
    let (wt, nt) = tiles_of(cfg, end, r.first.is_some());
    let (topk, win, r0, q0) = (cfg.reads() as i32, cfg.window as i32, r0 as i32, q0 as i32);
    let bank = r.first.unwrap_or(r.own);
    let (f, heads, threads) = if at.n <= STEP { (d.fx.attn_few, 2, 1024) } else { (d.fx.attn, HG, 256) };
    unsafe {
        c.launch_3d(f, ((cfg.nh / heads) as u32, n as u32, nt as u32), threads, 0, kargs!(o.ql.ptr, bank, r.picks, topk, r.own, win, wt, scale, o.part.ptr, nt, at.cr, r0, q0))
    }
}

/// The feed-forward part of a few rows; the stream after it goes on into `next`'s norm.
#[allow(clippy::too_many_arguments)]
unsafe fn ffn(c: &Ctx, d: &Dev, cfg: &Cfg, l: &LayerD, at: &Pass, visit: usize, next: Next, host: Option<&Moe>) -> Res<()> {
    let (f, fx, n, dim, o) = (&d.fx, &d.hfx, at.n, cfg.dim, &d.few);
    let px = d.px(dim);
    let m = match &l.ffn {
        FfnD::Dense(w) => unsafe {
            let inter = w.down.cols;
            w.set_gu.run(c, fx, &px, dim, n)?;
            w.set_dn.run(c, fx, &Planes { p0: d.qq[0].ptr, p1: d.qq[1].ptr, p2: d.qq[1].ptr, stride: inter }, inter, n)?;
            return norm(c, d, cfg, at.h, o.ya.ptr, next, o.x.ptr, [d.p[0].ptr, d.p[1].ptr], 0, 0, n);
        },
        FfnD::Moe(m) => m,
    };
    let (inter, nk) = (cfg.moe_inter, n * cfg.top_k);
    let (bg, bd) = ((2 * inter).div_ceil(16), dim.div_ceil(16));
    let apart = [0, 1].map(|i| m.kd[i] != m.kd_shared[i]);
    let flags = i32::from(apart[0]) | i32::from(apart[1]) << 1;
    let (e_i, n_i, k_i, in_i, bg_i, bd_i, nk_i, dim_i) = (m.e as i32, n as i32, cfg.top_k as i32, inter as i32, bg as i32, bd as i32, nk as i32, dim as i32);
    let tab = d.table(m);
    let (gu_t, dn_t, told) = (d.gu_t.ptr + tab, d.dn_t.ptr + tab, d.told.dev + (visit * TOLD) as u64);
    let hj = std::mem::size_of::<HyJob>();
    unsafe {
        // the next visit's router over the same rows, for [`read_ahead`] and [`bring_ahead`]
        let hint = d.hint.borrow();
        let near = match hint.as_ref().filter(|_| host.is_some()).and_then(|h| Some((h, h.to.get(visit)?.as_ref()?))) {
            Some((h, (li, by))) => match &d.layers[*li].as_ref().ok_or(ELSEWHERE)?.ffn {
                FfnD::Moe(m) => [by.ptr, m.router.ptr, m.bias.ptr, h.logits.ptr, d.gu_t.ptr + d.table(m), d.dn_t.ptr + d.table(m), h.counter.ptr, h.told.dev + (visit * GUESSED) as u64],
                _ => [0; 8],
            },
            None => [0; 8],
        };
        drop(hint);
        c.launch(
            f.route,
            ((m.e * (1 + usize::from(near[0] != 0))) as u32, n as u32),
            256,
            0,
            kargs!(
                o.x.ptr, m.router.ptr, m.bias.ptr, d.logits_e.ptr, e_i, n_i, k_i, cfg.route_scale, gu_t, dn_t, d.gu_a.ptr, d.dn_a.ptr, d.pwt.ptr, d.pos.ptr, d.src.ptr, d.qq[0].ptr, d.qq[1].ptr,
                d.ys.ptr, in_i, bg_i, bd_i, flags, d.counter.ptr, told, d.seq, near[0], near[1], near[2], near[3], near[4], near[5], near[6], near[7]
            ),
        )?;
        let duo = f.duo.zip(d.xf.as_ref()).filter(|_| n <= 4);
        let two = duo.filter(|_| m.kd[0] == kd_of(1));
        let four = duo.filter(|_| m.kd[1] == kd_of(6));
        let (x0, x1) = if let Some(((_, both), xf)) = two {
            // one row is every expert's; of more, each place has its own, and the shared expert alone reads them as they are
            let (from, rows) = if n > 1 { (nk, nk + if apart[0] { 0 } else { n }) } else { (0, 1) };
            c.launch(both, (rows as u32, 1), 256, 0, kargs!(px.p0, px.p1, d.src.ptr, from as i32, xf.ptr, dim_i))?;
            let ahead = if n > 1 { (nk * dim * 2) as u64 } else { 0 };
            (px.p0.wrapping_sub(ahead), px.p1.wrapping_sub(ahead))
        } else if n > 1 {
            c.launch(f.gather, ((nk + n) as u32, 1), 256, 0, kargs!(d.p[0].ptr, d.p[1].ptr, d.src.ptr, nk_i, d.xg[0].ptr, d.xg[1].ptr))?;
            (d.xg[0].ptr, d.xg[1].ptr)
        } else {
            (px.p0, px.p1)
        };
        let (ks, nt) = (if k16() == 1 { 16 } else { 8 }, nt_of(n));
        // the routed experts, and the shared one behind them or in a launch of its own codec
        let go = |i: usize, jobs: u64, p: (u64, u64), cols: i32, blocks: usize| -> Res<()> {
            let of = |kd: Option<usize>| kd.map_or(fx.mmp[nt][0][k16()], |q| fx.mmpk[nt][0][k16()][q]);
            let count = nk + usize::from(!apart[i]);
            let (count_i, one) = (count as i32, 1i32);
            if let Some(((duo, _), xf)) = [two, four][i] {
                c.launch(duo[i], ((count * blocks) as u32, 1), 512, 0, kargs!(jobs, count_i, xf.ptr, cols, n_i, cc_bytes() as i32))?;
            } else {
                c.launch(of(m.kd[i]), ((count * blocks) as u32, 1), 32 * ks, 0, kargs!(jobs, count_i, p.0, p.1, p.1, cols, n_i, cols))?;
            }
            if apart[i] {
                let own = jobs + (nk * hj) as u64;
                c.launch(of(m.kd_shared[i]), (blocks as u32, 1), 32 * ks, 0, kargs!(own, one, p.0, p.1, p.1, cols, n_i, cols))?;
            }
            Ok(())
        };
        go(0, d.gu_a.ptr, (x0, x1), dim_i, bg)?;
        if let Some(((_, both), xf)) = four {
            c.launch(both, ((nk + if apart[1] { 0 } else { n }) as u32, 1), 256, 0, kargs!(d.qq[0].ptr, d.qq[1].ptr, 0u64, 0i32, xf.ptr, in_i))?;
        }
        go(1, d.dn_a.ptr, (d.qq[0].ptr, d.qq[1].ptr), in_i, bd)?;
        // what the card does not hold, the host adds meanwhile
        let mut extra = 0u64;
        if let Some(moe) = host {
            let picks = told_of(c, d, &d.told, visit * TOLD, nk)?;
            // those from the disk it was right about are asked for below, and the others may go again
            let mut early = Vec::new();
            if let Some(h) = d.hint.borrow_mut().as_mut() {
                if let Some((_, t)) = h.since.take().filter(|s| s.0 + 1 == visit) {
                    // what it takes when the card does not wait for the bus: the shorter times count for more
                    let by = (t.elapsed().as_secs_f32() * 1e3).min(1.0) - h.gap;
                    h.gap += by * if by < 0.0 { 0.05 } else { 0.01 };
                }
                if let Some(p) = d.passing.borrow_mut().as_mut() {
                    p.ring.look();
                }
                h.odds.came(visit, |r, e| picks[r * cfg.top_k..(r + 1) * cfg.top_k].iter().any(|p| p.0 == !(e as i32)));
                early = std::mem::take(&mut h.early);
            }
            let away: Vec<(usize, usize, f32)> = picks.iter().enumerate().filter(|(_, p)| p.0 < 0).map(|(i, p)| (!p.0 as usize, i / cfg.top_k, p.1)).collect();
            let model = moe.experts.first().and_then(|w| w[0].model_arc()).ok_or("an expert outside the file")?;
            let held = ExpertBytes::of(&model);
            let (away, mut late) = from_disk(&held, d, m, away);
            read_ahead(c, d, &held, visit, n)?;
            if !away.is_empty() || !late.is_empty() {
                let own = by_bus(c, d, cfg, m, &held, away, at.h).inspect_err(|_| {
                    if let Some(p) = d.passing.borrow_mut().as_mut() {
                        p.ring.reset();
                    }
                })?;
                bring_ahead(c, d, &held, visit, n, &own)?;
                if !own.is_empty() {
                    let t = std::time::Instant::now();
                    host_experts(d, cfg, moe, &own, n, true)?;
                    if let Some(p) = d.passing.borrow_mut().as_mut() {
                        p.ring.pace.took(own.chunk_by(|a, b| a.0 == b.0).map(<[_]>::len), t.elapsed().as_secs_f32() * 1e3);
                    }
                    extra = d.extra.dev;
                }
                // the others as the disk gives them
                while !late.is_empty() {
                    let there = held.arrived(&late.iter().map(|l| &l.0).collect::<Vec<_>>())?;
                    let mut now: Vec<_> = there.into_iter().rev().map(|i| late.swap_remove(i)).collect();
                    now.sort_unstable_by_key(|l| l.1[0].0);
                    let own: Vec<_> = now.iter().flat_map(|l| l.1.iter().copied()).collect();
                    host_experts(d, cfg, moe, &own, n, extra == 0)?;
                    extra = d.extra.dev;
                }
            } else {
                bring_ahead(c, d, &held, visit, n, &[])?;
            }
            drop(early);
            if let Some(p) = d.passing.borrow_mut().as_mut() {
                p.ring.look();
            }
            if let Some(h) = d.hint.borrow_mut().as_mut() {
                h.since = Some((visit, std::time::Instant::now()));
            }
        }
        let (nw, eps) = (next.map_or(0, |b| b.ptr), cfg.eps as f32);
        c.launch(f.out, (n as u32, 1), RT, 0, kargs!(at.h, d.ys.ptr, d.pwt.ptr, d.pos.ptr, n_i, k_i, extra, nw, eps, o.x.ptr, d.p[0].ptr, d.p[1].ptr))
    }
}

/// What the card says of the next visit, into `h.of`; its layer's experts. None: nobody is named.
fn named<'a>(c: &Ctx, d: &'a Dev, h: &mut Hint, visit: usize, n: usize) -> Res<Option<&'a MoeD>> {
    let Some(&(li, _)) = h.to.get(visit).and_then(|t| t.as_ref()) else { return Ok(None) };
    let FfnD::Moe(m) = &d.layers[li].as_ref().ok_or(ELSEWHERE)?.ffn else { return Ok(None) };
    if h.of.0 != visit {
        let near = told_of(c, d, &h.told, visit * GUESSED, n * NEAR)?;
        h.of = (visit, h.odds.guess(visit + 1, near.iter().enumerate().filter(|(_, g)| g.0 < 0).map(|(i, g)| (i / NEAR, !g.0 as usize, g.1))));
    }
    Ok(Some(m))
}

/// The experts the next visit will most likely ask for in vain start on their way from the disk, behind those this one waits for.
fn read_ahead(c: &Ctx, d: &Dev, held: &ExpertBytes<'_>, visit: usize, n: usize) -> Res<()> {
    let mut hint = d.hint.borrow_mut();
    let Some(h) = hint.as_mut().filter(|_| held.shelved_any()) else { return Ok(()) };
    let Some(m) = named(c, d, h, visit, n)? else { return Ok(()) };
    for &(e, _) in h.of.1.iter().take_while(|g| g.1 >= h.sure) {
        if let Some(loan) = held.coming(d.places.ids[m.at * d.places.each + e][0], false) {
            h.early.push(loan);
            h.odds.act(e);
        }
    }
    Ok(())
}

/// Queues on the bus, behind what this visit wants of it, the experts the next one will most likely ask for: as many as get
/// there before it asks, while the host computes `own` and the card goes on to the next router.
fn bring_ahead(c: &Ctx, d: &Dev, held: &ExpertBytes<'_>, visit: usize, n: usize, own: &[Use]) -> Res<()> {
    let (mut hint, mut passing) = (d.hint.borrow_mut(), d.passing.borrow_mut());
    let (Some(h), Some(Passing { ring, fx, .. })) = (hint.as_mut(), passing.as_mut()) else { return Ok(()) };
    // the bus is timed alone first
    let Some(m) = named(c, d, h, visit, n)?.filter(|_| ring.tried >= TRIALS) else { return Ok(()) };
    let raw = raw_bits(d, m).is_some();
    let mark = if raw { RAW } else { 0 };
    let end = own.chunk_by(|a, b| a.0 == b.0).map(|s| ring.pace.on_host(s.len())).sum::<f32>() + h.gap;
    let overlap = env("CMF_GLM_AHEAD_OVERLAP").unwrap_or(0) != 0;
    let mut queued = 0usize;
    for &(e, p) in &h.of.1 {
        let fits = ring.behind() + ring.pace.bus <= end;
        let start_one = overlap && queued == 0 && ring.behind() < end && p >= h.sure.max(0.75);
        if p < h.sure || (!fits && !start_one) {
            break;
        }
        let k = m.at * d.places.each + e;
        // on its way already, or not the bus's to read
        if ring.holds(k + mark) || !d.places.ids[k].iter().all(|&i| held.pinned(i).is_some()) {
            continue;
        }
        let (ids, shape) = (d.places.ids[k], &d.places.shapes[k]);
        let Some(at) = (if raw { ring.bring_raw(held, k, ids, shape)? } else { ring.bring(c, fx, held, k, ids, shape)? }) else { break };
        ring.free(at);
        h.odds.act(e);
        queued += 1;
    }
    if h.odds.sent.0 >= 20_000 {
        tracing::debug!("glm_loop on CUDA: card {}: of {} experts brought or read ahead {} were asked for; {:.3} ms from the host's to the next picks; {:?}", c.ordinal, h.odds.sent.0, h.odds.sent.1, h.gap, ring.pace);
        h.odds.sent = (0, 0);
    }
    Ok(())
}

/// What a visit's kernel has told the host in this step at `at` of `b`, (expert, number), `!expert` for one the card does not
/// hold: the picks and their weights, or the guesses about the next visit.
fn told_of(c: &Ctx, d: &Dev, b: &HostArena, at: usize, nk: usize) -> Res<Vec<(i32, f32)>> {
    let b = b.host_read(at, 64 + nk * 8).ok_or("no such visit")?;
    let at = b.as_ptr();
    let mut spins = 0u32;
    // SAFETY: the card writes the number last, after a fence.
    while unsafe { at.cast::<u32>().read_volatile() } != d.seq {
        spins = spins.wrapping_add(1);
        if spins % (1 << 16) == 0 {
            // a card that has stopped, or is through without a word, tells nothing any more
            let rc = unsafe { cs::cuStreamQuery(c.stream) };
            if rc != cs::cudaError_enum::CUDA_ERROR_NOT_READY && unsafe { at.cast::<u32>().read_volatile() } != d.seq {
                return Err(format!("the router told nothing ({rc:?})"));
            }
        }
        std::hint::spin_loop();
    }
    std::sync::atomic::fence(Ordering::Acquire);
    // SAFETY: plain numbers within the visit's part.
    Ok((0..nk).map(|i| unsafe { at.add(64 + i * 8).cast::<(i32, f32)>().read_volatile() }).collect())
}

/// The bits of a layer's experts, gate and up, down, when all of them can be computed from the bytes of the file.
fn raw_bits(d: &Dev, m: &MoeD) -> Option<[usize; 2]> {
    let alike = d.fx.raw.is_some() && m.kd.iter().all(Option::is_some);
    d.places.shapes.get(m.at * d.places.each).filter(|_| alike)?.raw_jobs(0).map(|j| j.1)
}

/// What a row wants of an expert: (expert, row, weight).
type Use = (usize, usize, f32);

/// `away`, what a few rows want of experts without a place: by expert, those the memory has, and those that come from the disk
/// from now on.
fn from_disk(held: &ExpertBytes<'_>, d: &Dev, m: &MoeD, mut away: Vec<Use>) -> (Vec<Use>, Vec<(crate::expert_shelf::Loan, Vec<Use>)>) {
    away.sort_unstable_by_key(|a| (a.0, a.1));
    let (mut here, mut late) = (Vec::with_capacity(away.len()), Vec::new());
    for s in away.chunk_by(|a, b| a.0 == b.0) {
        match held.coming(d.places.ids[m.at * d.places.each + s[0].0][0], true) {
            Some(loan) => late.push((loan, s.to_vec())),
            None => here.extend_from_slice(s),
        }
    }
    (here, late)
}

/// Of `away`, by expert, what a few rows want of experts without a place, those the bus brings while the host
/// computes the others: queued here, their sums into `h`. The others are returned, by expert.
unsafe fn by_bus(c: &Ctx, d: &Dev, cfg: &Cfg, m: &MoeD, held: &ExpertBytes<'_>, away: Vec<Use>, h: u64) -> Res<Vec<Use>> {
    let mut passing = d.passing.borrow_mut();
    let Some(Passing { ring, fx, few }) = passing.as_mut() else { return Ok(away) };
    let sets: Vec<&[(usize, usize, f32)]> = away.chunk_by(|a, b| a.0 == b.0).collect();
    let key = |x: usize| m.at * d.places.each + x;
    // the bytes of the file are enough for so few rows, when a layer's experts are all alike
    let raw = raw_bits(d, m);
    let mark = if raw.is_some() { RAW } else { 0 };
    // those of a moment ago are still here
    let mut there: Vec<(usize, &[(usize, usize, f32)])> = Vec::new();
    let mut other = Vec::new();
    for s in sets {
        match ring.find(key(s[0].0) + mark) {
            Some(at) => there.push((at, s)),
            None => other.push(s),
        }
    }
    // the bus reads what is held for it
    let (mut other, mut own_only): (Vec<_>, Vec<_>) = other.into_iter().partition(|s| d.places.ids[key(s[0].0)].iter().all(|&i| held.pinned(i).is_some()));
    other.sort_by_key(|s| s.len());
    let rows: Vec<usize> = other.iter().map(|s| s.len()).collect();
    let trial = (ring.tried < TRIALS && other.len() >= GROUP / 2 && own_only.is_empty()).then(std::time::Instant::now);
    let own = if trial.is_some() { 0 } else { ring.pace.share(&rows, ring.room(), ring.behind()) };
    if own == other.len() && there.is_empty() {
        return Ok(away);
    }
    let mut left = other.split_off(own);
    let sent = left.len();
    // the ones with the most rows first
    while let Some(s) = left.pop() {
        let k = key(s[0].0);
        let (ids, shape) = (d.places.ids[k], &d.places.shapes[k]);
        match if raw.is_some() { ring.bring_raw(held, k, ids, shape)? } else { ring.bring(c, fx, held, k, ids, shape)? } {
            Some(at) => there.push((at, s)),
            None => other.push(s),
        }
    }
    if let Some(t) = trial {
        ring.bus.sync()?;
        ring.tried_in(t.elapsed().as_secs_f32() * 1e3 / sent as f32);
    }
    other.append(&mut own_only);
    let mut lot = Lot::default();
    for &(at, s) in &there {
        let uses: Vec<(u32, f32)> = s.iter().map(|u| (u.1 as u32, u.2)).collect();
        let (shape, base) = (&d.places.shapes[key(s[0].0)], ring.base(at));
        let jobs = if raw.is_some() { shape.raw_jobs(base).ok_or("no jobs for an expert's bytes")?.0 } else { shape.jobs(base) };
        lot.add(few, cfg, jobs, &uses);
        ring.meet(c, at)?;
    }
    unsafe { lot.run(c, d, few, cfg, d.few.x.ptr, h, raw)? };
    for &(at, _) in &there {
        ring.leave(c, at)?;
    }
    let mut own: Vec<(usize, usize, f32)> = other.into_iter().flatten().copied().collect();
    own.sort_unstable_by_key(|a| (a.0, a.1));
    Ok(own)
}

/// `away`, by expert, of the rows the card has just put into `hx`, summed by row into `extra`; `first`: nothing is there yet.
fn host_experts(d: &Dev, cfg: &Cfg, moe: &Moe, away: &[Use], n: usize, first: bool) -> Res<()> {
    let dim = cfg.dim;
    let hx = d.hx.host_read(0, n * dim * 4).ok_or("no rows for the host")?;
    // SAFETY: plain numbers in a block of the driver's, which begins on a page.
    let hx: &[f32] = unsafe { std::slice::from_raw_parts(hx.as_ptr().cast(), n * dim) };
    let xs: Vec<&[f32]> = hx.chunks_exact(dim).collect();
    let out = d.extra.host_mut(0, n * dim * 4).ok_or("no room for the host's rows")?;
    // SAFETY: as above; the card reads it only in a launch queued after this.
    let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<f32>(), n * dim) };
    crate::glm_loop::host_experts_sum(cfg, moe, away, None, &xs, out, first)
}

/// After visit `vi`: the end of a cycle, whether another one follows, and the norm the stream goes on with; none: on another
/// card, whose first norm it is.
struct Step<'a> {
    cycle_ends: Option<(usize, bool)>,
    next: Next<'a>,
}

fn after<'a>(d: &'a Dev, cfg: &Cfg, vi: usize) -> Step<'a> {
    let (li, cy) = cfg.visits[vi];
    let next = cfg.visits.get(vi + 1).map_or(Some(&d.norm), |&(l, _)| d.layers[l].as_ref().map(|l| &l.in_norm));
    let last = cfg.region > 0 && li + 1 == cfg.prelude + cfg.region;
    Step { cycle_ends: last.then_some((cy, cy + 1 < cfg.cycles)), next }
}

/// What visit `vi` reads; `picks`: which of the picks the stream goes on with.
fn reads(d: &Dev, o: &Desk, cfg: &Cfg, vi: usize, picks: &mut usize) -> Reads {
    let (li, cy) = cfg.visits[vi];
    let has = |l: usize| d.indexed[l];
    let inside = (cfg.prelude..cfg.prelude + cfg.region).contains(&li);
    // the picks of the region's `li`: of the last layer of the region with an index, else what the prelude left
    let of = |li: usize| (cfg.prelude..=li).filter(|&l| has(l)).count();
    if cy > 0 {
        return Reads { own: d.banks[vi].ptr, first: Some(d.banks[li].ptr), picks: o.picks[of(li)].ptr, choose: false };
    }
    if inside {
        *picks = of(li);
    } else if has(li) {
        *picks = 0;
    }
    Reads { own: d.banks[vi].ptr, first: None, picks: o.picks[*picks].ptr, choose: true }
}

/// The stream from the card of the visit before to the one of visit `vi`, `picks` of the index with it when somebody there goes
/// on with them. `from`, `to`: the cards and what the rows lie on there.
unsafe fn hop(from: (&Dev, &Desk), to: (&Dev, &Desk), cfg: &Cfg, vi: usize, at: &Pass, picks: usize) -> Res<()> {
    let ((a, ao), (b, bo), (li, cy)) = (from, to, cfg.visits[vi]);
    let rows = |x: usize| at.n * x * 4;
    // a later cycle finds the picks of the first one, a layer with an index makes its own, and few keys are all read
    let picked = cy == 0 && !a.indexed[li] && !a.deltas[li] && at.end > cfg.reads();
    unsafe {
        send(a, b, (ao.h.ptr, bo.h.ptr), rows(cfg.dim))?;
        if picked {
            b.c.copy_from(bo.picks[picks].ptr, a.c, ao.picks[picks].ptr, rows(cfg.reads()))?;
        }
    }
    Ok(())
}

/// `bytes` from card `a`, once all that is queued there is through, to card `b`, before anything that is queued there later.
unsafe fn send(a: &Dev, b: &Dev, (from, to): (u64, u64), bytes: usize) -> Res<()> {
    a.c.record_event(a.gone)?;
    b.c.current()?;
    b.c.wait_event(a.gone)?;
    b.c.copy_from(to, a.c, from, bytes)
}

/// The stream as the region begins, for the gates at the end of its cycles: on card `a` and on the one of its last layer, `b`.
unsafe fn keep_start(a: (&Dev, &Desk), b: (&Dev, &Desk), cfg: &Cfg, at: &Pass) -> Res<()> {
    let bytes = at.n * cfg.dim * 4;
    unsafe {
        cu::memcpy_dtod_async(a.1.start.ptr, a.1.h.ptr, bytes, a.0.c.stream).map_err(derr)?;
        if a.0.c.ordinal != b.0.c.ordinal {
            send(a.0, b.0, (a.1.start.ptr, b.1.start.ptr), bytes)?;
            a.0.c.current()?;
        }
    }
    Ok(())
}

/// The visit at whose end a cycle's gate is, any cycle's: they are all on one card.
fn gate_visit(cfg: &Cfg) -> usize {
    (cfg.prelude + cfg.region).saturating_sub(1)
}

/// A few rows, already in the first card's `h`, through the whole stack: their normed hidden rows are left in the last one's
/// `x` and `p`. `at`: by card.
unsafe fn small(k: &Cards, layers: &[Layer], cfg: &Cfg, at: &[Pass], on: &mut On) -> Res<()> {
    let mut kept = 0usize;
    unsafe {
        for (vi, &(li, cy)) in cfg.visits.iter().enumerate() {
            let (i, was) = (k.of[vi], vi.checked_sub(1).map(|v| k.of[v]));
            let (d, at) = (&k.devs[i], &at[i]);
            let (c, n, o) = (d.c, at.n, &d.few);
            let p = [d.p[0].ptr, d.p[1].ptr];
            let l = d.layers[li].as_ref().ok_or(ELSEWHERE)?;
            if was != Some(i) {
                on.go(c);
                if let Some(a) = was.map(|w| &k.devs[w]) {
                    hop((a, &a.few), (d, o), cfg, vi, at, kept)?;
                }
                norm(c, d, cfg, at.h, 0, Some(&l.in_norm), o.x.ptr, p, 0, 0, n)?;
            }
            if cfg.region > 0 && li == cfg.prelude && cy == 0 {
                let g = &k.devs[k.of[gate_visit(cfg)]];
                keep_start((d, o), (g, &g.few), cfg, at)?;
            }
            attend(c, d, cfg, l, at, &reads(d, o, cfg, vi, &mut kept))?;
            let host = match &layers[li].ffn {
                Ffn::Moe(m) if !d.places.all() => Some(m),
                _ => None,
            };
            norm(c, d, cfg, at.h, o.ya.ptr, Some(&l.post_norm), o.x.ptr, p, 0, if host.is_some() { d.hx.dev } else { 0 }, n)?;
            let s = after(d, cfg, vi);
            ffn(c, d, cfg, l, at, vi, if s.cycle_ends.is_some() { None } else { s.next }, host)?;
            if let Some((cy, more)) = s.cycle_ends {
                // a stream that leaves is normed where it goes on
                gate(c, d, o, cfg, at.h, cy, more, s.next.unwrap_or(&d.norm), p, 0, n)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn gate(c: &Ctx, d: &Dev, o: &Desk, cfg: &Cfg, h: u64, cycle: usize, more: bool, next: &Buf, p: [u64; 2], x16: u64, n: usize) -> Res<()> {
    let ((w, b), more, eps) = (&d.gates[cycle], i32::from(more), cfg.eps as f32);
    unsafe { c.launch(d.fx.gate, (n as u32, 1), RT, 0, kargs!(h, o.start.ptr, w.ptr, *b, more, next.ptr, eps, o.x.ptr, p[0], p[1], x16)) }
}

/// A matrix's tiles on the card, wherever they lie.
struct Tiles {
    kind: i32,
    w: u64,
    aux0: u64,
    aux1: u64,
    rows: usize,
    cols: usize,
}

impl Tiles {
    /// `plain`: the matrix is as the file has it, in so many bits ([`Shape::raw_jobs`]).
    fn of_job(j: &HyJob, cols: usize, plain: Option<usize>) -> Self {
        let (kind, aux1) = plain.map_or((j.kind & 0xff, j.aux1), |bits| (PLAIN + bits as i32, j.pad as u64));
        Self { kind, w: j.w, aux0: j.aux0, aux1, rows: j.rows as usize, cols }
    }
}

/// The kind of [`Tiles`] that lie as in the file, less their bits: `aux0` the up of a pair, `aux1` the bytes of a row's rungs.
const PLAIN: i32 = 0x1000;

#[allow(clippy::too_many_arguments)]
unsafe fn wmul(c: &Ctx, d: &Dev, b: &Big, m: &DevMat, x: u64, y: u64, n: usize, alpha: f32, beta: f32) -> Res<()> {
    unsafe { wmul_in(c, d, b, m, x, (y, m.rows), n, alpha, beta) }
}

/// [`wmul`] into rows `y.1` numbers apart.
#[allow(clippy::too_many_arguments)]
unsafe fn wmul_in(c: &Ctx, d: &Dev, b: &Big, m: &DevMat, x: u64, y: (u64, usize), n: usize, alpha: f32, beta: f32) -> Res<()> {
    let t = Tiles { kind: i32::from(m.kind), w: m.w.ptr, aux0: m.aux0(), aux1: m.aux1(), rows: m.rows, cols: m.cols };
    unsafe { tmul(c, d, b, &t, x, y, n, alpha, beta) }
}

/// c = alpha W x + beta c for a prompt's f16 rows: the weight's tiles expanded a band at a time, and cuBLAS.
#[allow(clippy::too_many_arguments)]
unsafe fn tmul(c: &Ctx, d: &Dev, b: &Big, m: &Tiles, x: u64, (y, wide): (u64, usize), n: usize, alpha: f32, beta: f32) -> Res<()> {
    let fx = &d.hfx;
    let (rows_i, cols_i, wd) = (m.rows as i32, m.cols as i32, b.wd.ptr);
    let ntile = m.rows.div_ceil(16);
    let band = (b.wd_elems / m.cols / 16).max(1);
    let mut t0 = 0usize;
    while t0 < ntile {
        let nt = band.min(ntile - t0);
        let (r0, nr) = (t0 * 16, (nt * 16).min(m.rows - t0 * 16));
        let grid = (((nt * m.cols) as u64).div_ceil(256) as u32, 1);
        let (t0_i, nt_i, zero) = (t0 as i32, nt as i32, 0i32);
        unsafe {
            match m.kind {
                5 => c.launch(fx.expand_i8, grid, 256, 0, kargs!(m.w, m.aux1, m.aux0, wd, rows_i, cols_i, t0_i, nt_i, zero))?,
                15 => {
                    let one = 1i32;
                    c.launch(fx.expand_i8, grid, 256, 0, kargs!(m.w, m.aux1, m.aux0, wd, rows_i, cols_i, t0_i, nt_i, one))?;
                }
                1 => c.launch(fx.expand_q2, grid, 256, 0, kargs!(m.w, m.aux0, m.aux1, wd, rows_i, cols_i, t0_i, nt_i, zero))?,
                6 => c.launch(fx.expand_pr, grid, 256, 0, kargs!(m.w, m.aux0, m.aux1, wd, rows_i, cols_i, t0_i, nt_i))?,
                k if k > PLAIN => {
                    let f = d.fx.raw.as_ref().ok_or("no kernels for an expert's bytes")?.open[usize::from(k - PLAIN == 4)];
                    let (words, r0_i, nr_i, stride) = ((nr * m.cols * (k - PLAIN) as usize / 32) as u32, r0 as i32, nr as i32, m.aux1 as i32);
                    c.launch(f, (words.div_ceil(256), 1), 256, 0, kargs!(m.w, m.aux0, wd, rows_i, cols_i, r0_i, nr_i, stride))?;
                }
                k => return Err(format!("a prompt over tiles of kind {k}")),
            }
            c.gemm(true, false, nr, n, m.cols, alpha, wd, m.cols, x, m.cols, beta, y + (r0 * 4) as u64, wide, Gemm::Half)?;
        }
        t0 += nt;
    }
    Ok(())
}

/// [`attend`] for a prompt's rows, from their f16 rows.
#[allow(clippy::too_many_arguments)]
unsafe fn attend_big(c: &Ctx, d: &Dev, b: &Big, cfg: &Cfg, l: &LayerD, at: &Pass, parts: &[Part], r: &Reads) -> Res<()> {
    let l = match &l.mix {
        MixD::Latent(l) => l,
        MixD::Delta(l) => return unsafe { delta::delta_big(c, d, b, cfg, l, at, parts) },
    };
    let (f, n, dim, o) = (&d.fx, at.n, cfg.dim, &b.desk);
    let ix = l.ix.as_ref().filter(|_| r.choose);
    let choose = ix.filter(|_| at.end > cfg.reads());
    let (topk, most, cap) = (cfg.reads() as i32, (cfg.topk / cfg.block) as i32, d.ctx as i32);
    let qs = cfg.nh * cfg.v;
    unsafe {
        wmul(c, d, b, &l.qa, b.x16.ptr, o.yqa.ptr, n, 1.0, 0.0)?;
        keys_big(c, d, b, cfg, l, at, r.own, ix.is_some(), (o.yqa.ptr, b.q16.ptr), n)?;
        let (nh, np, lr, v, hv) = (cfg.nh, cfg.nope, cfg.lora, cfg.v, cfg.nope + cfg.v);
        // maps that lie apart in the file are f16 rows already
        let heads = if cfg.kda.is_some() {
            l.kvb.0.ptr
        } else {
            c.launch(f.kvb, ((nh * hv).div_ceil(8) as u32, 1), 256, 0, kargs!(l.kvb.0.ptr, l.kvb.1.ptr, b.kvb.ptr))?;
            b.kvb.ptr
        };
        for r0 in (0..n).step_by(ATT) {
            let cn = ATT.min(n - r0);
            let q16 = b.q16.ptr + (r0 * cfg.q_lora * 2) as u64;
            if let Some(i) = choose {
                wmul(c, d, b, &i.wq, q16, o.yiq.ptr, cn, 1.0, 0.0)?;
                c.gemm(true, false, cfg.ix_nh, cn, dim, 1.0, i.wp.ptr, dim, o.x.ptr + (r0 * dim * 4) as u64, dim, 0.0, o.yw.ptr, cfg.ix_nh, Gemm::F32)?;
                let q0 = r0 as i32;
                c.launch(f.iq, (cn as u32, 1), 256, 0, kargs!(o.yiq.ptr, at.cs, b.iq.ptr, q0))?;
            }
            wmul(c, d, b, &l.qb, q16, o.yq.ptr, cn, 1.0, 0.0)?;
            let q0 = r0 as i32;
            c.launch(f.qhalf, (nh as u32, cn as u32), 256, 0, kargs!(o.yq.ptr, at.cs, b.mix.ptr, o.ql.ptr, q0))?;
            // every head's own part of kv_b: the keys' rows, transposed, against the queries
            gemm_batched_h(c, false, lr, cn, np, 1.0, heads, lr, hv * lr, b.mix.ptr, nh * np, np, o.ql.ptr, nh * (lr + cfg.rope), lr + cfg.rope, nh)?;
            let last = pieces(parts, r0, cn, cn).iter().map(|p| p.3).max().unwrap_or(0);
            for (p, pn, base, end) in pieces(parts, r0, cn, PART) {
                let row = (r0 + p) as i32;
                if let Some(i) = choose.filter(|_| end > cfg.reads()) {
                    let (ni, di, keys) = (cfg.ix_nh, cfg.ix_hd, end / cfg.block);
                    let band = b.prod.bytes / (4 * PART * ni);
                    for t0 in (0..keys).step_by(band) {
                        let nt = band.min(keys - t0);
                        c.gemm(true, false, pn * ni, nt, di, 1.0, b.iq.ptr + (p * ni * di * 2) as u64, di, i.keys.ptr + ((base + t0) * di * 2) as u64, di, 0.0, b.prod.ptr, pn * ni, Gemm::Half)?;
                        let (t0, nt_i, pn_i) = (t0 as i32, nt as i32, pn as i32);
                        c.launch(f.iband, (nt.div_ceil(256) as u32, pn as u32), 256, 0, kargs!(b.prod.ptr, o.yw.ptr, o.score.ptr, cap, at.cr, row, q0, t0, nt_i, pn_i))?;
                    }
                    c.launch(f.isel, (pn as u32, 1), 1024, 0, kargs!(o.score.ptr, cap, most, r.picks, at.cr, row))?;
                }
            }
            // the rows that read their keys together: straight from the bank, or what they pick of it packed
            let mut sets: Vec<(usize, usize, usize, usize, Option<usize>)> = Vec::new();
            let all = b.all.as_ref();
            if let Some(a) = all.filter(|a| last <= a.most) {
                let ld = last + if r.first.is_some() { cfg.window.min(last) } else { 0 };
                sets.extend(pieces(parts, r0, cn, (a.s.bytes / (4 * nh * ld.next_multiple_of(32))).clamp(1, cn)).into_iter().map(|(p, pn, base, end)| (p, pn, base, end, None)));
            } else if let Some(a) = all {
                let ps = pieces(parts, r0, cn, TOGETHER);
                if ps.len() <= a.bits.bytes / (4 * a.words) {
                    cu::memset_d8_async(a.bits.ptr, 0, ps.len() * a.words * 4, c.stream).map_err(derr)?;
                    for (i, &(p, pn, _, end)) in ps.iter().enumerate() {
                        let (bits, rank, row, words) = (a.bits.ptr + (i * a.words * 4) as u64, a.rank.ptr + (i * (a.words + 1) * 4) as u64, (r0 + p) as i32, end.div_ceil(32) as i32);
                        c.launch(f.mark, (pn as u32, 1), 256, 0, kargs!(r.picks, topk, bits, at.cr, row))?;
                        c.launch(f.rank, (1, 1), 1024, 0, kargs!(bits, rank, words))?;
                    }
                    let mut n = vec![[0u8; 4]; ps.len()];
                    for (i, (n, p)) in n.iter_mut().zip(&ps).enumerate() {
                        get_async(n, a.rank.ptr + ((i * (a.words + 1) + p.3.div_ceil(32)) * 4) as u64, c.stream)?;
                    }
                    c.sync()?;
                    let n: Vec<usize> = n.iter().map(|b| u32::from_le_bytes(*b) as usize).collect();
                    if n.iter().all(|&n| n <= ALLK) {
                        sets.extend(ps.iter().zip(n).map(|(&(p, pn, base, end), n)| (p, pn, base, end, Some(n))));
                    }
                }
            }
            if sets.is_empty() {
                for (p, pn, _, end) in pieces(parts, r0, cn, PART) {
                    look(c, d, o, cfg, at, r, end, (r0 + p, pn), r0)?;
                    let ((_, nt), p_i) = (tiles_of(cfg, end, r.first.is_some()), p as i32);
                    c.launch(f.join, (nh as u32, pn as u32), 256, 0, kargs!(o.part.ptr, nt, b.mix.ptr, p_i))?;
                }
            }
            if let Some(a) = all.filter(|_| !sets.is_empty()) {
                let (dd, scale) = (lr + cfg.rope, (cfg.hd() as f32).powf(-0.5));
                let win = if r.first.is_some() { cfg.window } else { 0 };
                let count = cn * nh * dd;
                c.launch(f.scaled, (count.div_ceil(2048) as u32, 1), 256, 0, kargs!(o.ql.ptr, a.qh.ptr, count, scale))?;
                for (i, (p, pn, base, end, some)) in sets.into_iter().enumerate() {
                    let row_at = |b: u64, p: usize| b + ((base + p) * dd * 2) as u64;
                    let bank = row_at(r.first.unwrap_or(r.own), 0);
                    let (of, nk, bits, rank) = match some {
                        None => (bank, end, 0u64, 0u64),
                        Some(n) => {
                            let (bits, rank) = (a.bits.ptr + (i * a.words * 4) as u64, a.rank.ptr + (i * (a.words + 1) * 4) as u64);
                            c.launch(f.pack, (end.div_ceil(32) as u32, 1), 256, 0, kargs!(bank, bits, rank, a.keys.ptr))?;
                            (a.keys.ptr, n, bits, rank)
                        }
                    };
                    let ld = (nk + win.min(end)).next_multiple_of(32) + if win == 0 { 0 } else { TOGETHER.max(pn).next_multiple_of(32) };
                    let few = (a.s.bytes / (4 * nh * ld)).clamp(1, pn);
                    for p1 in (0..pn).step_by(few) {
                        let (p, pn, end) = (p + p1, few.min(pn - p1), end - pn + (p1 + few).min(pn));
                        // of the bank as it is, the last row has no key behind itself
                        let nk = if some.is_some() { nk } else { end };
                        let (q, m) = (a.qh.ptr + (p * nh * dd * 2) as u64, pn * nh);
                        // the last window of the first of the rows, up to the last of them
                        let w0 = (end - pn + 1).saturating_sub(win);
                        let nw = if win == 0 { 0 } else { end - w0 };
                        c.gemm(true, false, nk, m, dd, 1.0, of, dd, q, dd, 0.0, a.s.ptr, ld, Gemm::Half)?;
                        if nw > 0 {
                            c.gemm(true, false, nw, m, dd, 1.0, row_at(r.own, w0), dd, q, dd, 0.0, a.s.ptr + (nk * 4) as u64, ld, Gemm::Half)?;
                        }
                        let (ld_i, nk_i, w0_i, nw_i, win_i, row, p_i) = (ld as i32, nk as i32, w0 as i32, nw as i32, win as i32, (r0 + p) as i32, p as i32);
                        c.launch(f.soft, (nh.div_ceil(8) as u32, pn as u32), 256, 0, kargs!(a.s.ptr, ld_i, r.picks, topk, nk_i, w0_i, nw_i, win_i, a.inv.ptr, at.cr, row, bits, rank))?;
                        c.gemm(false, false, lr, m, nk, 1.0, of, dd, a.s.ptr, 2 * ld, 0.0, a.y.ptr, lr, Gemm::Half)?;
                        if nw > 0 {
                            c.gemm(false, false, lr, m, nw, 1.0, row_at(r.own, w0), dd, a.s.ptr + (nk * 2) as u64, 2 * ld, 1.0, a.y.ptr, lr, Gemm::Half)?;
                        }
                        c.launch(f.even, (nh as u32, pn as u32), 256, 0, kargs!(a.y.ptr, a.inv.ptr, b.mix.ptr, p_i))?;
                    }
                }
            }
            // the values' rows against what the heads mixed, where the queries were
            gemm_batched_h(c, true, v, cn, lr, 1.0, heads + (np * lr * 2) as u64, lr, hv * lr, b.mix.ptr, nh * lr, lr, o.yq.ptr, nh * v, v, nh)?;
            let mut yg = 0u64;
            if let Some((w, y)) = l.gate.as_ref().zip(o.yg.as_ref()) {
                yg = y.ptr;
                c.gemm(true, false, nh, cn, dim, 1.0, w.ptr, dim, o.x.ptr + (r0 * dim * 4) as u64, dim, 0.0, yg, nh, Gemm::F32)?;
            }
            let count = (cn * qs) as i32;
            c.launch(f.half, ((cn * qs).div_ceil(2048) as u32, 1), 256, 0, kargs!(o.yq.ptr, b.o16.ptr, count, yg))?;
            debug_assert_eq!(l.o.cols, qs);
            wmul(c, d, b, &l.o, b.o16.ptr, o.ya.ptr + (r0 * dim * 4) as u64, cn, 1.0, 0.0)?;
        }
    }
    Ok(())
}

/// The keys and values of a prompt's rows (their f16 rows in `x16`) into the bank `own`, with the index's; `q`: the queries'
/// latents and where their normed rows go (0: none).
#[allow(clippy::too_many_arguments)]
unsafe fn keys_big(c: &Ctx, d: &Dev, b: &Big, cfg: &Cfg, l: &LatentD, at: &Pass, own: u64, index: bool, q: (u64, u64), n: usize) -> Res<()> {
    let (mut yk, mut iw, mut ib, mut keys) = (0u64, 0u64, 0u64, 0u64);
    let (eps, zero, nul, o) = (cfg.eps as f32, 0i32, 0u64, &b.desk);
    unsafe {
        wmul(c, d, b, &l.kva, b.x16.ptr, o.ykv.ptr, n, 1.0, 0.0)?;
        if let Some(i) = l.ix.as_ref().filter(|_| index) {
            wmul(c, d, b, &i.wk, b.x16.ptr, o.yk.ptr, n, 1.0, 0.0)?;
            match (&i.blocks, &o.ykg) {
                (Some(g), Some(ykg)) => {
                    wmul(c, d, b, &g.gate, b.x16.ptr, ykg.ptr, n, 1.0, 0.0)?;
                    delta::blocks(c, d, o, i, g, at)?;
                }
                _ => (yk, iw, ib, keys) = (o.yk.ptr, i.kn_w.ptr, i.kn_b.ptr, i.keys.ptr),
            }
        }
        let blocks = 2 + u32::from(yk != 0);
        c.launch(d.fx.lat, (blocks, n as u32), 256, 0, kargs!(q.0, l.qn.ptr, nul, nul, q.1, o.ykv.ptr, l.kvn.ptr, own, yk, iw, ib, keys, at.cs, at.cr, eps, zero))
    }
}

/// h += W2 (silu(W0 x) * W1 x) for a prompt's f16 rows.
#[allow(clippy::too_many_arguments)]
unsafe fn glu_big(c: &Ctx, d: &Dev, b: &Big, pair: &DevMat, down: &DevMat, lim: f32, h: u64, n: usize) -> Res<()> {
    let (dim, inter) = (pair.cols, down.cols);
    for r0 in (0..n).step_by(ATT) {
        let cn = ATT.min(n - r0);
        let (in_i, cn_i, act) = (inter as i32, cn as i32, 0i32);
        unsafe {
            wmul(c, d, b, pair, b.x16.ptr + (r0 * dim * 2) as u64, b.yp.ptr, cn, 1.0, 0.0)?;
            // the product over 16, so that f16 holds it
            c.launch(d.hfx.silu_pair, ((cn * inter).div_ceil(256) as u32, 1), 256, 0, kargs!(b.yp.ptr, b.xh.ptr, in_i, cn_i, act, lim))?;
            wmul(c, d, b, down, b.xh.ptr, h + (r0 * dim * 4) as u64, cn, 16.0, 1.0)?;
        }
    }
    Ok(())
}

/// The blocks a row of `dim` numbers has in `hy_gl_rows` and `hy_gl_sum`.
fn quads(dim: usize) -> u32 {
    dim.div_ceil(1024) as u32
}

/// A batch of a prompt's experts: their jobs, whom each of its rows is of, and where it is added with which weight.
#[derive(Default)]
struct Lot {
    gu: Vec<HyJob>,
    dn: Vec<HyJob>,
    src: Vec<i32>,
    wt: Vec<f32>,
}

impl Lot {
    /// `uses` (row, weight) of the expert with `jobs`.
    fn add(&mut self, d: &Kit, cfg: &Cfg, jobs: [HyJob; 2], uses: &[(u32, f32)]) {
        let (dim, inter) = (cfg.dim, cfg.moe_inter);
        let (bg, bd) = ((2 * inter).div_ceil(16), dim.div_ceil(16));
        for part in uses.chunks(JOB) {
            let (at, j) = (self.src.len(), self.gu.len());
            let two = |b: &[Buf; 2], i: usize| b[i].ptr + (at * inter * 2) as u64;
            self.gu.push(HyJob { y: two(&d.qq, 0), res: two(&d.qq, 1), ystride: inter as i32, blk0: (j * bg) as i32, xoff: (at * dim) as i32, nr: part.len() as i32, ..jobs[0] });
            self.dn.push(HyJob { y: d.ys.ptr + (at * dim * 4) as u64, res: 0, ystride: dim as i32, blk0: (j * bd) as i32, xoff: (at * inter) as i32, nr: part.len() as i32, ..jobs[1] });
            self.src.extend(part.iter().map(|u| u.0 as i32));
            self.wt.extend(part.iter().map(|u| u.1));
        }
    }

    /// The batch through the card, from the rows of `x`, its sums into `h`. `plain`: the experts are as the file has them, in so
    /// many bits.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run(&mut self, c: &Ctx, d: &Dev, b: &Kit, cfg: &Cfg, x: u64, h: u64, plain: Option<[usize; 2]>) -> Res<()> {
        if self.src.is_empty() {
            return Ok(());
        }
        let (dim, inter, fx) = (cfg.dim, cfg.moe_inter, &d.hfx);
        // the sums by the row they go to
        let mut order: Vec<i32> = (0..self.src.len() as i32).collect();
        order.sort_by_key(|&q| self.src[q as usize]);
        let (mut to, mut off) = (Vec::new(), Vec::new());
        for (i, &q) in order.iter().enumerate() {
            let r = self.src[q as usize];
            if to.last() != Some(&r) {
                to.push(r);
                off.push(i as i32);
            }
        }
        off.push(order.len() as i32);
        let w: Vec<f32> = order.iter().map(|&q| self.wt[q as usize]).collect();
        // SAFETY: plain numbers.
        let raw = |p: *const u8, n: usize| unsafe { std::slice::from_raw_parts(p, n) };
        let hj = std::mem::size_of::<HyJob>();
        let parts = [
            raw(self.gu.as_ptr().cast(), self.gu.len() * hj),
            raw(self.dn.as_ptr().cast(), self.dn.len() * hj),
            raw(self.src.as_ptr().cast(), self.src.len() * 4),
            raw(to.as_ptr().cast(), to.len() * 4),
            raw(off.as_ptr().cast(), off.len() * 4),
            raw(order.as_ptr().cast(), order.len() * 4),
            raw(w.as_ptr().cast(), w.len() * 4),
        ];
        let mut all = Vec::with_capacity(b.list.bytes);
        let at = parts.map(|p| {
            all.resize(all.len().next_multiple_of(64), 0);
            let at = b.list.ptr + all.len() as u64;
            all.extend_from_slice(p);
            at
        });
        if all.len() > b.list.bytes {
            return Err("a batch of experts larger than its lists".into());
        }
        let (one, nj, rows) = (1f32, self.gu.len(), self.src.len());
        // jobs of a few rows by a step's kernels
        let most = self.gu.iter().map(|j| j.nr as usize).max().unwrap_or(1);
        let ks = if k16() == 1 { 16 } else { 8 };
        let (f, block, most) = if most <= STEP { (fx.mmp[nt_of(most)][0][k16()], 32 * ks, most) } else { (fx.mmp_g[1], 256, JOB) };
        let (nj_i, dim_i, in_i, job_i) = (nj as i32, dim as i32, inter as i32, most as i32);
        let (bg, bd) = ((2 * inter).div_ceil(16), dim.div_ceil(16));
        unsafe {
            put_async(b.list.ptr, &all, c.stream)?;
            c.launch(d.fx.rows, (rows as u32, quads(dim)), 256, 0, kargs!(x, at[2], b.xg[0].ptr, b.xg[1].ptr))?;
            if let Some((bits, f)) = plain.zip(d.fx.raw.as_ref()) {
                let of = |i: usize| f.few[usize::from(most > 4)][usize::from(bits[i] == 4)];
                c.launch(of(0), ((nj * bg) as u32, 1), 512, 0, kargs!(at[0], nj_i, b.xg[0].ptr, b.xg[1].ptr, dim_i, job_i, dim_i))?;
                c.launch(of(1), ((nj * bd) as u32, 1), 512, 0, kargs!(at[1], nj_i, b.qq[0].ptr, b.qq[1].ptr, in_i, job_i, in_i))?;
            } else {
                c.launch(f, ((nj * bg) as u32, 1), block, 0, kargs!(at[0], nj_i, b.xg[0].ptr, b.xg[1].ptr, b.xg[1].ptr, dim_i, job_i, dim_i))?;
                c.launch(f, ((nj * bd) as u32, 1), block, 0, kargs!(at[1], nj_i, b.qq[0].ptr, b.qq[1].ptr, b.qq[1].ptr, in_i, job_i, in_i))?;
            }
            c.launch(d.fx.sum, (to.len() as u32, quads(dim)), 256, 0, kargs!(h, b.ys.ptr, at[3], at[4], at[5], at[6], one))?;
        }
        *self = Self::default();
        Ok(())
    }
}

/// A prompt's experts of a layer that come from the disk, a few at a time: while they do, the others are computed.
struct Late<'a> {
    held: &'a ExpertBytes<'a>,
    /// Whom nobody has asked for yet, and one of its tensors; who is on the way.
    line: std::collections::VecDeque<(usize, usize)>,
    coming: Vec<(crate::expert_shelf::Loan, usize, usize)>,
}

impl Late<'_> {
    fn done(&self) -> bool {
        self.line.is_empty() && self.coming.is_empty()
    }

    /// Those that have come since the last time, one at least with `wait`; `held` keeps them from now on.
    fn next(&mut self, wait: bool) -> Res<Vec<usize>> {
        let mut out = Vec::new();
        while self.coming.len() < READ_AHEAD
            && let Some((x, idx)) = self.line.pop_front()
        {
            match self.held.coming(idx, true) {
                Some(l) => self.coming.push((l, x, idx)),
                // there already, or without room in the memory: the page cache serves
                None => out.push(x),
            }
        }
        let there = if wait && out.is_empty() {
            self.held.arrived(&self.coming.iter().map(|l| &l.0).collect::<Vec<_>>())?
        } else {
            (0..self.coming.len()).filter(|&i| self.held.here(self.coming[i].2)).collect()
        };
        for i in there.into_iter().rev() {
            let (_loan, x, idx) = self.coming.swap_remove(i);
            let _ = self.held.get(idx);
            out.push(x);
        }
        Ok(out)
    }
}

/// The routed experts of a prompt's rows after visit `vi`'s attention. Those on the card are queued first; of the others the
/// bus (and idle NVLink helper cards when `n >= 64`) brings the ones with the most rows, while the host computes those with the fewest.
#[allow(clippy::too_many_arguments)]
unsafe fn moe_big(k_all: &mut Cards, bs: &mut [Big], m: &Model, owner: usize, vi: usize, h: u64, n: usize, spent: &mut Spent) -> Res<()> {
    let (cfg, li) = (m.cfg, m.cfg.visits[vi].0);
    let (dim, k) = (cfg.dim, cfg.top_k);
    let (c, at, e) = {
        let d = &k_all.devs[owner];
        match &d.layers[li].as_ref().ok_or(ELSEWHERE)?.ffn {
            FfnD::Moe(m) => (d.c, m.at, m.e),
            FfnD::Dense(m) => return unsafe { glu_big(d.c, d, &mut bs[owner], &m.pair, &m.down, 0.0, h, n) },
        }
    };
    let mut raw = vec![0u8; n * k * 8];
    unsafe {
        let d = &k_all.devs[owner];
        let b = &mut bs[owner];
        let FfnD::Moe(m) = &d.layers[li].as_ref().ok_or(ELSEWHERE)?.ffn else { return Ok(()) };
        c.gemm(true, false, e, n, dim, 1.0, m.router.ptr, dim, b.desk.x.ptr, dim, 0.0, b.logits.ptr, e, Gemm::F32)?;
        let (n_i, e_i, k_i) = (n as i32, e as i32, k as i32);
        c.launch(d.fx.topk, (n.div_ceil(8) as u32, 1), 256, 0, kargs!(b.logits.ptr, m.bias.ptr, n_i, e_i, k_i, cfg.route_scale, b.pidx.ptr, b.pwt.ptr))?;
        let (idx, wt) = raw.split_at_mut(n * k * 4);
        get_async(idx, b.pidx.ptr, c.stream)?;
        get_async(wt, b.pwt.ptr, c.stream)?;
        glu_big(c, d, b, &m.pair, &m.down, m.limit, h, n)?;
    }
    let mut t = std::time::Instant::now();
    c.sync()?;
    lap(&mut t, &mut spent[1]);
    let num = |i: usize| [raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]];
    let mut uses: Vec<Vec<(u32, f32)>> = vec![Vec::new(); e];
    for i in 0..n * k {
        let x = i32::from_le_bytes(num(i)) as usize;
        uses.get_mut(x).ok_or("the router chose nobody")?.push(((i / k) as u32, f32::from_le_bytes(num(n * k + i))));
    }
    let key = at * k_all.devs[owner].places.each;
    let mut lot = Lot::default();
    // an expert in passing is computed from the bytes of the file: a few rows by their own kernels, more of them by cuBLAS
    let plain = {
        let d = &k_all.devs[owner];
        let FfnD::Moe(m) = &d.layers[li].as_ref().ok_or(ELSEWHERE)?.ffn else { return Ok(()) };
        raw_bits(d, m)
    };
    let mark = if plain.is_some() { RAW } else { 0 };
    let mut lot_plain = Lot::default();
    // the experts of many rows: each one's place in the lists
    let most = env("CMF_GLM_MANY").unwrap_or_else(|| many_rows(cfg.dim * cfg.moe_inter)).max(1);
    let least = if plain.is_some() { most.min(STEP + 1) } else { most };
    let (mut rows, mut wts, mut many) = (Vec::with_capacity(n * k * 4), Vec::with_capacity(n * k * 4), vec![None; e]);
    for (x, u) in uses.iter().enumerate().filter(|(_, u)| u.len() >= least) {
        many[x] = Some(rows.len() / 4);
        for &(r, w) in u {
            rows.extend_from_slice(&r.to_le_bytes());
            wts.extend_from_slice(&w.to_le_bytes());
        }
    }
    if !rows.is_empty() {
        let d = &k_all.devs[owner];
        let b = &bs[owner];
        unsafe {
            put_async(b.many.ptr, &rows, c.stream)?;
            put_async(b.many.ptr + (d.rows * k * 4) as u64, &wts, c.stream)?;
        }
    }
    lap(&mut t, &mut spent[2]);
    let (mut here, mut away) = (Vec::new(), Vec::new());
    {
        let d = &mut k_all.devs[owner];
        for (x, u) in uses.iter().enumerate().filter(|(_, u)| !u.is_empty()) {
            // a prompt's rows say less about the answer than its own tokens
            d.places.ask(key + x, u.len() as f32 * PROMPT_USE[usize::from(!d.places.shelved())]);
            match d.places.at(key + x) {
                Some(jobs) => here.push((x, jobs)),
                None => away.push(x),
            }
        }
    }
    let Some(mut p) = k_all.devs[owner].passing.borrow_mut().take() else {
        if !away.is_empty() {
            return Err("experts without a place, and no room for them in passing".into());
        }
        let d = &k_all.devs[owner];
        let b = &bs[owner];
        for (x, jobs) in here {
            unsafe { feed(c, d, b, cfg, &mut lot, jobs, &uses[x], many[x].filter(|_| uses[x].len() >= most), h)? };
        }
        return unsafe { lot.run(c, d, &b.kit, cfg, b.desk.x.ptr, h, None) };
    };
    let went = (|| -> Res<()> {
        // those that have come ahead of their layer, or are still here
        let mut line = std::collections::VecDeque::new();
        away.retain(|&x| match p.ring.find(key + x + mark) {
            Some(at) => {
                line.push_back((x, at));
                false
            }
            None => true,
        });
        let held = ExpertBytes::of(&m.g.model);
        let owner_ids = &k_all.devs[owner].places.ids;
        let owner_shapes = &k_all.devs[owner].places.shapes;
        // those the memory does not have start on their way from the disk
        let mut late = Late { held: &held, line: Default::default(), coming: Vec::new() };
        if held.shelved_any() {
            away.retain(|&x| held.here(owner_ids[key + x][0]) || {
                late.line.push_back((x, owner_ids[key + x][0]));
                false
            });
        }
        let mut ready: std::collections::VecDeque<usize> = late.next(false)?.into();
        away.sort_by_key(|&x| (uses[x].len(), x));
        let counts: Vec<usize> = away.iter().map(|&x| uses[x].len()).collect();
        let max_helpers = env("CMF_GLM_HELPERS").unwrap_or(3);
        let mut helpers: Vec<(f32, usize)> = if max_helpers > 0 && n >= 64 {
            (0..k_all.devs.len())
                .filter(|&j| j != owner && k_all.devs[owner].c.peer_with(k_all.devs[j].c) && k_all.devs[j].rows == k_all.devs[owner].rows)
                .filter_map(|j| {
                    let bus = k_all.devs[j].passing.borrow().as_ref()?.ring.pace.bus;
                    Some((bus, j))
                })
                .collect()
        } else {
            Vec::new()
        };
        helpers.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        helpers.truncate(max_helpers);
        let helper_ids: Vec<usize> = helpers.into_iter().map(|(_, j)| j).collect();
        let max_host_rows = env("CMF_GLM_HOST_MAX_ROWS").unwrap_or(24);
        let eligible = away.partition_point(|&x| uses[x].len() <= max_host_rows);
        let mut share_pace = p.ring.pace;
        if !helper_ids.is_empty() && n >= 64 {
            share_pace.bus /= (helper_ids.len() + 1) as f32;
        }
        let mut own = share_pace.share(&counts[..eligible], usize::MAX, 0.0);
        // the host's rows: where each one lies in its lists
        let mut place = vec![u32::MAX; n];
        let mut asked: Vec<u32> = Vec::new();
        for (i, &x) in away[..own].iter().enumerate() {
            if asked.len() + uses[x].len() > HOSTED {
                own = i;
                break;
            }
            for &(r, _) in &uses[x] {
                if place[r as usize] == u32::MAX {
                    place[r as usize] = asked.len() as u32;
                    asked.push(r);
                }
            }
        }
        let list = (HOSTED * dim * 4) as u64;
        if own > 0 {
            let d = &k_all.devs[owner];
            let b = &bs[owner];
            let to = b.ask.host_mut(HOSTED * dim * 4, asked.len() * 4).ok_or("no room for the host's rows")?;
            to.chunks_exact_mut(4).zip(&asked).for_each(|(t, r)| t.copy_from_slice(&r.to_le_bytes()));
            unsafe { c.launch(d.fx.take, (asked.len() as u32, 1), 256, 0, kargs!(b.desk.x.ptr, b.ask.dev + list, b.ask.dev))? };
            c.record_event(b.asked)?;
        }
        // partition bus-bound experts (descending row count) across owner and NVLink helper cards
        let use_helpers = !helper_ids.is_empty() && (away.len() - own) >= 4;
        let mut active_helpers: Vec<(usize, Vec<usize>)> = Vec::new();
        if use_helpers {
            c.record_event(k_all.devs[owner].gone)?;
            let mut away_bus: Vec<usize> = away[own..].iter().copied().rev().collect();
            let parts = helper_ids.len() + 1;
            let mut owner_bus = Vec::with_capacity(away_bus.len().div_ceil(parts));
            let mut h_lists: Vec<Vec<usize>> = vec![Vec::with_capacity(away_bus.len().div_ceil(parts)); helper_ids.len()];
            for (idx, x) in away_bus.drain(..).enumerate() {
                let slot = idx % parts;
                if slot == 0 {
                    owner_bus.push(x);
                } else {
                    h_lists[slot - 1].push(x);
                }
            }
            for &x in owner_bus.iter().rev() {
                ready.push_front(x);
            }
            for (hi, &j) in helper_ids.iter().enumerate() {
                let list_j = std::mem::take(&mut h_lists[hi]);
                if list_j.is_empty() {
                    continue;
                }
                let mut hp = k_all.devs[j].passing.borrow_mut().take().ok_or("helper card lost its passing ring")?;
                let h_res = (|| -> Res<()> {
                    let _on = CardGuard::enter(k_all.devs[j].c);
                    let jd = &k_all.devs[j];
                    let jb = &bs[j];
                    let ob = &bs[owner];
                    let owner_c = k_all.devs[owner].c;
                    let owner_gone = k_all.devs[owner].gone;
                    let owner_rows = k_all.devs[owner].rows;
                    jd.c.wait_event(owner_gone)?;
                    unsafe {
                        jd.c.copy_from(jb.desk.x.ptr, owner_c, ob.desk.x.ptr, n * dim * 4)?;
                        if !rows.is_empty() {
                            jd.c.copy_from(jb.many.ptr, owner_c, ob.many.ptr, rows.len())?;
                            jd.c.copy_from(jb.many.ptr + (jd.rows * k * 4) as u64, owner_c, ob.many.ptr + (owner_rows * k * 4) as u64, wts.len())?;
                        }
                        cu::memset_d8_async(jb.desk.ya.ptr, 0, n * dim * 4, jd.c.stream).map_err(derr)?;
                    }
                    let mut h_lot = Lot::default();
                    let mut q = std::collections::VecDeque::from(list_j.clone());
                    let mut h_line: Vec<(usize, usize)> = Vec::new();
                    while !q.is_empty() || !h_line.is_empty() {
                        while hp.ring.room() > 0 {
                            let Some(x) = q.pop_front() else { break };
                            let at = hp.ring.bring(jd.c, &hp.fx, &held, key + x, owner_ids[key + x], &owner_shapes[key + x])?.ok_or("no room for an expert in passing")?;
                            h_line.push((x, at));
                        }
                        let now: Vec<(usize, usize)> = h_line.drain(..h_line.len().min(GROUP)).collect();
                        for &(x, at) in &now {
                            hp.ring.meet(jd.c, at)?;
                            unsafe { feed(jd.c, jd, jb, cfg, &mut h_lot, owner_shapes[key + x].jobs(hp.ring.base(at)), &uses[x], many[x], jb.desk.ya.ptr)? };
                        }
                        unsafe { h_lot.run(jd.c, jd, &jb.kit, cfg, jb.desk.x.ptr, jb.desk.ya.ptr, None)? };
                        for (_, at) in now {
                            hp.ring.leave(jd.c, at)?;
                            hp.ring.forget(at);
                        }
                    }
                    jd.c.record_event(jd.gone)?;
                    Ok(())
                })();
                if h_res.is_err() {
                    hp.ring.reset();
                }
                k_all.devs[j].passing.borrow_mut().replace(hp);
                let _on = CardGuard::enter(c);
                h_res?;
                active_helpers.push((j, list_j));
            }
        } else {
            // the ones with the most rows first
            away[own..].iter().for_each(|&x| ready.push_front(x));
        }
        let d = &k_all.devs[owner];
        let b = &bs[owner];
        for (x, jobs) in here {
            unsafe { feed(c, d, b, cfg, &mut lot, jobs, &uses[x], many[x].filter(|_| uses[x].len() >= most), h)? };
        }
        unsafe { lot.run(c, d, &b.kit, cfg, b.desk.x.ptr, h, None)? };
        let bring = |ring: &mut Ring, k: usize| {
            let (ids, shape) = (d.places.ids[k], &d.places.shapes[k]);
            if plain.is_some() { ring.bring_raw(&held, k, ids, shape) } else { ring.bring(c, &p.fx, &held, k, ids, shape) }
        };
        loop {
            // with nothing else to do, until one comes
            ready.extend(late.next(ready.is_empty() && line.is_empty())?);
            while p.ring.room() > 0 {
                let Some(x) = ready.pop_front() else { break };
                let at = bring(&mut p.ring, key + x)?.ok_or("no room for an expert in passing")?;
                line.push_back((x, at));
            }
            if line.is_empty() {
                if late.done() && ready.is_empty() {
                    break;
                }
                continue;
            }
            let now: Vec<(usize, usize)> = line.drain(..line.len().min(GROUP)).collect();
            for &(x, at) in &now {
                p.ring.meet(c, at)?;
                let (shape, base, u) = (&d.places.shapes[key + x], p.ring.base(at), &uses[x]);
                match (shape.raw_jobs(base).filter(|_| plain.is_some()), many[x]) {
                    (Some((jobs, bits)), Some(at)) => unsafe { expert_big(c, d, b, cfg, &jobs, at, u.len(), h, Some(bits))? },
                    (Some((jobs, _)), None) => lot_plain.add(&b.kit, cfg, jobs, u),
                    (None, many) => unsafe { feed(c, d, b, cfg, &mut lot, shape.jobs(base), u, many, h)? },
                }
            }
            unsafe {
                lot.run(c, d, &b.kit, cfg, b.desk.x.ptr, h, None)?;
                lot_plain.run(c, d, &b.kit, cfg, b.desk.x.ptr, h, plain)?;
            }
            for (_, at) in now {
                p.ring.leave(c, at)?;
            }
        }
        // the bus goes on with what the next layer will most likely ask for
        if let Some(FfnD::Moe(next)) = cfg.visits.get(vi + 1).filter(|_| n >= AHEAD).and_then(|&(l, _)| d.layers[l].as_ref()).map(|l| &l.ffn) {
            for k in d.places.absent(next.at * d.places.each, p.ring.room().saturating_sub(GROUP)) {
                if p.ring.holds(k + mark) || !held.here(d.places.ids[k][0]) {
                    continue;
                }
                let Some(at) = bring(&mut p.ring, k)? else { break };
                p.ring.free(at);
            }
        }
        lap(&mut t, &mut spent[3]);
        if own > 0 {
            let Ffn::Moe(moe) = &m.layers[li].ffn else { return Err("a layer without experts".into()) };
            unsafe { cs::cuEventSynchronize(b.asked) }.result().map_err(derr)?;
            let t_host = std::time::Instant::now();
            let xs = b.ask.host_read(0, asked.len() * dim * 4).ok_or("no room for the host's rows")?;
            // SAFETY: plain numbers in a block of the driver's, which begins on a page; the card has written them.
            let xs: &[f32] = unsafe { std::slice::from_raw_parts(xs.as_ptr().cast(), asked.len() * dim) };
            let xs: Vec<&[f32]> = xs.chunks_exact(dim).collect();
            let away_host: Vec<(usize, usize, f32)> = away[..own].iter().flat_map(|&x| uses[x].iter().map(move |&(r, w)| (x, r as usize, w))).collect();
            let out = bs[owner].answer.host_mut(0, asked.len() * dim * 4).ok_or("no room for the host's rows")?;
            // SAFETY: as above; the card reads them only in the launch after this.
            let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<f32>(), asked.len() * dim) };
            crate::glm_loop::host_experts_sum(cfg, moe, &away_host, Some(&place), &xs, out, true)?;
            p.ring.pace.took(counts[..own].iter().copied(), t_host.elapsed().as_secs_f32() * 1e3);
            spent[4] += t_host.elapsed().as_secs_f32() * 1e3;
        }
        // merge NVLink helper contributions back into owner's `h`
        let nd_i = (n * dim) as i32;
        for (j, _) in active_helpers {
            let jd = &k_all.devs[j];
            let ob = &bs[owner];
            let jb = &bs[j];
            c.wait_event(jd.gone)?;
            unsafe {
                c.copy_from(ob.desk.ya.ptr, jd.c, jb.desk.ya.ptr, n * dim * 4)?;
                c.launch(k_all.devs[owner].fx.add, ((n * dim).div_ceil(256) as u32, 1), 256, 0, kargs!(h, ob.desk.ya.ptr, nd_i))?;
            }
        }
        if own > 0 {
            let b = &bs[owner];
            let (count, one) = (b.many.ptr + (k_all.devs[owner].rows * k * 8) as u64, 1f32);
            unsafe { c.launch(k_all.devs[owner].fx.sum, (asked.len() as u32, quads(dim)), 256, 0, kargs!(h, b.answer.dev, b.ask.dev + list, count, count, b.answer.dev + list, one))? };
        }
        Ok(())
    })();
    if went.is_err() {
        p.ring.reset();
    }
    k_all.devs[owner].passing.replace(Some(p));
    went
}

/// An expert's many rows (`n` of them from `at` in the lists of `many`), as [`glu_big`] has a matrix every row goes through; `plain`: as
/// in [`Lot::run`].
#[allow(clippy::too_many_arguments)]
unsafe fn expert_big(c: &Ctx, d: &Dev, b: &Big, cfg: &Cfg, jobs: &[HyJob; 2], at: usize, n: usize, h: u64, plain: Option<[usize; 2]>) -> Res<()> {
    let (dim, inter) = (cfg.dim, cfg.moe_inter);
    let (pair, down) = (Tiles::of_job(&jobs[0], dim, plain.map(|p| p[0])), Tiles::of_job(&jobs[1], inter, plain.map(|p| p[1])));
    let list = |i: usize, at: usize| b.many.ptr + ((d.rows * cfg.top_k * i + at) * 4) as u64;
    let most = LOT.min(ATT * cfg.inter.max(inter) / inter);
    let (in_i, act, lim, one, nul) = (inter as i32, 0i32, jobs[0].lim, 1f32, 0u64);
    for r0 in (0..n).step_by(most) {
        let cn = most.min(n - r0);
        let (cn_i, to, w, count) = (cn as i32, list(0, at + r0), list(1, at + r0), list(2, 0));
        unsafe {
            c.launch(d.fx.rows, (cn as u32, quads(dim)), 256, 0, kargs!(b.desk.x.ptr, to, b.kit.xg[0].ptr, nul))?;
            tmul(c, d, b, &pair, b.kit.xg[0].ptr, (b.yp.ptr, pair.rows), cn, 1.0, 0.0)?;
            c.launch(d.hfx.silu_pair, ((cn * inter).div_ceil(256) as u32, 1), 256, 0, kargs!(b.yp.ptr, b.xh.ptr, in_i, cn_i, act, lim))?;
            tmul(c, d, b, &down, b.xh.ptr, (b.kit.ys.ptr, down.rows), cn, 16.0, 0.0)?;
            c.launch(d.fx.sum, (cn as u32, quads(dim)), 256, 0, kargs!(h, b.kit.ys.ptr, to, count, count, w, one))?;
        }
    }
    Ok(())
}

/// An expert's rows into the batch, which runs whenever it is full; those of `many`, at its place in the lists, at once.
#[allow(clippy::too_many_arguments)]
unsafe fn feed(c: &Ctx, d: &Dev, b: &Big, cfg: &Cfg, lot: &mut Lot, jobs: [HyJob; 2], mut uses: &[(u32, f32)], many: Option<usize>, h: u64) -> Res<()> {
    if let Some(at) = many {
        return unsafe { expert_big(c, d, b, cfg, &jobs, at, uses.len(), h, None) };
    }
    while !uses.is_empty() {
        let room = LOT - lot.src.len();
        let (now, rest) = uses.split_at(room.min(uses.len()));
        lot.add(&b.kit, cfg, jobs, now);
        uses = rest;
        if lot.src.len() == LOT {
            unsafe { lot.run(c, d, &b.kit, cfg, b.desk.x.ptr, h, None)? };
        }
    }
    Ok(())
}

/// Where this thread's time in a prompt goes, in ms: queueing the attention, waiting for the router, sorting its picks, queueing
/// the experts, the host's own experts.
type Spent = [f32; 5];

fn lap(t: &mut std::time::Instant, into: &mut f32) {
    let now = std::time::Instant::now();
    *into += (now - *t).as_secs_f32() * 1e3;
    *t = now;
}

/// The rows of prompts, already in the first card's `h`, through the whole stack: their normed hidden rows are left in the last
/// one's `x`. `b`, `at`: by card.
unsafe fn large(k: &mut Cards, b: &mut [Big], m: &Model, batch: &[(u64, Asked)], at: &[Pass], parts: &[Part], on: &mut On) -> Res<()> {
    let (cfg, none) = (m.cfg, [0u64; 2]);
    let (mut kept, mut spent, mut since) = (0usize, Spent::default(), std::time::Instant::now());
    k.devs.iter().for_each(|d| d.places.due(None, true));
    unsafe {
        for (vi, &(li, cy)) in cfg.visits.iter().enumerate() {
            if all_left(batch) {
                return Err(LEFT.into());
            }
            let (i, was) = (k.of[vi], vi.checked_sub(1).map(|v| k.of[v]));
            let at = &at[i];
            let (c, n) = (k.devs[i].c, at.n);
            if was != Some(i) {
                on.go(c);
                let (d, o) = (&k.devs[i], &b[i].desk);
                if let Some(w) = was {
                    hop((&k.devs[w], &b[w].desk), (d, o), cfg, vi, at, kept)?;
                }
                let l = d.layers[li].as_ref().ok_or(ELSEWHERE)?;
                norm(c, d, cfg, at.h, 0, Some(&l.in_norm), o.x.ptr, none, b[i].x16.ptr, 0, n)?;
            }
            // whoever is being answered does not wait for the end of a prompt
            if STEPS.due(n) {
                between(k, m, &mut since);
                // the steps went over all the cards
                on.go(c);
            }
            let g = k.of[gate_visit(cfg)];
            let d = &k.devs[i];
            if cfg.region > 0 && li == cfg.prelude && cy == 0 {
                keep_start((d, &b[i].desk), (&k.devs[g], &b[g].desk), cfg, at)?;
            }
            let (x, ya, h_ptr) = {
                let bi = &mut b[i];
                let (x, ya) = (bi.desk.x.ptr, bi.desk.ya.ptr);
                let r = reads(d, &bi.desk, cfg, vi, &mut kept);
                let l = d.layers[li].as_ref().ok_or(ELSEWHERE)?;
                let mut t = std::time::Instant::now();
                attend_big(c, d, bi, cfg, l, at, parts, &r)?;
                lap(&mut t, &mut spent[0]);
                norm(c, d, cfg, at.h, ya, Some(&l.post_norm), x, none, bi.x16.ptr, 0, n)?;
                (x, ya, at.h)
            };
            let _ = ya;
            moe_big(k, b, m, i, vi, h_ptr, n, &mut spent)?;
            let bi = &mut b[i];
            let d = &k.devs[i];
            if let Some(FfnD::Moe(m)) = d.layers[li].as_ref().map(|l| &l.ffn).filter(|_| cfg.visits[vi + 1..].iter().all(|v| v.0 != li)) {
                d.places.due(Some(m.at * d.places.each), false);
            }
            let s = after(d, cfg, vi);
            match s.cycle_ends {
                // a stream that leaves is normed where it goes on
                Some((cy, more)) => gate(c, d, &bi.desk, cfg, at.h, cy, more, s.next.unwrap_or(&d.norm), none, bi.x16.ptr, n)?,
                None if s.next.is_some() => norm(c, d, cfg, at.h, 0, s.next, x, none, bi.x16.ptr, 0, n)?,
                None => {}
            }
        }
    }
    let n = at.first().map_or(0, |a| a.n);
    tracing::debug!("glm_loop on CUDA: a prompt's {n} rows, ms: attention queued {:.0}, router awaited {:.0}, picks sorted {:.0}, experts queued {:.0}, the host's {:.0}", spent[0], spent[1], spent[2], spent[3], spent[4]);
    Ok(())
}

/// The rows of `parts`, those of `whose` in `batch`, on their way to the cards: their places and angles to all of them, their
/// embeddings to the first one's stream and to the draft layer. What a pass is on each card; `big`: a prompt's.
fn lay(k: &Cards, big: Option<&[Big]>, cfg: &Cfg, parts: &[Part], batch: &[(u64, Asked)], whose: &[usize], on: &mut On) -> Res<Vec<Pass>> {
    let all = k.devs.iter().enumerate().rev().map(|(i, d)| {
        on.go(d.c);
        lay_on(d.c, big.map_or(&d.few, |b| &b[i].desk), cfg, parts, batch, whose, i == 0)
    });
    let mut all = all.collect::<Res<Vec<_>>>()?;
    all.reverse();
    Ok(all)
}

fn lay_on(c: &Ctx, o: &Desk, cfg: &Cfg, parts: &[Part], batch: &[(u64, Asked)], whose: &[usize], first: bool) -> Res<Pass> {
    let (n, dim) = (parts.iter().map(|p| p.n).sum::<usize>(), cfg.dim);
    let rows = first || o.emb.is_some();
    let (hb, cb, rb) = (if rows { n * dim * 4 } else { 0 }, n * cfg.rope * 4, n * 8);
    let own: Vec<u8> = if o.sr.is_some() { delta::table(parts).into_iter().flat_map(i32::to_le_bytes).collect() } else { Vec::new() };
    let buf = o.up.host_mut(0, hb + cb + 2 * rb + own.len()).ok_or("a pass larger than its room")?;
    let (buf, sr) = buf.split_at_mut(hb + cb + 2 * rb);
    sr.copy_from_slice(&own);
    let (v, at) = buf.split_at_mut(hb + cb);
    // SAFETY: plain numbers in a block of the driver's, which begins on a page; the steps before are through.
    let v = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<f32>(), (hb + cb) / 4) };
    let (rows, cs) = v.split_at_mut(hb / 4);
    fill(batch, whose, rows, cs);
    let (own, drafts) = at.split_at_mut(rb);
    let all = parts.iter().flat_map(|p| (0..p.n).map(move |i| (p, i)));
    for ((p, i), (a, b)) in all.zip(own.chunks_exact_mut(8).zip(drafts.chunks_exact_mut(8))) {
        let pos = (p.pos0 + i) as i32;
        // the draft layer keeps a token at the position before its own; without the hidden row before it, it does not
        let low = if i == 0 && p.before.is_none() { -1 } else { pos - 1 };
        for (to, pos) in [(a, pos), (b, low)] {
            to[..4].copy_from_slice(&(p.base as i32).to_le_bytes());
            to[4..].copy_from_slice(&pos.to_le_bytes());
        }
    }
    unsafe {
        if hb > 0 {
            let to = o.emb.as_ref().map_or(o.h.ptr, |b| b.ptr);
            put_async(to, &buf[..hb], c.stream)?;
            if first && to != o.h.ptr {
                cu::memcpy_dtod_async(o.h.ptr, to, hb, c.stream).map_err(derr)?;
            }
        }
        put_async(o.cs.ptr, &buf[hb..hb + cb], c.stream)?;
        put_async(o.cr.ptr, &buf[hb + cb..hb + cb + rb], c.stream)?;
        put_async(o.mcr.ptr, &buf[hb + cb + rb..], c.stream)?;
        if let Some(to) = &o.sr {
            if sr.len() > to.bytes {
                return Err("a pass of more conversations than its room".into());
            }
            put_async(to.ptr, sr, c.stream)?;
        }
    }
    let sr = o.sr.as_ref().map_or(0, |b| b.ptr);
    let whole = parts.iter().any(|p| p.pos0 / cfg.block < (p.pos0 + p.n) / cfg.block);
    let end = parts.iter().map(|p| p.pos0 + p.n).max().ok_or("a pass of nobody")?;
    Ok(Pass { h: o.h.ptr, cr: o.cr.ptr, cs: o.cs.ptr, sr, sg: sr + (n * 16) as u64, segs: parts.len(), whole, end, n })
}

/// Conversation `seq` with room for `end` positions; `keep`: who must not go for it. None: its caches are not here.
fn sit(k: &mut Cards, cfg: &Cfg, seq: u64, fresh: bool, end: usize, keep: &[u64]) -> Res<Option<usize>> {
    let took = k.seats.take(seq, fresh, end, keep);
    *HELD.lock().unwrap() = k.seats.held();
    let Some((seat, moved)) = took else { return Ok(None) };
    let want = (k.seats.high() + 64).next_multiple_of(KV_STEP).min(k.kv_cap);
    for d in &mut k.devs {
        if d.kv_vm.is_empty() {
            continue;
        }
        let _on = CardGuard::enter(d.c);
        if want > d.kv_mapped {
            d.places.shrink(d.c, d.kv_lacks(want), d.reserve)?;
            d.kv_map_to(want)?;
        } else if fresh && want < d.kv_mapped {
            d.kv_unmap_to(want);
            d.places.grow(d.reserve);
        }
    }
    if fresh {
        (k.talks[seat].hid_at, k.talks[seat].read) = (None, None);
    }
    if let Some(Move { from, to, len }) = moved {
        // a copy must not read what it has written
        let step = if to < from { len.min(from - to) } else { len };
        for d in &k.devs {
            let _on = CardGuard::enter(d.c);
            let keys = d.layers.iter().flatten().chain(d.mtp.iter().map(|m| &m.layer)).filter_map(LayerD::index).map(|i| (i.keys.ptr, cfg.ix_hd * 2));
            for (p, row) in d.banks.iter().filter(|b| b.ptr != 0).map(|b| (b.ptr, (cfg.lora + cfg.rope) * 2)).chain(keys) {
                for i in (0..len).step_by(step.max(1)) {
                    let n = step.min(len - i);
                    unsafe { cu::memcpy_dtod_async(p + ((to + i) * row) as u64, p + ((from + i) * row) as u64, n * row, d.c.stream).map_err(derr)? };
                }
            }
        }
    }
    Ok(Some(seat))
}

fn part(k: &Cards, seat: usize, pos0: usize, n: usize, first: u32) -> Part {
    let t = &k.talks[seat];
    let before = t.hid_at.and_then(|(first, count)| pos0.checked_sub(first + 1).filter(|&r| r < count));
    Part { seat, base: k.seats.base(seat), pos0, n, before, read: t.read == Some((pos0, first)) }
}

/// After a pass, on the last card `d`: its last normed hidden rows are kept, and the draft layer reads the pass's tokens with the
/// hidden rows before them.
unsafe fn read_along(d: &Dev, talks: &mut [Talk], big: Option<&Big>, cfg: &Cfg, at: &Pass, parts: &[Part]) -> Res<()> {
    let (c, o) = (d.c, big.map_or(&d.few, |b| &b.desk));
    let (Some(m), Some(hid), Some(emb), Some(mh)) = (&d.mtp, &o.hid, &o.emb, &o.mh) else { return Ok(()) };
    let (dim, n) = (cfg.dim, at.n);
    let own = d.banks.last().ok_or("no bank")?.ptr;
    let eps = cfg.eps as f32;
    let ml = m.layer.latent().ok_or("a draft layer without keys")?;
    let row = |b: &Buf, r: usize| b.ptr + (r * dim * 4) as u64;
    unsafe {
        cu::memcpy_dtod_async(row(hid, 1), o.x.ptr, n * dim * 4, c.stream).map_err(derr)?;
        let mut r = 0;
        for p in parts {
            let kept = talks[p.seat].hid.as_ref().ok_or("no room for a conversation's rows")?;
            if let Some(b) = p.before {
                cu::memcpy_dtod_async(row(hid, r), row(kept, b), dim * 4, c.stream).map_err(derr)?;
            }
            r += p.n;
            let k = p.n.min(STEP);
            cu::memcpy_dtod_async(kept.ptr, row(&o.x, r - k), k * dim * 4, c.stream).map_err(derr)?;
        }
        let mut r0 = usize::from(parts.len() == 1 && (parts[0].read || parts[0].before.is_none()));
        while r0 < n {
            let cn = (n - r0).min(if n > STEP { ATT } else { STEP });
            let (e, h) = (row(emb, r0), row(hid, r0));
            let (nul, r_i) = (0u64, r0 as i32);
            if n > STEP {
                let b = big.ok_or("a prompt without its room")?;
                let pair = b.pair16.as_ref().ok_or("a prompt without its room")?;
                c.launch(d.fx.pair, (2, cn as u32), RT, 0, kargs!(e, h, m.enorm.ptr, m.hnorm.ptr, eps, nul, nul, pair.ptr))?;
                wmul(c, d, b, &m.eh, pair.ptr, mh.ptr, cn, 1.0, 0.0)?;
                norm(c, d, cfg, mh.ptr, 0, Some(&m.layer.in_norm), 0, [0; 2], b.x16.ptr, 0, cn)?;
                wmul(c, d, b, &ml.kva, b.x16.ptr, o.ykv.ptr, cn, 1.0, 0.0)?;
                if let Some(i) = &ml.ix {
                    wmul(c, d, b, &i.wk, b.x16.ptr, o.yk.ptr, cn, 1.0, 0.0)?;
                }
            } else {
                c.launch(d.fx.pair, (2, cn as u32), RT, 0, kargs!(e, h, m.enorm.ptr, m.hnorm.ptr, eps, m.pair[0].ptr, m.pair[1].ptr, nul))?;
                m.set_eh.run(c, &d.hfx, &Planes { p0: m.pair[0].ptr, p1: m.pair[1].ptr, p2: m.pair[1].ptr, stride: 2 * dim }, 2 * dim, cn)?;
                norm(c, d, cfg, mh.ptr, 0, Some(&m.layer.in_norm), 0, [d.p[0].ptr, d.p[1].ptr], 0, 0, cn)?;
                let px = d.px(dim);
                ml.set_a.run(c, &d.hfx, &px, dim, cn)?;
                if let Some(i) = &ml.ix {
                    i.set_k.run(c, &d.hfx, &px, dim, cn)?;
                }
            }
            let (yk, iw, ib, keys) = ml.ix.as_ref().map_or((0, 0, 0, 0), |i| (o.yk.ptr, i.kn_w.ptr, i.kn_b.ptr, i.keys.ptr));
            let blocks = 2 + u32::from(yk != 0);
            // the angles of the rows' tokens; the bank a position before them
            c.launch(d.fx.lat, (blocks, cn as u32), 256, 0, kargs!(nul, ml.qn.ptr, nul, nul, nul, o.ykv.ptr, ml.kvn.ptr, own, yk, iw, ib, keys, at.cs, o.mcr.ptr, eps, r_i))?;
            r0 += cn;
        }
    }
    for p in parts {
        let k = p.n.min(STEP);
        (talks[p.seat].hid_at, talks[p.seat].read) = (Some((p.pos0 + p.n - k, k)), None);
    }
    Ok(())
}

/// The heat of what a pass asked for in the visits of card `d`, and the experts it asked for in vain on their way.
fn settle(d: &mut Dev, cfg: &Cfg, visits: impl Iterator<Item = usize>, n: usize, tokens: usize, model: &CmfModel) -> Res<()> {
    let c = d.c;
    if d.places.all() {
        return Ok(());
    }
    let mut missed = Vec::new();
    for vi in visits {
        let l = match cfg.visits.get(vi) {
            Some(&(li, _)) => d.layers[li].as_ref().ok_or(ELSEWHERE)?,
            None => &d.mtp.as_ref().ok_or("no draft layer")?.layer,
        };
        let FfnD::Moe(m) = &l.ffn else { continue };
        let key = m.at * d.places.each;
        for (e, _) in told_of(c, d, &d.told, vi * TOLD, n * cfg.top_k)? {
            let x = key + if e < 0 { !e } else { e } as usize;
            d.places.ask(x, 1.0);
            if e < 0 {
                missed.push(x);
            }
        }
    }
    d.places.turn(c, model, tokens, &mut missed)
}

/// The head over the first `n` rows of the planes, their logits on their way to the host.
unsafe fn say(d: &Dev, cfg: &Cfg, n: usize) -> Res<()> {
    let c = d.c;
    unsafe {
        d.head_set.as_ref().ok_or("no head on this card")?.run(c, &d.hfx, &d.px(cfg.dim), cfg.dim, n)?;
        get_async(d.out.host_mut(0, n * d.vocab * 4).ok_or("no room for the logits")?, d.logits.ptr, c.stream)
    }
}

fn said(d: &Dev, r0: usize, n: usize) -> Res<Vec<f32>> {
    let b = d.out.host_read(r0 * d.vocab * 4, n * d.vocab * 4).ok_or("no room for the logits")?;
    // SAFETY: plain numbers in a block of the driver's, which begins on a page.
    Ok(unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<f32>(), n * d.vocab) }.to_vec())
}

/// Those of `batch` whose caches are here, or have a seat from now on, and which these are. One that has lost its seat is told
/// so, and reads its text again.
fn seated(k: &mut Cards, cfg: &Cfg, batch: &[(u64, Asked)]) -> Res<(Vec<Part>, Vec<usize>)> {
    let keep: Vec<u64> = batch.iter().map(|b| b.1.seq).chain(k.reading.iter().copied()).collect();
    let (mut parts, mut whose) = (Vec::new(), Vec::new());
    for (i, (_, s)) in batch.iter().enumerate() {
        if let Some(seat) = sit(k, cfg, s.seq, s.pos0 == 0, s.end, &keep)? {
            if !k.stands.go(&k.devs, cfg, seat, s.pos0)? {
                // its keys alone are no use
                k.seats.leave(s.seq);
                *HELD.lock().unwrap() = k.seats.held();
                continue;
            }
            parts.push((seat, s.pos0, s.n, s.first));
            whose.push(i);
        }
    }
    // where their caches begin, when all of them sit
    Ok((parts.into_iter().map(|(seat, pos0, n, first)| part(k, seat, pos0, n, first)).collect(), whose))
}

/// The rows of `whose` in `batch`, one conversation's after another's; no `rows`: their angles alone.
fn fill(batch: &[(u64, Asked)], whose: &[usize], mut rows: &mut [f32], mut cs: &mut [f32]) {
    for &i in whose {
        let s = &batch[i].1;
        let wanted = if rows.is_empty() { 0 } else { s.rows.len() };
        let (a, r) = std::mem::take(&mut rows).split_at_mut(wanted);
        a.copy_from_slice(&s.rows[..a.len()]);
        let (b, q) = std::mem::take(&mut cs).split_at_mut(s.cs.len());
        b.copy_from_slice(&s.cs);
        (rows, cs) = (r, q);
    }
}

fn steps(k: &mut Cards, m: &Model, batch: &[(u64, Asked)]) -> Res<Vec<Said>> {
    let cfg = m.cfg;
    let mut out: Vec<Said> = batch.iter().map(|_| Err(No::Seat)).collect();
    let (parts, whose) = seated(k, cfg, batch)?;
    if parts.is_empty() {
        return Ok(out);
    }
    let mut on = On(None);
    let at = lay(k, None, cfg, &parts, batch, &whose, &mut on)?;
    for d in &mut k.devs {
        d.seq = d.seq.wrapping_add(1).max(1);
    }
    let (d, last) = (k.devs.last().ok_or("no card")?, at.last().ok_or("no card")?);
    unsafe {
        small(k, m.layers, cfg, &at, &mut on)?;
        say(d, cfg, last.n)?;
        read_along(d, &mut k.talks, None, cfg, last, &parts)?;
    }
    for (&i, p) in whose.iter().zip(&parts) {
        k.stands.went(&k.devs, cfg, p.seat, p.pos0 + p.n, batch[i].1.mark)?;
    }
    on.go(d.c);
    // the last card waited for the others
    d.c.sync()?;
    let mut r = 0;
    for (&i, p) in whose.iter().zip(&parts) {
        r += p.n;
        let want = batch[i].1.want;
        out[i] = Ok(said(d, r - want, want)?);
    }
    for (i, d) in k.devs.iter_mut().enumerate() {
        on.go(d.c);
        settle(d, cfg, (0..cfg.visits.len()).filter(|&vi| k.of[vi] == i), last.n, parts.len(), &m.g.model)?;
    }
    if let Some(kept) = crate::expert_shelf::of(m.g.model.uid()) {
        kept.shelf.turn(parts.len());
    }
    Ok(out)
}

/// Parts of the prompts of some conversations.
fn read(k: &mut Cards, m: &Model, batch: &[(u64, Asked)]) -> Res<Vec<Said>> {
    let cfg = m.cfg;
    let mut out: Vec<Said> = batch.iter().map(|_| Err(No::Seat)).collect();
    let (parts, whose) = seated(k, cfg, batch)?;
    if parts.is_empty() {
        return Ok(out);
    }
    let mut big = k.devs.iter_mut().filter_map(|d| d.big.take()).collect::<Vec<_>>();
    if big.len() < k.devs.len() {
        return Err("a prompt without its room".into());
    }
    k.reading = whose.iter().map(|&i| batch[i].1.seq).collect();
    let ran = (|| {
        let mut on = On(None);
        for (d, b) in k.devs.iter_mut().zip(big.iter_mut()) {
            on.go(d.c);
            d.places.shrink(d.c, b.lacks(), d.reserve)?;
            b.map(d.c, d.rows * cfg.top_k * 8)?;
        }
        let at = lay(k, Some(&big), cfg, &parts, batch, &whose, &mut on)?;
        let (mut r, mut told) = (0, 0);
        let went = unsafe { large(k, &mut big, m, batch, &at, &parts, &mut on) };
        k.devs.iter().for_each(|d| d.places.due(None, false));
        if went.as_ref().is_err_and(|e| e == LEFT) {
            // what the layers before have begun runs out, and the cards are as after a whole pass
            for d in &mut k.devs {
                on.go(d.c);
                d.c.sync()?;
                d.places.turn(d.c, &m.g.model, 0, &mut Vec::new())?;
            }
        }
        went?;
        let (d, at) = (k.devs.last().ok_or("no card")?, at.last().ok_or("no card")?);
        unsafe {
            // the last rows of each, side by side
            for (&i, p) in whose.iter().zip(&parts) {
                r += p.n;
                let want = batch[i].1.want;
                if want > 0 {
                    let (from, to) = (((r - want) * cfg.dim * 4) as u64, (told * cfg.dim * 2) as u64);
                    norm(d.c, d, cfg, at.h + from, 0, Some(&d.norm), 0, [d.p[0].ptr + to, d.p[1].ptr + to], 0, 0, want)?;
                    told += want;
                }
            }
            if told > 0 {
                say(d, cfg, told)?;
            }
            read_along(d, &mut k.talks, big.last(), cfg, at, &parts)?;
        }
        for (&i, p) in whose.iter().zip(&parts) {
            k.stands.went(&k.devs, cfg, p.seat, p.pos0 + p.n, batch[i].1.mark)?;
        }
        on.go(d.c);
        // the last card waited for the others
        d.c.sync()?;
        let mut told = 0;
        for &i in &whose {
            let want = batch[i].1.want;
            out[i] = Ok(if want > 0 { said(d, told, want)? } else { Vec::new() });
            told += want;
        }
        for d in &mut k.devs {
            on.go(d.c);
            d.places.turn(d.c, &m.g.model, 0, &mut Vec::new())?;
        }
        Ok(())
    })();
    k.reading.clear();
    for (d, b) in k.devs.iter_mut().zip(big.iter_mut()) {
        if b.vm.is_some() {
            let _on = CardGuard::enter(d.c);
            let _ = d.c.sync();
            b.unmap();
            d.places.grow(d.reserve);
        }
    }
    k.devs.iter_mut().zip(big).for_each(|(d, b)| d.big = Some(b));
    ran.map(|()| out)
}

/// `f` with the kernels' times of a call of `n` rows, where `CMF_GLM_PROF` says so.
fn under<T>(n: usize, pos0: usize, f: impl FnOnce() -> T) -> T {
    let timed = timed(n);
    if timed {
        super::super::kt_start();
    }
    let v = f();
    if timed {
        super::super::kt_stop_as(&format!("glm_loop cuda, {n} rows at {pos0}"));
    }
    v
}

impl Stack for Cards {
    const NAME: &'static str = "glm_loop on CUDA";

    fn build(m: &Model) -> Res<Self> {
        build_all(m.g, m.layers, m.cfg)
    }

    fn seats(&mut self) -> &mut Seats {
        &mut self.seats
    }

    fn rows(&self) -> usize {
        self.devs.iter().map(|d| d.rows).min().unwrap_or(STEP)
    }

    fn steps(&mut self, m: &Model, batch: &[(u64, Asked)]) -> Res<Vec<Said>> {
        under(batch.iter().map(|b| b.1.n).sum(), batch[0].1.pos0, || steps(self, m, batch))
    }

    fn read(&mut self, m: &Model, batch: &[(u64, Asked)]) -> Res<Vec<Said>> {
        under(batch.iter().map(|b| b.1.n).sum(), batch[0].1.pos0, || read(self, m, batch))
    }

    fn uses(&self) -> [u64; 2] {
        self.devs.iter().fold([0; 2], |n, d| [n[0] + d.places.seen[0], n[1] + d.places.seen[1]])
    }

    fn rest(&mut self) {
        for d in &self.devs {
            let _on = CardGuard::enter(d.c);
            let _ = d.c.sync();
        }
    }
}

/// `ids` at `pos0` of sequence `seq`; the logits of the last `want` rows (at most [`STEP`]). False: the card has not run them.
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu_cuda) fn forward(g: &Globals, layers: &[Layer], cfg: &Cfg, seq: u64, ids: &[u32], pos0: usize, want: usize, logits: &mut Vec<f32>, pics: Option<&Media>) -> Result<(), No> {
    if !super::super::enabled() {
        return Err(No::Card);
    }
    CARD.forward(&Model { g, layers, cfg, pics }, seq, ids, pos0, want, logits)
}

/// `CMF_GLM_PROF=N`: the time of every kernel of each prompt and of each Nth call of a few rows. It slows the call down.
fn timed(n: usize) -> bool {
    static EACH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let each = *EACH.get_or_init(|| env("CMF_GLM_PROF").unwrap_or(0));
    each > 0 && (n > STEP || CALLS.fetch_add(1, Ordering::Relaxed) % each == each - 1)
}

/// What the draft layer expects after `token`, which stands at `pos` and has not been read: up to `k` tokens with their
/// chances, as long as `go_on` says so after each.
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu_cuda) fn draft(g: &Globals, layers: &[Layer], cfg: &Cfg, seq: u64, token: u32, pos: usize, k: usize, pics: Option<&Media>, mut go_on: impl FnMut(&[(u32, f32)]) -> bool) -> Vec<(u32, f32)> {
    let mut out = Vec::new();
    if pos == 0 || pos + k >= context() || !super::super::enabled() {
        return out;
    }
    let moe = g.mtp.as_ref().and_then(|m| if let Ffn::Moe(m) = &m.layer.ffn { Some(m) } else { None });
    let ran = CARD.draft(&Model { g, layers, cfg, pics }, seq, |cards| {
        if cards.devs.last().is_none_or(|d| d.mtp.is_none()) {
            return Ok(());
        }
        let Some(seat) = sit(cards, cfg, seq, false, pos + k, &[seq])? else { return Ok(()) };
        let p = part(cards, seat, pos, 1, token);
        let Some(row) = p.before else { return Ok(()) };
        let d = cards.devs.last_mut().ok_or("no card")?;
        let _on = CardGuard::enter(d.c);
        let hid = cards.talks[seat].hid.as_ref().ok_or("no draft layer")?.ptr + (row * cfg.dim * 4) as u64;
        let mut now = token;
        for j in 0..k.min(STEP - 1) {
            let last = unsafe { draft_step(d, g, cfg, now, pos, j, (hid, p.base), pics, moe)? };
            out.push(last);
            now = last.0;
            if !go_on(&out) {
                break;
            }
        }
        cards.talks[seat].read = out.first().map(|_| (pos, token));
        Ok(())
    });
    if !ran {
        out.clear();
    }
    out
}

/// One token of the draft layer: from `token` at `pos + j` and the hidden row before it (the stack's, then its own).
#[allow(clippy::too_many_arguments)]
unsafe fn draft_step(d: &mut Dev, g: &Globals, cfg: &Cfg, token: u32, pos: usize, j: usize, (hid, base): (u64, usize), pics: Option<&Media>, moe: Option<&Moe>) -> Res<(u32, f32)> {
    let (c, dim) = (d.c, cfg.dim);
    d.seq = d.seq.wrapping_add(1).max(1);
    let vi = cfg.visits.len();
    let all = d.places.all();
    {
        let (m, o) = (d.mtp.as_ref().ok_or("no draft layer")?, &d.few);
        let (mh, emb) = (o.mh.as_ref().ok_or("no draft layer")?.ptr, o.emb.as_ref().ok_or("no draft layer")?);
        let (hb, cb) = (dim * 4, cfg.rope * 4);
        let buf = o.up.host_mut(0, hb + cb + 8).ok_or("no room for a token")?;
        // SAFETY: plain numbers in a block of the driver's, which begins on a page; the step before is through.
        let v = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<f32>(), dim + cfg.rope) };
        g.embed.row_f32(token as usize, &mut v[..dim]);
        crate::glm_loop::turns(cfg, crate::glm_loop::place_of(pics, pos + j), &mut v[dim..]);
        // its keys lie at the position of the hidden row
        let row = pos + j - 1;
        buf[hb + cb..hb + cb + 4].copy_from_slice(&(base as i32).to_le_bytes());
        buf[hb + cb + 4..hb + cb + 8].copy_from_slice(&(row as i32).to_le_bytes());
        let own = d.banks.last().ok_or("no bank")?.ptr;
        let at = Pass { h: mh, cr: o.mcr.ptr, cs: o.cs.ptr, sr: 0, sg: 0, segs: 1, whole: false, end: row + 1, n: 1 };
        let (eps, nul) = (cfg.eps as f32, 0u64);
        let p = [d.p[0].ptr, d.p[1].ptr];
        let host = moe.filter(|_| !all);
        unsafe {
            put_async(emb.ptr, &buf[..hb], c.stream)?;
            put_async(o.cs.ptr, &buf[hb..hb + cb], c.stream)?;
            put_async(o.mcr.ptr, &buf[hb + cb..hb + cb + 8], c.stream)?;
            // the first draft's hidden row is the stack's, the others' the layer's own, left in x
            let h = if j == 0 { hid } else { o.x.ptr };
            c.launch(d.fx.pair, (2, 1), RT, 0, kargs!(emb.ptr, h, m.enorm.ptr, m.hnorm.ptr, eps, m.pair[0].ptr, m.pair[1].ptr, nul))?;
            m.set_eh.run(c, &d.hfx, &Planes { p0: m.pair[0].ptr, p1: m.pair[1].ptr, p2: m.pair[1].ptr, stride: 2 * dim }, 2 * dim, 1)?;
            norm(c, d, cfg, mh, 0, Some(&m.layer.in_norm), o.x.ptr, p, 0, 0, 1)?;
            attend(c, d, cfg, &m.layer, &at, &Reads { own, first: None, picks: o.picks[0].ptr, choose: true })?;
            norm(c, d, cfg, mh, o.ya.ptr, Some(&m.layer.post_norm), o.x.ptr, p, 0, if host.is_some() { d.hx.dev } else { 0 }, 1)?;
            ffn(c, d, cfg, &m.layer, &at, vi, Some(&m.norm), host)?;
            d.head_set.as_ref().ok_or("no head on this card")?.run(c, &d.hfx, &d.px(dim), dim, 1)?;
            let vocab = d.vocab as i32;
            c.launch(d.fx.pick, (1, 1), 1024, 0, kargs!(d.logits.ptr, vocab, d.picked.ptr))?;
            get_async(d.out.host_mut(0, 8).ok_or("no room for a draft")?, d.picked.ptr, c.stream)?;
        }
    }
    c.sync()?;
    let b = d.out.host_read(0, 8).ok_or("no room for a draft")?;
    let got = (u32::from_le_bytes([b[0], b[1], b[2], b[3]]), f32::from_le_bytes([b[4], b[5], b[6], b[7]]));
    settle(d, cfg, std::iter::once(vi), 1, 0, &g.model)?;
    Ok(got)
}

pub(in crate::gpu_cuda) fn holds(seq: u64) -> bool {
    held(seq)
}

/// Uses of experts, uses the host computed, experts brought since the start; places and experts.
pub(in crate::gpu_cuda) fn stats() -> Option<([u64; 3], usize, usize)> {
    CARD.look(|k| {
        k.devs.iter().fold(([0; 3], 0, 0), |(seen, slots, all), d| {
            let p = &d.places;
            ([0, 1, 2].map(|i| seen[i] + p.seen[i]), slots + p.slots(), all + p.count())
        })
    })
}
