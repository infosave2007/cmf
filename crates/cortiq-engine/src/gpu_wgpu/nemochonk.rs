//! Mistral 5 / NemoChonk (`mistral_large5`) on wgpu (Vulkan / DX12 / Metal).
//! Resident when every expert fits in VRAM (one `queue.submit` per call);
//! streams routed experts through an LRU `Bank` when experts exceed VRAM.

use super::Ctx;
use crate::nemochonk::{Cfg, FfnBlock, Globals, Layer, Mixer};
use crate::qtensor::QTensor;
use cortiq_core::{CmfModel, TensorDtype};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

pub(crate) mod glm_loop;
mod tiles;

type Res<T> = Result<T, String>;

const STACK: &str = include_str!("stack.wgsl");
const SRC: &str = include_str!("nemochonk.wgsl");
const PW: usize = 128; // u32 words per uniform slot (512 bytes)
const PAGE: u64 = 4096;
const FULL: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
enum K {
    Mv,
    Mv4,
    WideInit,
    WideReadNorm,
    WideReadNorm2,
    WideWrite,
    ClampedRelu2,
    AddVec,
    GdpConvSilu,
    GdpConvSiluQkv,
    GdpScan,
    LayerNorm,
    DsaKvPut,
    DsaIscore,
    DsaIsel,
    DsaAttn,
    MoeTopk,
    MoeExp,
    MoeCombineNorm,
    CopyRows,
    RmsNorm,
    ArgPart,
    ArgAll,
    // one codec each, with subgroups (`row_kernels`)
    MvQ4,
    Mv4Q4,
    MvQ8,
    Mv4Q8,
    MvF32,
    MoeW1Q4,
    MoeW2Q4,
}

const KERNELS: usize = 30;
/// The last kernels of the list, built only for a card with subgroups of 32.
const SG_KERNELS: usize = 7;
const ENTRY: [&str; KERNELS] = [
    "mv",
    "mv4",
    "wide_init",
    "wide_read_norm",
    "wide_read_norm2",
    "wide_write",
    "clamped_relu2",
    "add_vec",
    "gdp_conv_silu",
    "gdp_conv_silu_qkv",
    "gdp_scan",
    "layernorm",
    "dsa_kv_put",
    "dsa_iscore",
    "dsa_isel",
    "dsa_attn",
    "moe_topk",
    "moe_exp",
    "moe_combine_norm",
    "copy_rows",
    "rms_norm",
    "arg_part",
    "arg_all",
    "mv_q4",
    "mv4_q4",
    "mv_q8",
    "mv4_q8",
    "mv_f32",
    "moe_w1_q4",
    "moe_w2_q4",
];

fn bmax() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CMF_NC_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(64, |n| n.clamp(1, 256))
    })
}

fn prof_on() -> bool {
    std::env::var("CMF_NC_PROF").as_deref() == Ok("1")
}

struct Prof {
    q: wgpu::QuerySet,
    buf: wgpu::Buffer,
    stage: wgpu::Buffer,
    cap: u32,
    ms: [f64; KERNELS],
    calls: u64,
    rows: u64,
}

impl Prof {
    fn new(c: &Ctx) -> Option<Self> {
        if !prof_on()
            || !c
                .device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
        {
            return None;
        }
        let cap = 4096u32;
        let mk = |u| {
            c.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nc-ts"),
                size: cap as u64 * 8,
                usage: u,
                mapped_at_creation: false,
            })
        };
        Some(Self {
            q: c.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("nc-ts"),
                ty: wgpu::QueryType::Timestamp,
                count: cap,
            }),
            buf: mk(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            stage: mk(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
            cap,
            ms: [0.0; KERNELS],
            calls: 0,
            rows: 0,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct At {
    seg: u32,
    w: u32, // 16-byte word offset in segment
}

#[derive(Clone, Copy, Debug)]
struct Mat {
    at: At,
    rows: usize,
    cols: usize,
    kind: u32, // 0=Q4TiledP, 1=Q2TiledP, 2=F32, 3=Q8_2f
}

fn dtype(t: &QTensor) -> Option<TensorDtype> {
    Some(t.model_arc()?.tensors.get(t.model_idx()?)?.dtype)
}

fn mat_kind(t: &QTensor) -> Option<u32> {
    if t.cols() % 32 != 0 {
        return None;
    }
    match dtype(t)? {
        TensorDtype::Q4TiledP => Some(0),
        TensorDtype::Q2TiledP => Some(1),
        TensorDtype::Q8_2f => Some(3),
        TensorDtype::F32 | TensorDtype::Bf16 | TensorDtype::F16 => Some(2),
        _ => None,
    }
}

fn mat_bytes(kind: u32, rows: usize, cols: usize) -> u64 {
    let gpr = cols / 32;
    let b = match kind {
        0 => rows * gpr * 16 + rows * 4 + rows * (gpr * 5).div_ceil(8),
        1 => rows * gpr * 8 + rows * 4 + rows * (gpr * 5).div_ceil(8),
        2 => rows * cols * 4,
        3 => rows * cols + rows * 2 + cols * 2,
        _ => 0,
    };
    b as u64
}

enum Put {
    Tensor(usize),
    /// a tensor of the draft layer's own file
    Draft(usize),
    Data(Vec<f32>),
}

struct Lay {
    cap: u64,
    seg: u32,
    off: u64,
    puts: Vec<(u32, u64, Put)>,
    /// the tensors laid out now are the draft layer's
    draft: bool,
}

impl Lay {
    fn take(&mut self, bytes: u64) -> Res<At> {
        let bytes = bytes.next_multiple_of(256);
        if bytes > self.cap {
            return Err(format!("weight of {} MB exceeds max storage binding", bytes >> 20));
        }
        if self.off + bytes > self.cap {
            self.seg += 1;
            self.off = 0;
        }
        let at = At {
            seg: self.seg,
            w: (self.off / 16) as u32,
        };
        self.off += bytes;
        Ok(at)
    }

    fn data(&mut self, v: Vec<f32>) -> Res<At> {
        let at = self.take((v.len() * 4) as u64)?;
        self.puts.push((at.seg, at.w as u64 * 16, Put::Data(v)));
        Ok(at)
    }

    fn vec(&mut self, v: &[f32]) -> Res<At> {
        self.data(v.to_vec())
    }

    fn f32_mat(&mut self, vals: &[f32], rows: usize, cols: usize) -> Res<Mat> {
        if cols % 4 != 0 {
            return Err(format!("f32 matrix has {cols} cols (not % 4)"));
        }
        Ok(Mat {
            at: self.vec(vals)?,
            rows,
            cols,
            kind: 2,
        })
    }

    fn qt(&mut self, t: &QTensor) -> Res<Mat> {
        let Some(kind) = mat_kind(t) else {
            // Fallback to F32 upload
            let (r, c) = (t.rows(), t.cols());
            let mut v = vec![0f32; r * c];
            for (i, row) in v.chunks_mut(c).enumerate() {
                t.row_f32(i, row);
            }
            return self.f32_mat(&v, r, c);
        };
        if kind == 2 {
            let (r, c) = (t.rows(), t.cols());
            let mut v = vec![0f32; r * c];
            for (i, row) in v.chunks_mut(c).enumerate() {
                t.row_f32(i, row);
            }
            return self.f32_mat(&v, r, c);
        }
        let at = self.take(mat_bytes(kind, t.rows(), t.cols()))?;
        self.tensor(at, 0, t)?;
        Ok(Mat {
            at,
            rows: t.rows(),
            cols: t.cols(),
            kind,
        })
    }

    /// The bytes of `t` go to `off` bytes behind `at`.
    fn tensor(&mut self, at: At, off: u64, t: &QTensor) -> Res<()> {
        let idx = t.model_idx().ok_or("weight outside CMF file")?;
        let put = if self.draft { Put::Draft(idx) } else { Put::Tensor(idx) };
        self.puts.push((at.seg, at.w as u64 * 16 + off, put));
        Ok(())
    }

    fn dsa(&mut self, d: &crate::nemochonk::DsaLayer, cfg: &Cfg, ctx: usize, take_s: &mut dyn FnMut(usize) -> u32) -> Res<DsaD> {
        let kv8 = cfg.mqa_kv_heads * cfg.mqa_hd / 8;
        let indexer = match &d.indexer {
            Some(ix) => Some(IndexerD {
                wq_b: self.qt(&ix.wq_b)?,
                wk: self.f32_mat(&ix.wk, cfg.ix_hd, cfg.dim)?,
                weights_proj: self.f32_mat(&ix.weights_proj, cfg.ix_nh, cfg.dim)?,
                q_in_norm_w: self.vec(&ix.q_in_norm_w)?,
                q_in_norm_b: self.vec(&ix.q_in_norm_b)?,
                k_norm_w: self.vec(&ix.k_norm_w)?,
                k_norm_b: self.vec(&ix.k_norm_b)?,
                ik_cache: take_s(ctx * (cfg.ix_hd / 8)),
            }),
            None => None,
        };
        Ok(DsaD {
            wq: self.qt(&d.wq)?,
            wk: self.qt(&d.wk)?,
            wv: self.qt(&d.wv)?,
            wo: self.qt(&d.wo)?,
            indexer,
            use_sparse: d.use_sparse,
            k_cache: take_s(ctx * kv8),
            v_cache: take_s(ctx * kv8),
        })
    }

    /// Mistral's draft layer (`.mtp.cmf`), all of its experts included; and the places and widths of the experts.
    fn draft_layer(
        &mut self,
        h: &crate::nemochonk::MtpHead,
        cfg: &Cfg,
        ctx: usize,
        take_s: &mut dyn FnMut(usize) -> u32,
    ) -> Res<(DraftD, Vec<u32>, Vec<u32>)> {
        self.draft = true;
        let m = &h.moe;
        let mut places = vec![FULL; cfg.num_experts];
        let mut widths = vec![0u32; cfg.num_experts];
        let mut q4 = true;
        for (e, [w1, w2]) in m.experts.iter().enumerate() {
            let (Some(k1 @ (0 | 1 | 3)), Some(k2 @ (0 | 1 | 3))) = (mat_kind(w1), mat_kind(w2)) else {
                return Err(format!("draft layer, expert {e}: must be Q4TiledP, Q2TiledP, or Q8_2f"));
            };
            q4 &= (k1, k2) == (0, 0);
            let first = mat_bytes(k1, w1.rows(), cfg.latent_dim).next_multiple_of(16);
            self.off = self.off.next_multiple_of(PAGE);
            let at = self.take(first + mat_bytes(k2, cfg.latent_dim, w2.cols()))?;
            self.tensor(at, 0, w1)?;
            self.tensor(at, first, w2)?;
            places[e] = place(at.seg, at.w as u64 * 16, k1, k2);
            widths[e] = w1.rows() as u32;
        }
        let d = DraftD {
            norm_e: self.vec(&h.norm_e)?,
            norm_h: self.vec(&h.norm_h)?,
            linear: self.qt(&h.linear)?,
            attn_norm: self.vec(&h.attn_norm)?,
            dsa: self.dsa(&h.dsa, cfg, ctx, take_s)?,
            ffn_norm: self.vec(&h.ffn_norm)?,
            gate: self.f32_mat(&m.gate, cfg.num_experts, cfg.dim)?,
            bias: self.vec(&m.router_biases)?,
            down: self.qt(&m.down)?,
            up: self.qt(&m.up)?,
            moe_norm: self.vec(&m.norm)?,
            shared: [self.qt(&m.shared[0])?, self.qt(&m.shared[1])?],
            norm: self.vec(&h.norm)?,
            q4,
            tab_u: 0,
            width_u: 0,
            at: DraftAt::default(),
            pos: 0,
            len: 0,
        };
        self.draft = false;
        Ok((d, places, widths))
    }
}

/// Mistral's draft layer on the card. It takes pairs (the main model's last hidden row at a position, the embedding of the
/// token after it); those of tokens that were accepted wait (`len` of them, from position `pos` on) for the next draft.
struct DraftD {
    norm_e: At,
    norm_h: At,
    linear: Mat,
    attn_norm: At,
    dsa: DsaD,
    ffn_norm: At,
    gate: Mat,
    bias: At,
    down: Mat,
    up: Mat,
    moe_norm: At,
    shared: [Mat; 2],
    norm: At,
    q4: bool,
    tab_u: u32,
    width_u: u32,
    at: DraftAt,
    pos: usize,
    len: usize,
}

/// Its places in `A` (vec4) and `U`.
#[derive(Clone, Copy, Default)]
struct DraftAt {
    /// both inputs, normalized, side by side
    cat: u32,
    h: u32,
    out: u32,
    /// the main model's hidden row at the last position it has seen
    last: u32,
    wait_h: u32,
    wait_e: u32,
    arg_tmp: u32,
    arg: u32,
}

/// Pairs that may wait for the draft layer.
const DRAFT_WAIT: usize = 256;

fn place(seg: u32, off: u64, k1: u32, k2: u32) -> u32 {
    ((off / PAGE) as u32 & 0xFFFFF) | (seg << 20) | ((k1 & 3) << 28) | ((k2 & 3) << 30)
}

fn admits(g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<()> {
    let ok = cfg.dim % 32 == 0
        && cfg.hidden_dim % 32 == 0
        && g.lm_head.rows() % 4 == 0
        && cfg.gdp_qk_hd % 32 == 0
        && cfg.gdp_qk_hd <= 128
        && cfg.gdp_v_hd % 8 == 0
        && cfg.gdp_v_hd <= 256
        && cfg.gdp_conv_k <= 8
        && cfg.mqa_hd % 32 == 0
        && cfg.mqa_hd <= 1024
        && cfg.ix_hd % 8 == 0
        && cfg.ix_hd <= 256
        && cfg.num_residuals <= 8
        && cfg.num_experts <= 512
        && cfg.top_k <= 16
        && cfg.latent_dim % 32 == 0
        && cfg.exp_hidden_dim % 32 == 0;
    if !ok {
        return Err("geometry outside mistral_large5 wgpu limits".into());
    }
    for (li, l) in layers.iter().enumerate() {
        if let FfnBlock::Moe(m) = &l.ffn {
            for (e, [w1, w2]) in m.experts.iter().enumerate() {
                if !matches!(mat_kind(w1), Some(0 | 1 | 3)) || !matches!(mat_kind(w2), Some(0 | 1 | 3)) {
                    return Err(format!("layer {li} expert {e}: must be Q4TiledP, Q2TiledP, or Q8_2f"));
                }
            }
        }
    }
    Ok(())
}

fn write_tensors(c: &Ctx, segs: &[wgpu::Buffer], model: &Arc<CmfModel>, puts: &[(usize, u64, usize)]) -> Res<()> {
    let held = crate::nemochonk_host::ExpertBytes::of(model);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let bad = std::sync::atomic::AtomicBool::new(false);
    let one = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(&(seg, off, idx)) = puts.get(i) else { break };
            let src = held.get(idx);
            let whole = src.len() & !3;
            let ok = std::num::NonZeroU64::new(whole as u64)
                .and_then(|n| c.queue.write_buffer_with(&segs[seg], off, n))
                .map(|mut v| v.copy_from_slice(&src[..whole]));
            if whole < src.len() {
                let mut tail = [0u8; 4];
                tail[..src.len() - whole].copy_from_slice(&src[whole..]);
                c.queue.write_buffer(&segs[seg], off + whole as u64, &tail);
            }
            if ok.is_none() && whole > 0 {
                bad.store(true, Ordering::Relaxed);
            }
        }
    };
    let nt = puts
        .len()
        .min(std::thread::available_parallelism().map_or(8, |n| n.get()).min(24));
    if nt <= 1 {
        one();
    } else {
        std::thread::scope(|s| (0..nt).for_each(|_| drop(s.spawn(one))));
    }
    if bad.into_inner() {
        Err("queue refused weight write".into())
    } else {
        Ok(())
    }
}

struct WideD {
    read: At,
    write: At,
    ret: At,
}

struct GdpD {
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wg: Mat,
    wo: Mat,
    w_decay: Mat,
    w_beta: Mat,
    q_conv: At,
    k_conv: At,
    v_conv: At,
    o_norm: At,
    a_log: At,
    dt_bias: At,
    // State word offsets (vec4<u32>) in `S`
    conv_q: u32,
    conv_k: u32,
    conv_v: u32,
    s: u32,
    /// where a draft check leaves this layer's rows in `A` (the scan's inputs), for `spec_restore`
    spec: GdpIn,
}

/// The inputs of a GDP layer's convolutions and scan, vec4 offsets in `A`.
#[derive(Clone, Copy, Default)]
struct GdpIn {
    q: u32,
    k: u32,
    v: u32,
    gate: u32,
    decay: u32,
    beta: u32,
}

/// Rows of a draft check at most: the token at hand and seven drafts, as on CUDA.
const SPEC_MAX: usize = 8;

struct IndexerD {
    wq_b: Mat,
    wk: Mat,
    weights_proj: Mat,
    q_in_norm_w: At,
    q_in_norm_b: At,
    k_norm_w: At,
    k_norm_b: At,
    ik_cache: u32, // vec4<u32> offset in `S`
}

struct DsaD {
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    indexer: Option<IndexerD>,
    use_sparse: bool,
    k_cache: u32, // vec4<u32> offset in `S`
    v_cache: u32,
}

enum MixerD {
    Gdp(Box<GdpD>),
    Dsa(Box<DsaD>),
}

struct MoeD {
    moe_ord: usize,
    shortcut_read: At,
    shortcut_norm: At,
    gate: Mat,
    bias: At,
    norm: At,
    down: Mat,
    up: Mat,
    shared0: Mat,
    shared1: Mat,
    tab_u: u32,
    width_u: u32,
}

enum FfnD {
    None,
    Dense { w1: Mat, w2: Mat },
    Moe(Box<MoeD>),
}

struct LayerD {
    attn_wr: WideD,
    input_norm: At,
    mixer: MixerD,
    ffn_wr: Option<WideD>,
    post_norm: Option<At>,
    ffn: FfnD,
}

/// A place for one expert: its segment, its offset there and its size, bytes.
#[derive(Clone, Copy)]
struct Slot {
    seg: u32,
    off: u64,
    size: u64,
}

/// Slots of `sizes` bytes one after another in segments of at most `cap` bytes from number `seg0` on, up to the first that
/// does not fit in `room` bytes or `segs` segments; and the length of every segment.
fn pack_slots(sizes: impl Iterator<Item = u64>, seg0: usize, cap: u64, room: u64, segs: usize) -> (Vec<Slot>, Vec<u64>) {
    let (mut slots, mut lens) = (Vec::new(), Vec::<u64>::new());
    let mut used = 0u64;
    for size in sizes {
        if lens.last().is_none_or(|&l| l + size > cap) {
            if lens.len() == segs || size > cap {
                break;
            }
            lens.push(0);
        }
        if used + size > room {
            break;
        }
        used += size;
        let seg = (seg0 + lens.len() - 1) as u32;
        let off = lens.last_mut().unwrap();
        slots.push(Slot { seg, off: *off, size });
        *off += size;
    }
    if lens.last() == Some(&0) {
        lens.pop();
    }
    (slots, lens)
}

/// Expert slot bank: a place per expert, as large as the expert it was laid out for (a file without dead neurons has
/// narrower experts, and more of them fit).
struct Bank {
    at: Vec<Slot>,
    /// `[moe_li][e]`: bytes an expert takes, whole pages
    need: Vec<Vec<u64>>,
    experts: Vec<Vec<(usize, usize, u32, u32)>>, // [moe_li][e] = (w1_idx, w2_idx, k1, k2)
    /// `[moe_li][e]`: a gated expert's third matrix, as large and in the same codec as its first, which it follows; or empty
    twin: Vec<Vec<usize>>,
    /// `[moe_li][e]`: an expert's neurons, fewer than the layer's where the file leaves the dead ones out.
    width: Vec<Vec<u32>>,
    slot_of: Vec<Vec<u32>>,
    owner: Vec<Option<(u32, u32)>>,
    last: Vec<u64>,
    tick: u64,
    all: bool,
    loads: u64,
    hits: u64,
    /// `[moe_li][e]`: uses, halved now and then (TinyLFU): with `host` on, a miss takes a slot only from a rarer expert.
    freq: Vec<Vec<u16>>,
    /// Misses the bank does not take are computed by the host (`CMF_NC_WGPU_HOST`, on by default with a partial bank),
    /// as the CUDA path does, instead of crossing the bus for every pick.
    host: bool,
    rng: u64,
    host_jobs: u64,
    /// Slots whose experts may leave. With experts held in memory (`hold_experts`) only those that are there too: the card
    /// and the memory together then keep every expert, whatever moves.
    loose: Vec<u32>,
    /// slots no expert holds, by size (`host` mode)
    free: std::collections::BTreeMap<u64, Vec<u32>>,
    /// bytes of the largest expert
    largest: u64,
}

impl Bank {
    /// The tensors of the experts `up`, by their numbers in the file.
    fn tensors(&self, up: &[(usize, usize, u32)]) -> Vec<usize> {
        up.iter().flat_map(|&(ml, e, _)| self.parts(ml, e, 0).map(|p| p.1)).collect()
    }

    /// An expert's matrices, each with its place in the expert's slot; `lat`: the columns of the first.
    fn parts(&self, ml: usize, e: usize, lat: usize) -> impl Iterator<Item = (u64, usize)> + use<> {
        let (i1, i2, k1, _) = self.experts[ml][e];
        let step = mat_bytes(k1, self.width[ml][e] as usize, lat).next_multiple_of(16);
        let twin = self.twin.get(ml).map(|t| t[e]);
        [Some(i1), twin, Some(i2)].into_iter().flatten().enumerate().map(move |(i, idx)| (i as u64 * step, idx))
    }

    fn place(&self, s: u32, k1: u32, k2: u32) -> u32 {
        let Slot { seg, off, .. } = self.at[s as usize];
        place(seg, off, k1, k2)
    }

    fn fill(&mut self, c: &Ctx, segs: &[wgpu::Buffer], model: &Arc<CmfModel>, jobs: &[(usize, usize, u32)], lat: usize) -> Res<()> {
        let mut puts: Vec<(usize, u64, usize)> = Vec::with_capacity(jobs.len() * 2);
        for &(ml, e, s) in jobs {
            let Slot { seg, off: base, .. } = self.at[s as usize];
            puts.extend(self.parts(ml, e, lat).map(|(off, idx)| (seg as usize, base + off, idx)));
        }
        write_tensors(c, segs, model, &puts)?;
        self.loads += jobs.len() as u64;
        Ok(())
    }

    fn stage_dma(
        &mut self,
        dma: &super::host_mem::SysBuf,
        part: std::ops::Range<u64>,
        model: &Arc<CmfModel>,
        jobs: &[(usize, usize, u32)],
        lat: usize,
        out_copies: &mut Vec<(u64, usize, u64, u64)>,
    ) -> bool {
        let mut plan: Vec<(u64, usize, u64, usize, u64)> = Vec::with_capacity(jobs.len() * 2);
        let mut off = part.start;
        for &(ml, e, s) in jobs {
            let Slot { seg, off: base, .. } = self.at[s as usize];
            let seg = seg as usize;
            for (dst_off, idx) in self.parts(ml, e, lat).map(|(off, idx)| (base + off, idx)) {
                let len = model.tensors[idx].nbytes as u64;
                let padded = len.next_multiple_of(16);
                if off + padded > part.end {
                    return false;
                }
                plan.push((off, seg, dst_off, idx, len));
                off += padded;
            }
        }
        let held = crate::nemochonk_host::ExpertBytes::of(model);
        crate::nemochonk_host::host_pool().run_rows(plan.len(), &|a, b| {
            for &(src_off, _, _, idx, _) in &plan[a..b] {
                dma.write(src_off, held.get(idx));
            }
        });
        for (src_off, seg, dst_off, _, len) in plan {
            out_copies.push((src_off, seg, dst_off, len.next_multiple_of(4)));
        }
        self.loads += jobs.len() as u64;
        true
    }

    /// The smallest free slot of at least `need` bytes.
    fn take_free(&mut self, need: u64) -> Option<usize> {
        let (&size, slots) = self.free.range_mut(need..).next()?;
        let s = slots.pop();
        if slots.is_empty() {
            self.free.remove(&size);
        }
        s.map(|s| s as usize)
    }

    /// With `host` on: the picks of layer `ml` the bank holds are the card's, the others the host's (`host`: the picks'
    /// indices). A missed expert takes a free slot, or the slot of a rarer expert, `moves` times at most (the slots it scans
    /// are a sample), for the next call: the uploads returned, and `evicted`, the experts that lost their slot.
    fn admit_split(
        &mut self,
        ml: usize,
        picks: &[u32],
        mut moves: usize,
        host: &mut Vec<usize>,
        evicted: &mut Vec<(usize, usize)>,
    ) -> Vec<(usize, usize, u32)> {
        // an expert as frequent as another takes its slot when that one has not been read for some 16 steps
        const STALE: u64 = 600;
        self.tick += 1;
        let now = self.tick;
        if now % 4096 == 0 {
            self.freq.iter_mut().flatten().for_each(|f| *f /= 2);
        }
        host.clear();
        evicted.clear();
        let mut miss: Vec<u32> = Vec::new();
        for &e in picks {
            let f = &mut self.freq[ml][e as usize];
            *f = f.saturating_add(1);
            let s = self.slot_of[ml][e as usize];
            if s == FULL {
                if !miss.contains(&e) {
                    miss.push(e);
                }
            } else {
                self.last[s as usize] = now;
                self.hits += 1;
            }
        }
        let mut jobs = Vec::new();
        if miss.is_empty() {
            return jobs;
        }
        miss.sort_unstable_by_key(|&e| std::cmp::Reverse(self.freq[ml][e as usize]));
        let n = self.loose.len();
        for &e in &miss {
            let fe = self.freq[ml][e as usize];
            let need = self.need[ml][e as usize];
            let mut take = self.take_free(need);
            if take.is_none() && moves > 0 && n > 0 {
                // the rarest of a sample of slots not used in this call's layer
                let mut best: Option<(u16, u64, usize)> = None;
                for _ in 0..64 {
                    self.rng = self.rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let s = self.loose[(self.rng >> 33) as usize % n] as usize;
                    if self.last[s] >= now || self.at[s].size < need {
                        continue;
                    }
                    let Some((l0, e0)) = self.owner[s] else { continue };
                    let key = (self.freq[l0 as usize][e0 as usize], self.last[s], s);
                    if best.is_none_or(|b| (key.0, key.1) < (b.0, b.1)) {
                        best = Some(key);
                    }
                }
                if let Some((fv, last, s)) = best
                    && (fe > fv || fe == fv && now - last >= STALE)
                {
                    take = Some(s);
                    moves -= 1;
                }
            }
            if let Some(s) = take {
                if let Some((l0, e0)) = self.owner[s].take() {
                    self.slot_of[l0 as usize][e0 as usize] = FULL;
                    evicted.push((l0 as usize, e0 as usize));
                }
                self.owner[s] = Some((ml as u32, e));
                self.slot_of[ml][e as usize] = s as u32;
                self.last[s] = now;
                jobs.push((ml, e as usize, s as u32));
            }
            host.extend(picks.iter().enumerate().filter(|&(_, &p)| p == e).map(|(i, _)| i));
        }
        self.host_jobs += host.len() as u64;
        jobs
    }

    fn admit(&mut self, ml: usize, picks: &[u32]) -> Option<Vec<(usize, usize, u32)>> {
        self.tick += 1;
        let now = self.tick;
        let mut miss = Vec::new();
        for &e in picks {
            let s = self.slot_of[ml][e as usize];
            if s == FULL {
                if !miss.contains(&e) {
                    miss.push(e);
                }
            } else {
                self.last[s as usize] = now;
                self.hits += 1;
            }
        }
        if miss.is_empty() {
            return Some(Vec::new());
        }
        let mut old: Vec<(u64, u32)> = self
            .last
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l < now)
            .map(|(s, &l)| (l, s as u32))
            .collect();
        if old.len() < miss.len() {
            return None;
        }
        if miss.len() < old.len() {
            old.select_nth_unstable(miss.len() - 1);
        }
        let mut jobs = Vec::with_capacity(miss.len());
        for (&e, &(_, s)) in miss.iter().zip(&old) {
            if let Some((l0, e0)) = self.owner[s as usize].take() {
                self.slot_of[l0 as usize][e0 as usize] = FULL;
            }
            self.owner[s as usize] = Some((ml as u32, e));
            self.slot_of[ml][e as usize] = s;
            self.last[s as usize] = now;
            jobs.push((ml, e as usize, s));
        }
        Some(jobs)
    }
}

#[derive(Default)]
struct Places {
    // float offsets (div 4 -> vec4 index) in `A`
    emb: u32,
    streams: u32,
    x: u32,
    sc_x: u32,
    mix_out: u32,
    ffn_out: u32,
    // GDP
    q: u32,
    k: u32,
    v: u32,
    gate: u32,
    decay: u32,
    beta: u32,
    qc: u32,
    kc: u32,
    vc: u32,
    gdp_o: u32,
    // DSA
    mq: u32,
    mk: u32,
    mv: u32,
    q_in: u32,
    iq: u32,
    ik: u32,
    ik_n: u32,
    iw: u32,
    dsa_o: u32,
    // FFN / MoE
    dh: u32,
    lat: u32,
    lg: u32,
    y1: u32,
    y2: u32,
    acc_n: u32,
    sh_h: u32,
    sh_out: u32,
    fin: u32,
    logits: u32,
    // u32 offsets in `U`
    ix_scores: u32,
    sel_pos: u32,
    sel_cnt: u32,
    pidx: u32,
    pwt: u32,
    tab_base: u32,
    width_base: u32,
}

impl Places {
    fn gdp_in(&self) -> GdpIn {
        GdpIn { q: self.q, k: self.k, v: self.v, gate: self.gate, decay: self.decay, beta: self.beta }
    }
}

struct Dev {
    uid: u64,
    pipes: Vec<wgpu::ComputePipeline>,
    bg: [wgpu::BindGroup; 2],
    prm: wgpu::Buffer,
    prm_cap: usize,
    a: wgpu::Buffer,
    s: wgpu::Buffer,
    /// the GDP layers' states before a draft check, one after another
    s_snap: wgpu::Buffer,
    u: wgpu::Buffer,
    segs: Vec<wgpu::Buffer>,
    stage: wgpu::Buffer,
    pick_stage: wgpu::Buffer,
    dma_stage: Option<super::host_mem::SysBuf>,
    dma_copies: Vec<(u64, usize, u64, u64)>,
    /// the card has the kernels of `row_kernels`; `q4_experts`: and every expert is q4tp
    row_sg: bool,
    q4_experts: bool,
    /// the host's rows of `y2` on their way to the card, and where the next submit puts them: (from, to in `A`, bytes)
    y_stage: Option<super::host_mem::SysBuf>,
    y_copies: Vec<(u64, u64, u64)>,
    layers: Vec<LayerD>,
    draft: Option<DraftD>,
    bank: Option<Bank>,
    pl: Places,
    rows: usize,
    cap: usize,
    norm: At,
    wide_readout: At,
    head: Mat,
    vocab: usize,
    prof: Option<Prof>,
    jobs_scr: Vec<Job>,
    prm_scr: Vec<u32>,
    emb_batch: Vec<f32>,
    emb_row: Vec<f32>,
    picks_scr: Vec<u32>,
    // the host's part of the routed experts (`Bank::host`)
    host_scr: crate::nemochonk_host::HostScratch,
    host_ix: Vec<usize>,
    host_jobs: Vec<(usize, usize)>,
    host_out: Vec<f32>,
    lat_host: Vec<f32>,
    evicted: Vec<(usize, usize)>,
    /// the submission `dispatch_jobs` made last
    last_sub: Option<wgpu::SubmissionIndex>,
    /// moves decided on and not yet under way (`move_experts`)
    moves: Vec<(usize, usize, u32)>,
    /// the half of `dma_stage` in use last
    dma_half: bool,
    host_ns: u64,
    pick_ns: u64,
    sub_ns: u64,
    fwd_ns: u64,
    calls: u64,
    rows_done: u64,
    /// [fwd_ns, pick_ns, host_ns, rows, hits, loads, host jobs, sub_ns] at the last line of [`Dev::host_stat`]
    stat_at: [u64; 8],
}

/// Experts of one layer that a call of `n` rows may move into a full bank: one a row and `CMF_NC_PROMO_Q` (4) at most in a
/// step, `CMF_NC_PROMO_PREFILL_Q` (16) in a prompt. The call waits for each, about 11 MB from the memory over the bus.
fn promo_budget(n: usize) -> usize {
    static Q: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    let get = |k: &str, auto: usize| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(auto);
    let &(step, prompt) = Q.get_or_init(|| (get("CMF_NC_PROMO_Q", 4), get("CMF_NC_PROMO_PREFILL_Q", 16)));
    if n > SPEC_MAX { prompt } else { step.min(n) }
}

impl Drop for Dev {
    fn drop(&mut self) {
        crate::nemochonk_host::release_experts(self.uid);
    }
}

impl Dev {
    /// `CMF_NC_STAT=1`: every 64 calls, where the time of a call went and which part of the picks the card held.
    fn host_stat(&mut self) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if self.calls % 64 != 0 || !*ON.get_or_init(|| std::env::var("CMF_NC_STAT").as_deref() == Ok("1")) {
            return;
        }
        let Some(b) = self.bank.as_ref().filter(|b| !b.all) else { return };
        let now = [self.fwd_ns, self.pick_ns, self.host_ns, self.rows_done, b.hits, b.loads, b.host_jobs, self.sub_ns];
        let d: Vec<f64> = now.iter().zip(&self.stat_at).map(|(a, b)| (a - b) as f64).collect();
        self.stat_at = now;
        tracing::info!(
            "mistral_large5 wgpu: per call of {:.2} rows: {:.1} ms = picks from the card {:.1} + host experts {:.1} + the rest \
             {:.1} ({:.1} of it all to encode and submit); picks on the card {:.1}%, on the host {:.1}%; experts moved to the card {:.1}",
            d[3] / 64.0,
            d[0] / 64e6,
            d[1] / 64e6,
            d[2] / 64e6,
            (d[0] - d[1] - d[2]) / 64e6,
            d[7] / 64e6,
            100.0 * d[4] / (d[4] + d[6]).max(1.0),
            100.0 * d[6] / (d[4] + d[6]).max(1.0),
            d[5] / 64.0,
        );
    }
}

#[derive(Clone, Copy)]
struct Job {
    k: K,
    p: [u32; PW],
    grid: [u32; 3],
}

fn job(k: K, rows: &[[u32; 4]], grid: [usize; 3]) -> Job {
    let mut p = [0u32; PW];
    for (i, r) in rows.iter().enumerate() {
        p[i * 4..i * 4 + 4].copy_from_slice(r);
    }
    Job {
        k,
        p,
        grid: grid.map(|g| g as u32),
    }
}

#[derive(Clone, Copy)]
struct Mv<'a> {
    m: &'a Mat,
    x_f: u32,
    xs_f: usize,
    y_f: u32,
    ys_f: usize,
}

/// A dispatch for the matrices of each codec that has kernels of its own when `sg` (the card has them: 32 rows a workgroup,
/// 8 for f32), one for the others.
fn mv_jobs(jobs: &[Mv], n: usize, scale: f32, sg: bool) -> impl Iterator<Item = Job> {
    let own = |m: &Mat| match m.kind {
        0 if sg => 1,
        // its column scales start at a multiple of 16 bytes
        3 if sg && m.rows % 8 == 0 => 2,
        2 if sg && n < 4 => 3,
        _ => 0,
    };
    let one = |codec: usize| {
        let mut rows = vec![[0, n as u32, scale.to_bits(), 0]];
        let mut end = 0usize;
        for j in jobs.iter().filter(|j| own(j.m) == codec) {
            end += j.m.rows.div_ceil(if matches!(codec, 1 | 2) { 32 } else { 8 });
            rows[0][0] += 1;
            rows.push([j.m.at.seg, j.m.at.w, j.m.cols as u32, j.m.kind]);
            rows.push([j.m.rows as u32, 0, j.m.rows as u32, end as u32]);
            rows.push([j.x_f * 4, (j.xs_f * 4) as u32, j.y_f * 4, (j.ys_f * 4) as u32]);
        }
        let (one, four) = [(K::Mv, K::Mv4), (K::MvQ4, K::Mv4Q4), (K::MvQ8, K::Mv4Q8), (K::MvF32, K::Mv4)][codec];
        let (k, tokens) = match n {
            1 => (one, 1),
            2 | 3 if matches!(codec, 0 | 3) => (one, n),
            _ => (four, n.div_ceil(4)),
        };
        (end > 0).then(|| job(k, &rows, [end, tokens, 1]))
    };
    [one(1), one(2), one(3), one(0)].into_iter().flatten()
}

/// A row kernel of `row_kernels`: a codec (`mat_kind`), the tokens of one pass over the weights, the rows a subgroup of 32
/// takes (1, 2 or 4) and the steps of a row it reads at once.
struct RowKernel {
    name: &'static str,
    kind: u32,
    tokens: usize,
    per: usize,
    ahead: usize,
}

const fn rk(name: &'static str, kind: u32, tokens: usize, per: usize, ahead: usize) -> RowKernel {
    RowKernel { name, kind, tokens, per, ahead }
}

const ROW_KERNELS: [RowKernel; 5] = [
    rk("mv_q4", 0, 1, 4, 2),
    rk("mv4_q4", 0, 4, 4, 2),
    rk("mv_q8", 3, 1, 4, 2),
    rk("mv4_q8", 3, 4, 4, 2),
    // small ones: a row each, or a card would have too few of them at once
    rk("mv_f32", 2, 1, 1, 4),
];

/// The rows `base..base + per` of a matrix (`seg, b16, rows, cols`) times the tokens' inputs at `x0..` (of them `nt`), into
/// `t0..`, in a subgroup's lane `lane`. The input is read once for all the rows, the weights once for all the tokens, and
/// the sums run in the order of `rdot` (q4tp, f32) and `rdot_sh` (q8_2f).
fn row_sums(kind: u32, tokens: usize, per: usize, ahead: usize) -> String {
    let ty = ["f32", "vec2<f32>", "", "vec4<f32>"][per - 1];
    let all = |f: &dyn Fn(usize) -> String| {
        let v: Vec<String> = (0..per).map(f).collect();
        if per == 1 { v[0].clone() } else { format!("{ty}({})", v.join(", ")) }
    };
    // columns of a step, and the input's vec4 in it
    let (shift, parts) = [(5, 8), (5, 8), (2, 1), (4, 4)][kind as usize];
    let mut b = format!("    let ng = cols >> {shift}u;\n");
    b += match kind {
        1 => {
            "    let body = b16 * 4u + rows * ng * 2u;\n    let codes = (body + rows) * 4u;\n    let stride = (ng * 5u + 7u) >> 3u;\n"
        }
        0 => {
            "    let body = b16 * 4u + rows * ng * 4u;\n    let codes = (body + rows) * 4u;\n    let stride = (ng * 5u + 7u) >> 3u;\n"
        }
        3 => "    let ends = b16 * 16u + rows * cols;\n    let field = (ends + rows * 2u) >> 4u;\n",
        _ => "",
    };
    for r in 0..per {
        b += &format!("    let r{r} = min(base + {r}u, rows - 1u);\n");
        // q2tp: a group is two words
        b += &if kind == 1 { format!("    let w{r} = b16 * 4u + r{r} * ng * 2u;\n") } else { format!("    let w{r} = b16 + r{r} * ng;\n") };
        if kind < 2 {
            b += &format!("    let p{r} = unpack2x16float(ww(seg, body + r{r}));\n    let c{r} = codes + r{r} * stride;\n");
        }
    }
    if kind == 3 {
        b += &format!("    let rs = {};\n", all(&|r| format!("wf16(seg, ends + r{r} * 2u)")));
    }
    (0..tokens).for_each(|t| b += &format!("    var a{t} = {ty}();\n"));
    b += &format!("    for (var g = lane; g < ng; g += {}u) {{\n", 32 * ahead);
    for u in 0..ahead {
        b += &format!("        let g{u} = min(g + {}u, ng - 1u);\n", 32 * u);
        for r in 0..per {
            b += &match kind {
                0 => format!("        let v{r}{u} = wv(seg, w{r} + g{u});\n        let e{r}{u} = q4_scale(seg, c{r}, g{u}, p{r});\n"),
                1 => format!("        let v{r}{u} = q2_group(seg, w{r} + g{u} * 2u);\n        let e{r}{u} = q2_scale(seg, c{r}, g{u}, p{r});\n"),
                _ => format!("        let v{r}{u} = wv(seg, w{r} + g{u});\n"),
            };
        }
        if kind == 3 {
            b += &format!("        let f{u}0 = wv(seg, field + g{u} * 2u);\n        let f{u}1 = wv(seg, field + g{u} * 2u + 1u);\n");
        }
    }
    for t in 0..tokens {
        b += &format!("        if (nt > {t}u) {{\n");
        for u in 0..ahead {
            for i in 0..parts {
                b += &format!("            let x{u}{i} = af4(x{t} + g{u} * {parts}u + {i}u)");
                if kind == 3 {
                    let (lo, hi) = [("x", "y"), ("z", "w")][i % 2];
                    b += &format!(" * vec4<f32>(unpack2x16float(f{u}{}.{lo}), unpack2x16float(f{u}{}.{hi}))", i / 2, i / 2);
                }
                b += ";\n";
            }
        }
        for u in 0..ahead {
            let add = all(&|r| match kind {
                0 => format!(
                    "e{r}{u} * (q4_dot(v{r}{u}.x, x{u}0, x{u}1) + q4_dot(v{r}{u}.y, x{u}2, x{u}3) + q4_dot(v{r}{u}.z, x{u}4, x{u}5) \
                     + q4_dot(v{r}{u}.w, x{u}6, x{u}7))"
                ),
                1 => format!("e{r}{u} * (q2_dot(v{r}{u}.x, x{u}0, x{u}1, x{u}2, x{u}3) + q2_dot(v{r}{u}.y, x{u}4, x{u}5, x{u}6, x{u}7))"),
                3 => format!(
                    "dot(i8x4(v{r}{u}.x), x{u}0) + dot(i8x4(v{r}{u}.y), x{u}1) + dot(i8x4(v{r}{u}.z), x{u}2) + dot(i8x4(v{r}{u}.w), x{u}3)"
                ),
                _ => format!("dot(bitcast<vec4<f32>>(v{r}{u}), x{u}0)"),
            });
            b += &match u {
                0 => format!("            a{t} += {add};\n"),
                _ => format!("            if (g + {}u < ng) {{ a{t} += {add}; }}\n", 32 * u),
            };
        }
        b += "        }\n";
    }
    b += "    }\n";
    (0..tokens).for_each(|t| b += &format!("    let t{t} = subgroupAdd(a{t}{});\n", if kind == 3 { " * rs" } else { "" }));
    b
}

fn row_kernels() -> String {
    let mut s = String::from(
        "fn q4_nib(w: vec4<u32>) -> vec4<f32> { return bitcast<vec4<f32>>((w & vec4<u32>(15u)) | vec4<u32>(0x4B000000u)) - vec4<f32>(8388616.0); }\n\
         fn q4_dot(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {\n\
             return dot(q4_nib(vec4<u32>(w, w >> 4u, w >> 8u, w >> 12u)), a) + dot(q4_nib(vec4<u32>(w >> 16u, w >> 20u, w >> 24u, w >> 28u)), b);\n\
         }\n\
         fn rung(s: u32, cb: u32, g: u32) -> u32 {\n\
             let bit = (cb & 3u) * 8u + g * 5u;\n\
             let cw = (cb >> 2u) + (bit >> 5u);\n\
             let sh = bit & 31u;\n\
             var c = ww(s, cw) >> sh;\n\
             if (sh > 27u) { c = c | (ww(s, cw + 1u) << (32u - sh)); }\n\
             return c & 31u;\n\
         }\n\
         fn q4_scale(s: u32, cb: u32, g: u32, p: vec2<f32>) -> f32 { return exp2(p.x + f32(rung(s, cb, g)) * p.y); }\n\
         fn q2_scale(s: u32, cb: u32, g: u32, p: vec2<f32>) -> f32 {\n\
             let c = rung(s, cb, g);\n\
             return select(exp2(p.x + (f32(c) - 1.0) * p.y), 0.0, c == 0u);\n\
         }\n\
         fn q2_group(s: u32, w: u32) -> vec2<u32> {\n\
             let v = wv(s, w >> 2u);\n\
             return select(v.xy, v.zw, (w & 2u) != 0u);\n\
         }\n\
         fn q2_dot(w: u32, a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> f32 { return d16_vals(w, a, b, c, d); }\n",
    );
    for &RowKernel { name, kind, tokens, per, ahead } in &ROW_KERNELS {
        s += &format!(
            "@compute @workgroup_size(256)\n\
             fn {name}(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n    \
             var j = 1u;\n    var first = 0u;\n    \
             loop {{\n        if (wid.x < P.a[j + 1u].w || j + 3u > 3u * P.a[0].x) {{ break; }}\n        \
             first = P.a[j + 1u].w;\n        j += 3u;\n    }}\n    \
             let j2 = P.a[j + 2u];\n    let seg = P.a[j].x;\n    let b16 = P.a[j].y;\n    let cols = P.a[j].z;\n    \
             let rows = P.a[j + 1u].x;\n    let lane = lid & 31u;\n    let base = ((wid.x - first) * 8u + (lid >> 5u)) * {per}u;\n    \
             {}let tok = wid.y * {tokens}u;\n    let nt = min({tokens}u, P.a[0].y - tok);\n    let sc = fp(P.a[0].z);\n",
            if per == 1 { "" } else { "if (base >= rows) { return; }\n    " }
        );
        (0..tokens).for_each(|t| s += &format!("    let x{t} = (j2.x + (tok + {t}u) * j2.y) >> 2u;\n"));
        s += &row_sums(kind, tokens, per, ahead);
        if per == 1 {
            // a row a subgroup: whole vectors go out, as two threads that write into one lose numbers on Metal
            s += "    if (lane == 0u) { ws[lid >> 5u] = select(0.0, t0 * sc, base < rows); }\n    workgroupBarrier();\n    \
                  let r4 = (wid.x - first) * 8u + lid * 4u;\n    if (lid < 2u && r4 < rows) {\n        \
                  let b = lid * 4u;\n        aset4((j2.z + tok * j2.w + r4) >> 2u, vec4<f32>(ws[b], ws[b + 1u], ws[b + 2u], ws[b + 3u]));\n    }\n}\n";
            continue;
        }
        s += "    if (lane == 0u) {\n";
        for t in 0..tokens {
            s += &format!("        if (nt > {t}u) {{\n            let y = j2.z + (tok + {t}u) * j2.w + base;\n");
            if per == 4 {
                s += &format!(
                    "            aset4(y >> 2u, select(vec4<f32>(0.0), t{t} * sc, vec4<u32>(base, base + 1u, base + 2u, base + 3u) < vec4<u32>(rows)));\n"
                );
            }
            for r in 0..per % 4 {
                let v = if per == 1 { format!("t{t}") } else { format!("t{t}[{r}]") };
                s += &format!("            if (base + {r}u < rows) {{ A[(y + {r}u) >> 2u][(y + {r}u) & 3u] = bitcast<u32>({v} * sc); }}\n");
            }
            s += "        }\n";
        }
        s += "    }\n}\n";
    }
    s
}

/// The kernels of a `q4tp` expert's two matrices (`w1` from the latent row up, `w2` back down), with the rows a subgroup of
/// 32 takes and the steps of a row it reads at once.
const EXPERT_KERNELS: [(&str, bool, usize, usize); 2] = [("moe_w1_q4", true, 4, 2), ("moe_w2_q4", false, 4, 2)];

/// `moe_exp` for one of an expert's matrices. Grid: (its rows by `8 * per`, n * TOPK, 1).
fn expert_kernel(name: &str, up: bool, per: usize, ahead: usize) -> String {
    let (rows, cols, at, x0, out) = match up {
        true => ("width", "LAT", "0u", "(pick_idx / TOPK) * (LAT >> 2u)", "INTER"),
        false => ("LAT", "width", "mat_words16(0u, width, LAT)", "pick_idx * (INTER >> 2u)", "LAT"),
    };
    let mut s = format!(
        "@compute @workgroup_size(256)\n\
         fn {name}(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n    \
         let pick_idx = wid.y;\n    let e = U[P.a[0].z + pick_idx];\n    \
         let width = U[P.a[1].w + e];\n    let place = U[P.a[0].w + e];\n    \
         let rows = {rows};\n    let cols = {cols};\n    \
         let base = (wid.x * 8u + (lid >> 5u)) * {per}u;\n    \
         // the host computes a pick that is not on the card\n    \
         if (place == 0xFFFFFFFFu || base >= rows) {{ return; }}\n    \
         let lane = lid & 31u;\n    let nt = 1u;\n    let seg = (place >> 20u) & 0xFFu;\n    \
         let b16 = (place & 0xFFFFFu) * 256u + {at};\n    let x0 = P.a[0].x + {x0};\n"
    );
    s += &row_sums(0, 1, per, ahead);
    s += "    if (lane == 0u) {\n        var t = t0;\n";
    if up {
        let zero = if per == 1 { "0.0".to_string() } else { format!("vec{per}<f32>(0.0)") };
        s += &format!(
            "        let cs = fp(P.a[1].z);\n        let c = cs * tanh(t / cs);\n        t = select({zero}, c * c, c > {zero});\n"
        );
    }
    s += &format!("        let y = (P.a[0].y + pick_idx * ({out} >> 2u)) * 4u + base;\n");
    s += &match per {
        4 => "        aset4(y >> 2u, t);\n".to_string(),
        1 => "        A[y >> 2u][y & 3u] = bitcast<u32>(t);\n".to_string(),
        _ => (0..per)
            .map(|r| format!("        if (base + {r}u < rows) {{ A[(y + {r}u) >> 2u][(y + {r}u) & 3u] = bitcast<u32>(t[{r}]); }}\n"))
            .collect(),
    };
    s + "    }\n}\n"
}

static DEVICES: Mutex<Option<(u64, u64, Dev)>> = Mutex::new(None);
static DECLINED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// The holder after a failed call: the caches belong to no conversation.
const NOBODY: u64 = u64::MAX;

/// What a stack's kernels stand on: its constants, the bindings of `segs` weight buffers, the sums, the shared kernels.
fn frame(consts: &[(&str, usize)], segs: usize, array: bool, has_sg: bool) -> String {
    let mut s = String::new();
    if array {
        s += "enable wgpu_binding_array;\nstruct Seg { v: array<vec4<u32>> };\n";
    }
    for (n, v) in consts {
        s += &format!("const {n}: u32 = {v}u;\n");
    }
    if array {
        s += &format!(
            "@group(1) @binding(0) var<storage, read> W: binding_array<Seg, {segs}>;\nfn wv(s: u32, i: u32) -> vec4<u32> {{ return W[s].v[i]; }}\n"
        );
    } else {
        for i in 0..segs {
            s += &format!("@group(1) @binding({i}) var<storage, read> W{i}: array<vec4<u32>>;\n");
        }
        s += "fn wv(s: u32, i: u32) -> vec4<u32> {\n    switch (s) {\n";
        for i in 1..segs {
            s += &format!("        case {i}u: {{ return W{i}[i]; }}\n");
        }
        s += "        default: { return W0[i]; }\n    }\n}\n";
    }
    if has_sg {
        s += "fn warp_sum(lid: u32, v: f32) -> f32 { return subgroupAdd(v); }\n\
              fn bsum(lid: u32, v: f32) -> f32 {\n\
                  let sg = subgroupAdd(v);\n\
                  if ((lid & 31u) == 0u) { ws[lid >> 5u] = sg; }\n\
                  workgroupBarrier();\n\
                  var t = 0.0;\n\
                  for (var i = 0u; i < 8u; i++) { t += ws[i]; }\n\
                  workgroupBarrier();\n\
                  return t;\n\
              }\n\
              fn bisum(lid: u32, v: u32) -> u32 {\n\
                  let sg = subgroupAdd(v);\n\
                  if ((lid & 31u) == 0u) { wi[lid >> 5u] = sg; }\n\
                  workgroupBarrier();\n\
                  var t = 0u;\n\
                  for (var i = 0u; i < 8u; i++) { t += wi[i]; }\n\
                  workgroupBarrier();\n\
                  return t;\n\
              }\n\
              // the index of the largest value (the lowest one of equals), call `p` of a row of them\n\
              fn best_of(lid: u32, p: u32, v: f32, i: u32) -> u32 {\n\
                  let m = subgroupMax(v);\n\
                  let mi = subgroupMin(select(0xFFFFFFFFu, i, v == m));\n\
                  let at = (p & 1u) * 8u;\n\
                  if ((lid & 31u) == 0u) {\n\
                      sv_s[at + (lid >> 5u)] = m;\n\
                      wi[at + (lid >> 5u)] = mi;\n\
                  }\n\
                  workgroupBarrier();\n\
                  var b = at;\n\
                  for (var k = at + 1u; k < at + 8u; k++) {\n\
                      if (sv_s[k] > sv_s[b] || (sv_s[k] == sv_s[b] && wi[k] < wi[b])) { b = k; }\n\
                  }\n\
                  return wi[b];\n\
              }\n";
    } else {
        s += "fn warp_sum(lid: u32, v: f32) -> f32 {\n\
                  ws[lid] = v;\n\
                  workgroupBarrier();\n\
                  let base = lid & ~31u;\n\
                  let lane = lid & 31u;\n\
                  if (lane < 16u) { ws[lid] += ws[lid + 16u]; }\n\
                  workgroupBarrier();\n\
                  if (lane < 8u) { ws[lid] += ws[lid + 8u]; }\n\
                  workgroupBarrier();\n\
                  if (lane < 4u) { ws[lid] += ws[lid + 4u]; }\n\
                  workgroupBarrier();\n\
                  if (lane < 2u) { ws[lid] += ws[lid + 2u]; }\n\
                  workgroupBarrier();\n\
                  if (lane == 0u) { ws[lid] += ws[lid + 1u]; }\n\
                  workgroupBarrier();\n\
                  let res = ws[base];\n\
                  workgroupBarrier();\n\
                  return res;\n\
              }\n\
              fn bsum(lid: u32, v: f32) -> f32 {\n\
                  ws[lid] = v;\n\
                  workgroupBarrier();\n\
                  if (lid < 16u) {\n\
                      var t = 0.0;\n\
                      for (var i = 0u; i < 16u; i++) { t += ws[lid * 16u + i]; }\n\
                      ws[256u + lid] = t;\n\
                  }\n\
                  workgroupBarrier();\n\
                  var t = 0.0;\n\
                  for (var i = 0u; i < 16u; i++) { t += ws[256u + i]; }\n\
                  workgroupBarrier();\n\
                  return t;\n\
              }\n\
              fn bisum(lid: u32, v: u32) -> u32 {\n\
                  wi[lid] = v;\n\
                  workgroupBarrier();\n\
                  if (lid < 16u) {\n\
                      var t = 0u;\n\
                      for (var i = 0u; i < 16u; i++) { t += wi[lid * 16u + i]; }\n\
                      wi[256u + lid] = t;\n\
                  }\n\
                  workgroupBarrier();\n\
                  var t = 0u;\n\
                  for (var i = 0u; i < 16u; i++) { t += wi[256u + i]; }\n\
                  workgroupBarrier();\n\
                  return t;\n\
              }\n\
              fn best_of(lid: u32, p: u32, v: f32, i: u32) -> u32 {\n\
                  sv_s[lid] = v;\n\
                  wi[lid] = i;\n\
                  workgroupBarrier();\n\
                  for (var stride = 128u; stride > 0u; stride >>= 1u) {\n\
                      if (lid < stride) {\n\
                          let o = lid + stride;\n\
                          if (sv_s[o] > sv_s[lid] || (sv_s[o] == sv_s[lid] && wi[o] < wi[lid])) {\n\
                              sv_s[lid] = sv_s[o];\n\
                              wi[lid] = wi[o];\n\
                          }\n\
                      }\n\
                      workgroupBarrier();\n\
                  }\n\
                  let best = wi[0];\n\
                  workgroupBarrier();\n\
                  return best;\n\
              }\n";
    }
    s += STACK;
    if has_sg {
        s += &row_kernels();
    }
    s
}

fn source(cfg: &Cfg, segs: usize, array: bool, has_sg: bool) -> String {
    let consts = [
        ("H", cfg.dim),
        ("HF", cfg.dim / 4),
        ("NR", cfg.num_residuals),
        ("NH", cfg.mqa_heads),
        ("KVH", cfg.mqa_kv_heads),
        ("HD", cfg.mqa_hd),
        ("NI", cfg.ix_nh),
        ("NI_S", cfg.ix_nh.next_multiple_of(4)),
        ("ID", cfg.ix_hd),
        ("ITOPK", cfg.ix_topk),
        ("QKH", cfg.gdp_qk_heads),
        ("VH", cfg.gdp_v_heads),
        ("VH_S", cfg.gdp_v_heads.next_multiple_of(4)),
        ("VB_S", (cfg.gdp_v_heads * cfg.gdp_nh).next_multiple_of(4)),
        ("QK_HD", cfg.gdp_qk_hd),
        ("V_HD", cfg.gdp_v_hd),
        ("GNH", cfg.gdp_nh),
        ("CONVK", cfg.gdp_conv_k),
        ("LAT", cfg.latent_dim),
        ("INTER", cfg.exp_hidden_dim),
        ("NE", cfg.num_experts),
        ("NE_S", cfg.num_experts.next_multiple_of(4)),
        ("TOPK", cfg.top_k),
    ];
    let mut s = frame(&consts, segs, array, has_sg);
    s += SRC;
    if has_sg {
        for &(name, up, per, ahead) in &EXPERT_KERNELS {
            s += &expert_kernel(name, up, per, ahead);
        }
    }
    s
}

fn pipelines(
    c: &Ctx,
    source: String,
    entries: &[&str],
    segs: usize,
    array: bool,
    options: wgpu::PipelineCompilationOptions,
) -> Res<(Vec<wgpu::ComputePipeline>, [wgpu::BindGroupLayout; 2])> {
    let dev = &c.device;
    let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("nemochonk-wgpu"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let buf = |binding: u32, ty: wgpu::BufferBindingType, dynamic: bool, count: Option<u32>| {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
            count: count.and_then(std::num::NonZeroU32::new),
        }
    };
    let rw = wgpu::BufferBindingType::Storage { read_only: false };
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    let values = [
        buf(0, wgpu::BufferBindingType::Uniform, true, None),
        buf(1, rw, false, None),
        buf(2, rw, false, None),
        buf(3, rw, false, None),
    ];
    let weights: Vec<_> = if array {
        vec![buf(0, ro, false, Some(segs as u32))]
    } else {
        (0..segs).map(|i| buf(i as u32, ro, false, None)).collect()
    };
    let group = |entries: &[wgpu::BindGroupLayoutEntry]| {
        dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nc-wgpu"),
            entries,
        })
    };
    let bgl = [group(&values), group(&weights)];
    let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("nc-wgpu"),
        bind_group_layouts: &[Some(&bgl[0]), Some(&bgl[1])],
        immediate_size: 0,
    });
    let pipes = entries
        .iter()
        .map(|e| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(e),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(e),
                compilation_options: options.clone(),
                cache: c.pipeline_cache.as_ref(),
            })
        })
        .collect();
    match pollster::block_on(scope.pop()) {
        Some(e) => Err(format!("WGSL build failed: {e}")),
        None => Ok((pipes, bgl)),
    }
}

#[allow(clippy::too_many_lines)]
fn build(c: &Ctx, model: &Arc<CmfModel>, g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<Dev> {
    admits(g, layers, cfg)?;
    let lim = c.device.limits();
    let cap = (lim.max_storage_buffer_binding_size as u64)
        .min(lim.max_buffer_size)
        .min(1 << 32)
        & !(PAGE - 1);
    let array = super::dsv4_global_moe_supported()
        && std::env::var("CMF_NC_SEGMENTS").as_deref() != Ok("switch");
    let max_segs = if array {
        (lim.max_binding_array_elements_per_shader_stage as usize).min(96)
    } else {
        (lim.max_storage_buffers_per_shader_stage as usize)
            .saturating_sub(3)
            .min(24)
    };

    let dim = cfg.dim;
    let rows = bmax();
    let ctx = crate::nemochonk::context().min(cfg.max_pos).max(16);
    let mut lay = Lay {
        cap,
        seg: 0,
        off: 0,
        puts: Vec::new(),
        draft: false,
    };

    let mut dl = Vec::with_capacity(layers.len());
    let mut bank_width: Vec<Vec<u32>> = Vec::new();
    let mut bank_experts: Vec<Vec<(usize, usize, u32, u32)>> = Vec::new();
    let mut moe_layer_of: Vec<usize> = Vec::new();
    let mut bank_need: Vec<Vec<u64>> = Vec::new();
    let mut max_exp_slot = PAGE;
    let mut moe_ord = 0usize;

    let q_dim = cfg.gdp_qk_heads * cfg.gdp_qk_hd;
    let k_dim = cfg.gdp_qk_heads * cfg.gdp_nh * cfg.gdp_qk_hd;
    let v_dim = cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd;
    let o_dim = cfg.gdp_v_heads * cfg.gdp_v_hd;
    let hist = cfg.gdp_conv_k.saturating_sub(1);
    let mqa_kv_dim = cfg.mqa_kv_heads * cfg.mqa_hd;

    // Allocate persistent `S` offsets in vec4<u32> words
    let mut s_words = 0u32;
    let mut take_s = |w16: usize| -> u32 {
        let o = s_words;
        s_words += w16 as u32;
        o
    };

    for (layer_ix, l) in layers.iter().enumerate() {
        let attn_wr = WideD {
            read: lay.vec(&l.attn_wr.read_logit)?,
            write: lay.vec(&l.attn_wr.write_logit)?,
            ret: lay.vec(&l.attn_wr.retention_logit)?,
        };
        let input_norm = lay.vec(&l.input_norm)?;
        let mixer = match &l.mixer {
            Mixer::Gdp(gdp) => {
                let g_d = GdpD {
                    wq: lay.qt(&gdp.wq)?,
                    wk: lay.qt(&gdp.wk)?,
                    wv: lay.qt(&gdp.wv)?,
                    wg: lay.qt(&gdp.wo_gate)?,
                    wo: lay.qt(&gdp.wo)?,
                    w_decay: lay.f32_mat(&gdp.w_decay, cfg.gdp_v_heads, dim)?,
                    w_beta: lay.f32_mat(&gdp.w_beta, cfg.gdp_v_heads * cfg.gdp_nh, dim)?,
                    q_conv: lay.vec(&gdp.q_conv)?,
                    k_conv: lay.vec(&gdp.k_conv)?,
                    v_conv: lay.vec(&gdp.v_conv)?,
                    o_norm: lay.vec(&gdp.o_norm)?,
                    a_log: lay.vec(&gdp.a_log)?,
                    dt_bias: lay.vec(&gdp.dt_bias)?,
                    conv_q: take_s((q_dim / 4) * hist),
                    conv_k: take_s((k_dim / 4) * hist),
                    conv_v: take_s((v_dim / 4) * hist),
                    s: take_s(cfg.gdp_v_heads * cfg.gdp_v_hd * cfg.gdp_qk_hd / 4),
                    spec: GdpIn::default(),
                };
                MixerD::Gdp(Box::new(g_d))
            }
            Mixer::Dsa(d) => {
                MixerD::Dsa(Box::new(lay.dsa(d, cfg, ctx, &mut take_s)?))
            }
        };

        let ffn_wr = l
            .ffn_wr
            .as_ref()
            .map(|wr| -> Res<WideD> {
                Ok(WideD {
                    read: lay.vec(&wr.read_logit)?,
                    write: lay.vec(&wr.write_logit)?,
                    ret: lay.vec(&wr.retention_logit)?,
                })
            })
            .transpose()?;
        let post_norm = l.post_norm.as_ref().map(|v| lay.vec(v)).transpose()?;

        let ffn = match &l.ffn {
            FfnBlock::None => FfnD::None,
            FfnBlock::Dense { w1, w2 } => FfnD::Dense {
                w1: lay.qt(w1)?,
                w2: lay.qt(w2)?,
            },
            FfnBlock::Moe(m) => {
                let mut exps = Vec::with_capacity(m.experts.len());
                let mut needs = Vec::with_capacity(m.experts.len());
                bank_width.push(m.experts.iter().map(|[w1, _]| w1.rows() as u32).collect());
                for [w1, w2] in &m.experts {
                    let k1 = mat_kind(w1).unwrap();
                    let k2 = mat_kind(w2).unwrap();
                    let need = (mat_bytes(k1, w1.rows(), cfg.latent_dim).next_multiple_of(16)
                        + mat_bytes(k2, cfg.latent_dim, w2.cols()))
                    .next_multiple_of(PAGE);
                    max_exp_slot = max_exp_slot.max(need);
                    needs.push(need);
                    exps.push((
                        w1.model_idx().ok_or("expert w1 outside file")?,
                        w2.model_idx().ok_or("expert w2 outside file")?,
                        k1,
                        k2,
                    ));
                }
                bank_experts.push(exps);
                bank_need.push(needs);
                moe_layer_of.push(layer_ix);
                let cur_ord = moe_ord;
                moe_ord += 1;
                FfnD::Moe(Box::new(MoeD {
                    moe_ord: cur_ord,
                    shortcut_read: lay.vec(&m.shortcut_read_logit)?,
                    shortcut_norm: lay.vec(&m.shortcut_norm)?,
                    gate: lay.f32_mat(&m.gate, cfg.num_experts, dim)?,
                    bias: lay.vec(&m.router_biases)?,
                    norm: lay.vec(&m.norm)?,
                    down: lay.qt(&m.down)?,
                    up: lay.qt(&m.up)?,
                    shared0: lay.qt(&m.shared[0])?,
                    shared1: lay.qt(&m.shared[1])?,
                    tab_u: 0,
                    width_u: 0,
                }))
            }
        };

        dl.push(LayerD {
            attn_wr,
            input_norm,
            mixer,
            ffn_wr,
            post_norm,
            ffn,
        });
    }

    let norm = lay.vec(&g.norm)?;
    let wide_readout = lay.vec(&g.wide_readout_logit)?;
    let head = lay.qt(&g.lm_head)?;
    let vocab = head.rows;

    // the draft layer: where it takes a fifth of the room for experts at most
    let room = c.vram_budget.saturating_sub(c.resident.load(Ordering::Relaxed)).saturating_sub(lay.seg as u64 * cap + lay.off);
    let small = |h: &crate::nemochonk::MtpHead| h.file.tensors.iter().map(|t| t.nbytes as u64).sum::<u64>() < room / 5;
    let spec = ["CMF_NC_SPEC", "CMF_MTP"].iter().all(|k| std::env::var(k).as_deref() != Ok("0"));
    let mut draft = None;
    if let Some(h) = g.mtp.as_ref().filter(|h| spec && small(h)) {
        draft = Some(lay.draft_layer(h, cfg, ctx, &mut take_s)?);
    }

    let dense_segs = lay.seg as usize + 1;
    let dense_bytes = lay.seg as u64 * cap + lay.off;

    // `A` and `U` buffer layouts (vec4 indices in `pl.*`, byte offsets `* 16`)
    let mut a4 = 0u32;
    let mut take_a = |n_floats: usize| -> u32 {
        let o = a4;
        a4 += n_floats.div_ceil(4) as u32;
        o
    };
    let mut u32_at = 0u32;
    let mut take_u = |n_u32: usize| -> u32 {
        let o = u32_at;
        u32_at += n_u32.next_multiple_of(4) as u32;
        o
    };

    let vh_s = cfg.gdp_v_heads.next_multiple_of(4);
    let vb_s = (cfg.gdp_v_heads * cfg.gdp_nh).next_multiple_of(4);
    let ni_s = cfg.ix_nh.next_multiple_of(4);
    let ne_s = cfg.num_experts.next_multiple_of(4);
    let max_ffn = cfg.hidden_dim.max(cfg.exp_hidden_dim);
    let spec_rows = rows.min(SPEC_MAX);
    let fin_rows = if draft.is_some() { rows } else { spec_rows };
    for l in &mut dl {
        if let MixerD::Gdp(gdp) = &mut l.mixer {
            gdp.spec = GdpIn {
                q: take_a(spec_rows * q_dim),
                k: take_a(spec_rows * k_dim),
                v: take_a(spec_rows * v_dim),
                gate: take_a(spec_rows * o_dim),
                decay: take_a(spec_rows * vh_s),
                beta: take_a(spec_rows * vb_s),
            };
        }
    }

    let pl = Places {
        emb: take_a(rows * dim),
        streams: take_a(rows * cfg.num_residuals * dim),
        x: take_a(rows * dim),
        sc_x: take_a(rows * dim),
        mix_out: take_a(rows * dim),
        ffn_out: take_a(rows * dim),
        q: take_a(rows * q_dim),
        k: take_a(rows * k_dim),
        v: take_a(rows * v_dim),
        gate: take_a(rows * o_dim),
        decay: take_a(rows * vh_s),
        beta: take_a(rows * vb_s),
        qc: take_a(rows * q_dim),
        kc: take_a(rows * k_dim),
        vc: take_a(rows * v_dim),
        gdp_o: take_a(rows * o_dim),
        mq: take_a(rows * cfg.mqa_heads * cfg.mqa_hd),
        mk: take_a(rows * mqa_kv_dim),
        mv: take_a(rows * mqa_kv_dim),
        q_in: take_a(rows * dim),
        iq: take_a(rows * cfg.ix_nh * cfg.ix_hd),
        ik: take_a(rows * cfg.ix_hd),
        ik_n: take_a(rows * cfg.ix_hd),
        iw: take_a(rows * ni_s),
        dsa_o: take_a(rows * cfg.mqa_heads * cfg.mqa_hd),
        dh: take_a(rows * max_ffn),
        lat: take_a(rows * cfg.latent_dim),
        lg: take_a(rows * ne_s),
        y1: take_a(rows * cfg.top_k * cfg.exp_hidden_dim),
        y2: take_a(rows * cfg.top_k * cfg.latent_dim),
        acc_n: take_a(rows * cfg.latent_dim),
        sh_h: take_a(rows * cfg.exp_hidden_dim),
        sh_out: take_a(rows * dim),
        fin: take_a(fin_rows * dim),
        logits: take_a(spec_rows * vocab),
        ix_scores: take_u(rows * ctx),
        sel_pos: take_u(rows * cfg.ix_topk),
        sel_cnt: take_u(rows),
        pidx: take_u(rows * cfg.top_k),
        pwt: take_u(rows * cfg.top_k),
        tab_base: take_u(moe_ord * cfg.num_experts),
        width_base: take_u(moe_ord * cfg.num_experts),
    };

    for l in &mut dl {
        if let FfnD::Moe(m) = &mut l.ffn {
            m.tab_u = pl.tab_base + (m.moe_ord * cfg.num_experts) as u32;
            m.width_u = pl.width_base + (m.moe_ord * cfg.num_experts) as u32;
        }
    }

    if let Some((d, ..)) = &mut draft {
        d.tab_u = take_u(cfg.num_experts);
        d.width_u = take_u(cfg.num_experts);
        d.at = DraftAt {
            cat: take_a(rows * 2 * dim),
            h: take_a(rows * dim),
            out: take_a(rows * dim),
            last: take_a(dim),
            wait_h: take_a(DRAFT_WAIT * dim),
            wait_e: take_a(DRAFT_WAIT * dim),
            arg_tmp: take_u(3 * vocab.div_ceil(4096)),
            arg: take_u(2),
        };
    }

    let a_bytes = (a4 as u64 * 16).max(64);
    let s_bytes = (s_words as u64 * 16).max(64);
    let u_bytes = (u32_at as u64 * 4).max(64);

    // Compute expert bank allocation
    let total_exps: usize = bank_experts.iter().map(Vec::len).sum();
    // (recorded use, MoE layer, expert) in the order the slots were laid out in, with the host's part
    let mut warm: Vec<(u64, usize, usize)> = Vec::new();
    let (bank, total_segs, seg_sizes) = if total_exps == 0 {
        let mut sz = vec![cap; dense_segs];
        sz[dense_segs - 1] = lay.off.max(256).next_multiple_of(256);
        (None, dense_segs, sz)
    } else {
        if max_exp_slot > cap {
            return Err(format!("an expert of {} MB exceeds the binding limit", max_exp_slot >> 20));
        }
        let budget = c.vram_budget.saturating_sub(c.resident.load(Ordering::Relaxed));
        let spare = (budget / 20).min(1 << 30);
        let own = a_bytes + s_bytes + u_bytes;
        let room = budget.saturating_sub(dense_bytes + own + spare);
        let segs = max_segs.saturating_sub(dense_segs);
        // `CMF_NC_CACHE_SLOTS=N`: at most N experts on the card (a check of the partial bank on a small model)
        let slots_cap = std::env::var("CMF_NC_CACHE_SLOTS").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0);
        let slots_cap = slots_cap.unwrap_or(usize::MAX);
        let pack = |sizes: &mut dyn Iterator<Item = u64>| pack_slots(sizes.take(slots_cap), dense_segs, cap, room, segs);
        let (mut slots, mut lens) = pack(&mut bank_need.iter().flatten().copied());
        let all = slots.len() == total_exps && std::env::var("CMF_NC_STREAM").as_deref() != Ok("1");
        let host = !all && std::env::var("CMF_NC_WGPU_HOST").as_deref() != Ok("0");
        if host {
            // Slots of the sizes of the most used experts (a routing profile says which), then of the others, the layers in turn
            let prof = crate::nemochonk_host::nc_profile_load_path(&model.path)
                .and_then(|p| crate::nemochonk_host::load_nc_profile(&p, layers.len(), cfg.num_experts));
            warm = (0..cfg.num_experts)
                .flat_map(|e| (0..moe_ord).map(move |ml| (0u64, ml, e)))
                .filter(|&(_, ml, e)| e < bank_need[ml].len())
                .collect();
            if let Some(prof) = &prof {
                warm.iter_mut().for_each(|w| w.0 = prof[moe_layer_of[w.1]][w.2]);
                warm.sort_by_key(|w| std::cmp::Reverse(w.0));
            }
            (slots, lens) = pack(&mut warm.iter().map(|&(_, ml, e)| bank_need[ml][e]));
        } else if !all {
            (slots, lens) = pack(&mut std::iter::repeat_n(max_exp_slot, total_exps));
        }
        // without the host's part every pick of a call needs a slot of its own
        let min_s = if all { 0 } else if host { 1 } else { rows * cfg.top_k + 4 };
        if slots.len() < min_s {
            return Err(format!(
                "mistral_large5 wgpu: {} experts fit beside {:.2} GB dense weights, need at least {min_s}",
                slots.len(),
                dense_bytes as f64 / 1e9
            ));
        }
        let n_slots = slots.len();
        let exp_segs = lens.len();
        let mut sz = vec![cap; dense_segs];
        sz[dense_segs - 1] = lay.off.max(256).next_multiple_of(256);
        sz.extend(lens.iter().map(|l| l.next_multiple_of(256)));
        let mut free = std::collections::BTreeMap::<u64, Vec<u32>>::new();
        if host {
            slots.iter().enumerate().rev().for_each(|(s, at)| free.entry(at.size).or_default().push(s as u32));
        }
        let bank = Bank {
            at: slots,
            largest: bank_need.iter().flatten().copied().max().unwrap_or(1).max(1),
            need: bank_need,
            experts: bank_experts,
            twin: Vec::new(),
            width: bank_width,
            slot_of: (0..moe_ord).map(|_| vec![FULL; cfg.num_experts]).collect(),
            owner: vec![None; n_slots],
            last: vec![0; n_slots],
            tick: 0,
            all,
            loads: 0,
            hits: 0,
            freq: (0..moe_ord).map(|_| vec![0u16; cfg.num_experts]).collect(),
            host,
            rng: 0x9E37_79B9_7F4A_7C15,
            host_jobs: 0,
            loose: (0..n_slots as u32).collect(),
            free,
        };
        (Some(bank), dense_segs + exp_segs, sz)
    };

    let has_sg = c.device.features().contains(wgpu::Features::SUBGROUP)
        && c.bake_sg.is_some()
        && std::env::var("CMF_NC_SUBGROUP").as_deref() != Ok("0");
    let entries = &ENTRY[..if has_sg { KERNELS } else { KERNELS - SG_KERNELS }];
    let (pipes, bgl) = pipelines(c, source(cfg, total_segs, array, has_sg), entries, total_segs, array, super::pco())?;
    let q4_experts = has_sg && bank.as_ref().is_some_and(|b| b.experts.iter().flatten().all(|e| (e.2, e.3) == (0, 0)));
    let prm_cap = 2048usize;
    let mk_buf = |label: &str, size: u64, usage: wgpu::BufferUsages| {
        c.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(64),
            usage,
            mapped_at_creation: false,
        })
    };
    let rw_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let w_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let segs: Vec<wgpu::Buffer> = seg_sizes
        .iter()
        .enumerate()
        .map(|(i, &sz)| mk_buf(&format!("nc-w{i}"), sz, w_usage))
        .collect();
    let prm = mk_buf(
        "nc-prm",
        (prm_cap * PW * 4) as u64,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    );
    let a = mk_buf("nc-a", a_bytes, rw_usage);
    let s = mk_buf("nc-s", s_bytes, rw_usage);
    let gdp_layers = dl.iter().filter(|l| matches!(l.mixer, MixerD::Gdp(_))).count();
    let s_snap = mk_buf("nc-s-snap", gdp_layers as u64 * gdp_state_bytes(cfg), rw_usage);
    let u = mk_buf("nc-u", u_bytes, rw_usage);
    let stage = mk_buf(
        "nc-stage",
        (spec_rows * vocab * 4).max(rows * cfg.latent_dim * 4).max(256) as u64,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let pick_stage = mk_buf(
        "nc-pick",
        (rows * cfg.top_k * 4).max(64) as u64,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );

    // Upload dense weights & params into `segs`
    let (mut tensor_puts, mut draft_puts) = (Vec::new(), Vec::new());
    for (seg, off, put) in lay.puts {
        match put {
            Put::Tensor(idx) => tensor_puts.push((seg as usize, off, idx)),
            Put::Draft(idx) => draft_puts.push((seg as usize, off, idx)),
            Put::Data(v) => c.queue.write_buffer(&segs[seg as usize], off, bytemuck::cast_slice(&v)),
        }
    }
    let file = std::fs::File::open(&model.path).ok();
    let ready = |idxs: &[usize]| {
        if let Some(file) = &file {
            crate::nemochonk_host::stage_tensors(model, file, idxs);
        }
    };
    for puts in tensor_puts.chunks(64) {
        ready(&puts.iter().map(|p| p.2).collect::<Vec<_>>());
        write_tensors(c, &segs, model, puts)?;
        c.queue.submit(None);
        let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
    }
    crate::nemochonk_host::release_experts(model.uid());
    if let (Some((d, places, widths)), Some(h)) = (&draft, &g.mtp) {
        for puts in draft_puts.chunks(64) {
            write_tensors(c, &segs, &h.file, puts)?;
            c.queue.submit(None);
            let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
        }
        c.queue.write_buffer(&u, d.tab_u as u64 * 4, bytemuck::cast_slice(places));
        c.queue.write_buffer(&u, d.width_u as u64 * 4, bytemuck::cast_slice(widths));
        tracing::info!("mistral_large5 wgpu: the draft layer is on the card");
    }

    // Upload initial expert table / preload resident bank
    let mut bank = bank;
    if let Some(b) = &mut bank {
        let mut init_tab = vec![FULL; moe_ord * cfg.num_experts];
        if b.all {
            let mut jobs = Vec::with_capacity(total_exps);
            let mut slot = 0u32;
            for (ml, exps) in b.experts.iter().enumerate() {
                for (e, &(_, _, k1, k2)) in exps.iter().enumerate() {
                    b.owner[slot as usize] = Some((ml as u32, e as u32));
                    b.slot_of[ml][e] = slot;
                    init_tab[ml * cfg.num_experts + e] = b.place(slot, k1, k2);
                    jobs.push((ml, e, slot));
                    slot += 1;
                }
            }
            b.fill(c, &segs, model, &jobs, cfg.latent_dim)?;
        } else if warm.first().is_some_and(|w| w.0 > 0) {
            // The routing profile's experts, most used first, each in the slot laid out for it, as the CUDA path's pre-warm;
            // their recorded use seeds the bank's counts.
            let mut max_c = vec![1u64; moe_ord];
            warm.iter().for_each(|&(cnt, ml, _)| max_c[ml] = max_c[ml].max(cnt));
            let mut jobs = Vec::new();
            for (slot, &(cnt, ml, e)) in warm.iter().enumerate().take_while(|(_, w)| w.0 > 0) {
                b.freq[ml][e] = ((cnt as f64 / max_c[ml] as f64) * 63.0).round() as u16 + 1;
                if slot >= b.at.len() {
                    continue;
                }
                let (_, _, k1, k2) = b.experts[ml][e];
                b.owner[slot] = Some((ml as u32, e as u32));
                b.slot_of[ml][e] = slot as u32;
                init_tab[ml * cfg.num_experts + e] = b.place(slot as u32, k1, k2);
                jobs.push((ml, e, slot as u32));
            }
            let taken = jobs.len() as u32;
            b.free.retain(|_, v| {
                v.retain(|&s| s >= taken);
                !v.is_empty()
            });
            // in the file's order, a batch at a time (the queue stages what it is given until the submit)
            jobs.sort_by_key(|&(ml, e, _)| b.experts[ml][e].0);
            let t0 = std::time::Instant::now();
            for chunk in jobs.chunks(128) {
                ready(&chunk.iter().flat_map(|&(ml, e, _)| [b.experts[ml][e].0, b.experts[ml][e].1]).collect::<Vec<_>>());
                b.fill(c, &segs, model, chunk, cfg.latent_dim)?;
                c.queue.submit(None);
                let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
            }
            crate::nemochonk_host::release_experts(model.uid());
            b.loads = 0;
            tracing::info!(
                "mistral_large5 wgpu: pre-warmed {} of {} expert slots from the routing profile in {:.1}s",
                jobs.len(),
                b.owner.len(),
                t0.elapsed().as_secs_f64()
            );
        }
        if b.host && warm.first().is_some_and(|w| w.0 > 0) {
            // `warm` runs from the most used expert to the least: those without a slot, then the card's from the last on
            let tensors = |&(_, ml, e): &(u64, usize, usize)| [b.experts[ml][e].0, b.experts[ml][e].1];
            let on_card = |&&(_, ml, e): &&(u64, usize, usize)| b.slot_of[ml][e] != FULL;
            let missed: Vec<usize> = warm.iter().filter(|w| !on_card(w)).flat_map(tensors).collect();
            let spare: Vec<usize> = warm.iter().rev().filter(on_card).flat_map(tensors).collect();
            crate::nemochonk_host::hold_experts(model, &missed, &spare, false);
            let held = crate::nemochonk_host::ExpertBytes::of(model);
            let leaves = |s: &u32| b.owner[*s as usize].is_none_or(|(ml, e)| held.spares(b.experts[ml as usize][e as usize].1));
            b.loose = (0..b.owner.len() as u32).filter(leaves).collect();
        }
        if !b.all {
            tracing::info!(
                "mistral_large5 wgpu: {} expert slots on the card for {} experts; misses {}",
                b.owner.len(),
                b.experts.iter().map(Vec::len).sum::<usize>(),
                if b.host { "computed by the host (CMF_NC_WGPU_HOST=0: read into the bank)" } else { "read into the bank" }
            );
        }
        c.queue
            .write_buffer(&u, pl.tab_base as u64 * 4, bytemuck::cast_slice(&init_tab));
        c.queue.write_buffer(&u, pl.width_base as u64 * 4, bytemuck::cast_slice(&b.width.concat()));
    }

    let bg0 = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("nc-bg0"),
        layout: &bgl[0],
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &prm,
                    offset: 0,
                    size: std::num::NonZeroU64::new((PW * 4) as u64),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: s.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: u.as_entire_binding(),
            },
        ],
    });
    let bg1 = if array {
        let views: Vec<_> = segs.iter().map(|b| b.as_entire_buffer_binding()).collect();
        c.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nc-bg1"),
            layout: &bgl[1],
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::BufferArray(&views),
            }],
        })
    } else {
        let entries: Vec<_> = segs
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        c.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nc-bg1"),
            layout: &bgl[1],
            entries: &entries,
        })
    };

    let dma_stage = if bank.as_ref().is_some_and(|b| !b.all) {
        // a prompt block's experts of one layer (`promo_budget`)
        super::host_mem::sysmem_buffer(&c.device, 256 << 20, false).or_else(|| super::host_mem::sysmem_buffer(&c.device, 32 << 20, false))
    } else {
        None
    };
    let y_stage = if bank.as_ref().is_some_and(|b| b.host) {
        super::host_mem::sysmem_buffer(&c.device, (rows * cfg.top_k * cfg.latent_dim * 4) as u64, false)
    } else {
        None
    };

    c.queue.submit(None);
    let _ = c.device.poll(wgpu::PollType::wait_indefinitely());

    Ok(Dev {
        uid: model.uid(),
        pipes,
        bg: [bg0, bg1],
        prm,
        prm_cap,
        a,
        s,
        s_snap,
        u,
        segs,
        stage,
        pick_stage,
        dma_stage,
        dma_copies: Vec::new(),
        row_sg: has_sg,
        q4_experts,
        y_stage,
        y_copies: Vec::new(),
        layers: dl,
        draft: draft.map(|d| d.0),
        bank,
        pl,
        rows,
        cap: ctx,
        norm,
        wide_readout,
        head,
        vocab,
        prof: Prof::new(c),
        jobs_scr: Vec::with_capacity(512),
        prm_scr: Vec::with_capacity(512 * PW),
        emb_batch: Vec::new(),
        emb_row: Vec::new(),
        picks_scr: Vec::new(),
        host_scr: Default::default(),
        host_ix: Vec::new(),
        host_jobs: Vec::new(),
        host_out: Vec::new(),
        lat_host: Vec::new(),
        evicted: Vec::new(),
        last_sub: None,
        moves: Vec::new(),
        dma_half: false,
        host_ns: 0,
        pick_ns: 0,
        sub_ns: 0,
        fwd_ns: 0,
        calls: 0,
        rows_done: 0,
        stat_at: [0; 8],
    })
}

/// Answers of `map_async`, a message for each buffer, and the submission they wait for.
type MapRx = (std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>, Option<wgpu::SubmissionIndex>);

/// The next answer of a `map_async`. The thread asks again and again for the first 20 ms instead of sleeping: a step has one
/// such wait a MoE layer, and waking up would cost as much as the card's own work in it.
fn wait_map(c: &Ctx, (rx, submission): &MapRx) -> Res<()> {
    let t0 = std::time::Instant::now();
    loop {
        match rx.try_recv() {
            Ok(r) => return r.map_err(|e| e.to_string()),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => return Err("no answer".into()),
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
        let long = t0.elapsed().as_millis() > 20;
        let _ = c.device.poll(match long {
            true => wgpu::PollType::Wait { submission_index: submission.clone(), timeout: None },
            false => wgpu::PollType::Poll,
        });
        std::hint::spin_loop();
    }
}

/// The choice of a MoE layer's experts (`Place::pidx`, their weights in `pwt`) and the latent rows they take, from the
/// layer's shortcut input.
fn route_jobs(pl: &Places, cfg: &Cfg, (gate, down, bias): (&Mat, &Mat, At), n: usize, sg: bool, jobs: &mut Vec<Job>) {
    let dim4 = cfg.dim / 4;
    jobs.extend(mv_jobs(
        &[
            Mv { m: gate, x_f: pl.sc_x, xs_f: dim4, y_f: pl.lg, ys_f: cfg.num_experts.next_multiple_of(4) / 4 },
            Mv { m: down, x_f: pl.sc_x, xs_f: dim4, y_f: pl.lat, ys_f: cfg.latent_dim / 4 },
        ],
        n,
        1.0,
        sg,
    ));
    jobs.push(job(
        K::MoeTopk,
        &[
            [pl.lg * 4, bias.seg, bias.w, pl.pidx],
            [pl.pwt, n as u32, cfg.routed_scale.to_bits(), cfg.router_bias_in_score_space as u32],
        ],
        [n, 1, 1],
    ));
}

/// The experts of `Places::pidx` with a place in the table at `tab_u` over their latent rows: `y1`, then `y2`.
fn expert_jobs(pl: &Places, cfg: &Cfg, q4: bool, n: usize, tab_u: u32, width_u: u32) -> [Job; 2] {
    let [(k1, rows1), (k2, rows2)] = match q4 {
        true => [(K::MoeW1Q4, 8 * EXPERT_KERNELS[0].2), (K::MoeW2Q4, 8 * EXPERT_KERNELS[1].2)],
        false => [(K::MoeExp, 8); 2],
    };
    let (picks, cs) = (n * cfg.top_k, cfg.clamp_scale.to_bits());
    [
        job(
            k1,
            &[[pl.lat, pl.y1, pl.pidx, tab_u], [0, n as u32, cs, width_u]],
            [cfg.exp_hidden_dim.div_ceil(rows1), picks, 1],
        ),
        job(
            k2,
            &[[pl.y1, pl.y2, pl.pidx, tab_u], [1, n as u32, 0, width_u]],
            [cfg.latent_dim.div_ceil(rows2), picks, 1],
        ),
    ]
}

/// Submit `jobs`, which end in `route_jobs`, and send the picks to `Dev::pick_stage`, with `lat` the latent rows to
/// `Dev::stage`: one message in the channel for each buffer that is mapped.
fn send_picks(c: &Ctx, d: &mut Dev, cfg: &Cfg, n: usize, lat: bool, jobs: &[Job]) -> Res<MapRx> {
    let bytes = (n * cfg.top_k * 4) as u64;
    let lat_bytes = (n * cfg.latent_dim * 4) as u64;
    dispatch_jobs(c, d, jobs, Some((d.pl.pidx as u64 * 4, bytes)), lat.then_some((d.pl.lat as u64 * 16, lat_bytes)))?;
    let (tx, rx) = std::sync::mpsc::channel();
    let tx2 = tx.clone();
    d.pick_stage.slice(..bytes).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    if lat {
        d.stage.slice(..lat_bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
    }
    Ok((rx, d.last_sub.clone()))
}

/// A sparse-attention layer: `Places::x` into its caches at `pos..pos + n`, its answer in `mix_out`.
#[allow(clippy::too_many_arguments)]
fn dsa_jobs(pl: &Places, cfg: &Cfg, ds: &DsaD, cur_pos: usize, n: usize, cap: usize, sg: bool, jobs: &mut Vec<Job>) {
    let dim4 = cfg.dim / 4;
    let mqa_q_dim = cfg.mqa_heads * cfg.mqa_hd;
    let mqa_kv_dim = cfg.mqa_kv_heads * cfg.mqa_hd;
    let ix_eps_b = (cfg.ix_eps as f32).to_bits();
    jobs.extend(mv_jobs(
        &[
            Mv { m: &ds.wq, x_f: pl.x, xs_f: dim4, y_f: pl.mq, ys_f: mqa_q_dim / 4 },
            Mv { m: &ds.wk, x_f: pl.x, xs_f: dim4, y_f: pl.mk, ys_f: mqa_kv_dim / 4 },
            Mv { m: &ds.wv, x_f: pl.x, xs_f: dim4, y_f: pl.mv, ys_f: mqa_kv_dim / 4 },
        ],
        n,
        1.0,
        sg,
    ));
    let (ik_c, has_ix) = match &ds.indexer {
        Some(ix) => {
            jobs.push(job(
                K::LayerNorm,
                &[
                    [pl.x, pl.q_in, ix.q_in_norm_w.seg, ix.q_in_norm_w.w],
                    [ix.q_in_norm_b.seg, ix.q_in_norm_b.w, n as u32, dim4 as u32],
                    [ix_eps_b, 0, 0, 0],
                ],
                [n, 1, 1],
            ));
            jobs.extend(mv_jobs(
                &[Mv {
                    m: &ix.wq_b,
                    x_f: pl.q_in,
                    xs_f: dim4,
                    y_f: pl.iq,
                    ys_f: (cfg.ix_nh * cfg.ix_hd) / 4,
                }],
                n,
                1.0,
                sg,
            ));
            jobs.extend(mv_jobs(
                &[Mv {
                    m: &ix.wk,
                    x_f: pl.x,
                    xs_f: dim4,
                    y_f: pl.ik,
                    ys_f: cfg.ix_hd / 4,
                }],
                n,
                1.0,
                sg,
            ));
            jobs.push(job(
                K::LayerNorm,
                &[
                    [pl.ik, pl.ik_n, ix.k_norm_w.seg, ix.k_norm_w.w],
                    [ix.k_norm_b.seg, ix.k_norm_b.w, n as u32, (cfg.ix_hd / 4) as u32],
                    [ix_eps_b, 0, 0, 0],
                ],
                [n, 1, 1],
            ));
            (ix.ik_cache, 1u32)
        }
        None => (0u32, 0u32),
    };

    let kv8 = mqa_kv_dim / 8;
    let id8 = cfg.ix_hd / 8;
    let put_tot = (n * kv8).max(n * id8);
    jobs.push(job(
        K::DsaKvPut,
        &[
            [pl.mk, pl.mv, pl.ik_n, ds.k_cache],
            [ds.v_cache, ik_c, cur_pos as u32, n as u32],
            [kv8 as u32, id8 as u32, has_ix, 0],
        ],
        [put_tot.div_ceil(256), 1, 1],
    ));

    let run_sparse = ds.use_sparse && ds.indexer.is_some();
    if let Some(ix) = &ds.indexer {
        if run_sparse {
            let w_scale = ((cfg.ix_nh * cfg.ix_hd) as f32).sqrt().recip();
            jobs.extend(mv_jobs(
                &[Mv {
                    m: &ix.weights_proj,
                    x_f: pl.x,
                    xs_f: dim4,
                    y_f: pl.iw,
                    ys_f: cfg.ix_nh.next_multiple_of(4) / 4,
                }],
                n,
                w_scale,
                sg,
            ));
            jobs.push(job(
                K::DsaIscore,
                &[
                    [pl.iq, pl.iw * 4, ix.ik_cache, pl.ix_scores],
                    [cur_pos as u32, n as u32, cap as u32, 0],
                ],
                [(cur_pos + n).div_ceil(8), n, 1],
            ));
            jobs.push(job(
                K::DsaIsel,
                &[
                    [pl.ix_scores, pl.sel_pos, pl.sel_cnt, cur_pos as u32],
                    [n as u32, cap as u32, 0, 0],
                ],
                [n, 1, 1],
            ));
        }
    }

    jobs.push(job(
        K::DsaAttn,
        &[
            [pl.mq, pl.dsa_o, ds.k_cache, ds.v_cache],
            [pl.sel_pos, pl.sel_cnt, cur_pos as u32, n as u32],
            [run_sparse as u32, 0, 0, 0],
        ],
        [cfg.mqa_heads, n, 1],
    ));
    jobs.extend(mv_jobs(
        &[Mv {
            m: &ds.wo,
            x_f: pl.dsa_o,
            xs_f: mqa_q_dim / 4,
            y_f: pl.mix_out,
            ys_f: dim4,
        }],
        n,
        1.0,
        sg,
    ));
}

/// Experts `up` (MoE layer, expert, slot) into their slots, with their places in the card's table: through a half of
/// `Dev::dma_stage` where they fit (the submit that reads the other half may still be on its way), else by the queue.
fn load_experts(c: &Ctx, d: &mut Dev, model: &Arc<CmfModel>, cfg: &Cfg, up: &[(usize, usize, u32)]) -> Res<()> {
    if up.is_empty() {
        return Ok(());
    }
    let bank = d.bank.as_mut().ok_or("no bank")?;
    let staged = d.dma_stage.as_ref().is_some_and(|dma| {
        let half = dma.size() / 2;
        d.dma_half = !d.dma_half;
        let from = u64::from(d.dma_half) * half;
        let ok = bank.stage_dma(dma, from..from + half, model, up, cfg.latent_dim, &mut d.dma_copies);
        if !ok {
            d.dma_copies.clear();
        }
        ok
    });
    if !staged {
        bank.fill(c, &d.segs, model, up, cfg.latent_dim)?;
    }
    for &(ml, e, s) in up {
        let (_, _, k1, k2) = bank.experts[ml][e];
        let at = d.pl.tab_base as usize + ml * cfg.num_experts + e;
        c.queue.write_buffer(&d.u, (at * 4) as u64, bytemuck::bytes_of(&bank.place(s, k1, k2)));
    }
    Ok(())
}

/// The moves the last admission decided on, in a submit of their own: while the card is busy with what it was given before.
fn move_experts(c: &Ctx, d: &mut Dev, model: &Arc<CmfModel>, cfg: &Cfg) -> Res<()> {
    let up = std::mem::take(&mut d.moves);
    if up.is_empty() {
        return Ok(());
    }
    for (l0, e0) in d.evicted.drain(..) {
        let at = d.pl.tab_base as usize + l0 * cfg.num_experts + e0;
        c.queue.write_buffer(&d.u, (at * 4) as u64, bytemuck::bytes_of(&FULL));
    }
    load_experts(c, d, model, cfg, &up)?;
    dispatch_jobs(c, d, &[], None, None)
}

/// Bytes of a GDP layer's state in `S`: the three convolution tails and the scan's matrix, side by side from `conv_q` on.
fn gdp_state_bytes(cfg: &Cfg) -> u64 {
    let tail = cfg.gdp_conv_k.saturating_sub(1) * (cfg.gdp_qk_heads * cfg.gdp_qk_hd * (1 + cfg.gdp_nh) + cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd);
    ((tail + cfg.gdp_v_heads * cfg.gdp_v_hd * cfg.gdp_qk_hd) * 4) as u64
}

/// The GDP states out to `Dev::s_snap` before a draft check, or back from it.
fn copy_gdp_states(d: &Dev, cfg: &Cfg, enc: &mut wgpu::CommandEncoder, back: bool) {
    let bytes = gdp_state_bytes(cfg);
    let gdps = d.layers.iter().filter_map(|l| if let MixerD::Gdp(gdp) = &l.mixer { Some(gdp.conv_q as u64 * 16) } else { None });
    for (at, i) in gdps.zip(0u64..) {
        if back {
            enc.copy_buffer_to_buffer(&d.s_snap, i * bytes, &d.s, at, bytes);
        } else {
            enc.copy_buffer_to_buffer(&d.s, at, &d.s_snap, i * bytes, bytes);
        }
    }
}

/// The convolutions and the scan of a GDP layer over `n` rows of `x`: they move the layer's state on and leave `gdp_o`.
fn gdp_scan_jobs(pl: &Places, gdp: &GdpD, cfg: &Cfg, x: GdpIn, n: usize, jobs: &mut Vec<Job>) {
    let q_dim4 = (cfg.gdp_qk_heads * cfg.gdp_qk_hd) / 4;
    let k_dim4 = (cfg.gdp_qk_heads * cfg.gdp_nh * cfg.gdp_qk_hd) / 4;
    let v_dim4 = (cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd) / 4;
    jobs.push(job(
        K::GdpConvSiluQkv,
        &[
            [x.q, pl.qc, gdp.q_conv.seg, gdp.q_conv.w],
            [gdp.conv_q, q_dim4 as u32, x.k, pl.kc],
            [gdp.k_conv.seg, gdp.k_conv.w, gdp.conv_k, k_dim4 as u32],
            [x.v, pl.vc, gdp.v_conv.seg, gdp.v_conv.w],
            [gdp.conv_v, v_dim4 as u32, n as u32, 0],
        ],
        [(q_dim4 + k_dim4 + v_dim4).div_ceil(256), 1, 1],
    ));
    let (has_lb, lb_b) = cfg.decay_lower_bound.map_or((0, 0), |v| (1u32, v.to_bits()));
    jobs.push(job(
        K::GdpScan,
        &[
            [pl.qc, pl.kc, pl.vc, x.gate],
            [x.decay * 4, x.beta * 4, pl.gdp_o, gdp.s],
            [gdp.a_log.seg, gdp.a_log.w, gdp.dt_bias.seg, gdp.dt_bias.w],
            [gdp.o_norm.seg, gdp.o_norm.w, n as u32, (cfg.eps as f32).to_bits()],
            [has_lb, lb_b, 0, 0],
        ],
        [cfg.gdp_v_heads, 1, 1],
    ));
}

fn dispatch_jobs(
    c: &Ctx,
    d: &mut Dev,
    jobs: &[Job],
    pick_copy: Option<(u64, u64)>,
    logits_copy: Option<(u64, u64)>,
) -> Res<()> {
    if jobs.is_empty() && pick_copy.is_none() && logits_copy.is_none() && d.dma_copies.is_empty() && d.y_copies.is_empty() {
        return Ok(());
    }
    if jobs.len() > d.prm_cap {
        return Err(format!("nemochonk wgpu: {} jobs > prm_cap {}", jobs.len(), d.prm_cap));
    }
    let t_sub = std::time::Instant::now();
    d.prm_scr.clear();
    for jb in jobs {
        d.prm_scr.extend_from_slice(&jb.p);
    }
    if !d.prm_scr.is_empty() {
        c.queue.write_buffer(&d.prm, 0, bytemuck::cast_slice(&d.prm_scr));
    }
    let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("nc-step"),
    });
    if !d.dma_copies.is_empty() {
        if let Some(dma) = &d.dma_stage {
            for &(src_off, seg, dst_off, bytes) in &d.dma_copies {
                enc.copy_buffer_to_buffer(&dma.buffer, src_off, &d.segs[seg], dst_off, bytes);
            }
        }
        d.dma_copies.clear();
    }
    if let Some(y) = &d.y_stage {
        for (from, to, bytes) in d.y_copies.drain(..) {
            enc.copy_buffer_to_buffer(&y.buffer, from, &d.a, to, bytes);
        }
    }
    let mut ts_pairs: Vec<(K, u32)> = Vec::new();
    if !jobs.is_empty() {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("nc-pass"),
            timestamp_writes: None,
        });
        pass.set_bind_group(1, &d.bg[1], &[]);
        for (i, jb) in jobs.iter().enumerate() {
            pass.set_pipeline(&d.pipes[jb.k as usize]);
            pass.set_bind_group(0, &d.bg[0], &[(i * PW * 4) as u32]);
            if let Some(p) = &d.prof {
                let qi = (ts_pairs.len() as u32) * 2;
                if qi + 1 < p.cap {
                    pass.write_timestamp(&p.q, qi);
                    ts_pairs.push((jb.k, qi));
                }
            }
            pass.dispatch_workgroups(jb.grid[0], jb.grid[1], jb.grid[2]);
            if let Some((_, qi)) = ts_pairs.last().filter(|&&(_, q)| i + 1 == jobs.len() || q / 2 == i as u32) {
                if let Some(p) = &d.prof {
                    pass.write_timestamp(&p.q, qi + 1);
                }
            }
        }
    }
    if let Some((u_off, bytes)) = pick_copy {
        enc.copy_buffer_to_buffer(&d.u, u_off, &d.pick_stage, 0, bytes);
    }
    if let Some((a_off, bytes)) = logits_copy {
        enc.copy_buffer_to_buffer(&d.a, a_off, &d.stage, 0, bytes);
    }
    if let Some(p) = &d.prof {
        if !ts_pairs.is_empty() {
            let nq = (ts_pairs.len() * 2) as u32;
            enc.resolve_query_set(&p.q, 0..nq, &p.buf, 0);
            enc.copy_buffer_to_buffer(&p.buf, 0, &p.stage, 0, nq as u64 * 8);
        }
    }
    d.last_sub = Some(c.queue.submit(Some(enc.finish())));
    d.sub_ns += t_sub.elapsed().as_nanos() as u64;
    if let Some(p) = &mut d.prof {
        if !ts_pairs.is_empty() {
            let nq = ts_pairs.len() * 2;
            let sl = p.stage.slice(..nq as u64 * 8);
            let (tx, rx) = std::sync::mpsc::channel();
            sl.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
            if rx.recv().ok().and_then(Result::ok).is_some() {
                if let Ok(data) = sl.get_mapped_range() {
                    let ts: &[u64] = bytemuck::cast_slice(&data);
                    let ns_per_tick = c.queue.get_timestamp_period() as f64;
                    for &(k, qi) in &ts_pairs {
                        let dt = ts[qi as usize + 1].saturating_sub(ts[qi as usize]) as f64 * ns_per_tick / 1e6;
                        p.ms[k as usize] += dt;
                    }
                }
            }
            p.stage.unmap();
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
fn forward_(
    c: &Ctx,
    d: &mut Dev,
    g: &Globals,
    cpu: &[Layer],
    cfg: &Cfg,
    ids: &[u32],
    pos0: usize,
    want: bool,
    spec: bool,
    logits: &mut Vec<f32>,
    media: Option<&crate::nemochonk_vision::Media>,
) -> Res<()> {
    let dim = cfg.dim;
    let dim4 = dim / 4;
    let q_dim4 = (cfg.gdp_qk_heads * cfg.gdp_qk_hd) / 4;
    let k_dim4 = (cfg.gdp_qk_heads * cfg.gdp_nh * cfg.gdp_qk_hd) / 4;
    let v_dim4 = (cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd) / 4;
    let o_dim = cfg.gdp_v_heads * cfg.gdp_v_hd;
    let lat_dim = cfg.latent_dim;
    let exp_dim = cfg.exp_hidden_dim;
    let lat4 = lat_dim / 4;
    let eps_b = (cfg.eps as f32).to_bits();
    let mf_b = cfg.max_forget.to_bits();
    let cs_b = cfg.clamp_scale.to_bits();

    let mut at = 0usize;
    let mut emb_row = std::mem::take(&mut d.emb_row);
    emb_row.resize(dim, 0.0);
    let mut emb_batch = std::mem::take(&mut d.emb_batch);
    let mut jobs = std::mem::take(&mut d.jobs_scr);

    let run_res: Res<()> = (|| {
        while at < ids.len() {
            let n = (ids.len() - at).min(d.rows);
            let cur_pos = pos0 + at;
            let last = at + n == ids.len();
            // rows of logits: every one of a draft check (one call: `spec_verify` asks for no more), else the last if wanted
            let out_rows = if spec { n } else { (want && last) as usize };

            emb_batch.resize(n * dim, 0.0);
            for (i, &id) in ids[at..at + n].iter().enumerate() {
                if let Some(row) = media.and_then(|m| m.row(cur_pos + i)) {
                    emb_batch[i * dim..(i + 1) * dim].copy_from_slice(row);
                } else {
                    emb_row.fill(0.0);
                    if (id as usize) < g.embed.rows() {
                        g.embed.row_f32(id as usize, &mut emb_row);
                    }
                    emb_batch[i * dim..(i + 1) * dim].copy_from_slice(&emb_row);
                }
            }
            c.queue
                .write_buffer(&d.a, d.pl.emb as u64 * 16, bytemuck::cast_slice(&emb_batch[..n * dim]));

            jobs.clear();
            let t_fwd = std::time::Instant::now();
        let init_tot = n * cfg.num_residuals * dim4;
        jobs.push(job(
            K::WideInit,
            &[[d.pl.emb, d.pl.streams, n as u32, 0]],
            [init_tot.div_ceil(256), 1, 1],
        ));

        let resident = d.bank.as_ref().is_none_or(|b| b.all);
        let split = !resident && d.bank.as_ref().is_some_and(|b| b.host);
        let layers_len = d.layers.len();
        let mut li = 0usize;
        while li < layers_len {
            let l = &d.layers[li];
            if let FfnD::Moe(m) = &l.ffn {
                jobs.push(job(
                    K::WideReadNorm2,
                    &[
                        [d.pl.streams, d.pl.x, l.attn_wr.read.seg, l.attn_wr.read.w],
                        [l.input_norm.seg, l.input_norm.w, d.pl.sc_x, m.shortcut_read.seg],
                        [m.shortcut_read.w, m.shortcut_norm.seg, m.shortcut_norm.w, n as u32],
                        [eps_b, 0, 0, 0],
                    ],
                    [n, 2, 1],
                ));
            } else {
                jobs.push(job(
                    K::WideReadNorm,
                    &[
                        [d.pl.streams, d.pl.x, l.attn_wr.read.seg, l.attn_wr.read.w],
                        [l.input_norm.seg, l.input_norm.w, n as u32, eps_b],
                        [0, 0, 0, 0],
                    ],
                    [n, 1, 1],
                ));
            }

            // The choice of a layer's experts takes no part of its mixer. With the host's share of them it goes first, so that
            // the card has the mixer to do while the choice is on its way and the host computes.
            let route = match &l.ffn {
                FfnD::Moe(m) => Some((m.gate, m.down, m.bias)),
                _ => None,
            };
            let mut picks = None;
            if let Some((gate, down, bias)) = route.filter(|_| split) {
                route_jobs(&d.pl, cfg, (&gate, &down, bias), n, d.row_sg, &mut jobs);
                picks = Some(send_picks(c, d, cfg, n, true, &jobs)?);
                jobs.clear();
            }
            let l = &d.layers[li];

            match &l.mixer {
                MixerD::Gdp(gdp) => {
                    let GdpIn { q, k, v, gate, decay, beta } = if spec { gdp.spec } else { d.pl.gdp_in() };
                    jobs.extend(mv_jobs(
                        &[
                            Mv { m: &gdp.wq, x_f: d.pl.x, xs_f: dim4, y_f: q, ys_f: q_dim4 },
                            Mv { m: &gdp.wk, x_f: d.pl.x, xs_f: dim4, y_f: k, ys_f: k_dim4 },
                            Mv { m: &gdp.wv, x_f: d.pl.x, xs_f: dim4, y_f: v, ys_f: v_dim4 },
                            Mv { m: &gdp.wg, x_f: d.pl.x, xs_f: dim4, y_f: gate, ys_f: o_dim / 4 },
                            Mv { m: &gdp.w_decay, x_f: d.pl.x, xs_f: dim4, y_f: decay, ys_f: cfg.gdp_v_heads.next_multiple_of(4) / 4 },
                            Mv { m: &gdp.w_beta, x_f: d.pl.x, xs_f: dim4, y_f: beta, ys_f: (cfg.gdp_v_heads * cfg.gdp_nh).next_multiple_of(4) / 4 },
                        ],
                        n,
                        1.0,
                        d.row_sg,
                    ));
                    gdp_scan_jobs(&d.pl, gdp, cfg, GdpIn { q, k, v, gate, decay, beta }, n, &mut jobs);
                    jobs.extend(mv_jobs(
                        &[Mv { m: &gdp.wo, x_f: d.pl.gdp_o, xs_f: o_dim / 4, y_f: d.pl.mix_out, ys_f: dim4 }],
                        n,
                        1.0,
                        d.row_sg,
                    ));
                }
                MixerD::Dsa(ds) => dsa_jobs(&d.pl, cfg, ds, cur_pos, n, d.cap, d.row_sg, &mut jobs),
            }

            jobs.push(job(
                K::WideWrite,
                &[
                    [d.pl.streams, d.pl.mix_out, l.attn_wr.write.seg, l.attn_wr.write.w],
                    [l.attn_wr.ret.seg, l.attn_wr.ret.w, n as u32, mf_b],
                ],
                [init_tot.div_ceil(256), 1, 1],
            ));

            let ffn_pair = l.ffn_wr.as_ref().zip(l.post_norm.as_ref()).map(|(wr, pn)| (wr.read, wr.write, wr.ret, *pn));
            if let Some((ffn_read, ffn_write, ffn_ret, post_norm)) = ffn_pair {
                jobs.push(job(
                    K::WideReadNorm,
                    &[
                        [d.pl.streams, d.pl.x, ffn_read.seg, ffn_read.w],
                        [post_norm.seg, post_norm.w, n as u32, eps_b],
                        [0, 0, 0, 0],
                    ],
                    [n, 1, 1],
                ));
                match &l.ffn {
                    FfnD::None => {}
                    FfnD::Dense { w1, w2 } => {
                        jobs.extend(mv_jobs(
                            &[Mv { m: w1, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.dh, ys_f: cfg.hidden_dim / 4 }],
                            n,
                            1.0,
                            d.row_sg,
                        ));
                        let tot4 = n * (cfg.hidden_dim / 4);
                        jobs.push(job(
                            K::ClampedRelu2,
                            &[[d.pl.dh, d.pl.dh, tot4 as u32, cs_b]],
                            [tot4.div_ceil(256), 1, 1],
                        ));
                        jobs.extend(mv_jobs(
                            &[Mv { m: w2, x_f: d.pl.dh, xs_f: cfg.hidden_dim / 4, y_f: d.pl.ffn_out, ys_f: dim4 }],
                            n,
                            1.0,
                            d.row_sg,
                        ));
                    }
                    FfnD::Moe(m) => {
                        let moe_ord = m.moe_ord;
                        let (tab_u, width_u) = (m.tab_u, m.width_u);
                        let (m_down, m_up, m_sh0, m_sh1, m_bias, m_norm, m_gate) =
                            (m.down, m.up, m.shared0, m.shared1, m.bias, m.norm, m.gate);
                        if !split {
                            route_jobs(&d.pl, cfg, (&m_gate, &m_down, m_bias), n, d.row_sg, &mut jobs);
                        }
                        let experts = expert_jobs(&d.pl, cfg, d.q4_experts, n, tab_u, width_u);
                        let sh0 = Mv { m: &m_sh0, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.sh_h, ys_f: exp_dim / 4 };
                        let sh1 = Mv { m: &m_sh1, x_f: d.pl.sh_h, xs_f: exp_dim / 4, y_f: d.pl.sh_out, ys_f: dim4 };
                        let up = Mv { m: &m_up, x_f: d.pl.acc_n, xs_f: lat4, y_f: d.pl.ffn_out, ys_f: dim4 };
                        let stot4 = n * (exp_dim / 4);
                        let relu = job(
                            K::ClampedRelu2,
                            &[[d.pl.sh_h, d.pl.sh_h, stot4 as u32, cs_b]],
                            [stot4.div_ceil(256), 1, 1],
                        );
                        if !resident {
                            // The choice comes to the host, which admits missing experts into `Bank`; with `Bank::host` the latent
                            // rows come along, for the experts the host computes.
                            let nk = n * cfg.top_k;
                            let bytes = (nk * 4) as u64;
                            let lat_bytes = (n * lat_dim * 4) as u64;
                            let rx = if let Some(rx) = picks.take() {
                                // The card goes on without the answer: its table of places says which picks are its own (the
                                // expert kernels pass over the others, FULL), and the shared expert needs none.
                                jobs.extend(experts);
                                jobs.extend(mv_jobs(&[sh0], n, 1.0, d.row_sg));
                                jobs.push(relu);
                                jobs.extend(mv_jobs(&[sh1], n, 1.0, d.row_sg));
                                dispatch_jobs(c, d, &jobs, None, None)?;
                                jobs.clear();
                                move_experts(c, d, &g.model, cfg)?;
                                rx
                            } else {
                                let rx = send_picks(c, d, cfg, n, false, &jobs)?;
                                jobs.clear();
                                rx
                            };
                            let t_pick = std::time::Instant::now();
                            for _ in 0..1 + split as usize {
                                wait_map(c, &rx).map_err(|e| format!("pick map: {e}"))?;
                            }
                            d.picks_scr.resize(nk, 0);
                            {
                                let view = d.pick_stage.slice(..bytes).get_mapped_range().map_err(|e| format!("pick map view: {e}"))?;
                                d.picks_scr[..nk].copy_from_slice(bytemuck::cast_slice(&view));
                            }
                            d.pick_stage.unmap();
                            if split {
                                d.lat_host.resize(n * lat_dim, 0.0);
                                {
                                    let view = d.stage.slice(..lat_bytes).get_mapped_range().map_err(|e| format!("latent map view: {e}"))?;
                                    d.lat_host[..n * lat_dim].copy_from_slice(bytemuck::cast_slice(&view));
                                }
                                d.stage.unmap();
                            }
                            d.pick_ns += t_pick.elapsed().as_nanos() as u64;

                            let bank = d.bank.as_mut().unwrap();
                            if split {
                                let room = d.dma_stage.as_ref().map_or(usize::MAX, |s| (s.size() / 2 / bank.largest) as usize);
                                let moves = promo_budget(n).min(room);
                                d.moves = bank.admit_split(moe_ord, &d.picks_scr[..nk], moves, &mut d.host_ix, &mut d.evicted);
                            } else {
                                let misses = bank.admit(moe_ord, &d.picks_scr[..nk]).ok_or("expert picks exceed Bank slots")?;
                                d.host_scr.read_cold(&g.model, &bank.tensors(&misses));
                                load_experts(c, d, &g.model, cfg, &misses)?;
                                jobs.extend(experts);
                            }
                        } else {
                            jobs.extend(experts);
                        }
                        if split && !d.host_ix.is_empty() {
                            // The experts the card does not hold: their rows of `y2` go up ahead of the kernel that combines them.
                            let FfnBlock::Moe(m_cpu) = &cpu[li].ffn else {
                                return Err("not a MoE layer on the host".into());
                            };
                            d.host_jobs.clear();
                            d.host_jobs.extend(d.host_ix.iter().map(|&i| (d.picks_scr[i] as usize, i / cfg.top_k)));
                            d.host_out.resize(d.host_ix.len() * lat_dim, 0.0);
                            let t_host = std::time::Instant::now();
                            crate::nemochonk_host::host_experts(
                                &g.model,
                                m_cpu,
                                &d.host_jobs,
                                &d.lat_host[..n * lat_dim],
                                cfg,
                                &mut d.host_out,
                                &mut d.host_scr,
                            );
                            d.host_ns += t_host.elapsed().as_nanos() as u64;
                            let row_bytes = lat_dim as u64 * 4;
                            for (k, (row, &i)) in (0u64..).zip(d.host_out.chunks_exact(lat_dim).zip(&d.host_ix)) {
                                let at = (d.pl.y2 as u64 + (i * lat4) as u64) * 16;
                                let row: &[u8] = bytemuck::cast_slice(row);
                                if d.y_stage.as_ref().is_some_and(|y| y.write(k * row_bytes, row)) {
                                    d.y_copies.push((k * row_bytes, at, row_bytes));
                                } else {
                                    c.queue.write_buffer(&d.a, at, row);
                                }
                            }
                        }
                        jobs.push(job(
                            K::MoeCombineNorm,
                            &[
                                [d.pl.y2, d.pl.pwt, m_norm.seg, m_norm.w],
                                [d.pl.acc_n, n as u32, eps_b, 0],
                            ],
                            [n, 1, 1],
                        ));
                        if split {
                            jobs.extend(mv_jobs(&[up], n, 1.0, d.row_sg));
                        } else {
                            jobs.extend(mv_jobs(&[up, sh0], n, 1.0, d.row_sg));
                            jobs.push(relu);
                            jobs.extend(mv_jobs(&[sh1], n, 1.0, d.row_sg));
                        }
                        let add4 = n * dim4;
                        jobs.push(job(
                            K::AddVec,
                            &[[d.pl.ffn_out, d.pl.sh_out, add4 as u32, 0]],
                            [add4.div_ceil(256), 1, 1],
                        ));
                    }
                }
                jobs.push(job(
                    K::WideWrite,
                    &[
                        [d.pl.streams, d.pl.ffn_out, ffn_write.seg, ffn_write.w],
                        [ffn_ret.seg, ffn_ret.w, n as u32, mf_b],
                    ],
                    [init_tot.div_ceil(256), 1, 1],
                ));
            }
            li += 1;
        }

        // the draft layer takes every row
        let fin_rows = if d.draft.is_some() { n } else { out_rows };
        if fin_rows > 0 {
            jobs.push(job(
                K::WideReadNorm,
                &[
                    [d.pl.streams, d.pl.fin, d.wide_readout.seg, d.wide_readout.w],
                    [d.norm.seg, d.norm.w, fin_rows as u32, eps_b],
                    [(n - fin_rows) as u32, 0, 0, 0],
                ],
                [fin_rows, 1, 1],
            ));
        }
        if out_rows > 0 {
            let hm = d.head;
            jobs.extend(mv_jobs(
                &[Mv {
                    m: &hm,
                    x_f: d.pl.fin + ((fin_rows - out_rows) * dim4) as u32,
                    xs_f: dim4,
                    y_f: d.pl.logits,
                    ys_f: d.vocab / 4,
                }],
                out_rows,
                1.0,
                d.row_sg,
            ));
        }

        let lbytes = (out_rows * d.vocab * 4) as u64;
        let logits_copy = (out_rows > 0).then_some((d.pl.logits as u64 * 16, lbytes));
        dispatch_jobs(c, d, &jobs, None, logits_copy)?;

        if out_rows > 0 {
            let sl = d.stage.slice(..lbytes);
            let (tx, rx) = std::sync::mpsc::channel();
            sl.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let rx = (rx, d.last_sub.clone());
            move_experts(c, d, &g.model, cfg)?;
            if !spec {
                draft_follow(c, d, cfg, cur_pos, n)?;
            }
            let sl = d.stage.slice(..lbytes);
            wait_map(c, &rx).map_err(|e| format!("logits map: {e}"))?;
            logits.resize(out_rows * d.vocab, 0.0);
            {
                let view = sl.get_mapped_range().map_err(|e| format!("logits map view: {e}"))?;
                logits.copy_from_slice(bytemuck::cast_slice(&view));
            }
            d.stage.unmap();
        } else {
            move_experts(c, d, &g.model, cfg)?;
            draft_follow(c, d, cfg, cur_pos, n)?;
            let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
        }

        d.fwd_ns += t_fwd.elapsed().as_nanos() as u64;
        d.calls += 1;
        d.rows_done += n as u64;
        d.host_stat();
        if let Some(p) = &mut d.prof {
            p.calls += 1;
            p.rows += n as u64;
            if n > 1 || p.calls % 64 == 0 {
                let tot: f64 = p.ms.iter().sum();
                let parts: Vec<String> = ENTRY
                    .iter()
                    .zip(&p.ms)
                    .filter(|&(_, &v)| v > 0.01)
                    .map(|(nm, &v)| format!("{nm} {:.2}", v / p.calls as f64))
                    .collect();
                tracing::info!(
                    "mistral_large5 wgpu ({} calls, {} rows, {:.2} ms/call): {}",
                    p.calls,
                    p.rows,
                    tot / p.calls as f64,
                    parts.join(" | ")
                );
            }
        }
        at += n;
        }
        Ok(())
    })();

    d.emb_row = emb_row;
    d.emb_batch = emb_batch;
    d.jobs_scr = jobs;
    run_res
}

#[allow(clippy::too_many_arguments)]
pub fn forward(
    g: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    seq_id: u64,
    ids: &[u32],
    pos0: usize,
    want: bool,
    logits: &mut Vec<f32>,
    media: Option<&crate::nemochonk_vision::Media>,
) -> bool {
    if ids.is_empty() {
        return false;
    }
    if DECLINED.lock().unwrap().contains(&seq_id) {
        return false;
    }
    let Some(c) = super::ctx() else { return false };
    let uid = g.model.uid();
    let mut guard = DEVICES.lock().unwrap();
    // Caches of another conversation are no start for the middle of this one.
    if pos0 > 0 && !guard.as_ref().is_some_and(|(m, holder, _)| *m == uid && *holder == seq_id) {
        return false;
    }
    if guard.as_ref().is_none_or(|(m_uid, _, _)| *m_uid != uid) {
        *guard = None;
        match build(c, &g.model, g, layers, cfg) {
            Ok(d) => *guard = Some((uid, seq_id, d)),
            Err(e) => {
                if std::env::var("CMF_NC_DEBUG").is_ok() {
                    eprintln!("[nemochonk-wgpu] build declined: {e}");
                }
                crate::nemochonk_host::release_experts(uid);
                tracing::warn!("mistral_large5 on wgpu declined: {e}; CPU fallback");
                DECLINED.lock().unwrap().push(seq_id);
                return false;
            }
        }
    }
    let (_, holder_seq, d) = guard.as_mut().unwrap();
    if pos0 == 0 {
        // Clear persistent GDP state in S (KV caches overwrite by position)
        let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nc-zero"),
        });
        for l in &d.layers {
            if let MixerD::Gdp(gdp) = &l.mixer {
                enc.clear_buffer(&d.s, gdp.conv_q as u64 * 16, Some(gdp_state_bytes(cfg)));
            }
        }
        c.queue.submit(Some(enc.finish()));
        *holder_seq = seq_id;
    }
    if pos0 + ids.len() > d.cap {
        tracing::warn!(
            "mistral_large5 on wgpu: position {} exceeds cache cap {}",
            pos0 + ids.len(),
            d.cap
        );
        return false;
    }
    match forward_(c, d, g, layers, cfg, ids, pos0, want, false, logits, media) {
        Ok(()) => true,
        Err(e) => {
            if std::env::var("CMF_NC_DEBUG").is_ok() {
                eprintln!("[nemochonk-wgpu] forward error: {e}");
            }
            tracing::error!("mistral_large5 on wgpu error: {e}");
            *holder_seq = NOBODY;
            false
        }
    }
}

/// `ids` (the token at hand, then its drafts) from `pos0` on in one call: every row's logits, or with `greedy_only` every row's
/// pick. The recurrent states move past all of them; [`spec_restore`] takes them back to the rows that held.
#[allow(clippy::too_many_arguments)]
pub fn spec_verify(
    g: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    seq_id: u64,
    ids: &[u32],
    pos0: usize,
    greedy_only: bool,
    out_ids: &mut Vec<u32>,
    out_logits: &mut Vec<f32>,
    media: Option<&crate::nemochonk_vision::Media>,
) -> bool {
    let Some(c) = super::ctx() else { return false };
    let mut guard = DEVICES.lock().unwrap();
    let Some((uid, holder_seq, d)) = guard.as_mut() else { return false };
    let n = ids.len();
    if *uid != g.model.uid() || *holder_seq != seq_id || n < 2 || n > d.rows.min(SPEC_MAX) || pos0 == 0 || pos0 + n > d.cap {
        return false;
    }
    let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nc-snap") });
    copy_gdp_states(d, cfg, &mut enc, false);
    c.queue.submit(Some(enc.finish()));
    if let Err(e) = forward_(c, d, g, layers, cfg, ids, pos0, true, true, out_logits, media) {
        tracing::error!("mistral_large5 on wgpu, draft check: {e}");
        *holder_seq = NOBODY;
        return false;
    }
    if greedy_only {
        out_ids.clear();
        out_ids.extend(out_logits.chunks_exact(d.vocab).map(crate::sampler::argmax));
    }
    true
}

/// After [`spec_verify`]: the recurrent states as after its first `keep` rows. The attention caches go by position.
pub fn spec_restore(cfg: &Cfg, seq_id: u64, keep: usize) -> bool {
    let Some(c) = super::ctx() else { return false };
    let mut guard = DEVICES.lock().unwrap();
    let Some((_, holder_seq, d)) = guard.as_mut() else { return false };
    if *holder_seq != seq_id || keep > d.rows.min(SPEC_MAX) {
        return false;
    }
    let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nc-restore") });
    copy_gdp_states(d, cfg, &mut enc, true);
    c.queue.submit(Some(enc.finish()));
    if keep == 0 {
        return true;
    }
    let mut jobs = Vec::new();
    for l in &d.layers {
        if let MixerD::Gdp(gdp) = &l.mixer {
            gdp_scan_jobs(&d.pl, gdp, cfg, gdp.spec, keep, &mut jobs);
        }
    }
    if let Err(e) = dispatch_jobs(c, d, &jobs, None, None) {
        tracing::error!("mistral_large5 on wgpu, back to the drafts that held: {e}");
        *holder_seq = NOBODY;
        return false;
    }
    true
}

/// The draft layer over `n` pairs from position `pos` on: hidden rows at `h`, embeddings at `e` (vec4 in `A`). Its own hidden
/// rows go to `DraftAt::h`; with `pick` the last row's best token goes to `DraftAt::arg`.
#[allow(clippy::too_many_arguments)]
fn draft_jobs(d: &Dev, m: &DraftD, cfg: &Cfg, pos: usize, n: usize, h: u32, e: u32, pick: bool, jobs: &mut Vec<Job>) {
    let (pl, sg) = (&d.pl, d.row_sg);
    let (dim4, lat4, exp4) = (cfg.dim / 4, cfg.latent_dim / 4, cfg.exp_hidden_dim / 4);
    let (eps, cs) = ((cfg.eps as f32).to_bits(), cfg.clamp_scale.to_bits());
    let norm = |x: u32, out: u32, stride: usize, w: At, a: u32, b: u32| {
        job(K::RmsNorm, &[[x, out, w.seg, w.w], [a, b, n as u32, eps], [stride as u32, 0, 0, 0]], [n, 1, 1])
    };
    jobs.push(norm(e, m.at.cat, 2 * dim4, m.norm_e, FULL, FULL));
    jobs.push(norm(h, m.at.cat + dim4 as u32, 2 * dim4, m.norm_h, FULL, FULL));
    jobs.extend(mv_jobs(&[Mv { m: &m.linear, x_f: m.at.cat, xs_f: 2 * dim4, y_f: m.at.h, ys_f: dim4 }], n, 1.0, sg));
    jobs.push(norm(m.at.h, pl.x, dim4, m.attn_norm, FULL, FULL));
    dsa_jobs(pl, cfg, &m.dsa, pos, n, d.cap, sg, jobs);
    jobs.push(norm(m.at.h, pl.sc_x, dim4, m.ffn_norm, pl.mix_out, FULL));
    route_jobs(pl, cfg, (&m.gate, &m.down, m.bias), n, sg, jobs);
    jobs.extend(expert_jobs(pl, cfg, m.q4 && sg, n, m.tab_u, m.width_u));
    jobs.extend(mv_jobs(&[Mv { m: &m.shared[0], x_f: pl.sc_x, xs_f: dim4, y_f: pl.sh_h, ys_f: exp4 }], n, 1.0, sg));
    let tot = n * exp4;
    jobs.push(job(K::ClampedRelu2, &[[pl.sh_h, pl.sh_h, tot as u32, cs]], [tot.div_ceil(256), 1, 1]));
    jobs.push(job(
        K::MoeCombineNorm,
        &[[pl.y2, pl.pwt, m.moe_norm.seg, m.moe_norm.w], [pl.acc_n, n as u32, eps, 0]],
        [n, 1, 1],
    ));
    jobs.extend(mv_jobs(
        &[
            Mv { m: &m.up, x_f: pl.acc_n, xs_f: lat4, y_f: pl.ffn_out, ys_f: dim4 },
            Mv { m: &m.shared[1], x_f: pl.sh_h, xs_f: exp4, y_f: pl.sh_out, ys_f: dim4 },
        ],
        n,
        1.0,
        sg,
    ));
    jobs.push(norm(m.at.h, m.at.out, dim4, m.norm, pl.ffn_out, pl.sh_out));
    if pick {
        let x_f = m.at.out + ((n - 1) * dim4) as u32;
        jobs.extend(mv_jobs(&[Mv { m: &d.head, x_f, xs_f: dim4, y_f: pl.logits, ys_f: d.vocab / 4 }], 1, 1.0, sg));
        let parts = d.vocab.div_ceil(4096);
        let p = [[pl.logits, m.at.arg_tmp, (d.vocab / 4) as u32, m.at.arg], [parts as u32, 0, 0, 0]];
        jobs.push(job(K::ArgPart, &p, [parts, 1, 1]));
        jobs.push(job(K::ArgAll, &p, [1, 1, 1]));
    }
}

/// The pairs that wait go through the draft layer. With `pick`: the hidden row the next draft starts from, and the best token
/// is on its way to `DraftAt::arg`, in the jobs returned; else everything is submitted.
fn draft_flush(c: &Ctx, d: &mut Dev, m: &mut DraftD, cfg: &Cfg, pick: bool) -> Res<(u32, Vec<Job>)> {
    let dim4 = cfg.dim / 4;
    let (mut done, mut row, mut jobs) = (0usize, 0usize, Vec::new());
    while done < m.len {
        let n = (m.len - done).min(d.rows);
        let at = (done * dim4) as u32;
        let last = done + n == m.len;
        draft_jobs(d, m, cfg, m.pos + done, n, m.at.wait_h + at, m.at.wait_e + at, pick && last, &mut jobs);
        if !(pick && last) {
            dispatch_jobs(c, d, &jobs, None, None)?;
            jobs.clear();
        }
        (done, row) = (done + n, n - 1);
    }
    m.len = 0;
    Ok((m.at.h + (row * dim4) as u32, jobs))
}

/// `n` pairs from position `pos` on join those that wait: the first with the main model's hidden row `DraftAt::last` when
/// `first`, the others with the rows of its last call; the embeddings are that call's, from row `e0` on. Then `DraftAt::last`
/// is the last call's row `last`.
#[allow(clippy::too_many_arguments)]
fn draft_wait(c: &Ctx, d: &mut Dev, m: &mut DraftD, cfg: &Cfg, pos: usize, n: usize, first: bool, e0: usize, last: usize) -> Res<()> {
    let dim4 = cfg.dim / 4;
    if m.len > 0 && (m.pos + m.len != pos || m.len + n > DRAFT_WAIT) {
        draft_flush(c, d, m, cfg, false)?;
    }
    if m.len == 0 {
        m.pos = pos;
    }
    let mut jobs = Vec::new();
    let mut copy = |to: u32, row: usize, from: u32, from_row: usize, rows: usize| {
        if rows > 0 {
            let p = [to + (row * dim4) as u32, from + (from_row * dim4) as u32, (rows * dim4) as u32, 0];
            jobs.push(job(K::CopyRows, &[p], [(rows * dim4).div_ceil(256), 1, 1]));
        }
    };
    let own = usize::from(first).min(n);
    copy(m.at.wait_h, m.len, m.at.last, 0, own);
    copy(m.at.wait_h, m.len + own, d.pl.fin, 0, n - own);
    copy(m.at.wait_e, m.len, d.pl.emb, e0, n);
    copy(m.at.last, 0, d.pl.fin, last, 1);
    m.len += n;
    dispatch_jobs(c, d, &jobs, None, None)
}

/// After a call of the main model with the `n` tokens from `cur_pos` on: what the draft layer has to know of them.
fn draft_follow(c: &Ctx, d: &mut Dev, cfg: &Cfg, cur_pos: usize, n: usize) -> Res<()> {
    let Some(mut m) = d.draft.take() else { return Ok(()) };
    let res = if cur_pos == 0 {
        m.len = 0;
        draft_wait(c, d, &mut m, cfg, 0, n - 1, false, 1, n - 1)
    } else {
        draft_wait(c, d, &mut m, cfg, cur_pos - 1, n, true, 0, n - 1)
    };
    d.draft = Some(m);
    res
}

/// Whether the drafts of Mistral's own layer are there for the model on the card.
pub fn has_mtp() -> bool {
    DEVICES.lock().unwrap().as_ref().is_some_and(|(_, _, d)| d.draft.is_some())
}

/// Up to `k` tokens that may follow `anchor`, the token at position `next_pos`, each from the one before and with the chance of
/// all of them so far; no more of them once it is below `go_on`.
#[allow(clippy::too_many_arguments)]
pub fn mtp_draft(
    g: &Globals,
    cfg: &Cfg,
    seq_id: u64,
    anchor: u32,
    next_pos: usize,
    k: usize,
    go_on: f32,
    out: &mut Vec<(u32, f32)>,
) -> bool {
    out.clear();
    let Some(c) = super::ctx() else { return false };
    let mut guard = DEVICES.lock().unwrap();
    let Some((uid, holder_seq, d)) = guard.as_mut() else { return false };
    if *uid != g.model.uid() || *holder_seq != seq_id || k == 0 || next_pos == 0 || next_pos - 1 + k > d.cap {
        return false;
    }
    let Some(mut m) = d.draft.take() else { return false };
    let dim4 = cfg.dim / 4;
    let res = (|| -> Res<()> {
        if m.len > 0 && (m.pos + m.len != next_pos - 1 || m.len == DRAFT_WAIT) {
            draft_flush(c, d, &mut m, cfg, false)?;
        }
        let (mut tok, mut h, mut chance) = (anchor, 0u32, 1.0f32);
        let mut row = vec![0f32; cfg.dim];
        for j in 0..k {
            row.fill(0.0);
            if (tok as usize) < g.embed.rows() {
                g.embed.row_f32(tok as usize, &mut row);
            }
            let at = (m.len * dim4) as u32;
            c.queue.write_buffer(&d.a, (m.at.wait_e + at) as u64 * 16, bytemuck::cast_slice(&row));
            let mut jobs = Vec::new();
            if j == 0 {
                if m.len == 0 {
                    m.pos = next_pos - 1;
                }
                jobs.push(job(K::CopyRows, &[[m.at.wait_h + at, m.at.last, dim4 as u32, 0]], [dim4.div_ceil(256), 1, 1]));
                m.len += 1;
                if m.len > d.rows {
                    dispatch_jobs(c, d, &jobs, None, None)?;
                    jobs.clear();
                }
                let (from, more) = draft_flush(c, d, &mut m, cfg, true)?;
                h = from;
                jobs.extend(more);
            } else {
                draft_jobs(d, &m, cfg, next_pos - 1 + j, 1, h, m.at.wait_e, true, &mut jobs);
                h = m.at.h;
            }
            dispatch_jobs(c, d, &jobs, Some((m.at.arg as u64 * 4, 8)), None)?;
            let (tx, rx) = std::sync::mpsc::channel();
            d.pick_stage.slice(..8).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            wait_map(c, &(rx, d.last_sub.clone()))?;
            let [best, share]: [u32; 2] = {
                let view = d.pick_stage.slice(..8).get_mapped_range().map_err(|e| e.to_string())?;
                bytemuck::pod_read_unaligned(&view[..8])
            };
            d.pick_stage.unmap();
            (tok, chance) = (best, chance * f32::from_bits(share));
            out.push((tok, chance));
            if chance < go_on {
                break;
            }
        }
        Ok(())
    })();
    d.draft = Some(m);
    if let Err(e) = res {
        tracing::error!("mistral_large5 on wgpu, draft layer: {e}");
        *holder_seq = NOBODY;
        out.clear();
        return false;
    }
    true
}

/// After a draft check at `pos0` that kept `a` drafts: the draft layer follows. `own`: the drafts were its own, so it has seen
/// the token before them.
pub fn mtp_commit(cfg: &Cfg, seq_id: u64, pos0: usize, a: usize, own: bool) -> bool {
    let Some(c) = super::ctx() else { return false };
    let mut guard = DEVICES.lock().unwrap();
    let Some((_, holder_seq, d)) = guard.as_mut() else { return false };
    if *holder_seq != seq_id || pos0 == 0 || a >= d.rows.min(SPEC_MAX) {
        return false;
    }
    let Some(mut m) = d.draft.take() else { return true };
    let res = match own {
        true => draft_wait(c, d, &mut m, cfg, pos0, a, false, 1, a),
        false => draft_wait(c, d, &mut m, cfg, pos0 - 1, a + 1, true, 0, a),
    };
    d.draft = Some(m);
    if let Err(e) = res {
        tracing::error!("mistral_large5 on wgpu, draft layer: {e}");
        *holder_seq = NOBODY;
        return false;
    }
    true
}

/// Picks served by the card, picks computed by the host, experts written to the bank since the model was built.
pub fn cache_stats() -> (u64, u64, u64) {
    let g = DEVICES.lock().unwrap();
    g.as_ref().and_then(|(_, _, d)| d.bank.as_ref()).map_or((0, 0, 0), |b| (b.hits, b.host_jobs, b.loads))
}

pub fn holds(seq_id: u64) -> bool {
    DEVICES.lock().unwrap().as_ref().is_some_and(|(_, holder, _)| *holder == seq_id)
}

pub fn reset(seq_id: u64) {
    DECLINED.lock().unwrap().retain(|&x| x != seq_id);
}
