//! Mistral 5 / NemoChonk (`mistral_large5`) on wgpu (Vulkan / DX12 / Metal).
//! Resident when every expert fits in VRAM (one `queue.submit` per call);
//! streams routed experts through an LRU `Bank` when experts exceed VRAM.

use super::Ctx;
use crate::nemochonk::{Cfg, FfnBlock, Globals, Layer, Mixer};
use crate::qtensor::QTensor;
use cortiq_core::{CmfModel, TensorDtype};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

type Res<T> = Result<T, String>;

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
}

const KERNELS: usize = 19;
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
    Data(Vec<f32>),
}

struct Lay {
    cap: u64,
    seg: u32,
    off: u64,
    puts: Vec<(u32, u64, Put)>,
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
        self.puts.push((
            at.seg,
            at.w as u64 * 16,
            Put::Tensor(t.model_idx().ok_or("weight outside CMF file")?),
        ));
        Ok(Mat {
            at,
            rows: t.rows(),
            cols: t.cols(),
            kind,
        })
    }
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
    let next = std::sync::atomic::AtomicUsize::new(0);
    let bad = std::sync::atomic::AtomicBool::new(false);
    let one = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(&(seg, off, idx)) = puts.get(i) else { break };
            let src = model.entry_bytes(&model.tensors[idx]);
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
}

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

/// Expert slot bank across segments `seg0..`.
struct Bank {
    seg0: usize,
    per: usize,
    slot: u64,
    experts: Vec<Vec<(usize, usize, u32, u32)>>, // [moe_li][e] = (w1_idx, w2_idx, k1, k2)
    /// `[moe_li][e]`: an expert's neurons, fewer than the layer's where the file leaves the dead ones out.
    width: Vec<Vec<u32>>,
    slot_of: Vec<Vec<u32>>,
    owner: Vec<Option<(u32, u32)>>,
    last: Vec<u64>,
    tick: u64,
    all: bool,
    loads: u64,
    hits: u64,
}

impl Bank {
    fn place(&self, s: u32, k1: u32, k2: u32) -> u32 {
        let seg = self.seg0 + s as usize / self.per;
        let page = ((s as usize % self.per) as u64 * self.slot / PAGE) as u32;
        (page & 0xFFFFF) | ((seg as u32) << 20) | ((k1 & 3) << 28) | ((k2 & 3) << 30)
    }

    fn fill(&mut self, c: &Ctx, segs: &[wgpu::Buffer], model: &Arc<CmfModel>, jobs: &[(usize, usize, u32)], lat: usize) -> Res<()> {
        let mut puts: Vec<(usize, u64, usize)> = Vec::with_capacity(jobs.len() * 2);
        for &(ml, e, s) in jobs {
            let (i1, i2, k1, _) = self.experts[ml][e];
            let seg = self.seg0 + s as usize / self.per;
            let base = (s as usize % self.per) as u64 * self.slot;
            let off2 = mat_bytes(k1, self.width[ml][e] as usize, lat).next_multiple_of(16);
            puts.push((seg, base, i1));
            puts.push((seg, base + off2, i2));
        }
        write_tensors(c, segs, model, &puts)?;
        self.loads += jobs.len() as u64;
        Ok(())
    }

    fn stage_dma(
        &mut self,
        dma: &super::host_mem::SysBuf,
        model: &Arc<CmfModel>,
        jobs: &[(usize, usize, u32)],
        lat: usize,
        out_copies: &mut Vec<(u64, usize, u64, u64)>,
    ) -> bool {
        let mut plan: Vec<(u64, usize, u64, usize, u64)> = Vec::with_capacity(jobs.len() * 2);
        let mut off = 0u64;
        for &(ml, e, s) in jobs {
            let (i1, i2, k1, _) = self.experts[ml][e];
            let seg = self.seg0 + s as usize / self.per;
            let base = (s as usize % self.per) as u64 * self.slot;
            let off2 = mat_bytes(k1, self.width[ml][e] as usize, lat).next_multiple_of(16);
            for (dst_off, idx) in [(base, i1), (base + off2, i2)] {
                let len = model.tensors[idx].nbytes as u64;
                let padded = len.next_multiple_of(16);
                if off + padded > dma.size() {
                    return false;
                }
                plan.push((off, seg, dst_off, idx, len));
                off += padded;
            }
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let nt = plan
            .len()
            .min(std::thread::available_parallelism().map_or(8, |n| n.get()).min(16));
        let run = || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(&(src_off, _, _, idx, _)) = plan.get(i) else { break };
            let src = model.entry_bytes(&model.tensors[idx]);
            dma.write(src_off, src);
        };
        if nt <= 1 {
            run();
        } else {
            std::thread::scope(|sc| (0..nt).for_each(|_| drop(sc.spawn(run))));
        }
        for (src_off, seg, dst_off, _, len) in plan {
            out_copies.push((src_off, seg, dst_off, len.next_multiple_of(4)));
        }
        self.loads += jobs.len() as u64;
        true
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

struct Dev {
    pipes: Vec<wgpu::ComputePipeline>,
    bg: [wgpu::BindGroup; 2],
    prm: wgpu::Buffer,
    prm_cap: usize,
    a: wgpu::Buffer,
    s: wgpu::Buffer,
    u: wgpu::Buffer,
    segs: Vec<wgpu::Buffer>,
    stage: wgpu::Buffer,
    pick_stage: wgpu::Buffer,
    dma_stage: Option<super::host_mem::SysBuf>,
    dma_copies: Vec<(u64, usize, u64, u64)>,
    layers: Vec<LayerD>,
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
}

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

struct Mv<'a> {
    m: &'a Mat,
    x_f: u32,
    xs_f: usize,
    y_f: u32,
    ys_f: usize,
}

fn mv_jobs(jobs: &[Mv], n: usize, scale: f32) -> Job {
    let use4 = n >= 4;
    let mut rows = vec![[jobs.len() as u32, n as u32, scale.to_bits(), 0]];
    let mut end = 0usize;
    for j in jobs {
        end += j.m.rows.div_ceil(8);
        rows.push([j.m.at.seg, j.m.at.w, j.m.cols as u32, j.m.kind]);
        rows.push([j.m.rows as u32, 0, j.m.rows as u32, end as u32]);
        rows.push([j.x_f * 4, (j.xs_f * 4) as u32, j.y_f * 4, (j.ys_f * 4) as u32]);
    }
    if use4 {
        job(K::Mv4, &rows, [end, n.div_ceil(4), 1])
    } else {
        job(K::Mv, &rows, [end, n, 1])
    }
}

static DEVICES: Mutex<Option<(u64, u64, Dev)>> = Mutex::new(None);
static DECLINED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// The holder after a failed call: the caches belong to no conversation.
const NOBODY: u64 = u64::MAX;

fn source(cfg: &Cfg, segs: usize, array: bool, has_sg: bool) -> String {
    let mut s = String::new();
    let _ = has_sg;
    if array {
        s += "enable wgpu_binding_array;\nstruct Seg { v: array<vec4<u32>> };\n";
    }
    for (n, v) in [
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
    ] {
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
              }\n";
    }
    s + SRC
}

fn pipelines(
    c: &Ctx,
    cfg: &Cfg,
    segs: usize,
    array: bool,
    has_sg: bool,
) -> Res<(Vec<wgpu::ComputePipeline>, [wgpu::BindGroupLayout; 2])> {
    let dev = &c.device;
    let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("nemochonk-wgpu"),
        source: wgpu::ShaderSource::Wgsl(source(cfg, segs, array, has_sg).into()),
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
    let pipes = ENTRY
        .iter()
        .map(|e| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(e),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(e),
                compilation_options: super::pco(),
                cache: c.pipeline_cache.as_ref(),
            })
        })
        .collect();
    match pollster::block_on(scope.pop()) {
        Some(e) => Err(format!("nemochonk WGSL build failed: {e}")),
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
    };

    let mut dl = Vec::with_capacity(layers.len());
    let mut bank_width: Vec<Vec<u32>> = Vec::new();
    let mut bank_experts: Vec<Vec<(usize, usize, u32, u32)>> = Vec::new();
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

    for l in layers {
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
                };
                MixerD::Gdp(Box::new(g_d))
            }
            Mixer::Dsa(d) => {
                let idx_d = match &d.indexer {
                    Some(ix) => Some(IndexerD {
                        wq_b: lay.qt(&ix.wq_b)?,
                        wk: lay.f32_mat(&ix.wk, cfg.ix_hd, dim)?,
                        weights_proj: lay.f32_mat(&ix.weights_proj, cfg.ix_nh, dim)?,
                        q_in_norm_w: lay.vec(&ix.q_in_norm_w)?,
                        q_in_norm_b: lay.vec(&ix.q_in_norm_b)?,
                        k_norm_w: lay.vec(&ix.k_norm_w)?,
                        k_norm_b: lay.vec(&ix.k_norm_b)?,
                        ik_cache: take_s(ctx * (cfg.ix_hd / 8)),
                    }),
                    None => None,
                };
                MixerD::Dsa(Box::new(DsaD {
                    wq: lay.qt(&d.wq)?,
                    wk: lay.qt(&d.wk)?,
                    wv: lay.qt(&d.wv)?,
                    wo: lay.qt(&d.wo)?,
                    indexer: idx_d,
                    use_sparse: d.use_sparse,
                    k_cache: take_s(ctx * (mqa_kv_dim / 8)),
                    v_cache: take_s(ctx * (mqa_kv_dim / 8)),
                }))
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
                bank_width.push(m.experts.iter().map(|[w1, _]| w1.rows() as u32).collect());
                for [w1, w2] in &m.experts {
                    let k1 = mat_kind(w1).unwrap();
                    let k2 = mat_kind(w2).unwrap();
                    let need = (mat_bytes(k1, w1.rows(), cfg.latent_dim).next_multiple_of(16)
                        + mat_bytes(k2, cfg.latent_dim, w2.cols()))
                    .next_multiple_of(PAGE);
                    max_exp_slot = max_exp_slot.max(need);
                    exps.push((
                        w1.model_idx().ok_or("expert w1 outside file")?,
                        w2.model_idx().ok_or("expert w2 outside file")?,
                        k1,
                        k2,
                    ));
                }
                bank_experts.push(exps);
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
        fin: take_a(dim),
        logits: take_a(vocab),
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

    let a_bytes = (a4 as u64 * 16).max(64);
    let s_bytes = (s_words as u64 * 16).max(64);
    let u_bytes = (u32_at as u64 * 4).max(64);

    // Compute expert bank allocation
    let total_exps: usize = bank_experts.iter().map(Vec::len).sum();
    let (bank, total_segs, seg_sizes) = if total_exps == 0 {
        let mut sz = vec![cap; dense_segs];
        sz[dense_segs - 1] = lay.off.max(256).next_multiple_of(256);
        (None, dense_segs, sz)
    } else {
        let per = (cap / max_exp_slot) as usize;
        if per == 0 {
            return Err(format!("expert slot ({} MB) exceeds binding limit", max_exp_slot >> 20));
        }
        let budget = c.vram_budget.saturating_sub(c.resident.load(Ordering::Relaxed));
        let spare = (budget / 20).min(1 << 30);
        let own = a_bytes + s_bytes + u_bytes;
        let room = (budget.saturating_sub(dense_bytes + own + spare) / max_exp_slot) as usize;
        let room = room.min(max_segs.saturating_sub(dense_segs) * per);
        let all = room >= total_exps && std::env::var("CMF_NC_STREAM").as_deref() != Ok("1");
        let n_slots = if all {
            total_exps
        } else {
            let min_s = rows * cfg.top_k + 4;
            if room < min_s {
                return Err(format!(
                    "mistral_large5 wgpu: {} slots fit beside {:.2} GB dense weights, need at least {min_s}",
                    room,
                    dense_bytes as f64 / 1e9
                ));
            }
            room
        };
        let exp_segs = n_slots.div_ceil(per);
        let mut sz = vec![cap; dense_segs];
        sz[dense_segs - 1] = lay.off.max(256).next_multiple_of(256);
        for k in 0..exp_segs {
            let left = n_slots - k * per;
            sz.push((left.min(per) as u64 * max_exp_slot).next_multiple_of(256));
        }
        let bank = Bank {
            seg0: dense_segs,
            per,
            slot: max_exp_slot,
            experts: bank_experts,
            width: bank_width,
            slot_of: (0..moe_ord).map(|_| vec![FULL; cfg.num_experts]).collect(),
            owner: vec![None; n_slots],
            last: vec![0; n_slots],
            tick: 0,
            all,
            loads: 0,
            hits: 0,
        };
        (Some(bank), dense_segs + exp_segs, sz)
    };

    let has_sg = c.device.features().contains(wgpu::Features::SUBGROUP)
        && c.bake_sg.is_some()
        && std::env::var("CMF_NC_SUBGROUP").as_deref() != Ok("0");
    let (pipes, bgl) = pipelines(c, cfg, total_segs, array, has_sg)?;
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
    let u = mk_buf("nc-u", u_bytes, rw_usage);
    let stage = mk_buf(
        "nc-stage",
        (vocab * 4).max(256) as u64,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let pick_stage = mk_buf(
        "nc-pick",
        (rows * cfg.top_k * 4).max(64) as u64,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );

    // Upload dense weights & params into `segs`
    let mut tensor_puts = Vec::new();
    for (seg, off, put) in lay.puts {
        match put {
            Put::Tensor(idx) => tensor_puts.push((seg as usize, off, idx)),
            Put::Data(v) => c.queue.write_buffer(&segs[seg as usize], off, bytemuck::cast_slice(&v)),
        }
    }
    write_tensors(c, &segs, model, &tensor_puts)?;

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
        super::host_mem::sysmem_buffer(&c.device, 32 << 20, false)
    } else {
        None
    };

    c.queue.submit(None);
    let _ = c.device.poll(wgpu::PollType::wait_indefinitely());

    Ok(Dev {
        pipes,
        bg: [bg0, bg1],
        prm,
        prm_cap,
        a,
        s,
        u,
        segs,
        stage,
        pick_stage,
        dma_stage,
        dma_copies: Vec::new(),
        layers: dl,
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
    })
}

fn dispatch_jobs(
    c: &Ctx,
    d: &mut Dev,
    jobs: &[Job],
    pick_copy: Option<(u64, u64)>,
    logits_copy: Option<(u64, u64)>,
) -> Res<()> {
    if jobs.is_empty() && pick_copy.is_none() && logits_copy.is_none() && d.dma_copies.is_empty() {
        return Ok(());
    }
    if jobs.len() > d.prm_cap {
        return Err(format!("nemochonk wgpu: {} jobs > prm_cap {}", jobs.len(), d.prm_cap));
    }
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
    c.queue.submit(Some(enc.finish()));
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
    cfg: &Cfg,
    ids: &[u32],
    pos0: usize,
    want: bool,
    logits: &mut Vec<f32>,
    media: Option<&crate::nemochonk_vision::Media>,
) -> Res<()> {
    let dim = cfg.dim;
    let dim4 = dim / 4;
    let q_dim4 = (cfg.gdp_qk_heads * cfg.gdp_qk_hd) / 4;
    let k_dim4 = (cfg.gdp_qk_heads * cfg.gdp_nh * cfg.gdp_qk_hd) / 4;
    let v_dim4 = (cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd) / 4;
    let o_dim = cfg.gdp_v_heads * cfg.gdp_v_hd;
    let mqa_q_dim = cfg.mqa_heads * cfg.mqa_hd;
    let mqa_kv_dim = cfg.mqa_kv_heads * cfg.mqa_hd;
    let lat_dim = cfg.latent_dim;
    let exp_dim = cfg.exp_hidden_dim;
    let lat4 = lat_dim / 4;
    let ne_s = cfg.num_experts.next_multiple_of(4);
    let eps_b = (cfg.eps as f32).to_bits();
    let ix_eps_b = (cfg.ix_eps as f32).to_bits();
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
            let want_last = want && last;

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
        let init_tot = n * cfg.num_residuals * dim4;
        jobs.push(job(
            K::WideInit,
            &[[d.pl.emb, d.pl.streams, n as u32, 0]],
            [init_tot.div_ceil(256), 1, 1],
        ));

        let resident = d.bank.as_ref().is_none_or(|b| b.all);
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

            match &l.mixer {
                MixerD::Gdp(gdp) => {
                    jobs.push(mv_jobs(
                        &[
                            Mv { m: &gdp.wq, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.q, ys_f: q_dim4 },
                            Mv { m: &gdp.wk, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.k, ys_f: k_dim4 },
                            Mv { m: &gdp.wv, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.v, ys_f: v_dim4 },
                            Mv { m: &gdp.wg, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.gate, ys_f: o_dim / 4 },
                            Mv { m: &gdp.w_decay, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.decay, ys_f: cfg.gdp_v_heads.next_multiple_of(4) / 4 },
                            Mv { m: &gdp.w_beta, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.beta, ys_f: (cfg.gdp_v_heads * cfg.gdp_nh).next_multiple_of(4) / 4 },
                        ],
                        n,
                        1.0,
                    ));
                    jobs.push(job(
                        K::GdpConvSiluQkv,
                        &[
                            [d.pl.q, d.pl.qc, gdp.q_conv.seg, gdp.q_conv.w],
                            [gdp.conv_q, q_dim4 as u32, d.pl.k, d.pl.kc],
                            [gdp.k_conv.seg, gdp.k_conv.w, gdp.conv_k, k_dim4 as u32],
                            [d.pl.v, d.pl.vc, gdp.v_conv.seg, gdp.v_conv.w],
                            [gdp.conv_v, v_dim4 as u32, n as u32, 0],
                        ],
                        [(q_dim4 + k_dim4 + v_dim4).div_ceil(256), 1, 1],
                    ));
                    let (has_lb, lb_b) = match cfg.decay_lower_bound {
                        Some(v) => (1u32, v.to_bits()),
                        None => (0u32, 0u32),
                    };
                    jobs.push(job(
                        K::GdpScan,
                        &[
                            [d.pl.qc, d.pl.kc, d.pl.vc, d.pl.gate],
                            [d.pl.decay * 4, d.pl.beta * 4, d.pl.gdp_o, gdp.s],
                            [gdp.a_log.seg, gdp.a_log.w, gdp.dt_bias.seg, gdp.dt_bias.w],
                            [gdp.o_norm.seg, gdp.o_norm.w, n as u32, eps_b],
                            [has_lb, lb_b, 0, 0],
                        ],
                        [cfg.gdp_v_heads, 1, 1],
                    ));
                    jobs.push(mv_jobs(
                        &[Mv { m: &gdp.wo, x_f: d.pl.gdp_o, xs_f: o_dim / 4, y_f: d.pl.mix_out, ys_f: dim4 }],
                        n,
                        1.0,
                    ));
                }
                MixerD::Dsa(ds) => {
                    jobs.push(mv_jobs(
                        &[
                            Mv { m: &ds.wq, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.mq, ys_f: mqa_q_dim / 4 },
                            Mv { m: &ds.wk, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.mk, ys_f: mqa_kv_dim / 4 },
                            Mv { m: &ds.wv, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.mv, ys_f: mqa_kv_dim / 4 },
                        ],
                        n,
                        1.0,
                    ));
                    let (ik_c, has_ix) = match &ds.indexer {
                        Some(ix) => {
                            jobs.push(job(
                                K::LayerNorm,
                                &[
                                    [d.pl.x, d.pl.q_in, ix.q_in_norm_w.seg, ix.q_in_norm_w.w],
                                    [ix.q_in_norm_b.seg, ix.q_in_norm_b.w, n as u32, dim4 as u32],
                                    [ix_eps_b, 0, 0, 0],
                                ],
                                [n, 1, 1],
                            ));
                            jobs.push(mv_jobs(
                                &[Mv {
                                    m: &ix.wq_b,
                                    x_f: d.pl.q_in,
                                    xs_f: dim4,
                                    y_f: d.pl.iq,
                                    ys_f: (cfg.ix_nh * cfg.ix_hd) / 4,
                                }],
                                n,
                                1.0,
                            ));
                            jobs.push(mv_jobs(
                                &[Mv {
                                    m: &ix.wk,
                                    x_f: d.pl.x,
                                    xs_f: dim4,
                                    y_f: d.pl.ik,
                                    ys_f: cfg.ix_hd / 4,
                                }],
                                n,
                                1.0,
                            ));
                            jobs.push(job(
                                K::LayerNorm,
                                &[
                                    [d.pl.ik, d.pl.ik_n, ix.k_norm_w.seg, ix.k_norm_w.w],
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
                            [d.pl.mk, d.pl.mv, d.pl.ik_n, ds.k_cache],
                            [ds.v_cache, ik_c, cur_pos as u32, n as u32],
                            [kv8 as u32, id8 as u32, has_ix, 0],
                        ],
                        [put_tot.div_ceil(256), 1, 1],
                    ));

                    let run_sparse = ds.use_sparse && ds.indexer.is_some();
                    if let Some(ix) = &ds.indexer {
                        if run_sparse {
                            let w_scale = ((cfg.ix_nh * cfg.ix_hd) as f32).sqrt().recip();
                            jobs.push(mv_jobs(
                                &[Mv {
                                    m: &ix.weights_proj,
                                    x_f: d.pl.x,
                                    xs_f: dim4,
                                    y_f: d.pl.iw,
                                    ys_f: cfg.ix_nh.next_multiple_of(4) / 4,
                                }],
                                n,
                                w_scale,
                            ));
                            jobs.push(job(
                                K::DsaIscore,
                                &[
                                    [d.pl.iq, d.pl.iw * 4, ix.ik_cache, d.pl.ix_scores],
                                    [cur_pos as u32, n as u32, d.cap as u32, 0],
                                ],
                                [(cur_pos + n).div_ceil(8), n, 1],
                            ));
                            jobs.push(job(
                                K::DsaIsel,
                                &[
                                    [d.pl.ix_scores, d.pl.sel_pos, d.pl.sel_cnt, cur_pos as u32],
                                    [n as u32, d.cap as u32, 0, 0],
                                ],
                                [n, 1, 1],
                            ));
                        }
                    }

                    jobs.push(job(
                        K::DsaAttn,
                        &[
                            [d.pl.mq, d.pl.dsa_o, ds.k_cache, ds.v_cache],
                            [d.pl.sel_pos, d.pl.sel_cnt, cur_pos as u32, n as u32],
                            [run_sparse as u32, 0, 0, 0],
                        ],
                        [cfg.mqa_heads, n, 1],
                    ));
                    jobs.push(mv_jobs(
                        &[Mv {
                            m: &ds.wo,
                            x_f: d.pl.dsa_o,
                            xs_f: mqa_q_dim / 4,
                            y_f: d.pl.mix_out,
                            ys_f: dim4,
                        }],
                        n,
                        1.0,
                    ));
                }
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
                        jobs.push(mv_jobs(
                            &[Mv { m: w1, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.dh, ys_f: cfg.hidden_dim / 4 }],
                            n,
                            1.0,
                        ));
                        let tot4 = n * (cfg.hidden_dim / 4);
                        jobs.push(job(
                            K::ClampedRelu2,
                            &[[d.pl.dh, d.pl.dh, tot4 as u32, cs_b]],
                            [tot4.div_ceil(256), 1, 1],
                        ));
                        jobs.push(mv_jobs(
                            &[Mv { m: w2, x_f: d.pl.dh, xs_f: cfg.hidden_dim / 4, y_f: d.pl.ffn_out, ys_f: dim4 }],
                            n,
                            1.0,
                        ));
                    }
                    FfnD::Moe(m) => {
                        let moe_ord = m.moe_ord;
                        let (tab_u, width_u) = (m.tab_u, m.width_u);
                        let (m_down, m_up, m_sh0, m_sh1, m_bias, m_norm, m_gate) =
                            (m.down, m.up, m.shared0, m.shared1, m.bias, m.norm, m.gate);
                        jobs.push(mv_jobs(
                            &[
                                Mv { m: &m_gate, x_f: d.pl.sc_x, xs_f: dim4, y_f: d.pl.lg, ys_f: ne_s / 4 },
                                Mv { m: &m_down, x_f: d.pl.sc_x, xs_f: dim4, y_f: d.pl.lat, ys_f: lat4 },
                            ],
                            n,
                            1.0,
                        ));
                        jobs.push(job(
                            K::MoeTopk,
                            &[
                                [d.pl.lg * 4, m_bias.seg, m_bias.w, d.pl.pidx],
                                [
                                    d.pl.pwt,
                                    n as u32,
                                    cfg.routed_scale.to_bits(),
                                    cfg.router_bias_in_score_space as u32,
                                ],
                            ],
                            [n, 1, 1],
                        ));

                        if !resident {
                            // Flush queued dispatches + pick copy in a single submit, then admit missing experts into `Bank`.
                            let nk = n * cfg.top_k;
                            let bytes = (nk * 4) as u64;
                            dispatch_jobs(c, d, &jobs, Some((d.pl.pidx as u64 * 4, bytes)), None)?;
                            jobs.clear();
                            let sl = d.pick_stage.slice(..bytes);
                            let (tx, rx) = std::sync::mpsc::channel();
                            sl.map_async(wgpu::MapMode::Read, move |r| {
                                let _ = tx.send(r);
                            });
                            let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
                            rx.recv().map_err(|_| "pick map recv")?.map_err(|e| format!("pick map: {e}"))?;
                            d.picks_scr.resize(nk, 0);
                            {
                                let view = sl.get_mapped_range().map_err(|e| format!("pick map view: {e}"))?;
                                d.picks_scr[..nk].copy_from_slice(bytemuck::cast_slice(&view));
                            }
                            d.pick_stage.unmap();

                            let bank = d.bank.as_mut().unwrap();
                            let misses = bank
                                .admit(moe_ord, &d.picks_scr[..nk])
                                .ok_or("expert picks exceed Bank slots")?;
                            if !misses.is_empty() {
                                let staged_ok = d.dma_stage.as_ref().is_some_and(|dma| {
                                    d.dma_copies.clear();
                                    let ok = bank.stage_dma(dma, &g.model, &misses, lat_dim, &mut d.dma_copies);
                                    if !ok {
                                        d.dma_copies.clear();
                                    }
                                    ok
                                });
                                if !staged_ok {
                                    bank.fill(c, &d.segs, &g.model, &misses, lat_dim)?;
                                }
                                for &(_, e, s) in &misses {
                                    let (_, _, k1, k2) = bank.experts[moe_ord][e];
                                    let val = bank.place(s, k1, k2);
                                    c.queue.write_buffer(
                                        &d.u,
                                        ((tab_u as usize + e) * 4) as u64,
                                        bytemuck::bytes_of(&val),
                                    );
                                }
                            }
                        }

                        jobs.push(job(
                            K::MoeExp,
                            &[
                                [d.pl.lat, d.pl.y1, d.pl.pidx, tab_u],
                                [0, n as u32, cs_b, width_u],
                            ],
                            [exp_dim.div_ceil(8), n * cfg.top_k, 1],
                        ));
                        jobs.push(job(
                            K::MoeExp,
                            &[
                                [d.pl.y1, d.pl.y2, d.pl.pidx, tab_u],
                                [1, n as u32, 0, width_u],
                            ],
                            [lat_dim.div_ceil(8), n * cfg.top_k, 1],
                        ));
                        jobs.push(job(
                            K::MoeCombineNorm,
                            &[
                                [d.pl.y2, d.pl.pwt, m_norm.seg, m_norm.w],
                                [d.pl.acc_n, n as u32, eps_b, 0],
                            ],
                            [n, 1, 1],
                        ));
                        jobs.push(mv_jobs(
                            &[
                                Mv { m: &m_up, x_f: d.pl.acc_n, xs_f: lat4, y_f: d.pl.ffn_out, ys_f: dim4 },
                                Mv { m: &m_sh0, x_f: d.pl.x, xs_f: dim4, y_f: d.pl.sh_h, ys_f: exp_dim / 4 },
                            ],
                            n,
                            1.0,
                        ));
                        let stot4 = n * (exp_dim / 4);
                        jobs.push(job(
                            K::ClampedRelu2,
                            &[[d.pl.sh_h, d.pl.sh_h, stot4 as u32, cs_b]],
                            [stot4.div_ceil(256), 1, 1],
                        ));
                        jobs.push(mv_jobs(
                            &[Mv { m: &m_sh1, x_f: d.pl.sh_h, xs_f: exp_dim / 4, y_f: d.pl.sh_out, ys_f: dim4 }],
                            n,
                            1.0,
                        ));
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

        if want_last {
            jobs.push(job(
                K::WideReadNorm,
                &[
                    [d.pl.streams, d.pl.fin, d.wide_readout.seg, d.wide_readout.w],
                    [d.norm.seg, d.norm.w, 1, eps_b],
                    [(n - 1) as u32, 0, 0, 0],
                ],
                [1, 1, 1],
            ));
            let hm = d.head;
            jobs.push(mv_jobs(
                &[Mv {
                    m: &hm,
                    x_f: d.pl.fin,
                    xs_f: dim4,
                    y_f: d.pl.logits,
                    ys_f: d.vocab / 4,
                }],
                1,
                1.0,
            ));
        }

        let lbytes = (d.vocab * 4) as u64;
        let logits_copy = want_last.then_some((d.pl.logits as u64 * 16, lbytes));
        dispatch_jobs(c, d, &jobs, None, logits_copy)?;

        if want_last {
            let sl = d.stage.slice(..lbytes);
            let (tx, rx) = std::sync::mpsc::channel();
            sl.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().map_err(|_| "logits map recv")?.map_err(|e| format!("logits map: {e}"))?;
            logits.resize(d.vocab, 0.0);
            {
                let view = sl.get_mapped_range().map_err(|e| format!("logits map view: {e}"))?;
                logits.copy_from_slice(bytemuck::cast_slice(&view));
            }
            d.stage.unmap();
        } else {
            let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
        }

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
        let q_dim4 = (cfg.gdp_qk_heads * cfg.gdp_qk_hd) / 4;
        let k_dim4 = (cfg.gdp_qk_heads * cfg.gdp_nh * cfg.gdp_qk_hd) / 4;
        let v_dim4 = (cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd) / 4;
        let hist = cfg.gdp_conv_k.saturating_sub(1);
        let s_words = cfg.gdp_v_heads * cfg.gdp_v_hd * cfg.gdp_qk_hd / 4;
        for l in &d.layers {
            if let MixerD::Gdp(gdp) = &l.mixer {
                if hist > 0 {
                    enc.clear_buffer(&d.s, gdp.conv_q as u64 * 16, Some((q_dim4 * hist * 16) as u64));
                    enc.clear_buffer(&d.s, gdp.conv_k as u64 * 16, Some((k_dim4 * hist * 16) as u64));
                    enc.clear_buffer(&d.s, gdp.conv_v as u64 * 16, Some((v_dim4 * hist * 16) as u64));
                }
                enc.clear_buffer(&d.s, gdp.s as u64 * 16, Some((s_words * 16) as u64));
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
    match forward_(c, d, g, cfg, ids, pos0, want, logits, media) {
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

pub fn holds(seq_id: u64) -> bool {
    DEVICES.lock().unwrap().as_ref().is_some_and(|(_, holder, _)| *holder == seq_id)
}

pub fn reset(seq_id: u64) {
    DECLINED.lock().unwrap().retain(|&x| x != seq_id);
}
