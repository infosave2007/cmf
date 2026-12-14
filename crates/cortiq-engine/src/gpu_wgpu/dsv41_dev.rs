//! DeepSeek-V4.1 on wgpu: a whole call of the stack on the device (`dsv41`
//! has the semantics, `gpu_cuda/hyb/dsv41.rs` the CUDA twin).
//!
//! The host keeps the n-gram memory's rows (two tables of ~100 GB read in the
//! file's pages) and the embeddings; everything else of a token runs in one
//! submission: the hyper-connection mixes, the shared key/value window, the
//! compressed keys and their index, the attention, the router and the experts.
//! A prompt goes `CMF_DSV41_ROWS` (64 here) rows a call through the same
//! kernels.
//!
//! The weights lie in segments of one descriptor array: the dense ones first,
//! then equal slots of one expert each. When every expert has a slot, a call is
//! one submission. Otherwise a layer's picks are read back, the missing experts
//! go from the file's pages into the least recently used slots, and the layer
//! goes on (a submission a layer).
//!
//! Every state a later token reads is stored by position, so a sequence steps
//! back (by less than a call's rows) by its position alone.
//!
//! `CMF_DSV41_DEV=0` leaves the stack to the per-stage path. Rules of the
//! child modules: the parent's context and helpers through `super::`, the
//! pipelines and buffers here.

use super::Ctx;
use crate::dsv41::{Dsv41Cfg as Cfg, Dsv41Expert, Dsv41Globals as Globals, Dsv41Layer as Layer, card_call::*};
use crate::qtensor::QTensor;
use cortiq_core::{CmfModel, TensorDtype};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

type Res<T> = Result<T, String>;

const SRC: &str = include_str!("dsv41_dev.wgsl");
/// Words of a dispatch's parameters.
const PW: usize = 128;
/// Positions behind a call's first row in the rotation table (a compressed row
/// carries the position of its group's first).
const BACK: usize = 8;
/// An expert's slot starts on a page of this size.
const PAGE: u64 = 4096;
const FULL: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
enum K {
    Mv,
    Hin,
    Hout,
    Qkv,
    Comp,
    Iqry,
    Iscore,
    Cmax,
    Cmark,
    Isel,
    Attn,
    Merge,
    Topk,
    Gu,
    Dn,
    Engram,
}
const ENTRY: [&str; 16] = ["mv", "hin", "hout", "qkv", "comp", "iqry", "iscore", "cmax", "cmark", "isel", "attn", "merge", "topk", "gu", "dn", "engram"];

/// One dispatch: a kernel, its parameters, its grid.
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
    Job { k, p, grid: grid.map(|g| g as u32) }
}

/// A place in the weights: a segment and a 16-byte word in it.
#[derive(Clone, Copy, Debug, Default)]
struct At {
    seg: u32,
    w: u32,
}

/// A matrix of the weights: kind 0 q4tp, 1 q2tp, 2 f32.
#[derive(Clone, Copy, Debug)]
struct Mat {
    at: At,
    rows: usize,
    cols: usize,
    kind: u32,
}

/// A part of a matvec: rows `r0 ..` of a matrix, its input and output places.
struct Mv<'a> {
    m: &'a Mat,
    r0: usize,
    rows: usize,
    x: u32,
    xs: usize,
    y: u32,
    ys: usize,
}

fn mv(jobs: &[Mv], round: bool, n: usize) -> Job {
    let mut rows = vec![[jobs.len() as u32, round as u32, 0, 0]];
    let mut end = 0usize;
    for j in jobs {
        end += j.rows.div_ceil(8);
        rows.push([j.m.at.seg, j.m.at.w, j.m.cols as u32, j.m.kind]);
        rows.push([j.m.rows as u32, j.r0 as u32, j.rows as u32, end as u32]);
        rows.push([j.x, j.xs as u32, j.y, j.ys as u32]);
    }
    job(K::Mv, &rows, [end, n, 1])
}

struct CompD {
    wkv: Mat,
    wgate: Option<Mat>,
    norm: At,
    wk: Option<At>,
    kn: At,
    /// The raw rows' rings in the state (key, gate), in words.
    rk: u32,
    rg: u32,
}

struct LayerD {
    ratio: usize,
    src: Option<usize>,
    attn_norm: At,
    ffn_norm: At,
    q_norm: At,
    kv_norm: At,
    sink: At,
    hc: [At; 2],
    sb: [At; 2],
    wq_a: Mat,
    wkv: Mat,
    wq_b: Mat,
    wo_a: Mat,
    wo_b: Mat,
    idx: Option<(Mat, Mat)>,
    comp: Option<CompD>,
    eng: Option<(Mat, At, At)>,
    router: Mat,
    bias: At,
    /// The layer's window ring in the state, in words.
    ring: u32,
}

/// A KV source's caches in the state, in words: the compressed and the index keys.
struct SrcD {
    ck: u32,
    ik: u32,
    cap: usize,
}

/// Places of the call's values, in f32: its rows in `A`, the single values in `U`.
#[derive(Default)]
struct Places {
    h: u32,
    x: u32,
    dots: [u32; 2],
    yqa: u32,
    ykv: u32,
    yck: u32,
    ycg: u32,
    yiw: u32,
    q: u32,
    yq: u32,
    yiq: u32,
    keys: u32,
    kstride: usize,
    topk: u32,
    tcnt: u32,
    bmax: u32,
    blist: u32,
    bcnt: u32,
    mask: u32,
    bstride: usize,
    part: u32,
    o: u32,
    mid: u32,
    ya: u32,
    rl: u32,
    pidx: u32,
    pwt: u32,
    picks: u32,
    ks: usize,
    act: u32,
    ys: u32,
    eng: u32,
    ey: u32,
    flag: u32,
    rot: u32,
    table: u32,
    xf: u32,
    logits: u32,
}

/// Where an expert's matrices come from: their tensors (gate, up, down).
type Triple = [usize; 3];

/// The slots the experts stand in.
struct Bank {
    /// First segment, slots a segment, bytes a slot.
    seg0: usize,
    per: usize,
    slot: u64,
    n: usize,
    /// By layer, the shared expert behind the routed ones.
    experts: Vec<Vec<Triple>>,
    q2: Vec<bool>,
    slot_of: Vec<Vec<u32>>,
    owner: Vec<Option<(u32, u32)>>,
    last: Vec<u64>,
    tick: u64,
    all: bool,
    loads: u64,
    hits: u64,
    ns: u64,
}

struct Dev {
    pipes: Vec<wgpu::ComputePipeline>,
    bg: [wgpu::BindGroup; 2],
    prm: wgpu::Buffer,
    prm_jobs: usize,
    a: wgpu::Buffer,
    u: wgpu::Buffer,
    _s: wgpu::Buffer,
    segs: Vec<wgpu::Buffer>,
    stage: wgpu::Buffer,
    pick_stage: wgpu::Buffer,
    layers: Vec<LayerD>,
    srcs: Vec<SrcD>,
    bank: Bank,
    pl: Places,
    rows: usize,
    ctx: usize,
    ringlen: usize,
    norm: At,
    head: Mat,
    vocab: usize,
    /// Rows of logits a submission leaves.
    lrows: usize,
    end: usize,
    prof: Option<Prof>,
    bytes: u64,
}

/// (model, sequence, the stack on the device)
static DEVICES: Mutex<Option<(u64, u64, Dev)>> = Mutex::new(None);
static DECLINED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Rows of a prompt call (`CMF_DSV41_ROWS`, default 64, at most 256).
pub(crate) fn bmax() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_DSV41_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).map_or(64, |n| n.clamp(1, 256)))
}

/// Whether the wgpu device is asked to run the stack.
pub(crate) fn wanted() -> bool {
    std::env::var("CMF_DSV41_DEV").as_deref() != Ok("0") && super::selected()
}

/// The device's timestamps by kernel (`CMF_DSV41_PROF=1`).
struct Prof {
    q: wgpu::QuerySet,
    buf: wgpu::Buffer,
    stage: wgpu::Buffer,
    cap: u32,
    ms: [f64; 16],
    calls: u64,
    rows: u64,
    host: [f64; 3],
}

impl Prof {
    fn new(c: &Ctx) -> Option<Self> {
        if std::env::var("CMF_DSV41_PROF").as_deref() != Ok("1") || !c.device.features().contains(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES) {
            return None;
        }
        let cap = 4096u32;
        let mk = |u| c.device.create_buffer(&wgpu::BufferDescriptor { label: Some("dsv41-ts"), size: cap as u64 * 8, usage: u, mapped_at_creation: false });
        Some(Self {
            q: c.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("dsv41-ts"), ty: wgpu::QueryType::Timestamp, count: cap }),
            buf: mk(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            stage: mk(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
            cap,
            ms: [0.0; 16],
            calls: 0,
            rows: 0,
            host: [0.0; 3],
        })
    }
}

fn dtype(t: &QTensor) -> Option<TensorDtype> {
    Some(t.model_arc()?.tensors.get(t.model_idx()?)?.dtype)
}

/// The kind of a matrix the kernels read as the file has it.
fn tiled(t: &QTensor) -> Option<u32> {
    match dtype(t)? {
        TensorDtype::Q4TiledP if t.cols() % 32 == 0 => Some(0),
        TensorDtype::Q2TiledP if t.cols() % 32 == 0 => Some(1),
        _ => None,
    }
}

/// Bytes of a tiled matrix in the file.
fn tile_bytes(kind: u32, rows: usize, cols: usize) -> u64 {
    let gpr = cols / 32;
    (rows * gpr * if kind == 1 { 8 } else { 16 } + rows * 4 + rows * (gpr * 5).div_ceil(8)) as u64
}

/// What goes into a segment when the stack is built.
enum Put {
    Tensor(usize),
    Data(Vec<f32>),
}

/// The dense weights' layout, segment by segment.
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
            return Err(format!("a weight of {} MB past the device's binding", bytes >> 20));
        }
        if self.off + bytes > self.cap {
            self.seg += 1;
            self.off = 0;
        }
        let at = At { seg: self.seg, w: (self.off / 16) as u32 };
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
    fn f32s(&mut self, t: &QTensor) -> Res<Mat> {
        let (r, n) = (t.rows(), t.cols());
        if n % 4 != 0 {
            return Err(format!("a matrix of {n} columns"));
        }
        let mut v = vec![0f32; r * n];
        for (i, o) in v.chunks_mut(n).enumerate() {
            t.row_f32(i, o);
        }
        Ok(Mat { at: self.data(v)?, rows: r, cols: n, kind: 2 })
    }
    fn mat(&mut self, t: &QTensor) -> Res<Mat> {
        let Some(kind) = tiled(t) else { return self.f32s(t) };
        let at = self.take(tile_bytes(kind, t.rows(), t.cols()))?;
        self.puts.push((at.seg, at.w as u64 * 16, Put::Tensor(t.model_idx().ok_or("a weight outside the file")?)));
        Ok(Mat { at, rows: t.rows(), cols: t.cols(), kind })
    }
}

/// The stack fits the kernels: its geometry and its experts' codecs.
fn admits(layers: &[Layer], cfg: &Cfg) -> Res<()> {
    let rqi = cfg.rope_head_dim.min(cfg.index_head_dim);
    let geom = cfg.hc_mult == 4
        && cfg.dim % 32 == 0
        && cfg.head_dim % 64 == 0
        && cfg.head_dim <= 512
        && cfg.rope_head_dim % 8 == 0
        && cfg.rope_head_dim <= cfg.head_dim
        && cfg.index_head_dim % 32 == 0
        && cfg.index_head_dim <= 128
        && rqi % 8 == 0
        && cfg.index_heads <= 32
        && cfg.q_lora_rank % 4 == 0
        && cfg.moe_inter % 32 == 0
        && cfg.o_lora_rank % 4 == 0
        && cfg.o_groups <= 8
        && cfg.n_routed_experts <= 1024
        && cfg.n_routed_experts % 4 == 0
        && (1..=30).contains(&cfg.top_k)
        && cfg.kv_sources.iter().all(|&s| cfg.ratio(s) <= BACK);
    if !geom {
        return Err("a geometry outside the kernels'".into());
    }
    for (li, l) in layers.iter().enumerate() {
        if l.experts.len() != cfg.n_routed_experts || l.gate.rows() != cfg.n_routed_experts {
            return Err(format!("layer {li}: {} experts", l.experts.len()));
        }
        for x in l.experts.iter().chain(std::iter::once(&l.shared)) {
            if tiled(&x.w1).is_none() || tiled(&x.w1) != tiled(&x.w3) || tiled(&x.w2) != Some(0) {
                return Err(format!("layer {li}: an expert outside q4tp and q2tp"));
            }
        }
    }
    Ok(())
}

fn triple(x: &Dsv41Expert) -> Res<Triple> {
    match (x.w1.model_idx(), x.w3.model_idx(), x.w2.model_idx()) {
        (Some(g), Some(u), Some(d)) => Ok([g, u, d]),
        _ => Err("an expert outside the file".into()),
    }
}

/// The module's text for `segs` segments: the geometry, the weights' bindings
/// (a descriptor array, or a binding a segment picked by a switch), the kernels.
fn source(cfg: &Cfg, segs: usize, array: bool) -> String {
    let (hd, id, rd) = (cfg.head_dim, cfg.index_head_dim, cfg.rope_head_dim);
    let words = |kind| tile_bytes(kind, cfg.moe_inter, cfg.dim).div_ceil(16);
    let mut s = String::new();
    if array {
        s += "enable wgpu_binding_array;\nstruct Seg { v: array<vec4<u32>> };\n";
    }
    for (n, v) in [
        ("H", cfg.dim),
        ("HF", cfg.dim / 4),
        ("NS", cfg.hc_mult),
        ("NH", cfg.n_heads),
        ("HD", hd),
        ("HO", hd / 8),
        ("RQ", rd / 8),
        ("NI", cfg.index_heads),
        ("ID", id),
        ("IO", id / 8),
        ("RQI", rd.min(id) / 8),
        ("QL", cfg.q_lora_rank),
        ("INTER", cfg.moe_inter),
        ("GU16", words(0) as usize),
        ("GU162", words(1) as usize),
    ] {
        s += &format!("const {n}: u32 = {v}u;\n");
    }
    if array {
        s += &format!("@group(1) @binding(0) var<storage, read> W: binding_array<Seg, {segs}>;\nfn wv(s: u32, i: u32) -> vec4<u32> {{ return W[s].v[i]; }}\n");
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
    s + SRC
}

fn pipelines(c: &Ctx, cfg: &Cfg, segs: usize, array: bool) -> Res<(Vec<wgpu::ComputePipeline>, [wgpu::BindGroupLayout; 2])> {
    let dev = &c.device;
    let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("dsv41-dev"), source: wgpu::ShaderSource::Wgsl(source(cfg, segs, array).into()) });
    let buf = |binding: u32, ty: wgpu::BufferBindingType, dynamic: bool, count: Option<u32>| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: None },
        count: count.and_then(std::num::NonZeroU32::new),
    };
    let rw = wgpu::BufferBindingType::Storage { read_only: false };
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    // a descriptor array and a dynamic offset do not share a group in wgpu: the
    // weights have their own
    let values = [buf(0, wgpu::BufferBindingType::Uniform, true, None), buf(1, rw, false, None), buf(2, rw, false, None), buf(3, rw, false, None)];
    let weights: Vec<_> = if array { vec![buf(0, ro, false, Some(segs as u32))] } else { (0..segs).map(|i| buf(i as u32, ro, false, None)).collect() };
    let group = |entries: &[wgpu::BindGroupLayoutEntry]| dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("dsv41-dev"), entries });
    let bgl = [group(&values), group(&weights)];
    let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("dsv41-dev"), bind_group_layouts: &[Some(&bgl[0]), Some(&bgl[1])], immediate_size: 0 });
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
        Some(e) => Err(format!("the kernels do not build here: {e}")),
        None => Ok((pipes, bgl)),
    }
}

impl Bank {
    /// The packed place of slot `s` for an expert of layer `li` (`pl_*` in the kernels).
    fn place(&self, s: u32, q2: bool) -> u32 {
        let (seg, at) = (self.seg0 + s as usize / self.per, (s as usize % self.per) as u64 * self.slot / PAGE);
        at as u32 | (seg as u32) << 20 | u32::from(q2) << 28
    }

    /// Writes the experts (layer, expert, slot) into their slots, several threads at once.
    fn fill(&mut self, c: &Ctx, segs: &[wgpu::Buffer], model: &Arc<CmfModel>, jobs: &[(usize, usize, u32)]) -> Res<()> {
        let t = std::time::Instant::now();
        let mut puts: Vec<(usize, u64, usize)> = Vec::with_capacity(jobs.len() * 3);
        for &(li, e, s) in jobs {
            let tr = self.experts[li][e];
            let (seg, base) = (self.seg0 + s as usize / self.per, (s as usize % self.per) as u64 * self.slot);
            let gu = model.tensors[tr[0]].nbytes.next_multiple_of(16);
            for (i, idx) in tr.into_iter().enumerate() {
                puts.push((seg, base + i as u64 * gu, idx));
            }
        }
        write_tensors(c, segs, model, &puts)?;
        self.loads += jobs.len() as u64;
        self.ns += t.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Slots for the picks of layer `li` (and what they miss), the least
    /// recently used ones giving way; None when the picks do not fit.
    fn admit(&mut self, li: usize, picks: &[u32]) -> Option<Vec<(usize, usize, u32)>> {
        self.tick += 1;
        let now = self.tick;
        let mut miss = Vec::new();
        for &e in picks {
            let s = self.slot_of[li][e as usize];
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
        // the oldest slots first; a shared expert's never ages (u64::MAX)
        let mut old: Vec<(u64, u32)> = self.last.iter().enumerate().filter(|&(_, &l)| l < now).map(|(s, &l)| (l, s as u32)).collect();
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
            self.owner[s as usize] = Some((li as u32, e));
            self.slot_of[li][e as usize] = s;
            self.last[s as usize] = now;
            jobs.push((li, e as usize, s));
        }
        Some(jobs)
    }
}

/// Tensors of the file into the segments (segment, offset, tensor): a thread a
/// tensor, each copied from the mapping straight into the queue's memory.
fn write_tensors(c: &Ctx, segs: &[wgpu::Buffer], model: &Arc<CmfModel>, puts: &[(usize, u64, usize)]) -> Res<()> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let bad = std::sync::atomic::AtomicBool::new(false);
    let one = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(&(seg, off, idx)) = puts.get(i) else { break };
            let src = model.entry_bytes(&model.tensors[idx]);
            let whole = src.len() & !3;
            let ok = std::num::NonZeroU64::new(whole as u64).and_then(|n| c.queue.write_buffer_with(&segs[seg], off, n)).map(|mut v| v.copy_from_slice(&src[..whole]));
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
    let nt = puts.len().min(std::thread::available_parallelism().map_or(8, |n| n.get()).min(24));
    if nt <= 1 {
        one();
    } else {
        std::thread::scope(|s| (0..nt).for_each(|_| drop(s.spawn(one))));
    }
    if bad.into_inner() { Err("a weight the queue refused".into()) } else { Ok(()) }
}

/// Runs what the queue holds and waits for it.
fn settle(c: &Ctx) -> Res<()> {
    super::submit_empty(c);
    c.device.poll(wgpu::PollType::wait_indefinitely()).map(|_| ()).map_err(|e| format!("poll: {e}"))
}

fn context() -> usize {
    ["CMF_DSV41_CTX", "CMF_MAX_SEQ"]
        .iter()
        .find_map(|k| std::env::var(k).ok()?.trim().parse::<usize>().ok())
        .map_or(32768, |n| n.clamp(1024, 1 << 20))
        .next_multiple_of(1024)
}

#[allow(clippy::too_many_lines)]
fn build(c: &Ctx, model: &Arc<CmfModel>, g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<Dev> {
    let t0 = std::time::Instant::now();
    admits(layers, cfg)?;
    let lim = c.device.limits();
    let cap = (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size).min(1 << 32) & !(PAGE - 1);
    let array = super::dsv4_global_moe_supported() && std::env::var("CMF_DSV41_SEGMENTS").as_deref() != Ok("switch");
    let max_segs = if array { (lim.max_binding_array_elements_per_shader_stage as usize).min(96) } else { (lim.max_storage_buffers_per_shader_stage as usize).saturating_sub(3).min(24) };
    let (dim, nh, hd, ql, ns) = (cfg.dim, cfg.n_heads, cfg.head_dim, cfg.q_lora_rank, cfg.hc_mult);
    let (ni, id, qs) = (cfg.index_heads, cfg.index_head_dim, nh * hd);
    let (e, k, inter) = (cfg.n_routed_experts, cfg.top_k, cfg.moe_inter);
    let mid = cfg.o_groups * cfg.o_lora_rank;
    let ctx = context();

    // the dense weights
    let mut lay = Lay { cap, seg: 0, off: 0, puts: Vec::new() };
    let mut dl = Vec::with_capacity(layers.len());
    for (li, l) in layers.iter().enumerate() {
        let ratio = cfg.ratio(li);
        let src = if ratio > 0 {
            let s = cfg.kv_source(li).and_then(|s| cfg.kv_sources.iter().position(|&x| x == s));
            Some(s.ok_or_else(|| format!("layer {li}: no KV source"))?)
        } else {
            None
        };
        let sb = |s: &[f32; 3], b: &[f32]| s.iter().copied().chain([0.0]).chain(b.iter().copied()).collect::<Vec<f32>>();
        let mut bias = l.gate_bias.clone();
        bias.extend_from_slice(l.gate_bias_vl.as_deref().unwrap_or(&l.gate_bias));
        if bias.len() != 2 * e {
            return Err(format!("layer {li}: {} router biases", bias.len()));
        }
        let (wq_a, wkv, wq_b) = (lay.mat(&l.wq_a)?, lay.mat(&l.wkv)?, lay.mat(&l.wq_b)?);
        let (wo_a, wo_b) = (lay.mat(&l.wo_a)?, lay.mat(&l.wo_b)?);
        if wo_a.rows != mid || wo_a.cols * cfg.o_groups != qs || wo_b.cols != mid || wq_b.rows != qs || wkv.rows != hd || wq_a.rows != ql {
            return Err(format!("layer {li}: attention projections outside the geometry"));
        }
        dl.push(LayerD {
            ratio,
            src,
            attn_norm: lay.vec(&l.attn_norm)?,
            ffn_norm: lay.vec(&l.ffn_norm)?,
            q_norm: lay.vec(&l.q_norm)?,
            kv_norm: lay.vec(&l.kv_norm)?,
            sink: lay.vec(&l.attn_sink)?,
            hc: [lay.vec(&l.hc_attn_fn)?, lay.vec(&l.hc_ffn_fn)?],
            sb: [lay.data(sb(&l.hc_attn_scale, &l.hc_attn_base))?, lay.data(sb(&l.hc_ffn_scale, &l.hc_ffn_base))?],
            wq_a,
            wkv,
            wq_b,
            wo_a,
            wo_b,
            idx: match &l.indexer {
                Some(i) => Some((lay.mat(&i.wq_b)?, lay.f32s(&i.weights_proj)?)),
                None => None,
            },
            comp: match &l.compressor {
                Some(cp) => {
                    let wk = match l.indexer.as_ref().and_then(|i| i.wk.as_ref()) {
                        Some(t) => Some(lay.f32s(t)?.at),
                        None => None,
                    };
                    let kn = match l.indexer.as_ref().and_then(|i| i.k_norm.as_ref()) {
                        Some(v) => lay.vec(v)?,
                        None => At::default(),
                    };
                    let wgate = match &cp.wgate {
                        Some(t) => Some(lay.f32s(t)?),
                        None => None,
                    };
                    Some(CompD { wkv: lay.f32s(&cp.wkv)?, wgate, norm: lay.vec(&cp.norm)?, wk, kn, rk: 0, rg: 0 })
                }
                None => None,
            },
            eng: match &l.engram {
                Some(en) => {
                    let m = lay.mat(&en.wkv)?;
                    if m.rows != (ns + 1) * dim || en.q_weight.len() != ns * dim || en.k_weight.len() != ns * dim {
                        return Err(format!("layer {li}: an n-gram projection of {} rows", m.rows));
                    }
                    Some((m, lay.vec(&en.q_weight)?, lay.vec(&en.k_weight)?))
                }
                None => None,
            },
            router: lay.f32s(&l.gate)?,
            bias: lay.data(bias)?,
            ring: 0,
        });
    }
    let norm = lay.vec(&g.norm)?;
    let head = lay.mat(&g.head)?;
    let vocab = head.rows;
    if vocab % 4 != 0 {
        return Err(format!("{vocab} logits"));
    }
    let dense_segs = lay.seg as usize + 1;

    // the state: rings a layer, compressed and index keys a source, in words of 16 bytes
    let mut rows = bmax();
    let state = |rows: usize, dl: &mut [LayerD]| -> (Vec<SrcD>, u64) {
        let mut at = 0u64;
        let mut take = |n: usize| {
            let o = at;
            at += n as u64;
            o as u32
        };
        for l in dl.iter_mut() {
            l.ring = take((cfg.window + rows) * hd / 8);
            let raw = if l.ratio > 1 { (rows + BACK) * hd / 4 } else { 0 };
            if let Some(cp) = &mut l.comp {
                (cp.rk, cp.rg) = (take(raw), take(raw));
            }
        }
        let srcs = cfg
            .kv_sources
            .iter()
            .map(|&s| {
                let cap = (ctx / cfg.ratio(s).max(1)).next_multiple_of(64);
                SrcD { ck: take(cap * hd / 8), ik: take(cap * id / 8), cap }
            })
            .collect();
        (srcs, at * 16)
    };
    let engs: Vec<usize> = dl.iter().filter_map(|l| l.eng.as_ref().map(|e| e.0.cols)).collect();
    let wt = cfg.window.div_ceil(128);
    let nt = wt + cfg.index_topk.div_ceil(128);
    let lrows = 8usize;
    let values = |rows: usize, max_cap: usize| -> (Places, u64, u64) {
        let mut at = [0u64; 2];
        let mut put = |b: usize, n: usize| {
            let o = at[b];
            at[b] += n.next_multiple_of(4) as u64;
            o as u32
        };
        let bs = max_cap.div_ceil(cfg.candidate_block_size.max(1));
        let cand = if cfg.candidate_source.is_some() { rows * bs } else { 0 };
        let ks = (k + 1).next_multiple_of(4);
        let mut u = |n: usize| put(1, n);
        let mut pl = Places {
            dots: [u(rows * 32), u(rows * 32)],
            keys: u(rows * max_cap),
            kstride: max_cap,
            topk: u(rows * cfg.index_topk),
            tcnt: u(rows),
            bmax: u(cand),
            blist: u(rows * cfg.candidate_topk_blocks.max(1)),
            bcnt: u(rows),
            mask: u(cand),
            bstride: bs,
            pidx: u(rows * ks),
            pwt: u(rows * ks),
            picks: u(rows * ks),
            ks,
            flag: u(rows),
            table: u(layers.len() * (e + 1)),
            ..Places::default()
        };
        let mut a = |n: usize| put(0, n);
        pl.h = a(rows * ns * dim);
        pl.x = a(rows * dim);
        pl.yqa = a(rows * ql);
        pl.ykv = a(rows * hd);
        pl.yck = a(rows * hd);
        pl.ycg = a(rows * hd);
        pl.yiw = a(rows * ni.next_multiple_of(4));
        pl.q = a(rows * ql);
        pl.yq = a(rows * qs);
        pl.yiq = a(rows * ni * id);
        pl.part = a(rows * nh * nt * (hd + 4));
        pl.o = a(rows * qs);
        pl.mid = a(rows * mid);
        pl.ya = a(rows * dim);
        pl.rl = a(rows * e);
        pl.act = a(rows * (k + 1) * inter);
        pl.ys = a(rows * (k + 1) * dim);
        pl.eng = a(rows * engs.iter().sum::<usize>());
        pl.ey = a(if engs.is_empty() { 0 } else { rows * (ns + 1) * dim });
        pl.rot = a(2 * (rows + BACK) * cfg.rope_head_dim);
        pl.xf = a(lrows * dim);
        pl.logits = a(lrows * vocab);
        (pl, at[0] * 4, at[1] * 4)
    };

    // the experts' slots out of what is left
    let kinds: Vec<Vec<u32>> = layers.iter().map(|l| l.experts.iter().chain(std::iter::once(&l.shared)).map(|x| tiled(&x.w1).unwrap_or(0)).collect()).collect();
    let slot_of_kind = |kd: u32| (2 * tile_bytes(kd, inter, dim).next_multiple_of(16) + tile_bytes(0, dim, inter)).next_multiple_of(PAGE);
    // the shared experts keep slots of their own size's class: one size for all
    let slot = kinds.iter().flatten().map(|&kd| slot_of_kind(kd)).max().unwrap_or(PAGE);
    let total = layers.len() * (e + 1);
    let per = (cap / slot) as usize;
    if per == 0 {
        return Err(format!("an expert of {} MB past the device's binding", slot >> 20));
    }
    let budget = c.vram_budget.saturating_sub(c.resident.load(Ordering::Relaxed));
    let spare = std::env::var("CMF_HYB_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).map_or((budget / 20).min(2 << 30), |mb| mb << 20);
    let dense = lay.seg as u64 * cap + lay.off;
    let (srcs, pl, a_bytes, s_bytes, u_bytes, n_slots) = loop {
        let (srcs, s_bytes) = state(rows, &mut dl);
        let max_cap = srcs.iter().map(|s| s.cap).max().unwrap_or(64);
        let (pl, a_bytes, u_bytes) = values(rows, max_cap);
        let own = a_bytes + s_bytes + u_bytes;
        let room = (budget.saturating_sub(dense + own + spare) / slot) as usize;
        let room = room.min(max_segs.saturating_sub(dense_segs) * per);
        let all = room >= total && std::env::var("CMF_DSV41_STREAM").as_deref() != Ok("1");
        let n = if all { total } else { room.min(total) };
        let fits = a_bytes.max(s_bytes).max(u_bytes) <= cap && (all || n >= layers.len() + 2 * e.min(rows * k).max(k));
        if fits {
            break (srcs, pl, a_bytes, s_bytes, u_bytes, n);
        }
        if rows == 1 {
            return Err(format!(
                "{:.1} GB of dense weights, caches and values leave room for {n} experts of {} MB out of {:.1} GB (CMF_GPU_VRAM_MB, CMF_DSV41_CTX)",
                (dense + own + spare) as f64 / 1e9,
                slot >> 20,
                budget as f64 / 1e9
            ));
        }
        rows = (rows / 2).max(1);
    };
    let all = n_slots == total && std::env::var("CMF_DSV41_STREAM").as_deref() != Ok("1");

    // the buffers
    let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let mk = |label: &str, size: u64, usage| c.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(256).next_multiple_of(256), usage, mapped_at_creation: false });
    let oom = c.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let mut segs: Vec<wgpu::Buffer> = (0..dense_segs).map(|i| mk("dsv41-dense", if i + 1 == dense_segs { lay.off } else { cap }, st)).collect();
    let mut left = n_slots;
    while left > 0 {
        let n = left.min(per);
        segs.push(mk("dsv41-experts", n as u64 * slot, st));
        left -= n;
    }
    let a = mk("dsv41-values", a_bytes, st | wgpu::BufferUsages::COPY_SRC);
    let s = mk("dsv41-state", s_bytes, st);
    let u = mk("dsv41-picks", u_bytes, st | wgpu::BufferUsages::COPY_SRC);
    let prm_jobs = layers.len() * 40 + 16;
    let prm = mk("dsv41-params", (prm_jobs * PW * 4) as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let rd = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
    let stage = mk("dsv41-logits", (lrows * vocab * 4) as u64, rd);
    let pick_stage = mk("dsv41-picks", (rows * pl.ks * 4) as u64, rd);
    if let Some(e) = pollster::block_on(oom.pop()) {
        return Err(format!("{e}"));
    }
    let bytes: u64 = segs.iter().map(|b| b.size()).sum::<u64>() + a.size() + s.size() + u.size();
    let (pipes, bgl) = pipelines(c, cfg, segs.len(), array)?;
    let arr: Vec<wgpu::BufferBinding> = segs.iter().map(wgpu::Buffer::as_entire_buffer_binding).collect();
    let weights: Vec<wgpu::BindGroupEntry> = if array {
        vec![wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::BufferArray(&arr) }]
    } else {
        segs.iter().enumerate().map(|(i, b)| super::bind_buf(i as u32, b)).collect()
    };
    let group = |i: usize, entries: &[wgpu::BindGroupEntry]| c.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("dsv41-dev"), layout: &bgl[i], entries });
    let bg = [group(0, &[super::bind_buf_off(0, &prm, 0, (PW * 4) as u64), super::bind_buf(1, &a), super::bind_buf(2, &s), super::bind_buf(3, &u)]), group(1, &weights)];

    // the weights: the dense ones, the shared experts, then as many of the routed as fit
    let mut tensors = Vec::new();
    for (seg, off, p) in &lay.puts {
        match p {
            Put::Data(v) => c.queue.write_buffer(&segs[*seg as usize], *off, bytemuck::cast_slice(v)),
            Put::Tensor(i) => tensors.push((*seg as usize, *off, *i)),
        }
    }
    settle(c)?;
    for part in tensors.chunks(64) {
        write_tensors(c, &segs, model, part)?;
        settle(c)?;
    }
    drop(lay);
    let mut bank = Bank {
        seg0: dense_segs,
        per,
        slot,
        n: n_slots,
        experts: layers.iter().map(|l| l.experts.iter().chain(std::iter::once(&l.shared)).map(triple).collect::<Res<Vec<_>>>()).collect::<Res<_>>()?,
        q2: Vec::new(),
        slot_of: vec![vec![FULL; e + 1]; layers.len()],
        owner: vec![None; n_slots],
        last: vec![0; n_slots],
        tick: 0,
        all,
        loads: 0,
        hits: 0,
        ns: 0,
    };
    bank.q2 = kinds.iter().flatten().map(|&kd| kd == 1).collect();
    let mut first: Vec<(usize, usize, u32)> = (0..layers.len()).map(|li| (li, e, li as u32)).collect();
    let mut s_at = layers.len();
    'fill: for x in 0..e {
        for li in 0..layers.len() {
            if s_at == n_slots {
                break 'fill;
            }
            first.push((li, x, s_at as u32));
            s_at += 1;
        }
    }
    // in the file's order, a few GB in flight at once
    first.sort_unstable_by_key(|&(li, x, _)| (li, x));
    for part in first.chunks(((1u64 << 30) / slot).max(1) as usize) {
        bank.fill(c, &segs, model, part)?;
        settle(c)?;
    }
    for &(li, x, s) in &first {
        bank.slot_of[li][x] = s;
        bank.owner[s as usize] = Some((li as u32, x as u32));
        if x == e {
            bank.last[s as usize] = u64::MAX;
        }
    }
    (bank.loads, bank.ns) = (0, 0);
    let table: Vec<u32> = bank.slot_of.iter().enumerate().flat_map(|(li, v)| v.iter().enumerate().map(move |(x, &s)| (li, x, s))).map(|(li, x, s)| if s == FULL { FULL } else { bank.place(s, bank.q2[li * (e + 1) + x]) }).collect();
    c.queue.write_buffer(&u, pl.table as u64 * 4, bytemuck::cast_slice(&table));
    settle(c)?;
    c.resident.fetch_add(bytes, Ordering::Relaxed);
    super::note_resident_peak(c);
    tracing::info!(
        "deepseek_v41 on wgpu ({}): {} layers of {e} experts, {} of {total} in {} slots' {} segments{}, {:.1} GB on the device, {:.2} GB of caches for {ctx} positions, calls of {rows} rows, built in {:.1} s",
        c.adapter_info.name,
        layers.len(),
        if all { "all".to_string() } else { n_slots.to_string() },
        n_slots,
        segs.len(),
        if array { "" } else { " (no descriptor arrays)" },
        bytes as f64 / 1e9,
        s_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    Ok(Dev {
        pipes,
        bg,
        prm,
        prm_jobs,
        a,
        u,
        _s: s,
        segs,
        stage,
        pick_stage,
        layers: dl,
        srcs,
        bank,
        pl,
        rows,
        ctx,
        ringlen: cfg.window + rows,
        norm,
        head,
        vocab,
        lrows,
        end: 0,
        prof: Prof::new(c),
        bytes,
    })
}

impl Dev {
    /// The dispatches of layer `li` up to its picks, then the experts', for `n`
    /// rows from `pos`.
    #[allow(clippy::too_many_lines)]
    fn layer(&self, cfg: &Cfg, li: usize, n: usize, pos: usize) -> (Vec<Job>, Vec<Job>) {
        let (l, p) = (&self.layers[li], &self.pl);
        let (dim, nh, hd, ql, ns) = (cfg.dim, cfg.n_heads, cfg.head_dim, cfg.q_lora_rank, cfg.hc_mult);
        let (ni, id, qs) = (cfg.index_heads, cfg.index_head_dim, nh * hd);
        let (og, ol) = (cfg.o_groups, cfg.o_lora_rank);
        let (mid, kk, e) = (og * ol, cfg.top_k + 1, cfg.n_routed_experts);
        let (eps, heps, it) = (cfg.norm_eps.to_bits(), cfg.hc_eps.to_bits(), cfg.hc_sinkhorn_iters as u32);
        let (n4, ps) = (ni.next_multiple_of(4), pos as u32);
        // the row of position `pos` in the frequencies' table, in words
        let rd4 = cfg.rope_head_dim / 4;
        let rot = |back: usize| p.rot / 4 + ((usize::from(l.ratio > 0) * (self.rows + BACK) + BACK - back) * rd4) as u32;
        let mut a = Vec::with_capacity(24);
        if let Some((m, qw, kw)) = &l.eng {
            let k: usize = self.layers[..li].iter().filter_map(|l| l.eng.as_ref()).map(|e| e.0.cols * self.rows).sum();
            a.push(mv(&[Mv { m, r0: 0, rows: m.rows, x: p.eng + k as u32, xs: m.cols, y: p.ey, ys: m.rows }], false, n));
            a.push(job(K::Engram, &[[p.h, p.ey, p.flag, 0], [qw.seg, qw.w, kw.seg, kw.w], [0; 4], [eps, 0, 0, 0]], [ns, n, 1]));
        }
        let hin = |cur: usize, prev: u32, psb: At, norm: At, hc: At| {
            job(K::Hin, &[[p.h, prev, p.dots[cur], p.x], [hc.seg, hc.w, psb.seg, psb.w], [norm.seg, norm.w, 0, 0], [eps, heps, 0, 0]], [26, n, 1])
        };
        let hout = |cur: usize, sb: At, y: u32, kk: usize| job(K::Hout, &[[p.h, p.dots[cur], y, kk as u32], [sb.seg, sb.w, 0, 0], [0; 4], [eps, heps, it, 0]], [dim.div_ceil(1024), n, 1]);
        // the attention's input under the half before, its low-rank query, the key/value
        a.push(match li {
            0 => hin(0, FULL, l.sb[0], l.attn_norm, l.hc[0]),
            _ => hin(0, p.dots[1], self.layers[li - 1].sb[1], l.attn_norm, l.hc[0]),
        });
        fn whole(m: &Mat, y: u32, x: u32, xs: usize) -> Mv<'_> {
            Mv { m, r0: 0, rows: m.rows, x, xs, y, ys: m.rows }
        }
        let mut first = vec![whole(&l.wq_a, p.yqa, p.x, dim), whole(&l.wkv, p.ykv, p.x, dim)];
        if let Some(cp) = &l.comp {
            first.push(whole(&cp.wkv, p.yck, p.x, dim));
            if let Some(w) = &cp.wgate {
                first.push(whole(w, p.ycg, p.x, dim));
            }
        }
        if let Some((_, wp)) = &l.idx {
            first.push(Mv { ys: n4, ..whole(wp, p.yiw, p.x, dim) });
        }
        a.push(mv(&first, false, n));
        a.push(job(K::Qkv, &[[p.yqa, p.ykv, p.q, 0], [l.q_norm.seg, l.q_norm.w, l.kv_norm.seg, l.kv_norm.w], [l.ring, self.ringlen as u32, ps, rot(0)], [eps, 0, 0, 0]], [2, n, 1]));
        let src = l.src.map(|s| &self.srcs[s]);
        if let (Some(cp), Some(s)) = (&l.comp, src) {
            let wk = cp.wk.unwrap_or_default();
            a.push(job(
                K::Comp,
                &[
                    [p.yck, p.ycg, cp.rk, cp.rg],
                    [cp.norm.seg, cp.norm.w, wk.seg, wk.w],
                    [cp.kn.seg, cp.kn.w, l.ratio as u32, (self.rows + BACK) as u32],
                    [s.ck, s.ik, ps, rot(l.ratio - 1)],
                    [eps, u32::from(cp.wk.is_some()), 0, 0],
                ],
                [n, 1, 1],
            ));
        }
        let mut second = vec![whole(&l.wq_b, p.yq, p.q, ql)];
        if let Some((wq, _)) = &l.idx {
            second.push(whole(wq, p.yiq, p.q, ql));
        }
        a.push(mv(&second, false, n));
        // an index layer's picks among the compressed rows
        let seen = src.map_or(0, |s| ((pos + n) / l.ratio.max(1)).min(s.cap));
        if let (Some(_), Some(s)) = (&l.idx, src) {
            let (cb, cbs, ratio, cap) = (cfg.candidate_topk_blocks as u32, cfg.candidate_block_size.max(1) as u32, l.ratio as u32, s.cap as u32);
            let (ks, bs) = (p.kstride as u32, p.bstride as u32);
            let far = seen > (cb * cbs) as usize;
            if seen > 0 {
                a.push(job(K::Iqry, &[[p.yiq, rot(0), 0, 0]], [(ni * id).div_ceil(512), n, 1]));
                a.push(job(K::Iscore, &[[p.yiq, p.yiw, s.ik, p.keys], [ks, ratio, ps, cap]], [seen.div_ceil(64), n, 1]));
            }
            let cand = cfg.candidate_source.filter(|&cs| li >= cs && far);
            if cand == Some(li) {
                a.push(job(K::Cmax, &[[p.keys, ks, p.bmax, bs], [ratio, ps, cap, 0], [cb, cbs, 0, 0]], [n, 1, 1]));
                a.push(job(K::Isel, &[[p.bmax, bs, cb - 1, p.blist], [p.bcnt, ratio, ps, cap], [FULL, cb, cbs, 0], [1, cb, 0, 0]], [n, 1, 1]));
                a.push(job(K::Cmark, &[[p.blist, cb, p.bcnt, p.mask], [ratio, ps, cap, 0], [cb, cbs, bs, 0]], [n, 1, 1]));
            }
            let mask = if cand.is_some_and(|cs| cs != li) { p.mask } else { FULL };
            let top = cfg.index_topk as u32;
            a.push(job(K::Isel, &[[p.keys, ks, top, p.topk], [p.tcnt, ratio, ps, cap], [mask, cb, cbs, bs], [0, top, 0, 0]], [n, 1, 1]));
        }
        // the attention over the window and the picked rows
        let wt = cfg.window.div_ceil(128);
        let nt = wt + seen.min(cfg.index_topk).div_ceil(128);
        let ck = src.map_or(0, |s| s.ck);
        let scale = (hd as f32).powf(-0.5).to_bits();
        a.push(job(
            K::Attn,
            &[[p.yq, p.part / 4, wt as u32, nt as u32], [l.ring, self.ringlen as u32, cfg.window as u32, 0], [ck, p.topk, p.tcnt, cfg.index_topk as u32], [ps, rot(0), scale, 0]],
            [nh.div_ceil(4), n, nt],
        ));
        a.push(job(K::Merge, &[[p.part / 4, nt as u32, p.o, u32::from(crate::dsv41::o_fp8_enabled())], [l.sink.seg, l.sink.w, rot(0), 0]], [nh.div_ceil(4), n, 1]));
        // the output projection: a group its own heads, then all of them
        let groups: Vec<Mv> = (0..og).map(|q| Mv { m: &l.wo_a, r0: q * ol, rows: ol, x: p.o + (q * l.wo_a.cols) as u32, xs: qs, y: p.mid + (q * ol) as u32, ys: mid }).collect();
        a.push(mv(&groups, true, n));
        a.push(mv(&[whole(&l.wo_b, p.ya, p.mid, mid)], false, n));
        a.push(hout(0, l.sb[0], p.ya, 0));
        // the experts' half
        a.push(hin(1, p.dots[0], l.sb[0], l.ffn_norm, l.hc[1]));
        a.push(mv(&[whole(&l.router, p.rl, p.x, dim)], false, n));
        a.push(job(
            K::Topk,
            &[
                [p.rl, e as u32, cfg.top_k as u32, p.pidx],
                [p.pwt, p.table + (li * (e + 1)) as u32, l.bias.seg, l.bias.w],
                [p.flag, cfg.route_scale.to_bits(), u32::from(cfg.norm_topk_prob), p.ks as u32],
                [p.picks, 0, 0, 0],
            ],
            [n, 1, 1],
        ));
        let lim = cfg.swiglu_limit.max(0.0).to_bits();
        let b = vec![
            job(K::Gu, &[[p.x, p.pidx, p.pwt, p.ks as u32], [p.act, lim, kk as u32, 0]], [cfg.moe_inter / 4, kk, n]),
            job(K::Dn, &[[p.act, p.pidx, p.ks as u32, p.ys], [kk as u32, 0, 0, 0]], [dim / 8, kk, n]),
            hout(1, l.sb[1], p.ys, kk),
        ];
        (a, b)
    }

    /// The last fold, its norm and the head for rows `r0 .. r0 + m`.
    fn head_jobs(&self, cfg: &Cfg, r0: usize, m: usize) -> Vec<Job> {
        let (p, last) = (&self.pl, self.layers.len() - 1);
        let sb = self.layers[last].sb[1];
        vec![
            job(K::Hin, &[[p.h, p.dots[1], 0, p.xf], [0, 0, sb.seg, sb.w], [self.norm.seg, self.norm.w, r0 as u32, 0], [cfg.norm_eps.to_bits(), cfg.hc_eps.to_bits(), 1, 0]], [1, m, 1]),
            mv(&[Mv { m: &self.head, r0: 0, rows: self.vocab, x: p.xf, xs: cfg.dim, y: p.logits, ys: self.vocab }], false, m),
        ]
    }

    /// Encodes `jobs`, their parameters from job `at` of the call's on.
    fn encode(&mut self, c: &Ctx, enc: &mut wgpu::CommandEncoder, jobs: &[Job], at: usize) -> Res<()> {
        if at + jobs.len() > self.prm_jobs {
            return Err(format!("{} dispatches of a call", at + jobs.len()));
        }
        let mut words = Vec::with_capacity(jobs.len() * PW);
        for j in jobs {
            words.extend_from_slice(&j.p);
        }
        c.queue.write_buffer(&self.prm, (at * PW * 4) as u64, bytemuck::cast_slice(&words));
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("dsv41"), timestamp_writes: None });
        if let Some(pr) = &self.prof {
            pass.write_timestamp(&pr.q, at as u32);
        }
        let mut now = None;
        pass.set_bind_group(1, &self.bg[1], &[]);
        for (i, j) in jobs.iter().enumerate() {
            if now != Some(j.k) {
                pass.set_pipeline(&self.pipes[j.k as usize]);
                now = Some(j.k);
            }
            pass.set_bind_group(0, &self.bg[0], &[((at + i) * PW * 4) as u32]);
            pass.dispatch_workgroups(j.grid[0], j.grid[1], j.grid[2]);
            if let Some(pr) = &self.prof {
                pass.write_timestamp(&pr.q, (at + i + 1) as u32);
            }
        }
        Ok(())
    }
}

fn encoder(c: &Ctx) -> wgpu::CommandEncoder {
    c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dsv41") })
}

/// `bytes` of a staging buffer the queue has written, through `f`.
fn read(c: &Ctx, buf: &wgpu::Buffer, bytes: usize, f: impl FnOnce(&[u8])) -> Res<()> {
    let slice = buf.slice(..bytes as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| drop(tx.send(r.is_ok())));
    c.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("poll: {e}"))?;
    if !rx.recv().unwrap_or(false) {
        return Err("a readback that did not map".into());
    }
    let r = slice.get_mapped_range().map(|d| f(&d[..bytes])).map_err(|e| format!("a mapped range: {e}"));
    buf.unmap();
    r
}

/// The kernels' times of a call of `jobs` dispatches (`CMF_DSV41_PROF=1`).
fn take_times(c: &Ctx, d: &mut Dev, jobs: &[K], starts: &[usize]) -> Res<()> {
    let Some(pr) = &d.prof else { return Ok(()) };
    let n = (jobs.len() + starts.len()) as u32;
    if n >= pr.cap {
        return Ok(());
    }
    let mut enc = encoder(c);
    enc.resolve_query_set(&pr.q, 0..n, &pr.buf, 0);
    enc.copy_buffer_to_buffer(&pr.buf, 0, &pr.stage, 0, n as u64 * 8);
    super::submit(c, enc.finish());
    let mut t = vec![0u64; n as usize];
    read(c, &pr.stage, n as usize * 8, |b| t.copy_from_slice(bytemuck::cast_slice(b)))?;
    let per = c.queue.get_timestamp_period() as f64;
    let pr = d.prof.as_mut().expect("profiling");
    for (i, k) in jobs.iter().enumerate() {
        pr.ms[*k as usize] += t[i + 1].saturating_sub(t[i]) as f64 * per / 1e6;
    }
    Ok(())
}

/// `n` rows from `pos`, whose values are on the device: the stack, the head of
/// the last `lrows`.
fn run(c: &Ctx, d: &mut Dev, model: &Arc<CmfModel>, layers: &[Layer], cfg: &Cfg, n: usize, pos: usize, lrows: usize, logits: &mut Vec<f32>) -> Res<()> {
    let (nl, ks, kk) = (d.layers.len(), d.pl.ks, cfg.top_k + 1);
    let t0 = std::time::Instant::now();
    let mut at = 0usize;
    let mut names: Vec<K> = Vec::new();
    let mut enc = encoder(c);
    let mut held: Vec<Job> = Vec::new();
    for li in 0..nl {
        let (a, b) = d.layer(cfg, li, n, pos);
        held.extend(a);
        if d.bank.all {
            held.extend(b);
            // a first part on its way while the rest is written down
            if li + 1 == nl.div_ceil(4) && nl > 8 {
                d.encode(c, &mut enc, &held, at)?;
                at += held.len();
                names.extend(held.drain(..).map(|j| j.k));
                super::submit(c, std::mem::replace(&mut enc, encoder(c)).finish());
            }
            continue;
        }
        // the layer's picks decide what has to be on the device for the rest of it
        d.encode(c, &mut enc, &held, at)?;
        at += held.len();
        names.extend(held.drain(..).map(|j| j.k));
        enc.copy_buffer_to_buffer(&d.u, d.pl.picks as u64 * 4, &d.pick_stage, 0, (n * ks * 4) as u64);
        super::submit(c, std::mem::replace(&mut enc, encoder(c)).finish());
        let mut picks = vec![0u32; n * ks];
        read(c, &d.pick_stage, n * ks * 4, |b| picks.copy_from_slice(bytemuck::cast_slice(b)))?;
        let e = cfg.n_routed_experts;
        let ids: Vec<u32> = picks.chunks(ks).flat_map(|r| r[..cfg.top_k].iter().map(|&x| x.min(e as u32 - 1))).collect();
        let miss = d.bank.admit(li, &ids).ok_or_else(|| format!("{n} rows pick more experts than {} slots", d.bank.n))?;
        if !miss.is_empty() {
            if miss.len() < 64 {
                crate::dsv41::will_need_experts(&layers[li], &miss.iter().map(|m| m.1).collect::<Vec<_>>());
            }
            for part in miss.chunks(((1u64 << 30) / d.bank.slot).max(1) as usize) {
                d.bank.fill(c, &d.segs, model, part)?;
                if miss.len() > part.len() {
                    settle(c)?;
                }
            }
        }
        let place = |x: u32| d.bank.place(d.bank.slot_of[li][x as usize], d.bank.q2[li * (e + 1) + x as usize]);
        let mut rows = vec![FULL; n * ks];
        for (o, r) in rows.chunks_mut(ks).zip(ids.chunks(cfg.top_k)) {
            o.iter_mut().zip(r).for_each(|(o, &x)| *o = place(x));
            o[kk - 1] = place(e as u32);
        }
        c.queue.write_buffer(&d.u, d.pl.pidx as u64 * 4, bytemuck::cast_slice(&rows));
        held = b;
    }
    let t1 = std::time::Instant::now();
    let mut done = 0usize;
    loop {
        let m = (lrows - done).min(d.lrows);
        if m > 0 {
            held.extend(d.head_jobs(cfg, n - lrows + done, m));
        }
        d.encode(c, &mut enc, &held, at)?;
        at += held.len();
        names.extend(held.drain(..).map(|j| j.k));
        if m > 0 {
            enc.copy_buffer_to_buffer(&d.a, d.pl.logits as u64 * 4, &d.stage, 0, (m * d.vocab * 4) as u64);
        }
        super::submit(c, std::mem::replace(&mut enc, encoder(c)).finish());
        if m > 0 {
            let o = logits.len();
            logits.resize(o + m * d.vocab, 0.0);
            read(c, &d.stage, m * d.vocab * 4, |b| logits[o..].copy_from_slice(bytemuck::cast_slice(b)))?;
        }
        done += m;
        if done == lrows {
            break;
        }
        at = 0;
        names.clear();
    }
    if lrows == 0 && d.bank.all {
        // nothing to read: keep one call in flight
        c.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("poll: {e}"))?;
    }
    if d.prof.is_some() {
        take_times(c, d, &names, &[0])?;
        let (loads, hits, ns) = (d.bank.loads, d.bank.hits, d.bank.ns);
        let pr = d.prof.as_mut().expect("profiling");
        pr.calls += 1;
        pr.rows += n as u64;
        pr.host[0] += (t1 - t0).as_secs_f64() * 1e3;
        pr.host[1] += t1.elapsed().as_secs_f64() * 1e3;
        if n > 1 || pr.calls == 32 {
            let by: Vec<String> = ENTRY.iter().zip(&pr.ms).filter(|(_, v)| **v > 0.0).map(|(n, v)| format!("{n} {:.2}", v / pr.calls as f64)).collect();
            tracing::info!(
                "deepseek_v41 wgpu, {} calls of {} rows, ms a call: {}; device {:.2}, encoding {:.2}, waiting {:.2}; experts: {hits} hits, {loads} loads in {:.2} s",
                pr.calls,
                pr.rows / pr.calls,
                by.join(", "),
                pr.ms.iter().sum::<f64>() / pr.calls as f64,
                pr.host[0] / pr.calls as f64,
                pr.host[1] / pr.calls as f64,
                ns as f64 / 1e9
            );
            (pr.ms, pr.calls, pr.rows, pr.host) = ([0.0; 16], 0, 0, [0.0; 3]);
        }
    }
    Ok(())
}

fn forward_(c: &Ctx, d: &mut Dev, model: &Arc<CmfModel>, g: &Globals, layers: &[Layer], cfg: &Cfg, call: &Call, want: Want, logits: &mut Vec<f32>) -> Res<()> {
    let (dim, ns) = (cfg.dim, cfg.hc_mult);
    let total = call.flags.len();
    logits.clear();
    let mut at = 0usize;
    while at < total {
        let n = (total - at).min(d.rows);
        let pos = call.pos + at;
        let lrows = match want {
            Want::All | Want::Keep => n,
            Want::Last => usize::from(at + n == total),
            Want::None => 0,
        };
        let mut h = Vec::with_capacity(n * ns * dim);
        for e in call.embeds[at * dim..(at + n) * dim].chunks(dim) {
            for _ in 0..ns {
                h.extend_from_slice(e);
            }
        }
        let w = |at: u32, v: &[f32]| c.queue.write_buffer(&d.a, at as u64 * 4, bytemuck::cast_slice(v));
        w(d.pl.h, &h);
        let flags: Vec<u32> = call.flags[at..at + n].iter().map(|&f| f as u32).collect();
        c.queue.write_buffer(&d.u, d.pl.flag as u64 * 4, bytemuck::cast_slice(&flags));
        // the rotations of the call's positions and the few before, by word: cosines, then sines
        let half = cfg.rope_head_dim / 2;
        let mut rot = vec![0f32; 2 * (d.rows + BACK) * 2 * half];
        for (f, freqs) in [&g.inv_freq_window, &g.inv_freq_compress].into_iter().enumerate() {
            for t in 0..n + BACK {
                let p = (pos + t).saturating_sub(BACK) as f32;
                let o = (f * (d.rows + BACK) + t) * 2 * half;
                for (k, w) in freqs.iter().take(half).enumerate() {
                    (rot[o + half + k], rot[o + k]) = (p * w).sin_cos();
                }
            }
        }
        w(d.pl.rot, &rot);
        let mut eo = d.pl.eng as usize;
        for (cols, rows) in d.layers.iter().filter_map(|l| l.eng.as_ref().map(|e| e.0.cols)).zip(call.engram) {
            let v: Vec<f32> = rows[at * cols..(at + n) * cols].iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
            w(eo as u32, &v);
            eo += cols * d.rows;
        }
        run(c, d, model, layers, cfg, n, pos, lrows, logits)?;
        at += n;
    }
    Ok(())
}

/// Runs the call on the device; the logits it was asked for in `logits`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward(id: u64, model: &Arc<CmfModel>, g: &Globals, layers: &[Layer], cfg: &Cfg, call: &Call, want: Want, logits: &mut Vec<f32>) -> Ran {
    if !wanted() || DECLINED.lock().unwrap().contains(&model.uid()) {
        return Ran::No;
    }
    let Some(c) = super::ctx() else { return Ran::No };
    let _op = c.op_gate.enter();
    let mut guard = DEVICES.lock().unwrap();
    if guard.as_ref().is_none_or(|(uid, _, _)| *uid != model.uid()) {
        drop_dev(c, &mut guard);
        match build(c, model, g, layers, cfg) {
            Ok(d) => *guard = Some((model.uid(), id, d)),
            Err(e) => {
                tracing::warn!("deepseek_v41 on wgpu: not in one piece ({e}); stage by stage");
                DECLINED.lock().unwrap().push(model.uid());
                return Ran::No;
            }
        }
    }
    let (_, owner, d) = guard.as_mut().expect("device");
    let n = call.flags.len();
    if call.pos + n > d.ctx {
        tracing::warn!("deepseek_v41 on wgpu: {} positions, caches for {} (CMF_DSV41_CTX)", call.pos + n, d.ctx);
        return Ran::No;
    }
    if call.pos == 0 {
        (*owner, d.end) = (id, 0);
    } else if *owner != id || call.pos > d.end || call.pos + d.rows < d.end {
        return Ran::Restart;
    }
    CALLS.fetch_add(1, Ordering::Relaxed);
    match forward_(c, d, model, g, layers, cfg, call, want, logits) {
        Ok(()) => {
            d.end = call.pos + n;
            Ran::Yes
        }
        Err(e) => {
            tracing::error!("deepseek_v41 on wgpu: {e}; stage by stage from here");
            drop_dev(c, &mut guard);
            DECLINED.lock().unwrap().push(model.uid());
            Ran::No
        }
    }
}

/// The kept row `r` of the last call (drafts: CUDA only so far).
pub(crate) fn row(_id: u64, _r: usize, _logits: &mut Vec<f32>) -> bool {
    false
}

/// A round of drafts after `anchor` (CUDA only so far).
pub(crate) fn draft(_id: u64, _g: &Globals, _cfg: &Cfg, _anchor: u32, _pos: usize) -> Option<(Vec<u32>, Vec<f32>)> {
    None
}

fn drop_dev(c: &Ctx, slot: &mut Option<(u64, u64, Dev)>) {
    if let Some((_, _, d)) = slot.take() {
        c.resident.fetch_sub(d.bytes, Ordering::Relaxed);
    }
}

/// Calls the device has run (tests).
static CALLS: AtomicU64 = AtomicU64::new(0);
#[doc(hidden)]
pub fn calls() -> u64 {
    CALLS.load(Ordering::Relaxed)
}
