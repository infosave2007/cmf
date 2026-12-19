//! The resident Embryo graph on Apple Metal (`gpu::forward_embryo_graph` and
//! its chunk, state and reset entries): 8-simdgroup coalesced kernels,
//! unified StorageModeShared zero-copy state/logits, simd_sum fused bounded
//! attention, single-encoder token/chunk submission, and simdgroup_half8x8
//! matrix-multiply prefill.

use super::{Ctx, ctx, set_bytes_t};
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions, MTLSize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::bounded::RingMode;

const EW_SRC: &str = include_str!("embryo_msl.metal");

#[derive(Clone)]
struct EwFuncs {
    norm: ComputePipelineState,
    post_norm: ComputePipelineState,
    final_norm: ComputePipelineState,
    gdn_project: ComputePipelineState,
    gdn_step: ComputePipelineState,
    gdn_out: ComputePipelineState,
    gdn_proj_b: ComputePipelineState,
    gdn_conv: ComputePipelineState,
    gdn_step_n: ComputePipelineState,
    anchor_project: ComputePipelineState,
    attend_fused: ComputePipelineState,
    anchor_out: ComputePipelineState,
    route_experts: ComputePipelineState,
    route_pick: ComputePipelineState,
    ffn_up: ComputePipelineState,
    ffn_down: ComputePipelineState,
    ffn_up_exp: ComputePipelineState,
    ffn_down_exp_add: ComputePipelineState,
    head: ComputePipelineState,
    pack_plane_f16: ComputePipelineState,
    scatter_plane: ComputePipelineState,
    silu_mul_pack_f16: ComputePipelineState,
    scatter_anchor_qkv: ComputePipelineState,
    gemm_f16: ComputePipelineState,
    ring_commit: ComputePipelineState,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    position: u32,
    max_seq: u32,
    vocab: u32,
    flags: u32,
    eps: f32,
    phase_mass: f32,
    layer: u32,
    chunk: u32,
    count: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmParams {
    k: u32,
    m: u32,
    k_dim: u32,
    w_off: u32,
}

struct DevModel {
    weights: Buffer,
    meta: Buffer,
    head: Buffer,
    clusters: Buffer,
    final_norm: Buffer,
    mats: Buffer,
}

struct DevSeq {
    state: Buffer,
    state_bytes: usize,
    kv: Buffer,
    kv_bytes: usize,
    hidden: Buffer,
    scratch: Buffer,
    logits: Buffer,
    initialized: bool,
    next_position: usize,
}

struct ChunkBufs {
    scratch: Buffer,
    hidden: Buffer,
    hidden_bytes: usize,
    x_f16: Buffer,
    y_f32: Buffer,
    y2_f32: Buffer,
    y3_f32: Buffer,
}

#[derive(Default)]
struct EwState {
    /// Kernels by (q8_2f matrices, ring storage code).
    f: HashMap<(bool, u32), Result<EwFuncs, String>>,
    models: HashMap<u64, DevModel>,
    seqs: HashMap<(u64, u64), DevSeq>,
    chunk: Option<ChunkBufs>,
    /// The router probe's last sequence, parked for the lane that serves
    /// its request ([`park_embryo_graph_seq`], [`adopt_embryo_graph_rows`]):
    /// its ticket, its model and the sequence. The next park frees it.
    parked: Option<(u64, u64, DevSeq)>,
    /// A copy of the router probe's sequence at the end of its φ input's
    /// head (the framed system turn): [`keep_embryo_graph_head`].
    head: Option<HeadCopy>,
}

/// A sequence's state and anchor KV at position `n` (shared buffers).
struct HeadCopy {
    /// The model and the sequence it was copied from: pipelines of one file
    /// share the model, not their heads.
    owner: (u64, u64),
    state: Buffer,
    kv: Buffer,
    state_bytes: usize,
    kv_bytes: usize,
    n: usize,
}

unsafe impl Send for EwState {}
unsafe impl Send for EwFuncs {}
unsafe impl Sync for EwFuncs {}

static STATE: Mutex<Option<EwState>> = Mutex::new(None);

pub const INTER_MAX: usize = 2048;
const FFN_WORDS: usize = 2 * 2048 + 16 * 1024;
const S_FFN: usize = 1 << 20;
const S_PART: usize = 434_176;
/// The token's K/V rows before `ew_ring_commit` stores them in a compact
/// ring (`2·kvh·hd ≤ 2048` words of its scratch; the parts region, which the
/// Metal kernels do not use otherwise).
const S_KV_STAGE: usize = S_PART;
const S_NORM_PLANE: u32 = 0;
const S_GDN_Z_PLANE: u32 = 2048;
const S_GDN_O_PLANE: u32 = 6144;
const S_GDN_QKV_PLANE: u32 = 9216;
const S_PARTS_PLANE: u32 = 45056;
const CP_ATT_PLANE: u32 = 368640;

const CHUNK_POS: usize = 64;
const CONV_MAX: usize = 16;
const STRIDE: usize = S_FFN + FFN_WORDS;

fn parts_end(model: &crate::gpu::EmbryoGraphModel) -> usize {
    S_PART + model.anchor_q_heads * (model.anchor_window + model.anchor_sink).div_ceil(32).max(1) * model.anchor_head_dim
}

/// Bytes of one anchor's ring on the device in the model's storage.
fn ring_layer_bytes(model: &crate::gpu::EmbryoGraphModel) -> usize {
    model.ring.layer_bytes(model.anchor_kv_heads, model.anchor_window, model.anchor_head_dim)
}

fn chunk_fits(model: &crate::gpu::EmbryoGraphModel) -> bool {
    parts_end(model) <= S_FFN && model.gdn_kk <= CONV_MAX
}

fn buf_alloc(c: &Ctx, bytes: usize) -> Buffer {
    c._device.new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModeShared)
}

fn buf_from_slice<T: Copy>(c: &Ctx, data: &[T]) -> Buffer {
    let bytes = data.len() * std::mem::size_of::<T>();
    let b = buf_alloc(c, bytes);
    if bytes > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.contents() as *mut u8, bytes);
        }
    }
    b
}

fn packed(c: &Ctx, data: &crate::gpu::Packed) -> Buffer {
    let b = buf_alloc(c, data.len());
    for (off, bytes) in data.parts() {
        // SAFETY: the buffer is `data.len()` bytes and every part lies in it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (b.contents() as *mut u8).add(off), bytes.len()) };
    }
    b
}

fn zero_buf(b: &Buffer, bytes: usize) {
    if bytes > 0 {
        unsafe {
            std::ptr::write_bytes(b.contents() as *mut u8, 0, bytes);
        }
    }
}

fn decline(where_: &str, e: &str) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if std::env::var("CMF_EMBRYO_DBG").as_deref() == Ok("1") {
        eprintln!("embryo-dbg: {where_}: Metal resident Embryo declined: {e}");
    }
    if std::env::var("CMF_EMBRYO_DBG").as_deref() == Ok("1") || !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!("{where_}: Metal resident Embryo declined: {e}");
    }
}

fn compile_funcs(c: &Ctx, q8: bool, rq: u32) -> Result<EwFuncs, String> {
    let opts = metal::CompileOptions::new();
    opts.set_language_version(metal::MTLLanguageVersion::V3_0);
    let src = format!(
        "#define Q8 {}\n#define RQ {rq}\n#define S_FFN {}u\n#define S_KV_STAGE {}u\n{}",
        q8 as u32, S_FFN, S_KV_STAGE, EW_SRC
    );
    let lib = c
        ._device
        .new_library_with_source(&src, &opts)
        .map_err(|e| format!("embryo MSL compile: {e}"))?;
    let pso = |name: &str| -> Result<ComputePipelineState, String> {
        let f = lib.get_function(name, None).map_err(|e| format!("kernel {name}: {e}"))?;
        c._device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| format!("pipeline {name}: {e}"))
    };
    Ok(EwFuncs {
        norm: pso("ew_norm")?,
        post_norm: pso("ew_post_norm")?,
        final_norm: pso("ew_final_norm")?,
        gdn_project: pso("ew_gdn_project")?,
        gdn_step: pso("ew_gdn_step")?,
        gdn_out: pso("ew_gdn_out")?,
        gdn_proj_b: pso("ew_gdn_proj_b")?,
        gdn_conv: pso("ew_gdn_conv")?,
        gdn_step_n: pso("ew_gdn_step_n")?,
        anchor_project: pso("ew_anchor_project")?,
        attend_fused: pso("ew_attend_fused")?,
        anchor_out: pso("ew_anchor_out")?,
        route_experts: pso("ew_route_experts")?,
        route_pick: pso("ew_route_pick")?,
        ffn_up: pso("ew_ffn_up")?,
        ffn_down: pso("ew_ffn_down")?,
        ffn_up_exp: pso("ew_ffn_up_exp")?,
        ffn_down_exp_add: pso("ew_ffn_down_exp_add")?,
        head: pso("ew_head")?,
        pack_plane_f16: pso("ew_pack_plane_f16")?,
        scatter_plane: pso("ew_scatter_plane")?,
        silu_mul_pack_f16: pso("ew_silu_mul_pack_f16")?,
        scatter_anchor_qkv: pso("ew_scatter_anchor_qkv")?,
        gemm_f16: pso("ew_gemm_f16")?,
        ring_commit: pso("ew_ring_commit")?,
    })
}

fn funcs(c: &Ctx, s: &mut EwState, q8: bool, rq: u32) -> Result<EwFuncs, String> {
    s.f.entry((q8, rq)).or_insert_with(|| compile_funcs(c, q8, rq)).clone()
}

pub fn embryo_wide_ready(q8: bool) -> bool {
    let Some(c) = ctx() else { return false };
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(EwState::default);
    match funcs(c, s, q8, 0) {
        Ok(_) => true,
        Err(e) => {
            decline("embryo wide", &e);
            false
        }
    }
}

fn fits(m: &crate::gpu::EmbryoGraphModel, hidden_len: usize, n: usize) -> bool {
    let gdn_ok = m.gdn_layers == 0
        || (m.gdn_heads > 0
            && m.gdn_k_heads > 0
            && m.gdn_heads % m.gdn_k_heads == 0
            && m.gdn_dk > 0
            && m.gdn_dk <= 128
            && m.gdn_dv > 0
            && m.gdn_dv <= 256
            && m.gdn_dv % 4 == 0
            && m.gdn_kk > 0
            && m.gdn_heads <= 512
            && m.gdn_heads * m.gdn_dv <= 1024
            && m.gdn_c_dim() <= 2048
            && m.gdn_c_dim() % 4 == 0);
    m.wide
        && m.bounded
        && n > 0
        && n <= crate::gpu::EMBRYO_CHUNK_MAX
        && hidden_len == n * m.hidden
        && m.hidden > 0
        && m.hidden <= 1024
        && m.intermediate > 0
        && m.intermediate <= INTER_MAX
        && m.layers > 0
        && parts_end(m) <= S_FFN
        && m.phase_layers == 0
        && gdn_ok
        && m.anchor_q_heads > 0
        && m.anchor_kv_heads > 0
        && m.anchor_q_heads % m.anchor_kv_heads == 0
        && m.anchor_q_heads * m.anchor_head_dim <= 1024
        && m.anchor_kv_heads * m.anchor_head_dim <= 1024
        && (m.ring != RingMode::Q8kQ4v || m.anchor_head_dim % 32 == 0)
        && m.vocab > 0
        && m.cluster_count > 0
        && m.cluster_count <= 256
        && m.cluster_size <= 256
        && m.vocab >= 2 * m.cluster_count
}

pub fn forward_embryo_graph(
    model: &Arc<crate::gpu::EmbryoGraphModel>,
    kv_id: u64,
    hidden: &[f32],
    position: usize,
    logits: &mut Vec<f32>,
) -> bool {
    forward_rows(model, kv_id, hidden, 1, position, logits)
}

pub fn forward_embryo_graph_chunk(
    model: &Arc<crate::gpu::EmbryoGraphModel>,
    kv_id: u64,
    rows: &[f32],
    position: usize,
    n: usize,
    logits: &mut Vec<f32>,
) -> bool {
    forward_rows(model, kv_id, rows, n, position, logits)
}

fn forward_rows(
    model: &Arc<crate::gpu::EmbryoGraphModel>,
    kv_id: u64,
    rows: &[f32],
    n: usize,
    position: usize,
    logits: &mut Vec<f32>,
) -> bool {
    let dbg = std::env::var("CMF_EMBRYO_DBG").as_deref() == Ok("1");
    if !fits(model, rows.len(), n) {
        if dbg {
            eprintln!(
                "embryo-dbg: metal: fits=false wide={} bounded={} n={n} hidden={} inter={} parts_end={} gdn=({},{},{},{}) anchor=({},{},{})",
                model.wide,
                model.bounded,
                model.hidden,
                model.intermediate,
                parts_end(model),
                model.gdn_heads,
                model.gdn_k_heads,
                model.gdn_dk,
                model.gdn_dv,
                model.anchor_q_heads,
                model.anchor_kv_heads,
                model.anchor_head_dim
            );
        }
        return false;
    }
    if !matches!(std::env::var("CMF_EMBRYO_RESIDENT").as_deref(), Ok("parallel") | Ok("1")) {
        return false;
    }
    let Some(c) = ctx() else { return false };
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(EwState::default);
    let f = match funcs(c, s, model.wide_q8, model.ring.code()) {
        Ok(f) => f,
        Err(e) => {
            decline("embryo wide", &e);
            return false;
        }
    };
    let key = (model.id, kv_id);
    if position != 0 && s.seqs.get(&key).is_none_or(|q| !q.initialized || q.next_position != position) {
        if dbg {
            eprintln!("embryo-dbg: metal: detached position {position}");
        }
        if let Some(q) = s.seqs.get_mut(&key) {
            q.initialized = false;
            q.next_position = 0;
        }
        return false;
    }
    let t0 = std::time::Instant::now();
    let ran = run(c, s, &f, model, kv_id, rows, n, position, logits);
    match ran {
        Ok(()) => {
            let q = s.seqs.get_mut(&key).expect("made by run");
            q.initialized = true;
            q.next_position = position + n;
            if std::env::var("CMF_EMBRYO_PROFILE").as_deref() == Ok("1") {
                eprintln!("embryo-profile: metal wide n={n} total={:.3}ms", t0.elapsed().as_secs_f64() * 1e3);
            }
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "embryo resident graph: metal wide active device={} layers={} hidden={} vocab={} {} matrices {} MB, anchor ring {} {} KB a layer",
                    c._device.name(),
                    model.layers,
                    model.hidden,
                    model.vocab,
                    if model.wide_q8 { "q8_2f" } else { "f16" },
                    (model.mats.len() + model.lm_head_packed.len()) / 1_000_000,
                    model.ring.name(),
                    ring_layer_bytes(model) / 1024,
                );
            }
            true
        }
        Err(e) => {
            decline("embryo", &e);
            s.seqs.remove(&key);
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_ew(
    enc: &ComputeCommandEncoderRef,
    pso: &ComputePipelineState,
    dm: &DevModel,
    state_buf: &Buffer,
    logits_buf: &Buffer,
    scratch_buf: &Buffer,
    hidden_buf: &Buffer,
    kv_buf: &Buffer,
    p: &Params,
    grid: (u32, u32, u32),
    block: u32,
) {
    enc.set_compute_pipeline_state(pso);
    enc.set_buffer(0, Some(&dm.weights), 0);
    enc.set_buffer(1, Some(&dm.meta), 0);
    enc.set_buffer(2, Some(&dm.head), 0);
    enc.set_buffer(3, Some(state_buf), 0);
    enc.set_buffer(4, Some(logits_buf), 0);
    set_bytes_t(enc, 5, p);
    enc.set_buffer(6, Some(scratch_buf), 0);
    enc.set_buffer(7, Some(&dm.mats), 0);
    enc.set_buffer(8, Some(&dm.clusters), 0);
    enc.set_buffer(9, Some(&dm.final_norm), 0);
    enc.set_buffer(10, Some(hidden_buf), 0);
    enc.set_buffer(11, Some(kv_buf), 0);
    enc.dispatch_thread_groups(
        MTLSize::new(grid.0 as u64, grid.1 as u64, grid.2 as u64),
        MTLSize::new(block as u64, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_single_token(
    enc: &ComputeCommandEncoderRef,
    f: &EwFuncs,
    dm: &DevModel,
    q: &DevSeq,
    model: &crate::gpu::EmbryoGraphModel,
    pos_param: u32,
    eps: f32,
    flags: u32,
    gate: f32,
) {
    let hidden = model.hidden;
    let hd = model.anchor_head_dim;
    let gw8 = |rows: usize| (rows.div_ceil(8).max(1) as u32, 1u32, 1u32);
    for li in 0..model.layers {
        let r = crate::gpu::EMBRYO_META_HEADER + li * 64;
        let kind = model.meta[r];
        let p = Params {
            position: pos_param,
            max_seq: model.max_seq as u32,
            vocab: model.vocab as u32,
            flags,
            eps,
            phase_mass: gate,
            layer: li as u32,
            chunk: 0,
            count: 1,
            stride: 0,
        };
        let go = |pso: &ComputePipelineState, grid: (u32, u32, u32), block: u32| {
            dispatch_ew(enc, pso, dm, &q.state, &q.logits, &q.scratch, &q.hidden, &q.kv, &p, grid, block);
        };
        go(&f.norm, (1, 1, 1), 256);
        if kind == 4 {
            let (nv, dv, cdim) = (model.gdn_heads, model.gdn_dv, model.gdn_c_dim());
            go(&f.gdn_project, gw8(cdim + nv * dv + nv), 256);
            go(&f.gdn_step, (nv as u32, 1, 1), 128);
            go(&f.gdn_out, gw8(hidden), 256);
        } else {
            let (qh, qrows, krows) = (model.anchor_q_heads, model.anchor_q_heads * hd, model.anchor_kv_heads * hd);
            go(&f.anchor_project, gw8(qrows + 2 * krows), 256);
            if model.ring != RingMode::F32 {
                go(&f.ring_commit, (2 * model.anchor_kv_heads as u32, 1, 1), 32);
            }
            go(&f.attend_fused, (qh as u32, 1, 1), 256);
            go(&f.anchor_out, gw8(hidden), 256);
        }
        go(&f.post_norm, (1, 1, 1), 256);
        let moe = model.meta[r + 15] == 1;
        if moe {
            let ne = model.meta[r + 16] as u32;
            go(&f.route_experts, (ne, 1, 1), 256);
            go(&f.route_pick, (1, 1, 1), 256);
        }
        go(&f.ffn_up, gw8(model.intermediate * if moe { 2 } else { 1 }), 256);
        go(&f.ffn_down, gw8(hidden), 256);
        if li + 1 == model.layers {
            go(&f.final_norm, (1, 1, 1), 256);
            go(&f.head, (model.cluster_count as u32, 1, 1), 256);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_chunk(
    enc: &ComputeCommandEncoderRef,
    f: &EwFuncs,
    dm: &DevModel,
    q: &DevSeq,
    b: &ChunkBufs,
    model: &crate::gpu::EmbryoGraphModel,
    k: usize,
    position: usize,
    eps: f32,
    flags: u32,
    gate: f32,
    stop: Option<usize>,
    start: usize,
) -> Result<(), String> {
    if b.hidden_bytes < k * model.hidden * 4 {
        return Err(format!(
            "embryo chunk: hidden buffer holds {} bytes, {} needed",
            b.hidden_bytes,
            k * model.hidden * 4
        ));
    }
    let hidden = model.hidden;
    let g32 = |threads: usize| threads.div_ceil(32).max(1) as u32;
    let gw8 = |rows_n: usize| rows_n.div_ceil(8).max(1) as u32;
    let g256 = |elems: usize| elems.div_ceil(256).max(1) as u32;
    let hd = model.anchor_head_dim;
    let use_sg = !model.wide_q8
        && k >= 8
        && std::env::var("CMF_EMBRYO_METAL_SG").as_deref() != Ok("0");

    let gemm = |w_off: u32, m: usize, k_dim: usize, x_buf: &Buffer, y_buf: &Buffer| {
        let gp = GemmParams {
            k: k as u32,
            m: m as u32,
            k_dim: k_dim as u32,
            w_off,
        };
        enc.set_compute_pipeline_state(&f.gemm_f16);
        enc.set_buffer(0, Some(x_buf), 0);
        enc.set_buffer(1, Some(&dm.mats), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        set_bytes_t(enc, 3, &gp);
        enc.dispatch_thread_groups(
            MTLSize::new(m.div_ceil(64).max(1) as u64, k.div_ceil(32).max(1) as u64, 1),
            MTLSize::new(256, 1, 1),
        );
    };

    let pack_f16 = |plane: u32, cols: usize, zs: u32| {
        enc.set_compute_pipeline_state(&f.pack_plane_f16);
        enc.set_buffer(0, Some(&b.scratch), 0);
        enc.set_buffer(1, Some(&b.x_f16), 0);
        set_bytes_t(enc, 2, &plane);
        let cols_u = cols as u32;
        let stride_u = STRIDE as u32;
        set_bytes_t(enc, 3, &cols_u);
        set_bytes_t(enc, 4, &stride_u);
        enc.dispatch_thread_groups(
            MTLSize::new(g256(cols) as u64, 1, zs as u64),
            MTLSize::new(256, 1, 1),
        );
    };

    let scatter = |y_buf: &Buffer, plane: u32, cols: usize, zs: u32, add_mode: u32| {
        enc.set_compute_pipeline_state(&f.scatter_plane);
        enc.set_buffer(0, Some(y_buf), 0);
        enc.set_buffer(1, Some(&b.scratch), 0);
        set_bytes_t(enc, 2, &plane);
        let cols_u = cols as u32;
        let stride_u = STRIDE as u32;
        set_bytes_t(enc, 3, &cols_u);
        set_bytes_t(enc, 4, &stride_u);
        set_bytes_t(enc, 5, &add_mode);
        enc.dispatch_thread_groups(
            MTLSize::new(g256(cols) as u64, 1, zs as u64),
            MTLSize::new(256, 1, 1),
        );
    };

    let z = k as u32;
    for li in start..model.layers {
        let r = crate::gpu::EMBRYO_META_HEADER + li * 64;
        let kind = model.meta[r];
        // A run from ready rows (`start` > 0): its first layer makes the
        // RoPE table and folds no earlier part (`ew_norm`, flags bit 2).
        let flags = if li == start && start > 0 { flags | 2 } else { flags };
        let params = |chunk: usize| Params {
            position: position as u32,
            max_seq: model.max_seq as u32,
            vocab: model.vocab as u32,
            flags,
            eps,
            phase_mass: gate,
            layer: li as u32,
            chunk: chunk as u32,
            count: k as u32,
            stride: STRIDE as u32,
        };
        let go = |pso: &ComputePipelineState, grid: (u32, u32, u32), block: u32, p: &Params| {
            dispatch_ew(enc, pso, dm, &q.state, &q.logits, &b.scratch, &b.hidden, &q.kv, p, grid, block);
        };
        let p0 = params(0);
        go(&f.norm, (1, 1, z), 256, &p0);
        if kind == 4 {
            let (nv, dv, cdim) = (model.gdn_heads, model.gdn_dv, model.gdn_c_dim());
            if use_sg {
                let vd = nv * dv;
                pack_f16(S_NORM_PLANE, hidden, z);
                gemm(model.meta[r + 56], cdim, hidden, &b.x_f16, &b.y_f32);
                gemm(model.meta[r + 57], vd, hidden, &b.x_f16, &b.y2_f32);
                scatter(&b.y_f32, S_GDN_QKV_PLANE, cdim, z, 0);
                scatter(&b.y2_f32, S_GDN_Z_PLANE, vd, z, 0);
                gemm(model.meta[r + 58], nv, hidden, &b.x_f16, &b.y_f32);
                gemm(model.meta[r + 59], nv, hidden, &b.x_f16, &b.y2_f32);
                scatter(&b.y_f32, 5120, nv, z, 0); // S_GDN_A
                scatter(&b.y2_f32, 5632, nv, z, 0); // S_GDN_B
                go(&f.gdn_conv, (g32(cdim), 1, 1), 32, &p0);
                go(&f.gdn_step_n, (nv as u32, 1, 1), 128, &p0);
                pack_f16(S_GDN_O_PLANE, vd, z);
                gemm(model.meta[r + 29], hidden, vd, &b.x_f16, &b.y_f32);
                scatter(&b.y_f32, S_PARTS_PLANE, hidden, z, 0);
            } else {
                go(&f.gdn_proj_b, (gw8(cdim + nv * dv + nv), 1, z), 256, &p0);
                go(&f.gdn_conv, (g32(cdim), 1, 1), 32, &p0);
                go(&f.gdn_step_n, (nv as u32, 1, 1), 128, &p0);
                go(&f.gdn_out, (gw8(hidden), 1, z), 256, &p0);
            }
        } else {
            let (qh, qrows, krows) = (model.anchor_q_heads, model.anchor_q_heads * hd, model.anchor_kv_heads * hd);
            let whole = position + k <= model.anchor_window;
            if use_sg && whole {
                pack_f16(S_NORM_PLANE, hidden, z);
                gemm(model.meta[r + 11], qrows, hidden, &b.x_f16, &b.y_f32);
                gemm(model.meta[r + 12], krows, hidden, &b.x_f16, &b.y2_f32);
                gemm(model.meta[r + 13], krows, hidden, &b.x_f16, &b.y3_f32);
                let half_u = (model.rotary_dim / 2) as u32;
                let kv_ring_off = model.meta[r + 26];
                let stride_u = STRIDE as u32;
                let pos_u = position as u32;
                let w_u = model.anchor_window as u32;
                let qr_u = qrows as u32;
                let kr_u = krows as u32;
                let hd_u = hd as u32;
                let kvh_u = model.anchor_kv_heads as u32;
                enc.set_compute_pipeline_state(&f.scatter_anchor_qkv);
                enc.set_buffer(0, Some(&b.y_f32), 0);
                enc.set_buffer(1, Some(&b.y2_f32), 0);
                enc.set_buffer(2, Some(&b.y3_f32), 0);
                enc.set_buffer(3, Some(&b.scratch), 0);
                enc.set_buffer(4, Some(&q.kv), 0);
                set_bytes_t(enc, 5, &stride_u);
                set_bytes_t(enc, 6, &pos_u);
                set_bytes_t(enc, 7, &w_u);
                set_bytes_t(enc, 8, &qr_u);
                set_bytes_t(enc, 9, &kr_u);
                set_bytes_t(enc, 10, &hd_u);
                set_bytes_t(enc, 11, &half_u);
                set_bytes_t(enc, 12, &kv_ring_off);
                set_bytes_t(enc, 13, &kvh_u);
                enc.dispatch_thread_groups(
                    MTLSize::new(g256(qrows.max(krows)) as u64, 1, z as u64),
                    MTLSize::new(256, 1, 1),
                );
                if model.ring != RingMode::F32 {
                    go(&f.ring_commit, (2 * model.anchor_kv_heads as u32, 1, z), 32, &p0);
                }
                go(&f.attend_fused, (qh as u32, 1, z), 256, &p0);
                pack_f16(CP_ATT_PLANE, qrows, z);
                gemm(model.meta[r + 14], hidden, qrows, &b.x_f16, &b.y_f32);
                scatter(&b.y_f32, S_PARTS_PLANE, hidden, z, 0);
            } else {
                let runs: Vec<(usize, u32)> =
                    if whole { vec![(0, z)] } else { (0..k).map(|t| (t, 1)).collect() };
                for (first, zs) in runs {
                    let pf = params(first);
                    go(&f.anchor_project, (gw8(qrows + 2 * krows), 1, zs), 256, &pf);
                    if model.ring != RingMode::F32 {
                        go(&f.ring_commit, (2 * model.anchor_kv_heads as u32, 1, zs), 32, &pf);
                    }
                    go(&f.attend_fused, (qh as u32, 1, zs), 256, &pf);
                    go(&f.anchor_out, (gw8(hidden), 1, zs), 256, &pf);
                }
            }
        }
        go(&f.post_norm, (1, 1, z), 256, &p0);
        let moe = model.meta[r + 15] == 1;
        if moe {
            let ne = model.meta[r + 16] as u32;
            go(&f.route_experts, (ne, 1, z), 256, &p0);
            go(&f.route_pick, (1, 1, z), 256, &p0);
        }
        let inter = model.intermediate;
        if use_sg {
            pack_f16(S_NORM_PLANE, hidden, z);
            gemm(model.meta[r + 21], inter, hidden, &b.x_f16, &b.y_f32);
            gemm(model.meta[r + 22], inter, hidden, &b.x_f16, &b.y2_f32);
            let total_u = (k * inter) as u32;
            enc.set_compute_pipeline_state(&f.silu_mul_pack_f16);
            enc.set_buffer(0, Some(&b.y_f32), 0);
            enc.set_buffer(1, Some(&b.y2_f32), 0);
            enc.set_buffer(2, Some(&b.x_f16), 0);
            set_bytes_t(enc, 3, &total_u);
            enc.dispatch_thread_groups(MTLSize::new(g256(k * inter) as u64, 1, 1), MTLSize::new(256, 1, 1));
            gemm(model.meta[r + 23], hidden, inter, &b.x_f16, &b.y_f32);
            scatter(&b.y_f32, S_PARTS_PLANE, hidden, z, 0);
            if moe {
                go(&f.ffn_up_exp, (gw8(inter), 1, z), 256, &p0);
                go(&f.ffn_down_exp_add, (gw8(hidden), 1, z), 256, &p0);
            }
        } else {
            go(&f.ffn_up, (gw8(inter * if moe { 2 } else { 1 }), 1, z), 256, &p0);
            go(&f.ffn_down, (gw8(hidden), 1, z), 256, &p0);
        }
        if stop == Some(li) {
            // The residual is lazy: this layer's FFN output sits in each
            // row's S_PARTS until the next layer's input norm folds it into
            // the hidden. Run that norm (layer li + 1) for the fold alone.
            go(&f.norm, (1, 1, z), 256, &Params { layer: li as u32 + 1, flags: flags & !2, ..p0 });
            return Ok(());
        }
        if li + 1 == model.layers {
            let plast = params(k - 1);
            go(&f.final_norm, (1, 1, 1), 256, &plast);
            go(&f.head, (model.cluster_count as u32, 1, 1), 256, &plast);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run(
    c: &Ctx,
    s: &mut EwState,
    f: &EwFuncs,
    model: &crate::gpu::EmbryoGraphModel,
    kv_id: u64,
    rows: &[f32],
    n: usize,
    position: usize,
    logits: &mut Vec<f32>,
) -> Result<(), String> {
    ensure_seq(c, s, model, kv_id);
    let dm = &s.models[&model.id];
    let key = (model.id, kv_id);
    let q = s.seqs.get_mut(&key).expect("made by ensure_seq");
    if !q.initialized || position == 0 {
        zero_buf(&q.state, q.state_bytes);
        zero_buf(&q.kv, q.kv_bytes);
    }
    run_on(c, &mut s.chunk, f, dm, q, model, rows, n, position, logits)
}

/// The packed model on the device and the sequence `(model.id, kv_id)`
/// (state, anchor KV and scratch allocated; a new sequence starts cold).
fn ensure_seq(c: &Ctx, s: &mut EwState, model: &crate::gpu::EmbryoGraphModel, kv_id: u64) {
    if !s.models.contains_key(&model.id) {
        let mut weights_host = model.weights.clone();
        let mut meta_host = model.meta.clone();
        if model.ring != RingMode::F32 {
            // Compact rings: each anchor's ring starts at its ordinal times
            // the compact layer size (in words), not at `ordinal·kv_stride`.
            let lb = ring_layer_bytes(model);
            for li in 0..model.layers {
                let r = crate::gpu::EMBRYO_META_HEADER + li * 64;
                if meta_host.get(r) == Some(&3) {
                    let ordinal = meta_host[r + 26] as usize / model.kv_stride.max(1);
                    meta_host[r + 26] = (ordinal * lb / 4) as u32;
                }
            }
        }
        if meta_host.len() > 23 {
            meta_host[23] = if model.rope_freq.is_empty() {
                u32::MAX
            } else {
                let off = weights_host.len() as u32;
                weights_host.extend_from_slice(&model.rope_freq);
                off
            };
        }
        let dm = DevModel {
            weights: buf_from_slice(c, &weights_host),
            meta: buf_from_slice(c, &meta_host),
            head: packed(c, &model.lm_head_packed),
            clusters: buf_from_slice(c, &model.clusters),
            final_norm: buf_from_slice(c, &model.final_norm),
            mats: packed(c, &model.mats),
        };
        s.models.insert(model.id, dm);
    }
    let key = (model.id, kv_id);
    if !s.seqs.contains_key(&key) {
        let (state_bytes, kv_bytes) = seq_bytes(model);
        let logits_words = model.vocab + 2 * model.cluster_count + 16;
        let scratch_bytes = STRIDE * 4;
        let q = DevSeq {
            state: buf_alloc(c, state_bytes),
            state_bytes,
            kv: buf_alloc(c, kv_bytes),
            kv_bytes,
            hidden: buf_alloc(c, model.hidden * 4 + 64),
            scratch: buf_alloc(c, scratch_bytes),
            logits: buf_alloc(c, logits_words * 4 + 64),
            initialized: false,
            next_position: 0,
        };
        zero_buf(&q.scratch, scratch_bytes);
        s.seqs.insert(key, q);
    }
}

/// The chunk buffers, made on first use.
fn ensure_chunk<'a>(c: &Ctx, chunk: &'a mut Option<ChunkBufs>, model: &crate::gpu::EmbryoGraphModel) -> &'a ChunkBufs {
    if chunk.is_none() {
        let scratch_bytes = CHUNK_POS * STRIDE * 4;
        let hidden_bytes = CHUNK_POS * model.hidden * 4 + 64;
        let b = ChunkBufs {
            scratch: buf_alloc(c, scratch_bytes),
            hidden: buf_alloc(c, hidden_bytes),
            hidden_bytes,
            x_f16: buf_alloc(c, CHUNK_POS * 2048 * 2),
            y_f32: buf_alloc(c, CHUNK_POS * 2048 * 4),
            y2_f32: buf_alloc(c, CHUNK_POS * 2048 * 4),
            y3_f32: buf_alloc(c, CHUNK_POS * 2048 * 4),
        };
        zero_buf(&b.scratch, scratch_bytes);
        *chunk = Some(b);
    }
    chunk.as_ref().expect("made above")
}

fn eps_flags_gate(model: &crate::gpu::EmbryoGraphModel) -> (f32, u32, f32) {
    static GATE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let gate = *GATE.get_or_init(|| {
        std::env::var("CMF_EMBRYO_HEAD_GATE").ok().and_then(|v| v.parse().ok()).unwrap_or(-9.21)
    });
    (f32::from_bits(model.meta.get(19).copied().unwrap_or(0)), model.norm_gemma as u32, gate)
}

/// `rows` (n × hidden, the input of layer `start`) through the chunk
/// kernels from `position`, layers `start..` — or `start..=upto`, every
/// row's hidden after `upto` then appended to `out`.
#[allow(clippy::too_many_arguments)]
fn run_chunks(
    c: &Ctx,
    chunk: &mut Option<ChunkBufs>,
    f: &EwFuncs,
    dm: &DevModel,
    q: &DevSeq,
    model: &crate::gpu::EmbryoGraphModel,
    rows: &[f32],
    n: usize,
    position: usize,
    stop: Option<usize>,
    start: usize,
    mut out: Option<&mut Vec<f32>>,
) -> Result<(), String> {
    let (eps, flags, gate) = eps_flags_gate(model);
    let hidden = model.hidden;
    let b = ensure_chunk(c, chunk, model);
    let mut done = 0;
    while done < n {
        let k = (n - done).min(CHUNK_POS);
        unsafe {
            std::ptr::copy_nonoverlapping(
                rows[done * hidden..(done + k) * hidden].as_ptr(),
                b.hidden.contents() as *mut f32,
                k * hidden,
            );
        }
        let cb = c.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        encode_chunk(enc, f, dm, q, b, model, k, position + done, eps, flags, gate, stop, start)?;
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        if let Some(o) = out.as_mut() {
            let at = o.len();
            o.resize(at + k * hidden, 0.0);
            unsafe {
                std::ptr::copy_nonoverlapping(b.hidden.contents() as *const f32, o[at..].as_mut_ptr(), k * hidden);
            }
        }
        done += k;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_on(
    c: &Ctx,
    chunk: &mut Option<ChunkBufs>,
    f: &EwFuncs,
    dm: &DevModel,
    q: &DevSeq,
    model: &crate::gpu::EmbryoGraphModel,
    rows: &[f32],
    n: usize,
    position: usize,
    logits: &mut Vec<f32>,
) -> Result<(), String> {
    static GATE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let gate = *GATE.get_or_init(|| {
        std::env::var("CMF_EMBRYO_HEAD_GATE").ok().and_then(|v| v.parse().ok()).unwrap_or(-9.21)
    });
    let hidden = model.hidden;
    let eps = f32::from_bits(model.meta.get(19).copied().unwrap_or(0));
    let flags = model.norm_gemma as u32;

    if n > 1 && chunk_fits(model) {
        run_chunks(c, chunk, f, dm, q, model, rows, n, position, None, 0, None)?;
        logits.resize(model.vocab, 0.0);
        unsafe {
            std::ptr::copy_nonoverlapping(q.logits.contents() as *const f32, logits.as_mut_ptr(), model.vocab);
        }
        return Ok(());
    }

    if n == 1 {
        let cb = c.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        unsafe {
            std::ptr::copy_nonoverlapping(rows.as_ptr(), q.hidden.contents() as *mut f32, hidden);
        }
        encode_single_token(enc, f, dm, q, model, position as u32, eps, flags, gate);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    } else {
        for t in 0..n {
            let pos = position + t;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    rows[t * hidden..(t + 1) * hidden].as_ptr(),
                    q.hidden.contents() as *mut f32,
                    hidden,
                );
            }
            let cb_t = c.queue.new_command_buffer();
            let enc_t = cb_t.new_compute_command_encoder();
            encode_single_token(enc_t, f, dm, q, model, pos as u32, eps, flags, gate);
            enc_t.end_encoding();
            cb_t.commit();
            cb_t.wait_until_completed();
        }
    }
    logits.resize(model.vocab, 0.0);
    unsafe {
        std::ptr::copy_nonoverlapping(q.logits.contents() as *const f32, logits.as_mut_ptr(), model.vocab);
    }
    Ok(())
}

/// The router's φ probe on the resident graph: `n` embedded rows from
/// `position` through layers `0..=upto` in the prompt prefill's chunks,
/// stopping there; `out` gets every row's hidden AFTER layer `upto`
/// (`n × hidden`). The sequence's device state past `upto` is left cold
/// (a fresh sequence) or behind: the caller resets it. False = refused
/// before any device work.
pub fn probe_embryo_graph_rows(
    model: &Arc<crate::gpu::EmbryoGraphModel>,
    kv_id: u64,
    rows: &[f32],
    position: usize,
    n: usize,
    upto: usize,
    out: &mut Vec<f32>,
) -> bool {
    if n == 0 || upto + 1 >= model.layers || !chunk_fits(model) || !fits(model, rows.len(), n) {
        return false;
    }
    if !matches!(std::env::var("CMF_EMBRYO_RESIDENT").as_deref(), Ok("parallel") | Ok("1")) {
        return false;
    }
    let Some(c) = ctx() else { return false };
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(EwState::default);
    let f = match funcs(c, s, model.wide_q8, model.ring.code()) {
        Ok(f) => f,
        Err(e) => {
            decline("embryo wide", &e);
            return false;
        }
    };
    let key = (model.id, kv_id);
    if position != 0 && s.seqs.get(&key).is_none_or(|q| !q.initialized || q.next_position != position) {
        return false;
    }
    ensure_seq(c, s, model, kv_id);
    let dm = &s.models[&model.id];
    let q = s.seqs.get_mut(&key).expect("made by ensure_seq");
    if !q.initialized || position == 0 {
        zero_buf(&q.state, q.state_bytes);
        zero_buf(&q.kv, q.kv_bytes);
    }
    out.clear();
    match run_chunks(c, &mut s.chunk, &f, dm, q, model, rows, n, position, Some(upto), 0, Some(out)) {
        Ok(()) => {
            q.initialized = true;
            q.next_position = position + n;
            true
        }
        Err(e) => {
            decline("embryo probe", &e);
            s.seqs.remove(&key);
            false
        }
    }
}

/// The state and anchor KV bytes a sequence of `model` holds.
fn seq_bytes(model: &crate::gpu::EmbryoGraphModel) -> (usize, usize) {
    let state_bytes = (model.state_layers * model.state_stride).max(1) * 4;
    let kv_bytes = if model.ring == RingMode::F32 {
        (model.kv_layers * model.kv_stride).max(1) * 4
    } else {
        (model.kv_layers * ring_layer_bytes(model)).max(4)
    };
    (state_bytes, kv_bytes)
}

/// Park the router probe's sequence `kv_id` of `model` — its buffers, as
/// they stand — for the lane that serves the probed request; no copy. The
/// ticket and the sequence's next position come back; the previously
/// parked sequence is freed. None = no initialized sequence there.
pub fn park_embryo_graph_seq(model: &Arc<crate::gpu::EmbryoGraphModel>, kv_id: u64) -> Option<(u64, usize)> {
    static TICKET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    ctx()?;
    let mut g = STATE.lock().ok()?;
    let s = g.as_mut()?;
    s.parked = None;
    let key = (model.id, kv_id);
    if !s.seqs.get(&key).is_some_and(|q| q.initialized) {
        return None;
    }
    let q = s.seqs.remove(&key).expect("checked above");
    let (t, n) = (TICKET.fetch_add(1, Ordering::Relaxed), q.next_position);
    s.parked = Some((t, model.id, q));
    Some((t, n))
}

/// Make the parked probe sequence `ticket` (layers `0..from` over
/// positions `0..n`, every later layer cold) sequence `kv_id` of `model`
/// and run `rows` — those positions' hiddens after layer `from - 1` —
/// through layers `from..` in the prompt prefill's chunks: the sequence
/// then stands at `n`. No copy of the state. False = refused or failed
/// (the sequence is dropped: the caller starts fresh).
pub fn adopt_embryo_graph_rows(
    model: &Arc<crate::gpu::EmbryoGraphModel>,
    kv_id: u64,
    ticket: u64,
    rows: &[f32],
    n: usize,
    from: usize,
) -> bool {
    // `fits` judges one call's rows (at most EMBRYO_CHUNK_MAX); the rows
    // below go through in chunks of CHUNK_POS.
    let k = n.min(crate::gpu::EMBRYO_CHUNK_MAX);
    if n == 0 || from == 0 || from >= model.layers || rows.len() != n * model.hidden || !chunk_fits(model) || !fits(model, k * model.hidden, k) {
        return false;
    }
    if !matches!(std::env::var("CMF_EMBRYO_RESIDENT").as_deref(), Ok("parallel") | Ok("1")) {
        return false;
    }
    let Some(c) = ctx() else { return false };
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(EwState::default);
    let (sb, kb) = seq_bytes(model);
    let q = match s.parked.take() {
        Some((t, m, q)) if t == ticket && m == model.id && q.initialized && q.next_position == n && q.state_bytes == sb && q.kv_bytes == kb => q,
        other => {
            s.parked = other.filter(|(t, ..)| *t != ticket);
            return false;
        }
    };
    let f = match funcs(c, s, model.wide_q8, model.ring.code()) {
        Ok(f) => f,
        Err(e) => {
            decline("embryo wide", &e);
            return false;
        }
    };
    let key = (model.id, kv_id);
    s.seqs.insert(key, q);
    // the packed model (the sequence is there)
    ensure_seq(c, s, model, kv_id);
    let dm = &s.models[&model.id];
    let q = s.seqs.get_mut(&key).expect("inserted above");
    q.initialized = false;
    match run_chunks(c, &mut s.chunk, &f, dm, q, model, rows, n, 0, None, from, None) {
        Ok(()) => {
            q.initialized = true;
            q.next_position = n;
            true
        }
        Err(e) => {
            decline("embryo adopt", &e);
            s.seqs.remove(&key);
            false
        }
    }
}

fn copy_buf(dst: &Buffer, src: &Buffer, bytes: usize) {
    unsafe { std::ptr::copy_nonoverlapping(src.contents() as *const u8, dst.contents() as *mut u8, bytes) }
}

/// Copy sequence `kv_id` of `model` as it stands (the router probe at the
/// end of its φ input's head) into the head slot: a later probe with the
/// same head starts from it ([`restore_embryo_graph_head`]) instead of
/// walking the head again. Every submit was waited for, so the shared
/// buffers are at rest. False = nothing kept.
pub fn keep_embryo_graph_head(model: &Arc<crate::gpu::EmbryoGraphModel>, kv_id: u64) -> bool {
    let Some(c) = ctx() else { return false };
    let mut g = STATE.lock().unwrap();
    let Some(s) = g.as_mut() else { return false };
    let key = (model.id, kv_id);
    let Some((sb, kb)) = s.seqs.get(&key).filter(|q| q.initialized).map(|q| (q.state_bytes, q.kv_bytes)) else {
        s.head = None;
        return false;
    };
    if !s.head.as_ref().is_some_and(|h| h.state_bytes == sb && h.kv_bytes == kb) {
        s.head = Some(HeadCopy {
            owner: key,
            state: buf_alloc(c, sb),
            kv: buf_alloc(c, kb),
            state_bytes: sb,
            kv_bytes: kb,
            n: 0,
        });
    }
    let q = &s.seqs[&key];
    let h = s.head.as_mut().expect("made above");
    copy_buf(&h.state, &q.state, sb);
    copy_buf(&h.kv, &q.kv, kb);
    (h.owner, h.n) = (key, q.next_position);
    true
}

/// Start sequence `kv_id` of `model` from the kept head: it then stands
/// at the head's end, whose position comes back. None = the kept head
/// is not this sequence's own (nothing is touched).
pub fn restore_embryo_graph_head(model: &Arc<crate::gpu::EmbryoGraphModel>, kv_id: u64) -> Option<usize> {
    let c = ctx()?;
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(EwState::default);
    if !s.head.as_ref().is_some_and(|h| h.owner == (model.id, kv_id)) {
        return None;
    }
    ensure_seq(c, s, model, kv_id);
    let h = s.head.as_ref().expect("checked above");
    let q = s.seqs.get_mut(&(model.id, kv_id)).expect("made by ensure_seq");
    if q.state_bytes != h.state_bytes || q.kv_bytes != h.kv_bytes {
        return None;
    }
    copy_buf(&q.state, &h.state, h.state_bytes);
    copy_buf(&q.kv, &h.kv, h.kv_bytes);
    q.initialized = true;
    q.next_position = h.n;
    Some(h.n)
}

pub fn embryo_device_state_bytes(kv_id: u64) -> Option<(u64, u64)> {
    let g = STATE.lock().ok()?;
    let s = g.as_ref()?;
    s.seqs
        .iter()
        .find(|((_, id), _)| *id == kv_id)
        .map(|(_, q)| (q.state_bytes as u64, q.kv_bytes as u64))
}

pub fn embryo_device_next_position(kv_id: u64) -> Option<usize> {
    let g = STATE.lock().ok()?;
    let s = g.as_ref()?;
    s.seqs
        .iter()
        .find(|((_, id), _)| *id == kv_id)
        .and_then(|(_, q)| q.initialized.then_some(q.next_position))
}

/// Free the device copy of a model no pipeline holds, with what hangs on it
/// (every submit was waited for, so nothing reads it).
pub fn embryo_graph_model_drop(id: u64) {
    if let Ok(mut g) = STATE.lock()
        && let Some(s) = g.as_mut()
    {
        s.seqs.retain(|(m, _), _| *m != id);
        s.head.take_if(|h| h.owner.0 == id);
        s.parked.take_if(|(_, m, _)| *m == id);
        s.models.remove(&id);
    }
}

/// How many models the device holds.
#[doc(hidden)]
pub fn embryo_device_models() -> usize {
    STATE.lock().map_or(0, |g| g.as_ref().map_or(0, |s| s.models.len()))
}

pub fn embryo_graph_reset(kv_id: u64) {
    if ctx().is_none() {
        return;
    }
    if let Ok(mut g) = STATE.lock() {
        if let Some(s) = g.as_mut() {
            s.seqs.retain(|(_, id), _| *id != kv_id);
        }
    }
}
