//! The resident Embryo graph on CUDA (`gpu::forward_embryo_graph` and its
//! chunk, state and reset entries): 8-warp coalesced kernels, fused attention,
//! parallel router, single-graph CUDA Graph decode, and Tensor Core prefill.

use super::*;
use std::collections::HashMap;
use std::sync::Mutex;

const EW_SRC: &str = include_str!("embryo.cu");

#[derive(Clone, Copy)]
struct EwFuncs {
    norm: cs::CUfunction,
    post_norm: cs::CUfunction,
    final_norm: cs::CUfunction,
    gdn_project: cs::CUfunction,
    gdn_step: cs::CUfunction,
    gdn_out: cs::CUfunction,
    gdn_proj_b: cs::CUfunction,
    gdn_conv: cs::CUfunction,
    gdn_step_n: cs::CUfunction,
    anchor_project: cs::CUfunction,
    attend_fused: cs::CUfunction,
    anchor_out: cs::CUfunction,
    route_experts: cs::CUfunction,
    route_pick: cs::CUfunction,
    ffn_up: cs::CUfunction,
    ffn_down: cs::CUfunction,
    ffn_up_exp: cs::CUfunction,
    ffn_down_exp_add: cs::CUfunction,
    head: cs::CUfunction,
    pack_plane_f16: cs::CUfunction,
    scatter_plane: cs::CUfunction,
    silu_mul_pack_f16: cs::CUfunction,
    scatter_anchor_qkv: cs::CUfunction,
    expert_glu_mask_f16: cs::CUfunction,
    gdn_step_w: cs::CUfunction,
    gdn_out_norm: cs::CUfunction,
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

struct DevModel {
    weights: Buf,
    meta: Buf,
    head: Buf,
    clusters: Buf,
    final_norm: Buf,
    mats: Buf,
}

struct CapturedGraph {
    exec: cs::CUgraphExec,
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = cs::cuGraphExecDestroy(self.exec);
            }
        }
    }
}

struct DevSeq {
    state: Buf,
    kv: Buf,
    hidden: Buf,
    scratch: Buf,
    logits: Buf,
    initialized: bool,
    next_position: usize,
    graph: Option<CapturedGraph>,
}

struct ChunkBufs {
    scratch: Buf,
    hidden: Buf,
    x_f16: Buf,
    y_f32: Buf,
    y2_f32: Buf,
    y3_f32: Buf,
    /// The masked gated product of one routed expert (`k × inter` f16).
    g_f16: Buf,
}

#[derive(Default)]
struct EwState {
    f: [Option<Result<EwFuncs, String>>; 2],
    models: HashMap<u64, DevModel>,
    seqs: HashMap<(u64, u64), DevSeq>,
    chunk: Option<ChunkBufs>,
    /// The router probe's last sequence, parked for the lane that serves
    /// its request ([`park_embryo_graph_seq`], [`adopt_embryo_graph_rows`]):
    /// its ticket, its model and the sequence. The next park frees it.
    parked: Option<(u64, u64, DevSeq)>,
    /// Copies of a sequence as it stood earlier ([`keep_embryo_graph_head`]),
    /// by model, sequence and slot: pipelines of one file share the model,
    /// not their heads.
    heads: HashMap<(u64, u64, u8), HeadCopy>,
}

/// A sequence's state and anchor KV at position `n`, copied on the device.
struct HeadCopy {
    state: Buf,
    kv: Buf,
    n: usize,
}

unsafe impl Send for EwState {}

static STATE: Mutex<Option<EwState>> = Mutex::new(None);

pub const INTER_MAX: usize = 2048;
const FFN_WORDS: usize = 2 * 2048 + 16 * 1024;
const S_FFN: usize = 1 << 20;
const S_PART: usize = 434_176;
const S_NORM_PLANE: u32 = 0;
const S_GDN_Z_PLANE: u32 = 2048;
const S_GDN_O_PLANE: u32 = 6144;
const S_GDN_QKV_PLANE: u32 = 9216;
const S_PARTS_PLANE: u32 = 45056;
const CP_ATT_PLANE: u32 = 368640;

fn parts_end(model: &crate::gpu::EmbryoGraphModel) -> usize {
    S_PART + model.anchor_q_heads * (model.anchor_window + model.anchor_sink).div_ceil(32).max(1) * model.anchor_head_dim
}

const CHUNK_POS: usize = 64;
const CONV_MAX: usize = 16;

fn chunk_fits(model: &crate::gpu::EmbryoGraphModel) -> bool {
    parts_end(model) <= S_FFN && model.gdn_kk <= CONV_MAX
}

const STRIDE: usize = S_FFN + FFN_WORDS;

fn ffn_base() -> usize {
    S_FFN
}

fn scratch_words() -> usize {
    STRIDE
}

fn funcs(c: &Ctx, s: &mut EwState, q8: bool) -> Res<EwFuncs> {
    let slot = &mut s.f[q8 as usize];
    if slot.is_none() {
        let made = (|| -> Res<EwFuncs> {
            let m = compile(EW_SRC, vec![format!("-DQ8={}", q8 as u32), format!("-DS_FFN={}u", ffn_base())], c.arch)?;
            Ok(EwFuncs {
                norm: func(m, "ew_norm")?,
                post_norm: func(m, "ew_post_norm")?,
                final_norm: func(m, "ew_final_norm")?,
                gdn_project: func(m, "ew_gdn_project")?,
                gdn_step: func(m, "ew_gdn_step")?,
                gdn_out: func(m, "ew_gdn_out")?,
                gdn_proj_b: func(m, "ew_gdn_proj_b")?,
                gdn_conv: func(m, "ew_gdn_conv")?,
                gdn_step_n: func(m, "ew_gdn_step_n")?,
                anchor_project: func(m, "ew_anchor_project")?,
                attend_fused: func(m, "ew_attend_fused")?,
                anchor_out: func(m, "ew_anchor_out")?,
                route_experts: func(m, "ew_route_experts")?,
                route_pick: func(m, "ew_route_pick")?,
                ffn_up: func(m, "ew_ffn_up")?,
                ffn_down: func(m, "ew_ffn_down")?,
                ffn_up_exp: func(m, "ew_ffn_up_exp")?,
                ffn_down_exp_add: func(m, "ew_ffn_down_exp_add")?,
                head: func(m, "ew_head")?,
                pack_plane_f16: func(m, "ew_pack_plane_f16")?,
                scatter_plane: func(m, "ew_scatter_plane")?,
                silu_mul_pack_f16: func(m, "ew_silu_mul_pack_f16")?,
                expert_glu_mask_f16: func(m, "ew_expert_glu_mask_f16")?,
                gdn_step_w: func(m, "ew_gdn_step_w")?,
                gdn_out_norm: func(m, "ew_gdn_out_norm")?,
                scatter_anchor_qkv: func(m, "ew_scatter_anchor_qkv")?,
            })
        })();
        *slot = Some(made);
    }
    slot.as_ref().expect("set above").clone()
}

pub fn embryo_wide_ready(q8: bool) -> bool {
    let Some(c) = ctx() else { return false };
    if c.current().is_err() {
        return false;
    }
    let _st = c.st.lock().unwrap();
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(EwState::default);
    match funcs(c, s, q8) {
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
    forward_rows(model, kv_id, hidden, 1, position, logits, None)
}

pub fn forward_embryo_graph_chunk(
    model: &Arc<crate::gpu::EmbryoGraphModel>,
    kv_id: u64,
    rows: &[f32],
    position: usize,
    n: usize,
    logits: &mut Vec<f32>,
) -> bool {
    forward_rows(model, kv_id, rows, n, position, logits, None)
}

/// The router's φ probe on the resident graph: `n` embedded rows from
/// `position` through layers `0..=upto` in chunks of [`CHUNK_POS`] (the
/// prompt prefill's chunk kernels), stopping there; `out` gets every row's
/// hidden AFTER layer `upto` (`n × hidden`, the residual with that layer's
/// FFN folded in). The sequence's device state past `upto` is left behind,
/// so the caller resets the sequence after the probe. False = refused
/// before any device work (geometry, or `upto` is the last layer).
pub fn probe_embryo_graph_rows(
    model: &Arc<crate::gpu::EmbryoGraphModel>,
    kv_id: u64,
    rows: &[f32],
    position: usize,
    n: usize,
    upto: usize,
    out: &mut Vec<f32>,
) -> bool {
    if n == 0 || upto + 1 >= model.layers || !chunk_fits(model) {
        return false;
    }
    forward_rows(model, kv_id, rows, n, position, out, Some(upto))
}

fn forward_rows(
    model: &Arc<crate::gpu::EmbryoGraphModel>,
    kv_id: u64,
    rows: &[f32],
    n: usize,
    position: usize,
    logits: &mut Vec<f32>,
    probe: Option<usize>,
) -> bool {
    let dbg = std::env::var("CMF_EMBRYO_DBG").as_deref() == Ok("1");
    if !fits(model, rows.len(), n) {
        if dbg {
            eprintln!("embryo-dbg: cuda: geometry or n = {n} outside the wide kernels");
        }
        return false;
    }
    if !matches!(std::env::var("CMF_EMBRYO_RESIDENT").as_deref(), Ok("parallel") | Ok("1")) {
        return false;
    }
    let Some(c) = ctx() else { return false };
    if c.current().is_err() {
        return false;
    }
    let _st = c.st.lock().unwrap();
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(EwState::default);
    let f = match funcs(c, s, model.wide_q8) {
        Ok(f) => f,
        Err(e) => {
            decline("embryo wide", &e);
            return false;
        }
    };
    let key = (model.id, kv_id);
    if position != 0 && s.seqs.get(&key).is_none_or(|q| !q.initialized || q.next_position != position) {
        if dbg {
            eprintln!("embryo-dbg: cuda: detached position {position}");
        }
        if let Some(q) = s.seqs.get_mut(&key) {
            q.initialized = false;
            q.next_position = 0;
        }
        return false;
    }
    let t0 = std::time::Instant::now();
    let kt = std::env::var("CMF_EMBRYO_PROFILE").as_deref() == Ok("2");
    if kt {
        super::kt_start();
    }
    let ran = unsafe { run(c, s, f, model, kv_id, rows, n, position, logits, probe) };
    if kt {
        super::kt_stop();
    }
    match ran {
        Ok(()) => {
            let q = s.seqs.get_mut(&key).expect("made by run");
            q.initialized = true;
            q.next_position = position + n;
            if std::env::var("CMF_EMBRYO_PROFILE").as_deref() == Ok("1") {
                eprintln!("embryo-profile: cuda wide n={n} total={:.3}ms", t0.elapsed().as_secs_f64() * 1e3);
            }
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "embryo resident graph: cuda wide active card={} layers={} hidden={} vocab={} {} matrices {} MB",
                    c.name,
                    model.layers,
                    model.hidden,
                    model.vocab,
                    if model.wide_q8 { "q8_2f" } else { "f16" },
                    (model.mats.len() + model.lm_head_packed.len()) / 1_000_000,
                );
            }
            true
        }
        Err(e) => {
            let _ = c.sync();
            decline("embryo", &e);
            s.seqs.remove(&key);
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_single_token(
    c: &Ctx,
    f: EwFuncs,
    dm: &DevModel,
    q: &DevSeq,
    model: &crate::gpu::EmbryoGraphModel,
    pos_param: u32,
    eps: f32,
    flags: u32,
    gate: f32,
) -> Res<()> {
    let hidden = model.hidden;
    let hd = model.anchor_head_dim;
    let gw8 = |rows: usize| (rows.div_ceil(8).max(1) as u32, 1u32);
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
        let go = |func: cs::CUfunction, grid: (u32, u32), block: u32| -> Res<()> {
            unsafe {
                c.launch(
                    func,
                    grid,
                    block,
                    0,
                    kargs!(
                        dm.weights.ptr,
                        dm.meta.ptr,
                        dm.head.ptr,
                        q.state.ptr,
                        q.logits.ptr,
                        p,
                        q.scratch.ptr,
                        dm.mats.ptr,
                        dm.clusters.ptr,
                        dm.final_norm.ptr,
                        q.hidden.ptr,
                        q.kv.ptr
                    ),
                )
            }
        };
        go(f.norm, (1, 1), 256)?;
        if kind == 4 {
            let (nv, dv, cdim) = (model.gdn_heads, model.gdn_dv, model.gdn_c_dim());
            go(f.gdn_project, gw8(cdim + nv * dv + nv), 256)?;
            go(f.gdn_step, (nv as u32, 1), 128)?;
            go(f.gdn_out, gw8(hidden), 256)?;
        } else {
            let (qh, qrows, krows) = (model.anchor_q_heads, model.anchor_q_heads * hd, model.anchor_kv_heads * hd);
            go(f.anchor_project, gw8(qrows + 2 * krows), 256)?;
            go(f.attend_fused, (qh as u32, 1), 256)?;
            go(f.anchor_out, gw8(hidden), 256)?;
        }
        go(f.post_norm, (1, 1), 256)?;
        let moe = model.meta[r + 15] == 1;
        if moe {
            let ne = model.meta[r + 16] as u32;
            go(f.route_experts, (ne, 1), 256)?;
            go(f.route_pick, (1, 1), 256)?;
        }
        go(f.ffn_up, gw8(model.intermediate * if moe { 2 } else { 1 }), 256)?;
        go(f.ffn_down, gw8(hidden), 256)?;
        if li + 1 == model.layers {
            go(f.final_norm, (1, 1), 256)?;
            go(f.head, (model.cluster_count as u32, 1), 256)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn run(
    c: &Ctx,
    s: &mut EwState,
    f: EwFuncs,
    model: &crate::gpu::EmbryoGraphModel,
    kv_id: u64,
    rows: &[f32],
    n: usize,
    position: usize,
    logits: &mut Vec<f32>,
    probe: Option<usize>,
) -> Res<()> {
    ensure_seq(c, s, model, kv_id)?;
    let q = s.seqs.get_mut(&(model.id, kv_id)).expect("made by ensure_seq");
    if !q.initialized || position == 0 {
        unsafe {
            cu::memset_d8_async(q.state.ptr, 0, q.state.bytes, c.stream).map_err(derr)?;
            cu::memset_d8_async(q.kv.ptr, 0, q.kv.bytes, c.stream).map_err(derr)?;
        }
    }
    unsafe { run_on(c, s, f, model, kv_id, rows, n, position, logits, probe) }
}

fn packed(data: &crate::gpu::Packed) -> Res<Buf> {
    // 64 spare bytes, as `Buf::from_slice` leaves.
    let b = Buf::new(data.len() + 64)?;
    for (off, bytes) in data.parts() {
        unsafe { htod(b.ptr + off as u64, bytes) }?;
    }
    Ok(b)
}

/// The packed model on the device and the sequence `(model.id, kv_id)`
/// (state, anchor KV and scratch allocated; a new sequence starts cold).
fn ensure_seq(c: &Ctx, s: &mut EwState, model: &crate::gpu::EmbryoGraphModel, kv_id: u64) -> Res<()> {
    if !s.models.contains_key(&model.id) {
        let mut weights_host = model.weights.clone();
        let mut meta_host = model.meta.clone();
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
            weights: Buf::from_slice(&weights_host)?,
            meta: Buf::from_slice(&meta_host)?,
            head: packed(&model.lm_head_packed)?,
            clusters: Buf::from_slice(&model.clusters)?,
            final_norm: Buf::from_slice(&model.final_norm)?,
            mats: packed(&model.mats)?,
        };
        s.models.insert(model.id, dm);
    }
    let key = (model.id, kv_id);
    if !s.seqs.contains_key(&key) {
        let state_bytes = (model.state_layers * model.state_stride).max(1) * 4;
        let kv_bytes = (model.kv_layers * model.kv_stride).max(1) * 4;
        let logits_words = model.vocab + 2 * model.cluster_count + 16;
        let q = DevSeq {
            state: Buf::direct(state_bytes)?,
            kv: Buf::direct(kv_bytes)?,
            hidden: Buf::direct(model.hidden * 4 + 64)?,
            scratch: Buf::direct(scratch_words() * 4)?,
            logits: Buf::direct(logits_words * 4 + 64)?,
            initialized: false,
            next_position: 0,
            graph: None,
        };
        unsafe { cu::memset_d8_async(q.scratch.ptr, 0, q.scratch.bytes, c.stream).map_err(derr)? };
        s.seqs.insert(key, q);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_on(
    c: &Ctx,
    s: &mut EwState,
    f: EwFuncs,
    model: &crate::gpu::EmbryoGraphModel,
    kv_id: u64,
    rows: &[f32],
    n: usize,
    position: usize,
    logits: &mut Vec<f32>,
    probe: Option<usize>,
) -> Res<()> {
    let dm = &s.models[&model.id];
    let q = s.seqs.get_mut(&(model.id, kv_id)).expect("made by ensure_seq");
    static GATE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let gate = *GATE.get_or_init(|| {
        std::env::var("CMF_EMBRYO_HEAD_GATE").ok().and_then(|v| v.parse().ok()).unwrap_or(-9.21)
    });
    let hidden = model.hidden;
    let eps = f32::from_bits(model.meta.get(19).copied().unwrap_or(0));
    let flags = model.norm_gemma as u32;
    if let Some(upto) = probe {
        // φ probe: every row's hidden after `upto` comes back (`logits` is
        // the row buffer); the chunk kernels serve any k >= 1.
        logits.clear();
        logits.resize(n * hidden, 0.0);
        let mut done = 0;
        while done < n {
            let k = (n - done).min(CHUNK_POS);
            unsafe {
                run_chunk(c, &f, dm, q, &mut s.chunk, model, &rows[done * hidden..(done + k) * hidden], k, position + done, eps, flags, gate, Some(upto), 0)?;
                let b = s.chunk.as_ref().expect("made by run_chunk");
                cu::memcpy_dtoh_async(&mut logits[done * hidden..(done + k) * hidden], b.hidden.ptr, c.stream).map_err(derr)?;
            }
            done += k;
        }
        return c.sync();
    }
    if n > 1 && chunk_fits(model) {
        let mut done = 0;
        while done < n {
            let k = (n - done).min(CHUNK_POS);
            unsafe {
                run_chunk(c, &f, dm, q, &mut s.chunk, model, &rows[done * hidden..(done + k) * hidden], k, position + done, eps, flags, gate, None, 0)?;
            }
            done += k;
        }
        logits.resize(model.vocab, 0.0);
        unsafe { cu::memcpy_dtoh_async(&mut logits[..], q.logits.ptr, c.stream).map_err(derr)? };
        return c.sync();
    }

    let use_graph = n == 1
        && std::env::var("CMF_EMBRYO_PROFILE").as_deref() != Ok("2")
        && std::env::var("CMF_EMBRYO_CUDA_GRAPH").as_deref() != Ok("0");
    if use_graph {
        let pos_dev = q.logits.ptr + ((model.vocab + 2 * model.cluster_count) * 4) as u64;
        let pos_u32 = [position as u32];
        unsafe {
            cu::memcpy_htod_async(q.hidden.ptr, &rows[..hidden], c.stream).map_err(derr)?;
            cu::memcpy_htod_async(pos_dev, &pos_u32, c.stream).map_err(derr)?;
        }
        if q.graph.is_none() {
            let mut graph: cs::CUgraph = std::ptr::null_mut();
            let r_cap = unsafe {
                cs::cuStreamBeginCapture_v2(
                    c.stream,
                    cs::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            };
            if r_cap == cs::cudaError_enum::CUDA_SUCCESS {
                let res_launch = unsafe { launch_single_token(c, f, dm, q, model, u32::MAX, eps, flags, gate) };
                let r_end = unsafe { cs::cuStreamEndCapture(c.stream, &mut graph) };
                if res_launch.is_ok() && r_end == cs::cudaError_enum::CUDA_SUCCESS && !graph.is_null() {
                    let mut exec: cs::CUgraphExec = std::ptr::null_mut();
                    let r_inst = unsafe { cs::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
                    unsafe {
                        let _ = cs::cuGraphDestroy(graph);
                    }
                    if r_inst == cs::cudaError_enum::CUDA_SUCCESS && !exec.is_null() {
                        q.graph = Some(CapturedGraph { exec });
                    }
                }
            }
        }
        if let Some(cg) = q.graph.as_ref() {
            unsafe {
                cs::cuGraphLaunch(cg.exec, c.stream).result().map_err(derr)?;
            }
        } else {
            unsafe { launch_single_token(c, f, dm, q, model, position as u32, eps, flags, gate)? };
        }
        logits.resize(model.vocab, 0.0);
        unsafe { cu::memcpy_dtoh_async(&mut logits[..], q.logits.ptr, c.stream).map_err(derr)? };
        return c.sync();
    }

    for t in 0..n {
        let pos = position + t;
        unsafe { cu::memcpy_htod_async(q.hidden.ptr, &rows[t * hidden..(t + 1) * hidden], c.stream).map_err(derr)? };
        unsafe { launch_single_token(c, f, dm, q, model, pos as u32, eps, flags, gate)? };
    }
    logits.resize(model.vocab, 0.0);
    unsafe { cu::memcpy_dtoh_async(&mut logits[..], q.logits.ptr, c.stream).map_err(derr)? };
    c.sync()
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_chunk(
    c: &Ctx,
    f: &EwFuncs,
    dm: &DevModel,
    q: &mut DevSeq,
    bufs: &mut Option<ChunkBufs>,
    model: &crate::gpu::EmbryoGraphModel,
    rows: &[f32],
    k: usize,
    position: usize,
    eps: f32,
    flags: u32,
    gate: f32,
    stop: Option<usize>,
    start: usize,
) -> Res<()> {
    if bufs.is_none() {
        let b = ChunkBufs {
            scratch: Buf::direct(CHUNK_POS * STRIDE * 4)?,
            hidden: Buf::direct(CHUNK_POS * model.hidden * 4 + 64)?,
            x_f16: Buf::direct(CHUNK_POS * 2048 * 2)?,
            y_f32: Buf::direct(CHUNK_POS * 2048 * 4)?,
            y2_f32: Buf::direct(CHUNK_POS * 2048 * 4)?,
            y3_f32: Buf::direct(CHUNK_POS * 2048 * 4)?,
            g_f16: Buf::direct(CHUNK_POS * 2048 * 2)?,
        };
        unsafe { cu::memset_d8_async(b.scratch.ptr, 0, b.scratch.bytes, c.stream).map_err(derr)? };
        *bufs = Some(b);
    }
    let b = bufs.as_ref().expect("made above");
    if b.hidden.bytes < k * model.hidden * 4 {
        return Err(format!("embryo chunk: the hidden buffer holds {} bytes, {} needed", b.hidden.bytes, k * model.hidden * 4));
    }
    let hidden = model.hidden;
    let g32 = |threads: usize| threads.div_ceil(32).max(1) as u32;
    let gw8 = |rows_n: usize| rows_n.div_ceil(8).max(1) as u32;
    let g256 = |elems: usize| elems.div_ceil(256).max(1) as u32;
    let hd = model.anchor_head_dim;
    let use_tc = !model.wide_q8
        && k >= 8
        && std::env::var("CMF_EMBRYO_CUDA_TC").as_deref() != Ok("0");
    let moe_gemm = std::env::var("CMF_EMBRYO_CUDA_MOE_GEMM").as_deref() != Ok("0");
    // The chunk's GDN recurrence one warp per column group, the state in
    // registers (CMF_EMBRYO_CUDA_GDN_WARP=0: one block per head, the state
    // read and written in device memory every position).
    let gdn_warp = std::env::var("CMF_EMBRYO_CUDA_GDN_WARP").as_deref() != Ok("0")
        && model.gdn_dk <= 4 * 32 * 4
        && model.gdn_dv <= 256;
    let gdn_step = |li_go: &dyn Fn(cs::CUfunction, (u32, u32, u32), u32) -> Res<()>| -> Res<()> {
        if gdn_warp {
            let groups = model.gdn_heads * (model.gdn_dv / 4);
            li_go(f.gdn_step_w, (groups.div_ceil(4) as u32, 1, 1), 128)?;
            li_go(f.gdn_out_norm, (model.gdn_heads as u32, 1, k as u32), 64)
        } else {
            li_go(f.gdn_step_n, (model.gdn_heads as u32, 1, 1), 128)
        }
    };
    let mat_ptr = |off_vals: u32| -> u64 { dm.mats.ptr + (off_vals as u64) * 2 };

    unsafe { cu::memcpy_htod_async(b.hidden.ptr, &rows[..k * hidden], c.stream).map_err(derr)? };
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
        let go = |func: cs::CUfunction, grid: (u32, u32, u32), block: u32, p: Params| -> Res<()> {
            unsafe {
                c.launch_3d(
                    func,
                    grid,
                    block,
                    0,
                    kargs!(
                        dm.weights.ptr,
                        dm.meta.ptr,
                        dm.head.ptr,
                        q.state.ptr,
                        q.logits.ptr,
                        p,
                        b.scratch.ptr,
                        dm.mats.ptr,
                        dm.clusters.ptr,
                        dm.final_norm.ptr,
                        b.hidden.ptr,
                        q.kv.ptr
                    ),
                )
            }
        };
        let pack_f16 = |plane: u32, cols: usize, zs: u32| -> Res<()> {
            unsafe {
                c.launch_3d(
                    f.pack_plane_f16,
                    (g256(cols), 1, zs),
                    256,
                    0,
                    kargs!(b.scratch.ptr, b.x_f16.ptr, plane, cols as u32, STRIDE as u32),
                )
            }
        };
        let scatter = |y_ptr: u64, plane: u32, cols: usize, zs: u32, add_mode: u32| -> Res<()> {
            unsafe {
                c.launch_3d(
                    f.scatter_plane,
                    (g256(cols), 1, zs),
                    256,
                    0,
                    kargs!(y_ptr, b.scratch.ptr, plane, cols as u32, STRIDE as u32, add_mode),
                )
            }
        };
        let z = k as u32;
        go(f.norm, (1, 1, z), 256, params(0))?;
        if kind == 4 {
            let (nv, dv, cdim) = (model.gdn_heads, model.gdn_dv, model.gdn_c_dim());
            if use_tc {
                pack_f16(S_NORM_PLANE, hidden, z)?;
                unsafe {
                    c.gemm(true, false, cdim, k, hidden, 1.0, mat_ptr(model.meta[r + 56]), hidden, b.x_f16.ptr, hidden, 0.0, b.y_f32.ptr, cdim, Gemm::Half)?;
                    c.gemm(true, false, dv * nv, k, hidden, 1.0, mat_ptr(model.meta[r + 57]), hidden, b.x_f16.ptr, hidden, 0.0, b.y2_f32.ptr, dv * nv, Gemm::Half)?;
                }
                let vd = nv * dv;
                scatter(b.y_f32.ptr, S_GDN_QKV_PLANE, cdim, z, 0)?;
                scatter(b.y2_f32.ptr, S_GDN_Z_PLANE, vd, z, 0)?;
                unsafe {
                    c.gemm(true, false, nv, k, hidden, 1.0, mat_ptr(model.meta[r + 58]), hidden, b.x_f16.ptr, hidden, 0.0, b.y_f32.ptr, nv, Gemm::Half)?;
                    c.gemm(true, false, nv, k, hidden, 1.0, mat_ptr(model.meta[r + 59]), hidden, b.x_f16.ptr, hidden, 0.0, b.y2_f32.ptr, nv, Gemm::Half)?;
                }
                scatter(b.y_f32.ptr, 5120, nv, z, 0)?; // S_GDN_A
                scatter(b.y2_f32.ptr, 5632, nv, z, 0)?; // S_GDN_B
                go(f.gdn_conv, (g32(cdim), 1, 1), 32, params(0))?;
                gdn_step(&|func, grid, block| go(func, grid, block, params(0)))?;
                pack_f16(S_GDN_O_PLANE, vd, z)?;
                unsafe {
                    c.gemm(true, false, hidden, k, vd, 1.0, mat_ptr(model.meta[r + 29]), vd, b.x_f16.ptr, vd, 0.0, b.y_f32.ptr, hidden, Gemm::Half)?;
                }
                scatter(b.y_f32.ptr, S_PARTS_PLANE, hidden, z, 0)?;
            } else {
                go(f.gdn_proj_b, (gw8(cdim + nv * dv + nv), 1, z), 256, params(0))?;
                go(f.gdn_conv, (g32(cdim), 1, 1), 32, params(0))?;
                gdn_step(&|func, grid, block| go(func, grid, block, params(0)))?;
                go(f.gdn_out, (gw8(hidden), 1, z), 256, params(0))?;
            }
        } else {
            let (qh, qrows, krows) = (model.anchor_q_heads, model.anchor_q_heads * hd, model.anchor_kv_heads * hd);
            let whole = position + k <= model.anchor_window;
            if use_tc && whole {
                pack_f16(S_NORM_PLANE, hidden, z)?;
                unsafe {
                    c.gemm(true, false, qrows, k, hidden, 1.0, mat_ptr(model.meta[r + 11]), hidden, b.x_f16.ptr, hidden, 0.0, b.y_f32.ptr, qrows, Gemm::Half)?;
                    c.gemm(true, false, krows, k, hidden, 1.0, mat_ptr(model.meta[r + 12]), hidden, b.x_f16.ptr, hidden, 0.0, b.y2_f32.ptr, krows, Gemm::Half)?;
                    c.gemm(true, false, krows, k, hidden, 1.0, mat_ptr(model.meta[r + 13]), hidden, b.x_f16.ptr, hidden, 0.0, b.y3_f32.ptr, krows, Gemm::Half)?;
                    let half = (model.rotary_dim / 2) as u32;
                    let kv_ring_off = model.meta[r + 26];
                    c.launch_3d(
                        f.scatter_anchor_qkv,
                        (g256(qrows.max(krows)), 1, z),
                        256,
                        0,
                        kargs!(
                            b.y_f32.ptr,
                            b.y2_f32.ptr,
                            b.y3_f32.ptr,
                            b.scratch.ptr,
                            q.kv.ptr,
                            STRIDE as u32,
                            position as u32,
                            model.anchor_window as u32,
                            qrows as u32,
                            krows as u32,
                            hd as u32,
                            half,
                            kv_ring_off,
                            model.anchor_kv_heads as u32
                        ),
                    )?;
                }
                go(f.attend_fused, (qh as u32, 1, z), 256, params(0))?;
                pack_f16(CP_ATT_PLANE, qrows, z)?;
                unsafe {
                    c.gemm(true, false, hidden, k, qrows, 1.0, mat_ptr(model.meta[r + 14]), qrows, b.x_f16.ptr, qrows, 0.0, b.y_f32.ptr, hidden, Gemm::Half)?;
                }
                scatter(b.y_f32.ptr, S_PARTS_PLANE, hidden, z, 0)?;
            } else {
                let runs: Vec<(usize, usize, u32)> =
                    if whole { vec![(0, k, z)] } else { (0..k).map(|t| (t, t + 1, 1)).collect() };
                for (first, _end, zs) in runs {
                    go(f.anchor_project, (gw8(qrows + 2 * krows), 1, zs), 256, params(first))?;
                    go(f.attend_fused, (qh as u32, 1, zs), 256, params(first))?;
                    go(f.anchor_out, (gw8(hidden), 1, zs), 256, params(first))?;
                }
            }
        }
        go(f.post_norm, (1, 1, z), 256, params(0))?;
        let moe = model.meta[r + 15] == 1;
        if moe {
            let ne = model.meta[r + 16] as u32;
            go(f.route_experts, (ne, 1, z), 256, params(0))?;
            go(f.route_pick, (1, 1, z), 256, params(0))?;
        }
        let inter = model.intermediate;
        if use_tc {
            pack_f16(S_NORM_PLANE, hidden, z)?;
            unsafe {
                c.gemm(true, false, inter, k, hidden, 1.0, mat_ptr(model.meta[r + 21]), hidden, b.x_f16.ptr, hidden, 0.0, b.y_f32.ptr, inter, Gemm::Half)?;
                c.gemm(true, false, inter, k, hidden, 1.0, mat_ptr(model.meta[r + 22]), hidden, b.x_f16.ptr, hidden, 0.0, b.y2_f32.ptr, inter, Gemm::Half)?;
                c.launch_3d(
                    f.silu_mul_pack_f16,
                    (g256(k * inter), 1, 1),
                    256,
                    0,
                    kargs!(b.y_f32.ptr, b.y2_f32.ptr, b.x_f16.ptr, (k * inter) as u32),
                )?;
                c.gemm(true, false, hidden, k, inter, 1.0, mat_ptr(model.meta[r + 23]), inter, b.x_f16.ptr, inter, 0.0, b.y_f32.ptr, hidden, Gemm::Half)?;
            }
            scatter(b.y_f32.ptr, S_PARTS_PLANE, hidden, z, 0)?;
            if moe && moe_gemm {
                // The routed expert as chunk GEMMs (CMF_EMBRYO_CUDA_MOE_GEMM=0:
                // the per-row matvecs, which read an expert's matrices once
                // per row): every expert over every row, the rows of the
                // others masked to zero before its down GEMM; the four down
                // GEMMs accumulate, then add onto the shared FFN's output.
                pack_f16(S_NORM_PLANE, hidden, z)?;
                for e in 0..model.meta[r + 16] as usize {
                    let (wg, wu, wd) = (model.meta[r + 32 + e * 3], model.meta[r + 33 + e * 3], model.meta[r + 34 + e * 3]);
                    unsafe {
                        c.gemm(true, false, inter, k, hidden, 1.0, mat_ptr(wg), hidden, b.x_f16.ptr, hidden, 0.0, b.y_f32.ptr, inter, Gemm::Half)?;
                        c.gemm(true, false, inter, k, hidden, 1.0, mat_ptr(wu), hidden, b.x_f16.ptr, hidden, 0.0, b.y2_f32.ptr, inter, Gemm::Half)?;
                        c.launch_3d(
                            f.expert_glu_mask_f16,
                            (g256(k * inter), 1, 1),
                            256,
                            0,
                            kargs!(b.y_f32.ptr, b.y2_f32.ptr, b.scratch.ptr, b.g_f16.ptr, inter as u32, k as u32, STRIDE as u32, e as u32),
                        )?;
                        let beta = if e == 0 { 0.0 } else { 1.0 };
                        c.gemm(true, false, hidden, k, inter, 1.0, mat_ptr(wd), inter, b.g_f16.ptr, inter, beta, b.y3_f32.ptr, hidden, Gemm::Half)?;
                    }
                }
                scatter(b.y3_f32.ptr, S_PARTS_PLANE, hidden, z, 1)?;
            } else if moe {
                go(f.ffn_up_exp, (gw8(inter), 1, z), 256, params(0))?;
                go(f.ffn_down_exp_add, (gw8(hidden), 1, z), 256, params(0))?;
            }
        } else {
            go(f.ffn_up, (gw8(inter * if moe { 2 } else { 1 }), 1, z), 256, params(0))?;
            go(f.ffn_down, (gw8(hidden), 1, z), 256, params(0))?;
        }
        if stop == Some(li) {
            // The residual is lazy: this layer's FFN output sits in each
            // row's S_PARTS until the next layer's input norm folds it into
            // the hidden. Run that norm (layer li + 1) for the fold alone;
            // its normalized rows and folds land in scratch, unread.
            go(f.norm, (1, 1, z), 256, Params { layer: li as u32 + 1, ..params(0) })?;
            return Ok(());
        }
        if li + 1 == model.layers {
            go(f.final_norm, (1, 1, 1), 256, params(k - 1))?;
            go(f.head, (model.cluster_count as u32, 1, 1), 256, params(k - 1))?;
        }
    }
    Ok(())
}

/// The state and anchor KV bytes a sequence of `model` holds.
fn seq_bytes(model: &crate::gpu::EmbryoGraphModel) -> (usize, usize) {
    ((model.state_layers * model.state_stride).max(1) * 4, (model.kv_layers * model.kv_stride).max(1) * 4)
}

/// Park the router probe's sequence `kv_id` of `model` — its buffers, as
/// they stand — for the lane that serves the probed request; no copy. The
/// ticket and the sequence's next position come back; the previously
/// parked sequence is freed. None = no initialized sequence there.
pub fn park_embryo_graph_seq(model: &Arc<crate::gpu::EmbryoGraphModel>, kv_id: u64) -> Option<(u64, usize)> {
    static TICKET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let c = ctx()?;
    c.current().ok()?;
    let _st = c.st.lock().unwrap();
    let mut g = STATE.lock().ok()?;
    let s = g.as_mut()?;
    s.parked = None;
    let key = (model.id, kv_id);
    if !s.seqs.get(&key).is_some_and(|q| q.initialized) {
        return None;
    }
    let mut q = s.seqs.remove(&key).expect("checked above");
    // a decode graph captured on this sequence names its owner's buffers
    q.graph = None;
    let (t, n) = (TICKET.fetch_add(1, std::sync::atomic::Ordering::Relaxed), q.next_position);
    s.parked = Some((t, model.id, q));
    Some((t, n))
}

/// Make the parked probe sequence `ticket` (layers `0..from` over
/// positions `0..n`, every later layer cold) sequence `kv_id` of `model`
/// and run `rows` — those positions' hiddens after layer `from - 1` —
/// through layers `from..` in the prompt prefill's chunks: the sequence
/// then stands at `n` as if the whole stack had prefilled it. No copy of
/// the state. False = refused or failed (the sequence is dropped: the
/// caller starts fresh).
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
    if c.current().is_err() {
        return false;
    }
    let _st = c.st.lock().unwrap();
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(EwState::default);
    let (sb, kb) = seq_bytes(model);
    let q = match s.parked.take() {
        Some((t, m, q)) if t == ticket && m == model.id && q.initialized && q.next_position == n && q.state.bytes == sb && q.kv.bytes == kb => q,
        other => {
            s.parked = other.filter(|(t, ..)| *t != ticket);
            return false;
        }
    };
    let f = match funcs(c, s, model.wide_q8) {
        Ok(f) => f,
        Err(e) => {
            decline("embryo wide", &e);
            return false;
        }
    };
    let key = (model.id, kv_id);
    s.seqs.insert(key, q);
    let ran = (|| -> Res<()> {
        // the packed model (the sequence is there)
        ensure_seq(c, s, model, kv_id)?;
        let dm = &s.models[&model.id];
        let q = s.seqs.get_mut(&key).expect("inserted above");
        q.initialized = false;
        let (hidden, eps, flags) = (model.hidden, f32::from_bits(model.meta.get(19).copied().unwrap_or(0)), model.norm_gemma as u32);
        let gate = std::env::var("CMF_EMBRYO_HEAD_GATE").ok().and_then(|v| v.parse().ok()).unwrap_or(-9.21f32);
        let mut done = 0;
        while done < n {
            let k = (n - done).min(CHUNK_POS);
            unsafe {
                run_chunk(c, &f, dm, q, &mut s.chunk, model, &rows[done * hidden..(done + k) * hidden], k, done, eps, flags, gate, None, from)?;
            }
            done += k;
        }
        c.sync()
    })();
    match ran {
        Ok(()) => {
            let q = s.seqs.get_mut(&key).expect("inserted above");
            q.initialized = true;
            q.next_position = n;
            true
        }
        Err(e) => {
            let _ = c.sync();
            decline("embryo adopt", &e);
            s.seqs.remove(&key);
            false
        }
    }
}

/// Copy sequence `kv_id` of `model` as it stands into its head `slot`, on
/// the device: a later request with the same beginning starts from it
/// ([`restore_embryo_graph_head`]). False = nothing kept.
pub fn keep_embryo_graph_head(model: &Arc<crate::gpu::EmbryoGraphModel>, kv_id: u64, slot: u8) -> bool {
    let Some(c) = ctx() else { return false };
    if c.current().is_err() {
        return false;
    }
    let _st = c.st.lock().unwrap();
    let mut g = STATE.lock().unwrap();
    let Some(s) = g.as_mut() else { return false };
    let key = (model.id, kv_id);
    let Some((sb, kb)) = s.seqs.get(&key).filter(|q| q.initialized).map(|q| (q.state.bytes, q.kv.bytes)) else {
        s.heads.remove(&(key.0, key.1, slot));
        return false;
    };
    let at = (key.0, key.1, slot);
    if !s.heads.get(&at).is_some_and(|h| h.state.bytes == sb && h.kv.bytes == kb) {
        s.heads.remove(&at);
        let (Ok(state), Ok(kv)) = (Buf::direct(sb), Buf::direct(kb)) else { return false };
        s.heads.insert(at, HeadCopy { state, kv, n: 0 });
    }
    let q = &s.seqs[&key];
    let h = s.heads.get_mut(&at).expect("made above");
    let ok = unsafe {
        cs::cuMemcpyDtoDAsync_v2(h.state.ptr, q.state.ptr, sb, c.stream).result().is_ok()
            && cs::cuMemcpyDtoDAsync_v2(h.kv.ptr, q.kv.ptr, kb, c.stream).result().is_ok()
    };
    h.n = q.next_position;
    if !ok {
        s.heads.remove(&at);
    }
    ok
}

/// Start sequence `kv_id` of `model` from its head `slot` (a device copy):
/// it then stands at the head's end, whose position comes back. None = it
/// has none (nothing is touched).
pub fn restore_embryo_graph_head(model: &Arc<crate::gpu::EmbryoGraphModel>, kv_id: u64, slot: u8) -> Option<usize> {
    let c = ctx()?;
    c.current().ok()?;
    let _st = c.st.lock().unwrap();
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(EwState::default);
    if !s.heads.contains_key(&(model.id, kv_id, slot)) {
        return None;
    }
    ensure_seq(c, s, model, kv_id).ok()?;
    let h = &s.heads[&(model.id, kv_id, slot)];
    let q = s.seqs.get_mut(&(model.id, kv_id)).expect("made by ensure_seq");
    if q.state.bytes != h.state.bytes || q.kv.bytes != h.kv.bytes {
        return None;
    }
    let ok = unsafe {
        cs::cuMemcpyDtoDAsync_v2(q.state.ptr, h.state.ptr, h.state.bytes, c.stream).result().is_ok()
            && cs::cuMemcpyDtoDAsync_v2(q.kv.ptr, h.kv.ptr, h.kv.bytes, c.stream).result().is_ok()
    };
    if !ok {
        q.initialized = false;
        q.next_position = 0;
        return None;
    }
    q.initialized = true;
    q.next_position = h.n;
    Some(h.n)
}

/// Free every head of sequence `kv_id` (its pipeline is gone).
pub fn drop_embryo_graph_heads(kv_id: u64) {
    let held = |s: &EwState| s.heads.keys().any(|(_, id, _)| *id == kv_id);
    if !STATE.lock().is_ok_and(|g| g.as_ref().is_some_and(held)) {
        return;
    }
    let Some(c) = ctx().filter(|c| c.current().is_ok()) else { return };
    let Ok(_st) = c.st.lock() else { return };
    if let Ok(mut g) = STATE.lock()
        && let Some(s) = g.as_mut()
    {
        let _ = c.sync();
        s.heads.retain(|(_, id, _), _| *id != kv_id);
    }
}

pub fn embryo_device_state_bytes(kv_id: u64) -> Option<(u64, u64)> {
    let g = STATE.lock().ok()?;
    let s = g.as_ref()?;
    s.seqs.iter().find(|((_, id), _)| *id == kv_id).map(|(_, q)| (q.state.bytes as u64, q.kv.bytes as u64))
}

pub fn embryo_device_next_position(kv_id: u64) -> Option<usize> {
    let g = STATE.lock().ok()?;
    let s = g.as_ref()?;
    s.seqs
        .iter()
        .find(|((_, id), _)| *id == kv_id)
        .and_then(|(_, q)| q.initialized.then_some(q.next_position))
}

/// Free the device copy of a model no pipeline holds, with what hangs on it.
pub fn embryo_graph_model_drop(id: u64) {
    let held = |s: &EwState| s.models.contains_key(&id);
    if !STATE.lock().is_ok_and(|g| g.as_ref().is_some_and(held)) {
        return;
    }
    let Some(c) = ctx().filter(|c| c.current().is_ok()) else { return };
    let Ok(_st) = c.st.lock() else { return };
    if let Ok(mut g) = STATE.lock()
        && let Some(s) = g.as_mut()
    {
        let _ = c.sync();
        s.seqs.retain(|(m, _), _| *m != id);
        s.heads.retain(|(m, ..), _| *m != id);
        s.parked.take_if(|(_, m, _)| *m == id);
        s.models.remove(&id);
    }
}

pub fn embryo_graph_reset(kv_id: u64) {
    let Some(c) = ctx() else { return };
    if c.current().is_err() {
        return;
    }
    let _st = c.st.lock().unwrap();
    if let Ok(mut g) = STATE.lock() {
        if let Some(s) = g.as_mut() {
            let _ = c.sync();
            s.seqs.retain(|(_, id), _| *id != kv_id);
        }
    }
}
