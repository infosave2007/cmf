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
}

#[derive(Default)]
struct EwState {
    f: [Option<Result<EwFuncs, String>>; 2],
    models: HashMap<u64, DevModel>,
    seqs: HashMap<(u64, u64), DevSeq>,
    chunk: Option<ChunkBufs>,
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
    let ran = unsafe { run(c, s, f, model, kv_id, rows, n, position, logits) };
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
) -> Res<()> {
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
            head: Buf::from_slice(&model.lm_head_packed)?,
            clusters: Buf::from_slice(&model.clusters)?,
            final_norm: Buf::from_slice(&model.final_norm)?,
            mats: Buf::from_slice(&model.mats)?,
        };
        s.models.insert(model.id, dm);
    }
    let dm = &s.models[&model.id];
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
    let q = s.seqs.get_mut(&key).expect("inserted above");
    if !q.initialized || position == 0 {
        unsafe {
            cu::memset_d8_async(q.state.ptr, 0, q.state.bytes, c.stream).map_err(derr)?;
            cu::memset_d8_async(q.kv.ptr, 0, q.kv.bytes, c.stream).map_err(derr)?;
        }
    }
    static GATE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let gate = *GATE.get_or_init(|| {
        std::env::var("CMF_EMBRYO_HEAD_GATE").ok().and_then(|v| v.parse().ok()).unwrap_or(-9.21)
    });
    let hidden = model.hidden;
    let eps = f32::from_bits(model.meta.get(19).copied().unwrap_or(0));
    let flags = model.norm_gemma as u32;
    if n > 1 && chunk_fits(model) {
        let mut done = 0;
        while done < n {
            let k = (n - done).min(CHUNK_POS);
            unsafe {
                run_chunk(c, &f, dm, q, &mut s.chunk, model, &rows[done * hidden..(done + k) * hidden], k, position + done, eps, flags, gate)?;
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
) -> Res<()> {
    if bufs.is_none() {
        let b = ChunkBufs {
            scratch: Buf::direct(CHUNK_POS * STRIDE * 4)?,
            hidden: Buf::direct(CHUNK_POS * model.hidden * 4 + 64)?,
            x_f16: Buf::direct(CHUNK_POS * 2048 * 2)?,
            y_f32: Buf::direct(CHUNK_POS * 2048 * 4)?,
            y2_f32: Buf::direct(CHUNK_POS * 2048 * 4)?,
            y3_f32: Buf::direct(CHUNK_POS * 2048 * 4)?,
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
    let mat_ptr = |off_vals: u32| -> u64 { dm.mats.ptr + (off_vals as u64) * 2 };

    unsafe { cu::memcpy_htod_async(b.hidden.ptr, &rows[..k * hidden], c.stream).map_err(derr)? };
    for li in 0..model.layers {
        let r = crate::gpu::EMBRYO_META_HEADER + li * 64;
        let kind = model.meta[r];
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
                go(f.gdn_step_n, (nv as u32, 1, 1), 128, params(0))?;
                pack_f16(S_GDN_O_PLANE, vd, z)?;
                unsafe {
                    c.gemm(true, false, hidden, k, vd, 1.0, mat_ptr(model.meta[r + 29]), vd, b.x_f16.ptr, vd, 0.0, b.y_f32.ptr, hidden, Gemm::Half)?;
                }
                scatter(b.y_f32.ptr, S_PARTS_PLANE, hidden, z, 0)?;
            } else {
                go(f.gdn_proj_b, (gw8(cdim + nv * dv + nv), 1, z), 256, params(0))?;
                go(f.gdn_conv, (g32(cdim), 1, 1), 32, params(0))?;
                go(f.gdn_step_n, (nv as u32, 1, 1), 128, params(0))?;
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
            if moe {
                go(f.ffn_up_exp, (gw8(inter), 1, z), 256, params(0))?;
                go(f.ffn_down_exp_add, (gw8(hidden), 1, z), 256, params(0))?;
            }
        } else {
            go(f.ffn_up, (gw8(inter * if moe { 2 } else { 1 }), 1, z), 256, params(0))?;
            go(f.ffn_down, (gw8(hidden), 1, z), 256, params(0))?;
        }
        if li + 1 == model.layers {
            go(f.final_norm, (1, 1, 1), 256, params(k - 1))?;
            go(f.head, (model.cluster_count as u32, 1, 1), 256, params(k - 1))?;
        }
    }
    Ok(())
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
