//! The image-DiT block's projections over q8_2f, q8_row and f16 weights on wgpu (Vulkan, DX12, Metal): the codecs
//! of Ideogram 4.6's files, which the q4 tile GEMM of `dit_block_seg` cannot read.
//!
//! On matrix units the projections run through Z-Image's tiled GEMM (`zi_mm`, 128×128×32 on NVIDIA's 16×16
//! fragments, 64×64×32 on Apple's 8×8): an f16 weight is its own plane, a q8 weight is unpacked into a scratch
//! f16 plane right before its product, and the f32 activations are scaled by their max (reduced on the card)
//! and rounded to f16 as they are staged. Its output rows are written a whole tile at a time, so the caller pads
//! the output panels to [`PAD`] rows. Attention runs through the 256-wide flash kernel of the prompt graph
//! (`pf_flash`, 16×16 fragments only), built without its causal mask. `CMF_DIT_ZIMM=0` takes the parent's
//! 64-row tensor-core kernels instead (`q82_mm_coop_s`, `q4tp_mm_coop_f16`: a third of the rate). Elsewhere, one 64×64-tiled f32 GEMM, laid out like `q8_mul_mm`: `y[k][rows] = xs[k][cols] · Wᵀ`. An
//! int8 row is scaled by its row scale at the store, and q8_2f's column field is folded into the activations as
//! they are staged; an f16 row is unpacked as it is staged. `CMF_DIT_COOP=0` keeps that GEMM and the f32
//! attention everywhere.
//!
//! The weight goes through the parent's residency cache (`weight_buffer_l`), so the card keeps what fits its
//! budget; a weight it refuses is uploaded for the call (an f16 DiT larger than the card streams through), and
//! [`throttle`] waits for the card once a gigabyte of such uploads is in flight.

use super::{Ctx, MAX_WG, begin_pass, bind_buf, encode_act_absmax, encode_q4_tile_mm_full, layer_of_name, weight_buffer_l};
use std::sync::atomic::{AtomicU64, Ordering};
use cortiq_core::{CmfModel, TensorDtype};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

const DW_SRC: &str = r#"
struct P { cols4: u32, rows: u32, nb: u32, flags: u32 };
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> rs: array<f32>;
@group(0) @binding(3) var<storage, read> cf: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> pm: P;

var<workgroup> at: array<f32, 1024>;
var<workgroup> wt: array<f32, 1024>;

fn i8x4(v: u32) -> vec4<f32> {
    let s = i32(v);
    return vec4<f32>(f32((s << 24u) >> 24u), f32((s << 16u) >> 24u), f32((s << 8u) >> 24u), f32(s >> 24u));
}

fn put(m: u32, n: u32, v: f32, q8: bool) {
    if (m >= pm.nb || n >= pm.rows) { return; }
    var r = v;
    if (q8) { r = v * rs[n]; }
    y[m * pm.rows + n] = r;
}

// flags: bit 0 = scale the activations by the column field (q8_2f).
fn mm(wid: vec3<u32>, lid: vec3<u32>, q8: bool) {
    let cols = pm.cols4 * 4u;
    let m0 = wid.y * 64u;
    let n0 = wid.x * 64u;
    let tid = lid.y * 16u + lid.x;
    let col = (pm.flags & 1u) != 0u;
    // Sixteen named scalars, not an array (a private array spills).
    var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0;
    var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0;
    var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0;
    var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0;
    var k0 = 0u;
    loop {
        if (k0 >= cols) { break; }
        // 64 activation rows × 16 columns and 64 weight rows × 16 columns, four values a thread each
        let r = tid / 4u;
        let kk = k0 + (tid % 4u) * 4u;
        var xv = vec4<f32>(0.0);
        if (m0 + r < pm.nb && kk < cols) {
            let xi = (m0 + r) * cols + kk;
            xv = vec4<f32>(xs[xi], xs[xi + 1u], xs[xi + 2u], xs[xi + 3u]);
            if (col) { xv = xv * vec4<f32>(cf[kk], cf[kk + 1u], cf[kk + 2u], cf[kk + 3u]); }
        }
        var wv = vec4<f32>(0.0);
        if (n0 + r < pm.rows && kk < cols) {
            if (q8) {
                wv = i8x4(w[(n0 + r) * pm.cols4 + kk / 4u]);
            } else {
                let b = (n0 + r) * pm.cols4 * 2u + kk / 2u;
                let lo = unpack2x16float(w[b]);
                let hi = unpack2x16float(w[b + 1u]);
                wv = vec4<f32>(lo.x, lo.y, hi.x, hi.y);
            }
        }
        let d = r * 16u + (tid % 4u) * 4u;
        at[d] = xv.x; at[d + 1u] = xv.y; at[d + 2u] = xv.z; at[d + 3u] = xv.w;
        wt[d] = wv.x; wt[d + 1u] = wv.y; wt[d + 2u] = wv.z; wt[d + 3u] = wv.w;
        workgroupBarrier();
        let ab = lid.y * 64u;
        let wb = lid.x * 64u;
        for (var k = 0u; k < 16u; k = k + 1u) {
            let x0 = at[ab + k]; let x1 = at[ab + 16u + k]; let x2 = at[ab + 32u + k]; let x3 = at[ab + 48u + k];
            let y0 = wt[wb + k]; let y1 = wt[wb + 16u + k]; let y2 = wt[wb + 32u + k]; let y3 = wt[wb + 48u + k];
            a00 = a00 + x0 * y0; a01 = a01 + x0 * y1; a02 = a02 + x0 * y2; a03 = a03 + x0 * y3;
            a10 = a10 + x1 * y0; a11 = a11 + x1 * y1; a12 = a12 + x1 * y2; a13 = a13 + x1 * y3;
            a20 = a20 + x2 * y0; a21 = a21 + x2 * y1; a22 = a22 + x2 * y2; a23 = a23 + x2 * y3;
            a30 = a30 + x3 * y0; a31 = a31 + x3 * y1; a32 = a32 + x3 * y2; a33 = a33 + x3 * y3;
        }
        workgroupBarrier();
        k0 = k0 + 16u;
    }
    let mb = m0 + lid.y * 4u;
    let nb = n0 + lid.x * 4u;
    put(mb, nb, a00, q8); put(mb, nb + 1u, a01, q8); put(mb, nb + 2u, a02, q8); put(mb, nb + 3u, a03, q8);
    put(mb + 1u, nb, a10, q8); put(mb + 1u, nb + 1u, a11, q8); put(mb + 1u, nb + 2u, a12, q8); put(mb + 1u, nb + 3u, a13, q8);
    put(mb + 2u, nb, a20, q8); put(mb + 2u, nb + 1u, a21, q8); put(mb + 2u, nb + 2u, a22, q8); put(mb + 2u, nb + 3u, a23, q8);
    put(mb + 3u, nb, a30, q8); put(mb + 3u, nb + 1u, a31, q8); put(mb + 3u, nb + 2u, a32, q8); put(mb + 3u, nb + 3u, a33, q8);
}

@compute @workgroup_size(16, 16)
fn dw_q8(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    mm(wid, lid, true);
}

@compute @workgroup_size(16, 16)
fn dw_f16(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    mm(wid, lid, false);
}
"#;

/// The row scales and column field of the q8 weights, as f32 on the card (a few MB for a whole DiT), and the
/// pipelines, for the one model in use.
struct State {
    uid: usize,
    scales: HashMap<usize, (wgpu::Buffer, wgpu::Buffer, bool)>,
    q8: Option<wgpu::ComputePipeline>,
    f16: Option<wgpu::ComputePipeline>,
    none: Option<wgpu::Buffer>,
    dq: Option<wgpu::ComputePipeline>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Whether `idx` is a `[rows, cols]` weight this GEMM reads.
pub(super) fn reads(model: &CmfModel, idx: usize, rows: usize, cols: usize) -> bool {
    model.tensors.get(idx).is_some_and(|e| {
        matches!(e.dtype, TensorDtype::Q8_2f | TensorDtype::Q8Row | TensorDtype::F16)
            && e.shape == [rows, cols]
            && cols % 16 == 0
            && model.entry_bytes(e).len() >= rows * cols * if e.dtype == TensorDtype::F16 { 2 } else { 1 }
    })
}

fn storage(c: &Ctx, data: &[u8], label: &str) -> wgpu::Buffer {
    c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: data,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn f16s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|p| cortiq_core::quant::f16_to_f32(u16::from_le_bytes([p[0], p[1]]))).collect()
}

fn pipeline(c: &Ctx, entry: &str) -> Option<wgpu::ComputePipeline> {
    pipeline_src(c, DW_SRC, entry)
}

fn pipeline_src(c: &Ctx, src: &str, entry: &str) -> Option<wgpu::ComputePipeline> {
    let sc = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dit_w"),
        source: wgpu::ShaderSource::Wgsl(src.to_string().into()),
    });
    let p = c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(e) = pollster::block_on(sc.pop()) {
        eprintln!("dit_w: shader {entry} rejected: {e}");
        return None;
    }
    Some(p)
}

/// Output panels of [`encode`] are padded to a multiple of this many rows (the largest `zi_mm` M tile).
pub(super) const PAD: usize = 128;

/// q8 weight → f16 plane `[rows][cols]` (packed pairs), `q · row scale · column field`.
const DQ_SRC: &str = r#"
struct QP { rows: u32, cols: u32, col: u32, _p: u32 };
@group(0) @binding(0) var<storage, read> q: array<u32>;
@group(0) @binding(1) var<storage, read> qrs: array<f32>;
@group(0) @binding(2) var<storage, read> qcf: array<f32>;
@group(0) @binding(3) var<storage, read_write> plane: array<u32>;
@group(0) @binding(4) var<uniform> qp: QP;

@compute @workgroup_size(256)
fn dw_dq(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let words = qp.rows * qp.cols / 4u;
    for (var i = gid.x; i < words; i = i + nwg.x * 256u) {
        let s = i32(q[i]);
        let k = (i * 4u) % qp.cols;
        let r = qrs[(i * 4u) / qp.cols];
        var v = vec4<f32>(f32((s << 24u) >> 24u), f32((s << 16u) >> 24u), f32((s << 8u) >> 24u), f32(s >> 24u)) * r;
        if (qp.col != 0u) { v = v * vec4<f32>(qcf[k], qcf[k + 1u], qcf[k + 2u], qcf[k + 3u]); }
        plane[i * 2u] = pack2x16float(v.xy);
        plane[i * 2u + 1u] = pack2x16float(v.zw);
    }
}
"#;

/// The `zi_mm` variant for this device (f32 activations scaled on the card, f32 output), when the device has
/// matrix units and the shared trainer/Z-Image context is the one the block runs on.
fn zimm_cfg(c: &Ctx) -> Option<super::zimage::MmCfg> {
    use super::zimage::{Epi, MmCfg, default_cfg, tctx, train_cfg, zctx};
    if std::env::var("CMF_DIT_COOP").as_deref() == Ok("0") || std::env::var("CMF_DIT_ZIMM").as_deref() == Ok("0") {
        return None;
    }
    if !tctx().is_some_and(|t| std::ptr::eq(t, c)) {
        return None;
    }
    let base = if zctx().is_some() { default_cfg(Epi::F32) } else { train_cfg(Epi::F32) };
    let g = MmCfg { dscale: true, a32: true, ..base };
    (g.valid() && PAD % g.bm as usize == 0).then_some(g)
}

/// Bytes uploaded for single calls since the last [`throttle`] wait.
static STREAMED: AtomicU64 = AtomicU64::new(0);

/// Before a block is encoded: once a gigabyte of per-call weight uploads is in flight, wait for the card. Without
/// it the host runs ahead of a card that streams its weights, and the uploads pile up in VRAM and RAM (an f16 DiT
/// under an 11 GB cap peaked at 25 GB).
pub(super) fn throttle(c: &Ctx) {
    if STREAMED.load(Ordering::Relaxed) > 1 << 30 {
        let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
        STREAMED.store(0, Ordering::Relaxed);
    }
}

/// Whether the projections run on the matrix units.
pub(super) fn coop_on(c: &Ctx) -> bool {
    std::env::var("CMF_DIT_COOP").as_deref() != Ok("0")
        && c.q82_mm_coop_s.is_some()
        && c.q4tp_mm_coop_f16.is_some()
        && ((c.act_amax_part.is_some() && c.act_amax_fold.is_some()) || c.act_absmax.is_some())
}

/// The weight's bytes on the card: resident when the budget has room, else uploaded for this call.
fn weight(c: &Ctx, key: (usize, usize), bytes: &[u8], layer: u16) -> wgpu::Buffer {
    weight_buffer_l(c, key, bytes, layer).unwrap_or_else(|| {
        STREAMED.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        storage(c, bytes, "dit_w stream")
    })
}

/// The tensor-core product for a q8_2f or f16 weight; `false` when it does not apply.
#[allow(clippy::too_many_arguments)]
fn encode_coop(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &wgpu::Buffer,
    y: &wgpu::Buffer,
    rows: usize,
    cols: usize,
    k: usize,
) -> bool {
    let e = &model.tensors[idx];
    if let Some(g) = zimm_cfg(c)
        && rows % g.bn as usize == 0
        && cols % g.bk as usize == 0
        && encode_zimm(c, enc, g, model, idx, xs, y, rows, cols, k)
    {
        return true;
    }
    if !coop_on(c) || cols % 32 != 0 || rows % 2 != 0 {
        return false;
    }
    let bytes = model.entry_bytes(e);
    let (pipe, payload) = match e.dtype {
        // the int8 body, the row scales and the column field, as the decode matvecs read them
        TensorDtype::Q8_2f => {
            let pipe = if std::env::var("CMF_DIT_Q82V2").as_deref() == Ok("1") {
                c.q82_mm_coop_v2_s.as_ref().or(c.q82_mm_coop_s.as_ref())
            } else {
                c.q82_mm_coop_s.as_ref()
            };
            (pipe, &bytes[..rows * cols + rows * 2 + cols * 2])
        }
        TensorDtype::F16 => {
            let pipe = if std::env::var("CMF_DIT_F16M128").as_deref() == Ok("1") {
                c.q4tp_mm_coop_f16_m128.as_ref().or(c.q4tp_mm_coop_f16.as_ref())
            } else {
                c.q4tp_mm_coop_f16.as_ref()
            };
            (pipe, &bytes[..rows * cols * 2])
        }
        _ => return false,
    };
    let Some(pipe) = pipe else { return false };
    if bytes.len() < payload.len() || payload.len() % 4 != 0 {
        return false;
    }
    let asc = c.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dit_w ascale"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    if !encode_act_absmax(c, enc, xs, k * cols, &asc) {
        return false;
    }
    let w = weight(c, (model.uid() as usize, idx), payload, layer_of_name(&e.name));
    encode_q4_tile_mm_full(c, enc, pipe, &w, xs, y, rows, cols, k, 0.0, Some(&asc));
    true
}

/// The `zi_mm` product (see the module doc); `y` must hold `k` rounded up to [`PAD`] rows.
#[allow(clippy::too_many_arguments)]
fn encode_zimm(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    g: super::zimage::MmCfg,
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &wgpu::Buffer,
    y: &wgpu::Buffer,
    rows: usize,
    cols: usize,
    k: usize,
) -> bool {
    let e = &model.tensors[idx];
    let bytes = model.entry_bytes(e);
    let uid = model.uid() as usize;
    let Some(mm) = super::zimage::mm_pipe(c, g) else { return false };
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::info!("dit_w: projections on zi_mm {}x{}x{}, {}x{} fragments", g.bm, g.bn, g.bk, g.frag, g.frag));
    let plane = match e.dtype {
        TensorDtype::F16 => weight(c, (uid, idx), &bytes[..rows * cols * 2], layer_of_name(&e.name)),
        TensorDtype::Q8_2f | TensorDtype::Q8Row => {
            let col = e.dtype == TensorDtype::Q8_2f;
            let mut gs = STATE.lock().unwrap();
            if gs.as_ref().is_none_or(|s| s.uid != uid) {
                *gs = Some(State { uid, scales: HashMap::new(), q8: None, f16: None, none: None, dq: None });
            }
            let st = gs.as_mut().unwrap();
            if st.dq.is_none() {
                st.dq = pipeline_src(c, DQ_SRC, "dw_dq");
            }
            let Some(dq) = st.dq.clone() else { return false };
            let (rs, cf, _) = st
                .scales
                .entry(idx)
                .or_insert_with(|| scales(c, bytes, rows, cols, col))
                .clone();
            drop(gs);
            let w = weight(c, (uid, idx), &bytes[..rows * cols], layer_of_name(&e.name));
            let plane = pooled(c, "dit_w plane", (rows * cols * 2) as u64);
            let u = c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dw_dq p"),
                contents: bytemuck::cast_slice(&[rows as u32, cols as u32, col as u32, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bind = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dw_dq"),
                layout: &dq.get_bind_group_layout(0),
                entries: &[bind_buf(0, &w), bind_buf(1, &rs), bind_buf(2, &cf), bind_buf(3, &plane), bind_buf(4, &u)],
            });
            let mut pass = begin_pass(enc);
            pass.set_pipeline(&dq);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(((rows * cols / 4) as u32).div_ceil(256).min(16384), 1, 1);
            plane
        }
        _ => return false,
    };
    let asc = c.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dit_w ascale"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    if !encode_act_absmax(c, enc, xs, k * cols, &asc) {
        return false;
    }
    let a = super::zimage::MmArgs {
        m: k as u32,
        n: rows as u32,
        k: cols as u32,
        ldo: rows as u32,
        ocol: 0,
        arow: 0,
        oscale: 1.0,
        conv: [0; 3],
    };
    let u = super::zimage::mm_uniform(c, &a);
    let bind = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dit_w zi_mm"),
        layout: &mm.get_bind_group_layout(0),
        entries: &[bind_buf(0, &plane), bind_buf(1, xs), bind_buf(2, y), bind_buf(3, &u), bind_buf(4, &asc)],
    });
    let mut pass = begin_pass(enc);
    pass.set_pipeline(&mm);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups(rows as u32 / g.bn, (k as u32).div_ceil(g.bm), 1);
    true
}

/// The f32 row scales and column field of a q8 weight (`[1.0]` without a column field).
fn scales(c: &Ctx, bytes: &[u8], rows: usize, cols: usize, col: bool) -> (wgpu::Buffer, wgpu::Buffer, bool) {
    let rs = f16s(&bytes[rows * cols..rows * cols + rows * 2]);
    let cf = if col { f16s(&bytes[rows * cols + rows * 2..rows * cols + rows * 2 + cols * 2]) } else { vec![1.0] };
    (storage(c, bytemuck::cast_slice(&rs), "dit_w rs"), storage(c, bytemuck::cast_slice(&cf), "dit_w cf"), col)
}

/// Encode `y[k][rows] = xs[k][cols] · Wᵀ` for weight `idx` into `enc`. `false`: nothing was encoded (a codec or
/// shape [`reads`] refuses, or a pipeline that did not compile).
#[allow(clippy::too_many_arguments)]
pub(super) fn encode(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &wgpu::Buffer,
    y: &wgpu::Buffer,
    rows: usize,
    cols: usize,
    k: usize,
) -> bool {
    if !reads(model, idx, rows, cols) {
        return false;
    }
    if encode_coop(c, enc, model, idx, xs, y, rows, cols, k) {
        return true;
    }
    let e = &model.tensors[idx];
    let bytes = model.entry_bytes(e);
    let q8 = e.dtype != TensorDtype::F16;
    let body = &bytes[..rows * cols * if q8 { 1 } else { 2 }];
    let uid = model.uid() as usize;
    let mut g = STATE.lock().unwrap();
    if g.as_ref().is_none_or(|s| s.uid != uid) {
        *g = Some(State { uid, scales: HashMap::new(), q8: None, f16: None, none: None, dq: None });
    }
    let s = g.as_mut().unwrap();
    let pipe = if q8 { &mut s.q8 } else { &mut s.f16 };
    if pipe.is_none() {
        *pipe = pipeline(c, if q8 { "dw_q8" } else { "dw_f16" });
    }
    let Some(pipe) = pipe.clone() else { return false };
    let none = s.none.get_or_insert_with(|| storage(c, &[0u8; 16], "dit_w none")).clone();
    let (rs, cf, col) = if q8 {
        s.scales
            .entry(idx)
            .or_insert_with(|| scales(c, bytes, rows, cols, e.dtype == TensorDtype::Q8_2f))
            .clone()
    } else {
        (none.clone(), none.clone(), false)
    };
    drop(g);
    // resident when the budget has room, else uploaded for this call
    let w = weight(c, (uid, idx), body, layer_of_name(&e.name));
    let u = c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dit_w p"),
        contents: bytemuck::cast_slice(&[(cols / 4) as u32, rows as u32, k as u32, col as u32]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let entries: Vec<wgpu::BindGroupEntry> = [&w, xs, &rs, &cf, y, &u]
        .into_iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
        .collect();
    let bind = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dit_w"),
        layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut pass = begin_pass(enc);
    pass.set_pipeline(&pipe);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups((rows as u32).div_ceil(64).min(MAX_WG), (k as u32).div_ceil(64), 1);
    true
}

/// Drop the scales and pipelines (the weight bodies belong to the parent's residency cache).
#[allow(dead_code)]
pub(crate) fn release() {
    *STATE.lock().unwrap() = None;
}

/// f32 rows `[g][n][256]` → f16 pairs `[g][rows][256]`, rows past `n` zero (the flash kernel's operands).
const H16_SRC: &str = r#"
struct HP { n: u32, rows: u32, groups: u32, _p: u32 };
@group(0) @binding(0) var<storage, read> hs: array<f32>;
@group(0) @binding(1) var<storage, read_write> hd: array<u32>;
@group(0) @binding(2) var<uniform> hp: HP;

@compute @workgroup_size(256)
fn dw_h16(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let total = hp.groups * hp.rows * 128u;
    for (var i = gid.x; i < total; i = i + nwg.x * 256u) {
        let g = i / (hp.rows * 128u);
        let rem = i % (hp.rows * 128u);
        let r = rem / 128u;
        let c2 = rem % 128u;
        var v = vec2<f32>(0.0);
        if (r < hp.n) {
            let b = (g * hp.n + r) * 256u + c2 * 2u;
            v = vec2<f32>(hs[b], hs[b + 1u]);
        }
        hd[i] = pack2x16float(v);
    }
}
"#;

struct Flash {
    attn: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
    h16: wgpu::ComputePipeline,
}

static FLASH: std::sync::OnceLock<Option<Flash>> = std::sync::OnceLock::new();

/// The prompt graph's 256-wide flash kernel without its causal mask: every query reads keys `0..pos0` (the
/// caller passes the key count as `pos0`). `None` without 16×16 matrix units, or when a source edit no longer
/// matches (the kernel changed: the f32 attention stays).
fn flash(c: &Ctx) -> Option<&'static Flash> {
    FLASH
        .get_or_init(|| {
            if std::env::var("CMF_DIT_COOP").as_deref() == Ok("0") || std::env::var("CMF_DIT_FLASH").as_deref() == Ok("0") {
                return None;
            }
            super::zimage::zctx()?;
            let Some(src) = flash_src() else {
                tracing::warn!("dit_w: the flash source changed; the DiT keeps the f32 attention");
                return None;
            };
            let lim = c.device.limits().max_compute_workgroup_storage_size;
            if lim < 49152 {
                return None;
            }
            let sc = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("dit_w flash"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let attn = c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("dit_w flash"),
                layout: None,
                module: &module,
                entry_point: Some("pf_flash"),
                compilation_options: super::pco(),
                cache: c.pipeline_cache.as_ref(),
            });
            let hm = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("dit_w h16"),
                source: wgpu::ShaderSource::Wgsl(H16_SRC.into()),
            });
            let h16 = c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("dw_h16"),
                layout: None,
                module: &hm,
                entry_point: Some("dw_h16"),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(e) = pollster::block_on(sc.pop()) {
                tracing::warn!("dit_w: flash rejected ({e}); the DiT keeps the f32 attention");
                return None;
            }
            let l = attn.get_bind_group_layout(0);
            Some(Flash { attn: (attn, l), h16 })
        })
        .as_ref()
}

/// `pf_flash::src32` with its causal mask taken out: the key loop ends at `pos0`, and a key is live below it.
fn flash_src() -> Option<String> {
    let src = super::pf_flash::src32();
    let (kend, mask) = ("  let kend = p.pos0 + tlast + 1u;\n", " <= qpos && live)");
    (src.matches(kend).count() == 1 && src.matches(mask).count() == 8)
        .then(|| src.replace(kend, "  let kend = p.pos0;\n").replace(mask, " < kend && live)"))
}

/// Whether [`attn_flash`] runs for a block of `nh` heads of 256, as many K/V heads, one sequence.
pub(super) fn flash_on(c: &Ctx, nh: usize, nkv: usize, hd: usize, segs: usize) -> bool {
    nh == nkv && hd == 256 && segs == 1 && flash(c).is_some()
}

fn pooled(c: &Ctx, label: &'static str, bytes: u64) -> wgpu::Buffer {
    let mut pool = c.dit_pool.lock().unwrap();
    if let Some((b, have)) = pool.get(label)
        && *have >= bytes
    {
        return b.clone();
    }
    let b = c.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    pool.insert(label, (b.clone(), bytes.max(16)));
    b
}

/// Bidirectional attention of one sequence on the matrix units: `qhm`, `khm`, `vhm` are the head-major f32
/// panels `[nh][n][256]` (q/k normed and rotated), `attn` the token-major output `[n][nh·256]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn attn_flash(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    qhm: &wgpu::Buffer,
    khm: &wgpu::Buffer,
    vhm: &wgpu::Buffer,
    attn: &wgpu::Buffer,
    n: usize,
    nh: usize,
    scale: f32,
) -> bool {
    let Some(f) = flash(c) else { return false };
    let kpad = n.next_multiple_of(64);
    let q16 = pooled(c, "dit_w q16", (nh * kpad * 512) as u64);
    let k16 = pooled(c, "dit_w k16", (nh * n * 512) as u64);
    let v16 = pooled(c, "dit_w v16", (nh * n * 512) as u64);
    for (src, dst, rows) in [(qhm, &q16, kpad), (khm, &k16, n), (vhm, &v16, n)] {
        let u = c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dw_h16 p"),
            contents: bytemuck::cast_slice(&[n as u32, rows as u32, nh as u32, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dw_h16"),
            layout: &f.h16.get_bind_group_layout(0),
            entries: &[bind_buf(0, src), bind_buf(1, dst), bind_buf(2, &u)],
        });
        let mut pass = begin_pass(enc);
        pass.set_pipeline(&f.h16);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(((nh * rows * 128) as u32).div_ceil(256).min(8192), 1, 1);
    }
    // nh, hpk, cap, pos0 (= the key count, see `flash`), k, kpad, scale·log2 e, nkv
    let u = c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dit_w flash p"),
        contents: bytemuck::cast_slice(&[
            nh as u32,
            1,
            n as u32,
            n as u32,
            n as u32,
            kpad as u32,
            (scale * std::f32::consts::LOG2_E).to_bits(),
            nh as u32,
        ]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bind = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dit_w flash"),
        layout: &f.attn.1,
        entries: &[bind_buf(0, &q16), bind_buf(1, &k16), bind_buf(2, &v16), bind_buf(3, attn), bind_buf(4, &u)],
    });
    let mut pass = begin_pass(enc);
    pass.set_pipeline(&f.attn.0);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups(kpad.div_ceil(64) as u32, nh as u32, 1);
    true
}

#[cfg(test)]
mod tests {
    #[test]
    fn sources_validate() {
        let flash = super::flash_src().expect("pf_flash changed: the bidirectional edit no longer applies");
        assert!(!flash.contains("<= qpos"));
        for s in [flash, super::DW_SRC.to_string(), super::H16_SRC.to_string(), super::DQ_SRC.to_string()] {
            let module = wgpu::naga::front::wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{e}"));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{e:?}"));
        }
    }
}
