//! SeedVR2 (NaDiT and the 3-D VAE) on wgpu/Vulkan as resident device programs.
//!
//! Two entry points, both reached through `crate::gpu::sv_*`:
//! - `dit`: the transformer stack, the video and text residual streams over
//!   one block after another. Norm + AdaSingle modulation into an f16 panel,
//!   the projections as the f16 tensor-core GEMM (`zi_mm`), q/k head norm and
//!   the 3-D rotation folded into the window gather, one flash attention per
//!   window segment (`cu_seqlens`: the video window then every text row), the
//!   output gather with the text pooled by its mean over the windows, the
//!   gated residual, GELU or SwiGLU, and the gated MLP residual.
//! - `vae`: one half of the autoencoder over an activation `[c][h][w]`.
//!   Activations are NHWC (f16 where a convolution reads them, f32 between
//!   the stages); a 3x3 convolution is `zi_mm`'s implicit-GEMM mode 1 (zero
//!   padding), a downsampler mode 7 (stride 2, one zero row and column on the
//!   far side), a 1x1 a plain GEMM; GroupNorm and the cast/combine kernels
//!   are the Z-Image VAE decoder's; the mid-block attention is QK^T ->
//!   softmax -> P*V over query chunks; an upsampler is a 1x1 to four times
//!   the channels, the 2x pixel shuffle and the collapsed 3x3.
//!
//! The host keeps its own path and stays the reference: any refusal here
//! (`false` / `None`) falls back to it. On both releases the matrices'
//! columns are multiples of 32 and their rows of 128 (3072/12288 and
//! 2560/10240), so a weight plane is the container's own f16 bytes; a shape
//! that does not line up is padded when the plane is uploaded, and one that
//! a tile cannot take declines the stack. `CMF_SEEDVR2_WGPU=0` keeps the
//! host path.

use crate::gpu::{SvDitJob, SvMat, SvPlan, SvStream, SvVaeOp};
use crate::seedvr2_plan::{plan, SvAttn, SvConv, SvNorm, SvProgram, SvStep, SvWork};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::zimage::{self as zi, Call, Class, Epi, MmArgs, MmCall, MmCfg, ZCalls};
use super::Ctx;

type Res<T> = Result<T, String>;

/// The largest seed of every block's tiles: both releases keep their
/// f16 activations well inside the range (the reference's qkv peaks at 152,
/// the residual streams at 50), so no power-of-two guards are applied.
const NORM_EPS: f32 = 1e-5;
const GN_EPS: f32 = 1e-6;
const GN_ROWS: usize = 1024;
const GROUPS: usize = 32;

fn enabled() -> bool {
    std::env::var("CMF_SEEDVR2_WGPU").as_deref() != Ok("0")
}

fn err<T>(what: &str) -> Res<T> {
    Err(what.to_string())
}

fn grid1(n: usize) -> (u32, u32, u32) {
    let wgs = (n as u32).div_ceil(256).max(1);
    (wgs.min(65535), wgs.div_ceil(65535), 1)
}

fn mp_of(m: usize) -> usize {
    m.next_multiple_of(128)
}

// ════════════════════════════════════════════════════════════════════
// The weight cache: f16 planes by the caller's key, f32 vectors by the
// address of the host slice they were made from. One model at a time (a
// new container drops the old set), released by `gpu::sv_release`.
// ════════════════════════════════════════════════════════════════════

struct SvState {
    model: usize,
    /// The transformer's planes, everyone's vectors, the autoencoder's
    /// convolutions, and what each kind takes.
    mats: HashMap<usize, Arc<wgpu::Buffer>>,
    vecs: HashMap<(u64, usize), Arc<wgpu::Buffer>>,
    convs: HashMap<(u64, usize), Arc<VConvEnt>>,
    mbytes: u64,
    vbytes: u64,
    cbytes: u64,
    /// Weight bytes written but not yet submitted: `queue.write_buffer` keeps
    /// its staging copy until the next submit, and a 7B stack uploads 15 GiB
    /// inside one recording.
    staged: u64,
}

impl SvState {
    fn new(model: usize) -> Self {
        SvState { model, mats: HashMap::new(), vecs: HashMap::new(), convs: HashMap::new(), mbytes: 0, vbytes: 0, cbytes: 0, staged: 0 }
    }

    /// Submit an empty command buffer once enough weight bytes are staged, so
    /// the copies run and the staging memory is released.
    fn flush_staged(&mut self, c: &Ctx) {
        if self.staged >= (256 << 20) {
            let enc = c.device.create_command_encoder(&Default::default());
            c.queue.submit(Some(enc.finish()));
            zi::wait(c);
            self.staged = 0;
        }
    }
}

static SV: Mutex<Option<SvState>> = Mutex::new(None);

pub(crate) fn release() {
    *SV.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// What `run` gives, or `None` and a word on why the host takes over. After a
/// failure nothing stays on the card: a plane whose memory was refused, or
/// that nothing was written to, reads as zeros and would pass for a weight in
/// the next picture. A card the driver has taken away panics inside wgpu's
/// wait, which no caller of ours sees otherwise.
fn guarded<T>(c: &Ctx, run: impl FnOnce() -> Result<T, String>) -> Option<T> {
    if crate::gpu::device_lost() {
        return None;
    }
    let e = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(Ok(v)) => return Some(v),
        Ok(Err(e)) => {
            release();
            let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
            e
        }
        Err(_) => {
            crate::gpu::mark_lost("a SeedVR2 program did not come back");
            release();
            "the card was lost".into()
        }
    };
    eprintln!("seedvr2 wgpu: {e}");
    None
}

/// Which weights a program is about to read.
#[derive(Clone, Copy, PartialEq)]
enum Kept {
    /// The transformer's planes.
    Mats,
    /// The autoencoder's convolutions.
    Convs,
}

/// `need` more bytes beside the weights on the card, under its budget. The
/// other half's go when they are in the way: a picture runs the halves one
/// after another, and an upload costs less than the host's path.
fn make_room(c: &Ctx, model: usize, need: u64, kept: Kept) -> Res<()> {
    let mut g = SV.lock().map_err(|_| "the weight cache lock")?;
    let mut held = 0;
    if g.as_ref().is_some_and(|st| st.model != model) {
        *g = None;
    }
    if let Some(st) = g.as_mut() {
        held = st.mbytes + st.vbytes + st.cbytes;
        if held.saturating_add(need) > c.vram_budget {
            if kept == Kept::Mats {
                st.convs.clear();
                st.cbytes = 0;
            } else {
                st.mats.clear();
                st.mbytes = 0;
            }
            held = st.mbytes + st.vbytes + st.cbytes;
            drop(g);
            // a buffer's memory comes back once the queue has let go of it
            zi::wait(c);
        }
    }
    if held.saturating_add(need) > c.vram_budget {
        return Err(format!(
            "this size needs {} MB beside {} MB of weights, over the card's {} MB",
            need >> 20,
            held >> 20,
            c.vram_budget >> 20
        ));
    }
    Ok(())
}

/// Whether this backend has a SeedVR2 device path at all.
pub(crate) fn available() -> bool {
    enabled() && zi::zctx().is_some()
}

/// A weight matrix's plane on the card: rows padded to 128, columns to 32.
fn plane_bytes(m: &SvMat<'_>) -> u64 {
    (m.rows.next_multiple_of(128) * m.cols.next_multiple_of(32) * 2) as u64
}

/// A weight matrix as an f16 plane, the tensor cores' tile padding applied
/// when the container's own shape does not already line up.
fn mat_buf(c: &Ctx, model: usize, m: &SvMat<'_>) -> Res<Arc<wgpu::Buffer>> {
    {
        let mut g = SV.lock().map_err(|_| "the weight cache lock")?;
        if let Some(st) = g.as_mut() {
            if st.model != model {
                *g = None;
            } else if let Some(e) = st.mats.get(&m.idx) {
                return Ok(e.clone());
            }
        }
    }
    let (rows_p, cols_p) = (m.rows.next_multiple_of(128), m.cols.next_multiple_of(32));
    let bytes_p = plane_bytes(m);
    let whole = rows_p == m.rows && cols_p == m.cols;
    let half = if whole && m.decodes_on_card() { Default::default() } else { m.half()? };
    let buf = if half.is_empty() {
        let b = zi::sbuf(c, bytes_p, "sv_plane");
        zi::tensor_to_plane(c, m.model, m.idx, m.rows, m.cols, &b, &|p| 16 * p).ok_or("a weight matrix this backend does not decode")?;
        b
    } else if half.len() != m.rows * m.cols * 2 {
        return err("a weight matrix whose bytes do not match its shape");
    } else if whole {
        zi::sbuf_init(c, &half, "sv_plane")
    } else {
        let mut p = vec![0u16; rows_p * cols_p];
        for r in 0..m.rows {
            let src = &half[r * m.cols * 2..(r + 1) * m.cols * 2];
            let dst = &mut p[r * cols_p..r * cols_p + m.cols];
            for (i, v) in dst.iter_mut().enumerate() {
                *v = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
            }
        }
        zi::sbuf_init(c, bytemuck::cast_slice(&p), "sv_plane")
    };
    let buf = Arc::new(buf);
    let mut g = SV.lock().map_err(|_| "the weight cache lock")?;
    let st = g.get_or_insert_with(|| SvState::new(model));
    st.mbytes += bytes_p;
    st.mats.insert(m.idx, buf.clone());
    st.staged += bytes_p;
    st.flush_staged(c);
    Ok(buf)
}

/// A host f32 vector as a device buffer, kept by the slice's address and
/// length (the caller's weights outlive the call). `pad` extends it with
/// zeros to at least that many floats.
fn vec_buf(c: &Ctx, model: usize, v: &[f32], pad: usize) -> Res<Arc<wgpu::Buffer>> {
    let len = v.len().max(pad);
    if len == 0 {
        return err("an empty vector");
    }
    let key = ((v.as_ptr() as u64) ^ ((len as u64) << 40), v.len());
    {
        let mut g = SV.lock().map_err(|_| "the weight cache lock")?;
        if let Some(st) = g.as_mut() {
            if st.model != model {
                *g = None;
            } else if let Some(e) = st.vecs.get(&key) {
                return Ok(e.clone());
            }
        }
    }
    let mut data = vec![0f32; len];
    data[..v.len()].copy_from_slice(v);
    let buf = Arc::new(zi::sbuf_init(c, bytemuck::cast_slice(&data), "sv_vec"));
    let mut g = SV.lock().map_err(|_| "the weight cache lock")?;
    let st = g.get_or_insert_with(|| SvState::new(model));
    st.vbytes += (len * 4) as u64;
    st.vecs.insert(key, buf.clone());
    st.staged += (len * 4) as u64;
    st.flush_staged(c);
    Ok(buf)
}

/// A u32 index buffer of a plan (not cached: built once per call).
fn idx_buf(c: &Ctx, v: &[u32]) -> wgpu::Buffer {
    zi::sbuf_init(c, bytemuck::cast_slice(v), "sv_idx")
}

fn f32_buf(c: &Ctx, v: &[f32]) -> wgpu::Buffer {
    zi::sbuf_init(c, bytemuck::cast_slice(v), "sv_tab")
}

// ════════════════════════════════════════════════════════════════════
// The DiT kernels.
// ════════════════════════════════════════════════════════════════════

/// RMS norm of every `dim`-wide row of `x` into the f16 panel `outp`
/// (`[rows_p][dmp]`, the padding rows and columns zeroed), the learned
/// weight (flags 1) and the AdaSingle modulation `* scale + shift` (flags 2)
/// from `mods` at its offsets. One workgroup per row.
const NORM_SRC: &str = r#"
enable f16;
struct NP { rows: u32, dim: u32, dmp: u32, flags: u32, eps: f32, sc_off: u32, sh_off: u32, _c: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> mods: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<vec2<u32>>;
@group(0) @binding(4) var<uniform> p: NP;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn sv_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let row = wid.x + wid.y * 65535u;
  let w4 = p.dmp / 4u;
  let hw = (p.flags & 1u) != 0u;
  let hm = (p.flags & 2u) != 0u;
  if (row >= p.rows) {
    for (var j = t; j < w4; j = j + 256u) { outp[row * w4 + j] = vec2<u32>(0u, 0u); }
    return;
  }
  let base = row * p.dim;
  var ss = 0.0;
  for (var i = t; i < p.dim; i = i + 256u) { let v = x[base + i]; ss = ss + v * v; }
  red[t] = ss;
  workgroupBarrier();
  var st = 128u;
  loop {
    if (st == 0u) { break; }
    if (t < st) { red[t] = red[t] + red[t + st]; }
    workgroupBarrier();
    st = st >> 1u;
  }
  let inv = inverseSqrt(red[0] / f32(p.dim) + p.eps);
  for (var j = t; j < w4; j = j + 256u) {
    var o = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    let c0 = j * 4u;
    for (var u = 0u; u < 4u; u = u + 1u) {
      let c = c0 + u;
      if (c < p.dim) {
        var y = x[base + c] * inv;
        if (hw) { y = y * w[c]; }
        if (hm) { y = y * mods[p.sc_off + c] + mods[p.sh_off + c]; }
        o[u] = y;
      }
    }
    outp[row * w4 + j] = vec2<u32>(pack2x16float(vec2<f32>(o[0], o[1])), pack2x16float(vec2<f32>(o[2], o[3])));
  }
}
"#;

/// `q[i] += bias[col]` over `rows` f16 rows of `ld` columns: the stride is a
/// multiple of 4 halves and the bias vector shorter than it (zero past its
/// end).
const BIAS16_SRC: &str = r#"
struct BP { rows: u32, ld: u32, ncols: u32, _a: u32 };
@group(0) @binding(0) var<storage, read_write> q: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<uniform> p: BP;
@compute @workgroup_size(256)
fn sv_bias16(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let w4 = p.ld / 4u;
  let idx = gid.y * (nwg.x * 256u) + gid.x;
  if (idx >= p.rows * w4) { return; }
  let col = (idx % w4) * 4u;
  let v = q[idx];
  let a = unpack2x16float(v.x);
  let c = unpack2x16float(v.y);
  var o = array<f32, 4>(a.x, a.y, c.x, c.y);
  for (var u = 0u; u < 4u; u = u + 1u) {
    if (col + u < p.ncols) { o[u] = o[u] + b[col + u]; }
  }
  q[idx] = vec2<u32>(pack2x16float(vec2<f32>(o[0], o[1])), pack2x16float(vec2<f32>(o[2], o[3])));
}
"#;

/// The window gather of one stream's qkv panel: per (row pair, head), the
/// source row's q and k through the per-head RMS norm (weights `nq`/`nk`,
/// eps 1e-5) and the 3-D rotation at the source row's table row (when
/// `rope`), v copied; written at the destination row of the attention panel.
/// `src` holds the stream's rows `s0..s1` and `dst` the panel's `d0..d1`:
/// the rest is left to the other dispatches.
const QKG_SRC: &str = r#"
enable f16;
struct QP { dim: u32, dmp: u32, pairs: u32, rope: u32, rows: u32, s0: u32, s1: u32, d0: u32, d1: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read> src: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> mdst: array<u32>;
@group(0) @binding(2) var<storage, read> msrc: array<u32>;
@group(0) @binding(3) var<storage, read> cos: array<f32>;
@group(0) @binding(4) var<storage, read> sin: array<f32>;
@group(0) @binding(5) var<storage, read> nq: array<f32>;
@group(0) @binding(6) var<storage, read> nk: array<f32>;
@group(0) @binding(7) var<storage, read_write> dst: array<vec2<u32>>;
@group(0) @binding(8) var<uniform> p: QP;
var<workgroup> red: array<f32, 32>;

fn wsum(lane: u32) -> f32 {
  var st = 16u;
  loop {
    if (st == 0u) { break; }
    if (lane < st) { red[lane] = red[lane] + red[lane + st]; }
    workgroupBarrier();
    st = st >> 1u;
  }
  return red[0];
}

@compute @workgroup_size(32)
fn sv_qkg(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let h = wid.y;
  let row = wid.x + wid.z * 65535u;
  if (row >= p.rows) { return; }
  let to = mdst[row];
  let srow = msrc[row];
  if (srow < p.s0 || srow >= p.s1 || to < p.d0 || to >= p.d1) { return; }
  let drow = to - p.d0;
  let ldw = 3u * p.dmp / 4u;
  let dw = p.dim / 4u;
  let cw = h * 32u + lane;
  let sat = (srow - p.s0) * ldw + cw;
  let qv = src[sat];
  let kv = src[sat + dw];
  let vv = src[sat + 2u * dw];
  let qa = unpack2x16float(qv.x);
  let qb = unpack2x16float(qv.y);
  var q = array<f32, 4>(qa.x, qa.y, qb.x, qb.y);
  let ka = unpack2x16float(kv.x);
  let kb = unpack2x16float(kv.y);
  var k = array<f32, 4>(ka.x, ka.y, kb.x, kb.y);
  red[lane] = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
  workgroupBarrier();
  let iq = inverseSqrt(wsum(lane) / 128.0 + 1e-5);
  workgroupBarrier();
  red[lane] = k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3];
  workgroupBarrier();
  let ik = inverseSqrt(wsum(lane) / 128.0 + 1e-5);
  let hc = lane * 4u;
  for (var u = 0u; u < 4u; u = u + 1u) {
    q[u] = q[u] * iq * nq[hc + u];
    k[u] = k[u] * ik * nk[hc + u];
  }
  if (p.rope != 0u) {
    for (var pp = 0u; pp < 2u; pp = pp + 1u) {
      let jj = lane * 2u + pp;
      if (jj < p.pairs) {
        let c = cos[srow * p.pairs + jj];
        let s = sin[srow * p.pairs + jj];
        let i0 = pp * 2u;
        let q0 = q[i0];
        let q1 = q[i0 + 1u];
        q[i0] = q0 * c - q1 * s;
        q[i0 + 1u] = q0 * s + q1 * c;
        let k0 = k[i0];
        let k1 = k[i0 + 1u];
        k[i0] = k0 * c - k1 * s;
        k[i0 + 1u] = k0 * s + k1 * c;
      }
    }
  }
  dst[drow * ldw + cw] = vec2<u32>(pack2x16float(vec2<f32>(q[0], q[1])), pack2x16float(vec2<f32>(q[2], q[3])));
  dst[drow * ldw + dw + cw] = vec2<u32>(pack2x16float(vec2<f32>(k[0], k[1])), pack2x16float(vec2<f32>(k[2], k[3])));
  dst[drow * ldw + 2u * dw + cw] = vv;
}
"#;

/// The attention output back into a stream's pixel order: mode 0 takes the
/// video rows through the per-pixel map, mode 1 averages the text rows over
/// the windows; written f16 into the next GEMM's panel (`[rows][dmp]`, the
/// padding rows and columns zeroed).
const GATH_SRC: &str = r#"
enable f16;
struct GP { mode: u32, rows: u32, real: u32, dim: u32, dmp: u32, nwin: u32, invn: f32, ldatt: u32 };
@group(0) @binding(0) var<storage, read> att: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> map: array<u32>;
@group(0) @binding(2) var<storage, read> cu: array<u32>;
@group(0) @binding(3) var<storage, read> vl: array<u32>;
@group(0) @binding(4) var<storage, read_write> outp: array<vec2<u32>>;
@group(0) @binding(5) var<uniform> p: GP;
@compute @workgroup_size(256)
fn sv_gath(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let w4 = p.dmp / 4u;
  let idx = gid.y * (nwg.x * 256u) + gid.x;
  if (idx >= p.rows * w4) { return; }
  let row = idx / w4;
  let c0 = (idx % w4) * 4u;
  var v = vec4<f32>(0.0);
  if (row < p.real && c0 < p.dim) {
    if (p.mode == 0u) {
      let a = att[(map[row] * p.ldatt + c0) / 4u];
      v = vec4<f32>(unpack2x16float(a.x), unpack2x16float(a.y));
    } else {
      for (var w = 0u; w < p.nwin; w = w + 1u) {
        let a = att[((cu[w] + vl[w] + row) * p.ldatt + c0) / 4u];
        v = v + vec4<f32>(unpack2x16float(a.x), unpack2x16float(a.y)) * p.invn;
      }
    }
  }
  outp[idx] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}
"#;

/// The MLP's nonlinearity over the f16 hidden (`rows*cols` values, `cols` a
/// multiple of 4): mode 0 is GELU(tanh), mode 1 SwiGLU `silu(gate) * h`; the
/// bias of `proj_in` is added to `h` on the way.
const ACT_SRC: &str = r#"
struct AP { n: u32, cols: u32, mode: u32, hasb: u32, bcols: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read> h: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> g: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<vec2<u32>>;
@group(0) @binding(4) var<uniform> p: AP;
@compute @workgroup_size(256)
fn sv_act(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.y * (nwg.x * 256u) + gid.x;
  if (idx >= p.n / 4u) { return; }
  let col = (idx * 4u) % p.cols;
  let hv = h[idx];
  let ha = unpack2x16float(hv.x);
  let hb = unpack2x16float(hv.y);
  var o = array<f32, 4>(ha.x, ha.y, hb.x, hb.y);
  if (p.hasb != 0u) {
    for (var u = 0u; u < 4u; u = u + 1u) {
      if (col + u < p.bcols) { o[u] = o[u] + b[col + u]; }
    }
  }
  if (p.mode == 0u) {
    for (var u = 0u; u < 4u; u = u + 1u) {
      let x = o[u];
      o[u] = 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
    }
  } else {
    let gv = g[idx];
    let ga = unpack2x16float(gv.x);
    let gb = unpack2x16float(gv.y);
    let gg = array<f32, 4>(ga.x, ga.y, gb.x, gb.y);
    for (var u = 0u; u < 4u; u = u + 1u) {
      let z = gg[u];
      o[u] = o[u] * (z / (1.0 + exp(-z)));
    }
  }
  outp[idx] = vec2<u32>(pack2x16float(vec2<f32>(o[0], o[1])), pack2x16float(vec2<f32>(o[2], o[3])));
}
"#;

/// The gated residual: mode 0 `x += gate * (y + b)` (the gate from `mods` at
/// `goff`, optional), mode 1 `x = 2 x` (the 3B's last block's text stream).
const GRES_SRC: &str = r#"
struct RP { n: u32, dim: u32, ldy: u32, mode: u32, hasg: u32, hasb: u32, goff: u32, _a: u32 };
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> mods: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<uniform> p: RP;
@compute @workgroup_size(256)
fn sv_gres(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.y * (nwg.x * 256u) + gid.x;
  if (idx >= p.n / 4u) { return; }
  let e = idx * 4u;
  let col = e % p.dim;
  let row = e / p.dim;
  let yb = row * p.ldy + col;
  if (p.mode == 0u) {
    for (var u = 0u; u < 4u; u = u + 1u) {
      var t = y[yb + u];
      if (p.hasb != 0u) { t = t + b[col + u]; }
      if (p.hasg != 0u) { t = t * mods[p.goff + col + u]; }
      x[e + u] = x[e + u] + t;
    }
  } else {
    for (var u = 0u; u < 4u; u = u + 1u) { x[e + u] = 2.0 * x[e + u]; }
  }
}
"#;

/// A recorder of the program's dispatches (one submission per call).
struct Rec<'a> {
    c: &'a Ctx,
    calls: ZCalls,
    /// The products recorded and not yet submitted, in multiplications.
    work: u64,
}

/// What one submission holds at the most: a display's driver resets a card
/// that a single one keeps busy for seconds.
const SUBMIT: u64 = 1 << 40;

impl<'a> Rec<'a> {
    fn new(c: &'a Ctx) -> Self {
        Rec { c, calls: ZCalls::default(), work: 0 }
    }

    /// Hand the card what is recorded.
    fn submit(&mut self) {
        let calls = std::mem::take(&mut self.calls);
        self.work = 0;
        let mut enc = self.c.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            calls.record(&mut pass, None);
        }
        self.c.queue.submit(Some(enc.finish()));
    }

    /// The same once there is enough of it.
    fn split(&mut self) {
        if self.work >= SUBMIT {
            self.submit();
        }
    }

    fn k(&mut self, key: &str, src: &str, entry: &str, bufs: &[&wgpu::Buffer], grid: (u32, u32, u32)) -> Res<()> {
        let pipe = zi::pipeline(self.c, key, src, entry).ok_or("the kernel pipeline")?;
        let bg = zi::bg(self.c, &pipe, bufs);
        self.calls.push(Class::Io, Call { pipe, bg, grid });
        Ok(())
    }

    /// One product into `out` from byte `off` on, `len` bytes of it (0: whole).
    fn mm(&mut self, g: MmCfg, a: &MmArgs, plane: &wgpu::Buffer, act: &wgpu::Buffer, (out, off, len): (&wgpu::Buffer, u64, u64)) -> Res<()> {
        if !a.n.is_multiple_of(g.bn) || !a.k.is_multiple_of(g.bk) {
            return err("a product of this shape");
        }
        let grid = (a.n / g.bn, a.m.div_ceil(g.bm));
        if grid.0 > 65535 || grid.1 > 65535 {
            return err("a product over the dispatch limit");
        }
        let pipe = zi::mm_pipe(self.c, g).ok_or("a product's pipeline")?;
        let u = zi::mm_uniform(self.c, a);
        let bg = self.c.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sv_mm"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                super::bind_buf(0, plane),
                super::bind_buf(1, act),
                if len == 0 { super::bind_buf(2, out) } else { super::bind_buf_off(2, out, off, len) },
                super::bind_buf(3, &u),
            ],
        });
        self.split();
        self.work += a.m as u64 * a.n as u64 * a.k as u64;
        self.calls.push_mm(Class::Io, MmCall { pipe, bg, grid, mnk: [a.m, a.n, a.k], bits: false });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(&mut self, m: usize, n: usize, k: usize, ldo: usize, epi: Epi, plane: &wgpu::Buffer, act: &wgpu::Buffer, out: &wgpu::Buffer) -> Res<()> {
        let a = MmArgs { m: m as u32, n: n as u32, k: k as u32, ldo: ldo as u32, ocol: 0, arow: 0, oscale: 1.0, conv: [0; 3] };
        self.mm(zi::default_cfg(epi), &a, plane, act, (out, 0, 0))
    }

    /// `m` rows of a product, from row `from` of `act` into row `to` of `out`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_at(&mut self, m: usize, n: usize, k: usize, epi: Epi, plane: &wgpu::Buffer, (act, from): (&wgpu::Buffer, usize), (out, to): (&wgpu::Buffer, usize)) -> Res<()> {
        let row = (n * if matches!(epi, Epi::F16) { 2 } else { 4 }) as u64;
        let a = MmArgs { m: m as u32, n: n as u32, k: k as u32, ldo: n as u32, ocol: 0, arow: from as u32, oscale: 1.0, conv: [0; 3] };
        self.mm(zi::default_cfg(epi), &a, plane, act, (out, to as u64 * row, m as u64 * row))
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&mut self, mode: u32, m: usize, n: usize, k: usize, ldo: usize, conv: [u32; 3], plane: &wgpu::Buffer, act: &wgpu::Buffer, out: &wgpu::Buffer) -> Res<()> {
        let g = MmCfg { conv: mode, ..zi::default_cfg(Epi::F32) };
        let a = MmArgs { m: m as u32, n: n as u32, k: k as u32, ldo: ldo as u32, ocol: 0, arow: 0, oscale: 1.0, conv };
        self.mm(g, &a, plane, act, (out, 0, 0))
    }
}

// ════════════════════════════════════════════════════════════════════
// The transformer stack.
// ════════════════════════════════════════════════════════════════════

struct PlanDev {
    gv_dst: wgpu::Buffer,
    gv_src: wgpu::Buffer,
    gv_len: usize,
    gt_dst: wgpu::Buffer,
    gt_src: wgpu::Buffer,
    gt_len: usize,
    cos: wgpu::Buffer,
    sin: wgpu::Buffer,
    tcos: Option<(wgpu::Buffer, wgpu::Buffer)>,
    av_src: wgpu::Buffer,
    cu: wgpu::Buffer,
    vl: wgpu::Buffer,
    nwin: usize,
    /// Each window's first row and its rows, the text's included.
    wins: Vec<(usize, usize)>,
}

fn check_stream(s: &SvStream<'_>, dim: usize, ff: usize, swiglu: bool) -> Res<()> {
    let ck = |m: &SvMat<'_>, r: usize, co: usize, what: &str| -> Res<()> {
        if m.rows != r || m.cols != co {
            return err(what);
        }
        Ok(())
    };
    ck(&s.qkv, 3 * dim, dim, "a stream's qkv")?;
    ck(&s.out, dim, dim, "a stream's out")?;
    ck(&s.mlp_in, ff, dim, "a stream's mlp_in")?;
    ck(&s.mlp_out, dim, ff, "a stream's mlp_out")?;
    if let Some(g) = s.mlp_gate.as_ref() {
        ck(g, ff, dim, "a stream's mlp_gate")?;
    }
    if swiglu && s.mlp_gate.is_none() {
        return err("a SwiGLU stream without its gate");
    }
    if s.nq.len() < 128 || s.nk.len() < 128 {
        return err("a stream's head norms");
    }
    if s.out_b.len() != dim {
        return err("a stream's out bias");
    }
    if s.qkv_b.as_ref().is_some_and(|b| b.len() != 3 * dim) {
        return err("a stream's qkv bias");
    }
    if s.mlp_in_b.as_ref().is_some_and(|b| b.len() != ff) {
        return err("a stream's mlp_in bias");
    }
    if s.mlp_out_b.as_ref().is_some_and(|b| b.len() != dim) {
        return err("a stream's mlp_out bias");
    }
    for m in s.mods.iter() {
        if m.scale.len() != dim || m.shift.len() != dim || m.gate.len() != dim {
            return err("a stream's modulation");
        }
    }
    Ok(())
}

fn opt_vec(c: &Ctx, model: usize, b: Option<&[f32]>, pad: usize) -> Res<Option<Arc<wgpu::Buffer>>> {
    match b {
        None => Ok(None),
        Some(v) => Ok(Some(vec_buf(c, model, v, pad)?)),
    }
}

#[allow(clippy::too_many_arguments)]
fn norm_k(
    rec: &mut Rec,
    x: &wgpu::Buffer,
    xn: &wgpu::Buffer,
    zero: &wgpu::Buffer,
    mods: &wgpu::Buffer,
    rows_real: usize,
    rows_p: usize,
    dim: usize,
    flags: u32,
    off: usize,
) -> Res<()> {
    let u = zi::ubuf(rec.c, &[rows_real as u32, dim as u32, dim as u32, flags, NORM_EPS.to_bits(), off as u32, (off + dim) as u32, 0]);
    rec.k("sv_norm", NORM_SRC, "sv_norm", &[x, zero, mods, xn, &u], (rows_p.min(65535) as u32, rows_p.div_ceil(65535) as u32, 1))
}

#[allow(clippy::too_many_arguments)]
fn bias16_k(rec: &mut Rec, q: &wgpu::Buffer, b: Option<&Arc<wgpu::Buffer>>, zero: &wgpu::Buffer, rows: usize, ld: usize, ncols: usize) -> Res<()> {
    let (bb, nc) = match b {
        Some(b) => (b.as_ref(), ncols),
        None => (zero, 0usize),
    };
    let u = zi::ubuf(rec.c, &[rows as u32, ld as u32, nc as u32, 0]);
    rec.k("sv_bias16", BIAS16_SRC, "sv_bias16", &[q, bb, &u], grid1(rows * (ld / 4)))
}

#[allow(clippy::too_many_arguments)]
fn qkg_k(
    rec: &mut Rec,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    md: &wgpu::Buffer,
    ms: &wgpu::Buffer,
    n: usize,
    cos: &wgpu::Buffer,
    sin: &wgpu::Buffer,
    rope: u32,
    nq: &Arc<wgpu::Buffer>,
    nk: &Arc<wgpu::Buffer>,
    dim: usize,
    pairs: usize,
    heads: usize,
    (s0, s1): (usize, usize),
    (d0, d1): (usize, usize),
) -> Res<()> {
    let u = zi::ubuf(rec.c, &[dim as u32, dim as u32, pairs as u32, rope, n as u32, s0 as u32, s1 as u32, d0 as u32, d1 as u32, 0, 0, 0]);
    rec.k("sv_qkg", QKG_SRC, "sv_qkg", &[src, md, ms, cos, sin, nq, nk, dst, &u], (n.min(65535) as u32, heads as u32, n.div_ceil(65535) as u32))
}

/// One window's attention (`n` rows from `r0` on, every head; the panel starts
/// with row `d0`) on the tensor cores: MiniMax-H3's kernel, which takes any
/// number of rows.
#[allow(clippy::too_many_arguments)]
fn flash_k(rec: &mut Rec, qkv: &wgpu::Buffer, att: &wgpu::Buffer, d0: usize, r0: usize, n: usize, dim: usize, heads: usize) -> Res<()> {
    let f = zi::default_flash();
    if super::h3::vit_flash_shared(f, 128) > rec.c.device.limits().max_compute_workgroup_storage_size {
        return err("an attention tile over the workgroup memory");
    }
    let src = super::h3::vit_flash_src(f, 128).ok_or("the attention's tile")?;
    let pipe = zi::pipeline(rec.c, &format!("sv_flash_{}_{}_{}", f.nw, f.bc, zi::flash_thr()), &src, "vit_flash").ok_or("the attention's pipeline")?;
    let scl = std::f32::consts::LOG2_E / 128f32.sqrt();
    let d = dim as u32;
    let u = zi::ubuf(rec.c, &[n as u32, n as u32, 3 * d, d, 2 * d, d, scl.to_bits(), 1f32.to_bits()]);
    // a tile of queries reads whole, whatever of it the window fills
    let (at, len) = (((r0 - d0) * 3 * dim * 2) as u64, ((n + 64) * 3 * dim * 2) as u64);
    let bg = rec.c.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sv_flash"),
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            super::bind_buf_off(0, qkv, at, len),
            super::bind_buf_off(1, qkv, at, len),
            super::bind_buf_off(2, att, (r0 * dim * 2) as u64, (n * dim * 2) as u64),
            super::bind_buf(3, &u),
        ],
    });
    rec.split();
    rec.work += (n * n * dim * 2) as u64;
    rec.calls.push(Class::Io, Call { pipe, bg, grid: (n.div_ceil(f.nw as usize * 16) as u32, heads as u32, 1) });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gath_k(
    rec: &mut Rec,
    att: &wgpu::Buffer,
    outp: &wgpu::Buffer,
    map: &wgpu::Buffer,
    cu: &wgpu::Buffer,
    vl: &wgpu::Buffer,
    rows_p: usize,
    real: usize,
    dim: usize,
    mode: u32,
    nwin: usize,
) -> Res<()> {
    let invn = if nwin > 0 { 1.0 / nwin as f32 } else { 0.0 };
    let u = zi::ubuf(rec.c, &[mode, rows_p as u32, real as u32, dim as u32, dim as u32, nwin as u32, invn.to_bits(), dim as u32]);
    rec.k("sv_gath", GATH_SRC, "sv_gath", &[att, map, cu, vl, outp, &u], grid1(rows_p * (dim / 4)))
}

#[allow(clippy::too_many_arguments)]
fn gres_k(
    rec: &mut Rec,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    mods: &wgpu::Buffer,
    b: Option<&Arc<wgpu::Buffer>>,
    zero: &wgpu::Buffer,
    rows: usize,
    dim: usize,
    ldy: usize,
    mode: u32,
    hasg: u32,
    goff: usize,
) -> Res<()> {
    let (bb, hasb) = match b {
        Some(b) => (b.as_ref(), 1u32),
        None => (zero, 0u32),
    };
    let u = zi::ubuf(rec.c, &[(rows * dim) as u32, dim as u32, ldy as u32, mode, hasg, hasb, goff as u32, 0]);
    rec.k("sv_gres", GRES_SRC, "sv_gres", &[x, y, mods, bb, &u], grid1(rows * dim / 4))
}

/// One stream's MLP: norm+modulation, the input projection (and the gate for
/// SwiGLU), the activation into its f16 panel, the output projection and the
/// gated residual. `h`, `g` and `xa` hold `band` rows, taken in turn.
#[allow(clippy::too_many_arguments)]
fn mlp_stream(
    rec: &mut Rec,
    c: &Ctx,
    job: &SvDitJob<'_>,
    s: &SvStream<'_>,
    x: &wgpu::Buffer,
    xn: &wgpu::Buffer,
    xa: &wgpu::Buffer,
    h: &wgpu::Buffer,
    g: &wgpu::Buffer,
    y: &wgpu::Buffer,
    mods: &wgpu::Buffer,
    zero: &wgpu::Buffer,
    rows_real: usize,
    rows_p: usize,
    band: usize,
    dim: usize,
    ff: usize,
    flags: u32,
    moff: usize,
) -> Res<()> {
    let model = job.model;
    norm_k(rec, x, xn, zero, mods, rows_real, rows_p, dim, flags, moff)?;
    let p_in = mat_buf(c, model, &s.mlp_in)?;
    let p_gate = match s.mlp_gate.as_ref() {
        Some(m) if job.swiglu => Some(mat_buf(c, model, m)?),
        None if job.swiglu => return err("a SwiGLU stream without its gate"),
        _ => None,
    };
    let b_in = opt_vec(c, model, s.mlp_in_b, ff)?;
    let (bb, hasb) = match &b_in {
        Some(b) => (b.as_ref(), 1u32),
        None => (zero, 0u32),
    };
    let p_out = mat_buf(c, model, &s.mlp_out)?;
    for r0 in (0..rows_p).step_by(band) {
        let m = band.min(rows_p - r0);
        rec.gemm_at(m, ff, dim, Epi::F16, &p_in, (xn, r0), (h, 0))?;
        if let Some(p) = &p_gate {
            rec.gemm_at(m, ff, dim, Epi::F16, p, (xn, r0), (g, 0))?;
        }
        let u = zi::ubuf(rec.c, &[(m * ff) as u32, ff as u32, job.swiglu as u32, hasb, ff as u32, 0, 0, 0]);
        rec.k("sv_act", ACT_SRC, "sv_act", &[h, g, bb, xa, &u], grid1(m * ff / 4))?;
        rec.gemm_at(m, dim, ff, Epi::F32, &p_out, (xa, 0), (y, r0))?;
    }
    let b_out = opt_vec(c, model, s.mlp_out_b, dim)?;
    gres_k(rec, x, y, mods, b_out.as_ref(), zero, rows_real, dim, dim, 0, 1, moff + 2 * dim)
}

fn run_dit(c: &Ctx, job: &mut SvDitJob<'_>) -> Res<()> {
    let (dim, heads, pairs) = (job.dim, job.heads, job.pairs);
    let (n_v, n_t) = (job.n_v, job.n_t);
    let model = job.model;
    if dim == 0 || !dim.is_multiple_of(128) || heads * 128 != dim || 2 * pairs > 128 {
        return err("a transformer geometry the tiles cannot take");
    }
    if n_v == 0 || n_t == 0 || job.x.len() != n_v * dim || job.t.len() != n_t * dim {
        return err("streams of the wrong size");
    }
    let nb = job.blocks.len();
    if nb == 0 || job.block_plan.len() != nb || job.plans.is_empty() {
        return err("an empty block stack");
    }
    let ff = job.blocks[0].vid.mlp_in.rows;
    if ff == 0 || !ff.is_multiple_of(128) || !ff.is_multiple_of(4) {
        return err("a feed-forward width the tiles cannot take");
    }
    for (bi, b) in job.blocks.iter().enumerate() {
        if job.block_plan[bi] >= job.plans.len() {
            return err("a block without a plan");
        }
        check_stream(&b.vid, dim, ff, job.swiglu)?;
        if let Some(t) = b.txt.as_ref() {
            check_stream(t, dim, ff, job.swiglu)?;
        }
    }
    let (nv_p, nt_p) = (mp_of(n_v), mp_of(n_t));
    let cat_max = job.plans.iter().map(|p| p.cat_rows).max().unwrap_or(0);
    if cat_max == 0 {
        return err("a plan without rows");
    }
    // The planes not yet on the card and this stack's activations, against
    // the adapter's weight budget before anything is uploaded.
    let missing = || -> Res<Vec<u64>> {
        let g = SV.lock().map_err(|_| "the weight cache lock")?;
        let have = g.as_ref().filter(|st| st.model == model);
        Ok(job.blocks.iter().map(|b| b.mats().filter(|m| !have.is_some_and(|st| st.mats.contains_key(&m.idx))).map(plane_bytes).sum()).collect())
    };
    let (w2, f2) = (dim as u64 * 2, ff as u64 * 2);
    // What one binding cannot hold goes in parts: the video stream's widest
    // products by bands of rows, the attention's panel by groups of windows.
    let lim = c.device.limits();
    let maxb = lim.max_storage_buffer_binding_size.min(lim.max_buffer_size);
    let part = std::env::var("CMF_SEEDVR2_BAND_MB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(maxb, |v| (v << 20).min(maxb));
    let band = ((part / (3 * w2).max(f2)) as usize / 128 * 128).clamp(128, nv_p);
    let mut groups: Vec<Vec<std::ops::Range<usize>>> = Vec::with_capacity(job.plans.len());
    let mut panel = 0usize;
    for p in job.plans.iter() {
        let mut v = Vec::new();
        let mut at = 0;
        while at + 1 < p.cu.len() {
            let rows = |to: usize| (p.cu[to] - p.cu[at]) as usize;
            let mut to = at + 1;
            while to + 1 < p.cu.len() && (rows(to + 1) + 64) as u64 * 3 * w2 <= part {
                to += 1;
            }
            panel = panel.max(rows(to));
            v.push(at..to);
            at = to;
        }
        groups.push(v);
    }
    let act: u64 = (n_v as u64 * dim as u64 * 4 + n_t as u64 * dim as u64 * 4)
        + (nv_p as u64 * w2 + nt_p as u64 * w2)
        + (band as u64 * f2 + nt_p as u64 * f2) * (if job.swiglu { 3 } else { 2 })
        + (band as u64 * 3 * w2 + nt_p as u64 * 3 * w2)
        + (panel as u64 + 64) * 3 * w2
        + cat_max as u64 * w2
        + (nv_p as u64 * dim as u64 * 4 + nt_p as u64 * dim as u64 * 4);
    let act = act + (64 << 20);
    // All the planes beside the buffers, or, on a card too small for that, one
    // block's at a time: the last blocks' pass through instead of staying.
    let mut pass = vec![false; nb];
    if make_room(c, model, missing()?.iter().sum::<u64>() + act, Kept::Mats).is_err() {
        let slot = job.blocks.iter().map(|b| b.mats().map(plane_bytes).sum()).max().unwrap_or(0);
        if make_room(c, model, slot + act, Kept::Mats).is_err() {
            // the planes an earlier picture left may be what is in the way
            release();
            zi::wait(c);
            make_room(c, model, slot + act, Kept::Mats)?;
        }
        let held = SV.lock().map_err(|_| "the weight cache lock")?.as_ref().map_or(0, |st| st.mbytes + st.vbytes + st.cbytes);
        let mut room = c.vram_budget.saturating_sub(held + act + slot);
        for (p, n) in pass.iter_mut().zip(missing()?) {
            *p = n > room;
            room -= if *p { 0 } else { n };
        }
    }
    if (panel as u64 + 64) * 3 * w2 > maxb || nv_p as u64 * dim as u64 * 4 > maxb {
        return err("an activation over the binding limit");
    }
    // The plans' index and rotation tables.
    let mut pdev: Vec<PlanDev> = Vec::with_capacity(job.plans.len());
    for p in job.plans.iter() {
        plan_dev(c, p, n_v, n_t, pairs, &mut pdev)?;
    }
    // The modulations of every stream and layer in one buffer:
    // [block][stream][layer][scale, shift, gate][dim].
    let mut mvec: Vec<f32> = Vec::new();
    let mut moff: Vec<(usize, usize)> = vec![(0, 0); nb];
    for (bi, b) in job.blocks.iter().enumerate() {
        let v = mvec.len();
        for sm in b.vid.mods.iter() {
            mvec.extend_from_slice(sm.scale);
            mvec.extend_from_slice(sm.shift);
            mvec.extend_from_slice(sm.gate);
        }
        let t = match b.txt.as_ref() {
            Some(ts) => {
                let at = mvec.len();
                for sm in ts.mods.iter() {
                    mvec.extend_from_slice(sm.scale);
                    mvec.extend_from_slice(sm.shift);
                    mvec.extend_from_slice(sm.gate);
                }
                at
            }
            None => v,
        };
        moff[bi] = (v, t);
    }
    // both open until the last block is submitted: a plane that does not fit
    // is as much a refusal as an activation
    let osc = c.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let vsc = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let zero = zi::sbuf(c, 64, "sv_zero");
    let mods = zi::sbuf_init(c, bytemuck::cast_slice(&mvec), "sv_mods");
    let xb = zi::sbuf(c, (n_v * dim * 4) as u64, "sv_x");
    let tb = zi::sbuf(c, (n_t * dim * 4) as u64, "sv_t");
    let xn_v = zi::sbuf(c, (nv_p * dim * 2) as u64, "sv_xn_v");
    let xn_t = zi::sbuf(c, (nt_p * dim * 2) as u64, "sv_xn_t");
    let xa_v = zi::sbuf(c, (band * ff * 2) as u64, "sv_xa_v");
    let xa_t = zi::sbuf(c, (nt_p * ff * 2) as u64, "sv_xa_t");
    let qkv_v = zi::sbuf(c, (band * 3 * dim * 2) as u64, "sv_qkv_v");
    let qkv_t = zi::sbuf(c, (nt_p * 3 * dim * 2) as u64, "sv_qkv_t");
    // the last window's tiles read up to a block of rows past its end
    let qkv_w = zi::sbuf(c, ((panel + 64) * 3 * dim * 2) as u64, "sv_qkv_w");
    let att = zi::sbuf(c, (cat_max * dim * 2) as u64, "sv_att");
    let y_v = zi::sbuf(c, (nv_p * dim * 4) as u64, "sv_y_v");
    let y_t = zi::sbuf(c, (nt_p * dim * 4) as u64, "sv_y_t");
    let h_v = zi::sbuf(c, (band * ff * 2) as u64, "sv_h_v");
    let g_v = zi::sbuf(c, if job.swiglu { (band * ff * 2) as u64 } else { 64 }, "sv_g_v");
    let h_t = zi::sbuf(c, (nt_p * ff * 2) as u64, "sv_h_t");
    let g_t = zi::sbuf(c, if job.swiglu { (nt_p * ff * 2) as u64 } else { 64 }, "sv_g_t");
    c.queue.write_buffer(&xb, 0, bytemuck::cast_slice(job.x));
    c.queue.write_buffer(&tb, 0, bytemuck::cast_slice(job.t));

    let run = || -> Res<()> {
        let mut rec = Rec::new(c);
        for (bi, b) in job.blocks.iter().enumerate() {
            let pd = &pdev[job.block_plan[bi]];
            let vid = &b.vid;
            let ts = b.txt.as_ref().unwrap_or(&b.vid);
            let skip = b.txt_skip_mlp;
            let (vo, to) = moff[bi];
            // ── attention: norm + modulation, the projections, the window gather
            norm_k(&mut rec, &xb, &xn_v, &zero, &mods, n_v, nv_p, dim, 2, vo)?;
            norm_k(&mut rec, &tb, &xn_t, &zero, &mods, n_t, nt_p, dim, if skip { 0 } else { 2 }, to)?;
            let pq = mat_buf(c, model, &vid.qkv)?;
            let qb = opt_vec(c, model, vid.qkv_b, 3 * dim)?;
            let pqt = mat_buf(c, model, &ts.qkv)?;
            rec.gemm(nt_p, 3 * dim, dim, 3 * dim, Epi::F16, &pqt, &xn_t, &qkv_t)?;
            let qbt = opt_vec(c, model, ts.qkv_b, 3 * dim)?;
            bias16_k(&mut rec, &qkv_t, qbt.as_ref(), &zero, n_t, 3 * dim, 3 * dim)?;
            let nq_v = vec_buf(c, model, vid.nq, 128)?;
            let nk_v = vec_buf(c, model, vid.nk, 128)?;
            let nq_t = vec_buf(c, model, ts.nq, 128)?;
            let nk_t = vec_buf(c, model, ts.nk, 128)?;
            let (tcos, tsin, trope) = match &pd.tcos {
                Some((a, b)) => (a, b, 1u32),
                None => (&zero, &zero, 0u32),
            };
            for (gi, g) in groups[job.block_plan[bi]].iter().enumerate() {
                let rows = (pd.wins[g.start].0, pd.wins[g.end - 1].0 + pd.wins[g.end - 1].1);
                for r0 in (0..nv_p).step_by(band) {
                    let m = band.min(nv_p - r0);
                    // one band stays in place for every group
                    if gi == 0 || band < nv_p {
                        rec.gemm_at(m, 3 * dim, dim, Epi::F16, &pq, (&xn_v, r0), (&qkv_v, 0))?;
                        bias16_k(&mut rec, &qkv_v, qb.as_ref(), &zero, m, 3 * dim, 3 * dim)?;
                    }
                    qkg_k(&mut rec, &qkv_v, &qkv_w, &pd.gv_dst, &pd.gv_src, pd.gv_len, &pd.cos, &pd.sin, 1, &nq_v, &nk_v, dim, pairs, heads, (r0, r0 + m), rows)?;
                }
                qkg_k(&mut rec, &qkv_t, &qkv_w, &pd.gt_dst, &pd.gt_src, pd.gt_len, tcos, tsin, trope, &nq_t, &nk_t, dim, pairs, heads, (0, n_t), rows)?;
                for &(r0, n) in &pd.wins[g.clone()] {
                    flash_k(&mut rec, &qkv_w, &att, rows.0, r0, n, dim, heads)?;
                }
            }
            gath_k(&mut rec, &att, &xn_v, &pd.av_src, &pd.cu, &pd.vl, nv_p, n_v, dim, 0, pd.nwin)?;
            gath_k(&mut rec, &att, &xn_t, &zero, &pd.cu, &pd.vl, nt_p, n_t, dim, 1, pd.nwin)?;
            // ── the output projections and the gated residuals
            let po = mat_buf(c, model, &vid.out)?;
            rec.gemm(nv_p, dim, dim, dim, Epi::F32, &po, &xn_v, &y_v)?;
            let pot = mat_buf(c, model, &ts.out)?;
            rec.gemm(nt_p, dim, dim, dim, Epi::F32, &pot, &xn_t, &y_t)?;
            let ob_v = vec_buf(c, model, vid.out_b, dim)?;
            let ob_t = vec_buf(c, model, ts.out_b, dim)?;
            gres_k(&mut rec, &xb, &y_v, &mods, Some(&ob_v), &zero, n_v, dim, dim, 0, 1, vo + 2 * dim)?;
            gres_k(&mut rec, &tb, &y_t, &mods, Some(&ob_t), &zero, n_t, dim, dim, 0, if skip { 0 } else { 1 }, to + 2 * dim)?;
            // ── the MLPs
            mlp_stream(&mut rec, c, job, vid, &xb, &xn_v, &xa_v, &h_v, &g_v, &y_v, &mods, &zero, n_v, nv_p, band, dim, ff, 2, vo + 3 * dim)?;
            if skip {
                gres_k(&mut rec, &tb, &zero, &mods, None, &zero, n_t, dim, dim, 1, 0, 0)?;
            } else {
                mlp_stream(&mut rec, c, job, ts, &tb, &xn_t, &xa_t, &h_t, &g_t, &y_t, &mods, &zero, n_t, nt_p, nt_p, dim, ff, 2, to + 3 * dim)?;
            }
            if pass[bi] {
                rec.submit();
                if let Some(st) = SV.lock().map_err(|_| "the weight cache lock")?.as_mut() {
                    for m in b.mats() {
                        if st.mats.remove(&m.idx).is_some() {
                            st.mbytes -= plane_bytes(m);
                        }
                    }
                }
                zi::wait(c);
            } else {
                rec.split();
            }
        }
        rec.submit();
        Ok(())
    };
    let done = run();
    zi::wait(c);
    let (bad, full) = (pollster::block_on(vsc.pop()), pollster::block_on(osc.pop()));
    if let Some(e) = full {
        return Err(format!("the stack does not fit the card: {e}"));
    }
    if let Some(e) = bad {
        return Err(format!("the transformer stack failed on the device: {e}"));
    }
    done?;
    // both streams back and whole before either replaces the caller's
    let read = |b: &wgpu::Buffer, n: usize, what: &str| -> Res<Vec<u8>> {
        let raw = zi::read_bytes(c, b, (n * dim * 4) as u64).ok_or_else(|| format!("the {what} stream's readback"))?;
        let v: &[f32] = bytemuck::cast_slice(&raw);
        if v.iter().any(|x| !x.is_finite()) {
            return Err(format!("the {what} stream came back with a value that is not finite"));
        }
        Ok(raw)
    };
    let (xr, tr) = (read(&xb, n_v, "video")?, read(&tb, n_t, "text")?);
    job.x.copy_from_slice(bytemuck::cast_slice(&xr));
    job.t.copy_from_slice(bytemuck::cast_slice(&tr));
    Ok(())
}

fn plan_dev(c: &Ctx, p: &SvPlan<'_>, n_v: usize, n_t: usize, pairs: usize, out: &mut Vec<PlanDev>) -> Res<()> {
    if p.gv_dst.len() != p.gv_src.len() || p.gt_dst.len() != p.gt_src.len() || p.av_src.len() != n_v {
        return err("a plan of the wrong size");
    }
    if p.vid_len.is_empty() || p.cu.len() != p.vid_len.len() + 1 {
        return err("a plan's windows");
    }
    let nwin = p.vid_len.len();
    if p.cu[nwin] as usize != p.cat_rows || p.cat_rows < n_v + nwin * n_t {
        return err("a plan's window prefix sums");
    }
    if p.cos.len() != n_v * pairs || p.sin.len() != n_v * pairs {
        return err("a plan's video rotation table");
    }
    let tcos = match (p.tcos, p.tsin) {
        (Some(a), Some(b)) => {
            if a.len() != n_t * pairs || b.len() != n_t * pairs {
                return err("a plan's text rotation table");
            }
            Some((f32_buf(c, a), f32_buf(c, b)))
        }
        (None, None) => None,
        _ => return err("a plan's text rotation table"),
    };
    let wins = p.cu.windows(2).map(|c| (c[0] as usize, (c[1] - c[0]) as usize)).collect();
    out.push(PlanDev {
        gv_dst: idx_buf(c, p.gv_dst),
        gv_src: idx_buf(c, p.gv_src),
        gv_len: p.gv_dst.len(),
        gt_dst: idx_buf(c, p.gt_dst),
        gt_src: idx_buf(c, p.gt_src),
        gt_len: p.gt_dst.len(),
        cos: f32_buf(c, p.cos),
        sin: f32_buf(c, p.sin),
        tcos,
        av_src: idx_buf(c, p.av_src),
        cu: idx_buf(c, p.cu),
        vl: idx_buf(c, p.vid_len),
        nwin,
        wins,
    });
    Ok(())
}

/// The transformer stack on the card. `false`: nothing was written and the
/// caller runs its host path.
pub(crate) fn dit(job: &mut SvDitJob<'_>) -> bool {
    if !enabled() {
        return false;
    }
    let Some(c) = zi::zctx() else { return false };
    let _op = c.op_gate.enter();
    let _gate = c.mm_gate.lock().unwrap();
    guarded(c, || run_dit(c, job)).is_some()
}

// ════════════════════════════════════════════════════════════════════
// The VAE half: one encoder or decoder chain over a [c][h][w] frame.
// ════════════════════════════════════════════════════════════════════

/// A conv's device weights: f16 plane [cout_p][k2*cin_p] in (tap, channel)
/// order (zero rows/columns for the padding) and its f32 bias [cout_p].
struct VConvEnt {
    plane: wgpu::Buffer,
    bias: wgpu::Buffer,
    ic: usize,
    oc: usize,
    cin_p: usize,
    cout_p: usize,
    k: usize,
}

fn conv_key(w: &[f32], b: &[f32], ic: usize, oc: usize, k: usize) -> (u64, usize) {
    ((w.as_ptr() as u64) ^ (b.as_ptr() as u64).rotate_left(21) ^ ((w.len() as u64) << 32), (oc << 20) | (ic << 4) | k)
}

/// The bytes of a half's convolutions that are not on the card yet.
fn convs_missing(p: &SvProgram<'_>) -> Res<u64> {
    let g = SV.lock().map_err(|_| "the weight cache lock")?;
    let mut sum = 0u64;
    let mut one = |(w, b): (&[f32], &[f32]), ic: usize, oc: usize, k: usize| {
        if !g.as_ref().is_some_and(|st| st.convs.contains_key(&conv_key(w, b, ic, oc, k))) {
            sum += (oc.next_multiple_of(128) * ic.next_multiple_of(32) * k * k * 2) as u64;
        }
    };
    for s in &p.steps {
        match &s.work {
            SvWork::Conv(v) => {
                one((v.w, v.b), v.ic, v.oc, 3);
                if let Some(up) = v.up {
                    one(up, v.ic, 4 * v.ic, 1);
                }
            }
            SvWork::Point { w, b, oc } => one((w, b), s.c, *oc, 1),
            SvWork::Add { via: Some(via), sc } => one(*via, *sc, s.c, 1),
            SvWork::Add { .. } => {}
            SvWork::Attn(a) => [a.q, a.k, a.v, a.o].into_iter().for_each(|w| one(w, s.c, s.c, 1)),
        }
    }
    Ok(sum)
}

fn vconv_buf(c: &Ctx, model: usize, w: &[f32], b: &[f32], ic: usize, oc: usize, k: usize) -> Res<Arc<VConvEnt>> {
    let kk = k * k;
    if (k != 1 && k != 3) || ic == 0 || oc == 0 || w.len() != oc * ic * kk || b.len() != oc {
        return err("a convolution whose weights do not match its shape");
    }
    let cin_p = ic.next_multiple_of(32);
    let cout_p = oc.next_multiple_of(128);
    let key = conv_key(w, b, ic, oc, k);
    {
        let mut g = SV.lock().map_err(|_| "the weight cache lock")?;
        if let Some(st) = g.as_mut() {
            if st.model != model {
                *g = None;
            } else if let Some(e) = st.convs.get(&key).filter(|e| {
                e.ic == ic && e.oc == oc && e.k == k && e.cin_p == cin_p && e.cout_p == cout_p
            }) {
                return Ok(e.clone());
            }
        }
    }
    let kd = kk * cin_p;
    let mut plane = vec![0u16; cout_p * kd];
    for o in 0..oc {
        for ci in 0..ic {
            for tap in 0..kk {
                plane[o * kd + tap * cin_p + ci] = cortiq_core::quant::f32_to_f16(w[(o * ic + ci) * kk + tap]);
            }
        }
    }
    let mut bias = vec![0f32; cout_p];
    bias[..oc].copy_from_slice(&b[..oc]);
    let plane_v = zi::sbuf_init(c, bytemuck::cast_slice(&plane), "sv_cplane");
    let bias_v = zi::sbuf_init(c, bytemuck::cast_slice(&bias), "sv_cbias");
    let bytes = (plane.len() * 2 + bias.len() * 4) as u64;
    let e = Arc::new(VConvEnt {
        plane: plane_v,
        bias: bias_v,
        ic,
        oc,
        cin_p,
        cout_p,
        k,
    });
    let mut g = SV.lock().map_err(|_| "the weight cache lock")?;
    let st = g.get_or_insert_with(|| SvState::new(model));
    st.cbytes += bytes;
    st.convs.insert(key, e.clone());
    st.staged += bytes;
    st.flush_staged(c);
    Ok(e)
}

/// Planar input `[nch][hw]` to NHWC f32 rows of `c` channels (zeros past the
/// `nch` real ones), `m` pixels from pixel `off` on.
const VIN_SRC: &str = r#"
struct IP { m: u32, off: u32, hw: u32, c: u32, nch: u32, _a: u32, _b: u32, _d: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<f32>;
@group(0) @binding(2) var<uniform> p: IP;
@compute @workgroup_size(256)
fn svv_in(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 256u) + gid.x;
  if (i >= p.m * p.c) { return; }
  let ch = i % p.c;
  var v = 0.0;
  if (ch < p.nch) { v = x[ch * p.hw + p.off + i / p.c]; }
  outp[i] = v;
}
"#;

/// NHWC f32 [m][ld] (first nch channels) to planar [nch][m].
const VOUT_SRC: &str = r#"
struct OP { m: u32, ld: u32, nch: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> y: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<f32>;
@group(0) @binding(2) var<uniform> p: OP;
@compute @workgroup_size(256)
fn svv_out(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 256u) + gid.x;
  if (i >= p.m) { return; }
  for (var ch = 0u; ch < p.nch; ch = ch + 1u) {
    outp[ch * p.m + i] = y[i * p.ld + ch];
  }
}
"#;

/// `n` vec4s of a band's f32 rows from `src` on into the f16 panel at `dst`:
/// as they are, or through the norm (flags 1) and the SiLU (flags 2).
const BAND_SRC: &str = r#"
enable f16;
struct BP { n: u32, src: u32, dst: u32, c: u32, flags: u32, _a: u32, _b: u32, _d: u32 };
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> stat: array<f32>;
@group(0) @binding(2) var<storage, read> gw: array<f32>;
@group(0) @binding(3) var<storage, read> gb: array<f32>;
@group(0) @binding(4) var<storage, read_write> outp: array<vec2<u32>>;
@group(0) @binding(5) var<uniform> p: BP;
@compute @workgroup_size(256)
fn svv_band(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 256u) + gid.x;
  if (i >= p.n) { return; }
  var v = x[p.src + i];
  if ((p.flags & 1u) != 0u) {
    let ch = (i % (p.c / 4u)) * 4u;
    let cpg = p.c / 32u;
    for (var j = 0u; j < 4u; j = j + 1u) {
      let g = (ch + j) / cpg;
      var y = (v[j] - stat[g]) * stat[32u + g] * gw[ch + j] + gb[ch + j];
      if ((p.flags & 2u) != 0u) { y = y / (1.0 + exp(-y)); }
      v[j] = y;
    }
  }
  outp[p.dst + i] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}
"#;

/// Rows of the f16 panel itself: `n` vec4s at `dst` from `src` (the row under
/// the last band's, which is the row over this one's), or zeros (mode 1).
const EDGE_SRC: &str = r#"
struct EP { n: u32, src: u32, dst: u32, mode: u32 };
@group(0) @binding(0) var<storage, read_write> x: array<vec2<u32>>;
@group(0) @binding(1) var<uniform> p: EP;
@compute @workgroup_size(256)
fn svv_edge(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 256u) + gid.x;
  if (i >= p.n) { return; }
  if (p.mode == 1u) { x[p.dst + i] = vec2<u32>(0u, 0u); } else { x[p.dst + i] = x[p.src + i]; }
}
"#;

/// The bands' partial sums (`[band][group][chunk]`, `nc` chunks a band, only
/// the ones its pixels fill) to the means (pass 1) or the inverse deviations
/// (pass 2) of the 32 groups.
const GNFIN_SRC: &str = r#"
struct FP { m: u32, mb: u32, nb: u32, nc: u32, rows: u32, cpg: u32, pass2: u32, eps: f32 };
@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read_write> stat: array<f32>;
@group(0) @binding(2) var<uniform> p: FP;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn svv_gnfin(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let g = wid.x;
  var s = 0.0;
  for (var b = 0u; b < p.nb; b = b + 1u) {
    let n = (min(p.m - b * p.mb, p.mb) + p.rows - 1u) / p.rows;
    let at = (b * 32u + g) * p.nc;
    for (var i = t; i < n; i = i + 256u) { s = s + part[at + i]; }
  }
  sh[t] = s;
  workgroupBarrier();
  var st = 128u;
  loop {
    if (st == 0u) { break; }
    if (t < st) { sh[t] = sh[t] + sh[t + st]; }
    workgroupBarrier();
    st = st >> 1u;
  }
  if (t == 0u) {
    let n = f32(p.m) * f32(p.cpg);
    if (p.pass2 != 0u) { stat[32u + g] = inverseSqrt(sh[0] / n + p.eps); } else { stat[g] = sh[0] / n; }
  }
}
"#;

/// `x[i] += b[i % c]` over `n` values.
const VBIAS_SRC: &str = r#"
struct BP { n: u32, c: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: BP;
@compute @workgroup_size(256)
fn svv_bias(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 256u) + gid.x;
  if (i >= p.n) { return; }
  x[i] = x[i] + b[i % p.c];
}
"#;

/// `dst += src` (vec4s), with a bias of `c` vec4s when `hasb`.
const VADD_SRC: &str = r#"
struct AP { n: u32, c: u32, hasb: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: AP;
@compute @workgroup_size(256)
fn svv_add(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 256u) + gid.x;
  if (i >= p.n) { return; }
  var v = src[i];
  if (p.hasb != 0u) { v = v + b[i % p.c]; }
  dst[i] = dst[i] + v;
}
"#;

/// The upsampler's pixel shuffle: the raw f16 rows `[h * w][4c]` (group g,
/// channel ch at g*c + ch), with the bias, into the f16 panel of the image at
/// twice the size: input pixel (ry, rx), group g = 2*gx + gy to output pixel
/// (2*ry + gx, 2*rx + gy).
const PIXSHUF_SRC: &str = r#"
enable f16;
struct PP { n: u32, ow: u32, c: u32, dst: u32 };
@group(0) @binding(0) var<storage, read> raw: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> outp: array<vec2<u32>>;
@group(0) @binding(3) var<uniform> p: PP;
@compute @workgroup_size(256)
fn svv_pixshuf(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let c4 = p.c / 4u;
  let i = gid.y * (nwg.x * 256u) + gid.x;
  if (i >= p.n) { return; }
  let px = i / c4;
  let oy = px / p.ow;
  let ox = px % p.ow;
  let bc = ((oy & 1u) * 2u + (ox & 1u)) * c4 + i % c4;
  let r = raw[((oy / 2u) * (p.ow / 2u) + ox / 2u) * p.c + bc];
  let v = vec4<f32>(unpack2x16float(r.x), unpack2x16float(r.y)) + b[bc];
  outp[p.dst + i] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}
"#;

/// The largest buffer a band's f32 rows take: the panels beside the two
/// activation arrays hold one band each.
const BAND: u64 = 1 << 30;

/// A half's frame cut into bands of `lat` rows of its smallest activation
/// (`hl` rows), the last one shorter: the same cut at every size, so a band's
/// rows never leave its buffer.
#[derive(Clone, Copy)]
struct Cut {
    hl: usize,
    lat: usize,
}

impl Cut {
    fn bands(&self) -> usize {
        self.hl.div_ceil(self.lat)
    }

    /// The first row and the rows of band `b` where the activation is `h` rows
    /// high.
    fn rows(&self, b: usize, h: usize) -> (usize, usize) {
        let s = h / self.hl;
        let r0 = b * self.lat;
        (r0 * s, self.lat.min(self.hl - r0) * s)
    }

    /// The rows of the largest band.
    fn most(&self, h: usize) -> usize {
        self.rows(0, h).1
    }
}

/// The bytes one band of every buffer takes under a cut.
#[derive(Default)]
struct Need {
    /// The two activation arrays, f32.
    arr: [u64; 2],
    /// The f16 operand panel.
    xn: u64,
    /// The upsampler's raw rows, or a shortcut's f32 product.
    aux: u64,
    /// The operand of the upsampler's 1x1.
    op: u64,
}

impl Need {
    fn largest(&self) -> u64 {
        self.arr.iter().copied().chain([self.xn, self.aux, self.op]).max().unwrap_or(0)
    }
}

/// The widths the arrays hold a step's rows at: what it reads, what it writes.
type Lds = Vec<(usize, usize)>;

/// The channels a step leaves.
fn out_ch(s: &SvStep<'_>) -> usize {
    match s.work {
        SvWork::Conv(v) => v.oc,
        SvWork::Point { oc, .. } => oc,
        _ => s.c,
    }
}

/// The size a step leaves.
fn out_hw(s: &SvStep<'_>) -> (usize, usize) {
    match s.work {
        SvWork::Conv(v) if v.up.is_some() => (2 * s.h, 2 * s.w),
        SvWork::Conv(v) if v.down => (s.h / 2, s.w / 2),
        _ => (s.h, s.w),
    }
}

/// The tiles write 128 columns at a time, so an activation is as wide as its
/// channels rounded up; one that is read again has no columns to round.
fn widths(p: &SvProgram<'_>, c0: usize) -> Res<Lds> {
    let mut ld = [c0.next_multiple_of(32), 0];
    let mut out = Vec::with_capacity(p.steps.len());
    for s in &p.steps {
        let r = ld[s.src];
        let read = if let SvWork::Add { sc, .. } = s.work { sc } else { s.c };
        if read.next_multiple_of(32) != r || (r != read && r != c0.next_multiple_of(32)) {
            return err("an activation of a width the tiles cannot take");
        }
        if matches!(s.work, SvWork::Attn(_)) && (r > 512 || !r.is_multiple_of(128)) {
            return err("an attention width the tiles cannot take");
        }
        if matches!(s.work, SvWork::Conv(SvConv { norm: Some(_), .. })) && r > 512 {
            return err("a norm width the kernel cannot take");
        }
        if !matches!(s.work, SvWork::Add { .. }) {
            ld[s.dst] = out_ch(s).next_multiple_of(128);
        }
        out.push((r, ld[s.dst]));
    }
    Ok(out)
}

fn needs(p: &SvProgram<'_>, lds: &Lds, c0: usize, first: (usize, usize), cut: Cut) -> Need {
    let mut n = Need::default();
    let px = |rows: usize, w: usize, c: usize, b: usize| (mp_of(rows * w) * c * b) as u64;
    n.arr[0] = px(cut.most(first.0), first.1, c0.next_multiple_of(32), 4);
    for (s, &(r, wr)) in p.steps.iter().zip(lds) {
        let rows = cut.most(s.h);
        let (oh, ow) = out_hw(s);
        n.arr[s.dst] = n.arr[s.dst].max(px(cut.most(oh), ow, wr, 4));
        match s.work {
            SvWork::Conv(v) if v.up.is_some() => {
                n.op = n.op.max(px(rows + 1, s.w, r, 2));
                n.aux = n.aux.max(px(rows + 1, s.w, 4 * r, 2));
                n.xn = n.xn.max(px(2 * rows + 2, ow, r, 2));
            }
            SvWork::Conv(_) => n.xn = n.xn.max(px(rows + 2, s.w, r, 2)),
            SvWork::Point { .. } => n.xn = n.xn.max(px(rows, s.w, r, 2)),
            SvWork::Add { via: Some(_), .. } => {
                n.xn = n.xn.max(px(rows, s.w, r, 2));
                n.aux = n.aux.max(px(rows, s.w, wr, 4));
            }
            _ => {}
        }
    }
    n
}

/// The score rows an attention over `mp` keys takes at a time.
fn att_rows(mp: usize) -> usize {
    ((256usize << 20) / (mp * 4)).next_multiple_of(128).min(mp)
}

/// Beside the bands: the attention's whole-frame buffers.
fn att_bytes(p: &SvProgram<'_>) -> u64 {
    if p.attn == 0 {
        return 0;
    }
    let mp = mp_of(p.attn_px) + 128;
    let c = p.attn / p.attn_px;
    (mp * c * (4 * 2 + 4) + att_rows(mp_of(p.attn_px)) * mp * 6) as u64
}

/// What a half's steps share.
struct Half<'a> {
    c: &'a Ctx,
    model: usize,
    cut: Cut,
    arr: [Vec<wgpu::Buffer>; 2],
    xn: wgpu::Buffer,
    aux: wgpu::Buffer,
    op: wgpu::Buffer,
    stat: wgpu::Buffer,
    part: wgpu::Buffer,
    /// The chunks a band's partial sums are laid out for.
    chunks: usize,
    none: wgpu::Buffer,
}

impl Half<'_> {
    /// The mean and the inverse deviation of the 32 groups of array `a`.
    fn stats(&self, rec: &mut Rec, a: usize, h: usize, w: usize, ch: usize) -> Res<()> {
        let (m, mb, nb) = (h * w, self.cut.most(h) * w, self.cut.bands());
        let nc = self.chunks;
        for pass2 in [0u32, 1] {
            for b in 0..nb {
                let mm = self.cut.rows(b, h).1 * w;
                let pipe = zi::pipeline(self.c, "zv_gn_part", zi::VAE_GN_PART_SRC, "vae_gn_part").ok_or("the norm's pipeline")?;
                let u = zi::ubuf(self.c, &[mm as u32, ch as u32, (ch / GROUPS) as u32, GN_ROWS as u32, nc as u32, pass2 * 4, GROUPS as u32, 0]);
                let each = (GROUPS * nc * 4) as u64;
                let bg = self.c.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sv_gn_part"),
                    layout: &pipe.get_bind_group_layout(0),
                    entries: &[
                        super::bind_buf(0, &self.arr[a][b]),
                        super::bind_buf(1, &self.none),
                        super::bind_buf(2, &self.stat),
                        super::bind_buf_off(3, &self.part, b as u64 * each, each),
                        super::bind_buf(4, &u),
                    ],
                });
                rec.calls.push(Class::Io, Call { pipe, bg, grid: (mm.div_ceil(GN_ROWS) as u32, 1, 1) });
            }
            let u = zi::ubuf(self.c, &[m as u32, mb as u32, nb as u32, nc as u32, GN_ROWS as u32, (ch / GROUPS) as u32, pass2, GN_EPS.to_bits()]);
            rec.k("svv_gnfin", GNFIN_SRC, "svv_gnfin", &[&self.part, &self.stat, &u], (GROUPS as u32, 1, 1))?;
        }
        Ok(())
    }

    /// `rows` rows from row `r0` of a band of array `a` (`w` pixels of `ch`
    /// channels each) into row `at` of a panel, through the norm if there is one.
    #[allow(clippy::too_many_arguments)]
    fn band(&self, rec: &mut Rec, x: &wgpu::Buffer, r0: usize, rows: usize, w: usize, ch: usize, norm: Option<&SvNorm<'_>>, out: &wgpu::Buffer, at: usize) -> Res<()> {
        let row = w * ch / 4;
        let (gw, gb, flags) = match norm {
            Some(n) => (vec_buf(self.c, self.model, n.w, ch)?, vec_buf(self.c, self.model, n.b, ch)?, 1 | (n.silu as u32) << 1),
            None => return self.cast(rec, x, r0 * row, rows * row, ch, out, at * row),
        };
        let u = zi::ubuf(self.c, &[(rows * row) as u32, (r0 * row) as u32, (at * row) as u32, ch as u32, flags, 0, 0, 0]);
        rec.k("svv_band", BAND_SRC, "svv_band", &[x, &self.stat, &gw, &gb, out, &u], grid1(rows * row))
    }

    #[allow(clippy::too_many_arguments)]
    fn cast(&self, rec: &mut Rec, x: &wgpu::Buffer, src: usize, n: usize, ch: usize, out: &wgpu::Buffer, dst: usize) -> Res<()> {
        let u = zi::ubuf(self.c, &[n as u32, src as u32, dst as u32, ch as u32, 0, 0, 0, 0]);
        rec.k("svv_band", BAND_SRC, "svv_band", &[x, &self.none, &self.none, &self.none, out, &u], grid1(n))
    }

    /// `rows` rows of the operand panel at row `at`: copied from row `from`,
    /// or zeros.
    fn edge(&self, rec: &mut Rec, from: Option<usize>, at: usize, rows: usize, w: usize, ch: usize) -> Res<()> {
        let row = w * ch / 4;
        let u = zi::ubuf(self.c, &[(rows * row) as u32, (from.unwrap_or(0) * row) as u32, (at * row) as u32, from.is_none() as u32]);
        rec.k("svv_edge", EDGE_SRC, "svv_edge", &[&self.xn, &u], grid1(rows * row))
    }

    fn bias(&self, rec: &mut Rec, x: &wgpu::Buffer, b: &wgpu::Buffer, m: usize, ch: usize) -> Res<()> {
        let u = zi::ubuf(self.c, &[(m * ch / 4) as u32, (ch / 4) as u32, 0, 0]);
        rec.k("svv_bias", VBIAS_SRC, "svv_bias", &[x, b, &u], grid1(m * ch / 4))
    }

    /// A 3x3 convolution with what goes in front of it, band after band: the
    /// operand panel holds a band's rows between the last row of the band
    /// above (still in the panel from its own turn, so that a convolution may
    /// write over what it reads) and the first of the band below.
    fn conv(&self, rec: &mut Rec, v: &SvConv<'_>, s: &SvStep<'_>, ch: usize) -> Res<()> {
        let c = self.c;
        let cv = vconv_buf(c, self.model, v.w, v.b, v.ic, v.oc, 3)?;
        if cv.cin_p != ch {
            return err("a convolution of the wrong width");
        }
        if v.norm.is_some() {
            self.stats(rec, s.src, s.h, s.w, ch)?;
        }
        let up = v.up.map(|(w, b)| vconv_buf(c, self.model, w, b, ch, 4 * ch, 1)).transpose()?;
        let nb = self.cut.bands();
        let (_, ow) = out_hw(s);
        let mut above = 0;
        for b in 0..nb {
            let (src, dst) = (&self.arr[s.src][b], &self.arr[s.dst][b]);
            let below = self.arr[s.src].get(b + 1).filter(|_| b + 1 < nb);
            let rows = self.cut.rows(b, s.h).1;
            if v.down {
                // two rows of the image a row, and the one under them
                self.band(rec, src, 0, rows, s.w, ch, None, &self.xn, 0)?;
                match below {
                    Some(n) => self.band(rec, n, 0, 1, s.w, ch, None, &self.xn, rows)?,
                    None => self.edge(rec, None, rows, 1, s.w, ch)?,
                }
                let m = rows / 2 * ow;
                rec.conv(7, mp_of(m), cv.cout_p, 9 * ch, cv.cout_p, [ow as u32, (rows / 2 + 1) as u32, ch as u32], &cv.plane, &self.xn, dst)?;
                self.bias(rec, dst, &cv.bias, m, cv.cout_p)?;
                continue;
            }
            let orows = if up.is_some() { 2 * rows } else { rows };
            self.edge(rec, (b > 0).then_some(above), 0, 1, ow, ch)?;
            if let Some(uc) = &up {
                self.band(rec, src, 0, rows, s.w, ch, None, &self.op, 0)?;
                if let Some(n) = below {
                    self.band(rec, n, 0, 1, s.w, ch, None, &self.op, rows)?;
                }
                let m = (rows + below.is_some() as usize) * s.w;
                rec.gemm(mp_of(m), 4 * ch, ch, 4 * ch, Epi::F16, &uc.plane, &self.op, &self.aux)?;
                let n = (orows + below.is_some() as usize) * ow * ch / 4;
                let u = zi::ubuf(c, &[n as u32, ow as u32, ch as u32, (ow * ch / 4) as u32]);
                rec.k("svv_pixshuf", PIXSHUF_SRC, "svv_pixshuf", &[&self.aux, &uc.bias, &self.xn, &u], grid1(n))?;
            } else {
                self.band(rec, src, 0, rows, s.w, ch, v.norm.as_ref(), &self.xn, 1)?;
                if let Some(n) = below {
                    self.band(rec, n, 0, 1, s.w, ch, v.norm.as_ref(), &self.xn, rows + 1)?;
                }
            }
            if below.is_none() {
                self.edge(rec, None, orows + 1, 1, ow, ch)?;
            }
            above = orows;
            let m = orows * ow;
            rec.conv(8, mp_of(m), cv.cout_p, 9 * ch, cv.cout_p, [ow as u32, (orows + 2) as u32, ch as u32], &cv.plane, &self.xn, dst)?;
            self.bias(rec, dst, &cv.bias, m, cv.cout_p)?;
        }
        Ok(())
    }

    /// The mid block's attention: the frame's q, k and v whole, the scores a
    /// run of rows at a time.
    fn attn(&self, rec: &mut Rec, a: &SvAttn<'_>, s: &SvStep<'_>) -> Res<()> {
        let c = self.c;
        let (cc, m) = (s.c, s.h * s.w);
        let mp = mp_of(m);
        self.stats(rec, s.src, s.h, s.w, cc)?;
        // the last band's products read up to a tile past its rows
        let half = |what: &str| zi::sbuf(c, ((mp + 128) * cc * 2) as u64, what);
        let (xn, q16, k16, vt16) = (half("sv_vax"), half("sv_vq"), half("sv_vk"), half("sv_vvt"));
        let o32 = zi::sbuf(c, (mp * cc * 4) as u64, "sv_vo32");
        for b in 0..self.cut.bands() {
            let (r0, rows) = self.cut.rows(b, s.h);
            self.band(rec, &self.arr[s.src][b], 0, rows, s.w, cc, Some(&a.norm), &xn, r0)?;
        }
        let conv = |(w, b): (&[f32], &[f32])| vconv_buf(c, self.model, w, b, cc, cc, 1);
        let (aq, ak, av, ao) = (conv(a.q)?, conv(a.k)?, conv(a.v)?, conv(a.o)?);
        // a panel of the product with its bias, zeros past the frame
        let cast = |rec: &mut Rec, b: &wgpu::Buffer, out: &wgpu::Buffer| {
            let u = zi::ubuf(c, &[m as u32, mp as u32, cc as u32, 1]);
            rec.k("zv_cast", zi::VAE_CAST_SRC, "vae_cast", &[&o32, b, out, &u], grid1(mp * cc / 4))
        };
        for (p, out) in [(&aq, &q16), (&ak, &k16)] {
            rec.gemm(mp, cc, cc, cc, Epi::F32, &p.plane, &xn, &o32)?;
            cast(rec, &p.bias, out)?;
        }
        // v with its rows as columns; its bias goes onto the output, since a
        // row of weights sums to one
        let args = |m: usize, n: usize, k: usize, arow: usize, oscale: f32| MmArgs { m: m as u32, n: n as u32, k: k as u32, ldo: n as u32, ocol: 0, arow: arow as u32, oscale, conv: [0; 3] };
        rec.mm(zi::default_cfg(Epi::F16), &args(cc, mp, cc, 0, 1.0), &xn, &av.plane, (&vt16, 0, 0))?;
        let scale = 1.0f32 / (cc as f32).sqrt();
        let rows = att_rows(mp);
        let sc = zi::sbuf(c, (rows * mp * 4) as u64, "sv_vsc");
        let pr = zi::sbuf(c, (rows * mp * 2) as u64, "sv_vpr");
        let g = zi::default_cfg(Epi::F32);
        for q0 in (0..mp).step_by(rows) {
            let rq = rows.min(mp - q0);
            rec.mm(g, &args(rq, mp, cc, q0, scale), &k16, &q16, (&sc, 0, 0))?;
            let u = zi::ubuf(c, &[mp as u32, m as u32, 0, 0]);
            rec.k("zv_softmax", zi::VAE_SOFTMAX_SRC, "vae_softmax", &[&sc, &pr, &u], (rq.min(65535) as u32, rq.div_ceil(65535) as u32, 1))?;
            rec.mm(g, &args(rq, cc, mp, 0, 1.0), &vt16, &pr, (&o32, (q0 * cc * 4) as u64, (rq * cc * 4) as u64))?;
        }
        cast(rec, &av.bias, &xn)?;
        for b in 0..self.cut.bands() {
            let (r0, r) = self.cut.rows(b, s.h);
            let dst = &self.arr[s.dst][b];
            rec.mm(g, &args(mp_of(r * s.w), cc, cc, r0 * s.w, 1.0), &ao.plane, &xn, (dst, 0, 0))?;
            self.bias(rec, dst, &ao.bias, r * s.w, cc)?;
        }
        Ok(())
    }
}

/// One VAE half on the card: the result [c][h][w] planar f32 and its
/// (c, h, w). Nothing is kept between calls but the weight planes.
///
/// The activations lie in two arrays (`seedvr2_plan`), each cut into bands of
/// whole rows no larger than a binding takes; the panels hold a band each, so
/// what a frame needs beside its two arrays does not grow with it.
fn run_vae(c: &Ctx, ops: &[SvVaeOp<'_>], model: usize, x: &[f32], c0: usize, h0: usize, w0: usize, out: &mut Vec<f32>) -> Res<(usize, usize, usize)> {
    if x.len() != c0 * h0 * w0 {
        return err("a VAE input of the wrong shape");
    }
    let p = plan(ops, c0, h0, w0)?;
    let lds = widths(&p, c0)?;
    let hl = p.steps.iter().map(|s| s.h.min(out_hw(s).0)).min().unwrap_or(h0);
    if p.steps.iter().any(|s| !s.h.is_multiple_of(hl) || !out_hw(s).0.is_multiple_of(hl)) {
        return err("a frame whose rows do not halve");
    }
    let lim = c.device.limits();
    let maxb = lim.max_storage_buffer_binding_size.min(lim.max_buffer_size);
    let cap = std::env::var("CMF_SEEDVR2_BAND_MB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(BAND, |v| v << 20).min(maxb);
    let at = |lat: usize| needs(&p, &lds, c0, (h0, w0), Cut { hl, lat });
    let (mut lo, mut hi) = (1, hl);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if at(mid).largest() <= cap {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let cut = Cut { hl, lat: lo };
    let n = at(lo);
    let att = att_bytes(&p);
    if n.largest() > maxb || (p.attn_px + 128) as u64 * (p.attn / p.attn_px.max(1)) as u64 * 4 > maxb {
        return err("a VAE tensor over the binding limit");
    }
    let nb = cut.bands();
    let tallest = p.steps.iter().map(|s| cut.most(s.h) * s.w).max().unwrap_or(0);
    // two chunks at a time keep a band's part of the sums where a binding may start
    let chunks = tallest.div_ceil(GN_ROWS).next_multiple_of(2);
    let (oa, oc, oh, ow) = p.out;
    let io = (x.len() * 4 + oc * cut.most(oh) * ow * 4) as u64;
    let need = (n.arr[0] + n.arr[1]) * nb as u64 + n.xn + n.aux + n.op + att + io + (nb * GROUPS * chunks * 4) as u64;
    make_room(c, model, need + convs_missing(&p)? + (64 << 20), Kept::Convs)?;

    let osc = c.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let vsc = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let run = || -> Res<Vec<wgpu::Buffer>> {
        let bands = |bytes: u64| (0..nb).map(|_| zi::sbuf(c, bytes, "sv_varr")).collect::<Vec<_>>();
        let t = Half {
            c,
            model,
            cut,
            arr: [bands(n.arr[0]), bands(n.arr[1])],
            xn: zi::sbuf(c, n.xn, "sv_vxn"),
            aux: zi::sbuf(c, n.aux, "sv_vaux"),
            op: zi::sbuf(c, n.op, "sv_vop"),
            stat: zi::sbuf(c, 4096, "sv_vstat"),
            part: zi::sbuf(c, (nb * GROUPS * chunks * 4) as u64, "sv_vpart"),
            chunks,
            none: zi::sbuf(c, 64, "sv_vnone"),
        };
        let mut rec = Rec::new(c);
        let xin = zi::sbuf_init(c, bytemuck::cast_slice(x), "sv_vxin");
        for b in 0..nb {
            let (r0, rows) = cut.rows(b, h0);
            let ld = c0.next_multiple_of(32);
            let u = zi::ubuf(c, &[(rows * w0) as u32, (r0 * w0) as u32, (h0 * w0) as u32, ld as u32, c0 as u32, 0, 0, 0]);
            rec.k("svv_in", VIN_SRC, "svv_in", &[&xin, &t.arr[0][b], &u], grid1(rows * w0 * ld))?;
        }
        for (s, &(r, wr)) in p.steps.iter().zip(&lds) {
            match &s.work {
                SvWork::Conv(v) => t.conv(&mut rec, v, s, r)?,
                SvWork::Attn(a) => t.attn(&mut rec, a, s)?,
                SvWork::Point { w, b, oc } => {
                    let cv = vconv_buf(c, model, w, b, r, *oc, 1)?;
                    for k in 0..nb {
                        let m = cut.rows(k, s.h).1 * s.w;
                        let dst = &t.arr[s.dst][k];
                        t.cast(&mut rec, &t.arr[s.src][k], 0, m * r / 4, r, &t.xn, 0)?;
                        rec.gemm(mp_of(m), wr, r, wr, Epi::F32, &cv.plane, &t.xn, dst)?;
                        t.bias(&mut rec, dst, &cv.bias, m, wr)?;
                    }
                }
                SvWork::Add { via, .. } => {
                    let cv = via.map(|(w, b)| vconv_buf(c, model, w, b, r, wr, 1)).transpose()?;
                    for k in 0..nb {
                        let m = cut.rows(k, s.h).1 * s.w;
                        let (src, dst) = (&t.arr[s.src][k], &t.arr[s.dst][k]);
                        let (from, b) = match &cv {
                            Some(cv) => {
                                t.cast(&mut rec, src, 0, m * r / 4, r, &t.xn, 0)?;
                                rec.gemm(mp_of(m), wr, r, wr, Epi::F32, &cv.plane, &t.xn, &t.aux)?;
                                (&t.aux, &cv.bias)
                            }
                            None => (src, &t.none),
                        };
                        let u = zi::ubuf(c, &[(m * wr / 4) as u32, (wr / 4) as u32, cv.is_some() as u32, 0]);
                        rec.k("svv_add", VADD_SRC, "svv_add", &[from, dst, b, &u], grid1(m * wr / 4))?;
                    }
                }
            }
            rec.split();
        }
        let ld = oc.next_multiple_of(128);
        let obs: Vec<wgpu::Buffer> = (0..nb).map(|b| zi::sbuf(c, (oc * cut.rows(b, oh).1 * ow * 4) as u64, "sv_vout")).collect();
        for (b, ob) in obs.iter().enumerate() {
            let m = cut.rows(b, oh).1 * ow;
            let u = zi::ubuf(c, &[m as u32, ld as u32, oc as u32, 0]);
            rec.k("svv_out", VOUT_SRC, "svv_out", &[&t.arr[oa][b], ob, &u], grid1(m))?;
        }
        rec.submit();
        zi::wait(c);
        Ok(obs)
    };
    let done = run();
    let (bad, full) = (pollster::block_on(vsc.pop()), pollster::block_on(osc.pop()));
    if let Some(e) = full {
        return Err(format!("the VAE's buffers do not fit the card: {e}"));
    }
    if let Some(e) = bad {
        return Err(format!("the VAE failed on the device: {e}"));
    }
    let obs = done?;
    let mut res = vec![0f32; oc * oh * ow];
    for (b, ob) in obs.iter().enumerate() {
        let (r0, rows) = cut.rows(b, oh);
        let raw = zi::read_bytes(c, ob, (oc * rows * ow * 4) as u64).ok_or("the VAE's readback")?;
        let v: &[f32] = bytemuck::cast_slice(&raw);
        if v.iter().any(|z| !z.is_finite()) {
            return err("the VAE came back with a value that is not finite");
        }
        for (ch, from) in v.chunks_exact(rows * ow).enumerate() {
            res[(ch * oh + r0) * ow..][..rows * ow].copy_from_slice(from);
        }
    }
    *out = res;
    Ok((oc, oh, ow))
}

/// One VAE half on the card. None: nothing was written and the caller runs
/// its host path.
pub(crate) fn vae(ops: &[SvVaeOp<'_>], model: usize, x: &[f32], c: usize, h: usize, w: usize) -> Option<(Vec<f32>, usize, usize, usize)> {
    if !enabled() {
        return None;
    }
    let ctx = zi::zctx()?;
    let _op = ctx.op_gate.enter();
    let _gate = ctx.mm_gate.lock().unwrap();
    let mut out: Vec<f32> = Vec::new();
    let dims = guarded(ctx, || run_vae(ctx, ops, model, x, c, h, w, &mut out))?;
    Some((out, dims.0, dims.1, dims.2))
}


