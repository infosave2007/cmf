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

struct Ent {
    buf: Arc<wgpu::Buffer>,
    bytes: u64,
}

struct SvState {
    model: usize,
    bytes: u64,
    mats: HashMap<(u64, usize), Ent>,
    vecs: HashMap<(u64, usize), Ent>,
    convs: HashMap<(u64, usize), Arc<VConvEnt>>,
    cbytes: u64,
    /// Weight bytes written but not yet submitted: `queue.write_buffer` keeps
    /// its staging copy until the next submit, and a 7B stack uploads 15 GiB
    /// inside one recording.
    staged: u64,
}

impl SvState {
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
    if let Ok(mut g) = SV.lock() {
        *g = None;
    }
}

/// Whether this backend has a SeedVR2 device path at all.
pub(crate) fn available() -> bool {
    enabled() && zi::zctx().is_some()
}

/// A weight matrix as an f16 plane, the tensor cores' tile padding applied
/// (rows to 128, columns to 32) when the container's own shape does not
/// already line up. `bytes` is the row-major `[rows][cols]` f16 source.
fn mat_buf(c: &Ctx, model: usize, m: &SvMat<'_>) -> Res<Arc<wgpu::Buffer>> {
    let n = m.rows * m.cols;
    if m.rows == 0 || m.cols == 0 || m.bytes.len() != n * 2 {
        return err("a weight matrix whose bytes do not match its shape");
    }
    let rows_p = m.rows.next_multiple_of(128);
    let cols_p = m.cols.next_multiple_of(32);
    let bytes_p = rows_p * cols_p * 2;
    let key = (m.key, n);
    {
        let mut g = SV.lock().map_err(|_| "the weight cache lock")?;
        if let Some(st) = g.as_mut() {
            if st.model != model {
                *g = None;
            } else if let Some(e) = st.mats.get(&key) {
                return Ok(e.buf.clone());
            }
        }
    }
    let buf = if rows_p == m.rows && cols_p == m.cols {
        zi::sbuf_init(c, m.bytes, "sv_plane")
    } else {
        let mut p = vec![0u16; rows_p * cols_p];
        for r in 0..m.rows {
            let src = &m.bytes[r * m.cols * 2..(r + 1) * m.cols * 2];
            let dst = &mut p[r * cols_p..r * cols_p + m.cols];
            for (i, v) in dst.iter_mut().enumerate() {
                *v = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
            }
        }
        zi::sbuf_init(c, bytemuck::cast_slice(&p), "sv_plane")
    };
    let buf = Arc::new(buf);
    let mut g = SV.lock().map_err(|_| "the weight cache lock")?;
    let st = g.get_or_insert_with(|| SvState { model, bytes: 0, mats: HashMap::new(), vecs: HashMap::new(), convs: HashMap::new(), cbytes: 0, staged: 0 });
    st.bytes += bytes_p as u64;
    st.mats.insert(key, Ent { buf: buf.clone(), bytes: bytes_p as u64 });
    st.staged += bytes_p as u64;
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
                return Ok(e.buf.clone());
            }
        }
    }
    let mut data = vec![0f32; len];
    data[..v.len()].copy_from_slice(v);
    let buf = Arc::new(zi::sbuf_init(c, bytemuck::cast_slice(&data), "sv_vec"));
    let mut g = SV.lock().map_err(|_| "the weight cache lock")?;
    let st = g.get_or_insert_with(|| SvState { model, bytes: 0, mats: HashMap::new(), vecs: HashMap::new(), convs: HashMap::new(), cbytes: 0, staged: 0 });
    st.bytes += (len * 4) as u64;
    st.vecs.insert(key, Ent { buf: buf.clone(), bytes: (len * 4) as u64 });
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
  let row = wid.x;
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
const QKG_SRC: &str = r#"
enable f16;
struct QP { dim: u32, dmp: u32, pairs: u32, rope: u32, _a: u32, _b: u32, _c: u32, _d: u32 };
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
  let drow = mdst[wid.x];
  let srow = msrc[wid.x];
  let ldw = 3u * p.dmp / 4u;
  let dw = p.dim / 4u;
  let cw = h * 32u + lane;
  let qv = src[srow * ldw + cw];
  let kv = src[srow * ldw + dw + cw];
  let vv = src[srow * ldw + 2u * dw + cw];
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

/// The windowed flash attention: one workgroup (8 query rows, a lane per
/// four head dimensions) per tile of every window segment its x index
/// reaches; f32 online softmax, scale 1/sqrt(128).
const FLASH_SRC: &str = r#"
enable f16;
struct FP { d: u32, scale: f32, nwin: u32, _a: u32, _b: u32, _c: u32, _d: u32, _e: u32 };
@group(0) @binding(0) var<storage, read> qkv: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> cu: array<u32>;
@group(0) @binding(2) var<storage, read_write> outp: array<f32>;
@group(0) @binding(3) var<uniform> p: FP;
var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256)
fn sv_flash(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  let tx = wid.x;
  let h = wid.y;
  let r = tid / 32u;
  let lane = tid % 32u;
  let d = p.d;
  let ld4 = 3u * d / 4u;
  let kw = d / 4u;
  let hw = h * 32u;
  for (var w = 0u; w < p.nwin; w = w + 1u) {
    let s0 = cu[w];
    let s1 = cu[w + 1u];
    let len = s1 - s0;
    let q0 = tx * 8u + r;
    let valid = q0 < len;
    var q = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    if (valid) {
      let qv = qkv[(s0 + q0) * ld4 + hw + lane];
      q[0] = f32(qv.x);
      q[1] = f32(qv.y);
      q[2] = f32(qv.z);
      q[3] = f32(qv.w);
    }
    var m = -1.0e30;
    var ls = 0.0;
    var acc = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    for (var j = 0u; j < len; j = j + 1u) {
      let kbase = (s0 + j) * ld4 + hw + lane;
      let kv = qkv[kbase + kw];
      sh[tid] = q[0] * f32(kv.x) + q[1] * f32(kv.y) + q[2] * f32(kv.z) + q[3] * f32(kv.w);
      workgroupBarrier();
      var st = 16u;
      loop {
        if (st == 0u) { break; }
        if (lane < st) { sh[r * 32u + lane] = sh[r * 32u + lane] + sh[r * 32u + lane + st]; }
        workgroupBarrier();
        st = st >> 1u;
      }
      let sc = sh[r * 32u] * p.scale;
      workgroupBarrier();
      let mn = max(m, sc);
      let alpha = exp(m - mn);
      let pv = exp(sc - mn);
      ls = ls * alpha + pv;
      m = mn;
      let vv = qkv[kbase + 2u * kw];
      acc[0] = acc[0] * alpha + pv * f32(vv.x);
      acc[1] = acc[1] * alpha + pv * f32(vv.y);
      acc[2] = acc[2] * alpha + pv * f32(vv.z);
      acc[3] = acc[3] * alpha + pv * f32(vv.w);
    }
    if (valid) {
      let inv = 1.0 / ls;
      let ob = (s0 + q0) * d + h * 128u + lane * 4u;
      outp[ob] = acc[0] * inv;
      outp[ob + 1u] = acc[1] * inv;
      outp[ob + 2u] = acc[2] * inv;
      outp[ob + 3u] = acc[3] * inv;
    }
  }
}
"#;

/// The attention output back into a stream's pixel order: mode 0 takes the
/// video rows through the per-pixel map, mode 1 averages the text rows over
/// the windows; written f16 into the next GEMM's panel (`[rows][dmp]`, the
/// padding rows and columns zeroed).
const GATH_SRC: &str = r#"
enable f16;
struct GP { mode: u32, rows: u32, real: u32, dim: u32, dmp: u32, nwin: u32, invn: f32, ldatt: u32 };
@group(0) @binding(0) var<storage, read> att: array<f32>;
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
  var v = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  if (row < p.real) {
    if (p.mode == 0u) {
      let src = map[row] * p.ldatt;
      for (var u = 0u; u < 4u; u = u + 1u) {
        if (c0 + u < p.dim) { v[u] = att[src + c0 + u]; }
      }
    } else {
      for (var w = 0u; w < p.nwin; w = w + 1u) {
        let base = (cu[w] + vl[w] + row) * p.ldatt;
        for (var u = 0u; u < 4u; u = u + 1u) {
          if (c0 + u < p.dim) { v[u] = v[u] + att[base + c0 + u] * p.invn; }
        }
      }
    }
  }
  outp[idx] = vec2<u32>(pack2x16float(vec2<f32>(v[0], v[1])), pack2x16float(vec2<f32>(v[2], v[3])));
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
}

impl Rec<'_> {
    fn k(&mut self, key: &str, src: &str, entry: &str, bufs: &[&wgpu::Buffer], grid: (u32, u32, u32)) -> Res<()> {
        let pipe = zi::pipeline(self.c, key, src, entry).ok_or("the kernel pipeline")?;
        let bg = zi::bg(self.c, &pipe, bufs);
        self.calls.push(Class::Io, Call { pipe, bg, grid });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(&mut self, m: usize, n: usize, k: usize, ldo: usize, epi: Epi, plane: &wgpu::Buffer, act: &wgpu::Buffer, out: &wgpu::Buffer) -> Res<()> {
        let g = zi::default_cfg(epi);
        let a = MmArgs { m: m as u32, n: n as u32, k: k as u32, ldo: ldo as u32, ocol: 0, arow: 0, oscale: 1.0, conv: [0; 3] };
        let mc = zi::mm_call(self.c, g, &a, plane, act, out).ok_or("a GEMM of this shape")?;
        self.calls.push_mm(Class::Io, mc);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&mut self, mode: u32, m: usize, n: usize, k: usize, ldo: usize, conv: [u32; 3], plane: &wgpu::Buffer, act: &wgpu::Buffer, out: &wgpu::Buffer) -> Res<()> {
        let g = MmCfg { conv: mode, ..zi::default_cfg(Epi::F32) };
        let a = MmArgs { m: m as u32, n: n as u32, k: k as u32, ldo: ldo as u32, ocol: 0, arow: 0, oscale: 1.0, conv };
        if !a.n.is_multiple_of(g.bn) || !a.k.is_multiple_of(g.bk) {
            return err("a convolution of this shape");
        }
        let mc = zi::mm_call(self.c, g, &a, plane, act, out).ok_or("a convolution of this shape")?;
        self.calls.push_mm(Class::Io, mc);
        Ok(())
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
    max_tiles: usize,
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
    rec.k("sv_norm", NORM_SRC, "sv_norm", &[x, zero, mods, xn, &u], (rows_p as u32, 1, 1))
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
) -> Res<()> {
    let u = zi::ubuf(rec.c, &[dim as u32, dim as u32, pairs as u32, rope, 0, 0, 0, 0]);
    rec.k("sv_qkg", QKG_SRC, "sv_qkg", &[src, md, ms, cos, sin, nq, nk, dst, &u], (n as u32, heads as u32, 1))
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
/// gated residual.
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
    dim: usize,
    ff: usize,
    flags: u32,
    moff: usize,
) -> Res<()> {
    let model = job.model;
    norm_k(rec, x, xn, zero, mods, rows_real, rows_p, dim, flags, moff)?;
    let p_in = mat_buf(c, model, &s.mlp_in)?;
    rec.gemm(rows_p, ff, dim, ff, Epi::F16, &p_in, xn, h)?;
    if job.swiglu {
        let pm = s.mlp_gate.as_ref().ok_or("a SwiGLU stream without its gate")?;
        let p_gate = mat_buf(c, model, pm)?;
        rec.gemm(rows_p, ff, dim, ff, Epi::F16, &p_gate, xn, g)?;
    }
    let b_in = opt_vec(c, model, s.mlp_in_b, ff)?;
    let (bb, hasb) = match &b_in {
        Some(b) => (b.as_ref(), 1u32),
        None => (zero, 0u32),
    };
    let u = zi::ubuf(rec.c, &[(rows_p * ff) as u32, ff as u32, job.swiglu as u32, hasb, ff as u32, 0, 0, 0]);
    rec.k("sv_act", ACT_SRC, "sv_act", &[h, g, bb, xa, &u], grid1(rows_p * ff / 4))?;
    let p_out = mat_buf(c, model, &s.mlp_out)?;
    rec.gemm(rows_p, dim, ff, dim, Epi::F32, &p_out, xa, y)?;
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
    // The planes' bytes (unique keys) and this stack's activations, against
    // the adapter's weight budget before anything is uploaded.
    let mut keys: HashMap<(u64, usize), u64> = HashMap::new();
    for b in job.blocks.iter() {
        for s in std::iter::once(&b.vid).chain(b.txt.as_ref()) {
            for m in [&s.qkv, &s.out, &s.mlp_in, &s.mlp_out].into_iter().chain(s.mlp_gate.as_ref()) {
                let n = m.rows * m.cols;
                let bytes = (m.rows.next_multiple_of(128) * m.cols.next_multiple_of(32) * 2) as u64;
                keys.entry((m.key, n)).or_insert(bytes);
            }
        }
    }
    let planes: u64 = keys.values().sum();
    let (w2, f2) = (dim as u64 * 2, ff as u64 * 2);
    let act: u64 = (n_v as u64 * dim as u64 * 4 + n_t as u64 * dim as u64 * 4)
        + (nv_p as u64 * w2 + nt_p as u64 * w2) * 2
        + (nv_p as u64 * f2 + nt_p as u64 * f2) * (if job.swiglu { 4 } else { 2 })
        + (nv_p as u64 * 3 * w2 + nt_p as u64 * 3 * w2)
        + cat_max as u64 * 3 * w2
        + cat_max as u64 * dim as u64 * 4
        + (nv_p as u64 * dim as u64 * 4 + nt_p as u64 * dim as u64 * 4);
    let cached_other: u64 = {
        let g = SV.lock().map_err(|_| "the weight cache lock")?;
        match g.as_ref() {
            Some(st) if st.model == model => st
                .mats
                .iter()
                .filter(|(k, _)| !keys.contains_key(k))
                .map(|(_, e)| e.bytes)
                .sum::<u64>()
                + st.vecs.values().map(|e| e.bytes).sum::<u64>()
                + st.cbytes,
            _ => 0,
        }
    };
    if cached_other.saturating_add(planes).saturating_add(act).saturating_add(64 << 20) > c.vram_budget {
        return Err(format!(
            "the stack needs {} MB of planes and {} MB of activations, over the card's {} MB budget",
            (cached_other + planes) >> 20,
            act >> 20,
            c.vram_budget >> 20
        ));
    }
    let lim = c.device.limits();
    let maxb = lim.max_storage_buffer_binding_size.min(lim.max_buffer_size);
    if cat_max as u64 * 3 * w2 > maxb || nv_p as u64 * dim as u64 * 4 > maxb {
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
    let osc = c.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let zero = zi::sbuf(c, 64, "sv_zero");
    let mods = zi::sbuf_init(c, bytemuck::cast_slice(&mvec), "sv_mods");
    let xb = zi::sbuf(c, (n_v * dim * 4) as u64, "sv_x");
    let tb = zi::sbuf(c, (n_t * dim * 4) as u64, "sv_t");
    let xn_v = zi::sbuf(c, (nv_p * dim * 2) as u64, "sv_xn_v");
    let xn_t = zi::sbuf(c, (nt_p * dim * 2) as u64, "sv_xn_t");
    let xa_v = zi::sbuf(c, (nv_p * ff * 2) as u64, "sv_xa_v");
    let xa_t = zi::sbuf(c, (nt_p * ff * 2) as u64, "sv_xa_t");
    let qkv_v = zi::sbuf(c, (nv_p * 3 * dim * 2) as u64, "sv_qkv_v");
    let qkv_t = zi::sbuf(c, (nt_p * 3 * dim * 2) as u64, "sv_qkv_t");
    let qkv_w = zi::sbuf(c, (cat_max * 3 * dim * 2) as u64, "sv_qkv_w");
    let att = zi::sbuf(c, (cat_max * dim * 4) as u64, "sv_att");
    let y_v = zi::sbuf(c, (nv_p * dim * 4) as u64, "sv_y_v");
    let y_t = zi::sbuf(c, (nt_p * dim * 4) as u64, "sv_y_t");
    let h_v = zi::sbuf(c, (nv_p * ff * 2) as u64, "sv_h_v");
    let g_v = zi::sbuf(c, if job.swiglu { (nv_p * ff * 2) as u64 } else { 64 }, "sv_g_v");
    let h_t = zi::sbuf(c, (nt_p * ff * 2) as u64, "sv_h_t");
    let g_t = zi::sbuf(c, if job.swiglu { (nt_p * ff * 2) as u64 } else { 64 }, "sv_g_t");
    if let Some(e) = pollster::block_on(osc.pop()) {
        return Err(format!("the stack's buffers do not fit the card: {e:?}"));
    }
    c.queue.write_buffer(&xb, 0, bytemuck::cast_slice(job.x));
    c.queue.write_buffer(&tb, 0, bytemuck::cast_slice(job.t));

    let mut rec = Rec { c, calls: ZCalls::default() };
    let scale = 1.0f32 / 128f32.sqrt();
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
        rec.gemm(nv_p, 3 * dim, dim, 3 * dim, Epi::F16, &pq, &xn_v, &qkv_v)?;
        let qb = opt_vec(c, model, vid.qkv_b, 3 * dim)?;
        bias16_k(&mut rec, &qkv_v, qb.as_ref(), &zero, n_v, 3 * dim, 3 * dim)?;
        let pqt = mat_buf(c, model, &ts.qkv)?;
        rec.gemm(nt_p, 3 * dim, dim, 3 * dim, Epi::F16, &pqt, &xn_t, &qkv_t)?;
        let qbt = opt_vec(c, model, ts.qkv_b, 3 * dim)?;
        bias16_k(&mut rec, &qkv_t, qbt.as_ref(), &zero, n_t, 3 * dim, 3 * dim)?;
        let nq_v = vec_buf(c, model, vid.nq, 128)?;
        let nk_v = vec_buf(c, model, vid.nk, 128)?;
        qkg_k(&mut rec, &qkv_v, &qkv_w, &pd.gv_dst, &pd.gv_src, pd.gv_len, &pd.cos, &pd.sin, 1, &nq_v, &nk_v, dim, pairs, heads)?;
        let nq_t = vec_buf(c, model, ts.nq, 128)?;
        let nk_t = vec_buf(c, model, ts.nk, 128)?;
        let (tcos, tsin, trope) = match &pd.tcos {
            Some((a, b)) => (a, b, 1u32),
            None => (&zero, &zero, 0u32),
        };
        qkg_k(&mut rec, &qkv_t, &qkv_w, &pd.gt_dst, &pd.gt_src, pd.gt_len, tcos, tsin, trope, &nq_t, &nk_t, dim, pairs, heads)?;
        if pd.max_tiles > 65535 || heads > 65535 {
            return err("a window grid over the dispatch limit");
        }
        let u = zi::ubuf(c, &[dim as u32, scale.to_bits(), pd.nwin as u32, 0, 0, 0, 0, 0]);
        rec.k("sv_flash", FLASH_SRC, "sv_flash", &[&qkv_w, &pd.cu, &att, &u], (pd.max_tiles as u32, heads as u32, 1))?;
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
        mlp_stream(&mut rec, c, job, vid, &xb, &xn_v, &xa_v, &h_v, &g_v, &y_v, &mods, &zero, n_v, nv_p, dim, ff, 2, vo + 3 * dim)?;
        if skip {
            gres_k(&mut rec, &tb, &zero, &mods, None, &zero, n_t, dim, dim, 1, 0, 0)?;
        } else {
            mlp_stream(&mut rec, c, job, ts, &tb, &xn_t, &xa_t, &h_t, &g_t, &y_t, &mods, &zero, n_t, nt_p, dim, ff, 2, to + 3 * dim)?;
        }
    }
    let vsc = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut enc = c.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        rec.calls.record(&mut pass, None);
    }
    c.queue.submit(Some(enc.finish()));
    zi::wait(c);
    if let Some(e) = pollster::block_on(vsc.pop()) {
        return Err(format!("the transformer stack failed on the device: {e:?}"));
    }
    let raw = zi::read_bytes(c, &xb, (n_v * dim * 4) as u64).ok_or("the video stream's readback")?;
    let v: &[f32] = bytemuck::cast_slice(&raw);
    if v.iter().any(|x| !x.is_finite()) {
        return err("the video stream came back with a value that is not finite");
    }
    job.x.copy_from_slice(v);
    let raw = zi::read_bytes(c, &tb, (n_t * dim * 4) as u64).ok_or("the text stream's readback")?;
    let v: &[f32] = bytemuck::cast_slice(&raw);
    if v.iter().any(|x| !x.is_finite()) {
        return err("the text stream came back with a value that is not finite");
    }
    job.t.copy_from_slice(v);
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
    let mut max_tiles = 0usize;
    for w in 0..nwin {
        let len = (p.cu[w + 1] - p.cu[w]) as usize;
        max_tiles = max_tiles.max(len.div_ceil(8));
    }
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
        max_tiles,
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
    match run_dit(c, job) {
        Ok(()) => true,
        Err(e) => {
            eprintln!("seedvr2 wgpu: {e}");
            let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
            false
        }
    }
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

fn vconv_buf(c: &Ctx, model: usize, w: &[f32], b: &[f32], ic: usize, oc: usize, k: usize) -> Res<Arc<VConvEnt>> {
    let kk = k * k;
    if (k != 1 && k != 3) || ic == 0 || oc == 0 || w.len() != oc * ic * kk || b.len() != oc {
        return err("a convolution whose weights do not match its shape");
    }
    let cin_p = ic.next_multiple_of(32);
    let cout_p = oc.next_multiple_of(128);
    let key = (
        (w.as_ptr() as u64) ^ (b.as_ptr() as u64).rotate_left(21) ^ ((w.len() as u64) << 32),
        (oc << 20) | (ic << 4) | k,
    );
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
    let st = g.get_or_insert_with(|| SvState {
        model,
        bytes: 0,
        mats: HashMap::new(),
        vecs: HashMap::new(),
        convs: HashMap::new(),
        cbytes: 0,
        staged: 0,
    });
    st.cbytes += bytes;
    st.convs.insert(key, e.clone());
    st.staged += bytes;
    st.flush_staged(c);
    Ok(e)
}

/// x[i] vec4 copy (mode 0: dst = src) or add (mode 1: dst += src).
const VMOV_SRC: &str = r#"
struct MP { n: u32, mode: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: MP;
@compute @workgroup_size(256)
fn svv_mov(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 256u) + gid.x;
  if (i >= p.n) { return; }
  if (p.mode == 0u) { dst[i] = src[i]; } else { dst[i] = dst[i] + src[i]; }
}
"#;

/// Planar input [nch][m] f32 to NHWC f16 panel [mp][c] (zeros past the
/// channels and the rows).
const VIN_SRC: &str = r#"
struct IP { m: u32, mp: u32, c: u32, nch: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;
@group(0) @binding(2) var<uniform> p: IP;
@compute @workgroup_size(256)
fn svv_in(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let c2 = p.c / 2u;
  let idx = gid.y * (nwg.x * 256u) + gid.x;
  if (idx >= p.mp * c2) { return; }
  let row = idx / c2;
  let ch = (idx % c2) * 2u;
  var v = vec2<f32>(0.0);
  if (row < p.m) {
    if (ch < p.nch) { v.x = x[ch * p.m + row]; }
    if (ch + 1u < p.nch) { v.y = x[(ch + 1u) * p.m + row]; }
  }
  outp[idx] = pack2x16float(v);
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

/// The upsampler's pixel shuffle: the raw f16 panel [h*w][4c] (group g,
/// channel ch at g*c + ch), with the bias, into the f32 NHWC image at twice
/// the size: input pixel (ry, rx), group g = 2*gx + gy to output pixel
/// (2*ry + gx, 2*rx + gy).
const PIXSHUF_SRC: &str = r#"
enable f16;
struct PP { m: u32, ow: u32, win: u32, c: u32 };
@group(0) @binding(0) var<storage, read> raw: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> outp: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: PP;
@compute @workgroup_size(256)
fn svv_pixshuf(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let c4 = p.c / 4u;
  let idx = gid.y * (nwg.x * 256u) + gid.x;
  if (idx >= p.m * c4) { return; }
  let row = idx / c4;
  let ch = (idx % c4) * 4u;
  let oy = row / p.ow;
  let ox = row % p.ow;
  let g = (oy & 1u) * 2u + (ox & 1u);
  let ir = (oy / 2u) * p.win + (ox / 2u);
  let s = (ir * 4u * p.c + g * p.c + ch) / 4u;
  let v = raw[s];
  let lo = unpack2x16float(v.x);
  let hi = unpack2x16float(v.y);
  let bc = g * p.c + ch;
  outp[idx] = vec4<f32>(
    lo.x + b[bc],
    lo.y + b[bc + 1u],
    hi.x + b[bc + 2u],
    hi.y + b[bc + 3u]
  );
}
"#;

/// GroupNorm(32, affine) of x [mp][ch] f32 to the f16 panel [mp][ch], SiLU
/// when asked (the Z-Image decoder's kernels).
#[allow(clippy::too_many_arguments)]
fn gn_k(
    rec: &mut Rec,
    x: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    gw: &wgpu::Buffer,
    gb: &wgpu::Buffer,
    stat: &wgpu::Buffer,
    part: &wgpu::Buffer,
    dummy: &wgpu::Buffer,
    m: usize,
    mp: usize,
    ch: usize,
    silu: bool,
    out: &wgpu::Buffer,
) -> Res<()> {
    let g = GROUPS;
    if !ch.is_multiple_of(g) || !ch.is_multiple_of(4) || ch > 512 || g > 256 {
        return err("a norm width the kernel cannot take");
    }
    let cpg = ch / g;
    let nchunk = m.div_ceil(GN_ROWS).max(1);
    let hb = bias.is_some() as u32;
    let bb = bias.unwrap_or(dummy);
    for pass2 in [false, true] {
        let flags = hb | if pass2 { 4 } else { 0 };
        let u = zi::ubuf(rec.c, &[m as u32, ch as u32, cpg as u32, GN_ROWS as u32, nchunk as u32, flags, g as u32, 0]);
        rec.k("zv_gn_part", zi::VAE_GN_PART_SRC, "vae_gn_part", &[x, bb, stat, part, &u], (nchunk as u32, 1, 1))?;
        let u = zi::ubuf(rec.c, &[m as u32, ch as u32, cpg as u32, GN_ROWS as u32, nchunk as u32, flags, g as u32, GN_EPS.to_bits()]);
        rec.k("zv_gn_fin", zi::VAE_GN_FIN_SRC, "vae_gn_fin", &[part, stat, &u], (g as u32, 1, 1))?;
    }
    let flags = hb | if silu { 2 } else { 0 };
    let u = zi::ubuf(rec.c, &[m as u32, ch as u32, cpg as u32, 0, 0, flags, g as u32, mp as u32]);
    rec.k("zv_gn_apply", zi::VAE_GN_APPLY_SRC, "vae_gn_apply", &[x, bb, stat, gw, gb, out, &u], grid1(mp * ch / 4))
}

/// One element-wise combine (the Z-Image decoder's kernel): mode 0
/// x += h + hb, mode 2 x = h + hb.
#[allow(clippy::too_many_arguments)]
fn comb_k(rec: &mut Rec, x: &wgpu::Buffer, h: &wgpu::Buffer, hb: &wgpu::Buffer, dummy: &wgpu::Buffer, mode: u32, n: usize, ch: usize) -> Res<()> {
    let u = zi::ubuf(rec.c, &[n as u32, ch as u32, mode, 0]);
    rec.k("zv_combine", zi::VAE_COMBINE_SRC, "vae_combine", &[x, h, hb, dummy, dummy, &u], grid1(n))
}

/// The f16 panel of x [mp][ch] f32 (hasb adds the bias on the way).
#[allow(clippy::too_many_arguments)]
fn cast_k(rec: &mut Rec, x: &wgpu::Buffer, b: Option<&wgpu::Buffer>, dummy: &wgpu::Buffer, m: usize, mp: usize, ch: usize, out: &wgpu::Buffer) -> Res<()> {
    let (bb, hasb) = match b {
        Some(b) => (b, 1u32),
        None => (dummy, 0u32),
    };
    let u = zi::ubuf(rec.c, &[m as u32, mp as u32, ch as u32, hasb]);
    rec.k("zv_cast", zi::VAE_CAST_SRC, "vae_cast", &[x, bb, out, &u], grid1(mp * ch / 4))
}

/// The buffer sizes a chain needs, walked once before anything is allocated.
struct VaeDims {
    elems: usize,
    xn: usize,
    up: usize,
    max_m: usize,
    real_ch: usize,
    oh: usize,
    ow: usize,
}

fn vae_dims(ops: &[SvVaeOp<'_>], c0: usize, h0: usize, w0: usize) -> Res<VaeDims> {
    let mut hh = h0;
    let mut ww = w0;
    let mut ch = c0;
    let mut real_ch = c0;
    let mut elems = mp_of(h0 * w0) * c0;
    let mut xn = 0usize;
    let mut up = 0usize;
    let mut max_m = h0 * w0;
    let mut saved: Option<(usize, usize, usize)> = None;
    for (i, op) in ops.iter().enumerate() {
        let m = hh * ww;
        let mp = mp_of(m);
        max_m = max_m.max(m);
        match op {
            SvVaeOp::Conv { w, b, ic, oc } => {
                if i == 0 {
                    if *ic != c0 || w.len() != oc * ic * 9 || b.len() != *oc {
                        return err("a convolution of the wrong shape");
                    }
                    xn = xn.max(mp * ic.next_multiple_of(32));
                } else {
                    if *ic != ch || w.len() != oc * ic * 9 || b.len() != *oc || ic.next_multiple_of(32) != *ic {
                        return err("a convolution of the wrong shape");
                    }
                    xn = xn.max(mp * ch);
                }
                ch = oc.next_multiple_of(128);
                real_ch = *oc;
                elems = elems.max(mp * ch);
            }
            SvVaeOp::Down { w, b, ic, oc } => {
                if i == 0 || *ic != ch || w.len() != oc * ic * 9 || b.len() != *oc || ic.next_multiple_of(32) != *ic {
                    return err("a downsampler of the wrong shape");
                }
                if hh % 2 != 0 || ww % 2 != 0 {
                    return err("a downsampler on an odd grid");
                }
                xn = xn.max(mp * ch);
                hh /= 2;
                ww /= 2;
                ch = oc.next_multiple_of(128);
                real_ch = *oc;
                elems = elems.max(mp_of(hh * ww) * ch);
            }
            SvVaeOp::Point { w, b, ic, oc } => {
                if i == 0 || *ic != ch || w.len() != oc * ic || b.len() != *oc || ic.next_multiple_of(32) != *ic {
                    return err("a pointwise convolution of the wrong shape");
                }
                xn = xn.max(mp * ch);
                ch = oc.next_multiple_of(128);
                real_ch = *oc;
                elems = elems.max(mp * ch);
            }
            SvVaeOp::Gn { w, b, c: cc, .. } => {
                if i == 0 || *cc != ch || w.len() != ch || b.len() != ch {
                    return err("a norm of the wrong shape");
                }
                if !ch.is_multiple_of(GROUPS) || !ch.is_multiple_of(4) || ch > 512 {
                    return err("a norm width the kernel cannot take");
                }
                xn = xn.max(mp * ch);
            }
            SvVaeOp::Save => {
                saved = Some((ch, hh, ww));
                elems = elems.max(mp * ch);
            }
            SvVaeOp::Add { via } => {
                let Some((sch, shh, sww)) = saved else {
                    return err("an add without a save");
                };
                if shh != hh || sww != ww {
                    return err("an add at a different size");
                }
                match via {
                    None => {
                        if sch != ch {
                            return err("an add of two widths");
                        }
                    }
                    Some((w, b)) => {
                        let (ic, oc) = (sch, ch);
                        if w.len() != oc * ic || b.len() != oc || ic.next_multiple_of(32) != ic {
                            return err("a shortcut of the wrong shape");
                        }
                        xn = xn.max(mp * ic);
                    }
                }
            }
            SvVaeOp::Attn { gn_w, gn_b, q, k, v, o, c: cc } => {
                let cc = *cc;
                if i == 0 || cc != ch || gn_w.len() != cc || gn_b.len() != cc {
                    return err("an attention of the wrong width");
                }
                for (w, b) in [q, k, v, o] {
                    if w.len() != cc * cc || b.len() != cc {
                        return err("an attention projection of the wrong shape");
                    }
                }
                if cc % 128 != 0 || cc % 4 != 0 || cc % GROUPS != 0 || cc > 512 {
                    return err("an attention width the tiles cannot take");
                }
                xn = xn.max(mp * cc);
            }
            SvVaeOp::Upsample { w, b, c: cc } => {
                if i == 0 || *cc != ch || w.len() != 4 * cc * cc || b.len() != 4 * cc {
                    return err("an upsample of the wrong shape");
                }
                xn = xn.max(mp * *cc);
                up = up.max(mp * 4 * *cc);
                hh *= 2;
                ww *= 2;
                elems = elems.max(mp_of(hh * ww) * ch);
            }
        }
    }
    Ok(VaeDims { elems, xn, up, max_m, real_ch, oh: hh, ow: ww })
}

/// One VAE half on the card: the result [c][h][w] planar f32 and its
/// (c, h, w). Nothing is kept between calls but the weight planes.
#[allow(clippy::too_many_arguments)]
fn run_vae(
    c: &Ctx,
    ops: &[SvVaeOp<'_>],
    model: usize,
    x: &[f32],
    c0: usize,
    h0: usize,
    w0: usize,
    out: &mut Vec<f32>,
) -> Res<(usize, usize, usize)> {
    if ops.is_empty() || c0 == 0 || h0 == 0 || w0 == 0 || x.len() != c0 * h0 * w0 {
        return err("a VAE input of the wrong shape");
    }
    let SvVaeOp::Conv { ic: ic0, .. } = &ops[0] else {
        return err("a VAE program not starting with its input convolution");
    };
    if *ic0 != c0 {
        return err("a VAE input of the wrong width");
    }
    let d = vae_dims(ops, c0, h0, w0)?;
    let lim = c.device.limits();
    let maxb = lim.max_storage_buffer_binding_size.min(lim.max_buffer_size);
    let mut act_bytes: u64 = 0;
    for b in [d.elems as u64 * 4 * 3, d.xn as u64 * 2, d.up as u64 * 2] {
        if b > maxb {
            return err("a VAE tensor over the binding limit");
        }
        act_bytes += b;
    }
    let cached: u64 = {
        let g = SV.lock().map_err(|_| "the weight cache lock")?;
        match g.as_ref() {
            Some(st) if st.model == model => st.bytes + st.cbytes,
            _ => 0,
        }
    };
    let nchunk_max = d.max_m.div_ceil(GN_ROWS) + 1;
    act_bytes += (1024 * 4 + GROUPS * nchunk_max * 4) as u64;
    if cached.saturating_add(act_bytes).saturating_add(64 << 20) > c.vram_budget {
        return Err(format!(
            "the VAE needs {} MB beside its {} MB of cached weights, over the card's {} MB budget",
            act_bytes >> 20,
            cached >> 20,
            c.vram_budget >> 20
        ));
    }
    let osc = c.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let dummy = zi::sbuf(c, 64, "sv_vdummy");
    let stat = zi::sbuf(c, 4096, "sv_vstat");
    let part = zi::sbuf(c, (GROUPS * nchunk_max * 4) as u64, "sv_vpart");
    let xb = zi::sbuf(c, (d.elems * 4) as u64, "sv_vx");
    let hb = zi::sbuf(c, (d.elems * 4) as u64, "sv_vh");
    let sb = zi::sbuf(c, (d.elems * 4) as u64, "sv_vs");
    let xn = zi::sbuf(c, (d.xn * 2) as u64, "sv_vxn");
    let xz = if d.up > 0 { Some(zi::sbuf(c, (d.up * 2) as u64, "sv_vup")) } else { None };
    if let Some(e) = pollster::block_on(osc.pop()) {
        return Err(format!("the VAE's buffers do not fit the card: {e}"));
    }
    let mut rec = Rec { c, calls: ZCalls::default() };
    let m0 = h0 * w0;
    let mp0 = mp_of(m0);
    let cin0 = c0.next_multiple_of(32);
    let xin = zi::sbuf_init(c, bytemuck::cast_slice(x), "sv_vxin");
    let u = zi::ubuf(c, &[m0 as u32, mp0 as u32, cin0 as u32, c0 as u32]);
    rec.k("svv_in", VIN_SRC, "svv_in", &[&xin, &xn, &u], grid1(mp0 * cin0 / 2))?;
    let mut hh = h0;
    let mut ww = w0;
    let mut ch = c0;
    let mut real_ch = c0;
    let mut saved: Option<(usize, usize, usize)> = None;
    let dbg = std::env::var_os("CMF_SEEDVR2_VAE_DBG").is_some();
    for (i, op) in ops.iter().enumerate() {
        let m = hh * ww;
        let mp = mp_of(m);
        let opname = match op {
            SvVaeOp::Conv { .. } => "Conv",
            SvVaeOp::Down { .. } => "Down",
            SvVaeOp::Point { .. } => "Point",
            SvVaeOp::Gn { .. } => "Gn",
            SvVaeOp::Save => "Save",
            SvVaeOp::Add { .. } => "Add",
            SvVaeOp::Attn { .. } => "Attn",
            SvVaeOp::Upsample { .. } => "Upsample",
        };
        match op {
            SvVaeOp::Conv { w, b, ic, oc } => {
                let cv = vconv_buf(c, model, w, b, *ic, *oc, 3)?;
                if i > 0 {
                    if *ic != ch || cv.cin_p != *ic {
                        return err("a convolution of the wrong width");
                    }
                    // a norm right before this convolution already wrote the
                    // panel `xn`; anything else leaves it in `xb`
                    if !matches!(ops[i - 1], SvVaeOp::Gn { .. }) {
                        cast_k(&mut rec, &xb, None, &dummy, m, mp, ch, &xn)?;
                    }
                } else if cv.cin_p != cin0 {
                    return err("a convolution of the wrong input width");
                }
                rec.conv(1, mp, cv.cout_p, 9 * cv.cin_p, cv.cout_p, [ww as u32, hh as u32, cv.cin_p as u32], &cv.plane, &xn, &hb)?;
                comb_k(&mut rec, &xb, &hb, &cv.bias, &dummy, 2, mp * cv.cout_p, cv.cout_p)?;
                ch = cv.cout_p;
                real_ch = *oc;
            }
            SvVaeOp::Down { w, b, ic, oc } => {
                let cv = vconv_buf(c, model, w, b, *ic, *oc, 3)?;
                if *ic != ch || cv.cin_p != *ic {
                    return err("a downsampler of the wrong width");
                }
                if hh % 2 != 0 || ww % 2 != 0 {
                    return err("a downsampler on an odd grid");
                }
                cast_k(&mut rec, &xb, None, &dummy, m, mp, ch, &xn)?;
                let (oh, ow) = (hh / 2, ww / 2);
                let mp2 = mp_of(oh * ow);
                rec.conv(7, mp2, cv.cout_p, 9 * cv.cin_p, cv.cout_p, [ow as u32, oh as u32, cv.cin_p as u32], &cv.plane, &xn, &hb)?;
                comb_k(&mut rec, &xb, &hb, &cv.bias, &dummy, 2, mp2 * cv.cout_p, cv.cout_p)?;
                hh = oh;
                ww = ow;
                ch = cv.cout_p;
                real_ch = *oc;
            }
            SvVaeOp::Point { w, b, ic, oc } => {
                let cv = vconv_buf(c, model, w, b, *ic, *oc, 1)?;
                if *ic != ch || cv.cin_p != *ic {
                    return err("a pointwise convolution of the wrong width");
                }
                cast_k(&mut rec, &xb, None, &dummy, m, mp, ch, &xn)?;
                rec.gemm(mp, cv.cout_p, cv.cin_p, cv.cout_p, Epi::F32, &cv.plane, &xn, &hb)?;
                comb_k(&mut rec, &xb, &hb, &cv.bias, &dummy, 2, mp * cv.cout_p, cv.cout_p)?;
                ch = cv.cout_p;
                real_ch = *oc;
            }
            SvVaeOp::Gn { w, b, c: cc, silu } => {
                if *cc != ch || w.len() != ch || b.len() != ch {
                    return err("a norm of the wrong shape");
                }
                let gw = vec_buf(c, model, w, ch)?;
                let gb = vec_buf(c, model, b, ch)?;
                gn_k(&mut rec, &xb, None, &gw, &gb, &stat, &part, &dummy, m, mp, ch, *silu, &xn)?;
            }
            SvVaeOp::Save => {
                let n = mp * ch / 4;
                let u = zi::ubuf(c, &[n as u32, 0, 0, 0]);
                rec.k("svv_mov", VMOV_SRC, "svv_mov", &[&xb, &sb, &u], grid1(n))?;
                saved = Some((ch, hh, ww));
            }
            SvVaeOp::Add { via } => {
                let Some((sch, shh, sww)) = saved else {
                    return err("an add without a save");
                };
                if shh != hh || sww != ww {
                    return err("an add at a different size");
                }
                match via {
                    None => {
                        if sch != ch {
                            return err("an add of two widths");
                        }
                        let n = mp * ch / 4;
                        let u = zi::ubuf(c, &[n as u32, 1, 0, 0]);
                        rec.k("svv_mov", VMOV_SRC, "svv_mov", &[&sb, &xb, &u], grid1(n))?;
                    }
                    Some((w, b)) => {
                        let (ic, oc) = (sch, ch);
                        let cv = vconv_buf(c, model, w, b, ic, oc, 1)?;
                        if cv.cin_p != ic || cv.cout_p != oc {
                            return err("a shortcut of the wrong width");
                        }
                        cast_k(&mut rec, &sb, None, &dummy, m, mp, ic, &xn)?;
                        rec.gemm(mp, oc, ic, oc, Epi::F32, &cv.plane, &xn, &hb)?;
                        comb_k(&mut rec, &xb, &hb, &cv.bias, &dummy, 0, mp * oc, oc)?;
                    }
                }
            }
            SvVaeOp::Attn { gn_w, gn_b, q, k, v, o, c: cc } => {
                let cc = *cc;
                if cc != ch || gn_w.len() != cc || gn_b.len() != cc {
                    return err("an attention of the wrong width");
                }
                let gw = vec_buf(c, model, gn_w, cc)?;
                let gb = vec_buf(c, model, gn_b, cc)?;
                gn_k(&mut rec, &xb, None, &gw, &gb, &stat, &part, &dummy, m, mp, cc, false, &xn)?;
                let aq = vconv_buf(c, model, q.0, q.1, cc, cc, 1)?;
                let ak = vconv_buf(c, model, k.0, k.1, cc, cc, 1)?;
                let av = vconv_buf(c, model, v.0, v.1, cc, cc, 1)?;
                let ao = vconv_buf(c, model, o.0, o.1, cc, cc, 1)?;
                let q16 = zi::sbuf(c, (mp * cc * 2) as u64, "sv_vq");
                let k16 = zi::sbuf(c, (mp * cc * 2) as u64, "sv_vk");
                let vt16 = zi::sbuf(c, (mp * cc * 2) as u64, "sv_vvt");
                rec.gemm(mp, cc, cc, cc, Epi::F32, &aq.plane, &xn, &hb)?;
                cast_k(&mut rec, &hb, Some(&aq.bias), &dummy, m, mp, cc, &q16)?;
                rec.gemm(mp, cc, cc, cc, Epi::F32, &ak.plane, &xn, &hb)?;
                cast_k(&mut rec, &hb, Some(&ak.bias), &dummy, m, mp, cc, &k16)?;
                {
                    let g = zi::default_cfg(Epi::F16);
                    let a = MmArgs { m: cc as u32, n: mp as u32, k: cc as u32, ldo: mp as u32, ocol: 0, arow: 0, oscale: 1.0, conv: [0; 3] };
                    let mc = zi::mm_call(c, g, &a, &xn, &av.plane, &vt16).ok_or("an attention V of this shape")?;
                    rec.calls.push_mm(Class::Io, mc);
                }
                let scale = 1.0f32 / (cc as f32).sqrt();
                let rows = {
                    let r = ((8usize << 20) / (mp * 4).max(1)).clamp(128, mp.max(128));
                    ((r / 128) * 128).clamp(128, mp)
                };
                let sc = zi::sbuf(c, (rows * mp * 4) as u64, "sv_vsc");
                let pr = zi::sbuf(c, (rows * mp * 2) as u64, "sv_vpr");
                let o32 = zi::sbuf(c, (mp * cc * 4) as u64, "sv_vo32");
                let gk = zi::default_cfg(Epi::F32);
                let mut q0 = 0usize;
                while q0 < mp {
                    let rq = rows.min(mp - q0);
                    let a = MmArgs { m: rq as u32, n: mp as u32, k: cc as u32, ldo: mp as u32, ocol: 0, arow: q0 as u32, oscale: scale, conv: [0; 3] };
                    let mc = zi::mm_call(c, gk, &a, &k16, &q16, &sc).ok_or("an attention score of this shape")?;
                    rec.calls.push_mm(Class::Io, mc);
                    let u = zi::ubuf(c, &[mp as u32, m as u32, 0, 0]);
                    rec.k("zv_softmax", zi::VAE_SOFTMAX_SRC, "vae_softmax", &[&sc, &pr, &u], ((rq as u32).min(65535), (rq as u32).div_ceil(65535), 1))?;
                    let a = MmArgs { m: rq as u32, n: cc as u32, k: mp as u32, ldo: cc as u32, ocol: 0, arow: 0, oscale: 1.0, conv: [0; 3] };
                    if !a.n.is_multiple_of(gk.bn) || !a.k.is_multiple_of(gk.bk) {
                        return err("an attention output of this shape");
                    }
                    let pipe = zi::mm_pipe(c, gk).ok_or("an attention output pipeline")?;
                    let u = zi::mm_uniform(c, &a);
                    let off = (q0 * cc * 4) as u64;
                    let bgr = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("sv_pv"),
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            super::bind_buf(0, &vt16),
                            super::bind_buf(1, &pr),
                            super::bind_buf_off(2, &o32, off, (rq * cc * 4) as u64),
                            super::bind_buf(3, &u),
                        ],
                    });
                    rec.calls.push_mm(Class::Io, MmCall { pipe, bg: bgr, grid: (a.n / gk.bn, a.m.div_ceil(gk.bm)), mnk: [a.m, a.n, a.k], bits: false });
                    q0 += rq;
                }
                cast_k(&mut rec, &o32, Some(&av.bias), &dummy, m, mp, cc, &xn)?;
                rec.gemm(mp, cc, cc, cc, Epi::F32, &ao.plane, &xn, &hb)?;
                comb_k(&mut rec, &xb, &hb, &ao.bias, &dummy, 2, mp * cc, cc)?;
            }
            SvVaeOp::Upsample { w, b, c: cc } => {
                let cc = *cc;
                let cv = vconv_buf(c, model, w, b, cc, 4 * cc, 1)?;
                if cc != ch || cv.cin_p != cc {
                    return err("an upsample of the wrong width");
                }
                let xz = xz.as_ref().ok_or("the upsample's raw buffer")?;
                cast_k(&mut rec, &xb, None, &dummy, m, mp, ch, &xn)?;
                rec.gemm(mp, 4 * cc, cc, 4 * cc, Epi::F16, &cv.plane, &xn, xz)?;
                let (oh, ow) = (hh * 2, ww * 2);
                let m2 = oh * ow;
                let mp2 = mp_of(m2);
                let u = zi::ubuf(c, &[m2 as u32, ow as u32, ww as u32, cc as u32]);
                rec.k("svv_pixshuf", PIXSHUF_SRC, "svv_pixshuf", &[xz, &cv.bias, &xb, &u], grid1(mp2 * cc / 4))?;
                hh = oh;
                ww = ow;
            }
        }
        if dbg {
            let mut enc = c.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                rec.calls.record(&mut pass, None);
            }
            c.queue.submit(Some(enc.finish()));
            zi::wait(c);
            rec.calls = ZCalls::default();
            let nn = mp * ch;
            if let Some(raw) = zi::read_bytes(c, &xb, (nn * 4) as u64) {
                let v: &[f32] = bytemuck::cast_slice(&raw);
                let nf = v.iter().filter(|z| !z.is_finite()).count();
                let mut mn = f32::MAX;
                let mut mx = f32::MIN;
                for z in v.iter().filter(|z| z.is_finite()) {
                    mn = mn.min(*z);
                    mx = mx.max(*z);
                }
                let head: Vec<f32> = v[..6.min(v.len())].to_vec();
                eprintln!("svv dbg op {i} {opname} m={m} ch={ch}: n={nn} nf={nf} min={mn:e} max={mx:e} head={head:?}");
            }
        }
    }
    let (oh, ow, real_ch) = (hh, ww, real_ch);
    if (oh, ow) != (d.oh, d.ow) || real_ch != d.real_ch {
        return err("a VAE chain whose sizes moved");
    }
    let m = oh * ow;
    let ob = zi::sbuf(c, (real_ch * m * 4) as u64, "sv_vout");
    let u = zi::ubuf(c, &[m as u32, ch as u32, real_ch as u32, 0]);
    rec.k("svv_out", VOUT_SRC, "svv_out", &[&xb, &ob, &u], grid1(m))?;
    let vsc = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut enc = c.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        rec.calls.record(&mut pass, None);
    }
    c.queue.submit(Some(enc.finish()));
    zi::wait(c);
    if let Some(e) = pollster::block_on(vsc.pop()) {
        return Err(format!("the VAE failed on the device: {e}"));
    }
    let raw = zi::read_bytes(c, &ob, (real_ch * m * 4) as u64).ok_or("the VAE's readback")?;
    let v: &[f32] = bytemuck::cast_slice(&raw);
    if v.iter().any(|z| !z.is_finite()) {
        return err("the VAE came back with a value that is not finite");
    }
    out.clear();
    out.extend_from_slice(v);
    Ok((real_ch, oh, ow))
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
    match run_vae(ctx, ops, model, x, c, h, w, &mut out) {
        Ok(dims) => Some((out, dims.0, dims.1, dims.2)),
        Err(e) => {
            eprintln!("seedvr2 wgpu: {e}");
            let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
            None
        }
    }
}


