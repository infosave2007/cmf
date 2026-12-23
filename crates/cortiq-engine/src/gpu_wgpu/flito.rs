//! FLiTo's stages over Vulkan (a child of `ltx.rs`): the same program as
//! `gpu_cuda/flito.rs` on this backend's parts. Every product is `zi_mm`
//! on the 16x16 matrix units (f16 operands, f32 accumulation) over f16
//! planes made once at load (the file's f16 tensors go up as they lie; the
//! int8 ones are expanded; shapes off the tile are padded with zeros);
//! attention is `vit_flash` (heads of 64 and 128, queries and keys of
//! different lengths for the perceivers' cross-attention); the rest are
//! kernels of this file: row norms into f16 operands, residuals (one fused
//! with the next RMS norm), activations, SwiGLU, the split of a projection
//! into the flash panel with the whole-vector RMS norms of q and k, the
//! narrow f32 input projections, attention inside voxel windows, the 3-D
//! convolution's im2col and pixel shuffle, and the Gaussians' decode.
//!
//! The stages keep their activations on the card between images; the
//! conditioning tokens stay there for the transformer, the voxel
//! decoder's queries for good. `CMF_FLITO_WGPU=0` keeps the per-operation
//! path, `CMF_FLITO_PROF=1` prints the stages' times.

use super::*;
use crate::flito::{FlitoDevice, Gaussians, GsOut, Windows};
use std::collections::HashMap;

type Res<T> = Result<T, String>;

const WSUM: &str = r#"
var<workgroup> red: array<f32, 256>;

fn wsum(v: f32, lid: u32) -> f32 {
    red[lid] = v;
    workgroupBarrier();
    var st = 128u;
    loop {
        if (st == 0u) { break; }
        if (lid < st) { red[lid] = red[lid] + red[lid + st]; }
        workgroupBarrier();
        st = st >> 1u;
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn erf1(x: f32) -> f32 {
    let a = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign(x) * (1.0 - poly * exp(-a * a));
}

fn act_of(v: f32, a: u32) -> f32 {
    if (a == 1u) { return 0.5 * v * (1.0 + erf1(v * 0.70710678118)); }
    if (a == 2u) { return 0.5 * v * (1.0 + tanh(clamp(0.7978845608 * (v + 0.044715 * v * v * v), -15.0, 15.0))); }
    if (a == 3u) { return v / (1.0 + exp(-v)); }
    return v;
}

fn h16(v: f32) -> f16 { return f16(clamp(v, -65504.0, 65504.0)); }
"#;

/// A row normalized (mode 0 LayerNorm, 1 RMS norm, 2 none), times w, plus
/// b, the activation; into o16 (flag 1) and/or o32 (flag 2) at `ooff`,
/// rows `old` apart. A workgroup a row.
const NORM_SRC: &str = r#"
enable f16;
struct NP { w: u32, rows: u32, wo: u32, bo: u32, eps: f32, mode: u32, act: u32, flags: u32, xoff: u32, xld: u32, ooff: u32, old: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> o16: array<f16>;
@group(0) @binding(2) var<storage, read_write> o32: array<f32>;
@group(0) @binding(3) var<storage, read> cw: array<f32>;
@group(0) @binding(4) var<uniform> p: NP;
//WSUM

@compute @workgroup_size(256)
fn fw_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.y * 65535u + wid.x;
    if (r >= p.rows) { return; }
    let xb = p.xoff + r * p.xld;
    var mean = 0.0;
    var inv = 1.0;
    if (p.mode == 0u) {
        var a = 0.0;
        for (var i = lid; i < p.w; i = i + 256u) { a = a + x[xb + i]; }
        mean = wsum(a, lid) / f32(p.w);
        var q = 0.0;
        for (var i = lid; i < p.w; i = i + 256u) {
            let d = x[xb + i] - mean;
            q = q + d * d;
        }
        inv = inverseSqrt(wsum(q, lid) / f32(p.w) + p.eps);
    } else if (p.mode == 1u) {
        var q = 0.0;
        for (var i = lid; i < p.w; i = i + 256u) {
            let v = x[xb + i];
            q = q + v * v;
        }
        inv = inverseSqrt(wsum(q, lid) / f32(p.w) + p.eps);
    }
    let ob = p.ooff + r * p.old;
    for (var i = lid; i < p.w; i = i + 256u) {
        var y = (x[xb + i] - mean) * inv;
        if (p.wo != 0xFFFFFFFFu) { y = y * cw[p.wo + i]; }
        if (p.bo != 0xFFFFFFFFu) { y = y + cw[p.bo + i]; }
        y = act_of(y, p.act);
        if ((p.flags & 1u) != 0u) { o16[ob + i] = h16(y); }
        if ((p.flags & 2u) != 0u) { o32[ob + i] = y; }
    }
}
"#;

/// x += g · (y + rb) over a row, then its norm (no activation) into o16:
/// the residual and the next block's norm in one pass.
const RN_SRC: &str = r#"
enable f16;
struct RP { w: u32, rows: u32, g: u32, rb: u32, wo: u32, bo: u32, eps: f32, mode: u32 };
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> o16: array<f16>;
@group(0) @binding(3) var<storage, read> cw: array<f32>;
@group(0) @binding(4) var<uniform> p: RP;
//WSUM

@compute @workgroup_size(256)
fn fw_rn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.y * 65535u + wid.x;
    if (r >= p.rows) { return; }
    let b = r * p.w;
    var a = 0.0;
    for (var i = lid; i < p.w; i = i + 256u) {
        var t = y[b + i];
        if (p.rb != 0xFFFFFFFFu) { t = t + cw[p.rb + i]; }
        if (p.g != 0xFFFFFFFFu) { t = t * cw[p.g + i]; }
        t = x[b + i] + t;
        x[b + i] = t;
        if (p.mode == 0u) { a = a + t; } else { a = a + t * t; }
    }
    var mean = 0.0;
    var inv = 1.0;
    if (p.mode == 0u) {
        mean = wsum(a, lid) / f32(p.w);
        var q = 0.0;
        for (var i = lid; i < p.w; i = i + 256u) {
            let d = x[b + i] - mean;
            q = q + d * d;
        }
        inv = inverseSqrt(wsum(q, lid) / f32(p.w) + p.eps);
    } else {
        inv = inverseSqrt(wsum(a, lid) / f32(p.w) + p.eps);
    }
    for (var i = lid; i < p.w; i = i + 256u) {
        var o = (x[b + i] - mean) * inv;
        if (p.wo != 0xFFFFFFFFu) { o = o * cw[p.wo + i]; }
        if (p.bo != 0xFFFFFFFFu) { o = o + cw[p.bo + i]; }
        o16[b + i] = h16(o);
    }
}
"#;

/// x[xoff + i] += g[c] · (y[yoff + i] + b[c]), c = i % w.
const RESID_SRC: &str = r#"
struct RP { w: u32, total: u32, g: u32, b: u32, xoff: u32, yoff: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> cw: array<f32>;
@group(0) @binding(3) var<uniform> p: RP;

@compute @workgroup_size(256)
fn fw_resid(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 256u) + gid.x;
    if (i >= p.total) { return; }
    let c = i % p.w;
    var v = y[p.yoff + i];
    if (p.b != 0xFFFFFFFFu) { v = v + cw[p.b + c]; }
    if (p.g != 0xFFFFFFFFu) { v = v * cw[p.g + c]; }
    x[p.xoff + i] = x[p.xoff + i] + v;
}
"#;

/// y = act(y + b) in place, or o16 = f16(act(y + b)) (flag 1).
const ACT_SRC: &str = r#"
enable f16;
struct AP { w: u32, total: u32, b: u32, act: u32, flags: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read_write> o16: array<f16>;
@group(0) @binding(2) var<storage, read> cw: array<f32>;
@group(0) @binding(3) var<uniform> p: AP;
//WSUM

@compute @workgroup_size(256)
fn fw_act(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 256u) + gid.x;
    if (i >= p.total) { return; }
    var v = y[i];
    if (p.b != 0xFFFFFFFFu) { v = v + cw[p.b + i % p.w]; }
    v = act_of(v, p.act);
    if ((p.flags & 1u) != 0u) { o16[i] = h16(v); } else { y[i] = v; }
}
"#;

/// o[r][j] = f16(silu(y[r][j] + b[j]) · (y[r][f + j] + b[f + j])).
const GLU_SRC: &str = r#"
enable f16;
struct GP { f: u32, total: u32, b: u32, _a: u32 };
@group(0) @binding(0) var<storage, read> y: array<f32>;
@group(0) @binding(1) var<storage, read_write> o16: array<f16>;
@group(0) @binding(2) var<storage, read> cw: array<f32>;
@group(0) @binding(3) var<uniform> p: GP;
//WSUM

@compute @workgroup_size(256)
fn fw_glu(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 256u) + gid.x;
    if (i >= p.total) { return; }
    let r = i / p.f;
    let j = i - r * p.f;
    var g = y[r * 2u * p.f + j];
    var u = y[r * 2u * p.f + p.f + j];
    if (p.b != 0xFFFFFFFFu) {
        g = g + cw[p.b + j];
        u = u + cw[p.b + p.f + j];
    }
    o16[i] = h16(act_of(g, 3u) * u);
}
"#;

/// A part of a projection's rows (`d` values from `yoff + r · stride`)
/// plus its bias, RMS-normed over the whole part and times w when `wo` is
/// given, into the f16 panel at column `col` of rows `ld` wide.
const PACK_SRC: &str = r#"
enable f16;
struct PP { rows: u32, stride: u32, yoff: u32, d: u32, bo: u32, wo: u32, eps: f32, ld: u32, col: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read> y: array<f32>;
@group(0) @binding(1) var<storage, read_write> pan: array<f16>;
@group(0) @binding(2) var<storage, read> cw: array<f32>;
@group(0) @binding(3) var<uniform> p: PP;
//WSUM

@compute @workgroup_size(256)
fn fw_pack(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.y * 65535u + wid.x;
    if (r >= p.rows) { return; }
    let b = p.yoff + r * p.stride;
    var inv = 1.0;
    if (p.wo != 0xFFFFFFFFu) {
        var q = 0.0;
        for (var i = lid; i < p.d; i = i + 256u) {
            var t = y[b + i];
            if (p.bo != 0xFFFFFFFFu) { t = t + cw[p.bo + i]; }
            q = q + t * t;
        }
        inv = inverseSqrt(wsum(q, lid) / f32(p.d) + p.eps);
    }
    let ob = r * p.ld + p.col;
    for (var i = lid; i < p.d; i = i + 256u) {
        var t = y[b + i];
        if (p.bo != 0xFFFFFFFFu) { t = t + cw[p.bo + i]; }
        if (p.wo != 0xFFFFFFFFu) { t = t * inv * cw[p.wo + i]; }
        pan[ob + i] = h16(t);
    }
}
"#;

/// y[yoff + r · ldy + c] = x[xoff + r · ldx + c] over rows of w.
const ROWS_SRC: &str = r#"
struct RP { w: u32, total: u32, xoff: u32, ldx: u32, yoff: u32, ldy: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: RP;

@compute @workgroup_size(256)
fn fw_rows(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 256u) + gid.x;
    if (i >= p.total) { return; }
    let r = i / p.w;
    let c = i - r * p.w;
    y[p.yoff + r * p.ldy + c] = x[p.xoff + r * p.ldx + c];
}
"#;

/// f32 rows of k into f16 rows of kp (zeros past k).
const HALF_SRC: &str = r#"
enable f16;
struct HP { k: u32, kp: u32, total: u32, _a: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<f16>;
@group(0) @binding(2) var<uniform> p: HP;
//WSUM

@compute @workgroup_size(256)
fn fw_half(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 256u) + gid.x;
    if (i >= p.total) { return; }
    let r = i / p.kp;
    let c = i - r * p.kp;
    var v = f16(0.0);
    if (c < p.k) { v = h16(x[r * p.k + c]); }
    o[i] = v;
}
"#;

/// im2col of a grid [s³][ci] (f16, ci = 8 · c8) for a 3x3x3 convolution
/// with zero padding, tap-major: rows of kp8 vec4<u32> (eight f16 each),
/// tap ((dz · 3 + dy) · 3 + dx) at c8 · tap, zeros past 27 · c8.
const IM2COL_SRC: &str = r#"
struct IP { s: u32, c8: u32, kp8: u32, total: u32 };
@group(0) @binding(0) var<storage, read> x: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> col: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> p: IP;

@compute @workgroup_size(256)
fn fw_im2col(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 256u) + gid.x;
    if (i >= p.total) { return; }
    let j = i % p.kp8;
    let vox = i / p.kp8;
    var v = vec4<u32>(0u);
    if (j < 27u * p.c8) {
        let cc = j % p.c8;
        let kk = j / p.c8;
        let s = p.s;
        let xx = i32(vox % s);
        let yy = i32((vox / s) % s);
        let zz = i32(vox / (s * s));
        let iz = zz + i32(kk / 9u) - 1;
        let iy = yy + i32((kk / 3u) % 3u) - 1;
        let ix = xx + i32(kk % 3u) - 1;
        let si = i32(s);
        if (iz >= 0 && iy >= 0 && ix >= 0 && iz < si && iy < si && ix < si) {
            v = x[((u32(iz) * s + u32(iy)) * s + u32(ix)) * p.c8 + cc];
        }
    }
    col[i] = v;
}
"#;

/// TRELLIS's 3-D pixel shuffle: [s³][c · 8] → [(2s)³][c].
const SHUFFLE_SRC: &str = r#"
struct SP { s: u32, c: u32, total: u32, _a: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: SP;

@compute @workgroup_size(256)
fn fw_shuffle(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 256u) + gid.x;
    if (i >= p.total) { return; }
    let t = 2u * p.s;
    let ch = i % p.c;
    let vox = i / p.c;
    let X = vox % t;
    let Y = (vox / t) % t;
    let Z = vox / (t * t);
    let sub = (Z & 1u) * 4u + (Y & 1u) * 2u + (X & 1u);
    y[i] = x[((((Z >> 1u) * p.s + (Y >> 1u)) * p.s + (X >> 1u)) * p.c + ch) * 8u + sub];
}
"#;

/// Attention inside voxel windows, head width 64: `tab` holds the order
/// (window by window), each position's window and the windows' starts. A
/// thread a (position, head); q, k, v from the panel's columns 0, d, 2d.
const WINDOW_SRC: &str = r#"
enable f16;
struct WP { n: u32, d: u32, ld: u32, oo: u32, wo: u32, so: u32, scale: f32, _a: u32 };
@group(0) @binding(0) var<storage, read> pan: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read_write> att: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> tab: array<u32>;
@group(0) @binding(3) var<uniform> p: WP;

@compute @workgroup_size(64)
fn fw_window(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let pos = gid.x;
    let h = wid.y;
    if (pos >= p.n) { return; }
    let t = tab[p.oo + pos];
    let w = tab[p.wo + pos];
    let a = tab[p.so + w];
    let e = tab[p.so + w + 1u];
    var qv: array<vec4<f32>, 16>;
    var ov: array<vec4<f32>, 16>;
    let qb = (t * p.ld + h * 64u) / 4u;
    for (var j = 0u; j < 16u; j = j + 1u) {
        qv[j] = vec4<f32>(pan[qb + j]) * p.scale;
        ov[j] = vec4<f32>(0.0);
    }
    var m = -3.0e38;
    var l = 0.0;
    for (var i = a; i < e; i = i + 1u) {
        let s = tab[p.oo + i];
        let kb = (s * p.ld + p.d + h * 64u) / 4u;
        var sc = 0.0;
        for (var j = 0u; j < 16u; j = j + 1u) { sc = sc + dot(qv[j], vec4<f32>(pan[kb + j])); }
        let nm = max(m, sc);
        let f = exp(m - nm);
        let pe = exp(sc - nm);
        l = l * f + pe;
        m = nm;
        let vb = (s * p.ld + 2u * p.d + h * 64u) / 4u;
        for (var j = 0u; j < 16u; j = j + 1u) { ov[j] = ov[j] * f + pe * vec4<f32>(pan[vb + j]); }
    }
    let il = 1.0 / l;
    let ob = (t * p.d + h * 64u) / 4u;
    for (var j = 0u; j < 16u; j = j + 1u) {
        att[ob + j] = vec4<f16>(clamp(ov[j] * il, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
    }
}
"#;

/// The heads' raw outputs as Gaussians, planar: xyz [N][3], rot [N][4]
/// (unit, w first), scale [N][3], opacity [N], its logit [N], sh [N][48].
const GAUSS_SRC: &str = r#"
struct GP { total: u32, per: u32, sld: u32, cld: u32, region: f32, sscale: f32, smin: f32, obias: f32 };
@group(0) @binding(0) var<storage, read> sh: array<f32>;
@group(0) @binding(1) var<storage, read> co: array<f32>;
@group(0) @binding(2) var<storage, read> cells: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<uniform> p: GP;

fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

@compute @workgroup_size(256)
fn fw_gauss(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 256u) + gid.x;
    if (i >= p.total) { return; }
    let cell = i / p.per;
    let g = i - cell * p.per;
    let s = cell * p.sld + g * 10u;
    let cb = cell * 3u;
    let n = p.total;
    for (var d = 0u; d < 3u; d = d + 1u) {
        o[i * 3u + d] = (sig(sh[s + d]) * 2.0 - 1.0) * p.region + cells[cb + d];
    }
    let q = vec4<f32>(sh[s + 3u], sh[s + 4u], sh[s + 5u], sh[s + 6u]);
    let inv = 1.0 / max(sqrt(dot(q, q)), 1e-12);
    let rb = 3u * n + i * 4u;
    o[rb] = q.x * inv;
    o[rb + 1u] = q.y * inv;
    o[rb + 2u] = q.z * inv;
    o[rb + 3u] = q.w * inv;
    for (var d = 0u; d < 3u; d = d + 1u) {
        let v = sig(sh[s + 7u + d]) * p.sscale;
        o[7u * n + i * 3u + d] = sqrt(v * v + p.smin * p.smin);
    }
    let c = cell * p.cld + g * 49u;
    let z = co[c] + p.obias;
    o[10u * n + i] = sig(z);
    o[11u * n + i] = z;
    for (var k = 0u; k < 48u; k = k + 1u) { o[12u * n + i * 48u + k] = co[c + 1u + k]; }
}
"#;

/// A narrow projection in f32: y[r][o] = Σ_j x[r][j] · w[o][j] + b[o], x
/// f32 [n][k], w the f16 plane [..][kp]; a thread an output.
const LIN_SRC: &str = r#"
enable f16;
struct LP { k: u32, kp: u32, m: u32, total: u32, b: u32, yld: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f16>;
@group(0) @binding(2) var<storage, read> cw: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: LP;

@compute @workgroup_size(256)
fn fw_lin(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 256u) + gid.x;
    if (i >= p.total) { return; }
    let r = i / p.m;
    let o = i - r * p.m;
    var a = 0.0;
    for (var j = 0u; j < p.k; j = j + 1u) { a = fma(x[r * p.k + j], f32(w[o * p.kp + j]), a); }
    if (p.b != 0xFFFFFFFFu) { a = a + cw[p.b + o]; }
    y[r * p.yld + o] = a;
}
"#;

/// A product's weight on the card: an f16 plane `[np][kp]`, the real
/// `n × k` in its corner and zeros around.
struct Plane {
    buf: wgpu::Buffer,
    n: usize,
    k: usize,
    np: usize,
    kp: usize,
}

struct Pipes {
    norm: Arc<wgpu::ComputePipeline>,
    rn: Arc<wgpu::ComputePipeline>,
    resid: Arc<wgpu::ComputePipeline>,
    act: Arc<wgpu::ComputePipeline>,
    glu: Arc<wgpu::ComputePipeline>,
    pack: Arc<wgpu::ComputePipeline>,
    rows: Arc<wgpu::ComputePipeline>,
    half: Arc<wgpu::ComputePipeline>,
    im2col: Arc<wgpu::ComputePipeline>,
    shuffle: Arc<wgpu::ComputePipeline>,
    window: Arc<wgpu::ComputePipeline>,
    gauss: Arc<wgpu::ComputePipeline>,
    lin: Arc<wgpu::ComputePipeline>,
    flash64: Arc<wgpu::ComputePipeline>,
    flash128: Arc<wgpu::ComputePipeline>,
}

/// A host slice's identity for the copies the card keeps (as on CUDA).
fn key_of(x: &[f32]) -> (usize, usize, u64) {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in x.iter().step_by(509) {
        h = (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3);
    }
    (x.as_ptr() as usize, x.len(), h)
}

/// Two-dimensional tensors that are tables, not products.
const TABLES: [&str; 3] = ["enc.learnable_paddings", "dit.pos_mtx", "dit.cond_pos_mtx"];

/// Products whose inputs a kernel pads to the tile's 32 columns.
const PADDED_IN: [&str; 4] = ["enc.learnable_model", "gs.point_linear", "dit.z_proj", "vox.input_linear"];

fn rows_grid(n: usize) -> (u32, u32, u32) {
    ((n.min(65535)) as u32, n.div_ceil(65535) as u32, 1)
}

/// The f16 values of a tensor `[n][k]` (the file's own when they are f16).
fn f16_rows(model: &CmfModel, name: &str) -> Res<(Vec<u16>, usize, usize)> {
    let ix = model.tensor_index(name).ok_or_else(|| format!("missing tensor {name}"))?;
    let e = &model.tensors[ix];
    let n = e.shape[0];
    let k: usize = e.shape[1..].iter().product();
    if e.dtype == TensorDtype::F16 {
        let b = model.entry_bytes(e);
        let v: Vec<u16> = b[..n * k * 2].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        return Ok((v, n, k));
    }
    let f = crate::dit::cmf_f32(model, name)?;
    Ok((f.iter().map(|&v| cortiq_core::quant::f32_to_f16(v)).collect(), n, k))
}

fn plane_of(c: &Ctx, v: &[u16], n: usize, k: usize, label: &str) -> Plane {
    let (np, kp) = (n.next_multiple_of(128), k.next_multiple_of(32));
    let buf = if np == n && kp == k {
        zi::sbuf_init(c, bytemuck::cast_slice(v), label)
    } else {
        let mut p = vec![0u16; np * kp];
        for r in 0..n {
            p[r * kp..r * kp + k].copy_from_slice(&v[r * k..(r + 1) * k]);
        }
        zi::sbuf_init(c, bytemuck::cast_slice(&p), label)
    };
    Plane { buf, n, k, np, kp }
}

pub(crate) struct FlitoWgpu {
    model: Arc<CmfModel>,
    planes: HashMap<String, Plane>,
    cwb: wgpu::Buffer,
    at: HashMap<String, u32>,
    pads: u32,
    pos: u32,
    pipes: Pipes,
    bufs: HashMap<&'static str, (wgpu::Buffer, u64)>,
    d16: wgpu::Buffer,
    d32: wgpu::Buffer,
    cond_key: Option<(usize, usize, u64)>,
    vox_q: Option<(usize, usize, u64)>,
    /// the read-back staging buffer, kept between reads (a 137 MB one made
    /// for every picture's Gaussians cost more than their copy)
    rb: std::sync::Mutex<Option<wgpu::Buffer>>,
    prof: bool,
}

/// FLiTo's device program on this adapter, or `None` (no 16×16 matrix
/// units, or `CMF_FLITO_WGPU=0`): the per-operation path runs.
pub(crate) fn flito_prepare(model: &Arc<CmfModel>) -> Option<Box<dyn FlitoDevice>> {
    if std::env::var("CMF_FLITO_WGPU").as_deref() == Ok("0") {
        return None;
    }
    let c = zi::zctx()?;
    let t = std::time::Instant::now();
    match FlitoWgpu::new(c, model) {
        Ok(f) => {
            if f.prof {
                eprintln!("flito wgpu: program ready in {:.2} s", t.elapsed().as_secs_f64());
            }
            Some(Box::new(f))
        }
        Err(e) => {
            decline(&format!("flito: {e}"));
            None
        }
    }
}

impl FlitoWgpu {
    fn new(c: &Ctx, model: &Arc<CmfModel>) -> Res<FlitoWgpu> {
        let pre = ["dino.", "enc.", "dit.", "vox.", "ss.", "gs."];
        let mut cw = Cw::default();
        let mut at = HashMap::new();
        let mut planes = HashMap::new();
        let cmf = |n: &str| crate::dit::cmf_f32(model, n);
        let w13 = |n: &str| n.starts_with("dit.shared_blocks.") && (n.ends_with(".mlp.w1.weight") || n.ends_with(".mlp.w3.weight"));
        for e in model.tensors.iter() {
            let name = e.name.as_str();
            if !pre.iter().any(|p| name.starts_with(p)) {
                continue;
            }
            let dims = e.shape.iter().filter(|&&d| d > 1).count();
            let stem = name.trim_end_matches(".weight").to_string();
            if e.shape.len() == 5 {
                // a 3x3x3 convolution: [co][ci][27] → [co][27][ci] (`fw_im2col`'s order)
                let w = cmf(name)?;
                let (co, k) = (e.shape[0], e.shape[1..].iter().product::<usize>());
                let ci = k / 27;
                if ci % 8 != 0 {
                    return Err(format!("{stem}: {ci} input channels, not a multiple of 8"));
                }
                let mut wt = vec![0u16; w.len()];
                for o in 0..co {
                    for cc in 0..ci {
                        for t in 0..27 {
                            wt[o * k + t * ci + cc] = cortiq_core::quant::f32_to_f16(w[o * k + cc * 27 + t]);
                        }
                    }
                }
                planes.insert(stem.clone(), plane_of(c, &wt, co, k, "fw_conv"));
            } else if dims <= 1 {
                at.insert(name.to_string(), cw.put(&cmf(name)?));
            } else if name == "enc.learnable_model.weight" || (e.shape.len() == 2 && !w13(name) && !TABLES.contains(&name)) {
                // a product's inputs come from kernels that pad them to the
                // tile; past these, a width off the tile is a host product
                let k: usize = e.shape[1..].iter().product();
                if k % 32 == 0 || PADDED_IN.contains(&stem.as_str()) {
                    let (v, n, k) = f16_rows(model, name)?;
                    planes.insert(stem.clone(), plane_of(c, &v, n, k, "fw_w"));
                }
            }
        }
        // the transformer's w1 | w3 as one plane in 16-row gate / up panels
        // (the SwiGLU epilogue's order)
        let mut i = 0;
        while model.tensor(&format!("dit.shared_blocks.{i}.mlp.w1.weight")).is_some() {
            let p = format!("dit.shared_blocks.{i}.mlp");
            let (g, n, k) = f16_rows(model, &format!("{p}.w1.weight"))?;
            let (u, nu, ku) = f16_rows(model, &format!("{p}.w3.weight"))?;
            if nu != n || ku != k || n % 16 != 0 {
                return Err(format!("{p}: gate and up of other shapes"));
            }
            let mut v = vec![0u16; 2 * n * k];
            for pn in 0..n / 16 {
                for r in 0..16 {
                    let src = (pn * 16 + r) * k;
                    v[(pn * 32 + r) * k..(pn * 32 + r + 1) * k].copy_from_slice(&g[src..src + k]);
                    v[(pn * 32 + 16 + r) * k..(pn * 32 + 17 + r) * k].copy_from_slice(&u[src..src + k]);
                }
            }
            planes.insert(format!("{p}.w13"), plane_of(c, &v, 2 * n, k, "fw_w13"));
            i += 1;
        }
        let pads = cw.put(&cmf("enc.learnable_paddings")?);
        let pos = cmf("dit.pos_mtx")?;
        let pos = if pos.iter().all(|&v| v == 0.0) { NONE } else { cw.put(&pos) };
        let lim = c.device.limits();
        if (cw.0.len() * 4) as u64 > lim.max_storage_buffer_binding_size {
            return Err("the constant table passes the largest storage binding".into());
        }
        let cwb = zi::sbuf_init(c, bytemuck::cast_slice(&cw.0), "fw_cw");
        let pipes = Self::pipes(c)?;
        Ok(FlitoWgpu {
            model: model.clone(),
            planes,
            cwb,
            at,
            pads,
            pos,
            pipes,
            bufs: HashMap::new(),
            d16: zi::sbuf(c, 16, "fw_d16"),
            d32: zi::sbuf(c, 16, "fw_d32"),
            cond_key: None,
            vox_q: None,
            rb: std::sync::Mutex::new(None),
            prof: std::env::var("CMF_FLITO_PROF").as_deref() == Ok("1"),
        })
    }

    fn pipes(c: &Ctx) -> Res<Pipes> {
        let w = |s: &str| s.replace("//WSUM", WSUM);
        let fc = flash_cfg();
        let f64k = format!("vit_flash_{}_{}_64_{}", fc.nw, fc.bc, zi::flash_thr());
        let f128k = format!("vit_flash_{}_{}_128_{}", fc.nw, fc.bc, zi::flash_thr());
        let mk = |key: &str, src: &str, entry: &str| zi::pipeline(c, key, src, entry).ok_or_else(|| format!("the device rejected {key}"));
        let fl = |hd: u32, key: &str| vit_flash_src(fc, hd).ok_or_else(|| format!("no {key} for this flash shape")).and_then(|s| mk(key, &s, "vit_flash"));
        Ok(Pipes {
            norm: mk("fw_norm", &w(NORM_SRC), "fw_norm")?,
            rn: mk("fw_rn", &w(RN_SRC), "fw_rn")?,
            resid: mk("fw_resid", RESID_SRC, "fw_resid")?,
            act: mk("fw_act", &w(ACT_SRC), "fw_act")?,
            glu: mk("fw_glu", &w(GLU_SRC), "fw_glu")?,
            pack: mk("fw_pack", &w(PACK_SRC), "fw_pack")?,
            rows: mk("fw_rows", ROWS_SRC, "fw_rows")?,
            half: mk("fw_half", &w(HALF_SRC), "fw_half")?,
            im2col: mk("fw_im2col", IM2COL_SRC, "fw_im2col")?,
            shuffle: mk("fw_shuffle", SHUFFLE_SRC, "fw_shuffle")?,
            window: mk("fw_window", WINDOW_SRC, "fw_window")?,
            gauss: mk("fw_gauss", GAUSS_SRC, "fw_gauss")?,
            lin: mk("fw_lin", LIN_SRC, "fw_lin")?,
            flash64: fl(64, &f64k)?,
            flash128: fl(128, &f128k)?,
        })
    }

    /// A constant's offset in the table, or `NONE`.
    fn vo(&self, name: &str) -> u32 {
        self.at.get(name).copied().unwrap_or(NONE)
    }

    fn v(&self, name: &str) -> Res<u32> {
        self.at.get(name).copied().ok_or_else(|| format!("missing tensor {name}"))
    }

    fn plane(&self, stem: &str) -> Res<&Plane> {
        self.planes.get(stem).ok_or_else(|| format!("missing tensor {stem}.weight"))
    }

    /// The scratch buffer `name` with room for `bytes` (made or regrown
    /// before a stage's dispatches are built, never while they run).
    fn need(&mut self, c: &Ctx, name: &'static str, bytes: usize) -> Res<()> {
        let bytes = bytes.max(16) as u64;
        if self.bufs.get(name).is_some_and(|(_, b)| *b >= bytes) {
            return Ok(());
        }
        if bytes > c.device.limits().max_storage_buffer_binding_size {
            return Err(format!("{name}: {bytes} bytes pass the largest storage binding"));
        }
        self.bufs.remove(name);
        let sc = c.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let b = zi::sbuf(c, bytes, name);
        if let Some(e) = pollster::block_on(sc.pop()) {
            return Err(format!("{name}: {e}"));
        }
        self.bufs.insert(name, (b, bytes));
        Ok(())
    }

    fn b(&self, name: &'static str) -> &wgpu::Buffer {
        &self.bufs[name].0
    }

    // ── the dispatches ──

    #[allow(clippy::too_many_arguments)]
    fn norm(&self, c: &Ctx, k: &mut ZCalls, x: &wgpu::Buffer, (xoff, xld): (usize, usize), rows: usize, w: usize, wo: u32, bo: u32, eps: f32, mode: u32, act: u32, o16: Option<&wgpu::Buffer>, o32: Option<(&wgpu::Buffer, usize, usize)>) {
        let flags = o16.is_some() as u32 | (o32.is_some() as u32) << 1;
        let (ob, ooff, old) = match o32 {
            Some((b, off, ld)) => (b, off, ld),
            None => (&self.d32, 0, w),
        };
        let u = zi::ubuf(c, &[w as u32, rows as u32, wo, bo, eps.to_bits(), mode, act, flags, xoff as u32, xld as u32, ooff as u32, old as u32]);
        let bg = zi::bg(c, &self.pipes.norm, &[x, o16.unwrap_or(&self.d16), ob, &self.cwb, &u]);
        k.push(Class::Rows, Call { pipe: self.pipes.norm.clone(), bg, grid: rows_grid(rows) });
    }

    /// A row-wise norm into f16 rows of w (the next product's operand).
    #[allow(clippy::too_many_arguments)]
    fn norm16(&self, c: &Ctx, k: &mut ZCalls, x: &wgpu::Buffer, rows: usize, w: usize, wo: u32, bo: u32, eps: f32, mode: u32, act: u32, o: &wgpu::Buffer) {
        self.norm(c, k, x, (0, w), rows, w, wo, bo, eps, mode, act, Some(o), None);
    }

    #[allow(clippy::too_many_arguments)]
    fn rn(&self, c: &Ctx, k: &mut ZCalls, x: &wgpu::Buffer, y: &wgpu::Buffer, rows: usize, w: usize, g: u32, rb: u32, wo: u32, bo: u32, eps: f32, mode: u32, o: &wgpu::Buffer) {
        let u = zi::ubuf(c, &[w as u32, rows as u32, g, rb, wo, bo, eps.to_bits(), mode]);
        let bg = zi::bg(c, &self.pipes.rn, &[x, y, o, &self.cwb, &u]);
        k.push(Class::Rows, Call { pipe: self.pipes.rn.clone(), bg, grid: rows_grid(rows) });
    }

    #[allow(clippy::too_many_arguments)]
    fn resid(&self, c: &Ctx, k: &mut ZCalls, x: &wgpu::Buffer, xoff: usize, y: &wgpu::Buffer, yoff: usize, rows: usize, w: usize, g: u32, b: u32) {
        let total = rows * w;
        let u = zi::ubuf(c, &[w as u32, total as u32, g, b, xoff as u32, yoff as u32, 0, 0]);
        let bg = zi::bg(c, &self.pipes.resid, &[x, y, &self.cwb, &u]);
        k.push(Class::Rows, Call { pipe: self.pipes.resid.clone(), bg, grid: grid1(total) });
    }

    /// y = act(y + b) in place (o16 None) or into f16 rows.
    #[allow(clippy::too_many_arguments)]
    fn act(&self, c: &Ctx, k: &mut ZCalls, y: &wgpu::Buffer, rows: usize, w: usize, b: u32, act: u32, o16: Option<&wgpu::Buffer>) {
        let total = rows * w;
        let u = zi::ubuf(c, &[w as u32, total as u32, b, act, o16.is_some() as u32, 0, 0, 0]);
        let bg = zi::bg(c, &self.pipes.act, &[y, o16.unwrap_or(&self.d16), &self.cwb, &u]);
        k.push(Class::Rows, Call { pipe: self.pipes.act.clone(), bg, grid: grid1(total) });
    }

    #[allow(clippy::too_many_arguments)]
    fn glu(&self, c: &Ctx, k: &mut ZCalls, y: &wgpu::Buffer, rows: usize, f: usize, b: u32, o: &wgpu::Buffer) {
        let total = rows * f;
        let u = zi::ubuf(c, &[f as u32, total as u32, b, 0]);
        let bg = zi::bg(c, &self.pipes.glu, &[y, o, &self.cwb, &u]);
        k.push(Class::Rows, Call { pipe: self.pipes.glu.clone(), bg, grid: grid1(total) });
    }

    /// `d` values of each of `rows` rows of y (from column `ycol`, rows
    /// `stride` apart) plus their bias, RMS-normed by w when given, into the
    /// panel at column `col` (rows `ld` wide).
    #[allow(clippy::too_many_arguments)]
    fn pack(&self, c: &Ctx, k: &mut ZCalls, y: &wgpu::Buffer, (ycol, stride): (usize, usize), rows: usize, d: usize, bo: u32, wo: u32, pan: &wgpu::Buffer, (col, ld): (usize, usize)) {
        let u = zi::ubuf(c, &[rows as u32, stride as u32, ycol as u32, d as u32, bo, wo, crate::flito::QK_RMS_EPS.to_bits(), ld as u32, col as u32, 0, 0, 0]);
        let bg = zi::bg(c, &self.pipes.pack, &[y, pan, &self.cwb, &u]);
        k.push(Class::Rows, Call { pipe: self.pipes.pack.clone(), bg, grid: rows_grid(rows) });
    }

    #[allow(clippy::too_many_arguments)]
    fn rows(&self, c: &Ctx, k: &mut ZCalls, x: &wgpu::Buffer, (xoff, ldx): (usize, usize), y: &wgpu::Buffer, (yoff, ldy): (usize, usize), rows: usize, w: usize) {
        let total = rows * w;
        let u = zi::ubuf(c, &[w as u32, total as u32, xoff as u32, ldx as u32, yoff as u32, ldy as u32, 0, 0]);
        let bg = zi::bg(c, &self.pipes.rows, &[x, y, &u]);
        k.push(Class::Rows, Call { pipe: self.pipes.rows.clone(), bg, grid: grid1(total) });
    }

    fn half(&self, c: &Ctx, k: &mut ZCalls, x: &wgpu::Buffer, rows: usize, kk: usize, kp: usize, o: &wgpu::Buffer) {
        let total = rows * kp;
        let u = zi::ubuf(c, &[kk as u32, kp as u32, total as u32, 0]);
        let bg = zi::bg(c, &self.pipes.half, &[x, o, &u]);
        k.push(Class::Rows, Call { pipe: self.pipes.half.clone(), bg, grid: grid1(total) });
    }

    /// `out[m][ldo]` at column `ocol` = act · planeᵀ (f32, no bias).
    #[allow(clippy::too_many_arguments)]
    fn mm(&self, c: &Ctx, k: &mut ZCalls, pl: &Plane, act: &wgpu::Buffer, m: usize, out: &wgpu::Buffer, ldo: usize, ocol: usize, epi: Epi) -> Res<()> {
        let t = tile();
        let cfg = MmCfg::new(t.0, t.1, t.2, t.3, t.4, epi);
        let call = mm(c, cfg, &margs(m, pl.np, pl.kp, ldo, ocol, 1.0), 0, &pl.buf, act, out).ok_or("a product was rejected")?;
        k.push_mm(Class::MmO, call);
        Ok(())
    }

    /// `out[m][n]` (compact) = act · Wᵀ (+ bias when `bias`): a product
    /// whose plane is padded past n goes through the scratch "fw sp".
    #[allow(clippy::too_many_arguments)]
    fn lin(&self, c: &Ctx, k: &mut ZCalls, stem: &str, act: &wgpu::Buffer, m: usize, out: &wgpu::Buffer, bias: bool) -> Res<usize> {
        let pl = self.plane(stem)?;
        if pl.np == pl.n {
            self.mm(c, k, pl, act, m, out, pl.n, 0, Epi::F32)?;
        } else {
            let sp = self.b("fw sp");
            self.mm(c, k, pl, act, m, sp, pl.np, 0, Epi::F32)?;
            self.rows(c, k, sp, (0, pl.np), out, (0, pl.n), m, pl.n);
        }
        if bias {
            self.act(c, k, out, m, pl.n, self.vo(&format!("{stem}.bias")), 0, None);
        }
        Ok(pl.n)
    }

    /// Flash attention: queries from panel `qp`, keys and values from
    /// panel `kp` (both rows `ld` wide: q at column 0, k at `dd`, v at
    /// `2·dd`), into att `[nq][dd]` f16.
    #[allow(clippy::too_many_arguments)]
    fn flash(&self, c: &Ctx, k: &mut ZCalls, qp: &wgpu::Buffer, kp: &wgpu::Buffer, nq: usize, nk: usize, heads: usize, hd: usize, ld: usize, att: &wgpu::Buffer) -> Res<()> {
        let dd = heads * hd;
        let pipe = match hd {
            64 => &self.pipes.flash64,
            128 => &self.pipes.flash128,
            _ => return Err(format!("no flash attention for head width {hd}")),
        };
        let fc = flash_cfg();
        let scl = std::f32::consts::LOG2_E / (hd as f32).sqrt();
        let u = zi::ubuf(c, &[nq as u32, nk as u32, ld as u32, dd as u32, (2 * dd) as u32, dd as u32, scl.to_bits(), 1.0f32.to_bits()]);
        let bg = zi::bg(c, pipe, &[qp, kp, att, &u]);
        k.push(Class::Flash, Call { pipe: pipe.clone(), bg, grid: ((nq as u32).div_ceil(fc.nw * 16), heads as u32, 1) });
        Ok(())
    }

    fn submit(&self, c: &Ctx, k: ZCalls) {
        let mut enc = c.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            k.record(&mut pass, None);
        }
        c.queue.submit(Some(enc.finish()));
    }

    fn read(&self, c: &Ctx, b: &wgpu::Buffer, floats: usize) -> Res<Vec<f32>> {
        self.read_with(c, b, floats, |v| v.to_vec())
    }

    /// The first `floats` of `b`, handed to `f` straight from the mapped
    /// staging buffer.
    fn read_with<R>(&self, c: &Ctx, b: &wgpu::Buffer, floats: usize, f: impl FnOnce(&[f32]) -> R) -> Res<R> {
        let bytes = (floats * 4) as u64;
        if bytes == 0 {
            return Ok(f(&[]));
        }
        let mut g = self.rb.lock().unwrap();
        if g.as_ref().is_none_or(|st| st.size() < bytes) {
            *g = Some(c.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fw_rb"),
                size: bytes.next_multiple_of(1 << 20),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let st = g.as_ref().unwrap();
        let mut enc = c.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(b, 0, st, 0, bytes);
        c.queue.submit(Some(enc.finish()));
        let sl = st.slice(..bytes);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        zi::wait(c);
        let r = {
            let m = sl.get_mapped_range().ok().ok_or("a read-back failed")?;
            match bytemuck::try_cast_slice::<u8, f32>(&m) {
                Ok(v) => f(v),
                Err(_) => f(&m.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<f32>>()),
            }
        };
        st.unmap();
        Ok(r)
    }

    fn lap(&self, c: &Ctx, t: &mut std::time::Instant, what: &str) {
        if self.prof {
            zi::wait(c);
            eprintln!("flito wgpu {what}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            *t = std::time::Instant::now();
        }
    }

    /// Run a stage under a validation scope: a failed command buffer is an
    /// error (the host path redoes the stage).
    fn scoped<R>(&mut self, f: impl FnOnce(&mut Self, &Ctx) -> Res<R>) -> Res<R> {
        let c = zi::zctx().ok_or("no adapter with matrix units")?;
        let _op = c.op_gate.enter();
        let _gate = c.mm_gate.lock().unwrap();
        let sc = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let r = f(self, c);
        if let Some(e) = pollster::block_on(sc.pop()) {
            return Err(format!("a command buffer failed: {e}"));
        }
        r
    }

    // ── the stages ──

    fn run_cond(&mut self, c: &Ctx, x0: &[f32], n: usize, layers: usize, take: &[usize], cols: &[f32]) -> Res<Vec<f32>> {
        let (d, heads, hd) = (1024usize, 16usize, 64usize);
        if x0.len() != n * d {
            return Err("DINO tokens of the wrong size".into());
        }
        let nt = take.len();
        let dd = nt * d;
        let (dl, kc, kcp) = {
            let e = self.plane("enc.learnable_model")?;
            (e.n, e.k, e.kp)
        };
        let dc = dd + dl;
        let np = cols.len() / kc;
        let nx = n - np;
        let p = zi::pad_rows(n);
        let mut t = std::time::Instant::now();
        self.need(c, "fd x", p * d * 4)?;
        self.need(c, "fd xn", p * 4 * d * 2)?;
        self.need(c, "fd y", p * 4 * d * 4)?;
        self.need(c, "fd pan", p * 3 * d * 2)?;
        self.need(c, "fd att", p * d * 2)?;
        self.need(c, "fd cat", p * dd * 4)?;
        self.need(c, "fw cond", p * dc * 4)?;
        self.need(c, "fd up", np * kc * 4)?;
        self.need(c, "fd u16", zi::pad_rows(np) * kcp * 2)?;
        self.need(c, "fw sp", 16)?;
        c.queue.write_buffer(self.b("fd x"), 0, bytemuck::cast_slice(x0));
        c.queue.write_buffer(self.b("fd up"), 0, bytemuck::cast_slice(cols));
        let (x, xn, y, pan, att, cat, cond) = (self.b("fd x"), self.b("fd xn"), self.b("fd y"), self.b("fd pan"), self.b("fd att"), self.b("fd cat"), self.b("fw cond"));
        let mut k = ZCalls::default();
        let mut slot = 0usize;
        for i in 0..layers {
            let b = format!("dino.blocks.{i}");
            self.norm16(c, &mut k, x, n, d, self.v(&format!("{b}.norm1.weight"))?, self.v(&format!("{b}.norm1.bias"))?, 1e-6, 0, 0, xn);
            self.lin(c, &mut k, &format!("{b}.attn.qkv"), xn, n, y, false)?;
            self.pack(c, &mut k, y, (0, 3 * d), n, 3 * d, self.v(&format!("{b}.attn.qkv.bias"))?, NONE, pan, (0, 3 * d));
            self.flash(c, &mut k, pan, pan, n, n, heads, hd, 3 * d, att)?;
            self.lin(c, &mut k, &format!("{b}.attn.proj"), att, n, y, false)?;
            self.resid(c, &mut k, x, 0, y, 0, n, d, self.v(&format!("{b}.ls1.gamma"))?, self.v(&format!("{b}.attn.proj.bias"))?);
            self.norm16(c, &mut k, x, n, d, self.v(&format!("{b}.norm2.weight"))?, self.v(&format!("{b}.norm2.bias"))?, 1e-6, 0, 0, xn);
            let ff = self.lin(c, &mut k, &format!("{b}.mlp.fc1"), xn, n, y, false)?;
            self.act(c, &mut k, y, n, ff, self.v(&format!("{b}.mlp.fc1.bias"))?, 1, Some(xn));
            self.lin(c, &mut k, &format!("{b}.mlp.fc2"), xn, n, y, false)?;
            self.resid(c, &mut k, x, 0, y, 0, n, d, self.v(&format!("{b}.ls2.gamma"))?, self.v(&format!("{b}.mlp.fc2.bias"))?);
            if take.contains(&i) {
                self.rows(c, &mut k, x, (0, d), cat, (slot * d, dd), n, d);
                slot += 1;
            }
        }
        if slot != nt {
            return Err("a taken DINO block is past the last".into());
        }
        // the taken blocks normed together (no affine) into columns 0..dd
        self.norm(c, &mut k, cat, (0, dd), n, dd, NONE, NONE, 1e-5, 0, 0, None, Some((cond, 0, dc)));
        // the paddings, then the learned RGBA patches, into columns dd..dc
        self.rows(c, &mut k, &self.cwb, (self.pads as usize, dl), cond, (dd, dc), nx, dl);
        let (up, u16b) = (self.b("fd up"), self.b("fd u16"));
        self.half(c, &mut k, up, np, kc, kcp, u16b);
        self.lin(c, &mut k, "enc.learnable_model", u16b, np, y, true)?;
        self.rows(c, &mut k, y, (0, dl), cond, (nx * dc + dd, dc), np, dl);
        self.submit(c, k);
        self.lap(c, &mut t, "cond");
        let out = self.read(c, self.b("fw cond"), n * dc)?;
        self.cond_key = Some(key_of(&out));
        self.lap(c, &mut t, "cond download");
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dit(&mut self, c: &Ctx, x0: &[f32], time: &[f32], cond: &[f32], nc: usize, blocks: usize, cond_here: bool) -> Res<Vec<f32>> {
        let (d, heads, hd, ff) = (1536usize, 24usize, 64usize, 3072usize);
        let (dz, zk) = {
            let z = self.plane("dit.z_proj")?;
            (z.k, z.kp)
        };
        let nl = x0.len() / dz;
        let nt = time.len() / d;
        let n = nl + nc + nt;
        let dc = cond.len() / nc;
        let p = zi::pad_rows(n);
        let mut t = std::time::Instant::now();
        self.need(c, "ft x", p * d * 4)?;
        self.need(c, "ft xn", p * d * 2)?;
        self.need(c, "ft xh", p * ff * 2)?;
        self.need(c, "ft y", p * 3 * d * 4)?;
        self.need(c, "ft pan", p * 3 * d * 2)?;
        self.need(c, "ft att", p * d * 2)?;
        let cond_bytes = zi::pad_rows(nc) * dc * 4;
        let cond_here = cond_here && self.bufs.get("fw cond").is_some_and(|(_, b)| *b >= cond_bytes as u64);
        self.need(c, "fw cond", cond_bytes)?;
        self.need(c, "ft c16", zi::pad_rows(nc) * dc * 2)?;
        self.need(c, "ft up", nl * dz * 4)?;
        self.need(c, "fw sp", p * 128 * 4)?;
        let fin = self.plane("dit.modality_final_layers.0.linear")?;
        let (fn_, fnp) = (fin.n, fin.np);
        c.queue.write_buffer(self.b("ft up"), 0, bytemuck::cast_slice(x0));
        if !cond_here {
            c.queue.write_buffer(self.b("fw cond"), 0, bytemuck::cast_slice(cond));
        }
        c.queue.write_buffer(self.b("ft x"), ((nl + nc) * d * 4) as u64, bytemuck::cast_slice(time));
        let (x, xn, xh, y, pan, att) = (self.b("ft x"), self.b("ft xn"), self.b("ft xh"), self.b("ft y"), self.b("ft pan"), self.b("ft att"));
        let (condb, c16, up) = (self.b("fw cond"), self.b("ft c16"), self.b("ft up"));
        let mut k = ZCalls::default();
        // the latents: z_proj of the noise in f32, its bias, the positions
        {
            let z = self.plane("dit.z_proj")?;
            let total = nl * d;
            let u = zi::ubuf(c, &[dz as u32, zk as u32, d as u32, total as u32, self.v("dit.z_proj.bias")?, d as u32, 0, 0]);
            let bg = zi::bg(c, &self.pipes.lin, &[up, &z.buf, &self.cwb, x, &u]);
            k.push(Class::Rows, Call { pipe: self.pipes.lin.clone(), bg, grid: grid1(total) });
        }
        if self.pos != NONE {
            self.resid(c, &mut k, x, 0, &self.cwb, self.pos as usize, nl, d, NONE, NONE);
        }
        // the image tokens through y_proj, into rows nl..nl + nc
        self.half(c, &mut k, condb, nc, dc, dc, c16);
        let r = self.lin(c, &mut k, "dit.cond_embedder.y_proj.fc1", c16, nc, y, false)?;
        self.act(c, &mut k, y, nc, r, self.v("dit.cond_embedder.y_proj.fc1.bias")?, 2, Some(xn));
        self.lin(c, &mut k, "dit.cond_embedder.y_proj.fc2", xn, nc, y, true)?;
        self.rows(c, &mut k, y, (0, d), x, (nl * d, d), nc, d);
        let eps = crate::flito::DIT_RMS_EPS;
        self.norm16(c, &mut k, x, n, d, self.v("dit.shared_blocks.0.norm1.scale")?, NONE, eps, 1, 0, xn);
        for i in 0..blocks {
            let b = format!("dit.shared_blocks.{i}");
            self.lin(c, &mut k, &format!("{b}.attn.linear_qkv"), xn, n, y, false)?;
            let bq = self.v(&format!("{b}.attn.linear_qkv.bias"))?;
            self.pack(c, &mut k, y, (0, 3 * d), n, d, bq, self.v(&format!("{b}.attn.rmsnorm_q.scale"))?, pan, (0, 3 * d));
            self.pack(c, &mut k, y, (d, 3 * d), n, d, bq + d as u32, self.v(&format!("{b}.attn.rmsnorm_k.scale"))?, pan, (d, 3 * d));
            self.pack(c, &mut k, y, (2 * d, 3 * d), n, d, bq + 2 * d as u32, NONE, pan, (2 * d, 3 * d));
            self.flash(c, &mut k, pan, pan, n, n, heads, hd, 3 * d, att)?;
            self.lin(c, &mut k, &format!("{b}.attn.linear_out"), att, n, y, false)?;
            let (g, bo) = (self.v(&format!("{b}.attn_scale"))?, self.v(&format!("{b}.attn.linear_out.bias"))?);
            self.rn(c, &mut k, x, y, n, d, g, bo, self.v(&format!("{b}.norm2.scale"))?, NONE, eps, 1, xn);
            let w13 = self.plane(&format!("{b}.mlp.w13"))?;
            self.mm(c, &mut k, w13, xn, n, xh, ff, 0, Epi::SwiGlu)?;
            self.lin(c, &mut k, &format!("{b}.mlp.w2"), xh, n, y, false)?;
            let (g, bo) = (self.v(&format!("{b}.mlp_scale"))?, self.v(&format!("{b}.mlp.w2.bias"))?);
            if i + 1 < blocks {
                let next = self.v(&format!("dit.shared_blocks.{}.norm1.scale", i + 1))?;
                self.rn(c, &mut k, x, y, n, d, g, bo, next, NONE, eps, 1, xn);
            } else {
                self.resid(c, &mut k, x, 0, y, 0, n, d, g, bo);
            }
        }
        self.norm16(c, &mut k, x, nl, d, self.v("dit.modality_final_layers.0.norm.scale")?, NONE, eps, 1, 0, xn);
        let sp = self.b("fw sp");
        self.mm(c, &mut k, self.plane("dit.modality_final_layers.0.linear")?, xn, nl, sp, fnp, 0, Epi::F32)?;
        self.submit(c, k);
        self.lap(c, &mut t, "dit");
        let raw = self.read(c, self.b("fw sp"), nl * fnp)?;
        let bias = self.model.tensor("dit.modality_final_layers.0.linear.bias").map(|_| crate::dit::cmf_f32(&self.model, "dit.modality_final_layers.0.linear.bias")).transpose()?;
        let mut u = vec![0f32; nl * fn_];
        for r in 0..nl {
            for j in 0..fn_ {
                u[r * fn_ + j] = raw[r * fnp + j] + bias.as_ref().map_or(0.0, |b| b[j]);
            }
        }
        Ok(u)
    }

    /// A perceiver block: cross-attention of the queries `q` `[nq][dq]` to
    /// the tokens `kv` `[nk][dk]`, its MLP, then the self-attention layers
    /// (inside the windows of `wins` where given) with theirs. Scratch
    /// "fp …" sized by the caller.
    #[allow(clippy::too_many_arguments)]
    fn perceiver(&self, c: &Ctx, k: &mut ZCalls, p: &str, q: &wgpu::Buffer, nq: usize, dq: usize, kv: &wgpu::Buffer, nk: usize, dk: usize, heads: usize, wins: &[(u32, u32, u32)]) -> Res<()> {
        let (xn, xh, y, y2, kn, kvp, pq, pk, att) =
            (self.b("fp xn"), self.b("fp xh"), self.b("fp y"), self.b("fp y2"), self.b("fp kn"), self.b("fp kvp"), self.b("fp pq"), self.b("fp pk"), self.b("fp att"));
        let has = |s: &str| self.planes.contains_key(s);
        let src = if has(&format!("{p}.kv_linear")) {
            self.norm16(c, k, kv, nk, dk, NONE, NONE, 0.0, 2, 0, kn);
            self.lin(c, k, &format!("{p}.kv_linear"), kn, nk, kvp, true)?;
            kvp
        } else {
            kv
        };
        // cross-attention
        let a = format!("{p}.ca_layer");
        self.norm16(c, k, src, nk, dk, self.v(&format!("{a}.layernorm_kv.weight"))?, self.vo(&format!("{a}.layernorm_kv.bias")), 1e-5, 0, 0, kn);
        let dkv = self.lin(c, k, &format!("{a}.linear_kv"), kn, nk, y2, false)? / 2;
        self.norm16(c, k, q, nq, dq, self.v(&format!("{a}.layernorm_q.weight"))?, self.vo(&format!("{a}.layernorm_q.bias")), 1e-5, 0, 0, xn);
        self.lin(c, k, &format!("{a}.linear_q"), xn, nq, y, false)?;
        let hd = dkv / heads;
        let ld = 3 * dkv;
        let bkv = self.vo(&format!("{a}.linear_kv.bias"));
        let bkv_v = if bkv == NONE { NONE } else { bkv + dkv as u32 };
        self.pack(c, k, y, (0, dkv), nq, dkv, self.vo(&format!("{a}.linear_q.bias")), self.v(&format!("{a}.rmsnorm_q.scale"))?, pq, (0, ld));
        self.pack(c, k, y2, (0, 2 * dkv), nk, dkv, bkv, self.v(&format!("{a}.rmsnorm_k.scale"))?, pk, (dkv, ld));
        self.pack(c, k, y2, (dkv, 2 * dkv), nk, dkv, bkv_v, NONE, pk, (2 * dkv, ld));
        self.flash(c, k, pq, pk, nq, nk, heads, hd, ld, att)?;
        self.lin(c, k, &format!("{a}.linear_out"), att, nq, y, false)?;
        self.resid(c, k, q, 0, y, 0, nq, dq, NONE, self.vo(&format!("{a}.linear_out.bias")));
        self.mlp(c, k, &format!("{p}.ca_mlp"), &format!("{p}.ca_ln"), q, nq, dq, xn, xh, y)?;
        // self-attention layers
        let mut i = 0;
        while has(&format!("{p}.sa_layers.{i}.linear_qkv")) {
            let s = format!("{p}.sa_layers.{i}");
            self.norm16(c, k, q, nq, dq, self.v(&format!("{p}.ln1_layers.{i}.weight"))?, self.vo(&format!("{p}.ln1_layers.{i}.bias")), 1e-6, 0, 0, xn);
            let d3 = self.lin(c, k, &format!("{s}.linear_qkv"), xn, nq, y, false)?;
            let d = d3 / 3;
            let hd = d / heads;
            let b = self.vo(&format!("{s}.linear_qkv.bias"));
            let bo = |o: usize| if b == NONE { NONE } else { b + o as u32 };
            self.pack(c, k, y, (0, d3), nq, d, bo(0), self.v(&format!("{s}.rmsnorm_q.scale"))?, pq, (0, d3));
            self.pack(c, k, y, (d, d3), nq, d, bo(d), self.v(&format!("{s}.rmsnorm_k.scale"))?, pq, (d, d3));
            self.pack(c, k, y, (2 * d, d3), nq, d, bo(2 * d), NONE, pq, (2 * d, d3));
            match wins.get(i) {
                Some(&(oo, wo, so)) => {
                    if hd != 64 {
                        return Err("windowed attention takes head width 64".into());
                    }
                    let scale = 1.0 / (hd as f32).sqrt();
                    let u = zi::ubuf(c, &[nq as u32, d as u32, d3 as u32, oo, wo, so, scale.to_bits(), 0]);
                    let bg = zi::bg(c, &self.pipes.window, &[pq, att, self.b("fg tab"), &u]);
                    k.push(Class::Flash, Call { pipe: self.pipes.window.clone(), bg, grid: ((nq as u32).div_ceil(64), heads as u32, 1) });
                }
                None => self.flash(c, k, pq, pq, nq, nq, heads, hd, d3, att)?,
            }
            self.lin(c, k, &format!("{s}.linear_out"), att, nq, y, false)?;
            self.resid(c, k, q, 0, y, 0, nq, dq, NONE, self.vo(&format!("{s}.linear_out.bias")));
            self.mlp(c, k, &format!("{p}.mlp_layers.{i}"), &format!("{p}.ln2_layers.{i}"), q, nq, dq, xn, xh, y)?;
            i += 1;
        }
        Ok(())
    }

    /// `x += mlp(LN(x))`: timm's (fc1, tanh GELU, fc2) or the packed SwiGLU.
    #[allow(clippy::too_many_arguments)]
    fn mlp(&self, c: &Ctx, k: &mut ZCalls, p: &str, ln: &str, x: &wgpu::Buffer, n: usize, d: usize, xn: &wgpu::Buffer, xh: &wgpu::Buffer, y: &wgpu::Buffer) -> Res<()> {
        self.norm16(c, k, x, n, d, self.v(&format!("{ln}.weight"))?, self.vo(&format!("{ln}.bias")), 1e-6, 0, 0, xn);
        if self.planes.contains_key(&format!("{p}.w12")) {
            let r = self.lin(c, k, &format!("{p}.w12"), xn, n, y, false)?;
            self.glu(c, k, y, n, r / 2, self.vo(&format!("{p}.w12.bias")), xh);
            self.lin(c, k, &format!("{p}.w3"), xh, n, y, false)?;
            self.resid(c, k, x, 0, y, 0, n, d, NONE, self.vo(&format!("{p}.w3.bias")));
        } else {
            let r = self.lin(c, k, &format!("{p}.fc1"), xn, n, y, false)?;
            self.act(c, k, y, n, r, self.vo(&format!("{p}.fc1.bias")), 2, Some(xh));
            self.lin(c, k, &format!("{p}.fc2"), xh, n, y, false)?;
            self.resid(c, k, x, 0, y, 0, n, d, NONE, self.vo(&format!("{p}.fc2.bias")));
        }
        Ok(())
    }

    /// An output head: LN, SwiGLU, LN, linear with bias, into `out` f32.
    #[allow(clippy::too_many_arguments)]
    fn head(&self, c: &Ctx, k: &mut ZCalls, p: &str, x: &wgpu::Buffer, n: usize, d: usize, out: &wgpu::Buffer) -> Res<usize> {
        let (xn, xh, y, y2) = (self.b("fp xn"), self.b("fp xh"), self.b("fp y"), self.b("fp y2"));
        self.norm16(c, k, x, n, d, self.v(&format!("{p}.0.weight"))?, self.vo(&format!("{p}.0.bias")), 1e-6, 0, 0, xn);
        let r = self.lin(c, k, &format!("{p}.1.w12"), xn, n, y, false)?;
        self.glu(c, k, y, n, r / 2, self.vo(&format!("{p}.1.w12.bias")), xh);
        let r = self.lin(c, k, &format!("{p}.1.w3"), xh, n, y2, true)?;
        self.norm16(c, k, y2, n, r, self.v(&format!("{p}.2.norm_final.weight"))?, self.vo(&format!("{p}.2.norm_final.bias")), 1e-6, 0, 0, xn);
        self.lin(c, k, &format!("{p}.2.linear"), xn, n, out, true)
    }

    /// The perceivers' scratch for `nq` queries of `dq` and `nk` tokens.
    fn need_perceiver(&mut self, c: &Ctx, nq: usize, nk: usize) -> Res<()> {
        let (pq, pk) = (zi::pad_rows(nq), zi::pad_rows(nk));
        let pm = pq.max(pk);
        self.need(c, "fp xn", pm * 4096 * 2)?;
        self.need(c, "fp xh", pq * 4096 * 2)?;
        self.need(c, "fp y", pm * 4096 * 4)?;
        self.need(c, "fp y2", pm * 4096 * 4)?;
        self.need(c, "fp kn", pk * 1024 * 2)?;
        self.need(c, "fp kvp", pk * 1024 * 4)?;
        self.need(c, "fp pq", pm * 3 * 1024 * 2)?;
        self.need(c, "fp pk", pk * 3 * 1024 * 2)?;
        self.need(c, "fp att", pq * 1024 * 2)?;
        self.need(c, "fw sp", pm * 3200 * 4)
    }

    fn run_vox(&mut self, c: &Ctx, q0: &[f32], lat: &[f32], nk: usize) -> Res<Vec<f32>> {
        let dq = 512usize;
        let nq = q0.len() / dq;
        let dl = lat.len() / nk;
        let mut t = std::time::Instant::now();
        let (pq, pk) = (zi::pad_rows(nq), zi::pad_rows(nk));
        self.need(c, "fv q0", nq * dq * 4)?;
        self.need(c, "fv q", pq * dq * 4)?;
        self.need(c, "fv kv", pk * dq * 4)?;
        self.need(c, "fv up", nk * dl * 4)?;
        self.need_perceiver(c, nq, nk)?;
        let key = key_of(q0);
        if self.vox_q != Some(key) {
            c.queue.write_buffer(self.b("fv q0"), 0, bytemuck::cast_slice(q0));
            self.vox_q = Some(key);
        }
        c.queue.write_buffer(self.b("fv up"), 0, bytemuck::cast_slice(lat));
        {
            let mut enc = c.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(self.b("fv q0"), 0, self.b("fv q"), 0, (nq * dq * 4) as u64);
            c.queue.submit(Some(enc.finish()));
        }
        let (q, kv, up) = (self.b("fv q"), self.b("fv kv"), self.b("fv up"));
        let mut k = ZCalls::default();
        {
            let w = self.plane("vox.input_linear")?;
            if w.n != dq || w.k != dl {
                return Err("the voxel decoder's input projection is not 32 → 512".into());
            }
            let total = nk * dq;
            let u = zi::ubuf(c, &[dl as u32, w.kp as u32, dq as u32, total as u32, self.v("vox.input_linear.bias")?, dq as u32, 0, 0]);
            let bg = zi::bg(c, &self.pipes.lin, &[up, &w.buf, &self.cwb, kv, &u]);
            k.push(Class::Rows, Call { pipe: self.pipes.lin.clone(), bg, grid: grid1(total) });
        }
        let mut i = 0;
        while self.at.contains_key(&format!("vox.net.encoder.blocks.{i}.ca_ln.weight")) {
            self.perceiver(c, &mut k, &format!("vox.net.encoder.blocks.{i}"), q, nq, dq, kv, nk, dq, crate::flito::VOX_HEADS, &[])?;
            i += 1;
        }
        let (xn, y) = (self.b("fp xn"), self.b("fp y"));
        self.norm16(c, &mut k, q, nq, dq, self.v("vox.final_layer.norm_final.weight")?, self.v("vox.final_layer.norm_final.bias")?, 1e-6, 0, 0, xn);
        let r = self.lin(c, &mut k, "vox.final_layer.linear", xn, nq, y, true)?;
        self.submit(c, k);
        let o = self.read(c, self.b("fp y"), nq * r)?;
        self.lap(c, &mut t, "voxel decoder");
        Ok(o)
    }

    /// A 3x3x3 convolution of `x16` `[s³][ci]` into `y` `[s³][co]` (bias
    /// added when `bias`).
    #[allow(clippy::too_many_arguments)]
    fn conv3(&self, c: &Ctx, k: &mut ZCalls, name: &str, x16: &wgpu::Buffer, s: usize, y: &wgpu::Buffer, bias: bool) -> Res<usize> {
        let pl = self.plane(name)?;
        let vox = s * s * s;
        let (c8, kp8) = (pl.k / 27 / 8, pl.kp / 8);
        let total = vox * kp8;
        let col = self.b("fs col");
        let u = zi::ubuf(c, &[s as u32, c8 as u32, kp8 as u32, total as u32]);
        let bg = zi::bg(c, &self.pipes.im2col, &[x16, col, &u]);
        k.push(Class::Rows, Call { pipe: self.pipes.im2col.clone(), bg, grid: grid1(total) });
        self.lin(c, k, name, col, vox, y, bias)
    }

    fn run_ss(&mut self, c: &Ctx, z: &[f32], s0: usize) -> Res<(Vec<f32>, usize)> {
        let mut t = std::time::Instant::now();
        let mut s = s0;
        let ci0 = z.len() / (s * s * s);
        // every convolution's grid: the widest im2col, output and input
        let (mut colw, mut big, mut top) = (0usize, z.len(), s);
        {
            let mut lv = s;
            let mut see = |name: String, lv: usize| -> Res<()> {
                let pl = self.plane(&name)?;
                let rows = zi::pad_rows(lv * lv * lv);
                colw = colw.max(rows * pl.kp);
                big = big.max(rows * pl.n.max(pl.k / 27));
                Ok(())
            };
            see("ss.input_layer".into(), lv)?;
            let mut i = 0;
            while self.planes.contains_key(&format!("ss.middle_block.{i}.conv1")) {
                see(format!("ss.middle_block.{i}.conv1"), lv)?;
                see(format!("ss.middle_block.{i}.conv2"), lv)?;
                i += 1;
            }
            let mut i = 0;
            loop {
                let p = format!("ss.blocks.{i}");
                if self.planes.contains_key(&format!("{p}.conv1")) {
                    see(format!("{p}.conv1"), lv)?;
                    see(format!("{p}.conv2"), lv)?;
                } else if self.planes.contains_key(&format!("{p}.conv")) {
                    see(format!("{p}.conv"), lv)?;
                    lv *= 2;
                } else {
                    break;
                }
                i += 1;
            }
            see("ss.out_layer.2".into(), lv)?;
            top = top.max(lv);
        }
        let pb = zi::pad_rows(top * top * top);
        self.need(c, "fs ha", big * 4)?;
        self.need(c, "fs hb", big * 4)?;
        self.need(c, "fs ht", big * 4)?;
        self.need(c, "fs h16", big * 2)?;
        self.need(c, "fs col", colw * 2)?;
        self.need(c, "fw sp", pb * 128 * 4)?;
        c.queue.write_buffer(self.b("fs ht"), 0, bytemuck::cast_slice(z));
        let (mut h, mut h2, tb, h16) = (self.b("fs ha"), self.b("fs hb"), self.b("fs ht"), self.b("fs h16"));
        let mut k = ZCalls::default();
        self.norm16(c, &mut k, tb, s * s * s, ci0, NONE, NONE, 0.0, 2, 0, h16);
        let mut ch = self.conv3(c, &mut k, "ss.input_layer", h16, s, h, true)?;
        let res = |k: &mut ZCalls, p: &str, h: &wgpu::Buffer, s: usize, ch: usize| -> Res<()> {
            let vox = s * s * s;
            self.norm16(c, k, h, vox, ch, self.v(&format!("{p}.norm1.weight"))?, self.v(&format!("{p}.norm1.bias"))?, 1e-5, 0, 3, h16);
            self.conv3(c, k, &format!("{p}.conv1"), h16, s, tb, true)?;
            self.norm16(c, k, tb, vox, ch, self.v(&format!("{p}.norm2.weight"))?, self.v(&format!("{p}.norm2.bias"))?, 1e-5, 0, 3, h16);
            self.conv3(c, k, &format!("{p}.conv2"), h16, s, tb, false)?;
            self.resid(c, k, h, 0, tb, 0, vox, ch, NONE, self.v(&format!("{p}.conv2.bias"))?);
            Ok(())
        };
        let mut i = 0;
        while self.planes.contains_key(&format!("ss.middle_block.{i}.conv1")) {
            res(&mut k, &format!("ss.middle_block.{i}"), h, s, ch)?;
            i += 1;
        }
        let mut i = 0;
        loop {
            let p = format!("ss.blocks.{i}");
            if self.planes.contains_key(&format!("{p}.conv1")) {
                res(&mut k, &p, h, s, ch)?;
            } else if self.planes.contains_key(&format!("{p}.conv")) {
                let vox = s * s * s;
                self.norm16(c, &mut k, h, vox, ch, NONE, NONE, 0.0, 2, 0, h16);
                let co = self.conv3(c, &mut k, &format!("{p}.conv"), h16, s, tb, true)?;
                let cn = co / 8;
                let total = 8 * vox * cn;
                let u = zi::ubuf(c, &[s as u32, cn as u32, total as u32, 0]);
                let bg = zi::bg(c, &self.pipes.shuffle, &[tb, h2, &u]);
                k.push(Class::Rows, Call { pipe: self.pipes.shuffle.clone(), bg, grid: grid1(total) });
                std::mem::swap(&mut h, &mut h2);
                s *= 2;
                ch = cn;
            } else {
                break;
            }
            i += 1;
        }
        let vox = s * s * s;
        self.norm16(c, &mut k, h, vox, ch, self.v("ss.out_layer.0.weight")?, self.v("ss.out_layer.0.bias")?, 1e-5, 0, 3, h16);
        self.conv3(c, &mut k, "ss.out_layer.2", h16, s, tb, true)?;
        self.submit(c, k);
        let o = self.read(c, tb, vox)?;
        self.lap(c, &mut t, "sparse-structure decoder");
        Ok((o, s))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gs(&mut self, c: &Ctx, inp: &[f32], cols: usize, lat: &[f32], nk: usize, windows: [&Windows; 2], cells: Option<&[[f32; 3]]>) -> Res<GsOut> {
        let n = inp.len() / cols;
        let dq = 512usize;
        let mut t = std::time::Instant::now();
        let kp = self.plane("gs.point_linear")?.kp;
        let pn = zi::pad_rows(n);
        let per = crate::flito::GS_PER_CELL;
        self.need(c, "fg q", pn * dq * 4)?;
        self.need(c, "fg tmp", pn * dq * 4)?;
        self.need(c, "fg kv", zi::pad_rows(nk) * 32 * 4)?;
        self.need(c, "fg up", n * cols * 4)?;
        self.need(c, "fg i16", pn * kp * 2)?;
        self.need(c, "fg so", pn * 640 * 4)?;
        self.need(c, "fg co", pn * 3136 * 4)?;
        self.need_perceiver(c, n, nk)?;
        // the windows' tables in one upload: order, window of each position, starts
        let mut tab: Vec<u32> = Vec::new();
        let mut wins = Vec::new();
        for w in windows {
            let mut win = vec![0u32; w.order.len()];
            for g in 0..w.count() {
                for p in w.starts[g]..w.starts[g + 1] {
                    win[p as usize] = g as u32;
                }
            }
            let o = tab.len() as u32;
            let l = w.order.len() as u32;
            tab.extend_from_slice(&w.order);
            tab.extend_from_slice(&win);
            tab.extend_from_slice(&w.starts);
            wins.push((o, o + l, o + 2 * l));
        }
        self.need(c, "fg tab", tab.len() * 4)?;
        if let Some(cl) = cells {
            if cl.len() != n {
                return Err("cells and point inputs differ in number".into());
            }
            self.need(c, "fg cells", n * 12)?;
            self.need(c, "fg gauss", n * per * 60 * 4)?;
            c.queue.write_buffer(self.b("fg cells"), 0, bytemuck::cast_slice(cl.as_flattened()));
        }
        c.queue.write_buffer(self.b("fg tab"), 0, bytemuck::cast_slice(&tab));
        c.queue.write_buffer(self.b("fg up"), 0, bytemuck::cast_slice(inp));
        c.queue.write_buffer(self.b("fg kv"), 0, bytemuck::cast_slice(lat));
        let (q, tmp, kv, up, i16, so, co) = (self.b("fg q"), self.b("fg tmp"), self.b("fg kv"), self.b("fg up"), self.b("fg i16"), self.b("fg so"), self.b("fg co"));
        let mut k = ZCalls::default();
        self.half(c, &mut k, up, n, cols, kp, i16);
        self.lin(c, &mut k, "gs.point_linear", i16, n, tmp, true)?;
        self.head(c, &mut k, "gs.point_mlp", tmp, n, dq, q)?;
        let mut i = 0;
        while self.at.contains_key(&format!("gs.perceiver.blocks.{i}.ca_ln.weight")) {
            self.perceiver(c, &mut k, &format!("gs.perceiver.blocks.{i}"), q, n, dq, kv, nk, 32, crate::flito::GS_HEADS, &wins)?;
            i += 1;
        }
        let rs = self.head(c, &mut k, "gs.gs_output_shape_mlp", q, n, dq, so)?;
        let rc = self.head(c, &mut k, "gs.gs_output_color_mlp", q, n, dq, co)?;
        if cells.is_none() {
            self.submit(c, k);
            let shape = self.read(c, so, n * rs)?;
            let color = self.read(c, co, n * rc)?;
            self.lap(c, &mut t, "gaussian decoder");
            return Ok(GsOut::Raw(shape, color));
        };
        use crate::flito::{MIN_SCALING, OPACITY_BIAS, REGION_SCALING, SCALING_SCALAR};
        if rs != per * 10 || rc != per * 49 {
            return Err("the heads' widths do not match the Gaussians'".into());
        }
        let total = n * per;
        let gb = self.b("fg gauss");
        let u = zi::ubuf(
            c,
            &[total as u32, per as u32, rs as u32, rc as u32, REGION_SCALING.to_bits(), SCALING_SCALAR.to_bits(), MIN_SCALING.to_bits(), OPACITY_BIAS.to_bits()],
        );
        let bg = zi::bg(c, &self.pipes.gauss, &[so, co, self.b("fg cells"), gb, &u]);
        k.push(Class::Rows, Call { pipe: self.pipes.gauss.clone(), bg, grid: grid1(total) });
        self.submit(c, k);
        self.lap(c, &mut t, "gaussian decoder");
        // planar on the device: each field copied once out of the mapping
        let g = self.read_with(c, gb, total * 60, |f| Gaussians {
            xyz: f[..3 * total].chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect(),
            rot: f[3 * total..7 * total].chunks_exact(4).map(|v| [v[0], v[1], v[2], v[3]]).collect(),
            scale: f[7 * total..10 * total].chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect(),
            opacity: f[10 * total..11 * total].to_vec(),
            opacity_logit: f[11 * total..12 * total].to_vec(),
            sh: f[12 * total..60 * total].chunks_exact(48).map(|v| v.try_into().unwrap()).collect(),
        })?;
        self.lap(c, &mut t, "gaussian download");
        Ok(GsOut::Gaussians(g))
    }
}

impl FlitoDevice for FlitoWgpu {
    fn cond(&mut self, x: &[f32], n: usize, layers: usize, take: &[usize], rgba_cols: &[f32]) -> Result<Vec<f32>, String> {
        self.cond_key = None;
        self.scoped(|s, c| s.run_cond(c, x, n, layers, take, rgba_cols))
    }
    fn dit(&mut self, x0: &[f32], time: &[f32], cond: &[f32], nc: usize, blocks: usize) -> Result<Vec<f32>, String> {
        let here = self.cond_key == Some(key_of(cond));
        self.scoped(|s, c| s.run_dit(c, x0, time, cond, nc, blocks, here))
    }
    fn vox(&mut self, q: &[f32], lat: &[f32], nk: usize) -> Result<Vec<f32>, String> {
        self.scoped(|s, c| s.run_vox(c, q, lat, nk))
    }
    fn ss(&mut self, z: &[f32], s: usize) -> Result<(Vec<f32>, usize), String> {
        self.scoped(|st, c| st.run_ss(c, z, s))
    }
    fn gs(&mut self, inp: &[f32], cols: usize, lat: &[f32], nk: usize, windows: [&Windows; 2], cells: Option<&[[f32; 3]]>) -> Result<GsOut, String> {
        self.scoped(|s, c| s.run_gs(c, inp, cols, lat, nk, windows, cells))
    }
}
