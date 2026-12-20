//! The DFlash 2 block drafter of a Qwen4 stack on wgpu/Metal (`gpu_wgpu/qwen4/dflash.rs`).
//!
//! Mirror of `gpu_cuda/qwen4/dflash.rs`:
//! - The tap of target layer `t` is the row its successor's attention half takes (buffer `x` right after
//!   `encode_hc_t` in `encode_layer`), packed into `f16` inside `taps [TAP_ROWS][tw]`.
//! - Every `q8_2f` matrix multiply reuses `gpu_wgpu::qwen4`'s tuned `q4t_q82_mvn*` kernels (`nt <= 8`, honoring
//!   `tq_p.lim` for `draft_vocab` on `lm_head`) and `q82_mm_c8` (Apple 8×8 `simdgroup_matrix` GEMM for `nt > 8`).
//! - One command encoder runs `dflash_draft` (all 5 layers, final norm, selector projection, `lm_head`, top-k,
//!   selector walk) and reads back only `2 * block` `u32` words (draft ids + confidences).
//! - Standard WGSL only (no `enable f16;`, no subgroup dependency) so every wgpu backend compiles and validates it.

use super::{
    begin_pass, finish_enc, flush_pass, storage_buf, submit, uniform_u32x4, uniform_u32x8, weight, Ctx, Pipes,
    WeightRef, MAX_WG, Q82MVN_NT, TMAX,
};
use crate::dflash::Parts;
use crate::qtensor::QTensor;
use cortiq_core::{CmfModel, TensorDtype};
use std::sync::Arc;

/// Context rows tapped into the draft attention rings.
pub(super) const TAP_ROWS: usize = 2048;
/// Chunks of rows processed by `flash_keep` when `n > TMAX`.
const KEEP_CHUNK: usize = 64;
/// Parts of a logits row for the top-k first stage.
const TK_PARTS: usize = 64;
/// Maximum block size supported by scratch buffers.
pub(crate) const MAX_BLOCK: usize = TMAX;
/// Maximum candidates per row supported by `dflash_tk_*` and `dflash_walk`.
const MAX_TOP: usize = 32;

const WGSL: &str = r#"
// ── 1. Tap target layer fold `x [nt, xs]` (last `m` rows) into f16-packed `taps [m, tw/2]` u32 ──
struct TapP { m: u32, r0: u32, h2: u32, xs: u32, tw2: u32, slot: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read>       tap_x : array<f32>;
@group(0) @binding(1) var<storage, read_write> tap_o : array<u32>;
@group(0) @binding(2) var<uniform>             tap_p : TapP;
@compute @workgroup_size(256)
fn df_tap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let total = tap_p.m * tap_p.h2;
    if (i >= total) { return; }
    let r = i / tap_p.h2;
    let j = i - r * tap_p.h2;
    let si = (tap_p.r0 + r) * tap_p.xs + j * 2u;
    let v = vec2<f32>(tap_x[si], tap_x[si + 1u]);
    tap_o[r * tap_p.tw2 + tap_p.slot * tap_p.h2 + j] = pack2x16float(v);
}

// ── 2. Unpack f16-packed `taps [row0..row0+m, tw/2]` into f32 `[m, tw]` ──
struct UfP { m: u32, row0: u32, tw2: u32, p0: u32 };
@group(0) @binding(0) var<storage, read>       uf_in  : array<u32>;
@group(0) @binding(1) var<storage, read_write> uf_out : array<f32>;
@group(0) @binding(2) var<uniform>             uf_p   : UfP;
@compute @workgroup_size(256)
fn df_taps_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let total = uf_p.m * uf_p.tw2;
    if (i >= total) { return; }
    let r = i / uf_p.tw2;
    let j = i - r * uf_p.tw2;
    let v = unpack2x16float(uf_in[(uf_p.row0 + r) * uf_p.tw2 + j]);
    let oi = (r * uf_p.tw2 + j) * 2u;
    uf_out[oi] = v.x;
    uf_out[oi + 1u] = v.y;
}

// ── 3. RMS norm, one workgroup per row (offset in `x_off` floats) ──
struct NmP { h: u32, x_off: u32, eps: f32, p0: u32 };
@group(0) @binding(0) var<storage, read>       nm_x : array<f32>;
@group(0) @binding(1) var<storage, read>       nm_w : array<f32>;
@group(0) @binding(2) var<storage, read_write> nm_y : array<f32>;
@group(0) @binding(3) var<uniform>             nm_p : NmP;
var<workgroup> nm_red: array<f32, 256>;
@compute @workgroup_size(256)
fn df_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = nm_p.h;
    let r = wid.x;
    let xb = nm_p.x_off + r * h;
    let yb = r * h;
    var s = 0.0;
    for (var i = lid; i < h; i = i + 256u) {
        let v = nm_x[xb + i];
        s = s + v * v;
    }
    nm_red[lid] = s;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (lid < st) { nm_red[lid] = nm_red[lid] + nm_red[lid + st]; }
        workgroupBarrier();
    }
    let sc = inverseSqrt(nm_red[0] / f32(h) + nm_p.eps);
    for (var i = lid; i < h; i = i + 256u) {
        nm_y[yb + i] = nm_x[xb + i] * sc * nm_w[i];
    }
}

// ── 4. Grouped causal row convolution (vec4<f32>, `hs % 4 == 0`, `gs % 4 == 0`) ──
struct CvP { hs: u32, kn: u32, gs: u32, stage: u32, rows: u32, add_y: u32, pr: u32, groups: u32 };
@group(0) @binding(0) var<storage, read>       cv_x : array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       cv_d : array<f32>;
@group(0) @binding(2) var<storage, read>       cv_b : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> cv_y : array<vec4<f32>>;
@group(0) @binding(4) var<uniform>             cv_p : CvP;
@compute @workgroup_size(64)
fn df_conv4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i4 = gid.x;
    let r = gid.y;
    let hs4 = cv_p.hs >> 2u;
    if (i4 >= hs4 || r >= cv_p.rows) { return; }
    let g = (i4 << 2u) / cv_p.gs;
    let omax = min(cv_p.kn, r + 1u);
    var acc = vec4<f32>(0.0);
    for (var o = 0u; o < omax; o = o + 1u) {
        let so = cv_p.stage * cv_p.kn + o;
        let dv = cv_d[r * cv_p.pr + so * cv_p.groups + g];
        let bv = cv_b[so * hs4 + i4];
        let xv = cv_x[(r - o) * hs4 + i4];
        acc = acc + (bv + vec4<f32>(dv)) * xv;
    }
    let at = r * hs4 + i4;
    if (cv_p.add_y != 0u) {
        cv_y[at] = cv_y[at] + acc;
    } else {
        cv_y[at] = acc;
    }
}

// ── 5. Q / K head RMS norm + NeoX RoPE in place (`hd <= 256`) ──
struct QkP { heads: u32, hd: u32, pos0: u32, rotary: u32, eps: f32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read_write> qk_x   : array<f32>;
@group(0) @binding(1) var<storage, read>       qk_w   : array<f32>;
@group(0) @binding(2) var<storage, read>       qk_inv : array<f32>;
@group(0) @binding(3) var<uniform>             qk_p   : QkP;
var<workgroup> qk_red: array<f32, 256>;
var<workgroup> qk_buf: array<f32, 256>;
@compute @workgroup_size(256)
fn df_qk(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let hd = qk_p.hd;
    let h = wid.x;
    let r = wid.y;
    let base = (r * qk_p.heads + h) * hd;
    var v = 0.0;
    if (lid < hd) { v = qk_x[base + lid]; }
    qk_red[lid] = v * v;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (lid < st) { qk_red[lid] = qk_red[lid] + qk_red[lid + st]; }
        workgroupBarrier();
    }
    let sc = inverseSqrt(qk_red[0] / f32(hd) + qk_p.eps);
    if (lid < hd) { qk_buf[lid] = v * sc * qk_w[lid]; }
    workgroupBarrier();
    if (lid >= hd) { return; }
    var ov = qk_buf[lid];
    if (qk_p.rotary != 0u) {
        let half = hd >> 1u;
        let idx = select(lid - half, lid, lid < half);
        let ang = f32(qk_p.pos0 + r) * qk_inv[idx];
        let cs = cos(ang);
        let sn = sin(ang);
        if (lid < half) {
            ov = qk_buf[lid] * cs - qk_buf[lid + half] * sn;
        } else {
            ov = qk_buf[lid] * cs + qk_buf[lid - half] * sn;
        }
    }
    qk_x[base + lid] = ov;
}

// ── 6. Context rows into layer rings: k normed+rotated, v copied verbatim into `[kv][cap][hd]` ──
struct CtxP { kv: u32, hd: u32, cap: u32, pos0: u32, rotary: u32, eps: f32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read>       ct_k   : array<f32>;
@group(0) @binding(1) var<storage, read>       ct_v   : array<f32>;
@group(0) @binding(2) var<storage, read>       ct_w   : array<f32>;
@group(0) @binding(3) var<storage, read>       ct_inv : array<f32>;
@group(0) @binding(4) var<storage, read_write> ct_ck  : array<f32>;
@group(0) @binding(5) var<storage, read_write> ct_cv  : array<f32>;
@group(0) @binding(6) var<uniform>             ct_p   : CtxP;
var<workgroup> ct_red: array<f32, 256>;
var<workgroup> ct_buf: array<f32, 256>;
@compute @workgroup_size(256)
fn df_ctx(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let hd = ct_p.hd;
    let g = wid.x;
    let r = wid.y;
    let pos = ct_p.pos0 + r;
    let src = (r * ct_p.kv + g) * hd;
    let dst = (g * ct_p.cap + (pos & (ct_p.cap - 1u))) * hd;
    var v = 0.0;
    if (lid < hd) { v = ct_k[src + lid]; }
    ct_red[lid] = v * v;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (lid < st) { ct_red[lid] = ct_red[lid] + ct_red[lid + st]; }
        workgroupBarrier();
    }
    let sc = inverseSqrt(ct_red[0] / f32(hd) + ct_p.eps);
    if (lid < hd) { ct_buf[lid] = v * sc * ct_w[lid]; }
    workgroupBarrier();
    if (lid >= hd) { return; }
    var ov = ct_buf[lid];
    if (ct_p.rotary != 0u) {
        let half = hd >> 1u;
        let idx = select(lid - half, lid, lid < half);
        let ang = f32(pos) * ct_inv[idx];
        let cs = cos(ang);
        let sn = sin(ang);
        if (lid < half) {
            ov = ct_buf[lid] * cs - ct_buf[lid + half] * sn;
        } else {
            ov = ct_buf[lid] * cs + ct_buf[lid - half] * sn;
        }
    }
    ct_ck[dst + lid] = ov;
    ct_cv[dst + lid] = ct_v[src + lid];
}

// ── 7. Draft attention over rings `ck/cv [kv][cap][hd]` and block `kb/vb [rows][kv][hd]` (online softmax, vec4) ──
// Workgroup per `(q head, block row)`, 128 threads = 4 groups of 32 lanes (each lane owns one vec4 of `hd <= 128`).
struct AtP {
    rows: u32, nh: u32, kv: u32, hd: u32,
    lo: u32, anchor: u32, cap: u32, window: u32,
    causal: u32, scale: f32, p0: u32, p1: u32,
};
@group(0) @binding(0) var<storage, read>       at_q  : array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       at_kb : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       at_vb : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       at_ck : array<vec4<f32>>;
@group(0) @binding(4) var<storage, read>       at_cv : array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> at_y  : array<vec4<f32>>;
@group(0) @binding(6) var<uniform>             at_p  : AtP;
// 8 groups of 16 threads? No: 4 warps of 32 lanes, each warp accumulates online (m, l, o) over its strided keys.
// `hd == 128` -> `q4 == 32` lanes cover a full head in one dot reduction.
var<workgroup> at_dot: array<f32, 128>;
var<workgroup> at_wm : array<f32, 4>;
var<workgroup> at_wl : array<f32, 4>;
var<workgroup> at_wo : array<vec4<f32>, 128>;
@compute @workgroup_size(128)
fn df_attn4(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = wid.x;
    let r = wid.y;
    let g = h / (at_p.nh / at_p.kv);
    let q4 = at_p.hd >> 2u;
    let w = lid >> 5u;
    let lane = lid & 31u;
    let on = lane < q4;
    let n = at_p.anchor - at_p.lo;
    var m0 = 0u;
    if (at_p.window > 0u) {
        let endp = at_p.anchor + r + 1u;
        if (endp > at_p.window + at_p.lo) {
            m0 = min(n, endp - at_p.window - at_p.lo);
        }
    }
    let total = n + select(at_p.rows, r + 1u, at_p.causal != 0u);
    let cmask = at_p.cap - 1u;
    let ring_base = g * at_p.cap * q4;
    let blk_base = g * q4;
    let qv = select(vec4<f32>(0.0), at_q[(r * at_p.nh + h) * q4 + lane], on);

    // Online softmax per warp (4 warps split `m0..total`): single pass over K and V!
    // Loop bound `j0` is uniform across all 4 warps so every workgroupBarrier() is reached uniformly.
    var wm = -1e30;
    var wl = 0.0;
    var wo = vec4<f32>(0.0);
    for (var j0 = m0; j0 < total; j0 = j0 + 4u) {
        let j = j0 + w;
        let live = j < total;
        var kv = vec4<f32>(0.0);
        var vv = vec4<f32>(0.0);
        if (on && live) {
            if (j < n) {
                let ki = ring_base + ((at_p.lo + j) & cmask) * q4 + lane;
                kv = at_ck[ki];
                vv = at_cv[ki];
            } else {
                let bi = (j - n) * at_p.kv * q4 + blk_base + lane;
                kv = at_kb[bi];
                vv = at_vb[bi];
            }
        }
        at_dot[lid] = dot(qv, kv);
        workgroupBarrier();
        // Reduce 32 lanes of this warp via workgroup memory (safe without subgroup extension).
        let wb = w * 32u;
        if (lane < 16u) { at_dot[wb + lane] = at_dot[wb + lane] + at_dot[wb + lane + 16u]; }
        workgroupBarrier();
        if (lane < 8u)  { at_dot[wb + lane] = at_dot[wb + lane] + at_dot[wb + lane + 8u]; }
        workgroupBarrier();
        if (lane < 4u)  { at_dot[wb + lane] = at_dot[wb + lane] + at_dot[wb + lane + 4u]; }
        workgroupBarrier();
        if (lane < 2u)  { at_dot[wb + lane] = at_dot[wb + lane] + at_dot[wb + lane + 2u]; }
        workgroupBarrier();
        if (live) {
            let s = (at_dot[wb] + at_dot[wb + 1u]) * at_p.scale;
            let nm = max(wm, s);
            let alpha = exp(wm - nm);
            let beta = exp(s - nm);
            wl = wl * alpha + beta;
            wo = wo * alpha + vv * beta;
            wm = nm;
        }
    }
    if (lane == 0u) {
        at_wm[w] = wm;
        at_wl[w] = wl;
    }
    at_wo[lid] = wo;
    workgroupBarrier();
    if (lid >= q4) { return; }
    var gm = at_wm[0];
    gm = max(gm, at_wm[1]);
    gm = max(gm, at_wm[2]);
    gm = max(gm, at_wm[3]);
    var gl = 0.0;
    var go = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let a = exp(at_wm[k] - gm);
        gl = gl + at_wl[k] * a;
        go = go + at_wo[k * 32u + lid] * a;
    }
    let inv = select(0.0, 1.0 / gl, gl > 0.0);
    at_y[(r * at_p.nh + h) * q4 + lid] = go * inv;
}

// ── 8. silu(g) * u ──
struct GlP { n: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read>       gl_g : array<f32>;
@group(0) @binding(1) var<storage, read>       gl_u : array<f32>;
@group(0) @binding(2) var<storage, read_write> gl_y : array<f32>;
@group(0) @binding(3) var<uniform>             gl_p : GlP;
@compute @workgroup_size(256)
fn df_glu(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= gl_p.n) { return; }
    let v = gl_g[i];
    gl_y[i] = (v / (1.0 + exp(-v))) * gl_u[i];
}

// ── 9. Top-k stage 1: each part emits `k` (id, val_bits) pairs using a 1024-bin order-preserving histogram ──
struct TkP { vocab: u32, parts: u32, k: u32, row_stride: u32 };
@group(0) @binding(0) var<storage, read>       tk_rows : array<f32>;
@group(0) @binding(1) var<storage, read_write> tk_cand : array<u32>;
@group(0) @binding(2) var<uniform>             tk_p    : TkP;
var<workgroup> tk_hist : array<atomic<u32>, 1024>;
var<workgroup> tk_cv   : array<f32, 256>;
var<workgroup> tk_ci   : array<u32, 256>;
var<workgroup> tk_cnt  : atomic<u32>;
var<workgroup> tk_cut  : u32;
var<workgroup> tk_tot  : u32;
fn df_f2u(x: f32) -> u32 {
    let u = bitcast<u32>(x);
    return select(u | 0x80000000u, ~u, (u & 0x80000000u) != 0u);
}
@compute @workgroup_size(256)
fn df_tk_part(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let p = wid.x;
    let r = wid.y;
    let vocab = tk_p.vocab;
    let parts = tk_p.parts;
    let k = tk_p.k;
    let len = (vocab + parts - 1u) / parts;
    let lo = min(vocab, p * len);
    let hi = min(vocab, lo + len);
    let rb = r * tk_p.row_stride;
    let cb = (r * parts + p) * 2u * k;
    for (var i = lid; i < 1024u; i = i + 256u) {
        atomicStore(&tk_hist[i], 0u);
    }
    if (lid == 0u) {
        atomicStore(&tk_cnt, 0u);
        tk_cut = 0u;
        tk_tot = 0u;
    }
    workgroupBarrier();
    for (var i = lo + lid; i < hi; i = i + 256u) {
        let x = tk_rows[rb + i];
        if (x == x && x < 3.4e38) {
            atomicAdd(&tk_hist[df_f2u(x) >> 22u], 1u);
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        var acc = 0u;
        var cut = 0u;
        for (var b = 1024u; b > 0u; b = b - 1u) {
            let bi = b - 1u;
            acc = acc + atomicLoad(&tk_hist[bi]);
            if (acc >= k) {
                cut = bi;
                break;
            }
        }
        tk_cut = cut;
        tk_tot = acc;
    }
    workgroupBarrier();
    let cut = tk_cut;
    let tot = tk_tot;
    // Collect strictly above `cut` first (guaranteed < k), then fill from `== cut` up to 256 total.
    if (tot <= 256u) {
        for (var i = lo + lid; i < hi; i = i + 256u) {
            let x = tk_rows[rb + i];
            if (x == x && x < 3.4e38 && (df_f2u(x) >> 22u) >= cut) {
                let pos = atomicAdd(&tk_cnt, 1u);
                if (pos < 256u) {
                    tk_cv[pos] = x;
                    tk_ci[pos] = i;
                }
            }
        }
    } else {
        // Rare tie storm: collect strictly above `cut` first, then cap `== cut` to fit 256 slots.
        for (var i = lo + lid; i < hi; i = i + 256u) {
            let x = tk_rows[rb + i];
            if (x == x && x < 3.4e38 && (df_f2u(x) >> 22u) > cut) {
                let pos = atomicAdd(&tk_cnt, 1u);
                if (pos < 256u) {
                    tk_cv[pos] = x;
                    tk_ci[pos] = i;
                }
            }
        }
        workgroupBarrier();
        for (var i = lo + lid; i < hi; i = i + 256u) {
            let x = tk_rows[rb + i];
            if (x == x && x < 3.4e38 && (df_f2u(x) >> 22u) == cut) {
                let pos = atomicAdd(&tk_cnt, 1u);
                if (pos < 256u) {
                    tk_cv[pos] = x;
                    tk_ci[pos] = i;
                }
            }
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        let cnt = min(atomicLoad(&tk_cnt), 256u);
        for (var j = 0u; j < k; j = j + 1u) {
            var bv = -3.4e38;
            var bi = 0xFFFFFFFFu;
            var at = 0xFFFFFFFFu;
            for (var t = 0u; t < cnt; t = t + 1u) {
                let id = tk_ci[t];
                let v = tk_cv[t];
                if (id != 0xFFFFFFFFu && (v > bv || (v == bv && id < bi))) {
                    bv = v;
                    bi = id;
                    at = t;
                }
            }
            if (at != 0xFFFFFFFFu) {
                tk_ci[at] = 0xFFFFFFFFu;
                tk_cand[cb + j] = bi;
                tk_cand[cb + k + j] = bitcast<u32>(bv);
            } else {
                tk_cand[cb + j] = 0xFFFFFFFFu;
                tk_cand[cb + k + j] = bitcast<u32>(-3.4e38);
            }
        }
    }
}

// ── 10. Top-k stage 2: merge `parts * k` candidates per row into `rec [rows][2k]` (ids, then logit bits) ──
@group(0) @binding(0) var<storage, read>       tm_cand : array<u32>;
@group(0) @binding(1) var<storage, read_write> tm_rec  : array<u32>;
@group(0) @binding(2) var<uniform>             tm_p    : TkP;
var<workgroup> tm_id  : array<u32, 2048>;
var<workgroup> tm_val : array<f32, 2048>;
@compute @workgroup_size(64)
fn df_tk_merge(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    let parts = tm_p.parts;
    let k = tm_p.k;
    let n = min(parts * k, 2048u);
    let cbase = r * parts * 2u * k;
    for (var i = lid; i < n; i = i + 64u) {
        let p = i / k;
        let j = i - p * k;
        let po = cbase + p * 2u * k;
        tm_id[i] = tm_cand[po + j];
        tm_val[i] = bitcast<f32>(tm_cand[po + k + j]);
    }
    workgroupBarrier();
    if (lid == 0u) {
        let rb = r * 2u * k;
        for (var j = 0u; j < k; j = j + 1u) {
            var bv = -3.4e38;
            var bi = 0xFFFFFFFFu;
            var at = 0xFFFFFFFFu;
            for (var t = 0u; t < n; t = t + 1u) {
                let id = tm_id[t];
                let v = tm_val[t];
                if (id != 0xFFFFFFFFu && (v > bv || (v == bv && id < bi))) {
                    bv = v;
                    bi = id;
                    at = t;
                }
            }
            if (at != 0xFFFFFFFFu) {
                tm_id[at] = 0xFFFFFFFFu;
                tm_rec[rb + j] = bi;
                tm_rec[rb + k + j] = bitcast<u32>(bv);
            } else {
                tm_rec[rb + j] = 0u;
                tm_rec[rb + k + j] = bitcast<u32>(-3.4e38);
            }
        }
    }
}

"#;

/// Convert IEEE-754 binary16 bits to f32 without extra crate dependencies.
#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let e = (h >> 10) & 0x1F;
    let m = (h & 0x03FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut mm = m;
            let mut ee = 113u32;
            while (mm & 0x0400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            s | (ee << 23) | ((mm & 0x03FF) << 13)
        }
    } else if e == 31 {
        s | 0x7F80_0000 | (m << 13)
    } else {
        s | (((e as u32) + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Host-side selector walk: keeps the 254 MiB `pred`/`succ` f16 codebooks mmap'd out of GPU VRAM
/// (critical on 32 GiB Apple Silicon where every 500 MiB evicts MoE experts from the Metal arena).
#[allow(clippy::too_many_arguments)]
fn selector_walk_host(
    rec: &[u32],
    hp: &[f32],
    pred: &[u8],
    succ: &[u8],
    anchor: u32,
    rows: usize,
    k: usize,
    rank: usize,
    vocab: usize,
    out: &mut Vec<u32>,
    conf: &mut Vec<f32>,
) {
    let row_bytes = rank * 2;
    let mut prev = anchor as usize;
    let mut scores = vec![f32::NEG_INFINITY; k];
    for r in 0..rows {
        let ro = r * 2 * k;
        let po = prev.min(vocab - 1) * row_bytes;
        let prow = &pred[po..po + row_bytes];
        let hrow = &hp[r * rank..(r + 1) * rank];
        let mut best_at = 0usize;
        let mut best = f32::NEG_INFINITY;
        for c in 0..k {
            let tok = rec[ro + c] as usize;
            let sc = if tok < vocab {
                let so = tok * row_bytes;
                let srow = &succ[so..so + row_bytes];
                let mut dot = 0.0f32;
                for i in 0..rank {
                    let pv = f16_to_f32(u16::from_le_bytes([prow[2 * i], prow[2 * i + 1]]));
                    let sv = f16_to_f32(u16::from_le_bytes([srow[2 * i], srow[2 * i + 1]]));
                    dot += (pv * hrow[i]) * sv;
                }
                f32::from_bits(rec[ro + k + c]) + dot
            } else {
                f32::NEG_INFINITY
            };
            scores[c] = sc;
            if sc > best {
                best = sc;
                best_at = c;
            }
        }
        prev = rec[ro + best_at] as usize;
        let sum: f32 = scores.iter().map(|&v| (v - best).exp()).sum();
        out.push(prev as u32);
        conf.push(if sum > 0.0 { 1.0 / sum } else { 0.0 });
    }
}

struct DfPipes {
    tap: wgpu::ComputePipeline,
    taps_f32: wgpu::ComputePipeline,
    norm: wgpu::ComputePipeline,
    conv4: wgpu::ComputePipeline,
    qk: wgpu::ComputePipeline,
    ctx: wgpu::ComputePipeline,
    attn4: wgpu::ComputePipeline,
    glu: wgpu::ComputePipeline,
    tk_part: wgpu::ComputePipeline,
    tk_merge: wgpu::ComputePipeline,
}

impl DfPipes {
    fn new(c: &Ctx) -> Self {
        let m = super::qwen_module(c, "qwen4-dflash", WGSL);
        let mk = |ep: &str| {
            c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: None,
                module: &m,
                entry_point: Some(ep),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            tap: mk("df_tap"),
            taps_f32: mk("df_taps_f32"),
            norm: mk("df_norm"),
            conv4: mk("df_conv4"),
            qk: mk("df_qk"),
            ctx: mk("df_ctx"),
            attn4: mk("df_attn4"),
            glu: mk("df_glu"),
            tk_part: mk("df_tk_part"),
            tk_merge: mk("df_tk_merge"),
        }
    }
}

struct Lay {
    in_norm: wgpu::Buffer,
    post_norm: wgpu::Buffer,
    q_norm: wgpu::Buffer,
    k_norm: wgpu::Buffer,
    base_a: wgpu::Buffer,
    base_m: wgpu::Buffer,
    conv_a: WeightRef,
    conv_m: WeightRef,
    q: WeightRef,
    k: WeightRef,
    v: WeightRef,
    o: WeightRef,
    gate: WeightRef,
    up: WeightRef,
    down: WeightRef,
    ck: wgpu::Buffer,
    cv: wgpu::Buffer,
    window: usize,
    rotary: bool,
}

/// The DFlash 2 drafter resident on the wgpu device.
pub(crate) struct Flash {
    pipes: DfPipes,
    layers: Vec<Lay>,
    /// `slot_of[target_layer]`: tap slot written right after `encode_hc_t` (layer `t + 1`).
    slot_of: Vec<Option<usize>>,
    pub(crate) block: usize,
    causal: bool,
    hs: usize,
    tw: usize,
    ffn: usize,
    nh: usize,
    kv: usize,
    hd: usize,
    kn: usize,
    gs: usize,
    rank: usize,
    top: usize,
    vocab: usize,
    cap: usize,
    eps: f32,
    fc: WeightRef,
    hidden_norm: wgpu::Buffer,
    norm: wgpu::Buffer,
    inv: wgpu::Buffer,
    sel: WeightRef,
    /// Mmap'd sidecar holding `pred`/`succ` codebooks for host-side selector walk (saves ~254 MiB VRAM).
    sidecar: Arc<CmfModel>,
    pred_idx: usize,
    succ_idx: usize,
    mask: wgpu::Buffer,
    /// Valid positions held by the rings: `from .. to`.
    from: usize,
    to: usize,
    /// `true` once `df_tap` has written rows for the current target pass.
    pub(crate) tapped: std::cell::Cell<bool>,
    pub(crate) rounds: u64,
    pub(crate) drafted: u64,
    pub(crate) accepted: u64,
    // scratch
    taps: wgpu::Buffer,
    taps_f: wgpu::Buffer,
    t: wgpu::Buffer,
    tn: wgpu::Buffer,
    kvt: wgpu::Buffer,
    h: wgpu::Buffer,
    x: wgpu::Buffer,
    xc: wgpu::Buffer,
    dyn_: wgpu::Buffer,
    qx: wgpu::Buffer,
    kx: wgpu::Buffer,
    vx: wgpu::Buffer,
    y: wgpu::Buffer,
    blk: wgpu::Buffer,
    g: wgpu::Buffer,
    u: wgpu::Buffer,
    a: wgpu::Buffer,
    hp: wgpu::Buffer,
    logits: wgpu::Buffer,
    cand: wgpu::Buffer,
    rec: wgpu::Buffer,
    stage: wgpu::Buffer,
    stage_hp_off: u64,
    /// Total bytes owned directly by this `Flash` (excluding pinned arena matrices counted by `resident_bytes`).
    own_bytes: u64,
}

fn upload_f32(c: &Ctx, label: &str, data: &[f32]) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    })
}

fn q8_weight(c: &Ctx, qt: &QTensor, what: &str) -> Result<(WeightRef, Arc<CmfModel>, usize), String> {
    let (m, idx) = qt
        .mapped_q8_2f()
        .ok_or_else(|| format!("qwen4 wgpu: DFlash {what} is not q8_2f"))?;
    let w = weight(c, m, idx).ok_or_else(|| format!("qwen4 wgpu: failed to upload DFlash {what}"))?;
    if w.dtype != TensorDtype::Q8_2f {
        return Err(format!("qwen4 wgpu: DFlash {what} dtype is {:?}", w.dtype));
    }
    Ok((w, m.clone(), idx))
}

fn bg(c: &Ctx, pipe: &wgpu::ComputePipeline, bufs: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    c.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    })
}

impl Flash {
    pub(crate) fn new(p: &Parts, hs_target: usize, vocab_target: usize, n_layers: usize, mask: &[f32]) -> Result<Self, String> {
        let c = super::ctx().ok_or("qwen4 wgpu: no device context for DFlash")?;
        let g = &p.g;
        let refuse = [
            (g.hidden != hs_target || g.vocab != vocab_target, "a target of its width and vocabulary"),
            (g.block > MAX_BLOCK, "blocks of at most eight rows"),
            (g.taps.iter().any(|&t| t + 1 >= n_layers), "taps before the target's last layer"),
            (!g.hidden.is_multiple_of(4) || !g.conv_group.is_multiple_of(4), "hidden and conv_group multiples of 4"),
            (g.head_dim > 128 || !g.head_dim.is_multiple_of(4), "head_dim <= 128 and multiple of 4"),
            (g.selector_top == 0 || g.selector_top > MAX_TOP || g.conv_kernel == 0, "1..=32 candidates per row"),
            (!g.selector_rank.is_multiple_of(2), "even selector rank"),
            ((0..g.layers).any(|l| g.window_of(l) == 0 || g.window_of(l) > TAP_ROWS), "sliding windows <= 2048"),
            (mask.len() != hs_target, "the mask token's embedding row"),
        ];
        if let Some((_, what)) = refuse.iter().find(|(bad, _)| *bad) {
            return Err(format!("the DFlash drafter takes {what}"));
        }
        let (hs, tw, ffn, qd, kd) = (g.hidden, g.tap_width(), g.intermediate, g.heads * g.head_dim, g.kv_heads * g.head_dim);
        let cap = (TAP_ROWS + MAX_BLOCK).next_power_of_two();
        let mut pin_list: Vec<(Arc<CmfModel>, usize)> = Vec::new();
        let mut mat = |qt: &QTensor, what: &str| -> Result<WeightRef, String> {
            let (w, m, idx) = q8_weight(c, qt, what)?;
            pin_list.push((m, idx));
            Ok(w)
        };
        let own = std::cell::Cell::new(0u64);
        let own_buf = |label: &str, bytes: usize| -> wgpu::Buffer {
            own.set(own.get() + bytes as u64);
            storage_buf(c, label, bytes as u64)
        };
        let mut layers = Vec::with_capacity(g.layers);
        for (li, l) in p.layers.iter().enumerate() {
            let in_norm = upload_f32(c, "df-in-norm", &l.in_norm);
            let post_norm = upload_f32(c, "df-post-norm", &l.post_norm);
            let q_norm = upload_f32(c, "df-q-norm", &l.q_norm);
            let k_norm = upload_f32(c, "df-k-norm", &l.k_norm);
            let base_a = upload_f32(c, "df-base-a", &l.attn_base);
            let base_m = upload_f32(c, "df-base-m", &l.mlp_base);
            own.set(own.get() + in_norm.size() + post_norm.size() + q_norm.size() + k_norm.size() + base_a.size() + base_m.size());
            layers.push(Lay {
                in_norm,
                post_norm,
                q_norm,
                k_norm,
                base_a,
                base_m,
                conv_a: mat(&l.attn_proj, "attn kernel proj")?,
                conv_m: mat(&l.mlp_proj, "mlp kernel proj")?,
                q: mat(&l.q, "q_proj")?,
                k: mat(&l.k, "k_proj")?,
                v: mat(&l.v, "v_proj")?,
                o: mat(&l.o, "o_proj")?,
                gate: mat(&l.gate, "gate_proj")?,
                up: mat(&l.up, "up_proj")?,
                down: mat(&l.down, "down_proj")?,
                ck: own_buf("df-ck", cap * kd * 4),
                cv: own_buf("df-cv", cap * kd * 4),
                window: g.window_of(li),
                rotary: g.rotary(li),
            });
        }
        let fc = mat(&p.fc, "fc")?;
        let sel = mat(&p.sel, "sel")?;
        if let Some((m0, _)) = pin_list.first() {
            let idxs: Vec<usize> = pin_list.iter().map(|(_, i)| *i).collect();
            super::pin_weights(m0, &idxs);
        }
        let hidden_norm = upload_f32(c, "df-hnorm", &p.hidden_norm);
        let norm = upload_f32(c, "df-norm", &p.norm);
        let inv = upload_f32(c, "df-inv", &p.inv_freq);
        let (sidecar, pred_idx, succ_idx) = p.book_refs();
        let rows_mask: Vec<f32> = (1..g.block).flat_map(|_| mask.iter().copied()).collect();
        let mask_buf = upload_f32(c, "df-mask", &rows_mask);
        own.set(own.get() + hidden_norm.size() + norm.size() + inv.size() + mask_buf.size());

        let mut slot_of = vec![None; n_layers];
        for (j, &t) in g.taps.iter().enumerate() {
            slot_of[t + 1] = Some(j);
        }
        let n = MAX_BLOCK;
        let conv_rows = 2 * g.conv_kernel * (hs / g.conv_group);
        let rec_cap = (n * 2 * g.selector_top * 4) as u64;
        let stage_hp_off = rec_cap.next_multiple_of(256);
        let hp_cap = (n * g.selector_rank * 4) as u64;
        let stage_bytes = stage_hp_off + hp_cap;
        let stage = c.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("df-stage"),
            size: stage_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        own.set(own.get() + stage_bytes);
        let f = Self {
            pipes: DfPipes::new(c),
            layers,
            slot_of,
            block: g.block,
            causal: g.causal,
            hs,
            tw,
            ffn,
            nh: g.heads,
            kv: g.kv_heads,
            hd: g.head_dim,
            kn: g.conv_kernel,
            gs: g.conv_group,
            rank: g.selector_rank,
            top: g.selector_top,
            vocab: g.vocab,
            cap,
            eps: g.eps as f32,
            fc,
            hidden_norm,
            norm,
            inv,
            sel,
            sidecar,
            pred_idx,
            succ_idx,
            mask: mask_buf,
            from: 0,
            to: 0,
            tapped: std::cell::Cell::new(false),
            rounds: 0,
            drafted: 0,
            accepted: 0,
            taps: own_buf("df-taps", TAP_ROWS * tw * 2),
            taps_f: own_buf("df-taps-f", KEEP_CHUNK * tw * 4),
            t: own_buf("df-t", KEEP_CHUNK * hs * 4),
            tn: own_buf("df-tn", KEEP_CHUNK * hs * 4),
            kvt: own_buf("df-kvt", 2 * g.layers * KEEP_CHUNK * kd * 4),
            h: own_buf("df-h", n * hs * 4),
            x: own_buf("df-x", n * hs * 4),
            xc: own_buf("df-xc", n * hs * 4),
            dyn_: own_buf("df-dyn", n * conv_rows * 4),
            qx: own_buf("df-qx", n * qd * 4),
            kx: own_buf("df-kx", n * kd * 4),
            vx: own_buf("df-vx", n * kd * 4),
            y: own_buf("df-y", n * qd * 4),
            blk: own_buf("df-blk", n * hs * 4),
            g: own_buf("df-g", n * ffn * 4),
            u: own_buf("df-u", n * ffn * 4),
            a: own_buf("df-a", n * ffn * 4),
            hp: own_buf("df-hp", n * g.selector_rank * 4),
            logits: own_buf("df-logits", n * g.vocab * 4),
            cand: own_buf("df-cand", n * TK_PARTS * 2 * g.selector_top * 4),
            rec: own_buf("df-rec", n * 2 * g.selector_top * 4),
            stage,
            stage_hp_off,
            own_bytes: own.get(),
        };
        eprintln!(
            "qwen4 wgpu: DFlash drafter on: {} layers on target layers {:?}, block {}, {:.0} MiB extra (+pinned q8_2f)",
            g.layers,
            g.taps,
            g.block,
            f.own_bytes as f64 / (1u64 << 20) as f64
        );
        Ok(f)
    }

    pub(crate) fn own_bytes(&self) -> u64 {
        self.own_bytes
    }

    pub(crate) fn forget(&mut self) {
        self.from = 0;
        self.to = 0;
        self.tapped.set(false);
    }

    pub(crate) fn stand(&mut self, pos: usize) {
        self.to = self.to.min(pos);
    }

    pub(crate) fn slot_for(&self, li: usize) -> Option<usize> {
        self.slot_of.get(li).copied().flatten()
    }

    /// Encode tapping target layer `li`'s folded state `x` (`nt` rows, stride `xs` floats) into `self.taps`.
    pub(crate) fn encode_tap(
        &self,
        c: &Ctx,
        pass: &mut wgpu::ComputePass<'_>,
        li: usize,
        x: &wgpu::Buffer,
        xs: u32,
        nt: usize,
    ) {
        let Some(slot) = self.slot_for(li) else { return };
        let m = nt.min(TAP_ROWS);
        if m == 0 {
            return;
        }
        let r0 = nt - m;
        let h2 = self.hs / 2;
        let u = uniform_u32x8(
            c,
            [m as u32, r0 as u32, h2 as u32, xs, (self.tw / 2) as u32, slot as u32, 0, 0],
        );
        let bind = bg(c, &self.pipes.tap, &[x, &self.taps, &u]);
        pass.set_pipeline(&self.pipes.tap);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(((m * h2) as u32).div_ceil(256), 1, 1);
        self.tapped.set(true);
    }

    /// Direct `q8_2f` matmul reusing `gpu_wgpu::qwen4`'s fastest kernels (`q4t_q82_mvn*` / `q82sg*` / `q82_mm_c8`).
    #[allow(clippy::too_many_arguments)]
    fn q82(
        c: &Ctx,
        p: &Pipes,
        pass: &mut wgpu::ComputePass<'_>,
        w: &WeightRef,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        nt: usize,
        lim: usize,
    ) -> bool {
        let lim_run = if lim > 0 && lim < w.rows { lim } else { 0 };
        let rows_out = if lim_run > 0 { lim_run } else { w.rows };
        if nt == 1 {
            let long = w.cols >= 4096 && w.rows % 2 == 0;
            let sg_pick = if long { p.q82sg1.as_ref().or(p.q82sg.as_ref()) } else { p.q82sg.as_ref() };
            let one_row = long && p.q82sg1.is_some();
            let lim1 = if !one_row && lim_run > 0 { lim_run.next_multiple_of(4) } else { 0 };
            let rr = if lim1 > 0 { lim1 } else { w.rows };
            if let Some(sg) = sg_pick
                && w.cols % 16 == 0
                && c.use_q82_mv4
            {
                let u = uniform_u32x8(
                    c,
                    [(w.cols / 4) as u32, w.rows as u32, w.cols as u32, 1, 0, 0, lim1 as u32, 0],
                );
                let bind = bg(c, sg, &[&w.buf, x, y, &u]);
                pass.set_pipeline(sg);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups((rr as u32).div_ceil(if one_row { 1 } else { 4 }).min(MAX_WG), 1, 1);
                return true;
            }
        }
        if nt <= TMAX
            && let Some((j, &mvn_nt)) = Q82MVN_NT.iter().enumerate().find(|&(_, &n)| n >= nt)
            && let Some(mvn) = p.t_q82_mvn[j].as_ref()
        {
            let r = super::q82_mvn_r_for(mvn_nt) as u32;
            let u = uniform_u32x8(
                c,
                [
                    (w.cols / 4) as u32,
                    w.rows as u32,
                    w.cols as u32,
                    nt as u32,
                    (w.cols / 4) as u32,
                    w.rows as u32,
                    lim_run as u32,
                    0,
                ],
            );
            let bind = bg(c, mvn, &[&w.buf, x, y, &u]);
            pass.set_pipeline(mvn);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((rows_out as u32).div_ceil(8 * r).min(MAX_WG), 1, 1);
            return true;
        }
        if nt > TMAX
            && w.cols % 8 == 0
            && w.rows.div_ceil(64) <= MAX_WG as usize
            && let Some(c8) = p.c8_q82.as_ref()
        {
            let u = uniform_u32x4(c, [(w.cols / 4) as u32, w.rows as u32, nt as u32, 0]);
            let bind = bg(c, c8, &[&w.buf, x, y, &u]);
            pass.set_pipeline(c8);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((w.rows as u32).div_ceil(64), (nt as u32).div_ceil(64), 1);
            return true;
        }
        let wg = if p.t_q82_matvec_sg.is_some() {
            (w.rows as u32).div_ceil(8).min(MAX_WG)
        } else {
            (w.rows as u32).div_ceil(4).min(MAX_WG)
        };
        let pipe = p.t_q82_matvec_sg.as_ref().unwrap_or(&p.t_q82_matvec);
        let u = uniform_u32x8(
            c,
            [(w.cols / 4) as u32, w.rows as u32, w.cols as u32, nt as u32, (w.cols / 4) as u32, w.rows as u32, 0, 0],
        );
        let bind = bg(c, pipe, &[&w.buf, x, y, &u]);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(wg, 1, 1);
        true
    }

    fn enc_norm(
        &self,
        c: &Ctx,
        pass: &mut wgpu::ComputePass<'_>,
        x: &wgpu::Buffer,
        x_off: usize,
        w: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: usize,
    ) {
        let u = uniform_u32x4(c, [self.hs as u32, x_off as u32, self.eps.to_bits(), 0]);
        let bind = bg(c, &self.pipes.norm, &[x, w, y, &u]);
        pass.set_pipeline(&self.pipes.norm);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(rows as u32, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_conv4(
        &self,
        c: &Ctx,
        pass: &mut wgpu::ComputePass<'_>,
        x: &wgpu::Buffer,
        base: &wgpu::Buffer,
        stage: u32,
        rows: usize,
        add_y: bool,
        y: &wgpu::Buffer,
    ) {
        let groups = self.hs / self.gs;
        let pr = 2 * self.kn * groups;
        let u = uniform_u32x8(
            c,
            [self.hs as u32, self.kn as u32, self.gs as u32, stage, rows as u32, u32::from(add_y), pr as u32, groups as u32],
        );
        let bind = bg(c, &self.pipes.conv4, &[x, &self.dyn_, base, y, &u]);
        pass.set_pipeline(&self.pipes.conv4);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups((self.hs / 4).div_ceil(64) as u32, rows as u32, 1);
    }

    /// After a target pass of `n` rows at `pos0`: project its tapped rows into the 5 draft layers' K/V rings.
    pub(crate) fn encode_keep(&mut self, enc: &mut wgpu::CommandEncoder, pos0: usize, n: usize) -> bool {
        if !self.tapped.get() || n == 0 {
            return true;
        }
        self.tapped.set(false);
        let Some(c) = super::ctx() else { return false };
        let Some(p) = super::pipes(c) else { return false };
        let m = n.min(TAP_ROWS);
        let at0 = pos0 + n - m;
        let kd = self.kv * self.hd;
        let tw2 = self.tw / 2;
        let mut off = 0usize;
        let mut pass = begin_pass(enc);
        while off < m {
            let chunk = (m - off).min(KEEP_CHUNK);
            let at = at0 + off;
            // unpack f16 taps [off..off+chunk] -> f32
            let u = uniform_u32x4(c, [chunk as u32, off as u32, tw2 as u32, 0]);
            let b_uf = bg(c, &self.pipes.taps_f32, &[&self.taps, &self.taps_f, &u]);
            pass.set_pipeline(&self.pipes.taps_f32);
            pass.set_bind_group(0, &b_uf, &[]);
            pass.dispatch_workgroups(((chunk * tw2) as u32).div_ceil(256), 1, 1);
            // fc + hidden_norm
            Self::q82(c, p, &mut pass, &self.fc, &self.taps_f, &self.t, chunk, 0);
            self.enc_norm(c, &mut pass, &self.t, 0, &self.hidden_norm, &self.tn, chunk);
            // project K/V for each layer and write to ring
            for (li, l) in self.layers.iter().enumerate() {
                let k_off = ((2 * li) * KEEP_CHUNK * kd * 4) as u64;
                let v_off = ((2 * li + 1) * KEEP_CHUNK * kd * 4) as u64;
                let sz = (chunk * kd * 4) as u64;
                Self::q82_slice(c, p, &mut pass, &l.k, &self.tn, (&self.kvt, k_off, sz), chunk, 0);
                Self::q82_slice(c, p, &mut pass, &l.v, &self.tn, (&self.kvt, v_off, sz), chunk, 0);
                let u_ct = uniform_u32x8(
                    c,
                    [self.kv as u32, self.hd as u32, self.cap as u32, at as u32, u32::from(l.rotary), self.eps.to_bits(), 0, 0],
                );
                let b_ct = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipes.ctx.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.kvt, offset: k_off, size: wgpu::BufferSize::new(sz) }) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.kvt, offset: v_off, size: wgpu::BufferSize::new(sz) }) },
                        wgpu::BindGroupEntry { binding: 2, resource: l.k_norm.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: self.inv.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: l.ck.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: l.cv.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: u_ct.as_entire_binding() },
                    ],
                });
                pass.set_pipeline(&self.pipes.ctx);
                pass.set_bind_group(0, &b_ct, &[]);
                pass.dispatch_workgroups(self.kv as u32, chunk as u32, 1);
            }
            off += chunk;
        }
        drop(pass);
        if self.from == self.to || at0 > self.to || at0 < self.from {
            self.from = at0;
        }
        self.to = pos0 + n;
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn q82_slice(
        c: &Ctx,
        p: &Pipes,
        pass: &mut wgpu::ComputePass<'_>,
        w: &WeightRef,
        x: &wgpu::Buffer,
        (y, y_off, y_sz): (&wgpu::Buffer, u64, u64),
        nt: usize,
        lim: usize,
    ) {
        let lim_run = if lim > 0 && lim < w.rows { lim } else { 0 };
        let rows_out = if lim_run > 0 { lim_run } else { w.rows };
        let mk_bg = |pipe: &wgpu::ComputePipeline, u: &wgpu::Buffer| {
            c.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: w.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: x.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: y, offset: y_off, size: wgpu::BufferSize::new(y_sz) }) },
                    wgpu::BindGroupEntry { binding: 3, resource: u.as_entire_binding() },
                ],
            })
        };
        if nt == 1 {
            let long = w.cols >= 4096 && w.rows % 2 == 0;
            let sg_pick = if long { p.q82sg1.as_ref().or(p.q82sg.as_ref()) } else { p.q82sg.as_ref() };
            let one_row = long && p.q82sg1.is_some();
            if let Some(sg) = sg_pick
                && w.cols % 16 == 0
                && c.use_q82_mv4
            {
                let u = uniform_u32x8(c, [(w.cols / 4) as u32, w.rows as u32, w.cols as u32, 1, 0, 0, 0, 0]);
                let bind = mk_bg(sg, &u);
                pass.set_pipeline(sg);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups((w.rows as u32).div_ceil(if one_row { 1 } else { 4 }).min(MAX_WG), 1, 1);
                return;
            }
        }
        if nt <= TMAX
            && let Some((j, &mvn_nt)) = Q82MVN_NT.iter().enumerate().find(|&(_, &n)| n >= nt)
            && let Some(mvn) = p.t_q82_mvn[j].as_ref()
        {
            let r = super::q82_mvn_r_for(mvn_nt) as u32;
            let u = uniform_u32x8(c, [(w.cols / 4) as u32, w.rows as u32, w.cols as u32, nt as u32, (w.cols / 4) as u32, w.rows as u32, lim_run as u32, 0]);
            let bind = mk_bg(mvn, &u);
            pass.set_pipeline(mvn);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((rows_out as u32).div_ceil(8 * r).min(MAX_WG), 1, 1);
            return;
        }
        if nt > TMAX
            && w.cols % 8 == 0
            && w.rows.div_ceil(64) <= MAX_WG as usize
            && let Some(c8) = p.c8_q82.as_ref()
        {
            let u = uniform_u32x4(c, [(w.cols / 4) as u32, w.rows as u32, nt as u32, 0]);
            let bind = mk_bg(c8, &u);
            pass.set_pipeline(c8);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((w.rows as u32).div_ceil(64), (nt as u32).div_ceil(64), 1);
            return;
        }
        let wg = if p.t_q82_matvec_sg.is_some() {
            (w.rows as u32).div_ceil(8).min(MAX_WG)
        } else {
            (w.rows as u32).div_ceil(4).min(MAX_WG)
        };
        let pipe = p.t_q82_matvec_sg.as_ref().unwrap_or(&p.t_q82_matvec);
        let u = uniform_u32x8(c, [(w.cols / 4) as u32, w.rows as u32, w.cols as u32, nt as u32, (w.cols / 4) as u32, w.rows as u32, 0, 0]);
        let bind = mk_bg(pipe, &u);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(wg, 1, 1);
    }

    /// Draft up to `kmax` tokens after `anchor` (at `pos`) in ONE submission.
    /// Returns `false` if the rings do not cover `pos`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft(
        &mut self,
        lm_model: &Arc<CmfModel>,
        lm_head: usize,
        anchor: u32,
        emb: &[f32],
        pos: usize,
        kmax: usize,
        vocab_lim: usize,
        out: &mut Vec<u32>,
        conf: &mut Vec<f32>,
    ) -> Option<bool> {
        out.clear();
        conf.clear();
        let k = kmax.min(self.block - 1);
        if k == 0 || self.to != pos || self.from >= pos {
            return Some(false);
        }
        let c = super::ctx()?;
        let p = super::pipes(c)?;
        let lm = weight(c, lm_model, lm_head)?;
        if lm.dtype != TensorDtype::Q8_2f || lm.cols != self.hs {
            return None;
        }
        let rows = if self.causal { k + 1 } else { self.block };
        let vocab_run = if vocab_lim > 0 && vocab_lim < self.vocab { vocab_lim } else { self.vocab };
        let scale = (self.hd as f32).powf(-0.5);

        c.queue.write_buffer(&self.h, 0, bytemuck::cast_slice(&emb[..self.hs]));
        let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("qwen4-dflash-draft") });
        if rows > 1 {
            enc.copy_buffer_to_buffer(&self.mask, 0, &self.h, (self.hs * 4) as u64, ((rows - 1) * self.hs * 4) as u64);
        }
        let mut pass = begin_pass(&mut enc);
        for l in &self.layers {
            // Attention half
            self.enc_norm(c, &mut pass, &self.h, 0, &l.in_norm, &self.x, rows);
            Self::q82(c, p, &mut pass, &l.conv_a, &self.x, &self.dyn_, rows, 0);
            self.enc_conv4(c, &mut pass, &self.x, &l.base_a, 0, rows, false, &self.xc);
            Self::q82(c, p, &mut pass, &l.q, &self.xc, &self.qx, rows, 0);
            Self::q82(c, p, &mut pass, &l.k, &self.xc, &self.kx, rows, 0);
            Self::q82(c, p, &mut pass, &l.v, &self.xc, &self.vx, rows, 0);
            let uq = uniform_u32x8(c, [self.nh as u32, self.hd as u32, pos as u32, u32::from(l.rotary), self.eps.to_bits(), 0, 0, 0]);
            let bq = bg(c, &self.pipes.qk, &[&self.qx, &l.q_norm, &self.inv, &uq]);
            pass.set_pipeline(&self.pipes.qk);
            pass.set_bind_group(0, &bq, &[]);
            pass.dispatch_workgroups(self.nh as u32, rows as u32, 1);
            let uk = uniform_u32x8(c, [self.kv as u32, self.hd as u32, pos as u32, u32::from(l.rotary), self.eps.to_bits(), 0, 0, 0]);
            let bk = bg(c, &self.pipes.qk, &[&self.kx, &l.k_norm, &self.inv, &uk]);
            pass.set_bind_group(0, &bk, &[]);
            pass.dispatch_workgroups(self.kv as u32, rows as u32, 1);

            let lo = self.from.max((pos + 1).saturating_sub(l.window));
            let at_words: [u32; 12] = [
                rows as u32, self.nh as u32, self.kv as u32, self.hd as u32,
                lo as u32, pos as u32, self.cap as u32, l.window as u32,
                u32::from(self.causal), scale.to_bits(), 0, 0,
            ];
            let uat = {
                use wgpu::util::DeviceExt;
                c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(&at_words),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            };
            let bat = bg(c, &self.pipes.attn4, &[&self.qx, &self.kx, &self.vx, &l.ck, &l.cv, &self.y, &uat]);
            pass.set_pipeline(&self.pipes.attn4);
            pass.set_bind_group(0, &bat, &[]);
            pass.dispatch_workgroups(self.nh as u32, rows as u32, 1);

            Self::q82(c, p, &mut pass, &l.o, &self.y, &self.blk, rows, 0);
            self.enc_conv4(c, &mut pass, &self.blk, &l.base_a, 1, rows, true, &self.h);

            // MLP half
            self.enc_norm(c, &mut pass, &self.h, 0, &l.post_norm, &self.x, rows);
            Self::q82(c, p, &mut pass, &l.conv_m, &self.x, &self.dyn_, rows, 0);
            self.enc_conv4(c, &mut pass, &self.x, &l.base_m, 0, rows, false, &self.xc);
            Self::q82(c, p, &mut pass, &l.gate, &self.xc, &self.g, rows, 0);
            Self::q82(c, p, &mut pass, &l.up, &self.xc, &self.u, rows, 0);
            let n_ffn = rows * self.ffn;
            let ugl = uniform_u32x4(c, [n_ffn as u32, 0, 0, 0]);
            let bgl = bg(c, &self.pipes.glu, &[&self.g, &self.u, &self.a, &ugl]);
            pass.set_pipeline(&self.pipes.glu);
            pass.set_bind_group(0, &bgl, &[]);
            let wgs = (n_ffn as u32).div_ceil(256);
            pass.dispatch_workgroups(wgs.min(MAX_WG), wgs.div_ceil(MAX_WG), 1);
            Self::q82(c, p, &mut pass, &l.down, &self.a, &self.blk, rows, 0);
            self.enc_conv4(c, &mut pass, &self.blk, &l.base_m, 1, rows, true, &self.h);
        }
        // Final norm over draft rows `1..1+k` (skip anchor row 0)
        self.enc_norm(c, &mut pass, &self.h, self.hs, &self.norm, &self.x, k);
        Self::q82(c, p, &mut pass, &self.sel, &self.x, &self.hp, k, 0);
        Self::q82(c, p, &mut pass, &lm, &self.x, &self.logits, k, vocab_run);
        // Top-k + selector walk
        let utk = uniform_u32x4(c, [vocab_run as u32, TK_PARTS as u32, self.top as u32, self.vocab as u32]);
        let btp = bg(c, &self.pipes.tk_part, &[&self.logits, &self.cand, &utk]);
        pass.set_pipeline(&self.pipes.tk_part);
        pass.set_bind_group(0, &btp, &[]);
        pass.dispatch_workgroups(TK_PARTS as u32, k as u32, 1);

        let btm = bg(c, &self.pipes.tk_merge, &[&self.cand, &self.rec, &utk]);
        pass.set_pipeline(&self.pipes.tk_merge);
        pass.set_bind_group(0, &btm, &[]);
        pass.dispatch_workgroups(k as u32, 1, 1);
        drop(pass);

        let rec_bytes = (k * 2 * self.top * 4) as u64;
        let hp_bytes = (k * self.rank * 4) as u64;
        let read_bytes = self.stage_hp_off + hp_bytes;
        flush_pass(&enc);
        enc.copy_buffer_to_buffer(&self.rec, 0, &self.stage, 0, rec_bytes);
        enc.copy_buffer_to_buffer(&self.hp, 0, &self.stage, self.stage_hp_off, hp_bytes);
        submit(c, finish_enc(enc));

        let slice = self.stage.slice(..read_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        if c.device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
            self.stage.unmap();
            return None;
        }
        let (rec_host, hp_host): (Vec<u32>, Vec<f32>) = {
            let Ok(data) = slice.get_mapped_range() else {
                self.stage.unmap();
                return None;
            };
            let rec_h = bytemuck::cast_slice(&data[..rec_bytes as usize]).to_vec();
            let hp_off = self.stage_hp_off as usize;
            let hp_h = bytemuck::cast_slice(&data[hp_off..hp_off + hp_bytes as usize]).to_vec();
            (rec_h, hp_h)
        };
        self.stage.unmap();
        let pred = self.sidecar.entry_bytes(&self.sidecar.tensors[self.pred_idx]);
        let succ = self.sidecar.entry_bytes(&self.sidecar.tensors[self.succ_idx]);
        selector_walk_host(&rec_host, &hp_host, pred, succ, anchor, k, self.top, self.rank, self.vocab, out, conf);
        Some(true)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn qwen4_dflash_wgsl_validates() {
        let module = wgpu::naga::front::wgsl::parse_str(super::WGSL).expect("qwen4 dflash WGSL parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("qwen4 dflash WGSL validates");
        for ep in [
            "df_tap",
            "df_taps_f32",
            "df_norm",
            "df_conv4",
            "df_qk",
            "df_ctx",
            "df_attn4",
            "df_glu",
            "df_tk_part",
            "df_tk_merge",
        ] {
            assert!(module.entry_points.iter().any(|e| e.name == ep), "entry point {ep} missing");
        }
    }
}
