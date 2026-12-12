//! d1's one-pass forward on wgpu (`pipeline_masked::forward_masked`), the
//! twin of `gpu_metal::lfm_set`: every layer of an LFM3 stack over the whole
//! packed row in one submission — the batch graph's q4tp / q8_2f GEMMs, the
//! short convolution walked over the positions from an empty ring, Q/K norm
//! + RoPE per row, the `set` attention (or causal within a sliding window)
//! and the per-head sigmoid gate. The host path ran each projection as its
//! own submission: ~0.7 s for a 228-token request on an A40.
//!
//! No subgroup operations: every reduction goes through workgroup memory,
//! so the module compiles on every adapter the engine runs.
//! `CMF_D1_DEVICE=0` keeps the host path.

use super::*;
use crate::gpu::{SetDims, SetHead, SetLayer, SetMixer, SetW};

const LS_WGSL: &str = r#"
// h += rms(d)·w per row (the sandwich norm before the residual add), or
// h += d when `hasw` is 0. One 256-lane group a row.
struct NaP { n: u32, gemma: u32, eps: f32, hasw: u32 };
@group(0) @binding(0) var<storage, read_write> na_h: array<f32>;
@group(0) @binding(1) var<storage, read>       na_d: array<f32>;
@group(0) @binding(2) var<storage, read>       na_w: array<f32>;
@group(0) @binding(3) var<uniform>             na_p: NaP;
var<workgroup> na_part: array<f32, 256>;
@compute @workgroup_size(256)
fn ls_norm_add_rows(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n = na_p.n;
    let base = wid.x * n;
    var inv = 1.0;
    if (na_p.hasw != 0u) {
        var acc = 0.0;
        var i = tid;
        loop { if (i >= n) { break; } let v = na_d[base + i]; acc = acc + v * v; i = i + 256u; }
        na_part[tid] = acc;
        workgroupBarrier();
        var s = 128u;
        loop { if (s == 0u) { break; } if (tid < s) { na_part[tid] = na_part[tid] + na_part[tid + s]; } workgroupBarrier(); s = s / 2u; }
        inv = inverseSqrt(na_part[0] / f32(n) + na_p.eps);
    }
    var i = tid;
    loop {
        if (i >= n) { break; }
        var f = na_d[base + i];
        if (na_p.hasw != 0u) {
            var wv = na_w[i];
            if (na_p.gemma != 0u) { wv = wv + 1.0; }
            f = f * inv * wv;
        }
        na_h[base + i] = na_h[base + i] + f;
        i = i + 256u;
    }
}

// The gated short convolution over `t` positions from an empty ring, one
// lane a channel: bcx rows [B | C | x] (3h), taps [h][k] with tap k-1 on
// the current position; y = C·(tap[k-1]·B·x + Σ tap[k-2-s]·ring[s]).
struct ScP { h: u32, k: u32, t: u32, pad: u32 };
@group(0) @binding(0) var<storage, read>       sc_bcx:  array<f32>;
@group(0) @binding(1) var<storage, read>       sc_taps: array<f32>;
@group(0) @binding(2) var<storage, read_write> sc_y:    array<f32>;
@group(0) @binding(3) var<uniform>             sc_p:    ScP;
@compute @workgroup_size(256)
fn ls_sconv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch = gid.x;
    let h = sc_p.h;
    if (ch >= h) { return; }
    let k = sc_p.k;
    let rl = k - 1u;
    var ring: array<f32, 15>;
    for (var s = 0u; s < 15u; s = s + 1u) { ring[s] = 0.0; }
    let tb = ch * k;
    for (var r = 0u; r < sc_p.t; r = r + 1u) {
        let rb = r * 3u * h;
        let bx = sc_bcx[rb + ch] * sc_bcx[rb + 2u * h + ch];
        var acc = sc_taps[tb + k - 1u] * bx;
        for (var s = 0u; s < rl; s = s + 1u) { acc = acc + sc_taps[tb + k - 2u - s] * ring[s]; }
        sc_y[r * h + ch] = sc_bcx[rb + h + ch] * acc;
        var j = rl;
        loop { if (j <= 1u) { break; } ring[j - 1u] = ring[j - 2u]; j = j - 1u; }
        if (rl > 0u) { ring[0] = bx; }
    }
}

// Per (head, row): the head's RMS norm (when `hasw`), then RoPE at the
// row's own position over the first `rd` dims (pairs i, i + rd/2), in
// place on x [t][heads·hd]. One 32-lane group a head.
struct QrP { heads: u32, hd: u32, rd: u32, hasw: u32, gemma: u32, eps: f32, pa: u32, pb: u32 };
@group(0) @binding(0) var<storage, read_write> qr_x:    array<f32>;
@group(0) @binding(1) var<storage, read>       qr_w:    array<f32>;
@group(0) @binding(2) var<storage, read>       qr_invf: array<f32>;
@group(0) @binding(3) var<uniform>             qr_p:    QrP;
var<workgroup> qr_a: array<f32, 512>;
var<workgroup> qr_red: array<f32, 32>;
@compute @workgroup_size(32)
fn ls_qk_rope(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let head = wid.x;
    let row = wid.y;
    let lane = lid.x;
    let hd = qr_p.hd;
    let base = (row * qr_p.heads + head) * hd;
    var ss = 0.0;
    var d = lane;
    loop { if (d >= hd) { break; } let e = qr_x[base + d]; qr_a[d] = e; ss = ss + e * e; d = d + 32u; }
    qr_red[lane] = ss;
    workgroupBarrier();
    var s = 16u;
    loop { if (s == 0u) { break; } if (lane < s) { qr_red[lane] = qr_red[lane] + qr_red[lane + s]; } workgroupBarrier(); s = s / 2u; }
    if (qr_p.hasw != 0u) {
        let inv = inverseSqrt(qr_red[0] / f32(hd) + qr_p.eps);
        d = lane;
        loop {
            if (d >= hd) { break; }
            var wv = qr_w[d];
            if (qr_p.gemma != 0u) { wv = wv + 1.0; }
            qr_a[d] = qr_a[d] * inv * wv;
            d = d + 32u;
        }
    }
    workgroupBarrier();
    let hr = qr_p.rd / 2u;
    let pos = f32(row);
    var i = lane;
    loop {
        if (i >= hr) { break; }
        let ang = pos * qr_invf[i];
        let sn = sin(ang);
        let cs = cos(ang);
        let x0 = qr_a[i];
        let x1 = qr_a[i + hr];
        qr_a[i] = x0 * cs - x1 * sn;
        qr_a[i + hr] = x0 * sn + x1 * cs;
        i = i + 32u;
    }
    workgroupBarrier();
    d = lane;
    loop { if (d >= hd) { break; } qr_x[base + d] = qr_a[d]; d = d + 32u; }
}

// Attention of row i (wid.x), head hh (wid.y) over the packed row: online
// softmax in 128-key blocks, one key a lane for the scores, one dim a lane
// for P·V. `window` 0: d1's `set` mask (the state reads every row and is
// read by every row; a question row reads its own question); otherwise
// causal within the window. hd ≤ 256.
struct AtP { t: u32, nh: u32, nkv: u32, hd: u32, state: u32, window: u32, scale: f32, pad: u32 };
@group(0) @binding(0) var<storage, read>       at_q: array<f32>;
@group(0) @binding(1) var<storage, read>       at_k: array<f32>;
@group(0) @binding(2) var<storage, read>       at_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> at_o: array<f32>;
@group(0) @binding(4) var<storage, read>       at_g: array<i32>;
@group(0) @binding(5) var<uniform>             at_p: AtP;
var<workgroup> at_qs: array<f32, 256>;
var<workgroup> at_pv: array<f32, 128>;
var<workgroup> at_red: array<f32, 128>;
const NEG: f32 = -3.0e38;
@compute @workgroup_size(128)
fn ls_attn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = wid.x;
    let hh = wid.y;
    let tid = lid.x;
    let hd = at_p.hd;
    let nkv = at_p.nkv;
    let g = hh / (at_p.nh / nkv);
    let qb = (i * at_p.nh + hh) * hd;
    var d = tid;
    loop { if (d >= hd) { break; } at_qs[d] = at_q[qb + d]; d = d + 128u; }
    workgroupBarrier();
    let gi = at_g[i];
    let kvs = nkv * hd;
    var jlo = 0u;
    var jhi = at_p.t;
    if (at_p.window != 0u) {
        jlo = select(0u, i + 1u - at_p.window, i + 1u > at_p.window);
        jhi = i + 1u;
    }
    var m = NEG;
    var l = 0.0;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var j0 = jlo;
    loop {
        if (j0 >= jhi) { break; }
        let j = j0 + tid;
        var ok = j < jhi;
        if (ok && at_p.window == 0u) { ok = (i < at_p.state) || (j < at_p.state) || (at_g[j] == gi); }
        var sc = NEG;
        if (ok) {
            let kb = j * kvs + g * hd;
            var dot = 0.0;
            for (var e = 0u; e < hd; e = e + 1u) { dot = dot + at_qs[e] * at_k[kb + e]; }
            sc = dot * at_p.scale;
        }
        at_red[tid] = sc;
        workgroupBarrier();
        var st = 64u;
        loop { if (st == 0u) { break; } if (tid < st) { at_red[tid] = max(at_red[tid], at_red[tid + st]); } workgroupBarrier(); st = st / 2u; }
        let bm = workgroupUniformLoad(&at_red[0]);
        let mn = max(m, bm);
        if (mn > -1.0e38) {
            var pj = 0.0;
            if (ok) { pj = exp(sc - mn); }
            at_pv[tid] = pj;
            at_red[tid] = pj;
            workgroupBarrier();
            st = 64u;
            loop { if (st == 0u) { break; } if (tid < st) { at_red[tid] = at_red[tid] + at_red[tid + st]; } workgroupBarrier(); st = st / 2u; }
            let bs = at_red[0];
            var corr = 0.0;
            if (m > -1.0e38) { corr = exp(m - mn); }
            l = l * corr + bs;
            acc0 = acc0 * corr;
            acc1 = acc1 * corr;
            let nb = min(128u, jhi - j0);
            for (var jj = 0u; jj < nb; jj = jj + 1u) {
                let pv = at_pv[jj];
                if (pv != 0.0) {
                    let vb = (j0 + jj) * kvs + g * hd;
                    if (tid < hd) { acc0 = acc0 + pv * at_v[vb + tid]; }
                    if (tid + 128u < hd) { acc1 = acc1 + pv * at_v[vb + tid + 128u]; }
                }
            }
            m = mn;
            workgroupBarrier();
        }
        j0 = j0 + 128u;
    }
    let ob = (i * at_p.nh + hh) * hd;
    var il = 0.0;
    if (l > 0.0) { il = 1.0 / l; }
    if (tid < hd) { at_o[ob + tid] = acc0 * il; }
    if (tid + 128u < hd) { at_o[ob + tid + 128u] = acc1 * il; }
}

// The per-head sigmoid gate: σ(x_row · gw[head]) scales the head's
// attention output, one 256-lane group per (head, row).
struct HgP { nh: u32, hd: u32, hidden: u32, pad: u32 };
@group(0) @binding(0) var<storage, read_write> hg_ao: array<f32>;
@group(0) @binding(1) var<storage, read>       hg_x:  array<f32>;
@group(0) @binding(2) var<storage, read>       hg_w:  array<f32>;
@group(0) @binding(3) var<uniform>             hg_p:  HgP;
var<workgroup> hg_part: array<f32, 256>;
@compute @workgroup_size(256)
fn ls_head_gate(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let hh = wid.x;
    let row = wid.y;
    let tid = lid.x;
    let n = hg_p.hidden;
    var acc = 0.0;
    var i = tid;
    loop { if (i >= n) { break; } acc = acc + hg_x[row * n + i] * hg_w[hh * n + i]; i = i + 256u; }
    hg_part[tid] = acc;
    workgroupBarrier();
    var s = 128u;
    loop { if (s == 0u) { break; } if (tid < s) { hg_part[tid] = hg_part[tid] + hg_part[tid + s]; } workgroupBarrier(); s = s / 2u; }
    let gate = 1.0 / (1.0 + exp(-hg_part[0]));
    let ab = (row * hg_p.nh + hh) * hg_p.hd;
    var d = tid;
    loop { if (d >= hg_p.hd) { break; } hg_ao[ab + d] = hg_ao[ab + d] * gate; d = d + 256u; }
}

// dst[r] = src[idx[r]] for rows of n floats (the head's answer slots).
struct GaP { n: u32, pa: u32, pb: u32, pc: u32 };
@group(0) @binding(0) var<storage, read>       ga_src: array<f32>;
@group(0) @binding(1) var<storage, read>       ga_idx: array<u32>;
@group(0) @binding(2) var<storage, read_write> ga_dst: array<f32>;
@group(0) @binding(3) var<uniform>             ga_p:   GaP;
@compute @workgroup_size(256)
fn ls_gather_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ga_p.n;
    if (gid.x >= n) { return; }
    ga_dst[gid.y * n + gid.x] = ga_src[ga_idx[gid.y] * n + gid.x];
}

// A q8_2f tensor as the packed f16 plane [rows][cols] of `zi_mm`: int8 ·
// row scale · input field, the file's two f16 scales behind the codes. One
// lane a word of four codes (x) of a row (y).
struct DqP { rows: u32, cols: u32, pa: u32, pb: u32 };
@group(0) @binding(0) var<storage, read>       dq_q: array<u32>;
@group(0) @binding(1) var<storage, read_write> dq_w: array<vec2<u32>>;
@group(0) @binding(2) var<uniform>             dq_p: DqP;
@compute @workgroup_size(256)
fn ls_q82_f16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let words = dq_p.cols / 4u;
    if (gid.x >= words) { return; }
    let code = i32(dq_q[gid.y * words + gid.x]);
    let q = vec4<f32>(vec4<i32>(code << 24u, code << 16u, code << 8u, code) >> vec4<u32>(24u));
    let rp = unpack2x16float(dq_q[dq_p.rows * words + gid.y / 2u]);
    let h = dq_p.rows * words * 2u + dq_p.rows + gid.x * 4u;
    let a = unpack2x16float(dq_q[h / 2u]);
    let b = unpack2x16float(dq_q[h / 2u + 1u]);
    var f = vec4<f32>(a, b);
    if (h % 2u == 1u) { f = vec4<f32>(a.y, b, unpack2x16float(dq_q[h / 2u + 2u]).x); }
    let w = q * f * select(rp.x, rp.y, gid.y % 2u == 1u);
    dq_w[gid.y * words + gid.x] = vec2<u32>(pack2x16float(w.xy), pack2x16float(w.zw));
}

// a = silu(g)·u over n elements, grid-stride.
struct SmP { n: u32, stride: u32, pa: u32, pb: u32 };
@group(0) @binding(0) var<storage, read>       sm_g: array<f32>;
@group(0) @binding(1) var<storage, read>       sm_u: array<f32>;
@group(0) @binding(2) var<storage, read_write> sm_a: array<f32>;
@group(0) @binding(3) var<uniform>             sm_p: SmP;
@compute @workgroup_size(256)
fn ls_silu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    var i = gid.x;
    loop {
        if (i >= sm_p.n) { break; }
        let x = sm_g[i];
        sm_a[i] = x / (1.0 + exp(-x)) * sm_u[i];
        i = i + sm_p.stride;
    }
}
"#;

/// The same attention in tiles: a workgroup takes 32 queries of one head
/// through an online softmax in blocks of 16 keys, so a block of K and V is
/// read once for the 32 (`lfm_vis`'s kernel under d1's masks). Lane (row,
/// part) scores its row against keys 4·part … +3 and carries a quarter of the
/// row's output. Written per head width, a multiple of 32 up to 128; 24.5 KB
/// of workgroup memory at 128.
fn flash_src(hd: usize) -> String {
    use std::fmt::Write;
    let h4 = hd / 4; // vec4s a head
    let part = hd / 16; // vec4s of a row's output a lane carries
    let load = hd / 32; // vec4s of a key block a lane loads
    let mut zero = String::new();
    let mut scale = String::new();
    let mut add = String::new();
    let mut store = String::new();
    for e in 0..part {
        let _ = writeln!(zero, "    var a{e} = vec4<f32>(0.0);");
        let _ = writeln!(scale, "        a{e} = a{e} * corr;");
        let _ = writeln!(
            add,
            "            a{e} = a{e} + w.x * ft_kt[o + {e}u] + w.y * ft_kt[o + {}u] + w.z * ft_kt[o + {}u] + w.w * ft_kt[o + {}u];",
            e + h4,
            e + 2 * h4,
            e + 3 * h4
        );
        let _ = writeln!(store, "        ft_o[qb + {e}u] = a{e} * inv;");
    }
    format!(
        r#"
struct FtP {{ t: u32, nh: u32, nkv: u32, hd: u32, state: u32, window: u32, scale: f32, pad: u32 }};
@group(0) @binding(0) var<storage, read>       ft_q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       ft_k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       ft_v: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> ft_o: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read>       ft_g: array<i32>;
@group(0) @binding(5) var<uniform>             ft_p: FtP;
var<workgroup> ft_qt: array<vec4<f32>, {qt}>;
var<workgroup> ft_kt: array<vec4<f32>, {kt}>;
var<workgroup> ft_pt: array<vec4<f32>, 128>;
var<workgroup> ft_mx: array<f32, 128>;
const NEG: f32 = -3.0e38;
@compute @workgroup_size(128)
fn ls_flash(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) l: u32) {{
    let t = ft_p.t;
    let h = wid.y;
    let g = h / (ft_p.nh / ft_p.nkv);
    let row = l / 4u;
    let part = l % 4u;
    let q0 = wid.x * 32u;
    let qi = q0 + row;
    let rb = row * 4u;
    let d0 = part * {part}u;
    let qb = (qi * ft_p.nh + h) * {h4}u + d0;
    var gi = -1;
    if (qi < t) {{ gi = ft_g[qi]; }}
    for (var e = 0u; e < {part}u; e = e + 1u) {{
        var x = vec4<f32>(0.0);
        if (qi < t) {{ x = ft_q[qb + e] * ft_p.scale; }}
        ft_qt[row * {h4}u + d0 + e] = x;
    }}
    // the keys any row of the tile reads
    var lo = 0u;
    var hi = t;
    if (ft_p.window != 0u) {{
        lo = select(0u, q0 + 1u - ft_p.window, q0 + 1u > ft_p.window) / 16u * 16u;
        hi = min(t, q0 + 32u);
    }}
    var m = NEG;
    var sum = 0.0;
{zero}    for (var j0 = lo; j0 < hi; j0 = j0 + 16u) {{
        // the lane's vec4s of the block: key j0 + l/8
        let kr = j0 + l / 8u;
        let kb = (kr * ft_p.nkv + g) * {h4}u + (l % 8u) * {load}u;
        for (var e = 0u; e < {load}u; e = e + 1u) {{
            var x = vec4<f32>(0.0);
            if (kr < t) {{ x = ft_k[kb + e]; }}
            ft_kt[l * {load}u + e] = x;
        }}
        workgroupBarrier();
        var s = vec4<f32>(0.0);
        let b = part * {h16}u;
        for (var d = 0u; d < {h4}u; d = d + 1u) {{
            let x = ft_qt[row * {h4}u + d];
            s = s + vec4<f32>(dot(x, ft_kt[b + d]), dot(x, ft_kt[b + {h4}u + d]), dot(x, ft_kt[b + {h8}u + d]), dot(x, ft_kt[b + {h12}u + d]));
        }}
        let j = vec4<u32>(j0 + part * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
        var ok = j < vec4<u32>(t);
        if (ft_p.window != 0u) {{
            ok = ok & (j <= vec4<u32>(qi)) & (j + vec4<u32>(ft_p.window) > vec4<u32>(qi));
        }} else if (qi >= ft_p.state) {{
            let c = min(j, vec4<u32>(t - 1u));
            let gj = vec4<i32>(ft_g[c.x], ft_g[c.y], ft_g[c.z], ft_g[c.w]);
            ok = ok & ((j < vec4<u32>(ft_p.state)) | (gj == vec4<i32>(gi)));
        }}
        s = select(vec4<f32>(NEG), s, ok);
        ft_mx[l] = max(max(s.x, s.y), max(s.z, s.w));
        workgroupBarrier();
        let mn = max(m, max(max(ft_mx[rb], ft_mx[rb + 1u]), max(ft_mx[rb + 2u], ft_mx[rb + 3u])));
        ft_pt[l] = select(vec4<f32>(0.0), exp(s - vec4<f32>(mn)), ok);
        // the same block of V over K's tile
        for (var e = 0u; e < {load}u; e = e + 1u) {{
            var x = vec4<f32>(0.0);
            if (kr < t) {{ x = ft_v[kb + e]; }}
            ft_kt[l * {load}u + e] = x;
        }}
        workgroupBarrier();
        var corr = 0.0;
        if (m > -1.0e38) {{ corr = exp(m - mn); }}
        sum = sum * corr;
{scale}        for (var c = 0u; c < 4u; c = c + 1u) {{
            let w = ft_pt[rb + c];
            let o = c * {h16}u + d0;
            sum = sum + w.x + w.y + w.z + w.w;
{add}        }}
        m = mn;
        workgroupBarrier();
    }}
    if (qi < t) {{
        var inv = 0.0;
        if (sum > 0.0) {{ inv = 1.0 / sum; }}
{store}    }}
}}
"#,
        qt = 32 * h4,
        kt = 16 * h4,
        h8 = 2 * h4,
        h12 = 3 * h4,
        h16 = 4 * h4,
    )
}

pub(super) struct Pipe {
    pub(super) p: wgpu::ComputePipeline,
    pub(super) l: wgpu::BindGroupLayout,
}

pub(super) struct Pipes {
    pub(super) norm_add: Pipe,
    sconv: Pipe,
    qk_rope: Pipe,
    attn: Pipe,
    /// [`flash_src`] for 64- and 128-wide heads, where the adapter has the
    /// workgroup memory.
    flash: Option<[Pipe; 2]>,
    head_gate: Pipe,
    pub(super) silu_mul: Pipe,
    gather: Pipe,
    q82_f16: Pipe,
}

static PIPES: crate::gpu_wgpu::PerDev<Option<Pipes>> = crate::gpu_wgpu::PerDev::new();

pub(super) fn pipes(c: &Ctx) -> Option<&'static Pipes> {
    PIPES
        .get(c, || {
            let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("cmf-d1-set"),
                source: wgpu::ShaderSource::Wgsl(LS_WGSL.into()),
            });
            let pipe_of = |module: &wgpu::ShaderModule, ep: &str| {
                let p = c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(ep),
                    layout: None,
                    module,
                    entry_point: Some(ep),
                    compilation_options: pco(),
                    cache: c.pipeline_cache.as_ref(),
                });
                Pipe {
                    l: p.get_bind_group_layout(0),
                    p,
                }
            };
            let pipe = |ep: &str| pipe_of(&module, ep);
            let flash = |hd: usize| {
                let m = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("cmf-d1-flash"),
                    source: wgpu::ShaderSource::Wgsl(flash_src(hd).into()),
                });
                pipe_of(&m, "ls_flash")
            };
            let pipes = Pipes {
                norm_add: pipe("ls_norm_add_rows"),
                sconv: pipe("ls_sconv"),
                qk_rope: pipe("ls_qk_rope"),
                attn: pipe("ls_attn"),
                flash: (c.device.limits().max_compute_workgroup_storage_size >= 32 * 1024)
                    .then(|| [flash(64), flash(128)]),
                head_gate: pipe("ls_head_gate"),
                silu_mul: pipe("ls_silu_mul"),
                gather: pipe("ls_gather_rows"),
                q82_f16: pipe("ls_q82_f16"),
            };
            if let Some(e) = pollster::block_on(scope.pop()) {
                tracing::warn!("cmf-d1-set module rejected ({e}): d1 keeps the host path");
                return None;
            }
            Some(pipes)
        })
        .as_ref()
}

/// A resident projection: q4tp tiles or the whole q8_2f tensor.
enum W {
    Q4(wgpu::Buffer),
    Q8(wgpu::Buffer),
}

struct Proj {
    w: W,
    rows: usize,
    cols: usize,
}

fn resolve(c: &Ctx, model: &Arc<CmfModel>, w: SetW) -> Option<Proj> {
    let (idx, rows, cols) = w;
    let e = model.tensors.get(idx)?;
    if e.shape.as_slice() != [rows, cols] || cols % 32 != 0 {
        return None;
    }
    let w = match e.dtype {
        cortiq_core::TensorDtype::Q4TiledP => {
            let (b, r, cc) = tile_weight(c, model, idx)?;
            if r != rows || cc != cols {
                return None;
            }
            W::Q4(b)
        }
        cortiq_core::TensorDtype::Q8_2f if c.graph_x.is_some() => {
            let abs = model.entry_abs_offset(e)?;
            let plen = e.nbytes as usize;
            let bytes = model.primary_bytes();
            if abs + plen > bytes.len() {
                return None;
            }
            W::Q8(weight_buffer_l(
                c,
                (model.uid() as usize, idx),
                &bytes[abs..abs + plen],
                layer_of_name(&e.name),
            )?)
        }
        _ => return None,
    };
    Some(Proj { w, rows, cols })
}

/// Whether the long GEMMs run on the matrix units: the batched prefill's
/// kernels and its default (NVIDIA; `CMF_BATCH_COOP`). Their operands are f16
/// under the panel's own scale, the sums f32. `CMF_D1_COOP=0` keeps the f32
/// tiles here alone.
fn coop_on(c: &Ctx) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_D1_COOP").as_deref() != Ok("0")) && batch_coop_on(c)
}

/// [`coop_on`] of the process's device.
#[cfg(test)]
pub(crate) fn on_matrix_units() -> bool {
    ctx().is_some_and(coop_on)
}

/// [`mm`] on the matrix units; false when this shape or device has none.
/// `again`: the previous GEMM read the same `xs`, its scale and cast hold.
#[allow(clippy::too_many_arguments)]
fn mm_coop(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    w: &Proj,
    xs: &wgpu::Buffer,
    y: &wgpu::Buffer,
    k: usize,
    again: bool,
) -> bool {
    let (rows, cols) = (w.rows, w.cols);
    if k < 128 || !coop_on(c) {
        return false;
    }
    match &w.w {
        W::Q4(b) => {
            zi_cast_reuse_next(again);
            let done = encode_batch_zi_gemm(c, enc, b, xs, y, rows, cols, k);
            zi_cast_reuse_next(false);
            done
        }
        W::Q8(b) if std::env::var("CMF_D1_COOP").as_deref() != Ok("v2") => {
            mm_q8_zi(c, enc, b, xs, y, (rows, cols), k, again).is_some()
        }
        W::Q8(b) => {
            let Some(p) = c.q82_mm_coop_v2_s.as_ref() else {
                return false;
            };
            if cols % 32 != 0 {
                return false;
            }
            let asc = Scratch::ensure(
                &c.device,
                &mut c.scratch.lock().unwrap().amax1,
                4,
                wgpu::BufferUsages::STORAGE,
                "batch-ascale",
            );
            if !again && !encode_act_absmax(c, enc, xs, k * cols, &asc) {
                return false;
            }
            encode_q4_tile_mm_full(c, enc, p, b, xs, y, rows, cols, k, 0.0, Some(&asc));
            true
        }
    }
}

/// The q8_2f GEMM as `encode_batch_zi_gemm` runs the q4tp one: the weight to
/// an f16 plane, the rows to f16 under their largest value, `zi_mm`'s
/// 128×128 tiles, the scale back at the store.
#[allow(clippy::too_many_arguments)]
fn mm_q8_zi(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    weight: &wgpu::Buffer,
    xs: &wgpu::Buffer,
    y: &wgpu::Buffer,
    (rows, cols): (usize, usize),
    k: usize,
    again: bool,
) -> Option<()> {
    let p = pipes(c)?;
    let (mm, cast, _, cfg) = zi_batch_pipes(c)?;
    let (bm, bn, bk) = (cfg.bm as usize, cfg.bn as usize, cfg.bk as usize);
    let kp = zimage::pad_rows(k);
    // The tile kernel runs unchecked and writes whole tiles.
    if !cfg.dscale
        || rows % bn != 0
        || cols % bk != 0
        || rows > MAX_WG as usize
        || y.size() < (k.div_ceil(bm) * bm * rows * 4) as u64
        || k.div_ceil(bm) * bm > kp
    {
        return None;
    }
    let st = wgpu::BufferUsages::STORAGE;
    let scale = scratch(c, 12, 16, st);
    let plane = scratch(c, 13, rows * cols * 2, st);
    let act = scratch(c, 14, kp * cols * 2, st);
    if !again {
        if !encode_act_absmax(c, enc, xs, k * cols, &scale) {
            return None;
        }
        let n = (kp * cols) as u32;
        let u = uniform_u32x4(c, [(k * cols) as u32, n, u32::MAX, 0]);
        let b = bind_pairs(c, &cast.get_bind_group_layout(0), &[(0, xs), (1, &act), (2, &u), (3, &scale)]);
        let mut pass = begin_pass(enc);
        pass.set_pipeline(&cast);
        pass.set_bind_group(0, &b, &[]);
        let groups = n.div_ceil(256);
        pass.dispatch_workgroups(groups.min(MAX_WG), groups.div_ceil(MAX_WG), 1);
    }
    {
        let u = uniform_u32x4(c, [rows as u32, cols as u32, 0, 0]);
        let b = bind_pairs(c, &p.q82_f16.l, &[(0, weight), (1, &plane), (2, &u)]);
        let mut pass = begin_pass(enc);
        pass.set_pipeline(&p.q82_f16.p);
        pass.set_bind_group(0, &b, &[]);
        pass.dispatch_workgroups((cols as u32 / 4).div_ceil(256), rows as u32, 1);
    }
    let u = zimage::mm_uniform(
        c,
        &zimage::MmArgs {
            m: k as u32,
            n: rows as u32,
            k: cols as u32,
            ldo: rows as u32,
            ocol: 0,
            arow: 0,
            oscale: 1.0,
            conv: [0; 3],
        },
    );
    let bufs = [(0, &plane), (1, &act), (2, y), (3, &u), (4, &scale)];
    let b = bind_pairs(c, &mm.get_bind_group_layout(0), &bufs);
    let mut pass = begin_pass(enc);
    pass.set_pipeline(&mm);
    pass.set_bind_group(0, &b, &[]);
    pass.dispatch_workgroups((rows / bn) as u32, k.div_ceil(bm) as u32, 1);
    Some(())
}

/// y[k][rows] = x[k][cols] · Wᵀ through the batch graph's kernels; `again`
/// as in [`mm_coop`].
#[allow(clippy::too_many_arguments)]
fn mm(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    w: &Proj,
    xs: &wgpu::Buffer,
    y: &wgpu::Buffer,
    k: usize,
    again: bool,
) {
    if mm_coop(c, enc, w, xs, y, k, again) {
        return;
    }
    let (rows, cols) = (w.rows, w.cols);
    match &w.w {
        // The batch graph's arms by batch size: the batched matvec for a
        // few rows (the head over one or two answer slots), the four-row
        // one to 16, the tile GEMMs beyond.
        W::Q4(b) => {
            if k <= 4 && cols / 32 <= 64 && c.use_mv4 {
                let p_buf = q4tp_mv_params(c, cols / 32, rows, k);
                let layout = c.q4tp_mv_k.get_bind_group_layout(0);
                let bind = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &[
                        bind_buf(0, b),
                        bind_buf(2, y),
                        bind_buf(3, &p_buf),
                        bind_buf(4, b),
                        bind_buf(5, xs),
                    ],
                });
                let mut pass = begin_pass(enc);
                pass.set_pipeline(&c.q4tp_mv_k);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups((rows as u32).div_ceil(8).min(MAX_WG), 1, 1);
            } else if k <= 16 && c.use_mv4 {
                let _ = encode_q4tp_mv4_b_with(c, enc, b, xs, y, rows, cols, k, false);
            } else if !(k > 16 && dense_batch::encode_q4tp_mm_r(c, enc, b, xs, y, rows, cols, k)) {
                encode_q4_tile_mm(c, enc, &c.q4tp_mm, b, xs, y, rows, cols, k);
            }
        }
        W::Q8(b) => {
            if k > 16
                && gemma_batch::pipes(c)
                    .is_some_and(|gp| gemma_batch::encode_q82_mm(c, enc, gp, b, xs, y, rows, cols, k))
            {
                return;
            }
            let gx = c.graph_x.as_ref().expect("checked in resolve");
            let p_buf = uniform_u32x4(c, [(cols / 4) as u32, rows as u32, cols as u32, k as u32]);
            let bind = bind_pairs(c, &gx.q82_l, &[(0, b), (1, xs), (2, y), (3, &p_buf)]);
            let mut pass = begin_pass(enc);
            pass.set_pipeline(&gx.q82_b);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(
                (rows as u32).div_ceil(4).min(MAX_WG),
                (k as u32).div_ceil(8),
                1,
            );
        }
    }
}

/// A grow-only scratch buffer per role (the call's sizes vary).
fn scratch(c: &Ctx, role: u8, bytes: usize, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    static SCR: std::sync::Mutex<Vec<(u8, wgpu::Buffer)>> = std::sync::Mutex::new(Vec::new());
    let mut m = SCR.lock().unwrap();
    if let Some((_, b)) = m.iter().find(|(r, b)| *r == role && b.size() >= bytes as u64) {
        return b.clone();
    }
    m.retain(|(r, _)| *r != role);
    let b = c.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("d1-set"),
        size: bytes.max(16) as u64,
        usage,
        mapped_at_creation: false,
    });
    m.push((role, b.clone()));
    b
}

/// The final-normed hidden rows `[t, hidden]` of `rows` under d1's mask
/// and, with `head`, the logits of its rows; None when the stack or a
/// weight is outside these kernels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward(
    model: &Arc<CmfModel>,
    layers: &[SetLayer],
    d: &SetDims,
    final_norm: &[f32],
    rows: &[f32],
    t: usize,
    state: usize,
    group: &[i32],
    head: Option<&SetHead>,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let c = ctx()?;
    let p = pipes(c)?;
    let hs = d.hidden;
    if t < 8
        || t > 32768
        || rows.len() != t * hs
        || group.len() != t
        || state > t
        || d.hd % 4 != 0
        || d.hd > 256
        || d.nh == 0
    {
        return None;
    }
    struct Prep {
        mix: Vec<Proj>,
        ffn: [Proj; 3],
    }
    let mut preps = Vec::with_capacity(layers.len());
    let (mut wide, mut inter_max, mut kv_max) = (3 * hs, 0usize, 4usize);
    for l in layers {
        let ffn = [
            resolve(c, model, l.gate)?,
            resolve(c, model, l.up)?,
            resolve(c, model, l.down)?,
        ];
        let inter = ffn[0].rows;
        if ffn[1].rows != inter || ffn[2].cols != inter || ffn[0].cols != hs || ffn[2].rows != hs
        {
            return None;
        }
        inter_max = inter_max.max(inter);
        let mix = match &l.mixer {
            SetMixer::Conv {
                in_proj,
                out_proj,
                taps,
                kernel,
            } => {
                let (a, b) = (resolve(c, model, *in_proj)?, resolve(c, model, *out_proj)?);
                if !(1..=16).contains(kernel)
                    || taps.len() != hs * kernel
                    || a.rows != 3 * hs
                    || a.cols != hs
                    || b.rows != hs
                    || b.cols != hs
                {
                    return None;
                }
                vec![a, b]
            }
            SetMixer::Attn {
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                head_gate,
                inv_freq,
                rd,
                nkv,
                window,
            } => {
                let w = vec![
                    resolve(c, model, *wq)?,
                    resolve(c, model, *wk)?,
                    resolve(c, model, *wv)?,
                    resolve(c, model, *wo)?,
                ];
                let (qd, kvd) = (d.nh * d.hd, nkv * d.hd);
                if *nkv == 0
                    || d.nh % nkv != 0
                    || w[0].rows != qd
                    || w[1].rows != kvd
                    || w[2].rows != kvd
                    || w[3].cols != qd
                    || w[3].rows != hs
                    || w.iter().take(3).any(|x| x.cols != hs)
                    || *rd > d.hd
                    || rd % 2 != 0
                    || inv_freq.len() < rd / 2
                    || q_norm.is_some_and(|n| n.len() != d.hd)
                    || k_norm.is_some_and(|n| n.len() != d.hd)
                    || head_gate.is_some_and(|g| g.len() != d.nh * hs)
                    || *window == Some(0)
                {
                    return None;
                }
                wide = wide.max(qd);
                kv_max = kv_max.max(kvd);
                w
            }
        };
        preps.push(Prep { mix, ffn });
    }
    let wide = wide.max(inter_max);
    let head = match head {
        Some(hd) if !hd.rows.is_empty() => {
            let w = resolve(c, model, hd.w)?;
            if w.cols != hs || hd.rows.iter().any(|&r| r >= t) || hd.rows.len() > t {
                return None;
            }
            Some((w, hd.rows.iter().map(|&r| r as u32).collect::<Vec<u32>>()))
        }
        _ => None,
    };

    use wgpu::BufferUsages as U;
    let st = U::STORAGE | U::COPY_DST | U::COPY_SRC;
    // The GEMMs' outputs end on a whole tile of rows: the matrix-unit kernel
    // writes its last one out in full.
    let tp = t.div_ceil(128) * 128;
    let h_b = scratch(c, 1, t * hs * 4, st);
    let n_b = scratch(c, 2, t * hs * 4, st);
    let d_b = scratch(c, 3, tp * hs * 4, st);
    let x_b = scratch(c, 4, tp * wide * 4, st);
    let u_b = scratch(c, 5, tp * inter_max.max(d.nh * d.hd) * 4, st);
    let k_b = scratch(c, 6, tp * kv_max * 4, st);
    let v_b = scratch(c, 7, tp * kv_max * 4, st);
    let a_b = scratch(c, 8, t * wide * 4, st);
    let g_b = scratch(c, 9, t * 4, st);
    let staging = scratch(c, 10, t * hs * 4, U::MAP_READ | U::COPY_DST);
    c.queue.write_buffer(&h_b, 0, bytemuck::cast_slice(rows));
    c.queue.write_buffer(&g_b, 0, bytemuck::cast_slice(group));

    let stor = |data: &[f32]| const_buf(c, bytemuck::cast_slice(data));
    let dummy = stor(&[0f32; 4]);
    let unif = |words: &[u32]| {
        c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage: U::UNIFORM,
        })
    };
    let bg = |l: &wgpu::BindGroupLayout, bufs: &[&wgpu::Buffer]| {
        let e: Vec<_> = bufs.iter().enumerate().map(|(i, b)| bind_buf(i as u32, b)).collect();
        c.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: l,
            entries: &e,
        })
    };
    let go = |enc: &mut wgpu::CommandEncoder, p: &wgpu::ComputePipeline, b: &wgpu::BindGroup, x: u32, y: u32| {
        let mut pass = begin_pass(enc);
        pass.set_pipeline(p);
        pass.set_bind_group(0, b, &[]);
        pass.dispatch_workgroups(x, y, 1);
    };
    // `CMF_D1_PROF=1`: each class of operations in submissions of its own,
    // waited for; the host's clock around them (a submission's overhead in).
    let prof = std::env::var_os("CMF_D1_PROF").is_some_and(|v| v == "1");
    let laps = std::cell::RefCell::new(std::collections::BTreeMap::<&str, f64>::new());
    let new_enc = || {
        c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("d1-set"),
        })
    };
    let lap = |enc: &mut wgpu::CommandEncoder, class: &'static str| {
        if !prof {
            return;
        }
        flush_pass(enc);
        let done = std::mem::replace(enc, new_enc());
        let t0 = std::time::Instant::now();
        submit(c, done.finish());
        let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
        *laps.borrow_mut().entry(class).or_default() += t0.elapsed().as_secs_f64() * 1e3;
    };
    let rms_u = unif(&[hs as u32, d.gemma as u32, d.eps.to_bits(), 0]);
    let mut enc = new_enc();
    let _merge_guard = PassMergeGuard::new(&enc);
    let rms = |enc: &mut wgpu::CommandEncoder, x: &wgpu::Buffer, w: &[f32], o: &wgpu::Buffer| {
        go(enc, &c.rmsnorm_b, &bg(&c.layout_rmsnorm_b, &[x, &stor(w), o, &rms_u]), t as u32, 1);
    };
    let norm_add = |enc: &mut wgpu::CommandEncoder, dl: &wgpu::Buffer, w: Option<&[f32]>| {
        let wb = w.map(stor).unwrap_or_else(|| dummy.clone());
        let u = unif(&[hs as u32, d.gemma as u32, d.eps.to_bits(), w.is_some() as u32]);
        go(enc, &p.norm_add.p, &bg(&p.norm_add.l, &[&h_b, dl, &wb, &u]), t as u32, 1);
    };
    for (l, pr) in layers.iter().zip(&preps) {
        rms(&mut enc, &h_b, l.input_norm, &n_b);
        lap(&mut enc, "norms");
        match &l.mixer {
            SetMixer::Conv { taps, kernel, .. } => {
                mm(c, &mut enc, &pr.mix[0], &n_b, &x_b, t, false);
                lap(&mut enc, "gemm");
                let u = unif(&[hs as u32, *kernel as u32, t as u32, 0]);
                go(
                    &mut enc,
                    &p.sconv.p,
                    &bg(&p.sconv.l, &[&x_b, &stor(*taps), &a_b, &u]),
                    (hs as u32).div_ceil(256),
                    1,
                );
                lap(&mut enc, "conv");
                mm(c, &mut enc, &pr.mix[1], &a_b, &d_b, t, false);
            }
            SetMixer::Attn {
                q_norm,
                k_norm,
                head_gate,
                inv_freq,
                rd,
                nkv,
                window,
                ..
            } => {
                mm(c, &mut enc, &pr.mix[0], &n_b, &x_b, t, false);
                mm(c, &mut enc, &pr.mix[1], &n_b, &k_b, t, true);
                mm(c, &mut enc, &pr.mix[2], &n_b, &v_b, t, true);
                lap(&mut enc, "gemm");
                let invf = stor(&inv_freq[..(rd / 2).max(1)]);
                for (buf, norm, heads) in [(&x_b, q_norm, d.nh), (&k_b, k_norm, *nkv)] {
                    let wb = norm.map(stor).unwrap_or_else(|| dummy.clone());
                    let u = unif(&[
                        heads as u32,
                        d.hd as u32,
                        *rd as u32,
                        norm.is_some() as u32,
                        d.gemma as u32,
                        d.eps.to_bits(),
                        0,
                        0,
                    ]);
                    go(
                        &mut enc,
                        &p.qk_rope.p,
                        &bg(&p.qk_rope.l, &[buf, &wb, &invf, &u]),
                        heads as u32,
                        t as u32,
                    );
                }
                lap(&mut enc, "qk");
                let u = unif(&[
                    t as u32,
                    d.nh as u32,
                    *nkv as u32,
                    d.hd as u32,
                    state as u32,
                    window.unwrap_or(0) as u32,
                    d.scale.to_bits(),
                    0,
                ]);
                let bufs = [&x_b, &k_b, &v_b, &a_b, &g_b, &u];
                let flash = p.flash.as_ref().and_then(|f| match d.hd {
                    64 => Some(&f[0]),
                    128 => Some(&f[1]),
                    _ => None,
                });
                match flash {
                    Some(f) => go(&mut enc, &f.p, &bg(&f.l, &bufs), (t as u32).div_ceil(32), d.nh as u32),
                    None => go(&mut enc, &p.attn.p, &bg(&p.attn.l, &bufs), t as u32, d.nh as u32),
                }
                if let Some(gw) = head_gate {
                    let u = unif(&[d.nh as u32, d.hd as u32, hs as u32, 0]);
                    go(
                        &mut enc,
                        &p.head_gate.p,
                        &bg(&p.head_gate.l, &[&a_b, &n_b, &stor(*gw), &u]),
                        d.nh as u32,
                        t as u32,
                    );
                }
                lap(&mut enc, "attention");
                mm(c, &mut enc, &pr.mix[3], &a_b, &d_b, t, false);
            }
        }
        lap(&mut enc, "gemm");
        norm_add(&mut enc, &d_b, l.attn_out_norm);
        rms(&mut enc, &h_b, l.post_norm, &n_b);
        lap(&mut enc, "norms");
        let inter = pr.ffn[0].rows;
        mm(c, &mut enc, &pr.ffn[0], &n_b, &x_b, t, false);
        mm(c, &mut enc, &pr.ffn[1], &n_b, &u_b, t, true);
        lap(&mut enc, "gemm");
        let n = (t * inter) as u32;
        let groups = n.div_ceil(256).min(4096);
        let u = unif(&[n, groups * 256, 0, 0]);
        go(&mut enc, &p.silu_mul.p, &bg(&p.silu_mul.l, &[&x_b, &u_b, &a_b, &u]), groups, 1);
        lap(&mut enc, "norms");
        mm(c, &mut enc, &pr.ffn[2], &a_b, &d_b, t, false);
        lap(&mut enc, "gemm");
        norm_add(&mut enc, &d_b, l.ffn_out_norm);
    }
    lap(&mut enc, "norms");
    if prof {
        let l: Vec<String> = laps.borrow().iter().map(|(k, v)| format!("{k} {v:.1}")).collect();
        eprintln!("d1 wgpu: {t} rows: {} ms", l.join(", "));
    }
    rms(&mut enc, &h_b, final_norm, &n_b);
    let mut out = vec![0f32; t * hs];
    let Some((w, idx)) = &head else {
        return readback(c, enc, &n_b, &staging, (t * hs * 4) as u64, &mut out)
            .then_some((out, Vec::new()));
    };
    let nb = idx.len();
    let ib = c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("d1-set-idx"),
        contents: bytemuck::cast_slice(idx),
        usage: U::STORAGE,
    });
    let u = unif(&[hs as u32, 0, 0, 0]);
    go(
        &mut enc,
        &p.gather.p,
        &bg(&p.gather.l, &[&n_b, &ib, &d_b, &u]),
        (hs as u32).div_ceil(256),
        nb as u32,
    );
    let lb = scratch(c, 11, nb * w.rows * 4, st);
    mm(c, &mut enc, w, &d_b, &lb, nb, false);
    let mut logits = vec![0f32; nb * w.rows];
    readback2(c, enc, (&n_b, &mut out), (&lb, &mut logits)).then_some((out, logits))
}
