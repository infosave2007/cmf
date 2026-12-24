//! Row-blocked decode kernels for the generic q4tp MoE block of the
//! whole-token graph (Mellum2.1: 64 experts, top-8, no shared expert).
//!
//! The generic `moe_gate_up_q4tp` / `moe_down_q4tp` kernels put ONE output
//! row in a workgroup, read the activation vector as scalars and assemble
//! every weight word from two u16 halves. On an RTX 3090 that measured
//! 143 µs + 49 µs a layer for 17.2 + 8.7 MB of expert weights (120 and
//! 177 GB/s, an eighth of the bus). These are the `q4_gu_q4tp4` /
//! `q4_dn_q4tp4` shapes of the Qwen3.8-Flash-Next resident path on the
//! graph's ordinary per-layer expert buffers: four rows a workgroup, the
//! lane's activation group loaded once as vec4s for all four rows (and for
//! gate and up), and each row's 16-byte nibble group read as one
//! `vec4<u32>`. Same select output (`sel`, `wt`), same `act` layout, same
//! uniforms as the generic pair, so the host swaps pipelines and bind
//! groups only.

use super::*;

pub(crate) const MOE4_WGSL: &str = r#"
// ── gate+up+SiLU, four rows a workgroup ──
// `fs` (word 5) = n_exp when the select is folded in (`moe4_gu_f`).
struct GuP { gpr: u32, inter: u32, slots: u32, mat16: u32, lim: f32, fs: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read>       gu_gw  : array<u32>;
@group(0) @binding(1) var<storage, read>       gu_uw  : array<u32>;
@group(0) @binding(2) var<storage, read>       gu_x   : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       gu_sel : array<u32>;
@group(0) @binding(4) var<storage, read_write> gu_act : array<f32>;
@group(0) @binding(5) var<uniform>             gu_p   : GuP;
// The same two weight buffers seen as 16-byte words: one nibble group.
@group(0) @binding(6) var<storage, read>       gu_gw4 : array<vec4<u32>>;
@group(0) @binding(7) var<storage, read>       gu_uw4 : array<vec4<u32>>;
// Router logits for the folded select.
@group(0) @binding(15) var<storage, read>      fs_lg  : array<f32>;
var<workgroup> gu_pg: array<vec4<f32>, 64>;
var<workgroup> gu_pu: array<vec4<f32>, 64>;
var<workgroup> fs_v: array<f32, 64>;
var<workgroup> fs_pick: u32;

fn m4_n4(w: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(f32((w >> sh) & 0xFu), f32((w >> (sh + 4u)) & 0xFu),
                     f32((w >> (sh + 8u)) & 0xFu), f32((w >> (sh + 12u)) & 0xFu))
        - vec4<f32>(8.0);
}
fn m4_d8(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
    return dot(m4_n4(w, 0u), a) + dot(m4_n4(w, 16u), b);
}
// One row's 32-column group: word k of the group covers columns 8k..8k+7.
fn m4_d32(w: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
          x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>) -> f32 {
    return (m4_d8(w.x, x0, x1) + m4_d8(w.y, x2, x3)) + (m4_d8(w.z, x4, x5) + m4_d8(w.w, x6, x7));
}
fn gu_gc(o: u32, shf: u32) -> u32 {
    var c = (gu_gw[o >> 2u] >> ((o & 3u) * 8u)) & 0xFFu;
    if (shf > 3u) {
        let o1 = o + 1u;
        c = c | (((gu_gw[o1 >> 2u] >> ((o1 & 3u) * 8u)) & 0xFFu) << 8u);
    }
    return (c >> shf) & 31u;
}
fn gu_uc(o: u32, shf: u32) -> u32 {
    var c = (gu_uw[o >> 2u] >> ((o & 3u) * 8u)) & 0xFFu;
    if (shf > 3u) {
        let o1 = o + 1u;
        c = c | (((gu_uw[o1 >> 2u] >> ((o1 & 3u) * 8u)) & 0xFFu) << 8u);
    }
    return (c >> shf) & 31u;
}

fn gu_body(wid: vec3<u32>, lid: u32, expert: u32) {
    let row0 = wid.x * 4u;
    let slot = wid.y;
    let gpr = gu_p.gpr;
    let rows = gu_p.inter;
    let base16 = expert * gu_p.mat16;
    let cst = (gpr * 5u + 7u) / 8u;
    // Row params: one word (f16 lo, f16 step) per row after the nibbles.
    let parw = (base16 >> 1u) + rows * gpr * 4u + row0;
    let g0 = unpack2x16float(gu_gw[parw]);
    let g1 = unpack2x16float(gu_gw[parw + 1u]);
    let g2 = unpack2x16float(gu_gw[parw + 2u]);
    let g3 = unpack2x16float(gu_gw[parw + 3u]);
    let u0 = unpack2x16float(gu_uw[parw]);
    let u1 = unpack2x16float(gu_uw[parw + 1u]);
    let u2 = unpack2x16float(gu_uw[parw + 2u]);
    let u3 = unpack2x16float(gu_uw[parw + 3u]);
    let glo = vec4<f32>(g0.x, g1.x, g2.x, g3.x);
    let gst = vec4<f32>(g0.y, g1.y, g2.y, g3.y);
    let ulo = vec4<f32>(u0.x, u1.x, u2.x, u3.x);
    let ust = vec4<f32>(u0.y, u1.y, u2.y, u3.y);
    let cod0 = (base16 + rows * gpr * 8u + rows * 2u) * 2u + row0 * cst;
    // 16-byte word of (row0, group 0); the next row is gpr words on.
    let nb = (base16 >> 3u) + row0 * gpr;
    var ag = vec4<f32>(0.0);
    var au = vec4<f32>(0.0);
    for (var g = lid; g < gpr; g = g + 64u) {
        let xo = g * 8u;
        let x0 = gu_x[xo];      let x1 = gu_x[xo + 1u];
        let x2 = gu_x[xo + 2u]; let x3 = gu_x[xo + 3u];
        let x4 = gu_x[xo + 4u]; let x5 = gu_x[xo + 5u];
        let x6 = gu_x[xo + 6u]; let x7 = gu_x[xo + 7u];
        let bit = g * 5u;
        let cb = cod0 + (bit >> 3u);
        let shf = bit & 7u;
        let cg = vec4<u32>(gu_gc(cb, shf), gu_gc(cb + cst, shf),
                           gu_gc(cb + 2u * cst, shf), gu_gc(cb + 3u * cst, shf));
        let cu = vec4<u32>(gu_uc(cb, shf), gu_uc(cb + cst, shf),
                           gu_uc(cb + 2u * cst, shf), gu_uc(cb + 3u * cst, shf));
        let sg = exp2(glo + vec4<f32>(cg) * gst);
        let su = exp2(ulo + vec4<f32>(cu) * ust);
        let w = nb + g;
        let dg = vec4<f32>(m4_d32(gu_gw4[w], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_gw4[w + gpr], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_gw4[w + 2u * gpr], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_gw4[w + 3u * gpr], x0, x1, x2, x3, x4, x5, x6, x7));
        let du = vec4<f32>(m4_d32(gu_uw4[w], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_uw4[w + gpr], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_uw4[w + 2u * gpr], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_uw4[w + 3u * gpr], x0, x1, x2, x3, x4, x5, x6, x7));
        ag = ag + sg * dg;
        au = au + su * du;
    }
    gu_pg[lid] = ag;
    gu_pu[lid] = au;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (lid < stride) {
            gu_pg[lid] = gu_pg[lid] + gu_pg[lid + stride];
            gu_pu[lid] = gu_pu[lid] + gu_pu[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid < 4u) {
        var gg = gu_pg[0][lid];
        var uu = gu_pu[0][lid];
        if (gu_p.lim > 0.0) {
            uu = clamp(uu, -gu_p.lim, gu_p.lim);
            gg = min(gg, gu_p.lim);
        }
        gu_act[slot * rows + row0 + lid] = (gg / (1.0 + exp(-gg))) * uu;
    }
}

@compute @workgroup_size(64)
fn moe4_gu(@builtin(workgroup_id) wid: vec3<u32>,
           @builtin(local_invocation_index) lid: u32) {
    gu_body(wid, lid, gu_sel[wid.y]);
}

// The softmax top-k select folded in (no bias, no shared expert,
// n_exp <= 64): slot wid.y's expert is the logit of rank wid.y, ties to
// the lower index — the order `moe_select`'s argmax rounds produce.
@compute @workgroup_size(64)
fn moe4_gu_f(@builtin(workgroup_id) wid: vec3<u32>,
             @builtin(local_invocation_index) lid: u32) {
    let n = gu_p.fs;
    fs_v[lid] = select(-3.0e38, fs_lg[lid], lid < n);
    workgroupBarrier();
    if (lid < n) {
        let v = fs_v[lid];
        var r = 0u;
        for (var j = 0u; j < n; j = j + 1u) {
            let u = fs_v[j];
            if (u > v || (u == v && j < lid)) { r = r + 1u; }
        }
        if (r == wid.y) { fs_pick = lid; }
    }
    workgroupBarrier();
    gu_body(wid, lid, fs_pick);
}

// ── weighted down projection, four rows a workgroup ──
struct DnP { gpr: u32, hidden: u32, slots: u32, mat16: u32 };
@group(0) @binding(8)  var<storage, read>       dn_w   : array<u32>;
@group(0) @binding(9)  var<storage, read>       dn_w4  : array<vec4<u32>>;
@group(0) @binding(10) var<storage, read>       dn_act : array<vec4<f32>>;
@group(0) @binding(11) var<storage, read>       dn_sel : array<u32>;
@group(0) @binding(12) var<storage, read>       dn_wt  : array<f32>;
@group(0) @binding(13) var<storage, read_write> dn_y   : array<f32>;
@group(0) @binding(14) var<uniform>             dn_p   : DnP;
// Folded select: (n_exp, top_k, renorm, routed scale bits).
struct FdP { n: u32, k: u32, norm: u32, scale: f32 };
@group(0) @binding(16) var<uniform>             fd_p   : FdP;
var<workgroup> dn_pt: array<vec4<f32>, 64>;
var<workgroup> dn_ss: array<u32, 32>;
var<workgroup> dn_sw: array<f32, 32>;
var<workgroup> fd_r: array<f32, 64>;
var<workgroup> fd_sc: array<f32, 64>;

fn dn_c(o: u32, shf: u32) -> u32 {
    var c = (dn_w[o >> 2u] >> ((o & 3u) * 8u)) & 0xFFu;
    if (shf > 3u) {
        let o1 = o + 1u;
        c = c | (((dn_w[o1 >> 2u] >> ((o1 & 3u) * 8u)) & 0xFFu) << 8u);
    }
    return (c >> shf) & 31u;
}

// The slots' experts and weights are in dn_ss / dn_sw.
fn dn_body(wid: vec3<u32>, lid: u32) {
    let row0 = wid.x * 4u;
    let gpr = dn_p.gpr;
    let rows = dn_p.hidden;
    let cst = (gpr * 5u + 7u) / 8u;
    let total = dn_p.slots * gpr;
    var acc = vec4<f32>(0.0);
    for (var i = lid; i < total; i = i + 64u) {
        let slot = i / gpr;
        let g = i - slot * gpr;
        let base16 = dn_ss[slot] * dn_p.mat16;
        let parw = (base16 >> 1u) + rows * gpr * 4u + row0;
        let p0 = unpack2x16float(dn_w[parw]);
        let p1 = unpack2x16float(dn_w[parw + 1u]);
        let p2 = unpack2x16float(dn_w[parw + 2u]);
        let p3 = unpack2x16float(dn_w[parw + 3u]);
        let cod0 = (base16 + rows * gpr * 8u + rows * 2u) * 2u + row0 * cst;
        let bit = g * 5u;
        let cb = cod0 + (bit >> 3u);
        let shf = bit & 7u;
        let cv = vec4<u32>(dn_c(cb, shf), dn_c(cb + cst, shf),
                           dn_c(cb + 2u * cst, shf), dn_c(cb + 3u * cst, shf));
        let scale = exp2(vec4<f32>(p0.x, p1.x, p2.x, p3.x)
                         + vec4<f32>(cv) * vec4<f32>(p0.y, p1.y, p2.y, p3.y));
        let xo = (slot * gpr + g) * 8u;
        let a0 = dn_act[xo];      let a1 = dn_act[xo + 1u];
        let a2 = dn_act[xo + 2u]; let a3 = dn_act[xo + 3u];
        let a4 = dn_act[xo + 4u]; let a5 = dn_act[xo + 5u];
        let a6 = dn_act[xo + 6u]; let a7 = dn_act[xo + 7u];
        let w = (base16 >> 3u) + row0 * gpr + g;
        let d = vec4<f32>(m4_d32(dn_w4[w], a0, a1, a2, a3, a4, a5, a6, a7),
                          m4_d32(dn_w4[w + gpr], a0, a1, a2, a3, a4, a5, a6, a7),
                          m4_d32(dn_w4[w + 2u * gpr], a0, a1, a2, a3, a4, a5, a6, a7),
                          m4_d32(dn_w4[w + 3u * gpr], a0, a1, a2, a3, a4, a5, a6, a7));
        acc = acc + dn_sw[slot] * (scale * d);
    }
    dn_pt[lid] = acc;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (lid < stride) { dn_pt[lid] = dn_pt[lid] + dn_pt[lid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid < 4u) {
        dn_y[row0 + lid] = dn_pt[0][lid];
    }
}

@compute @workgroup_size(64)
fn moe4_dn(@builtin(workgroup_id) wid: vec3<u32>,
           @builtin(local_invocation_index) lid: u32) {
    if (lid < dn_p.slots) {
        dn_ss[lid] = dn_sel[lid];
        dn_sw[lid] = dn_wt[lid];
    }
    workgroupBarrier();
    dn_body(wid, lid);
}

// `moe_select`'s softmax path, bit for bit, inside every down workgroup:
// max and sum through the same trees (a 256-lane tree padded with -3e38 /
// zeros is this 64-lane tree), probabilities exp(v - max)/sum, the top-k
// by rank (ties to the lower index), the renorm sum taken in slot order,
// then the routed scale.
@compute @workgroup_size(64)
fn moe4_dn_f(@builtin(workgroup_id) wid: vec3<u32>,
             @builtin(local_invocation_index) lid: u32) {
    let n = fd_p.n;
    let v = select(-3.0e38, fs_lg[lid], lid < n);
    fs_v[lid] = v;
    fd_r[lid] = v;
    workgroupBarrier();
    var st = 32u;
    loop {
        if (st == 0u) { break; }
        if (lid < st) { fd_r[lid] = max(fd_r[lid], fd_r[lid + st]); }
        workgroupBarrier();
        st = st >> 1u;
    }
    let mx = fd_r[0];
    workgroupBarrier();
    fd_r[lid] = select(0.0, exp(v - mx), lid < n);
    workgroupBarrier();
    st = 32u;
    loop {
        if (st == 0u) { break; }
        if (lid < st) { fd_r[lid] = fd_r[lid] + fd_r[lid + st]; }
        workgroupBarrier();
        st = st >> 1u;
    }
    let denom = fd_r[0];
    var msc = 0.0;
    if (lid < n) { msc = exp(v - mx) / denom; }
    fd_sc[lid] = msc;
    if (lid < n) {
        var r = 0u;
        for (var j = 0u; j < n; j = j + 1u) {
            let u = fs_v[j];
            if (u > v || (u == v && j < lid)) { r = r + 1u; }
        }
        if (r < fd_p.k) { dn_ss[r] = lid; }
    }
    workgroupBarrier();
    if (lid == 0u) {
        var wsum = 0.0;
        for (var s = 0u; s < fd_p.k; s = s + 1u) { wsum = wsum + fd_sc[dn_ss[s]]; }
        for (var s = 0u; s < fd_p.k; s = s + 1u) {
            var w = fd_sc[dn_ss[s]];
            if (fd_p.norm != 0u) { w = w / wsum; }
            dn_sw[s] = w * fd_p.scale;
        }
    }
    workgroupBarrier();
    dn_body(wid, lid);
}
"#;

/// Expert-grouped prefill MoE (the batch graph). The per-token batch
/// kernels walk every (token, slot) pair through its expert, so a 32-token
/// chunk streamed each selected expert once per token that chose it — 222 ms
/// of a 330 ms chunk on Mellum2.1 (RTX 3090), slower per token than decode.
/// Here the select output is bucketed by expert (`moeg_group`), and one
/// thread per output row walks its expert's weights ONCE for up to eight of
/// that expert's tokens (`moeg_gu`, `moeg_dn`); the per-slot down outputs
/// are then mixed per token (`moeg_sum`) in slot order. Every (row, token)
/// sum is computed by one thread in group order, so the result does not
/// depend on where in its bucket an entry landed. The final bucket is also
/// available for a trailing shared expert: MiniCPM's 256 routed experts plus
/// that shared block are exactly the largest admitted layout.
pub(crate) const MOEG_TOKENS: usize = 8;

/// `moeg_group` has one 256-lane workgroup. It can count all 256 routed
/// experts plus one shared expert, but no more. Keep this host-side contract
/// next to the WGSL array bound so an oversized directory cannot turn a
/// selection id into a storage-buffer or workgroup-array OOB access.
pub(crate) const MOEG_MAX_BUCKETS: usize = 257;

/// Number of packed expert blocks addressed by the grouped-prefill route.
/// A shared expert is packed after the routed range and selected as id
/// `n_exp`, so it must receive its own final bucket rather than aliasing the
/// last routed one. `None` deliberately sends the caller to the established
/// per-slot batched kernel.
pub(crate) fn bucket_count(n_exp: usize, has_shared: bool) -> Option<usize> {
    let buckets = n_exp.checked_add(usize::from(has_shared))?;
    (n_exp > 0 && buckets <= MOEG_MAX_BUCKETS).then_some(buckets)
}

/// `moeg_wide_wgsl`'s counters: 512 routed experts and a shared one.
pub(crate) const MOEG_WIDE_BUCKETS: usize = 513;

/// `bucket_count` for the wide module.
pub(crate) fn bucket_count_wide(n_exp: usize, has_shared: bool) -> Option<usize> {
    let buckets = n_exp.checked_add(usize::from(has_shared))?;
    (n_exp > 0 && buckets <= MOEG_WIDE_BUCKETS).then_some(buckets)
}

/// The grouped kernels for Hy4-flash's latent experts: 513 counters, and the
/// SwiGLU's clamp from the uniform's fifth word (gate at most `limit`, up
/// within it on both sides; 0: none).
pub(crate) fn moeg_wide_wgsl() -> String {
    let mut s = moeg_wgsl();
    for (a, b, n) in [
        ("array<atomic<u32>, 257>", "array<atomic<u32>, 513>", 1),
        ("array<u32, 257>", "array<u32, 513>", 1),
        ("min(gr_p.n_exp, 257u)", "min(gr_p.n_exp, 513u)", 1),
        ("if (lid == 0u) { atomicStore(&gr_cnt[256u], 0u); }", "atomicStore(&gr_cnt[lid + 256u], 0u);\n    if (lid == 0u) { atomicStore(&gr_cnt[512u], 0u); }", 2),
        ("struct GgP { gpr: u32, inter: u32, slots: u32, mat16: u32 };", "struct GgP { gpr: u32, inter: u32, slots: u32, mat16: u32, limit: f32, _b: u32, _c: u32, act: u32 };", 1),
        (
            "@compute @workgroup_size(64)\nfn moeg_gu(",
            "fn gg_glu(g0: f32, u0: f32) -> f32 {\n    var g = g0;\n    var u = u0;\n    if (gg_p.limit > 0.0) { g = min(g, gg_p.limit); u = clamp(u, -gg_p.limit, gg_p.limit); }\n    return g / (1.0 + exp(-g)) * u;\n}\n@compute @workgroup_size(64)\nfn moeg_gu(",
            1,
        ),
    ] {
        debug_assert_eq!(s.matches(a).count(), n, "{a}");
        s = s.replace(a, b);
    }
    for j in 0..MOEG_TOKENS {
        s = s.replace(&format!("(ag{j} / (1.0 + exp(-ag{j}))) * au{j}"), &format!("gg_glu(ag{j}, au{j})"));
    }
    s
}

pub(crate) fn moeg_wgsl() -> String {
    let mut gu_init = String::new();
    let mut gu_body = String::new();
    let mut gu_body_q2 = String::new();
    let mut gu_out = String::new();
    let mut dn_init = String::new();
    let mut dn_body = String::new();
    let mut dn_out = String::new();
    for j in 0..MOEG_TOKENS {
        gu_init.push_str(&format!(
            "    let e{j} = gg_ent[min(beg + {j}u, end - 1u)];\n    let t{j} = (e{j} / gg_p.slots) * (gpr * 8u);\n    var ag{j} = 0.0; var au{j} = 0.0;\n"
        ));
        gu_body.push_str(&format!(
            "        {{ let xo = t{j} + gx;\n          let x0 = gg_x[xo]; let x1 = gg_x[xo + 1u]; let x2 = gg_x[xo + 2u]; let x3 = gg_x[xo + 3u];\n          let x4 = gg_x[xo + 4u]; let x5 = gg_x[xo + 5u]; let x6 = gg_x[xo + 6u]; let x7 = gg_x[xo + 7u];\n          ag{j} = ag{j} + sg * m4_d32(wg, x0, x1, x2, x3, x4, x5, x6, x7);\n          au{j} = au{j} + su * m4_d32(wu, x0, x1, x2, x3, x4, x5, x6, x7); }}\n"
        ));
        gu_body_q2.push_str(&format!(
            "        {{ let xo = t{j} + gx;\n          let x0 = gg_x[xo]; let x1 = gg_x[xo + 1u]; let x2 = gg_x[xo + 2u]; let x3 = gg_x[xo + 3u];\n          let x4 = gg_x[xo + 4u]; let x5 = gg_x[xo + 5u]; let x6 = gg_x[xo + 6u]; let x7 = gg_x[xo + 7u];\n          ag{j} = ag{j} + sg * (q2_d16(wg0, x0, x1, x2, x3) + q2_d16(wg1, x4, x5, x6, x7));\n          au{j} = au{j} + su * (q2_d16(wu0, x0, x1, x2, x3) + q2_d16(wu1, x4, x5, x6, x7)); }}\n"
        ));
        gu_out.push_str(&format!(
            "    if ({j}u < nt) {{ gg_act[e{j} * rows + row] = (ag{j} / (1.0 + exp(-ag{j}))) * au{j}; }}\n"
        ));
        dn_init.push_str(&format!(
            "    let e{j} = gd_ent[min(beg + {j}u, end - 1u)];\n    let t{j} = e{j} * (gpr * 8u);\n    var ac{j} = 0.0;\n"
        ));
        dn_body.push_str(&format!(
            "        {{ let ao = t{j} + gx;\n          let a0 = gd_act[ao]; let a1 = gd_act[ao + 1u]; let a2 = gd_act[ao + 2u]; let a3 = gd_act[ao + 3u];\n          let a4 = gd_act[ao + 4u]; let a5 = gd_act[ao + 5u]; let a6 = gd_act[ao + 6u]; let a7 = gd_act[ao + 7u];\n          ac{j} = ac{j} + sc * m4_d32(w, a0, a1, a2, a3, a4, a5, a6, a7); }}\n"
        ));
        dn_out.push_str(&format!(
            "    if ({j}u < nt) {{ gd_y[e{j} * rows + row] = ac{j}; }}\n"
        ));
    }
    MOEG_WGSL_T
        .replace("{GU_INIT}", &gu_init)
        .replace("{GU_BODY_Q2}", &gu_body_q2)
        .replace("{GU_BODY}", &gu_body)
        .replace("{GU_OUT}", &gu_out)
        .replace("{DN_INIT}", &dn_init)
        .replace("{DN_BODY}", &dn_body)
        .replace("{DN_OUT}", &dn_out)
        .replace("{NT}", &MOEG_TOKENS.to_string())
}

const MOEG_WGSL_T: &str = r#"
fn m4_n4(w: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(f32((w >> sh) & 0xFu), f32((w >> (sh + 4u)) & 0xFu),
                     f32((w >> (sh + 8u)) & 0xFu), f32((w >> (sh + 12u)) & 0xFu))
        - vec4<f32>(8.0);
}
fn m4_d8(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
    return dot(m4_n4(w, 0u), a) + dot(m4_n4(w, 16u), b);
}
fn m4_d32(w: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
          x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>) -> f32 {
    return (m4_d8(w.x, x0, x1) + m4_d8(w.y, x2, x3)) + (m4_d8(w.z, x4, x5) + m4_d8(w.w, x6, x7));
}

// ── bucket the k·slots select entries by expert ──
struct GrP { n_exp: u32, n: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read>       gr_sel : array<u32>;
@group(0) @binding(1) var<storage, read_write> gr_off : array<u32>;
@group(0) @binding(2) var<storage, read_write> gr_ent : array<u32>;
@group(0) @binding(3) var<uniform>             gr_p   : GrP;
// MiniCPM has 256 routed experts and a gated shared expert addressed as
// `n_exp` (=256). Keep a separate trailing bucket instead of folding that
// entry into a routed one: its gate/up/down block is physically the final
// pack entry and `moeg_sum` must still read it in slot order.
var<workgroup> gr_cnt: array<atomic<u32>, 257>;
var<workgroup> gr_base: array<u32, 257>;
@compute @workgroup_size(256)
fn moeg_group(@builtin(local_invocation_index) lid: u32) {
    atomicStore(&gr_cnt[lid], 0u);
    // The 257th counter has no owning lane. It is only used when the host
    // explicitly passes the shared-expert bucket; initialize it before any
    // lane can increment it.
    if (lid == 0u) { atomicStore(&gr_cnt[256u], 0u); }
    workgroupBarrier();
    // Clamp the uniform as a second line of defense. The host only admits
    // <=257 buckets, but malformed direct callers must not index a workgroup
    // array or the offsets buffer out of range.
    let nb = min(gr_p.n_exp, 257u);
    for (var i = lid; i < gr_p.n; i = i + 256u) {
        let e = gr_sel[i];
        if (e < nb) { atomicAdd(&gr_cnt[e], 1u); }
    }
    workgroupBarrier();
    if (lid == 0u) {
        var s = 0u;
        for (var e = 0u; e < nb; e = e + 1u) {
            gr_base[e] = s;
            gr_off[e] = s;
            s = s + atomicLoad(&gr_cnt[e]);
        }
        gr_off[nb] = s;
    }
    workgroupBarrier();
    atomicStore(&gr_cnt[lid], 0u);
    if (lid == 0u) { atomicStore(&gr_cnt[256u], 0u); }
    workgroupBarrier();
    for (var i = lid; i < gr_p.n; i = i + 256u) {
        let e = gr_sel[i];
        if (e < nb) {
            let dst = gr_base[e] + atomicAdd(&gr_cnt[e], 1u);
            // The count pass above is exact for valid select entries. This
            // guard keeps a malformed selection/uniform from writing past
            // the host-sized `gr_ent` buffer even if that invariant breaks.
            if (dst < gr_p.n) { gr_ent[dst] = i; }
        }
    }
}

// ── gate+up+SiLU: one thread a row of expert wid.y, {NT} of its entries ──
struct GgP { gpr: u32, inter: u32, slots: u32, mat16: u32 };
@group(0) @binding(0) var<storage, read>       gg_gw  : array<u32>;
@group(0) @binding(1) var<storage, read>       gg_uw  : array<u32>;
@group(0) @binding(2) var<storage, read>       gg_gw4 : array<vec4<u32>>;
@group(0) @binding(3) var<storage, read>       gg_uw4 : array<vec4<u32>>;
@group(0) @binding(4) var<storage, read>       gg_x   : array<vec4<f32>>;
@group(0) @binding(5) var<storage, read>       gg_off : array<u32>;
@group(0) @binding(6) var<storage, read>       gg_ent : array<u32>;
@group(0) @binding(7) var<storage, read_write> gg_act : array<f32>;
@group(0) @binding(8) var<uniform>             gg_p   : GgP;
fn gg_gc(o: u32, shf: u32) -> u32 {
    var c = (gg_gw[o >> 2u] >> ((o & 3u) * 8u)) & 0xFFu;
    if (shf > 3u) {
        let o1 = o + 1u;
        c = c | (((gg_gw[o1 >> 2u] >> ((o1 & 3u) * 8u)) & 0xFFu) << 8u);
    }
    return (c >> shf) & 31u;
}
fn gg_uc(o: u32, shf: u32) -> u32 {
    var c = (gg_uw[o >> 2u] >> ((o & 3u) * 8u)) & 0xFFu;
    if (shf > 3u) {
        let o1 = o + 1u;
        c = c | (((gg_uw[o1 >> 2u] >> ((o1 & 3u) * 8u)) & 0xFFu) << 8u);
    }
    return (c >> shf) & 31u;
}
@compute @workgroup_size(64)
fn moeg_gu(@builtin(workgroup_id) wid: vec3<u32>,
           @builtin(local_invocation_index) lid: u32) {
    let ex = wid.y;
    let beg = gg_off[ex] + wid.z * {NT}u;
    let end = min(gg_off[ex + 1u], beg + {NT}u);
    if (beg >= end) { return; }
    let nt = end - beg;
    let gpr = gg_p.gpr;
    let rows = gg_p.inter;
    let row = wid.x * 64u + lid;
    if (row >= rows) { return; }
    let base16 = ex * gg_p.mat16;
    let cst = (gpr * 5u + 7u) / 8u;
    let parw = (base16 >> 1u) + rows * gpr * 4u + row;
    let gl = unpack2x16float(gg_gw[parw]);
    let ul = unpack2x16float(gg_uw[parw]);
    let cod0 = (base16 + rows * gpr * 8u + rows * 2u) * 2u + row * cst;
    let wb = (base16 >> 3u) + row * gpr;
{GU_INIT}
    for (var g = 0u; g < gpr; g = g + 1u) {
        let bit = g * 5u;
        let cb = cod0 + (bit >> 3u);
        let shf = bit & 7u;
        let sg = exp2(gl.x + f32(gg_gc(cb, shf)) * gl.y);
        let su = exp2(ul.x + f32(gg_uc(cb, shf)) * ul.y);
        let wg = gg_gw4[wb + g];
        let wu = gg_uw4[wb + g];
        let gx = g * 8u;
{GU_BODY}
    }
{GU_OUT}
}

// ── q2tp gate+up+SiLU (the mixed profile's 2-bit gate/up, down q4tp):
// moeg_gu over the q2tp layout — a group is two u32 words of sixteen 2-bit
// weights, the weight plane half q4tp's, rung 0 the format's exact zero ──
// A field v becomes v − 1.5 through the float 1 + v/4 (its bits put under
// 1.0's exponent), 4·f − 5.5 exact: integer ops and one fma, where f32(u32)
// is a conversion at quarter rate. Same products in the same order; on an
// L4 (Flint's shapes, 512 rows) 5.12 → 4.22 ms a layer, outputs bit-identical.
fn q2v(w: u32, sh: u32) -> f32 {
    return fma(4.0, bitcast<f32>((((w >> sh) & 3u) << 21u) | 0x3F800000u), -5.5);
}
fn q2_d16(w: u32, a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> f32 {
    return q2v(w, 0u) * a.x + q2v(w, 2u) * a.y + q2v(w, 4u) * a.z + q2v(w, 6u) * a.w
         + q2v(w, 8u) * b.x + q2v(w, 10u) * b.y + q2v(w, 12u) * b.z + q2v(w, 14u) * b.w
         + q2v(w, 16u) * c.x + q2v(w, 18u) * c.y + q2v(w, 20u) * c.z + q2v(w, 22u) * c.w
         + q2v(w, 24u) * d.x + q2v(w, 26u) * d.y + q2v(w, 28u) * d.z + q2v(w, 30u) * d.w;
}
@compute @workgroup_size(64)
fn moeg_gu_q2(@builtin(workgroup_id) wid: vec3<u32>,
              @builtin(local_invocation_index) lid: u32) {
    let ex = wid.y;
    let beg = gg_off[ex] + wid.z * {NT}u;
    let end = min(gg_off[ex + 1u], beg + {NT}u);
    if (beg >= end) { return; }
    let nt = end - beg;
    let gpr = gg_p.gpr;
    let rows = gg_p.inter;
    let row = wid.x * 64u + lid;
    if (row >= rows) { return; }
    let base16 = ex * gg_p.mat16;
    let cst = (gpr * 5u + 7u) / 8u;
    let parw = (base16 >> 1u) + rows * gpr * 2u + row;
    let gl = unpack2x16float(gg_gw[parw]);
    let ul = unpack2x16float(gg_uw[parw]);
    let cod0 = (base16 + rows * gpr * 4u + rows * 2u) * 2u + row * cst;
    let wb = (base16 >> 1u) + row * gpr * 2u;
{GU_INIT}
    for (var g = 0u; g < gpr; g = g + 1u) {
        let bit = g * 5u;
        let cb = cod0 + (bit >> 3u);
        let shf = bit & 7u;
        let cgv = gg_gc(cb, shf);
        let cuv = gg_uc(cb, shf);
        let sg = select(exp2(gl.x + f32(max(cgv, 1u) - 1u) * gl.y), 0.0, cgv == 0u);
        let su = select(exp2(ul.x + f32(max(cuv, 1u) - 1u) * ul.y), 0.0, cuv == 0u);
        let wo = wb + g * 2u;
        let wg0 = gg_gw[wo]; let wg1 = gg_gw[wo + 1u];
        let wu0 = gg_uw[wo]; let wu1 = gg_uw[wo + 1u];
        let gx = g * 8u;
{GU_BODY_Q2}
    }
{GU_OUT}
}

// ── down: one thread a hidden row of expert wid.y, per-entry outputs ──
struct GdP { gpr: u32, hidden: u32, slots: u32, mat16: u32 };
@group(0) @binding(0) var<storage, read>       gd_w   : array<u32>;
@group(0) @binding(1) var<storage, read>       gd_w4  : array<vec4<u32>>;
@group(0) @binding(2) var<storage, read>       gd_act : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       gd_off : array<u32>;
@group(0) @binding(4) var<storage, read>       gd_ent : array<u32>;
@group(0) @binding(5) var<storage, read_write> gd_y   : array<f32>;
@group(0) @binding(6) var<uniform>             gd_p   : GdP;
fn gd_c(o: u32, shf: u32) -> u32 {
    var c = (gd_w[o >> 2u] >> ((o & 3u) * 8u)) & 0xFFu;
    if (shf > 3u) {
        let o1 = o + 1u;
        c = c | (((gd_w[o1 >> 2u] >> ((o1 & 3u) * 8u)) & 0xFFu) << 8u);
    }
    return (c >> shf) & 31u;
}
@compute @workgroup_size(64)
fn moeg_dn(@builtin(workgroup_id) wid: vec3<u32>,
           @builtin(local_invocation_index) lid: u32) {
    let ex = wid.y;
    let beg = gd_off[ex] + wid.z * {NT}u;
    let end = min(gd_off[ex + 1u], beg + {NT}u);
    if (beg >= end) { return; }
    let nt = end - beg;
    let gpr = gd_p.gpr;
    let rows = gd_p.hidden;
    let row = wid.x * 64u + lid;
    if (row >= rows) { return; }
    let base16 = ex * gd_p.mat16;
    let cst = (gpr * 5u + 7u) / 8u;
    let pl = unpack2x16float(gd_w[(base16 >> 1u) + rows * gpr * 4u + row]);
    let cod0 = (base16 + rows * gpr * 8u + rows * 2u) * 2u + row * cst;
    let wb = (base16 >> 3u) + row * gpr;
{DN_INIT}
    for (var g = 0u; g < gpr; g = g + 1u) {
        let bit = g * 5u;
        let sc = exp2(pl.x + f32(gd_c(cod0 + (bit >> 3u), bit & 7u)) * pl.y);
        let w = gd_w4[wb + g];
        let gx = g * 8u;
{DN_BODY}
    }
{DN_OUT}
}

// ── per-token mix of the slot outputs, in slot order ──
struct GsP { hidden: u32, slots: u32, n: u32, _a: u32 };
@group(0) @binding(0) var<storage, read>       gs_y  : array<f32>;
@group(0) @binding(1) var<storage, read>       gs_wt : array<f32>;
@group(0) @binding(2) var<storage, read_write> gs_o  : array<f32>;
@group(0) @binding(3) var<uniform>             gs_p  : GsP;
@compute @workgroup_size(256)
fn moeg_sum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= gs_p.n) { return; }
    let t = i / gs_p.hidden;
    let row = i - t * gs_p.hidden;
    var s = 0.0;
    for (var k = 0u; k < gs_p.slots; k = k + 1u) {
        let e = t * gs_p.slots + k;
        s = s + gs_wt[e] * gs_y[e * gs_p.hidden + row];
    }
    gs_o[i] = s;
}
"#;

/// Q, K and V q8_2f projections of one input in ONE dispatch: the three
/// matrices' four-row blocks laid end to end over the grid, each block
/// running `q8_2f_matvec4`'s row walk, lane order, reduction tree and scale
/// exactly — so every output equals the three-dispatch path's bit for bit.
/// Two dispatch boundaries fewer per attention layer.
fn mv3_wgsl() -> String {
    let mut body = String::new();
    for m in ["a", "b", "c"] {
        body.push_str(&MV3_FN_T.replace("{M}", m));
    }
    MV3_WGSL_T.replace("{FNS}", &body)
}

const MV3_FN_T: &str = r#"
fn m3f16x4_{M}(half: u32) -> vec4<f32> {
    let w = half >> 1u;
    let a = unpack2x16float(m3_w{M}[w]);
    let b = unpack2x16float(m3_w{M}[w + 1u]);
    if ((half & 1u) == 0u) {
        return vec4<f32>(a.x, a.y, b.x, b.y);
    }
    let c = unpack2x16float(m3_w{M}[w + 2u]);
    return vec4<f32>(a.y, b.x, b.y, c.x);
}
fn m3_row_{M}(wb: u32, lid: u32) {
    let rows = m3_p.rows_{M};
    let qbytes = rows * m3_p.cols;
    let rs0 = qbytes >> 2u;
    let cs0h = (qbytes >> 1u) + rows;
    let ngrp = m3_p.cols / 4u;
    let sub = lid >> 6u;
    let l = lid & 63u;
    let row = wb * 4u + sub;
    var acc = 0.0;
    if (row < rows) {
        let roww = row * ngrp;
        var i = l;
        loop {
            if (i + 192u >= ngrp) { break; }
            let w0 = m3_w{M}[roww + i];
            let w1 = m3_w{M}[roww + i + 64u];
            let w2 = m3_w{M}[roww + i + 128u];
            let w3 = m3_w{M}[roww + i + 192u];
            let x0 = m3_x[i];
            let x1 = m3_x[i + 64u];
            let x2 = m3_x[i + 128u];
            let x3 = m3_x[i + 192u];
            let s0 = m3f16x4_{M}(cs0h + i * 4u);
            let s1 = m3f16x4_{M}(cs0h + (i + 64u) * 4u);
            let s2 = m3f16x4_{M}(cs0h + (i + 128u) * 4u);
            let s3 = m3f16x4_{M}(cs0h + (i + 192u) * 4u);
            acc = acc + dot(m3i8x4(w0), x0 * s0);
            acc = acc + dot(m3i8x4(w1), x1 * s1);
            acc = acc + dot(m3i8x4(w2), x2 * s2);
            acc = acc + dot(m3i8x4(w3), x3 * s3);
            i = i + 256u;
        }
        loop {
            if (i >= ngrp) { break; }
            acc = acc + dot(m3i8x4(m3_w{M}[roww + i]), m3_x[i] * m3f16x4_{M}(cs0h + i * 4u));
            i = i + 64u;
        }
    }
    m3_part[lid] = acc;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (l < stride) { m3_part[lid] = m3_part[lid] + m3_part[lid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (l == 0u && row < rows) {
        let rw = unpack2x16float(m3_w{M}[rs0 + (row >> 1u)]);
        var sc = rw.x;
        if ((row & 1u) == 1u) { sc = rw.y; }
        m3_y{M}[row] = m3_part[lid] * sc;
    }
    workgroupBarrier();
}
"#;

/// `q82_mv3` with the value residual folded in: the third matrix (V)
/// reads `lerp(e0, x, blend)` — `vres_lerp`'s form to the bit — straight
/// from the normed row and the scaled embedding, so a Ripple layer's
/// blend dispatch and the V projection's dispatch boundary both go. The
/// first two matrices read `x` as `q82_mv3` does.
fn mv3v_wgsl() -> String {
    let mut body = String::new();
    for m in ["a", "b"] {
        body.push_str(&MV3_FN_T.replace("{M}", m));
    }
    // The third matrix's input reads go through the lerp.
    let mut vfn = MV3_FN_T.replace("{M}", "c");
    for idx in ["i", "i + 64u", "i + 128u", "i + 192u"] {
        vfn = vfn.replace(&format!("m3_x[{idx}]"), &format!("m3_xv({idx})"));
    }
    body.push_str(&vfn);
    MV3_WGSL_T
        .replace(
            "struct M3P { rows_a: u32, rows_b: u32, rows_c: u32, cols: u32 };",
            MV3V_HEAD,
        )
        .replace("fn q82_mv3(", "fn q82_mv3v(")
        .replace("{FNS}", &body)
}

const MV3V_HEAD: &str = r#"struct M3P { rows_a: u32, rows_b: u32, rows_c: u32, cols: u32, blend: f32, p1: u32, p2: u32, p3: u32 };
@group(0) @binding(8) var<storage, read> m3_e : array<vec4<f32>>;
// `vres_lerp`'s form, element by element: the same bits as the blend dispatch wrote.
fn m3_xv(i: u32) -> vec4<f32> {
    let e = m3_e[i];
    let x = m3_x[i];
    if (m3_p.blend < 0.5) { return e + m3_p.blend * (x - e); }
    return x - (x - e) * (1.0 - m3_p.blend);
}"#;

const MV3_WGSL_T: &str = r#"
struct M3P { rows_a: u32, rows_b: u32, rows_c: u32, cols: u32 };
@group(0) @binding(0) var<storage, read>       m3_wa : array<u32>;
@group(0) @binding(1) var<storage, read>       m3_wb : array<u32>;
@group(0) @binding(2) var<storage, read>       m3_wc : array<u32>;
@group(0) @binding(3) var<storage, read>       m3_x  : array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> m3_ya : array<f32>;
@group(0) @binding(5) var<storage, read_write> m3_yb : array<f32>;
@group(0) @binding(6) var<storage, read_write> m3_yc : array<f32>;
@group(0) @binding(7) var<uniform>             m3_p  : M3P;
var<workgroup> m3_part: array<f32, 256>;
fn m3i8x4(w: u32) -> vec4<f32> {
    let s = i32(w);
    let b0 = (s << 24u) >> 24u;
    let b1 = (s << 16u) >> 24u;
    let b2 = (s <<  8u) >> 24u;
    let b3 =  s          >> 24u;
    return vec4<f32>(f32(b0), f32(b1), f32(b2), f32(b3));
}
{FNS}
@compute @workgroup_size(256)
fn q82_mv3(@builtin(workgroup_id) wid: vec3<u32>,
           @builtin(num_workgroups) nwg: vec3<u32>,
           @builtin(local_invocation_index) lid: u32) {
    let ba = (m3_p.rows_a + 3u) / 4u;
    let bb = (m3_p.rows_b + 3u) / 4u;
    let bc = (m3_p.rows_c + 3u) / 4u;
    var wb = wid.x;
    loop {
        if (wb >= ba + bb + bc) { break; }
        if (wb < ba) {
            m3_row_a(wb, lid);
        } else if (wb < ba + bb) {
            m3_row_b(wb - ba, lid);
        } else {
            m3_row_c(wb - ba - bb, lid);
        }
        wb = wb + nwg.x;
    }
}
"#;

/// Subgroup variant of the folded-select gate/up: ONE expert row per
/// 32-lane subgroup, a lane per 32-bit nibble word (128-byte coalesced
/// loads per warp instruction), the nibble converted by the exponent trick,
/// `subgroupAdd` for the row sum — the design the CUDA experiment found
/// fastest for b=1 q4tp GEMV, ported to the graph's expert buffers with the
/// select folded in exactly as `moe4_gu_f` does it. Its down twin measured
/// slower than `moe4_dn_f` (1.07 vs 0.98 ms a token) and was dropped. Built only
/// where the device has SUBGROUP with a fixed 32-lane width (NVIDIA); naga
/// (wgpu 30) takes the builtins without an `enable` directive.
const MOESG_WGSL: &str = r#"
struct SgGuP { gpr: u32, inter: u32, slots: u32, mat16: u32, lim: f32, fs: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read>       sg_gw  : array<u32>;
@group(0) @binding(1) var<storage, read>       sg_uw  : array<u32>;
@group(0) @binding(2) var<storage, read>       sg_x   : array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> sg_act : array<f32>;
@group(0) @binding(5) var<uniform>             sg_p   : SgGuP;
@group(0) @binding(15) var<storage, read>      sg_lg  : array<f32>;
var<workgroup> sg_v: array<f32, 128>;
var<workgroup> sg_pick: u32;

fn sg_nib(v: u32, sh: u32) -> f32 {
    return bitcast<f32>(((v >> sh) & 0xFu) | 0x4B000000u) - 8388616.0;
}
fn sg_d8(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
    return sg_nib(w, 0u) * a.x + sg_nib(w, 4u) * a.y + sg_nib(w, 8u) * a.z + sg_nib(w, 12u) * a.w
         + sg_nib(w, 16u) * b.x + sg_nib(w, 20u) * b.y + sg_nib(w, 24u) * b.z + sg_nib(w, 28u) * b.w;
}
// 5-bit field at bit offset `sh` of the word pair (lo, hi).
fn sg_c5(lo: u32, hi: u32, sh: u32) -> u32 {
    return select((lo >> sh) | (hi << (32u - sh)), lo, sh == 0u) & 31u;
}

@compute @workgroup_size(128)
fn moesg_gu_f(@builtin(workgroup_id) wid: vec3<u32>,
              @builtin(local_invocation_index) lid: u32,
              @builtin(subgroup_invocation_id) lane: u32,
              @builtin(subgroup_size) ssz: u32) {
    let n = sg_p.fs;
    sg_v[lid] = select(-3.0e38, sg_lg[min(lid, n - 1u)], lid < n);
    workgroupBarrier();
    if (lid < n) {
        let v = sg_v[lid];
        var r = 0u;
        for (var j = 0u; j < n; j = j + 1u) {
            let u = sg_v[j];
            if (u > v || (u == v && j < lid)) { r = r + 1u; }
        }
        if (r == wid.y) { sg_pick = lid; }
    }
    workgroupBarrier();
    let expert = sg_pick;
    let slot = wid.y;
    let rows = sg_p.inter;
    let gpr = sg_p.gpr;
    let row = wid.x * (128u / ssz) + lid / ssz;
    let live = row < rows;
    let r = select(rows - 1u, row, live);
    let nw = gpr * 4u;
    let base16 = expert * sg_p.mat16;
    let wb = base16 >> 1u;
    let pg = unpack2x16float(sg_gw[wb + rows * nw + r]);
    let pu = unpack2x16float(sg_uw[wb + rows * nw + r]);
    let crow = base16 * 2u + rows * gpr * 16u + rows * 4u + r * ((gpr * 5u + 7u) / 8u);
    var ag = 0.0;
    var au = 0.0;
    var k = lane;
    loop {
        if (k >= nw) { break; }
        let bit = (k >> 2u) * 5u;
        let cb = crow + (bit >> 3u);
        let wi = cb >> 2u;
        let sh = (cb & 3u) * 8u + (bit & 7u);
        let sgv = exp2(pg.x + f32(sg_c5(sg_gw[wi], sg_gw[wi + 1u], sh)) * pg.y);
        let suv = exp2(pu.x + f32(sg_c5(sg_uw[wi], sg_uw[wi + 1u], sh)) * pu.y);
        let wg = sg_gw[wb + r * nw + k];
        let wu = sg_uw[wb + r * nw + k];
        let xa = sg_x[k * 2u];
        let xb = sg_x[k * 2u + 1u];
        ag = ag + sgv * sg_d8(wg, xa, xb);
        au = au + suv * sg_d8(wu, xa, xb);
        k = k + ssz;
    }
    let tg = subgroupAdd(ag);
    let tu = subgroupAdd(au);
    if (lane == 0u && live) {
        var gg = tg;
        var uu = tu;
        if (sg_p.lim > 0.0) {
            uu = clamp(uu, -sg_p.lim, sg_p.lim);
            gg = min(gg, sg_p.lim);
        }
        sg_act[slot * rows + row] = (gg / (1.0 + exp(-gg))) * uu;
    }
}

"#;

/// Exact subgroup-tail twins of the ordinary four-row q4tp pair.  The
/// first level of the original 64-lane reduction remains in workgroup
/// memory (lane i + lane i+32); only its 32-lane tail moves to xor shuffles.
/// On a device with fixed 32-lane subgroups, lane 0 therefore receives the
/// same pairwise add tree and the same per-lane accumulation order as the
/// original kernels.  This source is compiled as a separate module on top
/// of `MOE4_WGSL`, so its automatic bind-group layouts remain pipeline-local.
const MOE4_EXACT_SG_WGSL: &str = r#"
fn r4_tail(v: vec4<f32>) -> vec4<f32> {
    var r = v;
    r = r + subgroupShuffleXor(r, 16u);
    r = r + subgroupShuffleXor(r, 8u);
    r = r + subgroupShuffleXor(r, 4u);
    r = r + subgroupShuffleXor(r, 2u);
    r = r + subgroupShuffleXor(r, 1u);
    return r;
}

fn gu_body_sg(wid: vec3<u32>, lid: u32, expert: u32) {
    let row0 = wid.x * 4u;
    let slot = wid.y;
    let gpr = gu_p.gpr;
    let rows = gu_p.inter;
    let base16 = expert * gu_p.mat16;
    let cst = (gpr * 5u + 7u) / 8u;
    // Row params: one word (f16 lo, f16 step) per row after the nibbles.
    let parw = (base16 >> 1u) + rows * gpr * 4u + row0;
    let g0 = unpack2x16float(gu_gw[parw]);
    let g1 = unpack2x16float(gu_gw[parw + 1u]);
    let g2 = unpack2x16float(gu_gw[parw + 2u]);
    let g3 = unpack2x16float(gu_gw[parw + 3u]);
    let u0 = unpack2x16float(gu_uw[parw]);
    let u1 = unpack2x16float(gu_uw[parw + 1u]);
    let u2 = unpack2x16float(gu_uw[parw + 2u]);
    let u3 = unpack2x16float(gu_uw[parw + 3u]);
    let glo = vec4<f32>(g0.x, g1.x, g2.x, g3.x);
    let gst = vec4<f32>(g0.y, g1.y, g2.y, g3.y);
    let ulo = vec4<f32>(u0.x, u1.x, u2.x, u3.x);
    let ust = vec4<f32>(u0.y, u1.y, u2.y, u3.y);
    let cod0 = (base16 + rows * gpr * 8u + rows * 2u) * 2u + row0 * cst;
    // 16-byte word of (row0, group 0); the next row is gpr words on.
    let nb = (base16 >> 3u) + row0 * gpr;
    var ag = vec4<f32>(0.0);
    var au = vec4<f32>(0.0);
    for (var g = lid; g < gpr; g = g + 64u) {
        let xo = g * 8u;
        let x0 = gu_x[xo];      let x1 = gu_x[xo + 1u];
        let x2 = gu_x[xo + 2u]; let x3 = gu_x[xo + 3u];
        let x4 = gu_x[xo + 4u]; let x5 = gu_x[xo + 5u];
        let x6 = gu_x[xo + 6u]; let x7 = gu_x[xo + 7u];
        let bit = g * 5u;
        let cb = cod0 + (bit >> 3u);
        let shf = bit & 7u;
        let cg = vec4<u32>(gu_gc(cb, shf), gu_gc(cb + cst, shf),
                           gu_gc(cb + 2u * cst, shf), gu_gc(cb + 3u * cst, shf));
        let cu = vec4<u32>(gu_uc(cb, shf), gu_uc(cb + cst, shf),
                           gu_uc(cb + 2u * cst, shf), gu_uc(cb + 3u * cst, shf));
        let sg = exp2(glo + vec4<f32>(cg) * gst);
        let su = exp2(ulo + vec4<f32>(cu) * ust);
        let w = nb + g;
        let dg = vec4<f32>(m4_d32(gu_gw4[w], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_gw4[w + gpr], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_gw4[w + 2u * gpr], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_gw4[w + 3u * gpr], x0, x1, x2, x3, x4, x5, x6, x7));
        let du = vec4<f32>(m4_d32(gu_uw4[w], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_uw4[w + gpr], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_uw4[w + 2u * gpr], x0, x1, x2, x3, x4, x5, x6, x7),
                           m4_d32(gu_uw4[w + 3u * gpr], x0, x1, x2, x3, x4, x5, x6, x7));
        ag = ag + sg * dg;
        au = au + su * du;
    }
    // This is the old tree's stride-32 level.  The fixed 32-lane gate
    // ensures r4_tail below is exactly levels 16, 8, 4, 2, 1 for lane 0.
    if (lid >= 32u) {
        gu_pg[lid - 32u] = ag;
        gu_pu[lid - 32u] = au;
    }
    workgroupBarrier();
    if (lid < 32u) {
        let tg = r4_tail(ag + gu_pg[lid]);
        let tu = r4_tail(au + gu_pu[lid]);
        if (lid == 0u) {
            for (var k = 0u; k < 4u; k = k + 1u) {
                var gg = tg[k];
                var uu = tu[k];
                if (gu_p.lim > 0.0) {
                    uu = clamp(uu, -gu_p.lim, gu_p.lim);
                    gg = min(gg, gu_p.lim);
                }
                gu_act[slot * rows + row0 + k] = (gg / (1.0 + exp(-gg))) * uu;
            }
        }
    }
}

@compute @workgroup_size(64)
fn moe4_gu_sg(@builtin(workgroup_id) wid: vec3<u32>,
              @builtin(local_invocation_index) lid: u32) {
    gu_body_sg(wid, lid, gu_sel[wid.y]);
}

fn dn_body_sg(wid: vec3<u32>, lid: u32) {
    let row0 = wid.x * 4u;
    let gpr = dn_p.gpr;
    let rows = dn_p.hidden;
    let cst = (gpr * 5u + 7u) / 8u;
    let total = dn_p.slots * gpr;
    var acc = vec4<f32>(0.0);
    for (var i = lid; i < total; i = i + 64u) {
        let slot = i / gpr;
        let g = i - slot * gpr;
        let base16 = dn_ss[slot] * dn_p.mat16;
        let parw = (base16 >> 1u) + rows * gpr * 4u + row0;
        let p0 = unpack2x16float(dn_w[parw]);
        let p1 = unpack2x16float(dn_w[parw + 1u]);
        let p2 = unpack2x16float(dn_w[parw + 2u]);
        let p3 = unpack2x16float(dn_w[parw + 3u]);
        let cod0 = (base16 + rows * gpr * 8u + rows * 2u) * 2u + row0 * cst;
        let bit = g * 5u;
        let cb = cod0 + (bit >> 3u);
        let shf = bit & 7u;
        let cv = vec4<u32>(dn_c(cb, shf), dn_c(cb + cst, shf),
                           dn_c(cb + 2u * cst, shf), dn_c(cb + 3u * cst, shf));
        let scale = exp2(vec4<f32>(p0.x, p1.x, p2.x, p3.x)
                         + vec4<f32>(cv) * vec4<f32>(p0.y, p1.y, p2.y, p3.y));
        let xo = (slot * gpr + g) * 8u;
        let a0 = dn_act[xo];      let a1 = dn_act[xo + 1u];
        let a2 = dn_act[xo + 2u]; let a3 = dn_act[xo + 3u];
        let a4 = dn_act[xo + 4u]; let a5 = dn_act[xo + 5u];
        let a6 = dn_act[xo + 6u]; let a7 = dn_act[xo + 7u];
        let w = (base16 >> 3u) + row0 * gpr + g;
        let d = vec4<f32>(m4_d32(dn_w4[w], a0, a1, a2, a3, a4, a5, a6, a7),
                          m4_d32(dn_w4[w + gpr], a0, a1, a2, a3, a4, a5, a6, a7),
                          m4_d32(dn_w4[w + 2u * gpr], a0, a1, a2, a3, a4, a5, a6, a7),
                          m4_d32(dn_w4[w + 3u * gpr], a0, a1, a2, a3, a4, a5, a6, a7));
        acc = acc + dn_sw[slot] * (scale * d);
    }
    if (lid >= 32u) {
        dn_pt[lid - 32u] = acc;
    }
    workgroupBarrier();
    if (lid < 32u) {
        let y = r4_tail(acc + dn_pt[lid]);
        if (lid == 0u) {
            for (var k = 0u; k < 4u; k = k + 1u) {
                dn_y[row0 + k] = y[k];
            }
        }
    }
}

@compute @workgroup_size(64)
fn moe4_dn_sg(@builtin(workgroup_id) wid: vec3<u32>,
              @builtin(local_invocation_index) lid: u32) {
    if (lid < dn_p.slots) {
        dn_ss[lid] = dn_sel[lid];
        dn_sw[lid] = dn_wt[lid];
    }
    workgroupBarrier();
    dn_body_sg(wid, lid);
}
"#;

/// The exact tree twins use their own automatic layouts: WGPU layouts are
/// pipeline-exclusive even when the binding sets match the ordinary pair.
pub(crate) struct ExactSg {
    pub(crate) gu: wgpu::ComputePipeline,
    pub(crate) gu_l: wgpu::BindGroupLayout,
    pub(crate) dn: wgpu::ComputePipeline,
    pub(crate) dn_l: wgpu::BindGroupLayout,
}

fn build_exact_sg(c: &Ctx) -> Option<ExactSg> {
    if std::env::var("CMF_MOE_R4_SG").as_deref() == Ok("0") || !sg32(c) {
        return None;
    }
    let internal = c.device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let source = format!("{MOE4_WGSL}{MOE4_EXACT_SG_WGSL}");
    let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cmf-moe-r4-exact-sg"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipe = |ep: &str| {
        c.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: None,
                module: &module,
                entry_point: Some(ep),
                compilation_options: crate::gpu_wgpu::pco(),
                cache: c.pipeline_cache.as_ref(),
            })
    };
    let gu = pipe("moe4_gu_sg");
    let dn = pipe("moe4_dn_sg");
    let validation_error = pollster::block_on(validation.pop());
    let internal_error = pollster::block_on(internal.pop());
    if let Some(e) = validation_error.or(internal_error) {
        tracing::warn!("cmf-moe-r4 exact subgroup tails rejected ({e}): keeping the ordinary four-row pair");
        return None;
    }
    Some(ExactSg {
        gu_l: gu.get_bind_group_layout(0),
        dn_l: dn.get_bind_group_layout(0),
        gu,
        dn,
    })
}

pub(crate) struct Sg {
    pub(crate) gu: wgpu::ComputePipeline,
    pub(crate) gu_l: wgpu::BindGroupLayout,
}

fn sg32(c: &Ctx) -> bool {
    c.device.features().contains(wgpu::Features::SUBGROUP)
        && c.adapter_info.subgroup_min_size == 32
        && c.adapter_info.subgroup_max_size == 32
}

fn build_q82sg(c: &Ctx) -> Option<(wgpu::ComputePipeline, wgpu::BindGroupLayout)> {
    if std::env::var("CMF_Q82_SG").as_deref() == Ok("0") || !sg32(c) {
        return None;
    }
    let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cmf-q82-sg"),
        source: wgpu::ShaderSource::Wgsl(q82sg_wgsl().into()),
    });
    let p = c
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q82_sg"),
            layout: None,
            module: &module,
            entry_point: Some("q82_sg"),
            compilation_options: crate::gpu_wgpu::pco(),
            cache: c.pipeline_cache.as_ref(),
        });
    if let Some(e) = pollster::block_on(scope.pop()) {
        tracing::warn!("cmf-q82-sg module rejected ({e}): q8_2f keeps the 64-lane kernels");
        return None;
    }
    let l = p.get_bind_group_layout(0);
    Some((p, l))
}

/// Encode up to three q8_2f matvecs of ONE input `x` (`mats`: weight,
/// output, rows) through `q82_sg`. False when the kernel is missing or the
/// width is outside it (cols % 16, cols <= 4096); nothing is encoded then.
pub(crate) fn q82sg_encode(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    x: &wgpu::Buffer,
    cols: usize,
    mats: &[(&wgpu::Buffer, &wgpu::Buffer, usize)],
) -> bool {
    let Some((p, bind, groups)) = q82sg_prep(c, x, cols, mats) else {
        return false;
    };
    let mut pass = begin_pass(enc);
    pass.set_pipeline(&p);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups(groups, 1, 1);
    true
}

/// The pipeline, bind group and workgroups of `q82sg_encode`, for a caller
/// that records its dispatches once.
pub(crate) fn q82sg_prep(
    c: &Ctx,
    x: &wgpu::Buffer,
    cols: usize,
    mats: &[(&wgpu::Buffer, &wgpu::Buffer, usize)],
) -> Option<(wgpu::ComputePipeline, wgpu::BindGroup, u32)> {
    let ps = pipes(c)?;
    let (p, l) = ps.q82sg.as_ref()?;
    if cols % 16 != 0 || cols > 4096 || mats.is_empty() || mats.len() > 3 {
        return None;
    }
    let rows_max = mats.iter().map(|m| m.2).max().unwrap_or(0);
    // Rows per warp: enough workgroups to fill the card on the narrow
    // matrices, fewer activation stagings on the wide ones (the head).
    // Rows per warp (handled in pairs).
    let rpw: usize = if rows_max >= 32768 { 4 } else { 2 };
    let per = 8 * rpw;
    let r = |i: usize| mats.get(i).map_or(0, |m| m.2);
    let u = uniform_u32x8(
        c,
        [r(0) as u32, r(1) as u32, r(2) as u32, cols as u32, rpw as u32, 0, 0, 0],
    );
    let w = |i: usize| mats.get(i).map_or(mats[0].0, |m| m.0);
    let y = |i: usize| mats.get(i).map_or(&ps.dummy_y, |m| m.1);
    let bind = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("q82-sg"),
        layout: l,
        entries: &[
            bind_buf(0, w(0)),
            bind_buf(1, w(1)),
            bind_buf(2, w(2)),
            bind_buf(3, x),
            bind_buf(4, y(0)),
            bind_buf(5, y(1)),
            bind_buf(6, y(2)),
            bind_buf(7, &u),
        ],
    });
    let groups: usize = (0..3).map(|i| r(i).div_ceil(per)).sum();
    if groups as u32 > MAX_WG {
        return None;
    }
    Some((p.clone(), bind, groups as u32))
}

fn build_sg(c: &Ctx) -> Option<Sg> {
    if std::env::var("CMF_MOE_SG").as_deref() == Ok("0") || !sg32(c) {
        return None;
    }
    let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cmf-moe-sg"),
        source: wgpu::ShaderSource::Wgsl(MOESG_WGSL.into()),
    });
    let pipe = |ep: &str| {
        c.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: None,
                module: &module,
                entry_point: Some(ep),
                compilation_options: crate::gpu_wgpu::pco(),
                cache: c.pipeline_cache.as_ref(),
            })
    };
    let gu = pipe("moesg_gu_f");
    if let Some(e) = pollster::block_on(scope.pop()) {
        tracing::warn!("cmf-moe-sg module rejected ({e}): MoE keeps the four-row kernels");
        return None;
    }
    Some(Sg {
        gu_l: gu.get_bind_group_layout(0),
        gu,
    })
}

/// q8_2f projections with the subgroup design: a WARP per row (32 lanes
/// over the row's 32-bit int8 words, 128-byte coalesced loads), the
/// activations pre-scaled by the column scales ONCE per workgroup into
/// workgroup memory (`q8_2f_matvec4` re-reads the f16 column scales for
/// every row), `subgroupAdd` for the row sum, then the row scale. Up to
/// three matrices of one input per dispatch (Q/K/V); one for O and the head.
/// Same products as `q8_2f_matvec4` (x·colscale, then the int8 dot), a
/// different summation order. cols <= 4096, cols % 16 == 0.
pub(crate) fn q82sg_wgsl() -> String {
    let mut body = String::new();
    for m in ["a", "b", "c"] {
        body.push_str(&Q82SG_FN_T.replace("{M}", m));
    }
    Q82SG_WGSL_T.replace("{FNS}", &body)
}

const Q82SG_FN_T: &str = r#"
fn qs_cs4_{M}(half: u32) -> vec4<f32> {
    let w = half >> 1u;
    let a = unpack2x16float(qs_w{M}[w]);
    let b = unpack2x16float(qs_w{M}[w + 1u]);
    if ((half & 1u) == 0u) {
        return vec4<f32>(a.x, a.y, b.x, b.y);
    }
    let c = unpack2x16float(qs_w{M}[w + 2u]);
    return vec4<f32>(a.y, b.x, b.y, c.x);
}
fn qs_run_{M}(blk: u32, lid: u32, lane: u32, ssz: u32) {
    let rows = qs_p.rows_{M};
    let cols = qs_p.cols;
    let words = cols / 4u;
    let qbytes = rows * cols;
    let rs0 = qbytes >> 2u;
    let cs0h = (qbytes >> 1u) + rows;
    for (var i = lid; i < words; i = i + 256u) {
        qs_x4[i] = qs_x[i] * qs_cs4_{M}(cs0h + i * 4u);
    }
    workgroupBarrier();
    let wpw = 256u / ssz;
    let warp = lid / ssz;
    // Two rows a warp at once, six words a lane per step: twelve loads in
    // flight before the first dot.
    for (var r = 0u; r < qs_p.rpw; r = r + 2u) {
        let row0 = (blk * qs_p.rpw + r) * wpw + warp * 2u;
        let live0 = row0 < rows;
        let live1 = row0 + 1u < rows;
        let r0 = select(rows - 1u, row0, live0);
        let r1 = select(rows - 1u, row0 + 1u, live1);
        let b0 = r0 * words;
        let b1 = r1 * words;
        var a0 = 0.0;
        var a1 = 0.0;
        var k = lane;
        loop {
            if (k + 5u * ssz >= words) { break; }
            let p0 = qs_w{M}[b0 + k];
            let p1 = qs_w{M}[b0 + k + ssz];
            let p2 = qs_w{M}[b0 + k + 2u * ssz];
            let p3 = qs_w{M}[b0 + k + 3u * ssz];
            let p4 = qs_w{M}[b0 + k + 4u * ssz];
            let p5 = qs_w{M}[b0 + k + 5u * ssz];
            let q0 = qs_w{M}[b1 + k];
            let q1 = qs_w{M}[b1 + k + ssz];
            let q2 = qs_w{M}[b1 + k + 2u * ssz];
            let q3 = qs_w{M}[b1 + k + 3u * ssz];
            let q4 = qs_w{M}[b1 + k + 4u * ssz];
            let q5 = qs_w{M}[b1 + k + 5u * ssz];
            let x0 = qs_x4[k];
            let x1 = qs_x4[k + ssz];
            let x2 = qs_x4[k + 2u * ssz];
            let x3 = qs_x4[k + 3u * ssz];
            let x4 = qs_x4[k + 4u * ssz];
            let x5 = qs_x4[k + 5u * ssz];
            a0 = a0 + dot(qs_i8x4(p0), x0) + dot(qs_i8x4(p1), x1) + dot(qs_i8x4(p2), x2)
                 + dot(qs_i8x4(p3), x3) + dot(qs_i8x4(p4), x4) + dot(qs_i8x4(p5), x5);
            a1 = a1 + dot(qs_i8x4(q0), x0) + dot(qs_i8x4(q1), x1) + dot(qs_i8x4(q2), x2)
                 + dot(qs_i8x4(q3), x3) + dot(qs_i8x4(q4), x4) + dot(qs_i8x4(q5), x5);
            k = k + 6u * ssz;
        }
        loop {
            if (k >= words) { break; }
            let x = qs_x4[k];
            a0 = a0 + dot(qs_i8x4(qs_w{M}[b0 + k]), x);
            a1 = a1 + dot(qs_i8x4(qs_w{M}[b1 + k]), x);
            k = k + ssz;
        }
        let t0 = subgroupAdd(a0);
        let t1 = subgroupAdd(a1);
        if (lane == 0u && live0) {
            let rw = unpack2x16float(qs_w{M}[rs0 + (r0 >> 1u)]);
            qs_y{M}[r0] = t0 * select(rw.x, rw.y, (r0 & 1u) == 1u);
        }
        if (lane == 0u && live1) {
            let rw = unpack2x16float(qs_w{M}[rs0 + (r1 >> 1u)]);
            qs_y{M}[r1] = t1 * select(rw.x, rw.y, (r1 & 1u) == 1u);
        }
    }
}
"#;

const Q82SG_WGSL_T: &str = r#"
struct QsP { rows_a: u32, rows_b: u32, rows_c: u32, cols: u32, rpw: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read>       qs_wa : array<u32>;
@group(0) @binding(1) var<storage, read>       qs_wb : array<u32>;
@group(0) @binding(2) var<storage, read>       qs_wc : array<u32>;
@group(0) @binding(3) var<storage, read>       qs_x  : array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> qs_ya : array<f32>;
@group(0) @binding(5) var<storage, read_write> qs_yb : array<f32>;
@group(0) @binding(6) var<storage, read_write> qs_yc : array<f32>;
@group(0) @binding(7) var<uniform>             qs_p  : QsP;
var<workgroup> qs_x4: array<vec4<f32>, 1024>;
fn qs_i8x4(w: u32) -> vec4<f32> {
    let s = i32(w);
    let b0 = (s << 24u) >> 24u;
    let b1 = (s << 16u) >> 24u;
    let b2 = (s <<  8u) >> 24u;
    let b3 =  s          >> 24u;
    return vec4<f32>(f32(b0), f32(b1), f32(b2), f32(b3));
}
{FNS}
@compute @workgroup_size(256)
fn q82_sg(@builtin(workgroup_id) wid: vec3<u32>,
          @builtin(local_invocation_index) lid: u32,
          @builtin(subgroup_invocation_id) lane: u32,
          @builtin(subgroup_size) ssz: u32) {
    let per = (256u / ssz) * qs_p.rpw;
    let ba = (qs_p.rows_a + per - 1u) / per;
    let bb = (qs_p.rows_b + per - 1u) / per;
    let wb = wid.x;
    if (wb < ba) {
        qs_run_a(wb, lid, lane, ssz);
    } else if (wb < ba + bb) {
        qs_run_b(wb - ba, lid, lane, ssz);
    } else {
        qs_run_c(wb - ba - bb, lid, lane, ssz);
    }
}
"#;

pub(crate) struct Prefill {
    pub(crate) group: wgpu::ComputePipeline,
    pub(crate) group_l: wgpu::BindGroupLayout,
    pub(crate) gu: wgpu::ComputePipeline,
    pub(crate) gu_l: wgpu::BindGroupLayout,
    pub(crate) dn: wgpu::ComputePipeline,
    pub(crate) dn_l: wgpu::BindGroupLayout,
    pub(crate) sum: wgpu::ComputePipeline,
    pub(crate) sum_l: wgpu::BindGroupLayout,
    /// `moeg_gu_q2`: the q2tp gate/up of the mixed profile (its layout has
    /// no vec4 weight bindings 2 and 3).
    pub(crate) gu_q2: wgpu::ComputePipeline,
    pub(crate) gu_q2_l: wgpu::BindGroupLayout,
}

pub(crate) struct Pipes {
    pub(crate) gu: wgpu::ComputePipeline,
    pub(crate) gu_l: wgpu::BindGroupLayout,
    pub(crate) dn: wgpu::ComputePipeline,
    pub(crate) dn_l: wgpu::BindGroupLayout,
    /// The pair with the softmax top-k select folded in (no select
    /// dispatch): `moe4_gu_f`, `moe4_dn_f`.
    pub(crate) gu_f: wgpu::ComputePipeline,
    pub(crate) gu_f_l: wgpu::BindGroupLayout,
    pub(crate) dn_f: wgpu::ComputePipeline,
    pub(crate) dn_f_l: wgpu::BindGroupLayout,
    /// `q82_mv3` (Q/K/V q8_2f in one dispatch); None on rejection or
    /// `CMF_MV3=0`.
    pub(crate) mv3: Option<(wgpu::ComputePipeline, wgpu::BindGroupLayout)>,
    /// `q82_mv3v`: the same with the value residual's lerp on the third
    /// matrix's input (Ripple); None on rejection or `CMF_MV3=0`.
    pub(crate) mv3v: Option<(wgpu::ComputePipeline, wgpu::BindGroupLayout)>,
    /// Subgroup folded-select pair (four rows a 128-lane workgroup).
    pub(crate) sg: Option<Sg>,
    /// Exact 32-lane subgroup tails for the ordinary four-row pair; None
    /// without fixed sg32, on device rejection, or `CMF_MOE_R4_SG=0`.
    pub(crate) exact_sg: Option<ExactSg>,
    /// `q82_sg`: warp-per-row q8_2f projections (Q/K/V together, O, head).
    pub(crate) q82sg: Option<(wgpu::ComputePipeline, wgpu::BindGroupLayout)>,
    /// Never-written output slot for the unused matrices of a `q82_sg` call.
    pub(crate) dummy_y: wgpu::Buffer,
    /// The expert-grouped batch kernels; None when the device rejected
    /// them (or `CMF_MOEG=0`): the batch graph keeps its per-token arm.
    pub(crate) prefill: Option<Prefill>,
}

fn build_mv3(c: &Ctx) -> Option<(wgpu::ComputePipeline, wgpu::BindGroupLayout)> {
    if std::env::var("CMF_MV3").as_deref() == Ok("0") {
        return None;
    }
    let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cmf-mv3"),
        source: wgpu::ShaderSource::Wgsl(mv3_wgsl().into()),
    });
    let p = c
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q82_mv3"),
            layout: None,
            module: &module,
            entry_point: Some("q82_mv3"),
            compilation_options: crate::gpu_wgpu::pco(),
            cache: c.pipeline_cache.as_ref(),
        });
    if let Some(e) = pollster::block_on(scope.pop()) {
        tracing::warn!("cmf-mv3 module rejected ({e}): Q/K/V keep three dispatches");
        return None;
    }
    let l = p.get_bind_group_layout(0);
    Some((p, l))
}

/// The fused Q/K/V q8_2f projection, when the module came up.
pub(crate) fn mv3(c: &Ctx) -> Option<&(wgpu::ComputePipeline, wgpu::BindGroupLayout)> {
    pipes(c).and_then(|p| p.mv3.as_ref())
}

fn build_mv3v(c: &Ctx) -> Option<(wgpu::ComputePipeline, wgpu::BindGroupLayout)> {
    if std::env::var("CMF_MV3").as_deref() == Ok("0") || std::env::var("CMF_VRES_FUSE").as_deref() == Ok("0") {
        return None;
    }
    let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cmf-mv3v"),
        source: wgpu::ShaderSource::Wgsl(mv3v_wgsl().into()),
    });
    let p = c
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q82_mv3v"),
            layout: None,
            module: &module,
            entry_point: Some("q82_mv3v"),
            compilation_options: crate::gpu_wgpu::pco(),
            cache: c.pipeline_cache.as_ref(),
        });
    if let Some(e) = pollster::block_on(scope.pop()) {
        tracing::warn!("cmf-mv3v module rejected ({e}): the value residual keeps its own dispatch");
        return None;
    }
    let l = p.get_bind_group_layout(0);
    Some((p, l))
}

/// Up to three q8_2f projections of one normed row `x` in ONE dispatch,
/// the last of them (V) over `lerp(e0, x, blend)` computed in the kernel:
/// `mats` = (weight, output, rows) for Q (or none: rows 0), K, V. False
/// when the kernel is missing or a width is outside it; nothing encoded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mv3v_encode(
    c: &Ctx,
    enc: &mut wgpu::CommandEncoder,
    x: &wgpu::Buffer,
    e0: &wgpu::Buffer,
    blend: f32,
    cols: usize,
    mats: [Option<(&wgpu::Buffer, &wgpu::Buffer, usize)>; 3],
) -> bool {
    let Some(ps) = pipes(c) else { return false };
    let Some((p, l)) = ps.mv3v.as_ref() else { return false };
    if cols % 16 != 0 || mats[2].is_none() {
        return false;
    }
    let r = |i: usize| mats[i].map_or(0, |m| m.2);
    let w = |i: usize| mats[i].map_or(mats[2].unwrap().0, |m| m.0);
    let y = |i: usize| mats[i].map_or(&ps.dummy_y, |m| m.1);
    let u = uniform_u32x8(
        c,
        [r(0) as u32, r(1) as u32, r(2) as u32, cols as u32, blend.to_bits(), 0, 0, 0],
    );
    let bind = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("q82-mv3v"),
        layout: l,
        entries: &[
            bind_buf(0, w(0)),
            bind_buf(1, w(1)),
            bind_buf(2, w(2)),
            bind_buf(3, x),
            bind_buf(4, y(0)),
            bind_buf(5, y(1)),
            bind_buf(6, y(2)),
            bind_buf(7, &u),
            bind_buf(8, e0),
        ],
    });
    let blocks: usize = (0..3).map(|i| r(i).div_ceil(4)).sum();
    let mut pass = begin_pass(enc);
    pass.set_pipeline(p);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups((blocks as u32).min(MAX_WG), 1, 1);
    true
}

/// The grouped kernels of `moeg_wide_wgsl`, compiled at the first Hy4-flash prompt.
pub(crate) fn prefill_wide(c: &Ctx) -> Option<&'static Prefill> {
    static P: crate::gpu_wgpu::PerDev<Option<Prefill>> = crate::gpu_wgpu::PerDev::new();
    P.get(c, || build_prefill(c, moeg_wide_wgsl())).as_ref()
}

fn build_prefill(c: &Ctx, wgsl: String) -> Option<Prefill> {
    if std::env::var("CMF_MOEG").as_deref() == Ok("0") {
        return None;
    }
    let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cmf-moeg"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipe = |ep: &str| {
        c.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: None,
                module: &module,
                entry_point: Some(ep),
                compilation_options: crate::gpu_wgpu::pco(),
                cache: c.pipeline_cache.as_ref(),
            })
    };
    let (group, gu, dn, sum) = (pipe("moeg_group"), pipe("moeg_gu"), pipe("moeg_dn"), pipe("moeg_sum"));
    let gu_q2 = pipe("moeg_gu_q2");
    if let Some(e) = pollster::block_on(scope.pop()) {
        tracing::warn!("cmf-moeg module rejected ({e}): batch MoE keeps the per-token kernels");
        return None;
    }
    Some(Prefill {
        group_l: group.get_bind_group_layout(0),
        gu_l: gu.get_bind_group_layout(0),
        dn_l: dn.get_bind_group_layout(0),
        sum_l: sum.get_bind_group_layout(0),
        gu_q2_l: gu_q2.get_bind_group_layout(0),
        group,
        gu,
        dn,
        sum,
        gu_q2,
    })
}

fn build(c: &Ctx) -> Option<Pipes> {
    let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cmf-moe-r4"),
        source: wgpu::ShaderSource::Wgsl(MOE4_WGSL.into()),
    });
    let pipe = |ep: &str| {
        c.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: None,
                module: &module,
                entry_point: Some(ep),
                compilation_options: crate::gpu_wgpu::pco(),
                cache: c.pipeline_cache.as_ref(),
            })
    };
    let gu = pipe("moe4_gu");
    let dn = pipe("moe4_dn");
    let gu_f = pipe("moe4_gu_f");
    let dn_f = pipe("moe4_dn_f");
    if let Some(e) = pollster::block_on(scope.pop()) {
        tracing::warn!("cmf-moe-r4 module rejected ({e}): MoE keeps the one-row kernels");
        return None;
    }
    let gu_l = gu.get_bind_group_layout(0);
    let dn_l = dn.get_bind_group_layout(0);
    let gu_f_l = gu_f.get_bind_group_layout(0);
    let dn_f_l = dn_f.get_bind_group_layout(0);
    let prefill = build_prefill(c, moeg_wgsl());
    let mv3 = build_mv3(c);
    let mv3v = build_mv3v(c);
    let sg = build_sg(c);
    let exact_sg = build_exact_sg(c);
    let q82sg = build_q82sg(c);
    let dummy_y = c.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("q82-sg-dummy"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    Some(Pipes {
        gu, gu_l, dn, dn_l, gu_f, gu_f_l, dn_f, dn_f_l, mv3, mv3v, sg, exact_sg, q82sg, dummy_y, prefill,
    })
}

/// The module's pipelines, or None when the device rejected them.
pub(crate) fn pipes(c: &Ctx) -> Option<&Pipes> {
    c.moe_r4_pipes.get_or_init(|| build(c)).as_ref()
}

/// The decode pair, unless `CMF_MOE_R4=0` (the A/B switch back to the
/// one-row kernels).
pub(crate) fn decode(c: &Ctx) -> Option<&Pipes> {
    if std::env::var("CMF_MOE_R4").as_deref() == Ok("0") {
        return None;
    }
    pipes(c)
}

/// The expert-grouped batch kernels (`CMF_MOEG=0` keeps the per-token arm).
pub(crate) fn prefill(c: &Ctx) -> Option<&Prefill> {
    pipes(c).and_then(|p| p.prefill.as_ref())
}

/// Can the row-blocked pair serve this q4tp geometry? Rows in fours, and
/// every expert's blob a whole number of 16-byte words (the nibble groups
/// are read as `vec4<u32>`, so each expert must start 16-byte aligned).
pub(crate) fn fits(hidden: usize, inter: usize, gu_mat16: u32, dn_mat16: u32) -> bool {
    hidden % 32 == 0
        && inter % 32 == 0
        && hidden % 4 == 0
        && inter % 4 == 0
        && gu_mat16 % 8 == 0
        && dn_mat16 % 8 == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wide_grouped_kernels_validate() {
        let src = moeg_wide_wgsl();
        for s in ["array<atomic<u32>, 513>", "gg_glu(ag7, au7)", "gr_cnt[lid + 256u]", "limit: f32"] {
            assert!(src.contains(s), "{s}");
        }
        assert!(!src.contains("257u") && !src.contains(", 257>") && !src.contains("exp(-ag"));
        assert_eq!((bucket_count_wide(512, true), bucket_count_wide(513, true)), (Some(513), None));
        let module = wgpu::naga::front::wgsl::parse_str(&src).expect("the wide grouped WGSL must parse");
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .expect("the wide grouped WGSL must validate");
    }

    #[test]
    fn grouped_prefill_keeps_a_trailing_shared_bucket_distinct() {
        assert_eq!(bucket_count(256, false), Some(256));
        assert_eq!(bucket_count(256, true), Some(257));
        assert_eq!(bucket_count(257, false), Some(257));
        assert_eq!(bucket_count(257, true), None);
        assert_eq!(bucket_count(0, false), None);
    }

    #[test]
    fn grouped_prefill_wgsl_validates_with_shared_bucket_guards() {
        let src = moeg_wgsl();
        assert!(src.contains("array<atomic<u32>, 257>"));
        assert!(src.contains("let nb = min(gr_p.n_exp, 257u)"));
        assert!(src.contains("if (e < nb)"));
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .expect("expert-grouped prefill WGSL must parse");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("expert-grouped prefill WGSL must validate");
    }

    /// The expert-grouped prefill's gate/up kernels at Flint's shapes (hidden
    /// 2048, expert width 512, 256 experts, top 6) on random payloads: the
    /// q4tp `moeg_gu` against the mixed profile's q2tp `moeg_gu_q2`, and the
    /// q4tp `moeg_dn` beside them, and `moeg_gu_q2` with the former f32(u32)
    /// field conversion, its outputs compared bit for bit. `MOEG_BENCH_K`
    /// prompt rows (512), best of `MOEG_BENCH_TRIES` (8) submits of 10
    /// dispatches. `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_moeg_gate_up_q2_vs_q4() {
        use cortiq_core::quant::{expected_nbytes, f32_to_f16};
        use cortiq_core::TensorDtype;
        let _gpu_env = crate::gpu::test_gpu_env("wgpu");
        let Some(c) = super::super::ctx() else {
            eprintln!("no wgpu adapter — skipping");
            return;
        };
        let _op = c.op_gate.enter();
        let Some(pg) = prefill(c) else {
            eprintln!("no grouped prefill pipelines — skipping");
            return;
        };
        let env_n = |k: &str, d: usize| -> usize { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) };
        let (hidden, inter, n_exp, slots) = (2048usize, 512usize, 256usize, 6usize);
        let k = env_n("MOEG_BENCH_K", 512);
        let tries = env_n("MOEG_BENCH_TRIES", 8);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        // one expert's blob: random weight plane and codes, finite row params
        let mut blob = |dt: TensorDtype, rows: usize, cols: usize| -> Vec<u8> {
            let n = expected_nbytes(dt, &[rows, cols]).unwrap();
            let gpr = cols / 32;
            let plane = rows * gpr * if dt == TensorDtype::Q2TiledP { 8 } else { 16 };
            let mut b: Vec<u8> = (0..n).map(|_| rnd() as u8).collect();
            for r in 0..rows {
                let o = plane + r * 4;
                b[o..o + 2].copy_from_slice(&f32_to_f16(-7.0).to_le_bytes());
                b[o + 2..o + 4].copy_from_slice(&f32_to_f16(0.1).to_le_bytes());
            }
            b
        };
        let stack = |blob: &mut dyn FnMut(TensorDtype, usize, usize) -> Vec<u8>, dt, rows, cols| -> (wgpu::Buffer, u32) {
            let one = blob(dt, rows, cols);
            let mut all = Vec::with_capacity(one.len() * n_exp);
            for _ in 0..n_exp {
                all.extend_from_slice(&blob(dt, rows, cols));
            }
            (storage_bytes(c, &all), (one.len() / 2) as u32)
        };
        let (g4, gu4_m16) = stack(&mut blob, TensorDtype::Q4TiledP, inter, hidden);
        let (u4, _) = stack(&mut blob, TensorDtype::Q4TiledP, inter, hidden);
        let (g2, gu2_m16) = stack(&mut blob, TensorDtype::Q2TiledP, inter, hidden);
        let (u2, _) = stack(&mut blob, TensorDtype::Q2TiledP, inter, hidden);
        let (d4, dn_m16) = stack(&mut blob, TensorDtype::Q4TiledP, hidden, inter);
        // k rows, six distinct experts each, bucketed by expert on the host
        let mut sel = vec![0u32; k * slots];
        for t in 0..k {
            let mut s = 0;
            while s < slots {
                let e = rnd() % n_exp as u32;
                if !sel[t * slots..t * slots + s].contains(&e) {
                    sel[t * slots + s] = e;
                    s += 1;
                }
            }
        }
        let mut off = vec![0u32; n_exp + 1];
        for &e in &sel {
            off[e as usize + 1] += 1;
        }
        for e in 0..n_exp {
            off[e + 1] += off[e];
        }
        let mut ent: Vec<u32> = (0..(k * slots) as u32).collect();
        ent.sort_by_key(|&i| sel[i as usize]);
        let x: Vec<f32> = (0..k * hidden).map(|_| (rnd() % 2000) as f32 / 1000.0 - 1.0).collect();
        let (xb, offb, entb) = (
            storage_bytes(c, bytemuck::cast_slice(&x)),
            storage_bytes(c, bytemuck::cast_slice(&off)),
            storage_bytes(c, bytemuck::cast_slice(&ent)),
        );
        let act = rw_f32(c, k * slots * inter, false);
        let ypart = rw_f32(c, k * slots * hidden, false);
        let u = |m16: u32, rows: usize, cols: usize| uniform_u32x8(c, [(cols / 32) as u32, rows as u32, slots as u32, m16, 0, 0, 0, 0]);
        let bg4 = bind_pairs(c, &pg.gu_l, &[(0, &g4), (1, &u4), (2, &g4), (3, &u4), (4, &xb), (5, &offb), (6, &entb), (7, &act), (8, &u(gu4_m16, inter, hidden))]);
        let bg2 = bind_pairs(c, &pg.gu_q2_l, &[(0, &g2), (1, &u2), (4, &xb), (5, &offb), (6, &entb), (7, &act), (8, &u(gu2_m16, inter, hidden))]);
        let bgd = bind_pairs(c, &pg.dn_l, &[(0, &d4), (1, &d4), (2, &act), (3, &offb), (4, &entb), (5, &ypart), (6, &u(dn_m16, hidden, inter))]);
        let tz = k.div_ceil(MOEG_TOKENS) as u32;
        let time = |p: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, rows: usize| -> f64 {
            let mut best = f64::MAX;
            for _ in 0..tries {
                let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("moeg-bench") });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                    pass.set_pipeline(p);
                    pass.set_bind_group(0, bg, &[]);
                    for _ in 0..10 {
                        pass.dispatch_workgroups((rows as u32).div_ceil(64), n_exp as u32, tz);
                    }
                }
                let t = std::time::Instant::now();
                c.queue.submit(Some(enc.finish()));
                let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
                best = best.min(t.elapsed().as_secs_f64() / 10.0);
            }
            best * 1e3
        };
        let w4 = 2.0 * (gu4_m16 as f64 * 2.0) * n_exp as f64;
        let w2 = 2.0 * (gu2_m16 as f64 * 2.0) * n_exp as f64;
        let t4 = time(&pg.gu, &bg4, inter);
        let t2 = time(&pg.gu_q2, &bg2, inter);
        let td = time(&pg.dn, &bgd, hidden);
        // the former form: `moeg_gu_q2` with each field converted by f32(u32)
        // (`MOEG_Q2X`: another q2_d16 body to try), outputs compared bit for bit
        let read = |b: &wgpu::Buffer, n: usize| -> Vec<f32> {
            let st = c.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            enc.copy_buffer_to_buffer(b, 0, &st, 0, (n * 4) as u64);
            c.queue.submit(Some(enc.finish()));
            st.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
            let v = bytemuck::cast_slice::<u8, f32>(&st.slice(..).get_mapped_range().unwrap()).to_vec();
            v
        };
        let src = moeg_wgsl();
        let a = src.find("fn moeg_gu_q2(").unwrap();
        let body = &src[a..a + src[a..].find("\n}\n").unwrap() + 3];
        let q2x = std::env::var("MOEG_Q2X").unwrap_or_else(|_| Q2_D16_CONV.to_string());
        let cand = format!("{src}\n{q2x}\n@compute @workgroup_size(64)\n{}", body.replace("fn moeg_gu_q2(", "fn moeg_gu_q2x(").replace("q2_d16(", "q2_d16x("));
        let m = c.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("moeg-q2x"), source: wgpu::ShaderSource::Wgsl(cand.into()) });
        let px = c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("moeg_gu_q2x"), layout: None, module: &m, entry_point: Some("moeg_gu_q2x"), compilation_options: crate::gpu_wgpu::pco(), cache: None });
        let actx = c.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (k * slots * inter * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let bgx = bind_pairs(c, &px.get_bind_group_layout(0), &[(0, &g2), (1, &u2), (4, &xb), (5, &offb), (6, &entb), (7, &actx), (8, &u(gu2_m16, inter, hidden))]);
        let tx = time(&px, &bgx, inter);
        let bg2c = bind_pairs(c, &pg.gu_q2_l, &[(0, &g2), (1, &u2), (4, &xb), (5, &offb), (6, &entb), (7, &actx), (8, &u(gu2_m16, inter, hidden))]);
        let _ = time(&pg.gu_q2, &bg2c, inter);
        let ref_act = read(&actx, k * slots * inter);
        let _ = time(&px, &bgx, inter);
        let got = read(&actx, k * slots * inter);
        let same = ref_act.iter().zip(&got).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        let maxd = ref_act.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("moeg bench: k={k} rows, {n_exp} experts, top {slots}, hidden {hidden}, expert width {inter}");
        eprintln!("  gate/up q4tp (moeg_gu)    {t4:8.3} ms  ({:.0} GB/s of weights)", w4 / t4 / 1e6);
        eprintln!("  gate/up q2tp (moeg_gu_q2) {t2:8.3} ms  ({:.0} GB/s of weights)", w2 / t2 / 1e6);
        eprintln!("  gate/up q2tp, f32(u32)    {tx:8.3} ms  ({:.0} GB/s of weights); {same}/{} outputs bit-identical, max |diff| {maxd:e}", w2 / tx / 1e6, ref_act.len());
        eprintln!("  down    q4tp (moeg_dn)    {td:8.3} ms");
    }

    /// The bench's other `q2_d16x` body: `q2_d16` before the float-bits form,
    /// each field converted by f32(u32), the products in the same order.
    const Q2_D16_CONV: &str = "fn q2_d16x(w: u32, a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> f32 {\n    return (f32(w & 3u) - 1.5) * a.x + (f32((w >> 2u) & 3u) - 1.5) * a.y + (f32((w >> 4u) & 3u) - 1.5) * a.z + (f32((w >> 6u) & 3u) - 1.5) * a.w\n         + (f32((w >> 8u) & 3u) - 1.5) * b.x + (f32((w >> 10u) & 3u) - 1.5) * b.y + (f32((w >> 12u) & 3u) - 1.5) * b.z + (f32((w >> 14u) & 3u) - 1.5) * b.w\n         + (f32((w >> 16u) & 3u) - 1.5) * c.x + (f32((w >> 18u) & 3u) - 1.5) * c.y + (f32((w >> 20u) & 3u) - 1.5) * c.z + (f32((w >> 22u) & 3u) - 1.5) * c.w\n         + (f32((w >> 24u) & 3u) - 1.5) * d.x + (f32((w >> 26u) & 3u) - 1.5) * d.y + (f32((w >> 28u) & 3u) - 1.5) * d.z + (f32((w >> 30u) & 3u) - 1.5) * d.w;\n}";

    #[test]
    fn exact_subgroup_tail_wgsl_validates() {
        let src = format!("{MOE4_WGSL}{MOE4_EXACT_SG_WGSL}");
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .expect("exact subgroup-tail WGSL must parse");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("exact subgroup-tail WGSL must validate");
    }
}
