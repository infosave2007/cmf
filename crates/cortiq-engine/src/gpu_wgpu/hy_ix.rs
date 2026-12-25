//! Hy4-flash's sparse layers on the wgpu graphs past the positions they read
//! whole (`hy4::select_groups` / `pool_group`; the CUDA kernels are
//! `gpu_cuda/hy4_rows.cu`). Every position adds its normed latent with its
//! rotated key, and its normed token key, to the layer's caches; every
//! `ratio` positions make a group whose key is the gate-softmax mixture of
//! their token keys, normed and turned at the group's first place. A row
//! scores the complete groups before its own, reads the `keep` best (ties to
//! the lower group) and its own up to itself, and attends over those
//! positions in the absorbed form: the query through kv_b's key part into
//! the latent space, the softmax with the head's sink, the mixture back
//! through kv_b's value part. Every kernel takes the rows of a prompt chunk.

use super::*;
use std::sync::{Arc, Mutex, OnceLock};

const SRC: &str = r#"
struct P { lora: u32, rope: u32, id: u32, ih: u32, ratio: u32, pos: u32, keep: u32, scs: u32,
           nh: u32, nope: u32, vd: u32, hidden: u32, g0: u32, rows: u32, scale: f32, eps: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> lin: array<f32>;
@group(0) @binding(2) var<storage, read> kva: array<f32>;
@group(0) @binding(3) var<storage, read> tab: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> tk: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> tkn: array<f32>;
@group(0) @binding(7) var<storage, read_write> lat: array<f32>;
@group(0) @binding(8) var<storage, read_write> tks: array<f32>;
@group(0) @binding(9) var<storage, read> kvp: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> kgp: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> kn: array<f32>;
@group(0) @binding(12) var<storage, read> ape: array<f32>;
@group(0) @binding(13) var<storage, read_write> gk: array<f32>;
@group(0) @binding(14) var<storage, read> iq: array<f32>;
@group(0) @binding(16) var<storage, read_write> iqr: array<f32>;
@group(0) @binding(17) var<storage, read_write> hwv: array<f32>;
@group(0) @binding(18) var<storage, read> iqv: array<vec4<f32>>;
@group(0) @binding(19) var<storage, read> gkv: array<vec4<f32>>;
@group(0) @binding(20) var<storage, read_write> sc: array<f32>;
@group(0) @binding(21) var<storage, read_write> sel: array<u32>;
@group(0) @binding(22) var<storage, read> q: array<f32>;
@group(0) @binding(24) var<storage, read_write> ql: array<f32>;
@group(0) @binding(25) var<storage, read> qlv: array<vec4<f32>>;
@group(0) @binding(26) var<storage, read> latv: array<vec4<f32>>;
@group(0) @binding(27) var<storage, read> sink: array<f32>;
@group(0) @binding(28) var<storage, read_write> ol: array<vec4<f32>>;
@group(0) @binding(29) var<storage, read> wkvv: array<vec4<f32>>;
@group(0) @binding(30) var<storage, read_write> outv: array<f32>;

@group(0) @binding(32) var<storage, read> tksv: array<vec4<f32>>;
@group(0) @binding(33) var<storage, read_write> kpo: array<f32>;
@group(0) @binding(34) var<storage, read> kpi: array<vec4<f32>>;
@group(0) @binding(35) var<storage, read_write> pml: array<vec2<f32>>;
@group(0) @binding(36) var<storage, read_write> pac: array<vec4<f32>>;

var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> rs_th: u32;
var<workgroup> rs_need: u32;
var<workgroup> qw: array<vec4<f32>, 512>;
var<workgroup> hww: array<f32, 16>;
var<workgroup> red: array<f32, 256>;
var<workgroup> redu: array<u32, 256>;
var<workgroup> row: array<f32, 512>;
var<workgroup> prob: array<f32, 2048>;
var<workgroup> mix4: array<vec4<f32>, 256>;

fn sum256(t: u32, v: f32) -> f32 {
    red[t] = v;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (t < st) { red[t] = red[t] + red[t + st]; }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

// the sum of `v` over the threads up to and with `t`
fn scan256(t: u32, v: u32) -> u32 {
    redu[t] = v;
    workgroupBarrier();
    for (var o = 1u; o < 256u; o = o << 1u) {
        var a = 0u;
        if (t >= o) { a = redu[t - o]; }
        workgroupBarrier();
        redu[t] = redu[t] + a;
        workgroupBarrier();
    }
    let r = redu[t];
    workgroupBarrier();
    return r;
}

// a thread a sixteenth of (a matrix row, a chunk row): `tk` over the input.
// One thread a matrix row walked its 768 words in turn, 0.2 ms a layer.
@compute @workgroup_size(256)
fn hx_key(@builtin(global_invocation_id) g: vec3<u32>) {
    let h4 = p.hidden / 4u;
    let n = h4 / 16u;
    let d = g.x / 16u;
    let part = g.x % 16u;
    let a0 = d * h4 + part * n;
    let b0 = g.y * h4 + part * n;
    if (a0 >= arrayLength(&tk)) { return; }
    var a = 0.0;
    for (var e = 0u; e < n; e = e + 4u) {
        a = a + dot(tk[a0 + e], x[b0 + e]) + dot(tk[a0 + e + 1u], x[b0 + e + 1u])
            + dot(tk[a0 + e + 2u], x[b0 + e + 2u]) + dot(tk[a0 + e + 3u], x[b0 + e + 3u]);
    }
    kpo[g.y * (arrayLength(&tk) / h4) * 16u + g.x] = a;
}

fn kp_row(i: u32) -> f32 {
    let s = kpi[i * 4u] + kpi[i * 4u + 1u] + kpi[i * 4u + 2u] + kpi[i * 4u + 3u];
    return s.x + s.y + s.z + s.w;
}

// a workgroup a row: its normed latent, its rotated key and its token key
@compute @workgroup_size(256)
fn hx_put(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let r = w.x;
    let wd = p.lora + p.rope;
    let at = (p.pos + r) * wd;
    for (var l = t; l < p.lora; l = l + 256u) { lat[at + l] = lin[r * p.lora + l]; }
    let hf = p.rope / 2u;
    let kb = r * wd + p.lora;
    for (var i = t; i < hf; i = i + 256u) {
        let a = kva[kb + i];
        let b = kva[kb + hf + i];
        let s = tab[r * hf + i];
        lat[at + p.lora + i] = a * s.y - b * s.x;
        lat[at + p.lora + hf + i] = b * s.y + a * s.x;
    }
    var s2 = 0.0;
    for (var d = t; d < p.id; d = d + 256u) {
        let a = kp_row(r * p.id + d);
        row[d] = a;
        s2 = s2 + a * a;
    }
    let inv = 1.0 / sqrt(sum256(t, s2) / f32(p.id) + p.eps);
    for (var d = t; d < p.id; d = d + 256u) { tks[(p.pos + r) * p.id + d] = row[d] * inv * tkn[d]; }
}

// a workgroup a group g0 + j, its table row j
@compute @workgroup_size(256)
fn hx_pool(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let g = p.g0 + w.x;
    var s2 = 0.0;
    for (var d = t; d < p.id; d = d + 256u) {
        var v: array<f32, 8>;
        var c: array<f32, 8>;
        var mx = -3.0e38;
        for (var s = 0u; s < p.ratio; s = s + 1u) {
            let d4 = p.id / 4u;
            let kb = (g * p.ratio + s) * d4;
            var a = 0.0;
            var b = ape[s * p.id + d];
            for (var e = 0u; e < d4; e = e + 1u) {
                let k = tksv[kb + e];
                a = a + dot(kvp[d * d4 + e], k);
                b = b + dot(kgp[d * d4 + e], k);
            }
            v[s] = a;
            c[s] = b;
            mx = max(mx, b);
        }
        var z = 0.0;
        var y = 0.0;
        for (var s = 0u; s < p.ratio; s = s + 1u) {
            let e = exp(c[s] - mx);
            z = z + e;
            y = y + e * v[s];
        }
        y = y / z;
        row[d] = y;
        s2 = s2 + y * y;
    }
    let inv = 1.0 / sqrt(sum256(t, s2) / f32(p.id) + p.eps);
    let n0 = p.id - p.rope;
    let hf = p.rope / 2u;
    for (var d = t; d < n0; d = d + 256u) { gk[g * p.id + d] = row[d] * inv * kn[d]; }
    for (var i = t; i < hf; i = i + 256u) {
        let a = row[n0 + i] * inv * kn[n0 + i];
        let b = row[n0 + hf + i] * inv * kn[n0 + hf + i];
        let s = tab[w.x * hf + i];
        gk[g * p.id + n0 + i] = a * s.y - b * s.x;
        gk[g * p.id + n0 + hf + i] = b * s.y + a * s.x;
    }
}

// a workgroup a row: its index query turned at its place, its head weights
@compute @workgroup_size(256)
fn hx_iq(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let r = w.x;
    let n = p.ih * p.id;
    let n0 = p.id - p.rope;
    let hf = p.rope / 2u;
    for (var e = t; e < n; e = e + 256u) {
        let c = e % p.id;
        let at = r * n + e;
        if (c < n0) { iqr[at] = iq[at]; continue; }
        let i = c - n0;
        if (i < hf) {
            let s = tab[r * hf + i];
            iqr[at] = iq[at] * s.y - iq[at + hf] * s.x;
        } else {
            let s = tab[r * hf + i - hf];
            iqr[at] = iq[at] * s.y + iq[at - hf] * s.x;
        }
    }
    let scl = 1.0 / sqrt(f32(p.ih) * f32(p.id));
    for (var h = t; h < p.ih; h = h + 256u) { hwv[r * p.ih + h] = kp_row(r * p.ih + h) * scl; }
}

// a thread a (group, row): the score of a complete group before the row's
// own; the query waits in the workgroup, a group's key is read once
@compute @workgroup_size(256)
fn hx_score(@builtin(local_invocation_index) t: u32, @builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    let r = w.y;
    let d4 = p.id / 4u;
    let nq = p.ih * d4;
    for (var i = t; i < nq; i = i + 256u) { qw[i] = iqv[r * nq + i]; }
    if (t < 16u) {
        var v = 0.0;
        if (t < p.ih) { v = hwv[r * p.ih + t]; }
        hww[t] = v;
    }
    workgroupBarrier();
    if (g.x >= (p.pos + r) / p.ratio) { return; }
    let kb = g.x * d4;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    let two = p.ih > 4u;
    let four = p.ih > 8u;
    for (var e = 0u; e < d4; e = e + 1u) {
        let v = gkv[kb + e];
        a0 = a0 + vec4<f32>(dot(qw[e], v), dot(qw[d4 + e], v), dot(qw[2u * d4 + e], v), dot(qw[3u * d4 + e], v));
        if (two) { a1 = a1 + vec4<f32>(dot(qw[4u * d4 + e], v), dot(qw[5u * d4 + e], v), dot(qw[6u * d4 + e], v), dot(qw[7u * d4 + e], v)); }
        if (four) {
            a2 = a2 + vec4<f32>(dot(qw[8u * d4 + e], v), dot(qw[9u * d4 + e], v), dot(qw[10u * d4 + e], v), dot(qw[11u * d4 + e], v));
            a3 = a3 + vec4<f32>(dot(qw[12u * d4 + e], v), dot(qw[13u * d4 + e], v), dot(qw[14u * d4 + e], v), dot(qw[15u * d4 + e], v));
        }
    }
    let z = vec4<f32>(0.0);
    sc[r * p.scs + g.x] = dot(vec4<f32>(hww[0], hww[1], hww[2], hww[3]), max(a0, z)) + dot(vec4<f32>(hww[4], hww[5], hww[6], hww[7]), max(a1, z))
        + dot(vec4<f32>(hww[8], hww[9], hww[10], hww[11]), max(a2, z)) + dot(vec4<f32>(hww[12], hww[13], hww[14], hww[15]), max(a3, z));
}

fn okey(f: f32) -> u32 {
    let b = bitcast<u32>(f);
    return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

// a workgroup a row: the positions of its groups in order, then its own
// group's up to itself, then (at the end of its stretch) their count
@compute @workgroup_size(256)
fn hx_select(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let r = w.x;
    let sb = r * p.scs;
    let cand = (p.keep + 1u) * p.ratio;
    let ob = r * (cand + 1u);
    let npos = p.pos + r + 1u;
    let np = (npos - 1u) / p.ratio;
    let keep = p.keep;
    let all = np <= keep;
    var th = 0u;
    var need = keep;
    if (!all) {
        // the keep-th largest key a byte at a time, and how many of its
        // equals are among the keep
        if (t == 0u) { rs_th = 0u; rs_need = keep; }
        for (var i = 0u; i < 4u; i = i + 1u) {
            let sh = 24u - 8u * i;
            atomicStore(&hist[t], 0u);
            workgroupBarrier();
            let top = rs_th;
            for (var g = t; g < np; g = g + 256u) {
                let k = okey(sc[sb + g]);
                if (i == 0u || (k >> (sh + 8u)) == (top >> (sh + 8u))) { atomicAdd(&hist[(k >> sh) & 255u], 1u); }
            }
            workgroupBarrier();
            if (t == 0u) {
                var left = rs_need;
                var b = 255u;
                loop {
                    let n = atomicLoad(&hist[b]);
                    if (n >= left || b == 0u) { break; }
                    left = left - n;
                    b = b - 1u;
                }
                rs_need = left;
                rs_th = top | (b << sh);
            }
            workgroupBarrier();
        }
        th = rs_th;
        need = rs_need;
        workgroupBarrier();
    }
    let per = (np + 255u) / 256u;
    let a = t * per;
    let b = min(np, a + per);
    var gt = 0u;
    var eq = 0u;
    for (var g = a; g < b; g = g + 1u) {
        if (all) { gt = gt + 1u; continue; }
        let k = okey(sc[sb + g]);
        gt = gt + select(0u, 1u, k > th);
        eq = eq + select(0u, 1u, k == th);
    }
    let eq_before = scan256(t, eq) - eq;
    var take_eq = 0u;
    if (need > eq_before) { take_eq = min(eq, need - eq_before); }
    let mine = gt + take_eq;
    let upto = scan256(t, mine);
    var at = ob + (upto - mine) * p.ratio;
    var seen = eq_before;
    for (var g = a; g < b; g = g + 1u) {
        var take = all;
        if (!all) {
            let k = okey(sc[sb + g]);
            if (k > th) { take = true; } else if (k == th) { take = seen < need; seen = seen + 1u; }
        }
        if (take) {
            for (var j = 0u; j < p.ratio; j = j + 1u) { sel[at + j] = g * p.ratio + j; }
            at = at + p.ratio;
        }
    }
    let chosen = min(np, keep) * p.ratio;
    let tail0 = np * p.ratio;
    for (var g = tail0 + t; g < npos; g = g + 256u) { sel[ob + chosen + g - tail0] = g; }
    if (t == 0u) { sel[ob + cand] = chosen + npos - tail0; }
}

// a workgroup a (row, head): the query in the caches' coordinates, the scale
// in it; a thread four channels over a half of kv_b's key rows
@compute @workgroup_size(256)
fn hx_qlat(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let wd = p.lora + p.rope;
    let c4 = p.lora / 4u;
    let i = w.x + w.y * 32768u;
    let r = i / p.nh;
    let h = i % p.nh;
    if (i >= p.rows * p.nh) { return; }
    let qb = i * (p.rope + p.nope);
    let parts = 256u / c4;
    let c = t % c4;
    let part = t / c4;
    let n = (p.nope + parts - 1u) / parts;
    var a = vec4<f32>(0.0);
    if (part < parts) {
        let wb = h * (p.nope + p.vd) * c4 + c;
        let end = min(p.nope, (part + 1u) * n);
        var d = part * n;
        for (; d + 4u <= end; d = d + 4u) {
            a = a + q[qb + p.rope + d] * wkvv[wb + d * c4] + q[qb + p.rope + d + 1u] * wkvv[wb + (d + 1u) * c4]
                + q[qb + p.rope + d + 2u] * wkvv[wb + (d + 2u) * c4] + q[qb + p.rope + d + 3u] * wkvv[wb + (d + 3u) * c4];
        }
        for (; d < end; d = d + 1u) { a = a + q[qb + p.rope + d] * wkvv[wb + d * c4]; }
    }
    mix4[t] = a;
    workgroupBarrier();
    if (part == 0u) {
        for (var o = 1u; o < parts; o = o + 1u) { a = a + mix4[t + o * c4]; }
        a = a * p.scale;
        let at = i * wd + c * 4u;
        ql[at] = a.x;
        ql[at + 1u] = a.y;
        ql[at + 2u] = a.z;
        ql[at + 3u] = a.w;
    }
    let hf = p.rope / 2u;
    for (var k = t; k < hf; k = k + 256u) {
        let s = tab[r * hf + k];
        ql[i * wd + p.lora + k] = (q[qb + k] * s.y - q[qb + hf + k] * s.x) * p.scale;
        ql[i * wd + p.lora + hf + k] = (q[qb + hf + k] * s.y + q[qb + k] * s.x) * p.scale;
    }
}

// a workgroup 256 positions of a (row, head): their scores, the stretch's
// maximum and sum, its mixture not yet divided
@compute @workgroup_size(256)
fn hx_part(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let r = w.x / p.nh;
    let cand = (p.keep + 1u) * p.ratio;
    let sb = r * (cand + 1u);
    let ns = sel[sb + cand];
    let j0 = w.y * 256u;
    let nc = (cand + 255u) / 256u;
    let at = w.x * nc + w.y;
    let w4 = (p.lora + p.rope) / 4u;
    let c4 = p.lora / 4u;
    let qb = w.x * w4;
    var a = -3.0e38;
    if (j0 + t < ns) {
        let kb = sel[sb + j0 + t] * w4;
        a = 0.0;
        for (var e = 0u; e < w4; e = e + 4u) {
            a = a + dot(qlv[qb + e], latv[kb + e]) + dot(qlv[qb + e + 1u], latv[kb + e + 1u])
                + dot(qlv[qb + e + 2u], latv[kb + e + 2u]) + dot(qlv[qb + e + 3u], latv[kb + e + 3u]);
        }
        redu[t] = kb;
    }
    red[t] = a;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (t < st) { red[t] = max(red[t], red[t + st]); }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();
    var e = 0.0;
    if (j0 + t < ns) { e = exp(a - m); }
    prob[t] = e;
    let z = sum256(t, e);
    if (t == 0u) { pml[at] = vec2<f32>(m, z); }
    let parts = 256u / c4;
    let c = t % c4;
    let part = t / c4;
    var acc = vec4<f32>(0.0);
    if (part < parts && j0 < ns) {
        let n = min(256u, ns - j0);
        for (var j = part; j < n; j = j + parts) { acc = acc + prob[j] * latv[redu[j] + c]; }
    }
    mix4[t] = acc;
    workgroupBarrier();
    if (part == 0u) {
        for (var o = 1u; o < parts; o = o + 1u) { acc = acc + mix4[t + o * c4]; }
        pac[at * c4 + c] = acc;
    }
}

// a workgroup a (row, head): its stretches together, with the sink
@compute @workgroup_size(256)
fn hx_merge(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let nc = ((p.keep + 1u) * p.ratio + 255u) / 256u;
    let at = w.x * nc;
    let sk = sink[w.x % p.nh];
    var m = sk;
    for (var i = 0u; i < nc; i = i + 1u) { m = max(m, pml[at + i].x); }
    var z = exp(sk - m);
    for (var i = 0u; i < nc; i = i + 1u) { z = z + pml[at + i].y * exp(pml[at + i].x - m); }
    let c4 = p.lora / 4u;
    for (var c = t; c < c4; c = c + 256u) {
        var a = vec4<f32>(0.0);
        for (var i = 0u; i < nc; i = i + 1u) { a = a + pac[(at + i) * c4 + c] * exp(pml[at + i].x - m); }
        ol[w.x * c4 + c] = a / z;
    }
}

// a workgroup a (row, head): the scores over the row's positions, the
// softmax with the sink, the latents' mixture
@compute @workgroup_size(256)
fn hx_attn(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let i = wg.x + wg.y * 32768u;
    if (i >= p.rows * p.nh) { return; }
    let r = i / p.nh;
    let h = i % p.nh;
    let cand = (p.keep + 1u) * p.ratio;
    let sb = r * (cand + 1u);
    let ns = sel[sb + cand];
    let w4 = (p.lora + p.rope) / 4u;
    let qb = i * w4;
    let sk = sink[h];
    var mx = sk;
    for (var j = t; j < ns; j = j + 256u) {
        let kb = sel[sb + j] * w4;
        var a = 0.0;
        for (var e = 0u; e < w4; e = e + 1u) { a = a + dot(qlv[qb + e], latv[kb + e]); }
        prob[j] = a;
        mx = max(mx, a);
    }
    red[t] = mx;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (t < st) { red[t] = max(red[t], red[t + st]); }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();
    var z = 0.0;
    for (var j = t; j < ns; j = j + 256u) {
        let e = exp(prob[j] - m);
        prob[j] = e;
        z = z + e;
    }
    let iz = 1.0 / (sum256(t, z) + exp(sk - m));
    let c4 = p.lora / 4u;
    let parts = 256u / c4;
    let c = t % c4;
    let part = t / c4;
    var acc = vec4<f32>(0.0);
    if (part < parts) {
        for (var j = part; j < ns; j = j + parts) { acc = acc + prob[j] * latv[sel[sb + j] * w4 + c]; }
    }
    mix4[t] = acc;
    workgroupBarrier();
    if (part == 0u) {
        for (var o = 1u; o < parts; o = o + 1u) { acc = acc + mix4[t + o * c4]; }
        ol[i * c4 + c] = acc * iz;
    }
}

// a thread an output channel of a row: kv_b's value part over its head's mixture
@compute @workgroup_size(256)
fn hx_out(@builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    let o = g.x;
    if (o >= p.nh * p.vd) { return; }
    let h = o / p.vd;
    let c4 = p.lora / 4u;
    let wb = (h * (p.nope + p.vd) + p.nope + o % p.vd) * c4;
    let lb = (w.y * p.nh + h) * c4;
    var a = 0.0;
    for (var l = 0u; l < c4; l = l + 4u) {
        a = a + dot(wkvv[wb + l], ol_r[lb + l]) + dot(wkvv[wb + l + 1u], ol_r[lb + l + 1u])
            + dot(wkvv[wb + l + 2u], ol_r[lb + l + 2u]) + dot(wkvv[wb + l + 3u], ol_r[lb + l + 3u]);
    }
    outv[w.y * p.nh * p.vd + o] = a;
}
@group(0) @binding(31) var<storage, read> ol_r: array<vec4<f32>>;
"#;

struct Pipes {
    key: wgpu::ComputePipeline,
    part: wgpu::ComputePipeline,
    merge: wgpu::ComputePipeline,
    put: wgpu::ComputePipeline,
    pool: wgpu::ComputePipeline,
    iq: wgpu::ComputePipeline,
    score: wgpu::ComputePipeline,
    select: wgpu::ComputePipeline,
    qlat: wgpu::ComputePipeline,
    attn: wgpu::ComputePipeline,
    out: wgpu::ComputePipeline,
}

static PIPES: crate::gpu_wgpu::PerDev<Option<Pipes>> = crate::gpu_wgpu::PerDev::new();

fn pipes(c: &Ctx) -> Option<&'static Pipes> {
    PIPES
        .get(c, || {
            let l = c.device.limits();
            // the probabilities, a row of vec4, two of f32 and one of u32
            if l.max_storage_buffers_per_shader_stage < 9 || l.max_compute_workgroup_storage_size < 16_384 {
                return None;
            }
            let sc = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let m = c.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hy-ix"), source: wgpu::ShaderSource::Wgsl(SRC.into()) });
            let mk = |e: &str| {
                c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(e),
                    layout: None,
                    module: &m,
                    entry_point: Some(e),
                    compilation_options: crate::gpu_wgpu::pco(),
                    cache: c.pipeline_cache.as_ref(),
                })
            };
            let p = Pipes {
                key: mk("hx_key"),
                part: mk("hx_part"),
                merge: mk("hx_merge"),
                put: mk("hx_put"),
                pool: mk("hx_pool"),
                iq: mk("hx_iq"),
                score: mk("hx_score"),
                select: mk("hx_select"),
                qlat: mk("hx_qlat"),
                attn: mk("hx_attn"),
                out: mk("hx_out"),
            };
            if let Some(e) = pollster::block_on(sc.pop()) {
                tracing::warn!("Hy4-flash's indexer kernels rejected: {e}");
                return None;
            }
            Some(p)
        })
        .as_ref()
}

/// The kernels exist on this device and take this layer's geometry.
pub(crate) fn takes(c: &Ctx, d: &crate::gpu::GraphHyIndexer<'_>, lora: usize, rope: usize, hidden: usize) -> bool {
    d.id <= 512
        && d.id % 4 == 0
        && rope % 4 == 0
        && rope <= d.id
        && hidden % 256 == 0
        && lora % 16 == 0
        && (lora + rope) % 16 == 0
        && (16..=1024).contains(&lora)
        && [4, 8, 16].contains(&d.ih)
        && d.ih * d.id <= 2048
        && (1..=8).contains(&d.ratio)
        && d.group_topk > 1
        && d.group_topk * d.ratio <= 2048
        && pipes(c).is_some()
}

/// A layer's caches by (sequence, layer), `cap` positions of them, `rows`
/// written so far.
struct Caches {
    lat: wgpu::Buffer,
    tks: wgpu::Buffer,
    gk: wgpu::Buffer,
    cap: usize,
    rows: usize,
}

fn caches() -> &'static Mutex<HashMap<(u64, usize), Caches>> {
    static M: OnceLock<Mutex<HashMap<(u64, usize), Caches>>> = OnceLock::new();
    M.get_or_init(Default::default)
}

/// Drop a sequence's caches (`kv_mirror_reset`).
pub(crate) fn reset(kv_id: u64) {
    caches().lock().unwrap().retain(|k, _| k.0 != kv_id);
}

/// A sparse layer's small weights on the card (its index query and output
/// gate ride the graph's own matrices).
pub(crate) struct Weights {
    hw: wgpu::Buffer,
    tk: wgpu::Buffer,
    tk_norm: wgpu::Buffer,
    kv: wgpu::Buffer,
    kg: wgpu::Buffer,
    k_norm: wgpu::Buffer,
    ape: wgpu::Buffer,
    wkv: wgpu::Buffer,
    sink: wgpu::Buffer,
    pub ih: usize,
    pub id: usize,
    pub ratio: usize,
    pub group_topk: usize,
}

impl Weights {
    /// The positions a row reads whole.
    pub(crate) fn dense(&self) -> usize {
        self.group_topk * self.ratio
    }
}

/// A layer's small weights on the card, made once a tensor set (kv_b in f32
/// is 29 MB a layer: never per token).
pub(crate) fn weights(c: &Ctx, d: &crate::gpu::GraphHyIndexer<'_>, sinks: &[f32]) -> Arc<Weights> {
    static M: OnceLock<Mutex<HashMap<(usize, usize), (u64, Arc<Weights>)>>> = OnceLock::new();
    let key = (d.kv_b.as_ptr() as usize, d.tk.as_ptr() as usize);
    // an address is no identity: another model's tables can land on it
    let all = [d.hw, d.tk, d.tk_norm, d.kv, d.kg, d.k_norm, d.ape, d.kv_b, sinks];
    let fp = all.iter().fold(0u64, |h, v| h.rotate_left(7) ^ crate::gpu::fp_f32(v));
    let m = M.get_or_init(Default::default);
    if let Some((f, w)) = m.lock().unwrap().get(&key) {
        if *f == fp {
            return w.clone();
        }
    }
    let stor = |v: &[f32], label: &'static str| {
        c.resident.fetch_add((v.len() * 4) as u64, std::sync::atomic::Ordering::Relaxed);
        c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::cast_slice(v), usage: wgpu::BufferUsages::STORAGE })
    };
    let w = Arc::new(Weights {
        hw: stor(d.hw, "hx-hw"),
        tk: stor(d.tk, "hx-tk"),
        tk_norm: stor(d.tk_norm, "hx-tkn"),
        kv: stor(d.kv, "hx-kv"),
        kg: stor(d.kg, "hx-kg"),
        k_norm: stor(d.k_norm, "hx-kn"),
        ape: stor(d.ape, "hx-ape"),
        wkv: stor(d.kv_b, "hx-wkv"),
        sink: stor(sinks, "hx-sink"),
        ih: d.ih,
        id: d.id,
        ratio: d.ratio,
        group_topk: d.group_topk,
    });
    if m.lock().unwrap().insert(key, (fp, w.clone())).is_some() {
        let bytes = all.iter().map(|v| v.len() * 4).sum::<usize>() as u64;
        c.resident.fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
    }
    w
}

/// The layer's caches with room for `need` positions, `have` of them
/// written; None when they do not hold exactly those rows.
fn ensure(c: &Ctx, key: (u64, usize), wd: usize, id: usize, ratio: usize, need: usize, have: usize) -> Option<[wgpu::Buffer; 3]> {
    let mut m = caches().lock().unwrap();
    let old = m.remove(&key);
    if old.as_ref().map_or(0, |o| o.rows) < have {
        return None;
    }
    let mut n = match old {
        Some(o) if o.cap >= need => o,
        old => {
            let cap = need.max(old.as_ref().map_or(0, |o| 2 * o.cap)).max(4096).next_multiple_of(ratio * 64);
            let mk = |label: &'static str, words: usize| {
                c.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: (words.max(1) * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            let n = Caches { lat: mk("hx-lat", cap * wd), tks: mk("hx-tks", cap * id), gk: mk("hx-gk", cap / ratio * id), cap, rows: have };
            if let Some(o) = old {
                let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("hx-grow") });
                for (src, dst, w) in [(&o.lat, &n.lat, have * wd), (&o.tks, &n.tks, have * id), (&o.gk, &n.gk, have / ratio * id)] {
                    if w > 0 {
                        enc.copy_buffer_to_buffer(src, 0, dst, 0, (w * 4) as u64);
                    }
                }
                c.queue.submit(Some(enc.finish()));
            }
            n
        }
    };
    n.rows = need;
    let r = [n.lat.clone(), n.tks.clone(), n.gk.clone()];
    m.insert(key, n);
    Some(r)
}

/// A chunk's rows into a sparse layer: `k` rows from position `pos` on.
pub(crate) struct Rows<'a> {
    pub key: (u64, usize),
    pub w: &'a Weights,
    pub nh: usize,
    pub rope: usize,
    pub nope: usize,
    pub vd: usize,
    pub lora: usize,
    pub hidden: usize,
    pub scale: f32,
    pub eps: f32,
    pub pos: usize,
    pub k: usize,
    /// The layer's rotary frequencies.
    pub invf: &'a [f32],
    /// kv_a's rows, their normed latents, q_b's raw rows, the index queries
    /// (written by the caller, with `keys`).
    pub kva: &'a wgpu::Buffer,
    pub lat: &'a wgpu::Buffer,
    pub q: &'a wgpu::Buffer,
    pub iq: &'a wgpu::Buffer,
}

/// (sin, cos) of every frequency at each position.
fn turns(invf: &[f32], at: impl Iterator<Item = usize> + Clone) -> Vec<f32> {
    if let Some(t) = crate::hy4::picture_turns(invf, at.clone()) {
        return t;
    }
    at.flat_map(|pos| {
        invf.iter().flat_map(move |&f| {
            let (s, c) = (pos as f64 * f as f64).sin_cos();
            [s as f32, c as f32]
        })
    })
    .collect()
}

/// Encode the rows' caches and the groups they complete; with `out` also
/// their selection and attention into it, `[k][nh·vd]`. False: no kernels,
/// or the caches do not hold the rows before these.
pub(crate) fn encode(c: &Ctx, enc: &mut wgpu::CommandEncoder, e: &Rows<'_>, out: Option<&wgpu::Buffer>) -> bool {
    let Some(pp) = pipes(c) else { return false };
    let (w, k) = (e.w, e.k);
    let wd = e.lora + e.rope;
    let Some([lat, tks, gk]) = ensure(c, e.key, wd, w.id, w.ratio, e.pos + k, e.pos) else { return false };
    let keep = w.group_topk - 1;
    let (g0, g1) = (e.pos / w.ratio, (e.pos + k) / w.ratio);
    // the groups before the last row's own
    let ng = (e.pos + k - 1) / w.ratio;
    let scs = ng.max(1);
    let words = [
        e.lora as u32,
        e.rope as u32,
        w.id as u32,
        w.ih as u32,
        w.ratio as u32,
        e.pos as u32,
        keep as u32,
        scs as u32,
        e.nh as u32,
        e.nope as u32,
        e.vd as u32,
        e.hidden as u32,
        g0 as u32,
        k as u32,
        e.scale.to_bits(),
        e.eps.to_bits(),
    ];
    let init = |v: &[u8], usage| c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hx-u"), contents: v, usage });
    let u = init(bytemuck::cast_slice(&words), wgpu::BufferUsages::UNIFORM);
    let tab = init(bytemuck::cast_slice(&turns(e.invf, e.pos..e.pos + k)), wgpu::BufferUsages::STORAGE);
    let bind = |pipe: &wgpu::ComputePipeline, pairs: &[(u32, &wgpu::Buffer)]| {
        let mut v = vec![wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() }];
        v.extend(pairs.iter().map(|(i, b)| wgpu::BindGroupEntry { binding: *i, resource: b.as_entire_binding() }));
        c.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hy-ix"), layout: &pipe.get_bind_group_layout(0), entries: &v })
    };
    let mut pass = begin_pass(enc);
    let mut run = |pipe: &wgpu::ComputePipeline, pairs: &[(u32, &wgpu::Buffer)], x: usize, y: usize| {
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bind(pipe, pairs), &[]);
        pass.dispatch_workgroups(x as u32, y as u32, 1);
    };
    let s = |name: &'static str, n: usize| kimi::scratch(c, name, n);
    let (kp, hp) = (s("hx-kp", k * w.id * 16), s("hx-hp", k * w.ih * 16));
    run(&pp.put, &[(1, e.lat), (2, e.kva), (3, &tab), (6, &w.tk_norm), (7, &lat), (8, &tks), (34, &kp)], k, 1);
    let pool = |run: &mut dyn FnMut(&wgpu::ComputePipeline, &[(u32, &wgpu::Buffer)], usize, usize)| {
        if g1 > g0 {
            let gtab = init(bytemuck::cast_slice(&turns(e.invf, (g0..g1).map(|g| g * w.ratio))), wgpu::BufferUsages::STORAGE);
            run(&pp.pool, &[(3, &gtab), (9, &w.kv), (10, &w.kg), (11, &w.k_norm), (12, &w.ape), (13, &gk), (32, &tks)], g1 - g0, 1);
        }
    };
    let Some(out) = out else {
        pool(&mut run);
        return true;
    };
    let iqr = s("hx-iqr", k * w.ih * w.id);
    let hwv = s("hx-hwv", k * w.ih);
    let sc = s("hx-sc", k * scs);
    let sel = s("hx-sel", k * (w.dense() + 1));
    let ql = s("hx-ql", k * e.nh * wd);
    let ol = s("hx-ol", k * e.nh * e.lora);
    let heads = k * e.nh;
    run(&pp.iq, &[(3, &tab), (14, e.iq), (16, &iqr), (17, &hwv), (34, &hp)], k, 1);
    run(&pp.qlat, &[(3, &tab), (22, e.q), (24, &ql), (29, &w.wkv)], heads.min(32_768), heads.div_ceil(32_768));
    pool(&mut run);
    run(&pp.score, &[(17, &hwv), (18, &iqr), (19, &gk), (20, &sc)], scs.div_ceil(256), k);
    run(&pp.select, &[(20, &sc), (21, &sel)], k, 1);
    if k <= FEW {
        // a stretch of 256 positions a workgroup: one a head left most of
        // the card without work
        let nc = w.dense().div_ceil(256);
        let (pml, pac) = (s("hx-pml", heads * nc * 2), s("hx-pac", heads * nc * e.lora));
        run(&pp.part, &[(21, &sel), (25, &ql), (26, &lat), (35, &pml), (36, &pac)], heads, nc);
        run(&pp.merge, &[(27, &w.sink), (28, &ol), (35, &pml), (36, &pac)], heads, 1);
    } else {
        run(&pp.attn, &[(21, &sel), (25, &ql), (26, &lat), (27, &w.sink), (28, &ol)], heads.min(32_768), heads.div_ceil(32_768));
    }
    run(&pp.out, &[(29, &w.wkv), (31, &ol), (30, out)], (e.nh * e.vd).div_ceil(256), k);
    true
}

/// The rows whose attention is split over stretches of positions.
const FEW: usize = 8;

/// The rows' token keys and (`past`) head weights over the layer's normed
/// input `x`, in sixteenths: encoded beside the layer's first projections,
/// `encode` adds them up.
pub(crate) fn keys(c: &Ctx, enc: &mut wgpu::CommandEncoder, w: &Weights, hidden: usize, k: usize, x: &wgpu::Buffer, past: bool) -> bool {
    let Some(pp) = pipes(c) else { return false };
    let mut words = [0u32; 16];
    words[11] = hidden as u32;
    let u = kimi::uniform16(c, words);
    let mut pass = begin_pass(enc);
    pass.set_pipeline(&pp.key);
    let layout = pp.key.get_bind_group_layout(0);
    for (m, rows, name) in [(&w.tk, w.id, "hx-kp"), (&w.hw, w.ih, "hx-hp")].into_iter().take(1 + usize::from(past)) {
        let to = kimi::scratch(c, name, k * rows * 16);
        let g = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hx-key"),
            layout: &layout,
            entries: &[(0, &u), (4, x), (5, m), (33, &to)].map(|(i, b)| wgpu::BindGroupEntry { binding: i, resource: b.as_entire_binding() }),
        });
        pass.set_bind_group(0, &g, &[]);
        pass.dispatch_workgroups((rows * 16).div_ceil(256) as u32, k as u32, 1);
    }
    true
}

#[cfg(test)]
mod tests {
    use wgpu::naga;

    #[test]
    fn the_indexers_kernels_validate() {
        let module = naga::front::wgsl::parse_str(super::SRC).expect("the indexer's WGSL must parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .expect("the indexer's WGSL must validate");
    }
}
