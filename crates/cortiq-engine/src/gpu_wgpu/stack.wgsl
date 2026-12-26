// Kernels that the layer stacks on wgpu share (`nemochonk.rs`, `nemochonk/glm_loop.rs`): matrix products over the tiled
// codecs, the choice of positions and of experts, the best token. `frame` puts the constants, the bindings with
// `fn wv(s: u32, i: u32) -> vec4<u32>` and the sums over a workgroup before them.

const FULL: u32 = 0xffffffffu;
const NEG: f32 = -3.0e38;

struct Prm { a: array<vec4<u32>, 32> };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read_write> A: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> S: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> U: array<u32>;

fn ww(s: u32, i: u32) -> u32 { return wv(s, i >> 2u)[i & 3u]; }
fn wf(s: u32, i: u32) -> vec4<f32> { return bitcast<vec4<f32>>(wv(s, i)); }
fn wf1(s: u32, w16: u32, i: u32) -> f32 { return bitcast<f32>(ww(s, w16 * 4u + i)); }
fn af(i: u32) -> f32 { return bitcast<f32>(A[i >> 2u][i & 3u]); }
fn af4(i: u32) -> vec4<f32> { return bitcast<vec4<f32>>(A[i]); }
fn aset4(i: u32, v: vec4<f32>) { A[i] = bitcast<vec4<u32>>(v); }
fn fp(v: u32) -> f32 { return bitcast<f32>(v); }

fn sigm(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn siluf(x: f32) -> f32 { return x * sigm(x); }
fn siluf4(x: vec4<f32>) -> vec4<f32> { return x / (vec4<f32>(1.0) + exp(-x)); }
fn softplusf(x: f32) -> f32 { return select(x, log(1.0 + exp(x)), x <= 20.0); }

var<workgroup> ws: array<f32, 512>;
var<workgroup> wvec: array<f32, 512>;
var<workgroup> ws4: array<vec4<f32>, 256>;
var<workgroup> wi: array<u32, 512>;
var<workgroup> sk_s: array<vec4<f32>, 64>;
var<workgroup> sq_s: array<vec4<f32>, 64>;
var<workgroup> sv_s: array<f32, 256>;
var<workgroup> sg_s: array<f32, 256>;
var<workgroup> ssc: array<f32, 8>;
var<workgroup> x_sh: array<vec4<f32>, 1024>;

// `bsum`, `bisum`, and `warp_sum` are emitted by `nemochonk.rs` `source(...)`
// using hardware `subgroupAdd` when `Features::SUBGROUP` (32-wide) is available,
// or workgroup tree reductions otherwise.

fn wf16(s: u32, bo: u32) -> f32 {
    let w = ww(s, bo >> 2u);
    let u = select(w & 0xFFFFu, w >> 16u, (bo & 2u) != 0u);
    return unpack2x16float(u).x;
}

fn wf16_vec2(s: u32, bo: u32) -> vec2<f32> {
    if ((bo & 2u) == 0u) {
        return unpack2x16float(ww(s, bo >> 2u));
    }
    let w0 = ww(s, bo >> 2u);
    let w1 = ww(s, (bo >> 2u) + 1u);
    return unpack2x16float((w0 >> 16u) | ((w1 & 0xFFFFu) << 16u));
}

fn i8x4(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(bitcast<i32>(w << 24u) >> 24),
        f32(bitcast<i32>(w << 16u) >> 24),
        f32(bitcast<i32>(w << 8u) >> 24),
        f32(bitcast<i32>(w) >> 24),
    );
}

fn d8(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
    let z = vec4<f32>(8.0);
    let va = vec4<f32>(f32(w & 0xFu), f32((w >> 4u) & 0xFu), f32((w >> 8u) & 0xFu), f32((w >> 12u) & 0xFu)) - z;
    let vb = vec4<f32>(f32((w >> 16u) & 0xFu), f32((w >> 20u) & 0xFu), f32((w >> 24u) & 0xFu), f32((w >> 28u) & 0xFu)) - z;
    return dot(va, a) + dot(vb, b);
}
fn d16_vals(w: u32, a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> f32 {
    let z = vec4<f32>(1.5);
    let q0 = vec4<f32>(f32(w & 3u), f32((w >> 2u) & 3u), f32((w >> 4u) & 3u), f32((w >> 6u) & 3u)) - z;
    let q1 = vec4<f32>(f32((w >> 8u) & 3u), f32((w >> 10u) & 3u), f32((w >> 12u) & 3u), f32((w >> 14u) & 3u)) - z;
    let q2 = vec4<f32>(f32((w >> 16u) & 3u), f32((w >> 18u) & 3u), f32((w >> 20u) & 3u), f32((w >> 22u) & 3u)) - z;
    let q3 = vec4<f32>(f32((w >> 24u) & 3u), f32((w >> 26u) & 3u), f32((w >> 28u) & 3u), f32((w >> 30u) & 3u)) - z;
    return dot(q0, a) + dot(q1, b) + dot(q2, c) + dot(q3, d);
}
fn d16(w: u32, x4: u32) -> f32 {
    return d16_vals(w, af4(x4), af4(x4 + 1u), af4(x4 + 2u), af4(x4 + 3u));
}
fn d16_sh(w: u32, x4: u32) -> f32 {
    return d16_vals(w, x_sh[x4], x_sh[x4 + 1u], x_sh[x4 + 2u], x_sh[x4 + 3u]);
}

// 16-byte word count of an aligned matrix (`rows x cols`) in `kind` (0=q4tp, 1=q2tp, 2=f32, 3=q8_2f).
fn mat_words16(kind: u32, rows: u32, cols: u32) -> u32 {
    var b = 0u;
    if (kind == 2u) {
        b = rows * cols * 4u;
    } else if (kind == 3u) {
        b = rows * cols + rows * 2u + cols * 2u;
    } else {
        let gpr = cols >> 5u;
        let qbytes = select(16u, 8u, kind == 1u);
        b = rows * gpr * qbytes + rows * 4u + rows * ((gpr * 5u + 7u) >> 3u);
    }
    return (b + 15u) >> 4u;
}

fn rdot(s: u32, b16: u32, rows: u32, cols: u32, kind: u32, row: u32, lane: u32, x4: u32) -> f32 {
    var a = 0.0;
    if (kind == 2u) {
        let n4 = cols >> 2u;
        let w = b16 + row * n4;
        for (var i = lane; i < n4; i += 32u) { a += dot(wf(s, w + i), af4(x4 + i)); }
        return a;
    }
    if (kind == 3u) {
        let n16 = cols >> 4u;
        let w0 = b16 + row * n16;
        let base_b = b16 * 16u;
        let rs = wf16(s, base_b + rows * cols + row * 2u);
        let cs_b = base_b + rows * cols + rows * 2u;
        for (var i = lane; i < n16; i += 32u) {
            let v = wv(s, w0 + i);
            let x0 = af4(x4 + i * 4u);
            let x1 = af4(x4 + i * 4u + 1u);
            let x2 = af4(x4 + i * 4u + 2u);
            let x3 = af4(x4 + i * 4u + 3u);
            let cb = cs_b + i * 32u;
            let c0 = vec4<f32>(wf16_vec2(s, cb), wf16_vec2(s, cb + 4u));
            let c1 = vec4<f32>(wf16_vec2(s, cb + 8u), wf16_vec2(s, cb + 12u));
            let c2 = vec4<f32>(wf16_vec2(s, cb + 16u), wf16_vec2(s, cb + 20u));
            let c3 = vec4<f32>(wf16_vec2(s, cb + 24u), wf16_vec2(s, cb + 28u));
            a += dot(i8x4(v.x) * c0, x0) + dot(i8x4(v.y) * c1, x1)
               + dot(i8x4(v.z) * c2, x2) + dot(i8x4(v.w) * c3, x3);
        }
        return a * rs;
    }
    let gpr = cols >> 5u;
    let body = b16 * 4u + rows * gpr * select(4u, 2u, kind == 1u);
    let pr = unpack2x16float(ww(s, body + row));
    let cb = (body + rows) * 4u + row * ((gpr * 5u + 7u) >> 3u);
    for (var g = lane; g < gpr; g += 32u) {
        let bit = (cb & 3u) * 8u + g * 5u;
        let cw = (cb >> 2u) + (bit >> 5u);
        let sh = bit & 31u;
        var c = ww(s, cw) >> sh;
        if (sh > 27u) { c = c | (ww(s, cw + 1u) << (32u - sh)); }
        c = c & 31u;
        let x = x4 + g * 8u;
        if (kind == 0u) {
            let v = wv(s, b16 + row * gpr + g);
            a += exp2(pr.x + f32(c) * pr.y)
               * (d8(v.x, af4(x), af4(x + 1u)) + d8(v.y, af4(x + 2u), af4(x + 3u))
                + d8(v.z, af4(x + 4u), af4(x + 5u)) + d8(v.w, af4(x + 6u), af4(x + 7u)));
        } else if (c != 0u) {
            let w = b16 * 4u + (row * gpr + g) * 2u;
            a += exp2(pr.x + f32(c - 1u) * pr.y) * (d16(ww(s, w), x) + d16(ww(s, w + 1u), x + 4u));
        }
    }
    return a;
}

fn rdot4(s: u32, b16: u32, rows: u32, cols: u32, kind: u32, row: u32, lane: u32,
         x0: u32, x1: u32, x2: u32, x3: u32, nr_live: u32) -> vec4<f32> {
    var acc = vec4<f32>(0.0);
    if (kind == 2u) {
        let n4 = cols >> 2u;
        let w = b16 + row * n4;
        for (var i = lane; i < n4; i += 32u) {
            let wt = wf(s, w + i);
            acc.x += dot(wt, af4(x0 + i));
            if (nr_live > 1u) { acc.y += dot(wt, af4(x1 + i)); }
            if (nr_live > 2u) { acc.z += dot(wt, af4(x2 + i)); }
            if (nr_live > 3u) { acc.w += dot(wt, af4(x3 + i)); }
        }
        return acc;
    }
    if (kind == 3u) {
        let n16 = cols >> 4u;
        let w0 = b16 + row * n16;
        let base_b = b16 * 16u;
        let rs = wf16(s, base_b + rows * cols + row * 2u);
        let cs_b = base_b + rows * cols + rows * 2u;
        for (var i = lane; i < n16; i += 32u) {
            let v = wv(s, w0 + i);
            let cb = cs_b + i * 32u;
            let c0 = vec4<f32>(wf16_vec2(s, cb), wf16_vec2(s, cb + 4u));
            let c1 = vec4<f32>(wf16_vec2(s, cb + 8u), wf16_vec2(s, cb + 12u));
            let c2 = vec4<f32>(wf16_vec2(s, cb + 16u), wf16_vec2(s, cb + 20u));
            let c3 = vec4<f32>(wf16_vec2(s, cb + 24u), wf16_vec2(s, cb + 28u));
            let q0 = i8x4(v.x) * c0;
            let q1 = i8x4(v.y) * c1;
            let q2 = i8x4(v.z) * c2;
            let q3 = i8x4(v.w) * c3;
            let o = i * 4u;
            acc.x += dot(q0, af4(x0 + o)) + dot(q1, af4(x0 + o + 1u)) + dot(q2, af4(x0 + o + 2u)) + dot(q3, af4(x0 + o + 3u));
            if (nr_live > 1u) { acc.y += dot(q0, af4(x1 + o)) + dot(q1, af4(x1 + o + 1u)) + dot(q2, af4(x1 + o + 2u)) + dot(q3, af4(x1 + o + 3u)); }
            if (nr_live > 2u) { acc.z += dot(q0, af4(x2 + o)) + dot(q1, af4(x2 + o + 1u)) + dot(q2, af4(x2 + o + 2u)) + dot(q3, af4(x2 + o + 3u)); }
            if (nr_live > 3u) { acc.w += dot(q0, af4(x3 + o)) + dot(q1, af4(x3 + o + 1u)) + dot(q2, af4(x3 + o + 2u)) + dot(q3, af4(x3 + o + 3u)); }
        }
        return acc * rs;
    }
    let gpr = cols >> 5u;
    let body = b16 * 4u + rows * gpr * select(4u, 2u, kind == 1u);
    let pr = unpack2x16float(ww(s, body + row));
    let cb = (body + rows) * 4u + row * ((gpr * 5u + 7u) >> 3u);
    for (var g = lane; g < gpr; g += 32u) {
        let bit = (cb & 3u) * 8u + g * 5u;
        let cw = (cb >> 2u) + (bit >> 5u);
        let sh = bit & 31u;
        var c = ww(s, cw) >> sh;
        if (sh > 27u) { c = c | (ww(s, cw + 1u) << (32u - sh)); }
        c = c & 31u;
        let g8 = g * 8u;
        if (kind == 0u) {
            let v = wv(s, b16 + row * gpr + g);
            let sc = exp2(pr.x + f32(c) * pr.y);
            acc.x += sc * (d8(v.x, af4(x0 + g8), af4(x0 + g8 + 1u)) + d8(v.y, af4(x0 + g8 + 2u), af4(x0 + g8 + 3u))
                         + d8(v.z, af4(x0 + g8 + 4u), af4(x0 + g8 + 5u)) + d8(v.w, af4(x0 + g8 + 6u), af4(x0 + g8 + 7u)));
            if (nr_live > 1u) {
                acc.y += sc * (d8(v.x, af4(x1 + g8), af4(x1 + g8 + 1u)) + d8(v.y, af4(x1 + g8 + 2u), af4(x1 + g8 + 3u))
                             + d8(v.z, af4(x1 + g8 + 4u), af4(x1 + g8 + 5u)) + d8(v.w, af4(x1 + g8 + 6u), af4(x1 + g8 + 7u)));
            }
            if (nr_live > 2u) {
                acc.z += sc * (d8(v.x, af4(x2 + g8), af4(x2 + g8 + 1u)) + d8(v.y, af4(x2 + g8 + 2u), af4(x2 + g8 + 3u))
                             + d8(v.z, af4(x2 + g8 + 4u), af4(x2 + g8 + 5u)) + d8(v.w, af4(x2 + g8 + 6u), af4(x2 + g8 + 7u)));
            }
            if (nr_live > 3u) {
                acc.w += sc * (d8(v.x, af4(x3 + g8), af4(x3 + g8 + 1u)) + d8(v.y, af4(x3 + g8 + 2u), af4(x3 + g8 + 3u))
                             + d8(v.z, af4(x3 + g8 + 4u), af4(x3 + g8 + 5u)) + d8(v.w, af4(x3 + g8 + 6u), af4(x3 + g8 + 7u)));
            }
        } else if (c != 0u) {
            let w = b16 * 4u + (row * gpr + g) * 2u;
            let w0 = ww(s, w);
            let w1 = ww(s, w + 1u);
            let sc = exp2(pr.x + f32(c - 1u) * pr.y);
            acc.x += sc * (d16(w0, x0 + g8) + d16(w1, x0 + g8 + 4u));
            if (nr_live > 1u) { acc.y += sc * (d16(w0, x1 + g8) + d16(w1, x1 + g8 + 4u)); }
            if (nr_live > 2u) { acc.z += sc * (d16(w0, x2 + g8) + d16(w1, x2 + g8 + 4u)); }
            if (nr_live > 3u) { acc.w += sc * (d16(w0, x3 + g8) + d16(w1, x3 + g8 + 4u)); }
        }
    }
    return acc;
}

fn rows4(i0: u32) -> vec4<f32> {
    var t = vec4<f32>(0.0);
    for (var i = i0; i < i0 + 32u; i++) { t += vec4<f32>(ws[i], ws[i + 32u], ws[i + 64u], ws[i + 96u]); }
    return t;
}

fn rows4_v4(i0: u32, r_idx: u32) -> vec4<f32> {
    var t = vec4<f32>(0.0);
    for (var i = i0; i < i0 + 32u; i++) {
        t += vec4<f32>(ws4[i][r_idx], ws4[i + 32u][r_idx], ws4[i + 64u][r_idx], ws4[i + 96u][r_idx]);
    }
    return t;
}

fn preload_x(s: u32, b16: u32, rows: u32, cols: u32, kind: u32, x4: u32, lid: u32) {
    let n4 = cols >> 2u;
    if (kind == 3u) {
        let cs_b = b16 * 16u + rows * cols + rows * 2u;
        for (var i = lid; i < n4; i += 256u) {
            let cb = cs_b + i * 8u;
            let cs = vec4<f32>(wf16_vec2(s, cb), wf16_vec2(s, cb + 4u));
            x_sh[i] = af4(x4 + i) * cs;
        }
    } else {
        for (var i = lid; i < n4; i += 256u) {
            x_sh[i] = af4(x4 + i);
        }
    }
}

fn rdot_sh(s: u32, b16: u32, rows: u32, cols: u32, kind: u32, row: u32, lane: u32) -> f32 {
    var a = 0.0;
    if (kind == 2u) {
        let n4 = cols >> 2u;
        let w = b16 + row * n4;
        for (var i = lane; i < n4; i += 32u) { a += dot(wf(s, w + i), x_sh[i]); }
        return a;
    }
    if (kind == 3u) {
        let n16 = cols >> 4u;
        let w0 = b16 + row * n16;
        let rs = wf16(s, b16 * 16u + rows * cols + row * 2u);
        for (var i = lane; i < n16; i += 32u) {
            let v = wv(s, w0 + i);
            let o = i * 4u;
            a += dot(i8x4(v.x), x_sh[o]) + dot(i8x4(v.y), x_sh[o + 1u])
               + dot(i8x4(v.z), x_sh[o + 2u]) + dot(i8x4(v.w), x_sh[o + 3u]);
        }
        return a * rs;
    }
    let gpr = cols >> 5u;
    let body = b16 * 4u + rows * gpr * select(4u, 2u, kind == 1u);
    let pr = unpack2x16float(ww(s, body + row));
    let cb = (body + rows) * 4u + row * ((gpr * 5u + 7u) >> 3u);
    for (var g = lane; g < gpr; g += 32u) {
        let bit = (cb & 3u) * 8u + g * 5u;
        let cw = (cb >> 2u) + (bit >> 5u);
        let sh = bit & 31u;
        var c = ww(s, cw) >> sh;
        if (sh > 27u) { c = c | (ww(s, cw + 1u) << (32u - sh)); }
        c = c & 31u;
        let x = g * 8u;
        if (kind == 0u) {
            let v = wv(s, b16 + row * gpr + g);
            a += exp2(pr.x + f32(c) * pr.y)
               * (d8(v.x, x_sh[x], x_sh[x + 1u]) + d8(v.y, x_sh[x + 2u], x_sh[x + 3u])
                + d8(v.z, x_sh[x + 4u], x_sh[x + 5u]) + d8(v.w, x_sh[x + 6u], x_sh[x + 7u]));
        } else if (c != 0u) {
            let w = b16 * 4u + (row * gpr + g) * 2u;
            a += exp2(pr.x + f32(c - 1u) * pr.y) * (d16_sh(ww(s, w), x) + d16_sh(ww(s, w + 1u), x + 4u));
        }
    }
    return a;
}

// Multi-job matvec (`P.a[0] = (njobs, n, scale_bits, 0)`).
@compute @workgroup_size(256)
fn mv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    var j = 1u;
    var w0 = 0u;
    loop {
        if (wid.x < P.a[j + 1u].w || j + 3u > 3u * P.a[0].x) { break; }
        w0 = P.a[j + 1u].w;
        j += 3u;
    }
    let j0 = P.a[j];
    let j1 = P.a[j + 1u];
    let j2 = P.a[j + 2u];
    let lane = lid & 31u;
    let warp = lid >> 5u;
    let lr = (wid.x - w0) * 8u + warp;
    let x4 = (j2.x + wid.y * j2.y) >> 2u;
    let use_sh = j0.z <= 4096u;
    if (use_sh) {
        preload_x(j0.x, j0.y, j1.x, j0.z, j0.w, x4, lid);
        workgroupBarrier();
    }
    var a = 0.0;
    if (lr < j1.z) {
        if (use_sh) {
            a = rdot_sh(j0.x, j0.y, j1.x, j0.z, j0.w, j1.y + lr, lane);
        } else {
            a = rdot(j0.x, j0.y, j1.x, j0.z, j0.w, j1.y + lr, lane, x4);
        }
    }
    let rsum = warp_sum(lid, a);
    if (lane == 0u) { ws[warp] = rsum; }
    workgroupBarrier();
    let r4 = (wid.x - w0) * 8u + lid * 4u;
    if (lid < 2u && r4 < j1.z) {
        let sc = fp(P.a[0].z);
        let b = lid * 4u;
        let t = vec4<f32>(ws[b], ws[b + 1u], ws[b + 2u], ws[b + 3u]) * sc;
        aset4((j2.z + wid.y * j2.w + r4) >> 2u, t);
    }
}

// 4-row batched multi-job matvec for prefill (`wid.y` handles up to 4 rows).
@compute @workgroup_size(256)
fn mv4(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    var j = 1u;
    var w0 = 0u;
    loop {
        if (wid.x < P.a[j + 1u].w || j + 3u > 3u * P.a[0].x) { break; }
        w0 = P.a[j + 1u].w;
        j += 3u;
    }
    let j0 = P.a[j];
    let j1 = P.a[j + 1u];
    let j2 = P.a[j + 2u];
    let lane = lid & 31u;
    let lr = (wid.x - w0) * 8u + (lid >> 5u);
    let rbase = wid.y * 4u;
    let nr_live = min(4u, P.a[0].y - rbase);
    var a = vec4<f32>(0.0);
    if (lr < j1.z) {
        let x0 = (j2.x + rbase * j2.y) >> 2u;
        let x1 = (j2.x + (rbase + min(1u, nr_live - 1u)) * j2.y) >> 2u;
        let x2 = (j2.x + (rbase + min(2u, nr_live - 1u)) * j2.y) >> 2u;
        let x3 = (j2.x + (rbase + min(3u, nr_live - 1u)) * j2.y) >> 2u;
        a = rdot4(j0.x, j0.y, j1.x, j0.z, j0.w, j1.y + lr, lane, x0, x1, x2, x3, nr_live);
    }
    ws4[lid] = a;
    workgroupBarrier();
    let r4 = (wid.x - w0) * 8u + lid * 4u;
    if (lid < 2u && r4 < j1.z) {
        let sc = fp(P.a[0].z);
        for (var rr = 0u; rr < nr_live; rr++) {
            let t = rows4_v4(lid * 128u, rr) * sc;
            aset4((j2.z + (rbase + rr) * j2.w + r4) >> 2u, t);
        }
    }
}

// P.a[0] = (dst_f4, src_f4, total_vec4, 0)
@compute @workgroup_size(256)
fn copy_rows(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < P.a[0].z) { A[P.a[0].x + g.x] = A[P.a[0].y + g.x]; }
}

// The index of a row's largest value and its softmax share, in two steps: 4096 values a workgroup, then those (256 at most).
// P.a[0] = (row_f4, tmp_u, vec4s of the row, out_u), P.a[1].x = workgroups of the first step. Three words of tmp each: the best
// index, its value, the sum of exp(value - that value).
@compute @workgroup_size(256)
fn arg_part(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    var bv = -3e38;
    var bi = FULL;
    let end = min((wid.x + 1u) * 1024u, P.a[0].z);
    for (var i = wid.x * 1024u + lid; i < end; i += 256u) {
        let v = af4(P.a[0].x + i);
        for (var k = 0u; k < 4u; k++) {
            if (v[k] > bv) {
                bv = v[k];
                bi = i * 4u + k;
            }
        }
    }
    let e = best_of(lid, 0u, bv, bi);
    let top = af(P.a[0].x * 4u + min(e, P.a[0].z * 4u - 1u));
    var sum = 0.0;
    for (var i = wid.x * 1024u + lid; i < end; i += 256u) {
        sum += dot(exp(af4(P.a[0].x + i) - top), vec4<f32>(1.0));
    }
    sum = bsum(lid, sum);
    if (lid == 0u) {
        let at = P.a[0].y + wid.x * 3u;
        U[at] = e;
        U[at + 1u] = bitcast<u32>(top);
        U[at + 2u] = bitcast<u32>(sum);
    }
}

@compute @workgroup_size(256)
fn arg_all(@builtin(local_invocation_index) lid: u32) {
    var bv = -3e38;
    var bi = FULL;
    let here = lid < P.a[1].x;
    let at = P.a[0].y + lid * 3u;
    if (here) {
        bi = U[at];
        bv = fp(U[at + 1u]);
    }
    let e = best_of(lid, 0u, bv, bi);
    let top = af(P.a[0].x * 4u + min(e, P.a[0].z * 4u - 1u));
    var sum = 0.0;
    if (here) { sum = fp(U[at + 2u]) * exp(bv - top); }
    sum = bsum(lid, sum);
    if (lid == 0u) {
        U[P.a[0].w] = e;
        U[P.a[0].w + 1u] = bitcast<u32>(1.0 / max(sum, 1.0));
    }
}

var<workgroup> npos_w: u32;
fn dsa_order_key(u: u32) -> u32 {
    return select(u | 0x80000000u, ~u, (u & 0x80000000u) != 0u);
}

// Top-k selection per token via order-keyed u32 bisection (ties go to lower `p`).
// P.a[0] = (scores_u, sel_pos_u, sel_cnt_u, pos0), P.a[1] = (n, cap, rows, told). Grid (n, 1), block 256.
// With `told` a row's own position is the second of its two words from `rows` on in `U`, else it is pos0 + the row.
@compute @workgroup_size(256)
fn dsa_isel(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[1].x) { return; }
    var npos = P.a[0].w + t + 1u;
    if (P.a[1].w != 0u) {
        if (lid == 0u) { npos_w = U[P.a[1].z + 2u * t + 1u] + 1u; }
        npos = workgroupUniformLoad(&npos_w);
    }
    if (npos <= ITOPK) {
        if (lid == 0u) { U[P.a[0].z + t] = 0u; }
        return;
    }
    let sc = P.a[0].x + t * P.a[1].y;
    let out = P.a[0].y + t * ITOPK;
    var lo = 0u;
    var hi = 0xffffffffu;
    loop {
        if (lo >= hi) { break; }
        let mid = lo + ((hi - lo) >> 1u) + 1u;
        var c = 0u;
        for (var p = lid; p < npos; p += 256u) {
            if (dsa_order_key(U[sc + p]) >= mid) { c += 1u; }
        }
        let tot = bisum(lid, c);
        if (tot >= ITOPK) { lo = mid; } else { hi = mid - 1u; }
    }
    let thresh = lo;
    var g = 0u;
    for (var p = lid; p < npos; p += 256u) {
        if (dsa_order_key(U[sc + p]) > thresh) { g += 1u; }
    }
    let need_eq = ITOPK - bisum(lid, g);

    let per = (npos + 255u) / 256u;
    let a = lid * per;
    let b = min(npos, a + per);
    var gt = 0u;
    var eq = 0u;
    for (var p = a; p < b; p++) {
        let k = dsa_order_key(U[sc + p]);
        if (k > thresh) { gt += 1u; }
        else if (k == thresh) { eq += 1u; }
    }
    wi[lid] = eq;
    workgroupBarrier();
    for (var o = 1u; o < 256u; o <<= 1u) {
        let v = select(0u, wi[lid - o], lid >= o);
        workgroupBarrier();
        wi[lid] += v;
        workgroupBarrier();
    }
    let eq_before = wi[lid] - eq;
    workgroupBarrier();
    let mine = gt + min(eq, need_eq - min(need_eq, eq_before));
    wi[lid] = mine;
    workgroupBarrier();
    for (var o = 1u; o < 256u; o <<= 1u) {
        let v = select(0u, wi[lid - o], lid >= o);
        workgroupBarrier();
        wi[lid] += v;
        workgroupBarrier();
    }
    var at = wi[lid] - mine;
    var eq_seen = eq_before;
    for (var p = a; p < b; p++) {
        let k = dsa_order_key(U[sc + p]);
        var take = k > thresh;
        if (!take && k == thresh) {
            take = eq_seen < need_eq;
            eq_seen += 1u;
        }
        if (take && at < ITOPK) {
            U[out + at] = p;
            at += 1u;
        }
    }
    if (lid == 0u) { U[P.a[0].z + t] = ITOPK; }
}

// Sigmoid router + bias + top-k + normalize * rscale.
// P.a[0] = (lg_f, bias_seg, bias_w16, pidx_u), P.a[1] = (pwt_u, n, rscale_bits, bias_in_score).
// Grid (n, 1), block 256. Supports NE <= 512 in `wvec`/`ws`! (Reuses `sv_s` & `wi` for tree reduction.)
@compute @workgroup_size(256)
fn moe_topk(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[1].y) { return; }
    let bis = P.a[1].w != 0u;
    let lg_base = P.a[0].x + t * NE_S;
    for (var e = lid; e < NE; e += 256u) {
        let l = af(lg_base + e);
        let b = wf1(P.a[0].y, P.a[0].z, e);
        let s = sigm(l);
        ws[e] = s;
        wvec[e] = select(l + b, s + b, bis);
    }
    workgroupBarrier();//groups

    var chosen: array<u32, 16>;
    var cw: array<f32, 16>;
    var wsum = 0.0;
    for (var p = 0u; p < TOPK; p++) {
        var bv = -1e38;
        var bi = 0xffffffffu;
        for (var e = lid; e < NE; e += 256u) {
            let v = wvec[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        let best_e = best_of(lid, p, bv, bi);
        if (lid == 0u) {
            chosen[p] = best_e;
            let s = ws[best_e];
            cw[p] = s;
            wsum += s;
        }
        if ((best_e & 255u) == lid) { wvec[best_e] = -1e38; }
    }
    if (lid == 0u) {
        let inv = (1.0 / max(wsum, 1e-20)) * fp(P.a[1].z);
        for (var p = 0u; p < TOPK; p++) {
            let idx = t * TOPK + p;
            U[P.a[0].w + idx] = chosen[p];
            U[P.a[1].x + idx] = bitcast<u32>(cw[p] * inv);
        }
    }
}
