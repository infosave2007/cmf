// Mistral 5 / NemoChonk (`mistral_large5`) compute kernels on wgpu (Vulkan / DX12 / Metal).
// Constants prepended by `nemochonk.rs`:
// H, HF, NR, NH, KVH, HD, NI, ID, ITOPK, QKH, VH, QK_HD, V_HD, GNH, CONVK, LAT, INTER, NE, TOPK
// plus binding definitions providing `fn wv(s: u32, i: u32) -> vec4<u32>`.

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

// Replicate [n, H] emb_f4 -> [n, NR, H] streams_f4. P.a[0] = (emb_f4, streams_f4, n, 0).
@compute @workgroup_size(256)
fn wide_init(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = g.x;
    let tot = P.a[0].z * NR * HF;
    if (idx >= tot) { return; }
    let d4 = idx % HF;
    let t = idx / (NR * HF);
    aset4(P.a[0].y + idx, af4(P.a[0].x + t * HF + d4));
}

// Wide read across NR streams + RMSNorm.
// P.a[0] = (streams_f4, out_f4, rl_seg, rl_w16), P.a[1] = (nw_seg, nw_w16, n, eps_bits).
// `P.a[2].x`: row index override when `P.a[1].z == 1u` (for final readout on last prompt token).
@compute @workgroup_size(256)
fn wide_read_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[1].z) { return; }
    let src_t = t + P.a[2].x;
    if (lid < NR) { ssc[lid] = sigm(wf1(P.a[0].z, P.a[0].w, lid)); }
    workgroupBarrier();
    let base = P.a[0].x + src_t * NR * HF;
    let obase = P.a[0].y + t * HF;
    var ss = 0.0;
    for (var i = lid; i < HF; i += 256u) {
        var acc = vec4<f32>(0.0);
        for (var s = 0u; s < NR; s++) { acc += ssc[s] * af4(base + s * HF + i); }
        aset4(obase + i, acc);
        ss += dot(acc, acc);
    }
    let tot = bsum(lid, ss);
    let inv = inverseSqrt(tot / f32(H) + fp(P.a[1].w));
    for (var i = lid; i < HF; i += 256u) {
        let nw = wf(P.a[1].x, P.a[1].y + i);
        aset4(obase + i, af4(obase + i) * inv * nw);
    }
}

// Dual wide read across NR streams + RMSNorm. Grid (n, 2), block 256.
// P.a[0] = (streams_f4, out0_f4, rl0_seg, rl0_w16)
// P.a[1] = (nw0_seg, nw0_w16, out1_f4, rl1_seg)
// P.a[2] = (rl1_w16, nw1_seg, nw1_w16, n)
// P.a[3].x = eps_bits
@compute @workgroup_size(256)
fn wide_read_norm2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[2].w) { return; }
    let w1 = wid.y != 0u;
    let out_f4 = select(P.a[0].y, P.a[1].z, w1);
    let rl_seg = select(P.a[0].z, P.a[1].w, w1);
    let rl_w16 = select(P.a[0].w, P.a[2].x, w1);
    let nw_seg = select(P.a[1].x, P.a[2].y, w1);
    let nw_w16 = select(P.a[1].y, P.a[2].z, w1);
    if (lid < NR) { ssc[lid] = sigm(wf1(rl_seg, rl_w16, lid)); }
    workgroupBarrier();
    let base = P.a[0].x + t * NR * HF;
    let obase = out_f4 + t * HF;
    var ss = 0.0;
    for (var i = lid; i < HF; i += 256u) {
        var acc = vec4<f32>(0.0);
        for (var s = 0u; s < NR; s++) { acc += ssc[s] * af4(base + s * HF + i); }
        aset4(obase + i, acc);
        ss += dot(acc, acc);
    }
    let tot = bsum(lid, ss);
    let inv = inverseSqrt(tot / f32(H) + fp(P.a[3].x));
    for (var i = lid; i < HF; i += 256u) {
        let nw = wf(nw_seg, nw_w16 + i);
        aset4(obase + i, af4(obase + i) * inv * nw);
    }
}

// P.a[0] = (streams_f4, upd_f4, wr_seg, wr_w16), P.a[1] = (ret_seg, ret_w16, n, max_forget_bits).
@compute @workgroup_size(256)
fn wide_write(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = g.x;
    let tot = P.a[1].z * NR * HF;
    if (idx >= tot) { return; }
    let d4 = idx % HF;
    let sd = idx / HF;
    let s = sd % NR;
    let t = sd / NR;
    let ww_v = 2.0 * sigm(wf1(P.a[0].z, P.a[0].w, s));
    let ret = 1.0 - fp(P.a[1].w) * sigm(-wf1(P.a[1].x, P.a[1].y, s));
    let p = P.a[0].x + idx;
    aset4(p, af4(p) * ret + af4(P.a[0].y + t * HF + d4) * ww_v);
}

// P.a[0] = (src_f4, dst_f4, total_vec4, clamp_bits)
@compute @workgroup_size(256)
fn clamped_relu2(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.a[0].z) { return; }
    let cs = fp(P.a[0].w);
    let x = af4(P.a[0].x + i);
    let c = cs * tanh(x / cs);
    let z = vec4<f32>(0.0);
    aset4(P.a[0].y + i, select(z, c * c, c > z));
}

// P.a[0] = (dst_f4, src_f4, total_vec4, 0)
@compute @workgroup_size(256)
fn add_vec(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.a[0].z) { return; }
    aset4(P.a[0].x + i, af4(P.a[0].x + i) + af4(P.a[0].y + i));
}

// P.a[0] = (dst_f4, src_f4, total_vec4, 0)
@compute @workgroup_size(256)
fn copy_rows(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < P.a[0].z) { A[P.a[0].x + g.x] = A[P.a[0].y + g.x]; }
}

// Rows of x, RMS-normalized, times a vector. Grid (n, 1, 1).
// P.a[0] = (x_f4, out_f4, nw_seg, nw_w16), P.a[1] = (a_f4, b_f4, n, eps_bits), P.a[2].x = vec4s from a row of out to the next.
// With `a` (and `b`), not FULL: x takes them in first.
@compute @workgroup_size(256)
fn rms_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[1].z) { return; }
    let base = P.a[0].x + t * HF;
    let obase = P.a[0].y + t * P.a[2].x;
    let add_a = P.a[1].x != FULL;
    let add_b = P.a[1].y != FULL;
    var ss = 0.0;
    for (var i = lid; i < HF; i += 256u) {
        var v = af4(base + i);
        if (add_a) {
            v += af4(P.a[1].x + t * HF + i);
            if (add_b) { v += af4(P.a[1].y + t * HF + i); }
            aset4(base + i, v);
        }
        aset4(obase + i, v);
        ss += dot(v, v);
    }
    let inv = inverseSqrt(bsum(lid, ss) / f32(H) + fp(P.a[1].w));
    for (var i = lid; i < HF; i += 256u) {
        aset4(obase + i, af4(obase + i) * inv * wf(P.a[0].z, P.a[0].w + i));
    }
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

// Depthwise causal conv1d + SiLU updating persistent ring in `S` (vec4-vectorized along channels).
// P.a[0] = (xin_f4, xout_f4, cw_seg, cw_w16), P.a[1] = (ring_w16, n, dim4, 0).
@compute @workgroup_size(256)
fn gdp_conv_silu(@builtin(global_invocation_id) g: vec3<u32>) {
    let c4 = g.x;
    let dim4 = P.a[1].z;
    if (c4 >= dim4) { return; }
    let hist = CONVK - 1u;
    var r: array<vec4<f32>, 7>;
    var w: array<vec4<f32>, 8>;
    let rbase = P.a[1].x + c4 * hist;
    for (var j = 0u; j < hist; j++) { r[j] = bitcast<vec4<f32>>(S[rbase + j]); }
    for (var j = 0u; j < CONVK; j++) {
        let c = c4 * 4u;
        w[j] = vec4<f32>(
            wf1(P.a[0].z, P.a[0].w, c * CONVK + j),
            wf1(P.a[0].z, P.a[0].w, (c + 1u) * CONVK + j),
            wf1(P.a[0].z, P.a[0].w, (c + 2u) * CONVK + j),
            wf1(P.a[0].z, P.a[0].w, (c + 3u) * CONVK + j),
        );
    }
    let n = P.a[1].y;
    for (var t = 0u; t < n; t++) {
        let xv = af4(P.a[0].x + t * dim4 + c4);
        var acc = xv * w[hist];
        for (var j = 0u; j < hist; j++) { acc += r[j] * w[j]; }
        for (var j = 0u; j + 1u < hist; j++) { r[j] = r[j + 1u]; }
        if (hist > 0u) { r[hist - 1u] = xv; }
        aset4(P.a[0].y + t * dim4 + c4, siluf4(acc));
    }
    for (var j = 0u; j < hist; j++) { S[rbase + j] = bitcast<vec4<u32>>(r[j]); }
}

// Fused Q/K/V depthwise causal conv1d + SiLU into one launch per GDP layer.
// P.a[0] = (qin_f4, qout_f4, qw_seg, qw_w16)
// P.a[1] = (qr_w16, qd4, kin_f4, kout_f4)
// P.a[2] = (kw_seg, kw_w16, kr_w16, kd4)
// P.a[3] = (vin_f4, vout_f4, vw_seg, vw_w16)
// P.a[4] = (vr_w16, vd4, n, 0)
@compute @workgroup_size(256)
fn gdp_conv_silu_qkv(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = g.x;
    let qd4 = P.a[1].y;
    let kd4 = P.a[2].w;
    let vd4 = P.a[4].y;
    if (idx >= qd4 + kd4 + vd4) { return; }
    var c4 = idx;
    var dim4 = qd4;
    var xin_b = P.a[0].x;
    var xout_b = P.a[0].y;
    var w_seg = P.a[0].z;
    var w_w16 = P.a[0].w;
    var ring_b = P.a[1].x;
    if (idx >= qd4 + kd4) {
        c4 = idx - qd4 - kd4;
        dim4 = vd4;
        xin_b = P.a[3].x;
        xout_b = P.a[3].y;
        w_seg = P.a[3].z;
        w_w16 = P.a[3].w;
        ring_b = P.a[4].x;
    } else if (idx >= qd4) {
        c4 = idx - qd4;
        dim4 = kd4;
        xin_b = P.a[1].z;
        xout_b = P.a[1].w;
        w_seg = P.a[2].x;
        w_w16 = P.a[2].y;
        ring_b = P.a[2].z;
    }
    let hist = CONVK - 1u;
    var r: array<vec4<f32>, 7>;
    var w: array<vec4<f32>, 8>;
    let rbase = ring_b + c4 * hist;
    for (var j = 0u; j < hist; j++) { r[j] = bitcast<vec4<f32>>(S[rbase + j]); }
    let c = c4 * 4u;
    for (var j = 0u; j < CONVK; j++) {
        w[j] = vec4<f32>(
            wf1(w_seg, w_w16, c * CONVK + j),
            wf1(w_seg, w_w16, (c + 1u) * CONVK + j),
            wf1(w_seg, w_w16, (c + 2u) * CONVK + j),
            wf1(w_seg, w_w16, (c + 3u) * CONVK + j),
        );
    }
    let n = P.a[4].z;
    for (var t = 0u; t < n; t++) {
        let xv = af4(xin_b + t * dim4 + c4);
        var acc = xv * w[hist];
        for (var j = 0u; j < hist; j++) { acc += r[j] * w[j]; }
        for (var j = 0u; j + 1u < hist; j++) { r[j] = r[j + 1u]; }
        if (hist > 0u) { r[hist - 1u] = xv; }
        aset4(xout_b + t * dim4 + c4, siluf4(acc));
    }
    for (var j = 0u; j < hist; j++) { S[rbase + j] = bitcast<vec4<u32>>(r[j]); }
}

// Gated Delta Product scan (`num_householder = GNH`).
// P.a[0] = (q_f4, k_f4, v_f4, gate_f4)
// P.a[1] = (decay_f, beta_f, o_f4, s_w16)
// P.a[2] = (alog_seg, alog_w16, dtb_seg, dtb_w16)
// P.a[3] = (onorm_seg, onorm_w16, n, eps_bits)
// P.a[4] = (has_lb, lb_bits, 0, 0)
// Grid (VH, 1, 1), block 256 (8 warps x 32 lanes). Each lane holds 1 vec4 along QK_HD (`QK_HD <= 128`).
@compute @workgroup_size(256)
fn gdp_scan(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = wid.x;
    if (h >= VH) { return; }
    let warp = lid >> 5u;
    let lane = lid & 31u;
    let kh = h % QKH;
    let qk4 = QK_HD >> 2u;
    let vd4 = V_HD >> 2u;
    let q_stride4 = QKH * qk4;
    let k_stride4 = QKH * GNH * qk4;
    let v_stride = VH * GNH * V_HD;
    let g_stride4 = VH * vd4;
    let q_scale = inverseSqrt(f32(QK_HD));
    let a_exp = exp(wf1(P.a[2].x, P.a[2].y, h));
    let dtb = wf1(P.a[2].z, P.a[2].w, h);
    let has_lb = P.a[4].x != 0u;
    let lb = fp(P.a[4].y);
    let eps = fp(P.a[3].w);

    const NV: u32 = (V_HD + 7u) / 8u;
    var sr: array<vec4<f32>, NV>;
    let s_base = P.a[1].w + h * V_HD * qk4;
    let active_c = lane < qk4;
    for (var ri = 0u; ri < NV; ri++) {
        let dv = warp + ri * 8u;
        if (dv < V_HD && active_c) {
            sr[ri] = bitcast<vec4<f32>>(S[s_base + dv * qk4 + lane]);
        } else {
            sr[ri] = vec4<f32>(0.0);
        }
    }

    let n = P.a[3].z;
    for (var t = 0u; t < n; t++) {
        if (lid == 0u) {
            let sp = softplusf(af(P.a[1].x + t * VH_S + h) + dtb);
            var log_d = -a_exp * sp;
            if (has_lb) { log_d = max(log_d, lb); }
            ssc[0] = exp(log_d);
        }
        workgroupBarrier();
        let d_fac = ssc[0];
        for (var ri = 0u; ri < NV; ri++) { sr[ri] *= d_fac; }

        for (var j = 0u; j < GNH; j++) {
            var k_val = vec4<f32>(0.0);
            if (warp == 0u && active_c) {
                k_val = af4(P.a[0].y + t * k_stride4 + (kh * GNH + j) * qk4 + lane);
            }
            let k_norm_ss = warp_sum(lid, dot(k_val, k_val));
            if (warp == 0u && active_c) {
                sk_s[lane] = k_val * inverseSqrt(k_norm_ss + 1e-6);
            }
            if (warp == 1u) {
                let vbase = P.a[0].z * 4u + t * v_stride + (h * GNH + j) * V_HD;
                for (var dv = lane; dv < V_HD; dv += 32u) { sv_s[dv] = af(vbase + dv); }
                if (lane == 0u) { ssc[1] = sigm(af(P.a[1].y + t * VB_S + h * GNH + j)); }
            }
            workgroupBarrier();

            let b = ssc[1];
            let kv = select(vec4<f32>(0.0), sk_s[lane], active_c);
            for (var ri = 0u; ri < NV; ri++) {
                let dv = warp + ri * 8u;
                let pred = warp_sum(lid, dot(sr[ri], kv));
                let vt = select(0.0, sv_s[dv], dv < V_HD);
                let delta = b * (vt - pred);
                sr[ri] += delta * kv;
            }
            workgroupBarrier();
        }

        var q_val = vec4<f32>(0.0);
        if (warp == 0u && active_c) {
            q_val = af4(P.a[0].x + t * q_stride4 + kh * qk4 + lane);
        }
        let q_ss = warp_sum(lid, dot(q_val, q_val));
        if (warp == 0u && active_c) {
            sq_s[lane] = q_val * (inverseSqrt(q_ss + 1e-6) * q_scale);
        }
        workgroupBarrier();

        let qv = select(vec4<f32>(0.0), sq_s[lane], active_c);
        let gbase = P.a[0].w * 4u + t * VH * V_HD + h * V_HD;
        for (var ri = 0u; ri < NV; ri++) {
            let dv = warp + ri * 8u;
            let dot_v = warp_sum(lid, dot(sr[ri], qv));
            if (lane == 0u && dv < V_HD) {
                sg_s[dv] = dot_v * siluf(af(gbase + dv));
            }
        }
        workgroupBarrier();

        var gss = 0.0;
        if (warp == 0u) {
            for (var dv = lane; dv < V_HD; dv += 32u) {
                let gdv = sg_s[dv];
                gss += gdv * gdv;
            }
        }
        let gtot = warp_sum(lid, gss);
        if (warp == 0u && lane == 0u) { ssc[2] = inverseSqrt(gtot / f32(V_HD) + eps); }
        workgroupBarrier();

        let ninv = ssc[2];
        let obase4 = P.a[1].z + t * g_stride4 + h * vd4;
        for (var dv4 = lid; dv4 < vd4; dv4 += 256u) {
            let dv = dv4 * 4u;
            let gv = vec4<f32>(sg_s[dv], sg_s[dv + 1u], sg_s[dv + 2u], sg_s[dv + 3u]);
            let nw = wf(P.a[3].x, P.a[3].y + h * vd4 + dv4);
            aset4(obase4 + dv4, gv * ninv * nw);
        }
        workgroupBarrier();
    }

    for (var ri = 0u; ri < NV; ri++) {
        let dv = warp + ri * 8u;
        if (dv < V_HD && active_c) {
            S[s_base + dv * qk4 + lane] = bitcast<vec4<u32>>(sr[ri]);
        }
    }
}

// Exact two-pass LayerNorm: P.a[0] = (x_f4, out_f4, w_seg, w_w16), P.a[1] = (b_seg, b_w16, n, dim4), P.a[2].x = eps_bits.
@compute @workgroup_size(256)
fn layernorm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[1].z) { return; }
    let dim4 = P.a[1].w;
    let dim = dim4 * 4u;
    let xb = P.a[0].x + t * dim4;
    let ob = P.a[0].y + t * dim4;
    var s1 = 0.0;
    for (var i = lid; i < dim4; i += 256u) {
        let v = af4(xb + i);
        s1 += v.x + v.y + v.z + v.w;
    }
    let mean = bsum(lid, s1) / f32(dim);
    var s2 = 0.0;
    let m4 = vec4<f32>(mean);
    for (var i = lid; i < dim4; i += 256u) {
        let d = af4(xb + i) - m4;
        s2 += dot(d, d);
    }
    let inv = inverseSqrt(bsum(lid, s2) / f32(dim) + fp(P.a[2].x));
    for (var i = lid; i < dim4; i += 256u) {
        let w = wf(P.a[0].z, P.a[0].w + i);
        let b = wf(P.a[1].x, P.a[1].y + i);
        aset4(ob + i, (af4(xb + i) - m4) * inv * w + b);
    }
}

// Store K, V, and optional IK as packed FP16 (`vec4<u32>` = 8 floats = 4 f16 pairs) into `S`.
// P.a[0] = (k_f4, v_f4, ik_f4, kc_w16), P.a[1] = (vc_w16, ikc_w16, pos0, n), P.a[2] = (kv_stride8, id8, has_ix, 0).
@compute @workgroup_size(256)
fn dsa_kv_put(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = g.x;
    let n = P.a[1].w;
    let pos0 = P.a[1].z;
    let kv8 = P.a[2].x;
    if (idx < n * kv8) {
        let t = idx / kv8;
        let d8 = idx % kv8;
        let c_at = (pos0 + t) * kv8 + d8;
        let s_at = idx * 2u;
        let k0 = af4(P.a[0].x + s_at);
        let k1 = af4(P.a[0].x + s_at + 1u);
        S[P.a[0].w + c_at] = vec4<u32>(
            pack2x16float(k0.xy), pack2x16float(k0.zw),
            pack2x16float(k1.xy), pack2x16float(k1.zw),
        );
        let v0 = af4(P.a[0].y + s_at);
        let v1 = af4(P.a[0].y + s_at + 1u);
        S[P.a[1].x + c_at] = vec4<u32>(
            pack2x16float(v0.xy), pack2x16float(v0.zw),
            pack2x16float(v1.xy), pack2x16float(v1.zw),
        );
    }
    if (P.a[2].z != 0u) {
        let id8 = P.a[2].y;
        if (idx < n * id8) {
            let t = idx / id8;
            let d8 = idx % id8;
            let s_at = idx * 2u;
            let ik0 = af4(P.a[0].z + s_at);
            let ik1 = af4(P.a[0].z + s_at + 1u);
            S[P.a[1].y + (pos0 + t) * id8 + d8] = vec4<u32>(
                pack2x16float(ik0.xy), pack2x16float(ik0.zw),
                pack2x16float(ik1.xy), pack2x16float(ik1.zw),
            );
        }
    }
}

// Indexer causal score: P.a[0] = (iq_f4, iw_f, ikc_w16, scores_u), P.a[1] = (pos0, n, cap, 0).
// Grid (ceil((pos0+n) / 8), n, 1), block 256 (8 keys/wg, 32 lanes/key).
@compute @workgroup_size(256)
fn dsa_iscore(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.y;
    let warp = lid >> 5u;
    let lane = lid & 31u;
    let p = wid.x * 8u + warp;
    let pos0 = P.a[1].x;
    let n = P.a[1].y;
    let valid = t < n && p <= pos0 + t;

    let id4 = ID >> 2u;
    let id8 = ID >> 3u;
    let iqt = P.a[0].x + t * NI * id4;
    let iwt = P.a[0].y + t * NI_S;

    var kv0 = vec4<f32>(0.0);
    var kv1 = vec4<f32>(0.0);
    if (valid && lane < id8) {
        let pk = S[P.a[0].z + p * id8 + lane];
        kv0 = vec4<f32>(unpack2x16float(pk.x), unpack2x16float(pk.y));
        kv1 = vec4<f32>(unpack2x16float(pk.z), unpack2x16float(pk.w));
    }

    var total = 0.0;
    for (var h = 0u; h < NI; h++) {
        var dot_v = 0.0;
        if (valid && lane < id8) {
            let qh = iqt + h * id4 + lane * 2u;
            dot_v = dot(af4(qh), kv0) + dot(af4(qh + 1u), kv1);
        }
        let dsum = warp_sum(lid, dot_v);
        if (valid && lane == 0u && dsum > 0.0) {
            total += af(iwt + h) * dsum;
        }
    }
    if (valid && lane == 0u) {
        U[P.a[0].w + t * P.a[1].z + p] = bitcast<u32>(total);
    }
}

fn dsa_order_key(u: u32) -> u32 {
    return select(u | 0x80000000u, ~u, (u & 0x80000000u) != 0u);
}

// Top-k selection per token via order-keyed u32 bisection (ties go to lower `p`).
// P.a[0] = (scores_u, sel_pos_u, sel_cnt_u, pos0), P.a[1] = (n, cap, 0, 0). Grid (n, 1), block 256.
@compute @workgroup_size(256)
fn dsa_isel(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[1].x) { return; }
    let npos = P.a[0].w + t + 1u;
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

// Sparse or dense causal MQA attention (NoPE, packed FP16 KV cache, FP32 online softmax).
// P.a[0] = (q_f4, o_f4, kc_w16, vc_w16), P.a[1] = (sel_pos_u, sel_cnt_u, pos0, n), P.a[2].x = has_ix.
// Grid (NH, n, 1), block 256. Uses 4x 64-lane parallel groups when HD/4 <= 64.
@compute @workgroup_size(256)
fn dsa_attn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = wid.x;
    let t = wid.y;
    if (h >= NH || t >= P.a[1].w) { return; }
    let kv_h = h / (NH / KVH);
    let hd4 = HD >> 2u;
    let kv_stride8 = (KVH * HD) >> 3u;
    let kv_h4 = kv_h * hd4;
    let scale = inverseSqrt(f32(HD));
    let has_ix = P.a[2].x != 0u;
    let cnt = select(0u, U[P.a[1].y + t], has_ix);
    let len = select(P.a[1].z + t + 1u, cnt, cnt > 0u);
    let sel_base = P.a[1].x + t * ITOPK;
    let use_sel = cnt > 0u;

    if (hd4 <= 64u) {
        let grp = lid >> 6u;
        let gl = lid & 63u;
        let active_d = gl < hd4;
        let qv = select(vec4<f32>(0.0), af4(P.a[0].x + (t * NH + h) * hd4 + gl) * scale, active_d);
        var acc = vec4<f32>(0.0);
        var m = -1e30;
        var l = 0.0;
        let n_iter = (len + 3u) >> 2u;
        let d4 = kv_h4 + gl;

        for (var step = 0u; step < n_iter; step++) {
            let i = step * 4u + grp;
            let live = i < len;
            var kv = vec4<f32>(0.0);
            var v_off = 0u;
            if (live && active_d) {
                let p = select(i, U[sel_base + i], use_sel);
                let k_off = P.a[0].z + p * kv_stride8 + (d4 >> 1u);
                v_off = P.a[0].w + p * kv_stride8 + (d4 >> 1u);
                let pk = S[k_off];
                kv = select(
                    vec4<f32>(unpack2x16float(pk.x), unpack2x16float(pk.y)),
                    vec4<f32>(unpack2x16float(pk.z), unpack2x16float(pk.w)),
                    (d4 & 1u) != 0u,
                );
            }
            var dot_v = 0.0;
            if (hd4 <= 32u) {
                dot_v = warp_sum(lid, select(0.0, dot(qv, kv), live && active_d));
            } else {
                let wdot = warp_sum(lid, select(0.0, dot(qv, kv), live && active_d));
                if ((lid & 31u) == 0u) { ws[lid >> 5u] = wdot; }
                workgroupBarrier();
                dot_v = ws[grp * 2u] + ws[grp * 2u + 1u];
                workgroupBarrier();
            }
            if (live) {
                let m_new = max(m, dot_v);
                let alpha = select(0.0, exp(m - m_new), l > 0.0);
                let w = exp(dot_v - m_new);
                m = m_new;
                l = l * alpha + w;
                if (active_d) {
                    let pv = S[v_off];
                    let vv = select(
                        vec4<f32>(unpack2x16float(pv.x), unpack2x16float(pv.y)),
                        vec4<f32>(unpack2x16float(pv.z), unpack2x16float(pv.w)),
                        (d4 & 1u) != 0u,
                    );
                    acc = acc * alpha + w * vv;
                }
            }
        }
        if (gl == 0u) {
            ssc[grp] = m;
            ssc[4u + grp] = l;
        }
        if (active_d) {
            x_sh[grp * 64u + gl] = acc;
        }
        workgroupBarrier();
        if (grp == 0u && active_d) {
            var mt = -1e30;
            for (var g = 0u; g < 4u; g++) {
                if (ssc[4u + g] > 0.0) { mt = max(mt, ssc[g]); }
            }
            var ltot = 0.0;
            var out = vec4<f32>(0.0);
            for (var g = 0u; g < 4u; g++) {
                let lg = ssc[4u + g];
                if (lg > 0.0) {
                    let wg = exp(ssc[g] - mt);
                    ltot += lg * wg;
                    out += wg * x_sh[g * 64u + gl];
                }
            }
            let inv_l = select(0.0, 1.0 / ltot, ltot > 0.0);
            aset4(P.a[0].y + (t * NH + h) * hd4 + gl, out * inv_l);
        }
        return;
    }

    let active_d = lid < hd4;
    let qv = select(vec4<f32>(0.0), af4(P.a[0].x + (t * NH + h) * hd4 + lid) * scale, active_d);
    var acc = vec4<f32>(0.0);
    var m = -1e30;
    var l = 0.0;

    for (var i = 0u; i < len; i++) {
        let p = select(i, U[sel_base + i], use_sel);
        let d4 = kv_h4 + lid;
        let k_off = P.a[0].z + p * kv_stride8 + (d4 >> 1u);
        let v_off = P.a[0].w + p * kv_stride8 + (d4 >> 1u);
        var kv = vec4<f32>(0.0);
        if (active_d) {
            let pk = S[k_off];
            kv = select(
                vec4<f32>(unpack2x16float(pk.x), unpack2x16float(pk.y)),
                vec4<f32>(unpack2x16float(pk.z), unpack2x16float(pk.w)),
                (d4 & 1u) != 0u,
            );
        }
        let dot_v = bsum(lid, dot(qv, kv));
        let m_new = max(m, dot_v);
        let alpha = select(0.0, exp(m - m_new), i > 0u);
        let w = exp(dot_v - m_new);
        m = m_new;
        l = l * alpha + w;
        if (active_d) {
            let pv = S[v_off];
            let vv = select(
                vec4<f32>(unpack2x16float(pv.x), unpack2x16float(pv.y)),
                vec4<f32>(unpack2x16float(pv.z), unpack2x16float(pv.w)),
                (d4 & 1u) != 0u,
            );
            acc = acc * alpha + w * vv;
        }
    }
    let inv_l = select(0.0, 1.0 / l, l > 0.0);
    if (active_d) {
        aset4(P.a[0].y + (t * NH + h) * hd4 + lid, acc * inv_l);
    }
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
    workgroupBarrier();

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

// Routed expert matvec (w1 + clamped_relu2 when `which == 0`, else w2).
// P.a[0] = (x_f4, y_f4, pidx_u, tab_u), P.a[1] = (which, n, clamp_bits, width_u: the layer's experts' neurons, at most INTER).
// Grid (max(INTER, LAT).div_ceil(8), n * TOPK, 1), block 256.
@compute @workgroup_size(256)
fn moe_exp(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let pick_idx = wid.y;
    if (pick_idx >= P.a[1].y * TOPK) { return; }
    let which = P.a[1].x;
    let warp = lid >> 5u;
    let lane = lid & 31u;
    let row = wid.x * 8u + warp;

    let e = U[P.a[0].z + pick_idx];
    let width = U[P.a[1].w + e];
    let place = U[P.a[0].w + e];
    // Not on the card: the host computes this pick and writes its row of the output. No rows here rather than a return,
    // since barriers follow.
    let held = place != 0xFFFFFFFFu;
    let entry = select(0u, place, held);
    let rows = select(0u, select(LAT, width, which == 0u), held);
    let cols = select(width, LAT, which == 0u);
    let page = entry & 0xFFFFFu;
    let seg = (entry >> 20u) & 0xFFu;
    let k1 = (entry >> 28u) & 3u;
    let k2 = (entry >> 30u) & 3u;
    var b16 = page * 256u; // PAGE = 4096 bytes = 256 vec4s
    var kind = k1;
    if (which != 0u) {
        b16 += mat_words16(k1, width, LAT);
        kind = k2;
    }

    let tok = pick_idx / TOPK;
    let x4 = P.a[0].x + select(pick_idx * (INTER >> 2u), tok * (LAT >> 2u), which == 0u);
    // by the launch, not by the expert: a barrier follows
    let use_sh = select(INTER, LAT, which == 0u) <= 4096u;
    if (use_sh) {
        preload_x(seg, b16, rows, cols, kind, x4, lid);
        workgroupBarrier();
    }
    var a = 0.0;
    if (row < rows) {
        if (use_sh) {
            a = rdot_sh(seg, b16, rows, cols, kind, row, lane);
        } else {
            a = rdot(seg, b16, rows, cols, kind, row, lane, x4);
        }
    }
    let rsum = warp_sum(lid, a);
    if (lane == 0u) { ws[warp] = rsum; }
    workgroupBarrier();
    let r4 = wid.x * 8u + lid * 4u;
    if (lid < 2u && r4 < rows) {
        let b = lid * 4u;
        var t = vec4<f32>(ws[b], ws[b + 1u], ws[b + 2u], ws[b + 3u]);
        if (which == 0u) {
            let cs = fp(P.a[1].z);
            let c = cs * tanh(t / cs);
            let z = vec4<f32>(0.0);
            t = select(z, c * c, c > z);
        }
        aset4(P.a[0].y + pick_idx * (select(LAT, INTER, which == 0u) >> 2u) + (r4 >> 2u), t);
    }
}

// Combine expert outputs + RMSNorm (`routed_expert_norm`):
// P.a[0] = (y2_f4, pwt_u, norm_seg, norm_w16), P.a[1] = (out_f4, n, eps_bits, 0). Grid (n, 1), block 256.
@compute @workgroup_size(256)
fn moe_combine_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t = wid.x;
    if (t >= P.a[1].y) { return; }
    if (lid < TOPK) { ssc[lid] = fp(U[P.a[0].y + t * TOPK + lid]); }
    workgroupBarrier();
    let lat4 = LAT >> 2u;
    let ob = P.a[1].x + t * lat4;
    var ss = 0.0;
    for (var i = lid; i < lat4; i += 256u) {
        var acc = vec4<f32>(0.0);
        for (var p = 0u; p < TOPK; p++) {
            acc += ssc[p] * af4(P.a[0].x + (t * TOPK + p) * lat4 + i);
        }
        aset4(ob + i, acc);
        ss += dot(acc, acc);
    }
    let inv = inverseSqrt(bsum(lid, ss) / f32(LAT) + fp(P.a[1].z));
    for (var i = lid; i < lat4; i += 256u) {
        let nw = wf(P.a[0].z, P.a[0].w + i);
        aset4(ob + i, af4(ob + i) * inv * nw);
    }
}
