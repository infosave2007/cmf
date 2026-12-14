// DeepSeek-V4.1 on wgpu (`gpu_wgpu/dsv41_dev.rs`): a whole call of the stack.
// The semantics are `dsv41.rs`'s host stack, its BF16 / FP8 / FP4 boundaries
// included; the kernels follow `gpu_cuda/dsv41.cu`.
//
// Every kernel sees the same bindings: the dispatch's parameters, the call's
// rows (`A`, f32), what later tokens read (`S`: the window's keys, the
// compressed keys, the index keys, the compressor's open rows, all by
// position), the call's single values (`U`: dots, scores, picks) and the
// weights (`wv(segment, 16-byte word)`). `A` and `S` are only written by whole
// words of four: a component's store may rewrite its neighbours (Metal).
// The module is prefixed with the geometry: H hidden, HF = H / 4, NS streams
// (4), NH heads of HD = 8 HO, RQ = rotated width / 8, NI index heads of ID = 8
// IO, RQI their rotated width / 8, QL the query's low rank, INTER, GU16 / GU162
// the 16-byte words of a q4tp / q2tp gate or up matrix.
//
// Keys are bf16, eight to a word: the even dimensions in the low halves, the
// odd ones in the high halves; an octet of values is its (even, odd) pair of
// vectors, which is also how the rotation takes it.

const NM: u32 = 24u;
const FULL: u32 = 0xffffffffu;
const NEG: f32 = -3.0e38;

struct Prm { a: array<vec4<u32>, 32> };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read_write> A: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> S: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> U: array<u32>;

fn ww(s: u32, i: u32) -> u32 { return wv(s, i >> 2u)[i & 3u]; }
fn wf(s: u32, i: u32) -> vec4<f32> { return bitcast<vec4<f32>>(wv(s, i)); }
fn af(i: u32) -> f32 { return bitcast<f32>(A[i >> 2u][i & 3u]); }
fn au(i: u32) -> u32 { return U[i]; }
fn uf(i: u32) -> f32 { return bitcast<f32>(U[i]); }
fn uf4(i: u32) -> vec4<f32> { return bitcast<vec4<f32>>(vec4<u32>(U[i], U[i + 1u], U[i + 2u], U[i + 3u])); }
fn af4(i: u32) -> vec4<f32> { return bitcast<vec4<f32>>(A[i]); }
fn usetv(i: u32, v: u32) { U[i] = v; }
fn ufset(i: u32, v: f32) { U[i] = bitcast<u32>(v); }
fn aset4(i: u32, v: vec4<f32>) { A[i] = bitcast<vec4<u32>>(v); }
fn fp(v: u32) -> f32 { return bitcast<f32>(v); }

fn bfr(v: f32) -> f32 {
    let b = bitcast<u32>(v);
    return bitcast<f32>((b + 0x7fffu + ((b >> 16u) & 1u)) & 0xffff0000u);
}
fn bfr4(v: vec4<f32>) -> vec4<f32> {
    let b = bitcast<vec4<u32>>(v);
    return bitcast<vec4<f32>>((b + vec4<u32>(0x7fffu) + ((b >> vec4<u32>(16u)) & vec4<u32>(1u))) & vec4<u32>(0xffff0000u));
}
// an octet of bf16 values as a word of keys, and back
fn pk(e: vec4<f32>, o: vec4<f32>) -> vec4<u32> {
    return (bitcast<vec4<u32>>(e) >> vec4<u32>(16u)) | (bitcast<vec4<u32>>(o) & vec4<u32>(0xffff0000u));
}
fn ue(w: vec4<u32>) -> vec4<f32> { return bitcast<vec4<f32>>(w << vec4<u32>(16u)); }
fn uo(w: vec4<u32>) -> vec4<f32> { return bitcast<vec4<f32>>(w & vec4<u32>(0xffff0000u)); }
fn evn(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> { return vec4<f32>(a.x, a.z, b.x, b.z); }
fn odd(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> { return vec4<f32>(a.y, a.w, b.y, b.w); }

fn sigm(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn sigm4(x: vec4<f32>) -> vec4<f32> { return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-x)); }
fn pow2i(e: i32) -> f32 { return bitcast<f32>(u32(e + 127) << 23u); }
// the smallest e with c * 2^e >= m (the reference's fast_log2_ceil(m / c)); c has few bits
fn scale_exp(m: f32, c: f32) -> i32 {
    let t = bitcast<u32>(m / c);
    var e = i32((t >> 23u) & 255u) - 127;
    if (c * pow2i(e) < m) { e = e + 1; }
    if (c * pow2i(e) < m) { e = e + 1; }
    if (c * pow2i(e - 1) >= m) { e = e - 1; }
    return e;
}
// E4M3FN, nearest even, saturating at 448
fn e4m3(v: f32) -> f32 {
    let a = min(abs(v), 448.0);
    let e = max(i32((bitcast<u32>(a) >> 23u) & 255u) - 127, -6);
    return min(round(a * pow2i(3 - e)) * pow2i(e - 3), 448.0);
}
fn e4m3q(v: vec4<f32>) -> vec4<f32> {
    let r = vec4<f32>(e4m3(v.x), e4m3(v.y), e4m3(v.z), e4m3(v.w));
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(r) | (bitcast<vec4<u32>>(v) & vec4<u32>(0x80000000u)));
}
// E2M1 under scale s, nearest even, saturating at 6 s: the thresholds times s are exact
fn fp4s(v: vec4<f32>, s: f32) -> vec4<f32> {
    let a = abs(v);
    let z = vec4<f32>(0.0);
    let h = vec4<f32>(0.5);
    var r = select(z, h, a > vec4<f32>(0.25 * s)) + select(z, h, a >= vec4<f32>(0.75 * s))
          + select(z, h, a > vec4<f32>(1.25 * s)) + select(z, h, a >= vec4<f32>(1.75 * s))
          + select(z, vec4<f32>(1.0), a > vec4<f32>(2.5 * s)) + select(z, vec4<f32>(1.0), a >= vec4<f32>(3.5 * s))
          + select(z, vec4<f32>(2.0), a > vec4<f32>(5.0 * s));
    r = r * s;
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(r) | (bitcast<vec4<u32>>(v) & vec4<u32>(0x80000000u)));
}
fn mx4(v: vec4<f32>) -> f32 { return max(max(v.x, v.y), max(v.z, v.w)); }

// The rotation's table: a position's cosines, then its sines, RQ words each.
fn rot_e(e: vec4<f32>, o: vec4<f32>, t: u32, q: u32, inv: f32) -> vec4<f32> { return e * af4(t + q) - o * (af4(t + RQ + q) * inv); }
fn rot_o(e: vec4<f32>, o: vec4<f32>, t: u32, q: u32, inv: f32) -> vec4<f32> { return e * (af4(t + RQ + q) * inv) + o * af4(t + q); }

var<workgroup> ws: array<f32, 512>;
var<workgroup> wo8: array<vec4<f32>, 512>;

// A workgroup's sum of v (256 invocations; every one gets it).
fn bsum(lid: u32, v: f32) -> f32 {
    ws[lid] = v;
    workgroupBarrier();
    if (lid < 16u) {
        var t = 0.0;
        for (var i = 0u; i < 16u; i++) { t += ws[lid * 16u + i]; }
        ws[256u + lid] = t;
    }
    workgroupBarrier();
    var t = 0.0;
    for (var i = 0u; i < 16u; i++) { t += ws[256u + i]; }
    workgroupBarrier();
    return t;
}
// The largest magnitude of the octets [j0, j0 + n) of `wo8`.
fn omax(j0: u32, n: u32) -> f32 {
    var m = 0.0;
    for (var i = 0u; i < 2u * n; i++) { m = max(m, mx4(abs(wo8[2u * j0 + i]))); }
    return m;
}

// ---- matvecs ----

fn nib(w: u32, s: u32) -> f32 { return f32((w >> s) & 0xFu) - 8.0; }
fn d8(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
    return nib(w, 0u) * a.x + nib(w, 4u) * a.y + nib(w, 8u) * a.z + nib(w, 12u) * a.w
         + nib(w, 16u) * b.x + nib(w, 20u) * b.y + nib(w, 24u) * b.z + nib(w, 28u) * b.w;
}
fn c2(w: u32, s: u32) -> f32 { return f32((w >> s) & 3u) - 1.5; }
fn d16(w: u32, x: u32) -> f32 {
    let a = af4(x);
    let b = af4(x + 1u);
    let c = af4(x + 2u);
    let d = af4(x + 3u);
    return c2(w, 0u) * a.x + c2(w, 2u) * a.y + c2(w, 4u) * a.z + c2(w, 6u) * a.w
         + c2(w, 8u) * b.x + c2(w, 10u) * b.y + c2(w, 12u) * b.z + c2(w, 14u) * b.w
         + c2(w, 16u) * c.x + c2(w, 18u) * c.y + c2(w, 20u) * c.z + c2(w, 22u) * c.w
         + c2(w, 24u) * d.x + c2(w, 26u) * d.y + c2(w, 28u) * d.z + c2(w, 30u) * d.w;
}
// One lane's share of row `row` times the values from word x4: kind 0 q4tp, 1
// q2tp (32 weights a group, its scale 2^(lo + code step)), 2 f32.
fn rdot(s: u32, b16: u32, rows: u32, cols: u32, kind: u32, row: u32, lane: u32, x4: u32) -> f32 {
    var a = 0.0;
    if (kind == 2u) {
        let n4 = cols >> 2u;
        let w = b16 + row * n4;
        for (var i = lane; i < n4; i += 32u) { a += dot(wf(s, w + i), af4(x4 + i)); }
        return a;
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

// The sums of four rows' lanes.
fn rows4(i0: u32) -> vec4<f32> {
    var t = vec4<f32>(0.0);
    for (var i = i0; i < i0 + 32u; i++) { t += vec4<f32>(ws[i], ws[i + 32u], ws[i + 64u], ws[i + 96u]); }
    return t;
}

// A list of matvecs, each over the call's rows: eight rows of a matrix a
// workgroup, 32 lanes a row. a[0] = (jobs, round to bf16); a job: (segment,
// word, cols, kind), (matrix rows, first row, rows, workgroups up to its end),
// (x, its stride, y, its stride), in f32 places. Grid (workgroups, n).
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
    let lr = (wid.x - w0) * 8u + (lid >> 5u);
    var a = 0.0;
    if (lr < j1.z) { a = rdot(j0.x, j0.y, j1.x, j0.z, j0.w, j1.y + lr, lane, (j2.x + wid.y * j2.y) >> 2u); }
    ws[lid] = a;
    workgroupBarrier();
    let r4 = (wid.x - w0) * 8u + lid * 4u;
    if (lid < 2u && r4 < j1.z) {
        var t = rows4(lid * 128u);
        if (P.a[0].y != 0u) { t = bfr4(t); }
        aset4((j2.z + wid.y * j2.w + r4) >> 2u, t);
    }
}

// ---- hyper-connections ----

fn rms_of(d: u32, eps: f32) -> f32 { return inverseSqrt(uf(d + NM) / f32(NS * H) + eps); }

// The fold's weights: the coefficients the half before left (its dots at `d`,
// its scales and biases at `sb`); the first stream alone before any half.
fn pre4(d0: u32, r: u32, seg: u32, sb: u32, eps: f32, heps: f32) -> vec4<f32> {
    if (d0 == FULL) { return vec4<f32>(1.0, 0.0, 0.0, 0.0); }
    let d = d0 + r * 32u;
    return sigm4(uf4(d) * (rms_of(d, eps) * wf(seg, sb).x) + wf(seg, sb + 1u)) + vec4<f32>(heps);
}
fn fold(h4: u32, i: u32, p: vec4<f32>) -> vec4<f32> {
    return af4(h4 + i) * p.x + af4(h4 + HF + i) * p.y + af4(h4 + 2u * HF + i) * p.z + af4(h4 + 3u * HF + i) * p.w;
}

// A half block's input. Workgroups 0..NM: the dots of the flattened streams
// with the mix matrix; NM: their square sum; NM + 1: the fold under the half
// before, RMS-normed. With a[3].z only the fold (the head's). Grid (NM + 2, n).
// a[0] = (streams, dots before, dots, x), a[1] = (mix matrix, scales before),
// a[2] = (norm, row of the first), a[3] = (eps, hc eps, fold only).
@compute @workgroup_size(256)
fn hin(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.y + P.a[2].z;
    let h4 = (P.a[0].x >> 2u) + r * NS * HF;
    let what = select(wid.x, NM + 1u, P.a[3].z != 0u);
    let eps = fp(P.a[3].x);
    if (what <= NM) {
        var a = 0.0;
        let w4 = P.a[1].y + what * NS * HF;
        for (var i = lid; i < NS * HF; i += 256u) {
            let u = af4(h4 + i);
            if (what == NM) { a += dot(u, u); } else { a += dot(u, wf(P.a[1].x, w4 + i)); }
        }
        let t = bsum(lid, a);
        if (lid == 0u) { ufset(P.a[0].z + r * 32u + what, t); }
    } else {
        let p = pre4(P.a[0].y, r, P.a[1].z, P.a[1].w, eps, fp(P.a[3].y));
        var ss = 0.0;
        for (var i = lid; i < HF; i += 256u) {
            let v = fold(h4, i, p);
            ss += dot(v, v);
        }
        let inv = inverseSqrt(bsum(lid, ss) / f32(H) + eps);
        let x4 = (P.a[0].w >> 2u) + wid.y * HF;
        for (var i = lid; i < HF; i += 256u) { aset4(x4 + i, fold(h4, i, p) * inv * wf(P.a[2].x, P.a[2].y + i)); }
    }
}

// The sub-layer's output into the streams: h[j] = bf16(post[j] y + sum_k
// comb[k][j] h[k]), y as bf16 (the sum of `kk` expert rows when kk > 0). The
// coefficients come from the half's dots: the combination through Sinkhorn.
// a[0] = (streams, dots, y, kk), a[1] = (scales), a[3] = (eps, hc eps, iterations).
@compute @workgroup_size(256)
fn hout(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let i = wid.x * 256u + lid;
    let r = wid.y;
    if (i >= HF) { return; }
    let heps = vec4<f32>(fp(P.a[3].y));
    let one = vec4<f32>(1.0);
    let sb = P.a[1].y;
    let sg = P.a[1].x;
    let sc = wf(sg, sb);
    let d = P.a[0].y + r * 32u;
    let rs = rms_of(d, fp(P.a[3].x));
    let post = 2.0 * sigm4(uf4(d + 4u) * (rs * sc.y) + wf(sg, sb + 2u));
    var c0 = uf4(d + 8u) * (rs * sc.z) + wf(sg, sb + 3u);
    var c1 = uf4(d + 12u) * (rs * sc.z) + wf(sg, sb + 4u);
    var c2v = uf4(d + 16u) * (rs * sc.z) + wf(sg, sb + 5u);
    var c3 = uf4(d + 20u) * (rs * sc.z) + wf(sg, sb + 6u);
    c0 = exp(c0 - vec4<f32>(mx4(c0)));
    c1 = exp(c1 - vec4<f32>(mx4(c1)));
    c2v = exp(c2v - vec4<f32>(mx4(c2v)));
    c3 = exp(c3 - vec4<f32>(mx4(c3)));
    c0 = c0 / dot(c0, one) + heps;
    c1 = c1 / dot(c1, one) + heps;
    c2v = c2v / dot(c2v, one) + heps;
    c3 = c3 / dot(c3, one) + heps;
    for (var it = 0u; it < P.a[3].z; it++) {
        if (it > 0u) {
            c0 = c0 / (dot(c0, one) + heps.x);
            c1 = c1 / (dot(c1, one) + heps.x);
            c2v = c2v / (dot(c2v, one) + heps.x);
            c3 = c3 / (dot(c3, one) + heps.x);
        }
        let se = heps + c0 + c1 + c2v + c3;
        c0 = c0 / se;
        c1 = c1 / se;
        c2v = c2v / se;
        c3 = c3 / se;
    }
    let y4 = P.a[0].z >> 2u;
    var y = vec4<f32>(0.0);
    if (P.a[0].w == 0u) {
        y = af4(y4 + r * HF + i);
    } else {
        for (var s = 0u; s < P.a[0].w; s++) { y += af4(y4 + (r * P.a[0].w + s) * HF + i); }
    }
    y = bfr4(y);
    let h4 = (P.a[0].x >> 2u) + r * NS * HF + i;
    let a0 = af4(h4);
    let a1 = af4(h4 + HF);
    let a2 = af4(h4 + 2u * HF);
    let a3 = af4(h4 + 3u * HF);
    aset4(h4, bfr4(post.x * y + c0.x * a0 + c1.x * a1 + c2v.x * a2 + c3.x * a3));
    aset4(h4 + HF, bfr4(post.y * y + c0.y * a0 + c1.y * a1 + c2v.y * a2 + c3.y * a3));
    aset4(h4 + 2u * HF, bfr4(post.z * y + c0.z * a0 + c1.z * a1 + c2v.z * a2 + c3.z * a3));
    aset4(h4 + 3u * HF, bfr4(post.w * y + c0.w * a0 + c1.w * a1 + c2v.w * a2 + c3.w * a3));
}

// ---- attention ----

// Workgroup (0, r): the low-rank query, bf16, normed. (1, r): the row's shared
// key/value, bf16, normed, rotated, act_quant, into the window's ring.
// a[0] = (wq_a's rows, wkv's, the query), a[1] = (q_norm, kv_norm), a[2] =
// (ring, its length, position, rotation table), a[3] = (eps, 1: the key/value
// alone, a drafter's context). Grid (2, n).
@compute @workgroup_size(256)
fn qkv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.y;
    let eps = fp(P.a[3].x);
    var ss = 0.0;
    if (wid.x + P.a[3].y == 0u) {
        let y = (P.a[0].x + r * QL) >> 2u;
        let q = (P.a[0].z + r * QL) >> 2u;
        for (var i = lid; i < QL / 4u; i += 256u) {
            let v = bfr4(af4(y + i));
            ss += dot(v, v);
        }
        let inv = inverseSqrt(bsum(lid, ss) / f32(QL) + eps);
        for (var i = lid; i < QL / 4u; i += 256u) { aset4(q + i, bfr4(af4(y + i)) * inv * wf(P.a[1].x, P.a[1].y + i)); }
        return;
    }
    let y = (P.a[0].y + r * HD) >> 2u;
    var e = vec4<f32>(0.0);
    var o = vec4<f32>(0.0);
    if (lid < HO) {
        let v0 = bfr4(af4(y + 2u * lid));
        let v1 = bfr4(af4(y + 2u * lid + 1u));
        ss = dot(v0, v0) + dot(v1, v1);
        let k0 = wf(P.a[1].z, P.a[1].w + 2u * lid);
        let k1 = wf(P.a[1].z, P.a[1].w + 2u * lid + 1u);
        e = evn(v0, v1) * evn(k0, k1);
        o = odd(v0, v1) * odd(k0, k1);
    }
    let inv = inverseSqrt(bsum(lid, ss) / f32(HD) + eps);
    if (lid < HO) {
        e = e * inv;
        o = o * inv;
        if (lid >= HO - RQ) {
            let t = P.a[2].w + r * 2u * RQ;
            let q = lid - (HO - RQ);
            let e2 = rot_e(e, o, t, q, 1.0);
            o = rot_o(e, o, t, q, 1.0);
            e = e2;
        }
        e = bfr4(e);
        o = bfr4(o);
        wo8[2u * lid] = e;
        wo8[2u * lid + 1u] = o;
    }
    workgroupBarrier();
    if (lid < HO) {
        let x = scale_exp(max(omax(lid & ~3u, 4u), 1e-4), 448.0);
        let dn = pow2i(-x);
        let up = pow2i(x);
        S[P.a[2].x + ((P.a[2].z + r) % P.a[2].y) * HO + lid] = pk(bfr4(e4m3q(e * dn) * up), bfr4(e4m3q(o * dn) * up));
    }
}

var<workgroup> wl: array<vec4<f32>, 128>;
var<workgroup> wi: array<f32, 128>;

// m / 6 as the correctly rounded quotient where it is short (a tie of the next rounding)
fn sixth(m: f32) -> f32 {
    let q = m / 6.0;
    let s = bitcast<f32>((bitcast<u32>(q) + 0x800u) & 0xfffff000u);
    return select(q, s, s * 6.0 == m);
}

fn raw_at(base: u32, y: u32, q: u32, p0: u32, i: u32) -> vec4<f32> {
    if (q >= p0) { return af4(((y + (q - p0) * HD) >> 2u) + i); }
    return bitcast<vec4<f32>>(S[base + (q % P.a[2].w) * (HD / 4u) + i]);
}

// A KV source's compressor: the row's raw key and gate kept by position, and on
// a row that closes its group the pooled latent, normed: its rotated FP4 copy
// into the compressed keys, and its index key.
// a[0] = (raw keys, raw gates, their rings), a[1] = (norm, wk), a[2] =
// (k_norm, ratio, ring length), a[3] = (keys, index keys, position, rotation
// table), a[4] = (eps, has an index key). Grid n.
@compute @workgroup_size(256)
fn comp(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    let ratio = P.a[2].z;
    let p0 = P.a[3].z;
    let pos = p0 + r;
    let eps = fp(P.a[4].x);
    let h4 = HD / 4u;
    if (ratio > 1u && lid < h4) {
        let at = (pos % P.a[2].w) * h4 + lid;
        S[P.a[0].z + at] = A[((P.a[0].x + r * HD) >> 2u) + lid];
        S[P.a[0].w + at] = A[((P.a[0].y + r * HD) >> 2u) + lid];
    }
    if ((pos + 1u) % ratio != 0u) { return; }
    var v = vec4<f32>(0.0);
    if (lid < h4) {
        if (ratio == 1u) {
            v = bfr4(af4(((P.a[0].x + r * HD) >> 2u) + lid));
        } else {
            var mx = vec4<f32>(NEG);
            var den = vec4<f32>(0.0);
            for (var q = pos + 1u - ratio; q <= pos; q++) { mx = max(mx, raw_at(P.a[0].w, P.a[0].y, q, p0, lid)); }
            for (var q = pos + 1u - ratio; q <= pos; q++) {
                let g = exp(raw_at(P.a[0].w, P.a[0].y, q, p0, lid) - mx);
                den += g;
                v += g * raw_at(P.a[0].z, P.a[0].x, q, p0, lid);
            }
            v = v / den;
        }
    }
    var inv = inverseSqrt(bsum(lid, dot(v, v)) / f32(HD) + eps);
    if (lid < h4) { wl[lid] = v * inv * wf(P.a[1].x, P.a[1].y + lid); }
    workgroupBarrier();
    let j = pos / ratio;
    let t = P.a[3].w + r * 2u * RQ;
    var e = vec4<f32>(0.0);
    var o = vec4<f32>(0.0);
    if (lid < HO) {
        e = evn(wl[2u * lid], wl[2u * lid + 1u]);
        o = odd(wl[2u * lid], wl[2u * lid + 1u]);
        if (lid >= HO - RQ) {
            let q = lid - (HO - RQ);
            let e2 = rot_e(e, o, t, q, 1.0);
            o = rot_o(e, o, t, q, 1.0);
            e = e2;
        }
        e = bfr4(e);
        o = bfr4(o);
        wo8[2u * lid] = e;
        wo8[2u * lid + 1u] = o;
    }
    workgroupBarrier();
    if (lid < HO) {
        let s = e4m3(max(sixth(omax(lid & ~1u, 2u)), 6.0 * 0.001953125));
        S[P.a[3].x + j * HO + lid] = pk(bfr4(fp4s(e, s)), bfr4(fp4s(o, s)));
    }
    if (P.a[4].y == 0u) { return; }
    var a = 0.0;
    let m = lid >> 1u;
    if (m < ID) {
        for (var i = lid & 1u; i < h4; i += 2u) { a += dot(wf(P.a[1].z, P.a[1].w + m * h4 + i), wl[i]); }
    }
    ws[lid] = a;
    workgroupBarrier();
    if ((lid & 1u) == 0u && m < ID) { wi[m] = bfr(ws[lid] + ws[lid + 1u]); }
    workgroupBarrier();
    var ii = 0.0;
    if (lid < ID) { ii = wi[lid] * wi[lid]; }
    inv = inverseSqrt(bsum(lid, ii) / f32(ID) + eps);
    if (lid < IO) {
        let v0 = vec4<f32>(wi[8u * lid], wi[8u * lid + 1u], wi[8u * lid + 2u], wi[8u * lid + 3u]) * inv * wf(P.a[2].x, P.a[2].y + 2u * lid);
        let v1 = vec4<f32>(wi[8u * lid + 4u], wi[8u * lid + 5u], wi[8u * lid + 6u], wi[8u * lid + 7u]) * inv * wf(P.a[2].x, P.a[2].y + 2u * lid + 1u);
        e = evn(v0, v1);
        o = odd(v0, v1);
        if (lid >= IO - RQI) {
            let q = lid - (IO - RQI);
            let e2 = rot_e(e, o, t, q, 1.0);
            o = rot_o(e, o, t, q, 1.0);
            e = e2;
        }
        e = bfr4(e);
        o = bfr4(o);
        wo8[2u * lid] = e;
        wo8[2u * lid + 1u] = o;
    }
    workgroupBarrier();
    if (lid < IO) {
        let mx = omax(lid & ~3u, 4u);
        var k = vec4<u32>(0u);
        if (mx > 7.1e-38) {
            let s = pow2i(scale_exp(mx, 6.0));
            k = pk(bfr4(fp4s(e, s)), bfr4(fp4s(o, s)));
        }
        S[P.a[3].y + j * IO + lid] = k;
    }
}

// The index queries in place: bf16, rotated, FP4 by 32; 64 octets a workgroup,
// an octet left as its (even, odd) words. a[0] = (queries, rotation table).
@compute @workgroup_size(64)
fn iqry(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let g = wid.x * 64u + lid;
    let at = ((P.a[0].x + wid.y * NI * ID) >> 2u) + 2u * g;
    let live = g < NI * IO;
    var e = vec4<f32>(0.0);
    var o = vec4<f32>(0.0);
    if (live) {
        let v0 = bfr4(af4(at));
        let v1 = bfr4(af4(at + 1u));
        e = evn(v0, v1);
        o = odd(v0, v1);
        let k = g % IO;
        if (k >= IO - RQI) {
            let t = P.a[0].y + wid.y * 2u * RQ;
            let e2 = rot_e(e, o, t, k - (IO - RQI), 1.0);
            o = rot_o(e, o, t, k - (IO - RQI), 1.0);
            e = e2;
        }
        e = bfr4(e);
        o = bfr4(o);
    }
    wo8[2u * lid] = e;
    wo8[2u * lid + 1u] = o;
    workgroupBarrier();
    if (live) {
        let mx = omax(lid & ~3u, 4u);
        if (mx > 7.1e-38) {
            let s = pow2i(scale_exp(mx, 6.0));
            e = fp4s(e, s);
            o = fp4s(o, s);
        } else {
            e = vec4<f32>(0.0);
            o = vec4<f32>(0.0);
        }
        aset4(at, e);
        aset4(at + 1u, o);
    }
}

// The index scores of 64 compressed rows for a row: sum_h relu(q_h k) w_h with
// the reference's bf16 boundaries, as 16-bit keys in score order (0: none).
// a[0] = (queries, weights, index keys, scores), a[1] = (scores' stride,
// ratio, position, capacity). Grid (tiles, n).
@compute @workgroup_size(256)
fn iscore(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.y;
    let k = wid.x * 64u + (lid >> 2u);
    let lane = lid & 3u;
    let live = k < min((P.a[1].z + r + 1u) / P.a[1].y, P.a[1].w);
    let nh = (NI + 3u) / 4u;
    var a = 0.0;
    if (live) {
        let sc = inverseSqrt(f32(ID)) * inverseSqrt(f32(NI));
        for (var h = lane * nh; h < min(NI, (lane + 1u) * nh); h++) {
            let q = ((P.a[0].x + (r * NI + h) * ID) >> 2u);
            var v = 0.0;
            for (var i = 0u; i < IO; i++) {
                let w = S[P.a[0].z + k * IO + i];
                v += dot(ue(w), af4(q + 2u * i)) + dot(uo(w), af4(q + 2u * i + 1u));
            }
            a += bfr(max(bfr(v), 0.0) * bfr(bfr(af(P.a[0].y + r * ((NI + 3u) & ~3u) + h)) * sc));
        }
    }
    ws[lid] = a;
    workgroupBarrier();
    if (lane == 0u && live) {
        let t = ws[lid] + ws[lid + 1u] + ws[lid + 2u] + ws[lid + 3u];
        var b = 0u;
        if (t != 0.0) { b = bitcast<u32>(bfr(t)) >> 16u; }
        let key = select(b | 0x8000u, ~b & 0xffffu, (b & 0x8000u) != 0u);
        usetv(P.a[0].w + r * P.a[1].x + k, max(key, 1u));
    }
}

// The largest score of every block of the candidate layer.
// a[0] = (scores, stride, out, its stride), a[1] = (ratio, position, capacity), a[2] = (blocks, block size)
@compute @workgroup_size(256)
fn cmax(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    let v = min((P.a[1].y + r + 1u) / P.a[1].x, P.a[1].z);
    let bs = P.a[2].y;
    for (var b = lid; b * bs < v; b += 256u) {
        var m = 0u;
        for (var i = b * bs; i < min(v, (b + 1u) * bs); i++) { m = max(m, au(P.a[0].x + r * P.a[0].y + i)); }
        usetv(P.a[0].z + r * P.a[0].w + b, m);
    }
}

// The candidate mask of a row: its picked blocks and the last visible one.
// a[0] = (picked blocks, their stride, their counts, mask), a[1], a[2] as above, a[2].z the mask's stride
@compute @workgroup_size(256)
fn cmark(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    let v = min((P.a[1].y + r + 1u) / P.a[1].x, P.a[1].z);
    let nb = (v + P.a[2].y - 1u) / P.a[2].y;
    let m = P.a[0].w + r * P.a[2].z;
    for (var b = lid; b < nb; b += 256u) { usetv(m + b, select(0u, 1u, b + 1u == nb)); }
    storageBarrier();
    for (var i = lid; i < au(P.a[0].z + r); i += 256u) { usetv(m + au(P.a[0].x + r * P.a[0].y + i), 1u); }
}

var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> ngt: array<u32, 256>;
var<workgroup> neq: array<u32, 256>;
var<workgroup> sel: array<u32, 4>;

fn sel_key(i: u32, r: u32, masked: bool) -> u32 {
    if (masked && au(P.a[2].x + r * P.a[2].w + i / P.a[2].z) == 0u) { return 0u; }
    return au(P.a[0].x + r * P.a[0].y + i);
}

// The places of a row's K largest keys in order of place groups, ties to the
// smaller place: the compressed rows it attends to, or (a[3].x) the candidate
// blocks but the last. a[0] = (keys, stride, K, out), a[1] = (counts, ratio,
// position, capacity), a[2] = (mask or FULL, blocks, block size, mask's
// stride), a[3] = (blocks' mode, out's stride). Grid n.
@compute @workgroup_size(256)
fn isel(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    let v = min((P.a[1].z + r + 1u) / P.a[1].y, P.a[1].w);
    let many = v > P.a[2].y * P.a[2].z;
    let masked = P.a[2].x != FULL && many;
    let cm = P.a[3].x != 0u;
    let top = P.a[0].z;
    let out = P.a[0].w + r * P.a[3].y;
    let n = select(v, (v + P.a[2].z - 1u) / max(P.a[2].z, 1u) - 1u, cm);
    if (cm && !many) {
        if (lid == 0u) { usetv(P.a[1].x + r, 0u); }
        return;
    }
    if (n <= top && !masked) {
        for (var i = lid; i < n; i += 256u) { usetv(out + i, i); }
        if (lid == 0u) { usetv(P.a[1].x + r, n); }
        return;
    }
    let share = (n + 255u) / 256u;
    let lo = min(n, lid * share);
    let hi = min(n, lo + share);
    atomicStore(&hist[lid], 0u);
    workgroupBarrier();
    for (var i = lo; i < hi; i++) {
        let k = sel_key(i, r, masked);
        if (k != 0u) { atomicAdd(&hist[k >> 8u], 1u); }
    }
    workgroupBarrier();
    if (lid == 0u) {
        var c = 0u;
        var b = 255u;
        loop {
            if (b == 0u) { break; }
            let h = atomicLoad(&hist[b]);
            if (c + h >= top) { break; }
            c += h;
            b -= 1u;
        }
        sel[0] = b;
        sel[1] = c;
    }
    workgroupBarrier();
    let hb = sel[0];
    let above = sel[1];
    atomicStore(&hist[lid], 0u);
    workgroupBarrier();
    for (var i = lo; i < hi; i++) {
        let k = sel_key(i, r, masked);
        if (k != 0u && (k >> 8u) == hb) { atomicAdd(&hist[k & 255u], 1u); }
    }
    workgroupBarrier();
    if (lid == 0u) {
        var c = above;
        var b = 255i;
        loop {
            if (b < 0i) { break; }
            let h = atomicLoad(&hist[b]);
            if (c + h >= top) { break; }
            c += h;
            b -= 1i;
        }
        // every key above the threshold, and `need` of those equal to it
        if (b < 0i) {
            sel[0] = 0u;
            sel[1] = 0u;
            sel[2] = c;
        } else {
            sel[0] = (hb << 8u) | u32(b);
            sel[1] = top - c;
            sel[2] = top;
        }
    }
    workgroupBarrier();
    let thr = sel[0];
    let need = sel[1];
    let total = sel[2];
    var g = 0u;
    var e = 0u;
    for (var i = lo; i < hi; i++) {
        let k = sel_key(i, r, masked);
        if (k != 0u && k > thr) { g += 1u; }
        if (k != 0u && k == thr) { e += 1u; }
    }
    ngt[lid] = g;
    neq[lid] = e;
    workgroupBarrier();
    if (lid == 0u) {
        var cg = 0u;
        var ce = 0u;
        for (var i = 0u; i < 256u; i++) {
            let a = ngt[i];
            let b = neq[i];
            ngt[i] = cg;
            neq[i] = ce;
            cg += a;
            ce += b;
        }
        usetv(P.a[1].x + r, total);
    }
    workgroupBarrier();
    g = ngt[lid];
    e = neq[lid];
    for (var i = lo; i < hi; i++) {
        let k = sel_key(i, r, masked);
        if (k == 0u) { continue; }
        if (k > thr) {
            usetv(out + g, i);
            g += 1u;
        } else if (k == thr) {
            if (e < need) { usetv(out + total - need + e, i); }
            e += 1u;
        }
    }
}

var<workgroup> wat: array<i32, 128>;
var<workgroup> wmx: array<f32, 4>;

// 128 keys against 4 heads of a row: the window's positions, then the picked
// compressed rows; keys are the values. Left for `merge`, a head and tile:
// (largest score, sum of exp(s - max)), then the weighted values by octets.
// a[0] = (queries, parts, tiles of the window, tiles), a[1] = (ring, its
// length, window, rows of the call seen past a row: a drafter's block), a[2] =
// (compressed keys, picks, counts, K), a[3] = (position, rotation table,
// scale). Grid (NH / 4, n, tiles).
@compute @workgroup_size(256)
fn attn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let g = wid.x * 4u;
    let r = wid.y;
    let tile = wid.z;
    let pos = P.a[3].x + r;
    let win = tile < P.a[0].z;
    let hn = min(4u, NH - g);
    let h = lid / HO;
    let oc = lid % HO;
    if (h < hn) {
        let y = ((P.a[0].x + (r * NH + g + h) * HD) >> 2u) + 2u * oc;
        let v0 = bfr4(af4(y));
        let v1 = bfr4(af4(y + 1u));
        var e = evn(v0, v1);
        var o = odd(v0, v1);
        if (oc >= HO - RQ) {
            let t = P.a[3].y + r * 2u * RQ;
            let q = oc - (HO - RQ);
            let e2 = rot_e(e, o, t, q, 1.0);
            o = rot_o(e, o, t, q, 1.0);
            e = e2;
        }
        wo8[2u * lid] = bfr4(e);
        wo8[2u * lid + 1u] = bfr4(o);
    }
    if (lid < 128u) {
        var a = -1;
        if (win) {
            let w = i32(tile * 128u + lid);
            let blk = i32(P.a[1].w);
            let p = select(i32(pos) + 1, i32(P.a[3].x), blk > 0) - i32(P.a[1].z) + w;
            if (w < i32(P.a[1].z) + blk && p >= 0) { a = p % i32(P.a[1].y); }
        } else {
            let c = (tile - P.a[0].z) * 128u + lid;
            if (c < au(P.a[2].z + r)) { a = i32(au(P.a[2].y + r * P.a[2].w + c)); }
        }
        wat[lid] = a;
    }
    workgroupBarrier();
    let base = select(P.a[2].x, P.a[1].x, win);
    let scale = fp(P.a[3].z);
    let kk = lid >> 1u;
    let hp = (lid & 1u) * 2u;
    let ak = wat[kk];
    var s0 = 0.0;
    var s1 = 0.0;
    if (ak >= 0) {
        let at = base + u32(ak) * HO;
        let q0 = 2u * hp * HO;
        let q1 = q0 + 2u * HO;
        for (var i = 0u; i < HO; i++) {
            let w = S[at + i];
            let ke = ue(w);
            let ko = uo(w);
            s0 += dot(ke, wo8[q0 + 2u * i]) + dot(ko, wo8[q0 + 2u * i + 1u]);
            s1 += dot(ke, wo8[q1 + 2u * i]) + dot(ko, wo8[q1 + 2u * i + 1u]);
        }
        s0 *= scale;
        s1 *= scale;
    } else {
        s0 = NEG;
        s1 = NEG;
    }
    ws[hp * 128u + kk] = s0;
    ws[hp * 128u + 128u + kk] = s1;
    workgroupBarrier();
    if (lid < 4u) {
        var m = NEG;
        for (var i = 0u; i < 128u; i++) { m = max(m, ws[lid * 128u + i]); }
        wmx[lid] = m;
    }
    workgroupBarrier();
    for (var q = lid; q < 512u; q += 256u) {
        if (wat[q & 127u] >= 0) { ws[q] = exp(ws[q] - wmx[q >> 7u]); } else { ws[q] = 0.0; }
    }
    workgroupBarrier();
    let pw = 2u * HO + 1u;
    let part = P.a[0].y + ((r * NH + g) * P.a[0].w + tile) * pw;
    if (lid < hn) {
        var d = 0.0;
        for (var i = 0u; i < 128u; i++) { d += ws[lid * 128u + i]; }
        aset4(part + lid * P.a[0].w * pw, vec4<f32>(wmx[lid], d, 0.0, 0.0));
    }
    if (h < hn) {
        var e = vec4<f32>(0.0);
        var o = vec4<f32>(0.0);
        for (var i = 0u; i < 128u; i++) {
            let a = wat[i];
            if (a >= 0) {
                let w = S[base + u32(a) * HO + oc];
                let p = ws[h * 128u + i];
                e += p * ue(w);
                o += p * uo(w);
            }
        }
        let at = part + h * P.a[0].w * pw + 1u + 2u * oc;
        aset4(at, e);
        aset4(at + 1u, o);
    }
}

// The tiles of 4 heads of a row joined under the heads' sinks, the inverse
// rotation, bf16, act_quant when asked: the output projection's rows.
// a[0] = (parts, tiles, out, act_quant), a[1] = (sinks, rotation table). Grid (NH / 4, n).
@compute @workgroup_size(256)
fn merge(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = wid.x * 4u + lid / HO;
    let oc = lid % HO;
    let r = wid.y;
    let live = lid / HO < 4u && h < NH;
    var e = vec4<f32>(0.0);
    var o = vec4<f32>(0.0);
    if (live) {
        let nt = P.a[0].y;
        let pw = 2u * HO + 1u;
        let pr = P.a[0].x + (r * NH + h) * nt * pw;
        let sink = wf(P.a[1].x, P.a[1].y + (h >> 2u))[h & 3u];
        var m = sink;
        for (var t = 0u; t < nt; t++) { m = max(m, af4(pr + t * pw).x); }
        var den = exp(sink - m);
        for (var t = 0u; t < nt; t++) {
            let b = af4(pr + t * pw);
            if (b.y > 0.0) {
                let c = exp(b.x - m);
                den += c * b.y;
                e += c * af4(pr + t * pw + 1u + 2u * oc);
                o += c * af4(pr + t * pw + 2u + 2u * oc);
            }
        }
        e = e / den;
        o = o / den;
        if (oc >= HO - RQ) {
            let t = P.a[1].z + r * 2u * RQ;
            let q = oc - (HO - RQ);
            let e2 = rot_e(e, o, t, q, -1.0);
            o = rot_o(e, o, t, q, -1.0);
            e = e2;
        }
        e = bfr4(e);
        o = bfr4(o);
    }
    if (P.a[0].w != 0u) {
        wo8[2u * lid] = e;
        wo8[2u * lid + 1u] = o;
        workgroupBarrier();
        if (live) {
            let x = scale_exp(max(omax(lid & ~3u, 4u), 1e-4), 448.0);
            let dn = pow2i(-x);
            let up = pow2i(x);
            e = bfr4(e4m3q(e * dn) * up);
            o = bfr4(e4m3q(o * dn) * up);
        }
    }
    if (live) {
        let at = ((P.a[0].z + (r * NH + h) * HD) >> 2u) + 2u * oc;
        aset4(at, vec4<f32>(e.x, o.x, e.y, o.y));
        aset4(at + 1u, vec4<f32>(e.z, o.z, e.w, o.w));
    }
}

// ---- experts ----

var<workgroup> tkey: array<f32, 1024>;
var<workgroup> tsc: array<f32, 1024>;
var<workgroup> tbv: array<f32, 32>;
var<workgroup> tbi: array<u32, 32>;
var<workgroup> tpk: array<u32, 32>;
var<workgroup> tpw: array<f32, 32>;

// sqrt(softplus(l)), the small side by log1p's series
fn rscore(l: f32) -> f32 {
    if (l > 20.0) { return sqrt(l); }
    let x = exp(l);
    if (x < 0.1) { return sqrt(x * (1.0 - x * (0.5 - x * (0.33333334 - x * (0.25 - x * (0.2 - x * 0.16666667)))))); }
    return sqrt(log(1.0 + x));
}

// A row's k picks and weights, the shared expert behind them (weight 1).
// a[0] = (logits, E, k, places), a[1] = (weights, layer's place table, biases),
// a[2] = (flags, route scale, normed, stride), a[3].x = the picks' numbers. Grid n.
@compute @workgroup_size(256)
fn topk(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    let ne = P.a[0].y;
    let k = P.a[0].z;
    let sb = P.a[1].w * 4u + select(0u, ne, au(P.a[2].x + r) != 0u);
    for (var i = lid; i < ne; i += 256u) {
        let s = rscore(af(P.a[0].x + r * ne + i));
        tsc[i] = s;
        tkey[i] = s + fp(ww(P.a[1].z, sb + i));
    }
    workgroupBarrier();
    for (var j = 0u; j < k; j++) {
        if (lid < 32u) {
            var b = NEG;
            var bi = FULL;
            for (var i = lid; i < ne; i += 32u) {
                if (tkey[i] > b) {
                    b = tkey[i];
                    bi = i;
                }
            }
            tbv[lid] = b;
            tbi[lid] = bi;
        }
        workgroupBarrier();
        if (lid == 0u) {
            var b = NEG;
            var bi = FULL;
            for (var i = 0u; i < 32u; i++) {
                if (tbi[i] != FULL && (tbv[i] > b || (tbv[i] == b && tbi[i] < bi))) {
                    b = tbv[i];
                    bi = tbi[i];
                }
            }
            bi = min(bi, ne - 1u);
            tpk[j] = bi;
            tpw[j] = tsc[bi];
            tkey[bi] = NEG;
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        var tot = 0.0;
        for (var j = 0u; j < k; j++) { tot += tpw[j]; }
        let dn = select(1.0, tot + 1e-20, P.a[2].z != 0u);
        let st = r * P.a[2].w;
        for (var j = 0u; j < k; j++) {
            usetv(P.a[0].w + st + j, au(P.a[1].y + tpk[j]));
            usetv(P.a[3].x + st + j, tpk[j]);
            ufset(P.a[1].x + st + j, tpw[j] / dn * fp(P.a[2].y));
        }
        usetv(P.a[0].w + st + k, au(P.a[1].y + ne));
        ufset(P.a[1].x + st + k, 1.0);
    }
}

// An expert's place: its 4096-byte page in the segment, the segment (bit 20),
// q2tp gate/up (bit 28).
fn pl_seg(p: u32) -> u32 { return (p >> 20u) & 255u; }
fn pl_off(p: u32) -> u32 { return (p & 0xfffffu) << 8u; }
fn pl_kind(p: u32) -> u32 { return (p >> 28u) & 1u; }

// Four rows of an expert's gate and up, and bf16(weight silu(gate) up) with the
// reference's boundaries and clamps. a[0] = (x, places, weights, stride), a[1]
// = (activations, limit, experts a row). Grid (INTER / 4, experts a row, n).
@compute @workgroup_size(256)
fn gu(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let at = wid.z * P.a[0].w + wid.y;
    let p = au(P.a[0].y + at);
    let row = wid.x * 4u + ((lid >> 5u) & 3u);
    var a = 0.0;
    if (p != FULL && row < INTER) {
        let kind = pl_kind(p);
        let off = pl_off(p) + select(0u, select(GU16, GU162, kind == 1u), lid >= 128u);
        a = rdot(pl_seg(p), off, INTER, H, kind, row, lid & 31u, (P.a[0].x >> 2u) + wid.z * HF);
    }
    ws[lid] = a;
    workgroupBarrier();
    if (lid == 0u) {
        var g = bfr4(rows4(0u));
        var u = bfr4(rows4(128u));
        let lim = fp(P.a[1].y);
        if (lim > 0.0) {
            g = min(g, vec4<f32>(lim));
            u = clamp(u, vec4<f32>(-lim), vec4<f32>(lim));
        }
        aset4((P.a[1].x + (wid.z * P.a[1].z + wid.y) * INTER + row) >> 2u, bfr4(g / (vec4<f32>(1.0) + exp(-g)) * u * uf(P.a[0].z + at)));
    }
}

// Eight rows of an expert's down, bf16. a[0] = (activations, places, stride,
// out), a[1].x = experts a row. Grid (H / 8, experts a row, n).
@compute @workgroup_size(256)
fn dn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let p = au(P.a[0].y + wid.z * P.a[0].z + wid.y);
    let row = wid.x * 8u + (lid >> 5u);
    let e = wid.z * P.a[1].x + wid.y;
    var a = 0.0;
    if (p != FULL && row < H) {
        let off = pl_off(p) + 2u * select(GU16, GU162, pl_kind(p) == 1u);
        a = rdot(pl_seg(p), off, H, INTER, 0u, row, lid & 31u, (P.a[0].x + e * INTER) >> 2u);
    }
    ws[lid] = a;
    workgroupBarrier();
    if (lid < 2u) { aset4((P.a[0].w + e * H) / 4u + wid.x * 2u + lid, bfr4(rows4(lid * 128u))); }
}

// ---- the n-gram memory ----

// The memory onto a stream of a row: h[s] = bf16(h[s] + sigmoid(±sqrt|d|)
// value), d the normed product of stream and key under their weights; rows
// under the flag stay. a[0] = (streams, projected rows, flags), a[1] = (q
// weights, k weights), a[3].x = eps. Grid (NS, n).
@compute @workgroup_size(256)
fn engram(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let s = wid.x;
    let r = wid.y;
    let eps = fp(P.a[3].x);
    let h4 = (P.a[0].x >> 2u) + (r * NS + s) * HF;
    let y4 = (P.a[0].y >> 2u) + r * (NS + 1u) * HF;
    var hm = 0.0;
    var km = 0.0;
    var d = 0.0;
    for (var i = lid; i < HF; i += 256u) {
        let a = af4(h4 + i);
        let b = bfr4(af4(y4 + s * HF + i));
        hm += dot(a, a);
        km += dot(b, b);
        d += dot(a * b, wf(P.a[1].x, P.a[1].y + s * HF + i) * wf(P.a[1].z, P.a[1].w + s * HF + i));
    }
    hm = bsum(lid, hm);
    km = bsum(lid, km);
    d = bsum(lid, d);
    d = d * inverseSqrt(hm / f32(H) + eps) * inverseSqrt(km / f32(H) + eps) * inverseSqrt(f32(H));
    let root = sqrt(max(abs(d), 1e-6));
    let gate = sigm(select(root, -root, (bitcast<u32>(d) >> 31u) != 0u));
    if (au(P.a[0].z + r) == 0u) {
        for (var i = lid; i < HF; i += 256u) { aset4(h4 + i, bfr4(af4(h4 + i) + gate * bfr4(af4(y4 + NS * HF + i)))); }
    }
}

// ---- the drafter (DSpark): window-only blocks of the kernels above over a
// block of places, which all see each other (`attn`'s a[1].w)

// The streams' mean before a target layer, bf16, into column block j of the
// drafter's context rows. a[0] = (streams, rows, j, stride). Grid (H / 1024, n).
@compute @workgroup_size(256)
fn tap(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let i = wid.x * 256u + lid;
    if (i >= HF) { return; }
    let h4 = (P.a[0].x >> 2u) + wid.y * NS * HF + i;
    let m = (af4(h4) + af4(h4 + HF) + af4(h4 + 2u * HF) + af4(h4 + 3u * HF)) * 0.25;
    aset4(((P.a[0].y + wid.y * P.a[0].w) >> 2u) + P.a[0].z * HF + i, bfr4(m));
}

// Rows of H as bf16, RMS-normed. a[0] = (rows, out), a[1] = (norm), a[3].x = eps. Grid n.
@compute @workgroup_size(256)
fn rmsn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let y = (P.a[0].x >> 2u) + wid.x * HF;
    let x = (P.a[0].y >> 2u) + wid.x * HF;
    var ss = 0.0;
    for (var i = lid; i < HF; i += 256u) {
        let v = bfr4(af4(y + i));
        ss += dot(v, v);
    }
    let inv = inverseSqrt(bsum(lid, ss) / f32(H) + fp(P.a[3].x));
    for (var i = lid; i < HF; i += 256u) { aset4(x + i, bfr4(af4(y + i)) * inv * wf(P.a[1].x, P.a[1].y + i)); }
}

// The Markov head's input for a place: the row of the token before it.
// a[0] = (that token's number, out, rank), a[1] = (rows).
@compute @workgroup_size(256)
fn mkrow(@builtin(local_invocation_index) lid: u32) {
    let n = P.a[0].z >> 2u;
    if (lid < n) { aset4((P.a[0].y >> 2u) + lid, wf(P.a[1].x, P.a[1].y + au(P.a[0].x) * n + lid)); }
}

// A place's draft: the first argmax of its logits and the bias.
// a[0] = (logits, bias, how many, out).
var<workgroup> sco: array<u32, 256>;
@compute @workgroup_size(256)
fn pick(@builtin(local_invocation_index) lid: u32) {
    var b = NEG;
    var bi = FULL;
    let n = P.a[0].z >> 2u;
    for (var i = lid; i < n; i += 256u) {
        let v = af4((P.a[0].x >> 2u) + i) + af4((P.a[0].y >> 2u) + i);
        for (var k = 0u; k < 4u; k++) {
            if (v[k] > b) {
                b = v[k];
                bi = i * 4u + k;
            }
        }
    }
    tsc[lid] = b;
    sco[lid] = bi;
    workgroupBarrier();
    if (lid == 0u) {
        for (var i = 1u; i < 256u; i++) {
            if (tsc[i] > b || (tsc[i] == b && sco[i] < bi)) {
                b = tsc[i];
                bi = sco[i];
            }
        }
        usetv(P.a[0].w, bi);
    }
}

// How sure the drafter is of a place: sigmoid(W [fold of the streams ; the
// Markov row of the token before]). a[0] = (streams, dots, tokens, out), a[1] =
// (W, scales), a[2] = (Markov rows, rank), a[3] = (eps, hc eps). Grid (places).
@compute @workgroup_size(256)
fn conf(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    let h4 = (P.a[0].x >> 2u) + r * NS * HF;
    let p = pre4(P.a[0].y, r, P.a[1].z, P.a[1].w, fp(P.a[3].x), fp(P.a[3].y));
    let n = P.a[2].z >> 2u;
    var a = 0.0;
    for (var i = lid; i < HF; i += 256u) { a += dot(fold(h4, i, p), wf(P.a[1].x, P.a[1].y + i)); }
    if (lid < n) { a += dot(wf(P.a[2].x, P.a[2].y + au(P.a[0].z + r) * n + lid), wf(P.a[1].x, P.a[1].y + HF + lid)); }
    let t = bsum(lid, a);
    if (lid == 0u) { ufset(P.a[0].w + r, sigm(t)); }
}
