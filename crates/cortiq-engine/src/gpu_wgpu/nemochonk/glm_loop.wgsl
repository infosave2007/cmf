// GLM-5.4 (`glm_loop`) kernels on wgpu (Vulkan / DX12 / Metal), behind `stack.wgsl`. The semantics are `glm_loop.rs`'s host
// stack; the CUDA twin is `gpu_cuda/glm_loop.cu`. Everything a later token reads lies in `S` by position, as f16.
//
// Constants from `glm_loop.rs`: H (hidden), NH (heads), NP and RD (a head's plain and rotated channels), VD (a value's),
// LR (the keys' rank), QL (the queries'), NI x ID (the index heads), ITOPK (the keys it takes), BL (positions a key of it stands
// for), PICKS (positions a row then reads), MAPS (the heads' maps are f16 rows, no kv_b nibbles), INTER, NE, TOPK.

// a bank row: the normed latent, then the rotated key
const D: u32 = LR + RD;
const HK: u32 = NP + RD;
const HV: u32 = NP + VD;
const D8: u32 = D / 8u;
const ID4: u32 = ID / 4u;
const ID8: u32 = ID / 8u;
// keys a tile of the attention
const KT: u32 = 128u;
// positions an index workgroup scores
const IT: u32 = 32u;
const H4: u32 = H / 4u;

var<workgroup> kq: array<vec4<f32>, D>;
var<workgroup> sk: array<vec4<f32>, KT>;
var<workgroup> wend: u32;
var<workgroup> iq: array<vec4<f32>, NI * ID4>;
var<workgroup> ik: array<vec4<u32>, IT * ID8>;
var<workgroup> qp: array<vec4<f32>, 512>;
var<workgroup> mix: array<vec4<f32>, LR / 4u>;

// `rows` is where in `U` a call's rows are told, two words each: where its conversation's caches begin in `S`, and its
// position there (FULL: the row is not kept). The rows of a call may belong to several conversations.
fn base_of(rows: u32, r: u32) -> u32 { return U[rows + 2u * r]; }
fn pos_of(rows: u32, r: u32) -> u32 { return U[rows + 2u * r + 1u]; }
// the position behind the row's, the same for the whole workgroup
fn end_of(rows: u32, r: u32, lid: u32) -> u32 {
    if (lid == 0u) { wend = pos_of(rows, r) + 1u; }
    return workgroupUniformLoad(&wend);
}

// the keys the index has of a row's conversation: its complete blocks
fn keys_of(rows: u32, r: u32, lid: u32) -> u32 { return end_of(rows, r, lid) / BL; }

// Two rotary pairs turned by t = (cos, sin, cos, sin).
fn turn4(v: vec4<f32>, t: vec4<f32>) -> vec4<f32> {
    return v * t.xxzz + vec4<f32>(-v.y, v.x, -v.w, v.z) * t.yyww;
}
fn pack8(a: vec4<f32>, b: vec4<f32>) -> vec4<u32> {
    return vec4<u32>(pack2x16float(a.xy), pack2x16float(a.zw), pack2x16float(b.xy), pack2x16float(b.zw));
}
fn lo8(p: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y)); }
fn hi8(p: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(p.z), unpack2x16float(p.w)); }
fn nibs(w: u32) -> vec4<f32> {
    return vec4<f32>(vec4<u32>(w, w >> 4u, w >> 8u, w >> 12u) & vec4<u32>(15u)) - vec4<f32>(8.0);
}

// x[r] = norm(x[r] + add[r]) under a weight. Rows of d4 vec4.
// P.a[0] = (in4, in's stride, out4 or FULL, out's stride), P.a[1] = (d4, n, eps, add4 or FULL: the sum also goes back),
// P.a[2] = (weight's seg, w16).
@compute @workgroup_size(256)
fn gl_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let d4 = P.a[1].x;
    let x = P.a[0].x + wid.x * P.a[0].y;
    var ss = 0.0;
    for (var i = lid; i < d4; i += 256u) {
        var v = af4(x + i);
        if (P.a[1].w != FULL) {
            v += af4(P.a[1].w + wid.x * P.a[0].y + i);
            aset4(x + i, v);
        }
        ss += dot(v, v);
    }
    let inv = inverseSqrt(bsum(lid, ss) / f32(d4 * 4u) + fp(P.a[1].z));
    if (P.a[0].z == FULL) { return; }
    let o = P.a[0].z + wid.x * P.a[0].w;
    for (var i = lid; i < d4; i += 256u) {
        aset4(o + i, af4(x + i) * inv * wf(P.a[2].x, P.a[2].y + i));
    }
}

// h[r] += its picks' rows by their weights and the shared expert's row; then the next visit's norm.
// P.a[0] = (h4, y2_4, pwt_u, shared4), P.a[1] = (next's seg, w16, x4 or FULL, 0), P.a[2] = (eps).
@compute @workgroup_size(256)
fn gl_out(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    let h = P.a[0].x + r * H4;
    var ss = 0.0;
    for (var i = lid; i < H4; i += 256u) {
        var v = af4(P.a[0].w + r * H4 + i);
        for (var j = 0u; j < TOPK; j++) {
            v += fp(U[P.a[0].z + r * TOPK + j]) * af4(P.a[0].y + (r * TOPK + j) * H4 + i);
        }
        v += af4(h + i);
        aset4(h + i, v);
        ss += dot(v, v);
    }
    let inv = inverseSqrt(bsum(lid, ss) / f32(H) + fp(P.a[2].x));
    if (P.a[1].z == FULL) { return; }
    for (var i = lid; i < H4; i += 256u) {
        aset4(P.a[1].z + r * H4 + i, af4(h + i) * inv * wf(P.a[1].x, P.a[1].y + i));
    }
}

// A cycle's end: h = s + beta (h - s), beta = sigmoid(w . s / rms(s) + b), s the row at the cycle's start, which `more`
// makes the new h; then the next visit's norm.
// P.a[0] = (h4, start4, w's seg, w16), P.a[1] = (b, more, next's seg, w16), P.a[2] = (x4, eps).
@compute @workgroup_size(256)
fn gl_gate(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = P.a[0].x + wid.x * H4;
    let s = P.a[0].y + wid.x * H4;
    var ss = 0.0;
    var d = 0.0;
    for (var i = lid; i < H4; i += 256u) {
        let v = af4(s + i);
        ss += dot(v, v);
        d += dot(v, wf(P.a[0].z, P.a[0].w + i));
    }
    let m = bsum(lid, ss) / f32(H);
    let beta = sigm(bsum(lid, d) * inverseSqrt(m + 1.1920929e-7) + fp(P.a[1].x));
    ss = 0.0;
    for (var i = lid; i < H4; i += 256u) {
        let a = af4(s + i);
        let v = a + beta * (af4(h + i) - a);
        aset4(h + i, v);
        if (P.a[1].y != 0u) { aset4(s + i, v); }
        ss += dot(v, v);
    }
    let inv = inverseSqrt(bsum(lid, ss) / f32(H) + fp(P.a[2].y));
    for (var i = lid; i < H4; i += 256u) {
        aset4(P.a[2].x + wid.x * H4 + i, af4(h + i) * inv * wf(P.a[1].z, P.a[1].w + i));
    }
}

// out = silu(g) * u. P.a[0] = (g4, u4, out4, vec4s), P.a[1].x = the factors' limit.
@compute @workgroup_size(256)
fn gl_silu(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < P.a[0].w) { aset4(P.a[0].z + g.x, gated(af4(P.a[0].x + g.x), af4(P.a[0].y + g.x), fp(P.a[1].x))); }
}

// S[to..] = S[from..], n words: a conversation's caches, elsewhere. P.a[0] = (to, from, n).
@compute @workgroup_size(256)
fn gl_move(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < P.a[0].z) { S[P.a[0].x + g.x] = S[P.a[0].y + g.x]; }
}

// The keys and values of a row: the latent, normed, and the rotated key, into the bank.
// P.a[0] = (y4, norm's seg, w16, bank), P.a[1] = (rows, eps, cs4).
@compute @workgroup_size(256)
fn gl_bank(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let y = P.a[0].x + wid.x * (D / 4u);
    let pos = pos_of(P.a[1].x, wid.x);
    let o = P.a[0].w + (base_of(P.a[1].x, wid.x) + pos) * D8;
    var ss = 0.0;
    for (var i = lid; i < LR / 4u; i += 256u) { ss += dot(af4(y + i), af4(y + i)); }
    let inv = inverseSqrt(bsum(lid, ss) / f32(LR) + fp(P.a[1].y));
    if (pos == FULL) { return; }
    for (var i = lid; i < LR / 8u; i += 256u) {
        S[o + i] = pack8(af4(y + 2u * i) * inv * wf(P.a[0].y, P.a[0].z + 2u * i), af4(y + 2u * i + 1u) * inv * wf(P.a[0].y, P.a[0].z + 2u * i + 1u));
    }
    if (lid < RD / 8u) {
        let c = P.a[1].z + wid.x * (RD / 4u) + 2u * lid;
        let k = y + LR / 4u + 2u * lid;
        S[o + LR / 8u + lid] = pack8(turn4(af4(k), af4(c)), turn4(af4(k + 1u), af4(c + 1u)));
    }
}

// The index key of a row: layer norm, its first RD channels rotated.
// P.a[0] = (y4, weight's seg, w16, bias' seg), P.a[1] = (bias' w16, keys, rows, cs4).
@compute @workgroup_size(256)
fn gl_key(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let y = P.a[0].x + wid.x * ID4;
    var a = 0.0;
    if (lid < ID4) { a = dot(af4(y + lid), vec4<f32>(1.0)); }
    let m = vec4<f32>(bsum(lid, a) / f32(ID));
    a = 0.0;
    if (lid < ID4) { a = dot(af4(y + lid) - m, af4(y + lid) - m); }
    let inv = inverseSqrt(bsum(lid, a) / f32(ID) + 1e-6);
    let pos = pos_of(P.a[1].z, wid.x);
    if (lid < ID8 && pos != FULL) {
        var v0 = (af4(y + 2u * lid) - m) * inv * wf(P.a[0].y, P.a[0].z + 2u * lid) + wf(P.a[0].w, P.a[1].x + 2u * lid);
        var v1 = (af4(y + 2u * lid + 1u) - m) * inv * wf(P.a[0].y, P.a[0].z + 2u * lid + 1u) + wf(P.a[0].w, P.a[1].x + 2u * lid + 1u);
        if (lid < RD / 8u) {
            let c = P.a[1].w + wid.x * (RD / 4u) + 2u * lid;
            v0 = turn4(v0, af4(c));
            v1 = turn4(v1, af4(c + 1u));
        }
        S[P.a[1].y + (base_of(P.a[1].z, wid.x) + pos) * ID8 + lid] = pack8(v0, v1);
    }
}

// The index scores of a tile of 32 keys: the sum over the heads of w_h relu(q_h . k). Grid (keys / 32, n).
// P.a[0] = (q4, w_f, keys, scores_u), P.a[1] = (rows, cap, cs4).
@compute @workgroup_size(256)
fn gl_iscore(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.y;
    let t0 = wid.x * IT;
    let end = keys_of(P.a[1].x, r, lid);
    if (t0 >= end) { return; }
    let k0 = P.a[0].z + (base_of(P.a[1].x, r) + t0) * ID8;
    for (var i = lid; i < NI * ID4; i += 256u) {
        let e = i % ID4;
        var v = af4(P.a[0].x + r * NI * ID4 + i);
        if (e < RD / 4u) { v = turn4(v, af4(P.a[1].z + r * (RD / 4u) + e)); }
        iq[i] = v;
    }
    for (var i = lid; i < IT * ID8; i += 256u) {
        if (t0 + i / ID8 < end) { ik[i] = S[k0 + i]; }
    }
    let lane = lid & 31u;
    var w = 0.0;
    if (lane < NI) { w = af(P.a[0].y + r * NI_S + lane) * inverseSqrt(f32(ID)) * inverseSqrt(f32(NI)); }
    workgroupBarrier();
    for (var t = lid >> 5u; t < IT; t += 8u) {
        var a = 0.0;
        if (lane < NI && t0 + t < end) {
            for (var e = 0u; e < ID8; e++) {
                let k = ik[t * ID8 + e];
                a += dot(iq[lane * ID4 + 2u * e], lo8(k)) + dot(iq[lane * ID4 + 2u * e + 1u], hi8(k));
            }
            a = max(a, 0.0) * w;
        }
        let v = warp_sum(lid, a);
        // one zero: the order of the scores knows two
        if (lane == 0u && t0 + t < end) { U[P.a[0].w + r * P.a[1].y + t0 + t] = select(bitcast<u32>(v), 0u, v == 0.0); }
    }
}

// The queries against the latents: ql[r][h] = [q_h[:NP] through the keys' half of kv_b | q_h[NP:] rotated]. kv_b: a row's
// nibbles, 16 bytes a group of 32, and an f32 scale a group; with MAPS its rows as f16. Grid (NH, n): LR / 8 words of 8 columns, each in parts of the rows.
// P.a[0] = (q4, nibbles' seg, w16, scales' seg), P.a[1] = (scales' w16, cs4, ql4).
@compute @workgroup_size(256)
fn gl_qlat(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let words = LR / 8u;
    let parts = 256u / words;
    let per = (NP + parts - 1u) / parts;
    let w = lid % words;
    let p = lid / words;
    let head = wid.y * NH + wid.x;
    let q = (P.a[0].x + head * (HK / 4u)) * 4u;
    let o = P.a[1].z + head * (D / 4u);
    let base = wid.x * HV;
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    for (var d = p * per; d < min(NP, (p + 1u) * per); d++) {
        if (MAPS) {
            let x = wv(P.a[0].y, P.a[0].z + (base + d) * words + w);
            let v = af(q + d);
            a += lo8(x) * v;
            b += hi8(x) * v;
        } else {
            let x = ww(P.a[0].y, P.a[0].z * 4u + (base + d) * words + w);
            let s = wf1(P.a[0].w, P.a[1].x, (base + d) * (LR / 32u) + w / 4u) * af(q + d);
            a += nibs(x) * s;
            b += nibs(x >> 16u) * s;
        }
    }
    qp[p * words * 2u + w * 2u] = a;
    qp[p * words * 2u + w * 2u + 1u] = b;
    workgroupBarrier();
    for (var c = lid; c < LR / 4u; c += 256u) {
        var v = vec4<f32>(0.0);
        for (var e = 0u; e < parts; e++) { v += qp[e * words * 2u + c]; }
        aset4(o + c, v);
    }
    if (lid < RD / 4u) { aset4(o + LR / 4u + lid, turn4(af4((q + NP) / 4u + lid), af4(P.a[1].y + wid.y * (RD / 4u) + lid))); }
}

// A tile of 128 keys against 4 heads: `bank` at the picked positions (all of them while there are few), then, past `wt`
// tiles, `own` over the last `win`. part[r][heads][tile] = the tile's largest scores, their sums of exp(s - max) and the
// weighted latents, 4 heads a vec4. Grid (NH / 4, n, tiles).
// P.a[0] = (ql4, bank, own, part4), P.a[1] = (picks_u, counts_u, rows, tiles), P.a[2] = (wt, win, scale).
fn heads4(x: vec4<u32>, q0: vec4<f32>, q1: vec4<f32>, q2: vec4<f32>, q3: vec4<f32>, q4: vec4<f32>, q5: vec4<f32>, q6: vec4<f32>, q7: vec4<f32>) -> vec4<f32> {
    let l = lo8(x);
    let h = hi8(x);
    return q0 * l.x + q1 * l.y + q2 * l.z + q3 * l.w + q4 * h.x + q5 * h.y + q6 * h.z + q7 * h.w;
}
fn at_bank(base: u32, a: u32, e: u32) -> vec4<u32> {
    if (a == FULL) { return vec4<u32>(); }
    return S[base + a * D8 + e];
}
@compute @workgroup_size(256)
fn gl_attn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(subgroup_invocation_id) sid: u32) {//sid
    let r = wid.y;
    let end = pos_of(P.a[1].z, r) + 1u;
    let wt = P.a[2].x;
    let win = P.a[2].y;
    let own = wid.z >= wt;
    let base = select(P.a[0].y, P.a[0].z, own) + base_of(P.a[1].z, r) * D8;
    let pr = P.a[0].w + ((r * (NH / 4u) + wid.x) * P.a[1].w + wid.z) * (LR + 2u);
    let q = (P.a[0].x + (r * NH + wid.x * 4u) * (D / 4u)) * 4u;
    let lane = lid & 31u;
    for (var c = lid; c < D; c += 256u) { kq[c] = vec4<f32>(af(q + c), af(q + D + c), af(q + 2u * D + c), af(q + 3u * D + c)); }
    if (lid < KT) {
        var a = FULL;
        if (own) {
            let c = (wid.z - wt) * KT + lid;
            if (c < win && end + c >= win) { a = end + c - win; }
        } else {
            let c = wid.z * KT + lid;
            let cnt = U[P.a[1].y + r];
            if (cnt == 0u) { a = select(FULL, c, c < end); } else if (c < cnt) { a = U[P.a[1].x + r * PICKS + c]; }
        }
        wi[lid] = a;
    }
    workgroupBarrier();
    let scale = fp(P.a[2].z);
    // a subgroup scores 8 keys at a time: the sums of all of them take little more than those of one
    for (var k = (lid >> 5u) * 8u; k < KT; k += 64u) {
        let a0 = wi[k];
        let a1 = wi[k + 1u];
        let a2 = wi[k + 2u];
        let a3 = wi[k + 3u];
        let a4 = wi[k + 4u];
        let a5 = wi[k + 5u];
        let a6 = wi[k + 6u];
        let a7 = wi[k + 7u];
        var v0 = vec4<f32>();
        var v1 = v0;
        var v2 = v0;
        var v3 = v0;
        var v4 = v0;
        var v5 = v0;
        var v6 = v0;
        var v7 = v0;
        for (var e = lane; e < D8; e += 32u) {
            let c = e * 8u;
            let q0 = kq[c];
            let q1 = kq[c + 1u];
            let q2 = kq[c + 2u];
            let q3 = kq[c + 3u];
            let q4 = kq[c + 4u];
            let q5 = kq[c + 5u];
            let q6 = kq[c + 6u];
            let q7 = kq[c + 7u];
            let x0 = at_bank(base, a0, e);
            let x1 = at_bank(base, a1, e);
            let x2 = at_bank(base, a2, e);
            let x3 = at_bank(base, a3, e);
            let x4 = at_bank(base, a4, e);
            let x5 = at_bank(base, a5, e);
            let x6 = at_bank(base, a6, e);
            let x7 = at_bank(base, a7, e);
            v0 += heads4(x0, q0, q1, q2, q3, q4, q5, q6, q7);
            v1 += heads4(x1, q0, q1, q2, q3, q4, q5, q6, q7);
            v2 += heads4(x2, q0, q1, q2, q3, q4, q5, q6, q7);
            v3 += heads4(x3, q0, q1, q2, q3, q4, q5, q6, q7);
            v4 += heads4(x4, q0, q1, q2, q3, q4, q5, q6, q7);
            v5 += heads4(x5, q0, q1, q2, q3, q4, q5, q6, q7);
            v6 += heads4(x6, q0, q1, q2, q3, q4, q5, q6, q7);
            v7 += heads4(x7, q0, q1, q2, q3, q4, q5, q6, q7);
        }
        let v = crossed(lid, sid, v0, v1, v2, v3, v4, v5, v6, v7);
        let to = k + (sid >> 2u);
        if ((sid & 3u) == 0u) { sk[to] = select(vec4<f32>(NEG), v * scale, wi[to] != FULL); }
    }
    workgroupBarrier();
    var m = vec4<f32>(NEG);
    if (lid < KT) { m = sk[lid]; }
    m = bmax4(lid, m);
    var d = vec4<f32>(0.0);
    if (lid < KT) {
        if (wi[lid] != FULL) { d = exp(sk[lid] - m); }
        sk[lid] = d;
    }
    d = bsum4(lid, d);
    if (lid == 0u) {
        aset4(pr, m);
        aset4(pr + 1u, d);
    }
    if (SG) {
        // the latents: 8 channels a subgroup, a key a thread
        let w0 = sk[lane];
        let w1 = sk[lane + 32u];
        let w2 = sk[lane + 64u];
        let w3 = sk[lane + 96u];
        let k0 = wi[lane];
        let k1 = wi[lane + 32u];
        let k2 = wi[lane + 64u];
        let k3 = wi[lane + 96u];
        for (var c = lid >> 5u; c < LR / 8u; c += 8u) {
            let x0 = at_bank(base, k0, c);
            let x1 = at_bank(base, k1, c);
            let x2 = at_bank(base, k2, c);
            let x3 = at_bank(base, k3, c);
            let l0 = lo8(x0);
            let l1 = lo8(x1);
            let l2 = lo8(x2);
            let l3 = lo8(x3);
            let h0 = hi8(x0);
            let h1 = hi8(x1);
            let h2 = hi8(x2);
            let h3 = hi8(x3);
            let o = crossed(
                lid,
                sid,
                w0 * l0.x + w1 * l1.x + w2 * l2.x + w3 * l3.x,
                w0 * l0.y + w1 * l1.y + w2 * l2.y + w3 * l3.y,
                w0 * l0.z + w1 * l1.z + w2 * l2.z + w3 * l3.z,
                w0 * l0.w + w1 * l1.w + w2 * l2.w + w3 * l3.w,
                w0 * h0.x + w1 * h1.x + w2 * h2.x + w3 * h3.x,
                w0 * h0.y + w1 * h1.y + w2 * h2.y + w3 * h3.y,
                w0 * h0.z + w1 * h1.z + w2 * h2.z + w3 * h3.z,
                w0 * h0.w + w1 * h1.w + w2 * h2.w + w3 * h3.w,
            );
            if ((sid & 3u) == 0u) { aset4(pr + 2u + 8u * c + (sid >> 2u), o); }
        }
        return;
    }
    // the latents: a pair of channels a thread
    for (var c = lid; c < LR / 2u; c += 256u) {
        var o0 = vec4<f32>(0.0);
        var o1 = vec4<f32>(0.0);
        for (var k = 0u; k < KT; k++) {
            let a = wi[k];
            if (a != FULL) {
                let x = unpack2x16float(S[base + a * D8 + (c >> 2u)][c & 3u]);
                o0 += sk[k] * x.x;
                o1 += sk[k] * x.y;
            }
        }
        aset4(pr + 2u + 2u * c, o0);
        aset4(pr + 3u + 2u * c, o1);
    }
}

// The tiles of a head and row joined (64 at most), and the values' half of kv_b over the mix, under the heads' gate where there
// is one. Grid (NH, n), a thread a value's channel.
// P.a[0] = (part4, nibbles' seg, w16, scales' seg), P.a[1] = (scales' w16, out_f, tiles, gate_f or FULL).
@compute @workgroup_size(256)
fn gl_merge(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let nt = P.a[1].z;
    let pr = P.a[0].x + (wid.y * (NH / 4u) + wid.x / 4u) * nt * (LR + 2u);
    let h = wid.x & 3u;
    if (lid < nt) {
        ws[lid] = fp(A[pr + lid * (LR + 2u)][h]);
        ws[64u + lid] = fp(A[pr + lid * (LR + 2u) + 1u][h]);
    }
    workgroupBarrier();
    var m = NEG;
    for (var t = 0u; t < nt; t++) { m = max(m, ws[t]); }
    var den = 0.0;
    for (var t = 0u; t < nt; t++) { den += exp(ws[t] - m) * ws[64u + t]; }
    for (var c = lid; c < LR / 4u; c += 256u) {
        var a = vec4<f32>(0.0);
        for (var t = 0u; t < nt; t++) {
            if (ws[64u + t] > 0.0) {
                let p = pr + t * (LR + 2u) + 2u + 4u * c;
                a += exp(ws[t] - m) * vec4<f32>(fp(A[p][h]), fp(A[p + 1u][h]), fp(A[p + 2u][h]), fp(A[p + 3u][h]));
            }
        }
        mix[c] = a / den;
    }
    workgroupBarrier();
    let out = P.a[1].y + (wid.y * NH + wid.x) * VD;
    var gate = 1.0;
    if (P.a[1].w != FULL) { gate = sigm(af(P.a[1].w + wid.y * NH + wid.x)); }
    for (var v = lid; v < VD; v += 256u) {
        let row = wid.x * HV + NP + v;
        var a = 0.0;
        if (MAPS) {
            for (var g = 0u; g < LR / 8u; g++) {
                let x = wv(P.a[0].y, P.a[0].z + row * (LR / 8u) + g);
                a += dot(lo8(x), mix[2u * g]) + dot(hi8(x), mix[2u * g + 1u]);
            }
        } else {
            for (var g = 0u; g < LR / 32u; g++) {
                let x = wv(P.a[0].y, P.a[0].z + row * (LR / 32u) + g);
                var t = 0.0;
                for (var j = 0u; j < 4u; j++) { t += dot(nibs(x[j]), mix[g * 8u + 2u * j]) + dot(nibs(x[j] >> 16u), mix[g * 8u + 2u * j + 1u]); }
                a += t * wf1(P.a[0].w, P.a[1].x, row * (LR / 32u) + g);
            }
        }
        ws[128u + v] = a * gate;
    }
    workgroupBarrier();
    // whole vectors: two threads must not write into one
    if (lid < VD / 4u) {
        let v = 128u + 4u * lid;
        aset4((out >> 2u) + lid, vec4<f32>(ws[v], ws[v + 1u], ws[v + 2u], ws[v + 3u]));
    }
}

// A matrix pass of the picked experts, any codec: gate and up (`which` 0) over the row's x into silu(gate) * up, or down over
// that. An expert whose table entry is FULL is the host's. Grid (rows / 8, n TOPK).
// P.a[0] = (x4, out4, pidx_u, tab_u), P.a[1] = (the factors' limit, which).
@compute @workgroup_size(256)
fn gl_exp(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let up = P.a[1].y == 0u;
    let entry = U[P.a[0].w + U[P.a[0].z + wid.y]];
    let held = entry != FULL;
    let all_rows = select(H, INTER, up);
    let cols = select(INTER, H, up);
    let rows = select(0u, all_rows, held);
    let seg = (entry >> 20u) & 0xFFu;
    let k1 = (entry >> 28u) & 3u;
    let step = mat_words16(k1, INTER, H);
    let b16 = (entry & 0xFFFFFu) * 256u + select(2u * step, 0u, up);
    let kind = select((entry >> 30u) & 3u, k1, up);
    let x4 = P.a[0].x + select(wid.y * (INTER / 4u), (wid.y / TOPK) * H4, up);
    let row = wid.x * 8u + (lid >> 5u);
    var a = 0.0;
    var b = 0.0;
    if (row < rows) {
        a = rdot(seg, b16, all_rows, cols, kind, row, lid & 31u, x4);
        if (up) { b = rdot(seg, b16 + step, all_rows, cols, kind, row, lid & 31u, x4); }
    }
    a = warp_sum(lid, a);
    b = warp_sum(lid, b);
    if (up) { a = gated(vec4<f32>(a), vec4<f32>(b), fp(P.a[1].x)).x; }
    if ((lid & 31u) == 0u) { ws[lid >> 5u] = a; }
    workgroupBarrier();
    // whole vectors: two threads must not write into one
    let at = wid.x * 2u + lid;
    if (lid < 2u && at * 4u < rows) {
        let v = 4u * lid;
        aset4(P.a[0].y + wid.y * (all_rows / 4u) + at, vec4<f32>(ws[v], ws[v + 1u], ws[v + 2u], ws[v + 3u]));
    }
}
