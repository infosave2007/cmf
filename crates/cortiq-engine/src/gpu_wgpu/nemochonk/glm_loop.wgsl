// GLM-5.4 (`glm_loop`) kernels on wgpu (Vulkan / DX12 / Metal), behind `stack.wgsl`. The semantics are `glm_loop.rs`'s host
// stack; the CUDA twin is `gpu_cuda/glm_loop.cu`. Everything a later token reads lies in `S` by position, as f16.
//
// Constants from `glm_loop.rs`: H (hidden), NH (heads), NP and RD (a head's plain and rotated channels), VD (a value's),
// LR (the keys' rank), QL (the queries'), NI x ID (the index heads), ITOPK, INTER, NE, TOPK.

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
var<workgroup> iq: array<vec4<f32>, NI * ID4>;
var<workgroup> ik: array<vec4<u32>, IT * ID8>;
var<workgroup> qp: array<vec4<f32>, 512>;
var<workgroup> mix: array<vec4<f32>, LR / 4u>;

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

// out = silu(g) * u. P.a[0] = (g4, u4, out4, vec4s).
@compute @workgroup_size(256)
fn gl_silu(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < P.a[0].w) { aset4(P.a[0].z + g.x, siluf4(af4(P.a[0].x + g.x)) * af4(P.a[0].y + g.x)); }
}

// The keys and values of a row: the latent, normed, and the rotated key, into the bank.
// P.a[0] = (y4, norm's seg, w16, bank), P.a[1] = (pos0, eps, cs4).
@compute @workgroup_size(256)
fn gl_bank(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let y = P.a[0].x + wid.x * (D / 4u);
    let o = P.a[0].w + (P.a[1].x + wid.x) * D8;
    var ss = 0.0;
    for (var i = lid; i < LR / 4u; i += 256u) { ss += dot(af4(y + i), af4(y + i)); }
    let inv = inverseSqrt(bsum(lid, ss) / f32(LR) + fp(P.a[1].y));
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
// P.a[0] = (y4, weight's seg, w16, bias' seg), P.a[1] = (bias' w16, keys, pos0, cs4).
@compute @workgroup_size(256)
fn gl_key(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let y = P.a[0].x + wid.x * ID4;
    var a = 0.0;
    if (lid < ID4) { a = dot(af4(y + lid), vec4<f32>(1.0)); }
    let m = vec4<f32>(bsum(lid, a) / f32(ID));
    a = 0.0;
    if (lid < ID4) { a = dot(af4(y + lid) - m, af4(y + lid) - m); }
    let inv = inverseSqrt(bsum(lid, a) / f32(ID) + 1e-6);
    if (lid < ID8) {
        var v0 = (af4(y + 2u * lid) - m) * inv * wf(P.a[0].y, P.a[0].z + 2u * lid) + wf(P.a[0].w, P.a[1].x + 2u * lid);
        var v1 = (af4(y + 2u * lid + 1u) - m) * inv * wf(P.a[0].y, P.a[0].z + 2u * lid + 1u) + wf(P.a[0].w, P.a[1].x + 2u * lid + 1u);
        if (lid < RD / 8u) {
            let c = P.a[1].w + wid.x * (RD / 4u) + 2u * lid;
            v0 = turn4(v0, af4(c));
            v1 = turn4(v1, af4(c + 1u));
        }
        S[P.a[1].y + (P.a[1].z + wid.x) * ID8 + lid] = pack8(v0, v1);
    }
}

// The index scores of a tile of 32 positions: the sum over the heads of w_h relu(q_h . k). Grid (positions / 32, n).
// P.a[0] = (q4, w_f, keys, scores_u), P.a[1] = (pos0, cap, cs4).
@compute @workgroup_size(256)
fn gl_iscore(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.y;
    let t0 = wid.x * IT;
    let end = P.a[1].x + r + 1u;
    if (t0 >= end) { return; }
    for (var i = lid; i < NI * ID4; i += 256u) {
        let e = i % ID4;
        var v = af4(P.a[0].x + r * NI * ID4 + i);
        if (e < RD / 4u) { v = turn4(v, af4(P.a[1].z + r * (RD / 4u) + e)); }
        iq[i] = v;
    }
    for (var i = lid; i < IT * ID8; i += 256u) {
        if (t0 + i / ID8 < end) { ik[i] = S[P.a[0].z + t0 * ID8 + i]; }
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
// nibbles, 16 bytes a group of 32, and an f32 scale a group. Grid (NH, n): LR / 8 words of 8 columns, each in parts of the rows.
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
        let x = ww(P.a[0].y, P.a[0].z * 4u + (base + d) * words + w);
        let s = wf1(P.a[0].w, P.a[1].x, (base + d) * (LR / 32u) + w / 4u) * af(q + d);
        a += nibs(x) * s;
        b += nibs(x >> 16u) * s;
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
// P.a[0] = (ql4, bank, own, part4), P.a[1] = (picks_u, counts_u, pos0, tiles), P.a[2] = (wt, win, scale).
@compute @workgroup_size(256)
fn gl_attn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.y;
    let end = P.a[1].z + r + 1u;
    let wt = P.a[2].x;
    let win = P.a[2].y;
    let own = wid.z >= wt;
    let base = select(P.a[0].y, P.a[0].z, own);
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
            if (cnt == 0u) { a = select(FULL, c, c < end); } else if (c < cnt) { a = U[P.a[1].x + r * ITOPK + c]; }
        }
        wi[lid] = a;
    }
    workgroupBarrier();
    let scale = fp(P.a[2].z);
    for (var k = lid >> 5u; k < KT; k += 8u) {
        let a = wi[k];
        var v = vec4<f32>(0.0);
        if (a != FULL) {
            for (var e = lane; e < D8; e += 32u) {
                let x = S[base + a * D8 + e];
                let l = lo8(x);
                let h = hi8(x);
                let c = e * 8u;
                v += kq[c] * l.x + kq[c + 1u] * l.y + kq[c + 2u] * l.z + kq[c + 3u] * l.w
                   + kq[c + 4u] * h.x + kq[c + 5u] * h.y + kq[c + 6u] * h.z + kq[c + 7u] * h.w;
            }
        }
        v = warp_sum4(lid, v);
        if (lane == 0u) { sk[k] = select(vec4<f32>(NEG), v * scale, a != FULL); }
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
        for (var c = lid >> 5u; c < LR / 8u; c += 8u) {
            // no array: one that is indexed leaves the registers
            var o0 = vec4<f32>(0.0);
            var o1 = o0;
            var o2 = o0;
            var o3 = o0;
            var o4 = o0;
            var o5 = o0;
            var o6 = o0;
            var o7 = o0;
            for (var k = lane; k < KT; k += 32u) {
                let a = wi[k];
                if (a != FULL) {
                    let x = S[base + a * D8 + c];
                    let l = lo8(x);
                    let h = hi8(x);
                    let w = sk[k];
                    o0 += w * l.x;
                    o1 += w * l.y;
                    o2 += w * l.z;
                    o3 += w * l.w;
                    o4 += w * h.x;
                    o5 += w * h.y;
                    o6 += w * h.z;
                    o7 += w * h.w;
                }
            }
            o0 = warp_sum4(lid, o0);
            o1 = warp_sum4(lid, o1);
            o2 = warp_sum4(lid, o2);
            o3 = warp_sum4(lid, o3);
            o4 = warp_sum4(lid, o4);
            o5 = warp_sum4(lid, o5);
            o6 = warp_sum4(lid, o6);
            o7 = warp_sum4(lid, o7);
            if (lane == 0u) {
                let at = pr + 2u + 8u * c;
                aset4(at, o0);
                aset4(at + 1u, o1);
                aset4(at + 2u, o2);
                aset4(at + 3u, o3);
                aset4(at + 4u, o4);
                aset4(at + 5u, o5);
                aset4(at + 6u, o6);
                aset4(at + 7u, o7);
            }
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

// The tiles of a head and row joined (64 at most), and the values' half of kv_b over the mix. Grid (NH, n), a thread a
// value's channel. P.a[0] = (part4, nibbles' seg, w16, scales' seg), P.a[1] = (scales' w16, out_f, tiles).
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
    for (var v = lid; v < VD; v += 256u) {
        let row = wid.x * HV + NP + v;
        var a = 0.0;
        for (var g = 0u; g < LR / 32u; g++) {
            let x = wv(P.a[0].y, P.a[0].z + row * (LR / 32u) + g);
            var t = 0.0;
            for (var j = 0u; j < 4u; j++) { t += dot(nibs(x[j]), mix[g * 8u + 2u * j]) + dot(nibs(x[j] >> 16u), mix[g * 8u + 2u * j + 1u]); }
            a += t * wf1(P.a[0].w, P.a[1].x, row * (LR / 32u) + g);
        }
        ws[128u + v] = a;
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
// P.a[0] = (x4, out4, pidx_u, tab_u), P.a[1].x = which.
@compute @workgroup_size(256)
fn gl_exp(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let up = P.a[1].x == 0u;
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
    if (up) { a = siluf(a) * b; }
    if ((lid & 31u) == 0u) { ws[lid >> 5u] = a; }
    workgroupBarrier();
    // whole vectors: two threads must not write into one
    let at = wid.x * 2u + lid;
    if (lid < 2u && at * 4u < rows) {
        let v = 4u * lid;
        aset4(P.a[0].y + wid.y * (all_rows / 4u) + at, vec4<f32>(ws[v], ws[v + 1u], ws[v + 2u], ws[v + 3u]));
    }
}
