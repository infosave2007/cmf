// What Ling-3.3-flash (`ling3.rs`) has beside GLM-5.4 on wgpu, behind `glm_loop.wgsl`; the CUDA twin is the end of
// `gpu_cuda/glm_loop.cu`. Constants: XH (heads of a delta layer) of XK key and XV value channels, XT (rows of its convolutions),
// SEAT_W (16-byte words of a conversation's state, all layers together), XG and XGK (the experts' groups, and in how many of them a
// row chooses).
//
// What stands behind a conversation's last token and nowhere by position lies in `S` as f32, a seat's together. `sr` has four words a
// row in `U`: the seat of its conversation, the position behind its last row of the pass, its first row in the pass, how many it has.

const XC: u32 = XH * (2u * XK + XV);
const XC4: u32 = XC / 4u;
const XQ4: u32 = XH * XK / 4u;
const XK4: u32 = XK / 4u;
const XV4: u32 = XV / 4u;
const RD4: u32 = RD / 4u;
// a position of an unfinished block: its key, its gate, its angles
const RP4: u32 = 2u * ID4 + RD4;
// rows of the delta rule between two looks at the shared memory
const XB: u32 = 8u;

fn sf4(i: u32) -> vec4<f32> { return bitcast<vec4<f32>>(S[i]); }
fn sset4(i: u32, v: vec4<f32>) { S[i] = bitcast<vec4<u32>>(v); }
fn sigm4(x: vec4<f32>) -> vec4<f32> { return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-x)); }

var<workgroup> bm: array<vec4<f32>, ID4>;
var<workgroup> xk: array<vec4<f32>, XB * XK4>;
var<workgroup> xq: array<vec4<f32>, XB * XK4>;
var<workgroup> xg: array<vec4<f32>, XB * XK4>;
var<workgroup> xb: array<f32, XB>;
var<workgroup> xo: array<f32, XB * 64u>;
var<workgroup> xs: vec4<u32>;

// The groups outside the XGK whose two best are the most together leave the choice (`moe_topk`): the lower one of equals stays.
fn keep_groups(lid: u32) {
    let per = NE / XG;
    if (lid < XG) {
        var a = NEG;
        var b = NEG;
        for (var e = lid * per; e < (lid + 1u) * per; e++) {
            b = max(b, min(a, wvec[e]));
            a = max(a, wvec[e]);
        }
        sg_s[lid] = a + b;
    }
    workgroupBarrier();
    for (var e = lid; e < NE; e += 256u) {
        let g = e / per;
        var over = 0u;
        for (var j = 0u; j < XG; j++) { if (sg_s[j] > sg_s[g] || (sg_s[j] == sg_s[g] && j < g)) { over++; } }
        if (over >= XGK) { wvec[e] = NEG; }
    }
    workgroupBarrier();
}

// The key of every block that one of these rows completes: its positions' keys mixed channel by channel by softmax(gate + ape),
// layer-normed, turned to where its first position stands. Positions before the pass come from the ring. Grid (rows).
// P.a[0] = (keys4, gates4, ring, bank), P.a[1] = (norm's seg, w16, bias' seg, w16), P.a[2] = (ape's seg, w16, cs4, rows),
// P.a[3] = (sr).
@compute @workgroup_size(256)
fn gl_iblock(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = i32(wid.x);
    let sr = P.a[3].x + 4u * wid.x;
    let past = P.a[0].z + U[sr] * SEAT_W;
    let r0 = r - i32(BL - 1u);
    let head = i32(U[sr + 2u]);
    let p = pos_of(P.a[2].w, wid.x);
    var m = vec4<f32>();
    if (lid < ID4) {
        var den = vec4<f32>();
        var top = vec4<f32>(NEG);
        // twice over the few positions: the largest gate first
        for (var turn = 0u; turn < 2u; turn++) {
            for (var j = 0u; j < BL; j++) {
                let here = r0 + i32(j) >= head;
                let at = u32(max(r0 + i32(j), 0)) * ID4 + lid;
                var g = wf(P.a[2].x, P.a[2].y + j * ID4 + lid);
                var k = vec4<f32>();
                if (here) {
                    g += af4(P.a[0].y + at);
                    k = af4(P.a[0].x + at);
                } else {
                    g += sf4(past + j * RP4 + ID4 + lid);
                    k = sf4(past + j * RP4 + lid);
                }
                if (turn == 0u) {
                    top = max(top, g);
                } else {
                    let e = exp(g - top);
                    m += e * k;
                    den += e;
                }
            }
        }
        m /= den;
    }
    let mean = bsum(lid, dot(m, vec4<f32>(1.0))) / f32(ID);
    var d = vec4<f32>();
    if (lid < ID4) { d = m - vec4<f32>(mean); }
    let inv = inverseSqrt(bsum(lid, dot(d, d)) / f32(ID) + 1e-6);
    if (lid < ID4) {
        var v = d * inv * wf(P.a[1].x, P.a[1].y + lid) + wf(P.a[1].z, P.a[1].w + lid);
        if (lid < RD4) {
            var c = vec4<f32>();
            if (r0 >= head) { c = af4(P.a[2].z + u32(max(r0, 0)) * RD4 + lid); } else { c = sf4(past + 2u * ID4 + lid); }
            v = turn4(v, c);
        }
        bm[lid] = v;
    }
    workgroupBarrier();
    if (lid < ID8 && p % BL == BL - 1u) {
        S[P.a[0].w + (base_of(P.a[2].w, wid.x) + p / BL) * ID8 + lid] = pack8(bm[2u * lid], bm[2u * lid + 1u]);
    }
}

// The rows of a block that the pass leaves unfinished go into the ring, after `gl_iblock`. Grid (rows).
// P.a[0] = (keys4, gates4, ring, cs4), P.a[1] = (rows, sr).
@compute @workgroup_size(256)
fn gl_iring(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    let sr = P.a[1].y + 4u * r;
    let p = pos_of(P.a[1].x, r);
    if (p < U[sr + 1u] / BL * BL) { return; }
    let to = P.a[0].z + U[sr] * SEAT_W + (p % BL) * RP4;
    for (var e = lid; e < RP4; e += 256u) {
        if (e < ID4) { sset4(to + e, af4(P.a[0].x + r * ID4 + e)); }
        else if (e < 2u * ID4) { sset4(to + e, af4(P.a[0].y + r * ID4 + e - ID4)); }
        else { sset4(to + e, af4(P.a[0].w + r * RD4 + e - 2u * ID4)); }
    }
}

// The positions of the blocks a row has chosen, then those of the block it stands in (FULL: there is no such). Grid (rows).
// P.a[0] = (blocks_u, picks_u, counts_u, rows).
@compute @workgroup_size(256)
fn gl_ipick(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    if (U[P.a[0].z + r] == 0u) { return; }
    let out = P.a[0].y + r * PICKS;
    for (var q = lid; q < ITOPK; q += 256u) {
        let b = U[P.a[0].x + r * ITOPK + q] * BL;
        for (var e = 0u; e < BL; e++) { U[out + q * BL + e] = b + e; }
    }
    if (lid < BL - 1u) {
        let p = pos_of(P.a[0].w, r);
        let a = (p + 1u) / BL * BL + lid;
        U[out + ITOPK * BL + lid] = select(FULL, a, a <= p);
    }
}

// The counts of `gl_ipick`'s rows, after it. P.a[0] = (counts_u, n).
@compute @workgroup_size(256)
fn gl_icount(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < P.a[0].y) { if (U[P.a[0].x + g.x] != 0u) { U[P.a[0].x + g.x] = PICKS; } }
}

// Kimi delta attention (`linear_core::kda_step`). A row's channels are q | k | v.

// The convolution of a head's channels, SiLU, and the norms of q and k; a subgroup has 128 channels. What is before a conversation's
// first row comes from its ring. Grid (XC / 1024, rows). P.a[0] = (yc4, cq4, ring, sr), P.a[1] = (taps' seg, w16).
@compute @workgroup_size(256)
fn gl_kfront(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let c = wid.x * 256u + lid;
    let r = i32(wid.y);
    let sr = P.a[0].w + 4u * wid.y;
    let past = P.a[0].z + U[sr] * SEAT_W + c;
    let head = i32(U[sr + 2u]);
    var a = vec4<f32>();
    if (c < XC4) {
        a = af4(P.a[0].x + wid.y * XC4 + c) * wf(P.a[1].x, P.a[1].y + (XT - 1u) * XC4 + c);
        for (var j = 0u; j < XT - 1u; j++) {
            let s = r - i32(XT - 1u - j);
            let tap = wf(P.a[1].x, P.a[1].y + j * XC4 + c);
            if (s >= head) { a += tap * af4(P.a[0].x + u32(max(s, 0)) * XC4 + c); }
            else { a += tap * sf4(past + u32(max(i32(XT) - 1 + s - head, 0)) * XC4); }
        }
        a = siluf4(a);
    }
    let n = inverseSqrt(warp_sum(lid, dot(a, a)) + 1e-6);
    if (c >= XC4) { return; }
    if (c < XQ4) { a *= n * inverseSqrt(f32(XK)); } else if (c < 2u * XQ4) { a *= n; }
    aset4(P.a[0].y + wid.y * XC4 + c, a);
}

// The delta rule over the rows of some conversations: the state's channels decay by exp(lb sigmoid(exp(A) (f + dt))), beta =
// sigmoid(b), S += beta k (v - k S), o = q S. A workgroup has 64 columns of a head's state, four threads in a row a column of 128,
// 32 numbers each. Grid (XH XV / 64, conversations). `sg` has a conversation's seat, its first row, how many it has.
// P.a[0] = (cq4, yf4, yb4, o4), P.a[1] = (alog's seg, w16, dt's seg, w16), P.a[2] = (lb, states, sg).
fn kd_dot(a0: vec4<f32>, a1: vec4<f32>, b0: vec4<f32>, b1: vec4<f32>) -> f32 { return dot(a0, b0) + dot(a1, b1); }
@compute @workgroup_size(256)
fn gl_kscan(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    if (lid == 0u) { xs = vec4<u32>(U[P.a[2].z + 4u * wid.y], U[P.a[2].z + 4u * wid.y + 1u], U[P.a[2].z + 4u * wid.y + 2u], 0u); }
    let seg = workgroupUniformLoad(&xs);
    let first = seg.y;
    let n = seg.z;
    let quarter = lid & 3u;
    let col = lid >> 2u;
    let h = wid.x / (XV / 64u);
    let j = (wid.x % (XV / 64u)) * 64u + col;
    let at = P.a[2].y + seg.x * SEAT_W + (h * XV + j) * XK4 + quarter * 8u;
    var s0 = sf4(at);
    var s1 = sf4(at + 1u);
    var s2 = sf4(at + 2u);
    var s3 = sf4(at + 3u);
    var s4 = sf4(at + 4u);
    var s5 = sf4(at + 5u);
    var s6 = sf4(at + 6u);
    var s7 = sf4(at + 7u);
    let ea = exp(wf1(P.a[1].x, P.a[1].y, h));
    let lb = fp(P.a[2].x);
    let q0 = quarter * 8u;
    for (var t0 = 0u; t0 < n; t0 += XB) {
        let nn = min(n - t0, XB);
        for (var i = lid; i < XB * XK4; i += 256u) {
            let t = i / XK4;
            let e = i % XK4;
            if (t < nn) {
                let row = first + t0 + t;
                xq[i] = af4(P.a[0].x + row * XC4 + h * XK4 + e);
                xk[i] = af4(P.a[0].x + row * XC4 + XQ4 + h * XK4 + e);
                xg[i] = exp(lb * sigm4(ea * (af4(P.a[0].y + row * XQ4 + h * XK4 + e) + wf(P.a[1].z, P.a[1].w + h * XK4 + e))));
                if (e == 0u) { xb[t] = sigm(af(P.a[0].z * 4u + row * XH + h)); }
            }
        }
        workgroupBarrier();
        for (var t = 0u; t < nn; t++) {
            let e = t * XK4 + q0;
            let k0 = xk[e];
            let k1 = xk[e + 1u];
            let k2 = xk[e + 2u];
            let k3 = xk[e + 3u];
            let k4 = xk[e + 4u];
            let k5 = xk[e + 5u];
            let k6 = xk[e + 6u];
            let k7 = xk[e + 7u];
            s0 *= xg[e];
            s1 *= xg[e + 1u];
            s2 *= xg[e + 2u];
            s3 *= xg[e + 3u];
            s4 *= xg[e + 4u];
            s5 *= xg[e + 5u];
            s6 *= xg[e + 6u];
            s7 *= xg[e + 7u];
            let kv = quad_sum(lid, kd_dot(k0, k1, s0, s1) + kd_dot(k2, k3, s2, s3) + kd_dot(k4, k5, s4, s5) + kd_dot(k6, k7, s6, s7));
            let v = af((P.a[0].x + (first + t0 + t) * XC4 + 2u * XQ4 + h * XV4) * 4u + j);
            let d = (v - kv) * xb[t];
            s0 += k0 * d;
            s1 += k1 * d;
            s2 += k2 * d;
            s3 += k3 * d;
            s4 += k4 * d;
            s5 += k5 * d;
            s6 += k6 * d;
            s7 += k7 * d;
            let o = quad_sum(lid, kd_dot(xq[e], xq[e + 1u], s0, s1) + kd_dot(xq[e + 2u], xq[e + 3u], s2, s3) + kd_dot(xq[e + 4u], xq[e + 5u], s4, s5) + kd_dot(xq[e + 6u], xq[e + 7u], s6, s7));
            if (quarter == 0u) { xo[t * 64u + col] = o; }
        }
        workgroupBarrier();
        // whole vectors: two threads must not write into one
        for (var i = lid; i < nn * 16u; i += 256u) {
            let x = 4u * i;
            aset4(P.a[0].w + ((first + t0 + i / 16u) * XH + h) * XV4 + (wid.x % (XV / 64u)) * 16u + i % 16u, vec4<f32>(xo[x], xo[x + 1u], xo[x + 2u], xo[x + 3u]));
        }
        workgroupBarrier();
    }
    sset4(at, s0);
    sset4(at + 1u, s1);
    sset4(at + 2u, s2);
    sset4(at + 3u, s3);
    sset4(at + 4u, s4);
    sset4(at + 5u, s5);
    sset4(at + 6u, s6);
    sset4(at + 7u, s7);
}

// The last rows of a conversation's convolutions, for its next pass. Grid (XC / 1024, conversations).
// P.a[0] = (yc4, ring, sg).
@compute @workgroup_size(256)
fn gl_kring(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let c = wid.x * 256u + lid;
    if (c >= XC4) { return; }
    let sg = P.a[0].z + 4u * wid.y;
    let ring = P.a[0].y + U[sg] * SEAT_W + c;
    let first = U[sg + 1u];
    let n = U[sg + 2u];
    // in order: a row that moves up has been read before it is written over
    for (var j = 0u; j < XT - 1u; j++) {
        let s = i32(n) - i32(XT - 1u - j);
        var v = vec4<f32>();
        if (s >= 0) { v = af4(P.a[0].x + (first + u32(s)) * XC4 + c); } else { v = sf4(ring + (j + n) * XC4); }
        sset4(ring + j * XC4, v);
    }
}

// What the heads say, RMS-normed each, under the gate sigmoid(yg), in place; a subgroup has a head. Grid (XH / 8, rows).
// P.a[0] = (o4, yg4, norm's seg, w16), P.a[1].x = eps.
@compute @workgroup_size(256)
fn gl_kout(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = wid.x * 8u + (lid >> 5u);
    let e = lid & 31u;
    let at = (wid.y * XH + h) * XV4 + e;
    var v = vec4<f32>();
    if (h < XH && e < XV4) { v = af4(P.a[0].x + at); }
    let inv = inverseSqrt(warp_sum(lid, dot(v, v)) / f32(XV) + fp(P.a[1].x));
    if (h < XH && e < XV4) { aset4(P.a[0].x + at, v * inv * wf(P.a[0].z, P.a[0].w + e) * sigm4(af4(P.a[0].y + at))); }
}
