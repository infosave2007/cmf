// NVIDIA Nemotron Labs Dory 2.0 on wgpu (`gpu_wgpu/dory2.rs`; `dory2.rs` has the semantics): the stages between
// the matvecs. Upper-case words are the model's sizes, put in as numbers: HID columns of a row, NH query heads
// and NK key heads of HD, a DeltaProduct of HV value heads of SV and HK key heads of SK, GM steps, KC = 4 taps. A
// `4` behind a name counts vec4s. Rows of a call are `[row][...]`; a dispatch a conversation has the place of its
// rows in `pt`.

struct Pt {
    // rows first .. first + count of the call are this conversation's, from position pos on
    first: u32, count: u32, pos: u32,
    // its state stands in slot cur of `slots`; snap: every row's state goes to a slot of its own, (cur + 1 + row)
    cur: u32, slots: u32, snap: u32,
    // pieces of a value sum, keys a row of the score plane has room for
    ch: u32, ncap: u32,
    // a sealed conversation's K and V: `ns` rows that stay for good and behind them a ring of `ring` (0: not sealed),
    // whose first row has the position `base`; the window starts at position `ev`, and the `gone` rows before that
    // leave for the far field with this call
    ns: u32, ring: u32, base: u32, ev: u32, gone: u32, r0: u32, r1: u32, r2: u32,
};
@group(0) @binding(0) var<uniform> pt: Pt;
// rows of the score plane before this conversation's, where several have a dispatch together (`dory2.rs`, `joint`)
const ROW0: u32 = 0u;

fn silu4(x: vec4<f32>) -> vec4<f32> { return x / (1.0 + exp(-x)); }
fn sigm4(x: vec4<f32>) -> vec4<f32> { return 1.0 / (1.0 + exp(-x)); }

// ── h += o g, x = rms(h) a + b. A workgroup a row.
@group(0) @binding(1) var<storage, read_write> h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> o: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> g: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> x: array<vec4<f32>>;

@compute @workgroup_size(NL)
fn d2_norm(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let base = w.x * HID4;
    var s = 0.0;
    for (var e = lid; e < HID4; e += NL) {
        let v = h[base + e] + o[base + e] * g[e];
        h[base + e] = v;
        s += dot(v, v);
    }
    let r = inverseSqrt(rsumw(lid, s) / f32(HID) + EPS);
    for (var e = lid; e < HID4; e += NL) { x[base + e] = h[base + e] * r * a[e] + b[e]; }
}
@compute @workgroup_size(NL)
fn d2_norm0(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let base = w.x * HID4;
    var s = 0.0;
    for (var e = lid; e < HID4; e += NL) { s += dot(h[base + e], h[base + e]); }
    let r = inverseSqrt(rsumw(lid, s) / f32(HID) + EPS);
    for (var e = lid; e < HID4; e += NL) { x[base + e] = h[base + e] * r * a[e] + b[e]; }
}

// ── The adapter: its inner row times the pass's gate, and its output onto the layer's row.
@group(0) @binding(7) var<storage, read_write> ar: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> ag: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> au: array<vec4<f32>>;
@compute @workgroup_size(32)
fn d2_mulg(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < RANK4) { ar[id.y * RANK4 + id.x] *= ag[id.x]; }
}
@compute @workgroup_size(32)
fn d2_add(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < HID4) { x[id.y * HID4 + id.x] += au[id.y * HID4 + id.x]; }
}

// ── Into a pass of the loop. The first: the state starts as the input, h = x = 2 input. A later one: x = state +
// input for the update gate, h = rms(x) a + b + input m.
@group(0) @binding(10) var<storage, read_write> inp: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> st: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read> mx: array<vec4<f32>>;
@compute @workgroup_size(32)
fn d2_enter0(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= HID4) { return; }
    let i = id.y * HID4 + id.x;
    let v = h[i] + o[i];
    inp[i] = v;
    st[i] = v;
    x[i] = v + v;
    h[i] = v + v;
}
@compute @workgroup_size(NL)
fn d2_enter(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let base = w.x * HID4;
    var s = 0.0;
    for (var e = lid; e < HID4; e += NL) {
        let v = st[base + e] + inp[base + e];
        x[base + e] = v;
        s += dot(v, v);
    }
    let r = inverseSqrt(rsumw(lid, s) / f32(HID) + EPS);
    for (var e = lid; e < HID4; e += NL) { h[base + e] = x[base + e] * r * a[e] + b[e] + inp[base + e] * mx[e]; }
}

// ── Out of a pass: the last residual, then state += sigmoid(be + bias) alpha (h - state) exit; h is the state
// after the last one, and nobody reads it before the next one writes it.
@group(0) @binding(13) var<storage, read> be: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read> alpha: array<vec4<f32>>;
@group(0) @binding(16) var<storage, read> ex: array<vec4<f32>>;
@compute @workgroup_size(32)
fn d2_leave(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= HID4) { return; }
    let i = id.y * HID4 + e;
    let v = h[i] + o[i] * g[e];
    let s = st[i] + sigm4(be[i] + bias[e]) * alpha[e] * (v - st[i]) * ex[e];
    st[i] = s;
    h[i] = s;
}

// ── The MLP's squared ReLU, in place.
@group(0) @binding(17) var<storage, read_write> fu: array<vec4<f32>>;
@compute @workgroup_size(64)
fn d2_relu2(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= FFN4) { return; }
    let v = max(fu[id.y * FFN4 + id.x], vec4<f32>(0.0));
    fu[id.y * FFN4 + id.x] = v * v;
}

// ── The value heads' scalars of a row: the decays exp(fac softplus(a x + dt)), then the steps' sigmoids. W is
// bf16 `[HV (1 + GM)][HID]`. A workgroup four scalars.
@group(0) @binding(18) var<storage, read> xr: array<vec4<f32>>;
@group(0) @binding(19) var<storage, read> abw: array<vec4<u32>>;
@group(0) @binding(20) var<storage, read> fac: array<f32>;
@group(0) @binding(21) var<storage, read> dt: array<f32>;
@group(0) @binding(22) var<storage, read_write> ab: array<f32>;
fn ab_act(v: f32, r: u32) -> f32 {
    if (r >= HV) { return 1.0 / (1.0 + exp(-v)); }
    let y = v + dt[r];
    return exp(fac[r] * select(log(1.0 + exp(y)), y, y > 15.0));
}
fn bfa(w: vec4<u32>) -> vec4<f32> { return bitcast<vec4<f32>>(vec4<u32>(w.x << 16u, w.x & 0xFFFF0000u, w.y << 16u, w.y & 0xFFFF0000u)); }
fn bfb(w: vec4<u32>) -> vec4<f32> { return bitcast<vec4<f32>>(vec4<u32>(w.z << 16u, w.z & 0xFFFF0000u, w.w << 16u, w.w & 0xFFFF0000u)); }
@compute @workgroup_size(64)
fn d2_ab(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r0 = w.x * 4u;
    let base = w.y * HID4;
    var s = vec4<f32>(0.0);
    for (var e = lid; e < HID8; e += 64u) {
        let xa = xr[base + 2u * e];
        let xb = xr[base + 2u * e + 1u];
        let c0 = abw[r0 * HID8 + e];
        let c1 = abw[(r0 + 1u) * HID8 + e];
        let c2 = abw[(r0 + 2u) * HID8 + e];
        let c3 = abw[(r0 + 3u) * HID8 + e];
        s += vec4<f32>(dot(bfa(c0), xa) + dot(bfb(c0), xb), dot(bfa(c1), xa) + dot(bfb(c1), xb),
                       dot(bfa(c2), xa) + dot(bfb(c2), xb), dot(bfa(c3), xa) + dot(bfb(c3), xb));
    }
    let t = rsum4(lid, s);
    if (lid < 4u) { ab[w.y * NAB + r0 + lid] = ab_act(t[lid], r0 + lid); }
}
// The same of a GEMM's products, in place.
@compute @workgroup_size(32)
fn d2_abact(@builtin(global_invocation_id) id: vec3<u32>) { ab[id.y * NAB + id.x] = ab_act(ab[id.y * NAB + id.x], id.x); }

// ── The convolution's taps under silu, `mix [row][CH4]`: v of every step, k of every step, q. The rows before the
// call's stand in a ring of RNG behind the states; the call's last ones go there. A thread four channels.
@group(0) @binding(23) var<storage, read> yv: array<vec4<f32>>;
@group(0) @binding(24) var<storage, read> yk: array<vec4<f32>>;
@group(0) @binding(25) var<storage, read> yq: array<vec4<f32>>;
@group(0) @binding(26) var<storage, read> conv: array<vec4<f32>>;
@group(0) @binding(27) var<storage, read_write> rec: array<vec4<f32>>;
@group(0) @binding(28) var<storage, read_write> mixed: array<vec4<f32>>;
fn raw(row: u32, c: u32) -> vec4<f32> {
    if (c < GM * VD4) { return yv[row * GM * VD4 + c]; }
    let k = c - GM * VD4;
    if (k < GM * KD4) { return yk[row * GM * KD4 + k]; }
    return yq[row * KD4 + k - GM * KD4];
}
@compute @workgroup_size(32)
fn d2_taps(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    if (c >= CH4) { return; }
    let ring = pt.slots * S4 + c;
    var r0 = rec[ring + ((pt.pos + RNG - 3u) % RNG) * CH4];
    var r1 = rec[ring + ((pt.pos + RNG - 2u) % RNG) * CH4];
    var r2 = rec[ring + ((pt.pos + RNG - 1u) % RNG) * CH4];
    let w0 = conv[c];
    let w1 = conv[CH4 + c];
    let w2 = conv[2u * CH4 + c];
    let w3 = conv[3u * CH4 + c];
    for (var t = 0u; t < pt.count; t += 1u) {
        let r3 = raw(pt.first + t, c);
        mixed[(pt.first + t) * CH4 + c] = silu4(r0 * w0 + r1 * w1 + r2 * w2 + r3 * w3);
        r0 = r1;
        r1 = r2;
        r2 = r3;
        if (t + RNG >= pt.count) { rec[ring + ((pt.pos + t) % RNG) * CH4] = r3; }
    }
}

// ── The state through the call's rows: a thread a row of a value head, whose SK numbers nobody else reads. Keys
// and the query are put on their spheres here. y `[row][HV SV]` the read-outs.
@group(0) @binding(29) var<storage, read> mr: array<vec4<f32>>;
@group(0) @binding(30) var<storage, read> abr: array<f32>;
@group(0) @binding(31) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(32)
fn d2_scan(@builtin(global_invocation_id) id: vec3<u32>) {
    let r = id.x;
    if (r >= VD) { return; }
    let vh = r / SV;
    let kh = vh / (HV / HK);
    let at = pt.cur * S4 + r * SK4;
    //@each I SK4: var s{I} = rec[at + {I}u];
    for (var t = 0u; t < pt.count; t += 1u) {
        let m = (pt.first + t) * CH4;
        let ab0 = (pt.first + t) * NAB + vh;
        let d = abr[ab0];
        //@each I SK4: s{I} *= d;
        //@steps
        {
            let kb = m + GM * VD4 + {J}u * KD4 + kh * SK4;
            //@each I SK4: let k{I} = mr[kb + {I}u];
            var n = KEPS;
            var e = 0.0;
            //@each I SK4: n += dot(k{I}, k{I}); e += dot(s{I}, k{I});
            let w = abr[ab0 + (1u + {J}u) * HV] * (mr[m + {J}u * VD4 + r / 4u][r % 4u] - e * inverseSqrt(n)) * inverseSqrt(n);
            //@each I SK4: s{I} += w * k{I};
        }
        //@end
        {
            let kb = m + GM * VD4 + GM * KD4 + kh * SK4;
            //@each I SK4: let k{I} = mr[kb + {I}u];
            var n = KEPS;
            var e = 0.0;
            //@each I SK4: n += dot(k{I}, k{I}); e += dot(s{I}, k{I});
            y[(pt.first + t) * VD + r] = e * inverseSqrt(n * f32(SK));
        }
        if (pt.snap != 0u || t + 1u == pt.count) {
            let to = select(pt.cur, (pt.cur + 1u + t) % pt.slots, pt.snap != 0u) * S4 + r * SK4;
            //@each I SK4: rec[to + {I}u] = s{I};
        }
    }
}

// ── The read-out under silu(z), its norm over a key head's value heads: the output projection's row.
@group(0) @binding(32) var<storage, read> y4: array<vec4<f32>>;
@group(0) @binding(33) var<storage, read> yz: array<vec4<f32>>;
@group(0) @binding(34) var<storage, read> nw: array<vec4<f32>>;
@group(0) @binding(35) var<storage, read_write> z: array<vec4<f32>>;
@compute @workgroup_size(32)
fn d2_gout(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let c0 = w.x * GRP4;
    let base = w.y * VD4 + c0;
    var s = 0.0;
    for (var e = lid; e < GRP4; e += 32u) {
        let v = y4[base + e] * silu4(yz[base + e]);
        z[base + e] = v;
        s += dot(v, v);
    }
    let r = inverseSqrt(rsum32(lid, s) / f32(GRP4 * 4u) + EPS);
    for (var e = lid; e < GRP4; e += 32u) { z[base + e] = z[base + e] * r * nw[c0 + e]; }
}

// ── Attention without positions. K and V of the call's rows go to the conversation's slot as f16: V a row after
// another, K in blocks of 32 rows of a KV head, a word of all the rows after another, since the 32 lanes of a score
// read a row each.
@group(0) @binding(36) var<storage, read_write> kk: array<vec4<u32>>;
@group(0) @binding(37) var<storage, read_write> vv: array<vec4<u32>>;
fn kat(i: u32, kh: u32) -> u32 { return ((i / 32u) * NK + kh) * HD8 * 32u + i % 32u; }
fn halves(p: vec4<f32>, q: vec4<f32>) -> vec4<u32> {
    let m = vec4<f32>(65504.0);
    let u = clamp(p, -m, m);
    let v = clamp(q, -m, m);
    return vec4<u32>(pack2x16float(u.xy), pack2x16float(u.zw), pack2x16float(v.xy), pack2x16float(v.zw));
}
// Keys a row of the call looks through, the place of a position's row, and whether row z of the call sees the key there.
fn keys_of(p: Pt, z: u32) -> u32 {
    if (p.ring == 0u) { return p.pos + z + 1u; }
    return p.ns + min(p.pos + z + 1u - p.base, p.ring);
}
fn slot_of(p: Pt, at: u32) -> u32 {
    if (p.ring == 0u) { return at; }
    return p.ns + (at - p.base) % p.ring;
}
fn seen(p: Pt, i: u32, z: u32) -> bool {
    if (p.ring == 0u || i < p.ns) { return true; }
    return (i - p.ns + p.ring - (p.ev - p.base) % p.ring) % p.ring <= p.pos + z - p.ev;
}
@compute @workgroup_size(32)
fn d2_push(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= NK * HD8) { return; }
    let from_ = (pt.first + id.y) * NK * HD4 + 2u * e;
    let to = slot_of(pt, pt.pos + id.y);
    kk[kat(to, e / HD8) + e % HD8 * 32u] = halves(yk[from_], yk[from_ + 1u]);
    vv[to * NK * HD8 + e] = halves(yv[from_], yv[from_ + 1u]);
}

// A key of a KV head against its REP queries: a thread a key.
@group(0) @binding(38) var<storage, read> ak: array<vec4<u32>>;
@group(0) @binding(39) var<storage, read_write> sc: array<vec4<f32>>;
fn half4(a: u32, b: u32) -> vec4<f32> { return vec4<f32>(unpack2x16float(a), unpack2x16float(b)); }
fn hsum(v: vec4<f32>) -> f32 { return v.x + v.y + v.z + v.w; }
@compute @workgroup_size(32)
fn d2_score(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let row = pt.first + id.z;
    if (i >= keys_of(pt, id.z)) { return; }
    let to = ((ROW0 + id.z) * NK + id.y) * pt.ncap + i;
    if (!seen(pt, i, id.z)) {
        sc[to] = vec4<f32>(-1.0e30);
        return;
    }
    let q0 = (row * NH + id.y * REP) * HD4;
    let kb = kat(i, id.y);
    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    for (var e = 0u; e < HD8; e += 1u) {
        let w = ak[kb + e * 32u];
        let lo = half4(w.x, w.y);
        let hi = half4(w.z, w.w);
        let q = q0 + 2u * e;
        s0 += lo * yq[q] + hi * yq[q + 1u];
        s1 += lo * yq[q + HD4] + hi * yq[q + HD4 + 1u];
        s2 += lo * yq[q + 2u * HD4] + hi * yq[q + 2u * HD4 + 1u];
    }
    sc[to] = vec4<f32>(hsum(s0), hsum(s1), hsum(s2), 0.0) * SCALE;
}
@group(0) @binding(40) var<storage, read_write> sinv: array<vec4<f32>>;
// A sealed conversation's far field, behind its window: MK landmarks a KV head stand for all the rows that left. The
// words of a KV head: the key landmarks `[MK][HD4]`, the query landmarks `[REP][MK][HD4]`, the values' sums under
// them, the skeleton's inverse `[MK][MK]`, the sums' exponents and masses `[MK]` (the last three a vec4 for the heads).
const FQ: u32 = MK * HD4;
const FT: u32 = FQ + REP * MK * HD4;
const FM: u32 = FT + REP * MK * HD4;
const FX: u32 = FM + MK * MK;
const FZ: u32 = FX + MK;
const FB: u32 = FZ + MK;
// The rows that leave the window go into the sums. A group a landmark, a lane a vec4 of a head.
@group(0) @binding(52) var<storage, read_write> fw: array<vec4<f32>>;
@group(0) @binding(41) var<storage, read> av: array<vec4<u32>>;
@compute @workgroup_size(64)
fn d2_evict(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let kh = w.x / MK;
    let b = w.x % MK;
    let fb = kh * FB;
    let at = b * HD4 + lid;
    let on = lid < HD4;
    var top = fw[fb + FX + b];
    var mass = fw[fb + FZ + b];
    var q0 = vec4<f32>(0.0);
    var q1 = vec4<f32>(0.0);
    var q2 = vec4<f32>(0.0);
    var t0 = vec4<f32>(0.0);
    var t1 = vec4<f32>(0.0);
    var t2 = vec4<f32>(0.0);
    if (on) {
        q0 = fw[fb + FQ + at];
        q1 = fw[fb + FQ + MK * HD4 + at];
        q2 = fw[fb + FQ + 2u * MK * HD4 + at];
        t0 = fw[fb + FT + at];
        t1 = fw[fb + FT + MK * HD4 + at];
        t2 = fw[fb + FT + 2u * MK * HD4 + at];
    }
    for (var j = 0u; j < pt.gone; j += 1u) {
        let i = slot_of(pt, pt.ev - pt.gone + j);
        var l = vec4<f32>(0.0);
        var v = vec4<f32>(0.0);
        if (on) {
            let kw = ak[kat(i, kh) + lid / 2u * 32u];
            let vw = av[(i * NK + kh) * HD8 + lid / 2u];
            let hi = lid % 2u == 1u;
            let k = select(half4(kw.x, kw.y), half4(kw.z, kw.w), hi);
            v = select(half4(vw.x, vw.y), half4(vw.z, vw.w), hi);
            l = vec4<f32>(dot(q0, k), dot(q1, k), dot(q2, k), 0.0);
        }
        l = rsum4(lid, l) * SCALE;
        let m = max(top, l);
        let r = exp(top - m);
        let e = exp(l - m);
        mass = mass * r + e;
        t0 = t0 * r.x + v * e.x;
        t1 = t1 * r.y + v * e.y;
        t2 = t2 * r.z + v * e.z;
        top = m;
    }
    if (on) {
        fw[fb + FT + at] = t0;
        fw[fb + FT + MK * HD4 + at] = t1;
        fw[fb + FT + 2u * MK * HD4 + at] = t2;
    }
    if (lid == 0u) {
        fw[fb + FX + b] = top;
        fw[fb + FZ + b] = mass;
    }
}
// What the landmarks weigh for a row's REP queries: the weights, and the exponents they stand under.
@group(0) @binding(53) var<storage, read_write> fg: array<vec4<f32>>;
@group(0) @binding(54) var<storage, read> fr: array<vec4<f32>>;
var<workgroup> fh: array<vec4<f32>, MK>;
@compute @workgroup_size(MK)
fn d2_far(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let q0 = ((pt.first + w.y) * NH + w.x * REP) * HD4;
    let fb = w.x * FB;
    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    for (var e = 0u; e < HD4; e += 1u) {
        let k = fr[fb + lid * HD4 + e];
        s0 += k * yq[q0 + e];
        s1 += k * yq[q0 + HD4 + e];
        s2 += k * yq[q0 + 2u * HD4 + e];
    }
    fh[lid] = vec4<f32>(hsum(s0), hsum(s1), hsum(s2), 0.0) * SCALE;
    workgroupBarrier();
    var f = fh[0];
    for (var a_ = 1u; a_ < MK; a_ += 1u) { f = max(f, fh[a_]); }
    var u = vec4<f32>(0.0);
    for (var a_ = 0u; a_ < MK; a_ += 1u) { u += exp(fh[a_] - f) * fr[fb + FM + a_ * MK + lid]; }
    let to = ((ROW0 + w.y) * NK + w.x) * 2u * MK + lid;
    fg[to] = u;
    fg[to + MK] = f + fr[fb + FX + lid];
}
//@twice
@compute @workgroup_size(64)
fn d2_soft{F}(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let n = keys_of(pt, w.y);
    let sb = ((ROW0 + w.y) * NK + w.x) * pt.ncap;
    var m = vec4<f32>(-1.0e30);
    // four keys a turn: a lane waits for them at once
    for (var i = lid; i < n; i += 256u) {
        let s0 = sc[sb + i];
        let s1 = sc[sb + i + 64u];
        let s2 = sc[sb + i + 128u];
        let s3 = sc[sb + i + 192u];
        m = max(m, s0);
        if (i + 64u < n) { m = max(m, s1); }
        if (i + 128u < n) { m = max(m, s2); }
        if (i + 192u < n) { m = max(m, s3); }
    }
    //@far let fa = ((ROW0 + w.y) * NK + w.x) * 2u * MK + lid;
    //@far if (lid < MK) { m = max(m, fg[fa + MK]); }
    let mx_ = rmax4(lid, m);
    var den = vec4<f32>(0.0);
    for (var i = lid; i < n; i += 256u) {
        let s0 = exp(sc[sb + i] - mx_);
        let s1 = exp(sc[sb + i + 64u] - mx_);
        let s2 = exp(sc[sb + i + 128u] - mx_);
        let s3 = exp(sc[sb + i + 192u] - mx_);
        sc[sb + i] = s0;
        sc[sb + i + 64u] = s1;
        sc[sb + i + 128u] = s2;
        sc[sb + i + 192u] = s3;
        den += s0;
        if (i + 64u < n) { den += s1; }
        if (i + 128u < n) { den += s2; }
        if (i + 192u < n) { den += s3; }
    }
    //@far var gain = vec4<f32>(0.0);
    //@far if (lid < MK) { gain = fg[fa] * exp(fg[fa + MK] - mx_); }
    //@far let fz = w.x * FB + FZ + min(lid, MK - 1u);
    //@far let fd = rsum4(lid, gain * fr[fz]);
    // a skeleton that gives a negative mass is of no use to this row
    //@far let good = select(vec4<f32>(0.0), vec4<f32>(1.0), fd >= vec4<f32>(0.0));
    //@far if (lid < MK) { fg[fa] = gain * good; }
    //@far if (lid == 0u) { den += fd * good; }
    let total = rsum4(lid, den);
    if (lid == 0u) { sinv[(pt.first + w.y) * NK + w.x] = 1.0 / max(total, vec4<f32>(1.0e-30)); }
}
//@end
// The value sums in `pt.ch` pieces over the keys: a thread two vec4s of a head.
@group(0) @binding(42) var<storage, read> sr: array<vec4<f32>>;
@group(0) @binding(43) var<storage, read_write> pz: array<vec4<f32>>;
@compute @workgroup_size(32)
fn d2_sum(@builtin(global_invocation_id) id: vec3<u32>) {
    let d = id.x % HD8;
    let ch = (id.x / HD8) % pt.ch;
    let kh = id.x / (HD8 * pt.ch);
    if (kh >= NK) { return; }
    let n = keys_of(pt, id.y);
    let per = (n + pt.ch - 1u) / pt.ch;
    let sb = ((ROW0 + id.y) * NK + kh) * pt.ncap;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var b0 = vec4<f32>(0.0);
    var b1 = vec4<f32>(0.0);
    var b2 = vec4<f32>(0.0);
    let last = min((ch + 1u) * per, n);
    for (var i = ch * per; i < last; i += 1u) {
        let s = sr[sb + i];
        let w = av[(i * NK + kh) * HD8 + d];
        let lo = half4(w.x, w.y);
        let hi = half4(w.z, w.w);
        a0 += s.x * lo;
        a1 += s.y * lo;
        a2 += s.z * lo;
        b0 += s.x * hi;
        b1 += s.y * hi;
        b2 += s.z * hi;
    }
    let at = ((((ROW0 + id.y) * NK + kh) * PCH + ch) * REP) * HD4 + 2u * d;
    pz[at] = a0;
    pz[at + 1u] = b0;
    pz[at + HD4] = a1;
    pz[at + HD4 + 1u] = b1;
    pz[at + 2u * HD4] = a2;
    pz[at + 2u * HD4 + 1u] = b2;
}
// The pieces added and divided by the softmax's sum: the output projection's row.
@group(0) @binding(44) var<storage, read> pr: array<vec4<f32>>;
@group(0) @binding(45) var<storage, read> si: array<vec4<f32>>;
//@twice
@compute @workgroup_size(32)
fn d2_fin{F}(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= NH * HD4) { return; }
    let row = pt.first + id.y;
    let hi = e / HD4;
    let kh = hi / REP;
    var acc = vec4<f32>(0.0);
    for (var ch = 0u; ch < pt.ch; ch += 1u) { acc += pr[((((ROW0 + id.y) * NK + kh) * PCH + ch) * REP + hi % REP) * HD4 + e % HD4]; }
    //@far let fa = ((ROW0 + id.y) * NK + kh) * 2u * MK;
    //@far let ft = kh * FB + FT + hi % REP * MK * HD4 + e % HD4;
    //@far for (var b_ = 0u; b_ < MK; b_ += 1u) { acc += fg[fa + b_][hi % REP] * fr[ft + b_ * HD4]; }
    z[row * NH * HD4 + e] = acc * si[row * NK + kh][hi % REP];
}
//@end
// The last row of a call, for the head.
@compute @workgroup_size(32)
fn d2_last(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < HID4) { z[id.x] = xr[(pt.first + pt.count - 1u) * HID4 + id.x]; }
}

// x for the matrix units: f16 under the call's scale and a matrix's column field, zeros after its last row.
@group(0) @binding(46) var<uniform> hp: vec4<u32>;
@group(0) @binding(47) var<storage, read> hx: array<vec4<f32>>;
@group(0) @binding(48) var<storage, read> hf: array<vec4<f32>>;
@group(0) @binding(49) var<storage, read> hs: array<f32>;
@group(0) @binding(50) var<storage, read_write> hy: array<vec4<u32>>;
@compute @workgroup_size(64)
fn d2_half(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= hp.x) { return; }
    let i = id.y * hp.x + e;
    if (id.y >= hp.y) {
        hy[i] = vec4<u32>(0u);
        return;
    }
    let s = select(1.0, hs[0], hs[0] > 0.0);
    hy[i] = halves(hx[2u * i] * hf[2u * e] * s, hx[2u * i + 1u] * hf[2u * e + 1u] * s);
}

// The queries on f16, for `d2_flash`.
@group(0) @binding(51) var<storage, read_write> qf: array<vec4<u32>>;
@compute @workgroup_size(32)
fn d2_qhalf(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= NH * HD8) { return; }
    let i = id.y * NH * HD8 + e;
    qf[i] = halves(yq[2u * i], yq[2u * i + 1u]);
}

// One row in eight of the queries on f16, for the seal's landmarks.
@group(0) @binding(55) var<storage, read_write> qt: array<vec4<u32>>;
@compute @workgroup_size(32)
fn d2_qtr(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    let at = (pt.pos + 7u) / 8u + id.y;
    if (e >= NH * HD8 || at * 8u >= pt.pos + pt.count) { return; }
    let i = (pt.first + at * 8u - pt.pos) * NH * HD8 + e;
    qt[at * NH * HD8 + e] = halves(yq[2u * i], yq[2u * i + 1u]);
}
