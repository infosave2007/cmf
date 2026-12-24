// NVIDIA Nemotron Labs Dory 2.0 on Metal, the twin of `gpu_wgpu/dory2.wgsl` (which has the comments): the buffers
// of a kernel stand in the order of `dory2_dev`'s pair lists.
#include <metal_stdlib>
using namespace metal;

struct Pt { uint first, count, pos, cur, slots, snap, ch, ncap, ns, ring, base, ev, gone, r0, r1, r2; };

static inline float4 silu4(float4 x) { return x / (1.0f + exp(-x)); }
static inline float4 sigm4(float4 x) { return 1.0f / (1.0f + exp(-x)); }

kernel void d2_norm(device float4* h [[buffer(0)]], device const float4* o [[buffer(1)]], device const float4* g [[buffer(2)]],
                    device const float4* a [[buffer(3)]], device const float4* b [[buffer(4)]], device float4* x [[buffer(5)]],
                    uint3 w [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                    uint sgn [[simdgroups_per_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]], threadgroup float* red [[threadgroup(0)]])
{
    const uint base = w.x * HID4;
    float s = 0.0f;
    for (uint e = lid; e < HID4; e += 64) {
        const float4 v = h[base + e] + o[base + e] * g[e];
        h[base + e] = v;
        s += dot(v, v);
    }
    red[sgi] = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0.0f;
    for (uint i = 0; i < sgn; i++) s += red[i];
    const float r = rsqrt(s / float(HID) + EPS);
    for (uint e = lid; e < HID4; e += 64) x[base + e] = h[base + e] * r * a[e] + b[e];
}
kernel void d2_norm0(device const float4* h [[buffer(0)]], device const float4* a [[buffer(1)]], device const float4* b [[buffer(2)]],
                     device float4* x [[buffer(3)]], uint3 w [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                     uint sgn [[simdgroups_per_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]], threadgroup float* red [[threadgroup(0)]])
{
    const uint base = w.x * HID4;
    float s = 0.0f;
    for (uint e = lid; e < HID4; e += 64) s += dot(h[base + e], h[base + e]);
    red[sgi] = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0.0f;
    for (uint i = 0; i < sgn; i++) s += red[i];
    const float r = rsqrt(s / float(HID) + EPS);
    for (uint e = lid; e < HID4; e += 64) x[base + e] = h[base + e] * r * a[e] + b[e];
}

kernel void d2_mulg(device float4* ar [[buffer(0)]], device const float4* ag [[buffer(1)]], uint3 id [[thread_position_in_grid]])
{
    if (id.x < RANK4) ar[id.y * RANK4 + id.x] *= ag[id.x];
}
kernel void d2_add(device float4* x [[buffer(0)]], device const float4* au [[buffer(1)]], uint3 id [[thread_position_in_grid]])
{
    if (id.x < HID4) x[id.y * HID4 + id.x] += au[id.y * HID4 + id.x];
}

kernel void d2_enter0(device float4* h [[buffer(0)]], device const float4* o [[buffer(1)]], device float4* inp [[buffer(2)]],
                      device float4* st [[buffer(3)]], device float4* x [[buffer(4)]], uint3 id [[thread_position_in_grid]])
{
    if (id.x >= HID4) return;
    const uint i = id.y * HID4 + id.x;
    const float4 v = h[i] + o[i];
    inp[i] = v;
    st[i] = v;
    x[i] = v + v;
    h[i] = v + v;
}
kernel void d2_enter(device float4* h [[buffer(0)]], device const float4* a [[buffer(1)]], device const float4* b [[buffer(2)]],
                     device float4* x [[buffer(3)]], device const float4* inp [[buffer(4)]], device const float4* st [[buffer(5)]],
                     device const float4* mx [[buffer(6)]], uint3 w [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                     uint sgn [[simdgroups_per_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]], threadgroup float* red [[threadgroup(0)]])
{
    const uint base = w.x * HID4;
    float s = 0.0f;
    for (uint e = lid; e < HID4; e += 64) {
        const float4 v = st[base + e] + inp[base + e];
        x[base + e] = v;
        s += dot(v, v);
    }
    red[sgi] = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0.0f;
    for (uint i = 0; i < sgn; i++) s += red[i];
    const float r = rsqrt(s / float(HID) + EPS);
    for (uint e = lid; e < HID4; e += 64) h[base + e] = x[base + e] * r * a[e] + b[e] + inp[base + e] * mx[e];
}

kernel void d2_leave(device float4* h [[buffer(0)]], device const float4* o [[buffer(1)]], device const float4* g [[buffer(2)]],
                     device float4* st [[buffer(3)]], device const float4* be [[buffer(4)]], device const float4* bias [[buffer(5)]],
                     device const float4* alpha [[buffer(6)]], device const float4* ex [[buffer(7)]], uint3 id [[thread_position_in_grid]])
{
    const uint e = id.x;
    if (e >= HID4) return;
    const uint i = id.y * HID4 + e;
    const float4 v = h[i] + o[i] * g[e];
    const float4 s = st[i] + sigm4(be[i] + bias[e]) * alpha[e] * (v - st[i]) * ex[e];
    st[i] = s;
    h[i] = s;
}

kernel void d2_relu2(device float4* fu [[buffer(0)]], uint3 id [[thread_position_in_grid]])
{
    if (id.x >= FFN4) return;
    const float4 v = max(fu[id.y * FFN4 + id.x], 0.0f);
    fu[id.y * FFN4 + id.x] = v * v;
}

static inline float4 bf4(ushort4 w) { return as_type<float4>(uint4(w) << 16); }
kernel void d2_ab(device const float4* xr [[buffer(0)]], device const ushort4* abw [[buffer(1)]], device const float* fac [[buffer(2)]],
                  device const float* dt [[buffer(3)]], device float* ab [[buffer(4)]], uint3 w [[threadgroup_position_in_grid]],
                  uint lid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                  uint sgn [[simdgroups_per_threadgroup]], threadgroup float4* red [[threadgroup(0)]])
{
    const uint r0 = w.x * 4, base = w.y * HID4;
    float4 s = 0.0f;
    for (uint e = lid; e < HID4; e += 64) {
        const float4 v = xr[base + e];
        s += float4(dot(bf4(abw[r0 * HID4 + e]), v), dot(bf4(abw[(r0 + 1) * HID4 + e]), v), dot(bf4(abw[(r0 + 2) * HID4 + e]), v),
                    dot(bf4(abw[(r0 + 3) * HID4 + e]), v));
    }
    red[sgi] = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid >= 4) return;
    float4 t = 0.0f;
    for (uint i = 0; i < sgn; i++) t += red[i];
    const uint r = r0 + lid;
    const float v = t[lid];
    if (r < HV) {
        const float y = v + dt[r];
        ab[w.y * NAB + r] = exp(fac[r] * (y > 15.0f ? y : log(1.0f + exp(y))));
    } else {
        ab[w.y * NAB + r] = 1.0f / (1.0f + exp(-v));
    }
}

static inline float4 raw_(device const float4* yv, device const float4* yk, device const float4* yq, uint row, uint c)
{
    if (c < GM * VD4) return yv[row * GM * VD4 + c];
    const uint k = c - GM * VD4;
    if (k < GM * KD4) return yk[row * GM * KD4 + k];
    return yq[row * KD4 + k - GM * KD4];
}
kernel void d2_taps(constant Pt& pt [[buffer(0)]], device const float4* yv [[buffer(1)]], device const float4* yk [[buffer(2)]],
                    device const float4* yq [[buffer(3)]], device const float4* conv [[buffer(4)]], device float4* rec [[buffer(5)]],
                    device float4* mixed [[buffer(6)]], uint3 id [[thread_position_in_grid]])
{
    const uint c = id.x;
    if (c >= CH4) return;
    device float4* ring = rec + pt.slots * S4 + c;
    float4 r0 = ring[((pt.pos + RNG - 3) % RNG) * CH4];
    float4 r1 = ring[((pt.pos + RNG - 2) % RNG) * CH4];
    float4 r2 = ring[((pt.pos + RNG - 1) % RNG) * CH4];
    const float4 w0 = conv[c], w1 = conv[CH4 + c], w2 = conv[2 * CH4 + c], w3 = conv[3 * CH4 + c];
    for (uint t = 0; t < pt.count; t++) {
        const float4 r3 = raw_(yv, yk, yq, pt.first + t, c);
        mixed[(pt.first + t) * CH4 + c] = silu4(r0 * w0 + r1 * w1 + r2 * w2 + r3 * w3);
        r0 = r1;
        r1 = r2;
        r2 = r3;
        if (t + RNG >= pt.count) ring[((pt.pos + t) % RNG) * CH4] = r3;
    }
}

kernel void d2_scan(constant Pt& pt [[buffer(0)]], device float4* rec [[buffer(1)]], device const float4* mr [[buffer(2)]],
                    device const float* abr [[buffer(3)]], device float* y [[buffer(4)]], uint3 id [[thread_position_in_grid]])
{
    const uint r = id.x;
    if (r >= VD) return;
    const uint vh = r / SV, kh = vh / (HV / HK), at = pt.cur * S4 + r * SK4;
    //@each I SK4: float4 s{I} = rec[at + {I}];
    for (uint t = 0; t < pt.count; t++) {
        const uint m = (pt.first + t) * CH4, ab0 = (pt.first + t) * NAB + vh;
        const float d = abr[ab0];
        //@each I SK4: s{I} *= d;
        //@steps
        {
            device const float4* kb = mr + m + GM * VD4 + {J} * KD4 + kh * SK4;
            //@each I SK4: const float4 k{I} = kb[{I}];
            float n = KEPS, e = 0.0f;
            //@each I SK4: n += dot(k{I}, k{I}); e += dot(s{I}, k{I});
            const float i = rsqrt(n), w = abr[ab0 + (1 + {J}) * HV] * (((device const float*)(mr + m + {J} * VD4))[r] - e * i) * i;
            //@each I SK4: s{I} += w * k{I};
        }
        //@end
        {
            device const float4* kb = mr + m + GM * VD4 + GM * KD4 + kh * SK4;
            //@each I SK4: const float4 k{I} = kb[{I}];
            float n = KEPS, e = 0.0f;
            //@each I SK4: n += dot(k{I}, k{I}); e += dot(s{I}, k{I});
            y[(pt.first + t) * VD + r] = e * rsqrt(n * float(SK));
        }
        if (pt.snap != 0 || t + 1 == pt.count) {
            const uint to = (pt.snap != 0 ? (pt.cur + 1 + t) % pt.slots : pt.cur) * S4 + r * SK4;
            //@each I SK4: rec[to + {I}] = s{I};
        }
    }
}

kernel void d2_gout(device const float4* y4 [[buffer(0)]], device const float4* yz [[buffer(1)]], device const float4* nw [[buffer(2)]],
                    device float4* z [[buffer(3)]], uint3 w [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    const uint c0 = w.x * GRP4, base = w.y * VD4 + c0;
    float s = 0.0f;
    float4 v[GRP4 / 32 + 1];
    uint i = 0;
    for (uint e = lid; e < GRP4; e += 32, i++) {
        v[i] = y4[base + e] * silu4(yz[base + e]);
        s += dot(v[i], v[i]);
    }
    const float r = rsqrt(simd_sum(s) / float(GRP4 * 4) + EPS);
    i = 0;
    for (uint e = lid; e < GRP4; e += 32, i++) z[base + e] = v[i] * r * nw[c0 + e];
}

static inline uint keys_of(constant Pt& p, uint z)
{
    return p.ring == 0 ? p.pos + z + 1 : p.ns + min(p.pos + z + 1 - p.base, p.ring);
}
static inline uint slot_of(constant Pt& p, uint at) { return p.ring == 0 ? at : p.ns + (at - p.base) % p.ring; }
static inline bool seen(constant Pt& p, uint i, uint z)
{
    return p.ring == 0 || i < p.ns || (i - p.ns + p.ring - (p.ev - p.base) % p.ring) % p.ring <= p.pos + z - p.ev;
}
static inline half4 h4_(float4 v) { return half4(clamp(v, -65504.0f, 65504.0f)); }
kernel void d2_push(constant Pt& pt [[buffer(0)]], device const float4* yk [[buffer(1)]], device const float4* yv [[buffer(2)]],
                    device half4* kk [[buffer(3)]], device half4* vv [[buffer(4)]], uint3 id [[thread_position_in_grid]])
{
    if (id.x >= NK * HD8) return;
    const uint from = (pt.first + id.y) * NK * HD4 + 2 * id.x, to = slot_of(pt, pt.pos + id.y) * NK * HD4 + 2 * id.x;
    kk[to] = h4_(yk[from]);
    kk[to + 1] = h4_(yk[from + 1]);
    vv[to] = h4_(yv[from]);
    vv[to + 1] = h4_(yv[from + 1]);
}

static inline float hs_(float4 v) { return v.x + v.y + v.z + v.w; }
kernel void d2_score(constant Pt& pt [[buffer(0)]], device const float4* yq [[buffer(1)]], device const half4* ak [[buffer(2)]],
                     device float4* sc [[buffer(3)]], uint3 id [[thread_position_in_grid]])
{
    const uint i = id.x, row = pt.first + id.z;
    if (i >= keys_of(pt, id.z)) return;
    device float4* to = sc + (id.z * NK + id.y) * pt.ncap + i;
    if (!seen(pt, i, id.z)) {
        *to = -1.0e30f;
        return;
    }
    device const float4* q = yq + (row * NH + id.y * REP) * HD4;
    device const half4* k = ak + (i * NK + id.y) * HD4;
    float4 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (uint e = 0; e < HD4; e++) {
        const float4 w = float4(k[e]);
        s0 += w * q[e];
        s1 += w * q[HD4 + e];
        s2 += w * q[2 * HD4 + e];
    }
    *to = float4(hs_(s0), hs_(s1), hs_(s2), 0.0f) * SCALE;
}

// The far field of a sealed conversation (the layout: `gpu_wgpu/dory2.wgsl`).
constant uint FQ = MK * HD4;
constant uint FT = FQ + REP * MK * HD4;
constant uint FM = FT + REP * MK * HD4;
constant uint FX = FM + MK * MK;
constant uint FZ = FX + MK;
constant uint FB = FZ + MK;
kernel void d2_evict(constant Pt& pt [[buffer(0)]], device const half4* ak [[buffer(1)]], device const half4* av [[buffer(2)]],
                     device float4* fw [[buffer(3)]], uint3 w [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    // a SIMD group a landmark, a lane a vec4 of a head (HD4 = 32, `Metal::kernels`)
    const uint kh = w.x / MK, b = w.x % MK, at = b * HD4 + lid;
    device float4* f = fw + kh * FB;
    float4 top = f[FX + b], mass = f[FZ + b];
    float4 q[REP], t[REP];
    for (uint h = 0; h < REP; h++) {
        q[h] = f[FQ + h * MK * HD4 + at];
        t[h] = f[FT + h * MK * HD4 + at];
    }
    for (uint j = 0; j < pt.gone; j++) {
        const uint i = slot_of(pt, pt.ev - pt.gone + j);
        const float4 k = float4(ak[(i * NK + kh) * HD4 + lid]), v = float4(av[(i * NK + kh) * HD4 + lid]);
        const float4 l = simd_sum(float4(dot(q[0], k), dot(q[1], k), dot(q[2], k), 0.0f)) * SCALE;
        const float4 m = max(top, l), r = exp(top - m), e = exp(l - m);
        mass = mass * r + e;
        for (uint h = 0; h < REP; h++) t[h] = t[h] * r[h] + v * e[h];
        top = m;
    }
    for (uint h = 0; h < REP; h++) f[FT + h * MK * HD4 + at] = t[h];
    if (lid == 0) {
        f[FX + b] = top;
        f[FZ + b] = mass;
    }
}
kernel void d2_far(constant Pt& pt [[buffer(0)]], device const float4* yq [[buffer(1)]], device float4* fg [[buffer(2)]],
                   device const float4* fr [[buffer(3)]], uint3 w [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    device const float4* q = yq + ((pt.first + w.y) * NH + w.x * REP) * HD4;
    device const float4* f = fr + w.x * FB;
    float4 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (uint e = 0; e < HD4; e++) {
        const float4 k = f[lid * HD4 + e];
        s0 += k * q[e];
        s1 += k * q[HD4 + e];
        s2 += k * q[2 * HD4 + e];
    }
    const float4 s = float4(hs_(s0), hs_(s1), hs_(s2), 0.0f) * SCALE;
    const float4 top = simd_max(s), x = exp(s - top);
    float4 u = 0.0f;
    for (uint a = 0; a < MK; a++) u += simd_broadcast(x, a) * f[FM + a * MK + lid];
    device float4* to = fg + (w.y * NK + w.x) * 2 * MK + lid;
    to[0] = u;
    to[MK] = top + f[FX + lid];
}
//@twice
kernel void d2_soft{F}(constant Pt& pt [[buffer(0)]], device float4* sc [[buffer(1)]], device float4* sinv [[buffer(2)]],
                    //@far device float4* fg [[buffer(3)]], device const float4* fr [[buffer(4)]],
                    uint3 w [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                    uint sgn [[simdgroups_per_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]], threadgroup float4* red [[threadgroup(0)]])
{
    const uint n = keys_of(pt, w.y);
    device float4* s = sc + (w.y * NK + w.x) * pt.ncap;
    float4 m = -1.0e30f;
    for (uint i = lid; i < n; i += 64) m = max(m, s[i]);
    //@far device float4* u = fg + (w.y * NK + w.x) * 2 * MK + lid;
    //@far if (lid < MK) m = max(m, u[MK]);
    red[sgi] = simd_max(m);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = red[0];
    for (uint i = 1; i < sgn; i++) m = max(m, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 den = 0.0f;
    for (uint i = lid; i < n; i += 64) {
        const float4 e = exp(s[i] - m);
        s[i] = e;
        den += e;
    }
    // the landmarks are the first SIMD group's: a skeleton that gives a negative mass is of no use to this row
    //@far if (sgi == 0) {
    //@far     const float4 gain = lid < MK ? u[0] * exp(u[MK] - m) : 0.0f;
    //@far     const float4 fd = simd_sum(lid < MK ? gain * fr[w.x * FB + FZ + lid] : 0.0f), good = select(float4(0.0f), float4(1.0f), fd >= 0.0f);
    //@far     if (lid < MK) u[0] = gain * good;
    //@far     if (lid == 0) den += fd * good;
    //@far }
    red[sgi] = simd_sum(den);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid != 0) return;
    den = 0.0f;
    for (uint i = 0; i < sgn; i++) den += red[i];
    sinv[(pt.first + w.y) * NK + w.x] = 1.0f / max(den, 1.0e-30f);
}
//@end
kernel void d2_sum(constant Pt& pt [[buffer(0)]], device const half4* av [[buffer(1)]], device const float4* sr [[buffer(2)]],
                   device float4* pz [[buffer(3)]], uint3 id [[thread_position_in_grid]])
{
    const uint d = id.x % HD8, ch = (id.x / HD8) % pt.ch, kh = id.x / (HD8 * pt.ch);
    if (kh >= NK) return;
    const uint n = keys_of(pt, id.y), per = (n + pt.ch - 1) / pt.ch;
    device const float4* s = sr + (id.y * NK + kh) * pt.ncap;
    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
    const uint last = min((ch + 1) * per, n);
    for (uint i = ch * per; i < last; i++) {
        const float4 w = s[i];
        device const half4* v = av + (i * NK + kh) * HD4 + 2 * d;
        const float4 lo = float4(v[0]), hi = float4(v[1]);
        a0 += w.x * lo;
        a1 += w.y * lo;
        a2 += w.z * lo;
        b0 += w.x * hi;
        b1 += w.y * hi;
        b2 += w.z * hi;
    }
    device float4* p = pz + ((id.y * NK + kh) * PCH + ch) * REP * HD4 + 2 * d;
    p[0] = a0;
    p[1] = b0;
    p[HD4] = a1;
    p[HD4 + 1] = b1;
    p[2 * HD4] = a2;
    p[2 * HD4 + 1] = b2;
}
//@twice
kernel void d2_fin{F}(constant Pt& pt [[buffer(0)]], device const float4* pr [[buffer(1)]], device const float4* si [[buffer(2)]],
                   //@far device const float4* fg [[buffer(4)]], device const float4* fr [[buffer(5)]],
                   device float4* z [[buffer(3)]], uint3 id [[thread_position_in_grid]])
{
    const uint e = id.x;
    if (e >= NH * HD4) return;
    const uint row = pt.first + id.y, hi = e / HD4, kh = hi / REP;
    float4 acc = 0.0f;
    for (uint ch = 0; ch < pt.ch; ch++) acc += pr[(((id.y * NK + kh) * PCH + ch) * REP + hi % REP) * HD4 + e % HD4];
    //@far device const float4* u = fg + (id.y * NK + kh) * 2 * MK;
    //@far device const float4* t = fr + kh * FB + FT + hi % REP * MK * HD4 + e % HD4;
    //@far for (uint b = 0; b < MK; b++) acc += u[b][hi % REP] * t[b * HD4];
    z[row * NH * HD4 + e] = acc * si[row * NK + kh][hi % REP];
}
//@end
kernel void d2_qtr(constant Pt& pt [[buffer(0)]], device const float4* yq [[buffer(1)]], device half4* qt [[buffer(2)]],
                   uint3 id [[thread_position_in_grid]])
{
    const uint at = (pt.pos + 7) / 8 + id.y;
    if (id.x >= NH * HD8 || at * 8 >= pt.pos + pt.count) return;
    device const float4* q = yq + (pt.first + at * 8 - pt.pos) * NH * HD4 + 2 * id.x;
    device half4* to = qt + at * NH * HD4 + 2 * id.x;
    to[0] = h4_(q[0]);
    to[1] = h4_(q[1]);
}
kernel void d2_last(constant Pt& pt [[buffer(0)]], device const float4* xr [[buffer(1)]], device float4* z [[buffer(2)]],
                    uint3 id [[thread_position_in_grid]])
{
    if (id.x < HID4) z[id.x] = xr[(pt.first + pt.count - 1) * HID4 + id.x];
}

// W x for K = 2 .. 4 rows of x at once: a weight is read and converted once. WR rows of W a SIMD group.
#define WR 4
template <uint K>
kernel void d2_q8(device const char4* q [[buffer(0)]], device const float4* xs [[buffer(1)]], device const float* rs [[buffer(2)]],
                  device float* y [[buffer(3)]], device const float4* col [[buffer(4)]], constant uint& cols4 [[buffer(5)]],
                  constant uint& rows [[buffer(6)]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                  uint tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]])
{
    // every matrix has a multiple of WR rows (`dory2_dev::admits`)
    const uint r0 = (tg * sgs + sg) * WR;
    if (r0 >= rows) return;
    device const char4* w = q + (ulong)r0 * cols4;
    float a[WR][K];
    for (uint r = 0; r < WR; r++)
        for (uint k = 0; k < K; k++) a[r][k] = 0.0f;
    for (uint i = lane; i < cols4; i += 32) {
        const float4 c = col[i];
        float4 x[K];
        for (uint k = 0; k < K; k++) x[k] = xs[k * cols4 + i] * c;
        for (uint r = 0; r < WR; r++) {
            const float4 u = float4(w[r * cols4 + i]);
            for (uint k = 0; k < K; k++) a[r][k] += dot(u, x[k]);
        }
    }
    for (uint r = 0; r < WR; r++)
        for (uint k = 0; k < K; k++) {
            const float s = simd_sum(a[r][k]);
            if (lane == 0) y[k * rows + r0 + r] = s * rs[r0 + r];
        }
}
template [[host_name("d2_q8_2")]] kernel decltype(d2_q8<2>) d2_q8<2>;
template [[host_name("d2_q8_3")]] kernel decltype(d2_q8<3>) d2_q8<3>;
template [[host_name("d2_q8_4")]] kernel decltype(d2_q8<4>) d2_q8<4>;

static inline float4 nib4(uint u)
{
    return fma(float4(float(u & 0xFu), float(u & 0xF0u), float(u & 0xF00u), float(u & 0xF000u)), float4(1.0f, 1.0f / 16, 1.0f / 256, 1.0f / 4096), -8.0f);
}
template <uint K>
kernel void d2_q4(device const uchar* q [[buffer(0)]], device const float4* xs [[buffer(1)]], device float* y [[buffer(2)]],
                  constant uint& gpr [[buffer(3)]], constant uint& rows [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]], uint tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
                  threadgroup float* lad [[threadgroup(0)]])
{
    const uint r0 = (tg * sgs + sg) * 2;
    const bool on = r0 < rows;
    const uint nr = on ? min(rows - r0, 2u) : 0;
    const ulong params = (ulong)rows * gpr * 16, codes = params + (ulong)rows * 4;
    const uint stride = (gpr * 5 + 7) / 8;
    for (uint i = 0; i < nr; i++) {
        device const half* ph = (device const half*)(q + params + (ulong)(r0 + i) * 4);
        lad[(sg * 2 + i) * 32 + lane] = exp2(float(ph[0]) + float(lane) * float(ph[1]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!on) return;
    float a[2][K];
    for (uint k = 0; k < K; k++) a[0][k] = a[1][k] = 0.0f;
    for (uint g = lane; g < gpr; g += 32) {
        const uint bit = g * 5, cb = bit >> 3, sh = bit & 7;
        for (uint i = 0; i < nr; i++) {
            const ulong r = r0 + i;
            const uint4 b = *(device const uint4*)(q + (r * gpr + g) * 16);
            device const uchar* cp = q + codes + r * stride + cb;
            const uint code = ((uint(cp[0]) | (sh > 3 ? uint(cp[1]) << 8 : 0u)) >> sh) & 31;
            const float s = lad[(sg * 2 + i) * 32 + code];
            const float4 w0 = nib4(b.x), w1 = nib4(b.x >> 16), w2 = nib4(b.y), w3 = nib4(b.y >> 16);
            const float4 w4 = nib4(b.z), w5 = nib4(b.z >> 16), w6 = nib4(b.w), w7 = nib4(b.w >> 16);
            for (uint k = 0; k < K; k++) {
                device const float4* x = xs + (k * gpr + g) * 8;
                float4 t = w0 * x[0];
                t = fma(w1, x[1], t);
                t = fma(w2, x[2], t);
                t = fma(w3, x[3], t);
                t = fma(w4, x[4], t);
                t = fma(w5, x[5], t);
                t = fma(w6, x[6], t);
                t = fma(w7, x[7], t);
                a[i][k] = fma(s, t.x + t.y + t.z + t.w, a[i][k]);
            }
        }
    }
    for (uint k = 0; k < K; k++) {
        const float s = simd_sum(a[0][k]), t = simd_sum(a[1][k]);
        if (lane == 0) {
            y[k * rows + r0] = s;
            if (nr > 1) y[k * rows + r0 + 1] = t;
        }
    }
}
template [[host_name("d2_q4_2")]] kernel decltype(d2_q4<2>) d2_q4<2>;
template [[host_name("d2_q4_3")]] kernel decltype(d2_q4<3>) d2_q4<3>;
template [[host_name("d2_q4_4")]] kernel decltype(d2_q4<4>) d2_q4<4>;
