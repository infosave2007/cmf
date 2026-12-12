// Prompt attention in registers (see `attend_stream.rs`, which prepends
// KV, HD, C8 and WIN).
//
// One simdgroup owns eight query rows of one head and walks the positions
// they see, 8·C8 at a time: S = Q·Kᵀ, W = exp(S − m), A += W·V, L += ΣW.
// The scores never leave the registers. `m` is a per-row reference, not the
// running maximum: it moves (and A, L are rescaled) only when a score rises
// more than 40 above it, so the weights stay within f32 and the rescale is
// rare. The answer is A / L.
//
// An 8×8 simdgroup matrix is two floats a lane; `lr` and `lc` are the lane's
// row and first column. Every elementwise step relies on that layout, and
// `attend_layout` lets the host check it before the kernel is ever used.
#include <metal_stdlib>
using namespace metal;

typedef simdgroup_float8x8 M;
#define F(m) reinterpret_cast<thread float2&>(m)
constant uint ND = HD / 8u;

kernel void attend_layout(
    device const float* a [[buffer(0)]],
    device float2*      o [[buffer(1)]],
    uint l [[thread_index_in_simdgroup]])
{
    M m;
    simdgroup_load(m, a, 8, ulong2(0, 0), false);
    o[l] = F(m);
}

kernel void attend_stream(
    device const float* q   [[buffer(0)]],
    device const KV*    kb  [[buffer(1)]],   // [nkv][cap][hd]
    device const KV*    vb  [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant uint4&     dm  [[buffer(4)]],   // nh, hpk, nb, cap
    constant uint4&     st  [[buffer(5)]],   // q row, q head, out row, out head strides
    constant uint2&     rg  [[buffer(6)]],   // st0, window
    constant float&     scale [[buffer(7)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint l   [[thread_index_in_simdgroup]])
{
    uint nh = dm.x, hpk = dm.y, nb = dm.z, cap = dm.w;
    uint st0 = rg.x;
    uint tph = (nb + 7u) / 8u;
    uint s = tg * sgs + sg;
    if (s >= tph * nh) return;
    uint head = s / tph, row0 = (s % tph) * 8u;
    uint lr = (l >> 4u) * 4u + ((l & 7u) >> 1u);
    uint lc = ((l >> 3u) & 1u) * 4u + (l & 1u) * 2u;
    device const KV* kh = kb + (ulong)(head / hpk) * cap * HD;
    device const KV* vh = vb + (ulong)(head / hpk) * cap * HD;
    M Q[ND], A[ND];
    uint row = row0 + lr;
    // rows past the chunk repeat its last one and are not written
    device const float* qr = q + (ulong)head * st.y + (ulong)min(row, nb - 1u) * st.x;
    for (uint d = 0u; d < ND; ++d) {
        F(Q[d]) = *(device const packed_float2*)(qr + d * 8u + lc) * scale;
        F(A[d]) = float2(0.0f);
    }
    float m = -INFINITY, ls = 0.0f;
    uint n = st0 + nb;
    uint last = st0 + row;                             // the lane row's own position
    uint pend = min(st0 + row0 + 8u, n);
    uint p0 = 0u;
#if WIN
    uint lo = last + 1u > rg.y ? last + 1u - rg.y : 0u;
    uint wlo = st0 + row0 + 1u > rg.y ? st0 + row0 + 1u - rg.y : 0u;
    uint whi = st0 + row0 + 8u > rg.y ? st0 + row0 + 8u - rg.y : 0u;
    p0 = wlo / (8u * C8) * (8u * C8);
#endif
    for (; p0 < pend; p0 += 8u * C8) {
        // a step that some row of the eight does not see whole
        bool edge = p0 + 8u * C8 > st0 + row0 + 1u;
#if WIN
        edge = edge || p0 < whi;
#endif
        M S[C8];
        uint pa[C8], pb[C8];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < C8; ++c) {
            F(S[c]) = float2(0.0f);
            pa[c] = p0 + c * 8u + lc;
            pb[c] = pa[c] + 1u;
            if (edge) { pa[c] = min(pa[c], n - 1u); pb[c] = min(pb[c], n - 1u); }
        }
        for (uint d = 0u; d < ND; ++d) {
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < C8; ++c) {
                M K;   // dims × positions
                uint e = d * 8u + lr;
                F(K) = float2((float)kh[(ulong)pa[c] * HD + e], (float)kh[(ulong)pb[c] * HD + e]);
                simdgroup_multiply_accumulate(S[c], Q[d], K, S[c]);
            }
        }
        bool grow = false;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < C8; ++c) {
            if (edge) {
                uint p = p0 + c * 8u + lc;
                bool2 see = bool2(p <= last, p + 1u <= last);
#if WIN
                see = see && bool2(p >= lo, p + 1u >= lo);
#endif
                F(S[c]) = select(float2(-INFINITY), F(S[c]), see);
            }
            float2 v = F(S[c]);
            grow = grow || max(v.x, v.y) > m + 40.0f;
        }
        if (simd_any(grow)) {
            float t = m;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < C8; ++c) { float2 v = F(S[c]); t = max(t, max(v.x, v.y)); }
            // the four lanes of a row
            t = max(t, simd_shuffle_xor(t, 1u));
            t = max(t, simd_shuffle_xor(t, 8u));
            float f = m == -INFINITY ? 0.0f : exp(m - t);
            for (uint d = 0u; d < ND; ++d) F(A[d]) *= f;
            ls *= f;
            m = t;
        }
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < C8; ++c) {
            // a row that has seen nothing yet (m = −inf) weighs nothing
            float2 w = m == -INFINITY ? float2(0.0f) : exp(F(S[c]) - m);
            F(S[c]) = w;
            ls += w.x + w.y;
        }
        for (uint d = 0u; d < ND; ++d) {
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < C8; ++c) {
                M V;   // positions × dims
                uint p = p0 + c * 8u + lr;
                if (edge) p = min(p, n - 1u);
                device const KV* vr = vh + (ulong)p * HD + d * 8u + lc;
                F(V) = float2((float)vr[0], (float)vr[1]);
                simdgroup_multiply_accumulate(A[d], S[c], V, A[d]);
            }
        }
    }
    ls += simd_shuffle_xor(ls, 1u);
    ls += simd_shuffle_xor(ls, 8u);
    if (row >= nb) return;
    float inv = ls > 0.0f ? 1.0f / ls : 0.0f;
    device float* o = out + (ulong)head * st.w + (ulong)row * st.z;
    for (uint d = 0u; d < ND; ++d) *(device packed_float2*)(o + d * 8u + lc) = packed_float2(F(A[d]) * inv);
}

// One token's attend over `bl.y` blocks of `bl.x` positions: a simdgroup per
// (KV group, block) holds the group's query heads (up to eight) as the rows of
// Q, so K and V are read once for all of them and in one sweep. Partials
// acc[hd], m, l per (head, block) go to `part`, for `gqa_combine`.
kernel void attend_token(
    device const float* q [[buffer(0)]],   // [nh][hd]
    device const KV* kb   [[buffer(1)]],
    device const KV* vb   [[buffer(2)]],
    device float* part    [[buffer(3)]],   // [nh][nblk][hd+2]
    constant uint4& dm    [[buffer(4)]],   // nkv, hpk, n, cap
    constant uint2& bl    [[buffer(5)]],   // block, nblk
    constant float& scale [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint l [[thread_index_in_simdgroup]])
{
    uint nkv = dm.x, hpk = dm.y, n = dm.z, cap = dm.w;
    uint s = tg * sgs + sg;
    if (s >= nkv * bl.y) return;
    uint g = s / bl.y, j = s % bl.y;
    uint lr = (l >> 4u) * 4u + ((l & 7u) >> 1u);
    uint lc = ((l >> 3u) & 1u) * 4u + (l & 1u) * 2u;
    device const KV* kh = kb + (ulong)g * cap * HD;
    device const KV* vh = vb + (ulong)g * cap * HD;
    M Q[ND], A[ND];
    uint h = g * hpk + lr;
    bool live = lr < hpk;
    for (uint d = 0u; d < ND; ++d) {
        F(Q[d]) = live ? *(device const packed_float2*)(q + h * HD + d * 8u + lc) * scale : float2(0.0f);
        F(A[d]) = float2(0.0f);
    }
    float m = -INFINITY, ls = 0.0f;
    uint p0 = j * bl.x, p1 = min(p0 + bl.x, n);
    for (; p0 < p1; p0 += 8u * C8) {
        bool edge = p0 + 8u * C8 > p1;
        M S[C8];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < C8; ++c) F(S[c]) = float2(0.0f);
        for (uint d = 0u; d < ND; ++d)
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < C8; ++c) {
                M K;   // dims × positions
                uint pa = p0 + c * 8u + lc, pb = pa + 1u;
                if (edge) { pa = min(pa, n - 1u); pb = min(pb, n - 1u); }
                uint e = d * 8u + lr;
                F(K) = float2((float)kh[(ulong)pa * HD + e], (float)kh[(ulong)pb * HD + e]);
                simdgroup_multiply_accumulate(S[c], Q[d], K, S[c]);
            }
        float t = m;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < C8; ++c) {
            if (edge) {
                uint p = p0 + c * 8u + lc;
                F(S[c]) = select(float2(-INFINITY), F(S[c]), bool2(p < p1, p + 1u < p1));
            }
            float2 v = F(S[c]);
            t = max(t, max(v.x, v.y));
        }
        if (simd_any(t > m + 40.0f)) {
            t = max(t, simd_shuffle_xor(t, 1u));
            t = max(t, simd_shuffle_xor(t, 8u));
            float f = m == -INFINITY ? 0.0f : exp(m - t);
            for (uint d = 0u; d < ND; ++d) F(A[d]) *= f;
            ls *= f;
            m = t;
        }
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < C8; ++c) {
            float2 w = exp(F(S[c]) - m);
            F(S[c]) = w;
            ls += w.x + w.y;
        }
        for (uint d = 0u; d < ND; ++d)
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < C8; ++c) {
                M V;   // positions × dims
                uint p = p0 + c * 8u + lr; if (edge) p = min(p, n - 1u);
                device const KV* vr = vh + (ulong)p * HD + d * 8u + lc;
                F(V) = float2((float)vr[0], (float)vr[1]);
                simdgroup_multiply_accumulate(A[d], S[c], V, A[d]);
            }
    }
    ls += simd_shuffle_xor(ls, 1u);
    ls += simd_shuffle_xor(ls, 8u);
    if (!live) return;
    device float* o = part + ((ulong)h * bl.y + j) * (HD + 2u);
    for (uint d = 0u; d < ND; ++d) *(device packed_float2*)(o + d * 8u + lc) = packed_float2(F(A[d]));
    if (lc == 0u) {
        o[HD] = m;
        o[HD + 1u] = ls;
    }
}
