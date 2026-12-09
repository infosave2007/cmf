#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Params {
    uint position;
    uint max_seq;
    uint vocab;
    uint flags;
    float eps;
    float phase_mass;
    uint layer;
    uint chunk;
    uint count;
    uint stride;
};

struct GemmParams {
    uint k;
    uint M;
    uint K;
    uint w_off;
};

#ifndef S_FFN
#define S_FFN 1048576u
#endif
#ifndef Q8
#define Q8 0
#endif
// Anchor ring storage: 0 f32, 1 f16, 2 q8 (codes + a scale a row),
// 3 q8 keys + q4 values (a scale per 32 values). RQ > 0 stages the token's
// K/V rows at S_KV_STAGE of its scratch and `ew_ring_commit` stores them.
#ifndef RQ
#define RQ 0
#endif
#ifndef S_KV_STAGE
#define S_KV_STAGE 434176u
#endif

#define CONV_MAX 16u
#define HEADER 32u
#define REC 64u
#define S_NORM 0u
#define S_GDN_Z 2048u
#define S_GDN_A 5120u
#define S_GDN_B 5632u
#define S_GDN_O 6144u
#define S_UP (S_FFN)
#define S_G (S_FFN + 2048u)
#define S_GDN_QKV 9216u
#define S_GDN_CQ 11264u
#define S_SEL 13312u
#define S_PARTS 45056u
#define S_ROPE 53248u
#define CP_Q 106496u
#define CP_ATT 368640u
#define S_ROUTE_REDUCED 32768u
#define S_FOLD 40960u
#define UMAX 0xffffffffu
#define DROPPED (-1e30f)
#define FMAX 3.402823e+38f

#define EW_PARAMS \
    device const float* small1 [[buffer(0)]], \
    device const uint* md [[buffer(1)]], \
    device const uint4* head_mat [[buffer(2)]], \
    device float* state1 [[buffer(3)]], \
    device float* l1 [[buffer(4)]], \
    constant Params& p_in [[buffer(5)]], \
    device float* s1 [[buffer(6)]], \
    device const uint4* mats [[buffer(7)]], \
    device const float* clusters1 [[buffer(8)]], \
    device const float* final1 [[buffer(9)]], \
    device float* hb1 [[buffer(10)]], \
    device float* kv1 [[buffer(11)]], \
    uint lid [[thread_index_in_threadgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]

#define EW_Z \
    Params p = p_in; \
    { \
        const uint z_ = tg.z + p.chunk; \
        const uint base_pos_ = (p.position == UMAX) \
            ? ((device const uint*)l1)[p.vocab + 2u * md[11u]] \
            : p.position; \
        s1 += (ulong)z_ * p.stride; \
        hb1 += (ulong)z_ * md[0u]; \
        p.position = base_pos_ + z_; \
    }

#define small4 ((device const float4*)small1)
#define s4 ((device float4*)s1)
#define kv4 ((device float4*)kv1)
#define state4 ((device float4*)state1)
#define hb4 ((device float4*)hb1)
#define clusters4 ((device const float4*)clusters1)
#define final4 ((device const float4*)final1)

inline uint rb(Params p) { return HEADER + p.layer * REC; }
inline float hsum(float4 v) { return v.x + v.y + v.z + v.w; }
inline float silu_fn(float v) { return v / (1.0f + exp(-v)); }
inline float4 f4(float a) { return float4(a); }

inline void load_sx(threadgroup float4* dst, device const float4* src, uint n4, uint lid, uint bthreads) {
    for (uint i = lid; i < n4; i += bthreads) dst[i] = src[i];
}

// ------------------------------------------------------------ matrices
#if Q8
inline uint x_in(uint i) { return S_FOLD + i * 1024u; }
inline uint x_slot_word(uint i) { return x_in(i) >> 2u; }
inline float4 fold4(device const float* small1, device const uint* md, uint e, uint cell, float4 v) {
    return v * small4[(md[e + 2u] >> 2u) + cell];
}
inline float fold1(device const float* small1, device const uint* md, uint e, uint i, float v) {
    return v * small1[md[e + 2u] + i];
}
inline void fold_lane(device const float* small1, device const uint* md, device float* s1, uint i, uint e, uint lid, float4 v) {
    s4[(x_in(i) >> 2u) + lid] = fold4(small1, md, e, lid, v);
}
inline float4 u4(uint v) {
    return float4((float)(char)(v & 0xFFu), (float)(char)((v >> 8) & 0xFFu),
                  (float)(char)((v >> 16) & 0xFFu), (float)(char)(v >> 24));
}
inline float4 q16(uint4 w, threadgroup const float4* xv, uint xb4) {
    return u4(w.x) * xv[xb4] + u4(w.y) * xv[xb4 + 1u] + u4(w.z) * xv[xb4 + 2u] + u4(w.w) * xv[xb4 + 3u];
}
inline float mv_warp_sx(device const float* small1, device const uint* md, device const uint4* mats, threadgroup const float4* xbuf, uint e, uint row, uint cols, uint lane) {
    const uint n = cols >> 4u;
    const uint o = (md[e] + row * cols) >> 4u;
    float4 a = f4(0.0f);
    for (uint j = lane; j < n; j += 32u) a += q16(mats[o + j], xbuf, 4u * j);
    return simd_sum(hsum(a)) * small1[md[e + 1u] + row];
}
inline float2 mv2_warp_sx2(device const float* small1, device const uint* md, device const uint4* mats, threadgroup const float4* xbuf_a, threadgroup const float4* xbuf_b, uint ea, uint eb, uint row, uint cols, uint lane) {
    const uint n = cols >> 4u;
    const uint oa = (md[ea] + row * cols) >> 4u, ob = (md[eb] + row * cols) >> 4u;
    float4 a = f4(0.0f), b = f4(0.0f);
    for (uint j = lane; j < n; j += 32u) {
        a += q16(mats[oa + j], xbuf_a, 4u * j);
        b += q16(mats[ob + j], xbuf_b, 4u * j);
    }
    return float2(simd_sum(hsum(a)) * small1[md[ea + 1u] + row],
                  simd_sum(hsum(b)) * small1[md[eb + 1u] + row]);
}
inline float2 mv2r_warp_sx(device const float* small1, device const uint* md, device const uint4* mats, threadgroup const float4* xbuf, uint e, uint ra, uint rbb, uint cols, uint lane) {
    const uint n = cols >> 4u;
    const uint oa = (md[e] + ra * cols) >> 4u, ob = (md[e] + rbb * cols) >> 4u;
    float4 a = f4(0.0f), b = f4(0.0f);
    for (uint j = lane; j < n; j += 32u) {
        a += q16(mats[oa + j], xbuf, 4u * j);
        b += q16(mats[ob + j], xbuf, 4u * j);
    }
    return float2(simd_sum(hsum(a)) * small1[md[e + 1u] + ra],
                  simd_sum(hsum(b)) * small1[md[e + 1u] + rbb]);
}
inline float mv_head_warp_sx(device const float* small1, device const uint* md, device const uint4* head_mat, threadgroup const float4* xbuf, uint row, uint lane) {
    const uint e = md[30u], hidden = md[0u], n = hidden >> 4u, o = (row * hidden) >> 4u;
    float4 a = f4(0.0f);
    for (uint j = lane; j < n; j += 32u) a += q16(head_mat[o + j], xbuf, 4u * j);
    return simd_sum(hsum(a)) * small1[md[e + 1u] + row];
}
#else
inline uint x_in(uint) { return S_NORM; }
inline uint x_slot_word(uint) { return S_NORM >> 2u; }
inline float4 fold4(device const float*, device const uint*, uint, uint, float4 v) { return v; }
inline float fold1(device const float*, device const uint*, uint, uint, float v) { return v; }
inline void fold_lane(device const float*, device const uint*, device float*, uint, uint, uint, float4) {}
inline float4 d8(uint4 q, float4 v0, float4 v1) {
    half2 h0 = as_type<half2>(q.x);
    half2 h1 = as_type<half2>(q.y);
    half2 h2 = as_type<half2>(q.z);
    half2 h3 = as_type<half2>(q.w);
    return float4(float2(h0), float2(h1)) * v0 + float4(float2(h2), float2(h3)) * v1;
}
inline float mv_warp_sx(device const float*, device const uint*, device const uint4* mats, threadgroup const float4* xbuf, uint e, uint row, uint cols, uint lane) {
    const uint n = cols >> 3u;
    const uint o = (e + row * cols) >> 3u;
    float4 a = f4(0.0f);
    for (uint j = lane; j < n; j += 32u) a += d8(mats[o + j], xbuf[2u * j], xbuf[2u * j + 1u]);
    return simd_sum(hsum(a));
}
inline float2 mv2_warp_sx2(device const float*, device const uint*, device const uint4* mats, threadgroup const float4* xbuf_a, threadgroup const float4* xbuf_b, uint ea, uint eb, uint row, uint cols, uint lane) {
    const uint n = cols >> 3u;
    const uint oa = (ea + row * cols) >> 3u, ob = (eb + row * cols) >> 3u;
    float4 a = f4(0.0f), b = f4(0.0f);
    for (uint j = lane; j < n; j += 32u) {
        a += d8(mats[oa + j], xbuf_a[2u * j], xbuf_a[2u * j + 1u]);
        b += d8(mats[ob + j], xbuf_b[2u * j], xbuf_b[2u * j + 1u]);
    }
    return float2(simd_sum(hsum(a)), simd_sum(hsum(b)));
}
inline float2 mv2r_warp_sx(device const float*, device const uint*, device const uint4* mats, threadgroup const float4* xbuf, uint e, uint ra, uint rbb, uint cols, uint lane) {
    const uint n = cols >> 3u;
    const uint oa = (e + ra * cols) >> 3u, ob = (e + rbb * cols) >> 3u;
    float4 a = f4(0.0f), b = f4(0.0f);
    for (uint j = lane; j < n; j += 32u) {
        const float4 v0 = xbuf[2u * j], v1 = xbuf[2u * j + 1u];
        a += d8(mats[oa + j], v0, v1);
        b += d8(mats[ob + j], v0, v1);
    }
    return float2(simd_sum(hsum(a)), simd_sum(hsum(b)));
}
inline float mv_head_warp_sx(device const float*, device const uint* md, device const uint4* head_mat, threadgroup const float4* xbuf, uint row, uint lane) {
    const uint hidden = md[0u], n = hidden >> 3u, o = (row * hidden) >> 3u;
    float4 a = f4(0.0f);
    for (uint j = lane; j < n; j += 32u) a += d8(head_mat[o + j], xbuf[2u * j], xbuf[2u * j + 1u]);
    return simd_sum(hsum(a));
}
#endif
#define FOLD_LANE(i, e, lid, v) fold_lane(small1, md, s1, i, e, lid, v)

// ------------------------------------------------------------ norms
inline float4 norm_lanes(
    device const float* small1, device const uint* md, Params p,
    device float* s1, device const float* final1, device float* hb1,
    uint lid, bool from_final, uint wbase, uint parts,
    threadgroup float* wred, threadgroup float& winv
) {
    const uint hidden = md[0u];
    const uint n = hidden >> 2u;
    float4 v = f4(0.0f);
    float sq = 0.0f;
    if (lid < n) {
        v = hb4[lid];
        if (parts > 0u) v += s4[(S_PARTS >> 2u) + lid];
        hb4[lid] = v;
        sq = dot(v, v);
    }
    sq = simd_sum(sq);
    if ((lid & 31u) == 0u) wred[lid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float t = 0.0f;
        for (uint w = 0u; w < 8u; w++) t += wred[w];
        winv = rsqrt(t / (float)hidden + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < n) {
        float4 w = from_final ? final4[lid] : small4[(wbase >> 2u) + lid];
        if (p.flags & 1u) w += f4(1.0f);
        v = (v * w) * winv;
        s4[lid] = v;
    }
    return v;
}

kernel void ew_norm(EW_PARAMS) {
    EW_Z;
    threadgroup float wred[8];
    threadgroup float winv;
    const uint r = rb(p);
    // The first layer of a run: layer 0, or the layer a run that starts
    // from ready rows begins at (flags bit 2: a lane continuing the router
    // probe's rows) — the row's RoPE table is made here and there is no
    // earlier FFN part to fold.
    const bool first = p.layer == 0u || (p.flags & 2u) != 0u;
    if (first && md[23u] != UMAX) {
        const uint half_dim = md[16u] >> 1u;
        if (lid < half_dim) {
            const float ang = (float)p.position * small1[md[23u] + lid];
            s1[S_ROPE + lid] = cos(ang);
            s1[S_ROPE + half_dim + lid] = sin(ang);
        }
    }
    const float4 v = norm_lanes(small1, md, p, s1, final1, hb1, lid, false, md[r + 1u], first ? 0u : 1u, wred, winv);
    if (lid >= (md[0u] >> 2u)) return;
    if (md[r] == 4u) {
        FOLD_LANE(0u, md[r + 56u], lid, v);
        FOLD_LANE(1u, md[r + 57u], lid, v);
        FOLD_LANE(2u, md[r + 58u], lid, v);
        FOLD_LANE(3u, md[r + 59u], lid, v);
    } else {
        FOLD_LANE(0u, md[r + 11u], lid, v);
        FOLD_LANE(1u, md[r + 12u], lid, v);
        FOLD_LANE(2u, md[r + 13u], lid, v);
    }
}

kernel void ew_post_norm(EW_PARAMS) {
    EW_Z;
    threadgroup float wred[8];
    threadgroup float winv;
    const uint r = rb(p);
    const float4 v = norm_lanes(small1, md, p, s1, final1, hb1, lid, false, md[r + 2u], 1u, wred, winv);
    if (lid >= (md[0u] >> 2u)) return;
    FOLD_LANE(0u, md[r + 21u], lid, v);
    FOLD_LANE(1u, md[r + 22u], lid, v);
}

kernel void ew_final_norm(EW_PARAMS) {
    EW_Z;
    threadgroup float wred[256];
    threadgroup float winv;
    threadgroup float4 wx[256];
    const float4 v = norm_lanes(small1, md, p, s1, final1, hb1, lid, true, 0u, 1u, wred, winv);
    const uint n = md[0u] >> 2u;
    if (lid < n) {
        wx[lid] = v;
        FOLD_LANE(0u, md[30u], lid, v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nc = md[11u];
    if (lid < nc) {
        float4 z = f4(0.0f);
        for (uint j = 0; j < n; j++) z += clusters4[lid * n + j] * wx[j];
        wred[lid] = hsum(z);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float mx = -FMAX;
        for (uint j = 0; j < nc; j++) mx = max(mx, wred[j]);
        float se = 0.0f;
        for (uint j = 0; j < nc; j++) se += exp(wred[j] - mx);
        winv = mx + log(se);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < nc) l1[p.vocab + lid] = wred[lid] - winv;
}

// ------------------------------------------------------------------- GDN
kernel void ew_gdn_project(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sx[256];
#if Q8
    threadgroup float4 sy[256];
#endif
    const uint r = rb(p), hidden = md[0u], nv = md[24u], vd = nv * md[27u], cdim = md[29u];
    const uint row0 = tg.x * 8u, id = row0 + sg;
#if Q8
    if (row0 < cdim) {
        load_sx(sx, s4 + x_slot_word(0u), hidden >> 2u, lid, 256u);
    } else if (row0 < cdim + vd) {
        load_sx(sx, s4 + x_slot_word(1u), hidden >> 2u, lid, 256u);
    } else {
        load_sx(sx, s4 + x_slot_word(2u), hidden >> 2u, lid, 256u);
        load_sx(sy, s4 + x_slot_word(3u), hidden >> 2u, lid, 256u);
    }
#else
    load_sx(sx, s4 + (S_NORM >> 2u), hidden >> 2u, lid, 256u);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id < cdim) {
        const float x = mv_warp_sx(small1, md, mats, sx, md[r + 56u], id, hidden, lane);
        if (lane == 0u) {
            const uint kk = md[28u], ring = md[r + 25u], taps = md[r + 60u] + id * kk;
            float acc = x * small1[taps + kk - 1u];
            for (uint j = 0; j + 1u < kk; j++) acc += state1[ring + j * cdim + id] * small1[taps + j];
            s1[S_GDN_CQ + id] = acc / (1.0f + exp(-acc));
            for (uint j = 0; j + 2u < kk; j++) state1[ring + j * cdim + id] = state1[ring + (j + 1u) * cdim + id];
            if (kk > 1u) state1[ring + (kk - 2u) * cdim + id] = x;
        }
        return;
    }
    const uint iz = id - cdim;
    if (iz < vd) {
        const float z = mv_warp_sx(small1, md, mats, sx, md[r + 57u], iz, hidden, lane);
        if (lane == 0u) s1[S_GDN_Z + iz] = z;
        return;
    }
    const uint iab = iz - vd;
    if (iab < nv) {
#if Q8
        const float2 ab = mv2_warp_sx2(small1, md, mats, sx, sy, md[r + 58u], md[r + 59u], iab, hidden, lane);
#else
        const float2 ab = mv2_warp_sx2(small1, md, mats, sx, sx, md[r + 58u], md[r + 59u], iab, hidden, lane);
#endif
        if (lane == 0u) {
            s1[S_GDN_A + iab] = ab.x;
            s1[S_GDN_B + iab] = ab.y;
        }
    }
}

kernel void ew_gdn_proj_b(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sx[256];
#if Q8
    threadgroup float4 sy[256];
#endif
    const uint r = rb(p), hidden = md[0u], nv = md[24u], vd = nv * md[27u], cdim = md[29u];
    const uint row0 = tg.x * 8u, id = row0 + sg;
#if Q8
    if (row0 < cdim) {
        load_sx(sx, s4 + x_slot_word(0u), hidden >> 2u, lid, 256u);
    } else if (row0 < cdim + vd) {
        load_sx(sx, s4 + x_slot_word(1u), hidden >> 2u, lid, 256u);
    } else {
        load_sx(sx, s4 + x_slot_word(2u), hidden >> 2u, lid, 256u);
        load_sx(sy, s4 + x_slot_word(3u), hidden >> 2u, lid, 256u);
    }
#else
    load_sx(sx, s4 + (S_NORM >> 2u), hidden >> 2u, lid, 256u);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id < cdim) {
        const float x = mv_warp_sx(small1, md, mats, sx, md[r + 56u], id, hidden, lane);
        if (lane == 0u) s1[S_GDN_QKV + id] = x;
        return;
    }
    const uint iz = id - cdim;
    if (iz < vd) {
        const float z = mv_warp_sx(small1, md, mats, sx, md[r + 57u], iz, hidden, lane);
        if (lane == 0u) s1[S_GDN_Z + iz] = z;
        return;
    }
    const uint iab = iz - vd;
    if (iab < nv) {
#if Q8
        const float2 ab = mv2_warp_sx2(small1, md, mats, sx, sy, md[r + 58u], md[r + 59u], iab, hidden, lane);
#else
        const float2 ab = mv2_warp_sx2(small1, md, mats, sx, sx, md[r + 58u], md[r + 59u], iab, hidden, lane);
#endif
        if (lane == 0u) {
            s1[S_GDN_A + iab] = ab.x;
            s1[S_GDN_B + iab] = ab.y;
        }
    }
}

kernel void ew_gdn_out(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sx[256];
    const uint vd = md[24u] * md[27u], hidden = md[0u];
    const uint id = tg.x * 8u + sg;
    load_sx(sx, s4 + (S_GDN_O >> 2u), vd >> 2u, lid, 256u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id >= hidden) return;
    const float y = mv_warp_sx(small1, md, mats, sx, md[rb(p) + 29u], id, vd, lane);
    if (lane == 0u) s1[S_PARTS + id] = y;
}

inline float gdn_softplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

inline void gdn_step_one(
    device const float* small1, device const uint* md, device float* state1, Params p, device float* s1,
    uint lid, uint h, threadgroup float4* wo, threadgroup float4* wp, threadgroup float* wred,
    threadgroup float& wnq, threadgroup float& wnk, threadgroup float& winv
) {
    const uint nv = md[24u], nk = md[25u], dk = md[26u], dv = md[27u], kk = md[28u], cdim = md[29u];
    const uint dv4 = dv >> 2u, dk4 = dk >> 2u, r = rb(p);
    const uint ko = h / (nv / nk), kd = nk * dk;
    const uint qb = (S_GDN_CQ + ko * dk) >> 2u, kb = (S_GDN_CQ + kd + ko * dk) >> 2u;
    float2 a = float2(0.0f);
    if (lid < dk4) {
        const float4 q = s4[qb + lid], k = s4[kb + lid];
        a = float2(dot(q, q), dot(k, k));
    }
    wo[lid] = float4(a.x, a.y, 0.0f, 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float tx = 0.0f, ty = 0.0f;
        for (uint j = 0; j < dk4; j++) {
            tx += wo[j].x;
            ty += wo[j].y;
        }
        wnq = tx;
        wnk = ty;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint blocks = 128u / dv4, col = lid % dv4, blk = lid / dv4;
    const bool live = blk < blocks;
    const uint first = (blk * dk4) / blocks, end = ((blk + 1u) * dk4) / blocks;
    const uint base = ((md[r + 25u] + (kk - 1u) * cdim + h * dk * dv) >> 2u) + col * dk;
    float4 kv = f4(0.0f);
    if (live) {
        for (uint c4 = first; c4 < end; c4++) {
            const float4 kf = s4[kb + c4];
            const uint b4 = base + 4u * c4;
            kv += state4[b4] * kf.x + state4[b4 + 1u] * kf.y + state4[b4 + 2u] * kf.z + state4[b4 + 3u] * kf.w;
        }
    }
    wo[lid] = kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invq = 1.0f / (sqrt(wnq + 1e-6f) * sqrt((float)dk));
    const float invk = 1.0f / sqrt(wnk + 1e-6f);
    float4 o = f4(0.0f);
    if (live) {
        kv = f4(0.0f);
        for (uint b = 0; b < blocks; b++) kv += wo[col + b * dv4];
        const float g = exp(-exp(small1[md[r + 61u] + h]) * gdn_softplus(s1[S_GDN_A + h] + small1[md[r + 62u] + h]));
        const float beta = 1.0f / (1.0f + exp(-s1[S_GDN_B + h]));
        const float4 vt = s4[((S_GDN_CQ + 2u * kd + h * dv) >> 2u) + col];
        const float4 delta = (vt - kv * (g * invk)) * (beta * invk);
        for (uint c4 = first; c4 < end; c4++) {
            const float4 kf = s4[kb + c4], qf = s4[qb + c4];
            const uint b4 = base + 4u * c4;
            const float4 s0 = state4[b4] * g + delta * kf.x;
            const float4 sa = state4[b4 + 1u] * g + delta * kf.y;
            const float4 s2 = state4[b4 + 2u] * g + delta * kf.z;
            const float4 s3 = state4[b4 + 3u] * g + delta * kf.w;
            state4[b4] = s0;
            state4[b4 + 1u] = sa;
            state4[b4 + 2u] = s2;
            state4[b4 + 3u] = s3;
            o += s0 * qf.x + sa * qf.y + s2 * qf.z + s3 * qf.w;
        }
    }
    wp[lid] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < dv4) {
        o = f4(0.0f);
        for (uint b = 0; b < blocks; b++) o += wp[col + b * dv4];
        o *= invq;
        wo[lid] = o;
        wred[lid] = dot(o, o);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float t = 0.0f;
        for (uint j = 0; j < dv4; j++) t += wred[j];
        winv = 1.0f / sqrt(t / (float)dv + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < dv4) {
        const uint cell = ((h * dv) >> 2u) + lid;
        const float4 z = s4[(S_GDN_Z >> 2u) + cell];
        const float4 gate = float4(silu_fn(z.x), silu_fn(z.y), silu_fn(z.z), silu_fn(z.w));
        s4[(S_GDN_O >> 2u) + cell] = fold4(small1, md, md[r + 29u], cell, (wo[lid] * winv) * small4[(md[r + 63u] >> 2u) + lid] * gate);
    }
}

kernel void ew_gdn_step(EW_PARAMS) {
    EW_Z;
    threadgroup float4 wo[128];
    threadgroup float4 wp[128];
    threadgroup float wred[64];
    threadgroup float wnq, wnk, winv;
    const uint h = tg.x;
    if (h >= md[24u]) return;
    gdn_step_one(small1, md, state1, p, s1, lid, h, wo, wp, wred, wnq, wnk, winv);
}

kernel void ew_gdn_step_n(EW_PARAMS) {
    threadgroup float4 wo[128];
    threadgroup float4 wp[128];
    threadgroup float wred[64];
    threadgroup float wnq, wnk, winv;
    const uint h = tg.x;
    if (h >= md[24u]) return;
    Params p = p_in;
    device float* const base = s1;
    for (uint t = 0; t < p.count; t++) {
        s1 = base + (ulong)t * p.stride;
        gdn_step_one(small1, md, state1, p, s1, lid, h, wo, wp, wred, wnq, wnk, winv);
    }
}

kernel void ew_gdn_conv(EW_PARAMS) {
    Params p = p_in;
    const uint r = rb(p), cdim = md[29u], kk = md[28u], ring = md[r + 25u];
    const uint id = tg.x * 32u + lid;
    if (id >= cdim) return;
    const uint taps = md[r + 60u] + id * kk;
    float h[CONV_MAX];
    for (uint j = 0; j + 1u < kk; j++) h[j] = state1[ring + j * cdim + id];
    for (uint t = 0; t < p.count; t++) {
        device float* const s = s1 + (ulong)t * p.stride;
        const float x = s[S_GDN_QKV + id];
        float acc = x * small1[taps + kk - 1u];
        for (uint j = 0; j + 1u < kk; j++) acc += h[j] * small1[taps + j];
        s[S_GDN_CQ + id] = acc / (1.0f + exp(-acc));
        for (uint j = 0; j + 2u < kk; j++) h[j] = h[j + 1u];
        if (kk > 1u) h[kk - 2u] = x;
    }
    for (uint j = 0; j + 1u < kk; j++) state1[ring + j * cdim + id] = h[j];
}

// ------------------------------------------------------------ Bounded Anchor
inline uint group_window(device const float* small1, device const uint* md, uint kh) {
    if (md[22u] != UMAX) return (uint)small1[md[22u] + kh];
    return md[18u];
}
inline uint ring_slot(uint pm, uint d, uint w) { return pm >= d ? pm - d : pm + w - d; }

#if RQ
// One layer's compact ring (bytes from md[r + 26] · 4): K codes [kvh][W][hd],
// V codes, then the K scales [kvh][W] and the V scales ([kvh][W], or
// [kvh][W][hd/32] for q4 values). `plane` = kvh·W·hd, `rows` = kvh·W.
inline ulong rq_vc(uint plane) { return (RQ == 1) ? 2ul * plane : (ulong)plane; }
inline ulong rq_ks(uint plane) { return (RQ == 3) ? (ulong)plane + plane / 2u : 2ul * plane; }
inline ulong rq_vs(uint plane, uint rows) { return rq_ks(plane) + 4ul * rows; }
inline float4 ring_k4(device const char* b, uint plane, uint row, uint n, uint lane) {
#if RQ == 1
    return float4(((device const half4*)b)[row * n + lane]);
#else
    return float4(((device const char4*)b)[row * n + lane]) * ((device const float*)(b + rq_ks(plane)))[row];
#endif
}
inline float4 ring_v4(device const char* b, uint plane, uint rows, uint row, uint n, uint lane) {
#if RQ == 1
    return float4(((device const half4*)(b + rq_vc(plane)))[row * n + lane]);
#elif RQ == 2
    return float4(((device const char4*)(b + rq_vc(plane)))[row * n + lane]) * ((device const float*)(b + rq_vs(plane, rows)))[row];
#else
    const uint c = ((device const ushort*)(b + rq_vc(plane)))[row * n + lane];
    const float s = ((device const float*)(b + rq_vs(plane, rows)))[row * (n >> 3u) + (lane >> 3u)];
    return (float4((float)(c & 15u), (float)((c >> 4u) & 15u), (float)((c >> 8u) & 15u), (float)(c >> 12u)) - 8.0f) * s;
#endif
}
#endif

kernel void ew_anchor_project(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sx[256];
    const uint r = rb(p), hidden = md[0u], hd = md[9u];
    const uint qrows = md[7u] * hd, krows = md[8u] * hd, half_dim = md[16u] >> 1u;
    const uint row0 = tg.x * 8u, id = row0 + sg;
#if Q8
    if (row0 < qrows) {
        load_sx(sx, s4 + x_slot_word(0u), hidden >> 2u, lid, 256u);
    } else if (row0 < qrows + krows) {
        load_sx(sx, s4 + x_slot_word(1u), hidden >> 2u, lid, 256u);
    } else {
        load_sx(sx, s4 + x_slot_word(2u), hidden >> 2u, lid, 256u);
    }
#else
    load_sx(sx, s4 + (S_NORM >> 2u), hidden >> 2u, lid, 256u);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id < qrows) {
        const uint rel = id % hd;
        if (rel < half_dim) {
            const float2 q = mv2r_warp_sx(small1, md, mats, sx, md[r + 11u], id, id + half_dim, hidden, lane);
            if (lane == 0u) {
                const float c = s1[S_ROPE + rel], sn = s1[S_ROPE + half_dim + rel];
                s1[CP_Q + id] = q.x * c - q.y * sn;
                s1[CP_Q + id + half_dim] = q.x * sn + q.y * c;
            }
        } else if (rel >= 2u * half_dim) {
            const float q = mv_warp_sx(small1, md, mats, sx, md[r + 11u], id, hidden, lane);
            if (lane == 0u) s1[CP_Q + id] = q;
        }
        return;
    }
    const uint ik = id - qrows, w = md[18u];
    if (ik < krows) {
        const uint rel = ik % hd;
#if RQ
        device float* dst = s1 + S_KV_STAGE + ik;
#else
        device float* dst = kv1 + md[r + 26u] + ((ik / hd) * w + p.position % w) * hd + rel;
#endif
        if (rel < half_dim) {
            const float2 k = mv2r_warp_sx(small1, md, mats, sx, md[r + 12u], ik, ik + half_dim, hidden, lane);
            if (lane == 0u) {
                const float c = s1[S_ROPE + rel], sn = s1[S_ROPE + half_dim + rel];
                dst[0] = k.x * c - k.y * sn;
                dst[half_dim] = k.x * sn + k.y * c;
            }
        } else if (rel >= 2u * half_dim) {
            const float k = mv_warp_sx(small1, md, mats, sx, md[r + 12u], ik, hidden, lane);
            if (lane == 0u) dst[0] = k;
        }
        return;
    }
    const uint iv = ik - krows;
    if (iv >= krows) return;
    const float v = mv_warp_sx(small1, md, mats, sx, md[r + 13u], iv, hidden, lane);
    if (lane == 0u) {
#if RQ
        s1[S_KV_STAGE + krows + iv] = v;
#else
        const uint o = md[r + 26u] + ((iv / hd) * w + p.position % w) * hd + iv % hd;
        kv1[o + md[8u] * w * hd] = v;
#endif
    }
}

// The token's staged K/V rows (S_KV_STAGE: [kvh][hd] keys, then values) into
// its ring slot in the RQ storage; one simdgroup a row (grid 2·kvh × 1 × z).
// The rounding is the CPU reference's (`bounded::RingMode`): s = amax/127
// (q8) or amax/7 per 32 values (q4), code = round(x / s) clamped.
kernel void ew_ring_commit(EW_PARAMS) {
    EW_Z;
#if RQ
    const uint hd = md[9u], n = hd >> 2u, w = md[18u], kvh = md[8u], r = rb(p);
    const uint j = tg.x;
    if (j >= 2u * kvh) return;
    const bool is_v = j >= kvh;
    const uint row = (is_v ? j - kvh : j) * w + p.position % w;
    const uint plane = kvh * w * hd, rows = kvh * w;
    device char* b = (device char*)kv1 + (ulong)md[r + 26u] * 4ul;
    const float4 x = (lane < n) ? s4[((S_KV_STAGE + j * hd) >> 2u) + lane] : f4(0.0f);
#if RQ == 1
    if (lane < n) ((device half4*)(b + (is_v ? rq_vc(plane) : 0ul)))[row * n + lane] = half4(x);
#else
    const float4 ax = abs(x);
    float a = max(max(ax.x, ax.y), max(ax.z, ax.w));
    if (RQ == 2 || !is_v) {
        a = simd_max(a);
        const float s = a / 127.0f;
        const float4 c = (a > 0.0f) ? clamp(round(precise::divide(x, f4(s))), -127.0f, 127.0f) : f4(0.0f);
        if (lane < n) ((device char4*)(b + (is_v ? rq_vc(plane) : 0ul)))[row * n + lane] = char4(c);
        if (lane == 0u) ((device float*)(b + (is_v ? rq_vs(plane, rows) : rq_ks(plane))))[row] = s;
    } else {
        a = max(a, simd_shuffle_xor(a, (ushort)1));
        a = max(a, simd_shuffle_xor(a, (ushort)2));
        a = max(a, simd_shuffle_xor(a, (ushort)4));
        const float s = a / 7.0f;
        const float4 c = (a > 0.0f) ? clamp(round(precise::divide(x, f4(s))), -7.0f, 7.0f) : f4(0.0f);
        const uint4 u = uint4(c + 8.0f);
        if (lane < n) {
            ((device ushort*)(b + rq_vc(plane)))[row * n + lane] = (ushort)(u.x | (u.y << 4u) | (u.z << 8u) | (u.w << 12u));
            if ((lane & 7u) == 0u) ((device float*)(b + rq_vs(plane, rows)))[row * (n >> 3u) + (lane >> 3u)] = s;
        }
    }
#endif
#endif
}

kernel void ew_attend_fused(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sq[32];
    threadgroup float4 sq_unrot[32];
    threadgroup float4 s_rope[32];
    threadgroup float w_m[8];
    threadgroup float w_l[8];
    threadgroup float4 w_acc[256];
    threadgroup float m_glob;
    threadgroup float l_glob;

    const uint hq = tg.x;
    const uint qheads = md[7u];
    if (hq >= qheads) return;
    const uint hd = md[9u], n = hd >> 2u, w = md[18u], sink = md[20u], r = rb(p);
    const uint kh = hq / (qheads / md[8u]);
    const uint total = sink + min(p.position + 1u, group_window(small1, md, kh));
    const uint half_dim = md[16u] >> 1u, h4 = half_dim >> 2u;

    if (lid < n) sq[lid] = s4[((CP_Q + hq * hd) >> 2u) + lid];
    if (lid < (md[16u] >> 2u)) s_rope[lid] = s4[(S_ROPE >> 2u) + lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < n) {
        if (lid < h4) {
            const float4 q0 = sq[lid], q1 = sq[lid + h4], c = s_rope[lid], sn = s_rope[lid + h4];
            sq_unrot[lid] = q0 * c + q1 * sn;
        } else if (lid < 2u * h4) {
            const uint i = lid - h4;
            const float4 q0 = sq[i], q1 = sq[i + h4], c = s_rope[i], sn = s_rope[i + h4];
            sq_unrot[lid] = q1 * c - q0 * sn;
        } else {
            sq_unrot[lid] = sq[lid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pm = p.position % w;
#if RQ
    device const char* rbase = (device const char*)kv1 + (ulong)md[r + 26u] * 4ul;
    const uint plane = md[8u] * w * hd, rows = md[8u] * w;
#else
    const uint kb = md[r + 26u] + kh * w * hd;
    const uint vb = md[r + 26u] + md[8u] * w * hd + kh * w * hd;
#endif
    const float inv_hd = rsqrt((float)hd);

    float mw = -FMAX;
    float lw = 0.0f;
    float4 ow = f4(0.0f);

    for (uint u = sg; u < total; u += 8u) {
        float d = 0.0f;
        float4 v4 = f4(0.0f);
        if (u < sink) {
            if (lane < n) {
                const uint ko = ((md[r + 27u] + (kh * sink + u) * hd) >> 2u) + lane;
                const uint vo = ((md[r + 28u] + (kh * sink + u) * hd) >> 2u) + lane;
                d = dot(sq_unrot[lane], small4[ko]);
                v4 = small4[vo];
            }
        } else {
            const uint slot = ring_slot(pm, u - sink, w);
            if (lane < n) {
#if RQ
                const uint row = kh * w + slot;
                d = dot(sq[lane], ring_k4(rbase, plane, row, n, lane));
                v4 = ring_v4(rbase, plane, rows, row, n, lane);
#else
                const uint ko = ((kb + slot * hd) >> 2u) + lane;
                const uint vo = ((vb + slot * hd) >> 2u) + lane;
                d = dot(sq[lane], kv4[ko]);
                v4 = kv4[vo];
#endif
            }
        }
        const float score = simd_sum(d) * inv_hd;
        const float m_new = max(mw, score);
        const float e_old = (lw > 0.0f) ? exp(mw - m_new) : 0.0f;
        const float e_cur = exp(score - m_new);
        lw = lw * e_old + e_cur;
        mw = m_new;
        if (lane < n) ow = ow * e_old + v4 * e_cur;
    }

    if (lane == 0u) {
        w_m[sg] = mw;
        w_l[sg] = lw;
    }
    if (lane < n) w_acc[(uint)sg * 32u + lane] = ow;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float mg = -FMAX;
        for (uint w0 = 0u; w0 < 8u; w0++) {
            if (w_l[w0] > 0.0f) mg = max(mg, w_m[w0]);
        }
        float lg = 0.0f;
        for (uint w0 = 0u; w0 < 8u; w0++) {
            if (w_l[w0] > 0.0f) lg += w_l[w0] * exp(w_m[w0] - mg);
        }
        m_glob = mg;
        l_glob = 1.0f / max(lg, 1e-20f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < n) {
        float4 acc = f4(0.0f);
        for (uint w0 = 0u; w0 < 8u; w0++) {
            if (w_l[w0] > 0.0f) acc += w_acc[w0 * 32u + lid] * exp(w_m[w0] - m_glob);
        }
        s4[((CP_ATT + hq * hd) >> 2u) + lid] =
            fold4(small1, md, md[r + 14u], ((hq * hd) >> 2u) + lid, acc * l_glob);
    }
}

kernel void ew_anchor_out(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sx[256];
    const uint cols = md[7u] * md[9u], hidden = md[0u];
    const uint id = tg.x * 8u + sg;
    load_sx(sx, s4 + (CP_ATT >> 2u), cols >> 2u, lid, 256u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id >= hidden) return;
    const float y = mv_warp_sx(small1, md, mats, sx, md[rb(p) + 14u], id, cols, lane);
    if (lane == 0u) s1[S_PARTS + id] = y;
}

// --------------------------------------------------------- Router + FFN
kernel void ew_route_experts(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sx[256];
    threadgroup float comps_val[256];
    const uint expert = tg.x, r = rb(p), hidden = md[0u], n4 = hidden >> 2u;
    const uint ne = md[r + 16u], rank = md[r + 20u], comps = rank + 1u;
    if (expert >= ne) return;
    load_sx(sx, s4, n4, lid, 256u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint mu = (md[r + 17u] + expert * hidden) >> 2u;
    for (uint c = sg; c < comps; c += 8u) {
        float4 z = f4(0.0f);
        if (c == 0u) {
            for (uint j = lane; j < n4; j += 32u) {
                const float4 d = sx[j] - small4[mu + j];
                z += d * d;
            }
        } else {
            const uint u = (md[r + 18u] + (expert * rank + c - 1u) * hidden) >> 2u;
            for (uint j = lane; j < n4; j += 32u) z += (sx[j] - small4[mu + j]) * small4[u + j];
        }
        const float sum = simd_sum(hsum(z));
        if (lane == 0u) comps_val[c] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        const float d2 = comps_val[0];
        float pn = 0.0f;
        for (uint c = 1u; c <= rank; c++) {
            const float v = comps_val[c];
            pn += v * v;
        }
        const float err = d2 - pn;
        float score = small1[md[r + 19u] + expert] - err;
        const uint so = md[r + 30u];
        if (so != UMAX && err > small1[so + expert]) score = small1[so + ne];
        s1[S_ROUTE_REDUCED + expert] = score;
    }
}

kernel void ew_route_pick(EW_PARAMS) {
    EW_Z;
    threadgroup uint wsel;
    const uint r = rb(p), ne = md[r + 16u], n4 = md[0u] >> 2u;
    if (lid == 0u) {
        uint best = 0u;
        float top = s1[S_ROUTE_REDUCED];
        for (uint e = 1u; e < ne; e++) {
            const float sc = s1[S_ROUTE_REDUCED + e];
            if (sc > top) {
                top = sc;
                best = e;
            }
        }
        wsel = best;
        s1[S_SEL] = (float)best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < n4) {
        const uint sel = wsel;
        const float4 v = s4[lid];
        FOLD_LANE(2u, md[r + 32u + sel * 3u], lid, v);
        FOLD_LANE(3u, md[r + 33u + sel * 3u], lid, v);
    }
}

kernel void ew_ffn_up(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sx[256];
#if Q8
    threadgroup float4 sy[256];
#endif
    const uint r = rb(p), hidden = md[0u], inter = md[1u];
    const uint moe = md[r + 15u] == 1u ? 1u : 0u;
    const uint row0 = tg.x * 8u, id = row0 + sg;
    const bool is_exp = (moe != 0u) && (row0 < inter);
#if Q8
    if (is_exp) {
        load_sx(sx, s4 + x_slot_word(2u), hidden >> 2u, lid, 256u);
        load_sx(sy, s4 + x_slot_word(3u), hidden >> 2u, lid, 256u);
    } else {
        load_sx(sx, s4 + x_slot_word(0u), hidden >> 2u, lid, 256u);
        load_sx(sy, s4 + x_slot_word(1u), hidden >> 2u, lid, 256u);
    }
#else
    load_sx(sx, s4 + (S_NORM >> 2u), hidden >> 2u, lid, 256u);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_exp) {
        if (id >= inter) return;
        const uint sel = (uint)s1[S_SEL];
#if Q8
        const float2 gu = mv2_warp_sx2(small1, md, mats, sx, sy, md[r + 32u + sel * 3u], md[r + 33u + sel * 3u], id, hidden, lane);
#else
        const float2 gu = mv2_warp_sx2(small1, md, mats, sx, sx, md[r + 32u + sel * 3u], md[r + 33u + sel * 3u], id, hidden, lane);
#endif
        if (lane == 0u) s1[S_G + id] = fold1(small1, md, md[r + 34u + sel * 3u], id, silu_fn(gu.x) * gu.y);
    } else {
        if (moe != 0u && id < inter) return;
        const uint sid = (moe != 0u) ? (id - inter) : id;
        if (sid >= inter) return;
#if Q8
        const float2 gu = mv2_warp_sx2(small1, md, mats, sx, sy, md[r + 21u], md[r + 22u], sid, hidden, lane);
#else
        const float2 gu = mv2_warp_sx2(small1, md, mats, sx, sx, md[r + 21u], md[r + 22u], sid, hidden, lane);
#endif
        if (lane == 0u) s1[S_UP + sid] = fold1(small1, md, md[r + 23u], sid, silu_fn(gu.x) * gu.y);
    }
}

kernel void ew_ffn_down(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sx[512];
    const uint r = rb(p), hidden = md[0u], inter = md[1u];
    const uint id = tg.x * 8u + sg;
    load_sx(sx, s4 + (S_UP >> 2u), inter >> 2u, lid, 256u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = (id < hidden) ? mv_warp_sx(small1, md, mats, sx, md[r + 23u], id, inter, lane) : 0.0f;
    if (md[r + 15u] == 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_sx(sx, s4 + (S_G >> 2u), inter >> 2u, lid, 256u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (id < hidden) {
            const uint sel = (uint)s1[S_SEL];
            y += mv_warp_sx(small1, md, mats, sx, md[r + 34u + sel * 3u], id, inter, lane);
        }
    }
    if (id < hidden && lane == 0u) s1[S_PARTS + id] = y;
}

kernel void ew_ffn_up_exp(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sx[256];
    const uint r = rb(p), hidden = md[0u], inter = md[1u];
    const uint id = tg.x * 8u + sg;
    load_sx(sx, s4 + (S_NORM >> 2u), hidden >> 2u, lid, 256u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id >= inter) return;
    const uint sel = (uint)s1[S_SEL];
    const float2 gu = mv2_warp_sx2(small1, md, mats, sx, sx, md[r + 32u + sel * 3u], md[r + 33u + sel * 3u], id, hidden, lane);
    if (lane == 0u) s1[S_G + id] = silu_fn(gu.x) * gu.y;
}

kernel void ew_ffn_down_exp_add(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sx[512];
    const uint r = rb(p), hidden = md[0u], inter = md[1u];
    const uint id = tg.x * 8u + sg;
    load_sx(sx, s4 + (S_G >> 2u), inter >> 2u, lid, 256u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id >= hidden) return;
    const uint sel = (uint)s1[S_SEL];
    const float y = mv_warp_sx(small1, md, mats, sx, md[r + 34u + sel * 3u], id, inter, lane);
    if (lane == 0u) s1[S_PARTS + id] += y;
}

kernel void ew_head(EW_PARAMS) {
    EW_Z;
    threadgroup float4 sx[256];
    threadgroup float wred[256];
    threadgroup float winv;
    const uint cl = tg.x, cs = md[12u];
    if (cl >= md[11u]) return;
    const uint start = cl * cs;
    const float g = l1[p.vocab + cl];
    if (g < p.phase_mass) {
        for (uint j = lid; j < cs; j += 256u) l1[start + j] = DROPPED;
        return;
    }
    load_sx(sx, s4 + (x_slot_word(0u)), md[0u] >> 2u, lid, 256u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = sg; j < cs; j += 8u) {
        const float dotv = mv_head_warp_sx(small1, md, head_mat, sx, start + j, lane);
        if (lane == 0u) wred[j] = dotv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float m = -FMAX;
        for (uint j = 0u; j < cs; j++) m = max(m, wred[j]);
        float se = 0.0f;
        for (uint j = 0u; j < cs; j++) se += exp(wred[j] - m);
        winv = g - (m + log(se));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = lid; j < cs; j += 256u) l1[start + j] = wred[j] + winv;
}

// ------------------------------------------------ Simdgroup Matrix GEMM + prefill helpers
kernel void ew_pack_plane_f16(
    device const float* s_base [[buffer(0)]],
    device half* out_f16 [[buffer(1)]],
    constant uint& plane [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    constant uint& stride [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 nt [[threads_per_threadgroup]],
    uint3 ng [[threadgroups_per_grid]]
) {
    const uint t = tg.z;
    device const float* src = s_base + (ulong)t * stride + plane;
    device half* dst = out_f16 + (ulong)t * cols;
    for (uint i = tg.x * nt.x + lid; i < cols; i += ng.x * nt.x) {
        dst[i] = (half)src[i];
    }
}

kernel void ew_scatter_plane(
    device const float* y_f32 [[buffer(0)]],
    device float* s_base [[buffer(1)]],
    constant uint& plane [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    constant uint& stride [[buffer(4)]],
    constant uint& add_mode [[buffer(5)]],
    uint lid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 nt [[threads_per_threadgroup]],
    uint3 ng [[threadgroups_per_grid]]
) {
    const uint t = tg.z;
    device const float* src = y_f32 + (ulong)t * cols;
    device float* dst = s_base + (ulong)t * stride + plane;
    for (uint i = tg.x * nt.x + lid; i < cols; i += ng.x * nt.x) {
        if (add_mode != 0u) dst[i] += src[i];
        else dst[i] = src[i];
    }
}

kernel void ew_silu_mul_pack_f16(
    device const float* g_f32 [[buffer(0)]],
    device const float* u_f32 [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 nt [[threads_per_threadgroup]],
    uint3 ng [[threadgroups_per_grid]]
) {
    for (uint i = tg.x * nt.x + lid; i < total; i += ng.x * nt.x) {
        out_f16[i] = (half)(silu_fn(g_f32[i]) * u_f32[i]);
    }
}

kernel void ew_scatter_anchor_qkv(
    device const float* yq [[buffer(0)]],
    device const float* yk [[buffer(1)]],
    device const float* yv [[buffer(2)]],
    device float* s_base [[buffer(3)]],
    device float* kv1 [[buffer(4)]],
    constant uint& stride [[buffer(5)]],
    constant uint& position [[buffer(6)]],
    constant uint& w [[buffer(7)]],
    constant uint& qrows [[buffer(8)]],
    constant uint& krows [[buffer(9)]],
    constant uint& hd [[buffer(10)]],
    constant uint& half_dim [[buffer(11)]],
    constant uint& kv_ring_off [[buffer(12)]],
    constant uint& kvh [[buffer(13)]],
    uint lid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 nt [[threads_per_threadgroup]],
    uint3 ng [[threadgroups_per_grid]]
) {
    const uint t = tg.z;
    device float* s = s_base + (ulong)t * stride;
    const uint pos = position + t;
    device const float* q_src = yq + (ulong)t * qrows;
    device const float* k_src = yk + (ulong)t * krows;
    device const float* v_src = yv + (ulong)t * krows;
    for (uint id = tg.x * nt.x + lid; id < qrows; id += ng.x * nt.x) {
        const uint rel = id % hd;
        if (rel < half_dim) {
            const float c = s[S_ROPE + rel], sn = s[S_ROPE + half_dim + rel];
            const float x0 = q_src[id], x1 = q_src[id + half_dim];
            s[CP_Q + id] = x0 * c - x1 * sn;
            s[CP_Q + id + half_dim] = x0 * sn + x1 * c;
        } else if (rel >= 2u * half_dim) {
            s[CP_Q + id] = q_src[id];
        }
    }
    for (uint id = tg.x * nt.x + lid; id < krows; id += ng.x * nt.x) {
        const uint rel = id % hd;
#if RQ
        device float* dk = s + S_KV_STAGE + id;
        device float* dv = s + S_KV_STAGE + krows + id;
#else
        const uint o = kv_ring_off + ((id / hd) * w + pos % w) * hd + rel;
        device float* dk = kv1 + o;
        device float* dv = kv1 + o + kvh * w * hd;
#endif
        if (rel < half_dim) {
            const float c = s[S_ROPE + rel], sn = s[S_ROPE + half_dim + rel];
            const float x0 = k_src[id], x1 = k_src[id + half_dim];
            dk[0] = x0 * c - x1 * sn;
            dk[half_dim] = x0 * sn + x1 * c;
        } else if (rel >= 2u * half_dim) {
            dk[0] = k_src[id];
        }
        dv[0] = v_src[id];
    }
}

// Y[k, M] = X_f16[k, K] @ W_f16[M, K]^T via 32x64x32 Apple simdgroup_half8x8 MMA
kernel void ew_gemm_f16(
    device const half* X [[buffer(0)]],
    device const half* mats [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& gp [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    threadgroup union {
        struct {
            half sx[32 * 40];
            half sw[64 * 40];
        } ab;
        float sc[32 * 64];
    } tg_mem;
    threadgroup half* sx = tg_mem.ab.sx;
    threadgroup half* sw = tg_mem.ab.sw;
    threadgroup float* sc = tg_mem.sc;

    const uint m0 = tg.x * 64u;
    const uint t0 = tg.y * 32u;
    device const half* W = mats + gp.w_off;
    const ushort sgt = sg >> 2;  // 0..1 (rows 16*sgt)
    const ushort sgm = sg & 3;   // 0..3 (cols 16*sgm)
    const bool vec_ok = ((gp.K & 31u) == 0u) && ((gp.w_off & 3u) == 0u);
    const uint lr = lid >> 3u;         // 0..31
    const uint lc = (lid & 7u) * 4u;   // 0,4,...,28

    simdgroup_float8x8 acc[2][2];
    for (ushort i = 0; i < 2; ++i)
        for (ushort j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < gp.K; k0 += 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vec_ok) {
            const uint t = t0 + lr;
            *(threadgroup half4*)(sx + lr * 40u + lc) =
                (t < gp.k) ? *(device const half4*)(X + (ulong)t * gp.K + k0 + lc) : half4(0.0h);
            const uint m_a = m0 + lr;
            *(threadgroup half4*)(sw + lr * 40u + lc) =
                (m_a < gp.M) ? *(device const half4*)(W + (ulong)m_a * gp.K + k0 + lc) : half4(0.0h);
            const uint m_b = m0 + 32u + lr;
            *(threadgroup half4*)(sw + (32u + lr) * 40u + lc) =
                (m_b < gp.M) ? *(device const half4*)(W + (ulong)m_b * gp.K + k0 + lc) : half4(0.0h);
        } else {
            for (uint idx = lid; idx < 1024u; idx += 256u) {
                const uint r = idx >> 5u;
                const uint c = idx & 31u;
                const uint t = t0 + r;
                const uint kc = k0 + c;
                sx[r * 40u + c] = (t < gp.k && kc < gp.K) ? X[(ulong)t * gp.K + kc] : (half)0.0h;
            }
            for (uint idx = lid; idx < 2048u; idx += 256u) {
                const uint r = idx >> 5u;
                const uint c = idx & 31u;
                const uint m = m0 + r;
                const uint kc = k0 + c;
                sw[r * 40u + c] = (m < gp.M && kc < gp.K) ? W[(ulong)m * gp.K + kc] : (half)0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort kb = 0; kb < 4; ++kb) {
            simdgroup_half8x8 a[2], b[2];
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 2; ++i)
                simdgroup_load(a[i], sx + (16u * sgt + 8u * i) * 40u + 8u * kb, 40u);
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 2; ++j)
                simdgroup_load(b[j], sw + (16u * sgm + 8u * j) * 40u + 8u * kb, 40u, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 2; ++i)
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < 2; ++i)
        for (ushort j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], sc + (16u * sgt + 8u * i) * 64u + (16u * sgm + 8u * j), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lid; idx < 2048u; idx += 256u) {
        const uint r = idx >> 6u;
        const uint c = idx & 63u;
        const uint t = t0 + r;
        const uint m = m0 + c;
        if (t < gp.k && m < gp.M) Y[(ulong)t * gp.M + m] = sc[idx];
    }
}
