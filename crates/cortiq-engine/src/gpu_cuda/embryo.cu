// The resident Embryo kernels on CUDA (`f16` or `q8_2f` matrices):
// per-kernel minimal shared memory (100% SM occupancy), 8-warp coalesced projections,
// parallel multi-block router, online-softmax fused attention, GPU RoPE,
// dynamic-position CUDA Graph decode, and Tensor Core prefill pack/scatter helpers.

typedef unsigned int u32;
typedef unsigned short u16;

struct Params {
    u32 position;
    u32 max_seq;
    u32 vocab;
    u32 flags;
    float eps;
    float phase_mass;
    u32 layer;
    u32 chunk;
    u32 count;
    u32 stride;
};

#define EW_Z                                                                       \
    {                                                                              \
        const u32 z_ = blockIdx.z + p.chunk;                                       \
        const u32 base_pos_ = (p.position == UMAX)                                 \
            ? ((const u32*)l1)[p.vocab + 2u * md[11u]]                             \
            : p.position;                                                          \
        s1 += (size_t)z_ * p.stride;                                               \
        hb1 += (size_t)z_ * md[0u];                                                \
        p.position = base_pos_ + z_;                                               \
    }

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
#define CHUNK 128u
#define S_ROPE 53248u
#define CP_Q 106496u
#define CP_ATT 368640u
#define S_ROUTE_REDUCED 32768u
#define S_FOLD 40960u
#define UMAX 0xffffffffu
#define DROPPED (-1e30f)
#define FMAX 3.402823e+38f

#define EW_ARGS                                                                                                     \
    const float* __restrict__ small1, const u32* __restrict__ md, const uint4* __restrict__ head_mat,                \
        float* __restrict__ state1, float* __restrict__ l1, Params p, float* __restrict__ s1,                        \
        const uint4* __restrict__ mats, const float* __restrict__ clusters1, const float* __restrict__ final1,       \
        float* __restrict__ hb1, float* __restrict__ kv1

#define small4 ((const float4*)small1)
#define s4 ((float4*)s1)
#define kv4 ((float4*)kv1)
#define state4 ((float4*)state1)
#define hb4 ((float4*)hb1)
#define clusters4 ((const float4*)clusters1)
#define final4 ((const float4*)final1)

__device__ __forceinline__ u32 rb(const Params& p) { return HEADER + p.layer * REC; }
__device__ __forceinline__ float hsum(float4 v) { return v.x + v.y + v.z + v.w; }
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float4 f4(float a) { return make_float4(a, a, a, a); }
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float4 sub4(float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
__device__ __forceinline__ float4 mul4(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ __forceinline__ float4 scl4(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

__device__ __forceinline__ float warp_reduce(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_all_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void load_sx(float4* dst, const float4* src, u32 n4, u32 lid, u32 bthreads) {
    for (u32 i = lid; i < n4; i += bthreads) dst[i] = src[i];
}

// ------------------------------------------------------------ the matrices
#if Q8
__device__ __forceinline__ u32 x_in(u32 i) { return S_FOLD + i * 1024u; }
__device__ __forceinline__ u32 x_slot_word(u32 i) { return x_in(i) >> 2u; }
__device__ __forceinline__ float4 fold4(const float* small1, const u32* md, u32 e, u32 cell, float4 v) {
    return mul4(v, small4[(md[e + 2u] >> 2u) + cell]);
}
__device__ __forceinline__ float fold1(const float* small1, const u32* md, u32 e, u32 i, float v) {
    return v * small1[md[e + 2u] + i];
}
__device__ __forceinline__ void fold_lane(const float* small1, const u32* md, float* s1, u32 i, u32 e, u32 lid, float4 v) {
    s4[(x_in(i) >> 2u) + lid] = fold4(small1, md, e, lid, v);
}
__device__ __forceinline__ float4 u4(u32 v) {
    return make_float4((float)(signed char)(v & 0xFFu), (float)(signed char)((v >> 8) & 0xFFu),
                       (float)(signed char)((v >> 16) & 0xFFu), (float)(signed char)(v >> 24));
}
__device__ __forceinline__ float4 q16(uint4 w, const float4* xv, u32 xb4) {
    return add4(add4(mul4(u4(w.x), xv[xb4]), mul4(u4(w.y), xv[xb4 + 1u])),
                add4(mul4(u4(w.z), xv[xb4 + 2u]), mul4(u4(w.w), xv[xb4 + 3u])));
}
__device__ __forceinline__ float mv_warp_sx(const float* small1, const u32* md, const uint4* mats, const float4* xbuf, u32 e, u32 row, u32 cols, u32 lane) {
    const u32 n = cols >> 4u;
    const u32 o = (md[e] + row * cols) >> 4u;
    float4 a = f4(0.0f);
    for (u32 j = lane; j < n; j += 32u) a = add4(a, q16(__ldg(&mats[o + j]), xbuf, 4u * j));
    return warp_reduce(hsum(a)) * small1[md[e + 1u] + row];
}
__device__ __forceinline__ float2 mv2_warp_sx2(const float* small1, const u32* md, const uint4* mats, const float4* xbuf_a, const float4* xbuf_b, u32 ea, u32 eb, u32 row, u32 cols, u32 lane) {
    const u32 n = cols >> 4u;
    const u32 oa = (md[ea] + row * cols) >> 4u, ob = (md[eb] + row * cols) >> 4u;
    float4 a = f4(0.0f), b = f4(0.0f);
    for (u32 j = lane; j < n; j += 32u) {
        a = add4(a, q16(__ldg(&mats[oa + j]), xbuf_a, 4u * j));
        b = add4(b, q16(__ldg(&mats[ob + j]), xbuf_b, 4u * j));
    }
    return make_float2(warp_reduce(hsum(a)) * small1[md[ea + 1u] + row],
                       warp_reduce(hsum(b)) * small1[md[eb + 1u] + row]);
}
__device__ __forceinline__ float2 mv2r_warp_sx(const float* small1, const u32* md, const uint4* mats, const float4* xbuf, u32 e, u32 ra, u32 rbb, u32 cols, u32 lane) {
    const u32 n = cols >> 4u;
    const u32 oa = (md[e] + ra * cols) >> 4u, ob = (md[e] + rbb * cols) >> 4u;
    float4 a = f4(0.0f), b = f4(0.0f);
    for (u32 j = lane; j < n; j += 32u) {
        a = add4(a, q16(__ldg(&mats[oa + j]), xbuf, 4u * j));
        b = add4(b, q16(__ldg(&mats[ob + j]), xbuf, 4u * j));
    }
    return make_float2(warp_reduce(hsum(a)) * small1[md[e + 1u] + ra],
                       warp_reduce(hsum(b)) * small1[md[e + 1u] + rbb]);
}
__device__ __forceinline__ float mv_head_warp_sx(const float* small1, const u32* md, const uint4* head_mat, const float4* xbuf, u32 row, u32 lane) {
    const u32 e = md[30u], hidden = md[0u], n = hidden >> 4u, o = (row * hidden) >> 4u;
    float4 a = f4(0.0f);
    for (u32 j = lane; j < n; j += 32u) a = add4(a, q16(__ldg(&head_mat[o + j]), xbuf, 4u * j));
    return warp_reduce(hsum(a)) * small1[md[e + 1u] + row];
}
#else
__device__ __forceinline__ u32 x_in(u32) { return S_NORM; }
__device__ __forceinline__ u32 x_slot_word(u32) { return S_NORM >> 2u; }
__device__ __forceinline__ float4 fold4(const float*, const u32*, u32, u32, float4 v) { return v; }
__device__ __forceinline__ float fold1(const float*, const u32*, u32, u32, float v) { return v; }
__device__ __forceinline__ void fold_lane(const float*, const u32*, float*, u32, u32, u32, float4) {}
__device__ __forceinline__ float h16(u32 w, int hi) {
    const u16 b = hi ? (u16)(w >> 16) : (u16)(w & 0xFFFFu);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(b));
    return f;
}
__device__ __forceinline__ float4 d8(uint4 q, float4 v0, float4 v1) {
    return add4(mul4(make_float4(h16(q.x, 0), h16(q.x, 1), h16(q.y, 0), h16(q.y, 1)), v0),
                mul4(make_float4(h16(q.z, 0), h16(q.z, 1), h16(q.w, 0), h16(q.w, 1)), v1));
}
__device__ __forceinline__ float mv_warp_sx(const float*, const u32*, const uint4* mats, const float4* xbuf, u32 e, u32 row, u32 cols, u32 lane) {
    const u32 n = cols >> 3u;
    const u32 o = (e + row * cols) >> 3u;
    float4 a = f4(0.0f);
    for (u32 j = lane; j < n; j += 32u) a = add4(a, d8(__ldg(&mats[o + j]), xbuf[2u * j], xbuf[2u * j + 1u]));
    return warp_reduce(hsum(a));
}
__device__ __forceinline__ float2 mv2_warp_sx2(const float*, const u32*, const uint4* mats, const float4* xbuf_a, const float4* xbuf_b, u32 ea, u32 eb, u32 row, u32 cols, u32 lane) {
    const u32 n = cols >> 3u;
    const u32 oa = (ea + row * cols) >> 3u, ob = (eb + row * cols) >> 3u;
    float4 a = f4(0.0f), b = f4(0.0f);
    for (u32 j = lane; j < n; j += 32u) {
        a = add4(a, d8(__ldg(&mats[oa + j]), xbuf_a[2u * j], xbuf_a[2u * j + 1u]));
        b = add4(b, d8(__ldg(&mats[ob + j]), xbuf_b[2u * j], xbuf_b[2u * j + 1u]));
    }
    return make_float2(warp_reduce(hsum(a)), warp_reduce(hsum(b)));
}
__device__ __forceinline__ float2 mv2r_warp_sx(const float*, const u32*, const uint4* mats, const float4* xbuf, u32 e, u32 ra, u32 rbb, u32 cols, u32 lane) {
    const u32 n = cols >> 3u;
    const u32 oa = (e + ra * cols) >> 3u, ob = (e + rbb * cols) >> 3u;
    float4 a = f4(0.0f), b = f4(0.0f);
    for (u32 j = lane; j < n; j += 32u) {
        const float4 v0 = xbuf[2u * j], v1 = xbuf[2u * j + 1u];
        a = add4(a, d8(__ldg(&mats[oa + j]), v0, v1));
        b = add4(b, d8(__ldg(&mats[ob + j]), v0, v1));
    }
    return make_float2(warp_reduce(hsum(a)), warp_reduce(hsum(b)));
}
__device__ __forceinline__ float mv_head_warp_sx(const float*, const u32* md, const uint4* head_mat, const float4* xbuf, u32 row, u32 lane) {
    const u32 hidden = md[0u], n = hidden >> 3u, o = (row * hidden) >> 3u;
    float4 a = f4(0.0f);
    for (u32 j = lane; j < n; j += 32u) a = add4(a, d8(__ldg(&head_mat[o + j]), xbuf[2u * j], xbuf[2u * j + 1u]));
    return warp_reduce(hsum(a));
}
#endif
#define FOLD_LANE(i, e, lid, v) fold_lane(small1, md, s1, i, e, lid, v)

// --------------------------------------------------------------- the norms
__device__ float4 norm_lanes(EW_ARGS, u32 lid, bool from_final, u32 wbase, u32 parts, float* wred, float& winv) {
    const u32 hidden = md[0u];
    const u32 n = hidden >> 2u;
    float4 v = f4(0.0f);
    float sq = 0.0f;
    if (lid < n) {
        v = hb4[lid];
        if (parts > 0u) v = add4(v, s4[(S_PARTS >> 2u) + lid]);
        hb4[lid] = v;
        sq = dot4(v, v);
    }
    sq = warp_reduce(sq);
    if ((lid & 31u) == 0u) wred[lid >> 5u] = sq;
    __syncthreads();
    if (lid == 0u) {
        float t = 0.0f;
        for (u32 w = 0u; w < 8u; w++) t += wred[w];
        winv = rsqrtf(t / (float)hidden + p.eps);
    }
    __syncthreads();
    if (lid < n) {
        float4 w = from_final ? final4[lid] : small4[(wbase >> 2u) + lid];
        if (p.flags & 1u) w = add4(f4(1.0f), w);
        v = scl4(mul4(v, w), winv);
        s4[lid] = v;
    }
    return v;
}
#define NORM_ARGS small1, md, head_mat, state1, l1, p, s1, mats, clusters1, final1, hb1, kv1

extern "C" __global__ void __launch_bounds__(256) ew_norm(EW_ARGS) {
    EW_Z;
    __shared__ float wred[8];
    __shared__ float winv;
    const u32 lid = threadIdx.x, r = rb(p);
    // The first layer of a run: layer 0, or the layer a run that starts
    // from ready rows begins at (flags bit 2: a lane continuing the router
    // probe's rows) — the row's RoPE table is made here and there is no
    // earlier FFN part to fold.
    const bool first = p.layer == 0u || (p.flags & 2u) != 0u;
    if (first && md[23u] != UMAX) {
        const u32 half = md[16u] >> 1u;
        if (lid < half) {
            const double ang = (double)p.position * (double)small1[md[23u] + lid];
            s1[S_ROPE + lid] = (float)cos(ang);
            s1[S_ROPE + half + lid] = (float)sin(ang);
        }
    }
    const float4 v = norm_lanes(NORM_ARGS, lid, false, md[r + 1u], first ? 0u : 1u, wred, winv);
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

extern "C" __global__ void __launch_bounds__(256) ew_post_norm(EW_ARGS) {
    EW_Z;
    __shared__ float wred[8];
    __shared__ float winv;
    const u32 lid = threadIdx.x, r = rb(p);
    const float4 v = norm_lanes(NORM_ARGS, lid, false, md[r + 2u], 1u, wred, winv);
    if (lid >= (md[0u] >> 2u)) return;
    FOLD_LANE(0u, md[r + 21u], lid, v);
    FOLD_LANE(1u, md[r + 22u], lid, v);
}

extern "C" __global__ void __launch_bounds__(256) ew_final_norm(EW_ARGS) {
    EW_Z;
    __shared__ float wred[256];
    __shared__ float winv;
    __shared__ float4 wx[256];
    const u32 lid = threadIdx.x;
    const float4 v = norm_lanes(NORM_ARGS, lid, true, 0u, 1u, wred, winv);
    const u32 n = md[0u] >> 2u;
    if (lid < n) {
        wx[lid] = v;
        FOLD_LANE(0u, md[30u], lid, v);
    }
    __syncthreads();
    const u32 nc = md[11u];
    if (lid < nc) {
        float4 z = f4(0.0f);
        for (u32 j = 0; j < n; j++) z = add4(z, mul4(clusters4[lid * n + j], wx[j]));
        wred[lid] = hsum(z);
    }
    __syncthreads();
    if (lid == 0u) {
        float mx = -FMAX;
        for (u32 j = 0; j < nc; j++) mx = fmaxf(mx, wred[j]);
        float se = 0.0f;
        for (u32 j = 0; j < nc; j++) se += expf(wred[j] - mx);
        winv = mx + logf(se);
    }
    __syncthreads();
    if (lid < nc) l1[p.vocab + lid] = wred[lid] - winv;
}

// ------------------------------------------------------------------- GDN (8 warps/block = 256)
extern "C" __global__ void __launch_bounds__(256) ew_gdn_project(EW_ARGS) {
    EW_Z;
    __shared__ float4 sx[256];
#if Q8
    __shared__ float4 sy[256];
#endif
    const u32 lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 r = rb(p), hidden = md[0u], nv = md[24u], vd = nv * md[27u], cdim = md[29u];
    const u32 row0 = blockIdx.x * 8u, id = row0 + warp;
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
    __syncthreads();
    if (id < cdim) {
        const float x = mv_warp_sx(small1, md, mats, sx, md[r + 56u], id, hidden, lane);
        if (lane == 0u) {
            const u32 kk = md[28u], ring = md[r + 25u], taps = md[r + 60u] + id * kk;
            float acc = x * small1[taps + kk - 1u];
            for (u32 j = 0; j + 1u < kk; j++) acc += state1[ring + j * cdim + id] * small1[taps + j];
            s1[S_GDN_CQ + id] = acc / (1.0f + expf(-acc));
            for (u32 j = 0; j + 2u < kk; j++) state1[ring + j * cdim + id] = state1[ring + (j + 1u) * cdim + id];
            if (kk > 1u) state1[ring + (kk - 2u) * cdim + id] = x;
        }
        return;
    }
    const u32 iz = id - cdim;
    if (iz < vd) {
        const float z = mv_warp_sx(small1, md, mats, sx, md[r + 57u], iz, hidden, lane);
        if (lane == 0u) s1[S_GDN_Z + iz] = z;
        return;
    }
    const u32 iab = iz - vd;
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

extern "C" __global__ void __launch_bounds__(256) ew_gdn_proj_b(EW_ARGS) {
    EW_Z;
    __shared__ float4 sx[256];
#if Q8
    __shared__ float4 sy[256];
#endif
    const u32 lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 r = rb(p), hidden = md[0u], nv = md[24u], vd = nv * md[27u], cdim = md[29u];
    const u32 row0 = blockIdx.x * 8u, id = row0 + warp;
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
    __syncthreads();
    if (id < cdim) {
        const float x = mv_warp_sx(small1, md, mats, sx, md[r + 56u], id, hidden, lane);
        if (lane == 0u) s1[S_GDN_QKV + id] = x;
        return;
    }
    const u32 iz = id - cdim;
    if (iz < vd) {
        const float z = mv_warp_sx(small1, md, mats, sx, md[r + 57u], iz, hidden, lane);
        if (lane == 0u) s1[S_GDN_Z + iz] = z;
        return;
    }
    const u32 iab = iz - vd;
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

extern "C" __global__ void __launch_bounds__(256) ew_gdn_out(EW_ARGS) {
    EW_Z;
    __shared__ float4 sx[256];
    const u32 lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 vd = md[24u] * md[27u], hidden = md[0u];
    const u32 id = blockIdx.x * 8u + warp;
    load_sx(sx, s4 + (S_GDN_O >> 2u), vd >> 2u, lid, 256u);
    __syncthreads();
    if (id >= hidden) return;
    const float y = mv_warp_sx(small1, md, mats, sx, md[rb(p) + 29u], id, vd, lane);
    if (lane == 0u) s1[S_PARTS + id] = y;
}

__device__ __forceinline__ float gdn_softplus(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

__device__ void gdn_step_one(EW_ARGS, u32 lid, u32 h, float4* wo, float4* wp, float* wred, float& wnq, float& wnk, float& winv) {
    const u32 nv = md[24u], nk = md[25u], dk = md[26u], dv = md[27u], kk = md[28u], cdim = md[29u];
    const u32 dv4 = dv >> 2u, dk4 = dk >> 2u, r = rb(p);
    const u32 ko = h / (nv / nk), kd = nk * dk;
    const u32 qb = (S_GDN_CQ + ko * dk) >> 2u, kb = (S_GDN_CQ + kd + ko * dk) >> 2u;
    float2 a = make_float2(0.0f, 0.0f);
    if (lid < dk4) {
        const float4 q = s4[qb + lid], k = s4[kb + lid];
        a = make_float2(dot4(q, q), dot4(k, k));
    }
    wo[lid] = make_float4(a.x, a.y, 0.0f, 0.0f);
    __syncthreads();
    if (lid == 0u) {
        float tx = 0.0f, ty = 0.0f;
        for (u32 j = 0; j < dk4; j++) {
            tx += wo[j].x;
            ty += wo[j].y;
        }
        wnq = tx;
        wnk = ty;
    }
    __syncthreads();
    const u32 blocks = 128u / dv4, col = lid % dv4, blk = lid / dv4;
    const bool live = blk < blocks;
    const u32 first = (blk * dk4) / blocks, end = ((blk + 1u) * dk4) / blocks;
    const u32 base = ((md[r + 25u] + (kk - 1u) * cdim + h * dk * dv) >> 2u) + col * dk;
    float4 kv = f4(0.0f);
    if (live) {
        for (u32 c4 = first; c4 < end; c4++) {
            const float4 kf = s4[kb + c4];
            const u32 b4 = base + 4u * c4;
            kv = add4(kv, add4(add4(scl4(state4[b4], kf.x), scl4(state4[b4 + 1u], kf.y)), add4(scl4(state4[b4 + 2u], kf.z), scl4(state4[b4 + 3u], kf.w))));
        }
    }
    wo[lid] = kv;
    __syncthreads();
    const float invq = 1.0f / (sqrtf(wnq + 1e-6f) * sqrtf((float)dk));
    const float invk = 1.0f / sqrtf(wnk + 1e-6f);
    float4 o = f4(0.0f);
    if (live) {
        kv = f4(0.0f);
        for (u32 b = 0; b < blocks; b++) kv = add4(kv, wo[col + b * dv4]);
        const float g = expf(-expf(small1[md[r + 61u] + h]) * gdn_softplus(s1[S_GDN_A + h] + small1[md[r + 62u] + h]));
        const float beta = 1.0f / (1.0f + expf(-s1[S_GDN_B + h]));
        const float4 vt = s4[((S_GDN_CQ + 2u * kd + h * dv) >> 2u) + col];
        const float4 delta = scl4(sub4(vt, scl4(kv, g * invk)), beta * invk);
        for (u32 c4 = first; c4 < end; c4++) {
            const float4 kf = s4[kb + c4], qf = s4[qb + c4];
            const u32 b4 = base + 4u * c4;
            const float4 s0 = add4(scl4(state4[b4], g), scl4(delta, kf.x));
            const float4 sa = add4(scl4(state4[b4 + 1u], g), scl4(delta, kf.y));
            const float4 s2 = add4(scl4(state4[b4 + 2u], g), scl4(delta, kf.z));
            const float4 s3 = add4(scl4(state4[b4 + 3u], g), scl4(delta, kf.w));
            state4[b4] = s0;
            state4[b4 + 1u] = sa;
            state4[b4 + 2u] = s2;
            state4[b4 + 3u] = s3;
            o = add4(o, add4(add4(scl4(s0, qf.x), scl4(sa, qf.y)), add4(scl4(s2, qf.z), scl4(s3, qf.w))));
        }
    }
    wp[lid] = o;
    __syncthreads();
    if (lid < dv4) {
        o = f4(0.0f);
        for (u32 b = 0; b < blocks; b++) o = add4(o, wp[col + b * dv4]);
        o = scl4(o, invq);
        wo[lid] = o;
        wred[lid] = dot4(o, o);
    }
    __syncthreads();
    if (lid == 0u) {
        float t = 0.0f;
        for (u32 j = 0; j < dv4; j++) t += wred[j];
        winv = 1.0f / sqrtf(t / (float)dv + p.eps);
    }
    __syncthreads();
    if (lid < dv4) {
        const u32 cell = ((h * dv) >> 2u) + lid;
        const float4 z = s4[(S_GDN_Z >> 2u) + cell];
        const float4 gate = make_float4(silu(z.x), silu(z.y), silu(z.z), silu(z.w));
        s4[(S_GDN_O >> 2u) + cell] = fold4(small1, md, md[r + 29u], cell, mul4(mul4(scl4(wo[lid], winv), small4[(md[r + 63u] >> 2u) + lid]), gate));
    }
}

extern "C" __global__ void __launch_bounds__(128) ew_gdn_step(EW_ARGS) {
    EW_Z;
    __shared__ float4 wo[128];
    __shared__ float4 wp[128];
    __shared__ float wred[64];
    __shared__ float wnq, wnk, winv;
    const u32 h = blockIdx.x;
    if (h >= md[24u]) return;
    gdn_step_one(NORM_ARGS, threadIdx.x, h, wo, wp, wred, wnq, wnk, winv);
}

extern "C" __global__ void __launch_bounds__(128) ew_gdn_step_n(EW_ARGS) {
    __shared__ float4 wo[128];
    __shared__ float4 wp[128];
    __shared__ float wred[64];
    __shared__ float wnq, wnk, winv;
    const u32 h = blockIdx.x;
    if (h >= md[24u]) return;
    float* const base = s1;
    for (u32 t = 0; t < p.count; t++) {
        s1 = base + (size_t)t * p.stride;
        gdn_step_one(NORM_ARGS, threadIdx.x, h, wo, wp, wred, wnq, wnk, winv);
    }
}

// The GDN recurrence of a chunk, one WARP per float4 column group (four value
// columns) of a head, all heads' groups across the grid: lane l keeps the
// state rows of key groups c4 = l, l + 32, ... in registers for the whole
// chunk, and every sum over the key rows (|q|, |k|, S^T k, S^T q) is a warp
// all-reduce — no block barrier inside a position. The same arithmetic as
// gdn_step_one, summed in another order. Each position's raw output
// (S_t^T q, times 1/(|q| sqrt(dk))) goes to S_GDN_O; the per-head output norm
// and the gate need every column and run in ew_gdn_out_norm.
#define GDN_R4MAX 4u
extern "C" __global__ void __launch_bounds__(128) ew_gdn_step_w(EW_ARGS) {
    const u32 nv = md[24u], nk = md[25u], dk = md[26u], dv = md[27u], kk = md[28u], cdim = md[29u];
    const u32 dv4 = dv >> 2u, dk4 = dk >> 2u, r = rb(p);
    const u32 lane = threadIdx.x & 31u;
    const u32 gcol = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    if (gcol >= nv * dv4) return;
    const u32 h = gcol / dv4, col = gcol % dv4;
    const u32 ko = h / (nv / nk), kd = nk * dk;
    const u32 qb = (S_GDN_CQ + ko * dk) >> 2u, kb = (S_GDN_CQ + kd + ko * dk) >> 2u;
    const u32 vb = ((S_GDN_CQ + 2u * kd + h * dv) >> 2u) + col;
    const u32 ob = (S_GDN_O >> 2u) + ((h * dv) >> 2u) + col;
    const u32 base = ((md[r + 25u] + (kk - 1u) * cdim + h * dk * dv) >> 2u) + col * dk;
    const float alog = expf(small1[md[r + 61u] + h]), dtb = small1[md[r + 62u] + h];
    float4 st[GDN_R4MAX][4];
#pragma unroll
    for (u32 j = 0; j < GDN_R4MAX; j++) {
        const u32 c4 = lane + 32u * j;
#pragma unroll
        for (u32 i = 0; i < 4u; i++) st[j][i] = (c4 < dk4) ? state4[base + 4u * c4 + i] : f4(0.0f);
    }
    for (u32 t = 0; t < p.count; t++) {
        float* const sr = s1 + (size_t)t * p.stride;
        float4* const sr4 = (float4*)sr;
        float4 qf[GDN_R4MAX], kf[GDN_R4MAX];
        float nq = 0.0f, nkk = 0.0f;
        float4 kv = f4(0.0f);
#pragma unroll
        for (u32 j = 0; j < GDN_R4MAX; j++) {
            const u32 c4 = lane + 32u * j;
            const bool on = c4 < dk4;
            qf[j] = on ? sr4[qb + c4] : f4(0.0f);
            kf[j] = on ? sr4[kb + c4] : f4(0.0f);
            nq += dot4(qf[j], qf[j]);
            nkk += dot4(kf[j], kf[j]);
            kv = add4(kv, add4(add4(scl4(st[j][0], kf[j].x), scl4(st[j][1], kf[j].y)), add4(scl4(st[j][2], kf[j].z), scl4(st[j][3], kf[j].w))));
        }
        nq = warp_all_sum(nq);
        nkk = warp_all_sum(nkk);
        kv = make_float4(warp_all_sum(kv.x), warp_all_sum(kv.y), warp_all_sum(kv.z), warp_all_sum(kv.w));
        const float invq = 1.0f / (sqrtf(nq + 1e-6f) * sqrtf((float)dk));
        const float invk = 1.0f / sqrtf(nkk + 1e-6f);
        const float g = expf(-alog * gdn_softplus(sr[S_GDN_A + h] + dtb));
        const float beta = 1.0f / (1.0f + expf(-sr[S_GDN_B + h]));
        const float4 delta = scl4(sub4(sr4[vb], scl4(kv, g * invk)), beta * invk);
        float4 o = f4(0.0f);
#pragma unroll
        for (u32 j = 0; j < GDN_R4MAX; j++) {
            st[j][0] = add4(scl4(st[j][0], g), scl4(delta, kf[j].x));
            st[j][1] = add4(scl4(st[j][1], g), scl4(delta, kf[j].y));
            st[j][2] = add4(scl4(st[j][2], g), scl4(delta, kf[j].z));
            st[j][3] = add4(scl4(st[j][3], g), scl4(delta, kf[j].w));
            o = add4(o, add4(add4(scl4(st[j][0], qf[j].x), scl4(st[j][1], qf[j].y)), add4(scl4(st[j][2], qf[j].z), scl4(st[j][3], qf[j].w))));
        }
        o = make_float4(warp_all_sum(o.x), warp_all_sum(o.y), warp_all_sum(o.z), warp_all_sum(o.w));
        if (lane == 0u) sr4[ob] = scl4(o, invq);
    }
#pragma unroll
    for (u32 j = 0; j < GDN_R4MAX; j++) {
        const u32 c4 = lane + 32u * j;
        if (c4 < dk4) {
#pragma unroll
            for (u32 i = 0; i < 4u; i++) state4[base + 4u * c4 + i] = st[j][i];
        }
    }
}

// ew_gdn_step_w's tail per (head, position): the RMS norm over the head's
// value columns, its weight, the silu(z) gate, the fold — gdn_step_one's.
extern "C" __global__ void __launch_bounds__(64) ew_gdn_out_norm(EW_ARGS) {
    EW_Z;
    __shared__ float wred[2];
    const u32 nv = md[24u], dv = md[27u], dv4 = dv >> 2u, r = rb(p), h = blockIdx.x, lid = threadIdx.x;
    if (h >= nv) return;
    const u32 cell = ((h * dv) >> 2u) + lid;
    float4 o = f4(0.0f);
    float sq = 0.0f;
    if (lid < dv4) {
        o = s4[(S_GDN_O >> 2u) + cell];
        sq = dot4(o, o);
    }
    sq = warp_all_sum(sq);
    if ((lid & 31u) == 0u) wred[lid >> 5u] = sq;
    __syncthreads();
    const float winv = 1.0f / sqrtf((wred[0] + wred[1]) / (float)dv + p.eps);
    if (lid < dv4) {
        const float4 z = s4[(S_GDN_Z >> 2u) + cell];
        const float4 gate = make_float4(silu(z.x), silu(z.y), silu(z.z), silu(z.w));
        s4[(S_GDN_O >> 2u) + cell] = fold4(small1, md, md[r + 29u], cell, mul4(mul4(scl4(o, winv), small4[(md[r + 63u] >> 2u) + lid]), gate));
    }
}

extern "C" __global__ void __launch_bounds__(32) ew_gdn_conv(EW_ARGS) {
    const u32 r = rb(p), cdim = md[29u], kk = md[28u], ring = md[r + 25u];
    const u32 id = blockIdx.x * 32u + threadIdx.x;
    if (id >= cdim) return;
    const u32 taps = md[r + 60u] + id * kk;
    float h[CONV_MAX];
    for (u32 j = 0; j + 1u < kk; j++) h[j] = state1[ring + j * cdim + id];
    for (u32 t = 0; t < p.count; t++) {
        float* const s = s1 + (size_t)t * p.stride;
        const float x = s[S_GDN_QKV + id];
        float acc = x * small1[taps + kk - 1u];
        for (u32 j = 0; j + 1u < kk; j++) acc += h[j] * small1[taps + j];
        s[S_GDN_CQ + id] = acc / (1.0f + expf(-acc));
        for (u32 j = 0; j + 2u < kk; j++) h[j] = h[j + 1u];
        if (kk > 1u) h[kk - 2u] = x;
    }
    for (u32 j = 0; j + 1u < kk; j++) state1[ring + j * cdim + id] = h[j];
}

// ------------------------------------------------------------ Fused Bounded Anchor
__device__ __forceinline__ u32 group_window(const float* small1, const u32* md, u32 kh) {
    if (md[22u] != UMAX) return (u32)small1[md[22u] + kh];
    return md[18u];
}
__device__ __forceinline__ u32 ring_slot(u32 pm, u32 d, u32 w) { return pm >= d ? pm - d : pm + w - d; }

extern "C" __global__ void __launch_bounds__(256) ew_anchor_project(EW_ARGS) {
    EW_Z;
    __shared__ float4 sx[256];
    const u32 lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 r = rb(p), hidden = md[0u], hd = md[9u];
    const u32 qrows = md[7u] * hd, krows = md[8u] * hd, half = md[16u] >> 1u;
    const u32 row0 = blockIdx.x * 8u, id = row0 + warp;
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
    __syncthreads();
    if (id < qrows) {
        const u32 rel = id % hd;
        if (rel < half) {
            const float2 q = mv2r_warp_sx(small1, md, mats, sx, md[r + 11u], id, id + half, hidden, lane);
            if (lane == 0u) {
                const float c = s1[S_ROPE + rel], sn = s1[S_ROPE + half + rel];
                s1[CP_Q + id] = q.x * c - q.y * sn;
                s1[CP_Q + id + half] = q.x * sn + q.y * c;
            }
        } else if (rel >= 2u * half) {
            const float q = mv_warp_sx(small1, md, mats, sx, md[r + 11u], id, hidden, lane);
            if (lane == 0u) s1[CP_Q + id] = q;
        }
        return;
    }
    const u32 ik = id - qrows, w = md[18u];
    if (ik < krows) {
        const u32 rel = ik % hd;
        const u32 o = md[r + 26u] + ((ik / hd) * w + p.position % w) * hd + rel;
        if (rel < half) {
            const float2 k = mv2r_warp_sx(small1, md, mats, sx, md[r + 12u], ik, ik + half, hidden, lane);
            if (lane == 0u) {
                const float c = s1[S_ROPE + rel], sn = s1[S_ROPE + half + rel];
                kv1[o] = k.x * c - k.y * sn;
                kv1[o + half] = k.x * sn + k.y * c;
            }
        } else if (rel >= 2u * half) {
            const float k = mv_warp_sx(small1, md, mats, sx, md[r + 12u], ik, hidden, lane);
            if (lane == 0u) kv1[o] = k;
        }
        return;
    }
    const u32 iv = ik - krows;
    if (iv >= krows) return;
    const float v = mv_warp_sx(small1, md, mats, sx, md[r + 13u], iv, hidden, lane);
    if (lane == 0u) {
        const u32 o = md[r + 26u] + ((iv / hd) * w + p.position % w) * hd + iv % hd;
        kv1[o + md[8u] * w * hd] = v;
    }
}

// Single-pass 8-warp Flash-style bounded attention (`<<<(qh, 1, z), 256>>>`):
// grid is 100% independent of position -> single static CUDA Graph per DevSeq!
extern "C" __global__ void __launch_bounds__(256) ew_attend_fused(EW_ARGS) {
    EW_Z;
    __shared__ float4 sq[32];
    __shared__ float4 sq_unrot[32];
    __shared__ float4 s_rope[32];
    __shared__ float w_m[8];
    __shared__ float w_l[8];
    __shared__ float4 w_acc[256];
    __shared__ float m_glob;
    __shared__ float l_glob;

    const u32 hq = blockIdx.x, lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 qheads = md[7u];
    if (hq >= qheads) return;
    const u32 hd = md[9u], n = hd >> 2u, w = md[18u], sink = md[20u], r = rb(p);
    const u32 kh = hq / (qheads / md[8u]);
    const u32 total = sink + min(p.position + 1u, group_window(small1, md, kh));
    const u32 half = md[16u] >> 1u, h4 = half >> 2u;

    if (lid < n) sq[lid] = s4[((CP_Q + hq * hd) >> 2u) + lid];
    if (lid < (md[16u] >> 2u)) s_rope[lid] = s4[(S_ROPE >> 2u) + lid];
    __syncthreads();
    if (lid < n) {
        if (lid < h4) {
            const float4 q0 = sq[lid], q1 = sq[lid + h4], c = s_rope[lid], sn = s_rope[lid + h4];
            sq_unrot[lid] = add4(mul4(q0, c), mul4(q1, sn));
        } else if (lid < 2u * h4) {
            const u32 i = lid - h4;
            const float4 q0 = sq[i], q1 = sq[i + h4], c = s_rope[i], sn = s_rope[i + h4];
            sq_unrot[lid] = sub4(mul4(q1, c), mul4(q0, sn));
        } else {
            sq_unrot[lid] = sq[lid];
        }
    }
    __syncthreads();

    const u32 pm = p.position % w;
    const u32 kb = md[r + 26u] + kh * w * hd;
    const u32 vb = md[r + 26u] + md[8u] * w * hd + kh * w * hd;
    const float inv_hd = rsqrtf((float)hd);

    float mw = -FMAX;
    float lw = 0.0f;
    float4 ow = f4(0.0f);

    for (u32 u = warp; u < total; u += 8u) {
        float d = 0.0f;
        float4 v4 = f4(0.0f);
        if (u < sink) {
            if (lane < n) {
                const u32 ko = ((md[r + 27u] + (kh * sink + u) * hd) >> 2u) + lane;
                const u32 vo = ((md[r + 28u] + (kh * sink + u) * hd) >> 2u) + lane;
                d = dot4(sq_unrot[lane], small4[ko]);
                v4 = small4[vo];
            }
        } else {
            const u32 slot = ring_slot(pm, u - sink, w);
            if (lane < n) {
                const u32 ko = ((kb + slot * hd) >> 2u) + lane;
                const u32 vo = ((vb + slot * hd) >> 2u) + lane;
                d = dot4(sq[lane], kv4[ko]);
                v4 = kv4[vo];
            }
        }
        const float score = warp_all_sum(d) * inv_hd;
        const float m_new = fmaxf(mw, score);
        const float e_old = (lw > 0.0f) ? expf(mw - m_new) : 0.0f;
        const float e_cur = expf(score - m_new);
        lw = lw * e_old + e_cur;
        mw = m_new;
        if (lane < n) ow = add4(scl4(ow, e_old), scl4(v4, e_cur));
    }

    if (lane == 0u) {
        w_m[warp] = mw;
        w_l[warp] = lw;
    }
    if (lane < n) w_acc[warp * 32u + lane] = ow;
    __syncthreads();

    if (lid == 0u) {
        float mg = -FMAX;
        for (u32 w0 = 0u; w0 < 8u; w0++) {
            if (w_l[w0] > 0.0f) mg = fmaxf(mg, w_m[w0]);
        }
        float lg = 0.0f;
        for (u32 w0 = 0u; w0 < 8u; w0++) {
            if (w_l[w0] > 0.0f) lg += w_l[w0] * expf(w_m[w0] - mg);
        }
        m_glob = mg;
        l_glob = 1.0f / fmaxf(lg, 1e-20f);
    }
    __syncthreads();

    if (lid < n) {
        float4 acc = f4(0.0f);
        for (u32 w0 = 0u; w0 < 8u; w0++) {
            if (w_l[w0] > 0.0f) acc = add4(acc, scl4(w_acc[w0 * 32u + lid], expf(w_m[w0] - m_glob)));
        }
        s4[((CP_ATT + hq * hd) >> 2u) + lid] =
            fold4(small1, md, md[r + 14u], ((hq * hd) >> 2u) + lid, scl4(acc, l_glob));
    }
}

extern "C" __global__ void __launch_bounds__(256) ew_anchor_out(EW_ARGS) {
    EW_Z;
    __shared__ float4 sx[256];
    const u32 lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 cols = md[7u] * md[9u], hidden = md[0u];
    const u32 id = blockIdx.x * 8u + warp;
    load_sx(sx, s4 + (CP_ATT >> 2u), cols >> 2u, lid, 256u);
    __syncthreads();
    if (id >= hidden) return;
    const float y = mv_warp_sx(small1, md, mats, sx, md[rb(p) + 14u], id, cols, lane);
    if (lane == 0u) s1[S_PARTS + id] = y;
}

// --------------------------------------------------------- Parallel Router + FFN
extern "C" __global__ void __launch_bounds__(256) ew_route_experts(EW_ARGS) {
    EW_Z;
    __shared__ float4 sx[256];
    __shared__ float comps_val[256];
    const u32 lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 expert = blockIdx.x, r = rb(p), hidden = md[0u], n4 = hidden >> 2u;
    const u32 ne = md[r + 16u], rank = md[r + 20u], comps = rank + 1u;
    if (expert >= ne) return;
    load_sx(sx, s4, n4, lid, 256u);
    __syncthreads();
    const u32 mu = (md[r + 17u] + expert * hidden) >> 2u;
    for (u32 c = warp; c < comps; c += 8u) {
        float4 z = f4(0.0f);
        if (c == 0u) {
            for (u32 j = lane; j < n4; j += 32u) {
                const float4 d = sub4(sx[j], small4[mu + j]);
                z = add4(z, mul4(d, d));
            }
        } else {
            const u32 u = (md[r + 18u] + (expert * rank + c - 1u) * hidden) >> 2u;
            for (u32 j = lane; j < n4; j += 32u) z = add4(z, mul4(sub4(sx[j], small4[mu + j]), small4[u + j]));
        }
        const float sum = warp_reduce(hsum(z));
        if (lane == 0u) comps_val[c] = sum;
    }
    __syncthreads();
    if (lid == 0u) {
        const float d2 = comps_val[0];
        float pn = 0.0f;
        for (u32 c = 1u; c <= rank; c++) {
            const float v = comps_val[c];
            pn += v * v;
        }
        const float err = d2 - pn;
        float score = small1[md[r + 19u] + expert] - err;
        const u32 so = md[r + 30u];
        if (so != UMAX && err > small1[so + expert]) score = small1[so + ne];
        s1[S_ROUTE_REDUCED + expert] = score;
    }
}

extern "C" __global__ void __launch_bounds__(256) ew_route_pick(EW_ARGS) {
    EW_Z;
    __shared__ u32 wsel;
    const u32 lid = threadIdx.x, r = rb(p), ne = md[r + 16u], n4 = md[0u] >> 2u;
    if (lid == 0u) {
        u32 best = 0u;
        float top = s1[S_ROUTE_REDUCED];
        for (u32 e = 1u; e < ne; e++) {
            const float sc = s1[S_ROUTE_REDUCED + e];
            if (sc > top) {
                top = sc;
                best = e;
            }
        }
        wsel = best;
        s1[S_SEL] = (float)best;
    }
    __syncthreads();
    if (lid < n4) {
        const u32 sel = wsel;
        const float4 v = s4[lid];
        FOLD_LANE(2u, md[r + 32u + sel * 3u], lid, v);
        FOLD_LANE(3u, md[r + 33u + sel * 3u], lid, v);
    }
}

extern "C" __global__ void __launch_bounds__(256) ew_ffn_up(EW_ARGS) {
    EW_Z;
    __shared__ float4 sx[256];
#if Q8
    __shared__ float4 sy[256];
#endif
    const u32 lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 r = rb(p), hidden = md[0u], inter = md[1u];
    const u32 moe = md[r + 15u] == 1u ? 1u : 0u;
    const u32 row0 = blockIdx.x * 8u, id = row0 + warp;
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
    __syncthreads();
    if (is_exp) {
        if (id >= inter) return;
        const u32 sel = (u32)s1[S_SEL];
#if Q8
        const float2 gu = mv2_warp_sx2(small1, md, mats, sx, sy, md[r + 32u + sel * 3u], md[r + 33u + sel * 3u], id, hidden, lane);
#else
        const float2 gu = mv2_warp_sx2(small1, md, mats, sx, sx, md[r + 32u + sel * 3u], md[r + 33u + sel * 3u], id, hidden, lane);
#endif
        if (lane == 0u) s1[S_G + id] = fold1(small1, md, md[r + 34u + sel * 3u], id, silu(gu.x) * gu.y);
    } else {
        const u32 sid = moe ? (id - inter) : id;
        if (sid >= inter) return;
#if Q8
        const float2 gu = mv2_warp_sx2(small1, md, mats, sx, sy, md[r + 21u], md[r + 22u], sid, hidden, lane);
#else
        const float2 gu = mv2_warp_sx2(small1, md, mats, sx, sx, md[r + 21u], md[r + 22u], sid, hidden, lane);
#endif
        if (lane == 0u) s1[S_UP + sid] = fold1(small1, md, md[r + 23u], sid, silu(gu.x) * gu.y);
    }
}

extern "C" __global__ void __launch_bounds__(256) ew_ffn_down(EW_ARGS) {
    EW_Z;
    __shared__ float4 sx[512];
    const u32 lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 r = rb(p), hidden = md[0u], inter = md[1u];
    const u32 id = blockIdx.x * 8u + warp;
    load_sx(sx, s4 + (S_UP >> 2u), inter >> 2u, lid, 256u);
    __syncthreads();
    float y = (id < hidden) ? mv_warp_sx(small1, md, mats, sx, md[r + 23u], id, inter, lane) : 0.0f;
    if (md[r + 15u] == 1u) {
        __syncthreads();
        load_sx(sx, s4 + (S_G >> 2u), inter >> 2u, lid, 256u);
        __syncthreads();
        if (id < hidden) {
            const u32 sel = (u32)s1[S_SEL];
            y += mv_warp_sx(small1, md, mats, sx, md[r + 34u + sel * 3u], id, inter, lane);
        }
    }
    if (id < hidden && lane == 0u) s1[S_PARTS + id] = y;
}

// Routed-expert-only FFN kernels used alongside Tensor Core shared FFN in run_chunk
extern "C" __global__ void __launch_bounds__(256) ew_ffn_up_exp(EW_ARGS) {
    EW_Z;
    __shared__ float4 sx[256];
    const u32 lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 r = rb(p), hidden = md[0u], inter = md[1u];
    const u32 id = blockIdx.x * 8u + warp;
    load_sx(sx, s4 + (S_NORM >> 2u), hidden >> 2u, lid, 256u);
    __syncthreads();
    if (id >= inter) return;
    const u32 sel = (u32)s1[S_SEL];
    const float2 gu = mv2_warp_sx2(small1, md, mats, sx, sx, md[r + 32u + sel * 3u], md[r + 33u + sel * 3u], id, hidden, lane);
    if (lane == 0u) s1[S_G + id] = silu(gu.x) * gu.y;
}

extern "C" __global__ void __launch_bounds__(256) ew_ffn_down_exp_add(EW_ARGS) {
    EW_Z;
    __shared__ float4 sx[512];
    const u32 lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 r = rb(p), hidden = md[0u], inter = md[1u];
    const u32 id = blockIdx.x * 8u + warp;
    load_sx(sx, s4 + (S_G >> 2u), inter >> 2u, lid, 256u);
    __syncthreads();
    if (id >= hidden) return;
    const u32 sel = (u32)s1[S_SEL];
    const float y = mv_warp_sx(small1, md, mats, sx, md[r + 34u + sel * 3u], id, inter, lane);
    if (lane == 0u) s1[S_PARTS + id] += y;
}

extern "C" __global__ void __launch_bounds__(256) ew_head(EW_ARGS) {
    EW_Z;
    __shared__ float4 sx[256];
    __shared__ float wred[256];
    __shared__ float winv;
    const u32 lid = threadIdx.x, warp = lid >> 5u, lane = lid & 31u;
    const u32 cl = blockIdx.x, cs = md[12u];
    if (cl >= md[11u]) return;
    const u32 start = cl * cs;
    const float g = l1[p.vocab + cl];
    if (g < p.phase_mass) {
        for (u32 j = lid; j < cs; j += 256u) l1[start + j] = DROPPED;
        return;
    }
    load_sx(sx, s4 + (x_slot_word(0u)), md[0u] >> 2u, lid, 256u);
    __syncthreads();
    for (u32 j = warp; j < cs; j += 8u) {
        const float dot = mv_head_warp_sx(small1, md, head_mat, sx, start + j, lane);
        if (lane == 0u) wred[j] = dot;
    }
    __syncthreads();
    if (lid == 0u) {
        float m = -FMAX;
        for (u32 j = 0u; j < cs; j++) m = fmaxf(m, wred[j]);
        float se = 0.0f;
        for (u32 j = 0u; j < cs; j++) se += expf(wred[j] - m);
        winv = g - (m + logf(se));
    }
    __syncthreads();
    for (u32 j = lid; j < cs; j += 256u) l1[start + j] = wred[j] + winv;
}

// ------------------------------------------------ Tensor Core prefill helpers
__device__ __forceinline__ u16 f32_to_u16(float f) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

extern "C" __global__ void __launch_bounds__(256) ew_pack_plane_f16(
    const float* __restrict__ s_base, u16* __restrict__ out_f16, u32 plane, u32 cols, u32 stride
) {
    const u32 t = blockIdx.z;
    const float* src = s_base + (size_t)t * stride + plane;
    u16* dst = out_f16 + (size_t)t * cols;
    for (u32 i = blockIdx.x * 256u + threadIdx.x; i < cols; i += gridDim.x * 256u) {
        dst[i] = f32_to_u16(src[i]);
    }
}

extern "C" __global__ void __launch_bounds__(256) ew_scatter_plane(
    const float* __restrict__ y_f32, float* __restrict__ s_base, u32 plane, u32 cols, u32 stride, u32 add_mode
) {
    const u32 t = blockIdx.z;
    const float* src = y_f32 + (size_t)t * cols;
    float* dst = s_base + (size_t)t * stride + plane;
    for (u32 i = blockIdx.x * 256u + threadIdx.x; i < cols; i += gridDim.x * 256u) {
        if (add_mode) dst[i] += src[i];
        else dst[i] = src[i];
    }
}

extern "C" __global__ void __launch_bounds__(256) ew_silu_mul_pack_f16(
    const float* __restrict__ g_f32, const float* __restrict__ u_f32, u16* __restrict__ out_f16, u32 total
) {
    for (u32 i = blockIdx.x * 256u + threadIdx.x; i < total; i += gridDim.x * 256u) {
        out_f16[i] = f32_to_u16(silu(g_f32[i]) * u_f32[i]);
    }
}

// Routed experts of a chunk as GEMMs: expert `e`'s gated product for every
// row, zero on the rows whose pick (S_SEL) is another expert — those rows'
// share of e's down GEMM is then exactly zero, so the four down GEMMs can
// accumulate into one output.
extern "C" __global__ void __launch_bounds__(256) ew_expert_glu_mask_f16(
    const float* __restrict__ g_f32, const float* __restrict__ u_f32, const float* __restrict__ s_base,
    u16* __restrict__ out_f16, u32 inter, u32 count, u32 stride, u32 e
) {
    const u32 total = inter * count;
    for (u32 i = blockIdx.x * 256u + threadIdx.x; i < total; i += gridDim.x * 256u) {
        const u32 t = i / inter;
        const bool on = (u32)s_base[(size_t)t * stride + S_SEL] == e;
        out_f16[i] = f32_to_u16(on ? silu(g_f32[i]) * u_f32[i] : 0.0f);
    }
}

extern "C" __global__ void __launch_bounds__(256) ew_scatter_anchor_qkv(
    const float* __restrict__ yq, const float* __restrict__ yk, const float* __restrict__ yv,
    float* __restrict__ s_base, float* __restrict__ kv1,
    u32 stride, u32 position, u32 w, u32 qrows, u32 krows, u32 hd, u32 half, u32 kv_ring_off, u32 kvh
) {
    const u32 t = blockIdx.z;
    float* s = s_base + (size_t)t * stride;
    const u32 pos = position + t;
    const float* q_src = yq + (size_t)t * qrows;
    const float* k_src = yk + (size_t)t * krows;
    const float* v_src = yv + (size_t)t * krows;
    for (u32 id = blockIdx.x * 256u + threadIdx.x; id < qrows; id += gridDim.x * 256u) {
        const u32 rel = id % hd;
        if (rel < half) {
            const float c = s[S_ROPE + rel], sn = s[S_ROPE + half + rel];
            const float x0 = q_src[id], x1 = q_src[id + half];
            s[CP_Q + id] = x0 * c - x1 * sn;
            s[CP_Q + id + half] = x0 * sn + x1 * c;
        } else if (rel >= 2u * half) {
            s[CP_Q + id] = q_src[id];
        }
    }
    for (u32 id = blockIdx.x * 256u + threadIdx.x; id < krows; id += gridDim.x * 256u) {
        const u32 rel = id % hd;
        const u32 o = kv_ring_off + ((id / hd) * w + pos % w) * hd + rel;
        if (rel < half) {
            const float c = s[S_ROPE + rel], sn = s[S_ROPE + half + rel];
            const float x0 = k_src[id], x1 = k_src[id + half];
            kv1[o] = x0 * c - x1 * sn;
            kv1[o + half] = x0 * sn + x1 * c;
        } else if (rel >= 2u * half) {
            kv1[o] = k_src[id];
        }
        kv1[o + kvh * w * hd] = v_src[id];
    }
}
