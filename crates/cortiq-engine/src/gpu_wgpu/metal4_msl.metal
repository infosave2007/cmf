// Metal 4 `matmul2d` kernels for `gpu_wgpu::qwen4` (`metal4.rs`).
// Reaches the matrix units in the GPU cores of Apple10 (M5, A19) directly
// over wgpu-shared StorageModeShared MTLBuffers — zero copy, no extra submit.
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifndef M4_M
#define M4_M 32
#define M4_N 32
#define M4_SG 1
#endif
#if M4_SG == 1
#define M4_SCOPE execution_simdgroup
#define M4_BARRIER() simdgroup_barrier(mem_flags::mem_threadgroup)
#define M4_NEXT_BARRIER() ((void)0)
#else
#define M4_SCOPE execution_simdgroups<M4_SG>
#define M4_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup)
#define M4_NEXT_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup)
#endif

#ifndef M4_MOE_M
#define M4_MOE_M 32
#define M4_MOE_N 32
#define M4_MOE_SG 1
#endif
#if M4_MOE_SG == 1
#define M4_MOE_SCOPE execution_simdgroup
#define M4_MOE_BARRIER() simdgroup_barrier(mem_flags::mem_threadgroup)
#define M4_MOE_NEXT_BARRIER() ((void)0)
#else
#define M4_MOE_SCOPE execution_simdgroups<M4_MOE_SG>
#define M4_MOE_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup)
#define M4_MOE_NEXT_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup)
#endif

struct M4Args {
    uint nb;       // batch rows
    uint rows;     // weight rows
    uint cols;     // weight columns
    uint ldx;      // floats between rows of X (m4_x16 / m4_moe_gather_x16)
    uint ldy;      // floats between rows of Y
    uint y_off;    // element offset into Y
    uint flags;    // x16: 1=col field, 2=group sums, 8=f32 field (hcq)
                   // mm:  1=SiLU(v*inv), 2=sigmoid(v), 4=row scales, 8=f32 scales (hcq)
    uint inv_bits; // f32 bits of `inv` for SiLU(v*inv)
    uint rs_off;   // byte offset of row scales inside W (Q8_2f / hcq)
    uint cf_off;   // byte offset of column field inside W (Q8_2f / hcq)
    uint pad[2];
};

struct M4MoeArgs {
    uint nw;            // nt * slots
    uint rows;          // output rows (inter for gu, hidden for dn)
    uint cols;          // input cols (hidden for gu, inter for dn)
    uint ldx;           // floats between rows of x2 (for gather)
    uint slots;         // slots per token (top_k + 1)
    uint mat_bytes;     // bytes per expert matrix in arena segment
    uint segment_slots; // experts per arena segment buffer
    uint n_segs;        // number of arena segment buffers bound (<= 8)
};

// Convert X `[nb][cols]` (row stride `ldx` floats) to f16 with per-row power-of-two
// scale in `up[row]` (overflow guard above 2^14).
// flags: 1 = multiply by column field (`half` unless flag 8 = `float`), 2 = emit 32-col sums.
kernel void m4_x16(
    device const float* xs    [[buffer(0)]],
    device half*        out   [[buffer(1)]],
    device float*       up    [[buffer(2)]],
    device const uchar* wraw  [[buffer(3)]],
    device float*       sums  [[buffer(4)]],
    constant M4Args&    p     [[buffer(5)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint row  [[threadgroup_position_in_grid]])
{
    threadgroup float part[8];
    if (row >= p.nb) return;
    device const float* xrow = xs + (ulong)row * p.ldx;
    device const packed_half4* f16 = (device const packed_half4*)(wraw + p.cf_off);
    device const float4* f32 = (device const float4*)(wraw + p.cf_off);
    device half4* o = (device half4*)(out + (ulong)row * p.cols);
    const uint n4 = p.cols / 4u;
    const bool col = (p.flags & 1u) != 0u;
    const bool col_f32 = (p.flags & 8u) != 0u;
    auto load_v = [&](uint i) -> float4 {
        float4 v = float4(xrow[i * 4u], xrow[i * 4u + 1u], xrow[i * 4u + 2u], xrow[i * 4u + 3u]);
        if (col) {
            v *= col_f32 ? f32[i] : float4(half4(f16[i]));
        }
        return v;
    };
    float4 m4 = 0.0f;
    for (uint i = tid; i < n4; i += 256u) {
        const float4 v = load_v(i);
        m4 = max(m4, fabs(v));
        o[i] = half4(v);
    }
    const float m = simd_max(max(max(m4.x, m4.y), max(m4.z, m4.w)));
    if (lane == 0u) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = 0.0f;
    for (uint q = 0u; q < 8u; ++q) top = max(top, part[q]);
    const float e = top > 16384.0f ? ceil(log2(top / 16384.0f)) : 0.0f;
    if (tid == 0u) up[row] = exp2(e);
    if (e > 0.0f) {
        const float s = exp2(-e);
        for (uint i = tid; i < n4; i += 256u) o[i] = half4(load_v(i) * s);
    }
    if ((p.flags & 2u) == 0u) return;
    threadgroup_barrier(mem_flags::mem_device);
    const uint ng = p.cols / 32u;
    for (uint g = tid; g < ng; g += 256u) {
        float4 a = 0.0f;
        for (uint i = 0u; i < 8u; ++i) a += float4(o[g * 8u + i]);
        sums[(ulong)row * ng + g] = a.x + a.y + a.z + a.w;
    }
}

// Gather X for MoE winners in sorted order `ord[w] / slots`, convert to contiguous f16,
// emit per-row `up[w]` and 32-column `sums[w * gpr + g]`.
kernel void m4_moe_gather_x16(
    device const float* xs    [[buffer(0)]],
    device const uint*  ord   [[buffer(1)]],
    device half*        out   [[buffer(2)]],
    device float*       up    [[buffer(3)]],
    device float*       sums  [[buffer(4)]],
    constant M4MoeArgs& p     [[buffer(5)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint w    [[threadgroup_position_in_grid]])
{
    threadgroup float part[8];
    if (w >= p.nw) return;
    const uint tok = ord[w] / p.slots;
    device const float* xrow = xs + (ulong)tok * p.ldx;
    device half4* o = (device half4*)(out + (ulong)w * p.cols);
    const uint n4 = p.cols / 4u;
    float4 m4 = 0.0f;
    for (uint i = tid; i < n4; i += 256u) {
        const float4 v = float4(xrow[i * 4u], xrow[i * 4u + 1u], xrow[i * 4u + 2u], xrow[i * 4u + 3u]);
        m4 = max(m4, fabs(v));
        o[i] = half4(v);
    }
    const float m = simd_max(max(max(m4.x, m4.y), max(m4.z, m4.w)));
    if (lane == 0u) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = 0.0f;
    for (uint q = 0u; q < 8u; ++q) top = max(top, part[q]);
    const float e = top > 16384.0f ? ceil(log2(top / 16384.0f)) : 0.0f;
    if (tid == 0u) up[w] = exp2(e);
    if (e > 0.0f) {
        const float s = exp2(-e);
        for (uint i = tid; i < n4; i += 256u) {
            const float4 v = float4(xrow[i * 4u], xrow[i * 4u + 1u], xrow[i * 4u + 2u], xrow[i * 4u + 3u]);
            o[i] = half4(v * s);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    const uint ng = p.cols / 32u;
    for (uint g = tid; g < ng; g += 256u) {
        float4 a = 0.0f;
        for (uint i = 0u; i < 8u; ++i) a += float4(o[g * 8u + i]);
        sums[(ulong)w * ng + g] = a.x + a.y + a.z + a.w;
    }
}

template <typename W>
static inline void m4_dense_body(
    device half*        X,
    device W*           Wp,
    device float*       Y,
    device const float* up,
    device const uchar* wraw,
    constant M4Args&    p,
    uint2               tg)
{
    const int nb = int(p.nb), rows = int(p.rows), cols = int(p.cols);
    auto A = tensor(X, dextents<int, 2>(cols, nb), array<int, 2>{1, cols});
    auto B = tensor(Wp, dextents<int, 2>(cols, rows), array<int, 2>{1, cols});
    auto C = tensor(Y + p.y_off, dextents<int, 2>(rows, nb), array<int, 2>{1, int(p.ldy)});
    constexpr auto desc = matmul2d_descriptor(M4_M, M4_N, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, M4_SCOPE> op;
    const int r0 = int(tg.x) * M4_N, b0 = int(tg.y) * M4_M;
    auto a = A.slice(0, b0);
    auto b = B.slice(0, r0);
    auto c = C.slice(r0, b0);
    auto t = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, t);
    const bool scaled = (p.flags & 4u) != 0u;
    const bool sc_f32 = (p.flags & 8u) != 0u;
    const bool do_silu = (p.flags & 1u) != 0u;
    const bool do_sigm = (p.flags & 2u) != 0u;
    const float inv = as_type<float>(p.inv_bits);
    device const half* rs16 = (device const half*)(wraw + p.rs_off);
    device const float* rs32 = (device const float*)(wraw + p.rs_off);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < t.get_capacity(); ++i) {
        if (!t.is_valid_element(i)) continue;
        const auto ix = t.get_multidimensional_index(i);
        const int r = min(r0 + int(ix[0]), rows - 1), n = min(b0 + int(ix[1]), nb - 1);
        float v = t[i] * up[n];
        if (scaled) v *= sc_f32 ? rs32[r] : float(rs16[r]);
        if (do_silu) {
            const float z = v * inv;
            v = z / (1.0f + exp(-z));
        } else if (do_sigm) {
            v = 1.0f / (1.0f + exp(-v));
        }
        t[i] = v;
    }
    t.store(c);
}

#define M4_MM_PARAMS(W) \
    device half*        X    [[buffer(0)]], \
    device W*           Wp   [[buffer(1)]], \
    device float*       Y    [[buffer(2)]], \
    device const float* up   [[buffer(3)]], \
    device const uchar* wraw [[buffer(4)]], \
    constant M4Args&    p    [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]]

kernel void m4_mm_i8(M4_MM_PARAMS(int8_t)) { m4_dense_body(X, Wp, Y, up, wraw, p, tg); }
kernel void m4_mm_f16(M4_MM_PARAMS(half))  { m4_dense_body(X, Wp, Y, up, wraw, p, tg); }

// Decode q4tp group scales into f32 (`scales[row * gpr + g]`).
kernel void m4_q4tp_scales(
    device const uchar* q      [[buffer(0)]],
    device float*       scales [[buffer(1)]],
    constant M4Args&    p      [[buffer(5)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint gpr = p.cols / 32u;
    if (at.x >= gpr || at.y >= p.rows) return;
    const ulong params = (ulong)p.rows * gpr * 16ul;
    const ulong codes = params + (ulong)p.rows * 4ul;
    const uint bit = at.x * 5u, shf = bit & 7u;
    device const uchar* cp = q + codes + (ulong)at.y * ((gpr * 5u + 7u) / 8u) + (bit >> 3u);
    const uint code = (((uint)cp[0] | ((shf > 3u) ? ((uint)cp[1] << 8) : 0u)) >> shf) & 31u;
    device const half* row = (device const half*)(q + params + (ulong)at.y * 4ul);
    scales[(ulong)at.y * gpr + at.x] = exp2((float)row[0] + (float)code * (float)row[1]);
}

// Expand q4tp weights into f16 (Apple9 / non-int4b fallback).
kernel void m4_q4tp_plane(
    device const uchar* q      [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device half*        out    [[buffer(2)]],
    constant M4Args&    p      [[buffer(5)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint gpr = p.cols / 32u;
    if (at.x >= p.cols / 8u || at.y >= p.rows) return;
    const uint w = *(device const uint*)(q + ((ulong)at.y * gpr * 4ul + at.x) * 4ul);
    const float s = scales[(ulong)at.y * gpr + at.x / 4u];
    const uint4 lo = (uint4(w) >> uint4(0u, 4u, 8u, 12u)) & 15u;
    const uint4 hi = (uint4(w) >> uint4(16u, 20u, 24u, 28u)) & 15u;
    device half4* o = (device half4*)(out + (ulong)at.y * p.cols + at.x * 8u);
    o[0] = half4((float4(lo) - 8.0f) * s);
    o[1] = half4((float4(hi) - 8.0f) * s);
}

static inline uint m4_q4tp_code_of(
    device const uchar* q,
    ulong codes_off,
    uint  cst,
    uint  row,
    uint  g)
{
    const uint bit = g * 5u, shf = bit & 7u;
    device const uchar* cp = q + codes_off + (ulong)row * cst + (bit >> 3u);
    return (((uint)cp[0] | ((shf > 3u) ? ((uint)cp[1] << 8) : 0u)) >> shf) & 31u;
}

static inline void m4_q4tp_param_of(
    device const uchar* q,
    ulong params_off,
    uint  row,
    thread float& lo,
    thread float& st)
{
    device const half* rp = (device const half*)(q + params_off + (ulong)row * 4ul);
    lo = (float)rp[0];
    st = (float)rp[1];
}

static inline device uchar* m4_pick_seg(
    uint seg,
    device uchar* b0, device uchar* b1, device uchar* b2, device uchar* b3,
    device uchar* b4, device uchar* b5, device uchar* b6, device uchar* b7)
{
    switch (seg) {
        case 0u: return b0;
        case 1u: return b1;
        case 2u: return b2;
        case 3u: return b3;
        case 4u: return b4;
        case 5u: return b5;
        case 6u: return b6;
        default: return b7;
    }
}

#if __HAVE_INT4B_FORMAT_TYPE__

// Dense q4tp GEMM on Apple10 4-bit `matmul2d`, decoding TM_N row scales in threadgroup memory per group.
kernel void m4_mm_q4tp_nib(
    device half*        X    [[buffer(0)]],
    device uchar*       Wp   [[buffer(1)]],
    device float*       Y    [[buffer(2)]],
    device const float* up   [[buffer(3)]],
    device const float* sums [[buffer(4)]],
    constant M4Args&    p    [[buffer(5)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    threadgroup float lo[M4_N];
    threadgroup float st[M4_N];
    threadgroup float sc[M4_N];
    threadgroup float sm[M4_M];
    const int nb = int(p.nb), rows = int(p.rows), cols = int(p.cols), gpr = cols / 32;
    const ulong params_off = (ulong)p.rows * uint(gpr) * 16ul;
    const ulong codes_off  = params_off + (ulong)p.rows * 4ul;
    const uint  cst        = (uint(gpr) * 5u + 7u) / 8u;
    auto A = tensor(X, dextents<int, 2>(cols, nb), array<int, 2>{1, cols});
    auto B = tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(
        Wp, dextents<int, 2>(cols, rows), array<int, 2>{1, cols});
    auto C = tensor(Y + p.y_off, dextents<int, 2>(rows, nb), array<int, 2>{1, int(p.ldy)});
    constexpr auto desc = matmul2d_descriptor(M4_M, M4_N, 32, false, true, false);
    matmul2d<desc, M4_SCOPE> op;
    const int r0 = int(tg.x) * M4_N, b0 = int(tg.y) * M4_M;
    for (uint rl = tid; rl < uint(M4_N); rl += 32u * M4_SG) {
        const uint rr = min(uint(r0) + rl, uint(rows - 1));
        float lv, sv;
        m4_q4tp_param_of(Wp, params_off, rr, lv, sv);
        lo[rl] = lv;
        st[rl] = sv;
    }
    M4_BARRIER();
    auto a0 = A.slice(0, b0);
    auto b0s = B.slice(0, r0);
    auto c = C.slice(r0, b0);
    auto t = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0s), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0s), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (int g = 0; g < gpr; ++g) {
        for (uint rl = tid; rl < uint(M4_N); rl += 32u * M4_SG) {
            const uint rr = min(uint(r0) + rl, uint(rows - 1));
            sc[rl] = exp2(lo[rl] + float(m4_q4tp_code_of(Wp, codes_off, cst, rr, uint(g))) * st[rl]);
        }
        for (uint ml = tid; ml < uint(M4_M); ml += 32u * M4_SG) {
            const int n = min(b0 + int(ml), nb - 1);
            sm[ml] = 8.0f * sums[n * gpr + g];
        }
        M4_BARRIER();
        auto a = A.slice(g * 32, b0);
        auto b = B.slice(g * 32, r0);
        op.run(a, b, t);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < t.get_capacity(); ++i) {
            if (!t.is_valid_element(i)) continue;
            const auto ix = t.get_multidimensional_index(i);
            acc[i] += (t[i] - sm[int(ix[1])]) * sc[int(ix[0])];
        }
        M4_NEXT_BARRIER();
    }
    const bool do_silu = (p.flags & 1u) != 0u;
    const bool do_sigm = (p.flags & 2u) != 0u;
    const float inv = as_type<float>(p.inv_bits);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ix = acc.get_multidimensional_index(i);
        float v = acc[i] * up[min(b0 + int(ix[1]), nb - 1)];
        if (do_silu) {
            const float z = v * inv;
            v = z / (1.0f + exp(-z));
        } else if (do_sigm) {
            v = 1.0f / (1.0f + exp(-v));
        }
        acc[i] = v;
    }
    acc.store(c);
}

// Sorted MoE Gate+Up GEMM on Apple10 4-bit `matmul2d`:
// Reads contiguous `moe_x16[hdr.y .. hdr.y + cnt]`, writes contiguous `moe_act_f32[hdr.y .. hdr.y + cnt]`.
kernel void m4_moe_gu_nib(
    device half*        X16     [[buffer(0)]],
    device const float* up_s    [[buffer(1)]],
    device const float* sums    [[buffer(2)]],
    device float*       act_out [[buffer(3)]],
    device const uint4* segb    [[buffer(4)]],
    constant M4MoeArgs& p       [[buffer(5)]],
    device uchar* g0 [[buffer(8)]],  device uchar* g1 [[buffer(9)]],
    device uchar* g2 [[buffer(10)]], device uchar* g3 [[buffer(11)]],
    device uchar* g4 [[buffer(12)]], device uchar* g5 [[buffer(13)]],
    device uchar* g6 [[buffer(14)]], device uchar* g7 [[buffer(15)]],
    device uchar* u0 [[buffer(16)]], device uchar* u1 [[buffer(17)]],
    device uchar* u2 [[buffer(18)]], device uchar* u3 [[buffer(19)]],
    device uchar* u4 [[buffer(20)]], device uchar* u5 [[buffer(21)]],
    device uchar* u6 [[buffer(22)]], device uchar* u7 [[buffer(23)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    threadgroup float lo_g[M4_MOE_N];
    threadgroup float st_g[M4_MOE_N];
    threadgroup float lo_u[M4_MOE_N];
    threadgroup float st_u[M4_MOE_N];
    threadgroup float sc_g[M4_MOE_N];
    threadgroup float sc_u[M4_MOE_N];
    threadgroup float sm[M4_MOE_M];
    if (tg.y >= segb[4096].x) return;
    const uint4 hdr = segb[tg.y];
    const uint cnt = hdr.z;
    if (cnt == 0u) return;
    const uint start = hdr.y;
    const uint seg = hdr.x / p.segment_slots;
    const uint local = hdr.x - seg * p.segment_slots;
    const ulong base = (ulong)local * (ulong)p.mat_bytes;
    device uchar* Gp = m4_pick_seg(seg, g0, g1, g2, g3, g4, g5, g6, g7) + base;
    device uchar* Up = m4_pick_seg(seg, u0, u1, u2, u3, u4, u5, u6, u7) + base;

    const int rows = int(p.rows), cols = int(p.cols), gpr = cols / 32;
    const ulong params_off = (ulong)p.rows * uint(gpr) * 16ul;
    const ulong codes_off  = params_off + (ulong)p.rows * 4ul;
    const uint  cst        = (uint(gpr) * 5u + 7u) / 8u;
    const int r0 = int(tg.x) * M4_MOE_N;

    for (uint rl = tid; rl < uint(M4_MOE_N); rl += 32u * M4_MOE_SG) {
        const uint rr = min(uint(r0) + rl, uint(rows - 1));
        float lv, sv;
        m4_q4tp_param_of(Gp, params_off, rr, lv, sv);
        lo_g[rl] = lv;
        st_g[rl] = sv;
        m4_q4tp_param_of(Up, params_off, rr, lv, sv);
        lo_u[rl] = lv;
        st_u[rl] = sv;
    }
    M4_MOE_BARRIER();

    auto A = tensor(X16 + (ulong)start * p.cols, dextents<int, 2>(cols, int(cnt)), array<int, 2>{1, cols});
    auto Bg = tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(
        Gp, dextents<int, 2>(cols, rows), array<int, 2>{1, cols});
    auto Bu = tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(
        Up, dextents<int, 2>(cols, rows), array<int, 2>{1, cols});
    auto C = tensor(act_out + (ulong)start * p.rows, dextents<int, 2>(rows, int(cnt)), array<int, 2>{1, rows});
    constexpr auto desc = matmul2d_descriptor(M4_MOE_M, M4_MOE_N, 32, false, true, false);
    matmul2d<desc, M4_MOE_SCOPE> op;

    auto t_dummy_a = A.slice(0, 0);
    auto t_dummy_b = Bg.slice(0, r0);
    auto t = op.template get_destination_cooperative_tensor<decltype(t_dummy_a), decltype(t_dummy_b), float>();
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(t_dummy_a), decltype(t_dummy_b), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(t_dummy_a), decltype(t_dummy_b), float>();

    for (int b0 = 0; b0 < int(cnt); b0 += M4_MOE_M) {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc_g.get_capacity(); ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
        for (int g = 0; g < gpr; ++g) {
            for (uint rl = tid; rl < uint(M4_MOE_N); rl += 32u * M4_MOE_SG) {
                const uint rr = min(uint(r0) + rl, uint(rows - 1));
                sc_g[rl] = exp2(lo_g[rl] + float(m4_q4tp_code_of(Gp, codes_off, cst, rr, uint(g))) * st_g[rl]);
                sc_u[rl] = exp2(lo_u[rl] + float(m4_q4tp_code_of(Up, codes_off, cst, rr, uint(g))) * st_u[rl]);
            }
            for (uint ml = tid; ml < uint(M4_MOE_M); ml += 32u * M4_MOE_SG) {
                const int n = min(b0 + int(ml), int(cnt) - 1);
                sm[ml] = 8.0f * sums[(ulong)(start + uint(n)) * uint(gpr) + uint(g)];
            }
            M4_MOE_BARRIER();
            auto a  = A.slice(g * 32, b0);
            auto bg = Bg.slice(g * 32, r0);
            auto bu = Bu.slice(g * 32, r0);
            op.run(a, bg, t);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < t.get_capacity(); ++i) {
                if (!t.is_valid_element(i)) continue;
                const auto ix = t.get_multidimensional_index(i);
                acc_g[i] += (t[i] - sm[int(ix[1])]) * sc_g[int(ix[0])];
            }
            op.run(a, bu, t);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < t.get_capacity(); ++i) {
                if (!t.is_valid_element(i)) continue;
                const auto ix = t.get_multidimensional_index(i);
                acc_u[i] += (t[i] - sm[int(ix[1])]) * sc_u[int(ix[0])];
            }
            M4_MOE_NEXT_BARRIER();
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            const auto ix = acc_g.get_multidimensional_index(i);
            const int n = min(b0 + int(ix[1]), int(cnt) - 1);
            const float xs = up_s[start + uint(n)];
            const float gv = acc_g[i] * xs;
            const float uv = acc_u[i] * xs;
            acc_g[i] = (gv / (1.0f + exp(-gv))) * uv;
        }
        acc_g.store(C.slice(r0, b0));
    }
}

// Sorted MoE Down GEMM on Apple10 4-bit `matmul2d`:
// Reads contiguous `moe_act16[hdr.y .. hdr.y + cnt]`, scatters weighted rows to `part[ord[w] * hidden + r]`.
kernel void m4_moe_dn_nib(
    device half*        A16   [[buffer(0)]],
    device const float* up_s  [[buffer(1)]],
    device const float* sums  [[buffer(2)]],
    device const float* mwt   [[buffer(3)]],
    device float*       part  [[buffer(4)]],
    device const uint*  ord   [[buffer(5)]],
    device const uint4* segb  [[buffer(6)]],
    constant M4MoeArgs& p     [[buffer(7)]],
    device uchar* d0 [[buffer(8)]],  device uchar* d1 [[buffer(9)]],
    device uchar* d2 [[buffer(10)]], device uchar* d3 [[buffer(11)]],
    device uchar* d4 [[buffer(12)]], device uchar* d5 [[buffer(13)]],
    device uchar* d6 [[buffer(14)]], device uchar* d7 [[buffer(15)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    threadgroup float lo_d[M4_MOE_N];
    threadgroup float st_d[M4_MOE_N];
    threadgroup float sc_d[M4_MOE_N];
    threadgroup float sm[M4_MOE_M];
    if (tg.y >= segb[4096].x) return;
    const uint4 hdr = segb[tg.y];
    const uint cnt = hdr.z;
    if (cnt == 0u) return;
    const uint start = hdr.y;
    const uint seg = hdr.x / p.segment_slots;
    const uint local = hdr.x - seg * p.segment_slots;
    const ulong base = (ulong)local * (ulong)p.mat_bytes;
    device uchar* Dp = m4_pick_seg(seg, d0, d1, d2, d3, d4, d5, d6, d7) + base;

    const int rows = int(p.rows), cols = int(p.cols), gpr = cols / 32;
    const ulong params_off = (ulong)p.rows * uint(gpr) * 16ul;
    const ulong codes_off  = params_off + (ulong)p.rows * 4ul;
    const uint  cst        = (uint(gpr) * 5u + 7u) / 8u;
    const int r0 = int(tg.x) * M4_MOE_N;

    for (uint rl = tid; rl < uint(M4_MOE_N); rl += 32u * M4_MOE_SG) {
        const uint rr = min(uint(r0) + rl, uint(rows - 1));
        float lv, sv;
        m4_q4tp_param_of(Dp, params_off, rr, lv, sv);
        lo_d[rl] = lv;
        st_d[rl] = sv;
    }
    M4_MOE_BARRIER();

    auto A = tensor(A16 + (ulong)start * p.cols, dextents<int, 2>(cols, int(cnt)), array<int, 2>{1, cols});
    auto Bd = tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(
        Dp, dextents<int, 2>(cols, rows), array<int, 2>{1, cols});
    constexpr auto desc = matmul2d_descriptor(M4_MOE_M, M4_MOE_N, 32, false, true, false);
    matmul2d<desc, M4_MOE_SCOPE> op;

    auto t_dummy_a = A.slice(0, 0);
    auto t_dummy_b = Bd.slice(0, r0);
    auto t = op.template get_destination_cooperative_tensor<decltype(t_dummy_a), decltype(t_dummy_b), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(t_dummy_a), decltype(t_dummy_b), float>();

    for (int b0 = 0; b0 < int(cnt); b0 += M4_MOE_M) {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        for (int g = 0; g < gpr; ++g) {
            for (uint rl = tid; rl < uint(M4_MOE_N); rl += 32u * M4_MOE_SG) {
                const uint rr = min(uint(r0) + rl, uint(rows - 1));
                sc_d[rl] = exp2(lo_d[rl] + float(m4_q4tp_code_of(Dp, codes_off, cst, rr, uint(g))) * st_d[rl]);
            }
            for (uint ml = tid; ml < uint(M4_MOE_M); ml += 32u * M4_MOE_SG) {
                const int n = min(b0 + int(ml), int(cnt) - 1);
                sm[ml] = 8.0f * sums[(ulong)(start + uint(n)) * uint(gpr) + uint(g)];
            }
            M4_MOE_BARRIER();
            auto a  = A.slice(g * 32, b0);
            auto bd = Bd.slice(g * 32, r0);
            op.run(a, bd, t);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < t.get_capacity(); ++i) {
                if (!t.is_valid_element(i)) continue;
                const auto ix = t.get_multidimensional_index(i);
                acc[i] += (t[i] - sm[int(ix[1])]) * sc_d[int(ix[0])];
            }
            M4_MOE_NEXT_BARRIER();
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto ix = acc.get_multidimensional_index(i);
            const int r = r0 + int(ix[0]);
            const int n = b0 + int(ix[1]);
            if (r < rows && n < int(cnt)) {
                const uint widx = start + uint(n);
                const uint bslot = ord[widx];
                part[(ulong)bslot * uint(rows) + uint(r)] = acc[i] * up_s[widx] * mwt[bslot];
            }
        }
    }
}

#endif

// ============================================================================
// Single-encoder native Metal 4 glue / GDN / routing / MoE-prep kernels.
// Mirrors WGSL kernels in `qwen4.rs`, `gpu_wgpu.rs`, and `dense_mv.rs` 1:1 so
// an entire GDN layer (and all non-attention stages of QSA layers) run inside
// one persistent MTLComputeCommandEncoder without wgpu pass breaks.
// ============================================================================

struct M4GnArgs {
    uint groups;
    uint n;
    float eps;
    uint xs;
    uint os;
    uint pad[3];
};

struct M4PleGateArgs {
    uint hc;
    uint hidden;
    float inv_sqrt;
    uint pad;
};

struct M4PleConvArgs {
    uint width;
    uint kernel_sz;
    uint dil;
    uint cap;
    uint head;
    uint rows;
    uint start; // used by m4_ple_hist_push
    uint pad;
};

struct M4InjectArgs {
    uint hc;
    uint hidden;
    float inv;
    uint hs;
    uint bs;
    uint ws;
    uint pad[2];
};

struct M4HcFoldArgs {
    uint hc;
    uint hidden;
    uint nt;
    float inv;
    uint ys;
    uint ns;
    uint os;
    uint pad;
};

struct M4GdnConvArgs {
    uint cdim;
    uint kk;
    uint kb;
    uint pad;
};

struct M4GdnScanArgs {
    uint nv;
    uint dk;
    uint dv;
    uint kd;
    uint rep;
    uint cdim;
    float eps;
    uint kb;
};

struct M4GdnNormArgs {
    uint nv;
    uint dv;
    float eps;
    uint os;
    uint zs;
    uint pad[3];
};

struct M4RouteArgs {
    uint n;
    uint top_k;
    uint flags;
    float scale;
    uint ss;
    uint fs;
    uint is;
    uint cs;
};

struct M4SortArgs {
    uint n;
    uint split;
    uint pad[2];
};

struct M4SumArgs {
    uint hidden;
    uint slots;
    uint nt;
    uint ys;
};

// 1. Grouped RMSNorm with (1 + w): grid (groups, nt, 1), tg (256, 1, 1).
kernel void m4_group_rmsnorm(
    device const float* x  [[buffer(0)]],
    device const float* w  [[buffer(1)]],
    device float*       o  [[buffer(2)]],
    constant M4GnArgs&  p  [[buffer(3)]],
    uint2 wid [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    const uint g = wid.x;
    const uint t = wid.y;
    if (g >= p.groups) return;
    const uint n = p.n;
    const uint bx = t * p.xs + g * n;
    const uint bo = t * p.os + g * n;
    float acc = 0.0f;
    for (uint i = lid; i < n; i += 256u) {
        const float v = x[bx + i];
        acc += v * v;
    }
    const float s = simd_sum(acc);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((part[0] + part[1]) + (part[2] + part[3])) +
                      ((part[4] + part[5]) + (part[6] + part[7]));
    const float inv = rsqrt(tot / float(n) + p.eps);
    for (uint i = lid; i < n; i += 256u) {
        o[bo + i] = x[bx + i] * inv * (1.0f + w[g * n + i]);
    }
}

// 2. PLE gate: grid (hc, nt, 1), tg (256, 1, 1).
kernel void m4_ple_gate(
    device const float*    key [[buffer(0)]],
    device const float*    q   [[buffer(1)]],
    device const float*    val [[buffer(2)]],
    device float*          out [[buffer(3)]],
    constant M4PleGateArgs& p  [[buffer(4)]],
    uint2 wid [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    const uint s_idx = wid.x;
    const uint t = wid.y;
    if (s_idx >= p.hc) return;
    const uint n = p.hidden;
    const uint off = (t * p.hc + s_idx) * n;
    const uint vo = t * n;
    float acc = 0.0f;
    for (uint i = lid; i < n; i += 256u) {
        acc += key[off + i] * q[off + i];
    }
    const float s = simd_sum(acc);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((part[0] + part[1]) + (part[2] + part[3])) +
                      ((part[4] + part[5]) + (part[6] + part[7]));
    const float dot_v = tot * p.inv_sqrt;
    const float sgn = dot_v < 0.0f ? -1.0f : 1.0f;
    const float root = sgn * sqrt(max(fabs(dot_v), 1e-6f));
    const float g = 1.0f / (1.0f + exp(-root));
    for (uint i = lid; i < n; i += 256u) {
        out[off + i] = g * val[vo + i];
    }
}

// 3. PLE dilated depthwise conv: grid (ceil(width/256), nt, 1), tg (256, 1, 1).
kernel void m4_ple_conv(
    device const float*    pnorm [[buffer(0)]],
    device const float*    hist  [[buffer(1)]],
    device const float*    taps  [[buffer(2)]],
    device const float*    gated [[buffer(3)]],
    device float*          h     [[buffer(4)]],
    constant M4PleConvArgs& p    [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.width) return;
    const uint kk = p.kernel_sz;
    const uint row = t * p.width;
    const uint rows = min(p.rows + t, p.cap);
    float sum = taps[c * kk + kk - 1u] * pnorm[row + c];
    for (uint tap = 0u; tap + 1u < kk; ++tap) {
        const uint lag = (kk - 1u - tap) * p.dil;
        if (lag <= rows) {
            float hv;
            if (lag <= t) {
                hv = pnorm[row - lag * p.width + c];
            } else {
                const uint slot = (p.head + t + p.cap - lag) % p.cap;
                hv = hist[slot * p.width + c];
            }
            sum += taps[c * kk + tap] * hv;
        }
    }
    const float v = sum / (1.0f + exp(-sum)) + gated[row + c];
    h[row + c] += v;
}

// 4. PLE history ring push: grid (ceil(width/256), count, 1), tg (256, 1, 1).
kernel void m4_ple_hist_push(
    device const float*    pnorm [[buffer(0)]],
    device float*          hist  [[buffer(1)]],
    constant M4PleConvArgs& p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint k = gid.y;
    if (c >= p.width) return;
    const uint t = p.start + k;
    const uint dst = (p.head + t) % p.cap;
    hist[(ulong)dst * p.width + c] = pnorm[(ulong)t * p.width + c];
}

// 5. HC inject (use_cold = 0): grid (ceil(hc*hidden/256), nt, 1), tg (256, 1, 1).
kernel void m4_inject(
    device float*         h   [[buffer(0)]],
    device const float*   blk [[buffer(1)]],
    device const float*   w   [[buffer(2)]],
    constant M4InjectArgs& p  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint t = gid.y;
    const uint total = p.hc * p.hidden;
    if (i >= total) return;
    const uint s = i / p.hidden;
    const uint d = i - s * p.hidden;
    const float gate = 2.0f / (1.0f + exp(-w[t * p.ws + s] * p.inv));
    const uint o = t * p.hs + i;
    h[o] += gate * blk[t * p.bs + d];
}

// 6. HC fold: grid (ceil(hidden/256), nt, 1), tg (256, 1, 1).
kernel void m4_hc_fold(
    device const float*   y [[buffer(0)]],
    device const float*   n [[buffer(1)]],
    device float*         o [[buffer(2)]],
    constant M4HcFoldArgs& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.hidden || t >= p.nt) return;
    float a = 0.0f;
    for (uint st = 0u; st < p.hc; ++st) {
        const uint off = st * p.hidden + d;
        a += (1.0f / (1.0f + exp(-y[t * p.ys + off]))) * n[t * p.ns + off] * p.inv;
    }
    o[t * p.os + d] = a;
}

// 7. GDN causal conv1d (!snapping): grid (ceil(cdim/256), 1, 1), tg (256, 1, 1).
kernel void m4_gdn_conv(
    device const float*    qkv  [[buffer(0)]],
    device const float*    taps [[buffer(1)]],
    device float*          ring [[buffer(2)]],
    device float*          cq   [[buffer(3)]],
    constant M4GdnConvArgs& p   [[buffer(4)]],
    uint c [[thread_position_in_grid]])
{
    const uint cdim = p.cdim;
    if (c >= cdim) return;
    const uint kk = p.kk;
    const uint tb = c * kk;
    float rg[8];
    const uint rlen = (kk > 1u && kk <= 9u) ? (kk - 1u) : 0u;
    for (uint j = 0u; j < rlen; ++j) rg[j] = ring[j * cdim + c];
    for (uint i = 0u; i < p.kb; ++i) {
        const float x = qkv[(ulong)i * cdim + c];
        float acc = x * taps[tb + kk - 1u];
        if (kk <= 9u) {
            for (uint j = 0u; j < rlen; ++j) acc += rg[j] * taps[tb + j];
            cq[(ulong)i * cdim + c] = acc / (1.0f + exp(-acc));
            for (uint j = 0u; j + 1u < rlen; ++j) rg[j] = rg[j + 1u];
            if (rlen > 0u) rg[rlen - 1u] = x;
        } else {
            for (uint j = 0u; j + 1u < kk; ++j) acc += ring[j * cdim + c] * taps[tb + j];
            cq[(ulong)i * cdim + c] = acc / (1.0f + exp(-acc));
            for (uint j = 0u; j + 2u < kk; ++j) ring[j * cdim + c] = ring[(j + 1u) * cdim + c];
            if (kk > 1u) ring[(kk - 2u) * cdim + c] = x;
        }
    }
    for (uint j = 0u; j < rlen; ++j) ring[j * cdim + c] = rg[j];
}

// 8. GDN register-resident scan (dk == 128, parts = 4, rows = 32, cols = 32):
// grid (nv, ceil(dv/32), 1), tg (128, 1, 1).
static inline float m4_softplus(float x) {
    return x > 20.0f ? x : log(1.0f + exp(x));
}

kernel void m4_gdn_scan(
    device const float*    cq   [[buffer(0)]],
    device const float*    a_in [[buffer(1)]],
    device const float*    b_in [[buffer(2)]],
    device const float*    alog [[buffer(3)]],
    device const float*    dtb  [[buffer(4)]],
    device float*          S    [[buffer(5)]],
    device float*          out  [[buffer(6)]],
    constant M4GdnScanArgs& p   [[buffer(7)]],
    uint2 wid  [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    constexpr uint DK = 128u;
    constexpr uint PARTS = 4u;
    constexpr uint ROWS = 32u;
    constexpr uint COLS = 32u;
    // Double-buffered threadgroup staging removes 32x redundant global q/k loads and norm reductions.
    threadgroup float tg_q[2][DK];
    threadgroup float tg_k[2][DK];
    threadgroup float tg_qq[2][4];
    threadgroup float tg_kk[2][4];
    threadgroup float tg_invq[2];
    threadgroup float tg_invk[2];
    threadgroup float tg_g[2];
    threadgroup float tg_beta[2];

    const uint r = lid & (PARTS - 1u);
    const uint j0 = wid.y * COLS + (lid / PARTS);
    const uint dv = p.dv;
    const bool live = wid.x < p.nv && j0 < dv;
    const uint h = live ? wid.x : 0u;
    const uint j = live ? j0 : 0u;
    const uint ko = h / p.rep;
    const ulong sb = ((ulong)h * DK + r * ROWS) * dv + j;

    float s[ROWS];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < ROWS; ++u) s[u] = S[sb + u * dv];

    const float al = exp(alog[h]);
    const float dtbv = dtb[h];
    const float qsc = rsqrt(float(DK));

    // Helper: cooperatively load token `ti` q/k/a/b into double-buffer slot `slot`
    auto stage_tok = [&](uint ti, uint slot) {
        const ulong cqb = (ulong)ti * p.cdim + ko * DK;
        const float qv = cq[cqb + lid];
        const float kv = cq[cqb + p.kd + lid];
        tg_q[slot][lid] = qv;
        tg_k[slot][lid] = kv;
        const float qq = simd_sum(qv * qv);
        const float kk = simd_sum(kv * kv);
        if (lane == 0u) {
            tg_qq[slot][sg] = qq;
            tg_kk[slot][sg] = kk;
        }
    };

    float nvv = 0.0f;
    if (p.kb > 0u) {
        stage_tok(0u, 0u);
        nvv = cq[2ul * p.kd + (ulong)h * dv + j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            const float qq = (tg_qq[0][0] + tg_qq[0][1]) + (tg_qq[0][2] + tg_qq[0][3]);
            const float kk = (tg_kk[0][0] + tg_kk[0][1]) + (tg_kk[0][2] + tg_kk[0][3]);
            tg_invq[0] = rsqrt(qq + 1e-6f) * qsc;
            tg_invk[0] = rsqrt(kk + 1e-6f);
            tg_g[0] = exp(-al * m4_softplus(a_in[h] + dtbv));
            tg_beta[0] = 1.0f / (1.0f + exp(-b_in[h]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < p.kb; ++i) {
        const uint cur = i & 1u;
        const uint nxt = cur ^ 1u;
        const float vt = nvv;
        const float invq = tg_invq[cur];
        const float invk = tg_invk[cur];
        const float g = tg_g[cur];
        const float beta = tg_beta[cur];

        if (i + 1u < p.kb) {
            stage_tok(i + 1u, nxt);
            nvv = cq[(ulong)(i + 1u) * p.cdim + 2ul * p.kd + (ulong)h * dv + j];
        }

        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
        const uint rbase = r * ROWS;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < ROWS; u += 4u) {
            kv0 += s[u] * tg_k[cur][rbase + u];
            kv1 += s[u + 1u] * tg_k[cur][rbase + u + 1u];
            kv2 += s[u + 2u] * tg_k[cur][rbase + u + 2u];
            kv3 += s[u + 3u] * tg_k[cur][rbase + u + 3u];
        }
        float kv = (kv0 + kv1) + (kv2 + kv3);
        kv += simd_shuffle_xor(kv, 1u);
        kv += simd_shuffle_xor(kv, 2u);
        const float dlt = (vt - g * (kv * invk)) * beta * invk;

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < ROWS; ++u) s[u] = g * s[u] + tg_k[cur][rbase + u] * dlt;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < ROWS; u += 4u) {
            o0 += tg_q[cur][rbase + u] * s[u];
            o1 += tg_q[cur][rbase + u + 1u] * s[u + 1u];
            o2 += tg_q[cur][rbase + u + 2u] * s[u + 2u];
            o3 += tg_q[cur][rbase + u + 3u] * s[u + 3u];
        }
        float o = (o0 + o1) + (o2 + o3);
        o += simd_shuffle_xor(o, 1u);
        o += simd_shuffle_xor(o, 2u);
        if (live && r == 0u) out[((ulong)i * p.nv + h) * dv + j] = o * invq;

        if (i + 1u < p.kb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid == 0u) {
                const float qq = (tg_qq[nxt][0] + tg_qq[nxt][1]) + (tg_qq[nxt][2] + tg_qq[nxt][3]);
                const float kk = (tg_kk[nxt][0] + tg_kk[nxt][1]) + (tg_kk[nxt][2] + tg_kk[nxt][3]);
                tg_invq[nxt] = rsqrt(qq + 1e-6f) * qsc;
                tg_invk[nxt] = rsqrt(kk + 1e-6f);
                tg_g[nxt] = exp(-al * m4_softplus(a_in[(ulong)(i + 1u) * p.nv + h] + dtbv));
                tg_beta[nxt] = 1.0f / (1.0f + exp(-b_in[(ulong)(i + 1u) * p.nv + h]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (live) {
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < ROWS; ++u) S[sb + u * dv] = s[u];
    }
}

// 9. GDN gated RMSNorm (sigmoid gate): grid (nv, nt, 1), tg (256, 1, 1).
kernel void m4_gdn_norm(
    device float*          o    [[buffer(0)]],
    device const float*    z    [[buffer(1)]],
    device const float*    norm [[buffer(2)]],
    constant M4GdnNormArgs& p   [[buffer(3)]],
    uint2 wid [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    const uint h = wid.x;
    const uint t = wid.y;
    if (h >= p.nv) return;
    const uint dv = p.dv;
    const uint bo = t * p.os + h * dv;
    const uint bz = t * p.zs + h * dv;
    float acc = 0.0f;
    for (uint i = lid; i < dv; i += 256u) {
        const float v = o[bo + i];
        acc += v * v;
    }
    const float s = simd_sum(acc);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((part[0] + part[1]) + (part[2] + part[3])) +
                      ((part[4] + part[5]) + (part[6] + part[7]));
    const float inv = rsqrt(tot / float(dv) + p.eps);
    for (uint i = lid; i < dv; i += 256u) {
        const float zz = z[bz + i];
        o[bo + i] = o[bo + i] * inv * norm[i] * (1.0f / (1.0f + exp(-zz)));
    }
}

// 10. Qwen routing (`q4t_route3`), fast O(N*K) simd_max/simd_min top-k: grid (nt, 1, 1), tg (256, 1, 1).
kernel void m4_route3(
    device const float*   scores [[buffer(0)]],
    device const uint*    forced [[buffer(1)]],
    device uint*          idx    [[buffer(2)]],
    device float*         wt     [[buffer(3)]],
    device uint*          cnt    [[buffer(4)]],
    device const uint*    rmap   [[buffer(5)]],
    device uint*          cold   [[buffer(6)]],
    constant M4RouteArgs& p      [[buffer(7)]],
    uint t    [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float r3_sc[1024];
    threadgroup uchar r3_used[1024];
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup uint  r3_m[64];
    threadgroup float r3_s[64];
    threadgroup float r3_e[64];
    threadgroup float r3_inv;

    const uint n = p.n;
    const uint k = p.top_k & 0xFFFFu;
    const uint s0 = t * p.ss;
    const uint f0 = t * p.fs;
    const uint i0 = t * p.is;
    const uint c0 = t * p.cs;
    const bool pin_shared = (p.flags & 8u) != 0u;
    const bool subset = (p.flags & 16u) != 0u;
    const bool qwen = (p.flags & 32u) != 0u;
    const bool shared_gated = (p.flags & 64u) != 0u;
    const bool masked = subset && (p.flags & 128u) != 0u;
    const uint shared_slot = p.flags >> 8u;

    if (pin_shared && lid == 0u) {
        idx[i0 + k] = shared_slot;
        wt[i0 + k] = shared_gated ? as_type<float>(forced[f0 + k]) : 1.0f;
    }
    const float neg_inf = as_type<float>(0xFF800000u);
    for (uint i = lid; i < n; i += 256u) {
        const float v = scores[s0 + i];
        float sc = v;
        if (!qwen) {
            const float sp = v <= 20.0f ? log(1.0f + exp(v)) : v;
            sc = sqrt(sp);
        }
        if (masked && rmap[i] == 0xFFFFFFFFu) sc = neg_inf;
        r3_sc[i] = sc;
        r3_used[i] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // O(N*K) argmax preserving exact (higher score, lower index) tie-breaking.
    for (uint r = 0u; r < k; ++r) {
        float best_v = neg_inf;
        uint best_i = 0xFFFFFFFFu;
        for (uint i = lid; i < n; i += 256u) {
            if (r3_used[i] == 0u) {
                const float sc = r3_sc[i];
                if (best_i == 0xFFFFFFFFu || sc > best_v || (sc == best_v && i < best_i)) {
                    best_v = sc;
                    best_i = i;
                }
            }
        }
        const float sgm = simd_max(best_v);
        const uint cand = (best_i != 0xFFFFFFFFu && best_v == sgm) ? best_i : 0xFFFFFFFFu;
        const uint sgi = simd_min(cand);
        if (lane == 0u) {
            sg_v[sg] = sgm;
            sg_i[sg] = sgi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            float wv = neg_inf;
            uint wi = 0xFFFFFFFFu;
            for (uint q = 0u; q < 8u; ++q) {
                const uint qi = sg_i[q];
                const float qv = sg_v[q];
                if (qi != 0xFFFFFFFFu && (wi == 0xFFFFFFFFu || qv > wv || (qv == wv && qi < wi))) {
                    wv = qv;
                    wi = qi;
                }
            }
            r3_m[r] = wi;
            r3_s[r] = wv;
            if (wi != 0xFFFFFFFFu) r3_used[wi] = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        cnt[t * 4u] = k;
        float qmx = -3.0e38f;
        if (qwen) {
            for (uint j = 0u; j < k; ++j) qmx = max(qmx, r3_s[j]);
        }
        float sum = 0.0f;
        for (uint j = 0u; j < k; ++j) {
            const float e = qwen ? exp(r3_s[j] - qmx) : r3_s[j];
            r3_e[j] = e;
            sum += e;
        }
        float inv = sum > 0.0f ? (p.scale / sum) : 1.0f;
        const uint taum = p.top_k >> 16u;
        if (taum != 0u && sum > 0.0f) {
            const float cut = float(taum) * 0.001f * sum;
            float keep = 0.0f;
            for (uint j = 0u; j < k; ++j) {
                if (r3_e[j] < cut) r3_e[j] = 0.0f;
                else keep += r3_e[j];
            }
            if (keep > 0.0f) inv = p.scale / keep;
        }
        r3_inv = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < k) {
        const uint j = lid;
        const uint mj = r3_m[j];
        const float scaled = r3_e[j] * r3_inv;
        const bool dead = (p.top_k >> 16u) != 0u && r3_e[j] == 0.0f;
        cold[c0 + 2u * k + 2u * j] = dead ? 0xFFFFFFFFu : mj;
        cold[c0 + 2u * k + 2u * j + 1u] = as_type<uint>(scaled);
        cold[c0 + 2u * j] = 0xFFFFFFFFu;
        cold[c0 + 2u * j + 1u] = 0u;
        if (dead) {
            idx[i0 + j] = 0x80000000u;
            wt[i0 + j] = 0.0f;
        } else if (subset) {
            const uint slot = rmap[mj];
            if (slot == 0xFFFFFFFFu) {
                idx[i0 + j] = 0u;
                wt[i0 + j] = 0.0f;
                cold[c0 + 2u * j] = mj;
                cold[c0 + 2u * j + 1u] = as_type<uint>(scaled);
            } else {
                idx[i0 + j] = slot;
                wt[i0 + j] = scaled;
            }
        } else {
            idx[i0 + j] = mj;
            wt[i0 + j] = scaled;
        }
    }
}

// 11. Sorted MoE bitonic sort (up to 4096 keys): grid (1, 1, 1), tg (1024, 1, 1).
kernel void m4_moe_sort(
    device const uint*   sel [[buffer(0)]],
    device uint*         ord [[buffer(1)]],
    constant M4SortArgs& p   [[buffer(2)]],
    uint lid [[thread_index_in_threadgroup]])
{
    threadgroup uint ks[4096];
    threadgroup uint vs[4096];
    const uint n = p.n;
    for (uint h = 0u; h < 4u; ++h) {
        const uint i = lid + h * 1024u;
        ks[i] = i < n ? sel[min(i, n - 1u)] : 0xFFFFFFFFu;
        vs[i] = i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2u; k <= 4096u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint h = 0u; h < 4u; ++h) {
                const uint i = lid + h * 1024u;
                const uint l = i ^ j;
                if (l > i) {
                    const uint ki = ks[i], kl = ks[l];
                    const uint vi = vs[i], vl = vs[l];
                    const bool gt = ki > kl || (ki == kl && vi > vl);
                    const bool up = (i & k) == 0u;
                    if (gt == up) {
                        ks[i] = kl; ks[l] = ki;
                        vs[i] = vl; vs[l] = vi;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint h = 0u; h < 4u; ++h) {
        const uint i = lid + h * 1024u;
        if (i < n) ord[i] = vs[i];
    }
}

// 12. Sorted MoE segment table builder (`q4g_segs`): grid (1, 1, 1), tg (1024, 1, 1).
kernel void m4_moe_segs(
    device const uint*   sel [[buffer(0)]],
    device const uint*   ord [[buffer(1)]],
    device uint4*        seg [[buffer(2)]],
    constant M4SortArgs& p   [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]])
{
    threadgroup uint sc[1024];
    threadgroup uint mx[1024];
    threadgroup atomic_uint nv;

    const uint n = p.n;
    if (lid == 0u) atomic_store_explicit(&nv, 0u, memory_order_relaxed);
    const uint i0 = lid * 4u;
    uint prev = (i0 > 0u && i0 - 1u < n) ? sel[ord[i0 - 1u]] : 0xFFFFFFFFu;
    uint4 key = uint4(0xFFFFFFFFu);
    uint4 st = uint4(0u);
    uint nval = 0u;
    uint last = 0u;
    for (uint h = 0u; h < 4u; ++h) {
        const uint i = i0 + h;
        const uint k = i < n ? sel[ord[i]] : 0xFFFFFFFFu;
        key[h] = k;
        const bool valid = k != 0xFFFFFFFFu;
        st[h] = (valid && (i == 0u || k != prev)) ? 1u : 0u;
        if (st[h] == 1u) last = i;
        nval += valid ? 1u : 0u;
        prev = k;
    }
    if (p.split > 0u) {
        mx[lid] = last;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint o = 1u; o < 1024u; o <<= 1u) {
            uint v = mx[lid];
            if (lid >= o) v = max(v, mx[lid - o]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mx[lid] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint rs = lid > 0u ? mx[lid - 1u] : 0u;
        for (uint h = 0u; h < 4u; ++h) {
            const uint i = i0 + h;
            if (st[h] == 1u) rs = i;
            if (key[h] != 0xFFFFFFFFu && ((i - rs) & (p.split - 1u)) == 0u) st[h] = 1u;
        }
    }
    const uint nst = st.x + st.y + st.z + st.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&nv, nval, memory_order_relaxed);
    sc[lid] = nst;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = 1u; o < 1024u; o <<= 1u) {
        uint v = sc[lid];
        if (lid >= o) v += sc[lid - o];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sc[lid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint at = sc[lid] - nst;
    const uint nseg = sc[1023];
    const uint nvalid = atomic_load_explicit(&nv, memory_order_relaxed);
    for (uint h = 0u; h < 4u; ++h) {
        if (st[h] == 1u) {
            seg[at] = uint4(key[h], i0 + h, 0u, 0u);
            ++at;
        }
    }
    if (lid == 0u) seg[4096] = uint4(nseg, 0u, 0u, 0u);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint sid = lid; sid < nseg; sid += 1024u) {
        const uint4 e = seg[sid];
        const uint en = (sid + 1u < nseg) ? seg[sid + 1u].y : nvalid;
        seg[sid] = uint4(e.x, e.y, en - e.y, 0u);
    }
}

// 13. Sorted MoE reduction (`q4g_sum`): grid (ceil(hidden/256), nt, 1), tg (256, 1, 1).
kernel void m4_moe_sum(
    device const float* part [[buffer(0)]],
    device const uint*  sel  [[buffer(1)]],
    device float*       y    [[buffer(2)]],
    constant M4SumArgs& p    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.hidden || t >= p.nt) return;
    float v = 0.0f;
    for (uint k = 0u; k < p.slots; ++k) {
        const uint b = t * p.slots + k;
        if (sel[b] != 0xFFFFFFFFu) v += part[(ulong)b * p.hidden + d];
    }
    y[(ulong)t * p.ys + d] = v;
}

// ============================================================================
// Single-encoder native Metal 4 QSA kernels + matmul2d FlashAttention.
// Eliminates the wgpu pass break on all 10 QSA layers (21 -> 1 CB/chunk),
// replaces `q4t_attend_sp2` + `q4t_attend_cmb` (15.9s / 48.8% of 6K prefill)
// with BQ=8 x groups=8 (64 queries/KV-load) online-softmax FlashAttention
// on Apple10 `matmul2d`, with zero `po`/`pml` intermediate DRAM traffic.
// ============================================================================

struct M4QsaRopeArgs {
    uint nh;
    uint nkv;
    uint hd;
    uint rd;
    uint flags;
    float eps;
    uint qs;
    uint ks;
    uint qos;
    uint gos;
    uint pad[2];
};

struct M4QsaKvArgs {
    uint nkv;
    uint hd;
    uint cap;
    uint ks;
    uint vs;
    uint idim;
    uint ioff;
    uint iqks;
};

struct M4QsaBkeyArgs {
    uint cr;
    uint idim;
    uint block0;
    uint rd;
    float eps;
    uint nblocks;
    uint pad[2];
};

struct M4QsaIxArgs {
    uint nh;
    uint hd;
    uint qs;
    uint os;
};

struct M4QsaTopkArgs {
    uint ss;
    uint ps;
    uint cs;
    uint pad;
};

struct M4QsaFlashArgs {
    uint nt;
    uint nh;
    uint nkv;
    uint hd;
    uint groups;
    uint cap;
    uint cr;
    uint max_complete;
    uint all_kept;
    float scale;
    uint qs;
    uint ps;
    uint gs;
    uint os;
    uint pad[2];
};

// Interleaved MRoPE position helper matching `sensenova::mrope_axis` and CUDA:
// `mpos[0]` = table length (0 disables), `mpos[1]` = sec_h | (sec_w << 8),
// `mpos[2 + 3*pos + ax]` = (t, h, w) coordinates.
inline float m4_mrope_pos(uint pos, uint ri, device const int* mpos) {
    const int n = mpos[0];
    if (int(pos) < n) {
        const uint msec = uint(mpos[1]);
        const uint sh = msec & 0xffu;
        const uint sw = (msec >> 8u) & 0xffu;
        const uint rem = ri % 3u;
        const uint ax = (rem == 1u && ri < 3u * sh) ? 1u : ((rem == 2u && ri < 3u * sw) ? 2u : 0u);
        return float(mpos[2u + 3u * pos + ax]);
    }
    return float(pos);
}

// 14. QSA RMSNorm + partial RoPE + optional gate split: grid (nh + nkv, nt, 1), tg (32, 1, 1).
kernel void m4_qsa_rope(
    device const float*      qraw [[buffer(0)]],
    device float*            kbuf [[buffer(1)]],
    device float*            qout [[buffer(2)]],
    device float*            gout [[buffer(3)]],
    device const float*      qnw  [[buffer(4)]],
    device const float*      knw  [[buffer(5)]],
    device const float*      invf [[buffer(6)]],
    device const uint4*      tab  [[buffer(7)]],
    constant M4QsaRopeArgs&  p    [[buffer(8)]],
    device const int*        mpos [[buffer(9)]],
    uint2 wid  [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]])
{
    threadgroup float rq_head[256];
    const uint head = wid.x;
    const uint tk = wid.y;
    const uint nh = p.nh;
    const uint hd = p.hd;
    if (head >= nh + p.nkv) return;
    const uint pos = tab[tk].x;
    const bool isq = head < nh;
    const bool gate = (p.flags & 1u) != 0u;
    const uint src_base = isq ? (head * (gate ? 2u : 1u) * hd) : ((head - nh) * hd);
    const uint qoff = tk * p.qs;
    const uint koff = tk * p.ks;
    const uint niter = (hd + 31u) / 32u;
    float xv[8];
    float ss = 0.0f;
    for (uint i = 0u; i < niter; ++i) {
        const uint d = i * 32u + lane;
        float val = 0.0f;
        if (d < hd) val = isq ? qraw[qoff + src_base + d] : kbuf[koff + src_base + d];
        xv[i] = val;
        ss += val * val;
    }
    const float tot = simd_sum(ss);
    const bool normed = isq ? ((p.flags & 2u) != 0u) : ((p.flags & 4u) != 0u);
    if (normed) {
        const float inv = rsqrt(tot / float(hd) + p.eps);
        const bool gemma = (p.flags & 8u) != 0u;
        for (uint i = 0u; i < niter; ++i) {
            const uint d = i * 32u + lane;
            if (d < hd) {
                float wd = isq ? qnw[d] : knw[d];
                if (gemma) wd = 1.0f + wd;
                xv[i] = xv[i] * inv * wd;
            }
        }
    }
    for (uint i = 0u; i < niter; ++i) {
        const uint d = i * 32u + lane;
        if (d < hd) rq_head[d] = xv[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint hlf = p.rd / 2u;
    for (uint ri = lane; ri < hlf; ri += 32u) {
        const float angle = m4_mrope_pos(pos, ri, mpos) * invf[ri];
        const float cc = cos(angle);
        const float sfac = sin(angle);
        const float x0 = rq_head[ri];
        const float x1 = rq_head[ri + hlf];
        rq_head[ri] = x0 * cc - x1 * sfac;
        rq_head[ri + hlf] = x0 * sfac + x1 * cc;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint dst_base = isq ? (head * hd) : ((head - nh) * hd);
    for (uint i = 0u; i < niter; ++i) {
        const uint d = i * 32u + lane;
        if (d < hd) {
            if (isq) qout[tk * p.qos + dst_base + d] = rq_head[d];
            else kbuf[koff + dst_base + d] = rq_head[d];
        }
    }
    if (isq && gate) {
        const uint gbase = head * 2u * hd + hd;
        for (uint i = 0u; i < niter; ++i) {
            const uint d = i * 32u + lane;
            if (d < hd) gout[tk * p.gos + head * hd + d] = qraw[qoff + gbase + d];
        }
    }
}

// 15. QSA K/V cache append: grid (ceil(nkv*hd/256), nt, 1), tg (256, 1, 1).
kernel void m4_qsa_kv_append(
    device const float*    kb   [[buffer(0)]],
    device const float*    vb   [[buffer(1)]],
    device float*          kc   [[buffer(2)]],
    device float*          vc   [[buffer(3)]],
    device const uint4*    tab  [[buffer(4)]],
    constant M4QsaKvArgs&  p    [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint t = gid.y;
    if (i >= p.nkv * p.hd) return;
    const uint pos = tab[t].x;
    const uint h = i / p.hd;
    const uint d = i - h * p.hd;
    const ulong dst = ((ulong)h * p.cap + pos) * p.hd + d;
    kc[dst] = kb[(ulong)t * p.ks + i];
    vc[dst] = vb[(ulong)t * p.vs + i];
}

// 16. QSA raw indexer key append: grid (ceil(idim/256), nt, 1), tg (256, 1, 1).
kernel void m4_qsa_rawk(
    device const float*    iqk  [[buffer(0)]],
    device float*          rawk [[buffer(1)]],
    device const uint4*    tab  [[buffer(2)]],
    constant M4QsaKvArgs&  p    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.idim) return;
    const uint pos = tab[t].x;
    rawk[(ulong)pos * p.idim + d] = iqk[(ulong)t * p.iqks + p.ioff + d];
}

// 17. QSA compressed block keys (batched over all completed blocks): grid (nblocks, 1, 1), tg (256, 1, 1).
kernel void m4_qsa_block_key(
    device const float*     raw  [[buffer(0)]],
    device const float*     w    [[buffer(1)]],
    device const float*     invf [[buffer(2)]],
    device float*           out  [[buffer(3)]],
    constant M4QsaBkeyArgs& p    [[buffer(4)]],
    device const int*       mpos [[buffer(5)]],
    uint wid  [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float bk_k[256];
    threadgroup float bk_part[8];
    if (wid >= p.nblocks) return;
    const uint block = p.block0 + wid;
    const uint idim = p.idim;
    const float inv_cr = 1.0f / float(p.cr);
    float v = 0.0f;
    if (lid < idim) {
        for (uint t = 0u; t < p.cr; ++t) {
            v += raw[((ulong)block * p.cr + t) * idim + lid] * inv_cr;
        }
    }
    const float s = simd_sum(v * v);
    if (lane == 0u) bk_part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((bk_part[0] + bk_part[1]) + (bk_part[2] + bk_part[3])) +
                      ((bk_part[4] + bk_part[5]) + (bk_part[6] + bk_part[7]));
    const float inv = rsqrt(tot / float(idim) + p.eps);
    if (lid < idim) v = v * inv * (1.0f + w[lid]);
    bk_k[lid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hlf = p.rd / 2u;
    const ulong ob = (ulong)block * idim;
    if (lid < hlf) {
        const float ang = m4_mrope_pos(block * p.cr, lid, mpos) * invf[lid];
        const float x1 = bk_k[lid];
        const float x2 = bk_k[lid + hlf];
        const float ca = cos(ang);
        const float sa = sin(ang);
        out[ob + lid] = x1 * ca - x2 * sa;
        out[ob + lid + hlf] = x2 * ca + x1 * sa;
    } else if (lid >= p.rd && lid < idim) {
        out[ob + lid] = bk_k[lid];
    }
}

// 18. QSA indexer scores (lane per block, mirrors `q4t_ix_scores_l`):
// grid (ceil(max_complete/256), nt, 1), tg (256, 1, 1).
kernel void m4_qsa_ix_scores(
    device const float*    q    [[buffer(0)]],
    device const float*    kv   [[buffer(1)]],
    device const float*    ixw  [[buffer(2)]],
    device float*          out  [[buffer(3)]],
    device const uint4*    tab  [[buffer(4)]],
    constant M4QsaIxArgs&  p    [[buffer(5)]],
    uint2 wid [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
    threadgroup float ix_q[1024];
    const uint t = wid.y;
    const uint hd = p.hd;
    const uint nh = p.nh;
    for (uint i = lid; i < nh * hd; i += 256u) ix_q[i] = q[(ulong)t * p.qs + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint blk = wid.x * 256u + lid;
    if (blk >= tab[t].y) return;
    const ulong kb = (ulong)blk * hd;
    float acc = 0.0f;
    for (uint h = 0u; h < nh; ++h) {
        float d = 0.0f;
        const uint qb = h * hd;
        for (uint i = 0u; i < hd; i += 4u) {
            const float4 k4 = *(device const float4*)(kv + kb + i);
            const float4 q4 = float4(ix_q[qb + i], ix_q[qb + i + 1u], ix_q[qb + i + 2u], ix_q[qb + i + 3u]);
            d += dot(k4, q4);
        }
        acc += max(d, 0.0f) * ixw[h];
    }
    out[(ulong)t * p.os + blk] = acc;
}

// 19. QSA radix top-k (mirrors `q4t_topk_r`): grid (nt, 1, 1), tg (1024, 1, 1).
static inline uint m4_tk_key(float v) { return v <= 0.0f ? 0u : as_type<uint>(v); }

kernel void m4_qsa_topk(
    device const float*     sc   [[buffer(0)]],
    device uint*            pick [[buffer(1)]],
    device uint*            cnt  [[buffer(2)]],
    device const uint4*     tab  [[buffer(3)]],
    constant M4QsaTopkArgs& p    [[buffer(4)]],
    uint t   [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tk_acc;
    threadgroup uint tk_tot;
    threadgroup uint tk_sa[1024];
    threadgroup uint tk_sb[1024];
    threadgroup atomic_uint tk_h[256];
    threadgroup uint tk_hs[256];
    threadgroup uint2 tk_sel;

    const uint n = tab[t].y;
    const uint k = tab[t].z;
    const ulong s0 = (ulong)t * p.ss;
    const ulong p0 = (ulong)t * p.ps;
    const uint per = (n + 1023u) / 1024u;
    const uint lo = min(n, lid * per);
    const uint hi = min(n, lo + per);
    if (k >= n) {
        for (uint i = lo; i < hi; ++i) pick[p0 + i] = i;
        if (lid == 0u) cnt[(ulong)t * p.cs] = n;
        return;
    }
    uint thr = 0u;
    uint kk = k;
    for (uint d = 0u; d < 4u; ++d) {
        const uint sh = 24u - 8u * d;
        const uint hm = d == 0u ? 0u : (0xFFFFFFFFu << (sh + 8u));
        if (lid < 256u) atomic_store_explicit(&tk_h[lid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lo; i < hi; ++i) {
            const uint key = m4_tk_key(sc[s0 + i]);
            if ((key & hm) == thr) atomic_fetch_add_explicit(&tk_h[(key >> sh) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 256u) tk_hs[lid] = atomic_load_explicit(&tk_h[lid], memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint o = 1u; o < 256u; o <<= 1u) {
            uint v = 0u;
            if (lid < 256u) {
                v = tk_hs[lid];
                if (lid + o < 256u) v += tk_hs[lid + o];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid < 256u) tk_hs[lid] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lid < 256u) {
            const uint above = lid < 255u ? tk_hs[lid + 1u] : 0u;
            if (above < kk && kk <= tk_hs[lid]) tk_sel = uint2(lid, kk - above);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        thr |= (tk_sel.x << sh);
        kk = tk_sel.y;
    }
    uint gt = 0u, eq = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint key = m4_tk_key(sc[s0 + i]);
        if (key > thr) ++gt;
        else if (key == thr) ++eq;
    }
    if (lid == 0u) atomic_store_explicit(&tk_acc, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&tk_acc, gt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) tk_tot = atomic_load_explicit(&tk_acc, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint gt_all = tk_tot;
    const uint need = k > gt_all ? (k - gt_all) : 0u;
    tk_sa[lid] = eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = 1u; o < 1024u; o <<= 1u) {
        uint v = tk_sa[lid];
        if (lid >= o) v += tk_sa[lid - o];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tk_sa[lid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint eq_before = tk_sa[lid] - eq;
    const uint take = min(eq, need > eq_before ? (need - eq_before) : 0u);
    tk_sb[lid] = gt + take;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = 1u; o < 1024u; o <<= 1u) {
        uint v = tk_sb[lid];
        if (lid >= o) v += tk_sb[lid - o];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tk_sb[lid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint oidx = tk_sb[lid] - (gt + take);
    uint taken = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint key = m4_tk_key(sc[s0 + i]);
        bool keep = key > thr;
        if (!keep && key == thr && taken < take) { keep = true; ++taken; }
        if (keep) {
            pick[p0 + oidx] = i;
            ++oidx;
        }
    }
    if (lid == 1023u) cnt[(ulong)t * p.cs] = tk_sb[1023];
}

// 20. QSA FlashAttention on Metal 4 `matmul2d` (BQ=8, groups=8, hd=256, BK=32).
// Grid: (nkv, ceil(nt / 8), 1), Threadgroup: (256, 1, 1) = 8 simdgroups in 4x2:
//   sg_m = sg / 2 (0..3 -> 16 query rows = 2 tokens x 8 heads)
//   sg_d = sg & 1 (0..1 -> 128 head-dim cols)
// Scratch buffers per TG (total < 1.5 MB for nt=256, nkv=2, shared across all 10 layers):
//   q16   : [nkv * ceil(nt/8), 64, 256] half
//   kv16  : [nkv * ceil(nt/8), 32, 256] half (reused for K then V per tile)
//   p16   : [nkv * ceil(nt/8), 64, 32]  half
// Supports BOTH dense causal (`all_kept == 1`) and arbitrary sparse `pick` (`all_kept == 0`)
// via a 4 KB `atomic_uint fa_mask[1024]` window (exact for unlimited context length).
template <typename CT>
static inline void m4_qsa_flash_step(
    device const float*      kc_head,
    device const float*      vc_head,
    device half*             q_tg,
    device half*             kv_tg,
    device half*             p_tg,
    threadgroup const uint*  fa_pos,
    threadgroup const uint*  fa_tmask,
    threadgroup float*       fa_s,
    threadgroup float*       fa_m,
    threadgroup float*       fa_l,
    threadgroup float*       fa_alpha,
    uint  n_keys,
    uint  valid_rows,
    float scale,
    uint  tid,
    uint  sg,
    uint  lane,
    thread CT&               o_acc)
{
    const uint sg_m = sg >> 1u;
    const uint sg_d = sg & 1u;
    const uint m0 = sg_m * 16u;
    const uint d0 = sg_d * 128u;

    // Stage K[32, 256] f32 -> half4 into kv_tg
    for (uint idx = tid; idx < 32u * 64u; idx += 256u) {
        const uint k = idx >> 6u;
        const uint c4 = idx & 63u;
        device half4* dst = (device half4*)(kv_tg + k * 256u) + c4;
        if (k < n_keys) {
            const float4 v = *(device const float4*)(kc_head + (ulong)fa_pos[k] * 256ul + c4 * 4u);
            *dst = half4(v);
        } else {
            *dst = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Phase 1: S[16, 32] = Q[16, 256] @ K[32, 256]^T (only sg_d == 0 computes S & softmax)
    if (sg_d == 0u) {
        auto Q = tensor(q_tg, dextents<int, 2>(256, 64), array<int, 2>{1, 256});
        auto K = tensor(kv_tg, dextents<int, 2>(256, 32), array<int, 2>{1, 256});
        constexpr auto desc_s = matmul2d_descriptor(16, 32, 256, false, true, false);
        matmul2d<desc_s, execution_simdgroup> op_s;
        auto qs = Q.slice(0, int(m0));
        auto ks = K.slice(0, 0);
        auto st = op_s.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        op_s.run(qs, ks, st);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < st.get_capacity(); ++i) {
            if (!st.is_valid_element(i)) continue;
            const auto ix = st.get_multidimensional_index(i);
            const uint col = uint(ix[0]);
            const uint row = uint(ix[1]);
            const uint gr = m0 + row;
            const uint u = gr >> 3u;
            const bool live = gr < valid_rows && col < n_keys && ((fa_tmask[col] & (1u << u)) != 0u);
            fa_s[gr * 32u + col] = live ? (st[i] * scale) : -3.0e38f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = 0u; row < 16u; ++row) {
            const uint gr = m0 + row;
            const float sv = fa_s[gr * 32u + lane];
            const float rmax = simd_max(sv);
            const float m_old = fa_m[gr];
            const float m_new = max(m_old, rmax);
            const bool has_any = m_new > -1.0e30f;
            const float e = (has_any && sv > -1.0e30f) ? exp(sv - m_new) : 0.0f;
            const float rsum = simd_sum(e);
            if (lane == 0u) {
                const float alpha = (has_any && m_old > -1.0e30f) ? exp(m_old - m_new) : 0.0f;
                fa_alpha[gr] = alpha;
                fa_l[gr] = alpha * fa_l[gr] + rsum;
                fa_m[gr] = m_new;
            }
            p_tg[gr * 32u + lane] = half(e);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Stage V[32, 256] f32 -> half4 into kv_tg (safe: Phase 1 finished reading K)
    for (uint idx = tid; idx < 32u * 64u; idx += 256u) {
        const uint k = idx >> 6u;
        const uint c4 = idx & 63u;
        device half4* dst = (device half4*)(kv_tg + k * 256u) + c4;
        if (k < n_keys) {
            const float4 v = *(device const float4*)(vc_head + (ulong)fa_pos[k] * 256ul + c4 * 4u);
            *dst = half4(v);
        } else {
            *dst = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Phase 2: O_acc = alpha * O_acc + P[16, 32] @ V[32, 128]
    auto P = tensor(p_tg, dextents<int, 2>(32, 64), array<int, 2>{1, 32});
    auto V = tensor(kv_tg, dextents<int, 2>(256, 32), array<int, 2>{1, 256});
    constexpr auto desc_o = matmul2d_descriptor(16, 128, 32, false, false, false);
    matmul2d<desc_o, execution_simdgroup> op_o;
    auto ps = P.slice(0, int(m0));
    auto vs = V.slice(int(d0), 0);
    auto ot = op_o.template get_destination_cooperative_tensor<decltype(ps), decltype(vs), float>();
    op_o.run(ps, vs, ot);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o_acc.get_capacity(); ++i) {
        if (!o_acc.is_valid_element(i)) continue;
        const auto ix = o_acc.get_multidimensional_index(i);
        const uint gr = m0 + uint(ix[1]);
        o_acc[i] = o_acc[i] * fa_alpha[gr] + ot[i];
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

kernel void m4_qsa_flash_attend(
    device const float*      qb    [[buffer(0)]],
    device const float*      kc    [[buffer(1)]],
    device const float*      vc    [[buffer(2)]],
    device const uint*       pick  [[buffer(3)]],
    device const float*      gate  [[buffer(4)]],
    device float*            out   [[buffer(5)]],
    device const uint4*      tab   [[buffer(6)]],
    device half*             q16s  [[buffer(7)]],
    device half*             kv16s [[buffer(8)]],
    device half*             p16s  [[buffer(9)]],
    constant M4QsaFlashArgs& p     [[buffer(10)]],
    uint2 wid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint fa_mask[1024]; // 4 KB: 4096 blocks/window, 8-bit mask per block
    threadgroup uint  fa_pos[32];
    threadgroup uint  fa_tmask[32];
    threadgroup uint  fa_pos_q[8];
    threadgroup uint  fa_comp_q[8];
    threadgroup float fa_s[64 * 32];       // 8 KB
    threadgroup float fa_m[64];
    threadgroup float fa_l[64];
    threadgroup float fa_alpha[64];

    const uint kvh = wid.x;
    const uint tb = wid.y;
    const uint t0 = tb * 8u;
    if (kvh >= p.nkv || t0 >= p.nt) return;
    const uint live_bq = min(8u, p.nt - t0);
    const uint valid_rows = live_bq * 8u;
    const uint h0 = kvh * 8u;
    const uint nt_blk = (p.nt + 7u) / 8u;
    const uint tgid = kvh * nt_blk + tb;

    device half* q_tg  = q16s  + (ulong)tgid * (64ul * 256ul);
    device half* kv_tg = kv16s + (ulong)tgid * (32ul * 256ul);
    device half* p_tg  = p16s  + (ulong)tgid * (64ul * 32ul);
    device const float* kc_head = kc + (ulong)kvh * p.cap * 256ul;
    device const float* vc_head = vc + (ulong)kvh * p.cap * 256ul;

    // Load metadata for the 8 tokens and initialize softmax state
    if (tid < 8u) {
        if (tid < live_bq) {
            const uint4 tv = tab[t0 + tid];
            fa_pos_q[tid] = tv.x;
            fa_comp_q[tid] = tv.y;
        } else {
            fa_pos_q[tid] = 0u;
            fa_comp_q[tid] = 0u;
        }
    }
    if (tid < 64u) {
        fa_m[tid] = -3.0e38f;
        fa_l[tid] = 0.0f;
        fa_alpha[tid] = 0.0f;
    }
    // Pack Q[64, 256] f32 -> half4 in q_tg
    for (uint idx = tid; idx < 64u * 64u; idx += 256u) {
        const uint r = idx >> 6u;
        const uint c4 = idx & 63u;
        device half4* dst = (device half4*)(q_tg + r * 256u) + c4;
        if (r < valid_rows) {
            const uint u = r >> 3u;
            const uint g = r & 7u;
            const float4 v = *(device const float4*)(qb + (ulong)(t0 + u) * p.qs + (h0 + g) * 256u + c4 * 4u);
            *dst = half4(v);
        } else {
            *dst = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Cooperative accumulator O_acc[16, 128] in float registers per simdgroup
    const uint sg_m = sg >> 1u;
    const uint sg_d = sg & 1u;
    const uint m0 = sg_m * 16u;
    const uint d0 = sg_d * 128u;
    auto P_d = tensor(p_tg, dextents<int, 2>(32, 64), array<int, 2>{1, 32});
    auto V_d = tensor(kv_tg, dextents<int, 2>(256, 32), array<int, 2>{1, 256});
    constexpr auto desc_o = matmul2d_descriptor(16, 128, 32, false, false, false);
    matmul2d<desc_o, execution_simdgroup> op_init;
    auto o_acc = op_init.template get_destination_cooperative_tensor<decltype(P_d.slice(0, 0)), decltype(V_d.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o_acc.get_capacity(); ++i) o_acc[i] = 0.0f;

    uint max_pos = 0u;
    uint min_comp = 0xFFFFFFFFu;
    for (uint u = 0u; u < live_bq; ++u) {
        max_pos = max(max_pos, fa_pos_q[u]);
        min_comp = min(min_comp, fa_comp_q[u]);
    }
    const uint total_keys = max_pos + 1u;

    if (p.all_kept != 0u) {
        for (uint k0 = 0u; k0 < total_keys; k0 += 32u) {
            const uint n_keys = min(32u, total_keys - k0);
            if (tid < 32u) {
                const uint kp = k0 + tid;
                fa_pos[tid] = kp;
                uint msk = 0u;
                if (tid < n_keys) {
                    for (uint u = 0u; u < live_bq; ++u) {
                        if (kp <= fa_pos_q[u]) msk |= (1u << u);
                    }
                }
                fa_tmask[tid] = msk;
            }
            m4_qsa_flash_step(
                kc_head, vc_head, q_tg, kv_tg, p_tg,
                fa_pos, fa_tmask, fa_s, fa_m, fa_l, fa_alpha,
                n_keys, valid_rows, p.scale, tid, sg, lane, o_acc);
        }
    } else {
        const uint cr = p.cr;
        const uint last_blk = max_pos / cr;
        const uint nblks_all = max(p.max_complete, last_blk + 1u);
        uint fill = 0u;
        for (uint b0 = 0u; b0 < nblks_all; b0 += 4096u) {
            const uint nwin = min(4096u, nblks_all - b0);
            const uint nwords = (nwin + 3u) >> 2u;
            for (uint wi = tid; wi < nwords; wi += 256u) {
                atomic_store_explicit(&fa_mask[wi], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Set picked blocks & open tail block bits
            for (uint u = 0u; u < live_bq; ++u) {
                const uint keep = tab[t0 + u].z;
                const uint bit = 1u << u;
                for (uint j = tid; j < keep; j += 256u) {
                    const uint b = pick[(ulong)(t0 + u) * p.ps + j];
                    if (b >= b0 && b < b0 + nwin) {
                        const uint rel = b - b0;
                        atomic_fetch_or_explicit(&fa_mask[rel >> 2u], bit << ((rel & 3u) * 8u), memory_order_relaxed);
                    }
                }
                const uint tb_u = fa_comp_q[u];
                if (tid == 0u && tb_u >= b0 && tb_u < b0 + nwin && fa_pos_q[u] >= tb_u * cr) {
                    const uint rel = tb_u - b0;
                    atomic_fetch_or_explicit(&fa_mask[rel >> 2u], bit << ((rel & 3u) * 8u), memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Walk active blocks sequentially and pack 32 keys per FlashAttention step
            for (uint wi = 0u; wi < nwords; ++wi) {
                const uint word = atomic_load_explicit(&fa_mask[wi], memory_order_relaxed);
                if (word == 0u) continue;
                for (uint bi = 0u; bi < 4u; ++bi) {
                    const uint bm = (word >> (bi * 8u)) & 0xFFu;
                    if (bm == 0u) continue;
                    const uint b = b0 + wi * 4u + bi;
                    for (uint c = 0u; c < cr; ++c) {
                        const uint kp = b * cr + c;
                        if (kp > max_pos) break;
                        uint msk = bm;
                        if (b >= min_comp) {
                            msk = 0u;
                            for (uint u = 0u; u < live_bq; ++u) {
                                const uint cu = fa_comp_q[u];
                                if ((b < cu && ((bm & (1u << u)) != 0u)) || (b == cu && kp <= fa_pos_q[u])) {
                                    msk |= (1u << u);
                                }
                            }
                            if (msk == 0u) continue;
                        }
                        if (tid == 0u) {
                            fa_pos[fill] = kp;
                            fa_tmask[fill] = msk;
                        }
                        ++fill;
                        if (fill == 32u) {
                            m4_qsa_flash_step(
                                kc_head, vc_head, q_tg, kv_tg, p_tg,
                                fa_pos, fa_tmask, fa_s, fa_m, fa_l, fa_alpha,
                                32u, valid_rows, p.scale, tid, sg, lane, o_acc);
                            fill = 0u;
                        }
                    }
                }
            }
        }
        if (fill > 0u) {
            if (tid >= fill && tid < 32u) {
                fa_pos[tid] = 0u;
                fa_tmask[tid] = 0u;
            }
            m4_qsa_flash_step(
                kc_head, vc_head, q_tg, kv_tg, p_tg,
                fa_pos, fa_tmask, fa_s, fa_m, fa_l, fa_alpha,
                fill, valid_rows, p.scale, tid, sg, lane, o_acc);
        }
    }

    // Final normalization * sigmoid(gate) -> out
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o_acc.get_capacity(); ++i) {
        if (!o_acc.is_valid_element(i)) continue;
        const auto ix = o_acc.get_multidimensional_index(i);
        const uint col = d0 + uint(ix[0]);
        const uint gr = m0 + uint(ix[1]);
        if (gr < valid_rows && col < 256u) {
            const uint u = gr >> 3u;
            const uint g = gr & 7u;
            const float lval = fa_l[gr];
            const float inv_l = lval > 0.0f ? (1.0f / lval) : 0.0f;
            const float gv = gate[(ulong)(t0 + u) * p.gs + (h0 + g) * 256u + col];
            const float sig = 1.0f / (1.0f + exp(-gv));
            out[(ulong)(t0 + u) * p.os + (h0 + g) * 256u + col] = o_acc[i] * inv_l * sig;
        }
    }
}

// ============================================================================
// Small-row F16 dense GEMM (eliminates 2x-32x matmul2d padding + m4_x16 launch)
// and Chunkwise WY `matmul2d` DeltaNet (C=64: 4 chunks instead of 256 serial steps).
// ============================================================================

// 21. Fast small-row F16 GEMM (rows <= 32, cols % 4 == 0):
// Reads X directly in f32 (no m4_x16 pass!). Grid: (rows, nb, 1), tg: (32, 1, 1).
kernel void m4_mm_f16_small(
    device const float* X    [[buffer(0)]],
    device const half*  Wp   [[buffer(1)]],
    device float*       Y    [[buffer(2)]],
    constant M4Args&    p    [[buffer(3)]],
    uint2 wid  [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]])
{
    const uint r = wid.x;
    const uint b = wid.y;
    if (r >= p.rows || b >= p.nb) return;
    const uint n4 = p.cols / 4u;
    device const float4* xr = (device const float4*)(X + (ulong)b * p.ldx);
    device const half4*  wr = (device const half4*)(Wp + (ulong)r * p.cols);
    float acc = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        acc += dot(xr[i], float4(wr[i]));
    }
    float v = simd_sum(acc);
    if (lane == 0u) {
        const bool do_silu = (p.flags & 1u) != 0u;
        const bool do_sigm = (p.flags & 2u) != 0u;
        if (do_silu) {
            const float z = v * as_type<float>(p.inv_bits);
            v = z / (1.0f + exp(-z));
        } else if (do_sigm) {
            v = 1.0f / (1.0f + exp(-v));
        }
        Y[(ulong)b * p.ldy + p.y_off + r] = v;
    }
}
