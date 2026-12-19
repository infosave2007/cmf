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
