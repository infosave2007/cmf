// Metal 4's `matmul2d` GEMMs (`tensor_mm.rs`): the one door to the matrix
// units in the GPU cores of Apple10 (M5, A19). X goes in as f16, one power
// of two per row in `up`, the weights as they lie in the file; sums are f32.
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Result tile (batch rows × weight rows) and the SIMD groups computing it.
#ifndef TM_M
#define TM_M 64
#define TM_N 32
#define TM_SG 4
#endif
#if TM_SG == 1
#define TM_SCOPE execution_simdgroup
#else
#define TM_SCOPE execution_simdgroups<TM_SG>
#endif

struct TmArgs {
    uint nb;     // batch rows
    uint rows;   // weight rows
    uint cols;   // weight columns
    uint ldy;    // floats between the rows of Y
    uint y_off;  // first float of Y
    uint flags;  // X: 1 = times the weight's input field, 2 = group sums,
                 // 4 = SiLU(xs)·gated; GEMM: 1 = times the weight's row scales
    uint pad[2];
};

// Rows of X to f16, at most 2^14 in size: `up[row]` takes the power of two
// back. A row a threadgroup of 256. With flag 4, X is SiLU(xs)·gated: the
// FFN's product goes straight into the operand of its down projection.
kernel void tm_x16(
    device const float* xs    [[buffer(0)]],
    device half*        out   [[buffer(1)]],
    device float*       up    [[buffer(2)]],
    device const half*  field [[buffer(3)]],
    device float*       sums  [[buffer(4)]],
    constant TmArgs&    p     [[buffer(5)]],
    device const float* gated [[buffer(6)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint row  [[threadgroup_position_in_grid]])
{
    threadgroup float part[8];
    device const float4* x = (device const float4*)(xs + (ulong)row * p.cols);
    device const float4* u = (device const float4*)(gated + (ulong)row * p.cols);
    device const packed_half4* f = (device const packed_half4*)field;
    device half4* o = (device half4*)(out + (ulong)row * p.cols);
    const uint n4 = p.cols / 4u;
    const bool col = (p.flags & 1u) != 0u, gate = (p.flags & 4u) != 0u;
    auto value = [&](uint i) -> float4 {
        float4 v = x[i];
        if (gate) v = v / (1.0f + exp(-v)) * u[i];
        return col ? v * float4(half4(f[i])) : v;
    };
    float4 m4 = 0.0f;
    for (uint i = tid; i < n4; i += 256u) {
        const float4 v = value(i);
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
        for (uint i = tid; i < n4; i += 256u) o[i] = half4(value(i) * s);
    }
    if ((p.flags & 2u) == 0u) return;
    // Σ over each 32 columns of what was just written: what the nibbles'
    // offset of 8 costs (`tm_mm_nib`).
    threadgroup_barrier(mem_flags::mem_device);
    const uint ng = p.cols / 32u;
    for (uint g = tid; g < ng; g += 256u) {
        float4 a = 0.0f;
        for (uint i = 0u; i < 8u; ++i) a += float4(o[g * 8u + i]);
        sums[(ulong)row * ng + g] = a.x + a.y + a.z + a.w;
    }
}

template <typename W>
static void tm_body(device half* X, device W* Wp, device float* Y, device const float* up,
                    device const half* scale, constant TmArgs& p, uint2 tg)
{
    const int nb = int(p.nb), rows = int(p.rows), cols = int(p.cols);
    auto A = tensor(X, dextents<int, 2>(cols, nb), array<int, 2>{1, cols});
    auto B = tensor(Wp, dextents<int, 2>(cols, rows), array<int, 2>{1, cols});
    auto C = tensor(Y + p.y_off, dextents<int, 2>(rows, nb), array<int, 2>{1, int(p.ldy)});
    constexpr auto desc = matmul2d_descriptor(TM_M, TM_N, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, TM_SCOPE> op;
    const int r0 = int(tg.x) * TM_N, b0 = int(tg.y) * TM_M;
    auto a = A.slice(0, b0);
    auto b = B.slice(0, r0);
    auto c = C.slice(r0, b0);
    auto t = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, t);
    const bool scaled = (p.flags & 1u) != 0u;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < t.get_capacity(); ++i) {
        if (!t.is_valid_element(i)) continue;
        const auto ix = t.get_multidimensional_index(i);
        const int r = min(r0 + int(ix[0]), rows - 1), n = min(b0 + int(ix[1]), nb - 1);
        t[i] = t[i] * (scaled ? up[n] * float(scale[r]) : up[n]);
    }
    t.store(c);
}

#define TM_MM_ARGS(W) \
    device half*        X     [[buffer(0)]], \
    device W*           Wp    [[buffer(1)]], \
    device float*       Y     [[buffer(2)]], \
    device const float* up    [[buffer(3)]], \
    device const half*  scale [[buffer(4)]], \
    constant TmArgs&    p     [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]]

kernel void tm_mm_i8(TM_MM_ARGS(int8_t)) { tm_body(X, Wp, Y, up, scale, p, tg); }

kernel void tm_mm_f16(TM_MM_ARGS(half)) { tm_body(X, Wp, Y, up, scale, p, tg); }

// A q4tp weight's ladder written out: the scale of every group of 32, and
// with `plane` the weights themselves in f16, the values `q4tp_mul_mm` stages.
kernel void tm_q4tp_scales(
    device const uchar* q      [[buffer(0)]],
    device float*       scales [[buffer(1)]],
    constant TmArgs&    p      [[buffer(5)]],
    uint2 at [[thread_position_in_grid]])   // (group, row)
{
    const uint gpr = p.cols / 32u;
    const ulong params = (ulong)p.rows * gpr * 16ul, codes = params + (ulong)p.rows * 4ul;
    const uint bit = at.x * 5u, shf = bit & 7u;
    device const uchar* cp = q + codes + (ulong)at.y * ((gpr * 5u + 7u) / 8u) + (bit >> 3u);
    const uint code = (((uint)cp[0] | ((shf > 3u) ? ((uint)cp[1] << 8) : 0u)) >> shf) & 31u;
    device const half* row = (device const half*)(q + params + (ulong)at.y * 4ul);
    scales[(ulong)at.y * gpr + at.x] = exp2((float)row[0] + (float)code * (float)row[1]);
}

kernel void tm_q4tp_plane(
    device const uchar* q      [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device half*        out    [[buffer(2)]],
    constant TmArgs&    p      [[buffer(5)]],
    uint2 at [[thread_position_in_grid]])   // (eight weights, row)
{
    const uint gpr = p.cols / 32u;
    const uint w = *(device const uint*)(q + ((ulong)at.y * gpr * 4ul + at.x) * 4ul);
    const float s = scales[(ulong)at.y * gpr + at.x / 4u];
    const uint4 lo = (uint4(w) >> uint4(0u, 4u, 8u, 12u)) & 15u, hi = (uint4(w) >> uint4(16u, 20u, 24u, 28u)) & 15u;
    device half4* o = (device half4*)(out + (ulong)at.y * p.cols + at.x * 8u);
    o[0] = half4((float4(lo) - 8.0f) * s);
    o[1] = half4((float4(hi) - 8.0f) * s);
}

#if __HAVE_INT4B_FORMAT_TYPE__
// The q4tp GEMM on the file's own nibbles: a product a group of 32 columns,
// its scale and the nibbles' offset applied to the sums, so the shader cores
// do one multiplication where the matrix units do 32.
kernel void tm_mm_nib(
    device half*           X      [[buffer(0)]],
    device uchar*          Wp     [[buffer(1)]],
    device float*          Y      [[buffer(2)]],
    device const float*    up     [[buffer(3)]],
    device const float*    scales [[buffer(4)]],
    constant TmArgs&       p      [[buffer(5)]],
    device const float*    sums   [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    const int nb = int(p.nb), rows = int(p.rows), cols = int(p.cols), gpr = cols / 32;
    auto A = tensor(X, dextents<int, 2>(cols, nb), array<int, 2>{1, cols});
    auto B = tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(
        Wp, dextents<int, 2>(cols, rows), array<int, 2>{1, cols});
    auto C = tensor(Y + p.y_off, dextents<int, 2>(rows, nb), array<int, 2>{1, int(p.ldy)});
    constexpr auto desc = matmul2d_descriptor(TM_M, TM_N, 32, false, true, false);
    matmul2d<desc, TM_SCOPE> op;
    const int r0 = int(tg.x) * TM_N, b0 = int(tg.y) * TM_M;
    auto a0 = A.slice(0, b0);
    auto b0s = B.slice(0, r0);
    auto c = C.slice(r0, b0);
    auto t = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0s), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0s), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (int g = 0; g < gpr; ++g) {
        auto a = A.slice(g * 32, b0);
        auto b = B.slice(g * 32, r0);
        op.run(a, b, t);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < t.get_capacity(); ++i) {
            if (!t.is_valid_element(i)) continue;
            const auto ix = t.get_multidimensional_index(i);
            const int r = min(r0 + int(ix[0]), rows - 1), n = min(b0 + int(ix[1]), nb - 1);
            acc[i] += (t[i] - 8.0f * sums[n * gpr + g]) * scales[r * gpr + g];
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        acc[i] = acc[i] * up[min(b0 + int(acc.get_multidimensional_index(i)[1]), nb - 1)];
    }
    acc.store(c);
}
#endif
