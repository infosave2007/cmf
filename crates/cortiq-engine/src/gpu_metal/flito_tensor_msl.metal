// FLiTo's products through Metal 4's `matmul2d` (`gpu_metal/flito.rs`): the
// matrix units in the GPU cores of Apple10 (M5, A19), shader code on Apple9.
// Same contract as `fl_mm` (flito_msl.metal): X f16 [m][ldx] from xoff, the
// f16 plane [np][kp], an epilogue adding the bias and the activation and
// storing f32 or f16 for the real columns; a SwiGLU plane holds its gate and
// up rows in alternating FT_N-row panels (the result tile's width), so one
// result tile's gate and up come from two runs with the same layout.
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifndef FT_M
#define FT_M 64
#define FT_N 32
#define FT_SG 4
#endif
#if FT_SG == 1
#define FT_SCOPE execution_simdgroup
#else
#define FT_SCOPE execution_simdgroups<FT_SG>
#endif

constant uint FT_NONE = 0xFFFFFFFFu;

struct FtMm {
    uint n;
    uint nout;
    uint K;
    uint ldx;
    uint xoff;
    uint ldy;
    uint yoff;
    uint bo;
    uint act;
    uint epi;
    uint np;
    uint pad1;
};

static inline float ft_erf(float x) {
    const float a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return copysign(1.0f - poly * exp(-a * a), x);
}

static inline float ft_act(float v, uint a) {
    if (a == 1u) return 0.5f * v * (1.0f + ft_erf(v * 0.70710678118f));
    if (a == 2u) return 0.5f * v * (1.0f + tanh(clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f)));
    if (a == 3u) return v / (1.0f + exp(-v));
    return v;
}

kernel void ft_mm(
    device half* W [[buffer(0)]],
    device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const float* cw [[buffer(3)]],
    constant FtMm& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    const int m = int(p.n), K = int(p.K);
    auto A = tensor(X + p.xoff, dextents<int, 2>(K, m), array<int, 2>{1, int(p.ldx)});
    auto B = tensor(W, dextents<int, 2>(K, int(p.np)), array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(FT_M, FT_N, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, FT_SCOPE> op;
    const int b0 = int(tg.y) * FT_M;
    auto a = A.slice(0, b0);
    device half* Yh = (device half*)Y;
    if (p.epi == 2u) {
        // gate rows [2·FT_N·x, +FT_N), up rows the next FT_N: features
        // [FT_N·x, +FT_N)
        const int r0 = int(tg.x) * 2 * FT_N;
        auto bg = B.slice(0, r0);
        auto bu = B.slice(0, r0 + FT_N);
        auto g = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg), float>();
        auto u = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu), float>();
        op.run(a, bg, g);
        op.run(a, bu, u);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < g.get_capacity(); ++i) {
            if (!g.is_valid_element(i)) continue;
            const auto ix = g.get_multidimensional_index(i);
            const uint f = uint(tg.x) * FT_N + uint(ix[0]), t = uint(b0 + ix[1]);
            if (t >= p.n || f >= p.nout) continue;
            Yh[(ulong)p.yoff + (ulong)t * p.ldy + f] = (half)clamp(ft_act(g[i], 3u) * u[i], -65504.0f, 65504.0f);
        }
        return;
    }
    const int r0 = int(tg.x) * FT_N;
    auto b = B.slice(0, r0);
    auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, c);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        const auto ix = c.get_multidimensional_index(i);
        const uint o = uint(r0 + ix[0]), t = uint(b0 + ix[1]);
        if (t >= p.n || o >= p.nout) continue;
        float v = c[i];
        if (p.bo != FT_NONE) v += cw[p.bo + o];
        v = ft_act(v, p.act);
        const ulong yi = (ulong)p.yoff + (ulong)t * p.ldy + o;
        if (p.epi == 0u) Y[yi] = v;
        else Yh[yi] = (half)clamp(v, -65504.0f, 65504.0f);
    }
}
