// Fused q8_2f kernels of the dense token decode (see `q8_fuse.rs`).
//
// Every kernel walks four output rows per simdgroup, as `q8f_matvec_r4`:
// x·col is formed once and meets four weight rows. The stages the plain
// path runs as passes of their own (RMSNorm in front, the residual add or
// SiLU·up behind, RoPE and the K/V append) are folded into the projection
// that feeds or follows them, so a layer drains the GPU four times, not ten.
//
// NORM: the input is the raw hidden. RMSNorm is x·w·r with one scalar r, so
// the weights w ride in the column field (`col` holds col·w, prepared on the
// host) and r is taken from the same x this simdgroup reads anyway.
#include <metal_stdlib>
using namespace metal;

constant bool NORM [[function_constant(0)]];
constant bool ADD  [[function_constant(1)]];

// y = W·x, y += W·x (ADD), with the norm of x folded in (NORM).
// rows % 4 == 0.
kernel void q8fu_mv(
    device const char4*  q    [[buffer(0)]],
    device const float4* xs   [[buffer(1)]],
    device const float4* rs   [[buffer(2)]],
    device float4*       y    [[buffer(3)]],
    device const float4* col  [[buffer(4)]],
    constant uint2&      dm   [[buffer(5)]],   // cols / 4, rows
    constant float&      eps  [[buffer(6)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgpos [[threadgroup_position_in_grid]],
    uint sgs  [[simdgroups_per_threadgroup]])
{
    uint cols4 = dm.x;
    uint s = tgpos * sgs + sg;
    if (s * 4u >= dm.y) return;
    device const char4* q0 = q + (ulong)s * 4ul * cols4;
    device const char4* q1 = q0 + cols4;
    device const char4* q2 = q1 + cols4;
    device const char4* q3 = q2 + cols4;
    float4 a = float4(0.0f);
    float sq = 0.0f;
    for (uint i = lane; i < cols4; i += 32u) {
        float4 x = xs[i];
        if (NORM) sq += dot(x, x);
        x *= col[i];
        a += float4(dot(float4(q0[i]), x), dot(float4(q1[i]), x),
                    dot(float4(q2[i]), x), dot(float4(q3[i]), x));
    }
    a = simd_sum(a);
    if (NORM) a *= rsqrt(simd_sum(sq) / (float)(cols4 * 4u) + eps);
    if (lane == 0u) {
        a *= rs[s];
        if (ADD) y[s] += a; else y[s] = a;
    }
}

// act = silu(G·x) ⊙ (U·x): gate and up of an FFN, the norm folded in.
kernel void q8fu_gu(
    device const char4*  qg   [[buffer(0)]],
    device const char4*  qu   [[buffer(1)]],
    device const float4* xs   [[buffer(2)]],
    device const float4* rsg  [[buffer(3)]],
    device const float4* rsu  [[buffer(4)]],
    device const float4* colg [[buffer(5)]],
    device const float4* colu [[buffer(6)]],
    device float4*       act  [[buffer(7)]],
    constant uint2&      dm   [[buffer(8)]],
    constant float&      eps  [[buffer(9)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgpos [[threadgroup_position_in_grid]],
    uint sgs  [[simdgroups_per_threadgroup]])
{
    uint cols4 = dm.x;
    uint s = tgpos * sgs + sg;
    if (s * 4u >= dm.y) return;
    ulong off = (ulong)s * 4ul * cols4;
    device const char4* g0 = qg + off;
    device const char4* g1 = g0 + cols4;
    device const char4* g2 = g1 + cols4;
    device const char4* g3 = g2 + cols4;
    device const char4* u0 = qu + off;
    device const char4* u1 = u0 + cols4;
    device const char4* u2 = u1 + cols4;
    device const char4* u3 = u2 + cols4;
    float4 g = float4(0.0f), u = float4(0.0f);
    float sq = 0.0f;
    for (uint i = lane; i < cols4; i += 32u) {
        float4 x = xs[i];
        if (NORM) sq += dot(x, x);
        float4 xg = x * colg[i], xu = x * colu[i];
        g += float4(dot(float4(g0[i]), xg), dot(float4(g1[i]), xg),
                    dot(float4(g2[i]), xg), dot(float4(g3[i]), xg));
        u += float4(dot(float4(u0[i]), xu), dot(float4(u1[i]), xu),
                    dot(float4(u2[i]), xu), dot(float4(u3[i]), xu));
    }
    g = simd_sum(g);
    u = simd_sum(u);
    if (NORM) {
        float r = rsqrt(simd_sum(sq) / (float)(cols4 * 4u) + eps);
        g *= r;
        u *= r;
    }
    if (lane == 0u) {
        g *= rsg[s];
        u *= rsu[s];
        act[s] = g / (1.0f + exp(-g)) * u;
    }
}

// q | k | v, RoPE and the K/V append into the mirror row `st0` as one
// dispatch: `Q4TP_QKV_ROPE`'s plan of row quads (the rows of a rotary pair
// meet in one simdgroup) over q8_2f weights, the norm folded in.
#define Q8FU_QKV(NAME, KV)                                                                        \
kernel void NAME(                                                                                 \
    device const char4*  wq   [[buffer(0)]],                                                      \
    device const char4*  wk   [[buffer(1)]],                                                      \
    device const char4*  wv   [[buffer(2)]],                                                      \
    device const float4* xs   [[buffer(3)]],                                                      \
    device float*        qout [[buffer(4)]],                                                      \
    device KV*           kbuf [[buffer(5)]],                                                      \
    device KV*           vbuf [[buffer(6)]],                                                      \
    device const float*  invf [[buffer(7)]],                                                      \
    device const float*  rsq  [[buffer(8)]],                                                      \
    device const float*  rsk  [[buffer(9)]],                                                      \
    device const float*  rsv  [[buffer(10)]],                                                     \
    device const float4* cq   [[buffer(11)]],                                                     \
    device const float4* ck   [[buffer(12)]],                                                     \
    device const float4* cv   [[buffer(13)]],                                                     \
    constant uint4&      dm   [[buffer(14)]], /* cols / 4, nh, nkv, hd */                         \
    constant uint4&      rp   [[buffer(15)]], /* rd, pos, st0, cap */                             \
    constant float2&     fp   [[buffer(16)]], /* eps, rope scale */                               \
    uint sg   [[simdgroup_index_in_threadgroup]],                                                 \
    uint lane [[thread_index_in_simdgroup]],                                                      \
    uint tgpos [[threadgroup_position_in_grid]],                                                  \
    uint sgs  [[simdgroups_per_threadgroup]])                                                     \
{                                                                                                 \
    uint cols4 = dm.x, nh = dm.y, nkv = dm.z, hd = dm.w;                                          \
    uint rd = rp.x, pos = rp.y, st0 = rp.z, cap = rp.w;                                           \
    uint qph = hd / 4u;                                                                           \
    uint nq = nh * qph, nk = nkv * qph;                                                           \
    uint s = tgpos * sgs + sg;                                                                    \
    if (s >= nq + 2u * nk) return;                                                                \
    uint tensor = s < nq ? 0u : (s < nq + nk ? 1u : 2u);                                          \
    uint lq = tensor == 0u ? s : (tensor == 1u ? s - nq : s - nq - nk);                           \
    device const char4* q = tensor == 0u ? wq : (tensor == 1u ? wk : wv);                         \
    device const float* rs = tensor == 0u ? rsq : (tensor == 1u ? rsk : rsv);                     \
    device const float4* col = tensor == 0u ? cq : (tensor == 1u ? ck : cv);                      \
    uint head = lq / qph, qi = lq % qph;                                                          \
    uint hlf = rd / 2u;                                                                           \
    uint npq = tensor == 2u ? 0u : hlf / 2u;                                                      \
    bool rot = qi < npq;                                                                          \
    uint base = head * hd;                                                                        \
    uint4 r;                                                                                      \
    if (rot) {                                                                                    \
        uint i = base + 2u * qi;                                                                  \
        r = uint4(i, i + 1u, i + hlf, i + hlf + 1u);                                              \
    } else {                                                                                      \
        uint i = base + (tensor == 2u ? qi * 4u : rd + (qi - npq) * 4u);                          \
        r = uint4(i, i + 1u, i + 2u, i + 3u);                                                     \
    }                                                                                             \
    device const char4* q0 = q + (ulong)r.x * cols4;                                              \
    device const char4* q1 = q + (ulong)r.y * cols4;                                              \
    device const char4* q2 = q + (ulong)r.z * cols4;                                              \
    device const char4* q3 = q + (ulong)r.w * cols4;                                              \
    float4 a = float4(0.0f);                                                                      \
    float sq = 0.0f;                                                                              \
    for (uint i = lane; i < cols4; i += 32u) {                                                    \
        float4 x = xs[i];                                                                         \
        if (NORM) sq += dot(x, x);                                                                \
        x *= col[i];                                                                              \
        a += float4(dot(float4(q0[i]), x), dot(float4(q1[i]), x),                                 \
                    dot(float4(q2[i]), x), dot(float4(q3[i]), x));                                \
    }                                                                                             \
    a = simd_sum(a);                                                                              \
    if (NORM) a *= rsqrt(simd_sum(sq) / (float)(cols4 * 4u) + fp.x);                              \
    if (lane != 0u) return;                                                                       \
    a *= float4(rs[r.x], rs[r.y], rs[r.z], rs[r.w]);                                              \
    if (rot) {                                                                                    \
        float2 an = (float)pos * float2(invf[2u * qi], invf[2u * qi + 1u]);                       \
        float2 c = cos(an), t = sin(an);                                                          \
        a = float4(a.xy * c - a.zw * t, a.xy * t + a.zw * c) * fp.y;                              \
    }                                                                                             \
    if (tensor == 0u) {                                                                           \
        qout[r.x] = a.x; qout[r.y] = a.y; qout[r.z] = a.z; qout[r.w] = a.w;                       \
    } else {                                                                                      \
        device KV* dst = (tensor == 1u ? kbuf : vbuf) + ((ulong)head * cap + st0) * hd;           \
        dst[r.x - base] = (KV)a.x; dst[r.y - base] = (KV)a.y;                                     \
        dst[r.z - base] = (KV)a.z; dst[r.w - base] = (KV)a.w;                                     \
    }                                                                                             \
}

Q8FU_QKV(q8fu_qkv, float)
Q8FU_QKV(q8fu_qkv_h, half)
