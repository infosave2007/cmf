// DeepSeek-V4.1 vision tower encoder on CUDA (`gpu_cuda/dsv41_vit.rs`):
// resident BF16 (cc >= 8) / F16 (cc == 7) Tensor Core pipeline with F32
// residuals, 2-D rotary embeddings (hd/2 lanes), SwiGLU MLP, and padded
// ratio x ratio unfold + 2-layer GELU aligner. Zero host roundtrips inside
// an image pass.

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define D4V_FULL 0xffffffffu

__device__ __forceinline__ u16 f2bf(float f) {
#if __CUDA_ARCH__ >= 800
    u16 h;
    asm("{ cvt.rn.bf16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
#else
    const u32 b = __float_as_uint(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) return (u16)((b >> 16) | 0x40u);
    return (u16)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
#endif
}

__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float bf2f(u16 h) {
    return __uint_as_float((u32)h << 16);
}

__device__ __forceinline__ float from16(u16 h, int bf16) {
    return bf16 ? bf2f(h) : h2f(h);
}

__device__ __forceinline__ u16 to16(float f, int bf16) {
    return bf16 ? f2bf(f) : f2h(f);
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ u32 pack_bf2(float a, float b) {
    return (u32)f2bf(a) | ((u32)f2bf(b) << 16);
}

__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ float erf_as(float x) {
    const float s = x < 0.0f ? -1.0f : 1.0f, a = fabsf(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return s * (1.0f - poly * expf(-a * a));
}

extern "C" __global__ void d4v_f32_to_16(const float* __restrict__ src, u16* __restrict__ dst, u64 total, int bf16) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = to16(src[i], bf16);
}

extern "C" __global__ void d4v_rms_16(const float* __restrict__ src, const float* __restrict__ w, u16* __restrict__ dst16,
                                      int rows, int cols, float eps, int bf16) {
    __shared__ float red[256];
    const int row = blockIdx.x + blockIdx.y * 65535, t = threadIdx.x;
    if (row >= rows) return;
    const float* x = src + (size_t)row * cols;
    float v = 0.0f;
    for (int i = t; i < cols; i += 256) {
        const float d = x[i];
        v += d * d;
    }
    red[t] = v;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (t < st) red[t] += red[t + st];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)cols + eps);
    u16* y = dst16 + (size_t)row * cols;
    for (int i = t; i < cols; i += 256) y[i] = to16(x[i] * inv * w[i], bf16);
}

extern "C" __global__ void d4v_rms_f32(const float* __restrict__ src, const float* __restrict__ w, float* __restrict__ dst,
                                       int rows, int cols, float eps) {
    __shared__ float red[256];
    const int row = blockIdx.x + blockIdx.y * 65535, t = threadIdx.x;
    if (row >= rows) return;
    const float* x = src + (size_t)row * cols;
    float v = 0.0f;
    for (int i = t; i < cols; i += 256) {
        const float d = x[i];
        v += d * d;
    }
    red[t] = v;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (t < st) red[t] += red[t + st];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)cols + eps);
    float* y = dst + (size_t)row * cols;
    for (int i = t; i < cols; i += 256) y[i] = x[i] * inv * w[i];
}

extern "C" __global__ void d4v_split_rope_16(const float* __restrict__ qkv, const float* __restrict__ bias,
                                             const float* __restrict__ cs, const float* __restrict__ sn,
                                             u16* __restrict__ q16, u16* __restrict__ k16, u16* __restrict__ v16,
                                             int n, int nh, int hd, int bf16) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)nh * n * hd) return;
    const int j = (int)(i % hd);
    const int pp = (int)((i / hd) % n);
    const int h = (int)(i / ((u64)n * hd));
    const int d = nh * hd;
    const size_t base = (size_t)pp * 3 * d + (size_t)h * hd;
    const size_t b_off = (size_t)h * hd;

    const float v0 = qkv[base + 2 * d + j] + (bias ? bias[2 * d + b_off + j] : 0.0f);
    v16[i] = to16(v0, bf16);

    const int half = hd >> 1;
    const int j0 = j < half ? j : j - half;
    const int pj = j < half ? j + half : j - half;
    const float sg = j < half ? -1.0f : 1.0f;
    const float c = cs[(size_t)pp * half + j0], s = sn[(size_t)pp * half + j0];

    const float q0 = qkv[base + j] + (bias ? bias[b_off + j] : 0.0f);
    const float qp = qkv[base + pj] + (bias ? bias[b_off + pj] : 0.0f);
    q16[i] = to16(q0 * c + sg * qp * s, bf16);

    const float k0 = qkv[base + d + j] + (bias ? bias[d + b_off + j] : 0.0f);
    const float kp = qkv[base + d + pj] + (bias ? bias[d + b_off + pj] : 0.0f);
    k16[i] = to16(k0 * c + sg * kp * s, bf16);
}

extern "C" __global__ void d4v_softmax_16(const float* __restrict__ scores, u16* __restrict__ probs16, int n, int bf16) {
    __shared__ float red[256];
    const int row = blockIdx.x + blockIdx.y * 65535, t = threadIdx.x;
    if (row >= n) return;
    const float* srow = scores + (size_t)row * n;
    u16* prow = probs16 + (size_t)row * n;
    float mx = -1e38f;
    for (int j = t; j < n; j += 256) mx = fmaxf(mx, srow[j]);
    red[t] = mx;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (t < st) red[t] = fmaxf(red[t], red[t + st]);
        __syncthreads();
    }
    const float rmax = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = t; j < n; j += 256) sum += expf(srow[j] - rmax);
    red[t] = sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (t < st) red[t] += red[t + st];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    for (int j = t; j < n; j += 256) prow[j] = to16(expf(srow[j] - rmax) * inv, bf16);
}

extern "C" __global__ void d4v_add(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias,
                                   u64 total, int cols) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += y[i] + (bias ? bias[i % cols] : 0.0f);
}

extern "C" __global__ void d4v_bias_f32(float* __restrict__ y, const float* __restrict__ bias, u64 total, int cols) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total && bias) y[i] += bias[i % cols];
}

extern "C" __global__ void d4v_swiglu_16(const float* __restrict__ h, const float* __restrict__ bias,
                                         u16* __restrict__ act16, int n, int inter, int bf16) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * inter) return;
    const int r = (int)(i / inter), j = (int)(i % inter);
    const size_t base = (size_t)r * 2 * inter;
    const float g = h[base + j] + (bias ? bias[j] : 0.0f);
    const float u = h[base + inter + j] + (bias ? bias[inter + j] : 0.0f);
    act16[i] = to16((g / (1.0f + expf(-g))) * u, bf16);
}

extern "C" __global__ void d4v_unfold_16(const float* __restrict__ x, u16* __restrict__ out16,
                                         int n_vit_h, int n_vit_w, int dim, int ratio, int bf16) {
    const int out_h = (n_vit_h + ratio - 1) / ratio;
    const int out_w = (n_vit_w + ratio - 1) / ratio;
    const int rr = ratio * ratio;
    const int in_dim = dim * rr;
    const u64 total = (u64)out_h * out_w * in_dim;
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = (int)(idx / in_dim), at = (int)(idx % in_dim);
    const int oy = row / out_w, ox = row % out_w;
    const int ch = at / rr, k = at % rr;
    const int py = oy * ratio + (k / ratio);
    const int px = ox * ratio + (k % ratio);
    const float v = (py < n_vit_h && px < n_vit_w) ? x[((size_t)py * n_vit_w + px) * dim + ch] : 0.0f;
    out16[idx] = to16(v, bf16);
}

extern "C" __global__ void d4v_gelu_16(const float* __restrict__ y, const float* __restrict__ bias,
                                       u16* __restrict__ out16, u64 total, int cols, int bf16) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = y[i] + (bias ? bias[i % cols] : 0.0f);
    out16[i] = to16(0.5f * v * (1.0f + erf_as(v * 0.70710678118654752f)), bf16);
}

// Tiled FlashAttention for bf16 hd=64 on sm_80+: 4 warps (128 threads), 64 Q rows per block, 32 K/V rows per tile.
// Input q16, k16, v16: [nh, n, 64] as bf16; output out: [n, nh * 64] as f32.
extern "C" __global__ void __launch_bounds__(128)
d4v_flash_attn_tc(const u16* __restrict__ q16, const u16* __restrict__ k16, const u16* __restrict__ v16,
                  float* __restrict__ out, int n, int nh, float scale) {
#if __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int h = blockIdx.y;
    const int qr0 = blockIdx.x * 64 + warp * 16;
    const size_t plane = (size_t)n * 64;
    const u16* qh = q16 + (size_t)h * plane;
    const u16* kh = k16 + (size_t)h * plane;
    const u16* vh = v16 + (size_t)h * plane;

    __shared__ u16 Ksh[32 * 64];
    __shared__ u16 Vsh[64][34];

    u32 q_reg[4][4];
    const int r0 = qr0 + g, r1 = qr0 + g + 8;
#pragma unroll
    for (int kc = 0; kc < 4; kc++) {
        const int c0 = kc * 16 + 2 * t, c1 = c0 + 8;
        q_reg[kc][0] = (r0 < n) ? *(const u32*)(qh + (size_t)r0 * 64 + c0) : 0u;
        q_reg[kc][1] = (r1 < n) ? *(const u32*)(qh + (size_t)r1 * 64 + c0) : 0u;
        q_reg[kc][2] = (r0 < n) ? *(const u32*)(qh + (size_t)r0 * 64 + c1) : 0u;
        q_reg[kc][3] = (r1 < n) ? *(const u32*)(qh + (size_t)r1 * 64 + c1) : 0u;
    }

    float m0 = -1e38f, m1 = -1e38f;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[8][4];
#pragma unroll
    for (int db = 0; db < 8; db++) {
        o_acc[db][0] = o_acc[db][1] = o_acc[db][2] = o_acc[db][3] = 0.0f;
    }

    for (int k0 = 0; k0 < n; k0 += 32) {
        // 128 threads load 32*64 u16s = 1024 u32s -> 8 u32s each.
#pragma unroll
        for (int it = 0; it < 8; it++) {
            const int u_idx = tid + it * 128;
            const int kk = u_idx >> 5;
            const int dd = (u_idx & 31) * 2;
            const int gk = k0 + kk;
            const u32 kv = (gk < n) ? *(const u32*)(kh + (size_t)gk * 64 + dd) : 0u;
            const u32 vv = (gk < n) ? *(const u32*)(vh + (size_t)gk * 64 + dd) : 0u;
            *(u32*)(&Ksh[kk * 64 + dd]) = kv;
            Vsh[dd][kk] = (u16)(vv & 0xffffu);
            Vsh[dd + 1][kk] = (u16)(vv >> 16);
        }
        __syncthreads();

        float s_tile[4][4];
#pragma unroll
        for (int nb = 0; nb < 4; nb++) {
            s_tile[nb][0] = s_tile[nb][1] = s_tile[nb][2] = s_tile[nb][3] = 0.0f;
            const u16* krow = &Ksh[(nb * 8 + g) * 64];
#pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                const u32 b0 = *(const u32*)(krow + kc * 16 + 2 * t);
                const u32 b1 = *(const u32*)(krow + kc * 16 + 2 * t + 8);
                mma16816(s_tile[nb], q_reg[kc][0], q_reg[kc][1], q_reg[kc][2], q_reg[kc][3], b0, b1);
            }
        }

        float mt0 = -1e38f, mt1 = -1e38f;
#pragma unroll
        for (int nb = 0; nb < 4; nb++) {
            const int gk0 = k0 + nb * 8 + 2 * t;
            const int gk1 = gk0 + 1;
            s_tile[nb][0] = (gk0 < n) ? s_tile[nb][0] * scale : -1e38f;
            s_tile[nb][1] = (gk1 < n) ? s_tile[nb][1] * scale : -1e38f;
            s_tile[nb][2] = (gk0 < n) ? s_tile[nb][2] * scale : -1e38f;
            s_tile[nb][3] = (gk1 < n) ? s_tile[nb][3] * scale : -1e38f;
            mt0 = fmaxf(mt0, fmaxf(s_tile[nb][0], s_tile[nb][1]));
            mt1 = fmaxf(mt1, fmaxf(s_tile[nb][2], s_tile[nb][3]));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(D4V_FULL, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(D4V_FULL, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(D4V_FULL, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(D4V_FULL, mt1, 2));

        const float m0_new = fmaxf(m0, mt0);
        const float m1_new = fmaxf(m1, mt1);
        const float a0 = (m0 <= -1e37f) ? 0.0f : expf(m0 - m0_new);
        const float a1 = (m1 <= -1e37f) ? 0.0f : expf(m1 - m1_new);
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (int db = 0; db < 8; db++) {
            o_acc[db][0] *= a0;
            o_acc[db][1] *= a0;
            o_acc[db][2] *= a1;
            o_acc[db][3] *= a1;
        }
        m0 = m0_new;
        m1 = m1_new;

        float lt0 = 0.0f, lt1 = 0.0f;
#pragma unroll
        for (int nb = 0; nb < 4; nb++) {
            const int gk0 = k0 + nb * 8 + 2 * t;
            const int gk1 = gk0 + 1;
            const float p0 = (gk0 < n) ? expf(s_tile[nb][0] - m0) : 0.0f;
            const float p1 = (gk1 < n) ? expf(s_tile[nb][1] - m0) : 0.0f;
            const float p2 = (gk0 < n) ? expf(s_tile[nb][2] - m1) : 0.0f;
            const float p3 = (gk1 < n) ? expf(s_tile[nb][3] - m1) : 0.0f;
            s_tile[nb][0] = p0;
            s_tile[nb][1] = p1;
            s_tile[nb][2] = p2;
            s_tile[nb][3] = p3;
            lt0 += p0 + p1;
            lt1 += p2 + p3;
        }
        lt0 += __shfl_xor_sync(D4V_FULL, lt0, 1);
        lt0 += __shfl_xor_sync(D4V_FULL, lt0, 2);
        lt1 += __shfl_xor_sync(D4V_FULL, lt1, 1);
        lt1 += __shfl_xor_sync(D4V_FULL, lt1, 2);
        l0 += lt0;
        l1 += lt1;

#pragma unroll
        for (int kh_i = 0; kh_i < 2; kh_i++) {
            const u32 pa0 = pack_bf2(s_tile[2 * kh_i][0], s_tile[2 * kh_i][1]);
            const u32 pa1 = pack_bf2(s_tile[2 * kh_i][2], s_tile[2 * kh_i][3]);
            const u32 pa2 = pack_bf2(s_tile[2 * kh_i + 1][0], s_tile[2 * kh_i + 1][1]);
            const u32 pa3 = pack_bf2(s_tile[2 * kh_i + 1][2], s_tile[2 * kh_i + 1][3]);
            const int kbase = kh_i * 16 + 2 * t;
#pragma unroll
            for (int db = 0; db < 8; db++) {
                const u32 b0 = *(const u32*)(&Vsh[db * 8 + g][kbase]);
                const u32 b1 = *(const u32*)(&Vsh[db * 8 + g][kbase + 8]);
                mma16816(o_acc[db], pa0, pa1, pa2, pa3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int d_stride = nh * 64;
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (r0 < n) {
        float* o0 = out + (size_t)r0 * d_stride + (size_t)h * 64;
#pragma unroll
        for (int db = 0; db < 8; db++) {
            o0[db * 8 + 2 * t] = o_acc[db][0] * inv0;
            o0[db * 8 + 2 * t + 1] = o_acc[db][1] * inv0;
        }
    }
    if (r1 < n) {
        float* o1 = out + (size_t)r1 * d_stride + (size_t)h * 64;
#pragma unroll
        for (int db = 0; db < 8; db++) {
            o1[db * 8 + 2 * t] = o_acc[db][2] * inv1;
            o1[db * 8 + 2 * t + 1] = o_acc[db][3] * inv1;
        }
    }
#endif
}

// Generic warp-dot FlashAttention fallback for < sm_80, F16, or hd != 64 (supports hd <= 128).
// 8 warps (256 threads), 1 warp per Q row, BK = 32.
extern "C" __global__ void __launch_bounds__(256)
d4v_flash_attn_16(const u16* __restrict__ q16, const u16* __restrict__ k16, const u16* __restrict__ v16,
                  float* __restrict__ out, int n, int nh, int hd, float scale, int bf16) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h = blockIdx.y;
    const int qr = blockIdx.x * 8 + warp;
    const size_t plane = (size_t)n * hd;
    const u16* qh = q16 + (size_t)h * plane;
    const u16* kh = k16 + (size_t)h * plane;
    const u16* vh = v16 + (size_t)h * plane;

    extern __shared__ u16 smem[];
    u16* Ksh = smem;
    u16* Vsh = smem + 32 * hd;

    float qr_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (qr < n) {
        for (int d = lane, idx = 0; d < hd && idx < 4; d += 32, idx++) {
            qr_v[idx] = from16(qh[(size_t)qr * hd + d], bf16) * scale;
        }
    }
    float m_i = -1e38f, l_i = 0.0f;

    for (int k0 = 0; k0 < n; k0 += 32) {
        const int nk = min(32, n - k0);
        for (int i = tid; i < nk * hd; i += 256) {
            const int kk = i / hd, dd = i - kk * hd;
            Ksh[i] = kh[(size_t)(k0 + kk) * hd + dd];
            Vsh[i] = vh[(size_t)(k0 + kk) * hd + dd];
        }
        __syncthreads();

        if (qr < n) {
            float sc[32];
            float mt = -1e38f;
            for (int k = 0; k < nk; k++) {
                float dot = 0.0f;
                for (int d = lane, idx = 0; d < hd && idx < 4; d += 32, idx++) {
                    dot = fmaf(qr_v[idx], from16(Ksh[k * hd + d], bf16), dot);
                }
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(D4V_FULL, dot, o);
                sc[k] = dot;
                mt = fmaxf(mt, dot);
            }
            const float m_new = fmaxf(m_i, mt);
            const float alpha = (m_i <= -1e37f) ? 0.0f : expf(m_i - m_new);
            l_i *= alpha;
            for (int idx = 0; idx < 4; idx++) o_v[idx] *= alpha;
            m_i = m_new;
            for (int k = 0; k < nk; k++) {
                const float p = expf(sc[k] - m_i);
                l_i += p;
                for (int d = lane, idx = 0; d < hd && idx < 4; d += 32, idx++) {
                    o_v[idx] = fmaf(p, from16(Vsh[k * hd + d], bf16), o_v[idx]);
                }
            }
        }
        __syncthreads();
    }

    if (qr < n && l_i > 0.0f) {
        const float inv = 1.0f / l_i;
        float* row = out + (size_t)qr * (nh * hd) + (size_t)h * hd;
        for (int d = lane, idx = 0; d < hd && idx < 4; d += 32, idx++) {
            row[d] = o_v[idx] * inv;
        }
    }
}
