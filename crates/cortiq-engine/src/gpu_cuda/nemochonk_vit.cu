// Resident FP16/FP32 Pixtral ViT kernels on CUDA (`mistral_large5` vision sidecar).

typedef unsigned short u16;
typedef unsigned int u32;

#define FULL 0xFFFFFFFFu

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

__device__ __forceinline__ float siluf(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(FULL, v, o);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
    }
    return v;
}

extern "C" __global__ void nc_vit_f32_to_f16(const float* __restrict__ src,
                                              u16* __restrict__ dst,
                                              size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2h(src[i]);
}

// Non-aliasing RMSNorm in F32 (`ln_pre`, `pre_mm_norm`). Grid: (n, 1), Block: 256.
extern "C" __global__ void nc_vit_rmsnorm_f32(const float* __restrict__ x,
                                              const float* __restrict__ w,
                                              float eps,
                                              float* __restrict__ out,
                                              int n, int d)
{
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    __shared__ float sw[8];
    const float* xt = x + (size_t)t * d;
    float* yt = out + (size_t)t * d;

    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        const float v = xt[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? sw[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) sw[0] = rsqrtf(tot / (float)d + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    for (int i = tid; i < d; i += blockDim.x) {
        yt[i] = xt[i] * inv * w[i];
    }
}

// RMSNorm reading F32 `x`, writing F16 `out_f16`. Grid: (n, 1), Block: 256.
extern "C" __global__ void nc_vit_rmsnorm_to_f16(const float* __restrict__ x,
                                                 const float* __restrict__ w,
                                                 float eps,
                                                 u16* __restrict__ out_f16,
                                                 int n, int d)
{
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    __shared__ float sw[8];
    const float* xt = x + (size_t)t * d;
    u16* yt = out_f16 + (size_t)t * d;

    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        const float v = xt[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? sw[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) sw[0] = rsqrtf(tot / (float)d + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    for (int i = tid; i < d; i += blockDim.x) {
        yt[i] = f2h(xt[i] * inv * w[i]);
    }
}

// Apply 2D interleaved complex RoPE to F16 Q/K and pack Q/K/V from `[n, nh*hd]`
// into `[nh, n, hd]` for strided batched GEMM. Grid: (n, nh), Block: 128.
extern "C" __global__ void nc_vit_rope2d_pack_f16(const u16* __restrict__ q,
                                                  const u16* __restrict__ k,
                                                  const u16* __restrict__ v,
                                                  const float* __restrict__ cos_t,
                                                  const float* __restrict__ sin_t,
                                                  u16* __restrict__ qh,
                                                  u16* __restrict__ kh,
                                                  u16* __restrict__ vh,
                                                  int n, int nh, int hd)
{
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    if (p >= n || h >= nh) return;
    const int tid = threadIdx.x;
    const int inner = nh * hd;
    const int half = hd >> 1;

    const u16* q_src = q + (size_t)p * inner + (size_t)h * hd;
    const u16* k_src = k + (size_t)p * inner + (size_t)h * hd;
    const u16* v_src = v + (size_t)p * inner + (size_t)h * hd;
    u16* qh_dst = qh + ((size_t)h * n + p) * hd;
    u16* kh_dst = kh + ((size_t)h * n + p) * hd;
    u16* vh_dst = vh + ((size_t)h * n + p) * hd;

    const size_t cs_base = (size_t)p * half;
    for (int j = tid; j < half; j += blockDim.x) {
        const float c = cos_t[cs_base + j];
        const float s = sin_t[cs_base + j];
        const float q0 = h2f(q_src[2 * j]);
        const float q1 = h2f(q_src[2 * j + 1]);
        qh_dst[2 * j]     = f2h(q0 * c - q1 * s);
        qh_dst[2 * j + 1] = f2h(q0 * s + q1 * c);
        const float k0 = h2f(k_src[2 * j]);
        const float k1 = h2f(k_src[2 * j + 1]);
        kh_dst[2 * j]     = f2h(k0 * c - k1 * s);
        kh_dst[2 * j + 1] = f2h(k0 * s + k1 * c);
        vh_dst[2 * j]     = v_src[2 * j];
        vh_dst[2 * j + 1] = v_src[2 * j + 1];
    }
}

// Row-wise FP32 softmax -> F16 `[rows, n]`. Grid: (rows, 1), Block: 256.
extern "C" __global__ void nc_vit_softmax_f16(const float* __restrict__ scores,
                                              u16* __restrict__ probs_f16,
                                              int rows, int n)
{
    const int r = blockIdx.x;
    if (r >= rows || n <= 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    __shared__ float smem[8];
    const float* row = scores + (size_t)r * n;
    u16* out = probs_f16 + (size_t)r * n;

    float mx = -3.4028234e38f;
    for (int col = tid; col < n; col += blockDim.x) {
        mx = fmaxf(mx, row[col]);
    }
    mx = warp_max(mx);
    if (lane == 0) smem[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float wmax = (lane < nw) ? smem[lane] : -3.4028234e38f;
        wmax = warp_max(wmax);
        if (lane == 0) smem[0] = wmax;
    }
    __syncthreads();
    const float rmax = smem[0];

    float ss = 0.0f;
    for (int col = tid; col < n; col += blockDim.x) {
        ss += expf(row[col] - rmax);
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? smem[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) smem[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    __syncthreads();
    const float inv = smem[0];

    for (int col = tid; col < n; col += blockDim.x) {
        out[col] = f2h(expf(row[col] - rmax) * inv);
    }
}

// Unpack `[nh, n, hd]` -> `[n, nh * hd]`. Grid: (n, nh), Block: 128.
extern "C" __global__ void nc_vit_unpack_f16(const u16* __restrict__ oh,
                                             u16* __restrict__ attn,
                                             int n, int nh, int hd)
{
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    if (p >= n || h >= nh) return;
    const u16* src = oh + ((size_t)h * n + p) * hd;
    u16* dst = attn + (size_t)p * (nh * hd) + (size_t)h * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        dst[d] = src[d];
    }
}

extern "C" __global__ void nc_vit_swiglu_f16(u16* __restrict__ g1,
                                             const u16* __restrict__ g3,
                                             size_t n_elems)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        g1[i] = f2h(siluf(h2f(g1[i])) * h2f(g3[i]));
    }
}

// Channel-major 2D unfold matching `Mistral3PatchMerger`: `[ch * m * m + kh * m + kw]`
// per merged patch `(mr, mc)`. Grid: (h_m * w_m, 1), Block: 256.
extern "C" __global__ void nc_vit_unfold_f16(const float* __restrict__ x,
                                             u16* __restrict__ out_f16,
                                             int h_m, int w_m, int w_p, int m, int d)
{
    const int patch = blockIdx.x;
    if (patch >= h_m * w_m) return;
    const int mr = patch / w_m;
    const int mc = patch % w_m;
    const int mm = m * m;
    const int merge_in = d * mm;
    u16* dst = out_f16 + (size_t)patch * merge_in;
    for (int idx = threadIdx.x; idx < merge_in; idx += blockDim.x) {
        const int ch = idx / mm;
        const int rem = idx - ch * mm;
        const int kh = rem / m;
        const int kw = rem - kh * m;
        const size_t src_patch = (size_t)(mr * m + kh) * w_p + (mc * m + kw);
        dst[idx] = f2h(x[src_patch * d + ch]);
    }
}

extern "C" __global__ void nc_vit_gelu_f16(u16* __restrict__ x,
                                           size_t n_elems,
                                           int tanh_approx)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const float v = h2f(x[i]);
    float y;
    if (tanh_approx) {
        y = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    } else {
        y = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
    x[i] = f2h(y);
}
