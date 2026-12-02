// Kernels of the Kandinsky ImageSR transformer on CUDA (`gpu_cuda/ksr.rs`):
// the gated residual with the next LayerNorm and modulation in one pass over
// a row, a projection's bias with the per-head RMS norm and rotation straight
// into the flash attention's layouts, and the erf GELU.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ u16 f2h_sat(float f) {
    return f2h(fminf(fmaxf(f, -65504.0f), 65504.0f));
}

__device__ float block_sum(float v) {
    __shared__ float red[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = (blockDim.x + 31) >> 5;
    for (int k = 16; k > 0; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < NW; k++) tot += red[k];
    __syncthreads();
    return tot;
}

// x += g · y + c (with `y`; c may be null), then xn = f16(LN(x) · sc + sh)
// (with `xn`). A block a row of `width`.
extern "C" __global__ void ks_row(float* __restrict__ x, const float* __restrict__ y, u16* __restrict__ xn,
                                  const float* __restrict__ g, const float* __restrict__ c, const float* __restrict__ sc,
                                  const float* __restrict__ sh, int width, float eps)
{
    const size_t r = blockIdx.x;
    float* xr = x + r * width;
    const float* yr = y ? y + r * width : 0;
    float a = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        if (yr) xr[i] += g[i] * yr[i] + (c ? c[i] : 0.0f);
        a += xr[i];
    }
    if (!xn) return;
    const float mean = block_sum(a) / width;
    float q = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float d = xr[i] - mean;
        q += d * d;
    }
    const float inv = rsqrtf(block_sum(q) / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) xn[r * width + i] = f2h_sat((xr[i] - mean) * inv * sc[i] + sh[i]);
}

// A projection y [n][3 · heads · hd] (q | k | v) plus its bias into the flash
// kernel's three layouts: q and k RMS-normed (eps) with their weights and
// rotated by cs / sn ([n][hd/2]). A block of 32 a (row, part · heads + head).
extern "C" __global__ void ks_heads(const float* __restrict__ y, const float* __restrict__ bias, u16* __restrict__ q,
                                    u16* __restrict__ k, u16* __restrict__ v, const float* __restrict__ wq,
                                    const float* __restrict__ wk, const float* __restrict__ cs,
                                    const float* __restrict__ sn, int n, int heads, int hd, float eps)
{
    const int r = blockIdx.x, ph = blockIdx.y, part = ph / heads, h = ph - part * heads, lane = threadIdx.x, hp = hd / 2;
    const float* s = y + ((size_t)r * 3 * heads + ph) * hd;
    const float* b = bias + (size_t)ph * hd;
    const float* w = part == 0 ? wq : wk;
    float inv = 1.0f;
    if (part < 2) {
        float ss = 0.0f;
        for (int i = lane; i < hd; i += 32) {
            const float t = s[i] + b[i];
            ss += t * t;
        }
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        inv = rsqrtf(ss / hd + eps);
    }
    for (int j = lane; j < hp; j += 32) {
        float e0 = s[2 * j] + b[2 * j], e1 = s[2 * j + 1] + b[2 * j + 1];
        if (part < 2) {
            const float a = e0 * inv * w[2 * j], c2 = e1 * inv * w[2 * j + 1];
            const float c = cs[(size_t)r * hp + j], sv = sn[(size_t)r * hp + j];
            e0 = a * c - c2 * sv;
            e1 = a * sv + c2 * c;
        }
        const float e[2] = {e0, e1};
        for (int t = 0; t < 2; t++) {
            const int d = 2 * j + t;
            const u16 o = f2h_sat(e[t]);
            if (part == 0) {
                q[((size_t)h * n + r) * hd + d] = o;
            } else if (part == 1) {
                const int m = d >> 3, tig = (d & 7) >> 1;
                k[((size_t)h * n + r) * hd + (size_t)tig * (hd >> 2) + 2 * m + (d & 1)] = o;
            } else {
                const int jj = d >> 3, gid = d & 7;
                v[(size_t)h * n * hd + ((size_t)(r >> 4) * 32 + gid * 4 + ((r & 7) >> 1)) * (hd >> 1) + jj * 4 +
                  ((r & 15) >> 3) * 2 + (r & 1)] = o;
            }
        }
    }
}

// act = f16(gelu_erf(y) · inv) over `total` values.
extern "C" __global__ void ks_gelu(const float* __restrict__ y, u16* __restrict__ act, float inv, u64 total)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = y[i];
    act[i] = f2h_sat(0.5f * v * (1.0f + erff(v * 0.70710678118f)) * inv);
}

// y[i] += b[i % width].
extern "C" __global__ void ks_bias(float* __restrict__ y, const float* __restrict__ b, int width, u64 total)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    y[i] += b[i % width];
}
