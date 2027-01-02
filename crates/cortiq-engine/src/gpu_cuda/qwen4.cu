// Qwen3.8-Flash-Next (qwen4_exp) on CUDA: the kernels between the cuBLAS
// GEMMs of a whole chunk of tokens. Every buffer is [token][...] row-major;
// a GEMM operand is "wt": f16 when `half` is set (tensor cores), f32 otherwise.
// Compiled by NVRTC as its own module, so it carries its own helpers.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;
// The sparse-index top-k by radix select (q4_idx_topk; 0 = the one-bit search).
#ifndef TOPK_RADIX
#define TOPK_RADIX 1
#endif

// Q4_V100: the kernels measured on compute capability 7.0 (Tesla V100) only. Every other card compiles the
// text under `#else`, the kernels it was measured with.
#define Q4_V100 (__CUDA_ARCH__ == 700)
// A word of weights read once in a launch. On the V100 through the L1 as streaming data (`__ldcs`): 24 MB of experts,
// gate and up 42.4 -> 38.6 us, down 24.0 -> 21.5 us, and nothing else changes. Elsewhere the plain load, as measured.
#if Q4_V100
#define LDW(p) __ldcs(p)
#else
#define LDW(p) (*(p))
#endif

// Programmatic dependent launch (CMF_QWEN_PDL=1): a kernel may start while its predecessor drains. It first waits for the
// predecessor to finish and flush (griddepcontrol.wait), then lets its own successor launch. Without the attribute on
// the launch both are no-ops.
#if __CUDA_ARCH__ >= 900
#define PDL_PRO() do { asm volatile("griddepcontrol.wait;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;"); } while (0)
#else
#define PDL_PRO() do { } while (0)
#endif

// F64OPS=0 (the fast precision): the norms, gates and the conv of the kernels below in f32. A GeForce part runs f64
// at 1/64 of the f32 rate and these small kernels waited on chains of f64 exp/log/sqrt; the exact precision keeps
// f64 (the host's arithmetic).
#ifndef F64OPS
#define F64OPS 1
#endif
#if F64OPS
typedef double acc64;
#define EXP64(x) exp(x)
#define LOG1P64(x) log1p(x)
#define SQRT64(x) sqrt(x)
#define D64(x) (x)
#else
typedef float acc64;
#define EXP64(x) expf(x)
#define LOG1P64(x) log1pf(x)
#define SQRT64(x) sqrtf(x)
#define D64(x) ((float)(x))
#endif
__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ u16 f2h_sat(float f) { return f2h(fminf(fmaxf(f, -65504.0f), 65504.0f)); }
__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
}
// Store / load one element of a wt buffer.
__device__ __forceinline__ void stf(void* p, u64 i, float v, int half) {
    if (half) ((u16*)p)[i] = f2h_sat(v); else ((float*)p)[i] = v;
}
__device__ __forceinline__ float ldf(const void* p, u64 i, int half) {
    return half ? h2f(((const u16*)p)[i]) : ((const float*)p)[i];
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x * sigm(x); }

// hyper [n][hc][hid] = the embedding row repeated over the streams.
extern "C" __global__ void q4_tile(const float* __restrict__ emb, float* __restrict__ hyper, int n, int hid, int hc)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * hid) return;
    const u64 t = i / hid, d = i - t * hid;
    const float v = emb[i];
    for (int s = 0; s < hc; s++) hyper[(t * hc + s) * hid + d] = v;
}

// Zero-centred group RMS norm, a block per (token, group):
// y = x * rsqrt(mean(x^2) + eps) * (1 + w). f32 into y and/or wt into yh
// (either may be null).
extern "C" __global__ void q4_grms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                   void* __restrict__ yh, int group, int groups, double eps, int half)
{ PDL_PRO();
    __shared__ acc64 red[256];
    const u64 b = blockIdx.x;
    const int g = (int)(b % groups);
    const float* xr = x + b * group;
    acc64 ss = D64(0.0);
    for (int i = threadIdx.x; i < group; i += blockDim.x) { const acc64 v = xr[i]; ss += v * v; }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = (float)(D64(1.0) / SQRT64(red[0] / (acc64)group + ((acc64)eps)));
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float v = xr[i] * inv * (1.0f + w[g * group + i]);
        if (y) y[b * group + i] = v;
        if (yh) stf(yh, b * group + i, v, half);
    }
}

// q4_grms after the previous block's inject, in one launch: row (t, s) of hyper first takes
// hyper += iw[t][s] * block[t], is stored back, and is then normed as in q4_grms.
extern "C" __global__ void q4_grms_inj(float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                       void* __restrict__ yh, int group, int groups, double eps, int half,
                                       const float* __restrict__ block, const float* __restrict__ iw)
{ PDL_PRO();
    __shared__ acc64 red[256];
    const u64 b = blockIdx.x;
    const int g = (int)(b % groups);
    const u64 t = b / groups;
    float* xr = x + b * group;
    const float* bk = block + t * group;
    const float a = iw[b];
    acc64 ss = D64(0.0);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float v = xr[i] + a * bk[i];
        xr[i] = v;
        ss += (acc64)v * (acc64)v;
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = (float)(D64(1.0) / SQRT64(red[0] / (acc64)group + ((acc64)eps)));
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float v = xr[i] * inv * (1.0f + w[g * group + i]);
        if (y) y[b * group + i] = v;
        if (yh) stf(yh, b * group + i, v, half);
    }
}

// q4_grms_inj with a float4 a thread (blockDim * 4 >= group) and the sum of squares by warp shuffles: the same row
// in one pass of loads and two reduction steps instead of eight barrier-separated ones.
extern "C" __global__ void q4_grms_inj4(float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                        void* __restrict__ yh, int group, int groups, double eps, int half,
                                        const float* __restrict__ block, const float* __restrict__ iw)
{
    __shared__ acc64 red[32];
    const u64 b = blockIdx.x;
    const int g = (int)(b % groups);
    const u64 t = b / groups;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    float4* xr = (float4*)(x + b * group);
    const int n4 = group >> 2;
    const float4 wv = tid < n4 ? ((const float4*)(w + (u64)g * group))[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v = (block && tid < n4) ? xr[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float a = block ? iw[b] : 0.0f;
    PDL_PRO();
    acc64 ss = D64(0.0);
    if (tid < n4) {
        if (!block) v = xr[tid];
        if (block) {
            const float4 bk = ((const float4*)(block + t * group))[tid];
            v.x = v.x + a * bk.x; v.y = v.y + a * bk.y; v.z = v.z + a * bk.z; v.w = v.w + a * bk.w;
            xr[tid] = v;
        }
        ss = (acc64)v.x * (acc64)v.x + (acc64)v.y * (acc64)v.y + (acc64)v.z * (acc64)v.z + (acc64)v.w * (acc64)v.w;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        acc64 r = lane < NW ? red[lane] : D64(0.0);
        for (int o = 16; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
        if (lane == 0) red[0] = r;
    }
    __syncthreads();
    const float inv = (float)(D64(1.0) / SQRT64(red[0] / (acc64)group + ((acc64)eps)));
    if (tid < n4) {
        const float o0 = v.x * inv * (1.0f + wv.x);
        const float o1 = v.y * inv * (1.0f + wv.y);
        const float o2 = v.z * inv * (1.0f + wv.z);
        const float o3 = v.w * inv * (1.0f + wv.w);
        if (y) ((float4*)(y + b * group))[tid] = make_float4(o0, o1, o2, o3);
        if (yh) {
            if (half) {
                const u32 lo = (u32)f2h_sat(o0) | ((u32)f2h_sat(o1) << 16);
                const u32 hi = (u32)f2h_sat(o2) | ((u32)f2h_sat(o3) << 16);
                ((uint2*)yh)[b * n4 + tid] = make_uint2(lo, hi);
            } else {
                ((float4*)yh)[b * n4 + tid] = make_float4(o0, o1, o2, o3);
            }
        }
    }
}

// The low-rank middle of a gated residual. low [n][R]: the first `lr` values
// become the wt operand silu(low / hc); the rest are the inject weights
// 2 * sigmoid(low / hc) -> iw [n][R - lr].
extern "C" __global__ void q4_hc_low(const float* __restrict__ low, void* __restrict__ lowh, float* __restrict__ iw,
                                     int n, int R, int lr, float hc, int half)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * R) return;
    const u64 t = i / R;
    const int c = (int)(i - t * R);
    const float v = low[i] / hc;
    if (c < lr) stf(lowh, t * lr + c, silu_f(v), half);
    else iw[t * (R - lr) + (c - lr)] = 2.0f * sigm(v);
}

// folded [n][hid] = sum over streams of sigmoid(mix) * normed / hc.
extern "C" __global__ void q4_hc_fold(const float* __restrict__ mix, const float* __restrict__ normed,
                                      float* __restrict__ folded, void* __restrict__ foldedh,
                                      int n, int hid, int hc, int half)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * hid) return;
    const u64 t = i / hid, d = i - t * hid;
    float acc = 0.0f;
    for (int s = 0; s < hc; s++) {
        const u64 o = (t * hc + s) * hid + d;
        acc += sigm(mix[o]) * normed[o] / (float)hc;
    }
    folded[i] = acc;
    if (foldedh) stf(foldedh, i, acc, half);
}

// hyper [n][hc][hid] += iw [n][hc] * block [n][hid].
extern "C" __global__ void q4_inject(float* __restrict__ hyper, const float* __restrict__ block,
                                     const float* __restrict__ iw, int n, int hid, int hc)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * hc * hid) return;
    const u64 t = i / ((u64)hc * hid);
    const u64 r = i - t * hc * hid;
    const int s = (int)(r / hid);
    hyper[i] += iw[t * hc + s] * block[t * hid + (r - (u64)s * hid)];
}

// The entry of an extra pass of a looped stack (qwen4_loop), a block per (token, stream). From the anchor `a`, the
// normalized exit of the pass before `ns` and the module's low-rank delta `d` (each [n][groups][group]), with the
// two gates after their tanh (`gs`, `gm`: [groups][group]):
//   out = a + gs * (ns * rms(a) / rms(ns) - a) + gm * (d * rms(a) / rms(d)),   rms(v) = sqrt(mean(v^2) + eps)
// over the stream's `group` values. The sums of squares are f64 in either precision, as the host's are;
// `out` is none of the inputs.
extern "C" __global__ void q4_loop_entry(const float* __restrict__ a, const float* __restrict__ ns,
                                         const float* __restrict__ d, const float* __restrict__ gs,
                                         const float* __restrict__ gm, float* __restrict__ out,
                                         int group, int groups, double eps)
{ PDL_PRO();
    __shared__ double ra[256];
    __shared__ double rn[256];
    __shared__ double rd[256];
    const u64 b = blockIdx.x;
    const int g = (int)(b % groups);
    const float* ar = a + b * group;
    const float* nr = ns + b * group;
    const float* dr = d + b * group;
    double sa = 0.0, sn = 0.0, sd = 0.0;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const double va = ar[i], vn = nr[i], vd = dr[i];
        sa += va * va;
        sn += vn * vn;
        sd += vd * vd;
    }
    ra[threadIdx.x] = sa;
    rn[threadIdx.x] = sn;
    rd[threadIdx.x] = sd;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            ra[threadIdx.x] += ra[threadIdx.x + s];
            rn[threadIdx.x] += rn[threadIdx.x + s];
            rd[threadIdx.x] += rd[threadIdx.x + s];
        }
        __syncthreads();
    }
    const double ma = sqrt(ra[0] / (double)group + eps);
    const float ks = (float)(ma / sqrt(rn[0] / (double)group + eps));
    const float kd = (float)(ma / sqrt(rd[0] / (double)group + eps));
    const float* gsr = gs + (u64)g * group;
    const float* gmr = gm + (u64)g * group;
    float* o = out + b * group;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float av = ar[i];
        o[i] = av + gsr[i] * (nr[i] * ks - av) + gmr[i] * (dr[i] * kd);
    }
}

// A cross-pass mixer of a looped stack (qwen4_loop), a block per (token, stream): the running state `x`
// ([n][groups][group], in place) takes in the low-rank delta `d` of the exit of the pass before, with the two
// gates after their tanh (`dk`, `gam`: [groups][group]):
//   x = x + dk * x + gam * (d * rms(x) / rms(d)),   rms(v) = sqrt(mean(v^2) + eps)
// over the stream's `group` values, rms(x) that of the state coming in: every thread has read its values of `x`
// for the sum before any is written. The sums of squares are f64 in either precision, as the host's are.
extern "C" __global__ void q4_loop_mix(float* __restrict__ x, const float* __restrict__ d,
                                       const float* __restrict__ dk, const float* __restrict__ gam,
                                       int group, int groups, double eps)
{ PDL_PRO();
    __shared__ double rx[256];
    __shared__ double rd[256];
    const u64 b = blockIdx.x;
    const int g = (int)(b % groups);
    float* xr = x + b * group;
    const float* dr = d + b * group;
    double sx = 0.0, sd = 0.0;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const double vx = xr[i], vd = dr[i];
        sx += vx * vx;
        sd += vd * vd;
    }
    rx[threadIdx.x] = sx;
    rd[threadIdx.x] = sd;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            rx[threadIdx.x] += rx[threadIdx.x + s];
            rd[threadIdx.x] += rd[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float k = (float)(sqrt(rx[0] / (double)group + eps) / sqrt(rd[0] / (double)group + eps));
    const float* dkr = dk + (u64)g * group;
    const float* gr = gam + (u64)g * group;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float v = xr[i];
        xr[i] = v + dkr[i] * v + gr[i] * (dr[i] * k);
    }
}

// A right-aligned history of `cap` rows after a chunk of n rows:
// out[r] = the row at chunk position n - cap + r, older ones from `hist`.
extern "C" __global__ void q4_hist(const float* __restrict__ hist, const float* __restrict__ chunk,
                                   float* __restrict__ out, int cap, int width, int n)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)cap * width) return;
    const int r = (int)(i / width);
    const u64 c = i - (u64)r * width;
    const int src = n - cap + r;
    out[i] = src >= 0 ? chunk[(u64)src * width + c] : hist[(u64)(cap + src) * width + c];
}

extern "C" __global__ void q4_hist_batch(const u64* __restrict__ ptrs, int n_layers, int cap, int width, int n)
{ PDL_PRO();
    const int L = (int)blockIdx.y;
    if (L >= n_layers) return;
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)cap * width) return;
    const float* hist = (const float*)ptrs[3 * L + 0];
    const float* chunk = (const float*)ptrs[3 * L + 1];
    float* out = (float*)ptrs[3 * L + 2];
    const int r = (int)(i / width);
    const u64 c = i - (u64)r * width;
    const int src = n - cap + r;
    out[i] = src >= 0 ? chunk[(u64)src * width + c] : hist[(u64)(cap + src) * width + c];
}

// ---------------------------------------------------------------- GDN

// Causal depthwise conv over the chunk, then SiLU, in f64 as the host does:
// cq[t][c] = silu(qkv[t][c] * taps[c][kk-1] + sum_j row(t - (kk-1-j))[c] * taps[c][j]),
// rows before the chunk coming from the ring [(kk-1)][c_dim] (newest last).
extern "C" __global__ void q4_gdn_conv(const float* __restrict__ qkv, const float* __restrict__ ring,
                                       const float* __restrict__ taps, float* __restrict__ cq,
                                       int n, int c_dim, int kk)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * c_dim) return;
    const int t = (int)(i / c_dim);
    const u64 c = i - (u64)t * c_dim;
    const float* tp = taps + c * kk;
    acc64 acc = (acc64)qkv[i] * (acc64)tp[kk - 1];
    for (int j = 0; j < kk - 1; j++) {
        const int src = t - (kk - 1 - j);
        const float v = src >= 0 ? qkv[(u64)src * c_dim + c] : ring[(u64)(kk - 1 + src) * c_dim + c];
        acc += (acc64)v * (acc64)tp[j];
    }
    cq[i] = (float)(acc / (D64(1.0) + EXP64(-acc)));
}

#if Q4_V100
// L2 norm of the q and k heads in place, a block per (token, head of 2 * nk):
// q heads also divided by sqrt(dk).
extern "C" __global__ void q4_gdn_prep(float* __restrict__ cq, int c_dim, int nk, int dk)
{ PDL_PRO();
    __shared__ acc64 red[256];
    const u64 t = blockIdx.x / (2 * nk);
    const int g = (int)(blockIdx.x - t * (2 * nk));
    float* xr = cq + t * c_dim + (u64)g * dk;
    acc64 ss = D64(0.0);
#if !F64OPS
    if ((int)blockDim.x == 128) {
        const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        float s0 = 0.0f;
        for (int i = tid; i < dk; i += 128) { const float v = xr[i]; s0 = fmaf(v, v, s0); }
        for (int o = 16; o > 0; o >>= 1) s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        if (lane == 0) red[warp] = s0;
        __syncthreads();
        const float sum = (float)red[0] + (float)red[1] + (float)red[2] + (float)red[3] + 1e-6f;
        const float inv = g < nk ? rsqrtf(sum * (float)dk) : rsqrtf(sum);
        for (int i = tid; i < dk; i += 128) xr[i] *= inv;
        return;
    }
#endif
    for (int i = threadIdx.x; i < dk; i += blockDim.x) { const acc64 v = xr[i]; ss += v * v; }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const acc64 nrm = SQRT64(red[0] + D64(1e-6));
    const float inv = (float)(D64(1.0) / (g < nk ? nrm * SQRT64((acc64)dk) : nrm));
    for (int i = threadIdx.x; i < dk; i += blockDim.x) xr[i] *= inv;
}
#else
// L2 norm of the q and k heads in place, a block per (token, head of 2 * nk):
// q heads also divided by sqrt(dk).
extern "C" __global__ void q4_gdn_prep(float* __restrict__ cq, int c_dim, int nk, int dk)
{ PDL_PRO();
    __shared__ acc64 red[256];
    const u64 t = blockIdx.x / (2 * nk);
    const int g = (int)(blockIdx.x - t * (2 * nk));
    float* xr = cq + t * c_dim + (u64)g * dk;
    acc64 ss = D64(0.0);
    for (int i = threadIdx.x; i < dk; i += blockDim.x) { const acc64 v = xr[i]; ss += v * v; }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const acc64 nrm = SQRT64(red[0] + D64(1e-6));
    const float inv = (float)(D64(1.0) / (g < nk ? nrm * SQRT64((acc64)dk) : nrm));
    for (int i = threadIdx.x; i < dk; i += blockDim.x) xr[i] *= inv;
}
#endif

// Decay and write gates of every (token, value head):
// gb[t][h] = exp(-exp(a_log) * softplus(a + dt_bias)), gb[t][nv + h] = sigmoid(b).
// ab [n][2 * nv] holds a then b.
extern "C" __global__ void q4_gdn_gb(const float* __restrict__ ab, const float* __restrict__ a_log,
                                     const float* __restrict__ dt_bias, float* __restrict__ gb, int n, int nv)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * nv) return;
    const u64 t = i / nv;
    const int h = (int)(i - t * nv);
    const acc64 x = (acc64)ab[t * 2 * nv + h] + (acc64)dt_bias[h];
    const acc64 sp = x > D64(20.0) ? x : LOG1P64(EXP64(x));
    gb[t * 2 * nv + h] = (float)EXP64(-EXP64((acc64)a_log[h]) * sp);
    gb[t * 2 * nv + nv + h] = (float)(D64(1.0) / (D64(1.0) + EXP64(-(acc64)ab[t * 2 * nv + nv + h])));
}

// Fused decode GDN pre-scan (conv+silu + ring history + q/k L2 norm + gb):
// replaces q4_gdn_conv + q4_hist + q4_gdn_prep + q4_gdn_gb when !F64OPS, n <= 8, c_dim % 128 == 0, dk == 128, nv <= 128.
// Grid (n * (c_dim / 128), 1), 128 threads.
extern "C" __global__ void __launch_bounds__(128) q4_gdn_pre(
    const float* __restrict__ qkv, const float* __restrict__ ring, const float* __restrict__ taps,
    float* __restrict__ cq, float* __restrict__ ring2,
    const float* __restrict__ ab, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ gb, int n, int c_dim, int kk, int nk, int dk, int nv)
{ PDL_PRO();
    __shared__ float wred[4];
    const int nblk = c_dim >> 7;
    const int t = blockIdx.x / nblk, blk = blockIdx.x - t * nblk;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int c = blk * 128 + tid;
    const float* tp = taps + (u64)c * kk;
    float acc = qkv[(u64)t * c_dim + c] * tp[kk - 1];
    for (int j = 0; j < kk - 1; j++) {
        const int src = t - (kk - 1 - j);
        const float v = src >= 0 ? qkv[(u64)src * c_dim + c] : ring[(u64)(kk - 1 + src) * c_dim + c];
        acc += v * tp[j];
    }
    float val = acc / (1.0f + expf(-acc));
    if (blk < 2 * nk) {
        float ss = val * val;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) wred[warp] = ss;
        __syncthreads();
        const float sum = wred[0] + wred[1] + wred[2] + wred[3] + 1e-6f;
        const float inv = blk < nk ? rsqrtf(sum * (float)dk) : rsqrtf(sum);
        val *= inv;
    }
    cq[(u64)t * c_dim + c] = val;
    if (t == 0 && kk > 1) {
        const int cap = kk - 1;
        for (int r = 0; r < cap; r++) {
            const int src = n - cap + r;
            ring2[(u64)r * c_dim + c] = src >= 0 ? qkv[(u64)src * c_dim + c] : ring[(u64)(cap + src) * c_dim + c];
        }
    }
    if (blk == 0 && tid < nv) {
        const float x = ab[(u64)t * 2 * nv + tid] + dt_bias[tid];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        gb[(u64)t * 2 * nv + tid] = expf(-expf(a_log[tid]) * sp);
        gb[(u64)t * 2 * nv + nv + tid] = 1.0f / (1.0f + expf(-ab[(u64)t * 2 * nv + nv + tid]));
    }
}

__device__ __forceinline__ float wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The delta-rule scan over the chunk. A warp owns one column (value head h,
// value dim dj) of the state S [nv][dk][dv]; a lane keeps 4 of its dk = 128
// cells in registers. Per token: kv = S . k, delta = (v - g kv) beta,
// S = g S + k delta, o = q . S. Blocks of 256 threads = 8 columns.
extern "C" __global__ void q4_gdn_scan(const float* __restrict__ cq, const float* __restrict__ gb,
                                       const float* S, float* So, float* __restrict__ o,
                                       int n, int c_dim, int nv, int nk, int dk, int dv)
{ PDL_PRO();
    const int col = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (col >= nv * dv) return;
    const int lane = threadIdx.x & 31;
    const int h = col / dv, dj = col - h * dv;
    const int ko = h / (nv / nk);
    const int kd = nk * dk;
    const u64 qo = (u64)ko * dk + lane * 4, kofs = (u64)kd + qo, vo = (u64)2 * kd + (u64)h * dv + dj;
    const u64 so = ((u64)h * dk + lane * 4) * dv + dj;
    const float* sp = S + so;
    float s0 = sp[0], s1 = sp[dv], s2 = sp[2 * dv], s3 = sp[3 * dv];
    for (int t = 0; t < n; t++) {
        const float* row = cq + (u64)t * c_dim;
        const float4 kf = *(const float4*)(row + kofs);
        const float4 qf = *(const float4*)(row + qo);
        const float g = gb[(u64)t * 2 * nv + h], beta = gb[(u64)t * 2 * nv + nv + h];
        const float kv = wsum(s0 * kf.x + s1 * kf.y + s2 * kf.z + s3 * kf.w);
        const float delta = (row[vo] - g * kv) * beta;
        s0 = g * s0 + kf.x * delta;
        s1 = g * s1 + kf.y * delta;
        s2 = g * s2 + kf.z * delta;
        s3 = g * s3 + kf.w * delta;
        const float ov = wsum(qf.x * s0 + qf.y * s1 + qf.z * s2 + qf.w * s3);
        if (lane == 0) o[(u64)t * nv * dv + (u64)h * dv + dj] = ov;
    }
    float* wp = So + so;
    wp[0] = s0; wp[dv] = s1; wp[2 * dv] = s2; wp[3 * dv] = s3;
}

// of [n][nv][dv] (wt) = rms(o) * norm * sigmoid(z), a block per (token, head), f64.
// The gated delta rule with a state column per thread (dk == 128): thread dj of head h keeps S[h][*][dj] in
// registers, so a warp reads and writes 32 neighbouring floats of a state row at a time (q4_gdn_scan gave each lane
// four rows of one column: a 32-byte sector for every float). The key and query of a token are broadcast from
// shared memory; no warp sums. Grid (nv, dv / blockDim), block <= 128 columns.
extern "C" __global__ void q4_gdn_scan_c(const float* __restrict__ cq, const float* __restrict__ gb,
                                         const float* S, float* So, float* __restrict__ o,
                                         int n, int c_dim, int nv, int nk, int dk, int dv)
{ PDL_PRO();
    __shared__ float qs[128], ks[128];
    const int h = blockIdx.x, dj = blockIdx.y * blockDim.x + threadIdx.x;
    const int ko = h / (nv / nk);
    const int kd = nk * dk;
    const u64 qo = (u64)ko * dk, kofs = (u64)kd + qo, vo = (u64)2 * kd + (u64)h * dv + dj;
    const float* sp = S + (u64)h * dk * dv + dj;
    float st[128];
#pragma unroll
    for (int k = 0; k < 128; k++) st[k] = sp[(u64)k * dv];
    for (int t = 0; t < n; t++) {
        const float* row = cq + (u64)t * c_dim;
        __syncthreads();
        for (int k = threadIdx.x; k < 128; k += blockDim.x) { qs[k] = row[qo + k]; ks[k] = row[kofs + k]; }
        __syncthreads();
        const float g = gb[(u64)t * 2 * nv + h], beta = gb[(u64)t * 2 * nv + nv + h];
        float kv = 0.0f;
#pragma unroll
        for (int k = 0; k < 128; k++) kv += st[k] * ks[k];
        const float delta = (row[vo] - g * kv) * beta;
        float ov = 0.0f;
#pragma unroll
        for (int k = 0; k < 128; k++) {
            st[k] = g * st[k] + ks[k] * delta;
            ov += qs[k] * st[k];
        }
        o[(u64)t * nv * dv + (u64)h * dv + dj] = ov;
    }
    float* wp = So + (u64)h * dk * dv + dj;
#pragma unroll
    for (int k = 0; k < 128; k++) wp[(u64)k * dv] = st[k];
}

#ifndef GDN_PARTS
#define GDN_PARTS 8
#endif
#if Q4_V100
// `q4_gdn_scan_c` with each state column split over GDN_PARTS adjacent lanes (128 / GDN_PARTS key rows each):
// GDN_PARTS times the blocks of a head, no barrier between tokens (a lane reads its slice of q and k straight
// from the row, the block's lanes share the loads), the two dot products summed over the parts by shuffles.
// Grid (nv, dv * GDN_PARTS / blockDim.x).
extern "C" __global__ void q4_gdn_scan_p(const float* __restrict__ cq, const float* __restrict__ gb,
                                         const float* S, float* So, float* __restrict__ o,
                                         int n, int c_dim, int nv, int nk, int dk, int dv)
{ PDL_PRO();
    constexpr int P = GDN_PARTS, KP = 128 / GDN_PARTS;
    const int h = blockIdx.x, tid = threadIdx.x;
    const int ko = h / (nv / nk);
    const int kd = nk * dk;
    if (n <= 32 && P == 8 && (int)blockDim.x == 128) {
        // Small-window coalesced path: 16 adjacent lanes hold 16 contiguous dj columns per half-warp,
        // so S/So loads and stores are 64-byte coalesced instead of stride-8KB uncoalesced.
        __shared__ float ksh[4][16], osh[4][16];
        const int l16 = tid & 15, p = tid >> 4;
        const int dj = blockIdx.y * 16 + l16;
        const u64 qo = (u64)ko * dk + (u64)p * KP, kofs = (u64)kd + qo, vo = (u64)2 * kd + (u64)h * dv + dj;
        const float* sp = S + (u64)h * dk * dv + dj;
        float st[KP];
#pragma unroll
        for (int k = 0; k < KP; k++) st[k] = sp[(u64)(p * KP + k) * dv];
        for (int t = 0; t < n; t++) {
            const float* row = cq + (u64)t * c_dim;
            float qs[KP], ks[KP];
#pragma unroll
            for (int k = 0; k < KP; k += 4) {
                const float4 a = *(const float4*)(row + qo + k), b = *(const float4*)(row + kofs + k);
                qs[k] = a.x; qs[k + 1] = a.y; qs[k + 2] = a.z; qs[k + 3] = a.w;
                ks[k] = b.x; ks[k + 1] = b.y; ks[k + 2] = b.z; ks[k + 3] = b.w;
            }
            const float g = gb[(u64)t * 2 * nv + h], beta = gb[(u64)t * 2 * nv + nv + h];
            const float vv = row[vo];
            float kv = 0.0f;
#pragma unroll
            for (int k = 0; k < KP; k++) kv += st[k] * ks[k];
            kv += __shfl_xor_sync(0xffffffffu, kv, 16);
            if ((p & 1) == 0) ksh[p >> 1][l16] = kv;
            __syncthreads();
            kv = ksh[0][l16] + ksh[1][l16] + ksh[2][l16] + ksh[3][l16];
            const float delta = (vv - g * kv) * beta;
            float ov = 0.0f;
#pragma unroll
            for (int k = 0; k < KP; k++) {
                st[k] = g * st[k] + ks[k] * delta;
                ov += qs[k] * st[k];
            }
            ov += __shfl_xor_sync(0xffffffffu, ov, 16);
            if ((p & 1) == 0) osh[p >> 1][l16] = ov;
            __syncthreads();
            if (p == 0) o[(u64)t * nv * dv + (u64)h * dv + dj] = osh[0][l16] + osh[1][l16] + osh[2][l16] + osh[3][l16];
        }
        float* wp = So + (u64)h * dk * dv + dj;
#pragma unroll
        for (int k = 0; k < KP; k++) wp[(u64)(p * KP + k) * dv] = st[k];
        return;
    }
    const int p = tid % P;
    const int dj = blockIdx.y * (blockDim.x / P) + tid / P;
    const u64 qo = (u64)ko * dk + (u64)p * KP, kofs = (u64)kd + qo, vo = (u64)2 * kd + (u64)h * dv + dj;
    const float* sp = S + (u64)h * dk * dv + dj;
    float st[KP];
#pragma unroll
    for (int k = 0; k < KP; k++) st[k] = sp[(u64)(p * KP + k) * dv];
    for (int t = 0; t < n; t++) {
        const float* row = cq + (u64)t * c_dim;
        float qs[KP], ks[KP];
#pragma unroll
        for (int k = 0; k < KP; k += 4) {
            const float4 a = *(const float4*)(row + qo + k), b = *(const float4*)(row + kofs + k);
            qs[k] = a.x; qs[k + 1] = a.y; qs[k + 2] = a.z; qs[k + 3] = a.w;
            ks[k] = b.x; ks[k + 1] = b.y; ks[k + 2] = b.z; ks[k + 3] = b.w;
        }
        const float g = gb[(u64)t * 2 * nv + h], beta = gb[(u64)t * 2 * nv + nv + h];
        const float vv = row[vo];
        float kv = 0.0f;
#pragma unroll
        for (int k = 0; k < KP; k++) kv += st[k] * ks[k];
#pragma unroll
        for (int m = 1; m < P; m <<= 1) kv += __shfl_xor_sync(0xffffffffu, kv, m);
        const float delta = (vv - g * kv) * beta;
        float ov = 0.0f;
#pragma unroll
        for (int k = 0; k < KP; k++) {
            st[k] = g * st[k] + ks[k] * delta;
            ov += qs[k] * st[k];
        }
#pragma unroll
        for (int m = 1; m < P; m <<= 1) ov += __shfl_xor_sync(0xffffffffu, ov, m);
        if (p == 0) o[(u64)t * nv * dv + (u64)h * dv + dj] = ov;
    }
    float* wp = So + (u64)h * dk * dv + dj;
#pragma unroll
    for (int k = 0; k < KP; k++) wp[(u64)(p * KP + k) * dv] = st[k];
}

// Batched state-only GDN replay for partial settle across all dirty GDN layers in one launch.
// ptrs[4 * L + 0..3] = {cq, gb, S, So}. Grid (n_layers * nv, dv / 16), blockDim = 128 (P=8, KP=16).
extern "C" __global__ void q4_gdn_settle_p(const u64* __restrict__ ptrs, int n_layers, int n,
                                           int c_dim, int nv, int nk, int dk, int dv)
{ PDL_PRO();
    const int b = (int)blockIdx.x;
    const int L = b / nv, h = b - L * nv;
    if (L >= n_layers) return;
    const float* __restrict__ cq = (const float*)ptrs[4 * L + 0];
    const float* __restrict__ gb = (const float*)ptrs[4 * L + 1];
    const float* S = (const float*)ptrs[4 * L + 2];
    float* So = (float*)ptrs[4 * L + 3];
    constexpr int KP = 16;
    const int tid = threadIdx.x, l16 = tid & 15, p = tid >> 4;
    const int ko = h / (nv / nk), kd = nk * dk;
    const int dj = blockIdx.y * 16 + l16;
    __shared__ float ksh[2][4][16];
    const u64 kofs = (u64)kd + (u64)ko * dk + (u64)p * KP;
    const u64 vo = (u64)2 * kd + (u64)h * dv + dj;
    const float* sp = S + (u64)h * dk * dv + dj;
    float st[KP];
#pragma unroll
    for (int k = 0; k < KP; k++) st[k] = sp[(u64)(p * KP + k) * dv];
    for (int t = 0; t < n; t++) {
        const int b2 = t & 1;
        const float* row = cq + (u64)t * c_dim;
        float ks[KP];
#pragma unroll
        for (int k = 0; k < KP; k += 4) {
            const float4 b4 = *(const float4*)(row + kofs + k);
            ks[k] = b4.x; ks[k + 1] = b4.y; ks[k + 2] = b4.z; ks[k + 3] = b4.w;
        }
        const float g = gb[(u64)t * 2 * nv + h], beta = gb[(u64)t * 2 * nv + nv + h];
        const float vv = row[vo];
        float kv = 0.0f;
#pragma unroll
        for (int k = 0; k < KP; k++) kv += st[k] * ks[k];
        kv += __shfl_xor_sync(0xffffffffu, kv, 16);
        if ((p & 1) == 0) ksh[b2][p >> 1][l16] = kv;
        __syncthreads();
        kv = ksh[b2][0][l16] + ksh[b2][1][l16] + ksh[b2][2][l16] + ksh[b2][3][l16];
        const float delta = (vv - g * kv) * beta;
#pragma unroll
        for (int k = 0; k < KP; k++) st[k] = g * st[k] + ks[k] * delta;
    }
    float* wp = So + (u64)h * dk * dv + dj;
#pragma unroll
    for (int k = 0; k < KP; k++) wp[(u64)(p * KP + k) * dv] = st[k];
}

extern "C" __global__ void q4_gdn_out(const float* __restrict__ o, const float* __restrict__ z,
                                      const float* __restrict__ norm, void* __restrict__ ofh,
                                      int dv, double eps, int half)
{ PDL_PRO();
    __shared__ acc64 red[256];
    const u64 b = blockIdx.x;
    const float* xr = o + b * dv;
    acc64 ss = D64(0.0);
#if !F64OPS
    if ((int)blockDim.x == 128) {
        const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        float s0 = 0.0f;
        for (int i = tid; i < dv; i += 128) { const float v = xr[i]; s0 = fmaf(v, v, s0); }
        for (int o = 16; o > 0; o >>= 1) s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        if (lane == 0) red[warp] = s0;
        __syncthreads();
        const float inv = rsqrtf(((float)red[0] + (float)red[1] + (float)red[2] + (float)red[3]) / (float)dv + (float)eps);
        for (int i = tid; i < dv; i += 128) {
            const float gate = 1.0f / (1.0f + expf(-z[b * dv + i]));
            stf(ofh, b * dv + i, (xr[i] * inv) * norm[i] * gate, half);
        }
        return;
    }
#endif
    for (int i = threadIdx.x; i < dv; i += blockDim.x) { const acc64 v = xr[i]; ss += v * v; }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const acc64 inv = D64(1.0) / SQRT64(red[0] / (acc64)dv + ((acc64)eps));
    for (int i = threadIdx.x; i < dv; i += blockDim.x) {
        const acc64 gate = D64(1.0) / (D64(1.0) + EXP64(-(acc64)z[b * dv + i]));
        stf(ofh, b * dv + i, (float)(((acc64)xr[i] * inv) * (acc64)norm[i] * gate), half);
    }
}
#else
#ifndef GDN_COAL
#define GDN_COAL 0
#endif
// `q4_gdn_scan_c` with each state column split over GDN_PARTS adjacent lanes (128 / GDN_PARTS key rows each):
// GDN_PARTS times the blocks of a head, no barrier between tokens (a lane reads its slice of q and k straight
// from the row, the block's lanes share the loads), the two dot products summed over the parts by shuffles.
// Grid (nv, dv * GDN_PARTS / blockDim.x).
extern "C" __global__ void q4_gdn_scan_p(const float* __restrict__ cq, const float* __restrict__ gb,
                                         const float* S, float* So, float* __restrict__ o,
                                         int n, int c_dim, int nv, int nk, int dk, int dv)
{
    constexpr int P = GDN_PARTS, KP = 128 / GDN_PARTS;
    const int h = blockIdx.x, tid = threadIdx.x;
    const int ko = h / (nv / nk);
    const int kd = nk * dk;
#if GDN_COAL
    if (n <= 32 && P == 8 && (int)blockDim.x == 128) {
        // Small-window coalesced path: 16 adjacent lanes hold 16 contiguous dj columns per half-warp,
        // so S/So loads and stores are 64-byte coalesced instead of stride-8KB uncoalesced.
        __shared__ float ksh[4][16], osh[4][16];
        const int l16 = tid & 15, p = tid >> 4;
        const int dj = blockIdx.y * 16 + l16;
        const u64 qo = (u64)ko * dk + (u64)p * KP, kofs = (u64)kd + qo, vo = (u64)2 * kd + (u64)h * dv + dj;
        const float* sp = S + (u64)h * dk * dv + dj;
        float st[KP];
#pragma unroll
        for (int k = 0; k < KP; k++) st[k] = sp[(u64)(p * KP + k) * dv];
        PDL_PRO();
        for (int t = 0; t < n; t++) {
            const float* row = cq + (u64)t * c_dim;
            float qs[KP], ks[KP];
#pragma unroll
            for (int k = 0; k < KP; k += 4) {
                const float4 a = *(const float4*)(row + qo + k), b = *(const float4*)(row + kofs + k);
                qs[k] = a.x; qs[k + 1] = a.y; qs[k + 2] = a.z; qs[k + 3] = a.w;
                ks[k] = b.x; ks[k + 1] = b.y; ks[k + 2] = b.z; ks[k + 3] = b.w;
            }
            const float g = gb[(u64)t * 2 * nv + h], beta = gb[(u64)t * 2 * nv + nv + h];
            const float vv = row[vo];
            float kv = 0.0f;
#pragma unroll
            for (int k = 0; k < KP; k++) kv += st[k] * ks[k];
            kv += __shfl_xor_sync(0xffffffffu, kv, 16);
            if ((p & 1) == 0) ksh[p >> 1][l16] = kv;
            __syncthreads();
            kv = ksh[0][l16] + ksh[1][l16] + ksh[2][l16] + ksh[3][l16];
            const float delta = (vv - g * kv) * beta;
            float ov = 0.0f;
#pragma unroll
            for (int k = 0; k < KP; k++) {
                st[k] = g * st[k] + ks[k] * delta;
                ov += qs[k] * st[k];
            }
            ov += __shfl_xor_sync(0xffffffffu, ov, 16);
            if ((p & 1) == 0) osh[p >> 1][l16] = ov;
            __syncthreads();
            if (p == 0) o[(u64)t * nv * dv + (u64)h * dv + dj] = osh[0][l16] + osh[1][l16] + osh[2][l16] + osh[3][l16];
        }
        float* wp = So + (u64)h * dk * dv + dj;
#pragma unroll
        for (int k = 0; k < KP; k++) wp[(u64)(p * KP + k) * dv] = st[k];
        return;
    }
#endif
    const int p = tid % P;
    const int dj = blockIdx.y * (blockDim.x / P) + tid / P;
    const u64 qo = (u64)ko * dk + (u64)p * KP, kofs = (u64)kd + qo, vo = (u64)2 * kd + (u64)h * dv + dj;
    const float* sp = S + (u64)h * dk * dv + dj;
    float st[KP];
#pragma unroll
    for (int k = 0; k < KP; k++) st[k] = sp[(u64)(p * KP + k) * dv];
    PDL_PRO();
    for (int t = 0; t < n; t++) {
        const float* row = cq + (u64)t * c_dim;
        float qs[KP], ks[KP];
#pragma unroll
        for (int k = 0; k < KP; k += 4) {
            const float4 a = *(const float4*)(row + qo + k), b = *(const float4*)(row + kofs + k);
            qs[k] = a.x; qs[k + 1] = a.y; qs[k + 2] = a.z; qs[k + 3] = a.w;
            ks[k] = b.x; ks[k + 1] = b.y; ks[k + 2] = b.z; ks[k + 3] = b.w;
        }
        const float g = gb[(u64)t * 2 * nv + h], beta = gb[(u64)t * 2 * nv + nv + h];
        const float vv = row[vo];
        float kv = 0.0f;
#pragma unroll
        for (int k = 0; k < KP; k++) kv += st[k] * ks[k];
#pragma unroll
        for (int m = 1; m < P; m <<= 1) kv += __shfl_xor_sync(0xffffffffu, kv, m);
        const float delta = (vv - g * kv) * beta;
        float ov = 0.0f;
#pragma unroll
        for (int k = 0; k < KP; k++) {
            st[k] = g * st[k] + ks[k] * delta;
            ov += qs[k] * st[k];
        }
#pragma unroll
        for (int m = 1; m < P; m <<= 1) ov += __shfl_xor_sync(0xffffffffu, ov, m);
        if (p == 0) o[(u64)t * nv * dv + (u64)h * dv + dj] = ov;
    }
    float* wp = So + (u64)h * dk * dv + dj;
#pragma unroll
    for (int k = 0; k < KP; k++) wp[(u64)(p * KP + k) * dv] = st[k];
}

// Batched state-only GDN replay for partial settle across all dirty GDN layers in one launch.
// ptrs[4 * L + 0..3] = {cq, gb, S, So}. Grid (n_layers * nv, dv / 16), blockDim = 128 (P=8, KP=16).
extern "C" __global__ void q4_gdn_settle_p(const u64* __restrict__ ptrs, int n_layers, int n,
                                           int c_dim, int nv, int nk, int dk, int dv)
{ PDL_PRO();
    const int b = (int)blockIdx.x;
    const int L = b / nv, h = b - L * nv;
    if (L >= n_layers) return;
    const float* __restrict__ cq = (const float*)ptrs[4 * L + 0];
    const float* __restrict__ gb = (const float*)ptrs[4 * L + 1];
    const float* S = (const float*)ptrs[4 * L + 2];
    float* So = (float*)ptrs[4 * L + 3];
    constexpr int KP = 16;
    const int tid = threadIdx.x, l16 = tid & 15, p = tid >> 4;
    const int ko = h / (nv / nk), kd = nk * dk;
    const int dj = blockIdx.y * 16 + l16;
    __shared__ float ksh[2][4][16];
    const u64 kofs = (u64)kd + (u64)ko * dk + (u64)p * KP;
    const u64 vo = (u64)2 * kd + (u64)h * dv + dj;
    const float* sp = S + (u64)h * dk * dv + dj;
    float st[KP];
#pragma unroll
    for (int k = 0; k < KP; k++) st[k] = sp[(u64)(p * KP + k) * dv];
    for (int t = 0; t < n; t++) {
        const int b2 = t & 1;
        const float* row = cq + (u64)t * c_dim;
        float ks[KP];
#pragma unroll
        for (int k = 0; k < KP; k += 4) {
            const float4 b4 = *(const float4*)(row + kofs + k);
            ks[k] = b4.x; ks[k + 1] = b4.y; ks[k + 2] = b4.z; ks[k + 3] = b4.w;
        }
        const float g = gb[(u64)t * 2 * nv + h], beta = gb[(u64)t * 2 * nv + nv + h];
        const float vv = row[vo];
        float kv = 0.0f;
#pragma unroll
        for (int k = 0; k < KP; k++) kv += st[k] * ks[k];
        kv += __shfl_xor_sync(0xffffffffu, kv, 16);
        if ((p & 1) == 0) ksh[b2][p >> 1][l16] = kv;
        __syncthreads();
        kv = ksh[b2][0][l16] + ksh[b2][1][l16] + ksh[b2][2][l16] + ksh[b2][3][l16];
        const float delta = (vv - g * kv) * beta;
#pragma unroll
        for (int k = 0; k < KP; k++) st[k] = g * st[k] + ks[k] * delta;
    }
    float* wp = So + (u64)h * dk * dv + dj;
#pragma unroll
    for (int k = 0; k < KP; k++) wp[(u64)(p * KP + k) * dv] = st[k];
}

extern "C" __global__ void q4_gdn_out(const float* __restrict__ o, const float* __restrict__ z,
                                      const float* __restrict__ norm, void* __restrict__ ofh,
                                      int dv, double eps, int half)
{
    __shared__ acc64 red[256];
    const u64 b = blockIdx.x;
    const float* xr = o + b * dv;
    acc64 ss = D64(0.0);
#if GDN_COAL && !F64OPS
    if ((int)blockDim.x == 128 && dv == 128) {
        const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        const float zv = z[b * 128 + tid];
        const float nw = norm[tid];
        const float gate = 1.0f / (1.0f + expf(-zv));
        PDL_PRO();
        const float v = xr[tid];
        float s0 = v * v;
        for (int o = 16; o > 0; o >>= 1) s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        if (lane == 0) red[warp] = s0;
        __syncthreads();
        const float inv = rsqrtf(((float)red[0] + (float)red[1] + (float)red[2] + (float)red[3]) / 128.0f + (float)eps);
        stf(ofh, b * 128 + tid, ((v * inv) * nw) * gate, half);
        return;
    }
    if ((int)blockDim.x == 128) {
        PDL_PRO();
        const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        float s0 = 0.0f;
        for (int i = tid; i < dv; i += 128) { const float v = xr[i]; s0 = fmaf(v, v, s0); }
        for (int o = 16; o > 0; o >>= 1) s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        if (lane == 0) red[warp] = s0;
        __syncthreads();
        const float inv = rsqrtf(((float)red[0] + (float)red[1] + (float)red[2] + (float)red[3]) / (float)dv + (float)eps);
        for (int i = tid; i < dv; i += 128) {
            const float gate = 1.0f / (1.0f + expf(-z[b * dv + i]));
            stf(ofh, b * dv + i, (xr[i] * inv) * norm[i] * gate, half);
        }
        return;
    }
#endif
    PDL_PRO();
    for (int i = threadIdx.x; i < dv; i += blockDim.x) { const acc64 v = xr[i]; ss += v * v; }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const acc64 inv = D64(1.0) / SQRT64(red[0] / (acc64)dv + ((acc64)eps));
    for (int i = threadIdx.x; i < dv; i += blockDim.x) {
        const acc64 gate = D64(1.0) / (D64(1.0) + EXP64(-(acc64)z[b * dv + i]));
        stf(ofh, b * dv + i, (float)(((acc64)xr[i] * inv) * (acc64)norm[i] * gate), half);
    }
}
#endif

// Fast 1-warp-per-head GDN gated RMSNorm for dv == 128 (!F64OPS): grid (ceil(n_heads / 4), 1), 128 threads.
extern "C" __global__ void __launch_bounds__(128) q4_gdn_out4(const float* __restrict__ o, const float* __restrict__ z,
                                                              const float* __restrict__ norm, void* __restrict__ ofh,
                                                              int n_heads, double eps, int half)
{ PDL_PRO();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const u64 b = (u64)blockIdx.x * 4 + warp;
    if (b >= (u64)n_heads) return;
    const u64 base4 = b * 32 + lane;
    const float4 v = ((const float4*)o)[base4];
    const float4 zv = ((const float4*)z)[base4];
    const float4 nv = ((const float4*)norm)[lane];
    float s = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    const float inv = 1.0f / sqrtf(s * (1.0f / 128.0f) + (float)eps);
    const float o0 = (v.x * inv) * nv.x / (1.0f + expf(-zv.x));
    const float o1 = (v.y * inv) * nv.y / (1.0f + expf(-zv.y));
    const float o2 = (v.z * inv) * nv.z / (1.0f + expf(-zv.z));
    const float o3 = (v.w * inv) * nv.w / (1.0f + expf(-zv.w));
    if (half) {
        const u32 lo = (u32)f2h_sat(o0) | ((u32)f2h_sat(o1) << 16);
        const u32 hi = (u32)f2h_sat(o2) | ((u32)f2h_sat(o3) << 16);
        ((uint2*)ofh)[base4] = make_uint2(lo, hi);
    } else {
        ((float4*)ofh)[base4] = make_float4(o0, o1, o2, o3);
    }
}

// Fused prompt GDN conv+silu + q/k L2 norm for kk == 4, dk == 128, c_dim % 128 == 0 (!F64OPS).
// Grid (ceil(n * (c_dim / 128) / 4), 1), 128 threads (4 warps, 1 warp per 128-channel slice).
extern "C" __global__ void __launch_bounds__(128) q4_gdn_conv_prep4(
    const float* __restrict__ qkv, const float* __restrict__ ring, const float* __restrict__ taps,
    float* __restrict__ cq, int n, int c_dim, int nk)
{ PDL_PRO();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nblk = c_dim >> 7;
    const u64 b = (u64)blockIdx.x * 4 + warp;
    if (b >= (u64)n * nblk) return;
    const int t = (int)(b / nblk), blk = (int)(b - (u64)t * nblk);
    const int c4 = blk * 32 + lane;
    const int c0 = c4 * 4;
    const float4 t0 = ((const float4*)taps)[c0];
    const float4 t1 = ((const float4*)taps)[c0 + 1];
    const float4 t2 = ((const float4*)taps)[c0 + 2];
    const float4 t3 = ((const float4*)taps)[c0 + 3];
    const u64 c4_stride = (u64)(c_dim >> 2);
    const float4* q4 = (const float4*)qkv;
    const float4* r4 = (const float4*)ring;
    const float4 x3 = q4[(u64)t * c4_stride + c4];
    const float4 x2 = (t >= 1) ? q4[(u64)(t - 1) * c4_stride + c4] : r4[(u64)(2 + t) * c4_stride + c4];
    const float4 x1 = (t >= 2) ? q4[(u64)(t - 2) * c4_stride + c4] : r4[(u64)(1 + t) * c4_stride + c4];
    const float4 x0 = (t >= 3) ? q4[(u64)(t - 3) * c4_stride + c4] : r4[(u64)(t) * c4_stride + c4];
    float a0 = x3.x * t0.w + x2.x * t0.z + x1.x * t0.y + x0.x * t0.x;
    float a1 = x3.y * t1.w + x2.y * t1.z + x1.y * t1.y + x0.y * t1.x;
    float a2 = x3.z * t2.w + x2.z * t2.z + x1.z * t2.y + x0.z * t2.x;
    float a3 = x3.w * t3.w + x2.w * t3.z + x1.w * t3.y + x0.w * t3.x;
    float v0 = a0 / (1.0f + expf(-a0));
    float v1 = a1 / (1.0f + expf(-a1));
    float v2 = a2 / (1.0f + expf(-a2));
    float v3 = a3 / (1.0f + expf(-a3));
    if (blk < 2 * nk) {
        float s = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        const float nrm = sqrtf(s + 1e-6f);
        const float inv = 1.0f / (blk < nk ? nrm * 11.3137085f : nrm);
        v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
    }
    ((float4*)cq)[(u64)t * c4_stride + c4] = make_float4(v0, v1, v2, v3);
}

// ---------------------------------------------------------------- QSA

// The position a rotary frequency `i` turns by at sequence position `pos`. A prompt with images carries a table of
// interleaved MRoPE positions (Qwen3-VL `apply_interleaved_mrope`): `mpos[0]` positions are covered, position p's
// (t, h, w) at `mpos[1 + 3p ..]`; frequency i reads h at 1, 4, ... below 3*sec_h, w at 2, 5, ... below 3*sec_w,
// t elsewhere (`msec` = sec_h | sec_w << 8). Without a table, and past its end, the position is `pos` itself.
__device__ __forceinline__ int q4_mrope_pos(const int* __restrict__ mpos, int msec, int pos, int i)
{
    if (mpos == nullptr || pos < 0 || pos >= mpos[0]) return pos;
    const int sh = msec & 255, sw = (msec >> 8) & 255;
    const int axis = (i % 3 == 1 && i < 3 * sh) ? 1 : ((i % 3 == 2 && i < 3 * sw) ? 2 : 0);
    return mpos[1 + 3 * pos + axis];
}

#if Q4_V100
// Head-wise zero-centred RMS norm, then rotary, a block per (item, head).
// The value is the mean of `nsum` consecutive source rows (1 = the row
// itself; the indexer's block keys average `compress_ratio` raw keys):
//   v[d] = sum_j src[(item * nsum + j) * sstride + head * shead + d] / nsum
//   v[d] *= rsqrt(mean(v^2) + eps) * (1 + w[d]);  rotate the first `rot` dims at
//   position pos0 + item * pstep;
//   dst[item * dstride + (head / dgroup) * dgstride + (head % dgroup) * dhead + d] = v[d].
extern "C" __global__ void q4_norm_rope(const float* __restrict__ src, float* __restrict__ dst,
                                        const float* __restrict__ w, const float* __restrict__ invf,
                                        int heads, int hd, u64 sstride, u64 shead, u64 dstride, u64 dhead,
                                        int dgroup, u64 dgstride, int rot, int nfreq, int pos0, int pstep,
                                        int nsum, double eps, const int* __restrict__ mpos, int msec)
{ PDL_PRO();
    __shared__ float sv[256];
    __shared__ acc64 red[256];
    const u64 item = blockIdx.x / heads;
    const int head = (int)(blockIdx.x - item * heads);
    const int d = threadIdx.x;
    float v = 0.0f;
    if (d < hd) {
        for (int j = 0; j < nsum; j++) v += src[(item * nsum + j) * sstride + (u64)head * shead + d] / (float)nsum;
    }
#if !F64OPS
    if ((int)blockDim.x == 128 || (int)blockDim.x == 256) {
        const int warp = d >> 5, lane = d & 31, nw = (int)blockDim.x >> 5;
        float ss = v * v;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < nw; w++) tot += (float)red[w];
        const float inv = rsqrtf(tot / (float)hd + (float)eps);
        if (d < hd) sv[d] = v * (inv * (1.0f + w[d]));
        __syncthreads();
    } else
#endif
    {
        red[d] = (acc64)v * (acc64)v;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (d < s) red[d] += red[d + s];
            __syncthreads();
        }
        const float inv = (float)(D64(1.0) / SQRT64(red[0] / (acc64)hd + ((acc64)eps)));
        if (d < hd) sv[d] = v * (inv * (1.0f + w[d]));
        __syncthreads();
    }
    if (d >= hd) return;
    int rd = rot < hd ? rot : hd;
    if (rd > 2 * nfreq) rd = 2 * nfreq;
    const int hf = rd >> 1;
    float out = sv[d];
    if (d < rd) {
        const int i = d < hf ? d : d - hf;
        const float ang = (float)q4_mrope_pos(mpos, msec, pos0 + (int)item * pstep, i) * invf[i];
        const float a = cosf(ang), b = sinf(ang);
        out = d < hf ? sv[d] * a - sv[d + hf] * b : sv[d] * a + sv[d - hf] * b;
    }
    dst[item * dstride + (u64)(head / dgroup) * dgstride + (u64)(head % dgroup) * dhead + d] = out;
}
#else
// Head-wise zero-centred RMS norm, then rotary, a block per (item, head).
// The value is the mean of `nsum` consecutive source rows (1 = the row
// itself; the indexer's block keys average `compress_ratio` raw keys):
//   v[d] = sum_j src[(item * nsum + j) * sstride + head * shead + d] / nsum
//   v[d] *= rsqrt(mean(v^2) + eps) * (1 + w[d]);  rotate the first `rot` dims at
//   position pos0 + item * pstep;
//   dst[item * dstride + (head / dgroup) * dgstride + (head % dgroup) * dhead + d] = v[d].
extern "C" __global__ void q4_norm_rope(const float* __restrict__ src, float* __restrict__ dst,
                                        const float* __restrict__ w, const float* __restrict__ invf,
                                        int heads, int hd, u64 sstride, u64 shead, u64 dstride, u64 dhead,
                                        int dgroup, u64 dgstride, int rot, int nfreq, int pos0, int pstep,
                                        int nsum, double eps, const int* __restrict__ mpos, int msec)
{ PDL_PRO();
    __shared__ float sv[256];
    __shared__ acc64 red[256];
    const u64 item = blockIdx.x / heads;
    const int head = (int)(blockIdx.x - item * heads);
    const int d = threadIdx.x;
    float v = 0.0f;
    if (d < hd) {
        for (int j = 0; j < nsum; j++) v += src[(item * nsum + j) * sstride + (u64)head * shead + d] / (float)nsum;
    }
    red[d] = (acc64)v * (acc64)v;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (d < s) red[d] += red[d + s];
        __syncthreads();
    }
    const float inv = (float)(D64(1.0) / SQRT64(red[0] / (acc64)hd + ((acc64)eps)));
    if (d < hd) sv[d] = v * (inv * (1.0f + w[d]));
    __syncthreads();
    if (d >= hd) return;
    int rd = rot < hd ? rot : hd;
    if (rd > 2 * nfreq) rd = 2 * nfreq;
    const int hf = rd >> 1;
    float out = sv[d];
    if (d < rd) {
        const int i = d < hf ? d : d - hf;
        const float ang = (float)q4_mrope_pos(mpos, msec, pos0 + (int)item * pstep, i) * invf[i];
        const float a = cosf(ang), b = sinf(ang);
        out = d < hf ? sv[d] * a - sv[d + hf] * b : sv[d] * a + sv[d - hf] * b;
    }
    dst[item * dstride + (u64)(head / dgroup) * dgstride + (u64)(head % dgroup) * dhead + d] = out;
}
#endif

__device__ __forceinline__ void rms_zero_head_sv(float v, int hd, const float* __restrict__ w, float* sv, acc64* red, double eps)
{
    const int d = threadIdx.x;
#if !F64OPS
    if ((int)blockDim.x == 128 || (int)blockDim.x == 256) {
        const int warp = d >> 5, lane = d & 31, nw = (int)blockDim.x >> 5;
        float ss = v * v;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int ww = 0; ww < nw; ww++) tot += (float)red[ww];
        const float inv = rsqrtf(tot / (float)hd + (float)eps);
        if (d < hd) sv[d] = v * (inv * (1.0f + w[d]));
        __syncthreads();
    } else
#endif
    {
        red[d] = (acc64)v * (acc64)v;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (d < s) red[d] += red[d + s];
            __syncthreads();
        }
        const float inv = (float)(D64(1.0) / SQRT64(red[0] / (acc64)hd + ((acc64)eps)));
        if (d < hd) sv[d] = v * (inv * (1.0f + w[d]));
        __syncthreads();
    }
}

__device__ __forceinline__ float norm_rope_elem(float v, int hd, const float* __restrict__ w, const float* __restrict__ invf,
                                              int rot, int nfreq, int pos, float* sv, acc64* red, double eps,
                                              const int* __restrict__ mpos, int msec)
{
    const int d = threadIdx.x;
    rms_zero_head_sv(v, hd, w, sv, red, eps);
    if (d >= hd) return 0.0f;
    int rd = rot < hd ? rot : hd;
    if (rd > 2 * nfreq) rd = 2 * nfreq;
    const int hf = rd >> 1;
    float out = sv[d];
    if (d < rd) {
        const int i = d < hf ? d : d - hf;
        const float ang = (float)q4_mrope_pos(mpos, msec, pos, i) * invf[i];
        const float a = cosf(ang), b = sinf(ang);
        out = d < hf ? sv[d] * a - sv[d + hf] * b : sv[d] * a + sv[d - hf] * b;
    }
    return out;
}

extern "C" __global__ void q4_qsa_scatter_g(const float* __restrict__ v_src, const float* __restrict__ ik_src,
                                            float* __restrict__ vals, float* __restrict__ ikraw,
                                            const int* __restrict__ pos_p, int n, int kv, int idim)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 nv = (u64)n * kv, ni = (u64)n * idim;
    if (i >= nv + ni) return;
    const int pos0 = pos_p[0];
    if (i < nv) vals[(u64)pos0 * kv + i] = v_src[i];
    else ikraw[(u64)pos0 * idim + (i - nv)] = ik_src[i - nv];
}

extern "C" __global__ void q4_norm_rope_g(const float* __restrict__ src, float* __restrict__ dst,
                                          const float* __restrict__ w, const float* __restrict__ invf,
                                          int heads, int hd, u64 sstride, u64 shead, u64 dstride, u64 dhead,
                                          int dgroup, u64 dgstride, int rot, int nfreq, const int* __restrict__ pos_p,
                                          u64 dst_pos_stride, int pstep, int nsum, double eps,
                                          const int* __restrict__ mpos, int msec)
{ PDL_PRO();
    __shared__ float sv[256];
    __shared__ acc64 red[256];
    const int pos0 = pos_p[0];
    const u64 item = blockIdx.x / heads;
    const int head = (int)(blockIdx.x - item * heads);
    const int d = threadIdx.x;
    float v = 0.0f;
    if (d < hd) {
        for (int j = 0; j < nsum; j++) v += src[(item * nsum + j) * sstride + (u64)head * shead + d] / (float)nsum;
    }
    const float out = norm_rope_elem(v, hd, w, invf, rot, nfreq, pos0 + (int)item * pstep, sv, red, eps, mpos, msec);
    if (d < hd) {
        dst[(u64)pos0 * dst_pos_stride + item * dstride + (u64)(head / dgroup) * dgstride + (u64)(head % dgroup) * dhead + d] = out;
    }
}

extern "C" __global__ void q4_qsa_bkey_g(const float* __restrict__ ikraw, float* __restrict__ bkey,
                                         const float* __restrict__ w, const float* __restrict__ invf,
                                         int idim, int rot, int nfreq, const int* __restrict__ pos_p,
                                         int n, int cr, double eps, const int* __restrict__ mpos, int msec)
{ PDL_PRO();
    __shared__ float sv[256];
    __shared__ acc64 red[256];
    const int pos0 = pos_p[0], b0 = pos0 / cr, b1 = (pos0 + n) / cr;
    if ((int)blockIdx.x >= b1 - b0) return;
    const int blk = b0 + (int)blockIdx.x, d = threadIdx.x;
    float v = 0.0f;
    if (d < idim) {
        for (int j = 0; j < cr; j++) v += ikraw[((u64)blk * cr + j) * idim + d] / (float)cr;
    }
    const float out = norm_rope_elem(v, idim, w, invf, rot, nfreq, blk * cr, sv, red, eps, mpos, msec);
    if (d < idim) bkey[(u64)blk * idim + d] = out;
}

// Indexer block scores: sc[t][b] = sum_h max(DS[t][h][b], 0) * inv.
extern "C" __global__ void q4_idx_reduce(const float* __restrict__ ds, float* __restrict__ sc,
                                         int nb, int ih, int nact, float inv)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)nact * nb) return;
    const u64 t = i / nb, b = i - t * nb;
    float s = 0.0f;
    for (int h = 0; h < ih; h++) s += fmaxf(ds[(t * ih + h) * nb + b], 0.0f);
    sc[i] = s * inv;
}

#if Q4_V100
// The `keep` best blocks of every token (a block per token), ties to the
// lower index: bits of maskb[row][b / 32]. Token row r sits at position
// p0 + r and sees the blocks b < (p0 + r + 1) / cr. Scores are >= 0, so
// their bit patterns order as the values do: the threshold is found by
// bisection over the 32 bits. A thread owns `per` blocks (a multiple of 32).
extern "C" __global__ void q4_idx_topk(const float* __restrict__ sc, u32* __restrict__ maskb,
                                       int nb, int mwords, int keep, int p0, int cr, int per)
{ PDL_PRO();
    __shared__ int total;
    __shared__ int eqc[256];
    const int r = blockIdx.x;
    int complete = (p0 + r + 1) / cr;
    if (complete > nb) complete = nb;
    const u32* row = (const u32*)(sc + (u64)r * nb);
    const int b0 = threadIdx.x * per;
    int b1 = b0 + per;
    if (b1 > complete) b1 = complete;
    u32 T = 0;
#if TOPK_RADIX
    // the keep-th largest key by four 8-bit digits (a histogram and a scan each) instead of 32 one-bit passes of
    // three barriers: the same threshold, so the same mask
    {
        __shared__ int hist[256];
        __shared__ int dig, above, all;
        u32 prefix = 0, pmask = 0;
        int need = keep;
        for (int pass = 0; pass < 4; pass++) {
            const int sh = 24 - 8 * pass;
            for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
            __syncthreads();
            for (int b = (int)threadIdx.x; b < complete; b += (int)blockDim.x) {
                const u32 v = row[b];
                if ((v & pmask) == prefix) atomicAdd(&hist[(v >> sh) & 255u], 1);
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                // lane l holds digits 255 - 8l .. 248 - 8l (from the top)
                const int l = threadIdx.x;
                int loc[8], ls = 0;
#pragma unroll
                for (int k = 0; k < 8; k++) { loc[k] = hist[255 - 8 * l - k]; ls += loc[k]; }
                int inc = ls;
                for (int o = 1; o < 32; o <<= 1) {
                    const int u = __shfl_up_sync(0xffffffffu, inc, o);
                    if (l >= o) inc += u;
                }
                const int exc = inc - ls;
                const int tot = __shfl_sync(0xffffffffu, inc, 31);
                if (l == 0) all = tot;
                if (exc < need && inc >= need) {
                    int run = exc;
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        if (run + loc[k] >= need) { dig = 255 - 8 * l - k; above = run; break; }
                        run += loc[k];
                    }
                }
            }
            __syncthreads();
            if (all < need) break;   // fewer keys than wanted: the threshold stays where it is (all are kept)
            prefix |= (u32)dig << sh;
            pmask |= 255u << sh;
            need -= above;
            __syncthreads();
        }
        T = (all < need && pmask == 0) ? 0u : prefix;
    }
#else
    for (int bit = 31; bit >= 0; bit--) {
        const u32 cand = T | (1u << bit);
        if (threadIdx.x == 0) total = 0;
        __syncthreads();
        int c = 0;
        for (int b = b0; b < b1; b++) c += row[b] >= cand;
        if (c) atomicAdd(&total, c);
        __syncthreads();
        if (total >= keep) T = cand;
        __syncthreads();
    }
#endif
    if (threadIdx.x == 0) total = 0;
    __syncthreads();
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; b++) { gt += row[b] > T; eq += row[b] == T; }
    eqc[threadIdx.x] = eq;
    if (gt) atomicAdd(&total, gt);
    __syncthreads();
    const int need_eq = keep - total;
    int rank = 0;
    for (int i = 0; i < (int)threadIdx.x; i++) rank += eqc[i];
    for (int wi = 0; wi < per / 32; wi++) {
        const int wb = b0 + wi * 32;
        if (wb / 32 >= mwords) break;
        u32 m = 0;
        for (int k = 0; k < 32; k++) {
            const int b = wb + k;
            if (b >= b1) break;
            const u32 v = row[b];
            if (v > T) m |= 1u << k;
            else if (v == T) { if (rank < need_eq) m |= 1u << k; rank++; }
        }
        maskb[(u64)r * mwords + wb / 32] = m;
    }
}
#else
// The `keep` best blocks of every token (a block per token), ties to the
// lower index: bits of maskb[row][b / 32]. Token row r sits at position
// p0 + r and sees the blocks b < (p0 + r + 1) / cr. Scores are >= 0, so
// their bit patterns order as the values do: the threshold is found by
// bisection over the 32 bits. A thread owns `per` blocks (a multiple of 32).
extern "C" __global__ void q4_idx_topk(const float* __restrict__ sc, u32* __restrict__ maskb,
                                       int nb, int mwords, int keep, int p0, int cr, int per)
{ PDL_PRO();
    __shared__ int total;
    __shared__ int eqc[256];
    const int r = blockIdx.x;
    int complete = (p0 + r + 1) / cr;
    if (complete > nb) complete = nb;
    const u32* row = (const u32*)(sc + (u64)r * nb);
    const int b0 = threadIdx.x * per;
    int b1 = b0 + per;
    if (b1 > complete) b1 = complete;
    u32 T = 0;
#if TOPK_RADIX
    // the keep-th largest key by four 8-bit digits (a histogram and a scan each) instead of 32 one-bit passes of
    // three barriers: the same threshold, so the same mask
    {
        __shared__ int hist[256];
        __shared__ int dig, above, all;
        u32 prefix = 0, pmask = 0;
        int need = keep;
        for (int pass = 0; pass < 4; pass++) {
            const int sh = 24 - 8 * pass;
            for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
            __syncthreads();
            for (int b = b0; b < b1; b++) {
                const u32 v = row[b];
                if ((v & pmask) == prefix) atomicAdd(&hist[(v >> sh) & 255u], 1);
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                // lane l holds digits 255 - 8l .. 248 - 8l (from the top)
                const int l = threadIdx.x;
                int loc[8], ls = 0;
#pragma unroll
                for (int k = 0; k < 8; k++) { loc[k] = hist[255 - 8 * l - k]; ls += loc[k]; }
                int inc = ls;
                for (int o = 1; o < 32; o <<= 1) {
                    const int u = __shfl_up_sync(0xffffffffu, inc, o);
                    if (l >= o) inc += u;
                }
                const int exc = inc - ls;
                const int tot = __shfl_sync(0xffffffffu, inc, 31);
                if (l == 0) all = tot;
                if (exc < need && inc >= need) {
                    int run = exc;
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        if (run + loc[k] >= need) { dig = 255 - 8 * l - k; above = run; break; }
                        run += loc[k];
                    }
                }
            }
            __syncthreads();
            if (all < need) break;   // fewer keys than wanted: the threshold stays where it is (all are kept)
            prefix |= (u32)dig << sh;
            pmask |= 255u << sh;
            need -= above;
            __syncthreads();
        }
        T = (all < need && pmask == 0) ? 0u : prefix;
    }
#else
    for (int bit = 31; bit >= 0; bit--) {
        const u32 cand = T | (1u << bit);
        if (threadIdx.x == 0) total = 0;
        __syncthreads();
        int c = 0;
        for (int b = b0; b < b1; b++) c += row[b] >= cand;
        if (c) atomicAdd(&total, c);
        __syncthreads();
        if (total >= keep) T = cand;
        __syncthreads();
    }
#endif
    if (threadIdx.x == 0) total = 0;
    __syncthreads();
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; b++) { gt += row[b] > T; eq += row[b] == T; }
    eqc[threadIdx.x] = eq;
    if (gt) atomicAdd(&total, gt);
    __syncthreads();
    const int need_eq = keep - total;
    int rank = 0;
    for (int i = 0; i < (int)threadIdx.x; i++) rank += eqc[i];
    for (int wi = 0; wi < per / 32; wi++) {
        const int wb = b0 + wi * 32;
        if (wb / 32 >= mwords) break;
        u32 m = 0;
        for (int k = 0; k < 32; k++) {
            const int b = wb + k;
            if (b >= b1) break;
            const u32 v = row[b];
            if (v > T) m |= 1u << k;
            else if (v == T) { if (rank < need_eq) m |= 1u << k; rank++; }
        }
        maskb[(u64)r * mwords + wb / 32] = m;
    }
}
#endif

// Softmax down every column of S [L] x [cols] in place, a block per column.
// Column c belongs to the token at position ppos0 + c / hpt, which sees
// j < npos: all of them while the indexer is idle (complete <= keep), else
// the kept blocks plus the tail past the last complete block.
extern "C" __global__ void q4_qsa_softmax(float* __restrict__ S, const u32* __restrict__ maskb,
                                          int L, int hpt, int ppos0, int mask_p0, int mwords, int keep, int cr)
{ PDL_PRO();
    __shared__ float red[256];
    float* col = S + (u64)blockIdx.x * L;
    const int p = ppos0 + blockIdx.x / hpt;
    const int npos = p + 1;
    const int complete = npos / cr;
    const bool idx = complete > keep;
    const u32* mrow = idx ? maskb + (u64)(p - mask_p0) * mwords : (const u32*)0;
    const int tail = complete * cr;
    float mx = -__int_as_float(0x7f800000);
    for (int j = threadIdx.x; j < npos; j += blockDim.x) {
        bool vis = true;
        if (idx && j < tail) { const int b = j / cr; vis = (mrow[b >> 5] >> (b & 31)) & 1u; }
        if (vis) mx = fmaxf(mx, col[j]);
    }
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float z = 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        bool vis = j < npos;
        if (vis && idx && j < tail) { const int b = j / cr; vis = (mrow[b >> 5] >> (b & 31)) & 1u; }
        const float e = vis ? expf(col[j] - mx) : 0.0f;
        col[j] = e;
        z += e;
    }
    red[threadIdx.x] = z;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float zi = 1.0f / fmaxf(red[0], 1.17549435e-38f);
    for (int j = threadIdx.x; j < L; j += blockDim.x) col[j] *= zi;
}

// ---------------------------------------------------------------- the attention over the keys a query sees
//
// Past the indexer's budget a query sees `keep` complete blocks of `cr` keys (its mask row) and its own unfinished
// block, about 2 000 keys, whatever the context holds. The dense pass above scores every key and masks: at 100 000
// tokens of context fifty times the work. These four kernels take the visible keys alone: their list, the scores
// against them, the softmax, the values.

#if Q4_V100
// list[row][0 .. cnt[row]): the key positions the query at `p_first + row` sees, in order: the keys of each kept
// complete block (bit b of its mask row), then its unfinished block up to itself. `LMAX` slots a row. A block a
// row: every thread counts the bits of its run of mask words, a prefix sum places the runs, every thread writes
// its own (one thread alone walked 800 words and wrote 2 000 entries a row: half a millisecond a layer in a
// decode window).
extern "C" __global__ void __launch_bounds__(256) q4_qsa_vis(const u32* __restrict__ maskb, int* __restrict__ list, int* __restrict__ cnt,
                                                             int n_rows, int p_first, int mwords, int cr, int LMAX)
{ PDL_PRO();
    __shared__ int wsum[8];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (row >= n_rows) return;
    const int npos = p_first + row + 1;
    const int complete = npos / cr, tail = complete * cr;
    const u32* mrow = maskb + (u64)row * mwords;
    int* out = list + (u64)row * LMAX;
    const int words = min((complete + 31) >> 5, mwords);
    const int wpt = (words + (int)blockDim.x - 1) / (int)blockDim.x;
    const int w0 = min(words, tid * wpt), w1 = min(words, w0 + wpt);
    int c = 0;
    for (int w = w0; w < w1; w++) {
        u32 bits = mrow[w];
        const int left = complete - (w << 5);
        if (left < 32) bits &= (1u << left) - 1u;
        c += __popc(bits);
    }
    int wv = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, wv, o);
        if (lane >= o) wv += n;
    }
    if (lane == 31) wsum[warp] = wv;
    __syncthreads();
    if (warp == 0 && lane < 8) {
        int ws = wsum[lane];
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int n = __shfl_up_sync(0xffu, ws, o);
            if (lane >= o) ws += n;
        }
        wsum[lane] = ws;
    }
    __syncthreads();
    int o = ((warp > 0 ? wsum[warp - 1] : 0) + (wv - c)) * cr;
    for (int w = w0; w < w1; w++) {
        u32 bits = mrow[w];
        const int left = complete - (w << 5);
        if (left < 32) bits &= (1u << left) - 1u;
        while (bits) {
            const int b = (w << 5) + (__ffs((int)bits) - 1);
            bits &= bits - 1u;
            for (int j = 0; j < cr; j++, o++)
                if (o < LMAX) out[o] = b * cr + j;
        }
    }
    if (tid == 0) {
        int o2 = wsum[7] * cr;
        for (int j = tail; j < npos; j++, o2++)
            if (o2 < LMAX) out[o2] = j;
        cnt[row] = min(LMAX, o2);
    }
}
#else
// list[row][0 .. cnt[row]): the key positions the query at `p_first + row` sees, in order: the keys of each kept
// complete block (bit b of its mask row), then its unfinished block up to itself. `LMAX` slots a row. A block a
// row: every thread counts the bits of its run of mask words, a prefix sum places the runs, every thread writes
// its own (one thread alone walked 800 words and wrote 2 000 entries a row: half a millisecond a layer in a
// decode window).
extern "C" __global__ void __launch_bounds__(256) q4_qsa_vis(const u32* __restrict__ maskb, int* __restrict__ list, int* __restrict__ cnt,
                                                             int n_rows, int p_first, int mwords, int cr, int LMAX)
{ PDL_PRO();
    __shared__ int pre[257];
    const int row = blockIdx.x, tid = threadIdx.x;
    if (row >= n_rows) return;
    const int npos = p_first + row + 1;
    const int complete = npos / cr, tail = complete * cr;
    const u32* mrow = maskb + (u64)row * mwords;
    int* out = list + (u64)row * LMAX;
    const int words = min((complete + 31) >> 5, mwords);
    const int wpt = (words + (int)blockDim.x - 1) / (int)blockDim.x;
    const int w0 = min(words, tid * wpt), w1 = min(words, w0 + wpt);
    int c = 0;
    for (int w = w0; w < w1; w++) {
        u32 bits = mrow[w];
        const int left = complete - (w << 5);
        if (left < 32) bits &= (1u << left) - 1u;
        c += __popc(bits);
    }
    pre[tid + 1] = c;
    if (tid == 0) pre[0] = 0;
    __syncthreads();
    if (tid == 0)
        for (int i = 1; i <= (int)blockDim.x; i++) pre[i] += pre[i - 1];
    __syncthreads();
    int o = pre[tid] * cr;
    for (int w = w0; w < w1; w++) {
        u32 bits = mrow[w];
        const int left = complete - (w << 5);
        if (left < 32) bits &= (1u << left) - 1u;
        while (bits) {
            const int b = (w << 5) + (__ffs((int)bits) - 1);
            bits &= bits - 1u;
            for (int j = 0; j < cr; j++, o++)
                if (o < LMAX) out[o] = b * cr + j;
        }
    }
    if (tid == 0) {
        int o2 = pre[blockDim.x] * cr;
        for (int j = tail; j < npos; j++, o2++)
            if (o2 < LMAX) out[o2] = j;
        cnt[row] = min(LMAX, o2);
    }
}
#endif

#define QSP_G 32
#if Q4_V100
// S[t][g][i] = scale * q[t][g] . key[list[t][i]]: a block a query (of one key head) and a slice of `kper` of its
// keys (grid y), a thread a key, the query's `groups` heads in shared memory (`groups * hd` floats of dynamic
// shared memory). groups <= 32. A prompt chunk takes one slice a query (a thread walks several keys); a decode
// window has few queries and takes 256 keys a slice, so the card has blocks to run side by side.
extern "C" __global__ void __launch_bounds__(256) q4_qsa_sp_score(const float* __restrict__ qq, const float* __restrict__ keys,
                                                                  const int* __restrict__ list, const int* __restrict__ cnt,
                                                                  float* __restrict__ S, int groups, int hd, int kv, int koff,
                                                                  int LMAX, float scale, int kper)
{ PDL_PRO();
    extern __shared__ float qs[];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int i_lo = blockIdx.y * kper;
    const int n = min(cnt[t], i_lo + kper);
    if (i_lo >= n) return;
    const float* q = qq + (u64)t * groups * hd;
    for (int i = tid; i < groups * hd; i += blockDim.x) qs[i] = q[i];
    __syncthreads();
    const int* lt = list + (u64)t * LMAX;
    float* St = S + (u64)t * groups * LMAX;
    const bool vec4 = ((hd | kv | koff) & 3) == 0;
    for (int i = i_lo + tid; i < n; i += blockDim.x) {
        const float* kp = keys + (u64)lt[i] * kv + koff;
        float acc[QSP_G];
        #pragma unroll
        for (int g = 0; g < QSP_G; g++) acc[g] = 0.0f;
        if (vec4) {
            const float4* kp4 = (const float4*)kp;
            const int hd4 = hd >> 2;
            for (int d4 = 0; d4 < hd4; d4++) {
                const float4 kv4 = kp4[d4];
                const int d = d4 << 2;
                #pragma unroll
                for (int g = 0; g < QSP_G; g++) {
                    if (g < groups) {
                        const float4 qv4 = *(const float4*)(qs + g * hd + d);
                        acc[g] = fmaf(qv4.x, kv4.x, fmaf(qv4.y, kv4.y, fmaf(qv4.z, kv4.z, fmaf(qv4.w, kv4.w, acc[g]))));
                    }
                }
            }
        } else {
            for (int d = 0; d < hd; d++) {
                const float kd = kp[d];
                #pragma unroll
                for (int g = 0; g < QSP_G; g++)
                    if (g < groups) acc[g] = fmaf(qs[g * hd + d], kd, acc[g]);
            }
        }
        #pragma unroll
        for (int g = 0; g < QSP_G; g++)
            if (g < groups) St[(u64)g * LMAX + i] = acc[g] * scale;
    }
}
#else
// S[t][g][i] = scale * q[t][g] . key[list[t][i]]: a block a query (of one key head) and a slice of `kper` of its
// keys (grid y), a thread a key, the query's `groups` heads in shared memory (`groups * hd` floats of dynamic
// shared memory). groups <= 32. A prompt chunk takes one slice a query (a thread walks several keys); a decode
// window has few queries and takes 256 keys a slice, so the card has blocks to run side by side.
extern "C" __global__ void __launch_bounds__(256) q4_qsa_sp_score(const float* __restrict__ qq, const float* __restrict__ keys,
                                                                  const int* __restrict__ list, const int* __restrict__ cnt,
                                                                  float* __restrict__ S, int groups, int hd, int kv, int koff,
                                                                  int LMAX, float scale, int kper)
{ PDL_PRO();
    extern __shared__ float qs[];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int i_lo = blockIdx.y * kper;
    const int n = min(cnt[t], i_lo + kper);
    if (i_lo >= n) return;
    const float* q = qq + (u64)t * groups * hd;
    for (int i = tid; i < groups * hd; i += blockDim.x) qs[i] = q[i];
    __syncthreads();
    const int* lt = list + (u64)t * LMAX;
    float* St = S + (u64)t * groups * LMAX;
    for (int i = i_lo + tid; i < n; i += blockDim.x) {
        const float* kp = keys + (u64)lt[i] * kv + koff;
        float acc[QSP_G];
        #pragma unroll
        for (int g = 0; g < QSP_G; g++) acc[g] = 0.0f;
        for (int d = 0; d < hd; d++) {
            const float kd = kp[d];
            #pragma unroll
            for (int g = 0; g < QSP_G; g++)
                if (g < groups) acc[g] = fmaf(qs[g * hd + d], kd, acc[g]);
        }
        #pragma unroll
        for (int g = 0; g < QSP_G; g++)
            if (g < groups) St[(u64)g * LMAX + i] = acc[g] * scale;
    }
}
#endif

// the softmax of a query head's scores over its visible keys, in place: a block a (query, head)
extern "C" __global__ void q4_qsa_sp_soft(float* __restrict__ S, const int* __restrict__ cnt, int groups, int LMAX)
{ PDL_PRO();
    __shared__ float red[256];
    float* col = S + (u64)blockIdx.x * LMAX;
    const int n = cnt[blockIdx.x / groups];
    float mx = -__int_as_float(0x7f800000);
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, col[j]);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float z = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float e = expf(col[j] - mx);
        col[j] = e;
        z += e;
    }
    red[threadIdx.x] = z;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float zi = 1.0f / fmaxf(red[0], 1.17549435e-38f);
    for (int j = threadIdx.x; j < n; j += blockDim.x) col[j] *= zi;
}

// O[t][g][d] = sum over the visible keys of S[t][g][i] * val[list[t][i]][d]: a block a query and a slice of `gper`
// of its heads (grid y), a thread a value dimension (hd <= 256 = the block), the weights of 64 keys at a time in
// shared memory (`gper * 64` floats). A prompt chunk takes every head in one block (the values are read once a
// query); a decode window takes four heads a block.
extern "C" __global__ void __launch_bounds__(256) q4_qsa_sp_vals(const float* __restrict__ S, const float* __restrict__ vals,
                                                                 const int* __restrict__ list, const int* __restrict__ cnt,
                                                                 float* __restrict__ O, int groups, int hd, int kv, int koff, int LMAX,
                                                                 int gper)
{ PDL_PRO();
    extern __shared__ float ws[];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int g0 = blockIdx.y * gper;
    const int gn = min(gper, groups - g0);
    if (gn <= 0) return;
    const int n = cnt[t];
    const int* lt = list + (u64)t * LMAX;
    const float* St = S + ((u64)t * groups + g0) * LMAX;
    float acc[QSP_G];
    #pragma unroll
    for (int g = 0; g < QSP_G; g++) acc[g] = 0.0f;
    for (int i0 = 0; i0 < n; i0 += 64) {
        for (int x = tid; x < gn * 64; x += blockDim.x) {
            const int g = x >> 6, ii = i0 + (x & 63);
            ws[x] = ii < n ? St[(u64)g * LMAX + ii] : 0.0f;
        }
        __syncthreads();
        if (tid < hd) {
            const int m = min(64, n - i0);
            for (int ii = 0; ii < m; ii++) {
                const float v = vals[(u64)lt[i0 + ii] * kv + koff + tid];
                #pragma unroll
                for (int g = 0; g < QSP_G; g++)
                    if (g < gn) acc[g] = fmaf(ws[(g << 6) + ii], v, acc[g]);
            }
        }
        __syncthreads();
    }
    if (tid < hd) {
        float* o = O + ((u64)t * groups + g0) * hd;
        #pragma unroll
        for (int g = 0; g < QSP_G; g++)
            if (g < gn) o[(u64)g * hd + tid] = acc[g];
    }
}

// The values of a decode window: few queries, so the keys are cut in slices too. P[t][ks][g][d] = the sum over
// slice ks (`kper` keys, at most 256) of S[t][g][i] * val[list[t][i]][d]: grid x a query, grid y = ks * GS + gs
// with gs a slice of `gper` heads (GS of them); a thread a value dimension reads a slice's 256 values, not 2 000
// one after another. `q4_qsa_sp_vsum` adds the slices in order (no atomics: the sum is the same every run).
extern "C" __global__ void __launch_bounds__(256) q4_qsa_sp_valp(const float* __restrict__ S, const float* __restrict__ vals,
                                                                 const int* __restrict__ list, const int* __restrict__ cnt,
                                                                 float* __restrict__ P, int groups, int hd, int kv, int koff, int LMAX,
                                                                 int gper, int kper, int GS, int KS)
{ PDL_PRO();
    extern __shared__ float ws[];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int gs = blockIdx.y % GS, ks = blockIdx.y / GS;
    const int g0 = gs * gper;
    const int gn = min(gper, groups - g0);
    if (gn <= 0) return;
    const int i_lo = ks * kper;
    const int m = min(cnt[t], i_lo + kper) - i_lo;
    const int* lt = list + (u64)t * LMAX + i_lo;
    const float* St = S + ((u64)t * groups + g0) * LMAX + i_lo;
    for (int x = tid; x < gn * kper; x += blockDim.x) {
        const int g = x / kper, ii = x % kper;
        ws[x] = ii < m ? St[(u64)g * LMAX + ii] : 0.0f;
    }
    __syncthreads();
    if (tid >= hd) return;
    float acc[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) acc[g] = 0.0f;
    for (int ii = 0; ii < m; ii++) {
        const float v = vals[(u64)lt[ii] * kv + koff + tid];
        #pragma unroll
        for (int g = 0; g < 8; g++)
            if (g < gn) acc[g] = fmaf(ws[g * kper + ii], v, acc[g]);
    }
    float* o = P + (((u64)t * KS + ks) * groups + g0) * hd;
    #pragma unroll
    for (int g = 0; g < 8; g++)
        if (g < gn) o[(u64)g * hd + tid] = acc[g];
}

// O[t][g][d] = the slices of P added in order
extern "C" __global__ void q4_qsa_sp_vsum(const float* __restrict__ P, float* __restrict__ O, int r, int groups, int hd, int KS)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 per = (u64)groups * hd;
    if (i >= (u64)r * per) return;
    const u64 t = i / per, rem = i % per;
    float a = 0.0f;
    for (int ks = 0; ks < KS; ks++) a += P[(t * KS + ks) * per + rem];
    O[i] = a;
}

// merged [n][nh][hd] (wt) = O (group-major, as Q) * sigmoid(gate half of QG).
extern "C" __global__ void q4_qsa_merge(const float* __restrict__ O, const float* __restrict__ qg,
                                        void* __restrict__ mergedh, int n, int nh, int groups, int hd, int half)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * nh * hd) return;
    const u64 t = i / ((u64)nh * hd);
    const u64 r = i - t * nh * hd;
    const int qh = (int)(r / hd), d = (int)(r - (u64)qh * hd);
    const int kvh = qh / groups, g = qh - kvh * groups;
    const float v = O[(((u64)kvh * n + t) * groups + g) * hd + d];
    stf(mergedh, i, v * sigm(qg[t * (u64)nh * 2 * hd + (u64)qh * 2 * hd + hd + d]), half);
}

// ---------------------------------------------------------------- PLE

// gated [n][hc][hid] = sigmoid(signed sqrt of <key, query> / sqrt(hid)) * value,
// a block per (token, stream).
extern "C" __global__ void q4_ple_gate(const float* __restrict__ key, const float* __restrict__ query,
                                       const float* __restrict__ value, float* __restrict__ gated, int hid, int hc)
{ PDL_PRO();
    __shared__ float red[256];
    const u64 b = blockIdx.x;
    const u64 t = b / hc;
    const float* kr = key + b * hid;
    const float* qr = query + b * hid;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < hid; i += blockDim.x) acc += kr[i] * qr[i];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float dot = red[0] / sqrtf((float)hid);
    const float g = sigm(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
    for (int i = threadIdx.x; i < hid; i += blockDim.x) gated[b * hid + i] = g * value[t * hid + i];
}

// hyper += silu(dilated causal depthwise conv of normed) + gated; rows before
// the chunk come from hist [(kernel-1) * dil][width] (newest last).
extern "C" __global__ void q4_ple_conv(const float* __restrict__ normed, const float* __restrict__ hist,
                                       const float* __restrict__ conv, const float* __restrict__ gated,
                                       float* __restrict__ hyper, int n, int width, int kernel, int dil)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * width) return;
    const int t = (int)(i / width);
    const u64 ch = i - (u64)t * width;
    const int cap = (kernel - 1) * dil;
    const float* tp = conv + ch * kernel;
    float sum = tp[kernel - 1] * normed[i];
    for (int tap = 0; tap < kernel - 1; tap++) {
        const int src = t - (kernel - 1 - tap) * dil;
        const float v = src >= 0 ? normed[(u64)src * width + ch] : hist[(u64)(cap + src) * width + ch];
        sum += tp[tap] * v;
    }
    hyper[i] += silu_f(sum) + gated[i];
}

// ---------------------------------------------------------------- MoE

#if Q4_V100
// Softmax router: the top `topk` of the first `ne` logits of every token (a
// block per token), ties to the lower index, weights renormalised over the
// picks in rank order. logits [n][R], R >= ne.
extern "C" __global__ void q4_route(const float* __restrict__ logits, int* __restrict__ picks,
                                    float* __restrict__ wts, int ne, int R, int topk, float tail,
                                    const unsigned long long* __restrict__ tbl)
{ PDL_PRO();
    __shared__ float pe[1024];
    __shared__ float red[256];
    __shared__ int spick[32];
    __shared__ float sw[32];
    __shared__ float wval[8];
    __shared__ int widx[8];
    __shared__ int win_i;
    const float* l = logits + (u64)blockIdx.x * R;
    if (ne <= 512 && topk <= 32 && (int)blockDim.x == 256) {
        const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        const int i0 = tid, i1 = tid + 256;
        const bool ok0 = i0 < ne && (!tbl || tbl[i0]);
        const bool ok1 = i1 < ne && (!tbl || tbl[i1]);
        const float ninf = -__int_as_float(0x7f800000);
        const float l0 = ok0 ? l[i0] : ninf;
        const float l1 = ok1 ? l[i1] : ninf;
        float mx = fmaxf(l0, l1);
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) wval[warp] = mx;
        __syncthreads();
        if (warp == 0 && lane < 8) {
            float wm = wval[lane];
            wm = fmaxf(wm, __shfl_xor_sync(0xffu, wm, 4));
            wm = fmaxf(wm, __shfl_xor_sync(0xffu, wm, 2));
            wm = fmaxf(wm, __shfl_xor_sync(0xffu, wm, 1));
            wval[lane] = wm;
        }
        __syncthreads();
        mx = wval[0];
        float v0 = ok0 ? expf(l0 - mx) : 0.0f;
        float v1 = ok1 ? expf(l1 - mx) : 0.0f;
        float ls = v0 + v1;
        for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
        if (lane == 0) wval[warp] = ls;
        __syncthreads();
        if (warp == 0 && lane < 8) {
            float ws = wval[lane];
            ws += __shfl_xor_sync(0xffu, ws, 4);
            ws += __shfl_xor_sync(0xffu, ws, 2);
            ws += __shfl_xor_sync(0xffu, ws, 1);
            wval[lane] = ws;
        }
        __syncthreads();
        const float s = wval[0];
        v0 = ok0 ? (v0 / s) : -1.0f;
        v1 = ok1 ? (v1 / s) : -1.0f;
        for (int r = 0; r < topk; r++) {
            float bv = v0;
            int bi = ok0 ? i0 : (1 << 30);
            if (v1 > bv) { bv = v1; bi = i1; }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { wval[warp] = bv; widx[warp] = bi; }
            __syncthreads();
            if (tid == 0) {
                float best = wval[0];
                int besti = widx[0];
                for (int w = 1; w < 8; w++) {
                    if (wval[w] > best || (wval[w] == best && widx[w] < besti)) {
                        best = wval[w];
                        besti = widx[w];
                    }
                }
                spick[r] = besti;
                sw[r] = best;
                win_i = besti;
            }
            __syncthreads();
            const int w = win_i;
            if (i0 == w) v0 = -1.0f;
            if (i1 == w) v1 = -1.0f;
        }
        if (tid == 0) {
            float ws = 0.0f;
            for (int r = 0; r < topk; r++) ws += sw[r];
            if (tail > 0.0f && ws > 0.0f) {
                const float cut = tail * ws;
                float keep = 0.0f;
                for (int r = 0; r < topk; r++) {
                    if (sw[r] < cut) { sw[r] = 0.0f; spick[r] = -1; } else keep += sw[r];
                }
                if (keep > 0.0f) ws = keep;
            }
            for (int r = 0; r < topk; r++) {
                picks[(u64)blockIdx.x * topk + r] = spick[r];
                wts[(u64)blockIdx.x * topk + r] = sw[r] / ws;
            }
        }
        return;
    }
    float mx = -__int_as_float(0x7f800000);
    for (int i = threadIdx.x; i < ne; i += blockDim.x) if (!tbl || tbl[i]) mx = fmaxf(mx, l[i]);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    mx = red[0];
    // the exponentials and their sum (a tree over the block: one thread summing 512 of them in a row was
    // the better part of the kernel)
    float ls = 0.0f;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) {
        const float v = (!tbl || tbl[i]) ? expf(l[i] - mx) : 0.0f;
        pe[i] = v;
        ls += v;
    }
    __syncthreads();
    red[threadIdx.x] = ls;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if ((int)threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float s = red[0];
    __syncthreads();
    for (int i = threadIdx.x; i < ne; i += blockDim.x) pe[i] /= s;
    __syncthreads();
    for (int i = threadIdx.x; i < ne; i += blockDim.x) {
        const float p = pe[i];
        int rank = 0;
        for (int j = 0; j < ne; j++) rank += (pe[j] > p) || (pe[j] == p && j < i);
        if (rank < topk) { spick[rank] = i; sw[rank] = p; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ws = 0.0f;
        for (int r = 0; r < topk; r++) ws += sw[r];
        // the route tail: picks lighter than `tail` of the picked weight are dropped
        if (tail > 0.0f && ws > 0.0f) {
            const float cut = tail * ws;
            float keep = 0.0f;
            for (int r = 0; r < topk; r++) {
                if (sw[r] < cut) { sw[r] = 0.0f; spick[r] = -1; } else keep += sw[r];
            }
            if (keep > 0.0f) ws = keep;
        }
        for (int r = 0; r < topk; r++) {
            picks[(u64)blockIdx.x * topk + r] = spick[r];
            wts[(u64)blockIdx.x * topk + r] = sw[r] / ws;
        }
    }
}
#else
// Softmax router: the top `topk` of the first `ne` logits of every token (a
// block per token), ties to the lower index, weights renormalised over the
// picks in rank order. logits [n][R], R >= ne.
extern "C" __global__ void q4_route(const float* __restrict__ logits, int* __restrict__ picks,
                                    float* __restrict__ wts, int ne, int R, int topk, float tail,
                                    const unsigned long long* __restrict__ tbl)
{ PDL_PRO();
    __shared__ float pe[1024];
    __shared__ float red[256];
    __shared__ int spick[32];
    __shared__ float sw[32];
    const float* l = logits + (u64)blockIdx.x * R;
    float mx = -__int_as_float(0x7f800000);
    for (int i = threadIdx.x; i < ne; i += blockDim.x) if (!tbl || tbl[i]) mx = fmaxf(mx, l[i]);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    mx = red[0];
    // the exponentials and their sum (a tree over the block: one thread summing 512 of them in a row was
    // the better part of the kernel)
    float ls = 0.0f;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) {
        const float v = (!tbl || tbl[i]) ? expf(l[i] - mx) : 0.0f;
        pe[i] = v;
        ls += v;
    }
    __syncthreads();
    red[threadIdx.x] = ls;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if ((int)threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float s = red[0];
    __syncthreads();
    for (int i = threadIdx.x; i < ne; i += blockDim.x) pe[i] /= s;
    __syncthreads();
    for (int i = threadIdx.x; i < ne; i += blockDim.x) {
        const float p = pe[i];
        int rank = 0;
        for (int j = 0; j < ne; j++) rank += (pe[j] > p) || (pe[j] == p && j < i);
        if (rank < topk) { spick[rank] = i; sw[rank] = p; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ws = 0.0f;
        for (int r = 0; r < topk; r++) ws += sw[r];
        // the route tail: picks lighter than `tail` of the picked weight are dropped
        if (tail > 0.0f && ws > 0.0f) {
            const float cut = tail * ws;
            float keep = 0.0f;
            for (int r = 0; r < topk; r++) {
                if (sw[r] < cut) { sw[r] = 0.0f; spick[r] = -1; } else keep += sw[r];
            }
            if (keep > 0.0f) ws = keep;
        }
        for (int r = 0; r < topk; r++) {
            picks[(u64)blockIdx.x * topk + r] = spick[r];
            wts[(u64)blockIdx.x * topk + r] = sw[r] / ws;
        }
    }
}
#endif

// The warp form of the generic q4_route (CMF_QWEN_ROUTE_WARP): a warp a token, expert lane + 32 w in slot w of its
// lane (EPL slots, ne <= 32 EPL, topk <= 32), with no barrier and no pass over shared memory. A decode step routes
// one token: the block form spent most of its 8 us on barriers and on 256 threads each counting the rank of its
// expert against all the others. Every value is the generic kernel's, bit for bit: the maximum does not depend on
// the order, each exponential and quotient is the same expression, and the sum is that kernel's tree (its thread
// t = lane + 32 w adds experts t, t + 256, ... in order, then the 256 sums are added 128, 64, 32 apart, which here
// is a lane's eight slots, then 16..1 apart, a butterfly that leaves the same bits in every lane). The picks keep
// its order: the larger weight first, the lower expert on a tie, a masked expert as weight 0. A round takes the
// largest key (weight bits + 1, then the complement of the expert) of the warp; from compute capability 8.0 two
// warp reductions find it, before that a butterfly of shuffles. The tail and the renormalisation are its loops in
// the same order. Token `blockIdx.x * warps + warp` of n; a warp past n leaves whole (the exchanges need all 32).
template <int EPL, bool SINGLE_CTA = false>
__device__ __forceinline__ void route_w(const float* __restrict__ logits, int* __restrict__ picks,
                                        float* __restrict__ wts, int ne, int R, int topk, float tail,
                                        const unsigned long long* __restrict__ tbl, int n,
                                        int* __restrict__ sp_out = nullptr)
{
    const int lane = threadIdx.x & 31;
    const int tok = SINGLE_CTA ? (threadIdx.x >> 5) : (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    if (tok >= n) return;
    const float* l = logits + (u64)tok * R;
    const float ninf = -__int_as_float(0x7f800000);
    float v[EPL];
    bool ok[EPL];
#pragma unroll
    for (int w = 0; w < EPL; w++) {
        const int i = lane + 32 * w;
        ok[w] = i < ne && (!tbl || tbl[i]);
        v[w] = ok[w] ? (SINGLE_CTA ? __ldcg(l + i) : l[i]) : ninf;
    }
    float mx = ninf;
#pragma unroll
    for (int w = 0; w < EPL; w++) mx = fmaxf(mx, v[w]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    // the exponentials, and the sums of the block form's threads lane + 32 w (w < 8): slot w + 8 k is its k-th term
    float p[8];
#pragma unroll
    for (int w = 0; w < EPL; w++) {
        v[w] = ok[w] ? expf(v[w] - mx) : 0.0f;
        if (w < 8) p[w] = v[w]; else p[w & 7] += v[w];
    }
    float s = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    // keys: the weight's bits + 1 (a weight is >= +0, so the bits order as the values), 0 = taken or no expert
    u32 hk[EPL];
#pragma unroll
    for (int w = 0; w < EPL; w++) hk[w] = lane + 32 * w < ne ? (u32)__float_as_int(v[w] / s) + 1u : 0u;
    float ws = 0.0f, mw = 0.0f;
    int mp = -1;
    for (int r = 0; r < topk; r++) {
        // the lane's best slot by a tree: the right half wins only by a larger key, so a tie keeps the lower expert
        u32 th[EPL];
        int tw[EPL];
#pragma unroll
        for (int w = 0; w < EPL; w++) { th[w] = hk[w]; tw[w] = w; }
#pragma unroll
        for (int st = 1; st < EPL; st <<= 1) {
#pragma unroll
            for (int w = 0; w + st < EPL; w += 2 * st) {
                if (th[w + st] > th[w]) { th[w] = th[w + st]; tw[w] = tw[w + st]; }
            }
        }
        const u32 bh = th[0], bl = ~(u32)(lane + 32 * tw[0]);
#if __CUDA_ARCH__ >= 800
        const u32 mh = __reduce_max_sync(0xffffffffu, bh);
        const u32 ml = __reduce_max_sync(0xffffffffu, bh == mh ? bl : 0u);
#else
        u32 mh = bh, ml = bl;
        for (int o = 16; o > 0; o >>= 1) {
            const u32 oh = __shfl_xor_sync(0xffffffffu, mh, o), ol = __shfl_xor_sync(0xffffffffu, ml, o);
            if (oh > mh || (oh == mh && ol > ml)) { mh = oh; ml = ol; }
        }
#endif
        const int e = (int)~ml;
        const float pw = __int_as_float((int)(mh - 1u));
        ws += pw;
        if (lane == r) { mp = e; mw = pw; }
#pragma unroll
        for (int w = 0; w < EPL; w++) if (lane + 32 * w == e) hk[w] = 0u;
    }
    // lane r holds pick r; the route tail drops the picks lighter than `tail` of the picked weight
    if (tail > 0.0f && ws > 0.0f) {
        const float cut = tail * ws;
        float keep = 0.0f;
        for (int r = 0; r < topk; r++) {
            const float x = __shfl_sync(0xffffffffu, mw, r);
            if (!(x < cut)) keep += x;
        }
        if (lane < topk && mw < cut) { mw = 0.0f; mp = -1; }
        if (keep > 0.0f) ws = keep;
    }
    if (lane < topk) {
        picks[(u64)tok * topk + lane] = mp;
        if (sp_out) sp_out[tok * topk + lane] = mp;
        wts[(u64)tok * topk + lane] = mw / ws;
    }
}
// Up to 256, 512 and 1024 experts.
#define Q4_ROUTE_W(EPL) \
    extern "C" __global__ void q4_route_w##EPL(const float* __restrict__ logits, int* __restrict__ picks, \
                                               float* __restrict__ wts, int ne, int R, int topk, float tail, \
                                               const unsigned long long* __restrict__ tbl, int n) \
    { PDL_PRO(); route_w<EPL>(logits, picks, wts, ne, R, topk, tail, tbl, n); }
Q4_ROUTE_W(8)
Q4_ROUTE_W(16)
Q4_ROUTE_W(32)

// q4tp experts -> dense wt planes. A raw expert slot holds gate [inter][hid],
// up [inter][hid], down [hid][inter], each as [nibbles][row (f16 lo, f16
// step)][5-bit group codes]. Grid (words of a matrix / 256, 3 * B): a thread
// expands one u32 of nibbles = 8 weights of matrix blockIdx.y % 3 of expert
// blockIdx.y / 3 into plane j of Wg / Wu / Wd.
extern "C" __global__ void q4_expand_exp(const u64* __restrict__ slots, void* __restrict__ Wg, void* __restrict__ Wu,
                                         void* __restrict__ Wd, int inter, int hid, int half, int gbits)
{ PDL_PRO();
    const int m = blockIdx.y % 3, j = blockIdx.y / 3;
    const int rows = m == 2 ? hid : inter, cols = m == 2 ? inter : hid;
    const u32 wi = blockIdx.x * blockDim.x + threadIdx.x;
    const u64 words = (u64)rows * cols / 8;
    if (wi >= words || !slots[j]) return;
    // gate and up are 2-bit (q2tp) or 4-bit (q4tp); the down matrix is 4-bit; section offsets of a matrix,
    // and of the three matrices in the slot
    const bool two = gbits == 2 && m < 2;
    const int gpr_gu = hid >> 5;
    const u64 size_gu = (u64)inter * gpr_gu * (gbits == 2 ? 8 : 16) + (u64)inter * 4 + (u64)inter * ((gpr_gu * 5 + 7) / 8);
    const int gpr = cols >> 5;
    const u64 params_off = (u64)rows * gpr * (two ? 8 : 16), codes_off = params_off + (u64)rows * 4;
    const int stride = (gpr * 5 + 7) / 8;
    // a slot with the top bit is a descriptor: the three matrices' addresses (pinned host pages the card reads in place)
    const u64 sj = slots[j];
    const u8* mat = (sj >> 63) ? (const u8*)((const u64*)(sj & 0x7fffffffffffffffull))[m] : (const u8*)sj + (u64)m * size_gu;
    const u64 base = (u64)wi * 8;
    const int r = (int)(base / cols);
    const int g = (int)(base - (u64)r * cols) >> 5;
    const u16* pp = (const u16*)(mat + params_off + (u64)r * 4);
    const u8* codes = mat + codes_off + (u64)r * stride;
    const int bit = g * 5, cb = bit >> 3, sh = bit & 7;
    const u32 lo = codes[cb];
    const u32 hi = (sh > 3 && cb + 1 < stride) ? codes[cb + 1] : 0u;
    const int code = (int)(((lo | (hi << 8)) >> sh) & 0x1Fu);
    float s = exp2f(h2f(pp[0]));
    const float ratio = exp2f(h2f(pp[1]));
    void* W = m == 0 ? Wg : (m == 1 ? Wu : Wd);
    const u64 o = (u64)j * rows * cols + base;
    if (two) {
        // rung 0 is zero, rung c is the q4tp rung c - 1
        for (int c2 = 1; c2 < code; c2++) s *= ratio;
        if (code == 0) s = 0.0f;
        const u32 w = *(const u16*)(mat + (u64)wi * 2);
        for (int k = 0; k < 8; k++) stf(W, o + k, ((float)((w >> (2 * k)) & 3u) - 1.5f) * s, half);
        return;
    }
    const u32 w = *(const u32*)(mat + (u64)wi * 4);
    for (int c2 = 0; c2 < code; c2++) s *= ratio;
    for (int k = 0; k < 4; k++) {
        const u32 by = (w >> (8 * k)) & 0xFFu;
        stf(W, o + 2 * k, ((float)(by & 15u) - 8.0f) * s, half);
        stf(W, o + 2 * k + 1, ((float)(by >> 4) - 8.0f) * s, half);
    }
}

// q8_2f -> dense wt [rows][cols]: body i8 * row scale * column field, a thread
// per 4 weights.
extern "C" __global__ void q4_expand_q8(const u32* __restrict__ body, const float* __restrict__ rs,
                                        const float* __restrict__ col, void* __restrict__ W,
                                        int rows, int cols, int half)
{ PDL_PRO();
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const int qpr = cols >> 2;
    if (idx >= (u64)rows * qpr) return;
    const int r = (int)(idx / qpr);
    const int q = (int)(idx - (u64)r * qpr);
    const u32 w = body[idx];
    const float s = rs[r];
    const float* c = col + (u64)q * 4;
    stf(W, idx * 4, (float)((int)(w << 24) >> 24) * s * c[0], half);
    stf(W, idx * 4 + 1, (float)((int)(w << 16) >> 24) * s * c[1], half);
    stf(W, idx * 4 + 2, (float)((int)(w << 8) >> 24) * s * c[2], half);
    stf(W, idx * 4 + 3, (float)((int)w >> 24) * s * c[3], half);
}

// Batched vectorized expansion of up to b hot q8_2f tubes (`dscs[j]` = descriptor address, 0 to skip)
// into dense wt planes `wg`/`wu` (`[inter][hid]`) and `wd` (`[hid][inter]`). Grid (ceil(inter*hid/8 / 256), 3*b).
extern "C" __global__ void q4_expand_tubes(const u64* __restrict__ dscs, void* __restrict__ wg,
                                           void* __restrict__ wu, void* __restrict__ wd,
                                           int inter, int hid, int half)
{ PDL_PRO();
    const int j = (int)blockIdx.y / 3, m = (int)blockIdx.y - 3 * j;
    const u64* dsc = (const u64*)dscs[j];
    if (!dsc) return;
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const int rows = m == 2 ? hid : inter, cols = m == 2 ? inter : hid;
    const int q8 = cols >> 3;
    if (idx >= (u64)rows * q8) return;
    const signed char* body = (const signed char*)dsc[3 * m];
    const float* rs = (const float*)dsc[3 * m + 1];
    const float* col = (const float*)dsc[3 * m + 2];
    void* dst = m == 0 ? wg : (m == 1 ? wu : wd);
    const int r = (int)(idx / q8), q = (int)(idx - (u64)r * q8);
    const uint2 w = ((const uint2*)body)[idx];
    const float s = rs[r];
    const float4 c0 = ((const float4*)col)[(u64)q * 2];
    const float4 c1 = ((const float4*)col)[(u64)q * 2 + 1];
    const float v0 = (float)((int)(w.x << 24) >> 24) * s * c0.x;
    const float v1 = (float)((int)(w.x << 16) >> 24) * s * c0.y;
    const float v2 = (float)((int)(w.x << 8) >> 24) * s * c0.z;
    const float v3 = (float)((int)w.x >> 24) * s * c0.w;
    const float v4 = (float)((int)(w.y << 24) >> 24) * s * c1.x;
    const float v5 = (float)((int)(w.y << 16) >> 24) * s * c1.y;
    const float v6 = (float)((int)(w.y << 8) >> 24) * s * c1.z;
    const float v7 = (float)((int)w.y >> 24) * s * c1.w;
    const u64 base = ((u64)j * inter * hid) >> 3;
    if (half) {
        const u32 p0 = (u32)f2h_sat(v0) | ((u32)f2h_sat(v1) << 16);
        const u32 p1 = (u32)f2h_sat(v2) | ((u32)f2h_sat(v3) << 16);
        const u32 p2 = (u32)f2h_sat(v4) | ((u32)f2h_sat(v5) << 16);
        const u32 p3 = (u32)f2h_sat(v6) | ((u32)f2h_sat(v7) << 16);
        ((uint4*)dst)[base + idx] = make_uint4(p0, p1, p2, p3);
    } else {
        ((float4*)dst)[(base + idx) * 2] = make_float4(v0, v1, v2, v3);
        ((float4*)dst)[(base + idx) * 2 + 1] = make_float4(v4, v5, v6, v7);
    }
}

// Raw q8_2f expert slot (gate, up, down) -> dense wt [rows][cols] for prompt GEMMs.
// Layout per matrix: [rows*cols i8 body][rows f16 row_scales][cols f16 col_scales].
extern "C" __global__ void q4_expand_exp_q8(const u64* __restrict__ slots, void* __restrict__ wg,
                                            void* __restrict__ wu, void* __restrict__ wd,
                                            int inter, int hid, int half, u64 sgu, u64 sd)
{ PDL_PRO();
    (void)sd;
    const int j = (int)blockIdx.y / 3, m = (int)blockIdx.y - 3 * j;
    const u64 slot = slots[j];
    if (!slot) return;
    u64 base_p;
    if (slot >> 63) {
        const u64* ds = (const u64*)(slot & 0x7fffffffffffffffull);
        base_p = ds[m];
    } else {
        base_p = slot + (u64)m * sgu;
    }
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const int rows = m == 2 ? hid : inter, cols = m == 2 ? inter : hid;
    const int q8 = cols >> 3;
    if (idx >= (u64)rows * q8) return;
    const signed char* body = (const signed char*)base_p;
    const u16* rs = (const u16*)(body + (u64)rows * cols);
    const u16* col = rs + rows;
    void* dst = m == 0 ? wg : (m == 1 ? wu : wd);
    const int r = (int)(idx / q8), q = (int)(idx - (u64)r * q8);
    const uint2 w = ((const uint2*)body)[idx];
    const float s = h2f(rs[r]);
    const uint4 cw = ((const uint4*)(col + (u64)q * 8))[0];
    const float v0 = (float)((int)(w.x << 24) >> 24) * s * h2f(cw.x & 0xffffu);
    const float v1 = (float)((int)(w.x << 16) >> 24) * s * h2f(cw.x >> 16);
    const float v2 = (float)((int)(w.x << 8) >> 24) * s * h2f(cw.y & 0xffffu);
    const float v3 = (float)((int)w.x >> 24) * s * h2f(cw.y >> 16);
    const float v4 = (float)((int)(w.y << 24) >> 24) * s * h2f(cw.z & 0xffffu);
    const float v5 = (float)((int)(w.y << 16) >> 24) * s * h2f(cw.z >> 16);
    const float v6 = (float)((int)(w.y << 8) >> 24) * s * h2f(cw.w & 0xffffu);
    const float v7 = (float)((int)w.y >> 24) * s * h2f(cw.w >> 16);
    const u64 base = ((u64)j * inter * hid) >> 3;
    if (half) {
        const u32 p0 = (u32)f2h_sat(v0) | ((u32)f2h_sat(v1) << 16);
        const u32 p1 = (u32)f2h_sat(v2) | ((u32)f2h_sat(v3) << 16);
        const u32 p2 = (u32)f2h_sat(v4) | ((u32)f2h_sat(v5) << 16);
        const u32 p3 = (u32)f2h_sat(v6) | ((u32)f2h_sat(v7) << 16);
        ((uint4*)dst)[base + idx] = make_uint4(p0, p1, p2, p3);
    } else {
        ((float4*)dst)[(base + idx) * 2] = make_float4(v0, v1, v2, v3);
        ((float4*)dst)[(base + idx) * 2 + 1] = make_float4(v4, v5, v6, v7);
    }
}
extern "C" __global__ void q4_to_wt(const float* __restrict__ src, void* __restrict__ dst, u64 n, int half)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) stf(dst, i, src[i], half);
}

extern "C" __global__ void q4_zero(float* __restrict__ p, u64 n)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0.0f;
}

// Xg [rows][hid] (wt) = the token rows of xh named by rowtok, zeros for -1.
extern "C" __global__ void q4_gather(const void* __restrict__ xh, const int* __restrict__ rowtok,
                                     void* __restrict__ xg, int rows, int hid, int half)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)rows * hid) return;
    const u64 r = i / hid;
    const int tok = rowtok[r];
    const u64 src = (u64)(tok < 0 ? 0 : tok) * hid + (i - r * hid);
    if (half) ((u16*)xg)[i] = tok < 0 ? (u16)0 : ((const u16*)xh)[src];
    else ((float*)xg)[i] = tok < 0 ? 0.0f : ((const float*)xh)[src];
}

// a = silu(g) * u * inv over n values; g, u in `in_half` type, a in `out_half`.
extern "C" __global__ void q4_act(const void* __restrict__ g, const void* __restrict__ u, void* __restrict__ a,
                                  u64 n, int in_half, int out_half, float inv)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) stf(a, i, silu_f(ldf(g, i, in_half)) * ldf(u, i, in_half) * inv, out_half);
}

// out [n][hid] (+)= sum over the token's picks in this batch of wts * D[row].
// tokrow [n][topk]: the row of D for the pick, -1 = not in this batch.
extern "C" __global__ void q4_scatter(const void* __restrict__ D, const int* __restrict__ tokrow,
                                      const float* __restrict__ wts, float* __restrict__ out,
                                      int n, int hid, int topk, int d_half, int init)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * hid) return;
    const u64 t = i / hid, d = i - t * hid;
    float acc = 0.0f;
    for (int k = 0; k < topk; k++) {
        const int row = tokrow[t * topk + k];
        if (row >= 0) acc += wts[t * topk + k] * ldf(D, (u64)row * hid + d, d_half);
    }
    out[i] = init ? acc : out[i] + acc;
}

// out [n][hid] += g * ds [n][hid], g = sigmoid(logits[t][gcol]) or 1 (gcol < 0).
extern "C" __global__ void q4_shared_add(float* __restrict__ out, const float* __restrict__ ds,
                                         const float* __restrict__ logits, int n, int hid, int R, int gcol)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * hid) return;
    const u64 t = i / hid;
    const float g = gcol < 0 ? 1.0f : sigm(logits[t * R + gcol]);
    out[i] += g * ds[i];
}

// ---------------------------------------------------------------- small path
// A decode step or a verify round: a few token rows (NB <= 8) straight from
// the stored weights — int8 bodies, f32 planes, raw q4tp expert slots — in
// f32, with no dense planes and no cuBLAS call. A weight is read once and
// used for every row of the round.

// A matvec job of `q4_mvb*`: the layout of the backend's MvJob.
struct MvJob { u64 w, aux0, aux1, y, res; int rows, kind, blk0, rpb; };

// Eight 4-bit weights of a word against eight staged values `st` apart.
// An integer 0..2^23 as a float without I2F (a quarter-rate instruction): its bits under the exponent of 2^23.
// Exact, so the sums below are bit-identical to (float)n.
__device__ __forceinline__ float u2f_small(u32 n) { return __int_as_float(0x4B000000u | n) - 8388608.0f; }
// Four int8 codes (low byte first) in one word, the operand of __dp4a.
__device__ __forceinline__ int pack4(int a, int b, int c, int d) {
    return (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | (d << 24);
}

#ifndef NIB_FAST
#define NIB_FAST 0
#endif
__device__ __forceinline__ float nib8(u32 w, const float* p, int st, float a) {
#if NIB_FAST
#pragma unroll
    for (int i = 0; i < 8; i++) a += u2f_small((w >> (4 * i)) & 15u) * p[i * st];
#else
    a += (float)(w & 15u) * p[0];
    a += (float)((w >> 4) & 15u) * p[st];
    a += (float)((w >> 8) & 15u) * p[2 * st];
    a += (float)((w >> 12) & 15u) * p[3 * st];
    a += (float)((w >> 16) & 15u) * p[4 * st];
    a += (float)((w >> 20) & 15u) * p[5 * st];
    a += (float)((w >> 24) & 15u) * p[6 * st];
    a += (float)(w >> 28) * p[7 * st];
#endif
    return a;
}

// The 5-bit ladder code of group g of a row.
__device__ __forceinline__ int q4_code(const u8* codes, int g, int stride) {
    const int bit = g * 5, cb = bit >> 3, sh = bit & 7;
    const u32 lo = codes[cb];
    const u32 hi = (sh > 3 && cb + 1 < stride) ? codes[cb + 1] : 0u;
    return (int)(((lo | (hi << 8)) >> sh) & 0x1Fu);
}

// The 32 scales of a row: t[0] = 2^lo, t[c] = t[c-1] * 2^step, as the host.
__device__ __forceinline__ void q4_ladder(const u16* pp, float* l) {
    float s = exp2f(h2f(pp[0]));
    const float ratio = exp2f(h2f(pp[1]));
    l[0] = s;
    for (int c = 1; c < 32; c++) { s *= ratio; l[c] = s; }
}

// The 32 scales of a q2tp row: rung 0 is exactly zero, rungs 1..=31 are the q4tp ladder shifted by one.
__device__ __forceinline__ void q2_ladder(const u16* pp, float* l) {
    float s = exp2f(h2f(pp[0]));
    const float ratio = exp2f(h2f(pp[1]));
    l[0] = 0.0f;
    l[1] = s;
    for (int c = 2; c < 32; c++) { s *= ratio; l[c] = s; }
}

// Sixteen 2-bit weights of a word against sixteen staged values `st` apart.
__device__ __forceinline__ float crumb16(u32 w, const float* p, int st, float a) {
#pragma unroll
    for (int i = 0; i < 16; i++) a += (NIB_FAST ? u2f_small((w >> (2 * i)) & 3u) : (float)((w >> (2 * i)) & 3u)) * p[i * st];
    return a;
}

#if Q4_V100
// 16-byte words of a q8_2f row a lane loads before using any of them.
// Ints of an int8-staged 16-column chunk of the matvec (four packed, the scale; 12 keeps a phase of 128-bit loads on
// distinct banks).
#define MQ_G 8
#else
// 16-byte words of a q8_2f row a lane loads before using any of them.
// Ints of an int8-staged 16-column chunk of the matvec (four packed, the scale; 12 keeps a phase of 128-bit loads on
// distinct banks).
#define MQ_G 12
#endif
#ifndef MV_CONTIG
#define MV_CONTIG 1
#endif
#define MV_CS 20
// widest rows the side-by-side layout takes (its shared memory per input row is 5 bytes a column; the host sizes
// the launch the same way, see `mv_row_bytes`)
#define MV_CMAX 4096
#ifndef MV_SG
#define MV_SG 3
#endif
#ifndef MV_AH
#define MV_AH 8
#endif

// Floats a group of 32 inputs takes in the staging of kind 13 (side by side, 16-byte aligned; the stride of 36 puts
// the eight lanes of a phase of 128-bit loads on distinct banks). The host sizes it as `mvt_row_bytes`.
#define MT_G 36
// Floats a row's ladder takes in it (the host's `MT_LAD`).
#define MT_L 33
// (n - 8) as a float for a nibble n, exact: the integer sits under the exponent of 2^23.
__device__ __forceinline__ float nib_m8(u32 n) { return __int_as_float(0x4B000000u | n) - 8388616.0f; }

// Kind 13 of the small path's matvecs (the `q4_mvt*` launches only): a q4tp matrix as the file holds it, nibbles
// [rows][gpr][16 B] at w, the packed 5-bit codes [rows][stride] at aux0, the row's (f16 lo, f16 step) at aux1. A
// weight is (nibble - 8) times its rung of the row's ladder, the ladder made as `q4_ladder` makes it, and the dot is
// f32: the file's weights, where the dense path ran them through an f16 plane and cuBLAS. The block's ladders sit in
// shared memory after the staged inputs. A warp walks the words of all its rows in one sequence with MV_AH of them
// in flight: a 2048-wide row is two words a lane, too few to keep the bus busy a row at a time.
template <int NB>
__device__ __forceinline__ void mvb_q4t(const MvJob& jb, int row0, int row1, const float* __restrict__ x, int xstride,
                                        int cols)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int gpr = cols >> 5, XS = gpr * MT_G, stride = (gpr * 5 + 7) >> 3;
    // [rows of the block][MT_L]: the odd stride keeps the 32 threads that each write a row's ladder off one bank
    float* lad = sh + NB * XS;
    const u16* pp = (const u16*)jb.aux1;
    for (int i = tid; i < row1 - row0; i += T) q4_ladder(pp + 2 * (size_t)(row0 + i), lad + i * MT_L);
    if (((cols | xstride) & 3) == 0 && ((size_t)x & 15) == 0) {
        const int c4 = cols >> 2;
        for (int m0 = tid; m0 < c4; m0 += T * MV_SG) {
            float4 xv[MV_SG][NB];
#pragma unroll
            for (int k = 0; k < MV_SG; k++) {
                const int m = m0 + k * T;
                if (m < c4) {
#pragma unroll
                    for (int b = 0; b < NB; b++) xv[k][b] = ((const float4*)(x + (size_t)b * xstride))[m];
                }
            }
#pragma unroll
            for (int k = 0; k < MV_SG; k++) {
                const int m = m0 + k * T;
                if (m < c4) {
                    const int i = m * 4;
#pragma unroll
                    for (int b = 0; b < NB; b++) *(float4*)(sh + b * XS + (i >> 5) * MT_G + (i & 31)) = xv[k][b];
                }
            }
        }
    } else {
        for (int i = tid; i < cols; i += T)
            for (int b = 0; b < NB; b++) sh[b * XS + (i >> 5) * MT_G + (i & 31)] = x[(size_t)b * xstride + i];
    }
    __syncthreads();
    // this warp's rows are row0 + warp + q NW; word z of its sequence is word it = z % nit of row q = z / nit
    const int nit = (gpr + 31) >> 5;
    const int nr = warp < row1 - row0 ? (row1 - row0 - warp + NW - 1) / NW : 0;
    const int nz = nr * nit;
    const uint4* W = (const uint4*)jb.w;
    const u8* C = (const u8*)jb.aux0;
    float* y = (float*)jb.y;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
    for (int z0 = 0; z0 < nz; z0 += MV_AH) {
        uint4 w[MV_AH];
        int cd[MV_AH];
#pragma unroll
        for (int k = 0; k < MV_AH; k++) {
            const int z = z0 + k;
            const int q = z / nit, g = lane + 32 * (z - q * nit), r = row0 + warp + q * NW;
            cd[k] = 0;
            if (z < nz && g < gpr) {
                w[k] = W[(size_t)r * gpr + g];
                cd[k] = q4_code(C + (size_t)r * stride, g, stride);
            }
        }
#pragma unroll
        for (int k = 0; k < MV_AH; k++) {
            const int z = z0 + k;
            if (z >= nz) break;
            const int q = z / nit, it = z - q * nit, g = lane + 32 * it, i = warp + q * NW;
            if (g < gpr) {
                const float lc = lad[i * MT_L + cd[k]];
                const u32 ws[4] = {w[k].x, w[k].y, w[k].z, w[k].w};
                float a[NB];
#pragma unroll
                for (int b = 0; b < NB; b++) a[b] = 0.0f;
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const u32 v = ws[m];
                    const float f0 = nib_m8(v & 15u), f1 = nib_m8((v >> 4) & 15u), f2 = nib_m8((v >> 8) & 15u);
                    const float f3 = nib_m8((v >> 12) & 15u), f4 = nib_m8((v >> 16) & 15u), f5 = nib_m8((v >> 20) & 15u);
                    const float f6 = nib_m8((v >> 24) & 15u), f7 = nib_m8(v >> 28);
#pragma unroll
                    for (int b = 0; b < NB; b++) {
                        const float4* p = (const float4*)(sh + b * XS + g * MT_G + 8 * m);
                        const float4 A = p[0], B = p[1];
                        float t = a[b];
                        t = fmaf(f0, A.x, t); t = fmaf(f1, A.y, t); t = fmaf(f2, A.z, t); t = fmaf(f3, A.w, t);
                        t = fmaf(f4, B.x, t); t = fmaf(f5, B.y, t); t = fmaf(f6, B.z, t); t = fmaf(f7, B.w, t);
                        a[b] = t;
                    }
                }
#pragma unroll
                for (int b = 0; b < NB; b++) acc[b] = fmaf(lc, a[b], acc[b]);
            }
            if (it == nit - 1) {
#pragma unroll
                for (int b = 0; b < NB; b++) {
                    float s = acc[b];
                    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                    if (lane == 0) y[(size_t)b * jb.rows + row0 + i] = s;
                    acc[b] = 0.0f;
                }
            }
        }
    }
}

// A kind 13 matrix (see mvb_q4t) -> dense wt [rows][cols] for a chunk's GEMM, a thread per word of eight weights;
// the scale is the rung the ladder of q4_ladder reaches by the same products.
extern "C" __global__ void q4_expand_q4t(const u32* __restrict__ nib, const u8* __restrict__ codes,
                                         const u16* __restrict__ params, void* __restrict__ W, int rows, int cols,
                                         int half)
{ PDL_PRO();
    const u64 wi = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const int wpr = cols >> 3;
    if (wi >= (u64)rows * wpr) return;
    const int r = (int)(wi / wpr), g = (int)(wi - (u64)r * wpr) >> 2;
    const int gpr = cols >> 5, stride = (gpr * 5 + 7) >> 3;
    const int code = q4_code(codes + (u64)r * stride, g, stride);
    float s = exp2f(h2f(params[2 * (u64)r]));
    const float ratio = exp2f(h2f(params[2 * (u64)r + 1]));
    for (int c = 0; c < code; c++) s *= ratio;
    const u32 w = nib[wi];
#pragma unroll
    for (int i = 0; i < 8; i++) stf(W, wi * 8 + i, nib_m8((w >> (4 * i)) & 15u) * s, half);
}

// A kind 16 plane (f16 in the lane order of mvb_t, cols a multiple of 256) -> f32 [rows][cols] in column order, for a
// prompt's f32 GEMM: exactly the values its f32 plane held. Row blockIdx.y, a thread per 16-byte word of it: word
// k = 32 j + l holds the columns 256 j + l + 32 m, m = 0..7 (what mvb_t's lane l reads), so a warp loads 512
// contiguous bytes and each of its eight stores is 32 contiguous floats. The pass costs its f16 bytes in and f32
// bytes out with no index division: a thread a value with a 64-bit divide each read two bytes 16 apart.
extern "C" __global__ void q4_h16_f32(const uint4* __restrict__ src, float* __restrict__ dst, int rows, int cols)
{ PDL_PRO();
    const int k = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y, wpr = cols >> 3;
    if (k >= wpr || r >= rows) return;
    const uint4 w = src[(u64)r * wpr + k];
    float* d = dst + (u64)r * cols + ((k >> 5) << 8) + (k & 31);
    d[0] = h2f((u16)w.x);
    d[32] = h2f((u16)(w.x >> 16));
    d[64] = h2f((u16)w.y);
    d[96] = h2f((u16)(w.y >> 16));
    d[128] = h2f((u16)w.z);
    d[160] = h2f((u16)(w.z >> 16));
    d[192] = h2f((u16)w.w);
    d[224] = h2f((u16)(w.w >> 16));
}

// Row-major f16 [rows][cols] -> row-major f32 [rows][cols], one thread per 16-byte word (8 halves).
extern "C" __global__ void q4_h17_f32(const uint4* __restrict__ src, float* __restrict__ dst, int rows, int cols)
{ PDL_PRO();
    const int k = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y, wpr = cols >> 3;
    if (k >= wpr || r >= rows) return;
    const uint4 w = src[(u64)r * wpr + k];
    float4* d = (float4*)(dst + (u64)r * cols) + 2 * k;
    d[0] = make_float4(h2f((u16)w.x), h2f((u16)(w.x >> 16)), h2f((u16)w.y), h2f((u16)(w.y >> 16)));
    d[1] = make_float4(h2f((u16)w.z), h2f((u16)(w.z >> 16)), h2f((u16)w.w), h2f((u16)(w.w >> 16)));
}

// The 16 int8 codes of a word (low byte first) as floats, exact and without I2F (a quarter-rate instruction): each
// byte with its sign bit flipped goes under the exponent of 2^23, and 2^23 + 128 comes off. For the q8 matvecs and HC_Q8.
__device__ __forceinline__ void q8_dec16(const uint4 w, float* wf) {
    const u32 v[4] = {w.x ^ 0x80808080u, w.y ^ 0x80808080u, w.z ^ 0x80808080u, w.w ^ 0x80808080u};
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int k = 0; k < 4; k++)
            wf[4 * j + k] = __int_as_float((int)__byte_perm(v[j], 0x4B000000u, 0x7440u + (u32)k)) - 8388736.0f;
    }
}

#if Q4_V100
// Up to five matvecs of one input over NB rows: y_j [NB][rows_j] = W_j x.
// x [NB] rows `xstride` apart, `cols` wide. Kind 7 = q8_2f (int8 body, row
// scale aux0, column field aux1), kind 4 = f32, kind 13 = q4tp (`mvb_q4t`, in
// the T4 kernels only: the others keep their registers). A block serves `rpb`
// rows of the job its index falls into; shared memory holds the NB staged inputs.
// No kind 16 here: the host keeps those planes f32 on this card (`Build::small_plane`).
template <int NB, bool Q, bool T4>
__device__ __forceinline__ void mvb_t(MvJob j0, MvJob j1, MvJob j2, MvJob j3, MvJob j4, int njobs,
                                      const float* __restrict__ x, int xstride, int cols)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int bx = blockIdx.x;
    MvJob jb = j0;
    if (njobs > 1 && bx >= j1.blk0) jb = j1;
    if (njobs > 2 && bx >= j2.blk0) jb = j2;
    if (njobs > 3 && bx >= j3.blk0) jb = j3;
    if (njobs > 4 && bx >= j4.blk0) jb = j4;
    const int row0 = (bx - jb.blk0) * jb.rpb;
    const int row1 = min(row0 + jb.rpb, jb.rows);
    float* y = (float*)jb.y;
    PDL_PRO();
    if (T4 && jb.kind == 13) {
        mvb_q4t<NB>(jb, row0, row1, x, xstride, cols);
        return;
    }
    if (Q && jb.kind == 7 && ((cols | xstride) & 3) == 0 && (((size_t)x | (size_t)jb.aux1) & 15) == 0) {
        // the int8 path (fast precision): the inputs times the column field are quantized per 16 columns (a lane's
        // word) to int8 with their scale, and a word of weights meets them in four __dp4a
        const int nch = cols >> 4;
        const float* col = (const float*)jb.aux1;
        const float* rs = (const float*)jb.aux0;
        int* xq = (int*)sh;                       // [NB][nch][MQ_G]: four packed ints, the scale
        const int c4 = cols >> 2, tot = NB * c4;
        for (int t = tid; t < tot; t += T) {
            const unsigned am = __activemask();
            const int b = t / c4, m = t - b * c4;
            const float4 cv = ((const float4*)col)[m];
            const float4 xv = ((const float4*)(x + (size_t)b * xstride))[m];
            const float v0 = xv.x * cv.x, v1 = xv.y * cv.y, v2 = xv.z * cv.z, v3 = xv.w * cv.w;
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 2));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            int* dst = xq + ((size_t)b * nch + (m >> 2)) * MQ_G;
            dst[m & 3] = pack4(__float2int_rn(v0 * inv), __float2int_rn(v1 * inv), __float2int_rn(v2 * inv),
                               __float2int_rn(v3 * inv));
            if ((m & 3) == 0) dst[4] = __float_as_int(mx > 0.0f ? mx / 127.0f : 0.0f);
        }
        __syncthreads();
        for (int r = row0 + warp; r < row1; r += NW) {
            const uint4* W = (const uint4*)(jb.w + (size_t)r * cols);
            float acc[NB];
            for (int b = 0; b < NB; b++) acc[b] = 0.0f;
            for (int c0 = lane; c0 < nch; c0 += 32 * MV_AH) {
                uint4 w[MV_AH];
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    const int c = c0 + 32 * j;
                    if (c < nch) w[j] = W[c];
                }
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    const int c = c0 + 32 * j;
                    if (c < nch) {
                        for (int b = 0; b < NB; b++) {
                            const int* g = xq + ((size_t)b * nch + c) * MQ_G;
                            const int4 q = *(const int4*)g;
                            int sacc = __dp4a((int)w[j].x, q.x, 0);
                            sacc = __dp4a((int)w[j].y, q.y, sacc);
                            sacc = __dp4a((int)w[j].z, q.z, sacc);
                            sacc = __dp4a((int)w[j].w, q.w, sacc);
                            acc[b] += __int_as_float(g[4]) * (float)sacc;
                        }
                    }
                }
            }
            const float sc = rs[r];
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) y[(size_t)b * jb.rows + r] = a * sc;
            }
        }
        return;
    }
#if MV_CONTIG
    if (jb.kind == 7 && cols <= MV_CMAX && ((cols | xstride) & 3) == 0 && (((size_t)x | (size_t)jb.aux1) & 15) == 0) {
        // a lane's 16 inputs side by side (stride MV_CS floats, a phase of 128-bit loads on distinct banks): four
        // vector loads a word and row instead of sixteen scalar ones with an address multiply each
        const int nch = cols >> 4, XS = nch * MV_CS;
        const float* col = (const float*)jb.aux1;
        const float* rs = (const float*)jb.aux0;
        const int c4 = cols >> 2;
        for (int m0 = tid; m0 < c4; m0 += T * MV_SG) {
            float4 cv[MV_SG], xv[MV_SG][NB];
#pragma unroll
            for (int k = 0; k < MV_SG; k++) {
                const int m = m0 + k * T;
                if (m < c4) {
                    cv[k] = ((const float4*)col)[m];
#pragma unroll
                    for (int b = 0; b < NB; b++) xv[k][b] = ((const float4*)(x + (size_t)b * xstride))[m];
                }
            }
#pragma unroll
            for (int k = 0; k < MV_SG; k++) {
                const int m = m0 + k * T;
                if (m < c4) {
                    const int c = m >> 2, q = (m & 3) * 4;
#pragma unroll
                    for (int b = 0; b < NB; b++)
                        *(float4*)(sh + b * XS + c * MV_CS + q) =
                            make_float4(xv[k][b].x * cv[k].x, xv[k][b].y * cv[k].y, xv[k][b].z * cv[k].z, xv[k][b].w * cv[k].w);
                }
            }
        }
        __syncthreads();
        for (int r = row0 + warp; r < row1; r += NW) {
            const uint4* W = (const uint4*)(jb.w + (size_t)r * cols);
            float acc[NB];
            for (int b = 0; b < NB; b++) acc[b] = 0.0f;
            for (int c0 = lane; c0 < nch; c0 += 32 * MV_AH) {
                uint4 w[MV_AH];
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    const int c = c0 + 32 * j;
                    if (c < nch) w[j] = W[c];
                }
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    const int c = c0 + 32 * j;
                    if (c < nch) {
                        float wf[16];
                        wf[0] = (float)((int)(w[j].x << 24) >> 24);  wf[1] = (float)((int)(w[j].x << 16) >> 24);
                        wf[2] = (float)((int)(w[j].x << 8) >> 24);   wf[3] = (float)((int)w[j].x >> 24);
                        wf[4] = (float)((int)(w[j].y << 24) >> 24);  wf[5] = (float)((int)(w[j].y << 16) >> 24);
                        wf[6] = (float)((int)(w[j].y << 8) >> 24);   wf[7] = (float)((int)w[j].y >> 24);
                        wf[8] = (float)((int)(w[j].z << 24) >> 24);  wf[9] = (float)((int)(w[j].z << 16) >> 24);
                        wf[10] = (float)((int)(w[j].z << 8) >> 24);  wf[11] = (float)((int)w[j].z >> 24);
                        wf[12] = (float)((int)(w[j].w << 24) >> 24); wf[13] = (float)((int)(w[j].w << 16) >> 24);
                        wf[14] = (float)((int)(w[j].w << 8) >> 24);  wf[15] = (float)((int)w[j].w >> 24);
                        for (int b = 0; b < NB; b++) {
                            const float4* p = (const float4*)(sh + b * XS + c * MV_CS);
                            float a = 0.0f;
#pragma unroll
                            for (int q = 0; q < 4; q++) {
                                const float4 v = p[q];
                                a += wf[4 * q] * v.x;
                                a += wf[4 * q + 1] * v.y;
                                a += wf[4 * q + 2] * v.z;
                                a += wf[4 * q + 3] * v.w;
                            }
                            acc[b] += a;
                        }
                    }
                }
            }
            const float sc = rs[r];
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) y[(size_t)b * jb.rows + r] = a * sc;
            }
        }
        return;
    }
#endif
    if (jb.kind == 7) {
        const int nch = cols >> 4, CP = nch | 1, XS = 16 * CP;
        const float* col = (const float*)jb.aux1;
        // the inputs times the column field into shared memory, four columns a thread with the loads of every row
        // in flight together (a scalar loop waited out the L2 latency on each column)
        if (((cols | xstride) & 3) == 0 && (((size_t)x | (size_t)col) & 15) == 0) {
            const int c4 = cols >> 2;
            for (int m0 = tid; m0 < c4; m0 += T * MV_SG) {
                float4 cv[MV_SG], xv[MV_SG][NB];
#pragma unroll
                for (int k = 0; k < MV_SG; k++) {
                    const int m = m0 + k * T;
                    if (m < c4) {
                        cv[k] = ((const float4*)col)[m];
#pragma unroll
                        for (int b = 0; b < NB; b++) xv[k][b] = ((const float4*)(x + (size_t)b * xstride))[m];
                    }
                }
#pragma unroll
                for (int k = 0; k < MV_SG; k++) {
                    const int m = m0 + k * T;
                    if (m < c4) {
                        const int i = m * 4;
#pragma unroll
                        for (int b = 0; b < NB; b++) {
                            sh[b * XS + ((i) & 15) * CP + ((i) >> 4)] = xv[k][b].x * cv[k].x;
                            sh[b * XS + ((i + 1) & 15) * CP + ((i + 1) >> 4)] = xv[k][b].y * cv[k].y;
                            sh[b * XS + ((i + 2) & 15) * CP + ((i + 2) >> 4)] = xv[k][b].z * cv[k].z;
                            sh[b * XS + ((i + 3) & 15) * CP + ((i + 3) >> 4)] = xv[k][b].w * cv[k].w;
                        }
                    }
                }
            }
        } else {
            for (int i = tid; i < cols; i += T) {
                const float cv = col[i];
                const int idx = (i & 15) * CP + (i >> 4);
                for (int b = 0; b < NB; b++) sh[b * XS + idx] = x[(size_t)b * xstride + i] * cv;
            }
        }
        __syncthreads();
        const float* rs = (const float*)jb.aux0;
        for (int r = row0 + warp; r < row1; r += NW) {
            const uint4* W = (const uint4*)(jb.w + (size_t)r * cols);
            float acc[NB];
            for (int b = 0; b < NB; b++) acc[b] = 0.0f;
            // MV_AH words a lane in flight at once: one load at a time left the bus idle (each waited out the
            // memory latency before the next began)
            for (int c0 = lane; c0 < nch; c0 += 32 * MV_AH) {
                uint4 w[MV_AH];
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    const int c = c0 + 32 * j;
                    if (c < nch) w[j] = W[c];
                }
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    const int c = c0 + 32 * j;
                    if (c < nch) {
                        float wf[16];
                        wf[0] = (float)((int)(w[j].x << 24) >> 24);  wf[1] = (float)((int)(w[j].x << 16) >> 24);
                        wf[2] = (float)((int)(w[j].x << 8) >> 24);   wf[3] = (float)((int)w[j].x >> 24);
                        wf[4] = (float)((int)(w[j].y << 24) >> 24);  wf[5] = (float)((int)(w[j].y << 16) >> 24);
                        wf[6] = (float)((int)(w[j].y << 8) >> 24);   wf[7] = (float)((int)w[j].y >> 24);
                        wf[8] = (float)((int)(w[j].z << 24) >> 24);  wf[9] = (float)((int)(w[j].z << 16) >> 24);
                        wf[10] = (float)((int)(w[j].z << 8) >> 24);  wf[11] = (float)((int)w[j].z >> 24);
                        wf[12] = (float)((int)(w[j].w << 24) >> 24); wf[13] = (float)((int)(w[j].w << 16) >> 24);
                        wf[14] = (float)((int)(w[j].w << 8) >> 24);  wf[15] = (float)((int)w[j].w >> 24);
                        for (int b = 0; b < NB; b++) {
                            const float* p = sh + b * XS + c;
                            float a = 0.0f;
                            for (int k = 0; k < 16; k++) a += wf[k] * p[k * CP];
                            acc[b] += a;
                        }
                    }
                }
            }
            const float sc = rs[r];
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) y[(size_t)b * jb.rows + r] = a * sc;
            }
        }
    } else {
        if (((cols | xstride) & 3) == 0 && (((size_t)x | (size_t)jb.w) & 15) == 0) {
            const int c4 = cols >> 2;
            for (int m = tid; m < c4; m += T) {
                for (int b = 0; b < NB; b++)
                    *(float4*)(sh + b * cols + m * 4) = ((const float4*)(x + (size_t)b * xstride))[m];
            }
            __syncthreads();
            for (int r = row0 + warp; r < row1; r += NW) {
                const float4* W4 = (const float4*)((const float*)jb.w + (size_t)r * cols);
                float acc[NB];
                for (int b = 0; b < NB; b++) acc[b] = 0.0f;
                for (int c0 = lane; c0 < c4; c0 += 32 * MV_AH) {
                    float4 w[MV_AH];
#pragma unroll
                    for (int j = 0; j < MV_AH; j++) {
                        const int c = c0 + 32 * j;
                        if (c < c4) w[j] = W4[c];
                    }
#pragma unroll
                    for (int j = 0; j < MV_AH; j++) {
                        const int c = c0 + 32 * j;
                        if (c < c4) {
                            const int d = c << 2;
                            for (int b = 0; b < NB; b++) {
                                const float4 xv = *(const float4*)(sh + b * cols + d);
                                acc[b] = fmaf(w[j].x, xv.x, fmaf(w[j].y, xv.y, fmaf(w[j].z, xv.z, fmaf(w[j].w, xv.w, acc[b]))));
                            }
                        }
                    }
                }
                for (int b = 0; b < NB; b++) {
                    float a = acc[b];
                    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                    if (lane == 0) y[(size_t)b * jb.rows + r] = a;
                }
            }
        } else {
            for (int i = tid; i < cols; i += T)
                for (int b = 0; b < NB; b++) sh[b * cols + i] = x[(size_t)b * xstride + i];
            __syncthreads();
            for (int r = row0 + warp; r < row1; r += NW) {
                const float* W = (const float*)jb.w + (size_t)r * cols;
                float acc[NB];
                for (int b = 0; b < NB; b++) acc[b] = 0.0f;
                for (int c = lane; c < cols; c += 32) {
                    const float wv = W[c];
                    for (int b = 0; b < NB; b++) acc[b] += wv * sh[b * cols + c];
                }
                for (int b = 0; b < NB; b++) {
                    float a = acc[b];
                    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                    if (lane == 0) y[(size_t)b * jb.rows + r] = a;
                }
            }
        }
    }
}
#else
#if MV_CONTIG
// Kind 7 of `mvb_t` over rows of up to MV_CMAX columns. A lane's 16 inputs lie side by side (stride MV_CS floats, a phase
// of 128-bit loads on distinct banks): four vector loads a word and row instead of sixteen scalar ones with an address
// multiply each. The weights of a warp's first row are asked for before the wait for the kernels before this one (they
// depend on none of them), and those of its next row before the current one is summed, so the latency of a read is
// waited out once and not once a row. A row's sum is in the order of its words, as before.
template <int NB>
__device__ __forceinline__ void mvb_contig(const MvJob& jb, int row0, int row1, const float* __restrict__ x, int xstride, int cols)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int nch = cols >> 4, XS = nch * MV_CS, c4 = cols >> 2;
    const float* col = (const float*)jb.aux1;
    const float* rs = (const float*)jb.aux0;
    float* y = (float*)jb.y;
    // a lane's words of a row: MV_CMAX / 16 / 32 at the most
    constexpr int AH = MV_CMAX >> 9;
    uint4 w[AH], wn[AH];
    float sc = 0.0f, scn = 0.0f;
    auto ask = [&](uint4* to, float& s, int r) {
        const uint4* W = (const uint4*)(jb.w + (size_t)r * cols);
#pragma unroll
        for (int j = 0; j < AH; j++) {
            const int c = lane + 32 * j;
            if (c < nch) to[j] = W[c];
        }
        s = rs[r];
    };
    int r = row0 + warp;
    if (r < row1) ask(w, sc, r);
    PDL_PRO();
    for (int m0 = tid; m0 < c4; m0 += T * MV_SG) {
        float4 cv[MV_SG], xv[MV_SG][NB];
#pragma unroll
        for (int k = 0; k < MV_SG; k++) {
            const int m = m0 + k * T;
            if (m < c4) {
                cv[k] = ((const float4*)col)[m];
#pragma unroll
                for (int b = 0; b < NB; b++) xv[k][b] = ((const float4*)(x + (size_t)b * xstride))[m];
            }
        }
#pragma unroll
        for (int k = 0; k < MV_SG; k++) {
            const int m = m0 + k * T;
            if (m < c4) {
                const int c = m >> 2, q = (m & 3) * 4;
#pragma unroll
                for (int b = 0; b < NB; b++)
                    *(float4*)(sh + b * XS + c * MV_CS + q) =
                        make_float4(xv[k][b].x * cv[k].x, xv[k][b].y * cv[k].y, xv[k][b].z * cv[k].z, xv[k][b].w * cv[k].w);
            }
        }
    }
    __syncthreads();
    while (r < row1) {
        const int rn = r + NW;
        if (rn < row1) ask(wn, scn, rn);
        float acc[NB];
        for (int b = 0; b < NB; b++) acc[b] = 0.0f;
#pragma unroll
        for (int j = 0; j < AH; j++) {
            const int c = lane + 32 * j;
            if (c < nch) {
                float wf[16];
                q8_dec16(w[j], wf);
                for (int b = 0; b < NB; b++) {
                    const float4* p = (const float4*)(sh + b * XS + c * MV_CS);
                    float a = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float4 v = p[q];
                        a += wf[4 * q] * v.x;
                        a += wf[4 * q + 1] * v.y;
                        a += wf[4 * q + 2] * v.z;
                        a += wf[4 * q + 3] * v.w;
                    }
                    acc[b] += a;
                }
            }
        }
        for (int b = 0; b < NB; b++) {
            float a = acc[b];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) y[(size_t)b * jb.rows + r] = a * sc;
        }
#pragma unroll
        for (int j = 0; j < AH; j++) w[j] = wn[j];
        sc = scn;
        r = rn;
    }
}
#endif

// Up to five matvecs of one input over NB rows: y_j [NB][rows_j] = W_j x.
// x [NB] rows `xstride` apart, `cols` wide. Kind 7 = q8_2f (int8 body, row
// scale aux0, column field aux1), kind 4 = f32, kind 16 = an f16 plane in lane
// order (kind 4's sums at half the bytes), kind 13 = q4tp (`mvb_q4t`, in
// the T4 kernels only: the others keep their registers). A block serves `rpb`
// rows of the job its index falls into; shared memory holds the NB staged inputs.
template <int NB, bool Q, bool T4>
__device__ __forceinline__ void mvb_t(MvJob j0, MvJob j1, MvJob j2, MvJob j3, MvJob j4, int njobs,
                                      const float* __restrict__ x, int xstride, int cols)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int bx = blockIdx.x;
    MvJob jb = j0;
    if (njobs > 1 && bx >= j1.blk0) jb = j1;
    if (njobs > 2 && bx >= j2.blk0) jb = j2;
    if (njobs > 3 && bx >= j3.blk0) jb = j3;
    if (njobs > 4 && bx >= j4.blk0) jb = j4;
    const int row0 = (bx - jb.blk0) * jb.rpb;
    const int row1 = min(row0 + jb.rpb, jb.rows);
    float* y = (float*)jb.y;
#if MV_CONTIG
    if (!Q && jb.kind == 7 && cols <= MV_CMAX && ((cols | xstride) & 3) == 0 && (((size_t)x | (size_t)jb.aux1) & 15) == 0) {
        mvb_contig<NB>(jb, row0, row1, x, xstride, cols);
        return;
    }
#endif
    PDL_PRO();
    if (T4 && jb.kind == 13) {
        mvb_q4t<NB>(jb, row0, row1, x, xstride, cols);
        return;
    }
    if (Q && jb.kind == 7 && ((cols | xstride) & 3) == 0 && (((size_t)x | (size_t)jb.aux1) & 15) == 0) {
        // the int8 path (fast precision): the inputs times the column field are quantized per 16 columns (a lane's
        // word) to int8 with their scale, and a word of weights meets them in four __dp4a
        const int nch = cols >> 4;
        const float* col = (const float*)jb.aux1;
        const float* rs = (const float*)jb.aux0;
        int* xq = (int*)sh;                       // [NB][nch][MQ_G]: four packed ints, the scale
        const int c4 = cols >> 2, tot = NB * c4;
        for (int t = tid; t < tot; t += T) {
            const unsigned am = __activemask();
            const int b = t / c4, m = t - b * c4;
            const float4 cv = ((const float4*)col)[m];
            const float4 xv = ((const float4*)(x + (size_t)b * xstride))[m];
            const float v0 = xv.x * cv.x, v1 = xv.y * cv.y, v2 = xv.z * cv.z, v3 = xv.w * cv.w;
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 2));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            int* dst = xq + ((size_t)b * nch + (m >> 2)) * MQ_G;
            dst[m & 3] = pack4(__float2int_rn(v0 * inv), __float2int_rn(v1 * inv), __float2int_rn(v2 * inv),
                               __float2int_rn(v3 * inv));
            if ((m & 3) == 0) dst[4] = __float_as_int(mx > 0.0f ? mx / 127.0f : 0.0f);
        }
        __syncthreads();
        for (int r = row0 + warp; r < row1; r += NW) {
            const uint4* W = (const uint4*)(jb.w + (size_t)r * cols);
            float acc[NB];
            for (int b = 0; b < NB; b++) acc[b] = 0.0f;
            for (int c0 = lane; c0 < nch; c0 += 32 * MV_AH) {
                uint4 w[MV_AH];
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    const int c = c0 + 32 * j;
                    if (c < nch) w[j] = W[c];
                }
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    const int c = c0 + 32 * j;
                    if (c < nch) {
                        for (int b = 0; b < NB; b++) {
                            const int* g = xq + ((size_t)b * nch + c) * MQ_G;
                            const int4 q = *(const int4*)g;
                            int sacc = __dp4a((int)w[j].x, q.x, 0);
                            sacc = __dp4a((int)w[j].y, q.y, sacc);
                            sacc = __dp4a((int)w[j].z, q.z, sacc);
                            sacc = __dp4a((int)w[j].w, q.w, sacc);
                            acc[b] += __int_as_float(g[4]) * (float)sacc;
                        }
                    }
                }
            }
            const float sc = rs[r];
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) y[(size_t)b * jb.rows + r] = a * sc;
            }
        }
        return;
    }
    if (jb.kind == 7) {
        const int nch = cols >> 4, CP = nch | 1, XS = 16 * CP;
        const float* col = (const float*)jb.aux1;
        // the inputs times the column field into shared memory, four columns a thread with the loads of every row
        // in flight together (a scalar loop waited out the L2 latency on each column)
        if (((cols | xstride) & 3) == 0 && (((size_t)x | (size_t)col) & 15) == 0) {
            const int c4 = cols >> 2;
            for (int m0 = tid; m0 < c4; m0 += T * MV_SG) {
                float4 cv[MV_SG], xv[MV_SG][NB];
#pragma unroll
                for (int k = 0; k < MV_SG; k++) {
                    const int m = m0 + k * T;
                    if (m < c4) {
                        cv[k] = ((const float4*)col)[m];
#pragma unroll
                        for (int b = 0; b < NB; b++) xv[k][b] = ((const float4*)(x + (size_t)b * xstride))[m];
                    }
                }
#pragma unroll
                for (int k = 0; k < MV_SG; k++) {
                    const int m = m0 + k * T;
                    if (m < c4) {
                        const int i = m * 4;
#pragma unroll
                        for (int b = 0; b < NB; b++) {
                            sh[b * XS + ((i) & 15) * CP + ((i) >> 4)] = xv[k][b].x * cv[k].x;
                            sh[b * XS + ((i + 1) & 15) * CP + ((i + 1) >> 4)] = xv[k][b].y * cv[k].y;
                            sh[b * XS + ((i + 2) & 15) * CP + ((i + 2) >> 4)] = xv[k][b].z * cv[k].z;
                            sh[b * XS + ((i + 3) & 15) * CP + ((i + 3) >> 4)] = xv[k][b].w * cv[k].w;
                        }
                    }
                }
            }
        } else {
            for (int i = tid; i < cols; i += T) {
                const float cv = col[i];
                const int idx = (i & 15) * CP + (i >> 4);
                for (int b = 0; b < NB; b++) sh[b * XS + idx] = x[(size_t)b * xstride + i] * cv;
            }
        }
        __syncthreads();
        const float* rs = (const float*)jb.aux0;
        for (int r = row0 + warp; r < row1; r += NW) {
            const uint4* W = (const uint4*)(jb.w + (size_t)r * cols);
            float acc[NB];
            for (int b = 0; b < NB; b++) acc[b] = 0.0f;
            // MV_AH words a lane in flight at once: one load at a time left the bus idle (each waited out the
            // memory latency before the next began)
            for (int c0 = lane; c0 < nch; c0 += 32 * MV_AH) {
                uint4 w[MV_AH];
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    const int c = c0 + 32 * j;
                    if (c < nch) w[j] = W[c];
                }
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    const int c = c0 + 32 * j;
                    if (c < nch) {
                        float wf[16];
                        wf[0] = (float)((int)(w[j].x << 24) >> 24);  wf[1] = (float)((int)(w[j].x << 16) >> 24);
                        wf[2] = (float)((int)(w[j].x << 8) >> 24);   wf[3] = (float)((int)w[j].x >> 24);
                        wf[4] = (float)((int)(w[j].y << 24) >> 24);  wf[5] = (float)((int)(w[j].y << 16) >> 24);
                        wf[6] = (float)((int)(w[j].y << 8) >> 24);   wf[7] = (float)((int)w[j].y >> 24);
                        wf[8] = (float)((int)(w[j].z << 24) >> 24);  wf[9] = (float)((int)(w[j].z << 16) >> 24);
                        wf[10] = (float)((int)(w[j].z << 8) >> 24);  wf[11] = (float)((int)w[j].z >> 24);
                        wf[12] = (float)((int)(w[j].w << 24) >> 24); wf[13] = (float)((int)(w[j].w << 16) >> 24);
                        wf[14] = (float)((int)(w[j].w << 8) >> 24);  wf[15] = (float)((int)w[j].w >> 24);
                        for (int b = 0; b < NB; b++) {
                            const float* p = sh + b * XS + c;
                            float a = 0.0f;
                            for (int k = 0; k < 16; k++) a += wf[k] * p[k * CP];
                            acc[b] += a;
                        }
                    }
                }
            }
            const float sc = rs[r];
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) y[(size_t)b * jb.rows + r] = a * sc;
            }
        }
    } else if (jb.kind == 16) {
        // an f16 plane in lane order (`Build::small_plane`, cols a multiple of 256): 16-byte word j of a row's lane
        // l holds its columns 256 j + l + 32 m, m = 0..7. A lane's columns are kind 4's (l, l + 32, ...), widened
        // exactly and summed in the same order with the same products, so the rows are kind 4's bits; one 16-byte
        // load brings eight of them where kind 4 waits out eight 4-byte ones, at half the bytes.
        if (((cols | xstride) & 3) == 0 && ((size_t)x & 15) == 0) {
            const int c4 = cols >> 2;
            for (int m0 = tid; m0 < c4; m0 += T * MV_SG) {
                float4 xv[MV_SG][NB];
#pragma unroll
                for (int k = 0; k < MV_SG; k++) {
                    const int m = m0 + k * T;
                    if (m < c4) {
#pragma unroll
                        for (int b = 0; b < NB; b++) xv[k][b] = ((const float4*)(x + (size_t)b * xstride))[m];
                    }
                }
#pragma unroll
                for (int k = 0; k < MV_SG; k++) {
                    const int m = m0 + k * T;
                    if (m < c4) {
#pragma unroll
                        for (int b = 0; b < NB; b++) *(float4*)(sh + b * cols + m * 4) = xv[k][b];
                    }
                }
            }
        } else {
            for (int i = tid; i < cols; i += T)
                for (int b = 0; b < NB; b++) sh[b * cols + i] = x[(size_t)b * xstride + i];
        }
        __syncthreads();
        const int nw = cols >> 8;
        for (int r = row0 + warp; r < row1; r += NW) {
            const uint4* W = (const uint4*)(jb.w + (size_t)r * cols * 2) + lane;
            float acc[NB];
            for (int b = 0; b < NB; b++) acc[b] = 0.0f;
            for (int j0 = 0; j0 < nw; j0 += MV_AH) {
                uint4 w[MV_AH];
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    if (j0 + j < nw) w[j] = W[(size_t)(j0 + j) * 32];
                }
#pragma unroll
                for (int j = 0; j < MV_AH; j++) {
                    if (j0 + j < nw) {
                        float wf[8];
                        wf[0] = h2f((u16)w[j].x); wf[1] = h2f((u16)(w[j].x >> 16));
                        wf[2] = h2f((u16)w[j].y); wf[3] = h2f((u16)(w[j].y >> 16));
                        wf[4] = h2f((u16)w[j].z); wf[5] = h2f((u16)(w[j].z >> 16));
                        wf[6] = h2f((u16)w[j].w); wf[7] = h2f((u16)(w[j].w >> 16));
                        const float* p = sh + (j0 + j) * 256 + lane;
                        for (int b = 0; b < NB; b++) {
#pragma unroll
                            for (int m = 0; m < 8; m++) acc[b] += wf[m] * p[b * cols + 32 * m];
                        }
                    }
                }
            }
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) y[(size_t)b * jb.rows + r] = a;
            }
        }
    } else {
        for (int i = tid; i < cols; i += T)
            for (int b = 0; b < NB; b++) sh[b * cols + i] = x[(size_t)b * xstride + i];
        __syncthreads();
        for (int r = row0 + warp; r < row1; r += NW) {
            const float* W = (const float*)jb.w + (size_t)r * cols;
            float acc[NB];
            for (int b = 0; b < NB; b++) acc[b] = 0.0f;
            for (int c = lane; c < cols; c += 32) {
                const float wv = W[c];
                for (int b = 0; b < NB; b++) acc[b] += wv * sh[b * cols + c];
            }
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) y[(size_t)b * jb.rows + r] = a;
            }
        }
    }
}
#endif

// The 16 bytes of a word of a wt row as floats: eight f16 or four f32.
__device__ __forceinline__ void wt_dec(const uint4 w, int half, float* wf) {
    if (half) {
        wf[0] = h2f((u16)w.x); wf[1] = h2f((u16)(w.x >> 16));
        wf[2] = h2f((u16)w.y); wf[3] = h2f((u16)(w.y >> 16));
        wf[4] = h2f((u16)w.z); wf[5] = h2f((u16)(w.z >> 16));
        wf[6] = h2f((u16)w.w); wf[7] = h2f((u16)(w.w >> 16));
    } else {
        wf[0] = __int_as_float((int)w.x); wf[1] = __int_as_float((int)w.y);
        wf[2] = __int_as_float((int)w.z); wf[3] = __int_as_float((int)w.w);
    }
}
// Its dot with staged values `st` apart.
__device__ __forceinline__ float wt_acc(const float* wf, const float* p, int st, int half) {
    float a = wf[0] * p[0] + wf[1] * p[st] + wf[2] * p[2 * st] + wf[3] * p[3 * st];
    if (half) a += wf[4] * p[4 * st] + wf[5] * p[5 * st] + wf[6] * p[6 * st] + wf[7] * p[7 * st];
    return a;
}

// Words a lane reads ahead of their use: the loads are in flight together,
// where one load a step would wait out the memory latency each time.
#ifndef Q4_AHEAD
#define Q4_AHEAD 8
#endif

// The low-rank middle of a gated residual over NB rows, by column chunks:
// part [chunk][NB][R] = <W[r][chunk], x[b][chunk]>, W [R][Wd] (wt). Grid
// (ceil(R / warps), ceil(Wd / cw)): a block stages its chunk of the NB inputs
// and gives a warp to each of its rows, 16 bytes a lane a load. `q4_hc_up*`
// sums the chunks.
template <int NB>
__device__ __forceinline__ void hc_di_t(const void* __restrict__ Wp, const float* __restrict__ x,
                                        float* __restrict__ part, int R, int Wd, int cw, int half,
                                        float* __restrict__ low, float* __restrict__ iw, u32* tick, int lr, int hc)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int c0 = blockIdx.y * cw, cn = min(cw, Wd - c0);
    const int ps = half ? 3 : 2, per = 1 << ps, nl = cn >> ps, CP = nl | 1, XS = per * CP;
    PDL_PRO();
    const int r = blockIdx.x * NW + warp;
    const uint4* W = (const uint4*)((const char*)Wp + ((u64)(r < R ? r : 0) * Wd + c0) * (half ? 2 : 4));
    // this row's first batch of words is requested before the inputs are staged (it does not depend on them)
    uint4 w[Q4_AHEAD];
    if (r < R) {
#pragma unroll
        for (int k = 0; k < Q4_AHEAD; k++) {
            const int c = lane + 32 * k;
            if (c < nl) w[k] = W[c];
        }
    }
    if (((cn | Wd | c0) & 3) == 0) {
        // the inputs four at a time, every load of a thread in flight before its stores
        const int c4 = cn >> 2, tot = NB * c4;
        for (int m0 = tid; m0 < tot; m0 += T * 4) {
            float4 v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int m = m0 + k * T;
                if (m < tot) {
                    const int b = m / c4, q = m - b * c4;
                    v[k] = ((const float4*)(x + (u64)b * Wd + c0))[q];
                }
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int m = m0 + k * T;
                if (m < tot) {
                    const int b = m / c4, i = (m - b * c4) * 4;
                    sh[b * XS + ((i) & (per - 1)) * CP + ((i) >> ps)] = v[k].x;
                    sh[b * XS + ((i + 1) & (per - 1)) * CP + ((i + 1) >> ps)] = v[k].y;
                    sh[b * XS + ((i + 2) & (per - 1)) * CP + ((i + 2) >> ps)] = v[k].z;
                    sh[b * XS + ((i + 3) & (per - 1)) * CP + ((i + 3) >> ps)] = v[k].w;
                }
            }
        }
    } else {
        for (int i = tid; i < cn; i += T) {
            const int idx = (i & (per - 1)) * CP + (i >> ps);
            for (int b = 0; b < NB; b++) sh[b * XS + idx] = x[(u64)b * Wd + c0 + i];
        }
    }
    __syncthreads();
    if (r < R) {
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
    for (int c1 = lane; c1 < nl; c1 += 32 * Q4_AHEAD) {
        if (c1 != lane) {
            for (int k = 0; k < Q4_AHEAD; k++) {
                const int c = c1 + 32 * k;
                if (c < nl) w[k] = W[c];
            }
        }
        for (int k = 0; k < Q4_AHEAD; k++) {
            const int c = c1 + 32 * k;
            if (c < nl) {
                float wf[8];
                wt_dec(w[k], half, wf);
                for (int b = 0; b < NB; b++) acc[b] += wt_acc(wf, sh + b * XS + c, CP, half);
            }
        }
    }
    for (int b = 0; b < NB; b++) {
        float a = acc[b];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) part[((u64)blockIdx.y * NB + b) * R + r] = a;
    }
    }
    // the last chunk block of these rows sums the chunks (in order) and applies the nonlinearity:
    // low [NB][R] = silu(sum / hc) for the first `lr` rows, iw [NB][R - lr] = 2 sigmoid(sum / hc) for the rest
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = (int)(atomicAdd(tick + blockIdx.x, 1u) == gridDim.y - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) tick[blockIdx.x] = 0u;
    for (int i = tid; i < NB * NW; i += T) {
        const int b = i / NW, rr = blockIdx.x * NW + (i - b * NW);
        if (rr >= R) continue;
        float pv[32];
#pragma unroll
        for (int ch = 0; ch < 32; ch++) pv[ch] = ch < (int)gridDim.y ? __ldcg(part + ((u64)ch * NB + b) * R + rr) : 0.0f;
        float a = 0.0f;
#pragma unroll
        for (int ch = 0; ch < 32; ch++) if (ch < (int)gridDim.y) a += pv[ch];
        const float v = a / (float)hc;
        if (rr < lr) low[(u64)b * R + rr] = silu_f(v);
        else iw[(u64)b * (R - lr) + (rr - lr)] = 2.0f * sigm(v);
    }
}

// The fold of a gated residual over NB rows, a warp per output dim d. First
// the chunk sums of `q4_hc_di*`: v = sum / hc, the first `lr` rows as
// silu(v) into shared memory, the rest as iw [NB][R - lr] = 2 sigmoid(v)
// (block 0). Then folded[b][d] = sum over streams s of
// sigmoid(<W[s * hid + d], low[b]>) * normed[b][s][d] / hc, W [hc * hid][lr]
// (wt).
template <int NB>
__device__ __forceinline__ void hc_up_t(const void* __restrict__ Wp, const float* __restrict__ part,
                                        float* __restrict__ iw, const float* __restrict__ normed,
                                        float* __restrict__ folded, void* __restrict__ foldedh,
                                        int hid, int hc, int lr, int R, int nch, int half)
{ (void)iw; (void)nch;
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int ps = half ? 3 : 2, per = 1 << ps, nl = lr >> ps, CP = nl | 1, XS = per * CP;
    // `part` is the low vector now: silu(sum / hc), summed by the last block of q4_hc_di*
    for (int i = tid; i < NB * lr; i += T) {
        const int b = i / lr, c = i - b * lr;
        sh[b * XS + (c & (per - 1)) * CP + (c >> ps)] = part[(u64)b * R + c];
    }
    __syncthreads();
    const int d = blockIdx.x * NW + warp;
    if (d >= hid) return;
    const u64 rowb = (u64)lr * (half ? 2 : 4);
    // the words of the hc rows of this d in one sequence: stream s, word it
    const int nit = (nl + 31) >> 5, nq = hc * nit;
    float f[NB], acc[NB];
    for (int b = 0; b < NB; b++) { f[b] = 0.0f; acc[b] = 0.0f; }
    for (int q0 = 0; q0 < nq; q0 += Q4_AHEAD) {
        uint4 w[Q4_AHEAD];
        for (int k = 0; k < Q4_AHEAD; k++) {
            const int q = q0 + k;
            if (q < nq) {
                const int s = q / nit, c = lane + 32 * (q - s * nit);
                if (c < nl) w[k] = ((const uint4*)((const char*)Wp + ((u64)s * hid + d) * rowb))[c];
            }
        }
        for (int k = 0; k < Q4_AHEAD; k++) {
            const int q = q0 + k;
            if (q >= nq) break;
            const int s = q / nit, it = q - s * nit, c = lane + 32 * it;
            if (c < nl) {
                float wf[8];
                wt_dec(w[k], half, wf);
                for (int b = 0; b < NB; b++) acc[b] += wt_acc(wf, sh + b * XS + c, CP, half);
            }
            if (it == nit - 1) {
                for (int b = 0; b < NB; b++) {
                    float a = acc[b];
                    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                    if (lane == 0) f[b] += sigm(a) * normed[((u64)b * hc + s) * hid + d] / (float)hc;
                    acc[b] = 0.0f;
                }
            }
        }
    }
    if (lane == 0) {
        for (int b = 0; b < NB; b++) {
            folded[(u64)b * hid + d] = f[b];
            if (foldedh) stf(foldedh, (u64)b * hid + d, f[b], half);
        }
    }
}

#if Q4_V100
// The fold of a gated residual with four streams, all four at once: lane group s = lane / 8 takes stream s, its
// eight lanes the row's words (nl <= 48), so a d is one load a lane, a three-step sum within the group and a
// two-step sum over the streams (q4_hc_up* walked the streams one after another, each with a full warp sum).
template <int NB>
__device__ __forceinline__ void hc_up4_t(const void* __restrict__ Wp, const float* __restrict__ low,
                                         const float* __restrict__ normed, float* __restrict__ folded,
                                         void* __restrict__ foldedh, int hid, int lr, int R, int half)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int ps = half ? 3 : 2, per = 1 << ps, nl = lr >> ps, CP = nl | 1, XS = per * CP;
    const int s = lane >> 3, l8 = lane & 7;
    const int d = blockIdx.x * NW + warp;
    const bool ok = d < hid;
    const u64 rowb = (u64)lr * (half ? 2 : 4);
    const uint4* W = (const uint4*)((const char*)Wp + ((u64)s * hid + (ok ? d : 0)) * rowb);
    uint4 w[6];
    float nv[NB];
    if (ok) {
#pragma unroll
        for (int k = 0; k < 6; k++)
            if (l8 + 8 * k < nl) w[k] = W[l8 + 8 * k];
        for (int b = 0; b < NB; b++) nv[b] = normed[((u64)b * 4 + s) * hid + d];
    }
    if ((lr & 3) == 0) {
        const int c4 = lr >> 2, tot = NB * c4;
        for (int m0 = tid; m0 < tot; m0 += T * 4) {
            float4 v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int m = m0 + k * T;
                if (m < tot) {
                    const int b = m / c4, q = m - b * c4;
                    v[k] = ((const float4*)(low + (u64)b * R))[q];
                }
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int m = m0 + k * T;
                if (m < tot) {
                    const int b = m / c4, i = (m - b * c4) * 4;
                    sh[b * XS + ((i) & (per - 1)) * CP + ((i) >> ps)] = v[k].x;
                    sh[b * XS + ((i + 1) & (per - 1)) * CP + ((i + 1) >> ps)] = v[k].y;
                    sh[b * XS + ((i + 2) & (per - 1)) * CP + ((i + 2) >> ps)] = v[k].z;
                    sh[b * XS + ((i + 3) & (per - 1)) * CP + ((i + 3) >> ps)] = v[k].w;
                }
            }
        }
    } else {
        for (int i = tid; i < NB * lr; i += T) {
            const int b = i / lr, c = i - b * lr;
            sh[b * XS + (c & (per - 1)) * CP + (c >> ps)] = low[(u64)b * R + c];
        }
    }
    __syncthreads();
    if (!ok) return;
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; k++) {
        if (l8 + 8 * k < nl) {
            float wf[8];
            wt_dec(w[k], half, wf);
            for (int b = 0; b < NB; b++) acc[b] += wt_acc(wf, sh + b * XS + l8 + 8 * k, CP, half);
        }
    }
    for (int b = 0; b < NB; b++) {
        float a = acc[b];
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        float f = sigm(a) * nv[b] / 4.0f;
        f += __shfl_xor_sync(0xffffffffu, f, 8);
        f += __shfl_xor_sync(0xffffffffu, f, 16);
        if (lane == 0) {
            folded[(u64)b * hid + d] = f;
            if (foldedh) stf(foldedh, (u64)b * hid + d, f, half);
        }
    }
}
#else
// The fold of a gated residual with four streams, all four at once: lane group s = lane / 8 takes stream s, its
// eight lanes the row's words (nl <= 48), so a d is one load a lane, a three-step sum within the group and a
// two-step sum over the streams (q4_hc_up* walked the streams one after another, each with a full warp sum).
template <int NB>
__device__ __forceinline__ void hc_up4_t(const void* __restrict__ Wp, const float* __restrict__ low,
                                         const float* __restrict__ normed, float* __restrict__ folded,
                                         void* __restrict__ foldedh, int hid, int lr, int R, int half)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int ps = half ? 3 : 2, per = 1 << ps, nl = lr >> ps, CP = nl | 1, XS = per * CP;
    const int s = lane >> 3, l8 = lane & 7;
    const int d = blockIdx.x * NW + warp;
    const bool ok = d < hid;
    const u64 rowb = (u64)lr * (half ? 2 : 4);
    const uint4* W = (const uint4*)((const char*)Wp + ((u64)s * hid + (ok ? d : 0)) * rowb);
    uint4 w[6];
    float nv[NB];
    if (ok) {
#pragma unroll
        for (int k = 0; k < 6; k++)
            if (l8 + 8 * k < nl) w[k] = W[l8 + 8 * k];
        for (int b = 0; b < NB; b++) nv[b] = normed[((u64)b * 4 + s) * hid + d];
    }
    for (int i = tid; i < NB * lr; i += T) {
        const int b = i / lr, c = i - b * lr;
        sh[b * XS + (c & (per - 1)) * CP + (c >> ps)] = low[(u64)b * R + c];
    }
    __syncthreads();
    if (!ok) return;
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; k++) {
        if (l8 + 8 * k < nl) {
            float wf[8];
            wt_dec(w[k], half, wf);
            for (int b = 0; b < NB; b++) acc[b] += wt_acc(wf, sh + b * XS + l8 + 8 * k, CP, half);
        }
    }
    for (int b = 0; b < NB; b++) {
        float a = acc[b];
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        float f = sigm(a) * nv[b] / 4.0f;
        f += __shfl_xor_sync(0xffffffffu, f, 8);
        f += __shfl_xor_sync(0xffffffffu, f, 16);
        if (lane == 0) {
            folded[(u64)b * hid + d] = f;
            if (foldedh) stf(foldedh, (u64)b * hid + d, f, half);
        }
    }
}
#endif

// The wave launches of the small path's mix (`CMF_QWEN_HC_WAVE`, on by default): the kernels below compute what
// q4_hc_di* / q4_hc_up4_* (and q4_hc_dq* / q4_hc_uq4_* on q8 rows) compute, to the bit, on a grid the host sizes from
// the blocks the card holds at once. Those launches give a warp one row (one d) and size the grid by the rows: 119
// blocks of 512 threads for the down kernel of a 35B mix and 128 for the up kernel, which an L4's 58 SMs run in more
// than one wave, each a load latency of its own (the q8 pair measured 130 and 165 GB/s where the trunk's matvecs reach
// 250). Here a warp walks several rows with the next round of its words in flight while one is summed, so a grid of
// one wave still covers the matrix and keeps the bus busy. HC_WW / HC_UW: the words a lane holds a round in the down /
// up kernels (twice each: the round being summed and the one in flight).
#ifndef HC_WW
#define HC_WW 3
#endif
#ifndef HC_UW
#define HC_UW 2
#endif

// A round of a row's words: words c + st j (j < K) of W that lie below n.
template <int K>
__device__ __forceinline__ void hc_ld(uint4* w, const uint4* __restrict__ W, int c, int st, int n) {
#pragma unroll
    for (int j = 0; j < K; j++)
        if (c + st * j < n) w[j] = LDW(W + c + st * j);
}

// hc_di_t in one wave. Grid (G, nch): block (g, ch) stages chunk ch of the inputs once, and its warps take the rows
// g + G k (k = warp, warp + NW, ...), so the rows (the inject rows among them) spread evenly over the groups. A
// (row, chunk) sum is hc_di_t's to the bit (the same lane takes the same words in the same order, the same warp sum);
// only the schedule differs. The last chunk block of a group sums the chunks in order as hc_di_t does. The host keeps
// G at most the tick words and nch at most 32.
template <int NB>
__device__ __forceinline__ void hc_dw_t(const void* __restrict__ Wp, const float* __restrict__ x,
                                        float* __restrict__ part, int R, int Wd, int cw, int half,
                                        float* __restrict__ low, float* __restrict__ iw, u32* tick, int lr, int hc)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int G = gridDim.x, g = blockIdx.x;
    const int c0 = blockIdx.y * cw, cn = min(cw, Wd - c0);
    const int ps = half ? 3 : 2, per = 1 << ps, nl = cn >> ps, CP = nl | 1, XS = per * CP;
    const u64 rowb = (u64)Wd * (half ? 2 : 4);
    const char* W0 = (const char*)Wp + (u64)c0 * (half ? 2 : 4);
    // the rounds of a row (a lane's words lane + 32 j below nl, HC_WW at a time) and the step to a warp's next row
    const int nr = ((nl + 31) / 32 + HC_WW - 1) / HC_WW, step = G * NW;
    // the first round of this warp's first row is requested before the wait and the staging: the weights depend on
    // neither
    int r = g + G * warp, rd = 0;
    uint4 wc[HC_WW], wn[HC_WW];
    if (r < R) hc_ld<HC_WW>(wc, (const uint4*)(W0 + (u64)r * rowb), lane, 32, nl);
    PDL_PRO();
    if (((cn | Wd | c0) & 3) == 0) {
        // the inputs four at a time, every load of a thread in flight before its stores
        const int c4 = cn >> 2, tot = NB * c4;
        for (int m0 = tid; m0 < tot; m0 += T * 4) {
            float4 v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int m = m0 + k * T;
                if (m < tot) {
                    const int b = m / c4, q = m - b * c4;
                    v[k] = ((const float4*)(x + (u64)b * Wd + c0))[q];
                }
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int m = m0 + k * T;
                if (m < tot) {
                    const int b = m / c4, i = (m - b * c4) * 4;
                    sh[b * XS + ((i) & (per - 1)) * CP + ((i) >> ps)] = v[k].x;
                    sh[b * XS + ((i + 1) & (per - 1)) * CP + ((i + 1) >> ps)] = v[k].y;
                    sh[b * XS + ((i + 2) & (per - 1)) * CP + ((i + 2) >> ps)] = v[k].z;
                    sh[b * XS + ((i + 3) & (per - 1)) * CP + ((i + 3) >> ps)] = v[k].w;
                }
            }
        }
    } else {
        for (int i = tid; i < cn; i += T) {
            const int idx = (i & (per - 1)) * CP + (i >> ps);
            for (int b = 0; b < NB; b++) sh[b * XS + idx] = x[(u64)b * Wd + c0 + i];
        }
    }
    __syncthreads();
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
    while (r < R) {
        // the next round (this row's next, or the first of the warp's next row) goes out before this one is summed
        int rn = r, rdn = rd + 1;
        if (rdn == nr) {
            rn = r + step;
            rdn = 0;
        }
        if (rn < R) hc_ld<HC_WW>(wn, (const uint4*)(W0 + (u64)rn * rowb), lane + 32 * HC_WW * rdn, 32, nl);
#pragma unroll
        for (int j = 0; j < HC_WW; j++) {
            const int c = lane + 32 * (HC_WW * rd + j);
            if (c < nl) {
                float wf[8];
                wt_dec(wc[j], half, wf);
                for (int b = 0; b < NB; b++) acc[b] += wt_acc(wf, sh + b * XS + c, CP, half);
            }
        }
        if (rdn == 0) {
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) part[((u64)blockIdx.y * NB + b) * R + r] = a;
                acc[b] = 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < HC_WW; j++) wc[j] = wn[j];
        r = rn;
        rd = rdn;
    }
    // the last chunk block of this group sums the chunks of its rows (in order) and applies the nonlinearity, as
    // hc_di_t does for its row block
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = (int)(atomicAdd(tick + g, 1u) == gridDim.y - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) tick[g] = 0u;
    const int K = (R - g + G - 1) / G;
    for (int i = tid; i < NB * K; i += T) {
        const int b = i / K, rr = g + G * (i - b * K);
        float pv[32];
#pragma unroll
        for (int ch = 0; ch < 32; ch++) pv[ch] = ch < (int)gridDim.y ? __ldcg(part + ((u64)ch * NB + b) * R + rr) : 0.0f;
        float a = 0.0f;
#pragma unroll
        for (int ch = 0; ch < 32; ch++) if (ch < (int)gridDim.y) a += pv[ch];
        const float v = a / (float)hc;
        if (rr < lr) low[(u64)b * R + rr] = silu_f(v);
        else iw[(u64)b * (R - lr) + (rr - lr)] = 2.0f * sigm(v);
    }
}

// hc_up4_t in one wave: block x takes an even share [d0, d1) of the d (the host sizes the grid so every block is
// resident at once), its warps the d = d0 + warp, d0 + warp + NW, ..., a round of HC_UW words a lane in flight while
// the one before is summed. A d's fold is hc_up4_t's to the bit (the same lanes, words, order and sums).
template <int NB>
__device__ __forceinline__ void hc_uw4_t(const void* __restrict__ Wp, const float* __restrict__ low,
                                         const float* __restrict__ normed, float* __restrict__ folded,
                                         void* __restrict__ foldedh, int hid, int lr, int R, int half)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int ps = half ? 3 : 2, per = 1 << ps, nl = lr >> ps, CP = nl | 1, XS = per * CP;
    const int s = lane >> 3, l8 = lane & 7;
    const int d0 = (int)((u64)blockIdx.x * hid / gridDim.x), d1 = (int)((u64)(blockIdx.x + 1) * hid / gridDim.x);
    const u64 rowb = (u64)lr * (half ? 2 : 4);
    const char* W0 = (const char*)Wp + (u64)s * hid * rowb;
    // the rounds of a d: a lane's words l8 + 8 j below nl, HC_UW at a time
    const int nr = ((nl + 7) / 8 + HC_UW - 1) / HC_UW;
    // the first round of this warp's first d goes out before the wait (the weights do not depend on the kernels
    // before)
    int d = d0 + warp, rd = 0;
    uint4 wc[HC_UW], wn[HC_UW];
    if (d < d1) hc_ld<HC_UW>(wc, (const uint4*)(W0 + (u64)d * rowb), l8, 8, nl);
    PDL_PRO();
    float nv[NB], nvn[NB];
    for (int b = 0; b < NB; b++) {
        nv[b] = d < d1 ? normed[((u64)b * 4 + s) * hid + d] : 0.0f;
        nvn[b] = 0.0f;
    }
    for (int i = tid; i < NB * lr; i += T) {
        const int b = i / lr, c = i - b * lr;
        sh[b * XS + (c & (per - 1)) * CP + (c >> ps)] = low[(u64)b * R + c];
    }
    __syncthreads();
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
    while (d < d1) {
        // the next round (this d's next, or the first of the warp's next d) goes out before this one is summed
        int dn = d, rdn = rd + 1;
        if (rdn == nr) {
            dn = d + NW;
            rdn = 0;
        }
        if (dn < d1) {
            hc_ld<HC_UW>(wn, (const uint4*)(W0 + (u64)dn * rowb), l8 + 8 * HC_UW * rdn, 8, nl);
            if (rdn == 0)
                for (int b = 0; b < NB; b++) nvn[b] = normed[((u64)b * 4 + s) * hid + dn];
        }
#pragma unroll
        for (int j = 0; j < HC_UW; j++) {
            const int c = l8 + 8 * (HC_UW * rd + j);
            if (c < nl) {
                float wf[8];
                wt_dec(wc[j], half, wf);
                for (int b = 0; b < NB; b++) acc[b] += wt_acc(wf, sh + b * XS + c, CP, half);
            }
        }
        if (rdn == 0) {
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                a += __shfl_xor_sync(0xffffffffu, a, 4);
                a += __shfl_xor_sync(0xffffffffu, a, 2);
                a += __shfl_xor_sync(0xffffffffu, a, 1);
                float f = sigm(a) * nv[b] / 4.0f;
                f += __shfl_xor_sync(0xffffffffu, f, 8);
                f += __shfl_xor_sync(0xffffffffu, f, 16);
                if (lane == 0) {
                    folded[(u64)b * hid + d] = f;
                    if (foldedh) stf(foldedh, (u64)b * hid + d, f, half);
                }
                acc[b] = 0.0f;
                nv[b] = nvn[b];
            }
        }
#pragma unroll
        for (int j = 0; j < HC_UW; j++) wc[j] = wn[j];
        d = dn;
        rd = rdn;
    }
}

#define Q4_SMALL(NB) \
    extern "C" __global__ void q4_mvb##NB(MvJob j0, MvJob j1, MvJob j2, MvJob j3, MvJob j4, int njobs, \
                                          const float* __restrict__ x, int xstride, int cols) \
    { mvb_t<NB, false, false>(j0, j1, j2, j3, j4, njobs, x, xstride, cols); } \
    extern "C" __global__ void q4_mvq##NB(MvJob j0, MvJob j1, MvJob j2, MvJob j3, MvJob j4, int njobs, \
                                          const float* __restrict__ x, int xstride, int cols) \
    { mvb_t<NB, true, false>(j0, j1, j2, j3, j4, njobs, x, xstride, cols); } \
    extern "C" __global__ void q4_mvt##NB(MvJob j0, MvJob j1, MvJob j2, MvJob j3, MvJob j4, int njobs, \
                                          const float* __restrict__ x, int xstride, int cols) \
    { mvb_t<NB, false, true>(j0, j1, j2, j3, j4, njobs, x, xstride, cols); } \
    extern "C" __global__ void q4_hc_di##NB(const void* __restrict__ Wp, const float* __restrict__ x, \
                                            float* __restrict__ part, int R, int Wd, int cw, int half, \
                                            float* __restrict__ low, float* __restrict__ iw, u32* tick, int lr, int hc) \
    { hc_di_t<NB>(Wp, x, part, R, Wd, cw, half, low, iw, tick, lr, hc); } \
    extern "C" __global__ void q4_hc_up##NB(const void* __restrict__ Wp, const float* __restrict__ part, \
                                            float* __restrict__ iw, const float* __restrict__ normed, \
                                            float* __restrict__ folded, void* __restrict__ foldedh, \
                                            int hid, int hc, int lr, int R, int nch, int half) \
    { PDL_PRO(); hc_up_t<NB>(Wp, part, iw, normed, folded, foldedh, hid, hc, lr, R, nch, half); } \
    extern "C" __global__ void q4_hc_up4_##NB(const void* __restrict__ Wp, const float* __restrict__ low, \
                                              const float* __restrict__ normed, float* __restrict__ folded, \
                                              void* __restrict__ foldedh, int hid, int lr, int R, int half) \
    { PDL_PRO(); hc_up4_t<NB>(Wp, low, normed, folded, foldedh, hid, lr, R, half); } \
    extern "C" __global__ void q4_hc_dw##NB(const void* __restrict__ Wp, const float* __restrict__ x, \
                                            float* __restrict__ part, int R, int Wd, int cw, int half, \
                                            float* __restrict__ low, float* __restrict__ iw, u32* tick, int lr, int hc) \
    { hc_dw_t<NB>(Wp, x, part, R, Wd, cw, half, low, iw, tick, lr, hc); } \
    extern "C" __global__ void q4_hc_uw4_##NB(const void* __restrict__ Wp, const float* __restrict__ low, \
                                              const float* __restrict__ normed, float* __restrict__ folded, \
                                              void* __restrict__ foldedh, int hid, int lr, int R, int half) \
    { hc_uw4_t<NB>(Wp, low, normed, folded, foldedh, hid, lr, R, half); }
Q4_SMALL(1) Q4_SMALL(2) Q4_SMALL(3) Q4_SMALL(4) Q4_SMALL(5) Q4_SMALL(6) Q4_SMALL(7) Q4_SMALL(8)

// ---------------------------------------------------------------- tensor-core small path (CMF_QWEN_MV_TC)
// q4_mvh<NB>: `q4_mvb*`'s launches with the kind-7 (q8_2f) jobs on the TF32 tensor cores (mma m16n8k8): the int8
// weights exact as f32, the inputs times the column field rounded to TF32, the sums in f32. The f32 kernels stage
// every input row in shared memory and read it once a weight, which binds a window of eight rows to the shared
// memory's bandwidth (a quarter of the card's); here a weight is read once and meets the eight rows in one product.
// A warp takes 16 rows over a share of the columns: the job's `rpb` (16, 32, 64 or 128) makes rpb/16 row groups of
// a block, and the 8 / (rpb/16) warps of a group split the columns, their shares summed in a fixed order. A row's
// result therefore does not depend on how many rows the window has. Each k of an mma is a column of the thread's
// own 16-byte word: thread (g, t) holds rows g and g+8 at columns 16t..16t+15 of a 64-column step, and its mma j
// takes the columns 16t+2j and 16t+2j+1 as the k's t and t+4 (the inputs in the same order), so a weight word is
// one 128-bit load and no shuffle. Other kinds in the launch run the f32 code on their own blocks.
#ifndef MH_D
#define MH_D 2
#endif
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ u32 tf32_rna(float v) {
    u32 r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}
// What rounding `v` to `r = tf32_rna(v)` left, as TF32 itself: r and it together hold 22 of the 24 bits of v (MV_LO).
__device__ __forceinline__ u32 tf32_lo(float v, u32 r) { return tf32_rna(v - __uint_as_float(r)); }
#ifndef MV_LO
#define MV_LO 0
#endif
__device__ __forceinline__ void mma_tf32(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#ifndef FAST_UNITS
#define FAST_UNITS 0
#endif
__device__ __forceinline__ u32 mvh_f16x2(float lo, float hi) {
    u32 r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void mma_f16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Row-major f16 matrix (kind 17) on f16 tensor cores (m16n8k16, 32-column steps, 0 dynamic SMEM).
template <int NB>
__device__ __forceinline__ void mvh_f16(const MvJob& jb, int bx, const float* __restrict__ x, int xstride, int cols)
{
    __shared__ float red[8][4][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = (bx - jb.blk0) * jb.rpb;
    const int rg = jb.rpb >> 4, ks = 8 / rg;
    const int grp = warp / ks, kw = warp - grp * ks;
    const int g = lane >> 2, t = lane & 3;
    const int nstep = cols >> 5;
    const int s0 = (int)((long long)nstep * kw / ks), s1 = (int)((long long)nstep * (kw + 1) / ks);
    const int ra = row0 + 16 * grp + g, rb = ra + 8;
    const int last = jb.rows - 1;
    const uint4* Wa = (const uint4*)(jb.w + ((size_t)min(ra, last) * cols * 2)) + t;
    const uint4* Wb = (const uint4*)(jb.w + ((size_t)min(rb, last) * cols * 2)) + t;
    const float4* xp = (const float4*)(x + (size_t)min(g, NB - 1) * xstride) + 2 * t;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 wa[MH_D], wb[MH_D];
#pragma unroll
    for (int d = 0; d < MH_D; d++) {
        if (s0 + d < s1) {
            wa[d] = __ldcs(Wa + 4 * (s0 + d));
            wb[d] = __ldcs(Wb + 4 * (s0 + d));
        }
    }
    PDL_PRO();
    for (int sb = s0; sb < s1; sb += MH_D) {
#pragma unroll
        for (int d = 0; d < MH_D; d++) {
            const int s = sb + d;
            if (s < s1) {
                const uint4 w0 = wa[d], w1 = wb[d];
                if (s + MH_D < s1) {
                    wa[d] = __ldcs(Wa + 4 * (s + MH_D));
                    wb[d] = __ldcs(Wb + 4 * (s + MH_D));
                }
                u32 b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
                if (g < NB) {
                    const float4 x0 = xp[8 * s], x1 = xp[8 * s + 1];
                    b0 = mvh_f16x2(x0.x, x0.y);
                    b1 = mvh_f16x2(x0.z, x0.w);
                    b2 = mvh_f16x2(x1.x, x1.y);
                    b3 = mvh_f16x2(x1.z, x1.w);
                }
                mma_f16(c, w0.x, w1.x, w0.z, w1.z, b0, b2);
                mma_f16(c, w0.y, w1.y, w0.w, w1.w, b1, b3);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][i][lane] = c[i];
    __syncthreads();
    float* y = (float*)jb.y;
    for (int o = tid; o < rg * 16 * NB; o += blockDim.x) {
        const int gq = o / (16 * NB), rem = o - gq * 16 * NB, i = rem / NB, n = rem - i * NB;
        const int r = row0 + 16 * gq + i;
        if (r < jb.rows) {
            const int ln = (i & 7) * 4 + (n >> 1), ri = (i >> 3) * 2 + (n & 1);
            float a = 0.0f;
            for (int k = 0; k < ks; k++) a += red[gq * ks + k][ri][ln];
            y[(size_t)n * jb.rows + r] = a;
        }
    }
}
template <int NB>
__device__ __forceinline__ void mvh_q8(const MvJob& jb, int bx, const float* __restrict__ x, int xstride, int cols)
{
    __shared__ float red[8][4][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = (bx - jb.blk0) * jb.rpb;
    const int rg = jb.rpb >> 4, ks = 8 / rg;
    const int grp = warp / ks, kw = warp - grp * ks;
    const int g = lane >> 2, t = lane & 3;
    const int nstep = cols >> 6;
    const int s0 = (int)((long long)nstep * kw / ks), s1 = (int)((long long)nstep * (kw + 1) / ks);
    const int ra = row0 + 16 * grp + g, rb = ra + 8;
    const int last = jb.rows - 1;
    const uint4* Wa = (const uint4*)(jb.w + (size_t)min(ra, last) * cols + 16 * t);
    const uint4* Wb = (const uint4*)(jb.w + (size_t)min(rb, last) * cols + 16 * t);
    const float4* cp = (const float4*)((const float*)jb.aux1 + 16 * t);
    const float4* xp = (const float4*)(x + (size_t)min(g, NB - 1) * xstride + 16 * t);
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f}, cl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // MH_D steps of weights in flight; the first ones go out before the wait for the kernels before this one
    uint4 wa[MH_D], wb[MH_D];
#pragma unroll
    for (int d = 0; d < MH_D; d++) {
        if (s0 + d < s1) {
            wa[d] = __ldcs(Wa + 4 * (s0 + d));
            wb[d] = __ldcs(Wb + 4 * (s0 + d));
        }
    }
    const int gf = tid / (16 * NB), rf = row0 + 16 * gf + (tid - gf * 16 * NB) / NB;
    const float rs0 = tid < rg * 16 * NB && rf < jb.rows ? __ldcs((const float*)jb.aux0 + rf) : 0.0f;
    PDL_PRO();
    for (int sb = s0; sb < s1; sb += MH_D) {
#pragma unroll
        for (int d = 0; d < MH_D; d++) {
            const int s = sb + d;
            if (s < s1) {
                float xb[16];
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const float4 cv = cp[16 * s + q];
                    const float4 xv = g < NB ? xp[16 * s + q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    xb[4 * q] = xv.x * cv.x;
                    xb[4 * q + 1] = xv.y * cv.y;
                    xb[4 * q + 2] = xv.z * cv.z;
                    xb[4 * q + 3] = xv.w * cv.w;
                }
                float fa[16], fb[16];
                q8_dec16(wa[d], fa);
                q8_dec16(wb[d], fb);
                if (s + MH_D < s1) {
                    wa[d] = __ldcs(Wa + 4 * (s + MH_D));
                    wb[d] = __ldcs(Wb + 4 * (s + MH_D));
                }
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const u32 a0 = __float_as_uint(fa[2 * j]), a1 = __float_as_uint(fb[2 * j]), a2 = __float_as_uint(fa[2 * j + 1]), a3 = __float_as_uint(fb[2 * j + 1]);
                    const u32 h0 = tf32_rna(xb[2 * j]), h1 = tf32_rna(xb[2 * j + 1]);
                    mma_tf32(c, a0, a1, a2, a3, h0, h1);
                    if (MV_LO) mma_tf32(cl, a0, a1, a2, a3, tf32_lo(xb[2 * j], h0), tf32_lo(xb[2 * j + 1], h1));
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][i][lane] = MV_LO ? c[i] + cl[i] : c[i];
    __syncthreads();
    const float* rs = (const float*)jb.aux0;
    float* y = (float*)jb.y;
    // output (row group, row i of its 16, input n): lane (i & 7) * 4 + n / 2, register (i >> 3) * 2 + n % 2
    for (int o = tid; o < rg * 16 * NB; o += blockDim.x) {
        const int gq = o / (16 * NB), rem = o - gq * 16 * NB, i = rem / NB, n = rem - i * NB;
        const int r = row0 + 16 * gq + i;
        if (r < jb.rows) {
            const int ln = (i & 7) * 4 + (n >> 1), ri = (i >> 3) * 2 + (n & 1);
            float a = 0.0f;
            for (int k = 0; k < ks; k++) a += red[gq * ks + k][ri][ln];
            y[(size_t)n * jb.rows + r] = a *
                (o == tid ? rs0 : rs[r]);
        }
    }
}
#elif Q4_V100
#define MV84_ROW(lane, i) ((((lane) & 1) | (((lane) >> 4) << 2)) + (((i) & 2) ? 2 : 0))
#define MV84_COL(lane, i) (((lane) & 2) + ((i) & 1) + (((i) & 4) ? 4 : 0))
__device__ __forceinline__ u32 mv84_s8x2_h2(u32 packed2) {
    // Low two bytes of packed2 -> exact FP16 pair via bias 1024.0 (0x6400) - 1152.0 (0x6480).
    const u32 lo = (packed2 & 0xFFu) ^ 0x80u;
    const u32 hi = ((packed2 >> 8) & 0xFFu) ^ 0x80u;
    const u32 biased = (lo | (hi << 16)) | 0x64006400u;
    u32 out;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(biased), "r"(0x64806480u));
    return out;
}
__device__ __forceinline__ u32 mv84_f2h2(float lo, float hi) {
    return (u32)f2h(lo) | ((u32)f2h(hi) << 16);
}
__device__ __forceinline__ void mv84_mma(float* c, u32 a0, u32 a1, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
// Volta (sm_70) FP16 Tensor Core batched q8_2f matvec (0 dynamic SMEM, 4-quadpair K-split).
// `cols` must be a multiple of 64; `xstride` a multiple of 4; `x` and `col` 16-byte aligned.
template <int NB>
__device__ __forceinline__ void mvh_q8_v100(const MvJob& jb, int bx, const float* __restrict__ x, int xstride, int cols)
{
    __shared__ float red[8][16][NB];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = (bx - jb.blk0) * jb.rpb;
    const int rg = jb.rpb >> 4, ks = 8 / rg;
    const int grp = warp / ks, kw = warp - grp * ks;
    const int qp = (lane >> 2) & 3;
    const int q = (lane & 3) | ((lane >> 4) << 2);
    const int nstep = cols >> 6;
    const int s0 = (int)((long long)nstep * kw / ks), s1 = (int)((long long)nstep * (kw + 1) / ks);
    const int last = jb.rows - 1;
    const int r0a = min(row0 + 16 * grp + q, last);
    const int r0b = min(row0 + 16 * grp + 8 + q, last);
    const uint4* Wa = (const uint4*)(jb.w + (size_t)r0a * cols) + qp;
    const uint4* Wb = (const uint4*)(jb.w + (size_t)r0b * cols) + qp;
    const float4* cp = (const float4*)((const float*)jb.aux1) + 4 * qp;
    const float4* xp = (q < NB) ? ((const float4*)(x + (size_t)q * xstride) + 4 * qp) : nullptr;

    float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float c1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int s = s0; s < s1; s++) {
        const uint4 wa = __ldcs(Wa + 4 * s);
        const uint4 wb = __ldcs(Wb + 4 * s);
        float xb[16];
        float mx = 0.f;
        if (xp) {
#pragma unroll
            for (int t = 0; t < 4; t++) {
                const float4 cv = cp[16 * s + t];
                const float4 xv = xp[16 * s + t];
                xb[4 * t + 0] = xv.x * cv.x;
                xb[4 * t + 1] = xv.y * cv.y;
                xb[4 * t + 2] = xv.z * cv.z;
                xb[4 * t + 3] = xv.w * cv.w;
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(xb[4 * t + 0]), fabsf(xb[4 * t + 1])),
                                     fmaxf(fabsf(xb[4 * t + 2]), fabsf(xb[4 * t + 3]))));
            }
        }
        // Reduce amax across the 8 tokens q=0..7 inside the same quadpair qp (lanes with same qp).
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const float inv_x = mx > 0.f ? (32768.0f / mx) : 0.f;
        const float xsc = mx > 0.f ? (mx * (1.0f / 32768.0f)) : 0.f;
        float t0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float t1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const u32 wav[4] = {wa.x, wa.y, wa.z, wa.w};
        const u32 wbv[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int o = 0; o < 4; o++) {
            const u32 a00 = mv84_s8x2_h2(wav[o]);
            const u32 a01 = mv84_s8x2_h2(wav[o] >> 16);
            const u32 a10 = mv84_s8x2_h2(wbv[o]);
            const u32 a11 = mv84_s8x2_h2(wbv[o] >> 16);
            const u32 b0 = xp ? mv84_f2h2(xb[4 * o + 0] * inv_x, xb[4 * o + 1] * inv_x) : 0u;
            const u32 b1 = xp ? mv84_f2h2(xb[4 * o + 2] * inv_x, xb[4 * o + 3] * inv_x) : 0u;
            mv84_mma(t0, a00, a01, b0, b1);
            mv84_mma(t1, a10, a11, b0, b1);
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            c0[i] = fmaf(xsc, t0[i], c0[i]);
            c1[i] = fmaf(xsc, t1[i], c1[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        c0[i] += __shfl_xor_sync(0xffffffffu, c0[i], 4);
        c0[i] += __shfl_xor_sync(0xffffffffu, c0[i], 8);
        c1[i] += __shfl_xor_sync(0xffffffffu, c1[i], 4);
        c1[i] += __shfl_xor_sync(0xffffffffu, c1[i], 8);
    }
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int col_n = MV84_COL(lane, i);
            if (col_n < NB) {
                red[warp][MV84_ROW(lane, i)][col_n] = c0[i];
                red[warp][8 + MV84_ROW(lane, i)][col_n] = c1[i];
            }
        }
    }
    __syncthreads();
    const float* rs = (const float*)jb.aux0;
    float* y = (float*)jb.y;
    for (int o = tid; o < rg * 16 * NB; o += blockDim.x) {
        const int gq = o / (16 * NB), rem = o - gq * 16 * NB, i = rem / NB, n = rem - i * NB;
        const int r = row0 + 16 * gq + i;
        if (r < jb.rows) {
            float a = 0.0f;
            for (int k = 0; k < ks; k++) a += red[gq * ks + k][i][n];
            y[(size_t)n * jb.rows + r] = a * rs[r];
        }
    }
}
// A small f32 plane beside the q8_2f jobs of a launch (the GDN's 64 gate rows): a block a row, its columns over all
// 256 threads. On their own the rows were eight blocks of a second launch, a warp a row, 28 us of latency a layer.
template <int NB>
__device__ __forceinline__ void mvh_f32_v100(const MvJob& jb, int bx, const float* __restrict__ x, int xstride, int cols)
{
    __shared__ float part[8][NB];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c4 = cols >> 2;
    const int row = bx - jb.blk0;
    if (row >= jb.rows) return;
    const float4* W = (const float4*)((const float*)jb.w + (size_t)row * cols);
    const float4* xp = (const float4*)x;
    const int xs = xstride >> 2;
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
    for (int c0 = tid; c0 < c4; c0 += 512) {
        const int c1 = c0 + 256;
        const bool two = c1 < c4;
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 w0 = LDW(W + c0), w1 = two ? LDW(W + c1) : z;
        float4 x0[NB], x1[NB];
#pragma unroll
        for (int b = 0; b < NB; b++) {
            x0[b] = xp[(size_t)b * xs + c0];
            x1[b] = two ? xp[(size_t)b * xs + c1] : z;
        }
#pragma unroll
        for (int b = 0; b < NB; b++) {
            acc[b] = fmaf(w0.x, x0[b].x, fmaf(w0.y, x0[b].y, fmaf(w0.z, x0[b].z, fmaf(w0.w, x0[b].w, acc[b]))));
            acc[b] = fmaf(w1.x, x1[b].x, fmaf(w1.y, x1[b].y, fmaf(w1.z, x1[b].z, fmaf(w1.w, x1[b].w, acc[b]))));
        }
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
        float a = acc[b];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) part[warp][b] = a;
    }
    __syncthreads();
    if (tid < NB) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k++) a += part[k][tid];
        ((float*)jb.y)[(size_t)tid * jb.rows + row] = a;
    }
}
#endif
template <int NB>
__device__ __forceinline__ void mvh_t(MvJob j0, MvJob j1, MvJob j2, MvJob j3, MvJob j4, int njobs,
                                      const float* __restrict__ x, int xstride, int cols)
{
#if __CUDA_ARCH__ >= 800
    const int bx = blockIdx.x;
    MvJob jb = j0;
    if (njobs > 1 && bx >= j1.blk0) jb = j1;
    if (njobs > 2 && bx >= j2.blk0) jb = j2;
    if (njobs > 3 && bx >= j3.blk0) jb = j3;
    if (njobs > 4 && bx >= j4.blk0) jb = j4;
    if (jb.kind == 7 && (cols & 63) == 0) {
        mvh_q8<NB>(jb, bx, x, xstride, cols);
        return;
    }
    if (jb.kind == 17 && (cols & 63) == 0) {
        mvh_f16<NB>(jb, bx, x, xstride, cols);
        return;
    }
#elif Q4_V100
    const int bx = blockIdx.x;
    MvJob jb = j0;
    if (njobs > 1 && bx >= j1.blk0) jb = j1;
    if (njobs > 2 && bx >= j2.blk0) jb = j2;
    if (njobs > 3 && bx >= j3.blk0) jb = j3;
    if (njobs > 4 && bx >= j4.blk0) jb = j4;
    if (jb.kind == 7 && (cols & 63) == 0 && ((xstride & 3) == 0) && (((size_t)x | (size_t)jb.aux1) & 15) == 0) {
        mvh_q8_v100<NB>(jb, bx, x, xstride, cols);
        return;
    }
    if (jb.kind == 4) {
        // the host sends it here only with `cols` and `xstride` multiples of 4, `x` 16-byte aligned, a row a block
        mvh_f32_v100<NB>(jb, bx, x, xstride, cols);
        return;
    }
#endif
    mvb_t<NB, false, false>(j0, j1, j2, j3, j4, njobs, x, xstride, cols);
}

// Exact-f32-input row-major f16 router matvec: one 128-thread block per output row, nb <= 8.
extern "C" __global__ void __launch_bounds__(128) q4_router_f16(const uint4* __restrict__ W, const float* __restrict__ x,
                                                                 float* __restrict__ y, int rows, int cols, int nb)
{ PDL_PRO();
    __shared__ float red[4][8];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wpr = cols >> 3;
    if (row >= rows) return;
    const uint4* Wr = W + (u64)row * wpr;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = tid; k < wpr; k += 128) {
        const uint4 w = __ldcs(Wr + k);
        const float wf[8] = {
            h2f((u16)w.x), h2f((u16)(w.x >> 16)), h2f((u16)w.y), h2f((u16)(w.y >> 16)),
            h2f((u16)w.z), h2f((u16)(w.z >> 16)), h2f((u16)w.w), h2f((u16)(w.w >> 16))
        };
        for (int t = 0; t < nb; t++) {
            const float4* xb = (const float4*)(x + (u64)t * cols) + 2 * k;
            const float4 x0 = xb[0], x1 = xb[1];
            acc[t] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w
                    + wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w;
        }
    }
    for (int t = 0; t < nb; t++) {
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) red[warp][t] = a;
    }
    __syncthreads();
    if (warp == 0 && lane < nb) {
        y[(u64)lane * rows + row] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
    }
}
// q4_hc_dqh<NB> / q4_hc_uqh4_<NB> (`CMF_QWEN_HC_TC=1`): the q8 hyper-connection mix of up to eight rows on the TF32
// tensor cores, as q4_mvh does the trunk's matvecs. The down mix: grid (lr / 16 + (R > lr), nch), a block 16 q8 rows
// over a chunk of cw columns, its 8 warps splitting the chunk's 64-column steps; the inject rows (R - lr, a wt plane)
// are the last tile's, summed by FMA. The chunks meet in the last block of a tile (in order), which applies the
// nonlinearity as hc_dqw_t does. The up mix: grid hid / 16, a block the 16 d's of its tile in the four streams (a
// warp a stream and half of lr), the four sigmoids folded in stream order. A row's result does not depend on the
// other rows of the launch.
#if __CUDA_ARCH__ >= 800
template <int NB>
__device__ __forceinline__ void hc_dqh_t(const u8* __restrict__ Wq, const float* __restrict__ rs,
                                         const float* __restrict__ col, const void* __restrict__ Wi,
                                         const float* __restrict__ x, float* __restrict__ part, int R, int lr, int Wd,
                                         int cw, int half, float* __restrict__ low, float* __restrict__ iw, u32* tick,
                                         int hc)
{
    __shared__ float red[8][4][32];
    __shared__ float ired[8][8];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tile = blockIdx.x, ntq = lr >> 4;
    const int c0 = blockIdx.y * cw, cn = min(cw, Wd - c0);
    if (tile < ntq) {
        const int g = lane >> 2, t = lane & 3;
        const int nstep = cn >> 6;
        const int s0 = nstep * warp / 8, s1 = nstep * (warp + 1) / 8;
        const int ra = 16 * tile + g, rb = ra + 8;
        const uint4* Wa = (const uint4*)(Wq + (u64)ra * Wd + c0 + 16 * t);
        const uint4* Wb = (const uint4*)(Wq + (u64)rb * Wd + c0 + 16 * t);
        const float4* cp = (const float4*)(col + c0 + 16 * t);
        const float4* xp = (const float4*)(x + (u64)min(g, NB - 1) * Wd + c0 + 16 * t);
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint4 wa[MH_D], wb[MH_D];
#pragma unroll
        for (int d = 0; d < MH_D; d++) {
            if (s0 + d < s1) {
                wa[d] = __ldcs(Wa + 4 * (s0 + d));
                wb[d] = __ldcs(Wb + 4 * (s0 + d));
            }
        }
        const float rs0 = tid < 16 * NB ? __ldcs(rs + 16 * tile + tid / NB) : 0.0f;
        PDL_PRO();
        for (int sb = s0; sb < s1; sb += MH_D) {
#pragma unroll
            for (int d = 0; d < MH_D; d++) {
                const int st = sb + d;
                if (st < s1) {
                    float xb[16];
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float4 cv = cp[16 * st + q];
                        const float4 xv = g < NB ? xp[16 * st + q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        xb[4 * q] = xv.x * cv.x;
                        xb[4 * q + 1] = xv.y * cv.y;
                        xb[4 * q + 2] = xv.z * cv.z;
                        xb[4 * q + 3] = xv.w * cv.w;
                    }
                    float fa[16], fb[16];
                    q8_dec16(wa[d], fa);
                    q8_dec16(wb[d], fb);
                    if (st + MH_D < s1) {
                        wa[d] = __ldcs(Wa + 4 * (st + MH_D));
                        wb[d] = __ldcs(Wb + 4 * (st + MH_D));
                    }
#pragma unroll
                    for (int j = 0; j < 8; j++)
                        mma_tf32(c, __float_as_uint(fa[2 * j]), __float_as_uint(fb[2 * j]), __float_as_uint(fa[2 * j + 1]),
                                 __float_as_uint(fb[2 * j + 1]), tf32_rna(xb[2 * j]), tf32_rna(xb[2 * j + 1]));
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][i][lane] = c[i];
        __syncthreads();
        for (int o = tid; o < 16 * NB; o += blockDim.x) {
            const int i = o / NB, n = o - i * NB;
            const int ln = (i & 7) * 4 + (n >> 1), ri = (i >> 3) * 2 + (n & 1);
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k++) a += red[k][ri][ln];
            part[((u64)blockIdx.y * NB + n) * R + 16 * tile + i] = a *
                (o == tid ? rs0 : rs[16 * tile + i]);
        }
    } else {
        // the inject rows: a warp a row (as far as 8), its lanes over the chunk's columns, the NB rows' sums
        PDL_PRO();
        const int ni = R - lr;
        if (warp < ni) {
            float acc[NB];
#pragma unroll
            for (int b = 0; b < NB; b++) acc[b] = 0.0f;
            if (half && ((c0 | cn | Wd) & 7) == 0 && (((size_t)x | (size_t)Wi) & 15) == 0) {
                const uint4* wp = (const uint4*)((const u16*)Wi + (u64)warp * Wd + c0);
                for (int cc = lane; cc < (cn >> 3); cc += 32) {
                    const uint4 wv = wp[cc];
                    const float w[8] = {
                        h2f((u16)wv.x), h2f((u16)(wv.x >> 16)), h2f((u16)wv.y), h2f((u16)(wv.y >> 16)),
                        h2f((u16)wv.z), h2f((u16)(wv.z >> 16)), h2f((u16)wv.w), h2f((u16)(wv.w >> 16))
                    };
#pragma unroll
                    for (int b = 0; b < NB; b++) {
                        const float4* xb = (const float4*)(x + (u64)b * Wd + c0) + 2 * cc;
                        const float4 x0 = xb[0], x1 = xb[1];
                        acc[b] += w[0] * x0.x + w[1] * x0.y + w[2] * x0.z + w[3] * x0.w
                                + w[4] * x1.x + w[5] * x1.y + w[6] * x1.z + w[7] * x1.w;
                    }
                }
            } else {
                for (int cc = lane; cc < cn; cc += 32) {
                    const float w = ldf(Wi, (u64)warp * Wd + c0 + cc, half);
#pragma unroll
                    for (int b = 0; b < NB; b++) acc[b] += w * x[(u64)b * Wd + c0 + cc];
                }
            }
#pragma unroll
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) part[((u64)blockIdx.y * NB + b) * R + lr + warp] = a;
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = (int)(atomicAdd(tick + tile, 1u) == gridDim.y - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) tick[tile] = 0u;
    const int r0 = tile < ntq ? 16 * tile : lr, nr = tile < ntq ? 16 : R - lr;
    for (int i = tid; i < NB * nr; i += blockDim.x) {
        const int b = i / nr, rr = r0 + (i - b * nr);
        float a = 0.0f;
        for (int ch = 0; ch < (int)gridDim.y; ch++) a += __ldcg(part + ((u64)ch * NB + b) * R + rr);
        const float v = a / (float)hc;
        if (rr < lr) low[(u64)b * R + rr] = silu_f(v);
        else iw[(u64)b * (R - lr) + (rr - lr)] = 2.0f * sigm(v);
    }
    (void)ired;
}

template <int NB>
__device__ __forceinline__ void hc_uqh4_t(const u8* __restrict__ Wq, const float* __restrict__ rs,
                                          const float* __restrict__ col, const float* __restrict__ low,
                                          const float* __restrict__ normed, float* __restrict__ folded,
                                          void* __restrict__ foldedh, int hid, int lr, int R, int half)
{
    __shared__ float red[8][4][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int sm = warp & 3, kh = warp >> 2;
    const int nstep = lr >> 6;
    const int s0 = nstep * kh / 2, s1 = nstep * (kh + 1) / 2;
    const int d0 = 16 * blockIdx.x;
    const u64 ra = (u64)sm * hid + d0 + g, rb = ra + 8;
    const uint4* Wa = (const uint4*)(Wq + ra * lr + 16 * t);
    const uint4* Wb = (const uint4*)(Wq + rb * lr + 16 * t);
    const float4* cp = (const float4*)(col + 16 * t);
    const float4* xp = (const float4*)(low + (u64)min(g, NB - 1) * R + 16 * t);
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 wa[MH_D], wb[MH_D];
#pragma unroll
    for (int d = 0; d < MH_D; d++) {
        if (s0 + d < s1) {
            wa[d] = __ldcs(Wa + 4 * (s0 + d));
            wb[d] = __ldcs(Wb + 4 * (s0 + d));
        }
    }
    // the row scales and the four streams' values of this thread's first output row
    const int of = tid / NB, df = d0 + of;
    const bool mine = tid < 16 * NB && df < hid;
    float rq[4] = {0.0f, 0.0f, 0.0f, 0.0f}, nq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int q = 0; q < 4; q++) if (mine) rq[q] = __ldcs(rs + (u64)q * hid + df);
    PDL_PRO();
#pragma unroll
    for (int q = 0; q < 4; q++) if (mine) nq[q] = normed[((u64)(tid - of * NB) * 4 + q) * hid + df];
    for (int sb = s0; sb < s1; sb += MH_D) {
#pragma unroll
        for (int d = 0; d < MH_D; d++) {
            const int st = sb + d;
            if (st < s1) {
                float xb[16];
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const float4 cv = cp[16 * st + q];
                    const float4 xv = g < NB ? xp[16 * st + q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    xb[4 * q] = xv.x * cv.x;
                    xb[4 * q + 1] = xv.y * cv.y;
                    xb[4 * q + 2] = xv.z * cv.z;
                    xb[4 * q + 3] = xv.w * cv.w;
                }
                float fa[16], fb[16];
                q8_dec16(wa[d], fa);
                q8_dec16(wb[d], fb);
                if (st + MH_D < s1) {
                    wa[d] = __ldcs(Wa + 4 * (st + MH_D));
                    wb[d] = __ldcs(Wb + 4 * (st + MH_D));
                }
#pragma unroll
                for (int j = 0; j < 8; j++)
                    mma_tf32(c, __float_as_uint(fa[2 * j]), __float_as_uint(fb[2 * j]), __float_as_uint(fa[2 * j + 1]),
                             __float_as_uint(fb[2 * j + 1]), tf32_rna(xb[2 * j]), tf32_rna(xb[2 * j + 1]));
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][i][lane] = c[i];
    __syncthreads();
    for (int o = tid; o < 16 * NB; o += blockDim.x) {
        const int i = o / NB, n = o - i * NB, d = d0 + i;
        if (d < hid) {
            const int ln = (i & 7) * 4 + (n >> 1), ri = (i >> 3) * 2 + (n & 1);
            float f = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float a = red[q][ri][ln] + red[q + 4][ri][ln];
                const bool f0 = o == tid;
                f += sigm(a * (f0 ? rq[q] : rs[(u64)q * hid + d])) * (f0 ? nq[q] : normed[((u64)n * 4 + q) * hid + d]) / 4.0f;
            }
            folded[(u64)n * hid + d] = f;
            if (foldedh) stf(foldedh, (u64)n * hid + d, f, half);
        }
    }
}
#endif
#define Q4_HCH(NB) \
    extern "C" __global__ void __launch_bounds__(256) q4_hc_dqh##NB(const u8* __restrict__ Wq, const float* __restrict__ rs, \
                                             const float* __restrict__ col, const void* __restrict__ Wi, \
                                             const float* __restrict__ x, float* __restrict__ part, int R, int lr, \
                                             int Wd, int cw, int half, float* __restrict__ low, \
                                             float* __restrict__ iw, u32* tick, int hc) \
    { HCH_BODY(hc_dqh_t<NB>(Wq, rs, col, Wi, x, part, R, lr, Wd, cw, half, low, iw, tick, hc)) } \
    extern "C" __global__ void __launch_bounds__(256) q4_hc_uqh4_##NB(const u8* __restrict__ Wq, const float* __restrict__ rs, \
                                               const float* __restrict__ col, const float* __restrict__ low, \
                                               const float* __restrict__ normed, float* __restrict__ folded, \
                                               void* __restrict__ foldedh, int hid, int lr, int R, int half) \
    { HCH_BODY(hc_uqh4_t<NB>(Wq, rs, col, low, normed, folded, foldedh, hid, lr, R, half)) }
#if __CUDA_ARCH__ >= 800
#define HCH_BODY(call) call;
#else
#define HCH_BODY(call) PDL_PRO();
#endif
Q4_HCH(1) Q4_HCH(2) Q4_HCH(3) Q4_HCH(4) Q4_HCH(5) Q4_HCH(6) Q4_HCH(7) Q4_HCH(8)

// ---------------------------------------------------------------- the q8 mix in two launches (CMF_QWEN_HC2)
// q4_hc_nd<NB> then q4_hc_uf<NB> do what q4_grms_inj4, q4_hc_dqh<NB> and q4_hc_uqh4_<NB> do, for windows of up to eight
// rows. The mix was three launches with two more trips through the L2 inside the second (its column chunks met by an
// atomic counter). Here a block of the down mix takes 16 rows over one whole stream: the stream's own columns give its
// norm on the way, so the scale 1 / rms goes onto the sums instead of the inputs, and the four streams' parts meet in
// the fold, which reads them together. Everything older than the kernel before (weights, scales, gains, the streams)
// is read before the wait; the block just computed and the parts are all that is read after it.
// part: [stream][row][R] sums, then [stream][row] 1 / rms, then [stream][row] the inject weight the block came in with.
// The order of rounding differs from the three-launch form (the scale after the sum), nothing else.
#if __CUDA_ARCH__ >= 800
template <int NB>
__device__ __forceinline__ void hc_nd_t(const u8* __restrict__ Wq, const float* __restrict__ rs,
                                        const float* __restrict__ col, const u16* __restrict__ Wi,
                                        const float* __restrict__ x, const float* __restrict__ blk,
                                        const float* __restrict__ iw, const float* __restrict__ w,
                                        float* __restrict__ part, int R, int lr, int Wd, int hid, float eps)
{
    __shared__ float red[8][4][32];
    __shared__ float sq[8][8];
    __shared__ float gain[2048];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tile = blockIdx.x, s = blockIdx.y, ntq = lr >> 4, c0 = s * hid;
    float* tail = part + (u64)4 * NB * R;
    if (tile < ntq) {
        const int g = lane >> 2, t = lane & 3, i0 = tid / NB, n0 = tid - i0 * NB;
        const bool on = g < NB, out = tid < 16 * NB;
        const int ra = 16 * tile + g, rb = ra + 8;
        const uint4* Wa = (const uint4*)(Wq + (u64)ra * Wd + c0) + 16 * warp + t;
        const uint4* Wb = (const uint4*)(Wq + (u64)rb * Wd + c0) + 16 * warp + t;
        const float4* xp = (const float4*)(x + (u64)(on ? g : 0) * Wd + c0) + 64 * warp + 4 * t;
        const float4* bp = (const float4*)(blk + (u64)(on ? g : 0) * hid) + 64 * warp + 4 * t;
        uint4 wa[4], wb[4];
        float4 xv[4][4], bv[4][4];
#pragma unroll
        for (int st = 0; st < 4; st++) {
            wa[st] = __ldcs(Wa + 4 * st);
            wb[st] = __ldcs(Wb + 4 * st);
        }
#pragma unroll
        for (int st = 0; st < 4; st++)
#pragma unroll
            for (int q = 0; q < 4; q++) xv[st][q] = blk && on ? xp[16 * st + q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int at = 256 * k + tid;
            const float4 cv = ((const float4*)(col + c0))[at], wv = ((const float4*)(w + c0))[at];
            ((float4*)gain)[at] = make_float4((1.0f + wv.x) * cv.x, (1.0f + wv.y) * cv.y, (1.0f + wv.z) * cv.z, (1.0f + wv.w) * cv.w);
        }
        const float a = blk && on ? iw[g * 4 + s] : 0.0f, ao = blk && out ? iw[n0 * 4 + s] : 0.0f;
        const float rs0 = out ? __ldcs(rs + 16 * tile + i0) : 0.0f;
        __syncthreads();
        PDL_PRO();
#pragma unroll
        for (int st = 0; st < 4; st++)
#pragma unroll
            for (int q = 0; q < 4; q++) bv[st][q] = blk && on ? bp[16 * st + q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        // no block to land: the launch right before may be the streams' own writer
        if (!blk && on) {
#pragma unroll
            for (int st = 0; st < 4; st++)
#pragma unroll
                for (int q = 0; q < 4; q++) xv[st][q] = xp[16 * st + q];
        }
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ss = 0.0f;
        const float4* gp = (const float4*)gain + 64 * warp + 4 * t;
#pragma unroll
        for (int st = 0; st < 4; st++) {
            float xb[16];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 gv = gp[16 * st + q], x4 = xv[st][q], b4 = bv[st][q];
                const float v0 = x4.x + a * b4.x, v1 = x4.y + a * b4.y, v2 = x4.z + a * b4.z, v3 = x4.w + a * b4.w;
                ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                xb[4 * q] = v0 * gv.x;
                xb[4 * q + 1] = v1 * gv.y;
                xb[4 * q + 2] = v2 * gv.z;
                xb[4 * q + 3] = v3 * gv.w;
            }
            float fa[16], fb[16];
            q8_dec16(wa[st], fa);
            q8_dec16(wb[st], fb);
#pragma unroll
            for (int j = 0; j < 8; j++)
                mma_tf32(c, __float_as_uint(fa[2 * j]), __float_as_uint(fb[2 * j]), __float_as_uint(fa[2 * j + 1]),
                         __float_as_uint(fb[2 * j + 1]), tf32_rna(xb[2 * j]), tf32_rna(xb[2 * j + 1]));
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (t == 0) sq[warp][g] = ss;
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][i][lane] = c[i];
        __syncthreads();
        if (out) {
            const int ln = (i0 & 7) * 4 + (n0 >> 1), ri = (i0 >> 3) * 2 + (n0 & 1);
            float sum = 0.0f, s2 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k++) { sum += red[k][ri][ln]; s2 += sq[k][n0]; }
            const float inv = 1.0f / sqrtf(s2 / (float)hid + eps);
            part[((u64)s * NB + n0) * R + 16 * tile + i0] = sum * rs0 * inv;
            if (tile == 0 && i0 == 0) {
                tail[s * NB + n0] = inv;
                tail[(4 + s) * NB + n0] = ao;
            }
        }
    } else {
        // the inject rows (R - lr <= 4, an f16 plane): a thread eight columns of every row
        const int ni = R - lr;
        uint4 wv[4];
        float4 x0[NB], x1[NB];
        float a[NB];
#pragma unroll
        for (int j = 0; j < 4; j++) wv[j] = j < ni ? __ldcs((const uint4*)(Wi + (u64)j * Wd + c0) + tid) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int n = 0; n < NB; n++) {
            x0[n] = blk ? ((const float4*)(x + (u64)n * Wd + c0))[2 * tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            x1[n] = blk ? ((const float4*)(x + (u64)n * Wd + c0))[2 * tid + 1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            a[n] = blk ? iw[n * 4 + s] : 0.0f;
        }
        const float4 w0 = ((const float4*)(w + c0))[2 * tid], w1 = ((const float4*)(w + c0))[2 * tid + 1];
        PDL_PRO();
        float acc[5][NB];
        float f[4][8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            f[j][0] = h2f((u16)wv[j].x) * (1.0f + w0.x); f[j][1] = h2f((u16)(wv[j].x >> 16)) * (1.0f + w0.y);
            f[j][2] = h2f((u16)wv[j].y) * (1.0f + w0.z); f[j][3] = h2f((u16)(wv[j].y >> 16)) * (1.0f + w0.w);
            f[j][4] = h2f((u16)wv[j].z) * (1.0f + w1.x); f[j][5] = h2f((u16)(wv[j].z >> 16)) * (1.0f + w1.y);
            f[j][6] = h2f((u16)wv[j].w) * (1.0f + w1.z); f[j][7] = h2f((u16)(wv[j].w >> 16)) * (1.0f + w1.w);
        }
        float4 b0[NB], b1[NB];
#pragma unroll
        for (int n = 0; n < NB; n++) {
            b0[n] = blk ? ((const float4*)(blk + (u64)n * hid))[2 * tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            b1[n] = blk ? ((const float4*)(blk + (u64)n * hid))[2 * tid + 1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (!blk) {
                x0[n] = ((const float4*)(x + (u64)n * Wd + c0))[2 * tid];
                x1[n] = ((const float4*)(x + (u64)n * Wd + c0))[2 * tid + 1];
            }
        }
#pragma unroll
        for (int n = 0; n < NB; n++) {
            const float v[8] = {x0[n].x + a[n] * b0[n].x, x0[n].y + a[n] * b0[n].y, x0[n].z + a[n] * b0[n].z, x0[n].w + a[n] * b0[n].w,
                                x1[n].x + a[n] * b1[n].x, x1[n].y + a[n] * b1[n].y, x1[n].z + a[n] * b1[n].z, x1[n].w + a[n] * b1[n].w};
#pragma unroll
            for (int j = 0; j < 5; j++) {
                float t = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k++) t += v[k] * (j < 4 ? f[j][k] : v[k]);
                acc[j][n] = wsum(t);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int n = 0; n < NB; n++) {
#pragma unroll
                for (int j = 0; j < 4; j++) red[warp][j][n] = acc[j][n];
                sq[warp][n] = acc[4][n];
            }
        }
        __syncthreads();
        if (tid < 4 * NB) {
            const int n = tid >> 2, j = tid & 3;
            float sum = 0.0f, s2 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k++) { sum += red[k][j][n]; s2 += sq[k][n]; }
            if (j < ni) part[((u64)s * NB + n) * R + lr + j] = sum / sqrtf(s2 / (float)hid + eps);
        }
    }
}

template <int NB>
__device__ __forceinline__ void hc_uf_t(const u8* __restrict__ Wq, const float* __restrict__ rs,
                                        const float* __restrict__ col, const float* __restrict__ part,
                                        float* __restrict__ x, const float* __restrict__ blk, const float* __restrict__ w,
                                        float* __restrict__ iw, float* __restrict__ folded, void* __restrict__ foldedh,
                                        int hid, int lr, int R, int half)
{
    __shared__ float red[8][4][32];
    __shared__ float low[NB * 320];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3, sm = warp & 3, kh = warp >> 2;
    const int nstep = lr >> 6, s0 = nstep * kh / 2, s1 = nstep * (kh + 1) / 2;
    const int d0 = 16 * blockIdx.x, i0 = tid / NB, n0 = tid - i0 * NB, d = d0 + i0;
    const bool out = tid < 16 * NB && d < hid;
    const u64 ra = (u64)sm * hid + d0 + g, rb = ra + 8;
    const uint4* Wa = (const uint4*)(Wq + ra * lr + 16 * t);
    const uint4* Wb = (const uint4*)(Wq + rb * lr + 16 * t);
    const float4* cp = (const float4*)(col + 16 * t);
    uint4 wa[3], wb[3];
    float4 cv[3][4];
#pragma unroll
    for (int k = 0; k < 3; k++) {
        if (s0 + k < s1) {
            wa[k] = __ldcs(Wa + 4 * (s0 + k));
            wb[k] = __ldcs(Wb + 4 * (s0 + k));
#pragma unroll
            for (int q = 0; q < 4; q++) cv[k][q] = cp[16 * (s0 + k) + q];
        }
    }
    float rq[4] = {0.0f, 0.0f, 0.0f, 0.0f}, xq[4] = {0.0f, 0.0f, 0.0f, 0.0f}, wq[4] = {0.0f, 0.0f, 0.0f, 0.0f}, bq = 0.0f;
    if (out) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            rq[q] = __ldcs(rs + (u64)q * hid + d);
            xq[q] = x[((u64)n0 * 4 + q) * hid + d];
            wq[q] = w[(u64)q * hid + d];
        }
        if (blk) bq = blk[(u64)n0 * hid + d];
    }
    PDL_PRO();
    const float* tail = part + (u64)4 * NB * R;
    float iq[4] = {0.0f, 0.0f, 0.0f, 0.0f}, aq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (out) {
#pragma unroll
        for (int q = 0; q < 4; q++) { iq[q] = tail[q * NB + n0]; aq[q] = tail[(4 + q) * NB + n0]; }
    }
    if (blockIdx.x == 0 && tid >= 128 && tid < 128 + 4 * NB && R > lr) {
        const int n = (tid - 128) >> 2, j = (tid - 128) & 3;
        if (j < R - lr) {
            float a = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; q++) a += part[((u64)q * NB + n) * R + lr + j];
            iw[(u64)n * (R - lr) + j] = 2.0f * sigm(a / 4.0f);
        }
    }
    for (int o = tid; o < NB * lr; o += 256) {
        const int n = o / lr, r = o - n * lr;
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; q++) a += part[((u64)q * NB + n) * R + r];
        low[n * 320 + r] = silu_f(a / 4.0f);
    }
    __syncthreads();
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float4* xp = (const float4*)(low + (g < NB ? g : 0) * 320 + 16 * t);
#pragma unroll
    for (int k = 0; k < 3; k++) {
        if (s0 + k < s1) {
            float xb[16];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 xv = g < NB ? xp[16 * (s0 + k) + q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                xb[4 * q] = xv.x * cv[k][q].x;
                xb[4 * q + 1] = xv.y * cv[k][q].y;
                xb[4 * q + 2] = xv.z * cv[k][q].z;
                xb[4 * q + 3] = xv.w * cv[k][q].w;
            }
            float fa[16], fb[16];
            q8_dec16(wa[k], fa);
            q8_dec16(wb[k], fb);
#pragma unroll
            for (int j = 0; j < 8; j++)
                mma_tf32(c, __float_as_uint(fa[2 * j]), __float_as_uint(fb[2 * j]), __float_as_uint(fa[2 * j + 1]),
                         __float_as_uint(fb[2 * j + 1]), tf32_rna(xb[2 * j]), tf32_rna(xb[2 * j + 1]));
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][i][lane] = c[i];
    __syncthreads();
    if (out) {
        const int ln = (i0 & 7) * 4 + (n0 >> 1), ri = (i0 >> 3) * 2 + (n0 & 1);
        float f = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float a = red[q][ri][ln] + red[q + 4][ri][ln];
            const float v = xq[q] + aq[q] * bq;
            if (blk) x[((u64)n0 * 4 + q) * hid + d] = v;
            f += sigm(a * rq[q]) * (v * iq[q] * (1.0f + wq[q])) / 4.0f;
        }
        folded[(u64)n0 * hid + d] = f;
        if (foldedh) stf(foldedh, (u64)n0 * hid + d, f, half);
    }
}
#define HC2_BODY(call) call;
#else
#define HC2_BODY(call) PDL_PRO();
#endif
#define Q4_HC2(NB) \
    extern "C" __global__ void __launch_bounds__(256) q4_hc_nd##NB(const u8* __restrict__ Wq, const float* __restrict__ rs, \
        const float* __restrict__ col, const u16* __restrict__ Wi, const float* __restrict__ x, const float* __restrict__ blk, \
        const float* __restrict__ iw, const float* __restrict__ w, float* __restrict__ part, int R, int lr, int Wd, int hid, float eps) \
    { HC2_BODY(hc_nd_t<NB>(Wq, rs, col, Wi, x, blk, iw, w, part, R, lr, Wd, hid, eps)) } \
    extern "C" __global__ void __launch_bounds__(256) q4_hc_uf##NB(const u8* __restrict__ Wq, const float* __restrict__ rs, \
        const float* __restrict__ col, const float* __restrict__ part, float* __restrict__ x, const float* __restrict__ blk, \
        const float* __restrict__ w, float* __restrict__ iw, float* __restrict__ folded, void* __restrict__ foldedh, \
        int hid, int lr, int R, int half) \
    { HC2_BODY(hc_uf_t<NB>(Wq, rs, col, part, x, blk, w, iw, folded, foldedh, hid, lr, R, half)) }
Q4_HC2(1) Q4_HC2(2) Q4_HC2(3) Q4_HC2(4)

// The same two launches for wider windows: a block of the first takes 16 rows over half a stream's columns (136 blocks
// for the card's 188 multiprocessors instead of 68, two steps a warp instead of four), so a stream's norm comes
// together in the second, which reads the parts four sums a load, all of a thread's in flight. A mix beside the
// matvecs at 4 rows 8.8 -> 5.3 us, at 8 rows 10.7 (three launches) -> 8.8; at 1 and 2 rows no better than the above.
// part: [stream * HV + half][row][R] sums, then [stream * HV + half][row] sums of squares, then [stream][row] the inject
// weight the block came in with. Low rank 256 (`hc_mix_two`).
#if __CUDA_ARCH__ >= 800
template <int NB, int HV>
__device__ __forceinline__ void hc_ndh_t(const u8* __restrict__ Wq, const float* __restrict__ rs,
                                        const float* __restrict__ col, const u16* __restrict__ Wi,
                                        const float* __restrict__ x, const float* __restrict__ blk,
                                        const float* __restrict__ iw, const float* __restrict__ w,
                                        float* __restrict__ part, int R, int lr, int Wd, int hid, float eps)
{
    __shared__ float red[8][4][32];
    __shared__ float sq[8][8];
    __shared__ float gain[2048];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int NS = 4 / HV;
    const int tile = blockIdx.x, sh = blockIdx.y, s = sh / HV, hf = sh - s * HV, ntq = lr >> 4, wd = hid / HV, cb = hf * wd, c0 = s * hid + cb;
    float* tail = part + (u64)4 * HV * NB * R;
    if (tile < ntq) {
        const int g = lane >> 2, t = lane & 3, i0 = tid / NB, n0 = tid - i0 * NB;
        const bool on = g < NB, out = tid < 16 * NB;
        const int ra = 16 * tile + g, rb = ra + 8;
        const uint4* Wa = (const uint4*)(Wq + (u64)ra * Wd + c0) + 4 * NS * warp + t;
        const uint4* Wb = (const uint4*)(Wq + (u64)rb * Wd + c0) + 4 * NS * warp + t;
        const float4* xp = (const float4*)(x + (u64)(on ? g : 0) * Wd + c0) + 16 * NS * warp + 4 * t;
        const float4* bp = (const float4*)(blk + (u64)(on ? g : 0) * hid + cb) + 16 * NS * warp + 4 * t;
        uint4 wa[NS], wb[NS];
        float4 xv[NS][4], bv[NS][4];
#pragma unroll
        for (int st = 0; st < NS; st++) {
            wa[st] = __ldcs(Wa + 4 * st);
            wb[st] = __ldcs(Wb + 4 * st);
        }
#pragma unroll
        for (int st = 0; st < NS; st++)
#pragma unroll
            for (int q = 0; q < 4; q++) xv[st][q] = blk && on ? xp[16 * st + q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < 2 / HV; k++) {
            const int at = 256 * k + tid;
            const float4 cv = ((const float4*)(col + c0))[at], wv = ((const float4*)(w + c0))[at];
            ((float4*)gain)[at] = make_float4((1.0f + wv.x) * cv.x, (1.0f + wv.y) * cv.y, (1.0f + wv.z) * cv.z, (1.0f + wv.w) * cv.w);
        }
        float fa[NS][16], fb[NS][16];
#pragma unroll
        for (int st = 0; st < NS; st++) { q8_dec16(wa[st], fa[st]); q8_dec16(wb[st], fb[st]); }
        const float a = blk && on ? iw[g * 4 + s] : 0.0f, ao = blk && out ? iw[n0 * 4 + s] : 0.0f;
        const float rs0 = out ? __ldcs(rs + 16 * tile + i0) : 0.0f;
        __syncthreads();
        PDL_PRO();
#pragma unroll
        for (int st = 0; st < NS; st++)
#pragma unroll
            for (int q = 0; q < 4; q++) bv[st][q] = blk && on ? bp[16 * st + q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        // no block to land: the launch right before may be the streams' own writer
        if (!blk && on) {
#pragma unroll
            for (int st = 0; st < NS; st++)
#pragma unroll
                for (int q = 0; q < 4; q++) xv[st][q] = xp[16 * st + q];
        }
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ss = 0.0f;
        const float4* gp = (const float4*)gain + 16 * NS * warp + 4 * t;
#pragma unroll
        for (int st = 0; st < NS; st++) {
            float xb[16];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 gv = gp[16 * st + q], x4 = xv[st][q], b4 = bv[st][q];
                const float v0 = x4.x + a * b4.x, v1 = x4.y + a * b4.y, v2 = x4.z + a * b4.z, v3 = x4.w + a * b4.w;
                ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                xb[4 * q] = v0 * gv.x;
                xb[4 * q + 1] = v1 * gv.y;
                xb[4 * q + 2] = v2 * gv.z;
                xb[4 * q + 3] = v3 * gv.w;
            }
#pragma unroll
            for (int j = 0; j < 8; j++)
                mma_tf32(c, __float_as_uint(fa[st][2 * j]), __float_as_uint(fb[st][2 * j]), __float_as_uint(fa[st][2 * j + 1]),
                         __float_as_uint(fb[st][2 * j + 1]), tf32_rna(xb[2 * j]), tf32_rna(xb[2 * j + 1]));
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (t == 0) sq[warp][g] = ss;
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][i][lane] = c[i];
        __syncthreads();
        if (out) {
            const int ln = (i0 & 7) * 4 + (n0 >> 1), ri = (i0 >> 3) * 2 + (n0 & 1);
            float sum = 0.0f, s2 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k++) { sum += red[k][ri][ln]; s2 += sq[k][n0]; }
            part[((u64)sh * NB + n0) * R + 16 * tile + i0] = sum * rs0;
            if (tile == 0 && i0 == 0) {
                tail[sh * NB + n0] = s2;
                if (hf == 0) tail[(4 * HV + s) * NB + n0] = ao;
            }
        }
    } else {
        // the inject rows (R - lr <= 4, an f16 plane): a thread eight columns of every row
        const int ni = R - lr;
        uint4 wv[4];
        float4 x0[NB], x1[NB];
        float a[NB];
#pragma unroll
        for (int j = 0; j < 4; j++) wv[j] = j < ni && tid < wd / 8 ? __ldcs((const uint4*)(Wi + (u64)j * Wd + c0) + tid) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int n = 0; n < NB; n++) {
            if (tid >= wd / 8) { x0[n] = x1[n] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); a[n] = 0.0f; continue; }
            x0[n] = blk ? ((const float4*)(x + (u64)n * Wd + c0))[2 * tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            x1[n] = blk ? ((const float4*)(x + (u64)n * Wd + c0))[2 * tid + 1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            a[n] = blk ? iw[n * 4 + s] : 0.0f;
        }
        const int tw = tid < wd / 8 ? tid : 0;
        const float4 w0 = ((const float4*)(w + c0))[2 * tw], w1 = ((const float4*)(w + c0))[2 * tw + 1];
        PDL_PRO();
        const bool on = tid < wd / 8;
        float acc[4][NB];
        float f[4][8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            f[j][0] = h2f((u16)wv[j].x) * (1.0f + w0.x); f[j][1] = h2f((u16)(wv[j].x >> 16)) * (1.0f + w0.y);
            f[j][2] = h2f((u16)wv[j].y) * (1.0f + w0.z); f[j][3] = h2f((u16)(wv[j].y >> 16)) * (1.0f + w0.w);
            f[j][4] = h2f((u16)wv[j].z) * (1.0f + w1.x); f[j][5] = h2f((u16)(wv[j].z >> 16)) * (1.0f + w1.y);
            f[j][6] = h2f((u16)wv[j].w) * (1.0f + w1.z); f[j][7] = h2f((u16)(wv[j].w >> 16)) * (1.0f + w1.w);
        }
        float4 b0[NB], b1[NB];
#pragma unroll
        for (int n = 0; n < NB; n++) {
            b0[n] = blk && tid < wd / 8 ? ((const float4*)(blk + (u64)n * hid + cb))[2 * tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            b1[n] = blk && tid < wd / 8 ? ((const float4*)(blk + (u64)n * hid + cb))[2 * tid + 1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (!blk && tid < wd / 8) {
                x0[n] = ((const float4*)(x + (u64)n * Wd + c0))[2 * tid];
                x1[n] = ((const float4*)(x + (u64)n * Wd + c0))[2 * tid + 1];
            }
        }
#pragma unroll
        for (int n = 0; n < NB; n++) {
            const float v[8] = {x0[n].x + a[n] * b0[n].x, x0[n].y + a[n] * b0[n].y, x0[n].z + a[n] * b0[n].z, x0[n].w + a[n] * b0[n].w,
                                x1[n].x + a[n] * b1[n].x, x1[n].y + a[n] * b1[n].y, x1[n].z + a[n] * b1[n].z, x1[n].w + a[n] * b1[n].w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float t = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k++) t += v[k] * f[j][k];
                acc[j][n] = wsum(on ? t : 0.0f);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int n = 0; n < NB; n++) {
#pragma unroll
                for (int j = 0; j < 4; j++) red[warp][j][n] = acc[j][n];
            }
        }
        __syncthreads();
        if (tid < 4 * NB) {
            const int n = tid >> 2, j = tid & 3;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k++) sum += red[k][j][n];
            if (j < ni) part[((u64)sh * NB + n) * R + lr + j] = sum;
        }
    }
}

template <int NB, int HV>
__device__ __forceinline__ void hc_ufh_t(const u8* __restrict__ Wq, const float* __restrict__ rs,
                                        const float* __restrict__ col, const float* __restrict__ part,
                                        float* __restrict__ x, const float* __restrict__ blk, const float* __restrict__ w,
                                        float* __restrict__ iw, float* __restrict__ folded, void* __restrict__ foldedh,
                                        int hid, int lr, int R, int half, float eps)
{
    __shared__ float red[8][4][32];
    __shared__ __align__(16) float low[NB * 320];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3, sm = warp & 3, kh = warp >> 2;
    const int nstep = lr >> 6, s0 = nstep * kh / 2, s1 = nstep * (kh + 1) / 2;
    const int d0 = 16 * blockIdx.x, i0 = tid / NB, n0 = tid - i0 * NB, d = d0 + i0;
    const bool out = tid < 16 * NB && d < hid;
    const u64 ra = (u64)sm * hid + d0 + g, rb = ra + 8;
    const uint4* Wa = (const uint4*)(Wq + ra * lr + 16 * t);
    const uint4* Wb = (const uint4*)(Wq + rb * lr + 16 * t);
    const float4* cp = (const float4*)(col + 16 * t);
    uint4 wa[2], wb[2];
    float4 cv[2][4];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        if (s0 + k < s1) {
            wa[k] = __ldcs(Wa + 4 * (s0 + k));
            wb[k] = __ldcs(Wb + 4 * (s0 + k));
#pragma unroll
            for (int q = 0; q < 4; q++) cv[k][q] = cp[16 * (s0 + k) + q];
        }
    }
    float fa[2][16], fb[2][16];
#pragma unroll
    for (int k = 0; k < 2; k++) { q8_dec16(wa[k], fa[k]); q8_dec16(wb[k], fb[k]); }
    float rq[4] = {0.0f, 0.0f, 0.0f, 0.0f}, xq[4] = {0.0f, 0.0f, 0.0f, 0.0f}, wq[4] = {0.0f, 0.0f, 0.0f, 0.0f}, bq = 0.0f;
    if (out) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            rq[q] = __ldcs(rs + (u64)q * hid + d);
            xq[q] = x[((u64)n0 * 4 + q) * hid + d];
            wq[q] = 1.0f + w[(u64)q * hid + d];
        }
        if (blk) bq = blk[(u64)n0 * hid + d];
    }
    PDL_PRO();
    const float* tail = part + (u64)4 * HV * NB * R;
    constexpr int NP = NB <= 4 ? 1 : 2;
    float4 pv[NP][4 * HV];
    float s2[4 * HV], aq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // thread t of row n: four sums of every part, and the row's norms (row n0 of the output threads is their own)
    const int l4 = lr >> 2, np = NB * l4;
#pragma unroll
    for (int p = 0; p < NP; p++) {
        const int o = tid + 256 * p, n = o / l4, r = o - n * l4;
#pragma unroll
        for (int q = 0; q < 4 * HV; q++) pv[p][q] = o < np ? *(const float4*)(part + ((u64)q * NB + n) * R + 4 * r) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __shared__ float inv[4][NB];
    if (tid < 4 * NB) {
        const int q = tid / NB, n = tid - q * NB;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < HV; h++) s2[h] = tail[(q * HV + h) * NB + n];
#pragma unroll
        for (int h = 0; h < HV; h++) s += s2[h];
        inv[q][n] = 1.0f / sqrtf(s / (float)hid + eps);
    }
    if (out) {
#pragma unroll
        for (int q = 0; q < 4; q++) aq[q] = tail[(4 * HV + q) * NB + n0];
    }
    const bool inj = blockIdx.x == 0 && tid >= 128 && tid < 128 + 4 * NB && R > lr && ((tid - 128) & 3) < R - lr;
    float ip[4 * HV];
    if (inj) {
#pragma unroll
        for (int q = 0; q < 4 * HV; q++) ip[q] = part[((u64)q * NB + ((tid - 128) >> 2)) * R + lr + ((tid - 128) & 3)];
    }
    __syncthreads();
    if (inj) {
        const int n = (tid - 128) >> 2, j = (tid - 128) & 3;
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; q++) a += (HV == 2 ? ip[2 * q] + ip[2 * q + HV - 1] : ip[q]) * inv[q][n];
        iw[(u64)n * (R - lr) + j] = 2.0f * sigm(a / 4.0f);
    }
#pragma unroll
    for (int p = 0; p < NP; p++) {
        const int o = tid + 256 * p, n = o / l4, r = o - n * l4;
        if (o < np) {
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float v = inv[q][n];
                const float4 u = pv[p][q * HV], w1 = pv[p][q * HV + HV - 1];
                a.x += (HV == 2 ? u.x + w1.x : u.x) * v; a.y += (HV == 2 ? u.y + w1.y : u.y) * v;
                a.z += (HV == 2 ? u.z + w1.z : u.z) * v; a.w += (HV == 2 ? u.w + w1.w : u.w) * v;
            }
            *(float4*)(low + n * 320 + 4 * r) = make_float4(silu_f(a.x / 4.0f), silu_f(a.y / 4.0f), silu_f(a.z / 4.0f), silu_f(a.w / 4.0f));
        }
    }
    float iq[4];
#pragma unroll
    for (int q = 0; q < 4; q++) iq[q] = out ? inv[q][n0] : 0.0f;
    __syncthreads();
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float4* xp = (const float4*)(low + (g < NB ? g : 0) * 320 + 16 * t);
#pragma unroll
    for (int k = 0; k < 2; k++) {
        if (s0 + k < s1) {
            float xb[16];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 xv = g < NB ? xp[16 * (s0 + k) + q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                xb[4 * q] = xv.x * cv[k][q].x;
                xb[4 * q + 1] = xv.y * cv[k][q].y;
                xb[4 * q + 2] = xv.z * cv[k][q].z;
                xb[4 * q + 3] = xv.w * cv[k][q].w;
            }
#pragma unroll
            for (int j = 0; j < 8; j++)
                mma_tf32(c, __float_as_uint(fa[k][2 * j]), __float_as_uint(fb[k][2 * j]), __float_as_uint(fa[k][2 * j + 1]),
                         __float_as_uint(fb[k][2 * j + 1]), tf32_rna(xb[2 * j]), tf32_rna(xb[2 * j + 1]));
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][i][lane] = c[i];
    __syncthreads();
    if (out) {
        const int ln = (i0 & 7) * 4 + (n0 >> 1), ri = (i0 >> 3) * 2 + (n0 & 1);
        float f = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float a = red[q][ri][ln] + red[q + 4][ri][ln];
            const float v = xq[q] + aq[q] * bq;
            if (blk) x[((u64)n0 * 4 + q) * hid + d] = v;
            f += sigm(a * rq[q]) * (v * iq[q] * wq[q]) / 4.0f;
        }
        folded[(u64)n0 * hid + d] = f;
        if (foldedh) stf(foldedh, (u64)n0 * hid + d, f, half);
    }
}
#endif
#define Q4_HC2H(NB) \
    extern "C" __global__ void __launch_bounds__(256) q4_hc_ndh##NB(const u8* __restrict__ Wq, const float* __restrict__ rs, \
        const float* __restrict__ col, const u16* __restrict__ Wi, const float* __restrict__ x, const float* __restrict__ blk, \
        const float* __restrict__ iw, const float* __restrict__ w, float* __restrict__ part, int R, int lr, int Wd, int hid, float eps) \
    { HC2_BODY((hc_ndh_t<NB, 2>(Wq, rs, col, Wi, x, blk, iw, w, part, R, lr, Wd, hid, eps))) } \
    extern "C" __global__ void __launch_bounds__(256) q4_hc_ufh##NB(const u8* __restrict__ Wq, const float* __restrict__ rs, \
        const float* __restrict__ col, const float* __restrict__ part, float* __restrict__ x, const float* __restrict__ blk, \
        const float* __restrict__ w, float* __restrict__ iw, float* __restrict__ folded, void* __restrict__ foldedh, \
        int hid, int lr, int R, int half, float eps) \
    { HC2_BODY((hc_ufh_t<NB, 2>(Wq, rs, col, part, x, blk, w, iw, folded, foldedh, hid, lr, R, half, eps))) }
Q4_HC2H(3) Q4_HC2H(4) Q4_HC2H(5) Q4_HC2H(6) Q4_HC2H(7) Q4_HC2H(8)

#define Q4_MVH(NB) \
    extern "C" __global__ void __launch_bounds__(256) q4_mvh##NB(MvJob j0, MvJob j1, MvJob j2, MvJob j3, MvJob j4, int njobs, \
                                          const float* __restrict__ x, int xstride, int cols) \
    { mvh_t<NB>(j0, j1, j2, j3, j4, njobs, x, xstride, cols); }
Q4_MVH(1) Q4_MVH(2) Q4_MVH(3) Q4_MVH(4) Q4_MVH(5) Q4_MVH(6) Q4_MVH(7) Q4_MVH(8)

// HC_Q8 (CMF_QWEN_HC_Q8=1 passes -DHC_Q8=1): the small path's hyper-connection kernels on q8 rows. The down and up
// projections are int8 with an f32 row scale and column field (q8_2f, made on the host at load time from the file's
// f16), half the bytes of the f16 planes; the inject rows stay a wt plane. Only that build carries them, so the
// default module is the one it was.
#ifndef HC_Q8
#define HC_Q8 0
#endif
#if HC_Q8
// The dot of `q8_dec16` values with staged ones, `st` apart.
__device__ __forceinline__ float q8_acc(const float* wf, const float* p, int st) {
    float a = 0.0f;
#pragma unroll
    for (int m = 0; m < 16; m++) a += wf[m] * p[m * st];
    return a;
}

// hc_di_t on q8 rows: part [chunk][NB][R] for the first `lr` rows from the int8 body Wq [lr][Wd] against the inputs
// times the column field (staged 16 a word), the row scale on the warp sum; the inject rows Wi [R - lr][Wd] (wt)
// against the plain inputs, read from global memory (a few warps of one row block), in hc_di_t's order. Then the
// last chunk block of a row block sums the chunks as hc_di_t does. The host keeps cw, Wd and lr multiples of 16.
template <int NB>
__device__ __forceinline__ void hc_dq_t(const u8* __restrict__ Wq, const float* __restrict__ rs,
                                        const float* __restrict__ col, const void* __restrict__ Wi,
                                        const float* __restrict__ x, float* __restrict__ part, int R, int lr, int Wd,
                                        int cw, int half, float* __restrict__ low, float* __restrict__ iw, u32* tick,
                                        int hc)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int c0 = blockIdx.y * cw, cn = min(cw, Wd - c0);
    const int nl = cn >> 4, CP = nl | 1, XS = 16 * CP;
    const int ips = half ? 3 : 2, ipr = 1 << ips, inl = cn >> ips;
    PDL_PRO();
    const int r = blockIdx.x * NW + warp;
    const bool qrow = r < lr;
    const int wn = qrow ? nl : inl;
    const uint4* W = qrow ? (const uint4*)(Wq + (u64)r * Wd + c0)
                          : (const uint4*)((const char*)Wi + ((u64)(r < R ? r - lr : 0) * Wd + c0) * (half ? 2 : 4));
    // this row's first batch of words is requested before the inputs are staged (it does not depend on them)
    uint4 w[Q4_AHEAD];
    if (r < R) {
#pragma unroll
        for (int k = 0; k < Q4_AHEAD; k++) {
            const int c = lane + 32 * k;
            if (c < wn) w[k] = W[c];
        }
    }
    // the inputs times the column field, four at a time, every load of a thread in flight before its stores
    {
        const int c4 = cn >> 2, tot = NB * c4;
        for (int m0 = tid; m0 < tot; m0 += T * 4) {
            float4 v[4], cv[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int m = m0 + k * T;
                if (m < tot) {
                    const int b = m / c4, q = m - b * c4;
                    v[k] = ((const float4*)(x + (u64)b * Wd + c0))[q];
                    cv[k] = ((const float4*)(col + c0))[q];
                }
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int m = m0 + k * T;
                if (m < tot) {
                    const int b = m / c4, i = (m - b * c4) * 4;
                    sh[b * XS + ((i) & 15) * CP + ((i) >> 4)] = v[k].x * cv[k].x;
                    sh[b * XS + ((i + 1) & 15) * CP + ((i + 1) >> 4)] = v[k].y * cv[k].y;
                    sh[b * XS + ((i + 2) & 15) * CP + ((i + 2) >> 4)] = v[k].z * cv[k].z;
                    sh[b * XS + ((i + 3) & 15) * CP + ((i + 3) >> 4)] = v[k].w * cv[k].w;
                }
            }
        }
    }
    __syncthreads();
    if (r < R) {
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
    if (qrow) {
        for (int c1 = lane; c1 < nl; c1 += 32 * Q4_AHEAD) {
            if (c1 != lane) {
                for (int k = 0; k < Q4_AHEAD; k++) {
                    const int c = c1 + 32 * k;
                    if (c < nl) w[k] = W[c];
                }
            }
            for (int k = 0; k < Q4_AHEAD; k++) {
                const int c = c1 + 32 * k;
                if (c < nl) {
                    float wf[16];
                    q8_dec16(w[k], wf);
                    for (int b = 0; b < NB; b++) acc[b] += q8_acc(wf, sh + b * XS + c, CP);
                }
            }
        }
    } else {
        for (int c1 = lane; c1 < inl; c1 += 32 * Q4_AHEAD) {
            if (c1 != lane) {
                for (int k = 0; k < Q4_AHEAD; k++) {
                    const int c = c1 + 32 * k;
                    if (c < inl) w[k] = W[c];
                }
            }
            for (int k = 0; k < Q4_AHEAD; k++) {
                const int c = c1 + 32 * k;
                if (c < inl) {
                    float wf[8];
                    wt_dec(w[k], half, wf);
                    for (int b = 0; b < NB; b++) {
                        // the word's 8 (f16) or 4 (f32) inputs, 16-byte aligned (c0 is a multiple of 16)
                        const float4* xp = (const float4*)(x + (u64)b * Wd + c0 + c * ipr);
                        float p[8];
                        const float4 a0 = xp[0];
                        p[0] = a0.x; p[1] = a0.y; p[2] = a0.z; p[3] = a0.w;
                        if (half) {
                            const float4 a1 = xp[1];
                            p[4] = a1.x; p[5] = a1.y; p[6] = a1.z; p[7] = a1.w;
                        } else {
                            p[4] = 0.0f; p[5] = 0.0f; p[6] = 0.0f; p[7] = 0.0f;
                        }
                        acc[b] += wt_acc(wf, p, 1, half);
                    }
                }
            }
        }
    }
    const float sc = qrow ? rs[r] : 1.0f;
    for (int b = 0; b < NB; b++) {
        float a = acc[b];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) part[((u64)blockIdx.y * NB + b) * R + r] = a * sc;
    }
    }
    // the last chunk block of these rows sums the chunks (in order) and applies the nonlinearity (as hc_di_t)
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = (int)(atomicAdd(tick + blockIdx.x, 1u) == gridDim.y - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) tick[blockIdx.x] = 0u;
    for (int i = tid; i < NB * NW; i += T) {
        const int b = i / NW, rr = blockIdx.x * NW + (i - b * NW);
        if (rr >= R) continue;
        float pv[32];
#pragma unroll
        for (int ch = 0; ch < 32; ch++) pv[ch] = ch < (int)gridDim.y ? __ldcg(part + ((u64)ch * NB + b) * R + rr) : 0.0f;
        float a = 0.0f;
#pragma unroll
        for (int ch = 0; ch < 32; ch++) if (ch < (int)gridDim.y) a += pv[ch];
        const float v = a / (float)hc;
        if (rr < lr) low[(u64)b * R + rr] = silu_f(v);
        else iw[(u64)b * (R - lr) + (rr - lr)] = 2.0f * sigm(v);
    }
}

// hc_up4_t on q8 rows Wq [4 hid][lr]: the low vector times the column field staged 16 a word, a lane group's
// sum times the row's scale before the sigmoid. The host keeps lr a multiple of 16, at most 768 (6 words a lane).
template <int NB>
__device__ __forceinline__ void hc_uq4_t(const u8* __restrict__ Wq, const float* __restrict__ rs,
                                         const float* __restrict__ col, const float* __restrict__ low,
                                         const float* __restrict__ normed, float* __restrict__ folded,
                                         void* __restrict__ foldedh, int hid, int lr, int R, int half)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int nl = lr >> 4, CP = nl | 1, XS = 16 * CP;
    const int s = lane >> 3, l8 = lane & 7;
    const int d = blockIdx.x * NW + warp;
    const bool ok = d < hid;
    const u64 row = (u64)s * hid + (ok ? d : 0);
    const uint4* W = (const uint4*)(Wq + row * lr);
    uint4 w[6];
    float nv[NB];
    float sc = 0.0f;
    if (ok) {
#pragma unroll
        for (int k = 0; k < 6; k++)
            if (l8 + 8 * k < nl) w[k] = W[l8 + 8 * k];
        for (int b = 0; b < NB; b++) nv[b] = normed[((u64)b * 4 + s) * hid + d];
        sc = rs[row];
    }
    for (int i = tid; i < NB * lr; i += T) {
        const int b = i / lr, c = i - b * lr;
        sh[b * XS + (c & 15) * CP + (c >> 4)] = low[(u64)b * R + c] * col[c];
    }
    __syncthreads();
    if (!ok) return;
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; k++) {
        if (l8 + 8 * k < nl) {
            float wf[16];
            q8_dec16(w[k], wf);
            for (int b = 0; b < NB; b++) acc[b] += q8_acc(wf, sh + b * XS + l8 + 8 * k, CP);
        }
    }
    for (int b = 0; b < NB; b++) {
        float a = acc[b];
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        float f = sigm(a * sc) * nv[b] / 4.0f;
        f += __shfl_xor_sync(0xffffffffu, f, 8);
        f += __shfl_xor_sync(0xffffffffu, f, 16);
        if (lane == 0) {
            folded[(u64)b * hid + d] = f;
            if (foldedh) stf(foldedh, (u64)b * hid + d, f, half);
        }
    }
}

// Row r's words of chunk c0 in hc_dq_t's layout: the int8 body for the first lr rows, the inject rows (wt) after.
__device__ __forceinline__ const uint4* hcq_row(const u8* __restrict__ Wq, const void* __restrict__ Wi, int r, int lr,
                                                int Wd, int c0, int half) {
    return r < lr ? (const uint4*)(Wq + (u64)r * Wd + c0)
                  : (const uint4*)((const char*)Wi + ((u64)(r - lr) * Wd + c0) * (half ? 2 : 4));
}

// hc_dq_t in one wave, as hc_dw_t is hc_di_t's: grid (G, nch), block (g, ch) stages chunk ch of the inputs times the
// column field once and its warps take the rows g + G k (k = warp, warp + NW, ...), a round of HC_WW words a lane in
// flight while the one before is summed; the row scale goes on the warp sum. A (row, chunk) sum is hc_dq_t's to the
// bit; the last chunk block of a group sums the chunks in order.
template <int NB>
__device__ __forceinline__ void hc_dqw_t(const u8* __restrict__ Wq, const float* __restrict__ rs,
                                         const float* __restrict__ col, const void* __restrict__ Wi,
                                         const float* __restrict__ x, float* __restrict__ part, int R, int lr, int Wd,
                                         int cw, int half, float* __restrict__ low, float* __restrict__ iw, u32* tick,
                                         int hc)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int G = gridDim.x, g = blockIdx.x;
    const int c0 = blockIdx.y * cw, cn = min(cw, Wd - c0);
    const int nl = cn >> 4, CP = nl | 1, XS = 16 * CP;
    const int ips = half ? 3 : 2, ipr = 1 << ips, inl = cn >> ips;
    // the rounds of a q8 row and of an inject row (a lane's words lane + 32 j, HC_WW at a time), the step to a warp's
    // next row
    const int nrq = ((nl + 31) / 32 + HC_WW - 1) / HC_WW, nri = ((inl + 31) / 32 + HC_WW - 1) / HC_WW, step = G * NW;
    // the first round of this warp's first row and its scale are requested before the wait and the staging: the
    // weights depend on neither
    int r = g + G * warp, rd = 0;
    uint4 wc[HC_WW], wn[HC_WW];
    float sc = 1.0f, scn = 1.0f;
    if (r < R) {
        hc_ld<HC_WW>(wc, hcq_row(Wq, Wi, r, lr, Wd, c0, half), lane, 32, r < lr ? nl : inl);
        if (r < lr) sc = rs[r];
    }
    PDL_PRO();
#if Q4_V100 && EXP_DP4A
    int4* xq = (int4*)sh;
    float* xs = (float*)(xq + (size_t)NB * nl);
    {
        const int c4 = cn >> 2, tot = NB * c4;
        for (int t = tid; t < tot; t += T) {
            const unsigned am = __activemask();
            const int b = t / c4, q = t - b * c4;
            const float4 xv = ((const float4*)(x + (u64)b * Wd + c0))[q];
            const float4 cv = ((const float4*)(col + c0))[q];
            const float v0 = xv.x * cv.x, v1 = xv.y * cv.y, v2 = xv.z * cv.z, v3 = xv.w * cv.w;
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 2));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            ((int*)(xq + (size_t)b * nl + (q >> 2)))[q & 3] = pack4(
                __float2int_rn(v0 * inv), __float2int_rn(v1 * inv), __float2int_rn(v2 * inv), __float2int_rn(v3 * inv));
            if ((q & 3) == 0) xs[(size_t)b * nl + (q >> 2)] = mx > 0.0f ? mx * (1.0f / 127.0f) : 0.0f;
        }
    }
#else
    // the inputs times the column field, four at a time, every load of a thread in flight before its stores
    {
        const int c4 = cn >> 2, tot = NB * c4;
        for (int m0 = tid; m0 < tot; m0 += T * 4) {
            float4 v[4], cv[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int m = m0 + k * T;
                if (m < tot) {
                    const int b = m / c4, q = m - b * c4;
                    v[k] = ((const float4*)(x + (u64)b * Wd + c0))[q];
                    cv[k] = ((const float4*)(col + c0))[q];
                }
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int m = m0 + k * T;
                if (m < tot) {
                    const int b = m / c4, i = (m - b * c4) * 4;
                    sh[b * XS + ((i) & 15) * CP + ((i) >> 4)] = v[k].x * cv[k].x;
                    sh[b * XS + ((i + 1) & 15) * CP + ((i + 1) >> 4)] = v[k].y * cv[k].y;
                    sh[b * XS + ((i + 2) & 15) * CP + ((i + 2) >> 4)] = v[k].z * cv[k].z;
                    sh[b * XS + ((i + 3) & 15) * CP + ((i + 3) >> 4)] = v[k].w * cv[k].w;
                }
            }
        }
    }
#endif
    __syncthreads();
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
    while (r < R) {
        const bool qrow = r < lr;
        // the next round (this row's next, or the first of the warp's next row, with its scale) goes out before
        // this one is summed
        int rn = r, rdn = rd + 1;
        if (rdn == (qrow ? nrq : nri)) {
            rn = r + step;
            rdn = 0;
        }
        if (rn < R) {
            hc_ld<HC_WW>(wn, hcq_row(Wq, Wi, rn, lr, Wd, c0, half), lane + 32 * HC_WW * rdn, 32, rn < lr ? nl : inl);
            if (rdn == 0) scn = rn < lr ? rs[rn] : 1.0f;
        }
        if (qrow) {
#if Q4_V100 && EXP_DP4A
#pragma unroll
            for (int j = 0; j < HC_WW; j++) {
                const int c = lane + 32 * (HC_WW * rd + j);
                if (c < nl) {
                    const uint4 w = wc[j];
#pragma unroll
                    for (int b = 0; b < NB; b++) {
                        const int4 q = xq[(size_t)b * nl + c];
                        const float s = xs[(size_t)b * nl + c];
                        int si = __dp4a((int)w.x, q.x, 0);
                        si = __dp4a((int)w.y, q.y, si);
                        si = __dp4a((int)w.z, q.z, si);
                        si = __dp4a((int)w.w, q.w, si);
                        acc[b] += s * (float)si;
                    }
                }
            }
#else
#pragma unroll
            for (int j = 0; j < HC_WW; j++) {
                const int c = lane + 32 * (HC_WW * rd + j);
                if (c < nl) {
                    float wf[16];
                    q8_dec16(wc[j], wf);
                    for (int b = 0; b < NB; b++) acc[b] += q8_acc(wf, sh + b * XS + c, CP);
                }
            }
#endif
        } else {
#pragma unroll
            for (int j = 0; j < HC_WW; j++) {
                const int c = lane + 32 * (HC_WW * rd + j);
                if (c < inl) {
                    float wf[8];
                    wt_dec(wc[j], half, wf);
                    for (int b = 0; b < NB; b++) {
                        // the word's 8 (f16) or 4 (f32) inputs, 16-byte aligned (c0 is a multiple of 16)
                        const float4* xp = (const float4*)(x + (u64)b * Wd + c0 + c * ipr);
                        float p[8];
                        const float4 a0 = xp[0];
                        p[0] = a0.x; p[1] = a0.y; p[2] = a0.z; p[3] = a0.w;
                        if (half) {
                            const float4 a1 = xp[1];
                            p[4] = a1.x; p[5] = a1.y; p[6] = a1.z; p[7] = a1.w;
                        } else {
                            p[4] = 0.0f; p[5] = 0.0f; p[6] = 0.0f; p[7] = 0.0f;
                        }
                        acc[b] += wt_acc(wf, p, 1, half);
                    }
                }
            }
        }
        if (rdn == 0) {
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) part[((u64)blockIdx.y * NB + b) * R + r] = a * sc;
                acc[b] = 0.0f;
            }
            sc = scn;
        }
#pragma unroll
        for (int j = 0; j < HC_WW; j++) wc[j] = wn[j];
        r = rn;
        rd = rdn;
    }
    // the last chunk block of this group sums the chunks of its rows (in order) and applies the nonlinearity
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = (int)(atomicAdd(tick + g, 1u) == gridDim.y - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) tick[g] = 0u;
    const int K = (R - g + G - 1) / G;
    for (int i = tid; i < NB * K; i += T) {
        const int b = i / K, rr = g + G * (i - b * K);
        float pv[32];
#pragma unroll
        for (int ch = 0; ch < 32; ch++) pv[ch] = ch < (int)gridDim.y ? __ldcg(part + ((u64)ch * NB + b) * R + rr) : 0.0f;
        float a = 0.0f;
#pragma unroll
        for (int ch = 0; ch < 32; ch++) if (ch < (int)gridDim.y) a += pv[ch];
        const float v = a / (float)hc;
        if (rr < lr) low[(u64)b * R + rr] = silu_f(v);
        else iw[(u64)b * (R - lr) + (rr - lr)] = 2.0f * sigm(v);
    }
}

// hc_uq4_t in one wave, as hc_uw4_t is hc_up4_t's: block x takes an even share [d0, d1) of the d, its warps the
// d = d0 + warp, d0 + warp + NW, ..., a round of HC_UW words a lane (with the row's scale and the d's normed values at
// its first) in flight while the one before is summed. A d's fold is hc_uq4_t's to the bit.
template <int NB>
__device__ __forceinline__ void hc_uqw4_t(const u8* __restrict__ Wq, const float* __restrict__ rs,
                                          const float* __restrict__ col, const float* __restrict__ low,
                                          const float* __restrict__ normed, float* __restrict__ folded,
                                          void* __restrict__ foldedh, int hid, int lr, int R, int half)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int nl = lr >> 4, CP = nl | 1, XS = 16 * CP;
    const int s = lane >> 3, l8 = lane & 7;
    const int d0 = (int)((u64)blockIdx.x * hid / gridDim.x), d1 = (int)((u64)(blockIdx.x + 1) * hid / gridDim.x);
    // the rounds of a d: a lane's words l8 + 8 j below nl, HC_UW at a time
    const int nr = ((nl + 7) / 8 + HC_UW - 1) / HC_UW;
    // the first round of this warp's first d and its row's scale go out before the wait (neither depends on the
    // kernels before)
    int d = d0 + warp, rd = 0;
    uint4 wc[HC_UW], wn[HC_UW];
    float sc = 0.0f, scn = 0.0f;
    if (d < d1) {
        const u64 row = (u64)s * hid + d;
        hc_ld<HC_UW>(wc, (const uint4*)(Wq + row * lr), l8, 8, nl);
        sc = rs[row];
    }
    PDL_PRO();
    float nv[NB], nvn[NB];
    for (int b = 0; b < NB; b++) {
        nv[b] = d < d1 ? normed[((u64)b * 4 + s) * hid + d] : 0.0f;
        nvn[b] = 0.0f;
    }
#if Q4_V100 && EXP_DP4A
    int4* lq = (int4*)sh;
    float* ls = (float*)(lq + (size_t)NB * nl);
    {
        const int c4 = lr >> 2, tot = NB * c4;
        for (int t = tid; t < tot; t += T) {
            const unsigned am = __activemask();
            const int b = t / c4, q = t - b * c4, c0 = q * 4;
            const float* lp = low + (u64)b * R + c0;
            const float4 cv = ((const float4*)col)[q];
            const float v0 = lp[0] * cv.x, v1 = lp[1] * cv.y, v2 = lp[2] * cv.z, v3 = lp[3] * cv.w;
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 2));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            ((int*)(lq + (size_t)b * nl + (q >> 2)))[q & 3] = pack4(
                __float2int_rn(v0 * inv), __float2int_rn(v1 * inv), __float2int_rn(v2 * inv), __float2int_rn(v3 * inv));
            if ((q & 3) == 0) ls[(size_t)b * nl + (q >> 2)] = mx > 0.0f ? mx * (1.0f / 127.0f) : 0.0f;
        }
    }
#else
    for (int i = tid; i < NB * lr; i += T) {
        const int b = i / lr, c = i - b * lr;
        sh[b * XS + (c & 15) * CP + (c >> 4)] = low[(u64)b * R + c] * col[c];
    }
#endif
    __syncthreads();
    float acc[NB];
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
    while (d < d1) {
        // the next round (this d's next, or the first of the warp's next d) goes out before this one is summed
        int dn = d, rdn = rd + 1;
        if (rdn == nr) {
            dn = d + NW;
            rdn = 0;
        }
        if (dn < d1) {
            const u64 row = (u64)s * hid + dn;
            hc_ld<HC_UW>(wn, (const uint4*)(Wq + row * lr), l8 + 8 * HC_UW * rdn, 8, nl);
            if (rdn == 0) {
                scn = rs[row];
                for (int b = 0; b < NB; b++) nvn[b] = normed[((u64)b * 4 + s) * hid + dn];
            }
        }
#if Q4_V100 && EXP_DP4A
#pragma unroll
        for (int j = 0; j < HC_UW; j++) {
            const int c = l8 + 8 * (HC_UW * rd + j);
            if (c < nl) {
                const uint4 w = wc[j];
#pragma unroll
                for (int b = 0; b < NB; b++) {
                    const int4 q = lq[(size_t)b * nl + c];
                    const float sc_q = ls[(size_t)b * nl + c];
                    int si = __dp4a((int)w.x, q.x, 0);
                    si = __dp4a((int)w.y, q.y, si);
                    si = __dp4a((int)w.z, q.z, si);
                    si = __dp4a((int)w.w, q.w, si);
                    acc[b] += sc_q * (float)si;
                }
            }
        }
#else
#pragma unroll
        for (int j = 0; j < HC_UW; j++) {
            const int c = l8 + 8 * (HC_UW * rd + j);
            if (c < nl) {
                float wf[16];
                q8_dec16(wc[j], wf);
                for (int b = 0; b < NB; b++) acc[b] += q8_acc(wf, sh + b * XS + c, CP);
            }
        }
#endif
        if (rdn == 0) {
            for (int b = 0; b < NB; b++) {
                float a = acc[b];
                a += __shfl_xor_sync(0xffffffffu, a, 4);
                a += __shfl_xor_sync(0xffffffffu, a, 2);
                a += __shfl_xor_sync(0xffffffffu, a, 1);
                float f = sigm(a * sc) * nv[b] / 4.0f;
                f += __shfl_xor_sync(0xffffffffu, f, 8);
                f += __shfl_xor_sync(0xffffffffu, f, 16);
                if (lane == 0) {
                    folded[(u64)b * hid + d] = f;
                    if (foldedh) stf(foldedh, (u64)b * hid + d, f, half);
                }
                acc[b] = 0.0f;
                nv[b] = nvn[b];
            }
            sc = scn;
        }
#pragma unroll
        for (int j = 0; j < HC_UW; j++) wc[j] = wn[j];
        d = dn;
        rd = rdn;
    }
}

#define Q4_HCQ(NB) \
    extern "C" __global__ void q4_hc_dq##NB(const u8* __restrict__ Wq, const float* __restrict__ rs, \
                                            const float* __restrict__ col, const void* __restrict__ Wi, \
                                            const float* __restrict__ x, float* __restrict__ part, int R, int lr, \
                                            int Wd, int cw, int half, float* __restrict__ low, \
                                            float* __restrict__ iw, u32* tick, int hc) \
    { hc_dq_t<NB>(Wq, rs, col, Wi, x, part, R, lr, Wd, cw, half, low, iw, tick, hc); } \
    extern "C" __global__ void q4_hc_uq4_##NB(const u8* __restrict__ Wq, const float* __restrict__ rs, \
                                              const float* __restrict__ col, const float* __restrict__ low, \
                                              const float* __restrict__ normed, float* __restrict__ folded, \
                                              void* __restrict__ foldedh, int hid, int lr, int R, int half) \
    { PDL_PRO(); hc_uq4_t<NB>(Wq, rs, col, low, normed, folded, foldedh, hid, lr, R, half); } \
    extern "C" __global__ void q4_hc_dqw##NB(const u8* __restrict__ Wq, const float* __restrict__ rs, \
                                             const float* __restrict__ col, const void* __restrict__ Wi, \
                                             const float* __restrict__ x, float* __restrict__ part, int R, int lr, \
                                             int Wd, int cw, int half, float* __restrict__ low, \
                                             float* __restrict__ iw, u32* tick, int hc) \
    { hc_dqw_t<NB>(Wq, rs, col, Wi, x, part, R, lr, Wd, cw, half, low, iw, tick, hc); } \
    extern "C" __global__ void q4_hc_uqw4_##NB(const u8* __restrict__ Wq, const float* __restrict__ rs, \
                                               const float* __restrict__ col, const float* __restrict__ low, \
                                               const float* __restrict__ normed, float* __restrict__ folded, \
                                               void* __restrict__ foldedh, int hid, int lr, int R, int half) \
    { hc_uqw4_t<NB>(Wq, rs, col, low, normed, folded, foldedh, hid, lr, R, half); }
Q4_HCQ(1) Q4_HCQ(2) Q4_HCQ(3) Q4_HCQ(4) Q4_HCQ(5) Q4_HCQ(6) Q4_HCQ(7) Q4_HCQ(8)
#endif

// A unit's expert: a raw slot (gate, up and down at 0, sgu, 2 sgu) or, with bit 63 set, the address of three
// pointers {gate, up, down} (an expert read in place from pinned host memory, whose matrices the file keeps apart).
__device__ __forceinline__ void unit_parts(u64 slot, u64 sgu, u64& g, u64& u, u64& dn) {
    if (slot >> 63) {
        const u64* ds = (const u64*)(slot & 0x7fffffffffffffffull);
        g = ds[0]; u = ds[1]; dn = ds[2];
    } else {
        g = slot; u = slot + sgu; dn = slot + 2 * sgu;
    }
}

// A unit of the expert kernels: one expert's raw slot and up to Q4_UR token
// rows that picked it, as 2 + Q4_UR words (slot lo, hi, then the rows, -1
// from the first free place on).
#ifndef Q4_UR
#define Q4_UR 4
#endif
// Words of a matrix row a lane reads ahead: gate and up together, down.
#ifndef EXP_STAGE2
#define EXP_STAGE2 0
#endif
#ifndef EXP_NOW
#define EXP_NOW 0
#endif
#ifndef Q4_GW
#define Q4_GW 3
#endif
#ifndef Q4_DW
#define Q4_DW 4
#endif

// One group of a row against the staged input of a unit row: the nibbles of
// the 16 bytes minus the bias of 8, times the group's scale.
__device__ __forceinline__ float q4_group(const uint4 w, float lc, const float* p, int GP, float gsum) {
    float a = nib8(w.x, p, GP, 0.0f);
    a = nib8(w.y, p + 8 * GP, GP, a);
    a = nib8(w.z, p + 16 * GP, GP, a);
    a = nib8(w.w, p + 24 * GP, GP, a);
    return lc * (a - gsum);
}

// The staged inputs of the expert kernels: XS_CONTIG lays a group's 32 values side by side (a row of XC_G floats,
// 16-byte aligned, so a lane reads them with eight 128-bit loads at fixed offsets; the stride of 36 keeps the
// eight lanes of a phase on distinct banks). The old layout (value k of group g at k * GP + g) cost a load and an
// address multiply per weight. Same values, same order of summation.
#ifndef XS_CONTIG
#define XS_CONTIG 0
#endif
#ifndef STG_N
#define STG_N 8
#endif
#define XC_G 36
__device__ __forceinline__ float q4_group_c(const uint4 w, float lc, const float* p, float gsum) {
    const float4* q = (const float4*)p;
    const u32 ws[4] = {w.x, w.y, w.z, w.w};
    float a = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; m++) {
        const float4 A = q[2 * m], B = q[2 * m + 1];
        const u32 x = ws[m];
        a += u2f_small(x & 15u) * A.x;
        a += u2f_small((x >> 4) & 15u) * A.y;
        a += u2f_small((x >> 8) & 15u) * A.z;
        a += u2f_small((x >> 12) & 15u) * A.w;
        a += u2f_small((x >> 16) & 15u) * B.x;
        a += u2f_small((x >> 20) & 15u) * B.y;
        a += u2f_small((x >> 24) & 15u) * B.z;
        a += u2f_small(x >> 28) * B.w;
    }
    return lc * (a - gsum);
}
// The int8 path of the expert kernels (EXP_DP4A, the fast precision): a unit row's inputs are quantized per group of
// 32 to int8 with the group's scale amax/127, packed so that one __dp4a meets four nibbles of a weight word: word m
// of a group pairs (x[8m], x[8m+2], x[8m+4], x[8m+6]) with its low nibbles and (x[8m+1], ...) with its high ones.
// A group is XQ_G ints: E0 O0 E1 O1 E2 O2 E3 O3, the scale, the sum of the 32 codes (the bias of 8 comes off it).
#ifndef EXP_DP4A
#define EXP_DP4A 0
#endif
#define XQ_G 12
// Stage `cnt` rows of n floats (row j at base + row(j) * n) as int8 groups; 8 threads a group.
__device__ __forceinline__ void stage_q8(int* xq, const float* base, int n, const u32* idx, u64 row0, int cnt, int tid, int T)
{
    const int gpr = n >> 5, tot = cnt * gpr * 8;
    for (int t8 = tid; t8 < tot; t8 += T) {
        const unsigned am = __activemask();
        const int gq = t8 >> 3, sub = t8 & 7;
        const int j = gq / gpr, g = gq - j * gpr;
        const u64 row = idx ? (u64)idx[j] : row0 + j;
        const float4 v = ((const float4*)(base + row * n + g * 32))[sub];
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        m = fmaxf(m, __shfl_xor_sync(am, m, 1));
        m = fmaxf(m, __shfl_xor_sync(am, m, 2));
        m = fmaxf(m, __shfl_xor_sync(am, m, 4));
        const float sc = m > 0.0f ? m / 127.0f : 1.0f, inv = m > 0.0f ? 127.0f / m : 0.0f;
        const int q0 = __float2int_rn(v.x * inv), q1 = __float2int_rn(v.y * inv);
        const int q2 = __float2int_rn(v.z * inv), q3 = __float2int_rn(v.w * inv);
        int sum = q0 + q1 + q2 + q3;
        sum += __shfl_xor_sync(am, sum, 1);
        sum += __shfl_xor_sync(am, sum, 2);
        sum += __shfl_xor_sync(am, sum, 4);
        const int p0 = __shfl_xor_sync(am, q0, 1), p1 = __shfl_xor_sync(am, q1, 1);
        const int p2 = __shfl_xor_sync(am, q2, 1), p3 = __shfl_xor_sync(am, q3, 1);
        int* dst = xq + (u64)gq * XQ_G;
        if ((sub & 1) == 0) dst[sub] = pack4(q0, q2, p0, p2);
        else dst[sub] = pack4(p1, p3, q1, q3);
        if (sub == 0) { dst[8] = __float_as_int(sc); dst[9] = sum; }
    }
}
// One q4tp group of a row against an int8-staged group: lc * scale * (sum of nibble * code - 8 * sum of codes).
__device__ __forceinline__ float q4_group_q8(const uint4 w, float lc, const int* g) {
    const int4 a = *(const int4*)g, b = *(const int4*)(g + 4);
    const int M = 0x0F0F0F0F;
    int s = 0;
    s = __dp4a((int)(w.x & M), a.x, s);
    s = __dp4a((int)((w.x >> 4) & M), a.y, s);
    s = __dp4a((int)(w.y & M), a.z, s);
    s = __dp4a((int)((w.y >> 4) & M), a.w, s);
    s = __dp4a((int)(w.z & M), b.x, s);
    s = __dp4a((int)((w.z >> 4) & M), b.y, s);
    s = __dp4a((int)(w.w & M), b.z, s);
    s = __dp4a((int)((w.w >> 4) & M), b.w, s);
    return lc * __int_as_float(g[8]) * (float)(s - 8 * g[9]);
}

// The int8 path of the q2tp gate/up (EXP_DP4A2, CMF_QWEN_Q2_DP4A=1; off until its KL is checked): the groups of
// stage_q8, packed for 2-bit weights. Int 4m + k of a group holds (x[16m + k], x[16m + k + 4], x[16m + k + 8],
// x[16m + k + 12]), the inputs of crumb k of the four bytes of weight word m, so ((w >> 2k) & 0x03030303) meets them
// in one __dp4a. Same XQ_G ints a group: the eight packed, the scale, the sum of the 32 codes.
#ifndef EXP_DP4A2
#define EXP_DP4A2 0
#endif
__device__ __forceinline__ void stage_q8_2(int* xq, const float* base, int n, const u32* idx, u64 row0, int cnt, int tid, int T)
{
    const int gpr = n >> 5, tot = cnt * gpr * 8;
    for (int t8 = tid; t8 < tot; t8 += T) {
        const unsigned am = __activemask();
        const int gq = t8 >> 3, sub = t8 & 7;
        const int j = gq / gpr, g = gq - j * gpr;
        const u64 row = idx ? (u64)idx[j] : row0 + j;
        const float4 v = ((const float4*)(base + row * n + g * 32))[sub];
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        m = fmaxf(m, __shfl_xor_sync(am, m, 1));
        m = fmaxf(m, __shfl_xor_sync(am, m, 2));
        m = fmaxf(m, __shfl_xor_sync(am, m, 4));
        const float sc = m > 0.0f ? m / 127.0f : 1.0f, inv = m > 0.0f ? 127.0f / m : 0.0f;
        const int q0 = __float2int_rn(v.x * inv), q1 = __float2int_rn(v.y * inv);
        const int q2 = __float2int_rn(v.z * inv), q3 = __float2int_rn(v.w * inv);
        int sum = q0 + q1 + q2 + q3;
        sum += __shfl_xor_sync(am, sum, 1);
        sum += __shfl_xor_sync(am, sum, 2);
        sum += __shfl_xor_sync(am, sum, 4);
        // this thread has x[4 sub + t] (t = 0..3): crumb t of byte s = sub & 3 of word sub >> 2. A 4 x 4 byte
        // transpose over the quad of lanes gives lane s int 4 (sub >> 2) + s: its byte b is code s of lane b.
        const u32 p = (u32)pack4(q0, q1, q2, q3);
        const int s = sub & 3;
        u32 o = p & (0xFFu << (8 * s));
#pragma unroll
        for (int x = 1; x < 4; x++) {
            const int b = s ^ x;
            // the partner lane b wants our code b and sends its code s, which goes to byte b
            const u32 got = (u32)__shfl_xor_sync(am, (int)((p >> (8 * b)) & 0xFFu), x);
            o |= got << (8 * b);
        }
        int* dst = xq + (u64)gq * XQ_G;
        dst[sub] = (int)o;
        if (sub == 0) { dst[8] = __float_as_int(sc); dst[9] = sum; }
    }
}
// One q2tp group of a row against a stage_q8_2 group: a code c stands for c - 1.5, so the dot is
// lc * scale * (2 * sum of crumb * code - 3 * sum of codes) / 2, exact in integers up to the last product.
__device__ __forceinline__ float q2_group_q8(const uint2 w, float lc, const int* g) {
    const int4 a = *(const int4*)g, b = *(const int4*)(g + 4);
    const u32 M = 0x03030303u;
    int s = 0;
    s = __dp4a((int)(w.x & M), a.x, s);
    s = __dp4a((int)((w.x >> 2) & M), a.y, s);
    s = __dp4a((int)((w.x >> 4) & M), a.z, s);
    s = __dp4a((int)((w.x >> 6) & M), a.w, s);
    s = __dp4a((int)(w.y & M), b.x, s);
    s = __dp4a((int)((w.y >> 2) & M), b.y, s);
    s = __dp4a((int)((w.y >> 4) & M), b.z, s);
    s = __dp4a((int)((w.y >> 6) & M), b.w, s);
    return lc * __int_as_float(g[8]) * 0.5f * (float)(2 * s - 3 * g[9]);
}

// Rows of a unit's input in the side-by-side layout: element i of row j at j * XS + (i >> 5) * XC_G + (i & 31).
__device__ __forceinline__ void stage_contig(float* xs, const float* base, int n, const u32* idx, u64 row0, int cnt,
                                             int XS, int tid, int T)
{
    const int n4 = n >> 2, tot = cnt * n4;
    for (int m0 = tid; m0 < tot; m0 += T * STG_N) {
        float4 v[STG_N];
#pragma unroll
        for (int k = 0; k < STG_N; k++) {
            const int m = m0 + k * T;
            if (m < tot) {
                const int j = m / n4;
                const u64 row = idx ? (u64)idx[j] : row0 + j;
                v[k] = ((const float4*)(base + row * n))[m - j * n4];
            }
        }
#pragma unroll
        for (int k = 0; k < STG_N; k++) {
            const int m = m0 + k * T;
            if (m < tot) {
                const int j = m / n4, i = (m - j * n4) * 4;
                *(float4*)(xs + (u64)j * XS + (i >> 5) * XC_G + (i & 31)) = v[k];
            }
        }
    }
}

// One 2-bit group of a row against the staged input of a unit row: the codes (0..3) minus 1.5, times the group's scale.
__device__ __forceinline__ float q2_group(const uint2 w, float lc, const float* p, int GP, float gsum) {
    float a = crumb16(w.x, p, GP, 0.0f);
    a = crumb16(w.y, p + 16 * GP, GP, a);
    return lc * (a - gsum);
}

#ifdef EXP_CLK
__device__ unsigned long long* g_clk;
#endif
// Rows of an expert unit's input into shared memory in the transposed layout xs[row][i & 31][i >> 5] (stride GP):
// float4 loads, STG_N of them in flight per thread before the first store (the old element-at-a-time loop waited
// out the L2 latency on each element and was most of an expert kernel's time).
#ifndef STG_N
#define STG_N 8
#endif
__device__ __forceinline__ void stage_scatter(float* xs, const float* base, int n, const u32* idx, u64 row0, int cnt,
                                              int XS, int GP, int tid, int T)
{
    const int n4 = n >> 2, tot = cnt * n4;
    for (int m0 = tid; m0 < tot; m0 += T * STG_N) {
        float4 v[STG_N];
#pragma unroll
        for (int k = 0; k < STG_N; k++) {
            const int m = m0 + k * T;
            if (m < tot) {
                const int j = m / n4;
                const u64 row = idx ? (u64)idx[j] : row0 + j;
                v[k] = ((const float4*)(base + row * n))[m - j * n4];
            }
        }
#pragma unroll
        for (int k = 0; k < STG_N; k++) {
            const int m = m0 + k * T;
            if (m < tot) {
                const int j = m / n4, i = (m - j * n4) * 4;
                float* xj = xs + j * XS;
                xj[(i & 31) * GP + (i >> 5)] = v[k].x;
                xj[((i + 1) & 31) * GP + ((i + 1) >> 5)] = v[k].y;
                xj[((i + 2) & 31) * GP + ((i + 2) >> 5)] = v[k].z;
                xj[((i + 3) & 31) * GP + ((i + 3) >> 5)] = v[k].w;
            }
        }
    }
}

// Gate and up of the round's units, straight from the raw slots:
// act [U * Q4_UR][inter] = silu(gate x) * (up x) for each row of a unit,
// folded [n][hid]. Grid (ceil(inter / rb), U): a block does `rb` rows of both
// matrices, its warps a row at a time; the rows' scale ladders sit in shared
// memory. A weight is read once for all the rows of the unit.
extern "C" __global__ void q4_exp_gu(const u32* __restrict__ units, const float* __restrict__ folded,
                                     float* __restrict__ act, int inter, int hid, int rb)
{ PDL_PRO();
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64 slot = (u64)un[0] | ((u64)un[1] << 32);
    if (!slot) return;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    const int gpr = hid >> 5, GP = gpr | 1, XS = 32 * GP, stride = (gpr * 5 + 7) / 8;
    const u64 params_off = (u64)inter * gpr * 16, codes_off = params_off + (u64)inter * 4;
    const u64 sgu = codes_off + (u64)inter * stride;
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    (void)pd;
    float* xs = sh;                 // [cnt][32][GP]
#if EXP_DP4A
    (void)XS;
    float* lad = xs + cnt * gpr * XQ_G;  // [2][rb][32], after the int8 groups (`Core::gate_sh`)
#else
    float* gs = xs + cnt * XS;      // [cnt][gpr]
    float* lad = gs + cnt * gpr;    // [2][rb][32]
#endif
    const int r0 = blockIdx.x * rb;
    // the words of this warp's rows in one sequence: row q, word it; the first round is asked for before the staging
    const int nit = (gpr + 31) >> 5;
    const int nz = warp < rb ? ((rb - warp + NW - 1) / NW) * nit : 0;
    const u8* mg = (const u8*)pg;
    const u8* mu = (const u8*)pu;
    uint4 wg[Q4_GW], wu[Q4_GW];
    int cg[Q4_GW], cu[Q4_GW];
    auto ask = [&](int z0) {
#pragma unroll
        for (int k = 0; k < Q4_GW; k++) {
            const int z = z0 + k;
            if (z < nz) {
                const int q = z / nit, g = lane + 32 * (z - q * nit), r = r0 + warp + q * NW;
                if (r < inter && g < gpr && !EXP_NOW) {
                    wg[k] = ((const uint4*)(mg + (u64)r * gpr * 16))[g];
                    wu[k] = ((const uint4*)(mu + (u64)r * gpr * 16))[g];
                    cg[k] = q4_code(mg + codes_off + (u64)r * stride, g, stride);
                    cu[k] = q4_code(mu + codes_off + (u64)r * stride, g, stride);
                }
            }
        }
    };
    ask(0);
#if EXP_DP4A
    stage_q8((int*)xs, folded, hid, un + 2, 0, cnt, tid, T);
#elif !defined(EXP_NOSTAGE)
    stage_scatter(xs, folded, hid, un + 2, 0, cnt, XS, GP, tid, T);
#if EXP_STAGE2
    __syncthreads();
    stage_scatter(xs, folded, hid, un + 2, 0, cnt, XS, GP, tid, T);
#endif
#endif
    if (tid < 2 * rb) {
        const int m = tid / rb, r = r0 + tid - m * rb;
        if (r < inter) q4_ladder((const u16*)((m ? pu : pg) + params_off + (u64)r * 4), lad + tid * 32);
    }
    __syncthreads();
#if !defined(EXP_NOSTAGE) && !EXP_DP4A
    for (int i = tid; i < cnt * gpr; i += T) {
        const int j = i / gpr, g = i - j * gpr;
        const float* p = xs + j * XS + g;
        float s = 0.0f;
        for (int k = 0; k < 32; k++) s += p[k * GP];
        gs[i] = 8.0f * s;
    }
#endif
    __syncthreads();
    float ag[Q4_UR], au[Q4_UR];
    for (int j = 0; j < Q4_UR; j++) { ag[j] = 0.0f; au[j] = 0.0f; }
    for (int z0 = 0; z0 < nz; z0 += Q4_GW) {
        if (z0 > 0) ask(z0);
        for (int k = 0; k < Q4_GW; k++) {
            const int z = z0 + k;
            if (z >= nz) break;
            const int q = z / nit, it = z - q * nit, g = lane + 32 * it, i = warp + q * NW, r = r0 + i;
            if (r >= inter) break;
            if (g < gpr) {
                const float lg = lad[i * 32 + cg[k]], lu = lad[(rb + i) * 32 + cu[k]];
                for (int j = 0; j < cnt; j++) {
#if EXP_DP4A
                    const int* qg = (const int*)xs + ((u64)j * gpr + g) * XQ_G;
                    ag[j] += q4_group_q8(wg[k], lg, qg);
                    au[j] += q4_group_q8(wu[k], lu, qg);
#else
                    const float* p = xs + j * XS + g;
                    const float gsum = gs[j * gpr + g];
                    ag[j] += q4_group(wg[k], lg, p, GP, gsum);
                    au[j] += q4_group(wu[k], lu, p, GP, gsum);
#endif
                }
            }
            if (it == nit - 1) {
                for (int j = 0; j < cnt; j++) {
                    float a = ag[j], b = au[j];
                    for (int o = 16; o > 0; o >>= 1) {
                        a += __shfl_xor_sync(0xffffffffu, a, o);
                        b += __shfl_xor_sync(0xffffffffu, b, o);
                    }
                    if (lane == 0) act[((u64)blockIdx.y * Q4_UR + j) * inter + r] = silu_f(a) * b;
                    ag[j] = 0.0f;
                    au[j] = 0.0f;
                }
            }
        }
    }
}

// Gate and up of q2tp experts (2-bit codes, rung 0 = zero): the same as q4_exp_gu with 8-byte groups.
extern "C" __global__ void q4_exp_gu2(const u32* __restrict__ units, const float* __restrict__ folded,
                                     float* __restrict__ act, int inter, int hid, int rb)
{ PDL_PRO();
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64 slot = (u64)un[0] | ((u64)un[1] << 32);
    if (!slot) return;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    const int gpr = hid >> 5, GP = gpr | 1, XS = 32 * GP, stride = (gpr * 5 + 7) / 8;
    const u64 params_off = (u64)inter * gpr * 8, codes_off = params_off + (u64)inter * 4;
    const u64 sgu = codes_off + (u64)inter * stride;
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    (void)pd;
    float* xs = sh;                 // [cnt][32][GP]; the int8 path's [cnt][gpr][XQ_G] fits in it
    float* gs = xs + cnt * XS;      // [cnt][gpr]
    float* lad = gs + cnt * gpr;    // [2][rb][32]
    const int r0 = blockIdx.x * rb;
#if EXP_DP4A2
    stage_q8_2((int*)xs, folded, hid, un + 2, 0, cnt, tid, T);
#else
    stage_scatter(xs, folded, hid, un + 2, 0, cnt, XS, GP, tid, T);
#if EXP_STAGE2
    __syncthreads();
    stage_scatter(xs, folded, hid, un + 2, 0, cnt, XS, GP, tid, T);
#endif
#endif
    if (tid < 2 * rb) {
        const int m = tid / rb, r = r0 + tid - m * rb;
        if (r < inter) q2_ladder((const u16*)((m ? pu : pg) + params_off + (u64)r * 4), lad + tid * 32);
    }
    __syncthreads();
#if !EXP_DP4A2
    for (int i = tid; i < cnt * gpr; i += T) {
        const int j = i / gpr, g = i - j * gpr;
        const float* p = xs + j * XS + g;
        float s = 0.0f;
        for (int k = 0; k < 32; k++) s += p[k * GP];
        gs[i] = 1.5f * s;
    }
    __syncthreads();
#endif
    // the words of this warp's rows in one sequence: row q, word it
    const int nit = (gpr + 31) >> 5;
    const int nz = warp < rb ? ((rb - warp + NW - 1) / NW) * nit : 0;
    const u8* mg = (const u8*)pg;
    const u8* mu = (const u8*)pu;
    float ag[Q4_UR], au[Q4_UR];
    for (int j = 0; j < Q4_UR; j++) { ag[j] = 0.0f; au[j] = 0.0f; }
    for (int z0 = 0; z0 < nz; z0 += Q4_GW) {
        uint2 wg[Q4_GW], wu[Q4_GW];
        float lg[Q4_GW], lu[Q4_GW];
        for (int k = 0; k < Q4_GW; k++) {
            const int z = z0 + k;
            if (z < nz) {
                const int q = z / nit, g = lane + 32 * (z - q * nit), i = warp + q * NW, r = r0 + i;
                if (r < inter && g < gpr) {
                    wg[k] = ((const uint2*)(mg + (u64)r * gpr * 8))[g];
                    wu[k] = ((const uint2*)(mu + (u64)r * gpr * 8))[g];
                    lg[k] = lad[i * 32 + q4_code(mg + codes_off + (u64)r * stride, g, stride)];
                    lu[k] = lad[(rb + i) * 32 + q4_code(mu + codes_off + (u64)r * stride, g, stride)];
                }
            }
        }
        for (int k = 0; k < Q4_GW; k++) {
            const int z = z0 + k;
            if (z >= nz) break;
            const int q = z / nit, it = z - q * nit, g = lane + 32 * it, i = warp + q * NW, r = r0 + i;
            if (r >= inter) break;
            if (g < gpr) {
                for (int j = 0; j < cnt; j++) {
#if EXP_DP4A2
                    const int* qg = (const int*)xs + ((u64)j * gpr + g) * XQ_G;
                    ag[j] += q2_group_q8(wg[k], lg[k], qg);
                    au[j] += q2_group_q8(wu[k], lu[k], qg);
#else
                    const float* p = xs + j * XS + g;
                    const float gsum = gs[j * gpr + g];
                    ag[j] += q2_group(wg[k], lg[k], p, GP, gsum);
                    au[j] += q2_group(wu[k], lu[k], p, GP, gsum);
#endif
                }
            }
            if (it == nit - 1) {
                for (int j = 0; j < cnt; j++) {
                    float a = ag[j], b = au[j];
                    for (int o = 16; o > 0; o >>= 1) {
                        a += __shfl_xor_sync(0xffffffffu, a, o);
                        b += __shfl_xor_sync(0xffffffffu, b, o);
                    }
                    if (lane == 0) act[((u64)blockIdx.y * Q4_UR + j) * inter + r] = silu_f(a) * b;
                    ag[j] = 0.0f;
                    au[j] = 0.0f;
                }
            }
        }
    }
}

// Down of the round's units: part [U * Q4_UR][hid] = down act for each row of
// a unit. Grid (ceil(hid / rb), U): a block does `rb` output rows of one
// unit, its warps a row at a time.
extern "C" __global__ void q4_exp_d(const u32* __restrict__ units, const float* __restrict__ act,
                                    float* __restrict__ part, int inter, int hid, int rb, unsigned long long sgu)
{ PDL_PRO();
#ifdef EXP_CLK
    u64 tk[5];
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tk[0]));
#endif
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64 slot = (u64)un[0] | ((u64)un[1] << 32);
    if (!slot) return;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    const int gpr = inter >> 5, GP = gpr | 1, XS = XS_CONTIG ? gpr * XC_G : 32 * GP, stride = (gpr * 5 + 7) / 8;
    const u64 params_off = (u64)hid * gpr * 16, codes_off = params_off + (u64)hid * 4;
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    const u8* mat = (const u8*)pd;
    float* xs = sh;                 // [cnt][32][GP]
    float* gs = xs + cnt * XS;      // [cnt][gpr]
    float* lad = gs + cnt * gpr;    // [rb][32]
    const int r0 = blockIdx.x * rb;
#if EXP_DP4A
    stage_q8((int*)xs, act, inter, nullptr, (u64)blockIdx.y * Q4_UR, cnt, tid, T);
#elif !defined(EXP_NOSTAGE)
#if XS_CONTIG
    stage_contig(xs, act, inter, nullptr, (u64)blockIdx.y * Q4_UR, cnt, XS, tid, T);
#else
    stage_scatter(xs, act, inter, nullptr, (u64)blockIdx.y * Q4_UR, cnt, XS, GP, tid, T);
#endif
#if EXP_STAGE2
    __syncthreads();
    stage_scatter(xs, act, inter, nullptr, (u64)blockIdx.y * Q4_UR, cnt, XS, GP, tid, T);
#endif
#endif
    if (tid < rb && r0 + tid < hid) q4_ladder((const u16*)(mat + params_off + (u64)(r0 + tid) * 4), lad + tid * 32);
    __syncthreads();
#ifdef EXP_CLK
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tk[1]));
#endif
#if !defined(EXP_NOSTAGE) && !EXP_DP4A
    for (int i = tid; i < cnt * gpr; i += T) {
        const int j = i / gpr, g = i - j * gpr;
#if XS_CONTIG
        const float* p = xs + j * XS + g * XC_G;
        float s = 0.0f;
        for (int k = 0; k < 32; k++) s += p[k];
#else
        const float* p = xs + j * XS + g;
        float s = 0.0f;
        for (int k = 0; k < 32; k++) s += p[k * GP];
#endif
        gs[i] = 8.0f * s;
    }
#endif
    __syncthreads();
#ifdef EXP_CLK
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tk[2]));
#endif
    const int nit = (gpr + 31) >> 5;
    const int nz = warp < rb ? ((rb - warp + NW - 1) / NW) * nit : 0;
    float acc[Q4_UR];
    for (int j = 0; j < Q4_UR; j++) acc[j] = 0.0f;
    for (int z0 = 0; z0 < nz; z0 += Q4_DW) {
        uint4 w[Q4_DW];
        float lc[Q4_DW];
        for (int k = 0; k < Q4_DW; k++) {
            const int z = z0 + k;
            if (z < nz) {
                const int q = z / nit, g = lane + 32 * (z - q * nit), i = warp + q * NW, r = r0 + i;
                if (r < hid && g < gpr && !EXP_NOW) {
                    w[k] = ((const uint4*)(mat + (u64)r * gpr * 16))[g];
                    lc[k] = lad[i * 32 + q4_code(mat + codes_off + (u64)r * stride, g, stride)];
                }
            }
        }
        for (int k = 0; k < Q4_DW; k++) {
            const int z = z0 + k;
            if (z >= nz) break;
            const int q = z / nit, it = z - q * nit, g = lane + 32 * it, i = warp + q * NW, r = r0 + i;
            if (r >= hid) break;
            if (g < gpr) {
#ifdef EXP_NOMATH
                for (int j = 0; j < cnt; j++) acc[j] += lc[k] * __int_as_float((int)((w[k].x ^ w[k].y ^ w[k].z ^ w[k].w) & 0x3f7fffffu));
#elif EXP_DP4A
                for (int j = 0; j < cnt; j++) acc[j] += q4_group_q8(w[k], lc[k], (const int*)xs + ((u64)j * gpr + g) * XQ_G);
#elif XS_CONTIG
                for (int j = 0; j < cnt; j++) acc[j] += q4_group_c(w[k], lc[k], xs + j * XS + g * XC_G, gs[j * gpr + g]);
#else
                for (int j = 0; j < cnt; j++) acc[j] += q4_group(w[k], lc[k], xs + j * XS + g, GP, gs[j * gpr + g]);
#endif
            }
            if (it == nit - 1) {
                for (int j = 0; j < cnt; j++) {
                    float a = acc[j];
                    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                    if (lane == 0) part[((u64)blockIdx.y * Q4_UR + j) * hid + r] = a;
                    acc[j] = 0.0f;
                }
            }
        }
    }
#ifdef EXP_CLK
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tk[3]));
    __syncthreads();
    if (tid == 0 && g_clk) {
        u64* o = g_clk + ((u64)blockIdx.y * gridDim.x + blockIdx.x) * 4;
        o[0] = tk[0]; o[1] = tk[1]; o[2] = tk[2]; o[3] = tk[3];
    }
#endif
}


// The down projection of the int8 path with four lanes a row: lane (rr, sub) takes groups sub * GPL .. of row
// rr of its warp's eight, so all 32 lanes work (one group a lane left 12 of 32 idle with 640-wide rows) and a lane
// has GPL words in flight. `rb` rows a block (a multiple of 8 * warps for full use).
extern "C" __global__ void q4_exp_d4(const u32* __restrict__ units, const float* __restrict__ act,
                                     float* __restrict__ part, int inter, int hid, int rb, unsigned long long sgu)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64 slot = (u64)un[0] | ((u64)un[1] << 32);
    if (!slot) { PDL_PRO(); return; }
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    const int gpr = inter >> 5, stride = (gpr * 5 + 7) / 8;
    const u64 params_off = (u64)hid * gpr * 16, codes_off = params_off + (u64)hid * 4;
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    const u8* mat = (const u8*)pd;
    int* xq = (int*)sh;                                  // [cnt][gpr][XQ_G]
    float* lad = sh + Q4_UR * gpr * XQ_G;                // [rb][32]
    const int r0 = blockIdx.x * rb, rr = lane >> 2, sub = lane & 3, GPL = (gpr + 3) >> 2;
    uint4 w[8];
    int cd[8];
    auto ask = [&](int r) {
        const u8* codes = mat + codes_off + (u64)r * stride;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const int g = sub * GPL + q;
            if (q < GPL && g < gpr) {
                w[q] = ((const uint4*)(mat + (u64)r * gpr * 16))[g];
                cd[q] = q4_code(codes, g, stride);
            }
        }
    };
    // the units are older than the kernel before this one (gate and up): the first rows' weights and the rungs'
    // parameters are read before the wait for its output
    if (warp * 8 + rr < rb && r0 + warp * 8 + rr < hid) ask(r0 + warp * 8 + rr);
    u16 lp[2] = {0, 0};
    const bool lin = tid < rb && r0 + tid < hid;
    if (lin) {
        const u16* pp = (const u16*)(mat + params_off + (u64)(r0 + tid) * 4);
        lp[0] = pp[0];
        lp[1] = pp[1];
    }
    PDL_PRO();
    stage_q8(xq, act, inter, nullptr, (u64)blockIdx.y * Q4_UR, cnt, tid, T);
    if (lin) q4_ladder(lp, lad + tid * 32);
    for (int i = tid + T; i < rb; i += T)
        if (r0 + i < hid) q4_ladder((const u16*)(mat + params_off + (u64)(r0 + i) * 4), lad + i * 32);
    __syncthreads();
    for (int base = warp * 8; base < rb; base += NW * 8) {
        const int i = base + rr, r = r0 + i;
        const bool ok = i < rb && r < hid;
        if (ok && base != warp * 8) ask(r);
        float acc[Q4_UR];
        for (int j = 0; j < Q4_UR; j++) acc[j] = 0.0f;
        if (ok) {
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const int g = sub * GPL + q;
                if (q < GPL && g < gpr)
                    for (int j = 0; j < cnt; j++) acc[j] += q4_group_q8(w[q], lad[i * 32 + cd[q]], xq + ((u64)j * gpr + g) * XQ_G);
            }
        }
        for (int j = 0; j < cnt; j++) {
            float a = acc[j];
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            a += __shfl_xor_sync(0xffffffffu, a, 2);
            if (ok && sub == 0) part[((u64)blockIdx.y * Q4_UR + j) * hid + r] = a;
        }
    }
}

// The weighted sum of a token's picks: blk [n][hid] = sum over its K places
// of w_k * part[ref[t][k]] (ref < 0: no pick), with w_k = wts[t][k] for a
// routed pick and, for place `topk` (the shared expert),
// sigmoid(logits[t][gcol]) or 1 (gcol < 0).
extern "C" __global__ void q4_exp_sum(const int* __restrict__ ref, const float* __restrict__ part,
                                      const float* __restrict__ wts, const float* __restrict__ logits,
                                      float* __restrict__ blk, int n, int K, int topk, int hid, int R, int gcol)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 t = i / hid, r = i - t * hid;
    const bool in = i < (u64)n * hid;
    float a = 0.0f;
    if (K <= 12) {
        // the route, its units and the router's logits are older than the kernel before this one (the down products):
        // read before the wait for it; then every place's value at once
        int p[12];
        float w[12], v[12];
#pragma unroll
        for (int k = 0; k < 12; k++) {
            p[k] = -1;
            if (in && k < K) {
                p[k] = ref[t * K + k];
                w[k] = k < topk ? wts[t * topk + k] : (gcol < 0 ? 1.0f : sigm(logits[t * R + gcol]));
            }
        }
        PDL_PRO();
        if (!in) return;
#pragma unroll
        for (int k = 0; k < 12; k++)
            if (p[k] >= 0) v[k] = part[(u64)p[k] * hid + r];
#pragma unroll
        for (int k = 0; k < 12; k++)
            if (p[k] >= 0) a += w[k] * v[k];
        blk[i] = a;
        return;
    }
    PDL_PRO();
    if (!in) return;
    for (int k = 0; k < K; k++) {
        const int p = ref[t * K + k];
        if (p < 0) continue;
        const float wk = k < topk ? wts[t * topk + k] : (gcol < 0 ? 1.0f : sigm(logits[t * R + gcol]));
        a += wk * part[(u64)p * hid + r];
    }
    blk[i] = a;
}

extern "C" __global__ void q4_exp_sum4(const int* __restrict__ ref, const float* __restrict__ part,
                                       const float* __restrict__ wts, const float* __restrict__ logits,
                                       float* __restrict__ blk, int n, int K, int topk, int hid, int R, int gcol)
{
    const int hid4 = hid >> 2;
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 t = i / hid4, r4 = i - t * hid4;
    const bool in = i < (u64)n * hid4;
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4* __restrict__ p4 = (const float4*)part;
    if (K <= 12) {
        int p[12];
        float w[12];
        float4 v[12];
#pragma unroll
        for (int k = 0; k < 12; k++) {
            p[k] = -1;
            if (in && k < K) {
                p[k] = ref[t * K + k];
                w[k] = k < topk ? wts[t * topk + k] : (gcol < 0 ? 1.0f : sigm(logits[t * R + gcol]));
            }
        }
        PDL_PRO();
        if (!in) return;
#pragma unroll
        for (int k = 0; k < 12; k++)
            if (p[k] >= 0) v[k] = p4[(u64)p[k] * hid4 + r4];
#pragma unroll
        for (int k = 0; k < 12; k++)
            if (p[k] >= 0) {
                a.x += w[k] * v[k].x;
                a.y += w[k] * v[k].y;
                a.z += w[k] * v[k].z;
                a.w += w[k] * v[k].w;
            }
        ((float4*)blk)[i] = a;
        return;
    }
    PDL_PRO();
    if (!in) return;
    for (int k = 0; k < K; k++) {
        const int p = ref[t * K + k];
        if (p < 0) continue;
        const float wk = k < topk ? wts[t * topk + k] : (gcol < 0 ? 1.0f : sigm(logits[t * R + gcol]));
        const float4 vx = p4[(u64)p * hid4 + r4];
        a.x += wk * vx.x;
        a.y += wk * vx.y;
        a.z += wk * vx.z;
        a.w += wk * vx.w;
    }
    ((float4*)blk)[i] = a;
}

// The index of the largest value of each row [vocab] (a block per row), ties to the lower index.
extern "C" __global__ void q4_argmax(const float* __restrict__ rows, int* __restrict__ ids, int vocab)
{ PDL_PRO();
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    const float* l = rows + (u64)blockIdx.x * vocab;
    float best = -__int_as_float(0x7f800000);
    int at = 0x7fffffff;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = l[i];
        if (v > best) { best = v; at = i; }
    }
    bv[threadIdx.x] = best;
    bi[threadIdx.x] = at;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            const float v = bv[threadIdx.x + s];
            const int j = bi[threadIdx.x + s];
            if (v > bv[threadIdx.x] || (v == bv[threadIdx.x] && j < bi[threadIdx.x])) {
                bv[threadIdx.x] = v;
                bi[threadIdx.x] = j;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) ids[blockIdx.x] = bi[0] == 0x7fffffff ? 0 : bi[0];
}

__device__ __forceinline__ void argmax_better(float& best, int& at, float v, int j) {
    if (v > best || (v == best && j < at)) { best = v; at = j; }
}

extern "C" __global__ void q4_argmax_p(const float* __restrict__ rows, float* __restrict__ pval,
                                       int* __restrict__ pidx, int vocab, int parts)
{ PDL_PRO();
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int r = blockIdx.y, p = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int chunk = (vocab + parts - 1) / parts;
    const int lo = p * chunk, hi = min(lo + chunk, vocab);
    const float* l = rows + (u64)r * vocab;
    float best = -__int_as_float(0x7f800000);
    int at = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += blockDim.x) argmax_better(best, at, l[i], i);
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, at, o);
        argmax_better(best, at, ov, oi);
    }
    if (lane == 0) { bv[warp] = best; bi[warp] = at; }
    __syncthreads();
    if (tid == 0) {
        float rb = bv[0]; int ri = bi[0];
        for (int w = 1; w < (blockDim.x >> 5); w++) argmax_better(rb, ri, bv[w], bi[w]);
        pval[(u64)r * parts + p] = rb;
        pidx[(u64)r * parts + p] = ri;
    }
}

extern "C" __global__ void q4_argmax_m(const float* __restrict__ pval, const int* __restrict__ pidx,
                                       int* __restrict__ ids, int parts)
{ PDL_PRO();
    __shared__ float bv[64];
    __shared__ int bi[64];
    const int r = blockIdx.x, tid = threadIdx.x;
    bv[tid] = tid < parts ? pval[(u64)r * parts + tid] : -__int_as_float(0x7f800000);
    bi[tid] = tid < parts ? pidx[(u64)r * parts + tid] : 0x7fffffff;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) argmax_better(bv[tid], bi[tid], bv[tid + s], bi[tid + s]);
        __syncthreads();
    }
    if (tid == 0) ids[r] = bi[0] == 0x7fffffff ? 0 : bi[0];
}

// The rows [vocab] with their requests' penalties on them (`RowsTop::pen` in qwen4.rs), the numbers of the host's
// `apply_penalties`: a token of the text so far, a bit each at `marks`, or among the `n` drafts before the row, has its value
// divided by `rep` where it is above zero and multiplied elsewhere, then `pres` taken off. marks 0: the row as it is.
struct RowPen { const u32* marks; float rep, pres; int n; int held[7]; };
extern "C" __global__ void q4_rows_pen(const float4* __restrict__ rows, float4* __restrict__ out, const RowPen* __restrict__ at, int v4)
{ PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= v4) return;
    const RowPen p = at[r];
    const float4 q = rows[(u64)r * v4 + i];
    float v[4] = {q.x, q.y, q.z, q.w};
    u32 on = 0u;
    if (p.marks) {
        on = p.marks[i >> 3] >> (4 * (i & 7)) & 15u;
#pragma unroll
        for (int k = 0; k < 7; k++) if (k < p.n && p.held[k] >> 2 == i) on |= 1u << (p.held[k] & 3);
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
        if (on >> j & 1u) {
            if (p.rep != 1.0f) v[j] = v[j] > 0.0f ? v[j] / p.rep : v[j] * p.rep;
            if (p.pres != 0.0f) v[j] -= p.pres;
        }
    out[(u64)r * v4 + i] = make_float4(v[0], v[1], v[2], v[3]);
}

// What a sampler needs of each row [vocab] in place of the row (a sampled round, `RowsTop` in qwen4.rs), after q4_argmax:
// the values at most `below` under the row's largest with their ids, up to Q4_TOP_CAP of them in no order, their number,
// the sum of exp((x - max) * inv) over everything within `far` of the largest (a part of the row a block, the parts'
// sums apart: the host adds them in one order), and the values of up to four barred ids. `tag` marks this launch in the
// rows' counters, so nothing has to clear them. The vocabulary is a multiple of 4 * Q4_TOP_PARTS.
#define Q4_TOP_PARTS 64
#define Q4_TOP_CAP 256
struct RowTopOut { u64 count; float lmax; float bar[4]; u32 pad; float sum[Q4_TOP_PARTS]; int id[Q4_TOP_CAP]; float val[Q4_TOP_CAP]; };
extern "C" __global__ void __launch_bounds__(256) q4_rows_top(const float* __restrict__ rows, const int* __restrict__ ids,
                                                              RowTopOut* __restrict__ out, int vocab, float inv, float below, float far,
                                                              u32 tag, int b0, int b1, int b2, int b3)
{ PDL_PRO();
    __shared__ int li[Q4_TOP_CAP];
    __shared__ float lv[Q4_TOP_CAP];
    __shared__ float ws[8];
    __shared__ u32 found, base;
    const int r = blockIdx.y, p = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int chunk = vocab / Q4_TOP_PARTS / 4, lo = p * chunk;
    const float* row = rows + (u64)r * vocab;
    const float4* l = (const float4*)row;
    RowTopOut* o = out + r;
    if (tid == 0) found = 0u;
    __syncthreads();
    const float lmax = row[ids[r]], floor = lmax - below, low = lmax - far;
    float sum = 0.0f;
    for (int i = tid; i < chunk; i += 256) {
        const float4 q = l[lo + i];
        const float v[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (v[j] >= low) sum += __expf((v[j] - lmax) * inv);
            if (v[j] >= floor) {
                const u32 at = atomicAdd(&found, 1u);
                if (at < Q4_TOP_CAP) { li[at] = (lo + i) * 4 + j; lv[at] = v[j]; }
            }
        }
    }
    sum = wsum(sum);
    if (lane == 0) ws[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++) s += ws[w];
        o->sum[p] = s;
        if (p == 0) {
            const int b[4] = {b0, b1, b2, b3};
            o->lmax = lmax;
#pragma unroll
            for (int j = 0; j < 4; j++) o->bar[j] = b[j] >= 0 && b[j] < vocab ? row[b[j]] : -__int_as_float(0x7f800000);
        }
        base = 0u;
        if (found) {
            atomicMax((unsigned long long*)&o->count, (unsigned long long)tag << 32);
            base = (u32)atomicAdd((unsigned long long*)&o->count, (unsigned long long)found);
        }
    }
    __syncthreads();
    if (tid < (int)found && base + tid < Q4_TOP_CAP) { o->id[base + tid] = li[tid]; o->val[base + tid] = lv[tid]; }
}

// The teacher-forced score of each row [vocab] of `logits` (a block per row, as q4_argmax): lp[row] = the natural
// log-probability of target[row] under the row's softmax, arg[row] = the row's argmax, found and its ties resolved
// as q4_argmax does (the lower index; 0 for a row with no value above -inf). The max and the sum in double:
// m = max over the row, S = sum of exp(x - m), lp = (x[target] - m) - log(S). A row with a NaN logit gets a NaN lp
// (the NaN takes no part in the max and makes the sum NaN), a target outside the vocabulary a NaN lp too.
extern "C" __global__ void q4_score(const float* __restrict__ logits, const int* __restrict__ target,
                                    float* __restrict__ lp, int* __restrict__ arg, int vocab)
{ PDL_PRO();
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    __shared__ double bs[1024];
    const float* l = logits + (u64)blockIdx.x * vocab;
    float best = -__int_as_float(0x7f800000);
    int at = 0x7fffffff;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = l[i];
        if (v > best) { best = v; at = i; }
    }
    bv[threadIdx.x] = best;
    bi[threadIdx.x] = at;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            const float v = bv[threadIdx.x + s];
            const int j = bi[threadIdx.x + s];
            if (v > bv[threadIdx.x] || (v == bv[threadIdx.x] && j < bi[threadIdx.x])) {
                bv[threadIdx.x] = v;
                bi[threadIdx.x] = j;
            }
        }
        __syncthreads();
    }
    // every thread reads the row's max after the last barrier of the reduction
    const double m = (double)bv[0];
    double acc = 0.0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) acc += exp((double)l[i] - m);
    bs[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) bs[threadIdx.x] += bs[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int t = target[blockIdx.x];
        arg[blockIdx.x] = bi[0] == 0x7fffffff ? 0 : bi[0];
        if (t >= 0 && t < vocab) lp[blockIdx.x] = (float)(((double)l[t] - m) - log(bs[0]));
        else lp[blockIdx.x] = __int_as_float(0x7fc00000);
    }
}

// The teacher dump (`CMF_QWEN_TEACHER_DUMP`, `Teacher` of qwen4.rs): the k largest logits of each row of the
// vocabulary head and the row's log-sum-exp, on the card, so that only k ids and k logits a row cross the bus. The
// order: value descending, the lower id first among equal values. A NaN or +inf logit is never picked and takes no
// part in the max or the sum; a row that holds one gets a NaN log-sum-exp, the mark of a row the dump's reader
// drops (its other values still fill the top k). Two stages: a block of `q4_tk_part` takes one of `parts` equal
// parts of a row, then a block a row merges the parts' candidates (`q4_tk_merge`). Blocks of a multiple of 32
// threads, at most 1024.

// (va, ia) comes before (vb, ib).
__device__ __forceinline__ bool tk_first(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

// The block's first (v, i) in every thread; `sv`, `si`: a word a warp.
__device__ __forceinline__ void tk_reduce(float& v, int& i, float* sv, int* si)
{
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (tk_first(ov, oi, v, i)) { v = ov; i = oi; }
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = v; si[threadIdx.x >> 5] = i; }
    __syncthreads();
    v = sv[0];
    i = si[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); w++)
        if (tk_first(sv[w], si[w], v, i)) { v = sv[w]; i = si[w]; }
}

// The block's max (`sum` = 0) or sum (`sum` = 1) of v in every thread, the same order of terms in each.
__device__ __forceinline__ float tk_fold(float v, float* sv, int sum)
{
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        v = sum ? v + ov : fmaxf(v, ov);
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = sv[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); w++) r = sum ? r + sv[w] : fmaxf(r, sv[w]);
    return r;
}

// Stage one, a block per (part p, row r) of `rows [rows][vocab]`: the part's k first (ids, then the values' bits, in
// cand [rows][parts][2k]; slots past the part's values id -1 and -inf) and, over its values below +inf (not NaN,
// not +inf), its max, its sum of exp(x - max) and the count of the others in ms [rows][parts][3].
extern "C" __global__ void q4_tk_part(const float* __restrict__ rows, int* __restrict__ cand, float* __restrict__ ms,
                                      int vocab, int parts, int k)
{ PDL_PRO();
    __shared__ float sv[32];
    __shared__ int si[32];
    const float INF = __int_as_float(0x7f800000);
    const float NEG = -INF;
    const int p = blockIdx.x, r = blockIdx.y;
    const float* l = rows + (u64)r * vocab;
    const int len = (vocab + parts - 1) / parts;
    const int lo = min(vocab, p * len), hi = min(vocab, lo + len);
    // `x < INF` is false for NaN and +inf: those are counted, never used
    float m = NEG, nb = 0.0f;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const float x = l[i];
        if (x < INF) m = fmaxf(m, x);
        else nb += 1.0f;
    }
    m = tk_fold(m, sv, 0);
    nb = tk_fold(nb, sv, 1);
    float s = 0.0f;
    if (m > NEG)
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
            const float x = l[i];
            if (x < INF) s += expf(x - m);
        }
    s = tk_fold(s, sv, 1);
    if (threadIdx.x == 0) {
        ms[((u64)r * parts + p) * 3] = m;
        ms[((u64)r * parts + p) * 3 + 1] = s;
        ms[((u64)r * parts + p) * 3 + 2] = nb;
    }
    int* c = cand + ((u64)r * parts + p) * 2 * k;
    // round j: the first value ordered after the pick of round j - 1
    float pv = INF;
    int pi = -1;
    for (int j = 0; j < k; j++) {
        float bv = NEG;
        int bi = 0x7fffffff;
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
            const float v = l[i];
            if (v < INF && (v < pv || (v == pv && i > pi)) && tk_first(v, i, bv, bi)) { bv = v; bi = i; }
        }
        tk_reduce(bv, bi, sv, si);
        if (bi == 0x7fffffff) {
            for (int t = j + threadIdx.x; t < k; t += blockDim.x) { c[t] = -1; c[k + t] = __float_as_int(NEG); }
            break;
        }
        if (threadIdx.x == 0) { c[j] = bi; c[k + j] = __float_as_int(bv); }
        pv = bv;
        pi = bi;
    }
}

// Stage two, a block per row r: out [rows][2k + 1] = the row's k first ids (u32; 0xffffffff for an empty slot),
// their logits (f32 bits; -inf), the log-sum-exp over the whole row (f32 bits) from the parts' max and sum; NaN
// (0x7fc00000) when a part counted a NaN or +inf logit.
extern "C" __global__ void q4_tk_merge(const int* __restrict__ cand, const float* __restrict__ ms, u32* __restrict__ out,
                                       int parts, int k)
{ PDL_PRO();
    __shared__ float sv[32];
    __shared__ int si[32];
    const float NEG = -__int_as_float(0x7f800000);
    const int r = blockIdx.x;
    const int* c = cand + (u64)r * parts * 2 * k;
    u32* o = out + (u64)r * (2 * k + 1);
    if (threadIdx.x == 0) {
        const float* m = ms + (u64)r * parts * 3;
        float mx = NEG, nb = 0.0f;
        for (int p = 0; p < parts; p++) {
            mx = fmaxf(mx, m[3 * p]);
            nb += m[3 * p + 2];
        }
        float s = 0.0f;
        if (mx > NEG)
            for (int p = 0; p < parts; p++)
                if (m[3 * p] > NEG) s += m[3 * p + 1] * expf(m[3 * p] - mx);
        o[2 * k] = nb > 0.0f ? 0x7fc00000u : __float_as_uint(mx > NEG ? mx + logf(s) : NEG);
    }
    const int nc = parts * k;
    float pv = __int_as_float(0x7f800000);
    int pi = -1;
    for (int j = 0; j < k; j++) {
        float bv = NEG;
        int bi = 0x7fffffff;
        for (int t = threadIdx.x; t < nc; t += blockDim.x) {
            const int p = t / k, q = t - p * k;
            const int* cp = c + (u64)p * 2 * k;
            const int i = cp[q];
            if (i < 0) continue;
            const float v = __int_as_float(cp[k + q]);
            if ((v < pv || (v == pv && i > pi)) && tk_first(v, i, bv, bi)) { bv = v; bi = i; }
        }
        tk_reduce(bv, bi, sv, si);
        if (bi == 0x7fffffff) {
            for (int t = j + threadIdx.x; t < k; t += blockDim.x) { o[t] = 0xffffffffu; o[k + t] = __float_as_uint(NEG); }
            break;
        }
        if (threadIdx.x == 0) { o[j] = (u32)bi; o[k + j] = __float_as_uint(bv); }
        pv = bv;
        pi = bi;
    }
}

__device__ __forceinline__ u32 df_f2u(float x)
{
    if (x == 0.0f) x = 0.0f;
    u32 u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Fast top-k stage one for DFlash (log-sum-exp omitted): radix histogram over 256 threads locates the top-k cutoff bin,
// collects the <= 256 candidate elements into shared memory, and extracts top k from registers without re-reading DRAM.
extern "C" __global__ void __launch_bounds__(256) q4_df_tk_part(
    const float* __restrict__ rows, int* __restrict__ cand, int vocab, int parts, int k)
{ PDL_PRO();
    __shared__ u32 hist[1024];
    __shared__ u32 wsum[8];
    __shared__ float cv[256];
    __shared__ int ci[256];
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int s_cut_bin;
    __shared__ u32 s_total_cand;
    __shared__ u32 s_cnt;
    const float INF = __int_as_float(0x7f800000);
    const float NEG = -INF;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int p = blockIdx.x, r = blockIdx.y;
    const float* l = rows + (u64)r * vocab;
    const int len = (vocab + parts - 1) / parts;
    const int lo = min(vocab, p * len), hi = min(vocab, lo + len), n = hi - lo;
    int* c = cand + ((u64)r * parts + p) * 2 * k;
    for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
    if (tid == 0) { s_cut_bin = -1; s_total_cand = 0u; s_cnt = 0u; }
    __syncthreads();

    float rx0 = INF, rx1 = INF;
    int ri0 = lo + tid, ri1 = lo + tid + 256;
    u32 bin0 = 0u, bin1 = 0u;
    if (n <= 512) {
        if (ri0 < hi) {
            rx0 = l[ri0];
            if (rx0 < INF) { bin0 = df_f2u(rx0) >> 22; atomicAdd(&hist[bin0], 1u); }
        }
        if (ri1 < hi) {
            rx1 = l[ri1];
            if (rx1 < INF) { bin1 = df_f2u(rx1) >> 22; atomicAdd(&hist[bin1], 1u); }
        }
    } else {
        for (int i = lo + tid; i < hi; i += 256) {
            const float x = l[i];
            if (x < INF) atomicAdd(&hist[df_f2u(x) >> 22], 1u);
        }
    }
    __syncthreads();

    const int b0 = 1023 - 4 * tid;
    const u32 c0 = hist[b0], c1 = hist[b0 - 1], c2 = hist[b0 - 2], c3 = hist[b0 - 3];
    const u32 s4 = c0 + c1 + c2 + c3;
    u32 p4 = s4;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const u32 v = __shfl_up_sync(0xffffffffu, p4, o);
        if (lane >= o) p4 += v;
    }
    if (lane == 31) wsum[warp] = p4;
    __syncthreads();
    if (warp == 0) {
        u32 ws = lane < 8 ? wsum[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const u32 v = __shfl_up_sync(0xffffffffu, ws, o);
            if (lane >= o) ws += v;
        }
        if (lane < 8) wsum[lane] = ws;
    }
    __syncthreads();
    if (warp > 0) p4 += wsum[warp - 1];
    const u32 prev = p4 - s4;
    if (prev < (u32)k && p4 >= (u32)k) {
        u32 acc = prev;
        int cb = b0;
        if (acc + c0 >= (u32)k) { acc += c0; cb = b0; }
        else if (acc + c0 + c1 >= (u32)k) { acc += c0 + c1; cb = b0 - 1; }
        else if (acc + c0 + c1 + c2 >= (u32)k) { acc += c0 + c1 + c2; cb = b0 - 2; }
        else { acc = p4; cb = b0 - 3; }
        s_cut_bin = cb;
        s_total_cand = acc;
    } else if (tid == 255 && p4 < (u32)k) {
        s_cut_bin = 0;
        s_total_cand = p4;
    }
    __syncthreads();

    const int cut_bin = s_cut_bin;
    if (s_total_cand <= 256u) {
        if (n <= 512) {
            if (ri0 < hi && rx0 < INF && (int)bin0 >= cut_bin) {
                const u32 pos = atomicAdd(&s_cnt, 1u);
                cv[pos] = rx0; ci[pos] = ri0;
            }
            if (ri1 < hi && rx1 < INF && (int)bin1 >= cut_bin) {
                const u32 pos = atomicAdd(&s_cnt, 1u);
                cv[pos] = rx1; ci[pos] = ri1;
            }
        } else {
            for (int i = lo + tid; i < hi; i += 256) {
                const float x = l[i];
                if (x < INF && (int)(df_f2u(x) >> 22) >= cut_bin) {
                    const u32 pos = atomicAdd(&s_cnt, 1u);
                    cv[pos] = x; ci[pos] = i;
                }
            }
        }
        __syncthreads();
        const u32 cnt = s_cnt;
        bool alive = (tid < (int)cnt);
        const float my_v = alive ? cv[tid] : NEG;
        const int my_i = alive ? ci[tid] : 0x7fffffff;
        for (int j = 0; j < k; j++) {
            float bv = alive ? my_v : NEG;
            int bi = alive ? my_i : 0x7fffffff;
            tk_reduce(bv, bi, sv, si);
            if (bi == 0x7fffffff) {
                for (int t = j + tid; t < k; t += 256) { c[t] = -1; c[k + t] = __float_as_int(NEG); }
                break;
            }
            if (tid == 0) { c[j] = bi; c[k + j] = __float_as_int(bv); }
            if (alive && my_i == bi) alive = false;
        }
    } else {
        float pv = INF;
        int pi = -1;
        for (int j = 0; j < k; j++) {
            float bv = NEG;
            int bi = 0x7fffffff;
            for (int i = lo + tid; i < hi; i += 256) {
                const float v = l[i];
                if (v < INF && (v < pv || (v == pv && i > pi)) && tk_first(v, i, bv, bi)) { bv = v; bi = i; }
            }
            tk_reduce(bv, bi, sv, si);
            if (bi == 0x7fffffff) {
                for (int t = j + tid; t < k; t += 256) { c[t] = -1; c[k + t] = __float_as_int(NEG); }
                break;
            }
            if (tid == 0) { c[j] = bi; c[k + j] = __float_as_int(bv); }
            pv = bv;
            pi = bi;
        }
    }
}

// Fast top-k stage two for DFlash (log-sum-exp zeroed): k-way merge of `parts <= 64` pre-sorted lists, one thread per part.
extern "C" __global__ void __launch_bounds__(64) q4_df_tk_merge(
    const int* __restrict__ cand, u32* __restrict__ out, int parts, int k)
{ PDL_PRO();
    __shared__ float sv[2];
    __shared__ int si[2];
    __shared__ int sp[2];
    const float NEG = -__int_as_float(0x7f800000);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = blockIdx.x;
    const int* c = cand + (u64)r * parts * 2 * k;
    u32* o = out + (u64)r * (2 * k + 1);
    if (tid == 0) o[2 * k] = 0u;
    int cur = 0;
    int ci = (tid < parts && k > 0) ? c[(u64)tid * 2 * k] : -1;
    float cv = (ci >= 0) ? __int_as_float(c[(u64)tid * 2 * k + k]) : NEG;
    for (int j = 0; j < k; j++) {
        float bv = (ci >= 0) ? cv : NEG;
        int bi = (ci >= 0) ? ci : 0x7fffffff;
        int bp = tid;
#pragma unroll
        for (int q = 16; q > 0; q >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, q);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, q);
            const int op = __shfl_xor_sync(0xffffffffu, bp, q);
            if (tk_first(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; sp[warp] = bp; }
        __syncthreads();
        if (tk_first(sv[1], si[1], sv[0], si[0])) { bv = sv[1]; bi = si[1]; bp = sp[1]; }
        else { bv = sv[0]; bi = si[0]; bp = sp[0]; }
        if (bi == 0x7fffffff) {
            for (int t = j + tid; t < k; t += 64) { o[t] = 0xffffffffu; o[k + t] = __float_as_uint(NEG); }
            break;
        }
        if (tid == 0) { o[j] = (u32)bi; o[k + j] = __float_as_uint(bv); }
        if (tid == bp) {
            cur++;
            if (cur < k) {
                ci = c[(u64)tid * 2 * k + cur];
                cv = (ci >= 0) ? __int_as_float(c[(u64)tid * 2 * k + k + cur]) : NEG;
            } else {
                ci = -1;
                cv = NEG;
            }
        }
        __syncthreads();
    }
}

// The MTP draft head's input of n rows: hyper [n][hc][hid] = h [n][hc][hid] + e [n][hid] (each row's
// embedding projection on every stream of that row). A draft cell is one row; the head's cache fill
// (`Core::mtp_keep`) runs a pass's rows at once.
extern "C" __global__ void q4_mtp_fuse(const float* __restrict__ hs, const float* __restrict__ e,
                                       float* __restrict__ hyper, int hid, int hc, int n)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 w = (u64)hid * hc;
    if (i >= (u64)n * w) return;
    hyper[i] = hs[i] + e[(i / w) * hid + i % hid];
}

// The lean path's units, built on the card from the route's picks, packed: one block
// counts the rows each expert in the table `tbl` (0: not in the arena, the pick is
// dropped) was picked by, scans the counts into the first unit of each expert, and
// writes the units (four rows to a unit, the expert's raw slot first) and, for every
// (token, place), the row of the partial outputs it takes (`refs [n][K]`, -1 for none).
// The shared expert's units (`nsh`, its slot `shared`) follow the experts'. The `umax`
// units of the launch that are not used stay empty (slot 0): the kernels skip them.
// The picks of a layer's route counted per expert (`used`), and those the address table names in place in host
// memory (`miss`, bit 63 of the entry: zero copy). The host reads both after a window and swaps the hottest misses
// into the arena (`Arena::zc_adapt`).
extern "C" __global__ void q4_zc_note(const int* __restrict__ picks, const unsigned long long* __restrict__ tbl, int np, int ne,
                                      u32* __restrict__ used, u32* __restrict__ miss)
{ PDL_PRO();
    for (int i = threadIdx.x; i < np; i += blockDim.x) {
        const int e = picks[i];
        if (e >= 0 && e < ne) {
            atomicAdd(used + e, 1u);
            if (tbl[e] >> 63) atomicAdd(miss + e, 1u);
        }
    }
}

// A layer's missed experts come up into the arena inside the pass (`HostTier`): the units that name an expert in
// place in host memory (bit 63) each take a slot of the landing list, a unit of the same expert the same one; the
// expert is copied there by `q4_tier_copy` before the expert kernels, which then read it on the card, and it stays:
// the address table names the slot from here on, and the slot's old expert at its host copy. A slot whose old expert
// this pass has used is passed over (a unit of this layer may read it). What finds no slot is read in place.
// An old expert without a host copy (`old_addr` 0) trades places with the one that lands: it takes that one's host slot,
// and its address with it. Not where a copy outside this stream still reads the host slot (`busy`, a bit a cell).
// `land`: u32 {next, cap, 0, 0}, u64 slot[cap], u64 old_addr[cap], u32 old_cell[cap] (-1: an empty slot),
// u32 got[cap] (the cell that took it, -1), u32 busy[]. `jobs`: u32 {count}, then from byte 16 {u64 from, u64 to} an
// expert, bit 0 of `to` set for a trade.
extern "C" __global__ void q4_tier_plan(u32* __restrict__ units, const int* __restrict__ picks, u64* __restrict__ tbl_all,
                                        const u32* __restrict__ used, u32* __restrict__ land, u32* __restrict__ jobs,
                                        int cell0, int ne, int np, int nu)
{ PDL_PRO();
    __shared__ u64 at[128];
    __shared__ u64 to[128];
    __shared__ u64 pa[64];
    __shared__ int pe[64];
    const int tid = threadIdx.x, W = 2 + Q4_UR;
    if (tid == 0) jobs[0] = 0u;
    u64 a = 0ull;
    if (tid < nu) a = (u64)units[(u64)tid * W] | ((u64)units[(u64)tid * W + 1] << 32);
    at[tid] = a;
    to[tid] = 0ull;
    if (tid < 64) {
        const int e = tid < np ? picks[tid] : -1;
        pe[tid] = e;
        pa[tid] = e >= 0 && e < ne ? tbl_all[cell0 + e] : 0ull;
    }
    __syncthreads();
    const u32 cap = land[1];
    const u64* lslot = (const u64*)(land + 4);
    const u64* laddr = lslot + cap;
    const u32* lcell = (const u32*)(laddr + cap);
    u32* got = (u32*)lcell + cap;
    const u32* busy = got + cap;
    if ((a >> 63) && (tid == 0 || at[tid - 1] != a)) {
        int e = -1;
        for (int q = 0; q < np && q < 64; q++) if (pa[q] == a) { e = pe[q]; break; }
        while (e >= 0) {
            const u32 i = atomicAdd(land, 1u);
            if (i >= cap) break;
            const u32 old = lcell[i], cell = (u32)(cell0 + e);
            const bool trade = old != 0xffffffffu && laddr[i] == 0ull;
            if (trade && ((busy[cell >> 5] >> (cell & 31u)) & 1u)) break;
            if (old != 0xffffffffu) {
                if (used[old]) continue;
                tbl_all[old] = trade ? a : laddr[i];
            }
            const u64 dst = lslot[i];
            got[i] = cell;
            tbl_all[cell] = dst;
            const u32 j = atomicAdd(jobs, 1u);
            u64* job = (u64*)(jobs + 4) + 2 * (u64)j;
            job[0] = ((const u64*)(a & 0x7fffffffffffffffull))[0];
            job[1] = dst | (trade ? 1ull : 0ull);
            to[tid] = dst;
            break;
        }
    }
    __syncthreads();
    if (a >> 63) {
        int l = tid;
        while (l > 0 && at[l - 1] == a) l--;
        const u64 dst = to[l];
        if (dst) {
            units[(u64)tid * W] = (u32)dst;
            units[(u64)tid * W + 1] = (u32)(dst >> 32);
        }
    }
}

// The jobs of `q4_tier_plan`: `bytes` (a multiple of 16) of an expert's slot, in `pieces` blocks an expert.
extern "C" __global__ void q4_tier_copy(const u32* __restrict__ jobs, u64 bytes, int pieces)
{ PDL_PRO();
    const int j = blockIdx.x / pieces, p = blockIdx.x - j * pieces;
    if ((u32)j >= jobs[0]) return;
    const u64* job = (const u64*)(jobs + 4) + 2 * (u64)j;
    uint4* from = (uint4*)job[0];
    uint4* to = (uint4*)(job[1] & ~1ull);
    const u64 n = bytes >> 4, per = (n + pieces - 1) / pieces;
    const u64 lo = per * p, hi = lo + per < n ? lo + per : n;
    const int T = blockDim.x;
    if (job[1] & 1ull) {
        // the bus carries both ways at once
        for (u64 i = lo + threadIdx.x; i < hi; i += 4 * T) {
            uint4 v[4], w[4];
#pragma unroll
            for (int k = 0; k < 4; k++) if (i + k * T < hi) { v[k] = from[i + k * T]; w[k] = to[i + k * T]; }
#pragma unroll
            for (int k = 0; k < 4; k++) if (i + k * T < hi) { to[i + k * T] = v[k]; from[i + k * T] = w[k]; }
        }
        return;
    }
    for (u64 i = lo + threadIdx.x; i < hi; i += 4 * T) {
        uint4 v[4];
#pragma unroll
        for (int k = 0; k < 4; k++) if (i + k * T < hi) v[k] = from[i + k * T];
#pragma unroll
        for (int k = 0; k < 4; k++) if (i + k * T < hi) to[i + k * T] = v[k];
    }
}

__device__ __forceinline__ void build_units(const int* __restrict__ sp, const unsigned long long* __restrict__ tbl,
                                            unsigned long long shared, u32* __restrict__ units, int* __restrict__ refs,
                                            int n, int topk, int K, int ne, int umax, int nsh, u32* __restrict__ meta)
{
#if FAST_UNITS
    __shared__ int cnt[512];
    __shared__ int pos[512];
    __shared__ int off[512];
    __shared__ int ws[8];
    __shared__ int total_sh;
    const int np = n * topk, W = 2 + Q4_UR, T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int e = tid; e < ne; e += T) { cnt[e] = 0; pos[e] = 0; }
    for (int i = tid; i < umax * W; i += T) units[i] = (i % W) >= 2 ? 0xffffffffu : 0u;
    __syncthreads();
    for (int i = tid; i < np; i += T) {
        const int e = sp[i];
        if (e >= 0 && e < ne && tbl[e]) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    const int e0 = 2 * tid, e1 = e0 + 1;
    const int u0 = e0 < ne ? (cnt[e0] + Q4_UR - 1) / Q4_UR : 0;
    const int u1 = e1 < ne ? (cnt[e1] + Q4_UR - 1) / Q4_UR : 0;
    const int u = u0 + u1;
    int inc = u;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, inc, d);
        if (lane >= d) inc += x;
    }
    if (lane == 31) ws[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int wv = lane < 8 ? ws[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, wv, d);
            if (lane >= d) wv += x;
        }
        if (lane < 8) ws[lane] = wv;
        if (lane == 7) total_sh = wv;
    }
    __syncthreads();
    const int wpre = warp > 0 ? ws[warp - 1] : 0;
    const int base = wpre + inc - u;
    if (e0 < ne) off[e0] = base;
    if (e1 < ne) off[e1] = base + u0;
    const int total = total_sh;
    if (tid == 0 && meta) meta[0] = (u32)(total + nsh);
    __syncthreads();
    for (int i = tid; i < np; i += T) {
        const int tok = i / topk, slot_k = i - tok * topk;
        const int e = sp[i];
        if (e < 0 || e >= ne || !tbl[e]) {
            refs[tok * K + slot_k] = -1;
            continue;
        }
        const int rank = atomicAdd(&pos[e], 1);
        const int u_idx = off[e] + rank / Q4_UR, j = rank % Q4_UR;
        u32* w = units + (u64)u_idx * W;
        if (j == 0) {
            const unsigned long long a = tbl[e];
            w[0] = (u32)a;
            w[1] = (u32)(a >> 32);
        }
        w[2 + j] = (u32)tok;
        refs[tok * K + slot_k] = u_idx * Q4_UR + j;
    }
    for (int g = tid; g < nsh; g += T) {
        u32* w = units + (u64)(total + g) * W;
        w[0] = (u32)shared; w[1] = (u32)(shared >> 32);
        for (int j = 0; j < Q4_UR; j++) {
            const int t = g * Q4_UR + j;
            if (t < n) { w[2 + j] = (u32)t; refs[t * K + topk] = (total + g) * Q4_UR + j; }
        }
    }
#else
    __shared__ int cnt[512];
    __shared__ int off[512];
    __shared__ int scan[256];
    const int np = n * topk, W = 2 + Q4_UR, T = blockDim.x, tid = threadIdx.x;
    for (int i = tid; i < umax * W; i += T) units[i] = (i % W) >= 2 ? 0xffffffffu : 0u;
    __syncthreads();
    for (int e = tid; e < ne; e += T) {
        int cn = 0;
        if (tbl[e]) for (int i = 0; i < np; i++) cn += (sp[i] == e);
        cnt[e] = cn;
    }
    __syncthreads();
    const int e0 = 2 * tid, e1 = e0 + 1;
    const int u0 = e0 < ne ? (cnt[e0] + Q4_UR - 1) / Q4_UR : 0;
    const int u1 = e1 < ne ? (cnt[e1] + Q4_UR - 1) / Q4_UR : 0;
    scan[tid] = u0 + u1;
    __syncthreads();
    for (int d = 1; d < T; d <<= 1) {
        const int x = tid >= d ? scan[tid - d] : 0;
        __syncthreads();
        scan[tid] += x;
        __syncthreads();
    }
    const int base = scan[tid] - (u0 + u1);
    if (e0 < ne) off[e0] = base;
    if (e1 < ne) off[e1] = base + u0;
    const int total = scan[T - 1];
    if (tid == 0 && meta) meta[0] = (u32)(total + nsh);
    __syncthreads();
    for (int e = tid; e < ne; e += T) {
        if (!cnt[e]) continue;
        const unsigned long long a = tbl[e];
        int rank = 0;
        for (int i = 0; i < np; i++) {
            if (sp[i] != e) continue;
            const int u = off[e] + rank / Q4_UR, j = rank % Q4_UR;
            u32* w = units + (u64)u * W;
            w[0] = (u32)a; w[1] = (u32)(a >> 32); w[2 + j] = (u32)(i / topk);
            refs[(i / topk) * K + (i % topk)] = u * Q4_UR + j;
            rank++;
        }
    }
    for (int i = tid; i < np; i += T) {
        const int e = sp[i];
        if (e < 0 || e >= ne || !tbl[e]) refs[(i / topk) * K + (i % topk)] = -1;
    }
    for (int g = tid; g < nsh; g += T) {
        u32* w = units + (u64)(total + g) * W;
        w[0] = (u32)shared; w[1] = (u32)(shared >> 32);
        for (int j = 0; j < Q4_UR; j++) {
            const int t = g * Q4_UR + j;
            if (t < n) { w[2 + j] = (u32)t; refs[t * K + topk] = (total + g) * Q4_UR + j; }
        }
    }
#endif
}

extern "C" __global__ void q4_units(const int* __restrict__ picks, const unsigned long long* __restrict__ tbl,
                                    unsigned long long shared, u32* __restrict__ units, int* __restrict__ refs,
                                    int n, int topk, int K, int ne, int umax, int nsh, u32* __restrict__ meta)
{ PDL_PRO();
    __shared__ int sp[8 * 32];
    const int np = n * topk, T = blockDim.x, tid = threadIdx.x;
    for (int i = tid; i < np; i += T) sp[i] = picks[i];
    build_units(sp, tbl, shared, units, refs, n, topk, K, ne, umax, nsh, meta);
}

// Fused softmax router (n <= 8, ne <= 256, topk <= 32) and unit builder in one 256-thread block.
extern "C" __global__ void q4_route_units(const float* __restrict__ logits, int* __restrict__ picks,
                                          float* __restrict__ wts, const unsigned long long* __restrict__ mask_tbl,
                                          const unsigned long long* __restrict__ tbl, unsigned long long shared,
                                          u32* __restrict__ units, int* __restrict__ refs,
                                          int n, int ne, int R, int topk, float tail,
                                          int K, int umax, int nsh, u32* __restrict__ meta)
{ PDL_PRO();
    __shared__ int sp[8 * 32];
    route_w<8>(logits, picks, wts, ne, R, topk, tail, mask_tbl, n, sp);
    build_units(sp, tbl, shared, units, refs, n, topk, K, ne, umax, nsh, meta);
}

// 4-row-per-block f16 router matvec, optionally fused via grid-wide tick reduction with route_w + build_units.
template <int NB, bool FUSED>
__device__ __forceinline__ void router_f16_4r_t(const uint4* __restrict__ W, const float* __restrict__ x,
                                                float* __restrict__ logits, int rows, int cols,
                                                int* __restrict__ picks, float* __restrict__ wts,
                                                const unsigned long long* __restrict__ mask_tbl,
                                                const unsigned long long* __restrict__ tbl,
                                                unsigned long long shared, u32* __restrict__ units,
                                                int* __restrict__ refs, int ne, int topk, float tail,
                                                int K, int umax, int nsh, u32* __restrict__ meta,
                                                u32* __restrict__ tick)
{
    constexpr int RB = 4;
    __shared__ float red[RB][8][NB];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = (int)blockIdx.x * RB;
    const int wpr = cols >> 3;
    uint4 wp[RB];
    const bool one_shot = (wpr == 256);
    if (one_shot) {
#pragma unroll
        for (int r = 0; r < RB; r++) {
            const int row = r0 + r;
            if (row < rows) wp[r] = __ldcs(W + (u64)row * wpr + tid);
        }
    }
    PDL_PRO();
    float acc[RB][NB];
#pragma unroll
    for (int r = 0; r < RB; r++) {
#pragma unroll
        for (int t = 0; t < NB; t++) acc[r][t] = 0.0f;
    }
    for (int k = tid; k < wpr; k += 256) {
        float4 x0[NB], x1[NB];
#pragma unroll
        for (int t = 0; t < NB; t++) {
            const float4* xb = (const float4*)(x + (u64)t * cols) + 2 * k;
            x0[t] = xb[0];
            x1[t] = xb[1];
        }
#pragma unroll
        for (int r = 0; r < RB; r++) {
            const int row = r0 + r;
            if (row < rows) {
                const uint4 w = one_shot ? wp[r] : __ldcs(W + (u64)row * wpr + k);
                const float wf0 = h2f((u16)w.x), wf1 = h2f((u16)(w.x >> 16));
                const float wf2 = h2f((u16)w.y), wf3 = h2f((u16)(w.y >> 16));
                const float wf4 = h2f((u16)w.z), wf5 = h2f((u16)(w.z >> 16));
                const float wf6 = h2f((u16)w.w), wf7 = h2f((u16)(w.w >> 16));
#pragma unroll
                for (int t = 0; t < NB; t++) {
                    acc[r][t] += wf0 * x0[t].x + wf1 * x0[t].y + wf2 * x0[t].z + wf3 * x0[t].w
                               + wf4 * x1[t].x + wf5 * x1[t].y + wf6 * x1[t].z + wf7 * x1[t].w;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; r++) {
        if (r0 + r < rows) {
#pragma unroll
            for (int t = 0; t < NB; t++) {
                float a = acc[r][t];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) red[r][warp][t] = a;
            }
        }
    }
    __syncthreads();
    if (warp < RB) {
        const int row = r0 + warp;
        if (row < rows && lane < NB) {
            float s = red[warp][0][lane] + red[warp][1][lane] + red[warp][2][lane] + red[warp][3][lane]
                    + red[warp][4][lane] + red[warp][5][lane] + red[warp][6][lane] + red[warp][7][lane];
            logits[(u64)lane * rows + row] = s;
        }
    }
    if (FUSED) {
        __shared__ int last;
        __shared__ int sp[8 * 32];
        __syncthreads();
        __threadfence();
        if (tid == 0) last = (int)(atomicAdd(tick, 1u) == gridDim.x - 1);
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (tid == 0) tick[0] = 0u;
        route_w<8, true>(logits, picks, wts, ne, rows, topk, tail, mask_tbl, NB, sp);
        build_units(sp, tbl, shared, units, refs, NB, topk, K, ne, umax, nsh, meta);
    }
}

#define Q4_ROUTER_4R(NB) \
    extern "C" __global__ void __launch_bounds__(256) q4_router_f16_4r_##NB( \
        const uint4* __restrict__ W, const float* __restrict__ x, float* __restrict__ logits, int rows, int cols) { \
        router_f16_4r_t<NB, false>(W, x, logits, rows, cols, nullptr, nullptr, nullptr, nullptr, 0ULL, nullptr, nullptr, 0, 0, 0.0f, 0, 0, 0, nullptr, nullptr); \
    } \
    extern "C" __global__ void __launch_bounds__(256) q4_router_units_f16_##NB( \
        const uint4* __restrict__ W, const float* __restrict__ x, float* __restrict__ logits, int rows, int cols, \
        int* __restrict__ picks, float* __restrict__ wts, const unsigned long long* __restrict__ mask_tbl, \
        const unsigned long long* __restrict__ tbl, unsigned long long shared, u32* __restrict__ units, \
        int* __restrict__ refs, int ne, int topk, float tail, int K, int umax, int nsh, \
        u32* __restrict__ meta, u32* __restrict__ tick) { \
        router_f16_4r_t<NB, true>(W, x, logits, rows, cols, picks, wts, mask_tbl, tbl, shared, units, refs, ne, topk, tail, K, umax, nsh, meta, tick); \
    }
Q4_ROUTER_4R(1) Q4_ROUTER_4R(2) Q4_ROUTER_4R(3) Q4_ROUTER_4R(4)
Q4_ROUTER_4R(5) Q4_ROUTER_4R(6) Q4_ROUTER_4R(7) Q4_ROUTER_4R(8)

// ---------------------------------------------------------------- routing and the unit list, in one small launch
// What q4_route_w8 and build_units do for up to eight rows, eight picks of up to 256 experts: one block, a warp a row.
// The tables are older than the kernel before, so they and the empty list are dealt with before the wait. The weights
// are normalised over the picks, so the softmax over all the experts cancels: the choice is made on the logits
// themselves (the larger first, the lower expert on a tie, a masked one last with weight 0) and only the picks see an
// exponential. A lane sorts its eight experts once, and a round looks at the lanes' heads only. A pick finds its unit
// by two passes over the picks: its rank among those of its expert, then the units of the lower experts.
// The weights differ from q4_route_w8's by rounding (no division by the sum that cancels), the picks do not. After the
// plain `q4_router_f16_4r_*`: the two 3.5 us at 2 rows, the fused `q4_router_units_f16_*` 6.1 (RTX PRO 6000).
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void key_cx(u64& a, u64& b) { const u64 x = a, y = b; const bool s = y > x; a = s ? y : x; b = s ? x : y; }
__device__ __forceinline__ void route_units2_b(const float* __restrict__ logits, int* __restrict__ picks,
        float* __restrict__ wts, const unsigned long long* __restrict__ mask_tbl, const unsigned long long* __restrict__ tbl,
        unsigned long long shared, u32* __restrict__ units, int* __restrict__ refs, int n, int ne, int R, float tail,
        int K, int umax, int nsh, u32* __restrict__ meta)
{
    __shared__ u64 st[256];
    __shared__ int open[256];
    __shared__ int sp[64];
    __shared__ int hd[64];
    const int tid = threadIdx.x, lane = tid & 31, tok = tid >> 5, W = 2 + Q4_UR, np = 8 * n;
    {
        const u64 a = tid < ne ? tbl[tid] : 0ull, m = tid < ne && mask_tbl ? mask_tbl[tid] : 1ull;
        for (int i = tid; i < umax * W; i += 256) units[i] = (i % W) >= 2 ? 0xffffffffu : 0u;
        st[tid] = a;
        open[tid] = tid >= ne ? 0 : m ? 2 : 1;
        if (tid < 64) hd[tid] = sp[tid] = -1;
    }
    __syncthreads();
    int ok[8];
#pragma unroll
    for (int w = 0; w < 8; w++) ok[w] = open[lane + 32 * w];
    PDL_PRO();
    if (tok < n) {
        const float* l = logits + (u64)tok * R + lane;
        u32 v[8];
        u64 h[8];
#pragma unroll
        for (int w = 0; w < 8; w++) v[w] = ok[w] ? __ldcg((const u32*)l + 32 * w) : 0u;
#pragma unroll
        for (int w = 0; w < 8; w++) {
            const u32 up = v[w] ^ ((u32)((int)v[w] >> 31) | 0x80000000u);
            h[w] = ok[w] ? ((u64)(ok[w] == 2 ? up : 0u) << 32) | (255u - (u32)(lane + 32 * w)) + 1u : 0ull;
        }
        key_cx(h[0], h[1]); key_cx(h[2], h[3]); key_cx(h[4], h[5]); key_cx(h[6], h[7]); key_cx(h[0], h[2]); key_cx(h[1], h[3]);
        key_cx(h[4], h[6]); key_cx(h[5], h[7]); key_cx(h[1], h[2]); key_cx(h[5], h[6]); key_cx(h[0], h[4]); key_cx(h[3], h[7]);
        key_cx(h[1], h[5]); key_cx(h[2], h[6]); key_cx(h[1], h[4]); key_cx(h[3], h[6]); key_cx(h[2], h[4]); key_cx(h[3], h[5]);
        key_cx(h[3], h[4]);
        u32 hi = 0u, lo = 0u, top = 0u;
#pragma unroll
        for (int r = 0; r < 8; r++) {
            const u32 mh = __reduce_max_sync(0xffffffffu, (u32)(h[0] >> 32));
            const u32 ml = __reduce_max_sync(0xffffffffu, (u32)(h[0] >> 32) == mh ? (u32)h[0] : 0u);
            if (r == 0) top = mh;
            hi = lane == r ? mh : hi;
            lo = lane == r ? ml : lo;
            const bool pop = (u32)(h[0] >> 32) == mh && (u32)h[0] == ml;
#pragma unroll
            for (int w = 0; w < 7 - r; w++) h[w] = pop ? h[w + 1] : h[w];
        }
        // lane r holds pick r
        auto val = [](u32 k) { return __int_as_float((int)(k ^ ((k >> 31) ? 0x80000000u : 0xffffffffu))); };
        auto sum8 = [](float a) {
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            return a;
        };
        float mw = lane < 8 && hi ? expf(val(hi) - val(top)) : 0.0f, ws = sum8(mw);
        int mp = lane < 8 && lo ? 256 - (int)lo : -1;
        if (tail > 0.0f) {
            const bool drop = mw < tail * ws;
            const float keep = sum8(drop ? 0.0f : mw);
            if (drop) { mw = 0.0f; mp = -1; }
            if (keep > 0.0f) ws = keep;
        }
        if (lane < 8) {
            sp[tok * 8 + lane] = mp >= 0 && st[mp] ? mp : -1;
            picks[(u64)tok * 8 + lane] = mp;
            wts[(u64)tok * 8 + lane] = mw / ws;
        }
    }
    __syncthreads();
    const int e = tid < np ? sp[tid] : -1;
    int rank = 0;
    if (tid < np) {
        for (int b = 0; b < np; b += 8) {
#pragma unroll
            for (int q = 0; q < 8; q++) rank += b + q < tid && sp[b + q] == e;
        }
        hd[tid] = e >= 0 && (rank & (Q4_UR - 1)) == 0 ? e : -1;
    }
    __syncthreads();
    if (tid < np) {
        int below = 0, total = 0;
        for (int b = 0; b < np; b += 8) {
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const int o = hd[b + q];
                below += o >= 0 && o < e;
                total += o >= 0;
            }
        }
        int ref = -1;
        if (e >= 0) {
            const int u = below + rank / Q4_UR, j = rank & (Q4_UR - 1);
            u32* w = units + (u64)u * W;
            if (j == 0) *(u64*)w = st[e];
            w[2 + j] = (u32)(tid >> 3);
            ref = u * Q4_UR + j;
        }
        refs[(tid >> 3) * K + (tid & 7)] = ref;
        if (tid < nsh) {
            u32* w = units + (u64)(total + tid) * W;
            *(u64*)w = shared;
#pragma unroll
            for (int j = 0; j < Q4_UR; j++) {
                const int t = tid * Q4_UR + j;
                if (t < n) { w[2 + j] = (u32)t; refs[t * K + 8] = (total + tid) * Q4_UR + j; }
            }
        }
        if (tid == 0 && meta) meta[0] = (u32)(total + nsh);
    }
}
extern "C" __global__ void __launch_bounds__(256) q4_route_units2(const float* __restrict__ logits, int* __restrict__ picks,
        float* __restrict__ wts, const unsigned long long* __restrict__ mask_tbl, const unsigned long long* __restrict__ tbl,
        unsigned long long shared, u32* __restrict__ units, int* __restrict__ refs, int n, int ne, int R, float tail,
        int K, int umax, int nsh, u32* __restrict__ meta)
{
    route_units2_b(logits, picks, wts, mask_tbl, tbl, shared, units, refs, n, ne, R, tail, K, umax, nsh, meta);
}
#else
extern "C" __global__ void q4_route_units2() { PDL_PRO(); }
#endif

// ---------------------------------------------------------------- 8-bit tubes
// A hot expert of a hot file is one q8_2f tube (gate, up, down, int8 body, row scale, column
// field), resident on the card. A unit names its tube by the address of a descriptor of nine
// words: for gate, up and down the body, the row scales and the column field.

// Sixteen int8 weights of a 16-byte word as floats.
__device__ __forceinline__ void dec_i8x16(const uint4 w, float* wf) {
    wf[0] = (float)((int)(w.x << 24) >> 24);  wf[1] = (float)((int)(w.x << 16) >> 24);
    wf[2] = (float)((int)(w.x << 8) >> 24);   wf[3] = (float)((int)w.x >> 24);
    wf[4] = (float)((int)(w.y << 24) >> 24);  wf[5] = (float)((int)(w.y << 16) >> 24);
    wf[6] = (float)((int)(w.y << 8) >> 24);   wf[7] = (float)((int)w.y >> 24);
    wf[8] = (float)((int)(w.z << 24) >> 24);  wf[9] = (float)((int)(w.z << 16) >> 24);
    wf[10] = (float)((int)(w.z << 8) >> 24);  wf[11] = (float)((int)w.z >> 24);
    wf[12] = (float)((int)(w.w << 24) >> 24); wf[13] = (float)((int)(w.w << 16) >> 24);
    wf[14] = (float)((int)(w.w << 8) >> 24);  wf[15] = (float)((int)w.w >> 24);
}

// act [(ub + unit) * Q4_UR + j][inter] = silu(gate x) * (up x) for the rows of the tube units.
// Grid (ceil(inter / rb), tube units); a warp does a row of both matrices.
extern "C" __global__ void q4_tube_gu(const u32* __restrict__ units, const float* __restrict__ folded,
                                      float* __restrict__ act, int inter, int hid, int rb, int ub)
{ PDL_PRO();
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64* dsc = (const u64*)((u64)un[0] | ((u64)un[1] << 32));
    if (!dsc) return;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    const signed char* gw = (const signed char*)dsc[0];
    const float* grs = (const float*)dsc[1];
    const float* gcol = (const float*)dsc[2];
    const signed char* uw = (const signed char*)dsc[3];
    const float* urs = (const float*)dsc[4];
    const float* ucol = (const float*)dsc[5];
    const int nch = hid >> 4, CP = nch | 1, XS = 16 * CP;
    float* xg = sh;
    float* xu = sh + cnt * XS;
    for (int j = 0; j < cnt; j++) {
        const float* x = folded + (u64)un[2 + j] * hid;
        for (int i = tid; i < hid; i += T) {
            const int idx = (i & 15) * CP + (i >> 4);
            xg[j * XS + idx] = x[i] * gcol[i];
            xu[j * XS + idx] = x[i] * ucol[i];
        }
    }
    __syncthreads();
    const int r0 = blockIdx.x * rb, r1 = min(r0 + rb, inter);
    for (int r = r0 + warp; r < r1; r += NW) {
        const uint4* Wg = (const uint4*)(gw + (u64)r * hid);
        const uint4* Wu = (const uint4*)(uw + (u64)r * hid);
        float ag[Q4_UR], au[Q4_UR];
        for (int j = 0; j < Q4_UR; j++) { ag[j] = 0.0f; au[j] = 0.0f; }
        for (int c = lane; c < nch; c += 32) {
            float wa[16], wb[16];
            dec_i8x16(Wg[c], wa);
            dec_i8x16(Wu[c], wb);
            for (int j = 0; j < cnt; j++) {
                const float* pg = xg + j * XS + c;
                const float* pu = xu + j * XS + c;
                float sg = 0.0f, su = 0.0f;
                for (int k = 0; k < 16; k++) { sg += wa[k] * pg[k * CP]; su += wb[k] * pu[k * CP]; }
                ag[j] += sg;
                au[j] += su;
            }
        }
        for (int j = 0; j < cnt; j++) {
            float a = ag[j], b = au[j];
            for (int o = 16; o > 0; o >>= 1) {
                a += __shfl_xor_sync(0xffffffffu, a, o);
                b += __shfl_xor_sync(0xffffffffu, b, o);
            }
            if (lane == 0) act[((u64)(ub + blockIdx.y) * Q4_UR + j) * inter + r] = silu_f(a * grs[r]) * (b * urs[r]);
        }
    }
}

// part [(ub + unit) * Q4_UR + j][hid] = down act for the rows of the tube units. Grid (ceil(hid / rb), tube units).
extern "C" __global__ void q4_tube_d(const u32* __restrict__ units, const float* __restrict__ act,
                                     float* __restrict__ part, int inter, int hid, int rb, int ub)
{ PDL_PRO();
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64* dsc = (const u64*)((u64)un[0] | ((u64)un[1] << 32));
    if (!dsc) return;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    const signed char* dw = (const signed char*)dsc[6];
    const float* drs = (const float*)dsc[7];
    const float* dcol = (const float*)dsc[8];
    const int nch = inter >> 4, CP = nch | 1, XS = 16 * CP;
    for (int j = 0; j < cnt; j++) {
        const float* a = act + ((u64)(ub + blockIdx.y) * Q4_UR + j) * inter;
        for (int i = tid; i < inter; i += T) sh[j * XS + (i & 15) * CP + (i >> 4)] = a[i] * dcol[i];
    }
    __syncthreads();
    const int r0 = blockIdx.x * rb, r1 = min(r0 + rb, hid);
    for (int r = r0 + warp; r < r1; r += NW) {
        const uint4* W = (const uint4*)(dw + (u64)r * inter);
        float acc[Q4_UR];
        for (int j = 0; j < Q4_UR; j++) acc[j] = 0.0f;
        for (int c = lane; c < nch; c += 32) {
            float wf[16];
            dec_i8x16(W[c], wf);
            for (int j = 0; j < cnt; j++) {
                const float* p = sh + j * XS + c;
                float a = 0.0f;
                for (int k = 0; k < 16; k++) a += wf[k] * p[k * CP];
                acc[j] += a;
            }
        }
        for (int j = 0; j < cnt; j++) {
            float a = acc[j];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) part[((u64)(ub + blockIdx.y) * Q4_UR + j) * hid + r] = a * drs[r];
        }
    }
}

__device__ __forceinline__ int tube_pack4(int a, int b, int c, int d) {
    return (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | ((d & 0xff) << 24);
}

template <int CNT>
__device__ __forceinline__ void tube_gu_dp4a_body(const signed char* __restrict__ gw, const float* __restrict__ grs,
                                                  const signed char* __restrict__ uw, const float* __restrict__ urs,
                                                  const int4* __restrict__ xg_q, const float* __restrict__ xg_s,
                                                  const int4* __restrict__ xu_q, const float* __restrict__ xu_s,
                                                  float* __restrict__ act, int inter, int hid, int rb, int ub, int cnt)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const int nch = hid >> 4;
    const int r0 = (int)blockIdx.x * rb, r1 = min(r0 + rb, inter);
    const int nj = CNT > 0 ? CNT : cnt;
    for (int r = r0 + warp; r < r1; r += 2 * NW) {
        const int r2 = r + NW;
        const bool has2 = r2 < r1;
        const uint4* Wg0 = (const uint4*)(gw + (u64)r * hid);
        const uint4* Wu0 = (const uint4*)(uw + (u64)r * hid);
        const uint4* Wg1 = has2 ? (const uint4*)(gw + (u64)r2 * hid) : nullptr;
        const uint4* Wu1 = has2 ? (const uint4*)(uw + (u64)r2 * hid) : nullptr;
        float ag0[CNT > 0 ? CNT : 8], au0[CNT > 0 ? CNT : 8];
        float ag1[CNT > 0 ? CNT : 8], au1[CNT > 0 ? CNT : 8];
        for (int j = 0; j < nj; j++) { ag0[j] = 0.0f; au0[j] = 0.0f; ag1[j] = 0.0f; au1[j] = 0.0f; }
        for (int c = lane; c < nch; c += 32) {
            const uint4 wg0 = LDW(Wg0 + c);
            const uint4 wu0 = LDW(Wu0 + c);
            const uint4 wg1 = has2 ? LDW(Wg1 + c) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wu1 = has2 ? LDW(Wu1 + c) : make_uint4(0u, 0u, 0u, 0u);
            for (int j = 0; j < nj; j++) {
                const int4 qg = xg_q[(size_t)j * nch + c];
                const float sg = xg_s[(size_t)j * nch + c];
                const int4 qu = xu_q[(size_t)j * nch + c];
                const float su = xu_s[(size_t)j * nch + c];

                int sg0 = __dp4a((int)wg0.x, qg.x, 0);
                sg0 = __dp4a((int)wg0.y, qg.y, sg0);
                sg0 = __dp4a((int)wg0.z, qg.z, sg0);
                sg0 = __dp4a((int)wg0.w, qg.w, sg0);
                ag0[j] += sg * (float)sg0;

                int su0 = __dp4a((int)wu0.x, qu.x, 0);
                su0 = __dp4a((int)wu0.y, qu.y, su0);
                su0 = __dp4a((int)wu0.z, qu.z, su0);
                su0 = __dp4a((int)wu0.w, qu.w, su0);
                au0[j] += su * (float)su0;

                if (has2) {
                    int sg1 = __dp4a((int)wg1.x, qg.x, 0);
                    sg1 = __dp4a((int)wg1.y, qg.y, sg1);
                    sg1 = __dp4a((int)wg1.z, qg.z, sg1);
                    sg1 = __dp4a((int)wg1.w, qg.w, sg1);
                    ag1[j] += sg * (float)sg1;

                    int su1 = __dp4a((int)wu1.x, qu.x, 0);
                    su1 = __dp4a((int)wu1.y, qu.y, su1);
                    su1 = __dp4a((int)wu1.z, qu.z, su1);
                    su1 = __dp4a((int)wu1.w, qu.w, su1);
                    au1[j] += su * (float)su1;
                }
            }
        }
        for (int j = 0; j < nj; j++) {
            float a0 = ag0[j], b0 = au0[j], a1 = ag1[j], b1 = au1[j];
            for (int o = 16; o > 0; o >>= 1) {
                a0 += __shfl_xor_sync(0xffffffffu, a0, o);
                b0 += __shfl_xor_sync(0xffffffffu, b0, o);
                if (has2) {
                    a1 += __shfl_xor_sync(0xffffffffu, a1, o);
                    b1 += __shfl_xor_sync(0xffffffffu, b1, o);
                }
            }
            if (lane == 0) {
                act[((u64)(ub + blockIdx.y) * Q4_UR + j) * inter + r] = silu_f(a0 * grs[r]) * (b0 * urs[r]);
                if (has2) act[((u64)(ub + blockIdx.y) * Q4_UR + j) * inter + r2] = silu_f(a1 * grs[r2]) * (b1 * urs[r2]);
            }
        }
    }
}

extern "C" __global__ void q4_tube_gu_dp4a(const u32* __restrict__ units, const float* __restrict__ folded,
                                           float* __restrict__ act, int inter, int hid, int rb, int ub)
{ PDL_PRO();
    extern __shared__ __align__(16) unsigned char sh_raw[];
    const int tid = threadIdx.x, T = blockDim.x;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64* dsc = (const u64*)((u64)un[0] | ((u64)un[1] << 32));
    if (!dsc) return;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    if (cnt == 0) return;
    const signed char* gw = (const signed char*)dsc[0];
    const float* grs = (const float*)dsc[1];
    const float* gcol = (const float*)dsc[2];
    const signed char* uw = (const signed char*)dsc[3];
    const float* urs = (const float*)dsc[4];
    const float* ucol = (const float*)dsc[5];
    const int nch = hid >> 4, c4 = hid >> 2;
    int4* xg_q = (int4*)sh_raw;
    int4* xu_q = xg_q + (size_t)cnt * nch;
    float* xg_s = (float*)(xu_q + (size_t)cnt * nch);
    float* xu_s = xg_s + (size_t)cnt * nch;
    for (int t = tid; t < cnt * c4; t += T) {
        const unsigned am = __activemask();
        const int j = t / c4, m = t - j * c4;
        const float4 xv = ((const float4*)(folded + (u64)un[2 + j] * hid))[m];
        const float4 gc = ((const float4*)gcol)[m];
        const float4 uc = ((const float4*)ucol)[m];
        const float vg0 = xv.x * gc.x, vg1 = xv.y * gc.y, vg2 = xv.z * gc.z, vg3 = xv.w * gc.w;
        float mxg = fmaxf(fmaxf(fabsf(vg0), fabsf(vg1)), fmaxf(fabsf(vg2), fabsf(vg3)));
        mxg = fmaxf(mxg, __shfl_xor_sync(am, mxg, 1));
        mxg = fmaxf(mxg, __shfl_xor_sync(am, mxg, 2));
        const float invg = mxg > 0.0f ? 127.0f / mxg : 0.0f;
        ((int*)(xg_q + (size_t)j * nch + (m >> 2)))[m & 3] = tube_pack4(
            __float2int_rn(vg0 * invg), __float2int_rn(vg1 * invg), __float2int_rn(vg2 * invg), __float2int_rn(vg3 * invg));
        if ((m & 3) == 0) xg_s[(size_t)j * nch + (m >> 2)] = mxg > 0.0f ? mxg * (1.0f / 127.0f) : 0.0f;

        const float vu0 = xv.x * uc.x, vu1 = xv.y * uc.y, vu2 = xv.z * uc.z, vu3 = xv.w * uc.w;
        float mxu = fmaxf(fmaxf(fabsf(vu0), fabsf(vu1)), fmaxf(fabsf(vu2), fabsf(vu3)));
        mxu = fmaxf(mxu, __shfl_xor_sync(am, mxu, 1));
        mxu = fmaxf(mxu, __shfl_xor_sync(am, mxu, 2));
        const float invu = mxu > 0.0f ? 127.0f / mxu : 0.0f;
        ((int*)(xu_q + (size_t)j * nch + (m >> 2)))[m & 3] = tube_pack4(
            __float2int_rn(vu0 * invu), __float2int_rn(vu1 * invu), __float2int_rn(vu2 * invu), __float2int_rn(vu3 * invu));
        if ((m & 3) == 0) xu_s[(size_t)j * nch + (m >> 2)] = mxu > 0.0f ? mxu * (1.0f / 127.0f) : 0.0f;
    }
    __syncthreads();
    switch (cnt) {
        case 1: tube_gu_dp4a_body<1>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, ub, 1); break;
        case 2: tube_gu_dp4a_body<2>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, ub, 2); break;
        case 3: tube_gu_dp4a_body<3>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, ub, 3); break;
        case 4: tube_gu_dp4a_body<4>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, ub, 4); break;
        case 5: tube_gu_dp4a_body<5>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, ub, 5); break;
        case 6: tube_gu_dp4a_body<6>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, ub, 6); break;
        case 7: tube_gu_dp4a_body<7>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, ub, 7); break;
        case 8: tube_gu_dp4a_body<8>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, ub, 8); break;
        default: tube_gu_dp4a_body<0>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, ub, cnt); break;
    }
}

template <int CNT>
__device__ __forceinline__ void tube_d_dp4a_body(const signed char* __restrict__ dw, const float* __restrict__ drs,
                                                 const int4* __restrict__ xa_q, const float* __restrict__ xa_s,
                                                 float* __restrict__ part, int inter, int hid, int rb, int ub, int cnt)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const int nch = inter >> 4;
    const int r0 = (int)blockIdx.x * rb, r1 = min(r0 + rb, hid);
    const int nj = CNT > 0 ? CNT : cnt;
    for (int r = r0 + warp; r < r1; r += 2 * NW) {
        const int r2 = r + NW;
        const bool has2 = r2 < r1;
        const uint4* W0 = (const uint4*)(dw + (u64)r * inter);
        const uint4* W1 = has2 ? (const uint4*)(dw + (u64)r2 * inter) : nullptr;
        float acc0[CNT > 0 ? CNT : 8], acc1[CNT > 0 ? CNT : 8];
        for (int j = 0; j < nj; j++) { acc0[j] = 0.0f; acc1[j] = 0.0f; }
        for (int c = lane; c < nch; c += 32) {
            const uint4 w0 = LDW(W0 + c);
            const uint4 w1 = has2 ? LDW(W1 + c) : make_uint4(0u, 0u, 0u, 0u);
            for (int j = 0; j < nj; j++) {
                const int4 qa = xa_q[(size_t)j * nch + c];
                const float sa = xa_s[(size_t)j * nch + c];
                int si0 = __dp4a((int)w0.x, qa.x, 0);
                si0 = __dp4a((int)w0.y, qa.y, si0);
                si0 = __dp4a((int)w0.z, qa.z, si0);
                si0 = __dp4a((int)w0.w, qa.w, si0);
                acc0[j] += sa * (float)si0;

                if (has2) {
                    int si1 = __dp4a((int)w1.x, qa.x, 0);
                    si1 = __dp4a((int)w1.y, qa.y, si1);
                    si1 = __dp4a((int)w1.z, qa.z, si1);
                    si1 = __dp4a((int)w1.w, qa.w, si1);
                    acc1[j] += sa * (float)si1;
                }
            }
        }
        for (int j = 0; j < nj; j++) {
            float a0 = acc0[j], a1 = acc1[j];
            for (int o = 16; o > 0; o >>= 1) {
                a0 += __shfl_xor_sync(0xffffffffu, a0, o);
                if (has2) a1 += __shfl_xor_sync(0xffffffffu, a1, o);
            }
            if (lane == 0) {
                part[((u64)(ub + blockIdx.y) * Q4_UR + j) * hid + r] = a0 * drs[r];
                if (has2) part[((u64)(ub + blockIdx.y) * Q4_UR + j) * hid + r2] = a1 * drs[r2];
            }
        }
    }
}

extern "C" __global__ void q4_tube_d_dp4a(const u32* __restrict__ units, const float* __restrict__ act,
                                          float* __restrict__ part, int inter, int hid, int rb, int ub)
{ PDL_PRO();
    extern __shared__ __align__(16) unsigned char sh_raw[];
    const int tid = threadIdx.x, T = blockDim.x;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64* dsc = (const u64*)((u64)un[0] | ((u64)un[1] << 32));
    if (!dsc) return;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    if (cnt == 0) return;
    const signed char* dw = (const signed char*)dsc[6];
    const float* drs = (const float*)dsc[7];
    const float* dcol = (const float*)dsc[8];
    const int nch = inter >> 4, c4 = inter >> 2;
    int4* xa_q = (int4*)sh_raw;
    float* xa_s = (float*)(xa_q + (size_t)cnt * nch);
    for (int t = tid; t < cnt * c4; t += T) {
        const unsigned am = __activemask();
        const int j = t / c4, m = t - j * c4;
        const float4 av = ((const float4*)(act + ((u64)(ub + blockIdx.y) * Q4_UR + j) * inter))[m];
        const float4 dc = ((const float4*)dcol)[m];
        const float v0 = av.x * dc.x, v1 = av.y * dc.y, v2 = av.z * dc.z, v3 = av.w * dc.w;
        float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        mx = fmaxf(mx, __shfl_xor_sync(am, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(am, mx, 2));
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        ((int*)(xa_q + (size_t)j * nch + (m >> 2)))[m & 3] = tube_pack4(
            __float2int_rn(v0 * inv), __float2int_rn(v1 * inv), __float2int_rn(v2 * inv), __float2int_rn(v3 * inv));
        if ((m & 3) == 0) xa_s[(size_t)j * nch + (m >> 2)] = mx > 0.0f ? mx * (1.0f / 127.0f) : 0.0f;
    }
    __syncthreads();
    switch (cnt) {
        case 1: tube_d_dp4a_body<1>(dw, drs, xa_q, xa_s, part, inter, hid, rb, ub, 1); break;
        case 2: tube_d_dp4a_body<2>(dw, drs, xa_q, xa_s, part, inter, hid, rb, ub, 2); break;
        case 3: tube_d_dp4a_body<3>(dw, drs, xa_q, xa_s, part, inter, hid, rb, ub, 3); break;
        case 4: tube_d_dp4a_body<4>(dw, drs, xa_q, xa_s, part, inter, hid, rb, ub, 4); break;
        case 5: tube_d_dp4a_body<5>(dw, drs, xa_q, xa_s, part, inter, hid, rb, ub, 5); break;
        case 6: tube_d_dp4a_body<6>(dw, drs, xa_q, xa_s, part, inter, hid, rb, ub, 6); break;
        case 7: tube_d_dp4a_body<7>(dw, drs, xa_q, xa_s, part, inter, hid, rb, ub, 7); break;
        case 8: tube_d_dp4a_body<8>(dw, drs, xa_q, xa_s, part, inter, hid, rb, ub, 8); break;
        default: tube_d_dp4a_body<0>(dw, drs, xa_q, xa_s, part, inter, hid, rb, ub, cnt); break;
    }
}

// Gate/up and down for raw q8_2f Arena / ZeroCopy slots (f16 row/col scales inline).
// Mirrors q4_tube_gu_dp4a / q4_tube_d_dp4a math exactly with half2 scale loads.
template <int CNT>
__device__ __forceinline__ void q8_gu_dp4a_body(const signed char* __restrict__ gw, const u16* __restrict__ grs,
                                                const signed char* __restrict__ uw, const u16* __restrict__ urs,
                                                const int4* __restrict__ xg_q, const float* __restrict__ xg_s,
                                                const int4* __restrict__ xu_q, const float* __restrict__ xu_s,
                                                float* __restrict__ act, int inter, int hid, int rb, int cnt)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const int nch = hid >> 4;
    const int r0 = (int)blockIdx.x * rb, r1 = min(r0 + rb, inter);
    const int nj = CNT > 0 ? CNT : cnt;
    for (int r = r0 + warp; r < r1; r += 2 * NW) {
        const int r2 = r + NW;
        const bool has2 = r2 < r1;
        const uint4* Wg0 = (const uint4*)(gw + (u64)r * hid);
        const uint4* Wu0 = (const uint4*)(uw + (u64)r * hid);
        const uint4* Wg1 = has2 ? (const uint4*)(gw + (u64)r2 * hid) : nullptr;
        const uint4* Wu1 = has2 ? (const uint4*)(uw + (u64)r2 * hid) : nullptr;
        float ag0[CNT > 0 ? CNT : 8], au0[CNT > 0 ? CNT : 8];
        float ag1[CNT > 0 ? CNT : 8], au1[CNT > 0 ? CNT : 8];
        for (int j = 0; j < nj; j++) { ag0[j] = 0.0f; au0[j] = 0.0f; ag1[j] = 0.0f; au1[j] = 0.0f; }
        for (int c = lane; c < nch; c += 32) {
            const uint4 wg0 = LDW(Wg0 + c);
            const uint4 wu0 = LDW(Wu0 + c);
            const uint4 wg1 = has2 ? LDW(Wg1 + c) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wu1 = has2 ? LDW(Wu1 + c) : make_uint4(0u, 0u, 0u, 0u);
            for (int j = 0; j < nj; j++) {
                const int4 qg = xg_q[(size_t)j * nch + c];
                const float sg = xg_s[(size_t)j * nch + c];
                const int4 qu = xu_q[(size_t)j * nch + c];
                const float su = xu_s[(size_t)j * nch + c];
                int sg0 = __dp4a((int)wg0.x, qg.x, 0);
                sg0 = __dp4a((int)wg0.y, qg.y, sg0);
                sg0 = __dp4a((int)wg0.z, qg.z, sg0);
                sg0 = __dp4a((int)wg0.w, qg.w, sg0);
                ag0[j] += sg * (float)sg0;
                int su0 = __dp4a((int)wu0.x, qu.x, 0);
                su0 = __dp4a((int)wu0.y, qu.y, su0);
                su0 = __dp4a((int)wu0.z, qu.z, su0);
                su0 = __dp4a((int)wu0.w, qu.w, su0);
                au0[j] += su * (float)su0;
                if (has2) {
                    int sg1 = __dp4a((int)wg1.x, qg.x, 0);
                    sg1 = __dp4a((int)wg1.y, qg.y, sg1);
                    sg1 = __dp4a((int)wg1.z, qg.z, sg1);
                    sg1 = __dp4a((int)wg1.w, qg.w, sg1);
                    ag1[j] += sg * (float)sg1;
                    int su1 = __dp4a((int)wu1.x, qu.x, 0);
                    su1 = __dp4a((int)wu1.y, qu.y, su1);
                    su1 = __dp4a((int)wu1.z, qu.z, su1);
                    su1 = __dp4a((int)wu1.w, qu.w, su1);
                    au1[j] += su * (float)su1;
                }
            }
        }
        const float gs0 = h2f(grs[r]), us0 = h2f(urs[r]);
        const float gs1 = has2 ? h2f(grs[r2]) : 0.0f;
        const float us1 = has2 ? h2f(urs[r2]) : 0.0f;
        for (int j = 0; j < nj; j++) {
            float a0 = ag0[j], b0 = au0[j], a1 = ag1[j], b1 = au1[j];
            for (int o = 16; o > 0; o >>= 1) {
                a0 += __shfl_xor_sync(0xffffffffu, a0, o);
                b0 += __shfl_xor_sync(0xffffffffu, b0, o);
                if (has2) {
                    a1 += __shfl_xor_sync(0xffffffffu, a1, o);
                    b1 += __shfl_xor_sync(0xffffffffu, b1, o);
                }
            }
            if (lane == 0) {
                act[((u64)blockIdx.y * Q4_UR + j) * inter + r] = silu_f(a0 * gs0) * (b0 * us0);
                if (has2) act[((u64)blockIdx.y * Q4_UR + j) * inter + r2] = silu_f(a1 * gs1) * (b1 * us1);
            }
        }
    }
}

extern "C" __global__ void q4_exp_gu_q8(const u32* __restrict__ units, const float* __restrict__ folded,
                                        float* __restrict__ act, int inter, int hid, int rb, u64 sgu)
{ PDL_PRO();
    extern __shared__ __align__(16) unsigned char sh_raw[];
    const int tid = threadIdx.x, T = blockDim.x;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64 slot = (u64)un[0] | ((u64)un[1] << 32);
    if (!slot) return;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    if (cnt == 0) return;
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    (void)pd;
    const signed char* gw = (const signed char*)pg;
    const u16* grs = (const u16*)(gw + (u64)inter * hid);
    const u16* gcol = grs + inter;
    const signed char* uw = (const signed char*)pu;
    const u16* urs = (const u16*)(uw + (u64)inter * hid);
    const u16* ucol = urs + inter;
    const int nch = hid >> 4, c4 = hid >> 2;
    int4* xg_q = (int4*)sh_raw;
    int4* xu_q = xg_q + (size_t)cnt * nch;
    float* xg_s = (float*)(xu_q + (size_t)cnt * nch);
    float* xu_s = xg_s + (size_t)cnt * nch;
    for (int t = tid; t < cnt * c4; t += T) {
        const unsigned am = __activemask();
        const int j = t / c4, m = t - j * c4;
        const float4 xv = ((const float4*)(folded + (u64)un[2 + j] * hid))[m];
        const uint2 gw2 = ((const uint2*)(gcol + (size_t)m * 4))[0];
        const uint2 uw2 = ((const uint2*)(ucol + (size_t)m * 4))[0];
        const float vg0 = xv.x * h2f(gw2.x & 0xffffu), vg1 = xv.y * h2f(gw2.x >> 16);
        const float vg2 = xv.z * h2f(gw2.y & 0xffffu), vg3 = xv.w * h2f(gw2.y >> 16);
        float mxg = fmaxf(fmaxf(fabsf(vg0), fabsf(vg1)), fmaxf(fabsf(vg2), fabsf(vg3)));
        mxg = fmaxf(mxg, __shfl_xor_sync(am, mxg, 1));
        mxg = fmaxf(mxg, __shfl_xor_sync(am, mxg, 2));
        const float invg = mxg > 0.0f ? 127.0f / mxg : 0.0f;
        ((int*)(xg_q + (size_t)j * nch + (m >> 2)))[m & 3] = tube_pack4(
            __float2int_rn(vg0 * invg), __float2int_rn(vg1 * invg), __float2int_rn(vg2 * invg), __float2int_rn(vg3 * invg));
        if ((m & 3) == 0) xg_s[(size_t)j * nch + (m >> 2)] = mxg > 0.0f ? mxg * (1.0f / 127.0f) : 0.0f;

        const float vu0 = xv.x * h2f(uw2.x & 0xffffu), vu1 = xv.y * h2f(uw2.x >> 16);
        const float vu2 = xv.z * h2f(uw2.y & 0xffffu), vu3 = xv.w * h2f(uw2.y >> 16);
        float mxu = fmaxf(fmaxf(fabsf(vu0), fabsf(vu1)), fmaxf(fabsf(vu2), fabsf(vu3)));
        mxu = fmaxf(mxu, __shfl_xor_sync(am, mxu, 1));
        mxu = fmaxf(mxu, __shfl_xor_sync(am, mxu, 2));
        const float invu = mxu > 0.0f ? 127.0f / mxu : 0.0f;
        ((int*)(xu_q + (size_t)j * nch + (m >> 2)))[m & 3] = tube_pack4(
            __float2int_rn(vu0 * invu), __float2int_rn(vu1 * invu), __float2int_rn(vu2 * invu), __float2int_rn(vu3 * invu));
        if ((m & 3) == 0) xu_s[(size_t)j * nch + (m >> 2)] = mxu > 0.0f ? mxu * (1.0f / 127.0f) : 0.0f;
    }
    __syncthreads();
    switch (cnt) {
        case 1: q8_gu_dp4a_body<1>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, 1); break;
        case 2: q8_gu_dp4a_body<2>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, 2); break;
        case 3: q8_gu_dp4a_body<3>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, 3); break;
        case 4: q8_gu_dp4a_body<4>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, 4); break;
        case 5: q8_gu_dp4a_body<5>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, 5); break;
        case 6: q8_gu_dp4a_body<6>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, 6); break;
        case 7: q8_gu_dp4a_body<7>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, 7); break;
        case 8: q8_gu_dp4a_body<8>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, 8); break;
        default: q8_gu_dp4a_body<0>(gw, grs, uw, urs, xg_q, xg_s, xu_q, xu_s, act, inter, hid, rb, cnt); break;
    }
}

template <int CNT>
__device__ __forceinline__ void q8_d_dp4a_body(const signed char* __restrict__ dw, const u16* __restrict__ drs,
                                               const int4* __restrict__ xa_q, const float* __restrict__ xa_s,
                                               float* __restrict__ part, int inter, int hid, int rb, int cnt)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const int nch = inter >> 4;
    const int r0 = (int)blockIdx.x * rb, r1 = min(r0 + rb, hid);
    const int nj = CNT > 0 ? CNT : cnt;
    for (int r = r0 + warp; r < r1; r += 2 * NW) {
        const int r2 = r + NW;
        const bool has2 = r2 < r1;
        const uint4* W0 = (const uint4*)(dw + (u64)r * inter);
        const uint4* W1 = has2 ? (const uint4*)(dw + (u64)r2 * inter) : nullptr;
        float acc0[CNT > 0 ? CNT : 8], acc1[CNT > 0 ? CNT : 8];
        for (int j = 0; j < nj; j++) { acc0[j] = 0.0f; acc1[j] = 0.0f; }
        for (int c = lane; c < nch; c += 32) {
            const uint4 w0 = LDW(W0 + c);
            const uint4 w1 = has2 ? LDW(W1 + c) : make_uint4(0u, 0u, 0u, 0u);
            for (int j = 0; j < nj; j++) {
                const int4 qa = xa_q[(size_t)j * nch + c];
                const float sa = xa_s[(size_t)j * nch + c];
                int si0 = __dp4a((int)w0.x, qa.x, 0);
                si0 = __dp4a((int)w0.y, qa.y, si0);
                si0 = __dp4a((int)w0.z, qa.z, si0);
                si0 = __dp4a((int)w0.w, qa.w, si0);
                acc0[j] += sa * (float)si0;
                if (has2) {
                    int si1 = __dp4a((int)w1.x, qa.x, 0);
                    si1 = __dp4a((int)w1.y, qa.y, si1);
                    si1 = __dp4a((int)w1.z, qa.z, si1);
                    si1 = __dp4a((int)w1.w, qa.w, si1);
                    acc1[j] += sa * (float)si1;
                }
            }
        }
        const float ds0 = h2f(drs[r]);
        const float ds1 = has2 ? h2f(drs[r2]) : 0.0f;
        for (int j = 0; j < nj; j++) {
            float a0 = acc0[j], a1 = acc1[j];
            for (int o = 16; o > 0; o >>= 1) {
                a0 += __shfl_xor_sync(0xffffffffu, a0, o);
                if (has2) a1 += __shfl_xor_sync(0xffffffffu, a1, o);
            }
            if (lane == 0) {
                part[((u64)blockIdx.y * Q4_UR + j) * hid + r] = a0 * ds0;
                if (has2) part[((u64)blockIdx.y * Q4_UR + j) * hid + r2] = a1 * ds1;
            }
        }
    }
}

extern "C" __global__ void q4_exp_d_q8(const u32* __restrict__ units, const float* __restrict__ act,
                                       float* __restrict__ part, int inter, int hid, int rb, u64 sgu)
{ PDL_PRO();
    extern __shared__ __align__(16) unsigned char sh_raw[];
    const int tid = threadIdx.x, T = blockDim.x;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64 slot = (u64)un[0] | ((u64)un[1] << 32);
    if (!slot) return;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    if (cnt == 0) return;
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    (void)pg; (void)pu;
    const signed char* dw = (const signed char*)pd;
    const u16* drs = (const u16*)(dw + (u64)hid * inter);
    const u16* dcol = drs + hid;
    const int nch = inter >> 4, c4 = inter >> 2;
    int4* xa_q = (int4*)sh_raw;
    float* xa_s = (float*)(xa_q + (size_t)cnt * nch);
    for (int t = tid; t < cnt * c4; t += T) {
        const unsigned am = __activemask();
        const int j = t / c4, m = t - j * c4;
        const float4 av = ((const float4*)(act + ((u64)blockIdx.y * Q4_UR + j) * inter))[m];
        const uint2 dw2 = ((const uint2*)(dcol + (size_t)m * 4))[0];
        const float v0 = av.x * h2f(dw2.x & 0xffffu), v1 = av.y * h2f(dw2.x >> 16);
        const float v2 = av.z * h2f(dw2.y & 0xffffu), v3 = av.w * h2f(dw2.y >> 16);
        float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        mx = fmaxf(mx, __shfl_xor_sync(am, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(am, mx, 2));
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        ((int*)(xa_q + (size_t)j * nch + (m >> 2)))[m & 3] = tube_pack4(
            __float2int_rn(v0 * inv), __float2int_rn(v1 * inv), __float2int_rn(v2 * inv), __float2int_rn(v3 * inv));
        if ((m & 3) == 0) xa_s[(size_t)j * nch + (m >> 2)] = mx > 0.0f ? mx * (1.0f / 127.0f) : 0.0f;
    }
    __syncthreads();
    switch (cnt) {
        case 1: q8_d_dp4a_body<1>(dw, drs, xa_q, xa_s, part, inter, hid, rb, 1); break;
        case 2: q8_d_dp4a_body<2>(dw, drs, xa_q, xa_s, part, inter, hid, rb, 2); break;
        case 3: q8_d_dp4a_body<3>(dw, drs, xa_q, xa_s, part, inter, hid, rb, 3); break;
        case 4: q8_d_dp4a_body<4>(dw, drs, xa_q, xa_s, part, inter, hid, rb, 4); break;
        case 5: q8_d_dp4a_body<5>(dw, drs, xa_q, xa_s, part, inter, hid, rb, 5); break;
        case 6: q8_d_dp4a_body<6>(dw, drs, xa_q, xa_s, part, inter, hid, rb, 6); break;
        case 7: q8_d_dp4a_body<7>(dw, drs, xa_q, xa_s, part, inter, hid, rb, 7); break;
        case 8: q8_d_dp4a_body<8>(dw, drs, xa_q, xa_s, part, inter, hid, rb, 8); break;
        default: q8_d_dp4a_body<0>(dw, drs, xa_q, xa_s, part, inter, hid, rb, cnt); break;
    }
}

// ---------------------------------------------------------------- latent NVFP4 experts (Edge0)
// A latent layer's routed experts work in an `L`-wide copy of the token: expert e of group
// labels[e] reads row (t * G + g) of xl [n * G][L] (D_g x) and its weighted output is summed into
// row (t * G + g) of acc [n * G][L], which U brings back to the hidden width. An expert slot holds
// gate [ff][L], up [ff][L], down [L][ff], each an `nvfp4` payload: E2M1 codes (rows * cols / 2,
// element 2j in the low nibble of byte j), UE4M3 scales (one per 16 elements), an f32 global.

// E2M1 code -> float, from the bits (sign bit 3, exponent bits 2..1, mantissa bit 0).
__device__ __forceinline__ float lat_e2m1(u32 c) {
    const u32 e = (c >> 1) & 3u, m = c & 1u;
    const u32 mag = e ? (((e + 126u) << 23) | (m << 22)) : (m ? 0x3F000000u : 0u);
    return __int_as_float((int)(mag | ((c & 8u) << 28)));
}
// UE4M3 byte -> float (ggml's contract: bit 7 ignored, 0x7F reads as zero).
__device__ __forceinline__ float lat_ue4m3(u32 b) {
    b &= 0x7Fu;
    if (b == 0u || b == 0x7Fu) return 0.0f;
    const u32 e = (b >> 3) & 15u, m = b & 7u;
    return e ? __int_as_float((int)(((e + 120u) << 23) | (m << 20))) : (float)m * 0.001953125f;
}
// Bytes a payload of rows x cols takes in a slot: the payload, rounded up to 16 so every matrix's
// codes start 16-byte aligned.
__device__ __forceinline__ u64 lat_pbytes(int rows, int cols) {
    return ((u64)rows * cols / 2 + (u64)rows * cols / 16 + 4 + 15) & ~(u64)15;
}
// The f32 global of a payload.
__device__ __forceinline__ float lat_glob(const u8* p, int rows, int cols) {
    return *(const float*)(p + (u64)rows * cols / 2 + (u64)rows * cols / 16);
}
#if Q4_V100
// A byte of two E2M1 codes -> their f16 pair (low code first), exact.
__device__ __forceinline__ u32 lat_h2(u32 b) {
    const u32 hb = __byte_perm(0x3E3C3800u, 0x46444240u, b & 0x77u);
    return __byte_perm(hb, 0u, 0x1404u) | ((b & 0x8u) << 12) | ((b & 0x80u) << 24);
}
// Sixteen elements (one scale group) of a row against sixteen staged values (swizzled or linear stride).
__device__ __forceinline__ float lat_dot16_str(uint2 w, u32 sc, const float* x, int st) {
    const u32 ws[2] = {w.x, w.y};
    float a = 0.0f;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const u32 h2 = lat_h2((ws[j] >> (8 * k)) & 0xFFu);
            const int idx = 8 * j + 2 * k;
            a = fmaf(h2f((u16)h2), x[idx * st], fmaf(h2f((u16)(h2 >> 16)), x[(idx + 1) * st], a));
        }
    }
    return a * lat_ue4m3(sc);
}
__device__ __forceinline__ float lat_dot16(const u8* codes, u32 sc, const float* x) {
    return lat_dot16_str(*(const uint2*)codes, sc, x, 1);
}
__device__ __forceinline__ void lat_dot16_gu_str(uint2 wg, u32 sg, uint2 wu, u32 su, const float* x, int st, float& ag, float& au) {
    const u32 g0 = wg.x, g1 = wg.y, u0 = wu.x, u1 = wu.y;
    float sg_acc = 0.0f, su_acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const u32 gh = lat_h2((g0 >> (8 * k)) & 0xFFu);
        const u32 uh = lat_h2((u0 >> (8 * k)) & 0xFFu);
        const float x0 = x[(2 * k) * st], x1 = x[(2 * k + 1) * st];
        sg_acc = fmaf(h2f((u16)gh), x0, fmaf(h2f((u16)(gh >> 16)), x1, sg_acc));
        su_acc = fmaf(h2f((u16)uh), x0, fmaf(h2f((u16)(uh >> 16)), x1, su_acc));
    }
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const u32 gh = lat_h2((g1 >> (8 * k)) & 0xFFu);
        const u32 uh = lat_h2((u1 >> (8 * k)) & 0xFFu);
        const float x0 = x[(8 + 2 * k) * st], x1 = x[(8 + 2 * k + 1) * st];
        sg_acc = fmaf(h2f((u16)gh), x0, fmaf(h2f((u16)(gh >> 16)), x1, sg_acc));
        su_acc = fmaf(h2f((u16)uh), x0, fmaf(h2f((u16)(uh >> 16)), x1, su_acc));
    }
    ag += sg_acc * lat_ue4m3(sg);
    au += su_acc * lat_ue4m3(su);
}

// Gate and up of every pick: act [n * topk][ff] = silu(sg * (G x)) * (su * (U x)), x the pick's latent
// row. Grid (ff / rb, n * topk), 256 threads; the row of x is staged once a block.
extern "C" __global__ void __launch_bounds__(256) q4_lat_gu(const int* __restrict__ picks, const int* __restrict__ labels,
                                                            const u64* __restrict__ tbl, const float* __restrict__ xl,
                                                            float* __restrict__ act, int ff, int L, int G, int topk, int rb)
{ PDL_PRO();
    extern __shared__ float lx[];
    const int r = blockIdx.y, e = picks[r], tid = threadIdx.x;
    const int r0 = blockIdx.x * rb, r1 = min(r0 + rb, ff);
    if (e < 0) {
        for (int i = r0 + tid; i < r1; i += blockDim.x) act[(u64)r * ff + i] = 0.0f;
        return;
    }
    const u8* gp = (const u8*)tbl[e];
    if (!gp) return;
    const u64 pb = lat_pbytes(ff, L);
    const u8* up = gp + pb;
    const int gpr = L >> 4;
    const float sg = lat_glob(gp, ff, L), su = lat_glob(up, ff, L);
    const u8* gsc = gp + (u64)ff * L / 2;
    const u8* usc = up + (u64)ff * L / 2;
    const float* x = xl + ((u64)(r / topk) * G + labels[e]) * L;
    if ((L & 255) == 0 && (r1 - r0) <= 16 && (int)blockDim.x == 256) {
        // 16 threads per row, swizzled lx[it*256 + j*16 + l16] (zero bank conflicts in exact L*4 bytes),
        // 100% lane utilization across all it = 0..(L/256)-1 and overlapped it=0 load with lx staging.
        const int hr = tid >> 4, l16 = tid & 15;
        const int row = r0 + hr;
        const bool ok = row < r1;
        const int ni = L >> 8;
        uint2 wg_next = make_uint2(0u, 0u), wu_next = make_uint2(0u, 0u);
        u32 sg_next = 0u, su_next = 0u;
        if (ok) {
            const u64 o = (u64)row * gpr + l16;
            wg_next = ((const uint2*)gp)[o];
            wu_next = ((const uint2*)up)[o];
            sg_next = gsc[o];
            su_next = usc[o];
        }
        const int l4 = L >> 2;
        for (int m4 = tid; m4 < l4; m4 += 256) {
            const float4 v = ((const float4*)x)[m4];
            const int k = m4 >> 2, it = k >> 4, kl = k & 15, q = (m4 & 3) * 4;
            float* p = lx + it * 256 + q * 16 + kl;
            p[0] = v.x; p[16] = v.y; p[32] = v.z; p[48] = v.w;
        }
        __syncthreads();
        float ag = 0.0f, au = 0.0f;
        for (int it = 0; it < ni; it++) {
            const uint2 wg_cur = wg_next, wu_cur = wu_next;
            const u32 sg_cur = sg_next, su_cur = su_next;
            if (ok && it + 1 < ni) {
                const u64 o = (u64)row * gpr + (it + 1) * 16 + l16;
                wg_next = ((const uint2*)gp)[o];
                wu_next = ((const uint2*)up)[o];
                sg_next = gsc[o];
                su_next = usc[o];
            }
            const float* p = lx + it * 256 + l16;
            lat_dot16_gu_str(wg_cur, sg_cur, wu_cur, su_cur, p, 16, ag, au);
        }
        ag += __shfl_xor_sync(0xffffffffu, ag, 8);
        ag += __shfl_xor_sync(0xffffffffu, ag, 4);
        ag += __shfl_xor_sync(0xffffffffu, ag, 2);
        ag += __shfl_xor_sync(0xffffffffu, ag, 1);
        au += __shfl_xor_sync(0xffffffffu, au, 8);
        au += __shfl_xor_sync(0xffffffffu, au, 4);
        au += __shfl_xor_sync(0xffffffffu, au, 2);
        au += __shfl_xor_sync(0xffffffffu, au, 1);
        if (l16 == 0 && ok) act[(u64)r * ff + row] = silu_f(sg * ag) * (su * au);
        return;
    }
    const int warp = tid >> 5, lane = tid & 31, NW = blockDim.x >> 5;
    for (int i = tid; i < L; i += blockDim.x) lx[i] = x[i];
    __syncthreads();
    for (int row = r0 + warp; row < r1; row += NW) {
        float ag = 0.0f, au = 0.0f;
        for (int k = lane; k < gpr; k += 32) {
            const u64 o = (u64)row * gpr + k;
            ag += lat_dot16(gp + o * 8, gsc[o], lx + k * 16);
            au += lat_dot16(up + o * 8, usc[o], lx + k * 16);
        }
        for (int s = 16; s > 0; s >>= 1) {
            ag += __shfl_xor_sync(0xffffffffu, ag, s);
            au += __shfl_xor_sync(0xffffffffu, au, s);
        }
        if (lane == 0) act[(u64)r * ff + row] = silu_f(sg * ag) * (su * au);
    }
}

// Down of every pick: y [n * topk][L] = sd * (D act). Grid (L / rb, n * topk), 256 threads.
extern "C" __global__ void __launch_bounds__(256) q4_lat_dn(const int* __restrict__ picks, const u64* __restrict__ tbl,
                                                            const float* __restrict__ act, float* __restrict__ y, int ff, int L, int rb)
{ PDL_PRO();
    extern __shared__ float la[];
    const int r = blockIdx.y, e = picks[r], tid = threadIdx.x;
    const int r0 = blockIdx.x * rb, r1 = min(r0 + rb, L);
    if (e < 0) {
        for (int i = r0 + tid; i < r1; i += blockDim.x) y[(u64)r * L + i] = 0.0f;
        return;
    }
    if (!tbl[e]) return;
    const u8* dp = (const u8*)tbl[e] + 2 * lat_pbytes(ff, L);
    const int gpr = ff >> 4;
    const float sd = lat_glob(dp, L, ff);
    const u8* dsc = dp + (u64)L * ff / 2;
    if ((ff & 127) == 0 && ff <= 1024 && (r1 - r0) <= 16 && (int)blockDim.x == 256) {
        // 16 threads per row, each handling 1 uint32 (8 elements) per iteration across ni = ff / 128 iters
        // (for ff=640: 5 exact iters, 100% lane utilization, all 5 weights prefetched before __syncthreads()).
        const int hr = tid >> 4, l16 = tid & 15, row = r0 + hr;
        const bool ok = row < r1;
        const int ni = ff >> 7;
        u32 dw[8];
        u8 ds[8];
        if (ok) {
            const u32* drow = (const u32*)dp + (u64)row * (ff >> 3);
            const u8* srow = dsc + (u64)row * gpr;
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                if (it >= ni) break;
                const int wi = it * 16 + l16;
                dw[it] = drow[wi];
                ds[it] = srow[wi >> 1];
            }
        }
        const int f4 = ff >> 2;
        for (int m4 = tid; m4 < f4; m4 += 256) {
            const float4 v = ((const float4*)(act + (u64)r * ff))[m4];
            const int wi = m4 >> 1, hq = m4 & 1, it = wi >> 4, kl = wi & 15;
            float* p = la + it * 128 + hq * 64 + kl;
            p[0] = v.x; p[16] = v.y; p[32] = v.z; p[48] = v.w;
        }
        __syncthreads();
        float a = 0.0f;
        if (ok) {
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                if (it >= ni) break;
                const u32 w = dw[it];
                const float* p = la + it * 128 + l16;
                float s = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const u32 h2 = lat_h2((w >> (8 * k)) & 0xFFu);
                    s = fmaf(h2f((u16)h2), p[(2 * k) * 16], fmaf(h2f((u16)(h2 >> 16)), p[(2 * k + 1) * 16], s));
                }
                a += s * lat_ue4m3(ds[it]);
            }
        }
        a += __shfl_xor_sync(0xffffffffu, a, 8);
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        if (l16 == 0 && ok) y[(u64)r * L + row] = sd * a;
        return;
    }
    const int warp = tid >> 5, lane = tid & 31, NW = blockDim.x >> 5;
    for (int i = tid; i < ff; i += blockDim.x) la[i] = act[(u64)r * ff + i];
    __syncthreads();
    for (int row = r0 + warp; row < r1; row += NW) {
        float a = 0.0f;
        for (int k = lane; k < gpr; k += 32) {
            const u64 o = (u64)row * gpr + k;
            a += lat_dot16(dp + o * 8, dsc[o], la + k * 16);
        }
        for (int s = 16; s > 0; s >>= 1) a += __shfl_xor_sync(0xffffffffu, a, s);
        if (lane == 0) y[(u64)r * L + row] = sd * a;
    }
}
#else
// Sixteen elements (one scale group) of a row against sixteen staged values.
__device__ __forceinline__ float lat_dot16(const u8* codes, u32 sc, const float* x) {
    const uint2 w = *(const uint2*)codes;
    float a = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const u32 by = (w.x >> (8 * k)) & 0xFFu;
        a += lat_e2m1(by & 15u) * x[2 * k] + lat_e2m1(by >> 4) * x[2 * k + 1];
    }
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const u32 by = (w.y >> (8 * k)) & 0xFFu;
        a += lat_e2m1(by & 15u) * x[8 + 2 * k] + lat_e2m1(by >> 4) * x[8 + 2 * k + 1];
    }
    return a * lat_ue4m3(sc);
}

// Gate and up of every pick: act [n * topk][ff] = silu(sg * (G x)) * (su * (U x)), x the pick's latent
// row. Grid (ff / rb, n * topk), 256 threads; the row of x is staged once a block.
extern "C" __global__ void q4_lat_gu(const int* __restrict__ picks, const int* __restrict__ labels,
                                     const u64* __restrict__ tbl, const float* __restrict__ xl,
                                     float* __restrict__ act, int ff, int L, int G, int topk, int rb)
{ PDL_PRO();
    extern __shared__ float lx[];
    const int r = blockIdx.y, e = picks[r];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, NW = blockDim.x >> 5;
    const int r0 = blockIdx.x * rb, r1 = min(r0 + rb, ff);
    if (e < 0) {
        for (int i = r0 + threadIdx.x; i < r1; i += blockDim.x) act[(u64)r * ff + i] = 0.0f;
        return;
    }
    // an expert outside the card's bank: the host computes its rows (`q4_lat_put` lays them in)
    const u8* gp = (const u8*)tbl[e];
    if (!gp) return;
    const float* x = xl + ((u64)(r / topk) * G + labels[e]) * L;
    for (int i = threadIdx.x; i < L; i += blockDim.x) lx[i] = x[i];
    __syncthreads();
    const u64 pb = lat_pbytes(ff, L);
    const u8* up = gp + pb;
    const int gpr = L >> 4;
    const float sg = lat_glob(gp, ff, L), su = lat_glob(up, ff, L);
    const u8* gsc = gp + (u64)ff * L / 2;
    const u8* usc = up + (u64)ff * L / 2;
    for (int row = r0 + warp; row < r1; row += NW) {
        float ag = 0.0f, au = 0.0f;
        for (int k = lane; k < gpr; k += 32) {
            const u64 o = (u64)row * gpr + k;
            ag += lat_dot16(gp + o * 8, gsc[o], lx + k * 16);
            au += lat_dot16(up + o * 8, usc[o], lx + k * 16);
        }
        for (int s = 16; s > 0; s >>= 1) {
            ag += __shfl_xor_sync(0xffffffffu, ag, s);
            au += __shfl_xor_sync(0xffffffffu, au, s);
        }
        if (lane == 0) act[(u64)r * ff + row] = silu_f(sg * ag) * (su * au);
    }
}

// Down of every pick: y [n * topk][L] = sd * (D act). Grid (L / rb, n * topk), 256 threads.
extern "C" __global__ void q4_lat_dn(const int* __restrict__ picks, const u64* __restrict__ tbl,
                                     const float* __restrict__ act, float* __restrict__ y, int ff, int L, int rb)
{ PDL_PRO();
    extern __shared__ float la[];
    const int r = blockIdx.y, e = picks[r];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, NW = blockDim.x >> 5;
    const int r0 = blockIdx.x * rb, r1 = min(r0 + rb, L);
    if (e < 0) {
        for (int i = r0 + threadIdx.x; i < r1; i += blockDim.x) y[(u64)r * L + i] = 0.0f;
        return;
    }
    if (!tbl[e]) return;
    for (int i = threadIdx.x; i < ff; i += blockDim.x) la[i] = act[(u64)r * ff + i];
    __syncthreads();
    const u8* dp = (const u8*)tbl[e] + 2 * lat_pbytes(ff, L);
    const int gpr = ff >> 4;
    const float sd = lat_glob(dp, L, ff);
    const u8* dsc = dp + (u64)L * ff / 2;
    for (int row = r0 + warp; row < r1; row += NW) {
        float a = 0.0f;
        for (int k = lane; k < gpr; k += 32) {
            const u64 o = (u64)row * gpr + k;
            a += lat_dot16(dp + o * 8, dsc[o], la + k * 16);
        }
        for (int s = 16; s > 0; s >>= 1) a += __shfl_xor_sync(0xffffffffu, a, s);
        if (lane == 0) y[(u64)r * L + row] = sd * a;
    }
}
#endif

#ifndef LAT_RPW
#define LAT_RPW 4
#endif
// 32 elements (two scale groups: codes w, scales s2 low and high byte) against the staged x chunk xv.
__device__ __forceinline__ float lat_dot32(uint4 w, u32 s2, const float* xv) {
    float a0 = 0.0f, a1 = 0.0f;
    const u32 ws[4] = {w.x, w.y, w.z, w.w};
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        float a = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            const u32 by = (ws[k] >> (8 * b)) & 0xFFu;
            a += lat_e2m1(by & 15u) * xv[8 * k + 2 * b] + lat_e2m1(by >> 4) * xv[8 * k + 2 * b + 1];
        }
        if (k < 2) a0 += a; else a1 += a;
    }
    return a0 * lat_ue4m3(s2 & 0xFFu) + a1 * lat_ue4m3((s2 >> 8) & 0xFFu);
}

// `q4_lat_gu` with LAT_RPW rows a warp in flight together and 16-byte loads (two scale groups a load);
// the latent row is staged transposed (element j of 32-chunk q at j * CP + q, CP odd: no bank conflicts).
// Grid (ff / rb, n * topk), rb = 8 warps x LAT_RPW.
extern "C" __global__ void q4_lat_gu2(const int* __restrict__ picks, const int* __restrict__ labels,
                                      const u64* __restrict__ tbl, const float* __restrict__ xl,
                                      float* __restrict__ act, int ff, int L, int G, int topk, int rb)
{ PDL_PRO();
    extern __shared__ float lx[];
    const int r = blockIdx.y, e = picks[r];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, NW = blockDim.x >> 5;
    const int r0 = blockIdx.x * rb, r1 = min(r0 + rb, ff);
    if (e < 0) {
        for (int i = r0 + threadIdx.x; i < r1; i += blockDim.x) act[(u64)r * ff + i] = 0.0f;
        return;
    }
    const u8* gp = (const u8*)tbl[e];
    if (!gp) return;
    const int nq = L >> 5, CP = nq | 1;
    const float* x = xl + ((u64)(r / topk) * G + labels[e]) * L;
    for (int i = threadIdx.x; i < L; i += blockDim.x) lx[(i & 31) * CP + (i >> 5)] = x[i];
    __syncthreads();
    const u8* up = gp + lat_pbytes(ff, L);
    const float sg = lat_glob(gp, ff, L), su = lat_glob(up, ff, L);
    const u8* gsc = gp + (u64)ff * L / 2;
    const u8* usc = up + (u64)ff * L / 2;
    const int gpr = L >> 4;
    float ag[LAT_RPW], au[LAT_RPW];
    #pragma unroll
    for (int a = 0; a < LAT_RPW; a++) ag[a] = au[a] = 0.0f;
    for (int q = lane; q < nq; q += 32) {
        float xv[32];
        #pragma unroll
        for (int j = 0; j < 32; j++) xv[j] = lx[j * CP + q];
        #pragma unroll
        for (int a = 0; a < LAT_RPW; a++) {
            const int row = r0 + warp + a * NW;
            if (row >= r1) break;
            const uint4 wg = *(const uint4*)(gp + (u64)row * (L / 2) + q * 16);
            const uint4 wu = *(const uint4*)(up + (u64)row * (L / 2) + q * 16);
            const u32 s2g = *(const unsigned short*)(gsc + (u64)row * gpr + 2 * q);
            const u32 s2u = *(const unsigned short*)(usc + (u64)row * gpr + 2 * q);
            ag[a] += lat_dot32(wg, s2g, xv);
            au[a] += lat_dot32(wu, s2u, xv);
        }
    }
    #pragma unroll
    for (int a = 0; a < LAT_RPW; a++) {
        float g = ag[a], u = au[a];
        for (int o = 16; o > 0; o >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, o);
            u += __shfl_xor_sync(0xffffffffu, u, o);
        }
        const int row = r0 + warp + a * NW;
        if (lane == 0 && row < r1) act[(u64)r * ff + row] = silu_f(sg * g) * (su * u);
    }
}

// `q4_lat_dn` in the same form: y [n * topk][L] = sd * (D act). Grid (L / rb, n * topk).
extern "C" __global__ void q4_lat_dn2(const int* __restrict__ picks, const u64* __restrict__ tbl,
                                      const float* __restrict__ act, float* __restrict__ y, int ff, int L, int rb)
{ PDL_PRO();
    extern __shared__ float la[];
    const int r = blockIdx.y, e = picks[r];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, NW = blockDim.x >> 5;
    const int r0 = blockIdx.x * rb, r1 = min(r0 + rb, L);
    if (e < 0) {
        for (int i = r0 + threadIdx.x; i < r1; i += blockDim.x) y[(u64)r * L + i] = 0.0f;
        return;
    }
    if (!tbl[e]) return;
    const int nq = ff >> 5, CP = nq | 1;
    for (int i = threadIdx.x; i < ff; i += blockDim.x) la[(i & 31) * CP + (i >> 5)] = act[(u64)r * ff + i];
    __syncthreads();
    const u8* dp = (const u8*)tbl[e] + 2 * lat_pbytes(ff, L);
    const float sd = lat_glob(dp, L, ff);
    const u8* dsc = dp + (u64)L * ff / 2;
    const int gpr = ff >> 4;
    float ad[LAT_RPW];
    #pragma unroll
    for (int a = 0; a < LAT_RPW; a++) ad[a] = 0.0f;
    for (int q = lane; q < nq; q += 32) {
        float xv[32];
        #pragma unroll
        for (int j = 0; j < 32; j++) xv[j] = la[j * CP + q];
        #pragma unroll
        for (int a = 0; a < LAT_RPW; a++) {
            const int row = r0 + warp + a * NW;
            if (row >= r1) break;
            const uint4 w = *(const uint4*)(dp + (u64)row * (ff / 2) + q * 16);
            const u32 s2 = *(const unsigned short*)(dsc + (u64)row * gpr + 2 * q);
            ad[a] += lat_dot32(w, s2, xv);
        }
    }
    #pragma unroll
    for (int a = 0; a < LAT_RPW; a++) {
        float v = ad[a];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const int row = r0 + warp + a * NW;
        if (lane == 0 && row < r1) y[(u64)r * L + row] = sd * v;
    }
}

// ---------------------------------------------------------------- latent prompt GEMMs straight from NVFP4
//
// A prompt chunk's routed experts as grouped GEMMs on the tensor cores with no dense copy of the weights:
// a block takes one unit (an expert's run of up to 64 rows of the chunk, `units` = {slot lo, slot hi,
// first row, rows}) and 64 output features; each warp 16 of them. The A fragments of `mma.m16n8k16` come
// from the slot's E2M1 codes and UE4M3 scales decoded in registers into exact f16 (a code's magnitude by
// two byte permutes, its sign by a shift, the group's scale by one multiply: a product of a 2-bit and a
// 4-bit significand), the B fragments from the rows' f16 inputs staged in shared memory 32 columns at a
// time; f32 accumulators, the tensor's global applied once at the end.

#if !Q4_V100
// A byte of two E2M1 codes -> their f16 pair (low code first), exact.
__device__ __forceinline__ u32 lat_h2(u32 b) {
    const u32 hb = __byte_perm(0x3E3C3800u, 0x46444240u, b & 0x77u);
    return __byte_perm(hb, 0u, 0x1404u) | ((b & 0x8u) << 12) | ((b & 0x80u) << 24);
}
#endif
__device__ __forceinline__ u32 lat_hmul2(u32 a, u32 s) {
    u32 r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(s));
    return r;
}
// a UE4M3 byte as an f16 pair (exact)
__device__ __forceinline__ u32 lat_s2(u32 b) {
    const u32 v = (u32)f2h(lat_ue4m3(b));
    return v | (v << 16);
}
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void lat_mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#else
// Volta and Turing (sm_70, sm_75) have tensor cores but not this shape: theirs is m8n8k4, C (8 x 8) += A (8 x 4) B (4 x 8).
// A lane holds row q of A (its four f16 as two pairs) and column q of B (its four f16), q = lane % 4, plus 4 in the
// warp's upper half; the lanes that share a q hold the same values. Its eight f32 of C are NOT row q: they are two
// rows, r = lane % 2 (plus 4 in the upper half) in registers 0, 1, 4, 5 and r + 2 in registers 2, 3, 6, 7, at the
// columns cb, cb + 1 and cb + 4, cb + 5 with cb = lane & 2 (measured on a V100: scripts/cuda/bench/
// mma84_probe.cu). The lanes 0-3 and 16-19 of a warp hold all 64 elements between them.
#define LAT84_ROW(lane, i) ((((lane) & 1) | (((lane) >> 4) << 2)) + (((i) & 2) ? 2 : 0))
#define LAT84_COL(lane, i) (((lane) & 2) + ((i) & 1) + (((i) & 4) ? 4 : 0))
__device__ __forceinline__ void lat_mma(float*, u32, u32, u32, u32, u32, u32) { }
__device__ __forceinline__ void lat_mma84(float* c, u32 a0, u32 a1, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif
// The A fragment of k16 half `h` of a 32-column step: rows `wa` / `wb` (16 code bytes each), their two
// scale bytes `sa` / `sb`; lane (gid, tig) takes bytes tig and tig + 4 of the half's 8.
__device__ __forceinline__ void lat_afrag(uint4 wa, uint4 wb, u32 sa, u32 sb, int h, int tig, u32* a) {
    const u32 xa0 = h ? wa.z : wa.x, xa1 = h ? wa.w : wa.y, xb0 = h ? wb.z : wb.x, xb1 = h ? wb.w : wb.y;
    const u32 ssa = lat_s2((sa >> (8 * h)) & 0xFFu), ssb = lat_s2((sb >> (8 * h)) & 0xFFu);
    a[0] = lat_hmul2(lat_h2((xa0 >> (8 * tig)) & 0xFFu), ssa);
    a[1] = lat_hmul2(lat_h2((xb0 >> (8 * tig)) & 0xFFu), ssb);
    a[2] = lat_hmul2(lat_h2((xa1 >> (8 * tig)) & 0xFFu), ssa);
    a[3] = lat_hmul2(lat_h2((xb1 >> (8 * tig)) & 0xFFu), ssb);
}

#define LAT_XP 20
#if __CUDA_ARCH__ >= 800
// gate and up of every unit's rows: act [row][ff] (f16) = silu(sg * (G x)) * (su * (U x)), x the row's latent
// input xl [rowtok[row]] (f16, L wide). Grid (units, ff / 64), 128 threads.
extern "C" __global__ void __launch_bounds__(128) q4_lat_ggu(const int4* __restrict__ units, const int* __restrict__ rowtok,
                                                             const unsigned short* __restrict__ xl, unsigned short* __restrict__ act,
                                                             int ff, int L)
{ PDL_PRO();
    __shared__ __align__(16) u32 xs[2][64 * LAT_XP];
    const int4 un = units[blockIdx.x];
    const u8* gp = (const u8*)(((u64)(u32)un.y << 32) | (u64)(u32)un.x);
    const int off = un.z, cnt = un.w;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const u8* upp = gp + lat_pbytes(ff, L);
    const u8* gsc = gp + (u64)ff * L / 2;
    const u8* usc = upp + (u64)ff * L / 2;
    const int gpr = L >> 4, half_l = L >> 1;
    const int ra = blockIdx.y * 64 + warp * 16 + gid, rb = ra + 8;
    float ag[8][4], au[8][4];
    #pragma unroll
    for (int n = 0; n < 8; n++)
        #pragma unroll
        for (int i = 0; i < 4; i++) ag[n][i] = au[n][i] = 0.0f;
    const int nt = (cnt + 7) >> 3;
    auto load = [&](int buf, int k0) {
        for (int i = tid; i < 256; i += 128) {
            const int t = i >> 2, part = i & 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < cnt) v = *(const uint4*)(xl + (u64)rowtok[off + t] * L + k0 + part * 8);
            *(uint4*)&xs[buf][t * LAT_XP + part * 4] = v;
        }
    };
    const int nk = L >> 5;
    load(0, 0);
    __syncthreads();
    for (int kk = 0; kk < nk; kk++) {
        const int buf = kk & 1;
        if (kk + 1 < nk) load(buf ^ 1, (kk + 1) * 32);
        const uint4 ga = *(const uint4*)(gp + (u64)ra * half_l + kk * 16);
        const uint4 gb = *(const uint4*)(gp + (u64)rb * half_l + kk * 16);
        const uint4 ua = *(const uint4*)(upp + (u64)ra * half_l + kk * 16);
        const uint4 ub = *(const uint4*)(upp + (u64)rb * half_l + kk * 16);
        const u32 sga = *(const unsigned short*)(gsc + (u64)ra * gpr + 2 * kk);
        const u32 sgb = *(const unsigned short*)(gsc + (u64)rb * gpr + 2 * kk);
        const u32 sua = *(const unsigned short*)(usc + (u64)ra * gpr + 2 * kk);
        const u32 sub = *(const unsigned short*)(usc + (u64)rb * gpr + 2 * kk);
        const u32* X = xs[buf];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            u32 a[4], b[4];
            lat_afrag(ga, gb, sga, sgb, h, tig, a);
            lat_afrag(ua, ub, sua, sub, h, tig, b);
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                if (n >= nt) break;
                const u32 b0 = X[(n * 8 + gid) * LAT_XP + h * 8 + tig];
                const u32 b1 = X[(n * 8 + gid) * LAT_XP + h * 8 + tig + 4];
                lat_mma(ag[n], a[0], a[1], a[2], a[3], b0, b1);
                lat_mma(au[n], b[0], b[1], b[2], b[3], b0, b1);
            }
        }
        __syncthreads();
    }
    const float sg = lat_glob(gp, ff, L), su = lat_glob(upp, ff, L);
    #pragma unroll
    for (int n = 0; n < 8; n++) {
        if (n >= nt) break;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int t = n * 8 + 2 * tig + (i & 1), row = i < 2 ? ra : rb;
            if (t < cnt)
                act[(u64)(off + t) * ff + row] = f2h_sat(silu_f(sg * ag[n][i]) * (su * au[n][i]));
        }
    }
}

// down of every unit's rows: y [rowpick[row]][L] = sd * (D act[row]) (f32). Grid (units, L / 64), 128 threads.
extern "C" __global__ void __launch_bounds__(128) q4_lat_gdn(const int4* __restrict__ units, const int* __restrict__ rowpick,
                                                             const unsigned short* __restrict__ act, float* __restrict__ y,
                                                             int ff, int L)
{ PDL_PRO();
    __shared__ __align__(16) u32 xs[2][64 * LAT_XP];
    const int4 un = units[blockIdx.x];
    const u8* dp = (const u8*)(((u64)(u32)un.y << 32) | (u64)(u32)un.x) + 2 * lat_pbytes(ff, L);
    const int off = un.z, cnt = un.w;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const u8* dsc = dp + (u64)L * ff / 2;
    const int gpr = ff >> 4, half_f = ff >> 1;
    const int ra = blockIdx.y * 64 + warp * 16 + gid, rb = ra + 8;
    float ad[8][4];
    #pragma unroll
    for (int n = 0; n < 8; n++)
        #pragma unroll
        for (int i = 0; i < 4; i++) ad[n][i] = 0.0f;
    const int nt = (cnt + 7) >> 3;
    auto load = [&](int buf, int k0) {
        for (int i = tid; i < 256; i += 128) {
            const int t = i >> 2, part = i & 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < cnt) v = *(const uint4*)(act + (u64)(off + t) * ff + k0 + part * 8);
            *(uint4*)&xs[buf][t * LAT_XP + part * 4] = v;
        }
    };
    const int nk = ff >> 5;
    load(0, 0);
    __syncthreads();
    for (int kk = 0; kk < nk; kk++) {
        const int buf = kk & 1;
        if (kk + 1 < nk) load(buf ^ 1, (kk + 1) * 32);
        const uint4 wa = *(const uint4*)(dp + (u64)ra * half_f + kk * 16);
        const uint4 wb = *(const uint4*)(dp + (u64)rb * half_f + kk * 16);
        const u32 sa = *(const unsigned short*)(dsc + (u64)ra * gpr + 2 * kk);
        const u32 sb = *(const unsigned short*)(dsc + (u64)rb * gpr + 2 * kk);
        const u32* X = xs[buf];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            u32 a[4];
            lat_afrag(wa, wb, sa, sb, h, tig, a);
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                if (n >= nt) break;
                const u32 b0 = X[(n * 8 + gid) * LAT_XP + h * 8 + tig];
                const u32 b1 = X[(n * 8 + gid) * LAT_XP + h * 8 + tig + 4];
                lat_mma(ad[n], a[0], a[1], a[2], a[3], b0, b1);
            }
        }
        __syncthreads();
    }
    const float sd = lat_glob(dp, L, ff);
    #pragma unroll
    for (int n = 0; n < 8; n++) {
        if (n >= nt) break;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int t = n * 8 + 2 * tig + (i & 1), row = i < 2 ? ra : rb;
            if (t < cnt) y[(u64)rowpick[off + t] * L + row] = sd * ad[n][i];
        }
    }
}
#else
#if Q4_V100
// The same two kernels on the m8n8k4 shape (Volta, Turing). A warp takes its sixteen rows as two halves of eight, a pass
// over the columns a half: a lane holds one row's weights for the step (the lanes of one row read the same bytes), the
// rows' inputs come from the same staging as above, and a lane's accumulators keep two rows at four tokens of a group
// (LAT84_ROW, LAT84_COL). The first four lanes of each half of a warp write: all eight rows, all eight tokens.
extern "C" __global__ void __launch_bounds__(128) q4_lat_ggu(const int4* __restrict__ units, const int* __restrict__ rowtok,
                                                             const unsigned short* __restrict__ xl, unsigned short* __restrict__ act,
                                                             int ff, int L)
{ PDL_PRO();
    __shared__ __align__(16) u32 xs[2][64 * LAT_XP];
    const int4 un = units[blockIdx.x];
    const u8* gp = (const u8*)(((u64)(u32)un.y << 32) | (u64)(u32)un.x);
    const int off = un.z, cnt = un.w;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = (lane & 3) | ((lane >> 4) << 2);
    const bool writer = ((lane >> 2) & 3) == 0;
    const u8* upp = gp + lat_pbytes(ff, L);
    const u8* gsc = gp + (u64)ff * L / 2;
    const u8* usc = upp + (u64)ff * L / 2;
    const int gpr = L >> 4, half_l = L >> 1;
    const int nt = (cnt + 7) >> 3;
    const int nk = L >> 5;
    const float sg = lat_glob(gp, ff, L), su = lat_glob(upp, ff, L);
    auto load = [&](int buf, int k0) {
        for (int i = tid; i < 256; i += 128) {
            const int t = i >> 2, part = i & 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < cnt) v = *(const uint4*)(xl + (u64)rowtok[off + t] * L + k0 + part * 8);
            *(uint4*)&xs[buf][t * LAT_XP + part * 4] = v;
        }
    };
    for (int hf = 0; hf < 2; hf++) {
        const int row = blockIdx.y * 64 + warp * 16 + hf * 8 + q;
        float ag[8][8], au[8][8];
        #pragma unroll
        for (int n = 0; n < 8; n++)
            #pragma unroll
            for (int i = 0; i < 8; i++) ag[n][i] = au[n][i] = 0.0f;
        load(0, 0);
        __syncthreads();
        for (int kk = 0; kk < nk; kk++) {
            const int buf = kk & 1;
            if (kk + 1 < nk) load(buf ^ 1, (kk + 1) * 32);
            const uint4 gw = *(const uint4*)(gp + (u64)row * half_l + kk * 16);
            const uint4 uw = *(const uint4*)(upp + (u64)row * half_l + kk * 16);
            const u32 sgs = *(const unsigned short*)(gsc + (u64)row * gpr + 2 * kk);
            const u32 sus = *(const unsigned short*)(usc + (u64)row * gpr + 2 * kk);
            const u32 gv[4] = {gw.x, gw.y, gw.z, gw.w}, uv[4] = {uw.x, uw.y, uw.z, uw.w};
            const u32* X = xs[buf];
            const u32 s2g0 = lat_s2(sgs & 0xFFu), s2g1 = lat_s2((sgs >> 8) & 0xFFu);
            const u32 s2u0 = lat_s2(sus & 0xFFu), s2u1 = lat_s2((sus >> 8) & 0xFFu);
            #pragma unroll
            for (int o = 0; o < 8; o++) {
                // columns 4o .. 4o + 3 of the step: code bytes 2o and 2o + 1, the scale of their group of sixteen
                const u32 s2g = o < 4 ? s2g0 : s2g1, s2u = o < 4 ? s2u0 : s2u1;
                const u32 gx = gv[o >> 1] >> (16 * (o & 1)), ux = uv[o >> 1] >> (16 * (o & 1));
                const u32 g0 = lat_hmul2(lat_h2(gx & 0xFFu), s2g), g1 = lat_hmul2(lat_h2((gx >> 8) & 0xFFu), s2g);
                const u32 u0 = lat_hmul2(lat_h2(ux & 0xFFu), s2u), u1 = lat_hmul2(lat_h2((ux >> 8) & 0xFFu), s2u);
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    if (n >= nt) break;
                    const u32 b0 = X[(n * 8 + q) * LAT_XP + 2 * o], b1 = X[(n * 8 + q) * LAT_XP + 2 * o + 1];
                    lat_mma84(ag[n], g0, g1, b0, b1);
                    lat_mma84(au[n], u0, u1, b0, b1);
                }
            }
            __syncthreads();
        }
        if (writer) {
            const int row0 = blockIdx.y * 64 + warp * 16 + hf * 8;
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                if (n >= nt) break;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int t = n * 8 + LAT84_COL(lane, i);
                    if (t < cnt) act[(u64)(off + t) * ff + row0 + LAT84_ROW(lane, i)] = f2h_sat(silu_f(sg * ag[n][i]) * (su * au[n][i]));
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) q4_lat_gdn(const int4* __restrict__ units, const int* __restrict__ rowpick,
                                                             const unsigned short* __restrict__ act, float* __restrict__ y,
                                                             int ff, int L)
{ PDL_PRO();
    __shared__ __align__(16) u32 xs[2][64 * LAT_XP];
    const int4 un = units[blockIdx.x];
    const u8* dp = (const u8*)(((u64)(u32)un.y << 32) | (u64)(u32)un.x) + 2 * lat_pbytes(ff, L);
    const int off = un.z, cnt = un.w;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = (lane & 3) | ((lane >> 4) << 2);
    const bool writer = ((lane >> 2) & 3) == 0;
    const u8* dsc = dp + (u64)L * ff / 2;
    const int gpr = ff >> 4, half_f = ff >> 1;
    const int nt = (cnt + 7) >> 3;
    const int nk = ff >> 5;
    const float sd = lat_glob(dp, L, ff);
    auto load = [&](int buf, int k0) {
        for (int i = tid; i < 256; i += 128) {
            const int t = i >> 2, part = i & 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < cnt) v = *(const uint4*)(act + (u64)(off + t) * ff + k0 + part * 8);
            *(uint4*)&xs[buf][t * LAT_XP + part * 4] = v;
        }
    };
    if (cnt <= 32) {
        const int row0_a = blockIdx.y * 64 + warp * 16 + q;
        const int row0_b = row0_a + 8;
        float ad0[4][8], ad1[4][8];
        #pragma unroll
        for (int n = 0; n < 4; n++)
            #pragma unroll
            for (int i = 0; i < 8; i++) ad0[n][i] = ad1[n][i] = 0.0f;
        load(0, 0);
        __syncthreads();
        for (int kk = 0; kk < nk; kk++) {
            const int buf = kk & 1;
            if (kk + 1 < nk) load(buf ^ 1, (kk + 1) * 32);
            const uint4 dw0 = *(const uint4*)(dp + (u64)row0_a * half_f + kk * 16);
            const uint4 dw1 = *(const uint4*)(dp + (u64)row0_b * half_f + kk * 16);
            const u32 sds0 = *(const unsigned short*)(dsc + (u64)row0_a * gpr + 2 * kk);
            const u32 sds1 = *(const unsigned short*)(dsc + (u64)row0_b * gpr + 2 * kk);
            const u32 dv0[4] = {dw0.x, dw0.y, dw0.z, dw0.w};
            const u32 dv1[4] = {dw1.x, dw1.y, dw1.z, dw1.w};
            const u32* X = xs[buf];
            const u32 sd0_a = lat_s2(sds0 & 0xFFu), sd0_b = lat_s2((sds0 >> 8) & 0xFFu);
            const u32 sd1_a = lat_s2(sds1 & 0xFFu), sd1_b = lat_s2((sds1 >> 8) & 0xFFu);
            #pragma unroll
            for (int o = 0; o < 8; o++) {
                const u32 s2_0 = o < 4 ? sd0_a : sd0_b;
                const u32 s2_1 = o < 4 ? sd1_a : sd1_b;
                const u32 dx0 = dv0[o >> 1] >> (16 * (o & 1));
                const u32 dx1 = dv1[o >> 1] >> (16 * (o & 1));
                const u32 a00 = lat_hmul2(lat_h2(dx0 & 0xFFu), s2_0), a01 = lat_hmul2(lat_h2((dx0 >> 8) & 0xFFu), s2_0);
                const u32 a10 = lat_hmul2(lat_h2(dx1 & 0xFFu), s2_1), a11 = lat_hmul2(lat_h2((dx1 >> 8) & 0xFFu), s2_1);
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    if (n >= nt) break;
                    const u32 b0 = X[(n * 8 + q) * LAT_XP + 2 * o], b1 = X[(n * 8 + q) * LAT_XP + 2 * o + 1];
                    lat_mma84(ad0[n], a00, a01, b0, b1);
                    lat_mma84(ad1[n], a10, a11, b0, b1);
                }
            }
            __syncthreads();
        }
        if (writer) {
            const int row0 = blockIdx.y * 64 + warp * 16;
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                if (n >= nt) break;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int t = n * 8 + LAT84_COL(lane, i);
                    if (t < cnt) {
                        y[(u64)rowpick[off + t] * L + row0 + LAT84_ROW(lane, i)] = sd * ad0[n][i];
                        y[(u64)rowpick[off + t] * L + row0 + 8 + LAT84_ROW(lane, i)] = sd * ad1[n][i];
                    }
                }
            }
        }
        return;
    }
    for (int hf = 0; hf < 2; hf++) {
        const int row = blockIdx.y * 64 + warp * 16 + hf * 8 + q;
        float ad[8][8];
        #pragma unroll
        for (int n = 0; n < 8; n++)
            #pragma unroll
            for (int i = 0; i < 8; i++) ad[n][i] = 0.0f;
        load(0, 0);
        __syncthreads();
        for (int kk = 0; kk < nk; kk++) {
            const int buf = kk & 1;
            if (kk + 1 < nk) load(buf ^ 1, (kk + 1) * 32);
            const uint4 dw = *(const uint4*)(dp + (u64)row * half_f + kk * 16);
            const u32 sds = *(const unsigned short*)(dsc + (u64)row * gpr + 2 * kk);
            const u32 dv[4] = {dw.x, dw.y, dw.z, dw.w};
            const u32* X = xs[buf];
            const u32 s2a = lat_s2(sds & 0xFFu), s2b = lat_s2((sds >> 8) & 0xFFu);
            #pragma unroll
            for (int o = 0; o < 8; o++) {
                const u32 s2 = o < 4 ? s2a : s2b;
                const u32 dx = dv[o >> 1] >> (16 * (o & 1));
                const u32 a0 = lat_hmul2(lat_h2(dx & 0xFFu), s2), a1 = lat_hmul2(lat_h2((dx >> 8) & 0xFFu), s2);
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    if (n >= nt) break;
                    const u32 b0 = X[(n * 8 + q) * LAT_XP + 2 * o], b1 = X[(n * 8 + q) * LAT_XP + 2 * o + 1];
                    lat_mma84(ad[n], a0, a1, b0, b1);
                }
            }
            __syncthreads();
        }
        if (writer) {
            const int row0 = blockIdx.y * 64 + warp * 16 + hf * 8;
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                if (n >= nt) break;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int t = n * 8 + LAT84_COL(lane, i);
                    if (t < cnt) y[(u64)rowpick[off + t] * L + row0 + LAT84_ROW(lane, i)] = sd * ad[n][i];
                }
            }
        }
    }
}
#else
// The same two kernels on the m8n8k4 shape (Volta, Turing). A warp takes its sixteen rows as two halves of eight, a pass
// over the columns a half: a lane holds one row's weights for the step (the lanes of one row read the same bytes), the
// rows' inputs come from the same staging as above, and a lane's accumulators keep two rows at four tokens of a group
// (LAT84_ROW, LAT84_COL). The first four lanes of each half of a warp write: all eight rows, all eight tokens.
extern "C" __global__ void __launch_bounds__(128) q4_lat_ggu(const int4* __restrict__ units, const int* __restrict__ rowtok,
                                                             const unsigned short* __restrict__ xl, unsigned short* __restrict__ act,
                                                             int ff, int L)
{ PDL_PRO();
    __shared__ __align__(16) u32 xs[2][64 * LAT_XP];
    const int4 un = units[blockIdx.x];
    const u8* gp = (const u8*)(((u64)(u32)un.y << 32) | (u64)(u32)un.x);
    const int off = un.z, cnt = un.w;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = (lane & 3) | ((lane >> 4) << 2);
    const bool writer = ((lane >> 2) & 3) == 0;
    const u8* upp = gp + lat_pbytes(ff, L);
    const u8* gsc = gp + (u64)ff * L / 2;
    const u8* usc = upp + (u64)ff * L / 2;
    const int gpr = L >> 4, half_l = L >> 1;
    const int nt = (cnt + 7) >> 3;
    const int nk = L >> 5;
    const float sg = lat_glob(gp, ff, L), su = lat_glob(upp, ff, L);
    auto load = [&](int buf, int k0) {
        for (int i = tid; i < 256; i += 128) {
            const int t = i >> 2, part = i & 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < cnt) v = *(const uint4*)(xl + (u64)rowtok[off + t] * L + k0 + part * 8);
            *(uint4*)&xs[buf][t * LAT_XP + part * 4] = v;
        }
    };
    for (int hf = 0; hf < 2; hf++) {
        const int row = blockIdx.y * 64 + warp * 16 + hf * 8 + q;
        float ag[8][8], au[8][8];
        #pragma unroll
        for (int n = 0; n < 8; n++)
            #pragma unroll
            for (int i = 0; i < 8; i++) ag[n][i] = au[n][i] = 0.0f;
        load(0, 0);
        __syncthreads();
        for (int kk = 0; kk < nk; kk++) {
            const int buf = kk & 1;
            if (kk + 1 < nk) load(buf ^ 1, (kk + 1) * 32);
            const uint4 gw = *(const uint4*)(gp + (u64)row * half_l + kk * 16);
            const uint4 uw = *(const uint4*)(upp + (u64)row * half_l + kk * 16);
            const u32 sgs = *(const unsigned short*)(gsc + (u64)row * gpr + 2 * kk);
            const u32 sus = *(const unsigned short*)(usc + (u64)row * gpr + 2 * kk);
            const u32 gv[4] = {gw.x, gw.y, gw.z, gw.w}, uv[4] = {uw.x, uw.y, uw.z, uw.w};
            const u32* X = xs[buf];
            #pragma unroll
            for (int o = 0; o < 8; o++) {
                // columns 4o .. 4o + 3 of the step: code bytes 2o and 2o + 1, the scale of their group of sixteen
                const u32 s2g = lat_s2((sgs >> (8 * (o >> 2))) & 0xFFu), s2u = lat_s2((sus >> (8 * (o >> 2))) & 0xFFu);
                const u32 gx = gv[o >> 1] >> (16 * (o & 1)), ux = uv[o >> 1] >> (16 * (o & 1));
                const u32 g0 = lat_hmul2(lat_h2(gx & 0xFFu), s2g), g1 = lat_hmul2(lat_h2((gx >> 8) & 0xFFu), s2g);
                const u32 u0 = lat_hmul2(lat_h2(ux & 0xFFu), s2u), u1 = lat_hmul2(lat_h2((ux >> 8) & 0xFFu), s2u);
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    if (n >= nt) break;
                    const u32 b0 = X[(n * 8 + q) * LAT_XP + 2 * o], b1 = X[(n * 8 + q) * LAT_XP + 2 * o + 1];
                    lat_mma84(ag[n], g0, g1, b0, b1);
                    lat_mma84(au[n], u0, u1, b0, b1);
                }
            }
            __syncthreads();
        }
        if (writer) {
            const int row0 = blockIdx.y * 64 + warp * 16 + hf * 8;
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                if (n >= nt) break;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int t = n * 8 + LAT84_COL(lane, i);
                    if (t < cnt) act[(u64)(off + t) * ff + row0 + LAT84_ROW(lane, i)] = f2h_sat(silu_f(sg * ag[n][i]) * (su * au[n][i]));
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) q4_lat_gdn(const int4* __restrict__ units, const int* __restrict__ rowpick,
                                                             const unsigned short* __restrict__ act, float* __restrict__ y,
                                                             int ff, int L)
{ PDL_PRO();
    __shared__ __align__(16) u32 xs[2][64 * LAT_XP];
    const int4 un = units[blockIdx.x];
    const u8* dp = (const u8*)(((u64)(u32)un.y << 32) | (u64)(u32)un.x) + 2 * lat_pbytes(ff, L);
    const int off = un.z, cnt = un.w;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = (lane & 3) | ((lane >> 4) << 2);
    const bool writer = ((lane >> 2) & 3) == 0;
    const u8* dsc = dp + (u64)L * ff / 2;
    const int gpr = ff >> 4, half_f = ff >> 1;
    const int nt = (cnt + 7) >> 3;
    const int nk = ff >> 5;
    const float sd = lat_glob(dp, L, ff);
    auto load = [&](int buf, int k0) {
        for (int i = tid; i < 256; i += 128) {
            const int t = i >> 2, part = i & 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < cnt) v = *(const uint4*)(act + (u64)(off + t) * ff + k0 + part * 8);
            *(uint4*)&xs[buf][t * LAT_XP + part * 4] = v;
        }
    };
    for (int hf = 0; hf < 2; hf++) {
        const int row = blockIdx.y * 64 + warp * 16 + hf * 8 + q;
        float ad[8][8];
        #pragma unroll
        for (int n = 0; n < 8; n++)
            #pragma unroll
            for (int i = 0; i < 8; i++) ad[n][i] = 0.0f;
        load(0, 0);
        __syncthreads();
        for (int kk = 0; kk < nk; kk++) {
            const int buf = kk & 1;
            if (kk + 1 < nk) load(buf ^ 1, (kk + 1) * 32);
            const uint4 dw = *(const uint4*)(dp + (u64)row * half_f + kk * 16);
            const u32 sds = *(const unsigned short*)(dsc + (u64)row * gpr + 2 * kk);
            const u32 dv[4] = {dw.x, dw.y, dw.z, dw.w};
            const u32* X = xs[buf];
            #pragma unroll
            for (int o = 0; o < 8; o++) {
                const u32 s2 = lat_s2((sds >> (8 * (o >> 2))) & 0xFFu);
                const u32 dx = dv[o >> 1] >> (16 * (o & 1));
                const u32 a0 = lat_hmul2(lat_h2(dx & 0xFFu), s2), a1 = lat_hmul2(lat_h2((dx >> 8) & 0xFFu), s2);
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    if (n >= nt) break;
                    const u32 b0 = X[(n * 8 + q) * LAT_XP + 2 * o], b1 = X[(n * 8 + q) * LAT_XP + 2 * o + 1];
                    lat_mma84(ad[n], a0, a1, b0, b1);
                }
            }
            __syncthreads();
        }
        if (writer) {
            const int row0 = blockIdx.y * 64 + warp * 16 + hf * 8;
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                if (n >= nt) break;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int t = n * 8 + LAT84_COL(lane, i);
                    if (t < cnt) y[(u64)rowpick[off + t] * L + row0 + LAT84_ROW(lane, i)] = sd * ad[n][i];
                }
            }
        }
    }
}
#endif
#endif

// ---------------------------------------------------------------- a prompt chunk's experts, grouped
//
// A chunk's routed experts and its shared one as grouped GEMMs straight from the raw slots (the arena's, the shared
// expert's buffer, or a zero-copy descriptor), f16 tensor cores of the m16n8k16 shape (sm_80 and later): no dense
// copy of the weights. A unit is one expert's slot and up to 64 of its rows {slot lo, slot hi, first row, rows};
// `q4_xg_gu2` / `q4_xg_gu4` take gate and up (q2tp / q4tp) with the SwiGLU into f16 activations by unit row,
// `q4_xg_dn` the q4tp down into f32 rows by place, `q4_exp_sum` the weighted sums.
//
// A block takes 128 weight rows, a warp two tiles of 16 (the same 16 rows of gate and of up, or two consecutive tiles
// of down), against the unit's rows. Their inputs come 32 columns (one ladder group) at a time through a three-stage
// cp.async pipeline (rows padded to 40 halves: ldmatrix without bank conflicts), the weights and code bytes a group
// ahead in registers. A group's codes enter the mma as their exact f16 values (q4tp n - 8, q2tp 2c - 3) in two k16
// steps into a fresh sum, which the row's ladder rung then scales in f32: the codec's arithmetic, no scale rounded to
// f16 and no small rung lost to f16 underflow. The rungs are the host's ladders (`q4_ladder`, `q2_ladder`).
#if __CUDA_ARCH__ >= 800
#define XG_ST 3
#define XG_ROW 40
#define XG_LP 33
__device__ __forceinline__ void xg_cp16(void* dst, const void* src, bool full) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    const int nb = full ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(nb));
}
__device__ __forceinline__ void xg_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void xg_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
// h + c on both f16 halves (one fma by 1.0)
__device__ __forceinline__ u32 xg_hadd(u32 h, u32 c) {
    u32 r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(h), "r"(0x3C003C00u), "r"(c));
    return r;
}
// Byte `tig` of a q4tp word (its columns 2 tig, 2 tig + 1) as f16 n - 8, low column first: 1024 + n is 0x6400 | n.
__device__ __forceinline__ u32 xg_q4(u32 w, int tig) {
    const u32 b = w >> (8 * tig);
    return xg_hadd((b & 0xFu) | ((b & 0xF0u) << 12) | 0x64006400u, 0xE408E408u);
}
// The two 2-bit codes at bit `sh` of a q2tp word (column k of its sixteen at bits 2k) as f16 2c - 3, low column
// first: 1024 + 2c is 0x6400 | 2c (the ladder carries the factor 1/2).
__device__ __forceinline__ u32 xg_q2(u32 w, int sh) {
    const u32 b = w >> sh;
    return xg_hadd(((b & 3u) << 1) | ((b & 0xCu) << 15) | 0x64006400u, 0xE403E403u);
}
// Group g of a row's weights (`row`: the row's first byte): q2tp 8 bytes (in .x, .y), q4tp 16.
template <int GB>
__device__ __forceinline__ uint4 xg_ld(const u8* row, int g) {
    if (GB == 2) {
        const uint2 v = *(const uint2*)(row + (u64)g * 8);
        return make_uint4(v.x, v.y, 0u, 0u);
    }
    return *(const uint4*)(row + (u64)g * 16);
}
// The code bytes of group g of a row (`c`: its codes, `stride` bytes): the code is (bytes >> (5 g % 8)) & 31.
__device__ __forceinline__ u32 xg_cb(const u8* c, int g, int stride) {
    const int cb = (g * 5) >> 3;
    return (u32)c[cb] | (cb + 1 < stride ? (u32)c[cb + 1] << 8 : 0u);
}
// The A fragment of k16 half h of a group: rows gid (wa) and gid + 8 (wb), columns 2 tig, 2 tig + 1 and the same 8 on.
template <int GB>
__device__ __forceinline__ void xg_afrag(uint4 wa, uint4 wb, int h, int tig, u32* a) {
    if (GB == 2) {
        const u32 xa = h ? wa.y : wa.x, xb = h ? wb.y : wb.x;
        a[0] = xg_q2(xa, 4 * tig);
        a[1] = xg_q2(xb, 4 * tig);
        a[2] = xg_q2(xa, 16 + 4 * tig);
        a[3] = xg_q2(xb, 16 + 4 * tig);
    } else {
        a[0] = xg_q4(h ? wa.z : wa.x, tig);
        a[1] = xg_q4(h ? wb.z : wb.x, tig);
        a[2] = xg_q4(h ? wa.w : wa.y, tig);
        a[3] = xg_q4(h ? wb.w : wb.y, tig);
    }
}

// A block's products: tile b of warp w is rows r0 + w * WR + b * TB .. + 15 of matrix m0 (b = 0) or m1 (b = 1), each
// [rows][K] in the file form; the unit's `cnt` input rows are K halves each, row i at ridx[off + i] of x (or off + i
// without ridx). acc [tile][n tile of 8 rows][the mma's four] in f32.
template <int GB>
__device__ __forceinline__ void xg_run(float (&acc)[2][8][4], const u8* m0, const u8* m1, int r0, int WR, int TB, int rows,
                                       int K, const u16* __restrict__ x, const int* __restrict__ ridx, int off, int cnt,
                                       u16 (*xs)[64][XG_ROW], float* lad)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int gpr = K >> 5, stride = (gpr * 5 + 7) >> 3, wb = GB == 2 ? 8 : 16;
    const u64 params_off = (u64)rows * gpr * wb, codes_off = params_off + (u64)rows * 4;
    // the ladders of the block's 128 rows, a thread each: tile tid / 64, warp tid / 16 % 4, row tid % 16
    {
        const int b = tid >> 6, r = r0 + ((tid >> 4) & 3) * WR + b * TB + (tid & 15);
        const u16* pp = (const u16*)((b ? m1 : m0) + params_off + (u64)r * 4);
        float s = exp2f(h2f(pp[0]));
        const float ratio = exp2f(h2f(pp[1]));
        float* l = lad + tid * XG_LP;
        if (GB == 2) {
            // rung 0 is zero, rung c the q4tp rung c - 1; halved for the codes' 2c - 3 (exact)
            s *= 0.5f;
            l[0] = 0.0f;
            l[1] = s;
            for (int c = 2; c < 32; c++) { s *= ratio; l[c] = s; }
        } else {
            l[0] = s;
            for (int c = 1; c < 32; c++) { s *= ratio; l[c] = s; }
        }
    }
    // the staging: 64 rows x 4 chunks of 16 bytes a stage, two chunks a thread; a row past the unit's copies no
    // bytes (zeros) from row 0's address
    const u16* src[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = tid + 128 * i, row = c >> 2, ch = c & 3, j = row < cnt ? row : 0;
        src[i] = x + (u64)(ridx ? ridx[off + j] : off + j) * K + ch * 8;
    }
    auto stage = [&](int g, int buf) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int c = tid + 128 * i, row = c >> 2, ch = c & 3;
            xg_cp16(&xs[buf][row][ch * 8], src[i] + g * 32, row < cnt);
        }
    };
#pragma unroll
    for (int s = 0; s < XG_ST - 1; s++) {
        if (s < gpr) stage(s, s);
        xg_commit();
    }
    // this warp's rows (tile b: gid, gid + 8): weights, codes, ladders; group 0's weights and code bytes
    const u8* wr[2][2];
    const u8* cr[2][2];
    const float* lr[2][2];
    uint4 wn[2][2];
    u32 cn[2][2];
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const u8* m = b ? m1 : m0;
            const int r = r0 + warp * WR + b * TB + gid + 8 * e;
            wr[b][e] = m + (u64)r * gpr * wb;
            cr[b][e] = m + codes_off + (u64)r * stride;
            lr[b][e] = lad + (b * 64 + warp * 16 + gid + 8 * e) * XG_LP;
            wn[b][e] = xg_ld<GB>(wr[b][e], 0);
            cn[b][e] = xg_cb(cr[b][e], 0, stride);
        }
    const int ntl = min(8, (cnt + 7) >> 3);
    for (int g = 0; g < gpr; g++) {
        if (g + XG_ST - 1 < gpr) stage(g + XG_ST - 1, (g + XG_ST - 1) % XG_ST);
        xg_commit();
        xg_wait<XG_ST - 1>();
        __syncthreads();
        // this group's A fragments and rungs, then the next group's loads (the last group's again at the end)
        u32 A[2][8];
        float sc[2][2];
        const int sh = (g * 5) & 7;
#pragma unroll
        for (int b = 0; b < 2; b++) {
            xg_afrag<GB>(wn[b][0], wn[b][1], 0, tig, A[b]);
            xg_afrag<GB>(wn[b][0], wn[b][1], 1, tig, A[b] + 4);
#pragma unroll
            for (int e = 0; e < 2; e++) sc[b][e] = lr[b][e][(cn[b][e] >> sh) & 31u];
        }
        const int gn = min(g + 1, gpr - 1);
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                wn[b][e] = xg_ld<GB>(wr[b][e], gn);
                cn[b][e] = xg_cb(cr[b][e], gn, stride);
            }
        const int buf = g % XG_ST;
#pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t >= ntl) break;
            // the n tile's four B registers in one ldmatrix: lane i names row i % 8 of the 8 x 8 block at column (i / 8) 8
            u32 b0, b1, b2, b3;
            const unsigned ad = (unsigned)__cvta_generic_to_shared(&xs[buf][t * 8 + (lane & 7)][(lane >> 3) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(ad));
#pragma unroll
            for (int b = 0; b < 2; b++) {
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                lat_mma(c, A[b][0], A[b][1], A[b][2], A[b][3], b0, b1);
                lat_mma(c, A[b][4], A[b][5], A[b][6], A[b][7], b2, b3);
                acc[b][t][0] = fmaf(sc[b][0], c[0], acc[b][t][0]);
                acc[b][t][1] = fmaf(sc[b][0], c[1], acc[b][t][1]);
                acc[b][t][2] = fmaf(sc[b][1], c[2], acc[b][t][2]);
                acc[b][t][3] = fmaf(sc[b][1], c[3], acc[b][t][3]);
            }
        }
        __syncthreads();
    }
    xg_wait<0>();
}

// Gate and up of every unit's rows: act [off + i][inter] (f16) = silu(G x) * (U x) * inv, x the row's input
// x [rowtok[off + i]] (f16, hid wide). Grid (units, inter / 64), 128 threads.
template <int GB>
__device__ __forceinline__ void xg_gu(const int4* __restrict__ units, const int* __restrict__ rowtok, const u16* __restrict__ x,
                                      u16* __restrict__ act, int inter, int hid, float inv, u16 (*xs)[64][XG_ROW], float* lad)
{
    const int4 un = units[blockIdx.x];
    const u64 slot = ((u64)(u32)un.y << 32) | (u64)(u32)un.x;
    const int off = un.z, cnt = un.w;
    if (!slot || cnt <= 0) return;
    const int gpr = hid >> 5;
    const u64 sgu = (u64)inter * gpr * (GB == 2 ? 8 : 16) + (u64)inter * 4 + (u64)inter * ((gpr * 5 + 7) / 8);
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    (void)pd;
    float acc[2][8][4];
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int t = 0; t < 8; t++) acc[b][t][0] = acc[b][t][1] = acc[b][t][2] = acc[b][t][3] = 0.0f;
    const int r0 = blockIdx.y * 64;
    xg_run<GB>(acc, (const u8*)pg, (const u8*)pu, r0, 16, 0, inter, hid, x, rowtok, off, cnt, xs, lad);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int ntl = min(8, (cnt + 7) >> 3);
#pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t >= ntl) break;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int j = t * 8 + 2 * tig + (i & 1), row = r0 + warp * 16 + gid + (i >> 1) * 8;
            if (j < cnt) act[(u64)(off + j) * inter + row] = f2h_sat(silu_f(acc[0][t][i]) * acc[1][t][i] * inv);
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) q4_xg_gu2(const int4* __restrict__ units, const int* __restrict__ rowtok,
                                                            const u16* __restrict__ x, u16* __restrict__ act, int inter, int hid,
                                                            float inv)
{ PDL_PRO();
    __shared__ __align__(16) u16 xs[XG_ST][64][XG_ROW];
    __shared__ float lad[128 * XG_LP];
    xg_gu<2>(units, rowtok, x, act, inter, hid, inv, xs, lad);
}
extern "C" __global__ void __launch_bounds__(128) q4_xg_gu4(const int4* __restrict__ units, const int* __restrict__ rowtok,
                                                            const u16* __restrict__ x, u16* __restrict__ act, int inter, int hid,
                                                            float inv)
{ PDL_PRO();
    __shared__ __align__(16) u16 xs[XG_ST][64][XG_ROW];
    __shared__ float lad[128 * XG_LP];
    xg_gu<4>(units, rowtok, x, act, inter, hid, inv, xs, lad);
}

// Down of every unit's rows: y [rowpick[off + i]][hid] (f32) = alpha * (D act [off + i]). gbits: the gate/up codec,
// for the down matrix's place in the slot. Grid (units, hid / 128), 128 threads.
extern "C" __global__ void __launch_bounds__(128) q4_xg_dn(const int4* __restrict__ units, const int* __restrict__ rowpick,
                                                           const u16* __restrict__ act, float* __restrict__ y, int inter, int hid,
                                                           int gbits, float alpha)
{ PDL_PRO();
    __shared__ __align__(16) u16 xs[XG_ST][64][XG_ROW];
    __shared__ float lad[128 * XG_LP];
    // Visit all the output tiles of a unit while its input rows are still hot.
    unsigned unit = blockIdx.x, tile = blockIdx.y;
#if __CUDA_ARCH__ == 860
    if (gbits == 4 && gridDim.y == 16 && gridDim.x >= 256) {
        const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x;
        unit = linear / 16;
        tile = linear % 16;
    }
#endif
    const int4 un = units[unit];
    const u64 slot = ((u64)(u32)un.y << 32) | (u64)(u32)un.x;
    const int off = un.z, cnt = un.w;
    if (!slot || cnt <= 0) return;
    const int gpr = hid >> 5;
    const u64 sgu = (u64)inter * gpr * (gbits == 2 ? 8 : 16) + (u64)inter * 4 + (u64)inter * ((gpr * 5 + 7) / 8);
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    (void)pg;
    (void)pu;
    float acc[2][8][4];
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int t = 0; t < 8; t++) acc[b][t][0] = acc[b][t][1] = acc[b][t][2] = acc[b][t][3] = 0.0f;
    const int r0 = tile * 128;
    xg_run<4>(acc, (const u8*)pd, (const u8*)pd, r0, 32, 16, hid, inter, act, nullptr, off, cnt, xs, lad);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int ntl = min(8, (cnt + 7) >> 3);
#pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t >= ntl) break;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int j = t * 8 + 2 * tig + e;
            if (j >= cnt) continue;
            float* yr = y + (u64)rowpick[off + j] * hid + r0 + warp * 32 + gid;
#pragma unroll
            for (int b = 0; b < 2; b++) {
                yr[b * 16] = alpha * acc[b][t][e];
                yr[b * 16 + 8] = alpha * acc[b][t][2 + e];
            }
        }
    }
}
// Raw q8_2f: a row's signed bytes, a scale a row and one a column (f16). The bytes enter the mma as code * column scale, rounded
// once to f16 (the encoder keeps every scale among f16's normal numbers, so nothing is lost to underflow), and the row's scale
// multiplies the finished f32 sum: one rounding, as in the dense copy of `q4_expand_exp_q8`, without its copy.
// The codes of two neighbouring columns (`two`, low byte first) times their scales (`col`): 1024 + n is 0x6400 | n.
__device__ __forceinline__ u32 xg_q8(u32 two, u32 col) {
    const u32 b = two ^ 0x8080u;
    const u32 h = xg_hadd((b & 0xFFu) | ((b & 0xFF00u) << 8) | 0x64006400u, 0xE480E480u);
    u32 r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(h), "r"(col), "r"(0x80008000u));
    return r;
}
// `xg_run` for q8_2f matrices of [rows][K] bytes, then `rows` and K scales; 32 columns a group, no ladders.
__device__ __forceinline__ void xg_run8(float (&acc)[2][8][4], const u8* m0, const u8* m1, int r0, int WR, int TB, int rows,
                                        int K, const u16* __restrict__ x, const int* __restrict__ ridx, int off, int cnt,
                                        u16 (*xs)[64][XG_ROW])
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int gpr = K >> 5;
    const u16* src[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = tid + 128 * i, row = c >> 2, ch = c & 3, j = row < cnt ? row : 0;
        src[i] = x + (u64)(ridx ? ridx[off + j] : off + j) * K + ch * 8;
    }
    auto stage = [&](int g, int buf) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int c = tid + 128 * i, row = c >> 2, ch = c & 3;
            xg_cp16(&xs[buf][row][ch * 8], src[i] + g * 32, row < cnt);
        }
    };
#pragma unroll
    for (int s = 0; s < XG_ST - 1; s++) {
        if (s < gpr) stage(s, s);
        xg_commit();
    }
    // this warp's rows (tile b: gid, gid + 8) and the lane's column scales, a group ahead in registers
    const u8* wr[2][2];
    const u16* cs[2];
    uint4 wn[2][2][2];
    u32 cn[2][4];
    float rs[2][2];
    auto fetch = [&](int g) {
#pragma unroll
        for (int b = 0; b < 2; b++) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const uint4* w = (const uint4*)(wr[b][e] + (u64)g * 32);
                wn[b][e][0] = w[0];
                wn[b][e][1] = w[1];
            }
#pragma unroll
            for (int j = 0; j < 4; j++) cn[b][j] = *(const u32*)(cs[b] + g * 32 + 8 * j + 2 * tig);
        }
    };
#pragma unroll
    for (int b = 0; b < 2; b++) {
        const u8* m = b ? m1 : m0;
        const u16* sr = (const u16*)(m + (u64)rows * K);
        cs[b] = sr + rows;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int r = r0 + warp * WR + b * TB + gid + 8 * e;
            wr[b][e] = m + (u64)r * K;
            rs[b][e] = h2f(sr[r]);
        }
    }
    fetch(0);
    const int ntl = min(8, (cnt + 7) >> 3);
    for (int g = 0; g < gpr; g++) {
        if (g + XG_ST - 1 < gpr) stage(g + XG_ST - 1, (g + XG_ST - 1) % XG_ST);
        xg_commit();
        xg_wait<XG_ST - 1>();
        __syncthreads();
        // A[b][4 h + ..]: k16 half h, rows gid and gid + 8 at columns 2 tig, then both at 8 + 2 tig
        u32 A[2][8];
        const int sh = 16 * (tig & 1);
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const uint4 w = wn[b][e][h];
                    A[b][4 * h + e] = xg_q8((tig & 2 ? w.y : w.x) >> sh, cn[b][2 * h]);
                    A[b][4 * h + 2 + e] = xg_q8((tig & 2 ? w.w : w.z) >> sh, cn[b][2 * h + 1]);
                }
        fetch(min(g + 1, gpr - 1));
        const int buf = g % XG_ST;
#pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t >= ntl) break;
            u32 b0, b1, b2, b3;
            const unsigned ad = (unsigned)__cvta_generic_to_shared(&xs[buf][t * 8 + (lane & 7)][(lane >> 3) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(ad));
#pragma unroll
            for (int b = 0; b < 2; b++) {
                lat_mma(acc[b][t], A[b][0], A[b][1], A[b][2], A[b][3], b0, b1);
                lat_mma(acc[b][t], A[b][4], A[b][5], A[b][6], A[b][7], b2, b3);
            }
        }
        __syncthreads();
    }
    xg_wait<0>();
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int t = 0; t < 8; t++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[b][t][i] *= rs[b][i >> 1];
}
__device__ __forceinline__ u64 xg_sgu8(int inter, int hid) { return ((u64)inter * hid + 2 * inter + 2 * hid + 15) & ~15ull; }
extern "C" __global__ void __launch_bounds__(128) q4_xg_gu8(const int4* __restrict__ units, const int* __restrict__ rowtok,
                                                            const u16* __restrict__ x, u16* __restrict__ act, int inter, int hid,
                                                            float inv)
{ PDL_PRO();
    __shared__ __align__(16) u16 xs[XG_ST][64][XG_ROW];
    const int4 un = units[blockIdx.x];
    const u64 slot = ((u64)(u32)un.y << 32) | (u64)(u32)un.x;
    const int off = un.z, cnt = un.w;
    if (!slot || cnt <= 0) return;
    u64 pg, pu, pd;
    unit_parts(slot, xg_sgu8(inter, hid), pg, pu, pd);
    (void)pd;
    float acc[2][8][4];
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int t = 0; t < 8; t++) acc[b][t][0] = acc[b][t][1] = acc[b][t][2] = acc[b][t][3] = 0.0f;
    const int r0 = blockIdx.y * 64;
    xg_run8(acc, (const u8*)pg, (const u8*)pu, r0, 16, 0, inter, hid, x, rowtok, off, cnt, xs);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int ntl = min(8, (cnt + 7) >> 3);
#pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t >= ntl) break;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int j = t * 8 + 2 * tig + (i & 1), row = r0 + warp * 16 + gid + (i >> 1) * 8;
            if (j < cnt) act[(u64)(off + j) * inter + row] = f2h_sat(silu_f(acc[0][t][i]) * acc[1][t][i] * inv);
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) q4_xg_dn8(const int4* __restrict__ units, const int* __restrict__ rowpick,
                                                            const u16* __restrict__ act, float* __restrict__ y, int inter, int hid,
                                                            int gbits, float alpha)
{ PDL_PRO();
    __shared__ __align__(16) u16 xs[XG_ST][64][XG_ROW];
    (void)gbits;
    const int4 un = units[blockIdx.x];
    const u64 slot = ((u64)(u32)un.y << 32) | (u64)(u32)un.x;
    const int off = un.z, cnt = un.w;
    if (!slot || cnt <= 0) return;
    u64 pg, pu, pd;
    unit_parts(slot, xg_sgu8(inter, hid), pg, pu, pd);
    (void)pg;
    (void)pu;
    float acc[2][8][4];
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int t = 0; t < 8; t++) acc[b][t][0] = acc[b][t][1] = acc[b][t][2] = acc[b][t][3] = 0.0f;
    const int r0 = blockIdx.y * 128;
    xg_run8(acc, (const u8*)pd, (const u8*)pd, r0, 32, 16, hid, inter, act, nullptr, off, cnt, xs);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int ntl = min(8, (cnt + 7) >> 3);
#pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t >= ntl) break;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int j = t * 8 + 2 * tig + e;
            if (j >= cnt) continue;
            float* yr = y + (u64)rowpick[off + j] * hid + r0 + warp * 32 + gid;
#pragma unroll
            for (int b = 0; b < 2; b++) {
                yr[b * 16] = alpha * acc[b][t][e];
                yr[b * 16 + 8] = alpha * acc[b][t][2 + e];
            }
        }
    }
}
#else
// the grouped prompt experts need the m16n8k16 shape: empty before sm_80 (the host keeps the batched GEMMs there)
extern "C" __global__ void q4_xg_gu8() {}
extern "C" __global__ void q4_xg_dn8() {}
extern "C" __global__ void q4_xg_gu2() {}
extern "C" __global__ void q4_xg_gu4() {}
extern "C" __global__ void q4_xg_dn() {}
#endif

// ---------------------------------------------------------------- a round's picks by expert
//
// A verify round's picks grouped by expert (`q4_lat_units`, one block, a thread a pick): unit u = units[10 u ..]
// {expert, picks, pick 0..7} in order of the expert's first pick, their count at nunits[0]. The unit kernels
// then read each picked expert once for all its rows (a round of four rows picks some experts twice or more).
extern "C" __global__ void q4_lat_units(const int* __restrict__ picks, int routes, int* __restrict__ units,
                                        u32* __restrict__ nunits)
{ PDL_PRO();
    __shared__ int sp[256], lead[256], uid[256];
    const int i = threadIdx.x;
    const int e = i < routes ? picks[i] : -1;
    sp[i] = e;
    __syncthreads();
    int ld = -1, k = 0;
    if (e >= 0) {
        ld = i;
        for (int j = 0; j < i; j++)
            if (sp[j] == e) {
                if (ld == i) ld = j;
                k++;
            }
    }
    lead[i] = ld;
    __syncthreads();
    if (ld == i) {
        int u = 0;
        for (int j = 0; j < i; j++) u += lead[j] == j;
        uid[i] = u;
    }
    __syncthreads();
    if (ld >= 0) {
        const int u = uid[ld];
        if (ld == i) {
            int c = 1;
            for (int j = i + 1; j < routes; j++) c += sp[j] == e;
            units[u * 10] = e;
            units[u * 10 + 1] = min(c, 8);
        }
        if (k < 8) units[u * 10 + 2 + k] = i;
    }
    if (i == 0) {
        int nu = 0;
        for (int j = 0; j < routes; j++) nu += lead[j] == j;
        nunits[0] = (u32)nu;
    }
}

#ifndef LAT_U_RPW
#define LAT_U_RPW 2
#endif
#define LAT_U_CS 36
#if Q4_V100
// Gate and up of a unit's rows: act [pick][ff] = silu(sg * (G x)) * (su * (U x)). Grid (ff / (8 LAT_U_RPW),
// routes), 256 threads; blocks past the round's units return, as do units of an expert outside the bank (the
// host's). The unit's latent rows are staged side by side (LAT_U_CS floats a 32-column chunk), each weight row
// decoded once for all of them.
// Gate and up of a unit's rows (16 threads/row, 16 rows/block): act [pick][ff] = silu(sg * (G x)) * (su * (U x)).
// Grid (ceil(ff / 16), routes), 256 threads; for (L & 255) == 0 && cnt <= 4, decodes weights once per unit into
// up to 4 swizzled latent rows in exact f32 smem (0 bank conflicts).
extern "C" __global__ void __launch_bounds__(256) q4_lat_gu3(const int* __restrict__ units, const u32* __restrict__ nunits,
                                                              const int* __restrict__ labels, const u64* __restrict__ tbl,
                                                              const float* __restrict__ xl, float* __restrict__ act,
                                                              int ff, int L, int G, int topk)
{ PDL_PRO();
    extern __shared__ __align__(16) float ux[];
    if (blockIdx.y >= nunits[0]) return;
    const int* un = units + blockIdx.y * 10;
    const int e = un[0], cnt = un[1];
    const u8* gp = (const u8*)tbl[e];
    if (!gp) return;
    const u8* up = gp + lat_pbytes(ff, L);
    const u8* gsc = gp + (u64)ff * L / 2;
    const u8* usc = up + (u64)ff * L / 2;
    const int gpr = L >> 4, grp = labels[e];
    const float sg = lat_glob(gp, ff, L), su = lat_glob(up, ff, L);
    const int tid = threadIdx.x;
    if ((L & 255) == 0 && cnt >= 1 && cnt <= 4) {
        const int hr = tid >> 4, l16 = tid & 15;
        const int row = blockIdx.x * 16 + hr;
        const bool ok = row < ff;
        const int ni = L >> 8, l4 = L >> 2;
        if (cnt == 1) {
            const float* x = xl + ((u64)(un[2] / topk) * G + grp) * L;
            uint2 wg_next = make_uint2(0u, 0u), wu_next = make_uint2(0u, 0u);
            u32 sg_next = 0u, su_next = 0u;
            if (ok) {
                const u64 o = (u64)row * gpr + l16;
                wg_next = ((const uint2*)gp)[o];
                wu_next = ((const uint2*)up)[o];
                sg_next = gsc[o];
                su_next = usc[o];
            }
            for (int m4 = tid; m4 < l4; m4 += 256) {
                const float4 v = ((const float4*)x)[m4];
                const int k = m4 >> 2, it = k >> 4, kl = k & 15, q = (m4 & 3) * 4;
                float* p = ux + it * 256 + q * 16 + kl;
                p[0] = v.x; p[16] = v.y; p[32] = v.z; p[48] = v.w;
            }
            __syncthreads();
            float ag = 0.0f, au = 0.0f;
            for (int it = 0; it < ni; it++) {
                const uint2 wg_cur = wg_next, wu_cur = wu_next;
                const u32 sg_cur = sg_next, su_cur = su_next;
                if (ok && it + 1 < ni) {
                    const u64 o = (u64)row * gpr + (it + 1) * 16 + l16;
                    wg_next = ((const uint2*)gp)[o];
                    wu_next = ((const uint2*)up)[o];
                    sg_next = gsc[o];
                    su_next = usc[o];
                }
                const float* p = ux + it * 256 + l16;
                ag += lat_dot16_str(wg_cur, sg_cur, p, 16);
                au += lat_dot16_str(wu_cur, su_cur, p, 16);
            }
            ag += __shfl_xor_sync(0xffffffffu, ag, 8);
            ag += __shfl_xor_sync(0xffffffffu, ag, 4);
            ag += __shfl_xor_sync(0xffffffffu, ag, 2);
            ag += __shfl_xor_sync(0xffffffffu, ag, 1);
            au += __shfl_xor_sync(0xffffffffu, au, 8);
            au += __shfl_xor_sync(0xffffffffu, au, 4);
            au += __shfl_xor_sync(0xffffffffu, au, 2);
            au += __shfl_xor_sync(0xffffffffu, au, 1);
            if (l16 == 0 && ok) act[(u64)un[2] * ff + row] = silu_f(sg * ag) * (su * au);
            return;
        }
        for (int j = 0; j < cnt; j++) {
            const float* x = xl + ((u64)(un[2 + j] / topk) * G + grp) * L;
            float* dst = ux + j * L;
            for (int m4 = tid; m4 < l4; m4 += 256) {
                const float4 v = ((const float4*)x)[m4];
                const int k = m4 >> 2, it = k >> 4, kl = k & 15, q = (m4 & 3) * 4;
                float* p = dst + it * 256 + q * 16 + kl;
                p[0] = v.x; p[16] = v.y; p[32] = v.z; p[48] = v.w;
            }
        }
        __syncthreads();
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ok) {
            for (int it = 0; it < ni; it++) {
                const u64 o = (u64)row * gpr + it * 16 + l16;
                const uint2 wg = ((const uint2*)gp)[o], wu = ((const uint2*)up)[o];
                const float sgi = lat_ue4m3(gsc[o]), sui = lat_ue4m3(usc[o]);
                const u32 wgs[2] = {wg.x, wg.y}, wus[2] = {wu.x, wu.y};
                float gsum[4] = {0.0f, 0.0f, 0.0f, 0.0f}, usum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    #pragma unroll
                    for (int b = 0; b < 4; b++) {
                        const u32 gh = lat_h2((wgs[k] >> (8 * b)) & 0xFFu);
                        const u32 uh = lat_h2((wus[k] >> (8 * b)) & 0xFFu);
                        const float g0 = h2f((u16)gh), g1 = h2f((u16)(gh >> 16));
                        const float u0 = h2f((u16)uh), u1 = h2f((u16)(uh >> 16));
                        const int xo = it * 256 + (8 * k + 2 * b) * 16 + l16;
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            if (j >= cnt) break;
                            const float x0 = ux[j * L + xo], x1 = ux[j * L + xo + 16];
                            gsum[j] = fmaf(g0, x0, fmaf(g1, x1, gsum[j]));
                            usum[j] = fmaf(u0, x0, fmaf(u1, x1, usum[j]));
                        }
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j >= cnt) break;
                    ag[j] += gsum[j] * sgi;
                    au[j] += usum[j] * sui;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= cnt) break;
            float g = ag[j], u = au[j];
            g += __shfl_xor_sync(0xffffffffu, g, 8);
            g += __shfl_xor_sync(0xffffffffu, g, 4);
            g += __shfl_xor_sync(0xffffffffu, g, 2);
            g += __shfl_xor_sync(0xffffffffu, g, 1);
            u += __shfl_xor_sync(0xffffffffu, u, 8);
            u += __shfl_xor_sync(0xffffffffu, u, 4);
            u += __shfl_xor_sync(0xffffffffu, u, 2);
            u += __shfl_xor_sync(0xffffffffu, u, 1);
            if (l16 == 0 && ok) act[(u64)un[2 + j] * ff + row] = silu_f(sg * g) * (su * u);
        }
        return;
    }
    const int warp = tid >> 5, lane = tid & 31, r0 = blockIdx.x * 16 + warp * 2;
    for (int i = tid; i < cnt * L; i += blockDim.x) {
        const int j = i / L, c = i - j * L;
        ux[j * L + c] = xl[((u64)(un[2 + j] / topk) * G + grp) * L + c];
    }
    __syncthreads();
    for (int a = 0; a < 2; a++) {
        const int row = r0 + a;
        float ag[8], au[8];
        for (int j = 0; j < cnt; j++) ag[j] = au[j] = 0.0f;
        if (row < ff) {
            for (int k = lane; k < gpr; k += 32) {
                const u64 o = (u64)row * gpr + k;
                const u32 wg0 = *(const u32*)(gp + o * 8), wg1 = *(const u32*)(gp + o * 8 + 4);
                const u32 wu0 = *(const u32*)(up + o * 8), wu1 = *(const u32*)(up + o * 8 + 4);
                for (int j = 0; j < cnt; j++) {
                    ag[j] += lat_dot16_str(make_uint2(wg0, wg1), gsc[o], ux + j * L + k * 16, 1);
                    au[j] += lat_dot16_str(make_uint2(wu0, wu1), usc[o], ux + j * L + k * 16, 1);
                }
            }
        }
        for (int j = 0; j < cnt; j++) {
            float g = ag[j], u = au[j];
            for (int o = 16; o > 0; o >>= 1) {
                g += __shfl_xor_sync(0xffffffffu, g, o);
                u += __shfl_xor_sync(0xffffffffu, u, o);
            }
            if (lane == 0 && row < ff) act[(u64)un[2 + j] * ff + row] = silu_f(sg * g) * (su * u);
        }
    }
}

// Down of a unit's rows (16 threads/row, 16 rows/block): y [pick][L] = sd * (D act[pick]).
// Grid (ceil(L / 16), routes), 256 threads.
extern "C" __global__ void __launch_bounds__(256) q4_lat_dn3(const int* __restrict__ units, const u32* __restrict__ nunits,
                                                              const u64* __restrict__ tbl, const float* __restrict__ act,
                                                              float* __restrict__ y, int ff, int L)
{ PDL_PRO();
    extern __shared__ __align__(16) float ua[];
    if (blockIdx.y >= nunits[0]) return;
    const int* un = units + blockIdx.y * 10;
    const int e = un[0], cnt = un[1];
    if (!tbl[e]) return;
    const u8* dp = (const u8*)tbl[e] + 2 * lat_pbytes(ff, L);
    const u8* dsc = dp + (u64)L * ff / 2;
    const int gpr = ff >> 4;
    const float sd = lat_glob(dp, L, ff);
    const int tid = threadIdx.x;
    if ((ff & 127) == 0 && ff <= 1024 && cnt >= 1 && cnt <= 4) {
        const int hr = tid >> 4, l16 = tid & 15;
        const int row = blockIdx.x * 16 + hr;
        const bool ok = row < L;
        const int ni = ff >> 7, f4 = ff >> 2;
        u32 dw[8];
        u8 ds[8];
        if (ok) {
            const u32* drow = (const u32*)dp + (u64)row * (ff >> 3);
            const u8* srow = dsc + (u64)row * gpr;
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                if (it >= ni) break;
                const int wi = it * 16 + l16;
                dw[it] = drow[wi];
                ds[it] = srow[wi >> 1];
            }
        }
        if (cnt == 1) {
            const float* src = act + (u64)un[2] * ff;
            for (int m4 = tid; m4 < f4; m4 += 256) {
                const float4 v = ((const float4*)src)[m4];
                const int wi = m4 >> 1, hq = m4 & 1, it = wi >> 4, kl = wi & 15;
                float* p = ua + it * 128 + hq * 64 + kl;
                p[0] = v.x; p[16] = v.y; p[32] = v.z; p[48] = v.w;
            }
            __syncthreads();
            float a = 0.0f;
            if (ok) {
                #pragma unroll
                for (int it = 0; it < 8; it++) {
                    if (it >= ni) break;
                    const u32 w = dw[it];
                    const float* p = ua + it * 128 + l16;
                    float s = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const u32 h2 = lat_h2((w >> (8 * k)) & 0xFFu);
                        s = fmaf(h2f((u16)h2), p[(2 * k) * 16], fmaf(h2f((u16)(h2 >> 16)), p[(2 * k + 1) * 16], s));
                    }
                    a += s * lat_ue4m3(ds[it]);
                }
            }
            a += __shfl_xor_sync(0xffffffffu, a, 8);
            a += __shfl_xor_sync(0xffffffffu, a, 4);
            a += __shfl_xor_sync(0xffffffffu, a, 2);
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            if (l16 == 0 && ok) y[(u64)un[2] * L + row] = sd * a;
            return;
        }
        for (int j = 0; j < cnt; j++) {
            const float* src = act + (u64)un[2 + j] * ff;
            float* dst = ua + j * ff;
            for (int m4 = tid; m4 < f4; m4 += 256) {
                const float4 v = ((const float4*)src)[m4];
                const int wi = m4 >> 1, hq = m4 & 1, it = wi >> 4, kl = wi & 15;
                float* p = dst + it * 128 + hq * 64 + kl;
                p[0] = v.x; p[16] = v.y; p[32] = v.z; p[48] = v.w;
            }
        }
        __syncthreads();
        float ad[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ok) {
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                if (it >= ni) break;
                const u32 w = dw[it];
                const float dsi = lat_ue4m3(ds[it]);
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const u32 h2 = lat_h2((w >> (8 * k)) & 0xFFu);
                    const float w0 = h2f((u16)h2), w1 = h2f((u16)(h2 >> 16));
                    const int ao = it * 128 + (2 * k) * 16 + l16;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        if (j >= cnt) break;
                        sum[j] = fmaf(w0, ua[j * ff + ao], fmaf(w1, ua[j * ff + ao + 16], sum[j]));
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j >= cnt) break;
                    ad[j] += sum[j] * dsi;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= cnt) break;
            float v = ad[j];
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (l16 == 0 && ok) y[(u64)un[2 + j] * L + row] = sd * v;
        }
        return;
    }
    const int warp = tid >> 5, lane = tid & 31, r0 = blockIdx.x * 16 + warp * 2;
    for (int i = tid; i < cnt * ff; i += blockDim.x) {
        const int j = i / ff, c = i - j * ff;
        ua[j * ff + c] = act[(u64)un[2 + j] * ff + c];
    }
    __syncthreads();
    for (int a = 0; a < 2; a++) {
        const int row = r0 + a;
        float ad[8];
        for (int j = 0; j < cnt; j++) ad[j] = 0.0f;
        if (row < L) {
            for (int k = lane; k < gpr; k += 32) {
                const u64 o = (u64)row * gpr + k;
                const u32 dw0 = *(const u32*)(dp + o * 8), dw1 = *(const u32*)(dp + o * 8 + 4);
                for (int j = 0; j < cnt; j++)
                    ad[j] += lat_dot16_str(make_uint2(dw0, dw1), dsc[o], ua + j * ff + k * 16, 1);
            }
        }
        for (int j = 0; j < cnt; j++) {
            float v = ad[j];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row < L) y[(u64)un[2 + j] * L + row] = sd * v;
        }
    }
}
#else
// Gate and up of a unit's rows: act [pick][ff] = silu(sg * (G x)) * (su * (U x)). Grid (ff / (8 LAT_U_RPW),
// routes), 256 threads; blocks past the round's units return, as do units of an expert outside the bank (the
// host's). The unit's latent rows are staged side by side (LAT_U_CS floats a 32-column chunk), each weight row
// decoded once for all of them.
extern "C" __global__ void q4_lat_gu3(const int* __restrict__ units, const u32* __restrict__ nunits,
                                      const int* __restrict__ labels, const u64* __restrict__ tbl,
                                      const float* __restrict__ xl, float* __restrict__ act,
                                      int ff, int L, int G, int topk)
{ PDL_PRO();
    extern __shared__ __align__(16) float ux[];
    if (blockIdx.y >= nunits[0]) return;
    const int* un = units + blockIdx.y * 10;
    const int e = un[0], cnt = un[1];
    const u8* gp = (const u8*)tbl[e];
    if (!gp) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nq = L >> 5, XS = nq * LAT_U_CS;
    const int grp = labels[e];
    for (int i = threadIdx.x; i < cnt * L; i += blockDim.x) {
        const int j = i / L, c = i - j * L;
        const int p = un[2 + j];
        ux[j * XS + (c >> 5) * LAT_U_CS + (c & 31)] = xl[((u64)(p / topk) * G + grp) * L + c];
    }
    __syncthreads();
    constexpr int RPW = LAT_U_RPW;
    const int r0 = blockIdx.x * 8 * RPW + warp * RPW;
    const u8* up = gp + lat_pbytes(ff, L);
    const u8* gsc = gp + (u64)ff * L / 2;
    const u8* usc = up + (u64)ff * L / 2;
    const int gpr = L >> 4;
    float ag[RPW][8], au[RPW][8];
    #pragma unroll
    for (int a = 0; a < RPW; a++)
        #pragma unroll
        for (int j = 0; j < 8; j++) ag[a][j] = au[a][j] = 0.0f;
    for (int q = lane; q < nq; q += 32) {
        uint4 wg[RPW], wu[RPW];
        u32 sg2[RPW], su2[RPW];
        #pragma unroll
        for (int a = 0; a < RPW; a++) {
            const int row = min(r0 + a, ff - 1);
            wg[a] = *(const uint4*)(gp + (u64)row * (L / 2) + q * 16);
            wu[a] = *(const uint4*)(up + (u64)row * (L / 2) + q * 16);
            sg2[a] = *(const unsigned short*)(gsc + (u64)row * gpr + 2 * q);
            su2[a] = *(const unsigned short*)(usc + (u64)row * gpr + 2 * q);
        }
        #pragma unroll
        for (int a = 0; a < RPW; a++) {
            float fg[32], fu[32];
            const u32 xg[4] = {wg[a].x, wg[a].y, wg[a].z, wg[a].w}, xu[4] = {wu[a].x, wu[a].y, wu[a].z, wu[a].w};
            #pragma unroll
            for (int k = 0; k < 4; k++)
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    const u32 bg = (xg[k] >> (8 * b)) & 0xFFu, bu = (xu[k] >> (8 * b)) & 0xFFu;
                    fg[8 * k + 2 * b] = lat_e2m1(bg & 15u);
                    fg[8 * k + 2 * b + 1] = lat_e2m1(bg >> 4);
                    fu[8 * k + 2 * b] = lat_e2m1(bu & 15u);
                    fu[8 * k + 2 * b + 1] = lat_e2m1(bu >> 4);
                }
            const float g0 = lat_ue4m3(sg2[a] & 0xFFu), g1 = lat_ue4m3(sg2[a] >> 8);
            const float u0 = lat_ue4m3(su2[a] & 0xFFu), u1 = lat_ue4m3(su2[a] >> 8);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j >= cnt) break;
                const float4* xp = (const float4*)(ux + j * XS + q * LAT_U_CS);
                float pg0 = 0.0f, pg1 = 0.0f, pu0 = 0.0f, pu1 = 0.0f;
                #pragma unroll
                for (int v = 0; v < 8; v++) {
                    const float4 x4 = xp[v];
                    const float sgv = fg[4 * v] * x4.x + fg[4 * v + 1] * x4.y + fg[4 * v + 2] * x4.z + fg[4 * v + 3] * x4.w;
                    const float suv = fu[4 * v] * x4.x + fu[4 * v + 1] * x4.y + fu[4 * v + 2] * x4.z + fu[4 * v + 3] * x4.w;
                    if (v < 4) { pg0 += sgv; pu0 += suv; } else { pg1 += sgv; pu1 += suv; }
                }
                ag[a][j] += pg0 * g0 + pg1 * g1;
                au[a][j] += pu0 * u0 + pu1 * u1;
            }
        }
    }
    const float sg = lat_glob(gp, ff, L), su = lat_glob(up, ff, L);
    #pragma unroll
    for (int a = 0; a < RPW; a++) {
        const int row = r0 + a;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= cnt) break;
            float g = ag[a][j], u = au[a][j];
            for (int o = 16; o > 0; o >>= 1) {
                g += __shfl_xor_sync(0xffffffffu, g, o);
                u += __shfl_xor_sync(0xffffffffu, u, o);
            }
            if (lane == 0 && row < ff) act[(u64)un[2 + j] * ff + row] = silu_f(sg * g) * (su * u);
        }
    }
}

// Down of a unit's rows: y [pick][L] = sd * (D act[pick]). Grid (L / (8 LAT_U_RPW), routes), 256 threads.
extern "C" __global__ void q4_lat_dn3(const int* __restrict__ units, const u32* __restrict__ nunits,
                                      const u64* __restrict__ tbl, const float* __restrict__ act,
                                      float* __restrict__ y, int ff, int L)
{ PDL_PRO();
    extern __shared__ __align__(16) float ua[];
    if (blockIdx.y >= nunits[0]) return;
    const int* un = units + blockIdx.y * 10;
    const int e = un[0], cnt = un[1];
    if (!tbl[e]) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nq = ff >> 5, XS = nq * LAT_U_CS;
    for (int i = threadIdx.x; i < cnt * ff; i += blockDim.x) {
        const int j = i / ff, c = i - j * ff;
        ua[j * XS + (c >> 5) * LAT_U_CS + (c & 31)] = act[(u64)un[2 + j] * ff + c];
    }
    __syncthreads();
    constexpr int RPW = LAT_U_RPW;
    const int r0 = blockIdx.x * 8 * RPW + warp * RPW;
    const u8* dp = (const u8*)tbl[e] + 2 * lat_pbytes(ff, L);
    const u8* dsc = dp + (u64)L * ff / 2;
    const int gpr = ff >> 4;
    float ad[RPW][8];
    #pragma unroll
    for (int a = 0; a < RPW; a++)
        #pragma unroll
        for (int j = 0; j < 8; j++) ad[a][j] = 0.0f;
    for (int q = lane; q < nq; q += 32) {
        uint4 w[RPW];
        u32 s2[RPW];
        #pragma unroll
        for (int a = 0; a < RPW; a++) {
            const int row = min(r0 + a, L - 1);
            w[a] = *(const uint4*)(dp + (u64)row * (ff / 2) + q * 16);
            s2[a] = *(const unsigned short*)(dsc + (u64)row * gpr + 2 * q);
        }
        #pragma unroll
        for (int a = 0; a < RPW; a++) {
            float f[32];
            const u32 xw[4] = {w[a].x, w[a].y, w[a].z, w[a].w};
            #pragma unroll
            for (int k = 0; k < 4; k++)
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    const u32 by = (xw[k] >> (8 * b)) & 0xFFu;
                    f[8 * k + 2 * b] = lat_e2m1(by & 15u);
                    f[8 * k + 2 * b + 1] = lat_e2m1(by >> 4);
                }
            const float d0 = lat_ue4m3(s2[a] & 0xFFu), d1 = lat_ue4m3(s2[a] >> 8);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j >= cnt) break;
                const float4* xp = (const float4*)(ua + j * XS + q * LAT_U_CS);
                float p0 = 0.0f, p1 = 0.0f;
                #pragma unroll
                for (int v = 0; v < 8; v++) {
                    const float4 x4 = xp[v];
                    const float sv = f[4 * v] * x4.x + f[4 * v + 1] * x4.y + f[4 * v + 2] * x4.z + f[4 * v + 3] * x4.w;
                    if (v < 4) p0 += sv; else p1 += sv;
                }
                ad[a][j] += p0 * d0 + p1 * d1;
            }
        }
    }
    const float sd = lat_glob(dp, L, ff);
    #pragma unroll
    for (int a = 0; a < RPW; a++) {
        const int row = r0 + a;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= cnt) break;
            float v = ad[a][j];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row < L) y[(u64)un[2 + j] * L + row] = sd * v;
        }
    }
}
#endif

// acc [n * G][L]: row (t * G + g) = sum over the picks k of token t in group g of wts * y[t * topk + k].
extern "C" __global__ void q4_lat_sum(const int* __restrict__ picks, const int* __restrict__ labels,
                                      const float* __restrict__ wts, const float* __restrict__ y,
                                      float* __restrict__ acc, int n, int G, int L, int topk)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * G * L) return;
    const u64 tg = i / L, j = i - tg * L;
    const int t = (int)(tg / G), g = (int)(tg - (u64)t * G);
    float a = 0.0f;
    for (int k = 0; k < topk; k++) {
        const int e = picks[t * topk + k];
        if (e >= 0 && labels[e] == g) a += wts[t * topk + k] * y[((u64)t * topk + k) * L + j];
    }
    acc[i] = a;
}

// NVFP4 experts -> dense wt planes without their globals (E2M1 * UE4M3, exact in f16): grid
// (words of a matrix / 256, 3 * B), a thread expands one u32 of codes (8 values).
extern "C" __global__ void q4_lat_expand(const u64* __restrict__ slots, void* __restrict__ Wg, void* __restrict__ Wu,
                                         void* __restrict__ Wd, int ff, int L, int half)
{ PDL_PRO();
    const int m = blockIdx.y % 3, j = blockIdx.y / 3;
    const int rows = m == 2 ? L : ff, cols = m == 2 ? ff : L;
    const u64 wi = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (wi >= (u64)rows * cols / 8 || !slots[j]) return;
    const u8* p = (const u8*)slots[j] + (u64)m * lat_pbytes(ff, L);
    const u64 base = wi * 8;
    const float s = lat_ue4m3(p[(u64)rows * cols / 2 + base / 16]);
    const u32 w = *(const u32*)(p + wi * 4);
    void* W = m == 0 ? Wg : (m == 1 ? Wu : Wd);
    const u64 o = (u64)j * rows * cols + base;
    for (int k = 0; k < 4; k++) {
        const u32 by = (w >> (8 * k)) & 0xFFu;
        stf(W, o + 2 * k, lat_e2m1(by & 15u) * s, half);
        stf(W, o + 2 * k + 1, lat_e2m1(by >> 4) * s, half);
    }
}

// a = silu(fg * g) * (fu * u) * inv for the rows of a sub-batch: row r is expert j = r / per's, whose
// gate and up GEMMs ran with the sub-batch's alphas; f [2 * B] = (sg_j / alpha_g, su_j / alpha_u).
extern "C" __global__ void q4_lat_act(const void* __restrict__ g, const void* __restrict__ u, void* __restrict__ a,
                                      const float* __restrict__ f, int rows, int per, int ff, int in_half,
                                      int out_half, float inv)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)rows * ff) return;
    const int j = (int)(i / ff) / per;
    stf(a, i, silu_f(f[2 * j] * ldf(g, i, in_half)) * (f[2 * j + 1] * ldf(u, i, in_half)) * inv, out_half);
}


// The groups any of the n rows picked: bit g of mask[0].
extern "C" __global__ void q4_lat_gmask(const int* __restrict__ picks, const int* __restrict__ labels,
                                        u32* __restrict__ mask, int n, int topk)
{ PDL_PRO();
    // one warp: the picks a lane apart, the groups' bits or-ed across the lanes
    if (blockIdx.x != 0 || threadIdx.x >= 32) return;
    u32 m = 0u;
    for (int i = threadIdx.x; i < n * topk; i += 32) {
        const int e = picks[i];
        if (e >= 0) m |= 1u << (labels[e] & 31);
    }
#if __CUDA_ARCH__ >= 800
    m = __reduce_or_sync(0xffffffffu, m);
#else
    // the warp reduction is an sm_80 instruction: five exchanges do it on Volta and Turing
    for (int o = 16; o > 0; o >>= 1) m |= __shfl_xor_sync(0xffffffffu, m, o);
#endif
    if (threadIdx.x == 0) mask[0] = m;
}

#ifndef LAT_MV_RB
#define LAT_MV_RB 16
#endif
// y [n][rows] (rows ys apart) = W x for n <= 8 rows of x (xs apart), W q8_2f [rows][cols]: int8 body,
// f32 row scale `rs`, f32 column field `col`. The row is read once for all n rows. Group blocks no row
// picked are skipped: mode 0 (D) skips the row blocks of glen rows; mode 1 (U) gives every group of glen
// columns its own blocks (grid y = the group) and writes partial sums to `y` = part [G][n][rows], which
// `q4_lat_red` adds in group order (the inputs of an unpicked group are zero, its blocks return). The
// columns go in chunks of `ch` (a divisor of cols, of glen in mode 1), staged for all rows. 256 threads,
// LAT_MV_RB rows a block (a divisor of glen in mode 0).
extern "C" __global__ void q4_lat_mv(const u8* __restrict__ body, const float* __restrict__ rs,
                                     const float* __restrict__ col, const float* __restrict__ x, int xs,
                                     float* __restrict__ y, int ys, int rows, int cols, int n, int glen,
                                     const u32* __restrict__ gmask, int mode, int ch)
{ PDL_PRO();
    extern __shared__ float sx[];
    const u32 m = gmask[0];
    const int r0 = blockIdx.x * LAT_MV_RB;
    if (r0 >= rows) return;
    if (mode == 0 && !((m >> ((r0 / glen) & 31)) & 1u)) return;
    if (mode == 1 && !((m >> (blockIdx.y & 31)) & 1u)) return;
    // mode 1: this block's column range is its group's
    const int cb = mode == 1 ? (int)blockIdx.y * glen : 0;
    const int ce = mode == 1 ? cb + glen : cols;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int RPW = LAT_MV_RB / 8;
    float acc[RPW][8];
    #pragma unroll
    for (int a = 0; a < RPW; a++)
        #pragma unroll
        for (int t = 0; t < 8; t++) acc[a][t] = 0.0f;
    // the staged chunk is transposed: element j of 16-group q of row t at t * 16 * CP + j * CP + q, CP odd,
    // so the 32 lanes of one load (consecutive q) hit 32 different banks
    const int nq = ch >> 4, CP = nq | 1;
    for (int c0 = cb; c0 < ce; c0 += ch) {
        __syncthreads();
        for (int i = threadIdx.x; i < n * ch; i += blockDim.x) {
            const int t = i / ch, c = i - t * ch;
            sx[t * 16 * CP + (c & 15) * CP + (c >> 4)] = x[(u64)t * xs + c0 + c] * col[c0 + c];
        }
        __syncthreads();
        #pragma unroll
        for (int a = 0; a < RPW; a++) {
            const int r = r0 + warp * RPW + a;
            if (r >= rows) continue;
            const uint4* W = (const uint4*)(body + (u64)r * cols + c0);
            for (int q = lane; q < ch / 16; q += 32) {
                const uint4 w = W[q];
                const u32 ws[4] = {w.x, w.y, w.z, w.w};
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t >= n) break;
                    const float* p = sx + t * 16 * CP + q;
                    float s = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        s += (float)((int)(ws[k] << 24) >> 24) * p[(4 * k) * CP];
                        s += (float)((int)(ws[k] << 16) >> 24) * p[(4 * k + 1) * CP];
                        s += (float)((int)(ws[k] << 8) >> 24) * p[(4 * k + 2) * CP];
                        s += (float)((int)ws[k] >> 24) * p[(4 * k + 3) * CP];
                    }
                    acc[a][t] += s;
                }
            }
        }
    }
    #pragma unroll
    for (int a = 0; a < RPW; a++) {
        const int r = r0 + warp * RPW + a;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            float v = acc[a][t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && r < rows && t < n) {
                if (mode == 1) y[((u64)blockIdx.y * n + t) * rows + r] = v * rs[r];
                else y[(u64)t * ys + r] = v * rs[r];
            }
        }
    }
}

#ifndef LAT_MV2_RPW
#define LAT_MV2_RPW 2
#endif
// `q4_lat_mv` in the form of the small path's matvec: the chunk's inputs (times the column field) side by side,
// MV_CS floats a 16-column word (four 128-bit loads a word and row), staged with 128-bit loads, and the
// LAT_MV2_RPW rows of a warp loaded together before any is used. Same grid, modes and results' layout;
// LAT_MV2_RPW * 8 rows a block.
template <int NB>
__device__ __forceinline__ void lat_mv2_body(const u8* __restrict__ body, const float* __restrict__ rs,
                                             const float* __restrict__ col, const float* __restrict__ x, int xs,
                                             float* __restrict__ y, int ys, int rows, int cols, int glen,
                                             int mode, int ch, float* sh)
{
    constexpr int RPW = LAT_MV2_RPW;
    const int r0 = blockIdx.x * (8 * RPW);
    const int cb = mode == 1 ? (int)blockIdx.y * glen : 0;
    const int ce = mode == 1 ? cb + glen : cols;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nch = ch >> 4, XS = nch * MV_CS, c4 = ch >> 2;
    float acc[RPW][NB];
    #pragma unroll
    for (int a = 0; a < RPW; a++)
        #pragma unroll
        for (int b = 0; b < NB; b++) acc[a][b] = 0.0f;
    for (int c0 = cb; c0 < ce; c0 += ch) {
        __syncthreads();
        for (int m4 = tid; m4 < c4; m4 += blockDim.x) {
            const float4 cv = ((const float4*)(col + c0))[m4];
            float4 xv[NB];
            #pragma unroll
            for (int b = 0; b < NB; b++) xv[b] = ((const float4*)(x + (u64)b * xs + c0))[m4];
            const int c = m4 >> 2, q = (m4 & 3) * 4;
            #pragma unroll
            for (int b = 0; b < NB; b++)
                *(float4*)(sh + b * XS + c * MV_CS + q) = make_float4(xv[b].x * cv.x, xv[b].y * cv.y, xv[b].z * cv.z, xv[b].w * cv.w);
        }
        __syncthreads();
        for (int c = lane; c < nch; c += 32) {
            uint4 w[RPW];
            #pragma unroll
            for (int a = 0; a < RPW; a++) {
                const int r = r0 + warp * RPW + a;
                w[a] = r < rows ? ((const uint4*)(body + (u64)r * cols + c0))[c] : make_uint4(0u, 0u, 0u, 0u);
            }
            #pragma unroll
            for (int a = 0; a < RPW; a++) {
                float wf[16];
                const u32 ws[4] = {w[a].x, w[a].y, w[a].z, w[a].w};
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    wf[4 * k] = (float)((int)(ws[k] << 24) >> 24);
                    wf[4 * k + 1] = (float)((int)(ws[k] << 16) >> 24);
                    wf[4 * k + 2] = (float)((int)(ws[k] << 8) >> 24);
                    wf[4 * k + 3] = (float)((int)ws[k] >> 24);
                }
                #pragma unroll
                for (int b = 0; b < NB; b++) {
                    const float4* p = (const float4*)(sh + b * XS + c * MV_CS);
                    float s = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float4 v = p[q];
                        s += wf[4 * q] * v.x + wf[4 * q + 1] * v.y + wf[4 * q + 2] * v.z + wf[4 * q + 3] * v.w;
                    }
                    acc[a][b] += s;
                }
            }
        }
    }
    #pragma unroll
    for (int a = 0; a < RPW; a++) {
        const int r = r0 + warp * RPW + a;
        #pragma unroll
        for (int b = 0; b < NB; b++) {
            float v = acc[a][b];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && r < rows) {
                if (mode == 1) y[((u64)blockIdx.y * NB + b) * rows + r] = v * rs[r];
                else y[(u64)b * ys + r] = v * rs[r];
            }
        }
    }
}

extern "C" __global__ void q4_lat_mv2(const u8* __restrict__ body, const float* __restrict__ rs,
                                      const float* __restrict__ col, const float* __restrict__ x, int xs,
                                      float* __restrict__ y, int ys, int rows, int cols, int n, int glen,
                                      const u32* __restrict__ gmask, int mode, int ch)
{ PDL_PRO();
    extern __shared__ __align__(16) float sx[];
    const u32 m = gmask[0];
    const int r0 = blockIdx.x * (8 * LAT_MV2_RPW);
    if (r0 >= rows) return;
    if (mode == 0 && !((m >> ((r0 / glen) & 31)) & 1u)) return;
    if (mode == 1 && !((m >> (blockIdx.y & 31)) & 1u)) return;
    switch (n) {
        case 1: lat_mv2_body<1>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, sx); break;
        case 2: lat_mv2_body<2>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, sx); break;
        case 3: lat_mv2_body<3>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, sx); break;
        case 4: lat_mv2_body<4>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, sx); break;
        case 5: lat_mv2_body<5>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, sx); break;
        case 6: lat_mv2_body<6>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, sx); break;
        case 7: lat_mv2_body<7>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, sx); break;
        default: lat_mv2_body<8>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, sx); break;
    }
}

#if Q4_V100
// the int8 form (V100, fast precision only; `CMF_QWEN_LAT_MV2_I8`)
#ifndef LAT_MV2_RPW
#define LAT_MV2_RPW 2
#endif
#ifndef LAT_MV2_AH
#define LAT_MV2_AH 2
#endif
// `q4_lat_mv` in the form of the small path's matvec: the chunk's inputs (times the column field) side by side,
// MV_CS floats a 16-column word (four 128-bit loads a word and row), staged with 128-bit loads, and the
// LAT_MV2_RPW rows of a warp loaded together before any is used. Same grid, modes and results' layout;
// LAT_MV2_RPW * 8 rows a block.
template <int NB>
__device__ __forceinline__ void lat_mv2i_body(const u8* __restrict__ body, const float* __restrict__ rs,
                                             const float* __restrict__ col, const float* __restrict__ x, int xs,
                                             float* __restrict__ y, int ys, int rows, int cols, int glen,
                                             int mode, int ch, int rpb, float* sh)
{
    constexpr int RPW = LAT_MV2_RPW;
    constexpr int AH = LAT_MV2_AH;
    const int r0 = blockIdx.x * rpb, r1 = min(r0 + rpb, rows);
    const int cb = mode == 1 ? (int)blockIdx.y * glen : 0;
    const int ce = mode == 1 ? cb + glen : cols;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nch = ch >> 4, c4 = ch >> 2, tot = NB * c4;
    int* xq = (int*)sh; // [NB][nch][8]: 4 packed i8x4 + scale, 32B/group
    if (cb + ch >= ce) {
        // Single-chunk fast path: quantize xq once in smem, then reuse across rpb / (8 * RPW) row passes.
        for (int t = tid; t < tot; t += blockDim.x) {
            const unsigned am = __activemask();
            const int b = t / c4, m = t - b * c4;
            const float4 cv = ((const float4*)(col + cb))[m];
            const float4 xv = ((const float4*)(x + (u64)b * xs + cb))[m];
            const float v0 = xv.x * cv.x, v1 = xv.y * cv.y, v2 = xv.z * cv.z, v3 = xv.w * cv.w;
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 2));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            int* dst = xq + ((size_t)b * nch + (m >> 2)) * 8;
            dst[m & 3] = pack4(__float2int_rn(v0 * inv), __float2int_rn(v1 * inv), __float2int_rn(v2 * inv),
                               __float2int_rn(v3 * inv));
            if ((m & 3) == 0) dst[4] = __float_as_int(mx > 0.0f ? mx / 127.0f : 0.0f);
        }
        __syncthreads();
        for (int rb = r0; rb < r1; rb += 8 * RPW) {
            float acc[RPW][NB];
            #pragma unroll
            for (int a = 0; a < RPW; a++)
                #pragma unroll
                for (int b = 0; b < NB; b++) acc[a][b] = 0.0f;
            for (int cl = lane; cl < nch; cl += 32 * AH) {
                uint4 w[RPW][AH];
                #pragma unroll
                for (int j = 0; j < AH; j++) {
                    const int c = cl + 32 * j;
                    if (c < nch) {
                        #pragma unroll
                        for (int a = 0; a < RPW; a++) {
                            const int r = rb + warp * RPW + a;
                            w[a][j] = r < rows ? ((const uint4*)(body + (u64)r * cols + cb))[c] : make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                #pragma unroll
                for (int j = 0; j < AH; j++) {
                    const int c = cl + 32 * j;
                    if (c < nch) {
                        #pragma unroll
                        for (int b = 0; b < NB; b++) {
                            const int* g = xq + ((size_t)b * nch + c) * 8;
                            const int4 q = *(const int4*)g;
                            const float sc = __int_as_float(g[4]);
                            #pragma unroll
                            for (int a = 0; a < RPW; a++) {
                                int sacc = __dp4a((int)w[a][j].x, q.x, 0);
                                sacc = __dp4a((int)w[a][j].y, q.y, sacc);
                                sacc = __dp4a((int)w[a][j].z, q.z, sacc);
                                sacc = __dp4a((int)w[a][j].w, q.w, sacc);
                                acc[a][b] += sc * (float)sacc;
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int a = 0; a < RPW; a++) {
                const int r = rb + warp * RPW + a;
                #pragma unroll
                for (int b = 0; b < NB; b++) {
                    float v = acc[a][b];
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (lane == 0 && r < rows) {
                        if (mode == 1) y[((u64)blockIdx.y * NB + b) * rows + r] = v * rs[r];
                        else y[(u64)b * ys + r] = v * rs[r];
                    }
                }
            }
        }
        return;
    }
    float acc[RPW][NB];
    #pragma unroll
    for (int a = 0; a < RPW; a++)
        #pragma unroll
        for (int b = 0; b < NB; b++) acc[a][b] = 0.0f;
    for (int c0 = cb; c0 < ce; c0 += ch) {
        __syncthreads();
        for (int t = tid; t < tot; t += blockDim.x) {
            const unsigned am = __activemask();
            const int b = t / c4, m = t - b * c4;
            const float4 cv = ((const float4*)(col + c0))[m];
            const float4 xv = ((const float4*)(x + (u64)b * xs + c0))[m];
            const float v0 = xv.x * cv.x, v1 = xv.y * cv.y, v2 = xv.z * cv.z, v3 = xv.w * cv.w;
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 2));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            int* dst = xq + ((size_t)b * nch + (m >> 2)) * 8;
            dst[m & 3] = pack4(__float2int_rn(v0 * inv), __float2int_rn(v1 * inv), __float2int_rn(v2 * inv),
                               __float2int_rn(v3 * inv));
            if ((m & 3) == 0) dst[4] = __float_as_int(mx > 0.0f ? mx / 127.0f : 0.0f);
        }
        __syncthreads();
        for (int cl = lane; cl < nch; cl += 32 * AH) {
            uint4 w[RPW][AH];
            #pragma unroll
            for (int j = 0; j < AH; j++) {
                const int c = cl + 32 * j;
                if (c < nch) {
                    #pragma unroll
                    for (int a = 0; a < RPW; a++) {
                        const int r = r0 + warp * RPW + a;
                        w[a][j] = r < rows ? ((const uint4*)(body + (u64)r * cols + c0))[c] : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < AH; j++) {
                const int c = cl + 32 * j;
                if (c < nch) {
                    #pragma unroll
                    for (int b = 0; b < NB; b++) {
                        const int* g = xq + ((size_t)b * nch + c) * 8;
                        const int4 q = *(const int4*)g;
                        const float sc = __int_as_float(g[4]);
                        #pragma unroll
                        for (int a = 0; a < RPW; a++) {
                            int sacc = __dp4a((int)w[a][j].x, q.x, 0);
                            sacc = __dp4a((int)w[a][j].y, q.y, sacc);
                            sacc = __dp4a((int)w[a][j].z, q.z, sacc);
                            sacc = __dp4a((int)w[a][j].w, q.w, sacc);
                            acc[a][b] += sc * (float)sacc;
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int a = 0; a < RPW; a++) {
        const int r = r0 + warp * RPW + a;
        #pragma unroll
        for (int b = 0; b < NB; b++) {
            float v = acc[a][b];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && r < rows) {
                if (mode == 1) y[((u64)blockIdx.y * NB + b) * rows + r] = v * rs[r];
                else y[(u64)b * ys + r] = v * rs[r];
            }
        }
    }
}

extern "C" __global__ void q4_lat_mv2i(const u8* __restrict__ body, const float* __restrict__ rs,
                                      const float* __restrict__ col, const float* __restrict__ x, int xs,
                                      float* __restrict__ y, int ys, int rows, int cols, int n, int glen,
                                      const u32* __restrict__ gmask, int mode, int ch, int rpb)
{ PDL_PRO();
    extern __shared__ __align__(16) float sx[];
    const u32 m = gmask[0];
    const int r0 = blockIdx.x * rpb;
    if (r0 >= rows) return;
    if (mode == 0 && !((m >> ((r0 / glen) & 31)) & 1u)) return;
    if (mode == 1 && !((m >> (blockIdx.y & 31)) & 1u)) return;
    switch (n) {
        case 1: lat_mv2i_body<1>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, rpb, sx); break;
        case 2: lat_mv2i_body<2>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, rpb, sx); break;
        case 3: lat_mv2i_body<3>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, rpb, sx); break;
        case 4: lat_mv2i_body<4>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, rpb, sx); break;
        case 5: lat_mv2i_body<5>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, rpb, sx); break;
        case 6: lat_mv2i_body<6>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, rpb, sx); break;
        case 7: lat_mv2i_body<7>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, rpb, sx); break;
        default: lat_mv2i_body<8>(body, rs, col, x, xs, y, ys, rows, cols, glen, mode, ch, rpb, sx); break;
    }
}

#endif
// y [n][rows] (ys apart) = the sum over the picked groups of part [G][n][rows], in group order.
extern "C" __global__ void q4_lat_red(const float* __restrict__ part, const u32* __restrict__ gmask,
                                      float* __restrict__ y, int ys, int rows, int n, int G)
{ PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * rows) return;
    const int t = i / rows, r = i - t * rows;
    const u32 m = gmask[0];
    float a = 0.0f;
    for (int g = 0; g < G; g++)
        if ((m >> g) & 1u) a += part[((u64)g * n + t) * rows + r];
    y[(u64)t * ys + r] = a;
}

// Gather one row of a q8_2f embedding table for token ids[idx]: out[c] = (float)row[c] * rs[tok] * col[c].
// Grid (1, 1), 256 threads. Every card compiles it: the MTP head's draft chain on the card (`Seg::draft`)
// reads its cells' token rows with it on a V100 and on Ampere and later alike.
extern "C" __global__ void q4_embed_q8(const u8* __restrict__ body, const float* __restrict__ rs,
                                       const float* __restrict__ col, const int* __restrict__ ids,
                                       int idx, float* __restrict__ out, int rows, int cols)
{ PDL_PRO();
    const int tok = ids[idx];
    const bool ok = tok >= 0 && tok < rows;
    const float s = ok ? rs[tok] : 0.0f;
    const signed char* row = ok ? (const signed char*)(body + (u64)tok * cols) : nullptr;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        out[c] = ok ? (float)row[c] * s * col[c] : 0.0f;
}

// y [picks][L]: the rows of this sub-batch's D output, each at its pick (rowpick[row]), times its
// expert's factor fd[row / per] (sd / alpha_d). Every pick's row is written once over the chunk; the
// groups' sums then take them in pick order (`q4_lat_sum`), so the result does not depend on the
// sub-batches.
extern "C" __global__ void q4_lat_put(const void* __restrict__ D, const int* __restrict__ rowpick,
                                      const float* __restrict__ fd, float* __restrict__ y, int rows, int L,
                                      int per, int d_half)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)rows * L) return;
    const int row = (int)(i / L), j = (int)(i - (u64)row * L);
    const int p = rowpick[row];
    if (p < 0) return;
    y[(u64)p * L + j] = fd[row / per] * ldf(D, i, d_half);
}

#if !Q4_V100
// the kernels only the V100 build carries: empty here (the host launches them on that card only)
extern "C" __global__ void q4_lat_mv2i() {}
#endif
