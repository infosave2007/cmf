// Mistral 5 / NemoChonk (`mistral_large5`) kernels on CUDA:
// - Wide Residual (read+RMSNorm+planes, write with max_forget retention)
// - Gated Delta Product (`num_householder = 3`, causal conv1d k=4 + SiLU,
//   register-resident state S across tokens, RMSNormGated(norm_before_gate=false))
// - DSA Sparse MQA (NoPE, LayerNorm indexer, ReLU-dot scoring, order-keyed bisection top-k)
// - Shortcut Latent MoE (sigmoid router with logit/score bias, top-k HyJob builder,
//   grouped prefill HyJob builder, clamped squared ReLU -> dual bf16 planes)

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define FULL 0xFFFFFFFFu

// Programmatic dependent launch (sm_90+, as in hyb.cu): a kernel launched with the attribute may start while its
// predecessor drains, so every kernel here opens with the wait for it. Without the attribute a no-op.
#if __CUDA_ARCH__ >= 900
#define PDL_PRO() do { asm volatile("griddepcontrol.wait;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;"); } while (0)
#else
#define PDL_PRO() do { } while (0)
#endif

struct HyJob {
    u64 w;
    u64 aux0;
    u64 aux1;
    u64 y;
    u64 res;
    int rows;
    int kind;
    int blk0;
    int ystride;
    int xoff;
    int nr;
    float lim;
    int pad0;
    u64 ocf;
};
#define JOB_COLS(jb, cols) (((jb).kind & 0x10000) ? (jb).pad0 : (cols))


__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf(float x) {
    return x * sigmoidf(x);
}

__device__ __forceinline__ float softplusf(float x) {
    return x <= 20.0f ? log1pf(expf(x)) : x;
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

__device__ __forceinline__ u16 f2bf(float f) {
    u32 b = __float_as_uint(f);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return (u16)((b >> 16) | 0x0040u);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return (u16)(b >> 16);
}

__device__ __forceinline__ void put2(u16* p0, u16* p1, size_t at, float v) {
    const u16 hi = f2bf(v);
    p0[at] = hi;
    if (p1) {
        const float r = v - __uint_as_float((u32)hi << 16);
        p1[at] = f2bf(r);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(FULL, v, o);
    }
    return v;
}

// Initialize `nr` wide residual streams from `[n, dim]` embeddings.
extern "C" __global__ void nc_wide_init(const float* __restrict__ emb, float* __restrict__ streams,
                                        int n, int dim, int nr)
{
    PDL_PRO();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n * nr * dim;
    if (idx >= total) return;
    const int d = (int)(idx % dim);
    const int t = (int)(idx / ((size_t)nr * dim));
    streams[idx] = emb[(size_t)t * dim + d];
}

// Wide read across `nr` streams + RMSNorm + optional dual bf16 planes and/or f16 copy.
// Grid: (n, 1), Block: 256.
extern "C" __global__ void nc_wide_read_norm(const float* __restrict__ streams, const float* __restrict__ read_logit,
                                             const float* __restrict__ norm_w, float eps,
                                             float* __restrict__ out_f32, u16* __restrict__ p0,
                                             u16* __restrict__ p1, u16* __restrict__ f16_out,
                                             int n, int dim, int nr)
{
    PDL_PRO();
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    __shared__ float sw[8];
    __shared__ float red[32];
    if (tid < nr) sw[tid] = sigmoidf(read_logit[tid]);
    __syncthreads();

    const float* st = streams + (size_t)t * nr * dim;
    float vals[8];
    float ss = 0.0f;
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        float acc = 0.0f;
        for (int s = 0; s < nr; s++) acc += sw[s] * st[(size_t)s * dim + d];
        out_f32[(size_t)t * dim + d] = acc;
        if (k < 8) vals[k] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) red[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        const size_t at = (size_t)t * dim + d;
        const float raw = (k < 8) ? vals[k] : out_f32[at];
        const float y = raw * inv * norm_w[d];
        out_f32[at] = y;
        if (p0) put2(p0, p1, at, y);
        if (f16_out) f16_out[at] = f2h(y);
    }
}

// Dual wide-read + RMSNorm in one launch: computes both `attn_in` (slot 0) and
// `shortcut_in` (slot 1, reading pre-mixer streams) on MoE layers.
// Grid: (n, 2), Block: 1024.
extern "C" __global__ void nc_wide_read_norm2(const float* __restrict__ streams,
                                              const float* __restrict__ rl0, const float* __restrict__ nw0,
                                              float* __restrict__ out0, u16* __restrict__ p0_0, u16* __restrict__ p1_0, u16* __restrict__ f16_0,
                                              const float* __restrict__ rl1, const float* __restrict__ nw1,
                                              float* __restrict__ out1, u16* __restrict__ p0_1, u16* __restrict__ p1_1, u16* __restrict__ f16_1,
                                              float eps, int n, int dim, int nr)
{
    PDL_PRO();
    const int t = blockIdx.x, which = blockIdx.y;
    if (t >= n) return;
    const float* rl = which ? rl1 : rl0;
    const float* nw_w = which ? nw1 : nw0;
    float* out = which ? out1 : out0;
    u16* p0 = which ? p0_1 : p0_0;
    u16* p1 = which ? p1_1 : p1_0;
    u16* f16 = which ? f16_1 : f16_0;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    __shared__ float sw[8];
    __shared__ float red[32];
    if (tid < nr) sw[tid] = sigmoidf(rl[tid]);
    __syncthreads();

    const float* st = streams + (size_t)t * nr * dim;
    float vals[8];
    float ss = 0.0f;
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        float acc = 0.0f;
        for (int s = 0; s < nr; s++) acc += sw[s] * st[(size_t)s * dim + d];
        out[(size_t)t * dim + d] = acc;
        if (k < 8) vals[k] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) red[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        const size_t at = (size_t)t * dim + d;
        const float raw = (k < 8) ? vals[k] : out[at];
        const float y = raw * inv * nw_w[d];
        out[at] = y;
        if (p0) put2(p0, p1, at, y);
        if (f16) f16[at] = f2h(y);
    }
}

// Wide read (no RMSNorm) for all `n` rows -> `out_raw[n, dim]`.
// Grid: ((n * dim).div_ceil(256), 1), Block: 256.
extern "C" __global__ void nc_wide_read_all(const float* __restrict__ streams,
                                            const float* __restrict__ read_logit,
                                            float* __restrict__ out_raw,
                                            int n, int dim, int nr)
{
    PDL_PRO();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tot = (size_t)n * (size_t)dim;
    if (idx >= tot) return;
    const int t = (int)(idx / (size_t)dim);
    const int d = (int)(idx % (size_t)dim);
    const float* st = streams + (size_t)t * nr * dim;
    float acc = 0.0f;
    for (int s = 0; s < nr; s++) acc += sigmoidf(read_logit[s]) * st[(size_t)s * dim + d];
    out_raw[idx] = acc;
}

// Wide read (no RMSNorm) for final readout, followed by RMSNorm -> planes/f16.
// If `out_raw != nullptr`, writes pre-norm wide readout into `out_raw[t * dim + d]`.
// Grid: (n_out, 1), Block: 1024 (reads rows `row_idx..row_idx + n_out` of `streams`).
extern "C" __global__ void nc_wide_readout_norm(const float* __restrict__ streams, const float* __restrict__ read_logit,
                                                const float* __restrict__ norm_w, float eps,
                                                float* __restrict__ out_f32, float* __restrict__ out_raw,
                                                u16* __restrict__ p0,
                                                u16* __restrict__ p1, u16* __restrict__ f16_out,
                                                int row_idx, int dim, int nr)
{
    PDL_PRO();
    const int t = blockIdx.x;
    const int src_row = row_idx + t;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    __shared__ float sw[8];
    __shared__ float red[32];
    if (tid < nr) sw[tid] = sigmoidf(read_logit[tid]);
    __syncthreads();

    const float* st = streams + (size_t)src_row * nr * dim;
    const size_t row_off = (size_t)t * dim;
    float vals[8];
    float ss = 0.0f;
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        float acc = 0.0f;
        for (int s = 0; s < nr; s++) acc += sw[s] * st[(size_t)s * dim + d];
        out_f32[row_off + d] = acc;
        if (out_raw) out_raw[row_off + d] = acc;
        if (k < 8) vals[k] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) red[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        const size_t at = row_off + d;
        const float raw = (k < 8) ? vals[k] : out_f32[at];
        const float y = raw * inv * norm_w[d];
        out_f32[at] = y;
        if (p0) put2(p0, p1, at, y);
        if (f16_out) f16_out[at] = f2h(y);
    }
}

// MTP input concat + dual RMSNorm -> dual bf16 planes / f16 (row stride = 2 * dim).
// Grid: (n, 2), Block: 1024 (blockIdx.y == 0: emb w/ norm_e; == 1: h w/ norm_h).
extern "C" __global__ void __launch_bounds__(1024) nc_mtp_cat_norm(
    const float* __restrict__ emb, const float* __restrict__ h,
    const float* __restrict__ norm_e, const float* __restrict__ norm_h, float eps,
    u16* __restrict__ p0, u16* __restrict__ p1, u16* __restrict__ f16_out,
    int n, int dim, int h_first)
{
    PDL_PRO();
    const int t = blockIdx.x;
    const int part = blockIdx.y;
    if (t >= n || part >= 2) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    const float* src = (part == 0 ? emb : h) + (size_t)t * dim;
    const float* nw_p = (part == 0) ? norm_e : norm_h;
    const size_t dst_off = (size_t)t * (2 * (size_t)dim) + (size_t)(h_first ? (1 - part) : part) * dim;

    __shared__ float red[32];
    float vals[8];
    float ss = 0.0f;
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        const float v = src[d];
        if (k < 8) vals[k] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) red[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        const float v = (k < 8) ? vals[k] : src[d];
        const float y = v * inv * nw_p[d];
        const size_t at = dst_off + d;
        if (p0) put2(p0, p1, at, y);
        if (f16_out) f16_out[at] = f2h(y);
    }
}

// Standalone RMSNorm -> f32 / dual bf16 planes / f16.
// Grid: (n, 1), Block: 1024.
extern "C" __global__ void __launch_bounds__(1024) nc_rmsnorm_planes(
    const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
    float* __restrict__ out_f32, u16* __restrict__ p0, u16* __restrict__ p1,
    u16* __restrict__ f16_out, int n, int dim)
{
    PDL_PRO();
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    const size_t row_off = (size_t)t * dim;
    __shared__ float red[32];
    float vals[8];
    float ss = 0.0f;
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        const float v = x[row_off + d];
        if (k < 8) vals[k] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) red[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        const size_t at = row_off + d;
        const float v = (k < 8) ? vals[k] : x[at];
        const float y = v * inv * norm_w[d];
        if (out_f32) out_f32[at] = y;
        if (p0) put2(p0, p1, at, y);
        if (f16_out) f16_out[at] = f2h(y);
    }
}

// In-place residual add (`x += add1 + (add2 ? add2 : 0)`) followed by RMSNorm -> f32 / planes / f16.
// Grid: (n, 1), Block: 1024.
extern "C" __global__ void __launch_bounds__(1024) nc_add_rmsnorm_planes(
    float* __restrict__ x, const float* __restrict__ add1, const float* __restrict__ add2,
    const float* __restrict__ norm_w, float eps,
    float* __restrict__ out_f32, u16* __restrict__ p0, u16* __restrict__ p1,
    u16* __restrict__ f16_out, int n, int dim)
{
    PDL_PRO();
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    const size_t row_off = (size_t)t * dim;
    __shared__ float red[32];
    float vals[8];
    float ss = 0.0f;
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        const size_t at = row_off + d;
        float v = x[at] + add1[at];
        if (add2) v += add2[at];
        x[at] = v;
        if (k < 8) vals[k] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) red[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        const size_t at = row_off + d;
        const float v = (k < 8) ? vals[k] : x[at];
        const float y = v * inv * norm_w[d];
        if (out_f32) out_f32[at] = y;
        if (p0) put2(p0, p1, at, y);
        if (f16_out) f16_out[at] = f2h(y);
    }
}

// Wide residual write across `nr` streams (with optional `extra_add` summed into `update`):
// stream[s] = stream[s] * (1 - max_forget * sigmoid(-ret_logit[s])) + (update + extra_add) * (2 * sigmoid(write_logit[s])).
extern "C" __global__ void nc_wide_write(float* __restrict__ streams, const float* __restrict__ update,
                                         const float* __restrict__ extra_add,
                                         const float* __restrict__ write_logit, const float* __restrict__ ret_logit,
                                         float max_forget, int n, int dim, int nr)
{
    PDL_PRO();
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        const size_t total4 = (size_t)n * nr * dim4;
        if (idx4 >= total4) return;
        const int d4 = (int)(idx4 % dim4);
        const size_t sd = idx4 / dim4;
        const int s = (int)(sd % nr);
        const int t = (int)(sd / nr);
        const float ww = 2.0f * sigmoidf(write_logit[s]);
        const float ret = 1.0f - max_forget * sigmoidf(-ret_logit[s]);
        const size_t uoff4 = (size_t)t * dim4 + d4;
        const float4 u4 = ((const float4*)update)[uoff4];
        const float4 e4 = extra_add ? ((const float4*)extra_add)[uoff4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 st4 = ((float4*)streams)[idx4];
        st4.x = st4.x * ret + (u4.x + e4.x) * ww;
        st4.y = st4.y * ret + (u4.y + e4.y) * ww;
        st4.z = st4.z * ret + (u4.z + e4.z) * ww;
        st4.w = st4.w * ret + (u4.w + e4.w) * ww;
        ((float4*)streams)[idx4] = st4;
        return;
    }
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n * nr * dim;
    if (idx >= total) return;
    const int d = (int)(idx % dim);
    const size_t sd = idx / dim;
    const int s = (int)(sd % nr);
    const int t = (int)(sd / nr);
    const float ww = 2.0f * sigmoidf(write_logit[s]);
    const float ret = 1.0f - max_forget * sigmoidf(-ret_logit[s]);
    const size_t uoff = (size_t)t * dim + d;
    const float u = update[uoff] + (extra_add ? extra_add[uoff] : 0.0f);
    streams[idx] = streams[idx] * ret + u * ww;
}

// Fused post-mixer wide write + post-attention wide read + RMSNorm -> planes/f16.
// Grid: (n, 1), Block: 1024.
extern "C" __global__ void nc_wide_write_read_norm(float* __restrict__ streams, const float* __restrict__ update,
                                                   const float* __restrict__ write_logit, const float* __restrict__ ret_logit,
                                                   float max_forget,
                                                   const float* __restrict__ read_logit, const float* __restrict__ norm_w, float eps,
                                                   float* __restrict__ out_f32, u16* __restrict__ p0,
                                                   u16* __restrict__ p1, u16* __restrict__ f16_out,
                                                   int n, int dim, int nr)
{
    PDL_PRO();
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    __shared__ float sw_w[8];
    __shared__ float sw_ret[8];
    __shared__ float sw_r[8];
    __shared__ float red[32];
    if (tid < nr) {
        sw_w[tid] = 2.0f * sigmoidf(write_logit[tid]);
        sw_ret[tid] = 1.0f - max_forget * sigmoidf(-ret_logit[tid]);
        sw_r[tid] = sigmoidf(read_logit[tid]);
    }
    __syncthreads();

    float* st = streams + (size_t)t * nr * dim;
    const float* upd = update + (size_t)t * dim;
    float vals[8];
    float ss = 0.0f;
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        const float u = upd[d];
        float acc = 0.0f;
        for (int s = 0; s < nr; s++) {
            const size_t idx = (size_t)s * dim + d;
            const float nv = st[idx] * sw_ret[s] + u * sw_w[s];
            st[idx] = nv;
            acc += sw_r[s] * nv;
        }
        out_f32[(size_t)t * dim + d] = acc;
        if (k < 8) vals[k] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) red[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int d = tid, k = 0; d < dim; d += blockDim.x, k++) {
        const size_t at = (size_t)t * dim + d;
        const float raw = (k < 8) ? vals[k] : out_f32[at];
        const float y = raw * inv * norm_w[d];
        out_f32[at] = y;
        if (p0) put2(p0, p1, at, y);
        if (f16_out) f16_out[at] = f2h(y);
    }
}

extern "C" __global__ void nc_to_planes(const float* __restrict__ src, u16* __restrict__ p0,
                                        u16* __restrict__ p1, u16* __restrict__ f16_out, size_t total)
{
    PDL_PRO();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float v = src[idx];
    if (p0) put2(p0, p1, idx, v);
    if (f16_out) f16_out[idx] = f2h(v);
}

// Clamped squared ReLU: c = clamp_scale * tanh(x / clamp_scale); y = c > 0 ? c*c : 0
extern "C" __global__ void nc_clamped_relu2_planes(const float* __restrict__ src, float clamp_scale,
                                                   float* __restrict__ out_f32, u16* __restrict__ p0,
                                                   u16* __restrict__ p1, u16* __restrict__ f16_out, size_t total)
{
    PDL_PRO();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float x = src[idx];
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float y = c > 0.0f ? c * c : 0.0f;
    if (out_f32) out_f32[idx] = y;
    if (p0) put2(p0, p1, idx, y);
    if (f16_out) f16_out[idx] = f2h(y);
}

// Clamped squared ReLU for decode MoE jobs: exits early on inactive slots (`w1_act[job].rows <= 0`).
extern "C" __global__ void nc_moe_relu2_planes(const float* __restrict__ src, float clamp_scale,
                                               const HyJob* __restrict__ w1_act, int exp_dim,
                                               u16* __restrict__ p0, u16* __restrict__ p1, size_t total)
{
    PDL_PRO();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if ((int)(idx % (size_t)exp_dim) >= w1_act[(int)(idx / (size_t)exp_dim)].rows) return;
    const float x = src[idx];
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float y = c > 0.0f ? c * c : 0.0f;
    put2(p0, p1, idx, y);
}

// Warp-per-row FP32 matrix multiply: y[t, r] = dot(W[r, :], x[t, :]) * scale.
// Grid: (rows.div_ceil(8), n), Block: 256 (8 warps).
extern "C" __global__ void nc_fmv(const float* __restrict__ W, int rows, int cols,
                                  const float* __restrict__ x, float* __restrict__ y,
                                  float scale, int n)
{
    PDL_PRO();
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (t >= n || r >= rows) return;
    const float* wr = W + (size_t)r * cols;
    const float* xt = x + (size_t)t * cols;
    float acc = 0.0f;
    if ((cols & 3) == 0) {
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        const float4* xt4 = reinterpret_cast<const float4*>(xt);
        const int cols4 = cols >> 2;
        for (int c4 = lane; c4 < cols4; c4 += 32) {
            const float4 a = wr4[c4];
            const float4 b = xt4[c4];
            acc = fmaf(a.x, b.x, acc);
            acc = fmaf(a.y, b.y, acc);
            acc = fmaf(a.z, b.z, acc);
            acc = fmaf(a.w, b.w, acc);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            acc = fmaf(wr[c], xt[c], acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t)t * rows + r] = acc * scale;
}

// Fused two-matrix warp-per-row FP32 matvec (e.g. w_decay + w_beta sharing input `x`).
// Grid: ((r0 + r1).div_ceil(8), n), Block: 256 (8 warps).
extern "C" __global__ void nc_fmv2(const float* __restrict__ W0, int r0,
                                   const float* __restrict__ W1, int r1,
                                   int cols, const float* __restrict__ x,
                                   float* __restrict__ y0, float* __restrict__ y1,
                                   int n)
{
    PDL_PRO();
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 8 + warp;
    if (t >= n || idx >= r0 + r1) return;
    const bool is1 = idx >= r0;
    const int r = is1 ? (idx - r0) : idx;
    const float* wr = (is1 ? W1 : W0) + (size_t)r * cols;
    const float* xt = x + (size_t)t * cols;
    float acc = 0.0f;
    if ((cols & 3) == 0) {
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        const float4* xt4 = reinterpret_cast<const float4*>(xt);
        const int cols4 = cols >> 2;
        for (int c4 = lane; c4 < cols4; c4 += 32) {
            const float4 a = wr4[c4];
            const float4 b = xt4[c4];
            acc = fmaf(a.x, b.x, acc);
            acc = fmaf(a.y, b.y, acc);
            acc = fmaf(a.z, b.z, acc);
            acc = fmaf(a.w, b.w, acc);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            acc = fmaf(wr[c], xt[c], acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float* y = is1 ? y1 : y0;
        const int rows = is1 ? r1 : r0;
        y[(size_t)t * rows + r] = acc;
    }
}

// Depthwise causal conv1d + SiLU updating persistent ring `conv_state` [dim * (conv_k - 1)].
extern "C" __global__ void nc_gdp_conv_silu(const float* __restrict__ x_in, const float* __restrict__ conv_w,
                                            float* __restrict__ conv_state, float* __restrict__ out,
                                            int n, int dim, int conv_k)
{
    PDL_PRO();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const int hist = conv_k - 1;
    const float* wc = conv_w + (size_t)c * conv_k;
    float* rc = conv_state + (size_t)c * hist;

    float r[7];
    for (int j = 0; j < hist; j++) r[j] = rc[j];
    float w[8];
    for (int j = 0; j < conv_k; j++) w[j] = wc[j];

    for (int t = 0; t < n; t++) {
        const float xv = x_in[(size_t)t * dim + c];
        float acc = xv * w[hist];
        for (int j = 0; j < hist; j++) acc += r[j] * w[j];
        for (int j = 0; j < hist - 1; j++) r[j] = r[j + 1];
        if (hist > 0) r[hist - 1] = xv;
        out[(size_t)t * dim + c] = siluf(acc);
    }
    for (int j = 0; j < hist; j++) rc[j] = r[j];
}

// Fused Q/K/V depthwise causal conv1d + SiLU into one launch per GDP layer.
// `slots` != 0 (a check with drafts): the history behind every row but the last also goes to a state of its own, row t's
// to the one byte t of `slots` names, counted from `cq0`, `ck0`, `cv0`.
// Grid: ((qd + kd + vd).div_ceil(256), 1), Block: 256.
extern "C" __global__ void nc_gdp_conv_silu_qkv(
    const float* __restrict__ q_in, const float* __restrict__ qw, float* __restrict__ cq, float* __restrict__ q_out, int qd,
    const float* __restrict__ k_in, const float* __restrict__ kw, float* __restrict__ ck, float* __restrict__ k_out, int kd,
    const float* __restrict__ v_in, const float* __restrict__ vw, float* __restrict__ cv, float* __restrict__ v_out, int vd,
    int n, int conv_k, float* __restrict__ cq0, float* __restrict__ ck0, float* __restrict__ cv0, unsigned long long slots)
{
    PDL_PRO();
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= qd + kd + vd) return;
    const float* xin;
    const float* cw;
    float* cs;
    float* cs0;
    float* out;
    int c, dim;
    if (g < qd) {
        c = g; dim = qd; xin = q_in; cw = qw; cs = cq; cs0 = cq0; out = q_out;
    } else if (g < qd + kd) {
        c = g - qd; dim = kd; xin = k_in; cw = kw; cs = ck; cs0 = ck0; out = k_out;
    } else {
        c = g - qd - kd; dim = vd; xin = v_in; cw = vw; cs = cv; cs0 = cv0; out = v_out;
    }
    const int hist = conv_k - 1;
    const float* wc = cw + (size_t)c * conv_k;
    float* rc = cs + (size_t)c * hist;

    float r[7];
    for (int j = 0; j < hist; j++) r[j] = rc[j];
    float w[8];
    for (int j = 0; j < conv_k; j++) w[j] = wc[j];

    for (int t = 0; t < n; t++) {
        const float xv = xin[(size_t)t * dim + c];
        float acc = xv * w[hist];
        for (int j = 0; j < hist; j++) acc += r[j] * w[j];
        for (int j = 0; j < hist - 1; j++) r[j] = r[j + 1];
        if (hist > 0) r[hist - 1] = xv;
        out[(size_t)t * dim + c] = siluf(acc);
        if (slots && t + 1 < n) {
            float* to = cs0 + ((size_t)((slots >> (8 * t)) & 255) * dim + c) * hist;
            for (int j = 0; j < hist; j++) to[j] = r[j];
        }
    }
    for (int j = 0; j < hist; j++) rc[j] = r[j];
}

// Gated Delta Product scan (`num_householder = nh`, bounded softplus decay, L2 norm q/k,
// RMSNormGated(norm_before_gate=false, group_size=v_hd)).
// Compile defines: -DQK_HD=... -DV_HD=...
// `slots`: the state behind every row but the last, as in `nc_gdp_conv_silu_qkv`, counted from `S0`.
// Grid: (v_heads, 1), Block: 512 (16 warps x 32 lanes).
extern "C" __global__ void nc_gdp_scan(const float* __restrict__ q, const float* __restrict__ k,
                                       const float* __restrict__ v, const float* __restrict__ gate,
                                       const float* __restrict__ decay_raw, const float* __restrict__ beta_raw,
                                       const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                       const float* __restrict__ o_norm, float* __restrict__ S_state,
                                       float* __restrict__ o_out, u16* __restrict__ p0,
                                       u16* __restrict__ p1, u16* __restrict__ f16_out,
                                       int n, int qk_heads, int v_heads, int nh,
                                       float eps, int has_lb, float lb,
                                       float* __restrict__ S0, unsigned long long slots)
{
    PDL_PRO();
    const int h = blockIdx.x;
    if (h >= v_heads) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int kh = h % qk_heads;
    const int q_stride = qk_heads * QK_HD;
    const int k_stride = qk_heads * nh * QK_HD;
    const int v_stride = v_heads * nh * V_HD;
    const int g_stride = v_heads * V_HD;
    const float q_scale = rsqrtf((float)QK_HD);
    const float a_exp = expf(a_log[h]);
    const float dtb = dt_bias[h];

    __shared__ float sk[QK_HD];
    __shared__ float sq[QK_HD];
    __shared__ float sv[V_HD];
    __shared__ float sgated[V_HD];
    __shared__ float s_scalar[2];

    constexpr int NW = 16; // 512 threads/block halves register state vs 256 (NV=8 on V_HD=128)
    constexpr int NV = (V_HD + NW - 1) / NW;
    constexpr int NK = (QK_HD + 31) / 32;
    float* S_h = S_state + (size_t)h * V_HD * QK_HD;

    float sr[NV][NK];
#pragma unroll
    for (int ri = 0; ri < NV; ri++) {
        const int dv = warp + ri * NW;
#pragma unroll
        for (int ci = 0; ci < NK; ci++) {
            const int dk = lane + ci * 32;
            sr[ri][ci] = (dv < V_HD && dk < QK_HD) ? S_h[(size_t)dv * QK_HD + dk] : 0.0f;
        }
    }

    const bool want_out = (o_out != nullptr) || (p0 != nullptr) || (f16_out != nullptr);
    for (int t = 0; t < n; t++) {
        // Overlap j=0 (k, v, beta), q norm, and decay load across 4 independent warps.
        if (warp == 0 && nh > 0) {
            float kvals[NK];
            float kss = 0.0f;
            const float* k_src = k + (size_t)t * k_stride + (size_t)(kh * nh) * QK_HD;
#pragma unroll
            for (int ci = 0; ci < NK; ci++) {
                const int dk = lane + ci * 32;
                float kv = (dk < QK_HD) ? k_src[dk] : 0.0f;
                kvals[ci] = kv;
                kss += kv * kv;
            }
            const float k_inv = rsqrtf(warp_sum(kss) + 1e-6f);
#pragma unroll
            for (int ci = 0; ci < NK; ci++) {
                const int dk = lane + ci * 32;
                if (dk < QK_HD) sk[dk] = kvals[ci] * k_inv;
            }
        } else if (warp == 1 && nh > 0) {
            const float* v_src = v + (size_t)t * v_stride + (size_t)(h * nh) * V_HD;
            for (int dv = lane; dv < V_HD; dv += 32) sv[dv] = v_src[dv];
            if (lane == 0) s_scalar[1] = sigmoidf(beta_raw[(size_t)t * v_heads * nh + h * nh]);
        } else if (warp == 2 && want_out) {
            float qvals[NK];
            float qss = 0.0f;
            const float* q_src = q + (size_t)t * q_stride + (size_t)kh * QK_HD;
#pragma unroll
            for (int ci = 0; ci < NK; ci++) {
                const int dk = lane + ci * 32;
                float qv = (dk < QK_HD) ? q_src[dk] : 0.0f;
                qvals[ci] = qv;
                qss += qv * qv;
            }
            const float q_inv = rsqrtf(warp_sum(qss) + 1e-6f) * q_scale;
#pragma unroll
            for (int ci = 0; ci < NK; ci++) {
                const int dk = lane + ci * 32;
                if (dk < QK_HD) sq[dk] = qvals[ci] * q_inv;
            }
        } else if (warp == 3 && lane == 0) {
            const float sp = softplusf(decay_raw[(size_t)t * v_heads + h] + dtb);
            float log_d = -a_exp * sp;
            if (has_lb) log_d = fmaxf(log_d, lb);
            s_scalar[0] = expf(log_d);
        }
        __syncthreads();

        const float d_fac = s_scalar[0];
#pragma unroll
        for (int ri = 0; ri < NV; ri++) {
#pragma unroll
            for (int ci = 0; ci < NK; ci++) sr[ri][ci] *= d_fac;
        }

        for (int j = 0; j < nh; j++) {
            if (j > 0) {
                if (warp == 0) {
                    float kvals[NK];
                    float kss = 0.0f;
                    const float* k_src = k + (size_t)t * k_stride + (size_t)(kh * nh + j) * QK_HD;
#pragma unroll
                    for (int ci = 0; ci < NK; ci++) {
                        const int dk = lane + ci * 32;
                        float kv = (dk < QK_HD) ? k_src[dk] : 0.0f;
                        kvals[ci] = kv;
                        kss += kv * kv;
                    }
                    const float k_inv = rsqrtf(warp_sum(kss) + 1e-6f);
#pragma unroll
                    for (int ci = 0; ci < NK; ci++) {
                        const int dk = lane + ci * 32;
                        if (dk < QK_HD) sk[dk] = kvals[ci] * k_inv;
                    }
                } else if (warp == 1) {
                    const float* v_src = v + (size_t)t * v_stride + (size_t)(h * nh + j) * V_HD;
                    for (int dv = lane; dv < V_HD; dv += 32) sv[dv] = v_src[dv];
                    if (lane == 0) s_scalar[1] = sigmoidf(beta_raw[(size_t)t * v_heads * nh + h * nh + j]);
                }
                __syncthreads();
            }

            const float b = s_scalar[1];
            float kv_local[NK];
#pragma unroll
            for (int ci = 0; ci < NK; ci++) {
                const int dk = lane + ci * 32;
                kv_local[ci] = (dk < QK_HD) ? sk[dk] : 0.0f;
            }
#pragma unroll
            for (int ri = 0; ri < NV; ri++) {
                const int dv = warp + ri * NW;
                float pred = 0.0f;
#pragma unroll
                for (int ci = 0; ci < NK; ci++) pred = fmaf(sr[ri][ci], kv_local[ci], pred);
                pred = warp_sum(pred);
                const float v_t = (dv < V_HD) ? sv[dv] : 0.0f;
                const float delta = b * (v_t - pred);
#pragma unroll
                for (int ci = 0; ci < NK; ci++) sr[ri][ci] = fmaf(delta, kv_local[ci], sr[ri][ci]);
            }
            if (j + 1 < nh) __syncthreads();
        }

        if (want_out) {
            float qv_local[NK];
#pragma unroll
            for (int ci = 0; ci < NK; ci++) {
                const int dk = lane + ci * 32;
                qv_local[ci] = (dk < QK_HD) ? sq[dk] : 0.0f;
            }
            const float* g_src = gate + (size_t)t * g_stride + (size_t)h * V_HD;
#pragma unroll
            for (int ri = 0; ri < NV; ri++) {
                const int dv = warp + ri * NW;
                float dot = 0.0f;
#pragma unroll
                for (int ci = 0; ci < NK; ci++) dot = fmaf(sr[ri][ci], qv_local[ci], dot);
                dot = warp_sum(dot);
                if (lane == 0 && dv < V_HD) {
                    sgated[dv] = dot * siluf(g_src[dv]);
                }
            }
            __syncthreads();

            // RMSNormGated(norm_before_gate=false, group_size=V_HD)
            if (warp == 0) {
                float ss = 0.0f;
                for (int dv = lane; dv < V_HD; dv += 32) {
                    const float gdv = sgated[dv];
                    ss += gdv * gdv;
                }
                ss = warp_sum(ss);
                if (lane == 0) s_scalar[0] = rsqrtf(ss / (float)V_HD + eps);
            }
            __syncthreads();
            const float norm_inv = s_scalar[0];
            const size_t base_out = (size_t)t * g_stride + (size_t)h * V_HD;
            for (int dv = tid; dv < V_HD; dv += blockDim.x) {
                const float y = sgated[dv] * norm_inv * o_norm[(size_t)h * V_HD + dv];
                const size_t at = base_out + dv;
                if (o_out) o_out[at] = y;
                if (p0) put2(p0, p1, at, y);
                if (f16_out) f16_out[at] = f2h(y);
            }
        }
        const bool last = t + 1 >= n;
        if (last || slots) {
            float* to = last ? S_h : S0 + ((size_t)((slots >> (8 * t)) & 255) * v_heads + h) * V_HD * QK_HD;
#pragma unroll
            for (int ri = 0; ri < NV; ri++) {
                const int dv = warp + ri * NW;
#pragma unroll
                for (int ci = 0; ci < NK; ci++) {
                    const int dk = lane + ci * 32;
                    if (dv < V_HD && dk < QK_HD) to[(size_t)dv * QK_HD + dk] = sr[ri][ci];
                }
            }
        }
        if (!last) __syncthreads();
    }
}

// `nc_gdp_conv_silu_qkv` for blocks of a prompt: every row of every column on its own, in the same order of terms; the last
// rows are kept by `nc_gdp_conv_keep` after it. Grid: ((n * (qd + kd + vd)).div_ceil(256), 1), Block: 256.
extern "C" __global__ void nc_gdp_conv_rows(
    const float* __restrict__ q_in, const float* __restrict__ qw, const float* __restrict__ cq, float* __restrict__ q_out, int qd,
    const float* __restrict__ k_in, const float* __restrict__ kw, const float* __restrict__ ck, float* __restrict__ k_out, int kd,
    const float* __restrict__ v_in, const float* __restrict__ vw, const float* __restrict__ cv, float* __restrict__ v_out, int vd,
    int n, int conv_k)
{
    PDL_PRO();
    const size_t at = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int all = qd + kd + vd;
    if (at >= (size_t)n * all) return;
    const int t = (int)(at / all);
    int c = (int)(at % all), dim = qd;
    const float *xin = q_in, *cw = qw, *cs = cq;
    float* out = q_out;
    if (c >= qd + kd) {
        c -= qd + kd; dim = vd; xin = v_in; cw = vw; cs = cv; out = v_out;
    } else if (c >= qd) {
        c -= qd; dim = kd; xin = k_in; cw = kw; cs = ck; out = k_out;
    }
    const int hist = conv_k - 1;
    const float* wc = cw + (size_t)c * conv_k;
    float acc = xin[(size_t)t * dim + c] * wc[hist];
    for (int j = 0; j < hist; j++) {
        const int r = t - hist + j;
        acc += (r >= 0 ? xin[(size_t)r * dim + c] : cs[(size_t)c * hist + hist + r]) * wc[j];
    }
    out[(size_t)t * dim + c] = siluf(acc);
}

// The last `conv_k - 1` of `n` rows (`n` no fewer) for the block after. Grid: ((qd + kd + vd).div_ceil(256), 1), Block: 256.
extern "C" __global__ void nc_gdp_conv_keep(const float* __restrict__ q_in, float* __restrict__ cq, int qd,
                                            const float* __restrict__ k_in, float* __restrict__ ck, int kd,
                                            const float* __restrict__ v_in, float* __restrict__ cv, int vd, int n, int conv_k)
{
    PDL_PRO();
    int c = blockIdx.x * blockDim.x + threadIdx.x, dim = qd;
    if (c >= qd + kd + vd) return;
    const float* xin = q_in;
    float* cs = cq;
    if (c >= qd + kd) {
        c -= qd + kd; dim = vd; xin = v_in; cs = cv;
    } else if (c >= qd) {
        c -= qd; dim = kd; xin = k_in; cs = ck;
    }
    const int hist = conv_k - 1;
    for (int j = 0; j < hist; j++) cs[(size_t)c * hist + j] = xin[(size_t)(n - hist + j) * dim + c];
}

template <int O>
__device__ __forceinline__ void warp_halve(float* a, int lane)
{
    const bool up = (lane & O) != 0;
#pragma unroll
    for (int i = 0; i < O; i++) {
        const float mine = up ? a[i + O] : a[i], other = up ? a[i] : a[i + O];
        a[i] = mine + __shfl_xor_sync(FULL, other, O);
    }
}

// 32 sums over a warp at once: lane L leaves with the sum of the lanes' a[L]. Overwrites `a`. (A loop over the halvings
// is not unrolled, and `a` goes to memory.)
__device__ __forceinline__ float warp_sums32(float* a, int lane)
{
    warp_halve<16>(a, lane);
    warp_halve<8>(a, lane);
    warp_halve<4>(a, lane);
    warp_halve<2>(a, lane);
    warp_halve<1>(a, lane);
    return a[0];
}

// `nc_gdp_scan` for blocks of a prompt, four tokens at a step. With S_0 the state before them, their 12 updates
// S <- d S + w_i k_i^T, w_i = b_i (v_i - S k_i), need S_0 only through S_0 k_i: the rows of w follow from those, the
// products k_i k_j and the decays between them, each row on its own, and so do the outputs S q; the state moves on once a
// step, by all of them together. The same operator as the scan, the rounding its own. Heads of 128 and 64, three updates a
// token. Grid: (v_heads, 1), Block: 512.
extern "C" __global__ void __launch_bounds__(512) nc_gdp_steps(const float* __restrict__ q, const float* __restrict__ k,
                                        const float* __restrict__ v, const float* __restrict__ gate,
                                        const float* __restrict__ decay_raw, const float* __restrict__ beta_raw,
                                        const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                        const float* __restrict__ o_norm, float* __restrict__ S_state,
                                        u16* __restrict__ f16_out, int n, int qk_heads, int v_heads,
                                        float eps, int has_lb, float lb)
{
    PDL_PRO();
#if QK_HD == 128 && V_HD == 64
    constexpr int NH = 3, TC = 4, MC = TC * NH, NC = MC + TC, NR = 32 / NC, NW = 16, NV = V_HD / NW, NK = QK_HD / 32;
    const int h = blockIdx.x;
    if (h >= v_heads) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kh = h % qk_heads;
    const float q_scale = rsqrtf((float)QK_HD), a_exp = expf(a_log[h]), dtb = dt_bias[h];

    __shared__ float sk[NC * QK_HD];  // the step's k, then its q, normalized
    __shared__ float sp[V_HD * NC];   // S_0 times each of them
    __shared__ float sg[MC * NC];     // each k times each of them, times the decay from the earlier token to the later
    __shared__ float sw[MC * V_HD];
    __shared__ float sd[TC], sl[TC], sb[MC], ssq[2 * TC];

    float* S_h = S_state + (size_t)h * V_HD * QK_HD;
    float sr[NV][NK];
#pragma unroll
    for (int ri = 0; ri < NV; ri++) {
#pragma unroll
        for (int ci = 0; ci < NK; ci++) sr[ri][ci] = S_h[(size_t)(warp + ri * NW) * QK_HD + lane + ci * 32];
    }

    for (int t0 = 0; t0 < n; t0 += TC) {
        const int nt = min(TC, n - t0), m = nt * NH;
#pragma unroll
        for (int it = warp; it < NC; it += NW) {
            const bool is_q = it >= MC;
            const bool on = is_q ? it - MC < nt : it < m;
            float x[NK], ss = 0.0f;
            if (on) {
                const float* src = is_q
                    ? q + (size_t)(t0 + it - MC) * qk_heads * QK_HD + (size_t)kh * QK_HD
                    : k + (size_t)(t0 + it / NH) * qk_heads * NH * QK_HD + (size_t)(kh * NH + it % NH) * QK_HD;
#pragma unroll
                for (int ci = 0; ci < NK; ci++) {
                    x[ci] = src[lane + ci * 32];
                    ss += x[ci] * x[ci];
                }
            }
            const float inv = rsqrtf(warp_sum(ss) + 1e-6f) * (is_q ? q_scale : 1.0f);
#pragma unroll
            for (int ci = 0; ci < NK; ci++) sk[it * QK_HD + lane + ci * 32] = on ? x[ci] * inv : 0.0f;
        }
        if (tid < TC) {
            float log_d = 0.0f;
            if (tid < nt) {
                log_d = -a_exp * softplusf(decay_raw[(size_t)(t0 + tid) * v_heads + h] + dtb);
                if (has_lb) log_d = fmaxf(log_d, lb);
            }
            sd[tid] = log_d;
        } else if (tid >= 32 && tid < 32 + MC) {
            const int i = tid - 32;
            sb[i] = (i < m) ? sigmoidf(beta_raw[((size_t)(t0 + i / NH) * v_heads + h) * NH + i % NH]) : 0.0f;
        }
        __syncthreads();
        if (tid < TC) {
            float s = 0.0f;
            for (int u = 0; u <= tid; u++) s += sd[u];
            sl[tid] = s;
        }
#define KR(c, ci) sk[(c) * QK_HD + lane + (ci) * 32]
        __syncthreads();

        // NR rows' products at a time fill the 32 sums a warp makes at once
#pragma unroll
        for (int ri = 0; ri < NV; ri += NR) {
            float a[32];
#pragma unroll
            for (int c = 0; c < NC; c++) {
                float kv[NK];
#pragma unroll
                for (int ci = 0; ci < NK; ci++) kv[ci] = KR(c, ci);
#pragma unroll
                for (int u = 0; u < NR; u++) {
                    float d = sr[ri + u][0] * kv[0];
#pragma unroll
                    for (int ci = 1; ci < NK; ci++) d = fmaf(sr[ri + u][ci], kv[ci], d);
                    a[u * NC + c] = d;
                }
            }
            sp[(warp + (ri + lane / NC) * NW) * NC + lane % NC] = warp_sums32(a, lane);
        }
        for (int i0 = warp; i0 * NR < MC; i0 += NW) {
            float x[NR][NK], a[32];
#pragma unroll
            for (int u = 0; u < NR; u++) {
#pragma unroll
                for (int ci = 0; ci < NK; ci++) x[u][ci] = sk[min(i0 * NR + u, NC - 1) * QK_HD + lane + ci * 32];
            }
#pragma unroll
            for (int c = 0; c < NC; c++) {
                float kv[NK];
#pragma unroll
                for (int ci = 0; ci < NK; ci++) kv[ci] = KR(c, ci);
#pragma unroll
                for (int u = 0; u < NR; u++) {
                    float d = x[u][0] * kv[0];
#pragma unroll
                    for (int ci = 1; ci < NK; ci++) d = fmaf(x[u][ci], kv[ci], d);
                    a[u * NC + c] = d;
                }
            }
            const float g = warp_sums32(a, lane);
            const int i = i0 * NR + lane / NC, c = lane % NC;
            if (i < MC) {
                // to a k: `i` is the later one; to a q: the earlier one
                const float far = c < MC ? sl[i / NH] - sl[c / NH] : sl[c - MC] - sl[i / NH];
                sg[i * NC + c] = far <= 0.0f ? g * expf(far) : 0.0f;
            }
        }
        __syncthreads();

        float o[TC];
        if (tid < V_HD) {
            float r[MC];
#pragma unroll
            for (int u = 0; u < TC; u++) {
                const float g = expf(sl[u]);
                o[u] = g * sp[tid * NC + MC + u];
#pragma unroll
                for (int j = 0; j < NH; j++) {
                    const int i = u * NH + j;
                    r[i] = (i < m) ? v[((size_t)(t0 + u) * v_heads + h) * NH * V_HD + (size_t)j * V_HD + tid] - g * sp[tid * NC + i] : 0.0f;
                }
            }
#pragma unroll
            for (int i = 0; i < MC; i++) {
                const float w = (i < m) ? sb[i] * r[i] : 0.0f;
                sw[i * V_HD + tid] = w;
#pragma unroll
                for (int j = i + 1; j < MC; j++) r[j] = fmaf(-w, sg[j * NC + i], r[j]);
#pragma unroll
                for (int u = i / NH; u < TC; u++) o[u] = fmaf(w, sg[i * NC + MC + u], o[u]);
            }
#pragma unroll
            for (int u = 0; u < TC; u++) {
                o[u] = (u < nt) ? o[u] * siluf(gate[((size_t)(t0 + u) * v_heads + h) * V_HD + tid]) : 0.0f;
                const float ss = warp_sum(o[u] * o[u]);
                if (lane == 0) ssq[warp * TC + u] = ss;
            }
        }
        __syncthreads();
        if (tid < V_HD) {
            const float nw = o_norm[(size_t)h * V_HD + tid];
#pragma unroll
            for (int u = 0; u < TC; u++) {
                if (u < nt) {
                    const float inv = rsqrtf((ssq[u] + ssq[TC + u]) / (float)V_HD + eps);
                    f16_out[((size_t)(t0 + u) * v_heads + h) * V_HD + tid] = f2h(o[u] * inv * nw);
                }
            }
        }

        const float last = sl[TC - 1], keep = expf(last);
        float to_end[TC];
#pragma unroll
        for (int u = 0; u < TC; u++) to_end[u] = expf(last - sl[u]);
#pragma unroll
        for (int ri = 0; ri < NV; ri++) {
#pragma unroll
            for (int ci = 0; ci < NK; ci++) sr[ri][ci] *= keep;
        }
#pragma unroll
        for (int i = 0; i < MC; i++) {
            float kv[NK];
#pragma unroll
            for (int ci = 0; ci < NK; ci++) kv[ci] = KR(i, ci) * to_end[i / NH];
#pragma unroll
            for (int ri = 0; ri < NV; ri++) {
                const float w = sw[i * V_HD + warp + ri * NW];
#pragma unroll
                for (int ci = 0; ci < NK; ci++) sr[ri][ci] = fmaf(w, kv[ci], sr[ri][ci]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ri = 0; ri < NV; ri++) {
#pragma unroll
        for (int ci = 0; ci < NK; ci++) S_h[(size_t)(warp + ri * NW) * QK_HD + lane + ci * 32] = sr[ri][ci];
    }
#undef KR
#endif
}

// Standard LayerNorm across `dim` per row: y = ((x - mean) * rsqrt(var + eps)) * w + b.
// Grid: (n, 1), Block: 256.
extern "C" __global__ void nc_layernorm(const float* __restrict__ x, const float* __restrict__ w,
                                        const float* __restrict__ b, float eps,
                                        float* __restrict__ out_f32, u16* __restrict__ p0,
                                        u16* __restrict__ p1, u16* __restrict__ f16_out,
                                        int n, int dim)
{
    PDL_PRO();
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    __shared__ float rmean[8], rvar[8];
    const float* xt = x + (size_t)t * dim;
    float s1 = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) s1 += xt[d];
    s1 = warp_sum(s1);
    if (lane == 0) rmean[warp] = s1;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < nw) ? rmean[lane] : 0.0f;
        m = warp_sum(m);
        if (lane == 0) rmean[0] = m / (float)dim;
    }
    __syncthreads();
    const float mean = rmean[0];
    float s2 = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        const float dv = xt[d] - mean;
        s2 += dv * dv;
    }
    s2 = warp_sum(s2);
    if (lane == 0) rvar[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nw) ? rvar[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) rvar[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float inv = rvar[0];
    for (int d = tid; d < dim; d += blockDim.x) {
        const size_t at = (size_t)t * dim + d;
        const float y = (xt[d] - mean) * inv * w[d] + b[d];
        if (out_f32) out_f32[at] = y;
        if (p0) put2(p0, p1, at, y);
        if (f16_out) f16_out[at] = f2h(y);
    }
}

// Store K, V, and optional indexer K as FP16 in position caches `[cap, stride]`.
extern "C" __global__ void nc_dsa_kv_put(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                         const float* __restrict__ ik_in,
                                         u16* __restrict__ k_cache, u16* __restrict__ v_cache,
                                         u16* __restrict__ ik_cache,
                                         const int* __restrict__ cr, int n, int kv_stride, int ix_hd, int has_ix)
{
    PDL_PRO();
    const int pos0 = cr[0];
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t kv_tot = (size_t)n * kv_stride;
    if (idx < kv_tot) {
        const int t = (int)(idx / kv_stride);
        const int d = (int)(idx % kv_stride);
        const size_t c_at = (size_t)(pos0 + t) * kv_stride + d;
        k_cache[c_at] = f2h(k_in[idx]);
        v_cache[c_at] = f2h(v_in[idx]);
    }
    if (has_ix) {
        const size_t ix_tot = (size_t)n * ix_hd;
        if (idx < ix_tot) {
            const int t = (int)(idx / ix_hd);
            const int d = (int)(idx % ix_hd);
            ik_cache[(size_t)(pos0 + t) * ix_hd + d] = f2h(ik_in[idx]);
        }
    }
}

// Score causal indexer keys `0..=(pos0+t)` for each query row `t`.
// Each block handles up to 8 keys (1 warp per key) for query token `t = blockIdx.y`.
// Grid: ((pos0 + n).div_ceil(8), n), Block: 256 (8 warps).
extern "C" __global__ void nc_dsa_indexer_score(const float* __restrict__ iq, const float* __restrict__ iw,
                                                const u16* __restrict__ ik_cache, float* __restrict__ scores,
                                                const int* __restrict__ cr, int n, int cap, int ix_nh, int ix_hd)
{
    PDL_PRO();
    const int pos0 = cr[0];
    const int t = blockIdx.y;
    if (t >= n) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p = blockIdx.x * 8 + warp;
    const int pos = pos0 + t;
    if (p > pos) return;

    const float* iqt = iq + (size_t)t * ix_nh * ix_hd;
    const float* iwt = iw + (size_t)t * ix_nh;
    const u16* ikp = ik_cache + (size_t)p * ix_hd;

    // ix_hd <= 128 -> up to 4 floats per lane held in registers so ik_cache[p] is read once
    float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int nchunks = (ix_hd + 31) / 32;
    for (int c = 0; c < nchunks && c < 4; c++) {
        const int d = lane + c * 32;
        if (d < ix_hd) kv[c] = h2f(ikp[d]);
    }
    float total = 0.0f;
    for (int h = 0; h < ix_nh; h++) {
        const float* qh = iqt + (size_t)h * ix_hd;
        float dot = 0.0f;
        for (int c = 0; c < nchunks && c < 4; c++) {
            const int d = lane + c * 32;
            if (d < ix_hd) dot = fmaf(qh[d], kv[c], dot);
        }
        dot = warp_sum(dot);
        if (dot > 0.0f) total = fmaf(iwt[h], dot, total);
    }
    if (lane == 0) scores[(size_t)t * cap + p] = total;
}

// Volta (sm_70, sm_75) Tensor Core DSA indexer scorer: shares every coalesced ik_cache read across
// up to 4 query rows x 8 heads using mma.sync.aligned.m8n8k4 (FP16 inputs with per-head dynamic
// scaling into FP32 accumulation, pure warp-shuffle head reduction, zero shared atomics).
// Specialized for ix_nh == 8, ix_hd == 128.
// Grid: (ceil(grid_keys / 128), ceil(n / 4)), Block: 256 (8 warps x 16 keys/warp = 128 keys/block).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
__device__ __forceinline__ u32 dsa_f2h2(float a, float b) {
    return (u32)f2h(a) | ((u32)f2h(b) << 16);
}
__device__ __forceinline__ float dsa_tc_col_sum(float v) {
    v += __shfl_xor_sync(FULL, v, 1);
    v += __shfl_xor_sync(FULL, v, 16);
    return v;
}
__device__ __forceinline__ void dsa_tc_mma84(float* c, u32 a0, u32 a1, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

extern "C" __global__ void nc_dsa_indexer_score_tc(const float* __restrict__ iq, const float* __restrict__ iw,
                                                   const u16* __restrict__ ik_cache, float* __restrict__ scores,
                                                   const int* __restrict__ cr, int n, int cap, int ix_nh, int ix_hd)
{
    PDL_PRO();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    (void)ix_nh;
    (void)ix_hd;
    const int pos0 = cr[0];
    const int t0 = blockIdx.y * 4;
    if (t0 >= n) return;
    const int nt = min(4, n - t0);
    const int max_pos = pos0 + t0 + nt - 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int blk_k0 = blockIdx.x * 128;
    if (blk_k0 > max_pos) return;

    __shared__ u16 s_iq[4][8][136];
    __shared__ float s_iw[4][8];
    __shared__ u16 s_ik[8][8][136];

    const int nh_tot = nt * 8;
    for (int rh = warp; rh < nh_tot; rh += 8) {
        const int r = rh >> 3, h = rh & 7;
        const float4 q = *(const float4*)(iq + (size_t)(t0 + r) * 1024 + h * 128 + lane * 4);
        float mx = fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)), fmaxf(fabsf(q.z), fabsf(q.w)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, o));
        const bool rescale = (mx > 64.0f || (mx > 0.0f && mx < 1e-2f));
        const float inv = rescale ? (1.0f / mx) : 1.0f;
        const float sc = rescale ? mx : 1.0f;
        *(u32*)(&s_iq[r][h][lane * 4]) = dsa_f2h2(q.x * inv, q.y * inv);
        *(u32*)(&s_iq[r][h][lane * 4 + 2]) = dsa_f2h2(q.z * inv, q.w * inv);
        if (lane == 0) s_iw[r][h] = iw[(size_t)(t0 + r) * 8 + h] * sc;
    }
    __syncthreads();

    const int a_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int b_col = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int base_col = (lane & 2);
    const int h0 = (((lane) & 1) | (((lane) >> 4) << 2));
    const int h2 = h0 + 2;
    const bool writer = (lane == 0 || lane == 2);

    const float w00 = s_iw[0][h0], w02 = s_iw[0][h2];
    const float w10 = (nt > 1) ? s_iw[1][h0] : 0.0f, w12 = (nt > 1) ? s_iw[1][h2] : 0.0f;
    const float w20 = (nt > 2) ? s_iw[2][h0] : 0.0f, w22 = (nt > 2) ? s_iw[2][h2] : 0.0f;
    const float w30 = (nt > 3) ? s_iw[3][h0] : 0.0f, w32 = (nt > 3) ? s_iw[3][h2] : 0.0f;

    const int lk_row = lane >> 4;
    const int lk_d = (lane & 15) * 8;

    for (int kt = 0; kt < 2; kt++) {
        const int kbase = blk_k0 + (warp * 2 + kt) * 8;
        if (kbase > max_pos) break;
#pragma unroll
        for (int g = 0; g < 8; g += 2) {
            const int kr = g + lk_row;
            const int pp = kbase + kr;
            const uint4 v = (pp <= max_pos) ? *(const uint4*)(ik_cache + (size_t)pp * 128 + lk_d) : make_uint4(0, 0, 0, 0);
            *(uint4*)(&s_ik[warp][kr][lk_d]) = v;
        }
        __syncwarp();

        float c0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float c1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float c2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float c3[8] = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 8
        for (int k = 0; k < 128; k += 4) {
            const uint2 kb = *(const uint2*)(&s_ik[warp][b_col][k]);
            {
                const uint2 qa = *(const uint2*)(&s_iq[0][a_row][k]);
                dsa_tc_mma84(c0, qa.x, qa.y, kb.x, kb.y);
            }
            if (nt > 1) {
                const uint2 qa = *(const uint2*)(&s_iq[1][a_row][k]);
                dsa_tc_mma84(c1, qa.x, qa.y, kb.x, kb.y);
            }
            if (nt > 2) {
                const uint2 qa = *(const uint2*)(&s_iq[2][a_row][k]);
                dsa_tc_mma84(c2, qa.x, qa.y, kb.x, kb.y);
            }
            if (nt > 3) {
                const uint2 qa = *(const uint2*)(&s_iq[3][a_row][k]);
                dsa_tc_mma84(c3, qa.x, qa.y, kb.x, kb.y);
            }
        }
        __syncwarp();

#pragma unroll
        for (int g = 0; g < 4; g++) {
            const int i0 = (g & 1) + ((g >> 1) << 2);
            const int i2 = i0 + 2;
            const int pp = kbase + base_col + i0;
            float s0 = dsa_tc_col_sum((c0[i0] > 0.0f ? w00 * c0[i0] : 0.0f) + (c0[i2] > 0.0f ? w02 * c0[i2] : 0.0f));
            if (writer && pp <= pos0 + t0) scores[(size_t)t0 * cap + pp] = s0;
            if (nt > 1) {
                float s1 = dsa_tc_col_sum((c1[i0] > 0.0f ? w10 * c1[i0] : 0.0f) + (c1[i2] > 0.0f ? w12 * c1[i2] : 0.0f));
                if (writer && pp <= pos0 + t0 + 1) scores[(size_t)(t0 + 1) * cap + pp] = s1;
            }
            if (nt > 2) {
                float s2 = dsa_tc_col_sum((c2[i0] > 0.0f ? w20 * c2[i0] : 0.0f) + (c2[i2] > 0.0f ? w22 * c2[i2] : 0.0f));
                if (writer && pp <= pos0 + t0 + 2) scores[(size_t)(t0 + 2) * cap + pp] = s2;
            }
            if (nt > 3) {
                float s3 = dsa_tc_col_sum((c3[i0] > 0.0f ? w30 * c3[i0] : 0.0f) + (c3[i2] > 0.0f ? w32 * c3[i2] : 0.0f));
                if (writer && pp <= pos0 + t0 + 3) scores[(size_t)(t0 + 3) * cap + pp] = s3;
            }
        }
    }
#else
    (void)iq; (void)iw; (void)ik_cache; (void)scores; (void)cr; (void)n; (void)cap; (void)ix_nh; (void)ix_hd;
#endif
}

__device__ __forceinline__ u32 dsa_order_key(float f) {
    const u32 b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Top-k selection per token `t` via order-keyed bisection (ties go to lower `p`).
// Sets `sel_cnt[t] = 0` when `pos + 1 <= topk` (meaning dense causal over `0..=pos`).
// Grid: (n, 1), Block: 256.
extern "C" __global__ void nc_dsa_indexer_select(const float* __restrict__ scores,
                                                 int* __restrict__ sel_pos, int* __restrict__ sel_cnt,
                                                 const int* __restrict__ cr, int n, int cap, int topk)
{
    PDL_PRO();
    const int pos0 = cr[0];
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x, NT = blockDim.x;
    const int npos = pos0 + t + 1;
    if (npos <= topk) {
        if (tid == 0) sel_cnt[t] = 0;
        return;
    }
    const float* sc = scores + (size_t)t * cap;
    int* out = sel_pos + (size_t)t * topk;

    __shared__ u32 hist[256];
    __shared__ u32 pick[2];
    __shared__ int pre[256];

    // The topk-th largest key, a byte at a time from the top: count the keys that still match the bytes
    // chosen so far by their next byte, then take the byte at which the count from the top reaches what
    // is still needed. Four passes over the scores where the bisection took 32, plus the one that counted
    // the keys above the threshold; the threshold and `need_eq` come out the same.
    u32 prefix = 0u, mask = 0u;
    int need = topk;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += NT) hist[i] = 0u;
        __syncthreads();
        for (int p = tid; p < npos; p += NT) {
            const u32 k = dsa_order_key(sc[p]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            u32 above = 0u;
            int d = 255;
            for (; d > 0; d--) {
                if (above + hist[d] >= (u32)need) break;
                above += hist[d];
            }
            pick[0] = (u32)d;
            pick[1] = above;
        }
        __syncthreads();
        prefix |= pick[0] << shift;
        mask |= 255u << shift;
        need -= (int)pick[1];
    }
    const u32 thresh = prefix;
    const int need_eq = need;

    const int per = (npos + NT - 1) / NT;
    const int a = tid * per, b = min(npos, a + per);
    int gt = 0, eq = 0;
    for (int p = a; p < b; p++) {
        const u32 k = dsa_order_key(sc[p]);
        gt += k > thresh;
        eq += k == thresh;
    }
    pre[tid] = eq;
    __syncthreads();
    for (int o = 1; o < NT; o <<= 1) {
        const int v = (tid >= o) ? pre[tid - o] : 0;
        __syncthreads();
        pre[tid] += v;
        __syncthreads();
    }
    const int eq_before = pre[tid] - eq;
    __syncthreads();
    const int mine = gt + max(0, min(eq, need_eq - eq_before));
    pre[tid] = mine;
    __syncthreads();
    for (int o = 1; o < NT; o <<= 1) {
        const int v = (tid >= o) ? pre[tid - o] : 0;
        __syncthreads();
        pre[tid] += v;
        __syncthreads();
    }
    int at = pre[tid] - mine;
    int eq_seen = eq_before;
    for (int p = a; p < b; p++) {
        const u32 k = dsa_order_key(sc[p]);
        bool take = (k > thresh);
        if (!take && k == thresh) {
            take = eq_seen < need_eq;
            eq_seen++;
        }
        if (take && at < topk) out[at++] = p;
    }
    if (tid == 0) sel_cnt[t] = topk;
}

// The same selection with a row's positions split over `nb` blocks, for long contexts: one block a row
// uses one of the card's processor groups, and its time grows with the context. Grid: (nb, n), Block: 256,
// nb <= 128. Launched in this order, each on the finished work of the one before:
//   nc_dsa_sel_hist, level 0..3  the histogram of the keys' next byte, as in nc_dsa_indexer_select
//   nc_dsa_sel_count             the threshold, and each block's keys above and equal to it
//   nc_dsa_sel_write             the chosen positions in rising order, and sel_cnt
// `ws` is a row's work space of DSA_WS ints, all zero before level 0: the four histograms, then the
// bytes chosen after each level (prefix, mask, need), then each block's two counts.
#define DSA_WS 1312
#define DSA_WS_STATE 1024
#define DSA_WS_PART 1040

// The byte chosen at one level from its finished histogram `hl`, by the 256 threads of a block: the
// highest byte with `need` or more keys at it or above (0 if there is none). `need` drops by the keys above it.
__device__ __forceinline__ void dsa_sel_pick(const u32* hl, int shift, u32* sfx, u32* pk, u32& prefix, u32& mask, int& need) {
    const int tid = threadIdx.x;
    sfx[tid] = hl[tid];
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const u32 v = (tid + o < 256) ? sfx[tid + o] : 0u;
        __syncthreads();
        sfx[tid] += v;
        __syncthreads();
    }
    const u32 mine = sfx[tid];
    const u32 next = (tid < 255) ? sfx[tid + 1] : 0u;
    if ((mine >= (u32)need || tid == 0) && next < (u32)need) {
        pk[0] = (u32)tid;
        pk[1] = next;
    }
    __syncthreads();
    prefix |= pk[0] << shift;
    mask |= 255u << shift;
    need -= (int)pk[1];
}

// The bytes chosen by the levels below `level` (0..4): those below `level - 1` as block 0 of the launch
// before left them in `ws`, and `level - 1` from its histogram. Block 0 leaves the result for the next launch.
__device__ __forceinline__ void dsa_sel_state(int* ws, int level, int topk, u32* sfx, u32* pk, u32& prefix, u32& mask, int& need) {
    prefix = 0u;
    mask = 0u;
    need = topk;
    if (level == 0) return;
    int* st = ws + DSA_WS_STATE;
    if (level > 1) {
        prefix = (u32)st[3 * (level - 1)];
        mask = (u32)st[3 * (level - 1) + 1];
        need = st[3 * (level - 1) + 2];
    }
    dsa_sel_pick((const u32*)ws + (level - 1) * 256, 24 - 8 * (level - 1), sfx, pk, prefix, mask, need);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        st[3 * level] = (int)prefix;
        st[3 * level + 1] = (int)mask;
        st[3 * level + 2] = need;
    }
}

// How many of `v` the threads before this one hold (256 threads, `pre` shared).
__device__ __forceinline__ int dsa_sel_before(int* pre, int v) {
    const int tid = threadIdx.x;
    pre[tid] = v;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const int w = (tid >= o) ? pre[tid - o] : 0;
        __syncthreads();
        pre[tid] += w;
        __syncthreads();
    }
    const int r = pre[tid] - v;
    __syncthreads();
    return r;
}

extern "C" __global__ void nc_dsa_sel_hist(const float* __restrict__ scores, int* __restrict__ ws_all,
                                           const int* __restrict__ cr, int n, int cap, int topk, int level, int nb)
{
    PDL_PRO();
    const int pos0 = cr[0];
    const int t = blockIdx.y;
    if (t >= n) return;
    const int npos = pos0 + t + 1;
    if (npos <= topk) return;
    const int tid = threadIdx.x;
    const float* sc = scores + (size_t)t * cap;
    int* ws = ws_all + (size_t)t * DSA_WS;

    __shared__ u32 sh[256];
    __shared__ u32 pk[2];
    u32 prefix, mask;
    int need;
    dsa_sel_state(ws, level, topk, sh, pk, prefix, mask, need);
    sh[tid] = 0u;
    __syncthreads();
    const int per = (npos + nb - 1) / nb;
    const int a = blockIdx.x * per, b = min(npos, a + per);
    const int shift = 24 - 8 * level;
    for (int p = a + tid; p < b; p += 256) {
        const u32 k = dsa_order_key(sc[p]);
        if ((k & mask) == prefix) atomicAdd(&sh[(k >> shift) & 255u], 1u);
    }
    __syncthreads();
    const u32 c = sh[tid];
    if (c) atomicAdd((u32*)ws + level * 256 + tid, c);
}

extern "C" __global__ void nc_dsa_sel_count(const float* __restrict__ scores, int* __restrict__ ws_all,
                                            const int* __restrict__ cr, int n, int cap, int topk, int nb)
{
    PDL_PRO();
    const int pos0 = cr[0];
    const int t = blockIdx.y;
    if (t >= n) return;
    const int npos = pos0 + t + 1;
    if (npos <= topk) return;
    const int tid = threadIdx.x;
    const float* sc = scores + (size_t)t * cap;
    int* ws = ws_all + (size_t)t * DSA_WS;

    __shared__ u32 sh[256];
    __shared__ u32 pk[2];
    __shared__ u32 cnt[2];
    u32 thresh, mask;
    int need_eq;
    dsa_sel_state(ws, 4, topk, sh, pk, thresh, mask, need_eq);
    if (tid == 0) {
        cnt[0] = 0u;
        cnt[1] = 0u;
    }
    __syncthreads();
    const int per = (npos + nb - 1) / nb;
    const int a = blockIdx.x * per, b = min(npos, a + per);
    u32 gt = 0u, eq = 0u;
    for (int p = a + tid; p < b; p += 256) {
        const u32 k = dsa_order_key(sc[p]);
        gt += k > thresh;
        eq += k == thresh;
    }
    atomicAdd(&cnt[0], gt);
    atomicAdd(&cnt[1], eq);
    __syncthreads();
    if (tid == 0) {
        int* part = ws + DSA_WS_PART + 2 * blockIdx.x;
        part[0] = (int)cnt[0];
        part[1] = (int)cnt[1];
    }
}

extern "C" __global__ void nc_dsa_sel_write(const float* __restrict__ scores, int* __restrict__ sel_pos,
                                            int* __restrict__ sel_cnt, const int* __restrict__ ws_all,
                                            const int* __restrict__ cr, int n, int cap, int topk, int nb)
{
    PDL_PRO();
    const int pos0 = cr[0];
    const int t = blockIdx.y;
    if (t >= n) return;
    const int tid = threadIdx.x, bx = blockIdx.x;
    const int npos = pos0 + t + 1;
    if (npos <= topk) {
        if (bx == 0 && tid == 0) sel_cnt[t] = 0;
        return;
    }
    const float* sc = scores + (size_t)t * cap;
    int* out = sel_pos + (size_t)t * topk;
    const int* ws = ws_all + (size_t)t * DSA_WS;
    const u32 thresh = (u32)ws[DSA_WS_STATE + 12];
    const int need_eq = ws[DSA_WS_STATE + 14];

    __shared__ int pre[256];
    __shared__ int base[2];

    // What the blocks before this one take: thread b works it out for block b.
    const int* part = ws + DSA_WS_PART;
    const int b_gt = (tid < nb) ? part[2 * tid] : 0;
    const int b_eq = (tid < nb) ? part[2 * tid + 1] : 0;
    const int b_eq_before = dsa_sel_before(pre, b_eq);
    const int b_take = b_gt + max(0, min(b_eq, need_eq - b_eq_before));
    const int b_at = dsa_sel_before(pre, b_take);
    if (tid == bx) {
        base[0] = b_eq_before;
        base[1] = b_at;
    }
    __syncthreads();
    const int eq0 = base[0], at0 = base[1];

    // This block's own positions, as in nc_dsa_indexer_select.
    const int per = (npos + nb - 1) / nb;
    const int a0 = bx * per, b0 = min(npos, a0 + per);
    const int sub = (max(0, b0 - a0) + 255) / 256;
    const int a = a0 + tid * sub, b = min(b0, a + sub);
    int gt = 0, eq = 0;
    for (int p = a; p < b; p++) {
        const u32 k = dsa_order_key(sc[p]);
        gt += k > thresh;
        eq += k == thresh;
    }
    const int eq_before = eq0 + dsa_sel_before(pre, eq);
    const int mine = gt + max(0, min(eq, need_eq - eq_before));
    int at = at0 + dsa_sel_before(pre, mine);
    int eq_seen = eq_before;
    for (int p = a; p < b; p++) {
        const u32 k = dsa_order_key(sc[p]);
        bool take = (k > thresh);
        if (!take && k == thresh) {
            take = eq_seen < need_eq;
            eq_seen++;
        }
        if (take && at < topk) out[at++] = p;
    }
    if (bx == 0 && tid == 0) sel_cnt[t] = topk;
}

// Warp-parallel Flash-Decoding MQA attention (NoPE, FP16 KV cache, FP32 accumulation).
// Zero __syncthreads() across KV loop: 8 warps split positions and merge once at the end.
// Compile define: -DMQA_HD=...
// Grid: (nh, n), Block: 256 (8 warps).
extern "C" __global__ void nc_dsa_attn(const float* __restrict__ q, const u16* __restrict__ k_cache,
                                       const u16* __restrict__ v_cache, const int* __restrict__ sel_pos,
                                       const int* __restrict__ sel_cnt,
                                       float* __restrict__ out_f32, u16* __restrict__ p0,
                                       u16* __restrict__ p1, u16* __restrict__ f16_out,
                                       const int* __restrict__ cr, int n, int nh, int kvh, int topk, int has_ix)
{
    PDL_PRO();
    const int pos0 = cr[0];
    const int h = blockIdx.x, t = blockIdx.y;
    if (h >= nh || t >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g_size = nh / max(kvh, 1);
    const int kv_h = h / g_size;
    const int kv_stride = kvh * MQA_HD;
    const float scale = rsqrtf((float)MQA_HD);

    const float* qh = q + ((size_t)t * nh + h) * MQA_HD;
    const int count = has_ix ? sel_cnt[t] : 0;
    const int len = (count > 0) ? count : (pos0 + t + 1);
    const int* pos_ptr = (count > 0) ? (sel_pos + (size_t)t * topk) : nullptr;

    __shared__ float sm_acc[8 * MQA_HD];
    __shared__ float sm_m[8], sm_l[8];

#if MQA_HD == 256
    const int d0 = lane * 8;
    const float4 q4a = *(const float4*)(qh + d0);
    const float4 q4b = *(const float4*)(qh + d0 + 4);
    const float qv[8] = {
        q4a.x * scale, q4a.y * scale, q4a.z * scale, q4a.w * scale,
        q4b.x * scale, q4b.y * scale, q4b.z * scale, q4b.w * scale
    };
    float acc_w[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_w = -1e38f;
    float l_w = 0.0f;

    for (int i = warp; i < len; i += 8) {
        const int p = pos_ptr ? pos_ptr[i] : i;
        const size_t kv_off = (size_t)p * kv_stride + (size_t)kv_h * 256;
        const uint4 uk = *(const uint4*)(k_cache + kv_off + d0);
        float dot = qv[0] * h2f((u16)(uk.x & 0xFFFFu)) + qv[1] * h2f((u16)(uk.x >> 16));
        dot = fmaf(qv[2], h2f((u16)(uk.y & 0xFFFFu)), dot);
        dot = fmaf(qv[3], h2f((u16)(uk.y >> 16)), dot);
        dot = fmaf(qv[4], h2f((u16)(uk.z & 0xFFFFu)), dot);
        dot = fmaf(qv[5], h2f((u16)(uk.z >> 16)), dot);
        dot = fmaf(qv[6], h2f((u16)(uk.w & 0xFFFFu)), dot);
        dot = fmaf(qv[7], h2f((u16)(uk.w >> 16)), dot);
        dot = warp_sum(dot);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (l_w == 0.0f) ? 0.0f : expf(m_w - m_new);
        const float w = expf(dot - m_new);
        m_w = m_new;
        l_w = l_w * alpha + w;

        const uint4 uv = *(const uint4*)(v_cache + kv_off + d0);
        acc_w[0] = fmaf(w, h2f((u16)(uv.x & 0xFFFFu)), acc_w[0] * alpha);
        acc_w[1] = fmaf(w, h2f((u16)(uv.x >> 16)),     acc_w[1] * alpha);
        acc_w[2] = fmaf(w, h2f((u16)(uv.y & 0xFFFFu)), acc_w[2] * alpha);
        acc_w[3] = fmaf(w, h2f((u16)(uv.y >> 16)),     acc_w[3] * alpha);
        acc_w[4] = fmaf(w, h2f((u16)(uv.z & 0xFFFFu)), acc_w[4] * alpha);
        acc_w[5] = fmaf(w, h2f((u16)(uv.z >> 16)),     acc_w[5] * alpha);
        acc_w[6] = fmaf(w, h2f((u16)(uv.w & 0xFFFFu)), acc_w[6] * alpha);
        acc_w[7] = fmaf(w, h2f((u16)(uv.w >> 16)),     acc_w[7] * alpha);
    }

    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
#pragma unroll
    for (int c = 0; c < 8; c++) sm_acc[(size_t)warp * 256 + d0 + c] = acc_w[c];
    __syncthreads();

    float m_all = -1e38f;
    for (int w = 0; w < 8; w++) {
        if (sm_l[w] > 0.0f) m_all = fmaxf(m_all, sm_m[w]);
    }
    float l_all = 0.0f;
    float num = 0.0f;
    for (int w = 0; w < 8; w++) {
        if (sm_l[w] > 0.0f) {
            const float sc = expf(sm_m[w] - m_all);
            l_all = fmaf(sm_l[w], sc, l_all);
            num = fmaf(sm_acc[(size_t)w * 256 + tid], sc, num);
        }
    }
    const float o = (l_all > 0.0f) ? (num / l_all) : 0.0f;
    const size_t at = ((size_t)t * nh + h) * 256 + tid;
    if (out_f32) out_f32[at] = o;
    if (p0) put2(p0, p1, at, o);
    if (f16_out) f16_out[at] = f2h(o);
#else
    constexpr int ELEMS = (MQA_HD + 31) / 32;
    float qv[ELEMS];
    float acc_w[ELEMS];
#pragma unroll
    for (int c = 0; c < ELEMS; c++) {
        const int d = lane + c * 32;
        qv[c] = (d < MQA_HD) ? (qh[d] * scale) : 0.0f;
        acc_w[c] = 0.0f;
    }
    float m_w = -1e38f;
    float l_w = 0.0f;

    for (int i = warp; i < len; i += 8) {
        const int p = pos_ptr ? pos_ptr[i] : i;
        const size_t kv_off = (size_t)p * kv_stride + (size_t)kv_h * MQA_HD;
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < ELEMS; c++) {
            const int d = lane + c * 32;
            if (d < MQA_HD) dot = fmaf(qv[c], h2f(k_cache[kv_off + d]), dot);
        }
        dot = warp_sum(dot);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (l_w == 0.0f) ? 0.0f : expf(m_w - m_new);
        const float w = expf(dot - m_new);
        m_w = m_new;
        l_w = l_w * alpha + w;
#pragma unroll
        for (int c = 0; c < ELEMS; c++) {
            const int d = lane + c * 32;
            if (d < MQA_HD) acc_w[c] = fmaf(w, h2f(v_cache[kv_off + d]), acc_w[c] * alpha);
        }
    }

    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
#pragma unroll
    for (int c = 0; c < ELEMS; c++) {
        const int d = lane + c * 32;
        if (d < MQA_HD) sm_acc[(size_t)warp * MQA_HD + d] = acc_w[c];
    }
    __syncthreads();

    float m_all = -1e38f;
    for (int w = 0; w < 8; w++) {
        if (sm_l[w] > 0.0f) m_all = fmaxf(m_all, sm_m[w]);
    }
    float l_all = 0.0f;
    for (int w = 0; w < 8; w++) {
        if (sm_l[w] > 0.0f) l_all = fmaf(sm_l[w], expf(sm_m[w] - m_all), l_all);
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    for (int d = tid; d < MQA_HD; d += blockDim.x) {
        float num = 0.0f;
        for (int w = 0; w < 8; w++) {
            if (sm_l[w] > 0.0f) num = fmaf(sm_acc[(size_t)w * MQA_HD + d], expf(sm_m[w] - m_all), num);
        }
        const float o = num * inv_l;
        const size_t at = ((size_t)t * nh + h) * MQA_HD + d;
        if (out_f32) out_f32[at] = o;
        if (p0) put2(p0, p1, at, o);
        if (f16_out) f16_out[at] = f2h(o);
    }
#endif
}

// `nc_dsa_attn` for blocks of a prompt: a block takes four heads of a token, which read the same keys and values, and so
// reads each of these once; every head's sums are taken in the same order and come out the same to the bit. Heads of 256,
// nh / kvh a multiple of four. Grid: (nh / 4, n), Block: 256 (8 warps).
extern "C" __global__ void nc_dsa_attn4(const float* __restrict__ q, const u16* __restrict__ k_cache,
                                        const u16* __restrict__ v_cache, const int* __restrict__ sel_pos,
                                        const int* __restrict__ sel_cnt, u16* __restrict__ f16_out,
                                        const int* __restrict__ cr, int n, int nh, int kvh, int topk, int has_ix)
{
    PDL_PRO();
#if MQA_HD == 256
    constexpr int HG = 4;
    const int pos0 = cr[0];
    const int h0 = blockIdx.x * HG, t = blockIdx.y;
    if (h0 >= nh || t >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int kv_h = h0 / (nh / max(kvh, 1));
    const int kv_stride = kvh * MQA_HD;
    const float scale = rsqrtf((float)MQA_HD);

    const int count = has_ix ? sel_cnt[t] : 0;
    const int len = (count > 0) ? count : (pos0 + t + 1);
    const int* pos_ptr = (count > 0) ? (sel_pos + (size_t)t * topk) : nullptr;

    __shared__ float sm_acc[8 * MQA_HD];
    __shared__ float sm_m[HG][8], sm_l[HG][8];

    const int d0 = lane * 8;
    float qv[HG][8], acc_w[HG][8], m_w[HG], l_w[HG];
#pragma unroll
    for (int g = 0; g < HG; g++) {
        const float* qh = q + ((size_t)t * nh + h0 + g) * MQA_HD + d0;
        const float4 a = *(const float4*)qh, b = *(const float4*)(qh + 4);
        qv[g][0] = a.x * scale; qv[g][1] = a.y * scale; qv[g][2] = a.z * scale; qv[g][3] = a.w * scale;
        qv[g][4] = b.x * scale; qv[g][5] = b.y * scale; qv[g][6] = b.z * scale; qv[g][7] = b.w * scale;
#pragma unroll
        for (int c = 0; c < 8; c++) acc_w[g][c] = 0.0f;
        m_w[g] = -1e38f;
        l_w[g] = 0.0f;
    }

    for (int i = warp; i < len; i += 8) {
        const int p = pos_ptr ? pos_ptr[i] : i;
        const size_t kv_off = (size_t)p * kv_stride + (size_t)kv_h * 256;
        const uint4 uk = *(const uint4*)(k_cache + kv_off + d0);
        const uint4 uv = *(const uint4*)(v_cache + kv_off + d0);
        const float kf[8] = {
            h2f((u16)(uk.x & 0xFFFFu)), h2f((u16)(uk.x >> 16)), h2f((u16)(uk.y & 0xFFFFu)), h2f((u16)(uk.y >> 16)),
            h2f((u16)(uk.z & 0xFFFFu)), h2f((u16)(uk.z >> 16)), h2f((u16)(uk.w & 0xFFFFu)), h2f((u16)(uk.w >> 16))
        };
        const float vf[8] = {
            h2f((u16)(uv.x & 0xFFFFu)), h2f((u16)(uv.x >> 16)), h2f((u16)(uv.y & 0xFFFFu)), h2f((u16)(uv.y >> 16)),
            h2f((u16)(uv.z & 0xFFFFu)), h2f((u16)(uv.z >> 16)), h2f((u16)(uv.w & 0xFFFFu)), h2f((u16)(uv.w >> 16))
        };
#pragma unroll
        for (int g = 0; g < HG; g++) {
            float dot = qv[g][0] * kf[0] + qv[g][1] * kf[1];
#pragma unroll
            for (int c = 2; c < 8; c++) dot = fmaf(qv[g][c], kf[c], dot);
            dot = warp_sum(dot);
            const float m_new = fmaxf(m_w[g], dot);
            const float alpha = (l_w[g] == 0.0f) ? 0.0f : expf(m_w[g] - m_new);
            const float w = expf(dot - m_new);
            m_w[g] = m_new;
            l_w[g] = l_w[g] * alpha + w;
#pragma unroll
            for (int c = 0; c < 8; c++) acc_w[g][c] = fmaf(w, vf[c], acc_w[g][c] * alpha);
        }
    }

    if (lane == 0) {
        for (int g = 0; g < HG; g++) {
            sm_m[g][warp] = m_w[g];
            sm_l[g][warp] = l_w[g];
        }
    }
#pragma unroll
    for (int g = 0; g < HG; g++) {
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 8; c++) sm_acc[(size_t)warp * 256 + d0 + c] = acc_w[g][c];
        __syncthreads();
        float m_all = -1e38f;
        for (int w = 0; w < 8; w++) {
            if (sm_l[g][w] > 0.0f) m_all = fmaxf(m_all, sm_m[g][w]);
        }
        float l_all = 0.0f, num = 0.0f;
        for (int w = 0; w < 8; w++) {
            if (sm_l[g][w] > 0.0f) {
                const float sc = expf(sm_m[g][w] - m_all);
                l_all = fmaf(sm_l[g][w], sc, l_all);
                num = fmaf(sm_acc[(size_t)w * 256 + tid], sc, num);
            }
        }
        const float o = (l_all > 0.0f) ? (num / l_all) : 0.0f;
        f16_out[((size_t)t * nh + h0 + g) * 256 + tid] = f2h(o);
    }
#endif
}

// The keys and values that tokens t0..t0 + n of a block attend to, side by side for a matrix product: token t's i-th at
// row [t][i] of `gk` and `gv`. Heads of 256, one head of keys. Grid: (topk / 8, n), Block: 256.
extern "C" __global__ void nc_dsa_take(const u16* __restrict__ k_cache, const u16* __restrict__ v_cache,
                                       const int* __restrict__ sel_pos, const int* __restrict__ sel_cnt,
                                       const int* __restrict__ cr, u16* __restrict__ gk, u16* __restrict__ gv,
                                       int t0, int topk, int has_ix)
{
    PDL_PRO();
    const int t = blockIdx.y, i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int count = has_ix ? sel_cnt[t0 + t] : 0, len = count > 0 ? count : cr[0] + t0 + t + 1;
    if (i >= len || i >= topk) return;
    const size_t p = count > 0 ? sel_pos[(size_t)(t0 + t) * topk + i] : i, at = ((size_t)t * topk + i) * 256 + lane * 8;
    *(uint4*)(gk + at) = *(const uint4*)(k_cache + p * 256 + lane * 8);
    *(uint4*)(gv + at) = *(const uint4*)(v_cache + p * 256 + lane * 8);
}

// The index's scores of `n` tokens at the `np` positions from `p0` on, from the products of their heads with the keys there
// (s[token][head][position]): the positive ones times the heads' weights, as nc_dsa_indexer_score sums them.
// Grid: (np.div_ceil(256), n), Block: 256.
extern "C" __global__ void nc_dsa_index_sum(const float* __restrict__ s, const float* __restrict__ iw,
                                            float* __restrict__ scores, int n, int p0, int np, int cap, int nh)
{
    PDL_PRO();
    const int t = blockIdx.y, p = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n || p >= np) return;
    const float* st = s + (size_t)t * nh * np + p;
    const float* w = iw + (size_t)t * nh;
    float total = 0.0f;
    for (int h = 0; h < nh; h++) {
        const float dot = st[(size_t)h * np];
        if (dot > 0.0f) total = fmaf(w[h], dot, total);
    }
    scores[(size_t)t * cap + p0 + p] = total;
}

// Softmax of each head's scores over its token's keys, as f16. Grid: (nh, n), Block: 256.
extern "C" __global__ void nc_dsa_weights(const float* __restrict__ sc, const int* __restrict__ sel_cnt, const int* __restrict__ cr,
                                          u16* __restrict__ w, int t0, int nh, int topk, int has_ix)
{
    PDL_PRO();
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int count = has_ix ? sel_cnt[t0 + t] : 0, len = min(topk, count > 0 ? count : cr[0] + t0 + t + 1);
    const float* s = sc + ((size_t)t * nh + h) * topk;
    u16* o = w + ((size_t)t * nh + h) * topk;
    __shared__ float red[8];
    float m = -1e38f;
    for (int i = tid; i < len; i += 256) m = fmaxf(m, s[i]);
#pragma unroll
    for (int b = 16; b > 0; b >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, b));
    if (lane == 0) red[warp] = m;
    __syncthreads();
#pragma unroll
    for (int b = 0; b < 8; b++) m = fmaxf(m, red[b]);
    __syncthreads();
    float l = 0.0f;
    for (int i = tid; i < len; i += 256) l += expf(s[i] - m);
    l = warp_sum(l);
    if (lane == 0) red[warp] = l;
    __syncthreads();
    l = 0.0f;
#pragma unroll
    for (int b = 0; b < 8; b++) l += red[b];
    const float inv = 1.0f / l;
    for (int i = tid; i < topk; i += 256) o[i] = i < len ? f2h(expf(s[i] - m) * inv) : (u16)0;
}

// f32 to f16. Grid: (total.div_ceil(256), 1), Block: 256.
extern "C" __global__ void nc_to_half(const float* __restrict__ src, u16* __restrict__ out, size_t total)
{
    PDL_PRO();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = f2h(src[i]);
}

// The rows' ladders of a matrix (first rung and step, f16 pairs in the file) as the kernels take them. Grid:
// (rows.div_ceil(256), 1), Block: 256.
extern "C" __global__ void nc_span_ladder(const u16* __restrict__ from, float2* __restrict__ lad, int rows)
{
    PDL_PRO();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) lad[r] = make_float2(h2f(from[2 * r]), h2f(from[2 * r + 1]));
}

// Each lane owns a contiguous range, in increasing expert order. Only the score
// needs a reduction: the first matching lane also owns the lowest id on ties.
// NaN scores have already been replaced. Empty ranges follow every real one.
__device__ __forceinline__ int nc_best_lane(float v) {
    float best = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(FULL, best, o));
    return __ffs(__ballot_sync(FULL, v == best)) - 1;
}

// Sigmoid router + bias (logit or score space) + top-k + normalize * routed_scale.
// Optionally populates decode `w1_act` and `w2_act` HyJob tables (when `w1_act != 0`).
// Grid: (n, 1), Block: 256.
extern "C" __global__ void nc_router_topk_jobs(const float* __restrict__ logits, const float* __restrict__ bias,
                                               const HyJob* __restrict__ w1_tab, const HyJob* __restrict__ w2_tab,
                                               int* __restrict__ pidx, float* __restrict__ pwt,
                                               HyJob* __restrict__ w1_act, HyJob* __restrict__ w2_act,
                                               u64 qp0_base, u64 qp1_base, u64 y2_base,
                                               int n, int E, int top_k, float routed_scale,
                                               int bias_in_score, int lat_dim, int exp_dim,
                                               int bpj_w1, int bpj_w2, float clamp_scale)
{
    PDL_PRO();
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;

    const float* lg = logits + (size_t)t * E;
    __shared__ float sig_v[1024];
    __shared__ float sel_v[1024];
    __shared__ float w_best[8];
    __shared__ int e_best[8];
    __shared__ int chosen_e[16];
    __shared__ float chosen_w[16];

    for (int e = tid; e < E; e += blockDim.x) {
        const float l = lg[e];
        const float s = sigmoidf(l);
        const float safe_s = isnan(s) ? 0.0f : s;
        const float raw_sel = bias_in_score ? (safe_s + bias[e]) : (l + bias[e]);
        sig_v[e] = safe_s;
        sel_v[e] = isnan(raw_sel) ? -1e37f : raw_sel;
    }
    __syncthreads();

    const int width = (E + 255) >> 8;
    const int begin = tid * width, end = min(begin + width, E);
    const float empty = -__int_as_float(0x7f800000u);
    for (int p = 0; p < top_k; p++) {
        int best_e = begin;
        float best_sel = begin < E ? sel_v[begin] : empty;
        for (int e = begin + 1; e < end; e++) {
            if (sel_v[e] > best_sel) {
                best_sel = sel_v[e];
                best_e = e;
            }
        }
        const int winner = nc_best_lane(best_sel);
        if (lane == winner) {
            w_best[warp] = best_sel;
            e_best[warp] = best_e;
        }
        __syncthreads();
        if (warp == 0) {
            const int w = nc_best_lane(lane < nw ? w_best[lane] : empty);
            if (lane == 0) {
                int be = e_best[w];
                if (be < 0 || be >= E) be = p % E;
                chosen_e[p] = be;
                chosen_w[p] = sig_v[be];
                sel_v[be] = -1e38f;
            }
        }
        __syncthreads();
    }

    if (tid < top_k) {
        float wsum = 0.0f;
        for (int p = 0; p < top_k; p++) wsum += chosen_w[p];
        const float inv = (1.0f / fmaxf(wsum, 1e-20f)) * routed_scale;
        const int idx = t * top_k + tid;
        int e = chosen_e[tid];
        if (e < 0 || e >= E) e = tid % E;
        pidx[idx] = e;
        pwt[idx] = chosen_w[tid] * inv;

        if (w1_act) {
            HyJob j1 = w1_tab[e];
            j1.blk0 = idx * bpj_w1;
            if (j1.rows > 0) {
                j1.kind |= 0x8000;
                j1.lim = clamp_scale;
                j1.y = qp0_base + (u64)idx * exp_dim * 2;
                j1.res = qp1_base + (u64)idx * exp_dim * 2;
                j1.ystride = exp_dim;
                j1.xoff = t * lat_dim;
                j1.nr = 1;
            }
            w1_act[idx] = j1;

            HyJob j2 = w2_tab[e];
            j2.blk0 = idx * bpj_w2;
            if (j2.rows > 0) {
                j2.y = y2_base + (u64)idx * lat_dim * 4;
                j2.res = 0;
                j2.ystride = lat_dim;
                j2.xoff = idx * exp_dim;
                j2.nr = 1;
            }
            w2_act[idx] = j2;
        }
    }
}

// Group `nk = n * top_k` expert picks by expert ID (chunked up to `rmax` rows per job)
// for NemoChonk prefill MoE (`w1` linear -> clamped_relu2 -> `w2` linear).
// Grid: (1, 1), Block: 1024 (supports E <= 1024).
extern "C" __global__ void __launch_bounds__(1024) nc_moe_group(
    const int* __restrict__ pidx, int nk, int k, int E, int rmax, int jmax,
    const HyJob* __restrict__ w1_tab, const HyJob* __restrict__ w2_tab,
    HyJob* __restrict__ w1_act, HyJob* __restrict__ w2_act,
    int* __restrict__ pos, int* __restrict__ src,
    u64 y1_base, u64 ys_base, int lat_dim, int exp_dim, int bpj_w1, int bpj_w2)
{
    PDL_PRO();
    __shared__ int cnt[1024], off[1024], jb0[1024];
    __shared__ int njobs;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    for (int e = warp; e < E; e += NW) {
        int c = 0;
        for (int base = 0; base < nk; base += 32) {
            const int i = base + lane;
            c += __popc(__ballot_sync(FULL, i < nk && pidx[i] == e));
        }
        if (lane == 0) cnt[e] = c;
    }
    __syncthreads();
    if (tid == 0) {
        int o = 0, j = 0;
        for (int e = 0; e < E; e++) {
            off[e] = o;
            jb0[e] = j;
            o += cnt[e];
            j += (cnt[e] + rmax - 1) / rmax;
        }
        njobs = min(j, jmax);
    }
    __syncthreads();
    for (int e = warp; e < E; e += NW) {
        int p = off[e];
        for (int base = 0; base < nk; base += 32) {
            const int i = base + lane;
            const bool m = i < nk && pidx[i] == e;
            const unsigned b = __ballot_sync(FULL, m);
            if (m) {
                const int q = p + __popc(b & ((1u << lane) - 1u));
                pos[i] = q;
                src[q] = i / k;
            }
            p += __popc(b);
        }
    }
    for (int e = tid; e < E; e += blockDim.x) {
        const int c = cnt[e];
        for (int ps = 0; ps * rmax < c; ps++) {
            const int j = jb0[e] + ps;
            if (j >= jmax) break;
            const int r0 = off[e] + ps * rmax, nr = min(rmax, c - ps * rmax);
            HyJob j1 = w1_tab[e];
            j1.blk0 = j * bpj_w1;
            if (j1.rows > 0) {
                j1.y = y1_base + (u64)r0 * exp_dim * 4;
                j1.res = 0;
                j1.ystride = exp_dim;
                j1.xoff = r0 * lat_dim;
                j1.nr = nr;
            }
            HyJob j2 = w2_tab[e];
            j2.blk0 = j * bpj_w2;
            if (j2.rows > 0) {
                j2.y = ys_base + (u64)r0 * lat_dim * 4;
                j2.res = 0;
                j2.ystride = lat_dim;
                j2.xoff = r0 * exp_dim;
                j2.nr = nr;
            }
            w1_act[j] = j1;
            w2_act[j] = j2;
        }
    }
    for (int j = njobs + tid; j < jmax; j += blockDim.x) {
        HyJob j1 = w1_tab[0], j2 = w2_tab[0];
        j1.rows = 0;
        j2.rows = 0;
        j1.blk0 = j * bpj_w1;
        j2.blk0 = j * bpj_w2;
        j1.nr = 0;
        j2.nr = 0;
        w1_act[j] = j1;
        w2_act[j] = j2;
    }
}

// Group `nk = n * top_k` expert picks by expert ID (chunked up to `rmax` rows per job)
// for NemoChonk small-batch / speculative MoE (`w1` fused 0x8000 clamped_relu2 -> dual bf16 planes -> `w2`).
// `qsc_base`: 0, or where `w1` leaves the scales of its output as FP16 planes (`nc_q4_body`).
// Grid: (1, 1), a thread a pick (at most 1024), rounded up to whole warps.
// For WMMA, src[0] returns the number of jobs on this card, not a list of source indices.
extern "C" __global__ void __launch_bounds__(1024) nc_moe_group_relu2(
    const int* __restrict__ pidx, int nk, int k, int E, int rmax, int jmax,
    const HyJob* __restrict__ w1_tab, const HyJob* __restrict__ w2_tab,
    HyJob* __restrict__ w1_act, HyJob* __restrict__ w2_act,
    int* __restrict__ pos, int* __restrict__ src,
    u64 qp0_base, u64 qp1_base, u64 y2_base, u64 qsc_base,
    int lat_dim, int exp_dim, int bpj_w1, int bpj_w2, float clamp_scale)
{
    PDL_PRO();
    __shared__ int key[1024], head[1024];
    __shared__ u8 token[1024];
    const int i = threadIdx.x;
    if (i < nk) {
        const int e = pidx[i];
        key[i] = (e >= 0 && e < E) ? e : -1;
        if (!qsc_base) head[i] = 0;
    }
    __syncthreads();
    const int e = i < nk ? key[i] : -1;
    int less = 0, before = 0, all = 0;
    if (e >= 0) {
        for (int q = 0; q < nk; q++) {
            const int o = key[q];
            less += (o >= 0 && o < e);
            all += (o == e);
            before += (o == e && q < i);
        }
        const int at = less + before;
        pos[i] = at;
        // All cards retain the same sorted output positions. Only the Volta
        // first projection indexes the original token rows instead of copies.
        if (qsc_base) {
            token[at] = (u8)(i / k);
        } else {
            src[at] = i / k;
            head[at] = (before % rmax) == 0;
        }
    }
    int njobs = 0, j = 0;
    const int r0 = less + before;
    bool starts = e >= 0 && (before % rmax) == 0;
    if (qsc_base) {
        // Keep r0 global (peer writes and host misses share y2). Only the list
        // of jobs is local, in pick order. W1 and W2 always move together.
        starts = starts && w1_tab[e].rows > 0;
        const int lane = i & 31;
        const unsigned mask = __ballot_sync(FULL, starts);
        if (lane == 0) head[i >> 5] = __popc(mask);
        j = __popc(mask & ((1u << lane) - 1u));
    }
    __syncthreads();
    const int end = qsc_base ? (int)blockDim.x >> 5 : nk;
    const int rank = qsc_base ? i >> 5 : r0;
    for (int q = 0; q < end; q++) {
        njobs += head[q];
        if (q < rank) j += head[q];
    }
    if (qsc_base && i == 0) src[0] = min(njobs, jmax);
    if (starts && j < jmax) {
        const int nr = min(rmax, all - before);
        HyJob j1 = w1_tab[e];
        j1.blk0 = j * bpj_w1;
        if (j1.rows > 0) {
            j1.kind |= 0x8000;
            j1.lim = clamp_scale;
            j1.y = qp0_base + (u64)r0 * exp_dim * 2;
            j1.res = qp1_base + (u64)r0 * exp_dim * 2;
            j1.ocf = qsc_base ? qsc_base + (u64)r0 * (exp_dim >> 5) * 4 : 0;
            j1.ystride = exp_dim;
            if (qsc_base) {
                // At most 4 rows per WMMA job, at most 16 source tokens.
                unsigned ids = 0;
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    if (t < nr) ids |= (unsigned)token[r0 + t] << (8 * t);
                j1.xoff = (int)ids;
            } else {
                j1.xoff = r0 * lat_dim;
            }
            j1.nr = nr;
        }
        HyJob j2 = w2_tab[e];
        j2.blk0 = j * bpj_w2;
        if (j2.rows > 0) {
            j2.y = y2_base + (u64)r0 * lat_dim * 4;
            j2.res = 0;
            j2.ystride = lat_dim;
            j2.xoff = r0 * exp_dim;
            j2.nr = nr;
        }
        w1_act[j] = j1;
        w2_act[j] = j2;
    }
    if (qsc_base) return; // WMMA stops at src[0], even when a card has no work.
    for (int q = njobs + i; q < jmax; q += blockDim.x) {
        HyJob j1 = w1_tab[0], j2 = w2_tab[0];
        j1.rows = 0;
        j2.rows = 0;
        j1.blk0 = q * bpj_w1;
        j2.blk0 = q * bpj_w2;
        j1.nr = 0;
        j2.nr = 0;
        w1_act[q] = j1;
        w2_act[q] = j2;
    }
}

// Softmax share of each row's pick. Grid: (n, 1), Block: 1024.
extern "C" __global__ void __launch_bounds__(1024) nc_pick_chance(
    const float* __restrict__ row, const unsigned int* __restrict__ ids, float* __restrict__ out, int vocab)
{
    PDL_PRO();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    const int r = blockIdx.x;
    row += (size_t)r * vocab;
    const float best = row[ids[r]];
    float sum = 0.0f;
    // Several loads in flight, but exactly the same sequence of FP32 adds per lane.
    const int stride = blockDim.x;
    int i = tid;
    for (; i < vocab - 3 * stride; i += 4 * stride) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = row[i + j * stride];
#pragma unroll
        for (int j = 0; j < 4; ++j) sum += expf(v[j] - best);
    }
    for (; i < vocab; i += stride) sum += expf(row[i] - best);
    sum = warp_sum(sum);
    __shared__ float red[32];
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float all = warp_sum(lane < nw ? red[lane] : 0.0f);
        if (lane == 0) out[r] = 1.0f / fmaxf(all, 1.0f);
    }
}

// Ignore NaNs, prefer the lowest index on ties (including -infinity), and
// preserve the sentinel across partial results until the very last reduction.
__device__ __forceinline__ void nc_argmax_block(float best_v, int best_i, int2* partial, u32* result)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(FULL, best_v, o);
        const int oi = __shfl_xor_sync(FULL, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sm_v[32];
    __shared__ int sm_i[32];
    if (lane == 0) {
        sm_v[warp] = best_v;
        sm_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < nw) ? sm_v[lane] : -__int_as_float(0x7f800000u);
        int bi = (lane < nw) ? sm_i[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(FULL, bv, o);
            const int oi = __shfl_xor_sync(FULL, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            if (partial) *partial = make_int2(__float_as_int(bv), bi);
            else *result = (u32)(bi == 0x7fffffff ? 0 : bi);
        }
    }
}

// One block of 256 threads per 2048 logits. The last tile may be short.
extern "C" __global__ void nc_argmax_parts(const float* __restrict__ logits, int2* __restrict__ parts, int vocab)
{
    PDL_PRO();
    const float* row = logits + (size_t)blockIdx.y * vocab;
    const int base = blockIdx.x * 2048 + threadIdx.x;
    float best_v = -__int_as_float(0x7f800000u);
    int best_i = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = base + j * 256;
        if (i < vocab) {
            const float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    nc_argmax_block(best_v, best_i, parts + (size_t)blockIdx.y * gridDim.x + blockIdx.x, nullptr);
}

// Adjacent lanes read adjacent (score bits, index) pairs, not scattered logits.
extern "C" __global__ void nc_argmax_finish(const int2* __restrict__ parts, u32* __restrict__ ids, int count)
{
    PDL_PRO();
    const int r = blockIdx.x;
    float best_v = -__int_as_float(0x7f800000u);
    int best_i = 0x7fffffff;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int2 p = parts[(size_t)r * count + i];
        const float v = __int_as_float(p.x);
        if (v > best_v || (v == best_v && p.y < best_i)) {
            best_v = v;
            best_i = p.y;
        }
    }
    nc_argmax_block(best_v, best_i, nullptr, ids + r);
}

// Device-side greedy argmax across `n` logit rows with lowest-index tiebreak.
// Grid: (n, 1), Block: 1024.
extern "C" __global__ void __launch_bounds__(1024) nc_argmax_rows(
    const float* __restrict__ logits, unsigned int* __restrict__ out_ids, int n, int vocab)
{
    PDL_PRO();
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)t * vocab;
    float best_v = -__int_as_float(0x7f800000u);
    int best_i = 0x7fffffff;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    nc_argmax_block(best_v, best_i, nullptr, out_ids + t);
}

// Gather `[n, lat_dim]` floats (converting to dual bf16 planes `[nk, lat_dim]`) in grouped order `src[q]`.
extern "C" __global__ void nc_moe_gather_planes(const float* __restrict__ lat, const int* __restrict__ src,
                                                u16* __restrict__ p0, u16* __restrict__ p1,
                                                int nk, int lat_dim)
{
    PDL_PRO();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)nk * lat_dim) return;
    const int q = (int)(idx / lat_dim), d = (int)(idx % lat_dim);
    const int t = src[q];
    put2(p0, p1, idx, lat[(size_t)t * lat_dim + d]);
}

// Combine expert outputs (`ys[pos[t*k+p]] * pwt[t*k+p]`, or sequential when `pos == 0`) + optional
// `extra_acc[t, lat_dim]` (for Tier-3 CPU overflow), then apply `routed_expert_norm` and write
// planes/f16 for `m.up`.
// Grid: (n, 1), Block: 256.
extern "C" __global__ void nc_moe_combine_norm(const float* __restrict__ ys, const int* __restrict__ pos,
                                               const float* __restrict__ pwt, const float* __restrict__ extra_acc,
                                               const float* __restrict__ norm_w, float eps,
                                               float* __restrict__ out_f32, u16* __restrict__ p0,
                                               u16* __restrict__ p1, u16* __restrict__ f16_out,
                                               int n, int top_k, int lat_dim)
{
    PDL_PRO();
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    __shared__ int s_pos[16];
    __shared__ float s_wt[16];
    __shared__ float red[8];
    if (tid < top_k) {
        const int idx = t * top_k + tid;
        s_pos[tid] = pos ? pos[idx] : idx;
        s_wt[tid] = pwt[idx];
    }
    __syncthreads();

    float vals[8];
    float ss = 0.0f;
    for (int d = tid, k = 0; d < lat_dim; d += blockDim.x, k++) {
        float acc = extra_acc ? extra_acc[(size_t)t * lat_dim + d] : 0.0f;
        for (int p = 0; p < top_k; p++) {
            acc = fmaf(s_wt[p], ys[(size_t)s_pos[p] * lat_dim + d], acc);
        }
        out_f32[(size_t)t * lat_dim + d] = acc;
        if (k < 8) vals[k] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) red[0] = rsqrtf(tot / (float)lat_dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int d = tid, k = 0; d < lat_dim; d += blockDim.x, k++) {
        const size_t at = (size_t)t * lat_dim + d;
        const float raw = (k < 8) ? vals[k] : out_f32[at];
        const float y = raw * inv * norm_w[d];
        out_f32[at] = y;
        if (p0) put2(p0, p1, at, y);
        if (f16_out) f16_out[at] = f2h(y);
    }
}

// q4tp tiles (row tiles [tile0, tile0 + nt)) as f16 rows, W holding those rows only: a group's 16 rows of 32 are put in
// order first, so a warp writes whole runs of 64 bytes where `hy_expand_pr` writes scattered words of four.
// Grid: ((nt * cols).div_ceil(256), 1), Block: 256.
extern "C" __global__ void nc_expand(const uint2* __restrict__ T, const u8* __restrict__ Cc, const float2* __restrict__ lad,
                                     u16* __restrict__ W, int rows, int cols, int tile0, int nt)
{
    PDL_PRO();
    const int gpr = cols >> 5;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)nt * gpr * 32) return;
    const int w = threadIdx.x >> 5, lane = (int)(idx & 31), gid = lane >> 2, tig = lane & 3;
    const int bt = (int)((idx >> 5) / gpr), g = (int)((idx >> 5) % gpr);
    const size_t tg = (size_t)(tile0 + bt) * gpr + g;
    __shared__ uint4 sm[8][16][4];
    u32* const sw = (u32*)sm[w];
    const uint2 X = T[tg * 32 + lane];
    const int ra = (tile0 + bt) * 16 + gid, rb = ra + 8;
    const float sa = ra < rows ? exp2f(fmaf((float)Cc[tg * 16 + gid], lad[ra].y, lad[ra].x)) : 0.0f;
    const float sb = rb < rows ? exp2f(fmaf((float)Cc[tg * 16 + gid + 8], lad[rb].y, lad[rb].x)) : 0.0f;
#pragma unroll
    for (int s = 0; s < 2; s++) {
        const u32 v = s ? X.y : X.x;
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const float sc = (m & 1) ? sb : sa;
            const float lo = (float)((v >> (4 * m)) & 15u) - 8.0f, hi = (float)((v >> (4 * m + 16)) & 15u) - 8.0f;
            sw[(gid + 8 * (m & 1)) * 16 + 8 * s + tig + ((m & 2) ? 4 : 0)] = (u32)f2h(lo * sc) | ((u32)f2h(hi * sc) << 16);
        }
    }
    __syncwarp();
#pragma unroll
    for (int q = 0; q < 2; q++) {
        const int r = (lane >> 2) + 8 * q;
        if ((tile0 + bt) * 16 + r < rows)
            *(uint4*)(W + (size_t)(bt * 16 + r) * cols + g * 32 + tig * 8) = sm[w][r][tig];
    }
}

// Rows `src[0..nr]` of `lat` as f16. Grid: ((nr * lat_dim).div_ceil(256), 1), Block: 256.
extern "C" __global__ void nc_span_gather(const float* __restrict__ lat, const int* __restrict__ src, u16* __restrict__ out,
                                          int nr, int lat_dim)
{
    PDL_PRO();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)nr * lat_dim) return;
    out[idx] = f2h(lat[(size_t)src[idx / lat_dim] * lat_dim + idx % lat_dim]);
}

// A prompt's span (`hyb/nemochonk/span.rs`): the jobs of one launch of experts out of a list the host made, `nj` times
// (row of the tables, first row, rows). Grid: (nj.div_ceil(64), 1), Block: 64.
extern "C" __global__ void nc_span_jobs(const int* __restrict__ list, int nj,
                                        const HyJob* __restrict__ w1_tab, const HyJob* __restrict__ w2_tab,
                                        HyJob* __restrict__ w1_act, HyJob* __restrict__ w2_act,
                                        u64 y1_base, u64 ys_base, int lat_dim, int exp_dim, int bpj_w1, int bpj_w2)
{
    PDL_PRO();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nj) return;
    const int e = list[3 * j], r0 = list[3 * j + 1], nr = list[3 * j + 2];
    HyJob j1 = w1_tab[e];
    j1.blk0 = j * bpj_w1;
    j1.y = y1_base + (u64)r0 * exp_dim * 4;
    j1.res = 0;
    j1.ystride = exp_dim;
    j1.xoff = r0 * lat_dim;
    j1.nr = nr;
    HyJob j2 = w2_tab[e];
    j2.blk0 = j * bpj_w2;
    j2.y = ys_base + (u64)r0 * lat_dim * 4;
    j2.res = 0;
    j2.ystride = lat_dim;
    j2.xoff = r0 * exp_dim;
    j2.nr = nr;
    w1_act[j] = j1;
    w2_act[j] = j2;
}

// Add a launch's rows to their tokens: token `tok[i]` takes the rows `row[off[i]..off[i + 1]]`, in that order, each
// times its weight. Grid: (nt, 1), Block: 256.
extern "C" __global__ void nc_span_acc(const float* __restrict__ ys, const int* __restrict__ tok,
                                       const int* __restrict__ off, const int* __restrict__ row,
                                       const float* __restrict__ wt, float* __restrict__ acc, int nt, int lat_dim)
{
    PDL_PRO();
    const int i = blockIdx.x;
    if (i >= nt) return;
    float* a = acc + (size_t)tok[i] * lat_dim;
    const int q0 = off[i], q1 = off[i + 1];
    for (int d = threadIdx.x; d < lat_dim; d += blockDim.x) {
        float v = a[d];
        for (int q = q0; q < q1; q++) {
            const int r = row[q];
            v = fmaf(wt[r], ys[(size_t)r * lat_dim + d], v);
        }
        a[d] = v;
    }
}

// The cards' sums (`accs`: `na` of them, the other cards' read where they lie) and the processor's (`extra` or none) of
// rows `row0..row0 + n`, then the routed experts' norm and the f16 rows for `m.up`. Grid: (n, 1), Block: 256.
extern "C" __global__ void nc_span_norm(const u64* __restrict__ accs, int na, const float* __restrict__ extra,
                                        const float* __restrict__ norm_w, float eps, float* __restrict__ out_f32,
                                        u16* __restrict__ f16_out, int row0, int n, int lat_dim)
{
    PDL_PRO();
    const int t = blockIdx.x;
    if (t >= n) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    __shared__ float red[8];
    const size_t from = (size_t)(row0 + t) * lat_dim, to = (size_t)t * lat_dim;
    const float* a[8];
    for (int i = 0; i < na && i < 8; i++) a[i] = (const float*)accs[i] + from;
    float ss = 0.0f;
    for (int d = tid; d < lat_dim; d += blockDim.x) {
        float v = extra ? extra[from + d] : 0.0f;
        for (int i = 0; i < na && i < 8; i++) v += a[i][d];
        out_f32[to + d] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) red[0] = rsqrtf(tot / (float)lat_dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int d = tid; d < lat_dim; d += blockDim.x) {
        const float y = out_f32[to + d] * inv * norm_w[d];
        out_f32[to + d] = y;
        f16_out[to + d] = f2h(y);
    }
}

extern "C" __global__ void nc_add(float* __restrict__ dst, const float* __restrict__ src, size_t total)
{
    PDL_PRO();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) dst[idx] += src[idx];
}

// Build `w1_act` and `w2_act` HyJob tables on a remote peer GPU from `pidx`.
// `y2_base` points to primary GPU `d.y2` (direct P2P write over NVLink/PCIe).
// Grid: (n, 1), Block: 32.
extern "C" __global__ void nc_remote_decode_jobs(const int* __restrict__ pidx,
                                                 const HyJob* __restrict__ w1_tab,
                                                 const HyJob* __restrict__ w2_tab,
                                                 HyJob* __restrict__ w1_act,
                                                 HyJob* __restrict__ w2_act,
                                                 u64 qp0_base, u64 qp1_base, u64 y2_base,
                                                 int n, int top_k, int lat_dim, int exp_dim,
                                                 int bpj_w1, int bpj_w2, float clamp_scale)
{
    PDL_PRO();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= n || tid >= top_k) return;
    const int idx = t * top_k + tid;
    const int e = pidx[idx];
    if (e < 0) {
        HyJob jz = {};
        jz.blk0 = idx * bpj_w1;
        w1_act[idx] = jz;
        jz.blk0 = idx * bpj_w2;
        w2_act[idx] = jz;
        return;
    }

    HyJob j1 = w1_tab[e];
    j1.blk0 = idx * bpj_w1;
    if (j1.rows > 0) {
        j1.kind |= 0x8000;
        j1.lim = clamp_scale;
        j1.y = qp0_base + (u64)idx * exp_dim * 2;
        j1.res = qp1_base + (u64)idx * exp_dim * 2;
        j1.ystride = exp_dim;
        j1.xoff = t * lat_dim;
        j1.nr = 1;
    }
    w1_act[idx] = j1;

    HyJob j2 = w2_tab[e];
    j2.blk0 = idx * bpj_w2;
    if (j2.rows > 0) {
        j2.y = y2_base + (u64)idx * lat_dim * 4;
        j2.res = 0;
        j2.ystride = lat_dim;
        j2.xoff = idx * exp_dim;
        j2.nr = 1;
    }
    w2_act[idx] = j2;
}

extern "C" __global__ void nc_copy_rows_2d(const float* __restrict__ src,
                                           float* __restrict__ dst,
                                           int nr,
                                           int dst_stride,
                                           int n)
{
    PDL_PRO();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tot = (size_t)n * (size_t)nr;
    if (idx >= tot) return;
    const int t = (int)(idx / (size_t)nr);
    const int r = (int)(idx % (size_t)nr);
    dst[(size_t)t * (size_t)dst_stride + (size_t)r] = src[idx];
}

// Volta/Turing (sm_70, sm_75) FP16 Tensor Core kernel for batched Q4TP matmuls (`nrows = 1..=8`,
// `TB = 1` = 16 output rows per block, `KS = 8` warps = 256 threads). Supports the `0x8000`
// (clamped ReLU^2 -> dual bf16 planes) and `0x4000` epilogues.
// Note: weights `(nibble - 8)` are exact in FP16; inputs are reconstructed from the dual bf16
// planes in FP32, dynamically scaled per `(row xj, 32-col group g)` into FP16 (preventing
// overflow/underflow), multiplied with FP32 accumulation, and rescaled by both the weight group
// scale and input group scale. Because of the per-group FP16 input rounding, outputs are close
// to (not bit-identical to) the FP32 `hy_mmpk` path.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
#define NC84_ROW(lane, i) ((((lane) & 1) | (((lane) >> 4) << 2)) + (((i) & 2) ? 2 : 0))
#define NC84_COL(lane, i) (((lane) & 2) + ((i) & 1) + (((i) & 4) ? 4 : 0))
__device__ __forceinline__ void nc_mma84(float* c, u32 a0, u32 a1, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float nc_bf2f(u16 h) {
    return __uint_as_float((u32)h << 16);
}
// Two q4tp nibbles (at bits 4m and 4m+16) -> exact (nibble - 8) as half2:
// 1024.0 in fp16 is 0x6400; -1032.0 in fp16 is 0xE408.
__device__ __forceinline__ u32 nc_a_reg_h2(u32 X, int m) {
    u32 h, r;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(h) : "r"(X >> (4 * m)), "r"(0x000F000Fu), "r"(0x64006400u));
    asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(0xE408E408u));
    return r;
}
#endif

extern "C" __global__ void __launch_bounds__(256) nc_q4tp_wmma_8(
    const HyJob* __restrict__ jobs, int njobs,
    const u16* __restrict__ x0, const u16* __restrict__ x1, const u16* __restrict__ x2,
    int xstride, int nrows_in, int cols)
{
    PDL_PRO();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    (void)x2;
    const int bid = (int)blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int jx = 0;
    if (njobs <= 32) {
        const int b0 = lane < njobs ? jobs[lane].blk0 : 0x7fffffff;
        const unsigned m = __ballot_sync(FULL, b0 <= bid);
        jx = m ? 31 - __clz(m) : 0;
    } else {
        int jhi = njobs - 1;
        while (jx < jhi) {
            const int mid = (jx + jhi + 1) >> 1;
            if (bid >= jobs[mid].blk0) jx = mid;
            else jhi = mid - 1;
        }
    }
    const HyJob jb = jobs[jx];
    if (jb.rows <= 0) return;
    const int nrows = jb.nr > 0 ? min(nrows_in, jb.nr) : nrows_in;
    if (nrows <= 0) return;
    const int tile = bid - jb.blk0;
    const int rows = jb.rows;
    const int ntile = (rows + 15) >> 4;
    if (tile >= ntile) return;

    const int gpr = JOB_COLS(jb, cols) >> 5;
    const int g0 = (gpr * warp) >> 3;
    const int g1 = (gpr * (warp + 1)) >> 3;
    const int gid = lane >> 2, tig = lane & 3;
    const int qp = (lane >> 2) & 3;
    const int hf = qp & 1;
    const int kh = qp >> 1;
    const int qm = (lane & 3) | ((lane >> 4) << 2);

    const uint2* T = (const uint2*)jb.w;
    const u8* Cc = (const u8*)jb.aux0;
    const float2* lad = (const float2*)jb.aux1;
    const int r_a = min(tile * 16 + gid, rows - 1);
    const int r_b = min(tile * 16 + gid + 8, rows - 1);
    const float2 pa = lad[r_a];
    const float2 pb = lad[r_b];

    __shared__ union {
        struct {
            u32 w[8][16][17];
            u32 x[8][8][17];
            float sc[8][16];
            float xsc[8][8];
        } stage;
        float part[8][16][8];
    } sm;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int g = g0; g < g1; g++) {
        const size_t tg = (size_t)tile * gpr + g;
        const uint2 X = T[tg * 32 + lane];
        if (tig == 0) {
            sm.stage.sc[warp][gid] = exp2f(fmaf((float)Cc[tg * 16 + gid], pa.y, pa.x));
            sm.stage.sc[warp][gid + 8] = exp2f(fmaf((float)Cc[tg * 16 + gid + 8], pb.y, pb.x));
        }
        sm.stage.w[warp][gid][tig]          = nc_a_reg_h2(X.x, 0);
        sm.stage.w[warp][gid + 8][tig]      = nc_a_reg_h2(X.x, 1);
        sm.stage.w[warp][gid][tig + 4]      = nc_a_reg_h2(X.x, 2);
        sm.stage.w[warp][gid + 8][tig + 4]  = nc_a_reg_h2(X.x, 3);
        sm.stage.w[warp][gid][tig + 8]      = nc_a_reg_h2(X.y, 0);
        sm.stage.w[warp][gid + 8][tig + 8]  = nc_a_reg_h2(X.y, 1);
        sm.stage.w[warp][gid][tig + 12]     = nc_a_reg_h2(X.y, 2);
        sm.stage.w[warp][gid + 8][tig + 12] = nc_a_reg_h2(X.y, 3);

        const int xj = gid;
        float f0v[4] = {0.f, 0.f, 0.f, 0.f}, f1v[4] = {0.f, 0.f, 0.f, 0.f};
        float mx = 0.f;
        if (xj < nrows) {
            const size_t xo_base = (size_t)jb.xoff + (size_t)xj * xstride + (size_t)g * 32 + (size_t)(2 * tig);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const size_t xo = xo_base + (size_t)(8 * q);
                const u32 w0 = *(const u32*)(x0 + xo);
                const u32 w1 = *(const u32*)(x1 + xo);
                f0v[q] = __fadd_rn(nc_bf2f((u16)(w0 & 0xFFFFu)), nc_bf2f((u16)(w1 & 0xFFFFu)));
                f1v[q] = __fadd_rn(nc_bf2f((u16)(w0 >> 16)), nc_bf2f((u16)(w1 >> 16)));
                mx = fmaxf(mx, fmaxf(fabsf(f0v[q]), fabsf(f1v[q])));
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
        if (xj < nrows) {
            const float inv_x = mx > 0.f ? (32768.0f / mx) : 0.f;
            if (tig == 0) {
                sm.stage.xsc[warp][xj] = mx > 0.f ? (mx * (1.0f / 32768.0f)) : 0.f;
            }
#pragma unroll
            for (int q = 0; q < 4; q++) {
                sm.stage.x[warp][xj][tig + 4 * q] = (u32)f2h(f0v[q] * inv_x) | ((u32)f2h(f1v[q] * inv_x) << 16);
            }
        } else {
            if (tig == 0) {
                sm.stage.xsc[warp][xj] = 0.f;
            }
#pragma unroll
            for (int q = 0; q < 4; q++) {
                sm.stage.x[warp][xj][tig + 4 * q] = 0u;
            }
        }
        __syncwarp();

        float tmp[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int arow = hf * 8 + qm;
        const int kpair0 = kh * 8;
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const int kp = kpair0 + 2 * s;
            const u32 a0 = sm.stage.w[warp][arow][kp];
            const u32 a1 = sm.stage.w[warp][arow][kp + 1];
            const u32 b0 = sm.stage.x[warp][qm][kp];
            const u32 b1 = sm.stage.x[warp][qm][kp + 1];
            nc_mma84(tmp, a0, a1, b0, b1);
        }
        const float sa0 = sm.stage.sc[warp][hf * 8 + NC84_ROW(lane, 0)];
        const float sa2 = sm.stage.sc[warp][hf * 8 + NC84_ROW(lane, 2)];
        const int cb = lane & 2;
        const float xs0 = sm.stage.xsc[warp][cb];
        const float xs1 = sm.stage.xsc[warp][cb + 1];
        const float xs4 = sm.stage.xsc[warp][cb + 4];
        const float xs5 = sm.stage.xsc[warp][cb + 5];
        acc[0] = fmaf(sa0 * xs0, tmp[0], acc[0]);
        acc[1] = fmaf(sa0 * xs1, tmp[1], acc[1]);
        acc[4] = fmaf(sa0 * xs4, tmp[4], acc[4]);
        acc[5] = fmaf(sa0 * xs5, tmp[5], acc[5]);
        acc[2] = fmaf(sa2 * xs0, tmp[2], acc[2]);
        acc[3] = fmaf(sa2 * xs1, tmp[3], acc[3]);
        acc[6] = fmaf(sa2 * xs4, tmp[6], acc[6]);
        acc[7] = fmaf(sa2 * xs5, tmp[7], acc[7]);
        __syncwarp();
    }

#pragma unroll
    for (int i = 0; i < 8; i++) {
        acc[i] = __fadd_rn(acc[i], __shfl_xor_sync(FULL, acc[i], 8));
    }
    __syncthreads();
    if (kh == 0) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            sm.part[warp][hf * 8 + NC84_ROW(lane, i)][NC84_COL(lane, i)] = acc[i];
        }
    }
    __syncthreads();

    if (tid < 128) {
        const int r_loc = tid >> 3;
        const int j = tid & 7;
        const int r = tile * 16 + r_loc;
        if (j < nrows && r < rows) {
            float v = sm.part[0][r_loc][j];
#pragma unroll
            for (int k = 1; k < 8; k++) {
                v = __fadd_rn(v, sm.part[k][r_loc][j]);
            }
            const size_t at = (size_t)j * jb.ystride + r;
            if (jb.kind & 0x4000) {
                ((u16*)jb.y)[at] = f2bf(v);
            } else if (jb.kind & 0x8000) {
                const float c = jb.lim * tanhf(v / jb.lim);
                const float yv = c > 0.0f ? c * c : 0.0f;
                const u16 hi = f2bf(yv);
                const u16 lo = f2bf(__fsub_rn(yv, nc_bf2f(hi)));
                ((u16*)jb.y)[at] = hi;
                ((u16*)jb.res)[at] = lo;
            } else {
                float* y = (float*)jb.y;
                const float* res = (const float*)jb.res;
                y[at] = res ? __fadd_rn(res[at], v) : v;
            }
        }
    }
#else
    (void)jobs; (void)njobs; (void)x0; (void)x1; (void)x2;
    (void)xstride; (void)nrows_in; (void)cols;
#endif
}

// ---- 8-bit tiles and up to four rows on Volta's and Turing's tensor cores (`nc_i8_wmma_*`)
//
// The launch's rows come from `nc_field_h2` as two FP16 planes (x s = hi + lo, 22 bits, s a power of
// two of each row's 32 columns), in the order the lanes take them: hi is the product's column j, lo
// its column j + 4. Nothing is rounded but the FP32 sums.
//
// Lane (qp, qm) of an m8n8k4 product (qp: which of the warp's four products, qm: its row and column)
// reads the tile lane 4 qm + qp, i.e. the tile's rows qm and qm + 8 at the column pairs qp + 4 q: the
// weights go from their word to the tensor core with no pass through shared memory. The warp's four
// products split a group's columns between them and are added at the end.

// Number `lane` of a group of 32 as FP16 planes: where it goes in the group (returned), hi, lo, and the
// group's scale back. Every lane of the warp calls it.
__device__ __forceinline__ int nc_h2_group(float v, int lane, u16& hi, u16& lo, float& down)
{
    u32 m = __float_as_uint(v) & 0x7F800000u;   // the exponent alone: the scale is a power of two
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(FULL, m, o));
    // 2^(14 - e) for a group whose largest number is in [2^e, 2^(e + 1)); a group of (next to) nothing: 0
    const u32 E = m >> 23;
    const bool some = E >= 16u && E < 255u;
    const float t = __fmul_rn(v, some ? __uint_as_float((268u - E) << 23) : 0.0f);
    hi = f2h(t);
    lo = f2h(__fsub_rn(t, h2f(hi)));
    down = some ? __uint_as_float((E - 14u) << 23) : 0.0f;
    const int kp = lane >> 1;
    return ((kp & 3) << 2 | (kp >> 2)) << 1 | (lane & 1);
}

// One pair of FP16 planes per token, shared by all its selected experts.
// Grid: (ceil(n * lat_dim / 256), 1), one warp per 32 values.
extern "C" __global__ void nc_moe_gather_h2(const float* __restrict__ lat, u16* __restrict__ o0,
                                            u16* __restrict__ o1, float* __restrict__ sc, int n, int lat_dim)
{
    PDL_PRO();
    const int w = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    const int lane = threadIdx.x & 31, gpr = lat_dim >> 5;
    const int q = w / gpr, g = w % gpr;
    if (q >= n) return;
    u16 hi, lo;
    float down;
    const int to = nc_h2_group(lat[(size_t)q * lat_dim + g * 32 + lane], lane, hi, lo, down);
    o0[(size_t)q * lat_dim + g * 32 + to] = hi;
    o1[(size_t)q * lat_dim + g * 32 + to] = lo;
    if (lane == 0) sc[q * gpr + g] = down;
}

extern "C" __global__ void nc_field_h2(const u16* __restrict__ p0, const u16* __restrict__ p1, int pstride,
                                       const float* __restrict__ cf, int cols, int n, u16* __restrict__ o0,
                                       u16* __restrict__ o1, int ostride, int ooff, float* __restrict__ sc)
{
    PDL_PRO();
    // a warp a group of 32 columns
    const size_t w = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, gpr = cols >> 5;
    const int j = (int)(w / gpr), g = (int)(w % gpr);
    if (j >= n) return;
    const size_t at = (size_t)j * pstride + (size_t)g * 32 + lane;
    float v = __fadd_rn(__uint_as_float((u32)p0[at] << 16), __uint_as_float((u32)p1[at] << 16));
    if (cf) v = __fmul_rn(v, cf[g * 32 + lane]);
    u16 hi, lo;
    float down;
    const size_t to = (size_t)j * ostride + ooff + (size_t)g * 32 + nc_h2_group(v, lane, hi, lo, down);
    o0[to] = hi;
    o1[to] = lo;
    if (lane == 0) sc[(size_t)j * (ostride >> 5) + (ooff >> 5) + g] = down;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
// The half h of an int8 tile word (its bytes with the sign bit turned, u = b + 128) as two FP16
// numbers, exactly: 0x64uu is 1024 + u, one addition takes 1152 off.
__device__ __forceinline__ u32 nc_i8_h2(u32 u, int h) {
    u32 r;
    asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(__byte_perm(u, 0x64646464u, h ? 0x4342 : 0x4140)), "r"(0xE480E480u));
    return r;
}

template <int TB, int KS>
__device__ __forceinline__ void nc_i8_body(const HyJob* __restrict__ jobs, int njobs, const u16* __restrict__ x0,
                                           const u16* __restrict__ x1, const float* __restrict__ sc, int xstride,
                                           int rows_at, int cols)
{
    // the launch's rows `rows_at & 0xffff` (up to four) are the rows from `rows_at >> 16` on of the outputs
    const int nrows = rows_at & 0xffff, row0 = rows_at >> 16;
    const int bid = (int)blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int jx = 0;
    if (njobs <= 32) {
        const int b0 = lane < njobs ? jobs[lane].blk0 : 0x7fffffff;
        const unsigned m = __ballot_sync(FULL, b0 <= bid);
        jx = m ? 31 - __clz(m) : 0;
    } else {
        int jhi = njobs - 1;
        while (jx < jhi) {
            const int mid = (jx + jhi + 1) >> 1;
            if (bid >= jobs[mid].blk0) jx = mid;
            else jhi = mid - 1;
        }
    }
    const HyJob jb = jobs[jx];
    if (jb.rows <= 0) return;
    const int rows = jb.rows, ntile = (rows + 15) >> 4, tile0 = (bid - jb.blk0) * TB;
    const int gpr = JOB_COLS(jb, cols) >> 5;
    const int per = (gpr + KS - 1) / KS;
    const int g0 = min(gpr, warp * per), g1 = min(gpr, g0 + per);
    const int qp = (lane >> 2) & 3, qm = (lane & 3) | ((lane >> 4) << 2);
    const int j = qm & 3, cb = lane & 2;
    const uint4* T = (const uint4*)jb.w + ((qm << 2) | qp);
    const uint4* X = (const uint4*)((qm < 4 ? x0 : x1) + jb.xoff + (size_t)j * xstride) + qp;
    const float* S = sc + (jb.xoff >> 5) + (size_t)cb * (xstride >> 5);
    const int S1 = xstride >> 5;
    __shared__ float part[KS][TB][16][4];
    float acc[TB][2][4];
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[b][h][i] = 0.0f;
    constexpr int UG = 2;
    for (int gb = g0; gb < g1; gb += UG) {
        // UG groups' words are on their way before any is used
        uint4 A[UG][TB], B[UG];
        float s0[UG], s1[UG];
#pragma unroll
        for (int u = 0; u < UG; u++) {
            const int g = gb + u;
            const bool in = g < g1;
#pragma unroll
            for (int b = 0; b < TB; b++)
                A[u][b] = (in && tile0 + b < ntile) ? T[((size_t)(tile0 + b) * gpr + g) * 32] : make_uint4(0u, 0u, 0u, 0u);
            B[u] = (in && j < nrows) ? X[g * 4] : make_uint4(0u, 0u, 0u, 0u);
            s0[u] = (in && cb < nrows) ? S[g] : 0.0f;
            s1[u] = (in && cb + 1 < nrows) ? S[S1 + g] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < UG; u++) {
            if (gb + u >= g1) break;
#pragma unroll
            for (int b = 0; b < TB; b++) {
                const u32 ax = A[u][b].x ^ 0x80808080u, ay = A[u][b].y ^ 0x80808080u;
                const u32 az = A[u][b].z ^ 0x80808080u, aw = A[u][b].w ^ 0x80808080u;
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    nc_mma84(c, nc_i8_h2(ax, h), nc_i8_h2(ay, h), B[u].x, B[u].y);
                    nc_mma84(c, nc_i8_h2(az, h), nc_i8_h2(aw, h), B[u].z, B[u].w);
                    acc[b][h][0] = fmaf(s0[u], __fadd_rn(c[0], c[4]), acc[b][h][0]);
                    acc[b][h][1] = fmaf(s1[u], __fadd_rn(c[1], c[5]), acc[b][h][1]);
                    acc[b][h][2] = fmaf(s0[u], __fadd_rn(c[2], c[6]), acc[b][h][2]);
                    acc[b][h][3] = fmaf(s1[u], __fadd_rn(c[3], c[7]), acc[b][h][3]);
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float v = acc[b][h][i];
                v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 4));
                v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 8));
                if (qp == 0) part[warp][b][h * 8 + NC84_ROW(lane, i)][cb + (i & 1)] = v;
            }
    __syncthreads();
    for (int o = tid; o < TB * 64; o += blockDim.x) {
        const int jj = o & 3, rl = (o >> 2) & 15, b = o >> 6;
        const int r = (tile0 + b) * 16 + rl;
        if (jj >= nrows || r >= rows) continue;
        float v = part[0][b][rl][jj];
#pragma unroll
        for (int k = 1; k < KS; k++) v = __fadd_rn(v, part[k][b][rl][jj]);
        v = __fmul_rn(v, ((const float*)jb.aux1)[r]);
        const size_t at = (size_t)(row0 + jj) * jb.ystride + r;
        if (jb.kind & 0x4000) {
            ((u16*)jb.y)[at] = f2bf(v);
        } else if (jb.kind & 0x8000) {
            const float c = jb.lim * tanhf(v / jb.lim);
            const float yv = c > 0.0f ? c * c : 0.0f;
            const u16 hi = f2bf(yv);
            ((u16*)jb.y)[at] = hi;
            ((u16*)jb.res)[at] = f2bf(__fsub_rn(yv, nc_bf2f(hi)));
        } else {
            const float* res = (const float*)jb.res;
            ((float*)jb.y)[at] = res ? __fadd_rn(res[at], v) : v;
        }
    }
}
#define NC_I8(TB, KS)                                                                                                 \
    extern "C" __global__ void __launch_bounds__(32 * KS) nc_i8_wmma_##TB##_##KS(                                     \
        const HyJob* __restrict__ jobs, int njobs, const u16* __restrict__ x0, const u16* __restrict__ x1,             \
        const float* __restrict__ sc, int xstride, int n, int cols)                                                   \
    {                                                                                                                 \
        PDL_PRO();                                                                                                     \
        nc_i8_body<TB, KS>(jobs, njobs, x0, x1, sc, xstride, n, cols);                                                \
    }
#else
#define NC_I8(TB, KS)                                                                                                 \
    extern "C" __global__ void nc_i8_wmma_##TB##_##KS(const HyJob*, int, const u16*, const u16*, const float*, int, int, int) { PDL_PRO(); }
#endif
NC_I8(1, 8)
NC_I8(2, 16)

// ---- The experts' q4tp tiles the same way (`nc_q4_wmma_*`): a job's rows come as FP16 planes with their
// groups' scales (`nc_moe_gather_h2`; the second matrix's from the first one's own epilogue, `ocf`).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
// NR == 0 keeps the masked path for tails and irregular jobs. The fixed
// cases only run on whole tiles with an even number of groups per warp.
// Repeat input columns to fill the MMA, never rows of the output. With
// one token we can drop the odd accumulators and their shuffles entirely.
template <int TB, int KS, int NR>
__device__ __forceinline__ void nc_q4_body(const HyJob& jb, const u16* __restrict__ x0,
                                           const u16* __restrict__ x1, const float* __restrict__ sc, int xstride,
                                           int nrows_in, int cols, float part[KS][TB][16][4])
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tile0 = (int)blockIdx.x * TB;
    static_assert(NR == 0 || NR == 1 || NR == 2 || NR == 4, "input column mask requires a power of two");
    constexpr bool Single = NR == 1;
    const int nrows = NR ? NR : (jb.nr > 0 ? min(nrows_in, jb.nr) : nrows_in);
    if (nrows <= 0) return;
    const int rows = jb.rows, ntile = (rows + 15) >> 4;
    const int gpr = JOB_COLS(jb, cols) >> 5;
    const int per = NR ? gpr / KS : (gpr + KS - 1) / KS;
    const int g0 = min(gpr, warp * per), g1 = min(gpr, g0 + per);
    const int qp = (lane >> 2) & 3, qm = (lane & 3) | ((lane >> 4) << 2);
    const int j = qm & (NR ? NR - 1 : 3), cb = lane & 2;
    const uint2* T = (const uint2*)jb.w + ((qm << 2) | qp);
    const int ra = NC84_ROW(lane, 0);   // the lane's results: rows ra, ra + 2 and 8 on, columns cb, cb + 1
    const u32* Cc = (const u32*)jb.aux0 + (ra >> 2);
    const int sh0 = (ra & 3) * 8;
    const float2* lad = (const float2*)jb.aux1;
    float2 L[TB][2][2];
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int r = (tile0 + b) * 16 + 8 * h + ra + 2 * i;
                L[b][h][i] = r < rows ? lad[r] : make_float2(0.0f, 0.0f);
            }
    // W1: xoff holds four source token ids. W2: contiguous grouped rows
    // from W1, with xoff in elements as before. Keep group scales aligned.
    const unsigned ids = (unsigned)jb.xoff;
    const int stride_sc = xstride >> 5;
    const int xoff = TB == 2 ? (int)((ids >> (8 * j)) & 255u) * xstride : jb.xoff + j * xstride;
    const int sj = (NR == 1 || NR == 2) ? 0 : cb;
    const int s0off = TB == 2 ? (int)((ids >> (8 * sj)) & 255u) * stride_sc : (jb.xoff >> 5) + sj * stride_sc;
    const int s1off = TB == 2 ? (int)((ids >> (8 * (sj + 1))) & 255u) * stride_sc : s0off + stride_sc;
    constexpr int UG = 2;
    const uint4* X = (const uint4*)((qm < 4 ? x0 : x1) + xoff) + qp;
    float acc[TB][2][4];
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[b][h][i] = 0.0f;
    for (int gb = g0; gb < g1; gb += UG) {
        uint2 A[UG][TB];
        u32 K[UG][TB][2];
        uint4 B[UG];
        float s0[UG], s1[UG];
#pragma unroll
        for (int u = 0; u < UG; u++) {
            const int g = gb + u;
            const bool in = NR || g < g1;
#pragma unroll
            for (int b = 0; b < TB; b++) {
                const bool on = NR || (in && tile0 + b < ntile);
                const size_t tg = (size_t)(tile0 + b) * gpr + g;
                A[u][b] = on ? T[tg * 32] : make_uint2(0x88888888u, 0x88888888u);
                K[u][b][0] = on ? Cc[tg * 4] : 0u;
                K[u][b][1] = on ? Cc[tg * 4 + 2] : 0u;
            }
            B[u] = (in && j < nrows) ? X[g * 4] : make_uint4(0u, 0u, 0u, 0u);
            s0[u] = (in && sj < nrows) ? sc[s0off + g] : 0.0f;
            s1[u] = (in && sj + 1 < nrows) ? sc[s1off + g] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < UG; u++) {
            if (!NR && gb + u >= g1) break;
#pragma unroll
            for (int b = 0; b < TB; b++) {
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    nc_mma84(c, nc_a_reg_h2(A[u][b].x, h), nc_a_reg_h2(A[u][b].x, h + 2), B[u].x, B[u].y);
                    nc_mma84(c, nc_a_reg_h2(A[u][b].y, h), nc_a_reg_h2(A[u][b].y, h + 2), B[u].z, B[u].w);
                    const float a0 = exp2f(fmaf((float)((K[u][b][h] >> sh0) & 255u), L[b][h][0].y, L[b][h][0].x));
                    const float a2 = exp2f(fmaf((float)((K[u][b][h] >> (sh0 + 16)) & 255u), L[b][h][1].y, L[b][h][1].x));
                    acc[b][h][0] = fmaf(__fmul_rn(a0, s0[u]), __fadd_rn(c[0], c[4]), acc[b][h][0]);
                    if (!Single) acc[b][h][1] = fmaf(__fmul_rn(a0, s1[u]), __fadd_rn(c[1], c[5]), acc[b][h][1]);
                    acc[b][h][2] = fmaf(__fmul_rn(a2, s0[u]), __fadd_rn(c[2], c[6]), acc[b][h][2]);
                    if (!Single) acc[b][h][3] = fmaf(__fmul_rn(a2, s1[u]), __fadd_rn(c[3], c[7]), acc[b][h][3]);
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int i = 0; i < 4; i += Single ? 2 : 1) {
                float v = acc[b][h][i];
                v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 4));
                v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 8));
                if (qp == 0) part[warp][b][h * 8 + ra + (i & 2)][cb + (i & 1)] = v;
            }
    __syncthreads();
    if (TB == 2 && jb.ocf) {
        // clamped ReLU^2 straight into the next matrix's planes: the block's 32 rows are one of its groups
        if (warp >= 4 || warp >= nrows) return;
        float v = part[0][lane >> 4][lane & 15][warp];
#pragma unroll
        for (int k = 1; k < KS; k++) v = __fadd_rn(v, part[k][lane >> 4][lane & 15][warp]);
        const int r = tile0 * 16;
        const float c = r + lane < rows ? jb.lim * tanhf(v / jb.lim) : 0.0f;
        u16 hi, lo;
        float down;
        const size_t to = (size_t)warp * jb.ystride + r + nc_h2_group(c > 0.0f ? c * c : 0.0f, lane, hi, lo, down);
        ((u16*)jb.y)[to] = hi;
        ((u16*)jb.res)[to] = lo;
        if (lane == 0) ((float*)jb.ocf)[warp * (jb.ystride >> 5) + (r >> 5)] = down;
        return;
    }
    for (int o = tid; o < TB * 64; o += blockDim.x) {
        const int jj = o & 3, rl = (o >> 2) & 15, b = o >> 6;
        const int r = (tile0 + b) * 16 + rl;
        if (jj >= nrows || r >= rows) continue;
        float v = part[0][b][rl][jj];
#pragma unroll
        for (int k = 1; k < KS; k++) v = __fadd_rn(v, part[k][b][rl][jj]);
        const size_t at = (size_t)jj * jb.ystride + r;
        if (jb.kind & 0x4000) {
            ((u16*)jb.y)[at] = f2bf(v);
        } else if (jb.kind & 0x8000) {
            const float c = jb.lim * tanhf(v / jb.lim);
            const float yv = c > 0.0f ? c * c : 0.0f;
            const u16 hi = f2bf(yv);
            ((u16*)jb.y)[at] = hi;
            ((u16*)jb.res)[at] = f2bf(__fsub_rn(yv, nc_bf2f(hi)));
        } else {
            const float* res = (const float*)jb.res;
            ((float*)jb.y)[at] = res ? __fadd_rn(res[at], v) : v;
        }
    }
}
// A bounded grid walks the live jobs without a device-to-host count transfer.
// Dispatch once per block, not once per batch: token counts vary by expert.
// Each iteration consumes two groups of 32 columns per warp.
// All warps must finish reading part[][] before the next job writes it.
#define NC_Q4(TB, KS)                                                                                                 \
    extern "C" __global__ void __launch_bounds__(32 * KS) nc_q4_wmma_##TB##_##KS(                                     \
        const HyJob* __restrict__ jobs, const int* __restrict__ count, const u16* __restrict__ x0,                    \
        const u16* __restrict__ x1,                                                                                   \
        const float* __restrict__ sc, int xstride, int n, int cols)                                                   \
    {                                                                                                                 \
        PDL_PRO();                                                                                                     \
        const int njobs = *count, step = (int)gridDim.y;                                                              \
        __shared__ float part[KS][TB][16][4];                                                                         \
        for (int jx = (int)blockIdx.y; jx < njobs; jx += step) {                                                      \
            if (jx >= step) __syncthreads();                                                                          \
            const HyJob& jb = jobs[jx];                                                                               \
            if (jb.rows <= (int)blockIdx.x * TB * 16) continue;                                                       \
            const bool full = jb.rows % (16 * TB) == 0 && JOB_COLS(jb, cols) % (64 * KS) == 0;                        \
            if (full && jb.nr == 1 && n >= 1)                                                                         \
                nc_q4_body<TB, KS, 1>(jb, x0, x1, sc, xstride, n, cols, part);                                        \
            else if (full && jb.nr == 2 && n >= 2)                                                                    \
                nc_q4_body<TB, KS, 2>(jb, x0, x1, sc, xstride, n, cols, part);                                        \
            else if (full && jb.nr == 4 && n >= 4)                                                                    \
                nc_q4_body<TB, KS, 4>(jb, x0, x1, sc, xstride, n, cols, part);                                        \
            else                                                                                                      \
                nc_q4_body<TB, KS, 0>(jb, x0, x1, sc, xstride, n, cols, part);                                        \
        }                                                                                                             \
    }
#else
#define NC_Q4(TB, KS)                                                                                                 \
    extern "C" __global__ void nc_q4_wmma_##TB##_##KS(const HyJob*, const int*, const u16*, const u16*, const float*, int, int, int) { PDL_PRO(); }
#endif
NC_Q4(1, 4)
NC_Q4(2, 4)
