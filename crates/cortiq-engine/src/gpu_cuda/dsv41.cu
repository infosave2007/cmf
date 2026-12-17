// DeepSeek-V4.1 on CUDA (`gpu_cuda/hyb/dsv41.rs`): the stages of a block
// between the hybrid arm's tensor-core matvecs and routed experts. The
// semantics are `dsv41.rs`'s host stack, its BF16 / FP8 / FP4 boundaries
// included. Every kernel takes the call's rows; `cr[0]` is the position of the
// first. Everything a later token reads (the window keys, the compressed keys,
// the index keys, the compressor's open rows) is stored by position, so a
// sequence rolls back by its position alone.
//
// Compiled by NVRTC with H (hidden), NS (residual streams, 4), NH (heads), HD
// (head width), RD (its rotated tail), NI x ID (the index heads), QL (the
// query's low rank). Names start with hy_: dependent launches (PDL) know them.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;
#define FULL 0xffffffffu
#define NM (2 * NS + NS * NS)
// heads an attention block takes, keys a tile
#define HG 4
#define KT 128
#define NEG -3.0e38f

#ifndef PDL_PRO
#if __CUDA_ARCH__ >= 900
#define PDL_PRO() do { asm volatile("griddepcontrol.wait;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;"); } while (0)
#else
#define PDL_PRO() do { } while (0)
#endif
#endif

// `struct HyJob` of hyb.cu
struct HyJob {
    u64 w, aux0, aux1, y, res;
    int rows, kind, blk0, ystride, xoff, nr;
    float lim;
    int pad0;
    u64 ocf;
};

__device__ __forceinline__ u16 f2bf(float f) {
#if __CUDA_ARCH__ >= 800
    u16 h;
    asm("{ cvt.rn.bf16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
#else
    // Volta and Turing have no bf16 conversion: nearest even by hand, a NaN kept a quiet NaN
    const u32 b = __float_as_uint(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) return (u16)((b >> 16) | 0x40u);
    return (u16)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
#endif
}
__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float((u32)h << 16); }
__device__ __forceinline__ float bfr(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}
// the hybrid arm's two bf16 planes of an f32
__device__ __forceinline__ void put2(u16* __restrict__ p0, u16* __restrict__ p1, size_t i, float v) {
    const u16 a = f2bf(v);
    p0[i] = a;
    p1[i] = f2bf(__fsub_rn(v, bf2f(a)));
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float pow2i(int e) { return __uint_as_float((u32)(e + 127) << 23); }
// the biased exponent plus one when a mantissa bit is set (the reference's fast_log2_ceil)
__device__ __forceinline__ int log2c(float x) {
    const u32 b = __float_as_uint(x);
    return (int)((b >> 23) & 255) - 127 + ((b & 0x7fffff) ? 1 : 0);
}
// E4M3FN, nearest even, saturating at 448
__device__ __forceinline__ float e4m3(float v) {
    const float a = fminf(fabsf(v), 448.0f);
    int e = (int)((__float_as_uint(a) >> 23) & 255) - 127;
    if (e < -6) e = -6;
    const float r = fminf(rintf(a * pow2i(3 - e)) * pow2i(e - 3), 448.0f);
    return copysignf(r, v);
}
// E2M1, nearest even, saturating at 6
__device__ __forceinline__ float e2m1(float v) {
    const float a = fminf(fabsf(v), 7.0f);
    int e = (int)((__float_as_uint(a) >> 23) & 255) - 127;
    if (e < 0) e = 0;
    const float r = fminf(rintf(a * pow2i(1 - e)) * pow2i(e - 1), 6.0f);
    return copysignf(r, v);
}
// a warp's 32 values through act_quant (FP8, a power-of-two scale), as bf16 values
__device__ __forceinline__ float actq32(float v) {
    float m = fmaxf(fabsf(v), 1e-4f);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
    const int e = log2c(m * (1.0f / 448.0f));
    return bfr(e4m3(v * pow2i(-e)) * pow2i(e));
}
// a warp's 32 values as FP4 under one power-of-two scale (the index rows)
__device__ __forceinline__ float fp4_32(float v) {
    float m = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
    if (!(m > 7.1e-38f)) return 0.0f;
    const int e = log2c(m / 6.0f);
    return bfr(e2m1(v * pow2i(-e)) * pow2i(e));
}
// a half warp's 16 values as FP4 under one E4M3 scale (the compressed keys)
__device__ __forceinline__ float fp4_16(float v) {
    float m = fabsf(v);
    for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
    const float s = e4m3(fmaxf(m / 6.0f, 6.0f * 0.001953125f));
    return bfr(e2m1(v / s) * s);
}

// A block's sum of v (all threads get it). `sh` holds 32 floats.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; i++) t += sh[i];
    return t;
}

// The streams folded by `pre` and RMS-normed under `nw`: f32 rows and planes.
__device__ __forceinline__ void fold_norm(const float* __restrict__ hr, const float* __restrict__ pre,
                                          const float* __restrict__ nw, float eps, float* __restrict__ x,
                                          u16* __restrict__ p0, u16* __restrict__ p1, float* val, float* sh)
{
    const int tid = threadIdx.x;
    float pr[NS];
#pragma unroll
    for (int q = 0; q < NS; q++) pr[q] = pre[q];
    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < NS; q++) a = fmaf(pr[q], hr[q * H + i], a);
        val[i] = a;
        ss = fmaf(a, a, ss);
    }
    const float inv = rsqrtf(block_sum(ss, sh) / (float)H + eps);
    for (int i = tid; i < H; i += blockDim.x) {
        const float v = val[i] * inv * nw[i];
        if (x) x[i] = v;
        put2(p0, p1, i, v);
    }
}

// A half block's input (grid (NM + 1, n), 256 threads): blocks 0..NM the mix
// logits' dots of the flattened streams, block NM the fold under the previous
// half's `pre`, normed; the block that finishes last turns the logits into
// this half's coefficients: coef[r] = pre [NS], post [NS], comb [NS][NS].
extern "C" __global__ void hy_d4_in(const float* __restrict__ h, const float* __restrict__ pre, const float* __restrict__ nw,
                                    const float* __restrict__ W, const float* __restrict__ sb, float* __restrict__ coef,
                                    float* __restrict__ x, u16* __restrict__ p0, u16* __restrict__ p1, float* __restrict__ dots,
                                    u32* __restrict__ cnt, float eps, float heps, int iters)
{
    PDL_PRO();
    __shared__ float sh[32];
    __shared__ float val[H];
    __shared__ int last;
    __shared__ float ms[NS * NS];
    const int b = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const float* hr = h + (size_t)r * NS * H;
    float* dr = dots + (size_t)r * (NM + 1);
    if (b < NM) {
        const float4* w4 = (const float4*)(W + (size_t)b * NS * H);
        const float4* h4 = (const float4*)hr;
        float a = 0.0f;
        for (int i = tid; i < NS * H / 4; i += blockDim.x) {
            const float4 u = w4[i], v = h4[i];
            a = fmaf(u.x, v.x, a);
            a = fmaf(u.y, v.y, a);
            a = fmaf(u.z, v.z, a);
            a = fmaf(u.w, v.w, a);
        }
        a = block_sum(a, sh);
        if (tid == 0) dr[b] = a;
    } else {
        fold_norm(hr, pre + (size_t)r * NM, nw, eps, x + (size_t)r * H, p0 + (size_t)r * H, p1 + (size_t)r * H, val, sh);
        const float4* h4 = (const float4*)hr;
        float a = 0.0f;
        for (int i = tid; i < NS * H / 4; i += blockDim.x) {
            const float4 v = h4[i];
            a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        a = block_sum(a, sh);
        if (tid == 0) dr[NM] = a;
    }
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(cnt + r, 1u) == NM;
        if (last) {
            __threadfence();
            cnt[r] = 0u;
        }
    }
    __syncthreads();
    if (!last || tid >= 32) return;
    float* cf = coef + (size_t)r * NM;
    const float rs = rsqrtf(__ldcg(dr + NM) / (float)(NS * H) + eps);
    if (tid < NS) {
        cf[tid] = sigm(__ldcg(dr + tid) * rs * sb[0] + sb[3 + tid]) + heps;
        cf[NS + tid] = 2.0f * sigm(__ldcg(dr + NS + tid) * rs * sb[1] + sb[3 + NS + tid]);
    }
    // the mix a thread a cell (i, j), all of them in warp 0 (`hy_mhc_route_v4`)
    const bool cell = tid < NS * NS;
    const int i = tid / NS, j = tid - i * NS;
    if (cell) ms[tid] = __ldcg(dr + 2 * NS + tid) * rs * sb[2] + sb[3 + 2 * NS + tid];
    __syncwarp();
    float v = 0.0f;
    if (cell) {
        float mx = NEG, se = 0.0f;
        for (int q = 0; q < NS; q++) mx = fmaxf(mx, ms[i * NS + q]);
        for (int q = 0; q < NS; q++) se += expf(ms[i * NS + q] - mx);
        v = expf(ms[tid] - mx) / se + heps;
    }
    __syncwarp();
    if (cell) ms[tid] = v;
    __syncwarp();
    for (int it = 0; it < iters; it++) {
        if (it > 0) {
            if (cell) {
                float se = 0.0f;
                for (int q = 0; q < NS; q++) se += ms[i * NS + q];
                v = ms[tid] / (se + heps);
            }
            __syncwarp();
            if (cell) ms[tid] = v;
            __syncwarp();
        }
        if (cell) {
            float se = heps;
            for (int q = 0; q < NS; q++) se += ms[q * NS + j];
            v = ms[tid] / se;
        }
        __syncwarp();
        if (cell) ms[tid] = v;
        __syncwarp();
    }
    if (cell) cf[2 * NS + tid] = ms[tid];
}

// The last fold before the head, normed (grid n).
extern "C" __global__ void hy_d4_fold(const float* __restrict__ h, const float* __restrict__ pre, const float* __restrict__ nw,
                                      u16* __restrict__ p0, u16* __restrict__ p1, float eps, int r0)
{
    PDL_PRO();
    __shared__ float sh[32];
    __shared__ float val[H];
    const int r = r0 + blockIdx.x, o = blockIdx.x;
    fold_norm(h + (size_t)r * NS * H, pre + (size_t)r * NM, nw, eps, (float*)0, p0 + (size_t)o * H, p1 + (size_t)o * H, val, sh);
}

// The sub-layer's output into the streams: h[j] = bf16(post[j] · y + Σ_k
// comb[k][j] · h[k]), y as bf16. With `wsel`, y is the weighted sum of the S
// expert rows `y [S][H]` of a decode row. Grid (H / 256, n).
extern "C" __global__ void hy_d4_out(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ wsel, int S,
                                     const float* __restrict__ coef)
{
    PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= H) return;
    float* hr = h + (size_t)r * NS * H;
    const float* cf = coef + (size_t)r * NM;
    float v;
    if (wsel) {
        v = 0.0f;
        for (int s = 0; s < S; s++) v = fmaf(wsel[s], y[(size_t)s * H + i], v);
    } else {
        v = y[(size_t)r * H + i];
    }
    v = bfr(v);
    float a[NS], o[NS];
#pragma unroll
    for (int k = 0; k < NS; k++) a[k] = hr[(size_t)k * H + i];
#pragma unroll
    for (int j = 0; j < NS; j++) {
        o[j] = cf[NS + j] * v;
#pragma unroll
        for (int k = 0; k < NS; k++) o[j] = fmaf(cf[2 * NS + k * NS + j], a[k], o[j]);
    }
#pragma unroll
    for (int j = 0; j < NS; j++) hr[(size_t)j * H + i] = bfr(o[j]);
}

// y[r][m] = W[m] · x[r], f32, 8 rows of W a block (a warp a row).
// Grid (rows / 8, n), 256 threads, cols a multiple of 32.
extern "C" __global__ void hy_d4_fmv(const float* __restrict__ W, int rows, int cols, const float* __restrict__ x,
                                     int xstride, float* __restrict__ y, int ystride)
{
    PDL_PRO();
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5), r = blockIdx.y, lane = threadIdx.x & 31;
    if (m >= rows) return;
    const float* w = W + (size_t)m * cols;
    const float* xr = x + (size_t)r * xstride;
    float a = 0.0f;
    for (int i = lane; i < cols; i += 32) a = fmaf(w[i], xr[i], a);
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(FULL, a, o);
    if (lane == 0) y[(size_t)r * ystride + m] = a;
}

// The rotated tail of a vector of width `w` held in `val` (adjacent pairs).
__device__ __forceinline__ float rot(const float* val, int i, int w, int rd, const float* __restrict__ invf, int pos, bool inverse)
{
    const int b = w - rd;
    if (i < b) return val[i];
    const int k = (i - b) >> 1;
    float s, c;
    sincosf((float)pos * invf[k], &s, &c);
    if (inverse) s = -s;
    const float x0 = val[b + 2 * k], x1 = val[b + 2 * k + 1];
    return ((i - b) & 1) ? x0 * s + x1 * c : x0 * c - x1 * s;
}

// Block (0, r): the low-rank query, bf16, normed, as planes (as f16 rows when
// `q16`: the prompt path). Block (1, r): the
// row's shared key/value — bf16, normed, rotated, act_quant — into the
// window's ring. Without `ya` (a drafter's context) block (0, r) has nothing
// to do. Grid (2, n), 256 threads.
extern "C" __global__ void hy_d4_qkv(const float* __restrict__ ya, const float* __restrict__ qn, u16* __restrict__ q0, u16* __restrict__ q1, u16* __restrict__ q16,
                                     const float* __restrict__ yk, const float* __restrict__ kn, const float* __restrict__ invf,
                                     u16* __restrict__ ring, int ringlen, const int* __restrict__ cr, float eps)
{
    PDL_PRO();
    __shared__ float sh[32];
    __shared__ float val[HD];
    const int r = blockIdx.y, tid = threadIdx.x;
    float ss = 0.0f;
    if (blockIdx.x == 0) {
        if (!ya) return;
        const float* y = ya + (size_t)r * QL;
        for (int i = tid; i < QL; i += blockDim.x) {
            const float v = bfr(y[i]);
            ss = fmaf(v, v, ss);
        }
        const float inv = rsqrtf(block_sum(ss, sh) / (float)QL + eps);
        for (int i = tid; i < QL; i += blockDim.x) {
            const float v = bfr(y[i]) * inv * qn[i];
            if (q16) q16[(size_t)r * QL + i] = f2h(v);
            else put2(q0 + (size_t)r * QL, q1 + (size_t)r * QL, i, v);
        }
        return;
    }
    const float* y = yk + (size_t)r * HD;
    for (int i = tid; i < HD; i += blockDim.x) {
        const float v = bfr(y[i]);
        val[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, sh) / (float)HD + eps);
    for (int i = tid; i < HD; i += blockDim.x) val[i] = val[i] * inv * kn[i];
    __syncthreads();
    const int pos = cr[0] + r;
    u16* o = ring + (size_t)(pos % ringlen) * HD;
    for (int i0 = tid & ~31; i0 < HD; i0 += blockDim.x) {
        const int i = i0 + (tid & 31);
        o[i] = f2bf(actq32(bfr(rot(val, i, HD, RD, invf, pos, false))));
    }
}

// A KV source's compressor (a block a row): the row's raw key and gate kept by
// position, and on a row that closes its group the pooled latent, normed — its
// rotated FP4 copy into the compressed keys, and (with `wk`) its index key.
// `P` positions in the raw rings. Grid n, 256 threads.
extern "C" __global__ void hy_d4_comp(const float* __restrict__ yk, const float* __restrict__ yg, const float* __restrict__ norm,
                                      const float* __restrict__ wk, const float* __restrict__ kn, const float* __restrict__ invf,
                                      int ratio, float* __restrict__ rk, float* __restrict__ rg, int P, u16* __restrict__ CK,
                                      u16* __restrict__ IK, const int* __restrict__ cr, float eps)
{
    PDL_PRO();
    __shared__ float sh[32];
    __shared__ float lat[HD];
    __shared__ float ik[ID];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int p0 = cr[0], pos = p0 + r;
    if (ratio > 1)
        for (int i = tid; i < HD; i += blockDim.x) {
            rk[(size_t)(pos % P) * HD + i] = yk[(size_t)r * HD + i];
            rg[(size_t)(pos % P) * HD + i] = yg[(size_t)r * HD + i];
        }
    if ((pos + 1) % ratio) return;
    float ss = 0.0f;
    for (int i = tid; i < HD; i += blockDim.x) {
        float v;
        if (ratio == 1) {
            v = bfr(yk[(size_t)r * HD + i]);
        } else {
            float mx = NEG, den = 0.0f;
            v = 0.0f;
            for (int q = pos + 1 - ratio; q <= pos; q++) mx = fmaxf(mx, q >= p0 ? yg[(size_t)(q - p0) * HD + i] : rg[(size_t)(q % P) * HD + i]);
            for (int q = pos + 1 - ratio; q <= pos; q++) {
                const float g = expf((q >= p0 ? yg[(size_t)(q - p0) * HD + i] : rg[(size_t)(q % P) * HD + i]) - mx);
                den += g;
                v = fmaf(g, q >= p0 ? yk[(size_t)(q - p0) * HD + i] : rk[(size_t)(q % P) * HD + i], v);
            }
            v /= den;
        }
        lat[i] = v;
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_sum(ss, sh) / (float)HD + eps);
    for (int i = tid; i < HD; i += blockDim.x) lat[i] = lat[i] * inv * norm[i];
    __syncthreads();
    const int j = pos / ratio, lp = pos + 1 - ratio;
    for (int i0 = tid & ~31; i0 < HD; i0 += blockDim.x) {
        const int i = i0 + lane;
        CK[(size_t)j * HD + i] = f2bf(fp4_16(bfr(rot(lat, i, HD, RD, invf, lp, false))));
    }
    if (!wk) return;
    for (int m = warp; m < ID; m += (int)(blockDim.x >> 5)) {
        float a = 0.0f;
        for (int i = lane; i < HD; i += 32) a = fmaf(wk[(size_t)m * HD + i], lat[i], a);
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(FULL, a, o);
        if (lane == 0) ik[m] = bfr(a);
    }
    __syncthreads();
    ss = 0.0f;
    if (tid < ID) ss = ik[tid] * ik[tid];
    inv = rsqrtf(block_sum(ss, sh) / (float)ID + eps);
    if (tid < ID) ik[tid] = ik[tid] * inv * kn[tid];
    __syncthreads();
    if (warp * 32 < ID) {
        const int rd = (RD < ID ? RD : ID) & ~1;
        IK[(size_t)j * ID + tid] = f2bf(fp4_32(bfr(rot(ik, tid, ID, rd, invf, lp, false))));
    }
}

// The index scores of a tile of 64 compressed rows for row r0 + r: Σ_h
// relu(q_h · k) w_h with the reference's bf16 boundaries, as u16 keys in score
// order (0: not visible). Grid (cap / 64, rows), 256 threads.
#define IT 64
extern "C" __global__ void hy_d4_iscore(const float* __restrict__ yq, const float* __restrict__ yw, const u16* __restrict__ IK,
                                        const float* __restrict__ invf, int ratio, u16* __restrict__ keys, int cap,
                                        const int* __restrict__ cr, int r0)
{
    PDL_PRO();
    __shared__ float q[NI * ID];
    __shared__ u16 k[IT * ID];
    const int r = r0 + blockIdx.y, t0 = blockIdx.x * IT, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const int pos = cr[0] + r, V = min((pos + 1) / ratio, cap);
    u16* out = keys + (size_t)blockIdx.y * cap;
    if (t0 >= V) return;
    const int nk = min(IT, V - t0);
    for (int i = tid; i < NI * ID; i += blockDim.x) q[i] = bfr(yq[(size_t)r * NI * ID + i]);
    for (int i = tid; i < nk * ID; i += blockDim.x) k[i] = IK[(size_t)t0 * ID + i];
    __syncthreads();
    const int rd = (RD < ID ? RD : ID) & ~1;
    for (int i0 = tid & ~31; i0 < NI * ID; i0 += blockDim.x) {
        const int i = i0 + lane, hh = i / ID;
        // a rotated pair lies in one warp, which has read all of its 32 values
        // before the first of them is written
        const float v = fp4_32(bfr(rot(q + hh * ID, i - hh * ID, ID, rd, invf, pos, false)));
        __syncwarp();
        q[i] = v;
    }
    __syncthreads();
    const float sc = rsqrtf((float)ID) * rsqrtf((float)NI);
    const float w = lane < NI ? bfr(bfr(yw[(size_t)r * NI + lane]) * sc) : 0.0f;
    for (int t = warp; t < nk; t += nw) {
        float a = 0.0f;
        if (lane < NI) {
            const float* qh = q + lane * ID;
            const u16* kr = k + t * ID;
            for (int i = 0; i < ID; i++) a = fmaf(qh[i], bf2f(kr[i]), a);
            a = bfr(fmaxf(bfr(a), 0.0f) * w);
        }
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(FULL, a, o);
        if (lane == 0) {
            const u16 b = a == 0.0f ? (u16)0 : f2bf(a);
            const u16 key = (b & 0x8000) ? (u16)~b : (u16)(b | 0x8000);
            out[t0 + t] = key ? key : 1;
        }
    }
}

// The places of the K largest of `n` keys (key(i), 0: out) into `out`: a
// two-level count finds the K-th key, ties go to the smaller place. A block of
// 1024 threads; returns how many were written.
struct SelSh {
    int hist[256];
    int gt[33], eq[33];
    int total, thr, need;
};
template <class F, class G>
__device__ __forceinline__ int select_top(F key, G put, int n, int K, SelSh* S)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 256) S->hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 1024) {
        const u32 k = key(i);
        if (k) atomicAdd(&S->hist[k >> 8], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int c = 0, b = 255;
        for (; b > 0; b--) {
            if (c + S->hist[b] >= K) break;
            c += S->hist[b];
        }
        // b == 0: fewer than K keys unless bin 0 closes it
        S->thr = b;
        S->total = c;
    }
    __syncthreads();
    const int hb = S->thr, above = S->total;
    __syncthreads();
    if (tid < 256) S->hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 1024) {
        const u32 k = key(i);
        if (k && (int)(k >> 8) == hb) atomicAdd(&S->hist[k & 255], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int c = above, b = 255;
        for (; b >= 0; b--) {
            if (c + S->hist[b] >= K) break;
            c += S->hist[b];
        }
        // every key above `thr`, and `need` of those equal to it
        S->thr = b < 0 ? 0 : (hb << 8) | b;
        S->need = b < 0 ? 0 : K - c;
        S->total = b < 0 ? c : K;
    }
    __syncthreads();
    const u32 thr = S->thr;
    const int need = S->need, total = S->total, cgt = total - need;
    // a warp a contiguous share, 32 places at a time
    const int share = ((n + 31) / 32 + 31) / 32 * 32;
    const int a = min(n, warp * share), z = min(n, a + share);
    int g = 0, e = 0;
    for (int b = a; b < z; b += 32) {
        const int i = b + lane;
        const u32 k = i < z ? key(i) : 0;
        g += (k > thr && k) ? 1 : 0;
        e += (k == thr && k) ? 1 : 0;
    }
    for (int o = 16; o > 0; o >>= 1) {
        g += __shfl_xor_sync(FULL, g, o);
        e += __shfl_xor_sync(FULL, e, o);
    }
    if (lane == 0) {
        S->gt[warp] = g;
        S->eq[warp] = e;
    }
    __syncthreads();
    int og = 0, oe = 0;
    for (int w = 0; w < warp; w++) {
        og += S->gt[w];
        oe += S->eq[w];
    }
    for (int b = a; b < z; b += 32) {
        const int i = b + lane;
        const u32 k = i < z ? key(i) : 0;
        const u32 mg = __ballot_sync(FULL, k > thr && k), me = __ballot_sync(FULL, k == thr && k);
        const u32 below = (1u << lane) - 1u;
        if ((mg >> lane) & 1u) put(og + __popc(mg & below), i);
        if ((me >> lane) & 1u) {
            const int q = oe + __popc(me & below);
            if (q < need) put(cgt + q, i);
        }
        og += __popc(mg);
        oe += __popc(me);
    }
    return total;
}

// The K compressed rows each row attends to, from its index keys; `cand` (a
// byte a block of `cbs` rows) masks the rows when more than `cb` blocks are
// visible. Grid rows, 1024 threads.
extern "C" __global__ void hy_d4_isel(const u16* __restrict__ keys, int cap, int ratio, int K, int* __restrict__ topk, int* __restrict__ cnt,
                                      const u8* __restrict__ cand, int cb, int cbs, const int* __restrict__ cr, int r0)
{
    PDL_PRO();
    __shared__ SelSh S;
    const int r = r0 + blockIdx.x, tid = threadIdx.x;
    const int V = min((cr[0] + r + 1) / ratio, cap);
    const u16* kr = keys + (size_t)blockIdx.x * cap;
    int* tr = topk + (size_t)r * K;
    const u8* cm = (cand && V > cb * cbs) ? cand + (size_t)r * ((cap + cbs - 1) / cbs) : (const u8*)0;
    if (V <= K && !cm) {
        if (tid < V) tr[tid] = tid;
        if (tid == 0) cnt[r] = V;
        return;
    }
    const int n = select_top([&](int i) -> u32 { return (cm && !cm[i / cbs]) ? 0u : (u32)kr[i]; }, [&](int o, int i) { tr[o] = i; }, V, K, &S);
    if (tid == 0) cnt[r] = n;
}

// The candidate source layer's blocks: the last visible block and the `cb - 1`
// others with the best row, a byte a block. Nothing while every block fits.
extern "C" __global__ void hy_d4_cand(const u16* __restrict__ keys, int cap, int ratio, u8* __restrict__ cand, int cb, int cbs,
                                      const int* __restrict__ cr, int r0)
{
    PDL_PRO();
    __shared__ SelSh S;
    const int r = r0 + blockIdx.x, tid = threadIdx.x;
    const int V = min((cr[0] + r + 1) / ratio, cap);
    if (V <= cb * cbs) return;
    const u16* kr = keys + (size_t)blockIdx.x * cap;
    const int NB = (cap + cbs - 1) / cbs, nb = (V + cbs - 1) / cbs;
    u8* cm = cand + (size_t)r * NB;
    for (int b = tid; b < nb; b += 1024) cm[b] = b == nb - 1;
    __syncthreads();
    select_top(
        [&](int b) -> u32 {
            u32 m = 0;
            for (int i = b * cbs; i < (b + 1) * cbs; i++) m = max(m, (u32)kr[i]);
            return m;
        },
        [&](int o, int b) { cm[b] = 1; }, nb - 1, cb - 1, &S);
}

// A tile of 128 keys against 4 heads of row r0 + r: the window's positions,
// then the picked compressed rows. part[r][head][tile] = the tile's largest
// score, its sum of exp(s - max) and the weighted values. Keys are the values.
// Grid (NH / 4, rows, tiles), 256 threads.
extern "C" __global__ void hy_d4_attn(const float* __restrict__ yq, const u16* __restrict__ ring, int ringlen, int W, int WT,
                                      const u16* __restrict__ CK, const int* __restrict__ topk, const int* __restrict__ cnt, int K,
                                      const float* __restrict__ invf, float scale, float* __restrict__ part, int nt,
                                      const int* __restrict__ cr, int r0, int blk)
{
    PDL_PRO();
    __shared__ float raw[HG][HD];
    __shared__ float q[HG][HD];
    __shared__ float s[HG][KT];
    __shared__ int at[KT];
    __shared__ float mt[HG], dt[HG];
    const int g = blockIdx.x * HG, r = r0 + blockIdx.y, tile = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const int pos = cr[0] + r;
    const bool win = tile < WT;
    // the keys of the tile: window places oldest first, then the picks
    int live = 0;
    if (tid < KT) {
        int a = -1;
        if (win) {
            const int w = tile * KT + tid, p = (blk ? cr[0] - W : pos - W + 1) + w;
            if (w < W + blk && p >= 0) a = p % ringlen;
        } else {
            const int c = (tile - WT) * KT + tid;
            if (c < cnt[r]) a = topk[(size_t)r * K + c];
        }
        at[tid] = a;
        live = a >= 0;
    }
    const int hn = min(HG, NH - g);
    float* pr = part + (((size_t)blockIdx.y * NH + g) * nt + tile) * (HD + 2);
    const size_t hstep = (size_t)nt * (HD + 2);
    __syncthreads();
    if (!__syncthreads_or(live)) {
        for (int h = tid; h < hn; h += blockDim.x) {
            pr[h * hstep] = NEG;
            pr[h * hstep + 1] = 0.0f;
        }
        for (int i = tid; i < HD; i += blockDim.x)
            for (int h = 0; h < hn; h++) pr[h * hstep + 2 + i] = 0.0f;
        return;
    }
    const u16* base = win ? ring : CK;
    for (int i = tid; i < hn * HD; i += blockDim.x) raw[0][i] = bfr(yq[(size_t)r * NH * HD + (size_t)g * HD + i]);
    __syncthreads();
    for (int i = tid; i < hn * HD; i += blockDim.x) {
        const int h = i / HD;
        q[0][i] = bfr(rot(raw[h], i - h * HD, HD, RD, invf, pos, false));
    }
    __syncthreads();
    const int dpl = HD / 32;
    float ql[HG][HD / 32];
#pragma unroll
    for (int h = 0; h < HG; h++)
#pragma unroll
        for (int d = 0; d < HD / 32; d++) ql[h][d] = h < hn ? q[h][lane * dpl + d] : 0.0f;
    for (int k = warp; k < KT; k += nw) {
        const int a = at[k];
        float v[HG];
#pragma unroll
        for (int h = 0; h < HG; h++) v[h] = 0.0f;
        if (a >= 0) {
            const u32* kp = (const u32*)(base + (size_t)a * HD + lane * dpl);
#pragma unroll
            for (int d = 0; d < HD / 64; d++) {
                const u32 x = kp[d];
                const float x0 = __uint_as_float(x << 16), x1 = __uint_as_float(x & 0xffff0000u);
#pragma unroll
                for (int h = 0; h < HG; h++) {
                    v[h] = fmaf(ql[h][2 * d], x0, v[h]);
                    v[h] = fmaf(ql[h][2 * d + 1], x1, v[h]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < HG; h++) {
            for (int o = 16; o > 0; o >>= 1) v[h] += __shfl_xor_sync(FULL, v[h], o);
            if (lane == 0) s[h][k] = a >= 0 ? v[h] * scale : NEG;
        }
    }
    __syncthreads();
    // a warp a head: the tile's maximum, the weights, their sum
    if (warp < hn) {
        float m = NEG;
        for (int k = lane; k < KT; k += 32) m = fmaxf(m, s[warp][k]);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
        float d = 0.0f;
        for (int k = lane; k < KT; k += 32) {
            const float e = at[k] >= 0 ? expf(s[warp][k] - m) : 0.0f;
            s[warp][k] = e;
            d += e;
        }
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(FULL, d, o);
        if (lane == 0) {
            mt[warp] = m;
            dt[warp] = d;
        }
    }
    __syncthreads();
    if (tid < hn) {
        pr[tid * hstep] = mt[tid];
        pr[tid * hstep + 1] = dt[tid];
    }
    // the values: a thread a pair of dimensions
    for (int i = 2 * tid; i < HD; i += 2 * blockDim.x) {
        float o0[HG], o1[HG];
#pragma unroll
        for (int h = 0; h < HG; h++) o0[h] = o1[h] = 0.0f;
        for (int k = 0; k < KT; k++) {
            const int a = at[k];
            if (a < 0) continue;
            const u32 x = *(const u32*)(base + (size_t)a * HD + i);
            const float x0 = __uint_as_float(x << 16), x1 = __uint_as_float(x & 0xffff0000u);
#pragma unroll
            for (int h = 0; h < HG; h++) {
                const float e = s[h][k];
                o0[h] = fmaf(e, x0, o0[h]);
                o1[h] = fmaf(e, x1, o1[h]);
            }
        }
        for (int h = 0; h < hn; h++) {
            pr[h * hstep + 2 + i] = o0[h];
            pr[h * hstep + 3 + i] = o1[h];
        }
    }
}

// The tiles of a head and row joined under the head's sink, the inverse
// rotation, bf16, act_quant when `fp8`: the first plane of the output
// projection's rows (bf16 values: the second stays zero), and as f16 rows
// when `o16`. Grid (NH, rows), 256 threads.
extern "C" __global__ void hy_d4_merge(const float* __restrict__ part, int nt, const float* __restrict__ sink, const float* __restrict__ invf,
                                       int fp8, u16* __restrict__ po, u16* __restrict__ o16, const int* __restrict__ cr, int r0)
{
    PDL_PRO();
    __shared__ float val[HD];
    const int h = blockIdx.x, r = r0 + blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const float* pr = part + ((size_t)blockIdx.y * NH + h) * nt * (HD + 2);
    float m = sink[h], c[16], den;
    for (int t = 0; t < nt; t++) m = fmaxf(m, pr[(size_t)t * (HD + 2)]);
    den = expf(sink[h] - m);
    for (int t = 0; t < nt; t++) {
        const float d = pr[(size_t)t * (HD + 2) + 1];
        c[t] = d > 0.0f ? expf(pr[(size_t)t * (HD + 2)] - m) : 0.0f;
        den += c[t] * d;
    }
    const float inv = 1.0f / den;
    for (int i = tid; i < HD; i += blockDim.x) {
        float a = 0.0f;
        for (int t = 0; t < nt; t++)
            if (c[t] > 0.0f) a = fmaf(c[t], pr[(size_t)t * (HD + 2) + 2 + i], a);
        val[i] = a * inv;
    }
    __syncthreads();
    const size_t at = ((size_t)r * NH + h) * HD;
    for (int i0 = tid & ~31; i0 < HD; i0 += blockDim.x) {
        const int i = i0 + lane;
        float v = bfr(rot(val, i, HD, RD, invf, cr[0] + r, true));
        if (fp8) v = actq32(v);
        if (o16) o16[at + i] = f2h(v);
        else po[at + i] = f2bf(v);
    }
}

// A decode row's router and picks in one launch: a block a router row; the
// last to finish ranks sqrt(softplus(l)) + bias, weighs the picks by their own
// scores over their sum, and lays out k slots and the shared expert's (table
// entry E, weight 1) as `hy_moe_route1` does. Grid E, 128 threads.
extern "C" __global__ void __launch_bounds__(256) hy_d4_route1(const float* __restrict__ x, const float* __restrict__ Wr, float* __restrict__ logits, int E,
                                        const float* __restrict__ bias, const int* __restrict__ flag, int k, float route_scale, int norm,
                                        const HyJob* __restrict__ gu_t, const HyJob* __restrict__ dn_t, HyJob* __restrict__ gu_a,
                                        HyJob* __restrict__ dn_a, float* __restrict__ wsel, u64 qq0, u64 qq1, int pstride, u64 dnS,
                                        int bpj_gu, int bpj_dn, u32* __restrict__ counter, u32* __restrict__ zc_hits)
{
    PDL_PRO();
    __shared__ float sh[32];
    __shared__ int last;
    __shared__ int pick[33];
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    {
        const float4* w4 = (const float4*)(Wr + (size_t)e * H);
        const float4* x4 = (const float4*)x;
        float a = 0.0f;
        for (int i = tid; i < H / 4; i += blockDim.x) {
            const float4 u = w4[i], v = x4[i];
            a = fmaf(u.x, v.x, a);
            a = fmaf(u.y, v.y, a);
            a = fmaf(u.z, v.z, a);
            a = fmaf(u.w, v.w, a);
        }
        a = block_sum(a, sh);
        if (tid == 0) logits[e] = a;
    }
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(counter, 1u) == gridDim.x - 1;
        if (last) {
            __threadfence();
            *counter = 0u;
        }
    }
    __syncthreads();
    if (!last) return;
    if (tid < 32) {
        const float* bv = bias + (flag[0] ? (size_t)E : 0);
        float key[32], sc[32];
#pragma unroll
        for (int q = 0; q < 32; q++) {
            const int i = lane + 32 * q;
            key[q] = NEG;
            sc[q] = 0.0f;
            if (i < E) {
                const float l = __ldcg(logits + i);
                sc[q] = sqrtf(l > 20.0f ? l : log1pf(expf(l)));
                key[q] = sc[q] + bv[i];
            }
        }
        float tot = 0.0f, pw[32];
        for (int j = 0; j < k; j++) {
            float best = NEG, bs = 0.0f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int q = 0; q < 32; q++) {
                const int i = lane + 32 * q;
                if (key[q] > best) {
                    best = key[q];
                    bi = i;
                    bs = sc[q];
                }
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float v2 = __shfl_xor_sync(FULL, best, o), s2 = __shfl_xor_sync(FULL, bs, o);
                const int i2 = __shfl_xor_sync(FULL, bi, o);
                if (v2 > best || (v2 == best && i2 < bi)) {
                    best = v2;
                    bi = i2;
                    bs = s2;
                }
            }
#pragma unroll
            for (int q = 0; q < 32; q++)
                if (lane + 32 * q == bi) key[q] = NEG;
            if (lane == 0) pick[j] = bi;
            pw[j] = bs;
            tot += bs;
        }
        if (lane == 0) {
            const float dn = norm ? tot + 1e-20f : 1.0f;
            for (int j = 0; j < k; j++) wsel[j] = pw[j] / dn * route_scale;
            wsel[k] = 1.0f;
            pick[k] = E;
        }
    }
    __syncthreads();
    if (zc_hits) {
        for (int s = tid; s < k; s += blockDim.x) atomicAdd(zc_hits + pick[s], 1u);
    }
    for (int s = tid; s <= k; s += blockDim.x) {
        HyJob g = gu_t[pick[s]];
        HyJob d = dn_t[pick[s]];
        g.y = qq0 + (u64)s * pstride * 2;
        g.res = qq1 + (u64)s * pstride * 2;
        g.ystride = pstride;
        g.blk0 = s * bpj_gu;
        g.xoff = 0;
        d.y = dnS + (u64)s * H * 4;
        d.res = 0;
        d.ystride = H;
        d.blk0 = s * bpj_dn;
        d.xoff = s * pstride;
        gu_a[s] = g;
        dn_a[s] = d;
    }
}

// Every row's k picks and weights and the shared expert as pick k (entry E,
// weight 1) for the grouped launches. A warp a row, 256 threads.
extern "C" __global__ void hy_d4_topk(const float* __restrict__ logits, const float* __restrict__ bias, const int* __restrict__ flag, int n, int E,
                                      int k, float route_scale, int norm, int* __restrict__ pidx, float* __restrict__ pwt)
{
    PDL_PRO();
    const int lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= n) return;
    const float* L = logits + (size_t)r * E;
    const float* bv = bias + (flag[r] ? (size_t)E : 0);
    float key[32], sc[32];
#pragma unroll
    for (int q = 0; q < 32; q++) {
        const int i = lane + 32 * q;
        key[q] = NEG;
        sc[q] = 0.0f;
        if (i < E) {
            const float l = L[i];
            sc[q] = sqrtf(l > 20.0f ? l : log1pf(expf(l)));
            key[q] = sc[q] + bv[i];
        }
    }
    int* pi = pidx + (size_t)r * (k + 1);
    float* pw = pwt + (size_t)r * (k + 1);
    float tot = 0.0f;
    for (int j = 0; j < k; j++) {
        float best = NEG, bs = 0.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int q = 0; q < 32; q++) {
            const int i = lane + 32 * q;
            if (key[q] > best) {
                best = key[q];
                bi = i;
                bs = sc[q];
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(FULL, best, o), s2 = __shfl_xor_sync(FULL, bs, o);
            const int i2 = __shfl_xor_sync(FULL, bi, o);
            if (v2 > best || (v2 == best && i2 < bi)) {
                best = v2;
                bi = i2;
                bs = s2;
            }
        }
#pragma unroll
        for (int q = 0; q < 32; q++)
            if (lane + 32 * q == bi) key[q] = NEG;
        if (lane == 0) {
            pi[j] = bi;
            pw[j] = bs;
        }
        tot += bs;
    }
    if (lane == 0) {
        const float dn = norm ? tot + 1e-20f : 1.0f;
        for (int j = 0; j < k; j++) pw[j] = pw[j] / dn * route_scale;
        pi[k] = E;
        pw[k] = 1.0f;
    }
}

// Short streamed verification: the host builds the compact jobs, so only
// the stable expert order and gathered planes are needed. One block per
// pick (including shared); each warp ranks it by (expert, pick index).
// fold_norm already made the same two bf16 planes as hy_moe_gather.
extern "C" __global__ void hy_d4_verify_gather(const int* __restrict__ ids, int nk, int kk,
                                               const uint4* __restrict__ x0, const uint4* __restrict__ x1,
                                               int* __restrict__ pos, uint4* __restrict__ y0, uint4* __restrict__ y1)
{
    PDL_PRO();
    const int i = blockIdx.x, e = ids[i], lane = threadIdx.x & 31;
    int q = 0;
    for (int base = 0; base < nk; base += 32) {
        const int j = base + lane;
        const bool before = j < nk && (ids[j] < e || (ids[j] == e && j < i));
        q += __popc(__ballot_sync(FULL, before));
    }
    if (threadIdx.x == 0) pos[i] = q;
    // H is a multiple of 64; a uint4 holds eight bf16 values.
    const int src = (i / kk) * (H / 8), dst = q * (H / 8);
    for (int k = threadIdx.x; k < H / 8; k += blockDim.x) {
        y0[dst + k] = x0[src + k];
        y1[dst + k] = x1[src + k];
    }
}

// The n-gram memory onto the streams: y[r] = [key [NS][H], value [H]] as bf16;
// h[s] = bf16(h[s] + σ(±√|d|) · value), d the normed product of stream and key
// under their weights. A block a stream and row; rows under `flag` stay.
extern "C" __global__ void hy_d4_engram(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ qw,
                                        const float* __restrict__ kw, const int* __restrict__ flag, float eps)
{
    PDL_PRO();
    __shared__ float sh[32];
    const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    if (flag[r]) return;
    float* hs = h + ((size_t)r * NS + s) * H;
    const float* yr = y + (size_t)r * (NS + 1) * H;
    const float* ks = yr + (size_t)s * H;
    const float* val = yr + (size_t)NS * H;
    const float* qs = qw + (size_t)s * H;
    const float* kk = kw + (size_t)s * H;
    float hm = 0.0f, km = 0.0f, d = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const float a = hs[i], b = bfr(ks[i]);
        hm = fmaf(a, a, hm);
        km = fmaf(b, b, km);
        d += a * b * qs[i] * kk[i];
    }
    hm = block_sum(hm, sh);
    km = block_sum(km, sh);
    d = block_sum(d, sh);
    d *= rsqrtf(hm / (float)H + eps) * rsqrtf(km / (float)H + eps) * rsqrtf((float)H);
    const float root = sqrtf(fmaxf(fabsf(d), 1e-6f));
    const float gate = sigm(signbit(d) ? -root : root);
    for (int i = tid; i < H; i += blockDim.x) hs[i] = bfr(fmaf(gate, bfr(val[i]), hs[i]));
}

// f32 rows as f16 (through bf16 when `bf`): the prompt path's GEMM operands.
extern "C" __global__ void hy_d4_h16(const float* __restrict__ x, u16* __restrict__ o, u64 total, int bf)
{
    PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    o[i] = f2h(bf ? bfr(x[i]) : x[i]);
}

// The largest logit's place a row (the smaller on a tie). Grid rows, 1024 threads.
extern "C" __global__ void hy_d4_argmax(const float* __restrict__ lg, int vocab, int* __restrict__ out)
{
    PDL_PRO();
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* L = lg + (size_t)r * vocab;
    float v = NEG;
    int ix = 0x7fffffff;
    for (int i = tid; i < vocab; i += blockDim.x)
        if (L[i] > v) {
            v = L[i];
            ix = i;
        }
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(FULL, v, o);
        const int i2 = __shfl_xor_sync(FULL, ix, o);
        if (v2 > v || (v2 == v && i2 < ix)) {
            v = v2;
            ix = i2;
        }
    }
    if (lane == 0) {
        bv[warp] = v;
        bi[warp] = ix;
    }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < (int)(blockDim.x >> 5); w++)
            if (bv[w] > v || (bv[w] == v && bi[w] < ix)) {
                v = bv[w];
                ix = bi[w];
            }
        out[r] = ix;
    }
}

// ---- the drafter (DSpark): window-only blocks of the same kernels over a
// block of places, which all see each other (`blk` above)

// The streams' mean before a target layer, bf16, into column block j of the
// drafter's context rows. Grid (H / 256, n).
extern "C" __global__ void hy_d4_tap(const float* __restrict__ h, u16* __restrict__ out, int j, int ldo)
{
    PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= H) return;
    const float* hr = h + (size_t)r * NS * H;
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < NS; k++) a += hr[(size_t)k * H + i];
    out[(size_t)r * ldo + (size_t)j * H + i] = f2bf(a / (float)NS);
}

// bf16 rows of H, RMS-normed under `nw`, as planes. Grid n, 256 threads.
extern "C" __global__ void hy_d4_rms(const float* __restrict__ y, const float* __restrict__ nw, u16* __restrict__ p0,
                                     u16* __restrict__ p1, float eps)
{
    PDL_PRO();
    __shared__ float sh[32];
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* yr = y + (size_t)r * H;
    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const float v = bfr(yr[i]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, sh) / (float)H + eps);
    for (int i = tid; i < H; i += blockDim.x) put2(p0 + (size_t)r * H, p1 + (size_t)r * H, i, bfr(yr[i]) * inv * nw[i]);
}

// The Markov head's input for place i: the row of the token before it
// (ids[i]), as planes. One block of R threads.
extern "C" __global__ void hy_d4_mkrow(const u16* __restrict__ E16, int R, const int* __restrict__ ids, int i,
                                       u16* __restrict__ p0, u16* __restrict__ p1)
{
    PDL_PRO();
    const int j = threadIdx.x;
    if (j < R) put2(p0, p1, j, h2f(E16[(size_t)ids[i] * R + j]));
}

// Place i's draft: the first argmax of its logits and the bias, into
// ids[i + 1]. One block, 1024 threads.
extern "C" __global__ void hy_d4_pick(const float* __restrict__ lg, const float* __restrict__ mb, int V, int* __restrict__ ids, int i)
{
    PDL_PRO();
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    float best = NEG;
    int idx = 0x7fffffff;
    const float* l = lg + (size_t)i * V;
    for (int v = tid; v < V; v += blockDim.x) {
        const float x = l[v] + mb[v];
        if (x > best) {
            best = x;
            idx = v;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(FULL, best, o);
        const int oi = __shfl_xor_sync(FULL, idx, o);
        if (ob > best || (ob == best && oi < idx)) {
            best = ob;
            idx = oi;
        }
    }
    if (lane == 0) {
        bv[w] = best;
        bi[w] = idx;
    }
    __syncthreads();
    if (tid == 0) {
        for (int k = 1; k < (int)(blockDim.x >> 5); k++)
            if (bv[k] > bv[0] || (bv[k] == bv[0] && bi[k] < bi[0])) {
                bv[0] = bv[k];
                bi[0] = bi[k];
            }
        ids[i + 1] = bi[0];
    }
}

// How sure the drafter is of every place: sigmoid(W · [fold of the streams ;
// the Markov row of the token before]). Grid (places), 256 threads.
extern "C" __global__ void hy_d4_conf(const float* __restrict__ h, const float* __restrict__ pre, const float* __restrict__ W,
                                      const u16* __restrict__ E16, int R, const int* __restrict__ ids, float* __restrict__ out)
{
    PDL_PRO();
    __shared__ float sh[32];
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* hr = h + (size_t)r * NS * H;
    const float* pr = pre + (size_t)r * NM;
    float a = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = 0.0f;
#pragma unroll
        for (int q = 0; q < NS; q++) v = fmaf(pr[q], hr[(size_t)q * H + i], v);
        a = fmaf(v, W[i], a);
    }
    for (int i = tid; i < R; i += blockDim.x) a = fmaf(h2f(E16[(size_t)ids[r] * R + i]), W[H + i], a);
    a = block_sum(a, sh);
    if (tid == 0) out[r] = sigm(a);
}

// Expand the f16 q4tp row parameters in the same order as repack_on_card.
// Gate and up alternate in groups of eight; down keeps its original order.
extern "C" __global__ void hy_d4_ladder(const u16* a, const u16* b, float* dst, int rows, int pair) {
    PDL_PRO();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int sr = pair ? (r >> 4) * 8 + (r & 7) : r;
    const u16* src = pair && (r & 8) ? b : a;
    dst[2 * r] = h2f(src[2 * sr]);
    dst[2 * r + 1] = h2f(src[2 * sr + 1]);
}
