// Kernels of the FLiTo image-to-3D program on CUDA (`gpu_cuda/flito.rs`):
// row norms into the products' f16 operands, residuals, activations, the
// split of a projection into the flash kernel's layouts with the whole-vector
// RMS norms of q and k, a flash attention whose queries and keys differ in
// number (cross-attention), attention inside voxel windows, and the 3-D
// convolution's im2col and pixel shuffle. Tensors are row-major, tokens by
// channels; a voxel grid is [z][y][x] voxels by channels.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

#define INF __int_as_float(0x7f800000)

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

__device__ __forceinline__ u16 f2h_sat(float f) {
    return f2h(fminf(fmaxf(f, -65504.0f), 65504.0f));
}

__device__ __forceinline__ u32 pack2h(float a, float b) {
    return (u32)f2h(a) | ((u32)f2h(b) << 16);
}

__device__ __forceinline__ u32 pack2h_sat(float a, float b) {
    return pack2h(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(b, -65504.0f), 65504.0f));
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

__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }

__device__ __forceinline__ float act_of(float v, int act) {
    switch (act) {
    case 1: return 0.5f * v * (1.0f + erff(v * 0.70710678118f));
    case 2: return 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    case 3: return silu(v);
    default: return v;
    }
}

// A row of `width` normalized: mode 0 LayerNorm, 1 RMS norm, 2 none; times w
// and plus b when given; then the activation (0 none, 3 SiLU); into out (f16)
// and/or out32. A block a row (256 threads).
extern "C" __global__ void fl_norm(const float* __restrict__ x, u16* __restrict__ out, float* __restrict__ out32,
                                   const float* __restrict__ w, const float* __restrict__ b, int width, float eps,
                                   int mode, int act)
{
    const size_t r = blockIdx.x;
    const float* xr = x + r * width;
    float mean = 0.0f, inv = 1.0f;
    if (mode == 0) {
        float a = 0.0f;
        for (int i = threadIdx.x; i < width; i += blockDim.x) a += xr[i];
        mean = block_sum(a) / width;
        float q = 0.0f;
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            const float d = xr[i] - mean;
            q += d * d;
        }
        inv = rsqrtf(block_sum(q) / width + eps);
    } else if (mode == 1) {
        float q = 0.0f;
        for (int i = threadIdx.x; i < width; i += blockDim.x) q += xr[i] * xr[i];
        inv = rsqrtf(block_sum(q) / width + eps);
    }
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float y = (xr[i] - mean) * inv;
        if (w) y *= w[i];
        if (b) y += b[i];
        y = act_of(y, act);
        if (out) out[r * width + i] = f2h_sat(y);
        if (out32) out32[r * width + i] = y;
    }
}

// x[i] += g[i % width] · (y[i] + b[i % width]); g and b may be null.
extern "C" __global__ void fl_resid(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ g,
                                    const float* __restrict__ b, int width, u64 total)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = (int)(i % width);
    float v = y[i] + (b ? b[c] : 0.0f);
    if (g) v *= g[c];
    x[i] += v;
}

// fl_resid then fl_norm of the same rows (no activation), the row read once:
// x[r] += g · (y[r] + rb); out[r] = f16(norm(x[r]) · w + b). A block a row
// (256 threads), width at most 2048.
extern "C" __global__ void fl_resid_norm(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ g,
                                         const float* __restrict__ rb, u16* __restrict__ out,
                                         const float* __restrict__ w, const float* __restrict__ b, int width, float eps,
                                         int mode)
{
    const size_t r = blockIdx.x;
    float* xr = x + r * width;
    const float* yr = y + r * width;
    float v[8];
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int i = threadIdx.x + k * 256;
        v[k] = 0.0f;
        if (i < width) {
            float t = yr[i] + (rb ? rb[i] : 0.0f);
            if (g) t *= g[i];
            t = xr[i] + t;
            xr[i] = t;
            v[k] = t;
            a += mode == 0 ? t : t * t;
        }
    }
    float mean = 0.0f, inv;
    if (mode == 0) {
        mean = block_sum(a) / width;
        float q = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            if (threadIdx.x + k * 256 < width) {
                const float d = v[k] - mean;
                q += d * d;
            }
        }
        inv = rsqrtf(block_sum(q) / width + eps);
    } else {
        inv = rsqrtf(block_sum(a) / width + eps);
    }
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int i = threadIdx.x + k * 256;
        if (i < width) {
            float o = (v[k] - mean) * inv;
            if (w) o *= w[i];
            if (b) o += b[i];
            out[r * width + i] = f2h_sat(o);
        }
    }
}

// A narrow projection in f32: y[r][o] = Σ_j x[r][j] · w[o][j] + b[o], x f32
// [n][k], w f16 [m][k], a thread an output (the noise and the shape latents
// keep their f32 inputs, as on the host).
extern "C" __global__ void fl_lin_small(const float* __restrict__ x, const u16* __restrict__ w,
                                        const float* __restrict__ b, float* __restrict__ y, int k, int m, u64 total)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const u64 r = i / m;
    const int o = (int)(i - r * m);
    const float* xr = x + r * k;
    const u16* wr = w + (size_t)o * k;
    float a = 0.0f;
    for (int j = 0; j < k; j++) a = fmaf(xr[j], h2f(wr[j]), a);
    y[i] = a + (b ? b[o] : 0.0f);
}

// out = f16(act(y + b)) (with out), y = act(y + b) in place (without).
extern "C" __global__ void fl_act(float* __restrict__ y, const float* __restrict__ b, u16* __restrict__ out, int width,
                                  int act, u64 total)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = act_of(y[i] + (b ? b[i % width] : 0.0f), act);
    if (out) out[i] = f2h_sat(v);
    else y[i] = v;
}

// out[r][j] = f16(silu(y[r][j]) · y[r][f + j]) over n·f values.
extern "C" __global__ void fl_glu(const float* __restrict__ y, u16* __restrict__ out, int f, u64 total)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const u64 r = i / f, j = i - r * f;
    const float* yr = y + r * 2 * f;
    out[i] = f2h_sat(silu(yr[j]) * yr[f + j]);
}

// One part of a projection (`src` rows `stride` apart, `heads · hd` values
// from the row start, plus the bias) into a layout: 0 the flash kernel's Q
// ([h][n][hd]), 1 its K, 2 its V ([h][ns][hd] tiled), 3 plain f16 rows
// [n][heads · hd]. With `w` the whole vector is RMS-normed first (eps) and
// times w. A block a row (128 threads).
extern "C" __global__ void fl_heads(const float* __restrict__ src, int stride, const float* __restrict__ bias,
                                    const float* __restrict__ w, u16* __restrict__ out, int layout, int n, int ns,
                                    int heads, int hd, float eps)
{
    const int r = blockIdx.x, d = heads * hd;
    const float* s = src + (size_t)r * stride;
    float inv = 1.0f;
    if (w) {
        float q = 0.0f;
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            const float t = s[i] + (bias ? bias[i] : 0.0f);
            q += t * t;
        }
        inv = rsqrtf(block_sum(q) / d + eps);
    }
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float t = s[i] + (bias ? bias[i] : 0.0f);
        if (w) t = t * inv * w[i];
        const u16 o = f2h_sat(t);
        const int h = i / hd, e = i - h * hd;
        if (layout == 0) {
            out[((size_t)h * n + r) * hd + e] = o;
        } else if (layout == 1) {
            const int m = e >> 3, tig = (e & 7) >> 1;
            out[((size_t)h * n + r) * hd + (size_t)tig * (hd >> 2) + 2 * m + (e & 1)] = o;
        } else if (layout == 2) {
            const int jj = e >> 3, gid = e & 7;
            out[(size_t)h * ns * hd + ((size_t)(r >> 4) * 32 + gid * 4 + ((r & 7) >> 1)) * (hd >> 1) + jj * 4 +
                ((r & 15) >> 3) * 2 + (r & 1)] = o;
        } else {
            out[(size_t)r * d + i] = o;
        }
    }
}

__device__ __forceinline__ void mma_f16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#ifdef HD
#define NS (HD / 16)
#define ND (HD / 8)
#define PS 1024.0f
#define PS_LOG2 10.0f
// The H3 flash attention with shared key / value tiles (`h3_flash.cu`,
// `h3_flash2`) for `nq` queries over `nk` keys: Q [nh][nq][HD], K [nh][nk] in
// the split layout, V [nh][nks][HD] tiled with zeros past nk, AO f16
// [nq][nh · HD]. A block of W warps (blockDim.x / 32: 4 or 8) takes 16 W
// query rows of head blockIdx.y; its warps share each tile of BN keys,
// copied asynchronously into one of two stages while they work on the other
// (eight warps halve the tiles each query row costs the L2).
#define BN (HD <= 64 ? 64 : 32)
#define KCH (BN * HD / 8)
#define LOG2E 1.4426950408889634f

__device__ __forceinline__ int swz(int c) { return c ^ ((c >> 3) & 7); }

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void cp16(void* s, const void* g) {
    const u32 sa = (u32)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(g));
}

template <int W>
__device__ __forceinline__ void flash_body(const u16* __restrict__ Q, const u16* __restrict__ K, const u16* __restrict__ V,
                                           u16* __restrict__ AO, int nq, int nk, int nks, int nh, float scale)
{
    __shared__ __align__(16) uint4 sK[2][KCH];
    __shared__ __align__(16) uint4 sV[2][KCH];
    constexpr int nthr = 32 * W;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int h = blockIdx.y;
    const int q0 = ((int)blockIdx.x * W + warp) * 16;
    const u16* Kg = K + (size_t)h * nk * HD;
    const u16* Vg = V + (size_t)h * nks * HD;
    const int nsub = nks >> 4;
    const int rA = q0 + gid, rB = q0 + gid + 8;
    const u16* Qp = Q + (size_t)h * nq * HD;
    const u16* qA = Qp + (size_t)min(rA, nq - 1) * HD + 2 * tig;
    const u16* qB = Qp + (size_t)min(rB, nq - 1) * HD + 2 * tig;
    u32 qa[NS][4];
#pragma unroll
    for (int s = 0; s < NS; s++) {
        qa[s][0] = *(const u32*)(qA + 16 * s);
        qa[s][1] = *(const u32*)(qB + 16 * s);
        qa[s][2] = *(const u32*)(qA + 16 * s + 8);
        qa[s][3] = *(const u32*)(qB + 16 * s + 8);
    }
    float o[ND][4];
#pragma unroll
    for (int j = 0; j < ND; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float mA = -INF, mB = -INF, lA = 0.0f, lB = 0.0f;
    const float sl = scale * LOG2E;
    auto load = [&](int st, int k0) {
#pragma unroll
        for (int c = tid; c < KCH; c += nthr) {
            const int row = c / (HD / 8), cc = c - row * (HD / 8);
            cp16(&sK[st][swz(c)], Kg + (size_t)min(k0 + row, nk - 1) * HD + cc * 8);
            const int sub = c / (2 * HD), w = c - sub * (2 * HD);
            cp16(&sV[st][swz(c)], Vg + (size_t)min((k0 >> 4) + sub, nsub - 1) * (16 * HD) + w * 8);
        }
        asm volatile("cp.async.commit_group;");
    };
    const int nt = (nk + BN - 1) / BN;
    load(0, 0);
    for (int t = 0; t < nt; t++) {
        if (t + 1 < nt) {
            load((t + 1) & 1, (t + 1) * BN);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
        const uint4* tk = sK[t & 1];
        const uint4* tv = sV[t & 1];
        // the tile's scores, then one running max and one rescale for all
        // of its keys
        float sA[BN / 16][4], sB[BN / 16][4];
#pragma unroll
        for (int u = 0; u < BN / 16; u++) {
            const int k0 = t * BN + u * 16;
            if (k0 >= nk) {
#pragma unroll
                for (int i = 0; i < 4; i++) sA[u][i] = sB[u][i] = -INF;
                continue;
            }
            const int ra = (16 * u + gid) * (HD / 8) + tig * (HD / 32), rb = ra + 8 * (HD / 8);
            float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < NS; s += 2) {
                const uint4 a = tk[swz(ra + (s >> 1))], b = tk[swz(rb + (s >> 1))];
                mma_f16(c0, qa[s][0], qa[s][1], qa[s][2], qa[s][3], a.x, a.y);
                mma_f16(c1, qa[s][0], qa[s][1], qa[s][2], qa[s][3], b.x, b.y);
                mma_f16(c0, qa[s + 1][0], qa[s + 1][1], qa[s + 1][2], qa[s + 1][3], a.z, a.w);
                mma_f16(c1, qa[s + 1][0], qa[s + 1][1], qa[s + 1][2], qa[s + 1][3], b.z, b.w);
            }
            sA[u][0] = c0[0];
            sA[u][1] = c0[1];
            sA[u][2] = c1[0];
            sA[u][3] = c1[1];
            sB[u][0] = c0[2];
            sB[u][1] = c0[3];
            sB[u][2] = c1[2];
            sB[u][3] = c1[3];
        }
        // raw scores: the scale goes into the exponent's FMA below; only the
        // last tile has keys past nk
        if ((t + 1) * BN > nk) {
#pragma unroll
            for (int u = 0; u < BN / 16; u++) {
                const int kc = t * BN + u * 16 + 2 * tig;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int key = kc + (i & 1) + (i >> 1) * 8;
                    if (key >= nk) sA[u][i] = sB[u][i] = -INF;
                }
            }
        }
        float tA = -INF, tB = -INF;
#pragma unroll
        for (int u = 0; u < BN / 16; u++) {
            tA = fmaxf(tA, fmaxf(fmaxf(sA[u][0], sA[u][1]), fmaxf(sA[u][2], sA[u][3])));
            tB = fmaxf(tB, fmaxf(fmaxf(sB[u][0], sB[u][1]), fmaxf(sB[u][2], sB[u][3])));
        }
        tA = fmaxf(tA, __shfl_xor_sync(0xffffffffu, tA, 1));
        tB = fmaxf(tB, __shfl_xor_sync(0xffffffffu, tB, 1));
        tA = fmaxf(tA, __shfl_xor_sync(0xffffffffu, tA, 2));
        tB = fmaxf(tB, __shfl_xor_sync(0xffffffffu, tB, 2));
        const float nA = fmaxf(mA, tA), nB = fmaxf(mB, tB);
        const float fA = ex2((mA - nA) * sl), fB = ex2((mB - nB) * sl);
        mA = nA;
        mB = nB;
        // e = 2^((s - max) · sl) · PS, the f16 operand's scale folded in
        const float cA = PS_LOG2 - nA * sl, cB = PS_LOG2 - nB * sl;
        lA *= fA;
        lB *= fB;
        if (fA != 1.0f || fB != 1.0f) {
#pragma unroll
            for (int j = 0; j < ND; j++) {
                o[j][0] *= fA;
                o[j][1] *= fA;
                o[j][2] *= fB;
                o[j][3] *= fB;
            }
        }
#pragma unroll
        for (int u = 0; u < BN / 16; u++) {
            if (t * BN + u * 16 >= nk) continue;
            float eA[4], eB[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                eA[i] = ex2(fmaf(sA[u][i], sl, cA));
                eB[i] = ex2(fmaf(sB[u][i], sl, cB));
            }
            lA += (eA[0] + eA[1]) + (eA[2] + eA[3]);
            lB += (eB[0] + eB[1]) + (eB[2] + eB[3]);
            const u32 p0 = pack2h(eA[0], eA[1]), p1 = pack2h(eB[0], eB[1]);
            const u32 p2 = pack2h(eA[2], eA[3]), p3 = pack2h(eB[2], eB[3]);
            const int vb = u * (2 * HD) + lane * (HD / 16);
#pragma unroll
            for (int j = 0; j < ND; j += 2) {
                const uint4 v = tv[swz(vb + (j >> 1))];
                mma_f16(o[j], p0, p1, p2, p3, v.x, v.y);
                mma_f16(o[j + 1], p0, p1, p2, p3, v.z, v.w);
            }
        }
        // the stage is refilled two tiles on
        __syncthreads();
    }
    lA += __shfl_xor_sync(0xffffffffu, lA, 1);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1);
    lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    const float iA = 1.0f / lA, iB = 1.0f / lB;
    const size_t inner = (size_t)nh * HD;
    u16* oA = AO + (size_t)rA * inner + (size_t)h * HD + 2 * tig;
    u16* oB = AO + (size_t)rB * inner + (size_t)h * HD + 2 * tig;
#pragma unroll
    for (int j = 0; j < ND; j++) {
        if (rA < nq) *(u32*)(oA + 8 * j) = pack2h_sat(o[j][0] * iA, o[j][1] * iA);
        if (rB < nq) *(u32*)(oB + 8 * j) = pack2h_sat(o[j][2] * iB, o[j][3] * iB);
    }
}

#ifndef FL_MINB
#define FL_MINB 2
#endif
extern "C" __global__ void __launch_bounds__(128, 2 * FL_MINB) fl_flash(const u16* __restrict__ Q, const u16* __restrict__ K,
                                                           const u16* __restrict__ V, u16* __restrict__ AO, int nq,
                                                           int nk, int nks, int nh, float scale)
{
    flash_body<4>(Q, K, V, AO, nq, nk, nks, nh, scale);
}

extern "C" __global__ void __launch_bounds__(256, FL_MINB) fl_flash8(const u16* __restrict__ Q, const u16* __restrict__ K,
                                                            const u16* __restrict__ V, u16* __restrict__ AO, int nq,
                                                            int nk, int nks, int nh, float scale)
{
    flash_body<8>(Q, K, V, AO, nq, nk, nks, nh, scale);
}

// Attention inside voxel windows: `order` lists the tokens window by window,
// `win` each position's window, `starts` the windows' offsets. A thread a
// (position, head); q, k, v plain f16 rows [n][nh · HD], AO likewise.
extern "C" __global__ void fl_window(const u16* __restrict__ q, const u16* __restrict__ k, const u16* __restrict__ v,
                                     u16* __restrict__ AO, const u32* __restrict__ order, const u32* __restrict__ win,
                                     const u32* __restrict__ starts, int n, int nh, float scale)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y;
    if (p >= n) return;
    const size_t d = (size_t)nh * HD;
    const u32 t = order[p], w = win[p];
    const u32 a = starts[w], e = starts[w + 1];
    float qv[HD], ov[HD];
    const u16* qr = q + t * d + h * HD;
#pragma unroll
    for (int j = 0; j < HD; j++) {
        qv[j] = h2f(qr[j]) * scale;
        ov[j] = 0.0f;
    }
    float m = -INF, l = 0.0f;
    for (u32 i = a; i < e; i++) {
        const u32 s = order[i];
        const u16* kr = k + s * d + h * HD;
        float sc = 0.0f;
#pragma unroll
        for (int j = 0; j < HD; j++) sc += qv[j] * h2f(kr[j]);
        const float nm = fmaxf(m, sc), f = expf(m - nm), pe = expf(sc - nm);
        l = l * f + pe;
        m = nm;
        const u16* vr = v + s * d + h * HD;
#pragma unroll
        for (int j = 0; j < HD; j++) ov[j] = ov[j] * f + pe * h2f(vr[j]);
    }
    const float il = 1.0f / l;
    u16* orow = AO + t * d + h * HD;
#pragma unroll
    for (int j = 0; j < HD; j++) orow[j] = f2h_sat(ov[j] * il);
}
#endif

// im2col of a 3-D grid [s³][ci] (f16, ci a multiple of 8) for a 3x3x3
// convolution with zero padding, tap-major: cols [s³][27 · ci], column
// ((dz · 3 + dy) · 3 + dx) · ci + c (the kernel's planes reordered to match).
// A thread moves eight channels of one tap as one 16-byte load and store.
extern "C" __global__ void fl_im2col3(const uint4* __restrict__ x, uint4* __restrict__ col, int s, int c8, u64 total)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = (int)(i % c8);
    const u64 r = i / c8;
    const int kk = (int)(r % 27);
    const u64 vox = r / 27;
    const int xx = (int)(vox % s), yy = (int)((vox / s) % s), zz = (int)(vox / ((u64)s * s));
    const int iz = zz + kk / 9 - 1, iy = yy + (kk / 3) % 3 - 1, ix = xx + kk % 3 - 1;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (iz >= 0 && iy >= 0 && ix >= 0 && iz < s && iy < s && ix < s) v = x[(((u64)iz * s + iy) * s + ix) * c8 + c];
    col[i] = v;
}

// TRELLIS's 3-D pixel shuffle on token-major grids: x [s³][8c] → y [(2s)³][c],
// sub-channel (dz, dy, dx) = dz · 4 + dy · 2 + dx of each channel's eight.
extern "C" __global__ void fl_shuffle3(const float* __restrict__ x, float* __restrict__ y, int s, int c, u64 total)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = 2 * s;
    const int ch = (int)(i % c);
    const u64 vox = i / c;
    const int X = (int)(vox % t), Y = (int)((vox / t) % t), Z = (int)(vox / ((u64)t * t));
    const int sub = (Z & 1) * 4 + (Y & 1) * 2 + (X & 1);
    y[i] = x[((((u64)(Z >> 1) * s + (Y >> 1)) * s + (X >> 1)) * c + ch) * 8 + sub];
}

// y[r · ld + i] = x[r · width + i] (a block of rows into a wider buffer).
extern "C" __global__ void fl_rows(const float* __restrict__ x, float* __restrict__ y, int width, int ld, u64 total)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const u64 r = i / width, c = i - r * width;
    y[r * ld + c] = x[i];
}

// The heads' raw outputs as Gaussians, planar: xyz [N][3], rot [N][4] (unit,
// w first), scale [N][3], opacity [N], its logit [N], sh [N][48] one after
// another in `out`. `per` Gaussians a cell, offsets within `region` of it.
extern "C" __global__ void fl_gauss(const float* __restrict__ shape, const float* __restrict__ color,
                                    const float* __restrict__ cells, float* __restrict__ out, int total, int per,
                                    float region, float sscale, float smin, float obias)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float* s = shape + (size_t)i * 10;
    const float* c = cells + (size_t)(i / per) * 3;
    const size_t N = total;
    float* xyz = out;
    float* rot = xyz + 3 * N;
    float* sc = rot + 4 * N;
    float* op = sc + 3 * N;
    float* lg = op + N;
    float* sh = lg + N;
    for (int d = 0; d < 3; d++) xyz[(size_t)i * 3 + d] = (2.0f / (1.0f + expf(-s[d])) - 1.0f) * region + c[d];
    const float q0 = s[3], q1 = s[4], q2 = s[5], q3 = s[6];
    const float inv = 1.0f / fmaxf(sqrtf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3), 1e-12f);
    rot[(size_t)i * 4] = q0 * inv;
    rot[(size_t)i * 4 + 1] = q1 * inv;
    rot[(size_t)i * 4 + 2] = q2 * inv;
    rot[(size_t)i * 4 + 3] = q3 * inv;
    for (int d = 0; d < 3; d++) {
        const float v = sscale / (1.0f + expf(-s[7 + d]));
        sc[(size_t)i * 3 + d] = sqrtf(v * v + smin * smin);
    }
    const float* col = color + (size_t)i * 49;
    const float z = col[0] + obias;
    lg[i] = z;
    op[i] = 1.0f / (1.0f + expf(-z));
    for (int k = 0; k < 48; k++) sh[(size_t)i * 48 + k] = col[1 + k];
}
