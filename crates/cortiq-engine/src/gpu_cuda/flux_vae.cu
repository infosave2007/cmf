// Kernels of the FLUX-class VAE chain on CUDA (`gpu_cuda/flux_vae.rs`), over
// channels-last tensors [h · w][c]: a convolution whose tile gathers its taps
// itself and multiplies on the tensor cores (`fv_conv`), GroupNorm in three
// passes (partial sums of the groups over chunks of pixels, the group's mean
// and inverse deviation, then the affine norm with an optional SiLU), a bias
// over token-major rows and the layout changes at the ends. The attention is
// TF32 products around its softmax.
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ u16 f2h_sat(float f) {
    u16 h;
    f = fminf(fmaxf(f, -65504.0f), 65504.0f);
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}

// c += A · B: A 16x16 row-major, B 16x8 column-major, both f16; c f32.
__device__ __forceinline__ void mma_f16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp16(void* s, const void* g) {
    const u32 sa = (u32)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(g));
}

#ifdef MMA
// A chunk of a stage lies at chunk ^ (chunk >> 3) & 7: the eight lanes of a
// quarter-warp load (rows 4 chunks apart) hit eight bank groups.
__device__ __forceinline__ int swz(int c) { return c ^ ((c >> 3) & 7); }

#define TM 64
#ifndef TN
#define TN 64
#endif
#define KB 32
#define RC 4
#define FN (TN / 16)

// Y [oh · ow][co] (= or +=, `acc`) of a k x k convolution (taps = k²: 9 or 1)
// over X f16 [h · w][ci] (ci a multiple of 16), plus the bias. W f16
// [co, padded to TN][taps][ci]. `mode`: 0 same size (zero padding), 1 over the
// nearest x2 enlargement, 2 stride 2 with one zero row and column on the far
// side. A block of four warps: TM pixels by TN channels, each warp 32 by TN / 2;
// a stage of KB values of a row of X's taps and of W in shared memory.
extern "C" __global__ void __launch_bounds__(128) fv_conv(const u16* __restrict__ X, const u16* __restrict__ W,
                                                          const float* __restrict__ bias, float* __restrict__ Y, int oh,
                                                          int ow, int h, int w, int ci, int co, int taps, int mode, int acc)
{
    __shared__ __align__(16) uint4 sA[2][TM * RC];
    __shared__ __align__(16) uint4 sB[2][TN * RC];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int np = oh * ow, K = taps * ci, p0 = blockIdx.x * TM, n0 = blockIdx.y * TN;
    const int nst = (K + KB - 1) / KB;
    // the pixels of this thread's two chunks, fixed for the whole K loop
    int oy[2], ox[2], live[2];
    for (int q = 0; q < 2; q++) {
        const int p = p0 + (tid + 128 * q) / RC;
        live[q] = p < np;
        oy[q] = p / ow;
        ox[q] = p - oy[q] * ow;
    }
    const uint4 zero = make_uint4(0, 0, 0, 0);
    #define FILL(st, kb)                                                                                                \
        for (int q = 0; q < 2; q++) {                                                                                   \
            const int ch = tid + 128 * q, j = ch & (RC - 1), kc = (kb)*KB + 8 * j;                                      \
            const uint4* src = 0;                                                                                       \
            if (kc < K && live[q]) {                                                                                    \
                const int tap = kc / ci, c = kc - tap * ci;                                                             \
                int sy = oy[q], sx = ox[q];                                                                             \
                bool in = true;                                                                                         \
                if (taps == 9) {                                                                                        \
                    const int ky = tap / 3, kx = tap - 3 * ky;                                                          \
                    if (mode == 2) {                                                                                    \
                        sy = 2 * sy + ky;                                                                               \
                        sx = 2 * sx + kx;                                                                               \
                        in = sy < h && sx < w;                                                                          \
                    } else {                                                                                            \
                        sy += ky - 1;                                                                                   \
                        sx += kx - 1;                                                                                   \
                        in = sy >= 0 && sx >= 0 && sy < oh && sx < ow;                                                  \
                        if (mode == 1) {                                                                                \
                            sy >>= 1;                                                                                   \
                            sx >>= 1;                                                                                   \
                        }                                                                                               \
                    }                                                                                                   \
                }                                                                                                       \
                if (in) src = (const uint4*)(X + ((size_t)sy * w + sx) * ci + c);                                       \
            }                                                                                                           \
            if (src) cp16(&sA[st][swz(ch)], src);                                                                       \
            else sA[st][swz(ch)] = zero;                                                                                \
        }                                                                                                               \
        for (int q = 0; q < TN * RC / 128; q++) {                                                                       \
            const int ch = tid + 128 * q, j = ch & (RC - 1), kc = (kb)*KB + 8 * j;                                      \
            if (kc < K) cp16(&sB[st][swz(ch)], W + (size_t)(n0 + ch / RC) * K + kc);                                    \
            else sB[st][swz(ch)] = zero;                                                                                \
        }                                                                                                               \
        asm volatile("cp.async.commit_group;");
    float a[2][FN][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < FN; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) a[i][j][e] = 0.0f;
    const int mr = (warp >> 1) * 32, nc = (warp & 1) * (TN / 2);
    FILL(0, 0)
    for (int kb = 0; kb < nst; kb++) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        const int cur = kb & 1;
        if (kb + 1 < nst) {
            FILL(cur ^ 1, kb + 1)
        }
        const u32* A = (const u32*)sA[cur];
        const u32* B = (const u32*)sB[cur];
#pragma unroll
        for (int kk = 0; kk < KB / 16; kk++) {
            u32 ar[2][4], br[FN][2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int r = mr + 16 * i + gid;
                ar[i][0] = A[4 * swz(r * RC + 2 * kk) + tig];
                ar[i][1] = A[4 * swz((r + 8) * RC + 2 * kk) + tig];
                ar[i][2] = A[4 * swz(r * RC + 2 * kk + 1) + tig];
                ar[i][3] = A[4 * swz((r + 8) * RC + 2 * kk + 1) + tig];
            }
#pragma unroll
            for (int j = 0; j < FN; j++) {
                const int r = nc + 8 * j + gid;
                br[j][0] = B[4 * swz(r * RC + 2 * kk) + tig];
                br[j][1] = B[4 * swz(r * RC + 2 * kk + 1) + tig];
            }
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < FN; j++) mma_f16(a[i][j], ar[i][0], ar[i][1], ar[i][2], ar[i][3], br[j][0], br[j][1]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < FN; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int p = p0 + mr + 16 * i + gid + 8 * (e >> 1), n = n0 + nc + 8 * j + 2 * tig + (e & 1);
                if (p < np && n < co) {
                    float* o = Y + (size_t)p * co + n;
                    *o = (acc ? *o : 0.0f) + a[i][j][e] + bias[n];
                }
            }
}

#endif

// The taps of pixels p0.. of the same convolution as rows cols f16 [np][taps · ci]
// (cards without the kernel above multiply them with cuBLAS). A thread a value.
extern "C" __global__ void fv_cols(const u16* __restrict__ X, u16* __restrict__ cols, int oh, int ow, int h, int w, int ci,
                                   int taps, int mode, u32 p0, u32 total)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const u32 K = (u32)taps * ci, r = i / K, k = i - r * K, p = p0 + r;
    const int tap = k / ci, c = k - tap * ci, oy = p / ow, ox = p - (u32)oy * ow;
    int sy = oy, sx = ox;
    bool in = true;
    if (taps == 9) {
        const int ky = tap / 3, kx = tap - 3 * ky;
        if (mode == 2) {
            sy = 2 * oy + ky;
            sx = 2 * ox + kx;
            in = sy < h && sx < w;
        } else {
            sy += ky - 1;
            sx += kx - 1;
            in = sy >= 0 && sx >= 0 && sy < oh && sx < ow;
            if (mode == 1) {
                sy >>= 1;
                sx >>= 1;
            }
        }
    }
    cols[i] = in ? X[((size_t)sy * w + sx) * ci + c] : (u16)0;
}

// W f16 [co, padded][taps][cip] of weights [co][ci][taps], zero past co and ci.
extern "C" __global__ void fv_weights(const float* __restrict__ src, u16* __restrict__ dst, int co, int ci, int cip,
                                      int taps, u32 total)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const u32 K = (u32)taps * cip, o = i / K, k = i - o * K, t = k / cip, c = k - t * cip;
    dst[i] = o < (u32)co && c < (u32)ci ? f2h_sat(src[((size_t)o * ci + c) * taps + t]) : (u16)0;
}

// Planes [c][n] f32 as f16 rows [n][cip], zero past c.
extern "C" __global__ void fv_in(const float* __restrict__ src, u16* __restrict__ dst, int c, int cip, u32 n, u32 total)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const u32 p = i / cip, ch = i - p * cip;
    dst[i] = ch < (u32)c ? f2h_sat(src[(size_t)ch * n + p]) : (u16)0;
}

// Rows [n][c] f32 as planes [c][n].
extern "C" __global__ void fv_out(const float* __restrict__ src, float* __restrict__ dst, int c, u32 n, u32 total)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const u32 ch = i / n, p = i - ch * n;
    dst[i] = src[(size_t)p * c + ch];
}

extern "C" __global__ void fv_cast(const float* __restrict__ src, u16* __restrict__ dst, u32 total)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = f2h_sat(src[i]);
}

// Sum and sum of squares of every group of C channels over the pixels of chunk
// `blockIdx.x` (`rows` of them) of x [hw][C], into part[(g · nchunk + b) · 2 ..].
// C at most 512. A block of 256.
extern "C" __global__ void fv_gn_part_l(const float* __restrict__ x, double* __restrict__ part, int C, int groups, u32 hw,
                                        int rows, int nchunk)
{
    __shared__ float ss[512], qq[512];
    const int tid = threadIdx.x, b = blockIdx.x, per = C / groups;
    const u32 r0 = (u32)b * rows, r1 = min(hw, r0 + rows);
    float s[2] = {0.0f, 0.0f}, q[2] = {0.0f, 0.0f};
    const bool whole = 256 % C == 0;
    if (whole) {
        for (size_t e = (size_t)r0 * C + tid; e < (size_t)r1 * C; e += 256) {
            const float v = x[e];
            s[0] += v;
            q[0] += v * v;
        }
    } else {
        for (u32 r = r0; r < r1; r++)
            for (int k = 0; k < 2; k++)
                if (tid + 256 * k < C) {
                    const float v = x[(size_t)r * C + tid + 256 * k];
                    s[k] += v;
                    q[k] += v * v;
                }
    }
    ss[tid] = s[0];
    qq[tid] = q[0];
    ss[256 + tid] = s[1];
    qq[256 + tid] = q[1];
    __syncthreads();
    if (tid < groups) {
        double a = 0.0, d = 0.0;
        const int reps = whole ? 256 / C : 1;
        for (int rep = 0; rep < reps; rep++)
            for (int c = 0; c < per; c++) {
                const int i = rep * C + tid * per + c;
                a += ss[i];
                d += qq[i];
            }
        part[((size_t)tid * nchunk + b) * 2] = a;
        part[((size_t)tid * nchunk + b) * 2 + 1] = d;
    }
}

// out = (x - mean) · inv · w[c] + b[c] over [hw][C], SiLU under `silu`, f16
// under `half`, else f32.
extern "C" __global__ void fv_gn_apply_l(const float* __restrict__ x, void* __restrict__ out, const float* __restrict__ stats,
                                         const float* __restrict__ w, const float* __restrict__ b, int C, int per, int silu,
                                         int half, u32 total)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = (int)(i % (u32)C), g = c / per;
    float v = (x[i] - stats[2 * g]) * stats[2 * g + 1] * w[c] + b[c];
    if (silu) v = v / (1.0f + __expf(-v));
    if (half) ((u16*)out)[i] = f2h_sat(v);
    else ((float*)out)[i] = v;
}

// stats[g] = (mean, 1 / sqrt(var + eps)) of group g from its partial sums.
// A warp a group.
extern "C" __global__ void fv_gn_fin(const double* __restrict__ part, float* __restrict__ stats, int nchunk, double count, float eps)
{
    const int g = blockIdx.x, lane = threadIdx.x;
    double s = 0.0, q = 0.0;
    for (int b = lane; b < nchunk; b += 32) {
        s += part[((u64)g * nchunk + b) * 2];
        q += part[((u64)g * nchunk + b) * 2 + 1];
    }
    for (int k = 16; k > 0; k >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, k);
        q += __shfl_xor_sync(0xffffffffu, q, k);
    }
    if (lane == 0) {
        const double mean = s / count;
        double var = q / count - mean * mean;
        if (var < 0.0) var = 0.0;
        stats[2 * g] = (float)mean;
        stats[2 * g + 1] = (float)(1.0 / sqrt(var + (double)eps));
    }
}

// y[i] += b[i % c] over token-major rows of `c`.
extern "C" __global__ void fv_bias_rows(float* __restrict__ y, const float* __restrict__ b, int c, u64 total)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    y[i] += b[i % c];
}

// Qwen-Image-2.1's RMS norm over the channels of each position of NCHW
// [c][hw]: x / max(|x|, 1e-12) * sqrt(c) * gamma[ch], SiLU under `silu`; `out`
// may be `x`. A thread a position.
extern "C" __global__ void fv_rms_ch(const float* x, float* out, const float* __restrict__ gamma, int c, u64 hw, int silu)
{
    const u64 p = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= hw) return;
    float ss = 0.0f;
    for (int ch = 0; ch < c; ch++) {
        const float v = x[(u64)ch * hw + p];
        ss += v * v;
    }
    const float inv = sqrtf((float)c) / fmaxf(sqrtf(ss), 1e-12f);
    for (int ch = 0; ch < c; ch++) {
        float v = x[(u64)ch * hw + p] * inv * gamma[ch];
        if (silu) v = v / (1.0f + __expf(-v));
        out[(u64)ch * hw + p] = v;
    }
}

// DupUp of a block input `src` [cin][h][w] added onto `dst` [cout][2h][2w]:
// dst[o, 2y+sy, 2x+sx] += src[(o·f·4 + (f−1)·4 + 2·sy + sx) / repeats, y, x],
// f the temporal factor, repeats = cout·f·4 / cin. A thread a value.
extern "C" __global__ void fv_dupup_add(float* __restrict__ dst, const float* __restrict__ src, int cin, int cout, int ft,
                                        int h, int w, u64 total)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int w2 = 2 * w;
    const u64 hw2 = (u64)4 * h * w;
    const int o = (int)(i / hw2);
    const u64 r = i - (u64)o * hw2;
    const int yy = (int)(r / w2), xx = (int)(r % w2);
    const int factor = ft * 4, repeats = cout * factor / cin;
    const int j = o * factor + (ft - 1) * 4 + 2 * (yy & 1) + (xx & 1);
    dst[i] += src[(u64)(j / repeats) * h * w + (u64)(yy >> 1) * w + (xx >> 1)];
}
