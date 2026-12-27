// GLM-5.4 (`glm_loop`) on CUDA (`gpu_cuda/hyb/glm_loop.rs`): the stages of a layer's visit between the hybrid arm's
// tensor-core products. The semantics are `glm_loop.rs`'s host stack. `cr` has two numbers a row: where its
// conversation's caches begin, and its position in the conversation; the rows of a call may belong to several. Everything a
// later token reads is stored by position, so a conversation goes back by its position alone (but for the delta layers below).
//
// Compiled by NVRTC with H (hidden), NH (heads), NP and RD (a head's plain and rotated channels), VD (a value's), LR (the
// keys' rank), QL (the queries'), NI x ID (the index heads). Names start with hy_: dependent launches (PDL) know them.
//
// And with what Ling-3.3-flash (`ling3.rs`) has beside: BL (positions a key of the index stands for), MAPS (the heads' maps are f16
// rows, no kv_b nibbles), XG and XGK (the experts' groups, and how many of them a row chooses in), XH (the heads of its delta
// layers).
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;
#define FULL 0xffffffffu
// a bank row: the normed latent, then the rotated key
#define D (LR + RD)
#define HK (NP + RD)
#define HV (NP + VD)
// keys an attention tile has
#define KT 128
#define NEG -3.0e38f
#ifndef BL
#define BL 1
#endif
// the keys the index scores for a row: its complete blocks
#define KEYS(r) ((POS(r) + 1) / BL)
// a row's conversation in the caches, and its position there
#define BASE(r) cr[2 * (r)]
#define POS(r) cr[2 * (r) + 1]
// threads a block of a row's stage has, and the channels each of them holds
#define RT 1024
#define PER ((H + RT - 1) / RT)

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
    const u32 b = __float_as_uint(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) return (u16)((b >> 16) | 0x40u);
    return (u16)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
#endif
}
__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float((u32)h << 16); }
__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
}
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

// Lane j is left with the sum of v[j] over its warp's lanes: 31 exchanges for 32 sums.
template <int O>
__device__ __forceinline__ void crossed(float* v)
{
    const bool up = threadIdx.x & O;
#pragma unroll
    for (int j = 0; j < O; j++) {
        const float a = v[j], b = v[j + O];
        v[j] = (up ? b : a) + __shfl_xor_sync(FULL, up ? a : b, O);
    }
    crossed<O / 2>(v);
}
template <>
__device__ __forceinline__ void crossed<0>(float*) {}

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

// A row a block of RT threads holds in registers, RMS-normed under `nw` into what is given of: f32, the two planes, f16,
// and the host's memory.
__device__ __forceinline__ void norm_out(const float* v, const float* __restrict__ nw, float eps, float* __restrict__ x,
                                         u16* __restrict__ p0, u16* __restrict__ p1, u16* __restrict__ x16, float* __restrict__ hx, float* sh)
{
    const int tid = threadIdx.x;
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < PER; q++)
        if (q * RT + tid < H) ss = fmaf(v[q], v[q], ss);
    const float inv = rsqrtf(block_sum(ss, sh) / (float)H + eps);
#pragma unroll
    for (int q = 0; q < PER; q++) {
        const int i = q * RT + tid;
        if (i >= H) continue;
        const float o = v[q] * inv * nw[i];
        if (x) x[i] = o;
        if (p0) put2(p0, p1, i, o);
        if (x16) x16[i] = f2h(o);
        if (hx) hx[i] = o;
    }
    // the host reads its copy as soon as the picks behind it are there
    if (hx) __threadfence_system();
}

#define ROW(p, r) ((p) ? (p) + (size_t)(r) * H : (p))

// h[r] += y[r] (none: as it is), then the norm. A block a row, RT threads.
extern "C" __global__ void hy_gl_norm(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ nw, float eps,
                                      float* __restrict__ x, u16* __restrict__ p0, u16* __restrict__ p1, u16* __restrict__ x16, float* __restrict__ hx)
{
    PDL_PRO();
    __shared__ float sh[32];
    const int r = blockIdx.x, tid = threadIdx.x;
    float* hr = h + (size_t)r * H;
    const float* yr = ROW(y, r);
    float v[PER];
#pragma unroll
    for (int q = 0; q < PER; q++) {
        const int i = q * RT + tid;
        if (i >= H) continue;
        v[q] = hr[i];
        if (yr) hr[i] = v[q] = v[q] + yr[i];
    }
    if (nw) norm_out(v, nw, eps, ROW(x, r), ROW(p0, r), ROW(p1, r), ROW(x16, r), ROW(hx, r), sh);
}

// h[r] += its picks' rows by their weights (0: the row is not here), the shared expert's row, and what the host adds; then
// the next visit's norm. `ys`: the routed rows in the experts' order (`pos`), then the shared expert's. A block a row, RT threads.
extern "C" __global__ void hy_gl_out(float* __restrict__ h, const float* __restrict__ ys, const float* __restrict__ pwt, const int* __restrict__ pos,
                                     int n, int k, const float* __restrict__ extra, const float* __restrict__ nw, float eps,
                                     float* __restrict__ x, u16* __restrict__ p0, u16* __restrict__ p1)
{
    PDL_PRO();
    __shared__ float sh[32];
    __shared__ float w[32];
    __shared__ int at[32];
    const int r = blockIdx.x, tid = threadIdx.x;
    if (tid < k) {
        w[tid] = pwt[(size_t)r * k + tid];
        at[tid] = pos[(size_t)r * k + tid];
    }
    __syncthreads();
    float* hr = h + (size_t)r * H;
    const float* s = ys + (size_t)(n * k + r) * H;
    const float* er = ROW(extra, r);
    float v[PER], a[PER];
#pragma unroll
    for (int q = 0; q < PER; q++) {
        const int i = q * RT + tid;
        a[q] = i < H ? s[i] : 0.0f;
        v[q] = i < H ? hr[i] : 0.0f;
    }
    // four picks' rows on their way at a time; what is read for a pick that is not here is not used
    for (int j0 = 0; j0 < k; j0 += 4) {
        float y[4][PER], wj[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            wj[j] = j0 + j < k ? w[j0 + j] : 0.0f;
            const float* yr = ys + (size_t)(j0 + j < k ? at[j0 + j] : 0) * H;
#pragma unroll
            for (int q = 0; q < PER; q++) y[j][q] = q * RT + tid < H ? yr[q * RT + tid] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int q = 0; q < PER; q++) a[q] = wj[j] != 0.0f ? fmaf(wj[j], y[j][q], a[q]) : a[q];
    }
#pragma unroll
    for (int q = 0; q < PER; q++) {
        const int i = q * RT + tid;
        if (i >= H) continue;
        if (er) a[q] += er[i];
        hr[i] = v[q] = v[q] + a[q];
    }
    if (nw) norm_out(v, nw, eps, ROW(x, r), ROW(p0, r), ROW(p1, r), (u16*)0, (float*)0, sh);
}

// A cycle's end: h = s + beta (h - s), beta = sigmoid(gw . s / rms(s) + gb), s the row at the cycle's start, which `next`
// makes the new h; then the next visit's norm. A block a row, RT threads.
extern "C" __global__ void hy_gl_gate(float* __restrict__ h, float* __restrict__ start, const float* __restrict__ gw, float gb, int next,
                                      const float* __restrict__ nw, float eps, float* __restrict__ x, u16* __restrict__ p0, u16* __restrict__ p1,
                                      u16* __restrict__ x16)
{
    PDL_PRO();
    __shared__ float sh[32];
    const int r = blockIdx.x, tid = threadIdx.x;
    float* hr = h + (size_t)r * H;
    float* sr = start + (size_t)r * H;
    float s[PER], v[PER], ss = 0.0f, d = 0.0f;
#pragma unroll
    for (int q = 0; q < PER; q++) {
        const int i = q * RT + tid;
        if (i >= H) continue;
        s[q] = sr[i];
        ss = fmaf(s[q], s[q], ss);
        d = fmaf(gw[i], s[q], d);
    }
    ss = block_sum(ss, sh);
    d = block_sum(d, sh);
    const float beta = sigm(d * rsqrtf(ss / (float)H + 1.1920929e-7f) + gb);
#pragma unroll
    for (int q = 0; q < PER; q++) {
        const int i = q * RT + tid;
        if (i >= H) continue;
        v[q] = s[q] + beta * (hr[i] - s[q]);
        hr[i] = v[q];
        if (next) sr[i] = v[q];
    }
    if (nw) norm_out(v, nw, eps, ROW(x, r), ROW(p0, r), ROW(p1, r), ROW(x16, r), (float*)0, sh);
}

// The draft layer's input: [enorm(e) | hnorm(h)] as rows of 2 H, planes or f16. A block a half of a row, RT threads.
extern "C" __global__ void hy_gl_pair(const float* __restrict__ e, const float* __restrict__ h, const float* __restrict__ en, const float* __restrict__ hn,
                                      float eps, u16* __restrict__ p0, u16* __restrict__ p1, u16* __restrict__ x16)
{
    PDL_PRO();
    __shared__ float sh[32];
    const int half = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const float* sr = (half ? h : e) + (size_t)r * H;
    float v[PER];
#pragma unroll
    for (int q = 0; q < PER; q++)
        if (q * RT + tid < H) v[q] = sr[q * RT + tid];
    const int at = 2 * r + half;
    norm_out(v, half ? hn : en, eps, (float*)0, ROW(p0, at), ROW(p1, at), ROW(x16, at), (float*)0, sh);
}

// y[r][m] = W[m] . x[r] in f32, 8 rows of W a block (a warp a row). Grid (rows / 8, n), 256 threads, cols a multiple of 32.
extern "C" __global__ void hy_gl_fmv(const float* __restrict__ W, int rows, int cols, const float* __restrict__ x, float* __restrict__ y)
{
    PDL_PRO();
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5), r = blockIdx.y, lane = threadIdx.x & 31;
    if (m >= rows) return;
    const float* w = W + (size_t)m * cols;
    const float* xr = x + (size_t)r * cols;
    float a = 0.0f;
    for (int i = lane; i < cols; i += 32) a = fmaf(w[i], xr[i], a);
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(FULL, a, o);
    if (lane == 0) y[(size_t)r * rows + m] = a;
}

// Channel i of a vector whose rotary pairs turn by cs = [cos, sin] each, from its value x and its pair's other y.
__device__ __forceinline__ float turned(int i, float x, float y, const float* __restrict__ cs) {
    const float c = cs[i & ~1], s = cs[i | 1];
    return (i & 1) ? x * c + y * s : x * c - y * s;
}

// Block (0, i): the queries' latent, normed, as planes or f16. Block (1, i): the row's keys and values: the latent, normed,
// and the rotated key, into the bank. Block (2, i): the index key: layer norm, its first RD channels rotated.
// Grid (2 or 3, n), any threads; angles from cs row r0; a row with no position is not kept.
extern "C" __global__ void hy_gl_lat(const float* __restrict__ ya, const float* __restrict__ qn, u16* __restrict__ q0, u16* __restrict__ q1,
                                     u16* __restrict__ q16, const float* __restrict__ yk, const float* __restrict__ kn, u16* __restrict__ bank,
                                     const float* __restrict__ yi, const float* __restrict__ iw, const float* __restrict__ ib, u16* __restrict__ keys,
                                     const float* __restrict__ cs, const int* __restrict__ cr, float eps, int r0)
{
    PDL_PRO();
    __shared__ float sh[32];
    const int i0 = blockIdx.y, r = r0 + i0, tid = threadIdx.x, T = blockDim.x;
    const float* c = cs + (size_t)r * RD;
    if (POS(r) < 0) return;
    const size_t at = (size_t)BASE(r) + POS(r);
    float ss = 0.0f;
    if (blockIdx.x == 0) {
        if (!ya) return;
        const float* y = ya + (size_t)i0 * QL;
        for (int i = tid; i < QL; i += T) ss = fmaf(y[i], y[i], ss);
        const float inv = rsqrtf(block_sum(ss, sh) / (float)QL + eps);
        for (int i = tid; i < QL; i += T) {
            const float v = y[i] * inv * qn[i];
            if (q16) q16[(size_t)i0 * QL + i] = f2h(v);
            else put2(q0 + (size_t)i0 * QL, q1 + (size_t)i0 * QL, i, v);
        }
    } else if (blockIdx.x == 1) {
        const float* y = yk + (size_t)i0 * D;
        u16* o = bank + at * D;
        for (int i = tid; i < LR; i += T) ss = fmaf(y[i], y[i], ss);
        const float inv = rsqrtf(block_sum(ss, sh) / (float)LR + eps);
        for (int i = tid; i < LR; i += T) o[i] = f2h(y[i] * inv * kn[i]);
        for (int i = tid; i < RD; i += T) o[LR + i] = f2h(turned(i, y[LR + i], y[LR + (i ^ 1)], c));
    } else {
        const float* y = yi + (size_t)i0 * ID;
        float m = tid < ID ? y[tid] : 0.0f;
        m = block_sum(m, sh) / (float)ID;
        const float d = tid < ID ? y[tid] - m : 0.0f;
        const float inv = rsqrtf(block_sum(d * d, sh) / (float)ID + 1e-6f);
        if (tid < ID) {
            float v = fmaf(d * inv, iw[tid], ib[tid]);
            if (tid < RD) {
                const int j = tid ^ 1;
                v = turned(tid, v, fmaf((y[j] - m) * inv, iw[j], ib[j]), c);
            }
            keys[at * ID + tid] = f2h(v);
        }
    }
}

// The index scores of a tile of 64 positions for row r0 + i: sum over the heads of w_h relu(q_h . k), as u32 in the scores'
// order. Grid (positions / 64, rows), 256 threads.
#define IT 64
extern "C" __global__ void hy_gl_iscore(const float* __restrict__ yq, const float* __restrict__ yw, const u16* __restrict__ keys,
                                        const float* __restrict__ cs, u32* __restrict__ out, int cap, const int* __restrict__ cr, int r0, int q0)
{
    PDL_PRO();
    __shared__ float q[NI * ID];
    __shared__ float k[IT * ID];
    const int i = blockIdx.y, r = r0 + i, t0 = blockIdx.x * IT, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const int V = min(KEYS(r), cap);
    if (t0 >= V) return;
    const int nk = min(IT, V - t0);
    const float* yr = yq + (size_t)(r - q0) * NI * ID;
    const float* c = cs + (size_t)r * RD;
    for (int e = tid; e < NI * ID; e += blockDim.x) {
        const int j = e % ID;
        q[e] = j < RD ? turned(j, yr[e], yr[e ^ 1], c) : yr[e];
    }
    for (int e = tid; e < nk * ID; e += blockDim.x) k[e] = h2f(keys[(size_t)(BASE(r) + t0) * ID + e]);
    const float w = lane < NI ? yw[(size_t)(r - q0) * NI + lane] * (rsqrtf((float)ID) * rsqrtf((float)NI)) : 0.0f;
    __syncthreads();
    for (int t = warp; t < nk; t += nw) {
        float a = 0.0f;
        if (lane < NI) {
            const float* qh = q + lane * ID;
            const float* kr = k + t * ID;
#pragma unroll 8
            for (int e = 0; e < ID; e++) a = fmaf(qh[e], kr[e], a);
            a = fmaxf(a, 0.0f) * w;
        }
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(FULL, a, o);
        if (lane == 0) {
            const u32 b = __float_as_uint(a + 0.0f);
            out[(size_t)i * cap + t0 + t] = (b >> 31) ? ~b : (b | 0x80000000u);
        }
    }
}

struct SelSh {
    int hist[2048];
    int bs[32];
    int gt[32], eq[32];
    u32 pre;
    int above;
};

// The positions each row reads: the K largest of its scores, ties to the lower one; of blocks each one's BL positions, then
// those of the block the row stands in (-1: it has no such). Nothing while there are at most K. Grid rows, 1024 threads.
extern "C" __global__ void hy_gl_isel(const u32* __restrict__ keys, int cap, int K, int* __restrict__ topk, const int* __restrict__ cr, int r0)
{
    PDL_PRO();
    __shared__ SelSh S;
    const int r = r0 + blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = min(KEYS(r), cap);
    if (n <= K) return;
    const u32* key = keys + (size_t)blockIdx.x * cap;
    int* out = topk + (size_t)r * (K * BL + BL - 1);
#define PICK(q, i)                                       \
    for (int e_ = 0; e_ < BL; e_++) out[(q) * BL + e_] = (i) * BL + e_
    if (tid < BL - 1) out[K * BL + tid] = n * BL + tid <= POS(r) ? n * BL + tid : -1;
    u32 pre = 0;
    int above = 0;
    // the K-th largest key, 11, 11 and 10 bits at a time
    for (int lv = 0; lv < 3; lv++) {
        const int sh = lv == 0 ? 21 : lv == 1 ? 10 : 0, bits = lv == 2 ? 10 : 11, nb = 1 << bits;
        for (int b = tid; b < 2048; b += 1024) S.hist[b] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += 1024) {
            const u32 k = key[i];
            if (lv == 0 || (k >> (sh + bits)) == pre) atomicAdd(&S.hist[(k >> sh) & (u32)(nb - 1)], 1);
        }
        __syncthreads();
        const int per = nb / 32;
        int s = 0;
        for (int b = lane; b < per; b += 32) s += S.hist[warp * per + b];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
        if (lane == 0) S.bs[warp] = s;
        __syncthreads();
        if (tid == 0) {
            int c = above, w = 31;
            for (; w > 0; w--) {
                if (c + S.bs[w] >= K) break;
                c += S.bs[w];
            }
            int b = per - 1;
            for (; b > 0; b--) {
                if (c + S.hist[w * per + b] >= K) break;
                c += S.hist[w * per + b];
            }
            S.above = c;
            S.pre = (pre << bits) | (u32)(w * per + b);
        }
        __syncthreads();
        pre = S.pre;
        above = S.above;
        __syncthreads();
    }
    const u32 thr = pre;
    const int need = K - above;
    // a warp a contiguous share, 32 places at a time
    const int share = ((n + 31) / 32 + 31) / 32 * 32;
    const int a = min(n, warp * share), z = min(n, a + share);
    int g = 0, e = 0;
    for (int b = a; b < z; b += 32) {
        const int i = b + lane;
        if (i < z) {
            const u32 k = key[i];
            g += k > thr;
            e += k == thr;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        g += __shfl_xor_sync(FULL, g, o);
        e += __shfl_xor_sync(FULL, e, o);
    }
    if (lane == 0) {
        S.gt[warp] = g;
        S.eq[warp] = e;
    }
    __syncthreads();
    int og = 0, oe = 0;
    for (int w = 0; w < warp; w++) {
        og += S.gt[w];
        oe += S.eq[w];
    }
    for (int b = a; b < z; b += 32) {
        const int i = b + lane;
        const u32 k = i < z ? key[i] : 0u;
        const u32 mg = __ballot_sync(FULL, i < z && k > thr), me = __ballot_sync(FULL, i < z && k == thr);
        const u32 below = (1u << lane) - 1u;
        if ((mg >> lane) & 1u) PICK(og + __popc(mg & below), i);
        if ((me >> lane) & 1u) {
            const int q = oe + __popc(me & below);
            if (q < need) PICK(above + q, i);
        }
        og += __popc(mg);
        oe += __popc(me);
    }
#undef PICK
}

// The queries against the latents: ql[i][h] = [q_h[:NP] through the keys' half of kv_b | q_h[NP:] rotated]. kv_b as the file
// has it: a row's nibbles (16 bytes a group of 32), a scale a group; with MAPS its rows as f16. LR / 8 words of 8 columns, each in T / (LR / 8) parts of
// the rows. Grid (NH, n), T threads: 256, or 1024 for a call of a few rows.
template <int T>
__device__ __forceinline__ void qlat(const float* __restrict__ yq, const u8* __restrict__ nib, const float* __restrict__ sc,
                                     const float* __restrict__ cs, float* __restrict__ ql, int r0)
{
    __shared__ float part[T * 8];
    const int W = LR / 8, P = min(T / W, NP), rp = (NP + P - 1) / P;
    const int h = blockIdx.x, i = blockIdx.y, tid = threadIdx.x, w = tid % W, p = tid / W;
    const float* q = yq + ((size_t)i * NH + h) * HK;
    float* o = ql + ((size_t)i * NH + h) * D;
    const size_t base = (size_t)h * HV;
    if (p < P) {
        float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int d1 = min(NP, (p + 1) * rp);
        for (int d = p * rp; d < d1; d++) {
#ifdef MAPS
            const uint4 x4 = ((const uint4*)((const u16*)nib + (base + d) * LR))[w];
            const u32 x[4] = {x4.x, x4.y, x4.z, x4.w};
#pragma unroll
            for (int m = 0; m < 8; m++) a[m] = fmaf(h2f((u16)(x[m / 2] >> (16 * (m & 1)))), q[d], a[m]);
#else
            const u32 x = ((const u32*)(nib + (base + d) * (LR / 2)))[w];
            const float s = sc[(base + d) * (LR / 32) + w / 4] * q[d];
#pragma unroll
            for (int m = 0; m < 8; m++) a[m] = fmaf((float)((x >> (4 * m)) & 15u) - 8.0f, s, a[m]);
#endif
        }
#pragma unroll
        for (int m = 0; m < 8; m++) part[p * LR + w * 8 + m] = a[m];
    }
    __syncthreads();
    for (int c = tid; c < LR; c += T) {
        float v = 0.0f;
        for (int e = 0; e < P; e++) v += part[e * LR + c];
        o[c] = v;
    }
    const float* c = cs + (size_t)(r0 + i) * RD;
    for (int e = tid; e < RD; e += T) o[LR + e] = turned(e, q[NP + e], q[NP + (e ^ 1)], c);
}

#define QLAT(name, T)                                                                                                     \
    extern "C" __global__ void name(const float* __restrict__ yq, const u8* __restrict__ nib, const float* __restrict__ sc, \
                                    const float* __restrict__ cs, float* __restrict__ ql, int r0)                        \
    {                                                                                                                    \
        PDL_PRO();                                                                                                       \
        qlat<T>(yq, nib, sc, cs, ql, r0);                                                                                \
    }
QLAT(hy_gl_qlat_few, 1024)

// For a prompt's rows cuBLAS has the products of `qlat`, `iscore` and `merge`; the kernels around it:
// kv_b as f16 rows. Grid (NH HV / 8), 256 threads.
extern "C" __global__ void hy_gl_kvb(const u8* __restrict__ nib, const float* __restrict__ sc, u16* __restrict__ w)
{
    PDL_PRO();
    const size_t r0 = (size_t)blockIdx.x * 8;
    for (int b = threadIdx.x; b < 8 * (LR / 2); b += 256) {
        const size_t r = r0 + b / (LR / 2);
        const int c = b % (LR / 2);
        if (r >= (size_t)NH * HV) return;
        const u32 x = nib[r * (LR / 2) + c];
        const float s = sc[r * (LR / 32) + c / 16];
        *(u32*)(w + r * LR + 2 * c) = (u32)f2h(((float)(x & 15u) - 8.0f) * s) | ((u32)f2h(((float)(x >> 4) - 8.0f) * s) << 16);
    }
}

// The heads' plain channels as f16, their others rotated behind the latents. Grid (NH, rows), 256 threads.
extern "C" __global__ void hy_gl_qhalf(const float* __restrict__ yq, const float* __restrict__ cs, u16* __restrict__ q16, float* __restrict__ ql, int r0)
{
    PDL_PRO();
    const size_t at = (size_t)blockIdx.y * NH + blockIdx.x;
    const float* q = yq + at * HK;
    const float* c = cs + (size_t)(r0 + blockIdx.y) * RD;
    for (int e = threadIdx.x; e < NP; e += 256) q16[at * NP + e] = f2h(q[e]);
    for (int e = threadIdx.x; e < RD; e += 256) ql[at * D + LR + e] = turned(e, q[NP + e], q[NP + (e ^ 1)], c);
}

// The index's queries, rotated, as f16. Grid (rows), 256 threads.
extern "C" __global__ void hy_gl_iq(const float* __restrict__ yq, const float* __restrict__ cs, u16* __restrict__ q16, int r0)
{
    PDL_PRO();
    const size_t at = (size_t)blockIdx.x * NI * ID;
    const float* c = cs + (size_t)(r0 + blockIdx.x) * RD;
    for (int e = threadIdx.x; e < NI * ID; e += 256) {
        const int j = e % ID;
        q16[at + e] = f2h(j < RD ? turned(j, yq[at + e], yq[at + (e ^ 1)], c) : yq[at + e]);
    }
}

// `iscore` from the products of `nr` rows' heads with the keys from position t0 on: prod[position][row][head]. A warp has 32
// positions of a row. Grid (positions / 256, rows), 256 threads.
extern "C" __global__ void hy_gl_iband(const float* __restrict__ prod, const float* __restrict__ yw, u32* __restrict__ out, int cap,
                                       const int* __restrict__ cr, int r0, int q0, int t0, int nt, int nr)
{
    PDL_PRO();
    const int i = blockIdx.y, r = r0 + i, lane = threadIdx.x & 31, p0 = blockIdx.x * 256 + (threadIdx.x >> 5) * 32;
    const int V = min(min(KEYS(r), cap) - t0, nt);
    if (p0 >= V) return;
    const float w = lane < NI ? yw[(size_t)(r - q0) * NI + lane] * (rsqrtf((float)ID) * rsqrtf((float)NI)) : 0.0f;
    const float* x = prod + ((size_t)p0 * nr + i) * NI + lane;
    float v[32];
#pragma unroll
    for (int j = 0; j < 32; j++) v[j] = lane < NI && p0 + j < V ? fmaxf(x[(size_t)j * nr * NI], 0.0f) * w : 0.0f;
    crossed<16>(v);
    if (p0 + lane < V) {
        const u32 b = __float_as_uint(v[0] + 0.0f);
        out[(size_t)i * cap + t0 + p0 + lane] = (b >> 31) ? ~b : (b | 0x80000000u);
    }
}

// The first half of `merge`: the tiles of a head and row joined, f16. Grid (NH, rows), 256 threads.
extern "C" __global__ void hy_gl_join(const float* __restrict__ part, int nt, u16* __restrict__ mix, int at0)
{
    PDL_PRO();
    const float* pr = part + ((size_t)blockIdx.y * NH + blockIdx.x) * nt * (LR + 2);
    u16* o = mix + ((size_t)(at0 + blockIdx.y) * NH + blockIdx.x) * LR;
    float m = NEG, c[32], den = 0.0f;
    for (int t = 0; t < nt; t++) m = fmaxf(m, pr[(size_t)t * (LR + 2)]);
    for (int t = 0; t < nt; t++) {
        const float d = pr[(size_t)t * (LR + 2) + 1];
        c[t] = d > 0.0f ? expf(pr[(size_t)t * (LR + 2)] - m) : 0.0f;
        den = fmaf(c[t], d, den);
    }
    const float inv = 1.0f / den;
    for (int e = threadIdx.x; e < LR; e += 256) {
        float a = 0.0f;
        for (int t = 0; t < nt; t++)
            if (c[t] > 0.0f) a = fmaf(c[t], pr[(size_t)t * (LR + 2) + 2 + e], a);
        o[e] = f2h(a * inv);
    }
}

// n numbers as f16, the heads' values under the gate `g` of each of them (0: there is none). Grid (n / 2048), 256 threads.
extern "C" __global__ void hy_gl_half(const float* __restrict__ x, u16* __restrict__ y, int n, const float* __restrict__ g)
{
    PDL_PRO();
    const size_t b = (size_t)blockIdx.x * 2048;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const size_t i = b + threadIdx.x + 256 * j;
        if (i < (size_t)n) y[i] = f2h(g ? x[i] * sigm(g[i / VD]) : x[i]);
    }
}

// A prompt's rows against all the keys at once, where these are few enough: cuBLAS has the products, s[row][head][key] and the
// latents under the weights; around them:
// n numbers over `scale` as f16. Grid (n / 2048), 256 threads.
extern "C" __global__ void hy_gl_scaled(const float* __restrict__ x, u16* __restrict__ y, size_t n, float scale)
{
    PDL_PRO();
    const size_t b = (size_t)blockIdx.x * 2048;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const size_t i = b + threadIdx.x + 256 * j;
        if (i < n) y[i] = f2h(x[i] * scale);
    }
}

// What some rows read of a bank, together: bits[position / 32]. Row r reads its picks, or all of its positions up to K.
// Cleared before. Grid (rows), 256 threads.
extern "C" __global__ void hy_gl_mark(const int* __restrict__ topk, int K, u32* __restrict__ bits, const int* __restrict__ cr, int r0)
{
    PDL_PRO();
    const int r = r0 + blockIdx.x, n = POS(r) + 1;
    if (n > K) {
        for (int c = threadIdx.x; c < K; c += 256) {
            const int a = topk[(size_t)r * K + c];
            const u32 b = 1u << (a & 31);
            // most are there already: the rows before read them too
            if (a >= 0 && !(bits[a >> 5] & b)) atomicOr(&bits[a >> 5], b);
        }
    } else {
        for (int w = threadIdx.x; w * 32 < n; w += 256) atomicOr(&bits[w], n - w * 32 >= 32 ? FULL : (1u << (n - w * 32)) - 1u);
    }
}

// rank[w] = the bits before word w, rank[words] = all of them. One block of 1024 threads.
extern "C" __global__ void hy_gl_rank(const u32* __restrict__ bits, int* __restrict__ rank, int words)
{
    PDL_PRO();
    __shared__ int sum[1024];
    const int tid = threadIdx.x, per = (words + 1023) / 1024, w0 = tid * per, w1 = min(w0 + per, words);
    int n = 0;
    for (int w = w0; w < w1; w++) n += __popc(bits[w]);
    sum[tid] = n;
    __syncthreads();
    if (tid == 0) {
        int all = 0;
        for (int i = 0; i < 1024; i++) {
            const int x = sum[i];
            sum[i] = all;
            all += x;
        }
        rank[words] = all;
    }
    __syncthreads();
    n = sum[tid];
    for (int w = w0; w < w1; w++) {
        rank[w] = n;
        n += __popc(bits[w]);
    }
}

// The marked rows of a bank side by side. Grid (words), 256 threads.
extern "C" __global__ void hy_gl_pack(const u16* __restrict__ bank, const u32* __restrict__ bits, const int* __restrict__ rank, u16* __restrict__ out)
{
    PDL_PRO();
    const int w = blockIdx.x;
    u32 b = bits[w];
    for (int to = rank[w]; b; b &= b - 1, to++) {
        const int a = w * 32 + __ffs(b) - 1;
        const u32* x = (const u32*)(bank + (size_t)a * D);
        u32* y = (u32*)(out + (size_t)to * D);
        for (int e = threadIdx.x; e < D / 2; e += 256) y[e] = x[e];
    }
}

// keys a row's mask has bits for
#define ALLK 16384
// The scores of a row's heads (`ld` apart) are written over by their weights, exp(s - max) as f16, from the row's beginning on;
// inv[row][head] = 1 / their sum. Keys 0 .. nk are the bank's, of which a row beyond K positions reads its picks; behind them are
// `nw` of `own` from position w0 on, of which it reads its last `win`. With `bits` the nk keys are the marked ones of the
// bank. A warp a head. Grid (NH / 8, rows), 256 threads.
extern "C" __global__ void hy_gl_soft(float* __restrict__ s, int ld, const int* __restrict__ topk, int K, int nk, int w0, int nw, int win,
                                      float* __restrict__ inv, const int* __restrict__ cr, int r0, const u32* __restrict__ bits, const int* __restrict__ rank)
{
    PDL_PRO();
    __shared__ u32 on[ALLK / 32];
    const int tid = threadIdx.x, lane = tid & 31, i = blockIdx.y, r = r0 + i, h = blockIdx.x * 8 + (tid >> 5);
    const int n = POS(r) + 1;
    const bool some = n > K || bits;
    if (some) {
        for (int j = tid; j < (nk + 31) / 32; j += 256) on[j] = 0;
        __syncthreads();
        for (int c = tid; c < min(K, n); c += 256) {
            int a = n > K ? topk[(size_t)r * K + c] : c;
            if (a >= 0 && bits) a = rank[a >> 5] + __popc(bits[a >> 5] & ((1u << (a & 31)) - 1u));
            if (a >= 0 && a < nk) atomicOr(&on[a >> 5], 1u << (a & 31));
        }
        __syncthreads();
    }
    if (h >= NH) return;
    float* x = s + ((size_t)i * NH + h) * ld;
    // the key a lane has in every 32: whether the row reads it
#define LIVE(k) ((k) < nk ? (some ? (on[(k) >> 5] >> ((k) & 31)) & 1u : (u32)((k) < n)) : (u32)(w0 + (k) - nk < n && w0 + (k) - nk >= n - win && (k) < nk + nw))
    // eight reads at a time: the card waits for memory here
    const int to = nk + nw;
    float m = NEG, d = 0.0f;
    for (int k0 = lane; k0 < to; k0 += 256) {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = k0 + 32 * j < to ? x[k0 + 32 * j] : NEG;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int k = k0 + 32 * j;
            if (k < to && LIVE(k)) m = fmaxf(m, v[j]);
        }
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
    for (int b0 = 0; b0 < to; b0 += 256) {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int k = b0 + 32 * j + lane;
            v[j] = k < to ? x[k] : NEG;
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int k = b0 + 32 * j + lane;
            v[j] = k < to && LIVE(k) ? expf(v[j] - m) : 0.0f;
            d += v[j];
        }
        // what a lane writes lies where the warp has just read, or before
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int k = b0 + 32 * j + lane;
            if (k < to) ((u16*)x)[k] = f2h(v[j]);
        }
        __syncwarp();
    }
#undef LIVE
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(FULL, d, o);
    if (lane == 0) inv[(size_t)i * NH + h] = 1.0f / d;
}

// The latents under the weights over their sums, f16, for rows `at0` on. Grid (NH, rows), 256 threads.
extern "C" __global__ void hy_gl_even(const float* __restrict__ y, const float* __restrict__ inv, u16* __restrict__ mix, int at0)
{
    PDL_PRO();
    const size_t at = (size_t)blockIdx.y * NH + blockIdx.x;
    const float w = inv[at];
    u16* o = mix + ((size_t)(at0 + blockIdx.y) * NH + blockIdx.x) * LR;
    for (int e = threadIdx.x; e < LR; e += 256) o[e] = f2h(y[at * LR + e] * w);
}

// The keys `k0 .. k0 + n` of a tile by their weights: channels c and c + 1 for every head.
template <int HG>
__device__ __forceinline__ void mixed(float* o0, float* o1, const float (*s)[KT], const int* at, const u16* __restrict__ base, int c, int k0, int n) {
#pragma unroll
    for (int h = 0; h < HG; h++) o0[h] = o1[h] = 0.0f;
    for (int k = k0; k < k0 + n; k++) {
        const int a = at[k];
        if (a < 0) continue;
        const u32 x = *(const u32*)(base + (size_t)a * D + c);
        const float x0 = h2f((u16)x), x1 = h2f((u16)(x >> 16));
#pragma unroll
        for (int h = 0; h < HG; h++) {
            const float e = s[h][k];
            o0[h] = fmaf(e, x0, o0[h]);
            o1[h] = fmaf(e, x1, o1[h]);
        }
    }
}

// The latents of a tile by 1024 threads: its keys in shares, LR / 2 threads each, summed behind.
#define SHARES 4
template <int HG>
__device__ __forceinline__ void shares(const float (*s)[KT], const int* at, const u16* __restrict__ base, float* pr, size_t hstep, int hn) {
    __shared__ float2 mix[SHARES][HG][LR / 2];
    const int G = LR / 2, tid = threadIdx.x;
    if (tid < SHARES * G) {
        const int e = tid / G, c = tid % G;
        float o0[HG], o1[HG];
        mixed<HG>(o0, o1, s, at, base, 2 * c, e * (KT / SHARES), KT / SHARES);
#pragma unroll
        for (int h = 0; h < HG; h++) mix[e][h][c] = make_float2(o0[h], o1[h]);
    }
    __syncthreads();
    for (int j = tid; j < hn * G; j += blockDim.x) {
        const int h = j / G, c = j % G;
        float x = 0.0f, y = 0.0f;
#pragma unroll
        for (int e = 0; e < SHARES; e++) {
            x += mix[e][h][c].x;
            y += mix[e][h][c].y;
        }
        pr[h * hstep + 2 + 2 * c] = x;
        pr[h * hstep + 3 + 2 * c] = y;
    }
}

// A tile of 128 keys against HG heads of row r0 + i: `bank` at the picked positions (all of them up to K), then, past `wt`
// tiles, `own` over the last `win`. part[i][head][tile] = the tile's largest score, its sum of exp(s - max) and the weighted
// latents. For a call of a few rows: grid (NH / HG, rows, tiles), 1024 threads. `q0`: the first row `ql` holds.
template <int HG>
__device__ __forceinline__ void attn(const float* __restrict__ ql, const u16* __restrict__ bank, const int* __restrict__ topk, int K,
                                     const u16* __restrict__ own, int win, int wt, float scale, float* __restrict__ part, int nt,
                                     const int* __restrict__ cr, int r0, int q0)
{
    __shared__ float s[HG][KT];
    __shared__ int at[KT];
    __shared__ float mt[HG], dt[HG];
    const int g = blockIdx.x * HG, i = blockIdx.y, r = r0 + i, tile = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const int n = POS(r) + 1;
    int live = 0;
    if (tid < KT) {
        int a = -1;
        if (tile < wt) {
            const int c = tile * KT + tid;
            if (n <= K) a = c < n ? c : -1;
            else if (c < K) a = topk[(size_t)r * K + c];
        } else {
            const int c = (tile - wt) * KT + tid, p = n - win + c;
            if (c < win && p >= 0) a = p;
        }
        at[tid] = a;
        live = a >= 0;
    }
    float* pr = part + (((size_t)i * NH + g) * nt + tile) * (LR + 2);
    const size_t hstep = (size_t)nt * (LR + 2);
    const int hn = min(HG, NH - g);
    if (!__syncthreads_or(live)) {
        if (tid < hn) {
            pr[tid * hstep] = NEG;
            pr[tid * hstep + 1] = 0.0f;
        }
        return;
    }
    const u16* base = (tile < wt ? bank : own) + (size_t)BASE(r) * D;
    const int dpl = D / 32;
    float q[HG][D / 32];
#pragma unroll
    for (int h = 0; h < HG; h++)
#pragma unroll
        for (int d = 0; d < D / 32; d++) q[h][d] = h < hn ? ql[((size_t)(r - q0) * NH + g + h) * D + lane * dpl + d] : 0.0f;
    for (int k = warp; k < KT; k += nw) {
        const int a = at[k];
        float v[HG];
#pragma unroll
        for (int h = 0; h < HG; h++) v[h] = 0.0f;
        if (a >= 0) {
            const u32* kp = (const u32*)(base + (size_t)a * D + lane * dpl);
#pragma unroll
            for (int d = 0; d < D / 64; d++) {
                const u32 x = kp[d];
                const float x0 = h2f((u16)x), x1 = h2f((u16)(x >> 16));
#pragma unroll
                for (int h = 0; h < HG; h++) {
                    v[h] = fmaf(q[h][2 * d], x0, v[h]);
                    v[h] = fmaf(q[h][2 * d + 1], x1, v[h]);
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
    shares<HG>(s, at, base, pr, hstep, hn);
}

extern "C" __global__ void hy_gl_attn_few(const float* __restrict__ ql, const u16* __restrict__ bank, const int* __restrict__ topk, int K,
                                          const u16* __restrict__ own, int win, int wt, float scale, float* __restrict__ part, int nt,
                                          const int* __restrict__ cr, int r0, int q0)
{
    PDL_PRO();
    attn<2>(ql, bank, topk, K, own, win, wt, scale, part, nt, cr, r0, q0);
}

// `attn` for a prompt's rows, four heads a block, 256 threads: a warp sums the scores of 8 keys by 4 heads at once, and the
// latents go 8 channels a thread, a quarter of the keys each, so that a weight is read once for them.
extern "C" __global__ void hy_gl_attn(const float* __restrict__ ql, const u16* __restrict__ bank, const int* __restrict__ topk, int K,
                                      const u16* __restrict__ own, int win, int wt, float scale, float* __restrict__ part, int nt,
                                      const int* __restrict__ cr, int r0, int q0)
{
    PDL_PRO();
    __shared__ float4 s[KT];
    __shared__ int at[KT];
    __shared__ float mix[4][4][LR];
    __shared__ float mt[4], dt[4];
    const int g = blockIdx.x * 4, i = blockIdx.y, r = r0 + i, tile = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = POS(r) + 1;
    int live = 0;
    if (tid < KT) {
        int a = -1;
        if (tile < wt) {
            const int c = tile * KT + tid;
            if (n <= K) a = c < n ? c : -1;
            else if (c < K) a = topk[(size_t)r * K + c];
        } else {
            const int c = (tile - wt) * KT + tid, p = n - win + c;
            if (c < win && p >= 0) a = p;
        }
        at[tid] = a;
        live = a >= 0;
    }
    float* pr = part + (((size_t)i * NH + g) * nt + tile) * (LR + 2);
    const size_t hstep = (size_t)nt * (LR + 2);
    if (!__syncthreads_or(live)) {
        if (tid < 4) {
            pr[tid * hstep] = NEG;
            pr[tid * hstep + 1] = 0.0f;
        }
        return;
    }
    const u16* base = (tile < wt ? bank : own) + (size_t)BASE(r) * D;
    const int dpl = D / 32;
    float q[4][D / 32];
#pragma unroll
    for (int h = 0; h < 4; h++)
#pragma unroll
        for (int d = 0; d < D / 32; d++) q[h][d] = ql[((size_t)(r - q0) * NH + g + h) * D + lane * dpl + d];
    for (int k0 = warp * (KT / 8); k0 < (warp + 1) * (KT / 8); k0 += 8) {
        float v[32];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const int a = at[k0 + k];
            float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (a >= 0) {
                const u32* kp = (const u32*)(base + (size_t)a * D + lane * dpl);
#pragma unroll
                for (int d = 0; d < D / 64; d++) {
                    const u32 x = kp[d];
                    const float x0 = h2f((u16)x), x1 = h2f((u16)(x >> 16));
#pragma unroll
                    for (int h = 0; h < 4; h++) o[h] = fmaf(q[h][2 * d + 1], x1, fmaf(q[h][2 * d], x0, o[h]));
                }
            }
#pragma unroll
            for (int h = 0; h < 4; h++) v[h * 8 + k] = o[h];
        }
        crossed<16>(v);
        const int k = k0 + (lane & 7);
        ((float*)&s[k])[lane >> 3] = at[k] >= 0 ? v[0] * scale : NEG;
    }
    __syncthreads();
    // a warp a head: the tile's maximum, the weights, their sum
    if (warp < 4) {
        float m = NEG, e[KT / 32], d = 0.0f;
#pragma unroll
        for (int k = 0; k < KT / 32; k++) {
            e[k] = ((const float*)&s[lane + 32 * k])[warp];
            m = fmaxf(m, e[k]);
        }
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
#pragma unroll
        for (int k = 0; k < KT / 32; k++) {
            const float w = at[lane + 32 * k] >= 0 ? expf(e[k] - m) : 0.0f;
            ((float*)&s[lane + 32 * k])[warp] = w;
            d += w;
        }
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(FULL, d, o);
        if (lane == 0) {
            mt[warp] = m;
            dt[warp] = d;
        }
    }
    __syncthreads();
    if (tid < 4) {
        pr[tid * hstep] = mt[tid];
        pr[tid * hstep + 1] = dt[tid];
    }
    for (int z = tid; z < 4 * (LR / 8); z += 256) {
        const int e = z / (LR / 8), c = z % (LR / 8) * 8;
        float o[4][8];
#pragma unroll
        for (int h = 0; h < 4; h++)
#pragma unroll
            for (int j = 0; j < 8; j++) o[h][j] = 0.0f;
        for (int k = e * (KT / 4); k < (e + 1) * (KT / 4); k++) {
            const int a = at[k];
            if (a < 0) continue;
            const uint4 x = *(const uint4*)(base + (size_t)a * D + c);
            const float4 w4 = s[k];
            const float w[4] = {w4.x, w4.y, w4.z, w4.w};
            const u32 xs[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float x0 = h2f((u16)xs[j]), x1 = h2f((u16)(xs[j] >> 16));
#pragma unroll
                for (int h = 0; h < 4; h++) {
                    o[h][2 * j] = fmaf(w[h], x0, o[h][2 * j]);
                    o[h][2 * j + 1] = fmaf(w[h], x1, o[h][2 * j + 1]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 4; h++) {
            *(float4*)&mix[e][h][c] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
            *(float4*)&mix[e][h][c + 4] = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
        }
    }
    __syncthreads();
    for (int z = tid; z < 4 * LR; z += 256) {
        const int h = z / LR, c = z % LR;
        pr[h * hstep + 2 + c] = mix[0][h][c] + mix[1][h][c] + mix[2][h][c] + mix[3][h][c];
    }
}

// The tiles of a head and row joined, and the values' half of kv_b over the mix, under the heads' gate `g` (0: there is none): the
// output projection's rows from row `at0` on, as planes or f16. Grid (NH, rows), any threads.
extern "C" __global__ void hy_gl_merge(const float* __restrict__ part, int nt, const u8* __restrict__ nib, const float* __restrict__ sc,
                                       u16* __restrict__ p0, u16* __restrict__ p1, u16* __restrict__ o16, int at0, const float* __restrict__ g)
{
    PDL_PRO();
    __shared__ float mix[LR];
    const int h = blockIdx.x, i = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const float* pr = part + ((size_t)i * NH + h) * nt * (LR + 2);
    float m = NEG, c[32], den = 0.0f;
    for (int t = 0; t < nt; t++) m = fmaxf(m, pr[(size_t)t * (LR + 2)]);
    for (int t = 0; t < nt; t++) {
        const float d = pr[(size_t)t * (LR + 2) + 1];
        c[t] = d > 0.0f ? expf(pr[(size_t)t * (LR + 2)] - m) : 0.0f;
        den = fmaf(c[t], d, den);
    }
    const float inv = 1.0f / den;
    for (int e = tid; e < LR; e += blockDim.x) {
        float a = 0.0f;
        for (int t = 0; t < nt; t++)
            if (c[t] > 0.0f) a = fmaf(c[t], pr[(size_t)t * (LR + 2) + 2 + e], a);
        mix[e] = a * inv;
    }
    __syncthreads();
    const size_t base = (size_t)h * HV + NP, out = ((size_t)(at0 + i) * NH + h) * VD;
    const float gate = g ? sigm(g[(size_t)i * NH + h]) : 1.0f;
    for (int v = warp; v < VD; v += nw) {
        float a = 0.0f;
#ifdef MAPS
        const uint4* x = (const uint4*)((const u16*)nib + (base + v) * LR);
        for (int w = lane; w < LR / 8; w += 32) {
            const uint4 b4 = x[w];
            const u32 b[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
            for (int e = 0; e < 8; e++) a = fmaf(h2f((u16)(b[e / 2] >> (16 * (e & 1)))), mix[w * 8 + e], a);
        }
#else
        const u32* x = (const u32*)(nib + (base + v) * (LR / 2));
        const float* s = sc + (base + v) * (LR / 32);
        for (int w = lane; w < LR / 8; w += 32) {
            const u32 b = x[w];
            float t = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; e++) t = fmaf((float)((b >> (4 * e)) & 15u) - 8.0f, mix[w * 8 + e], t);
            a = fmaf(t, s[w / 4], a);
        }
#endif
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(FULL, a, o);
        if (g) a *= gate;
        if (lane == 0) {
            if (o16) o16[out + v] = f2h(a);
            else put2(p0, p1, out + v, a);
        }
    }
}

// The k best experts of a warp's row by sigmoid(l) + bias, ties to the lower one, weighed by their own scores over their sum;
// with groups, of the XGK groups whose two best are the most together. E <= 1024. Lane 0 gets them one after another through `put(j, expert, weight before the division)`; returns the sum.
template <class F>
__device__ __forceinline__ float best_of(const float* __restrict__ L, const float* __restrict__ bias, int E, int k, F put)
{
    const int lane = threadIdx.x & 31;
    float key[32], sc[32];
#pragma unroll
    for (int q = 0; q < 32; q++) {
        const int i = lane + 32 * q;
        key[q] = NEG;
        sc[q] = 0.0f;
        if (i < E) {
            sc[q] = sigm(__ldcg(L + i));
            key[q] = sc[q] + bias[i];
        }
    }
#ifdef XG
    {
        const int per = E / XG / 32;
        float worth[XG];
#pragma unroll
        for (int g = 0; g < XG; g++) {
            float a = NEG, b = NEG;
            for (int q = g * per; q < (g + 1) * per; q++) {
                b = fmaxf(b, fminf(a, key[q]));
                a = fmaxf(a, key[q]);
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float a2 = __shfl_xor_sync(FULL, a, o), b2 = __shfl_xor_sync(FULL, b, o);
                b = fmaxf(fminf(a, a2), fmaxf(b, b2));
                a = fmaxf(a, a2);
            }
            worth[g] = a + b;
        }
        for (int g = 0; g < XG; g++) {
            int over = 0;
            for (int j = 0; j < XG; j++) over += worth[j] > worth[g] || (worth[j] == worth[g] && j < g);
            if (over >= XGK)
                for (int q = g * per; q < (g + 1) * per; q++) key[q] = NEG;
        }
    }
#endif
    float tot = 0.0f;
    for (int j = 0; j < k; j++) {
        float best = NEG, bs = 0.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int q = 0; q < 32; q++) {
            if (key[q] > best) {
                best = key[q];
                bi = lane + 32 * q;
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
        if (lane == 0) put(j, bi, bs);
        tot += bs;
    }
    return tot;
}

// `best_of`'s picks, the same in the same order, by a block of 256 threads at once: every expert counts the better ones. Q: experts
// a thread, 256 Q >= E. `key`: E shared floats (to a multiple of 4), `seen`: k + 1 shared counters. `put` comes from the threads
// of the picks. Where equal scores leave a place empty or taken twice, `best_of` decides.
template <int Q, class F>
__device__ __forceinline__ void ranked(const float* __restrict__ L, const float* __restrict__ bias, int E, int k, float* key, int* seen, F put)
{
    const int tid = threadIdx.x, to = (E + 3) & ~3;
    float own[Q], sc[Q];
    int over[Q];
#pragma unroll
    for (int q = 0; q < Q; q++) {
        const int i = tid + 256 * q;
        own[q] = NEG;
        sc[q] = 0.0f;
        over[q] = 0;
        if (i < E) {
            sc[q] = sigm(__ldcg(L + i));
            own[q] = sc[q] + bias[i];
        }
        if (i < to) key[i] = own[q];
    }
    if (tid <= k) seen[tid] = 0;
    __syncthreads();
#ifdef XG
    {
        __shared__ float worth[XG];
        const int per = E / XG, lane = tid & 31;
        for (int g = tid >> 5; g < XG; g += 8) {
            float a = NEG, b = NEG;
            for (int i = g * per + lane; i < (g + 1) * per; i += 32) {
                b = fmaxf(b, fminf(a, key[i]));
                a = fmaxf(a, key[i]);
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float a2 = __shfl_xor_sync(FULL, a, o), b2 = __shfl_xor_sync(FULL, b, o);
                b = fmaxf(fminf(a, a2), fmaxf(b, b2));
                a = fmaxf(a, a2);
            }
            if (lane == 0) worth[g] = a + b;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < Q; q++) {
            const int i = tid + 256 * q;
            if (i >= E) continue;
            const int g = i / per;
            int better = 0;
            for (int j = 0; j < XG; j++) better += worth[j] > worth[g] || (worth[j] == worth[g] && j < g);
            if (better >= XGK) key[i] = own[q] = NEG;
        }
        __syncthreads();
    }
#endif
    for (int v = 0; v < to; v += 4) {
        const float4 b = *(const float4*)(key + v);
#pragma unroll
        for (int q = 0; q < Q; q++) over[q] += (b.x > own[q]) + (b.y > own[q]) + (b.z > own[q]) + (b.w > own[q]);
    }
#pragma unroll
    for (int q = 0; q < Q; q++)
        if (over[q] < k && tid + 256 * q < E) {
            atomicAdd(&seen[over[q]], 1);
            atomicAdd(&seen[k], 1);
            put(over[q], tid + 256 * q, sc[q]);
        }
    __syncthreads();
    bool sure = seen[k] == k;
    for (int j = 0; j < k; j++) sure &= seen[j] == 1;
    __syncthreads();
    if (!sure && tid < 32) best_of(L, bias, E, k, put);
    __syncthreads();
}

template <class F>
__device__ __forceinline__ void ranked_of(const float* __restrict__ L, const float* __restrict__ bias, int E, int k, float* key, int* seen, F put)
{
    if (E <= 256) ranked<1>(L, bias, E, k, key, seen, put);
    else if (E <= 512) ranked<2>(L, bias, E, k, key, seen, put);
    else ranked<4>(L, bias, E, k, key, seen, put);
}

// What the host reads of a layer's picks: `seq` last, once the rest is there.
struct Told {
    u32 seq, pad[15];
    struct {
        int e;    // the expert; ~e: it is not on the card
        float w;
    } pick[64];
};

// What the host reads of the rows' guesses about the next visit: `seq` last. `over`: how far over the row's cut.
#define NEAR 16
struct Ahead {
    u32 seq, pad[15];
    struct {
        int e;    // as in `Told`
        float over;
    } near[8 * NEAR];
};

// Row r of x (times `by`, if any) against router row e, into its place of the logits; whether this block is the last of `blocks`.
// 256 threads, `sh` 32 floats, `last` one shared int. Every load is on its way before the first is used.
__device__ __forceinline__ bool scored(const float* __restrict__ x, const float* __restrict__ by, const float* __restrict__ Wr, float* __restrict__ to,
                                       int blocks, u32* __restrict__ counter, float* sh, int* last)
{
    constexpr int Q = (H / 4 + 255) / 256;
    const int tid = threadIdx.x;
    float4 u[Q], v[Q], b[Q];
#pragma unroll
    for (int q = 0; q < Q; q++) {
        const int i = tid + 256 * q;
        const bool in = i < H / 4;
        u[q] = in ? ((const float4*)Wr)[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        v[q] = in ? ((const float4*)x)[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        b[q] = in && by ? ((const float4*)by)[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    float a = 0.0f;
#pragma unroll
    for (int q = 0; q < Q; q++) {
        a = fmaf(u[q].x, v[q].x * b[q].x, a);
        a = fmaf(u[q].y, v[q].y * b[q].y, a);
        a = fmaf(u[q].z, v[q].z * b[q].z, a);
        a = fmaf(u[q].w, v[q].w * b[q].w, a);
    }
    a = block_sum(a, sh);
    if (tid == 0) {
        *to = a;
        __threadfence();
        *last = atomicAdd(counter, 1u) == blocks - 1;
        if (*last) {
            __threadfence();
            *counter = 0u;
        }
    }
    __syncthreads();
    return *last;
}

// The same rows against the next visit's router, as if they were its rows already: `by` is that visit's norm's weights over this
// one's. Of every row the `NEAR` best by score and bias, and how far they lie over the middle of the k-th and the next one, in
// the spread of the row's scores. All blocks but the last one leave after their score.
__device__ __forceinline__ void ahead(int e, int r, int E, int n, int k, const float* __restrict__ x, const float* __restrict__ by,
                                      const float* __restrict__ Wr, const float* __restrict__ bias, float* __restrict__ logits, const HyJob* __restrict__ gu_t,
                                      const HyJob* __restrict__ dn_t, u32* __restrict__ counter, Ahead* __restrict__ told, u32 seq, float* sh, int* last, float* all)
{
    __shared__ int pick[8 * NEAR], seen[NEAR + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (!scored(x + (size_t)r * H, by, Wr + (size_t)e * H, logits + (size_t)r * E + e, E * n, counter, sh, last)) return;
    const int m = E < NEAR ? E : NEAR;
    for (int q = 0; q < n; q++) ranked_of(logits + (size_t)q * E, bias, E, m, all, seen, [&](int j, int b, float) { pick[q * NEAR + j] = b; });
    if (warp < n) {
        const float* L = logits + (size_t)warp * E;
        float s1 = 0.0f, s2 = 0.0f;
        for (int i = lane; i < E; i += 32) {
            const float v = sigm(__ldcg(L + i)) + bias[i];
            s1 += v;
            s2 += v * v;
        }
        for (int o = 16; o > 0; o >>= 1) {
            s1 += __shfl_xor_sync(FULL, s1, o);
            s2 += __shfl_xor_sync(FULL, s2, o);
        }
        const float mean = s1 / E, per = rsqrtf(fmaxf(s2 / E - mean * mean, 1e-12f));
        const int* mine = pick + warp * NEAR;
        if (lane < NEAR) {
            auto key = [&](int b) { return sigm(__ldcg(L + b)) + bias[b]; };
            // a layer with fewer experts: the places behind them say the least likely one again
            const int b = mine[lane < m ? lane : m - 1];
            const float cut = 0.5f * (key(mine[k - 1]) + key(mine[k]));
            told->near[warp * NEAR + lane].e = gu_t[b].w != 0 && dn_t[b].w != 0 ? b : ~b;
            told->near[warp * NEAR + lane].over = (key(b) - cut) * per;
        }
        __threadfence_system();
    }
    __syncthreads();
    if (tid == 0) told->seq = seq;
}

// Up to 8 rows' routing and their experts' jobs in one launch: a block a router row and row; the last to finish picks, puts
// equal experts side by side (`pos`: a pick's place, `src`: a place's row), writes a job a distinct expert (then empty ones up
// to n k) and the shared expert's down job behind them, and tells the host. An expert whose table entry has no weights is not
// here: its job stays empty and its weight on the card is 0. `apart`: the shared expert's gate/up (1) or down job
// (2) goes in a launch of its own. Blocks E .. 2 E: `ahead`, all that ends in 2. Grid (E or 2 E, n), 256 threads.
extern "C" __global__ void hy_gl_route(const float* __restrict__ x, const float* __restrict__ Wr, const float* __restrict__ bias, float* __restrict__ logits,
                                       int E, int n, int k, float route_scale, const HyJob* __restrict__ gu_t, const HyJob* __restrict__ dn_t,
                                       HyJob* __restrict__ gu_a, HyJob* __restrict__ dn_a, float* __restrict__ pwt, int* __restrict__ pos,
                                       int* __restrict__ src, u64 qq0, u64 qq1, u64 ys, int inter, int bpj_gu, int bpj_dn, int apart,
                                       u32* __restrict__ counter, Told* __restrict__ told, u32 seq, const float* __restrict__ by2, const float* __restrict__ Wr2,
                                       const float* __restrict__ bias2, float* __restrict__ logits2, const HyJob* __restrict__ gu_t2, const HyJob* __restrict__ dn_t2,
                                       u32* __restrict__ counter2, Ahead* __restrict__ told2)
{
    PDL_PRO();
    __shared__ float sh[32];
    __shared__ int last;
    __shared__ int pick[64], first[64], seen[33];
    __shared__ float wt[64];
    __shared__ __align__(16) float all[1024];
    const int e = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, nk = n * k;
    if (e >= E) return ahead(e - E, r, E, n, k, x, by2, Wr2, bias2, logits2, gu_t2, dn_t2, counter2, told2, seq, sh, &last, all);
    if (!scored(x + (size_t)r * H, nullptr, Wr + (size_t)e * H, logits + (size_t)r * E + e, E * n, counter, sh, &last)) return;
    for (int q = 0; q < n; q++)
        ranked_of(logits + (size_t)q * E, bias, E, k, all, seen, [&](int j, int b, float s) {
            pick[q * k + j] = b;
            wt[q * k + j] = s;
        });
    if (warp < n) {
        float tot = 0.0f;
        for (int j = 0; j < k; j++) tot += wt[warp * k + j];
        __syncwarp();
        if ((tid & 31) < k) wt[warp * k + (tid & 31)] = wt[warp * k + (tid & 31)] / (tot + 1e-20f) * route_scale;
    }
    __syncthreads();
    int place = 0, mine = 0, before = 0;
    if (tid < nk) {
        for (int i = 0; i < nk; i++) {
            const bool same = pick[i] == pick[tid];
            place += pick[i] < pick[tid] || (same && i < tid);
            before += same && i < tid;
            mine += same;
        }
        first[tid] = before == 0;
        pos[tid] = place;
        src[place] = tid / k;
        const bool here = gu_t[pick[tid]].w != 0 && dn_t[pick[tid]].w != 0;
        pwt[tid] = here ? wt[tid] : 0.0f;
        told->pick[tid].e = here ? pick[tid] : ~pick[tid];
        told->pick[tid].w = wt[tid];
        __threadfence_system();
    }
    __syncthreads();
    if (tid == 0) told->seq = seq;
    // the jobs, in the experts' order; the places without one of their own stay empty behind them
    if (tid < nk) {
        int j = 0;
        for (int i = 0; i < nk; i++) j += first[i] && (first[tid] ? pick[i] < pick[tid] : true);
        if (!first[tid])
            for (int i = 0; i < tid; i++) j += !first[i];
        HyJob g = gu_t[pick[tid]], d = dn_t[pick[tid]];
        const bool here = first[tid] && g.w != 0 && d.w != 0;
        g.y = qq0 + (u64)place * inter * 2;
        g.res = qq1 + (u64)place * inter * 2;
        g.ystride = inter;
        g.blk0 = j * bpj_gu;
        g.xoff = n == 1 ? 0 : place * H;
        g.nr = mine;
        d.y = ys + (u64)place * H * 4;
        d.res = 0;
        d.ystride = H;
        d.blk0 = j * bpj_dn;
        d.xoff = place * inter;
        d.nr = mine;
        if (!here) g.rows = d.rows = 0;
        gu_a[j] = g;
        dn_a[j] = d;
    }
    if (tid == nk) {
        HyJob g = gu_t[E], d = dn_t[E];
        g.y = qq0 + (u64)nk * inter * 2;
        g.res = qq1 + (u64)nk * inter * 2;
        g.ystride = inter;
        g.blk0 = (apart & 1) ? 0 : nk * bpj_gu;
        g.xoff = n == 1 ? 0 : nk * H;
        g.nr = n;
        d.y = ys + (u64)nk * H * 4;
        d.res = 0;
        d.ystride = H;
        d.blk0 = (apart & 2) ? 0 : nk * bpj_dn;
        d.xoff = nk * inter;
        d.nr = n;
        gu_a[nk] = g;
        dn_a[nk] = d;
    }
}

// The rows of the planes the experts read, in the experts' order; behind them every row once more for the shared one.
// Grid (nk + n), 256 threads.
extern "C" __global__ void hy_gl_gather(const u32* __restrict__ x0, const u32* __restrict__ x1, const int* __restrict__ src, int nk,
                                        u32* __restrict__ y0, u32* __restrict__ y1)
{
    PDL_PRO();
    const int q = blockIdx.x, r = q < nk ? src[q] : q - nk;
    for (int i = threadIdx.x; i < H / 2; i += 256) {
        y0[(size_t)q * (H / 2) + i] = x0[(size_t)r * (H / 2) + i];
        y1[(size_t)q * (H / 2) + i] = x1[(size_t)r * (H / 2) + i];
    }
}

// Below sm_80 (no bf16 tensor-core shape): a few rows' routed experts, bit for bit what `hy_mmpk_1_1_16_1` (`hy_gl_duo2`,
// gate and up in two bits) and `hy_mmpk_1_1_16_6` (`hy_gl_duo4`, `down` in four) of hyb.cu write: their arithmetic and their
// order of sums (a lane's 8 columns a group, four lanes, then the 16 warps). There a warp asks for the words of two of its
// groups at a time and waits for them; here for all of its groups at once, and the rows come as f32 (`hy_gl_both`), one load
// for the two halves of both planes. Four rows of a job at the most. Grid (jobs * tiles), 512 threads.
// BITS: 4; 2, the mid-rise (c - 1.5) s; 1, the affine (c - 1) s of two bits. C: the columns. G: the groups at once.
template <int BITS, int C, int G = (C / 32 + 15) / 16>
__device__ __forceinline__ void duo_sums(const HyJob& jb, int tile, const float* __restrict__ x, int stride, int nr, int ccb, float (&acc)[4][2])
{
    constexpr int ALL = (C / 32 + 15) / 16, WORDS = BITS == 4 ? 2 : 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const float2 pa = ((const float2*)jb.aux1)[tile * 16 + gid], pb = ((const float2*)jb.aux1)[tile * 16 + gid + 8];
    const float* __restrict__ x0 = x + jb.xoff + 2 * tig;
    for (int from = 0; from < ALL; from += G) {
        const int g0 = warp * ALL + from, gs = min(C / 32, min(g0 + G, warp * ALL + ALL)) - g0;
        const size_t tg = (size_t)tile * (C / 32) + g0;
        x = x0 + g0 * 32;
        const u32* W = (const u32*)jb.w + (tg * 32 + lane) * WORDS;
        const u8* Cc = (const u8*)jb.aux0 + tg * ccb;
        u32 w[G][WORDS], c[G];
#pragma unroll
        for (int g = 0; g < G; g++) {
#pragma unroll
            for (int k = 0; k < WORDS; k++) w[g][k] = 0u;
            c[g] = 0u;
            if (g >= gs) continue;
            if (WORDS == 2) {
                const uint2 v = *(const uint2*)(W + g * 64);
                w[g][0] = v.x;
                w[g][WORDS - 1] = v.y;
            } else {
                w[g][0] = W[g * 32];
            }
            if (ccb == 16) {
                c[g] = (u32)Cc[g * 16 + gid] | (u32)Cc[g * 16 + gid + 8] << 8;
            } else {
                const int at = (10 * gid) >> 3, sh = (10 * gid) & 7;
                const u32 v = ((u32)Cc[g * 10 + at] | (u32)Cc[g * 10 + at + 1] << 8) >> sh;
                c[g] = (v & 31u) | ((v >> 5) & 31u) << 8;
            }
        }
#pragma unroll
        for (int g = 0; g < G; g++) {
            if (g >= gs) break;
            const u32 ca = c[g] & 255u, cb = c[g] >> 8;
            float sa, sb;
            if (BITS == 4) {
                const float fa = __fsub_rn(__uint_as_float(0x4B000000u | ca), 8388608.0f), fb = __fsub_rn(__uint_as_float(0x4B000000u | cb), 8388608.0f);
                sa = exp2f(fmaf(fa, pa.y, pa.x)), sb = exp2f(fmaf(fb, pb.y, pb.x));
            } else {
                // a code less one, exactly, by its bits
                const float half = BITS == 1 ? 1.0f : 0.5f;
                const float fa = __fsub_rn(__uint_as_float(0x4B000000u | ca), 8388609.0f), fb = __fsub_rn(__uint_as_float(0x4B000000u | cb), 8388609.0f);
                sa = ca ? half * exp2f(fmaf(fa, pa.y, pa.x)) : 0.0f, sb = cb ? half * exp2f(fmaf(fb, pb.y, pb.x)) : 0.0f;
            }
            float al[4], ah[4], bl[4], bh[4];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float z = BITS == 4 ? 136.0f : BITS == 1 ? 129.0f : 131.0f;
                u32 a, b;
                if (BITS == 4) {
                    const u32 v = w[g][(q >> 1) & (WORDS - 1)] >> (8 * (q & 1));
                    a = (v & 0x000F000Fu) | 0x43004300u;
                    b = ((v >> 4) & 0x000F000Fu) | 0x43004300u;
                } else {
                    a = w[g][0] >> (4 * q), b = w[g][0] >> (4 * q + 2);
                    a = BITS == 1 ? (a & 0x00030003u) | 0x43004300u : (a & 0x00030003u) << 1 | 0x43004300u;
                    b = BITS == 1 ? (b & 0x00030003u) | 0x43004300u : (b & 0x00030003u) << 1 | 0x43004300u;
                }
                al[q] = __fsub_rn(__uint_as_float(a << 16), z);
                ah[q] = __fsub_rn(__uint_as_float(a & 0xFFFF0000u), z);
                bl[q] = __fsub_rn(__uint_as_float(b << 16), z);
                bh[q] = __fsub_rn(__uint_as_float(b & 0xFFFF0000u), z);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= nr) break;
                const float2* X = (const float2*)(x + (size_t)j * stride + g * 32);
                float2 v[4];
#pragma unroll
                for (int q = 0; q < 4; q++) v[q] = X[4 * q];
                float da = 0.0f, db = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    da = fmaf(al[q], v[q].x, da);
                    da = fmaf(ah[q], v[q].y, da);
                    db = fmaf(bl[q], v[q].x, db);
                    db = fmaf(bh[q], v[q].y, db);
                }
                acc[j][0] = fmaf(sa, da, acc[j][0]);
                acc[j][1] = fmaf(sb, db, acc[j][1]);
            }
        }
    }
}

// The block's job among `njobs`, the last whose first block is at most this one.
__device__ __forceinline__ int duo_job(const HyJob* __restrict__ jobs, int njobs)
{
    const int bid = blockIdx.x, lane = threadIdx.x & 31;
    int jx = 0;
    if (njobs <= 32) {
        const int b0 = lane < njobs ? jobs[lane].blk0 : 0x7fffffff;
        const unsigned m = __ballot_sync(0xffffffffu, b0 <= bid);
        return m ? 31 - __clz(m) : 0;
    }
    for (int hi = njobs - 1; jx < hi;) {
        const int mid = (jx + hi + 1) >> 1;
        if (bid >= jobs[mid].blk0) jx = mid;
        else hi = mid - 1;
    }
    return jx;
}

// The four lanes' sums of a warp into its part; behind the barrier output i of 8 nr (row, gid) is their sum over the warps.
__device__ __forceinline__ void duo_part(float (*part)[4][8][2], const float (&acc)[4][2], int nr)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        if (j >= nr) break;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float v = acc[j][h];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
            if ((lane & 3) == 0) part[warp][j][lane >> 2][h] = v;
        }
    }
    __syncthreads();
}
__device__ __forceinline__ float duo_sum(const float (*part)[4][8][2], int j, int gd, int h)
{
    float v = part[0][j][gd][h];
#pragma unroll
    for (int k = 1; k < 16; k++) v = __fadd_rn(v, part[k][j][gd][h]);
    return v;
}

extern "C" __global__ void __launch_bounds__(512) hy_gl_duo2(const HyJob* __restrict__ jobs, int njobs, const float* __restrict__ x, int stride, int n, int ccb)
{
    __shared__ float part[16][4][8][2];
    const HyJob jb = jobs[duo_job(jobs, njobs)];
    if (jb.rows <= 0) return;
    const int nr = jb.nr > 0 ? min(n, jb.nr) : n, tile = blockIdx.x - jb.blk0, tid = threadIdx.x;
    float acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    if ((jb.kind & 0xFF) == 9) duo_sums<1, H>(jb, tile, x, stride, nr, ccb, acc);
    else duo_sums<2, H>(jb, tile, x, stride, nr, ccb, acc);
    duo_part(part, acc, nr);
    if (tid >= nr * 8) return;
    const int j = tid >> 3, gd = tid & 7, r = tile * 8 + gd;
    if (2 * r >= jb.rows) return;
    float g = duo_sum(part, j, gd, 0), u = duo_sum(part, j, gd, 1);
    if (jb.lim > 0.0f) {
        g = fminf(g, jb.lim);
        u = fminf(fmaxf(u, -jb.lim), jb.lim);
    }
    const float v = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
    const size_t at = (size_t)j * jb.ystride + r;
    const u16 a = f2bf(v);
    ((u16*)jb.y)[at] = a;
    ((u16*)jb.res)[at] = f2bf(__fsub_rn(v, bf2f(a)));
}

template <int C, int G>
__device__ __forceinline__ void duo_four(const HyJob* __restrict__ jobs, int njobs, const float* __restrict__ x, int stride, int n, int ccb)
{
    __shared__ float part[16][4][8][2];
    const HyJob jb = jobs[duo_job(jobs, njobs)];
    if (jb.rows <= 0) return;
    const int nr = jb.nr > 0 ? min(n, jb.nr) : n, tile = blockIdx.x - jb.blk0, tid = threadIdx.x;
    float acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    duo_sums<4, C, G>(jb, tile, x, stride, nr, ccb, acc);
    duo_part(part, acc, nr);
    if (tid >= nr * 16) return;
    const int j = tid >> 4, h = (tid >> 3) & 1, gd = tid & 7, r = tile * 16 + gd + 8 * h;
    if (r < jb.rows) ((float*)jb.y)[(size_t)j * jb.ystride + r] = duo_sum(part, j, gd, h);
}
extern "C" __global__ void __launch_bounds__(512) hy_gl_duo4(const HyJob* __restrict__ jobs, int njobs, const float* __restrict__ x, int stride, int n, int ccb)
{
    duo_four<EI, (EI / 32 + 15) / 16>(jobs, njobs, x, stride, n, ccb);
}
// the attention's output product, 32 groups a warp and more: eight at a time
extern "C" __global__ void __launch_bounds__(512) hy_gl_duo_out(const HyJob* __restrict__ jobs, int njobs, const float* __restrict__ x, int stride, int n, int ccb)
{
    duo_four<NH * VD, 8>(jobs, njobs, x, stride, n, ccb);
}

// y[q] = both planes of row q (or, of the first nk, of row src[q]; behind them row q - nk), summed, f32: rows of w numbers.
// Grid (rows), 256 threads.
extern "C" __global__ void hy_gl_both(const u32* __restrict__ x0, const u32* __restrict__ x1, const int* __restrict__ src, int nk, float2* __restrict__ y, int w)
{
    const int q = blockIdx.x, r = q < nk ? src[q] : q - nk;
    for (int i = threadIdx.x; i < w / 2; i += 256) {
        const u32 a = x0[(size_t)r * (w / 2) + i], b = x1[(size_t)r * (w / 2) + i];
        y[(size_t)q * (w / 2) + i] = make_float2(__fadd_rn(__uint_as_float(a << 16), __uint_as_float(b << 16)),
                                                 __fadd_rn(__uint_as_float(a & 0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u)));
    }
}

// A prompt's picks: every row's k experts and weights. A warp a row, 256 threads.
extern "C" __global__ void hy_gl_topk(const float* __restrict__ logits, const float* __restrict__ bias, int n, int E, int k, float route_scale,
                                      int* __restrict__ pidx, float* __restrict__ pwt)
{
    PDL_PRO();
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= n) return;
    int* pi = pidx + (size_t)r * k;
    float* pw = pwt + (size_t)r * k;
    float w[32];
    const float tot = best_of(logits + (size_t)r * E, bias, E, k, [&](int j, int b, float s) {
        pi[j] = b;
        w[j] = s;
    });
    if (lane == 0)
        for (int j = 0; j < k; j++) pw[j] = w[j] / (tot + 1e-20f) * route_scale;
}

// Row q of the output is row src[q] of x: as planes (`o1`) or f16. Grid (rows, H / 1024), 256 threads of four numbers each: a thread
// with more of them would wait for its loads one after another.
extern "C" __global__ void hy_gl_rows(const float* __restrict__ x, const int* __restrict__ src, u16* __restrict__ o0, u16* __restrict__ o1)
{
    PDL_PRO();
    const int i = (blockIdx.y * 256 + threadIdx.x) * 4;
    if (i >= H) return;
    const size_t to = (size_t)blockIdx.x * H + i;
    const float4 v = *(const float4*)(x + (size_t)src[blockIdx.x] * H + i);
    if (o1) {
        put2(o0, o1, to, v.x);
        put2(o0, o1, to + 1, v.y);
        put2(o0, o1, to + 2, v.z);
        put2(o0, o1, to + 3, v.w);
        return;
    }
    *(uint2*)(o0 + to) = make_uint2((u32)f2h(v.x) | ((u32)f2h(v.y) << 16), (u32)f2h(v.z) | ((u32)f2h(v.w) << 16));
}

// The rows `src` of x as they are, for the host (`o` in its memory). Grid (rows), 256 threads.
extern "C" __global__ void hy_gl_take(const float* __restrict__ x, const int* __restrict__ src, float* __restrict__ o)
{
    PDL_PRO();
    const int q = blockIdx.x;
    const float* xr = x + (size_t)src[q] * H;
    for (int i = threadIdx.x; i < H; i += 256) o[(size_t)q * H + i] = xr[i];
}

// The ladders of a matrix's `rows` rows, two f16 each at `a`, as the tiles want them; of a pair, whose tiles have eight
// rows of the gate (`a`), then the same eight of up (`b`). Grid (rows / 256), 256 threads.
extern "C" __global__ void hy_gl_ladder(const u16* __restrict__ a, const u16* __restrict__ b, int rows, int pair, float* __restrict__ out)
{
    PDL_PRO();
    const int to = blockIdx.x * 256 + threadIdx.x;
    if (to >= rows) return;
    const u16* from = pair && (to & 8) ? b : a;
    const int r = pair ? (to >> 4) * 8 + (to & 7) : to;
    out[to * 2] = h2f(from[r * 2]);
    out[to * 2 + 1] = h2f(from[r * 2 + 1]);
}

// An expert that leaves the card, from its tiles back to the file's planes, bit for bit: the inverses of `hy_repack` and
// `hy_gl_ladder`. `pair`: tile rows 8 .. 15 are the rows of B.
__device__ __forceinline__ int un_row(int r, int pair, int* second)
{
    *second = pair && (r & 8);
    return pair ? (r >> 4) * 8 + (r & 7) : r;
}

// Row r's code in tile group tg, as `rung` of hyb.cu: `ccb` bytes a group, 16 = a byte a row, 10 = fields of ten bits for r and r + 8.
__device__ __forceinline__ u32 un_rung(const u8* Cc, size_t tg, int r, int ccb)
{
    if (ccb == 16) return Cc[tg * 16 + r];
    const u8* p = Cc + tg * ccb;
    const int bit = 10 * (r & 7), at = bit >> 3, sh = (bit & 7) + ((r & 8) ? 5 : 0);
    return ((((u32)p[at] | ((u32)p[at + 1] << 8)) >> sh) & 31u);
}

// The nibbles [row][group][16 bytes]. A thread a (tile, group, lane), 256 a block.
extern "C" __global__ void hy_gl_unpack(const uint2* __restrict__ T, u8* __restrict__ A, u8* __restrict__ B, int pair, int rows, int cols)
{
    PDL_PRO();
    const int gpr = cols >> 5, ntile = (rows + 15) >> 4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)ntile * gpr * 32) return;
    const int lane = (int)(idx & 31), gid = lane >> 2, tig = lane & 3;
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const uint2 X = T[idx];
    for (int h = 0; h < 2; h++) {
        const int r = tile * 16 + gid + 8 * h;
        if (r >= rows) continue;
        int second;
        const int sr = un_row(r, pair, &second);
        u8* to = (second ? B : A) + ((size_t)sr * gpr + g) * 16 + tig;
        for (int q = 0; q < 4; q++) {
            // word q of the row's four: half q >> 1, field 2 (q & 1) + h
            const u32 x = (q >> 1) ? X.y : X.x;
            const int m = 2 * (q & 1) + h;
            to[4 * q] = (u8)(((x >> (4 * m)) & 0xFu) | (((x >> (4 * m + 16)) & 0xFu) << 4));
        }
    }
}

// `hy_gl_unpack` of two bits, the inverse of `hy_repack2`: [row][group][8 bytes]. A byte has the codes of two lanes, written by the
// even one.
extern "C" __global__ void hy_gl_unpack2(const u32* __restrict__ T, u8* __restrict__ A, u8* __restrict__ B, int pair, int rows, int cols)
{
    PDL_PRO();
    const int gpr = cols >> 5, ntile = (rows + 15) >> 4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)ntile * gpr * 32 || (idx & 1)) return;
    const int lane = (int)(idx & 31), gid = lane >> 2, tig = lane & 3;
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const u32 x = T[idx], y = T[idx + 1];
    for (int h = 0; h < 2; h++) {
        const int r = tile * 16 + gid + 8 * h;
        if (r >= rows) continue;
        int second;
        const int sr = un_row(r, pair, &second);
        u8* to = (second ? B : A) + ((size_t)sr * gpr + g) * 8 + (tig >> 1);
        for (int q = 0; q < 4; q++) {
            // columns 8 q + 2 tig and the next one, of this lane and of the one behind it
            const int at = 2 * ((q >> 1) * 4 + 2 * (q & 1) + h);
            to[2 * q] = (u8)(((x >> at) & 3u) | (((x >> (16 + at)) & 3u) << 2) | (((y >> at) & 3u) << 4) | (((y >> (16 + at)) & 3u) << 6));
        }
    }
}

// The rows' ladders, two f16 each, and their codes of five bits, `stride` bytes a row: eight groups are five bytes. Grid (rows), 256 threads.
extern "C" __global__ void hy_gl_unrung(const u8* __restrict__ Cc, const float* __restrict__ lad, u16* __restrict__ lA, u16* __restrict__ lB,
                                        u8* __restrict__ cA, u8* __restrict__ cB, int stride, int pair, int rows, int cols, int ccb)
{
    PDL_PRO();
    const int gpr = cols >> 5, r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    int second;
    const int sr = un_row(r, pair, &second);
    if (tid == 0) {
        u16* l = (second ? lB : lA) + (size_t)sr * 2;
        l[0] = f2h(lad[r * 2]);
        l[1] = f2h(lad[r * 2 + 1]);
    }
    u8* to = (second ? cB : cA) + (size_t)sr * stride;
    const size_t tg0 = (size_t)(r >> 4) * gpr;
    for (int b = tid; b < stride; b += 256) {
        // byte b: bits 8 b .. + 7, from two codes or three
        u32 v = 0;
        for (int g = 8 * b / 5; g <= (8 * b + 7) / 5 && g < gpr; g++) {
            const int d = 8 * b - 5 * g;
            const u32 e = un_rung(Cc, tg0 + g, r & 15, ccb);
            v |= d >= 0 ? e >> d : e << -d;
        }
        to[b] = (u8)v;
    }
}

// y[to[b]] += sum over q in [off[b], off[b + 1]) of w[q] scale rows[from[q]]: what a batch of experts adds to a prompt's
// rows. Grid (rows touched, H / 1024), 256 threads of four numbers each, as `hy_gl_rows`.
extern "C" __global__ void hy_gl_sum(float* __restrict__ y, const float* __restrict__ rows, const int* __restrict__ to, const int* __restrict__ off,
                                     const int* __restrict__ from, const float* __restrict__ w, float scale)
{
    PDL_PRO();
    const int b = blockIdx.x, i = (blockIdx.y * 256 + threadIdx.x) * 4;
    if (i >= H) return;
    const int a = off[b], z = off[b + 1];
    float4* yr = (float4*)(y + (size_t)to[b] * H + i);
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int q = a; q < z; q++) {
        const float4 v = *(const float4*)(rows + (size_t)from[q] * H + i);
        const float f = w[q];
        s = make_float4(fmaf(f, v.x, s.x), fmaf(f, v.y, s.y), fmaf(f, v.z, s.z), fmaf(f, v.w, s.w));
    }
    const float4 o = *yr;
    *yr = make_float4(fmaf(s.x, scale, o.x), fmaf(s.y, scale, o.y), fmaf(s.z, scale, o.z), fmaf(s.w, scale, o.w));
}

// The largest logit of a row and its share of the softmax: out[r] = { token, probability }. A block a row, 1024 threads.
extern "C" __global__ void hy_gl_pick(const float* __restrict__ logits, int vocab, int2* __restrict__ out)
{
    PDL_PRO();
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ float sh[32];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* L = logits + (size_t)r * vocab;
    float v = NEG;
    int at = 0x7fffffff;
    for (int i = tid; i < vocab; i += 1024) {
        const float l = L[i];
        if (l > v) {
            v = l;
            at = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(FULL, v, o);
        const int a2 = __shfl_xor_sync(FULL, at, o);
        if (v2 > v || (v2 == v && a2 < at)) {
            v = v2;
            at = a2;
        }
    }
    if (lane == 0) {
        bv[warp] = v;
        bi[warp] = at;
    }
    __syncthreads();
    for (int w = 0; w < 32; w++)
        if (bv[w] > v || (bv[w] == v && bi[w] < at)) {
            v = bv[w];
            at = bi[w];
        }
    float s = 0.0f;
    for (int i = tid; i < vocab; i += 1024) s += expf(L[i] - v);
    s = block_sum(s, sh);
    if (tid == 0) out[r] = make_int2(at, __float_as_int(1.0f / s));
}

#if __CUDA_ARCH__ >= 800
// ---------------------------------------------------------- experts in passing
//
// An expert that comes over the bus for a row or two is computed from the bytes of the file: laying out its tiles took the card
// longer than the product. The arithmetic is `mmp_body`'s of hyb.cu with a tile a block and 16 warps, bit for bit.
__device__ __forceinline__ u32 bf16x2_less(u32 h, u32 off)
{
    u32 d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(h), "r"(0x3F803F80u), "r"(off));
    return d;
}

__device__ __forceinline__ void mma_bf(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Jobs of matrices as the file has them ([codes][row params][5-bit rungs, `pad0` bytes a row]): `w` the matrix, or a pair's gate,
// `aux0` its up. BITS 2 or 4. NT x 4 input rows; a tile of 16 rows a block (of a pair 8 of gate, then the same 8 of up).
template <int NT, int BITS>
__device__ __forceinline__ void raw_body(const HyJob* __restrict__ jobs, int njobs, const u16* __restrict__ x0, const u16* __restrict__ x1,
                                         int xstride, int nrows_in, int cols)
{
    constexpr int KS = 16, UG = 2;
    __shared__ float part[KS][NT][32][2];
    const int bid = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    int jx = 0, jhi = njobs - 1;
    while (jx < jhi) {
        const int mid = (jx + jhi + 1) >> 1;
        if (bid >= jobs[mid].blk0) jx = mid;
        else jhi = mid - 1;
    }
    const HyJob jb = jobs[jx];
    if (jb.rows <= 0) return;
    const int nrows = jb.nr > 0 ? min(nrows_in, jb.nr) : nrows_in, rows = jb.rows, tile = bid - jb.blk0, gpr = cols >> 5;
    const bool pair = jb.kind & 0x100;
    const int own = pair ? rows >> 1 : rows;
    // the lane's two rows, gid and gid + 8 of the tile
    const u32 *W[2], *C[2];
    int c0[2]; // the first rung's bit in its word: `pad0` need not be a multiple of four
    float2 lad[2];
    bool in[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = tile * 16 + gid + 8 * h, sr = pair ? tile * 8 + gid : r;
        const char* m = (const char*)(pair && h ? jb.aux0 : jb.w);
        const size_t per = (size_t)gpr * 4 * BITS;
        in[h] = r < rows;
        W[h] = (const u32*)(m + sr * per);
        const size_t ro = (size_t)sr * jb.pad0;
        C[h] = (const u32*)(m + own * (per + 4) + (ro & ~(size_t)3));
        c0[h] = (int)(ro & 3) * 8;
        const u16* p = (const u16*)(m + own * per) + 2 * sr;
        lad[h] = in[h] ? make_float2(h2f(p[0]), h2f(p[1])) : make_float2(0.0f, 0.0f);
    }
    const int per = (gpr + KS - 1) / KS, g0 = min(gpr, warp * per), g1 = min(gpr, g0 + per);
    float acc[NT][2];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = 0.0f;
    for (int gb = g0; gb < g1; gb += UG) {
        // [group][row][quarter of the group's columns]: the lane's two weights there
        u32 a[UG][2][4];
        float sc[UG][2];
#pragma unroll
        for (int u = 0; u < UG; u++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int g = gb + u;
                sc[u][h] = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; q++) a[u][h][q] = BITS == 4 ? 0x00080008u : 0u;
                if (g >= g1 || !in[h]) continue;
                const int bit = c0[h] + g * 5, sh = bit & 31;
                u32 v = C[h][bit >> 5] >> sh;
                if (sh > 27) v |= C[h][(bit >> 5) + 1] << (32 - sh);
                const int code = v & 31u;
                if (BITS == 4) {
                    const uint4 n = ((const uint4*)W[h])[g];
                    const u32 w[4] = {n.x, n.y, n.z, n.w};
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const u32 b = w[q] >> (8 * tig);
                        a[u][h][q] = (b & 0xFu) | ((b & 0xF0u) << 12);
                    }
                    sc[u][h] = exp2f(fmaf((float)code, lad[h].y, lad[h].x));
                } else {
                    const uint2 n = ((const uint2*)W[h])[g];
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const u32 b = (q & 2 ? n.y : n.x) >> (16 * (q & 1) + 4 * tig);
                        a[u][h][q] = (b & 3u) | ((b & 12u) << 14);
                    }
                    sc[u][h] = code ? 0.5f * exp2f(fmaf((float)(code - 1), lad[h].y, lad[h].x)) : 0.0f;
                }
            }
#pragma unroll
        for (int u = 0; u < UG; u++) {
            const int g = gb + u;
            if (g >= g1) break;
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int q = 0; q < 4; q++)
                    a[u][h][q] = BITS == 4 ? bf16x2_less(a[u][h][q] | 0x43004300u, 0xC308C308u) : bf16x2_less((a[u][h][q] << 1) | 0x43004300u, 0xC303C303u);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t * 4 >= nrows) break;
                const int j = t * 4 + (gid >> 1);
                u32 b[4] = {0u, 0u, 0u, 0u};
                if (j < nrows) {
                    const u16* x = (gid & 1 ? x1 : x0) + (size_t)jb.xoff + (size_t)j * xstride + g * 32 + 2 * tig;
#pragma unroll
                    for (int q = 0; q < 4; q++) b[q] = *(const u32*)(x + 8 * q);
                }
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_bf(c, a[u][0][0], a[u][1][0], a[u][0][1], a[u][1][1], b[0], b[1]);
                mma_bf(c, a[u][0][2], a[u][1][2], a[u][0][3], a[u][1][3], b[2], b[3]);
                acc[t][0] = fmaf(sc[u][0], __fadd_rn(c[0], c[1]), acc[t][0]);
                acc[t][1] = fmaf(sc[u][1], __fadd_rn(c[2], c[3]), acc[t][1]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        part[warp][t][lane][0] = acc[t][0];
        part[warp][t][lane][1] = acc[t][1];
    }
    __syncthreads();
    const int t = warp % NT, j = t * 4 + tig;
    if (warp >= NT || j >= nrows) return;
    float v[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        v[h] = part[0][t][lane][h];
#pragma unroll
        for (int k = 1; k < KS; k++) v[h] = __fadd_rn(v[h], part[k][t][lane][h]);
    }
    const size_t row = (size_t)j * jb.ystride;
    if (pair) {
        if (jb.lim > 0.0f) {
            v[0] = fminf(v[0], jb.lim);
            v[1] = fminf(fmaxf(v[1], -jb.lim), jb.lim);
        }
        if (in[0]) put2((u16*)jb.y, (u16*)jb.res, row + tile * 8 + gid, __fmul_rn(__fdiv_rn(v[0], __fadd_rn(1.0f, expf(-v[0]))), v[1]));
        return;
    }
    float* y = (float*)jb.y + row + tile * 16 + gid;
    if (in[0]) y[0] = v[0];
    if (in[1]) y[8] = v[1];
}

#define RAW(NT, BITS)                                                                                                                 \
    extern "C" __global__ void hy_gl_raw_##NT##_##BITS(const HyJob* __restrict__ jobs, int nj, const u16* __restrict__ x0,              \
                                                       const u16* __restrict__ x1, int xstride, int n, int cols)                        \
    {                                                                                                                                   \
        PDL_PRO();                                                                                                                      \
        raw_body<NT, BITS>(jobs, nj, x0, x1, xstride, n, cols);                                                                         \
    }
RAW(1, 2) RAW(1, 4) RAW(2, 2) RAW(2, 4)

// Rows r0 .. r0 + nr of a matrix as the file has it (`raw_body`; `up`: of a pair, 8 rows of gate `m` and the same 8 of up in turn) as
// f16 rows for cuBLAS: the numbers `hy_expand_q2r` and `hy_expand_pr` of hyb.cu make of its tiles. A thread a word of codes.
template <int BITS>
__device__ __forceinline__ void raw_open(const char* __restrict__ m, const char* __restrict__ up, u16* __restrict__ out, int rows, int cols,
                                         int r0, int nr, int stride)
{
    constexpr int AW = 32 / BITS;
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x, words = (u32)cols / AW;
    if (i >= (u32)nr * words) return;
    const u32 n = i / words, k = i - n * words, r = (u32)r0 + n, sr = up ? (r >> 4) * 8 + (r & 7) : r;
    const char* w = up && (r & 8) ? up : m;
    const size_t own = up ? rows >> 1 : rows, per = (size_t)words * 4, ro = (size_t)sr * stride;
    const u32* c = (const u32*)(w + own * (per + 4) + (ro & ~(size_t)3));
    const u32 bit = (u32)(ro & 3) * 8 + k * AW / 32 * 5, sh = bit & 31;
    const u16* p = (const u16*)(w + own * per) + 2 * sr;
    const u32 v = ((const u32*)(w + sr * per))[k];
    u32 code = c[bit >> 5] >> sh;
    if (sh > 27) code |= c[(bit >> 5) + 1] << (32 - sh);
    code &= 31u;
    const float sc = BITS == 4 ? exp2f(fmaf((float)code, h2f(p[1]), h2f(p[0]))) : code ? exp2f(fmaf((float)code - 1.0f, h2f(p[1]), h2f(p[0]))) : 0.0f;
    const float off = BITS == 4 ? 8.0f : 1.5f;
    u32 q[AW / 2];
#pragma unroll
    for (int j = 0; j < AW / 2; j++) {
        const u32 two = v >> (2 * BITS * j), mask = (1u << BITS) - 1;
        q[j] = (u32)f2h(((float)(two & mask) - off) * sc) | ((u32)f2h(((float)((two >> BITS) & mask) - off) * sc) << 16);
    }
    uint4* to = (uint4*)(out + (size_t)n * cols + k * AW);
#pragma unroll
    for (int j = 0; j < AW / 8; j++) to[j] = make_uint4(q[4 * j], q[4 * j + 1], q[4 * j + 2], q[4 * j + 3]);
}

#define OPEN(BITS)                                                                                                                    \
    extern "C" __global__ void hy_gl_open_##BITS(const char* __restrict__ m, const char* __restrict__ up, u16* __restrict__ out,        \
                                                 int rows, int cols, int r0, int nr, int stride)                                        \
    {                                                                                                                                   \
        PDL_PRO();                                                                                                                      \
        raw_open<BITS>(m, up, out, rows, cols, r0, nr, stride);                                                                         \
    }
OPEN(2) OPEN(4)
#endif

// Adds y[0..n) into h[0..n) (used to merge NVLink helper cards' MoE contributions during prefill).
extern "C" __global__ void hy_gl_add(float* __restrict__ h, const float* __restrict__ y, int n)
{
    PDL_PRO();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) h[i] += y[i];
}

// ---------------------------------------------------------------- Ling-3.3-flash
//
// What stands behind a conversation's last token and nowhere by position, by its seat. `sr` has four numbers a row: the seat of its
// conversation, the first row of this conversation among those that are worked together, the position behind its last row in the
// pass, its first row in the pass.
#define SEAT(r) sr[4 * (r)]
#define FROM(r) sr[4 * (r) + 1]
#define UPTO(r) sr[4 * (r) + 2]
#define HEAD(r) sr[4 * (r) + 3]
// a position of an unfinished block: its key, its gate, its angles
#define RP (2 * ID + RD)

#if BL > 1
// The key of every block that one of these rows completes: its positions' keys mixed channel by channel by softmax(gate + ape),
// layer-normed, turned to where its first position stands. Positions before the pass come from the ring. Grid (rows), any threads.
extern "C" __global__ void hy_gl_iblock(const float* __restrict__ yk, const float* __restrict__ yg, const float* __restrict__ ape,
                                        const float* __restrict__ iw, const float* __restrict__ ib, const float* __restrict__ ring,
                                        u16* __restrict__ keys, const float* __restrict__ cs, const int* __restrict__ cr, const int* __restrict__ sr)
{
    PDL_PRO();
    __shared__ float sh[32], mix[ID];
    const int r = blockIdx.x, tid = threadIdx.x, p = POS(r);
    if (p % BL != BL - 1) return;
    const float* past = ring + (size_t)SEAT(r) * BL * RP;
    const int r0 = r - (BL - 1), head = HEAD(r);
    float m = 0.0f;
    if (tid < ID) {
        float g[BL], k[BL], top = NEG, den = 0.0f;
#pragma unroll
        for (int j = 0; j < BL; j++) {
            const bool here = r0 + j >= head;
            k[j] = here ? yk[(size_t)(r0 + j) * ID + tid] : past[j * RP + tid];
            g[j] = (here ? yg[(size_t)(r0 + j) * ID + tid] : past[j * RP + ID + tid]) + ape[j * ID + tid];
            top = fmaxf(top, g[j]);
        }
#pragma unroll
        for (int j = 0; j < BL; j++) {
            const float e = expf(g[j] - top);
            m = fmaf(e, k[j], m);
            den += e;
        }
        m /= den;
    }
    const float mean = block_sum(m, sh) / (float)ID, d = tid < ID ? m - mean : 0.0f;
    const float inv = rsqrtf(block_sum(d * d, sh) / (float)ID + 1e-6f);
    if (tid < ID) mix[tid] = fmaf(d * inv, iw[tid], ib[tid]);
    __syncthreads();
    const float* c = r0 >= head ? cs + (size_t)r0 * RD : past + 2 * ID;
    if (tid < ID) keys[((size_t)BASE(r) + p / BL) * ID + tid] = f2h(tid < RD ? turned(tid, mix[tid], mix[tid ^ 1], c) : mix[tid]);
}

// The rows of a block that the pass leaves unfinished go into the ring. After `hy_gl_iblock`. Grid (rows), 256 threads.
extern "C" __global__ void hy_gl_iring(const float* __restrict__ yk, const float* __restrict__ yg, float* __restrict__ ring,
                                       const float* __restrict__ cs, const int* __restrict__ cr, const int* __restrict__ sr)
{
    PDL_PRO();
    const int r = blockIdx.x, p = POS(r);
    if (p < UPTO(r) / BL * BL) return;
    float* to = ring + ((size_t)SEAT(r) * BL + p % BL) * RP;
    for (int e = threadIdx.x; e < RP; e += 256)
        to[e] = e < ID ? yk[(size_t)r * ID + e] : e < 2 * ID ? yg[(size_t)r * ID + e - ID] : cs[(size_t)r * RD + e - 2 * ID];
}
#endif

#ifdef XH
// Kimi delta attention (`linear_core::kda_step`): XH heads of 128 key and XV value channels, convolutions over the last XT rows.
// A row's channels are q | k | v.
#define XK 128
#define XC (XH * (2 * XK + XV))
#define XQ (XH * XK)

// The convolution of a head's channels, SiLU, and the norms of q and k. `q0`: the row `yc` begins with; what is before a conversation's
// first row here comes from its ring. With `W`, blocks past the channels: head h's gate W[h] . x into yb.
// Grid (XC / 128, + XH with `W`, rows), 128 threads.
extern "C" __global__ void hy_gl_kfront(const float* __restrict__ yc, const float* __restrict__ taps, const float* __restrict__ ring,
                                        float* __restrict__ cq, const int* __restrict__ sr, int q0, const float* __restrict__ W,
                                        const float* __restrict__ x, float* __restrict__ yb)
{
    PDL_PRO();
    __shared__ float sh[32];
    const int u = blockIdx.x, i = blockIdx.y, r = q0 + i, tid = threadIdx.x, c = u * XK + tid;
    if (c >= XC) {
        const int h = u - XC / XK;
        const float4* w4 = (const float4*)(W + (size_t)h * H);
        const float4* x4 = (const float4*)(x + (size_t)i * H);
        float a = 0.0f;
        for (int at = tid; at < H / 4; at += 128) {
            const float4 p = w4[at], q = x4[at];
            a = fmaf(p.x, q.x, a);
            a = fmaf(p.y, q.y, a);
            a = fmaf(p.z, q.z, a);
            a = fmaf(p.w, q.w, a);
        }
        a = block_sum(a, sh);
        if (tid == 0) yb[(size_t)i * XH + h] = a;
        return;
    }
    const int first = FROM(r);
    const float* past = ring + (size_t)SEAT(r) * (XT - 1) * XC + c;
    const float* tp = taps + (size_t)c * XT;
    float a = yc[(size_t)i * XC + c] * tp[XT - 1];
#pragma unroll
    for (int j = 0; j < XT - 1; j++) {
        const int s = r - (XT - 1) + j;
        a = fmaf(s >= first ? yc[(size_t)(s - q0) * XC + c] : past[(size_t)(XT - 1 + s - first) * XC], tp[j], a);
    }
    float v = a / (1.0f + expf(-a));
    if (u < 2 * XH) {
        v *= rsqrtf(block_sum(v * v, sh) + 1e-6f);
        if (u < XH) v *= rsqrtf((float)XK);
    }
    cq[(size_t)i * XC + c] = v;
}

// The delta rule, `hy_kda_scan4` of hyb.cu for the rows of several conversations: `sg` has a conversation's seat, its first row and
// how many it has. The state's channels decay by exp(lb sigmoid(exp(A) (f + dt))), beta = sigmoid(b). A lane has a column of the
// state, a warp 32 of its rows. Blocks past the state's move the ring of the convolutions. Grid (XH XV / 32 + XC / 128, conversations).
extern "C" __global__ void __launch_bounds__(128) hy_gl_kscan(const float* __restrict__ cq, const float* __restrict__ yf, const float* __restrict__ yb,
                                                             const float* __restrict__ alog, const float* __restrict__ dt, float lb,
                                                             float* __restrict__ states, float* __restrict__ o, float* __restrict__ rings,
                                                             const float* __restrict__ yc, const int* __restrict__ sg, int q0)
{
    PDL_PRO();
    const int seat = sg[3 * blockIdx.y], first = sg[3 * blockIdx.y + 1] - q0, n = sg[3 * blockIdx.y + 2];
    const int WPR = XV / 32, sblocks = XH * WPR;
    if ((int)blockIdx.x >= sblocks) {
        const int c = ((int)blockIdx.x - sblocks) * 128 + threadIdx.x;
        if (c >= XC) return;
        float* ring = rings + (size_t)seat * (XT - 1) * XC + c;
        float nr[XT];
#pragma unroll
        for (int j = 0; j < XT - 1; j++) {
            const int s = n - (XT - 1) + j;
            nr[j] = s >= 0 ? yc[(size_t)(first + s) * XC + c] : ring[(size_t)(XT - 1 + s) * XC];
        }
#pragma unroll
        for (int j = 0; j < XT - 1; j++) ring[(size_t)j * XC] = nr[j];
        return;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int h = blockIdx.x / WPR, j = (blockIdx.x - h * WPR) * 32 + lane;
    float* S = states + ((size_t)seat * XH + h) * XK * XV + (size_t)(w * 32) * XV + j;
    float s[32];
#pragma unroll
    for (int i = 0; i < 32; i++) s[i] = S[(size_t)i * XV];
    __shared__ float ks[16][128], qs[16][128], gs[16][128];
    __shared__ float bs[16];
    __shared__ float part[2][4][32];
    const float ea = expf(alog[h]);
    for (int t0 = 0; t0 < n; t0 += 16) {
        const int nn = min(n - t0, 16);
        __syncthreads();
        for (int t = w; t < nn; t += 4) {
            const size_t row = first + t0 + t;
            const int at = h * XK + lane * 4;
            *(float4*)(&qs[t][lane * 4]) = *(const float4*)(cq + row * XC + at);
            *(float4*)(&ks[t][lane * 4]) = *(const float4*)(cq + row * XC + XQ + at);
            const float4 f = *(const float4*)(yf + row * XQ + at), d = *(const float4*)(dt + at);
            *(float4*)(&gs[t][lane * 4]) = make_float4(expf(lb * sigm(ea * (f.x + d.x))), expf(lb * sigm(ea * (f.y + d.y))),
                                                       expf(lb * sigm(ea * (f.z + d.z))), expf(lb * sigm(ea * (f.w + d.w))));
            if (lane == 0) bs[t] = sigm(yb[row * XH + h]);
        }
        float vv[16];
#pragma unroll
        for (int t = 0; t < 16; t++) vv[t] = t < nn ? cq[(size_t)(first + t0 + t) * XC + 2 * XQ + h * XV + j] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 16; t++) {
            if (t >= nn) break;
            const float *k = ks[t] + w * 32, *g = gs[t] + w * 32, *q = qs[t] + w * 32;
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; i += 2) {
                a0 = fmaf(s[i], k[i] * g[i], a0);
                a1 = fmaf(s[i + 1], k[i + 1] * g[i + 1], a1);
            }
            part[0][w][lane] = a0 + a1;
            __syncthreads();
            const float kv = part[0][0][lane] + part[0][1][lane] + part[0][2][lane] + part[0][3][lane];
            const float delta = (vv[t] - kv) * bs[t];
            a0 = a1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; i += 2) {
                s[i] = fmaf(k[i], delta, g[i] * s[i]);
                s[i + 1] = fmaf(k[i + 1], delta, g[i + 1] * s[i + 1]);
                a0 = fmaf(q[i], s[i], a0);
                a1 = fmaf(q[i + 1], s[i + 1], a1);
            }
            part[1][w][lane] = a0 + a1;
            __syncthreads();
            if (w == 0)
                o[((size_t)(first + t0 + t) * XH + h) * XV + j] = part[1][0][lane] + part[1][1][lane] + part[1][2][lane] + part[1][3][lane];
        }
    }
#pragma unroll
    for (int i = 0; i < 32; i++) S[(size_t)i * XV] = s[i];
}

// What the heads say, RMS-normed each, under the gate sigmoid(yg): the output projection's rows as planes or f16.
// Grid (XH, rows), XV threads.
extern "C" __global__ void hy_gl_kout(const float* __restrict__ o, const float* __restrict__ yg, const float* __restrict__ nw, float eps,
                                      u16* __restrict__ p0, u16* __restrict__ p1, u16* __restrict__ o16)
{
    PDL_PRO();
    __shared__ float sh[32];
    const size_t at = ((size_t)blockIdx.y * XH + blockIdx.x) * XV + threadIdx.x;
    float v = o[at];
    v *= rsqrtf(block_sum(v * v, sh) / (float)XV + eps) * nw[threadIdx.x] * sigm(yg[at]);
    if (o16) o16[at] = f2h(v);
    else put2(p0, p1, at, v);
}
#endif
