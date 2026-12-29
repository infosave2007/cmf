// The Qwen3.5-family hybrid on CUDA (`gpu_cuda/hyb.rs`): GDN layers and gated
// full attention with Q/K norms, behind the token and batch graph contracts.
// Compiled by NVRTC per attention geometry: HPK query heads per KV head, HD
// head width (a multiple of 32), DPL = HD / 32 values per lane.
//
// The small path (a decode step, a verify window of up to 16 rows) reads the
// weights straight from their codec; every row of a window goes through the
// same arithmetic, in the same order, as a decode step of that row, so a
// verify and the plain decode it stands for agree to the bit.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;

#define DPL (HD / 32)
// rows of a call one gate block of `hy_gdn_front` takes
#define GR 4
#define INF __int_as_float(0x7f800000)
#define FULL 0xffffffffu

__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ u16 f2h_sat(float f) { return f2h(fminf(fmaxf(f, -65504.0f), 65504.0f)); }
__device__ __forceinline__ void stf(void* p, u64 i, float v, int half) {
    if (half) ((u16*)p)[i] = f2h_sat(v); else ((float*)p)[i] = v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
}
// 8 f16 of a 16-byte aligned row slice as f32
__device__ __forceinline__ void h8(const u16* p, float* o) {
    const uint4 w = *(const uint4*)p;
    const u32 a[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        o[2 * i] = h2f((u16)(a[i] & 0xFFFFu));
        o[2 * i + 1] = h2f((u16)(a[i] >> 16));
    }
}

// A lane's DPL halves of a mirror row as floats: eight a 16-byte load when
// DPL is a multiple of 8 (heads of 256 and 512), else two a 4-byte one (MLA's
// heads of 192: DPL 6).
__device__ __forceinline__ void hdpl(const u16* p, float* o) {
#if DPL % 8 == 0
#pragma unroll
    for (int t = 0; t < DPL; t += 8) h8(p + t, o + t);
#else
#pragma unroll
    for (int t = 0; t < DPL; t += 2) {
        const u32 w = *(const u32*)(p + t);
        o[t] = h2f((u16)(w & 0xFFFFu));
        o[t + 1] = h2f((u16)(w >> 16));
    }
#endif
}

// bf16 planes of the tensor-core small path (see its section below).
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
__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float((u32)h << 16); }
// fma.rn.bf16x2, half by half (sm_80 and later); Volta and Turing in f32 and rounded once to bf16, the same
// value wherever the f32 product is exact, as in every use here (small integers and the constants that shift them)
__device__ __forceinline__ u32 fma_bf16x2(u32 a, u32 b, u32 c) {
#if __CUDA_ARCH__ >= 800
    u32 d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    const float lo = fmaf(bf2f((u16)(a & 0xFFFFu)), bf2f((u16)(b & 0xFFFFu)), bf2f((u16)(c & 0xFFFFu)));
    const float hi = fmaf(bf2f((u16)(a >> 16)), bf2f((u16)(b >> 16)), bf2f((u16)(c >> 16)));
    return (u32)f2bf(lo) | ((u32)f2bf(hi) << 16);
#endif
}

// Planes an input row of the tensor-core path is split into: 2 bf16 parts
// carry ~17 significant bits a value (a dot product of 5120 lands within
// ~1e-5 of its f32 sum, the f32 sum's own order error ~4e-6); 3 carry an
// f32's 24.
#ifndef NPL
#define NPL 2
#endif

// v as NPL bf16 parts at index i of planes p0, p1 (, p2).
__device__ __forceinline__ void put3(u16* __restrict__ p0, u16* __restrict__ p1, u16* __restrict__ p2, size_t i,
                                     float v)
{
    const u16 a = f2bf(v);
    const float r1 = __fsub_rn(v, bf2f(a));
    const u16 b = f2bf(r1);
    p0[i] = a;
    p1[i] = b;
    if (NPL > 2) p2[i] = f2bf(__fsub_rn(r1, bf2f(b)));
}

// v as the two planes the next launch reads under its column field f: the
// bits `hy_field_planes` writes from `put3`'s, without a launch for it.
__device__ __forceinline__ void put_under(u16* __restrict__ p0, u16* __restrict__ p1, size_t i, float v, float f)
{
    const u16 a = f2bf(v), b = f2bf(__fsub_rn(v, bf2f(a)));
    const float w = __fmul_rn(__fadd_rn(__fadd_rn(0.0f, bf2f(a)), bf2f(b)), f);
    const u16 c = f2bf(w);
    p0[i] = c;
    p1[i] = f2bf(__fsub_rn(w, bf2f(c)));
}

// A region of the next launch's input rows: its column field (0: the rows
// as they are) and where it starts in a row (`HyFold` in hyb.rs).
struct HyFold {
    u64 cf;
    int at, pad;
};

// The RMS norm a launch's last block adds after it (`HyTail` in hyb.rs):
// the stream h [n] the launch completed, normed under w into the planes of
// the next launch, once per region of fe (none: one row as it is).
struct HyTail {
    u64 h, w, fe, q0, q1;
    u64 cnt;   // the launch's finished blocks, zero between launches
    int n, nfe;
    float eps;
    int gemma;
};

// Job record of the small-path matvec launches (`HyJob` in hyb.rs).
// The rows' rung codes (five bits) of a tile's group g, at CCB * (tile * gpr + g): a byte a row, or under CC5
// (hyb.rs `cc5`, a card that is short of room) ten bytes: rows r and r + 8 are a field of ten bits at bit 10 r, which
// two bytes always hold.
#ifdef CC5
#define CCB 10
#else
#define CCB 16
#endif
__device__ __forceinline__ void rungs(const u8* p, int gid, int& ca, int& cb)
{
#ifdef CC5
    const int at = (10 * gid) >> 3, sh = (10 * gid) & 7;
    const u32 v = ((u32)p[at] | ((u32)p[at + 1] << 8)) >> sh;
    ca = (int)(v & 31u), cb = (int)((v >> 5) & 31u);
#else
    ca = p[gid], cb = p[gid + 8];
#endif
}
__device__ __forceinline__ int rung(const u8* Cc, size_t tg, int r)
{
#ifdef CC5
    int a, b;
    rungs(Cc + tg * CCB, r & 7, a, b);
    return (r & 8) ? b : a;
#else
    return Cc[tg * 16 + r];
#endif
}
// a repack's lane writes its part of a group's codes; `code(i)`: row i's
template <typename F>
__device__ __forceinline__ void put_rungs(u8* Cc, size_t tg, int lane, F code)
{
#ifdef CC5
    if (lane < CCB) {
        // byte `lane`: bits 8 lane .. + 7, from one field or two
        const int f0 = 8 * lane / 10, f1 = (8 * lane + 7) / 10;
        u32 v = 0;
        for (int f = f0; f <= f1; f++) {
            const u32 e = code(f) | (code(f + 8) << 5);
            const int d = 8 * lane - 10 * f;
            v |= d >= 0 ? e >> d : e << -d;
        }
        Cc[tg * CCB + lane] = (u8)v;
    }
#else
    if (lane < 16) Cc[tg * 16 + lane] = (u8)code(lane);
#endif
}

struct HyJob {
    u64 w;     // weight body
    u64 aux0;  // q4tp: codes
    u64 aux1;  // q4tp: ladder
    u64 y;     // output, row j at y + j * ystride
    u64 res;   // 0, or the rows added to the product
    int rows;
    int kind;  // 6 = q4tp, 4 = f32; bits 16.. rows a warp owns (q4tp)
    int blk0;  // first block of this job in the launch
    int ystride;
    int xoff;  // elements into the input planes this job's rows start at (a MoE slot's own input)
    int nr;    // > 0: this job's input rows (fewer than the launch's), a grouped expert's
    float lim; // a gate/up pair's clamp (Ripple's SwiGLU limit), 0 = none
    int pad0;
    u64 ocf;   // 0, or the next launch's column field: a pair's products go out under it
};
// kind's bit 0x10000: the job's own columns in `pad0`, fewer than the launch's (an expert without its dead neurons)
#define JOB_COLS(jb, cols) (((jb).kind & 0x10000) ? (jb).pad0 : (cols))


// Ripple's value residual: lerp(e0, xn, blend) of every row into V's input
// planes, in the form the host's `vres_lerp` and wgpu's kernel take.
// Programmatic dependent launch (CMF_INKLING_PDL=1, sm_90+): a kernel launched with the attribute may start while
// its predecessor drains; it first waits for the predecessor to finish and flush, then lets its own successor launch.
// Without the attribute both are no-ops.
#ifndef PDL_PRO
#if __CUDA_ARCH__ >= 900
#define PDL_PRO() do { asm volatile("griddepcontrol.wait;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;"); } while (0)
#else
#define PDL_PRO() do { } while (0)
#endif
#endif

extern "C" __global__ void hy_vres(const float* __restrict__ xn, const float* __restrict__ e0, float blend, int n,
                                   int hidden, u16* __restrict__ p0, u16* __restrict__ p1, u16* __restrict__ p2,
                                   int pstride)
{
    PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * hidden) return;
    const int j = (int)(i / hidden), c = (int)(i % hidden);
    const float e = e0[i], x = xn[i];
    const float v = blend < 0.5f ? __fadd_rn(e, __fmul_rn(blend, __fsub_rn(x, e))) : __fsub_rn(x, __fmul_rn(__fsub_rn(x, e), __fsub_rn(1.0f, blend)));
    put3(p0, p1, p2, (size_t)j * pstride + c, v);
}

// The prompt path's value residual: lerp(e0, x, blend) of every row as the
// f16 rows V's GEMM reads.
extern "C" __global__ void hy_vres_half(const float* __restrict__ x, const float* __restrict__ e0, float blend, u64 total,
                                        u16* __restrict__ out)
{
    PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float e = e0[i], v = x[i];
    out[i] = f2h_sat(blend < 0.5f ? __fadd_rn(e, __fmul_rn(blend, __fsub_rn(v, e))) : __fsub_rn(v, __fmul_rn(__fsub_rn(v, e), __fsub_rn(1.0f, blend))));
}

// RMS norm of every row of x [B][n] into f32 or f16 (a block of 256 threads
// a row): the very arithmetic `mv_multi` folds into its staging.
extern "C" __global__ void hy_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                                      void* __restrict__ out, int n, float eps, int gemma, int half,
                                      u16* __restrict__ p0, u16* __restrict__ p1, u16* __restrict__ p2, int pstride)
{
    PDL_PRO();
    __shared__ float red[32];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const float* xr = x + (size_t)blockIdx.x * n;
    float s = 0.0f;
    for (int i = tid; i < n; i += T) {
        const float v = xr[i];
        s = fmaf(v, v, s);
    }
    for (int k = 16; k > 0; k >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, k));
    if (lane == 0) red[warp] = s;
    __syncthreads();
    // the f64 tail once, by one thread (f64 runs at a small fraction of f32)
    __shared__ float inv_s;
    if (tid == 0) {
        double tot = 0.0;
        for (int k = 0; k < NW; k++) tot += (double)red[k];
        inv_s = 1.0f / (float)sqrt(tot / (double)n + (double)eps);
    }
    __syncthreads();
    const float inv = inv_s;
    for (int i = tid; i < n; i += T) {
        const float v = __fmul_rn(__fmul_rn(xr[i], inv), gemma ? 1.0f + w[i] : w[i]);
        if (out) stf(out, (size_t)blockIdx.x * n + i, v, half);
        if (p0) put3(p0, p1, p2, (size_t)blockIdx.x * pstride + i, v);
    }
}

// f32 -> f16 over n values (saturating).
extern "C" __global__ void hy_to_half(const float* __restrict__ x, u16* __restrict__ xh, u64 n)
{
    PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) xh[i] = f2h_sat(x[i]);
}

// ------------------------------------------------------------------- GDN
//
// Rows are [token][...]. qkv [n][c_dim] the raw projections, cq the conv
// output, ab [n][2 nv] (a then b), gb the gates, o [n][nv dv].

// The ring after the first `n` rows of the call: the last kk-1 raw rows of
// [ring, qkv]. In place, a thread a channel walking the slots oldest first
// (a slot is read before any later slot is written).
extern "C" __global__ void hy_gdn_ring(float* __restrict__ ring, const float* __restrict__ qkv, int qstride, int n,
                                       int c_dim, int kk)
{
    PDL_PRO();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= c_dim || n <= 0) return;
    for (int j = 0; j < kk - 1; j++) {
        const int src = n - (kk - 1) + j;
        const float v = src >= 0 ? qkv[(u64)src * qstride + c] : ring[(u64)(kk - 1 + src) * c_dim + c];
        ring[(u64)j * c_dim + c] = v;
    }
}

__device__ __forceinline__ float wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(FULL, v, o));
    return v;
}

// The delta-rule scan, in place on S [nv][dk][dv] (dk = 128). A warp owns a
// column (value head h, value dim dj), a lane 4 of its cells. Per token:
// kv = S . k, delta = (v - g kv) beta, S = g S + k delta, o = q . S.
extern "C" __global__ void hy_gdn_scan(const float* __restrict__ cq, const float* __restrict__ gb, float* S,
                                       float* __restrict__ o, int n, int c_dim, int nv, int nk, int dk, int dv,
                                       float* __restrict__ ring, const float* __restrict__ qkv, int qstride, int kk)
{
    PDL_PRO();
    // blocks past the state's columns move the conv ring (the front kernel
    // that read it has finished): its last kk-1 rows of [ring, qkv rows]
    const int sblocks = (nv * dv + (blockDim.x >> 5) - 1) / (blockDim.x >> 5);
    if ((int)blockIdx.x >= sblocks) {
        const int c = ((int)blockIdx.x - sblocks) * blockDim.x + threadIdx.x;
        if (!ring || c >= c_dim || n <= 0) return;
        float nr[8];
        for (int j = 0; j < kk - 1 && j < 8; j++) {
            const int src = n - (kk - 1) + j;
            nr[j] = src >= 0 ? qkv[(u64)src * qstride + c] : ring[(u64)(kk - 1 + src) * c_dim + c];
        }
        for (int j = 0; j < kk - 1 && j < 8; j++) ring[(u64)j * c_dim + c] = nr[j];
        return;
    }
    const int col = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (col >= nv * dv) return;
    const int lane = threadIdx.x & 31;
    const int h = col / dv, dj = col - h * dv;
    const int ko = h / (nv / nk);
    const int kd = nk * dk;
    const u64 qo = (u64)ko * dk + lane * 4, kofs = (u64)kd + qo, vo = (u64)2 * kd + (u64)h * dv + dj;
    float* sp = S + ((u64)h * dk + lane * 4) * dv + dj;
    float s0 = sp[0], s1 = sp[dv], s2 = sp[2 * dv], s3 = sp[3 * dv];
    for (int t = 0; t < n; t++) {
        const float* row = cq + (u64)t * c_dim;
        const float4 kf = *(const float4*)(row + kofs);
        const float4 qf = *(const float4*)(row + qo);
        const float g = gb[(u64)t * 2 * nv + h], beta = gb[(u64)t * 2 * nv + nv + h];
        const float kv = wsum(fmaf(s3, kf.w, fmaf(s2, kf.z, fmaf(s1, kf.y, __fmul_rn(s0, kf.x)))));
        const float delta = __fmul_rn(__fsub_rn(row[vo], __fmul_rn(g, kv)), beta);
        s0 = fmaf(kf.x, delta, __fmul_rn(g, s0));
        s1 = fmaf(kf.y, delta, __fmul_rn(g, s1));
        s2 = fmaf(kf.z, delta, __fmul_rn(g, s2));
        s3 = fmaf(kf.w, delta, __fmul_rn(g, s3));
        const float ov = wsum(fmaf(qf.w, s3, fmaf(qf.z, s2, fmaf(qf.y, s1, __fmul_rn(qf.x, s0)))));
        if (lane == 0 && o) o[(u64)t * nv * dv + (u64)h * dv + dj] = ov;
    }
    sp[0] = s0;
    sp[dv] = s1;
    sp[2 * dv] = s2;
    sp[3 * dv] = s3;
}

// The delta-rule step with a lane a state COLUMN (value head h, value dim
// j) for dk = 128: a block of 4 warps a (head, 32 columns), warp w the key
// rows [32 w, 32 w + 32), so a warp reads 32 consecutive floats of a key
// row. kv and o are summed in a fixed order (two halves in the warp, then
// the four warps), the same in the scan and in the restore: a restored state
// is the bits the plain decode would hold. Rows `n` from `Sin` into `Sout`
// (the same buffer for a scan; n <= 16); `ssave` (if given) gets the state before
// the rows, `o` (if given) the outputs.
__device__ __forceinline__ void gdn_scan4_body(const float* __restrict__ cq, const float* __restrict__ gb,
                                               const float* Sin, float* Sout, float* __restrict__ o, int n,
                                               int c_dim, int nv, int nk, int dv, float* __restrict__ ssave)
{
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int wpr = dv >> 5;
    const int h = blockIdx.x / wpr, j = (blockIdx.x - h * wpr) * 32 + lane;
    const int ko = h / (nv / nk), kd = nk * 128;
    const size_t base = ((size_t)h * 128 + w * 32) * dv + j;
    float s[32];
#pragma unroll
    for (int i = 0; i < 32; i++) s[i] = Sin[base + (size_t)i * dv];
    if (ssave) {
#pragma unroll
        for (int i = 0; i < 32; i++) ssave[base + (size_t)i * dv] = s[i];
    }
    // every row's k and q heads, gates and this column's v first (n <= 16):
    // the row loop then reads only shared memory and registers
    __shared__ float ks[16][128], qs[16][128];
    __shared__ float gbs[16][2];
    __shared__ float part[2][4][32];
    const int nn = min(n, 16);
    for (int t = w; t < nn; t += 4) {
        const float* row = cq + (size_t)t * c_dim;
        *(float4*)(&ks[t][lane * 4]) = *(const float4*)(row + kd + (size_t)ko * 128 + lane * 4);
        *(float4*)(&qs[t][lane * 4]) = *(const float4*)(row + (size_t)ko * 128 + lane * 4);
        if (lane == 0) {
            gbs[t][0] = gb[(size_t)t * 2 * nv + h];
            gbs[t][1] = gb[(size_t)t * 2 * nv + nv + h];
        }
    }
    float vv[16];
#pragma unroll
    for (int t = 0; t < 16; t++) vv[t] = t < nn ? cq[(size_t)t * c_dim + 2 * kd + (size_t)h * dv + j] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 16; t++) {
        if (t >= nn) break;
        const float g = gbs[t][0], beta = gbs[t][1];
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
            a0 = fmaf(s[i], ks[t][w * 32 + i], a0);
            a1 = fmaf(s[i + 1], ks[t][w * 32 + i + 1], a1);
        }
        part[0][w][lane] = __fadd_rn(a0, a1);
        __syncthreads();
        const float kv = __fadd_rn(__fadd_rn(__fadd_rn(part[0][0][lane], part[0][1][lane]), part[0][2][lane]), part[0][3][lane]);
        const float delta = __fmul_rn(__fsub_rn(vv[t], __fmul_rn(g, kv)), beta);
        float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
            s[i] = fmaf(ks[t][w * 32 + i], delta, __fmul_rn(g, s[i]));
            s[i + 1] = fmaf(ks[t][w * 32 + i + 1], delta, __fmul_rn(g, s[i + 1]));
            b0 = fmaf(qs[t][w * 32 + i], s[i], b0);
            b1 = fmaf(qs[t][w * 32 + i + 1], s[i + 1], b1);
        }
        part[1][w][lane] = __fadd_rn(b0, b1);
        // part[0] was read before this barrier, so the next row may write it
        // after; part[1] is read by warp 0 before it reaches the next one
        __syncthreads();
        if (w == 0 && o)
            o[(size_t)t * nv * dv + (size_t)h * dv + j] =
                __fadd_rn(__fadd_rn(__fadd_rn(part[1][0][lane], part[1][1][lane]), part[1][2][lane]), part[1][3][lane]);
    }
#pragma unroll
    for (int i = 0; i < 32; i++) Sout[base + (size_t)i * dv] = s[i];
}

// The small path's scan for dk = 128 (`gdn_scan4_body`), 128 threads a
// block; blocks past the state's move the conv ring as `hy_gdn_scan`'s do.
extern "C" __global__ void __launch_bounds__(128) hy_gdn_scan4(const float* __restrict__ cq, const float* __restrict__ gb,
                                                              float* S, float* __restrict__ o, int n, int c_dim, int nv,
                                                              int nk, int dv, float* __restrict__ ring,
                                                              const float* __restrict__ qkv, int qstride, int kk,
                                                              float* __restrict__ ssave)
{
    PDL_PRO();
    const int sblocks = nv * (dv >> 5);
    if ((int)blockIdx.x >= sblocks) {
        const int c = ((int)blockIdx.x - sblocks) * blockDim.x + threadIdx.x;
        if (!ring || c >= c_dim || n <= 0) return;
        float nr[8];
        for (int j = 0; j < kk - 1 && j < 8; j++) {
            const int src = n - (kk - 1) + j;
            nr[j] = src >= 0 ? qkv[(u64)src * qstride + c] : ring[(u64)(kk - 1 + src) * c_dim + c];
        }
        for (int j = 0; j < kk - 1 && j < 8; j++) ring[(u64)j * c_dim + c] = nr[j];
        return;
    }
    gdn_scan4_body(cq, gb, S, S, o, n, c_dim, nv, nk, dv, ssave);
}

// ------------------------------------------------------------- attention
//
// qraw [B][nh][2 HD] (each head's query, then its gate) or [B][nh][HD]
// (`gated` = 0); k, v [B][nkv][HD]. The query and key heads are RMS-normed
// (when a weight is given), the first `half` x 2 dims rotated (NeoX halves),
// the queries written GROUP-major qg [kv head][B][head of the group][HD], the
// gates [B][nh][HD], the keys and values into mirror rows slot0 + b. A block
// a (head, row): blockIdx.x < nh a query head, else a key head.
extern "C" __global__ void hy_qk(const float* __restrict__ qraw, int qstride, const float* __restrict__ k,
                                 const float* __restrict__ v, int kvstride, const float* __restrict__ qn,
                                 const float* __restrict__ kn, float* __restrict__ qg, float* __restrict__ gate,
                                 u16* __restrict__ Km, u16* __restrict__ Vm, const float* __restrict__ tab,
                                 int nh, int nkv, int half, float eps, int gemma, int gated, int slot0_, int B,
                                 const int* __restrict__ ci, u16* __restrict__ qgh, const float* __restrict__ bq,
                                 const float* __restrict__ bk, const float* __restrict__ bv)
{
    PDL_PRO();
    // gemma bit 1: the head's RMS norm after the rotation (HunYuan), its
    // weight then applied to the rotated dims
    const bool late = (gemma & 2) != 0;
    // bit 2: Gemma-4's scale-less V norm (`vnorm_head`): every V head
    // RMS-normalized before the mirror keeps it
    const bool vnorm = (gemma & 4) != 0;
    gemma &= 1;
    // the mirror row of the call's first row: from the call record when
    // given (a replayed graph), else the argument
    const int slot0 = ci ? ci[1] : slot0_;
    __shared__ float xs[HD];
    __shared__ float red[32];
    const int u = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int NW = blockDim.x >> 5;
    const bool isq = u < nh;
    const float* src;
    const float* nw;
    const float* bias;
    if (isq) {
        src = qraw + (size_t)b * qstride + (size_t)u * HD * (gated ? 2 : 1);
        nw = qn;
        bias = bq ? bq + (size_t)u * HD : 0;
    } else {
        src = k + (size_t)b * kvstride + (size_t)(u - nh) * HD;
        nw = kn;
        bias = bk ? bk + (size_t)(u - nh) * HD : 0;
    }
    float s = 0.0f;
    for (int i = tid; i < HD; i += blockDim.x) {
        const float x = bias ? __fadd_rn(src[i], bias[i]) : src[i];
        xs[i] = x;
        s = fmaf(x, x, s);
    }
    float inv = 1.0f;
    if (nw) {
        for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, o));
        if (lane == 0) red[warp] = s;
        __syncthreads();
        double tot = 0.0;
        for (int w = 0; w < NW; w++) tot += (double)red[w];
        inv = 1.0f / (float)sqrt(tot / (double)HD + (double)eps);
    }
    __syncthreads();
    if (nw)
        for (int i = tid; i < HD; i += blockDim.x)
            xs[i] = late ? __fmul_rn(xs[i], inv) : __fmul_rn(__fmul_rn(xs[i], inv), gemma ? 1.0f + nw[i] : nw[i]);
    __syncthreads();
    float vinv = 1.0f;
    if (!isq && vnorm) {
        const int g = u - nh;
        float s2 = 0.0f;
        for (int i = tid; i < HD; i += blockDim.x) {
            float vv = v[(size_t)b * kvstride + (size_t)g * HD + i];
            if (bv) vv = __fadd_rn(vv, bv[(size_t)g * HD + i]);
            s2 = fmaf(vv, vv, s2);
        }
        for (int o = 16; o > 0; o >>= 1) s2 = __fadd_rn(s2, __shfl_xor_sync(FULL, s2, o));
        if (lane == 0) red[warp] = s2;
        __syncthreads();
        double tot = 0.0;
        for (int w = 0; w < NW; w++) tot += (double)red[w];
        vinv = (float)(1.0 / sqrt(tot / (double)HD + (double)eps));
        __syncthreads();
    }
    const float* t = tab + (size_t)b * half * 2;
    for (int d = tid; d < HD; d += blockDim.x) {
        float val;
        if (d < half) {
            const float sn = t[2 * d], c = t[2 * d + 1];
            val = __fsub_rn(__fmul_rn(xs[d], c), __fmul_rn(xs[d + half], sn));
        } else if (d < 2 * half) {
            const int i = d - half;
            const float sn = t[2 * i], c = t[2 * i + 1];
            val = __fadd_rn(__fmul_rn(xs[i], sn), __fmul_rn(xs[d], c));
        } else {
            val = xs[d];
        }
        if (late && nw) val = __fmul_rn(val, gemma ? 1.0f + nw[d] : nw[d]);
        if (isq) {
            const int g = u / HPK, j = u - g * HPK;
            const size_t qi = (((size_t)g * B + b) * HPK + j) * HD + d;
            qg[qi] = val;
            if (qgh) qgh[qi] = f2h_sat(val);
            if (gated) gate[((size_t)b * nh + u) * HD + d] = src[HD + d];
        } else {
            // the mirrors keep f16 rows (half the bytes a decode step reads)
            const int g = u - nh;
            Km[((size_t)(slot0 + b) * nkv + g) * HD + d] = f2h_sat(val);
            const float vv = v[(size_t)b * kvstride + (size_t)g * HD + d];
            const float vb = bv ? __fadd_rn(vv, bv[(size_t)g * HD + d]) : vv;
            Vm[((size_t)(slot0 + b) * nkv + g) * HD + d] = f2h_sat(vnorm ? __fmul_rn(vb, vinv) : vb);
        }
    }
}

// A block of a routed row's bit set (Maxwell's block route, `hy_route_sel`).
__device__ __forceinline__ bool routed(const u32* bm, int blk) { return (bm[blk >> 5] >> (blk & 31)) & 1u; }

// A verify window that is a tree of drafts: word 6 of an exact mirror's record is the distance in ints from the record
// to the rows' ancestor sets [16] (bit i: the call's row i) and their depths [16]; 0 a chain, where row b follows b - 1.
__device__ __forceinline__ const int* tree_of(const int* ci) { return ci && ci[5] == 0 && ci[6] > 0 ? ci + ci[6] : 0; }
// How many positions row b of a call after n0 keys sees, its own with them.
__device__ __forceinline__ int reach(const int* ci, int n0, int b)
{
    const int* t = tree_of(ci);
    return n0 + (t ? t[16 + b] : b) + 1;
}

// The first key block of a row with a key inside its sliding window (an exact
// mirror's record carries the window in word 7): the blocks before it weigh
// nothing, and the decode attention leaves them out.
__device__ __forceinline__ int first_blk(const int* ci, int n, int rb)
{
    const int win = ci && ci[5] == 0 ? ci[7] : 0;
    return win > 0 ? max(0, n - win) / rb : 0;
}

// A KV head's HPK query heads side by side, where HPK is a power of two: every lane sums its own columns of all of them, then
// at each level of the tree it keeps half of the heads and hands the other half over, so a warp ends with head
// `lane >> HEAD_LS` in each lane after 16 exchanges for 16 heads, not 80. The tree is that of the plain reduction
// (lanes 16 apart first), so the sums are the same to the bit.
#if HPK == 1 || HPK == 2 || HPK == 4 || HPK == 8 || HPK == 16
#define HEADS_TREE 1
#define HEAD_LS (HPK == 16 ? 1 : HPK == 8 ? 2 : HPK == 4 ? 3 : HPK == 2 ? 4 : 5)
template <bool MAX>
__device__ __forceinline__ float heads_tree(float (&a)[HPK], int lane)
{
    int o = 16;
#pragma unroll
    for (int h = HPK >> 1; h > 0; h >>= 1) {
        const bool hi = lane & o;
#pragma unroll
        for (int j = 0; j < h; j++) {
            const float mine = hi ? a[j + h] : a[j], theirs = __shfl_xor_sync(FULL, hi ? a[j] : a[j + h], o);
            a[j] = MAX ? fmaxf(mine, theirs) : __fadd_rn(mine, theirs);
        }
        o >>= 1;
    }
#pragma unroll
    for (int i = 0; i < HEAD_LS; i++) {
        const float t = __shfl_xor_sync(FULL, a[0], o);
        a[0] = MAX ? fmaxf(a[0], t) : __fadd_rn(a[0], t);
        o >>= 1;
    }
    return a[0];
}
#endif

// Decode attention of B rows at once, row b seeing the mirror's rows
// [r0, r0 + n0 + b + 1) (the rows before the call, the call's rows up to its
// own). S [B][nh][ncap], Mx [B][nh][nbcap], P [B][nbcap][nh][HD],
// E [B][nbcap][nh]; a block `rb` key rows of one KV group of one row.
// The call record ci (when given) carries n0, the mirror row of the first
// row, rb, ncap and nbcap; the grid covers the largest key count a record
// may give, blocks past this call's keys leave at once.
// BM (when given): the rows' routed blocks [B][nkv][mw], a block 1 << bshift
// keys; a key outside them takes no weight.
extern "C" __global__ void hy_scores(const float* __restrict__ qg, const u16* __restrict__ Km,
                                     float* __restrict__ S, float* __restrict__ Mx, int n0, int r0, int nkv,
                                     float scale, int rb, int ncap, int nbcap, int B, const int* __restrict__ ci,
                                     const u32* __restrict__ BM, int bshift, int mw)
{
    PDL_PRO();
    __shared__ float sm[32][HPK];
    // an exact mirror's record carries a sliding window in word 7 (word 5 is
    // the far-field flag of the other records)
    int win = 0;
    if (ci) {
        n0 = ci[0];
        rb = ci[2];
        ncap = ci[3];
        nbcap = ci[4];
        if (ci[5] == 0) win = ci[7];
    }
    const int g = blockIdx.y, blk = blockIdx.x, b = blockIdx.z, nh = nkv * HPK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const int n = n0 + b + 1;
    if (blk * rb >= n) return;
    // keys left of the window take no weight, and a block of none but them
    // leaves at once: no reader of S or Mx looks at it (`first_blk`)
    const int lo = win > 0 ? max(0, reach(ci, n0, b) - win) : 0;
    if ((blk + 1) * rb <= lo) return;
    const int* tr = tree_of(ci);
    const u32 anc = tr ? (u32)tr[b] : 0xFFFFFFFFu;
    float qv[HPK][DPL];
#pragma unroll
    for (int j = 0; j < HPK; j++)
#pragma unroll
        for (int t = 0; t < DPL; t++) qv[j][t] = qg[(((size_t)g * B + b) * HPK + j) * HD + lane * DPL + t];
#ifndef HEADS_TREE
    float mx[HPK];
#pragma unroll
    for (int j = 0; j < HPK; j++) mx[j] = -INF;
#endif
    const int row0 = blk * rb, row1 = min(row0 + rb, n);
    float* Sb = S + (size_t)b * nh * ncap;
    const u32* bm = BM ? BM + ((size_t)b * nkv + g) * mw : 0;
#ifdef HEADS_TREE
    // two rows of keys in flight; a lane holds the score of its own head
    const int hl = lane >> HEAD_LS;
    const bool own = (lane & ((1 << HEAD_LS) - 1)) == 0;
    float* Sh = Sb + (size_t)(g * HPK + hl) * ncap;
    float top = -INF;
    for (int r1 = row0 + warp; r1 < row1; r1 += 2 * NW) {
        float kv[2][DPL];
        bool on[2];
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int r = r1 + u * NW;
            on[u] = r < row1 && !(r < lo || (r >= n0 && !((anc >> (r - n0)) & 1u)) || (bm && !routed(bm, r >> bshift)));
            if (on[u]) hdpl(Km + ((size_t)(r0 + r) * nkv + g) * HD + lane * DPL, kv[u]);
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int r = r1 + u * NW;
            if (r >= row1) break;
            float a = -INF;
            if (on[u]) {
                float as[HPK];
#pragma unroll
                for (int j = 0; j < HPK; j++) {
                    as[j] = 0.0f;
#pragma unroll
                    for (int t = 0; t < DPL; t++) as[j] = fmaf(qv[j][t], kv[u][t], as[j]);
                }
                a = __fmul_rn(heads_tree<false>(as, lane), scale);
                top = fmaxf(top, a);
            }
            if (own) Sh[r] = a;
        }
    }
    if (own) sm[warp][hl] = top;
#else
    for (int r = row0 + warp; r < row1; r += NW) {
        if (r < lo || (r >= n0 && !((anc >> (r - n0)) & 1u)) || (bm && !routed(bm, r >> bshift))) {
            if (lane == 0)
                for (int j = 0; j < HPK; j++) Sb[(size_t)(g * HPK + j) * ncap + r] = -INF;
            continue;
        }
        const u16* kr = Km + ((size_t)(r0 + r) * nkv + g) * HD + lane * DPL;
        float kv[DPL];
        hdpl(kr, kv);
#pragma unroll
        for (int j = 0; j < HPK; j++) {
            float a = 0.0f;
#pragma unroll
            for (int t = 0; t < DPL; t++) a = fmaf(qv[j][t], kv[t], a);
            for (int o = 16; o > 0; o >>= 1) a = __fadd_rn(a, __shfl_xor_sync(FULL, a, o));
            a = __fmul_rn(a, scale);
            if (lane == 0) Sb[(size_t)(g * HPK + j) * ncap + r] = a;
            mx[j] = fmaxf(mx[j], a);
        }
    }
    if (lane == 0)
        for (int j = 0; j < HPK; j++) sm[warp][j] = mx[j];
#endif
    __syncthreads();
    if (tid < HPK) {
        float m = -INF;
        for (int w = 0; w < NW; w++) m = fmaxf(m, sm[w][tid]);
        Mx[((size_t)b * nh + g * HPK + tid) * nbcap + blk] = m;
    }
}

// FIN: the last block of a (row, KV group) to finish adds `hy_finish`'s sums
// for the group's heads, counted in cnt [B][nkv] (zero between launches).
template <bool FIN>
__device__ __forceinline__ void values_body(const float* __restrict__ S, const float* __restrict__ Mx,
                                            const u16* __restrict__ Vm, float* P, float* E,
                                            int n0, int r0, int nkv, int rb, int ncap, int nbcap, int B,
                                            const int* __restrict__ ci, const float* __restrict__ sink,
                                            const u32* __restrict__ BM, int bshift, int mw, int* cnt,
                                            const float* __restrict__ gate, u16* __restrict__ p0,
                                            u16* __restrict__ p1, u16* __restrict__ p2, int pstride,
                                            const float* __restrict__ ocf)
{
    // the warps' sums of `SPJ` heads at a time: two barriers for them all
    enum { SPJ = HPK < 4 ? HPK : 4 };
    __shared__ float sp[8][SPJ][HD];
    // `extra`: a far field's block after the near ones (ci[5])
    int extra = 0;
    if (ci) {
        n0 = ci[0];
        rb = ci[2];
        ncap = ci[3];
        nbcap = ci[4];
        extra = ci[5];
    }
    __shared__ float se[8][HPK];
    const int g = blockIdx.y, blk = blockIdx.x, b = blockIdx.z, nh = nkv * HPK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const int n = n0 + b + 1;
    const int nblk = (n + rb - 1) / rb, q0 = first_blk(ci, reach(ci, n0, b), rb);
    if (blk >= nblk || blk < q0) return;
    const float* Sb = S + (size_t)b * nh * ncap;
    float acc[HPK][DPL];
#pragma unroll
    for (int j = 0; j < HPK; j++)
#pragma unroll
        for (int t = 0; t < DPL; t++) acc[j][t] = 0.0f;
    const int row0 = blk * rb, row1 = min(row0 + rb, n);
    const u32* bm = BM ? BM + ((size_t)b * nkv + g) * mw : 0;
#ifdef HEADS_TREE
    // a lane weighs the rows for its own head (`heads_tree`) and hands the weight to the others: one load of the scores a row,
    // two rows in flight, where a lane that read every head's waited for the memory 16 times a row
    const int hl = lane >> HEAD_LS;
    const bool own = (lane & ((1 << HEAD_LS) - 1)) == 0;
    const float* Sh = Sb + (size_t)(g * HPK + hl) * ncap;
    float ms[HPK];
#pragma unroll
    for (int j = 0; j < HPK; j++) ms[j] = -INF;
    for (int q = q0 + lane; q < nblk + extra; q += 32)
#pragma unroll
        for (int j = 0; j < HPK; j++) ms[j] = fmaxf(ms[j], Mx[((size_t)b * nh + g * HPK + j) * nbcap + q]);
    float mh = heads_tree<true>(ms, lane), eh = 0.0f;
    // a learned sink logit joins the max (and, the first block, the weights) with no value
    if (sink) mh = fmaxf(mh, sink[g * HPK + hl]);
    for (int r1 = row0 + warp; r1 < row1; r1 += 2 * NW) {
        float vv[2][DPL], sc[2];
        bool on[2];
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int r = r1 + u * NW;
            // a key outside the row's routed blocks: its score is -inf, no weight
            on[u] = r < row1 && !(bm && !routed(bm, r >> bshift));
            if (on[u]) {
                sc[u] = Sh[r];
                hdpl(Vm + ((size_t)(r0 + r) * nkv + g) * HD + lane * DPL, vv[u]);
            }
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            if (!on[u]) continue;
            const float e = expf(__fsub_rn(sc[u], mh));
            eh = __fadd_rn(eh, e);
#pragma unroll
            for (int j = 0; j < HPK; j++) {
                const float ej = __shfl_sync(FULL, e, j << HEAD_LS);
#pragma unroll
                for (int t = 0; t < DPL; t++) acc[j][t] = fmaf(ej, vv[u][t], acc[j][t]);
            }
        }
    }
    float mx[HPK], es[HPK];
#pragma unroll
    for (int j = 0; j < HPK; j++) {
        mx[j] = __shfl_sync(FULL, mh, j << HEAD_LS);
        es[j] = __shfl_sync(FULL, eh, j << HEAD_LS);
    }
#else
    float mx[HPK];
#pragma unroll
    for (int j = 0; j < HPK; j++) {
        float m = -INF;
        for (int q = q0 + lane; q < nblk + extra; q += 32) m = fmaxf(m, Mx[((size_t)b * nh + g * HPK + j) * nbcap + q]);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
        // a learned sink logit joins the max (and, the first block, the weights) with no value
        if (sink) m = fmaxf(m, sink[g * HPK + j]);
        mx[j] = m;
    }
    float es[HPK];
#pragma unroll
    for (int j = 0; j < HPK; j++) es[j] = 0.0f;
    for (int r = row0 + warp; r < row1; r += NW) {
        // a key outside the row's routed blocks: its score is -inf, no weight
        if (bm && !routed(bm, r >> bshift)) continue;
        const u16* vr = Vm + ((size_t)(r0 + r) * nkv + g) * HD + lane * DPL;
        float vv[DPL];
        hdpl(vr, vv);
#pragma unroll
        for (int j = 0; j < HPK; j++) {
            const float e = expf(__fsub_rn(Sb[(size_t)(g * HPK + j) * ncap + r], mx[j]));
            es[j] = __fadd_rn(es[j], e);
#pragma unroll
            for (int t = 0; t < DPL; t++) acc[j][t] = fmaf(e, vv[t], acc[j][t]);
        }
    }
#endif
    float* Pb = P + (size_t)b * nbcap * nh * HD;
    float* Eb = E + (size_t)b * nbcap * nh;
    if (lane == 0)
        for (int j = 0; j < HPK; j++) se[warp][j] = es[j];
#pragma unroll
    for (int j0 = 0; j0 < HPK; j0 += SPJ) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < SPJ; j++)
            if (j0 + j < HPK)
#pragma unroll
                for (int t = 0; t < DPL; t++) sp[warp][j][lane * DPL + t] = acc[j0 + j][t];
        __syncthreads();
        for (int o = tid; o < min((int)SPJ, HPK - j0) * HD; o += blockDim.x) {
            const int j = o / HD, d = o % HD;
            float s = 0.0f;
            if (NW == 8) {
#pragma unroll
                for (int w = 0; w < 8; w++) s = __fadd_rn(s, sp[w][j][d]);
            } else {
                for (int w = 0; w < NW; w++) s = __fadd_rn(s, sp[w][j][d]);
            }
            Pb[((size_t)blk * nh + g * HPK + j0 + j) * HD + d] = s;
        }
    }
    if (tid < HPK) {
        float s = 0.0f;
        for (int w = 0; w < NW; w++) s = __fadd_rn(s, se[w][tid]);
        // the first block the row reads takes the sink: under a sliding window
        // that is `q0`, block 0 has left by then
        if (sink && blk == q0) {
            float mj = mx[0];
#pragma unroll
            for (int j = 1; j < HPK; j++)
                if (j == tid) mj = mx[j];
            s = __fadd_rn(s, expf(__fsub_rn(sink[g * HPK + tid], mj)));
        }
        Eb[(size_t)blk * nh + g * HPK + tid] = s;
    }
    if (FIN) {
        __shared__ int last;
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            int* c = cnt + b * nkv + g;
            last = atomicAdd(c, 1) == nblk - q0 - 1;
            if (last) atomicExch(c, 0);
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        for (int o = tid; o < HPK * HD; o += blockDim.x) {
            const int h = g * HPK + o / HD, d = o % HD;
            float tot = 0.0f, s = 0.0f;
            for (int q = q0; q < nblk; q++) tot = __fadd_rn(tot, Eb[(size_t)q * nh + h]);
            for (int q = q0; q < nblk; q++) s = __fadd_rn(s, Pb[((size_t)q * nh + h) * HD + d]);
            float a = tot > 0.0f ? __fdiv_rn(s, tot) : s;
            if (gate) a = __fmul_rn(a, sigm(gate[((size_t)b * nh + h) * HD + d]));
            const size_t at = (size_t)b * pstride + (size_t)h * HD + d;
            if (ocf) put_under(p0, p1, at, a, ocf[h * HD + d]);
            else put3(p0, p1, p2, at, a);
        }
    }
}

extern "C" __global__ void hy_values(const float* __restrict__ S, const float* __restrict__ Mx,
                                     const u16* __restrict__ Vm, float* __restrict__ P, float* __restrict__ E,
                                     int n0, int r0, int nkv, int rb, int ncap, int nbcap, int B,
                                     const int* __restrict__ ci, const float* __restrict__ sink,
                                     const u32* __restrict__ BM, int bshift, int mw)
{
    PDL_PRO();
    values_body<false>(S, Mx, Vm, P, E, n0, r0, nkv, rb, ncap, nbcap, B, ci, sink, BM, bshift, mw, 0, 0, 0, 0, 0, 0, 0);
}

// `hy_values` and `hy_finish` in one launch (no far field's blocks).
extern "C" __global__ void hy_values_fin(const float* __restrict__ S, const float* __restrict__ Mx,
                                         const u16* __restrict__ Vm, float* P, float* E, int n0, int r0, int nkv,
                                         int rb, int ncap, int nbcap, int B, const int* __restrict__ ci,
                                         const float* __restrict__ sink, const u32* __restrict__ BM, int bshift,
                                         int mw, int* cnt, const float* __restrict__ gate, u16* __restrict__ p0,
                                         u16* __restrict__ p1, u16* __restrict__ p2, int pstride,
                                         const float* __restrict__ ocf)
{
    PDL_PRO();
    values_body<true>(S, Mx, Vm, P, E, n0, r0, nkv, rb, ncap, nbcap, B, ci, sink, BM, bshift, mw, cnt, gate, p0, p1, p2, pstride, ocf);
}

// ao [B][nh][HD] = sum of the blocks' partials / sum of their weights, times
// sigmoid(gate) where the layer is gated. A block a (head, row).
extern "C" __global__ void hy_finish(const float* __restrict__ P, const float* __restrict__ E,
                                     const float* __restrict__ gate, u16* __restrict__ p0, u16* __restrict__ p1,
                                     u16* __restrict__ p2, int pstride, int n0, int rb, int nh, int nbcap,
                                     const int* __restrict__ ci, const float* __restrict__ ocf)
{
    PDL_PRO();
    int extra = 0;
    if (ci) {
        n0 = ci[0];
        rb = ci[2];
        nbcap = ci[4];
        extra = ci[5];
    }
    const int h = blockIdx.x, b = blockIdx.y;
    const int n = n0 + b + 1;
    const int nblk = (n + rb - 1) / rb + extra, q0 = first_blk(ci, reach(ci, n0, b), rb);
    const float* Pb = P + (size_t)b * nbcap * nh * HD;
    const float* Eb = E + (size_t)b * nbcap * nh;
    float tot = 0.0f;
    for (int q = q0; q < nblk; q++) tot = __fadd_rn(tot, Eb[(size_t)q * nh + h]);
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float s = 0.0f;
        for (int q = q0; q < nblk; q++) s = __fadd_rn(s, Pb[((size_t)q * nh + h) * HD + d]);
        float a = tot > 0.0f ? __fdiv_rn(s, tot) : s;
        if (gate) a = __fmul_rn(a, sigm(gate[((size_t)b * nh + h) * HD + d]));
        const size_t at = (size_t)b * pstride + (size_t)h * HD + d;
        if (ocf) put_under(p0, p1, at, a, ocf[h * HD + d]);
        else put3(p0, p1, p2, at, a);
    }
}

// The prompt path's attention output back in position-major order with the
// element-wise gate: ao [B][nh][HD] = aog [kv head][B][head of the group][HD]
// * isum * sigmoid(gate); f32, or f16 for the output projection's GEMM.
extern "C" __global__ void hy_attn_out(const float* __restrict__ aog, const float* __restrict__ isum,
                                       const float* __restrict__ gate, void* __restrict__ ao, int nh, int B, int half)
{
    PDL_PRO();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)B * nh * HD) return;
    const int d = (int)(i % HD);
    const size_t bh = i / HD;
    const int h = (int)(bh % nh), b = (int)(bh / nh);
    const int g = h / HPK, j = h - g * HPK;
    float f = isum[(size_t)g * B * HPK + (size_t)b * HPK + j];
    float v = aog[(((size_t)g * B + b) * HPK + j) * HD + d] * f;
    if (gate) v *= sigm(gate[i]);
    stf(ao, i, v, half);
}

// ------------------------------------------------- tensor-core small path
//
// The q4tp weights of this arm are repacked for `mma.sync.m16n8k16` (see
// `repack_q4tp` in hyb.rs): for 16-row tile t and 32-column group g, 32 lanes
// x 8 bytes; lane l = 4 gid + tig holds X0 (k 0..15) and X1 (k 16..31), word
// X_s's nibbles m and m + 4 the low and high element of the A register a_m
// of step s (a0: row gid, k 16s + 2tig; a1: row gid + 8; a2: row gid,
// k 16s + 2tig + 8; a3: row gid + 8). Codes [t][g][16 rows]; the ladder as
// stored, [row][32].
//
// The input rows come as NPL bf16 planes (`put3`): x = p0 + p1 (+ p2). A
// weight (nibble - 8) is exact in bf16, a product exact in the f32
// accumulator.

// A register a_m of a repacked word: (nibble - 8) as bf16x2. 128 + n is
// 0x4300 | n; one fma takes 136 off both halves.
__device__ __forceinline__ u32 a_reg(u32 X, int m) {
    u32 h;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(h) : "r"(X >> (4 * m)), "r"(0x000F000Fu), "r"(0x43004300u));
    u32 r;
    r = fma_bf16x2(h, 0x3F803F80u, 0xC308C308u);
    return r;
}

// The A register of half h of an int8 tile word: its two signed bytes as
// bf16x2, exactly. A byte's unsigned twin u = b + 128 makes the float
// 2^23 + u (0x4B0000uu), one subtraction leaves b; an integer of 8 bits is
// a bf16, so its float's upper half is it.
__device__ __forceinline__ u32 a_i8(u32 W, int h) {
    const u32 u = W ^ 0x80808080u;
    const float lo = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440 | (2 * h))) - 8388736.0f;
    const float hi = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440 | (2 * h + 1))) - 8388736.0f;
    return __byte_perm(__float_as_uint(lo), __float_as_uint(hi), 0x7632);
}

// A q1 tile lane's 16 sign bits (register r's two at bits r and r + 8)
// spread: the high byte to bits 16..23, so register r's pair sits at r, 16 + r.
__device__ __forceinline__ u32 q1_spread(u32 B) { return __byte_perm(B, 0u, 0x4140); }

// The A register r of a q1 tile lane from its spread bits D: bf16x2 +-1 (a
// set bit +1, a clear one -1; the sign bit is the clear bit's). A shift and a
// lop3.
__device__ __forceinline__ u32 a_q1(u32 D, int r) {
    return 0x3F803F80u | (~(D << (15 - r)) & 0x80008000u);
}

// The A register r of a ternary tile lane: two-bit codes c at bits 2r and
// 16 + 2r as bf16x2 c - 1 (128 + c is 0x4300 | c; one fma takes 129 off).
__device__ __forceinline__ u32 a_q1t(u32 W, int r) {
    const u32 h = ((W >> (2 * r)) & 0x00030003u) | 0x43004300u;
    u32 v;
    v = fma_bf16x2(h, 0x3F803F80u, 0xC301C301u);
    return v;
}

// The A register r of a q2tp tile lane: two-bit codes c at bits 2r and
// 16 + 2r as bf16x2 2c - 3 (the mid-rise (c - 1.5) s with the half in the
// scale) or, `aff`, c - 1; both exact.
__device__ __forceinline__ u32 a_q2(u32 W, int r, bool aff) {
    if (aff) {
        const u32 h = ((W >> (2 * r)) & 0x00030003u) | 0x43004300u;
        return fma_bf16x2(h, 0x3F803F80u, 0xC301C301u);
    }
    const u32 h = (((W >> (2 * r)) & 0x00030003u) << 1) | 0x43004300u;
    return fma_bf16x2(h, 0x3F803F80u, 0xC303C303u);
}

// The A register r (0..3 of a word) of a q4_tiled tile lane: nibbles at bits
// 8r, 8r + 4 as bf16x2 n - 8 (128 + n is 0x4300 | n; one fma takes 136 off).
__device__ __forceinline__ u32 a_q4g(u32 W, int r) {
    const u32 t = W >> (8 * r);
    const u32 h = (t & 0xFu) | ((t & 0xF0u) << 12) | 0x43004300u;
    u32 v;
    v = fma_bf16x2(h, 0x3F803F80u, 0xC308C308u);
    return v;
}

// tanh-approximated GELU (HF `gelu_pytorch_tanh`), `inference::gelu_tanh`
// term for term: GeGLU's activation in the pair epilogue and the prompt path.
__device__ __forceinline__ float gelu_t(float x) {
    const float c = 0.7978846f;
    const float x3 = __fmul_rn(__fmul_rn(__fmul_rn(0.044715f, x), x), x);
    const float t = tanhf(__fmul_rn(c, __fadd_rn(x, x3)));
    return __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, t));
}

// Exact erf GELU (HF `gelu`), `inference::gelu_erf` term for term: erf by
// Abramowitz-Stegun 7.1.26 of x / sqrt(2).
__device__ __forceinline__ float gelu_e(float x) {
    const float z = __fmul_rn(x, 0.70710678f);
    const float a = fabsf(z);
    const float t = __fdiv_rn(1.0f, __fadd_rn(1.0f, __fmul_rn(0.3275911f, a)));
    float p = __fmul_rn(1.0614054f, t);
    p = __fmul_rn(__fadd_rn(p, -1.4531521f), t);
    p = __fmul_rn(__fadd_rn(p, 1.4214138f), t);
    p = __fmul_rn(__fadd_rn(p, -0.28449674f), t);
    p = __fmul_rn(__fadd_rn(p, 0.2548296f), t);
    float y = __fsub_rn(1.0f, __fmul_rn(p, expf(-__fmul_rn(a, a))));
    if (z < 0.0f) y = -y;
    return __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, y));
}

// Plane `pl` of an input pair (x = w0 + w1 as bf16 planes, two columns)
// under a column field f: (x * f) split again into the planes.
__device__ __forceinline__ u32 field_plane(u32 w0, u32 w1, float2 f, int pl) {
    float lo = __fadd_rn(__fadd_rn(0.0f, bf2f((u16)(w0 & 0xFFFFu))), bf2f((u16)(w1 & 0xFFFFu)));
    float hi = __fadd_rn(__fadd_rn(0.0f, bf2f((u16)(w0 >> 16))), bf2f((u16)(w1 >> 16)));
    lo = __fmul_rn(lo, f.x);
    hi = __fmul_rn(hi, f.y);
    u16 a = f2bf(lo), b = f2bf(hi);
    if (pl) {
        a = f2bf(__fsub_rn(lo, bf2f(a)));
        b = f2bf(__fsub_rn(hi, bf2f(b)));
    }
    return (u32)a | ((u32)b << 16);
}

#if __CUDA_ARCH__ < 800
// c += four products of bf16 pairs: x, y one row's k (k, k + 1) and (k + 8, k + 9), u, v a column's same k
__device__ __forceinline__ float dot4bf(u32 x, u32 y, u32 u, u32 v, float c) {
    c = fmaf(__uint_as_float(x << 16), __uint_as_float(u << 16), c);
    c = fmaf(__uint_as_float(x & 0xFFFF0000u), __uint_as_float(u & 0xFFFF0000u), c);
    c = fmaf(__uint_as_float(y << 16), __uint_as_float(v << 16), c);
    return fmaf(__uint_as_float(y & 0xFFFF0000u), __uint_as_float(v & 0xFFFF0000u), c);
}
#endif

__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    // Volta and Turing have no bf16 tensor-core shape: the same product by the warp's lanes in f32 (a product of
    // two bf16 is exact there). Lane (g, t) = (lane / 4, lane % 4) holds A's rows g, g + 8 at k 2t, 2t + 1 (a0, a1)
    // and 2t + 8, 2t + 9 (a2, a3), B's column g at those k (b0, b1), and C's rows g, g + 8 at columns 2t, 2t + 1.
    // Quarter q of k: row g's A from lane 4g + q, columns 2t and 2t + 1's B from lanes 8t + q and 8t + 4 + q.
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    float s0 = c[0], s1 = c[1], s2 = c[2], s3 = c[3];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const u32 r0 = __shfl_sync(FULL, a0, 4 * g + q), r1 = __shfl_sync(FULL, a1, 4 * g + q);
        const u32 r2 = __shfl_sync(FULL, a2, 4 * g + q), r3 = __shfl_sync(FULL, a3, 4 * g + q);
        const u32 p0 = __shfl_sync(FULL, b0, 8 * t + q), p1 = __shfl_sync(FULL, b1, 8 * t + q);
        const u32 q0 = __shfl_sync(FULL, b0, 8 * t + 4 + q), q1 = __shfl_sync(FULL, b1, 8 * t + 4 + q);
        s0 = dot4bf(r0, r2, p0, p1, s0);
        s1 = dot4bf(r0, r2, q0, q1, s1);
        s2 = dot4bf(r1, r3, p0, p1, s2);
        s3 = dot4bf(r1, r3, q0, q1, s3);
    }
    c[0] = s0;
    c[1] = s1;
    c[2] = s2;
    c[3] = s3;
#endif
}

// An output (element `at`, matrix row r) of a job that does not end in plain f32 rows; true when it is written:
//   0x4000   a bf16 row, the next launch's first input plane
// and as the next launch's two planes (y = p0, res = p1):
//   0x8000   squared ReLU, under the soft clamp `lim` when it is not 0
//   0x20000  times the matrix row's factor ocf[r]
//   0x40000  plus the f32 rows ocf[at]
__device__ __forceinline__ bool put_as(const HyJob& jb, size_t at, int r, float v)
{
    if (!(jb.kind & 0x6C000)) return false;
    if (jb.kind & 0x4000) {
        ((u16*)jb.y)[at] = f2bf(v);
        return true;
    }
    if (jb.kind & 0x8000) {
        const float c = jb.lim > 0.0f ? jb.lim * tanhf(v / jb.lim) : v;
        v = c > 0.0f ? c * c : 0.0f;
    } else if (jb.kind & 0x20000) {
        v = __fmul_rn(v, ((const float*)jb.ocf)[r]);
    } else {
        v = __fadd_rn(v, ((const float*)jb.ocf)[at]);
    }
    put3((u16*)jb.y, (u16*)jb.res, (u16*)jb.res, at, v);
    return true;
}

// A tile launch's block after its warps' partials: they are summed in order and written as the job asks.
template <int NT, int TB, int KS>
__device__ __forceinline__ void mmp_out(const float (*part)[TB][NT][32][2], const HyJob& jb, int tile0, int rows, int nrows)
{
    const int tid = threadIdx.x;
    if (jb.kind & 0x100) {
        // a gate/up pair (rows of a tile: 8 of gate, then the same 8 of up):
        // silu(gate) * up of output row (tile, gid) into the planes y, res
        u16* q0 = (u16*)jb.y;
        u16* q1 = (u16*)jb.res;
        for (int o = tid; o < TB * NT * 32; o += blockDim.x) {
            const int ln = o & 31, t = (o >> 5) % NT, b = (o >> 5) / NT;
            const int gd = ln >> 2, tg = ln & 3;
            const int j = t * 4 + tg;
            const int r = (tile0 + b) * 8 + gd;
            if (j >= nrows || 2 * r >= rows) continue;
            float g = part[0][b][t][ln][0], u = part[0][b][t][ln][1];
#pragma unroll
            for (int k = 1; k < KS; k++) {
                g = __fadd_rn(g, part[k][b][t][ln][0]);
                u = __fadd_rn(u, part[k][b][t][ln][1]);
            }
            float v;
            if (jb.kind & 0x2000) {
                // Inkling's softcapped SwiGLU: the gate's cap in `lim`, the up
                // branch's in pad0; c·tanh(g / c)·σ(g)·c'·tanh(u / c')
                const float cu = __int_as_float(jb.pad0);
                v = __fmul_rn(__fmul_rn(jb.lim * tanhf(g / jb.lim), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)))), cu * tanhf(u / cu));
            } else {
                // Ripple's clamped SwiGLU: the gate from above, up on both sides
                if (jb.lim > 0.0f) {
                    g = fminf(g, jb.lim);
                    u = fminf(fmaxf(u, -jb.lim), jb.lim);
                }
                // kind bit 0x200: GeGLU (tanh GELU), 0x400: GeGLU (erf GELU),
                // 0x1000: MiniMax M3's SwiGLU-OAI g·σ(1.702 g)·(u + 1), else SwiGLU
                const bool oai = (jb.kind & 0x1000) != 0;
                const float act = (jb.kind & 0x200) ? gelu_t(g) : (jb.kind & 0x400) ? gelu_e(g)
                    : __fdiv_rn(g, __fadd_rn(1.0f, expf(oai ? -1.702f * g : -g)));
                v = __fmul_rn(act, oai ? __fadd_rn(u, 1.0f) : u);
            }
            const size_t at = (size_t)j * jb.ystride + r;
            if (jb.ocf) put_under(q0, q1, at, v, ((const float*)jb.ocf)[r]);
            else put3(q0, q1, q1, at, v);
        }
        return;
    }
    float* y = (float*)jb.y;
    const float* res = (const float*)jb.res;
    for (int o = tid; o < TB * NT * 32 * 2; o += blockDim.x) {
        const int i = o & 1, ln = (o >> 1) & 31, t = (o >> 6) % NT, b = (o >> 6) / NT;
        const int gd = ln >> 2, tg = ln & 3;
        const int j = t * 4 + tg;
        const int r = (tile0 + b) * 16 + gd + 8 * i;
        if (j >= nrows || r >= rows) continue;
        float v = part[0][b][t][ln][i];
#pragma unroll
        for (int k = 1; k < KS; k++) v = __fadd_rn(v, part[k][b][t][ln][i]);
        const size_t at = (size_t)j * jb.ystride + r;
        if (put_as(jb, at, r, v)) continue;
        y[at] = res ? __fadd_rn(res[at], v) : v;
    }
}

// A block of 32 KS threads takes TB tiles; its KS warps take contiguous
// ranges of the groups, every warp all TB tiles of its range, and the KS
// partials are summed in order. NT n tiles of 4 input rows: an n tile's
// column 2i is plane 0 of its row i, column 2i + 1 plane 1, so a decode row
// costs two mma a group, not four (rows past `nrows`, or past the job's own
// `nr`, are not read). The arithmetic of an output depends on KS alone,
// never on TB, NT, KD or the window's row count. KD 0 reads each job's
// codec from its kind; KD > 0 is a launch of that codec alone (1 = q2tp,
// either form), whose loop carries none of the others' branches (a decode
// row's q1 matvec: 156 against 86 us on an A5000).
#if NPL != 2
#error "the tensor-core tiles take two bf16 planes"
#endif
template <int NT, int TB, int KS, int KD, bool PF = false>
__device__ __forceinline__ void mmp_body(const HyJob* __restrict__ jobs, int njobs, const u16* __restrict__ x0,
                                         const u16* __restrict__ x1, const u16* __restrict__ x2, int xstride,
                                         int nrows_in, int cols, int vb = -1)
{
    // the block's place in the launch (a resident grid's turn: `vb`)
    const int bid = vb >= 0 ? vb : (int)blockIdx.x;
    __shared__ float part[KS][TB][NT][32][2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // the block's job: the last whose first block is at most this one — up
    // to 32 jobs one load a lane and a ballot, else a binary search (a MoE
    // launch has a hundred slots and more, where a scan was a hundred
    // dependent loads)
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
    // an empty job (a dead MoE slot, a grouped launch's spare) has no blocks' work
    if (jb.rows <= 0) return;
    const int nrows = jb.nr > 0 ? min(nrows_in, jb.nr) : nrows_in;
    const int tile0 = (bid - jb.blk0) * TB;
    const int rows = jb.rows;
    const int ntile = (rows + 15) >> 4;
    // kind 5: int8 tiles, a row's scale its one number (aux1), the column
    // field (aux0, or none) taken into the input rows
    const int kk = jb.kind & 0xFF;
    const bool i8 = KD ? KD == 5 : (kk == 5 || kk == 15);
    // bit 0x800: the launch's rows come under the field already
    // (`hy_field_planes`), the job's at its `xoff`
    const float* cf = (i8 && !(jb.kind & 0x800)) ? (const float*)jb.aux0 : nullptr;
    // kind 15: a q8_2f gate/up pair, two column fields (gate's, then up's
    // `cols` later): a tile's up rows (gid + 8) take the input under up's
    const bool dual = i8 && kk == 15;
    // kind 3: q1 tiles (a lane's 16 sign bits a group), a (row, group)'s f16 scale in aux0;
    // kind 2: ternary tiles (a lane's 16 two-bit codes, value + 1), the same scales
    const bool q1 = KD ? KD == 3 : kk == 3;
    const bool q1t = KD ? KD == 2 : kk == 2;
    // kind 1 / 9: q2tp tiles (a lane's 16 two-bit codes), the q4tp ladder and
    // rung codes (rung 0 = zero); 1 = (c - 1.5) s, 9 = the affine (c - 1) s
    const bool q2 = KD ? KD == 1 : (kk == 1 || kk == 9);
    const bool q2a = q2 && kk == 9;
    // kind 10: q4_tiled tiles (a lane's 16 nibbles), a (row, group)'s f16 scale in aux0
    const bool q4g = KD ? KD == 10 : kk == 10;
    const int gid = lane >> 2, tig = lane & 3;
    // a row's ladder is exp2(lo + code * step): its two numbers, not its 32
    // rungs — a lane's two rows of each tile, read once into registers
    float2 lad[TB][2];
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int rr = (tile0 + b) * 16 + gid + 8 * h;
            lad[b][h] = (rr >= rows || q1 || q1t || q4g) ? make_float2(0.0f, 0.0f)
                        : i8               ? make_float2(((const float*)jb.aux1)[rr], 0.0f)
                                           : ((const float2*)jb.aux1)[rr];
        }
    const int gpr = JOB_COLS(jb, cols) >> 5;
    const int per = (gpr + KS - 1) / KS;
    const int g0 = min(gpr, warp * per), g1 = min(gpr, g0 + per);
#ifndef MMP_PF2
#define MMP_PF2 0
#endif
    if (PF || (MMP_PF2 && KD && NT == 1)) {
        // the warp's weight words into L2 at once (requests in flight without
        // registers); a launch whose jobs and weights are fixed (PF) does it
        // while the predecessor runs (programmatic dependent launch), then
        // waits for the input rows it writes
        const int gb = KD == 5 ? 512 : (KD == 1 || KD == 2) ? 128 : KD == 3 ? 64 : 256;
#pragma unroll
        for (int b = 0; b < TB; b++) {
            const int tile = tile0 + b;
            if (tile >= ntile || g1 <= g0) continue;
            const char* base = (const char*)jb.w + ((size_t)tile * gpr + g0) * gb;
            const int lines = ((g1 - g0) * gb + 127) >> 7;
            for (int q = lane; q < lines; q += 32) asm volatile("prefetch.global.L2 [%0];" ::"l"(base + ((size_t)q << 7)));
        }
#if __CUDA_ARCH__ >= 900
        if (PF) {
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;");
        }
#endif
    }
    float acc[TB][NT][2];
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[b][t][0] = acc[b][t][1] = 0.0f;
#ifndef MMP_VDOT
#define MMP_VDOT 0
#endif
#if MMP_VDOT && __CUDA_ARCH__ < 800
    // Volta / Turing (`CMF_HYB_VDOT`): a call of up to 4 (NT=1) or 8 (NT=2)
    // rows by the lanes' own k, no tensor-core shape to emulate. Lane (gid, tig)
    // holds rows gid, gid + 8 at k = 2*tig + 8*q (+1): it sums those 8 of every
    // input row (both planes at once), unpacking each group's 4-bit weights once
    // across all `nrows` in flight.
    constexpr int VNT = (NT == 1 || NT == 2) ? NT : 1;
    const bool vdot = (NT == 1 || NT == 2) && !cf && (!i8 || (NT == 1 && nrows_in == 1));
    float vacc[TB][VNT][4][2];
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
        for (int t = 0; t < VNT; t++)
#pragma unroll
            for (int jj = 0; jj < 4; jj++) vacc[b][t][jj][0] = vacc[b][t][jj][1] = 0.0f;
#endif
    const uint2* T = (const uint2*)jb.w;
    const u8* Cc = (const u8*)jb.aux0;
    // UG groups' weight words and scales are read before any of them is
    // used (one codec's decode-row loop: q1 86 -> 80 us; the all-codec loop
    // ran slower with it); the arithmetic is the one-group loop's.
#ifndef MMP_UG
#define MMP_UG 2
#endif
#ifndef MMP_PIPE
#define MMP_PIPE 0
#endif
    constexpr int UG = (KD && NT == 1) ? MMP_UG : 1;
    constexpr bool PIPE = MMP_PIPE && KD == 6 && NT == 1 && TB == 1;
    if (PIPE) {
        // a decode row's q4tp loop, software-pipelined: group g + 1's weight
        // words, rung codes and input pairs are in flight while group g is
        // summed (a warp issues in order); the one-group loop's arithmetic
        if (tile0 < ntile && g0 < g1) {
            const size_t tb0 = (size_t)tile0 * gpr;
            const float2 pa = lad[0][0], pb = lad[0][1];
            const int j = gid >> 1;
            const bool jin = j < nrows;
            const u16* xp = (gid & 1) ? x1 : x0;
            const size_t xo0 = (size_t)jb.xoff + (size_t)j * xstride + 2 * tig;
            uint2 Xn = T[(tb0 + g0) * 32 + lane];
            int can = rung(Cc, tb0 + g0, gid), cbn = rung(Cc, tb0 + g0, gid + 8);
            u32 bn[4];
#pragma unroll
            for (int q = 0; q < 4; q++) bn[q] = jin ? *(const u32*)(xp + xo0 + g0 * 32 + 8 * q) : 0u;
            for (int g = g0; g < g1; g++) {
                const uint2 X = Xn;
                const int ca = can, cb = cbn;
                u32 bx0[4];
#pragma unroll
                for (int q = 0; q < 4; q++) bx0[q] = bn[q];
                if (g + 1 < g1) {
                    Xn = T[(tb0 + g + 1) * 32 + lane];
                    can = rung(Cc, tb0 + g + 1, gid);
                    cbn = rung(Cc, tb0 + g + 1, gid + 8);
#pragma unroll
                    for (int q = 0; q < 4; q++) bn[q] = jin ? *(const u32*)(xp + xo0 + (g + 1) * 32 + 8 * q) : 0u;
                }
                const float sa = exp2f(fmaf((float)ca, pa.y, pa.x));
                const float sb = exp2f(fmaf((float)cb, pb.y, pb.x));
                const u32 a00 = a_reg(X.x, 0), a01 = a_reg(X.x, 1), a02 = a_reg(X.x, 2), a03 = a_reg(X.x, 3);
                const u32 a10 = a_reg(X.y, 0), a11 = a_reg(X.y, 1), a12 = a_reg(X.y, 2), a13 = a_reg(X.y, 3);
                if (nrows > 0) {
                    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma16816(c, a00, a01, a02, a03, bx0[0], bx0[1]);
                    mma16816(c, a10, a11, a12, a13, bx0[2], bx0[3]);
                    acc[0][0][0] = fmaf(sa, __fadd_rn(c[0], c[1]), acc[0][0][0]);
                    acc[0][0][1] = fmaf(sb, __fadd_rn(c[2], c[3]), acc[0][0][1]);
                }
            }
        }
    }
    for (int gb = PIPE ? g1 : g0; gb < g1; gb += UG) {
        u32 wx[UG][TB][4];
        float wsa[UG][TB], wsb[UG][TB];
#pragma unroll
        for (int u = 0; u < UG; u++)
#pragma unroll
            for (int b = 0; b < TB; b++) {
                const int g = gb + u, tile = tile0 + b;
                wx[u][b][0] = wx[u][b][1] = wx[u][b][2] = wx[u][b][3] = 0u;
                wsa[u][b] = wsb[u][b] = 0.0f;
                if (g >= g1 || tile >= ntile) continue;
                const size_t tg = (size_t)tile * gpr + g;
                if (q4g) {
                    const uint2 X4 = ((const uint2*)jb.w)[tg * 32 + lane];
                    const u16* S1 = (const u16*)jb.aux0 + tg * 16;
                    wx[u][b][0] = X4.x;
                    wx[u][b][1] = X4.y;
                    wsa[u][b] = h2f(S1[gid]);
                    wsb[u][b] = h2f(S1[gid + 8]);
                } else if (q2) {
                    wx[u][b][0] = ((const u32*)jb.w)[tg * 32 + lane];
                    const float2 pa = lad[b][0], pb = lad[b][1];
                    const int ca = rung(Cc, tg, gid), cb = rung(Cc, tg, gid + 8);
                    const float half = q2a ? 1.0f : 0.5f;
                    wsa[u][b] = ca ? half * exp2f(fmaf((float)(ca - 1), pa.y, pa.x)) : 0.0f;
                    wsb[u][b] = cb ? half * exp2f(fmaf((float)(cb - 1), pb.y, pb.x)) : 0.0f;
                } else if (q1t || q1) {
                    wx[u][b][0] = q1 ? q1_spread(((const u16*)jb.w)[tg * 32 + lane]) : ((const u32*)jb.w)[tg * 32 + lane];
                    const u16* S1 = (const u16*)jb.aux0 + tg * 16;
                    wsa[u][b] = h2f(S1[gid]);
                    wsb[u][b] = h2f(S1[gid + 8]);
                } else if (i8) {
                    const uint4 X8 = ((const uint4*)jb.w)[tg * 32 + lane];
                    wx[u][b][0] = X8.x;
                    wx[u][b][1] = X8.y;
                    wx[u][b][2] = X8.z;
                    wx[u][b][3] = X8.w;
                    wsa[u][b] = lad[b][0].x;
                    wsb[u][b] = lad[b][1].x;
                } else {
                    const uint2 X = T[tg * 32 + lane];
                    const float2 pa = lad[b][0], pb = lad[b][1];
                    wx[u][b][0] = X.x;
                    wx[u][b][1] = X.y;
#ifndef MMP_VRAW
#define MMP_VRAW 0
#endif
#if MMP_VDOT && MMP_VRAW && __CUDA_ARCH__ < 800
                    // A code (0..31) exactly as a float by its bits. Keep exp2f's
                    // rounding and subnormal handling for the ladder.
                    const float fa = __fsub_rn(__uint_as_float(0x4B000000u | (u32)rung(Cc, tg, gid)), 8388608.0f);
                    const float fb = __fsub_rn(__uint_as_float(0x4B000000u | (u32)rung(Cc, tg, gid + 8)), 8388608.0f);
#else
                    const float fa = (float)rung(Cc, tg, gid), fb = (float)rung(Cc, tg, gid + 8);
#endif
                    wsa[u][b] = exp2f(fmaf(fa, pa.y, pa.x));
                    wsb[u][b] = exp2f(fmaf(fb, pb.y, pb.x));
                }
            }
#pragma unroll
        for (int u = 0; u < UG; u++) {
            const int g = gb + u;
            if (g >= g1) break;
            // B fragments: [n tile][4 words], lane gid's column plane (gid & 1)
            // of the tile's input row gid >> 1 (bx2: under the up field)
            u32 bx[NT][4], bx2[NT][4];
            const int k0 = g * 32 + 2 * tig;
#pragma unroll
            for (int t = 0; t < NT; t++) {
                const int j = t * 4 + (gid >> 1);
#if MMP_VDOT && __CUDA_ARCH__ < 800
                if (vdot) {
#pragma unroll
                    for (int q = 0; q < 4; q++) bx[t][q] = bx2[t][q] = 0u;
                    continue;
                }
#endif
                if (j < nrows) {
                    const size_t xo = (size_t)jb.xoff + (size_t)j * xstride + k0;
                    if (!cf) {
                        const u16* xp = (gid & 1) ? x1 : x0;
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            bx[t][q] = *(const u32*)(xp + xo + 8 * q);
                            // a prescaled two-field pair: up's rows `cols` on
                            if (dual) bx2[t][q] = *(const u32*)(xp + xo + cols + 8 * q);
                        }
                    } else {
                        // x * field, split again into the planes: W x with W = int8 * rs * cf
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            const u32 w0 = *(const u32*)(x0 + xo + 8 * q), w1 = *(const u32*)(x1 + xo + 8 * q);
                            bx[t][q] = field_plane(w0, w1, *(const float2*)(cf + k0 + 8 * q), gid & 1);
                            if (dual) bx2[t][q] = field_plane(w0, w1, *(const float2*)(cf + cols + k0 + 8 * q), gid & 1);
                        }
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 4; q++) bx[t][q] = bx2[t][q] = 0u;
                }
            }
#pragma unroll
            for (int b = 0; b < TB; b++) {
                const int tile = tile0 + b;
                if (tile >= ntile) break;
                u32 a00, a01, a02, a03, a10, a11, a12, a13;
                const float sa = wsa[u][b], sb = wsb[u][b];
                const u32* W = wx[u][b];
                if (q4g) {
                    a00 = a_q4g(W[0], 0), a01 = a_q4g(W[0], 1), a02 = a_q4g(W[0], 2), a03 = a_q4g(W[0], 3);
                    a10 = a_q4g(W[1], 0), a11 = a_q4g(W[1], 1), a12 = a_q4g(W[1], 2), a13 = a_q4g(W[1], 3);
                } else if (q2) {
#if MMP_VDOT && MMP_VRAW && __CUDA_ARCH__ < 800
                    if (vdot) {
                        a00 = a01 = a02 = a03 = a10 = a11 = a12 = a13 = 0u;
                    } else
#endif
                    {
                        a00 = a_q2(W[0], 0, q2a), a01 = a_q2(W[0], 1, q2a), a02 = a_q2(W[0], 2, q2a), a03 = a_q2(W[0], 3, q2a);
                        a10 = a_q2(W[0], 4, q2a), a11 = a_q2(W[0], 5, q2a), a12 = a_q2(W[0], 6, q2a), a13 = a_q2(W[0], 7, q2a);
                    }
                } else if (q1t) {
                    a00 = a_q1t(W[0], 0), a01 = a_q1t(W[0], 1), a02 = a_q1t(W[0], 2), a03 = a_q1t(W[0], 3);
                    a10 = a_q1t(W[0], 4), a11 = a_q1t(W[0], 5), a12 = a_q1t(W[0], 6), a13 = a_q1t(W[0], 7);
                } else if (q1) {
                    a00 = a_q1(W[0], 0), a01 = a_q1(W[0], 1), a02 = a_q1(W[0], 2), a03 = a_q1(W[0], 3);
                    a10 = a_q1(W[0], 4), a11 = a_q1(W[0], 5), a12 = a_q1(W[0], 6), a13 = a_q1(W[0], 7);
                } else if (i8) {
#if MMP_VDOT && __CUDA_ARCH__ < 800
                    if (vdot) {
                        a00 = a01 = a02 = a03 = a10 = a11 = a12 = a13 = 0u;
                    } else
#endif
                    {
                        a00 = a_i8(W[0], 0), a01 = a_i8(W[0], 1), a02 = a_i8(W[1], 0), a03 = a_i8(W[1], 1);
                        a10 = a_i8(W[2], 0), a11 = a_i8(W[2], 1), a12 = a_i8(W[3], 0), a13 = a_i8(W[3], 1);
                    }
                } else {
#if MMP_VDOT && MMP_VRAW && __CUDA_ARCH__ < 800
                    if (vdot) {
                        a00 = a01 = a02 = a03 = a10 = a11 = a12 = a13 = 0u;
                    } else
#endif
                    {
                        a00 = a_reg(W[0], 0), a01 = a_reg(W[0], 1), a02 = a_reg(W[0], 2), a03 = a_reg(W[0], 3);
                        a10 = a_reg(W[1], 0), a11 = a_reg(W[1], 1), a12 = a_reg(W[1], 2), a13 = a_reg(W[1], 3);
                    }
                }
#if MMP_VDOT && __CUDA_ARCH__ < 800
                if (vdot) {
                    if (i8) {
                        // Direct int8 -> f32 on n==1 (matches a_i8 byte layout; supports dual without extra regs).
                        const size_t xo = (size_t)jb.xoff + k0;
                        float da = 0.0f, db = 0.0f;
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            const u32 uw = W[q] ^ 0x80808080u;
                            const float wal_q = __uint_as_float(__byte_perm(uw, 0x4B000000u, 0x7440)) - 8388736.0f;
                            const float wah_q = __uint_as_float(__byte_perm(uw, 0x4B000000u, 0x7441)) - 8388736.0f;
                            const float wbl_q = __uint_as_float(__byte_perm(uw, 0x4B000000u, 0x7442)) - 8388736.0f;
                            const float wbh_q = __uint_as_float(__byte_perm(uw, 0x4B000000u, 0x7443)) - 8388736.0f;
                            const u32 p0 = *(const u32*)(x0 + xo + 8 * q), p1 = *(const u32*)(x1 + xo + 8 * q);
                            const float xl = __fadd_rn(__uint_as_float(p0 << 16), __uint_as_float(p1 << 16));
                            const float xh = __fadd_rn(__uint_as_float(p0 & 0xFFFF0000u), __uint_as_float(p1 & 0xFFFF0000u));
                            da = fmaf(wal_q, xl, da);
                            da = fmaf(wah_q, xh, da);
                            if (dual) {
                                const u32 p0b = *(const u32*)(x0 + xo + cols + 8 * q), p1b = *(const u32*)(x1 + xo + cols + 8 * q);
                                const float xl2 = __fadd_rn(__uint_as_float(p0b << 16), __uint_as_float(p1b << 16));
                                const float xh2 = __fadd_rn(__uint_as_float(p0b & 0xFFFF0000u), __uint_as_float(p1b & 0xFFFF0000u));
                                db = fmaf(wbl_q, xl2, db);
                                db = fmaf(wbh_q, xh2, db);
                            } else {
                                db = fmaf(wbl_q, xl, db);
                                db = fmaf(wbh_q, xh, db);
                            }
                        }
                        vacc[b][0][0][0] = fmaf(sa, da, vacc[b][0][0][0]);
                        vacc[b][0][0][1] = fmaf(sb, db, vacc[b][0][0][1]);
                        continue;
                    }
                    // k = 2*tig + 8*q (+1): q = 0,1 first half (a0x), 2,3 second (a1x)
                    const u32 ra[4] = {a00, a02, a10, a12}, rb[4] = {a01, a03, a11, a13};
                    // q4tp / q2tp: unpack directly to f32 once per group across all 1..8 rows in flight.
                    const bool raw4 = MMP_VRAW && !(q4g || q2 || q1t || q1 || i8);
                    const bool raw2 = MMP_VRAW && q2;
                    float wal[4], wah[4], wbl[4], wbh[4];
                    if (raw4) {
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            const u32 X = W[q >> 1] >> (8 * (q & 1));
                            u32 ha, hb;
                            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(ha) : "r"(X), "r"(0x000F000Fu), "r"(0x43004300u));
                            asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(hb) : "r"(X >> 4), "r"(0x000F000Fu), "r"(0x43004300u));
                            wal[q] = __fsub_rn(__uint_as_float(ha << 16), 136.0f);
                            wah[q] = __fsub_rn(__uint_as_float(ha & 0xFFFF0000u), 136.0f);
                            wbl[q] = __fsub_rn(__uint_as_float(hb << 16), 136.0f);
                            wbh[q] = __fsub_rn(__uint_as_float(hb & 0xFFFF0000u), 136.0f);
                        }
                    } else if (raw2) {
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            const int sh = 4 * q;
                            if (q2a) {
                                const u32 ha = ((W[0] >> sh) & 0x00030003u) | 0x43004300u;
                                const u32 hb = ((W[0] >> (sh + 2)) & 0x00030003u) | 0x43004300u;
                                wal[q] = __fsub_rn(__uint_as_float(ha << 16), 129.0f);
                                wah[q] = __fsub_rn(__uint_as_float(ha & 0xFFFF0000u), 129.0f);
                                wbl[q] = __fsub_rn(__uint_as_float(hb << 16), 129.0f);
                                wbh[q] = __fsub_rn(__uint_as_float(hb & 0xFFFF0000u), 129.0f);
                            } else {
                                const u32 ha = (((W[0] >> sh) & 0x00030003u) << 1) | 0x43004300u;
                                const u32 hb = (((W[0] >> (sh + 2)) & 0x00030003u) << 1) | 0x43004300u;
                                wal[q] = __fsub_rn(__uint_as_float(ha << 16), 131.0f);
                                wah[q] = __fsub_rn(__uint_as_float(ha & 0xFFFF0000u), 131.0f);
                                wbl[q] = __fsub_rn(__uint_as_float(hb << 16), 131.0f);
                                wbh[q] = __fsub_rn(__uint_as_float(hb & 0xFFFF0000u), 131.0f);
                            }
                        }
                    }
#pragma unroll
                    for (int t = 0; t < VNT; t++) {
                        if (t * 4 >= nrows) break;
#pragma unroll
                        for (int jj = 0; jj < 4; jj++) {
                            const int j = t * 4 + jj;
                            if (j >= nrows) break;
                            const size_t xo = (size_t)jb.xoff + (size_t)j * xstride + k0;
                            float da = 0.0f, db = 0.0f;
#pragma unroll
                            for (int q = 0; q < 4; q++) {
                                const u32 p0 = *(const u32*)(x0 + xo + 8 * q), p1 = *(const u32*)(x1 + xo + 8 * q);
                                const float xl = __fadd_rn(__uint_as_float(p0 << 16), __uint_as_float(p1 << 16));
                                const float xh = __fadd_rn(__uint_as_float(p0 & 0xFFFF0000u), __uint_as_float(p1 & 0xFFFF0000u));
                                if (raw4 || raw2) {
                                    da = fmaf(wal[q], xl, da);
                                    da = fmaf(wah[q], xh, da);
                                    db = fmaf(wbl[q], xl, db);
                                    db = fmaf(wbh[q], xh, db);
                                } else {
                                    da = fmaf(__uint_as_float(ra[q] << 16), xl, da);
                                    da = fmaf(__uint_as_float(ra[q] & 0xFFFF0000u), xh, da);
                                    db = fmaf(__uint_as_float(rb[q] << 16), xl, db);
                                    db = fmaf(__uint_as_float(rb[q] & 0xFFFF0000u), xh, db);
                                }
                            }
                            vacc[b][t][jj][0] = fmaf(sa, da, vacc[b][t][jj][0]);
                            vacc[b][t][jj][1] = fmaf(sb, db, vacc[b][t][jj][1]);
                        }
                    }
                    continue;
                }
#endif
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    if (t * 4 >= nrows) break;
                    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma16816(c, a00, a01, a02, a03, bx[t][0], bx[t][1]);
                    mma16816(c, a10, a11, a12, a13, bx[t][2], bx[t][3]);
                    if (dual) {
                        // the up rows (gid + 8) again, under their own field
                        float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma16816(c2, a00, a01, a02, a03, bx2[t][0], bx2[t][1]);
                        mma16816(c2, a10, a11, a12, a13, bx2[t][2], bx2[t][3]);
                        c[2] = c2[2];
                        c[3] = c2[3];
                    }
                    // the planes of input row 4t + tig: columns 2 tig, 2 tig + 1
                    acc[b][t][0] = fmaf(sa, __fadd_rn(c[0], c[1]), acc[b][t][0]);
                    acc[b][t][1] = fmaf(sb, __fadd_rn(c[2], c[3]), acc[b][t][1]);
                }
            }
        }
    }
#if MMP_VDOT && __CUDA_ARCH__ < 800
    if (vdot) {
#pragma unroll
        for (int b = 0; b < TB; b++)
#pragma unroll
            for (int t = 0; t < VNT; t++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    float v[4];
#pragma unroll
                    for (int jj = 0; jj < 4; jj++) {
                        v[jj] = vacc[b][t][jj][h];
                        v[jj] = __fadd_rn(v[jj], __shfl_xor_sync(FULL, v[jj], 1));
                        v[jj] = __fadd_rn(v[jj], __shfl_xor_sync(FULL, v[jj], 2));
                    }
                    acc[b][t][h] = tig == 0 ? v[0] : tig == 1 ? v[1] : tig == 2 ? v[2] : v[3];
                }
    }
#endif
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
        for (int t = 0; t < NT; t++) {
            part[warp][b][t][lane][0] = acc[b][t][0];
            part[warp][b][t][lane][1] = acc[b][t][1];
        }
    __syncthreads();
    mmp_out<NT, TB, KS>(part, jb, tile0, rows, nrows);
}

#define MMP(NT, TB, KS)                                                                                         \
    extern "C" __global__ void __launch_bounds__(32 * KS) hy_mmp_##NT##_##TB##_##KS(                            \
        const HyJob* __restrict__ j, int nj, const u16* __restrict__ x0, const u16* __restrict__ x1,              \
        const u16* __restrict__ x2, int xstride, int n, int cols)                                               \
    {                                                                                                           \
        PDL_PRO();                                                                                              \
        mmp_body<NT, TB, KS, 0>(j, nj, x0, x1, x2, xstride, n, cols);                                           \
    }
// one codec's window (KD as above)
#define MMPK(NT, TB, KS, KD)                                                                                    \
    extern "C" __global__ void __launch_bounds__(32 * KS) hy_mmpk_##NT##_##TB##_##KS##_##KD(                    \
        const HyJob* __restrict__ j, int nj, const u16* __restrict__ x0, const u16* __restrict__ x1,              \
        const u16* __restrict__ x2, int xstride, int n, int cols)                                               \
    {                                                                                                           \
        PDL_PRO();                                                                                              \
        mmp_body<NT, TB, KS, KD>(j, nj, x0, x1, x2, xstride, n, cols);                                          \
    }
#define MMPK3(TB, KS, KD) MMPK(1, TB, KS, KD) MMPK(2, TB, KS, KD) MMPK(4, TB, KS, KD)
#define MMPK4(KD) MMPK3(1, 8, KD) MMPK3(2, 8, KD) MMPK3(1, 16, KD) MMPK3(2, 16, KD)
// a decode row's launch of fixed jobs (a matrix set): its weights prefetched
// before the programmatic-dependent-launch wait (`mmp_body`'s PF)
#define MMPKP(KS, KD)                                                                                           \
    extern "C" __global__ void __launch_bounds__(32 * KS) hy_mmpkp_1_1_##KS##_##KD(                             \
        const HyJob* __restrict__ j, int nj, const u16* __restrict__ x0, const u16* __restrict__ x1,              \
        const u16* __restrict__ x2, int xstride, int n, int cols)                                               \
    {                                                                                                           \
        mmp_body<1, 1, KS, KD, true>(j, nj, x0, x1, x2, xstride, n, cols);                                      \
    }
MMPKP(8, 6) MMPKP(16, 6) MMPKP(8, 5) MMPKP(16, 5)
// a narrow matrix's decode row (fewer tiles than multiprocessors): 32 warps a
// tile, fewer groups a warp
MMPKP(32, 6) MMPK(1, 1, 32, 6) MMPK(2, 1, 32, 6) MMPK(4, 1, 32, 6)
// a decode row's launch as a resident grid: the blocks take the launch's
// `nblk` places in turn (no partial last wave)
#define MMPKG(KS, KD)                                                                                           \
    extern "C" __global__ void __launch_bounds__(32 * KS) hy_mmpkg_1_1_##KS##_##KD(                             \
        const HyJob* __restrict__ j, int nj, const u16* __restrict__ x0, const u16* __restrict__ x1,              \
        const u16* __restrict__ x2, int xstride, int n, int cols, int nblk)                                     \
    {                                                                                                           \
        PDL_PRO();                                                                                              \
        for (int vb = blockIdx.x; vb < nblk; vb += gridDim.x) {                                                 \
            mmp_body<1, 1, KS, KD>(j, nj, x0, x1, x2, xstride, n, cols, vb);                                    \
            __syncthreads();                                                                                    \
        }                                                                                                       \
    }
MMPKG(16, 6) MMPKG(16, 5)
// Compact active-count virtual-block kernels for multi-GPU CUDA graphs
#define MMPKC(NT, TB, KS, KD)                                                                                   \
    extern "C" __global__ void __launch_bounds__(32 * KS) hy_mmpkc_##NT##_##TB##_##KS##_##KD(                   \
        const HyJob* __restrict__ j, const int* __restrict__ nj_p, int bpj, const u16* __restrict__ x0,         \
        const u16* __restrict__ x1, const u16* __restrict__ x2, int xstride, int n, int cols)                   \
    {                                                                                                           \
        PDL_PRO();                                                                                              \
        const int nj = *nj_p;                                                                                   \
        const int nblk = nj * bpj;                                                                              \
        for (int vb = blockIdx.x; vb < nblk; vb += gridDim.x) {                                                 \
            mmp_body<NT, TB, KS, KD>(j, nj, x0, x1, x2, xstride, n, cols, vb);                                  \
            __syncthreads();                                                                                    \
        }                                                                                                       \
    }
#define MMPKC3(TB, KS, KD) MMPKC(1, TB, KS, KD) MMPKC(2, TB, KS, KD) MMPKC(4, TB, KS, KD)
#define MMPKC4(KD) MMPKC3(1, 8, KD) MMPKC3(2, 8, KD) MMPKC3(1, 16, KD) MMPKC3(2, 16, KD)
MMPKC4(6)
MMPKC4(1)
MMPK4(6)
MMPK4(5)
MMPK4(3)
MMPK4(2)
MMPK4(1)
MMPK4(10)
// windows of up to 4, 8 and 16 rows
MMP(1, 1, 8)
MMP(1, 2, 8)
MMP(2, 1, 8)
MMP(2, 2, 8)
MMP(4, 1, 8)
MMP(4, 2, 8)
MMP(1, 1, 16)
MMP(1, 2, 16)
MMP(2, 1, 16)
MMP(2, 2, 16)
MMP(4, 1, 16)
MMP(4, 2, 16)
// a prompt chunk's experts, grouped (up to 32 or 64 rows a job)
MMP(8, 2, 8)
MMP(16, 1, 8)

// A launch's input rows under its jobs' column fields, once a call: rows
// [n] of planes p0 + p1 (`pstride` a row) into o0, o1 at column `ooff` of
// rows `ostride` long, `fields` fields of `cols` (cf, one after the other)
// side by side, `field_plane`'s arithmetic element for element; no field
// (`fields` 0): the planes as they are.

// ---- 8-bit tiles (kind 5 and dual-field kind 15) on Volta/Turing FP16 Tensor Cores (`hy_i8_wmma_*`) ----
__device__ __forceinline__ int hy_h2_group(float v, int lane, u16& hi, u16& lo, float& down)
{
    u32 m = __float_as_uint(v) & 0x7F800000u;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(FULL, m, o));
    const u32 E = m >> 23;
    const bool some = E >= 16u && E < 255u;
    const float t = __fmul_rn(v, some ? __uint_as_float((268u - E) << 23) : 0.0f);
    hi = f2h(t);
    lo = f2h(__fsub_rn(t, h2f(hi)));
    down = some ? __uint_as_float((E - 14u) << 23) : 0.0f;
    const int kp = lane >> 1;
    return ((kp & 3) << 2 | (kp >> 2)) << 1 | (lane & 1);
}

// Converts bf16-pair rows [n][pstride] (optionally multiplied by `fields` column fields of width `cols`)
// directly into the power-of-two scaled FP16-pair layout expected by `hy_i8_wmma_*`.
// One warp handles one 32-column group.
extern "C" __global__ void hy_field_h2(const u16* __restrict__ p0, const u16* __restrict__ p1, int pstride,
                                       const float* __restrict__ cf, int fields, int cols, int n,
                                       u16* __restrict__ o0, u16* __restrict__ o1, int ostride, int ooff,
                                       float* __restrict__ sc)
{
    const int nf = fields > 0 ? fields : 1;
    const size_t w = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, gpr = cols >> 5;
    const int g = (int)(w % gpr);
    const size_t jf = w / gpr;
    const int fi = (int)(jf % nf), j = (int)(jf / nf);
    if (j >= n) return;
    const size_t at = (size_t)j * pstride + (size_t)g * 32 + lane;
    float v = __fadd_rn(__uint_as_float((u32)p0[at] << 16), __uint_as_float((u32)p1[at] << 16));
    if (fields > 0 && cf) v = __fmul_rn(v, cf[(size_t)fi * cols + (size_t)g * 32 + lane]);
    u16 hi, lo;
    float down;
    const size_t dst_col = (size_t)ooff + (size_t)fi * cols + (size_t)g * 32;
    const size_t to = (size_t)j * ostride + dst_col + hy_h2_group(v, lane, hi, lo, down);
    o0[to] = hi;
    o1[to] = lo;
    if (lane == 0) sc[(size_t)j * (ostride >> 5) + (dst_col >> 5)] = down;
}

// Batched variant of `hy_field_h2`: processes all `nreg` uniform-width regions from `tab`
// in a single launch. One warp handles one (row j, region ri, 32-col group g).
extern "C" __global__ void hy_field_h2_n(const u16* __restrict__ p0, const u16* __restrict__ p1, int pstride,
                                         const HyFold* __restrict__ tab, int nreg, int cols, int n,
                                         u16* __restrict__ o0, u16* __restrict__ o1, int ostride,
                                         float* __restrict__ sc)
{
    const size_t w = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, gpr = cols >> 5;
    const int g = (int)(w % gpr);
    const size_t jr = w / gpr;
    const int ri = (int)(jr % nreg), j = (int)(jr / nreg);
    if (j >= n) return;
    const HyFold f = tab[ri];
    const size_t at = (size_t)j * pstride + (size_t)g * 32 + lane;
    float v = __fadd_rn(__uint_as_float((u32)p0[at] << 16), __uint_as_float((u32)p1[at] << 16));
    if (f.cf) v = __fmul_rn(v, ((const float*)f.cf)[(size_t)g * 32 + lane]);
    u16 hi, lo;
    float down;
    const size_t dst_col = (size_t)f.at + (size_t)g * 32;
    const size_t to = (size_t)j * ostride + dst_col + hy_h2_group(v, lane, hi, lo, down);
    o0[to] = hi;
    o1[to] = lo;
    if (lane == 0) sc[(size_t)j * (ostride >> 5) + (dst_col >> 5)] = down;
}

// Direct f32 -> power-of-two scaled FP16-pair layout (skips bf16-plane split round-trip).
extern "C" __global__ void hy_f32_h2(const float* __restrict__ x, int xstride,
                                     const float* __restrict__ cf, int fields, int cols, int n,
                                     u16* __restrict__ o0, u16* __restrict__ o1, int ostride, int ooff,
                                     float* __restrict__ sc)
{
    const int nf = fields > 0 ? fields : 1;
    const size_t w = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, gpr = cols >> 5;
    const int g = (int)(w % gpr);
    const size_t jf = w / gpr;
    const int fi = (int)(jf % nf), j = (int)(jf / nf);
    if (j >= n) return;
    float v = x[(size_t)j * xstride + (size_t)g * 32 + lane];
    if (fields > 0 && cf) v = __fmul_rn(v, cf[(size_t)fi * cols + (size_t)g * 32 + lane]);
    u16 hi, lo;
    float down;
    const size_t dst_col = (size_t)ooff + (size_t)fi * cols + (size_t)g * 32;
    const size_t to = (size_t)j * ostride + dst_col + hy_h2_group(v, lane, hi, lo, down);
    o0[to] = hi;
    o1[to] = lo;
    if (lane == 0) sc[(size_t)j * (ostride >> 5) + (dst_col >> 5)] = down;
}

// Batched variant of `hy_f32_h2`: processes all `nreg` uniform-width regions from `tab`.
extern "C" __global__ void hy_f32_h2_n(const float* __restrict__ x, int xstride,
                                       const HyFold* __restrict__ tab, int nreg, int cols, int n,
                                       u16* __restrict__ o0, u16* __restrict__ o1, int ostride,
                                       float* __restrict__ sc)
{
    const size_t w = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, gpr = cols >> 5;
    const int g = (int)(w % gpr);
    const size_t jr = w / gpr;
    const int ri = (int)(jr % nreg), j = (int)(jr / nreg);
    if (j >= n) return;
    const HyFold f = tab[ri];
    float v = x[(size_t)j * xstride + (size_t)g * 32 + lane];
    if (f.cf) v = __fmul_rn(v, ((const float*)f.cf)[(size_t)g * 32 + lane]);
    u16 hi, lo;
    float down;
    const size_t dst_col = (size_t)f.at + (size_t)g * 32;
    const size_t to = (size_t)j * ostride + dst_col + hy_h2_group(v, lane, hi, lo, down);
    o0[to] = hi;
    o1[to] = lo;
    if (lane == 0) sc[(size_t)j * (ostride >> 5) + (dst_col >> 5)] = down;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
#define HY84_ROW(lane, i) ((((lane) & 1) | (((lane) >> 4) << 2)) + (((i) & 2) ? 2 : 0))
__device__ __forceinline__ void hy_mma84(float* c, u32 a0, u32 a1, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 hy_i8_h2(u32 u, int h) {
    u32 r;
    asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(__byte_perm(u, 0x64646464u, h ? 0x4342 : 0x4140)), "r"(0xE480E480u));
    return r;
}

template <int NT, int KS>
__device__ __forceinline__ void hy_i8_wmma_body(const HyJob* __restrict__ jobs, int njobs,
                                                const u16* __restrict__ x0, const u16* __restrict__ x1,
                                                const float* __restrict__ sc, int xstride,
                                                int nrows_in, int cols)
{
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
    const int rows = jb.rows, ntile = (rows + 15) >> 4, tile = bid - jb.blk0;
    if (tile >= ntile) return;
    const bool dual = (jb.kind & 0xFF) == 15;
    const int gpr = JOB_COLS(jb, cols) >> 5;
    const int per = (gpr + KS - 1) / KS;
    const int g0 = min(gpr, warp * per), g1 = min(gpr, g0 + per);
    const int qp = (lane >> 2) & 3, qm = (lane & 3) | ((lane >> 4) << 2);
    const int j = qm & 3, cb = lane & 2;
    const int S1 = xstride >> 5;
    const uint4* T = (const uint4*)jb.w + ((qm << 2) | qp);
    const u16* xp = (qm < 4) ? x0 : x1;
    const size_t xoff_a = (size_t)jb.xoff;
    const size_t xoff_b = (size_t)jb.xoff + (dual ? (size_t)cols : 0);
    const int soff_a = jb.xoff >> 5;
    const int soff_b = (jb.xoff >> 5) + (dual ? (cols >> 5) : 0);
    __shared__ float part[KS][NT][16][4];
    float acc[NT][2][4];
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[t][h][i] = 0.0f;
    constexpr int UG = (NT == 1) ? 4 : 1;
    for (int gb = g0; gb < g1; gb += UG) {
        uint4 A[UG];
#pragma unroll
        for (int u = 0; u < UG; u++) {
            const int g = gb + u;
            A[u] = (g < g1) ? T[((size_t)tile * gpr + g) * 32] : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int u = 0; u < UG; u++) {
            const int g = gb + u;
            if (g >= g1) break;
            const u32 ax = A[u].x ^ 0x80808080u, ay = A[u].y ^ 0x80808080u;
            const u32 az = A[u].z ^ 0x80808080u, aw = A[u].w ^ 0x80808080u;
            const u32 h0x = hy_i8_h2(ax, 0), h0y = hy_i8_h2(ay, 0), h0z = hy_i8_h2(az, 0), h0w = hy_i8_h2(aw, 0);
            const u32 h1x = hy_i8_h2(ax, 1), h1y = hy_i8_h2(ay, 1), h1z = hy_i8_h2(az, 1), h1w = hy_i8_h2(aw, 1);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t * 4 >= nrows) break;
                const int jt = t * 4 + j;
                const int ct = t * 4 + cb;
                const uint4 Ba = (jt < nrows) ? *((const uint4*)(xp + xoff_a + (size_t)jt * xstride) + qp + g * 4) : make_uint4(0u, 0u, 0u, 0u);
                const float sa0 = (ct < nrows) ? sc[soff_a + (size_t)ct * S1 + g] : 0.0f;
                const float sa1 = (ct + 1 < nrows) ? sc[soff_a + (size_t)(ct + 1) * S1 + g] : 0.0f;
                {
                    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    hy_mma84(c, h0x, h0y, Ba.x, Ba.y);
                    hy_mma84(c, h0z, h0w, Ba.z, Ba.w);
                    acc[t][0][0] = fmaf(sa0, __fadd_rn(c[0], c[4]), acc[t][0][0]);
                    acc[t][0][1] = fmaf(sa1, __fadd_rn(c[1], c[5]), acc[t][0][1]);
                    acc[t][0][2] = fmaf(sa0, __fadd_rn(c[2], c[6]), acc[t][0][2]);
                    acc[t][0][3] = fmaf(sa1, __fadd_rn(c[3], c[7]), acc[t][0][3]);
                }
                if (dual) {
                    const uint4 Bb = (jt < nrows) ? *((const uint4*)(xp + xoff_b + (size_t)jt * xstride) + qp + g * 4) : make_uint4(0u, 0u, 0u, 0u);
                    const float sb0 = (ct < nrows) ? sc[soff_b + (size_t)ct * S1 + g] : 0.0f;
                    const float sb1 = (ct + 1 < nrows) ? sc[soff_b + (size_t)(ct + 1) * S1 + g] : 0.0f;
                    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    hy_mma84(c, h1x, h1y, Bb.x, Bb.y);
                    hy_mma84(c, h1z, h1w, Bb.z, Bb.w);
                    acc[t][1][0] = fmaf(sb0, __fadd_rn(c[0], c[4]), acc[t][1][0]);
                    acc[t][1][1] = fmaf(sb1, __fadd_rn(c[1], c[5]), acc[t][1][1]);
                    acc[t][1][2] = fmaf(sb0, __fadd_rn(c[2], c[6]), acc[t][1][2]);
                    acc[t][1][3] = fmaf(sb1, __fadd_rn(c[3], c[7]), acc[t][1][3]);
                } else {
                    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    hy_mma84(c, h1x, h1y, Ba.x, Ba.y);
                    hy_mma84(c, h1z, h1w, Ba.z, Ba.w);
                    acc[t][1][0] = fmaf(sa0, __fadd_rn(c[0], c[4]), acc[t][1][0]);
                    acc[t][1][1] = fmaf(sa1, __fadd_rn(c[1], c[5]), acc[t][1][1]);
                    acc[t][1][2] = fmaf(sa0, __fadd_rn(c[2], c[6]), acc[t][1][2]);
                    acc[t][1][3] = fmaf(sa1, __fadd_rn(c[3], c[7]), acc[t][1][3]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float v = acc[t][h][i];
                v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 4));
                v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 8));
                if (qp == 0) part[warp][t][h * 8 + HY84_ROW(lane, i)][cb + (i & 1)] = v;
            }
    __syncthreads();
    const float* rs = (const float*)jb.aux1;
    if (jb.kind & 0x100) {
        u16* q0 = (u16*)jb.y;
        u16* q1 = (u16*)jb.res;
        for (int o = tid; o < NT * 32; o += blockDim.x) {
            const int jj = o & 3, gd = (o >> 2) & 7, t = o >> 5;
            const int jrow = t * 4 + jj;
            const int r = tile * 8 + gd;
            if (jrow >= nrows || 2 * r >= rows) continue;
            float g = part[0][t][gd][jj], u = part[0][t][gd + 8][jj];
#pragma unroll
            for (int k = 1; k < KS; k++) {
                g = __fadd_rn(g, part[k][t][gd][jj]);
                u = __fadd_rn(u, part[k][t][gd + 8][jj]);
            }
            g = __fmul_rn(g, rs[tile * 16 + gd]);
            u = __fmul_rn(u, rs[tile * 16 + gd + 8]);
            float v;
            if (jb.kind & 0x2000) {
                const float cu = __int_as_float(jb.pad0);
                v = __fmul_rn(__fmul_rn(jb.lim * tanhf(g / jb.lim), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)))), cu * tanhf(u / cu));
            } else {
                if (jb.lim > 0.0f) {
                    g = fminf(g, jb.lim);
                    u = fminf(fmaxf(u, -jb.lim), jb.lim);
                }
                const bool oai = (jb.kind & 0x1000) != 0;
                const float act = (jb.kind & 0x200) ? gelu_t(g) : (jb.kind & 0x400) ? gelu_e(g)
                    : __fdiv_rn(g, __fadd_rn(1.0f, expf(oai ? -1.702f * g : -g)));
                v = __fmul_rn(act, oai ? __fadd_rn(u, 1.0f) : u);
            }
            const size_t at = (size_t)jrow * jb.ystride + r;
            if (jb.ocf) put_under(q0, q1, at, v, ((const float*)jb.ocf)[r]);
            else put3(q0, q1, q1, at, v);
        }
        return;
    }
    for (int o = tid; o < NT * 64; o += blockDim.x) {
        const int jj = o & 3, rl = (o >> 2) & 15, t = o >> 6;
        const int jrow = t * 4 + jj;
        const int r = tile * 16 + rl;
        if (jrow >= nrows || r >= rows) continue;
        float v = part[0][t][rl][jj];
#pragma unroll
        for (int k = 1; k < KS; k++) v = __fadd_rn(v, part[k][t][rl][jj]);
        v = __fmul_rn(v, rs[r]);
        const size_t at = (size_t)jrow * jb.ystride + r;
        if (put_as(jb, at, r, v)) continue;
        float* y = (float*)jb.y;
        const float* res = (const float*)jb.res;
        y[at] = res ? __fadd_rn(res[at], v) : v;
    }
}
#define HY_I8_WMMA(NT, KS)                                                                                      \
    extern "C" __global__ void __launch_bounds__(32 * KS) hy_i8_wmma_##NT##_1_##KS(                             \
        const HyJob* __restrict__ jobs, int njobs, const u16* __restrict__ x0, const u16* __restrict__ x1,      \
        const float* __restrict__ sc, int xstride, int n, int cols)                                             \
    {                                                                                                           \
        hy_i8_wmma_body<NT, KS>(jobs, njobs, x0, x1, sc, xstride, n, cols);                                     \
    }
#else
#define HY_I8_WMMA(NT, KS)                                                                                      \
    extern "C" __global__ void hy_i8_wmma_##NT##_1_##KS(                                                        \
        const HyJob*, int, const u16*, const u16*, const float*, int, int, int) {}
#endif
HY_I8_WMMA(1, 8) HY_I8_WMMA(1, 16)
HY_I8_WMMA(2, 8) HY_I8_WMMA(2, 16)
HY_I8_WMMA(4, 8) HY_I8_WMMA(4, 16)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
// Specialized single-row (n == 1) Volta WMMA kernel: UG = 4 loads in flight,
// only j == 0 / cb == 0 active, 4 live accumulator floats per thread, 512 B smem (KS = 8).
template <int KS, bool DUAL>
__device__ __forceinline__ void hy_i8_wmma_n1_loop(const uint4* __restrict__ T, int tile, int gpr, int g0, int g1,
                                                   int qp, const u16* __restrict__ xp, const float* __restrict__ sc,
                                                   size_t xoff_a, size_t xoff_b, int soff_a, int soff_b,
                                                   int j, int cb, float acc[2][2])
{
    constexpr int UG = 4;
    for (int gb = g0; gb < g1; gb += UG) {
        uint4 A[UG];
#pragma unroll
        for (int u = 0; u < UG; u++) {
            const int g = gb + u;
            A[u] = (g < g1) ? T[((size_t)tile * gpr + g) * 32] : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int u = 0; u < UG; u++) {
            const int g = gb + u;
            if (g >= g1) break;
            const u32 ax = A[u].x ^ 0x80808080u, ay = A[u].y ^ 0x80808080u;
            const u32 az = A[u].z ^ 0x80808080u, aw = A[u].w ^ 0x80808080u;
            const u32 h0x = hy_i8_h2(ax, 0), h0y = hy_i8_h2(ay, 0), h0z = hy_i8_h2(az, 0), h0w = hy_i8_h2(aw, 0);
            const u32 h1x = hy_i8_h2(ax, 1), h1y = hy_i8_h2(ay, 1), h1z = hy_i8_h2(az, 1), h1w = hy_i8_h2(aw, 1);
            const uint4 Ba = (j == 0) ? *((const uint4*)(xp + xoff_a) + qp + g * 4) : make_uint4(0u, 0u, 0u, 0u);
            const float sa0 = (cb == 0) ? sc[soff_a + g] : 0.0f;
            {
                float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                hy_mma84(c, h0x, h0y, Ba.x, Ba.y);
                hy_mma84(c, h0z, h0w, Ba.z, Ba.w);
                acc[0][0] = fmaf(sa0, __fadd_rn(c[0], c[4]), acc[0][0]);
                acc[0][1] = fmaf(sa0, __fadd_rn(c[2], c[6]), acc[0][1]);
            }
            if constexpr (DUAL) {
                const uint4 Bb = (j == 0) ? *((const uint4*)(xp + xoff_b) + qp + g * 4) : make_uint4(0u, 0u, 0u, 0u);
                const float sb0 = (cb == 0) ? sc[soff_b + g] : 0.0f;
                float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                hy_mma84(c, h1x, h1y, Bb.x, Bb.y);
                hy_mma84(c, h1z, h1w, Bb.z, Bb.w);
                acc[1][0] = fmaf(sb0, __fadd_rn(c[0], c[4]), acc[1][0]);
                acc[1][1] = fmaf(sb0, __fadd_rn(c[2], c[6]), acc[1][1]);
            } else {
                float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                hy_mma84(c, h1x, h1y, Ba.x, Ba.y);
                hy_mma84(c, h1z, h1w, Ba.z, Ba.w);
                acc[1][0] = fmaf(sa0, __fadd_rn(c[0], c[4]), acc[1][0]);
                acc[1][1] = fmaf(sa0, __fadd_rn(c[2], c[6]), acc[1][1]);
            }
        }
    }
}

template <int KS>
__device__ __forceinline__ void hy_i8_wmma_n1_body(const HyJob* __restrict__ jobs, int njobs,
                                                   const u16* __restrict__ x0, const u16* __restrict__ x1,
                                                   const float* __restrict__ sc, int cols)
{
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
    const int rows = jb.rows, ntile = (rows + 15) >> 4, tile = bid - jb.blk0;
    if (tile >= ntile) return;
    const bool dual = (jb.kind & 0xFF) == 15;
    const int gpr = JOB_COLS(jb, cols) >> 5;
    const int per = (gpr + KS - 1) / KS;
    const int g0 = min(gpr, warp * per), g1 = min(gpr, g0 + per);
    const int qp = (lane >> 2) & 3, qm = (lane & 3) | ((lane >> 4) << 2);
    const int j = qm & 3, cb = lane & 2;
    const uint4* T = (const uint4*)jb.w + ((qm << 2) | qp);
    const u16* xp = (qm < 4) ? x0 : x1;
    const size_t xoff_a = (size_t)jb.xoff;
    const size_t xoff_b = (size_t)jb.xoff + (dual ? (size_t)cols : 0);
    const int soff_a = jb.xoff >> 5;
    const int soff_b = (jb.xoff >> 5) + (dual ? (cols >> 5) : 0);
    __shared__ float part[KS][16];
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    if (dual) {
        hy_i8_wmma_n1_loop<KS, true>(T, tile, gpr, g0, g1, qp, xp, sc, xoff_a, xoff_b, soff_a, soff_b, j, cb, acc);
    } else {
        hy_i8_wmma_n1_loop<KS, false>(T, tile, gpr, g0, g1, qp, xp, sc, xoff_a, xoff_b, soff_a, soff_b, j, cb, acc);
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int ii = 0; ii < 2; ii++) {
            float v = acc[h][ii];
            v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 8));
            if (qp == 0 && cb == 0) part[warp][h * 8 + HY84_ROW(lane, ii * 2)] = v;
        }
    }
    __syncthreads();
    const float* rs = (const float*)jb.aux1;
    if (jb.kind & 0x100) {
        if (tid < 8) {
            const int gd = tid;
            const int r = tile * 8 + gd;
            if (2 * r < rows) {
                float g = part[0][gd], u = part[0][gd + 8];
#pragma unroll
                for (int k = 1; k < KS; k++) {
                    g = __fadd_rn(g, part[k][gd]);
                    u = __fadd_rn(u, part[k][gd + 8]);
                }
                g = __fmul_rn(g, rs[tile * 16 + gd]);
                u = __fmul_rn(u, rs[tile * 16 + gd + 8]);
                float v;
                if (jb.kind & 0x2000) {
                    const float cu = __int_as_float(jb.pad0);
                    v = __fmul_rn(__fmul_rn(jb.lim * tanhf(g / jb.lim), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)))), cu * tanhf(u / cu));
                } else {
                    if (jb.lim > 0.0f) {
                        g = fminf(g, jb.lim);
                        u = fminf(fmaxf(u, -jb.lim), jb.lim);
                    }
                    const bool oai = (jb.kind & 0x1000) != 0;
                    const float act = (jb.kind & 0x200) ? gelu_t(g) : (jb.kind & 0x400) ? gelu_e(g)
                        : __fdiv_rn(g, __fadd_rn(1.0f, expf(oai ? -1.702f * g : -g)));
                    v = __fmul_rn(act, oai ? __fadd_rn(u, 1.0f) : u);
                }
                u16* q0 = (u16*)jb.y;
                u16* q1 = (u16*)jb.res;
                if (jb.ocf) put_under(q0, q1, r, v, ((const float*)jb.ocf)[r]);
                else put3(q0, q1, q1, r, v);
            }
        }
        return;
    }
    if (tid < 16) {
        const int rl = tid;
        const int r = tile * 16 + rl;
        if (r < rows) {
            float v = part[0][rl];
#pragma unroll
            for (int k = 1; k < KS; k++) v = __fadd_rn(v, part[k][rl]);
            v = __fmul_rn(v, rs[r]);
            if (!put_as(jb, r, r, v)) {
                float* y = (float*)jb.y;
                const float* res = (const float*)jb.res;
                y[r] = res ? __fadd_rn(res[r], v) : v;
            }
        }
    }
}
#define HY_I8_WMMA_N1(KS)                                                                                       \
    extern "C" __global__ void __launch_bounds__(32 * KS) hy_i8_wmma_n1_1_##KS(                                 \
        const HyJob* __restrict__ jobs, int njobs, const u16* __restrict__ x0, const u16* __restrict__ x1,      \
        const float* __restrict__ sc, int cols)                                                                 \
    {                                                                                                           \
        hy_i8_wmma_n1_body<KS>(jobs, njobs, x0, x1, sc, cols);                                                  \
    }
#else
#define HY_I8_WMMA_N1(KS)                                                                                       \
    extern "C" __global__ void hy_i8_wmma_n1_1_##KS(                                                            \
        const HyJob*, int, const u16*, const u16*, const float*, int) {}
#endif
HY_I8_WMMA_N1(8) HY_I8_WMMA_N1(16)


// ---- Single-plane power-of-two scaled FP16 WMMA (`hy_field_h1` + `hy_i8_wmma1_*`):
// 8 input rows per m8n8k4 wave (NT=1: 1..8 rows, NT=2: 9..16 rows), half the B traffic
// and half the tensor-core instructions of the 22-bit hi+lo path. ----
__device__ __forceinline__ int hy_h1_group(float v, int lane, u16& hi, float& down)
{
    u32 m = __float_as_uint(v) & 0x7F800000u;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(FULL, m, o));
    const u32 E = m >> 23;
    const bool some = E >= 16u && E < 255u;
    hi = f2h(__fmul_rn(v, some ? __uint_as_float((268u - E) << 23) : 0.0f));
    down = some ? __uint_as_float((E - 14u) << 23) : 0.0f;
    const int kp = lane >> 1;
    return ((kp & 3) << 2 | (kp >> 2)) << 1 | (lane & 1);
}

extern "C" __global__ void hy_field_h1(const u16* __restrict__ p0, const u16* __restrict__ p1, int pstride,
                                       const float* __restrict__ cf, int fields, int cols, int n,
                                       u16* __restrict__ o0, int ostride, int ooff,
                                       float* __restrict__ sc)
{
    const int nf = fields > 0 ? fields : 1;
    const size_t w = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, gpr = cols >> 5;
    const int g = (int)(w % gpr);
    const size_t jf = w / gpr;
    const int fi = (int)(jf % nf), j = (int)(jf / nf);
    if (j >= n) return;
    const size_t at = (size_t)j * pstride + (size_t)g * 32 + lane;
    float v = __fadd_rn(__uint_as_float((u32)p0[at] << 16), __uint_as_float((u32)p1[at] << 16));
    if (fields > 0 && cf) v = __fmul_rn(v, cf[(size_t)fi * cols + (size_t)g * 32 + lane]);
    u16 hi;
    float down;
    const size_t dst_col = (size_t)ooff + (size_t)fi * cols + (size_t)g * 32;
    const size_t to = (size_t)j * ostride + dst_col + hy_h1_group(v, lane, hi, down);
    o0[to] = hi;
    if (lane == 0) sc[(size_t)j * (ostride >> 5) + (dst_col >> 5)] = down;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
template <int NT, int KS>
__device__ __forceinline__ void hy_i8_wmma1_body(const HyJob* __restrict__ jobs, int njobs,
                                                 const u16* __restrict__ x0,
                                                 const float* __restrict__ sc, int xstride,
                                                 int nrows_in, int cols)
{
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
    const int rows = jb.rows, ntile = (rows + 15) >> 4, tile = bid - jb.blk0;
    if (tile >= ntile) return;
    const bool dual = (jb.kind & 0xFF) == 15;
    const int gpr = JOB_COLS(jb, cols) >> 5;
    const int per = (gpr + KS - 1) / KS;
    const int g0 = min(gpr, warp * per), g1 = min(gpr, g0 + per);
    const int qp = (lane >> 2) & 3, qm = (lane & 3) | ((lane >> 4) << 2);
    const int cb = lane & 2;
    const int S1 = xstride >> 5;
    const uint4* T = (const uint4*)jb.w + ((qm << 2) | qp);
    const size_t xoff_a = (size_t)jb.xoff;
    const size_t xoff_b = (size_t)jb.xoff + (dual ? (size_t)cols : 0);
    const int soff_a = jb.xoff >> 5;
    const int soff_b = (jb.xoff >> 5) + (dual ? (cols >> 5) : 0);
    __shared__ float part[KS][NT][16][8];
    float acc[NT][2][8];
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int i = 0; i < 8; i++) acc[t][h][i] = 0.0f;
    constexpr int UG = 2;
    for (int gb = g0; gb < g1; gb += UG) {
        uint4 A[UG];
#pragma unroll
        for (int u = 0; u < UG; u++) {
            const int g = gb + u;
            A[u] = (g < g1) ? T[((size_t)tile * gpr + g) * 32] : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int u = 0; u < UG; u++) {
            const int g = gb + u;
            if (g >= g1) break;
            const u32 ax = A[u].x ^ 0x80808080u, ay = A[u].y ^ 0x80808080u;
            const u32 az = A[u].z ^ 0x80808080u, aw = A[u].w ^ 0x80808080u;
            const u32 h0x = hy_i8_h2(ax, 0), h0y = hy_i8_h2(ay, 0), h0z = hy_i8_h2(az, 0), h0w = hy_i8_h2(aw, 0);
            const u32 h1x = hy_i8_h2(ax, 1), h1y = hy_i8_h2(ay, 1), h1z = hy_i8_h2(az, 1), h1w = hy_i8_h2(aw, 1);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t * 8 >= nrows) break;
                const int jt = t * 8 + qm;
                const int ct = t * 8 + cb;
                const uint4 Ba = (jt < nrows) ? *((const uint4*)(x0 + xoff_a + (size_t)jt * xstride) + qp + g * 4) : make_uint4(0u, 0u, 0u, 0u);
                const float sa0 = (ct < nrows) ? sc[soff_a + (size_t)ct * S1 + g] : 0.0f;
                const float sa1 = (ct + 1 < nrows) ? sc[soff_a + (size_t)(ct + 1) * S1 + g] : 0.0f;
                const float sa4 = (ct + 4 < nrows) ? sc[soff_a + (size_t)(ct + 4) * S1 + g] : 0.0f;
                const float sa5 = (ct + 5 < nrows) ? sc[soff_a + (size_t)(ct + 5) * S1 + g] : 0.0f;
                uint4 Bb = Ba;
                float sb0 = sa0, sb1 = sa1, sb4 = sa4, sb5 = sa5;
                if (dual) {
                    Bb = (jt < nrows) ? *((const uint4*)(x0 + xoff_b + (size_t)jt * xstride) + qp + g * 4) : make_uint4(0u, 0u, 0u, 0u);
                    sb0 = (ct < nrows) ? sc[soff_b + (size_t)ct * S1 + g] : 0.0f;
                    sb1 = (ct + 1 < nrows) ? sc[soff_b + (size_t)(ct + 1) * S1 + g] : 0.0f;
                    sb4 = (ct + 4 < nrows) ? sc[soff_b + (size_t)(ct + 4) * S1 + g] : 0.0f;
                    sb5 = (ct + 5 < nrows) ? sc[soff_b + (size_t)(ct + 5) * S1 + g] : 0.0f;
                }
                {
                    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    hy_mma84(c, h0x, h0y, Ba.x, Ba.y);
                    hy_mma84(c, h0z, h0w, Ba.z, Ba.w);
                    acc[t][0][0] = fmaf(sa0, c[0], acc[t][0][0]);
                    acc[t][0][1] = fmaf(sa1, c[1], acc[t][0][1]);
                    acc[t][0][2] = fmaf(sa0, c[2], acc[t][0][2]);
                    acc[t][0][3] = fmaf(sa1, c[3], acc[t][0][3]);
                    acc[t][0][4] = fmaf(sa4, c[4], acc[t][0][4]);
                    acc[t][0][5] = fmaf(sa5, c[5], acc[t][0][5]);
                    acc[t][0][6] = fmaf(sa4, c[6], acc[t][0][6]);
                    acc[t][0][7] = fmaf(sa5, c[7], acc[t][0][7]);
                }
                {
                    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    hy_mma84(c, h1x, h1y, Bb.x, Bb.y);
                    hy_mma84(c, h1z, h1w, Bb.z, Bb.w);
                    acc[t][1][0] = fmaf(sb0, c[0], acc[t][1][0]);
                    acc[t][1][1] = fmaf(sb1, c[1], acc[t][1][1]);
                    acc[t][1][2] = fmaf(sb0, c[2], acc[t][1][2]);
                    acc[t][1][3] = fmaf(sb1, c[3], acc[t][1][3]);
                    acc[t][1][4] = fmaf(sb4, c[4], acc[t][1][4]);
                    acc[t][1][5] = fmaf(sb5, c[5], acc[t][1][5]);
                    acc[t][1][6] = fmaf(sb4, c[6], acc[t][1][6]);
                    acc[t][1][7] = fmaf(sb5, c[7], acc[t][1][7]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float v = acc[t][h][i];
                v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 4));
                v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 8));
                if (qp == 0) part[warp][t][h * 8 + HY84_ROW(lane, i)][cb + (i & 1) + ((i & 4) ? 4 : 0)] = v;
            }
    __syncthreads();
    const float* rs = (const float*)jb.aux1;
    if (jb.kind & 0x100) {
        u16* q0 = (u16*)jb.y;
        u16* q1 = (u16*)jb.res;
        for (int o = tid; o < NT * 64; o += blockDim.x) {
            const int jj = o & 7, gd = (o >> 3) & 7, t = o >> 6;
            const int jrow = t * 8 + jj;
            const int r = tile * 8 + gd;
            if (jrow >= nrows || 2 * r >= rows) continue;
            float g = part[0][t][gd][jj], u = part[0][t][gd + 8][jj];
#pragma unroll
            for (int k = 1; k < KS; k++) {
                g = __fadd_rn(g, part[k][t][gd][jj]);
                u = __fadd_rn(u, part[k][t][gd + 8][jj]);
            }
            g = __fmul_rn(g, rs[tile * 16 + gd]);
            u = __fmul_rn(u, rs[tile * 16 + gd + 8]);
            float v;
            if (jb.kind & 0x2000) {
                const float cu = __int_as_float(jb.pad0);
                v = __fmul_rn(__fmul_rn(jb.lim * tanhf(g / jb.lim), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)))), cu * tanhf(u / cu));
            } else {
                if (jb.lim > 0.0f) {
                    g = fminf(g, jb.lim);
                    u = fminf(fmaxf(u, -jb.lim), jb.lim);
                }
                const bool oai = (jb.kind & 0x1000) != 0;
                const float act = (jb.kind & 0x200) ? gelu_t(g) : (jb.kind & 0x400) ? gelu_e(g)
                    : __fdiv_rn(g, __fadd_rn(1.0f, expf(oai ? -1.702f * g : -g)));
                v = __fmul_rn(act, oai ? __fadd_rn(u, 1.0f) : u);
            }
            const size_t at = (size_t)jrow * jb.ystride + r;
            if (jb.ocf) put_under(q0, q1, at, v, ((const float*)jb.ocf)[r]);
            else put3(q0, q1, q1, at, v);
        }
        return;
    }
    for (int o = tid; o < NT * 128; o += blockDim.x) {
        const int jj = o & 7, rl = (o >> 3) & 15, t = o >> 7;
        const int jrow = t * 8 + jj;
        const int r = tile * 16 + rl;
        if (jrow >= nrows || r >= rows) continue;
        float v = part[0][t][rl][jj];
#pragma unroll
        for (int k = 1; k < KS; k++) v = __fadd_rn(v, part[k][t][rl][jj]);
        v = __fmul_rn(v, rs[r]);
        const size_t at = (size_t)jrow * jb.ystride + r;
        if (put_as(jb, at, r, v)) continue;
        float* y = (float*)jb.y;
        const float* res = (const float*)jb.res;
        y[at] = res ? __fadd_rn(res[at], v) : v;
    }
}
#define HY_I8_WMMA1(NT, KS)                                                                                     \
    extern "C" __global__ void __launch_bounds__(32 * KS) hy_i8_wmma1_##NT##_1_##KS(                            \
        const HyJob* __restrict__ jobs, int njobs, const u16* __restrict__ x0,                                  \
        const float* __restrict__ sc, int xstride, int n, int cols)                                             \
    {                                                                                                           \
        hy_i8_wmma1_body<NT, KS>(jobs, njobs, x0, sc, xstride, n, cols);                                        \
    }
#else
#define HY_I8_WMMA1(NT, KS)                                                                                     \
    extern "C" __global__ void hy_i8_wmma1_##NT##_1_##KS(                                                       \
        const HyJob*, int, const u16*, const float*, int, int, int) {}
#endif
HY_I8_WMMA1(1, 8) HY_I8_WMMA1(1, 16)
HY_I8_WMMA1(2, 8) HY_I8_WMMA1(2, 16)

// ---- integer tiles (`hy_mmi_*`): the tile matvec on the int8 tensor cores (Ampere and later) ----
//
// A bf16 launch spends two `m16n8k16` a group on four input rows (two planes a row, 16 columns an instruction).
// `m16n8k32` over bytes takes a group's 32 columns at once, so the same four rows cost one: a window of 16 rows is
// then bound by the weights' read, as a decode row is. The input rows come as block floating point: a group's 32
// values share a power of two and are 15-bit integers x = 256 hi + lo (two signed bytes), within 2^-15 of the
// group's largest. Weights stay in their repacked words (a nibble or a two-bit code as an unsigned byte); their zero
// point z leaves through the group's sum of x, in the constant that also turns the integer into a float: with
// M = 1.5 * 2^(23+e), bits(M) + v is the float M + v 2^e for |v| <= 2^22, and 32 * 8 * 2^14 = 2^22. A group's
// product is therefore exact, and an output is the same in a window of any size.
struct HyI2 { int s; u32 m; };  // the group's sum of x, and bits(M)

// Rows [n][pstride] of planes p0 + p1, under `fields` column fields of width `cols` (0: as they are), as the B
// fragments the tiles read: o [n tile of 4 rows][ostride / 32 groups][32 lanes] of two words, one line of 256 bytes a
// load, and sc [n tile][group][4 rows]. Lane 4 gid + tig holds plane gid & 1 (0 hi, 1 lo) of the tile's row gid / 2;
// the four bytes of its word `step` are columns 16 step + 2 tig + {0, 8, 1, 9}, the order a repacked word's nibbles
// have. A warp takes one group of one row.
extern "C" __global__ void hy_field_i2(const u16* __restrict__ p0, const u16* __restrict__ p1, int pstride,
                                       const float* __restrict__ cf, int fields, int cols, int n, signed char* __restrict__ o,
                                       int ostride, int ooff, HyI2* __restrict__ sc)
{
    PDL_PRO();
    const int nf = fields > 0 ? fields : 1;
    const size_t w = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, gpr = cols >> 5;
    const int g = (int)(w % gpr);
    const size_t jf = w / gpr;
    const int fi = (int)(jf % nf), j = (int)(jf / nf);
    if (j >= n) return;
    const size_t at = (size_t)j * pstride + (size_t)g * 32 + lane;
    float v = __fadd_rn(bf2f(p0[at]), bf2f(p1[at]));
    if (fields > 0 && cf) v = __fmul_rn(v, cf[(size_t)fi * cols + (size_t)g * 32 + lane]);
    u32 m = __float_as_uint(v) & 0x7F800000u;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(FULL, m, o));
    // the group's largest exponent E: |v| < 2^(E - 126), x = v 2^(140 - E) in +-2^14; a group past the range is NaN
    const u32 E = m >> 23;
    const bool some = E >= 16u && E < 240u;
    const int x = some ? __float2int_rn(__fmul_rn(v, __uint_as_float((267u - E) << 23))) : 0;
    int sum = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(FULL, sum, o);
    const int lo = (int)(signed char)(x & 0xFF), hi = (x - lo) >> 8;
    const int step = lane >> 4, kk = lane & 15;
    const size_t grp = (size_t)(j >> 2) * (ostride >> 5) + ((ooff + fi * cols) >> 5) + g;
    const size_t to = (grp * 32 + (j & 3) * 8 + ((kk & 7) >> 1)) * 8 + step * 4 + (((kk & 1) << 1) | (kk >> 3));
    o[to] = (signed char)hi;
    o[to + 32] = (signed char)lo;
    if (lane == 0) {
        HyI2 q;
        q.s = sum;
        q.m = E >= 240u ? 0x7FC00000u : (((some ? E : 16u) + 10u) << 23) | 0x00400000u;
        sc[grp * 4 + (j & 3)] = q;
    }
}

// c = i + the products: hi in c[0], c[2] (rows gid, gid + 8), lo in c[1], c[3]. What the sums start from (the zero
// point's bias and the float's bits) costs nothing here.
__device__ __forceinline__ void mma16832(int* c, const u32* a, uint2 b, bool sgn, const u32* i)
{
#if __CUDA_ARCH__ >= 800
    if (sgn)
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
            : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(i[0]), "r"(i[1]), "r"(i[2]), "r"(i[3]));
    else
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
            : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(i[0]), "r"(i[1]), "r"(i[2]), "r"(i[3]));
#endif
}
// v in a register of its own: equal values given to one `mma` are otherwise copied together before each of its calls.
__device__ __forceinline__ u32 own(u32 v)
{
    u32 r;
    asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(v));
    return r;
}

// `mmp_body`'s tiles, TB a block, over the rows `hy_field_i2` made. KD as there: 6 q4tp, 1 q2tp (either form), 5 int8
// (kind 15: a pair's up rows take their own field's rows, `cols` on). A window's rows weigh more than the weights they
// meet (16 rows: 1 KB a group against a tile's 144 bytes of q2tp), so the block's tiles share one read of them.
// A row's groups are summed in MMI_KS spans, one a warp, in every variant: the order of the additions, and so the bits of
// an output, do not depend on the window. (Three: a warp of four tiles and sixteen rows has 140 registers and more, and
// blocks of 96 threads fill the register file best with them: 0.40 ms against 0.64 with four warps, 0.82 with eight. Four
// on Blackwell, whose best variants are smaller: 70 SMs share a matrix's tiles.)
template <int NT, int TB, int KS, int KD>
__device__ __forceinline__ void mmi_body(const HyJob* __restrict__ jobs, int njobs, const uint2* __restrict__ x,
                                         const HyI2* __restrict__ sc, int xstride, int nrows_in, int cols)
{
    const int bid = (int)blockIdx.x;
    __shared__ float part[KS][TB][NT][32][2];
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
    const int rows = jb.rows, ntile = (rows + 15) >> 4, tile0 = (bid - jb.blk0) * TB;
    if (rows <= 0 || tile0 >= ntile) return;
    const int nrows = jb.nr > 0 ? min(nrows_in, jb.nr) : nrows_in;
    const int gid = lane >> 2, tig = lane & 3;
    const bool dual = KD == 5 && (jb.kind & 0xFF) == 15;
    const bool q2a = KD == 1 && (jb.kind & 0xFF) == 9;
    // the weights' zero point (q2tp's mid-rise 1.5 with the half in its scale: 2c - 3, its codes read as 2c)
    const int zp = KD == 6 ? 8 : KD == 1 ? (q2a ? 1 : 3) : 0;
    // every scale a row's groups may have, by their codes (int8: the row's one)
    __shared__ __align__(128) float scl[TB][16][KD == 5 ? 1 : 32];
    float si[TB][2];
    if (KD == 5) {
#pragma unroll
        for (int b = 0; b < TB; b++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int rr = (tile0 + b) * 16 + gid + 8 * h;
                si[b][h] = rr >= rows ? 0.0f : ((const float*)jb.aux1)[rr];
            }
    } else {
        for (int i = tid; i < TB * 16 * 32; i += blockDim.x) {
            const int rr = tile0 * 16 + (i >> 5), c = i & 31;
            const float2 l = rr >= rows ? make_float2(0.0f, 0.0f) : ((const float2*)jb.aux1)[rr];
            float v;
            if (KD == 6) v = exp2f(fmaf((float)c, l.y, l.x));
            else v = c ? (q2a ? 1.0f : 0.5f) * exp2f(fmaf((float)(c - 1), l.y, l.x)) : 0.0f;
            scl[i >> 9][(i >> 5) & 15][c] = v;
        }
        __syncthreads();
    }
    const int gpr = JOB_COLS(jb, cols) >> 5;
    const int per = (gpr + KS - 1) / KS;
    const int g0 = min(gpr, warp * per), g1 = min(gpr, g0 + per);
    float acc[TB][NT][2];
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
        for (int t = 0; t < NT; t++) acc[b][t][0] = acc[b][t][1] = 0.0f;
    const int xg = xstride >> 5, xo = jb.xoff >> 5, up = cols >> 5;
    constexpr int NW = KD == 5 ? 4 : KD == 6 ? 2 : 1;
    const u32* wp[TB];
    const u8* cp[TB];
#ifdef CC5
    const int cat = (10 * gid) >> 3, csa = 6 + ((10 * gid) & 7), csb = csa + 5;
#else
    const int cat = gid;
#endif
    // (CC5) where a code's scale lies in `scl`: the row's part (a multiple of 128 bytes), and four times the code
    u32 sat[TB];
#pragma unroll
    for (int b = 0; b < TB; b++) {
        const size_t tg = (size_t)min(tile0 + b, ntile - 1) * gpr + g0;
        wp[b] = (const u32*)jb.w + (tg * 32 + lane) * NW;
        cp[b] = (const u8*)jb.aux0 + tg * CCB + cat;
        sat[b] = (u32)(b * 16 + gid) * 128u;
    }
    // a group: its words of every tile and the rows' fragments are read before any of them is used. (Rows past the
    // window: what the buffer holds there; `mmp_out` leaves them. Two or four groups read ahead: no faster, 3060 or
    // Blackwell.)
    for (int g = g0; g < g1; g++) {
        u32 W[TB][NW];
        u32 ca[TB], cb[TB];
#pragma unroll
        for (int b = 0; b < TB; b++) {
            if (KD == 5) {
                const uint4 X = *(const uint4*)wp[b];
                W[b][0] = X.x, W[b][NW > 1 ? 1 : 0] = X.y, W[b][NW > 2 ? 2 : 0] = X.z, W[b][NW > 3 ? 3 : 0] = X.w;
            } else if (KD == 6) {
                const uint2 X = *(const uint2*)wp[b];
                W[b][0] = X.x, W[b][NW > 1 ? 1 : 0] = X.y;
            } else {
                W[b][0] = *wp[b];
            }
            wp[b] += 32 * NW;
            if (KD != 5) {
#ifdef CC5
                const u32 v = __byte_perm((u32)cp[b][0], (u32)cp[b][1], 0x3401);
                ca[b] = ((v >> csa) & 0x7Cu) | sat[b], cb[b] = ((v >> csb) & 0x7Cu) | sat[b];
#else
                ca[b] = cp[b][0], cb[b] = cp[b][8];
#endif
                cp[b] += CCB;
            }
        }
        uint2 bx[NT], bx2[NT];
        // the sums' starts: the float constant's bits, less the zero point's share
        u32 in[NT][4], in2[NT][4], m[NT], m2[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const size_t at = (size_t)t * xg + xo + g;
            bx[t] = x[at * 32 + lane];
            const HyI2 q = sc[at * 4 + tig];
            m[t] = q.m;
            // int8: 128 * 32 * 2^14 passes 2^22, so hi and lo go through their own constants (hi's 2^8 up)
            in[t][0] = own(KD == 5 ? q.m + (8u << 23) : 0u), in[t][1] = own(KD == 5 ? q.m : q.m - (u32)(zp * q.s));
            in[t][2] = own(in[t][0]), in[t][3] = own(in[t][1]);
            if (dual) {
                bx2[t] = x[(at + up) * 32 + lane];
                m2[t] = sc[(at + up) * 4 + tig].m;
                in2[t][0] = own(m2[t] + (8u << 23)), in2[t][1] = own(m2[t]), in2[t][2] = own(in2[t][0]), in2[t][3] = own(m2[t]);
            }
        }
#pragma unroll
        for (int b = 0; b < TB; b++) {
            u32 a[4];
            if (KD == 6) {
                a[0] = W[b][0] & 0x0F0F0F0Fu, a[1] = (W[b][0] >> 4) & 0x0F0F0F0Fu;
                a[2] = W[b][NW > 1 ? 1 : 0] & 0x0F0F0F0Fu, a[3] = (W[b][NW > 1 ? 1 : 0] >> 4) & 0x0F0F0F0Fu;
            } else if (KD == 1) {
                // the codes twice over, 2c (the affine form: c): bits 0, 4, 16, 20 of the word are row gid's columns
                // 16 s + .., bits 2, 6, 18, 22 row gid + 8's, the odd bytes the later columns'
                const u32 w = W[b][0], l = q2a ? w : w << 1, h = q2a ? w >> 4 : w >> 3;
                const u32 e = __byte_perm(l, h, 0x6240), o = __byte_perm(l, h, 0x7351), k = q2a ? 0x03030303u : 0x06060606u;
                a[0] = e & k, a[1] = (e >> 2) & k, a[2] = o & k, a[3] = (o >> 2) & k;
            } else {
                const u32 w1 = W[b][NW > 1 ? 1 : 0], w2 = W[b][NW > 2 ? 2 : 0], w3 = W[b][NW > 3 ? 3 : 0];
                a[0] = __byte_perm(W[b][0], w1, 0x5140), a[1] = __byte_perm(W[b][0], w1, 0x7362);
                a[2] = __byte_perm(w2, w3, 0x5140), a[3] = __byte_perm(w2, w3, 0x7362);
            }
#ifdef CC5
            const float sa = KD == 5 ? si[b][0] : *(const float*)((const char*)scl + (KD == 5 ? 0u : ca[b]));
            const float sb = KD == 5 ? si[b][1] : *(const float*)((const char*)scl + (KD == 5 ? 0u : cb[b] + 8u * 128u));
#else
            const float sa = KD == 5 ? si[b][0] : scl[b][gid][KD == 5 ? 0 : ca[b]], sb = KD == 5 ? si[b][1] : scl[b][gid + 8][KD == 5 ? 0 : cb[b]];
#endif
#pragma unroll
            for (int t = 0; t < NT; t++) {
                int c[4];
                mma16832(c, a, bx[t], KD == 5, in[t]);
                const float M = __uint_as_float(m[t]);
                if (KD == 5) {
                    const float Mh = __uint_as_float(in[t][0]);
                    const float fa = __fadd_rn(__fsub_rn(__int_as_float(c[0]), Mh), __fsub_rn(__int_as_float(c[1]), M));
                    float fb;
                    if (dual) {
                        int d[4];
                        mma16832(d, a, bx2[t], true, in2[t]);
                        fb = __fadd_rn(__fsub_rn(__int_as_float(d[2]), __uint_as_float(in2[t][0])), __fsub_rn(__int_as_float(d[3]), __uint_as_float(m2[t])));
                    } else {
                        fb = __fadd_rn(__fsub_rn(__int_as_float(c[2]), Mh), __fsub_rn(__int_as_float(c[3]), M));
                    }
                    acc[b][t][0] = fmaf(sa, fa, acc[b][t][0]);
                    acc[b][t][1] = fmaf(sb, fb, acc[b][t][1]);
                } else {
                    const int va = (c[0] << 8) + c[1], vb = (c[2] << 8) + c[3];
                    acc[b][t][0] = fmaf(sa, __fsub_rn(__int_as_float(va), M), acc[b][t][0]);
                    acc[b][t][1] = fmaf(sb, __fsub_rn(__int_as_float(vb), M), acc[b][t][1]);
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < TB; b++)
#pragma unroll
        for (int t = 0; t < NT; t++) {
            part[warp][b][t][lane][0] = acc[b][t][0];
            part[warp][b][t][lane][1] = acc[b][t][1];
        }
    __syncthreads();
    mmp_out<NT, TB, KS>(part, jb, tile0, rows, nrows);
}

// (the host asks each kernel for its KS)
#define HY_MMI(NT, TB, KS, KD)                                                                                  \
    extern "C" __global__ void __launch_bounds__(32 * KS) hy_mmi_##NT##_##TB##_##KD(                            \
        const HyJob* __restrict__ j, int nj, const uint2* __restrict__ x, const HyI2* __restrict__ sc,          \
        int xstride, int n, int cols)                                                                           \
    {                                                                                                           \
        PDL_PRO();                                                                                              \
        mmi_body<NT, TB, KS, KD>(j, nj, x, sc, xstride, n, cols);                                               \
    }
#ifndef MMI_KS
#define MMI_KS 3
#endif
#define HY_MMI3(NT, TB) HY_MMI(NT, TB, MMI_KS, 6) HY_MMI(NT, TB, MMI_KS, 5) HY_MMI(NT, TB, MMI_KS, 1)
#ifdef HY_INT
HY_MMI3(1, 1) HY_MMI3(2, 1) HY_MMI3(4, 1)
HY_MMI3(1, 2) HY_MMI3(2, 2) HY_MMI3(4, 2)
HY_MMI3(1, 4) HY_MMI3(2, 4) HY_MMI3(4, 4)

// The decode attention of a window's rows on the f16 tensor cores: the queries of every row of a KV group, `AQS` of
// them a block, against 64 keys at a time, so the mirror is read once for them all. The mirror is f16 as it lies; the
// other factor goes in as the f16 of its value and the f16 of the rest. Same S, Mx, P and E as `hy_scores` and
// `hy_values`, a masked key's score -inf; a query's bits do not depend on the queries beside it. No far field, sink or
// routed blocks here.
#if HD <= 160
#define AQS 32
__device__ __forceinline__ void mma16816h(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Grid (query blocks, key blocks, KV groups), 256 threads.
extern "C" __global__ void hy_scores_mm(const float* __restrict__ qg, const u16* __restrict__ Km,
                                        float* __restrict__ S, float* __restrict__ Mx, int nkv, float scale, int B,
                                        const int* __restrict__ ci)
{
    PDL_PRO();
    __shared__ __align__(16) u16 sq[2][AQS][HD];
    __shared__ __align__(16) u16 sk[64][HD];
    __shared__ float sm[4][AQS];
    const int n0 = ci[0], rb = ci[2], ncap = ci[3], nbcap = ci[4], win = ci[7];
    const int blk = blockIdx.y, g = blockIdx.z, nh = nkv * HPK, end = n0 + B;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qa = blockIdx.x * AQS, nq = min(AQS, B * HPK - qa);
    if (blk * rb >= end) return;
    if (win > 0 && (blk + 1) * rb <= reach(ci, n0, 0) - win) return;
    const int* tr = tree_of(ci);
    const float* qs = qg + ((size_t)g * B * HPK + qa) * HD;
    for (int i = tid; i < nq * HD; i += 256) {
        const float v = qs[i];
        const u16 h = f2h_sat(v);
        sq[0][i / HD][i % HD] = h;
        sq[1][i / HD][i % HD] = f2h(__fsub_rn(v, h2f(h)));
    }
    // (key tile, two query tiles) a warp
    const int kt = warp & 3, row = kt * 16 + (lane >> 2), col = (lane & 3) * 2;
    float mx[2][2] = {{-INF, -INF}, {-INF, -INF}};
    for (int k0 = blk * rb; k0 < min((blk + 1) * rb, end); k0 += 64) {
        for (int i = tid; i < 64 * (HD / 8); i += 256) {
            const int r = i / (HD / 8), d = i % (HD / 8) * 8;
            const uint4 z = {0, 0, 0, 0};
            *(uint4*)&sk[r][d] = k0 + r < end ? *(const uint4*)(Km + ((size_t)(k0 + r) * nkv + g) * HD + d) : z;
        }
        __syncthreads();
        const int q0 = (warp >> 2) * 8 + (lane >> 2);
        const bool two = ((warp >> 2) + 2) * 8 < nq;
        float cc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int k = 0; k < HD; k += 16) {
            const u32 a0 = *(u32*)&sk[row][k + col], a1 = *(u32*)&sk[row + 8][k + col];
            const u32 a2 = *(u32*)&sk[row][k + 8 + col], a3 = *(u32*)&sk[row + 8][k + 8 + col];
#pragma unroll
            for (int p = 0; p < 2; p++) {
                mma16816h(cc[0], a0, a1, a2, a3, *(u32*)&sq[p][q0][k + col], *(u32*)&sq[p][q0][k + 8 + col]);
                if (two) mma16816h(cc[1], a0, a1, a2, a3, *(u32*)&sq[p][q0 + 16][k + col], *(u32*)&sq[p][q0 + 16][k + 8 + col]);
            }
        }
#pragma unroll
        for (int t = 0; t < 2; t++) {
            const int qt = (warp >> 2) + 2 * t;
            if (qt * 8 >= nq) continue;
            const float* c = cc[t];
#pragma unroll
            for (int u = 0; u < 2; u++) {
                const int q = qt * 8 + col + u;
                if (q >= nq) continue;
                const int b = (qa + q) / HPK, j = (qa + q) % HPK, n = n0 + b + 1;
                const int lo = win > 0 ? max(0, reach(ci, n0, b) - win) : 0;
                const u32 anc = tr ? (u32)tr[b] : 0xFFFFFFFFu;
                float* Sq = S + ((size_t)b * nh + g * HPK + j) * ncap;
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int r = k0 + row + 8 * e;
                    const bool on = r < n && r >= lo && (r < n0 || ((anc >> (r - n0)) & 1u));
                    const float a = on ? __fmul_rn(c[2 * e + u], scale) : -INF;
                    Sq[r] = a;
                    mx[t][u] = fmaxf(mx[t][u], a);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < 2; t++) {
        const int qt = (warp >> 2) + 2 * t;
#pragma unroll
        for (int u = 0; u < 2; u++) {
            float m = mx[t][u];
            for (int o = 16; o > 2; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
            if (lane < 4) sm[kt][qt * 8 + col + u] = m;
        }
    }
    __syncthreads();
    if (tid < nq) {
        const int b = (qa + tid) / HPK, j = (qa + tid) % HPK;
        Mx[((size_t)b * nh + g * HPK + j) * nbcap + blk] = fmaxf(fmaxf(sm[0][tid], sm[1][tid]), fmaxf(sm[2][tid], sm[3][tid]));
    }
}

extern "C" __global__ void hy_values_mm(const float* __restrict__ S, const float* __restrict__ Mx,
                                        const u16* __restrict__ Vm, float* __restrict__ P, float* __restrict__ E,
                                        int nkv, int B, const int* __restrict__ ci)
{
    PDL_PRO();
    // the weights as 2^14 times themselves: an f16 pair then holds the small ones too
    __shared__ __align__(16) u16 sa[2][AQS][64];
    __shared__ __align__(16) u16 sv[HD][64];
    __shared__ float sm[AQS];
    __shared__ float se[2][AQS];
    enum { DT = HD / 8, ND = (DT + 7) / 8, NT = 2 * ND };
    const int n0 = ci[0], rb = ci[2], ncap = ci[3], nbcap = ci[4], win = ci[7];
    const int blk = blockIdx.y, g = blockIdx.z, nh = nkv * HPK, end = n0 + B;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qa = blockIdx.x * AQS, nq = min(AQS, B * HPK - qa);
    if (blk * rb >= end) return;
    if (win > 0 && (blk + 1) * rb <= reach(ci, n0, 0) - win) return;
    // a query's largest score, eight lanes over its blocks
    {
        const int q = tid >> 3;
        float m = -INF;
        if (q < nq) {
            const int b = (qa + q) / HPK, j = (qa + q) % HPK;
            const int nblk = (n0 + b + rb) / rb;
            const float* Mq = Mx + ((size_t)b * nh + g * HPK + j) * nbcap;
            for (int k = first_blk(ci, reach(ci, n0, b), rb) + (tid & 7); k < nblk; k += 8) m = fmaxf(m, Mq[k]);
        }
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
        if ((tid & 7) == 0) sm[q] = m;
    }
    __syncthreads();
    float es[AQS / 4], acc[NT][4];
#pragma unroll
    for (int i = 0; i < AQS / 4; i++) es[i] = 0.0f;
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[t][i] = 0.0f;
    for (int k0 = blk * rb; k0 < min((blk + 1) * rb, end); k0 += 64) {
#pragma unroll
        for (int i = 0; i < AQS / 4; i++) {
            const int q = i * 4 + (tid >> 6), r = tid & 63;
            float e = 0.0f;
            if (q < nq) {
                const int b = (qa + q) / HPK, j = (qa + q) % HPK;
                e = expf(__fsub_rn(S[((size_t)b * nh + g * HPK + j) * ncap + k0 + r], sm[q]));
            }
            es[i] = __fadd_rn(es[i], e);
            const float x = __fmul_rn(e, 16384.0f);
            const u16 h = f2h(x);
            sa[0][q][r] = h;
            sa[1][q][r] = f2h(__fsub_rn(x, h2f(h)));
        }
        for (int i = tid; i < 64 * (HD / 8); i += 256) {
            const int r = i / (HD / 8), d = i % (HD / 8) * 8;
            uint4 z = {0, 0, 0, 0};
            if (k0 + r < end) z = *(const uint4*)(Vm + ((size_t)(k0 + r) * nkv + g) * HD + d);
            const u32 w[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
            for (int x = 0; x < 8; x++) sv[d + x][r] = (u16)(w[x / 2] >> (x % 2 * 16));
        }
        __syncthreads();
        // (dimension tile, both query tiles) a warp
        const int col = (lane & 3) * 2, q = lane >> 2;
        const bool two = nq > 16;
#pragma unroll
        for (int k = 0; k < 64; k += 16) {
            u32 b[ND][2];
#pragma unroll
            for (int t = 0; t < ND; t++) {
                const int d = min(t * 8 + warp, DT - 1) * 8 + (lane >> 2);
                b[t][0] = *(u32*)&sv[d][k + col];
                b[t][1] = *(u32*)&sv[d][k + 8 + col];
            }
#pragma unroll
            for (int e = 0; e < 2; e++) {
                if (e && !two) continue;
#pragma unroll
                for (int p = 0; p < 2; p++) {
                    const u32 a0 = *(u32*)&sa[p][q + e * 16][k + col], a1 = *(u32*)&sa[p][q + e * 16 + 8][k + col];
                    const u32 a2 = *(u32*)&sa[p][q + e * 16][k + 8 + col], a3 = *(u32*)&sa[p][q + e * 16 + 8][k + 8 + col];
#pragma unroll
                    for (int t = 0; t < ND; t++) mma16816h(acc[e * ND + t], a0, a1, a2, a3, b[t][0], b[t][1]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        const int dt = t % ND * 8 + warp, col = dt * 8 + (lane & 3) * 2;
        if (dt >= DT) continue;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int q = t / ND * 16 + (lane >> 2) + 8 * e;
            if (q >= nq) continue;
            const int b = (qa + q) / HPK, j = (qa + q) % HPK;
            float* Pq = P + (((size_t)b * nbcap + blk) * nh + g * HPK + j) * HD + col;
            Pq[0] = __fmul_rn(acc[t][2 * e], 1.0f / 16384.0f);
            Pq[1] = __fmul_rn(acc[t][2 * e + 1], 1.0f / 16384.0f);
        }
    }
#pragma unroll
    for (int i = 0; i < AQS / 4; i++) {
        float s = es[i];
        for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, o));
        if (lane == 0) se[warp & 1][i * 4 + (tid >> 6)] = s;
    }
    __syncthreads();
    if (tid < nq) {
        const int b = (qa + tid) / HPK, j = (qa + tid) % HPK;
        E[((size_t)b * nbcap + blk) * nh + g * HPK + j] = __fadd_rn(se[0][tid], se[1][tid]);
    }
}
#endif
#endif

extern "C" __global__ void hy_field_planes(const u16* __restrict__ p0, const u16* __restrict__ p1, int pstride,
                                           const float* __restrict__ cf, int fields, int cols, int n, u16* __restrict__ o0,
                                           u16* __restrict__ o1, int ostride, int ooff)
{
    PDL_PRO();
    const int nf = fields > 0 ? fields : 1;
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * nf * cols) return;
    const int k = (int)(i % cols);
    const u64 jf = i / cols;
    const int fi = (int)(jf % nf), j = (int)(jf / nf);
    const u16 a0 = p0[(size_t)j * pstride + k], a1 = p1[(size_t)j * pstride + k];
    const size_t at = (size_t)j * ostride + ooff + (size_t)fi * cols + k;
    if (fields == 0) {
        o0[at] = a0;
        o1[at] = a1;
        return;
    }
    const float v = __fmul_rn(__fadd_rn(__fadd_rn(0.0f, bf2f(a0)), bf2f(a1)), cf[(size_t)fi * cols + k]);
    const u16 b0 = f2bf(v);
    o0[at] = b0;
    o1[at] = f2bf(__fsub_rn(v, bf2f(b0)));
}

// f32 rows [n][xstride] into the three planes [n][ostride] (what the
// producers below do in place; for inputs no kernel of this arm makes).
extern "C" __global__ void hy_split(const float* __restrict__ x, int xstride, int cols, u16* __restrict__ p0,
                                    u16* __restrict__ p1, u16* __restrict__ p2, int ostride, int n)
{
    PDL_PRO();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * cols) return;
    const int j = (int)(i / cols), c = (int)(i - (size_t)j * cols);
    put3(p0, p1, p2, (size_t)j * ostride + c, x[(size_t)j * xstride + c]);
}

// Two planes' rows [n][pstride] back as f32 [n][cols] (for the processor's part of a pair, into mapped memory).
extern "C" __global__ void hy_join(const u16* __restrict__ p0, const u16* __restrict__ p1, int pstride, int cols, int n,
                                   float* __restrict__ y)
{
    PDL_PRO();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * cols) return;
    const int j = (int)(i / cols), c = (int)(i - (size_t)j * cols);
    const size_t at = (size_t)j * pstride + c;
    y[i] = __fadd_rn(bf2f(p0[at]), bf2f(p1[at]));
}

// A repacked q4tp matrix back to a dense f16 plane [rows][cols] (the prompt
// path's GEMM operand). A thread a (tile, group, lane): its 16 weights.
extern "C" __global__ void hy_expand_p(const uint2* __restrict__ T, const u8* __restrict__ Cc,
                                       const float* __restrict__ lad, u16* __restrict__ W, int rows, int cols)
{
    PDL_PRO();
    const int gpr = cols >> 5, ntile = (rows + 15) >> 4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)ntile * gpr * 32) return;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    const uint2 X = T[idx];
    const int ra = tile * 16 + gid, rb = ra + 8;
    const float2* par = (const float2*)lad;
    const float sa = ra < rows ? exp2f(fmaf((float)rung(Cc, tg, gid), par[ra].y, par[ra].x)) : 0.0f;
    const float sb = rb < rows ? exp2f(fmaf((float)rung(Cc, tg, gid + 8), par[rb].y, par[rb].x)) : 0.0f;
#pragma unroll
    for (int s = 0; s < 2; s++) {
        const u32 w = s ? X.y : X.x;
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int r = (m & 1) ? rb : ra;
            if (r >= rows) continue;
            const float sc = (m & 1) ? sb : sa;
            const int k = g * 32 + 16 * s + 2 * tig + ((m & 2) ? 8 : 0);
            const float lo = (float)((w >> (4 * m)) & 15u) - 8.0f;
            const float hi = (float)((w >> (4 * m + 16)) & 15u) - 8.0f;
            const u32 pk = (u32)f2h(lo * sc) | ((u32)f2h(hi * sc) << 16);
            *(u32*)(W + (size_t)r * cols + k) = pk;
        }
    }
}

// `hy_expand_p` over row tiles [tile0, tile0 + nt) of a matrix of `rows`:
// W holds those rows only (row tile0 * 16 first), so a large weight expands a
// band at a time into a bounded buffer.
extern "C" __global__ void hy_expand_pr(const uint2* __restrict__ T, const u8* __restrict__ Cc,
                                        const float* __restrict__ lad, u16* __restrict__ W, int rows, int cols,
                                        int tile0, int nt)
{
    PDL_PRO();
    const int gpr = cols >> 5;
    const size_t idx0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx0 >= (size_t)nt * gpr * 32) return;
    const size_t idx = idx0 + (size_t)tile0 * gpr * 32;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    const uint2 X = T[idx];
    const int ra = tile * 16 + gid, rb = ra + 8;
    const float2* par = (const float2*)lad;
    const float sa = ra < rows ? exp2f(fmaf((float)rung(Cc, tg, gid), par[ra].y, par[ra].x)) : 0.0f;
    const float sb = rb < rows ? exp2f(fmaf((float)rung(Cc, tg, gid + 8), par[rb].y, par[rb].x)) : 0.0f;
    const int r0 = tile0 * 16;
#pragma unroll
    for (int s = 0; s < 2; s++) {
        const u32 w = s ? X.y : X.x;
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int r = (m & 1) ? rb : ra;
            if (r >= rows) continue;
            const float sc = (m & 1) ? sb : sa;
            const int k = g * 32 + 16 * s + 2 * tig + ((m & 2) ? 8 : 0);
            const float lo = (float)((w >> (4 * m)) & 15u) - 8.0f;
            const float hi = (float)((w >> (4 * m + 16)) & 15u) - 8.0f;
            const u32 pk = (u32)f2h(lo * sc) | ((u32)f2h(hi * sc) << 16);
            *(u32*)(W + (size_t)(r - r0) * cols + k) = pk;
        }
    }
}

// ---------------------------------------------------- GDN, one front launch
//
// Conv + SiLU of every channel, the L2 norm of the q and k heads (q also over
// sqrt(dk)), the ring after the rows, and the gates, in f32: a block of DH
// threads a head-wide unit of channels (units 0..2nk-1 the q and k heads,
// then the v heads), its thread a channel for all n rows; block `units` the
// gates of every row. The rows of a window run as the rows of one-row steps.
extern "C" __global__ void hy_gdn_front(const float* __restrict__ qkv, int qstride, float* __restrict__ ring,
                                        const float* __restrict__ taps, float* __restrict__ cq, int n, int c_dim,
                                        int kk, int nk, int dk, const float* __restrict__ xn, int hidden,
                                        const float* __restrict__ wa, const float* __restrict__ wb,
                                        const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                        float* __restrict__ gb, int nv)
{
    PDL_PRO();
    // a block a (unit, row): blockIdx.y is the row; the ring is read here and
    // moved by `hy_gdn_ring` after this launch
    __shared__ float red[2][32];
    const int u = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int NW = blockDim.x >> 5;
    const int units = c_dim / dk;
    if (u >= units) {
        // the gates: block (units + r, y) is projection row r (a rows, then
        // b rows) for the call's rows [GR y, GR y + GR), its weights read in
        // float4 (hidden a multiple of 4); blocks past the rows have no work.
        //   gb[t][h] = exp(-exp(a_log) softplus(a + dt_bias)), gb[t][nv + h] = sigmoid(b)
        const int r0 = t * GR;
        if (r0 >= n) return;
        const int nr = min(GR, n - r0);
        __shared__ float gred[GR][8];
        const int r = u - units;
        const bool isb = r >= nv;
        const int h = isb ? r - nv : r;
        const float4* w4 = (const float4*)((isb ? wb : wa) + (size_t)h * hidden);
        float acc[GR];
#pragma unroll
        for (int i = 0; i < GR; i++) acc[i] = 0.0f;
        for (int c = tid; c < (hidden >> 2); c += blockDim.x) {
            const float4 w = w4[c];
#pragma unroll
            for (int i = 0; i < GR; i++) {
                if (i >= nr) break;
                const float4 x = ((const float4*)(xn + (size_t)(r0 + i) * hidden))[c];
                acc[i] = fmaf(w.w, x.w, fmaf(w.z, x.z, fmaf(w.y, x.y, fmaf(w.x, x.x, acc[i]))));
            }
        }
#pragma unroll
        for (int i = 0; i < GR; i++) {
            if (i >= nr) break;
            float v = acc[i];
            for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(FULL, v, o));
            if (lane == 0 && warp < 8) gred[i][warp] = v;
        }
        __syncthreads();
        if (tid < nr) {
            float v = 0.0f;
            for (int w = 0; w < NW && w < 8; w++) v = __fadd_rn(v, gred[tid][w]);
            const size_t row = (size_t)(r0 + tid) * 2 * nv;
            if (isb) {
                gb[row + nv + h] = 1.0f / (1.0f + expf(-v));
            } else {
                const float x2 = __fadd_rn(v, dt_bias[h]);
                const float sp = x2 > 20.0f ? x2 : log1pf(expf(x2));
                gb[row + h] = expf(-__fmul_rn(expf(a_log[h]), sp));
            }
        }
        return;
    }
    const int c = u * dk + tid;
    const bool live = tid < dk;
    const bool qk = u < 2 * nk;
    float v = 0.0f;
    if (live) {
        const float* tp = taps + (size_t)c * kk;
        float acc = __fmul_rn(qkv[(size_t)t * qstride + c], tp[kk - 1]);
        for (int j = 0; j < kk - 1; j++) {
            const int src = t - (kk - 1 - j);
            const float r = src >= 0 ? qkv[(size_t)src * qstride + c] : ring[(size_t)(kk - 1 + src) * c_dim + c];
            acc = fmaf(r, tp[j], acc);
        }
        v = __fdiv_rn(acc, __fadd_rn(1.0f, expf(-acc)));
    }
    if (qk) {
        float s = v * v;
        for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, o));
        if (lane == 0) red[0][warp] = s;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < NW; w++) tot = __fadd_rn(tot, red[0][w]);
        float inv = 1.0f / sqrtf(__fadd_rn(tot, 1e-6f));
        if (u < nk) inv = __fdiv_rn(inv, sqrtf((float)dk));
        v = __fmul_rn(v, inv);
    }
    if (live) cq[(size_t)t * c_dim + c] = v;
}

// of [n][nv][dv] = rms(o) * norm * silu(z) (sigmoid with `sigmoid`), f32, a
// block of dv threads a (row, head); into the planes, or f16 / f32 `of`.
extern "C" __global__ void hy_gdn_out32(const float* __restrict__ o, const float* __restrict__ z, int zstride,
                                        const float* __restrict__ norm, void* __restrict__ of, int nv, int dv,
                                        float eps, int sigmoid, int half, u16* __restrict__ p0, u16* __restrict__ p1,
                                        u16* __restrict__ p2, int pstride)
{
    PDL_PRO();
    __shared__ float red[32];
    const size_t b = blockIdx.x;
    const size_t t = b / nv;
    const int hh = (int)(b - t * nv);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const float* xr = o + b * dv;
    const float* zr = z + t * zstride + (size_t)hh * dv;
    float s = 0.0f;
    for (int i = tid; i < dv; i += blockDim.x) s = fmaf(xr[i], xr[i], s);
    for (int k = 16; k > 0; k >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, k));
    if (lane == 0) red[warp] = s;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < NW; w++) tot = __fadd_rn(tot, red[w]);
    const float inv = 1.0f / sqrtf(__fadd_rn(__fdiv_rn(tot, (float)dv), eps));
    for (int i = tid; i < dv; i += blockDim.x) {
        const float zz = zr[i];
        const float gate = sigmoid ? 1.0f / (1.0f + expf(-zz)) : __fdiv_rn(zz, __fadd_rn(1.0f, expf(-zz)));
        const float v = __fmul_rn(__fmul_rn(__fmul_rn(xr[i], inv), norm[i]), gate);
        if (p0) put3(p0, p1, p2, t * pstride + (size_t)hh * dv + i, v);
        else stf(of, b * dv + i, v, half);
    }
}

// RMS norm of the small path's rows, spread over the card: block (j, chunk)
// sums the squares of the whole row j (every block the same sum, in the
// same order) and writes its 1024 columns, f32 into `out` (when given) and
// into the planes.
// fe (nfe regions): the planes are the next launch's, written once a region
// under its field.
__device__ __forceinline__ void norm2_body(const float* __restrict__ x, const float* __restrict__ w,
                                           float* __restrict__ out, int n, float eps, int gemma, u16* __restrict__ p0,
                                           u16* __restrict__ p1, u16* __restrict__ p2, int pstride,
                                           const HyFold* __restrict__ fe, int nfe)
{
    __shared__ float red[32];
    const int j = blockIdx.y, chunk = blockIdx.x;
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const float* xr = x + (size_t)j * n;
    float s = 0.0f;
    for (int i = tid * 4; i < n; i += T * 4) {
        const float4 v = *(const float4*)(xr + i);
        s = fmaf(v.x, v.x, s);
        s = fmaf(v.y, v.y, s);
        s = fmaf(v.z, v.z, s);
        s = fmaf(v.w, v.w, s);
    }
    for (int k = 16; k > 0; k >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, k));
    if (lane == 0) red[warp] = s;
    __syncthreads();
    double tot = 0.0;
    for (int k = 0; k < NW; k++) tot += (double)red[k];
    const float inv = 1.0f / (float)sqrt(tot / (double)n + (double)eps);
    const int c1 = min(n, (chunk + 1) * 1024);
    for (int i = chunk * 1024 + tid; i < c1; i += T) {
        const float v = __fmul_rn(__fmul_rn(xr[i], inv), gemma ? 1.0f + w[i] : w[i]);
        if (out) out[(size_t)j * n + i] = v;
        if (p0 && nfe == 0) put3(p0, p1, p2, (size_t)j * pstride + i, v);
        for (int f = 0; f < nfe; f++) {
            const size_t at = (size_t)j * pstride + fe[f].at + i;
            if (fe[f].cf) put_under(p0, p1, at, v, ((const float*)fe[f].cf)[i]);
            else put3(p0, p1, p1, at, v);
        }
    }
}

extern "C" __global__ void hy_rmsnorm2(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, int n, float eps, int gemma, u16* __restrict__ p0,
                                       u16* __restrict__ p1, u16* __restrict__ p2, int pstride)
{
    PDL_PRO();
    norm2_body(x, w, out, n, eps, gemma, p0, p1, p2, pstride, 0, 0);
}

extern "C" __global__ void hy_rmsnorm2f(const float* __restrict__ x, const float* __restrict__ w,
                                        float* __restrict__ out, int n, float eps, int gemma, u16* __restrict__ p0,
                                        u16* __restrict__ p1, int pstride, const HyFold* __restrict__ fe, int nfe)
{
    PDL_PRO();
    norm2_body(x, w, out, n, eps, gemma, p0, p1, p1, pstride, fe, nfe);
}

// A decode row's matvec into the stream (`hy_mmpkp`, 32 x KS threads), and
// the next sub-layer's norm by its last block to finish: `hy_rmsnorm2`'s
// arithmetic, 256 threads summing.
__device__ __forceinline__ void norm_tail(const HyTail* __restrict__ tp)
{
    __shared__ float red[8];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const HyTail t = *tp;
    __syncthreads();
    __threadfence();
    if (tid == 0) {
        int* c = (int*)t.cnt;
        last = atomicAdd(c, 1) == (int)gridDim.x - 1;
        if (last) atomicExch(c, 0);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float* h = (const float*)t.h;
    const float* w = (const float*)t.w;
    if (warp < 8) {
        float s = 0.0f;
        for (int i = tid * 4; i < t.n; i += 1024) {
            const float4 v = *(const float4*)(h + i);
            s = fmaf(v.x, v.x, s);
            s = fmaf(v.y, v.y, s);
            s = fmaf(v.z, v.z, s);
            s = fmaf(v.w, v.w, s);
        }
        for (int k = 16; k > 0; k >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, k));
        if (lane == 0) red[warp] = s;
    }
    __syncthreads();
    double tot = 0.0;
    for (int k = 0; k < 8; k++) tot += (double)red[k];
    const float inv = 1.0f / (float)sqrt(tot / (double)t.n + (double)t.eps);
    const HyFold* fe = (const HyFold*)t.fe;
    u16* q0 = (u16*)t.q0;
    u16* q1 = (u16*)t.q1;
    for (int i = tid; i < t.n; i += blockDim.x) {
        const float v = __fmul_rn(__fmul_rn(h[i], inv), t.gemma ? 1.0f + w[i] : w[i]);
        if (t.nfe == 0) put3(q0, q1, q1, i, v);
        for (int f = 0; f < t.nfe; f++) {
            if (fe[f].cf) put_under(q0, q1, fe[f].at + i, v, ((const float*)fe[f].cf)[i]);
            else put3(q0, q1, q1, fe[f].at + i, v);
        }
    }
}

#define MMPKT(KS, KD)                                                                                           \
    extern "C" __global__ void __launch_bounds__(32 * KS) hy_mmpkt_##KS##_##KD(                                 \
        const HyJob* __restrict__ j, int nj, const u16* __restrict__ x0, const u16* __restrict__ x1,              \
        const u16* __restrict__ x2, int xstride, int n, int cols, const HyTail* __restrict__ tail)               \
    {                                                                                                           \
        mmp_body<1, 1, KS, KD, true>(j, nj, x0, x1, x2, xstride, n, cols);                                      \
        norm_tail(tail);                                                                                        \
    }
MMPKT(16, 6) MMPKT(16, 5) MMPKT(32, 6)

// ---------------------------------------- GDN glue of the prompt path, f32
// (a chunk of many rows: element- and head-parallel, unlike the front
// kernel, which walks a short window's rows in order).

extern "C" __global__ void hy_gdn_conv32(const float* __restrict__ qkv, int qstride, const float* __restrict__ ring,
                                         const float* __restrict__ taps, float* __restrict__ cq, int n, int c_dim,
                                         int kk)
{
    PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * c_dim) return;
    const int t = (int)(i / c_dim);
    const int c = (int)(i - (u64)t * c_dim);
    const float* tp = taps + (u64)c * kk;
    float acc = __fmul_rn(qkv[(u64)t * qstride + c], tp[kk - 1]);
    for (int j = 0; j < kk - 1; j++) {
        const int src = t - (kk - 1 - j);
        const float v = src >= 0 ? qkv[(u64)src * qstride + c] : ring[(u64)(kk - 1 + src) * c_dim + c];
        acc = fmaf(v, tp[j], acc);
    }
    cq[i] = __fdiv_rn(acc, __fadd_rn(1.0f, expf(-acc)));
}

// L2 norm of the q and k heads in place, a block of dk threads a (row, head).
extern "C" __global__ void hy_gdn_prep32(float* __restrict__ cq, int c_dim, int nk, int dk)
{
    PDL_PRO();
    __shared__ float red[32];
    const u64 t = blockIdx.x / (2 * nk);
    const int g = (int)(blockIdx.x - t * (2 * nk));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    float* xr = cq + t * c_dim + (u64)g * dk;
    float s = 0.0f;
    for (int i = tid; i < dk; i += blockDim.x) s = fmaf(xr[i], xr[i], s);
    for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, o));
    if (lane == 0) red[warp] = s;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < NW; w++) tot = __fadd_rn(tot, red[w]);
    float inv = 1.0f / sqrtf(__fadd_rn(tot, 1e-6f));
    if (g < nk) inv = __fdiv_rn(inv, sqrtf((float)dk));
    for (int i = tid; i < dk; i += blockDim.x) xr[i] = __fmul_rn(xr[i], inv);
}

extern "C" __global__ void hy_gdn_gb32(const float* __restrict__ ab, const float* __restrict__ a_log,
                                       const float* __restrict__ dt_bias, float* __restrict__ gb, int n, int nv)
{
    PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * nv) return;
    const u64 t = i / nv;
    const int h = (int)(i - t * nv);
    const float x = __fadd_rn(ab[t * 2 * nv + h], dt_bias[h]);
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    gb[t * 2 * nv + h] = expf(-__fmul_rn(expf(a_log[h]), sp));
    gb[t * 2 * nv + nv + h] = 1.0f / (1.0f + expf(-ab[t * 2 * nv + nv + h]));
}

// ------------------------------------------- GDN restore, every layer at once
//
// After a verify window kept rows 0..keep-1: every GDN layer's state from
// the copy the window started from, the kept rows replayed. tab[layer] =
// {S saved, S, conv rows, gates, ring saved, ring, raw rows}; grid.y the
// layer. The scan is `hy_gdn_scan`'s step, reading the saved state and
// writing the current one; the ring is the last kk-1 rows of
// [ring saved, raw rows 0..keep-1].
extern "C" __global__ void hy_gdn_restore_scan(const u64* __restrict__ tab, int keep, int c_dim, int nv, int nk,
                                               int dk, int dv)
{
    PDL_PRO();
    const u64* tb = tab + (size_t)blockIdx.y * 7;
    const float* Sin = (const float*)tb[0];
    float* Sout = (float*)tb[1];
    const float* cq = (const float*)tb[2];
    const float* gb = (const float*)tb[3];
    const int col = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (col >= nv * dv) return;
    const int lane = threadIdx.x & 31;
    const int h = col / dv, dj = col - h * dv;
    const int ko = h / (nv / nk);
    const int kd = nk * dk;
    const u64 qo = (u64)ko * dk + lane * 4, kofs = (u64)kd + qo, vo = (u64)2 * kd + (u64)h * dv + dj;
    const u64 so = ((u64)h * dk + lane * 4) * dv + dj;
    const float* sp = Sin + so;
    float s0 = sp[0], s1 = sp[dv], s2 = sp[2 * dv], s3 = sp[3 * dv];
    for (int t = 0; t < keep; t++) {
        const float* row = cq + (u64)t * c_dim;
        const float4 kf = *(const float4*)(row + kofs);
        const float g = gb[(u64)t * 2 * nv + h], beta = gb[(u64)t * 2 * nv + nv + h];
        const float kv = wsum(fmaf(s3, kf.w, fmaf(s2, kf.z, fmaf(s1, kf.y, __fmul_rn(s0, kf.x)))));
        const float delta = __fmul_rn(__fsub_rn(row[vo], __fmul_rn(g, kv)), beta);
        s0 = fmaf(kf.x, delta, __fmul_rn(g, s0));
        s1 = fmaf(kf.y, delta, __fmul_rn(g, s1));
        s2 = fmaf(kf.z, delta, __fmul_rn(g, s2));
        s3 = fmaf(kf.w, delta, __fmul_rn(g, s3));
    }
    float* wp = Sout + so;
    wp[0] = s0;
    wp[dv] = s1;
    wp[2 * dv] = s2;
    wp[3 * dv] = s3;
}

// `hy_gdn_restore_scan` for layers the small path scanned with
// `hy_gdn_scan4`: the same step, so the replayed rows give its bits.
extern "C" __global__ void __launch_bounds__(128) hy_gdn_restore_scan4(const u64* __restrict__ tab, int keep, int c_dim,
                                                                      int nv, int nk, int dv)
{
    PDL_PRO();
    const u64* tb = tab + (size_t)blockIdx.y * 7;
    gdn_scan4_body((const float*)tb[2], (const float*)tb[3], (const float*)tb[0], (float*)tb[1], nullptr, keep, c_dim,
                   nv, nk, dv, nullptr);
}

extern "C" __global__ void hy_gdn_restore_ring(const u64* __restrict__ tab, int keep, int qstride, int c_dim, int kk)
{
    PDL_PRO();
    const u64* tb = tab + (size_t)blockIdx.y * 7;
    const float* rs = (const float*)tb[4];
    float* ring = (float*)tb[5];
    const float* qkv = (const float*)tb[6];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= c_dim) return;
    for (int j = 0; j < kk - 1; j++) {
        const int src = keep - (kk - 1) + j;
        ring[(u64)j * c_dim + c] = src >= 0 ? qkv[(u64)src * qstride + c] : rs[(u64)(kk - 1 + src) * c_dim + c];
    }
}


// ------------------------------------------------- the MTP draft chain
//
// Step j's token embedding: row tok[j] of a q4tp matrix in the tensor-core
// layout (`hy_repack`'s: the shortlist rows of the embedding), f32 into e,
// a thread a column; a token past the rows gives a zero row (a draft no
// verify keeps). The weight is (nibble - 8) exp2(lo + code step), as the
// tensor-core kernel reads it.
extern "C" __global__ void hy_embed_gather(const uint2* __restrict__ T, const u8* __restrict__ Cc,
                                           const float2* __restrict__ par, int rows, int cols,
                                           const int* __restrict__ tok, int j, float* __restrict__ e)
{
    PDL_PRO();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const int r = tok[j];
    if (r < 0 || r >= rows) {
        e[c] = 0.0f;
        return;
    }
    const int gpr = cols >> 5;
    const int tile = r >> 4, rr = r & 15, g = c >> 5, kk = c & 31;
    // column kk of the group: step s (k 0..15 or 16..31), register a_m of
    // the row half and k half, the low or high element of the pair
    const int s = kk >> 4, q = kk & 15, m = ((q >> 3) << 1) + (rr >> 3), tig = (q & 7) >> 1, lh = q & 1;
    const size_t tg = (size_t)tile * gpr + g;
    const uint2 X = T[tg * 32 + (rr & 7) * 4 + tig];
    const u32 w = s ? X.y : X.x;
    const int nib = (int)((w >> (4 * (m + 4 * lh))) & 15u);
    const float2 p = par[r];
    e[c] = __fmul_rn((float)(nib - 8), exp2f(fmaf((float)rung(Cc, tg, rr), p.y, p.x)));
}

// The argmax of row blockIdx.x of x [rows][stride], its first n values, into
// out[j + row], a block a row: the LAST of equal maxima, as the host's
// `sampler::argmax` picks it (NaN never wins), so a verify on the card makes
// the plain decode's choice.
extern "C" __global__ void hy_argmax(const float* __restrict__ x, int n, int stride, int* __restrict__ out, int j)
{
    PDL_PRO();
    __shared__ float sv[32];
    __shared__ int si[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const float* xr = x + (size_t)blockIdx.x * stride;
    float bv = -INF;
    int bi = -1;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = xr[i];
        if (v >= bv) {
            bv = v;
            bi = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(FULL, bv, o);
        const int oi = __shfl_xor_sync(FULL, bi, o);
        if (ov > bv || (ov == bv && oi > bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < NW; w++)
            if (sv[w] > bv || (sv[w] == bv && si[w] > bi)) {
                bv = sv[w];
                bi = si[w];
            }
        out[j + blockIdx.x] = bi < 0 ? 0 : bi;
    }
}

// The prompt path's FFN middle from a gate/up pair GEMM: y [B][2 inter] in
// the pair's row order (tile t: 8 gate rows, then the same 8 up rows) into
// f16 xh [B][inter] = silu(gate) * up / 16.
extern "C" __global__ void hy_silu_pair_half(const float* __restrict__ y, u16* __restrict__ xh, int inter, int B, int act,
                                             float lim)
{
    PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)B * inter) return;
    const u64 b = i / inter;
    const int r = (int)(i - b * inter);
    const float* yr = y + b * 2 * inter;
    const int base = (r >> 3) * 16 + (r & 7);
    float g = yr[base], u = yr[base + 8];
    // Ripple's clamped SwiGLU: the gate from above, up on both sides
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    // act 1: tanh GELU, 2: erf GELU, 3: SwiGLU-OAI (MiniMax M3), else SiLU
    const float a = act == 1 ? gelu_t(g) : act == 2 ? gelu_e(g) : __fdiv_rn(g, __fadd_rn(1.0f, expf(act == 3 ? -1.702f * g : -g)));
    xh[i] = f2h_sat(__fmul_rn(a, act == 3 ? __fadd_rn(u, 1.0f) : u) * 0.0625f);
}

// ---------------------------------------------------------- repack on card
//
// A q4tp matrix (or a gate/up pair, `pair`) into the tensor-core layout: a
// thread a (tile, group, lane). Logical row r is row r of A, or of a pair
// row (r & 15) < 8 ? A : B at (r >> 4) * 8 + (r & 7). nib*: the payload's
// nibble words [row][group][4]; codes*: its 5-bit code rows, `stride` bytes
// each. Rows past `rows`: nibbles 8 (a zero weight), code 0.
__device__ __forceinline__ void rp_src(int r, int pair, const u32* nA, const u8* cA, const u32* nB, const u8* cB,
                                       const u32** n, const u8** cc, int* sr)
{
    if (pair && (r & 15) >= 8) {
        *n = nB;
        *cc = cB;
    } else {
        *n = nA;
        *cc = cA;
    }
    *sr = pair ? (r >> 4) * 8 + (r & 7) : r;
}

extern "C" __global__ void hy_repack(const u32* __restrict__ nibA, const u8* __restrict__ codesA,
                                     const u32* __restrict__ nibB, const u8* __restrict__ codesB, int stride,
                                     int pair, uint2* __restrict__ T, u8* __restrict__ Cc, int rows, int cols)
{
    PDL_PRO();
    const int gpr = cols >> 5, ntile = (rows + 15) >> 4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)ntile * gpr * 32) return;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    u32 wa[4], wb[4];
    for (int h = 0; h < 2; h++) {
        const int r = tile * 16 + gid + 8 * h;
        u32* w = h ? wb : wa;
        if (r < rows) {
            const u32* n;
            const u8* cc;
            int sr;
            rp_src(r, pair, nibA, codesA, nibB, codesB, &n, &cc, &sr);
            const u32* p = n + ((size_t)sr * gpr + g) * 4;
            for (int q = 0; q < 4; q++) w[q] = p[q];
        } else {
            for (int q = 0; q < 4; q++) w[q] = 0x88888888u;
        }
    }
    uint2 X;
    for (int s = 0; s < 2; s++) {
        u32 x = 0;
        for (int m = 0; m < 4; m++) {
            const u32 word = (m & 1) ? wb[2 * s + (m >> 1)] : wa[2 * s + (m >> 1)];
            const u32 byte = (word >> (8 * tig)) & 0xFFu;
            x |= (byte & 0xFu) << (4 * m);
            x |= (byte >> 4) << (4 * m + 16);
        }
        if (s) X.y = x;
        else X.x = x;
    }
    T[idx] = X;
    put_rungs(Cc, tg, lane, [&](int i) -> u32 {
        const int r = tile * 16 + i;
        if (r >= rows) return 0u;
        const u32* n;
        const u8* cc;
        int sr;
        rp_src(r, pair, nibA, codesA, nibB, codesB, &n, &cc, &sr);
        const u8* cr = cc + (size_t)sr * stride;
        const int bit = g * 5, b = bit >> 3, sh = bit & 7;
        u32 v = cr[b];
        if (sh > 3) v |= (u32)cr[b + 1] << 8;
        return (v >> sh) & 31u;
    });
}


// The prompt path's causal softmax over f32 scores S [rows of a KV group][L]
// (see `softmax_rows` of kernels.cu: row r is head r % hpk of the query at
// position pos0 + r / hpk, column c the key at col_base + c), the
// exponentials written as f16 into P (the value GEMM's operand) and each
// row's 1 / sum into isum.
// BM (when given): the routed blocks of the call's rows [row][nkv][mw] (the
// block's first row is row `brow` of them), a block 1 << bshift keys; a key
// outside them weighs nothing.
extern "C" __global__ void hy_softmax_h(const float* __restrict__ S, u16* __restrict__ P, float* __restrict__ isum,
                                        int L, int pos0, int col_base, int hpk, int cols, int istride, int win,
                                        const float* __restrict__ sink, const u32* __restrict__ BM, int bshift, int mw,
                                        int brow, int nkv)
{
    PDL_PRO();
    __shared__ float red[32];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const float* s = S + (size_t)blockIdx.x * L;
    u16* p = P + (size_t)blockIdx.x * L;
    const int gk = (int)blockIdx.x / cols, r = (int)blockIdx.x - gk * cols;
    const int pq = pos0 + r / hpk;
    const int hi = pq - col_base;
    // a sliding window: the keys left of its `win` (`hy_scores`' rule) weigh nothing
    const int lo = win > 0 ? hi - win + 1 : 0;
    const u32* bm = BM ? BM + ((size_t)(brow + r / hpk) * nkv + gk) * mw : 0;
    float m = -INF;
    for (int c = tid; c <= hi && c < L; c += T)
        if (c >= lo && (!bm || routed(bm, (col_base + c) >> bshift))) m = fmaxf(m, s[c]);
    for (int k = 16; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, k));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = -INF;
    for (int k = 0; k < NW; k++) m = fmaxf(m, red[k]);
    // a learned sink logit (head gk * hpk + r % hpk) joins the max and the sum
    const float sk = sink ? sink[gk * hpk + r % hpk] : -INF;
    m = fmaxf(m, sk);
    __syncthreads();
    float sum = 0.0f;
    for (int c = tid; c < L; c += T) {
        float e = 0.0f;
        if (c <= hi && c >= lo && (!bm || routed(bm, (col_base + c) >> bshift))) {
            e = expf(s[c] - m);
            sum += e;
        }
        p[c] = f2h(e);
    }
    for (int k = 16; k > 0; k >>= 1) sum += __shfl_xor_sync(FULL, sum, k);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        sum = 0.0f;
        for (int k = 0; k < NW; k++) sum += red[k];
        if (sink) sum += expf(sk - m);
        isum[(size_t)gk * istride + r] = sum > 0.0f ? 1.0f / sum : 1.0f;
    }
}


// ------------------------------------------------- Maxwell's block route
//
// Maxwell-V1-Flash's block-sparse support (`maxwell::route_blocks`): a query
// attends to the first `prefix` blocks of `block` positions, to its own
// block and the `local - 1` before it, and to at most `remote` blocks in
// between, picked for each KV group by the block's largest token score. The
// index keys ride in a mirror of their own, IK [position][HD] f16; a row's
// routed blocks are a bit set BM [row][kv group][mw] the attention reads
// (`hy_scores`, `hy_values`, `hy_softmax_h`). `ci` (a replayed graph): the
// first row's position in word 0.

// The index projections of the call's rows: RAW [row][nkv * HD + HD] = the
// index queries of the KV groups, then the index key, over the layer's
// normed rows. Wq [nkv * HD][hidden], Wk [HD][hidden] f32. A warp a channel
// (its lanes share the columns), `blockDim.x / 32` channels a block.
// A row whose candidates do not outnumber `remote` attends to its whole past
// (`hy_route_sel`): its index query is never read, so only its key is made
// (four fifths of the projection, 45 times a token, below 4096 positions).
__device__ __forceinline__ bool route_picks(int pos, int block, int prefix, int local, int remote)
{
    return max(pos / block + 1 - local, 0) - prefix > remote;
}

extern "C" __global__ void hy_route_proj(const float* __restrict__ xn, int hidden, const float* __restrict__ Wq,
                                         const float* __restrict__ Wk, float* __restrict__ RAW, int nkv, int pos0,
                                         int block, int prefix, int local, int remote, const int* __restrict__ ci)
{
    PDL_PRO();
    if (ci) pos0 = ci[0];
    const int b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int NW = blockDim.x >> 5;
    const int ch = blockIdx.x * NW + warp, nq = nkv * HD;
    if (ch >= nq + HD) return;
    if (ch < nq && !route_picks(pos0 + b, block, prefix, local, remote)) return;
    const float* W = ch < nq ? Wq + (size_t)ch * hidden : Wk + (size_t)(ch - nq) * hidden;
    const float* x = xn + (size_t)b * hidden;
    float a = 0.0f;
    for (int c = lane; c < hidden; c += 32) a = fmaf(W[c], x[c], a);
    for (int o = 16; o > 0; o >>= 1) a = __fadd_rn(a, __shfl_xor_sync(FULL, a, o));
    if (lane == 0) RAW[(size_t)b * (nq + HD) + ch] = a;
}

// The index rows from their projections: block u < nkv the index query of
// KV group u into IQ [row][group][HD], block u == nkv the row's index key
// into its slot of IK; a norm a head, the rows' rotation table (`hy_qk`'s).
// A thread a channel.
extern "C" __global__ void hy_route_put(const float* __restrict__ RAW, const float* __restrict__ qn,
                                        const float* __restrict__ kn, const float* __restrict__ tab,
                                        u16* __restrict__ IK, float* __restrict__ IQ, int pos0, int nkv, int half,
                                        float eps, const int* __restrict__ ci, int block, int prefix, int local,
                                        int remote)
{
    PDL_PRO();
    if (ci) pos0 = ci[0];
    __shared__ float xs[HD];
    __shared__ float red[32];
    const int u = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int NW = blockDim.x >> 5;
    const bool isq = u < nkv;
    // no index query for a row that attends to its whole past (`hy_route_proj` made none)
    if (isq && !route_picks(pos0 + b, block, prefix, local, remote)) return;
    const float* src = RAW + (size_t)b * (nkv + 1) * HD + (size_t)u * HD;
    const float* nw = isq ? qn : kn;
    float s = 0.0f;
    for (int i = tid; i < HD; i += blockDim.x) {
        const float x = src[i];
        xs[i] = x;
        s = fmaf(x, x, s);
    }
    for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, o));
    if (lane == 0) red[warp] = s;
    __syncthreads();
    double tot = 0.0;
    for (int w = 0; w < NW; w++) tot += (double)red[w];
    const float inv = 1.0f / (float)sqrt(tot / (double)HD + (double)eps);
    __syncthreads();
    for (int i = tid; i < HD; i += blockDim.x) xs[i] = __fmul_rn(__fmul_rn(xs[i], inv), nw[i]);
    __syncthreads();
    const float* t = tab + (size_t)b * half * 2;
    for (int d = tid; d < HD; d += blockDim.x) {
        float val;
        if (d < half) {
            const float sn = t[2 * d], c = t[2 * d + 1];
            val = __fsub_rn(__fmul_rn(xs[d], c), __fmul_rn(xs[d + half], sn));
        } else if (d < 2 * half) {
            const int i = d - half;
            const float sn = t[2 * i], c = t[2 * i + 1];
            val = __fadd_rn(__fmul_rn(xs[i], sn), __fmul_rn(xs[d], c));
        } else {
            val = xs[d];
        }
        if (isq)
            IQ[((size_t)b * nkv + u) * HD + d] = val;
        else
            IK[(size_t)(pos0 + b) * HD + d] = f2h_sat(val);
    }
}

// The candidates' scores of every (KV group, row) of the call: grid block x
// is candidate block `cb0 + x` of row y, for every KV group at once; a
// candidate's score is its largest token score q . k (a thread a token), into
// SC [row][group][nblk]. A token's key is read and widened once for all the
// groups (a block a group read it `nkv` times: 10 of a token's 34 ms after
// 30 000 positions); each group's sum runs over the channels in the order it
// always did. The candidates of a row are the blocks wholly past the prefix
// and wholly before its local window; a row whose candidates do not outnumber
// `remote` scores nothing (`hy_route_sel` routes every block for it).
#define ROUTE_G 8
extern "C" __global__ void hy_route_score(const float* __restrict__ IQ, const u16* __restrict__ IK,
                                          float* __restrict__ SC, int pos0, int nkv, int block, int prefix, int local,
                                          int remote, int nblk, int cb0, const int* __restrict__ ci)
{
    PDL_PRO();
    if (ci) pos0 = ci[0];
    const int cb = cb0 + (int)blockIdx.x, b = blockIdx.y;
    const int pos = pos0 + b, cur = pos / block;
    const int local0 = max(cur + 1 - local, 0);
    if (cb < prefix || cb >= local0 || cb >= nblk || local0 - prefix <= remote || nkv > ROUTE_G) return;
    __shared__ float qs[ROUTE_G][HD];
    __shared__ float red[ROUTE_G][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    for (int i = tid; i < nkv * HD; i += blockDim.x) qs[i / HD][i % HD] = IQ[(size_t)b * nkv * HD + i];
    __syncthreads();
    float m[ROUTE_G];
#pragma unroll
    for (int g = 0; g < ROUTE_G; g++) m[g] = -INF;
    for (int t = tid; t < block; t += blockDim.x) {
        const u16* kr = IK + ((size_t)cb * block + t) * HD;
        float a[ROUTE_G];
#pragma unroll
        for (int g = 0; g < ROUTE_G; g++) a[g] = 0.0f;
        for (int d = 0; d < HD; d += 8) {
            float kv[8];
            h8(kr + d, kv);
            for (int g = 0; g < nkv; g++) {
#pragma unroll
                for (int e = 0; e < 8; e++) a[g] = fmaf(qs[g][d + e], kv[e], a[g]);
            }
        }
        for (int g = 0; g < nkv; g++) m[g] = fmaxf(m[g], a[g]);
    }
    for (int g = 0; g < nkv; g++) {
        float v = m[g];
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
        if (lane == 0) red[g][warp] = v;
    }
    __syncthreads();
    if (tid < nkv) {
        float v = red[tid][0];
        for (int w = 1; w < NW; w++) v = fmaxf(v, red[tid][w]);
        SC[((size_t)b * nkv + tid) * nblk + cb] = v;
    }
}

// The routed blocks of every (KV group, row) of the call, a block a pair:
// the prefix, the local window and the best `remote` (at most 16) candidates
// by `hy_route_score` (ties to the lower block); while the candidates do
// not outnumber `remote`, every block up to the row's own.
extern "C" __global__ void hy_route_sel(const float* __restrict__ SC, u32* __restrict__ BM, int pos0, int nkv,
                                        int block, int prefix, int local, int remote, int mw, int nblk,
                                        const int* __restrict__ ci)
{
    PDL_PRO();
    if (ci) pos0 = ci[0];
    const int g = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int pos = pos0 + b, cur = pos / block;
    const int local0 = max(cur + 1 - local, 0);
    u32* out = BM + ((size_t)b * nkv + g) * mw;
    if (local0 - prefix <= remote) {
        for (int w = tid; w < mw; w += blockDim.x) {
            const int lo = w * 32;
            out[w] = lo > cur ? 0u : (cur - lo >= 31 ? FULL : (FULL >> (31 - (cur - lo))));
        }
        return;
    }
    for (int w = tid; w < mw; w += blockDim.x) out[w] = 0u;
    __syncthreads();
    if (tid != 0) return;
    const float* sc = SC + ((size_t)b * nkv + g) * nblk;
    // the best candidates so far, descending
    float vals[16];
    int ids[16];
    int cnt = 0;
    const int R = min(remote, 16);
    for (int cb = prefix; cb < local0; cb++) {
        const float m = sc[cb];
        if (cnt < R || m > vals[R - 1]) {
            int j = min(cnt, R - 1);
            while (j > 0 && vals[j - 1] < m) {
                vals[j] = vals[j - 1];
                ids[j] = ids[j - 1];
                j--;
            }
            vals[j] = m;
            ids[j] = cb;
            cnt = min(cnt + 1, R);
        }
    }
    for (int k = 0; k < min(prefix, cur + 1); k++) out[k >> 5] |= 1u << (k & 31);
    for (int k = max(local0, prefix); k <= cur; k++) out[k >> 5] |= 1u << (k & 31);
    for (int k = 0; k < cnt; k++) out[ids[k] >> 5] |= 1u << (ids[k] & 31);
}

// ------------------------------------------------- the far field of a turbo file
//
// A sealed layer (`nystrom.rs`) keeps its near rows (the sinks with the rows
// kept exact, then the ring of the window) as an f16 mirror [row][kv head][HD]
// that the decode attention reads, and each head's far accumulators: QT
// [nh][m][HD] query landmarks, KT [nkv][m][HD] key landmarks, MU [nh][m][m]
// the landmark inverse, MZ [nh][2m] the running maxima then the far mass at
// that scale, TH [nh][m][HD] the far numerator at that scale (attn.cu's
// kernels, reading the call record: ci[6] the ring row a new key replaces,
// ci[7] whether the far field holds keys yet).

// The ring row a new key is about to replace goes into each head's far
// accumulators. A block a KV group, a thread per (head of the group, landmark).
extern "C" __global__ void hy_far_insert(const u16* __restrict__ NK, const u16* __restrict__ NV,
                                         const float* __restrict__ QT, float* __restrict__ MZ, float* __restrict__ TH,
                                         const int* __restrict__ ci, int m, int nkv, float scale)
{
    PDL_PRO();
    // a warp per (KV head g, its head j, landmark i): the key's dot product
    // across the lanes, then the head's far numerator row by the lanes
    const int wg = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (wg >= nkv * HPK * m) return;
    const int g = wg / (HPK * m), r = wg - g * (HPK * m), j = r / m, i = r - j * m;
    const int row = ci[6];
    const int h = g * HPK + j;
    const u16* k = NK + ((size_t)row * nkv + g) * HD;
    const u16* v = NV + ((size_t)row * nkv + g) * HD;
    const float* qt = QT + ((size_t)h * m + i) * HD;
    float l = 0.0f;
    for (int d = lane; d < HD; d += 32) l = fmaf(qt[d], h2f(k[d]), l);
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(FULL, l, o);
    l *= scale;
    float* mz = MZ + (size_t)h * 2 * m;
    float mm = mz[i], z = mz[m + i], rs = 1.0f;
    if (l > mm) {
        rs = expf(mm - l);
        z *= rs;
        mm = l;
    }
    const float e = expf(l - mm);
    __syncwarp();
    if (lane == 0) {
        mz[i] = mm;
        mz[m + i] = z + e;
    }
    float* th = TH + ((size_t)h * m + i) * HD;
    for (int d = lane; d < HD; d += 32) th[d] = th[d] * rs + e * h2f(v[d]);
}

// The far part of one row's attention, a block a query head: block `nblk`
// (after the near rows' blocks) of P and E and maximum `nblk` of Mx
// (`o1_far_prep` of attn.cu, over the call record's geometry).
// The far part of a row's attention over a sealed layer, a block a query head
// (256 threads): block `nblk` (after the near rows' blocks) of P and E and
// maximum `nblk` of Mx (`o1_far_prep` of attn.cu, over the call record's
// geometry). Row b of B (a verify window's rows: b sees ci[0] + 1 + b near
// keys, the window's earlier rows among them, and the far field as it stood
// before the window). One body for both, so a window's row and a decode step
// of it agree to the bit.
__device__ __forceinline__ void far_prep_body(const float* __restrict__ q, const float* __restrict__ KT,
                                              const float* __restrict__ MU, const float* __restrict__ MZ,
                                              const float* __restrict__ TH, float* __restrict__ Mx,
                                              float* __restrict__ P, float* __restrict__ E,
                                              const int* __restrict__ ci, int m, int nh, float scale, int rect_fm,
                                              int B, int b)
{
    __shared__ float sf[64];
    __shared__ float su[64];
    __shared__ float sc[2];
    const int keys = ci[0] + 1 + b, rb = ci[2], nbcap = ci[4], far_on = ci[7];
    const int nblk = (keys + rb - 1) / rb;
    const int h = blockIdx.x, g = h / HPK, j = h - g * HPK, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int NW = blockDim.x >> 5;
    const float* mz = MZ + (size_t)h * 2 * m;
    float* Mxb = Mx + (size_t)b * nh * nbcap;
    float* Pb = P + (size_t)b * nbcap * nh * HD;
    float* Eb = E + (size_t)b * nbcap * nh;
    if (far_on) {
        const float* qh = q + (((size_t)g * B + b) * HPK + j) * HD;
        for (int a = warp; a < m; a += NW) {
            const float* kt = KT + ((size_t)g * m + a) * HD;
            float s = 0.0f;
            for (int d = lane; d < HD; d += 32) s = fmaf(qh[d], kt[d], s);
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
            if (lane == 0) sf[a] = s * scale;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float c = -INF, f = -INF;
        for (int bb = 0; bb < nblk; bb++) c = fmaxf(c, Mxb[(size_t)h * nbcap + bb]);
        if (far_on) {
            for (int a = 0; a < m; a++) f = fmaxf(f, sf[a]);
            for (int bb = 0; bb < m; bb++) c = fmaxf(c, f + mz[bb]);
        }
        sc[0] = f;
        sc[1] = c;
    }
    __syncthreads();
    const float f = sc[0], call = sc[1];
    if (far_on && tid < m) sf[tid] = expf(sf[tid] - f);
    __syncthreads();
    if (far_on && tid < m) {
        const float* mu = MU + (size_t)h * m * m;
        float s = 0.0f;
        for (int a = 0; a < m; a++) s += sf[a] * mu[a * m + tid];
        if (rect_fm) s = fmaxf(s, 0.0f);
        su[tid] = s * expf(f + mz[tid] - call);
    }
    __syncthreads();
    if (tid == 0) {
        float den = 0.0f;
        if (far_on)
            for (int bb = 0; bb < m; bb++) den += su[bb] * mz[m + bb];
        sc[0] = den;
    }
    __syncthreads();
    const float den = sc[0];
    const bool have = far_on && den >= 0.0f;
    for (int d = tid; d < HD; d += blockDim.x) {
        float s = 0.0f;
        if (have) {
            const float* th = TH + (size_t)h * m * HD + d;
            for (int bb = 0; bb < m; bb++) s += su[bb] * th[(size_t)bb * HD];
        }
        Pb[((size_t)nblk * nh + h) * HD + d] = s;
    }
    if (tid == 0) {
        Eb[(size_t)nblk * nh + h] = have ? den : 0.0f;
        Mxb[(size_t)h * nbcap + nblk] = call;
    }
}

extern "C" __global__ void hy_far_prep_b(const float* __restrict__ q, const float* __restrict__ KT,
                                         const float* __restrict__ MU, const float* __restrict__ MZ,
                                         const float* __restrict__ TH, float* __restrict__ Mx,
                                         float* __restrict__ P, float* __restrict__ E,
                                         const int* __restrict__ ci, int m, int nh, float scale, int rect_fm, int B)
{
    PDL_PRO();
    far_prep_body(q, KT, MU, MZ, TH, Mx, P, E, ci, m, nh, scale, rect_fm, B, blockIdx.y);
}

extern "C" __global__ void hy_far_prep(const float* __restrict__ q, const float* __restrict__ KT,
                                       const float* __restrict__ MU, const float* __restrict__ MZ,
                                       const float* __restrict__ TH, float* __restrict__ Mx,
                                       float* __restrict__ P, float* __restrict__ E,
                                       const int* __restrict__ ci, int m, int nh, float scale, int rect_fm)
{
    PDL_PRO();
    far_prep_body(q, KT, MU, MZ, TH, Mx, P, E, ci, m, nh, scale, rect_fm, 1, 0);
}

// ------------------------------------------------- a sealed prompt chunk on the GEMMs
//
// A prompt read past a seal (`big` over a sealed layer): the chunk's rows sit
// after the near rows of the far-field mirror, the near part of their
// attention goes by the same batched GEMMs as an exact layer's, and the far
// part comes from the landmarks, a row at a time:

// Row b's far part for head h at its own scale: FM [B][nh] the scale (the
// largest far logit bound, as `far_prep_body`'s), FZ [B][nh] the far mass and
// FN [B][nh][HD] the far numerator at that scale. A block (head, row), 256
// threads; the arithmetic of `far_prep_body` without the near blocks.
extern "C" __global__ void hy_far_rows(const float* __restrict__ q, const float* __restrict__ KT,
                                       const float* __restrict__ MU, const float* __restrict__ MZ,
                                       const float* __restrict__ TH, float* __restrict__ FM,
                                       float* __restrict__ FZ, float* __restrict__ FN,
                                       int m, int nh, float scale, int rect_fm, int B)
{
    PDL_PRO();
    __shared__ float sf[64];
    __shared__ float su[64];
    __shared__ float sc[2];
    const int h = blockIdx.x, b = blockIdx.y, g = h / HPK, j = h - g * HPK, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int NW = blockDim.x >> 5;
    const float* mz = MZ + (size_t)h * 2 * m;
    const float* qh = q + (((size_t)g * B + b) * HPK + j) * HD;
    for (int a = warp; a < m; a += NW) {
        const float* kt = KT + ((size_t)g * m + a) * HD;
        float s = 0.0f;
        for (int d = lane; d < HD; d += 32) s = fmaf(qh[d], kt[d], s);
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
        if (lane == 0) sf[a] = s * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float f = -INF, c = -INF;
        for (int a = 0; a < m; a++) f = fmaxf(f, sf[a]);
        for (int bb = 0; bb < m; bb++) c = fmaxf(c, f + mz[bb]);
        sc[0] = f;
        sc[1] = c;
    }
    __syncthreads();
    const float f = sc[0], call = sc[1];
    if (tid < m) sf[tid] = expf(sf[tid] - f);
    __syncthreads();
    if (tid < m) {
        const float* mu = MU + (size_t)h * m * m;
        float s = 0.0f;
        for (int a = 0; a < m; a++) s += sf[a] * mu[a * m + tid];
        if (rect_fm) s = fmaxf(s, 0.0f);
        su[tid] = s * expf(f + mz[tid] - call);
    }
    __syncthreads();
    if (tid == 0) {
        float den = 0.0f;
        for (int bb = 0; bb < m; bb++) den += su[bb] * mz[m + bb];
        sc[0] = den;
    }
    __syncthreads();
    const float den = sc[0];
    const bool have = den >= 0.0f;
    for (int d = tid; d < HD; d += blockDim.x) {
        float s = 0.0f;
        if (have) {
            const float* th = TH + (size_t)h * m * HD + d;
            for (int bb = 0; bb < m; bb++) s += su[bb] * th[(size_t)bb * HD];
        }
        FN[((size_t)b * nh + h) * HD + d] = s;
    }
    if (tid == 0) {
        FM[(size_t)b * nh + h] = call;
        FZ[(size_t)b * nh + h] = have ? den : 0.0f;
    }
}

// `hy_softmax_h` with a far part. The weights stay at the near maximum (f16
// keeps its precision), and the row's two factors go beside the mass: fa the
// near part's (exp(near max - max)), fc the far numerator's (exp(FM - max)),
// isum one over the whole mass. FM/FZ point at the sub-chunk's first row.
extern "C" __global__ void hy_softmax_hf(const float* __restrict__ S, u16* __restrict__ P, float* __restrict__ isum,
                                         float* __restrict__ fa, float* __restrict__ fc, int L, int pos0, int col_base,
                                         int hpk, int cols, int istride, const float* __restrict__ FM,
                                         const float* __restrict__ FZ, int nh)
{
    PDL_PRO();
    __shared__ float red[32];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const float* s = S + (size_t)blockIdx.x * L;
    u16* p = P + (size_t)blockIdx.x * L;
    const int gk = (int)blockIdx.x / cols, r = (int)blockIdx.x - gk * cols;
    const int b = r / hpk, h = gk * hpk + (r - b * hpk);
    const int pq = pos0 + b;
    const int hi = pq - col_base;
    float m = -INF;
    for (int c = tid; c <= hi && c < L; c += T) m = fmaxf(m, s[c]);
    for (int k = 16; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, k));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = -INF;
    for (int k = 0; k < NW; k++) m = fmaxf(m, red[k]);
    __syncthreads();
    float sum = 0.0f;
    for (int c = tid; c < L; c += T) {
        float e = 0.0f;
        if (c <= hi) {
            e = expf(s[c] - m);
            sum += e;
        }
        p[c] = f2h(e);
    }
    for (int k = 16; k > 0; k >>= 1) sum += __shfl_xor_sync(FULL, sum, k);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        sum = 0.0f;
        for (int k = 0; k < NW; k++) sum += red[k];
        float a = 1.0f, cf = 0.0f, fz = 0.0f;
        if (FM) {
            const float fm = FM[(size_t)b * nh + h], mm = fmaxf(m, fm);
            a = expf(m - mm);
            cf = expf(fm - mm);
            fz = FZ[(size_t)b * nh + h];
        }
        const float tot = a * sum + cf * fz;
        const size_t ix = (size_t)gk * istride + r;
        isum[ix] = tot > 0.0f ? 1.0f / tot : 1.0f;
        fa[ix] = a;
        fc[ix] = cf;
    }
}

// `hy_attn_out` with the far numerator: (fa * near + fc * far) * isum.
extern "C" __global__ void hy_attn_out_f(const float* __restrict__ aog, const float* __restrict__ isum,
                                         const float* __restrict__ fa, const float* __restrict__ fc,
                                         const float* __restrict__ FN, const float* __restrict__ gate,
                                         void* __restrict__ ao, int nh, int B, int half)
{
    PDL_PRO();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)B * nh * HD) return;
    const int d = (int)(i % HD);
    const size_t bh = i / HD;
    const int h = (int)(bh % nh), b = (int)(bh / nh);
    const int g = h / HPK, j = h - g * HPK;
    const size_t ix = (size_t)g * B * HPK + (size_t)b * HPK + j;
    float v = aog[(((size_t)g * B + b) * HPK + j) * HD + d] * fa[ix];
    if (FN) v = fmaf(fc[ix], FN[((size_t)b * nh + h) * HD + d], v);
    v *= isum[ix];
    if (gate) v *= sigm(gate[i]);
    stf(ao, i, v, half);
}

// Rows `idx` of a layer's K/V rows (`words` u32 each) into a tile, a block a row: what a seal's far sums read, in the
// order of the replay, without the way over the host.
extern "C" __global__ void hy_far_gather(const u32* __restrict__ K, const u32* __restrict__ V, const u32* __restrict__ idx,
                                         u32* __restrict__ OK, u32* __restrict__ OV, int words)
{
    const size_t s = (size_t)idx[blockIdx.x] * words, d = (size_t)blockIdx.x * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
        OK[d + i] = K[s + i];
        OV[d + i] = V[s + i];
    }
}

// What a prompt's last rows look at (`look_rows`), a KV head at a time: S is [query][t] scores over a tile of keys.
extern "C" __global__ void hy_look_q(const float* __restrict__ q, u16* __restrict__ out, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2h(q[i]);
}

// The first pass: a query's largest score so far and the sum of e^(score - largest), over the tiles.
extern "C" __global__ void hy_look_sum(const float* __restrict__ S, float* __restrict__ MZ, int t, int first)
{
    __shared__ float sm[256], sz[256];
    const int tid = threadIdx.x;
    const float* s = S + (size_t)blockIdx.x * t;
    float mm = -INF, z = 0.0f;
    for (int i = tid; i < t; i += blockDim.x) {
        const float l = s[i];
        if (l > mm) {
            z *= expf(mm - l);
            mm = l;
        }
        z += expf(l - mm);
    }
    sm[tid] = mm;
    sz[tid] = z;
    __syncthreads();
    if (tid == 0) {
        float* mz = MZ + 2 * (size_t)blockIdx.x;
        float M = first ? -INF : mz[0], Z = 0.0f;
        for (int i = 0; i < blockDim.x; i++) M = fmaxf(M, sm[i]);
        if (!first) Z = mz[1] * expf(mz[0] - M);
        for (int i = 0; i < blockDim.x; i++) Z += sz[i] * expf(sm[i] - M);
        mz[0] = M;
        mz[1] = Z;
    }
}

// The second: every key a query gives `cut` of its attention or more takes that share.
extern "C" __global__ void hy_look_add(const float* __restrict__ S, const float* __restrict__ MZ, float* __restrict__ L, int t, float cut)
{
    const float* s = S + (size_t)blockIdx.x * t;
    const float mm = MZ[2 * (size_t)blockIdx.x], z = MZ[2 * (size_t)blockIdx.x + 1];
    for (int i = threadIdx.x; i < t; i += blockDim.x) {
        const float p = expf(s[i] - mm) / z;
        if (p >= cut) atomicAdd(L + i, p);
    }
}

// The chunk's commit: E ring rows, the oldest first (slots ns + (head0 + t) % w),
// into each head's far accumulators, row after row as `hy_far_insert` takes
// one. A warp per (KV head, its head, landmark), the landmark and its
// numerator row in registers.
extern "C" __global__ void hy_far_insert_n(const u16* __restrict__ NK, const u16* __restrict__ NV,
                                           const float* __restrict__ QT, float* __restrict__ MZ, float* __restrict__ TH,
                                           int m, int nkv, float scale, int ns, int w, int head0, int E)
{
    PDL_PRO();
    const int wg = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (wg >= nkv * HPK * m) return;
    const int g = wg / (HPK * m), r = wg - g * (HPK * m), j = r / m, i = r - j * m;
    const int h = g * HPK + j;
    const float* qt = QT + ((size_t)h * m + i) * HD;
    float* th = TH + ((size_t)h * m + i) * HD;
    float qr[DPL], acc[DPL];
#pragma unroll
    for (int k = 0; k < DPL; k++) {
        qr[k] = qt[lane + 32 * k];
        acc[k] = th[lane + 32 * k];
    }
    float* mz = MZ + (size_t)h * 2 * m;
    float mm = mz[i], z = mz[m + i];
    for (int t = 0; t < E; t++) {
        const int row = ns + (head0 + t) % w;
        const u16* k = NK + ((size_t)row * nkv + g) * HD;
        const u16* v = NV + ((size_t)row * nkv + g) * HD;
        float l = 0.0f;
#pragma unroll
        for (int kk = 0; kk < DPL; kk++) l = fmaf(qr[kk], h2f(k[lane + 32 * kk]), l);
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(FULL, l, o);
        l *= scale;
        float rs = 1.0f;
        if (l > mm) {
            rs = expf(mm - l);
            z *= rs;
            mm = l;
        }
        const float e = expf(l - mm);
        z = z + e;
#pragma unroll
        for (int kk = 0; kk < DPL; kk++) acc[kk] = acc[kk] * rs + e * h2f(v[lane + 32 * kk]);
    }
    if (lane == 0) {
        mz[i] = mm;
        mz[m + i] = z;
    }
#pragma unroll
    for (int k = 0; k < DPL; k++) th[lane + 32 * k] = acc[k];
}


// ------------------------------------------------------------- MoE
//
// A routed FFN inside the token graph. The router's logits and the shared
// expert's gate come from `hy_moe_router`; `hy_moe_select` picks every row's
// top k and lays the union of the picked experts out as the launch's slots:
// per slot the gate/up and the down job of its expert (the layer's job
// templates, outputs at slot offsets), and the mixing weight of every (row,
// slot), 0 where the row did not pick that expert. Two tensor-core launches
// then run every slot (`hy_mmp_*`, the down jobs reading their own slot's
// planes through `xoff`), and `hy_moe_combine` adds the mixture (and the
// shared expert) to the stream. Nothing leaves the card, so the layer is
// captured with the rest of the token.

// logits[r][e] = Wr[e] . xn[r] for e < E; with `sgw` the shared gate's
// pre-sigmoid score sg[r] (as row E). A warp a router row.
extern "C" __global__ void hy_moe_router(const float* __restrict__ xn, const float* __restrict__ Wr,
                                         const float* __restrict__ sgw, float* __restrict__ logits,
                                         float* __restrict__ sg, int n, int E, int hidden)
{
    PDL_PRO();
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (e > E || (e == E && !sgw)) return;
    const float* w = e < E ? Wr + (size_t)e * hidden : sgw;
    // a row a grid row
    {
        const int r = blockIdx.y;
        const float* x = xn + (size_t)r * hidden;
        float acc = 0.0f;
        for (int i = lane; i < hidden; i += 32) acc = fmaf(w[i], x[i], acc);
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(FULL, acc, o);
        if (lane == 0) {
            if (e < E) logits[(size_t)r * E + e] = acc;
            else sg[r] = acc;
        }
    }
}

__device__ __forceinline__ void moe_argmax(float& v, int& i)
{
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(FULL, v, o);
        const int i2 = __shfl_xor_sync(FULL, i, o);
        if (v2 > v || (v2 == v && i2 < i)) {
            v = v2;
            i = i2;
        }
    }
}

// One block, a warp a row (n <= 16 warps); E <= 1024 experts, k <= 64,
// S <= 1024 slots. A row's scores sit in its lanes' registers and its top k
// are k warp-wide argmax shuffles; the union is laid out by one thread.
// flags: bit0 renormalize the picked weights, bit1 sigmoid scores (else a
// softmax), bit2 a selection bias on the sigmoid ranking key, bit5 the
// sigmoid renormalization floor is 1e-20 (else 1e-6), bit6 `bias` is 2E wide: the selection bias, then a
// weight factor per expert applied after the renormalization (an absent expert's 0).
extern "C" __global__ void hy_moe_select(const float* __restrict__ logits, const float* __restrict__ bias, int n, int E,
                                         int k, int flags, float route_scale, const HyJob* __restrict__ gu_t,
                                         const HyJob* __restrict__ dn_t, HyJob* __restrict__ gu_a,
                                         HyJob* __restrict__ dn_a, float* __restrict__ wsel, int S, u64 qq0, u64 qq1,
                                         int pstride, u64 dnS, int hidden, int bpj_gu, int bpj_dn)
{
    PDL_PRO();
    __shared__ int slot_of[1024];
    __shared__ int U[1024];
    __shared__ int pick[16][64];
    __shared__ float pw[16][64];
    __shared__ int used;
    const int tid = threadIdx.x, lane = tid & 31, r = tid >> 5;
    const bool sigm = (flags & 2) != 0;
    for (int e = tid; e < E; e += blockDim.x) slot_of[e] = -1;
    for (int i = tid; i < n * S; i += blockDim.x) wsel[i] = 0.0f;
    if (n == 1 && (flags & 2) && blockDim.x == 512 && k <= 64) {
        // a decode row: its keys sorted at once (bitonic, 1024 slots, a pair a
        // thread) instead of k warp-wide argmax rounds; the same order — the
        // larger key first, the smaller expert on a tie
        __shared__ float sk[1024];
        __shared__ int si[1024];
        for (int e = tid; e < 1024; e += 512) {
            float kk = -3.0e38f;
            if (e < E) {
                kk = 1.0f / (1.0f + expf(-logits[e]));
                if ((flags & 4) && bias) kk += bias[e];
            }
            sk[e] = kk;
            si[e] = e < E ? e : 0x7fffffff;
        }
        __syncthreads();
        for (int size = 2; size <= 1024; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                const int i = 2 * tid - (tid & (stride - 1)), j = i + stride;
                const float ka = sk[i], kb = sk[j];
                const int ia = si[i], ib = si[j];
                const bool a_first = ka > kb || (ka == kb && ia < ib);
                if (((i & size) == 0) != a_first) {
                    sk[i] = kb;
                    sk[j] = ka;
                    si[i] = ib;
                    si[j] = ia;
                }
                __syncthreads();
            }
        }
        if (tid < k) {
            pick[0][tid] = si[tid];
            pw[0][tid] = 1.0f / (1.0f + expf(-logits[si[tid]]));
        }
    } else if (r < n) {
        const float* L = logits + (size_t)r * E;
        float key[32], lg[32];
#pragma unroll
        for (int q = 0; q < 32; q++) {
            const int e = lane + 32 * q;
            lg[q] = e < E ? L[e] : -3.0e38f;
        }
        float mx = -3.0e38f, sum = 0.0f;
        if (!sigm) {
#pragma unroll
            for (int q = 0; q < 32; q++) mx = fmaxf(mx, lg[q]);
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, o));
#pragma unroll
            for (int q = 0; q < 32; q++)
                if (lane + 32 * q < E) sum += expf(lg[q] - mx);
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(FULL, sum, o);
        }
#pragma unroll
        for (int q = 0; q < 32; q++) {
            const int e = lane + 32 * q;
            float kk = lg[q];
            if (sigm && e < E) {
                kk = 1.0f / (1.0f + expf(-kk));
                if ((flags & 4) && bias) kk += bias[e];
            }
            key[q] = e < E ? kk : -3.0e38f;
        }
        for (int j = 0; j < k; j++) {
            float best = -3.0e38f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int q = 0; q < 32; q++) {
                const int e = lane + 32 * q;
                if (key[q] > best || (key[q] == best && e < bi)) {
                    best = key[q];
                    bi = e;
                }
            }
            moe_argmax(best, bi);
            // the owner lane takes the pick out of the running
#pragma unroll
            for (int q = 0; q < 32; q++)
                if (lane + 32 * q == bi) key[q] = -3.0e38f;
            if (lane == 0) {
                const float lb = L[bi];
                pick[r][j] = bi;
                pw[r][j] = sigm ? 1.0f / (1.0f + expf(-lb)) : expf(lb - mx) / sum;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        used = 0;
        for (int rr = 0; rr < n; rr++) {
            float tot = 0.0f;
            for (int j = 0; j < k; j++) tot += pw[rr][j];
            const float dn = sigm ? tot + ((flags & 32) ? 1e-20f : 1e-6f) : tot;
            for (int j = 0; j < k; j++) {
                float w = pw[rr][j];
                if (flags & 1) w = w / dn;
                w *= route_scale;
                const int e = pick[rr][j];
                if ((flags & 64) && bias) w *= bias[E + e];
                // an absent expert: no slot, nothing computed
                if ((flags & 64) && w == 0.0f) continue;
                int s = slot_of[e];
                if (s < 0 && used < S) {
                    s = used++;
                    slot_of[e] = s;
                    U[s] = e;
                }
                if (s >= 0) wsel[(size_t)rr * S + s] = w;
            }
        }
    }
    __syncthreads();
    for (int s = tid; s < S; s += blockDim.x) {
        const bool live = s < used;
        HyJob g = gu_t[live ? U[s] : 0];
        HyJob d = dn_t[live ? U[s] : 0];
        if (!live) {
            g.rows = 0;
            d.rows = 0;
        }
        g.y = qq0 + (u64)s * n * pstride * 2;
        g.res = qq1 + (u64)s * n * pstride * 2;
        g.ystride = pstride;
        g.blk0 = s * bpj_gu;
        g.xoff = 0;
        d.y = dnS + (u64)s * n * hidden * 4;
        d.res = 0;
        d.ystride = hidden;
        d.blk0 = s * bpj_dn;
        d.xoff = s * n * pstride;
        gu_a[s] = g;
        dn_a[s] = d;
    }
}

// A router row against an input row, a block (thread 0 gets the sum): float4
// loads, a lane's sum, the warps' in order. `hy_moe_route1` and
// `hy_moe_router4` share it, so a decode row and a verify call's rows get
// the same logits.
__device__ __forceinline__ float rdot_block(const float* __restrict__ w, const float* __restrict__ x, int hidden,
                                            float* rpart)
{
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nwp = blockDim.x >> 5;
    const float4* w4 = (const float4*)w;
    const float4* x4 = (const float4*)x;
    const int h4 = hidden >> 2;
    float a = 0.0f;
    // up to 8 float4s a thread, every load issued before the first sum (a warp
    // issues in order); the sum's order is the loop's
    int i0 = threadIdx.x;
    for (; i0 < h4; i0 += 8 * blockDim.x) {
        float4 u[8], v[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const int i = i0 + k * blockDim.x;
            if (i < h4) {
                u[k] = w4[i];
                v[k] = x4[i];
            }
        }
#pragma unroll
        for (int k = 0; k < 8; k++) {
            if (i0 + k * blockDim.x >= h4) break;
            a = fmaf(u[k].x, v[k].x, a);
            a = fmaf(u[k].y, v[k].y, a);
            a = fmaf(u[k].z, v[k].z, a);
            a = fmaf(u[k].w, v[k].w, a);
        }
    }
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(FULL, a, o);
    if (lane == 0) rpart[wp] = a;
    __syncthreads();
    float t = 0.0f;
    if (threadIdx.x == 0)
        for (int q = 0; q < nwp; q++) t += rpart[q];
    __syncthreads();
    return t;
}

// logits[r][e] = Wr[e] · xn[r] a block a (router row, input row): the
// decode route's arithmetic (`rdot_block`). Grid (E, n), 128 threads.
extern "C" __global__ void hy_moe_router4(const float* __restrict__ xn, const float* __restrict__ Wr,
                                          float* __restrict__ logits, int E, int hidden)
{
    PDL_PRO();
    __shared__ float rpart[32];
    const int e = blockIdx.x, r = blockIdx.y;
    const float t = rdot_block(Wr + (size_t)e * hidden, xn + (size_t)r * hidden, hidden, rpart);
    if (threadIdx.x == 0) logits[(size_t)r * E + e] = t;
}

// A decode row's router and selection in one launch (`hy_moe_router` with no
// shared gate, then `hy_moe_select`'s sigmoid path: flags bits 0, 2, 5; E <=
// 256 experts, k <= 32 picks, S == k slots): a block a router row; the last
// block to finish picks the top k by warp-wide argmax (the larger key first,
// the smaller expert on a tie: the select's order), writes the weights, lays
// out the slots' jobs and re-arms the counter. Grid E, 128-256 threads.
// Shared body for `hy_moe_route1` (r_hid == d_hid) and `hy_moe_route1_l` (latent MoE).
// Supports E <= 512, k <= 32, S == k, sigmoid (flags & 2), no shared gate, no wfac (flags & 64 == 0).
__device__ __forceinline__ void hy_moe_route1_body(const float* __restrict__ xn, const float* __restrict__ Wr,
        float* __restrict__ logits, int E, int r_hid, int d_hid, const float* __restrict__ bias, int k, int flags,
        float route_scale, const HyJob* __restrict__ gu_t, const HyJob* __restrict__ dn_t, HyJob* __restrict__ gu_a,
        HyJob* __restrict__ dn_a, float* __restrict__ wsel, int S, u64 qq0, u64 qq1, int pstride, u64 dnS,
        int bpj_gu, int bpj_dn, unsigned* __restrict__ counter)
{
    __shared__ int pick[32];
    __shared__ float pw[32];
    __shared__ int last;
    __shared__ float rpart[32];
    // a block a router row (`hy_moe_router4`'s arithmetic)
    for (int e = blockIdx.x; e < E; e += gridDim.x) {
        const float t = rdot_block(Wr + (size_t)e * r_hid, xn, r_hid, rpart);
        if (threadIdx.x == 0) logits[e] = t;
    }
    // only thread 0 wrote: its fence, its count
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(counter, 1u) == gridDim.x - 1;
        if (last) __threadfence();
    }
    __syncthreads();
    if (!last) return;
    // the picks by rank, every expert checked against all keys (a larger key
    // first, the smaller expert on a tie: the argmax order), E <= 512.
    __shared__ float keys[512];
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float kk = 1.0f / (1.0f + expf(-__ldcg(logits + e)));
        if ((flags & 4) && bias) kk += bias[e];
        keys[e] = kk;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float ke = keys[e];
        int rank = 0;
#pragma unroll 8
        for (int q = 0; q < E; q++) {
            const float kq = keys[q];
            rank += (kq > ke || (kq == ke && q < e)) ? 1 : 0;
        }
        if (rank < k) {
            pick[rank] = e;
            pw[rank] = 1.0f / (1.0f + expf(-__ldcg(logits + e)));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int j = 0; j < k; j++) tot += pw[j];
        const float dn = tot + ((flags & 32) ? 1e-20f : 1e-6f);
        for (int j = 0; j < k; j++) {
            float w = pw[j];
            if (flags & 1) w = w / dn;
            wsel[j] = w * route_scale;
        }
        *counter = 0u;
    }
    for (int s = threadIdx.x; s < S; s += blockDim.x) {
        HyJob g = gu_t[pick[s]];
        HyJob d = dn_t[pick[s]];
        g.y = qq0 + (u64)s * pstride * 2;
        g.res = qq1 + (u64)s * pstride * 2;
        g.ystride = pstride;
        g.blk0 = s * bpj_gu;
        g.xoff = 0;
        d.y = dnS + (u64)s * d_hid * 4;
        d.res = 0;
        d.ystride = d_hid;
        d.blk0 = s * bpj_dn;
        d.xoff = s * pstride;
        gu_a[s] = g;
        dn_a[s] = d;
    }
}

extern "C" __global__ void __launch_bounds__(256) hy_moe_route1(const float* __restrict__ xn, const float* __restrict__ Wr,
        float* __restrict__ logits, int E, int hidden, const float* __restrict__ bias, int k, int flags, float route_scale,
        const HyJob* __restrict__ gu_t, const HyJob* __restrict__ dn_t, HyJob* __restrict__ gu_a, HyJob* __restrict__ dn_a,
        float* __restrict__ wsel, int S, u64 qq0, u64 qq1, int pstride, u64 dnS, int bpj_gu, int bpj_dn,
        unsigned* __restrict__ counter)
{
    PDL_PRO();
    hy_moe_route1_body(xn, Wr, logits, E, hidden, hidden, bias, k, flags, route_scale, gu_t, dn_t, gu_a, dn_a,
                       wsel, S, qq0, qq1, pstride, dnS, bpj_gu, bpj_dn, counter);
}

extern "C" __global__ void __launch_bounds__(256) hy_moe_route1_l(const float* __restrict__ xn, const float* __restrict__ Wr,
        float* __restrict__ logits, int E, int r_hid, int d_hid, const float* __restrict__ bias, int k, int flags,
        float route_scale, const HyJob* __restrict__ gu_t, const HyJob* __restrict__ dn_t, HyJob* __restrict__ gu_a,
        HyJob* __restrict__ dn_a, float* __restrict__ wsel, int S, u64 qq0, u64 qq1, int pstride, u64 dnS,
        int bpj_gu, int bpj_dn, unsigned* __restrict__ counter)
{
    PDL_PRO();
    __shared__ int pick[32];
    __shared__ float pw[32];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // 1 warp per expert with coalesced float4 loads (grid = ceil(E / 8), 64 blocks for E = 512)
    const int e_row = blockIdx.x * 8 + warp;
    if (e_row < E) {
        const float4* w4 = (const float4*)(Wr + (size_t)e_row * r_hid);
        const float4* x4 = (const float4*)xn;
        const int h4 = r_hid >> 2;
        float acc = 0.0f;
        for (int i = lane; i < h4; i += 32) {
            const float4 u = w4[i], v = x4[i];
            acc = fmaf(u.x, v.x, acc);
            acc = fmaf(u.y, v.y, acc);
            acc = fmaf(u.z, v.z, acc);
            acc = fmaf(u.w, v.w, acc);
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(FULL, acc, o);
        if (lane == 0) logits[e_row] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(counter, 1u) == gridDim.x - 1;
        if (last) __threadfence();
    }
    __syncthreads();
    if (!last) return;
    // 512-element bitonic sort in 256 threads (larger key first, smaller expert on tie)
    __shared__ float sk[512];
    __shared__ int si[512];
    for (int e = tid; e < 512; e += 256) {
        float kk = -3.0e38f;
        if (e < E) {
            kk = 1.0f / (1.0f + expf(-__ldcg(logits + e)));
            if ((flags & 4) && bias) kk += bias[e];
        }
        sk[e] = kk;
        si[e] = e < E ? e : 0x7fffffff;
    }
    __syncthreads();
    for (int size = 2; size <= 512; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int i = 2 * tid - (tid & (stride - 1)), j = i + stride;
            const float ka = sk[i], kb = sk[j];
            const int ia = si[i], ib = si[j];
            const bool a_first = ka > kb || (ka == kb && ia < ib);
            if (((i & size) == 0) != a_first) {
                sk[i] = kb;
                sk[j] = ka;
                si[i] = ib;
                si[j] = ia;
            }
            __syncthreads();
        }
    }
    if (tid < k) {
        pick[tid] = si[tid];
        pw[tid] = 1.0f / (1.0f + expf(-__ldcg(logits + si[tid])));
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int j = 0; j < k; j++) tot += pw[j];
        const float dn = tot + ((flags & 32) ? 1e-20f : 1e-6f);
        for (int j = 0; j < k; j++) {
            float w = pw[j];
            if (flags & 1) w = w / dn;
            wsel[j] = w * route_scale;
        }
        *counter = 0u;
    }
    for (int s = tid; s < S; s += blockDim.x) {
        HyJob g = gu_t[pick[s]];
        HyJob d = dn_t[pick[s]];
        g.y = qq0 + (u64)s * pstride * 2;
        g.res = qq1 + (u64)s * pstride * 2;
        g.ystride = pstride;
        g.blk0 = s * bpj_gu;
        g.xoff = 0;
        d.y = dnS + (u64)s * d_hid * 4;
        d.res = 0;
        d.ystride = d_hid;
        d.blk0 = s * bpj_dn;
        d.xoff = s * pstride;
        gu_a[s] = g;
        dn_a[s] = d;
    }
}

// Hy4-flash's compact slots (a prompt chunk of the small path): every slot
// takes only the rows routed to it, `nr` of them in a row block of its own,
// instead of all `n` rows of the call with zero weights for the others. The
// slots' row blocks follow each other in slot order (`base`); `srow` names a
// compact row's call row (-1 past the last), `crow` / `cwt` a call row's
// compact rows and weights in slot order (the combine's own order), -1 past
// its picks. One block; the jobs' weights stay (the stream patches them).
extern "C" __global__ void hy_moe_compact(const float* __restrict__ wsel, int n, int S, int k, HyJob* __restrict__ gu_a,
                                          HyJob* __restrict__ dn_a, u64 qq0, u64 qq1, int pstride, u64 dnS, int hidden,
                                          int xs, int* __restrict__ srow, int* __restrict__ crow,
                                          float* __restrict__ cwt)
{
    PDL_PRO();
    __shared__ int cnt[1024];
    __shared__ int base[1025];
    const int tid = threadIdx.x;
    for (int s = tid; s < S; s += blockDim.x) {
        int c = 0;
        for (int r = 0; r < n; r++) c += wsel[(size_t)r * S + s] != 0.0f;
        cnt[s] = c;
    }
    __syncthreads();
    if (tid == 0) {
        int b = 0;
        for (int s = 0; s < S; s++) {
            base[s] = b;
            b += cnt[s];
        }
        base[S] = b;
    }
    __syncthreads();
    for (int s = tid; s < S; s += blockDim.x) {
        const int b = base[s];
        int i = 0;
        for (int r = 0; r < n; r++)
            if (wsel[(size_t)r * S + s] != 0.0f) srow[b + i++] = r;
        HyJob g = gu_a[s], d = dn_a[s];
        if (cnt[s] == 0) {
            g.rows = 0;
            d.rows = 0;
        }
        g.y = qq0 + (u64)b * pstride * 2;
        g.res = qq1 + (u64)b * pstride * 2;
        g.xoff = b * xs;
        g.nr = max(cnt[s], 1);
        d.y = dnS + (u64)b * hidden * 4;
        d.xoff = b * pstride;
        d.nr = max(cnt[s], 1);
        gu_a[s] = g;
        dn_a[s] = d;
    }
    for (int i = base[S] + tid; i < n * k; i += blockDim.x) srow[i] = -1;
    __syncthreads();
    if (tid < n) {
        const int r = tid;
        int j = 0;
        for (int s = 0; s < S && j < k; s++) {
            const float w = wsel[(size_t)r * S + s];
            if (w == 0.0f) continue;
            int idx = 0;
            for (int q = 0; q < r; q++) idx += wsel[(size_t)q * S + s] != 0.0f;
            crow[r * k + j] = base[s] + idx;
            cwt[r * k + j] = w;
            j++;
        }
        for (; j < k; j++) {
            crow[r * k + j] = -1;
            cwt[r * k + j] = 0.0f;
        }
    }
}

// The compact rows' input: row i of the planes is call row srow[i] (none past -1).
extern "C" __global__ void hy_rows_gather(const u16* __restrict__ p0, const u16* __restrict__ p1, int xs,
                                          const int* __restrict__ srow, u16* __restrict__ c0, u16* __restrict__ c1,
                                          int dim)
{
    PDL_PRO();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (e >= dim) return;
    const int r = srow[i];
    if (r < 0) return;
    c0[(size_t)i * xs + e] = p0[(size_t)r * xs + e];
    c1[(size_t)i * xs + e] = p1[(size_t)r * xs + e];
}

// `hy_moe_combine` over compact rows: h[r] += sum over its picks (slot order)
// of cwt * dnS[crow] — the same sum in the same order.
extern "C" __global__ void hy_moe_combine_c(float* __restrict__ h, const float* __restrict__ dnS,
                                            const int* __restrict__ crow, const float* __restrict__ cwt, int n,
                                            int hidden, int k)
{
    PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= hidden || r >= n) return;
    float acc = 0.0f;
    for (int j = 0; j < k; j++) {
        const int q = crow[r * k + j];
        if (q < 0) break;
        acc = fmaf(cwt[r * k + j], dnS[(size_t)q * hidden + i], acc);
    }
    h[(size_t)r * hidden + i] += acc;
}

// h[r] += sum over slots of wsel[r][s] * dnS[s][r] (+ the shared expert's
// output times its weight: sigmoid(sg[r]) under `gated`, else 1).
extern "C" __global__ void hy_moe_combine(float* __restrict__ h, const float* __restrict__ dnS,
                                          const float* __restrict__ wsel, const float* __restrict__ dsh,
                                          const float* __restrict__ sg, int gated, int n, int hidden, int S)
{
    PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= hidden || r >= n) return;
    float acc = 0.0f;
    for (int s = 0; s < S; s++) {
        const float w = wsel[(size_t)r * S + s];
        if (w != 0.0f) acc = fmaf(w, dnS[((size_t)s * n + r) * hidden + i], acc);
    }
    if (dsh) {
        const float w = gated ? 1.0f / (1.0f + expf(-sg[r])) : 1.0f;
        acc = fmaf(w, dsh[(size_t)r * hidden + i], acc);
    }
    h[(size_t)r * hidden + i] += acc;
}

// ---------------------------------------------- MoE on the prompt path
//
// A prompt chunk's routed FFN grouped by expert. `hy_moe_topk` picks every
// row's k experts and their mixing weights (`hy_moe_select`'s arithmetic);
// `hy_moe_group` (one block) sorts the (row, pick) entries by expert, in
// entry order, and writes a gate/up and a down job for every `rmax` rows of
// an expert (the job's row count in `nr`, its rows' planes at `xoff`);
// `hy_moe_gather` lays the picked rows out in that order as input planes;
// two tensor-core launches run the jobs; `hy_moe_gcombine` adds the weighted
// outputs (and the shared expert) to the stream.

// A warp a row: pidx[r][j], pwt[r][j] for its k picks.
extern "C" __global__ void hy_moe_topk(const float* __restrict__ logits, const float* __restrict__ bias, int n, int E,
                                       int k, int flags, float route_scale, int* __restrict__ pidx, float* __restrict__ pwt)
{
    PDL_PRO();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= n) return;
    const bool sigm = (flags & 2) != 0;
    const float* L = logits + (size_t)r * E;
    float key[32], lg[32];
#pragma unroll
    for (int q = 0; q < 32; q++) {
        const int e = lane + 32 * q;
        lg[q] = e < E ? L[e] : -3.0e38f;
    }
    float mx = -3.0e38f, sum = 0.0f;
    if (!sigm) {
#pragma unroll
        for (int q = 0; q < 32; q++) mx = fmaxf(mx, lg[q]);
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, o));
#pragma unroll
        for (int q = 0; q < 32; q++)
            if (lane + 32 * q < E) sum += expf(lg[q] - mx);
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(FULL, sum, o);
    }
#pragma unroll
    for (int q = 0; q < 32; q++) {
        const int e = lane + 32 * q;
        float kk = lg[q];
        if (sigm && e < E) {
            kk = 1.0f / (1.0f + expf(-kk));
            if ((flags & 4) && bias) kk += bias[e];
        }
        key[q] = e < E ? kk : -3.0e38f;
    }
    float tot = 0.0f;
    for (int j = 0; j < k; j++) {
        float best = -3.0e38f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int q = 0; q < 32; q++) {
            const int e = lane + 32 * q;
            if (key[q] > best || (key[q] == best && e < bi)) {
                best = key[q];
                bi = e;
            }
        }
        moe_argmax(best, bi);
#pragma unroll
        for (int q = 0; q < 32; q++)
            if (lane + 32 * q == bi) key[q] = -3.0e38f;
        if (lane == 0) {
            const float lb = L[bi];
            const float w = sigm ? 1.0f / (1.0f + expf(-lb)) : expf(lb - mx) / sum;
            pidx[(size_t)r * k + j] = bi;
            pwt[(size_t)r * k + j] = w;
            tot += w;
        }
    }
    if (lane == 0) {
        const float dn = sigm ? tot + ((flags & 32) ? 1e-20f : 1e-6f) : tot;
        // an absent expert's pick: weight 0 on the row's first present pick
        // (the grouping needs a real expert; it adds nothing)
        int fb = -1;
        if ((flags & 64) && bias)
            for (int j = 0; j < k; j++)
                if (bias[E + pidx[(size_t)r * k + j]] != 0.0f) {
                    fb = pidx[(size_t)r * k + j];
                    break;
                }
        for (int j = 0; j < k; j++) {
            float w = pwt[(size_t)r * k + j];
            if (flags & 1) w = w / dn;
            if ((flags & 64) && bias) {
                const float f = bias[E + pidx[(size_t)r * k + j]];
                w *= f;
                if (f == 0.0f && fb >= 0) pidx[(size_t)r * k + j] = fb;
            }
            pwt[(size_t)r * k + j] = w * route_scale;
        }
    }
}

// One block (E <= 1024): pos[i] = entry i's place in the expert-sorted order
// (an expert's entries in entry order), src[pos] = its row (i / k), and the
// jobs: per `rmax` rows of an expert a gate/up job from gu_t (input planes
// at its first row's place of the gathered rows, `hidden` a row; output
// planes qq0, qq1, `inter_s` a row) and a down job from dn_t (input the
// gate/up's planes, output ys, `hidden` floats a row); jobs past the count
// up to jmax are empty, their first blocks still ascending.
extern "C" __global__ void hy_moe_group(const int* __restrict__ pidx, int nk, int k, int E, int rmax, int jmax,
                                        const HyJob* __restrict__ gu_t, const HyJob* __restrict__ dn_t,
                                        HyJob* __restrict__ gu_a, HyJob* __restrict__ dn_a, int* __restrict__ pos,
                                        int* __restrict__ src, u64 qq0, u64 qq1, int hidden, int inter_s, u64 ys,
                                        int bpj_gu, int bpj_dn)
{
    PDL_PRO();
    __shared__ int cnt[1024], off[1024], jb0[1024];
    __shared__ int njobs;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    // a warp an expert: its entries by ballots, in entry order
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
            HyJob g = gu_t[e];
            g.y = qq0 + (u64)r0 * inter_s * 2;
            g.res = qq1 + (u64)r0 * inter_s * 2;
            g.ystride = inter_s;
            g.blk0 = j * bpj_gu;
            g.xoff = r0 * hidden;
            g.nr = nr;
            HyJob d = dn_t[e];
            d.y = ys + (u64)r0 * hidden * 4;
            d.res = 0;
            d.ystride = hidden;
            d.blk0 = j * bpj_dn;
            d.xoff = r0 * inter_s;
            d.nr = nr;
            // an expert not on this card (its table's marker, no weights): its
            // rows are computed elsewhere into ys, its jobs here are empty
            if (g.w == 0 || d.w == 0) g.rows = d.rows = 0;
            gu_a[j] = g;
            dn_a[j] = d;
        }
    }
    for (int j = njobs + tid; j < jmax; j += blockDim.x) {
        HyJob g = gu_t[0], d = dn_t[0];
        g.rows = 0;
        d.rows = 0;
        g.blk0 = j * bpj_gu;
        d.blk0 = j * bpj_dn;
        g.nr = 0;
        d.nr = 0;
        gu_a[j] = g;
        dn_a[j] = d;
    }
}

// `hy_moe_group` for E <= 256 experts, in parallel: every warp counts a
// contiguous share of the entries, the counts' prefix over the warps gives
// each warp its places within an expert, and a warp places its share 32
// entries at a time (a match of equal experts ranks them) — the same order
// (an expert's entries in entry order), the same places and jobs.
extern "C" __global__ void __launch_bounds__(1024) hy_moe_group2(const int* __restrict__ pidx, int nk, int k, int E, int rmax, int jmax,
                                        const HyJob* __restrict__ gu_t, const HyJob* __restrict__ dn_t,
                                        HyJob* __restrict__ gu_a, HyJob* __restrict__ dn_a, int* __restrict__ pos,
                                        int* __restrict__ src, u64 qq0, u64 qq1, int hidden, int inter_s, u64 ys,
                                        int bpj_gu, int bpj_dn)
{
    PDL_PRO();
    __shared__ int hist[32][256];
    __shared__ int cnt[256], off[256], jb0[256];
    __shared__ int njobs;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const int chunk = (nk + NW - 1) / NW;
    const int a = min(nk, warp * chunk), z = min(nk, a + chunk);
    for (int e = lane; e < E; e += 32) hist[warp][e] = 0;
    __syncwarp();
    for (int i = a + lane; i < z; i += 32) {
        const int e = pidx[i];
        if ((unsigned)e < (unsigned)E) atomicAdd(&hist[warp][e], 1);
    }
    __syncthreads();
    if (tid < E) {
        int c = 0;
        for (int w = 0; w < NW; w++) {
            const int h = hist[w][tid];
            hist[w][tid] = c;
            c += h;
        }
        cnt[tid] = c;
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
    if (tid < E)
        for (int w = 0; w < NW; w++) hist[w][tid] += off[tid];
    __syncthreads();
    for (int b = a; b < z; b += 32) {
        const int i = b + lane;
        const int pe = i < z ? pidx[i] : -1;
        const bool v = (unsigned)pe < (unsigned)E;
        const int e = v ? pe : -1 - lane;
        const unsigned m = __match_any_sync(FULL, e);
        if (v) {
            const int q = hist[warp][e] + __popc(m & ((1u << lane) - 1u));
            pos[i] = q;
            src[q] = i / k;
        }
        __syncwarp();
        if (v && lane == __ffs(m) - 1) hist[warp][e] += __popc(m);
        __syncwarp();
    }
    for (int e = tid; e < E; e += blockDim.x) {
        const int c = cnt[e];
        for (int ps = 0; ps * rmax < c; ps++) {
            const int j = jb0[e] + ps;
            if (j >= jmax) break;
            const int r0 = off[e] + ps * rmax, nr = min(rmax, c - ps * rmax);
            HyJob g = gu_t[e];
            g.y = qq0 + (u64)r0 * inter_s * 2;
            g.res = qq1 + (u64)r0 * inter_s * 2;
            g.ystride = inter_s;
            g.blk0 = j * bpj_gu;
            g.xoff = r0 * hidden;
            g.nr = nr;
            HyJob d = dn_t[e];
            d.y = ys + (u64)r0 * hidden * 4;
            d.res = 0;
            d.ystride = hidden;
            d.blk0 = j * bpj_dn;
            d.xoff = r0 * inter_s;
            d.nr = nr;
            // an expert not on this card (its table's marker, no weights): its
            // rows are computed elsewhere into ys, its jobs here are empty
            if (g.w == 0 || d.w == 0) g.rows = d.rows = 0;
            gu_a[j] = g;
            dn_a[j] = d;
        }
    }
    for (int j = njobs + tid; j < jmax; j += blockDim.x) {
        HyJob g = gu_t[0], d = dn_t[0];
        g.rows = 0;
        d.rows = 0;
        g.blk0 = j * bpj_gu;
        d.blk0 = j * bpj_dn;
        g.nr = 0;
        d.nr = 0;
        gu_a[j] = g;
        dn_a[j] = d;
    }
}

// The picked rows in sorted order as input planes: row q of the planes is
// row src[q] of xn [n][hidden] f32.
extern "C" __global__ void hy_moe_gather(const float* __restrict__ xn, const int* __restrict__ src, int total, int hidden,
                                         u16* __restrict__ p0, u16* __restrict__ p1, u16* __restrict__ p2)
{
    PDL_PRO();
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)total * hidden) return;
    const int q = (int)(idx / hidden), i = (int)(idx - (size_t)q * hidden);
    put3(p0, p1, p2, idx, xn[(size_t)src[q] * hidden + i]);
}

// h[r] += sum over its picks of pwt[r][j] * ys[pos[r][j]] (+ the shared
// expert's rows times sigmoid(sg[r]) under `gated`, else 1).
extern "C" __global__ void hy_moe_gcombine(float* __restrict__ h, const float* __restrict__ ys, const int* __restrict__ pos,
                                           const float* __restrict__ pwt, const float* __restrict__ dsh,
                                           const float* __restrict__ sg, int gated, int n, int k, int hidden)
{
    PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= hidden || r >= n) return;
    float acc = 0.0f;
    for (int j = 0; j < k; j++) acc = fmaf(pwt[(size_t)r * k + j], ys[(size_t)pos[(size_t)r * k + j] * hidden + i], acc);
    if (dsh) {
        const float w = gated ? 1.0f / (1.0f + expf(-sg[r])) : 1.0f;
        acc = fmaf(w, dsh[(size_t)r * hidden + i], acc);
    }
    h[(size_t)r * hidden + i] += acc;
}


// Gemma's sandwich norm: h[r] += rmsnorm(y[r]) * w (1 + w under `gemma`), a
// block a row; then, with `ls` given, the layer's scale on the whole row.
extern "C" __global__ void hy_norm_add(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ w,
                                       int hidden, float eps, int gemma)
{
    PDL_PRO();
    __shared__ float red[32];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const float* yr = y + (size_t)r * hidden;
    float s = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) s = fmaf(yr[i], yr[i], s);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    double tot = 0.0;
    for (int k = 0; k < NW; k++) tot += (double)red[k];
    const float inv = 1.0f / (float)sqrt(tot / (double)hidden + (double)eps);
    float* hr = h + (size_t)r * hidden;
    for (int i = tid; i < hidden; i += blockDim.x)
        hr[i] = __fadd_rn(hr[i], __fmul_rn(__fmul_rn(yr[i], inv), gemma ? 1.0f + w[i] : w[i]));
}

// `hy_norm_add` spread over the card as `hy_rmsnorm2` is: block (chunk, r)
// sums the squares of the whole row and adds its 1024 columns.
extern "C" __global__ void hy_norm_add2(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ w,
                                        int hidden, float eps, int gemma)
{
    PDL_PRO();
    __shared__ float red[32];
    const int chunk = blockIdx.x, r = blockIdx.y;
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const float* yr = y + (size_t)r * hidden;
    float s = 0.0f;
    for (int i = tid * 4; i < hidden; i += T * 4) {
        const float4 v = *(const float4*)(yr + i);
        s = fmaf(v.x, v.x, s);
        s = fmaf(v.y, v.y, s);
        s = fmaf(v.z, v.z, s);
        s = fmaf(v.w, v.w, s);
    }
    for (int k = 16; k > 0; k >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, k));
    if (lane == 0) red[warp] = s;
    __syncthreads();
    double tot = 0.0;
    for (int k = 0; k < NW; k++) tot += (double)red[k];
    const float inv = 1.0f / (float)sqrt(tot / (double)hidden + (double)eps);
    float* hr = h + (size_t)r * hidden;
    const int c1 = min(hidden, (chunk + 1) * 1024);
    for (int i = chunk * 1024 + tid; i < c1; i += T)
        hr[i] = __fadd_rn(hr[i], __fmul_rn(__fmul_rn(yr[i], inv), gemma ? 1.0f + w[i] : w[i]));
}

// h *= s over `total` values (Gemma-4's layer scalar).
extern "C" __global__ void hy_scale(float* __restrict__ h, float s, unsigned long long total)
{
    PDL_PRO();
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) h[i] *= s;
}


// LFM2's gated short convolution over n rows in order: y [n][ystride] holds
// each row's B | C | x (hidden each), the ring [channel][k - 1] (slot 0 the
// newest) the conv's history; row r's C * (taps . (B x, ring)) goes into the
// planes the out projection reads, and the ring moves row by row. A thread a
// channel; k <= 9.
extern "C" __global__ void hy_sconv(const float* __restrict__ y, int ystride, const float* __restrict__ taps,
                                    float* __restrict__ ring, int hidden, int k, int n, u16* __restrict__ p0,
                                    u16* __restrict__ p1, u16* __restrict__ p2, int pstride)
{
    PDL_PRO();
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hidden) return;
    const int rl = k - 1;
    float rg[8];
#pragma unroll
    for (int s = 0; s < 8; s++) rg[s] = s < rl ? ring[(size_t)ch * rl + s] : 0.0f;
    const float* t = taps + (size_t)ch * k;
    for (int r = 0; r < n; r++) {
        const float* yr = y + (size_t)r * ystride;
        const float bx = yr[ch] * yr[2 * hidden + ch];
        float acc = t[k - 1] * bx;
#pragma unroll
        for (int s = 0; s < 8; s++)
            if (s < rl) acc += t[k - 2 - s] * rg[s];
        put3(p0, p1, p2, (size_t)r * pstride + ch, yr[hidden + ch] * acc);
#pragma unroll
        for (int s = 7; s > 0; s--)
            if (s < rl) rg[s] = rg[s - 1];
        if (rl > 0) rg[0] = bx;
    }
#pragma unroll
    for (int s = 0; s < 8; s++)
        if (s < rl) ring[(size_t)ch * rl + s] = rg[s];
}


// `hy_sconv` for the prompt path: the convolution's rows as f16 [n][ostride]
// (the output GEMM's operand) instead of the small path's bf16 planes.
extern "C" __global__ void hy_sconv_h(const float* __restrict__ y, int ystride, const float* __restrict__ taps,
                                      float* __restrict__ ring, int hidden, int k, int n, u16* __restrict__ out,
                                      int ostride)
{
    PDL_PRO();
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hidden) return;
    const int rl = k - 1;
    float rg[8];
#pragma unroll
    for (int s = 0; s < 8; s++) rg[s] = s < rl ? ring[(size_t)ch * rl + s] : 0.0f;
    const float* t = taps + (size_t)ch * k;
    for (int r = 0; r < n; r++) {
        const float* yr = y + (size_t)r * ystride;
        const float bx = yr[ch] * yr[2 * hidden + ch];
        float acc = t[k - 1] * bx;
#pragma unroll
        for (int s = 0; s < 8; s++)
            if (s < rl) acc += t[k - 2 - s] * rg[s];
        out[(size_t)r * ostride + ch] = f2h_sat(yr[hidden + ch] * acc);
#pragma unroll
        for (int s = 7; s > 0; s--)
            if (s < rl) rg[s] = rg[s - 1];
        if (rl > 0) rg[0] = bx;
    }
#pragma unroll
    for (int s = 0; s < 8; s++)
        if (s < rl) ring[(size_t)ch * rl + s] = rg[s];
}

// The head-wise gate on the prompt path's f16 attention rows [n][nh·hd]:
// head h of row r times sigmoid(g[r][h]).
extern "C" __global__ void hy_head_gate_h(u16* __restrict__ ao, const float* __restrict__ g, int nh, int hd, int n)
{
    PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= nh * hd || r >= n) return;
    const size_t at = (size_t)r * nh * hd + i;
    const float s = 1.0f / (1.0f + expf(-g[(size_t)r * nh + i / hd]));
    ao[at] = f2h_sat(h2f(ao[at]) * s);
}

// Spark-X2.5 / LFM3's head-wise output gate on the attention's output planes
// (before the O projection): head h of row r times sigmoid(g[r][h]).
extern "C" __global__ void hy_head_gate(u16* __restrict__ p0, u16* __restrict__ p1, int pstride, const float* __restrict__ g,
                                        int nh, int hd, int n)
{
    PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= nh * hd || r >= n) return;
    const size_t at = (size_t)r * pstride + i;
    const float v = __fadd_rn(bf2f(p0[at]), bf2f(p1[at]));
    const float s = 1.0f / (1.0f + expf(-g[(size_t)r * nh + i / hd]));
    put3(p0, p1, p1, at, __fmul_rn(v, s));
}


// An int8 matrix (q8_2f / q8_row) as the tensor-core kernel's int8 tiles
// (kind 5): for tile t and group g, 32 lanes x 16 bytes; lane l = 4 gid + tig
// holds the elements of its eight A registers (s, m) — row gid + 8 (m & 1),
// columns 32 g + 16 s + 8 (m >> 1) + 2 tig and the next — register 2q + h at
// bytes 4q + 2h, 4q + 2h + 1. `pair`: a gate/up pair's rows as `hy_repack`
// maps them (8 rows of A, then the same 8 of B). The row scales and the
// column field stay apart (f32, hyb.rs).
extern "C" __global__ void hy_repack8(const signed char* __restrict__ bA, const signed char* __restrict__ bB, int pair,
                                      uint4* __restrict__ T, int rows, int cols)
{
    PDL_PRO();
    const int gpr = cols >> 5, ntile = (rows + 15) >> 4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)ntile * gpr * 32) return;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    u32 wd[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int r = tile * 16 + gid + 8 * (m & 1);
            if (r >= rows) continue;
            const int col = g * 32 + 16 * s + 8 * (m >> 1) + 2 * tig;
            const bool second = pair && (r & 15) >= 8;
            const int sr = pair ? (r >> 4) * 8 + (r & 7) : r;
            const signed char* b = (second ? bB : bA) + (size_t)sr * cols + col;
            const int reg = s * 4 + m;
            const u32 two = (u32)(u8)b[0] | ((u32)(u8)b[1] << 8);
            wd[reg >> 1] |= two << (16 * (reg & 1));
        }
    T[idx] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
}

// `hy_expand_pr` for kind 5 (int8 tiles, f32 row scales `rs`, f32 column
// field `cf` or null): row tiles [tile0, tile0 + nt) as f16 rows, W holding
// those rows only.
extern "C" __global__ void hy_expand_i8r(const uint4* __restrict__ T, const float* __restrict__ rs, const float* __restrict__ cf,
                                         u16* __restrict__ W, int rows, int cols, int tile0, int nt, int dual)
{
    PDL_PRO();
    const int gpr = cols >> 5;
    const size_t idx0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx0 >= (size_t)nt * gpr * 32) return;
    const size_t idx = idx0 + (size_t)tile0 * gpr * 32;
    const int lane = (int)(idx & 31);
    const int w = threadIdx.x >> 5;
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    const uint4 X = T[idx];
    const u32 wd[4] = {X.x, X.y, X.z, X.w};
    const int r0 = tile0 * 16;
    const int ra = tile * 16 + gid, rb = ra + 8;
    const float sca = (ra < rows) ? rs[ra] : 0.0f;
    const float scb = (rb < rows) ? rs[rb] : 0.0f;
    const float* fa = cf;
    const float* fb = (cf && dual) ? cf + cols : cf;
    __shared__ u32 sm[8][16][16];
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int hi_r = m & 1;
            const int r_loc = gid + 8 * hi_r;
            const int k_loc = 16 * s + 8 * (m >> 1) + 2 * tig;
            const int k = g * 32 + k_loc;
            const int reg = s * 4 + m;
            const u32 two = wd[reg >> 1] >> (16 * (reg & 1));
            const float sc = hi_r ? scb : sca;
            const float* f = hi_r ? fb : fa;
            const float lo = (float)(signed char)(two & 0xFF) * sc * (f ? f[k] : 1.0f);
            const float hi = (float)(signed char)((two >> 8) & 0xFF) * sc * (f ? f[k + 1] : 1.0f);
            sm[w][r_loc][k_loc >> 1] = (u32)f2h(lo) | ((u32)f2h(hi) << 16);
        }
    __syncwarp();
    const int pair_col = lane & 15;
    const int half_r = lane >> 4;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 2) {
        const int r_loc = rr + half_r;
        const int r = tile * 16 + r_loc;
        if (r < rows) {
            *(u32*)(W + (size_t)(r - r0) * cols + g * 32 + 2 * pair_col) = sm[w][r_loc][pair_col];
        }
    }
}

// A q1 matrix (per 32-column group [f16 scale][4 bytes of sign bits, LSB
// first]) as the tensor-core kernel's q1 tiles (kind 3): for tile t and group
// g, lane l = 4 gid + tig holds in bits r, r + 8 the signs of its A register
// r = 4 s + m (row gid + 8 (m & 1), columns 32 g + 16 s + 8 (m >> 1) + 2 tig and
// the next); S[t][g][16] the rows' f16 scales. `pair`: a gate/up pair's rows
// as `hy_repack` maps them.
extern "C" __global__ void hy_repack1(const u8* __restrict__ A, const u8* __restrict__ Bm, int pair, u16* __restrict__ T,
                                      u16* __restrict__ S, int rows, int cols)
{
    PDL_PRO();
    const int gpr = cols >> 5, ntile = (rows + 15) >> 4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)ntile * gpr * 32) return;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    u32 bits = 0u;
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int r = tile * 16 + gid + 8 * (m & 1);
            if (r >= rows) continue;
            const bool second = pair && (r & 15) >= 8;
            const int sr = pair ? (r >> 4) * 8 + (r & 7) : r;
            const u8* t6 = (second ? Bm : A) + ((size_t)sr * gpr + g) * 6 + 2;
            const int c = 16 * s + 8 * (m >> 1) + 2 * tig;
            const int reg = s * 4 + m;
            bits |= (u32)((t6[c >> 3] >> (c & 7)) & 1) << reg;
            bits |= (u32)((t6[(c + 1) >> 3] >> ((c + 1) & 7)) & 1) << (reg + 8);
        }
    T[idx] = (u16)bits;
    if (tig == 0) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = tile * 16 + gid + 8 * h;
            u16 sc = 0;
            if (r < rows) {
                const bool second = pair && (r & 15) >= 8;
                const int sr = pair ? (r >> 4) * 8 + (r & 7) : r;
                const u8* t6 = (second ? Bm : A) + ((size_t)sr * gpr + g) * 6;
                sc = (u16)(t6[0] | (t6[1] << 8));
            }
            S[tg * 16 + gid + 8 * h] = sc;
        }
    }
}

// `hy_expand_pr` for kind 3 (q1 tiles): row tiles [tile0, tile0 + nt) as f16
// rows, W holding those rows only.
extern "C" __global__ void hy_expand_q1r(const u16* __restrict__ T, const u16* __restrict__ S, u16* __restrict__ W, int rows,
                                         int cols, int tile0, int nt)
{
    PDL_PRO();
    const int gpr = cols >> 5;
    const size_t idx0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx0 >= (size_t)nt * gpr * 32) return;
    const size_t idx = idx0 + (size_t)tile0 * gpr * 32;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    const u32 B = T[idx];
    const int r0 = tile0 * 16;
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int r = tile * 16 + gid + 8 * (m & 1);
            if (r >= rows) continue;
            const int k = g * 32 + 16 * s + 8 * (m >> 1) + 2 * tig;
            const int reg = s * 4 + m;
            const float sc = h2f(S[tg * 16 + gid + 8 * (m & 1)]);
            const float lo = ((B >> reg) & 1u) ? sc : -sc;
            const float hi = ((B >> (reg + 8)) & 1u) ? sc : -sc;
            *(u32*)(W + (size_t)(r - r0) * cols + k) = (u32)f2h(lo) | ((u32)f2h(hi) << 16);
        }
}

// A q1t matrix (per 32-column group [f16 scale][7 bytes of base-3 codes, five
// a byte: 0 -> 0, 1 -> +s, 2 -> -s]; no outlier rows) as ternary tiles (kind
// 2): lane l holds at bits 2r, 16 + 2r the codes (value + 1) of its A register
// r's two elements (`hy_repack1`'s order); S[t][g][16] the rows' f16 scales.
__device__ __forceinline__ u32 q1t_val1(const u8* c7, int k) {
    const u32 p3[5] = {1u, 3u, 9u, 27u, 81u};
    const u32 d = ((u32)c7[k / 5] / p3[k % 5]) % 3u;
    return d == 1u ? 2u : (d == 2u ? 0u : 1u);
}

extern "C" __global__ void hy_repack1t(const u8* __restrict__ A, const u8* __restrict__ Bm, int pair, u32* __restrict__ T,
                                       u16* __restrict__ S, int rows, int cols)
{
    PDL_PRO();
    const int gpr = cols >> 5, ntile = (rows + 15) >> 4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)ntile * gpr * 32) return;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    u32 w = 0u;
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int r = tile * 16 + gid + 8 * (m & 1);
            const int reg = s * 4 + m;
            u32 lo = 1u, hi = 1u;
            if (r < rows) {
                const bool second = pair && (r & 15) >= 8;
                const int sr = pair ? (r >> 4) * 8 + (r & 7) : r;
                const u8* c7 = (second ? Bm : A) + ((size_t)sr * gpr + g) * 9 + 2;
                const int c = 16 * s + 8 * (m >> 1) + 2 * tig;
                lo = q1t_val1(c7, c);
                hi = q1t_val1(c7, c + 1);
            }
            w |= (lo << (2 * reg)) | (hi << (16 + 2 * reg));
        }
    T[idx] = w;
    if (tig == 0) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = tile * 16 + gid + 8 * h;
            u16 sc = 0;
            if (r < rows) {
                const bool second = pair && (r & 15) >= 8;
                const int sr = pair ? (r >> 4) * 8 + (r & 7) : r;
                const u8* t9 = (second ? Bm : A) + ((size_t)sr * gpr + g) * 9;
                sc = (u16)(t9[0] | (t9[1] << 8));
            }
            S[tg * 16 + gid + 8 * h] = sc;
        }
    }
}

// `hy_expand_pr` for kind 2 (ternary tiles): row tiles [tile0, tile0 + nt)
// as f16 rows, W holding those rows only.
extern "C" __global__ void hy_expand_q1tr(const u32* __restrict__ T, const u16* __restrict__ S, u16* __restrict__ W, int rows,
                                          int cols, int tile0, int nt)
{
    PDL_PRO();
    const int gpr = cols >> 5;
    const size_t idx0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx0 >= (size_t)nt * gpr * 32) return;
    const size_t idx = idx0 + (size_t)tile0 * gpr * 32;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    const u32 w = T[idx];
    const int r0 = tile0 * 16;
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int r = tile * 16 + gid + 8 * (m & 1);
            if (r >= rows) continue;
            const int k = g * 32 + 16 * s + 8 * (m >> 1) + 2 * tig;
            const int reg = s * 4 + m;
            const float sc = h2f(S[tg * 16 + gid + 8 * (m & 1)]);
            const float lo = ((float)((w >> (2 * reg)) & 3u) - 1.0f) * sc;
            const float hi = ((float)((w >> (16 + 2 * reg)) & 3u) - 1.0f) * sc;
            *(u32*)(W + (size_t)(r - r0) * cols + k) = (u32)f2h(lo) | ((u32)f2h(hi) << 16);
        }
}

// A q2tp matrix ([2-bit chunks: 8 bytes a (row, group), weight k at byte k/4,
// bits 2 (k % 4)][row params][5-bit rung codes]) as q2tp tiles (kinds 1 / 9):
// lane l holds at bits 2r, 16 + 2r the codes of its A register r's two
// elements (`hy_repack1t`'s order); Cc[t][g][16] the rows' rung codes as
// `hy_repack` lays them. `pair`: a gate/up pair's rows as `hy_repack` maps them.
extern "C" __global__ void hy_repack2(const u8* __restrict__ chA, const u8* __restrict__ codesA, const u8* __restrict__ chB,
                                      const u8* __restrict__ codesB, int stride, int pair, u32* __restrict__ T,
                                      u8* __restrict__ Cc, int rows, int cols)
{
    PDL_PRO();
    const int gpr = cols >> 5, ntile = (rows + 15) >> 4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)ntile * gpr * 32) return;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    u32 w = 0u;
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int r = tile * 16 + gid + 8 * (m & 1);
            if (r >= rows) continue;
            const bool second = pair && (r & 15) >= 8;
            const int sr = pair ? (r >> 4) * 8 + (r & 7) : r;
            const u8* ch = (second ? chB : chA) + ((size_t)sr * gpr + g) * 8;
            const int c = 16 * s + 8 * (m >> 1) + 2 * tig;
            const u32 lo = (ch[c >> 2] >> (2 * (c & 3))) & 3u;
            const u32 hi = (ch[(c + 1) >> 2] >> (2 * ((c + 1) & 3))) & 3u;
            w |= (lo << (2 * (s * 4 + m))) | (hi << (16 + 2 * (s * 4 + m)));
        }
    T[idx] = w;
    put_rungs(Cc, tg, lane, [&](int i) -> u32 {
        const int r = tile * 16 + i;
        if (r >= rows) return 0u;
        const bool second = pair && (r & 15) >= 8;
        const int sr = pair ? (r >> 4) * 8 + (r & 7) : r;
        const u8* cr = (second ? codesB : codesA) + (size_t)sr * stride;
        const int bit = g * 5, b = bit >> 3, sh = bit & 7;
        u32 v = cr[b];
        if (sh > 3) v |= (u32)cr[b + 1] << 8;
        return (v >> sh) & 31u;
    });
}

// `hy_expand_pr` for kinds 1 / 9 (q2tp tiles): row tiles [tile0, tile0 + nt)
// as f16 rows, W holding those rows only.
extern "C" __global__ void hy_expand_q2r(const u32* __restrict__ T, const u8* __restrict__ Cc, const float* __restrict__ lad,
                                         u16* __restrict__ W, int rows, int cols, int tile0, int nt, int aff)
{
    PDL_PRO();
    const int gpr = cols >> 5;
    const size_t idx0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx0 >= (size_t)nt * gpr * 32) return;
    const size_t idx = idx0 + (size_t)tile0 * gpr * 32;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    const u32 w = T[idx];
    const int r0 = tile0 * 16;
    const float2* par = (const float2*)lad;
    const float off = aff ? 1.0f : 1.5f;
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int r = tile * 16 + gid + 8 * (m & 1);
            if (r >= rows) continue;
            const int k = g * 32 + 16 * s + 8 * (m >> 1) + 2 * tig;
            const int reg = s * 4 + m;
            const int code = rung(Cc, tg, gid + 8 * (m & 1));
            const float sc = code ? exp2f(fmaf((float)(code - 1), par[r].y, par[r].x)) : 0.0f;
            const float lo = ((float)((w >> (2 * reg)) & 3u) - off) * sc;
            const float hi = ((float)((w >> (16 + 2 * reg)) & 3u) - off) * sc;
            *(u32*)(W + (size_t)(r - r0) * cols + k) = (u32)f2h(lo) | ((u32)f2h(hi) << 16);
        }
}

// Prism's activation boundary (`prism::forward`): every block of `blk` (a
// power of two) of a row becomes FWHT(x * signs) / sqrt(blk), rounded to f16
// under `f16`, the butterflies in the host's order. A CUDA block a (row,
// block), the block in shared memory. `hy_prism_p`: the row's planes in
// place; `hy_prism_h`: f16 rows `src` into `dst` (in place allowed).
__device__ __forceinline__ void prism_fwht(float* sv, int blk) {
    for (int w = 1; w < blk; w <<= 1) {
        for (int i = threadIdx.x; i < blk / 2; i += blockDim.x) {
            const int a = (i / w) * 2 * w + (i % w), b = a + w;
            const float x = sv[a], y = sv[b];
            sv[a] = __fadd_rn(x, y);
            sv[b] = __fsub_rn(x, y);
        }
        __syncthreads();
    }
}

extern "C" __global__ void hy_prism_p(u16* __restrict__ p0, u16* __restrict__ p1, int pstride, const float* __restrict__ signs,
                                      int blk, int f16)
{
    PDL_PRO();
    extern __shared__ float sv[];
    const int r = blockIdx.y, b0 = blockIdx.x * blk;
    const size_t at = (size_t)r * pstride + b0;
    for (int i = threadIdx.x; i < blk; i += blockDim.x) sv[i] = __fmul_rn(__fadd_rn(bf2f(p0[at + i]), bf2f(p1[at + i])), signs[b0 + i]);
    __syncthreads();
    prism_fwht(sv, blk);
    const float inv = 1.0f / sqrtf((float)blk);
    for (int i = threadIdx.x; i < blk; i += blockDim.x) {
        float v = __fmul_rn(sv[i], inv);
        if (f16) v = h2f(f2h(v));
        put3(p0, p1, p1, at + i, v);
    }
}

extern "C" __global__ void hy_prism_h(const u16* src, u16* dst, int stride, const float* __restrict__ signs,
                                      int blk, int f16)
{
    PDL_PRO();
    extern __shared__ float sv[];
    const int r = blockIdx.y, b0 = blockIdx.x * blk;
    const size_t at = (size_t)r * stride + b0;
    for (int i = threadIdx.x; i < blk; i += blockDim.x) sv[i] = __fmul_rn(h2f(src[at + i]), signs[b0 + i]);
    __syncthreads();
    prism_fwht(sv, blk);
    const float inv = 1.0f / sqrtf((float)blk);
    for (int i = threadIdx.x; i < blk; i += blockDim.x) {
        float v = __fmul_rn(sv[i], inv);
        if (f16) v = h2f(f2h(v));
        dst[at + i] = f2h(v);
    }
}

// A q4_tiled matrix (per 32-column group [f16 scale][16 bytes: byte k's low
// nibble weight 2k, its high one 2k + 1], value (n - 8) s) as q4_tiled tiles
// (kind 10): lane l holds its A register r = 4 s + m's two nibbles at bits
// 8 (r & 3), + 4 of word r >> 2; S[t][g][16] the rows' f16 scales.
extern "C" __global__ void hy_repack4t(const u8* __restrict__ A, const u8* __restrict__ Bm, int pair, uint2* __restrict__ T,
                                       u16* __restrict__ S, int rows, int cols)
{
    PDL_PRO();
    const int gpr = cols >> 5, ntile = (rows + 15) >> 4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)ntile * gpr * 32) return;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    u32 w[2] = {0x88888888u, 0x88888888u};
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int r = tile * 16 + gid + 8 * (m & 1);
            if (r >= rows) continue;
            const bool second = pair && (r & 15) >= 8;
            const int sr = pair ? (r >> 4) * 8 + (r & 7) : r;
            const u8* t18 = (second ? Bm : A) + ((size_t)sr * gpr + g) * 18 + 2;
            const int c = 16 * s + 8 * (m >> 1) + 2 * tig;
            const u32 byte = t18[c >> 1];
            const int reg = s * 4 + m;
            w[reg >> 2] = (w[reg >> 2] & ~(0xFFu << (8 * (reg & 3)))) | (byte << (8 * (reg & 3)));
        }
    T[idx] = make_uint2(w[0], w[1]);
    if (tig == 0) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = tile * 16 + gid + 8 * h;
            u16 sc = 0;
            if (r < rows) {
                const bool second = pair && (r & 15) >= 8;
                const int sr = pair ? (r >> 4) * 8 + (r & 7) : r;
                const u8* t18 = (second ? Bm : A) + ((size_t)sr * gpr + g) * 18;
                sc = (u16)(t18[0] | (t18[1] << 8));
            }
            S[tg * 16 + gid + 8 * h] = sc;
        }
    }
}

// `hy_expand_pr` for kind 10 (q4_tiled tiles).
extern "C" __global__ void hy_expand_q4gr(const uint2* __restrict__ T, const u16* __restrict__ S, u16* __restrict__ W, int rows,
                                          int cols, int tile0, int nt)
{
    PDL_PRO();
    const int gpr = cols >> 5;
    const size_t idx0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx0 >= (size_t)nt * gpr * 32) return;
    const size_t idx = idx0 + (size_t)tile0 * gpr * 32;
    const int lane = (int)(idx & 31);
    const size_t tg = idx >> 5;
    const int tile = (int)(tg / gpr), g = (int)(tg - (size_t)tile * gpr);
    const int gid = lane >> 2, tig = lane & 3;
    const uint2 X = T[idx];
    const u32 w[2] = {X.x, X.y};
    const int r0 = tile0 * 16;
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int r = tile * 16 + gid + 8 * (m & 1);
            if (r >= rows) continue;
            const int k = g * 32 + 16 * s + 8 * (m >> 1) + 2 * tig;
            const int reg = s * 4 + m;
            const u32 b = (w[reg >> 2] >> (8 * (reg & 3))) & 0xFFu;
            const float sc = h2f(S[tg * 16 + gid + 8 * (m & 1)]);
            const float lo = ((float)(b & 0xFu) - 8.0f) * sc;
            const float hi = ((float)(b >> 4) - 8.0f) * sc;
            *(u32*)(W + (size_t)(r - r0) * cols + k) = (u32)f2h(lo) | ((u32)f2h(hi) << 16);
        }
}

// ---------------------------------------------------------- mHC streams
//
// SenseNova-Loop's manifold hyper-connections (`sensenova::Mhc`): inside the
// range the residual is `ns` streams R [row][ns][dim]. Before a sub-layer
// `hy_mhc_route` RMS-normalizes a row's streams, takes the router's `out`
// logits, and writes the sub-layer's input h = pre_scale * sum_s pre_s R_s
// and the merge coefficients (post_i, then mix_ij, Sinkhorn-normalized);
// after it `hy_mhc_merge` makes R_i = sum_j mix_ij R_j + post_i y.
// `hy_mhc_enter` copies h into every stream, `hy_mhc_leave` takes their mean.

extern "C" __global__ void hy_mhc_enter(const float* __restrict__ h, float* __restrict__ R, int ns, int dim)
{
    PDL_PRO();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (e >= dim) return;
    const float v = h[(size_t)r * dim + e];
    for (int s = 0; s < ns; s++) R[((size_t)r * ns + s) * dim + e] = v;
}

extern "C" __global__ void hy_mhc_leave(const float* __restrict__ R, float* __restrict__ h, int ns, int dim)
{
    PDL_PRO();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (e >= dim) return;
    float v = 0.0f;
    for (int s = 0; s < ns; s++) v = __fadd_rn(v, R[((size_t)r * ns + s) * dim + e]);
    h[(size_t)r * dim + e] = __fdiv_rn(v, (float)ns);
}

// The router's logits of a row's streams: a block a (logit k, row), the
// streams' RMS and the k-th row of W against them; L[row][24].
extern "C" __global__ void hy_mhc_logits(const float* __restrict__ R, const float* __restrict__ W, float* __restrict__ L, int ns,
                                         int dim, float eps)
{
    PDL_PRO();
    __shared__ float red[2][32];
    const int k = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const int n = ns * dim;
    const float* Rr = R + (size_t)r * n;
    const float* Wk = W + (size_t)k * n;
    float s2 = 0.0f, d = 0.0f;
#pragma unroll 4
    for (int i = tid; i < n; i += blockDim.x) {
        const float x = Rr[i];
        s2 = fmaf(x, x, s2);
        d = fmaf(Wk[i], x, d);
    }
    for (int o = 16; o > 0; o >>= 1) {
        s2 += __shfl_xor_sync(FULL, s2, o);
        d += __shfl_xor_sync(FULL, d, o);
    }
    if (lane == 0) {
        red[0][warp] = s2;
        red[1][warp] = d;
    }
    __syncthreads();
    if (tid == 0) {
        double ss = 0.0, dd = 0.0;
        for (int w = 0; w < NW; w++) {
            ss += (double)red[0][w];
            dd += (double)red[1][w];
        }
        // a negative epsilon is added to the RMS itself (Maxwell: 1 / (rms + eps))
        const double rms = eps < 0.0f ? sqrt(ss / (double)n) - (double)eps : sqrt(ss / (double)n + (double)eps);
        L[(size_t)r * 24 + k] = (float)(dd / rms);
    }
}

// DeepSeek-V4's mHC routing (GLM-5.3), a block a row, after `hy_mhc_logits`:
// the three logit groups scaled (s0 pre, s1 post, s2 mix) before their base,
// pre = sigmoid + eps, post = 2 sigmoid, the mix a row softmax plus eps, one
// eps-floored column normalization and iters - 1 row / column rounds
// (`dsv4::hc_split_sinkhorn` term for term); new stream i takes
// sum_j comb[j][i] R_j, so the merge's mix is comb transposed. The fold
// sum_s pre_s R_s into h.
extern "C" __global__ void hy_mhc_route_v4(const float* __restrict__ R, const float* __restrict__ L, const float* __restrict__ base,
                                           float* __restrict__ h, float* __restrict__ coef, int ns, int dim, int iters, float s0,
                                           float s1, float s2, float eps)
{
    PDL_PRO();
    __shared__ float pre_s[4];
    __shared__ float ms[16];
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* Rr = R + (size_t)r * ns * dim;
    float* cr = coef + (size_t)r * 20;
    const float* l = L + (size_t)r * 24;
    if (tid < ns) {
        pre_s[tid] = 1.0f / (1.0f + expf(-(l[tid] * s0 + base[tid]))) + eps;
        cr[tid] = 2.0f / (1.0f + expf(-(l[ns + tid] * s1 + base[ns + tid])));
    }
    __syncthreads();
    // (the logits stay a launch of their own: taken into this block, 24 dots on one SM
    // instead of a block each on 24, an L4 lost 55.5 → 51.7 tok/s)
    // the mix a thread a cell (i, j), all of them in warp 0: every round reads
    // the matrix, then writes its cell — the sums in the order one thread took
    // them (a token spent 52 us here a sub-layer when thread 0 ran the 20
    // rounds alone, 15 us with the block's barrier between the passes: the
    // cells share a warp, whose own barrier is enough)
    if (tid < 32) {
        const bool cell = tid < ns * ns;
        const int i = tid / ns, j = tid - i * ns;
        if (cell) {
            const int k = 2 * ns + tid;
            ms[i * 4 + j] = l[k] * s2 + base[k];
        }
        __syncwarp();
        float v = 0.0f;
        if (cell) {
            float mx = -3.0e38f;
            for (int q = 0; q < ns; q++) mx = fmaxf(mx, ms[i * 4 + q]);
            float se = 0.0f;
            for (int q = 0; q < ns; q++) se += expf(ms[i * 4 + q] - mx);
            v = expf(ms[i * 4 + j] - mx) / se + eps;
        }
        __syncwarp();
        if (cell) ms[i * 4 + j] = v;
        __syncwarp();
        for (int it = 0; it < iters; it++) {
            if (it > 0) {
                if (cell) {
                    float se = 0.0f;
                    for (int q = 0; q < ns; q++) se += ms[i * 4 + q];
                    se += eps;
                    v = ms[i * 4 + j] / se;
                }
                __syncwarp();
                if (cell) ms[i * 4 + j] = v;
                __syncwarp();
            }
            if (cell) {
                float se = eps;
                for (int q = 0; q < ns; q++) se += ms[q * 4 + j];
                v = ms[i * 4 + j] / se;
            }
            __syncwarp();
            if (cell) ms[i * 4 + j] = v;
            __syncwarp();
        }
        // new stream j takes sum_i comb[i][j] R_i: the merge's mix is comb transposed
        if (cell) cr[4 + j * 4 + i] = ms[i * 4 + j];
    }
    for (int e = tid; e < dim; e += blockDim.x) {
        float a = 0.0f;
        for (int q = 0; q < ns; q++) a = fmaf(pre_s[q], Rr[q * dim + e], a);
        h[(size_t)r * dim + e] = a;
    }
}

// A block a row: the logits (`hy_mhc_logits`) plus the bias into pre, post
// and the Sinkhorn mix; the sub-layer's input rows into h.
extern "C" __global__ void hy_mhc_route(const float* __restrict__ R, const float* __restrict__ L, const float* __restrict__ bvec,
                                        float* __restrict__ h, float* __restrict__ coef, int ns, int dim, int out, int iters,
                                        int fixed, float pre_scale)
{
    PDL_PRO();
    __shared__ float pre_s[4];
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* Rr = R + (size_t)r * ns * dim;
    float* cr = coef + (size_t)r * 20;
    if (tid == 0) {
        float l[24];
        for (int k = 0; k < out; k++) l[k] = L[(size_t)r * 24 + k] + bvec[k];
        for (int s = 0; s < ns; s++) {
            pre_s[s] = 1.0f / (1.0f + expf(-l[s]));
            cr[s] = 2.0f / (1.0f + expf(-l[ns + s]));
        }
        // Sinkhorn in the log domain, f32 (a 4 x 4: the f64 exp / log of the
        // host's took 159 us a call on the card)
        float m[4][4];
        for (int i = 0; i < ns; i++)
            for (int j = 0; j < ns; j++) m[i][j] = fixed ? 0.0f : l[2 * ns + i * ns + j];
        if (!fixed) {
            for (int it = 0; it < iters; it++) {
                for (int i = 0; i < ns; i++) {
                    float mx = -3.0e38f;
                    for (int j = 0; j < ns; j++) mx = fmaxf(mx, m[i][j]);
                    float se = 0.0f;
                    for (int j = 0; j < ns; j++) se += expf(m[i][j] - mx);
                    const float lse = mx + logf(se);
                    for (int j = 0; j < ns; j++) m[i][j] -= lse;
                }
                for (int j = 0; j < ns; j++) {
                    float mx = -3.0e38f;
                    for (int i = 0; i < ns; i++) mx = fmaxf(mx, m[i][j]);
                    float se = 0.0f;
                    for (int i = 0; i < ns; i++) se += expf(m[i][j] - mx);
                    const float lse = mx + logf(se);
                    for (int i = 0; i < ns; i++) m[i][j] -= lse;
                }
            }
        }
        for (int i = 0; i < ns; i++)
            for (int j = 0; j < ns; j++) cr[4 + i * 4 + j] = fixed ? (i == j ? 1.0f : 0.0f) : expf(m[i][j]);
    }
    __syncthreads();
    for (int e = tid; e < dim; e += blockDim.x) {
        float v = 0.0f;
        for (int s = 0; s < ns; s++) v = fmaf(pre_s[s], Rr[s * dim + e], v);
        h[(size_t)r * dim + e] = __fmul_rn(v, pre_scale);
    }
}

extern "C" __global__ void hy_mhc_merge(float* __restrict__ R, const float* __restrict__ y, const float* __restrict__ coef, int ns,
                                        int dim)
{
    PDL_PRO();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (e >= dim) return;
    const float* cr = coef + (size_t)r * 20;
    float* Rr = R + (size_t)r * ns * dim;
    float t[4];
    const float yv = y[(size_t)r * dim + e];
    for (int i = 0; i < ns; i++) {
        float v = __fmul_rn(cr[i], yv);
        for (int j = 0; j < ns; j++) v = fmaf(cr[4 + i * 4 + j], Rr[j * dim + e], v);
        t[i] = v;
    }
    for (int i = 0; i < ns; i++) Rr[i * dim + e] = t[i];
}

// Fused `hy_rmsnorm` (gemma = 0, f32) + `hy_mhc_merge`, spread across blocks
// (`grid = (ceil(dim / 512), n)`, 256 threads): every block computes the exact
// row RMS with float4 loads (when dim % 4 == 0) and updates its 512-column slice.
extern "C" __global__ void hy_mhc_norm_merge(float* __restrict__ R, const float* __restrict__ y,
                                             const float* __restrict__ nw, const float* __restrict__ coef,
                                             int ns, int dim, float eps)
{
    PDL_PRO();
    __shared__ float red[32];
    __shared__ float inv_s;
    const int r = blockIdx.y, chunk = blockIdx.x;
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const float* yr = y + (size_t)r * dim;
    const float* cr = coef + (size_t)r * 20;
    float* Rr = R + (size_t)r * ns * dim;
    float s = 0.0f;
    if ((dim & 3) == 0) {
        for (int i = tid * 4; i < dim; i += T * 4) {
            const float4 v = *(const float4*)(yr + i);
            s = fmaf(v.x, v.x, s);
            s = fmaf(v.y, v.y, s);
            s = fmaf(v.z, v.z, s);
            s = fmaf(v.w, v.w, s);
        }
    } else {
        for (int e = tid; e < dim; e += T) {
            const float v = yr[e];
            s = fmaf(v, v, s);
        }
    }
    for (int k = 16; k > 0; k >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, k));
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int k = 0; k < NW; k++) tot += (double)red[k];
        inv_s = 1.0f / (float)sqrt(tot / (double)dim + (double)eps);
    }
    __syncthreads();
    const float inv = inv_s;
    const int c0 = chunk * 256, c1 = min(dim, c0 + 256);
    for (int e = c0 + tid; e < c1; e += T) {
        const float yv = __fmul_rn(__fmul_rn(yr[e], inv), nw[e]);
        float t[4];
        for (int i = 0; i < ns; i++) {
            float v = __fmul_rn(cr[i], yv);
            for (int j = 0; j < ns; j++) v = fmaf(cr[4 + i * 4 + j], Rr[j * dim + e], v);
            t[i] = v;
        }
        for (int i = 0; i < ns; i++) Rr[i * dim + e] = t[i];
    }
}

// Hy4-flash's identity hyper-connections, a block a row after
// `hy_mhc_logits`: pre = sigmoid(l s0 + base) + eps, the fold of the streams
// into h; a sub-layer's (head 0) post = mag sigmoid(l s1 + base) + eps and an
// identity mix for `hy_mhc_merge`; the stack's closing fold (head 1, `hc_head`)
// only the pre weights over its `ns` logits.
extern "C" __global__ void hy_mhc_route_ihc(const float* __restrict__ R, const float* __restrict__ L, const float* __restrict__ base,
                                            float* __restrict__ h, float* __restrict__ coef, int ns, int dim, float s0, float s1,
                                            float eps, float mag, int head)
{
    PDL_PRO();
    __shared__ float pre_s[4];
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* Rr = R + (size_t)r * ns * dim;
    if (tid == 0) {
        const float* l = L + (size_t)r * 24;
        for (int s = 0; s < ns; s++) pre_s[s] = 1.0f / (1.0f + expf(-(l[s] * s0 + base[s]))) + eps;
        if (!head) {
            float* cr = coef + (size_t)r * 20;
            for (int s = 0; s < ns; s++) cr[s] = mag / (1.0f + expf(-(l[ns + s] * s1 + base[ns + s]))) + eps;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) cr[4 + i * 4 + j] = i == j ? 1.0f : 0.0f;
        }
    }
    __syncthreads();
    for (int e = tid; e < dim; e += blockDim.x) {
        float v = 0.0f;
        for (int s = 0; s < ns; s++) v = fmaf(pre_s[s], Rr[s * dim + e], v);
        h[(size_t)r * dim + e] = v;
    }
}

// Fused `hy_mhc_route_ihc` (head = 0) + `hy_rmsnorm2`: writes `h`, optional `xn`,
// and `put3` planes in one launch. Uses 4 explicit scalar registers when
// dim <= 4 * blockDim.x (zero local-memory spills).
extern "C" __global__ void hy_mhc_route_ihc_norm(const float* __restrict__ R, const float* __restrict__ L,
                                                 const float* __restrict__ base, float* __restrict__ h,
                                                 float* __restrict__ coef, const float* __restrict__ nw,
                                                 float* __restrict__ xn, u16* __restrict__ p0, u16* __restrict__ p1,
                                                 u16* __restrict__ p2, int pstride, int ns, int dim,
                                                 float s0, float s1, float ihc_eps, float mag,
                                                 float norm_eps, int gemma)
{
    PDL_PRO();
    __shared__ float pre_s[4];
    __shared__ float red[32];
    __shared__ float inv_s;
    const int r = blockIdx.x, T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const float* Rr = R + (size_t)r * ns * dim;
    float* hr = h + (size_t)r * dim;
    if (tid == 0) {
        const float* l = L + (size_t)r * 24;
        for (int s = 0; s < ns; s++) pre_s[s] = 1.0f / (1.0f + expf(-(l[s] * s0 + base[s]))) + ihc_eps;
        float* cr = coef + (size_t)r * 20;
        for (int s = 0; s < ns; s++) cr[s] = mag / (1.0f + expf(-(l[ns + s] * s1 + base[ns + s]))) + ihc_eps;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) cr[4 + i * 4 + j] = i == j ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (dim <= 4 * T) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float ss = 0.0f;
        const int e0 = tid, e1 = tid + T, e2 = tid + 2 * T, e3 = tid + 3 * T;
        if (e0 < dim) {
            for (int s = 0; s < ns; s++) v0 = fmaf(pre_s[s], Rr[s * dim + e0], v0);
            hr[e0] = v0;
            ss = fmaf(v0, v0, ss);
        }
        if (e1 < dim) {
            for (int s = 0; s < ns; s++) v1 = fmaf(pre_s[s], Rr[s * dim + e1], v1);
            hr[e1] = v1;
            ss = fmaf(v1, v1, ss);
        }
        if (e2 < dim) {
            for (int s = 0; s < ns; s++) v2 = fmaf(pre_s[s], Rr[s * dim + e2], v2);
            hr[e2] = v2;
            ss = fmaf(v2, v2, ss);
        }
        if (e3 < dim) {
            for (int s = 0; s < ns; s++) v3 = fmaf(pre_s[s], Rr[s * dim + e3], v3);
            hr[e3] = v3;
            ss = fmaf(v3, v3, ss);
        }
        for (int k = 16; k > 0; k >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(FULL, ss, k));
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int k = 0; k < NW; k++) tot += (double)red[k];
            inv_s = 1.0f / (float)sqrt(tot / (double)dim + (double)norm_eps);
        }
        __syncthreads();
        const float inv = inv_s;
        if (e0 < dim) {
            const float nv = __fmul_rn(__fmul_rn(v0, inv), gemma ? 1.0f + nw[e0] : nw[e0]);
            if (xn) xn[(size_t)r * dim + e0] = nv;
            if (p0) put3(p0, p1, p2, (size_t)r * pstride + e0, nv);
        }
        if (e1 < dim) {
            const float nv = __fmul_rn(__fmul_rn(v1, inv), gemma ? 1.0f + nw[e1] : nw[e1]);
            if (xn) xn[(size_t)r * dim + e1] = nv;
            if (p0) put3(p0, p1, p2, (size_t)r * pstride + e1, nv);
        }
        if (e2 < dim) {
            const float nv = __fmul_rn(__fmul_rn(v2, inv), gemma ? 1.0f + nw[e2] : nw[e2]);
            if (xn) xn[(size_t)r * dim + e2] = nv;
            if (p0) put3(p0, p1, p2, (size_t)r * pstride + e2, nv);
        }
        if (e3 < dim) {
            const float nv = __fmul_rn(__fmul_rn(v3, inv), gemma ? 1.0f + nw[e3] : nw[e3]);
            if (xn) xn[(size_t)r * dim + e3] = nv;
            if (p0) put3(p0, p1, p2, (size_t)r * pstride + e3, nv);
        }
        return;
    }
    float ss = 0.0f;
    for (int e = tid; e < dim; e += T) {
        float v = 0.0f;
        for (int s = 0; s < ns; s++) v = fmaf(pre_s[s], Rr[s * dim + e], v);
        hr[e] = v;
        ss = fmaf(v, v, ss);
    }
    for (int k = 16; k > 0; k >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(FULL, ss, k));
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int k = 0; k < NW; k++) tot += (double)red[k];
        inv_s = 1.0f / (float)sqrt(tot / (double)dim + (double)norm_eps);
    }
    __syncthreads();
    const float inv = inv_s;
    for (int e = tid; e < dim; e += T) {
        const float nv = __fmul_rn(__fmul_rn(hr[e], inv), gemma ? 1.0f + nw[e] : nw[e]);
        if (xn) xn[(size_t)r * dim + e] = nv;
        if (p0) put3(p0, p1, p2, (size_t)r * pstride + e, nv);
    }
}

__device__ __forceinline__ float hy_block_sum(float v, float* red)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int w = 0; w < nw; w++) t += red[w];
    return t;
}

// Hy4-flash's Engram residual, a block a row (`hy4::Engram::apply`): P the
// projections of the row's looked-up memory [n][1 + ns][dim] (value, then a
// key a stream), their biases vb [dim] / kb [ns][dim]; the value RMS-normed
// (no weight) times gamma; stream s gated by sigmoid of the signed root of
// <rms(k_s) nk_s, rms(R_s) nq_s> / sqrt(dim); R_s += (gate + hcs_s) value.
// `on[r]` 0: the row adds nothing (an image or pad position).
extern "C" __global__ void hy_engram(float* __restrict__ R, const float* __restrict__ P, const float* __restrict__ vb,
                                     const float* __restrict__ kb, const float* __restrict__ nk, const float* __restrict__ nq,
                                     const float* __restrict__ gamma, const float* __restrict__ hcs, const float* __restrict__ on,
                                     int ns, int dim, float eps)
{
    PDL_PRO();
    extern __shared__ float val[];
    __shared__ float red[32];
    const int r = blockIdx.x, tid = threadIdx.x;
    if (on[r] == 0.0f) return;
    const float* Pr = P + (size_t)r * (1 + ns) * dim;
    float* Rr = R + (size_t)r * ns * dim;
    float ss = 0.0f;
    for (int e = tid; e < dim; e += blockDim.x) {
        const float v = Pr[e] + vb[e];
        val[e] = v;
        ss = fmaf(v, v, ss);
    }
    ss = hy_block_sum(ss, red);
    const float iv = rsqrtf(ss / (float)dim + eps);
    for (int e = tid; e < dim; e += blockDim.x) val[e] = val[e] * iv * gamma[e];
    __syncthreads();
    const float rs = rsqrtf((float)dim);
    for (int s = 0; s < ns; s++) {
        const float* Pk = Pr + (size_t)(1 + s) * dim;
        const float* Rs = Rr + (size_t)s * dim;
        float kk = 0.0f, qq = 0.0f, kq = 0.0f;
        for (int e = tid; e < dim; e += blockDim.x) {
            const float k = Pk[e] + kb[(size_t)s * dim + e];
            const float q = Rs[e];
            kk = fmaf(k, k, kk);
            qq = fmaf(q, q, qq);
            kq = fmaf(k * nk[(size_t)s * dim + e], q * nq[(size_t)s * dim + e], kq);
        }
        kk = hy_block_sum(kk, red);
        qq = hy_block_sum(qq, red);
        kq = hy_block_sum(kq, red);
        float g = kq * rsqrtf(kk / (float)dim + eps) * rsqrtf(qq / (float)dim + eps) * rs;
        g = g == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
        const float gate = 1.0f / (1.0f + expf(-g));
        __syncthreads();
        float* Rw = Rr + (size_t)s * dim;
        for (int e = tid; e < dim; e += blockDim.x) Rw[e] = fmaf(gate + hcs[(size_t)s * dim + e], val[e], Rw[e]);
        __syncthreads();
    }
}

// ------------------------------------------------------------------ DASH
//
// Unlimited-OCR's block-sparse attend (`gpu_wgpu/uocr.rs` has the semantics):
// a router a row (its q and k index rows against the normed row, RMSNorm and
// rotation, the key into its slot of the open block, the candidate blocks'
// scores, entmax-1.5 over the best 16, the read set and its centered log
// priors), a closing block's summary key, and the attend over the read set
// and the local window from the mirror's f16 rows. Index width 128, blocks
// of at most 64 rows, at most 16 blocks read, 512 rows a query. `rec`: the
// call's first position and the router's block count (0: every block so far);
// `tab`: the rows' rotation table (sin, cos a pair, `hy_qk`'s), 64 pairs a row.

#define DASH_ACT 10000.0f
#define DASH_NONE 0xffffffffu

__device__ __forceinline__ float dash_clamp(float x) { return fminf(fmaxf(x, -DASH_ACT), DASH_ACT); }

extern "C" __global__ void __launch_bounds__(256) hy_dash_route(
    const float* __restrict__ xn, int hidden, const float* __restrict__ W, const float* __restrict__ qn,
    const float* __restrict__ kn, const float* __restrict__ tab, float* __restrict__ open, const float* __restrict__ kbar,
    const unsigned* __restrict__ coff, const unsigned* __restrict__ cands, float* __restrict__ sc,
    unsigned* __restrict__ sel, float* __restrict__ sbias, const int* __restrict__ rec, int n, int block, int kk,
    float eps, float idx_scale, float floor_, float sigma)
{
    PDL_PRO();
    const int row = blockIdx.x, lid = threadIdx.x, lane = lid & 31, warp = lid >> 5;
    if (row >= n) return;
    const int d = 128, half = 64;
    const unsigned pos = (unsigned)(rec[0] + row);
    __shared__ float rr[256];
    __shared__ float qs[128];
    __shared__ float red[8];
    // lane lid: row lid of the router (the q rows, then the k rows) against x
    {
        const float4* x4 = (const float4*)(xn + (size_t)row * hidden);
        const float4* w4 = (const float4*)(W + (size_t)lid * hidden);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int c = 0; c < hidden / 4; c++) {
            const float4 a = w4[c], b = x4[c];
            acc.x = fmaf(a.x, b.x, acc.x);
            acc.y = fmaf(a.y, b.y, acc.y);
            acc.z = fmaf(a.z, b.z, acc.z);
            acc.w = fmaf(a.w, b.w, acc.w);
        }
        rr[lid] = acc.x + acc.y + acc.z + acc.w;
    }
    // the two sums of squares: warps 0..3 (q), 4..7 (k)
    float s2 = rr[lid] * rr[lid];
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(FULL, s2, o);
    if (lane == 0) red[warp] = s2;
    __syncthreads();
    const float inv_q = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)d + eps);
    const float inv_k = rsqrtf((red[4] + red[5] + red[6] + red[7]) / (float)d + eps);
    if (lid < half) {
        const int j = lid;
        const float s = tab[((size_t)row * half + j) * 2], c = tab[((size_t)row * half + j) * 2 + 1];
        const float a = dash_clamp(dash_clamp(rr[j] * inv_q) * (1.0f + qn[j]));
        const float b = dash_clamp(dash_clamp(rr[half + j] * inv_q) * (1.0f + qn[half + j]));
        qs[j] = a * c - b * s;
        qs[half + j] = b * c + a * s;
    } else if (lid >= d && lid < d + half) {
        const int j = lid - d;
        const float s = tab[((size_t)row * half + j) * 2], c = tab[((size_t)row * half + j) * 2 + 1];
        const float a = dash_clamp(dash_clamp(rr[d + j] * inv_k) * (1.0f + kn[j]));
        const float b = dash_clamp(dash_clamp(rr[d + half + j] * inv_k) * (1.0f + kn[half + j]));
        const size_t at = ((size_t)((pos / block) % 3u) * block + pos % block) * d;
        open[at + j] = a * c - b * s;
        open[at + half + j] = b * c + a * s;
    }
    __syncthreads();
    const unsigned c0 = coff[row], ncand = coff[row + 1] - c0;
    const float inv_sqrt = rsqrtf((float)d);
    for (unsigned i = lid; i < ncand; i += 256) {
        const float4* k4 = (const float4*)(kbar + (size_t)cands[c0 + i] * d);
        const float4* q4 = (const float4*)qs;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int e = 0; e < d / 4; e++) {
            const float4 a = q4[e], b = k4[e];
            acc.x = fmaf(a.x, b.x, acc.x);
            acc.y = fmaf(a.y, b.y, acc.y);
            acc.z = fmaf(a.z, b.z, acc.z);
            acc.w = fmaf(a.w, b.w, acc.w);
        }
        sc[c0 + i] = dash_clamp((acc.x + acc.y + acc.z + acc.w) * inv_sqrt);
    }
    __syncthreads();
    if (lid != 0) return;
    float vals[16], taus[16], logp[16];
    unsigned ids[16];
    const unsigned nblk_ = rec[1] != 0 ? (unsigned)rec[1] : (pos + block) / block;
    const unsigned m = min(max(min(16u, nblk_), 1u), 16u);
    for (unsigned t = 0; t < m; t++) {
        vals[t] = -10000.0f;
        ids[t] = DASH_NONE;
    }
    unsigned cnt = 0;
    for (unsigned t = 0; t < ncand; t++) {
        const float x = sc[c0 + t] * idx_scale;
        if (cnt == m && x <= vals[m - 1]) continue;
        unsigned j = min(cnt, m - 1);
        while (j != 0 && vals[j - 1] < x) {
            vals[j] = vals[j - 1];
            ids[j] = ids[j - 1];
            j--;
        }
        vals[j] = x;
        ids[j] = cands[c0 + t];
        cnt = min(cnt + 1, m);
    }
    unsigned count = 0;
    if (cnt > 0) {
        const float top = vals[0];
        float sum = 0.0f, sum2 = 0.0f;
        unsigned support = 0;
        for (unsigned t = 0; t < m; t++) {
            const float y = (vals[t] - top) / 2.0f;
            sum += y;
            sum2 += y * y;
            const float rho = (float)(t + 1);
            const float mean = sum / rho;
            const float ss = rho * (sum2 / rho - mean * mean);
            const float delta = fmaxf((1.0f - ss) / rho, 0.0f);
            const float tau = mean - sqrtf(delta);
            taus[t] = tau;
            if (tau <= y) support++;
        }
        const float tau_star = taus[max(support, 1u) - 1];
        const unsigned k = min(max(min((unsigned)kk, m), 1u), 16u);
        float mu = 0.0f;
        unsigned valid = 0;
        for (unsigned t = 0; t < k; t++) {
            const float y = (vals[t] - top) / 2.0f - tau_star;
            logp[t] = logf(fmaxf(y > 0.0f ? y * y : 0.0f, floor_));
            if (ids[t] != DASH_NONE) {
                mu += logp[t];
                valid++;
            }
        }
        mu /= (float)max(valid, 1u);
        for (unsigned t = 0; t < k; t++) {
            if (ids[t] == DASH_NONE) continue;
            sel[row * 17 + 1 + count] = ids[t];
            sbias[row * 16 + count] = (logp[t] - mu) / sigma;
            count++;
        }
    }
    sel[row * 17] = count;
}

// The blocks closing in the call's rows: a block's keys against head_cls,
// their softmax, the weighted mean key into kbar[block] (one block of 128).
extern "C" __global__ void __launch_bounds__(128) hy_dash_close(const float* __restrict__ open, const float* __restrict__ hc,
                                                                float* __restrict__ kbar, const int* __restrict__ rec, int n,
                                                                int block)
{
    PDL_PRO();
    __shared__ float aw[64];
    const int tid = threadIdx.x, d = 128;
    const int pos0 = rec[0], end = pos0 + n;
    const float inv_sqrt = rsqrtf((float)d);
    for (int b = pos0 / block; b <= (end - 1) / block; b++) {
        if ((b + 1) * block > end) break;
        const size_t at = (size_t)(b % 3) * block;
        if (tid < block) {
            const float4* k4 = (const float4*)(open + (at + tid) * d);
            const float4* h4 = (const float4*)hc;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int e = 0; e < d / 4; e++) {
                const float4 a = k4[e], c = h4[e];
                acc.x = fmaf(a.x, c.x, acc.x);
                acc.y = fmaf(a.y, c.y, acc.y);
                acc.z = fmaf(a.z, c.z, acc.z);
                acc.w = fmaf(a.w, c.w, acc.w);
            }
            aw[tid] = dash_clamp((acc.x + acc.y + acc.z + acc.w) * inv_sqrt);
        }
        __syncthreads();
        if (tid == 0) {
            float mx = -1.0e30f;
            for (int t = 0; t < block; t++) mx = fmaxf(mx, aw[t]);
            float den = 0.0f;
            for (int t = 0; t < block; t++) {
                const float v = expf(aw[t] - mx);
                aw[t] = v;
                den += v;
            }
            den = 1.0f / fmaxf(den, 1.0e-6f);
            for (int t = 0; t < block; t++) aw[t] *= den;
        }
        __syncthreads();
        float acc = 0.0f;
        for (int t = 0; t < block; t++) acc = fmaf(aw[t], open[(at + t) * d + tid], acc);
        kbar[(size_t)b * d + tid] = acc;
        __syncthreads();
    }
}

// The attend of head h of row b (grid (nh, n), 256 threads) over the read set
// and the local window: q from `hy_qk`'s layout [kv head][row][head of the
// group][HD], K / V the mirror's f16 rows [slot][nkv][HD] (position r at slot
// slot0 + r - pos0); the output (gated) into the planes, or f16 rows [n][nh][HD].
extern "C" __global__ void __launch_bounds__(256) hy_dash_attend(
    const float* __restrict__ qg, const u16* __restrict__ Km, const u16* __restrict__ Vm, const unsigned* __restrict__ sel,
    const float* __restrict__ sbias, const float* __restrict__ gate, u16* __restrict__ p0, u16* __restrict__ p1, int pstride,
    u16* __restrict__ oh, const int* __restrict__ rec, const int* __restrict__ ci, int slot0_, int nh, int nkv, int n, int block,
    int window, float scale)
{
    PDL_PRO();
    const int h = blockIdx.x, row = blockIdx.y, lid = threadIdx.x;
    if (h >= nh || row >= n) return;
    const int hpk = nh / nkv, g = h / hpk, jh = h - g * hpk;
    const int pos0 = rec[0], pos = pos0 + row;
    const int slot0 = ci ? ci[1] : slot0_;
    const unsigned* s = sel + row * 17;
    const int remote = (int)s[0] * block, total = remote + window;
    const int lo = max(pos + 1 - window, 0);
    __shared__ float wsc[512];
    __shared__ int wrow[512];
    __shared__ float red[256];
    __shared__ float4 vsum[256];
    __shared__ float qsh[HD];
    const float* q = qg + (((size_t)g * n + row) * hpk + jh) * HD;
    for (int i = lid; i < HD; i += 256) qsh[i] = q[i];
    __syncthreads();
    float mym = -1.0e30f;
    for (int part = 0; part < 2; part++) {
        const int i = lid + part * 256;
        int r = -1;
        float bias = 0.0f;
        if (i < remote) {
            const int sb = i / block;
            const int rr = (int)s[1 + sb] * block + i % block;
            // the local window wins on overlap
            if (rr < lo) {
                r = rr;
                bias = sbias[row * 16 + sb];
            }
        } else if (i < total) {
            const int rr = lo + i - remote;
            if (rr <= pos) r = rr;
        }
        wrow[i] = r;
        if (r >= 0) {
            const u16* kr = Km + ((size_t)(slot0 + r - pos0) * nkv + g) * HD;
            float acc = 0.0f;
            for (int e = 0; e < HD; e++) acc = fmaf(qsh[e], h2f(kr[e]), acc);
            const float v = acc * scale + bias;
            wsc[i] = v;
            mym = fmaxf(mym, v);
        }
    }
    red[lid] = mym;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) red[lid] = fmaxf(red[lid], red[lid + st]);
        __syncthreads();
    }
    const float mx = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int part = 0; part < 2; part++) {
        const int i = lid + part * 256;
        if (wrow[i] >= 0) {
            const float e = expf(wsc[i] - mx);
            wsc[i] = e;
            sum += e;
        }
    }
    red[lid] = sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    // the rows split over the eight warps: (warp lid >> 5, four values lid & 31)
    const int quad = lid & 31, warp = lid >> 5;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (quad < HD / 4) {
        for (int i = warp; i < total; i += 8) {
            const int r = wrow[i];
            if (r < 0) continue;
            const u16* vr = Vm + ((size_t)(slot0 + r - pos0) * nkv + g) * HD + quad * 4;
            const float w = wsc[i];
            acc.x = fmaf(w, h2f(vr[0]), acc.x);
            acc.y = fmaf(w, h2f(vr[1]), acc.y);
            acc.z = fmaf(w, h2f(vr[2]), acc.z);
            acc.w = fmaf(w, h2f(vr[3]), acc.w);
        }
    }
    vsum[lid] = acc;
    __syncthreads();
    for (int wst = 4; wst > 0; wst >>= 1) {
        if (warp < wst) {
            float4 a = vsum[lid], b = vsum[lid + wst * 32];
            vsum[lid] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
        __syncthreads();
    }
    if (warp == 0 && quad < HD / 4) {
        const float4 v = vsum[lid];
        const float o[4] = {v.x * inv, v.y * inv, v.z * inv, v.w * inv};
        for (int c = 0; c < 4; c++) {
            const int dd = quad * 4 + c;
            float a = o[c];
            if (gate) a = __fmul_rn(a, sigm(gate[((size_t)row * nh + h) * HD + dd]));
            if (p0) put3(p0, p1, p1, (size_t)row * pstride + (size_t)h * HD + dd, a);
            else oh[((size_t)row * nh + h) * HD + dd] = f2h_sat(a);
        }
    }
}

// ------------------------------------------------------------------- KDA
//
// Kimi Delta Attention (`linear_core::kda_step`): the GDN front's conv,
// SiLU and q / k L2 norms (`hy_gdn_front` over the q | k | v channels), then
// a decay per key channel and the delta rule with it.

// gd [n][nh dk] = exp(log-decay(f + dt_bias)), beta [n][nh] = sigmoid(b):
// log-decay -exp(A) softplus(x), or lb sigmoid(exp(A) x) (`lb_on`); A by
// head, by key dim or by channel as `a_len` says.
extern "C" __global__ void hy_kda_gates(const float* __restrict__ f, int fstride, const float* __restrict__ braw, int bstride,
                                        const float* __restrict__ a_log, int a_len, const float* __restrict__ dt_bias,
                                        float* __restrict__ gd, float* __restrict__ beta, int n, int nh, int dk, int lb_on,
                                        float lb)
{
    PDL_PRO();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int kd = nh * dk;
    if (i >= (size_t)n * kd) return;
    const int t = (int)(i / kd), c = (int)(i % kd), h = c / dk, d = c - h * dk;
    const float a = a_len == nh ? a_log[h] : (a_len == dk ? a_log[d] : a_log[c]);
    const float x = __fadd_rn(f[(size_t)t * fstride + c], dt_bias[c]);
    float ld;
    if (lb_on) ld = lb / (1.0f + expf(-__fmul_rn(expf(a), x)));
    else ld = -__fmul_rn(expf(a), x > 20.0f ? x : log1pf(expf(x)));
    gd[i] = expf(ld);
    if (d == 0) beta[(size_t)t * nh + h] = 1.0f / (1.0f + expf(-braw[(size_t)t * bstride + h]));
}

// The KDA step with a lane a state column for dk = 128, `gdn_scan4_body`'s
// layout: the key channels' decay folds into the k readout (kv = (k gd)ᵀ S),
// delta = beta (v - kv), S = gd S + k deltaᵀ, o = qᵀ S. cq rows [c_dim]
// (q | k | v, normed), gd [n][nh 128], beta [n][nh]; any n, 16 rows at a
// time through the workgroup tiles (the prompt path's chunks).
extern "C" __global__ void __launch_bounds__(128) hy_kda_scan4(const float* __restrict__ cq, const float* __restrict__ gdr,
                                                              const float* __restrict__ betar, float* S, float* __restrict__ o,
                                                              int n, int c_dim, int nh, int dv, float* __restrict__ ring,
                                                              const float* __restrict__ qkv, int qstride, int kk)
{
    PDL_PRO();
    const int sblocks = nh * (dv >> 5);
    if ((int)blockIdx.x >= sblocks) {
        // blocks past the state's move the conv ring, as `hy_gdn_scan4`'s do
        const int c = ((int)blockIdx.x - sblocks) * blockDim.x + threadIdx.x;
        if (!ring || c >= c_dim || n <= 0) return;
        float nr[8];
        for (int j = 0; j < kk - 1 && j < 8; j++) {
            const int src = n - (kk - 1) + j;
            nr[j] = src >= 0 ? qkv[(u64)src * qstride + c] : ring[(u64)(kk - 1 + src) * c_dim + c];
        }
        for (int j = 0; j < kk - 1 && j < 8; j++) ring[(u64)j * c_dim + c] = nr[j];
        return;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int wpr = dv >> 5;
    const int h = blockIdx.x / wpr, j = (blockIdx.x - h * wpr) * 32 + lane;
    const int kd = nh * 128;
    const size_t base = ((size_t)h * 128 + w * 32) * dv + j;
    float s[32];
#pragma unroll
    for (int i = 0; i < 32; i++) s[i] = S[base + (size_t)i * dv];
    __shared__ float ks[16][128], qs[16][128], gs[16][128];
    __shared__ float bs[16];
    __shared__ float part[2][4][32];
    for (int t0 = 0; t0 < n; t0 += 16) {
    const int nn = min(n - t0, 16);
    // the previous chunk's reads of the tiles are done
    __syncthreads();
    for (int t = w; t < nn; t += 4) {
        const float* row = cq + (size_t)(t0 + t) * c_dim;
        *(float4*)(&ks[t][lane * 4]) = *(const float4*)(row + kd + (size_t)h * 128 + lane * 4);
        *(float4*)(&qs[t][lane * 4]) = *(const float4*)(row + (size_t)h * 128 + lane * 4);
        *(float4*)(&gs[t][lane * 4]) = *(const float4*)(gdr + (size_t)(t0 + t) * kd + (size_t)h * 128 + lane * 4);
        if (lane == 0) bs[t] = betar[(size_t)(t0 + t) * nh + h];
    }
    float vv[16];
#pragma unroll
    for (int t = 0; t < 16; t++) vv[t] = t < nn ? cq[(size_t)(t0 + t) * c_dim + 2 * kd + (size_t)h * dv + j] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 16; t++) {
        if (t >= nn) break;
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
            a0 = fmaf(s[i], __fmul_rn(ks[t][w * 32 + i], gs[t][w * 32 + i]), a0);
            a1 = fmaf(s[i + 1], __fmul_rn(ks[t][w * 32 + i + 1], gs[t][w * 32 + i + 1]), a1);
        }
        part[0][w][lane] = __fadd_rn(a0, a1);
        __syncthreads();
        const float kv = __fadd_rn(__fadd_rn(__fadd_rn(part[0][0][lane], part[0][1][lane]), part[0][2][lane]), part[0][3][lane]);
        const float delta = __fmul_rn(__fsub_rn(vv[t], kv), bs[t]);
        float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
            s[i] = fmaf(ks[t][w * 32 + i], delta, __fmul_rn(gs[t][w * 32 + i], s[i]));
            s[i + 1] = fmaf(ks[t][w * 32 + i + 1], delta, __fmul_rn(gs[t][w * 32 + i + 1], s[i + 1]));
            b0 = fmaf(qs[t][w * 32 + i], s[i], b0);
            b1 = fmaf(qs[t][w * 32 + i + 1], s[i + 1], b1);
        }
        part[1][w][lane] = __fadd_rn(b0, b1);
        __syncthreads();
        if (w == 0 && o)
            o[(size_t)(t0 + t) * nh * dv + (size_t)h * dv + j] =
                __fadd_rn(__fadd_rn(__fadd_rn(part[1][0][lane], part[1][1][lane]), part[1][2][lane]), part[1][3][lane]);
    }
    }
#pragma unroll
    for (int i = 0; i < 32; i++) S[base + (size_t)i * dv] = s[i];
}

// ------------------------------------------------------------------- MLA
//
// DeepSeek-V2 Multi-head Latent Attention as multi-head attention
// (`pipeline::mla_attention`): the latent's RMS norm into the planes for
// kv_b, the heads' keys [k_rope | k_nope] and values [v | 0] (as wide as the
// keys), and the attention's output heads cut back to v wide.

// The latent (the first `lora` of a row `stride` long) RMS-normed with w, a
// block a row, into the planes (`pstride` a row).
extern "C" __global__ void hy_mla_lat(const float* __restrict__ kva, int stride, const float* __restrict__ w, int lora,
                                      float eps, u16* __restrict__ p0, u16* __restrict__ p1, int pstride)
{
    PDL_PRO();
    __shared__ float red[32];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const float* x = kva + (size_t)r * stride;
    float s = 0.0f;
    for (int i = tid; i < lora; i += blockDim.x) s = fmaf(x[i], x[i], s);
    for (int k = 16; k > 0; k >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, k));
    if (lane == 0) red[warp] = s;
    __syncthreads();
    __shared__ float inv_s;
    if (tid == 0) {
        double tot = 0.0;
        for (int k = 0; k < NW; k++) tot += (double)red[k];
        inv_s = 1.0f / (float)sqrt(tot / (double)lora + (double)eps);
    }
    __syncthreads();
    const float inv = inv_s;
    for (int i = tid; i < lora; i += blockDim.x) put3(p0, p1, p1, (size_t)r * pstride + i, __fmul_rn(__fmul_rn(x[i], inv), w[i]));
}

// k [n][nh][rope + nope] = [k_rope (the row's shared rope key) | k_nope],
// v [n][nh][rope + nope] = [v | 0]; kva rows `kstride` long (the latent,
// then the rope key), kvb [n][nh][nope + v].
extern "C" __global__ void hy_mla_kv(const float* __restrict__ kva, int kstride, const float* __restrict__ kvb, float* __restrict__ k,
                                     float* __restrict__ v, int n, int nh, int rope, int nope, int vd, int lora)
{
    PDL_PRO();
    const int hd = rope + nope;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * nh * hd) return;
    const int d = (int)(i % hd);
    const size_t th = i / hd;
    const int h = (int)(th % nh), t = (int)(th / nh);
    const float* b = kvb + ((size_t)t * nh + h) * (nope + vd);
    k[i] = d < rope ? kva[(size_t)t * kstride + lora + d] : b[d - rope];
    v[i] = d < vd ? b[nope + d] : 0.0f;
}

// ---------------------------------------------- DSA (GLM-5.3)
//
// Past `index_topk` positions a GLM DSA layer attends only to the positions
// its indexer picks. The layer keeps, a position each, the normed MLA latent,
// the layer-normed index key and the pool gate; every `kp` positions make a
// pool whose key is the gate-softmax mixture of its keys. A row scores every
// complete pool (sum over the index heads of w_h relu(q_h . key / sqrt(id))),
// keeps the topk / kp best (score, then the lower pool) and the incomplete
// tail, and attends over those positions in the absorbed form: the query
// through kv_b's key part into the latent space, the softmax over the
// selected latents, the mixture back through kv_b's value part
// (`glm5_next::dsa_forward` / `dsa_absorbed`).

// A block a row: the latent normed (as `hy_mla_lat`), the index key
// layer-normed (eps 1e-6, f64 moments) and the pool gate, into the caches at
// the row's position. xk rows: [index key | pool gate | head weights].
extern "C" __global__ void hy_dsa_put(const float* __restrict__ kva, int kstride, const float* __restrict__ lw, int lora, float eps,
                                      const float* __restrict__ xk, int xstride, const float* __restrict__ kn_w,
                                      const float* __restrict__ kn_b, int id, float* __restrict__ lat, float* __restrict__ ikc,
                                      float* __restrict__ gtc, int pos0)
{
    PDL_PRO();
    __shared__ float red[32];
    __shared__ double dred[2][32];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const size_t pos = (size_t)pos0 + r;
    const float* x = kva + (size_t)r * kstride;
    float s = 0.0f;
    for (int i = tid; i < lora; i += blockDim.x) s = fmaf(x[i], x[i], s);
    for (int k = 16; k > 0; k >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, k));
    if (lane == 0) red[warp] = s;
    __syncthreads();
    double tot = 0.0;
    for (int k = 0; k < NW; k++) tot += (double)red[k];
    const float inv = 1.0f / (float)sqrt(tot / (double)lora + (double)eps);
    for (int i = tid; i < lora; i += blockDim.x) lat[pos * lora + i] = __fmul_rn(__fmul_rn(x[i], inv), lw[i]);
    // the index key's LayerNorm
    const float* k = xk + (size_t)r * xstride;
    double m1 = 0.0;
    for (int i = tid; i < id; i += blockDim.x) m1 += (double)k[i];
    for (int o = 16; o > 0; o >>= 1) m1 += __shfl_xor_sync(FULL, m1, o);
    if (lane == 0) dred[0][warp] = m1;
    __syncthreads();
    double mean = 0.0;
    for (int w = 0; w < NW; w++) mean += dred[0][w];
    mean /= (double)id;
    double m2 = 0.0;
    for (int i = tid; i < id; i += blockDim.x) {
        const double d = (double)k[i] - mean;
        m2 += d * d;
    }
    for (int o = 16; o > 0; o >>= 1) m2 += __shfl_xor_sync(FULL, m2, o);
    if (lane == 0) dred[1][warp] = m2;
    __syncthreads();
    double var = 0.0;
    for (int w = 0; w < NW; w++) var += dred[1][w];
    var /= (double)id;
    const float kinv = (float)(1.0 / sqrt(var + 1e-6));
    const float mf = (float)mean;
    for (int i = tid; i < id; i += blockDim.x) {
        ikc[pos * id + i] = __fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(k[i], mf), kinv), kn_w[i]), kn_b[i]);
        gtc[pos * id + i] = k[id + i];
    }
}

// Pools [p0, p0 + np): a thread a (pool, channel), the gate-softmax mixture
// of the pool's index keys (the gate plus the pool's position embedding).
extern "C" __global__ void hy_dsa_pool(const float* __restrict__ ikc, const float* __restrict__ gtc, const float* __restrict__ ape,
                                       float* __restrict__ pooled, int p0, int np, int kp, int id)
{
    PDL_PRO();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)np * id) return;
    const int d = (int)(i % id);
    const size_t p = (size_t)p0 + i / id;
    float mx = -3.0e38f;
    for (int t = 0; t < kp; t++) mx = fmaxf(mx, __fadd_rn(gtc[(p * kp + t) * id + d], ape[(size_t)t * id + d]));
    float z = 0.0f, v = 0.0f;
    for (int t = 0; t < kp; t++) {
        const float e = expf(__fsub_rn(__fadd_rn(gtc[(p * kp + t) * id + d], ape[(size_t)t * id + d]), mx));
        z = __fadd_rn(z, e);
        v = fmaf(e, ikc[(p * kp + t) * id + d], v);
    }
    pooled[p * id + d] = __fdiv_rn(v, fmaxf(z, 1.17549435e-38f));
}

// A warp a pool: the row's score of every complete pool.
extern "C" __global__ void hy_dsa_score(const float* __restrict__ iq, const float* __restrict__ xk, int xstride, int id, int ih,
                                        const float* __restrict__ pooled, int np, float* __restrict__ sc)
{
    PDL_PRO();
    const int lane = threadIdx.x & 31;
    const int p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= np) return;
    const float* key = pooled + (size_t)p * id;
    const float iscale = 1.0f / sqrtf((float)id), hscale = 1.0f / sqrtf((float)ih);
    float score = 0.0f;
    for (int h = 0; h < ih; h++) {
        const float* qh = iq + (size_t)h * id;
        float d = 0.0f;
        for (int e = lane; e < id; e += 32) d = fmaf(qh[e], key[e], d);
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(FULL, d, o);
        const float w = __fmul_rn(xk[2 * id + h], hscale);
        score = fmaf(w, fmaxf(__fmul_rn(d, iscale), 0.0f), score);
    }
    if (lane == 0) sc[p] = score;
}

__device__ __forceinline__ u32 dsa_key(float f)
{
    const u32 b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// One block: the row's selected positions in pool order — the keep best
// complete pools (the keep-th score found by bisection over the order-keyed
// bits, ties to the lower pool) as their kp positions each, then the tail
// [np kp, npos). Every pool when there are no more than keep.
extern "C" __global__ void hy_dsa_select(const float* __restrict__ sc, int np, int keep, int kp, int npos, int* __restrict__ sel,
                                         int* __restrict__ nsel)
{
    PDL_PRO();
    __shared__ u32 cnt[2];
    __shared__ int pre[1024];
    const int tid = threadIdx.x, NT = blockDim.x;
    u32 t = 0;
    int need = keep;
    const bool all = np <= keep;
    if (!all) {
        // the largest T with count(key >= T) >= keep
        u32 lo = 0u, hi = 0xFFFFFFFFu;
        while (lo < hi) {
            const u32 mid = lo + ((hi - lo) >> 1) + 1u;
            if (tid == 0) cnt[0] = 0;
            __syncthreads();
            u32 c = 0;
            for (int p = tid; p < np; p += NT) c += dsa_key(sc[p]) >= mid;
            atomicAdd(&cnt[0], c);
            __syncthreads();
            const u32 tot = cnt[0];
            __syncthreads();
            if (tot >= (u32)keep) lo = mid; else hi = mid - 1u;
        }
        t = lo;
        if (tid == 0) cnt[1] = 0;
        __syncthreads();
        u32 g = 0;
        for (int p = tid; p < np; p += NT) g += dsa_key(sc[p]) > t;
        atomicAdd(&cnt[1], g);
        __syncthreads();
        need = keep - (int)cnt[1];
    }
    // a contiguous run of pools a thread: its picks, prefix-summed over the block
    const int per = (np + NT - 1) / NT, a = tid * per, b = min(np, a + per);
    int gt = 0, eq = 0;
    for (int p = a; p < b; p++) {
        if (all) { gt++; continue; }
        const u32 k = dsa_key(sc[p]);
        gt += k > t;
        eq += k == t;
    }
    // eq first: the ties go to the lower pools
    pre[tid] = eq;
    __syncthreads();
    for (int o = 1; o < NT; o <<= 1) {
        const int v = tid >= o ? pre[tid - o] : 0;
        __syncthreads();
        pre[tid] += v;
        __syncthreads();
    }
    int eq_before = pre[tid] - eq;
    __syncthreads();
    int mine = gt + max(0, min(eq, need - eq_before));
    pre[tid] = mine;
    __syncthreads();
    for (int o = 1; o < NT; o <<= 1) {
        const int v = tid >= o ? pre[tid - o] : 0;
        __syncthreads();
        pre[tid] += v;
        __syncthreads();
    }
    int at = (pre[tid] - mine) * kp;
    int eq_seen = eq_before;
    for (int p = a; p < b; p++) {
        bool take = all;
        if (!all) {
            const u32 k = dsa_key(sc[p]);
            if (k > t) take = true;
            else if (k == t) { take = eq_seen < need; eq_seen++; }
        }
        if (take) {
            for (int j = 0; j < kp; j++) sel[at + j] = p * kp + j;
            at += kp;
        }
    }
    const int chosen = pre[NT - 1];
    __syncthreads();
    const int tail0 = np * kp;
    for (int q = tail0 + tid; q < npos; q += NT) sel[chosen * kp + q - tail0] = q;
    if (tid == 0) *nsel = chosen * kp + (npos - tail0);
}

// The query's heads through kv_b's key part: qlat[h][l] = sum_d q[h][d] Wk[h][d][l]
// (a thread a latent channel; wkv f32 rows [nh (nope + vd)][lora]).
extern "C" __global__ void hy_dsa_qlat(const float* __restrict__ q, int qoff, int hd, const float* __restrict__ wkv, int nope, int vd,
                                       int lora, float* __restrict__ qlat)
{
    PDL_PRO();
    const int h = blockIdx.y, l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= lora) return;
    const float* qh = q + (size_t)h * hd + qoff;
    const float* wk = wkv + (size_t)h * (nope + vd) * lora;
    float a = 0.0f;
    for (int d = 0; d < nope; d++) a = fmaf(qh[d], wk[(size_t)d * lora + l], a);
    qlat[(size_t)h * lora + l] = a;
}

// A block a head: the scores over the selected latents, their softmax and
// the mixture of the latents (olat).
extern "C" __global__ void hy_dsa_attn(const float* __restrict__ qlat, const float* __restrict__ lat, const int* __restrict__ sel,
                                       const int* __restrict__ nsel, int lora, float scale, float* __restrict__ olat)
{
    PDL_PRO();
    extern __shared__ float sh[];
    __shared__ float red[32];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const int ns = *nsel;
    const float* qh = qlat + (size_t)h * lora;
    float mx = -3.0e38f;
    for (int j = warp; j < ns; j += NW) {
        const float* row = lat + (size_t)sel[j] * lora;
        float d = 0.0f;
        for (int e = lane; e < lora; e += 32) d = fmaf(qh[e], row[e], d);
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(FULL, d, o);
        d = __fmul_rn(d, scale);
        if (lane == 0) sh[j] = d;
        mx = fmaxf(mx, d);
    }
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = -3.0e38f;
    for (int w = 0; w < NW; w++) mx = fmaxf(mx, red[w]);
    __syncthreads();
    float z = 0.0f;
    for (int j = tid; j < ns; j += blockDim.x) {
        const float e = expf(__fsub_rn(sh[j], mx));
        sh[j] = e;
        z = __fadd_rn(z, e);
    }
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(FULL, z, o);
    if (lane == 0) red[warp] = z;
    __syncthreads();
    z = 0.0f;
    for (int w = 0; w < NW; w++) z = __fadd_rn(z, red[w]);
    const float iz = 1.0f / fmaxf(z, 1.17549435e-38f);
    for (int l = tid; l < lora; l += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j < ns; j++) a = fmaf(__fmul_rn(sh[j], iz), lat[(size_t)sel[j] * lora + l], a);
        olat[(size_t)h * lora + l] = a;
    }
}

// A warp an output (head h, channel d): kv_b's value part over the head's
// mixture, into the output planes' row r.
extern "C" __global__ void hy_dsa_out(const float* __restrict__ olat, const float* __restrict__ wkv, int nh, int nope, int vd, int lora,
                                      u16* __restrict__ p0, u16* __restrict__ p1, int pstride, int r)
{
    PDL_PRO();
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (o >= nh * vd) return;
    const int h = o / vd, d = o % vd;
    const float* wv = wkv + ((size_t)h * (nope + vd) + nope + d) * lora;
    const float* m = olat + (size_t)h * lora;
    float a = 0.0f;
    for (int l = lane; l < lora; l += 32) a = fmaf(wv[l], m[l], a);
    for (int k = 16; k > 0; k >>= 1) a += __shfl_xor_sync(FULL, a, k);
    if (lane == 0) put3(p0, p1, p1, (size_t)r * pstride + o, a);
}

// ------------------------------------------------------------ Hy4-flash
//
// Hy4-flash's sparse layers past 2048 positions (`hy4::select_groups` /
// `pool_group`): the latent cache keeps [normed latent | rotated shared key]
// a position, the indexer's token key (RMS-normed) beside it; every 4
// positions make a group whose key is the gate-softmax mixture of the value
// projections of its token keys, RMS-normed and rotated at its first
// position. A row scores the complete groups before its own (GLM's
// `hy_dsa_score`), keeps the best `keep` and its own group, and attends over
// those positions in the absorbed form with the head's sink, the output
// gated element-wise.

// A block a row: the latent normed and the shared key rotated (the row's
// table `tab`, sin / cos pairs) into the latent cache, the token key normed.
__device__ __forceinline__ void hy_hy4_put_body(const float* __restrict__ kva, int kstride, const float* __restrict__ lw,
                                                int lora, int rope, float eps, const float* __restrict__ xk, int xstride,
                                                const float* __restrict__ tkw, int id, const float* __restrict__ tab,
                                                float* __restrict__ lat, float* __restrict__ ikc, int pos0)
{
    __shared__ float red[32];
    const int r = blockIdx.x, tid = threadIdx.x;
    const size_t pos = (size_t)pos0 + r;
    const int latw = lora + rope, half = rope >> 1;
    const float* x = kva + (size_t)r * kstride;
    float s = 0.0f;
    for (int i = tid; i < lora; i += blockDim.x) s = fmaf(x[i], x[i], s);
    s = hy_block_sum(s, red);
    const float inv = rsqrtf(s / (float)lora + eps);
    float* lr = lat + pos * latw;
    for (int i = tid; i < lora; i += blockDim.x) lr[i] = __fmul_rn(__fmul_rn(x[i], inv), lw[i]);
    const float* t = tab + (size_t)r * half * 2;
    for (int i = tid; i < half; i += blockDim.x) {
        const float x0 = x[lora + i], x1 = x[lora + half + i], sn = t[2 * i], c = t[2 * i + 1];
        lr[lora + i] = x0 * c - x1 * sn;
        lr[lora + half + i] = x1 * c + x0 * sn;
    }
    const float* k = xk + (size_t)r * xstride;
    float s2 = 0.0f;
    for (int i = tid; i < id; i += blockDim.x) s2 = fmaf(k[i], k[i], s2);
    s2 = hy_block_sum(s2, red);
    const float kinv = rsqrtf(s2 / (float)id + eps);
    for (int i = tid; i < id; i += blockDim.x) ikc[pos * id + i] = __fmul_rn(__fmul_rn(k[i], kinv), tkw[i]);
}

extern "C" __global__ void hy_hy4_put(const float* __restrict__ kva, int kstride, const float* __restrict__ lw, int lora, int rope,
                                      float eps, const float* __restrict__ xk, int xstride, const float* __restrict__ tkw, int id,
                                      const float* __restrict__ tab, float* __restrict__ lat, float* __restrict__ ikc, int pos0)
{
    PDL_PRO();
    hy_hy4_put_body(kva, kstride, lw, lora, rope, eps, xk, xstride, tkw, id, tab, lat, ikc, pos0);
}

extern "C" __global__ void hy_hy4_put_ci(const float* __restrict__ kva, int kstride, const float* __restrict__ lw, int lora, int rope,
                                         float eps, const float* __restrict__ xk, int xstride, const float* __restrict__ tkw, int id,
                                         const float* __restrict__ tab, float* __restrict__ lat, float* __restrict__ ikc,
                                         const int* __restrict__ ci)
{
    PDL_PRO();
    hy_hy4_put_body(kva, kstride, lw, lora, rope, eps, xk, xstride, tkw, id, tab, lat, ikc, ci[0]);
}

// Groups [p0, p0 + np), a block a group (512 threads for id=128, kp<=8): value and gate
// projections of the group's token keys (f32 `[id][id]`), the gate plus the
// group's position embedding softmaxed over the slots, the mixture normed
// (knw) and its last `rope` channels rotated at the group's first position.
__device__ __forceinline__ void hy_hy4_pool_body(const float* __restrict__ ikc, const float* __restrict__ kv,
                                                 const float* __restrict__ kg, const float* __restrict__ ape,
                                                 const float* __restrict__ knw, float eps, const float* __restrict__ invf,
                                                 const float* __restrict__ turns, int rope, float* __restrict__ pooled,
                                                 int p0, int kp, int id)
{
    extern __shared__ float key[];
    __shared__ float red[32];
    __shared__ float stk[8][128];
    const size_t p = (size_t)p0 + blockIdx.x;
    const int d = threadIdx.x;
    float m;
    if (id == 128 && kp <= 8 && blockDim.x >= 128 && (blockDim.x & 31) == 0) {
        if (d < 128) {
            for (int t = 0; t < kp; t++) stk[t][d] = ikc[(p * kp + t) * 128 + d];
        }
        __syncthreads();
        const int lane = d & 31, warp = d >> 5, NW = blockDim.x >> 5;
        for (int row = warp; row < 128; row += NW) {
            const float4 wv = ((const float4*)(kv + (size_t)row * 128))[lane];
            const float4 wg = ((const float4*)(kg + (size_t)row * 128))[lane];
            float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < kp) {
                    const float4 tv = ((const float4*)stk[t])[lane];
                    a[t] = fmaf(wv.x, tv.x, fmaf(wv.y, tv.y, fmaf(wv.z, tv.z, wv.w * tv.w)));
                    b[t] = fmaf(wg.x, tv.x, fmaf(wg.y, tv.y, fmaf(wg.z, tv.z, wg.w * tv.w)));
                }
            }
#pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < kp) {
                    for (int o = 16; o > 0; o >>= 1) {
                        a[t] += __shfl_xor_sync(FULL, a[t], o);
                        b[t] += __shfl_xor_sync(FULL, b[t], o);
                    }
                }
            }
            if (lane == 0) {
                float g[8];
                float mx = -3.0e38f;
                for (int t = 0; t < kp; t++) {
                    g[t] = b[t] + ape[(size_t)t * 128 + row];
                    mx = fmaxf(mx, g[t]);
                }
                float z = 0.0f, acc = 0.0f;
                for (int t = 0; t < kp; t++) {
                    const float e = expf(g[t] - mx);
                    z += e;
                    acc = fmaf(e, a[t], acc);
                }
                key[row] = acc / z;
            }
        }
        __syncthreads();
        m = (d < 128) ? key[d] : 0.0f;
    } else {
        float v[8], g[8];
        float mx = -3.0e38f;
        for (int t = 0; t < kp && t < 8; t++) {
            const float* tk = ikc + (p * kp + t) * id;
            float a = 0.0f, b = 0.0f;
            for (int c = 0; c < id; c++) {
                a = fmaf(kv[(size_t)d * id + c], tk[c], a);
                b = fmaf(kg[(size_t)d * id + c], tk[c], b);
            }
            v[t] = a;
            g[t] = b + ape[(size_t)t * id + d];
            mx = fmaxf(mx, g[t]);
        }
        float z = 0.0f, acc = 0.0f;
        for (int t = 0; t < kp && t < 8; t++) {
            const float e = expf(g[t] - mx);
            z += e;
            acc = fmaf(e, v[t], acc);
        }
        m = acc / z;
    }
    const float ss = hy_block_sum(m * m, red);
    if (d < id) key[d] = m * rsqrtf(ss / (float)id + eps) * knw[d];
    __syncthreads();
    if (d >= id) return;
    const int half = rope >> 1, base = id - rope;
    float o = key[d];
    if (d >= base) {
        const int i = (d - base) < half ? d - base : d - base - half;
        float sn, c;
        // `turns`: the groups' own (sin, cos), beside pictures
        if (turns) {
            const float* t = turns + (size_t)blockIdx.x * rope + 2 * i;
            sn = t[0];
            c = t[1];
        } else
            sincosf((float)(p * kp) * invf[i], &sn, &c);
        if (d - base < half) o = key[d] * c - key[d + half] * sn;
        else o = key[d] * c + key[d - half] * sn;
    }
    pooled[p * id + d] = o;
}

extern "C" __global__ void hy_hy4_pool(const float* __restrict__ ikc, const float* __restrict__ kv, const float* __restrict__ kg,
                                       const float* __restrict__ ape, const float* __restrict__ knw, float eps,
                                       const float* __restrict__ invf, const float* __restrict__ turns, int rope, float* __restrict__ pooled,
                                       int p0, int kp, int id)
{
    PDL_PRO();
    hy_hy4_pool_body(ikc, kv, kg, ape, knw, eps, invf, turns, rope, pooled, p0, kp, id);
}

extern "C" __global__ void hy_hy4_pool_ci(const float* __restrict__ ikc, const float* __restrict__ kv, const float* __restrict__ kg,
                                          const float* __restrict__ ape, const float* __restrict__ knw, float eps,
                                          const float* __restrict__ invf, const float* __restrict__ turns, int rope, float* __restrict__ pooled,
                                          const int* __restrict__ ci, int n_rows, int kp, int id)
{
    PDL_PRO();
    const int pos0 = ci[0];
    const int p0 = pos0 / kp, p1 = (pos0 + n_rows) / kp;
    if ((int)blockIdx.x >= p1 - p0) return;
    hy_hy4_pool_body(ikc, kv, kg, ape, knw, eps, invf, turns, rope, pooled, p0, kp, id);
}

// The rotary slice of every head of n rows, in place: x[r][h·hstride + off
// + (0..2 half)] by the row's table (sin / cos pairs), half-split.
extern "C" __global__ void hy_rope_rows(float* __restrict__ x, int rstride, int hstride, int off, int half,
                                        const float* __restrict__ tab)
{
    PDL_PRO();
    const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    if (i >= half) return;
    float* v = x + (size_t)r * rstride + (size_t)h * hstride + off;
    const float* t = tab + (size_t)r * half * 2;
    const float x0 = v[i], x1 = v[i + half], sn = t[2 * i], c = t[2 * i + 1];
    v[i] = x0 * c - x1 * sn;
    v[i + half] = x1 * c + x0 * sn;
}

// A block a head: the scores over the selected positions (the absorbed query
// against the latent, the rotated query against the shared key), the softmax
// with the head's sink, the mixture of the latents (olat).
extern "C" __global__ void hy_hy4_attn(const float* __restrict__ qlat, const float* __restrict__ q, int hd, int rope,
                                       const float* __restrict__ lat, int lora, const int* __restrict__ sel,
                                       const int* __restrict__ nsel, float scale, const float* __restrict__ sink,
                                       float* __restrict__ olat)
{
    PDL_PRO();
    extern __shared__ float sh[];
    __shared__ float red[32];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const int ns = *nsel, latw = lora + rope;
    const float* qh = qlat + (size_t)h * lora;
    const float* qr = q + (size_t)h * hd;
    float mx = sink[h];
    for (int j = warp; j < ns; j += NW) {
        const float* row = lat + (size_t)sel[j] * latw;
        float d = 0.0f;
        for (int e = lane; e < lora; e += 32) d = fmaf(qh[e], row[e], d);
        for (int e = lane; e < rope; e += 32) d = fmaf(qr[e], row[lora + e], d);
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(FULL, d, o);
        d = __fmul_rn(d, scale);
        if (lane == 0) sh[j] = d;
        mx = fmaxf(mx, d);
    }
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = sink[h];
    for (int w = 0; w < NW; w++) mx = fmaxf(mx, red[w]);
    __syncthreads();
    float z = 0.0f;
    for (int j = tid; j < ns; j += blockDim.x) {
        const float e = expf(__fsub_rn(sh[j], mx));
        sh[j] = e;
        z = __fadd_rn(z, e);
    }
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(FULL, z, o);
    if (lane == 0) red[warp] = z;
    __syncthreads();
    z = expf(sink[h] - mx);
    for (int w = 0; w < NW; w++) z = __fadd_rn(z, red[w]);
    const float iz = 1.0f / z;
    for (int l = tid; l < lora; l += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j < ns; j++) a = fmaf(__fmul_rn(sh[j], iz), lat[(size_t)sel[j] * latw + l], a);
        olat[(size_t)h * lora + l] = a;
    }
}

// `hy_dsa_out` with the element-wise output gate: a warp an output (head h,
// channel d), kv_b's value part over the head's mixture times
// sigmoid(gate[r][h vd + d]), into the output planes' row r.
extern "C" __global__ void hy_hy4_out(const float* __restrict__ olat, const float* __restrict__ wkv, int nh, int nope, int vd, int lora,
                                      const float* __restrict__ gate, u16* __restrict__ p0, u16* __restrict__ p1, int pstride, int r)
{
    PDL_PRO();
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (o >= nh * vd) return;
    const int h = o / vd, d = o % vd;
    const float* wv = wkv + ((size_t)h * (nope + vd) + nope + d) * lora;
    const float* m = olat + (size_t)h * lora;
    float a = 0.0f;
    for (int l = lane; l < lora; l += 32) a = fmaf(wv[l], m[l], a);
    for (int k = 16; k > 0; k >>= 1) a += __shfl_xor_sync(FULL, a, k);
    if (lane == 0) put3(p0, p1, p1, (size_t)r * pstride + o, a * sigm(gate[(size_t)r * nh * vd + o]));
}

// Planes [n][nh][hd] (the attention's heads) into planes [n][nh][vd] (the
// first vd of each head), for the output projection.
extern "C" __global__ void hy_mla_cut(const u16* __restrict__ s0, const u16* __restrict__ s1, int sstride, u16* __restrict__ d0,
                                      u16* __restrict__ d1, int dstride, int n, int nh, int hd, int vd)
{
    PDL_PRO();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * nh * vd) return;
    const int e = (int)(i % vd);
    const size_t th = i / vd;
    const int h = (int)(th % nh), t = (int)(th / nh);
    const size_t src = (size_t)t * sstride + (size_t)h * hd + e, dst = (size_t)t * dstride + (size_t)h * vd + e;
    d0[dst] = s0[src];
    d1[dst] = s1[src];
}

// `hy_mla_lat` for the prompt path: the normed latent as f16 rows [n][lora]
// (kv_b's GEMM operand) instead of the small path's bf16 planes.
extern "C" __global__ void hy_mla_lat_h(const float* __restrict__ kva, int stride, const float* __restrict__ w, int lora,
                                        float eps, u16* __restrict__ out)
{
    PDL_PRO();
    __shared__ float red[32];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const float* x = kva + (size_t)r * stride;
    float s = 0.0f;
    for (int i = tid; i < lora; i += blockDim.x) s = fmaf(x[i], x[i], s);
    for (int k = 16; k > 0; k >>= 1) s = __fadd_rn(s, __shfl_xor_sync(FULL, s, k));
    if (lane == 0) red[warp] = s;
    __syncthreads();
    double tot = 0.0;
    for (int k = 0; k < NW; k++) tot += (double)red[k];
    const float inv = 1.0f / (float)sqrt(tot / (double)lora + (double)eps);
    for (int i = tid; i < lora; i += blockDim.x) out[(size_t)r * lora + i] = f2h_sat(__fmul_rn(__fmul_rn(x[i], inv), w[i]));
}

// A narrow V (MiMo: 128 of a 192-wide head) widened to the head:
// dst [n][nkv][hd] = [v | 0] from src [n][nkv][vd], so the mirror, the
// attend and the CPU cache all see hd-wide rows; the attention's output is
// cut back to vd (`hy_mla_cut`) for the output product.
extern "C" __global__ void hy_vpad(const float* __restrict__ src, float* __restrict__ dst, int n, int nkv, int vd, int hd)
{
    PDL_PRO();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * nkv * hd) return;
    const int d = (int)(i % hd);
    const size_t th = i / hd;
    dst[i] = d < vd ? src[th * vd + d] : 0.0f;
}

// `hy_mla_cut` for the prompt path: f16 attention rows [n][nh][hd] into
// [n][nh][vd] for the output GEMM.
extern "C" __global__ void hy_mla_cut_h(const u16* __restrict__ src, u16* __restrict__ dst, int n, int nh, int hd, int vd)
{
    PDL_PRO();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * nh * vd) return;
    const int e = (int)(i % vd);
    const size_t th = i / vd;
    dst[i] = src[th * hd + e];
}

// ---- binary low-rank (`blr`, NVG; docs/BLR_NVG.md §3) ---------------------
// A blr matrix runs as two binary tile matrices of the q1 kernels (kind 3):
// V' (a path's latent rows over d_in, group scales l_p[k]) over z = g_p * x,
// then U' (the output rows over the paths' latents, group scales h_p[i]) over
// the latents. This kernel forms z for every (matrix, path) slot of a job set:
// z planes [n][slots * din] = g [slots][din] * x (x as NPL bf16 planes).
extern "C" __global__ void hy_blr_z(const u16* __restrict__ x0, const u16* __restrict__ x1, const u16* __restrict__ x2,
                                    int xstride, const float* __restrict__ g, int din, int slots, u16* __restrict__ z0,
                                    u16* __restrict__ z1)
{
    PDL_PRO();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y;
    if (i >= (size_t)slots * din) return;
    const size_t xi = (size_t)j * xstride + (int)(i % din);
    float x = __fadd_rn(bf2f(x0[xi]), bf2f(x1[xi]));
    if (NPL > 2) x = __fadd_rn(x, bf2f(x2[xi]));
    put3(z0, z1, z1, (size_t)j * slots * din + i, __fmul_rn(g[i], x));
}

// ---- Volta (sm_70) FP16 Tensor Core grouped MoE + multi-GPU job filter ----

// Gather picked f32 rows [nk] from `xn` [b][hidden] into single-plane power-of-two scaled FP16 layout (`hy_h1_group`).
// One warp handles one (q, 32-column group).
extern "C" __global__ void hy_moe_gather_h1(const float* __restrict__ xn, const int* __restrict__ src,
                                            int total, int hidden, u16* __restrict__ o0, float* __restrict__ sc)
{
    const size_t w = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, gpr = hidden >> 5;
    const size_t q = w / gpr;
    if (q >= (size_t)total) return;
    const int g = (int)(w - q * gpr);
    const float v = xn[(size_t)src[q] * hidden + g * 32 + lane];
    u16 hi;
    float down;
    const int perm = hy_h1_group(v, lane, hi, down);
    o0[q * hidden + g * 32 + perm] = hi;
    if (lane == 0) sc[q * gpr + g] = down;
}

// Gather ONLY active jobs' f32 rows [r0 .. r0+nr] from `xn` [b][hidden] into `hy_h1_group` FP16 + scale layout.
// Block j handles job j (using gu_a's xoff = r0 * hidden and nr).
extern "C" __global__ void hy_moe_gather_h1_jobs(const HyJob* __restrict__ jobs, int njobs,
                                                 const float* __restrict__ xn, const int* __restrict__ src,
                                                 u16* __restrict__ o0, float* __restrict__ sc, int hidden)
{
    const int j = (int)blockIdx.x;
    if (j >= njobs) return;
    const HyJob jb = jobs[j];
    if (jb.rows <= 0 || jb.nr <= 0) return;
    const int gpr = hidden >> 5;
    const int r0 = jb.xoff / hidden;
    const int nr = jb.nr;
    const int total_w = nr * gpr;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, NW = blockDim.x >> 5;
    for (int wi = warp; wi < total_w; wi += NW) {
        const int r = r0 + wi / gpr;
        const int g = wi % gpr;
        const float v = xn[(size_t)src[r] * hidden + g * 32 + lane];
        u16 hi;
        float down;
        const int perm = hy_h1_group(v, lane, hi, down);
        o0[(size_t)r * hidden + g * 32 + perm] = hi;
        if (lane == 0) sc[(size_t)r * gpr + g] = down;
    }
}

// Convert only active jobs' f32 intermediate rows [r0 .. r0+nr][cols] into `hy_h1_group` FP16 + scale layout.
// Block j handles job j (using dn_a's xoff = r0 * cols and nr).
extern "C" __global__ void hy_f32_to_h1_jobs(const HyJob* __restrict__ jobs, int njobs,
                                             const float* __restrict__ src, u16* __restrict__ o0,
                                             float* __restrict__ sc, int cols)
{
    const int j = (int)blockIdx.x;
    if (j >= njobs) return;
    const HyJob jb = jobs[j];
    if (jb.rows <= 0 || jb.nr <= 0) return;
    const int gpr = cols >> 5;
    const int r0 = jb.xoff / cols;
    const int nr = jb.nr;
    const int total_w = nr * gpr;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, NW = blockDim.x >> 5;
    for (int wi = warp; wi < total_w; wi += NW) {
        const int r = r0 + wi / gpr;
        const int g = wi % gpr;
        const size_t base = (size_t)r * cols + g * 32;
        u16 hi;
        float down;
        const int perm = hy_h1_group(src[base + lane], lane, hi, down);
        o0[base + perm] = hi;
        if (lane == 0) sc[(size_t)r * gpr + g] = down;
    }
}

// Filter a layer's (gu, dn) job tables to the experts resident inside [arena_lo, arena_hi).
// Optionally remaps gu's output pointer(s) to a card-local intermediate buffer (and scales offset x2 for f32).
extern "C" __global__ void hy_moe_filter_jobs(const HyJob* __restrict__ src_gu, const HyJob* __restrict__ src_dn,
                                              HyJob* __restrict__ dst_gu, HyJob* __restrict__ dst_dn,
                                              int nj, u64 arena_lo, u64 arena_hi,
                                              u64 qq0_old, u64 qq1_old, u64 qq0_new, u64 qq1_new, int f32_gu)
{
    for (int j = threadIdx.x; j < nj; j += blockDim.x) {
        HyJob g = src_gu[j];
        HyJob d = src_dn[j];
        const bool keep = (g.rows > 0) && (d.rows > 0) && (g.w >= arena_lo) && (g.w < arena_hi) && (d.w >= arena_lo) && (d.w < arena_hi);
        if (!keep) {
            g.rows = 0;
            g.nr = 0;
            d.rows = 0;
            d.nr = 0;
        } else if (qq0_new != 0) {
            const u64 off = g.y - qq0_old;
            if (f32_gu) {
                g.y = qq0_new + 2u * off;
                g.res = 0;
            } else {
                g.y = qq0_new + off;
                if (qq1_new != 0) g.res = qq1_new + (g.res - qq1_old);
            }
        }
        dst_gu[j] = g;
        dst_dn[j] = d;
    }
}

struct HyFilterCard {
    u64 dst_gu;
    u64 dst_dn;
    u64 arena_lo;
    u64 arena_hi;
    u64 qq0_new;
    u64 qq1_new;
    u64 dst_cnt;
};

struct HyFilterPack {
    HyFilterCard c[8];
};

// Graph-capturable P2P dual-plane copy executed on the peer card's stream.
extern "C" __global__ void hy_copy_p2p_u16(const u16* __restrict__ s0, const u16* __restrict__ s1,
                                           u16* __restrict__ d0, u16* __restrict__ d1, int n_u16)
{
    const bool aligned = ((n_u16 & 7) == 0)
        && (((u64)s0 | (u64)s1 | (u64)d0 | (u64)d1) & 15u) == 0;
    if (aligned) {
        const int n4 = n_u16 >> 3;
        const uint4* a0 = (const uint4*)s0;
        const uint4* a1 = (const uint4*)s1;
        uint4* b0 = (uint4*)d0;
        uint4* b1 = (uint4*)d1;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
            b0[i] = a0[i];
            b1[i] = a1[i];
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_u16; i += gridDim.x * blockDim.x) {
            d0[i] = s0[i];
            d1[i] = s1[i];
        }
    }
}

// Compacting multi-GPU job filter (nj <= 256, 256 threads/block, 1 block per card).
// Writes only active kept jobs with compacted blk0 = idx * bpj and stores count in *fc.dst_cnt.
extern "C" __global__ void hy_moe_filter_jobs_c(const HyJob* __restrict__ src_gu, const HyJob* __restrict__ src_dn,
                                                HyFilterPack pack, int nj, u64 qq0_old, u64 qq1_old,
                                                int bpg, int bpd)
{
    const HyFilterCard fc = pack.c[blockIdx.x];
    HyJob* dst_gu = (HyJob*)fc.dst_gu;
    HyJob* dst_dn = (HyJob*)fc.dst_dn;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ int wsum[8];
    HyJob g, d;
    bool keep = false;
    if (tid < nj) {
        g = src_gu[tid];
        d = src_dn[tid];
        keep = (g.rows > 0) && (d.rows > 0) && (g.w >= fc.arena_lo) && (g.w < fc.arena_hi)
            && (d.w >= fc.arena_lo) && (d.w < fc.arena_hi);
    }
    const unsigned mask = __ballot_sync(FULL, keep);
    if (lane == 0) wsum[warp] = __popc(mask);
    __syncthreads();
    int base = 0;
    for (int w = 0; w < warp; w++) base += wsum[w];
    if (keep) {
        const int idx = base + __popc(mask & ((1u << lane) - 1u));
        g.blk0 = idx * bpg;
        d.blk0 = idx * bpd;
        if (fc.qq0_new != 0) {
            g.y = fc.qq0_new + (g.y - qq0_old);
            if (fc.qq1_new != 0) g.res = fc.qq1_new + (g.res - qq1_old);
        }
        dst_gu[idx] = g;
        dst_dn[idx] = d;
    }
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < 8; w++) tot += wsum[w];
        *(int*)fc.dst_cnt = tot;
    }
}

// Fused multi-GPU job filter: block `blockIdx.x` handles card `pack.c[blockIdx.x]`.
extern "C" __global__ void hy_moe_filter_jobs_n(const HyJob* __restrict__ src_gu, const HyJob* __restrict__ src_dn,
                                                HyFilterPack pack, int nj, u64 qq0_old, u64 qq1_old, int f32_gu)
{
    const HyFilterCard fc = pack.c[blockIdx.x];
    HyJob* dst_gu = (HyJob*)fc.dst_gu;
    HyJob* dst_dn = (HyJob*)fc.dst_dn;
    for (int j = threadIdx.x; j < nj; j += blockDim.x) {
        HyJob g = src_gu[j];
        HyJob d = src_dn[j];
        const bool keep = (g.rows > 0) && (d.rows > 0) && (g.w >= fc.arena_lo) && (g.w < fc.arena_hi) && (d.w >= fc.arena_lo) && (d.w < fc.arena_hi);
        if (!keep) {
            g.rows = 0;
            g.nr = 0;
            d.rows = 0;
            d.nr = 0;
        } else if (fc.qq0_new != 0) {
            const u64 off = g.y - qq0_old;
            if (f32_gu) {
                g.y = fc.qq0_new + 2u * off;
                g.res = 0;
            } else {
                g.y = fc.qq0_new + off;
                if (fc.qq1_new != 0) g.res = fc.qq1_new + (g.res - qq1_old);
            }
        }
        dst_gu[j] = g;
        dst_dn[j] = d;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
__device__ __forceinline__ u32 hy_q2_h2(u32 W, int reg, bool aff) {
    u32 r;
    if (aff) {
        const u32 h = ((W >> (2 * reg)) & 0x00030003u) | 0x64006400u;
        asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(0xE401E401u));
    } else {
        const u32 h = (((W >> (2 * reg)) & 0x00030003u) << 1) | 0x64006400u;
        asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(0xE403E403u));
    }
    return r;
}

__device__ __forceinline__ u32 hy_q4_h2(u32 X, int m) {
    u32 h, r;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(h) : "r"(X >> (4 * m)), "r"(0x000F000Fu), "r"(0x64006400u));
    asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(0xE408E408u));
    return r;
}

// Grouped q2tp/q4tp MoE kernel using Volta m8n8k4 FP16 Tensor Cores (`hy_mma84`).
// Two-pass NT=2 (16 rows per pass, up to 32 rows per job) cuts registers & smem in half on sm_70.
// Direct `jx = bid / bpj` avoids binary search and exits empty blocks after 1 load.
template <int KS>
__device__ __forceinline__ void hy_q24_wmma_g_body(const HyJob* __restrict__ jobs, int njobs,
                                                   const u16* __restrict__ x0, const float* __restrict__ sc,
                                                   int xstride, int nrows_in, int cols, int bpj)
{
    const int bid = (int)blockIdx.x;
    const int jx = bid / bpj;
    if (jx >= njobs) return;
    const HyJob jb = jobs[jx];
    if (jb.rows <= 0) return;
    const int nrows = jb.nr > 0 ? min(nrows_in, jb.nr) : nrows_in;
    if (nrows <= 0) return;
    const int rows = jb.rows, ntile = (rows + 15) >> 4, tile = bid - jx * bpj;
    if (tile >= ntile) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kd = jb.kind & 0xFF;
    const bool is_q4 = (kd == 6);
    const bool is_q2a = (kd == 9);
    const float q2_half = is_q2a ? 1.0f : 0.5f;
    const int gpr = JOB_COLS(jb, cols) >> 5;
    const int per = (gpr + KS - 1) / KS;
    const int g0 = min(gpr, warp * per), g1 = min(gpr, g0 + per);
    const int qp = (lane >> 2) & 3, qm = (lane & 3) | ((lane >> 4) << 2);
    const int cb = lane & 2;
    const int src_lane = (qm << 2) | qp;
    const int r_e = HY84_ROW(lane, 0);
    const int r_o = HY84_ROW(lane, 2);
    const int S1 = xstride >> 5;
    const size_t xoff = (size_t)jb.xoff;
    const int soff = jb.xoff >> 5;
    const u8* Cc = (const u8*)jb.aux0;
    const float2* lad = (const float2*)jb.aux1;
    const int tr0 = tile * 16;
    const float2 pe0 = (tr0 + r_e < rows) ? lad[tr0 + r_e] : make_float2(0.f, 0.f);
    const float2 po0 = (tr0 + r_o < rows) ? lad[tr0 + r_o] : make_float2(0.f, 0.f);
    const float2 pe1 = (tr0 + r_e + 8 < rows) ? lad[tr0 + r_e + 8] : make_float2(0.f, 0.f);
    const float2 po1 = (tr0 + r_o + 8 < rows) ? lad[tr0 + r_o + 8] : make_float2(0.f, 0.f);

    __shared__ float part[KS][2][16][8];
    const int npass = (nrows > 16) ? 2 : 1;
    for (int pass = 0; pass < npass; pass++) {
        const int rbase = pass * 16;
        const int p_rows = min(16, nrows - rbase);
        float acc[2][2][8];
#pragma unroll
        for (int t = 0; t < 2; t++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int i = 0; i < 8; i++) acc[t][h][i] = 0.0f;

        for (int g = g0; g < g1; g++) {
            const size_t tg = (size_t)tile * gpr + g;
            u32 h0x, h0y, h0z, h0w, h1x, h1y, h1z, h1w;
            float we0, wo0, we1, wo1;
            if (is_q4) {
                const uint2 X = ((const uint2*)jb.w)[tg * 32 + src_lane];
                h0x = hy_q4_h2(X.x, 0);
                h0y = hy_q4_h2(X.x, 2);
                h0z = hy_q4_h2(X.y, 0);
                h0w = hy_q4_h2(X.y, 2);
                h1x = hy_q4_h2(X.x, 1);
                h1y = hy_q4_h2(X.x, 3);
                h1z = hy_q4_h2(X.y, 1);
                h1w = hy_q4_h2(X.y, 3);
                we0 = exp2f(fmaf((float)rung(Cc, tg, r_e), pe0.y, pe0.x));
                wo0 = exp2f(fmaf((float)rung(Cc, tg, r_o), po0.y, po0.x));
                we1 = exp2f(fmaf((float)rung(Cc, tg, r_e + 8), pe1.y, pe1.x));
                wo1 = exp2f(fmaf((float)rung(Cc, tg, r_o + 8), po1.y, po1.x));
            } else {
                const u32 W = ((const u32*)jb.w)[tg * 32 + src_lane];
                h0x = hy_q2_h2(W, 0, is_q2a);
                h0y = hy_q2_h2(W, 2, is_q2a);
                h0z = hy_q2_h2(W, 4, is_q2a);
                h0w = hy_q2_h2(W, 6, is_q2a);
                h1x = hy_q2_h2(W, 1, is_q2a);
                h1y = hy_q2_h2(W, 3, is_q2a);
                h1z = hy_q2_h2(W, 5, is_q2a);
                h1w = hy_q2_h2(W, 7, is_q2a);
                const int ce0 = rung(Cc, tg, r_e), co0 = rung(Cc, tg, r_o);
                const int ce1 = rung(Cc, tg, r_e + 8), co1 = rung(Cc, tg, r_o + 8);
                we0 = ce0 ? q2_half * exp2f(fmaf((float)(ce0 - 1), pe0.y, pe0.x)) : 0.0f;
                wo0 = co0 ? q2_half * exp2f(fmaf((float)(co0 - 1), po0.y, po0.x)) : 0.0f;
                we1 = ce1 ? q2_half * exp2f(fmaf((float)(ce1 - 1), pe1.y, pe1.x)) : 0.0f;
                wo1 = co1 ? q2_half * exp2f(fmaf((float)(co1 - 1), po1.y, po1.x)) : 0.0f;
            }
#pragma unroll
            for (int t = 0; t < 2; t++) {
                if (t * 8 >= p_rows) break;
                const int jt = rbase + t * 8 + qm;
                const int ct = rbase + t * 8 + cb;
                const uint4 Ba = (jt < nrows) ? *((const uint4*)(x0 + xoff + (size_t)jt * xstride) + qp + g * 4) : make_uint4(0u, 0u, 0u, 0u);
                const float sb0 = (ct < nrows) ? sc[soff + (size_t)ct * S1 + g] : 0.0f;
                const float sb1 = (ct + 1 < nrows) ? sc[soff + (size_t)(ct + 1) * S1 + g] : 0.0f;
                const float sb4 = (ct + 4 < nrows) ? sc[soff + (size_t)(ct + 4) * S1 + g] : 0.0f;
                const float sb5 = (ct + 5 < nrows) ? sc[soff + (size_t)(ct + 5) * S1 + g] : 0.0f;
                {
                    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    hy_mma84(c, h0x, h0y, Ba.x, Ba.y);
                    hy_mma84(c, h0z, h0w, Ba.z, Ba.w);
                    acc[t][0][0] = fmaf(we0 * sb0, c[0], acc[t][0][0]);
                    acc[t][0][1] = fmaf(we0 * sb1, c[1], acc[t][0][1]);
                    acc[t][0][2] = fmaf(wo0 * sb0, c[2], acc[t][0][2]);
                    acc[t][0][3] = fmaf(wo0 * sb1, c[3], acc[t][0][3]);
                    acc[t][0][4] = fmaf(we0 * sb4, c[4], acc[t][0][4]);
                    acc[t][0][5] = fmaf(we0 * sb5, c[5], acc[t][0][5]);
                    acc[t][0][6] = fmaf(wo0 * sb4, c[6], acc[t][0][6]);
                    acc[t][0][7] = fmaf(wo0 * sb5, c[7], acc[t][0][7]);
                }
                {
                    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    hy_mma84(c, h1x, h1y, Ba.x, Ba.y);
                    hy_mma84(c, h1z, h1w, Ba.z, Ba.w);
                    acc[t][1][0] = fmaf(we1 * sb0, c[0], acc[t][1][0]);
                    acc[t][1][1] = fmaf(we1 * sb1, c[1], acc[t][1][1]);
                    acc[t][1][2] = fmaf(wo1 * sb0, c[2], acc[t][1][2]);
                    acc[t][1][3] = fmaf(wo1 * sb1, c[3], acc[t][1][3]);
                    acc[t][1][4] = fmaf(we1 * sb4, c[4], acc[t][1][4]);
                    acc[t][1][5] = fmaf(we1 * sb5, c[5], acc[t][1][5]);
                    acc[t][1][6] = fmaf(wo1 * sb4, c[6], acc[t][1][6]);
                    acc[t][1][7] = fmaf(wo1 * sb5, c[7], acc[t][1][7]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 2; t++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    float v = acc[t][h][i];
                    v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 4));
                    v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 8));
                    if (qp == 0) part[warp][t][h * 8 + HY84_ROW(lane, i)][cb + (i & 1) + ((i & 4) ? 4 : 0)] = v;
                }
        __syncthreads();
        if (jb.kind & 0x100) {
            float* yf = (float*)jb.y;
            for (int o = tid; o < 2 * 64; o += blockDim.x) {
                const int jj = o & 7, gd = (o >> 3) & 7, t = o >> 6;
                const int jrow = rbase + t * 8 + jj;
                const int r = tile * 8 + gd;
                if (jrow >= nrows || 2 * r >= rows) continue;
                float g = part[0][t][gd][jj], u = part[0][t][gd + 8][jj];
#pragma unroll
                for (int k = 1; k < KS; k++) {
                    g = __fadd_rn(g, part[k][t][gd][jj]);
                    u = __fadd_rn(u, part[k][t][gd + 8][jj]);
                }
                float v;
                if (jb.kind & 0x2000) {
                    const float cu = __int_as_float(jb.pad0);
                    v = __fmul_rn(__fmul_rn(jb.lim * tanhf(g / jb.lim), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)))), cu * tanhf(u / cu));
                } else {
                    if (jb.lim > 0.0f) {
                        g = fminf(g, jb.lim);
                        u = fminf(fmaxf(u, -jb.lim), jb.lim);
                    }
                    const bool oai = (jb.kind & 0x1000) != 0;
                    const float act = (jb.kind & 0x200) ? gelu_t(g) : (jb.kind & 0x400) ? gelu_e(g)
                        : __fdiv_rn(g, __fadd_rn(1.0f, expf(oai ? -1.702f * g : -g)));
                    v = __fmul_rn(act, oai ? __fadd_rn(u, 1.0f) : u);
                }
                if (jb.ocf) v = __fmul_rn(v, ((const float*)jb.ocf)[r]);
                yf[(size_t)jrow * jb.ystride + r] = v;
            }
        } else {
            float* y = (float*)jb.y;
            const float* res = (const float*)jb.res;
            for (int o = tid; o < 2 * 128; o += blockDim.x) {
                const int jj = o & 7, rl = (o >> 3) & 15, t = o >> 7;
                const int jrow = rbase + t * 8 + jj;
                const int r = tile * 16 + rl;
                if (jrow >= nrows || r >= rows) continue;
                float v = part[0][t][rl][jj];
#pragma unroll
                for (int k = 1; k < KS; k++) v = __fadd_rn(v, part[k][t][rl][jj]);
                const size_t at = (size_t)jrow * jb.ystride + r;
                y[at] = res ? __fadd_rn(res[at], v) : v;
            }
        }
        if (pass + 1 < npass) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(32 * 8) hy_q24_wmma_g_4_8(
    const HyJob* __restrict__ jobs, int njobs, const u16* __restrict__ x0,
    const float* __restrict__ sc, int xstride, int n, int cols, int bpj)
{
    hy_q24_wmma_g_body<8>(jobs, njobs, x0, sc, xstride, n, cols, bpj);
}
#else
extern "C" __global__ void hy_q24_wmma_g_4_8(
    const HyJob*, int, const u16*, const float*, int, int, int, int) {}
#endif
