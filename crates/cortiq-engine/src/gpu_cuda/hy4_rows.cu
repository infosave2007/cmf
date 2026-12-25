// Hy4-flash's rows many at a time on CUDA (`gpu_cuda/hyb/hy4_rows.rs`): what
// cuBLAS does not do for its sparse layers past the positions they read whole,
// and the element-wise output gate over f16 rows. Every row reads the latent
// cache at positions of its own, so a row is a batch of the GEMMs.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

#define FULL 0xffffffffu

__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(fminf(fmaxf(f, -65504.0f), 65504.0f)));
    return h;
}
__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float((u32)h << 16); }
__device__ __forceinline__ u16 f2bf(float f) {
    const u32 b = __float_as_uint(f);
    return (u16)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// The query of (head h, row r) in the cache's own coordinates, f16: `c`
// [n][nh][lora + rope] holds its part through the head's key projection of
// the latent (the GEMM's, the scale in it), beside it the rotated part times
// the scale. A row's table: sin / cos pairs.
extern "C" __global__ void hr_query(const float* __restrict__ c, const float* __restrict__ q, int qs, int hd, const float* __restrict__ tab,
                                    int nh, int rope, int lora, float scale, u16* __restrict__ out)
{
    const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, half = rope >> 1, w = lora + rope;
    const size_t at = ((size_t)r * nh + h) * w;
    for (int l = tid; l < lora; l += blockDim.x) out[at + l] = f2h(c[at + l]);
    const float* x = q + (size_t)r * qs + (size_t)h * hd;
    const float* t = tab + (size_t)r * rope;
    for (int i = tid; i < half; i += blockDim.x) {
        const float a = x[i], b = x[half + i], sn = t[2 * i], cs = t[2 * i + 1];
        out[at + lora + i] = f2h((a * cs - b * sn) * scale);
        out[at + lora + half + i] = f2h((b * cs + a * sn) * scale);
    }
}

// A thread a (row, group): the heads' scores s [m][ih][np] cut at 0 and
// weighed by the row's head weights (xk's row from `off` on).
extern "C" __global__ void hr_score(const float* __restrict__ s, const float* __restrict__ xk, int xs, int off, int ih, int m, int np,
                                    float* __restrict__ sc)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)m * np) return;
    const int r = (int)(i / np), p = (int)(i % np);
    const float hscale = 1.0f / sqrtf((float)ih);
    const float* w = xk + (size_t)r * xs + off;
    const float* v = s + (size_t)r * ih * np + p;
    float a = 0.0f;
    for (int h = 0; h < ih; h++) a = fmaf(w[h] * hscale, fmaxf(v[(size_t)h * np], 0.0f), a);
    sc[i] = a;
}

__device__ __forceinline__ u32 order_key(float f)
{
    const u32 b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// A block a row (position pos0 + r): the positions it reads, in order: those
// of the `keep` best groups complete before its own (all of them when there
// are no more; ties to the lower group), then its own group up to itself.
extern "C" __global__ void hr_pick(const float* __restrict__ sc, int stride, int pos0, int keep, int kp, int width,
                                   int* __restrict__ sel, int* __restrict__ nsel)
{
    __shared__ u32 cnt[2];
    __shared__ int pre[1024];
    const int r = blockIdx.x, tid = threadIdx.x, NT = blockDim.x;
    const int npos = pos0 + r + 1, np = (npos - 1) / kp;
    sc += (size_t)r * stride;
    sel += (size_t)r * width;
    const bool all = np <= keep;
    u32 t = 0;
    int need = keep;
    if (!all) {
        // the largest T with count(key >= T) >= keep
        u32 lo = 0u, hi = 0xFFFFFFFFu;
        while (lo < hi) {
            const u32 mid = lo + ((hi - lo) >> 1) + 1u;
            if (tid == 0) cnt[0] = 0;
            __syncthreads();
            u32 c = 0;
            for (int p = tid; p < np; p += NT) c += order_key(sc[p]) >= mid;
            if (c) atomicAdd(&cnt[0], c);
            __syncthreads();
            const u32 tot = cnt[0];
            __syncthreads();
            if (tot >= (u32)keep) lo = mid;
            else hi = mid - 1u;
        }
        t = lo;
        if (tid == 0) cnt[1] = 0;
        __syncthreads();
        u32 g = 0;
        for (int p = tid; p < np; p += NT) g += order_key(sc[p]) > t;
        atomicAdd(&cnt[1], g);
        __syncthreads();
        need = keep - (int)cnt[1];
    }
    // a contiguous run of groups a thread: its picks, prefix-summed over the block
    const int per = (np + NT - 1) / NT, a = tid * per, b = min(np, a + per);
    int gt = 0, eq = 0;
    for (int p = a; p < b; p++) {
        if (all) {
            gt++;
            continue;
        }
        const u32 k = order_key(sc[p]);
        gt += k > t;
        eq += k == t;
    }
    int eq_before = 0;
    if (!all) {
        pre[tid] = eq;
        __syncthreads();
        for (int o = 1; o < NT; o <<= 1) {
            const int v = tid >= o ? pre[tid - o] : 0;
            __syncthreads();
            pre[tid] += v;
            __syncthreads();
        }
        eq_before = pre[tid] - eq;
        __syncthreads();
    }
    const int mine = gt + max(0, min(eq, need - eq_before));
    pre[tid] = mine;
    __syncthreads();
    for (int o = 1; o < NT; o <<= 1) {
        const int v = tid >= o ? pre[tid - o] : 0;
        __syncthreads();
        pre[tid] += v;
        __syncthreads();
    }
    int at = (pre[tid] - mine) * kp, seen = eq_before;
    for (int p = a; p < b; p++) {
        bool take = all;
        if (!all) {
            const u32 k = order_key(sc[p]);
            if (k > t) take = true;
            else if (k == t) take = seen++ < need;
        }
        if (take) {
            for (int j = 0; j < kp; j++) sel[at + j] = p * kp + j;
            at += kp;
        }
    }
    const int chosen = pre[NT - 1], tail = np * kp;
    __syncthreads();
    for (int q = tail + tid; q < npos; q += NT) sel[chosen * kp + q - tail] = q;
    if (tid == 0) nsel[r] = chosen * kp + (npos - tail);
}

// A warp a (row, place): the cache's row at the place's position, f16; zeros
// past the row's own count.
extern "C" __global__ void hr_gather(const float* __restrict__ lat, const int* __restrict__ sel, const int* __restrict__ nsel, int width,
                                     int m, int W, int w, u16* __restrict__ out)
{
    const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= m * W) return;
    const int r = i / W, j = i % W;
    u16* o = out + (size_t)i * w;
    if (j < nsel[r]) {
        const float* x = lat + (size_t)sel[(size_t)r * width + j] * w;
        for (int e = threadIdx.x & 31; e < w; e += 32) o[e] = f2h(x[e]);
    } else {
        for (int e = threadIdx.x & 31; e < w; e += 32) o[e] = 0;
    }
}

// A block a (row, head): its scores' exponentials under their largest (the
// head's sink among them), f16, and one over their sum.
extern "C" __global__ void hr_soft(const float* __restrict__ s, const int* __restrict__ nsel, const float* __restrict__ sink, int nh, int W,
                                   u16* __restrict__ p, float* __restrict__ inv)
{
    __shared__ float red[32];
    const int q = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const int ns = nsel[q / nh];
    s += (size_t)q * W;
    p += (size_t)q * W;
    const float sk = sink[q % nh];
    float mx = sk;
    for (int j = tid; j < ns; j += blockDim.x) mx = fmaxf(mx, s[j]);
    for (int k = 16; k > 0; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, k));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (int k = 1; k < NW; k++) mx = fmaxf(mx, red[k]);
    __syncthreads();
    float z = 0.0f;
    for (int j = tid; j < W; j += blockDim.x) {
        float e = 0.0f;
        if (j < ns) {
            e = expf(s[j] - mx);
            z += e;
        }
        p[j] = f2h(e);
    }
    for (int k = 16; k > 0; k >>= 1) z += __shfl_xor_sync(FULL, z, k);
    if (lane == 0) red[warp] = z;
    __syncthreads();
    if (tid == 0) {
        z = expf(sk - mx);
        for (int k = 0; k < NW; k++) z += red[k];
        inv[q] = 1.0f / z;
    }
}

// The heads' values v [m][nh][vd] over their sums, times the output gate's
// sigmoid: f16 rows.
extern "C" __global__ void hr_out(const float* __restrict__ v, const float* __restrict__ inv, const float* __restrict__ gate, int m, int ow,
                                  int vd, u16* __restrict__ out)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)m * ow) out[i] = f2h(v[i] * inv[i / vd] * sigm(gate[i]));
}

// The same as the two planes a tensor-core launch reads.
extern "C" __global__ void hr_out2(const float* __restrict__ v, const float* __restrict__ inv, const float* __restrict__ gate, int m, int ow,
                                   int vd, u16* __restrict__ p0, u16* __restrict__ p1, int pstride)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)m * ow) return;
    const float y = v[i] * inv[i / vd] * sigm(gate[i]);
    const size_t o = (i / ow) * pstride + i % ow;
    const u16 a = f2bf(y);
    p0[o] = a;
    p1[o] = f2bf(y - bf2f(a));
}

// f16 rows times the output gate's sigmoid, in place.
extern "C" __global__ void hr_gate(u16* __restrict__ x, const float* __restrict__ gate, u64 n)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = f2h(h2f(x[i]) * sigm(gate[i]));
}
