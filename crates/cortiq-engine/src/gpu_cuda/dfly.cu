// DFly2.1, the block drafter of Hy4.1-flash, on CUDA (`gpu_cuda/hyb/dfly.rs`):
// what the tensor-core matvec and cuBLAS do not do. A block's rows read the
// target's own latent cache of one of its sparse layers at the positions that
// layer chose for the last accepted token, and the block's rows before them.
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
// v as the two planes a tensor-core launch reads
__device__ __forceinline__ void put2(u16* __restrict__ p0, u16* __restrict__ p1, size_t i, float v) {
    const u16 a = f2bf(v);
    p0[i] = a;
    p1[i] = f2bf(__fsub_rn(v, bf2f(a)));
}
__device__ __forceinline__ float warp_sum(float s) {
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
    return s;
}
__device__ __forceinline__ float block_sum(float s, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, NW = blockDim.x >> 5;
    s = warp_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    s = 0.0f;
    for (int w = 0; w < NW; w++) s += red[w];
    __syncthreads();
    return s;
}

// The fused row onto the block's first three embeddings: h[r] += g[r] * f.
extern "C" __global__ void fy_fuse(float* __restrict__ h, const float* __restrict__ f, const float* __restrict__ g, int hs)
{
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hs) h[(size_t)r * hs + i] += g[(size_t)r * hs + i] * f[i];
}

// h[r] += y[r].
extern "C" __global__ void fy_plus(float* __restrict__ h, const float* __restrict__ y, int hs)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hs) h[(size_t)blockIdx.y * hs + i] += y[(size_t)blockIdx.y * hs + i];
}

// h[r] += y[r], its RMS over a row times w.
extern "C" __global__ void fy_add(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ w, int hs, float eps)
{
    __shared__ float red[32];
    const size_t at = (size_t)blockIdx.x * hs;
    float s = 0.0f;
    for (int i = threadIdx.x; i < hs; i += blockDim.x) s = fmaf(y[at + i], y[at + i], s);
    const float inv = 1.0f / sqrtf(block_sum(s, red) / (float)hs + eps);
    for (int i = threadIdx.x; i < hs; i += blockDim.x) h[at + i] += y[at + i] * inv * w[i];
}

// The block's own cache rows, a block a row: the latent normed, the shared key
// rotated by the row's table (sin / cos pairs).
extern "C" __global__ void fy_own(const float* __restrict__ kva, const float* __restrict__ lw, int lora, int rope, float eps,
                                  const float* __restrict__ tab, float* __restrict__ own)
{
    __shared__ float red[32];
    const int r = blockIdx.x, w = lora + rope, half = rope >> 1, tid = threadIdx.x;
    const float* x = kva + (size_t)r * w;
    float s = 0.0f;
    for (int i = tid; i < lora; i += blockDim.x) s = fmaf(x[i], x[i], s);
    const float inv = 1.0f / sqrtf(block_sum(s, red) / (float)lora + eps);
    float* o = own + (size_t)r * w;
    for (int i = tid; i < lora; i += blockDim.x) o[i] = x[i] * inv * lw[i];
    const float* t = tab + (size_t)r * rope;
    for (int i = tid; i < half; i += blockDim.x) {
        const float a = x[lora + i], b = x[lora + half + i], sn = t[2 * i], c = t[2 * i + 1];
        o[lora + i] = a * c - b * sn;
        o[lora + half + i] = b * c + a * sn;
    }
}

// The query of (head h, row r) in the cache's own coordinates: the part
// without rotation through the head's key projection of the latent, the rest
// rotated; times the softmax's scale, f16. wk [nh][nope + vd][lora] f16.
extern "C" __global__ void fy_query(const float* __restrict__ q, const u16* __restrict__ wk, const float* __restrict__ tab, int nh,
                                    int rope, int nope, int vd, int lora, float scale, u16* __restrict__ out)
{
    const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, half = rope >> 1;
    const size_t at = (size_t)r * nh + h;
    const float* x = q + at * (rope + nope);
    u16* o = out + at * (lora + rope);
    const u16* w = wk + (size_t)h * (nope + vd) * lora;
    for (int l = tid; l < lora; l += blockDim.x) {
        float a = 0.0f;
        for (int d = 0; d < nope; d++) a = fmaf(x[rope + d], h2f(w[(size_t)d * lora + l]), a);
        o[l] = f2h(a * scale);
    }
    const float* t = tab + (size_t)r * rope;
    for (int i = tid; i < half; i += blockDim.x) {
        const float a = x[i], b = x[half + i], sn = t[2 * i], c = t[2 * i + 1];
        o[lora + i] = f2h((a * c - b * sn) * scale);
        o[lora + half + i] = f2h((b * c + a * sn) * scale);
    }
}

// The cache's rows at the chosen positions (sel 0: the first ns), f16.
extern "C" __global__ void fy_gather(const float* __restrict__ lat, const int* __restrict__ sel, int ns, int w, u16* __restrict__ out)
{
    const int j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (j >= ns) return;
    const float* x = lat + (size_t)(sel ? sel[j] : j) * w;
    for (int i = threadIdx.x & 31; i < w; i += 32) out[(size_t)j * w + i] = f2h(x[i]);
}

// A block a query (row r = q / nh): s [nq][ns] are its scores over the chosen
// positions, those over the block's rows up to its own are made here; the
// softmax with the head's sink; the chances over the positions in f16 (p), the
// mixture of the block's own latents (o [nq][lora]), onto which the GEMM adds.
extern "C" __global__ void fy_soft(const float* __restrict__ s, int ns, const u16* __restrict__ qs, const float* __restrict__ own,
                                   const float* __restrict__ sink, int nh, int lora, int rope, u16* __restrict__ p,
                                   float* __restrict__ o)
{
    __shared__ float red[32];
    __shared__ float mine[16];
    const int q = blockIdx.x, h = q % nh, r = q / nh, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int NW = blockDim.x >> 5, w = lora + rope;
    const u16* x = qs + (size_t)q * w;
    s += (size_t)q * ns;
    p += (size_t)q * ns;
    o += (size_t)q * lora;
    float mx = sink[h];
    for (int j = warp; j <= r; j += NW) {
        float a = 0.0f;
        for (int i = lane; i < w; i += 32) a = fmaf(h2f(x[i]), own[(size_t)j * w + i], a);
        a = warp_sum(a);
        if (lane == 0) mine[j] = a;
        mx = fmaxf(mx, a);
    }
    for (int j = tid; j < ns; j += blockDim.x) mx = fmaxf(mx, s[j]);
    for (int k = 16; k > 0; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, k));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (int k = 1; k < NW; k++) mx = fmaxf(mx, red[k]);
    __syncthreads();
    float z = 0.0f;
    for (int j = tid; j < ns; j += blockDim.x) z += expf(s[j] - mx);
    if (tid <= r) z += expf(mine[tid] - mx);
    if (tid == 0) z += expf(sink[h] - mx);
    const float iz = 1.0f / block_sum(z, red);
    for (int j = tid; j < ns; j += blockDim.x) p[j] = f2h(expf(s[j] - mx) * iz);
    for (int l = tid; l < lora; l += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j <= r; j++) a = fmaf(expf(mine[j] - mx) * iz, own[(size_t)j * w + l], a);
        o[l] = a;
    }
}

// A warp an output (row, head, channel): the head's value projection over its
// mixture, times the output gate's sigmoid, as planes.
extern "C" __global__ void fy_out(const float* __restrict__ o, const u16* __restrict__ wk, const float* __restrict__ gate, int rows,
                                  int nh, int nope, int vd, int lora, u16* __restrict__ p0, u16* __restrict__ p1, int pstride)
{
    const int lane = threadIdx.x & 31, e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int ow = nh * vd, r = e / ow, c = e % ow, h = c / vd, d = c % vd;
    if (r >= rows) return;
    const u16* w = wk + ((size_t)h * (nope + vd) + nope + d) * lora;
    const float* x = o + ((size_t)r * nh + h) * lora;
    float a = 0.0f;
    for (int l = lane; l < lora; l += 32) a = fmaf(h2f(w[l]), x[l], a);
    a = warp_sum(a);
    if (lane == 0) put2(p0, p1, (size_t)r * pstride + c, a / (1.0f + expf(-gate[(size_t)r * ow + c])));
}

// A row's RMS norm times w as planes.
extern "C" __global__ void fy_norm(const float* __restrict__ x, const float* __restrict__ w, int n, float eps, u16* __restrict__ p0,
                                   u16* __restrict__ p1)
{
    __shared__ float red[32];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s = fmaf(x[i], x[i], s);
    const float inv = 1.0f / sqrtf(block_sum(s, red) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) put2(p0, p1, i, x[i] * inv * w[i]);
}

// The correction's low rows times the place's scale as planes, and what the
// confidence head says of the place: its weights over [hidden | low].
extern "C" __global__ void fy_low(const float* __restrict__ low, float scale, int rank, const float* __restrict__ h, int hs,
                                  const float* __restrict__ cw, float cb, u16* __restrict__ p0, u16* __restrict__ p1,
                                  float* __restrict__ conf)
{
    __shared__ float red[32];
    float s = 0.0f;
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        const float v = low[i] * scale;
        put2(p0, p1, i, v);
        s = fmaf(v, cw[hs + i], s);
    }
    for (int i = threadIdx.x; i < hs; i += blockDim.x) s = fmaf(h[i], cw[i], s);
    s = block_sum(s, red);
    if (threadIdx.x == 0) *conf = 1.0f / (1.0f + expf(-(s + cb)));
}
