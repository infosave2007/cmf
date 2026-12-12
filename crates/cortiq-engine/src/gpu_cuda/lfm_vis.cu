// The LFM3-VL tower's own kernels (`lfm_vis.rs`); the norms, the SiLU gate and
// the projector's rows are `h3.cu`'s `ls_*` and `vit.cu`'s, the products
// cuBLAS's.

// y[r][c] = C[r][c] . sum_t taps[t][c] . (B * X)[neighbour t][c] over rows
// [B | C | X] (3d) in merge-block order, zero padding, frames back to back;
// taps [k k][d]. A thread per (row, channel).
extern "C" __global__ void lv_conv(const float* __restrict__ bcx, const float* __restrict__ taps, float* __restrict__ y, int n, int d,
                                   int gh, int gw, int m, int k)
{
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)n * d) return;
    const int row = (int)(i / d), c = (int)(i % d);
    const int l = gh * gw, mm = m * m, bw = gw / m;
    const int r = row % l, f0 = row - r;
    const int blk = r / mm, sub = r % mm;
    const int py = blk / bw * m + sub / m, px = blk % bw * m + sub % m;
    const int hk = k / 2;
    float acc = 0.0f;
    for (int ky = 0; ky < k; ky++) {
        const int sy = py + ky - hk;
        if (sy < 0 || sy >= gh) continue;
        for (int kx = 0; kx < k; kx++) {
            const int sx = px + kx - hk;
            if (sx < 0 || sx >= gw) continue;
            const int src = f0 + (sy / m * bw + sx / m) * mm + (sy % m) * m + sx % m;
            const float* s = bcx + (size_t)src * 3 * d + c;
            acc = fmaf(taps[(size_t)(ky * k + kx) * d + c], s[0] * s[2 * d], acc);
        }
    }
    y[i] = bcx[(size_t)row * 3 * d + d + c] * acc;
}

// Per (head, row) of x [n][heads hd], in place: the RMS norm, then the
// rotation of lane j with j + hd/2 by the row's angles in its frame (cs, sn
// [l][hd/2]). One warp a head.
extern "C" __global__ void lv_qk(float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ cs,
                                 const float* __restrict__ sn, int heads, int hd, int l, float eps)
{
    const int head = blockIdx.x, row = blockIdx.y, t = threadIdx.x, hf = hd / 2;
    float* v = x + ((size_t)row * heads + head) * hd;
    float ss = 0.0f;
    for (int d = t; d < hd; d += 32) ss += v[d] * v[d];
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float inv = rsqrtf(ss / (float)hd + eps);
    __syncthreads();
    const size_t at = (size_t)(row % l) * hf;
    for (int i = t; i < hf; i += 32) {
        const float a = v[i] * inv * w[i], b = v[hf + i] * inv * w[hf + i];
        const float c = cs[at + i], s = sn[at + i];
        v[i] = a * c - b * s;
        v[hf + i] = b * c + a * s;
    }
}

// Bidirectional GQA over each frame's l rows, heads 64 wide: a block takes 32
// queries of one head (blockIdx.x, .y) of one frame (.z) through an online
// softmax in steps of 16 keys, so a step's K and V are read once for the 32.
// Thread (row, part) scores its row against keys 4 part .. +3 and carries
// dims 16 part .. +15 of the row's output. q [n][nh 64], k, v [n][nkv 64],
// o [n][nh 64].
__device__ __forceinline__ float dot4(const float4 a, const float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ __forceinline__ float4 axpy4(const float w, const float4 v, const float4 a)
{
    return make_float4(fmaf(w, v.x, a.x), fmaf(w, v.y, a.y), fmaf(w, v.z, a.z), fmaf(w, v.w, a.w));
}
__device__ __forceinline__ float4 mul4(const float w, const float4 v) { return make_float4(w * v.x, w * v.y, w * v.z, w * v.w); }

extern "C" __global__ void lv_attn(const float4* __restrict__ q, const float4* __restrict__ k, const float4* __restrict__ v,
                                   float4* __restrict__ o, int l, int nh, int nkv, float scale)
{
    __shared__ float4 qt[512];
    __shared__ float4 kt[256];
    __shared__ float4 pt[128];
    __shared__ float mx[128];
    const int t = threadIdx.x, h = blockIdx.y, g = h / (nh / nkv), f0 = blockIdx.z * l;
    const int row = t / 4, part = t % 4, qi = blockIdx.x * 32 + row, rb = row * 4, d0 = part * 4;
    const size_t qb = ((size_t)(f0 + qi) * nh + h) * 16 + d0;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int e = 0; e < 4; e++) qt[row * 16 + d0 + e] = qi < l ? mul4(scale, q[qb + e]) : zero;
    const float neg = -3.0e38f;
    float m = neg, sum = 0.0f;
    float4 a[4] = {zero, zero, zero, zero};
    for (int j0 = 0; j0 < l; j0 += 16) {
        // the thread's two lanes of the step: key j0 + t/8, float4s 2(t%8)
        const int kr = j0 + t / 8;
        const size_t kb = ((size_t)(f0 + kr) * nkv + g) * 16 + (t % 8) * 2;
        const bool in = kr < l;
        kt[t * 2] = in ? k[kb] : zero;
        kt[t * 2 + 1] = in ? k[kb + 1] : zero;
        __syncthreads();
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int d = 0; d < 16; d++) {
            const float4 x = qt[row * 16 + d];
            for (int c = 0; c < 4; c++) s[c] += dot4(x, kt[part * 64 + c * 16 + d]);
        }
        for (int c = 0; c < 4; c++)
            if (j0 + d0 + c >= l) s[c] = neg;
        mx[t] = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
        __syncthreads();
        const float mn = fmaxf(m, fmaxf(fmaxf(mx[rb], mx[rb + 1]), fmaxf(mx[rb + 2], mx[rb + 3])));
        for (int c = 0; c < 4; c++) s[c] = j0 + d0 + c < l ? expf(s[c] - mn) : 0.0f;
        pt[t] = make_float4(s[0], s[1], s[2], s[3]);
        // the same step of V over K's tile
        kt[t * 2] = in ? v[kb] : zero;
        kt[t * 2 + 1] = in ? v[kb + 1] : zero;
        __syncthreads();
        const float corr = m > -1.0e38f ? expf(m - mn) : 0.0f;
        sum *= corr;
        for (int e = 0; e < 4; e++) a[e] = mul4(corr, a[e]);
        for (int c = 0; c < 4; c++) {
            const float4 w = pt[rb + c];
            const float4* y = kt + c * 64 + d0;
            sum += w.x + w.y + w.z + w.w;
            for (int e = 0; e < 4; e++)
                a[e] = axpy4(w.x, y[e], axpy4(w.y, y[16 + e], axpy4(w.z, y[32 + e], axpy4(w.w, y[48 + e], a[e]))));
        }
        m = mn;
        __syncthreads();
    }
    if (qi < l)
        for (int e = 0; e < 4; e++) o[qb + e] = mul4(1.0f / sum, a[e]);
}
