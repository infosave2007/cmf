// Kernels of the SeedVR2 chain (`gpu_cuda/seedvr2.rs`): the transformer's
// norms and modulations into f16, the window gather with q/k head norm and
// the 3-D rotation, the windowed flash attention, the output gather, the
// gated residuals and the MLP nonlinearities; then the VAE's layout changes,
// the convolution im2col shifts, GroupNorm, the softmax and the pixel shuffle.
// The weight products themselves are cuBLAS GEMMs (f16 tensor cores for the
// DiT, f32 for the VAE).
//
// Layouts:
//   x, t      f32 [rows][dim]        the residual streams
//   xn        f16 [rows][dim]        a GEMM operand (norm + modulation)
//   qkv       f32 [rows][3*dim]      q | k | v per row
//   qkv_w     f32 [cat][3*dim]       window-major, head-normed and rotated
//   att       f32 [cat][dim]         attention output, window-major
//   y         f32 [rows][dim|ff]     a GEMM result
//   mods      f32 [..]               per block: [scale, shift, gate][dim]
//   act       f32 NHWC [h][w][c]     the VAE's activation
//   tile      f32 [rows][ic]         one convolution tap's patch rows
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ u16 f2h_sat(float f) {
    return f2h(fminf(fmaxf(f, -65504.0f), 65504.0f));
}

// One row of x: the RMS norm, the optional learned weight (flags 1) and the
// AdaSingle modulation `* scale + shift` from mods at sco/sho (flags 2), as f16.
// A block a row.
extern "C" __global__ void sv_norm(const float* __restrict__ x, const float* __restrict__ w,
                                  const float* __restrict__ mods, u16* __restrict__ out,
                                  int dim, int flags, int sco, int sho, float eps)
{
    __shared__ float red[32];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const size_t r = blockIdx.x;
    const float* xr = x + r * dim;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += T) { const float v = xr[i]; ss += v * v; }
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < NW; k++) tot += red[k];
    const float inv = rsqrtf(tot / (float)dim + eps);
    const int hw = flags & 1, hm = flags & 2;
    u16* o = out + r * dim;
    for (int i = tid; i < dim; i += T) {
        float v = xr[i] * inv;
        if (hw) v *= w[i];
        if (hm) v = v * mods[sco + i] + mods[sho + i];
        o[i] = f2h_sat(v);
    }
}

// y[i] += b[i % cols] for the first bcols columns.
extern "C" __global__ void sv_bias_f32(float* __restrict__ y, const float* __restrict__ b,
                                      long long n, int cols, int bcols)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % cols);
    if (c < bcols) y[i] += b[c];
}

// One stream's qkv rows in the window order: per-head RMS norm of q and k with
// the shared 128-wide weights nq/nk (eps 1e-5), the rotation of the first
// 2*pairs dimensions at the source row's table row, v copied. Grid (rows, heads),
// a block of 128 threads a head.
extern "C" __global__ void sv_qkg(const float* __restrict__ src, const u32* __restrict__ mdst,
                                  const u32* __restrict__ msrc, const float* __restrict__ cos,
                                  const float* __restrict__ sin, const float* __restrict__ nq,
                                  const float* __restrict__ nk, float* __restrict__ dst,
                                  int dim, int pairs, int rope)
{
    __shared__ float red[8];
    const int d = threadIdx.x;
    const int lane = d & 31, warp = d >> 5;
    const int h = blockIdx.y;
    const int r = blockIdx.x;
    const int drow = (int)mdst[r], srow = (int)msrc[r];
    const size_t row = (size_t)(3 * dim);
    const size_t sb = (size_t)srow * row + (size_t)h * 128;
    float q = src[sb + d], k = src[sb + dim + d], v = src[sb + 2 * dim + d];
    float sq = q * q, sk = k * k;
    for (int t = 16; t > 0; t >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, t);
        sk += __shfl_xor_sync(0xffffffffu, sk, t);
    }
    if (lane == 0) { red[warp] = sq; red[warp + 4] = sk; }
    __syncthreads();
    const float tq = red[0] + red[1] + red[2] + red[3];
    const float tk = red[4] + red[5] + red[6] + red[7];
    q = q * rsqrtf(tq / 128.0f + 1e-5f) * nq[d];
    k = k * rsqrtf(tk / 128.0f + 1e-5f) * nk[d];
    const float qp = __shfl_xor_sync(0xffffffffu, q, 1);
    const float kp = __shfl_xor_sync(0xffffffffu, k, 1);
    const int j = d >> 1;
    if (rope && j < pairs) {
        const float c = cos[(size_t)srow * pairs + j];
        const float s = sin[(size_t)srow * pairs + j];
        if ((d & 1) == 0) {
            q = q * c - qp * s;
            k = k * c - kp * s;
        } else {
            q = qp * s + q * c;
            k = kp * s + k * c;
        }
    }
    const size_t db = (size_t)drow * row + (size_t)h * 128;
    dst[db + d] = q;
    dst[db + dim + d] = k;
    dst[db + 2 * dim + d] = v;
}

// The windowed flash attention: a warp a query row (a lane four head
// dimensions), 8 rows a block; f32 online softmax, scale 1/sqrt(128).
// Grid (tiles, heads, windows).
extern "C" __global__ void sv_flash(const float* __restrict__ qkv, const u32* __restrict__ cu,
                                   float* __restrict__ att, int dim, float scale, int nwin)
{
    const int win = blockIdx.z;
    if (win >= nwin) return;
    const int h = blockIdx.y, tx = blockIdx.x;
    const int r = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s0 = (int)cu[win], s1 = (int)cu[win + 1], len = s1 - s0;
    const int q0 = tx * 8 + r;
    const int ld = 3 * dim;
    const size_t hb = (size_t)h * 128 + (size_t)lane * 4;
    float q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool valid = q0 < len;
    if (valid) {
        const float* p = qkv + (size_t)(s0 + q0) * ld + hb;
        q[0] = p[0]; q[1] = p[1]; q[2] = p[2]; q[3] = p[3];
    }
    float m = -1.0e30f, ls = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j < len; j++) {
        const float* kp = qkv + (size_t)(s0 + j) * ld + hb + dim;
        float dot = q[0] * kp[0] + q[1] * kp[1] + q[2] * kp[2] + q[3] * kp[3];
        for (int t = 16; t > 0; t >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, t);
        const float sc = dot * scale;
        const float mn = fmaxf(m, sc);
        const float alpha = expf(m - mn), pv = expf(sc - mn);
        ls = ls * alpha + pv;
        m = mn;
        const float* vp = kp + dim;
        acc[0] = acc[0] * alpha + pv * vp[0];
        acc[1] = acc[1] * alpha + pv * vp[1];
        acc[2] = acc[2] * alpha + pv * vp[2];
        acc[3] = acc[3] * alpha + pv * vp[3];
    }
    if (valid) {
        const float inv = 1.0f / ls;
        float* o = att + (size_t)(s0 + q0) * dim + hb;
        o[0] = acc[0] * inv;
        o[1] = acc[1] * inv;
        o[2] = acc[2] * inv;
        o[3] = acc[3] * inv;
    }
}

// The attention output into the next GEMM's f16 panel: mode 0 takes the video
// rows through the per-pixel map, mode 1 averages the text rows over windows.
extern "C" __global__ void sv_gath(const float* __restrict__ att, const u32* __restrict__ map,
                                  const u32* __restrict__ cu, const u32* __restrict__ vl,
                                  u16* __restrict__ out, int rows, int real, int dim, int mode,
                                  int nwin, float invn)
{
    const long long total = (long long)rows * dim;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = (int)(idx / dim), c = (int)(idx % dim);
    float v = 0.0f;
    if (row < real) {
        if (mode == 0) {
            v = att[(size_t)map[row] * dim + c];
        } else {
            for (int w = 0; w < nwin; w++) {
                v += att[(size_t)((int)cu[w] + (int)vl[w] + row) * dim + c] * invn;
            }
        }
    }
    out[idx] = f2h_sat(v);
}

// The gated residual: mode 0 `x += gate * (y + b)`, mode 1 `x = 2 x`.
extern "C" __global__ void sv_gres(float* __restrict__ x, const float* __restrict__ y,
                                  const float* __restrict__ mods, const float* __restrict__ b,
                                  long long n, int dim, int hasg, int hasb, int goff, int mode)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (mode == 1) { x[i] = 2.0f * x[i]; return; }
    const int c = (int)(i % dim);
    float t = y[i];
    if (hasb) t += b[c];
    if (hasg) t *= mods[goff + c];
    x[i] += t;
}

// The MLP's nonlinearity into the f16 panel: mode 0 GELU(tanh), mode 1 SwiGLU
// `silu(g) * (h + b)`. `g` is the gate's GEMM result without a bias.
extern "C" __global__ void sv_act(const float* __restrict__ h, const float* __restrict__ g,
                                  const float* __restrict__ b, u16* __restrict__ out,
                                  long long n, int cols, int mode, int hasb)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % cols);
    float v = h[i];
    if (hasb) v += b[c];
    if (mode == 0) {
        v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    } else {
        const float z = g[i];
        v = v * (z / (1.0f + expf(-z)));
    }
    out[i] = f2h_sat(v);
}

// The VAE's layouts: planar [c][hw] and NHWC [hw][c].
extern "C" __global__ void sv_d2hwc(const float* __restrict__ x, float* __restrict__ y,
                                   long long n, int c, int hw)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int ch = (int)(i / hw), p = (int)(i % hw);
    y[(size_t)p * c + ch] = x[i];
}

extern "C" __global__ void sv_hwc2d(const float* __restrict__ x, float* __restrict__ y,
                                   long long n, int c, int hw)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int ch = (int)(i / hw), p = (int)(i % hw);
    y[i] = x[(size_t)p * c + ch];
}

// One tap of a convolution over output rows r0..r0+rows: the activation at
// `(y*stride + dy - pad1, x*stride + dx - pad1)` (zero outside the frame) into
// the f32 patch rows `tile[rows][ic]`.
extern "C" __global__ void sv_shift(const float* __restrict__ act, float* __restrict__ tile,
                                   int h, int w, int ic, int ow, int r0, int stride, int pad1,
                                   int dy, int dx, long long total)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = (int)(idx / ic), c = (int)(idx % ic);
    const int p = r0 + r;
    const int oy = p / ow, ox = p % ow;
    const int sy = oy * stride + dy - pad1, sx = ox * stride + dx - pad1;
    const bool ok = sy >= 0 && sy < h && sx >= 0 && sx < w;
    tile[idx] = ok ? act[((size_t)sy * w + sx) * ic + c] : 0.0f;
}

// out[i] += b[i % oc].
extern "C" __global__ void sv_bias_rows(float* __restrict__ out, const float* __restrict__ b,
                                        long long n, int oc)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] += b[i % oc];
}

// GroupNorm(32) statistics: one block a group, the mean and the inverse
// standard deviation of its `c/32 * hw` values (eps 1e-6, f64 accumulators).
extern "C" __global__ void sv_gn_stats(const float* __restrict__ act, float* __restrict__ stats,
                                      int c, int hw)
{
    __shared__ double red[64];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const int g = blockIdx.x, per = c / 32;
    const long long total = (long long)hw * per;
    double sum = 0.0, sq = 0.0;
    for (long long i = tid; i < total; i += T) {
        const int p = (int)(i / per), ch = (int)(i % per);
        const double v = (double)act[(size_t)p * c + g * per + ch];
        sum += v;
        sq += v * v;
    }
    for (int t = 16; t > 0; t >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, t);
        sq += __shfl_xor_sync(0xffffffffu, sq, t);
    }
    if (lane == 0) { red[warp] = sum; red[32 + warp] = sq; }
    __syncthreads();
    if (tid == 0) {
        double s = 0.0, q = 0.0;
        for (int k = 0; k < NW; k++) { s += red[k]; q += red[32 + k]; }
        const double n = (double)total;
        const double mean = s / n;
        const double var = fmax(q / n - mean * mean, 0.0);
        stats[g * 2] = (float)mean;
        stats[g * 2 + 1] = (float)(1.0 / sqrt(var + 1e-6));
    }
}

// The GroupNorm affine (and SiLU when silu) over the NHWC activation.
extern "C" __global__ void sv_gn_apply(float* __restrict__ act, const float* __restrict__ stats,
                                      const float* __restrict__ w, const float* __restrict__ b,
                                      long long n, int c, int silu)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int ch = (int)(i % c), g = ch / (c / 32);
    const float mean = stats[g * 2], inv = stats[g * 2 + 1];
    float y = (act[i] - mean) * inv * w[ch] + b[ch];
    if (silu) y = y / (1.0f + expf(-y));
    act[i] = y;
}

// Softmax of each row of n values with the scale applied first; a block a row.
extern "C" __global__ void sv_softmax(float* __restrict__ s, int n, float scale)
{
    __shared__ float red[32];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    float* row = s + (size_t)blockIdx.x * n;
    float mx = -3.0e38f;
    for (int i = tid; i < n; i += T) { const float v = row[i] * scale; row[i] = v; mx = fmaxf(mx, v); }
    for (int t = 16; t > 0; t >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, t));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (int k = 1; k < NW; k++) mx = fmaxf(mx, red[k]);
    __syncthreads();
    float z = 0.0f;
    for (int i = tid; i < n; i += T) { const float e = expf(row[i] - mx); row[i] = e; z += e; }
    for (int t = 16; t > 0; t >>= 1) z += __shfl_xor_sync(0xffffffffu, z, t);
    if (lane == 0) red[warp] = z;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < NW; k++) tot += red[k];
    const float inv = 1.0f / tot;
    for (int i = tid; i < n; i += T) row[i] *= inv;
}

// The 2x pixel shuffle of the upsampler: in [h][w][4c] -> out [2h][2w][c], the
// group `g = (oy&1)*2 + (ox&1)` of the four.
extern "C" __global__ void sv_pixshuf(const float* __restrict__ in, float* __restrict__ out,
                                     int w, int c, long long total)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int ch = (int)(idx % c);
    const long long pix = idx / c;
    const int ow2 = 2 * w;
    const int oy = (int)(pix / ow2), ox = (int)(pix % ow2);
    const int ry = oy >> 1, rx = ox >> 1;
    const int g = (oy & 1) * 2 + (ox & 1);
    out[idx] = in[((size_t)(ry * w + rx) * 4 * c) + g * c + ch];
}

// dst[i] += src[i].
extern "C" __global__ void sv_add(float* __restrict__ dst, const float* __restrict__ src, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] += src[i];
}
