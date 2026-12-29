
// ── The DFlash 2 block drafter of a Qwen4 stack (`gpu_cuda/qwen4/dflash.rs`) ────────────────────────────────────────
// What the stack's own matvecs do not do: the taps of the target's layers, the norms, the row convolution, the context
// rings with the attention over them, the MLP's gate and the selector's walk. f32, the arithmetic of the host block
// (`dflash::Drafter::block`). Appended to `qwen4.cu`.

// Rows x [n][h] of a tapped layer into slot `slot` of the joined context rows taps [n][tw] (f16).
extern "C" __global__ void q4_df_tap(const float* __restrict__ x, u16* __restrict__ taps, int n, int h, int tw, int slot)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * h) return;
    const int r = (int)(i / h), j = (int)(i - (u64)r * h);
    taps[(u64)r * tw + (u64)slot * h + j] = f2h_sat(x[i]);
}

// Scatter `k_local` contiguous f16 channels from `src [m][k_local * h]` into `dst [m][tw]` according to `slots [k_local]`.
extern "C" __global__ void q4_df_tap_scatter(const u16* __restrict__ src, u16* __restrict__ dst,
                                             const int* __restrict__ slots, int m, int h, int k_local, int tw)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 row_w = (u64)k_local * h;
    if (i >= (u64)m * row_w) return;
    const int r = (int)(i / row_w);
    const int rem = (int)(i - (u64)r * row_w);
    const int ls = rem / h;
    const int j = rem - ls * h;
    dst[(u64)r * tw + (u64)slots[ls] * h + j] = src[i];
}

// y [n][h] = x / rms(x) * w, a block a row; the f16 copy into yh unless it is null.
extern "C" __global__ void q4_df_norm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                      u16* __restrict__ yh, int h, float eps)
{ PDL_PRO();
    __shared__ float red[32];
    const int NW = blockDim.x >> 5, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* p = x + (u64)blockIdx.x * h;
    float s = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) s = fmaf(p[i], p[i], s);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < NW; k++) tot += red[k];
    const float sc = 1.0f / sqrtf(tot / (float)h + eps);
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float v = p[i] * sc * w[i];
        y[(u64)blockIdx.x * h + i] = v;
        if (yh) yh[(u64)blockIdx.x * h + i] = f2h_sat(v);
    }
}

// `q4_df_norm` of rows of at most 4 x 1024 values, a multiple of four: one float4 a thread.
__device__ __forceinline__ void df_norm4_body(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                              u16* __restrict__ yh, int h, float eps, int from)
{ PDL_PRO();
    __shared__ float red[32];
    const int NW = blockDim.x >> 5, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, i = threadIdx.x, h4 = h >> 2;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f), wv = v;
    if (i < h4) {
        v = ((const float4*)(x + (u64)from * h))[i];
        wv = ((const float4*)w)[i];
    }
    float s = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (i >= h4) return;
    float tot = 0.0f;
    for (int k = 0; k < NW; k++) tot += red[k];
    const float sc = 1.0f / sqrtf(tot / (float)h + eps);
    v.x *= sc * wv.x; v.y *= sc * wv.y; v.z *= sc * wv.z; v.w *= sc * wv.w;
    ((float4*)(y + (u64)blockIdx.x * h))[i] = v;
    if (yh) {
        u16* o = yh + (u64)blockIdx.x * h + (u64)i * 4;
        o[0] = f2h_sat(v.x); o[1] = f2h_sat(v.y); o[2] = f2h_sat(v.z); o[3] = f2h_sat(v.w);
    }
}

extern "C" __global__ void q4_df_norm4(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                       u16* __restrict__ yh, int h, float eps)
{
    df_norm4_body(x, w, y, yh, h, eps, blockIdx.x);
}

// y[r][i] (+)= sum over o < min(kn, r + 1) of (base[stage][o][i] + d[r][stage][o][i / gs]) * x[r - o][i]; `add`: onto
// what y holds (the residual stream), else in place of it.
extern "C" __global__ void q4_df_conv(const float* __restrict__ x, const float* __restrict__ d,
                                      const float* __restrict__ base, float* __restrict__ y, int hs, int kn, int gs,
                                      int stage, int rows, int add)
{ PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= hs || r >= rows) return;
    const int groups = hs / gs, g = i / gs, pr = 2 * kn * groups, omax = min(kn, r + 1);
    float acc = 0.0f;
    for (int o = 0; o < omax; o++) {
        const int so = stage * kn + o;
        acc = fmaf(base[(u64)so * hs + i] + d[(u64)r * pr + so * groups + g], x[(u64)(r - o) * hs + i], acc);
    }
    const u64 at = (u64)r * hs + i;
    y[at] = add ? y[at] + acc : acc;
}

// Vectorized float4 `q4_df_conv` (`hs % 4 == 0`, `gs % 4 == 0`, `kn <= 8`): prefetches base filter before PDL_PRO().
// `first`: the first of the rows that row r's window may reach.
__device__ __forceinline__ void df_conv4_body(const float* __restrict__ x, const float* __restrict__ d,
                                              const float* __restrict__ base, float* __restrict__ y,
                                              int hs, int kn, int gs, int stage, int rows, int add, float clip, int first)
{
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    const int hs4 = hs >> 2;
    if (i4 >= hs4 || r >= rows) return;
    const int omax = min(kn, r - first + 1);
    float4 bv[8];
    for (int o = 0; o < omax; o++) {
        bv[o] = ((const float4*)(base + (u64)(stage * kn + o) * hs))[i4];
    }
    const float4 y0 = add ? ((const float4*)(y + (u64)r * hs))[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    PDL_PRO();
    const int groups = hs / gs, g = (i4 << 2) / gs, pr = 2 * kn * groups;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int o = 0; o < omax; o++) {
        const int so = stage * kn + o;
        const float dv = d[(u64)r * pr + so * groups + g];
        const float4 xv = ((const float4*)(x + (u64)(r - o) * hs))[i4];
        acc.x = fmaf(bv[o].x + dv, xv.x, acc.x);
        acc.y = fmaf(bv[o].y + dv, xv.y, acc.y);
        acc.z = fmaf(bv[o].z + dv, xv.z, acc.z);
        acc.w = fmaf(bv[o].w + dv, xv.w, acc.w);
    }
    if (add) {
        acc.x += y0.x; acc.y += y0.y; acc.z += y0.z; acc.w += y0.w;
    }
    if (clip > 0.0f) {
        acc.x = fminf(fmaxf(acc.x, -clip), clip); acc.y = fminf(fmaxf(acc.y, -clip), clip);
        acc.z = fminf(fmaxf(acc.z, -clip), clip); acc.w = fminf(fmaxf(acc.w, -clip), clip);
    }
    ((float4*)(y + (u64)r * hs))[i4] = acc;
}

extern "C" __global__ void __launch_bounds__(64) q4_df_conv4(const float* __restrict__ x, const float* __restrict__ d,
                                                             const float* __restrict__ base, float* __restrict__ y,
                                                             int hs, int kn, int gs, int stage, int rows, int add, float clip)
{
    df_conv4_body(x, d, base, y, hs, kn, gs, stage, rows, add, clip, 0);
}

// v[0..hd) in shared memory: the RMS norm with weight w, then the NeoX rotation of position `pos` of the first `rotary`
// values (0: none).
__device__ __forceinline__ float df_rot(const float* p, const float* w, const float* inv, float* buf, float* red, int hd,
                                        int pos, int rotary, float eps)
{
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, NW = blockDim.x >> 5;
    const float v = t < hd ? p[t] : 0.0f;
    float s = v * v;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < NW; k++) tot += red[k];
    const float sc = 1.0f / sqrtf(tot / (float)hd + eps);
    if (t < hd) buf[t] = v * sc * w[t];
    __syncthreads();
    if (t >= hd) return 0.0f;
    if (t >= rotary) return buf[t];
    const int half = rotary >> 1, i = t < half ? t : t - half;
    const float a = (float)pos * inv[i], c = cosf(a), sn = sinf(a);
    return t < half ? buf[t] * c - buf[t + half] * sn : buf[t] * c + buf[t - half] * sn;
}

// The block's queries or keys [rows][heads][hd] in place, a block a (head, row), hd threads (hd <= 256).
__device__ __forceinline__ void df_qk_body(float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ inv,
                                           int heads, int hd, int pos0, int rotary, float eps)
{ PDL_PRO();
    __shared__ float red[8];
    __shared__ float buf[256];
    float* p = x + ((u64)blockIdx.y * heads + blockIdx.x) * hd;
    const float v = df_rot(p, w, inv, buf, red, hd, pos0 + (int)blockIdx.y, rotary, eps);
    if ((int)threadIdx.x < hd) p[threadIdx.x] = v;
}

extern "C" __global__ void q4_df_qk(float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ inv,
                                    int heads, int hd, int pos0, int rotary, float eps)
{
    df_qk_body(x, w, inv, heads, hd, pos0, rotary, eps);
}

extern "C" __global__ void q4_df_qk_g(float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ inv,
                                      int heads, int hd, const int* __restrict__ meta, int rotary, float eps)
{
    df_qk_body(x, w, inv, heads, hd, meta[0], rotary, eps);
}

// Context rows of one layer into its rings: keys k [n][kv][hd] normed and rotated, values v as they are, position
// pos0 + row at place (position % cap) of ck / cv [kv][cap][hd], f32 or f16. A block a (key head, row), hd threads.
__device__ __forceinline__ void df_put(float* p, float v) { *p = v; }
__device__ __forceinline__ void df_put(u16* p, float v) { *p = f2h_sat(v); }
template <typename R>
__device__ __forceinline__ void df_ctx_body(const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ w,
                                            const float* __restrict__ inv, R* __restrict__ ck, R* __restrict__ cv, int kv,
                                            int hd, int cap, int pos0, int rotary, float eps)
{ PDL_PRO();
    __shared__ float red[8];
    __shared__ float buf[256];
    const int g = blockIdx.x, r = blockIdx.y, pos = pos0 + r;
    const u64 src = ((u64)r * kv + g) * hd, dst = ((u64)g * cap + pos % cap) * hd;
    const float q = df_rot(k + src, w, inv, buf, red, hd, pos, rotary, eps);
    if ((int)threadIdx.x >= hd) return;
    df_put(ck + dst + threadIdx.x, q);
    df_put(cv + dst + threadIdx.x, v[src + threadIdx.x]);
}

extern "C" __global__ void q4_df_ctx(const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ w,
                                     const float* __restrict__ inv, float* __restrict__ ck, float* __restrict__ cv, int kv,
                                     int hd, int cap, int pos0, int rotary, float eps)
{
    df_ctx_body(k, v, w, inv, ck, cv, kv, hd, cap, pos0, rotary, eps);
}

extern "C" __global__ void q4_df_ctx_g(const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ w,
                                       const float* __restrict__ inv, float* __restrict__ ck, float* __restrict__ cv, int kv,
                                       int hd, int cap, const int* __restrict__ meta, int rotary, float eps)
{
    df_ctx_body(k, v, w, inv, ck, cv, kv, hd, cap, meta[0], rotary, eps);
}

// y [rows][nh][hd]: the query of (head, row) over the context positions lo .. anchor - 1 of the layer's rings and over
// the block's own rows kb / vb [rows][kv][hd]: all of them, or with `causal` those up to its own. Row r sees the
// positions from anchor + r + 1 - window on (window 0: every one). 128 threads a block, the scores in dynamic shared
// memory (anchor - lo + rows floats).
extern "C" __global__ void q4_df_attn(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                                      const float* __restrict__ ck, const float* __restrict__ cv, float* __restrict__ y,
                                      int rows, int nh, int kv, int hd, int lo, int anchor, int cap, int window, int causal,
                                      float scale)
{ PDL_PRO();
    extern __shared__ float sm[];
    __shared__ float qs[256];
    __shared__ float red[8];
    const float INF = __int_as_float(0x7f800000);
    const int h = blockIdx.x, r = blockIdx.y, g = h / (nh / kv), n = anchor - lo;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    for (int i = tid; i < hd; i += blockDim.x) qs[i] = q[((u64)r * nh + h) * hd + i];
    __syncthreads();
    // the first context index this row sees, and how many of the block's rows
    const int m = window > 0 ? min(n, max(0, anchor + r + 1 - window - lo)) : 0;
    const int total = n + (causal ? r + 1 : rows);
    const float* kg = ck + (u64)g * cap * hd;
    const float* vg = cv + (u64)g * cap * hd;
    for (int j = m + warp; j < total; j += NW) {
        const float* kr = j < n ? kg + (u64)((lo + j) % cap) * hd : kb + ((u64)(j - n) * kv + g) * hd;
        float s = 0.0f;
        for (int i = lane; i < hd; i += 32) s = fmaf(qs[i], kr[i], s);
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sm[j] = s * scale;
    }
    __syncthreads();
    float mx = -INF;
    for (int j = m + tid; j < total; j += blockDim.x) mx = fmaxf(mx, sm[j]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (int k = 1; k < NW; k++) mx = fmaxf(mx, red[k]);
    __syncthreads();
    float sum = 0.0f;
    for (int j = m + tid; j < total; j += blockDim.x) {
        const float e = expf(sm[j] - mx);
        sm[j] = e;
        sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int k = 0; k < NW; k++) sum += red[k];
    const float inv = 1.0f / sum;
    for (int i = tid; i < hd; i += blockDim.x) {
        float acc = 0.0f;
        for (int j = m; j < total; j++) {
            const float* vr = j < n ? vg + (u64)((lo + j) % cap) * hd : vb + ((u64)(j - n) * kv + g) * hd;
            acc = fmaf(sm[j], vr[i], acc);
        }
        y[((u64)r * nh + h) * hd + i] = acc * inv;
    }
}

// `q4_df_attn` for heads of at most 128 values, a multiple of four, and rings of a power of two positions: a row of keys
// is one float4 a lane, DF_KF rows of a warp in flight; a warp sums the values of the rows it scored, so the block meets
// three times. Shared memory: the scores [anchor - lo + rows], then a sum [warps][hd].
#define DF_KF 4
__device__ __forceinline__ void df_attn4_body(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                                              const float* __restrict__ ck, const float* __restrict__ cv, float* __restrict__ y,
                                              int rows, int nh, int kv, int hd, int lo, int anchor, int sm_stride, int cap, int window,
                                              int causal, float scale)
{ PDL_PRO();
    extern __shared__ float sm[];
    __shared__ float red[32];
    const float INF = __int_as_float(0x7f800000);
    const int h = blockIdx.x, r = blockIdx.y, g = h / (nh / kv), n = anchor - lo, q4 = hd >> 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, NW = blockDim.x >> 5;
    const bool on = lane < q4;
    const int m = window > 0 ? min(n, max(0, anchor + r + 1 - window - lo)) : 0;
    const int total = n + (causal ? r + 1 : rows);
    const float4* kg = (const float4*)(ck + (u64)g * cap * hd);
    const float4* vg = (const float4*)(cv + (u64)g * cap * hd);
    const float4* kn = (const float4*)(kb + (u64)g * hd);
    const float4* vn = (const float4*)(vb + (u64)g * hd);
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 qv = on ? ((const float4*)(q + ((u64)r * nh + h) * hd))[lane] : zero;
    float mx = -INF;
    for (int j0 = m + warp; j0 < total; j0 += NW * DF_KF) {
        float4 k[DF_KF];
#pragma unroll
        for (int f = 0; f < DF_KF; f++) {
            const int j = j0 + f * NW;
            k[f] = zero;
            if (on && j < total) k[f] = j < n ? kg[((lo + j) & (cap - 1)) * q4 + lane] : kn[(j - n) * kv * q4 + lane];
        }
#pragma unroll
        for (int f = 0; f < DF_KF; f++) {
            const int j = j0 + f * NW;
            if (j >= total) break;
            float s = qv.x * k[f].x + qv.y * k[f].y + qv.z * k[f].z + qv.w * k[f].w;
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            s *= scale;
            mx = fmaxf(mx, s);
            if (lane == 0) sm[j] = s;
        }
    }
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    for (int w = 0; w < NW; w++) mx = fmaxf(mx, red[w]);
    __syncthreads();
    float sum = 0.0f;
    float4 acc = zero;
    for (int j0 = m + warp; j0 < total; j0 += NW * DF_KF) {
        float4 v[DF_KF];
#pragma unroll
        for (int f = 0; f < DF_KF; f++) {
            const int j = j0 + f * NW;
            v[f] = zero;
            if (on && j < total) v[f] = j < n ? vg[((lo + j) & (cap - 1)) * q4 + lane] : vn[(j - n) * kv * q4 + lane];
        }
#pragma unroll
        for (int f = 0; f < DF_KF; f++) {
            const int j = j0 + f * NW;
            if (j >= total) break;
            const float e = expf(sm[j] - mx);
            sum += e;
            acc.x = fmaf(e, v[f].x, acc.x);
            acc.y = fmaf(e, v[f].y, acc.y);
            acc.z = fmaf(e, v[f].z, acc.z);
            acc.w = fmaf(e, v[f].w, acc.w);
        }
    }
    float4* part = (float4*)(sm + sm_stride);
    if (lane == 0) red[warp] = sum;
    if (on) part[warp * q4 + lane] = acc;
    __syncthreads();
    // a thread a float4 of the result
    if ((int)threadIdx.x >= q4) return;
    sum = 0.0f;
    acc = zero;
    for (int w = 0; w < NW; w++) {
        sum += red[w];
        const float4 p = part[w * q4 + threadIdx.x];
        acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
    }
    const float inv = 1.0f / sum;
    ((float4*)(y + ((u64)r * nh + h) * hd))[threadIdx.x] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
}

extern "C" __global__ void q4_df_attn4(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                                       const float* __restrict__ ck, const float* __restrict__ cv, float* __restrict__ y,
                                       int rows, int nh, int kv, int hd, int lo, int anchor, int cap, int window, int causal,
                                       float scale)
{
    const int n = anchor - lo;
    df_attn4_body(q, kb, vb, ck, cv, y, rows, nh, kv, hd, lo, anchor, (n + rows + 3) & ~3, cap, window, causal, scale);
}

extern "C" __global__ void q4_df_attn4_g(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                                         const float* __restrict__ ck, const float* __restrict__ cv, float* __restrict__ y,
                                         int rows, int nh, int kv, int hd, const int* __restrict__ meta, int li, int sm_stride,
                                         int cap, int window, int causal, float scale)
{
    df_attn4_body(q, kb, vb, ck, cv, y, rows, nh, kv, hd, meta[2 + li], meta[0], sm_stride, cap, window, causal, scale);
}

// y = silu(g) * u, n values.
extern "C" __global__ void q4_df_glu(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ y, u64 n)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = g[i];
    y[i] = v / (1.0f + expf(-v)) * u[i];
}

// The selector's walk, one block: row r's candidates (`q4_tk_merge`'s record rec [rows][2k + 1]: ids, then logits) are
// scored logit + sum over the rank of pred[previous][i] hp[r][i] succ[candidate][i], the best one is the row's draft
// and the next row's `previous`; the first row's is `anchor`. ids [rows], and in conf [rows] the best one's share of the
// softmax over its row's candidates. A warp a candidate.
// With `draw` (draw[0] = 1 / temperature above 0, then a number of [0, 1) a row) a row's draft is not the best candidate
// but a draw from their softmax at that temperature, and dist [rows][2k] is what it was drawn from: the candidates' ids,
// then their shares (`sampler::sample_beside`).
__device__ __forceinline__ void df_walk_body(const u32* __restrict__ rec, const float* __restrict__ hp, const u16* __restrict__ pred,
                                             const u16* __restrict__ succ, int* __restrict__ ids, float* __restrict__ conf, int anchor,
                                             int rows, int k, int rank, int vocab, const float* draw = nullptr, u32* dist = nullptr)
{ PDL_PRO();
    __shared__ float sc[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, NW = blockDim.x >> 5;
    const float INF = __int_as_float(0x7f800000);
    int prev = anchor;
    for (int r = 0; r < rows; r++) {
        const u32* o = rec + (u64)r * (2 * k + 1);
        const u16* pp = pred + (u64)min(max(prev, 0), vocab - 1) * rank;
        for (int c = warp; c < k; c += NW) {
            const int tok = (int)o[c];
            float s = 0.0f;
            if (tok >= 0 && tok < vocab) {
                const u16* sp = succ + (u64)tok * rank;
                if ((rank & 3) == 0) {
                    const int r4 = rank >> 2;
                    for (int i4 = lane; i4 < r4; i4 += 32) {
                        const uint2 pv = ((const uint2*)pp)[i4];
                        const uint2 sv = ((const uint2*)sp)[i4];
                        const float4 hv = ((const float4*)(hp + (u64)r * rank))[i4];
                        s = fmaf(h2f((u16)pv.x) * hv.x, h2f((u16)sv.x), s);
                        s = fmaf(h2f((u16)(pv.x >> 16)) * hv.y, h2f((u16)(sv.x >> 16)), s);
                        s = fmaf(h2f((u16)pv.y) * hv.z, h2f((u16)sv.y), s);
                        s = fmaf(h2f((u16)(pv.y >> 16)) * hv.w, h2f((u16)(sv.y >> 16)), s);
                    }
                } else {
                    for (int i = lane; i < rank; i += 32) s = fmaf(h2f(pp[i]) * hp[(u64)r * rank + i], h2f(sp[i]), s);
                }
            }
            for (int q = 16; q > 0; q >>= 1) s += __shfl_xor_sync(0xffffffffu, s, q);
            if (lane == 0) sc[c] = tok >= 0 && tok < vocab ? __int_as_float((int)o[k + c]) + s : -INF;
        }
        __syncthreads();
        int at = 0;
        for (int c = 1; c < k; c++)
            if (sc[c] > sc[at]) at = c;
        const float itq = draw ? draw[0] : 0.0f;
        int took = at;
        if (itq > 0.0f) {
            float sum = 0.0f, cum = 0.0f;
            for (int c = 0; c < k; c++) sum += expf((sc[c] - sc[at]) * itq);
            const float u = draw[1 + r] * sum;
            for (int c = 0; c < k; c++) {
                const float w = expf((sc[c] - sc[at]) * itq);
                if (u >= cum && u < cum + w) took = c;
                cum += w;
                if (threadIdx.x == 0) {
                    dist[(u64)r * 2 * k + c] = o[c];
                    dist[(u64)r * 2 * k + k + c] = __float_as_uint(w / sum);
                }
            }
        }
        prev = (int)o[took];
        if (threadIdx.x == 0) {
            float sum = 0.0f;
            for (int c = 0; c < k; c++) sum += expf(sc[c] - sc[at]);
            ids[r] = prev;
            conf[r] = 1.0f / sum;
        }
        __syncthreads();
    }
}

extern "C" __global__ void q4_df_walk(const u32* __restrict__ rec, const float* __restrict__ hp, const u16* __restrict__ pred,
                                      const u16* __restrict__ succ, int* __restrict__ ids, float* __restrict__ conf, int anchor,
                                      int rows, int k, int rank, int vocab)
{
    df_walk_body(rec, hp, pred, succ, ids, conf, anchor, rows, k, rank, vocab);
}

extern "C" __global__ void q4_df_walk_g(const u32* __restrict__ rec, const float* __restrict__ hp, const u16* __restrict__ pred,
                                        const u16* __restrict__ succ, int* __restrict__ ids, float* __restrict__ conf, const int* __restrict__ meta,
                                        int rows, int k, int rank, int vocab, int draw_at, u32* __restrict__ dist)
{
    df_walk_body(rec, hp, pred, succ, ids, conf, meta[1], rows, k, rank, vocab, (const float*)(meta + draw_at), dist);
}

// ---------------------------------------------------------------- a drafter behind the MTP head (`dflash::Behind`)
extern "C" __global__ void q4_df_ctx16(const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ w,
                                       const float* __restrict__ inv, u16* __restrict__ ck, u16* __restrict__ cv, int kv,
                                       int hd, int cap, int pos0, int rotary, float eps)
{
    df_ctx_body(k, v, w, inv, ck, cv, kv, hd, cap, pos0, rotary, eps);
}

extern "C" __global__ void q4_df_ctx16_g(const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ w,
                                         const float* __restrict__ inv, u16* __restrict__ ck, u16* __restrict__ cv, int kv,
                                         int hd, int cap, const int* __restrict__ meta, int rotary, float eps)
{
    df_ctx_body(k, v, w, inv, ck, cv, kv, hd, cap, meta[0], rotary, eps);
}

// The block's attention, four rows together, as `q4_qsa_win*` does the target's: 16 query heads of 256 over two key heads, a
// launch block takes 32 positions of one key head. Slice 0 is the block's own rows kb / vb [rows][2][256], slice s > 0 the
// positions lo + 32 (s - 1) .. of the f16 rings ck / cv [2][cap][256], which hold the ones before pos = meta[0]
// (lo = meta[lo_at], cap a power of two). Row r sees the positions from pos + r + 1 - window on (window 0: every one), and
// the block's rows all of them or, with `causal`, those up to its own. `q4_qsa_wsum` joins the slices: query head h of row
// r is its block 16 r + h.
extern "C" __global__ void __launch_bounds__(256) q4_df_win(const float* __restrict__ qq, const float* __restrict__ kb,
    const float* __restrict__ vb, const u16* __restrict__ ck, const u16* __restrict__ cv, float* __restrict__ part_ml,
    float* __restrict__ part_o, const int* __restrict__ meta, int lo_at, int rows, int ks, int cap, int window, int causal, float scale)
{
    extern __shared__ __align__(16) float4 sk[];
    float4* sv = sk + 32 * 64;
    float (*wt)[4][32] = (float (*)[4][32])(sv + 32 * 64);
    __shared__ u32 vm[32];
    const int tid = threadIdx.x, lane = tid & 31, g = tid >> 5, slice = blockIdx.y;
    const int kh = blockIdx.x & 1, r0 = 4 * (int)(blockIdx.x >> 1), rn = min(4, rows - r0);
    const int pos = meta[0], lo = meta[lo_at], p0 = lo + 32 * (slice - 1);
    const int np = slice == 0 ? rows : min(32, pos - p0);
    if (np <= 0) return;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q[4][2], kv[8], vv[8];
    // (the rings stand while a block runs: their loads need not wait for the launch before)
    if (slice == 0) PDL_PRO();
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int i = 256 * k + tid, j = i >> 6;
        kv[k] = vv[k] = zero;
        if (j >= np) continue;
        if (slice == 0) {
            const u64 at = (u64)(j * 2 + kh) * 64 + (i & 63);
            kv[k] = ((const float4*)kb)[at];
            vv[k] = ((const float4*)vb)[at];
        } else {
            const u64 at = ((u64)kh * cap + ((p0 + j) & (cap - 1))) * 64 + (i & 63);
            const uint2 a = ((const uint2*)ck)[at], b = ((const uint2*)cv)[at];
            kv[k] = make_float4(h2f((u16)a.x), h2f((u16)(a.x >> 16)), h2f((u16)a.y), h2f((u16)(a.y >> 16)));
            vv[k] = make_float4(h2f((u16)b.x), h2f((u16)(b.x >> 16)), h2f((u16)b.y), h2f((u16)(b.y >> 16)));
        }
    }
    if (slice > 0) PDL_PRO();
#pragma unroll
    for (int t = 0; t < 4; t++) {
        const float4* qp = (const float4*)(qq + ((u64)((r0 + t) * 2 + kh) * 8 + g) * 256) + 2 * lane;
        q[t][0] = t < rn ? qp[0] : zero;
        q[t][1] = t < rn ? qp[1] : zero;
    }
    if (tid < 32) {
        u32 m = 0u;
        for (int t = 0; t < rn; t++) {
            const int r = r0 + t;
            const bool see = slice == 0 ? !causal || tid <= r : window <= 0 || p0 + tid > pos + r - window;
            if (tid < np && see) m |= 1u << t;
        }
        vm[tid] = m;
    }
    win_core<4>(sk, sv, wt, vm, q, kv, vv, np, rn, ((u64)(r0 * 2 + kh) * 8 + g) * ks + slice, (u64)16 * ks, part_ml, part_o, scale);
}

// y *= sigmoid(g): the attention's output gate.
extern "C" __global__ void q4_df_gate(float* __restrict__ y, const float* __restrict__ g, u64 n)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= 1.0f / (1.0f + expf(-g[i]));
}

// The block's rows x [rows][h] into the streams of its hyper state [rows][hc][h]; row 1, the head's draft, with `add` [h].
extern "C" __global__ void q4_df_spread(const float* __restrict__ x, const float* __restrict__ add, float* __restrict__ hyper,
                                        int rows, int h, int hc)
{ PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * h) return;
    const int r = i / h, c = i - r * h;
    const float v = r == 1 ? x[i] + add[c] : x[i];
    for (int s = 0; s < hc; s++) hyper[((u64)r * hc + s) * h + c] = v;
}

// ---------------------------------------------------------------- the block's attention over the rings, on tensor cores
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void df_mma16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float df_ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ u32 df_pair(float a, float b) { return (u32)f2h_sat(a) | (u32)f2h_sat(b) << 16; }

// `q4_df_attn4` with all rows and the eight query heads of a key head together: a launch block takes DF_AP positions of one
// key head, so that a key is read once for the 64 queries that meet it. 16 query heads of 128 over two key heads. Slice 0 is
// the block's own rows kb / vb [rows][2][128], slice s > 0 the positions from lo + DF_AP (s - 1) on of the f16 rings ck / cv
// [2][cap][128], which hold the ones before pos = meta[0] (lo = meta[2 + li], cap a power of two). Row r sees the positions
// from pos + r + 1 - window on, and the block's rows all of them or, with `causal`, those up to its own. A warp takes two
// rows, 32 positions at a time: their scores, as they lie, are the left side of its product with the values. A slice leaves
// each query's largest score, the sum of its weights against that one, and its output (`q4_df_att_sum`).
#ifndef DF_AP
#define DF_AP 64
#endif
#define DF_AS (2048 / DF_AP + 1)
__device__ __forceinline__ void df_att_body(const float* __restrict__ qx, const float* __restrict__ kb,
    const float* __restrict__ vb, const u16* __restrict__ ck, const u16* __restrict__ cv, float* __restrict__ part_ml,
    float* __restrict__ part_o, int pos, int lo, int kh, int slice, int rows, int ks, int cap, int window, int causal, float scale)
{
    // (rows a few words longer than their values: the lanes of a read then meet 32 different banks, not four or eight)
    __shared__ __align__(16) u32 sk[32][64 + 4];     // keys: a position's 128 values in pairs
    __shared__ __align__(16) u32 sv[16][128 + 8];    // values: positions 2 p and 2 p + 1 of a dimension
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int r0 = 2 * warp;
    const int p0 = slice == 0 ? 0 : lo + DF_AP * (slice - 1), np = slice == 0 ? rows : min(DF_AP, pos - p0);
    if (np <= 0) return;
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);
    const float unit = scale * 1.44269504f;     // the scores in powers of two
    uint4 k4[4], v4[4];
    // a thread's four parts of 32 positions of keys: position (i >> 4), its values 8 (i & 15) ..; of values: positions 2 p
    // and 2 p + 1 of the same eight dimensions, one after the other
    auto load = [&](int c0) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int i = 128 * k + tid, jk = c0 + (i >> 4), dk = i & 15;
            const int iv = 128 * (k >> 1) + tid, jv = c0 + 2 * (iv >> 4) + (k & 1), dv = iv & 15;
            k4[k] = v4[k] = none;
            if (slice == 0) {
                if (jk < np) {
                    const float* a = kb + ((u64)(jk * 2 + kh) * 16 + dk) * 8;
                    k4[k] = make_uint4(df_pair(a[0], a[1]), df_pair(a[2], a[3]), df_pair(a[4], a[5]), df_pair(a[6], a[7]));
                }
                if (jv < np) {
                    const float* a = vb + ((u64)(jv * 2 + kh) * 16 + dv) * 8;
                    v4[k] = make_uint4(df_pair(a[0], a[1]), df_pair(a[2], a[3]), df_pair(a[4], a[5]), df_pair(a[6], a[7]));
                }
            } else {
                if (jk < np) k4[k] = ((const uint4*)ck)[((u64)kh * cap + ((p0 + jk) & (cap - 1))) * 16 + dk];
                if (jv < np) v4[k] = ((const uint4*)cv)[((u64)kh * cap + ((p0 + jv) & (cap - 1))) * 16 + dv];
            }
        }
    };
    // (the rings stand while a block runs: their loads need not wait for the launch before)
    if (slice > 0) load(0);
    PDL_PRO();
    // the warp's queries: row g of the left side is head g of row r0, row g + 8 the same head of the next one
    u32 qa[8][4];
    float2 q2[2][16];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const float2* a = (const float2*)(qx + (((u64)(r0 + h) * 2 + kh) * 8 + g) * 128) + t;
#pragma unroll
        for (int k = 0; k < 16; k++) q2[h][k] = r0 + h < rows ? a[4 * k] : make_float2(0.0f, 0.0f);
    }
    if (slice == 0) load(0);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        qa[k][0] = df_pair(q2[0][2 * k].x, q2[0][2 * k].y);         qa[k][1] = df_pair(q2[1][2 * k].x, q2[1][2 * k].y);
        qa[k][2] = df_pair(q2[0][2 * k + 1].x, q2[0][2 * k + 1].y); qa[k][3] = df_pair(q2[1][2 * k + 1].x, q2[1][2 * k + 1].y);
    }
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.0f, 0.0f}, o[16][4];
#pragma unroll
    for (int b = 0; b < 16; b++) o[b][0] = o[b][1] = o[b][2] = o[b][3] = 0.0f;
    for (int c0 = 0; c0 < np; c0 += 32) {
        if (c0 > 0) __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int i = 128 * k + tid;
            *(uint4*)&sk[i >> 4][4 * (i & 15)] = k4[k];
        }
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int i = 128 * k + tid;
            const uint4 a = v4[2 * k], b = v4[2 * k + 1];
            uint4* p = (uint4*)&sv[i >> 4][8 * (i & 15)];
            p[0] = make_uint4((a.x & 0xFFFFu) | b.x << 16, a.x >> 16 | (b.x & 0xFFFF0000u), (a.y & 0xFFFFu) | b.y << 16, a.y >> 16 | (b.y & 0xFFFF0000u));
            p[1] = make_uint4((a.z & 0xFFFFu) | b.z << 16, a.z >> 16 | (b.z & 0xFFFF0000u), (a.w & 0xFFFFu) | b.w << 16, a.w >> 16 | (b.w & 0xFFFF0000u));
        }
        if (c0 + 32 < np) load(c0 + 32);
        __syncthreads();
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
        // (a product waits for the one before it on the same sums: the four stand between them)
#pragma unroll
        for (int k = 0; k < 8; k++)
#pragma unroll
            for (int n = 0; n < 4; n++)
                df_mma16(s[n], qa[k][0], qa[k][1], qa[k][2], qa[k][3], sk[8 * n + g][8 * k + t], sk[8 * n + g][8 * k + 4 + t]);
        float mx[2] = {-1e30f, -1e30f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = r0 + (e >> 1), j = c0 + 8 * n + 2 * t + (e & 1);
                const bool see = j < np && r < rows && (slice == 0 ? !causal || j <= r : window <= 0 || p0 + j > pos + r - window);
                s[n][e] = see ? s[n][e] * unit : -1e30f;
                mx[e >> 1] = fmaxf(mx[e >> 1], s[n][e]);
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 1));
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
            mx[h] = fmaxf(mx[h], m[h]);
            // what is there so far, against the new largest score
            const float f = m[h] > -1e29f ? df_ex2(m[h] - mx[h]) : 0.0f;
            m[h] = mx[h];
            l[h] *= f;
#pragma unroll
            for (int b = 0; b < 16; b++) { o[b][2 * h] *= f; o[b][2 * h + 1] *= f; }
        }
        u32 w[4][2];
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float a = s[n][2 * h] > -1e29f ? df_ex2(s[n][2 * h] - m[h]) : 0.0f, b = s[n][2 * h + 1] > -1e29f ? df_ex2(s[n][2 * h + 1] - m[h]) : 0.0f;
                l[h] += a + b;
                w[n][h] = df_pair(a, b);
            }
#pragma unroll
        for (int k = 0; k < 2; k++)
#pragma unroll
            for (int b = 0; b < 16; b++)
                df_mma16(o[b], w[2 * k][0], w[2 * k][1], w[2 * k + 1][0], w[2 * k + 1][1], sv[8 * k + t][8 * b + g], sv[8 * k + 4 + t][8 * b + g]);
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        if (r0 + h >= rows) break;
        const u64 base = (((u64)(r0 + h) * 2 + kh) * 8 + g) * ks + slice;
        float a = l[h];
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        if (t == 0) { part_ml[2 * base] = m[h]; part_ml[2 * base + 1] = a; }
        float2* p = (float2*)(part_o + base * 128) + t;
#pragma unroll
        for (int b = 0; b < 16; b++) p[4 * b] = make_float2(o[b][2 * h], o[b][2 * h + 1]);
    }
}

extern "C" __global__ void __launch_bounds__(128) q4_df_att(const float* __restrict__ qx, const float* __restrict__ kb,
    const float* __restrict__ vb, const u16* __restrict__ ck, const u16* __restrict__ cv, float* __restrict__ part_ml,
    float* __restrict__ part_o, const int* __restrict__ meta, int li, int rows, int ks, int cap, int window, int causal, float scale)
{
    df_att_body(qx, kb, vb, ck, cv, part_ml, part_o, meta[0], meta[2 + li], blockIdx.x, blockIdx.y, rows, ks, cap, window, causal, scale);
}

// The slices of a query joined, y [rows * heads][128]: a block of 32 threads a query, a lane a float4 of it. `ks` slices were made room
// for, those of the positions lo .. pos - 1 ran.
__device__ __forceinline__ void df_att_sum_body(const float* __restrict__ part_ml, const float* __restrict__ part_o,
                                                float* __restrict__ y, int seen, int n, int ks)
{
    const int lane = threadIdx.x, i = blockIdx.x;
    const int used = 1 + (seen + DF_AP - 1) / DF_AP;
    PDL_PRO();
    if (i >= n) return;
    const u64 base = (u64)i * ks;
    float2 ml[DF_AS];
    float4 v[DF_AS];
#pragma unroll
    for (int s = 0; s < DF_AS; s++) if (s < used) { ml[s] = ((const float2*)part_ml)[base + s]; v[s] = ((const float4*)part_o)[(base + s) * 32 + lane]; }
    float mx = -1e30f, sum = 0.0f;
#pragma unroll
    for (int s = 0; s < DF_AS; s++) if (s < used && ml[s].y > 0.0f) mx = fmaxf(mx, ml[s].x);
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < DF_AS; s++)
        if (s < used && ml[s].y > 0.0f) {
            const float e = df_ex2(ml[s].x - mx);
            sum += e * ml[s].y;
            a.x += e * v[s].x; a.y += e * v[s].y; a.z += e * v[s].z; a.w += e * v[s].w;
        }
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    ((float4*)y)[(u64)i * 32 + lane] = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
}

extern "C" __global__ void __launch_bounds__(32) q4_df_att_sum(const float* __restrict__ part_ml, const float* __restrict__ part_o,
                                                               float* __restrict__ y, const int* __restrict__ meta, int li, int n, int ks)
{
    df_att_sum_body(part_ml, part_o, y, meta[0] - meta[2 + li], n, ks);
}
#endif

// ---------------------------------------------------------------- the blocks of several conversations in one pass
// (`Core::flash_joint`): the rows of all of them one after another, eight at most. What differs from one conversation to the
// next, its rings among it, lies in tables, so the launches are the same whoever takes part.
struct DfRowJ { int r0, pos, talk, out; };                          // a row's first one, its position; `out`: the row the head reads r-th
struct DfWalkJ { int from, n, anchor; float draw[1 + 8]; };         // a conversation's rows of the head, and its draws (`df_walk_body`)
struct DfPartJ { const u16* ck; const u16* cv; int pos, lo, r0, rows; };
struct DfKeepJ { int src, pos, talk, none; };                       // a row of the taps, and whose rings it goes into
struct DfLayJ { const float* k; const float* v; const float* w; int turn, none; };
struct DfRingJ { u16* ck; u16* cv; };
#define DF_TALKS 8

// The blocks' rows x [rows][h]: a conversation's anchor, then the mask tokens.
extern "C" __global__ void q4_df_fill_j(const float4* __restrict__ anchors, const float4* __restrict__ mask, float4* __restrict__ x,
                                        const DfRowJ* __restrict__ at, int rows, int h4)
{ PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * h4) return;
    const int r = i / h4, c = i - r * h4;
    const DfRowJ a = at[r];
    x[i] = a.r0 == r ? anchors[(u64)a.talk * h4 + c] : mask[(u64)(r - a.r0 - 1) * h4 + c];
}

extern "C" __global__ void __launch_bounds__(64) q4_df_conv4_j(const float* __restrict__ x, const float* __restrict__ d,
    const float* __restrict__ base, float* __restrict__ y, int hs, int kn, int gs, int stage, int rows, int add, const DfRowJ* __restrict__ at)
{
    df_conv4_body(x, d, base, y, hs, kn, gs, stage, rows, add, 0.0f, at[blockIdx.y].r0);
}

extern "C" __global__ void q4_df_qk_j(float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ inv,
                                      int heads, int hd, const DfRowJ* __restrict__ at, int rotary, float eps)
{
    df_qk_body(x, w, inv, heads, hd, at[blockIdx.y].pos - (int)blockIdx.y, rotary, eps);
}

// The rows the head reads, one after another.
extern "C" __global__ void q4_df_norm4_j(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                         const DfRowJ* __restrict__ at, int h, float eps)
{
    df_norm4_body(x, w, y, (u16*)0, h, eps, at[blockIdx.x].out);
}

// A block a conversation: the walk over its rows (`q4_df_walk_g`).
extern "C" __global__ void q4_df_walk_j(const u32* __restrict__ rec, const float* __restrict__ hp, const u16* __restrict__ pred,
                                        const u16* __restrict__ succ, int* __restrict__ ids, float* __restrict__ conf, u32* __restrict__ dist,
                                        const DfWalkJ* __restrict__ walks, int k, int rank, int vocab)
{
    const DfWalkJ* w = walks + blockIdx.x;
    const u64 from = w->from;
    df_walk_body(rec + from * (2 * k + 1), hp + from * rank, pred, succ, ids + from, conf + from, w->anchor, w->n, k, rank, vocab, w->draw, dist + from * 2 * k);
}

// The taps of the rows that go into the rings, as f32: out [m][tw].
extern "C" __global__ void q4_df_taps_j(const uint2* __restrict__ taps, float4* __restrict__ out, const DfKeepJ* __restrict__ at, int m, int tw4)
{ PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * tw4) return;
    const int r = i / tw4;
    const uint2 a = taps[(u64)at[r].src * tw4 + (i - r * tw4)];
    out[i] = make_float4(h2f((u16)a.x), h2f((u16)(a.x >> 16)), h2f((u16)a.y), h2f((u16)(a.y >> 16)));
}

// `q4_df_ctx16` of every layer and of rows of several conversations: a block a (layer, key head) and row.
extern "C" __global__ void q4_df_ctx16_j(const DfLayJ* __restrict__ lays, const DfRingJ* __restrict__ rings, const DfKeepJ* __restrict__ at,
                                         const float* __restrict__ inv, int kv, int hd, int cap, float eps)
{
    const int li = blockIdx.x / kv, g = blockIdx.x - li * kv, r = blockIdx.y;
    const DfLayJ l = lays[li];
    const DfKeepJ a = at[r];
    const DfRingJ o = rings[li * DF_TALKS + a.talk];
    PDL_PRO();
    __shared__ float red[8];
    __shared__ float buf[256];
    const u64 src = ((u64)r * kv + g) * hd, dst = ((u64)g * cap + a.pos % cap) * hd;
    const float q = df_rot(l.k + src, l.w, inv, buf, red, hd, a.pos, l.turn, eps);
    if ((int)threadIdx.x >= hd) return;
    o.ck[dst + threadIdx.x] = f2h_sat(q);
    o.cv[dst + threadIdx.x] = f2h_sat(l.v[src + threadIdx.x]);
}

#if __CUDA_ARCH__ >= 800
extern "C" __global__ void __launch_bounds__(128) q4_df_att_j(const float* __restrict__ qx, const float* __restrict__ kb,
    const float* __restrict__ vb, float* __restrict__ part_ml, float* __restrict__ part_o, const DfPartJ* __restrict__ parts,
    int ks, int cap, int window, float scale)
{
    const DfPartJ p = parts[blockIdx.x >> 1];
    const u64 r0 = p.r0;
    df_att_body(qx + r0 * 16 * 128, kb + r0 * 2 * 128, vb + r0 * 2 * 128, p.ck, p.cv, part_ml + r0 * 16 * ks * 2, part_o + r0 * 16 * ks * 128,
                p.pos, p.lo, blockIdx.x & 1, blockIdx.y, p.rows, ks, cap, window, 1, scale);
}

extern "C" __global__ void __launch_bounds__(32) q4_df_att_sum_j(const float* __restrict__ part_ml, const float* __restrict__ part_o,
    float* __restrict__ y, const DfPartJ* __restrict__ parts, const DfRowJ* __restrict__ at, int n, int ks)
{
    const DfPartJ p = parts[at[min((int)blockIdx.x, n - 1) >> 4].talk];
    df_att_sum_body(part_ml, part_o, y, p.pos - p.lo, n, ks);
}
#endif
