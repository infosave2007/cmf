// The skill bake's resident step for the Qwen4 MoE family (`bake_q4.rs`): what the
// Qwen3.5 step (`bake.cu`) does not have. The hyper-connection of four residual
// streams (grouped RMS norm, the low-rank input mix, the block's injection) and the
// routed experts with one gain per expert neuron, forward and backward, f32.
// Rows of the hyper state are (token, stream): [n][hc][d].

__device__ __forceinline__ float bq_sig(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float bq_silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float bq_silu_bwd(float x) {
    const float s = 1.f / (1.f + __expf(-x));
    return s * (1.f + x * (1.f - s));
}

// Σ v over the block (blockDim a multiple of 32); every thread gets it.
__device__ __forceinline__ float bq_block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float s = 0.f;
    const int nw = blockDim.x >> 5;
    for (int i = 0; i < nw; i++) s += red[i];
    return s;
}

// y = x·inv·(1 + w[stream]), inv = 1/√(mean x² + eps) per (token, stream); a block a row.
extern "C" __global__ void bq_hc_norm(const float* x, const float* w, float* y, float* inv_out, int d, int hc,
                                      float eps) {
    const long r = blockIdx.x;
    const float* xr = x + r * d;
    const float* wr = w + (r % hc) * (long)d;
    __shared__ float red[32];
    float ss = 0.f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) ss += xr[j] * xr[j];
    ss = bq_block_sum(ss, red);
    const float inv = rsqrtf(ss / d + eps);
    if (threadIdx.x == 0) inv_out[r] = inv;
    for (int j = threadIdx.x; j < d; j += blockDim.x) y[r * d + j] = xr[j] * inv * (1.f + wr[j]);
}

// dx += inv·w'·dy − x·inv³/d·Σ dy·w'·x.
extern "C" __global__ void bq_hc_norm_bwd(const float* x, const float* w, const float* inv_in, const float* dy,
                                          float* dx, int d, int hc) {
    const long r = blockIdx.x;
    const float* xr = x + r * d;
    const float* dr = dy + r * d;
    const float* wr = w + (r % hc) * (long)d;
    __shared__ float red[32];
    const float inv = inv_in[r];
    float s = 0.f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) s += dr[j] * (1.f + wr[j]) * xr[j];
    s = bq_block_sum(s, red);
    const float k = s * inv * inv * inv / d;
    for (int j = threadIdx.x; j < d; j += blockDim.x) dx[r * d + j] += inv * (1.f + wr[j]) * dr[j] - xr[j] * k;
}

// y = silu(x·k).
extern "C" __global__ void bq_silu_scale(const float* x, float* y, float k, long n) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bq_silu(x[i] * k);
}

// d ← d·silu'(x·k)·k.
extern "C" __global__ void bq_silu_scale_bwd(const float* x, float* d, float k, long n) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] *= bq_silu_bwd(x[i] * k) * k;
}

// The block's input: xo[r][j] = (1/hc)·Σ_s σ(mix[r][s][j])·hn[r][s][j].
extern "C" __global__ void bq_hc_fold(const float* mix, const float* hn, float* xo, long n, int d, int hc) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * d) return;
    const long r = idx / d;
    const int j = (int)(idx % d);
    float a = 0.f;
    for (int s = 0; s < hc; s++) {
        const long i = (r * hc + s) * d + j;
        a += bq_sig(mix[i]) * hn[i];
    }
    xo[idx] = a / hc;
}

// Its backward: dmix = dxo/hc·hn·σ(1−σ), dhn = dxo/hc·σ (both stored).
extern "C" __global__ void bq_hc_fold_bwd(const float* mix, const float* hn, const float* dxo, float* dmix, float* dhn,
                                          long n, int d, int hc) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * hc * d) return;
    const long r = idx / ((long)hc * d);
    const int j = (int)(idx % d);
    const float s = bq_sig(mix[idx]);
    const float g = dxo[r * d + j] / hc;
    dmix[idx] = g * hn[idx] * s * (1.f - s);
    dhn[idx] = g * s;
}

// The injection weights: z ← 2·σ(z·k).
extern "C" __global__ void bq_inj_act(float* z, float k, long n) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = 2.f * bq_sig(z[i] * k);
}

// out[r][s][j] = h[r][s][j] + inj[r][s]·y[r][j].
extern "C" __global__ void bq_inject(const float* h, const float* y, const float* inj, float* out, long n, int d,
                                     int hc) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * hc * d) return;
    const long rs = idx / d;
    out[idx] = h[idx] + inj[rs] * y[(rs / hc) * d + (idx % d)];
}

// dy[r][j] = Σ_s inj[r][s]·dh[r][s][j].
extern "C" __global__ void bq_inject_bwd_y(const float* dh, const float* inj, float* dy, long n, int d, int hc) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * d) return;
    const long r = idx / d;
    const int j = (int)(idx % d);
    float a = 0.f;
    for (int s = 0; s < hc; s++) a += inj[r * hc + s] * dh[(r * hc + s) * d + j];
    dy[idx] = a;
}

// dz[r][s] = (Σ_j y[r][j]·dh[r][s][j])·inj·(1 − inj/2)·k, the gradient at the injection
// projection's output (inj = 2σ(z·k)); a block a (token, stream) row.
extern "C" __global__ void bq_inject_bwd_z(const float* dh, const float* y, const float* inj, float* dz, int d, int hc,
                                           float k) {
    const long rs = blockIdx.x;
    const long r = rs / hc;
    __shared__ float red[32];
    float s = 0.f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) s += y[r * d + j] * dh[rs * d + j];
    s = bq_block_sum(s, red);
    if (threadIdx.x == 0) {
        const float v = inj[rs];
        dz[rs] = s * v * (1.f - 0.5f * v) * k;
    }
}

// dst[i] = src[rows[i]] (a row of d floats), zeros for rows[i] < 0.
extern "C" __global__ void bq_gather_pad(const float* src, const int* rows, float* dst, long k, int d) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k * d) return;
    const int r = rows[idx / d];
    dst[idx] = r < 0 ? 0.f : src[(long)r * d + (idx % d)];
}

// An expert row's activation: act = silu(g)·u·gain[expert], both[row] = (gate | up).
extern "C" __global__ void bq_moe_act(const float* both, const float* gains, const int* rexp, float* act, long rows,
                                      int inter) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * inter) return;
    const long r = idx / inter;
    const int c = (int)(idx % inter);
    const int e = rexp[r];
    if (e < 0) {
        act[idx] = 0.f;
        return;
    }
    const long i = r * 2 * inter;
    act[idx] = bq_silu(both[i + c]) * both[i + inter + c] * gains[(long)e * inter + c];
}

// out[t][j] (+)= Σ_k w[row]·yd[row][j] over the token's rows `rows_of[t·K + k]` (< 0: none);
// w == NULL: unit weights. Fixed order: a thread one output value.
extern "C" __global__ void bq_moe_combine(const float* yd, const float* w, const int* rows_of, float* out, long n,
                                          int d, int K, int acc) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * d) return;
    const long t = idx / d;
    const int j = (int)(idx % d);
    float a = 0.f;
    for (int k = 0; k < K; k++) {
        const int row = rows_of[t * K + k];
        if (row >= 0) a += (w ? w[row] : 1.f) * yd[(long)row * d + j];
    }
    out[idx] = acc ? out[idx] + a : a;
}

// The activation's backward for one row (a block): dhu = dout·W_down (the unweighted
// gradient at the row's act), w the row's routing weight.
//   dp[row]  = Σ_c act·dhu            (the gradient of the routing weight)
//   dboth    = (dg | du) of w·dhu through gain, silu(g)·u
extern "C" __global__ void bq_moe_act_bwd(const float* both, const float* gains, const int* rexp, const float* dhu,
                                          const float* w, float* dboth, float* dp, int inter) {
    const long r = blockIdx.x;
    const int e = rexp[r];
    const long i = r * 2 * inter;
    __shared__ float red[32];
    float s = 0.f;
    const float wr = e < 0 ? 0.f : w[r];
    for (int c = threadIdx.x; c < inter; c += blockDim.x) {
        if (e < 0) {
            dboth[i + c] = 0.f;
            dboth[i + inter + c] = 0.f;
            continue;
        }
        const float g = both[i + c], u = both[i + inter + c], gn = gains[(long)e * inter + c];
        const float d = dhu[r * inter + c];
        const float sg = bq_silu(g);
        s += sg * u * gn * d;
        const float da = wr * d * gn;
        dboth[i + c] = da * u * bq_silu_bwd(g);
        dboth[i + inter + c] = da * sg;
    }
    s = bq_block_sum(s, red);
    if (threadIdx.x == 0) dp[r] = s;
}

// The gains' gradient: dgain[e][c] = Σ_{rows of e} silu(g)·u·w·dhu, the rows of expert e
// being eoff[e]..eoff[e+1] in order. Grid (inter / 256, experts): a thread one gain.
extern "C" __global__ void bq_moe_dgain(const float* both, const float* dhu, const float* w, const int* rexp,
                                        const int* eoff, float* dgain, int inter) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= inter) return;
    const int e = blockIdx.y;
    const int r0 = eoff[e], r1 = eoff[e + 1];
    float acc = 0.f;
    for (long r = r0; r < r1; r++) {
        if (rexp[r] < 0) continue;
        const long i = r * 2 * inter;
        acc += bq_silu(both[i + c]) * both[i + inter + c] * w[r] * dhu[r * inter + c];
    }
    dgain[(long)e * inter + c] = acc;
}


// ── the n-gram features of a layer (the PLE addend), forward ──

// gate[r][s] = σ(sign(v)·√max(|v|, 1e-6)), v = <a[r][s], b[r][s]> / √d; a block a (token, stream) row.
extern "C" __global__ void bq_ple_gate(const float* a, const float* b, float* gate, int d) {
    const long rs = blockIdx.x;
    __shared__ float red[32];
    float s = 0.f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) s += a[rs * d + j] * b[rs * d + j];
    s = bq_block_sum(s, red);
    if (threadIdx.x == 0) {
        const float v = s * rsqrtf((float)d);
        const float r = sqrtf(fmaxf(fabsf(v), 1e-6f));
        gate[rs] = bq_sig(v < 0.f ? -r : r);
    }
}

// gated[r][s][j] = gate[r][s]·value[r][j].
extern "C" __global__ void bq_ple_gated(const float* gate, const float* value, float* gated, long n, int d, int hc) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * hc * d) return;
    const long rs = idx / d;
    gated[idx] = gate[rs] * value[(rs / hc) * d + (idx % d)];
}

// h[t][c] += gated[t][c] + silu(Σ_tap taps[c][tap]·normed[t − (K−1−tap)·dil][c]): the dilated causal
// depthwise conv over the positions of one record (earlier positions than the first read as zero).
extern "C" __global__ void bq_ple_conv_add(const float* gated, const float* normed, const float* taps, float* h, long n,
                                           int w, int K, int dil) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * w) return;
    const long t = idx / w;
    const int c = (int)(idx % w);
    float acc = 0.f;
    for (int tap = 0; tap < K; tap++) {
        const long src = t - (long)(K - 1 - tap) * dil;
        if (src >= 0) acc += taps[(long)c * K + tap] * normed[src * w + c];
    }
    h[idx] += gated[idx] + bq_silu(acc);
}
