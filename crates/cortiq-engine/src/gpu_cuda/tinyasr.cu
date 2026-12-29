// The encoders of TinyASR on CUDA (`gpu::tinyasr_encode`): everything of
// `tinyasr::net::Op` between the cuBLAS products. Planes are rows of frames,
// the segments of a batch back to back; `seg` is (first row, rows, real rows,
// first value of its attention maps for one head), `of` the segment of a row.

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))); }

// 1 SiLU, 2 SwooshL, 3 SwooshR, 4 SwooshR(4x) / 4, 5 GELU
__device__ __forceinline__ float act_f(float x, int act, float pre)
{
    x *= pre;
    switch (act) {
    case 1: return x * sigm(x);
    case 2: return softplus(x - 4.0f) - 0.08f * x - 0.035f;
    case 3: return softplus(x - 1.0f) - 0.08f * x - 0.313261687f;
    case 4: x *= 4.0f; return 0.25f * (softplus(x - 1.0f) - 0.08f * x - 0.313261687f);
    case 5: return 0.5f * x * erfcf(-0.70710678f * x);
    default: return x;
    }
}

typedef unsigned long long u64;
#define EACH(total)                                               \
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;     \
    if (i >= (total)) return

// y = act(y + b a row)
extern "C" __global__ void ta_end(float* __restrict__ y, const float* __restrict__ b, u64 total, int cols, int has_b, int act, float pre)
{
    EACH(total);
    float v = y[i];
    if (has_b) v += b[i % cols];
    y[i] = act_f(v, act, pre);
}

// dst = ka a + kb (y + bias a row)
extern "C" __global__ void ta_add(float* dst, const float* a, const float* y, const float* __restrict__ b, u64 total, int cols, int has_b, float ka, float kb)
{
    EACH(total);
    float v = kb != 0.0f ? y[i] : 0.0f;
    if (has_b) v += b[i % cols];
    dst[i] = ka * a[i] + kb * v;
}

// dst = a + (b − a) s by channel; b runs `slow` times slower
extern "C" __global__ void ta_mix(float* dst, const float* a, const float* b, const float* __restrict__ s, const int4* __restrict__ seg,
                                  const int* __restrict__ of, const int4* __restrict__ seg_b, u64 total, int cols, int slow)
{
    EACH(total);
    const int row = (int)(i / cols), c = (int)(i % cols), g = of[row];
    const int rb = slow == 1 ? row : seg_b[g].x + (row - seg[g].x) / slow;
    const float u = a[i];
    dst[i] = u + (b[(u64)rb * cols + c] - u) * s[c];
}

// softmax over a row of a map after the position term; a block of 256 a row, `heads` rows a frame
extern "C" __global__ void ta_softmax(float* __restrict__ maps, const float* __restrict__ x, const float* __restrict__ keys,
                                      const int4* __restrict__ seg, const int* __restrict__ of, int rows, int heads, int cols, int at, int pd,
                                      int reach)
{
    __shared__ float red[256];
    const u64 job = blockIdx.x + (u64)blockIdx.y * 65535;
    if (job >= (u64)rows * heads) return;
    const int row = (int)(job / heads), h = (int)(job % heads), id = threadIdx.x;
    const int4 s = seg[of[row]];
    const int t = row - s.x, n = s.y, real = s.z, width = 2 * reach - 1;
    float* m = maps + (u64)s.w * heads + (u64)h * n * n + (u64)t * n;
    const float* p = x + (u64)row * cols + at + h * pd;
    const float* k = keys + (u64)h * pd * width + reach - 1 - t;
    float mx = -3.0e38f;
    for (int j = id; j < real; j += 256) {
        float v = m[j];
        for (int d = 0; d < pd; d++) v = fmaf(p[d], k[(u64)d * width + j], v);
        m[j] = v;
        mx = fmaxf(mx, v);
    }
    red[id] = mx;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (id < st) red[id] = fmaxf(red[id], red[id + st]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float acc = 0.0f;
    for (int j = id; j < real; j += 256) {
        const float e = expf(m[j] - mx);
        m[j] = e;
        acc += e;
    }
    red[id] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (id < st) red[id] += red[id + st];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    for (int j = id; j < n; j += 256) m[j] = j < real ? m[j] * inv : 0.0f;
}

// dst = (a + add) f(g): 0 as it is, 1 sigmoid, 2 tanh
extern "C" __global__ void ta_gate(float* dst, const float* a, const float* add, const float* g, u64 total, int cols, int ac, int a_at, int gc,
                                   int g_at, int has_add, int f)
{
    EACH(total);
    const u64 row = i / cols;
    const int c = (int)(i % cols);
    float v = a[row * ac + a_at + c];
    if (has_add) v += add[i];
    const float x = g[row * gc + g_at + c];
    dst[i] = v * (f == 1 ? sigm(x) : f == 2 ? tanhf(x) : x);
}

// Running means in stretches of 32 rows counted from the segment's first:
// the sums of a stretch, the sums before it, the rows. A thread a stretch
// and channel; stretches are numbered by their first row / 32 over rows
// padded so that each segment starts one.
#define RUN 32
extern "C" __global__ void ta_run_sum(const float* __restrict__ src, float* __restrict__ sums, const int4* __restrict__ run, u64 total, int cols,
                                      int sc)
{
    EACH(total);
    const int4 r = run[i / cols];
    const int c = (int)(i % cols);
    float s = 0.0f;
    for (int t = 0; t < r.y; t++) s += src[(u64)(r.x + t) * sc + c];
    sums[i] = s;
}

// a thread a segment and channel: `first` stretch of each segment, one more at the end
extern "C" __global__ void ta_run_scan(float* __restrict__ sums, const int* __restrict__ first, u64 total, int cols)
{
    EACH(total);
    const int g = (int)(i / cols), c = (int)(i % cols);
    float s = 0.0f;
    for (int r = first[g]; r < first[g + 1]; r++) {
        const float v = sums[(u64)r * cols + c];
        sums[(u64)r * cols + c] = s;
        s += v;
    }
}

extern "C" __global__ void ta_run_mean(float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ sums,
                                       const float* __restrict__ w, const int4* __restrict__ run, u64 total, int cols, int sc)
{
    EACH(total);
    const int4 r = run[i / cols];
    const int c = (int)(i % cols);
    float s = sums[i];
    for (int t = 0; t < r.y; t++) {
        s += src[(u64)(r.x + t) * sc + c];
        dst[(u64)(r.x + t) * cols + c] = s / (float)(r.z + t + 1) * w[c];
    }
}

// The convolution along time by channel, and the second one scaled at the segment's edges.
extern "C" __global__ void ta_conv(float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ w, const float* __restrict__ b,
                                   const float* __restrict__ w2, const float* __restrict__ b2, const float* __restrict__ edges,
                                   const int4* __restrict__ seg, const int* __restrict__ of, u64 total, int cols, int sc, int k, int back, int k2,
                                   int back2)
{
    EACH(total);
    const int row = (int)(i / cols), c = (int)(i % cols);
    const int4 s = seg[of[row]];
    const int t = row - s.x, n = s.y;
    const float* x = src + (u64)s.x * sc + c;
    float v = b[c];
    for (int j = max(0, back - t); j < min(k, n + back - t); j++) v = fmaf(x[(u64)(t + j - back) * sc], w[(u64)j * cols + c], v);
    if (k2 > 0) {
        float u = b2[c];
        for (int j = max(0, back2 - t); j < min(k2, n + back2 - t); j++) u = fmaf(x[(u64)(t + j - back2) * sc], w2[(u64)j * cols + c], u);
        float e = 1.0f;
        if (t < k2) e += edges[(u64)t * cols + c];
        const int last = k2 - (n - t);
        if (last >= 0) e += edges[(u64)(k2 + last) * cols + c];
        v = fmaf(u, e, v);
    }
    dst[i] = v;
}

// x scale / √(mean((x − b)²) + eps²) by row
extern "C" __global__ void ta_norm(float* dst, const float* src, const float* __restrict__ b, int rows, int cols, int has_b, float eps, float scale)
{
    __shared__ float red[256];
    const int row = blockIdx.x + blockIdx.y * 65535, id = threadIdx.x;
    if (row >= rows) return;
    const float* x = src + (u64)row * cols;
    float acc = 0.0f;
    for (int c = id; c < cols; c += 256) {
        const float v = has_b ? x[c] - b[c] : x[c];
        acc = fmaf(v, v, acc);
    }
    red[id] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (id < st) red[id] += red[id + st];
        __syncthreads();
    }
    const float k = scale * rsqrtf(red[0] / (float)cols + eps * eps);
    float* y = dst + (u64)row * cols;
    for (int c = id; c < cols; c += 256) y[c] = x[c] * k;
}

// (x − mean) / √(variance + 1e-5) · w + b by row
extern "C" __global__ void ta_layer(float* dst, const float* src, const float* __restrict__ w, const float* __restrict__ b, int rows, int cols)
{
    __shared__ float red[256];
    const int row = blockIdx.x + blockIdx.y * 65535, id = threadIdx.x;
    if (row >= rows) return;
    const float* x = src + (u64)row * cols;
    float mean = 0.0f, k = 0.0f;
    for (int pass = 0; pass < 2; pass++) {
        float acc = 0.0f;
        for (int c = id; c < cols; c += 256) acc += pass ? (x[c] - mean) * (x[c] - mean) : x[c];
        red[id] = acc;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (id < st) red[id] += red[id + st];
            __syncthreads();
        }
        if (pass) k = rsqrtf(red[0] / (float)cols + 1e-5f);
        else mean = red[0] / (float)cols;
        __syncthreads();
    }
    float* y = dst + (u64)row * cols;
    for (int c = id; c < cols; c += 256) y[c] = (x[c] - mean) * k * w[c] + b[c];
}

// mean x² of every row
extern "C" __global__ void ta_energy(const float* __restrict__ x, float* __restrict__ e, int rows, int cols)
{
    __shared__ float red[256];
    const int row = blockIdx.x + blockIdx.y * 65535, id = threadIdx.x;
    if (row >= rows) return;
    float acc = 0.0f;
    for (int c = id; c < cols; c += 256) {
        const float v = x[(u64)row * cols + c];
        acc = fmaf(v, v, acc);
    }
    red[id] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (id < st) red[id] += red[id + st];
        __syncthreads();
    }
    if (id == 0) e[row] = red[0] / (float)cols;
}

// the factor of the causal norm in place of the energies, a thread a segment
extern "C" __global__ void ta_causal(float* __restrict__ e, const int4* __restrict__ seg, int segs, float scale, float offset, float frames, float rms)
{
    EACH((u64)segs);
    const int4 s = seg[i];
    float sum = frames * rms * rms;
    for (int t = 0; t < s.y; t++) {
        sum += e[s.x + t];
        e[s.x + t] = scale * sqrtf((frames + (float)(t + 1)) / sum) + offset;
    }
}

extern "C" __global__ void ta_clamp(float* __restrict__ x, const float* __restrict__ e, u64 total, int cols)
{
    EACH(total);
    x[i] = fminf(fmaxf(x[i] * e[i / cols], -5.0f), 5.0f);
}

// zero the first n columns of the rows past the real ones
extern "C" __global__ void ta_blank(float* __restrict__ x, const int4* __restrict__ seg, const int* __restrict__ of, u64 total, int cols, int n)
{
    EACH(total);
    const int row = (int)(i / n);
    const int4 s = seg[of[row]];
    if (row - s.x >= s.z) x[(u64)row * cols + i % n] = 0.0f;
}

// dst[t] = Σ w[i] src[ds t + i], the last row repeated
extern "C" __global__ void ta_down(float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ w, const int4* __restrict__ seg_d,
                                   const int* __restrict__ of_d, const int4* __restrict__ seg_s, u64 total, int cols, int ds)
{
    EACH(total);
    const int row = (int)(i / cols), c = (int)(i % cols), g = of_d[row];
    const int t = row - seg_d[g].x;
    const int4 s = seg_s[g];
    float v = 0.0f;
    for (int j = 0; j < ds; j++) v = fmaf(w[j], src[(u64)(s.x + min(t * ds + j, s.y - 1)) * cols + c], v);
    dst[i] = v;
}

extern "C" __global__ void ta_cols(float* __restrict__ dst, const float* __restrict__ src, u64 total, int dc, int dst_at, int sc, int src_at, int n,
                                   int clear)
{
    EACH(total);
    const u64 row = i / dc;
    const int c = (int)(i % dc) - dst_at;
    if (c >= 0 && c < n) dst[i] = src[row * sc + src_at + c];
    else if (clear) dst[i] = 0.0f;
}

// 3×3 patches of [frame][bin][channel] in time order: rows [frame, bin] of 9 ci
extern "C" __global__ void ta_patch(const float* __restrict__ x, float* __restrict__ y, const int4* __restrict__ seg_i, const int4* __restrict__ seg_o,
                                    const int* __restrict__ of_o, u64 total, int ci, int nf, int fo, int st, int sf, int pad)
{
    EACH(total);
    const int c = (int)(i % ci), k = (int)(i / ci % 9), f = (int)(i / (9 * ci) % fo), row = (int)(i / ((u64)9 * ci * fo));
    const int g = of_o[row], b = f * sf + k % 3 - pad;
    const int t = seg_i[g].x + (row - seg_o[g].x) * st + k / 3;
    y[i] = b >= 0 && b < nf ? x[((u64)t * nf + b) * ci + c] : 0.0f;
}

// the 7×7 convolution by channel, three frames and bins around
extern "C" __global__ void ta_seven(const float* __restrict__ x, float* __restrict__ y, const float* __restrict__ w, const float* __restrict__ b,
                                    const int4* __restrict__ seg, const int* __restrict__ of, u64 total, int c, int nf)
{
    EACH(total);
    const int ch = (int)(i % c), f = (int)(i / c % nf), row = (int)(i / ((u64)c * nf));
    const int4 s = seg[of[row]];
    float v = b[ch];
    for (int kt = 0; kt < 7; kt++) {
        const int t = row + kt - 3;
        if (t < s.x || t >= s.x + s.y) continue;
        for (int kf = 0; kf < 7; kf++) {
            const int g = f + kf - 3;
            if (g < 0 || g >= nf) continue;
            v = fmaf(x[((u64)t * nf + g) * c + ch], w[(kt * 7 + kf) * c + ch], v);
        }
    }
    y[i] = v;
}

// the encoder's input: the front end's rows, the last one repeated up to whole rows of the slowest stack, plus the language
extern "C" __global__ void ta_input(float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ lang, const int* __restrict__ langs,
                                    const int4* __restrict__ seg_d, const int* __restrict__ of_d, const int4* __restrict__ seg_s, u64 total, int cols,
                                    int has_lang)
{
    EACH(total);
    const int row = (int)(i / cols), c = (int)(i % cols), g = of_d[row];
    float v = src[(u64)(seg_s[g].x + min(row - seg_d[g].x, seg_s[g].y - 1)) * cols + c];
    if (has_lang) v += lang[(u64)langs[g] * cols + c];
    dst[i] = v;
}
