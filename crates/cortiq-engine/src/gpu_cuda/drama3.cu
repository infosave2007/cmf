// Drama 3's codebook tower on CUDA (`gpu_cuda/hyb/drama3.rs`): what lies
// between the tower's layers, which are the hybrid arm's own. A frame's main
// token and its nine codes are drawn on the card, each code's row read by the
// next layer, so a frame is one launch of one graph.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

#define FULL 0xffffffffu

__device__ __forceinline__ float h2f(u32 h)
{
    float f;
    asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "r"(h));
    return f;
}

// The sum of a block's `s`, the same in every thread.
__device__ __forceinline__ double block_sum(double s, double* red)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, NW = blockDim.x >> 5;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    s = 0.0;
    for (int w = 0; w < NW; w++) s += red[w];
    __syncthreads();
    return s;
}

// a = rms(h) * (1 + w1), b = rms(a) * (1 + w2); without w1 b reads h itself,
// without w2 there is no b. One block.
extern "C" __global__ void d3_norm(const float* __restrict__ h, const float* __restrict__ w1, const float* __restrict__ w2,
                                   float* __restrict__ a, float* __restrict__ b, int n, float eps)
{
    __shared__ double red[32];
    const float* src = h;
    if (w1) {
        double s = 0.0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) s += (double)h[i] * (double)h[i];
        const double r = 1.0 / sqrt(block_sum(s, red) / n + (double)eps);
        for (int i = threadIdx.x; i < n; i += blockDim.x) a[i] = (float)((double)h[i] * r) * (1.0f + w1[i]);
        src = a;
    }
    if (!w2) return;
    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += (double)src[i] * (double)src[i];
    const double r = 1.0 / sqrt(block_sum(s, red) / n + (double)eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) b[i] = (float)((double)src[i] * r) * (1.0f + w2[i]);
}

// The first layer's embedding: the main token's row and the sum of the
// frame's other codes, normed. One block.
extern "C" __global__ void d3_first(const u16* __restrict__ table, const int* __restrict__ codes, const float* __restrict__ own,
                                    const float* __restrict__ w, float* __restrict__ out, int n, float eps)
{
    __shared__ double red[32];
    const int c = codes[0] < 0 ? 0 : codes[0];
    const u16* row = table + (size_t)c * n;
    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = h2f(row[i]) + own[i];
        s += v * v;
    }
    const double r = 1.0 / sqrt(block_sum(s, red) / n + (double)eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = (float)((double)(h2f(row[i]) + own[i]) * r) * (1.0f + w[i]);
}

// y = W x (+ add) (+ the row of `table` that `codes[slot]` names); W in f16,
// cols a multiple of 256. 256 threads: a warp takes a row at a time.
#define MV_COLS 2048
extern "C" __global__ void d3_mv(const u16* __restrict__ W, const float* __restrict__ x, int rows, int cols,
                                 const float* __restrict__ add, const u16* __restrict__ table, const int* __restrict__ codes,
                                 int slot, float* __restrict__ y)
{
    __shared__ float4 xs[MV_COLS / 4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const float4* x4 = (const float4*)x;
    for (int i = tid; i < cols / 4; i += blockDim.x) xs[i] = x4[i];
    __syncthreads();
    for (int k = 0; k < 2; k++) {
        const int r = (blockIdx.x * 2 + k) * NW + warp;
        if (r >= rows) return;
        const uint4* w = (const uint4*)(W + (size_t)r * cols);
        float s = 0.0f;
        for (int j = lane; j < cols / 8; j += 32) {
            const uint4 v = w[j];
            const float4 a = xs[2 * j], b = xs[2 * j + 1];
            s = fmaf(h2f(v.x & 0xffffu), a.x, s);
            s = fmaf(h2f(v.x >> 16), a.y, s);
            s = fmaf(h2f(v.y & 0xffffu), a.z, s);
            s = fmaf(h2f(v.y >> 16), a.w, s);
            s = fmaf(h2f(v.z & 0xffffu), b.x, s);
            s = fmaf(h2f(v.z >> 16), b.y, s);
            s = fmaf(h2f(v.w & 0xffffu), b.z, s);
            s = fmaf(h2f(v.w >> 16), b.w, s);
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
        if (lane == 0) {
            if (add) s += add[r];
            if (table) s += h2f(table[(size_t)max(codes[slot], 0) * cols + r]);
            y[r] = s;
        }
    }
}

// The most candidates a draw keeps.
#define KMAX 64
// The call's numbers (`hyb/drama3.rs`): the main tokens of the last frames
// (-1: none), the draw's temperature, top_p and top_k, the redraw's, and the
// uniform numbers: the main token's, its redraw's, the nine codes'; the main
// token's own top_k (0: none; the first draw's three are then the codes').
#define P_RECENT 0
#define P_DRAW 16
#define P_REDRAW 19
#define P_U 22
#define P_MAIN_K 33

// One draw from the sorted candidates: those whose cumulated probability
// passes top_p left out, but for the first (`drama3::sample`).
__device__ __forceinline__ int draw(const float* __restrict__ v, const int* __restrict__ id, int m, double total, const float* __restrict__ p, float u, int top_k)
{
    const float T = fmaxf(p[0], 1e-5f);
    const int k = min(top_k, m);
    double cum = 0.0, mass = 0.0;
    int kept = 0;
    for (; kept < k; kept++) {
        const double e = exp((double)((v[kept] - v[0]) / T));
        cum += e / total;
        if (kept > 0 && cum > (double)p[1]) break;
        mass += e;
    }
    double r = (double)u * mass;
    for (int i = 0; i < kept; i++) {
        r -= exp((double)((v[i] - v[0]) / T));
        if (r < 0.0) return id[i];
    }
    return id[kept - 1];
}

// A draw from `logits` into codes[slot]. Slot 0 is the main token: index 0 is
// the end of speech (code -1), and a semantic code of the last frames is
// drawn again. One block of 1024 threads.
extern "C" __global__ void d3_pick(const float* __restrict__ logits, int n, const float* __restrict__ P, int* __restrict__ codes, int slot)
{
    __shared__ double red[32];
    __shared__ float v[KMAX];
    __shared__ int id[KMAX];
    __shared__ float vs[KMAX];
    __shared__ int ids[KMAX];
    __shared__ int cnt;
    const int tid = threadIdx.x, B = blockDim.x;
    const int per = (n + B - 1) / B;
    float own[8];
    for (int i = 0; i < 8; i++) own[i] = i < per && tid + i * B < n ? logits[tid + i * B] : -3.4e38f;
    // the largest key that `want` values reach, a bit at a time (floats as
    // integers of the same order)
    const int cap = (int)(slot == 0 ? P[P_MAIN_K] : P[P_DRAW + 2]);
    const int want = min(min(max(cap, slot == 0 ? (int)P[P_REDRAW + 2] : 1), KMAX), n);
    u32 key[8];
    for (int i = 0; i < 8; i++) {
        const u32 b = __float_as_uint(own[i]);
        key[i] = b >> 31 ? ~b : b | 0x80000000u;
    }
    u32 t = 0;
    for (int bit = 31; bit >= 0; bit--) {
        const u32 mid = t | (1u << bit);
        int c = 0;
        for (int i = 0; i < per; i++) c += __syncthreads_count(tid + i * B < n && key[i] >= mid);
        if (c >= want) t = mid;
    }
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int i = 0; i < per; i++) {
        if (tid + i * B < n && key[i] >= t) {
            const int at = atomicAdd(&cnt, 1);
            if (at < KMAX) {
                v[at] = own[i];
                id[at] = tid + i * B;
            }
        }
    }
    __syncthreads();
    const int m = min(cnt, KMAX);
    if (tid < m) {
        int rank = 0;
        for (int j = 0; j < m; j++) rank += v[j] > v[tid] || (v[j] == v[tid] && id[j] < id[tid]);
        vs[rank] = v[tid];
        ids[rank] = id[tid];
    }
    __syncthreads();
    const float top = vs[0];
    double total[2] = {1.0, 1.0};
    for (int d = 0; d < (slot == 0 ? 2 : 1); d++) {
        const float T = fmaxf(P[(d ? P_REDRAW : P_DRAW)], 1e-5f);
        double s = 0.0;
        for (int i = 0; i < per; i++) {
            if (tid + i * B < n) s += exp((double)((own[i] - top) / T));
        }
        total[d] = block_sum(s, red);
    }
    if (slot > 0) {
        if (tid == 0) codes[slot] = draw(vs, ids, m, total[0], P + P_DRAW, P[P_U + 1 + slot], cap);
        return;
    }
    int c = 0;
    if (cap == 0) {
        // the candidates may be all of them, so nothing is sorted: the greatest
        // key above which (it taken in) more than a given mass lies, a bit at
        // a time; first top_p's, then the drawn one among those above it
        const float T = fmaxf(P[P_DRAW], 1e-5f);
        double e[8];
        u32 floor_key = 0, found = 0;
        for (int i = 0; i < per; i++) e[i] = tid + i * B < n ? exp((double)((own[i] - top) / T)) / total[0] : 0.0;
        double over = (double)P[P_DRAW + 1];
        for (int turn = 0; turn < 2; turn++) {
            u32 at = 0;
            for (int bit = 31; bit >= 0; bit--) {
                const u32 mid = at | (1u << bit);
                double s = 0.0;
                for (int i = 0; i < per; i++) s += key[i] >= mid && key[i] > floor_key ? e[i] : 0.0;
                if (block_sum(s, red) > over) at = mid;
            }
            if (turn == 1) {
                found = max(at, floor_key + 1);
                break;
            }
            const u32 b = __float_as_uint(top);
            floor_key = min(at, (b >> 31 ? ~b : b | 0x80000000u) - 1);
            double s = 0.0;
            for (int i = 0; i < per; i++) s += key[i] > floor_key ? e[i] : 0.0;
            over = (double)P[P_U] * block_sum(s, red);
        }
        if (tid == 0) cnt = n - 1;
        __syncthreads();
        for (int i = 0; i < per; i++) {
            if (tid + i * B < n && key[i] == found) atomicMin(&cnt, tid + i * B);
        }
        __syncthreads();
        c = cnt;
    }
    if (tid != 0) return;
    if (cap > 0) c = draw(vs, ids, m, total[0], P + P_DRAW, P[P_U], cap);
    bool again = false;
    for (int i = 0; i < 16; i++) again |= c != 0 && P[P_RECENT + i] == (float)c;
    if (again) c = draw(vs, ids, m, total[1], P + P_REDRAW, P[P_U + 1], (int)P[P_REDRAW + 2]);
    codes[0] = c - 1;
}
