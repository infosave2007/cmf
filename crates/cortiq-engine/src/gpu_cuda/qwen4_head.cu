
// ── The vocabulary head in two steps (`gpu_cuda/qwen4/head.rs`) ─────────────────────────────────────────────────────
// A round reads the whole head to find a row's few largest logits. A small copy of it (`q4_sc_*`: blocks of 16 weights
// with a scale each) is read instead, and the rows that come out best are counted again from the q8_2f rows, as a
// database goes over an index and then fetches the records. Appended to `qwen4.cu` after the BF16 helpers of
// `qwen4_fp4.cu`.
#if __CUDA_ARCH__ >= 800
// The 2-bit copy: a word holds 16 weights of a block as +-0.5 or +-1.5 scales. Its bytes: the signs of the even weights,
// their sizes (1: 1.5), the same of the odd ones. Pair p (0..7) as BF16.
__device__ __forceinline__ u32 sc_pair2(u32 w, int p) {
    const u32 m = (w >> (1 + p)) & 0x00800080u;
    return 0x3F003F00u | ((w << (15 - p)) & 0x80008000u) | m | (m >> 1);
}
#define SC2_UNIT (1.0f / 3.0f)   // a scale's code is in thirds of an int8 step: 127 / 1.5 of them fit a byte

// The ids of a scan lie at places: the frequent ones, the first SC_PREFIX, at their own, those after them script by
// script (`place`: a place's id). A scan of `rows` places takes the first SC_PREFIX and, `jump` places on, those of a script.
#define SC_PREFIX 98304
#define SC_AT(r, jump) ((r) < SC_PREFIX ? (r) : (r) + (jump))

// The copy of a q8_2f matrix (its int8 rows, by places; the row scales stay the matrix's, the column field goes to the
// inputs): a thread a block of 16 weights, the scale among eight with the least squared error under the column field.
extern "C" __global__ void q4_sc_pack2(const signed char* __restrict__ W, const float* __restrict__ col, u32* __restrict__ codes,
                                       u8* __restrict__ sc, const u32* __restrict__ place, int rows, int cols)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x + (u64)blockIdx.y * gridDim.x * blockDim.x;
    if (i >= (u64)rows * (cols >> 4)) return;
    const u32 row = (u32)(i / (cols >> 4)), b = (u32)(i % (cols >> 4));
    const signed char* w = W + (u64)place[row] * cols + b * 16;
    const float* cf = col + b * 16;
    float top = 0.0f;
    for (int k = 0; k < 16; k++) top = fmaxf(top, fabsf((float)w[k]));
    float best = 3.0e38f;
    int code = 1;
    for (int s = 0; s < 8; s++) {
        const int c = min(255, max(1, (int)(top * (1.0f - 0.08f * s) / 1.5f / SC2_UNIT + 0.5f)));
        const float h = c * SC2_UNIT;
        float e = 0.0f;
        for (int k = 0; k < 16; k++) {
            const float a = fabsf((float)w[k]), d = (a - (a > h ? 1.5f : 0.5f) * h) * cf[k];
            e += d * d;
        }
        if (e < best) { best = e; code = c; }
    }
    const float h = code * SC2_UNIT;
    u32 o = 0u;
    for (int k = 0; k < 16; k++) {
        const int p = k >> 1, at = (k & 1) * 16;
        if (w[k] < 0) o |= 1u << (at + p);
        if (fabsf((float)w[k]) > h) o |= 1u << (at + 8 + p);
    }
    codes[i] = o;
    sc[i] = (u8)code;
}

// The inputs of a scan: xh [n][cols] = x [n] (rows `xs` apart) times the column field, BF16. Grid (cols / 1024, n), a
// float4 a thread of 256.
extern "C" __global__ void __launch_bounds__(256) q4_sc_x(const float* __restrict__ x, const float* __restrict__ col, uint2* __restrict__ xh,
                                                         int cols, int xs)
{
    const int i = blockIdx.x * 256 + threadIdx.x, n = blockIdx.y;
    const float4 c = 4 * i < cols ? ((const float4*)col)[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    PDL_PRO();
    if (4 * i >= cols) return;
    const float4 v = ((const float4*)(x + (u64)n * xs))[i];
    xh[(u64)n * (cols >> 2) + i] = make_uint2(bf16x2_of(v.x * c.x, v.y * c.y), bf16x2_of(v.z * c.z, v.w * c.w));
}

// y [n][rows] ~ W x of the 2-bit copy over its first `rows` rows (a multiple of 128) for up to eight inputs: a warp 16
// rows, thread (g, t) rows g and g + 8 and the inputs' row g at the columns 256 s + 64 t.. of step s, so that a loaded
// word is a thread's own share of every product. Row r's value lies at place (r % parts) * (rows / parts) + r / parts: a
// part of `q4_df_tk_part` then holds ids from the whole vocabulary, not the frequent ones side by side.
#define SC_D 2
extern "C" __global__ void __launch_bounds__(256) q4_sc_scan2(const uint4* __restrict__ codes, const u32* __restrict__ sc,
                                                             const float* __restrict__ rs, const uint4* __restrict__ xh,
                                                             float* __restrict__ y, int rows, int cols, int n, int parts, int jump)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int r0 = 16 * (8 * blockIdx.x + warp), w4 = cols >> 6, steps = cols >> 8;
    if (r0 >= rows) { PDL_PRO(); return; }
    const int p0 = SC_AT(r0, jump);
    const uint4 *ca = codes + (u64)(p0 + g) * w4 + t, *cb = ca + (u64)8 * w4;
    const u32 *sa = sc + (u64)(p0 + g) * w4 + t, *sb = sa + (u64)8 * w4;
    uint4 wa[SC_D], wb[SC_D];
    u32 ka[SC_D], kb[SC_D];
#pragma unroll
    for (int d = 0; d < SC_D; d++) {
        if (d < steps) { wa[d] = __ldcs(ca + 4 * d); wb[d] = __ldcs(cb + 4 * d); ka[d] = __ldcs(sa + 4 * d); kb[d] = __ldcs(sb + 4 * d); }
    }
    const float fa = rs[p0 + g], fb = rs[p0 + g + 8];
    PDL_PRO();
    const uint4* xp = xh + (u64)min(g, n - 1) * (cols >> 3) + 8 * t;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s0 = 0; s0 < steps; s0 += SC_D) {
#pragma unroll
        for (int d = 0; d < SC_D; d++) {
            const int s = s0 + d;
            if (s >= steps) break;
            const uint4 va = wa[d], vb = wb[d];
            const u32 ha = ka[d], hb = kb[d];
            if (s + SC_D < steps) {
                wa[d] = __ldcs(ca + 4 * (s + SC_D)); wb[d] = __ldcs(cb + 4 * (s + SC_D));
                ka[d] = __ldcs(sa + 4 * (s + SC_D)); kb[d] = __ldcs(sb + 4 * (s + SC_D));
            }
            const u32 a4[4] = {va.x, va.y, va.z, va.w}, b4[4] = {vb.x, vb.y, vb.z, vb.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float ga = (float)((ha >> (8 * q)) & 0xFFu), gb = (float)((hb >> (8 * q)) & 0xFFu);
                const u32 ma = bf16x2_of(ga, ga), mb = bf16x2_of(gb, gb);
                const uint4 x0 = xp[32 * s + 2 * q], x1 = xp[32 * s + 2 * q + 1];
                const u32 xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int i = 0; i < 4; i++)
                    mma_bf16(c, bf16x2_mul(sc_pair2(a4[q], 2 * i), ma), bf16x2_mul(sc_pair2(b4[q], 2 * i), mb),
                             bf16x2_mul(sc_pair2(a4[q], 2 * i + 1), ma), bf16x2_mul(sc_pair2(b4[q], 2 * i + 1), mb), xv[2 * i], xv[2 * i + 1]);
            }
        }
    }
    const int per = rows / parts;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = r0 + g + 8 * h;
        const float f = (h ? fb : fa) * SC2_UNIT;
        float* o = y + (r % parts) * per + r / parts;
        if (2 * t < n) o[(u64)(2 * t) * rows] = c[2 * h] * f;
        if (2 * t + 1 < n) o[(u64)(2 * t + 1) * rows] = c[2 * h + 1] * f;
    }
}

// The best of a part of a scan's row: up to `kp` places and values (cand [rows][parts][2 kp], -1 where there is none), in
// no order: those within the last eighth of a value up to which no more than `kp` come together, counted from the part's
// largest. Grid (parts, rows), 256 threads, at most 4096 values a part.
extern "C" __global__ void __launch_bounds__(256) q4_sc_part(const float* __restrict__ y, int* __restrict__ cand, int rows, int parts, int kp)
{
    __shared__ float mxs[8];
    __shared__ u32 hist[128];
    __shared__ u32 cnt;
    __shared__ int cut;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, per = rows / parts;
    const float NEG = -__int_as_float(0x7f800000);
    const int lo = blockIdx.x * per;
    int* c = cand + ((u64)blockIdx.y * parts + blockIdx.x) * 2 * kp;
    PDL_PRO();
    const float* l = y + (u64)blockIdx.y * rows + lo;
    float v[16], mx = NEG;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        v[j] = tid + 256 * j < per ? l[tid + 256 * j] : NEG;
    }
#pragma unroll
    for (int j = 0; j < 16; j++) mx = fmaxf(mx, v[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) mxs[warp] = mx;
    if (tid < 128) hist[tid] = 0u;
    if (tid == 0) cnt = 0u;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++) mx = fmaxf(mx, mxs[j]);
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const float d = (mx - v[j]) * 8.0f;
        if (d < 128.0f) atomicAdd(&hist[(int)d], 1u);
    }
    __syncthreads();
    if (warp == 0) {
        u32 h[4], s = 0u;
#pragma unroll
        for (int j = 0; j < 4; j++) { h[j] = hist[4 * lane + j]; s += h[j]; }
        u32 p = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const u32 q = __shfl_up_sync(0xffffffffu, p, o); if (lane >= o) p += q; }
        p -= s;
        int last = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) { p += h[j]; if (p <= (u32)kp) last = 4 * lane + j; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) last = max(last, __shfl_xor_sync(0xffffffffu, last, o));
        if (lane == 0) cut = last;
    }
    __syncthreads();
    const float edge = (float)(cut + 1);
#pragma unroll
    for (int j = 0; j < 16; j++) {
        if ((mx - v[j]) * 8.0f < edge) {
            const u32 s = atomicAdd(&cnt, 1u);
            if (s < (u32)kp) { c[s] = lo + tid + 256 * j; c[kp + s] = __float_as_int(v[j]); }
        }
    }
    __syncthreads();
    if (tid < kp && tid >= (int)cnt) { c[tid] = -1; c[kp + tid] = __float_as_int(NEG); }
}

// A row's record of the k largest logits (`q4_df_tk_merge`'s: ids, values, 0) from the candidates `q4_df_tk_part` found in
// a scan (cand [parts][2 kp]: places, scan values): the best of them (up to SC_PICK) are counted from the q8_2f rows. A
// block a row, 256 threads; `per` = rows / parts of the scan.
#define SC_PICK 64
extern "C" __global__ void __launch_bounds__(256) q4_sc_pick(const int* __restrict__ cand, const signed char* __restrict__ W, const float* __restrict__ rs,
                                                            const float* __restrict__ col, const float* __restrict__ x, u32* __restrict__ rec,
                                                            const u32* __restrict__ place, int parts, int kp, int per, int cols, int xs, int k, int jump)
{
    __shared__ u32 hist[256];
    __shared__ float mxs[8];
    __shared__ __align__(16) int ids[SC_PICK];
    __shared__ float val[SC_PICK];
    __shared__ float4 xc[512];
    __shared__ u32 cnt;
    __shared__ int cut;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = blockIdx.x;
    const float NEG = -__int_as_float(0x7f800000);
    float4 cv[2];
#pragma unroll
    for (int j = 0; j < 2; j++) cv[j] = 4 * (tid + 256 * j) < cols ? ((const float4*)col)[tid + 256 * j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    PDL_PRO();
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const float4 v = 4 * (tid + 256 * j) < cols ? ((const float4*)(x + (u64)r * xs))[tid + 256 * j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        xc[tid + 256 * j] = make_float4(v.x * cv[j].x, v.y * cv[j].y, v.z * cv[j].z, v.w * cv[j].w);
    }
    const int* c = cand + (u64)r * parts * 2 * kp;
    const int nc = parts * kp;
    hist[tid] = 0u;
    if (tid < SC_PICK) { ids[tid] = -1; val[tid] = NEG; }
    if (tid == 0) cnt = 0u;
    int at[4];
    float av[4], mx = NEG;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int e = tid + 256 * j, p = e / kp, q = e - p * kp;
        at[j] = e < nc ? c[(u64)p * 2 * kp + q] : -1;
        av[j] = e < nc && at[j] >= 0 ? __int_as_float(c[(u64)p * 2 * kp + kp + q]) : NEG;
        mx = fmaxf(mx, av[j]);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) mxs[warp] = mx;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++) mx = fmaxf(mx, mxs[j]);
    // an eighth of a logit a bin, from the largest down
    int bin[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        bin[j] = at[j] >= 0 ? (int)fminf(255.0f, (mx - av[j]) * 8.0f) : 256;
        if (bin[j] < 256) atomicAdd(&hist[bin[j]], 1u);
    }
    __syncthreads();
    if (warp == 0) {
        // the last bin up to which no more than SC_PICK come together
        u32 h[8], s = 0u;
#pragma unroll
        for (int j = 0; j < 8; j++) { h[j] = hist[8 * lane + j]; s += h[j]; }
        u32 p = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const u32 v = __shfl_up_sync(0xffffffffu, p, o); if (lane >= o) p += v; }
        p -= s;
        int last = -1;
#pragma unroll
        for (int j = 0; j < 8; j++) { p += h[j]; if (p <= SC_PICK) last = 8 * lane + j; }
        for (int o = 16; o > 0; o >>= 1) last = max(last, __shfl_xor_sync(0xffffffffu, last, o));
        if (lane == 0) cut = max(last, 0);
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; j++) {
        if (bin[j] <= cut) {
            const u32 s = atomicAdd(&cnt, 1u);
            // where the scan left it back to the place, and that to the id
            const int r = (at[j] % per) * parts + at[j] / per;
            if (s < SC_PICK) ids[s] = (int)place[SC_AT(r, jump)];
        }
    }
    __syncthreads();
    // a warp eight candidates, a lane four words of 16 weights of each
    {
        uint4 w[8][4];
        float f[8], a[8];
        const int4 i0 = ((const int4*)ids)[2 * warp], i1 = ((const int4*)ids)[2 * warp + 1];
        const int id[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint4* wp = (const uint4*)(W + (u64)max(id[j], 0) * cols) + lane;
            f[j] = rs[max(id[j], 0)];
            a[j] = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; s++) w[j][s] = 16 * (32 * s + lane) < cols ? __ldcs(wp + 32 * s) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const float4* h = xc + 4 * (32 * s + lane);
            const float4 h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float v[16];
                q8_dec16(w[j][s], v);
                a[j] = fmaf(v[0], h0.x, fmaf(v[1], h0.y, fmaf(v[2], h0.z, fmaf(v[3], h0.w, a[j]))));
                a[j] = fmaf(v[4], h1.x, fmaf(v[5], h1.y, fmaf(v[6], h1.z, fmaf(v[7], h1.w, a[j]))));
                a[j] = fmaf(v[8], h2.x, fmaf(v[9], h2.y, fmaf(v[10], h2.z, fmaf(v[11], h2.w, a[j]))));
                a[j] = fmaf(v[12], h3.x, fmaf(v[13], h3.y, fmaf(v[14], h3.z, fmaf(v[15], h3.w, a[j]))));
            }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a[j] += __shfl_xor_sync(0xffffffffu, a[j], o);
            if (lane == 0 && id[j] >= 0) val[8 * warp + j] = a[j] * f[j];
        }
    }
    __syncthreads();
    // a candidate a thread: its place is the number of those before it (the larger value, then the lower id)
    if (tid < SC_PICK) {
        const float v = val[tid];
        const int id = ids[tid];
        int place = 0;
        for (int j = 0; j < SC_PICK; j++) {
            const bool first = ids[j] >= 0 && (id < 0 || val[j] > v || (val[j] == v && ids[j] < id));
            place += first || (id < 0 && ids[j] < 0 && j < tid);
        }
        u32* o = rec + (u64)r * (2 * k + 1);
        if (place < k) { o[place] = (u32)id; o[k + place] = __float_as_uint(v); }
        if (tid == 0) o[2 * k] = 0u;
    }
}
#endif
