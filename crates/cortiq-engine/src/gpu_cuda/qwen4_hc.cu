
// ── The hyper-connections of a prompt chunk: the up product and the fold in one launch ──────────────────────────────
// The mix of n rows is folded[t][d] = sum over the streams s of sigmoid(up[s d] . low[t]) normed[t][s][d] / hc. As a
// GEMM and a fold it writes the n x hc hid logits out and reads them back, with the normed rows beside them in f32:
// 400 MB of traffic for 17 MB of result at 4096 rows, and no cache holds it. Here the logits stay in registers: a block
// makes 64 outputs of four streams for 128 rows on f16 tensor cores, then folds them against the normed rows in f16.
// Appended to `qwen4.cu`.
#if __CUDA_ARCH__ >= 800
// Rows of 64 halves in shared memory, 16-byte pieces exchanged by the row (an ldmatrix meets no bank twice).
__device__ __forceinline__ int hu_at(int row, int col) { return row * 64 + (col ^ ((row & 7) << 3)); }
// lowh [n][lr], up [4 hid][lr], nh [n][4][hid] in f16; folded [n][hid] f32 and fh the same in f16. Grid
// (n / 128, hid / 64), 512 threads, HC_UF_SMEM bytes shared; lr a multiple of 64.
extern "C" __global__ void __launch_bounds__(512) q4_hc_uf(const u16* __restrict__ lowh, const u16* __restrict__ up,
                                                           const u16* __restrict__ nh, float* __restrict__ folded,
                                                           u16* __restrict__ fh, int n, int hid, int lr)
{ PDL_PRO();
    struct Part { u16 a[128 * 64], b[256 * 64]; };
    extern __shared__ __align__(16) unsigned char raw[];
    Part* sp = (Part*)raw;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, lid = lane & 3;
    const int t0 = blockIdx.x * 128, d0 = blockIdx.y * 64, nc = lr >> 6;
    // the warp's 16 rows and 32 outputs (of each stream)
    const int mt = (warp & 7) * 16, dh = (warp >> 3) * 32;
    auto cp = [&](u16* to, const u16* from, bool in) {
        if (in) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(qu_sh(to)), "l"(from));
        else *(uint4*)to = make_uint4(0, 0, 0, 0);
    };
    auto stage = [&](int c) {
        Part& p = sp[c & 1];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int i = tid + 512 * j, r = i >> 3, k = (i & 7) * 8;
            cp(p.a + hu_at(r, k), lowh + (u64)(t0 + r) * lr + c * 64 + k, t0 + r < n);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + 512 * j, r = i >> 3, k = (i & 7) * 8;
            cp(p.b + hu_at(r, k), up + ((u64)(r >> 6) * hid + d0 + (r & 63)) * lr + c * 64 + k, true);
        }
        asm volatile("cp.async.commit_group;");
    };
    auto arrived = [&]() {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    };
    float y[4][4][4];
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
        for (int j = 0; j < 4; j++) y[s][j][0] = y[s][j][1] = y[s][j][2] = y[s][j][3] = 0.0f;
    stage(0);
    for (int c = 0; c < nc; c++) {
        arrived();
        if (c + 1 < nc) stage(c + 1);
        const Part& p = sp[c & 1];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            u32 a[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(qu_sh(p.a + hu_at(mt + (lane & 15), k * 16 + (lane >> 4) * 8))));
#pragma unroll
            for (int s = 0; s < 4; s++)
#pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    u32 b[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                                 : "r"(qu_sh(p.b + hu_at(s * 64 + dh + j * 8 + (lane & 7) + (lane >> 4) * 8, k * 16 + ((lane >> 3) & 1) * 8))));
                    qu_mma(y[s][j], a, b[0], b[1]);
                    qu_mma(y[s][j + 1], a, b[2], b[3]);
                }
        }
    }
    __syncthreads();
    // the normed rows of the block's outputs over the two buffers: [row][stream][64]
    u16* nr = (u16*)raw;
    auto at = [](int t, int s, int d) { return (t * 4 + s) * 64 + (d ^ ((t & 7) << 3)); };
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int i = tid + 512 * j, t = i >> 5, s = (i >> 3) & 3, k = (i & 7) * 8;
        cp(nr + at(t, s, k), nh + ((u64)(t0 + t) * 4 + s) * hid + d0 + k, t0 + t < n);
    }
    asm volatile("cp.async.commit_group;");
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) y[s][j][q] = sigm(y[s][j][q]);
    arrived();
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int t = mt + gid + 8 * h;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int d = dh + j * 8 + lid * 2;
            float f0 = 0.0f, f1 = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const u32 w = *(const u32*)(nr + at(t, s, d));
                f0 += y[s][j][2 * h] * h2f((u16)w);
                f1 += y[s][j][2 * h + 1] * h2f((u16)(w >> 16));
            }
            f0 *= 0.25f;
            f1 *= 0.25f;
            if (t0 + t < n) {
                const u64 o = (u64)(t0 + t) * hid + d0 + d;
                *(float2*)(folded + o) = make_float2(f0, f1);
                *(u32*)(fh + o) = (u32)f2h_sat(f0) | ((u32)f2h_sat(f1) << 16);
            }
        }
    }
}
#else
extern "C" __global__ void q4_hc_uf() {}
#endif

// The norm before a prompt chunk's mix with up to two block outputs still to land: row (t, s) of hyper is taken as
// x + iw[t][s] blk[t] + iw2[t][s] blk2[t] (a null `blk` or `blk2`: without it), stored back only with `store`, and normed into
// f16 as in `q4_grms_inj4`. The state is the largest thing a chunk moves (four streams of f32 rows); the attention's half of a
// layer reads it and leaves it as it is, and the experts' half lands both outputs: the same additions in the same order.
// Grid (n groups, 1), group / 4 threads.
extern "C" __global__ void q4_grms_late(float* __restrict__ x, const float* __restrict__ w, u16* __restrict__ yh, int group, int groups,
                                        double eps, const float* __restrict__ blk, const float* __restrict__ iw,
                                        const float* __restrict__ blk2, const float* __restrict__ iw2, int store)
{
    __shared__ acc64 red[32];
    const u64 b = blockIdx.x;
    const int g = (int)(b % groups);
    const u64 t = b / groups;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5, n4 = group >> 2;
    float4* xr = (float4*)(x + b * group);
    const bool in = tid < n4;
    const float4 wv = in ? ((const float4*)(w + (u64)g * group))[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // without a block to land the launch right before this one may be the state's own writer
    float4 v = in && blk ? xr[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    PDL_PRO();
    if (in && !blk) v = xr[tid];
    auto land = [&](const float* bk, float a) {
        const float4 c = ((const float4*)(bk + t * group))[tid];
        v.x = v.x + a * c.x; v.y = v.y + a * c.y; v.z = v.z + a * c.z; v.w = v.w + a * c.w;
    };
    acc64 ss = D64(0.0);
    if (in) {
        if (blk) land(blk, iw[b]);
        if (blk2) land(blk2, iw2[b]);
        if (store) xr[tid] = v;
        ss = (acc64)v.x * (acc64)v.x + (acc64)v.y * (acc64)v.y + (acc64)v.z * (acc64)v.z + (acc64)v.w * (acc64)v.w;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        acc64 r = lane < NW ? red[lane] : D64(0.0);
        for (int o = 16; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
        if (lane == 0) red[0] = r;
    }
    __syncthreads();
    const float inv = (float)(D64(1.0) / SQRT64(red[0] / (acc64)group + ((acc64)eps)));
    if (in) {
        const u32 lo = (u32)f2h_sat(v.x * inv * (1.0f + wv.x)) | ((u32)f2h_sat(v.y * inv * (1.0f + wv.y)) << 16);
        const u32 hi = (u32)f2h_sat(v.z * inv * (1.0f + wv.z)) | ((u32)f2h_sat(v.w * inv * (1.0f + wv.w)) << 16);
        ((uint2*)yh)[b * n4 + tid] = make_uint2(lo, hi);
    }
}

// blk [n][hid] = the places' rows of `part` (f16 [places][hid]) under their weights, as `q4_exp_sum` (K up to 12 places a
// token), four values a thread: the f16 places of a prompt chunk are half the traffic.
extern "C" __global__ void q4_exp_sumh(const int* __restrict__ ref, const u16* __restrict__ part, const float* __restrict__ wts,
                                       const float* __restrict__ logits, float* __restrict__ blk, int n, int K, int topk, int hid,
                                       int R, int gcol)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 t = i / (hid >> 2), r = i - t * (hid >> 2);
    if (t >= (u64)n) return;
    int p[12];
    ushort4 v[12];
#pragma unroll
    for (int k = 0; k < 12; k++) p[k] = k < K ? ref[t * K + k] : -1;
#pragma unroll
    for (int k = 0; k < 12; k++)
        if (p[k] >= 0) v[k] = ((const ushort4*)(part + (u64)p[k] * hid))[r];
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < 12; k++) {
        if (p[k] < 0) continue;
        const float w = k < topk ? wts[t * topk + k] : (gcol < 0 ? 1.0f : sigm(logits[t * R + gcol]));
        a.x += w * h2f(v[k].x); a.y += w * h2f(v[k].y); a.z += w * h2f(v[k].z); a.w += w * h2f(v[k].w);
    }
    ((float4*)(blk + t * hid))[r] = a;
}

// A prompt chunk's picks [n][topk] into the units of the grouped experts, on the card (every expert in its slot): counted
// (`q4_xg_count`), planned (`q4_xg_plan`), the rows given out (`q4_xg_put`). Units as the host lays them for `q4_xf_gu*`: slot,
// first row, rows (`ur` at most); the shared expert's `nsh` first, whose rows are 0 .. n - 1, then the routed ones, most rows
// first; the ones left of `umax` are empty. rt: a row's token, rk: its place t kk + k, ref: a place's output row. The order of
// an expert's rows is as they come: a row's values do not depend on its neighbours. cnt [2][ne]: the counts, zero between two
// layers, then where an expert's next row goes. ne <= 1024.
extern "C" __global__ void __launch_bounds__(256) q4_xg_count(const int* __restrict__ picks, u32* __restrict__ cnt, int np, int ne)
{
    __shared__ u32 h[1024];
    const int tid = threadIdx.x;
#pragma unroll
    for (int e = tid; e < 1024; e += 256) h[e] = 0u;
    PDL_PRO();
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const int at = 4096 * (int)blockIdx.x + 256 * j + tid;
        const int e = at < np ? picks[at] : -1;
        if ((u32)e < (u32)ne) atomicAdd(&h[e], 1u);
    }
    __syncthreads();
    for (int e = tid; e < ne; e += 256) if (h[e]) atomicAdd(&cnt[e], h[e]);
}
extern "C" __global__ void __launch_bounds__(256) q4_xg_plan(u32* __restrict__ cnt, const unsigned long long* __restrict__ tbl,
                                                             unsigned long long shared, int4* __restrict__ units, int n, int ne, int ur,
                                                             int nsh, int umax)
{
    __shared__ int c[1024];
    __shared__ int total;
    const int tid = threadIdx.x;
    PDL_PRO();
    for (int e = tid; e < ne; e += 256) { c[e] = (int)cnt[e]; cnt[e] = 0u; }
    if (tid == 0) total = nsh;
    __syncthreads();
    for (int i = tid; i < nsh; i += 256) units[i] = make_int4((int)(u32)shared, (int)(u32)(shared >> 32), i * ur, min(ur, n - i * ur));
    int own = 0;
    for (int e = tid; e < ne; e += 256) {
        const int ce = c[e];
        int row = nsh ? n : 0, at = nsh;
        for (int x = 0; x < ne; x++)
            if (c[x] > ce || (c[x] == ce && x < e)) { row += c[x]; at += (c[x] + ur - 1) / ur; }
        cnt[ne + e] = (u32)row;
        const unsigned long long sl = tbl[e];
        for (int k = 0; k * ur < ce; k++, own++)
            units[at + k] = make_int4((int)(u32)sl, (int)(u32)(sl >> 32), row + k * ur, min(ur, ce - k * ur));
    }
    if (own) atomicAdd(&total, own);
    __syncthreads();
    for (int i = tid; i < umax; i += 256) if (i >= total) units[i] = make_int4(0, 0, 0, 0);
}
extern "C" __global__ void q4_xg_put(const int* __restrict__ picks, u32* __restrict__ next, int* __restrict__ rt, int* __restrict__ rk,
                                     int* __restrict__ ref, int n, int topk, int kk, int ne)
{ PDL_PRO();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * kk) return;
    const int t = i / kk, k = i - t * kk;
    int at = t;
    if (k < topk) {
        const int e = picks[t * topk + k];
        if ((u32)e >= (u32)ne) { ref[i] = -1; return; }
        at = (int)atomicAdd(&next[e], 1u);
    }
    rt[at] = t;
    rk[at] = i;
    ref[i] = i;
}
