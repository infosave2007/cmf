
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
