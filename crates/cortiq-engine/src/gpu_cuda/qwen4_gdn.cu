// ── The gated delta rule of a prompt chunk, GDN_B tokens a step ─────────────────────────────────────────────────────
// `q4_gdn_scan_p` goes a token a step: n dependent steps, each waiting out the latency of two dot products. Over a run
// of B tokens the rule has a closed form. With the token's decay g, gain b, unit key k, query q, value v, the state S
// before the run and
//   G[t] = g[0] .. g[t],  R[t][s] = g[s + 1] .. g[t],  L[t][s] = b[t] R[t][s] (k[t] . k[s])  for s < t,
// the deltas d and the outputs of the run are
//   d = (I + L)^-1 diag(b) (v - diag(G) K S),   o = diag(G) Q S + N d,   N[t][s] = R[t][s] (q[t] . k[s])  for s <= t,
// and the state after it is  G[B - 1] S + K^T diag(R[B - 1][s]) d.  The B x B matrices do not depend on the state, so
// `q4_gdn_ctl` makes those of every run at once; `q4_gdn_blk` then walks the runs, n / B dependent steps. f32
// throughout, the same sums as the token scan in another order. Sixteen tokens a step is the choice of NInfer
// (Apache-2.0) and of Basalt (MIT), which adapts it; the kernels are written here. Appended to `qwen4.cu`.
#define GDN_B 16
#define GDN_CTL (2 * GDN_B * GDN_B + 2 * GDN_B)

// ctl [run][nv][GDN_CTL] = (I + L)^-1 diag(b), N, G, R[B - 1][.]. Grid (runs, nk), 256 threads: thread (t, s) of B x B.
// A token past n counts as g = 1, b = 0 and zero rows: it changes nothing.
// With `kqh` the matrices go out for `q4_gdn_tc` instead: a run and value head's GDN_CTLH bytes are the first two in f16
// (a row a token) and the last two in f32, and the keys and queries are copied to kqh [token][nk][key 128, query 128] in
// f16, the rows past n as zeros.
#define GDN_CTLH (2 * GDN_B * GDN_B * 2 + 2 * GDN_B * 4)
extern "C" __global__ void q4_gdn_ctl(const float* __restrict__ cq, const float* __restrict__ gb, float* __restrict__ ctl,
                                      int n, int c_dim, int nv, int nk, u16* __restrict__ kqh)
{ PDL_PRO();
    __shared__ float4 ks[GDN_B][32], qs[GDN_B][32];
    __shared__ float kk[GDN_B * GDN_B], qk[GDN_B * GDN_B], lm[GDN_B * GDN_B], gv[GDN_B], bv[GDN_B];
    const int tid = threadIdx.x, t = tid / GDN_B, s = tid % GDN_B, ko = blockIdx.y, vh = nv / nk;
    const int t0 = blockIdx.x * GDN_B, kd = nk * 128;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int i = tid + 256 * j, r = i >> 5, c = i & 31;
        const bool in = t0 + r < n;
        const float* row = cq + (u64)(t0 + r) * c_dim + (u64)ko * 128;
        qs[r][c] = in ? ((const float4*)row)[c] : zero;
        ks[r][c] = in ? ((const float4*)(row + kd))[c] : zero;
        if (kqh) {
            ushort4* to = (ushort4*)(kqh + ((u64)(t0 + r) * nk + ko) * 256);
            const float4 x = ks[r][c], y = qs[r][c];
            to[c] = make_ushort4(f2h_sat(x.x), f2h_sat(x.y), f2h_sat(x.z), f2h_sat(x.w));
            to[32 + c] = make_ushort4(f2h_sat(y.x), f2h_sat(y.y), f2h_sat(y.z), f2h_sat(y.w));
        }
    }
    __syncthreads();
    float a = 0.0f, b = 0.0f;
    if (s <= t) {
        for (int c = 0; c < 32; c++) {
            const float4 x = ks[s][c], y = ks[t][c], z = qs[t][c];
            a += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
            b += x.x * z.x + x.y * z.y + x.z * z.z + x.w * z.w;
        }
    }
    kk[tid] = a;
    qk[tid] = b;
    for (int j = 0; j < vh; j++) {
        const int h = ko * vh + j;
        if (tid < GDN_B) {
            const bool in = t0 + tid < n;
            gv[tid] = in ? gb[(u64)(t0 + tid) * 2 * nv + h] : 1.0f;
            bv[tid] = in ? gb[(u64)(t0 + tid) * 2 * nv + nv + h] : 0.0f;
        }
        __syncthreads();
        const u64 at = (u64)blockIdx.x * nv + h;
        float* out = ctl + at * GDN_CTL;
        u16* outh = (u16*)((u8*)ctl + at * GDN_CTLH);
        float* outg = kqh ? (float*)(outh + 2 * GDN_B * GDN_B) : out + 2 * GDN_B * GDN_B;
        float r = 1.0f;
        for (int u = s + 1; u <= t; u++) r *= gv[u];
        const float nts = s <= t ? r * qk[tid] : 0.0f;
        if (kqh) outh[GDN_B * GDN_B + tid] = f2h_sat(nts); else out[GDN_B * GDN_B + tid] = nts;
        lm[tid] = s < t ? bv[t] * r * kk[tid] : 0.0f;
        if (tid < GDN_B) {
            float g = 1.0f, e = 1.0f;
            for (int u = 0; u <= tid; u++) g *= gv[u];
            for (int u = tid + 1; u < GDN_B; u++) e *= gv[u];
            outg[tid] = g;
            outg[GDN_B + tid] = e;
        }
        __syncthreads();
        // column tid of the inverse, by forward substitution
        if (tid < GDN_B) {
            float x[GDN_B];
#pragma unroll
            for (int i = 0; i < GDN_B; i++) {
                float w = i == tid ? bv[tid] : 0.0f;
#pragma unroll
                for (int m = 0; m < i; m++) w -= lm[i * GDN_B + m] * x[m];
                x[i] = w;
                if (kqh) outh[i * GDN_B + tid] = f2h_sat(w); else out[i * GDN_B + tid] = w;
            }
        }
        __syncthreads();
    }
}

// The sums of r[0..16) over a warp, r[lane & 15] of them left in every lane: halves are swapped and added, so a value
// crosses lanes about once instead of five times.
__device__ __forceinline__ float gdn_fold16(float* r, int lane) {
#pragma unroll
    for (int m = 8; m > 0; m >>= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int i = 0; i < m; i++) {
            const float keep = hi ? r[i + m] : r[i], send = hi ? r[i] : r[i + m];
            r[i] = keep + __shfl_xor_sync(0xffffffffu, send, m);
        }
    }
    return r[0] + __shfl_xor_sync(0xffffffffu, r[0], 16);
}

#define GDN_CW 2
// The runs in their order. Grid (nv, dv / 32), 512 threads: warp w has the value columns 2 w and 2 w + 1 of the block's
// 32, lane l the state's key rows 4 l .. 4 l + 3 of them, in registers. The next run's keys, queries and control are
// asked for before a run is computed and land in the other half of the shared memory after it: one barrier a run.
extern "C" __global__ void __launch_bounds__(512) q4_gdn_blk(const float* __restrict__ cq, const float* __restrict__ ctl,
                                                             const float* S, float* So, float* __restrict__ o, int n,
                                                             int c_dim, int nv, int nk, int dv)
{ PDL_PRO();
    __shared__ float4 kq[2][2 * GDN_B][32];       // the keys of a run, then its queries
    __shared__ float4 ct[2][GDN_CTL / 4];
    __shared__ float4 ex[16][GDN_CW][3][GDN_B / 4]; // a warp's residuals, deltas, deltas times R[B - 1]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, h = blockIdx.x, t = lane & (GDN_B - 1);
    const int kd = nk * 128, ko = h / (nv / nk), dj = blockIdx.y * 32 + warp * GDN_CW, runs = (n + GDN_B - 1) / GDN_B;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const u64 vo = (u64)2 * kd + (u64)h * dv + dj, so = (u64)h * 128 * dv + dj;
    float st[GDN_CW][4];
#pragma unroll
    for (int c = 0; c < GDN_CW; c++)
#pragma unroll
        for (int k = 0; k < 4; k++) st[c][k] = S[so + (u64)(lane * 4 + k) * dv + c];
    float4 nx[2], nc = zero;
    float nvl[GDN_CW], v[GDN_CW];
    for (int b = -1; b < runs; b++) {
        // the run after this one
        const int t1 = (b + 1) * GDN_B;
        if (b + 1 < runs) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int i = tid + 512 * j, r = i >> 5, tr = t1 + (r & (GDN_B - 1));
                // the keys lie after the queries in a row
                nx[j] = tr < n ? ((const float4*)(cq + (u64)tr * c_dim + (r < GDN_B ? kd : 0) + (u64)ko * 128))[i & 31] : zero;
            }
            if (tid < GDN_CTL / 4) nc = ((const float4*)(ctl + ((u64)(b + 1) * nv + h) * GDN_CTL))[tid];
#pragma unroll
            for (int c = 0; c < GDN_CW; c++) nvl[c] = lane < GDN_B && t1 + t < n ? cq[(u64)(t1 + t) * c_dim + vo + c] : 0.0f;
        }
        if (b >= 0) {
            const int at = b & 1, t0 = b * GDN_B;
            const float* cf = (const float*)ct[at];
            const float gt = cf[2 * GDN_B * GDN_B + t], ge = cf[2 * GDN_B * GDN_B + GDN_B + t], gl = cf[2 * GDN_B * GDN_B + GDN_B - 1];
            float ks[GDN_CW], qs[GDN_CW];
#pragma unroll
            for (int part = 0; part < 2; part++) {
                float r[GDN_CW][GDN_B];
#pragma unroll
                for (int i = 0; i < GDN_B; i++) {
                    const float4 x = kq[at][part * GDN_B + i][lane];
#pragma unroll
                    for (int c = 0; c < GDN_CW; c++) r[c][i] = x.x * st[c][0] + x.y * st[c][1] + x.z * st[c][2] + x.w * st[c][3];
                }
#pragma unroll
                for (int c = 0; c < GDN_CW; c++) (part ? qs : ks)[c] = gdn_fold16(r[c], lane);
            }
            if (lane < GDN_B) {
#pragma unroll
                for (int c = 0; c < GDN_CW; c++) ((float*)ex[warp][c][0])[t] = v[c] - gt * ks[c];
            }
            __syncwarp();
            if (lane < GDN_B) {
                float d[GDN_CW];
#pragma unroll
                for (int c = 0; c < GDN_CW; c++) d[c] = 0.0f;
#pragma unroll
                for (int i = 0; i < GDN_B / 4; i++) {
                    const float4 m = ct[at][t * (GDN_B / 4) + i];
#pragma unroll
                    for (int c = 0; c < GDN_CW; c++) {
                        const float4 e = ex[warp][c][0][i];
                        d[c] += m.x * e.x + m.y * e.y + m.z * e.z + m.w * e.w;
                    }
                }
#pragma unroll
                for (int c = 0; c < GDN_CW; c++) {
                    ((float*)ex[warp][c][1])[t] = d[c];
                    ((float*)ex[warp][c][2])[t] = d[c] * ge;
                }
            }
            __syncwarp();
            if (lane < GDN_B && t0 + t < n) {
#pragma unroll
                for (int c = 0; c < GDN_CW; c++) qs[c] *= gt;
#pragma unroll
                for (int i = 0; i < GDN_B / 4; i++) {
                    const float4 m = ct[at][GDN_B * GDN_B / 4 + t * (GDN_B / 4) + i];
#pragma unroll
                    for (int c = 0; c < GDN_CW; c++) {
                        const float4 d = ex[warp][c][1][i];
                        qs[c] += m.x * d.x + m.y * d.y + m.z * d.z + m.w * d.w;
                    }
                }
#pragma unroll
                for (int c = 0; c < GDN_CW; c++) o[(u64)(t0 + t) * nv * dv + (u64)h * dv + dj + c] = qs[c];
            }
            float up[GDN_CW][GDN_B];
#pragma unroll
            for (int c = 0; c < GDN_CW; c++) {
#pragma unroll
                for (int i = 0; i < GDN_B / 4; i++) {
                    const float4 d = ex[warp][c][2][i];
                    up[c][4 * i] = d.x; up[c][4 * i + 1] = d.y; up[c][4 * i + 2] = d.z; up[c][4 * i + 3] = d.w;
                }
#pragma unroll
                for (int k = 0; k < 4; k++) st[c][k] *= gl;
            }
#pragma unroll
            for (int i = 0; i < GDN_B; i++) {
                const float4 x = kq[at][i][lane];
#pragma unroll
                for (int c = 0; c < GDN_CW; c++) {
                    st[c][0] = fmaf(x.x, up[c][i], st[c][0]);
                    st[c][1] = fmaf(x.y, up[c][i], st[c][1]);
                    st[c][2] = fmaf(x.z, up[c][i], st[c][2]);
                    st[c][3] = fmaf(x.w, up[c][i], st[c][3]);
                }
            }
        }
        if (b + 1 < runs) {
            const int to = (b + 1) & 1;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int i = tid + 512 * j;
                kq[to][i >> 5][i & 31] = nx[j];
            }
            if (tid < GDN_CTL / 4) ct[to][tid] = nc;
#pragma unroll
            for (int c = 0; c < GDN_CW; c++) v[c] = nvl[c];
            __syncthreads();
        }
    }
#pragma unroll
    for (int c = 0; c < GDN_CW; c++)
#pragma unroll
        for (int k = 0; k < 4; k++) So[so + (u64)(lane * 4 + k) * dv + c] = st[c][k];
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ u32 gt_sh(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void gt_mma(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 gt_pack(float lo, float hi) { return (u32)f2h_sat(lo) | ((u32)f2h_sat(hi) << 16); }
// The A operand of a 16 x 16 tile from the two accumulators (x: its columns 0-7, y: 8-15) that hold it.
__device__ __forceinline__ void gt_frag(u32* a, const float* x, const float* y) {
    a[0] = gt_pack(x[0], x[1]); a[1] = gt_pack(x[2], x[3]);
    a[2] = gt_pack(y[0], y[1]); a[3] = gt_pack(y[2], y[3]);
}
// Rows of 128 halves, 16-byte pieces exchanged by the row: an ldmatrix meets no bank twice.
__device__ __forceinline__ int gt_at(int row, int col) { return row * 128 + (col ^ ((row & 7) << 3)); }

#define GDN_RING 4
struct GdnRun { u16 kq[2 * GDN_B * 128], mn[2 * GDN_B * GDN_B]; float g[2 * GDN_B]; };
// `q4_gdn_blk` on f16 tensor cores. A warp has 16 value columns of a head's state, transposed, as the accumulators of the
// update's products: what the update leaves in a lane's registers is, rounded to f16, that lane's share of the next
// run's left operand, so the state never moves. A run is
//   X = S^T K^T, Y = S^T Q^T;  D^T = (V^T - X diag(G)) ((I + L)^-1 diag(b))^T;  o^T = Y diag(G) + D^T N^T;
//   S^T = G[B - 1] S^T + D^T diag(R[B - 1]) K.
// The state and the sums stay f32. Keys, queries and control come from `q4_gdn_ctl` (kqh, ctl), GDN_RING - 1 runs ahead.
// Grid (nv, dv / 16 over the warps of a block), 64 .. 256 threads.
extern "C" __global__ void __launch_bounds__(256) q4_gdn_tc(const float* __restrict__ cq, const u16* __restrict__ kqh,
                                                            const u8* __restrict__ ctl, const float* S, float* So,
                                                            float* __restrict__ o, int n, int c_dim, int nv, int nk, int dv)
{ PDL_PRO();
    __shared__ __align__(16) GdnRun ring[GDN_RING];
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, lid = lane & 3;
    const int h = blockIdx.x, ko = h / (nv / nk), runs = (n + GDN_B - 1) / GDN_B;
    const int dj = blockIdx.y * (T >> 1) + warp * 16 + gid;
    const u64 vo = (u64)2 * nk * 128 + (u64)h * dv + dj;
    // the state: tile i holds key rows 8 i .. 8 i + 7, a lane's values (dj, 2 lid), (dj, 2 lid + 1), (dj + 8, ..) x 2
    float st[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) st[i][q] = S[((u64)h * 128 + 8 * i + 2 * lid + (q & 1)) * dv + dj + 8 * (q >> 1)];
    auto stage = [&](int b) {
        if (b < runs) {
            GdnRun& r = ring[b % GDN_RING];
            for (int i = tid; i < 2 * GDN_B * 16; i += T) {
                const int row = i >> 4, c = (i & 15) * 8;
                const u16* from = kqh + ((u64)(b * GDN_B + (row % GDN_B)) * nk + ko) * 256 + (row < GDN_B ? 0 : 128) + c;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(gt_sh(r.kq + gt_at(row, c))), "l"(from));
            }
            const u8* cf = ctl + ((u64)b * nv + h) * GDN_CTLH;
            for (int i = tid; i < GDN_CTLH / 16; i += T)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(gt_sh((u8*)r.mn + i * 16)), "l"(cf + i * 16));
        }
        asm volatile("cp.async.commit_group;");
    };
    float v[GDN_B / 8][4], vn[GDN_B / 8][4];
    auto values = [&](int b) {
#pragma unroll
        for (int i = 0; i < GDN_B / 8; i++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int t = b * GDN_B + 8 * i + 2 * lid + (q & 1);
                vn[i][q] = t < n ? cq[(u64)t * c_dim + vo + 8 * (q >> 1)] : 0.0f;
            }
    };
    values(0);
#pragma unroll
    for (int b = 0; b < GDN_RING - 1; b++) stage(b);
    for (int b = 0; b < runs; b++) {
        asm volatile("cp.async.wait_group %0;" ::"n"(GDN_RING - 2) : "memory");
        // this run has landed, and every warp is done with the one before: its place takes the run GDN_RING - 1 ahead
        __syncthreads();
        stage(b + GDN_RING - 1);
#pragma unroll
        for (int i = 0; i < GDN_B / 8; i++)
#pragma unroll
            for (int q = 0; q < 4; q++) v[i][q] = vn[i][q];
        if (b + 1 < runs) values(b + 1);
        const GdnRun& r = ring[b % GDN_RING];
        float x[2][GDN_B / 8][4];
#pragma unroll
        for (int p = 0; p < 2; p++)
#pragma unroll
            for (int i = 0; i < GDN_B / 8; i++) x[p][i][0] = x[p][i][1] = x[p][i][2] = x[p][i][3] = 0.0f;
        const int tk = (lane & 7) + (lane >> 4) * 8, kc = ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            u32 a[4];
            gt_frag(a, st[2 * j], st[2 * j + 1]);
#pragma unroll
            for (int p = 0; p < 2; p++)
#pragma unroll
                for (int i = 0; i < GDN_B / 8; i += 2) {
                    u32 k[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(k[0]), "=r"(k[1]), "=r"(k[2]), "=r"(k[3])
                                 : "r"(gt_sh(r.kq + gt_at(p * GDN_B + 8 * i + tk, j * 16 + kc))));
                    gt_mma(x[p][i], a, k[0], k[1]);
                    gt_mma(x[p][i + 1], a, k[2], k[3]);
                }
        }
        float d[GDN_B / 8][4];
#pragma unroll
        for (int i = 0; i < GDN_B / 8; i++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float g = r.g[8 * i + 2 * lid + (q & 1)];
                v[i][q] -= g * x[0][i][q];
                x[1][i][q] *= g;
                d[i][q] = 0.0f;
            }
        // the two small products: the residuals through the inverse, the deltas into the outputs
#pragma unroll
        for (int p = 0; p < 2; p++)
#pragma unroll
            for (int j = 0; j < GDN_B / 16; j++) {
                u32 a[4];
                if (p) gt_frag(a, d[2 * j], d[2 * j + 1]); else gt_frag(a, v[2 * j], v[2 * j + 1]);
#pragma unroll
                for (int i = 0; i < GDN_B / 8; i += 2) {
                    u32 m[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(m[0]), "=r"(m[1]), "=r"(m[2]), "=r"(m[3])
                                 : "r"(gt_sh(r.mn + (p * GDN_B + 8 * i + tk) * GDN_B + j * 16 + kc)));
                    gt_mma(p ? x[1][i] : d[i], a, m[0], m[1]);
                    gt_mma(p ? x[1][i + 1] : d[i + 1], a, m[2], m[3]);
                }
            }
#pragma unroll
        for (int i = 0; i < GDN_B / 8; i++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int t = b * GDN_B + 8 * i + 2 * lid + (q & 1);
                if (t < n) o[((u64)t * nv + h) * dv + dj + 8 * (q >> 1)] = x[1][i][q];
                d[i][q] *= r.g[GDN_B + 8 * i + 2 * lid + (q & 1)];
            }
        const float gl = r.g[GDN_B - 1];
#pragma unroll
        for (int i = 0; i < 16; i++)
#pragma unroll
            for (int q = 0; q < 4; q++) st[i][q] *= gl;
#pragma unroll
        for (int j = 0; j < GDN_B / 16; j++) {
            u32 a[4];
            gt_frag(a, d[2 * j], d[2 * j + 1]);
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                u32 k[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(k[0]), "=r"(k[1]), "=r"(k[2]), "=r"(k[3])
                             : "r"(gt_sh(r.kq + gt_at(j * 16 + (lane & 15), 8 * i + (lane >> 4) * 8))));
                gt_mma(st[i], a, k[0], k[1]);
                gt_mma(st[i + 1], a, k[2], k[3]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
    for (int i = 0; i < 16; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) So[((u64)h * 128 + 8 * i + 2 * lid + (q & 1)) * dv + dj + 8 * (q >> 1)] = st[i][q];
}
#elif __CUDA_ARCH__ == 700
// Volta (sm_70) f16 tensor core GDN scan (`m8n8k4`).
// A warp computes 16 value columns of one head's state S[128][16] (transposed).
// The 4 quadpairs split the 128 key dimension into 4 slices of 32 keys each,
// keeping the state in f32 registers across the entire prompt chunk.
#define GDN70_ROW(lane, i) ((((lane) & 1) | (((lane) >> 4) << 2)) + (((i) & 2) ? 2 : 0))
#define GDN70_COL(lane, i) (((lane) & 2) + ((i) & 1) + (((i) & 4) ? 4 : 0))
__device__ __forceinline__ u32 gdn70_f2h2(float lo, float hi) { return (u32)f2h_sat(lo) | ((u32)f2h_sat(hi) << 16); }
__device__ __forceinline__ void gdn70_mma84(float* c, u32 a0, u32 a1, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(256) q4_gdn_tc(const float* __restrict__ cq, const u16* __restrict__ kqh,
                                                            const u8* __restrict__ ctl, const float* S, float* So,
                                                            float* __restrict__ o, int n, int c_dim, int nv, int nk, int dv)
{
    __shared__ __align__(16) u16 sh_kq[2 * GDN_B][136];   // [0..15]: K, [16..31]: Q
    __shared__ __align__(16) u16 sh_mn[2 * GDN_B][24];    // [0..15]: M, [16..31]: N (48 B stride: 16 B aligned)
    __shared__ __align__(16) float sh_g[2 * GDN_B];       // [0..15]: G, [16..31]: R[B-1]
    // Shared staging for state fragments and tiny 16x16 intermediates (max 4 warps = 128 threads, or 2 warps = 64).
    // Layout: [warp][qp][16 val][36 key] (u16) — wait: to fit 4 warps in 48 KB SMEM, stage one vtile (8 val) at a time!
    // One vtile of 8 val x 32 key per qp per warp: 4 warps x 4 qp x 8 x 36 x 2 B = 9,216 B!
    // Even for 8 warps (256 threads), 8 x 4 x 8 x 36 x 2 B = 18,432 B -> total ~29 KB (fits easily in 48 KB SMEM).
    __shared__ __align__(16) u16 sh_st[8][4][8][36];
    __shared__ __align__(16) u16 sh_d[8][16][20];

    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5;
    const int qp = (lane >> 2) & 3;
    const int q = (lane & 3) | ((lane >> 4) << 2);
    const int h = blockIdx.x, ko = h / (nv / nk), runs = (n + GDN_B - 1) / GDN_B;
    const int dj = blockIdx.y * (T >> 1) + warp * 16;
    const int k0 = qp * 32;
    const u64 vo = (u64)2 * nk * 128 + (u64)h * dv + dj;

    // Each quadpair holds 2 value tiles (8 each = 16) x 4 key tiles (8 each = 32) in f32 registers.
    float st[2][4][8];
#pragma unroll
    for (int vt = 0; vt < 2; vt++) {
#pragma unroll
        for (int kt = 0; kt < 4; kt++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int rr = vt * 8 + GDN70_ROW(lane, i);
                const int kk = k0 + kt * 8 + GDN70_COL(lane, i);
                st[vt][kt][i] = S[((u64)h * 128 + kk) * dv + dj + rr];
            }
        }
    }

    for (int b = 0; b < runs; b++) {
        const int t0 = b * GDN_B;
        // Stage K, Q (f16) and control (M, N f16; G, R f32) into shared memory.
        for (int i = tid; i < 2 * GDN_B * 16; i += T) {
            const int row = i >> 4, c = (i & 15) * 8;
            const u16* from = kqh + ((u64)(t0 + (row & 15)) * nk + ko) * 256 + (row < 16 ? 0 : 128) + c;
            *(uint4*)&sh_kq[row][c] = *(const uint4*)from;
        }
        const u8* cf = ctl + ((u64)b * nv + h) * GDN_CTLH;
        for (int i = tid; i < 2 * GDN_B * 2; i += T) {
            const int row = i >> 1, c = (i & 1) * 8;
            *(uint4*)&sh_mn[row][c] = *(const uint4*)(cf + (row * 16 + c) * 2);
        }
        if (tid < 2 * GDN_B) {
            sh_g[tid] = ((const float*)(cf + 2 * GDN_B * GDN_B * 2))[tid];
        }
        __syncthreads();

        // Step 1: X = S^T K^T, Y = S^T Q^T (split K=128 across 4 quadpairs -> 32 keys each).
        float x[2][2][8], y[2][2][8];
#pragma unroll
        for (int vt = 0; vt < 2; vt++) {
            // Stage this vtile's f16 state slice for the quadpair (no warp barrier needed: same warp!).
#pragma unroll
            for (int kt = 0; kt < 4; kt++) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    sh_st[warp][qp][GDN70_ROW(lane, i)][kt * 8 + GDN70_COL(lane, i)] = f2h_sat(st[vt][kt][i]);
                }
            }
            __syncwarp();
#pragma unroll
            for (int tt = 0; tt < 2; tt++) {
#pragma unroll
                for (int i = 0; i < 8; i++) { x[vt][tt][i] = 0.0f; y[vt][tt][i] = 0.0f; }
            }
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                const uint2 av = *(const uint2*)&sh_st[warp][qp][q][ks * 4];
                const u32 a0 = av.x, a1 = av.y;
#pragma unroll
                for (int tt = 0; tt < 2; tt++) {
                    const uint2 kv = *(const uint2*)&sh_kq[tt * 8 + q][k0 + ks * 4];
                    const uint2 qv = *(const uint2*)&sh_kq[16 + tt * 8 + q][k0 + ks * 4];
                    gdn70_mma84(x[vt][tt], a0, a1, kv.x, kv.y);
                    gdn70_mma84(y[vt][tt], a0, a1, qv.x, qv.y);
                }
            }
            __syncwarp();
        }
        // Reduce X and Y across quadpairs (lanes separated by 4 and 8).
#pragma unroll
        for (int vt = 0; vt < 2; vt++) {
#pragma unroll
            for (int tt = 0; tt < 2; tt++) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    float xv = x[vt][tt][i], yv = y[vt][tt][i];
                    xv += __shfl_xor_sync(0xffffffffu, xv, 4);
                    xv += __shfl_xor_sync(0xffffffffu, xv, 8);
                    yv += __shfl_xor_sync(0xffffffffu, yv, 4);
                    yv += __shfl_xor_sync(0xffffffffu, yv, 8);
                    x[vt][tt][i] = xv;
                    y[vt][tt][i] = yv;
                }
            }
        }

        // Step 2: sh_d = f16(V^T - X * diag(G)), Y *= diag(G).
        if (qp == 0) {
#pragma unroll
            for (int vt = 0; vt < 2; vt++) {
#pragma unroll
                for (int tt = 0; tt < 2; tt++) {
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const int rr = vt * 8 + GDN70_ROW(lane, i);
                        const int tc = tt * 8 + GDN70_COL(lane, i);
                        const float g = sh_g[tc];
                        const float vv = (t0 + tc < n) ? cq[(u64)(t0 + tc) * c_dim + vo + rr] : 0.0f;
                        sh_d[warp][rr][tc] = f2h_sat(vv - g * x[vt][tt][i]);
                        y[vt][tt][i] *= g;
                    }
                }
            }
        }
        __syncwarp();

        // Step 3: D^T = (V^T - X G) M^T (4 quadpairs split K=16 -> 1 mma step per quadpair!).
        float d[2][2][8];
#pragma unroll
        for (int vt = 0; vt < 2; vt++) {
            const uint2 av = *(const uint2*)&sh_d[warp][vt * 8 + q][qp * 4];
#pragma unroll
            for (int tt = 0; tt < 2; tt++) {
#pragma unroll
                for (int i = 0; i < 8; i++) d[vt][tt][i] = 0.0f;
                const uint2 mv = *(const uint2*)&sh_mn[tt * 8 + q][qp * 4];
                gdn70_mma84(d[vt][tt], av.x, av.y, mv.x, mv.y);
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    float dv0 = d[vt][tt][i];
                    dv0 += __shfl_xor_sync(0xffffffffu, dv0, 4);
                    dv0 += __shfl_xor_sync(0xffffffffu, dv0, 8);
                    d[vt][tt][i] = dv0;
                }
            }
        }
        __syncwarp();
        // Store f16(D^T) for O^T = Y G + D^T N^T.
        if (qp == 0) {
#pragma unroll
            for (int vt = 0; vt < 2; vt++) {
#pragma unroll
                for (int tt = 0; tt < 2; tt++) {
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        sh_d[warp][vt * 8 + GDN70_ROW(lane, i)][tt * 8 + GDN70_COL(lane, i)] = f2h_sat(d[vt][tt][i]);
                    }
                }
            }
        }
        __syncwarp();

        // Step 4: O^T = Y G + D^T N^T (1 mma step per quadpair + shuffle reduce).
#pragma unroll
        for (int vt = 0; vt < 2; vt++) {
            const uint2 av = *(const uint2*)&sh_d[warp][vt * 8 + q][qp * 4];
#pragma unroll
            for (int tt = 0; tt < 2; tt++) {
                float ot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const uint2 nv_w = *(const uint2*)&sh_mn[16 + tt * 8 + q][qp * 4];
                gdn70_mma84(ot, av.x, av.y, nv_w.x, nv_w.y);
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    float ov = ot[i];
                    ov += __shfl_xor_sync(0xffffffffu, ov, 4);
                    ov += __shfl_xor_sync(0xffffffffu, ov, 8);
                    if (qp == 0) {
                        const int rr = vt * 8 + GDN70_ROW(lane, i);
                        const int tc = tt * 8 + GDN70_COL(lane, i);
                        if (t0 + tc < n) o[((u64)(t0 + tc) * nv + h) * dv + dj + rr] = y[vt][tt][i] + ov;
                    }
                }
            }
        }
        __syncwarp();

        // Step 5: Store f16(D^T * diag(R[B-1])) and update S^T = g_last * S^T + (D^T diag(R)) K.
        if (qp == 0) {
#pragma unroll
            for (int vt = 0; vt < 2; vt++) {
#pragma unroll
                for (int tt = 0; tt < 2; tt++) {
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const int rr = vt * 8 + GDN70_ROW(lane, i);
                        const int tc = tt * 8 + GDN70_COL(lane, i);
                        sh_d[warp][rr][tc] = f2h_sat(d[vt][tt][i] * sh_g[GDN_B + tc]);
                    }
                }
            }
        }
        __syncwarp();
        const float gl = sh_g[GDN_B - 1];
#pragma unroll
        for (int vt = 0; vt < 2; vt++) {
#pragma unroll
            for (int kt = 0; kt < 4; kt++) {
#pragma unroll
                for (int i = 0; i < 8; i++) st[vt][kt][i] *= gl;
            }
        }
#pragma unroll
        for (int tk = 0; tk < 4; tk++) {
            const uint2 a0 = *(const uint2*)&sh_d[warp][q][tk * 4];
            const uint2 a1 = *(const uint2*)&sh_d[warp][8 + q][tk * 4];
#pragma unroll
            for (int kt = 0; kt < 4; kt++) {
                const int kk = k0 + kt * 8 + q;
                const u32 b0 = (u32)sh_kq[tk * 4 + 0][kk] | ((u32)sh_kq[tk * 4 + 1][kk] << 16);
                const u32 b1 = (u32)sh_kq[tk * 4 + 2][kk] | ((u32)sh_kq[tk * 4 + 3][kk] << 16);
                gdn70_mma84(st[0][kt], a0.x, a0.y, b0, b1);
                gdn70_mma84(st[1][kt], a1.x, a1.y, b0, b1);
            }
        }
        __syncthreads();
    }

    // Store final f32 state back to global memory.
#pragma unroll
    for (int vt = 0; vt < 2; vt++) {
#pragma unroll
        for (int kt = 0; kt < 4; kt++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int rr = vt * 8 + GDN70_ROW(lane, i);
                const int kk = k0 + kt * 8 + GDN70_COL(lane, i);
                So[((u64)h * 128 + kk) * dv + dj + rr] = st[vt][kt][i];
            }
        }
    }
}
#else
extern "C" __global__ void q4_gdn_tc() {}
#endif
