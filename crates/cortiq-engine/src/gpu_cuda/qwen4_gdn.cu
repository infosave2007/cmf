// ── The gated delta rule of a prompt chunk, GDN_B tokens a step ─────────────────────────────────────────────────────
// `q4_gdn_scan_p` goes a token a step: n dependent steps, each waiting out the latency of two dot products. Over a run
// of B tokens the rule has a closed form. With the token's decay g, gain b, unit key k, query q, value v, the state S
// before the run and
//   G[t] = g[0] .. g[t],  R[t][s] = g[s + 1] .. g[t],  L[t][s] = b[t] R[t][s] (k[t] . k[s])  for s < t,
// the deltas d and the outputs of the run are
//   d = (I + L)^-1 diag(b) (v - diag(G) K S),   o = diag(G) Q S + N d,   N[t][s] = R[t][s] (q[t] . k[s])  for s <= t,
// and the state after it is  G[B - 1] S + K^T diag(R[B - 1][s]) d.  The B x B matrices do not depend on the state, so
// `q4_gdn_ctl` makes those of every run at once; `q4_gdn_blk` then walks the runs, n / B dependent steps. f32
// throughout, the same sums as the token scan in another order. Appended to `qwen4.cu`.
#define GDN_B 16
#define GDN_CTL (2 * GDN_B * GDN_B + 2 * GDN_B)

// ctl [run][nv][GDN_CTL] = (I + L)^-1 diag(b), N, G, R[B - 1][.]. Grid (runs, nk), 256 threads: thread (t, s) of B x B.
// A token past n counts as g = 1, b = 0 and zero rows: it changes nothing.
extern "C" __global__ void q4_gdn_ctl(const float* __restrict__ cq, const float* __restrict__ gb, float* __restrict__ ctl,
                                      int n, int c_dim, int nv, int nk)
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
        float* out = ctl + ((u64)blockIdx.x * nv + h) * GDN_CTL;
        float r = 1.0f;
        for (int u = s + 1; u <= t; u++) r *= gv[u];
        out[GDN_B * GDN_B + tid] = s <= t ? r * qk[tid] : 0.0f;
        lm[tid] = s < t ? bv[t] * r * kk[tid] : 0.0f;
        if (tid < GDN_B) {
            float g = 1.0f, e = 1.0f;
            for (int u = 0; u <= tid; u++) g *= gv[u];
            for (int u = tid + 1; u < GDN_B; u++) e *= gv[u];
            out[2 * GDN_B * GDN_B + tid] = g;
            out[2 * GDN_B * GDN_B + GDN_B + tid] = e;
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
                out[i * GDN_B + tid] = w;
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
