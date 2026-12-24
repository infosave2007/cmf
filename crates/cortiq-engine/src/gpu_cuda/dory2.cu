// NVIDIA Nemotron Labs Dory 2.0 on CUDA (`gpu_cuda/hyb/dory2.rs`; `dory2.rs` has the semantics): the stages
// between the hybrid arm's tensor-core matvecs. Compiled behind `dory.cu` (its helpers and attention kernels),
// with HPK, HD and the gated DeltaProduct's geometry: GHV value heads of GSV, GHK key heads of GSK, GM steps,
// GKC taps, NH columns of a row. Rows of a call are b or t; h, the residual stream, is f32 `[row][NH]`.
//
// A tile launch's input is the two bf16 planes p0, p1 (`put3`), a GEMM's is f16 (`xh`): a kernel writes the ones
// it is given.

#define GPV (GHV / GHK)          // value heads a key head serves
#define GRP (GPV * GSV)          // their rows: the output norm's group
#define GVD (GHV * GSV)
#define GKD (GHK * GSK)
#define GCH (GM * (GVD + GKD) + GKD)
#define KEPS 1e-6f

__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf_(float x) { return x > 30.0f ? x : log1pf(expf(x)); }

// 32 sums over the warp's lanes at once: lane l gets the sum of a[l] over the lanes, in 31 shuffles.
template <int H>
__device__ __forceinline__ void halve_(float* a, int lane)
{
    const bool up = lane & H;
#pragma unroll
    for (int i = 0; i < H; i++) {
        const float give = up ? a[i] : a[i + H], keep = up ? a[i + H] : a[i];
        a[i] = keep + __shfl_xor_sync(FULL, give, H);
    }
}
// N sums (N <= 16) at once, known to every lane after.
template <int N>
__device__ __forceinline__ void warp_sums(float* a, int lane)
{
    constexpr int W = N <= 4 ? 4 : N <= 8 ? 8 : 16;
    float x[W];
#pragma unroll
    for (int i = 0; i < W; i++) x[i] = i < N ? a[i] : 0.0f;
    if (W > 8) halve_<(W > 8 ? 8 : 1)>(x, lane);
    if (W > 4) halve_<(W > 4 ? 4 : 1)>(x, lane);
    halve_<2>(x, lane);
    halve_<1>(x, lane);
    float s = x[0];
    for (int o = 16; o >= W; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
#pragma unroll
    for (int i = 0; i < N; i++) a[i] = __shfl_sync(FULL, s, i);
}

// h += o * g, then c = rms(h) * a + b, as f32 rows, planes and f16. `o`, `g`, `b`: none when null. A block a row.
#define NPT 6
extern "C" __global__ void d2_norm(float* __restrict__ h, const float* __restrict__ o, const float* __restrict__ g,
                                   const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
                                   u16* __restrict__ p0, u16* __restrict__ p1, u16* __restrict__ xh, float eps)
{
    __shared__ float red[32];
    const size_t base = (size_t)blockIdx.x * NH;
    float x[NPT];
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < NPT; i++) {
        const int e = threadIdx.x + i * blockDim.x;
        if (e >= NH) { x[i] = 0.0f; continue; }
        float v = h[base + e];
        if (o) {
            const float d = o[base + e];
            v += g ? d * g[e] : d;
            h[base + e] = v;
        }
        x[i] = v;
        s += v * v;
    }
    const float r = 1.0f / sqrtf(bsum(s, red) / (float)NH + eps);
#pragma unroll
    for (int i = 0; i < NPT; i++) {
        const int e = threadIdx.x + i * blockDim.x;
        if (e >= NH) continue;
        float v = x[i] * r * a[e];
        if (b) v += b[e];
        if (c) c[base + e] = v;
        if (p0) put3(p0, p1, base + e, v);
        if (xh) xh[base + e] = f2h_sat(v);
    }
}

// Into a pass of the loop. `first`: the input block's last residual goes in, and the state starts as the input.
// entry = state + input goes out as planes (or f16) for the update gate; h = entry, or from the second pass on
// rms(entry) * a + b + input * m. A block a row.
extern "C" __global__ void d2_enter(float* __restrict__ h, const float* __restrict__ o, float* __restrict__ in_,
                                    float* __restrict__ st, int first, const float* __restrict__ a,
                                    const float* __restrict__ b, const float* __restrict__ m, u16* __restrict__ p0,
                                    u16* __restrict__ p1, u16* __restrict__ xh, float eps)
{
    __shared__ float red[32];
    const size_t base = (size_t)blockIdx.x * NH;
    float x[NPT], in[NPT];
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < NPT; i++) {
        const int e = threadIdx.x + i * blockDim.x;
        if (e >= NH) { x[i] = in[i] = 0.0f; continue; }
        if (first) {
            in[i] = h[base + e] + o[base + e];
            in_[base + e] = in[i];
            st[base + e] = in[i];
            x[i] = in[i] + in[i];
        } else {
            in[i] = in_[base + e];
            x[i] = st[base + e] + in[i];
        }
        s += x[i] * x[i];
        if (p0) put3(p0, p1, base + e, x[i]);
        if (xh) xh[base + e] = f2h_sat(x[i]);
    }
    const float r = first ? 0.0f : 1.0f / sqrtf(bsum(s, red) / (float)NH + eps);
#pragma unroll
    for (int i = 0; i < NPT; i++) {
        const int e = threadIdx.x + i * blockDim.x;
        if (e >= NH) continue;
        h[base + e] = first ? x[i] : x[i] * r * a[e] + b[e] + in[i] * m[e];
    }
}

// Out of a pass: the last residual, then state += sigmoid(be + bias) * alpha * (h - state) * exit; after the
// last pass h is the state. A thread an element.
extern "C" __global__ void d2_leave(float* __restrict__ h, const float* __restrict__ o, const float* __restrict__ g,
                                    float* __restrict__ st, const float* __restrict__ be, const float* __restrict__ bias,
                                    const float* __restrict__ alpha, const float* __restrict__ ex, int last, int B)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)B * NH) return;
    const int e = (int)(i % NH);
    const float x = h[i] + o[i] * g[e];
    const float s = st[i] + sigm(be[i] + bias[e]) * alpha[e] * (x - st[i]) * ex[e];
    st[i] = s;
    if (last) h[i] = s;
}

// The heads' scalars of a row: ab [B][GHV * (1 + GM)], the decays exp(fac * softplus(a x + dt)) then the steps'
// sigmoids. W bf16 [GHV * (1 + GM)][NH], the row as planes. A warp a scalar, 8 a block; grid (scalars / 8, B).
__device__ __forceinline__ float ab_act(float v, int r, const float* fac, const float* dt)
{
    return r < GHV ? expf(fac[r] * softplusf_(v + dt[r])) : sigm(v);
}
extern "C" __global__ void d2_ab(const u16* __restrict__ p0, const u16* __restrict__ p1, const u16* __restrict__ W,
                                 const float* __restrict__ fac, const float* __restrict__ dt, float* __restrict__ ab)
{
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= GHV * (1 + GM)) return;
    const size_t base = (size_t)blockIdx.y * NH;
    const u16* w = W + (size_t)r * NH;
    float s = 0.0f;
    for (int i = lane * 8; i < NH; i += 256) {
        const uint4 a = *(const uint4*)(w + i), b = *(const uint4*)(p0 + base + i), c = *(const uint4*)(p1 + base + i);
        const u32 wa[4] = {a.x, a.y, a.z, a.w}, xb[4] = {b.x, b.y, b.z, b.w}, xc[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            s = fmaf(__uint_as_float(wa[j] << 16), __uint_as_float(xb[j] << 16) + __uint_as_float(xc[j] << 16), s);
            s = fmaf(__uint_as_float(wa[j] & 0xFFFF0000u),
                     __uint_as_float(xb[j] & 0xFFFF0000u) + __uint_as_float(xc[j] & 0xFFFF0000u), s);
        }
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
    if (lane == 0) ab[(size_t)blockIdx.y * GHV * (1 + GM) + r] = ab_act(s, r, fac, dt);
}
// The same of a GEMM's products, in place.
extern "C" __global__ void d2_ab_act(float* __restrict__ ab, const float* __restrict__ fac, const float* __restrict__ dt, int B)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)B * GHV * (1 + GM)) return;
    ab[i] = ab_act(ab[i], (int)(i % (GHV * (1 + GM))), fac, dt);
}

// A channel's projection: v of every step [GM][GVD], k [GM][GKD], q [GKD].
__device__ __forceinline__ float raw_ch(const float* yv, const float* yk, const float* yq, int t, int ch)
{
    if (ch < GM * GVD) return yv[(size_t)t * GM * GVD + ch];
    ch -= GM * GVD;
    if (ch < GM * GKD) return yk[(size_t)t * GM * GKD + ch];
    return yq[(size_t)t * GKD + ch - GM * GKD];
}

// The gated DeltaProduct of B <= 16 rows in one launch: a block a key head with the value heads it serves, 32
// warps; warp w holds row w of each of them, a lane 64 / 32 columns. The convolution's taps, the keys' norms, the
// state's steps, the read-out under silu(z) and its norm over the group, as the output projection's planes.
// conv [GKC][GCH], cst [GKC - 1][GCH], S [GHV][GSV][GSK].
#if GSV == 32
extern "C" __global__ void __launch_bounds__(1024) d2_gdp(const float* __restrict__ yq, const float* __restrict__ yk,
                                                          const float* __restrict__ yv, const float* __restrict__ yz,
                                                          const float* __restrict__ ab, const float* __restrict__ conv,
                                                          float* __restrict__ cst, float* __restrict__ S,
                                                          const float* __restrict__ nw, u16* __restrict__ p0,
                                                          u16* __restrict__ p1, float eps, int B)
{
    __shared__ float sv[GM * GRP];
    __shared__ float sk[(GM + 1) * GSK];
    __shared__ float sab[(1 + GM) * GPV];
    __shared__ float sy[GRP];
    __shared__ float red[32];
    const int kh = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int NC = GSK / 32, VPT = (GM * GRP + 1023) / 1024;
    float* Sb = S + (size_t)kh * GRP * GSK;
    float sr[GPV][NC];
#pragma unroll
    for (int i = 0; i < GPV; i++)
#pragma unroll
        for (int c = 0; c < NC; c++) sr[i][c] = Sb[(size_t)(i * GSV + warp) * GSK + lane + 32 * c];
    for (int t = 0; t < B; t++) {
        // the taps: a channel's last GKC - 1 inputs are the state's, then this call's
        const auto tap = [&](int ch) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < GKC; j++) {
                const int r = t - (GKC - 1) + j;
                const float x = r >= 0 ? raw_ch(yv, yk, yq, r, ch) : cst[(size_t)(r + GKC - 1) * GCH + ch];
                acc = fmaf(x, conv[(size_t)j * GCH + ch], acc);
            }
            return siluf_(acc);
        };
#pragma unroll
        for (int u = 0; u < VPT; u++) {
            const int i = tid + u * 1024;
            if (i < GM * GRP) sv[i] = tap((i / GRP) * GVD + kh * GRP + i % GRP);
        }
        if (warp <= GM) {
            float k[NC], s = 0.0f;
#pragma unroll
            for (int c = 0; c < NC; c++) {
                k[c] = tap(GM * GVD + warp * GKD + kh * GSK + lane + 32 * c);
                s += k[c] * k[c];
            }
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
            const float r = (warp < GM ? 1.0f : 1.0f / sqrtf((float)GSK)) / sqrtf(s + KEPS);
#pragma unroll
            for (int c = 0; c < NC; c++) sk[warp * GSK + lane + 32 * c] = k[c] * r;
        } else if (tid - 32 * (GM + 1) < (1 + GM) * GPV) {
            const int i = tid - 32 * (GM + 1);
            sab[i] = ab[(size_t)t * GHV * (1 + GM) + (i / GPV) * GHV + kh * GPV + i % GPV];
        }
        __syncthreads();
        float e[GPV];
#pragma unroll
        for (int i = 0; i < GPV; i++) {
            const float d = sab[i];
#pragma unroll
            for (int c = 0; c < NC; c++) sr[i][c] *= d;
        }
#pragma unroll
        for (int j = 0; j <= GM; j++) {
            float k[NC];
#pragma unroll
            for (int c = 0; c < NC; c++) k[c] = sk[j * GSK + lane + 32 * c];
#pragma unroll
            for (int i = 0; i < GPV; i++) {
                float s = 0.0f;
#pragma unroll
                for (int c = 0; c < NC; c++) s = fmaf(sr[i][c], k[c], s);
                e[i] = s;
            }
            warp_sums<GPV>(e, lane);
            if (j == GM) break;
#pragma unroll
            for (int i = 0; i < GPV; i++) {
                const float w = sab[(1 + j) * GPV + i] * (sv[j * GRP + i * GSV + warp] - e[i]);
#pragma unroll
                for (int c = 0; c < NC; c++) sr[i][c] = fmaf(w, k[c], sr[i][c]);
            }
        }
        float ss = 0.0f;
        const float* z = yz + (size_t)t * GVD + kh * GRP;
        if (lane < GPV) {
            const int i = lane * GSV + warp;
            const float v = e[lane] * siluf_(z[i]);
            sy[i] = v;
            ss = v * v;
        }
        const float r = 1.0f / sqrtf(bsum(ss, red) / (float)GRP + eps);
        __syncthreads();
        if (tid < GRP) put3(p0, p1, (size_t)t * GVD + kh * GRP + tid, sy[tid] * r * nw[kh * GRP + tid]);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < GPV; i++)
#pragma unroll
        for (int c = 0; c < NC; c++) Sb[(size_t)(i * GSV + warp) * GSK + lane + 32 * c] = sr[i][c];
    // the key head's channels of the last rows, the oldest first (a row is read before a later one is written)
    constexpr int MINE = GM * GRP + (GM + 1) * GSK;
    for (int i = tid; i < MINE; i += 1024) {
        const int ch = i < GM * GRP ? (i / GRP) * GVD + kh * GRP + i % GRP
                                    : GM * GVD + ((i - GM * GRP) / GSK) * GKD + kh * GSK + (i - GM * GRP) % GSK;
        for (int j = 0; j < GKC - 1; j++) {
            const int r = B - (GKC - 1) + j;
            cst[(size_t)j * GCH + ch] = r >= 0 ? raw_ch(yv, yk, yq, r, ch) : cst[(size_t)(r + GKC - 1) * GCH + ch];
        }
    }
}
#endif

// A prompt chunk's channels: the taps, silu, the keys and the query on their spheres (the query by 1 / sqrt(GSK)
// more), mix [B][GCH]. A warp takes 64 channels of a row; grid ((B * GCH / 64) / 8).
extern "C" __global__ void d2_taps(const float* __restrict__ yq, const float* __restrict__ yk, const float* __restrict__ yv,
                                   const float* __restrict__ conv, const float* __restrict__ cst, float* __restrict__ mix, int B)
{
    const size_t w = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g = (int)(w % (GCH / 64)), t = (int)(w / (GCH / 64));
    if (t >= B) return;
    float v[2], s = 0.0f;
#pragma unroll
    for (int c = 0; c < 2; c++) {
        const int ch = g * 64 + lane + 32 * c;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < GKC; j++) {
            const int r = t - (GKC - 1) + j;
            const float x = r >= 0 ? raw_ch(yv, yk, yq, r, ch) : cst[(size_t)(r + GKC - 1) * GCH + ch];
            acc = fmaf(x, conv[(size_t)j * GCH + ch], acc);
        }
        v[c] = siluf_(acc);
        s += v[c] * v[c];
    }
    float r = 1.0f;
    if (g * 64 >= GM * GVD) {
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
        r = (g * 64 < GM * (GVD + GKD) ? 1.0f : 1.0f / sqrtf((float)GSK)) / sqrtf(s + KEPS);
    }
#pragma unroll
    for (int c = 0; c < 2; c++) mix[(size_t)t * GCH + g * 64 + lane + 32 * c] = v[c] * r;
}

// The last GKC - 1 rows before the taps, for the chunk after. A thread a channel.
extern "C" __global__ void d2_taps_keep(const float* __restrict__ yq, const float* __restrict__ yk, const float* __restrict__ yv,
                                        float* __restrict__ cst, int B)
{
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= GCH) return;
    for (int j = 0; j < GKC - 1; j++) {
        const int r = B - (GKC - 1) + j;
        cst[(size_t)j * GCH + ch] = r >= 0 ? raw_ch(yv, yk, yq, r, ch) : cst[(size_t)(r + GKC - 1) * GCH + ch];
    }
}

// The state through a prompt chunk: a block SPB value heads of one key head, 32 warps, warp w row w of each.
// y [B][GVD] the read-outs. Grid (GHV / SPB).
#define SPB 3
#if GSV == 32
extern "C" __global__ void __launch_bounds__(1024) d2_scan(const float* __restrict__ mix, const float* __restrict__ ab,
                                                           float* __restrict__ S, float* __restrict__ y, int B)
{
    const int h0 = blockIdx.x * SPB, kh = h0 / GPV, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int NC = GSK / 32;
    float sr[SPB][NC];
#pragma unroll
    for (int i = 0; i < SPB; i++)
#pragma unroll
        for (int c = 0; c < NC; c++) sr[i][c] = S[((size_t)(h0 + i) * GSV + warp) * GSK + lane + 32 * c];
    for (int t = 0; t < B; t++) {
        const float* m = mix + (size_t)t * GCH;
        const float* a = ab + (size_t)t * GHV * (1 + GM);
        float e[SPB];
#pragma unroll
        for (int i = 0; i < SPB; i++) {
            const float d = a[h0 + i];
#pragma unroll
            for (int c = 0; c < NC; c++) sr[i][c] *= d;
        }
#pragma unroll
        for (int j = 0; j <= GM; j++) {
            const float* kr = m + GM * GVD + j * GKD + kh * GSK + lane;
            float k[NC], v[SPB], b[SPB];
#pragma unroll
            for (int c = 0; c < NC; c++) k[c] = kr[32 * c];
            if (j < GM) {
#pragma unroll
                for (int i = 0; i < SPB; i++) {
                    v[i] = m[j * GVD + (h0 + i) * GSV + warp];
                    b[i] = a[(1 + j) * GHV + h0 + i];
                }
            }
#pragma unroll
            for (int i = 0; i < SPB; i++) {
                float s = 0.0f;
#pragma unroll
                for (int c = 0; c < NC; c++) s = fmaf(sr[i][c], k[c], s);
                e[i] = s;
            }
            warp_sums<SPB>(e, lane);
            if (j == GM) break;
#pragma unroll
            for (int i = 0; i < SPB; i++) {
                const float w = b[i] * (v[i] - e[i]);
#pragma unroll
                for (int c = 0; c < NC; c++) sr[i][c] = fmaf(w, k[c], sr[i][c]);
            }
        }
        if (lane < SPB) y[(size_t)t * GVD + (h0 + lane) * GSV + warp] = e[lane];
    }
#pragma unroll
    for (int i = 0; i < SPB; i++)
#pragma unroll
        for (int c = 0; c < NC; c++) S[((size_t)(h0 + i) * GSV + warp) * GSK + lane + 32 * c] = sr[i][c];
}
#endif

// A chunk's read-outs under silu(z) and the group's norm, as f16. Grid (GHK, B), a block a group.
extern "C" __global__ void d2_gdp_out(const float* __restrict__ y, const float* __restrict__ yz, const float* __restrict__ nw,
                                      u16* __restrict__ out, float eps)
{
    __shared__ float red[32];
    const size_t base = (size_t)blockIdx.y * GVD + blockIdx.x * GRP;
    const int gb = blockIdx.x * GRP, T = blockDim.x;
    float v[(GRP + 127) / 128], s = 0.0f;
    int n = 0;
    for (int i = threadIdx.x; i < GRP; i += T, n++) {
        v[n] = y[base + i] * siluf_(yz[base + i]);
        s += v[n] * v[n];
    }
    const float r = 1.0f / sqrtf(bsum(s, red) / (float)GRP + eps);
    n = 0;
    for (int i = threadIdx.x; i < GRP; i += T, n++) out[base + i] = f2h_sat(v[n] * r * nw[gb + i]);
}

// A chunk's elementwise stages into f16: mode 0 relu(x)^2, 1 x * g[column], 2 x.
extern "C" __global__ void d2_half(const float* __restrict__ x, const float* __restrict__ g, u16* __restrict__ out, int cols,
                                   u64 n, int mode)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (mode == 0) v = v > 0.0f ? v * v : 0.0f;
    else if (mode == 1) v *= g[i % cols];
    out[i] = f2h_sat(v);
}

// Queries, keys and values as the attention reads them (`dk_qk` has the layouts): no positions, no norms.
extern "C" __global__ void d2_qk(const float* __restrict__ yq, const float* __restrict__ yk, const float* __restrict__ yv,
                                 float* __restrict__ qg, u16* __restrict__ qgh, u16* __restrict__ Km, u16* __restrict__ Vm,
                                 float* __restrict__ qtr, int pos0, int cap, int nh, int nkv, int B,
                                 const int* __restrict__ cr, const int* __restrict__ fci)
{
    const int a = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int pos = rec_pos(cr, pos0) + b;
    if (a < nh) {
        const float q = yq[((size_t)b * nh + a) * HD + t];
        const int g = a / HPK, j = a - g * HPK;
        const size_t qi = (((size_t)g * B + b) * HPK + j) * HD + t;
        qg[qi] = q;
        if (qgh) qgh[qi] = f2h_sat(q);
        if (qtr && pos % 8 == 0) qtr[((size_t)(pos / 8) * nh + a) * HD + t] = q;
        return;
    }
    const int kh = a - nh;
    const int row = fci ? fci[1] + b : (cap > 0 ? pos % cap : pos);
    const size_t at = ((size_t)row * nkv + kh) * HD + t, from = ((size_t)b * nkv + kh) * HD + t;
    Km[at] = f2h_sat(yk[from]);
    Vm[at] = f2h_sat(yv[from]);
}
