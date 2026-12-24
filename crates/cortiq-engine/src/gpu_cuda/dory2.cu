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
// A layer's recurrent state in one pass of one conversation: `slots` states [GHV][GSV][GSK], then a ring of the
// last RNG rows before the taps, row p of the text at p % RNG (zeros before the text).
#define RNG 12
#define SSZ ((size_t)GVD * GSK)

// A part of a call of few rows: rows first .. first + count of it belong to one conversation, from position pos on;
// its state stands in slot cur of `slots`. `snap`: the state after every row goes to a slot of its own, (cur + 1 +
// row) % slots, for as many rows as the next call takes back (a draft's); otherwise the last one's to cur.
struct D2Part {
    int first, count, pos, cur, slots, snap, r0, r1;
};
// One row at one attention layer and pass: where its K and V go (row `at` of k and v), the kept queries (0: none),
// its position, its part's rows; exact: it reads every row of k and v up to its own.
struct D2Row {
    u64 k, v, qtr;
    int at, pos, first, count, exact, pad;
};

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

// A channel `r` rows from the call's first (its rows y*, position pos), the rows before it from the ring.
__device__ __forceinline__ float tap_row(const float* yv, const float* yk, const float* yq, const float* ring, int pos,
                                         int r, int ch)
{
    return r >= 0 ? raw_ch(yv, yk, yq, r, ch) : ring[(size_t)((pos + r + RNG) % RNG) * GCH + ch];
}

// The gated DeltaProduct of few rows in one launch: a block a key head with the value heads it serves and a part of
// the call (grid GHK, parts), 32 warps; warp w holds row w of each of them, a lane 64 / 32 columns. The
// convolution's taps, the keys' norms, the state's steps, the read-out under silu(z) and its norm over the group,
// as the output projection's planes. conv [GKC][GCH], st[part] the state's buffer.
#if GSV == 32
extern "C" __global__ void __launch_bounds__(1024) d2_gdp(const float* __restrict__ yq_, const float* __restrict__ yk_,
                                                          const float* __restrict__ yv_, const float* __restrict__ yz_,
                                                          const float* __restrict__ ab_, const float* __restrict__ conv,
                                                          const u64* __restrict__ st, const D2Part* __restrict__ parts,
                                                          const float* __restrict__ nw, u16* __restrict__ p0_,
                                                          u16* __restrict__ p1_, float eps)
{
    __shared__ float sv[GM * GRP];
    __shared__ float sk[(GM + 1) * GSK];
    __shared__ float sab[(1 + GM) * GPV];
    __shared__ float sy[GRP];
    __shared__ float red[32];
    const int kh = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int NC = GSK / 32, VPT = (GM * GRP + 1023) / 1024;
    const D2Part pt = parts[blockIdx.y];
    const int B = pt.count, f = pt.first;
    const float *yq = yq_ + (size_t)f * GKD, *yk = yk_ + (size_t)f * GM * GKD, *yv = yv_ + (size_t)f * GM * GVD;
    const float *yz = yz_ + (size_t)f * GVD, *ab = ab_ + (size_t)f * GHV * (1 + GM);
    u16 *p0 = p0_ + (size_t)f * GVD, *p1 = p1_ + (size_t)f * GVD;
    float* S = (float*)st[blockIdx.y];
    float* ring = S + pt.slots * SSZ;
    const float* Sb = S + pt.cur * SSZ + (size_t)kh * GRP * GSK;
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
                acc = fmaf(tap_row(yv, yk, yq, ring, pt.pos, t - (GKC - 1) + j, ch), conv[(size_t)j * GCH + ch], acc);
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
        if (pt.snap || t == B - 1) {
            float* So = S + (pt.snap ? (pt.cur + 1 + t) % pt.slots : pt.cur) * SSZ + (size_t)kh * GRP * GSK;
#pragma unroll
            for (int i = 0; i < GPV; i++)
#pragma unroll
                for (int c = 0; c < NC; c++) So[(size_t)(i * GSV + warp) * GSK + lane + 32 * c] = sr[i][c];
        }
    }
    // the key head's channels of the last rows into the ring
    constexpr int MINE = GM * GRP + (GM + 1) * GSK;
    for (int i = tid; i < MINE; i += 1024) {
        const int ch = i < GM * GRP ? (i / GRP) * GVD + kh * GRP + i % GRP
                                    : GM * GVD + ((i - GM * GRP) / GSK) * GKD + kh * GSK + (i - GM * GRP) % GSK;
        for (int r = max(B - RNG, 0); r < B; r++) ring[(size_t)((pt.pos + r) % RNG) * GCH + ch] = raw_ch(yv, yk, yq, r, ch);
    }
}
#endif

// A prompt chunk's channels: the taps, silu, the keys and the query on their spheres (the query by 1 / sqrt(GSK)
// more), mix [B][GCH]. A warp takes 64 channels of a row; grid ((B * GCH / 64) / 8).
extern "C" __global__ void d2_taps(const float* __restrict__ yq, const float* __restrict__ yk, const float* __restrict__ yv,
                                   const float* __restrict__ conv, const float* __restrict__ ring, float* __restrict__ mix, int B,
                                   int pos)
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
            acc = fmaf(tap_row(yv, yk, yq, ring, pos, t - (GKC - 1) + j, ch), conv[(size_t)j * GCH + ch], acc);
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

// The chunk's last rows before the taps into the ring. A thread a channel.
extern "C" __global__ void d2_taps_keep(const float* __restrict__ yq, const float* __restrict__ yk, const float* __restrict__ yv,
                                        float* __restrict__ ring, int B, int pos)
{
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= GCH) return;
    for (int r = max(B - RNG, 0); r < B; r++) ring[(size_t)((pos + r) % RNG) * GCH + ch] = raw_ch(yv, yk, yq, r, ch);
}

// The state through a prompt chunk: a block SPB value heads of one key head, 32 warps, warp w row w of each.
// y [B][GVD] the read-outs. Grid (GHV / SPB).
#define SPB 4
#if GSV == 32
// What a row of the chunk gives a lane: its columns of the keys and the query, and of value head lane % SPB the step's
// value, its b and the decay. One load each: a warp's lanes ask for neighbours.
struct ScanRow { float k[GM + 1][GSK / 32], v[GM], b[GM], d; };
__device__ __forceinline__ ScanRow scan_row(const float* mix, const float* ab, int t, int h0, int warp, int lane)
{
    const float *m = mix + (size_t)t * GCH, *a = ab + (size_t)t * GHV * (1 + GM);
    const int h = h0 + (lane & (SPB - 1));
    ScanRow r;
#pragma unroll
    for (int j = 0; j <= GM; j++)
#pragma unroll
        for (int c = 0; c < GSK / 32; c++) r.k[j][c] = m[GM * GVD + j * GKD + h0 / GPV * GSK + lane + 32 * c];
#pragma unroll
    for (int j = 0; j < GM; j++) {
        r.v[j] = m[j * GVD + h * GSV + warp];
        r.b[j] = a[(1 + j) * GHV + h];
    }
    r.d = a[h];
    return r;
}
// One row: the decay, the steps, the read-out of value head `lane` (of the first SPB lanes).
__device__ __forceinline__ float scan_step(float (*sr)[GSK / 32], const ScanRow& r, int lane)
{
    constexpr int NC = GSK / 32;
#pragma unroll
    for (int i = 0; i < SPB; i++) {
        const float d = __shfl_sync(FULL, r.d, i);
#pragma unroll
        for (int c = 0; c < NC; c++) sr[i][c] *= d;
    }
#pragma unroll
    for (int j = 0; j <= GM; j++) {
        float x[SPB];
#pragma unroll
        for (int i = 0; i < SPB; i++) {
            x[i] = 0.0f;
#pragma unroll
            for (int c = 0; c < NC; c++) x[i] = fmaf(sr[i][c], r.k[j][c], x[i]);
        }
        // a lane ends up with the sum of its own value head, as `warp_sums` before it tells the others
        halve_<2>(x, lane);
        halve_<1>(x, lane);
        float s = x[0];
        for (int o = 16; o >= SPB; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
        if (j == GM) return s;
        const float w = r.b[j] * (r.v[j] - s);
#pragma unroll
        for (int i = 0; i < SPB; i++) {
            const float wi = __shfl_sync(FULL, w, i);
#pragma unroll
            for (int c = 0; c < NC; c++) sr[i][c] = fmaf(wi, r.k[j][c], sr[i][c]);
        }
    }
    return 0.0f;
}
extern "C" __global__ void __launch_bounds__(1024) d2_scan(const float* __restrict__ mix, const float* __restrict__ ab,
                                                           float* __restrict__ S, float* __restrict__ y, int B)
{
    const int h0 = blockIdx.x * SPB, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int NC = GSK / 32;
    float sr[SPB][NC];
#pragma unroll
    for (int i = 0; i < SPB; i++)
#pragma unroll
        for (int c = 0; c < NC; c++) sr[i][c] = S[((size_t)(h0 + i) * GSV + warp) * GSK + lane + 32 * c];
    const auto out = [&](int t, float e) {
        if (lane < SPB) y[(size_t)t * GVD + (h0 + lane) * GSV + warp] = e;
    };
    // a row is on its way from memory while the one before it is worked on
    ScanRow one = scan_row(mix, ab, 0, h0, warp, lane);
    for (int t = 0; t < B; t += 2) {
        const ScanRow two = scan_row(mix, ab, min(t + 1, B - 1), h0, warp, lane);
        out(t, scan_step(sr, one, lane));
        one = scan_row(mix, ab, min(t + 2, B - 1), h0, warp, lane);
        if (t + 1 < B) out(t + 1, scan_step(sr, two, lane));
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

// A prompt chunk's queries, keys and values as its attention reads them (`dk_qk` has the layouts): no positions, no
// norms. Row b's K and V go to row at + b.
extern "C" __global__ void d2_qk(const float* __restrict__ yq, const float* __restrict__ yk, const float* __restrict__ yv,
                                 float* __restrict__ qg, u16* __restrict__ qgh, u16* __restrict__ Km, u16* __restrict__ Vm,
                                 float* __restrict__ qtr, int pos0, int at0, int nh, int nkv, int B)
{
    const int a = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int pos = pos0 + b;
    if (a < nh) {
        const float q = yq[((size_t)b * nh + a) * HD + t];
        const int g = a / HPK, j = a - g * HPK;
        const size_t qi = (((size_t)g * B + b) * HPK + j) * HD + t;
        qg[qi] = q;
        qgh[qi] = f2h_sat(q);
        if (qtr && pos % 8 == 0) qtr[((size_t)(pos / 8) * nh + a) * HD + t] = q;
        return;
    }
    const int kh = a - nh;
    const size_t at = ((size_t)(at0 + b) * nkv + kh) * HD + t, from = ((size_t)b * nkv + kh) * HD + t;
    Km[at] = f2h_sat(yk[from]);
    Vm[at] = f2h_sat(yv[from]);
}

// The same for few rows, each its own conversation's (`D2Row`): a part's queries lie together, [first * nh][kv
// head][row of the part][HPK][HD].
__device__ __forceinline__ size_t part_q(const D2Row& r, int b, int g, int j, int nh)
{
    return ((size_t)r.first * nh + ((size_t)g * r.count + (b - r.first)) * HPK + j) * HD;
}
extern "C" __global__ void d2_rqk(const float* __restrict__ yq, const float* __restrict__ yk, const float* __restrict__ yv,
                                  float* __restrict__ qg, const D2Row* __restrict__ rows, int nh, int nkv)
{
    const int a = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const D2Row r = rows[b];
    if (a < nh) {
        const float q = yq[((size_t)b * nh + a) * HD + t];
        qg[part_q(r, b, a / HPK, a % HPK, nh) + t] = q;
        if (r.qtr && r.pos % 8 == 0) ((float*)r.qtr)[((size_t)(r.pos / 8) * nh + a) * HD + t] = q;
        return;
    }
    const int kh = a - nh;
    const size_t at = ((size_t)r.at * nkv + kh) * HD + t, from = ((size_t)b * nkv + kh) * HD + t;
    ((u16*)r.k)[at] = f2h_sat(yk[from]);
    ((u16*)r.v)[at] = f2h_sat(yv[from]);
}

// `dk_attn` over rows of several conversations: a block `rb` keys of one KV head of one row.
extern "C" __global__ void d2_attn(const float* __restrict__ qg, const D2Row* __restrict__ rows, float* __restrict__ P,
                                   float* __restrict__ E, float* __restrict__ Mx, int nkv, float scale, int rb, int nbcap)
{
    __shared__ float sp[8][HD];
    __shared__ float sm[8][HPK];
    __shared__ float se[8][HPK];
    const int g = blockIdx.z, blk = blockIdx.y, b = blockIdx.x, nh = nkv * HPK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
    const D2Row rr = rows[b];
    const int n = rr.pos + 1;
    if (!rr.exact || blk * rb >= n) return;
    const u16 *Km = (const u16*)rr.k, *Vm = (const u16*)rr.v;
    float qv[HPK][DPL];
#pragma unroll
    for (int j = 0; j < HPK; j++) {
        const float* q = qg + part_q(rr, b, g, j, nh) + lane * DPL;
#pragma unroll
        for (int t = 0; t < DPL; t++) qv[j][t] = q[t];
    }
    float m[HPK], es[HPK], acc[HPK][DPL];
#pragma unroll
    for (int j = 0; j < HPK; j++) {
        m[j] = -INF;
        es[j] = 0.0f;
#pragma unroll
        for (int t = 0; t < DPL; t++) acc[j][t] = 0.0f;
    }
    const int row0 = blk * rb, row1 = min(row0 + rb, n);
    for (int r = row0 + warp; r < row1; r += NW) {
        const size_t at = ((size_t)r * nkv + g) * HD + lane * DPL;
        float kv[DPL], vv[DPL];
#pragma unroll
        for (int t = 0; t < DPL; t += 8) {
            h8(Km + at + t, kv + t);
            h8(Vm + at + t, vv + t);
        }
        float sc[HPK];
#pragma unroll
        for (int j = 0; j < HPK; j++) {
            float s = 0.0f;
#pragma unroll
            for (int t = 0; t < DPL; t++) s = fmaf(qv[j][t], kv[t], s);
            sc[j] = s;
        }
        warp_sums<HPK>(sc, lane);
#pragma unroll
        for (int j = 0; j < HPK; j++) {
            const float s = sc[j] * scale;
            const float mn = fmaxf(m[j], s);
            const float a = expf(m[j] - mn), e = expf(s - mn);
            m[j] = mn;
            es[j] = es[j] * a + e;
#pragma unroll
            for (int t = 0; t < DPL; t++) acc[j][t] = fmaf(e, vv[t], acc[j][t] * a);
        }
    }
    if (lane == 0)
        for (int j = 0; j < HPK; j++) sm[warp][j] = m[j];
    __syncthreads();
    float* Pb = P + (size_t)b * nbcap * nh * HD;
    float* Eb = E + (size_t)b * nbcap * nh;
#pragma unroll
    for (int j = 0; j < HPK; j++) {
        float M = -INF;
        for (int w = 0; w < NW; w++) M = fmaxf(M, sm[w][j]);
        const float f = m[j] == -INF ? 0.0f : expf(m[j] - M);
        __syncthreads();
#pragma unroll
        for (int t = 0; t < DPL; t++) sp[warp][lane * DPL + t] = acc[j][t] * f;
        if (lane == 0) se[warp][j] = es[j] * f;
        __syncthreads();
        for (int d = tid; d < HD; d += blockDim.x) {
            float s = 0.0f;
            for (int w = 0; w < NW; w++) s += sp[w][d];
            Pb[((size_t)blk * nh + g * HPK + j) * HD + d] = s;
        }
        if (tid == 0) {
            float s = 0.0f;
            for (int w = 0; w < NW; w++) s += se[w][j];
            Eb[(size_t)blk * nh + g * HPK + j] = s;
            Mx[((size_t)b * nh + g * HPK + j) * nbcap + blk] = M;
        }
    }
}
// Its blocks put together, as the output projection's planes.
extern "C" __global__ void d2_finish(const float* __restrict__ P, const float* __restrict__ E, const float* __restrict__ Mx,
                                     const D2Row* __restrict__ rows, u16* __restrict__ p0, u16* __restrict__ p1, int rb,
                                     int nh, int nbcap)
{
    __shared__ float wq[256];
    const int h = blockIdx.x, b = blockIdx.y;
    if (!rows[b].exact) return;
    const int nblk = (rows[b].pos + rb) / rb;
    const float* Pb = P + (size_t)b * nbcap * nh * HD;
    const float* Eb = E + (size_t)b * nbcap * nh;
    const float* Mb = Mx + ((size_t)b * nh + h) * nbcap;
    float M = -INF;
    for (int q = 0; q < nblk; q++) M = fmaxf(M, Mb[q]);
    for (int q = threadIdx.x; q < nblk; q += blockDim.x) wq[q] = expf(Mb[q] - M);
    __syncthreads();
    float tot = 0.0f;
    for (int q = 0; q < nblk; q++) tot += Eb[(size_t)q * nh + h] * wq[q];
    const float inv = tot > 0.0f ? 1.0f / tot : 1.0f;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float s = 0.0f;
        for (int q = 0; q < nblk; q++) s += Pb[((size_t)q * nh + h) * HD + d] * wq[q];
        put3(p0, p1, ((size_t)b * nh + h) * HD + d, s * inv);
    }
}
