// Nemotron-H (Mamba-2 + GQA + routed relu² experts) on CUDA
// (`gpu_cuda/nemotron.rs`): the twin of the wgpu frame's decode kernels
// (`gpu_wgpu/nemotron.rs` has the semantics), one position at a time.
// Weights stay in their file forms: q8_2f [int8 rows·cols][f16 row scales]
// [f16 column scales]; routed experts q4tp [nibbles rows·gpr·16]
// [(f16 lo, f16 step) a row][5-bit codes rows·cstride], or q8_2f as above.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
#define FULL 0xffffffffu
// groups of 32 rows a block of nm_bank4_n takes over one staging
#define NREP 4

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ float wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}
__device__ __forceinline__ float relu2(float v) {
    float r = fmaxf(v, 0.0f);
    return r * r;
}
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }

// ── y = w · h / rms(h): a block of 256 a row
extern "C" __global__ void nm_rms(const float* __restrict__ h, const float* __restrict__ w, float* __restrict__ y, int n,
                                  float eps) {
    __shared__ float red[8];
    h += (size_t)blockIdx.x * n;
    y += (size_t)blockIdx.x * n;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) {
        float v = h[i];
        acc += v * v;
    }
    acc = wsum(acc);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += red[i];
    float inv = rsqrtf(tot / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += 256) y[i] = w[i] * (h[i] * inv);
}

// int8 → f32 without the quarter-rate I2F: a byte b + 128 under the bits of
// 2^23 (a byte permute), less 2^23 + 128; exact, so the sums are the same bits
__device__ __forceinline__ float b2f(u32 u, u32 sel) {
    return __uint_as_float(__byte_perm(u, 0x4B000000u, sel)) - 8388736.0f;
}
__device__ __forceinline__ float dot4i8(u32 w, float4 x) {
    const u32 u = w ^ 0x80808080u;
    return b2f(u, 0x7540u) * x.x + b2f(u, 0x7541u) * x.y + b2f(u, 0x7542u) * x.z + b2f(u, 0x7543u) * x.w;
}

// ── q8_2f matvec: y[r] = rs[r] · Σ_c W[r][c] · cs[c] · x[c]. A warp takes two
// rows at a time, `rpw` pairs in all; a lane reads 16 weights (one uint4) a
// step. x · cs is staged transposed ([4][cols/16] float4s: the lanes of a warp
// read consecutive vectors). Epilogue: 0 y = v; 1 y = relu²(v); 2 y += v (the
// residual); 3 y += v + Σ_j sw[j] · eo[j · rows + r] (the MoE sum).
extern "C" __global__ void nm_q8(const unsigned char* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                 int rows, int cols, int rpw, int epi, const float* __restrict__ eo,
                                 const float* __restrict__ sw, int k) {
    extern __shared__ float4 xs[];
    const u16* rs = (const u16*)(W + (size_t)rows * cols);
    const u16* cs = rs + rows;
    const int c16 = cols >> 4;
    const float4* x4 = (const float4*)x;
    for (int i = threadIdx.x; i < (cols >> 2); i += 256) {
        float4 v = x4[i];
        v.x *= h2f(cs[i * 4]);
        v.y *= h2f(cs[i * 4 + 1]);
        v.z *= h2f(cs[i * 4 + 2]);
        v.w *= h2f(cs[i * 4 + 3]);
        xs[(i & 3) * c16 + (i >> 2)] = v;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int rp = 0; rp < rpw; rp++) {
        const int r0 = ((blockIdx.x * rpw + rp) * 8 + warp) * 2;
        if (r0 >= rows) break;
        const int r1 = min(r0 + 1, rows - 1);
        const uint4* w0 = (const uint4*)(W + (size_t)r0 * cols);
        const uint4* w1 = (const uint4*)(W + (size_t)r1 * cols);
        float a0 = 0.0f, a1 = 0.0f;
        int j = lane;
        for (; j + 32 < c16; j += 64) {
            uint4 p = w0[j], q = w1[j], p2 = w0[j + 32], q2 = w1[j + 32];
            float4 xa = xs[j], xb = xs[c16 + j], xc = xs[2 * c16 + j], xd = xs[3 * c16 + j];
            a0 += dot4i8(p.x, xa) + dot4i8(p.y, xb) + dot4i8(p.z, xc) + dot4i8(p.w, xd);
            a1 += dot4i8(q.x, xa) + dot4i8(q.y, xb) + dot4i8(q.z, xc) + dot4i8(q.w, xd);
            int j2 = j + 32;
            xa = xs[j2];
            xb = xs[c16 + j2];
            xc = xs[2 * c16 + j2];
            xd = xs[3 * c16 + j2];
            a0 += dot4i8(p2.x, xa) + dot4i8(p2.y, xb) + dot4i8(p2.z, xc) + dot4i8(p2.w, xd);
            a1 += dot4i8(q2.x, xa) + dot4i8(q2.y, xb) + dot4i8(q2.z, xc) + dot4i8(q2.w, xd);
        }
        if (j < c16) {
            uint4 p = w0[j], q = w1[j];
            float4 xa = xs[j], xb = xs[c16 + j], xc = xs[2 * c16 + j], xd = xs[3 * c16 + j];
            a0 += dot4i8(p.x, xa) + dot4i8(p.y, xb) + dot4i8(p.z, xc) + dot4i8(p.w, xd);
            a1 += dot4i8(q.x, xa) + dot4i8(q.y, xb) + dot4i8(q.z, xc) + dot4i8(q.w, xd);
        }
        a0 = wsum(a0);
        a1 = wsum(a1);
        if (lane < 2 && r0 + lane < rows) {
            const int r = r0 + lane;
            const float v = (lane == 0 ? a0 : a1) * h2f(rs[r]);
            if (epi == 0) {
                y[r] = v;
            } else if (epi == 1) {
                y[r] = relu2(v);
            } else if (epi == 2) {
                y[r] += v;
            } else {
                float s = y[r] + v;
                for (int t = 0; t < k; t++) s += sw[t] * eo[t * rows + r];
                y[r] = s;
            }
        }
    }
}

// ── f32 matvec (the router): a warp a row
extern "C" __global__ void nm_f32mv(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                    int rows, int cols) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float4* w = (const float4*)(W + (size_t)r * cols);
    const float4* xv = (const float4*)x;
    float a = 0.0f;
    for (int j = lane; j < (cols >> 2); j += 32) {
        float4 p = w[j], q = xv[j];
        a += p.x * q.x + p.y * q.y + p.z * q.z + p.w * q.w;
    }
    a = wsum(a);
    if (lane == 0) y[r] = a;
}

// ── the top-k of the router (rank by sigmoid + bias, ties to the lower
// index) and the weights: sigmoid, over their sum when `norm`, times
// `scale`. A block of 256 a row (n ≤ 256, k ≤ 16).
extern "C" __global__ void nm_route(const float* __restrict__ lg, const float* __restrict__ bias, int n, int k,
                                    float scale, int norm, int* __restrict__ sel, float* __restrict__ sw) {
    __shared__ float c[256];
    __shared__ int s[16];
    const int t = threadIdx.x;
    lg += blockIdx.x * n;
    sel += blockIdx.x * k;
    sw += blockIdx.x * k;
    if (t < n) c[t] = sigm(lg[t]) + bias[t];
    __syncthreads();
    if (t < n) {
        const float ci = c[t];
        int rank = 0;
        for (int j = 0; j < n; j++) {
            const float cj = c[j];
            if (cj > ci || (cj == ci && j < t)) rank++;
        }
        if (rank < k) s[rank] = t;
    }
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < k; i++) sum += sigm(lg[s[i]]);
        const float den = norm ? sum + 1e-20f : 1.0f;
        for (int i = 0; i < k; i++) {
            sel[i] = s[i];
            sw[i] = sigm(lg[s[i]]) / den * scale;
        }
    }
}

// ── Mamba-2 step of one head (block of 256, head_dim 64): the depthwise conv
// (kernel 4) + SiLU of the head's x channels and its group's B/C channels,
// then the selective scan. The head shifts the ring of its own x channels;
// the B/C channels, read by every head of the group, are shifted by
// `nm_gnorm`. State [head][state][head_dim]; par = [A | D | dt_bias].
extern "C" __global__ void nm_scan(const float* __restrict__ zx, const float* __restrict__ cw,
                                   const float* __restrict__ cb, float* __restrict__ ring, float* __restrict__ st,
                                   const float* __restrict__ par, float* __restrict__ y, int inner, int dt_off, int ng,
                                   int ns, int hpg, int hdim, int nh, int cdim) {
    __shared__ float sb[256];
    __shared__ float sc[256];
    __shared__ float sx[64];
    __shared__ float part[256];
    const int h = blockIdx.x, lid = threadIdx.x;
    const int g = h / hpg;
    const int n = cdim;
    for (int j = lid; j < hdim + 2 * ns; j += 256) {
        int c;
        if (j >= hdim + ns) {
            c = inner + ng * ns + g * ns + (j - hdim - ns);
        } else if (j >= hdim) {
            c = inner + g * ns + (j - hdim);
        } else {
            c = h * hdim + j;
        }
        const float xv = zx[inner + c];
        const float r0 = ring[c], r1 = ring[n + c], r2 = ring[2 * n + c];
        const int w = c * 4;
        const float acc = cb[c] + cw[w] * r0 + cw[w + 1] * r1 + cw[w + 2] * r2 + cw[w + 3] * xv;
        const float v = acc / (1.0f + expf(-acc));
        if (j < hdim) {
            sx[j] = v;
            ring[c] = r1;
            ring[n + c] = r2;
            ring[2 * n + c] = xv;
        } else if (j < hdim + ns) {
            sb[j - hdim] = v;
        } else {
            sc[j - hdim - ns] = v;
        }
    }
    __syncthreads();
    const int p = lid & 63, kq = lid >> 6;
    const float raw = zx[dt_off + h] + par[2 * nh + h];
    float dt = logf(1.0f + expf(raw));
    if (raw > 20.0f) dt = raw;
    if (raw < -15.0f) dt = expf(raw);
    const float da = expf(dt * par[h]);
    const float x = sx[p];
    const float dx = dt * x;
    float acc = 0.0f;
    const int q = ns >> 2;
    const int base = h * ns * hdim + p;
    for (int kk = kq * q; kk < (kq + 1) * q; kk++) {
        const int i = base + kk * hdim;
        const float v = da * st[i] + dx * sb[kk];
        st[i] = v;
        acc += v * sc[kk];
    }
    part[lid] = acc;
    __syncthreads();
    if (kq == 0) y[h * hdim + p] = part[p] + part[64 + p] + part[128 + p] + part[192 + p] + par[nh + h] * x;
}

// ── out = groupRMS(y · silu(z)) · w over groups of `gs` (block (group, row);
// a row's z at zx + row · zx_stride);
// the blocks also shift the conv ring's channels [lo, hi) (Mamba's B/C):
// ring[0] ← ring[1] ← ring[2] ← zx[off + c].
extern "C" __global__ void nm_gnorm(const float* __restrict__ y, const float* __restrict__ zx,
                                    const float* __restrict__ w, float* __restrict__ out, int gs, float eps,
                                    float* __restrict__ ring, int lo, int hi, int n, int off, int zx_stride) {
    __shared__ float red[8];
    const int g = blockIdx.x;
    const size_t row = blockIdx.y, inner = (size_t)gridDim.x * gs;
    y += row * inner;
    out += row * inner;
    zx += row * zx_stride;
    const int b = g * gs;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < gs; i += 256) {
        const float v = y[b + i] * silu(zx[b + i]);
        acc += v * v;
    }
    acc = wsum(acc);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += red[i];
    const float inv = rsqrtf(tot / (float)gs + eps);
    for (int i = threadIdx.x; i < gs; i += 256) {
        const float v = y[b + i] * silu(zx[b + i]);
        out[b + i] = v * inv * w[b + i];
    }
    for (int c = lo + blockIdx.x * 256 + threadIdx.x; c < hi; c += gridDim.x * 256) {
        ring[c] = ring[n + c];
        ring[n + c] = ring[2 * n + c];
        ring[2 * n + c] = zx[off + c];
    }
}

// ── GQA attention, split-K partials. Block (kv head · 4-head block, split,
// row): the blocks of one kv head's split sit side by side, so its keys and
// values are read once from memory and then from L2. Row t sits at position
// pos0 + t and reads the keys 0..=its position; eight warps walk the split's
// positions; a lane owns 4 dims of each of the 4 heads (hd = 128); the
// warps' partials merge in shared memory. Partial per (row, split, head):
// acc[hd], max, sum.
extern "C" __global__ void nm_attn(const float* __restrict__ q, const float* __restrict__ kc,
                                   const float* __restrict__ vc, float* __restrict__ part, int nh, int nkv, int hd,
                                   int pos0, float scale) {
    const int rep = nh / nkv;
    const int hb = rep >> 2;
    const int g = blockIdx.x / hb;
    const int h0 = g * rep + (blockIdx.x % hb) * 4;
    const int s = blockIdx.y, t = blockIdx.z;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int npos = pos0 + t + 1;
    const int chunk = (npos + gridDim.y - 1) / gridDim.y;
    q += (size_t)t * nh * hd;
    part += (size_t)t * gridDim.y * nh * (hd + 2);
    const int d4 = hd >> 2;
    const float4* q4 = (const float4*)q;
    const float4* k4 = (const float4*)kc;
    const float4* v4 = (const float4*)vc;
    float4 qq[4];
    for (int i = 0; i < 4; i++) {
        float4 t = q4[(h0 + i) * d4 + lane];
        qq[i] = make_float4(t.x * scale, t.y * scale, t.z * scale, t.w * scale);
    }
    float4 a[4];
    float m[4], l[4];
    for (int i = 0; i < 4; i++) {
        a[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m[i] = -1e30f;
        l[i] = 0.0f;
    }
    const int start = s * chunk;
    const int end = min(start + chunk, npos);
    for (int j = start + w; j < end; j += 8) {
        const float4 kk = k4[(j * nkv + g) * d4 + lane];
        const float4 vv = v4[(j * nkv + g) * d4 + lane];
        for (int i = 0; i < 4; i++) {
            const float sc = wsum(qq[i].x * kk.x + qq[i].y * kk.y + qq[i].z * kk.z + qq[i].w * kk.w);
            const float mn = fmaxf(m[i], sc);
            const float al = expf(m[i] - mn);
            const float pp = expf(sc - mn);
            l[i] = l[i] * al + pp;
            a[i].x = a[i].x * al + pp * vv.x;
            a[i].y = a[i].y * al + pp * vv.y;
            a[i].z = a[i].z * al + pp * vv.z;
            a[i].w = a[i].w * al + pp * vv.w;
            m[i] = mn;
        }
    }
    __shared__ float4 sa[8][4][32];
    __shared__ float sm[8][4][2];
    for (int i = 0; i < 4; i++) {
        sa[w][i][lane] = a[i];
        if (lane == 0) {
            sm[w][i][0] = m[i];
            sm[w][i][1] = l[i];
        }
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        const int i = threadIdx.x >> 5, ln = threadIdx.x & 31;
        float mx = -1e30f;
        for (int ww = 0; ww < 8; ww++) mx = fmaxf(mx, sm[ww][i][0]);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float den = 0.0f;
        for (int ww = 0; ww < 8; ww++) {
            const float f = expf(sm[ww][i][0] - mx);
            den += sm[ww][i][1] * f;
            const float4 v = sa[ww][i][ln];
            acc.x += v.x * f;
            acc.y += v.y * f;
            acc.z += v.z * f;
            acc.w += v.w * f;
        }
        const int stride = hd + 2;
        float* o = part + ((size_t)s * nh + h0 + i) * stride;
        o[ln * 4] = acc.x;
        o[ln * 4 + 1] = acc.y;
        o[ln * 4 + 2] = acc.z;
        o[ln * 4 + 3] = acc.w;
        if (ln == 0) {
            o[hd] = mx;
            o[hd + 1] = den;
        }
    }
}

extern "C" __global__ void nm_attn_merge(const float* __restrict__ part, float* __restrict__ o, int nh, int hd,
                                         int nparts) {
    const int h = blockIdx.x, d = threadIdx.x;
    const int stride = hd + 2;
    part += (size_t)blockIdx.y * nparts * nh * stride;
    o += (size_t)blockIdx.y * nh * hd;
    float mx = -1e30f;
    for (int p = 0; p < nparts; p++) mx = fmaxf(mx, part[(p * nh + h) * stride + hd]);
    float den = 0.0f, num = 0.0f;
    for (int p = 0; p < nparts; p++) {
        const int base = (p * nh + h) * stride;
        const float f = expf(part[base + hd] - mx);
        den += part[base + hd + 1] * f;
        num += part[base + d] * f;
    }
    if (d < hd) o[h * hd + d] = num / den;
}

// ── routed experts in q4tp, held on the card (or read in place): block (row
// block, expert of the call). Expert e of the call reads its matrix at
// ex.w[e] and its input at x + ex.at[e] · x_stride, and writes its rows at
// y + ex.at[e] · y_stride. A warp owns 4 rows (`nrep` times); a lane takes a
// group of 32 weights (one uint4 of nibbles) a step. x staged transposed
// ([8][gpr] float4s). act 1 = relu².
struct Ex {
    u64 w[8];
    int at[8];
};
// a nibble n → n − 8 the same way: n under the bits of 2^23, less 2^23 + 8
__device__ __forceinline__ float nib(u32 w, int sh) { return __uint_as_float(((w >> sh) & 15u) | 0x4B000000u) - 8388616.0f; }
__device__ __forceinline__ float dot8(u32 w, float4 a, float4 b) {
    return nib(w, 0) * a.x + nib(w, 4) * a.y + nib(w, 8) * a.z + nib(w, 12) * a.w + nib(w, 16) * b.x +
           nib(w, 20) * b.y + nib(w, 24) * b.z + nib(w, 28) * b.w;
}
extern "C" __global__ void nm_bank4(Ex ex, const float* __restrict__ x, int x_stride, float* __restrict__ y,
                                    int y_stride, int rows, int gpr, int act, int nrep) {
    extern __shared__ float4 bx[];
    const int e = blockIdx.y;
    const int at = ex.at[e];
    const unsigned char* W = (const unsigned char*)ex.w[e];
    const float4* x4 = (const float4*)(x + (size_t)at * x_stride);
    const int c4 = gpr * 8;
    for (int i = threadIdx.x; i < c4; i += 256) bx[(i & 7) * gpr + (i >> 3)] = x4[i];
    __syncthreads();
    const uint4* nb = (const uint4*)W;
    const u32* params = (const u32*)(W + (size_t)rows * gpr * 16);
    const unsigned char* codes = W + (size_t)rows * gpr * 16 + (size_t)rows * 4;
    const int cstride = (gpr * 5 + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int rep = 0; rep < nrep; rep++) {
        const int row0 = ((blockIdx.x * nrep + rep) * 8 + warp) * 4;
        if (row0 >= rows) break;
        float acc[4];
        int rr[4];
        float lo[4], st[4];
        for (int i = 0; i < 4; i++) {
            rr[i] = min(row0 + i, rows - 1);
            const u32 pw = params[rr[i]];
            lo[i] = h2f((u16)(pw & 0xFFFFu));
            st[i] = h2f((u16)(pw >> 16));
            acc[i] = 0.0f;
        }
        for (int g = lane; g < gpr; g += 32) {
            const float4 x0 = bx[g], x1 = bx[gpr + g], x2 = bx[2 * gpr + g], x3 = bx[3 * gpr + g];
            const float4 x5 = bx[4 * gpr + g], x6 = bx[5 * gpr + g], x7 = bx[6 * gpr + g], x8 = bx[7 * gpr + g];
            const int bit = g * 5;
            for (int i = 0; i < 4; i++) {
                const uint4 nw = nb[(size_t)rr[i] * gpr + g];
                const unsigned char* cb = codes + (size_t)rr[i] * cstride + (bit >> 3);
                const u32 code = (((u32)cb[0] | ((u32)cb[1] << 8)) >> (bit & 7)) & 31u;
                const float d = dot8(nw.x, x0, x1) + dot8(nw.y, x2, x3) + dot8(nw.z, x5, x6) + dot8(nw.w, x7, x8);
                acc[i] += exp2f(lo[i] + (float)code * st[i]) * d;
            }
        }
        for (int i = 0; i < 4; i++) acc[i] = wsum(acc[i]);
        if (lane < 4 && row0 + lane < rows) {
            const float v = lane == 0 ? acc[0] : lane == 1 ? acc[1] : lane == 2 ? acc[2] : acc[3];
            y[(size_t)at * y_stride + row0 + lane] = act == 1 ? relu2(v) : v;
        }
    }
}

// ── nm_bank4 with every load of a warp's rows issued before any math: rows
// of at most 96 groups (3 per lane) take three steps' nibbles and codes into
// registers at once (the decode experts' rows are short: 84 and 58 groups,
// so the loop above keeps under half the loads in flight).
extern "C" __global__ void nm_bank4p(Ex ex, const float* __restrict__ x, int x_stride, float* __restrict__ y,
                                     int y_stride, int rows, int gpr, int act, int nrep) {
    extern __shared__ float4 bx[];
    const int e = blockIdx.y;
    const int at = ex.at[e];
    const unsigned char* W = (const unsigned char*)ex.w[e];
    const float4* x4 = (const float4*)(x + (size_t)at * x_stride);
    const int c4 = gpr * 8;
    for (int i = threadIdx.x; i < c4; i += 256) bx[(i & 7) * gpr + (i >> 3)] = x4[i];
    __syncthreads();
    const uint4* nb = (const uint4*)W;
    const u32* params = (const u32*)(W + (size_t)rows * gpr * 16);
    const unsigned char* codes = W + (size_t)rows * gpr * 16 + (size_t)rows * 4;
    const int cstride = (gpr * 5 + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int rep = 0; rep < nrep; rep++) {
        const int row0 = ((blockIdx.x * nrep + rep) * 8 + warp) * 4;
        if (row0 >= rows) break;
        int rr[4];
        for (int i = 0; i < 4; i++) rr[i] = min(row0 + i, rows - 1);
        uint4 nw[3][4];
        u32 cw[3][4];
#pragma unroll
        for (int it = 0; it < 3; it++) {
            const int g = lane + it * 32;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                if (g < gpr) {
                    nw[it][i] = nb[(size_t)rr[i] * gpr + g];
                    const unsigned char* cb = codes + (size_t)rr[i] * cstride + ((g * 5) >> 3);
                    cw[it][i] = (u32)cb[0] | ((u32)cb[1] << 8);
                } else {
                    nw[it][i] = make_uint4(0u, 0u, 0u, 0u);
                    cw[it][i] = 0u;
                }
            }
        }
        float acc[4], lo[4], st[4];
        for (int i = 0; i < 4; i++) {
            const u32 pw = params[rr[i]];
            lo[i] = h2f((u16)(pw & 0xFFFFu));
            st[i] = h2f((u16)(pw >> 16));
            acc[i] = 0.0f;
        }
#pragma unroll
        for (int it = 0; it < 3; it++) {
            const int g = lane + it * 32;
            if (g < gpr) {
                const float4 x0 = bx[g], x1 = bx[gpr + g], x2 = bx[2 * gpr + g], x3 = bx[3 * gpr + g];
                const float4 x5 = bx[4 * gpr + g], x6 = bx[5 * gpr + g], x7 = bx[6 * gpr + g], x8 = bx[7 * gpr + g];
                const int sh = (g * 5) & 7;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const uint4 w = nw[it][i];
                    const u32 code = (cw[it][i] >> sh) & 31u;
                    const float d = dot8(w.x, x0, x1) + dot8(w.y, x2, x3) + dot8(w.z, x5, x6) + dot8(w.w, x7, x8);
                    acc[i] += exp2f(lo[i] + (float)code * st[i]) * d;
                }
            }
        }
        for (int i = 0; i < 4; i++) acc[i] = wsum(acc[i]);
        if (lane < 4 && row0 + lane < rows) {
            const float v = lane == 0 ? acc[0] : lane == 1 ? acc[1] : lane == 2 ? acc[2] : acc[3];
            y[(size_t)at * y_stride + row0 + lane] = act == 1 ? relu2(v) : v;
        }
    }
}

// ── routed experts in q8_2f, held on the card: block (row block, expert of
// the call), the same `Ex` as nm_bank4. x · cs staged transposed as in nm_q8;
// a warp takes two rows at a time, `rpw` pairs. act 1 = relu².
extern "C" __global__ void nm_bank8(Ex ex, const float* __restrict__ x, int x_stride, float* __restrict__ y,
                                    int y_stride, int rows, int cols, int act, int rpw) {
    extern __shared__ float4 xs[];
    const int e = blockIdx.y;
    const int at = ex.at[e];
    const unsigned char* W = (const unsigned char*)ex.w[e];
    const u16* rs = (const u16*)(W + (size_t)rows * cols);
    const u16* cs = rs + rows;
    const int c16 = cols >> 4;
    const float4* x4 = (const float4*)(x + (size_t)at * x_stride);
    for (int i = threadIdx.x; i < (cols >> 2); i += 256) {
        float4 v = x4[i];
        v.x *= h2f(cs[i * 4]);
        v.y *= h2f(cs[i * 4 + 1]);
        v.z *= h2f(cs[i * 4 + 2]);
        v.w *= h2f(cs[i * 4 + 3]);
        xs[(i & 3) * c16 + (i >> 2)] = v;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int rp = 0; rp < rpw; rp++) {
        const int r0 = ((blockIdx.x * rpw + rp) * 8 + warp) * 2;
        if (r0 >= rows) break;
        const int r1 = min(r0 + 1, rows - 1);
        const uint4* w0 = (const uint4*)(W + (size_t)r0 * cols);
        const uint4* w1 = (const uint4*)(W + (size_t)r1 * cols);
        float a0 = 0.0f, a1 = 0.0f;
        int j = lane;
        for (; j + 32 < c16; j += 64) {
            uint4 p = w0[j], q = w1[j], p2 = w0[j + 32], q2 = w1[j + 32];
            float4 xa = xs[j], xb = xs[c16 + j], xc = xs[2 * c16 + j], xd = xs[3 * c16 + j];
            a0 += dot4i8(p.x, xa) + dot4i8(p.y, xb) + dot4i8(p.z, xc) + dot4i8(p.w, xd);
            a1 += dot4i8(q.x, xa) + dot4i8(q.y, xb) + dot4i8(q.z, xc) + dot4i8(q.w, xd);
            int j2 = j + 32;
            xa = xs[j2];
            xb = xs[c16 + j2];
            xc = xs[2 * c16 + j2];
            xd = xs[3 * c16 + j2];
            a0 += dot4i8(p2.x, xa) + dot4i8(p2.y, xb) + dot4i8(p2.z, xc) + dot4i8(p2.w, xd);
            a1 += dot4i8(q2.x, xa) + dot4i8(q2.y, xb) + dot4i8(q2.z, xc) + dot4i8(q2.w, xd);
        }
        if (j < c16) {
            uint4 p = w0[j], q = w1[j];
            float4 xa = xs[j], xb = xs[c16 + j], xc = xs[2 * c16 + j], xd = xs[3 * c16 + j];
            a0 += dot4i8(p.x, xa) + dot4i8(p.y, xb) + dot4i8(p.z, xc) + dot4i8(p.w, xd);
            a1 += dot4i8(q.x, xa) + dot4i8(q.y, xb) + dot4i8(q.z, xc) + dot4i8(q.w, xd);
        }
        a0 = wsum(a0);
        a1 = wsum(a1);
        if (lane < 2 && r0 + lane < rows) {
            const int r = r0 + lane;
            const float v = (lane == 0 ? a0 : a1) * h2f(rs[r]);
            y[(size_t)at * y_stride + r] = act == 1 ? relu2(v) : v;
        }
    }
}

// ════ a prompt's chunk of rows ════

// ── a q8_2f matrix's rows [lo, lo + n) as f32 with both scales folded in
extern "C" __global__ void nm_deq8(const unsigned char* __restrict__ W, float* __restrict__ out, int rows, int cols,
                                   int lo, int n) {
    const u16* rs = (const u16*)(W + (size_t)rows * cols);
    const u16* cs = rs + rows;
    const size_t total = (size_t)n * cols;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < total; i += (size_t)gridDim.x * 256) {
        const int r = lo + (int)(i / cols), c = (int)(i % cols);
        const signed char q = (signed char)W[(size_t)r * cols + c];
        out[i] = (float)q * h2f(rs[r]) * h2f(cs[c]);
    }
}

extern "C" __global__ void nm_relu2(float* __restrict__ p, int n) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) p[i] = relu2(p[i]);
}

// ── the depthwise conv (kernel 4) + SiLU of a chunk's x/B/C channels: row t's
// taps are the inputs of rows t−3..t, the ring's before the chunk. xbc
// [n][cdim]; zx rows [n][zs], the channels from `inner`.
extern "C" __global__ void nm_conv_n(const float* __restrict__ zx, const float* __restrict__ cw,
                                     const float* __restrict__ cb, const float* __restrict__ ring,
                                     float* __restrict__ xbc, int n, int inner, int cdim, int zs) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= cdim) return;
    const int t = blockIdx.y;
    float v[4];
    for (int j = 0; j < 4; j++) {
        const int s = t - 3 + j;
        v[j] = s >= 0 ? zx[(size_t)s * zs + inner + c] : ring[(3 + s) * cdim + c];
    }
    const float acc = cb[c] + cw[c * 4] * v[0] + cw[c * 4 + 1] * v[1] + cw[c * 4 + 2] * v[2] + cw[c * 4 + 3] * v[3];
    xbc[(size_t)t * cdim + c] = acc / (1.0f + expf(-acc));
}

// ── the conv ring after a chunk of n rows: the last three inputs
extern "C" __global__ void nm_ring_n(const float* __restrict__ zx, float* __restrict__ ring, int n, int inner, int cdim,
                                     int zs) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= cdim) return;
    float seq[3];
    for (int j = 0; j < 3; j++) {
        const int s = n - 3 + j;
        seq[j] = s >= 0 ? zx[(size_t)s * zs + inner + c] : ring[(3 + s) * cdim + c];
    }
    for (int j = 0; j < 3; j++) ring[j * cdim + c] = seq[j];
}

// ── the selective scan of a chunk, one head a block (head_dim 64, 256
// threads): the state lives in registers across the rows (a thread owns
// position p of the head and a quarter of the states).
extern "C" __global__ void nm_scan_n(const float* __restrict__ zx, const float* __restrict__ xbc,
                                     float* __restrict__ st, const float* __restrict__ par, float* __restrict__ y,
                                     int n, int inner, int dt_off, int ng, int ns, int hpg, int hdim, int nh, int cdim,
                                     int zs) {
    __shared__ float sb[256];
    __shared__ float sc[256];
    __shared__ float sx[64];
    __shared__ float part[256];
    const int h = blockIdx.x, lid = threadIdx.x;
    const int g = h / hpg;
    const int p = lid & 63, kq = lid >> 6;
    // SQ = ns / 4, a compile-time constant: the states stay in registers
    const int q = SQ;
    float s[SQ];
    const int base = h * ns * hdim + p;
#pragma unroll
    for (int i = 0; i < SQ; i++) s[i] = st[base + (kq * q + i) * hdim];
    const float A = par[h], D = par[nh + h], bias = par[2 * nh + h];
    for (int t = 0; t < n; t++) {
        const float* r = xbc + (size_t)t * cdim;
        for (int j = lid; j < hdim + 2 * ns; j += 256) {
            if (j < hdim) {
                sx[j] = r[h * hdim + j];
            } else if (j < hdim + ns) {
                sb[j - hdim] = r[inner + g * ns + (j - hdim)];
            } else {
                sc[j - hdim - ns] = r[inner + ng * ns + g * ns + (j - hdim - ns)];
            }
        }
        __syncthreads();
        const float raw = zx[(size_t)t * zs + dt_off + h] + bias;
        float dt = logf(1.0f + expf(raw));
        if (raw > 20.0f) dt = raw;
        if (raw < -15.0f) dt = expf(raw);
        const float da = expf(dt * A);
        const float x = sx[p];
        const float dx = dt * x;
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < SQ; i++) {
            const int kk = kq * q + i;
            s[i] = da * s[i] + dx * sb[kk];
            acc += s[i] * sc[kk];
        }
        part[lid] = acc;
        __syncthreads();
        if (kq == 0) y[(size_t)t * inner + h * hdim + p] = part[p] + part[64 + p] + part[128 + p] + part[192 + p] + D * x;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < SQ; i++) st[base + (kq * q + i) * hdim] = s[i];
}

// ── routed experts in q4tp over a chunk's rows: block (row block, expert of
// the call). Expert j: matrix d[j].w, its places list[d[j].off .. + d[j].n];
// place p reads x + (p / xdiv) · cols and writes y + p · rows. Four places
// at a time are staged transposed ([8][4 places][gpr] float4s: the lanes of
// a warp read consecutive vectors); a warp owns 4 rows.
struct Ed {
    u64 w;
    int off, n;
};
extern "C" __global__ void nm_bank4_n(const Ed* __restrict__ d, const int* __restrict__ list,
                                      const float* __restrict__ x, int xdiv, float* __restrict__ y, int rows, int gpr,
                                      int act) {
    extern __shared__ float4 bx[];
    const Ed e = d[blockIdx.y];
    const unsigned char* W = (const unsigned char*)e.w;
    const int cols = gpr * 32, c4 = gpr * 8;
    const uint4* nb = (const uint4*)W;
    const u32* params = (const u32*)(W + (size_t)rows * gpr * 16);
    const unsigned char* codes = W + (size_t)rows * gpr * 16 + (size_t)rows * 4;
    const int cstride = (gpr * 5 + 7) >> 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int p0 = 0; p0 < e.n; p0 += 4) {
        const int np = min(4, e.n - p0);
        const float4* xp[4];
#pragma unroll
        for (int j = 0; j < 4; j++) xp[j] = (const float4*)(x + (size_t)(list[e.off + p0 + min(j, np - 1)] / xdiv) * cols);
        __syncthreads();
        for (int v = threadIdx.x; v < c4; v += 256) {
            float4 val[4];
#pragma unroll
            for (int j = 0; j < 4; j++) val[j] = xp[j][v];
#pragma unroll
            for (int j = 0; j < 4; j++) bx[((v & 7) * 4 + j) * gpr + (v >> 3)] = val[j];
        }
        __syncthreads();
        for (int rep = 0; rep < NREP; rep++) {
            const int row0 = ((blockIdx.x * NREP + rep) * 8 + warp) * 4;
            if (row0 >= rows) break;
            int rr[4];
            float lo[4], st[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                rr[i] = min(row0 + i, rows - 1);
                const u32 pw = params[rr[i]];
                lo[i] = h2f((u16)(pw & 0xFFFFu));
                st[i] = h2f((u16)(pw >> 16));
            }
            // the places past np repeat the last one and are not written
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
            for (int g = lane; g < gpr; g += 32) {
                const int bit = g * 5;
                uint4 nw[4];
                u32 cw[4];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    nw[i] = nb[(size_t)rr[i] * gpr + g];
                    const unsigned char* cb = codes + (size_t)rr[i] * cstride + (bit >> 3);
                    cw[i] = (u32)cb[0] | ((u32)cb[1] << 8);
                }
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float sc = exp2f(lo[i] + (float)((cw[i] >> (bit & 7)) & 31u) * st[i]);
                    const u32 wv[4] = {nw[i].x, nw[i].y, nw[i].z, nw[i].w};
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        float dd = 0.0f;
#pragma unroll
                        for (int u = 0; u < 4; u++) {
                            const float4 a = bx[((2 * u) * 4 + j) * gpr + g];
                            const float4 b = bx[((2 * u + 1) * 4 + j) * gpr + g];
                            dd += dot8(wv[u], a, b);
                        }
                        acc[i][j] += sc * dd;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j >= np) break;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float v = wsum(acc[i][j]);
                    if (lane == 0 && row0 + i < rows) {
                        const size_t pl = (size_t)list[e.off + p0 + j];
                        y[pl * rows + row0 + i] = act == 1 ? relu2(v) : v;
                    }
                }
            }
        }
    }
}

// ── routed experts in q8_2f over a chunk's rows: nm_bank4_n's contract (the
// same `Ed`, lists and places). Four places at a time, x · cs staged
// transposed ([4][4 places][cols/16] float4s); a warp owns 4 rows and a lane
// one uint4 (16 weights) of each a step.
// one pass of P places from p0 (tiles = P / 4 column ranges, so that the
// staged rows stay within 48 KB); a warp owns Q8R groups of 4 rows
#define Q8R 2
template <int P>
__device__ __forceinline__ void bank8_pass(const Ed& e, const int* __restrict__ list, const float* __restrict__ x, int xdiv,
                                           float* __restrict__ y, int rows, int cols, int act, int p0, int np,
                                           float4* bx) {
    const unsigned char* W = (const unsigned char*)e.w;
    const u16* rs = (const u16*)(W + (size_t)rows * cols);
    const ushort4* cs = (const ushort4*)(rs + rows);
    const int c16 = cols >> 4, tiles = P >> 2;
    const int tg = ((c16 + tiles * 32 - 1) / (tiles * 32)) * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float4* xp[P];
#pragma unroll
    for (int j = 0; j < P; j++) xp[j] = (const float4*)(x + (size_t)(list[e.off + p0 + min(j, np - 1)] / xdiv) * cols);
    float acc[Q8R][4][P];
#pragma unroll
    for (int r = 0; r < Q8R; r++)
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < P; j++) acc[r][i][j] = 0.0f;
    for (int t = 0; t < tiles; t++) {
        const int g0 = t * tg, g1 = min(g0 + tg, c16);
        __syncthreads();
        for (int v = g0 * 4 + threadIdx.x; v < g1 * 4; v += 256) {
            const ushort4 c = cs[v];
            float4 val[P];
#pragma unroll
            for (int j = 0; j < P; j++) val[j] = xp[j][v];
            const float cx = h2f(c.x), cy = h2f(c.y), cz = h2f(c.z), cw = h2f(c.w);
#pragma unroll
            for (int j = 0; j < P; j++)
                bx[((v & 3) * P + j) * tg + (v >> 2) - g0] = make_float4(val[j].x * cx, val[j].y * cy, val[j].z * cz, val[j].w * cw);
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < Q8R; r++) {
            const int row0 = ((blockIdx.x * Q8R + r) * 8 + warp) * 4;
            if (row0 < rows) {
                for (int g = g0 + lane; g < g1; g += 32) {
                    uint4 w[4];
#pragma unroll
                    for (int i = 0; i < 4; i++) w[i] = ((const uint4*)(W + (size_t)min(row0 + i, rows - 1) * cols))[g];
#pragma unroll
                    for (int j = 0; j < P; j++) {
                        const float4 xa = bx[j * tg + g - g0], xb = bx[(P + j) * tg + g - g0];
                        const float4 xc = bx[(2 * P + j) * tg + g - g0], xd = bx[(3 * P + j) * tg + g - g0];
#pragma unroll
                        for (int i = 0; i < 4; i++)
                            acc[r][i][j] += dot4i8(w[i].x, xa) + dot4i8(w[i].y, xb) + dot4i8(w[i].z, xc) + dot4i8(w[i].w, xd);
                    }
                }
            }
        }
    }
    // the places past np repeat the last one and are not written
#pragma unroll
    for (int r = 0; r < Q8R; r++) {
        const int row0 = ((blockIdx.x * Q8R + r) * 8 + warp) * 4;
        if (row0 >= rows) break;
#pragma unroll
        for (int j = 0; j < P; j++) {
            if (j >= np) break;
            const size_t pl = (size_t)list[e.off + p0 + j];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float v = wsum(acc[r][i][j]);
                if (lane == 0 && row0 + i < rows) {
                    const float o = v * h2f(rs[row0 + i]);
                    y[pl * rows + row0 + i] = act == 1 ? relu2(o) : o;
                }
            }
        }
    }
}
extern "C" __global__ void nm_bank8_n(const Ed* __restrict__ d, const int* __restrict__ list,
                                      const float* __restrict__ x, int xdiv, float* __restrict__ y, int rows, int cols,
                                      int act) {
    extern __shared__ float4 bx[];
    const Ed e = d[blockIdx.y];
    int p0 = 0;
    for (; e.n - p0 > 4; p0 += 8) bank8_pass<8>(e, list, x, xdiv, y, rows, cols, act, p0, min(8, e.n - p0), bx);
    for (; p0 < e.n; p0 += 4) bank8_pass<4>(e, list, x, xdiv, y, rows, cols, act, p0, min(4, e.n - p0), bx);
}

// ── rows of the host's experts into their places: dst[idx[j]] = src[j]
extern "C" __global__ void nm_scatter(const float* __restrict__ src, const int* __restrict__ idx,
                                      float* __restrict__ dst, int m, int width) {
    const int j = blockIdx.y;
    if (j >= m) return;
    const size_t to = (size_t)idx[j] * width, from = (size_t)j * width;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < width; i += gridDim.x * 256) dst[to + i] = src[from + i];
}

// ── h[t] += Σ_i sw[t·k + i] · eo[(t·k + i)] (the routed part of a chunk's MoE)
extern "C" __global__ void nm_moe_sum_n(const float* __restrict__ eo, const float* __restrict__ sw,
                                        float* __restrict__ h, int k, int hid) {
    const int t = blockIdx.y;
    for (int r = blockIdx.x * 256 + threadIdx.x; r < hid; r += gridDim.x * 256) {
        float s = h[(size_t)t * hid + r];
        for (int i = 0; i < k; i++) s += sw[t * k + i] * eo[((size_t)t * k + i) * hid + r];
        h[(size_t)t * hid + r] = s;
    }
}
