// Muse Glimmer's vision tower (`gpu_cuda/muse_vit.rs`): f16 operands, an f32 residual (it reaches 2e5, past f16).
// HD, the head's width, is a define: the attention's tile loops are unrolled over it.

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define FULL 0xffffffffu
#define NONE (-1e38f)

__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}

// LayerNorm of x + add, to f16. `add`: the biases of every matrix that wrote into the residual so far, summed once when
// the tower is read: each product then accumulates into the residual without a pass of its own. Grid (n, 1), block 256.
extern "C" __global__ void mv_ln(const float* __restrict__ x, const float* __restrict__ add, const float* __restrict__ w,
                                 const float* __restrict__ b, float eps, u16* __restrict__ out, int n, int d) {
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (t >= n) return;
    __shared__ float part[8];
    const float* xt = x + (size_t)t * d;
    u16* yt = out + (size_t)t * d;
    float mean = 0.0f, inv = 0.0f;
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        float s = 0.0f;
        for (int i = tid; i < d; i += 256) {
            const float v = xt[i] + add[i] - mean;
            s += pass ? v * v : v;
        }
        s = warp_sum(s);
        if (lane == 0) part[warp] = s;
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k++) tot += part[k];
        __syncthreads();
        if (pass) inv = rsqrtf(tot / (float)d + eps); else mean = tot / (float)d;
    }
    for (int i = tid; i < d; i += 256) yt[i] = f2h((xt[i] + add[i] - mean) * inv * w[i] + b[i]);
}

// [rows, 3 * nh * HD] + bias -> head-major planes [nh, n, HD] at row `r0`; q and k rotated by split halves, q scaled.
// Grid (rows, nh), block HD.
extern "C" __global__ void mv_split(const u16* __restrict__ qkv, const float* __restrict__ bias, const float* __restrict__ cs,
                                    const float* __restrict__ sn, float scale, u16* __restrict__ q, u16* __restrict__ k,
                                    u16* __restrict__ v, int r0, int n, int nh) {
    const int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x, half = HD / 2, inner = nh * HD;
    const u16* src = qkv + (size_t)r * 3 * inner + h * HD;
    const float* bs = bias + h * HD;
    const size_t at = ((size_t)h * n + r0 + r) * HD + j;
    const int jr = j < half ? j : j - half, jo = j < half ? j + half : j - half;
    const float c = cs[(size_t)(r0 + r) * half + jr], s = j < half ? -sn[(size_t)(r0 + r) * half + jr] : sn[(size_t)(r0 + r) * half + jr];
    q[at] = f2h(scale * ((h2f(src[j]) + bs[j]) * c + (h2f(src[jo]) + bs[jo]) * s));
    k[at] = f2h((h2f(src[inner + j]) + bs[inner + j]) * c + (h2f(src[inner + jo]) + bs[inner + jo]) * s);
    v[at] = f2h(h2f(src[2 * inner + j]) + bs[2 * inner + j]);
}

// Attention without a stored score matrix. One block: up to 64 query rows of one head against the keys of its span, 32 at
// a time, on the tensor cores (`dsv41_vit.cu`'s kernel for any HD of whole sixteens, f16 operands). `tbl`: three numbers a
// block: the first query row, the span's first row and its end. out [n, nh * HD]. Grid (blocks, nh), block 128.
#if __CUDA_ARCH__ >= 800 && HD % 16 == 0
#define KC (HD / 16)
#define DB (HD / 8)

__device__ __forceinline__ u32 pack2(float a, float b) { return (u32)f2h(a) | ((u32)f2h(b) << 16); }

__device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(128)
mv_attend(const u16* __restrict__ q16, const u16* __restrict__ k16, const u16* __restrict__ v16, u16* __restrict__ out,
          const int* __restrict__ tbl, int n, int nh) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, h = blockIdx.y;
    const int q0 = tbl[3 * blockIdx.x], ka = tbl[3 * blockIdx.x + 1], ke = tbl[3 * blockIdx.x + 2];
    const size_t plane = (size_t)h * n * HD;
    const u16 *qh = q16 + plane, *kh = k16 + plane, *vh = v16 + plane;
    __shared__ u16 Ksh[32 * HD];
    __shared__ u16 Vsh[HD][34];

    const int r0 = q0 + warp * 16 + g, r1 = r0 + 8;
    u32 qr[KC][4];
#pragma unroll
    for (int kc = 0; kc < KC; kc++) {
        const int c0 = kc * 16 + 2 * t, c1 = c0 + 8;
        qr[kc][0] = r0 < ke ? *(const u32*)(qh + (size_t)r0 * HD + c0) : 0u;
        qr[kc][1] = r1 < ke ? *(const u32*)(qh + (size_t)r1 * HD + c0) : 0u;
        qr[kc][2] = r0 < ke ? *(const u32*)(qh + (size_t)r0 * HD + c1) : 0u;
        qr[kc][3] = r1 < ke ? *(const u32*)(qh + (size_t)r1 * HD + c1) : 0u;
    }
    float m0 = NONE, m1 = NONE, l0 = 0.0f, l1 = 0.0f, acc[DB][4];
#pragma unroll
    for (int b = 0; b < DB; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;

    for (int k0 = ka; k0 < ke; k0 += 32) {
#pragma unroll
        for (int it = 0; it < HD / 8; it++) {
            const int u = tid + it * 128, kk = u / (HD / 2), dd = (u % (HD / 2)) * 2, gk = k0 + kk;
            const u32 kv = gk < ke ? *(const u32*)(kh + (size_t)gk * HD + dd) : 0u;
            const u32 vv = gk < ke ? *(const u32*)(vh + (size_t)gk * HD + dd) : 0u;
            *(u32*)(&Ksh[kk * HD + dd]) = kv;
            Vsh[dd][kk] = (u16)(vv & 0xffffu);
            Vsh[dd + 1][kk] = (u16)(vv >> 16);
        }
        __syncthreads();
        float s[4][4];
        float t0 = NONE, t1 = NONE;
#pragma unroll
        for (int nb = 0; nb < 4; nb++) {
            s[nb][0] = s[nb][1] = s[nb][2] = s[nb][3] = 0.0f;
            const u16* row = &Ksh[(nb * 8 + g) * HD];
#pragma unroll
            for (int kc = 0; kc < KC; kc++) mma(s[nb], qr[kc], *(const u32*)(row + kc * 16 + 2 * t), *(const u32*)(row + kc * 16 + 2 * t + 8));
            const int g0 = k0 + nb * 8 + 2 * t;
            if (g0 >= ke) s[nb][0] = s[nb][2] = NONE;
            if (g0 + 1 >= ke) s[nb][1] = s[nb][3] = NONE;
            t0 = fmaxf(t0, fmaxf(s[nb][0], s[nb][1]));
            t1 = fmaxf(t1, fmaxf(s[nb][2], s[nb][3]));
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
            t0 = fmaxf(t0, __shfl_xor_sync(FULL, t0, o));
            t1 = fmaxf(t1, __shfl_xor_sync(FULL, t1, o));
        }
        t0 = fmaxf(t0, m0);
        t1 = fmaxf(t1, m1);
        const float a0 = expf(m0 - t0), a1 = expf(m1 - t1);
        m0 = t0;
        m1 = t1;
#pragma unroll
        for (int b = 0; b < DB; b++) {
            acc[b][0] *= a0;
            acc[b][1] *= a0;
            acc[b][2] *= a1;
            acc[b][3] *= a1;
        }
        float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
        for (int nb = 0; nb < 4; nb++) {
            s[nb][0] = expf(s[nb][0] - m0);
            s[nb][1] = expf(s[nb][1] - m0);
            s[nb][2] = expf(s[nb][2] - m1);
            s[nb][3] = expf(s[nb][3] - m1);
            p0 += s[nb][0] + s[nb][1];
            p1 += s[nb][2] + s[nb][3];
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
            p0 += __shfl_xor_sync(FULL, p0, o);
            p1 += __shfl_xor_sync(FULL, p1, o);
        }
        l0 = l0 * a0 + p0;
        l1 = l1 * a1 + p1;
#pragma unroll
        for (int hk = 0; hk < 2; hk++) {
            const u32 p[4] = {pack2(s[2 * hk][0], s[2 * hk][1]), pack2(s[2 * hk][2], s[2 * hk][3]),
                              pack2(s[2 * hk + 1][0], s[2 * hk + 1][1]), pack2(s[2 * hk + 1][2], s[2 * hk + 1][3])};
            const int at = hk * 16 + 2 * t;
#pragma unroll
            for (int b = 0; b < DB; b++) mma(acc[b], p, *(const u32*)(&Vsh[b * 8 + g][at]), *(const u32*)(&Vsh[b * 8 + g][at + 8]));
        }
        __syncthreads();
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const size_t d = (size_t)nh * HD;
#pragma unroll
    for (int b = 0; b < DB; b++) {
        const int at = h * HD + b * 8 + 2 * t;
        if (r0 < ke) *(u32*)(out + r0 * d + at) = pack2(acc[b][0] * i0, acc[b][1] * i0);
        if (r1 < ke) *(u32*)(out + r1 * d + at) = pack2(acc[b][2] * i1, acc[b][3] * i1);
    }
}
#else
// The same by warps, a query row each, for cards without those instructions. 64 rows a block as above: two warps' worth
// of rows at a time would change the table, so the eight warps walk the span eight times. Grid (blocks, nh), block 256.
extern "C" __global__ void __launch_bounds__(256)
mv_attend(const u16* __restrict__ q16, const u16* __restrict__ k16, const u16* __restrict__ v16, u16* __restrict__ out,
          const int* __restrict__ tbl, int n, int nh) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, h = blockIdx.y;
    const int q0 = tbl[3 * blockIdx.x], ka = tbl[3 * blockIdx.x + 1], ke = tbl[3 * blockIdx.x + 2];
    const size_t plane = (size_t)h * n * HD;
    const u16 *qh = q16 + plane, *kh = k16 + plane, *vh = v16 + plane;
    const int parts = (HD + 31) / 32;
    __shared__ u16 Ksh[32 * HD], Vsh[32 * HD];
    for (int turn = 0; turn < 8; turn++) {
        const int r = q0 + turn * 8 + warp;
        float q[parts], o[parts], m = NONE, l = 0.0f;
#pragma unroll
        for (int i = 0; i < parts; i++) {
            const int c = lane + 32 * i;
            q[i] = r < ke && c < HD ? h2f(qh[(size_t)r * HD + c]) : 0.0f;
            o[i] = 0.0f;
        }
        for (int k0 = ka; k0 < ke; k0 += 32) {
            const int nk = min(32, ke - k0);
            for (int i = tid; i < nk * HD; i += 256) {
                Ksh[i] = kh[(size_t)k0 * HD + i];
                Vsh[i] = vh[(size_t)k0 * HD + i];
            }
            __syncthreads();
            float s[32], mt = m;
            for (int k = 0; k < nk; k++) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < parts; i++)
                    if (lane + 32 * i < HD) dot = fmaf(q[i], h2f(Ksh[k * HD + lane + 32 * i]), dot);
                s[k] = warp_sum(dot);
                mt = fmaxf(mt, s[k]);
            }
            const float a = expf(m - mt);
            m = mt;
            l *= a;
#pragma unroll
            for (int i = 0; i < parts; i++) o[i] *= a;
            for (int k = 0; k < nk; k++) {
                const float p = expf(s[k] - m);
                l += p;
#pragma unroll
                for (int i = 0; i < parts; i++)
                    if (lane + 32 * i < HD) o[i] = fmaf(p, h2f(Vsh[k * HD + lane + 32 * i]), o[i]);
            }
            __syncthreads();
        }
        if (r < ke) {
#pragma unroll
            for (int i = 0; i < parts; i++)
                if (lane + 32 * i < HD) out[(size_t)r * nh * HD + h * HD + lane + 32 * i] = f2h(o[i] / l);
        }
    }
}
#endif

// GELU (the exact one) of h + bias, in place; `bias` 0: none.
extern "C" __global__ void mv_gelu(u16* __restrict__ h, const float* __restrict__ bias, u64 total, int cols) {
    const u64 i = (u64)blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    const float v = h2f(h[i]) + (bias ? bias[i % cols] : 0.0f);
    h[i] = f2h(0.5f * v * (1.0f + erff(v * 0.70710678118654752f)));
}

// The 2x2 merge by channel: out[token][channel * 4 + k] = x[cells[token * 4 + k]][channel]. Grid (tokens, 4), block 256.
extern "C" __global__ void mv_merge(const u16* __restrict__ x, const u32* __restrict__ cells, u16* __restrict__ out, int d) {
    const int t = blockIdx.x, k = blockIdx.y;
    const u16* src = x + (size_t)cells[t * 4 + k] * d;
    u16* dst = out + (size_t)t * d * 4 + k;
    for (int c = threadIdx.x; c < d; c += 256) dst[c * 4] = src[c];
}
