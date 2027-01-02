// ---------------------------------------------------------------- weights first (CMF_QWEN_ASK)
// The small path's biggest readers for a card without programmatic early launch (compute capability 8.x), where every
// launch waits out the one before it and pays the latency of its own chain: the inputs, the ladder, then the weights.
// Here a thread asks for every weight it will use before it does anything else, with loads the compiler may not move
// below the staging, and what a block would have to prepare first is prepared once: the matvecs' inputs are staged
// multiplied and rounded to TF32, the experts' inputs come quantized from the launch that picks the experts. The sums
// are those of `q4_mvh*`, `q4_exp_gu` and `q4_exp_d4`, term by term: the q4tp experts bit for bit, the matvecs bit for
// bit where their blocks split the columns the same way. A100, one row: 25.2 MB of the GDN's input projections 34 -> 25-28 us (a
// bare read of them 20.5), a 2048 x 4096 matvec 16.9 -> 12.1, nine q4tp experts' gate and up 20.5 -> 12.3 (q2tp 20.2 -> 8.0),
// their down 13.9 -> 9.2 (q8_2f 13.8 -> 10.8; its gate and up gain nothing, the bus is busy there already).
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 ask_w4(const void* p) { uint4 v; asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ uint2 ask_w2(const void* p) { uint2 v; asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
__device__ __forceinline__ float4 ask_f4(const void* p) { float4 v; asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ u32 ask_u32(const void* p) { u32 v; asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ u32 ask_u16(const void* p) { u32 v; asm volatile("ld.global.cs.u16 %0, [%1];" : "=r"(v) : "l"(p)); return v; }

// `mvh_q8` with the inputs times the column field in shared memory as TF32 words (dynamic: NB * cols words, then 128 a
// warp for the sums); a job's `rpb` rows make rpb / 16 row groups, each over the columns with its share of the warps.
template <int NB>
__device__ __forceinline__ void mvs_q8(const MvJob& jb, int bx, const float* __restrict__ x, int xstride, int cols)
{
    extern __shared__ u32 xs[];
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5;
    float* red = (float*)(xs + (MV_LO ? 2 : 1) * NB * cols);
    const int row0 = (bx - jb.blk0) * jb.rpb, rg = jb.rpb >> 4, ks = (T >> 5) / rg, grp = warp / ks, kw = warp - grp * ks;
    const int g = lane >> 2, t = lane & 3, nstep = cols >> 6;
    const int s0 = nstep * kw / ks, s1 = nstep * (kw + 1) / ks;
    const int ra = row0 + 16 * grp + g, rb = ra + 8, last = jb.rows - 1;
    const uint4* Wa = (const uint4*)(jb.w + (size_t)min(ra, last) * cols + 16 * t);
    const uint4* Wb = (const uint4*)(jb.w + (size_t)min(rb, last) * cols + 16 * t);
    // two steps of weights in flight, the first ones ahead of the staging
    uint4 wa[2], wb[2];
#pragma unroll
    for (int d = 0; d < 2; d++)
        if (s0 + d < s1) { wa[d] = ask_w4(Wa + 4 * (s0 + d)); wb[d] = ask_w4(Wb + 4 * (s0 + d)); }
    const int gf = tid / (16 * NB), rf = row0 + 16 * gf + (tid - gf * 16 * NB) / NB;
    const float rs0 = tid < rg * 16 * NB && rf < jb.rows ? __ldcs((const float*)jb.aux0 + rf) : 0.0f;
    PDL_PRO();
    const int c4 = cols >> 2;
    for (int i = tid; i < NB * c4; i += 4 * T) {
        float4 a[4], c[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int m = i + k * T;
            if (m < NB * c4) {
                const int n = m / c4, q = m - n * c4;
                a[k] = ((const float4*)(x + (size_t)n * xstride))[q];
                c[k] = ((const float4*)jb.aux1)[q];
            }
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int m = i + k * T;
            if (m < NB * c4) {
                const float4 v = make_float4(a[k].x * c[k].x, a[k].y * c[k].y, a[k].z * c[k].z, a[k].w * c[k].w);
                const uint4 h = make_uint4(tf32_rna(v.x), tf32_rna(v.y), tf32_rna(v.z), tf32_rna(v.w));
                ((uint4*)xs)[m] = h;
                if (MV_LO) ((uint4*)xs)[NB * c4 + m] = make_uint4(tf32_lo(v.x, h.x), tf32_lo(v.y, h.y), tf32_lo(v.z, h.z), tf32_lo(v.w, h.w));
            }
        }
    }
    __syncthreads();
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f}, cl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint4* xw = (const uint4*)(xs + min(g, NB - 1) * cols + 16 * t);
    for (int sb = s0; sb < s1; sb += 2) {
#pragma unroll
        for (int d = 0; d < 2; d++) {
            const int s = sb + d;
            if (s < s1) {
                float fa[16], fb[16];
                q8_dec16(wa[d], fa);
                q8_dec16(wb[d], fb);
                if (s + 2 < s1) { wa[d] = ask_w4(Wa + 4 * (s + 2)); wb[d] = ask_w4(Wb + 4 * (s + 2)); }
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const uint4 v = g < NB ? xw[16 * s + q] : make_uint4(0u, 0u, 0u, 0u);
                    mma_tf32(c, __float_as_uint(fa[4 * q]), __float_as_uint(fb[4 * q]), __float_as_uint(fa[4 * q + 1]), __float_as_uint(fb[4 * q + 1]), v.x, v.y);
                    mma_tf32(c, __float_as_uint(fa[4 * q + 2]), __float_as_uint(fb[4 * q + 2]), __float_as_uint(fa[4 * q + 3]), __float_as_uint(fb[4 * q + 3]), v.z, v.w);
                    if (MV_LO) {
                        const uint4 o = g < NB ? xw[NB * c4 + 16 * s + q] : make_uint4(0u, 0u, 0u, 0u);
                        mma_tf32(cl, __float_as_uint(fa[4 * q]), __float_as_uint(fb[4 * q]), __float_as_uint(fa[4 * q + 1]), __float_as_uint(fb[4 * q + 1]), o.x, o.y);
                        mma_tf32(cl, __float_as_uint(fa[4 * q + 2]), __float_as_uint(fb[4 * q + 2]), __float_as_uint(fa[4 * q + 3]), __float_as_uint(fb[4 * q + 3]), o.z, o.w);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) red[(warp * 4 + i) * 32 + lane] = MV_LO ? c[i] + cl[i] : c[i];
    __syncthreads();
    float* y = (float*)jb.y;
    for (int o = tid; o < rg * 16 * NB; o += T) {
        const int gq = o / (16 * NB), rem = o - gq * 16 * NB, i = rem / NB, n = rem - i * NB, r = row0 + 16 * gq + i;
        if (r < jb.rows) {
            const int ln = (i & 7) * 4 + (n >> 1), ri = (i >> 3) * 2 + (n & 1);
            float a = 0.0f;
            for (int k = 0; k < ks; k++) a += red[((gq * ks + k) * 4 + ri) * 32 + ln];
            y[(size_t)n * jb.rows + r] = a * (o == tid ? rs0 : ((const float*)jb.aux0)[r]);
        }
    }
}
// A launch as `q4_mvh*`'s, its jobs q8_2f (kind 7) or f16 rows (kind 17, on the first 256 threads of a block).
#define Q4_MVS(NB) \
    extern "C" __global__ void q4_mvs##NB(MvJob j0, MvJob j1, MvJob j2, MvJob j3, MvJob j4, int njobs, const float* __restrict__ x, int xstride, int cols) \
    { \
        const int bx = blockIdx.x; \
        MvJob jb = j0; \
        if (njobs > 1 && bx >= j1.blk0) jb = j1; \
        if (njobs > 2 && bx >= j2.blk0) jb = j2; \
        if (njobs > 3 && bx >= j3.blk0) jb = j3; \
        if (njobs > 4 && bx >= j4.blk0) jb = j4; \
        if (jb.kind == 7) mvs_q8<NB>(jb, bx, x, xstride, cols); \
        else if (threadIdx.x < 256) mvh_f16<NB>(jb, bx, x, xstride, cols); \
    }

// The vocabulary head over two rows or more: `mvb_contig`'s f32 sums in its order, bit for bit. There every warp takes a row
// of the matrix at a time and reads the staged inputs for that one row; here it takes four, so an input leaves shared
// memory once for four products. 248,320 x 2048 over four inputs 745 -> 575 us, over eight 1415 -> 1103 (one input: the
// bus is busy either way).
template <int NB>
__device__ __forceinline__ void mvf_q8(const MvJob& jb, int bx, const float* __restrict__ x, int xstride, int cols)
{
    extern __shared__ float sh[];
    constexpr int RW = 4, D = 2;
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5, NW = T >> 5, J = cols >> 9;
    const int row0 = (bx - jb.blk0) * jb.rpb + RW * warp, end = min((bx - jb.blk0 + 1) * jb.rpb, jb.rows), last = jb.rows - 1;
    const int steps = row0 < end ? ((end - row0 + RW * NW - 1) / (RW * NW)) * J : 0;
    const u8* W = (const u8*)jb.w + 16 * lane;
    uint4 w[D][RW];
    float rs[RW], rsn[RW];
    auto ask = [&](int d, int s) {
        const int k = s / J, r = row0 + RW * NW * k;
#pragma unroll
        for (int i = 0; i < RW; i++) w[d][i] = ask_w4(W + (size_t)min(r + i, last) * cols + 512 * (s - k * J));
    };
#pragma unroll
    for (int d = 0; d < D; d++) if (d < steps) ask(d, d);
#pragma unroll
    for (int i = 0; i < RW; i++) rs[i] = row0 < end ? __ldcs((const float*)jb.aux0 + min(row0 + i, last)) : 0.0f;
    PDL_PRO();
    const int c4 = cols >> 2;
    for (int m0 = tid; m0 < NB * c4; m0 += 4 * T) {
        float4 a[4], c[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int m = m0 + k * T;
            if (m < NB * c4) {
                const int n = m / c4, q = m - n * c4;
                a[k] = ((const float4*)(x + (size_t)n * xstride))[q];
                c[k] = ((const float4*)jb.aux1)[q];
            }
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int m = m0 + k * T;
            if (m < NB * c4) ((float4*)sh)[m] = make_float4(a[k].x * c[k].x, a[k].y * c[k].y, a[k].z * c[k].z, a[k].w * c[k].w);
        }
    }
    __syncthreads();
    float acc[RW][NB];
#pragma unroll
    for (int i = 0; i < RW; i++)
#pragma unroll
        for (int b = 0; b < NB; b++) acc[i][b] = 0.0f;
    float* y = (float*)jb.y;
    int j = 0, r = row0;
    for (int s0 = 0; s0 < steps; s0 += D) {
#pragma unroll
        for (int d = 0; d < D; d++) {
            const int s = s0 + d;
            if (s >= steps) break;
            uint4 v[RW];
#pragma unroll
            for (int i = 0; i < RW; i++) v[i] = make_uint4(w[d][i].x ^ 0x80808080u, w[d][i].y ^ 0x80808080u, w[d][i].z ^ 0x80808080u, w[d][i].w ^ 0x80808080u);
            if (s + D < steps) ask(d, s + D);
            float a[RW][NB];
            const float4* p = (const float4*)(sh + 16 * (lane + 32 * j));
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float wf[RW][4];
#pragma unroll
                for (int i = 0; i < RW; i++) {
                    const u32 vq = q == 0 ? v[i].x : q == 1 ? v[i].y : q == 2 ? v[i].z : v[i].w;
#pragma unroll
                    for (int k = 0; k < 4; k++) wf[i][k] = __int_as_float((int)__byte_perm(vq, 0x4B000000u, 0x7440u + (u32)k)) - 8388736.0f;
                }
#pragma unroll
                for (int b = 0; b < NB; b++) {
                    const float4 f = p[b * c4 + q];
#pragma unroll
                    for (int i = 0; i < RW; i++) {
                        a[i][b] = fmaf(wf[i][0], f.x, q ? a[i][b] : 0.0f);
                        a[i][b] = fmaf(wf[i][1], f.y, a[i][b]);
                        a[i][b] = fmaf(wf[i][2], f.z, a[i][b]);
                        a[i][b] = fmaf(wf[i][3], f.w, a[i][b]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < RW; i++)
#pragma unroll
                for (int b = 0; b < NB; b++) acc[i][b] += a[i][b];
            if (++j < J) continue;
            // the rows are whole: lane i of the warp writes row i
#pragma unroll
            for (int b = 0; b < NB; b++) {
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < RW; i++) {
                    float t = acc[i][b];
#pragma unroll
                    for (int h = 16; h > 0; h >>= 1) t += __shfl_xor_sync(0xffffffffu, t, h);
                    if (lane == i) o = t * rs[i];
                    acc[i][b] = 0.0f;
                }
                if (lane < RW && r + lane < end) y[(size_t)b * jb.rows + r + lane] = o;
            }
            j = 0;
            r += RW * NW;
            if (r < end)
#pragma unroll
                for (int i = 0; i < RW; i++) rs[i] = __ldcs((const float*)jb.aux0 + min(r + i, last));
        }
    }
}
#define Q4_MVF(NB) \
    extern "C" __global__ void q4_mvf##NB(MvJob j, const float* __restrict__ x, int xstride, int cols) { mvf_q8<NB>(j, blockIdx.x, x, xstride, cols); }

// `stage_q8` with four rounds of the block's reads in flight; `order` of the codes: 0 the q4tp experts', 1 the q2tp ones'
// (`stage_q8_2`), 2 the columns' own (`nv_stage`).
__device__ __forceinline__ void stage_q8a(int* xq, const float* base, int n, int tid, int T, int order)
{
    const int tot = (n >> 5) * 8;
    for (int t0 = tid; t0 < tot; t0 += T * 4) {
        float4 vv[4];
#pragma unroll
        for (int k = 0; k < 4; k++)
            if (t0 + k * T < tot) vv[k] = ask_f4((const float4*)base + t0 + k * T);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int t8 = t0 + k * T;
            if (t8 >= tot) break;
            const unsigned am = __activemask();
            const int gq = t8 >> 3, sub = t8 & 7;
            const float4 v = vv[k];
            float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            m = fmaxf(m, __shfl_xor_sync(am, m, 1));
            m = fmaxf(m, __shfl_xor_sync(am, m, 2));
            m = fmaxf(m, __shfl_xor_sync(am, m, 4));
            const float sc = m > 0.0f ? m / 127.0f : 1.0f, inv = m > 0.0f ? 127.0f / m : 0.0f;
            const int q0 = __float2int_rn(v.x * inv), q1 = __float2int_rn(v.y * inv);
            const int q2 = __float2int_rn(v.z * inv), q3 = __float2int_rn(v.w * inv);
            int sum = q0 + q1 + q2 + q3;
            sum += __shfl_xor_sync(am, sum, 1);
            sum += __shfl_xor_sync(am, sum, 2);
            sum += __shfl_xor_sync(am, sum, 4);
            int* dst = xq + (u64)gq * XQ_G;
            if (order == 2) dst[sub] = pack4(q0, q1, q2, q3);
            else if (order == 1) {
                const u32 p = (u32)pack4(q0, q1, q2, q3);
                const int s = sub & 3;
                u32 o = p & (0xFFu << (8 * s));
#pragma unroll
                for (int x = 1; x < 4; x++) {
                    const int b = s ^ x;
                    o |= (u32)__shfl_xor_sync(am, (int)((p >> (8 * b)) & 0xFFu), x) << (8 * b);
                }
                dst[sub] = (int)o;
            } else {
                const int p0 = __shfl_xor_sync(am, q0, 1), p1 = __shfl_xor_sync(am, q1, 1);
                const int p2 = __shfl_xor_sync(am, q2, 1), p3 = __shfl_xor_sync(am, q3, 1);
                if ((sub & 1) == 0) dst[sub] = pack4(q0, q2, p0, p2);
                else dst[sub] = pack4(p1, p3, q1, q3);
            }
            if (sub == 0) { dst[8] = __float_as_int(sc); dst[9] = sum; }
        }
    }
}
// The host builds the units after it sees the picks. Keep the ordinary warp router's
// normalization (not route_units2_b's) and pack each input once beside it. Block 0
// has a warp for each of up to eight tokens; the CPU still gets the original floats.
extern "C" __global__ void __launch_bounds__(256) q4_route_host_q8(const float* __restrict__ logits, int* __restrict__ picks,
        float* __restrict__ wts, int ne, int R, int topk, float tail, int n, const float* __restrict__ folded, int* __restrict__ xq)
{
    PDL_PRO();
    if (blockIdx.x == 0) {
        if (ne <= 256) route_w<8>(logits, picks, wts, ne, R, topk, tail, nullptr, n);
        else route_w<16>(logits, picks, wts, ne, R, topk, tail, nullptr, n);
    } else {
        const u64 t = blockIdx.x - 1;
        const int hid = 2048;
        stage_q8a(xq + t * (hid >> 5) * XQ_G, folded + t * hid, hid, threadIdx.x, blockDim.x, 0);
    }
}
// `q4_route_units2` in block 0 and, in block 1 + t, token t's row of the experts' input as int8 groups: xq [n][hid / 32][XQ_G].
extern "C" __global__ void __launch_bounds__(256) q4_route_units2x(const float* __restrict__ logits, int* __restrict__ picks,
        float* __restrict__ wts, const unsigned long long* __restrict__ mask_tbl, const unsigned long long* __restrict__ tbl,
        unsigned long long shared, u32* __restrict__ units, int* __restrict__ refs, int n, int ne, int R, float tail,
        int K, int umax, int nsh, u32* __restrict__ meta, const float* __restrict__ folded, int* __restrict__ xq, int hid, int order)
{
    if (blockIdx.x == 0) {
        route_units2_b(logits, picks, wts, mask_tbl, tbl, shared, units, refs, n, ne, R, tail, K, umax, nsh, meta);
    } else {
        const u64 t = blockIdx.x - 1;
        PDL_PRO();
        stage_q8a(xq + t * (hid >> 5) * XQ_G, folded + t * hid, hid, threadIdx.x, blockDim.x, order);
    }
}
// The ladder codes of 32 groups lie in five words: a lane asks for the word its code starts in and takes the next one
// from a lane that has it.
__device__ __forceinline__ u32 ask_code5(const u8* codes, int lane) { return ask_u32(codes + ((lane * 5) >> 5) * 4); }
__device__ __forceinline__ u32 code5(u32 w, int lane) {
    const int bit = lane * 5, sh = bit & 31;
    const u32 hi = __shfl_sync(0xffffffffu, w, min((((bit >> 5) + 1) * 32 + 4) / 5, 31));
    return (sh > 27 ? (w >> sh) | (hi << (32 - sh)) : w >> sh) & 31u;
}
__device__ __forceinline__ int q4_dot_q8(const uint4& w, const uint4& a, const uint4& b) {
    const u32 M = 0x0F0F0F0Fu;
    int s = __dp4a((int)(w.x & M), (int)a.x, 0);
    s = __dp4a((int)((w.x >> 4) & M), (int)a.y, s);
    s = __dp4a((int)(w.y & M), (int)a.z, s);
    s = __dp4a((int)((w.y >> 4) & M), (int)a.w, s);
    s = __dp4a((int)(w.z & M), (int)b.x, s);
    s = __dp4a((int)((w.z >> 4) & M), (int)b.y, s);
    s = __dp4a((int)(w.w & M), (int)b.z, s);
    return __dp4a((int)((w.w >> 4) & M), (int)b.w, s);
}
__device__ __forceinline__ int q2_dot_q8(const uint2& w, const uint4& a, const uint4& b) {
    const u32 M = 0x03030303u;
    int s = __dp4a((int)(w.x & M), (int)a.x, 0);
    s = __dp4a((int)((w.x >> 2) & M), (int)a.y, s);
    s = __dp4a((int)((w.x >> 4) & M), (int)a.z, s);
    s = __dp4a((int)((w.x >> 6) & M), (int)a.w, s);
    s = __dp4a((int)(w.y & M), (int)b.x, s);
    s = __dp4a((int)((w.y >> 2) & M), (int)b.y, s);
    s = __dp4a((int)((w.y >> 4) & M), (int)b.z, s);
    return __dp4a((int)((w.y >> 6) & M), (int)b.w, s);
}
// `q4_exp_gu` (`TWO`: `q4_exp_gu2`) over rows of 2048 = 64 groups, 8 rows of both matrices a block of 256 threads (a row a
// warp), the inputs from `q4_route_units2x`. Grid (inter / 8, U).
template <bool TWO>
__device__ __forceinline__ void exp_gu9_t(const u32* __restrict__ units, const int* __restrict__ xq, float* __restrict__ act, int inter)
{
    __shared__ float lad[16][32];
    PDL_PRO();
    const int gpr = 64, stride = 40, GB = TWO ? 8 : 16, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const uint2 u0 = *(const uint2*)un;
    const u64 slot = (u64)u0.x | ((u64)u0.y << 32);
    if (!slot) return;
    const u64 params_off = (u64)inter * gpr * GB, codes_off = params_off + (u64)inter * 4, sgu = codes_off + (u64)inter * stride;
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    (void)pd;
    const u8 *mg = (const u8*)pg, *mu = (const u8*)pu;
    const int r0 = blockIdx.x * 8, r = r0 + warp;
    uint4 wg[2], wu[2];
    u32 cg[2], cu[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const u64 at = ((u64)r * gpr + 32 * k + lane) * GB, ct = codes_off + (u64)r * stride + 20 * k;
        if (TWO) {
            const uint2 a = ask_w2(mg + at), b = ask_w2(mu + at);
            wg[k].x = a.x; wg[k].y = a.y; wu[k].x = b.x; wu[k].y = b.y;
        } else {
            wg[k] = ask_w4(mg + at);
            wu[k] = ask_w4(mu + at);
        }
        cg[k] = ask_code5(mg + ct, lane);
        cu[k] = ask_code5(mu + ct, lane);
    }
    const u32 pp = tid < 16 ? ask_u32((tid < 8 ? mg : mu) + params_off + (u64)(r0 + (tid & 7)) * 4) : 0u;
    int row[Q4_UR], cnt = 0;
#pragma unroll
    for (int j = 0; j < Q4_UR; j++) row[j] = (int)un[2 + j];
    while (cnt < Q4_UR && row[cnt] >= 0) cnt++;
    if (tid < 16) {
        const u16 lp[2] = {(u16)pp, (u16)(pp >> 16)};
        if (TWO) q2_ladder(lp, lad[tid]);
        else q4_ladder(lp, lad[tid]);
    }
    __syncthreads();
    float lg[2], lu[2];
#pragma unroll
    for (int k = 0; k < 2; k++) { lg[k] = lad[warp][code5(cg[k], lane)]; lu[k] = lad[8 + warp][code5(cu[k], lane)]; }
    for (int j = 0; j < cnt; j++) {
        float a = 0.0f, b = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int* qg = xq + ((u64)row[j] * gpr + 32 * k + lane) * XQ_G;
            const uint4 x0 = *(const uint4*)qg, x1 = *(const uint4*)(qg + 4);
            const uint2 x2 = *(const uint2*)(qg + 8);
            const float sc = __uint_as_float(x2.x);
            if (TWO) {
                a += lg[k] * sc * 0.5f * (float)(2 * q2_dot_q8(make_uint2(wg[k].x, wg[k].y), x0, x1) - 3 * (int)x2.y);
                b += lu[k] * sc * 0.5f * (float)(2 * q2_dot_q8(make_uint2(wu[k].x, wu[k].y), x0, x1) - 3 * (int)x2.y);
            } else {
                a += lg[k] * sc * (float)(q4_dot_q8(wg[k], x0, x1) - 8 * (int)x2.y);
                b += lu[k] * sc * (float)(q4_dot_q8(wu[k], x0, x1) - 8 * (int)x2.y);
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, o);
            b += __shfl_xor_sync(0xffffffffu, b, o);
        }
        if (lane == 0) act[((u64)blockIdx.y * Q4_UR + j) * inter + r] = silu_f(a) * b;
    }
}
extern "C" __global__ void __launch_bounds__(256) q4_exp_gu9(const u32* __restrict__ units, const int* __restrict__ xq,
                                                             float* __restrict__ act, int inter)
{ exp_gu9_t<false>(units, xq, act, inter); }
extern "C" __global__ void __launch_bounds__(256) q4_exp_gu9_2(const u32* __restrict__ units, const int* __restrict__ xq,
                                                               float* __restrict__ act, int inter)
{ exp_gu9_t<true>(units, xq, act, inter); }
// `q4_exp_d4` for units 512 = 16 groups wide: 64 rows a block of 256 threads, four lanes a row, four groups a lane. A
// row's 80 code bits come as the two half words that hold the lane's twenty. Grid (hid / 64, U).
extern "C" __global__ void __launch_bounds__(256) q4_exp_d9(const u32* __restrict__ units, const float* __restrict__ act,
                                                            float* __restrict__ part, int hid, unsigned long long sgu)
{
    __shared__ int xq[Q4_UR * 16 * XQ_G];
    __shared__ float lad[64][32];
    const int inter = 512, gpr = 16, stride = 10, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const uint2 u0 = *(const uint2*)un;
    const u64 slot = (u64)u0.x | ((u64)u0.y << 32);
    if (!slot) { PDL_PRO(); return; }
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    const u8* mat = (const u8*)pd;
    const u64 params_off = (u64)hid * gpr * 16, codes_off = params_off + (u64)hid * 4;
    const int r0 = blockIdx.x * 64, i = warp * 8 + (lane >> 2), sub = lane & 3, r = r0 + i;
    uint4 w[4];
#pragma unroll
    for (int q = 0; q < 4; q++) w[q] = ask_w4(mat + ((u64)r * gpr + sub * 4 + q) * 16);
    const u8* ct = mat + codes_off + (u64)r * stride + 2 * sub;
    const u32 h0 = ask_u16(ct), h1 = ask_u16(ct + 2);
    const u32 pp = tid < 64 ? ask_u32(mat + params_off + (u64)(r0 + tid) * 4) : 0u;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    PDL_PRO();
    stage_q8(xq, act, inter, nullptr, (u64)blockIdx.y * Q4_UR, cnt, tid, blockDim.x);
    if (tid < 64) {
        const u16 lp[2] = {(u16)pp, (u16)(pp >> 16)};
        q4_ladder(lp, lad[tid]);
    }
    __syncthreads();
    const u32 cd = (h0 | h1 << 16) >> (4 * sub);
    float lc[4];
#pragma unroll
    for (int q = 0; q < 4; q++) lc[q] = lad[i][(cd >> (5 * q)) & 31u];
    for (int j = 0; j < cnt; j++) {
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; q++) a += q4_group_q8(w[q], lc[q], xq + (j * gpr + sub * 4 + q) * XQ_G);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        if (sub == 0) part[((u64)blockIdx.y * Q4_UR + j) * hid + r] = a;
    }
}
// A group of 32 NVFP4 weights against a group in the columns' own order: `nv_group` with the group already in registers.
__device__ __forceinline__ float nv_dot_q8(const uint4& w, u32 sc, const uint4& a, const uint4& b, float x) {
    int d0 = __dp4a(nv_i8(w.x), (int)a.x, 0), d1 = __dp4a(nv_i8(w.z), (int)b.x, 0);
    d0 = __dp4a(nv_i8(w.x >> 16), (int)a.y, d0);
    d1 = __dp4a(nv_i8(w.z >> 16), (int)b.y, d1);
    d0 = __dp4a(nv_i8(w.y), (int)a.z, d0);
    d1 = __dp4a(nv_i8(w.w), (int)b.z, d1);
    d0 = __dp4a(nv_i8(w.y >> 16), (int)a.w, d0);
    d1 = __dp4a(nv_i8(w.w >> 16), (int)b.w, d1);
    return 0.5f * x * (lat_ue4m3(sc & 0xFFu) * (float)d0 + lat_ue4m3(sc >> 8) * (float)d1);
}
// `q4_exp_gu5` over rows of 2048 = 64 groups, 8 rows of both matrices a block of 256 threads, the inputs from
// `q4_route_units2x`. Grid (inter / 8, U).
extern "C" __global__ void __launch_bounds__(256) q4_exp_gu9_5(const u32* __restrict__ units, const int* __restrict__ xq,
                                                               float* __restrict__ act, int inter)
{
    PDL_PRO();
    const int hid = 2048, gpr = 64, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const uint2 u0 = *(const uint2*)un;
    const u64 slot = (u64)u0.x | ((u64)u0.y << 32);
    if (!slot) return;
    u64 pg, pu, pd;
    unit_parts(slot, lat_pbytes(inter, hid), pg, pu, pd);
    (void)pd;
    const u8 *mg = (const u8*)pg, *mu = (const u8*)pu;
    const u64 so = (u64)inter * hid / 2, go = so + (u64)inter * hid / 16;
    const int r = blockIdx.x * 8 + warp;
    uint4 wg[2], wu[2];
    u32 cg[2], cu[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const u64 at = (u64)r * gpr + 32 * k + lane;
        wg[k] = ask_w4(mg + at * 16);
        wu[k] = ask_w4(mu + at * 16);
        cg[k] = ask_u16(mg + so + at * 2);
        cu[k] = ask_u16(mu + so + at * 2);
    }
    const float gg = lane == 0 ? __uint_as_float(ask_u32(mg + go)) : 0.0f, gu = lane == 0 ? __uint_as_float(ask_u32(mu + go)) : 0.0f;
    int row[Q4_UR], cnt = 0;
#pragma unroll
    for (int j = 0; j < Q4_UR; j++) row[j] = (int)un[2 + j];
    while (cnt < Q4_UR && row[cnt] >= 0) cnt++;
    for (int j = 0; j < cnt; j++) {
        float a = 0.0f, b = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int* qg = xq + ((u64)row[j] * gpr + 32 * k + lane) * XQ_G;
            const uint4 x0 = *(const uint4*)qg, x1 = *(const uint4*)(qg + 4);
            const float x = __int_as_float(qg[8]);
            a += nv_dot_q8(wg[k], cg[k], x0, x1, x);
            b += nv_dot_q8(wu[k], cu[k], x0, x1, x);
        }
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, o);
            b += __shfl_xor_sync(0xffffffffu, b, o);
        }
        if (lane == 0) act[((u64)blockIdx.y * Q4_UR + j) * inter + r] = silu_f(a * gg) * (b * gu);
    }
}
// `q4_exp_d5` for units 512 wide: eight rows a warp, four lanes a row, four groups a lane. Grid (hid / 64, U).
extern "C" __global__ void __launch_bounds__(256) q4_exp_d9_5(const u32* __restrict__ units, const float* __restrict__ act,
                                                              float* __restrict__ part, int hid, unsigned long long sgu)
{
    __shared__ int xq[Q4_UR * 16 * NV_G];
    const int inter = 512, gpr = 16, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const uint2 u0 = *(const uint2*)un;
    const u64 slot = (u64)u0.x | ((u64)u0.y << 32);
    if (!slot) { PDL_PRO(); return; }
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    const u8* mat = (const u8*)pd;
    const u64 so = (u64)hid * inter / 2, go = so + (u64)hid * inter / 16;
    const int sub = lane & 3, r = blockIdx.x * 64 + warp * 8 + (lane >> 2);
    uint4 w[4];
    u32 sc[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const u64 at = (u64)r * gpr + sub * 4 + q;
        w[q] = ask_w4(mat + at * 16);
        sc[q] = ask_u16(mat + so + at * 2);
    }
    const float glob = sub == 0 ? __uint_as_float(ask_u32(mat + go)) : 0.0f;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    PDL_PRO();
    nv_stage((float*)xq, act, inter, nullptr, (u64)blockIdx.y * Q4_UR, cnt, tid, blockDim.x);
    __syncthreads();
    for (int j = 0; j < cnt; j++) {
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; q++) a += nv_group(w[q], sc[q], (const float*)xq, j * gpr + sub * 4 + q);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        if (sub == 0) part[((u64)blockIdx.y * Q4_UR + j) * hid + r] = a * glob;
    }
}
__device__ __forceinline__ int q8_dot_q8(const uint4& w, const int4& q) {
    return __dp4a((int)w.w, q.w, __dp4a((int)w.z, q.z, __dp4a((int)w.y, q.y, __dp4a((int)w.x, q.x, 0))));
}
// The rows of a q8_2f unit times a matrix's f16 column field as int8 groups of 16, all rounds of the block's reads in flight:
// q [cnt][n / 16] and the scales s, as `q4_exp_gu_q8` stages them.
template <int NR>
__device__ __forceinline__ void stage_q8c(int4* q, float* s, const float* const* xr, const u16* col, int n, int cnt, int tid, int T)
{
    const int c4 = n >> 2, tot = cnt * c4;
    for (int t0 = tid; t0 < tot; t0 += NR * T) {
        float4 xv[NR];
        uint2 cw[NR];
#pragma unroll
        for (int k = 0; k < NR; k++) {
            const int t = t0 + k * T;
            if (t < tot) { const int j = t / c4, m = t - j * c4; xv[k] = ask_f4((const float4*)xr[j] + m); cw[k] = ask_w2((const uint2*)col + m); }
        }
#pragma unroll
        for (int k = 0; k < NR; k++) {
            const int t = t0 + k * T;
            if (t >= tot) break;
            const unsigned am = __activemask();
            const float v0 = xv[k].x * h2f((u16)cw[k].x), v1 = xv[k].y * h2f((u16)(cw[k].x >> 16));
            const float v2 = xv[k].z * h2f((u16)cw[k].y), v3 = xv[k].w * h2f((u16)(cw[k].y >> 16));
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(am, mx, 2));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            ((int*)q)[t] = tube_pack4(__float2int_rn(v0 * inv), __float2int_rn(v1 * inv), __float2int_rn(v2 * inv), __float2int_rn(v3 * inv));
            if ((t & 3) == 0) s[t >> 2] = mx > 0.0f ? mx * (1.0f / 127.0f) : 0.0f;
        }
    }
}
// `q4_exp_d_q8` for units 512 = 32 words wide: a word a lane, eight rows a warp in flight. Grid (hid / (8 warps), U).
extern "C" __global__ void q4_exp_d9_8(const u32* __restrict__ units, const float* __restrict__ act, float* __restrict__ part,
                                       int hid, unsigned long long sgu)
{
    __shared__ int4 xa[Q4_UR * 32];
    __shared__ float sa[Q4_UR * 32];
    const int inter = 512, tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const uint2 u0 = *(const uint2*)un;
    const u64 slot = (u64)u0.x | ((u64)u0.y << 32);
    if (!slot) { PDL_PRO(); return; }
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    const u16* drs = (const u16*)(pd + (u64)hid * inter);
    const int r0 = blockIdx.x * (T >> 2) + warp * 8;
    uint4 w[8];
#pragma unroll
    for (int k = 0; k < 8; k++) w[k] = ask_w4((const uint4*)(pd + (u64)(r0 + k) * inter) + lane);
    const u32 d0 = lane < 8 ? ask_u16(drs + r0 + lane) : 0u;
    int cnt = 0;
    const float* xr[Q4_UR];
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) { xr[cnt] = act + ((u64)blockIdx.y * Q4_UR + cnt) * inter; cnt++; }
    PDL_PRO();
    stage_q8c<1>(xa, sa, xr, drs + hid, inter, cnt, tid, T);
    __syncthreads();
    for (int j = 0; j < cnt; j++) {
        const int4 q = xa[j * 32 + lane];
        const float s = sa[j * 32 + lane];
        float out = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float a = s * (float)q8_dot_q8(w[k], q);
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == k) out = a;
        }
        if (lane < 8) part[((u64)blockIdx.y * Q4_UR + j) * hid + r0 + lane] = out * h2f((u16)d0);
    }
}
#else
#define Q4_MVS(NB) extern "C" __global__ void q4_mvs##NB() { }
#define Q4_MVF(NB) extern "C" __global__ void q4_mvf##NB() { }
extern "C" __global__ void q4_route_units2x() { }
extern "C" __global__ void q4_exp_gu9() { }
extern "C" __global__ void q4_exp_gu9_2() { }
extern "C" __global__ void q4_exp_gu9_5() { }
extern "C" __global__ void q4_exp_d9_5() { }
extern "C" __global__ void q4_exp_d9_8() { }
extern "C" __global__ void q4_exp_d9() { }
#endif
Q4_MVS(1) Q4_MVS(2) Q4_MVS(3) Q4_MVS(4)
Q4_MVF(1) Q4_MVF(2) Q4_MVF(3) Q4_MVF(4) Q4_MVF(5) Q4_MVF(6) Q4_MVF(7) Q4_MVF(8)
