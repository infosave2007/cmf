
// ================================================================ NVFP4 experts
//
// The experts of a file converted with `--quant nvfp4`: gate and up [inter][hid], down [hid][inter], each an `nvfp4`
// payload as the file has it (E2M1 codes, two a byte with the even element in the low nibble; a UE4M3 scale per 16
// elements; one f32 factor), padded to 16 bytes in the slot (`lat_pbytes`). Compiled after `qwen4.cu`, whose helpers it
// uses (`unit_parts`, `lat_*`, `xg_*`, `silu_f`). Three forms of the same product:
//   q4_exp_gu5 / q4_exp_d5   a decode step's or a verify round's units (every card)
//   q4_xg_gu5 / q4_xg_dn5    a prompt chunk's units on f16 tensor cores (sm_80 and later)
//   q4_xf_*                  a prompt chunk's units on Blackwell's FP4 tensor cores: the weights enter the product as they
//                            are stored, the inputs rounded to NVFP4 as well (one term, or two: about 8 bits)
// The FP4 product is the block-scaled `mma` NVIDIA's PTX ISA documents for `mxf4nvf4`; that a prompt's routed experts
// can run on it with the inputs in one or two NVFP4 terms is what Basalt does for the same model
// (github.com/jesdga95/basalt, MIT, Copyright (c) 2026 Jesus Gulfo, after NInfer, Apache-2.0).

__device__ __forceinline__ u32 nv_prmt(u32 a, u32 b, u32 sel) {
    u32 r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}
// The four E2M1 codes of the low half of h -> four signed bytes of twice their values (0 1 2 3 4 6 8 12): the codes are
// byte selectors of the two tables, the signs a byte mask of their bits 3.
__device__ __forceinline__ int nv_i8(u32 h) {
    const u32 sel = h & 0x7777u;
    const u32 p = nv_prmt(0x03020100u, 0x0C080604u, sel), n = nv_prmt(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const u32 m = nv_prmt(h, h << 4, 0x9D8Cu);
    return (int)((p & ~m) | (n & m));
}

#define NV_G 12
// Stage `cnt` rows of n floats (row j at base + row(j) * n) in column order, a group of 32 in NV_G ints: 32 int8 codes
// and the scale amax / 127 (the fast precision), or the floats themselves. 8 threads a group.
__device__ __forceinline__ void nv_stage(float* sh, const float* base, int n, const u32* idx, u64 row0, int cnt, int tid, int T)
{
    const int gpr = n >> 5, tot = cnt * gpr * 8;
    for (int t8 = tid; t8 < tot; t8 += T) {
        const int gq = t8 >> 3, sub = t8 & 7, j = gq / gpr, g = gq - j * gpr;
        const u64 row = idx ? (u64)idx[j] : row0 + j;
        const float4 v = ((const float4*)(base + row * n + g * 32))[sub];
#if EXP_DP4A
        const unsigned am = __activemask();
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        m = fmaxf(m, __shfl_xor_sync(am, m, 1));
        m = fmaxf(m, __shfl_xor_sync(am, m, 2));
        m = fmaxf(m, __shfl_xor_sync(am, m, 4));
        const float sc = m / 127.0f, inv = m > 0.0f ? 127.0f / m : 0.0f;
        int* dst = (int*)sh + (u64)gq * NV_G;
        dst[sub] = pack4(__float2int_rn(v.x * inv), __float2int_rn(v.y * inv), __float2int_rn(v.z * inv), __float2int_rn(v.w * inv));
        if (sub == 0) dst[8] = __float_as_int(sc);
#else
        *(float4*)(sh + (u64)gq * 32 + sub * 4) = v;
#endif
    }
}
// Group gq (32 elements) of the staged rows against the same group of a weight row: 16 code bytes, two scale bytes.
__device__ __forceinline__ float nv_group(const uint4 w, u32 sc, const float* sh, int gq)
{
    const float s0 = lat_ue4m3(sc & 0xFFu), s1 = lat_ue4m3(sc >> 8);
#if EXP_DP4A
    const int* q = (const int*)sh + (u64)gq * NV_G;
    const int4 a = *(const int4*)q, b = *(const int4*)(q + 4);
    int d0 = __dp4a(nv_i8(w.x), a.x, 0), d1 = __dp4a(nv_i8(w.z), b.x, 0);
    d0 = __dp4a(nv_i8(w.x >> 16), a.y, d0);
    d1 = __dp4a(nv_i8(w.z >> 16), b.y, d1);
    d0 = __dp4a(nv_i8(w.y), a.z, d0);
    d1 = __dp4a(nv_i8(w.w), b.z, d1);
    d0 = __dp4a(nv_i8(w.y >> 16), a.w, d0);
    d1 = __dp4a(nv_i8(w.w >> 16), b.w, d1);
    return 0.5f * __int_as_float(q[8]) * (s0 * (float)d0 + s1 * (float)d1);
#else
    const float* x = sh + (u64)gq * 32;
    const u32 ws[4] = {w.x, w.y, w.z, w.w};
    float a[2] = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 32; k++) a[k >> 4] += lat_e2m1((ws[k >> 3] >> (4 * (k & 7))) & 15u) * x[k];
    return s0 * a[0] + s1 * a[1];
#endif
}

// Gate and up of the round's units, as `q4_exp_gu`: act [U * Q4_UR][inter] = silu(gate x) * (up x). Grid (ceil(inter / rb), U).
// The f32 form unpacks into more registers than 512 threads may have each unless it is told so.
#if EXP_DP4A
#define NV_GU_BOUNDS
#else
#define NV_GU_BOUNDS __launch_bounds__(512)
#endif
extern "C" __global__ void NV_GU_BOUNDS q4_exp_gu5(const u32* __restrict__ units, const float* __restrict__ folded,
                                      float* __restrict__ act, int inter, int hid, int rb)
{ PDL_PRO();
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64 slot = (u64)un[0] | ((u64)un[1] << 32);
    if (!slot) return;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    const int gpr = hid >> 5;
    u64 pg, pu, pd;
    unit_parts(slot, lat_pbytes(inter, hid), pg, pu, pd);
    (void)pd;
    const u64 so = (u64)inter * hid / 2;
    const u8 *mg = (const u8*)pg, *mu = (const u8*)pu;
    const float gg = lat_glob(mg, inter, hid), gu = lat_glob(mu, inter, hid);
    const int r0 = blockIdx.x * rb;
    const int nit = (gpr + 31) >> 5;
    const int nz = warp < rb ? ((rb - warp + NW - 1) / NW) * nit : 0;
    uint4 wg[Q4_GW], wu[Q4_GW];
    u32 sg[Q4_GW], su[Q4_GW];
    auto ask = [&](int z0) {
#pragma unroll
        for (int k = 0; k < Q4_GW; k++) {
            const int z = z0 + k;
            if (z < nz) {
                const int q = z / nit, g = lane + 32 * (z - q * nit), r = r0 + warp + q * NW;
                if (r < inter && g < gpr) {
                    const u64 at = (u64)r * gpr + g;
                    wg[k] = ((const uint4*)mg)[at];
                    wu[k] = ((const uint4*)mu)[at];
                    sg[k] = ((const u16*)(mg + so))[at];
                    su[k] = ((const u16*)(mu + so))[at];
                }
            }
        }
    };
    // the first round is asked for before the staging
    ask(0);
    nv_stage(sh, folded, hid, un + 2, 0, cnt, tid, T);
    __syncthreads();
    float ag[Q4_UR], au[Q4_UR];
    for (int j = 0; j < Q4_UR; j++) { ag[j] = 0.0f; au[j] = 0.0f; }
    for (int z0 = 0; z0 < nz; z0 += Q4_GW) {
        if (z0 > 0) ask(z0);
        for (int k = 0; k < Q4_GW; k++) {
            const int z = z0 + k;
            if (z >= nz) break;
            const int q = z / nit, it = z - q * nit, g = lane + 32 * it, r = r0 + warp + q * NW;
            if (r >= inter) break;
            if (g < gpr) {
                for (int j = 0; j < cnt; j++) {
                    ag[j] += nv_group(wg[k], sg[k], sh, j * gpr + g);
                    au[j] += nv_group(wu[k], su[k], sh, j * gpr + g);
                }
            }
            if (it == nit - 1) {
                for (int j = 0; j < cnt; j++) {
                    float a = ag[j], b = au[j];
                    for (int o = 16; o > 0; o >>= 1) {
                        a += __shfl_xor_sync(0xffffffffu, a, o);
                        b += __shfl_xor_sync(0xffffffffu, b, o);
                    }
                    if (lane == 0) act[((u64)blockIdx.y * Q4_UR + j) * inter + r] = silu_f(a * gg) * (b * gu);
                    ag[j] = 0.0f;
                    au[j] = 0.0f;
                }
            }
        }
    }
}

// Down of the round's units, as `q4_exp_d4`: part [U * Q4_UR][hid] = down act. Eight rows a warp at a time, four lanes a
// row, each with a quarter of the row's groups in flight. Grid (ceil(hid / rb), U), rows up to 1024 wide.
extern "C" __global__ void q4_exp_d5(const u32* __restrict__ units, const float* __restrict__ act,
                                     float* __restrict__ part, int inter, int hid, int rb, unsigned long long sgu)
{
    extern __shared__ float sh[];
    const int tid = threadIdx.x, T = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, NW = T >> 5;
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64 slot = (u64)un[0] | ((u64)un[1] << 32);
    if (!slot) { PDL_PRO(); return; }
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    const int gpr = inter >> 5;
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    const u8* mat = (const u8*)pd;
    const u64 so = (u64)hid * inter / 2;
    const float glob = lat_glob(mat, hid, inter);
    const int r0 = blockIdx.x * rb, rr = lane >> 2, sub = lane & 3, GPL = (gpr + 3) >> 2;
    uint4 w[8];
    u32 sc[8];
    auto ask = [&](int r) {
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const int g = sub * GPL + q;
            if (q < GPL && g < gpr) {
                w[q] = ((const uint4*)mat)[(u64)r * gpr + g];
                sc[q] = ((const u16*)(mat + so))[(u64)r * gpr + g];
            }
        }
    };
    // the units are older than the kernel before this one (gate and up): the first rows' weights are read before the
    // wait for its output
    if (warp * 8 + rr < rb && r0 + warp * 8 + rr < hid) ask(r0 + warp * 8 + rr);
    PDL_PRO();
    nv_stage(sh, act, inter, nullptr, (u64)blockIdx.y * Q4_UR, cnt, tid, T);
    __syncthreads();
    for (int base = warp * 8; base < rb; base += NW * 8) {
        const int i = base + rr, r = r0 + i;
        const bool ok = i < rb && r < hid;
        if (ok && base != warp * 8) ask(r);
        for (int j = 0; j < cnt; j++) {
            float a = 0.0f;
            if (ok) {
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const int g = sub * GPL + q;
                    if (q < GPL && g < gpr) a += nv_group(w[q], sc[q], sh, j * gpr + g);
                }
            }
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            a += __shfl_xor_sync(0xffffffffu, a, 2);
            if (ok && sub == 0) part[((u64)blockIdx.y * Q4_UR + j) * hid + r] = a * glob;
        }
    }
}

// The same units on the BF16 tensor cores (`CMF_QWEN_EXP_TC=1`, mma m16n8k16): a weight's E2M1 code times its UE4M3
// scale is exact in BF16 (a few significant bits), the inputs are rounded to BF16, the sums are f32 and the f32 global
// comes last. A block takes 16 * TILES rows of a unit's matrix (gate and up together in q4_exp_gu6), the 8 / TILES
// warps of a row group split the row's groups of 32 and their sums meet in a fixed order. Thread (g, t) reads the
// 16-byte word of group 4s + t of rows g and g + 8, and its mma j takes the codes 4j..4j+3 of that word as the k's
// 2t, 2t+1, 2t+8, 2t+9 (the inputs in the same order): one 128-bit load a word and no shuffle. A byte of two codes
// is a 32-bit BF16 pair from a table of 256 in shared memory.
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ u32 bf16x2_of(float lo, float hi) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ u32 f16x2_of(float lo, float hi) {
    u32 r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
#ifndef NV_TC_F16
#define NV_TC_F16 0
#endif
#ifndef EXP_ACT16
#define EXP_ACT16 0
#endif
#ifndef EXP_X16
#define EXP_X16 0
#endif
#ifndef NV_TC_OVL
#define NV_TC_OVL 1
#endif
#ifndef NV_FAST_DEQ
#define NV_FAST_DEQ 0
#endif
__device__ __forceinline__ u32 bf16x2_mul(u32 a, u32 b) {
    u32 r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
    return r;
}
__device__ __forceinline__ void mma_bf16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 nv_byte(const uint4& w, int b) {
    const u32 v = b < 4 ? w.x : b < 8 ? w.y : b < 12 ? w.z : w.w;
    return (v >> (8 * (b & 3))) & 0xFFu;
}
#if NV_TC_F16 && NV_FAST_DEQ
__device__ __forceinline__ void lat_h2_pair(u32 hw, u32& lo, u32& hi) {
    const u32 hb = __byte_perm(0x3E3C3800u, 0x46444240u, hw & 0x7777u);
    lo = __byte_perm(hb, 0u, 0x1404u) | ((hw & 0x0008u) << 12) | ((hw & 0x0080u) << 24);
    hi = __byte_perm(hb, 0u, 0x3424u) | ((hw & 0x0800u) << 4)  | ((hw & 0x8000u) << 16);
}
__device__ __forceinline__ u32 lat_s2_fast(u32 b) {
    b &= 0x7Fu;
    const u32 h = (b >= 8u && b < 0x7Fu) ? ((b << 7) + 0x2000u) : (u32)f2h(lat_ue4m3(b));
    return h | (h << 16);
}
#endif
// One step of a warp over one matrix: the words of rows g (wa) and g + 8 (wb) with their scale pairs, the inputs xb
// (16 BF16 or f16 pairs of the thread's group), into c.
__device__ __forceinline__ void nv_tc_step(float* c, const u32* tab, const uint4& wa, const uint4& wb, u32 sa, u32 sb, const u32* xb)
{
#if NV_TC_F16 && NV_FAST_DEQ
    (void)tab;
    const u32 ka0 = lat_s2_fast(sa & 0xFFu), ka1 = lat_s2_fast(sa >> 8), kb0 = lat_s2_fast(sb & 0xFFu), kb1 = lat_s2_fast(sb >> 8);
    const u32 wa_u[4] = {wa.x, wa.y, wa.z, wa.w};
    const u32 wb_u[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const u32 ka = j < 4 ? ka0 : ka1, kb = j < 4 ? kb0 : kb1;
        const u32 hwa = (j & 1) ? (wa_u[j >> 1] >> 16) : wa_u[j >> 1];
        const u32 hwb = (j & 1) ? (wb_u[j >> 1] >> 16) : wb_u[j >> 1];
        u32 a0, a2, a1, a3;
        lat_h2_pair(hwa, a0, a2);
        lat_h2_pair(hwb, a1, a3);
        lat_mma(c, lat_hmul2(a0, ka), lat_hmul2(a1, kb), lat_hmul2(a2, ka), lat_hmul2(a3, kb), xb[2 * j], xb[2 * j + 1]);
    }
#elif NV_TC_F16
    (void)tab;
    const u32 ka0 = lat_s2(sa & 0xFFu), ka1 = lat_s2(sa >> 8), kb0 = lat_s2(sb & 0xFFu), kb1 = lat_s2(sb >> 8);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const u32 ka = j < 4 ? ka0 : ka1, kb = j < 4 ? kb0 : kb1;
        lat_mma(c, lat_hmul2(lat_h2(nv_byte(wa, 2 * j)), ka), lat_hmul2(lat_h2(nv_byte(wb, 2 * j)), kb),
                lat_hmul2(lat_h2(nv_byte(wa, 2 * j + 1)), ka), lat_hmul2(lat_h2(nv_byte(wb, 2 * j + 1)), kb), xb[2 * j], xb[2 * j + 1]);
    }
#else
    const float fa0 = lat_ue4m3(sa & 0xFFu), fa1 = lat_ue4m3(sa >> 8), fb0 = lat_ue4m3(sb & 0xFFu), fb1 = lat_ue4m3(sb >> 8);
    const u32 ka0 = bf16x2_of(fa0, fa0), ka1 = bf16x2_of(fa1, fa1), kb0 = bf16x2_of(fb0, fb0), kb1 = bf16x2_of(fb1, fb1);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const u32 ka = j < 4 ? ka0 : ka1, kb = j < 4 ? kb0 : kb1;
        mma_bf16(c, bf16x2_mul(tab[nv_byte(wa, 2 * j)], ka), bf16x2_mul(tab[nv_byte(wb, 2 * j)], kb),
                 bf16x2_mul(tab[nv_byte(wa, 2 * j + 1)], ka), bf16x2_mul(tab[nv_byte(wb, 2 * j + 1)], kb), xb[2 * j], xb[2 * j + 1]);
    }
#endif
}
// The thread's 32 inputs of group gq of row xr (zeros past the unit's rows) as BF16 or f16 pairs.
__device__ __forceinline__ void nv_tc_x(u32* xb, const float* xr, int gq, bool on, float scale = 1.0f) {
#pragma unroll
    for (int q = 0; q < 8; q++) {
        const float4 v = on ? ((const float4*)(xr + (u64)gq * 32))[q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if NV_TC_F16
        xb[2 * q] = f16x2_of(v.x * scale, v.y * scale);
        xb[2 * q + 1] = f16x2_of(v.z * scale, v.w * scale);
#else
        (void)scale;
        xb[2 * q] = bf16x2_of(v.x, v.y);
        xb[2 * q + 1] = bf16x2_of(v.z, v.w);
#endif
    }
}
#if NV_TC_F16 && (EXP_ACT16 || EXP_X16)
__device__ __forceinline__ void nv_tc_x_h16(u32* xb, const u16* xr, int gq, bool on) {
    if (!on) {
#pragma unroll
        for (int q = 0; q < 16; q++) xb[q] = 0u;
        return;
    }
    const uint4* p = (const uint4*)(xr + (u64)gq * 32);
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const uint4 v = p[q];
        xb[4 * q] = v.x;
        xb[4 * q + 1] = v.y;
        xb[4 * q + 2] = v.z;
        xb[4 * q + 3] = v.w;
    }
}
__device__ __forceinline__ void nv_tc_stage_h16(u32* xs, const u16* const* rows, int cnt, int cols) {
    const int q4 = cols >> 2;
#pragma unroll 4
    for (int i = threadIdx.x; i < cnt * q4; i += blockDim.x) {
        const int r = i / q4, p = i - r * q4;
        ((uint2*)xs)[i] = __ldcg((const uint2*)rows[r] + p);
    }
}
#endif
// The unit's input rows as BF16 or f16 pairs in shared memory, once a block (`NV_TC_XS`): row r's pair p at r * cols / 2 + p.
// The rows are fetched coalesced once instead of by every warp in every step, four floats a load and four loads of a
// thread in flight together (`cols` a multiple of 4).
__device__ __forceinline__ void nv_tc_stage(u32* xs, const float* const* rows, int cnt, int cols, float scale = 1.0f) {
    const int q4 = cols >> 2;
#pragma unroll 4
    for (int i = threadIdx.x; i < cnt * q4; i += blockDim.x) {
        const int r = i / q4, p = i - r * q4;
        const float4 v = __ldcg((const float4*)rows[r] + p);
#if NV_TC_F16
        ((uint2*)xs)[i] = make_uint2(f16x2_of(v.x * scale, v.y * scale), f16x2_of(v.z * scale, v.w * scale));
#else
        (void)scale;
        ((uint2*)xs)[i] = make_uint2(bf16x2_of(v.x, v.y), bf16x2_of(v.z, v.w));
#endif
    }
}
// The 16 BF16 pairs of group gq of staged row g (zeros past the rows).
__device__ __forceinline__ void nv_tc_xs(u32* xb, const u32* xs, int g, int gq, bool on, int cols) {
    if (!on) {
#pragma unroll
        for (int q = 0; q < 16; q++) xb[q] = 0u;
        return;
    }
    const uint4* p = (const uint4*)(xs + (u64)g * (cols >> 1) + gq * 16);
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const uint4 v = p[q];
        xb[4 * q] = v.x;
        xb[4 * q + 1] = v.y;
        xb[4 * q + 2] = v.z;
        xb[4 * q + 3] = v.w;
    }
}
#ifndef NV_TC_XS
#define NV_TC_XS 1
#endif
#endif

// Gate and up, as q4_exp_gu5 (act = silu(gate x) * (up x)); grid (inter / (16 * TILES), U), 256 threads.
template <int TILES>
__device__ __forceinline__ void nv_tc_gu(const u32* __restrict__ units, const float* __restrict__ folded, float* __restrict__ act,
                                         int inter, int hid)
{
#if __CUDA_ARCH__ >= 800
    constexpr int KS = 8 / TILES;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if NV_TC_F16
    const u32* tab = nullptr;
#else
    __shared__ u32 tab[256];
    tab[tid] = bf16x2_of(lat_e2m1(tid & 15u), lat_e2m1(tid >> 4));
#endif
    PDL_PRO();
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64 slot = (u64)un[0] | ((u64)un[1] << 32);
    if (!slot) return;
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    const int gpr = hid >> 5;
    u64 pg, pu, pd;
    unit_parts(slot, lat_pbytes(inter, hid), pg, pu, pd);
    (void)pd;
    const u64 so = (u64)inter * hid / 2;
    const u8 *mg = (const u8*)pg, *mu = (const u8*)pu;
    const int tile = warp / KS, kw = warp - tile * KS;
    const int g = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.x * 16 * TILES + 16 * tile;
    const int ra = min(r0 + g, inter - 1), rb = min(r0 + g + 8, inter - 1);
    const int q0 = kw * gpr / KS, q1 = (kw + 1) * gpr / KS;
    const bool on = g < cnt;
#if NV_TC_F16 && EXP_X16
    const u16* xr = (const u16*)folded + (u64)un[2 + (on ? g : 0)] * hid;
#else
    const float* xr = folded + (u64)un[2 + (on ? g : 0)] * hid;
#endif
#if NV_TC_XS
    extern __shared__ u32 xs[];
    {
#if NV_TC_F16 && EXP_X16
        const u16* rows[Q4_UR];
#pragma unroll
        for (int r = 0; r < Q4_UR; r++) rows[r] = (const u16*)folded + (u64)un[2 + (r < cnt ? r : 0)] * hid;
        nv_tc_stage_h16(xs, rows, cnt, hid);
#else
        const float* rows[Q4_UR];
#pragma unroll
        for (int r = 0; r < Q4_UR; r++) rows[r] = folded + (u64)un[2 + (r < cnt ? r : 0)] * hid;
        nv_tc_stage(xs, rows, cnt, hid);
#endif
    }
#endif
#if !NV_TC_F16 || NV_TC_XS
    __syncthreads();
#endif
    float cg[4] = {0.0f, 0.0f, 0.0f, 0.0f}, cu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 wga = make_uint4(0u, 0u, 0u, 0u), wgb = wga;
    u32 sga = 0u, sgb = 0u;
    if (q0 < q1) {
        const u64 at = (u64)ra * gpr + q0 + t, bt = (u64)rb * gpr + q0 + t;
        wga = __ldcs((const uint4*)mg + at);
        wgb = __ldcs((const uint4*)mg + bt);
        sga = ((const u16*)(mg + so))[at];
        sgb = ((const u16*)(mg + so))[bt];
    }
    for (int qb = q0; qb < q1; qb += 4) {
        const int gq = qb + t;
        const u64 at = (u64)ra * gpr + gq, bt = (u64)rb * gpr + gq;
        const uint4 wua = __ldcs((const uint4*)mu + at), wub = __ldcs((const uint4*)mu + bt);
        const u32 sua = ((const u16*)(mu + so))[at], sub = ((const u16*)(mu + so))[bt];
        u32 xb[16];
#if NV_TC_XS
        nv_tc_xs(xb, xs, g, gq, on, hid);
#elif NV_TC_F16 && EXP_X16
        nv_tc_x_h16(xb, xr, gq, on);
#else
        nv_tc_x(xb, xr, gq, on);
#endif
        nv_tc_step(cg, tab, wga, wgb, sga, sgb, xb);
        if (qb + 4 < q1) {
            const u64 nat = (u64)ra * gpr + gq + 4, nbt = (u64)rb * gpr + gq + 4;
            wga = __ldcs((const uint4*)mg + nat);
            wgb = __ldcs((const uint4*)mg + nbt);
            sga = ((const u16*)(mg + so))[nat];
            sgb = ((const u16*)(mg + so))[nbt];
        }
        nv_tc_step(cu, tab, wua, wub, sua, sub, xb);
    }
#if NV_TC_XS && NV_TC_OVL
    __syncthreads();
    float (*red)[2][4][32] = (float (*)[2][4][32])xs;
#else
    __shared__ float red[8][2][4][32];
#endif
#pragma unroll
    for (int i = 0; i < 4; i++) {
        red[warp][0][i][lane] = cg[i];
        red[warp][1][i][lane] = cu[i];
    }
    __syncthreads();
    const float gg = lat_glob(mg, inter, hid), gu = lat_glob(mu, inter, hid);
    for (int o = tid; o < TILES * 16 * cnt; o += blockDim.x) {
        const int tq = o / (16 * cnt), rem = o - tq * 16 * cnt, i = rem / cnt, n = rem - i * cnt;
        const int r = blockIdx.x * 16 * TILES + 16 * tq + i;
        if (r < inter) {
            const int ln = (i & 7) * 4 + (n >> 1), ri = (i >> 3) * 2 + (n & 1);
            float a = 0.0f, b = 0.0f;
            for (int k = 0; k < KS; k++) {
                a += red[tq * KS + k][0][ri][ln];
                b += red[tq * KS + k][1][ri][ln];
            }
            const float out_v = silu_f(a * gg) * (b * gu);
#if NV_TC_F16 && (EXP_ACT16 || EXP_X16)
            ((u16*)act)[((u64)blockIdx.y * Q4_UR + n) * inter + r] = f2h_sat(out_v * (1.0f / 16.0f));
#else
            act[((u64)blockIdx.y * Q4_UR + n) * inter + r] = out_v;
#endif
        }
    }
#endif
}

// Down, as q4_exp_d5 (part = down act); grid (hid / (16 * TILES), U), 256 threads.
template <int TILES>
__device__ __forceinline__ void nv_tc_dn(const u32* __restrict__ units, const float* __restrict__ act, float* __restrict__ part,
                                         int inter, int hid, unsigned long long sgu)
{
#if __CUDA_ARCH__ >= 800
    constexpr int KS = 8 / TILES;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if NV_TC_F16
    const u32* tab = nullptr;
    constexpr float act_inv = 1.0f / 16.0f, act_alpha = 16.0f;
#else
    __shared__ u32 tab[256];
    tab[tid] = bf16x2_of(lat_e2m1(tid & 15u), lat_e2m1(tid >> 4));
    constexpr float act_inv = 1.0f, act_alpha = 1.0f;
#endif
    const u32* un = units + (u64)blockIdx.y * (2 + Q4_UR);
    const u64 slot = (u64)un[0] | ((u64)un[1] << 32);
    if (!slot) { PDL_PRO(); return; }
    int cnt = 0;
    while (cnt < Q4_UR && (int)un[2 + cnt] >= 0) cnt++;
    const int gpr = inter >> 5;
    u64 pg, pu, pd;
    unit_parts(slot, sgu, pg, pu, pd);
    const u8* mat = (const u8*)pd;
    const u64 so = (u64)hid * inter / 2;
    const int tile = warp / KS, kw = warp - tile * KS;
    const int g = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.x * 16 * TILES + 16 * tile;
    const int ra = min(r0 + g, hid - 1), rb = min(r0 + g + 8, hid - 1);
    const int q0 = kw * gpr / KS, q1 = (kw + 1) * gpr / KS;
    const bool on = g < cnt;
#if NV_TC_F16 && EXP_ACT16
    const u16* xr = (const u16*)act + ((u64)blockIdx.y * Q4_UR + (on ? g : 0)) * inter;
#else
    const float* xr = act + ((u64)blockIdx.y * Q4_UR + (on ? g : 0)) * inter;
#endif
    // the units are older than the kernel before this one: the first words are read before the wait for its output
    uint4 wa = make_uint4(0u, 0u, 0u, 0u), wb = wa;
    u32 sa = 0u, sb = 0u;
    if (q0 < q1) {
        const u64 at = (u64)ra * gpr + q0 + t, bt = (u64)rb * gpr + q0 + t;
        wa = __ldcs((const uint4*)mat + at);
        wb = __ldcs((const uint4*)mat + bt);
        sa = ((const u16*)(mat + so))[at];
        sb = ((const u16*)(mat + so))[bt];
    }
    PDL_PRO();
#if NV_TC_XS
    extern __shared__ u32 xs[];
    {
#if NV_TC_F16 && EXP_ACT16
        const u16* rows[Q4_UR];
#pragma unroll
        for (int r = 0; r < Q4_UR; r++) rows[r] = (const u16*)act + ((u64)blockIdx.y * Q4_UR + (r < cnt ? r : 0)) * inter;
        nv_tc_stage_h16(xs, rows, cnt, inter);
#else
        const float* rows[Q4_UR];
#pragma unroll
        for (int r = 0; r < Q4_UR; r++) rows[r] = act + ((u64)blockIdx.y * Q4_UR + (r < cnt ? r : 0)) * inter;
        nv_tc_stage(xs, rows, cnt, inter, act_inv);
#endif
    }
#endif
#if !NV_TC_F16 || NV_TC_XS
    __syncthreads();
#endif
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int qb = q0; qb < q1; qb += 4) {
        const int gq = qb + t;
        uint4 na = wa, nb = wb;
        u32 nsa = sa, nsb = sb;
        if (qb + 4 < q1) {
            const u64 at = (u64)ra * gpr + gq + 4, bt = (u64)rb * gpr + gq + 4;
            na = __ldcs((const uint4*)mat + at);
            nb = __ldcs((const uint4*)mat + bt);
            nsa = ((const u16*)(mat + so))[at];
            nsb = ((const u16*)(mat + so))[bt];
        }
        u32 xb[16];
#if NV_TC_XS
        nv_tc_xs(xb, xs, g, gq, on, inter);
#elif NV_TC_F16 && EXP_ACT16
        nv_tc_x_h16(xb, xr, gq, on);
#else
        nv_tc_x(xb, xr, gq, on, act_inv);
#endif
        nv_tc_step(c, tab, wa, wb, sa, sb, xb);
        wa = na;
        wb = nb;
        sa = nsa;
        sb = nsb;
    }
    const float glob = lat_glob(mat, hid, inter) * act_alpha;
#if NV_TC_XS && NV_TC_OVL
    __syncthreads();
    float (*red)[4][32] = (float (*)[4][32])xs;
#else
    __shared__ float red[8][4][32];
#endif
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][i][lane] = c[i];
    __syncthreads();
    for (int o = tid; o < TILES * 16 * cnt; o += blockDim.x) {
        const int tq = o / (16 * cnt), rem = o - tq * 16 * cnt, i = rem / cnt, n = rem - i * cnt;
        const int r = blockIdx.x * 16 * TILES + 16 * tq + i;
        if (r < hid) {
            const int ln = (i & 7) * 4 + (n >> 1), ri = (i >> 3) * 2 + (n & 1);
            float a = 0.0f;
            for (int k = 0; k < KS; k++) a += red[tq * KS + k][ri][ln];
            part[((u64)blockIdx.y * Q4_UR + n) * hid + r] = a * glob;
        }
    }
#endif
}

#ifndef NV_TC_GT
#define NV_TC_GT 2
#endif
#ifndef NV_TC_DT
#define NV_TC_DT 4
#endif
extern "C" __global__ void __launch_bounds__(256) q4_exp_gu6(const u32* __restrict__ units, const float* __restrict__ folded,
                                                            float* __restrict__ act, int inter, int hid, int rb)
{
    (void)rb;
    nv_tc_gu<NV_TC_GT>(units, folded, act, inter, hid);
}
extern "C" __global__ void __launch_bounds__(256) q4_exp_d6(const u32* __restrict__ units, const float* __restrict__ act,
                                                           float* __restrict__ part, int inter, int hid, int rb, unsigned long long sgu)
{
    (void)rb;
    nv_tc_dn<NV_TC_DT>(units, act, part, inter, hid, sgu);
}

// The same two with everything a block reads asked for at once: the unit's record in three 8-byte loads, both factors
// and both steps of words, scales and inputs, so a block makes one trip to the list and one to the memory where the
// kernels above make a chain of them. Bit for bit the kernels above (the same tensor-core steps in the same order).
// For 2048 x 512 experts with a block of 16 rows of gate and up, 64 of down (`exp_all` in qwen4.rs). A layer's gate and
// up over 4 rows 26.4 -> 24.3 us, over 8 rows 40.0 -> 35.9; at 2 rows the bus is full either way (RTX PRO 6000).
#if __CUDA_ARCH__ >= 800 && NV_TC_F16 && EXP_ACT16 && EXP_X16 && NV_FAST_DEQ
struct NvUnit { u64 slot; int row[4]; int cnt; };
__device__ __forceinline__ NvUnit nv_unit(const u32* un) {
    const uint2* p = (const uint2*)un;
    const uint2 s = p[0], a = p[1], b = p[2];
    NvUnit u;
    u.slot = (u64)s.x | ((u64)s.y << 32);
    u.row[0] = (int)a.x; u.row[1] = (int)a.y; u.row[2] = (int)b.x; u.row[3] = (int)b.y;
    u.cnt = u.row[0] < 0 ? 0 : u.row[1] < 0 ? 1 : u.row[2] < 0 ? 2 : u.row[3] < 0 ? 3 : 4;
    return u;
}
__device__ __forceinline__ void nv_tc_gu_all(const u32* __restrict__ units, const float* __restrict__ folded, float* __restrict__ act,
                                          int inter, int hid)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    PDL_PRO();
    const NvUnit un = nv_unit(units + (u64)blockIdx.y * (2 + Q4_UR));
    if (!un.slot) return;
    const int cnt = un.cnt, gpr = hid >> 5;
    u64 pg, pu, pd;
    unit_parts(un.slot, lat_pbytes(inter, hid), pg, pu, pd);
    (void)pd;
    const u64 so = (u64)inter * hid / 2;
    const u8 *mg = (const u8*)pg, *mu = (const u8*)pu;
    const int r0 = blockIdx.x * 16, ra = r0 + g, rb = ra + 8;
    const bool on = g < cnt;
    const uint4* xr = (const uint4*)((const u16*)folded + (u64)un.row[on ? g : 0] * hid);
    const int q0 = warp * (gpr >> 3), q1 = q0 + (gpr >> 3);
    const bool out = tid < 16 * cnt;
    float gg = 0.0f, gu = 0.0f;
    if (out) { gg = lat_glob(mg, inter, hid); gu = lat_glob(mu, inter, hid); }
    float cg[4] = {0.0f, 0.0f, 0.0f, 0.0f}, cu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int qb = q0; qb < q1; qb += 8) {
        uint4 w[2][4], x[2][4];
        u32 sc[2][4];
#pragma unroll
        for (int s = 0; s < 2; s++) {
            const int gq = qb + 4 * s + t;
            const u64 at = (u64)ra * gpr + gq, bt = (u64)rb * gpr + gq;
            w[s][0] = __ldcs((const uint4*)mg + at); w[s][1] = __ldcs((const uint4*)mg + bt);
            w[s][2] = __ldcs((const uint4*)mu + at); w[s][3] = __ldcs((const uint4*)mu + bt);
        }
#pragma unroll
        for (int s = 0; s < 2; s++) {
            const int gq = qb + 4 * s + t;
            const u64 at = (u64)ra * gpr + gq, bt = (u64)rb * gpr + gq;
            sc[s][0] = __ldcs((const u16*)(mg + so) + at); sc[s][1] = __ldcs((const u16*)(mg + so) + bt);
            sc[s][2] = __ldcs((const u16*)(mu + so) + at); sc[s][3] = __ldcs((const u16*)(mu + so) + bt);
        }
#pragma unroll
        for (int s = 0; s < 2; s++)
#pragma unroll
            for (int q = 0; q < 4; q++) x[s][q] = on ? xr[4 * (qb + 4 * s + t) + q] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int s = 0; s < 2; s++) {
            u32 xb[16];
#pragma unroll
            for (int q = 0; q < 4; q++) { xb[4 * q] = x[s][q].x; xb[4 * q + 1] = x[s][q].y; xb[4 * q + 2] = x[s][q].z; xb[4 * q + 3] = x[s][q].w; }
            nv_tc_step(cg, nullptr, w[s][0], w[s][1], sc[s][0], sc[s][1], xb);
            nv_tc_step(cu, nullptr, w[s][2], w[s][3], sc[s][2], sc[s][3], xb);
        }
    }
    __shared__ float red[8][2][4][32];
#pragma unroll
    for (int i = 0; i < 4; i++) { red[warp][0][i][lane] = cg[i]; red[warp][1][i][lane] = cu[i]; }
    __syncthreads();
    if (out) {
        const int i = tid / cnt, n = tid - i * cnt, ln = (i & 7) * 4 + (n >> 1), ri = (i >> 3) * 2 + (n & 1);
        float a = 0.0f, b = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k++) { a += red[k][0][ri][ln]; b += red[k][1][ri][ln]; }
        ((u16*)act)[((u64)blockIdx.y * Q4_UR + n) * inter + r0 + i] = f2h_sat(silu_f(a * gg) * (b * gu) * (1.0f / 16.0f));
    }
}
template <int TILES>
__device__ __forceinline__ void nv_tc_dn_all(const u32* __restrict__ units, const float* __restrict__ act, float* __restrict__ part,
                                          int inter, int hid, u64 sgu)
{
    constexpr int KS = 8 / TILES;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const NvUnit un = nv_unit(units + (u64)blockIdx.y * (2 + Q4_UR));
    if (!un.slot) { PDL_PRO(); return; }
    const int cnt = un.cnt, gpr = inter >> 5;
    u64 pg, pu, pd;
    unit_parts(un.slot, sgu, pg, pu, pd);
    const u8* mat = (const u8*)pd;
    const u64 so = (u64)hid * inter / 2;
    const int tile = warp / KS, kw = warp - tile * KS, r0 = blockIdx.x * 16 * TILES + 16 * tile, ra = r0 + g, rb = ra + 8;
    const int q0 = kw * gpr / KS;
    const bool on = g < cnt, out = tid < TILES * 16 * cnt;
    uint4 w[2][2], x[2][4];
    u32 sc[2][2];
#pragma unroll
    for (int s = 0; s < 2; s++) {
        const u64 at = (u64)ra * gpr + q0 + 4 * s + t, bt = (u64)rb * gpr + q0 + 4 * s + t;
        w[s][0] = __ldcs((const uint4*)mat + at); w[s][1] = __ldcs((const uint4*)mat + bt);
        sc[s][0] = __ldcs((const u16*)(mat + so) + at); sc[s][1] = __ldcs((const u16*)(mat + so) + bt);
    }
    const float glob = out ? lat_glob(mat, hid, inter) * 16.0f : 0.0f;
    PDL_PRO();
    const uint4* xr = (const uint4*)((const u16*)act + ((u64)blockIdx.y * Q4_UR + (on ? g : 0)) * inter);
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int q = 0; q < 4; q++) x[s][q] = on ? xr[4 * (q0 + 4 * s + t) + q] : make_uint4(0u, 0u, 0u, 0u);
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < 2; s++) {
        u32 xb[16];
#pragma unroll
        for (int q = 0; q < 4; q++) { xb[4 * q] = x[s][q].x; xb[4 * q + 1] = x[s][q].y; xb[4 * q + 2] = x[s][q].z; xb[4 * q + 3] = x[s][q].w; }
        nv_tc_step(c, nullptr, w[s][0], w[s][1], sc[s][0], sc[s][1], xb);
    }
    __shared__ float red[8][4][32];
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][i][lane] = c[i];
    __syncthreads();
    if (out) {
        const int tq = tid / (16 * cnt), rem = tid - tq * 16 * cnt, i = rem / cnt, n = rem - i * cnt, ln = (i & 7) * 4 + (n >> 1), ri = (i >> 3) * 2 + (n & 1);
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < KS; k++) a += red[tq * KS + k][ri][ln];
        part[((u64)blockIdx.y * Q4_UR + n) * hid + blockIdx.x * 16 * TILES + 16 * tq + i] = a * glob;
    }
}
#define EXP_ALL(call) call;
#else
#define EXP_ALL(call) PDL_PRO();
#endif
extern "C" __global__ void __launch_bounds__(256) q4_exp_gu7(const u32* __restrict__ units, const float* __restrict__ folded,
                                                            float* __restrict__ act, int inter, int hid, int rb)
{ EXP_ALL(nv_tc_gu_all(units, folded, act, inter, hid)) }
extern "C" __global__ void __launch_bounds__(256) q4_exp_d7(const u32* __restrict__ units, const float* __restrict__ act,
                                                           float* __restrict__ part, int inter, int hid, int rb, unsigned long long sgu)
{ EXP_ALL(nv_tc_dn_all<4>(units, act, part, inter, hid, sgu)) }

// NVFP4 experts -> dense wt planes (the arguments and the grid of `q4_expand_exp`): a thread expands eight weights.
extern "C" __global__ void q4_expand_nv(const u64* __restrict__ slots, void* __restrict__ Wg, void* __restrict__ Wu,
                                        void* __restrict__ Wd, int inter, int hid, int half, int gbits)
{ PDL_PRO();
    (void)gbits;
    const int m = blockIdx.y % 3, j = blockIdx.y / 3;
    const int rows = m == 2 ? hid : inter, cols = m == 2 ? inter : hid;
    const u64 wi = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (wi >= (u64)rows * cols / 8 || !slots[j]) return;
    u64 p[3];
    unit_parts(slots[j], lat_pbytes(inter, hid), p[0], p[1], p[2]);
    const u8* mat = (const u8*)p[m];
    const float s = lat_ue4m3(mat[(u64)rows * cols / 2 + wi / 2]) * lat_glob(mat, rows, cols);
    const u32 w = ((const u32*)mat)[wi];
    void* W = m == 0 ? Wg : (m == 1 ? Wu : Wd);
    const u64 o = (u64)j * rows * cols + wi * 8;
#pragma unroll
    for (int k = 0; k < 8; k++) stf(W, o + k, lat_e2m1((w >> (4 * k)) & 15u) * s, half);
}

// ---------------------------------------------------------------- a prompt chunk's experts on f16 tensor cores
//
// `xg_run` for NVFP4 weights: the same units, tiles and staging; a group's codes times their UE4M3 scales are exact f16
// values (`lat_afrag`), so the products add up in one f32 sum and the matrix's factor comes off it at the end.
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void xg_run_nv(float (&acc)[2][8][4], const u8* m0, const u8* m1, int r0, int WR, int TB, int rows,
                                          int K, const u16* __restrict__ x, const int* __restrict__ ridx, int off, int cnt,
                                          u16 (*xs)[64][XG_ROW])
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3, gpr = K >> 5;
    const u64 so = (u64)rows * K / 2;
    const u16* src[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = tid + 128 * i, row = c >> 2, ch = c & 3, j = row < cnt ? row : 0;
        src[i] = x + (u64)(ridx ? ridx[off + j] : off + j) * K + ch * 8;
    }
    auto stage = [&](int g, int buf) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int c = tid + 128 * i, row = c >> 2, ch = c & 3;
            xg_cp16(&xs[buf][row][ch * 8], src[i] + g * 32, row < cnt);
        }
    };
#pragma unroll
    for (int s = 0; s < XG_ST - 1; s++) {
        if (s < gpr) stage(s, s);
        xg_commit();
    }
    const uint4* wr[2][2];
    const u16* sr[2][2];
    uint4 wn[2][2];
    u32 sn[2][2];
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const u8* m = b ? m1 : m0;
            const u64 at = (u64)(r0 + warp * WR + b * TB + gid + 8 * e) * gpr;
            wr[b][e] = (const uint4*)m + at;
            sr[b][e] = (const u16*)(m + so) + at;
            wn[b][e] = wr[b][e][0];
            sn[b][e] = sr[b][e][0];
        }
    const int ntl = min(8, (cnt + 7) >> 3);
    for (int g = 0; g < gpr; g++) {
        if (g + XG_ST - 1 < gpr) stage(g + XG_ST - 1, (g + XG_ST - 1) % XG_ST);
        xg_commit();
        xg_wait<XG_ST - 1>();
        __syncthreads();
        u32 A[2][8];
#pragma unroll
        for (int b = 0; b < 2; b++) {
            lat_afrag(wn[b][0], wn[b][1], sn[b][0], sn[b][1], 0, tig, A[b]);
            lat_afrag(wn[b][0], wn[b][1], sn[b][0], sn[b][1], 1, tig, A[b] + 4);
        }
        const int gn = min(g + 1, gpr - 1);
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                wn[b][e] = wr[b][e][gn];
                sn[b][e] = sr[b][e][gn];
            }
        const int buf = g % XG_ST;
#pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t >= ntl) break;
            u32 b0, b1, b2, b3;
            const unsigned ad = (unsigned)__cvta_generic_to_shared(&xs[buf][t * 8 + (lane & 7)][(lane >> 3) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(ad));
#pragma unroll
            for (int b = 0; b < 2; b++) {
                lat_mma(acc[b][t], A[b][0], A[b][1], A[b][2], A[b][3], b0, b1);
                lat_mma(acc[b][t], A[b][4], A[b][5], A[b][6], A[b][7], b2, b3);
            }
        }
        __syncthreads();
    }
    xg_wait<0>();
}

// `q4_xg_gu4` for NVFP4: the same arguments and grid (units, inter / 64).
extern "C" __global__ void __launch_bounds__(128) q4_xg_gu5(const int4* __restrict__ units, const int* __restrict__ rowtok,
                                                            const u16* __restrict__ x, u16* __restrict__ act, int inter, int hid,
                                                            float inv)
{ PDL_PRO();
    __shared__ __align__(16) u16 xs[XG_ST][64][XG_ROW];
    const int4 un = units[blockIdx.x];
    const u64 slot = ((u64)(u32)un.y << 32) | (u64)(u32)un.x;
    const int off = un.z, cnt = un.w;
    if (!slot || cnt <= 0) return;
    u64 pg, pu, pd;
    unit_parts(slot, lat_pbytes(inter, hid), pg, pu, pd);
    (void)pd;
    const float gg = lat_glob((const u8*)pg, inter, hid), gu = lat_glob((const u8*)pu, inter, hid);
    float acc[2][8][4];
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int t = 0; t < 8; t++) acc[b][t][0] = acc[b][t][1] = acc[b][t][2] = acc[b][t][3] = 0.0f;
    const int r0 = blockIdx.y * 64;
    xg_run_nv(acc, (const u8*)pg, (const u8*)pu, r0, 16, 0, inter, hid, x, rowtok, off, cnt, xs);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int t = 0; t < 8; t++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int j = t * 8 + 2 * tig + (i & 1), row = r0 + warp * 16 + gid + (i >> 1) * 8;
            if (j < cnt) act[(u64)(off + j) * inter + row] = f2h_sat(silu_f(gg * acc[0][t][i]) * (gu * acc[1][t][i]) * inv);
        }
}

// `q4_xg_dn` for NVFP4: the same arguments and grid (units, hid / 128).
extern "C" __global__ void __launch_bounds__(128) q4_xg_dn5(const int4* __restrict__ units, const int* __restrict__ rowpick,
                                                            const u16* __restrict__ act, float* __restrict__ y, int inter, int hid,
                                                            int gbits, float alpha)
{ PDL_PRO();
    (void)gbits;
    __shared__ __align__(16) u16 xs[XG_ST][64][XG_ROW];
    const int4 un = units[blockIdx.x];
    const u64 slot = ((u64)(u32)un.y << 32) | (u64)(u32)un.x;
    const int off = un.z, cnt = un.w;
    if (!slot || cnt <= 0) return;
    u64 pg, pu, pd;
    unit_parts(slot, lat_pbytes(inter, hid), pg, pu, pd);
    alpha *= lat_glob((const u8*)pd, hid, inter);
    float acc[2][8][4];
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int t = 0; t < 8; t++) acc[b][t][0] = acc[b][t][1] = acc[b][t][2] = acc[b][t][3] = 0.0f;
    const int r0 = blockIdx.y * 128;
    xg_run_nv(acc, (const u8*)pd, (const u8*)pd, r0, 32, 16, hid, inter, act, nullptr, off, cnt, xs);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int t = 0; t < 8; t++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int j = t * 8 + 2 * tig + e;
            if (j >= cnt) continue;
            float* yr = y + (u64)rowpick[off + j] * hid + r0 + warp * 32 + gid;
#pragma unroll
            for (int b = 0; b < 2; b++) {
                yr[b * 16] = alpha * acc[b][t][e];
                yr[b * 16 + 8] = alpha * acc[b][t][2 + e];
            }
        }
}
#else
extern "C" __global__ void q4_xg_gu5() {}
extern "C" __global__ void q4_xg_dn5() {}
#endif

// ---------------------------------------------------------------- a prompt chunk's experts on FP4 tensor cores
//
// Blackwell (sm_120): `mma` m16n8k64 takes E2M1 operands with a UE4M3 scale per 16 values on both sides and adds up in
// f32. The weights are those operands as the slot holds them. The inputs are rounded to the same format first, a row at
// a time (`q4_xf_quant`): a factor g = amax / (6 * 448) a row, a scale with the least squared error per 16 values, and
// with two terms a second rounding of what the first left, under the same g, so that both products go into one sum.
//
// Planes of `rows` quantized rows of K values, TM terms: codes [row][term][K / 2], scales [row][term][K / 16], g [row].

// The nearest E2M1 magnitude of 0 <= a, ties to the even code, saturating at 6.
__device__ __forceinline__ float xf_near(float a) {
    a = fminf(a, 6.0f);
    return a < 2.0f ? 0.5f * rintf(2.0f * a) : (a < 4.0f ? rintf(a) : 2.0f * rintf(0.5f * a));
}
// The code of a value `xf_near` returned, with the sign of v (zero is code 0).
__device__ __forceinline__ u32 xf_code(float m, float v) {
    const u32 c = m < 1.0f ? (m > 0.0f ? 1u : 0u) : ((u32)__float_as_int(m) >> 22) - 252u;
    return c | (c && v < 0.0f ? 8u : 0u);
}
// First scale code of the search: the one at or below f * amax / 6 (a UE4M3 value's bits are its code shifted, from a
// bias of 120 up; below the smallest normal scale the search starts at code 1).
__device__ __forceinline__ int xf_first(float t) {
    const int c = (__float_as_int(t) >> 20) - (120 << 3);
    return min(max(c, 1), 0x7E);
}
#ifndef XF_CAND
// Scale codes tried for 16 values, upwards from 0.9 amax / 6: the best one of all 126 is among them.
#define XF_CAND 9
#endif
// 16 values times inv_g -> codes (two words) and the scale byte; v becomes what the rounding leaves.
__device__ __forceinline__ u32 xf_enc16(float (&v)[16], uint2& w, bool fast_cand = false)
{
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; j++) am = fmaxf(am, fabsf(v[j]));
    w = make_uint2(0u, 0u);
    if (!(am > 0.0f)) return 0u;
    int best;
#if XF_CAND <= 1
    if (fast_cand) {
        best = min(xf_first(am * (1.0f / 6.0f)) + 1, 0x7E);
    } else
#endif
    {
        constexpr int NC = XF_CAND <= 1 ? 9 : XF_CAND;
        (void)fast_cand;
        const int c0 = xf_first(am * (0.9f / 6.0f));
        best = c0;
        float eb = 3.0e38f;
        for (int i = 0; i < NC; i++) {
            const int c = c0 + i;
            if (c > 0x7E) break;
            const float s = lat_ue4m3((u32)c), is = 1.0f / s;
            float e = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const float a = fabsf(v[j]), d = a - xf_near(a * is) * s;
                e += d * d;
            }
            if (e < eb) { eb = e; best = c; }
        }
    }
    const float s = lat_ue4m3((u32)best), is = 1.0f / s;
    u32 q[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const float m = xf_near(fabsf(v[j]) * is);
        q[j >> 3] |= xf_code(m, v[j]) << (4 * (j & 7));
        v[j] -= copysignf(m * s, v[j]);
    }
    w = make_uint2(q[0], q[1]);
    return (u32)best;
}

// Rows x [rows][cols] (f32, or f16 with `half`) -> the planes above. A warp a row: grid ceil(rows / 4), 128 threads.
extern "C" __global__ void q4_xf_quant(const void* __restrict__ x, u8* __restrict__ codes, u8* __restrict__ scales,
                                       float* __restrict__ gs, int rows, int cols, int half, int terms)
{ PDL_PRO();
    const int lane = threadIdx.x & 31, nb = cols >> 4;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const u64 at = (u64)r * cols;
    auto ld = [&](int b, float (&v)[16]) {
        if (half) {
            const uint4 *p = (const uint4*)((const u16*)x + at + b * 16), a = p[0], c = p[1];
            const u32 h[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
#pragma unroll
            for (int q = 0; q < 8; q++) { v[2 * q] = h2f((u16)h[q]); v[2 * q + 1] = h2f((u16)(h[q] >> 16)); }
        } else {
            const float4* p = (const float4*)((const float*)x + at + b * 16);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 f = p[q];
                v[4 * q] = f.x; v[4 * q + 1] = f.y; v[4 * q + 2] = f.z; v[4 * q + 3] = f.w;
            }
        }
    };
    float v[16], am = 0.0f;
    if (nb <= 32) {
        if (lane < nb) {
            ld(lane, v);
#pragma unroll
            for (int j = 0; j < 16; j++) am = fmaxf(am, fabsf(v[j]));
        }
    } else {
        for (int b = lane; b < nb; b += 32) {
            ld(b, v);
#pragma unroll
            for (int j = 0; j < 16; j++) am = fmaxf(am, fabsf(v[j]));
        }
    }
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    // a row of zeros, or of values too small for a factor, quantizes to zeros
    const float g = am * (1.0f / (6.0f * 448.0f)), ig = g > 1.0e-30f ? 1.0f / g : 0.0f;
    if (lane == 0) gs[r] = g;
    const bool fast_cand = (rows >= 256);
    if (nb <= 32) {
        if (lane < nb) {
#pragma unroll
            for (int j = 0; j < 16; j++) v[j] *= ig;
            for (int t = 0; t < terms; t++) {
                uint2 w;
                const u32 s = xf_enc16(v, w, fast_cand);
                const u64 row = ((u64)r * terms + t) * nb + lane;
                ((uint2*)codes)[row] = w;
                scales[row] = (u8)s;
            }
        }
    } else {
        for (int b = lane; b < nb; b += 32) {
            ld(b, v);
#pragma unroll
            for (int j = 0; j < 16; j++) v[j] *= ig;
            for (int t = 0; t < terms; t++) {
                uint2 w;
                const u32 s = xf_enc16(v, w, fast_cand);
                const u64 row = ((u64)r * terms + t) * nb + b;
                ((uint2*)codes)[row] = w;
                scales[row] = (u8)s;
            }
        }
    }
}

#ifdef FP4_MMA  // set by the host with the target compute_120a, the only one with the block-scaled mma
// Rows of a unit here: 128, two sets of eight warps over the same weights.
#define XF_UR 128
// c += A B: 16 input rows by 8 weight rows over 64 values, E2M1 codes with their UE4M3 scales.
__device__ __forceinline__ void xf_mma(float* c, const u32* a, u32 b0, u32 b1, u32 sfa, u32 sfb) {
    const unsigned short id = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(id), "h"(id), "r"(sfb), "h"(id), "h"(id));
}
// Four scale bytes under the format's contract: bit 7 ignored, 0x7F (a NaN to the tensor cores) reads as zero.
__device__ __forceinline__ u32 xf_sf(u32 v) {
    v &= 0x7F7F7F7Fu;
    return v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
}


// What a block keeps in shared memory: 128 input rows (term by term) and 256 weight rows, the codes of 128 values of each,
// this turn's and the next one's, and the scales of 256 values of each in a piece of 16 bytes.
#define XF_WR 256
template <int TM> struct XfSm {
    u8 x[2][TM * XF_UR + XF_WR][64];
    u8 s[2][TM * XF_UR + XF_WR][16];
};
// Piece p of the four of a row's codes: turned by the row, so an ldmatrix meets no bank twice.
__device__ __forceinline__ int xf_at(int row, int p) { return 16 * (p ^ ((row >> 1) & 3)); }
__device__ __forceinline__ u32 xf_sh(const void* p) { return (u32)__cvta_generic_to_shared(p); }

// A block's products over K values: the warp has four tiles of eight weight rows and `ntl` tiles of 16 input rows from row
// `base` of the unit on. acc [input tile][weight tile][the mma's four], f32, without the factors. `wrow(q, r)`: the matrix
// of weight row q of the block, and the row's number r there ([rows][K] in the file form); the unit's `cnt` input rows are
// rows ridx[off + i] of the planes (or off + i without ridx). 512 threads.
// One wait of the whole block for every 128 values: behind it the copies of this turn are there and every warp is through
// with the turn before, whose place the next one's take. Two waits for every 64 values, as it was, and a request to the L2
// for four bytes of scales beside every 32 of codes took more than half of the tensor cores' time.
template <int TM, class WP>
__device__ __forceinline__ void xf_run(float (&acc)[4][4][4], WP wrow, int rows, int K, const u8* __restrict__ codes,
                                       const u8* __restrict__ scales, const int* __restrict__ ridx, int off, int cnt, int base,
                                       int ntl, XfSm<TM>& sm)
{
    constexpr int NX = TM * XF_UR, NR = NX + XF_WR, NT = 512, NC = (4 * NR + NT - 1) / NT, NS = (NR + NT - 1) / NT;
    const int tid = threadIdx.x, lane = tid & 31, wb = NX + ((tid >> 5) & 7) * 32, gid = lane >> 2, tig = lane & 3, ns = K >> 7;
    const u64 so = (u64)rows * K / 2;
    auto from = [&](int r, const u8*& c, const u8*& s, bool& in) {
        if (r < NX) {
            const int t = r / XF_UR, i = r % XF_UR;
            in = i < cnt;
            const int j = in ? i : 0;
            const u64 tok = (u64)(ridx ? ridx[off + j] : off + j) * TM + t;
            c = codes + tok * (K >> 1);
            s = scales + tok * (K >> 4);
        } else {
            int q;
            const u8* m = wrow(r - NX, q);
            c = m + (u64)q * (K >> 1);
            s = m + so + (u64)q * (K >> 4);
            in = true;
        }
    };
    const u8 *cp[NC], *sp[NS];
    bool ci[NC], si[NS];
#pragma unroll
    for (int j = 0; j < NC; j++) {
        const u8* s;
        const int i = tid + NT * j;
        if (i < 4 * NR) from(i >> 2, cp[j], s, ci[j]);
    }
#pragma unroll
    for (int j = 0; j < NS; j++) {
        const u8* c;
        const int i = tid + NT * j;
        if (i < NR) from(i, c, sp[j], si[j]);
    }
    auto stage = [&](int k, int buf) {
#pragma unroll
        for (int j = 0; j < NC; j++) {
            const int i = tid + NT * j, r = i >> 2, p = i & 3;
            if (i < 4 * NR) xg_cp16(&sm.x[buf][r][xf_at(r, p)], cp[j] + k * 64 + p * 16, ci[j]);
        }
    };
    auto scale = [&](int q) {
#pragma unroll
        for (int j = 0; j < NS; j++)
            if (tid + NT * j < NR) xg_cp16(&sm.s[q & 1][tid + NT * j][0], sp[j] + q * 16, si[j]);
    };
    stage(0, 0);
    scale(0);
    xg_commit();
    // the input row whose scales a lane hands the mma
    const int sfrow = ((lane & 1) << 3) | (lane >> 2);
    for (int k = 0; k < ns; k++) {
        xg_wait<0>();
        __syncthreads();
        const int buf = k & 1;
        if (k + 1 < ns) {
            stage(k + 1, buf ^ 1);
            if (buf) scale((k + 1) >> 1);
            xg_commit();
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            u32 b0[4], b1[4], sfb[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int r = wb + i * 8 + gid;
                b0[i] = ((const u32*)&sm.x[buf][r][xf_at(r, 2 * h)])[tig];
                b1[i] = ((const u32*)&sm.x[buf][r][xf_at(r, 2 * h + 1)])[tig];
                sfb[i] = xf_sf(((const u32*)&sm.s[(k >> 1) & 1][r][0])[2 * buf + h]);
            }
#pragma unroll
            for (int t = 0; t < 4; t++) {
                if (t >= ntl) break;
#pragma unroll
                for (int tm = 0; tm < TM; tm++) {
                    const int r0 = tm * XF_UR + base + t * 16, r = r0 + (lane & 15);
                    u32 a[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                                 : "r"(xf_sh(&sm.x[buf][r][xf_at(r, 2 * h + (lane >> 4))])));
                    const u32 sfa = ((const u32*)&sm.s[(k >> 1) & 1][r0 + sfrow][0])[2 * buf + h];
#pragma unroll
                    for (int i = 0; i < 4; i++) xf_mma(acc[t][i], a, b0[i], b1[i], sfa, sfb[i]);
                }
            }
        }
    }
    xg_wait<0>();
}
// The warp's rows of a unit of `cnt`: its tiles of 16 shared out between the two sets of warps.
__device__ __forceinline__ void xf_rows(int cnt, int& base, int& ntl)
{
    const int nt = (cnt + 15) >> 4, a = (nt + 1) >> 1;
    const bool two = threadIdx.x >= 256;
    base = two ? a * 16 : 0;
    ntl = two ? nt - a : a;
}
// Lane p of four has pair p of four tiles: afterwards the four pairs of tile p.
__device__ __forceinline__ uint4 xf_turn(const u32 (&v)[4], int p)
{
    const bool o1 = p & 1, o2 = p & 2;
    const u32 a0 = o1 ? v[1] : v[0], a2 = o1 ? v[3] : v[2];
    const u32 b0 = __shfl_xor_sync(0xffffffffu, o1 ? v[0] : v[1], 1), b2 = __shfl_xor_sync(0xffffffffu, o1 ? v[2] : v[3], 1);
    const u32 k0 = o2 ? a2 : a0, k1 = o2 ? b2 : b0;
    const u32 g0 = __shfl_xor_sync(0xffffffffu, o2 ? a0 : a2, 2), g1 = __shfl_xor_sync(0xffffffffu, o2 ? b0 : b2, 2);
    const u32 l0 = o1 ? k1 : k0, l1 = o1 ? k0 : k1, r0 = o1 ? g1 : g0, r1 = o1 ? g0 : g1;
    return o2 ? make_uint4(r0, r1, l0, l1) : make_uint4(l0, l1, r0, r1);
}

template <int TM>
__device__ __forceinline__ void xf_gu(const int4* __restrict__ units, const int* __restrict__ rowtok, const u8* __restrict__ codes,
                                      const u8* __restrict__ scales, const float* __restrict__ gs, u16* __restrict__ act, int inter,
                                      int hid, float inv, XfSm<TM>& sm)
{
    const int4 un = units[blockIdx.x];
    const u64 slot = ((u64)(u32)un.y << 32) | (u64)(u32)un.x;
    const int off = un.z, cnt = un.w;
    if (!slot || cnt <= 0) return;
    u64 pg, pu, pd;
    unit_parts(slot, lat_pbytes(inter, hid), pg, pu, pd);
    (void)pd;
    const u8 *mg = (const u8*)pg, *mu = (const u8*)pu;
    const float gg = lat_glob(mg, inter, hid), gu = lat_glob(mu, inter, hid);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int o0 = blockIdx.y * (XF_WR / 2), r0 = o0 + (warp & 7) * 16;
    // a warp's four tiles of weight rows: two of the gate, two of up
    auto wrow = [&](int q, int& r) {
        const int i = (q >> 3) & 3;
        r = o0 + (q >> 5) * 16 + (i & 1) * 8 + (q & 7);
        return i < 2 ? mg : mu;
    };
    float acc[4][4][4];
    int base, ntl;
    xf_rows(cnt, base, ntl);
#pragma unroll
    for (int t = 0; t < 4; t++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[t][i][0] = acc[t][i][1] = acc[t][i][2] = acc[t][i][3] = 0.0f;
    xf_run<TM>(acc, wrow, inter, hid, codes, scales, rowtok, off, cnt, base, ntl, sm);
#pragma unroll
    for (int t = 0; t < 4; t++) {
        if (t >= ntl) break;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int j = base + t * 16 + gid + 8 * h;
            const bool in = j < cnt;
            const float g = in ? gs[rowtok[off + j]] : 0.0f;
            u32 v[2];
#pragma unroll
            for (int i = 0; i < 2; i++)
                v[i] = (u32)f2h_sat(silu_f(g * gg * acc[t][i][2 * h]) * (g * gu * acc[t][2 + i][2 * h]) * inv)
                     | (u32)f2h_sat(silu_f(g * gg * acc[t][i][2 * h + 1]) * (g * gu * acc[t][2 + i][2 * h + 1]) * inv) << 16;
            // two lanes together: eight bytes of the first eight outputs, or of the next
            const bool odd = tig & 1;
            const u32 o = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 1);
            if (in) *(uint2*)(act + (u64)(off + j) * inter + r0 + (odd ? 8 : 0) + (tig & 2) * 2) = odd ? make_uint2(o, v[1]) : make_uint2(v[0], o);
        }
    }
}
// Gate and up of every unit's rows from the chunk's quantized inputs: act as `q4_xg_gu4` writes it. Grid (units, inter / 128),
// 512 threads, sizeof(XfSm) bytes shared.
#define XF_GU(TM) \
    extern "C" __global__ void __launch_bounds__(512) q4_xf_gu##TM(const int4* __restrict__ units, const int* __restrict__ rowtok, \
        const u8* __restrict__ codes, const u8* __restrict__ scales, const float* __restrict__ gs, u16* __restrict__ act, int inter, \
        int hid, float inv) \
    { PDL_PRO(); \
        extern __shared__ __align__(16) u8 xf_raw[]; \
        xf_gu<TM>(units, rowtok, codes, scales, gs, act, inter, hid, inv, *(XfSm<TM>*)xf_raw); }
XF_GU(1)
XF_GU(2)

template <int TM>
__device__ __forceinline__ void xf_dn(const int4* __restrict__ units, const int* __restrict__ rowpick, const u8* __restrict__ codes,
                                      const u8* __restrict__ scales, const float* __restrict__ gs, u16* __restrict__ y, int inter,
                                      int hid, float alpha, XfSm<TM>& sm)
{
    const int4 un = units[blockIdx.x];
    const u64 slot = ((u64)(u32)un.y << 32) | (u64)(u32)un.x;
    const int off = un.z, cnt = un.w;
    if (!slot || cnt <= 0) return;
    u64 pg, pu, pd;
    unit_parts(slot, lat_pbytes(inter, hid), pg, pu, pd);
    const u8* md = (const u8*)pd;
    const float gd = alpha * lat_glob(md, hid, inter);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int o0 = blockIdx.y * XF_WR, r0 = o0 + (warp & 7) * 32;
    auto wrow = [&](int q, int& r) { r = o0 + q; return md; };
    float acc[4][4][4];
    int base, ntl;
    xf_rows(cnt, base, ntl);
#pragma unroll
    for (int t = 0; t < 4; t++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[t][i][0] = acc[t][i][1] = acc[t][i][2] = acc[t][i][3] = 0.0f;
    xf_run<TM>(acc, wrow, hid, inter, codes, scales, nullptr, off, cnt, base, ntl, sm);
#pragma unroll
    for (int t = 0; t < 4; t++) {
        if (t >= ntl) break;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int j = base + t * 16 + gid + 8 * h;
            const bool in = j < cnt;
            const float g = in ? gd * gs[off + j] : 0.0f;
            u32 v[4];
#pragma unroll
            for (int i = 0; i < 4; i++) v[i] = (u32)f2h_sat(g * acc[t][i][2 * h]) | ((u32)f2h_sat(g * acc[t][i][2 * h + 1]) << 16);
            const uint4 w = xf_turn(v, tig);
            if (in) *(uint4*)(y + (u64)rowpick[off + j] * hid + r0 + 8 * tig) = w;
        }
    }
}
// Down of every unit's rows from the quantized activations (row off + i of the planes): y as `q4_xg_dn` writes it, in f16.
// Grid (units, hid / 256), 512 threads, sizeof(XfSm) bytes shared.
#define XF_DN(TM) \
    extern "C" __global__ void __launch_bounds__(512) q4_xf_dn##TM(const int4* __restrict__ units, const int* __restrict__ rowpick, \
        const u8* __restrict__ codes, const u8* __restrict__ scales, const float* __restrict__ gs, u16* __restrict__ y, int inter, \
        int hid, float alpha) \
    { PDL_PRO(); \
        extern __shared__ __align__(16) u8 xf_raw[]; \
        xf_dn<TM>(units, rowpick, codes, scales, gs, y, inter, hid, alpha, *(XfSm<TM>*)xf_raw); }
XF_DN(1)
XF_DN(2)
#else
// the FP4 tensor cores belong to sm_120a: empty elsewhere (the host keeps the f16 form there)
extern "C" __global__ void q4_xf_gu1() {}
extern "C" __global__ void q4_xf_gu2() {}
extern "C" __global__ void q4_xf_dn1() {}
extern "C" __global__ void q4_xf_dn2() {}
#endif
