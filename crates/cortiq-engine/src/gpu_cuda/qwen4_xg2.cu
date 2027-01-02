// ---------------------------------------------------------------- a prompt chunk's experts, less work a product (CMF_QWEN_ASK)
// `q4_xg_gu*` / `q4_xg_dn*` for experts of 2048 x 512, the same products and sums in the same order, bit for bit, in blocks of
// XG2_NW warps. What held those kernels back on an A100 was neither the tensor cores nor the memory but the instructions
// around them: taking the codes apart, a row's rung looked up by each of its four threads, a branch after every tile of
// inputs. Here a row's thread looks its rung up once (`rung`, beside the copy of its weights), a pair of codes becomes a
// pair of f16 in three operations, XG2_TG tiles of inputs go between two branches, and weights and inputs share one
// cp.async pipeline of XG2_ST stages with one barrier a group. A chunk of 3,100 rows, us a layer (A100): q4tp gate and up
// 1481 -> 1057, q2tp 1302 -> 1022, their down 961 -> 682.
// On an RTX 4090 the weights held it up: 16 bytes a row and group were 256 requests of a cache line each. There a copy takes
// XG2_WG groups of a row, XG2_WS such buffers: gate and up of 1,704 rows 945 -> 700 us a layer (q4tp), 1040 -> 800 (nvfp4).
#ifndef XG2_NW
#define XG2_NW 8
#endif
#ifndef XG2_TG
#define XG2_TG 2
#endif
#ifndef XG2_ST
#define XG2_ST 3
#endif
#ifndef XG2_WG
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 860
#define XG2_WG 4
#else
#define XG2_WG 1
#endif
#endif
#ifndef XG2_WS
#define XG2_WS 2
#endif
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ u32 xg_prmt(u32 a, u32 b, u32 sel) {
    u32 r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}
__device__ __forceinline__ u32 xg_hfma(u32 h, u32 m, u32 a) {
    u32 r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(h), "r"(m), "r"(a));
    return r;
}
// What a thread's lane (tig = lane & 3) takes its codes out of a word with.
struct XgSel { u32 s, m, f, a, g; int l; };
template <int GB>
__device__ __forceinline__ XgSel xg_sel(int tig) {
    const u32 t = (u32)tig;
    XgSel k = {0u, 0u, 0u, 0u, 0u, 0};
    if (GB == 4) {
        // n and 16 n under the exponent of 1024, by 1 less 1032 and by 1/16 less 72: n - 8
        k.s = 0x4040u | t * 0x0101u; k.m = 0xFFF0FF0Fu; k.f = 0x2C003C00u; k.a = 0xD480E408u;
    } else if (GB == 2) {
        // 2c - 3. An even tig's word is shifted left by one: 1024 + 2c less 1027, 1024 + 8c by 1/4 less 259; an odd one's
        // codes are at bits 4 and 6: 1024 + 16c by 1/8 less 131, 1024 + 64c by 1/32 less 35
        const bool odd = tig & 1;
        k.s = 0x4040u | (t >> 1) * 0x0101u; k.l = odd ? 0 : 1;
        k.m = odd ? 0xFFC0FF30u : 0xFF18FF06u; k.f = odd ? 0x28003000u : 0x34003C00u; k.a = odd ? 0xD060D818u : 0xDC0CE403u;
    } else if (GB == 5) {
        // selectors of the magnitudes' table, then the two signs as byte masks
        k.s = (4u + t) | t << 4; k.g = (12u + t) << 4 | (8u + t) << 12;
    } else {
        // bytes n + 128 under the exponent of 1024, less 1152: n
        k.s = 0x4140u | (t & 1u) * 0x0202u;
    }
    return k;
}
// Two weights of a word as f16, exact: `xg_q4`, `xg_q2`, `lat_h2` of its byte tig.
__device__ __forceinline__ u32 xg_two(u32 w, const XgSel& k, u32 hi) { return xg_hfma(xg_prmt(w, 0x64646464u, k.s + hi) & k.m, k.f, k.a); }
__device__ __forceinline__ u32 xg_two_nv(u32 w, const XgSel& k) {
    const u32 v = w << 4, mag = xg_prmt(0x3E3C3800u, 0x46444240u, xg_prmt(w, v, k.s) & 0x7070u);
    return mag | (xg_prmt(w, v, k.g) & 0x80008000u);
}

// `xg_run`, `xg_run_nv` and `xg_run8` in one: tile b of warp w is rows r0 + w WR + b TB .. + 15 of matrix m0 or m1. `rs`: what a
// row's finished sum is multiplied with (q8_2f's row scale; 1 in the others). Dynamic shared memory: `XG2_SHARED` of qwen4.rs.
template <int GB>
__device__ __forceinline__ void xg_run2(float (&acc)[2][8][4], float (&rs)[2][2], const u8* m0, const u8* m1, int r0, int WR, int TB,
                                        int rows, int K, const u16* __restrict__ x, const int* __restrict__ ridx, int off, int cnt)
{
    constexpr int NW = XG2_NW, R = 32 * NW, ST = XG2_ST, NX = NW >= 8 ? 1 : 2, WG = GB == 4 || GB == 5 ? XG2_WG : 1, WS = WG > 1 ? XG2_WS : ST, WW = GB == 8 ? 8 : 4 * WG;
    extern __shared__ __align__(16) u8 dyn[];
    typedef u16 XRow[64][XG_ROW];
    typedef u32 WRow[R][WW];
    XRow* xs = (XRow*)dyn;
    WRow* ws = (WRow*)(xs + ST);
    float* scs = (float*)(ws + WS);          // [ST][R]: a row's rung (or its pair of f16 scales) of a staged group
    float* lad = scs + ST * R;               // [R][XG_LP]
    u32* cs = (u32*)(GB == 5 || GB == 8 ? lad : lad + R * XG_LP);        // the rows' code bytes, scales, or the columns' scales
    constexpr int CW = GB == 5 ? 32 : 10;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int gpr = K >> 5, stride = (gpr * 5 + 7) >> 3, wb = GB == 2 ? 8 : GB == 8 ? 32 : 16;
    // row tid of the block's R: tile tid / (16 NW), warp tid / 16 % NW, row tid % 16
    const int tb = tid / (16 * NW);
    const u8* m = tb ? m1 : m0;
    const int r = r0 + ((tid >> 4) - tb * NW) * WR + tb * TB + (tid & 15);
    const u8* wrow = m + (u64)r * gpr * wb;
    const u16* src[NX];
#pragma unroll
    for (int i = 0; i < NX; i++) {
        const int c = tid + 128 * i, row = c >> 2, ch = c & 3, j = row < cnt ? row : 0;
        src[i] = x + (u64)(ridx ? ridx[off + j] : off + j) * K + ch * 8;
    }
    auto stage = [&](int g) {
        const int buf = g % ST;
#pragma unroll
        for (int i = 0; i < NX; i++) {
            const int c = tid + 128 * i, row = c >> 2, ch = c & 3;
            if (row < 64) xg_cp16(&xs[buf][row][ch * 8], src[i] + g * 32, row < cnt);
        }
        // q2tp: two groups in one copy
        if (GB == 2) { if (!(g & 1)) xg_cp16(ws[(g >> 1) % ST][tid], wrow + (u64)g * 8, true); }
        else if (WG == 1) xg_cp16(ws[buf][tid], wrow + (u64)g * wb, true);
        if (GB == 8) xg_cp16(ws[buf][tid] + 4, wrow + (u64)g * wb + 16, true);
    };
    // WG groups of the rows' weights from g on, a buffer ahead of those in use: WG lanes side by side read one row's, so that
    // a copy of a warp touches 32 / WG lines of the cache and not 32
    const u8* wsrc[WG];
#pragma unroll
    for (int i = 0; i < WG; i++) {
        const int q = (tid + R * i) / WG, b = q / (16 * NW);
        wsrc[i] = (b ? m1 : m0) + (u64)(r0 + ((q >> 4) - b * NW) * WR + b * TB + (q & 15)) * gpr * wb + (tid % WG) * wb;
    }
    // A 64-byte row would send the eight rows read by the warp to just two sets of four banks.
    // Rotate the 16-byte groups per pair of rows, retaining coalesced global copies.
    auto col = [](int row, int group) {
#if __CUDA_ARCH__ == 860
        return (group % WG) ^ ((row >> 1) & (WG - 1));
#else
        return group % WG;
#endif
    };
    auto wide = [&](int g) {
#pragma unroll
        for (int i = 0; i < WG; i++) if (g + tid % WG < gpr) {
            const int row = (tid + R * i) / WG;
            xg_cp16(ws[g / WG % WS][row] + 4 * col(row, tid), wsrc[i] + (u64)g * wb, true);
        }
    };
#pragma unroll
    for (int s = 0; s < ST - 1; s++) {
        if (s < gpr) stage(s);
        if (WG > 1) wide(s * WG);
        xg_commit();
    }
    if (GB == 8) {
        // both matrices' column scales
        for (int i = tid; i < K >> 2; i += R) {
            const int b = i >= K >> 3, at = i - b * (K >> 3);
            ((uint4*)cs)[i] = ((const uint4*)((const u16*)((b ? m1 : m0) + (u64)rows * K) + rows))[at];
        }
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
            for (int e = 0; e < 2; e++) rs[b][e] = h2f(((const u16*)((b ? m1 : m0) + (u64)rows * K))[r0 + warp * WR + b * TB + gid + 8 * e]);
    } else if (GB == 5) {
        const uint4* sp = (const uint4*)(m + (u64)rows * K / 2 + (u64)r * gpr * 2);
        uint4 v[8];
#pragma unroll
        for (int k = 0; k < 8; k++) if (k * 8 < gpr) v[k] = sp[k];
#pragma unroll
        for (int k = 0; k < 8; k++) if (k * 8 < gpr) ((uint4*)(cs + tid * CW))[k] = v[k];
    } else {
        // the row's codes and its ladder
        const u64 params_off = (u64)rows * gpr * wb;
        const u32 pp = *(const u32*)(m + params_off + (u64)r * 4);
        const u16* cp = (const u16*)(m + params_off + (u64)rows * 4 + (u64)r * stride);
        u16* cd = (u16*)(cs + tid * CW);
        for (int i = 0; i < 20; i += 5) {
            u16 v[5];
#pragma unroll
            for (int k = 0; k < 5; k++) if ((i + k) * 2 < stride) v[k] = cp[i + k];
#pragma unroll
            for (int k = 0; k < 5; k++) if ((i + k) * 2 < stride) cd[i + k] = v[k];
        }
        float s = exp2f(h2f((u16)pp));
        const float ratio = exp2f(h2f((u16)(pp >> 16)));
        float* l = lad + tid * XG_LP;
        if (GB == 2) {
            // rung 0 is zero, rung c the q4tp rung c - 1; halved for the codes' 2c - 3 (exact)
            s *= 0.5f;
            l[0] = 0.0f;
            l[1] = s;
            for (int c = 2; c < 32; c++) { s *= ratio; l[c] = s; }
        } else {
            l[0] = s;
            for (int c = 1; c < 32; c++) { s *= ratio; l[c] = s; }
        }
    }
    // the row's scale of group g, beside its weights (from what this thread itself has put into shared memory)
    auto rung = [&](int g) {
        if (GB == 8) return;
        float* out = scs + (g % ST) * R + tid;
        if (GB == 5) {
            const u32 v = ((const u16*)(cs + tid * CW))[g];
            *(u32*)out = (u32)f2h(lat_ue4m3(v & 0xFFu)) | (u32)f2h(lat_ue4m3(v >> 8)) << 16;
            return;
        }
        const int bit = g * 5, cw = bit >> 4, sh = bit & 15;
        const u16* cd = (const u16*)(cs + tid * CW);
        const u32 v = (u32)cd[cw] | (sh > 11 ? (u32)cd[cw + 1] << 16 : 0u);
        *out = lad[tid * XG_LP + ((v >> sh) & 31u)];
    };
#pragma unroll
    for (int s = 0; s < ST - 1; s++) if (s < gpr) rung(s);
    const XgSel k = xg_sel<GB>(tig);
    const int ntl = min(8, (cnt + 7) >> 3);
    for (int g = 0; g < gpr; g++) {
        const int buf = g % ST;
        xg_wait<ST - 2>();
        __syncthreads();
        // the buffer of group g - 1 is free: every thread is past it
        if (g + ST - 1 < gpr) { stage(g + ST - 1); rung(g + ST - 1); }
        if (WG > 1 && g % WG == 0 && g + (WS - 1) * WG < gpr && (WS > 2 || g > 0)) wide(g + (WS - 1) * WG);
        xg_commit();
        // A[b][4 h + ..]: k16 half h, rows gid and gid + 8 at columns 2 tig, 2 tig + 1, then both 8 columns on
        u32 A[2][8];
        float sc[2][2];
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int q = b * 16 * NW + warp * 16 + gid + 8 * e;
                if (GB == 8) {
                    const u32* w = ws[buf][q] + (tig >> 1);
                    const u32* c = (const u32*)((const u16*)cs + b * K + g * 32 + 2 * tig);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const u32 h = xg_hfma(xg_prmt(w[2 * i], 0x64646464u, k.s) ^ 0x00800080u, 0x3C003C00u, 0xE480E480u);
                        A[b][2 * i + e] = xg_hfma(h, c[4 * i], 0x80008000u);
                    }
                } else if (GB == 2) {
                    const uint2 w = *(const uint2*)(ws[(g >> 1) % ST][q] + 2 * (g & 1));
                    const u32 v0 = w.x << k.l, v1 = w.y << k.l;
                    A[b][e] = xg_two(v0, k, 0u); A[b][2 + e] = xg_two(v0, k, 0x0202u);
                    A[b][4 + e] = xg_two(v1, k, 0u); A[b][6 + e] = xg_two(v1, k, 0x0202u);
                    sc[b][e] = scs[buf * R + q];
                } else {
                    const uint4 w = *(const uint4*)(WG > 1 ? ws[g / WG % WS][q] + 4 * col(q, g) : ws[buf][q]);
                    if (GB == 4) {
                        A[b][e] = xg_two(w.x, k, 0u); A[b][2 + e] = xg_two(w.y, k, 0u);
                        A[b][4 + e] = xg_two(w.z, k, 0u); A[b][6 + e] = xg_two(w.w, k, 0u);
                        sc[b][e] = scs[buf * R + q];
                    } else {
                        const u32 s = ((const u32*)scs)[buf * R + q], s0 = xg_prmt(s, s, 0x1010u), s1 = xg_prmt(s, s, 0x3232u);
                        A[b][e] = lat_hmul2(xg_two_nv(w.x, k), s0); A[b][2 + e] = lat_hmul2(xg_two_nv(w.y, k), s0);
                        A[b][4 + e] = lat_hmul2(xg_two_nv(w.z, k), s1); A[b][6 + e] = lat_hmul2(xg_two_nv(w.w, k), s1);
                    }
                }
            }
        // XG2_TG tiles of eight inputs between two branches: their loads, products and sums overlap
#pragma unroll
        for (int q = 0; q < 8; q += XG2_TG) {
            if (q >= ntl) break;
            u32 B[XG2_TG][4];
            float c[XG2_TG][2][4];
#pragma unroll
            for (int t = 0; t < XG2_TG; t++) {
                const unsigned ad = (unsigned)__cvta_generic_to_shared(&xs[buf][(q + t) * 8 + (lane & 7)][(lane >> 3) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(B[t][0]), "=r"(B[t][1]), "=r"(B[t][2]), "=r"(B[t][3]) : "r"(ad));
            }
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int t = 0; t < XG2_TG; t++)
#pragma unroll
                    for (int b = 0; b < 2; b++) {
                        // the ladders' codecs: a group's own sum, then its rung; the others go straight on
                        if (GB <= 4 && h == 0) c[t][b][0] = c[t][b][1] = c[t][b][2] = c[t][b][3] = 0.0f;
                        lat_mma(GB <= 4 ? c[t][b] : acc[b][q + t], A[b][4 * h], A[b][4 * h + 1], A[b][4 * h + 2], A[b][4 * h + 3],
                                B[t][2 * h], B[t][2 * h + 1]);
                    }
            if (GB <= 4)
#pragma unroll
                for (int t = 0; t < XG2_TG; t++)
#pragma unroll
                    for (int b = 0; b < 2; b++)
#pragma unroll
                        for (int i = 0; i < 4; i++) acc[b][q + t][i] = fmaf(sc[b][i >> 1], c[t][b][i], acc[b][q + t][i]);
        }
    }
    xg_wait<0>();
}
// Bytes of a gate or up matrix of a slot, by its codec.
template <int GB>
__device__ __forceinline__ u64 xg2_sgu(int inter, int hid) {
    if (GB == 5) return lat_pbytes(inter, hid);
    if (GB == 8) return xg_sgu8(inter, hid);
    const int gpr = hid >> 5;
    return (u64)inter * gpr * (GB == 2 ? 8 : 16) + (u64)inter * 4 + (u64)inter * ((gpr * 5 + 7) / 8);
}

// Gate and up: the arguments of `q4_xg_gu4`. Grid (units, inter / (16 XG2_NW)), 32 XG2_NW threads.
template <int GB>
__device__ __forceinline__ void xg2_gu(const int4* __restrict__ units, const int* __restrict__ rowtok, const u16* __restrict__ x,
                                       u16* __restrict__ act, int inter, int hid, float inv)
{
    const int4 un = units[blockIdx.x];
    const u64 slot = ((u64)(u32)un.y << 32) | (u64)(u32)un.x;
    const int off = un.z, cnt = un.w;
    if (!slot || cnt <= 0) return;
    u64 pg, pu, pd;
    unit_parts(slot, xg2_sgu<GB>(inter, hid), pg, pu, pd);
    (void)pd;
    float acc[2][8][4], rs[2][2] = {{1.0f, 1.0f}, {1.0f, 1.0f}};
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int t = 0; t < 8; t++) acc[b][t][0] = acc[b][t][1] = acc[b][t][2] = acc[b][t][3] = 0.0f;
    const int r0 = blockIdx.y * 16 * XG2_NW;
    xg_run2<GB>(acc, rs, (const u8*)pg, (const u8*)pu, r0, 16, 0, inter, hid, x, rowtok, off, cnt);
    if (GB == 5) {
        rs[0][0] = rs[0][1] = lat_glob((const u8*)pg, inter, hid);
        rs[1][0] = rs[1][1] = lat_glob((const u8*)pu, inter, hid);
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int ntl = min(8, (cnt + 7) >> 3);
#pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t >= ntl) break;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int j = t * 8 + 2 * tig + (i & 1), row = r0 + warp * 16 + gid + (i >> 1) * 8;
            if (j < cnt) act[(u64)(off + j) * inter + row] = f2h_sat(silu_f(rs[0][i >> 1] * acc[0][t][i]) * (rs[1][i >> 1] * acc[1][t][i]) * inv);
        }
    }
}
// Down: the arguments of `q4_xg_dn`. Grid (units, hid / (32 XG2_NW)). GB: the down matrix's codec; gbits: gate's and up's.
template <int GB>
__device__ __forceinline__ void xg2_dn(const int4* __restrict__ units, const int* __restrict__ rowpick, const u16* __restrict__ act,
                                       float* __restrict__ y, int inter, int hid, int gbits, float alpha)
{
    const int4 un = units[blockIdx.x];
    const u64 slot = ((u64)(u32)un.y << 32) | (u64)(u32)un.x;
    const int off = un.z, cnt = un.w;
    if (!slot || cnt <= 0) return;
    u64 pg, pu, pd;
    unit_parts(slot, gbits == 2 ? xg2_sgu<2>(inter, hid) : xg2_sgu<GB>(inter, hid), pg, pu, pd);
    (void)pg;
    (void)pu;
    if (GB == 5) alpha *= lat_glob((const u8*)pd, hid, inter);
    float acc[2][8][4], rs[2][2] = {{1.0f, 1.0f}, {1.0f, 1.0f}};
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int t = 0; t < 8; t++) acc[b][t][0] = acc[b][t][1] = acc[b][t][2] = acc[b][t][3] = 0.0f;
    const int r0 = blockIdx.y * 32 * XG2_NW;
    xg_run2<GB>(acc, rs, (const u8*)pd, (const u8*)pd, r0, 32, 16, hid, inter, act, nullptr, off, cnt);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int ntl = min(8, (cnt + 7) >> 3);
#pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t >= ntl) break;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int j = t * 8 + 2 * tig + e;
            if (j >= cnt) continue;
            float* yr = y + (u64)rowpick[off + j] * hid + r0 + warp * 32 + gid;
#pragma unroll
            for (int b = 0; b < 2; b++) {
                yr[b * 16] = alpha * (rs[b][0] * acc[b][t][e]);
                yr[b * 16 + 8] = alpha * (rs[b][1] * acc[b][t][2 + e]);
            }
        }
    }
}
#define XG2_GU(GB)                                                                                                              \
    extern "C" __global__ void __launch_bounds__(32 * XG2_NW) q4_xg2_gu##GB(const int4* __restrict__ units, const int* __restrict__ rowtok, \
                                                                           const u16* __restrict__ x, u16* __restrict__ act,    \
                                                                           int inter, int hid, float inv)                       \
    { PDL_PRO(); xg2_gu<GB>(units, rowtok, x, act, inter, hid, inv); }
#define XG2_DN(GB)                                                                                                              \
    extern "C" __global__ void __launch_bounds__(32 * XG2_NW) q4_xg2_dn##GB(const int4* __restrict__ units, const int* __restrict__ rowpick, \
                                                                           const u16* __restrict__ act, float* __restrict__ y,  \
                                                                           int inter, int hid, int gbits, float alpha)          \
    { PDL_PRO(); xg2_dn<GB>(units, rowpick, act, y, inter, hid, gbits, alpha); }
#else
#define XG2_GU(GB) extern "C" __global__ void q4_xg2_gu##GB() { }
#define XG2_DN(GB) extern "C" __global__ void q4_xg2_dn##GB() { }
#endif
XG2_GU(2) XG2_GU(4) XG2_GU(5) XG2_DN(4) XG2_DN(5) XG2_DN(8)
