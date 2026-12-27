
// ── The sparse attention of a prompt chunk over the blocks its queries keep ─────────────────────────────────────────
// Past the index budget a query sees `keep` blocks of four positions and its own unfinished one, 2 051 positions at the
// most, yet the dense pass scores every key of the context and masks the rest. Neighbouring queries keep much the same
// blocks, so eight of them go together: `q4_qsa_uni` joins their masks into one ascending list, each block with a byte
// a position (a bit a query), and `q4_qsa_uatt` walks that list once for a key head: the keys and values are staged
// once for the eight queries' 64 heads, f16 tensor cores make the scores and the sums, the softmax runs online. The
// tile of eight queries and the order of the stages are those of NInfer's sparse_gqa block union (Apache-2.0), which
// Basalt uses for this model too; the list here comes from the index masks, the keys and values from this engine's f32
// state, copied to f16 for the chunk (`q4_qsa_half`). Appended to `qwen4.cu`.
#if __CUDA_ARCH__ >= 800

// dst = src in f16, four values a thread; grid.y: the keys, then the values.
extern "C" __global__ void q4_qsa_half(const float* __restrict__ ks, const float* __restrict__ vs, u16* __restrict__ kd,
                                       u16* __restrict__ vd, u64 n4)
{ PDL_PRO();
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = ((const float4*)(blockIdx.y ? vs : ks))[i];
    ((ushort4*)(blockIdx.y ? vd : kd))[i] = make_ushort4(f2h_sat(v.x), f2h_sat(v.y), f2h_sat(v.z), f2h_sat(v.w));
}

// tiles [n / 8][2 cap + 2]: a tile's number of blocks, a spare word, then the blocks in ascending order, each as its
// index and its membership (bit 8 r + q: query q of the tile sees position r of the block). `maskb` [n][mwords]: the
// kept blocks of the queries at p0.., complete ones only. Grid (tiles), 256 threads.
extern "C" __global__ void q4_qsa_uni(const u32* __restrict__ maskb, u32* __restrict__ tiles, int n, int p0, int mwords, int cap)
{ PDL_PRO();
    __shared__ int cnt[256];
    const int t = threadIdx.x, r0 = blockIdx.x * 8, nq = min(8, n - r0);
    const int pf = p0 + r0, pl = pf + nq - 1;
    // blocks c0.. are unfinished for at least one of the queries
    const int c0 = (pf + 1) >> 2, b1 = (pl >> 2) + 1;
    const int words = (b1 + 31) >> 5, per = (words + 255) >> 8;
    const int w0 = t * per, w1 = min(w0 + per, words);
    u32* out = tiles + (u64)blockIdx.x * (2 * cap + 2);
    u32 m[8];
    auto join = [&](int i) {
        u32 u = 0;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            m[q] = (q < nq && i < mwords) ? maskb[(u64)(r0 + q) * mwords + i] : 0u;
            u |= m[q];
        }
        const int lo = max(c0 - 32 * i, 0), hi = min(b1 - 32 * i, 32);
        if (hi > lo) u |= (hi - lo >= 32 ? ~0u : (1u << (hi - lo)) - 1u) << lo;
        return u;
    };
    int c = 0;
    for (int i = w0; i < w1; i++) c += __popc(join(i));
    cnt[t] = c;
    __syncthreads();
    int run = 0;
    for (int i = 0; i < t; i++) run += cnt[i];
    if (t == 255) out[0] = (u32)min(run + c, cap);
    for (int i = w0; i < w1; i++) {
        u32 u = join(i);
        while (u) {
            const int bit = __ffs(u) - 1, b = 32 * i + bit;
            u &= u - 1;
            u32 mem = 0;
#pragma unroll
            for (int q = 0; q < 8; q++) {
                if (q >= nq) continue;
                const int p = pf + q;
                if (b < ((p + 1) >> 2)) {
                    if ((m[q] >> bit) & 1u) mem |= 0x01010101u << q;
                } else {
#pragma unroll
                    for (int r = 0; r < 4; r++)
                        if (4 * b + r <= p) mem |= 1u << (8 * r + q);
                }
            }
            if (run < cap) {
                out[2 + 2 * run] = (u32)b;
                out[3 + 2 * run] = mem;
            }
            run++;
        }
    }
}

// Rows of 256 halves in shared memory, 16-byte pieces exchanged by the row: an ldmatrix meets no bank twice.
__device__ __forceinline__ int qu_at(int row, int col) { return row * 256 + (col ^ ((row & 7) << 3)); }
__device__ __forceinline__ u32 qu_sh(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void qu_mma(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float qu_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ u32 qu_pack(float lo, float hi) { return (u32)f2h(lo) | ((u32)f2h(hi) << 16); }

// The attention of the tiles' queries: qo like qq, [((kvh nt + t) 8 + g) 256 + d], rows t0.. of the chunk. kh, vh
// [cell][kvh][256] in f16. Grid (tiles, kvh), 256 threads, a warp a query; shared: QU_SMEM bytes.
#define QU_N 32
struct QuSmem {
    union {
        struct { u16 k[QU_N * 256], v[QU_N * 256]; } c;
        u16 q[64 * 256];
    };
    int id[QU_N / 4];
    u32 mem[QU_N / 4];
};
extern "C" __global__ void __launch_bounds__(256) q4_qsa_uatt(
    const float* __restrict__ qq, const u16* __restrict__ kh, const u16* __restrict__ vh, const u32* __restrict__ tiles,
    float* __restrict__ qo, int n, int nt, int t0, int cap, int kvh)
{ PDL_PRO();
    extern __shared__ __align__(16) unsigned char raw[];
    QuSmem& s = *(QuSmem*)raw;
    // the widest unions are the last queries': they go first
    const int tile = (int)gridDim.x - 1 - (int)blockIdx.x, head = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, lid = lane & 3;
    const u32* T = tiles + (u64)tile * (2 * cap + 2);
    const int count = (int)T[0], end = count * 4, qi = tile * 8 + warp;
    const bool live = qi < n;
    const u64 row0 = ((u64)head * nt + t0) * 8 * 256;

    for (int i = tid; i < 64 * 32; i += 256) {
        const int row = i >> 5, d = (i & 31) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (tile * 8 + (row >> 3) < n) {
            const float4* p = (const float4*)(qq + row0 + ((u64)tile * 64 + row) * 256 + d);
            const float4 a = p[0], b = p[1];
            v = make_uint4(qu_pack(a.x, a.y), qu_pack(a.z, a.w), qu_pack(b.x, b.y), qu_pack(b.z, b.w));
        }
        *(uint4*)(s.q + qu_at(row, d)) = v;
    }
    __syncthreads();
    // the query heads as the B operand, for the whole walk in registers
    u32 qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; k++)
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                     : "=r"(qf[k][0]), "=r"(qf[k][1]) : "r"(qu_sh(s.q + qu_at(warp * 8 + (lane & 7), k * 16 + ((lane >> 3) & 1) * 8))));
    __syncthreads();

    // the list is read a stage ahead into registers and published at the stage's turn
    int id = -1;
    u32 mem = 0;
    auto fetch = [&](int start) {
        id = -1;
        mem = 0;
        const int e = (start >> 2) + tid;
        if (tid < QU_N / 4 && e < count) {
            const uint2 b = ((const uint2*)(T + 2))[e];
            id = (int)b.x;
            mem = b.y;
        }
    };
    auto publish = [&]() {
        if (tid < QU_N / 4) { s.id[tid] = id; s.mem[tid] = mem; }
        __syncthreads();
    };
    auto stage = [&](const u16* src, u16* dst) {
#pragma unroll
        for (int j = 0; j < QU_N * 32 / 256; j++) {
            const int i = tid + 256 * j, row = i >> 5, d = (i & 31) * 8, b = s.id[row >> 2];
            u16* to = dst + qu_at(row, d);
            if (b >= 0) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(qu_sh(to)), "l"(src + (((u64)b * 4 + (row & 3)) * kvh + head) * 256 + d));
            else *(uint4*)to = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;");
    };
    auto arrived = [&]() {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    };

    const float NEG = -__int_as_float(0x7f800000);
    constexpr float SC = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)
    float acc[16][4], mx[2] = {NEG, NEG}, sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 16; k++) acc[k][0] = acc[k][1] = acc[k][2] = acc[k][3] = 0.0f;
    if (end > 0) {
        fetch(0);
        publish();
        stage(kh, s.c.k);
        fetch(QU_N);
    }
    for (int start = 0; start < end; start += QU_N) {
        arrived();
        stage(vh, s.c.v);
        // a stage with no position of this warp's query leaves its state as it is
        const bool mine = __any_sync(0xffffffffu, lane < QU_N / 4 && (s.mem[lane & (QU_N / 4 - 1)] & (0x01010101u << warp)) != 0u);
        float sc[QU_N / 16][4];
#pragma unroll
        for (int k = 0; k < QU_N / 16; k++) {
            sc[k][0] = sc[k][1] = sc[k][2] = sc[k][3] = NEG;
            if (!mine) continue;
            sc[k][0] = sc[k][1] = sc[k][2] = sc[k][3] = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                u32 a[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                             : "r"(qu_sh(s.c.k + qu_at(k * 16 + (lane & 15), j * 16 + (lane >> 4) * 8))));
                qu_mma(sc[k], a, qf[j][0], qf[j][1]);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int r = k * 16 + gid + (j >> 1) * 8;
                if (!((s.mem[r >> 2] >> (8 * (r & 3) + warp)) & 1u)) sc[k][j] = NEG;
            }
        }
        arrived();
        if (start + QU_N < end) {
            publish();
            stage(kh, s.c.k);
            fetch(start + 2 * QU_N);
        }
        if (!mine) continue;
        // the softmax so far, in powers of two; a lane's columns are the heads 2 lid and 2 lid + 1
        float al[2], sm[2], ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float m = fmaxf(fmaxf(sc[0][h], sc[0][h + 2]), fmaxf(sc[1][h], sc[1][h + 2]));
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float prev = mx[h];
            mx[h] = fmaxf(prev, m);
            sm[h] = mx[h] * SC;
            al[h] = qu_ex2(prev * SC - sm[h]);
        }
        u32 pf[QU_N / 16][2];
#pragma unroll
        for (int k = 0; k < QU_N / 16; k++) {
            float p[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                p[j] = qu_ex2(sc[k][j] * SC - sm[j & 1]);
                ts[j & 1] += p[j];
            }
            const int src = lid * 8 + (gid >> 1);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const u32 w = qu_pack(p[2 * j], p[2 * j + 1]);
                const u32 lo = __shfl_sync(0xffffffffu, w, src), hi = __shfl_sync(0xffffffffu, w, src + 4);
                pf[k][j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = sum[0] * al[0] + ts[0];
        sum[1] = sum[1] * al[1] + ts[1];
#pragma unroll
        for (int j = 0; j < 16; j++) {
#pragma unroll
            for (int k = 0; k < 4; k++) acc[j][k] *= al[k & 1];
#pragma unroll
            for (int k = 0; k < QU_N / 16; k++) {
                u32 a[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                             : "r"(qu_sh(s.c.v + qu_at(k * 16 + (lane & 7) + (lane >> 4) * 8, j * 16 + ((lane >> 3) & 1) * 8))));
                qu_mma(acc[j], a, pf[k][0], pf[k][1]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    if (!live) return;
    float inv[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        float l = sum[h];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        inv[h] = l > 0.0f ? 1.0f / l : 0.0f;
    }
    float* o = qo + row0 + (u64)qi * 8 * 256;
#pragma unroll
    for (int j = 0; j < 16; j++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float x = acc[j][k] * inv[k & 1], y = __shfl_xor_sync(0xffffffffu, x, 4);
            if (!(gid & 1)) *(float2*)(o + (lid * 2 + (k & 1)) * 256 + j * 16 + gid + (k >> 1) * 8) = make_float2(x, y);
        }
    }
}

#else
// Before Ampere there is no such tensor-core form: the dense pass stays.
extern "C" __global__ void q4_qsa_half() {}
extern "C" __global__ void q4_qsa_uni() {}
extern "C" __global__ void q4_qsa_uatt() {}
#endif

// Fused small-window QSA decode (n <= 8, groups <= 8, hd <= 256, hd % 32 == 0, kv % 4 == 0).
// Grid (n * kvh, ks), 256 threads (8 warps, warp g handles query head g < groups).
extern "C" __global__ void q4_qsa_dec_part(const float* __restrict__ qq, const float* __restrict__ keys,
                                           const float* __restrict__ vals, const u32* __restrict__ maskb,
                                           float* __restrict__ qo, float* __restrict__ part_ml,
                                           float* __restrict__ part_o, int n, int kvh, int groups, int hd, int kv,
                                           int pos0, int mask_p0, int mwords, int keep, int cr, float scale, int ks)
{ PDL_PRO();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kh = blockIdx.x / n, t = blockIdx.x - kh * n, slice = blockIdx.y;
    const int p = pos0 + t, npos = p + 1;
    const int kper = (npos + ks - 1) / ks;
    const int j0 = slice * kper, j1 = min(j0 + kper, npos);
    const int d0 = 4 * lane, d1 = 128 + 4 * lane;
    const int hd4 = hd >> 2, kv4 = kv >> 2, kh_off4 = (kh * hd) >> 2;
    const u64 q_head = ((u64)kh * n + t) * groups + warp;
    const bool act = warp < groups;
    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), q1 = q0;
    if (act) {
        const float* qp = qq + q_head * hd;
        if (d0 < hd) q0 = ((const float4*)qp)[lane];
        if (d1 < hd) q1 = ((const float4*)(qp + 128))[lane];
    }
    const int complete = npos / cr;
    const bool idx = complete > keep;
    const int tail = complete * cr;
    const u32* mrow = idx ? maskb + (u64)(p - mask_p0) * mwords : (const u32*)0;
    extern __shared__ float smem[];
    float* sk = smem;
    float* sv = sk + 16 * hd;
    float m = -1e30f, lsum = 0.0f;
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), o1 = o0;
    for (int jb = j0; jb < j1; jb += 16) {
        const int nb = min(16, j1 - jb);
        u32 vis_bits = 0u;
        for (int b = 0; b < nb; b++) {
            const int j = jb + b;
            bool vis = true;
            if (idx && j < tail) { const int blk = j / cr; vis = (mrow[blk >> 5] >> (blk & 31)) & 1u; }
            if (vis) vis_bits |= 1u << b;
        }
        if (!vis_bits) continue;
        for (int i = tid; i < nb * hd4; i += 256) {
            const int b = i / hd4, d4 = i - b * hd4;
            if ((vis_bits >> b) & 1u) {
                const u64 src4 = (u64)(jb + b) * kv4 + kh_off4 + d4;
                ((float4*)sk)[i] = ((const float4*)keys)[src4];
                ((float4*)sv)[i] = ((const float4*)vals)[src4];
            }
        }
        __syncthreads();
        if (act) {
            for (u32 vb = vis_bits; vb; vb &= vb - 1u) {
                const int b = __ffs((int)vb) - 1;
                const float* kr = sk + b * hd;
                const float* vr = sv + b * hd;
                const float4 k0 = (d0 < hd) ? ((const float4*)kr)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 k1 = (d1 < hd) ? ((const float4*)(kr + 128))[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float s = q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w
                        + q1.x * k1.x + q1.y * k1.y + q1.z * k1.z + q1.w * k1.w;
                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                s *= scale;
                const float m_new = fmaxf(m, s);
                const float alpha = lsum > 0.0f ? expf(m - m_new) : 0.0f;
                const float beta = expf(s - m_new);
                lsum = lsum * alpha + beta;
                m = m_new;
                const float4 v0 = (d0 < hd) ? ((const float4*)vr)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 v1 = (d1 < hd) ? ((const float4*)(vr + 128))[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                o0.x = o0.x * alpha + beta * v0.x; o0.y = o0.y * alpha + beta * v0.y;
                o0.z = o0.z * alpha + beta * v0.z; o0.w = o0.w * alpha + beta * v0.w;
                o1.x = o1.x * alpha + beta * v1.x; o1.y = o1.y * alpha + beta * v1.y;
                o1.z = o1.z * alpha + beta * v1.z; o1.w = o1.w * alpha + beta * v1.w;
            }
        }
        __syncthreads();
    }
    if (!act) return;
    if (ks == 1) {
        const float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
        float* op = qo + q_head * hd;
        if (d0 < hd) ((float4*)op)[lane] = make_float4(o0.x * inv, o0.y * inv, o0.z * inv, o0.w * inv);
        if (d1 < hd) ((float4*)(op + 128))[lane] = make_float4(o1.x * inv, o1.y * inv, o1.z * inv, o1.w * inv);
    } else {
        const u64 base = q_head * ks + slice;
        if (lane == 0) {
            part_ml[2 * base] = m;
            part_ml[2 * base + 1] = lsum;
        }
        float* op = part_o + base * hd;
        if (d0 < hd) ((float4*)op)[lane] = o0;
        if (d1 < hd) ((float4*)(op + 128))[lane] = o1;
    }
}

extern "C" __global__ void q4_qsa_dec_sum(const float* __restrict__ part_ml, const float* __restrict__ part_o,
                                          float* __restrict__ qo, int n, int kvh, int groups, int hd, int ks)
{ PDL_PRO();
    const int head_idx = blockIdx.x;
    const int hd4 = hd >> 2, d4 = threadIdx.x;
    if (d4 >= hd4) return;
    const u64 ml_base = (u64)head_idx * ks;
    float m_max = -1e30f;
    bool any = false;
    for (int s = 0; s < ks; s++) {
        const float ls = part_ml[2 * (ml_base + s) + 1];
        if (ls > 0.0f) {
            const float ms = part_ml[2 * (ml_base + s)];
            m_max = any ? fmaxf(m_max, ms) : ms;
            any = true;
        }
    }
    float l_tot = 0.0f;
    float4 o_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (any) {
        const float4* __restrict__ po4 = (const float4*)part_o;
        for (int s = 0; s < ks; s++) {
            const float ls = part_ml[2 * (ml_base + s) + 1];
            if (ls > 0.0f) {
                const float w = expf(part_ml[2 * (ml_base + s)] - m_max);
                l_tot += ls * w;
                const float4 vo = po4[(ml_base + s) * hd4 + d4];
                o_tot.x += w * vo.x;
                o_tot.y += w * vo.y;
                o_tot.z += w * vo.z;
                o_tot.w += w * vo.w;
            }
        }
    }
    const float inv = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
    ((float4*)qo)[(u64)head_idx * hd4 + d4] = make_float4(o_tot.x * inv, o_tot.y * inv, o_tot.z * inv, o_tot.w * inv);
}

extern "C" __global__ void q4_qsa_dec_part_g(const float* __restrict__ qq, const float* __restrict__ keys,
                                             const float* __restrict__ vals, float* __restrict__ qo,
                                             float* __restrict__ part_ml, float* __restrict__ part_o,
                                             int n, int kvh, int groups, int hd, int kv,
                                             const int* __restrict__ pos_p, float scale, int ks)
{ PDL_PRO();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kh = blockIdx.x / n, t = blockIdx.x - kh * n, slice = blockIdx.y;
    const int pos0 = pos_p[0], npos = pos0 + t + 1;
    const int kper = (npos + ks - 1) / ks;
    const int j0 = slice * kper, j1 = min(j0 + kper, npos);
    const int d0 = 4 * lane, d1 = 128 + 4 * lane;
    const int hd4 = hd >> 2, kv4 = kv >> 2, kh_off4 = (kh * hd) >> 2;
    const u64 q_head = ((u64)kh * n + t) * groups + warp;
    const bool act = warp < groups;
    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), q1 = q0;
    if (act) {
        const float* qp = qq + q_head * hd;
        if (d0 < hd) q0 = ((const float4*)qp)[lane];
        if (d1 < hd) q1 = ((const float4*)(qp + 128))[lane];
    }
    extern __shared__ float smem[];
    float* sk = smem;
    float* sv = sk + 8 * hd;
    float m = -1e30f, lsum = 0.0f;
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), o1 = o0;
    for (int jb = j0; jb < j1; jb += 8) {
        const int nb = min(8, j1 - jb);
        for (int i = tid; i < nb * hd4; i += 256) {
            const int b = i / hd4, d4 = i - b * hd4;
            const u64 src4 = (u64)(jb + b) * kv4 + kh_off4 + d4;
            ((float4*)sk)[i] = ((const float4*)keys)[src4];
            ((float4*)sv)[i] = ((const float4*)vals)[src4];
        }
        __syncthreads();
        if (act) {
            for (int b = 0; b < nb; b++) {
                const float* kr = sk + b * hd;
                const float* vr = sv + b * hd;
                const float4 k0 = (d0 < hd) ? ((const float4*)kr)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 k1 = (d1 < hd) ? ((const float4*)(kr + 128))[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float s = q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w
                        + q1.x * k1.x + q1.y * k1.y + q1.z * k1.z + q1.w * k1.w;
                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                s *= scale;
                const bool first = lsum == 0.0f;
                const float m_new = first ? s : fmaxf(m, s);
                const float alpha = first ? 0.0f : expf(m - m_new);
                const float beta = first ? 1.0f : expf(s - m_new);
                lsum = lsum * alpha + beta;
                m = m_new;
                const float4 v0 = (d0 < hd) ? ((const float4*)vr)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 v1 = (d1 < hd) ? ((const float4*)(vr + 128))[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                o0.x = o0.x * alpha + beta * v0.x; o0.y = o0.y * alpha + beta * v0.y;
                o0.z = o0.z * alpha + beta * v0.z; o0.w = o0.w * alpha + beta * v0.w;
                o1.x = o1.x * alpha + beta * v1.x; o1.y = o1.y * alpha + beta * v1.y;
                o1.z = o1.z * alpha + beta * v1.z; o1.w = o1.w * alpha + beta * v1.w;
            }
        }
        __syncthreads();
    }
    if (!act) return;
    if (ks == 1) {
        const float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
        float* op = qo + q_head * hd;
        if (d0 < hd) ((float4*)op)[lane] = make_float4(o0.x * inv, o0.y * inv, o0.z * inv, o0.w * inv);
        if (d1 < hd) ((float4*)(op + 128))[lane] = make_float4(o1.x * inv, o1.y * inv, o1.z * inv, o1.w * inv);
    } else {
        const u64 base = q_head * ks + slice;
        if (lane == 0) {
            part_ml[2 * base] = m;
            part_ml[2 * base + 1] = lsum;
        }
        float* op = part_o + base * hd;
        if (d0 < hd) ((float4*)op)[lane] = o0;
        if (d1 < hd) ((float4*)(op + 128))[lane] = o1;
    }
}

// ---------------------------------------------------------------- a decode window past the index budget, in a graph
// The three passes read the position on the card, so a captured graph serves every step of a bucket of context
// (`cap` index blocks): the scores of the complete blocks, the `keep` best of each row as bits, and the rows' blocks
// together (`q4_idx_union_g`), which `q4_qsa_win<NB>` reads. n <= 8 rows.

// sc[t][b] = inv * sum_h max(iq[t][h] . bkey[b], 0) for the 16 index blocks of a launch block; 64 threads, four a key.
extern "C" __global__ void __launch_bounds__(64) q4_idx_score_g(const float* __restrict__ iq, const float* __restrict__ bkey,
                                                                float* __restrict__ sc, const int* __restrict__ pos_p,
                                                                int n, int cr, int cap, float inv)
{
    // four index heads of 128
    __shared__ float4 q[8 * 4 * 32];
    const int tid = threadIdx.x, part = tid & 3, b = 16 * (int)blockIdx.x + (tid >> 2);
    const int nb = (pos_p[0] + n) / cr;
    float4 k[8];
#pragma unroll
    for (int i = 0; i < 8; i++) k[i] = b < cap ? ((const float4*)(bkey + (u64)b * 128))[8 * part + i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    PDL_PRO();
    if (16 * (int)blockIdx.x >= nb) return;
    {
        float4 v[16];
#pragma unroll
        for (int i = 0; i < 16; i++) if (i < 2 * n) v[i] = ((const float4*)iq)[64 * i + tid];
#pragma unroll
        for (int i = 0; i < 16; i++) if (i < 2 * n) q[64 * i + tid] = v[i];
    }
    __syncthreads();
    for (int t = 0; t < n; t++) {
        float a[4];
#pragma unroll
        for (int h = 0; h < 4; h++) {
            const float4* qp = q + (t * 4 + h) * 32 + 8 * part;
            float c[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float4 u = qp[2 * i], w = qp[2 * i + 1];
                c[i] = u.x * k[2 * i].x + u.y * k[2 * i].y + u.z * k[2 * i].z + u.w * k[2 * i].w
                     + w.x * k[2 * i + 1].x + w.y * k[2 * i + 1].y + w.z * k[2 * i + 1].z + w.w * k[2 * i + 1].w;
            }
            a[h] = (c[0] + c[1]) + (c[2] + c[3]);
        }
#pragma unroll
        for (int h = 0; h < 4; h++) { a[h] += __shfl_xor_sync(0xffffffffu, a[h], 1); a[h] += __shfl_xor_sync(0xffffffffu, a[h], 2); }
        if (part == 0 && b < nb) sc[(u64)t * cap + b] = (fmaxf(a[0], 0.0f) + fmaxf(a[1], 0.0f) + fmaxf(a[2], 0.0f) + fmaxf(a[3], 0.0f)) * inv;
    }
}

// bits[t][mwords]: the `keep` best complete blocks of row t, ties to the lower number (all of them when there are no more
// than `keep`). Scores are >= 0, so their bits order as they do (+ 1 here: 0 stands for no block). A thread of the TH holds
// cap / TH <= P of them in registers. The threshold is found by narrowing its range sixteen ways a pass with four-bit counters a
// thread, sixteen-bit ones a warp, so there are no atomics; with 2048 scores three or four passes reach an exact split.
template <int P, int TH>
__device__ __forceinline__ void idx_bits_t(const float* __restrict__ sc, u32* __restrict__ bits, const int* __restrict__ pos_p,
                                           int cr, int keep, int cap)
{
    __shared__ u32 cw[32][2], wc[3][8];
    __shared__ u32 bm[1024];
    __shared__ u32 lo, hi;
    __shared__ int over, done;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = blockIdx.x, mw = cap >> 5;
    const int complete = (pos_p[0] + r + 1) / cr, per = cap / TH, b0 = tid * per;
    PDL_PRO();
    u32* out = bits + (u64)r * mw;
    if (complete <= keep) {
        for (int i = tid; i < mw; i += TH) out[i] = (i + 1) * 32 <= complete ? 0xffffffffu : i * 32 < complete ? (1u << (complete - i * 32)) - 1u : 0u;
        return;
    }
    const u32* row = (const u32*)(sc + (u64)r * cap);
    u32 v[P];
#pragma unroll
    for (int k = 0; k < P; k++) v[k] = k < per && b0 + k < complete ? row[b0 + k] + 1u : 0u;
    u32 mn = 0xffffffffu, mx = 0u;
#pragma unroll
    for (int k = 0; k < P; k++) { if (v[k]) mn = min(mn, v[k]); mx = max(mx, v[k]); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o)); mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o)); }
    for (int i = tid; i < mw; i += TH) bm[i] = 0u;
    if (tid >= TH - 32) { cw[lane][0] = 0xffffffffu; cw[lane][1] = 0u; }
    __syncthreads();
    if (lane == 0) { cw[warp][0] = mn; cw[warp][1] = mx; }
    if (tid < 8) wc[0][tid] = 0u;
    __syncthreads();
    if (warp == 0) {
        mn = cw[lane][0]; mx = cw[lane][1];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o)); mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o)); }
        if (lane == 0) { lo = mn; hi = mx; }
    }
    __syncthreads();
    // [l, h] holds the threshold, `ab` scores lie over h; ends with every score >= l kept, or l == h (ties)
    u32 l = lo, h = hi;
    int ab = 0, dn = 0, pass = 0;
    while (!dn && l != h) {
        const int top = 32 - __clz((int)(h - l)), sh = top > 4 ? top - 4 : 0;
        u32 c[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
        for (int g = 0; g < P; g += 8) {
            u32 n0 = 0u, n1 = 0u;   // four bits a sixteenth: up to eight scores
#pragma unroll
            for (int k = g; k < g + 8 && k < P; k++) {
                const bool in = v[k] >= l && v[k] <= h;
                const u32 j = (v[k] - l) >> sh, one = in ? 1u << (4 * (j & 7)) : 0u;
                if (j < 8u) n0 += one; else n1 += one;
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                c[i] += ((n0 >> (8 * i)) & 15u) | ((n0 >> (8 * i + 4)) & 15u) << 16;
                c[4 + i] += ((n1 >> (8 * i)) & 15u) | ((n1 >> (8 * i + 4)) & 15u) << 16;
            }
        }
        // eight sums over the warp: lane i ends with word i & 7's
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const bool up = lane & o;
#pragma unroll
            for (int i = 0; i < o; i++) {
                const u32 kp = up ? c[i + o] : c[i], sd = up ? c[i] : c[i + o];
                c[i] = kp + __shfl_xor_sync(0xffffffffu, sd, o);
            }
        }
        c[0] += __shfl_xor_sync(0xffffffffu, c[0], 8);
        c[0] += __shfl_xor_sync(0xffffffffu, c[0], 16);
        // the warps' sums meet in one of three sets of counters: this pass's, the next one's (cleared here), and the last
        // one's, which a slower thread may still read
        if (lane < 8) atomicAdd(&wc[pass % 3][lane], c[0]);
        if (tid < 8) wc[(pass + 1) % 3][tid] = 0u;
        __syncthreads();
        if (warp == 0) {
            // a lane a sixteenth, from the top: the first whose running count reaches `keep` holds the threshold
            const int k = 15 - (lane & 15);
            const int m = lane < 16 ? (int)((wc[pass % 3][k >> 1] >> (16 * (k & 1))) & 0xffffu) : 0;
            int a = m;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, a, o); if (lane >= o) a += t; }
            const int bef = ab + a - m;
            if (lane < 16 && bef < keep && ab + a >= keep) {
                const u32 nl = l + ((u32)k << sh);
                lo = nl; hi = min(h, nl + ((1u << sh) - 1u)); over = bef; done = ab + a == keep;
            }
        }
        __syncthreads();
        l = lo; h = hi; ab = over; dn = done;
        __syncthreads();
        pass++;
    }
    // at the threshold itself (ties) the first `keep - ab` of the row
    int e = 0;
    const int need = keep - ab;
    if (!dn) {
        int eq = 0;
#pragma unroll
        for (int k = 0; k < P; k++) eq += v[k] == l;
        int ei = eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, ei, o); if (lane >= o) ei += t; }
        e = ei - eq;
        if (lane == 31) cw[warp][0] = (u32)ei;
        __syncthreads();
        for (int k = 0; k < warp; k++) e += (int)cw[k][0];
    }
    u32 acc = 0u;
#pragma unroll
    for (int k = 0; k < P; k++) {
        bool take = v[k] > l || (dn && v[k] == l);
        if (!dn && v[k] == l) take = e++ < need;
        if (take) acc |= 1u << k;
    }
    // `per` divides 32: a thread's bits lie in one word
    if (acc) atomicOr(&bm[b0 >> 5], acc << (b0 & 31));
    __syncthreads();
    for (int i = tid; i < mw; i += TH) out[i] = bm[i];
}
// up to 8,192 index blocks (32K positions), and up to 32,768
extern "C" __global__ void __launch_bounds__(512) q4_idx_bits8(const float* __restrict__ sc, u32* __restrict__ bits,
                                                                const int* __restrict__ pos_p, int cr, int keep, int cap)
{ idx_bits_t<16, 512>(sc, bits, pos_p, cr, keep, cap); }
extern "C" __global__ void __launch_bounds__(1024) q4_idx_bits32(const float* __restrict__ sc, u32* __restrict__ bits,
                                                                 const int* __restrict__ pos_p, int cr, int keep, int cap)
{ idx_bits_t<32, 1024>(sc, bits, pos_p, cr, keep, cap); }

// The same scores and choice in less time (`CMF_QWEN_IDX2=0`: the pair above). `q4_idx_score2`: a warp 32 keys, four lanes a
// key's quarter each, so that a query loaded once serves four keys; every score of a complete block is counted in its row's
// histogram as well (`hist [n][IX_BINS]`, zero before and after: 256 bins an octave from 2^-8 to 2^8). `q4_idx_sel` then
// knows the bin the `keep`-th best falls in before it reads a score, takes those above it as they come and ranks the few inside.
#define IX_BINS 4096
__device__ __forceinline__ int ix_bin(u32 v)   // of the bits of a score >= 0
{
    const int b = (int)(v >> 15) - ((127 - 8) << 8);
    return b < 0 ? 0 : b >= IX_BINS ? IX_BINS - 1 : b;
}
// `*_c`: the same for the rows of a prompt's chunk, the first of them at position `pos`: eight rows a grid row, and a row a
// block. (Its scores were a GEMM of all four heads' products into memory, their sum from there, and a search over that.)
__device__ __forceinline__ void idx_score_core(const float* __restrict__ iq, const float* __restrict__ bkey, float* __restrict__ sc,
                                               u32* __restrict__ hist, const int* __restrict__ pos_p, int pos_v, int n, int cr, int cap,
                                               int keys, float inv)
{
    // four index heads of 128, the four quarters of a query side by side: a load of a warp has no two lanes in one bank
    __shared__ float4 q[8 * 4 * 32];
    const int tid = threadIdx.x, lane = tid & 31, part = lane & 3, b0 = 128 * (int)blockIdx.x + 32 * (tid >> 5) + 4 * (lane >> 2);
    float4 k[4][8];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int i = 0; i < 8; i++) k[j][i] = b0 + j < keys ? ((const float4*)(bkey + (u64)(b0 + j) * 128))[8 * part + i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    PDL_PRO();
    const int pos = pos_p ? pos_p[0] : pos_v;
    if (128 * (int)blockIdx.x >= (pos + n) / cr) return;
    {
        float4 v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) if (i < n) v[i] = ((const float4*)iq)[128 * i + tid];
#pragma unroll
        for (int i = 0; i < 8; i++) if (i < n) q[128 * i + (tid & 96) + 4 * (tid & 7) + ((tid >> 3) & 3)] = v[i];
    }
    __syncthreads();
    for (int t = 0; t < n; t += 2) {
        // [key and row][head], then folded over the four lanes: lane p ends with pairs 2 p and 2 p + 1
        float a[8][4];
#pragma unroll
        for (int rh = 0; rh < 8; rh++) {
            const float4* qp = q + (t * 4 + rh) * 32 + part;
            const bool on = t + (rh >> 2) < n;
#pragma unroll
            for (int j = 0; j < 4; j++) a[2 * j + (rh >> 2)][rh & 3] = 0.0f;
            if (on) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const float4 u = qp[4 * i];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        float& s = a[2 * j + (rh >> 2)][rh & 3];
                        s = fmaf(u.w, k[j][i].w, fmaf(u.z, k[j][i].z, fmaf(u.y, k[j][i].y, fmaf(u.x, k[j][i].x, s))));
                    }
                }
            }
        }
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) {
            const bool up = lane & o;
#pragma unroll
            for (int p = 0; p < 2 * o; p++)
#pragma unroll
                for (int h = 0; h < 4; h++) {
                    const float kp = up ? a[p + 2 * o][h] : a[p][h], sd = up ? a[p][h] : a[p + 2 * o][h];
                    a[p][h] = kp + __shfl_xor_sync(0xffffffffu, sd, o);
                }
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            // (the pair's key is the lane's place among its four)
            const int b = b0 + part, tr = t + r;
            if (tr < n && b < cap && b < (pos + tr + 1) / cr) {
                const float s = (fmaxf(a[r][0], 0.0f) + fmaxf(a[r][1], 0.0f) + fmaxf(a[r][2], 0.0f) + fmaxf(a[r][3], 0.0f)) * inv;
                sc[(u64)tr * cap + b] = s;
                atomicAdd(&hist[tr * IX_BINS + ix_bin((u32)__float_as_int(s))], 1u);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) q4_idx_score2(const float* __restrict__ iq, const float* __restrict__ bkey,
                                                                float* __restrict__ sc, u32* __restrict__ hist, const int* __restrict__ pos_p,
                                                                int n, int cr, int cap, float inv)
{
    idx_score_core(iq, bkey, sc, hist, pos_p, 0, n, cr, cap, cap, inv);
}
extern "C" __global__ void __launch_bounds__(128) q4_idx_score2_c(const float* __restrict__ iq, const float* __restrict__ bkey,
                                                                  float* __restrict__ sc, u32* __restrict__ hist, int pos, int n, int cr,
                                                                  int cap, float inv)
{
    // the launch before may have written the keys of the chunk's own blocks: the wait comes before the core's early loads
    PDL_PRO();
    const int r0 = 8 * (int)blockIdx.y, m = min(8, n - r0);
    idx_score_core(iq + (u64)r0 * 512, bkey, sc + (u64)r0 * cap, hist + (u64)r0 * IX_BINS, nullptr, pos + r0, m, cr, cap, (pos + r0 + m) / cr, inv);
}

// bits[t][cap / 32] as `q4_idx_bits*` leaves them: the `keep` best complete blocks of row t, ties to the lower number. A
// block a row, 512 threads; pass k of the scores is places 512 k + tid, so a warp's ballot is a word of the bits.
__device__ __forceinline__ void idx_sel_core(const float* __restrict__ sc, u32* __restrict__ hist, u32* __restrict__ bits,
                                             const int* __restrict__ pos_p, int pos_v, int cr, int keep, int cap)
{
    __shared__ int cw[16];
    __shared__ int edge, above, cnt;
    __shared__ u32 cv[1024];
    __shared__ int ci[1024];
    __shared__ u32 bm[1024];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = blockIdx.x, mw = cap >> 5, kn = cap >> 9;
    PDL_PRO();
    const int complete = ((pos_p ? pos_p[0] : pos_v) + r + 1) / cr;
    u32* out = bits + (u64)r * mw;
    u32* hs = hist + (u64)r * IX_BINS;
    u32 c[8];
#pragma unroll
    for (int j = 0; j < 8; j++) c[j] = hs[8 * (511 - tid) + 7 - j];   // from the top bin down
#pragma unroll
    for (int j = 0; j < 8; j++) hs[8 * (511 - tid) + 7 - j] = 0u;
    if (complete <= keep) {
        for (int i = tid; i < mw; i += 512) out[i] = (i + 1) * 32 <= complete ? 0xffffffffu : i * 32 < complete ? (1u << (complete - i * 32)) - 1u : 0u;
        return;
    }
    if (tid == 0) { cnt = 0; edge = 0; above = 0; }
    int own = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) own += (int)c[j];
    int run = own;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, run, o); if (lane >= o) run += v; }
    if (lane == 31) cw[warp] = run;
    __syncthreads();
    run -= own;
#pragma unroll
    for (int w = 0; w < 16; w++) if (w < warp) run += cw[w];
    if (run < keep && run + own >= keep) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (run < keep && run + (int)c[j] >= keep) { edge = 8 * (511 - tid) + 7 - j; above = run; }
            run += (int)c[j];
        }
    }
    __syncthreads();
    const int eb = edge, need = keep - above;
    const u32* row = (const u32*)(sc + (u64)r * cap);
    // the scores above the bin into the bits, those inside it into a list
    for (int k0 = 0; k0 < kn; k0 += 8) {
        u32 v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) { const int at = 512 * (k0 + j) + tid; v[j] = k0 + j < kn && at < complete ? row[at] : 0xffffffffu; }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (k0 + j >= kn) break;
            const int b = v[j] != 0xffffffffu ? ix_bin(v[j]) : -1;
            const u32 up = __ballot_sync(0xffffffffu, b > eb), in = __ballot_sync(0xffffffffu, b == eb);
            if (lane == 0) bm[16 * (k0 + j) + warp] = up;
            if (in) {
                int at = 0;
                if (lane == 0) at = atomicAdd(&cnt, __popc(in));
                at = __shfl_sync(0xffffffffu, at, 0) + __popc(in & ((1u << lane) - 1u));
                if (b == eb && at < 1024) { cv[at] = v[j]; ci[at] = 512 * (k0 + j) + tid; }
            }
        }
    }
    __syncthreads();
    const int m = cnt;
    if (m <= 1024) {
        for (int i = tid; i < m; i += 512) {
            const u32 v = cv[i];
            const int at = ci[i];
            int rank = 0;
            for (int j = 0; j < m; j++) rank += cv[j] > v || (cv[j] == v && ci[j] < at);
            if (rank < need) atomicOr(&bm[at >> 5], 1u << (at & 31));
        }
    } else {
        // a crowded bin (zeros, as a rule): its threshold bit by bit, then the first of the equal ones
        u32 l = 0u;
        for (int bit = 31; bit >= 0; bit--) {
            const u32 mid = l | 1u << bit;
            int s = 0;
            for (int k = 0; k < kn; k++) { const int at = 512 * k + tid; if (at < complete && row[at] >= mid) s++; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) cw[warp] = s;
            __syncthreads();
            s = 0;
#pragma unroll
            for (int w = 0; w < 16; w++) s += cw[w];
            __syncthreads();
            if (s >= keep) l = mid;
        }
        int before = 0;   // the equal ones of the words before, as every thread counts them
        int more = 0;
        for (int k = 0; k < kn; k++) {
            const int at = 512 * k + tid;
            const u32 up = __ballot_sync(0xffffffffu, at < complete && row[at] > l);
            if (lane == 0) bm[16 * k + warp] = up;
            more += __popc(up);
        }
        if (lane == 0) cw[warp] = more;
        __syncthreads();
        int left = keep;
#pragma unroll
        for (int w = 0; w < 16; w++) left -= cw[w];
        for (int k = 0; k < kn; k++) {
            __syncthreads();
            const int at = 512 * k + tid;
            const u32 eq = __ballot_sync(0xffffffffu, at < complete && row[at] == l);
            if (lane == 0) cw[warp] = __popc(eq);
            __syncthreads();
            int f = before;
#pragma unroll
            for (int w = 0; w < 16; w++) { if (w < warp) f += cw[w]; before += cw[w]; }
            u32 take = 0u;
            if (lane == 0) {
                for (u32 e = eq; e && f < left; e &= e - 1u, f++) take |= e & (0u - e);
                bm[16 * k + warp] |= take;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < mw; i += 512) out[i] = bm[i];
}

extern "C" __global__ void __launch_bounds__(512) q4_idx_sel(const float* __restrict__ sc, u32* __restrict__ hist, u32* __restrict__ bits,
                                                             const int* __restrict__ pos_p, int cr, int keep, int cap)
{
    idx_sel_core(sc, hist, bits, pos_p, 0, cr, keep, cap);
}
extern "C" __global__ void __launch_bounds__(512) q4_idx_sel_c(const float* __restrict__ sc, u32* __restrict__ hist, u32* __restrict__ bits,
                                                               int pos, int cr, int keep, int cap)
{
    idx_sel_core(sc, hist, bits, nullptr, pos, cr, keep, cap);
}

// The rows' kept blocks together: ent[0] entries `block | rows << 24` in ascending order, of the blocks complete before the
// window's first row ends (the ones after are the last slice's). One block of 256 threads over `mwords` <= 1024 words.
extern "C" __global__ void __launch_bounds__(256) q4_idx_union_g(const u32* __restrict__ bits, u32* __restrict__ ent,
                                                                 const int* __restrict__ pos_p, int n, int mwords)
{
    __shared__ int off[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, per = (mwords + 255) / 256;
    const int b0 = (pos_p[0] + 1) >> 2;
    PDL_PRO();
    u32 w[4][8], any[4] = {0u, 0u, 0u, 0u};
    int c = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int at = tid * per + i;
        const bool on = i < per && at < mwords && at * 32 < b0;
        const u32 keep = !on ? 0u : (at + 1) * 32 <= b0 ? 0xffffffffu : (1u << (b0 - at * 32)) - 1u;
#pragma unroll
        for (int t = 0; t < 8; t++) { w[i][t] = keep && t < n ? bits[(u64)t * mwords + at] & keep : 0u; any[i] |= w[i][t]; }
        c += __popc(any[i]);
    }
    int s = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += v; }
    if (lane == 31) off[warp] = s;
    __syncthreads();
    int at = s - c, all = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) { if (k < warp) at += off[k]; all += off[k]; }
    if (tid == 0) ent[0] = (u32)all;
#pragma unroll
    for (int i = 0; i < 4; i++)
        for (u32 a = any[i]; a; a &= a - 1u) {
            const int j = __ffs((int)a) - 1;
            u32 m = 0u;
#pragma unroll
            for (int t = 0; t < 8; t++) m |= ((w[i][t] >> j) & 1u) << t;
            ent[1 + at++] = (u32)((tid * per + i) * 32 + j) | m << 24;
        }
}

// ---------------------------------------------------------------- a decode window's attention, its rows together
// The rows of a window see nearly the same positions, so a launch block takes 32 positions of one key head for all of
// them: keys and values are read once, all loads in flight, instead of once a row eight positions at a time.
// `q4_qsa_win<NB>` writes each query head's running maximum, sum and output over its slice, `q4_qsa_wsum` joins them. A block
// takes NB <= 4 rows, as many as its registers hold; a longer window is two groups of rows.
// Entries: index blocks (4 positions) with a bit a row, `block | rows << 24`, `ent[0]` of them from `ent + 1` on; with no
// `ent` every block complete before the window's first row ends, for all rows. Slice 0 takes what is left: the
// positions from there to the window's end, each row up to its own (and in blocks completed inside the window only the
// kept ones, by `bits`).
// The 32 positions of a block once each thread has its eight float4s of keys and of values: scores, softmax parts and sums
// of NB rows' eight query heads. `vm[j]`: the rows that see position j. Row t of `rn` writes slice `base0 + t * step`.
template <int NB>
__device__ __forceinline__ void win_core(float4* sk, float4* sv, float (*wt)[NB][32], const u32* vm, const float4 (&q)[NB][2],
                                         const float4 (&kv)[8], const float4 (&vv)[8], int np, int rn, u64 base0, u64 step,
                                         float* __restrict__ part_ml, float* __restrict__ part_o, float scale)
{
    const int tid = threadIdx.x, lane = tid & 31, g = tid >> 5;
#pragma unroll
    for (int k = 0; k < 8; k++) { sk[256 * k + tid] = kv[k]; sv[256 * k + tid] = vv[k]; }
    __syncthreads();
    // scores: a lane's part of every (row, key), then folded 32 ways so that lane k ends with key k's
    float sc[NB];
    {
        float a[NB][32];
#pragma unroll
        for (int k = 0; k < 32; k++) {
            const float4 k0 = sk[64 * k + 2 * lane], k1 = sk[64 * k + 2 * lane + 1];
#pragma unroll
            for (int t = 0; t < NB; t++)
                a[t][k] = q[t][0].x * k0.x + q[t][0].y * k0.y + q[t][0].z * k0.z + q[t][0].w * k0.w
                        + q[t][1].x * k1.x + q[t][1].y * k1.y + q[t][1].z * k1.z + q[t][1].w * k1.w;
        }
#pragma unroll
        for (int t = 0; t < NB; t++) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const bool up = lane & o;
#pragma unroll
                for (int k = 0; k < o; k++) {
                    // this lane keeps the half its bit names and sends the other
                    const float keep = up ? a[t][k + o] : a[t][k], send = up ? a[t][k] : a[t][k + o];
                    a[t][k] = keep + __shfl_xor_sync(0xffffffffu, send, o);
                }
            }
            sc[t] = a[t][0] * scale;
        }
    }
    const u32 see = lane < np ? vm[lane] : 0u;
    float m[NB], l[NB];
#pragma unroll
    for (int t = 0; t < NB; t++) {
        const bool on = (see >> t) & 1u;
        float mx = on ? sc[t] : -1e30f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float w = on ? expf(sc[t] - mx) : 0.0f;
        wt[g][t][lane] = w;
        m[t] = mx;
        l[t] = wsum(w);
    }
    __syncthreads();
    float4 o[NB][2];
#pragma unroll
    for (int t = 0; t < NB; t++) o[t][0] = o[t][1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < 32; k++) {
        const float4 v0 = sv[64 * k + 2 * lane], v1 = sv[64 * k + 2 * lane + 1];
#pragma unroll
        for (int t = 0; t < NB; t++) {
            const float w = wt[g][t][k];
            o[t][0].x += w * v0.x; o[t][0].y += w * v0.y; o[t][0].z += w * v0.z; o[t][0].w += w * v0.w;
            o[t][1].x += w * v1.x; o[t][1].y += w * v1.y; o[t][1].z += w * v1.z; o[t][1].w += w * v1.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NB; t++) {
        if (t >= rn) break;
        const u64 base = base0 + t * step;
        if (lane == 0) { part_ml[2 * base] = m[t]; part_ml[2 * base + 1] = l[t]; }
        float4* op = (float4*)(part_o + base * 256) + 2 * lane;
        op[0] = o[t][0];
        op[1] = o[t][1];
    }
}

template <int NB>
__device__ __forceinline__ void qsa_win_t(const float* __restrict__ qq, const float* __restrict__ keys,
                                          const float* __restrict__ vals, const u32* __restrict__ ent,
                                          const u32* __restrict__ bits, float* __restrict__ part_ml,
                                          float* __restrict__ part_o, const int* __restrict__ pos_p, int n, int mwords, int ks, float scale)
{
    // 8 groups (a warp each), heads of 256 (eight dims a lane), rows of 512 floats a position
    // 32 positions of keys, of values, then the weights (`QSA_WIN_SMEM`)
    extern __shared__ __align__(16) float4 sk[];
    float4* sv = sk + 32 * 64;
    float (*wt)[NB][32] = (float (*)[NB][32])(sv + 32 * 64);
    __shared__ int ps[32];
    __shared__ u32 vm[32];
    const int tid = threadIdx.x, lane = tid & 31, g = tid >> 5, slice = blockIdx.y;
    const int kh = blockIdx.x & 1, r0 = 4 * (int)(blockIdx.x >> 1), rn = min(NB, n - r0);
    const int pos0 = pos_p[0], b0 = (pos0 + 1) >> 2;
    const bool last = slice == 0;
    float4 q[NB][2];
    float4 kv[8], vv[8];
    int np = 0;
    #define QW_Q() \
        _Pragma("unroll") for (int t = 0; t < NB; t++) { \
            const float4* qp = (const float4*)(qq + (((u64)kh * n + r0 + t) * 8 + g) * 256) + 2 * lane; \
            q[t][0] = t < rn ? qp[0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f); q[t][1] = t < rn ? qp[1] : q[t][0]; }
    // the eight float4s of keys and of values this thread brings in: position i / 64 of the slice, its float4 i % 64
    #define QW_KV() \
        _Pragma("unroll") for (int k = 0; k < 8; k++) { \
            const int i = 256 * k + tid, j = i >> 6; \
            if (j < np) { \
                const u64 at = (u64)pp(j) * 128 + 64 * kh + (i & 63); \
                kv[k] = ((const float4*)keys)[at]; vv[k] = ((const float4*)vals)[at]; } \
            else { kv[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); vv[k] = kv[k]; } }
    if (ent && !last) {
        QW_Q();
        PDL_PRO();
        const int ne = (int)ent[0], e0 = (slice - 1) * 8;
        const int m = min(8, ne - e0);
        if (m > 0) {
            np = 4 * m;
            u32 e[8];
#pragma unroll
            for (int j = 0; j < 8; j++) e[j] = j < m ? ent[1 + e0 + j] : 0u;
            if (tid < 32) { ps[tid] = (int)(e[tid >> 2] & 0xffffffu) * 4 + (tid & 3); vm[tid] = (e[tid >> 2] >> 24) >> r0; }
            auto pp = [&](int j) { return (int)(e[j >> 2] & 0xffffffu) * 4 + (j & 3); };
            QW_KV();
        }
    } else {
        const int p0 = last ? 4 * b0 : 32 * (slice - 1);
        np = last ? pos0 + n - p0 : max(0, min(32, 4 * b0 - p0));
        auto pp = [&](int j) { return p0 + j; };
        if (np > 0) QW_KV();
        PDL_PRO();
        if (np > 0) QW_Q();
        if (np > 0 && tid < 32) {
            const int p = p0 + tid, b = p >> 2;
            u32 m = 0u;
#pragma unroll
            for (int t = 0; t < NB; t++) {
                const int at = pos0 + r0 + t;
                bool see = t < rn && p <= at;
                if (see && last && bits && b < (at + 1) >> 2) see = (bits[(u64)(r0 + t) * mwords + (b >> 5)] >> (b & 31)) & 1u;
                if (see) m |= 1u << t;
            }
            vm[tid] = tid < np ? m : 0u;
        }
    }
    if (np <= 0) {
        // `q4_qsa_wsum` counts the slices in use as this does, and always takes slice 0: its sums say there is nothing
        if (last && lane == 0)
            for (int t = 0; t < rn; t++) part_ml[2 * ((((u64)kh * n + r0 + t) * 8 + g) * ks + slice) + 1] = 0.0f;
        return;
    }
    win_core<NB>(sk, sv, wt, vm, q, kv, vv, np, rn, (((u64)kh * n + r0) * 8 + g) * ks + slice, (u64)8 * ks, part_ml, part_o, scale);
}
#define Q4_QW(NB) \
    extern "C" __global__ void __launch_bounds__(256) q4_qsa_win##NB(const float* __restrict__ qq, const float* __restrict__ keys, \
        const float* __restrict__ vals, const u32* __restrict__ ent, const u32* __restrict__ bits, float* __restrict__ part_ml, \
        float* __restrict__ part_o, const int* __restrict__ pos_p, int n, int mwords, int ks, float scale) \
    { qsa_win_t<NB>(qq, keys, vals, ent, bits, part_ml, part_o, pos_p, n, mwords, ks, scale); }
Q4_QW(1) Q4_QW(2) Q4_QW(3) Q4_QW(4)

// A query head a block: the slices' outputs weighed by their maxima against the largest, over the sum. 256 threads, four a
// float4 of the head, each a quarter of the slices with its loads in flight.
extern "C" __global__ void __launch_bounds__(256) q4_qsa_wsum(const float* __restrict__ part_ml, const float* __restrict__ part_o,
                                                              float* __restrict__ qo, const u32* __restrict__ ent, const int* __restrict__ pos_p, int stride)
{
    __shared__ float w[1024];
    __shared__ float inv;
    __shared__ float4 red[4][64];
    const int tid = threadIdx.x, d4 = tid & 63, part = tid >> 6;
    const u64 base = (u64)blockIdx.x * stride;
    const int ks = 1 + ((ent ? (int)ent[0] : (pos_p[0] + 1) >> 2) + 7) / 8;
    PDL_PRO();
    float mx = -1e30f;
    for (int s = tid; s < ks; s += 256) if (part_ml[2 * (base + s) + 1] > 0.0f) mx = fmaxf(mx, part_ml[2 * (base + s)]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) w[tid >> 5] = mx;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; k++) mx = fmaxf(mx, w[k]);
    __syncthreads();
    float l = 0.0f;
    for (int s = tid; s < ks; s += 256) {
        const float ls = part_ml[2 * (base + s) + 1], e = ls > 0.0f ? expf(part_ml[2 * (base + s)] - mx) : 0.0f;
        w[s] = e;
        l += e * ls;
    }
    l = wsum(l);
    if ((tid & 31) == 0) red[0][tid >> 5].x = l;
    __syncthreads();
    if (tid == 0) {
        float a = 0.0f;
        for (int k = 0; k < 8; k++) a += red[0][k].x;
        inv = a > 0.0f ? 1.0f / a : 0.0f;
    }
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4* po = (const float4*)(part_o + base * 256) + d4;
    for (int s = part; s < ks; s += 32) {
        float4 v[8];
#pragma unroll
        for (int k = 0; k < 8; k++) { const int j = s + 4 * k; if (j < ks && w[j] > 0.0f) v[k] = po[(u64)j * 64]; }
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const int j = s + 4 * k;
            if (j < ks && w[j] > 0.0f) { const float e = w[j]; acc.x += e * v[k].x; acc.y += e * v[k].y; acc.z += e * v[k].z; acc.w += e * v[k].w; }
        }
    }
    __syncthreads();
    red[part][d4] = acc;
    __syncthreads();
    if (part == 0) {
        const float4 a = red[0][d4], b = red[1][d4], c = red[2][d4], d = red[3][d4];
        ((float4*)qo)[(u64)blockIdx.x * 64 + d4] = make_float4((a.x + b.x + c.x + d.x) * inv, (a.y + b.y + c.y + d.y) * inv,
                                                               (a.z + b.z + c.z + d.z) * inv, (a.w + b.w + c.w + d.w) * inv);
    }
}
