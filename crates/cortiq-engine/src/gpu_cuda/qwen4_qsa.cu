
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

#else
// Before Ampere there is no such tensor-core form: the dense pass stays.
extern "C" __global__ void q4_qsa_half() {}
extern "C" __global__ void q4_qsa_uni() {}
extern "C" __global__ void q4_qsa_uatt() {}
extern "C" __global__ void q4_qsa_dec_part() {}
extern "C" __global__ void q4_qsa_dec_part_g() {}
extern "C" __global__ void q4_qsa_dec_sum() {}
#endif
