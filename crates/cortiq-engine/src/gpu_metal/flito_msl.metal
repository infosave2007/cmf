// FLiTo on Metal: the kernels of `gpu_metal/flito.rs`, compiled after
// `qi21_msl.metal` (its `qi_fc` fragment map and `qi_fragprobe`).
//
// - fl_mm: the products, f16 planes [np][kp] (np a multiple of 64, kp of
//   32, zeros past the real n × k) times f16 activations, f32 accumulation
//   (the Qwen-Image `qi_mm` schedule: 64 tokens × 64 features × 32 k a
//   128-thread group); the epilogue adds a bias, applies an activation and
//   stores f32 or f16 for the real columns only, or (epi 2) the SwiGLU of
//   a plane whose gate and up rows alternate in 8-row panels;
// - fl_flash_64 / fl_flash_128: flash attention, queries of one panel and
//   keys / values of another (cross-attention), 32-key blocks;
// - the row kernels: norms into f16 operands, a residual fused with the
//   next norm, residuals, activations, SwiGLU, a projection's split into
//   the attention panel with its whole-vector RMS norm, strided copies,
//   f32 → f16 with zero padding, the 3-D convolution's im2col and pixel
//   shuffle, attention inside voxel windows, the Gaussians' decode and the
//   narrow f32 input projections.
//
// Activation rows are padded by the host to a multiple of 64 plus 64: the
// product and the attention read whole tiles without guards.

constant uint FL_NONE = 0xFFFFFFFFu;

static inline float fl_erf(float x) {
    const float a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return copysign(1.0f - poly * exp(-a * a), x);
}

static inline float fl_act(float v, uint a) {
    if (a == 1u) return 0.5f * v * (1.0f + fl_erf(v * 0.70710678118f));
    if (a == 2u) return 0.5f * v * (1.0f + tanh(clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f)));
    if (a == 3u) return v / (1.0f + exp(-v));
    return v;
}

static inline half fl_h16(float v) {
    return (half)clamp(v, -65504.0f, 65504.0f);
}

// Sum over a 256-thread group (8 simdgroups).
static inline float fl_tsum(float v, threadgroup float* red, ushort sg, ushort lane) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (ushort i = 0; i < 8; ++i) r += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// ─────────────────────────── products ───────────────────────────
struct FlMm {
    uint n;     // token rows (stores skipped past n)
    uint nout;  // real output features (stores skipped past them)
    uint K;     // the plane's kp
    uint ldx;   // X row stride (halves)
    uint xoff;  // X offset (halves)
    uint ldy;   // Y row stride (elements)
    uint yoff;  // Y offset (elements)
    uint bo;    // bias offset in cw, or FL_NONE
    uint act;
    uint epi;   // 0 f32, 1 f16, 2 SwiGLU f16 (features = rows / 2)
    uint pad0;
    uint pad1;
};

kernel void fl_mm(
    device const half* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const float* cw [[buffer(3)]],
    constant FlMm& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    threadgroup half sw[2048];
    threadgroup half sx[2048];
    const uint t0 = tg.x * 64u, o0 = tg.y * 64u, K = p.K;
    const uint r = tid >> 1, kh = (tid & 1u) * 16u;
    device const uint4* wp = (device const uint4*)(W + (ulong)(o0 + r) * K + kh);
    device const uint4* xp = (device const uint4*)(X + p.xoff + (ulong)(t0 + r) * p.ldx + kh);
    const ushort sgo = sg & 1, sgt = sg >> 1;
    simdgroup_float8x8 acc[4][4];
    for (ushort i = 0; i < 4; ++i)
        for (ushort j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint4 wa = wp[0], wb = wp[1];
    uint4 xa = xp[0], xb = xp[1];
    threadgroup uint4* xd = (threadgroup uint4*)(sx + ((r / 8u) * 4u + kh / 8u) * 64u + (r % 8u) * 8u);
    const uint ob = r / 8u, oi = r % 8u;
    for (uint k0 = 0; k0 < K; k0 += 32u) {
        half hv[16];
        for (uint i = 0; i < 4u; ++i) {
            const half2 a = as_type<half2>(wa[i]), b = as_type<half2>(wb[i]);
            hv[2u * i] = a.x;
            hv[2u * i + 1u] = a.y;
            hv[8u + 2u * i] = b.x;
            hv[8u + 2u * i + 1u] = b.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 16u; ++i) {
            const uint kk = kh + i;
            sw[((kk / 8u) * 8u + ob) * 64u + (kk % 8u) * 8u + oi] = hv[i];
        }
        xd[0] = xa;
        xd[8] = xb;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + 32u < K) {
            wp += 4;
            wa = wp[0];
            wb = wp[1];
            xp += 4;
            xa = xp[0];
            xb = xp[1];
        }
        #pragma clang loop unroll(full)
        for (ushort kb = 0; kb < 4; ++kb) {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i)
                simdgroup_load(a[i], sx + ((4u * sgt + i) * 4u + kb) * 64u, 8);
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j)
                simdgroup_load(b[j], sw + (kb * 8u + 4u * sgo + j) * 64u, 8);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i)
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    if (t0 + 32u * sgt >= p.n) return;
    const short2 fc = qi_fc(lane);
    device half* Yh = (device half*)Y;
    if (p.epi == 2u) {
        for (ushort jj = 0; jj < 2; ++jj) {
            const uint f = (o0 + 32u * sgo) / 2u + 8u * jj + (uint)fc.y;
            for (ushort i = 0; i < 4; ++i) {
                const uint t = t0 + 32u * sgt + 8u * i + (uint)fc.x;
                if (t >= p.n) continue;
                const float g0 = acc[i][2 * jj].thread_elements()[0], g1 = acc[i][2 * jj].thread_elements()[1];
                const float u0 = acc[i][2 * jj + 1].thread_elements()[0], u1 = acc[i][2 * jj + 1].thread_elements()[1];
                const ulong yi = (ulong)p.yoff + (ulong)t * p.ldy + f;
                Yh[yi] = fl_h16(fl_act(g0, 3u) * u0);
                Yh[yi + 1] = fl_h16(fl_act(g1, 3u) * u1);
            }
        }
        return;
    }
    for (ushort j = 0; j < 4; ++j) {
        const uint o = o0 + 32u * sgo + 8u * j + (uint)fc.y;
        if (o >= p.nout) continue;
        const bool two = o + 1u < p.nout;
        const float b0 = p.bo != FL_NONE ? cw[p.bo + o] : 0.0f;
        const float b1 = (p.bo != FL_NONE && two) ? cw[p.bo + o + 1u] : 0.0f;
        for (ushort i = 0; i < 4; ++i) {
            const uint t = t0 + 32u * sgt + 8u * i + (uint)fc.x;
            if (t >= p.n) continue;
            const ulong yi = (ulong)p.yoff + (ulong)t * p.ldy + o;
            const float v0 = fl_act(acc[i][j].thread_elements()[0] + b0, p.act);
            const float v1 = fl_act(acc[i][j].thread_elements()[1] + b1, p.act);
            if (p.epi == 0u) {
                Y[yi] = v0;
                if (two) Y[yi + 1] = v1;
            } else {
                Yh[yi] = fl_h16(v0);
                if (two) Yh[yi + 1] = fl_h16(v1);
            }
        }
    }
}

// ─────────────────────────── attention ───────────────────────────
// Queries from Q (rows ldq apart, head h at column h·HD), keys and values
// from KV (rows ldk apart, at k_col + h·HD and v_col + h·HD); the scores
// times `scale` (1/√hd · log2 e); out [nq][ldo] f16 at column h·HD.
struct FlFa {
    uint nq;
    uint nk;
    uint ldq;
    uint ldk;
    uint k_col;
    uint v_col;
    uint ldo;
    float scale;
};

// A simdgroup takes NQF fragments of 8 queries: each K / V fragment it
// loads from threadgroup memory feeds NQF products.
template <ushort HD, ushort NQF, ushort BK>
static inline void fl_flash_body(
    device const half* Q, device const half* KV, device half* O, constant FlFa& p,
    threadgroup half* sk, threadgroup half* sv,
    uint tid, ushort sg, ushort lane, uint2 tg)
{
    constexpr ushort NSG = 8;
    constexpr uint NT = 32u * NSG;
    constexpr ushort NF = HD / 8;
    constexpr uint CPR = HD / 8u;
    constexpr uint CH = (BK * CPR) / NT;
    constexpr ushort NC = BK / 8;
    constexpr uint QS = 8u * NQF;
    const uint h = tg.y;
    const uint q0 = tg.x * (QS * NSG) + QS * sg;
    const uint hq = h * HD;
    const uint hk = p.k_col + h * HD;
    const uint hv = p.v_col + h * HD;
    simdgroup_half8x8 qf[NQF][NF];
    simdgroup_float8x8 of[NQF][NF];
    float m[NQF], l[NQF];
    #pragma clang loop unroll(full)
    for (ushort f = 0; f < NQF; ++f) {
        const uint qi = min(q0 + 8u * f, p.nq - 8u);
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < NF; ++d) {
            simdgroup_load(qf[f][d], Q + (ulong)qi * p.ldq + hq + 8u * d, p.ldq);
            of[f][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        m[f] = -INFINITY;
        l[f] = 0.0f;
    }
    const short2 fc = qi_fc(lane);
    uint ckey[CH], cpart[CH];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < CH; ++c) {
        const uint ch = tid + c * NT;
        ckey[c] = ch / CPR;
        cpart[c] = (ch % CPR) * 8u;
    }
    // the next block's keys and values wait in registers while this one
    // is multiplied
    uint4 kq[CH], vq[CH];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < CH; ++c) {
        device const half* row = KV + (ulong)min(ckey[c], p.nk - 1u) * p.ldk;
        kq[c] = *(device const uint4*)(row + hk + cpart[c]);
        vq[c] = *(device const uint4*)(row + hv + cpart[c]);
    }
    for (uint kb0 = 0; kb0 < p.nk; kb0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < CH; ++c) {
            const uint off = ckey[c] * HD + cpart[c];
            *(threadgroup uint4*)(sk + off) = kq[c];
            *(threadgroup uint4*)(sv + off) = vq[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kb0 + BK < p.nk) {
            #pragma clang loop unroll(full)
            for (uint c = 0; c < CH; ++c) {
                device const half* row = KV + (ulong)min(kb0 + BK + ckey[c], p.nk - 1u) * p.ldk;
                kq[c] = *(device const uint4*)(row + hk + cpart[c]);
                vq[c] = *(device const uint4*)(row + hv + cpart[c]);
            }
        }
        simdgroup_float8x8 s[NQF][NC];
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < NC; ++c) {
            #pragma clang loop unroll(full)
            for (ushort f = 0; f < NQF; ++f) s[f][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (ushort d = 0; d < NF; ++d) {
                simdgroup_half8x8 kf;
                simdgroup_load(kf, sk + 8u * c * HD + 8u * d, HD, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (ushort f = 0; f < NQF; ++f) simdgroup_multiply_accumulate(s[f][c], qf[f][d], kf, s[f][c]);
            }
        }
        simdgroup_half8x8 pf[NQF][NC];
        #pragma clang loop unroll(full)
        for (ushort f = 0; f < NQF; ++f) {
            float mx = -INFINITY;
            if (kb0 + BK <= p.nk) {
                #pragma clang loop unroll(full)
                for (ushort c = 0; c < NC; ++c) {
                    s[f][c].thread_elements()[0] *= p.scale;
                    s[f][c].thread_elements()[1] *= p.scale;
                    mx = max(mx, max(s[f][c].thread_elements()[0], s[f][c].thread_elements()[1]));
                }
            } else {
                #pragma clang loop unroll(full)
                for (ushort c = 0; c < NC; ++c) {
                    const uint k0 = kb0 + 8u * c + (uint)fc.y;
                    s[f][c].thread_elements()[0] = k0 < p.nk ? s[f][c].thread_elements()[0] * p.scale : -INFINITY;
                    s[f][c].thread_elements()[1] = k0 + 1u < p.nk ? s[f][c].thread_elements()[1] * p.scale : -INFINITY;
                    mx = max(mx, max(s[f][c].thread_elements()[0], s[f][c].thread_elements()[1]));
                }
            }
            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 8));
            const float mn = max(m[f], mx);
            const float alpha = (m[f] == -INFINITY) ? 0.0f : exp2(m[f] - mn);
            float rsum = 0.0f;
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < NC; ++c) {
                const float p0 = exp2(s[f][c].thread_elements()[0] - mn);
                const float p1 = exp2(s[f][c].thread_elements()[1] - mn);
                rsum += p0 + p1;
                pf[f][c].thread_elements()[0] = (half)p0;
                pf[f][c].thread_elements()[1] = (half)p1;
            }
            rsum += simd_shuffle_xor(rsum, 1);
            rsum += simd_shuffle_xor(rsum, 8);
            l[f] = l[f] * alpha + rsum;
            m[f] = mn;
            if (simd_any(alpha != 1.0f)) {
                #pragma clang loop unroll(full)
                for (ushort d = 0; d < NF; ++d) {
                    of[f][d].thread_elements()[0] *= alpha;
                    of[f][d].thread_elements()[1] *= alpha;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < NC; ++c) {
            #pragma clang loop unroll(full)
            for (ushort d = 0; d < NF; ++d) {
                simdgroup_half8x8 vf;
                simdgroup_load(vf, sv + 8u * c * HD + 8u * d, HD);
                #pragma clang loop unroll(full)
                for (ushort f = 0; f < NQF; ++f) simdgroup_multiply_accumulate(of[f][d], pf[f][c], vf, of[f][d]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort f = 0; f < NQF; ++f) {
        const uint qf0 = q0 + 8u * f;
        if (qf0 >= p.nq) return;
        const uint qi = min(qf0, p.nq - 8u);
        const float inv = 1.0f / l[f];
        const uint orow = qi + (uint)fc.x;
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < NF; ++d) {
            const uint col = hq + 8u * d + (uint)fc.y;
            *(device half2*)(O + (ulong)orow * p.ldo + col) =
                half2(fl_h16(of[f][d].thread_elements()[0] * inv), fl_h16(of[f][d].thread_elements()[1] * inv));
        }
    }
}

#define FL_FA_ARGS \
    device const half* Q [[buffer(0)]], \
    device const half* KV [[buffer(1)]], \
    device half* O [[buffer(2)]], \
    constant FlFa& p [[buffer(3)]], \
    uint tid [[thread_index_in_threadgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]

#define FL_FLASH(NAME, HD) \
kernel void NAME(FL_FA_ARGS) \
{ \
    threadgroup half sk[32 * HD]; \
    threadgroup half sv[32 * HD]; \
    fl_flash_body<HD, 2, 32>(Q, KV, O, p, sk, sv, tid, sg, lane, tg.xy); \
}

FL_FLASH(fl_flash_64, 64)
FL_FLASH(fl_flash_128, 128)

// ─────────────────────────── rows ───────────────────────────
#define FL_ROW_IDS \
    uint r [[threadgroup_position_in_grid]], \
    ushort lid [[thread_index_in_threadgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]]

// A row normalized (mode 0 LayerNorm, 1 RMS norm, 2 none), times w, plus
// b, the activation; into o16 (flag 1) and/or o32 (flag 2) at ooff, rows
// old apart. A 256-thread group a row.
struct FlNorm {
    uint w, rows, wo, bo;
    float eps;
    uint mode, act, flags, xoff, xld, ooff, old;
};

kernel void fl_norm(
    device const float* x [[buffer(0)]],
    device half* o16 [[buffer(1)]],
    device float* o32 [[buffer(2)]],
    device const float* cw [[buffer(3)]],
    constant FlNorm& p [[buffer(4)]],
    FL_ROW_IDS)
{
    threadgroup float red[8];
    if (r >= p.rows) return;
    device const float* xr = x + p.xoff + (ulong)r * p.xld;
    float mean = 0.0f, inv = 1.0f;
    if (p.mode == 0u) {
        float a = 0.0f;
        for (uint i = lid; i < p.w; i += 256u) a += xr[i];
        mean = fl_tsum(a, red, sg, lane) / (float)p.w;
        float q = 0.0f;
        for (uint i = lid; i < p.w; i += 256u) {
            const float d = xr[i] - mean;
            q += d * d;
        }
        inv = rsqrt(fl_tsum(q, red, sg, lane) / (float)p.w + p.eps);
    } else if (p.mode == 1u) {
        float q = 0.0f;
        for (uint i = lid; i < p.w; i += 256u) q += xr[i] * xr[i];
        inv = rsqrt(fl_tsum(q, red, sg, lane) / (float)p.w + p.eps);
    }
    const ulong ob = (ulong)p.ooff + (ulong)r * p.old;
    for (uint i = lid; i < p.w; i += 256u) {
        float y = (xr[i] - mean) * inv;
        if (p.wo != FL_NONE) y *= cw[p.wo + i];
        if (p.bo != FL_NONE) y += cw[p.bo + i];
        y = fl_act(y, p.act);
        if ((p.flags & 1u) != 0u) o16[ob + i] = fl_h16(y);
        if ((p.flags & 2u) != 0u) o32[ob + i] = y;
    }
}

// x += g · (y + rb) over a row, then its norm (no activation) into o16.
struct FlRn {
    uint w, rows, g, rb, wo, bo;
    float eps;
    uint mode;
};

kernel void fl_rn(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device half* o16 [[buffer(2)]],
    device const float* cw [[buffer(3)]],
    constant FlRn& p [[buffer(4)]],
    FL_ROW_IDS)
{
    threadgroup float red[8];
    if (r >= p.rows) return;
    const ulong b = (ulong)r * p.w;
    float a = 0.0f;
    for (uint i = lid; i < p.w; i += 256u) {
        float t = y[b + i];
        if (p.rb != FL_NONE) t += cw[p.rb + i];
        if (p.g != FL_NONE) t *= cw[p.g + i];
        t += x[b + i];
        x[b + i] = t;
        a += p.mode == 0u ? t : t * t;
    }
    float mean = 0.0f, inv;
    if (p.mode == 0u) {
        mean = fl_tsum(a, red, sg, lane) / (float)p.w;
        float q = 0.0f;
        for (uint i = lid; i < p.w; i += 256u) {
            const float d = x[b + i] - mean;
            q += d * d;
        }
        inv = rsqrt(fl_tsum(q, red, sg, lane) / (float)p.w + p.eps);
    } else {
        inv = rsqrt(fl_tsum(a, red, sg, lane) / (float)p.w + p.eps);
    }
    for (uint i = lid; i < p.w; i += 256u) {
        float o = (x[b + i] - mean) * inv;
        if (p.wo != FL_NONE) o *= cw[p.wo + i];
        if (p.bo != FL_NONE) o += cw[p.bo + i];
        o16[b + i] = fl_h16(o);
    }
}

// A part of a projection's rows (d values from yoff + r · stride) plus its
// bias, RMS-normed over the whole part and times w when wo is given, into
// the f16 panel at column col of rows ld wide.
struct FlPack {
    uint rows, stride, yoff, d, bo, wo;
    float eps;
    uint ld, col, pad0, pad1, pad2;
};

kernel void fl_pack(
    device const float* y [[buffer(0)]],
    device half* pan [[buffer(1)]],
    device const float* cw [[buffer(2)]],
    constant FlPack& p [[buffer(3)]],
    FL_ROW_IDS)
{
    threadgroup float red[8];
    if (r >= p.rows) return;
    device const float* yr = y + p.yoff + (ulong)r * p.stride;
    float inv = 1.0f;
    if (p.wo != FL_NONE) {
        float q = 0.0f;
        for (uint i = lid; i < p.d; i += 256u) {
            float t = yr[i];
            if (p.bo != FL_NONE) t += cw[p.bo + i];
            q += t * t;
        }
        inv = rsqrt(fl_tsum(q, red, sg, lane) / (float)p.d + p.eps);
    }
    device half* o = pan + (ulong)r * p.ld + p.col;
    for (uint i = lid; i < p.d; i += 256u) {
        float t = yr[i];
        if (p.bo != FL_NONE) t += cw[p.bo + i];
        if (p.wo != FL_NONE) t *= inv * cw[p.wo + i];
        o[i] = fl_h16(t);
    }
}

// ─────────────────────────── elementwise ───────────────────────────
// x[xoff + i] += g[c] · (y[yoff + i] + b[c]), c = i % w.
struct FlResid { uint w, total, g, b, xoff, yoff, pad0, pad1; };

kernel void fl_resid(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* cw [[buffer(2)]],
    constant FlResid& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.total) return;
    const uint c = i % p.w;
    float v = y[p.yoff + i];
    if (p.b != FL_NONE) v += cw[p.b + c];
    if (p.g != FL_NONE) v *= cw[p.g + c];
    x[p.xoff + i] += v;
}

// o[r][j] = f16(silu(y[r][j] + b[j]) · (y[r][f + j] + b[f + j])).
struct FlGlu { uint f, total, b, pad0; };

kernel void fl_glu(
    device const float* y [[buffer(0)]],
    device half* o16 [[buffer(1)]],
    device const float* cw [[buffer(2)]],
    constant FlGlu& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.total) return;
    const uint r = i / p.f, j = i - r * p.f;
    float g = y[(ulong)r * 2u * p.f + j];
    float u = y[(ulong)r * 2u * p.f + p.f + j];
    if (p.b != FL_NONE) {
        g += cw[p.b + j];
        u += cw[p.b + p.f + j];
    }
    o16[i] = fl_h16(fl_act(g, 3u) * u);
}

// y[yoff + r · ldy + c] = x[xoff + r · ldx + c] over rows of w.
struct FlRows { uint w, total, xoff, ldx, yoff, ldy, pad0, pad1; };

kernel void fl_rows(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant FlRows& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.total) return;
    const uint r = i / p.w, c = i - r * p.w;
    y[(ulong)p.yoff + (ulong)r * p.ldy + c] = x[(ulong)p.xoff + (ulong)r * p.ldx + c];
}

// f32 rows of k into f16 rows of kp (zeros past k).
struct FlHalf { uint k, kp, total, pad0; };

kernel void fl_half(
    device const float* x [[buffer(0)]],
    device half* o [[buffer(1)]],
    constant FlHalf& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.total) return;
    const uint r = i / p.kp, c = i - r * p.kp;
    o[i] = c < p.k ? fl_h16(x[(ulong)r * p.k + c]) : (half)0.0f;
}

// im2col of a grid [s³][ci] (f16, ci = 8 · c8) for a 3x3x3 convolution with
// zero padding, tap-major: rows of kp8 uint4 (eight f16 each), tap
// ((dz · 3 + dy) · 3 + dx) at c8 · tap, zeros past 27 · c8.
struct FlIm2col { uint s, c8, kp8, total; };

kernel void fl_im2col(
    device const uint4* x [[buffer(0)]],
    device uint4* col [[buffer(1)]],
    constant FlIm2col& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.total) return;
    const uint j = i % p.kp8, vox = i / p.kp8;
    uint4 v = uint4(0u);
    if (j < 27u * p.c8) {
        const uint cc = j % p.c8, kk = j / p.c8, s = p.s;
        const int xx = (int)(vox % s), yy = (int)((vox / s) % s), zz = (int)(vox / (s * s));
        const int iz = zz + (int)(kk / 9u) - 1;
        const int iy = yy + (int)((kk / 3u) % 3u) - 1;
        const int ix = xx + (int)(kk % 3u) - 1;
        const int si = (int)s;
        if (iz >= 0 && iy >= 0 && ix >= 0 && iz < si && iy < si && ix < si)
            v = x[(((uint)iz * s + (uint)iy) * s + (uint)ix) * p.c8 + cc];
    }
    col[i] = v;
}

// TRELLIS's 3-D pixel shuffle: [s³][c · 8] → [(2s)³][c].
struct FlShuffle { uint s, c, total, pad0; };

kernel void fl_shuffle(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant FlShuffle& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.total) return;
    const uint t = 2u * p.s, ch = i % p.c, vox = i / p.c;
    const uint X = vox % t, Yy = (vox / t) % t, Z = vox / (t * t);
    const uint sub = (Z & 1u) * 4u + (Yy & 1u) * 2u + (X & 1u);
    y[i] = x[((((Z >> 1u) * p.s + (Yy >> 1u)) * p.s + (X >> 1u)) * p.c + ch) * 8u + sub];
}

// Attention inside voxel windows, head width 64: `tab` holds the order
// (window by window), each position's window and the windows' starts. A
// thread a (position, head); q, k, v from the panel's columns 0, d, 2d.
struct FlWin { uint n, d, ld, oo, wo, so; float scale; uint pad0; };

kernel void fl_window(
    device const half4* pan [[buffer(0)]],
    device half4* att [[buffer(1)]],
    device const uint* tab [[buffer(2)]],
    constant FlWin& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint pos = tg.x * 64u + tid, h = tg.y;
    if (pos >= p.n) return;
    const uint t = tab[p.oo + pos], w = tab[p.wo + pos];
    const uint a = tab[p.so + w], e = tab[p.so + w + 1u];
    float4 qv[16], ov[16];
    const ulong qb = ((ulong)t * p.ld + h * 64u) / 4u;
    for (uint j = 0; j < 16u; ++j) {
        qv[j] = float4(pan[qb + j]) * p.scale;
        ov[j] = float4(0.0f);
    }
    float m = -3.0e38f, l = 0.0f;
    for (uint i = a; i < e; ++i) {
        const uint s = tab[p.oo + i];
        const ulong kb = ((ulong)s * p.ld + p.d + h * 64u) / 4u;
        float sc = 0.0f;
        for (uint j = 0; j < 16u; ++j) sc += dot(qv[j], float4(pan[kb + j]));
        const float nm = max(m, sc);
        const float f = exp(m - nm), pe = exp(sc - nm);
        l = l * f + pe;
        m = nm;
        const ulong vb = ((ulong)s * p.ld + 2u * p.d + h * 64u) / 4u;
        for (uint j = 0; j < 16u; ++j) ov[j] = ov[j] * f + pe * float4(pan[vb + j]);
    }
    const float il = 1.0f / l;
    const ulong ob = ((ulong)t * p.d + h * 64u) / 4u;
    for (uint j = 0; j < 16u; ++j) att[ob + j] = half4(clamp(ov[j] * il, float4(-65504.0f), float4(65504.0f)));
}

// The heads' raw outputs as Gaussians, planar: xyz [N][3], rot [N][4] (unit,
// w first), scale [N][3], opacity [N], its logit [N], sh [N][48].
struct FlGauss { uint total, per, sld, cld; float region, sscale, smin, obias; };

static inline float fl_sig(float x) { return 1.0f / (1.0f + exp(-x)); }

kernel void fl_gauss(
    device const float* sh [[buffer(0)]],
    device const float* co [[buffer(1)]],
    device const float* cells [[buffer(2)]],
    device float* o [[buffer(3)]],
    constant FlGauss& p [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.total) return;
    const uint cell = i / p.per, g = i - cell * p.per;
    const ulong s = (ulong)cell * p.sld + g * 10u;
    const uint cb = cell * 3u;
    const ulong n = p.total;
    for (uint d = 0; d < 3u; ++d) o[i * 3u + d] = (fl_sig(sh[s + d]) * 2.0f - 1.0f) * p.region + cells[cb + d];
    const float4 q = float4(sh[s + 3], sh[s + 4], sh[s + 5], sh[s + 6]);
    const float inv = 1.0f / max(sqrt(dot(q, q)), 1e-12f);
    const ulong rb = 3u * n + (ulong)i * 4u;
    o[rb] = q.x * inv;
    o[rb + 1] = q.y * inv;
    o[rb + 2] = q.z * inv;
    o[rb + 3] = q.w * inv;
    for (uint d = 0; d < 3u; ++d) {
        const float v = fl_sig(sh[s + 7 + d]) * p.sscale;
        o[7u * n + (ulong)i * 3u + d] = sqrt(v * v + p.smin * p.smin);
    }
    const ulong c = (ulong)cell * p.cld + g * 49u;
    const float z = co[c] + p.obias;
    o[10u * n + i] = fl_sig(z);
    o[11u * n + i] = z;
    for (uint k = 0; k < 48u; ++k) o[12u * n + (ulong)i * 48u + k] = co[c + 1 + k];
}

// A narrow projection in f32: y[r][o] = Σ_j x[r][j] · w[o][j] + b[o], x f32
// [n][k], w the f16 plane [..][kp]; a thread an output.
struct FlLin { uint k, kp, m, total, b, yld, pad0, pad1; };

kernel void fl_lin(
    device const float* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* cw [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant FlLin& p [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.total) return;
    const uint r = i / p.m, o = i - r * p.m;
    float a = 0.0f;
    for (uint j = 0; j < p.k; ++j) a = fma(x[(ulong)r * p.k + j], (float)w[(ulong)o * p.kp + j], a);
    if (p.b != FL_NONE) a += cw[p.b + o];
    y[(ulong)r * p.yld + o] = a;
}
