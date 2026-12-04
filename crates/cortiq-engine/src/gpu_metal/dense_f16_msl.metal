#include <metal_stdlib>
using namespace metal;

// Dense f16 projections on the Metal graphs (an f16 CMF file: every
// projection and the head stored as IEEE half, row-major [rows × cols]).
// The weights are read straight from the file's arena; f16 → f32 is exact,
// so both kernels accumulate the same products as the CPU's f16 kernels
// in f32.

// y[r] = W[r, :] · x for four rows per simdgroup: x is read once per four
// rows. cols4 = cols / 4.
kernel void f16_matvec_r4(
    device const half4*  w     [[buffer(0)]],
    device const float4* xs    [[buffer(1)]],
    device float*        y     [[buffer(2)]],
    constant uint&       cols4 [[buffer(3)]],
    constant uint&       rows  [[buffer(4)]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tgpos [[threadgroup_position_in_grid]],
    uint sgs   [[simdgroups_per_threadgroup]])
{
    uint r0 = (tgpos * sgs + sg) * 4u;
    if (r0 >= rows) return;
    // Rows past the end re-read the last row and are never written.
    uint ra = r0;
    uint rb = min(r0 + 1u, rows - 1u);
    uint rc = min(r0 + 2u, rows - 1u);
    uint rd = min(r0 + 3u, rows - 1u);
    device const half4* wa = w + (ulong)ra * cols4;
    device const half4* wb = w + (ulong)rb * cols4;
    device const half4* wc = w + (ulong)rc * cols4;
    device const half4* wd = w + (ulong)rd * cols4;
    float4 aa = float4(0.0f), ab = float4(0.0f), ac = float4(0.0f), ad = float4(0.0f);
    uint i = lane;
    for (; i + 32u < cols4; i += 64u) {
        float4 x0 = xs[i];
        float4 x1 = xs[i + 32u];
        aa += float4(wa[i]) * x0 + float4(wa[i + 32u]) * x1;
        ab += float4(wb[i]) * x0 + float4(wb[i + 32u]) * x1;
        ac += float4(wc[i]) * x0 + float4(wc[i + 32u]) * x1;
        ad += float4(wd[i]) * x0 + float4(wd[i + 32u]) * x1;
    }
    for (; i < cols4; i += 32u) {
        float4 x0 = xs[i];
        aa += float4(wa[i]) * x0;
        ab += float4(wb[i]) * x0;
        ac += float4(wc[i]) * x0;
        ad += float4(wd[i]) * x0;
    }
    float ta = simd_sum(aa.x + aa.y + aa.z + aa.w);
    float tb = simd_sum(ab.x + ab.y + ab.z + ab.w);
    float tc = simd_sum(ac.x + ac.y + ac.z + ac.w);
    float td = simd_sum(ad.x + ad.y + ad.z + ad.w);
    if (lane == 0u) {
        y[r0] = ta;
        if (r0 + 1u < rows) y[r0 + 1u] = tb;
        if (r0 + 2u < rows) y[r0 + 2u] = tc;
        if (r0 + 3u < rows) y[r0 + 3u] = td;
    }
}

// Y[m, n] = X[m, :] · W[n, :]  for a prompt chunk: X [nb × cols] f32,
// W [rows × cols] half, Y [nb × rows]. 64 weight rows × 32 positions per
// threadgroup of four simdgroups, f32 operand tiles (the activations keep
// their f32 range; `q8f_mul_mm_blob`'s tile layout). cols % 32 == 0.
kernel void f16_mul_mm(
    device const half*   w     [[buffer(0)]],
    device const float*  xs    [[buffer(1)]],
    device float*        y     [[buffer(2)]],
    constant uint&       cols  [[buffer(3)]],
    constant uint&       rows  [[buffer(4)]],
    constant uint&       nb    [[buffer(5)]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint2 tg   [[threadgroup_position_in_grid]])
{
    threadgroup char shmem[12288];
    threadgroup float* sa = (threadgroup float*)shmem;
    threadgroup float* sb = (threadgroup float*)(shmem + 64 * 32 * sizeof(float));
    const uint NK = 32u;
    uint r0 = tg.y * 64u;   // weight-row tile
    uint r1 = tg.x * 32u;   // position tile
    uint nr0 = min(rows - r0, 64u);
    uint nr1 = min(nb - r1, 32u);
    uint lr0 = min(tiitg / 2u, nr0 - 1u);
    uint il0 = tiitg % 2u;
    uint lr1 = min(tiitg / 4u, nr1 - 1u);
    uint iy  = 8u * (tiitg % 4u);

    device const half* wrow = w + (ulong)(r0 + lr0) * cols + 16u * il0;
    device const float* yrow = xs + (ulong)(r1 + lr1) * cols + iy;

    simdgroup_float8x8 ma[4];
    simdgroup_float8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (uint i = 0; i < 8u; ++i) {
        mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0; k0 < cols; k0 += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint sy = (tiitg / 2u) / 8u;
            uint lx = (tiitg / 2u) % 8u;
            device const half4* w4 = (device const half4*)wrow;
            float4 w0 = float4(w4[0]);
            float4 w1 = float4(w4[1]);
            float4 w2 = float4(w4[2]);
            float4 w3 = float4(w4[3]);
            float wv[16] = {
                w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w,
                w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w,
            };
            uint ib0 = 8u * (2u * il0) + sy;
            uint ib1 = 8u * (2u * il0 + 1u) + sy;
            for (uint i = 0; i < 8u; ++i) {
                sa[64u * ib0 + 8u * i + lx] = wv[i];
                sa[64u * ib1 + 8u * i + lx] = wv[i + 8u];
            }
        }
        {
            uint sx = tiitg % 4u;
            uint sy = (tiitg / 4u) / 8u;
            uint ly = (tiitg / 4u) % 8u;
            uint ib = 4u * sx + sy;
            device const float4* y4 = (device const float4*)yrow;
            float4 v0 = y4[0];
            float4 v1 = y4[1];
            threadgroup float* dst = sb + 64u * ib + 8u * ly;
            dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
            dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
        }
        wrow += NK;
        yrow += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const float* lsma = sa + 4u * 64u * (sgitg % 2u);
        threadgroup const float* lsmb = sb + 2u * 64u * (sgitg / 2u);
        #pragma clang loop unroll(full)
        for (short ik = 0; ik < 4; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; ++i) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    if (r0 + 64u <= rows && r1 + 32u <= nb) {
        // Interior tile: straight to device.
        device float* C = y + (r0 + 32u * (sgitg & 1u))
            + (ulong)(r1 + 16u * (sgitg >> 1u)) * rows;
        for (short i = 0; i < 8; ++i) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)rows * (i / 4),
                            rows, ulong2(0, 0), false);
        }
        return;
    }
    // Edge tiles: stage C through the re-cast shmem, then write it out.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* temp_str = ((threadgroup float*)shmem)
        + 32u * (sgitg & 1u) + (16u * (sgitg >> 1u)) * 64u;
    for (short i = 0; i < 8; ++i) {
        simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * 64 * (i / 4),
                        64, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tiitg; i < 32u * 64u; i += 128u) {
        uint m = i / 64u, n = i % 64u;
        if (m < nr1 && n < nr0) {
            y[(ulong)(r1 + m) * rows + r0 + n] = ((threadgroup float*)shmem)[m * 64u + n];
        }
    }
}
