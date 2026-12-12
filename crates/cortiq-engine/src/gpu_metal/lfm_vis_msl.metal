// The LFM3-VL tower's one kernel of its own (`lfm_vis.rs`): the gated
// depthwise convolution over a frame's patch grid. The GEMMs, norms, RoPE,
// attention and activations around it are the encoders' (`egemma2`, `vit`,
// `lfm_set`).
#include <metal_stdlib>
using namespace metal;

struct LvConv {
    uint d;      // channels
    uint gh;     // the frame's grid
    uint gw;
    uint m;      // merge block side: rows come block by block
    uint k;      // kernel side (odd)
    uint pad0;
    uint pad1;
    uint pad2;
};

// y[r][c] = C[r][c] · Σ_t taps[t][c] · (B ⊙ X)[neighbour t][c] over rows
// [B | C | X] (3d), zero padding, frames back to back; taps [k·k][d].
// One thread per (four channels, row).
kernel void lv_conv(
    device const float* bcx  [[buffer(0)]],
    device const float* taps [[buffer(1)]],
    device float*       y    [[buffer(2)]],
    constant LvConv&    p    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x * 4u;
    const uint l = p.gh * p.gw, mm = p.m * p.m, bw = p.gw / p.m;
    const uint f0 = gid.y / l * l, r = gid.y % l;
    const uint blk = r / mm, sub = r % mm;
    const int py = (int)(blk / bw * p.m + sub / p.m);
    const int px = (int)(blk % bw * p.m + sub % p.m);
    const int half_k = (int)(p.k / 2u);
    float4 acc = float4(0.0f);
    for (uint ky = 0u; ky < p.k; ++ky) {
        const int sy = py + (int)ky - half_k;
        if (sy < 0 || sy >= (int)p.gh) continue;
        for (uint kx = 0u; kx < p.k; ++kx) {
            const int sx = px + (int)kx - half_k;
            if (sx < 0 || sx >= (int)p.gw) continue;
            const uint uy = (uint)sy, ux = (uint)sx;
            const uint src = f0 + (uy / p.m * bw + ux / p.m) * mm + (uy % p.m) * p.m + ux % p.m;
            device const float* row = bcx + (ulong)src * 3u * p.d + c;
            const float4 b = *(device const float4*)row;
            const float4 x = *(device const float4*)(row + 2u * p.d);
            acc += *(device const float4*)(taps + (ky * p.k + kx) * p.d + c) * (b * x);
        }
    }
    const float4 gate = *(device const float4*)(bcx + (ulong)gid.y * 3u * p.d + p.d + c);
    *(device float4*)(y + (ulong)gid.y * p.d + c) = gate * acc;
}
