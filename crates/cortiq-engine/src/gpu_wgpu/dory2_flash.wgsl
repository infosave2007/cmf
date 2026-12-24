// The attention of a prompt's rows on the matrix units (`gpu_wgpu/dory2.rs`, behind the constants of `dory2.wgsl`):
// `zimage::flash_src`'s way through the keys, sixteen at a time under a running softmax, for rows that see the keys up
// to their own. A group has 32 rows of the REP = 3 queries of a KV head: six subgroups of 16 rows of a query, one
// reading of the keys and values for them all. Heads are 128 wide. A line behind `//@j ` stands for one a 16 columns
// ({J}; {J16} its first column), behind `//@e ` for one a key of a lane ({E}), behind `//@t ` for one a word a lane
// reads ahead ({T}). Every workgroup array is a multiple of 16 bytes, or the matrix loads behind it are off.
@group(0) @binding(0) var<uniform> pt: Pt;
@group(0) @binding(1) var<storage, read> qh: array<f16>;
@group(0) @binding(2) var<storage, read> kq: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> vq: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> ob: array<f32>;
var<workgroup> sk: array<f16, 2176>;
var<workgroup> sv: array<f16, 2176>;
var<workgroup> ss: array<f32, 1536>;
var<workgroup> sp: array<f16, 2304>;
var<workgroup> smx: array<f32, 192>;
var<workgroup> sfl: array<u32, 4>;

// Half a word of K (`kat` of `dory2.wgsl`): word e of key i of the KV head. Neighbour lanes read neighbour keys of a word.
var<private> khead: u32;
fn kat(i: u32, e: u32) -> u32 { return (((i / 32u) * NK + khead) * 512u + e * 32u + i % 32u) * 2u; }

@compute @workgroup_size(192)
fn d2_flash(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32, @builtin(subgroup_id) sg: u32) {
    let kh = wid.y;
    khead = kh;
    let lane = tid - sg * 32u;
    let r = lane & 15u;
    let hf = lane >> 4u;
    let t0 = wid.x * 32u;
    let rb = t0 + sg / 3u * 16u;
    let row = rb + r;
    let live = row < pt.count;
    let qpos = pt.pos + row;
    let scl = SCALE * 1.4426950408889634;
    let hrow = kh * 3u + sg % 3u;
    let qat = ((pt.first + rb) * NH + hrow) * 128u;
    //@j let qa{J} = coopLoadT<coop_mat16x16<f16, A>>(&qh[qat + {J16}u], NH * 128u);
    //@j var o{J}: coop_mat16x16<f32, C>;
    // never written: the zero every block's scores start from
    var zc: coop_mat16x16<f32, C>;
    var mu = -1.0e30;
    var ls = 0.0;
    if (tid < 4u) { sfl[tid] = 0u; }
    let kend = pt.pos + min(t0 + 32u, pt.count);
    let nkb = (kend + 15u) / 16u;
    //@t var rk{T} = vec4<f16>(0.0h); var rv{T} = vec4<f16>(0.0h);
    //@t { let i = tid + {T}u * 192u; if (i < 512u) { if (i / 32u < kend) { rv{T} = vq[(i / 32u * NK + kh) * 32u + i % 32u]; } if (i / 2u % 16u < kend) { rk{T} = kq[kat(i / 2u % 16u, i / 32u) + i % 2u]; } } }
    for (var kb = 0u; kb < nkb; kb += 1u) {
        //@t { let i = tid + {T}u * 192u; if (i < 512u) { let c = i / 2u % 16u * 136u + i / 32u * 8u + i % 2u * 4u; sk[c] = rk{T}.x; sk[c + 1u] = rk{T}.y; sk[c + 2u] = rk{T}.z; sk[c + 3u] = rk{T}.w; let d = (i / 32u) * 136u + (i % 32u) * 4u; sv[d] = rv{T}.x; sv[d + 1u] = rv{T}.y; sv[d + 2u] = rv{T}.z; sv[d + 3u] = rv{T}.w; } }
        workgroupBarrier();
        if (kb + 1u < nkb) {
            //@t { let i = tid + {T}u * 192u; let key = (kb + 1u) * 16u; var k = vec4<f16>(0.0h); var v = vec4<f16>(0.0h); if (i < 512u) { if (key + i / 32u < kend) { v = vq[((key + i / 32u) * NK + kh) * 32u + i % 32u]; } if (key + i / 2u % 16u < kend) { k = kq[kat(key + i / 2u % 16u, i / 32u) + i % 2u]; } } rk{T} = k; rv{T} = v; }
        }
        var s0 = zc;
        //@j { let kf = coopLoad<coop_mat16x16<f16, B>>(&sk[{J16}u], 136u); s0 = coopMultiplyAdd(qa{J}, kf, s0); }
        coopStoreT(s0, &ss[sg * 256u], 16u);
        workgroupBarrier();
        // this lane's eight keys of its row
        let sb = sg * 256u + r * 16u + hf * 8u;
        let key0 = kb * 16u + hf * 8u;
        var pm = -1.0e30;
        //@e var s_{E} = -1.0e30; if (key0 + {E}u <= qpos && live) { s_{E} = ss[sb + {E}u] * scl; } pm = max(pm, s_{E});
        smx[tid] = pm;
        // weights stay below 2^8 of the largest so far, so f16 holds them; past that the group's sums move over together
        if (pm > mu + 8.0 && live) { sfl[kb & 1u] = 1u; }
        let need = workgroupUniformLoad(&sfl[kb & 1u]);
        if (tid == 0u) { sfl[(kb + 1u) & 1u] = 0u; }
        let rmax = max(pm, smx[tid ^ 16u]);
        if (need != 0u) {
            let mn = max(mu, rmax);
            let alpha = exp2(mu - mn);
            ls = ls * alpha;
            mu = mn;
            if (kb > 0u) {
                //@j { coopStoreT(o{J}, &ss[sg * 256u], 16u); workgroupBarrier(); for (var e = 0u; e < 8u; e += 1u) { ss[sb + e] = ss[sb + e] * alpha; } workgroupBarrier(); o{J} = coopLoadT<coop_mat16x16<f32, C>>(&ss[sg * 256u], 16u); workgroupBarrier(); }
            }
        }
        let pb = sg * 384u + r * 24u + hf * 8u;
        //@e { let p = select(0.0, exp2(s_{E} - mu), s_{E} > -1.0e29); ls += p; sp[pb + {E}u] = f16(p); }
        workgroupBarrier();
        let pa = coopLoadT<coop_mat16x16<f16, A>>(&sp[sg * 384u], 24u);
        //@j { let vf = coopLoadT<coop_mat16x16<f16, B>>(&sv[{J16}u], 136u); o{J} = coopMultiplyAdd(pa, vf, o{J}); }
        workgroupBarrier();
    }
    smx[tid] = ls;
    workgroupBarrier();
    let inv = 1.0 / max(ls + smx[tid ^ 16u], 1.0e-30);
    let at = ((pt.first + row) * NH + hrow) * 128u + hf * 8u;
    let sb = sg * 256u + r * 16u + hf * 8u;
    //@j coopStoreT(o{J}, &ss[sg * 256u], 16u); workgroupBarrier(); if (live) { for (var e = 0u; e < 8u; e += 1u) { ob[at + {J16}u + e] = ss[sb + e] * inv; } } workgroupBarrier();
}
