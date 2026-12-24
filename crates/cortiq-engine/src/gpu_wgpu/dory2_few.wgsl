// W x for K = 1 .. 8 rows of x at once on 32-lane subgroups (`gpu_wgpu/dory2.rs`): a weight is read and taken apart
// once for all of them. Up to four matrices of one x share a dispatch ({M}); sixteen rows of a W a group. A line behind
// `//@k ` stands for one a row of x ({K}), behind `//@r ` for one of four rows of W a subgroup ({R}), behind `//@r ` of
// two, behind `//@rk ` and the like for one a pair, what stands between `//@each` and `//@end` for one a matrix.
// `GAIN` and `PUT(row, value)` are the caller's: x times a field of its own, and what becomes of the products.
// Neighbour lanes read neighbour words, of W and of x: a warp's load is a few lines then. No step of a loop is
// unrolled: the fewer registers a warp holds, the more of them wait for memory at once (RTX 3060: 27.7 ms a pass of
// four rows over q8_2f, 36.8 unrolled by two).
struct FewU { cols: u32, first: u32, pad0: u32, pad1: u32, ends: vec4<u32> };
@group(0) @binding(0) var<uniform> fu: FewU;
@group(0) @binding(1) var<storage, read> fx: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> fga: array<vec4<f32>>;

// a small whole number becomes a float in the bits of 2^23 + n: the card's conversions are slower than its sums
fn few_byte(w: u32) -> vec4<f32> {
    let v = w ^ 0x80808080u;
    return bitcast<vec4<f32>>(vec4<u32>(v & 0xFFu, (v >> 8u) & 0xFFu, (v >> 16u) & 0xFFu, v >> 24u) | vec4<u32>(0x4B000000u)) - 8388736.0;
}
fn few_nib(w: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(w & 0xFu, (w >> 4u) & 0xFu, (w >> 8u) & 0xFu, (w >> 12u) & 0xFu) | vec4<u32>(0x4B000000u)) - 8388616.0;
}

//@each
@group(0) @binding({M} * 10 + 4) var<storage, read> fw{M}: array<u32>;
@group(0) @binding({M} * 10 + 5) var<storage, read_write> fy{M}: array<f32>;
@group(0) @binding({M} * 10 + 6) var<storage, read> fcs{M}: array<vec4<f32>>;   // q8_2f: the column field
@group(0) @binding({M} * 10 + 7) var<storage, read> frs{M}: array<f32>;         // and the row scales

fn few8_{M}(group: u32, rows: u32, lid: u32, lane: u32) {
    let r0 = group * 16u + lid / 32u * {RN}u;
    let words = fu.cols / 4u;
    //@r let w{R} = (r0 + {R}u) * words;
    //@rk var a{R}{K} = 0.0;
    //@k let at{K} = (fu.first + {K}u) * words;
    for (var i = lane; i < words; i += 32u) {
        let c = fcs{M}[i]GAIN(i);
        //@k let x{K} = fx[at{K} + i] * c;
        //@r let f{R} = few_byte(fw{M}[w{R} + i]);
        //@rk a{R}{K} += dot(f{R}, x{K});
    }
    //@rk a{R}{K} = subgroupAdd(a{R}{K});
    if (lane == 0u) {
        //@rk { let v = a{R}{K} * frs{M}[r0 + {R}u]; fy{M}[(fu.first + {K}u) * rows + r0 + {R}u] PUT; }
    }
}

// The scale of a group of 32 columns: 2^(lo + code * step), five bits a code from bit `at` on.
fn few_scale{M}(at: u32, g: u32, p: vec2<f32>) -> f32 {
    let bit = at + g * 5u;
    let sh = bit & 31u;
    var v = fw{M}[bit >> 5u] >> sh;
    if (sh > 27u) { v |= fw{M}[(bit >> 5u) + 1u] << (32u - sh); }
    return exp2(p.x + f32(v & 31u) * p.y);
}
fn few4_{M}(group: u32, rows: u32, lid: u32, lane: u32) {
    let r0 = group * 16u + lid / 32u * {RN}u;
    let words = fu.cols / 8u;
    let codes = rows * words * 32u + rows * 32u;
    //@r let w{R} = (r0 + {R}u) * words;
    //@r let c{R} = codes + (r0 + {R}u) * ((words / 4u * 5u + 7u) / 8u) * 8u;
    //@r let q{R} = unpack2x16float(fw{M}[rows * words + r0 + {R}u]);
    //@rk var a{R}{K} = 0.0;
    //@k let at{K} = (fu.first + {K}u) * words * 2u;
    for (var i = lane; i < words; i += {UN}u * 32u) {
        //@ru let p{R}{U} = fw{M}[w{R} + i + {U}u * 32u];
        //@ku let x{K}{U} = fx[at{K} + 2u * (i + {U}u * 32u)]GAIN(2u * (i + {U}u * 32u));
        //@ku let z{K}{U} = fx[at{K} + 2u * (i + {U}u * 32u) + 1u]GAIN(2u * (i + {U}u * 32u) + 1u);
        //@ru let s{R}{U} = few_scale{M}(c{R}, i / 4u + {U}u * 8u, q{R});
        //@ru let l{R}{U} = few_nib(p{R}{U});
        //@ru let h{R}{U} = few_nib(p{R}{U} >> 16u);
        //@rku a{R}{K} += s{R}{U} * (dot(l{R}{U}, x{K}{U}) + dot(h{R}{U}, z{K}{U}));
    }
    //@rk a{R}{K} = subgroupAdd(a{R}{K});
    if (lane == 0u) {
        //@rk { let v = a{R}{K}; fy{M}[(fu.first + {K}u) * rows + r0 + {R}u] PUT; }
    }
}
//@end

@compute @workgroup_size({LN})
fn d2_few8(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(subgroup_invocation_id) lane: u32) {
    var from_ = 0u;
    //@m if (wid.x >= from_ && wid.x < fu.ends[{M}]) { few8_{M}(wid.x - from_, (fu.ends[{M}] - from_) * 16u, lid, lane); } from_ = fu.ends[{M}];
}
@compute @workgroup_size({LN})
fn d2_few4(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(subgroup_invocation_id) lane: u32) {
    var from_ = 0u;
    //@m if (wid.x >= from_ && wid.x < fu.ends[{M}]) { few4_{M}(wid.x - from_, (fu.ends[{M}] - from_) * 16u, lid, lane); } from_ = fu.ends[{M}];
}
