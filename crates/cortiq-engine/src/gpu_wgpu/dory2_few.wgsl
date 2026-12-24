// W x for K = 2 .. 8 rows of x at once on 32-lane subgroups (`gpu_wgpu/dory2.rs`): a weight is read and taken apart
// once for all of them. Sixteen rows of W a group. A line behind `//@k ` stands for one a row of x ({K}), behind
// `//@r ` for one of four rows of W a subgroup ({R}), behind `//@p ` of two, behind `//@rk ` and the like for one a
// pair. Neighbour lanes read neighbour words, of W and of x: a warp's load is a few lines then. No step of a loop is
// unrolled: the fewer registers a warp holds, the more of them wait for memory at once (RTX 3060: 27.7 ms a pass of
// four rows over q8_2f, 36.8 unrolled by two).
struct FewU { rows: u32, cols: u32, first: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> fw: array<u32>;
@group(0) @binding(1) var<storage, read> fx: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fy: array<f32>;
@group(0) @binding(3) var<uniform> fu: FewU;
@group(0) @binding(4) var<storage, read> fcs: array<vec4<f32>>;   // q8_2f: the column field
@group(0) @binding(5) var<storage, read> frs: array<f32>;         // and the row scales

// a small whole number becomes a float in the bits of 2^23 + n: the card's conversions are slower than its sums
fn few_byte(w: u32) -> vec4<f32> {
    let v = w ^ 0x80808080u;
    return bitcast<vec4<f32>>(vec4<u32>(v & 0xFFu, (v >> 8u) & 0xFFu, (v >> 16u) & 0xFFu, v >> 24u) | vec4<u32>(0x4B000000u)) - 8388736.0;
}
fn few_nib(w: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(w & 0xFu, (w >> 4u) & 0xFu, (w >> 8u) & 0xFu, (w >> 12u) & 0xFu) | vec4<u32>(0x4B000000u)) - 8388616.0;
}

@compute @workgroup_size(128)
fn d2_few8(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32,
           @builtin(subgroup_invocation_id) lane: u32) {
    let r0 = wid.x * 16u + lid / 32u * 4u;
    let words = fu.cols / 4u;
    //@r let w{R} = (r0 + {R}u) * words;
    //@rk var a{R}{K} = 0.0;
    //@k let at{K} = (fu.first + {K}u) * words;
    for (var i = lane; i < words; i += 32u) {
        let c = fcs[i];
        //@k let x{K} = fx[at{K} + i] * c;
        //@r let f{R} = few_byte(fw[w{R} + i]);
        //@rk a{R}{K} += dot(f{R}, x{K});
    }
    //@rk a{R}{K} = subgroupAdd(a{R}{K});
    if (lane == 0u) {
        //@rk fy[(fu.first + {K}u) * fu.rows + r0 + {R}u] = a{R}{K} * frs[r0 + {R}u];
    }
}

// The scale of a group of 32 columns: 2^(lo + code * step), five bits a code from bit `at` on.
fn few_scale(at: u32, g: u32, p: vec2<f32>) -> f32 {
    let bit = at + g * 5u;
    let sh = bit & 31u;
    var v = fw[bit >> 5u] >> sh;
    if (sh > 27u) { v |= fw[(bit >> 5u) + 1u] << (32u - sh); }
    return exp2(p.x + f32(v & 31u) * p.y);
}

@compute @workgroup_size(256)
fn d2_few4(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32,
           @builtin(subgroup_invocation_id) lane: u32) {
    let r0 = wid.x * 16u + lid / 32u * 2u;
    let words = fu.cols / 8u;
    let codes = fu.rows * words * 32u + fu.rows * 32u;
    //@p let w{R} = (r0 + {R}u) * words;
    //@p let c{R} = codes + (r0 + {R}u) * ((words / 4u * 5u + 7u) / 8u) * 8u;
    //@p let q{R} = unpack2x16float(fw[fu.rows * words + r0 + {R}u]);
    //@pk var a{R}{K} = 0.0;
    //@k let at{K} = (fu.first + {K}u) * words * 2u;
    for (var i = lane; i < words; i += 32u) {
        //@p let p{R} = fw[w{R} + i];
        //@p let s{R} = few_scale(c{R}, i / 4u, q{R});
        //@k let x{K} = fx[at{K} + 2u * i];
        //@k let z{K} = fx[at{K} + 2u * i + 1u];
        //@p let l{R} = few_nib(p{R});
        //@p let h{R} = few_nib(p{R} >> 16u);
        //@pk a{R}{K} += s{R} * (dot(l{R}, x{K}) + dot(h{R}, z{K}));
    }
    //@pk a{R}{K} = subgroupAdd(a{R}{K});
    if (lane == 0u) {
        //@pk fy[(fu.first + {K}u) * fu.rows + r0 + {R}u] = a{R}{K};
    }
}
