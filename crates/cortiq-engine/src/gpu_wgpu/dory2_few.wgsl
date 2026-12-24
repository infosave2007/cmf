// W x for K = 2 .. 4 rows of x at once on 32-lane subgroups (`gpu_wgpu/dory2.rs`): a weight is read and taken apart
// once for all of them. Two rows of W a subgroup, eight subgroups a group. A line behind `//@k ` stands for one a row
// of x ({K}), behind `//@u ` for one a step of the loop's body ({U}), behind `//@uk ` for one a pair.
struct FewU { rows: u32, cols: u32, first: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> fw: array<u32>;
@group(0) @binding(1) var<storage, read> fx: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fy: array<f32>;
@group(0) @binding(3) var<uniform> fu: FewU;
@group(0) @binding(4) var<storage, read> fcs: array<vec4<f32>>;   // q8_2f: the column field
@group(0) @binding(5) var<storage, read> frs: array<f32>;         // and the row scales
@group(0) @binding(6) var<storage, read> fw4: array<vec4<u32>>;   // the weights again, a q4tp group a word

fn few_put(r: u32, a: vec4<f32>, b: vec4<f32>, sa: f32, sb: f32) {
    //@k fy[(fu.first + {K}u) * fu.rows + r] = a[{K}] * sa;
    //@k fy[(fu.first + {K}u) * fu.rows + r + 1u] = b[{K}] * sb;
}

@compute @workgroup_size(256)
fn d2_few8(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32,
           @builtin(subgroup_invocation_id) lane: u32) {
    let r0 = (wid.x * 8u + lid / 32u) * 2u;
    let words = fu.cols / 4u;
    let w0 = r0 * words;
    let w1 = w0 + words;
    //@k let at{K} = (fu.first + {K}u) * words;
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    var i = lane;
    loop {
        if (i + 96u >= words) { break; }
        //@u let p{U} = fw[w0 + i + {U}u * 32u];
        //@u let q{U} = fw[w1 + i + {U}u * 32u];
        //@u let c{U} = fcs[i + {U}u * 32u];
        //@uk let x{U}{K} = fx[at{K} + i + {U}u * 32u] * c{U};
        //@u let f{U} = vec4<f32>(unpack4xI8(p{U}));
        //@u let g{U} = vec4<f32>(unpack4xI8(q{U}));
        //@uk a[{K}] += dot(f{U}, x{U}{K});
        //@uk b[{K}] += dot(g{U}, x{U}{K});
        i += 128u;
    }
    loop {
        if (i >= words) { break; }
        let c = fcs[i];
        let f = vec4<f32>(unpack4xI8(fw[w0 + i]));
        let g = vec4<f32>(unpack4xI8(fw[w1 + i]));
        //@k let x{K} = fx[at{K} + i] * c;
        //@k a[{K}] += dot(f, x{K});
        //@k b[{K}] += dot(g, x{K});
        i += 32u;
    }
    a = subgroupAdd(a);
    b = subgroupAdd(b);
    if (lane == 0u) { few_put(r0, a, b, frs[r0], frs[r0 + 1u]); }
}

// the scale of group g of row r: 2^(lo + code * step), five bits a code
fn few_scale(r: u32, g: u32, p: vec2<f32>) -> f32 {
    let gpr = fu.cols / 32u;
    let bit = (fu.rows * gpr * 16u + fu.rows * 4u + r * ((gpr * 5u + 7u) / 8u)) * 8u + g * 5u;
    let sh = bit & 31u;
    var v = fw[bit >> 5u] >> sh;
    if (sh > 27u) { v |= fw[(bit >> 5u) + 1u] << (32u - sh); }
    return exp2(p.x + f32(v & 31u) * p.y);
}
fn few_nib(w: u32) -> vec4<f32> { return vec4<f32>(unpack4xU8(w & 0x0F0F0F0Fu)) - 8.0; }

@compute @workgroup_size(256)
fn d2_few4(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32,
           @builtin(subgroup_invocation_id) lane: u32) {
    let r0 = (wid.x * 8u + lid / 32u) * 2u;
    let gpr = fu.cols / 32u;
    let p0 = unpack2x16float(fw[fu.rows * gpr * 4u + r0]);
    let p1 = unpack2x16float(fw[fu.rows * gpr * 4u + r0 + 1u]);
    //@k let at{K} = (fu.first + {K}u) * gpr * 8u;
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    for (var g = lane; g < gpr; g += 32u) {
        let p = fw4[r0 * gpr + g];
        let q = fw4[(r0 + 1u) * gpr + g];
        let s = few_scale(r0, g, p0);
        let t = few_scale(r0 + 1u, g, p1);
        var d = vec4<f32>(0.0);
        var e = vec4<f32>(0.0);
        //@u let lp{U} = few_nib(p[{U}]);
        //@u let hp{U} = few_nib(p[{U}] >> 4u);
        //@u let lq{U} = few_nib(q[{U}]);
        //@u let hq{U} = few_nib(q[{U}] >> 4u);
        //@uk let x{U}{K} = fx[at{K} + g * 8u + {U}u * 2u];
        //@uk let z{U}{K} = fx[at{K} + g * 8u + {U}u * 2u + 1u];
        //@uk let l{U}{K} = vec4<f32>(x{U}{K}.xz, z{U}{K}.xz);
        //@uk let h{U}{K} = vec4<f32>(x{U}{K}.yw, z{U}{K}.yw);
        //@uk d[{K}] += dot(lp{U}, l{U}{K}) + dot(hp{U}, h{U}{K});
        //@uk e[{K}] += dot(lq{U}, l{U}{K}) + dot(hq{U}, h{U}{K});
        a += s * d;
        b += t * e;
    }
    a = subgroupAdd(a);
    b = subgroupAdd(b);
    if (lane == 0u) { few_put(r0, a, b, 1.0, 1.0); }
}
