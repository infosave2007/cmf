//! Muse Glimmer's vision tower on wgpu (`gpu::muse_vit`), the twin of `gpu_cuda/muse_vit.rs`: f16 matrices as the sidecar
//! stores them, an f32 residual, the attention without a stored score matrix.
//!
//! The products are the Z-Image chain's tensor-core GEMM ([`zi::mm_src`]) with two edits of its text: the accumulators of
//! a product that lands in the residual start from it, and the MLP's GELU adds the layer's bias first. The attention is
//! `qi21::flash_src`'s schedule for heads of any sixteens and a table of query blocks, so a layer's windows are one
//! dispatch. Cards without NVIDIA's 16×16 matrix units take plain f32 arithmetic over the same buffers: the bake's tile
//! GEMM with its reads and stores changed, and `lfm_vis`'s attention in [`PLAIN_FLASH`].
//!
//! The matrices of a block are 74 MB, the tower 3.7 GB: kept beside the model where it fits, else two slots in turn.

use super::zimage as zi;
use super::*;
use crate::gpu::{MuseVitArgs, MuseVitLayer};
use std::sync::Mutex;

/// Rows the MLP takes at once: its f16 hidden state is 37 MB then, not 290.
const TILE: usize = 2048;
/// Query blocks of the plain attention in one submission: a multiple of 16, as a binding's offset is of 256 bytes.
const PART: usize = 64;
/// Rows and columns of a product's tile: every plane's height divides by it.
const BN: usize = 128;

const ROW_SRC: &str = r#"
// LayerNorm of x + add, to f16. `add`: the biases of every matrix that wrote into the residual so far, summed once when
// the tower is read. A group a row.
struct LnP { d4: u32, add: u32, w: u32, b: u32, eps: f32, n: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read>       ln_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       ln_s: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ln_y: array<vec2<u32>>;
@group(0) @binding(3) var<uniform>             ln_p: LnP;
var<workgroup> ln_red: array<f32, 128>;
fn ln_sum(v: f32, t: u32) -> f32 {
    ln_red[t] = v;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s / 2u) {
        if (t < s) { ln_red[t] = ln_red[t] + ln_red[t + s]; }
        workgroupBarrier();
    }
    let r = ln_red[0];
    workgroupBarrier();
    return r;
}
@compute @workgroup_size(128)
fn mv_ln(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let d4 = ln_p.d4;
    let base = wid.x * d4;
    let dn = f32(d4 * 4u);
    var s = 0.0;
    for (var i = t; i < d4; i = i + 128u) { s = s + dot(ln_x[base + i] + ln_s[ln_p.add + i], vec4<f32>(1.0)); }
    let mean = ln_sum(s, t) / dn;
    var q = 0.0;
    for (var i = t; i < d4; i = i + 128u) { let v = ln_x[base + i] + ln_s[ln_p.add + i] - mean; q = q + dot(v, v); }
    let inv = inverseSqrt(ln_sum(q, t) / dn + ln_p.eps);
    for (var i = t; i < d4; i = i + 128u) {
        let v = (ln_x[base + i] + ln_s[ln_p.add + i] - mean) * inv * ln_s[ln_p.w + i] + ln_s[ln_p.b + i];
        ln_y[base + i] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
    }
}

// The panel [row][q | k | v], in place: + bias, q and k rotated by split halves. A thread takes four pairs of a head.
struct RoP { n: u32, inner4: u32, half4: u32, bias: u32 };
@group(0) @binding(0) var<storage, read_write> ro_x:  array<vec2<u32>>;
@group(0) @binding(1) var<storage, read>       ro_s:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       ro_cs: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       ro_sn: array<vec4<f32>>;
@group(0) @binding(4) var<uniform>             ro_p:  RoP;
fn ro_h4(v: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }
fn ro_p4(v: vec4<f32>) -> vec2<u32> { return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw)); }
@compute @workgroup_size(64)
fn mv_rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h4 = ro_p.half4;
    if (gid.x >= ro_p.inner4 / 2u || gid.y >= ro_p.n) { return; }
    let l = gid.x / h4 * 2u * h4 + gid.x % h4;
    let cs = ro_cs[gid.y * h4 + gid.x % h4];
    let sn = ro_sn[gid.y * h4 + gid.x % h4];
    let row = gid.y * 3u * ro_p.inner4;
    for (var p = 0u; p < 3u; p = p + 1u) {
        let c = p * ro_p.inner4 + l;
        let a = ro_h4(ro_x[row + c]) + ro_s[ro_p.bias + c];
        let b = ro_h4(ro_x[row + c + h4]) + ro_s[ro_p.bias + c + h4];
        if (p < 2u) {
            ro_x[row + c] = ro_p4(a * cs - b * sn);
            ro_x[row + c + h4] = ro_p4(b * cs + a * sn);
        } else {
            ro_x[row + c] = ro_p4(a);
            ro_x[row + c + h4] = ro_p4(b);
        }
    }
}

// The 2×2 merge by channel: out[token][channel·4 + k] = x[cells[token·4 + k]][channel].
struct MeP { d: u32, n: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read>       me_x: array<u32>;
@group(0) @binding(1) var<storage, read>       me_c: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> me_y: array<vec2<u32>>;
@group(0) @binding(3) var<uniform>             me_p: MeP;
@compute @workgroup_size(64)
fn mv_merge(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= me_p.d || gid.y >= me_p.n) { return; }
    let at = me_c[gid.y] * (me_p.d / 2u) + vec4<u32>(gid.x / 2u);
    let sh = vec4<u32>((gid.x & 1u) * 16u);
    let v = (vec4<u32>(me_x[at.x], me_x[at.y], me_x[at.z], me_x[at.w]) >> sh) & vec4<u32>(0xffffu);
    me_y[gid.y * me_p.d + gid.x] = vec2<u32>(v.x | (v.y << 16u), v.z | (v.w << 16u));
}
"#;

/// [`zi::mm_src`] of an f32 product that is added to the output: each accumulator starts as its tile of it.
fn add_src(g: zi::MmCfg) -> Option<String> {
    let src = zi::mm_src(g);
    let (tm, tn) = (g.bm / g.wm, g.bn / g.wn);
    let mut out = String::with_capacity(src.len() + 4096);
    let mut edits = 0;
    for l in src.lines() {
        let frag = l.trim().strip_prefix("var c").and_then(|r| r.strip_suffix(": coop_mat16x16<f32, C>;")).and_then(|r| r.split_once('_'));
        if let Some((i, j)) = frag.and_then(|(i, j)| Some((i.parse::<u32>().ok()?, j.parse::<u32>().ok()?))) {
            if edits == 0 {
                out += "  let ld0 = p.ldo;\n";
            }
            let at = format!("(m0 + wy * {tm}u + {}u) * ld0 + p.ocol + n0 + wx * {tn}u + {}u", i * 16, j * 16);
            out += &format!("  let oa{i}_{j} = {at};\n  var c{i}_{j} = coopLoadT<coop_mat16x16<f32, C>>(&outp[oa{i}_{j}], ld0);\n");
            edits += 1;
        } else {
            out += l;
            out.push('\n');
        }
    }
    (edits == tm / 16 * (tn / 16)).then_some(out)
}

/// [`zi::mm_src`] under its GELU, with a bias of one value a column added first (binding 4).
fn gelu_src(g: zi::MmCfg) -> Option<String> {
    let src = zi::mm_src(g);
    let tn = g.bn / g.wn;
    let (plain, decl) = ("let v = sc[eb + e];", "@group(0) @binding(3) var<uniform> p: MmP;");
    let mut out = String::with_capacity(src.len() + 4096);
    let (mut j, mut edits, mut decls) = (0u32, 0, 0);
    for l in src.lines() {
        if let Some(r) = l.trim().strip_prefix("coopStoreT(c") {
            j = r.split([',', '_']).nth(1)?.parse().ok()?;
        }
        if l.contains(plain) {
            out += &l.replace(plain, &format!("let v = sc[eb + e] + gb[ocol + {}u + ec + e];", j * 16));
            edits += 1;
        } else {
            out += l;
        }
        if l.contains(decl) {
            out += "\n@group(0) @binding(4) var<storage, read> gb: array<f32>;";
            decls += 1;
        }
        out.push('\n');
    }
    (decls == 1 && edits == g.bm / g.wm / 16 * (tn / 16)).then_some(out)
}

/// The bake's plain GEMM (`F32T_NT_SRC`) over f16 operands, with `store4` writing what the product is for.
fn plain_src(to: &Out) -> Option<String> {
    let (from, upto) = (F32T_NT_SRC.find("fn store4(")?, F32T_NT_SRC.find("@compute")?);
    let mut s = format!("{}@@STORE@@\n{}", &F32T_NT_SRC[..from], &F32T_NT_SRC[upto..]);
    for b in ["wmm", "xmm"] {
        let decl = format!("var<storage, read> {b}: array<vec4<f32>>;");
        let reads = s.matches(&format!("= {b}[")).count();
        if s.matches(&decl).count() != 1 || reads != 4 || s.matches(&format!("{b}[")).count() != reads {
            return None;
        }
        s = s.replace(&decl, &format!("var<storage, read> {b}: array<vec2<u32>>;"));
        s = s
            .lines()
            .map(|l| if l.contains(&format!("= {b}[")) { l.replace(&format!("= {b}["), &format!("= mv_h4({b}[")).replace("]; }", "]); }") } else { l.to_string() })
            .collect::<Vec<_>>()
            .join("\n");
    }
    let half = "fn mv_h4(v: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }\n";
    let gelu = "fn mv_gelu(v: vec4<f32>) -> vec4<f32> {
    let z = abs(v) * 0.70710678;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let e = 1.0 - (((((1.0614054 * t - 1.4531521) * t) + 1.4214138) * t - 0.28449672) * t + 0.2548296) * t * exp(-z * z);
    return 0.5 * v * (1.0 + select(e, -e, v < vec4<f32>(0.0)));
}\n";
    let pack = |v: &str| format!("let r = {v}; ymm[(m * pmm.rows + n) / 4u] = vec2<u32>(pack2x16float(r.xy), pack2x16float(r.zw));");
    let four = |op: &str| (0..4).map(|i| format!("ymm[m * pmm.rows + n + {i}u] {op} v[{i}]; ")).collect::<String>();
    let (body, wide) = match to {
        Out::Half => (pack("v"), false),
        Out::Gelu => (pack("mv_gelu(v)"), false),
        Out::BiasGelu => (pack("mv_gelu(v + gb[n / 4u])"), false),
        Out::Add => (four("+="), true),
        Out::Full => (four("="), true),
    };
    let y = "var<storage, read_write> ymm: array<f32>;";
    if s.matches(y).count() != 1 {
        return None;
    }
    if !wide {
        s = s.replace(y, "var<storage, read_write> ymm: array<vec2<u32>>;");
    }
    let bias = if matches!(to, Out::BiasGelu) { "@group(0) @binding(4) var<storage, read> gb: array<vec4<f32>>;\n" } else { "" };
    // every plane's height divides by four: a tile's column group is in the matrix whole or not at all
    let store = format!("{bias}{half}{gelu}fn store4(zoff: u32, m: u32, n: u32, v: vec4<f32>) {{\n    if (m >= pmm.nb || n >= pmm.rows) {{ return; }}\n    {body}\n}}");
    Some(s.replace("@@STORE@@", &store))
}

/// Attention over the panel in plain arithmetic, `lfm_vis`'s schedule for heads of any even number of sixteens and a
/// table of query blocks: 32 queries of one head a workgroup, 4·NP keys a block read once for them all. Thread (row, part)
/// scores its row against keys 4·part … +3 and carries dims 16·part … +15 of the row's output.
const PLAIN_FLASH: &str = r#"
struct FP { ld: u32, inner: u32, scl: f32, pad: u32 };
@group(0) @binding(0) var<storage, read>       fa_x: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> fa_o: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read>       fa_t: array<vec4<u32>>;
@group(0) @binding(4) var<uniform>             fa_p: FP;
const V4: u32 = NPu * 4u;
const BK: u32 = NPu * 4u;
var<workgroup> fa_qt: array<vec4<f32>, 32u * V4>;
var<workgroup> fa_kt: array<vec4<f32>, BK * V4>;
var<workgroup> fa_pt: array<vec4<f32>, 32u * NPu>;
var<workgroup> fa_mx: array<f32, 32u * NPu>;
const FA_NEG: f32 = -3.0e38;
fn fa_h4(i: u32) -> vec4<f32> { let v = fa_x[i]; return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }
@compute @workgroup_size(NTu)
fn mv_attn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let span = fa_t[wid.x];
    let ke = span.z;
    let ld4 = fa_p.ld / 4u;
    let head = wid.y * V4;
    let kcol = fa_p.inner / 4u + head;
    let vcol = kcol + fa_p.inner / 4u;
    let row = t / NPu;
    let part = t % NPu;
    let qi = span.x + row;
    let live = qi < ke;
    let rb = row * NPu;
    let d0 = part * 4u;
    for (var e = 0u; e < 4u; e = e + 1u) {
        var x = vec4<f32>(0.0);
        if (live) { x = fa_h4(qi * ld4 + head + d0 + e) * fa_p.scl; }
        fa_qt[row * V4 + d0 + e] = x;
    }
    var m = FA_NEG;
    var sum = 0.0;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var j0 = span.y; j0 < ke; j0 = j0 + BK) {
        for (var i = t; i < BK * V4; i = i + NTu) {
            let kr = j0 + i / V4;
            var k = vec4<f32>(0.0);
            if (kr < ke) { k = fa_h4(kr * ld4 + kcol + i % V4); }
            fa_kt[i] = k;
        }
        workgroupBarrier();
        var s = vec4<f32>(0.0);
        let b = part * 4u * V4;
        for (var d = 0u; d < V4; d = d + 1u) {
            let x = fa_qt[row * V4 + d];
            s = s + vec4<f32>(dot(x, fa_kt[b + d]), dot(x, fa_kt[b + V4 + d]), dot(x, fa_kt[b + 2u * V4 + d]), dot(x, fa_kt[b + 3u * V4 + d]));
        }
        let past = vec4<u32>(j0 + d0) + vec4<u32>(0u, 1u, 2u, 3u) >= vec4<u32>(ke);
        s = select(s, vec4<f32>(FA_NEG), past);
        fa_mx[t] = max(max(s.x, s.y), max(s.z, s.w));
        workgroupBarrier();
        var mn = m;
        for (var c = 0u; c < NPu; c = c + 1u) { mn = max(mn, fa_mx[rb + c]); }
        fa_pt[t] = select(exp2(s - vec4<f32>(mn)), vec4<f32>(0.0), past);
        for (var i = t; i < BK * V4; i = i + NTu) {
            let kr = j0 + i / V4;
            var v = vec4<f32>(0.0);
            if (kr < ke) { v = fa_h4(kr * ld4 + vcol + i % V4); }
            fa_kt[i] = v;
        }
        workgroupBarrier();
        var corr = 0.0;
        if (m > -1.0e38) { corr = exp2(m - mn); }
        sum = sum * corr;
        a0 = a0 * corr;
        a1 = a1 * corr;
        a2 = a2 * corr;
        a3 = a3 * corr;
        for (var c = 0u; c < NPu; c = c + 1u) {
            let w = fa_pt[rb + c];
            let o = c * 4u * V4 + d0;
            sum = sum + w.x + w.y + w.z + w.w;
            a0 = a0 + w.x * fa_kt[o] + w.y * fa_kt[o + V4] + w.z * fa_kt[o + 2u * V4] + w.w * fa_kt[o + 3u * V4];
            a1 = a1 + w.x * fa_kt[o + 1u] + w.y * fa_kt[o + V4 + 1u] + w.z * fa_kt[o + 2u * V4 + 1u] + w.w * fa_kt[o + 3u * V4 + 1u];
            a2 = a2 + w.x * fa_kt[o + 2u] + w.y * fa_kt[o + V4 + 2u] + w.z * fa_kt[o + 2u * V4 + 2u] + w.w * fa_kt[o + 3u * V4 + 2u];
            a3 = a3 + w.x * fa_kt[o + 3u] + w.y * fa_kt[o + V4 + 3u] + w.z * fa_kt[o + 2u * V4 + 3u] + w.w * fa_kt[o + 3u * V4 + 3u];
        }
        m = mn;
        workgroupBarrier();
    }
    if (live) {
        let inv = 1.0 / sum;
        let o = (qi * fa_p.inner) / 4u + head + d0;
        a0 = a0 * inv;
        a1 = a1 * inv;
        a2 = a2 * inv;
        a3 = a3 * inv;
        fa_o[o] = vec2<u32>(pack2x16float(a0.xy), pack2x16float(a0.zw));
        fa_o[o + 1u] = vec2<u32>(pack2x16float(a1.xy), pack2x16float(a1.zw));
        fa_o[o + 2u] = vec2<u32>(pack2x16float(a2.xy), pack2x16float(a2.zw));
        fa_o[o + 3u] = vec2<u32>(pack2x16float(a3.xy), pack2x16float(a3.zw));
    }
}
"#;

/// The attention's tile: subgroups of 16 query rows, keys a block. The fastest of 4 and 8 by 16 and 32 on an L4.
const FLASH_TILE: (u32, u32) = (4, 16);

/// Workgroup bytes of [`flash_src`].
fn flash_shared(hd: u32, nw: u32, bc: u32) -> u32 {
    2 * bc * (hd + 8) * 2 + nw * 16 * bc * 4 + nw * 16 * (bc + 8) * 2 + nw * 32 * 4 + 16
}

/// Attention over the panel `[row][q | k | v]` (f16, heads `hd` wide) without a stored score matrix, on the matrix units:
/// `qi21::flash_src`'s schedule (the online softmax in f32, one lazy rescale a workgroup). Differences: the head's width,
/// and a table of query blocks (first query, first key, end of both), a workgroup an entry and head.
/// Bindings: 0 the panel as f16, 1 the same as `vec4<f16>`, 2 output, 3 the table, 4 `FP`.
fn flash_src(hd: u32, nw: u32, bc: u32) -> Option<String> {
    use std::fmt::Write;
    if hd == 0 || hd % 16 != 0 || nw == 0 || nw * 32 > 1024 || bc == 0 || bc % 16 != 0 || (hd / 16) % (bc / 16) != 0 {
        return None;
    }
    let nt = nw * 32;
    let (ldk, ldp, nkf, half, v4) = (hd + 8, bc + 8, bc / 16, bc / 2, hd / 4);
    let (nd, tile) = (hd / 16, bc * v4);
    let per = tile.div_ceil(nt);
    let rounds = nd / nkf;
    let thr = zi::flash_thr();
    let mut s = String::new();
    let w = &mut s;
    let _ = writeln!(w, "enable f16;\nenable wgpu_cooperative_matrix;\ndiagnostic(off, derivative_uniformity);");
    let _ = writeln!(w, "struct FP {{ ld: u32, inner: u32, scl: f32, pad: u32 }};");
    let _ = writeln!(w, "@group(0) @binding(0) var<storage, read> qh: array<f16>;");
    let _ = writeln!(w, "@group(0) @binding(1) var<storage, read> qv: array<vec4<f16>>;");
    let _ = writeln!(w, "@group(0) @binding(2) var<storage, read_write> oh: array<vec4<u32>>;");
    let _ = writeln!(w, "@group(0) @binding(3) var<storage, read> tb: array<vec4<u32>>;");
    let _ = writeln!(w, "@group(0) @binding(4) var<uniform> p: FP;");
    // Every workgroup array is a multiple of 16 bytes: cooperative loads ignore the low address bits.
    let _ = writeln!(w, "var<workgroup> sk: array<f16, {}>;", bc * ldk);
    let _ = writeln!(w, "var<workgroup> sv: array<f16, {}>;", bc * ldk);
    let _ = writeln!(w, "var<workgroup> ss: array<f32, {}>;", nw * 16 * bc);
    let _ = writeln!(w, "var<workgroup> sp: array<f16, {}>;", nw * 16 * ldp);
    let _ = writeln!(w, "var<workgroup> smx: array<f32, {nt}>;");
    let _ = writeln!(w, "var<workgroup> sfl: array<u32, 4>;");
    let _ = writeln!(
        w,
        "@compute @workgroup_size({nt})\nfn mv_flash(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32, @builtin(subgroup_id) sg: u32) {{"
    );
    let _ = writeln!(w, "  let h = wid.y; let span = tb[wid.x]; let ka = span.y; let ke = span.z;");
    let _ = writeln!(w, "  let q0 = span.x + sg * 16u;");
    let _ = writeln!(w, "  let lane = tid - sg * 32u; let r = lane & 15u; let hf = lane >> 4u;");
    let _ = writeln!(w, "  let ld4 = p.ld / 4u; let kq4 = (p.inner + h * {hd}u) / 4u; let vq4 = kq4 + p.inner / 4u;");
    let _ = writeln!(w, "  let ldq = p.ld;");
    for d in 0..nd {
        let _ = writeln!(w, "  let qa{d} = coopLoadT<coop_mat16x16<f16, A>>(&qh[q0 * ldq + h * {hd}u + {}u], ldq);", d * 16);
    }
    for j in 0..nd {
        let _ = writeln!(w, "  var o{j}: coop_mat16x16<f32, C>;");
    }
    // Never assigned: the zero every block's scores start from.
    let _ = writeln!(w, "  var zc: coop_mat16x16<f32, C>;");
    let _ = writeln!(w, "  var mu = -1.0e30; var ls = 0.0;");
    let _ = writeln!(w, "  let qi = q0 + r; let live = qi < ke;");
    let _ = writeln!(w, "  if (tid == 0u) {{ sfl[0] = 0u; sfl[1] = 0u; sfl[2] = (ke - ka + {}u) / {bc}u; }}", bc - 1);
    let _ = writeln!(w, "  let nkb = workgroupUniformLoad(&sfl[2]);");
    // A key block a round ahead in registers. Rows past the span belong to the next window or the padding: masked below.
    let load = |w: &mut String, kb: &str, ind: &str| {
        for t in 0..per {
            let _ = writeln!(
                w,
                "{ind}{{ let idx = tid + {}u; if (idx < {tile}u) {{ let b = (ka + {kb} * {bc}u + idx / {v4}u) * ld4 + idx % {v4}u; rk{t} = qv[b + kq4]; rv{t} = qv[b + vq4]; }} }}",
                t * nt
            );
        }
    };
    for t in 0..per {
        let _ = writeln!(w, "  var rk{t}: vec4<f16>; var rv{t}: vec4<f16>;");
    }
    load(w, "0u", "  ");
    let _ = writeln!(w, "  for (var kb = 0u; kb < nkb; kb = kb + 1u) {{");
    for t in 0..per {
        let _ = writeln!(
            w,
            "    {{ let idx = tid + {}u; if (idx < {tile}u) {{ let d = (idx / {v4}u) * {ldk}u + (idx % {v4}u) * 4u; sk[d] = rk{t}.x; sk[d + 1u] = rk{t}.y; sk[d + 2u] = rk{t}.z; sk[d + 3u] = rk{t}.w; sv[d] = rv{t}.x; sv[d + 1u] = rv{t}.y; sv[d + 2u] = rv{t}.z; sv[d + 3u] = rv{t}.w; }} }}",
            t * nt
        );
    }
    let _ = writeln!(w, "    workgroupBarrier();\n    if (kb + 1u < nkb) {{");
    load(w, "(kb + 1u)", "      ");
    let _ = writeln!(w, "    }}");
    for j in 0..nkf {
        let _ = writeln!(w, "    let kf{j}_0 = coopLoad<coop_mat16x16<f16, B>>(&sk[{}u], {ldk}u);", j * 16 * ldk);
        let _ = writeln!(w, "    var s{j} = coopMultiplyAdd(qa0, kf{j}_0, zc);");
        for d in 1..nd {
            let _ = writeln!(w, "    let kf{j}_{d} = coopLoad<coop_mat16x16<f16, B>>(&sk[{}u], {ldk}u);", j * 16 * ldk + d * 16);
            let _ = writeln!(w, "    s{j} = coopMultiplyAdd(qa{d}, kf{j}_{d}, s{j});");
        }
        let _ = writeln!(w, "    coopStoreT(s{j}, &ss[sg * {}u + {}u], {bc}u);", 16 * bc, j * 16);
    }
    let _ = writeln!(w, "    workgroupBarrier();");
    let _ = writeln!(w, "    let sbase = sg * {}u + r * {bc}u + hf * {half}u;", 16 * bc);
    let _ = writeln!(w, "    let kbase = ka + kb * {bc}u + hf * {half}u;");
    for e in 0..half {
        let _ = writeln!(w, "    let x{e} = select(-1.0e30, ss[sbase + {e}u] * p.scl, kbase + {e}u < ke);");
    }
    let _ = writeln!(w, "    var pm = x0;");
    for e in 1..half {
        let _ = writeln!(w, "    pm = max(pm, x{e});");
    }
    let _ = writeln!(w, "    smx[tid] = pm;");
    let _ = writeln!(w, "    if (pm > mu + {thr} && live) {{ sfl[kb & 1u] = 1u; }}");
    let _ = writeln!(w, "    let need = workgroupUniformLoad(&sfl[kb & 1u]);");
    let _ = writeln!(w, "    if (tid == 0u) {{ sfl[(kb + 1u) & 1u] = 0u; }}");
    let _ = writeln!(w, "    let rmax = max(pm, smx[tid ^ 16u]);");
    let _ = writeln!(w, "    if (need != 0u) {{");
    let _ = writeln!(w, "      let mn = max(mu, rmax); let alpha = exp2(mu - mn);");
    let _ = writeln!(w, "      ls = ls * alpha; mu = mn;");
    let _ = writeln!(w, "      if (kb > 0u) {{");
    for rd in 0..rounds {
        for q in 0..nkf {
            let _ = writeln!(w, "        coopStoreT(o{}, &ss[sg * {}u + {}u], {bc}u);", rd * nkf + q, 16 * bc, q * 16);
        }
        let _ = writeln!(w, "        workgroupBarrier();");
        for e in 0..half {
            let _ = writeln!(w, "        ss[sbase + {e}u] = ss[sbase + {e}u] * alpha;");
        }
        let _ = writeln!(w, "        workgroupBarrier();");
        for q in 0..nkf {
            let _ = writeln!(w, "        o{} = coopLoadT<coop_mat16x16<f32, C>>(&ss[sg * {}u + {}u], {bc}u);", rd * nkf + q, 16 * bc, q * 16);
        }
        let _ = writeln!(w, "        workgroupBarrier();");
    }
    let _ = writeln!(w, "      }}\n    }}");
    let _ = writeln!(w, "    let pbase = sg * {}u + r * {ldp}u + hf * {half}u;", 16 * ldp);
    for e in 0..half {
        let _ = writeln!(w, "    let pv{e} = select(0.0, exp2(x{e} - mu), kbase + {e}u < ke);");
    }
    for e in 0..half {
        let _ = writeln!(w, "    ls = ls + pv{e}; sp[pbase + {e}u] = f16(pv{e});");
    }
    let _ = writeln!(w, "    workgroupBarrier();");
    for kk in 0..nkf {
        let _ = writeln!(w, "    {{ let pa = coopLoadT<coop_mat16x16<f16, A>>(&sp[sg * {}u + {}u], {ldp}u);", 16 * ldp, kk * 16);
        for j in 0..nd {
            let _ = writeln!(w, "      let vf{j} = coopLoadT<coop_mat16x16<f16, B>>(&sv[{}u], {ldk}u);", kk * 16 * ldk + j * 16);
            let _ = writeln!(w, "      o{j} = coopMultiplyAdd(pa, vf{j}, o{j});");
        }
        let _ = writeln!(w, "    }}");
    }
    let _ = writeln!(w, "    workgroupBarrier();\n  }}");
    let _ = writeln!(w, "  smx[tid] = ls;\n  workgroupBarrier();");
    let _ = writeln!(w, "  let lt = ls + smx[tid ^ 16u]; let inv = select(0.0, 1.0 / lt, lt > 0.0);");
    let _ = writeln!(w, "  let sbase = sg * {}u + r * {bc}u + hf * {half}u;", 16 * bc);
    for rd in 0..rounds {
        for q in 0..nkf {
            let _ = writeln!(w, "  coopStoreT(o{}, &ss[sg * {}u + {}u], {bc}u);", rd * nkf + q, 16 * bc, q * 16);
        }
        let _ = writeln!(w, "  workgroupBarrier();\n  if (live) {{");
        for c8 in 0..half / 8 {
            let pair = |k: u32| format!("pack2x16float(vec2<f32>(ss[b + {}u], ss[b + {}u]) * inv)", 2 * k, 2 * k + 1);
            let _ = writeln!(
                w,
                "    {{ let b = sbase + {}u; oh[(qi * p.inner + h * {hd}u + {}u + hf * {half}u) / 8u] = vec4<u32>({}, {}, {}, {}); }}",
                c8 * 8,
                rd * bc + c8 * 8,
                pair(0),
                pair(1),
                pair(2),
                pair(3)
            );
        }
        let _ = writeln!(w, "  }}\n  workgroupBarrier();");
    }
    let _ = writeln!(w, "}}");
    Some(s)
}

type Pipe = Arc<wgpu::ComputePipeline>;

/// What a product is for: f16 rows, rows under the GELU (with a bias of one value a column), the residual it is added to,
/// f32 rows.
#[derive(Clone, Copy, PartialEq)]
enum Out {
    Half,
    Gelu,
    BiasGelu,
    Add,
    Full,
}

struct Pipes {
    /// By [`Out`].
    mm: [Pipe; 5],
    flash: Pipe,
    ln: Pipe,
    rope: Pipe,
    merge: Pipe,
    /// Query rows a workgroup of the attention takes.
    q_rows: usize,
    /// The matrix units' kernels, else plain arithmetic.
    coop: bool,
}

/// The kernels, for heads `hd` wide: kept by the chain's own table.
fn pipes(c: &'static Ctx, hd: usize) -> Option<Pipes> {
    let lim = c.device.limits();
    let row = |entry: &str| zi::pipeline(c, entry, ROW_SRC, entry);
    let hd = hd as u32;
    let coop = zi::zctx().is_some();
    let (mm, flash, q_rows) = if coop {
        let cfg = zi::default_cfg;
        let own = |epi, what: &str, edit: fn(zi::MmCfg) -> Option<String>| {
            let g = cfg(epi);
            if g.shared_bytes() > lim.max_compute_workgroup_storage_size {
                return None;
            }
            zi::pipeline(c, &format!("mv_{what}_{}x{}x{}_{}x{}", g.bm, g.bn, g.bk, g.wm, g.wn), &edit(g)?, "zi_mm")
        };
        let (nw, bc) = FLASH_TILE;
        if flash_shared(hd, nw, bc) > lim.max_compute_workgroup_storage_size {
            return None;
        }
        let mm = [
            zi::mm_pipe(c, cfg(zi::Epi::F16))?,
            zi::mm_pipe(c, cfg(zi::Epi::Gelu))?,
            own(zi::Epi::Gelu, "gelu", gelu_src)?,
            own(zi::Epi::F32, "add", add_src)?,
            zi::mm_pipe(c, cfg(zi::Epi::F32))?,
        ];
        let flash = zi::pipeline(c, &format!("mv_flash_{hd}_{nw}_{bc}_{}", zi::flash_thr()), &flash_src(hd, nw, bc)?, "mv_flash")?;
        (mm, flash, nw as usize * 16)
    } else {
        let np = hd / 16;
        let shared = (32 * np * 4 + np * 4 * np * 4 + 32 * np) * 16 + 32 * np * 4;
        if np % 2 != 0 || 32 * np > lim.max_compute_invocations_per_workgroup || 32 * np > lim.max_compute_workgroup_size_x || shared > lim.max_compute_workgroup_storage_size {
            return None;
        }
        let own = |o: Out, what: &str| zi::pipeline(c, &format!("mv_plain_{what}"), &plain_src(&o)?, "gemm_nt_f32t");
        let src = PLAIN_FLASH.replace("NTu", &format!("{}u", 32 * np)).replace("NPu", &format!("{np}u"));
        let mm = [own(Out::Half, "half")?, own(Out::Gelu, "gelu")?, own(Out::BiasGelu, "bias_gelu")?, own(Out::Add, "add")?, own(Out::Full, "full")?];
        (mm, zi::pipeline(c, &format!("mv_attn_{hd}"), &src, "mv_attn")?, 32)
    };
    Some(Pipes { mm, flash, ln: row("mv_ln")?, rope: row("mv_rope")?, merge: row("mv_merge")?, q_rows, coop })
}

/// The commands under way: one pass, handed over in parts.
struct Rec<'a> {
    c: &'a Ctx,
    enc: wgpu::CommandEncoder,
    pass: Option<wgpu::ComputePass<'static>>,
}

impl<'a> Rec<'a> {
    fn new(c: &'a Ctx) -> Self {
        Self { c, enc: Self::encoder(c), pass: None }
    }

    fn encoder(c: &Ctx) -> wgpu::CommandEncoder {
        c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mv") })
    }

    fn call(&mut self, pipe: &Pipe, entries: &[wgpu::BindGroupEntry<'_>], x: usize, y: usize) {
        let g = self.c.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("mv"), layout: &pipe.get_bind_group_layout(0), entries });
        let pass = self.pass.get_or_insert_with(|| self.enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("mv"), timestamp_writes: None }).forget_lifetime());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &g, &[]);
        pass.dispatch_workgroups(x as u32, y as u32, 1);
    }

    fn submit(&mut self) -> wgpu::SubmissionIndex {
        self.pass = None;
        let enc = std::mem::replace(&mut self.enc, Self::encoder(self.c));
        note_submit(self.c);
        self.c.queue.submit(Some(enc.finish()))
    }

    /// `y = act[from..from + rows] · wᵀ`, `w` of `n` rows `k` wide, as `to` says; `bias` for [`Out::BiasGelu`].
    #[allow(clippy::too_many_arguments)]
    fn product(&mut self, p: &Pipes, to: Out, w: &wgpu::Buffer, act: &wgpu::Buffer, out: wgpu::BindGroupEntry<'_>, bias: Option<wgpu::BindGroupEntry<'_>>, (from, rows): (usize, usize), k: usize, n: usize) {
        let pipe = &p.mm[to as usize];
        let (u, tile) = if p.coop {
            (zi::mm_uniform(self.c, &zi::MmArgs { m: rows as u32, n: n as u32, k: k as u32, ldo: n as u32, ocol: 0, arow: from as u32, oscale: 1.0, conv: [0; 3] }), BN)
        } else {
            (zi::ubuf(self.c, &[(k / 4) as u32, n as u32, rows as u32, 0]), 64)
        };
        let act = if p.coop { bind_buf(1, act) } else { bind_buf_off(1, act, (from * k * 2) as u64, (rows * k * 2) as u64) };
        let mut e = vec![bind_buf(0, w), act, out, bind_buf(3, &u)];
        e.extend(bias);
        self.call(pipe, &e, n / tile, rows.div_ceil(tile));
        if !p.coop {
            // a slow card's driver gives a submission a few seconds
            self.submit();
        }
    }
}

/// What stays on the card between pictures.
struct Tower {
    key: u64,
    blocks: Vec<[wgpu::Buffer; 4]>,
    tail: [wgpu::Buffer; 3],
}

static TOWER: PerDev<Mutex<Option<Tower>>> = PerDev::new();

pub fn forward(a: &MuseVitArgs<'_>) -> Option<Vec<f32>> {
    let c = ctx()?;
    let _op = c.op_gate.enter();
    let mut tower = TOWER.get(c, Default::default).lock().unwrap_or_else(|e| e.into_inner());
    let oom = c.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let out = run(c, &mut tower, a);
    if let Some(e) = pollster::block_on(oom.pop()) {
        tracing::warn!("muse vision: the card has no room for the tower ({e}): the host runs it");
        *tower = None;
        return None;
    }
    if out.is_none() {
        *tower = None;
    }
    out
}

fn mats<'a>(l: &MuseVitLayer<'a>) -> [&'a [u8]; 4] {
    [l.qkv, l.proj, l.fc1, l.fc2]
}

fn run(c: &'static Ctx, tower: &mut Option<Tower>, a: &MuseVitArgs<'_>) -> Option<Vec<f32>> {
    let (d, nh, hd, inter) = (a.hidden, a.heads, a.head_dim, a.inter);
    let n = a.x.len() / d.max(1);
    let tokens = a.cells.len() / 4;
    let inner = nh * hd;
    let lim = c.device.limits();
    let cap = (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size);
    let pad = zi::pad_rows(n);
    let widest = [pad * 3 * inner * 2, pad * d * 4, TILE * inter * 2, zi::pad_rows(tokens) * a.text_hidden * 4, 3 * inner * d * 2, inter * d * 2, 4 * d * a.adapter * 2];
    if n == 0
        || n > 65_535
        || inner != d
        || tokens * 4 != n
        || a.layers.is_empty()
        || a.bounds.last() != Some(&n)
        || a.cos.len() != n * hd / 2
        || a.sin.len() != n * hd / 2
        || hd % 16 != 0
        || [d, inter, a.adapter, a.text_hidden].iter().any(|v| v % BN != 0)
        || widest.iter().any(|&b| b as u64 > cap)
    {
        tracing::warn!("muse vision: a shape the Vulkan kernels do not take: the host runs the tower");
        return None;
    }
    let t0 = std::time::Instant::now();
    let Some(p) = pipes(c, hd) else {
        tracing::warn!("muse vision: the Vulkan kernels are not for this card: the host runs the tower");
        return None;
    };
    if tower.as_ref().is_some_and(|t| t.key != a.key || !a.keep) {
        *tower = None;
    }

    // norms and biases, vec4s each; the biases that land in the residual are summed over the blocks here (`mv_ln`)
    let mut small: Vec<f32> = Vec::with_capacity((a.layers.len() * (9 * d + inter)) + 3 * d);
    let mut sum = vec![0f32; d];
    for l in &a.layers {
        for b in [l.proj_b, l.fc2_b] {
            small.extend_from_slice(&sum);
            sum.iter_mut().zip(b).for_each(|(s, b)| *s += b);
        }
        for v in [l.ln1[0], l.ln1[1], l.ln2[0], l.ln2[1], l.qkv_b, l.fc1_b] {
            small.extend_from_slice(v);
        }
    }
    small.extend_from_slice(&sum);
    small.extend_from_slice(a.ln_post[0]);
    small.extend_from_slice(a.ln_post[1]);
    let at = |i: usize, values: usize| i * (9 * d + inter) + values;
    let small = zi::sbuf_init(c, bytemuck::cast_slice(&small), "mv-small");

    // a block of the attention: its first query row, the span's first row and its end
    let spans = |b: &[usize]| b.windows(2).flat_map(|w| (w[0]..w[1]).step_by(p.q_rows).flat_map(|q| [q as u32, w[0] as u32, w[1] as u32, 0])).collect::<Vec<u32>>();
    let table = |b: &[usize]| {
        let t = spans(b);
        (zi::sbuf_init(c, bytemuck::cast_slice(&t), "mv-spans"), (t.len() / 4) as u32)
    };
    let (near, far) = (table(a.bounds), table(&[0, n]));
    if near.1.max(far.1) > 65_535 {
        return None;
    }
    let (cs, sn) = (zi::sbuf_init(c, bytemuck::cast_slice(a.cos), "mv-cos"), zi::sbuf_init(c, bytemuck::cast_slice(a.sin), "mv-sin"));
    let cells = zi::sbuf_init(c, bytemuck::cast_slice(a.cells), "mv-cells");
    let x = zi::sbuf(c, (pad * d * 4) as u64, "mv-x");
    c.queue.write_buffer(&x, 0, bytemuck::cast_slice(a.x));
    let x16 = zi::sbuf(c, (pad * d * 2) as u64, "mv-x16");
    let panel = zi::sbuf(c, (pad * 3 * d * 2) as u64, "mv-qkv");
    let wide = zi::sbuf(c, (TILE.min(pad) * inter * 2) as u64, "mv-mlp");
    // GELU's bias is a column's: the layers' own ranges of `small`, whose offsets a binding may not take, copied together
    let step = (inter * 4).next_multiple_of(lim.min_storage_buffer_offset_alignment.max(256) as usize);
    let gb = zi::sbuf(c, (step * a.layers.len()) as u64, "mv-fc1-bias");
    for (i, l) in a.layers.iter().enumerate() {
        c.queue.write_buffer(&gb, (i * step) as u64, bytemuck::cast_slice(l.fc1_b));
    }

    let kept = tower.is_some();
    let stay = kept || a.keep;
    let mut own: Vec<[wgpu::Buffer; 4]> = Vec::new();
    if !kept {
        for _ in 0..if stay { a.layers.len() } else { 2.min(a.layers.len()) } {
            own.push(mats(&a.layers[0]).map(|m| zi::sbuf(c, m.len() as u64, "mv-block")));
        }
    }
    let norm = |r: &mut Rec<'_>, add: usize, w: usize, b: usize| {
        let u = zi::ubuf(c, &[(d / 4) as u32, (add / 4) as u32, (w / 4) as u32, (b / 4) as u32, a.eps.to_bits(), n as u32, 0, 0]);
        r.call(&p.ln, &[bind_buf(0, &x), bind_buf(1, &small), bind_buf(2, &x16), bind_buf(3, &u)], n, 1);
    };
    let mut r = Rec::new(c);

    let flash_u = zi::ubuf(c, &[(3 * d) as u32, d as u32, ((hd as f32).powf(-0.5) * std::f32::consts::LOG2_E).to_bits(), 0]);
    let mut last: [Option<wgpu::SubmissionIndex>; 2] = [None, None];
    for (i, l) in a.layers.iter().enumerate() {
        let w = match tower.as_ref() {
            Some(t) => &t.blocks[i],
            None => {
                // a copy waits in host memory until its submission is done: two blocks at most
                if let Some(s) = last[i & 1].take() {
                    c.device.poll(wgpu::PollType::Wait { submission_index: Some(s), timeout: None }).ok()?;
                }
                let w = &own[i % own.len()];
                for (b, m) in w.iter().zip(mats(l)) {
                    c.queue.write_buffer(b, 0, m);
                }
                w
            }
        };
        norm(&mut r, at(i, 0), at(i, 2 * d), at(i, 3 * d));
        r.product(&p, Out::Half, &w[0], &x16, bind_buf(2, &panel), None, (0, n), d, 3 * d);
        let u = zi::ubuf(c, &[n as u32, (d / 4) as u32, (hd / 8) as u32, (at(i, 6 * d) / 4) as u32]);
        r.call(&p.rope, &[bind_buf(0, &panel), bind_buf(1, &small), bind_buf(2, &cs), bind_buf(3, &sn), bind_buf(4, &u)], (d / 8).div_ceil(64), n);
        let (tbl, blocks) = if l.full { (&far.0, far.1 as usize) } else { (&near.0, near.1 as usize) };
        if p.coop {
            r.call(&p.flash, &[bind_buf(0, &panel), bind_buf(1, &panel), bind_buf(2, &x16), bind_buf(3, tbl), bind_buf(4, &flash_u)], blocks, nh);
        } else {
            for from in (0..blocks).step_by(PART) {
                let k = (blocks - from).min(PART);
                r.call(&p.flash, &[bind_buf(0, &panel), bind_buf(2, &x16), bind_buf_off(3, tbl, (from * 16) as u64, (k * 16) as u64), bind_buf(4, &flash_u)], k, nh);
                r.submit();
            }
        }
        r.product(&p, Out::Add, &w[1], &x16, bind_buf(2, &x), None, (0, n), d, d);
        norm(&mut r, at(i, d), at(i, 4 * d), at(i, 5 * d));
        for q in (0..n).step_by(TILE) {
            let rows = (n - q).min(TILE);
            let bias = bind_buf_off(4, &gb, (i * step) as u64, (inter * 4) as u64);
            r.product(&p, Out::BiasGelu, &w[2], &x16, bind_buf(2, &wide), Some(bias), (q, rows), d, inter);
            let to = bind_buf_off(2, &x, (q * d * 4) as u64, (rows.next_multiple_of(BN) * d * 4) as u64);
            r.product(&p, Out::Add, &w[3], &wide, to, None, (0, rows), inter, d);
        }
        last[i & 1] = Some(r.submit());
    }

    let tail = match tower.take() {
        Some(t) => t,
        None => Tower { key: a.key, blocks: own, tail: a.tail.map(|m| zi::sbuf_init(c, m, "mv-tail")) },
    };
    let (ad, th, tpad) = (a.adapter, a.text_hidden, zi::pad_rows(tokens));
    let h = [4 * d, ad, ad].map(|k| zi::sbuf(c, (tpad * k * 2) as u64, "mv-h"));
    let rows = zi::sbuf(c, (tpad * th * 4) as u64, "mv-rows");
    let end = a.layers.len();
    norm(&mut r, at(end, 0), at(end, d), at(end, 2 * d));
    let u = zi::ubuf(c, &[d as u32, tokens as u32, 0, 0]);
    r.call(&p.merge, &[bind_buf(0, &x16), bind_buf(1, &cells), bind_buf(2, &h[0]), bind_buf(3, &u)], d.div_ceil(64), tokens);
    r.product(&p, Out::Gelu, &tail.tail[0], &h[0], bind_buf(2, &h[1]), None, (0, tokens), 4 * d, ad);
    r.product(&p, Out::Gelu, &tail.tail[1], &h[1], bind_buf(2, &h[2]), None, (0, tokens), ad, ad);
    r.product(&p, Out::Full, &tail.tail[2], &h[2], bind_buf(2, &rows), None, (0, tokens), ad, th);
    r.submit();
    let out = zi::read_bytes(c, &rows, (tokens * th * 4) as u64)?;
    let out: Vec<f32> = out.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    if stay {
        *tower = Some(tail);
    }
    if a.prof {
        let how = if kept { "on the card" } else if stay { "read and kept" } else { "through two slots" };
        let by = if p.coop { "matrix units" } else { "plain kernels" };
        eprintln!("muse vision vulkan: {n} patches in {:.3} s, {by}, the matrices {how}", t0.elapsed().as_secs_f64());
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The edits find the lines they change, and every tile of the attention is valid WGSL text in the module's own rules.
    #[test]
    fn the_kernels_texts_are_built() {
        let g = |e| zi::MmCfg::new(128, 128, 32, 2, 2, e);
        let add = add_src(g(zi::Epi::F32)).expect("the accumulators' lines");
        assert_eq!(add.matches("coopLoadT<coop_mat16x16<f32, C>>(&outp").count(), 16);
        let gelu = gelu_src(g(zi::Epi::Gelu)).expect("the activation's lines");
        assert_eq!(gelu.matches("gb[ocol").count(), 16);
        for k in 0..4 {
            assert!(gelu.contains(&format!("gb[ocol + {}u + ec + e]", k * 16)));
        }
        for (nw, bc) in [(4, 16), (8, 16), (4, 32), (8, 32)] {
            assert!(flash_src(96, nw, bc).is_some());
        }
        assert!(flash_src(96, 4, 64).is_none() && flash_src(90, 4, 16).is_none());
        for o in [Out::Half, Out::Gelu, Out::BiasGelu, Out::Add, Out::Full] {
            assert!(plain_src(&o).is_some());
        }
    }
}
