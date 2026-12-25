//! Products of many rows at once, for a prompt: a thread unpacks its columns of a few weight rows once for `toks` input rows
//! and adds a column of 4 weights at a time, where the kernels of `row_kernels` unpack anew for every 4 input rows.

/// What a kernel multiplies: a matrix of the dense part, or the picked experts' gate and up (into silu(gate) * up) or down,
/// an expert's rows from the list `ORDER` makes.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum What {
    Dense,
    Up,
    Down,
}

pub(super) struct Tile {
    pub name: &'static str,
    /// the codec: 0 q4tp, 1 q2tp
    pub kind: usize,
    pub what: What,
}

const fn tile(name: &'static str, kind: usize, what: What) -> Tile {
    Tile { name, kind, what }
}

/// Input rows of a pass over the weights, weight rows of a subgroup. RTX PRO 6000, a prompt's token and visit of a layer:
/// (16, 4) 105 us, (8, 8) 85, the matrix units below 54.
pub(super) const SHAPE: [usize; 2] = [8, 8];

const TILES: [Tile; 5] =
    [tile("gl_mm", 0, What::Dense), tile("gl_mup_q4", 0, What::Up), tile("gl_mup_q2", 1, What::Up), tile("gl_mdown_q4", 0, What::Down), tile("gl_mdown_q2", 1, What::Down)];

/// The picks by expert. P.a[0] = (picks_u, picks, order_u, spans_u): `order` holds the picks' places, an expert's together,
/// `spans` its first and its number by expert.
const ORDER: &str = "\
@compute @workgroup_size(256)
fn gl_order(@builtin(local_invocation_index) lid: u32) {
    let at = P.a[0].x;
    for (var e = lid; e < NE; e += 256u) {
        var c = 0u;
        for (var i = 0u; i < P.a[0].y; i++) { if (U[at + i] == e) { c++; } }
        wi[e] = c;
    }
    workgroupBarrier();
    for (var e = lid; e < NE; e += 256u) {
        var s = 0u;
        for (var o = 0u; o < e; o++) { s += wi[o]; }
        U[P.a[0].w + 2u * e] = s;
        U[P.a[0].w + 2u * e + 1u] = wi[e];
        for (var i = 0u; i < P.a[0].y; i++) { if (U[at + i] == e) { U[P.a[0].z + s] = i; s++; } }
    }
}
";

/// The rows `base..` of the matrix at `b16` (`rows, cols`, in `seg`) times the `nt` input rows at `x0..` into `{to}{t}_{h}`,
/// rows 4h.. of input row t, summed over the subgroup.
fn sums(kind: usize, to: &str, [toks, per]: [usize; 2]) -> String {
    let words = [4, 2][kind];
    let mut s = format!(
        "    let ng = cols >> 5u;\n    let body = b16 * 4u + rows * ng * {words}u;\n    let codes = (body + rows) * 4u;\n    let stride = (ng * 5u + 7u) >> 3u;\n"
    );
    for r in 0..per {
        s += &format!("    let r{r} = min(base + {r}u, rows - 1u);\n    let p{r} = unpack2x16float(ww(seg, body + r{r}));\n    let c{r} = codes + r{r} * stride;\n");
    }
    let quads = per / 4;
    (0..toks).for_each(|t| (0..quads).for_each(|h| s += &format!("    var a{t}_{h} = vec4<f32>();\n")));
    s += "    for (var g = lane; g < ng; g += 32u) {\n";
    for r in 0..per {
        s += &match kind {
            0 => format!("        let v{r} = wv(seg, b16 + r{r} * ng + g);\n        let e{r} = q4_scale(seg, c{r}, g, p{r});\n"),
            _ => format!("        let v{r} = q2_group(seg, b16 * 4u + (r{r} * ng + g) * 2u);\n        let e{r} = q2_scale(seg, c{r}, g, p{r});\n"),
        };
    }
    for h in 0..quads {
        s += &format!("        let e_{h} = vec4<f32>(e{}, e{}, e{}, e{});\n", 4 * h, 4 * h + 1, 4 * h + 2, 4 * h + 3);
    }
    let (bits, bias, mask) = [(4, "8.0", 15), (2, "1.5", 3)][kind];
    let per_word = 32 / bits / 4;
    for z in 0..8 {
        let (word, first) = (z / per_word, (z % per_word) * 4 * bits);
        s += "        {\n";
        for h in 0..quads {
            s += &format!("            let q{h} = vec4<u32>(v{}[{word}], v{}[{word}], v{}[{word}], v{}[{word}]);\n", 4 * h, 4 * h + 1, 4 * h + 2, 4 * h + 3);
            for k in 0..4 {
                s += &format!("            let m{h}{k} = (vec4<f32>((q{h} >> vec4<u32>({}u)) & vec4<u32>({mask}u)) - vec4<f32>({bias})) * e_{h};\n", first + k * bits);
            }
        }
        for some in (0..toks).step_by(4) {
            s += &format!("            if (nt > {some}u) {{\n");
            for t in some..some + 4 {
                s += &format!("                let x{t}_ = af4(x{t} + g * 8u + {z}u);\n");
            }
            for t in some..some + 4 {
                for h in 0..quads {
                    s += &format!("                a{t}_{h} += m{h}0 * x{t}_.x + m{h}1 * x{t}_.y + m{h}2 * x{t}_.z + m{h}3 * x{t}_.w;\n");
                }
            }
            s += "            }\n";
        }
        s += "        }\n";
    }
    s += "    }\n";
    (0..toks).for_each(|t| (0..quads).for_each(|h| s += &format!("    {to}{t}_{h} = subgroupAdd(a{t}_{h});\n")));
    s
}

/// Dense: P.a[0] = (seg, w16, rows, cols), P.a[1] = (x4, its stride, y4, its stride), P.a[2] = (n); grid (rows / (8 per),
/// n / toks). Experts: P.a[0] = (x4, y4, order_u, spans_u), P.a[1] = (tab_u, the factors' limit); grid (rows / (8 per), NE).
fn kernel(t: &Tile, shape: [usize; 2]) -> String {
    let (n, [toks, per]) = (t.name, shape);
    let mut s = format!(
        "@compute @workgroup_size(256)\n\
         fn {n}(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n    \
         let lane = lid & 31u;\n    let base = (wid.x * 8u + (lid >> 5u)) * {per}u;\n"
    );
    let vars = |s: &mut String| (0..toks).for_each(|t| (0..per / 4).for_each(|h| *s += &format!("    var o{t}_{h} = vec4<f32>();\n")));
    if t.what == What::Dense {
        s += &format!(
            "    let seg = P.a[0].x;\n    let b16 = P.a[0].y;\n    let rows = P.a[0].z;\n    let cols = P.a[0].w;\n    if (base >= rows) {{ return; }}\n    \
             let t0 = wid.y * {toks}u;\n    let nt = min({toks}u, P.a[2].x - t0);\n"
        );
        (0..toks).for_each(|t| s += &format!("    let x{t} = P.a[1].x + (t0 + {t}u) * P.a[1].y;\n"));
        vars(&mut s);
        s += &format!("    {{\n{}    }}\n    if (lane == 0u) {{\n", sums(t.kind, "o", shape));
        for t in 0..toks {
            s += &format!("        if (nt > {t}u) {{\n");
            for h in 0..per / 4 {
                s += &format!("            if (base + {}u < rows) {{ aset4(P.a[1].z + (t0 + {t}u) * P.a[1].w + (base >> 2u) + {h}u, o{t}_{h}); }}\n", 4 * h);
            }
            s += "        }\n";
        }
        return s + "    }\n}\n";
    }
    let up = t.what == What::Up;
    let (rows, cols) = if up { ("INTER", "H") } else { ("H", "INTER") };
    s += &format!(
        "    let place = U[P.a[1].x + wid.y];\n    let first = U[P.a[0].w + 2u * wid.y];\n    let count = U[P.a[0].w + 2u * wid.y + 1u];\n    \
         let rows = {rows};\n    let cols = {cols};\n    if (place == FULL || base >= rows) {{ return; }}\n    let seg = (place >> 20u) & 0xFFu;\n    \
         let step = mat_words16((place >> 28u) & 3u, INTER, H);\n    let w16 = (place & 0xFFFFFu) * 256u;\n    \
         for (var t0 = 0u; t0 < count; t0 += {toks}u) {{\n    let nt = min({toks}u, count - t0);\n"
    );
    for t in 0..toks {
        // past the last one: the first one's row, which stays unread
        s += &format!("    let i{t} = U[P.a[0].z + first + t0 + select(0u, {t}u, {t}u < nt)];\n");
        s += &if up { format!("    let x{t} = P.a[0].x + (i{t} / TOPK) * H4;\n") } else { format!("    let x{t} = P.a[0].x + i{t} * (INTER / 4u);\n") };
    }
    vars(&mut s);
    if up {
        s += &format!("    {{\n    let b16 = w16;\n{}    }}\n", sums(t.kind, "o", shape));
        (0..toks).for_each(|t| (0..per / 4).for_each(|h| s += &format!("    let g{t}_{h} = o{t}_{h};\n")));
        s += &format!("    {{\n    let b16 = w16 + step;\n{}    }}\n", sums(t.kind, "o", shape));
        (0..toks).for_each(|t| (0..per / 4).for_each(|h| s += &format!("    o{t}_{h} = gated(g{t}_{h}, o{t}_{h}, fp(P.a[1].y));\n")));
    } else {
        s += &format!("    {{\n    let b16 = w16 + 2u * step;\n{}    }}\n", sums(t.kind, "o", shape));
    }
    s += "    if (lane == 0u) {\n";
    for t in 0..toks {
        s += &format!("        if (nt > {t}u) {{\n");
        for h in 0..per / 4 {
            s += &format!("            if (base + {}u < rows) {{ aset4(P.a[0].y + i{t} * (rows / 4u) + (base >> 2u) + {h}u, o{t}_{h}); }}\n", 4 * h);
        }
        s += "        }\n";
    }
    s + "    }\n    }\n}\n"
}

pub(super) fn kernels() -> String {
    TILES.iter().fold(ORDER.to_string(), |s, t| s + &kernel(t, SHAPE))
}

/// The head of a module whose kernels go through the matrix units.
pub(super) const UNITS: &str = "enable f16;\nenable wgpu_cooperative_matrix;\ndiagnostic(off, derivative_uniformity);\n";
/// Weight rows of a workgroup of the matrix units: 4 subgroups with 16 each.
pub(super) const UNIT_ROWS: usize = 64;

/// Blocks of 16 input rows a workgroup takes: of a dense matrix, of an expert.
pub(super) const BLOCKS: [usize; 2] = [4, 1];

/// A pass over the columns of the matrix at `b16`, 32 at a time: its rows `r0..` and the input rows at `xr` staged as f16,
/// the products of a subgroup's 16 rows by the blocks of input rows stored from `{n}_c[to]` on.
fn unit_pass(n: &str, kind: usize, blocks: usize, to: usize, less: &str) -> String {
    let nx = blocks * 16 * 8 / 128;
    let (words, ty, load) = match kind {
        0 => (4, "vec2<u32>", "    { let q = wv(seg, b16 + r * ng + G); v = select(q.xy, q.zw, (lid & 1u) != 0u); }\n    e = q4_scale(seg, codes, G, pl);\n"),
        _ => (2, "u32", "    v = q2_group(seg, b16 * 4u + (r * ng + G) * 2u)[lid & 1u];\n    e = q2_scale(seg, codes, G, pl);\n"),
    };
    let fetch = |g: &str| {
        let mut s = load.replace('G', g);
        s += "    if (live) {\n";
        (0..nx).for_each(|u| s += &format!("        x{u} = af4(xr + {g} * 8u + xq + {u}u);\n"));
        s + "    }\n"
    };
    let mut s = format!(
        "    let ng = cols >> 5u;\n    let r = min(r0 + (lid >> 1u), rows - 1u);\n    let body = b16 * 4u + rows * ng * {words}u;\n    \
         let pl = unpack2x16float(ww(seg, body + r));\n    let codes = (body + rows) * 4u + r * ((ng * 5u + 7u) >> 3u);\n    \
         let bt = (lid >> 1u) * 40u + (lid & 1u) * 16u;\n    var v = {ty}();\n    var e = 0.0;\n"
    );
    (0..nx).for_each(|u| s += &format!("    var x{u} = vec4<f32>();\n"));
    s += "    var zero: coop_mat16x16<f32, C>;\n";
    (0..blocks).for_each(|b| s += &format!("    var c{b} = zero;\n"));
    s += &fetch("0u");
    s += "    for (var g = 0u; g < ng; g++) {\n";
    for b in 0..16 {
        s += &match kind {
            0 => format!("    {n}_b[bt + {b}u] = f16((f32((v.{} >> {}u) & 15u) - 8.0) * e);\n", ["x", "y"][b / 8], b % 8 * 4),
            _ => format!("    {n}_b[bt + {b}u] = f16((f32((v >> {}u) & 3u) - 1.5) * e);\n", b * 2),
        };
    }
    for u in 0..nx {
        for (c, l) in ["x", "y", "z", "w"].iter().enumerate() {
            s += &format!("    {n}_a[own * 40u + (xq + {u}u) * 4u + {c}u] = f16(x{u}.{l}{less});\n");
        }
    }
    s += "    workgroupBarrier();\n    let next = min(g + 1u, ng - 1u);\n";
    s += &fetch("next");
    for k in 0..2 {
        s += &format!("    let w{k} = coopLoad<coop_mat16x16<f16, B>>(&{n}_b[sgid * 640u + {}u], 40u);\n", k * 16);
        for b in 0..blocks {
            s += &format!("    let i{k}{b} = coopLoadT<coop_mat16x16<f16, A>>(&{n}_a[{}u], 40u);\n    c{b} = coopMultiplyAdd(i{k}{b}, w{k}, c{b});\n", b * 640 + k * 16);
        }
    }
    s += "    workgroupBarrier();\n    }\n";
    (0..blocks).for_each(|b| s += &format!("    coopStoreT(c{b}, &{n}_c[{to}u + (sgid * {blocks}u + {b}u) * 256u], 16u);\n"));
    s + "    workgroupBarrier();\n"
}

/// [`kernel`] on the matrix units: 64 weight rows by `blocks` x 16 input rows; the same parameters.
fn unit_kernel(t: &Tile, blocks: usize) -> String {
    let (n, toks, up) = (t.name, blocks * 16, t.what == What::Up);
    let nx = toks * 8 / 128;
    let mut s = format!(
        "var<workgroup> {n}_a: array<f16, {}>;\nvar<workgroup> {n}_b: array<f16, 2560>;\nvar<workgroup> {n}_c: array<f32, {}>;\nvar<workgroup> {n}_h: vec4<u32>;\n\
         @compute @workgroup_size(128)\n\
         fn {n}(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(subgroup_id) sgid: u32) {{\n    \
         let r0 = wid.x * 64u;\n    let own = (lid * {nx}u) >> 3u;\n    let xq = (lid * {nx}u) & 7u;\n",
        toks * 40,
        blocks * 1024 * if up { 2 } else { 1 },
    );
    let (y, less, more) = match t.what {
        What::Dense => {
            s += &format!(
                "    let seg = P.a[0].x;\n    let b16 = P.a[0].y;\n    let rows = P.a[0].z;\n    let cols = P.a[0].w;\n    let count = P.a[2].x;\n    let t0 = wid.y * {toks}u;\n    {{\n    \
                 let live = t0 + own < count;\n    let xr = P.a[1].x + (t0 + own) * P.a[1].y;\n"
            );
            ("P.a[1].z + (t0 + tt) * P.a[1].w", "", "")
        }
        _ => {
            let (rows, cols) = if up { ("INTER", "H") } else { ("H", "INTER") };
            let x = if up { "(U[P.a[0].z + it.x + t0 + own] / TOPK) * H4" } else { "U[P.a[0].z + it.x + t0 + own] * (INTER / 4u)" };
            s += &format!(
                "    if (lid == 0u) {{\n        let place = U[P.a[1].x + wid.y];\n        let count = U[P.a[0].w + 2u * wid.y + 1u];\n        \
                 {n}_h = vec4<u32>(U[P.a[0].w + 2u * wid.y], select(count, 0u, place == FULL), place, 0u);\n    }}\n    \
                 let it = workgroupUniformLoad(&{n}_h);\n    let count = it.y;\n    let rows = {rows};\n    let cols = {cols};\n    let seg = (it.z >> 20u) & 0xFFu;\n    \
                 let step = mat_words16((it.z >> 28u) & 3u, INTER, H);\n    let w16 = (it.z & 0xFFFFFu) * 256u;\n    \
                 for (var t0 = 0u; t0 < count; t0 += {toks}u) {{\n    let live = t0 + own < count;\n    var xr = 0u;\n    if (live) {{ xr = P.a[0].x + {x}; }}\n"
            );
            // the gated rows reach further than f16
            ("P.a[0].y + U[P.a[0].z + it.x + t0 + tt] * (rows / 4u)", if up { "" } else { " * 0.0625" }, if up { "" } else { " * 16.0" })
        }
    };
    match t.what {
        What::Dense => s += &unit_pass(n, t.kind, blocks, 0, less),
        What::Up => {
            s += &format!("    {{\n    let b16 = w16;\n{}    }}\n", unit_pass(n, t.kind, blocks, 0, less));
            s += &format!("    {{\n    let b16 = w16 + step;\n{}    }}\n", unit_pass(n, t.kind, blocks, blocks * 1024, less));
        }
        What::Down => s += &format!("    {{\n    let b16 = w16 + 2u * step;\n{}    }}\n", unit_pass(n, t.kind, blocks, 0, less)),
    }
    let of = |o: &str| format!("vec4<f32>({n}_c[{o}], {n}_c[{o} + 1u], {n}_c[{o} + 2u], {n}_c[{o} + 3u])");
    let value = if up { format!("gated({}, {}, fp(P.a[1].y))", of("o"), of(&format!("o + {}u", blocks * 1024))) } else { of("o") + more };
    s += &format!(
        "    for (var i = lid; i < {}u; i += 128u) {{\n    let tt = i >> 4u;\n    let q = i & 15u;\n    let o = ((q >> 2u) * {blocks}u + (tt >> 4u)) * 256u + (tt & 15u) * 16u + (q & 3u) * 4u;\n    \
         if (t0 + tt < count) {{ if (r0 + 4u * q < rows) {{ aset4({y} + (r0 >> 2u) + q, {value}); }} }}\n    }}\n    workgroupBarrier();\n    }}\n}}\n",
        toks * 16
    );
    s
}

/// The kernels of `NAMES` on the matrix units, behind the shared frame.
pub(super) fn unit_kernels() -> String {
    TILES.iter().map(|t| unit_kernel(t, BLOCKS[usize::from(t.what != What::Dense)])).collect()
}
pub(super) const NAMES: [&str; TILES.len()] = [TILES[0].name, TILES[1].name, TILES[2].name, TILES[3].name, TILES[4].name];
