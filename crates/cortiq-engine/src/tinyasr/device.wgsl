// The encoders of TinyASR on a device: everything of `tinyasr::net::Op`. All
// planes live in one buffer `p`, all weights in `w`, addressed in vec4s; a
// line `//# name kind: words` starts a kernel and names the words of its
// numbers `u` (`:f` a float). `each`: an invocation a vec4, `i` below `u.n`.
// `row`: a workgroup of 64 a job, `job` below `u.n`, `id` the invocation.
// `t` holds the tables: a segment is (first row, rows, real rows, first vec4
// of its attention maps for one head).
//
// The bodies of `each` and `row` are WGSL that Metal's language takes as well,
// after a few definitions (`gpu_metal/tinyasr.rs`): types by inference, no
// functions of their own. The rest is wgpu's alone.
@group(0) @binding(0) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> p: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t: array<vec4<i32>>;

fn sigm(x: vec4<f32>) -> vec4<f32> { return 1.0 / (1.0 + exp(-clamp(x, vec4<f32>(-80.0), vec4<f32>(80.0)))); }
fn softplus(x: vec4<f32>) -> vec4<f32> { return max(x, vec4<f32>(0.0)) + log(1.0 + exp(-abs(x))); }
// the error function by Abramowitz and Stegun's 7.1.26
fn gelu(x: vec4<f32>) -> vec4<f32> {
    let z = abs(x) * 0.70710678;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let tail = 0.5 * t * (0.2548296 + t * (-0.28449674 + t * (1.4214137 + t * (-1.453152 + t * 1.0614054)))) * exp(-z * z);
    return x * select(1.0 - tail, tail, x < vec4<f32>(0.0));
}
// 1 SiLU, 2 SwooshL, 3 SwooshR, 4 SwooshR(4x) / 4, 5 GELU
fn act(v: vec4<f32>, kind: u32) -> vec4<f32> {
    switch (kind) {
        case 1u: { return v * sigm(v); }
        case 2u: { return softplus(v - 4.0) - 0.08 * v - 0.035; }
        case 3u: { return softplus(v - 1.0) - 0.08 * v - 0.313261687; }
        case 4u: { return 0.25 * (softplus(4.0 * v - 1.0) - 0.32 * v - 0.313261687); }
        case 5u: { return gelu(v); }
        default: { return v; }
    }
}
fn word(at: u32, i: u32) -> u32 { let v = t[at + i / 4u]; return u32(v[i & 3u]); }
fn span(at: u32, i: u32) -> vec4<u32> { return vec4<u32>(t[at + i]); }

//# end each: n y b c has act pre:f
// y = act(pre (y + b a row))
var v = p[u.y + i];
if (u.has != 0u) { v += w[u.b + i % u.c]; }
p[u.y + i] = act(v * u.pre, u.act);

//# add each: n dst a y b c has ka:f kb:f
// dst = ka a + kb (y + bias a row)
var v = p[u.y + i];
if (u.has != 0u) { v += w[u.b + i % u.c]; }
p[u.dst + i] = u.ka * p[u.a + i] + u.kb * v;

//# mix each: n dst a b s seg own seg_b c slow
// dst = a + (b − a) s by channel; b runs `slow` times slower
let row = i / u.c;
let c = i % u.c;
var rb = row;
if (u.slow != 1u) {
    let g = word(u.own, row);
    rb = span(u.seg_b, g).x + (row - span(u.seg, g).x) / u.slow;
}
let v = p[u.a + i];
p[u.dst + i] = v + (p[u.b + rb * u.c + c] - v) * w[u.s + c];

//# softmax row: n maps x c at pd keys width reach heads seg own
// a row of a map after the position term; `u.heads` jobs a frame
let row = job / u.heads;
let h = job % u.heads;
let s = span(u.seg, word(u.own, row));
let f = row - s.x;
let n4 = (s.y + 3u) / 4u;
let m = u.maps + s.w * u.heads + h * s.y * n4 + f * n4;
let q = u.x + row * u.c + u.at + h * u.pd;
let k = u.keys + (h * u.width + u.reach - 1u - f) * u.pd;
var top = -3.0e38;
for (var j = id; j < n4; j += 64u) {
    var v = p[m + j];
    for (var d = 0u; d < u.pd; d++) {
        let a = p[q + d];
        let o = k + 4u * j * u.pd + d;
        v += vec4<f32>(dot(a, w[o]), dot(a, w[o + u.pd]), dot(a, w[o + 2u * u.pd]), dot(a, w[o + 3u * u.pd]));
    }
    v = select(v, vec4<f32>(-3.0e38), 4u * j + vec4<u32>(0u, 1u, 2u, 3u) >= vec4<u32>(s.z));
    p[m + j] = v;
    top = max(top, max(max(v.x, v.y), max(v.z, v.w)));
}
red[id] = top;
workgroupBarrier();
for (var st = 32u; st > 0u; st >>= 1u) {
    if (id < st) { red[id] = max(red[id], red[id + st]); }
    workgroupBarrier();
}
top = red[0];
workgroupBarrier();
var acc = 0.0;
for (var j = id; j < n4; j += 64u) {
    let v = p[m + j];
    let e = select(exp(v - top), vec4<f32>(0.0), v <= vec4<f32>(-2.0e38));
    p[m + j] = e;
    acc += dot(e, vec4<f32>(1.0));
}
red[id] = acc;
workgroupBarrier();
for (var st = 32u; st > 0u; st >>= 1u) {
    if (id < st) { red[id] += red[id + st]; }
    workgroupBarrier();
}
let inv = 1.0 / red[0];
for (var j = id; j < n4; j += 64u) { p[m + j] *= inv; }

//# gate each: n dst a add g c ac gc has f
// dst = (a + add) f(g): 0 as it is, 1 sigmoid, 2 tanh
let row = i / u.c;
let c = i % u.c;
var v = p[u.a + row * u.ac + c];
if (u.has != 0u) { v += p[u.add + i]; }
var x = p[u.g + row * u.gc + c];
if (u.f == 1u) { x = sigm(x); }
if (u.f == 2u) { x = tanh(clamp(x, vec4<f32>(-20.0), vec4<f32>(20.0))); }
p[u.dst + i] = v * x;

//# run_sum each: n src sums run c sc
// Running means in stretches of 32 rows counted from the segment's first:
// the sums of a stretch, the sums before it, the rows.
let r = span(u.run, i / u.c);
var s = vec4<f32>(0.0);
for (var j = 0u; j < r.y; j++) { s += p[u.src + (r.x + j) * u.sc + i % u.c]; }
p[u.sums + i] = s;

//# run_scan each: n sums first c
let g = i / u.c;
var s = vec4<f32>(0.0);
for (var r = word(u.first, g); r < word(u.first, g + 1u); r++) {
    let at = u.sums + r * u.c + i % u.c;
    let v = p[at];
    p[at] = s;
    s += v;
}

//# run_mean each: n dst src sums s run c sc
let r = span(u.run, i / u.c);
let c = i % u.c;
var s = p[u.sums + i];
for (var j = 0u; j < r.y; j++) {
    s += p[u.src + (r.x + j) * u.sc + c];
    p[u.dst + (r.x + j) * u.c + c] = s / f32(r.z + j + 1u) * w[u.s + c];
}

//# conv each: n dst src w b w2 b2 e seg own c sc k back k2 back2
// along time by channel, and a second one scaled at the segment's edges
let row = i / u.c;
let c = i % u.c;
let s = span(u.seg, word(u.own, row));
let f = row - s.x;
let x = u.src + s.x * u.sc + c;
var v = w[u.b + c];
for (var j = max(u.back, f) - f; j < min(u.k, s.y + u.back - f); j++) { v += p[x + (f + j - u.back) * u.sc] * w[u.w + j * u.c + c]; }
if (u.k2 > 0u) {
    var y = w[u.b2 + c];
    for (var j = max(u.back2, f) - f; j < min(u.k2, s.y + u.back2 - f); j++) { y += p[x + (f + j - u.back2) * u.sc] * w[u.w2 + j * u.c + c]; }
    var e = vec4<f32>(1.0);
    if (f < u.k2) { e += w[u.e + f * u.c + c]; }
    let left = s.y - f;
    if (left <= u.k2) { e += w[u.e + (2u * u.k2 - left) * u.c + c]; }
    v += y * e;
}
p[u.dst + i] = v;

//# norm row: n dst src b c has eps:f scale:f
// x scale / √(mean((x − b)²) + eps²) by row
let x = u.src + job * u.c;
var acc = 0.0;
for (var c = id; c < u.c; c += 64u) {
    var v = p[x + c];
    if (u.has != 0u) { v -= w[u.b + c]; }
    acc += dot(v, v);
}
red[id] = acc;
workgroupBarrier();
for (var st = 32u; st > 0u; st >>= 1u) {
    if (id < st) { red[id] += red[id + st]; }
    workgroupBarrier();
}
let k = u.scale / sqrt(red[0] / f32(4u * u.c) + u.eps * u.eps);
for (var c = id; c < u.c; c += 64u) { p[u.dst + job * u.c + c] = p[x + c] * k; }

//# layer row: n dst src w b c
// (x − mean) / √(variance + 1e-5) · w + b by row
let x = u.src + job * u.c;
var sum = 0.0;
for (var c = id; c < u.c; c += 64u) { sum += dot(p[x + c], vec4<f32>(1.0)); }
red[id] = sum;
workgroupBarrier();
for (var st = 32u; st > 0u; st >>= 1u) {
    if (id < st) { red[id] += red[id + st]; }
    workgroupBarrier();
}
let mean = red[0] / f32(4u * u.c);
workgroupBarrier();
var acc = 0.0;
for (var c = id; c < u.c; c += 64u) { let v = p[x + c] - mean; acc += dot(v, v); }
red[id] = acc;
workgroupBarrier();
for (var st = 32u; st > 0u; st >>= 1u) {
    if (id < st) { red[id] += red[id + st]; }
    workgroupBarrier();
}
let k = 1.0 / sqrt(red[0] / f32(4u * u.c) + 1e-5);
for (var c = id; c < u.c; c += 64u) { p[u.dst + job * u.c + c] = (p[x + c] - mean) * k * w[u.w + c] + w[u.b + c]; }

//# energy row: n x e c
// mean x² of every row
var acc = 0.0;
for (var c = id; c < u.c; c += 64u) { let v = p[u.x + job * u.c + c]; acc += dot(v, v); }
red[id] = acc;
workgroupBarrier();
for (var st = 32u; st > 0u; st >>= 1u) {
    if (id < st) { red[id] += red[id + st]; }
    workgroupBarrier();
}
if (id == 0u) { p[u.e + job] = vec4<f32>(red[0] / f32(4u * u.c)); }

//# causal each: n e seg scale:f offset:f frames:f rms:f
// the factor of the causal norm in place of the energies, an invocation a segment
let s = span(u.seg, i);
var sum = u.frames * u.rms * u.rms;
for (var f = 0u; f < s.y; f++) {
    sum += p[u.e + s.x + f].x;
    p[u.e + s.x + f] = vec4<f32>(u.scale * sqrt((u.frames + f32(f + 1u)) / sum) + u.offset);
}

//# clamp each: n x e c
p[u.x + i] = clamp(p[u.x + i] * p[u.e + i / u.c], vec4<f32>(-5.0), vec4<f32>(5.0));

//# blank each: n x seg own c m
// zero the first columns of the rows past the real ones
let row = i / u.m;
let s = span(u.seg, word(u.own, row));
if (row - s.x >= s.z) { p[u.x + row * u.c + i % u.m] = vec4<f32>(0.0); }

//# down each: n dst src w seg own seg_s c by
// dst[t] = Σ w[j] src[by t + j], the last row repeated
let row = i / u.c;
let g = word(u.own, row);
let s = span(u.seg_s, g);
var v = vec4<f32>(0.0);
for (var j = 0u; j < u.by; j++) {
    let k = w[u.w + j / 4u];
    v += k[j & 3u] * p[u.src + (s.x + min((row - span(u.seg, g).x) * u.by + j, s.y - 1u)) * u.c + i % u.c];
}
p[u.dst + i] = v;

//# cols each: n dst src c at sc m clear
let c = i % u.c;
if (c >= u.at && c < u.at + u.m) { p[u.dst + i] = p[u.src + (i / u.c) * u.sc + c - u.at]; }
else if (u.clear != 0u) { p[u.dst + i] = vec4<f32>(0.0); }

//# patch1 each: n x y seg_i seg_o own nf fo st sf pad
// 3×3 patches of [frame][bin] in time order, twelve lanes for nine values
let cell = i / 3u;
let row = cell / u.fo;
let g = word(u.own, row);
let top = span(u.seg_i, g).x + (row - span(u.seg_o, g).x) * u.st;
var v = vec4<f32>(0.0);
for (var q = 0u; q < 4u; q++) {
    let k = (i % 3u) * 4u + q;
    let b = (cell % u.fo) * u.sf + k % 3u;
    if (k < 9u && b >= u.pad && b < u.nf + u.pad) {
        let at = (top + k / 3u) * u.nf + b - u.pad;
        v[q] = p[u.x + at / 4u][at & 3u];
    }
}
p[u.y + i] = v;

//# patch each: n x y seg_i seg_o own ci nf fo st sf pad
// the same of [frame][bin][channel]
let k = i / u.ci % 9u;
let cell = i / (9u * u.ci);
let row = cell / u.fo;
let g = word(u.own, row);
let b = (cell % u.fo) * u.sf + k % 3u;
let f = span(u.seg_i, g).x + (row - span(u.seg_o, g).x) * u.st + k / 3u;
var v = vec4<f32>(0.0);
if (b >= u.pad && b < u.nf + u.pad) { v = p[u.x + (f * u.nf + b - u.pad) * u.ci + i % u.ci]; }
p[u.y + i] = v;

//# seven each: n x y w b seg own c nf
// the 7×7 convolution by channel, three frames and bins around
let ch = i % u.c;
let bin = i / u.c % u.nf;
let row = i / (u.c * u.nf);
let s = span(u.seg, word(u.own, row));
var v = w[u.b + ch];
for (var kt = max(s.x + 3u, row) - row; kt < min(7u, s.x + s.y + 3u - row); kt++) {
    for (var kf = max(3u, bin) - bin; kf < min(7u, u.nf + 3u - bin); kf++) {
        v += p[u.x + ((row + kt - 3u) * u.nf + bin + kf - 3u) * u.c + ch] * w[u.w + (kt * 7u + kf) * u.c + ch];
    }
}
p[u.y + i] = v;

//# input each: n dst src lang langs seg own seg_s c has
// the front end's rows, the last one repeated up to whole rows of the slowest stack, plus the language
let row = i / u.c;
let g = word(u.own, row);
let s = span(u.seg_s, g);
var v = p[u.src + (s.x + min(row - span(u.seg, g).x, s.y - 1u)) * u.c + i % u.c];
if (u.has != 0u) { v += w[u.lang + word(u.langs, g) * u.c + i % u.c]; }
p[u.dst + i] = v;

//# tile
// y[m][n] = Σ_k alpha x[m][k] w[n][k], a 64×64 tile a workgroup. Kinds:
// a product with a weight matrix; the scores of a map (queries by keys of a
// segment and head); a map applied to values, w[k][n].
struct Tile { x: u32, w: u32, y: u32, m0: u32, n0: u32, nb: u32, rows: u32, k: u32, sx: u32, sy: u32 }
fn tile_of(wid: vec3<u32>) -> Tile {
    if (KIND == 0u) { return Tile(u.x, u.w, u.y, wid.y * 64u, wid.x * 64u, u.nb, u.rows, u.k, u.cx, u.cy); }
    let job = vec4<u32>(t[u.jobs + wid.x]);
    let s = span(u.seg, job.x);
    let n4 = (s.y + 3u) / 4u;
    let map = (s.w * u.heads + wid.y * s.y * n4);
    if (KIND == 1u) { return Tile(u.x + s.x * u.cx + wid.y * u.share, u.w + s.x * u.cx + wid.y * u.share, u.y + map, job.y, job.z, s.y, 4u * n4, u.k, u.cx, n4); }
    return Tile(u.x + map, u.w + s.x * u.cy + wid.y * u.share, u.y + s.x * u.cy + wid.y * u.share, job.y, wid.z * 64u, s.y, 4u * u.share, s.y, n4, u.cy);
}
// four neighbouring k of row n (KIND < 2)
fn wrow(g: Tile, n: u32, k: u32) -> vec4<f32> {
    if (n >= g.rows || k >= g.k) { return vec4<f32>(0.0); }
    if (KIND == 1u) {
        // columns past the segment are masked by the softmax
        return p[g.w + min(n, g.nb - 1u) * u.cx + k / 4u];
    }
    return w[g.w + n * (u.k / 4u) + k / 4u];
}
// four neighbouring n of row k (KIND == 2)
fn wcol(g: Tile, k: u32, n: u32) -> vec4<f32> {
    if (n >= g.rows || k >= g.k) { return vec4<f32>(0.0); }
    return p[g.w + k * u.cy + n / 4u];
}
fn xrow(g: Tile, m: u32, k: u32) -> vec4<f32> {
    if (m >= g.nb || k >= g.k) { return vec4<f32>(0.0); }
    return p[g.x + m * g.sx + k / 4u];
}
fn put(g: Tile, m: u32, n: u32, v: vec4<f32>) {
    if (m < g.nb && n < g.rows) { p[g.y + m * g.sy + n / 4u] = v * u.alpha; }
}

//# cores
// Plain f32: a thread owns rows tm·4 … and 32 + tm·4 …, columns alike; K in
// steps of 16 staged k-major in workgroup memory.
var<workgroup> ta: array<vec4<f32>, 256>;
var<workgroup> tb: array<vec4<f32>, 256>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) id: u32) {
    let g = tile_of(wid);
    let tm = id / 8u;
    let tn = id % 8u;
    let bm = id / 4u;
    let bk = (id % 4u) * 4u;
    var c0a = vec4<f32>(); var c0b = vec4<f32>(); var c1a = vec4<f32>(); var c1b = vec4<f32>();
    var c2a = vec4<f32>(); var c2b = vec4<f32>(); var c3a = vec4<f32>(); var c3b = vec4<f32>();
    var c4a = vec4<f32>(); var c4b = vec4<f32>(); var c5a = vec4<f32>(); var c5b = vec4<f32>();
    var c6a = vec4<f32>(); var c6b = vec4<f32>(); var c7a = vec4<f32>(); var c7b = vec4<f32>();
    for (var k0 = 0u; k0 < g.k; k0 += 16u) {
        let r = g.m0 + bm * 4u;
        let q = g.n0 + bm * 4u;
        let k = k0 + bk;
        let a = transpose(mat4x4<f32>(xrow(g, r, k), xrow(g, r + 1u, k), xrow(g, r + 2u, k), xrow(g, r + 3u, k)));
        var b = mat4x4<f32>(vec4<f32>(), vec4<f32>(), vec4<f32>(), vec4<f32>());
        if (KIND == 2u) { b = mat4x4<f32>(wcol(g, k, q), wcol(g, k + 1u, q), wcol(g, k + 2u, q), wcol(g, k + 3u, q)); }
        else { b = transpose(mat4x4<f32>(wrow(g, q, k), wrow(g, q + 1u, k), wrow(g, q + 2u, k), wrow(g, q + 3u, k))); }
        ta[bk * 16u + bm] = a[0]; ta[(bk + 1u) * 16u + bm] = a[1]; ta[(bk + 2u) * 16u + bm] = a[2]; ta[(bk + 3u) * 16u + bm] = a[3];
        tb[bk * 16u + bm] = b[0]; tb[(bk + 1u) * 16u + bm] = b[1]; tb[(bk + 2u) * 16u + bm] = b[2]; tb[(bk + 3u) * 16u + bm] = b[3];
        workgroupBarrier();
        for (var j = 0u; j < 16u; j++) {
            let a0 = ta[j * 16u + tm]; let a1 = ta[j * 16u + 8u + tm];
            let b0 = tb[j * 16u + tn]; let b1 = tb[j * 16u + 8u + tn];
            c0a = fma(vec4<f32>(a0.x), b0, c0a); c0b = fma(vec4<f32>(a0.x), b1, c0b);
            c1a = fma(vec4<f32>(a0.y), b0, c1a); c1b = fma(vec4<f32>(a0.y), b1, c1b);
            c2a = fma(vec4<f32>(a0.z), b0, c2a); c2b = fma(vec4<f32>(a0.z), b1, c2b);
            c3a = fma(vec4<f32>(a0.w), b0, c3a); c3b = fma(vec4<f32>(a0.w), b1, c3b);
            c4a = fma(vec4<f32>(a1.x), b0, c4a); c4b = fma(vec4<f32>(a1.x), b1, c4b);
            c5a = fma(vec4<f32>(a1.y), b0, c5a); c5b = fma(vec4<f32>(a1.y), b1, c5b);
            c6a = fma(vec4<f32>(a1.z), b0, c6a); c6b = fma(vec4<f32>(a1.z), b1, c6b);
            c7a = fma(vec4<f32>(a1.w), b0, c7a); c7b = fma(vec4<f32>(a1.w), b1, c7b);
        }
        workgroupBarrier();
    }
    let m = g.m0 + tm * 4u;
    let n = g.n0 + tn * 4u;
    put(g, m, n, c0a); put(g, m, n + 32u, c0b); put(g, m + 1u, n, c1a); put(g, m + 1u, n + 32u, c1b);
    put(g, m + 2u, n, c2a); put(g, m + 2u, n + 32u, c2b); put(g, m + 3u, n, c3a); put(g, m + 3u, n + 32u, c3b);
    put(g, m + 32u, n, c4a); put(g, m + 32u, n + 32u, c4b); put(g, m + 33u, n, c5a); put(g, m + 33u, n + 32u, c5b);
    put(g, m + 34u, n, c6a); put(g, m + 34u, n + 32u, c6b); put(g, m + 35u, n, c7a); put(g, m + 35u, n + 32u, c7b);
}

//# units
// The matrix units: f16 operands, an f32 sum; four subgroups of 32, each a
// quarter of the tile's rows. The next 32 of K are staged behind the math.
var<workgroup> cm_a: array<f16, 4096>;
var<workgroup> cm_b: array<f16, 4096>;
var<workgroup> cm_c: array<f32, 4096>;
fn stage(g: Tile, half: u32, k0: u32, id: u32) {
    for (var i = id; i < 512u; i += 128u) {
        let k = (i % 8u) * 4u;
        let v = vec4<f16>(xrow(g, g.m0 + i / 8u, k0 + k));
        let at = half * 2048u + (i / 8u) * 32u + k;
        cm_a[at] = v.x; cm_a[at + 1u] = v.y; cm_a[at + 2u] = v.z; cm_a[at + 3u] = v.w;
        if (KIND == 2u) {
            // i: 32 of k by 16 vec4s of n
            let n = (i % 16u) * 4u;
            let c = vec4<f16>(wcol(g, k0 + i / 16u, g.n0 + n));
            let to = half * 2048u + n * 32u + i / 16u;
            cm_b[to] = c.x; cm_b[to + 32u] = c.y; cm_b[to + 64u] = c.z; cm_b[to + 96u] = c.w;
        } else {
            let c = vec4<f16>(wrow(g, g.n0 + i / 8u, k0 + k));
            cm_b[at] = c.x; cm_b[at + 1u] = c.y; cm_b[at + 2u] = c.z; cm_b[at + 3u] = c.w;
        }
    }
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) id: u32, @builtin(subgroup_id) sg: u32) {
    let g = tile_of(wid);
    var c0: coop_mat16x16<f32, C>;
    var c1: coop_mat16x16<f32, C>;
    var c2: coop_mat16x16<f32, C>;
    var c3: coop_mat16x16<f32, C>;
    stage(g, 0u, 0u, id);
    workgroupBarrier();
    var k0 = 0u;
    var half = 0u;
    loop {
        let next = k0 + 32u;
        if (next < g.k) { stage(g, half ^ 1u, next, id); }
        let ab = half * 2048u;
        {
            let a = coopLoadT<coop_mat16x16<f16, A>>(&cm_a[ab + sg * 512u], 32u);
            let b0 = coopLoad<coop_mat16x16<f16, B>>(&cm_b[ab], 32u);
            let b1 = coopLoad<coop_mat16x16<f16, B>>(&cm_b[ab + 512u], 32u);
            let b2 = coopLoad<coop_mat16x16<f16, B>>(&cm_b[ab + 1024u], 32u);
            let b3 = coopLoad<coop_mat16x16<f16, B>>(&cm_b[ab + 1536u], 32u);
            c0 = coopMultiplyAdd(a, b0, c0); c1 = coopMultiplyAdd(a, b1, c1);
            c2 = coopMultiplyAdd(a, b2, c2); c3 = coopMultiplyAdd(a, b3, c3);
        }
        {
            let a = coopLoadT<coop_mat16x16<f16, A>>(&cm_a[ab + sg * 512u + 16u], 32u);
            let b0 = coopLoad<coop_mat16x16<f16, B>>(&cm_b[ab + 16u], 32u);
            let b1 = coopLoad<coop_mat16x16<f16, B>>(&cm_b[ab + 528u], 32u);
            let b2 = coopLoad<coop_mat16x16<f16, B>>(&cm_b[ab + 1040u], 32u);
            let b3 = coopLoad<coop_mat16x16<f16, B>>(&cm_b[ab + 1552u], 32u);
            c0 = coopMultiplyAdd(a, b0, c0); c1 = coopMultiplyAdd(a, b1, c1);
            c2 = coopMultiplyAdd(a, b2, c2); c3 = coopMultiplyAdd(a, b3, c3);
        }
        workgroupBarrier();
        k0 = next;
        half = half ^ 1u;
        if (k0 >= g.k) { break; }
    }
    coopStoreT(c0, &cm_c[sg * 1024u], 64u);
    coopStoreT(c1, &cm_c[sg * 1024u + 16u], 64u);
    coopStoreT(c2, &cm_c[sg * 1024u + 32u], 64u);
    coopStoreT(c3, &cm_c[sg * 1024u + 48u], 64u);
    workgroupBarrier();
    for (var i = id; i < 1024u; i += 128u) {
        let m = i / 16u;
        let n = (i % 16u) * 4u;
        let at = m * 64u + n;
        put(g, g.m0 + m, g.n0 + n, vec4<f32>(cm_c[at], cm_c[at + 1u], cm_c[at + 2u], cm_c[at + 3u]));
    }
}
