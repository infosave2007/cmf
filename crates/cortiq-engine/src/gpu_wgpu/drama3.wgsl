// Drama 3's codebook tower on wgpu (`gpu_wgpu/drama3.rs`), one source for
// every kernel: each entry point names the bindings it uses. Base features
// only: no subgroups, no shader f16 (halves come out of words).

// A dispatch's own numbers.
struct P { rows: u32, cols: u32, slot: u32, flags: u32 };
// The frame's: position, stored rows, blocks of 256 of them; the rotary
// (sin, cos) pairs; the draw's numbers in `gpu_cuda/drama3.cu`'s order.
struct F { pos: u32, n: u32, blocks: u32, pad: u32, rope: array<vec4<f32>, 64>, draw: array<vec4<f32>, 9> };
// The stack's: heads, K/V heads, rotary pairs; the attention's scale, eps.
struct G { nh: u32, nkv: u32, pairs: u32, pad: u32, scale: f32, eps: f32, pad1: f32, pad2: f32 };

fn half2(v: u32) -> vec2<f32> { return unpack2x16float(v); }

//--mv8
// y = W x of a q8_2f matrix: `[int8 rows*cols][f16 row][f16 col]`. With flags
// 1 x is silu(x) * x2. 64 rows a group, 16 threads a row, 2048 columns a turn.
@group(0) @binding(0) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> x2: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> xs: array<vec4<f32>, 512>;
var<workgroup> part: array<vec4<f32>, 256>;

fn word(i: u32) -> u32 { return w[i >> 2u][i & 3u]; }
fn u4(v: u32) -> vec4<f32> { return vec4<f32>(unpack4xI8(v)); }
fn run(r: u32, c0: u32, lane: u32) -> f32 {
  if (r >= p.rows) { return 0.0; }
  let at = (r * p.cols + c0) >> 4u;
  let end = min(128u, (p.cols - c0) >> 4u);
  var s = 0.0;
  for (var j = lane; j < end; j = j + 16u) {
    let v = w[at + j];
    let k = j * 4u;
    s = s + dot(u4(v.x), xs[k]) + dot(u4(v.y), xs[k + 1u]) + dot(u4(v.z), xs[k + 2u]) + dot(u4(v.w), xs[k + 3u]);
  }
  return s;
}

@compute @workgroup_size(256)
fn d3_mv8(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  let lane = l & 15u;
  let row = g.x * 64u + (l >> 4u);
  let scales = p.rows * (p.cols >> 2u);
  let cols4 = p.cols >> 2u;
  var s = vec4<f32>(0.0);
  for (var c0 = 0u; c0 < p.cols; c0 = c0 + 2048u) {
    for (var i = l; i < 512u; i = i + 256u) {
      let j = (c0 >> 2u) + i;
      if (j < cols4) {
        let at = scales + (p.rows >> 1u) + j * 2u;
        var v = x[j];
        if (p.flags == 1u) { v = v / (1.0 + exp(-v)) * x2[j]; }
        xs[i] = v * vec4<f32>(half2(word(at)), half2(word(at + 1u)));
      }
    }
    workgroupBarrier();
    s = s + vec4<f32>(run(row, c0, lane), run(row + 16u, c0, lane), run(row + 32u, c0, lane), run(row + 48u, c0, lane));
    workgroupBarrier();
  }
  part[l] = s;
  workgroupBarrier();
  if (lane != 0u) { return; }
  for (var i = 1u; i < 16u; i = i + 1u) { s = s + part[l + i]; }
  for (var k = 0u; k < 4u; k = k + 1u) {
    let r = row + k * 16u;
    if (r < p.rows) { y[r] = s[k] * half2(word(scales + (r >> 1u)))[r & 1u]; }
  }
}

//--mv16
// y = W x of an f16 matrix, with flags 1 `+ add`, with 2 `+` the row of
// `table` that codes[slot] names.
@group(0) @binding(0) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> add: array<f32>;
@group(0) @binding(3) var<storage, read> table: array<u32>;
@group(0) @binding(4) var<storage, read> codes: array<i32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
var<workgroup> xs: array<vec4<f32>, 512>;
var<workgroup> part: array<vec4<f32>, 256>;

fn run(r: u32, lane: u32) -> f32 {
  if (r >= p.rows) { return 0.0; }
  let at = r * (p.cols >> 3u);
  var s = 0.0;
  for (var j = lane; j < (p.cols >> 3u); j = j + 16u) {
    let v = w[at + j];
    s = s + dot(vec4<f32>(half2(v.x), half2(v.y)), xs[2u * j]) + dot(vec4<f32>(half2(v.z), half2(v.w)), xs[2u * j + 1u]);
  }
  return s;
}

@compute @workgroup_size(256)
fn d3_mv16(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  let lane = l & 15u;
  let row = g.x * 64u + (l >> 4u);
  for (var i = l; i < (p.cols >> 2u); i = i + 256u) { xs[i] = x[i]; }
  workgroupBarrier();
  var s = vec4<f32>(run(row, lane), run(row + 16u, lane), run(row + 32u, lane), run(row + 48u, lane));
  part[l] = s;
  workgroupBarrier();
  if (lane != 0u) { return; }
  for (var i = 1u; i < 16u; i = i + 1u) { s = s + part[l + i]; }
  for (var k = 0u; k < 4u; k = k + 1u) {
    let r = row + k * 16u;
    if (r >= p.rows) { continue; }
    var v = s[k];
    if (p.flags == 1u) { v = v + add[r]; }
    if (p.flags == 2u) {
      let i = u32(max(codes[p.slot], 0)) * p.rows + r;
      v = v + half2(table[i >> 1u])[i & 1u];
    }
    y[r] = v;
  }
}

//--norm
// flags 1: h = h + d first; then y = rms(h) * w. One group.
@group(0) @binding(0) var<storage, read_write> h: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> d: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<uniform> k: G;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn d3_norm(@builtin(local_invocation_index) l: u32) {
  let n = p.cols >> 2u;
  var s = 0.0;
  for (var i = l; i < n; i = i + 256u) {
    var v = h[i];
    if (p.flags == 1u) { v = v + d[i]; h[i] = v; }
    s = s + dot(v, v);
  }
  red[l] = s;
  workgroupBarrier();
  if (l < 16u) {
    for (var i = 1u; i < 16u; i = i + 1u) { s = s + red[l + i * 16u]; }
    red[l] = s;
  }
  workgroupBarrier();
  s = 0.0;
  for (var i = 0u; i < 16u; i = i + 1u) { s = s + red[i]; }
  let r = inverseSqrt(s / f32(p.cols) + k.eps);
  for (var i = l; i < n; i = i + 256u) { y[i] = h[i] * r * w[i]; }
}

//--first
// y = the main token's row and the sum of the frame's other codes (they are
// normed by `d3_norm`).
@group(0) @binding(0) var<storage, read> table: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> codes: array<i32>;
@group(0) @binding(2) var<storage, read> own: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: P;

@compute @workgroup_size(256)
fn d3_first(@builtin(local_invocation_index) l: u32) {
  let n = p.cols >> 2u;
  let at = u32(max(codes[0], 0)) * n;
  for (var i = l; i < n; i = i + 256u) {
    let v = table[at + i];
    y[i] = vec4<f32>(half2(v.x), half2(v.y)) + own[i];
  }
}

//--qk
// A head a group, 256 wide: the first nh turn `[q; gate]` rows into normed
// and rotated queries, the next nkv write their K and V rows.
@group(0) @binding(0) var<storage, read> qr: array<f32>;
@group(0) @binding(1) var<storage, read> kr: array<f32>;
@group(0) @binding(2) var<storage, read> vr: array<f32>;
@group(0) @binding(3) var<storage, read> qn: array<f32>;
@group(0) @binding(4) var<storage, read> kn: array<f32>;
@group(0) @binding(5) var<storage, read_write> q: array<f32>;
@group(0) @binding(6) var<storage, read_write> kc: array<u32>;
@group(0) @binding(7) var<storage, read_write> vc: array<u32>;
@group(0) @binding(8) var<uniform> f: F;
@group(0) @binding(9) var<uniform> k: G;
var<workgroup> a: array<f32, 256>;
var<workgroup> b: array<f32, 256>;

@compute @workgroup_size(256)
fn d3_qk(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  let key = g.x >= k.nh;
  let head = select(g.x, g.x - k.nh, key);
  var v: f32;
  if (key) { v = kr[head * 256u + l]; } else { v = qr[head * 512u + l]; }
  b[l] = v * v;
  workgroupBarrier();
  if (l < 16u) {
    var s = 0.0;
    for (var i = 0u; i < 16u; i = i + 1u) { s = s + b[l + i * 16u]; }
    a[l] = s;
  }
  workgroupBarrier();
  var s = 0.0;
  for (var i = 0u; i < 16u; i = i + 1u) { s = s + a[i]; }
  workgroupBarrier();
  v = v * inverseSqrt(s / 256.0 + k.eps);
  if (key) { v = v * kn[l]; } else { v = v * qn[l]; }
  a[l] = v;
  workgroupBarrier();
  if (l < 2u * k.pairs) {
    let i = l % k.pairs;
    let t = f.rope[i >> 1u];
    let sc = select(t.zw, t.xy, (i & 1u) == 0u);
    let x0 = a[i];
    let x1 = a[i + k.pairs];
    v = select(x0 * sc.x + x1 * sc.y, x0 * sc.y - x1 * sc.x, l < k.pairs);
  }
  if (!key) {
    q[head * 256u + l] = v;
    return;
  }
  b[l] = v;
  workgroupBarrier();
  if (l < 128u) {
    let at = (f.pos * k.nkv + head) * 128u + l;
    kc[at] = pack2x16float(vec2<f32>(b[2u * l], b[2u * l + 1u]));
    vc[at] = pack2x16float(vec2<f32>(vr[head * 256u + 2u * l], vr[head * 256u + 2u * l + 1u]));
  }
}

//--attend
// Head g.x over the 256 rows of block g.y: the sum of exp(s - m) V, m and
// the sum of exp(s - m).
@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> kc: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> vc: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> f: F;
@group(0) @binding(5) var<uniform> k: G;
var<workgroup> qs: array<vec4<f32>, 64>;
var<workgroup> e: array<f32, 256>;
var<workgroup> red: array<f32, 16>;
var<workgroup> ac: array<vec4<f32>, 256>;

@compute @workgroup_size(256)
fn d3_attend(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  let kv = g.x / (k.nh / k.nkv);
  let row0 = g.y * 256u;
  let row = row0 + l;
  if (l < 64u) { qs[l] = q[g.x * 64u + l] * k.scale; }
  workgroupBarrier();
  var s = -3.0e38;
  if (row < f.n) {
    s = 0.0;
    let at = (row * k.nkv + kv) * 64u;
    for (var i = 0u; i < 64u; i = i + 1u) {
      let v = kc[at + i];
      s = s + dot(qs[i], vec4<f32>(half2(v.x), half2(v.y)));
    }
  }
  e[l] = s;
  workgroupBarrier();
  var m = -3.0e38;
  if (l < 16u) {
    for (var i = 0u; i < 16u; i = i + 1u) { m = max(m, e[l + i * 16u]); }
    red[l] = m;
  }
  workgroupBarrier();
  m = red[0];
  for (var i = 1u; i < 16u; i = i + 1u) { m = max(m, red[i]); }
  workgroupBarrier();
  e[l] = select(0.0, exp(s - m), row < f.n);
  workgroupBarrier();
  let d = l & 63u;
  let r0 = l & 192u;
  var acc = vec4<f32>(0.0);
  let rows = min(64u, max(f.n, row0 + r0) - (row0 + r0));
  for (var t = 0u; t < rows; t = t + 1u) {
    let v = vc[((row0 + r0 + t) * k.nkv + kv) * 64u + d];
    acc = acc + e[r0 + t] * vec4<f32>(half2(v.x), half2(v.y));
  }
  ac[l] = acc;
  if (l < 16u) {
    var z = 0.0;
    for (var i = 0u; i < 16u; i = i + 1u) { z = z + e[l + i * 16u]; }
    red[l] = z;
  }
  workgroupBarrier();
  let at = (g.x * f.blocks + g.y) * 65u;
  if (l < 64u) { out[at + l] = ac[l] + ac[l + 64u] + ac[l + 128u] + ac[l + 192u]; }
  if (l == 64u) {
    var z = 0.0;
    for (var i = 0u; i < 16u; i = i + 1u) { z = z + red[i]; }
    out[at + 64u] = vec4<f32>(m, z, 0.0, 0.0);
  }
}

//--join
// Head g.x's blocks into one softmax, times the sigmoid of its gate.
@group(0) @binding(0) var<storage, read> part: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> f: F;

@compute @workgroup_size(64)
fn d3_join(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  let at = g.x * f.blocks * 65u;
  var m = -3.0e38;
  for (var b = 0u; b < f.blocks; b = b + 1u) { m = max(m, part[at + b * 65u + 64u].x); }
  var s = vec4<f32>(0.0);
  var z = 0.0;
  for (var b = 0u; b < f.blocks; b = b + 1u) {
    let t = part[at + b * 65u + 64u];
    let e = exp(t.x - m);
    s = s + e * part[at + b * 65u + l];
    z = z + e * t.y;
  }
  y[g.x * 64u + l] = s / z / (1.0 + exp(-qr[g.x * 128u + 64u + l]));
}

//--pick
// A draw from `logits` into codes[slot], as `gpu_cuda/drama3.cu`'s `d3_pick`:
// slot 0 is the main token, whose index 0 is the end of speech (code -1), and
// a semantic code of the last frames is drawn again. One group.
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> codes: array<i32>;
@group(0) @binding(2) var<uniform> p: P;
@group(0) @binding(3) var<uniform> f: F;
var<workgroup> cnt: array<atomic<u32>, 33>;
var<workgroup> mass: array<atomic<u32>, 64>;
var<workgroup> kept_mass: atomic<u32>;
var<workgroup> found: atomic<u32>;
var<workgroup> v: array<f32, 64>;
var<workgroup> id: array<u32, 64>;
var<workgroup> vs: array<f32, 64>;
var<workgroup> ids: array<u32, 64>;
var<workgroup> red: array<vec2<f32>, 256>;

fn num(i: u32) -> f32 { return f.draw[i >> 2u][i & 3u]; }
fn order(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  return select(b | 0x80000000u, ~b, (b >> 31u) == 1u);
}
// from the sorted candidates, those whose cumulated probability passes top_p
// left out, but for the first
fn draw(m: u32, total: f32, at: u32, u: f32, k: u32) -> u32 {
  let t = max(num(at), 1e-5);
  let n = min(k, m);
  var cum = 0.0;
  var mass = 0.0;
  var kept = 0u;
  for (; kept < n; kept = kept + 1u) {
    let e = exp((vs[kept] - vs[0]) / t);
    cum = cum + e / total;
    if (kept > 0u && cum > num(at + 1u)) { break; }
    mass = mass + e;
  }
  var r = u * mass;
  for (var i = 0u; i < kept; i = i + 1u) {
    r = r - exp((vs[i] - vs[0]) / t);
    if (r < 0.0) { return ids[i]; }
  }
  return ids[kept - 1u];
}

// The draw without a top_k: the candidates may be all of them, so nothing is
// sorted. Probabilities as 30-bit fractions; the greatest key above which (it
// taken in) more than `over` of them lies, a bit at a time, those of keys up
// to `low` left out.
fn weight(x: f32, top: f32, t: f32, total: f32) -> u32 { return u32(exp((x - top) / t) / total * 1073741824.0); }
fn reach(l: u32, n: u32, base: u32, top: f32, t: f32, total: f32, low: u32, over: u32) -> u32 {
  var key = 0u;
  for (var bit = 0u; bit < 32u; bit = bit + 1u) {
    let mid = key | (0x80000000u >> bit);
    var s = 0u;
    for (var i = l; i < n; i = i + 256u) {
      let k = order(logits[i]);
      if (k >= mid && k > low) { s = s + weight(logits[i], top, t, total); }
    }
    atomicAdd(&mass[base + bit], s);
    workgroupBarrier();
    if (atomicLoad(&mass[base + bit]) > over) { key = mid; }
    workgroupBarrier();
  }
  return key;
}

@compute @workgroup_size(256)
fn d3_pick(@builtin(local_invocation_index) l: u32) {
  let n = p.rows;
  let main = p.slot == 0u;
  // (the main token's own top_k, 0 for none; the others share one)
  let cap = select(u32(num(18u)), u32(num(33u)), main);
  let want = min(min(max(cap, select(1u, u32(num(21u)), main)), 64u), n);
  if (l < 64u) { atomicStore(&mass[l], 0u); }
  if (l < 33u) { atomicStore(&cnt[l], 0u); }
  if (l == 0u) {
    atomicStore(&kept_mass, 0u);
    atomicStore(&found, 0xffffffffu);
  }
  workgroupBarrier();
  var t = 0u;
  for (var bit = 0u; bit < 32u; bit = bit + 1u) {
    let mid = t | (0x80000000u >> bit);
    var c = 0u;
    for (var i = l; i < n; i = i + 256u) { c = c + select(0u, 1u, order(logits[i]) >= mid); }
    atomicAdd(&cnt[bit], c);
    workgroupBarrier();
    if (atomicLoad(&cnt[bit]) >= want) { t = mid; }
    workgroupBarrier();
  }
  for (var i = l; i < n; i = i + 256u) {
    if (order(logits[i]) >= t) {
      let at = atomicAdd(&cnt[32], 1u);
      if (at < 64u) { v[at] = logits[i]; id[at] = i; }
    }
  }
  workgroupBarrier();
  let m = min(atomicLoad(&cnt[32]), 64u);
  if (l < m) {
    var rank = 0u;
    for (var j = 0u; j < m; j = j + 1u) { rank = rank + select(0u, 1u, v[j] > v[l] || (v[j] == v[l] && id[j] < id[l])); }
    vs[rank] = v[l];
    ids[rank] = id[l];
  }
  workgroupBarrier();
  let top = vs[0];
  let ts = max(vec2<f32>(num(16u), num(19u)), vec2<f32>(1e-5));
  var s = vec2<f32>(0.0);
  for (var i = l; i < n; i = i + 256u) { s = s + exp(vec2<f32>(logits[i] - top) / ts); }
  red[l] = s;
  workgroupBarrier();
  if (l < 16u) {
    for (var i = 1u; i < 16u; i = i + 1u) { s = s + red[l + i * 16u]; }
    red[l] = s;
  }
  workgroupBarrier();
  s = red[0];
  for (var i = 1u; i < 16u; i = i + 1u) { s = s + red[i]; }
  workgroupBarrier();
  if (!main) {
    if (l == 0u) { codes[p.slot] = i32(draw(m, s.x, 16u, num(23u + p.slot), cap)); }
    return;
  }
  var c = 0u;
  if (cap == 0u) {
    // the keys whose cumulated probability stays within top_p, or the first
    let lim = u32(min(num(17u), 1.0) * 1073741824.0);
    let low = min(reach(l, n, 0u, top, ts.x, s.x, 0u, lim), order(top) - 1u);
    var own = 0u;
    for (var i = l; i < n; i = i + 256u) {
      if (order(logits[i]) > low) { own = own + weight(logits[i], top, ts.x, s.x); }
    }
    atomicAdd(&kept_mass, own);
    workgroupBarrier();
    let r = u32(num(22u) * f32(atomicLoad(&kept_mass)));
    let key = max(reach(l, n, 32u, top, ts.x, s.x, low, r), low + 1u);
    for (var i = l; i < n; i = i + 256u) {
      if (order(logits[i]) == key) { atomicMin(&found, i); }
    }
    workgroupBarrier();
    c = atomicLoad(&found);
  }
  if (l != 0u) { return; }
  if (cap != 0u) { c = draw(m, s.x, 16u, num(22u), cap); }
  var again = false;
  for (var i = 0u; i < 16u; i = i + 1u) { again = again || (c != 0u && num(i) == f32(c)); }
  if (again) { c = draw(m, s.y, 19u, num(23u), u32(num(21u))); }
  codes[0] = i32(c) - 1;
}
