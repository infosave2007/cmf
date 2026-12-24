//! Hy4-flash's sparse layers on the wgpu graphs past the positions they read
//! whole (`hy4::select_groups` / `pool_group`; the CUDA kernels are
//! `gpu_cuda/hy4_rows.cu`). Every position adds its normed latent with its
//! rotated key, and its normed token key, to the layer's caches; every
//! `ratio` positions make a group whose key is the gate-softmax mixture of
//! their token keys, normed and turned at the group's first place. A row
//! scores the complete groups before its own, reads the `keep` best (ties to
//! the lower group) and its own up to itself, and attends over those
//! positions in the absorbed form: the query through kv_b's key part into
//! the latent space, the softmax with the head's sink, the mixture back
//! through kv_b's value part. Every kernel takes the rows of a prompt chunk.

use super::*;
use std::sync::{Arc, Mutex, OnceLock};

const SRC: &str = r#"
struct P { lora: u32, rope: u32, id: u32, ih: u32, ratio: u32, pos: u32, keep: u32, scs: u32,
           nh: u32, nope: u32, vd: u32, hidden: u32, g0: u32, pad: u32, scale: f32, eps: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> lin: array<f32>;
@group(0) @binding(2) var<storage, read> kva: array<f32>;
@group(0) @binding(3) var<storage, read> tab: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> tk: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> tkn: array<f32>;
@group(0) @binding(7) var<storage, read_write> lat: array<f32>;
@group(0) @binding(8) var<storage, read_write> tks: array<f32>;
@group(0) @binding(9) var<storage, read> kvp: array<f32>;
@group(0) @binding(10) var<storage, read> kgp: array<f32>;
@group(0) @binding(11) var<storage, read> kn: array<f32>;
@group(0) @binding(12) var<storage, read> ape: array<f32>;
@group(0) @binding(13) var<storage, read_write> gk: array<f32>;
@group(0) @binding(14) var<storage, read> iq: array<f32>;
@group(0) @binding(15) var<storage, read> hw: array<vec4<f32>>;
@group(0) @binding(16) var<storage, read_write> iqr: array<f32>;
@group(0) @binding(17) var<storage, read_write> hwv: array<f32>;
@group(0) @binding(18) var<storage, read> iqv: array<vec4<f32>>;
@group(0) @binding(19) var<storage, read> gkv: array<vec4<f32>>;
@group(0) @binding(20) var<storage, read_write> sc: array<f32>;
@group(0) @binding(21) var<storage, read_write> sel: array<u32>;
@group(0) @binding(22) var<storage, read> q: array<f32>;
@group(0) @binding(23) var<storage, read> wkv: array<f32>;
@group(0) @binding(24) var<storage, read_write> ql: array<f32>;
@group(0) @binding(25) var<storage, read> qlv: array<vec4<f32>>;
@group(0) @binding(26) var<storage, read> latv: array<vec4<f32>>;
@group(0) @binding(27) var<storage, read> sink: array<f32>;
@group(0) @binding(28) var<storage, read_write> ol: array<vec4<f32>>;
@group(0) @binding(29) var<storage, read> wkvv: array<vec4<f32>>;
@group(0) @binding(30) var<storage, read_write> outv: array<f32>;

var<workgroup> red: array<f32, 256>;
var<workgroup> redu: array<u32, 256>;
var<workgroup> row: array<f32, 512>;
var<workgroup> prob: array<f32, 2048>;
var<workgroup> mix4: array<vec4<f32>, 256>;

fn sum256(t: u32, v: f32) -> f32 {
    red[t] = v;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (t < st) { red[t] = red[t] + red[t + st]; }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn sumu256(t: u32, v: u32) -> u32 {
    redu[t] = v;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (t < st) { redu[t] = redu[t] + redu[t + st]; }
        workgroupBarrier();
    }
    let r = redu[0];
    workgroupBarrier();
    return r;
}

// the sum of `v` over the threads up to and with `t`
fn scan256(t: u32, v: u32) -> u32 {
    redu[t] = v;
    workgroupBarrier();
    for (var o = 1u; o < 256u; o = o << 1u) {
        var a = 0u;
        if (t >= o) { a = redu[t - o]; }
        workgroupBarrier();
        redu[t] = redu[t] + a;
        workgroupBarrier();
    }
    let r = redu[t];
    workgroupBarrier();
    return r;
}

// a workgroup a row: its normed latent, its rotated key and its token key
@compute @workgroup_size(256)
fn hx_put(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let r = w.x;
    let wd = p.lora + p.rope;
    let at = (p.pos + r) * wd;
    for (var l = t; l < p.lora; l = l + 256u) { lat[at + l] = lin[r * p.lora + l]; }
    let hf = p.rope / 2u;
    let kb = r * wd + p.lora;
    for (var i = t; i < hf; i = i + 256u) {
        let a = kva[kb + i];
        let b = kva[kb + hf + i];
        let s = tab[r * hf + i];
        lat[at + p.lora + i] = a * s.y - b * s.x;
        lat[at + p.lora + hf + i] = b * s.y + a * s.x;
    }
    let h4 = p.hidden / 4u;
    var s2 = 0.0;
    for (var d = t; d < p.id; d = d + 256u) {
        var a = 0.0;
        for (var e = 0u; e < h4; e = e + 1u) { a = a + dot(tk[d * h4 + e], x[r * h4 + e]); }
        row[d] = a;
        s2 = s2 + a * a;
    }
    let inv = 1.0 / sqrt(sum256(t, s2) / f32(p.id) + p.eps);
    for (var d = t; d < p.id; d = d + 256u) { tks[(p.pos + r) * p.id + d] = row[d] * inv * tkn[d]; }
}

// a workgroup a group g0 + j, its table row j
@compute @workgroup_size(256)
fn hx_pool(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let g = p.g0 + w.x;
    var s2 = 0.0;
    for (var d = t; d < p.id; d = d + 256u) {
        var v: array<f32, 8>;
        var c: array<f32, 8>;
        var mx = -3.0e38;
        for (var s = 0u; s < p.ratio; s = s + 1u) {
            let kb = (g * p.ratio + s) * p.id;
            var a = 0.0;
            var b = ape[s * p.id + d];
            for (var e = 0u; e < p.id; e = e + 1u) {
                a = a + kvp[d * p.id + e] * tks[kb + e];
                b = b + kgp[d * p.id + e] * tks[kb + e];
            }
            v[s] = a;
            c[s] = b;
            mx = max(mx, b);
        }
        var z = 0.0;
        var y = 0.0;
        for (var s = 0u; s < p.ratio; s = s + 1u) {
            let e = exp(c[s] - mx);
            z = z + e;
            y = y + e * v[s];
        }
        y = y / z;
        row[d] = y;
        s2 = s2 + y * y;
    }
    let inv = 1.0 / sqrt(sum256(t, s2) / f32(p.id) + p.eps);
    let n0 = p.id - p.rope;
    let hf = p.rope / 2u;
    for (var d = t; d < n0; d = d + 256u) { gk[g * p.id + d] = row[d] * inv * kn[d]; }
    for (var i = t; i < hf; i = i + 256u) {
        let a = row[n0 + i] * inv * kn[n0 + i];
        let b = row[n0 + hf + i] * inv * kn[n0 + hf + i];
        let s = tab[w.x * hf + i];
        gk[g * p.id + n0 + i] = a * s.y - b * s.x;
        gk[g * p.id + n0 + hf + i] = b * s.y + a * s.x;
    }
}

// a workgroup a row: its index query turned at its place, its head weights
@compute @workgroup_size(256)
fn hx_iq(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let r = w.x;
    let n = p.ih * p.id;
    let n0 = p.id - p.rope;
    let hf = p.rope / 2u;
    for (var e = t; e < n; e = e + 256u) {
        let c = e % p.id;
        let at = r * n + e;
        if (c < n0) { iqr[at] = iq[at]; continue; }
        let i = c - n0;
        if (i < hf) {
            let s = tab[r * hf + i];
            iqr[at] = iq[at] * s.y - iq[at + hf] * s.x;
        } else {
            let s = tab[r * hf + i - hf];
            iqr[at] = iq[at] * s.y + iq[at - hf] * s.x;
        }
    }
    let h4 = p.hidden / 4u;
    let scl = 1.0 / sqrt(f32(p.ih) * f32(p.id));
    for (var h = t; h < p.ih; h = h + 256u) {
        var a = 0.0;
        for (var e = 0u; e < h4; e = e + 1u) { a = a + dot(hw[h * h4 + e], x[r * h4 + e]); }
        hwv[r * p.ih + h] = a * scl;
    }
}

// a thread a (group, row): the score of a complete group before the row's own
@compute @workgroup_size(256)
fn hx_score(@builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    let r = w.y;
    if (g.x >= (p.pos + r) / p.ratio) { return; }
    let d4 = p.id / 4u;
    let kb = g.x * d4;
    var s = 0.0;
    for (var h = 0u; h < p.ih; h = h + 1u) {
        let qb = (r * p.ih + h) * d4;
        var a = 0.0;
        for (var e = 0u; e < d4; e = e + 1u) { a = a + dot(iqv[qb + e], gkv[kb + e]); }
        s = s + hwv[r * p.ih + h] * max(a, 0.0);
    }
    sc[r * p.scs + g.x] = s;
}

fn okey(f: f32) -> u32 {
    let b = bitcast<u32>(f);
    return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

// a workgroup a row: the positions of its groups in order, then its own
// group's up to itself, then (at the end of its stretch) their count
@compute @workgroup_size(256)
fn hx_select(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let r = w.x;
    let sb = r * p.scs;
    let cand = (p.keep + 1u) * p.ratio;
    let ob = r * (cand + 1u);
    let npos = p.pos + r + 1u;
    let np = (npos - 1u) / p.ratio;
    let keep = p.keep;
    let all = np <= keep;
    var th = 0u;
    var need = keep;
    if (!all) {
        var lo = 0u;
        var hi = 0xFFFFFFFFu;
        loop {
            if (lo >= hi) { break; }
            let mid = lo + ((hi - lo) >> 1u) + 1u;
            var c = 0u;
            for (var g = t; g < np; g = g + 256u) { c = c + select(0u, 1u, okey(sc[sb + g]) >= mid); }
            if (sumu256(t, c) >= keep) { lo = mid; } else { hi = mid - 1u; }
        }
        th = lo;
        var c = 0u;
        for (var g = t; g < np; g = g + 256u) { c = c + select(0u, 1u, okey(sc[sb + g]) > th); }
        need = keep - sumu256(t, c);
    }
    let per = (np + 255u) / 256u;
    let a = t * per;
    let b = min(np, a + per);
    var gt = 0u;
    var eq = 0u;
    for (var g = a; g < b; g = g + 1u) {
        if (all) { gt = gt + 1u; continue; }
        let k = okey(sc[sb + g]);
        gt = gt + select(0u, 1u, k > th);
        eq = eq + select(0u, 1u, k == th);
    }
    let eq_before = scan256(t, eq) - eq;
    var take_eq = 0u;
    if (need > eq_before) { take_eq = min(eq, need - eq_before); }
    let mine = gt + take_eq;
    let upto = scan256(t, mine);
    var at = ob + (upto - mine) * p.ratio;
    var seen = eq_before;
    for (var g = a; g < b; g = g + 1u) {
        var take = all;
        if (!all) {
            let k = okey(sc[sb + g]);
            if (k > th) { take = true; } else if (k == th) { take = seen < need; seen = seen + 1u; }
        }
        if (take) {
            for (var j = 0u; j < p.ratio; j = j + 1u) { sel[at + j] = g * p.ratio + j; }
            at = at + p.ratio;
        }
    }
    let chosen = min(np, keep) * p.ratio;
    let tail0 = np * p.ratio;
    for (var g = tail0 + t; g < npos; g = g + 256u) { sel[ob + chosen + g - tail0] = g; }
    if (t == 0u) { sel[ob + cand] = chosen + npos - tail0; }
}

// a thread a channel of a (row, head): the query in the caches' coordinates,
// the scale in it
@compute @workgroup_size(256)
fn hx_qlat(@builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    let wd = p.lora + p.rope;
    let l = g.x;
    if (l >= wd) { return; }
    let r = w.y / p.nh;
    let h = w.y % p.nh;
    let qb = w.y * (p.rope + p.nope);
    var a = 0.0;
    if (l < p.lora) {
        let wb = h * (p.nope + p.vd) * p.lora + l;
        for (var d = 0u; d < p.nope; d = d + 1u) { a = a + q[qb + p.rope + d] * wkv[wb + d * p.lora]; }
    } else {
        let hf = p.rope / 2u;
        let i = l - p.lora;
        if (i < hf) {
            let s = tab[r * hf + i];
            a = q[qb + i] * s.y - q[qb + hf + i] * s.x;
        } else {
            let s = tab[r * hf + i - hf];
            a = q[qb + i] * s.y + q[qb + i - hf] * s.x;
        }
    }
    ql[w.y * wd + l] = a * p.scale;
}

// a workgroup a (row, head): the scores over the row's positions, the
// softmax with the sink, the latents' mixture
@compute @workgroup_size(256)
fn hx_attn(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    let r = w.x / p.nh;
    let h = w.x % p.nh;
    let cand = (p.keep + 1u) * p.ratio;
    let sb = r * (cand + 1u);
    let ns = sel[sb + cand];
    let w4 = (p.lora + p.rope) / 4u;
    let qb = w.x * w4;
    let sk = sink[h];
    var mx = sk;
    for (var j = t; j < ns; j = j + 256u) {
        let kb = sel[sb + j] * w4;
        var a = 0.0;
        for (var e = 0u; e < w4; e = e + 1u) { a = a + dot(qlv[qb + e], latv[kb + e]); }
        prob[j] = a;
        mx = max(mx, a);
    }
    red[t] = mx;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (t < st) { red[t] = max(red[t], red[t + st]); }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();
    var z = 0.0;
    for (var j = t; j < ns; j = j + 256u) {
        let e = exp(prob[j] - m);
        prob[j] = e;
        z = z + e;
    }
    let iz = 1.0 / (sum256(t, z) + exp(sk - m));
    let c4 = p.lora / 4u;
    let parts = 256u / c4;
    let c = t % c4;
    let part = t / c4;
    var acc = vec4<f32>(0.0);
    if (part < parts) {
        for (var j = part; j < ns; j = j + parts) { acc = acc + prob[j] * latv[sel[sb + j] * w4 + c]; }
    }
    mix4[t] = acc;
    workgroupBarrier();
    if (part == 0u) {
        for (var o = 1u; o < parts; o = o + 1u) { acc = acc + mix4[t + o * c4]; }
        ol[w.x * c4 + c] = acc * iz;
    }
}

// a thread an output channel of a row: kv_b's value part over its head's mixture
@compute @workgroup_size(256)
fn hx_out(@builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
    let o = g.x;
    if (o >= p.nh * p.vd) { return; }
    let h = o / p.vd;
    let c4 = p.lora / 4u;
    let wb = (h * (p.nope + p.vd) + p.nope + o % p.vd) * c4;
    let lb = (w.y * p.nh + h) * c4;
    var a = 0.0;
    for (var l = 0u; l < c4; l = l + 1u) { a = a + dot(wkvv[wb + l], ol_r[lb + l]); }
    outv[w.y * p.nh * p.vd + o] = a;
}
@group(0) @binding(31) var<storage, read> ol_r: array<vec4<f32>>;
"#;

struct Pipes {
    put: wgpu::ComputePipeline,
    pool: wgpu::ComputePipeline,
    iq: wgpu::ComputePipeline,
    score: wgpu::ComputePipeline,
    select: wgpu::ComputePipeline,
    qlat: wgpu::ComputePipeline,
    attn: wgpu::ComputePipeline,
    out: wgpu::ComputePipeline,
}

static PIPES: crate::gpu_wgpu::PerDev<Option<Pipes>> = crate::gpu_wgpu::PerDev::new();

fn pipes(c: &Ctx) -> Option<&'static Pipes> {
    PIPES
        .get(c, || {
            let l = c.device.limits();
            // the probabilities, a row of vec4, two of f32 and one of u32
            if l.max_storage_buffers_per_shader_stage < 9 || l.max_compute_workgroup_storage_size < 16_384 {
                return None;
            }
            let sc = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let m = c.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hy-ix"), source: wgpu::ShaderSource::Wgsl(SRC.into()) });
            let mk = |e: &str| {
                c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(e),
                    layout: None,
                    module: &m,
                    entry_point: Some(e),
                    compilation_options: crate::gpu_wgpu::pco(),
                    cache: c.pipeline_cache.as_ref(),
                })
            };
            let p = Pipes {
                put: mk("hx_put"),
                pool: mk("hx_pool"),
                iq: mk("hx_iq"),
                score: mk("hx_score"),
                select: mk("hx_select"),
                qlat: mk("hx_qlat"),
                attn: mk("hx_attn"),
                out: mk("hx_out"),
            };
            if let Some(e) = pollster::block_on(sc.pop()) {
                tracing::warn!("Hy4-flash's indexer kernels rejected: {e}");
                return None;
            }
            Some(p)
        })
        .as_ref()
}

/// The kernels exist on this device and take this layer's geometry.
pub(crate) fn takes(c: &Ctx, d: &crate::gpu::GraphHyIndexer<'_>, lora: usize, rope: usize, hidden: usize) -> bool {
    d.id <= 512
        && d.id % 4 == 0
        && rope % 4 == 0
        && rope <= d.id
        && hidden % 4 == 0
        && lora % 4 == 0
        && (4..=1024).contains(&lora)
        && (1..=8).contains(&d.ratio)
        && d.group_topk > 1
        && d.group_topk * d.ratio <= 2048
        && pipes(c).is_some()
}

/// A layer's caches by (sequence, layer), `cap` positions of them, `rows`
/// written so far.
struct Caches {
    lat: wgpu::Buffer,
    tks: wgpu::Buffer,
    gk: wgpu::Buffer,
    cap: usize,
    rows: usize,
}

fn caches() -> &'static Mutex<HashMap<(u64, usize), Caches>> {
    static M: OnceLock<Mutex<HashMap<(u64, usize), Caches>>> = OnceLock::new();
    M.get_or_init(Default::default)
}

/// Drop a sequence's caches (`kv_mirror_reset`).
pub(crate) fn reset(kv_id: u64) {
    caches().lock().unwrap().retain(|k, _| k.0 != kv_id);
}

/// A sparse layer's small weights on the card (its index query and output
/// gate ride the graph's own matrices).
pub(crate) struct Weights {
    hw: wgpu::Buffer,
    tk: wgpu::Buffer,
    tk_norm: wgpu::Buffer,
    kv: wgpu::Buffer,
    kg: wgpu::Buffer,
    k_norm: wgpu::Buffer,
    ape: wgpu::Buffer,
    wkv: wgpu::Buffer,
    sink: wgpu::Buffer,
    pub ih: usize,
    pub id: usize,
    pub ratio: usize,
    pub group_topk: usize,
}

impl Weights {
    /// The positions a row reads whole.
    pub(crate) fn dense(&self) -> usize {
        self.group_topk * self.ratio
    }
}

/// A layer's small weights on the card, made once a tensor set (kv_b in f32
/// is 29 MB a layer: never per token).
pub(crate) fn weights(c: &Ctx, d: &crate::gpu::GraphHyIndexer<'_>, sinks: &[f32]) -> Arc<Weights> {
    static M: OnceLock<Mutex<HashMap<(usize, usize), Arc<Weights>>>> = OnceLock::new();
    let key = (d.kv_b.as_ptr() as usize, d.tk.as_ptr() as usize);
    let m = M.get_or_init(Default::default);
    if let Some(w) = m.lock().unwrap().get(&key) {
        return w.clone();
    }
    let stor = |v: &[f32], label: &'static str| {
        c.resident.fetch_add((v.len() * 4) as u64, std::sync::atomic::Ordering::Relaxed);
        c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::cast_slice(v), usage: wgpu::BufferUsages::STORAGE })
    };
    let w = Arc::new(Weights {
        hw: stor(d.hw, "hx-hw"),
        tk: stor(d.tk, "hx-tk"),
        tk_norm: stor(d.tk_norm, "hx-tkn"),
        kv: stor(d.kv, "hx-kv"),
        kg: stor(d.kg, "hx-kg"),
        k_norm: stor(d.k_norm, "hx-kn"),
        ape: stor(d.ape, "hx-ape"),
        wkv: stor(d.kv_b, "hx-wkv"),
        sink: stor(sinks, "hx-sink"),
        ih: d.ih,
        id: d.id,
        ratio: d.ratio,
        group_topk: d.group_topk,
    });
    m.lock().unwrap().insert(key, w.clone());
    w
}

/// The layer's caches with room for `need` positions, `have` of them
/// written; None when they do not hold exactly those rows.
fn ensure(c: &Ctx, key: (u64, usize), wd: usize, id: usize, ratio: usize, need: usize, have: usize) -> Option<[wgpu::Buffer; 3]> {
    let mut m = caches().lock().unwrap();
    let old = m.remove(&key);
    if old.as_ref().map_or(0, |o| o.rows) < have {
        return None;
    }
    let mut n = match old {
        Some(o) if o.cap >= need => o,
        old => {
            let cap = need.max(old.as_ref().map_or(0, |o| 2 * o.cap)).max(4096).next_multiple_of(ratio * 64);
            let mk = |label: &'static str, words: usize| {
                c.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: (words.max(1) * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            let n = Caches { lat: mk("hx-lat", cap * wd), tks: mk("hx-tks", cap * id), gk: mk("hx-gk", cap / ratio * id), cap, rows: have };
            if let Some(o) = old {
                let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("hx-grow") });
                for (src, dst, w) in [(&o.lat, &n.lat, have * wd), (&o.tks, &n.tks, have * id), (&o.gk, &n.gk, have / ratio * id)] {
                    if w > 0 {
                        enc.copy_buffer_to_buffer(src, 0, dst, 0, (w * 4) as u64);
                    }
                }
                c.queue.submit(Some(enc.finish()));
            }
            n
        }
    };
    n.rows = need;
    let r = [n.lat.clone(), n.tks.clone(), n.gk.clone()];
    m.insert(key, n);
    Some(r)
}

/// A chunk's rows into a sparse layer: `k` rows from position `pos` on.
pub(crate) struct Rows<'a> {
    pub key: (u64, usize),
    pub w: &'a Weights,
    pub nh: usize,
    pub rope: usize,
    pub nope: usize,
    pub vd: usize,
    pub lora: usize,
    pub hidden: usize,
    pub scale: f32,
    pub eps: f32,
    pub pos: usize,
    pub k: usize,
    /// The layer's rotary frequencies.
    pub invf: &'a [f32],
    /// The layer's normed input, kv_a's rows, their normed latents, q_b's
    /// raw rows, the index queries (written by the caller).
    pub x: &'a wgpu::Buffer,
    pub kva: &'a wgpu::Buffer,
    pub lat: &'a wgpu::Buffer,
    pub q: &'a wgpu::Buffer,
    pub iq: &'a wgpu::Buffer,
}

/// (sin, cos) of every frequency at each position.
fn turns(invf: &[f32], at: impl Iterator<Item = usize> + Clone) -> Vec<f32> {
    if let Some(t) = crate::hy4::picture_turns(invf, at.clone()) {
        return t;
    }
    at.flat_map(|pos| {
        invf.iter().flat_map(move |&f| {
            let (s, c) = (pos as f64 * f as f64).sin_cos();
            [s as f32, c as f32]
        })
    })
    .collect()
}

/// Encode the rows' caches and the groups they complete; with `out` also
/// their selection and attention into it, `[k][nh·vd]`. False: no kernels,
/// or the caches do not hold the rows before these.
pub(crate) fn encode(c: &Ctx, enc: &mut wgpu::CommandEncoder, e: &Rows<'_>, out: Option<&wgpu::Buffer>) -> bool {
    let Some(pp) = pipes(c) else { return false };
    let (w, k) = (e.w, e.k);
    let wd = e.lora + e.rope;
    let Some([lat, tks, gk]) = ensure(c, e.key, wd, w.id, w.ratio, e.pos + k, e.pos) else { return false };
    let keep = w.group_topk - 1;
    let (g0, g1) = (e.pos / w.ratio, (e.pos + k) / w.ratio);
    // the groups before the last row's own
    let ng = (e.pos + k - 1) / w.ratio;
    let scs = ng.max(1);
    let words = [
        e.lora as u32,
        e.rope as u32,
        w.id as u32,
        w.ih as u32,
        w.ratio as u32,
        e.pos as u32,
        keep as u32,
        scs as u32,
        e.nh as u32,
        e.nope as u32,
        e.vd as u32,
        e.hidden as u32,
        g0 as u32,
        0,
        e.scale.to_bits(),
        e.eps.to_bits(),
    ];
    let init = |v: &[u8], usage| c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hx-u"), contents: v, usage });
    let u = init(bytemuck::cast_slice(&words), wgpu::BufferUsages::UNIFORM);
    let tab = init(bytemuck::cast_slice(&turns(e.invf, e.pos..e.pos + k)), wgpu::BufferUsages::STORAGE);
    let bind = |pipe: &wgpu::ComputePipeline, pairs: &[(u32, &wgpu::Buffer)]| {
        let mut v = vec![wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() }];
        v.extend(pairs.iter().map(|(i, b)| wgpu::BindGroupEntry { binding: *i, resource: b.as_entire_binding() }));
        c.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hy-ix"), layout: &pipe.get_bind_group_layout(0), entries: &v })
    };
    let mut pass = begin_pass(enc);
    let mut run = |pipe: &wgpu::ComputePipeline, pairs: &[(u32, &wgpu::Buffer)], x: usize, y: usize| {
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bind(pipe, pairs), &[]);
        pass.dispatch_workgroups(x as u32, y as u32, 1);
    };
    run(&pp.put, &[(1, e.lat), (2, e.kva), (3, &tab), (4, e.x), (5, &w.tk), (6, &w.tk_norm), (7, &lat), (8, &tks)], k, 1);
    if g1 > g0 {
        let gtab = init(bytemuck::cast_slice(&turns(e.invf, (g0..g1).map(|g| g * w.ratio))), wgpu::BufferUsages::STORAGE);
        run(&pp.pool, &[(3, &gtab), (8, &tks), (9, &w.kv), (10, &w.kg), (11, &w.k_norm), (12, &w.ape), (13, &gk)], g1 - g0, 1);
    }
    let Some(out) = out else { return true };
    let s = |name: &'static str, n: usize| kimi::scratch(c, name, n);
    let iqr = s("hx-iqr", k * w.ih * w.id);
    let hwv = s("hx-hwv", k * w.ih);
    let sc = s("hx-sc", k * scs);
    let sel = s("hx-sel", k * (w.dense() + 1));
    let ql = s("hx-ql", k * e.nh * wd);
    let ol = s("hx-ol", k * e.nh * e.lora);
    run(&pp.iq, &[(3, &tab), (4, e.x), (14, e.iq), (15, &w.hw), (16, &iqr), (17, &hwv)], k, 1);
    run(&pp.score, &[(17, &hwv), (18, &iqr), (19, &gk), (20, &sc)], scs.div_ceil(256), k);
    run(&pp.select, &[(20, &sc), (21, &sel)], k, 1);
    run(&pp.qlat, &[(3, &tab), (22, e.q), (23, &w.wkv), (24, &ql)], wd.div_ceil(256), k * e.nh);
    run(&pp.attn, &[(21, &sel), (25, &ql), (26, &lat), (27, &w.sink), (28, &ol)], k * e.nh, 1);
    run(&pp.out, &[(29, &w.wkv), (31, &ol), (30, out)], (e.nh * e.vd).div_ceil(256), k);
    true
}

#[cfg(test)]
mod tests {
    use wgpu::naga;

    #[test]
    fn the_indexers_kernels_validate() {
        let module = naga::front::wgsl::parse_str(super::SRC).expect("the indexer's WGSL must parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .expect("the indexer's WGSL must validate");
    }
}
