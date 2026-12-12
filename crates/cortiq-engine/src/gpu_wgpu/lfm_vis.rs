//! The LFM3-VL vision tower on wgpu (`gpu::lfm3_vis_encode`), the twin of
//! `gpu_metal::lfm_vis`: the patch embedding, every layer and the projector
//! with the activations on the card, one upload of the patches and one
//! readback of the text rows.
//!
//! The kernels are the engine's: the f32 tile GEMMs of the bake with their
//! weight read as the file's f16 ([`gemm_src`]), the batch graph's RMS norm,
//! `lfm_set`'s SiLU gate and residual add, `vit`'s LayerNorm and bias + GELU.
//! The gated convolution over the patch grid, the q/k norm with a frame's
//! angle table and the tiled attention are the tower's own: `lfm_set`'s
//! attention reads every key once a query, which took 375 of the tower's 520
//! ms on an M4 at 880 patches.
//!
//! The 16×16 matrix units are not used: their products round the activations
//! to f16, and a few rows of a large picture come out of 14 layers at a
//! cosine of 0.97 to the host's.

use super::*;
use crate::gpu::{Lfm3VisArgs, Lfm3VisMixer, SetW};
use cortiq_core::TensorDtype;

const LV_WGSL: &str = r#"
// y[r][c] = C[r][c] · Σ_t taps[t][c] · (B ⊙ X)[neighbour t][c] over rows
// [B | C | X] (3d) in merge-block order, zero padding, frames back to back;
// taps [k·k][d], d a multiple of 4. One lane per four channels of a row.
struct CvP { d: u32, gh: u32, gw: u32, m: u32, k: u32, n: u32, pa: u32, pb: u32 };
@group(0) @binding(0) var<storage, read>       cv_bcx:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       cv_taps: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> cv_y:    array<vec4<f32>>;
@group(0) @binding(3) var<uniform>             cv_p:    CvP;
@compute @workgroup_size(32, 8)
fn lv_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = cv_p.d / 4u;
    if (gid.x >= w || gid.y >= cv_p.n) { return; }
    let m = cv_p.m;
    let l = cv_p.gh * cv_p.gw;
    let mm = m * m;
    let bw = cv_p.gw / m;
    let r = gid.y % l;
    let f0 = gid.y - r;
    let blk = r / mm;
    let sub = r % mm;
    let py = i32(blk / bw * m + sub / m);
    let px = i32(blk % bw * m + sub % m);
    let hk = i32(cv_p.k / 2u);
    var acc = vec4<f32>(0.0);
    for (var ky = 0u; ky < cv_p.k; ky = ky + 1u) {
        let sy = py + i32(ky) - hk;
        if (sy < 0 || sy >= i32(cv_p.gh)) { continue; }
        for (var kx = 0u; kx < cv_p.k; kx = kx + 1u) {
            let sx = px + i32(kx) - hk;
            if (sx < 0 || sx >= i32(cv_p.gw)) { continue; }
            let uy = u32(sy);
            let ux = u32(sx);
            let src = f0 + (uy / m * bw + ux / m) * mm + (uy % m) * m + ux % m;
            let b = src * 3u * w + gid.x;
            acc = acc + cv_taps[(ky * cv_p.k + kx) * w + gid.x] * (cv_bcx[b] * cv_bcx[b + 2u * w]);
        }
    }
    cv_y[gid.y * w + gid.x] = cv_bcx[gid.y * 3u * w + w + gid.x] * acc;
}

// Per (head, row) of x [n][heads·hd], in place: the RMS norm, then the
// rotation of lane j with j + hd/2 by the row's angles in its frame
// (cos, sin [l][hd/2]). One 32-lane group a head.
struct QkP { heads: u32, hd: u32, l: u32, eps: f32 };
@group(0) @binding(0) var<storage, read_write> qk_x:   array<f32>;
@group(0) @binding(1) var<storage, read>       qk_w:   array<f32>;
@group(0) @binding(2) var<storage, read>       qk_cos: array<f32>;
@group(0) @binding(3) var<storage, read>       qk_sin: array<f32>;
@group(0) @binding(4) var<uniform>             qk_p:   QkP;
var<workgroup> qk_red: array<f32, 32>;
@compute @workgroup_size(32)
fn lv_qk(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let hd = qk_p.hd;
    let hf = hd / 2u;
    let base = (wid.y * qk_p.heads + wid.x) * hd;
    var ss = 0.0;
    for (var d = t; d < hd; d = d + 32u) { let e = qk_x[base + d]; ss = ss + e * e; }
    qk_red[t] = ss;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s / 2u) {
        if (t < s) { qk_red[t] = qk_red[t] + qk_red[t + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(qk_red[0] / f32(hd) + qk_p.eps);
    let ab = (wid.y % qk_p.l) * hf;
    for (var i = t; i < hf; i = i + 32u) {
        let a = qk_x[base + i] * inv * qk_w[i];
        let b = qk_x[base + hf + i] * inv * qk_w[hf + i];
        let cs = qk_cos[ab + i];
        let sn = qk_sin[ab + i];
        qk_x[base + i] = a * cs - b * sn;
        qk_x[base + hf + i] = b * cs + a * sn;
    }
}

// Bidirectional GQA over each frame's l rows, heads 64 wide: a workgroup
// takes 32 queries of one head (wid.x, wid.y) of one frame (wid.z) through an
// online softmax in blocks of 16 keys, so a block of K and V is read once for
// the 32. Thread (row, part) scores its row against keys 4·part … +3 and
// carries dims 16·part … +15 of the row's output. q [n][nh·64], k and v
// [n][nkv·64], o [n][nh·64]; 14.5 KB of workgroup memory.
struct FaP { l: u32, nh: u32, nkv: u32, scale: f32 };
@group(0) @binding(0) var<storage, read>       fa_q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       fa_k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       fa_v: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> fa_o: array<vec4<f32>>;
@group(0) @binding(4) var<uniform>             fa_p: FaP;
var<workgroup> fa_qt: array<vec4<f32>, 512>;
var<workgroup> fa_kt: array<vec4<f32>, 256>;
var<workgroup> fa_pt: array<vec4<f32>, 128>;
var<workgroup> fa_mx: array<f32, 128>;
const FA_NEG: f32 = -3.0e38;
@compute @workgroup_size(128)
fn lv_attn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let l = fa_p.l;
    let nh = fa_p.nh;
    let nkv = fa_p.nkv;
    let f0 = wid.z * l;
    let h = wid.y;
    let g = h / (nh / nkv);
    let row = t / 4u;
    let part = t % 4u;
    let qi = wid.x * 32u + row;
    let rb = row * 4u;
    let d0 = part * 4u;
    let qb = ((f0 + qi) * nh + h) * 16u + d0;
    for (var e = 0u; e < 4u; e = e + 1u) {
        var x = vec4<f32>(0.0);
        if (qi < l) { x = fa_q[qb + e] * fa_p.scale; }
        fa_qt[row * 16u + d0 + e] = x;
    }
    var m = FA_NEG;
    var sum = 0.0;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var j0 = 0u; j0 < l; j0 = j0 + 16u) {
        // the thread's two vec4s of the block: key j0 + t/8, lanes 2(t%8)
        let kr = j0 + t / 8u;
        let kb = ((f0 + kr) * nkv + g) * 16u + (t % 8u) * 2u;
        var k0 = vec4<f32>(0.0);
        var k1 = vec4<f32>(0.0);
        if (kr < l) { k0 = fa_k[kb]; k1 = fa_k[kb + 1u]; }
        fa_kt[t * 2u] = k0;
        fa_kt[t * 2u + 1u] = k1;
        workgroupBarrier();
        var s = vec4<f32>(0.0);
        let b = part * 64u;
        for (var d = 0u; d < 16u; d = d + 1u) {
            let x = fa_qt[row * 16u + d];
            s = s + vec4<f32>(dot(x, fa_kt[b + d]), dot(x, fa_kt[b + 16u + d]), dot(x, fa_kt[b + 32u + d]), dot(x, fa_kt[b + 48u + d]));
        }
        let past = vec4<u32>(j0 + d0) + vec4<u32>(0u, 1u, 2u, 3u) >= vec4<u32>(l);
        s = select(s, vec4<f32>(FA_NEG), past);
        fa_mx[t] = max(max(s.x, s.y), max(s.z, s.w));
        workgroupBarrier();
        let mn = max(m, max(max(fa_mx[rb], fa_mx[rb + 1u]), max(fa_mx[rb + 2u], fa_mx[rb + 3u])));
        fa_pt[t] = select(exp(s - vec4<f32>(mn)), vec4<f32>(0.0), past);
        // the same block of V over K's tile
        var v0 = vec4<f32>(0.0);
        var v1 = vec4<f32>(0.0);
        if (kr < l) { v0 = fa_v[kb]; v1 = fa_v[kb + 1u]; }
        fa_kt[t * 2u] = v0;
        fa_kt[t * 2u + 1u] = v1;
        workgroupBarrier();
        var corr = 0.0;
        if (m > -1.0e38) { corr = exp(m - mn); }
        sum = sum * corr;
        a0 = a0 * corr;
        a1 = a1 * corr;
        a2 = a2 * corr;
        a3 = a3 * corr;
        for (var c = 0u; c < 4u; c = c + 1u) {
            let w = fa_pt[rb + c];
            let o = c * 64u + d0;
            sum = sum + w.x + w.y + w.z + w.w;
            a0 = a0 + w.x * fa_kt[o] + w.y * fa_kt[o + 16u] + w.z * fa_kt[o + 32u] + w.w * fa_kt[o + 48u];
            a1 = a1 + w.x * fa_kt[o + 1u] + w.y * fa_kt[o + 17u] + w.z * fa_kt[o + 33u] + w.w * fa_kt[o + 49u];
            a2 = a2 + w.x * fa_kt[o + 2u] + w.y * fa_kt[o + 18u] + w.z * fa_kt[o + 34u] + w.w * fa_kt[o + 50u];
            a3 = a3 + w.x * fa_kt[o + 3u] + w.y * fa_kt[o + 19u] + w.z * fa_kt[o + 35u] + w.w * fa_kt[o + 51u];
        }
        m = mn;
        workgroupBarrier();
    }
    if (qi < l) {
        let inv = 1.0 / sum;
        fa_o[qb] = a0 * inv;
        fa_o[qb + 1u] = a1 * inv;
        fa_o[qb + 2u] = a2 * inv;
        fa_o[qb + 3u] = a3 * inv;
    }
}
"#;

/// One of the bake's f32 tile GEMMs over an f16 weight: the same loop, tiles
/// and bindings, with the weight reads unpacked. None when the parent kernel
/// no longer has the lines this edit expects.
fn gemm_src(parent: &str) -> Option<String> {
    let decl = "var<storage, read> wmm: array<vec4<f32>>;";
    let (mut reads, mut decls) = (0, 0);
    let mut src = String::with_capacity(parent.len() + 256);
    for l in parent.lines() {
        if l.contains(decl) {
            decls += 1;
            src += &l.replace(decl, "var<storage, read> wmm: array<vec2<u32>>;");
        } else if let (1, 1) = (l.matches("= wmm[").count(), l.matches("]; }").count()) {
            reads += 1;
            src += &l.replace("= wmm[", "= lv_h4(wmm[").replace("]; }", "]); }");
        } else {
            src += l;
        }
        src.push('\n');
    }
    src += "fn lv_h4(v: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }\n";
    // every read of the weight went through the edit, none is left over
    (reads > 0 && decls == 1 && src.matches("wmm[").count() == reads).then_some(src)
}

struct Pipes {
    mm: wgpu::ComputePipeline,
    conv: wgpu::ComputePipeline,
    qk: wgpu::ComputePipeline,
    attn: wgpu::ComputePipeline,
}

static PIPES: PerDev<Option<Pipes>> = PerDev::new();

fn pipes(c: &Ctx) -> Option<&'static Pipes> {
    PIPES
        .get(c, || {
            // Apple's 8×8 simdgroup matrices take f32 operands, so there the
            // matrix units are exact too.
            let (parent, entry) = if c.gemm_nt_coop8.is_some() {
                (COOP8_NT_SRC, "gemm_nt_coop8")
            } else {
                (F32T_NT_SRC, "gemm_nt_f32t")
            };
            let Some(gemm) = gemm_src(parent) else {
                tracing::warn!("{entry} changed: the LFM3-VL tower stays on the host");
                return None;
            };
            let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let pipe = |m: &wgpu::ShaderModule, ep: &str| {
                c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(ep),
                    layout: None,
                    module: m,
                    entry_point: Some(ep),
                    compilation_options: pco(),
                    cache: c.pipeline_cache.as_ref(),
                })
            };
            // SAFETY: the kernel guards every global index against its
            // parameters, which `encode_opt` checks against the buffers, and
            // indexes its workgroup tiles in range by construction (the
            // parent's argument, see `gemm_nt_f32t`).
            let mm = unsafe {
                c.device.create_shader_module_trusted(
                    wgpu::ShaderModuleDescriptor {
                        label: Some("lfm3-vl-mm"),
                        source: wgpu::ShaderSource::Wgsl(gemm.into()),
                    },
                    wgpu::ShaderRuntimeChecks::unchecked(),
                )
            };
            let own = c.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("lfm3-vl"),
                source: wgpu::ShaderSource::Wgsl(LV_WGSL.into()),
            });
            let p = Pipes {
                mm: pipe(&mm, entry),
                conv: pipe(&own, "lv_conv"),
                qk: pipe(&own, "lv_qk"),
                attn: pipe(&own, "lv_attn"),
            };
            if let Some(e) = pollster::block_on(scope.pop()) {
                tracing::warn!("LFM3-VL kernels rejected ({e}): the host runs the tower");
                return None;
            }
            Some(p)
        })
        .as_ref()
}

/// A resident f16 projection.
struct Proj {
    b: wgpu::Buffer,
    rows: usize,
    cols: usize,
}

fn resolve(c: &Ctx, model: &Arc<CmfModel>, (idx, rows, cols): SetW) -> Option<Proj> {
    let e = model.tensors.get(idx)?;
    let bytes = model.entry_bytes(e);
    if e.dtype != TensorDtype::F16
        || e.shape.as_slice() != [rows, cols]
        || cols % 16 != 0
        || rows.div_ceil(64) > 65_535
        || bytes.len() < rows * cols * 2
    {
        return None;
    }
    let key = (model.uid() as usize, idx);
    let b = weight_buffer_l(c, key, &bytes[..rows * cols * 2], layer_of_name(&e.name))?;
    Some(Proj { b, rows, cols })
}

/// The tower's small tensors, kept per card and model: each layer's two norms,
/// then its taps `[k·k][channel]` or its q and k norms.
struct Tower {
    uid: u64,
    emb_norm: wgpu::Buffer,
    layers: Vec<[wgpu::Buffer; 4]>,
    ln: [wgpu::Buffer; 2],
    l1_b: wgpu::Buffer,
    l2_b: wgpu::Buffer,
}

#[derive(Default)]
struct State {
    tower: Option<Tower>,
    scratch: Vec<Option<wgpu::Buffer>>,
}

static STATE: PerDev<std::sync::Mutex<State>> = PerDev::new();

/// Patches × layers of one submission: a picture's whole tower, while a large
/// one or a clip is cut, below a driver's watchdog on a slow card.
const PER_SUBMIT: usize = 32_768;

/// The tower over `patches`; `false` = outside these kernels.
pub fn encode(a: &Lfm3VisArgs, patches: &[f32], out: &mut [f32]) -> bool {
    encode_opt(a, patches, out).is_some()
}

fn encode_opt(a: &Lfm3VisArgs, patches: &[f32], out: &mut [f32]) -> Option<()> {
    let c = ctx()?;
    let t0 = std::time::Instant::now();
    let (p, sp, vp) = (pipes(c)?, lfm_set::pipes(c)?, vit::pipes(c)?);
    let (gt, gh, gw) = a.grid;
    let (l, n) = (gh * gw, gt * gh * gw);
    let (d, hd, inter) = (a.hidden, a.head_dim, a.inter);
    let (qd, kvd) = (a.heads * hd, a.kv_heads * hd);
    let (ph, th) = (a.l1.1, a.l2.1);
    let tokens = n / (a.merge * a.merge);
    // The attention is 64 wide, the row kernels walk vec4 lanes.
    if n > 65_535 || hd != 64 || d % 4 != 0 || a.heads > 65_535 {
        return None;
    }
    let widest = (3 * d).max(inter).max(qd).max(a.patchifier.2);
    let lim = c.device.limits();
    let cap = (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size);
    if (n * widest * 4) as u64 > cap || (tokens * ph.max(th) * 4) as u64 > cap {
        return None;
    }
    // Every projection is on the card before anything is encoded.
    let w = |m: SetW| resolve(c, a.model, m);
    let embed = w(a.patchifier)?;
    let (l1, l2) = (w(a.l1)?, w(a.l2)?);
    let mut ws = Vec::with_capacity(a.layers.len());
    for y in &a.layers {
        let mix = match &y.mixer {
            Lfm3VisMixer::Conv { in_proj, out_proj, .. } => vec![w(*in_proj)?, w(*out_proj)?],
            Lfm3VisMixer::Attn { q, k, v, o, .. } => vec![w(*q)?, w(*k)?, w(*v)?, w(*o)?],
        };
        ws.push((mix, [w(y.w1)?, w(y.w3)?, w(y.w2)?]));
    }
    let _op = c.op_gate.enter();
    let mut guard = STATE
        .get(c, Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let st = &mut *guard;
    use wgpu::BufferUsages as U;
    let filled = |data: &[u8], usage: U| {
        c.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lfm3-vl"),
            contents: data,
            usage,
        })
    };
    let up = |v: &[f32]| filled(bytemuck::cast_slice(v), U::STORAGE);
    let uid = a.model.uid();
    if st.tower.as_ref().is_none_or(|t| t.uid != uid || t.layers.len() != a.layers.len()) {
        let kk = a.kernel * a.kernel;
        let layers = a
            .layers
            .iter()
            .map(|y| {
                let [first, second] = match &y.mixer {
                    Lfm3VisMixer::Conv { taps, .. } => {
                        let turned: Vec<f32> = (0..kk * d).map(|i| taps[(i % d) * kk + i / d]).collect();
                        [up(&turned), up(&[0.0; 4])]
                    }
                    Lfm3VisMixer::Attn { q_norm, k_norm, .. } => [up(q_norm), up(k_norm)],
                };
                [up(y.op_norm), up(y.ffn_norm), first, second]
            })
            .collect();
        st.tower = Some(Tower {
            uid,
            emb_norm: up(a.emb_norm),
            layers,
            ln: [up(a.ln_w), up(a.ln_b)],
            l1_b: up(a.l1_b),
            l2_b: up(a.l2_b),
        });
    }
    let State { tower, scratch } = st;
    let t = tower.as_ref().expect("set above");
    // Grow-only buffers by role.
    let mut next = 0;
    let mut buf = |floats: usize, usage: U| {
        let i = next;
        next += 1;
        if scratch.len() <= i {
            scratch.resize(i + 1, None);
        }
        let need = (floats.max(4) * 4) as u64;
        match &scratch[i] {
            Some(b) if b.size() >= need => b.clone(),
            _ => {
                let b = c.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("lfm3-vl"),
                    size: need,
                    usage,
                    mapped_at_creation: false,
                });
                scratch[i] = Some(b.clone());
                b
            }
        }
    };
    let s = U::STORAGE | U::COPY_DST | U::COPY_SRC;
    let oom = c.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let (pix, x, xn, dl) = (buf(patches.len(), s), buf(n * d, s), buf(n * d, s), buf(n * d, s));
    let wide = buf(n * widest, s);
    let u = buf(n * inter.max(kvd), s);
    let v = buf(n * kvd, s);
    let m = buf(n * d.max(qd).max(inter), s);
    let (cos, sin) = (buf(a.cos.len(), s), buf(a.sin.len(), s));
    let (p1, p2) = (buf(tokens * ph, s), buf(tokens * th, s));
    let staging = buf(tokens * th, U::MAP_READ | U::COPY_DST);
    if pollster::block_on(oom.pop()).is_some() {
        scratch.clear();
        return None;
    }
    c.queue.write_buffer(&pix, 0, bytemuck::cast_slice(patches));
    c.queue.write_buffer(&cos, 0, bytemuck::cast_slice(a.cos));
    c.queue.write_buffer(&sin, 0, bytemuck::cast_slice(a.sin));
    let t_up = t0.elapsed().as_secs_f64();

    let unif = |words: &[u32]| filled(bytemuck::cast_slice(words), U::UNIFORM);
    let go = |enc: &mut wgpu::CommandEncoder,
              p: &wgpu::ComputePipeline,
              layout: &wgpu::BindGroupLayout,
              bufs: &[&wgpu::Buffer],
              (gx, gy, gz): (usize, usize, usize)| {
        let entries: Vec<_> = bufs.iter().enumerate().map(|(i, b)| bind_buf(i as u32, b)).collect();
        let bg = c.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries });
        let mut pass = begin_pass(enc);
        pass.set_pipeline(p);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(gx as u32, gy as u32, gz as u32);
    };
    let [mm_l, conv_l, qk_l, attn_l] = [&p.mm, &p.conv, &p.qk, &p.attn].map(|p| p.get_bind_group_layout(0));
    let (ln_l, act_l) = (vp.ln.get_bind_group_layout(0), vp.act.get_bind_group_layout(0));
    // y[k][rows] = x[k][cols] · Wᵀ
    let mm = |enc: &mut wgpu::CommandEncoder, w: &Proj, x: &wgpu::Buffer, y: &wgpu::Buffer, k: usize| {
        let u = unif(&[(w.cols / 4) as u32, w.rows as u32, k as u32, 0]);
        go(enc, &p.mm, &mm_l, &[&w.b, x, y, &u], (w.rows.div_ceil(64), k.div_ceil(64), 1));
    };
    let eps = a.norm_eps.to_bits();
    let rms_u = unif(&[d as u32, 0, eps, 0]);
    let rms = |enc: &mut wgpu::CommandEncoder, x: &wgpu::Buffer, w: &wgpu::Buffer, y: &wgpu::Buffer| {
        go(enc, &c.rmsnorm_b, &c.layout_rmsnorm_b, &[x, w, y, &rms_u], (n, 1, 1));
    };
    let add_u = unif(&[d as u32, 0, 0, 0]);
    let add = |enc: &mut wgpu::CommandEncoder, w: &wgpu::Buffer| {
        go(enc, &sp.norm_add.p, &sp.norm_add.l, &[&x, &dl, w, &add_u], (n, 1, 1));
    };
    let act = |enc: &mut wgpu::CommandEncoder, y: &wgpu::Buffer, b: &wgpu::Buffer, cols: usize, kind: u32| {
        let u = unif(&[tokens as u32, cols as u32, kind, 0, 0, 0, 0, 0]);
        let (gx, gy) = vit::grid(tokens * cols);
        go(enc, &vp.act, &act_l, &[y, b, &u], (gx as usize, gy as usize, 1));
    };
    let conv_u = unif(&[d, gh, gw, a.merge, a.kernel, n, 0, 0].map(|v| v as u32));
    let qk_u = [a.heads, a.kv_heads].map(|h| unif(&[h as u32, hd as u32, l as u32, eps]));
    let at_u = unif(&[l as u32, a.heads as u32, a.kv_heads as u32, (hd as f32).powf(-0.5).to_bits()]);
    let cells = n * inter;
    let silu_g = cells.div_ceil(256).min(4096);
    let silu_u = unif(&[cells as u32, (silu_g * 256) as u32, 0, 0]);

    let mut layers = a.layers.iter().zip(&t.layers).zip(&ws).peekable();
    let mut first = true;
    loop {
        let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("lfm3-vl") });
        let merge = PassMergeGuard::new(&enc);
        if std::mem::take(&mut first) {
            mm(&mut enc, &embed, &pix, &dl, n);
            rms(&mut enc, &dl, &t.emb_norm, &x);
        }
        let mut done = 0;
        while done < PER_SUBMIT {
            let Some(((y, b), (mix, ffn))) = layers.next() else { break };
            done += n;
            rms(&mut enc, &x, &b[0], &xn);
            match &y.mixer {
                Lfm3VisMixer::Conv { .. } => {
                    mm(&mut enc, &mix[0], &xn, &wide, n);
                    go(&mut enc, &p.conv, &conv_l, &[&wide, &b[2], &m, &conv_u], (d.div_ceil(128), n.div_ceil(8), 1));
                    mm(&mut enc, &mix[1], &m, &dl, n);
                }
                Lfm3VisMixer::Attn { .. } => {
                    mm(&mut enc, &mix[0], &xn, &wide, n);
                    mm(&mut enc, &mix[1], &xn, &u, n);
                    mm(&mut enc, &mix[2], &xn, &v, n);
                    go(&mut enc, &p.qk, &qk_l, &[&wide, &b[2], &cos, &sin, &qk_u[0]], (a.heads, n, 1));
                    go(&mut enc, &p.qk, &qk_l, &[&u, &b[3], &cos, &sin, &qk_u[1]], (a.kv_heads, n, 1));
                    go(&mut enc, &p.attn, &attn_l, &[&wide, &u, &v, &m, &at_u], (l.div_ceil(32), a.heads, gt));
                    mm(&mut enc, &mix[3], &m, &dl, n);
                }
            }
            add(&mut enc, &b[0]);
            rms(&mut enc, &x, &b[1], &xn);
            mm(&mut enc, &ffn[0], &xn, &wide, n);
            mm(&mut enc, &ffn[1], &xn, &u, n);
            go(&mut enc, &sp.silu_mul.p, &sp.silu_mul.l, &[&wide, &u, &m, &silu_u], (silu_g, 1, 1));
            mm(&mut enc, &ffn[2], &m, &dl, n);
            add(&mut enc, &b[0]);
        }
        if layers.peek().is_some() {
            drop(merge);
            submit(c, finish_enc(enc));
            continue;
        }
        let ln_u = unif(&[n as u32, d as u32, 0, 0, a.ln_eps.to_bits(), 0, 0, 0]);
        go(&mut enc, &vp.ln, &ln_l, &[&x, &t.ln[0], &t.ln[1], &xn, &ln_u], (n, 1, 1));
        mm(&mut enc, &l1, &xn, &p1, tokens);
        act(&mut enc, &p1, &t.l1_b, ph, 1);
        mm(&mut enc, &l2, &p1, &p2, tokens);
        act(&mut enc, &p2, &t.l2_b, th, 0);
        drop(merge);
        let t_enc = t0.elapsed().as_secs_f64();
        if !readback(c, enc, &p2, &staging, (tokens * th * 4) as u64, out) {
            return None;
        }
        if a.prof {
            eprintln!(
                "lfm3-vl wgpu: {n} patches, {} layers: upload {:.1} ms, encode {:.1} ms, total {:.1} ms",
                a.layers.len(),
                t_up * 1e3,
                (t_enc - t_up) * 1e3,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        return Some(());
    }
}
