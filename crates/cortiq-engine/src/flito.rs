//! FLiTo (Apple, ICLR 2027): one-step image-to-3D generation, read from a
//! `flito` container (`cortiq sculpt-pack`). This module is the exact host
//! path of every stage and the pipeline; the device programs live in
//! `gpu_cuda/flito.rs`, `gpu_wgpu/flito.rs` and `gpu_metal/flito.rs`.
//!
//! A picture's path, as the reference demo's:
//! 1. the object is cut out by its alpha, centred and padded so it fills 80 %
//!    of a square, and resized to 518²;
//! 2. DINOv2 ViT-L/14 (4 registers) reads the premultiplied colours; the
//!    outputs of blocks 4, 11, 17 and 23 are concatenated (4096) and
//!    normalized without affine, and a learned 14×14 patch embedding of
//!    [normalized colours, alpha] adds 1024 more: 1374 tokens of 5120;
//! 3. a mean-flow transformer (30 blocks of 1536, 24 heads, RMS norms,
//!    SwiGLU, all tokens in one self-attention: 8192 latents, 1374 image
//!    tokens, 3×32 time tokens) moves N(0, 1) noise from t = 0 to t = 1 in
//!    one step: 8192 shape tokens of 32;
//! 4. the tokenizer's voxel decoder (a perceiver from a learned 16³ query
//!    grid) gives an 8×16³ latent, TRELLIS's sparse-structure decoder turns
//!    it into 64³ occupancy logits, and every occupied cell becomes a query;
//! 5. the Gaussian decoder (a perceiver whose self-attention stays inside
//!    voxels of a quarter of the scene) gives 64 Gaussians per cell:
//!    position, rotation, scale, opacity and degree-3 spherical harmonics.

use crate::dit::{Proj, cmf_f32};
use crate::pool::Pool;
use crate::s2v::{Lin, Rows, gelu, layer_norm_row, pool_rows, silu};
use crate::zimage::host_gemm;
use cortiq_core::CmfModel;
use std::sync::Arc;
use std::time::Instant;

pub const ARCH_NAME: &str = "flito";

/// Whether `m` is a FLiTo container.
pub fn is_flito(m: &CmfModel) -> bool {
    m.header.arch.arch_name == ARCH_NAME
}

// ---------------------------------------------------------------------------
// shared host pieces

fn tensor_f32(m: &CmfModel, name: &str) -> Result<Vec<f32>, String> {
    cmf_f32(m, name)
}

/// A linear layer whose weight is a kernel flattened to `[out, cols]`.
fn lin_flat(m: &Arc<CmfModel>, p: &str, cols: usize) -> Result<Lin, String> {
    let w = tensor_f32(m, &format!("{p}.weight"))?;
    if w.len() % cols != 0 {
        return Err(format!("{p}.weight: {} values do not make rows of {cols}", w.len()));
    }
    let bn = format!("{p}.bias");
    let b = if m.tensor(&bn).is_some() { Some(tensor_f32(m, &bn)?) } else { None };
    Ok(Lin { w: Proj::f32(w, cols), b })
}

/// A linear layer the host reads from the container on its first product:
/// a device program takes its weights from the container itself, so a run
/// that stays on the device never widens them (2.5 GB of f16 → 5 GB of f32).
pub(crate) struct LazyLin {
    m: Arc<CmfModel>,
    p: String,
    once: std::sync::OnceLock<Lin>,
}

impl std::ops::Deref for LazyLin {
    type Target = Lin;
    fn deref(&self) -> &Lin {
        // the tensor's presence and kind were checked at load
        self.once.get_or_init(|| Lin::load(&self.m, &self.p).unwrap_or_else(|e| panic!("flito: {e}")))
    }
}

fn lin(m: &Arc<CmfModel>, p: &str) -> Result<LazyLin, String> {
    let name = format!("{p}.weight");
    let e = m.tensor(&name).ok_or_else(|| format!("missing tensor {name}"))?;
    if e.shape.len() < 2 {
        return Err(format!("{name}: not a matrix"));
    }
    Ok(LazyLin { m: m.clone(), p: p.to_string(), once: std::sync::OnceLock::new() })
}

/// A LayerNorm's weight and bias (or none) and its epsilon.
pub(crate) struct Norm {
    pub(crate) w: Option<Vec<f32>>,
    pub(crate) b: Option<Vec<f32>>,
    pub(crate) eps: f64,
}

impl Norm {
    fn affine(m: &CmfModel, p: &str, eps: f64) -> Result<Norm, String> {
        Ok(Norm { w: Some(tensor_f32(m, &format!("{p}.weight"))?), b: Some(tensor_f32(m, &format!("{p}.bias"))?), eps })
    }
    fn plain(eps: f64) -> Norm {
        Norm { w: None, b: None, eps }
    }
    /// LayerNorm of `n` rows of `d`.
    pub(crate) fn apply(&self, x: &[f32], n: usize, d: usize, pool: Option<&Pool>) -> Vec<f32> {
        let mut y = vec![0f32; n * d];
        let sr = Rows(y.as_mut_ptr());
        pool_rows(pool, n, &|lo, hi| {
            for r in lo..hi {
                // SAFETY: disjoint rows.
                let row = unsafe { sr.at(r * d, d) };
                layer_norm_row(&x[r * d..(r + 1) * d], self.eps, row);
                if let (Some(w), Some(b)) = (&self.w, &self.b) {
                    for ((v, &w), &b) in row.iter_mut().zip(w).zip(b) {
                        *v = *v * w + b;
                    }
                } else if let Some(w) = &self.w {
                    for (v, &w) in row.iter_mut().zip(w) {
                        *v *= w;
                    }
                }
            }
        });
        y
    }
}

/// RMS norm of every `d`-wide row in place, `x̂·w`, in f32 as the reference.
pub(crate) fn rms_rows(x: &mut [f32], d: usize, w: &[f32], eps: f32, pool: Option<&Pool>) {
    let n = x.len() / d;
    let sr = Rows(x.as_mut_ptr());
    pool_rows(pool, n, &|lo, hi| {
        for r in lo..hi {
            // SAFETY: disjoint rows.
            let row = unsafe { sr.at(r * d, d) };
            let ss = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / d as f64;
            let inv = (1.0 / (ss + eps as f64).sqrt()) as f32;
            for (v, &g) in row.iter_mut().zip(w) {
                *v = *v * inv * g;
            }
        }
    });
}

/// RMS norm of the `d`-wide slices at `off` of every `stride`-wide row.
fn rms_cols(x: &mut [f32], stride: usize, off: usize, d: usize, w: &[f32], eps: f32, pool: Option<&Pool>) {
    let n = x.len() / stride;
    let sr = Rows(x.as_mut_ptr());
    pool_rows(pool, n, &|lo, hi| {
        for r in lo..hi {
            // SAFETY: disjoint rows.
            let row = unsafe { sr.at(r * stride + off, d) };
            let ss = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / d as f64;
            let inv = (1.0 / (ss + eps as f64).sqrt()) as f32;
            for (v, &g) in row.iter_mut().zip(w) {
                *v = *v * inv * g;
            }
        }
    });
}

fn softmax_row(row: &mut [f32]) {
    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut den = 0f64;
    for r in row.iter_mut() {
        *r = (*r - mx).exp();
        den += *r as f64;
    }
    let inv = (1.0 / den) as f32;
    for r in row.iter_mut() {
        *r *= inv;
    }
}

/// Multi-head attention on the host: `q` rows of `q_stride` with the heads
/// at `q_off`, `k`/`v` likewise, `out` `[nq, heads·hd]`. Exact softmax in
/// query blocks (the score panel stays a few MB).
#[allow(clippy::too_many_arguments)]
/// `y[n, m] = x[n, k] · wᵀ[m, k]`: on the device when one is on and the job
/// is big enough (`gpu::vision_gemm_nt`), else the host GEMM.
fn gemm_nt(x: &[f32], w: &[f32], y: &mut [f32], n: usize, k: usize, m: usize, pool: Option<&Pool>) {
    if crate::gpu::enabled_here() && crate::gpu::vision_gemm_nt(x, w, y, n, k, m) {
        return;
    }
    host_gemm::gemm_nt(x, w, y, n, k, m, pool);
}

/// A linear layer, its product through `gemm_nt` when the weight is f32
/// (an f16 container's, widened at load).
fn lin_apply(l: &Lin, x: &[f32], n: usize, pool: Option<&Pool>) -> Vec<f32> {
    if let Proj::F32 { w, rows, cols } = &l.w {
        if crate::gpu::enabled_here() && n * rows * cols >= 1 << 22 {
            let mut y = vec![0f32; n * rows];
            if crate::gpu::vision_gemm_nt(x, w, &mut y, n, *cols, *rows) {
                if let Some(b) = &l.b {
                    let sr = Rows(y.as_mut_ptr());
                    pool_rows(pool, n, &|lo, hi| {
                        for r in lo..hi {
                            // SAFETY: disjoint rows.
                            for (d, &v) in unsafe { sr.at(r * rows, *rows) }.iter_mut().zip(b) {
                                *d += v;
                            }
                        }
                    });
                }
                return y;
            }
        }
    }
    l.apply(x, n, pool)
}

pub(crate) fn attention_host(
    q: (&[f32], usize, usize),
    k: (&[f32], usize, usize),
    v: (&[f32], usize, usize),
    nq: usize,
    nk: usize,
    heads: usize,
    hd: usize,
    scale: f32,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    if crate::gpu::enabled_here() && nq * nk * hd >= 1 << 22 {
        // the generic device attention takes packed per-head planes
        let mut qh = vec![0f32; heads * nq * hd];
        let mut kh = vec![0f32; heads * nk * hd];
        let mut vh = vec![0f32; heads * nk * hd];
        for h in 0..heads {
            for i in 0..nq {
                qh[(h * nq + i) * hd..(h * nq + i + 1) * hd]
                    .copy_from_slice(&q.0[i * q.1 + q.2 + h * hd..i * q.1 + q.2 + (h + 1) * hd]);
            }
            for j in 0..nk {
                kh[(h * nk + j) * hd..(h * nk + j + 1) * hd]
                    .copy_from_slice(&k.0[j * k.1 + k.2 + h * hd..j * k.1 + k.2 + (h + 1) * hd]);
                vh[(h * nk + j) * hd..(h * nk + j + 1) * hd]
                    .copy_from_slice(&v.0[j * v.1 + v.2 + h * hd..j * v.1 + v.2 + (h + 1) * hd]);
            }
        }
        // the device writes token-major rows `[nq][heads · hd]`, as `out`
        if nq == nk && crate::gpu::dit_attention(&qh, &kh, &vh, heads, heads, nq, hd, scale, &mut out[..nq * heads * hd]) {
            return;
        }
    }
    const QB: usize = 256;
    let mut kh = vec![0f32; nk * hd];
    let mut vt = vec![0f32; hd * nk];
    let mut qh = vec![0f32; QB.min(nq) * hd];
    let mut sc = vec![0f32; QB.min(nq) * nk];
    let mut oh = vec![0f32; QB.min(nq) * hd];
    for h in 0..heads {
        for j in 0..nk {
            let ks = &k.0[j * k.1 + k.2 + h * hd..j * k.1 + k.2 + (h + 1) * hd];
            kh[j * hd..(j + 1) * hd].copy_from_slice(ks);
            let vs = &v.0[j * v.1 + v.2 + h * hd..j * v.1 + v.2 + (h + 1) * hd];
            for (d, &x) in vs.iter().enumerate() {
                vt[d * nk + j] = x;
            }
        }
        let mut i0 = 0;
        while i0 < nq {
            let c = QB.min(nq - i0);
            for i in 0..c {
                let qs = &q.0[(i0 + i) * q.1 + q.2 + h * hd..(i0 + i) * q.1 + q.2 + (h + 1) * hd];
                for (d, &x) in qs.iter().enumerate() {
                    qh[i * hd + d] = x * scale;
                }
            }
            host_gemm::gemm_nt(&qh[..c * hd], &kh, &mut sc[..c * nk], c, hd, nk, pool);
            {
                let sp = Rows(sc.as_mut_ptr());
                pool_rows(pool, c, &|lo, hi| {
                    for r in lo..hi {
                        // SAFETY: disjoint rows.
                        softmax_row(unsafe { sp.at(r * nk, nk) });
                    }
                });
            }
            host_gemm::gemm_nt(&sc[..c * nk], &vt, &mut oh[..c * hd], c, nk, hd, pool);
            for i in 0..c {
                out[(i0 + i) * heads * hd + h * hd..(i0 + i) * heads * hd + (h + 1) * hd]
                    .copy_from_slice(&oh[i * hd..(i + 1) * hd]);
            }
            i0 += c;
        }
    }
}

/// `x += g ⊙ y` row-wise (`g` one row of `d`).
fn add_gated(x: &mut [f32], y: &[f32], g: &[f32], d: usize, pool: Option<&Pool>) {
    let n = x.len() / d;
    let sr = Rows(x.as_mut_ptr());
    pool_rows(pool, n, &|lo, hi| {
        for r in lo..hi {
            // SAFETY: disjoint rows.
            let row = unsafe { sr.at(r * d, d) };
            for ((v, &a), &gg) in row.iter_mut().zip(&y[r * d..(r + 1) * d]).zip(g) {
                *v += gg * a;
            }
        }
    });
}

fn add_into(x: &mut [f32], y: &[f32]) {
    for (a, &b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

fn map_inplace(x: &mut [f32], f: impl Fn(f32) -> f32 + Sync, pool: Option<&Pool>) {
    const CH: usize = 1 << 14;
    let n = x.len().div_ceil(CH);
    let len = x.len();
    let sr = Rows(x.as_mut_ptr());
    pool_rows(pool, n, &|lo, hi| {
        for c in lo..hi {
            let a = c * CH;
            let b = (a + CH).min(len);
            // SAFETY: disjoint chunks.
            for v in unsafe { sr.at(a, b - a) } {
                *v = f(*v);
            }
        }
    });
}

/// `nn.GELU(approximate="tanh")`.
#[inline]
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2/π)
    0.5 * x * (1.0 + (C * (x + 0.044_715 * x * x * x)).tanh())
}

// ---------------------------------------------------------------------------
// configuration

#[derive(Clone, Debug)]
pub struct FlitoConfig {
    pub num_latent: usize,
    pub dim_latent: usize,
    pub latent_mean: f32,
    pub latent_std: f32,
    pub t_eps: f32,
    pub cond_px: usize,
    pub dit_hidden: usize,
    pub dit_heads: usize,
    pub dit_blocks: usize,
    /// time_start, time_end, time_delta token counts
    pub time_tokens: [usize; 3],
    pub dino_layers: usize,
    pub dino_dim: usize,
    pub dino_heads: usize,
    pub dino_patch: usize,
    pub dino_registers: usize,
    pub dino_take: Vec<usize>,
}

impl FlitoConfig {
    fn from_cmf(m: &CmfModel) -> Result<FlitoConfig, String> {
        let e = m.tensor("flito.config_json").ok_or("not a FLiTo container: no flito.config_json")?;
        let j: serde_json::Value = serde_json::from_slice(m.entry_bytes(e)).map_err(|e| format!("flito.config_json: {e}"))?;
        let u = |v: &serde_json::Value, k: &str| -> Result<usize, String> {
            v[k].as_u64().map(|x| x as usize).ok_or_else(|| format!("flito.config_json: no {k}"))
        };
        let f = |v: &serde_json::Value, k: &str| -> Result<f32, String> {
            v[k].as_f64().map(|x| x as f32).ok_or_else(|| format!("flito.config_json: no {k}"))
        };
        let d = &j["dit"];
        let dino = &j["dino"];
        let cfg = FlitoConfig {
            num_latent: u(&j, "num_latent")?,
            dim_latent: 32,
            latent_mean: f(&j, "latent_mean")?,
            latent_std: f(&j, "latent_std")?,
            t_eps: f(&j, "t_eps")?,
            cond_px: u(&j, "cond_px")?,
            dit_hidden: u(d, "dim_hidden")?,
            dit_heads: u(d, "num_self_heads")?,
            dit_blocks: u(d, "num_shared_blocks")?,
            time_tokens: [u(d, "num_time_start_tokens")?, u(d, "num_time_end_tokens")?, u(d, "num_time_delta_tokens")?],
            dino_layers: u(dino, "layers")?,
            dino_dim: u(dino, "dim")?,
            dino_heads: u(dino, "heads")?,
            dino_patch: u(dino, "patch")?,
            dino_registers: u(dino, "registers")?,
            dino_take: dino["layer_idxs"]
                .as_array()
                .ok_or("flito.config_json: no dino.layer_idxs")?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect(),
        };
        if d["num_modality_blocks"].as_u64().unwrap_or(0) != 0 || d["patch_size"].as_u64().unwrap_or(1) != 1 {
            return Err("a generator with modality blocks or latent patches: not this release's".into());
        }
        if d["norm_type"].as_str() != Some("rmsnorm") || d["use_swiglu"].as_bool() != Some(true) {
            return Err("a generator without RMS norms or SwiGLU: not this release's".into());
        }
        Ok(cfg)
    }

    /// Image tokens: class, registers and the patch grid.
    pub fn cond_tokens(&self) -> usize {
        let g = self.cond_px / self.dino_patch;
        1 + self.dino_registers + g * g
    }

    pub fn dim_cond(&self) -> usize {
        self.dino_dim * self.dino_take.len() + 1024
    }
}

// ---------------------------------------------------------------------------
// stage 2: the image encoder

struct DinoBlock {
    n1: Norm,
    qkv: LazyLin,
    proj: LazyLin,
    ls1: Vec<f32>,
    n2: Norm,
    fc1: LazyLin,
    fc2: LazyLin,
    ls2: Vec<f32>,
}

pub(crate) struct Dino {
    patch: Lin,
    cls: Vec<f32>,
    reg: Vec<f32>,
    pos: Vec<f32>,
    blocks: Vec<DinoBlock>,
    /// the learned RGBA patch embedding and the paddings of the extra tokens
    rgba: Lin,
    pads: Vec<f32>,
}

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

impl Dino {
    fn load(m: &Arc<CmfModel>, cfg: &FlitoConfig) -> Result<Dino, String> {
        let p = cfg.dino_patch;
        let mut blocks = Vec::with_capacity(cfg.dino_layers);
        for i in 0..cfg.dino_layers {
            let b = format!("dino.blocks.{i}");
            blocks.push(DinoBlock {
                n1: Norm::affine(m, &format!("{b}.norm1"), 1e-6)?,
                qkv: lin(m, &format!("{b}.attn.qkv"))?,
                proj: lin(m, &format!("{b}.attn.proj"))?,
                ls1: tensor_f32(m, &format!("{b}.ls1.gamma"))?,
                n2: Norm::affine(m, &format!("{b}.norm2"), 1e-6)?,
                fc1: lin(m, &format!("{b}.mlp.fc1"))?,
                fc2: lin(m, &format!("{b}.mlp.fc2"))?,
                ls2: tensor_f32(m, &format!("{b}.ls2.gamma"))?,
            });
        }
        Ok(Dino {
            patch: lin_flat(m, "dino.patch_embed.proj", 3 * p * p)?,
            cls: tensor_f32(m, "dino.cls_token")?,
            reg: tensor_f32(m, "dino.register_tokens")?,
            pos: tensor_f32(m, "dino.pos_embed")?,
            blocks,
            rgba: lin_flat(m, "enc.learnable_model", 4 * p * p)?,
            pads: tensor_f32(m, "enc.learnable_paddings")?,
        })
    }
}

/// A prepared picture: premultiplied colours `[3, s, s]` and alpha `[s, s]`
/// in [0, 1], `s` = the generator's conditioning side.
#[derive(Clone)]
pub struct Prepared {
    pub side: usize,
    pub rgb: Vec<f32>,
    pub alpha: Vec<f32>,
}

/// Patches of `[c, s, s]` planes as rows `[g², c·p²]` (c, ky, kx order).
fn im2col_patches(planes: &[&[f32]], s: usize, p: usize) -> Vec<f32> {
    let g = s / p;
    let c = planes.len();
    let cols = c * p * p;
    let mut out = vec![0f32; g * g * cols];
    for py in 0..g {
        for px in 0..g {
            let row = &mut out[(py * g + px) * cols..(py * g + px + 1) * cols];
            for (ci, pl) in planes.iter().enumerate() {
                for ky in 0..p {
                    let src = &pl[(py * p + ky) * s + px * p..(py * p + ky) * s + px * p + p];
                    row[ci * p * p + ky * p..ci * p * p + ky * p + p].copy_from_slice(src);
                }
            }
        }
    }
    out
}

impl Flito {
    /// DINO's input tokens `[n, 1024]`: class, registers, the patches with
    /// their positions.
    pub(crate) fn dino_tokens(&self, img: &Prepared) -> Vec<f32> {
        let cfg = &self.cfg;
        let pool = self.pool.as_deref();
        let dino = &self.dino;
        let (s, p, d) = (img.side, cfg.dino_patch, cfg.dino_dim);
        let g = s / p;
        let np = g * g;
        let nx = 1 + cfg.dino_registers;
        let n = nx + np;
        let hw = s * s;
        // ImageNet-normalized premultiplied colours
        let mut norm = vec![0f32; 3 * hw];
        for c in 0..3 {
            for i in 0..hw {
                norm[c * hw + i] = (img.rgb[c * hw + i] - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
        let planes: Vec<&[f32]> = (0..3).map(|c| &norm[c * hw..(c + 1) * hw]).collect();
        let cols = im2col_patches(&planes, s, p);
        let patches = lin_apply(&dino.patch, &cols, np, pool);
        // tokens: class, registers, patches; positions on class and patches
        let mut x = vec![0f32; n * d];
        for j in 0..d {
            x[j] = dino.cls[j] + dino.pos[j];
        }
        for r in 0..cfg.dino_registers {
            x[(1 + r) * d..(2 + r) * d].copy_from_slice(&dino.reg[r * d..(r + 1) * d]);
        }
        for i in 0..np {
            for j in 0..d {
                x[(nx + i) * d + j] = patches[i * d + j] + dino.pos[(1 + i) * d + j];
            }
        }
        x
    }

    /// DINO's blocks on the host: the outputs of the taken ones.
    pub(crate) fn dino_blocks_host(&self, mut x: Vec<f32>) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let pool = self.pool.as_deref();
        let d = cfg.dino_dim;
        let n = x.len() / d;
        let heads = cfg.dino_heads;
        let hd = d / heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut taken: Vec<Vec<f32>> = Vec::new();
        let mut attn = vec![0f32; n * d];
        for (bi, b) in self.dino.blocks.iter().enumerate() {
            let h = b.n1.apply(&x, n, d, pool);
            let qkv = lin_apply(&b.qkv, &h, n, pool);
            attention_host((&qkv, 3 * d, 0), (&qkv, 3 * d, d), (&qkv, 3 * d, 2 * d), n, n, heads, hd, scale, &mut attn, pool);
            let o = lin_apply(&b.proj, &attn, n, pool);
            add_gated(&mut x, &o, &b.ls1, d, pool);
            let h = b.n2.apply(&x, n, d, pool);
            let mut f = lin_apply(&b.fc1, &h, n, pool);
            map_inplace(&mut f, gelu, pool);
            let o = lin_apply(&b.fc2, &f, n, pool);
            add_gated(&mut x, &o, &b.ls2, d, pool);
            if cfg.dino_take.contains(&bi) {
                taken.push(x.clone());
            }
        }
        taken
    }

    /// Stage 2 on the host: the conditioning tokens `[1374, 5120]`.
    pub fn cond_tokens_host(&self, img: &Prepared) -> Vec<f32> {
        let taken = self.dino_blocks_host(self.dino_tokens(img));
        self.assemble_cond(&taken, img, self.pool.as_deref())
    }

    /// The concatenated, normalized DINO layers plus the learned RGBA patches.
    /// The learned RGBA patch embedding's input: the patches of the
    /// normalized premultiplied colours and the alpha, `[np, 4·p²]`.
    pub(crate) fn rgba_cols(&self, img: &Prepared) -> Vec<f32> {
        let (s, p) = (img.side, self.cfg.dino_patch);
        let hw = s * s;
        let mut norm = vec![0f32; 3 * hw];
        for c in 0..3 {
            for i in 0..hw {
                norm[c * hw + i] = (img.rgb[c * hw + i] - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
        let planes: Vec<&[f32]> = vec![&norm[..hw], &norm[hw..2 * hw], &norm[2 * hw..], &img.alpha[..]];
        im2col_patches(&planes, s, p)
    }

    pub(crate) fn assemble_cond(&self, taken: &[Vec<f32>], img: &Prepared, pool: Option<&Pool>) -> Vec<f32> {
        let cfg = &self.cfg;
        let (s, p, d) = (img.side, cfg.dino_patch, cfg.dino_dim);
        let g = s / p;
        let np = g * g;
        let nx = 1 + cfg.dino_registers;
        let n = nx + np;
        let dd = d * taken.len();
        let dl = self.dino.rgba.rows();
        let dc = dd + dl;
        let mut cat = vec![0f32; n * dd];
        for t in 0..n {
            for (li, l) in taken.iter().enumerate() {
                cat[t * dd + li * d..t * dd + (li + 1) * d].copy_from_slice(&l[t * d..(t + 1) * d]);
            }
        }
        let cat = Norm::plain(1e-5).apply(&cat, n, dd, pool);
        let cols = self.rgba_cols(img);
        let learned = lin_apply(&self.dino.rgba, &cols, np, pool);
        let mut out = vec![0f32; n * dc];
        for t in 0..n {
            out[t * dc..t * dc + dd].copy_from_slice(&cat[t * dd..(t + 1) * dd]);
            let src = if t < nx { &self.dino.pads[t * dl..(t + 1) * dl] } else { &learned[(t - nx) * dl..(t - nx + 1) * dl] };
            out[t * dc + dd..(t + 1) * dc].copy_from_slice(src);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// stage 3: the mean-flow transformer

pub(crate) struct DitBlock {
    pub(crate) n1: Vec<f32>,
    pub(crate) n2: Vec<f32>,
    pub(crate) qkv: LazyLin,
    pub(crate) out: LazyLin,
    pub(crate) qn: Vec<f32>,
    pub(crate) kn: Vec<f32>,
    pub(crate) attn_scale: Vec<f32>,
    pub(crate) mlp_scale: Vec<f32>,
    pub(crate) w1: LazyLin,
    pub(crate) w2: LazyLin,
    pub(crate) w3: LazyLin,
}

pub(crate) struct TimeEmb {
    freqs: Vec<f32>,
    l1: LazyLin,
    l2: LazyLin,
}

impl TimeEmb {
    /// `[cos(t·f), sin(t·f)]` → Linear → SiLU → Linear.
    fn apply(&self, t: f32) -> Vec<f32> {
        let mut e: Vec<f32> = self.freqs.iter().map(|&f| (t * f).cos()).collect();
        e.extend(self.freqs.iter().map(|&f| (t * f).sin()));
        let mut h = self.l1.apply(&e, 1, None);
        for v in h.iter_mut() {
            *v = silu(*v);
        }
        self.l2.apply(&h, 1, None)
    }
}

pub(crate) struct Dit {
    pub(crate) z_proj: LazyLin,
    pub(crate) pos: Vec<f32>,
    pub(crate) cond_pos: Vec<f32>,
    pub(crate) y_fc1: LazyLin,
    pub(crate) y_fc2: LazyLin,
    pub(crate) time: Vec<TimeEmb>,
    pub(crate) blocks: Vec<DitBlock>,
    pub(crate) fin_norm: Vec<f32>,
    pub(crate) fin: LazyLin,
}

/// RMS epsilons: the blocks' and final layer's norms, and q/k's.
pub(crate) const DIT_RMS_EPS: f32 = 1e-6;
pub(crate) const QK_RMS_EPS: f32 = 1e-8;

impl Dit {
    fn load(m: &Arc<CmfModel>, cfg: &FlitoConfig) -> Result<Dit, String> {
        let mut blocks = Vec::with_capacity(cfg.dit_blocks);
        for i in 0..cfg.dit_blocks {
            let b = format!("dit.shared_blocks.{i}");
            blocks.push(DitBlock {
                n1: tensor_f32(m, &format!("{b}.norm1.scale"))?,
                n2: tensor_f32(m, &format!("{b}.norm2.scale"))?,
                qkv: lin(m, &format!("{b}.attn.linear_qkv"))?,
                out: lin(m, &format!("{b}.attn.linear_out"))?,
                qn: tensor_f32(m, &format!("{b}.attn.rmsnorm_q.scale"))?,
                kn: tensor_f32(m, &format!("{b}.attn.rmsnorm_k.scale"))?,
                attn_scale: tensor_f32(m, &format!("{b}.attn_scale"))?,
                mlp_scale: tensor_f32(m, &format!("{b}.mlp_scale"))?,
                w1: lin(m, &format!("{b}.mlp.w1"))?,
                w2: lin(m, &format!("{b}.mlp.w2"))?,
                w3: lin(m, &format!("{b}.mlp.w3"))?,
            });
        }
        let mut time = Vec::new();
        for name in ["time_start", "time_end", "time_delta"] {
            let p = format!("dit.time_embedder_dict.{name}");
            time.push(TimeEmb {
                freqs: tensor_f32(m, &format!("{p}.freqs"))?,
                l1: lin(m, &format!("{p}.mlp.0"))?,
                l2: lin(m, &format!("{p}.mlp.2"))?,
            });
        }
        Ok(Dit {
            z_proj: lin(m, "dit.z_proj")?,
            pos: tensor_f32(m, "dit.pos_mtx")?,
            cond_pos: tensor_f32(m, "dit.cond_pos_mtx")?,
            y_fc1: lin(m, "dit.cond_embedder.y_proj.fc1")?,
            y_fc2: lin(m, "dit.cond_embedder.y_proj.fc2")?,
            time,
            blocks,
            fin_norm: tensor_f32(m, "dit.modality_final_layers.0.norm.scale")?,
            fin: lin(m, "dit.modality_final_layers.0.linear")?,
        })
    }
}

impl Flito {
    /// The transformer's input sequence `[nl + nc + nt, hidden]`: latents,
    /// image tokens (left zero here), time tokens.
    pub(crate) fn dit_input_bare(&self, x0: &[f32], nc: usize, t0: f32, t1: f32) -> Vec<f32> {
        let cfg = &self.cfg;
        let pool = self.pool.as_deref();
        let dit = &self.dit;
        let hd = cfg.dit_hidden;
        let nl = cfg.num_latent;
        let time = self.dit_time_rows(t0, t1);
        let mut x = vec![0f32; (nl + nc) * hd + time.len()];
        let z = lin_apply(&dit.z_proj, x0, nl, pool);
        for i in 0..nl * hd {
            x[i] = z[i] + dit.pos[i];
        }
        x[(nl + nc) * hd..].copy_from_slice(&time);
        x
    }

    /// The time tokens `[nt, hidden]`: start, end and their gap, each
    /// embedded and repeated, plus their positions.
    pub(crate) fn dit_time_rows(&self, t0: f32, t1: f32) -> Arc<Vec<f32>> {
        let key = (t0.to_bits(), t1.to_bits());
        if let Some((k, rows)) = self.time_rows.lock().unwrap().as_ref() {
            if *k == key {
                return rows.clone();
            }
        }
        let rows = Arc::new(self.dit_time_rows_new(t0, t1));
        *self.time_rows.lock().unwrap() = Some((key, rows.clone()));
        rows
    }

    fn dit_time_rows_new(&self, t0: f32, t1: f32) -> Vec<f32> {
        let cfg = &self.cfg;
        let dit = &self.dit;
        let hd = cfg.dit_hidden;
        let nt: usize = cfg.time_tokens.iter().sum();
        let mut x = vec![0f32; nt * hd];
        let times = [t0, t1, t1 - t0];
        let mut ti = 0;
        for (k, &cnt) in cfg.time_tokens.iter().enumerate() {
            let e = dit.time[k].apply(times[k]);
            for _ in 0..cnt {
                for j in 0..hd {
                    x[ti * hd + j] = e[j] + dit.cond_pos[ti * hd + j];
                }
                ti += 1;
            }
        }
        x
    }

    /// The whole input sequence on the host, image tokens embedded.
    pub(crate) fn dit_input(&self, x0: &[f32], cond: &[f32], t0: f32, t1: f32) -> Vec<f32> {
        let cfg = &self.cfg;
        let pool = self.pool.as_deref();
        let hd = cfg.dit_hidden;
        let nl = cfg.num_latent;
        let nc = cond.len() / cfg.dim_cond();
        let mut x = self.dit_input_bare(x0, nc, t0, t1);
        let mut c = lin_apply(&self.dit.y_fc1, cond, nc, pool);
        map_inplace(&mut c, gelu_tanh, pool);
        let c = lin_apply(&self.dit.y_fc2, &c, nc, pool);
        x[nl * hd..(nl + nc) * hd].copy_from_slice(&c);
        x
    }

    /// One transformer block on the host, in place on `x` `[n, hidden]`.
    pub(crate) fn dit_block_host(&self, b: &DitBlock, x: &mut [f32], n: usize) {
        let cfg = &self.cfg;
        let pool = self.pool.as_deref();
        let hd = cfg.dit_hidden;
        let heads = cfg.dit_heads;
        let dh = hd / heads;
        let mut h = x.to_vec();
        rms_rows(&mut h, hd, &b.n1, DIT_RMS_EPS, pool);
        let mut qkv = lin_apply(&b.qkv, &h, n, pool);
        rms_cols(&mut qkv, 3 * hd, 0, hd, &b.qn, QK_RMS_EPS, pool);
        rms_cols(&mut qkv, 3 * hd, hd, hd, &b.kn, QK_RMS_EPS, pool);
        let mut attn = vec![0f32; n * hd];
        let scale = 1.0 / (dh as f32).sqrt();
        attention_host((&qkv, 3 * hd, 0), (&qkv, 3 * hd, hd), (&qkv, 3 * hd, 2 * hd), n, n, heads, dh, scale, &mut attn, pool);
        drop(qkv);
        let o = lin_apply(&b.out, &attn, n, pool);
        add_gated(x, &o, &b.attn_scale, hd, pool);
        let mut h = x.to_vec();
        rms_rows(&mut h, hd, &b.n2, DIT_RMS_EPS, pool);
        let mut g = lin_apply(&b.w1, &h, n, pool);
        let u = lin_apply(&b.w3, &h, n, pool);
        drop(h);
        let ff = g.len() / n;
        {
            let sg = Rows(g.as_mut_ptr());
            pool_rows(pool, n, &|lo, hi| {
                for r in lo..hi {
                    // SAFETY: disjoint rows.
                    let row = unsafe { sg.at(r * ff, ff) };
                    for (a, &bb) in row.iter_mut().zip(&u[r * ff..(r + 1) * ff]) {
                        *a = silu(*a) * bb;
                    }
                }
            });
        }
        let o = lin_apply(&b.w2, &g, n, pool);
        add_gated(x, &o, &b.mlp_scale, hd, pool);
    }

    /// The final layer on the latents' rows: the mean velocity `[nl, 32]`.
    pub(crate) fn dit_head(&self, x: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let pool = self.pool.as_deref();
        let nl = cfg.num_latent;
        let mut h = x[..nl * cfg.dit_hidden].to_vec();
        rms_rows(&mut h, cfg.dit_hidden, &self.dit.fin_norm, DIT_RMS_EPS, pool);
        lin_apply(&self.dit.fin, &h, nl, pool)
    }

    /// One mean-flow step from `t0` to `t1`: `x + (t1 - t0)·u`.
    pub fn dit_step(&self, x0: &[f32], cond: &[f32], t0: f32, t1: f32) -> Vec<f32> {
        let u = match self.device_dit(x0, cond, t0, t1) {
            Some(u) => u,
            None => {
                let nl = self.cfg.num_latent;
                let nc = cond.len() / self.cfg.dim_cond();
                let n = nl + nc + self.cfg.time_tokens.iter().sum::<usize>();
                let mut x = self.dit_input(x0, cond, t0, t1);
                for b in &self.dit.blocks {
                    self.dit_block_host(b, &mut x, n);
                }
                self.dit_head(&x)
            }
        };
        x0.iter().zip(&u).map(|(&a, &v)| a + (t1 - t0) * v).collect()
    }

    /// The whole transformer on a device program, when one runs here.
    fn device_dit(&self, x0: &[f32], cond: &[f32], t0: f32, t1: f32) -> Option<Vec<f32>> {
        let mut t = Instant::now();
        let nc = cond.len() / self.cfg.dim_cond();
        let time = self.dit_time_rows(t0, t1);
        plap(&mut t, "dit time rows (host)");
        let blocks = self.dit.blocks.len();
        let r = self.with_dev(|d| d.dit(x0, &time, cond, nc, blocks));
        plap(&mut t, "dit (device call)");
        r
    }

    /// Normalized latent → the tokenizer's shape tokens.
    pub fn unnormalize(&self, x: &[f32]) -> Vec<f32> {
        x.iter().map(|&v| v * self.cfg.latent_std + self.cfg.latent_mean).collect()
    }
}

// ---------------------------------------------------------------------------
// stage 4b: TRELLIS's sparse-structure decoder (dense 3-D convolutions)

/// A 3-D convolution, kernel 3 (padding 1) or 1, as `[co, ci·k³]` rows.
pub(crate) struct Conv3 {
    pub(crate) w: Vec<f32>,
    pub(crate) b: Vec<f32>,
    pub(crate) ci: usize,
    pub(crate) co: usize,
    pub(crate) k: usize,
}

impl Conv3 {
    fn load(m: &CmfModel, p: &str) -> Result<Conv3, String> {
        let e = m.tensor(&format!("{p}.weight")).ok_or_else(|| format!("missing tensor {p}.weight"))?;
        if e.shape.len() != 5 {
            return Err(format!("{p}.weight: not a 3-D kernel"));
        }
        let (co, ci, k) = (e.shape[0], e.shape[1], e.shape[2]);
        Ok(Conv3 { w: tensor_f32(m, &format!("{p}.weight"))?, b: tensor_f32(m, &format!("{p}.bias"))?, ci, co, k })
    }

    /// `x` `[ci, s, s, s]` → `[co, s, s, s]`.
    pub(crate) fn apply(&self, x: &[f32], s: usize, pool: Option<&Pool>) -> Vec<f32> {
        let (ci, co, k) = (self.ci, self.co, self.k);
        let vox = s * s * s;
        let kk = k * k * k;
        let cols = ci * kk;
        let pad = (k / 2) as isize;
        // output planes in z-slabs whose column panel stays under 64 MB
        let slab = ((16usize << 20) / (cols * s * s)).clamp(1, s);
        let mut out = vec![0f32; co * vox];
        let mut panel = vec![0f32; slab * s * s * cols];
        let mut yt = vec![0f32; slab * s * s * co];
        let mut z0 = 0;
        while z0 < s {
            let zc = slab.min(s - z0);
            let rows = zc * s * s;
            {
                let sp = Rows(panel.as_mut_ptr());
                pool_rows(pool, rows, &|lo, hi| {
                    for r in lo..hi {
                        let z = z0 + r / (s * s);
                        let y = (r / s) % s;
                        let xx = r % s;
                        // SAFETY: disjoint rows.
                        let row = unsafe { sp.at(r * cols, cols) };
                        for c in 0..ci {
                            for dz in 0..k {
                                for dy in 0..k {
                                    for dx in 0..k {
                                        let iz = z as isize + dz as isize - pad;
                                        let iy = y as isize + dy as isize - pad;
                                        let ix = xx as isize + dx as isize - pad;
                                        let v = if iz < 0 || iy < 0 || ix < 0 || iz >= s as isize || iy >= s as isize || ix >= s as isize {
                                            0.0
                                        } else {
                                            x[c * vox + (iz as usize * s + iy as usize) * s + ix as usize]
                                        };
                                        row[c * kk + (dz * k + dy) * k + dx] = v;
                                    }
                                }
                            }
                        }
                    }
                });
            }
            gemm_nt(&panel[..rows * cols], &self.w, &mut yt[..rows * co], rows, cols, co, pool);
            for r in 0..rows {
                let at = z0 * s * s + r;
                for o in 0..co {
                    out[o * vox + at] = yt[r * co + o] + self.b[o];
                }
            }
            z0 += zc;
        }
        out
    }
}

/// LayerNorm over the channels of every voxel (`ChannelLayerNorm32`).
fn channel_norm(x: &[f32], c: usize, vox: usize, w: &[f32], b: &[f32], eps: f64) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    let mut col = vec![0f32; c];
    let mut nc = vec![0f32; c];
    for v in 0..vox {
        for ch in 0..c {
            col[ch] = x[ch * vox + v];
        }
        layer_norm_row(&col, eps, &mut nc);
        for ch in 0..c {
            y[ch * vox + v] = nc[ch] * w[ch] + b[ch];
        }
    }
    y
}

pub(crate) struct Res3 {
    pub(crate) n1: (Vec<f32>, Vec<f32>),
    pub(crate) c1: Conv3,
    pub(crate) n2: (Vec<f32>, Vec<f32>),
    pub(crate) c2: Conv3,
}

pub(crate) enum SsStage {
    Res(Res3),
    /// conv to 8× channels, then a 2× pixel shuffle
    Up(Conv3),
}

pub(crate) struct SsDec {
    pub(crate) input: Conv3,
    pub(crate) middle: Vec<Res3>,
    pub(crate) blocks: Vec<SsStage>,
    pub(crate) out_norm: (Vec<f32>, Vec<f32>),
    pub(crate) out: Conv3,
}

const SS_LN_EPS: f64 = 1e-5;

impl SsDec {
    fn load(m: &CmfModel) -> Result<SsDec, String> {
        let res = |p: &str| -> Result<Res3, String> {
            Ok(Res3 {
                n1: (tensor_f32(m, &format!("{p}.norm1.weight"))?, tensor_f32(m, &format!("{p}.norm1.bias"))?),
                c1: Conv3::load(m, &format!("{p}.conv1"))?,
                n2: (tensor_f32(m, &format!("{p}.norm2.weight"))?, tensor_f32(m, &format!("{p}.norm2.bias"))?),
                c2: Conv3::load(m, &format!("{p}.conv2"))?,
            })
        };
        let mut middle = Vec::new();
        let mut i = 0;
        while m.tensor(&format!("ss.middle_block.{i}.conv1.weight")).is_some() {
            middle.push(res(&format!("ss.middle_block.{i}"))?);
            i += 1;
        }
        let mut blocks = Vec::new();
        let mut i = 0;
        loop {
            let p = format!("ss.blocks.{i}");
            if m.tensor(&format!("{p}.conv1.weight")).is_some() {
                blocks.push(SsStage::Res(res(&p)?));
            } else if m.tensor(&format!("{p}.conv.weight")).is_some() {
                blocks.push(SsStage::Up(Conv3::load(m, &format!("{p}.conv"))?));
            } else {
                break;
            }
            i += 1;
        }
        Ok(SsDec {
            input: Conv3::load(m, "ss.input_layer")?,
            middle,
            blocks,
            out_norm: (tensor_f32(m, "ss.out_layer.0.weight")?, tensor_f32(m, "ss.out_layer.0.bias")?),
            out: Conv3::load(m, "ss.out_layer.2")?,
        })
    }

    fn res_host(r: &Res3, x: &[f32], s: usize, pool: Option<&Pool>) -> Vec<f32> {
        let c = r.c1.ci;
        let vox = s * s * s;
        let mut h = channel_norm(x, c, vox, &r.n1.0, &r.n1.1, SS_LN_EPS);
        map_inplace(&mut h, silu, pool);
        let h = r.c1.apply(&h, s, pool);
        let mut h = channel_norm(&h, r.c1.co, vox, &r.n2.0, &r.n2.1, SS_LN_EPS);
        map_inplace(&mut h, silu, pool);
        let mut h = r.c2.apply(&h, s, pool);
        add_into(&mut h, x);
        h
    }

    /// `[8, 16³]` latent → `[64³]` occupancy logits, on the host.
    pub(crate) fn decode_host(&self, z: &[f32], s0: usize, pool: Option<&Pool>) -> (Vec<f32>, usize) {
        let mut s = s0;
        let mut h = self.input.apply(z, s, pool);
        for r in &self.middle {
            h = Self::res_host(r, &h, s, pool);
        }
        for b in &self.blocks {
            match b {
                SsStage::Res(r) => h = Self::res_host(r, &h, s, pool),
                SsStage::Up(c) => {
                    let y = c.apply(&h, s, pool);
                    h = pixel_shuffle3(&y, c.co / 8, s);
                    s *= 2;
                }
            }
        }
        let vox = s * s * s;
        let mut h = channel_norm(&h, self.out.ci, vox, &self.out_norm.0, &self.out_norm.1, SS_LN_EPS);
        map_inplace(&mut h, silu, pool);
        (self.out.apply(&h, s, pool), s)
    }
}

/// TRELLIS's `pixel_shuffle_3d(x, 2)`: `[c·8, s³]` → `[c, (2s)³]`, the
/// eight sub-channels ordered (dz, dy, dx).
pub(crate) fn pixel_shuffle3(x: &[f32], c: usize, s: usize) -> Vec<f32> {
    let t = 2 * s;
    let vin = s * s * s;
    let mut out = vec![0f32; c * t * t * t];
    for ch in 0..c {
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let src = &x[(ch * 8 + dz * 4 + dy * 2 + dx) * vin..(ch * 8 + dz * 4 + dy * 2 + dx + 1) * vin];
                    for z in 0..s {
                        for y in 0..s {
                            for xx in 0..s {
                                out[ch * t * t * t + ((2 * z + dz) * t + 2 * y + dy) * t + 2 * xx + dx] = src[(z * s + y) * s + xx];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// the model

pub struct Flito {
    pub cfg: FlitoConfig,
    pub(crate) model: Arc<CmfModel>,
    pub(crate) pool: Option<Arc<Pool>>,
    pub(crate) dino: Dino,
    pub(crate) dit: Dit,
    pub(crate) vox: VoxDec,
    pub(crate) ss: SsDec,
    pub(crate) gs: GsDec,
    /// the device program: not tried yet (None), absent or refused (Some(None))
    dev: std::sync::Mutex<Option<Option<Box<dyn FlitoDevice>>>>,
    /// the time tokens of the last (t0, t1), by their bits
    time_rows: std::sync::Mutex<Option<((u32, u32), Arc<Vec<f32>>)>>,
}

/// What the device's Gaussian decoder gives back.
pub enum GsOut {
    /// the heads' outputs `[n·64, 10]` and `[n·64, 49]`
    Raw(Vec<f32>, Vec<f32>),
    Gaussians(Gaussians),
}

/// FLiTo's stages as a device program (`gpu::flito_prepare`). Each takes the
/// stage's host-built inputs and gives back its outputs.
pub trait FlitoDevice: Send {
    /// The conditioning tokens `[n, 5120]` from DINO's input tokens
    /// `[n, 1024]` (its blocks `take` normed together) and the learned RGBA
    /// patches' columns `[np, 4·p²]`. The device keeps its copy for `dit`.
    fn cond(&mut self, x: &[f32], n: usize, layers: usize, take: &[usize], rgba_cols: &[f32]) -> Result<Vec<f32>, String>;
    /// The generator's mean velocity `[nl, 32]` from the noise `[nl, 32]`,
    /// the time tokens `[nt, hidden]` and the image tokens `[nc, 5120]`.
    fn dit(&mut self, x0: &[f32], time: &[f32], cond: &[f32], nc: usize, blocks: usize) -> Result<Vec<f32>, String>;
    /// The voxel decoder: its queries `[nq, 512]` (the same slice every
    /// call: the device may keep them), the shape latents `[nk, 32]` →
    /// `[nq, 8]`.
    fn vox(&mut self, q: &[f32], lat: &[f32], nk: usize) -> Result<Vec<f32>, String>;
    /// The sparse-structure decoder: `[s³, 8]` → (`[(4s)³]` logits, 4s).
    fn ss(&mut self, z: &[f32], s: usize) -> Result<(Vec<f32>, usize), String>;
    /// The Gaussian decoder: point inputs `[n, cols]`, shape tokens
    /// `[nk, 32]`, the two window sets → the heads' raw shape and colour
    /// outputs, or (given the cells) the decoded Gaussians.
    fn gs(&mut self, inp: &[f32], cols: usize, lat: &[f32], nk: usize, windows: [&Windows; 2], cells: Option<&[[f32; 3]]>) -> Result<GsOut, String>;
}

impl Flito {
    /// `f` on the device program (prepared on first use); `None` runs the
    /// host path (no device, or the program refused: said once).
    fn with_dev<R>(&self, f: impl FnOnce(&mut dyn FlitoDevice) -> Result<R, String>) -> Option<R> {
        let mut g = self.dev.lock().unwrap();
        if g.is_none() {
            *g = Some(crate::gpu::flito_prepare(&self.model));
        }
        let d = g.as_mut().unwrap().as_mut()?;
        match f(d.as_mut()) {
            Ok(r) => Some(r),
            Err(e) => {
                tracing::warn!("flito: the device program failed, the host runs on: {e}");
                *g = Some(None);
                None
            }
        }
    }

    pub fn on_device(&self) -> bool {
        let mut g = self.dev.lock().unwrap();
        if g.is_none() {
            *g = Some(crate::gpu::flito_prepare(&self.model));
        }
        g.as_ref().is_some_and(|d| d.is_some())
    }

    pub fn from_cmf(m: &Arc<CmfModel>, pool: Option<Arc<Pool>>) -> Result<Flito, String> {
        if !is_flito(m) {
            return Err("not a FLiTo container (pack one with `cortiq sculpt-pack`)".into());
        }
        let cfg = FlitoConfig::from_cmf(m)?;
        Ok(Flito {
            dino: Dino::load(m, &cfg)?,
            dit: Dit::load(m, &cfg)?,
            vox: VoxDec::load(m)?,
            ss: SsDec::load(m)?,
            gs: GsDec::load(m)?,
            dev: std::sync::Mutex::new(None),
            time_rows: std::sync::Mutex::new(None),
            cfg,
            model: m.clone(),
            pool,
        })
    }

    pub fn model(&self) -> &Arc<CmfModel> {
        &self.model
    }
}

/// Seconds of each stage of one picture.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Timings {
    pub prepare: f64,
    pub encode: f64,
    pub generate: f64,
    pub voxels: f64,
    pub gaussians: f64,
    pub total: f64,
}

fn lap(t: &mut Instant) -> f64 {
    let s = t.elapsed().as_secs_f64();
    *t = Instant::now();
    s
}

/// `CMF_FLITO_PROF=1`: the host's share of each stage, printed.
fn prof() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_FLITO_PROF").as_deref() == Ok("1"))
}

fn plap(t: &mut Instant, what: &str) {
    if prof() {
        eprintln!("flito {what}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    *t = Instant::now();
}

/// Intermediate tensors of one run, for checks against the reference.
#[derive(Default)]
pub struct Trace {
    pub cond: Vec<f32>,
    pub latent: Vec<f32>,
    pub ss: Vec<f32>,
    pub logits: Vec<f32>,
    pub shape: Vec<f32>,
    pub color: Vec<f32>,
}

/// One picture's result.
pub struct Sculpted {
    pub gaussians: Gaussians,
    pub cells: Vec<[f32; 3]>,
    pub timings: Timings,
    pub trace: Option<Trace>,
}

impl Flito {
    /// The whole pipeline: prepared picture + start noise `[8192, 32]`.
    pub fn sculpt(&self, img: &Prepared, noise: &[f32], keep_trace: bool) -> Result<Sculpted, String> {
        let cfg = &self.cfg;
        let pool = self.pool.as_deref();
        if noise.len() != cfg.num_latent * cfg.dim_latent {
            return Err(format!("the noise has {} values, the generator takes {}", noise.len(), cfg.num_latent * cfg.dim_latent));
        }
        let mut tm = Timings::default();
        let t0 = Instant::now();
        let mut t = Instant::now();
        let cond = self.cond_tokens(img);
        tm.encode = lap(&mut t);
        let (ta, tb) = (cfg.t_eps, 1.0f32);
        let x1 = self.dit_step(noise, &cond, ta, tb);
        let lat = self.unnormalize(&x1);
        tm.generate = lap(&mut t);
        let ss = self.vox_decode(&lat);
        let (logits, side) = self.ss_decode(&ss);
        let cells = occupied_cells(&logits, side);
        tm.voxels = lap(&mut t);
        if cells.is_empty() {
            return Err("the decoder found no occupied cell: nothing to build".into());
        }
        let (gaussians, shape, color) = if keep_trace {
            let (shape, color) = self.gs_decode(&cells, &lat);
            (decode_gaussians_on(&cells, &shape, &color, pool), shape, color)
        } else {
            (self.gaussians(&cells, &lat), Vec::new(), Vec::new())
        };
        tm.gaussians = lap(&mut t);
        tm.total = t0.elapsed().as_secs_f64();
        let trace = keep_trace.then(|| Trace { cond, latent: lat, ss, logits, shape, color });
        Ok(Sculpted { gaussians, cells, timings: tm, trace })
    }

    /// Stage 2, on the device when a program runs here.
    pub fn cond_tokens(&self, img: &Prepared) -> Vec<f32> {
        let mut t = Instant::now();
        let x = self.dino_tokens(img);
        plap(&mut t, "dino tokens (host)");
        let n = x.len() / self.cfg.dino_dim;
        let (layers, take) = (self.dino.blocks.len(), self.cfg.dino_take.clone());
        let cols = self.rgba_cols(img);
        if let Some(c) = self.with_dev(|d| d.cond(&x, n, layers, &take, &cols)) {
            plap(&mut t, "cond tokens (device call)");
            return c;
        }
        let taken = self.dino_blocks_host(x);
        plap(&mut t, "dino blocks");
        let c = self.assemble_cond(&taken, img, self.pool.as_deref());
        plap(&mut t, "cond assembly (host)");
        c
    }

    /// Stage 4a: `[8, res³]`, channel-major.
    pub fn vox_decode(&self, lat: &[f32]) -> Vec<f32> {
        let pool = self.pool.as_deref();
        let nl = self.cfg.num_latent;
        let n = self.vox.res * self.vox.res * self.vox.res;
        let q = self.vox.q_once.get_or_init(|| self.vox.make_queries(pool));
        match self.with_dev(|d| d.vox(q, lat, nl)) {
            Some(o) => {
                let c = o.len() / n;
                let mut ss = vec![0f32; c * n];
                for i in 0..n {
                    for ch in 0..c {
                        ss[ch * n + i] = o[i * c + ch];
                    }
                }
                ss
            }
            None => {
                let tok = lin_apply(&self.vox.input, lat, nl, pool);
                self.vox.decode_host_from(q.clone(), &tok, nl, pool)
            }
        }
    }

    /// Stage 4b: `[8, 16³]` → (`[64³]` logits, 64).
    pub fn ss_decode(&self, ss: &[f32]) -> (Vec<f32>, usize) {
        let s = self.vox.res;
        let n = s * s * s;
        let c = ss.len() / n;
        let mut z = vec![0f32; n * c];
        for ch in 0..c {
            for i in 0..n {
                z[i * c + ch] = ss[ch * n + i];
            }
        }
        match self.with_dev(|d| d.ss(&z, s)) {
            Some(r) => r,
            None => self.ss.decode_host(ss, s, self.pool.as_deref()),
        }
    }

    /// Stage 5: the heads' raw outputs.
    pub fn gs_decode(&self, cells: &[[f32; 3]], lat: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let nl = self.cfg.num_latent;
        let mut t = Instant::now();
        let w0 = Windows::of_points(cells, GS_CELL, 0.0);
        let w1 = Windows::of_points(cells, GS_CELL, 0.5 * GS_CELL);
        let inp = self.gs.point_inputs(cells, self.pool.as_deref());
        plap(&mut t, "gaussian windows and inputs (host)");
        let cols = inp.len() / cells.len().max(1);
        match self.with_dev(|d| d.gs(&inp, cols, lat, nl, [&w0, &w1], None)) {
            Some(GsOut::Raw(a, b)) => (a, b),
            _ => self.gs.decode_host(cells, lat, nl, self.pool.as_deref()),
        }
    }

    /// Stages 5 and 6: the cells' Gaussians, decoded on the device when a
    /// program runs here.
    pub fn gaussians(&self, cells: &[[f32; 3]], lat: &[f32]) -> Gaussians {
        let nl = self.cfg.num_latent;
        let mut t = Instant::now();
        let w0 = Windows::of_points(cells, GS_CELL, 0.0);
        let w1 = Windows::of_points(cells, GS_CELL, 0.5 * GS_CELL);
        let inp = self.gs.point_inputs(cells, self.pool.as_deref());
        plap(&mut t, "gaussian windows and inputs (host)");
        let cols = inp.len() / cells.len().max(1);
        let (shape, color) = match self.with_dev(|d| d.gs(&inp, cols, lat, nl, [&w0, &w1], Some(cells))) {
            Some(GsOut::Gaussians(g)) => return g,
            Some(GsOut::Raw(a, b)) => (a, b),
            None => self.gs.decode_host(cells, lat, nl, self.pool.as_deref()),
        };
        let g = decode_gaussians_on(cells, &shape, &color, self.pool.as_deref());
        plap(&mut t, "gaussian decode (host)");
        g
    }
}

// ---------------------------------------------------------------------------
// the tokenizer's perceivers (stage 4a and 5)

/// The perceivers' feed-forward layers: timm's (GELU tanh, biases) or
/// xformers' packed SwiGLU (`w12` = [gate | value], no biases).
pub(crate) enum Mlp {
    Timm { fc1: LazyLin, fc2: LazyLin },
    Swi { w12: LazyLin, w3: LazyLin },
}

impl Mlp {
    fn load(m: &Arc<CmfModel>, p: &str) -> Result<Mlp, String> {
        if m.tensor(&format!("{p}.w12.weight")).is_some() {
            Ok(Mlp::Swi { w12: lin(m, &format!("{p}.w12"))?, w3: lin(m, &format!("{p}.w3"))? })
        } else {
            Ok(Mlp::Timm { fc1: lin(m, &format!("{p}.fc1"))?, fc2: lin(m, &format!("{p}.fc2"))? })
        }
    }

    pub(crate) fn apply(&self, x: &[f32], n: usize, pool: Option<&Pool>) -> Vec<f32> {
        match self {
            Mlp::Timm { fc1, fc2 } => {
                let mut h = lin_apply(fc1, x, n, pool);
                map_inplace(&mut h, gelu_tanh, pool);
                lin_apply(fc2, &h, n, pool)
            }
            Mlp::Swi { w12, w3 } => {
                let h = lin_apply(w12, x, n, pool);
                let f = h.len() / n / 2;
                let mut a = vec![0f32; n * f];
                {
                    let sa = Rows(a.as_mut_ptr());
                    pool_rows(pool, n, &|lo, hi| {
                        for r in lo..hi {
                            // SAFETY: disjoint rows.
                            let row = unsafe { sa.at(r * f, f) };
                            let src = &h[r * 2 * f..(r + 1) * 2 * f];
                            for j in 0..f {
                                row[j] = silu(src[j]) * src[f + j];
                            }
                        }
                    });
                }
                lin_apply(w3, &a, n, pool)
            }
        }
    }
}

/// Cross-attention of the perceivers: layer-normed queries and keys/values
/// (eps 1e-5), projections, whole-vector RMS norms on q and k (eps 1e-8).
pub(crate) struct CrossAttn {
    pub(crate) lnq: Norm,
    pub(crate) lnkv: Norm,
    pub(crate) q: LazyLin,
    pub(crate) kv: LazyLin,
    pub(crate) qn: Vec<f32>,
    pub(crate) kn: Vec<f32>,
    pub(crate) out: LazyLin,
}

impl CrossAttn {
    fn load(m: &Arc<CmfModel>, p: &str) -> Result<CrossAttn, String> {
        Ok(CrossAttn {
            lnq: Norm::affine(m, &format!("{p}.layernorm_q"), 1e-5)?,
            lnkv: Norm::affine(m, &format!("{p}.layernorm_kv"), 1e-5)?,
            q: lin(m, &format!("{p}.linear_q"))?,
            kv: lin(m, &format!("{p}.linear_kv"))?,
            qn: tensor_f32(m, &format!("{p}.rmsnorm_q.scale"))?,
            kn: tensor_f32(m, &format!("{p}.rmsnorm_k.scale"))?,
            out: lin(m, &format!("{p}.linear_out"))?,
        })
    }

    /// The keys and values `[nk, 2·D]`, normed; the same for every query set.
    pub(crate) fn keys(&self, kv: &[f32], nk: usize, dkv: usize, pool: Option<&Pool>) -> Vec<f32> {
        let h = self.lnkv.apply(kv, nk, dkv, pool);
        let mut kv = lin_apply(&self.kv, &h, nk, pool);
        let d = self.qn.len();
        rms_cols(&mut kv, 2 * d, 0, d, &self.kn, QK_RMS_EPS, pool);
        kv
    }

    pub(crate) fn apply(&self, x: &[f32], nq: usize, kv: &[f32], nk: usize, heads: usize, pool: Option<&Pool>) -> Vec<f32> {
        let dx = x.len() / nq;
        let d = self.qn.len();
        let h = self.lnq.apply(x, nq, dx, pool);
        let mut q = lin_apply(&self.q, &h, nq, pool);
        rms_rows(&mut q, d, &self.qn, QK_RMS_EPS, pool);
        let mut o = vec![0f32; nq * d];
        let hd = d / heads;
        attention_host((&q, d, 0), (kv, 2 * d, 0), (kv, 2 * d, d), nq, nk, heads, hd, 1.0 / (hd as f32).sqrt(), &mut o, pool);
        lin_apply(&self.out, &o, nq, pool)
    }
}

pub(crate) struct SelfAttn {
    pub(crate) qkv: LazyLin,
    pub(crate) qn: Vec<f32>,
    pub(crate) kn: Vec<f32>,
    pub(crate) out: LazyLin,
}

impl SelfAttn {
    fn load(m: &Arc<CmfModel>, p: &str) -> Result<SelfAttn, String> {
        Ok(SelfAttn {
            qkv: lin(m, &format!("{p}.linear_qkv"))?,
            qn: tensor_f32(m, &format!("{p}.rmsnorm_q.scale"))?,
            kn: tensor_f32(m, &format!("{p}.rmsnorm_k.scale"))?,
            out: lin(m, &format!("{p}.linear_out"))?,
        })
    }

    /// `[n, 3·D]` projections with q and k normed.
    fn project(&self, x: &[f32], n: usize, pool: Option<&Pool>) -> Vec<f32> {
        let d = self.qn.len();
        let mut qkv = lin_apply(&self.qkv, x, n, pool);
        rms_cols(&mut qkv, 3 * d, 0, d, &self.qn, QK_RMS_EPS, pool);
        rms_cols(&mut qkv, 3 * d, d, d, &self.kn, QK_RMS_EPS, pool);
        qkv
    }

    /// Attention over all `n` tokens, or inside each group of `windows`.
    fn apply(&self, x: &[f32], n: usize, heads: usize, windows: Option<&Windows>, pool: Option<&Pool>) -> Vec<f32> {
        let d = self.qn.len();
        let qkv = self.project(x, n, pool);
        let hd = d / heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut o = vec![0f32; n * d];
        match windows {
            None => attention_host((&qkv, 3 * d, 0), (&qkv, 3 * d, d), (&qkv, 3 * d, 2 * d), n, n, heads, hd, scale, &mut o, pool),
            Some(w) => window_attention(&qkv, d, heads, w, scale, &mut o, pool),
        }
        lin_apply(&self.out, &o, n, pool)
    }
}

/// Token groups of the localized self-attention: `order` lists the tokens
/// window by window, `starts` the offsets (with the end appended).
pub struct Windows {
    pub order: Vec<u32>,
    pub starts: Vec<u32>,
}

impl Windows {
    /// The windows of side `cell` over `xyz` points shifted by `shift`
    /// (`floor((c + shift) / cell)` per axis), sorted by (z, y, x) keys as
    /// the reference's `unique`; inside a window the points keep their order.
    pub fn of_points(xyz: &[[f32; 3]], cell: f32, shift: f32) -> Windows {
        let mut keyed: Vec<((i32, i32, i32), u32)> = xyz
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let k = |c: f32| ((c + shift) / cell).floor() as i32;
                ((k(p[2]), k(p[1]), k(p[0])), i as u32)
            })
            .collect();
        keyed.sort_by_key(|&(k, i)| (k, i));
        let mut order = Vec::with_capacity(keyed.len());
        let mut starts = Vec::new();
        let mut last = None;
        for (k, i) in keyed {
            if last != Some(k) {
                starts.push(order.len() as u32);
                last = Some(k);
            }
            order.push(i);
        }
        starts.push(order.len() as u32);
        Windows { order, starts }
    }

    pub fn count(&self) -> usize {
        self.starts.len() - 1
    }

    pub fn largest(&self) -> usize {
        self.starts.windows(2).map(|w| (w[1] - w[0]) as usize).max().unwrap_or(0)
    }
}

/// Exact attention inside each window, windows spread over the pool.
fn window_attention(qkv: &[f32], d: usize, heads: usize, w: &Windows, scale: f32, out: &mut [f32], pool: Option<&Pool>) {
    let hd = d / heads;
    let so = Rows(out.as_mut_ptr());
    pool_rows(pool, w.count(), &|lo, hi| {
        let mut qh = Vec::new();
        let mut kh = Vec::new();
        let mut vt = Vec::new();
        let mut sc = Vec::new();
        let mut oh = Vec::new();
        for g in lo..hi {
            let idx = &w.order[w.starts[g] as usize..w.starts[g + 1] as usize];
            let m = idx.len();
            qh.resize(m * hd, 0.0);
            kh.resize(m * hd, 0.0);
            vt.resize(hd * m, 0.0);
            sc.resize(m * m, 0.0);
            oh.resize(m * hd, 0.0);
            for h in 0..heads {
                for (a, &t) in idx.iter().enumerate() {
                    let row = &qkv[t as usize * 3 * d..(t as usize + 1) * 3 * d];
                    for j in 0..hd {
                        qh[a * hd + j] = row[h * hd + j] * scale;
                        kh[a * hd + j] = row[d + h * hd + j];
                        vt[j * m + a] = row[2 * d + h * hd + j];
                    }
                }
                host_gemm::gemm_nt(&qh, &kh, &mut sc, m, hd, m, None);
                for r in 0..m {
                    softmax_row(&mut sc[r * m..(r + 1) * m]);
                }
                host_gemm::gemm_nt(&sc, &vt, &mut oh, m, m, hd, None);
                for (a, &t) in idx.iter().enumerate() {
                    // SAFETY: every token belongs to one window: disjoint rows.
                    let dst = unsafe { so.at(t as usize * d + h * hd, hd) };
                    dst.copy_from_slice(&oh[a * hd..(a + 1) * hd]);
                }
            }
        }
    });
}

/// One perceiver block: cross-attention into the latents, its MLP, then
/// self-attention layers (full or windowed) each with its MLP.
pub(crate) struct PercBlock {
    pub(crate) kv_lin: Option<LazyLin>,
    pub(crate) ca: CrossAttn,
    pub(crate) ca_ln: Norm,
    pub(crate) ca_mlp: Mlp,
    pub(crate) sa: Vec<(Norm, SelfAttn, Norm, Mlp)>,
}

impl PercBlock {
    fn load(m: &Arc<CmfModel>, p: &str) -> Result<PercBlock, String> {
        let kvn = format!("{p}.kv_linear");
        let kv_lin = if m.tensor(&format!("{kvn}.weight")).is_some() { Some(lin(m, &kvn)?) } else { None };
        let mut sa = Vec::new();
        let mut i = 0;
        while m.tensor(&format!("{p}.sa_layers.{i}.linear_qkv.weight")).is_some() {
            sa.push((
                Norm::affine(m, &format!("{p}.ln1_layers.{i}"), 1e-6)?,
                SelfAttn::load(m, &format!("{p}.sa_layers.{i}"))?,
                Norm::affine(m, &format!("{p}.ln2_layers.{i}"), 1e-6)?,
                Mlp::load(m, &format!("{p}.mlp_layers.{i}"))?,
            ));
            i += 1;
        }
        Ok(PercBlock {
            kv_lin,
            ca: CrossAttn::load(m, &format!("{p}.ca_layer"))?,
            ca_ln: Norm::affine(m, &format!("{p}.ca_ln"), 1e-6)?,
            ca_mlp: Mlp::load(m, &format!("{p}.ca_mlp"))?,
            sa,
        })
    }

    /// `x` `[nq, dx]` in place; `lat` the latents `[nk, dl]`.
    fn apply(&self, x: &mut [f32], nq: usize, lat: &[f32], nk: usize, heads: usize, windows: &[Option<&Windows>], pool: Option<&Pool>) {
        let dx = x.len() / nq;
        let kv_in;
        let kv_src: &[f32] = match &self.kv_lin {
            Some(l) => {
                kv_in = lin_apply(l, lat, nk, pool);
                &kv_in
            }
            None => lat,
        };
        let keys = self.ca.keys(kv_src, nk, kv_src.len() / nk, pool);
        let o = self.ca.apply(x, nq, &keys, nk, heads, pool);
        drop(keys);
        add_into(x, &o);
        let h = self.ca_ln.apply(x, nq, dx, pool);
        let o = self.ca_mlp.apply(&h, nq, pool);
        add_into(x, &o);
        for (i, (ln1, sa, ln2, mlp)) in self.sa.iter().enumerate() {
            let h = ln1.apply(x, nq, dx, pool);
            let o = sa.apply(&h, nq, heads, windows.get(i).copied().flatten(), pool);
            add_into(x, &o);
            let h = ln2.apply(x, nq, dx, pool);
            let o = mlp.apply(&h, nq, pool);
            add_into(x, &o);
        }
    }
}

/// `[p, sin(p_d·f_j)…, cos(p_d·f_j)…]` (d-major), the raw point first when asked.
fn fourier(p: &[f32], f: &[f32], include_input: bool, out: &mut Vec<f32>) {
    if include_input {
        out.extend_from_slice(p);
    }
    for &c in p {
        for &fj in f {
            out.push((c * fj).sin());
        }
    }
    for &c in p {
        for &fj in f {
            out.push((c * fj).cos());
        }
    }
}

/// Stage 4a: the shape tokens → the sparse-structure latent `[8, 16³]`.
pub(crate) struct VoxDec {
    pub(crate) input: LazyLin,
    pub(crate) init_query: Vec<f32>,
    pub(crate) freqs: Vec<f32>,
    pub(crate) iq_lin: LazyLin,
    pub(crate) blocks: Vec<PercBlock>,
    pub(crate) fin_norm: Norm,
    pub(crate) fin: LazyLin,
    pub(crate) res: usize,
    /// the queries do not depend on the picture: made once
    pub(crate) q_once: std::sync::OnceLock<Vec<f32>>,
}

pub(crate) const VOX_HEADS: usize = 8;
pub(crate) const GS_HEADS: usize = 8;

impl VoxDec {
    fn load(m: &Arc<CmfModel>) -> Result<VoxDec, String> {
        let e = m.tensor("vox.net.init_query").ok_or("missing tensor vox.net.init_query")?;
        let res = e.shape[0];
        let mut blocks = Vec::new();
        let mut i = 0;
        while m.tensor(&format!("vox.net.encoder.blocks.{i}.ca_ln.weight")).is_some() {
            blocks.push(PercBlock::load(m, &format!("vox.net.encoder.blocks.{i}"))?);
            i += 1;
        }
        Ok(VoxDec {
            input: lin(m, "vox.input_linear")?,
            init_query: tensor_f32(m, "vox.net.init_query")?,
            freqs: tensor_f32(m, "vox.net.zyx_pos_encoder.freq_bands")?,
            iq_lin: lin(m, "vox.net.init_query_linear")?,
            blocks,
            fin_norm: Norm::affine(m, "vox.final_layer.norm_final", 1e-6)?,
            fin: lin(m, "vox.final_layer.linear")?,
            res,
            q_once: std::sync::OnceLock::new(),
        })
    }

    /// The learned query grid with its (z, y, x) Fourier positions.
    fn queries(&self, pool: Option<&Pool>) -> Vec<f32> {
        self.q_once.get_or_init(|| self.make_queries(pool)).clone()
    }

    pub(crate) fn make_queries(&self, pool: Option<&Pool>) -> Vec<f32> {
        let r = self.res;
        let n = r * r * r;
        let c = |i: usize| (i as f32 + 0.5) * (2.0 / r as f32) - 1.0;
        let mut pe = Vec::with_capacity(n * (3 + 6 * self.freqs.len()));
        for idx in 0..n {
            let p = [c(idx / (r * r)), c((idx / r) % r), c(idx % r)];
            fourier(&p, &self.freqs, true, &mut pe);
        }
        let mut q = lin_apply(&self.iq_lin, &pe, n, pool);
        add_into(&mut q, &self.init_query);
        q
    }

    /// Shape tokens `[nl, 32]` → `[8, res³]` (channel-major, z y x).
    #[allow(dead_code)]
    pub(crate) fn decode_host(&self, lat: &[f32], nl: usize, pool: Option<&Pool>) -> Vec<f32> {
        let tok = lin_apply(&self.input, lat, nl, pool);
        self.decode_host_from(self.queries(pool), &tok, nl, pool)
    }

    /// From the queries and the embedded shape tokens.
    pub(crate) fn decode_host_from(&self, mut q: Vec<f32>, tok: &[f32], nl: usize, pool: Option<&Pool>) -> Vec<f32> {
        let n = self.res * self.res * self.res;
        for b in &self.blocks {
            b.apply(&mut q, n, tok, nl, VOX_HEADS, &[], pool);
        }
        let d = q.len() / n;
        let h = self.fin_norm.apply(&q, n, d, pool);
        let o = lin_apply(&self.fin, &h, n, pool);
        let c = o.len() / n;
        let mut ss = vec![0f32; c * n];
        for i in 0..n {
            for ch in 0..c {
                ss[ch * n + i] = o[i * c + ch];
            }
        }
        ss
    }
}

/// An output head: LayerNorm → SwiGLU → LayerNorm → linear.
pub(crate) struct Head {
    pub(crate) ln: Norm,
    pub(crate) mlp: Mlp,
    pub(crate) fin_norm: Norm,
    pub(crate) fin: LazyLin,
}

impl Head {
    fn load(m: &Arc<CmfModel>, p: &str) -> Result<Head, String> {
        Ok(Head {
            ln: Norm::affine(m, &format!("{p}.0"), 1e-6)?,
            mlp: Mlp::load(m, &format!("{p}.1"))?,
            fin_norm: Norm::affine(m, &format!("{p}.2.norm_final"), 1e-6)?,
            fin: lin(m, &format!("{p}.2.linear"))?,
        })
    }

    pub(crate) fn apply(&self, x: &[f32], n: usize, pool: Option<&Pool>) -> Vec<f32> {
        let d = x.len() / n;
        let h = self.ln.apply(x, n, d, pool);
        let h = self.mlp.apply(&h, n, pool);
        let h = self.fin_norm.apply(&h, n, h.len() / n, pool);
        lin_apply(&self.fin, &h, n, pool)
    }
}

/// Stage 5: cells + shape tokens → 64 Gaussians per cell.
pub(crate) struct GsDec {
    pub(crate) freqs: Vec<f32>,
    pub(crate) point_linear: LazyLin,
    pub(crate) point_mlp: Head,
    pub(crate) blocks: Vec<PercBlock>,
    pub(crate) shape: Head,
    pub(crate) color: Head,
}

/// The windows' side and the Gaussians' constants of this release.
pub(crate) const GS_CELL: f32 = 0.25;
pub(crate) const GS_PER_CELL: usize = 64;
pub(crate) const REGION_SCALING: f32 = 0.05;
pub(crate) const SCALING_SCALAR: f32 = 0.01;
pub(crate) const MIN_SCALING: f32 = 0.001;
pub(crate) const OPACITY_BIAS: f32 = 0.1;

impl GsDec {
    fn load(m: &Arc<CmfModel>) -> Result<GsDec, String> {
        let mut blocks = Vec::new();
        let mut i = 0;
        while m.tensor(&format!("gs.perceiver.blocks.{i}.ca_ln.weight")).is_some() {
            blocks.push(PercBlock::load(m, &format!("gs.perceiver.blocks.{i}"))?);
            i += 1;
        }
        Ok(GsDec {
            freqs: tensor_f32(m, "gs.xyz_encoding.freq_bands")?,
            point_linear: lin(m, "gs.point_linear")?,
            point_mlp: Head::load(m, "gs.point_mlp")?,
            blocks,
            shape: Head::load(m, "gs.gs_output_shape_mlp")?,
            color: Head::load(m, "gs.gs_output_color_mlp")?,
        })
    }

    /// The cells' inputs `[n, 195]`: the point and its Fourier features.
    pub(crate) fn point_inputs(&self, xyz: &[[f32; 3]], pool: Option<&Pool>) -> Vec<f32> {
        let w = 3 + 6 * self.freqs.len();
        let mut inp = vec![0f32; xyz.len() * w];
        let po = Raw(inp.as_mut_ptr());
        pool_rows(pool, xyz.len(), &|lo, hi| {
            // SAFETY: rows lo..hi are this call's alone.
            let out = unsafe { po.at(lo * w, (hi - lo) * w) };
            let mut row = Vec::with_capacity(w);
            for (r, p) in xyz[lo..hi].iter().enumerate() {
                row.clear();
                row.extend_from_slice(p);
                fourier(p, &self.freqs, false, &mut row);
                out[r * w..(r + 1) * w].copy_from_slice(&row);
            }
        });
        inp
    }

    /// The queries of the cells `[n, 512]`.
    pub(crate) fn queries(&self, xyz: &[[f32; 3]], pool: Option<&Pool>) -> Vec<f32> {
        let n = xyz.len();
        let inp = self.point_inputs(xyz, pool);
        let q = lin_apply(&self.point_linear, &inp, n, pool);
        self.point_mlp.apply(&q, n, pool)
    }

    /// Raw shape `[n, 640]` and colour `[n, 3136]` outputs, on the host.
    pub(crate) fn decode_host(&self, xyz: &[[f32; 3]], lat: &[f32], nl: usize, pool: Option<&Pool>) -> (Vec<f32>, Vec<f32>) {
        let n = xyz.len();
        let mut q = self.queries(xyz, pool);
        let w0 = Windows::of_points(xyz, GS_CELL, 0.0);
        let w1 = Windows::of_points(xyz, GS_CELL, 0.5 * GS_CELL);
        for b in &self.blocks {
            b.apply(&mut q, n, lat, nl, GS_HEADS, &[Some(&w0), Some(&w1)], pool);
        }
        (self.shape.apply(&q, n, pool), self.color.apply(&q, n, pool))
    }
}

// ---------------------------------------------------------------------------
// the Gaussians

/// Degree-3 Gaussians in the model's z-up frame.
#[derive(Clone, Default)]
pub struct Gaussians {
    pub xyz: Vec<[f32; 3]>,
    /// unit quaternions, w first
    pub rot: Vec<[f32; 4]>,
    pub scale: Vec<[f32; 3]>,
    pub opacity: Vec<f32>,
    /// the opacity's logit before the sigmoid (`raw + 0.1`)
    pub opacity_logit: Vec<f32>,
    /// spherical-harmonic coefficients, coefficient-major, RGB inner
    pub sh: Vec<[f32; 48]>,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The reference's `decode_gs` on the raw head outputs.
pub fn decode_gaussians(cells: &[[f32; 3]], shape: &[f32], color: &[f32]) -> Gaussians {
    decode_gaussians_on(cells, shape, color, None)
}

/// A raw pointer the pool's threads write disjoint runs through.
struct Raw<T>(*mut T);
// SAFETY: only ever used for disjoint ranges, one thread each.
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}
impl<T> Raw<T> {
    /// # Safety
    /// `off..off + len` lies inside the allocation and no other thread touches it.
    #[allow(clippy::mut_from_ref)]
    unsafe fn at(&self, off: usize, len: usize) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}

/// `decode_gaussians` with the cells split over the pool's threads.
pub fn decode_gaussians_on(cells: &[[f32; 3]], shape: &[f32], color: &[f32], pool: Option<&Pool>) -> Gaussians {
    let n = cells.len();
    let g = GS_PER_CELL;
    let total = n * g;
    let mut out = Gaussians {
        xyz: vec![[0f32; 3]; total],
        rot: vec![[0f32; 4]; total],
        scale: vec![[0f32; 3]; total],
        opacity: vec![0f32; total],
        opacity_logit: vec![0f32; total],
        sh: vec![[0f32; 48]; total],
    };
    {
        let (px, pr, ps) = (Raw(out.xyz.as_mut_ptr()), Raw(out.rot.as_mut_ptr()), Raw(out.scale.as_mut_ptr()));
        let (po, pl, ph) = (Raw(out.opacity.as_mut_ptr()), Raw(out.opacity_logit.as_mut_ptr()), Raw(out.sh.as_mut_ptr()));
        pool_rows(pool, n, &|lo, hi| {
            // SAFETY: the cells' Gaussians are disjoint runs of every array.
            let (xyz, rot, scale) = unsafe { (px.at(lo * g, (hi - lo) * g), pr.at(lo * g, (hi - lo) * g), ps.at(lo * g, (hi - lo) * g)) };
            let (op, ol, sh) = unsafe { (po.at(lo * g, (hi - lo) * g), pl.at(lo * g, (hi - lo) * g), ph.at(lo * g, (hi - lo) * g)) };
            for ci in lo..hi {
                let c = cells[ci];
                for k in 0..g {
                    let (i, j) = (ci * g + k, (ci - lo) * g + k);
                    let s = &shape[i * 10..(i + 1) * 10];
                    let col = &color[i * 49..(i + 1) * 49];
                    xyz[j] = [0, 1, 2].map(|d| (sigmoid(s[d]) * 2.0 - 1.0) * REGION_SCALING + c[d]);
                    let q = [s[3], s[4], s[5], s[6]];
                    let nq = (q.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
                    rot[j] = q.map(|v| v / nq);
                    scale[j] = [7, 8, 9].map(|d| {
                        let v = sigmoid(s[d]) * SCALING_SCALAR;
                        (v * v + MIN_SCALING * MIN_SCALING).sqrt()
                    });
                    let z = col[0] + OPACITY_BIAS;
                    ol[j] = z;
                    op[j] = sigmoid(z);
                    sh[j].copy_from_slice(&col[1..49]);
                }
            }
        });
    }
    out
}

impl Gaussians {
    pub fn len(&self) -> usize {
        self.xyz.len()
    }

    pub fn is_empty(&self) -> bool {
        self.xyz.is_empty()
    }

    /// The reference demo's binary PLY: 62 floats a vertex.
    pub fn write_ply(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        let mut h = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\n", self.len());
        for p in ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] {
            h.push_str(&format!("property float {p}\n"));
        }
        for i in 0..45 {
            h.push_str(&format!("property float f_rest_{i}\n"));
        }
        h.push_str("property float opacity\n");
        for i in 0..3 {
            h.push_str(&format!("property float scale_{i}\n"));
        }
        for i in 0..4 {
            h.push_str(&format!("property float rot_{i}\n"));
        }
        h.push_str("end_header\n");
        w.write_all(h.as_bytes())?;
        let mut buf = Vec::with_capacity(62 * 4 * 4096);
        for i in 0..self.len() {
            let mut v = [0f32; 62];
            v[..3].copy_from_slice(&self.xyz[i]);
            let sh = &self.sh[i];
            v[6..9].copy_from_slice(&sh[..3]);
            for ch in 0..3 {
                for c in 1..16 {
                    v[9 + ch * 15 + (c - 1)] = sh[c * 3 + ch];
                }
            }
            let p = self.opacity[i];
            v[54] = (p / (1.0 - p)).ln();
            for d in 0..3 {
                v[55 + d] = self.scale[i][d].ln();
            }
            v[58..62].copy_from_slice(&self.rot[i]);
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            if buf.len() >= 62 * 4 * 4096 {
                w.write_all(&buf)?;
                buf.clear();
            }
        }
        w.write_all(&buf)
    }
}

/// The occupied cells of `[s³]` logits (z, y, x), listed x-major then y,
/// z fastest, as cell centres in [-1, 1].
pub fn occupied_cells(logits: &[f32], s: usize) -> Vec<[f32; 3]> {
    let mut out = Vec::new();
    let c = |i: usize| (i as f32 + 0.5) * (2.0 / s as f32) - 1.0;
    for ix in 0..s {
        for iy in 0..s {
            for iz in 0..s {
                if sigmoid(logits[(iz * s + iy) * s + ix]) >= 0.5 {
                    out.push([c(ix), c(iy), c(iz)]);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// stage 1: the picture

/// OpenCV's `INTER_AREA` resize of one axis as (source, weight) taps per
/// destination index, for a square side `src` → `dst`.
fn area_taps(src: usize, dst: usize) -> Vec<Vec<(usize, f64)>> {
    let scale = src as f64 / dst as f64;
    let mut taps = vec![Vec::new(); dst];
    if src == dst {
        for (d, t) in taps.iter_mut().enumerate() {
            t.push((d, 1.0));
        }
    } else if scale >= 1.0 {
        // computeResizeAreaTab (weights are f32 there)
        for (d, t) in taps.iter_mut().enumerate() {
            let fsx1 = d as f64 * scale;
            let fsx2 = fsx1 + scale;
            let cell = scale.min(src as f64 - fsx1);
            let mut sx1 = fsx1.ceil() as isize;
            let sx2 = (fsx2.floor() as isize).min(src as isize - 1);
            sx1 = sx1.min(sx2);
            if sx1 as f64 - fsx1 > 1e-3 {
                t.push(((sx1 - 1) as usize, ((sx1 as f64 - fsx1) / cell) as f32 as f64));
            }
            for sx in sx1..sx2 {
                t.push((sx as usize, (1.0 / cell) as f32 as f64));
            }
            if fsx2 - sx2 as f64 > 1e-3 {
                t.push((sx2 as usize, ((fsx2 - sx2 as f64).min(1.0).min(cell) / cell) as f32 as f64));
            }
        }
    } else {
        // upscaling: the linear rule with area-style fractions
        let inv = dst as f64 / src as f64;
        for (d, t) in taps.iter_mut().enumerate() {
            let mut sx = (d as f64 * scale).floor() as isize;
            let mut fx = ((d + 1) as f64 - (sx + 1) as f64 * inv) as f32;
            fx = if fx <= 0.0 { 0.0 } else { fx - fx.floor() };
            if sx < 0 {
                fx = 0.0;
                sx = 0;
            }
            if sx >= src as isize - 1 {
                fx = 0.0;
                sx = src as isize - 1;
            }
            let sx = sx as usize;
            t.push((sx, (1.0 - fx) as f64));
            if fx > 0.0 {
                t.push((sx + 1, fx as f64));
            }
        }
    }
    taps
}

fn resize_plane(src: &[f64], s: usize, taps: &[Vec<(usize, f64)>]) -> Vec<f64> {
    let d = taps.len();
    let mut tmp = vec![0f64; s * d];
    for y in 0..s {
        for (x, t) in taps.iter().enumerate() {
            tmp[y * d + x] = t.iter().map(|&(i, w)| w * src[y * s + i]).sum();
        }
    }
    let mut out = vec![0f64; d * d];
    for (y, t) in taps.iter().enumerate() {
        for x in 0..d {
            out[y * d + x] = t.iter().map(|&(i, w)| w * tmp[i * d + x]).sum();
        }
    }
    out
}

/// The reference demo's preparation of a straight RGBA picture `[h, w, 4]`:
/// crop to the opaque part (alpha > 0.8) around the image centre, pad to
/// a square it fills by 80 %, area-resize to `side`, premultiply.
pub fn prepare_rgba(rgba: &[u8], w: usize, h: usize, side: usize) -> Result<Prepared, String> {
    if rgba.len() != w * h * 4 {
        return Err("the picture's size does not match its pixels".into());
    }
    let opaque = |x: usize, y: usize| rgba[(y * w + x) * 4 + 3] as f32 / 255.0 > 0.8;
    let rows: Vec<usize> = (0..h).filter(|&y| (0..w).any(|x| opaque(x, y))).collect();
    let cols: Vec<usize> = (0..w).filter(|&x| (0..h).any(|y| opaque(x, y))).collect();
    if rows.is_empty() || cols.is_empty() {
        return Err("the picture has no opaque object (alpha > 0.8 nowhere)".into());
    }
    let (y_min, y_max) = (rows[0] as f64, *rows.last().unwrap() as f64);
    let (x_min, x_max) = (cols[0] as f64, *cols.last().unwrap() as f64);
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let b = 2.0 * (x_max - cx).abs().max((x_min - cx).abs()).max((y_max - cy).abs()).max((y_min - cy).abs());
    let s = (b / 0.8) as i64;
    let pad = s as f64 - b;
    let (px, py) = (pad * 0.5, pad * 0.5);
    let x1 = (cx - b / 2.0 - px) as i64;
    let y1 = (cy - b / 2.0 - py) as i64;
    let (x2, y2) = (x1 + s, y1 + s);
    if s <= 0 {
        return Err("the object is too small".into());
    }
    let s = s as usize;
    // the S×S straight RGBA, zero outside the picture
    let n = s * s;
    let mut a = vec![0f64; n];
    let mut pm = [vec![0f64; n], vec![0f64; n], vec![0f64; n]];
    for yy in 0..s {
        let sy = y1 + yy as i64;
        if sy < 0 || sy >= h as i64 || sy >= y2 {
            continue;
        }
        for xx in 0..s {
            let sx = x1 + xx as i64;
            if sx < 0 || sx >= w as i64 || sx >= x2 {
                continue;
            }
            let p = &rgba[(sy as usize * w + sx as usize) * 4..][..4];
            let al = p[3] as f64 / 255.0;
            a[yy * s + xx] = al;
            for c in 0..3 {
                pm[c][yy * s + xx] = p[c] as f64 / 255.0 * al;
            }
        }
    }
    let taps = area_taps(s, side);
    let a2: Vec<f64> = resize_plane(&a, s, &taps).into_iter().map(|v| v.clamp(0.0, 1.0)).collect();
    let hw = side * side;
    let mut rgb = vec![0f32; 3 * hw];
    let alpha: Vec<f32> = a2.iter().map(|&v| v as f32).collect();
    for c in 0..3 {
        let p2 = resize_plane(&pm[c], s, &taps);
        for i in 0..hw {
            let straight = if a2[i] >= 1.0 / 255.0 { (p2[i] / a2[i]).clamp(0.0, 1.0) } else { 0.0 };
            rgb[c * hw + i] = straight as f32 * alpha[i];
        }
    }
    Ok(Prepared { side, rgb, alpha })
}

/// Standard normal noise (SplitMix64 + Box-Muller).
pub fn gauss_noise(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = crate::sampler::SplitMix64::new(seed);
    let mut u = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let (a, b) = (u().max(1e-300), u());
        let r = (-2.0 * a.ln()).sqrt();
        let ang = 2.0 * std::f64::consts::PI * b;
        out.push((r * ang.cos()) as f32);
        if out.len() < n {
            out.push((r * ang.sin()) as f32);
        }
    }
    out
}

/// A cut-out picture as straight RGBA bytes `(pixels, width, height)`.
pub fn decode_rgba(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("image decode failed: {e}"))?;
    let rgba = img.to_rgba8();
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    let px = rgba.into_raw();
    if !px.chunks_exact(4).any(|p| p[3] != 255) {
        return Err("the picture has no transparent background; cut the object out first (an RGBA PNG or WebP)".into());
    }
    Ok((px, w, h))
}

/// A small CPU splatting renderer for previews and checks: the usual
/// projected-covariance (EWA) Gaussians, depth-sorted, blended front to
/// back, colours from degree-3 spherical harmonics. The scene is z-up and
/// view 0 looks at it from −y (the reference viewer's front).
pub mod render {
    use super::Gaussians;

    const C0: f32 = 0.282_094_8;
    const C1: f32 = 0.488_602_5;
    const C2: [f32; 5] = [1.092_548_4, -1.092_548_4, 0.315_391_57, -1.092_548_4, 0.546_274_2];
    const C3: [f32; 7] = [-0.590_043_6, 2.890_611_4, -0.457_045_8, 0.373_176_33, -0.457_045_8, 1.445_305_7, -0.590_043_6];

    fn sh_color(sh: &[f32; 48], d: [f32; 3]) -> [f32; 3] {
        let (x, y, z) = (d[0], d[1], d[2]);
        let (xx, yy, zz, xy, yz, xz) = (x * x, y * y, z * z, x * y, y * z, x * z);
        let b = [
            C0,
            -C1 * y,
            C1 * z,
            -C1 * x,
            C2[0] * xy,
            C2[1] * yz,
            C2[2] * (2.0 * zz - xx - yy),
            C2[3] * xz,
            C2[4] * (xx - yy),
            C3[0] * y * (3.0 * xx - yy),
            C3[1] * xy * z,
            C3[2] * y * (4.0 * zz - xx - yy),
            C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            C3[4] * x * (4.0 * zz - xx - yy),
            C3[5] * z * (xx - yy),
            C3[6] * x * (xx - 3.0 * yy),
        ];
        let mut c = [0.5f32; 3];
        for (k, bk) in b.iter().enumerate() {
            for ch in 0..3 {
                c[ch] += bk * sh[k * 3 + ch];
            }
        }
        c.map(|v| v.max(0.0))
    }

    fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }
    fn norm(a: [f32; 3]) -> [f32; 3] {
        let l = dot(a, a).sqrt().max(1e-12);
        a.map(|v| v / l)
    }

    /// A look-at pinhole camera.
    #[derive(Clone, Copy, Debug)]
    pub struct Camera {
        pub eye: [f32; 3],
        pub target: [f32; 3],
        pub fov_deg: f32,
        pub size: usize,
    }

    impl Camera {
        /// On a circle around the origin: azimuth 0 is −y, elevation up from the xy plane.
        pub fn orbit(azimuth_deg: f32, elevation_deg: f32, distance: f32, size: usize) -> Camera {
            let (a, e) = (azimuth_deg.to_radians(), elevation_deg.to_radians());
            let eye = [distance * e.cos() * a.sin(), -distance * e.cos() * a.cos(), distance * e.sin()];
            Camera { eye, target: [0.0; 3], fov_deg: 40.0, size }
        }
    }

    struct Splat {
        depth: f32,
        px: f32,
        py: f32,
        conic: [f32; 3],
        radius: f32,
        opacity: f32,
        color: [f32; 3],
    }

    /// One view as RGB bytes `[size, size, 3]` over `background`.
    pub fn draw(g: &Gaussians, cam: &Camera, background: [f32; 3]) -> Vec<u8> {
        let s = cam.size;
        let f = norm(sub(cam.target, cam.eye));
        let r = norm(cross(f, [0.0, 0.0, 1.0]));
        let u = cross(r, f);
        let down = u.map(|v| -v);
        let foc = 0.5 * s as f32 / (0.5 * cam.fov_deg.to_radians()).tan();
        let c = 0.5 * s as f32;
        let mut splats: Vec<Splat> = Vec::with_capacity(g.len());
        for i in 0..g.len() {
            let pw = sub(g.xyz[i], cam.eye);
            let (xc, yc, zc) = (dot(pw, r), dot(pw, down), dot(pw, f));
            if zc < 0.05 || g.opacity[i] < 1.0 / 255.0 {
                continue;
            }
            // Σ = R S² Rᵀ, from the w-first quaternion
            let [w, x, y, z] = g.rot[i];
            let rm = [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
                [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
                [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
            ];
            let sc = g.scale[i];
            let mut m = [[0f32; 3]; 3]; // M = R·S
            for a in 0..3 {
                for b in 0..3 {
                    m[a][b] = rm[a][b] * sc[b];
                }
            }
            // camera-frame M' = W·M, rows of W = r, down, f
            let wr = [r, down, f];
            let mut mc = [[0f32; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    mc[a][b] = wr[a][0] * m[0][b] + wr[a][1] * m[1][b] + wr[a][2] * m[2][b];
                }
            }
            // T = J·M', J the projection's Jacobian
            let j0 = [foc / zc, 0.0, -foc * xc / (zc * zc)];
            let j1 = [0.0, foc / zc, -foc * yc / (zc * zc)];
            let t0: [f32; 3] = [0, 1, 2].map(|b| j0[0] * mc[0][b] + j0[1] * mc[1][b] + j0[2] * mc[2][b]);
            let t1: [f32; 3] = [0, 1, 2].map(|b| j1[0] * mc[0][b] + j1[1] * mc[1][b] + j1[2] * mc[2][b]);
            let a = dot(t0, t0) + 0.3;
            let bb = dot(t0, t1);
            let cc = dot(t1, t1) + 0.3;
            let det = a * cc - bb * bb;
            if det <= 0.0 {
                continue;
            }
            let mid = 0.5 * (a + cc);
            let lam = mid + (mid * mid - det).max(0.1).sqrt();
            let radius = 3.0 * lam.sqrt();
            let px = foc * xc / zc + c;
            let py = foc * yc / zc + c;
            if px + radius < 0.0 || py + radius < 0.0 || px - radius > s as f32 || py - radius > s as f32 {
                continue;
            }
            let dir = norm(pw);
            splats.push(Splat {
                depth: zc,
                px,
                py,
                conic: [cc / det, -bb / det, a / det],
                radius,
                opacity: g.opacity[i],
                color: sh_color(&g.sh[i], dir),
            });
        }
        splats.sort_by(|a, b| a.depth.total_cmp(&b.depth));
        let mut img = vec![0u8; s * s * 3];
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
        let band = s.div_ceil(threads);
        std::thread::scope(|sc| {
            for (bi, chunk) in img.chunks_mut(band * s * 3).enumerate() {
                let splats = &splats;
                sc.spawn(move || {
                    let y0 = bi * band;
                    let rows = chunk.len() / (s * 3);
                    let mut col = vec![[0f32; 3]; rows * s];
                    let mut tr = vec![1f32; rows * s];
                    for sp in splats {
                        let ya = ((sp.py - sp.radius).floor().max(y0 as f32)) as usize;
                        let yb = ((sp.py + sp.radius).ceil().min((y0 + rows) as f32 - 1.0)).max(-1.0);
                        if yb < ya as f32 {
                            continue;
                        }
                        let xa = (sp.px - sp.radius).floor().max(0.0) as usize;
                        let xb = (sp.px + sp.radius).ceil().min(s as f32 - 1.0);
                        if xb < xa as f32 {
                            continue;
                        }
                        for y in ya..=(yb as usize) {
                            let dy = y as f32 + 0.5 - sp.py;
                            for x in xa..=(xb as usize) {
                                let o = (y - y0) * s + x;
                                if tr[o] < 1e-4 {
                                    continue;
                                }
                                let dx = x as f32 + 0.5 - sp.px;
                                let pw = -0.5 * (sp.conic[0] * dx * dx + sp.conic[2] * dy * dy) - sp.conic[1] * dx * dy;
                                if pw > 0.0 {
                                    continue;
                                }
                                let al = (sp.opacity * pw.exp()).min(0.99);
                                if al < 1.0 / 255.0 {
                                    continue;
                                }
                                for ch in 0..3 {
                                    col[o][ch] += tr[o] * al * sp.color[ch];
                                }
                                tr[o] *= 1.0 - al;
                            }
                        }
                    }
                    for o in 0..rows * s {
                        for ch in 0..3 {
                            let v = col[o][ch] + tr[o] * background[ch];
                            chunk[o * 3 + ch] = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        }
                    }
                });
            }
        });
        img
    }

    /// `views` views on a circle at 20° elevation, white background.
    pub fn orbit(g: &Gaussians, views: usize, size: usize) -> Vec<Vec<u8>> {
        (0..views)
            .map(|i| draw(g, &Camera::orbit(360.0 * i as f32 / views as f32, 20.0, 3.2, size), [1.0; 3]))
            .collect()
    }

    /// Peak signal-to-noise ratio of two RGB byte pictures, dB.
    pub fn psnr(a: &[u8], b: &[u8]) -> f64 {
        let mse = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>() / a.len().max(1) as f64;
        if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0f64 * 255.0 / mse).log10() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_shuffle_matches_the_reference_permute() {
        // reshape (c', 2, 2, 2, s, s, s), permute (0, 4, 1, 5, 2, 6, 3) of the batch-less form
        let (c, s) = (2usize, 3usize);
        let x: Vec<f32> = (0..c * 8 * s * s * s).map(|i| i as f32).collect();
        let y = pixel_shuffle3(&x, c, s);
        let t = 2 * s;
        for ch in 0..c {
            for z in 0..t {
                for yy in 0..t {
                    for xx in 0..t {
                        let sub = (z % 2) * 4 + (yy % 2) * 2 + xx % 2;
                        let want = x[(ch * 8 + sub) * s * s * s + ((z / 2) * s + yy / 2) * s + xx / 2];
                        assert_eq!(y[ch * t * t * t + (z * t + yy) * t + xx], want);
                    }
                }
            }
        }
    }

    #[test]
    fn cells_are_listed_x_major_z_fastest() {
        let s = 4;
        let mut lg = vec![-1f32; s * s * s];
        // occupied: (z=1, y=2, x=3) and (z=3, y=0, x=0) and (z=0, y=0, x=0)
        for (z, y, x) in [(1, 2, 3), (3, 0, 0), (0, 0, 0)] {
            lg[(z * s + y) * s + x] = 1.0;
        }
        let c = occupied_cells(&lg, s);
        let at = |i: usize| (i as f32 + 0.5) * 0.5 - 1.0;
        assert_eq!(c, vec![[at(0), at(0), at(0)], [at(0), at(0), at(3)], [at(3), at(2), at(1)]]);
    }

    #[test]
    fn area_taps_sum_to_one() {
        for (src, dst) in [(1036, 518), (700, 518), (518, 518), (300, 518), (129, 518)] {
            for t in area_taps(src, dst) {
                let s: f64 = t.iter().map(|&(_, w)| w).sum();
                assert!((s - 1.0).abs() < 1e-5, "{src}->{dst}: {s}");
                assert!(t.iter().all(|&(i, _)| i < src));
            }
        }
        // an integer factor is a plain box mean
        let t = area_taps(1036, 518);
        assert_eq!(t[5].iter().map(|&(i, _)| i).collect::<Vec<_>>(), vec![10, 11]);
    }

    #[test]
    fn prepare_centres_and_fills_eighty_percent() {
        // a 100×100 opaque square in a 400×400 picture, off centre
        let (w, h) = (400usize, 400usize);
        let mut px = vec![0u8; w * h * 4];
        for y in 150..250 {
            for x in 200..300 {
                px[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&[200, 100, 50, 255]);
            }
        }
        let p = prepare_rgba(&px, w, h, 518).unwrap();
        // the crop keeps the picture's centre: the square spans x in [0.5, 0.75) of the crop side
        let hw = 518 * 518;
        let row = 259;
        let opaque: Vec<usize> = (0..518).filter(|&x| p.alpha[row * 518 + x] > 0.99).collect();
        assert!(!opaque.is_empty());
        let mid = 518.0 / 2.0;
        assert!(*opaque.first().unwrap() as f32 >= mid - 1.0, "{opaque:?}");
        // premultiplied colour where opaque
        let i = row * 518 + opaque[opaque.len() / 2];
        assert!((p.rgb[i] - 200.0 / 255.0).abs() < 1e-3 && (p.rgb[2 * hw + i] - 50.0 / 255.0).abs() < 1e-3);
    }

    #[test]
    fn windows_group_by_shifted_floor() {
        let pts = [[0.1f32, 0.1, 0.1], [0.2, 0.2, 0.2], [0.13, 0.1, 0.1], [-0.1, 0.1, 0.1]];
        let w0 = Windows::of_points(&pts, 0.25, 0.0);
        // (0.1,0.2,0.13) share [0, 0.25); -0.1 is alone
        assert_eq!(w0.count(), 2);
        let w1 = Windows::of_points(&pts, 0.25, 0.125);
        // shifted: 0.1+0.125=0.225, 0.2+0.125=0.325 → split; 0.13+0.125=0.255 → with 0.2
        assert_eq!(w1.count(), 3);
        let mut all: Vec<u32> = w1.order.clone();
        all.sort();
        assert_eq!(all, vec![0, 1, 2, 3]);
    }

    #[test]
    fn gaussians_decode_and_ply_layout() {
        let cells = [[0.5f32, -0.5, 0.25]];
        let mut shape = vec![0f32; 64 * 10];
        let mut color = vec![0f32; 64 * 49];
        shape[3] = 2.0; // w of gaussian 0
        color[0] = -0.1; // opacity logit → sigmoid(0) = 0.5
        for k in 0..48 {
            color[1 + k] = k as f32;
        }
        let g = decode_gaussians(&cells, &shape, &color);
        assert_eq!(g.len(), 64);
        assert_eq!(g.xyz[0], [0.5, -0.5, 0.25]);
        assert_eq!(g.rot[0], [1.0, 0.0, 0.0, 0.0]);
        let s = ((0.5f32 * 0.01).powi(2) + 1e-6).sqrt();
        assert!((g.scale[0][0] - s).abs() < 1e-9);
        assert!((g.opacity[0] - 0.5).abs() < 1e-7);
        let mut buf = Vec::new();
        g.write_ply(&mut buf).unwrap();
        let head = b"end_header\n";
        let at = buf.windows(head.len()).position(|w| w == head).unwrap() + head.len();
        assert_eq!(buf.len() - at, 64 * 62 * 4);
        let f = |k: usize| f32::from_le_bytes(buf[at + k * 4..at + k * 4 + 4].try_into().unwrap());
        assert_eq!((f(6), f(7), f(8)), (0.0, 1.0, 2.0)); // f_dc
        assert_eq!(f(9), 3.0); // f_rest_0 = coefficient 1, red
        assert_eq!(f(9 + 15), 4.0); // f_rest_15 = coefficient 1, green
        assert!(f(54).abs() < 1e-6); // logit(0.5)
        assert_eq!(f(58), 1.0); // rot_0 = w
    }

    #[test]
    fn render_draws_a_gaussian_in_the_middle() {
        let mut g = Gaussians::default();
        g.xyz.push([0.0; 3]);
        g.rot.push([1.0, 0.0, 0.0, 0.0]);
        g.scale.push([0.1; 3]);
        g.opacity.push(0.99);
        g.opacity_logit.push(5.0);
        let mut sh = [0f32; 48];
        sh[0] = -0.5 / 0.282_094_8; // black DC
        g.sh.push(sh);
        let img = render::draw(&g, &render::Camera::orbit(0.0, 0.0, 3.0, 64), [1.0; 3]);
        let px = |x: usize, y: usize| img[(y * 64 + x) * 3];
        assert!(px(32, 32) < 20, "centre {}", px(32, 32));
        assert_eq!(px(0, 0), 255);
    }
}
