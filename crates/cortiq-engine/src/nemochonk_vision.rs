//! Mistral 5 / NemoChonk (`mistral_large5`) vision sidecar and Pixtral ViT runtime.
//!
//! Both Flash 422B-A24B and Nano 95B-A7B share the same 30-layer Pixtral-style encoder
//! (`hidden_size = 2048`, `16` heads, `patch_size = 14`, `spatial_merge_size = 2`, 2D interleaved
//! complex RoPE) paired with a channel-major `Mistral3PatchMerger` and a 2-layer SwiGLU/GeLU-tanh
//! `vision_language_adapter` targeting the text hidden width (`5632` for Flash, `3072` for Nano).
//!
//! `cortiq convert --vision-sidecar` packs those 276 tensors as `<family>.vision.cmf` beside the
//! quantized text `.cmf` file so every quant profile (`q2tp-v2`, `q4tp`, `q8_2f`) shares one tower.

use crate::dit::Proj;
use crate::pool::Pool;
use cortiq_core::{CmfModel, TensorDtype};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const NC_IMG_SENTINEL: &str = "\u{E000}__NC_IMG__\u{E000}";

struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, off: usize, len: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}

/// The vision sidecar of a Mistral 5 / NemoChonk model and its image processor settings.
pub struct Vision {
    pub file: Arc<CmfModel>,
    tower: Mutex<Option<Arc<VisionTower>>>,
    pub patch_size: usize,
    pub merge: usize,
    pub max_image_size: usize,
    pub hidden: usize,
    pub text_dim: usize,
    mean: [f32; 3],
    std: [f32; 3],
    rescale: f32,
    pub image_id: u32,
    pub break_id: u32,
    pub end_id: u32,
}

/// Locate a NemoChonk `.vision.cmf` sidecar beside `model` as `<model>.vision.cmf`, `<model>.vis.cmf`,
/// or `<prefix>.vision.cmf` walking `-` suffixes, ignoring environment overrides.
pub fn sidecar_beside(model: &Path) -> Option<PathBuf> {
    let mut tries = vec![model.with_extension("vision.cmf"), model.with_extension("vis.cmf")];
    if let Some(stem) = model.file_stem().and_then(|s| s.to_str()) {
        let mut name = stem;
        while let Some((head, _)) = name.rsplit_once('-') {
            tries.push(model.with_file_name(format!("{head}.vision.cmf")));
            name = head;
        }
    }
    tries.into_iter().find(|p| p.is_file())
}

/// Locate a NemoChonk `.vision.cmf` sidecar: `CMF_NEMOCHONK_VISION` (`"0"`, `"off"`, or empty disables;
/// else explicit path), otherwise beside `model` via [`sidecar_beside`].
pub fn sidecar_path(model: &Path) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("CMF_NEMOCHONK_VISION") {
        let p = p.trim();
        if p.is_empty() || p == "0" || p.eq_ignore_ascii_case("off") {
            return None;
        }
        return Some(PathBuf::from(p));
    }
    sidecar_beside(model)
}

/// Maximum image edge length (`CMF_NC_IMAGE_MAX_SIZE`, default `1024`, capped by `vision.max_image_size`).
pub fn max_image_edge() -> usize {
    std::env::var("CMF_NC_IMAGE_MAX_SIZE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 28)
        .unwrap_or(1024)
}

impl Vision {
    /// Open a NemoChonk vision sidecar written by `cortiq convert --vision-sidecar`.
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = Arc::new(CmfModel::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
        let v = file
            .header
            .provenance
            .as_ref()
            .and_then(|p| p.get("nemochonk_vision"))
            .cloned()
            .or_else(|| {
                file.tensor_bytes("vis.config_json")
                    .ok()
                    .and_then(|b| serde_json::from_slice::<Value>(b).ok())
            })
            .ok_or_else(|| format!("{}: not a NemoChonk vision sidecar", path.display()))?;
        let u = |k: &str, d: usize| v.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(d);
        let tri = |k: &str, def: [f32; 3]| -> [f32; 3] {
            v.get(k)
                .and_then(Value::as_array)
                .filter(|a| a.len() == 3)
                .map(|a| [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(def[i] as f64) as f32))
                .unwrap_or(def)
        };
        Ok(Self {
            file,
            tower: Mutex::new(None),
            patch_size: u("patch_size", 14),
            merge: u("spatial_merge_size", 2),
            max_image_size: u("max_image_size", 1540),
            hidden: u("hidden_size", 2048),
            text_dim: u("text_dim", 5632),
            mean: tri("image_mean", [0.48145466, 0.4578275, 0.40821073]),
            std: tri("image_std", [0.26862954, 0.26130258, 0.27577711]),
            rescale: v.get("rescale_factor").and_then(Value::as_f64).unwrap_or(1.0 / 255.0) as f32,
            image_id: u("image_token_id", 10) as u32,
            break_id: u("image_break_token_id", 12) as u32,
            end_id: u("image_end_token_id", 13) as u32,
        })
    }

    /// Lazily construct and cache the ViT tower on first image request.
    pub fn tower(&self) -> Result<Arc<VisionTower>, String> {
        let mut g = self.tower.lock().unwrap();
        if let Some(t) = g.as_ref() {
            return Ok(t.clone());
        }
        let t0 = std::time::Instant::now();
        let t = Arc::new(if crate::gpu::enabled_here() {
            VisionTower::from_cmf_device(&self.file)?
        } else {
            VisionTower::from_cmf(&self.file)?
        });
        tracing::info!(
            "nemochonk vision: tower loaded from {} in {:.2}s",
            self.file.path.display(),
            t0.elapsed().as_secs_f64()
        );
        *g = Some(t.clone());
        Ok(t)
    }
}

/// Open the cached [`Vision`] sidecar for a `mistral_large5` text model, or `None` if absent.
pub fn for_model(model: &CmfModel) -> Option<Arc<Vision>> {
    if model.header.arch.arch_name != "mistral_large5" {
        return None;
    }
    static OPEN: Mutex<Vec<(PathBuf, Option<Arc<Vision>>)>> = Mutex::new(Vec::new());
    let mut g = OPEN.lock().unwrap();
    if let Some((_, v)) = g.iter().find(|(p, _)| *p == model.path) {
        return v.clone();
    }
    let v = sidecar_path(&model.path).and_then(|p| match Vision::open(&p) {
        Ok(v) => {
            tracing::info!("nemochonk vision: enabled from {}", p.display());
            Some(Arc::new(v))
        }
        Err(e) => {
            tracing::warn!("nemochonk vision: {e}; images off");
            None
        }
    });
    g.push((model.path.clone(), v.clone()));
    v
}

/// Whether `model` is a `mistral_large5` file with an active vision sidecar beside it.
pub fn has_vision(model: &CmfModel) -> bool {
    for_model(model).is_some()
}

struct ViTBlock {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    wq: Proj,
    wk: Proj,
    wv: Proj,
    wo: Proj,
    w1: Proj,
    w2: Proj,
    w3: Proj,
}

/// Pixtral 30-layer ViT + `Mistral3PatchMerger` + 2-layer projector.
pub struct VisionTower {
    patch_conv: Proj, // [hidden, 3 * p * p]
    ln_pre: Vec<f32>,
    blocks: Vec<ViTBlock>,
    pre_mm_norm: Option<Vec<f32>>,
    merging_layer: Proj, // [hidden, hidden * merge * merge]
    adapter_in: Proj,    // [text_dim, hidden]
    adapter_out: Proj,   // [text_dim, text_dim]
    pool: Option<Arc<Pool>>,
    pub hidden: usize,
    pub out_hidden: usize,
    heads: usize,
    head_dim: usize,
    inter: usize,
    pub patch_size: usize,
    pub merge: usize,
    rope_theta: f32,
    eps: f64,
    gelu_tanh: bool,
    device: bool,
    uid: u64,
    model: Option<Arc<CmfModel>>,
}

fn rms_norm_vec(x: &[f32], w: &[f32], eps: f64, dst: &mut [f32]) {
    let ss = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64;
    let inv = (ss + eps).sqrt().recip();
    for ((d, &v), &wt) in dst.iter_mut().zip(x).zip(w) {
        *d = ((v as f64) * inv) as f32 * wt;
    }
}

fn rms_norm_rows(x: &[f32], w: &[f32], eps: f64, out: &mut [f32], d: usize, pool: Option<&Pool>) {
    let n = x.len() / d;
    let op = SendPtr(out.as_mut_ptr());
    let run = |lo: usize, hi: usize| {
        for r in lo..hi {
            let dst = unsafe { op.row(r * d, d) };
            rms_norm_vec(&x[r * d..(r + 1) * d], w, eps, dst);
        }
    };
    match pool {
        Some(p) if n >= 8 => p.run_rows(n, &run),
        _ => run(0, n),
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softmax_inplace(v: &mut [f32]) {
    let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        let e = (*x - mx).exp();
        *x = e;
        sum += e;
    }
    let inv = sum.max(1e-30).recip();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

struct TowerCfg {
    hidden: usize,
    heads: usize,
    head_dim: usize,
    n_layers: usize,
    patch_size: usize,
    merge: usize,
    out_hidden: usize,
    rope_theta: f32,
    eps: f64,
    gelu_tanh: bool,
}

fn parse_tower_cfg(model: &CmfModel) -> Result<TowerCfg, String> {
    let cfg_raw = model
        .tensor_bytes("vis.config_json")
        .map_err(|e| format!("vision sidecar: missing vis.config_json: {e}"))?;
    let cfg: Value = serde_json::from_slice(cfg_raw).map_err(|e| format!("vis.config_json: {e}"))?;
    let u = |k: &str, d: usize| cfg.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(d);
    let hidden = u("hidden_size", 2048);
    let heads = u("num_attention_heads", 16);
    let head_dim = hidden / heads.max(1);
    Ok(TowerCfg {
        hidden,
        heads,
        head_dim,
        n_layers: u("num_hidden_layers", 30),
        patch_size: u("patch_size", 14),
        merge: u("spatial_merge_size", 2),
        out_hidden: u("text_dim", 5632),
        rope_theta: cfg.get("rope_theta").and_then(Value::as_f64).unwrap_or(10000.0) as f32,
        eps: cfg.get("norm_eps").and_then(Value::as_f64).unwrap_or(1e-5),
        gelu_tanh: cfg.get("projector_gelu_tanh_approximate").and_then(Value::as_bool).unwrap_or(true),
    })
}

fn try_preload_cuda_f16(model: &Arc<CmfModel>, tc: &TowerCfg) -> Option<VisionTower> {
    if !crate::gpu::enabled_here() || tc.head_dim % 2 != 0 || tc.n_layers == 0 {
        return None;
    }
    let f16_bytes = |name: &str| -> Option<&[u8]> {
        let entry = model.tensor(name)?;
        if entry.dtype != TensorDtype::F16 {
            return None;
        }
        model.tensor_bytes(name).ok()
    };
    let inter = model
        .tensor("vis.layers.0.feed_forward.w1.weight")
        .and_then(|e| e.shape.first().copied())?;
    let patch_conv_f16 = f16_bytes("vis.patch_conv.weight")?;
    let merging_layer_f16 = f16_bytes("vis.patch_merger.merging_layer.weight")?;
    let adapter_in_f16 = f16_bytes("vis.adapter.w_in.weight")?;
    let adapter_out_f16 = f16_bytes("vis.adapter.w_out.weight")?;
    let ln_pre = crate::dit::cmf_f32(model, "vis.ln_pre.weight").ok()?;
    let pre_mm_norm = if model.tensor("vis.pre_mm_projector_norm.weight").is_some() {
        Some(crate::dit::cmf_f32(model, "vis.pre_mm_projector_norm.weight").ok()?)
    } else {
        None
    };

    let mut norm_pairs = Vec::with_capacity(tc.n_layers);
    let mut raw_slices = Vec::with_capacity(tc.n_layers);
    for i in 0..tc.n_layers {
        let p = format!("vis.layers.{i}");
        norm_pairs.push((
            crate::dit::cmf_f32(model, &format!("{p}.attention_norm.weight")).ok()?,
            crate::dit::cmf_f32(model, &format!("{p}.ffn_norm.weight")).ok()?,
        ));
        raw_slices.push((
            f16_bytes(&format!("{p}.attention.wq.weight"))?,
            f16_bytes(&format!("{p}.attention.wk.weight"))?,
            f16_bytes(&format!("{p}.attention.wv.weight"))?,
            f16_bytes(&format!("{p}.attention.wo.weight"))?,
            f16_bytes(&format!("{p}.feed_forward.w1.weight"))?,
            f16_bytes(&format!("{p}.feed_forward.w2.weight"))?,
            f16_bytes(&format!("{p}.feed_forward.w3.weight"))?,
        ));
    }
    let blocks: Vec<crate::gpu::NcVitRawLayer<'_>> = norm_pairs
        .iter()
        .zip(&raw_slices)
        .map(|((an, fn_), (wq, wk, wv, wo, w1, w2, w3))| crate::gpu::NcVitRawLayer {
            attn_norm: an,
            ffn_norm: fn_,
            wq_f16: wq,
            wk_f16: wk,
            wv_f16: wv,
            wo_f16: wo,
            w1_f16: w1,
            w2_f16: w2,
            w3_f16: w3,
        })
        .collect();
    let patch_in = 3 * tc.patch_size * tc.patch_size;
    let raw_args = crate::gpu::NcVitRawArgs {
        key: model.uid(),
        patch_conv_f16,
        ln_pre: &ln_pre,
        blocks,
        pre_mm_norm: pre_mm_norm.as_deref(),
        merging_layer_f16,
        adapter_in_f16,
        adapter_out_f16,
        hidden: tc.hidden,
        out_hidden: tc.out_hidden,
        heads: tc.heads,
        head_dim: tc.head_dim,
        inter,
        patch_in,
        merge: tc.merge,
        eps: tc.eps,
        gelu_tanh: tc.gelu_tanh,
    };
    if !crate::gpu::nemochonk_vit_preload(&raw_args) {
        return None;
    }
    Some(VisionTower {
        patch_conv: Proj::f32(Vec::new(), patch_in),
        ln_pre,
        blocks: Vec::new(),
        pre_mm_norm,
        merging_layer: Proj::f32(Vec::new(), tc.hidden * tc.merge * tc.merge),
        adapter_in: Proj::f32(Vec::new(), tc.hidden),
        adapter_out: Proj::f32(Vec::new(), tc.out_hidden),
        pool: Pool::from_env(),
        hidden: tc.hidden,
        out_hidden: tc.out_hidden,
        heads: tc.heads,
        head_dim: tc.head_dim,
        inter,
        patch_size: tc.patch_size,
        merge: tc.merge,
        rope_theta: tc.rope_theta,
        eps: tc.eps,
        gelu_tanh: tc.gelu_tanh,
        device: true,
        uid: model.uid(),
        model: Some(model.clone()),
    })
}

impl VisionTower {
    pub fn from_cmf(model: &Arc<CmfModel>) -> Result<Self, String> {
        let tc = parse_tower_cfg(model)?;
        let fvec = |name: &str| crate::dit::cmf_f32(model, name);
        let mut blocks = Vec::with_capacity(tc.n_layers);
        for i in 0..tc.n_layers {
            let p = format!("vis.layers.{i}");
            blocks.push(ViTBlock {
                attn_norm: fvec(&format!("{p}.attention_norm.weight"))?,
                ffn_norm: fvec(&format!("{p}.ffn_norm.weight"))?,
                wq: Proj::from_model(model, &format!("{p}.attention.wq.weight"))?,
                wk: Proj::from_model(model, &format!("{p}.attention.wk.weight"))?,
                wv: Proj::from_model(model, &format!("{p}.attention.wv.weight"))?,
                wo: Proj::from_model(model, &format!("{p}.attention.wo.weight"))?,
                w1: Proj::from_model(model, &format!("{p}.feed_forward.w1.weight"))?,
                w2: Proj::from_model(model, &format!("{p}.feed_forward.w2.weight"))?,
                w3: Proj::from_model(model, &format!("{p}.feed_forward.w3.weight"))?,
            });
        }
        let pre_mm_norm = if model.tensor("vis.pre_mm_projector_norm.weight").is_some() {
            Some(fvec("vis.pre_mm_projector_norm.weight")?)
        } else {
            None
        };
        let inter = blocks.first().map_or(0, |b| b.w1.rows());
        Ok(Self {
            patch_conv: Proj::f32(fvec("vis.patch_conv.weight")?, 3 * tc.patch_size * tc.patch_size),
            ln_pre: fvec("vis.ln_pre.weight")?,
            blocks,
            pre_mm_norm,
            merging_layer: Proj::from_model(model, "vis.patch_merger.merging_layer.weight")?,
            adapter_in: Proj::from_model(model, "vis.adapter.w_in.weight")?,
            adapter_out: Proj::from_model(model, "vis.adapter.w_out.weight")?,
            pool: Pool::from_env(),
            hidden: tc.hidden,
            out_hidden: tc.out_hidden,
            heads: tc.heads,
            head_dim: tc.head_dim,
            inter,
            patch_size: tc.patch_size,
            merge: tc.merge,
            rope_theta: tc.rope_theta,
            eps: tc.eps,
            gelu_tanh: tc.gelu_tanh,
            device: false,
            uid: 0,
            model: None,
        })
    }

    fn from_cmf_f32_device(model: &Arc<CmfModel>) -> Result<Self, String> {
        let mut t = Self::from_cmf(model)?;
        let f32p = |name: &str, p: &Proj| -> Result<Proj, String> {
            Ok(Proj::f32(crate::dit::cmf_f32(model, name)?, p.cols()))
        };
        for (i, b) in t.blocks.iter_mut().enumerate() {
            let p = format!("vis.layers.{i}");
            b.wq = f32p(&format!("{p}.attention.wq.weight"), &b.wq)?;
            b.wk = f32p(&format!("{p}.attention.wk.weight"), &b.wk)?;
            b.wv = f32p(&format!("{p}.attention.wv.weight"), &b.wv)?;
            b.wo = f32p(&format!("{p}.attention.wo.weight"), &b.wo)?;
            b.w1 = f32p(&format!("{p}.feed_forward.w1.weight"), &b.w1)?;
            b.w2 = f32p(&format!("{p}.feed_forward.w2.weight"), &b.w2)?;
            b.w3 = f32p(&format!("{p}.feed_forward.w3.weight"), &b.w3)?;
        }
        t.merging_layer = f32p("vis.patch_merger.merging_layer.weight", &t.merging_layer)?;
        t.adapter_in = f32p("vis.adapter.w_in.weight", &t.adapter_in)?;
        t.adapter_out = f32p("vis.adapter.w_out.weight", &t.adapter_out)?;
        t.device = true;
        t.uid = model.uid();
        Ok(t)
    }

    pub fn from_cmf_device(model: &Arc<CmfModel>) -> Result<Self, String> {
        let tc = parse_tower_cfg(model)?;
        if let Some(t) = try_preload_cuda_f16(model, &tc) {
            return Ok(t);
        }
        Self::from_cmf_f32_device(model)
    }

    fn mm(&self, p: &Proj, x: &[f32], n: usize, out: &mut [f32]) {
        if self.device && crate::gpu::enabled_here() {
            if let Proj::F32 { w, rows, cols } = p {
                if crate::gpu::vision_gemm_nt(x, w, out, n, *cols, *rows) {
                    return;
                }
            }
        }
        p.matmat(x, n, out, self.pool.as_deref());
    }

    /// 2D interleaved complex RoPE angles per patch `(r, c)` matching `mistral_inference::precompute_freqs_cis_2d`.
    /// Output shape: `[h_p * w_p, head_dim / 2]` where pairs `(0..hd/4)` use `r * freqs[::2]` and `(hd/4..hd/2)` use `c * freqs[1::2]`.
    pub fn rope_angles_2d(&self, h_p: usize, w_p: usize) -> Vec<f32> {
        let half = self.head_dim / 2;
        let freqs: Vec<f32> = (0..half)
            .map(|k| 1.0f32 / self.rope_theta.powf((2 * k) as f32 / self.head_dim as f32))
            .collect();
        let q = half / 2;
        let mut angles = vec![0.0f32; h_p * w_p * half];
        for r in 0..h_p {
            for c in 0..w_p {
                let dst = &mut angles[(r * w_p + c) * half..(r * w_p + c + 1) * half];
                for j in 0..q {
                    dst[j] = r as f32 * freqs[2 * j];
                    dst[q + j] = c as f32 * freqs[2 * j + 1];
                }
            }
        }
        angles
    }

    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], n: usize, angles: &[f32], out: &mut [f32]) {
        let (nh, hd) = (self.heads, self.head_dim);
        let inner = nh * hd;
        let half = hd / 2;
        let scale = (hd as f32).sqrt().recip();
        let pool = self.pool.as_deref();

        let cs: Vec<(f32, f32)> = angles[..n * half].iter().map(|&a| a.sin_cos()).collect();
        if self.device && n >= 64 && crate::gpu::enabled_here() {
            let (mut qa, mut ka, mut va) = (vec![0f32; nh * n * hd], vec![0f32; nh * n * hd], vec![0f32; nh * n * hd]);
            let (qp, kp, vp) = (SendPtr(qa.as_mut_ptr()), SendPtr(ka.as_mut_ptr()), SendPtr(va.as_mut_ptr()));
            let fill = |lo: usize, hi: usize| {
                for h in lo..hi {
                    let (qh, kh, vh) = unsafe { (qp.row(h * n * hd, n * hd), kp.row(h * n * hd, n * hd), vp.row(h * n * hd, n * hd)) };
                    for p in 0..n {
                        let qs = &q[p * inner + h * hd..p * inner + (h + 1) * hd];
                        let ks = &k[p * inner + h * hd..p * inner + (h + 1) * hd];
                        let vs = &v[p * inner + h * hd..p * inner + (h + 1) * hd];
                        let o = p * hd;
                        for j in 0..half {
                            let (s, c) = cs[p * half + j];
                            qh[o + 2 * j] = qs[2 * j] * c - qs[2 * j + 1] * s;
                            qh[o + 2 * j + 1] = qs[2 * j] * s + qs[2 * j + 1] * c;
                            kh[o + 2 * j] = ks[2 * j] * c - ks[2 * j + 1] * s;
                            kh[o + 2 * j + 1] = ks[2 * j] * s + ks[2 * j + 1] * c;
                        }
                        vh[o..o + hd].copy_from_slice(vs);
                    }
                }
            };
            match pool {
                Some(p) => p.run_rows(nh, &fill),
                None => fill(0, nh),
            }
            if crate::gpu::dit_attention(&qa, &ka, &va, nh, nh, n, hd, scale, out) {
                return;
            }
        }

        let mut qh = vec![0f32; n * hd];
        let mut kh = vec![0f32; n * hd];
        let mut vt = vec![0f32; hd * n];
        let mut scores = vec![0f32; n * n];
        let mut oh = vec![0f32; n * hd];
        for h in 0..nh {
            for p in 0..n {
                let qs = &q[p * inner + h * hd..p * inner + (h + 1) * hd];
                let ks = &k[p * inner + h * hd..p * inner + (h + 1) * hd];
                let vs = &v[p * inner + h * hd..p * inner + (h + 1) * hd];
                for j in 0..half {
                    let (s, c) = cs[p * half + j];
                    qh[p * hd + 2 * j] = (qs[2 * j] * c - qs[2 * j + 1] * s) * scale;
                    qh[p * hd + 2 * j + 1] = (qs[2 * j] * s + qs[2 * j + 1] * c) * scale;
                    kh[p * hd + 2 * j] = ks[2 * j] * c - ks[2 * j + 1] * s;
                    kh[p * hd + 2 * j + 1] = ks[2 * j] * s + ks[2 * j + 1] * c;
                }
                for (d, &val) in vs.iter().enumerate() {
                    vt[d * n + p] = val;
                }
            }
            crate::fcd_ops::gemm_nt(&qh, &kh, &mut scores, n, hd, n, pool);
            let sp = SendPtr(scores.as_mut_ptr());
            let soft = |lo: usize, hi: usize| {
                for r in lo..hi {
                    softmax_inplace(unsafe { sp.row(r * n, n) });
                }
            };
            match pool {
                Some(p) => p.run_rows(n, &soft),
                None => soft(0, n),
            }
            crate::fcd_ops::gemm_nt(&scores, &vt, &mut oh, n, n, hd, pool);
            for p in 0..n {
                out[p * inner + h * hd..p * inner + (h + 1) * hd].copy_from_slice(&oh[p * hd..(p + 1) * hd]);
            }
        }
    }

    /// Encode flattened image patches `[h_p * w_p, 3 * patch_size * patch_size]` into
    /// `(h_p / merge) * (w_p / merge)` text-space embeddings `[merged_tokens, out_hidden]`.
    pub fn forward(&self, patches: &[f32], h_p: usize, w_p: usize) -> Vec<f32> {
        if self.device && self.uid != 0 && crate::gpu::enabled_here() {
            let angles = self.rope_angles_2d(h_p, w_p);
            let mut cos = Vec::with_capacity(angles.len());
            let mut sin = Vec::with_capacity(angles.len());
            for &a in &angles {
                let (s, c) = a.sin_cos();
                cos.push(c);
                sin.push(s);
            }
            if let Some(out) = crate::gpu::nemochonk_vit_run(self.uid, patches, &cos, &sin, h_p, w_p) {
                return out;
            }
            if self.blocks.is_empty()
                && let Some(ref model) = self.model
                && let Ok(fb) = Self::from_cmf_f32_device(model)
            {
                return fb.forward(patches, h_p, w_p);
            }
            if let Proj::F32 { w: patch_conv, .. } = &self.patch_conv
                && let Proj::F32 { w: merging_layer, .. } = &self.merging_layer
                && let Proj::F32 { w: adapter_in, .. } = &self.adapter_in
                && let Proj::F32 { w: adapter_out, .. } = &self.adapter_out
                && !self.blocks.is_empty()
            {
                fn proj_f32(p: &Proj) -> Option<&[f32]> {
                    match p {
                        Proj::F32 { w, .. } => Some(w.as_slice()),
                        Proj::Q(_) => None,
                    }
                }
                let mut blks = Vec::with_capacity(self.blocks.len());
                let mut all_f32 = true;
                for b in &self.blocks {
                    if let (Some(wq), Some(wk), Some(wv), Some(wo), Some(w1), Some(w2), Some(w3)) = (
                        proj_f32(&b.wq),
                        proj_f32(&b.wk),
                        proj_f32(&b.wv),
                        proj_f32(&b.wo),
                        proj_f32(&b.w1),
                        proj_f32(&b.w2),
                        proj_f32(&b.w3),
                    ) {
                        blks.push(crate::gpu::NcVitLayer {
                            attn_norm: &b.attn_norm,
                            ffn_norm: &b.ffn_norm,
                            wq,
                            wk,
                            wv,
                            wo,
                            w1,
                            w2,
                            w3,
                        });
                    } else {
                        all_f32 = false;
                        break;
                    }
                }
                if all_f32 {
                    let args = crate::gpu::NcVitArgs {
                        key: self.uid,
                        patch_conv,
                        ln_pre: &self.ln_pre,
                        blocks: blks,
                        pre_mm_norm: self.pre_mm_norm.as_deref(),
                        merging_layer,
                        adapter_in,
                        adapter_out,
                        patches,
                        cos: &cos,
                        sin: &sin,
                        h_p,
                        w_p,
                        hidden: self.hidden,
                        out_hidden: self.out_hidden,
                        heads: self.heads,
                        head_dim: self.head_dim,
                        inter: self.inter,
                        merge: self.merge,
                        eps: self.eps,
                        gelu_tanh: self.gelu_tanh,
                    };
                    if let Some(out) = crate::gpu::nemochonk_vit_forward(&args) {
                        return out;
                    }
                }
            }
        }

        let n = h_p * w_p;
        let d = self.hidden;
        let pool = self.pool.as_deref();

        let mut x = vec![0.0f32; n * d];
        self.mm(&self.patch_conv, patches, n, &mut x);
        let mut x_norm = vec![0.0f32; n * d];
        rms_norm_rows(&x, &self.ln_pre, self.eps, &mut x_norm, d, pool);
        x.copy_from_slice(&x_norm);

        let angles = self.rope_angles_2d(h_p, w_p);
        let inner = self.heads * self.head_dim;
        let inter = self.blocks[0].w1.rows();
        let mut q = vec![0.0f32; n * inner];
        let mut k = vec![0.0f32; n * inner];
        let mut v = vec![0.0f32; n * inner];
        let mut attn = vec![0.0f32; n * inner];
        let mut proj = vec![0.0f32; n * d];
        let mut g1 = vec![0.0f32; n * inter];
        let mut g3 = vec![0.0f32; n * inter];

        for blk in &self.blocks {
            rms_norm_rows(&x, &blk.attn_norm, self.eps, &mut x_norm, d, pool);
            self.mm(&blk.wq, &x_norm, n, &mut q);
            self.mm(&blk.wk, &x_norm, n, &mut k);
            self.mm(&blk.wv, &x_norm, n, &mut v);
            self.attention(&q, &k, &v, n, &angles, &mut attn);
            self.mm(&blk.wo, &attn, n, &mut proj);
            for (dst, &s) in x.iter_mut().zip(&proj) {
                *dst += s;
            }

            rms_norm_rows(&x, &blk.ffn_norm, self.eps, &mut x_norm, d, pool);
            self.mm(&blk.w1, &x_norm, n, &mut g1);
            self.mm(&blk.w3, &x_norm, n, &mut g3);
            for (a, &b) in g1.iter_mut().zip(&g3) {
                *a = silu(*a) * b;
            }
            self.mm(&blk.w2, &g1, n, &mut proj);
            for (dst, &s) in x.iter_mut().zip(&proj) {
                *dst += s;
            }
        }

        if let Some(ref pre_norm) = self.pre_mm_norm {
            rms_norm_rows(&x, pre_norm, self.eps, &mut x_norm, d, pool);
            x.copy_from_slice(&x_norm);
        }

        // Channel-major 2D unfold matching `Mistral3PatchMerger`: [ch * m * m + kh * m + kw] per merged patch.
        let m = self.merge;
        let h_m = h_p / m;
        let w_m = w_p / m;
        let n_merged = h_m * w_m;
        let merge_in = d * m * m;
        let mut unfolded = vec![0.0f32; n_merged * merge_in];
        for mr in 0..h_m {
            for mc in 0..w_m {
                let dst = &mut unfolded[(mr * w_m + mc) * merge_in..(mr * w_m + mc + 1) * merge_in];
                for kh in 0..m {
                    for kw in 0..m {
                        let src = &x[((mr * m + kh) * w_p + (mc * m + kw)) * d..][..d];
                        for (ch, &val) in src.iter().enumerate() {
                            dst[ch * (m * m) + kh * m + kw] = val;
                        }
                    }
                }
            }
        }

        let mut merged = vec![0.0f32; n_merged * d];
        self.mm(&self.merging_layer, &unfolded, n_merged, &mut merged);

        let mut hidden_out = vec![0.0f32; n_merged * self.out_hidden];
        self.mm(&self.adapter_in, &merged, n_merged, &mut hidden_out);
        if self.gelu_tanh {
            for val in &mut hidden_out {
                *val = crate::qwen3vis::gelu_tanh(*val);
            }
        } else {
            for val in &mut hidden_out {
                *val = crate::qwen3vis::gelu_exact(*val);
            }
        }
        let mut out = vec![0.0f32; n_merged * self.out_hidden];
        self.mm(&self.adapter_out, &hidden_out, n_merged, &mut out);
        out
    }
}

/// A prompt's image token embeddings aligned to `[IMG]` positions in `ids`.
pub struct Media {
    ids: Vec<u32>,
    pub hidden: usize,
    spans: Vec<(usize, usize)>,
    rows: Vec<f32>,
}

impl Media {
    pub fn row(&self, pos: usize) -> Option<&[f32]> {
        let mut at = 0usize;
        for &(first, count) in &self.spans {
            if (first..first + count).contains(&pos) {
                let i = (at + pos - first) * self.hidden;
                return self.rows.get(i..i + self.hidden);
            }
            at += count;
        }
        None
    }

    pub fn covers(&self, history: &[u32], ids: &[u32], pos0: usize) -> bool {
        let n = self.ids.len();
        if history.len() < pos0.min(n) {
            return false;
        }
        let head = pos0.min(n);
        if history[..head] != self.ids[..head] {
            return false;
        }
        let tail = (pos0 + ids.len()).min(n).saturating_sub(pos0);
        tail == 0 || ids[..tail] == self.ids[pos0..pos0 + tail]
    }

    pub fn tokens(&self) -> usize {
        self.spans.iter().map(|s| s.1).sum()
    }
}

pub struct Prepared {
    pub token_ids: Vec<u32>,
    pub media: Option<Arc<Media>>,
}

/// Resize `(h, w)` preserving aspect ratio within `max_edge` and `max_pixels`, rounding to `factor`.
pub fn pixtral_resize_dims(h: usize, w: usize, factor: usize, max_edge: usize, max_pixels: Option<usize>) -> (usize, usize) {
    let cap = max_edge.max(factor);
    let mut scale = 1.0f64;
    if h.max(w) > cap {
        scale = cap as f64 / h.max(w) as f64;
    }
    let mut nh = (h as f64 * scale).max(1.0);
    let mut nw = (w as f64 * scale).max(1.0);
    if let Some(px_cap) = max_pixels {
        let area = nh * nw;
        if area > px_cap as f64 {
            let s = (px_cap as f64 / area).sqrt();
            nh *= s;
            nw *= s;
        }
    }
    let align = |v: f64| -> usize {
        let n = (v / factor as f64).ceil().max(1.0) as usize;
        (n * factor).min((cap / factor).max(1) * factor)
    };
    (align(nh), align(nw))
}

fn normalize_messages_nc(messages: &[Value]) -> Result<(Vec<Value>, Vec<Value>), String> {
    let mut out = messages.to_vec();
    let mut items = Vec::new();
    for msg in &mut out {
        let Some(parts) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        let mut flat = String::new();
        for part in parts {
            if let Some(s) = part.as_str() {
                flat.push_str(s);
                continue;
            }
            let typ = part.get("type").and_then(Value::as_str).unwrap_or("");
            if typ == "image" || typ == "image_url" || typ == "input_image" || part.get("image").is_some() || part.get("image_url").is_some() {
                let source = part.get("image_url").or_else(|| part.get("image")).unwrap_or(part);
                items.push(match source.as_str() {
                    Some(url) => serde_json::json!({"url": url}),
                    None => source.clone(),
                });
                flat.push_str(NC_IMG_SENTINEL);
            } else if typ == "text" || typ == "input_text" || part.get("text").is_some() {
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    flat.push_str(t);
                }
            } else {
                return Err(format!("nemochonk: unsupported content part '{typ}'"));
            }
        }
        msg["content"] = Value::String(flat);
    }
    Ok((out, items))
}

/// The parts of `ranges` inside `part`, counted from its start.
fn literal_in(ranges: &[std::ops::Range<usize>], part: std::ops::Range<usize>) -> Vec<std::ops::Range<usize>> {
    ranges
        .iter()
        .map(|r| r.start.max(part.start)..r.end.min(part.end))
        .filter(|r| r.start < r.end)
        .map(|r| r.start - part.start..r.end - part.start)
        .collect()
}

/// Whether any message carries an image part.
pub fn has_media(messages: &[Value]) -> Result<bool, String> {
    Ok(!normalize_messages_nc(messages)?.1.is_empty())
}

pub fn prepare_for_pipeline(
    pipeline: &mut crate::Pipeline,
    messages: &[Value],
    tools: Option<&[Value]>,
    thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    image_max_pixels: Option<usize>,
) -> Result<Prepared, String> {
    let vision = pipeline
        .nemochonk_vision()
        .ok_or("this mistral_large5 file has no .vision.cmf sidecar beside it")?;
    prepare(&vision, pipeline, messages, tools, thinking, reasoning_effort, image_max_pixels)
}

/// Room for pictures on a card that NemoChonk's experts fill, one request at a time; they get it back at the end.
struct Room<'a> {
    pipe: &'a crate::Pipeline,
    key: u64,
    weights: usize,
    _alone: std::sync::MutexGuard<'static, ()>,
}

impl<'a> Room<'a> {
    fn new(pipe: &'a crate::Pipeline, vision: &Vision) -> Self {
        static ALONE: Mutex<()> = Mutex::new(());
        let weights = std::fs::metadata(&vision.file.path).map_or(0, |m| m.len() as usize);
        Self { pipe, key: vision.file.uid(), weights, _alone: ALONE.lock().unwrap_or_else(|e| e.into_inner()) }
    }

    fn ask(&self, need: Option<(u64, usize, usize)>) {
        if let Some(b) = &self.pipe.nemochonk {
            crate::gpu::nemochonk_picture_room(&b.0, &b.1, &b.2, need);
        }
    }

    /// For a picture of `patches`, or for the tower itself if it is not on a card yet.
    fn of(&self, patches: usize) {
        self.ask(Some((self.key, self.weights, patches)));
    }
}

impl Drop for Room<'_> {
    fn drop(&mut self) {
        self.ask(None);
    }
}

pub fn prepare(
    vision: &Vision,
    pipeline: &crate::Pipeline,
    messages: &[Value],
    tools: Option<&[Value]>,
    thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    image_max_pixels: Option<usize>,
) -> Result<Prepared, String> {
    let (norm_msgs, items) = normalize_messages_nc(messages)?;
    let tok = pipeline.tokenizer.clone();
    if items.is_empty() {
        return Ok(Prepared {
            token_ids: tok.try_apply_chat_template_json_with_reasoning_effort(&norm_msgs, tools, thinking, reasoning_effort)?,
            media: None,
        });
    }
    let (rendered, literal) = tok.render_chat_or_tekken_framed(&norm_msgs, tools, thinking, reasoning_effort)?;
    let room = Room::new(pipeline, vision);
    room.of(0);
    let tower = vision.tower()?;
    let h = pipeline.hidden_size;
    if tower.out_hidden != h {
        return Err(format!(
            "nemochonk vision: adapter output width {} != text hidden_size {h}",
            tower.out_hidden
        ));
    }

    let (p, m) = (vision.patch_size, vision.merge);
    let factor = p * m;
    let edge_cap = max_image_edge().min(vision.max_image_size);
    let mut img_embeds: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(items.len());
    for source in &items {
        let frame = crate::media::decode_rgb(&crate::media::load_image_bytes(source)?)?;
        let (hb, wb) = pixtral_resize_dims(frame.height, frame.width, factor, edge_cap, image_max_pixels);
        let resized = if (hb, wb) == (frame.height, frame.width) {
            frame
        } else {
            crate::egemma2_vision::resize_bicubic_aa(&frame, hb, wb)
        };
        let hp = hb / p;
        let wp = wb / p;
        let mut patches = vec![0.0f32; hp * wp * 3 * p * p];
        for r in 0..hp {
            for c in 0..wp {
                let dst = &mut patches[(r * wp + c) * 3 * p * p..][..3 * p * p];
                for ch in 0..3 {
                    let mean = vision.mean[ch] / vision.rescale;
                    let sd = vision.std[ch] / vision.rescale;
                    for py in 0..p {
                        let y = r * p + py;
                        for px in 0..p {
                            let x = c * p + px;
                            let v = resized.data[(y * wb + x) * 3 + ch] as f32;
                            dst[ch * p * p + py * p + px] = (v - mean) / sd;
                        }
                    }
                }
            }
        }
        room.of(hp * wp);
        let rows = tower.forward(&patches, hp, wp);
        let (hm, wm) = (hp / m, wp / m);
        if rows.len() != hm * wm * h || rows.iter().any(|v| !v.is_finite()) {
            return Err("nemochonk vision: tower output has unexpected size or non-finite values".into());
        }
        img_embeds.push((hm, wm, rows));
    }
    drop(room);

    let parts: Vec<&str> = rendered.split(NC_IMG_SENTINEL).collect();
    if parts.len() != img_embeds.len() + 1 {
        return Err(format!(
            "nemochonk vision: placeholder count {} != image count {}",
            parts.len() - 1,
            img_embeds.len()
        ));
    }
    let mut ids = Vec::new();
    let mut spans = Vec::new();
    let mut rows = Vec::new();
    let mut at = 0;
    for (idx, part) in parts.iter().enumerate() {
        ids.extend(tok.encode_framed(part, &literal_in(&literal, at..at + part.len())));
        at += part.len() + NC_IMG_SENTINEL.len();
        if idx < img_embeds.len() {
            let (hm, wm, ref rdata) = img_embeds[idx];
            rows.extend_from_slice(rdata);
            for mr in 0..hm {
                let start = ids.len();
                ids.resize(start + wm, vision.image_id);
                spans.push((start, wm));
                ids.push(if mr + 1 < hm { vision.break_id } else { vision.end_id });
            }
        }
    }
    let raw_len = ids.len();
    let token_ids = if tok.chat_template.is_some() { tok.with_bos(ids) } else { ids };
    let shift = token_ids.len().saturating_sub(raw_len);
    if shift > 0 {
        for s in &mut spans {
            s.0 += shift;
        }
    }
    Ok(Prepared {
        token_ids: token_ids.clone(),
        media: Some(Arc::new(Media {
            ids: token_ids,
            hidden: h,
            spans,
            rows,
        })),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_ranges_are_cut_at_the_pictures() {
        // "ab|cdef|gh" with the pictures' places at 2..5 and 9..12 of a text whose 1..13 stays text
        let ranges = [1..13, 14..15];
        assert_eq!(literal_in(&ranges, 0..2), [1..2]);
        assert_eq!(literal_in(&ranges, 5..9), [0..4]);
        assert_eq!(literal_in(&ranges, 12..16), [0..1, 2..3]);
        assert!(literal_in(&ranges, 13..14).is_empty());
    }

    #[test]
    fn pixtral_resize_preserves_factor_and_cap() {
        let (h, w) = pixtral_resize_dims(1000, 2000, 28, 1024, None);
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!(w <= 1024 && h <= 1024);
        assert!(w > h);
    }

    #[test]
    fn media_row_and_covers_across_rows_and_breaks() {
        let h = 4;
        // Prompt: [BOS=1, IMG=10, IMG=10, BRK=12, IMG=10, IMG=10, END=13, 42]
        let m = Media {
            ids: vec![1, 10, 10, 12, 10, 10, 13, 42],
            hidden: h,
            spans: vec![(1, 2), (4, 2)],
            rows: vec![
                1.0, 1.0, 1.0, 1.0,
                2.0, 2.0, 2.0, 2.0,
                3.0, 3.0, 3.0, 3.0,
                4.0, 4.0, 4.0, 4.0,
            ],
        };
        assert_eq!(m.row(0), None);
        assert_eq!(m.row(1), Some(&[1.0; 4][..]));
        assert_eq!(m.row(2), Some(&[2.0; 4][..]));
        assert_eq!(m.row(3), None); // IMG_BREAK keeps text embedding
        assert_eq!(m.row(4), Some(&[3.0; 4][..]));
        assert_eq!(m.row(5), Some(&[4.0; 4][..]));
        assert_eq!(m.row(6), None); // IMG_END keeps text embedding
        assert!(m.covers(&[], &[1, 10, 10, 12], 0));
        assert!(m.covers(&[1, 10, 10, 12], &[10, 10, 13, 42], 4));
        assert!(!m.covers(&[1, 9, 10, 12], &[10], 4));
    }

    #[test]
    fn synthetic_pixtral_tower_unfold_and_2d_rope() {
        // Minimal 1-layer ViT with patch_size=2, merge=2, hidden=8, heads=2 (hd=4 -> q=1), text_dim=6.
        let p = 2usize;
        let m = 2usize;
        let d = 8usize;
        let text_dim = 6usize;
        let tower = VisionTower {
            patch_conv: Proj::f32(vec![0.1f32; d * 3 * p * p], 3 * p * p),
            ln_pre: vec![1.0; d],
            blocks: vec![ViTBlock {
                attn_norm: vec![1.0; d],
                ffn_norm: vec![1.0; d],
                wq: Proj::f32(vec![0.05; d * d], d),
                wk: Proj::f32(vec![0.05; d * d], d),
                wv: Proj::f32(vec![0.05; d * d], d),
                wo: Proj::f32(vec![0.05; d * d], d),
                w1: Proj::f32(vec![0.05; 16 * d], d),
                w2: Proj::f32(vec![0.05; d * 16], 16),
                w3: Proj::f32(vec![0.05; 16 * d], d),
            }],
            pre_mm_norm: Some(vec![1.0; d]),
            merging_layer: Proj::f32(vec![0.05; d * d * m * m], d * m * m),
            adapter_in: Proj::f32(vec![0.1; text_dim * d], d),
            adapter_out: Proj::f32(vec![0.1; text_dim * text_dim], text_dim),
            pool: None,
            hidden: d,
            out_hidden: text_dim,
            heads: 2,
            head_dim: 4,
            inter: 16,
            patch_size: p,
            merge: m,
            rope_theta: 10000.0,
            eps: 1e-5,
            gelu_tanh: true,
            device: false,
            uid: 0,
            model: None,
        };
        let ang = tower.rope_angles_2d(2, 2);
        // patch (r=1, c=1) at index 3: half=2, freqs[0]=1.0, freqs[1]=1/100=0.01
        assert!((ang[3 * 2] - 1.0).abs() < 1e-6);
        assert!((ang[3 * 2 + 1] - 0.01).abs() < 1e-6);

        let patches = vec![0.5f32; 4 * 3 * p * p];
        let out = tower.forward(&patches, 2, 2);
        assert_eq!(out.len(), text_dim);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn synthetic_pixtral_tower_cuda_resident_parity() {
        let p = 2usize;
        let m = 2usize;
        let d = 16usize;
        let inter = 32usize;
        let text_dim = 16usize;
        let pat = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((((i + seed).wrapping_mul(2654435761)) >> 16) & 0xff) as f32 - 128.0) / 1024.0)
                .collect()
        };
        let mut tower = VisionTower {
            patch_conv: Proj::f32(pat(d * 3 * p * p, 1), 3 * p * p),
            ln_pre: vec![1.0; d],
            blocks: (0..2)
                .map(|l| ViTBlock {
                    attn_norm: vec![1.0; d],
                    ffn_norm: vec![1.0; d],
                    wq: Proj::f32(pat(d * d, 10 + l * 7), d),
                    wk: Proj::f32(pat(d * d, 11 + l * 7), d),
                    wv: Proj::f32(pat(d * d, 12 + l * 7), d),
                    wo: Proj::f32(pat(d * d, 13 + l * 7), d),
                    w1: Proj::f32(pat(inter * d, 14 + l * 7), d),
                    w2: Proj::f32(pat(d * inter, 15 + l * 7), inter),
                    w3: Proj::f32(pat(inter * d, 16 + l * 7), d),
                })
                .collect(),
            pre_mm_norm: Some(vec![1.0; d]),
            merging_layer: Proj::f32(pat(d * d * m * m, 50), d * m * m),
            adapter_in: Proj::f32(pat(text_dim * d, 51), d),
            adapter_out: Proj::f32(pat(text_dim * text_dim, 52), text_dim),
            pool: None,
            hidden: d,
            out_hidden: text_dim,
            heads: 2,
            head_dim: 8,
            inter,
            patch_size: p,
            merge: m,
            rope_theta: 10000.0,
            eps: 1e-5,
            gelu_tanh: true,
            device: false,
            uid: 0,
            model: None,
        };
        let patches = pat(16 * 3 * p * p, 99);
        let cpu = tower.forward(&patches, 4, 4);
        tower.device = true;
        tower.uid = 0x517_DEAD_BEEF;
        let gpu = tower.forward(&patches, 4, 4);
        assert_eq!(cpu.len(), gpu.len());
        let max_diff = cpu.iter().zip(&gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dot: f64 = cpu.iter().zip(&gpu).map(|(&a, &b)| a as f64 * b as f64).sum();
        let na: f64 = cpu.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = gpu.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb).max(1e-12);
        assert!(max_diff < 5e-2, "max_diff={max_diff} >= 5e-2");
        assert!(cos > 0.9999, "cos={cos} <= 0.9999");
    }
}
