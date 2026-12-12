//! Ideogram 4.6 dev pipeline: prompt (+ optional reference images) →
//! Qwen3-VL-8B language model, 13 tapped residual streams → 9.3B DiT,
//! 12 CFG-free Euler steps over a resolution-aware logit-normal schedule →
//! Flux2 VAE → RGB; edits are resized back to the reference and the pixels
//! the edit left alone are restored from it ("snapback").
//!
//! Mirrors `ideogram4.pipeline_ideogram4_6.Ideogram4_6Pipeline.__call__`
//! (ideogram-oss/ideogram4.6) at batch 1:
//! - chat text `<|im_start|>user\n{prompt}<|im_end|>\n`, plus
//!   `<|im_start|>assistant\n` only without references; more than
//!   `max_text_tokens` tokens is an error, not a truncation;
//! - references snapped to multiples of 32 px (≤ 4096² px), PIL bicubic
//!   when that changes the size, encoded to the posterior mean, normalized
//!   with the 2×2-tiled latent statistics, packed 4×4 → 512 channels;
//! - noise N(0, 1) [n_img, 128]; t from `schedule(u[i+1])` to
//!   `schedule(u[i])`, i = steps−1 … 0; z += v·(s − t) in f32;
//! - decode z·scale + shift → unpatch 2×2 → post_quant_conv → decoder →
//!   clamp → round((x + 1)·127.5) (ties to even, as torch rounds).
//!
//! The noise is cortiq's own (SplitMix64 + Box-Muller), so a seed does not
//! reproduce torch's picture; `CMF_INIT_LATENT=<raw f32 [n_img, 128]>`
//! injects the reference's noise for parity work. Other knobs:
//! `CMF_IDEOGRAM_PROF=1` stage times, `CMF_IDEOGRAM_TRACE=<dir>` raw f32
//! dumps (`feats`, `ref_tokens`, `v_{i}`, `z_{i+1}`, `image_raw`),
//! `CMF_IDEOGRAM_FEATS=<raw f32 [L, 53248]>` skips the text encoder.

use crate::ideogram::{self, IdLayout, IdRecipe, IdeogramDit};
use crate::media::RgbFrame;
use crate::tokenizer::Tokenizer;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub use crate::ideogram::ARCH_NAME;

/// One request.
#[derive(Clone, Debug)]
pub struct IdParams {
    /// Output size; both `None` = the first reference's size (edits) or the
    /// container's default (text to image).
    pub height: Option<usize>,
    pub width: Option<usize>,
    pub steps: usize,
    pub seed: u64,
    pub num_images: usize,
    /// Reference images (edit / image-to-image), in prompt order.
    pub references: Vec<PathBuf>,
    /// Restore unchanged pixels from the first reference when the output
    /// has its size (the reference's default).
    pub snapback: bool,
}

impl Default for IdParams {
    fn default() -> Self {
        Self { height: None, width: None, steps: 12, seed: 0, num_images: 1, references: Vec::new(), snapback: true }
    }
}

/// One generated image: RGB u8 [height, width, 3].
pub struct IdImage {
    pub rgb: Vec<u8>,
    pub height: usize,
    pub width: usize,
    pub seed: u64,
}

impl IdImage {
    pub fn save(&self, path: &Path) -> Result<(), String> {
        crate::media::save_png(path, &RgbFrame { width: self.width, height: self.height, data: self.rgb.clone() })
    }
}

/// In-process stage times, seconds.
#[derive(Clone, Debug, Default)]
pub struct IdTimings {
    pub text_encode: f64,
    pub references: f64,
    pub dit_load: f64,
    pub prepare: f64,
    pub steps: Vec<f64>,
    pub vae: f64,
    pub total: f64,
}

impl IdTimings {
    pub fn median_step(&self) -> f64 {
        let mut s = self.steps.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        s.get(s.len() / 2).copied().unwrap_or(0.0)
    }
}

fn prof_on() -> bool {
    std::env::var("CMF_IDEOGRAM_PROF").is_ok_and(|v| v != "0")
}

/// The reference's `_tokenize` text.
pub fn chat_text(prompt: &str, has_references: bool) -> String {
    let mut s = format!("<|im_start|>user\n{prompt}<|im_end|>\n");
    if !has_references {
        s.push_str("<|im_start|>assistant\n");
    }
    s
}

/// The container's recipe.
pub fn recipe_of(model: &cortiq_core::CmfModel) -> Result<IdRecipe, String> {
    let v: serde_json::Value = serde_json::from_slice(
        model.tensor_bytes("ideogram.config_json").map_err(|e| format!("ideogram.config_json: {e}"))?,
    )
    .map_err(|e| format!("ideogram.config_json: {e}"))?;
    IdRecipe::from_json(&v)
}

fn trace_write(name: &str, v: &[f32]) -> Result<(), String> {
    if let Ok(dir) = std::env::var("CMF_IDEOGRAM_TRACE") {
        std::fs::create_dir_all(&dir).map_err(|e| format!("{dir}: {e}"))?;
        let p = Path::new(&dir).join(format!("{name}.f32"));
        std::fs::write(&p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
            .map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(())
}

/// A loaded, snapped reference: the original frame and the pixels the VAE
/// sees.
struct Reference {
    original: RgbFrame,
    snapped: RgbFrame,
}

/// Generate `p.num_images` images for one prompt. `progress(image, step,
/// steps)` after every DiT step.
pub fn generate_images(
    model_path: &Path,
    prompt: &str,
    p: &IdParams,
    mut progress: impl FnMut(usize, usize, usize),
) -> Result<(Vec<IdImage>, IdTimings), String> {
    let t_all = Instant::now();
    let mut tm = IdTimings::default();
    if p.steps == 0 {
        return Err("steps must be at least 1".into());
    }
    let model = Arc::new(
        cortiq_core::CmfModel::open(model_path).map_err(|e| format!("{}: {e}", model_path.display()))?,
    );
    if model.header.arch.arch_name != ARCH_NAME {
        return Err(format!(
            "{}: architecture '{}' is not {ARCH_NAME}",
            model_path.display(),
            model.header.arch.arch_name
        ));
    }
    let recipe = recipe_of(&model)?;

    // ── sizes first (cheap, the most common mistake)
    let mut refs = Vec::with_capacity(p.references.len());
    let rpps = recipe.ae_scale * recipe.ref_patch;
    let mut ref_tokens_total = 0usize;
    for (i, path) in p.references.iter().enumerate() {
        let original = crate::media::read_rgb(path)?;
        let (sw, sh) = recipe.snap_reference_size(original.width, original.height);
        recipe.check_size(
            &format!("reference image {i} ({}x{} before resizing)", original.width, original.height),
            sw,
            sh,
        )?;
        ref_tokens_total += (sw / rpps) * (sh / rpps);
        let snapped = if (sw, sh) != (original.width, original.height) {
            eprintln!(
                "ideogram: reference image {i} {}x{} resized to {sw}x{sh}: sides must be multiples of {rpps} and cover at most {} pixels",
                original.width, original.height, recipe.max_reference_pixels
            );
            pil_resize_bicubic(&original, sw, sh)
        } else {
            original.clone()
        };
        refs.push(Reference { original, snapped });
    }
    if ref_tokens_total > recipe.max_reference_tokens {
        return Err(format!(
            "{} reference image(s) need {ref_tokens_total} tokens, more than the model's {}",
            refs.len(),
            recipe.max_reference_tokens
        ));
    }
    let (mut output_size, width, height) = match (p.width, p.height) {
        (Some(w), Some(h)) => (None, w, h),
        (None, None) if !refs.is_empty() => {
            let o = &refs[0].original;
            let (w, h) = recipe.snap_reference_size(o.width, o.height);
            (Some((o.width, o.height)), w, h)
        }
        (None, None) => (None, recipe.width, recipe.height),
        _ => return Err("pass both height and width, or neither".into()),
    };
    let pps = recipe.patch * recipe.ae_scale;
    if height % pps != 0 || width % pps != 0 {
        return Err(format!("height and width must be multiples of {pps}; got {width}x{height}"));
    }
    recipe.check_size("the output image", width, height)?;
    if output_size == Some((width, height)) {
        output_size = None;
    }
    let grid = (height / pps, width / pps);

    // ── text: tokens → 13 taps of the language model
    let vocab = model.vocab.as_deref().ok_or("Ideogram .cmf has no embedded tokenizer")?;
    let tok = Tokenizer::from_bytes(vocab).map_err(|e| format!("tokenizer: {e}"))?;
    let ids = tok.encode(&chat_text(prompt, !refs.is_empty()));
    trace_write("tokens", &ids.iter().map(|&i| i as f32).collect::<Vec<f32>>())?;
    if ids.len() > recipe.max_text_tokens {
        return Err(format!(
            "prompt has {} tokens, more than the model's {}",
            ids.len(),
            recipe.max_text_tokens
        ));
    }
    let n_text = ids.len();
    let t0 = Instant::now();
    let feats: Vec<f32> = match std::env::var("CMF_IDEOGRAM_FEATS") {
        Ok(path) => {
            let b = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
            b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        }
        Err(_) => {
            let _stage = crate::gpu::image_stage_scope();
            // The stack runs on the device as one chain; `CMF_IDEOGRAM_TE_GPU=0` (or a device without the
            // chain) keeps it on the host with exact q8 products.
            let _cpu = (std::env::var("CMF_IDEOGRAM_TE_GPU").as_deref() == Ok("0")).then(crate::gpu::pause_gpu);
            let mut enc = crate::qwen3te::Qwen3Encoder::from_cmf(&model)?;
            enc.set_exact_q8(true);
            enc.set_device_codecs(true);
            let taps = enc.encode_taps(&ids, &recipe.taps)?;
            if prof_on() {
                eprintln!("ideogram: text encoder, {} layers on {}", enc.device_layers(), crate::gpu::backend_name());
            }
            drop(enc);
            crate::gpu::stage_done(&model);
            let hidden = taps[0].len() / n_text;
            ideogram::interleave_taps(&taps, n_text, hidden)
        }
    };
    tm.text_encode = t0.elapsed().as_secs_f64();
    trace_write("feats", &feats)?;

    // ── references → normalized latent tokens
    let t0 = Instant::now();
    let shift = recipe.latent_shift.clone();
    let scale = recipe.latent_scale.clone();
    let mut ref_tok: Vec<f32> = Vec::new();
    let mut ref_grids: Vec<(usize, usize)> = Vec::new();
    if !refs.is_empty() {
        let _stage = crate::gpu::image_stage_scope();
        let enc = crate::vae::VaeEncoder::from_cmf(&model)?;
        for r in &refs {
            let (w, h) = (r.snapped.width, r.snapped.height);
            let mut x = vec![0f32; 3 * h * w];
            for (i, px) in r.snapped.data.chunks_exact(3).enumerate() {
                for c in 0..3 {
                    x[c * h * w + i] = px[c] as f32 / 127.5 - 1.0;
                }
            }
            let z = enc.encode_fast(&x, h, w);
            let (lh, lw) = (h / recipe.ae_scale, w / recipe.ae_scale);
            if z.len() != recipe.ae_channels * lh * lw {
                return Err(format!("VAE encoder returned {} values for a {w}x{h} reference", z.len()));
            }
            ref_tok.extend(ideogram::latent_to_ref_tokens(
                &z,
                recipe.ae_channels,
                lh,
                lw,
                recipe.ref_patch,
                &shift,
                &scale,
            ));
            ref_grids.push((lh / recipe.ref_patch, lw / recipe.ref_patch));
        }
        trace_write("ref_tokens", &ref_tok)?;
    }
    tm.references = t0.elapsed().as_secs_f64();

    // ── DiT
    let t0 = Instant::now();
    let _stage = crate::gpu::image_stage_scope();
    let dit = IdeogramDit::from_cmf(&model)?;
    tm.dit_load = t0.elapsed().as_secs_f64();
    if feats.len() != n_text * dit.cfg.llm_dim {
        return Err(format!(
            "text features: {} floats for {n_text} tokens of {}",
            feats.len(),
            dit.cfg.llm_dim
        ));
    }
    let t0 = Instant::now();
    let layout = IdLayout::new(n_text, &ref_grids, grid);
    static KEY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let key = KEY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let prep = dit.prepare(&feats, &ref_tok, layout, key)?;
    drop(feats);
    let sched = recipe.schedule(height, width, p.steps);
    // step k: t = sched[steps − k], s = sched[steps − k − 1]
    let ts: Vec<f32> = (0..p.steps).map(|k| sched[p.steps - k]).collect();
    let adaln = dit.adaln_inputs(&ts);
    let mods = dit.mods_for_steps(&adaln);
    let fscale = dit.final_scale_for_steps(&adaln);
    tm.prepare = t0.elapsed().as_secs_f64();
    let (md, dim) = (dit.layers_len() * 4 * dit.cfg.dim, dit.cfg.dim);
    let pd = dit.cfg.in_channels;
    let n_img = grid.0 * grid.1;
    if prof_on() {
        eprintln!(
            "ideogram: {n_text} text + {} reference + {n_img} image tokens; text-encode {:.2}s references {:.2}s dit-load {:.2}s prepare {:.2}s; dit blocks on {}",
            prep.layout.n_ref, tm.text_encode, tm.references, tm.dit_load, tm.prepare,
            dit.device_backend().unwrap_or_else(|| "cpu".into())
        );
    }
    let mut latents: Vec<Vec<f32>> = Vec::with_capacity(p.num_images);
    for img in 0..p.num_images {
        let mut z = ideogram::gauss_noise(n_img * pd, p.seed.wrapping_add(img as u64))?;
        for k in 0..p.steps {
            let tstep = Instant::now();
            let v = dit.step(&prep, k, &z, &mods[k * md..(k + 1) * md], &fscale[k * dim..(k + 1) * dim]);
            let (t, s) = (sched[p.steps - k] as f64, sched[p.steps - k - 1] as f64);
            let delta = (s - t) as f32;
            for (x, &vv) in z.iter_mut().zip(&v) {
                *x += vv * delta;
            }
            if img == 0 {
                trace_write(&format!("v_{k}"), &v)?;
                trace_write(&format!("z_{}", k + 1), &z)?;
            }
            tm.steps.push(tstep.elapsed().as_secs_f64());
            if prof_on() {
                eprintln!("ideogram: image {} step {}/{} {:.2}s", img + 1, k + 1, p.steps, tstep.elapsed().as_secs_f64());
            }
            progress(img, k + 1, p.steps);
        }
        latents.push(z);
    }
    drop(prep);
    drop(dit);
    // the card holds the DiT's weights in their codec: drop them, or a card sized for the DiT has no room
    // left for the decoder's activations (a 12 GB card at 1024²)
    crate::gpu::stage_done(&model);
    drop(_stage);

    // ── VAE
    let t0 = Instant::now();
    let _stage = crate::gpu::image_stage_scope();
    let vae = crate::vae::Flux2VaeDecoder::from_cmf(&model)?;
    let mut out = Vec::with_capacity(p.num_images);
    for (img, z) in latents.into_iter().enumerate() {
        let lat = ideogram::tokens_to_latent(&z, grid.0, grid.1, &shift, &scale);
        let (h2, w2) = (grid.0 * recipe.patch, grid.1 * recipe.patch);
        let x = vae.decode_latent_fast(&lat, h2, w2)?;
        if img == 0 {
            trace_write("image_raw", &x)?;
        }
        let mut frame = to_rgb_u8(&x, height, width);
        if let Some((ow, oh)) = output_size {
            frame = pil_resize_bicubic(&frame, ow, oh);
        }
        if p.snapback {
            if let Some(r) = refs.first() {
                if (frame.width, frame.height) == (r.original.width, r.original.height) {
                    frame = diff_snapback(&frame, &r.original);
                }
            }
        }
        out.push(IdImage {
            rgb: frame.data,
            height: frame.height,
            width: frame.width,
            seed: p.seed.wrapping_add(img as u64),
        });
    }
    tm.vae = t0.elapsed().as_secs_f64();
    tm.total = t_all.elapsed().as_secs_f64();
    if prof_on() {
        eprintln!(
            "ideogram: median step {:.2}s, vae {:.2}s, total {:.2}s",
            tm.median_step(),
            tm.vae,
            tm.total
        );
    }
    Ok((out, tm))
}

/// [3, H, W] in ≈[-1, 1] → RGB u8, `round((clamp(x) + 1)·127.5)` with
/// ties to even.
pub fn to_rgb_u8(x: &[f32], h: usize, w: usize) -> RgbFrame {
    let hw = h * w;
    let mut data = vec![0u8; hw * 3];
    for i in 0..hw {
        for c in 0..3 {
            let v = (x[c * hw + i].clamp(-1.0, 1.0) + 1.0) * 127.5;
            data[i * 3 + c] = v.round_ties_even() as u8;
        }
    }
    RgbFrame { width: w, height: h, data }
}

// ───────────────────────────── PIL bicubic (8 bpc, 22-bit weights) ────

fn pil_bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

struct PilTaps {
    bounds: Vec<(usize, usize)>,
    k: Vec<i32>,
    ksize: usize,
}

const PIL_PRECISION_BITS: u32 = 32 - 8 - 2;

/// `precompute_coeffs` + `normalize_coeffs_8bpc` of PIL's Resample.c.
fn pil_taps(in_size: usize, out_size: usize) -> PilTaps {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut k = vec![0i32; out_size * ksize];
    let mut kf = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) - xmin;
        let xmax = xmax.clamp(0, ksize as i64) as usize;
        let mut ww = 0.0;
        for (x, w) in kf.iter_mut().enumerate().take(xmax) {
            *w = pil_bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            ww += *w;
        }
        for (x, &w) in kf.iter().enumerate().take(xmax) {
            let w = if ww != 0.0 { w / ww } else { w };
            let v = w * (1u64 << PIL_PRECISION_BITS) as f64;
            k[xx * ksize + x] = if w < 0.0 { (-0.5 + v) as i32 } else { (0.5 + v) as i32 };
        }
        bounds.push((xmin as usize, xmax));
    }
    PilTaps { bounds, k, ksize }
}

fn pil_pass(src: &[u8], outer: usize, len_in: usize, inner: usize, taps: &PilTaps, len_out: usize) -> Vec<u8> {
    let _ = len_in;
    let mut out = vec![0u8; outer * len_out * inner];
    let round = 1i64 << (PIL_PRECISION_BITS - 1);
    for o in 0..outer {
        let s = &src[o * len_in * inner..(o + 1) * len_in * inner];
        let d = &mut out[o * len_out * inner..(o + 1) * len_out * inner];
        for (i, &(x0, n)) in taps.bounds.iter().enumerate() {
            let w = &taps.k[i * taps.ksize..i * taps.ksize + n];
            for c in 0..inner {
                let mut acc = round;
                for (j, &wj) in w.iter().enumerate() {
                    acc += s[(x0 + j) * inner + c] as i64 * wj as i64;
                }
                d[i * inner + c] = (acc >> PIL_PRECISION_BITS).clamp(0, 255) as u8;
            }
        }
    }
    out
}

/// PIL's `Image.resize(size, BICUBIC)` on RGB: horizontal pass, then
/// vertical, each rounded to uint8; an unchanged axis is skipped.
pub fn pil_resize_bicubic(img: &RgbFrame, width: usize, height: usize) -> RgbFrame {
    let (h0, w0) = (img.height, img.width);
    let mut cur = img.data.clone();
    if width != w0 {
        cur = pil_pass(&cur, h0, w0, 3, &pil_taps(w0, width), width);
    }
    if height != h0 {
        cur = pil_pass(&cur, 1, h0, width * 3, &pil_taps(h0, height), height);
    }
    RgbFrame { width, height, data: cur }
}

// ───────────────────────────── snapback (ideogram4/snapback.py) ───────

const CHANGE_THRESHOLD: f32 = 15.0;
const BLUR_SIGMA: f64 = 8.0;
const FEATHER: f32 = 60.0;

/// cv2.GaussianBlur(d, (0, 0), σ) on one f32 plane: kernel size
/// round(8σ + 1) | 1, BORDER_REFLECT_101, separable.
fn gaussian_blur(src: &[f32], h: usize, w: usize, sigma: f64) -> Vec<f32> {
    let n = (((sigma * 4.0 * 2.0 + 1.0).round_ties_even()) as usize) | 1;
    let half = (n - 1) as f64 * 0.5;
    let mut k: Vec<f64> = (0..n).map(|i| (-0.5 / (sigma * sigma) * (i as f64 - half).powi(2)).exp()).collect();
    let sum: f64 = k.iter().sum();
    for v in &mut k {
        *v = ((*v / sum) as f32) as f64;
    }
    let r = n / 2;
    let refl = |i: isize, len: usize| -> usize {
        let len = len as isize;
        if len == 1 {
            return 0;
        }
        let mut i = i;
        loop {
            if i < 0 {
                i = -i;
            } else if i >= len {
                i = 2 * len - 2 - i;
            } else {
                return i as usize;
            }
        }
    };
    let mut tmp = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0f64;
            for (j, &kv) in k.iter().enumerate() {
                s += kv * src[y * w + refl(x as isize + j as isize - r as isize, w)] as f64;
            }
            tmp[y * w + x] = s as f32;
        }
    }
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0f64;
            for (j, &kv) in k.iter().enumerate() {
                s += kv * tmp[refl(y as isize + j as isize - r as isize, h) * w + x] as f64;
            }
            out[y * w + x] = s as f32;
        }
    }
    out
}

/// cv2.distanceTransform(src, DIST_L2, 5): the 5×5 chamfer (1, 1.4,
/// 2.1969) in 16-bit fixed point, distance to the nearest zero of `src`.
fn distance_transform_5x5(src: &[u8], h: usize, w: usize) -> Vec<f32> {
    const SHIFT: u32 = 16;
    const DIST_MAX: u32 = (i32::MAX >> 2) as u32;
    let fx = |v: f64| (v * (1u32 << SHIFT) as f64).round_ties_even() as u32;
    let (hv, diag, long) = (fx(1.0), fx(1.4), fx(2.1969));
    const B: usize = 2;
    let ws = w + 2 * B;
    let mut t = vec![DIST_MAX; (h + 2 * B) * ws];
    let at = |y: usize, x: usize| y * ws + x;
    for i in 0..h {
        for j in 0..w {
            let (y, x) = (i + B, j + B);
            if src[i * w + j] == 0 {
                t[at(y, x)] = 0;
            } else {
                let mut t0 = t[at(y - 2, x - 1)] + long;
                t0 = t0.min(t[at(y - 2, x + 1)] + long);
                t0 = t0.min(t[at(y - 1, x - 2)] + long);
                t0 = t0.min(t[at(y - 1, x - 1)] + diag);
                t0 = t0.min(t[at(y - 1, x)] + hv);
                t0 = t0.min(t[at(y - 1, x + 1)] + diag);
                t0 = t0.min(t[at(y - 1, x + 2)] + long);
                t0 = t0.min(t[at(y, x - 1)] + hv);
                t[at(y, x)] = t0;
            }
        }
    }
    let scale = 1.0f32 / (1u32 << SHIFT) as f32;
    let mut d = vec![0f32; h * w];
    for i in (0..h).rev() {
        for j in (0..w).rev() {
            let (y, x) = (i + B, j + B);
            let mut t0 = t[at(y, x)];
            if t0 > hv {
                t0 = t0.min(t[at(y + 2, x + 1)] + long);
                t0 = t0.min(t[at(y + 2, x - 1)] + long);
                t0 = t0.min(t[at(y + 1, x + 2)] + long);
                t0 = t0.min(t[at(y + 1, x + 1)] + diag);
                t0 = t0.min(t[at(y + 1, x)] + hv);
                t0 = t0.min(t[at(y + 1, x - 1)] + diag);
                t0 = t0.min(t[at(y + 1, x - 2)] + long);
                t0 = t0.min(t[at(y, x + 1)] + hv);
                t[at(y, x)] = t0;
            }
            d[i * w + j] = t0 as f32 * scale;
        }
    }
    d
}

/// cv2.dilate(mask, getStructuringElement(MORPH_ELLIPSE, (k, k))).
fn dilate_ellipse(mask: &[u8], h: usize, w: usize, k: usize) -> Vec<u8> {
    let r = (k / 2) as i64;
    let inv_r2 = if r > 0 { 1.0 / (r * r) as f64 } else { 0.0 };
    // per kernel row: the half-open column span [c − dx, c + dx + 1)
    let spans: Vec<(i64, i64)> = (0..k as i64)
        .map(|i| {
            let dy = i - r;
            let dx = (r as f64 * (((r * r - dy * dy) as f64) * inv_r2).sqrt()).round_ties_even() as i64;
            ((r - dx).max(0) - r, (r + dx + 1).min(k as i64) - r)
        })
        .collect();
    let mut pre = vec![0u32; h * (w + 1)];
    for y in 0..h {
        for x in 0..w {
            pre[y * (w + 1) + x + 1] = pre[y * (w + 1) + x] + (mask[y * w + x] != 0) as u32;
        }
    }
    let mut out = vec![0u8; h * w];
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let hit = spans.iter().enumerate().any(|(i, &(a, b))| {
                let yy = y + i as i64 - r;
                if yy < 0 || yy >= h as i64 {
                    return false;
                }
                let (lo, hi) = ((x + a).max(0), (x + b).min(w as i64));
                lo < hi && pre[yy as usize * (w + 1) + hi as usize] > pre[yy as usize * (w + 1) + lo as usize]
            });
            out[y as usize * w + x as usize] = hit as u8;
        }
    }
    out
}

const RGB2XYZ: [f32; 9] = [0.412453, 0.357580, 0.180423, 0.212671, 0.715160, 0.072169, 0.019334, 0.119193, 0.950227];
const XYZ2RGB: [f32; 9] = [3.240479, -1.53715, -0.498535, -0.969256, 1.875991, 0.041556, 0.055648, -0.204043, 1.057311];
const D65: [f32; 3] = [0.950456, 1.0, 1.088754];

/// cv2.cvtColor(rgb/255 as f32, COLOR_RGB2LAB), per pixel.
fn rgb_to_lab(px: [u8; 3]) -> [f32; 3] {
    let g = |v: u8| {
        let x = v as f32 / 255.0;
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    };
    let (r, gg, b) = (g(px[0]), g(px[1]), g(px[2]));
    let m = |i: usize| (RGB2XYZ[i * 3] * r + RGB2XYZ[i * 3 + 1] * gg + RGB2XYZ[i * 3 + 2] * b) / D65[i];
    let (x, y, z) = (m(0), m(1), m(2));
    let f = |t: f32| if t > 0.008856 { t.powf(1.0 / 3.0) } else { 7.787 * t + 16.0 / 116.0 };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    let l = if y > 0.008856 { 116.0 * fy - 16.0 } else { 903.3 * y };
    [l, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// cv2.cvtColor(lab, COLOR_LAB2RGB) → clip(0, 1)·255, rounded (ties even).
fn lab_to_rgb(lab: [f32; 3]) -> [u8; 3] {
    let (li, ai, bi) = (lab[0], lab[1], lab[2]);
    let (y, fy) = if li <= 0.008856 * 903.3 {
        let y = li / 903.3;
        (y, 7.787 * y + 16.0 / 116.0)
    } else {
        let fy = (li + 16.0) / 116.0;
        (fy * fy * fy, fy)
    };
    let fthr = 7.787 * 0.008856 + 16.0 / 116.0;
    let inv = |f: f32| if f <= fthr { (f - 16.0 / 116.0) / 7.787 } else { f * f * f };
    let x = inv(ai / 500.0 + fy);
    let z = inv(fy - bi / 200.0);
    let mut out = [0u8; 3];
    for (i, o) in out.iter_mut().enumerate() {
        let v = XYZ2RGB[i * 3] * D65[0] * x + XYZ2RGB[i * 3 + 1] * D65[1] * y + XYZ2RGB[i * 3 + 2] * D65[2] * z;
        let v = v.clamp(0.0, 1.0);
        let v = if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        *o = (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
    }
    out
}

/// `diff_snapback(output, reference)`: restore the pixels the edit did not
/// change (blurred mean |Δ| < 15) from the reference, feathered over 60 px,
/// after shifting the output's LAB means on a 60-px ring around the change
/// onto the reference's. Both frames have the same size.
pub fn diff_snapback(out: &RgbFrame, reference: &RgbFrame) -> RgbFrame {
    let (h, w) = (out.height, out.width);
    let n = h * w;
    let mut d = vec![0f32; n];
    for (i, dv) in d.iter_mut().enumerate() {
        let mut s = 0f32;
        for c in 0..3 {
            s += (out.data[i * 3 + c] as f32 - reference.data[i * 3 + c] as f32).abs();
        }
        *dv = s / 3.0;
    }
    let d = gaussian_blur(&d, h, w, BLUR_SIGMA);
    let core: Vec<u8> = d.iter().map(|&v| (v >= CHANGE_THRESHOLD) as u8).collect();
    let inv: Vec<u8> = core.iter().map(|&c| 1 - c).collect();
    let dist = distance_transform_5x5(&inv, h, w);
    let alpha: Vec<f32> = dist
        .iter()
        .map(|&dv| {
            let a = (1.0 - dv / FEATHER).clamp(0.0, 1.0);
            a * a * (3.0 - 2.0 * a)
        })
        .collect();
    let mut o: Vec<f32> = out.data.iter().map(|&v| v as f32).collect();
    if core.iter().any(|&c| c != 0) {
        let ksz = 2 * (FEATHER.round() as usize).max(1) + 1;
        let dil = dilate_ellipse(&core, h, w, ksz);
        let ring: Vec<usize> = (0..n).filter(|&i| dil[i] != 0 && core[i] == 0).collect();
        if ring.len() > 50 {
            let lab_o: Vec<[f32; 3]> =
                (0..n).map(|i| rgb_to_lab([out.data[i * 3], out.data[i * 3 + 1], out.data[i * 3 + 2]])).collect();
            let mut shift = [0f32; 3];
            for (c, sh) in shift.iter_mut().enumerate() {
                let (mut so, mut sr) = (0f64, 0f64);
                for &i in &ring {
                    so += lab_o[i][c] as f64;
                    let p = &reference.data[i * 3..i * 3 + 3];
                    sr += rgb_to_lab([p[0], p[1], p[2]])[c] as f64;
                }
                *sh = ((sr - so) / ring.len() as f64) as f32;
            }
            for (i, lab) in lab_o.iter().enumerate() {
                let rgb = lab_to_rgb([lab[0] + shift[0], lab[1] + shift[1], lab[2] + shift[2]]);
                for c in 0..3 {
                    o[i * 3 + c] = rgb[c] as f32;
                }
            }
        }
    }
    let mut data = vec![0u8; n * 3];
    for i in 0..n {
        let a = alpha[i];
        for c in 0..3 {
            let v = reference.data[i * 3 + c] as f32 * (1.0 - a) + o[i * 3 + c] * a;
            data[i * 3 + c] = v.clamp(0.0, 255.0) as u8;
        }
    }
    RgbFrame { width: w, height: h, data }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_text_matches_reference_template() {
        assert_eq!(chat_text("a cat", false), "<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(chat_text("a cat", true), "<|im_start|>user\na cat<|im_end|>\n");
    }

    #[test]
    fn ellipse_spans_match_opencv() {
        // getStructuringElement(MORPH_ELLIPSE, (5, 5)) =
        // 00100 / 11111 / 11111 / 11111 / 00100
        let mut m = vec![0u8; 81];
        m[4 * 9 + 4] = 1;
        let d = dilate_ellipse(&m, 9, 9, 5);
        let rows: Vec<String> = (2..7)
            .map(|y| (2..7).map(|x| char::from(b'0' + d[y * 9 + x])).collect())
            .collect();
        assert_eq!(rows, ["00100", "11111", "11111", "11111", "00100"]);
    }

    #[test]
    fn chamfer_distances() {
        // a single zero pixel: neighbours at 1, 1.4, 2.1969, 2
        let (h, w) = (7, 7);
        let mut src = vec![1u8; h * w];
        src[3 * w + 3] = 0;
        let d = distance_transform_5x5(&src, h, w);
        let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
        assert!(near(d[3 * w + 3], 0.0));
        assert!(near(d[3 * w + 4], 1.0));
        assert!(near(d[4 * w + 4], 1.4));
        assert!(near(d[5 * w + 4], 2.1969));
        assert!(near(d[3 * w + 5], 2.0));
    }

    #[test]
    fn lab_round_trip() {
        for px in [[0u8, 0, 0], [255, 255, 255], [12, 200, 77], [250, 3, 128]] {
            assert_eq!(lab_to_rgb(rgb_to_lab(px)), px);
        }
        let l = rgb_to_lab([255, 255, 255]);
        assert!((l[0] - 100.0).abs() < 1e-2 && l[1].abs() < 1e-2 && l[2].abs() < 1e-2);
    }

    #[test]
    fn pil_resize_identity_and_constant() {
        let img = RgbFrame { width: 4, height: 3, data: (0..36).map(|v| v as u8 * 7).collect() };
        assert_eq!(pil_resize_bicubic(&img, 4, 3).data, img.data);
        let flat = RgbFrame { width: 10, height: 6, data: vec![77; 180] };
        let r = pil_resize_bicubic(&flat, 7, 9);
        assert!(r.data.iter().all(|&v| v == 77));
    }

    #[test]
    fn rgb_rounding_ties_to_even() {
        // x = 0 → 127.5 → 128 (even); x = -1 + 1/127.5 → 1.0
        let f = to_rgb_u8(&[0.0, -1.0, 1.0], 1, 1);
        assert_eq!(f.data, vec![128, 0, 255]);
    }
}
