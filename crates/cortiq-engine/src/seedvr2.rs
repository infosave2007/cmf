//! SeedVR2: one-step image/video super-resolution, read from a `seedvr2` container
//! (`cortiq seedvr2-pack`). This module is the transformer's and the VAE's
//! geometry, the exact host path of the one-step pipeline, and the command's
//! entry; a device program would live beside it.
//!
//! The stack (ByteDance SeedVR2, the 7B and 3B releases):
//! - `VideoAutoencoderKLWrapper` over `attn_video_vae.py`: 8× spatial, 4×
//!   temporal (a still frame is 8×), 16 latent channels, scale 0.9152. The
//!   weights are inflated 3-D (every convolution is 3×3×3, `full` receptive
//!   field); one frame makes the causal temporal padding replicate it, so
//!   every convolution collapses to a 2-D kernel equal to the sum of its
//!   three temporal slices, and the upsamplers' `upscale_conv` keeps only the
//!   channel groups of the frame the `remove_head` keeps.
//! - `NaDiT`: 2×2 patches (`vid_in`: 33 = 16 noise + 16 latent + 1 ones),
//!   `timestep = 1000.0` through a 256-sinusoid embedding and an MLP to
//!   `6·dim`, AdaSingle modulation (shift, scale, gate), RMS norms without
//!   affine (ε 1e-5), per-head q/k RMS norms with a weight, window attention
//!   (720p by size: plain and shifted windows on odd layers, text repeated
//!   into every window and pooled by mean) with a 3-D RoPE, and an MLP
//!   (tanh GELU for the 7B, SwiGLU for the 3B). The 7B rotates the first 60
//!   of 128 dimensions with pixel frequencies (linspace(1,128,10)·π), the 3B
//!   the first 126 with language frequencies on integer positions offset by
//!   the text length; the 3B's last 22 blocks share `all` weights between the
//!   streams and its output norm/ada runs before `vid_out`.
//! - The pipeline (ComfyUI-SeedVR2's image path, a special case): bicubic
//!   antialias resize to the short side, pad to 16 with zeros, encode,
//!   `noise = randn` (or the given noise), `x0 = noise − v`, decode, LAB
//!   colour transfer to the resized picture, scale the alpha back with
//!   Lanczos.
//!
//! Not reproduced bit for bit against the CUDA fp16 reference (the noise of
//! the production node is a CUDA Philox stream, the arithmetic here is f32
//! on the host); a run with a supplied noise matches the fp32 CPU reference
//! stage by stage (`cortiq upscale --check DIR`: the velocity 6e-6, the
//! decoded picture 4e-6 relative). The last stage, the LAB colour transfer,
//! agrees within 5e-3: its histogram matching assigns the reference's
//! sorted values to the ranks of the source, and pixels that share one LAB
//! value (clamped flats, the white point) get the same set of values in a
//! different order than torch's unstable sort puts them — a stable
//! `argsort` in torch itself moves the result by the same 5e-3.

use crate::dit::cmf_f32;
use crate::pool::Pool;
use crate::qtensor::f16_row_to_f32;
use crate::s2v::pool_rows;
use crate::gpu::{SvBlock, SvDitJob, SvMat, SvMod, SvPlan, SvStream, SvVaeOp};
use crate::zimage::host_gemm;
use cortiq_core::CmfModel;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub const ARCH_NAME: &str = "seedvr2";
/// The latent scale: `z = mean · 0.9152` on encode, `mean = z / 0.9152` on decode.
pub const VAE_SCALE: f32 = 0.9152;
/// The distilled one-step sampler's timestep.
pub const TIMESTEP: f32 = 1000.0;
/// The width of the VAE's mid-block attention (one head of 512).
const VAE_ATTN: usize = 512;
/// The VAE's group norm: 32 groups, ε 1e-6.
const VAE_GROUPS: usize = 32;
const GN_EPS: f64 = 1e-6;
/// The transformer's norms (the checkpoint's `norm_eps`).
const NORM_EPS: f64 = 1e-5;
const HEAD_DIM: usize = 128;
/// The canned positive conditioning's token count.
const TXT_LEN: usize = 58;
/// The VAE's mid-block spatial attention is one 512-wide head.
const VAE_HEAD_DIM: usize = 512;

/// Whether `m` is a SeedVR2 container.
pub fn is_seedvr2(m: &CmfModel) -> bool {
    m.header.arch.arch_name == ARCH_NAME
}

fn cfg_json(m: &CmfModel, name: &str) -> Result<serde_json::Value, String> {
    let raw = m.tensor_bytes(name).map_err(|e| e.to_string())?;
    serde_json::from_slice(raw).map_err(|e| format!("{name}: {e}"))
}

/// The colour correction of the pipeline's output against the resized input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorFix {
    #[default]
    None,
    /// Wavelet reconstruction, then CIELAB histogram matching (weight 0.8).
    Lab,
    /// Wavelet reconstruction only: the style's low frequencies.
    Wavelet,
}

impl ColorFix {
    pub fn parse(s: &str) -> Result<ColorFix, String> {
        match s {
            "none" => Ok(ColorFix::None),
            "lab" => Ok(ColorFix::Lab),
            "wavelet" => Ok(ColorFix::Wavelet),
            o => Err(format!("color {o}: none, lab or wavelet")),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            ColorFix::None => "none",
            ColorFix::Lab => "lab",
            ColorFix::Wavelet => "wavelet",
        }
    }
}

/// What happens to the source's alpha channel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AlphaMode {
    /// The source's alpha, scaled to the output's size with Lanczos.
    #[default]
    Original,
    /// The model's own alpha (the generated samples are opaque here, so 255).
    Model,
    /// No alpha: an RGB picture.
    None,
}

impl AlphaMode {
    pub fn parse(s: &str) -> Result<AlphaMode, String> {
        match s {
            "original" => Ok(AlphaMode::Original),
            "model" => Ok(AlphaMode::Model),
            "none" => Ok(AlphaMode::None),
            o => Err(format!("alpha {o}: original, model or none")),
        }
    }
}

/// A source picture: RGB, optionally with an alpha channel, in rows of `w`.
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
    pub alpha: Option<Vec<u8>>,
}

impl Picture {
    /// Read a picture file (PNG and the formats the engine's `image` crate
    /// decodes), keeping its alpha channel when it has one.
    pub fn read(path: &Path) -> Result<Picture, String> {
        let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (w, h) = (img.width() as usize, img.height() as usize);
        let has_alpha = img.color().has_alpha();
        let rgba = img.to_rgba8();
        let mut rgb = vec![0u8; w * h * 3];
        let mut alpha = if has_alpha { Some(vec![0u8; w * h]) } else { None };
        for (i, p) in rgba.pixels().enumerate() {
            rgb[i * 3] = p[0];
            rgb[i * 3 + 1] = p[1];
            rgb[i * 3 + 2] = p[2];
            if let Some(a) = alpha.as_mut() {
                a[i] = p[3];
            }
        }
        Ok(Picture { w, h, rgb, alpha })
    }

    /// Write the picture as PNG: RGBA when it has an alpha channel.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        use image::ImageEncoder;
        let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let buf = std::io::BufWriter::new(file);
        let enc = image::codecs::png::PngEncoder::new(buf);
        match &self.alpha {
            Some(a) => {
                let mut rgba = vec![0u8; self.w * self.h * 4];
                for i in 0..self.w * self.h {
                    rgba[i * 4..i * 4 + 3].copy_from_slice(&self.rgb[i * 3..i * 3 + 3]);
                    rgba[i * 4 + 3] = a[i];
                }
                enc.write_image(&rgba, self.w as u32, self.h as u32, image::ExtendedColorType::Rgba8)
            }
            None => enc.write_image(&self.rgb, self.w as u32, self.h as u32, image::ExtendedColorType::Rgb8),
        }
        .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The picture as f32 planes `[3][h][w]` in 0..1 (rows of `w`).
    pub fn planes(&self) -> Vec<f32> {
        let n = self.w * self.h;
        let mut v = vec![0f32; n * 3];
        for (i, p) in self.rgb.chunks_exact(3).enumerate() {
            v[i] = p[0] as f32 / 255.0;
            v[n + i] = p[1] as f32 / 255.0;
            v[2 * n + i] = p[2] as f32 / 255.0;
        }
        v
    }
}

/// Run `f(row, &mut row)` over `width`-wide rows of `v` on `threads` cores.
fn par_rows<T: Send>(v: &mut [T], width: usize, threads: usize, f: &(dyn Fn(usize, &mut [T]) + Sync)) {
    let rows = v.len() / width;
    if rows == 0 {
        return;
    }
    let threads = threads.max(1);
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (t, part) in v.chunks_mut(per * width).enumerate() {
            s.spawn(move || {
                for (j, row) in part.chunks_mut(width).enumerate() {
                    f(t * per + j, row);
                }
            });
        }
    });
}

/// Run `work(lo, hi)` over `tasks` split into `threads` ranges.
fn par_task_rows(tasks: usize, threads: usize, work: &(dyn Fn(usize, usize) + Sync)) {
    let threads = threads.max(1).min(tasks.max(1));
    let per = tasks.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for t in 0..threads {
            let (lo, hi) = (t * per, ((t + 1) * per).min(tasks));
            if lo >= hi {
                continue;
            }
            s.spawn(move || work(lo, hi));
        }
    });
}

// ── the resizing of the input and of the alpha ──────────────────────────

/// torchvision's bicubic coefficients (a = -0.5) at `x` (its `cubic` with
/// the width always 2: the AA kernel never goes past a radius of 2).
fn cubic_a(x: f32) -> f32 {
    const A: f32 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// The antialias bicubic taps of one output size: `(xmin, weights)` per
/// output position, as torchvision's `resize_weights_aa` computes them.
fn resize_weights_aa(in_size: usize, out_size: usize) -> (Vec<usize>, Vec<Vec<f32>>) {
    let scale = in_size as f32 / out_size as f32;
    let interp_size = 4.0f32;
    let support = if scale >= 1.0 { (interp_size * 0.5) * scale } else { interp_size * 0.5 };
    let max_interp_size = (support.ceil() as usize) * 2 + 1;
    let invscale = if scale >= 1.0 { 1.0f32 / scale } else { 1.0f32 };
    let mut xmins = Vec::with_capacity(out_size);
    let mut ws = Vec::with_capacity(out_size);
    for i in 0..out_size {
        let center = (scale as f64 * (i as f64 + 0.5)) as f32;
        let a = center - support;
        let xmin = ((a as f64 + 0.5) as i64).max(0) as usize;
        let b = center + support;
        let xmax = (((b as f64 + 0.5) as i64).max(0) as usize).min(in_size);
        let xsize = xmax.saturating_sub(xmin).min(max_interp_size);
        let mut w = vec![0f32; max_interp_size];
        let mut tot = 0f32;
        for j in 0..xsize {
            let t = (j + xmin) as f32 - center + 0.5;
            let arg = (t as f64 * invscale as f64) as f32;
            let wj = cubic_a(arg);
            w[j] = wj;
            tot += wj;
        }
        if tot != 0.0 {
            for v in w.iter_mut().take(xsize) {
                *v /= tot;
            }
        }
        xmins.push(xmin);
        ws.push(w);
    }
    (xmins, ws)
}

/// One axis of the antialias resize: rows (`rows_axis`) or columns, in f32
/// with the reference's accumulation order.
fn resize_aa_axis(src: &[f32], c: usize, h: usize, w: usize, out: usize, rows_axis: bool, threads: usize) -> Vec<f32> {
    let in_size = if rows_axis { h } else { w };
    let (xmins, ws) = resize_weights_aa(in_size, out);
    let (o_h, o_w) = if rows_axis { (out, w) } else { (h, out) };
    let mut dst = vec![0f32; c * o_h * o_w];
    let mis = ws[0].len();
    // The worker closures only need the buffer address; carrying it as an
    // integer keeps the closure Send + Sync (a raw pointer would not be).
    let p = dst.as_mut_ptr() as usize;
    if rows_axis {
        let tasks = c * o_h;
        let work = &|lo: usize, hi: usize| {
            for t in lo..hi {
                let (ch, oy) = (t / o_h, t % o_h);
                let (xmin, wts) = (&xmins[oy], &ws[oy]);
                let in_plane = &src[ch * h * w..(ch + 1) * h * w];
                // SAFETY: each task owns disjoint output rows.
                let out_row =
                    unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(t * o_w), o_w) };
                for (xx, o) in out_row.iter_mut().enumerate() {
                    let mut acc = 0f32;
                    let mut first = true;
                    for j in 0..mis {
                        let wt = wts[j];
                        if wt == 0.0 {
                            continue;
                        }
                        let x = xmin + j;
                        if x >= h {
                            break;
                        }
                        let v = in_plane[x * w + xx] * wt;
                        if first {
                            acc = v;
                            first = false;
                        } else {
                            acc += v;
                        }
                    }
                    *o = acc;
                }
            }
        };
        par_task_rows(tasks, threads, work);
    } else {
        let tasks = c * h;
        let work = &|lo: usize, hi: usize| {
            for t in lo..hi {
                let (ch, y) = (t / h, t % h);
                let in_row = &src[(ch * h + y) * w..(ch * h + y + 1) * w];
                // SAFETY: each task owns disjoint output rows.
                let out_row =
                    unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(t * o_w), o_w) };
                for (ox, o) in out_row.iter_mut().enumerate() {
                    let (xmin, wts) = (&xmins[ox], &ws[ox]);
                    let mut acc = 0f32;
                    let mut first = true;
                    for j in 0..mis {
                        let wt = wts[j];
                        if wt == 0.0 {
                            continue;
                        }
                        let x = xmin + j;
                        if x >= w {
                            break;
                        }
                        let v = in_row[x] * wt;
                        if first {
                            acc = v;
                            first = false;
                        } else {
                            acc += v;
                        }
                    }
                    *o = acc;
                }
            }
        };
        par_task_rows(tasks, threads, work);
    }
    dst
}

/// The antialias bicubic resize of `x [c][h][w]` to `[c][out_h][out_w]`,
/// first the rows then the columns (torchvision's order), f32.
fn resize_aa(x: &[f32], c: usize, h: usize, w: usize, out_h: usize, out_w: usize, threads: usize) -> Vec<f32> {
    let mid = if out_h != h { resize_aa_axis(x, c, h, w, out_h, true, threads) } else { x.to_vec() };
    if out_w != w {
        // the rows pass left the frame at `out_h` rows of `w` columns
        resize_aa_axis(&mid, c, out_h, w, out_w, false, threads)
    } else {
        mid
    }
}

/// The size torchvision's `Resize` picks for an integer short side: the
/// short side `res`, the long side `int(res · long / short)` (truncated).
pub fn tv_size(w: usize, h: usize, res: usize) -> (usize, usize) {
    let (short, long, transposed) = if h <= w { (h, w, false) } else { (w, h, true) };
    let new_short = res;
    let new_long = ((res as f64) * (long as f64) / (short as f64)) as usize;
    if transposed {
        (new_short, new_long)
    } else {
        (new_long, new_short)
    }
}

/// torchvision's second resize when a side exceeds the limit: `round` of
/// both sides scaled by `limit / longest` (Python's round: ties to even).
pub fn limit_size(w: usize, h: usize, limit: usize) -> (usize, usize) {
    let longest = w.max(h);
    let sc = limit as f64 / longest as f64;
    let nw = (w as f64 * sc).round_ties_even().max(1.0) as usize;
    let nh = (h as f64 * sc).round_ties_even().max(1.0) as usize;
    (nw, nh)
}

/// The sinc of `x` in turns of π (PIL's `sinc`).
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let x = x * std::f64::consts::PI;
    x.sin() / x
}

/// PIL's Lanczos filter (`a = 3`).
fn lanczos(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// PIL's fixed-point weights for one axis of a Lanczos resize (precision 22).
fn lanczos_coeffs(in_size: usize, out_size: usize) -> Vec<(usize, Vec<i64>)> {
    const PREC: i32 = 22;
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 3.0 * filterscale;
    let ss = 1.0 / filterscale;
    let mut out = Vec::with_capacity(out_size);
    for i in 0..out_size {
        let center = (i as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = (((center + support + 0.5) as i64).max(0) as usize).min(in_size);
        let n = xmax.saturating_sub(xmin);
        let mut w: Vec<f64> = (0..n)
            .map(|k| lanczos(((k + xmin) as f64 - center + 0.5) * ss))
            .collect();
        let tot: f64 = w.iter().sum();
        for v in w.iter_mut() {
            *v /= tot;
        }
        let k: Vec<i64> = w.iter().map(|v| (*v * (1i64 << PREC) as f64) as i64).collect();
        out.push((xmin, k));
    }
    out
}

/// Enlarge the 8-bit plane `src [h][w]` to `[oh][ow]` as PIL's
/// `Image.resize(..., LANCZOS)` does: a horizontal pass into 8-bit, then a
/// vertical one (fixed point, precision 22, round to nearest).
pub fn resize_lanczos_u8(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    const PREC: u32 = 22;
    let mut mid = vec![0u8; h * ow];
    if ow != w {
        let cs = lanczos_coeffs(w, ow);
        for y in 0..h {
            let row = &src[y * w..(y + 1) * w];
            for (x, (xmin, k)) in cs.iter().enumerate() {
                let mut acc = 0i64;
                for (j, &kj) in k.iter().enumerate() {
                    acc += row[xmin + j] as i64 * kj;
                }
                let v = (acc + (1i64 << (PREC - 1))) >> PREC;
                mid[y * ow + x] = v.clamp(0, 255) as u8;
            }
        }
    } else {
        mid.copy_from_slice(src);
    }
    let mut out = vec![0u8; oh * ow];
    if oh != h {
        let cs = lanczos_coeffs(h, oh);
        for (y, (ymin, k)) in cs.iter().enumerate() {
            for x in 0..ow {
                let mut acc = 0i64;
                for (j, &kj) in k.iter().enumerate() {
                    acc += mid[(ymin + j) * ow + x] as i64 * kj;
                }
                let v = (acc + (1i64 << (PREC - 1))) >> PREC;
                out[y * ow + x] = v.clamp(0, 255) as u8;
            }
        }
    } else {
        out.copy_from_slice(&mid);
    }
    out
}

// ── the colour correction (color_fix.py) ────────────────────────────────

/// `wavelet_blur`: the 3×3 Gaussian at `radius` dilation, replicate borders.
fn wavelet_blur(img: &[f32], c: usize, h: usize, w: usize, radius: usize, threads: usize) -> Vec<f32> {
    const K: [f32; 9] = [0.0625, 0.125, 0.0625, 0.125, 0.25, 0.125, 0.0625, 0.125, 0.0625];
    let r = radius.min((h.min(w) / 8).max(1));
    let mut out = vec![0f32; img.len()];
    for ch in 0..c {
        let pin = &img[ch * h * w..(ch + 1) * h * w];
        let pout = &mut out[ch * h * w..(ch + 1) * h * w];
        par_rows(pout, w, threads, &|y, row| {
            let ys = [y.saturating_sub(r), y, (y + r).min(h - 1)];
            for (x, o) in row.iter_mut().enumerate() {
                let xs = [x.saturating_sub(r), x, (x + r).min(w - 1)];
                let mut acc = 0f32;
                for dy in 0..3 {
                    let base = ys[dy] * w;
                    for dx in 0..3 {
                        acc += pin[base + xs[dx]] * K[dy * 3 + dx];
                    }
                }
                *o = acc;
            }
        });
    }
    out
}

/// `wavelet_decomposition`: five levels, the high-frequency residual and the
/// last low-pass image.
fn wavelet_decomposition(img: &[f32], c: usize, h: usize, w: usize, threads: usize) -> (Vec<f32>, Vec<f32>) {
    let mut high = vec![0f32; img.len()];
    let mut cur = img.to_vec();
    for i in 0..5 {
        let low = wavelet_blur(&cur, c, h, w, 1usize << i, threads);
        for k in 0..high.len() {
            high[k] = high[k] + cur[k] - low[k];
        }
        cur = low;
    }
    (high, cur)
}

/// `wavelet_reconstruction`: the content's detail, the style's low-pass
/// colour, clamped to −1..1.
fn wavelet_reconstruction(content: &[f32], style: &[f32], c: usize, h: usize, w: usize, threads: usize) -> Vec<f32> {
    let (ch, _) = wavelet_decomposition(content, c, h, w, threads);
    let (_, sl) = wavelet_decomposition(style, c, h, w, threads);
    ch.iter().zip(&sl).map(|(a, b)| (a + b).clamp(-1.0, 1.0)).collect()
}

/// sRGB → CIELAB (D65), planar [3][h][w] in 0..1 → three planes in pixel
/// order (L, a*, b*), f32.
fn rgb_to_lab(rgb: &[f32], h: usize, w: usize, threads: usize) -> [Vec<f32>; 3] {
    const EPS: f32 = 6.0 / 29.0;
    let kappa = (29.0f32 / 3.0).powi(3);
    let eps3 = EPS * EPS * EPS;
    let n = h * w;
    let mut l = vec![0f32; n];
    let mut a = vec![0f32; n];
    let mut b = vec![0f32; n];
    let chunk = n.div_ceil(threads.max(1)).max(1);
    let (r, g, bl) = (&rgb[..n], &rgb[n..2 * n], &rgb[2 * n..]);
    let lin = |v: f32| -> f32 {
        if v > 0.04045 {
            ((v + 0.055) / 1.055).powf(2.4)
        } else {
            v / 12.92
        }
    };
    let f = |t: f32| -> f32 {
        if t > eps3 {
            t.powf(1.0 / 3.0)
        } else {
            (kappa * t + 16.0) / 116.0
        }
    };
    std::thread::scope(|s| {
        let (mut lr, mut ar, mut br) = (l.as_mut_slice(), a.as_mut_slice(), b.as_mut_slice());
        let mut lo = 0;
        while lo < n {
            let hi = (lo + chunk).min(n);
            let len = hi - lo;
            let (pl, lr2) = lr.split_at_mut(len);
            let (pa, ar2) = ar.split_at_mut(len);
            let (pb, br2) = br.split_at_mut(len);
            lr = lr2;
            ar = ar2;
            br = br2;
            let (rp, gp, bp) = (&r[lo..hi], &g[lo..hi], &bl[lo..hi]);
            s.spawn(move || {
                for i in 0..len {
                    let rl = lin(rp[i]);
                    let gl = lin(gp[i]);
                    let blv = lin(bp[i]);
                    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * blv) / 0.95047;
                    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * blv;
                    let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * blv) / 1.08883;
                    let (fx, fy, fz) = (f(x), f(y), f(z));
                    pl[i] = 116.0 * fy - 16.0;
                    pa[i] = (fx - fy) * 500.0;
                    pb[i] = (fy - fz) * 200.0;
                }
            });
            lo = hi;
        }
    });
    [l, a, b]
}

/// CIELAB → sRGB, clamped to 0..1, planar `[3][h][w]`.
fn lab_to_rgb(l: &[f32], a: &[f32], b: &[f32], threads: usize) -> Vec<f32> {
    const EPS: f32 = 6.0 / 29.0;
    let kappa = (29.0f32 / 3.0).powi(3);
    let n = l.len();
    let mut out = vec![0f32; 3 * n];
    let inv = |f: f32| -> f32 {
        if f > EPS {
            f * f * f
        } else {
            (116.0 * f - 16.0) / kappa
        }
    };
    let delin = |v: f32| -> f32 {
        let o = if v > 0.0031308 {
            1.055 * v.max(0.0).powf(1.0 / 2.4) - 0.055
        } else {
            v * 12.92
        };
        o.clamp(0.0, 1.0)
    };
    let chunk = n.div_ceil(threads.max(1)).max(1);
    let (or, orgb) = out.split_at_mut(n);
    let (og, ob) = orgb.split_at_mut(n);
    std::thread::scope(|s| {
        let (mut sr, mut sg, mut sb) = (or, og, ob);
        let mut lo = 0;
        while lo < n {
            let hi = (lo + chunk).min(n);
            let len = hi - lo;
            let (pr, sr2) = sr.split_at_mut(len);
            let (pg, sg2) = sg.split_at_mut(len);
            let (pb, sb2) = sb.split_at_mut(len);
            sr = sr2;
            sg = sg2;
            sb = sb2;
            let (cl, ca, cb) = (&l[lo..hi], &a[lo..hi], &b[lo..hi]);
            s.spawn(move || {
                for i in 0..len {
                    let fy = (cl[i] + 16.0) / 116.0;
                    let fx = ca[i] / 500.0 + fy;
                    let fz = fy - cb[i] / 200.0;
                    let x = inv(fx) * 0.95047;
                    let y = inv(fy);
                    let z = inv(fz) * 1.08883;
                    let rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
                    let gl = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
                    let bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
                    pr[i] = delin(rl);
                    pg[i] = delin(gl);
                    pb[i] = delin(bl);
                }
            });
            lo = hi;
        }
    });
    out
}

/// `_histogram_matching_channel`: every pixel gets the reference value of
/// its rank in the source.
fn hist_match(src: &[f32], reference: &[f32]) -> Vec<f32> {
    let n = src.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| src[i].total_cmp(&src[j]));
    let mut sorted_ref = reference.to_vec();
    sorted_ref.sort_unstable_by(|a, b| a.total_cmp(b));
    let m = sorted_ref.len();
    let mut out = vec![0f32; n];
    for (rank, &i) in order.iter().enumerate() {
        out[i] = if n == m {
            sorted_ref[rank]
        } else {
            let q = rank as f32 / (n.saturating_sub(1)).max(1) as f32;
            let ri = ((q * (m as f32 - 1.0)) as i64).clamp(0, m as i64 - 1) as usize;
            sorted_ref[ri]
        };
    }
    out
}

/// `lab_color_transfer(content, style, luminance_weight=0.8)`: the wavelet
/// reconstruction, then LAB histogram matching (a*, b*, and 20% of L*).
fn lab_color_transfer(content: &[f32], style: &[f32], c: usize, h: usize, w: usize, threads: usize) -> Vec<f32> {
    let base = wavelet_reconstruction(content, style, c, h, w, threads);
    let to01 = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| ((x + 1.0) * 0.5).clamp(0.0, 1.0)).collect() };
    let cs = to01(&base);
    let ss = to01(style);
    let [cl, ca, cb] = rgb_to_lab(&cs, h, w, threads);
    let [sl, sa, sb] = rgb_to_lab(&ss, h, w, threads);
    let ma = hist_match(&ca, &sa);
    let mb = hist_match(&cb, &sb);
    let ml = hist_match(&cl, &sl);
    let rl: Vec<f32> = cl.iter().zip(&ml).map(|(c, m)| c * 0.8 + m * 0.2).collect();
    let rgb = lab_to_rgb(&rl, &ma, &mb, threads);
    rgb.iter().map(|v| v * 2.0 - 1.0).collect()
}

// ── the weights: matrices and the VAE's collapsed convolutions ──────────

/// A matrix weight: exact f32 in memory, or the container's F16 kept mapped
/// and dequantized a band of rows at a time (the batch is wide, so the band
/// goes through the packed host GEMM instead of a per-token f16 dot).
enum WMat {
    F32 { w: Vec<f32>, rows: usize, cols: usize },
    F16 { model: Arc<CmfModel>, idx: usize, rows: usize, cols: usize },
}

impl WMat {
    fn load(model: &Arc<CmfModel>, name: &str) -> Result<WMat, String> {
        let idx = model.tensor_index(name).ok_or_else(|| format!("missing tensor {name}"))?;
        let e = &model.tensors[idx];
        if e.shape.len() != 2 {
            return Err(format!("{name}: a rank-{} matrix read as 2-D", e.shape.len()));
        }
        let (rows, cols) = (e.shape[0], e.shape[1]);
        if e.dtype == cortiq_core::TensorDtype::F16 && model.entry_bytes(e).len() >= rows * cols * 2 {
            return Ok(WMat::F16 { model: model.clone(), idx, rows, cols });
        }
        let w = cmf_f32(model, name)?;
        if w.len() != rows * cols {
            return Err(format!("{name}: {} values for {rows}×{cols}", w.len()));
        }
        Ok(WMat::F32 { w, rows, cols })
    }

    fn rows(&self) -> usize {
        match self {
            WMat::F32 { rows, .. } | WMat::F16 { rows, .. } => *rows,
        }
    }

    fn cols(&self) -> usize {
        match self {
            WMat::F32 { cols, .. } | WMat::F16 { cols, .. } => *cols,
        }
    }

    /// `out [n][rows] = x [n][cols] · Wᵀ`.
    fn matmul(&self, x: &[f32], n: usize, out: &mut [f32], pool: Option<&Pool>) {
        let (rows, cols) = (self.rows(), self.cols());
        assert!(x.len() >= n * cols && out.len() >= n * rows, "matmul: buffers shorter than the shape");
        match self {
            WMat::F32 { w, .. } => host_gemm::gemm_nt_host(x, w, out, n, cols, rows, pool),
            WMat::F16 { model, idx, .. } => {
                let bytes = model.entry_bytes(&model.tensors[*idx]);
                const CH: usize = 1024;
                let mut wb = vec![0f32; CH.min(rows) * cols];
                let mut r0 = 0;
                while r0 < rows {
                    let rc = CH.min(rows - r0);
                    let buf = &mut wb[..rc * cols];
                    for r in 0..rc {
                        let at = (r0 + r) * cols * 2;
                        f16_row_to_f32(&bytes[at..at + cols * 2], &mut buf[r * cols..(r + 1) * cols]);
                    }
                    host_gemm::gemm_nt_ld_host(x, buf, &mut out[r0..], rows, n, cols, rc, pool);
                    r0 += rc;
                }
            }
        }
    }
}

/// `y [m][p] = W [m][k] · x [k][p] + b`, the planar matmul through the host
/// GEMM (the transposes are tiled so they stay memory-bound and cheap).
fn linear_planes(w: &[f32], b: &[f32], x: &[f32], m: usize, k: usize, p: usize, pool: Option<&Pool>, threads: usize) -> Vec<f32> {
    let mut xt = vec![0f32; p * k];
    let chunk = p.div_ceil(threads.max(1)).max(1);
    // transpose [k][p] → [p][k]
    {
        let dst = xt.as_mut_ptr() as usize;
        par_task_rows(p, threads.min(p), &|lo, hi| {
            for i in lo..hi {
                let row =
                    unsafe { std::slice::from_raw_parts_mut((dst as *mut f32).add(i * k), k) };
                for (j, o) in row.iter_mut().enumerate() {
                    *o = x[j * p + i];
                }
            }
        });
    }
    let _ = chunk;
    let mut yt = vec![0f32; p * m];
    host_gemm::gemm_nt_host(&xt, w, &mut yt, p, k, m, pool);
    // transpose [p][m] → [m][p] with the bias
    let mut y = vec![0f32; m * p];
    {
        let dst = y.as_mut_ptr() as usize;
        par_task_rows(p, threads.min(p), &|lo, hi| {
            for i in lo..hi {
                let row = &yt[i * m..(i + 1) * m];
                for (j, &v) in row.iter().enumerate() {
                    unsafe {
                        *(dst as *mut f32).add(j * p + i) = v + b[j];
                    }
                }
            }
        });
    }
    y
}

/// A collapsed convolution weight `[oc][ic][3][3]` in f32 and its bias.
struct Conv2d {
    w: Vec<f32>,
    b: Vec<f32>,
    oc: usize,
    ic: usize,
}

/// The VAE's 5-D convolution weights read to f32, one tensor.
fn conv_tensor(model: &Arc<CmfModel>, name: &str, threads: usize) -> Result<(Vec<usize>, Vec<f32>, Vec<f32>), String> {
    let wn = format!("{name}.weight");
    let e = model.tensor(&wn).ok_or_else(|| format!("missing tensor {wn}"))?;
    let shape = e.shape.clone();
    let bytes = model.entry_bytes(e);
    let mut full = vec![0f32; shape.iter().product()];
    cortiq_core::quant::dequant_tensor_par(e, bytes, &mut full, threads).map_err(|e| format!("{wn}: {e}"))?;
    let b = cmf_f32(model, &format!("{name}.bias"))?;
    Ok((shape, full, b))
}

/// A 3-D convolution collapsed for one frame: every temporal slice adds into
/// one 2-D kernel (the causal padding replicates the single frame, so the
/// three taps see the same picture). The 1×1×1 convolutions are `Conv1x1`.
fn load_conv(model: &Arc<CmfModel>, name: &str, threads: usize) -> Result<Conv2d, String> {
    let (shape, full, b) = conv_tensor(model, name, threads)?;
    if shape.len() != 5 {
        return Err(format!("{name}: a 5-D convolution expected, got rank {}", shape.len()));
    }
    let (oc, ic, kt, kh, kw) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
    if kh != 3 || kw != 3 || !(kt == 1 || kt == 3) {
        return Err(format!("{name}: {kt}×{kh}×{kw} convolution unsupported"));
    }
    if b.len() != oc {
        return Err(format!("{name}: bias of {} for {oc} channels", b.len()));
    }
    let mut w = vec![0f32; oc * ic * 9];
    for o in 0..oc {
        for i in 0..ic {
            let at = (o * ic + i) * kt * 9;
            let dst = &mut w[(o * ic + i) * 9..(o * ic + i + 1) * 9];
            if kt == 1 {
                dst.copy_from_slice(&full[at..at + 9]);
            } else {
                for k in 0..9 {
                    dst[k] = full[at + k] + full[at + 9 + k] + full[at + 18 + k];
                }
            }
        }
    }
    Ok(Conv2d { w, b, oc, ic })
}

/// A 1×1×1 convolution (`conv_shortcut`) as a plain matrix `[oc][ic]`.
struct Conv1x1 {
    w: Vec<f32>,
    b: Vec<f32>,
    oc: usize,
    ic: usize,
}

fn load_conv1(model: &Arc<CmfModel>, name: &str, threads: usize) -> Result<Conv1x1, String> {
    let (shape, full, b) = conv_tensor(model, name, threads)?;
    if shape.len() != 5 || shape[2] != 1 || shape[3] != 1 || shape[4] != 1 {
        return Err(format!("{name}: a 1×1×1 convolution expected, got {shape:?}"));
    }
    Ok(Conv1x1 { w: full, b, oc: shape[0], ic: shape[1] })
}

impl Conv1x1 {
    fn apply(&self, x: &[f32], h: usize, w: usize, pool: Option<&Pool>, threads: usize) -> Vec<f32> {
        linear_planes(&self.w, &self.b, x, self.oc, self.ic, h * w, pool, threads)
    }
}

impl Conv2d {
    /// `x [ic][h][w]` → `[oc][h][w]`: zero-padded 3×3, banded im2col over the
    /// output rows and the host GEMM over `oc × (ic·9)`.
    fn apply(&self, x: &[f32], h: usize, w: usize, pool: Option<&Pool>, threads: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.ic * h * w);
        let (ph, pw) = (h + 2, w + 2);
        let mut pad = vec![0f32; self.ic * ph * pw];
        for c in 0..self.ic {
            for y in 0..h {
                let dst = (c * ph + y + 1) * pw + 1;
                pad[dst..dst + w].copy_from_slice(&x[(c * h + y) * w..(c * h + y + 1) * w]);
            }
        }
        self.conv3_gemm(&pad, ph, pw, h, w, 1, pool, threads)
    }

    /// The downsamplers: one zero row and column on the far side, then the
    /// 3×3 convolution at stride 2 (`floor((h + 1 − 3) / 2) + 1` rows).
    fn apply_down(&self, x: &[f32], h: usize, w: usize, pool: Option<&Pool>, threads: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.ic * h * w);
        let (ph, pw) = (h + 1, w + 1);
        let mut pad = vec![0f32; self.ic * ph * pw];
        for c in 0..self.ic {
            for y in 0..h {
                let dst = (c * ph + y) * pw;
                pad[dst..dst + w].copy_from_slice(&x[(c * h + y) * w..(c * h + y + 1) * w]);
            }
        }
        let oh = (h + 1 - 3) / 2 + 1;
        let ow = (w + 1 - 3) / 2 + 1;
        self.conv3_gemm(&pad, ph, pw, oh, ow, 2, pool, threads)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv3_gemm(&self, pad: &[f32], ph: usize, pw: usize, oh: usize, ow: usize, stride: usize, pool: Option<&Pool>, threads: usize) -> Vec<f32> {
        let (ic, oc) = (self.ic, self.oc);
        let k = ic * 9;
        let mut out = vec![0f32; oc * oh * ow];
        if oh == 0 || ow == 0 {
            return out;
        }
        let band = (24 * 1024 * 1024 / (ow * k * 4).max(1)).max(1);
        let mut y0 = 0;
        while y0 < oh {
            let rows = band.min(oh - y0);
            let n = rows * ow;
            let mut xm = vec![0f32; n * k];
            par_rows(&mut xm, k, threads, &|r, dst| {
                let (yy, xx) = (y0 + r / ow, r % ow);
                let b0 = (yy * stride * pw) + xx * stride;
                for c in 0..ic {
                    let pbase = c * ph * pw + b0;
                    let o = c * 9;
                    dst[o] = pad[pbase];
                    dst[o + 1] = pad[pbase + 1];
                    dst[o + 2] = pad[pbase + 2];
                    let b1 = pbase + pw;
                    dst[o + 3] = pad[b1];
                    dst[o + 4] = pad[b1 + 1];
                    dst[o + 5] = pad[b1 + 2];
                    let b2 = b1 + pw;
                    dst[o + 6] = pad[b2];
                    dst[o + 7] = pad[b2 + 1];
                    dst[o + 8] = pad[b2 + 2];
                }
            });
            let mut ym = vec![0f32; n * oc];
            host_gemm::gemm_nt_host(&xm, &self.w, &mut ym, n, k, oc, pool);
            let dst = out.as_mut_ptr() as usize;
            let (h_o, w_o, bias) = (oh, ow, &self.b);
            par_task_rows(oc * rows, threads, &|lo, hi| {
                for t in lo..hi {
                    let (o, r) = (t / rows, t % rows);
                    let row = unsafe {
                        std::slice::from_raw_parts_mut(
                            (dst as *mut f32).add((o * h_o + y0 + r) * w_o),
                            w_o,
                        )
                    };
                    let bo = bias[o];
                    for (x, v) in row.iter_mut().enumerate() {
                        *v = ym[(r * w_o + x) * oc + o] + bo;
                    }
                }
            });
            y0 += rows;
        }
        out
    }
}

/// The VAE's group norm weights (32 groups, affine).
struct Gn {
    w: Vec<f32>,
    b: Vec<f32>,
}

fn load_gn(model: &Arc<CmfModel>, name: &str) -> Result<Gn, String> {
    Ok(Gn { w: cmf_f32(model, &format!("{name}.weight"))?, b: cmf_f32(model, &format!("{name}.bias"))? })
}

/// GroupNorm in place over `c` channels of a `h × w` frame, optionally with
/// SiLU after it (`causal_norm_wrapper` on a still frame is the plain norm).
fn gn_apply(x: &mut [f32], c: usize, h: usize, w: usize, g: &Gn, silu_after: bool, threads: usize) {
    debug_assert_eq!(x.len(), c * h * w);
    let per = c / VAE_GROUPS;
    let hw = h * w;
    let span = per * hw;
    let chunk = VAE_GROUPS.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (gi, part) in x.chunks_mut(chunk * span).enumerate() {
            let g = &g;
            s.spawn(move || {
                for (k, slice) in part.chunks_mut(span).enumerate() {
                    let gidx = gi * chunk + k;
                    let mut sum = 0f64;
                    let mut sq = 0f64;
                    for &v in slice.iter() {
                        let v = v as f64;
                        sum += v;
                        sq += v * v;
                    }
                    let n = slice.len() as f64;
                    let mean = sum / n;
                    let var = (sq / n - mean * mean).max(0.0);
                    let inv = 1.0 / (var + GN_EPS).sqrt();
                    for (ci, ch) in slice.chunks_mut(hw).enumerate() {
                        let cc = gidx * per + ci;
                        let (sw, sb) = (g.w[cc] as f64 * inv, g.b[cc] as f64);
                        for v in ch.iter_mut() {
                            let mut y = ((*v as f64 - mean) * sw + sb) as f32;
                            if silu_after {
                                y = y / (1.0 + (-y).exp());
                            }
                            *v = y;
                        }
                    }
                }
            });
        }
    });
}

/// One `ResnetBlock3D`: norm → SiLU → conv1, norm → SiLU → conv2, plus the
/// input (`conv_shortcut` when the channels change), over `output_scale_factor` 1.
struct ResBlock {
    norm1: Gn,
    conv1: Conv2d,
    norm2: Gn,
    conv2: Conv2d,
    shortcut: Option<Conv1x1>,
}

impl ResBlock {
    fn load(model: &Arc<CmfModel>, name: &str, threads: usize) -> Result<ResBlock, String> {
        let shortcut = if model.tensor(&format!("{name}.conv_shortcut.weight")).is_some() {
            Some(load_conv1(model, &format!("{name}.conv_shortcut"), threads)?)
        } else {
            None
        };
        Ok(ResBlock {
            norm1: load_gn(model, &format!("{name}.norm1"))?,
            conv1: load_conv(model, &format!("{name}.conv1"), threads)?,
            norm2: load_gn(model, &format!("{name}.norm2"))?,
            conv2: load_conv(model, &format!("{name}.conv2"), threads)?,
            shortcut,
        })
    }

    fn apply(&self, x: &[f32], h: usize, w: usize, pool: Option<&Pool>, threads: usize) -> Vec<f32> {
        let (ic, oc) = (self.conv1.ic, self.conv1.oc);
        let mut t = x.to_vec();
        gn_apply(&mut t, ic, h, w, &self.norm1, true, threads);
        let mut y = self.conv1.apply(&t, h, w, pool, threads);
        gn_apply(&mut y, oc, h, w, &self.norm2, true, threads);
        let mut y = self.conv2.apply(&y, h, w, pool, threads);
        match &self.shortcut {
            Some(s) => {
                let sc = s.apply(x, h, w, pool, threads);
                for (a, b) in y.iter_mut().zip(&sc) {
                    *a += b;
                }
            }
            None => {
                for (a, b) in y.iter_mut().zip(x) {
                    *a += b;
                }
            }
        }
        y
    }
}

/// The mid block's spatial self-attention: GroupNorm, q/k/v, one 512-wide
/// head at 1/√512, the output projection, plus the input.
struct VaeAttn {
    gn: Gn,
    q: (Vec<f32>, Vec<f32>),
    k: (Vec<f32>, Vec<f32>),
    v: (Vec<f32>, Vec<f32>),
    o: (Vec<f32>, Vec<f32>),
}

impl VaeAttn {
    fn load(model: &Arc<CmfModel>, name: &str) -> Result<VaeAttn, String> {
        let lin = |p: &str| -> Result<(Vec<f32>, Vec<f32>), String> {
            Ok((cmf_f32(model, &format!("{p}.weight"))?, cmf_f32(model, &format!("{p}.bias"))?))
        };
        let a = VaeAttn {
            gn: load_gn(model, &format!("{name}.group_norm"))?,
            q: lin(&format!("{name}.to_q"))?,
            k: lin(&format!("{name}.to_k"))?,
            v: lin(&format!("{name}.to_v"))?,
            o: lin(&format!("{name}.to_out.0"))?,
        };
        if a.q.0.len() != VAE_ATTN * VAE_ATTN || a.gn.w.len() != VAE_ATTN {
            return Err(format!("{name}: an attention of an unsupported width"));
        }
        Ok(a)
    }

    /// `x [512][h][w]` → the same shape, per frame.
    fn apply(&self, x: &[f32], h: usize, w: usize, pool: Option<&Pool>, threads: usize) -> Vec<f32> {
        let p = h * w;
        let c = VAE_ATTN;
        let mut xn = x.to_vec();
        gn_apply(&mut xn, c, h, w, &self.gn, false, threads);
        let q = linear_planes(&self.q.0, &self.q.1, &xn, c, c, p, pool, threads);
        let k = linear_planes(&self.k.0, &self.k.1, &xn, c, c, p, pool, threads);
        let v = linear_planes(&self.v.0, &self.v.1, &xn, c, c, p, pool, threads);
        // pixel-major q and k: [p][c]
        let transpose = |src: &[f32]| -> Vec<f32> {
            let mut t = vec![0f32; p * c];
            for ch in 0..c {
                let plane = &src[ch * p..(ch + 1) * p];
                for (i, &val) in plane.iter().enumerate() {
                    t[i * c + ch] = val;
                }
            }
            t
        };
        let qt = transpose(&q);
        let kt = transpose(&k);
        let scale = 1.0 / (VAE_HEAD_DIM as f32).sqrt();
        let mut att_t = vec![0f32; p * c];
        const QB: usize = 64;
        let mut q0 = 0;
        while q0 < p {
            let nq = QB.min(p - q0);
            let mut scores = vec![0f32; nq * p];
            host_gemm::gemm_nt_host(&qt[q0 * c..(q0 + nq) * c], &kt, &mut scores, nq, c, p, None);
            // softmax per query row, then scores · V (V = v planar transposed)
            for r in 0..nq {
                let row = &mut scores[r * p..(r + 1) * p];
                let mut mx = f32::NEG_INFINITY;
                for v in row.iter_mut() {
                    *v *= scale;
                    mx = mx.max(*v);
                }
                let mut den = 0f64;
                for v in row.iter_mut() {
                    *v = (*v - mx).exp();
                    den += *v as f64;
                }
                let inv = (1.0 / den) as f32;
                for v in row.iter_mut() {
                    *v *= inv;
                }
            }
            let mut out = vec![0f32; nq * c];
            host_gemm::gemm_nt_host(&scores, &v, &mut out, nq, p, c, None);
            att_t[q0 * c..(q0 + nq) * c].copy_from_slice(&out);
            q0 += nq;
        }
        // back to planar [c][p]
        let mut att = vec![0f32; c * p];
        for i in 0..p {
            let row = &att_t[i * c..(i + 1) * c];
            for (ch, &val) in row.iter().enumerate() {
                att[ch * p + i] = val;
            }
        }
        let y = linear_planes(&self.o.0, &self.o.1, &att, c, c, p, pool, threads);
        let mut out = y;
        for (a, b) in out.iter_mut().zip(x) {
            *a += b;
        }
        out
    }
}

/// An upsampler of the decoder: the 1×1×1 `upscale_conv` (only the channel
/// groups of the temporal slice the `remove_head` keeps), the 2× pixel
/// shuffle `(x y) → (h x)(w y)`, then the 3×3×3 convolution collapsed.
struct Upsample {
    w: Vec<f32>,
    b: Vec<f32>,
    conv: Conv2d,
    c: usize,
}

fn load_upsample(model: &Arc<CmfModel>, name: &str, threads: usize) -> Result<Upsample, String> {
    let (shape, full, bias) = conv_tensor(model, &format!("{name}.upscale_conv"), threads)?;
    if shape.len() != 5 || shape[2] != 1 || shape[3] != 1 || shape[4] != 1 {
        return Err(format!("{name}.upscale_conv: a 1×1×1 convolution expected, got {shape:?}"));
    }
    let (oc, ic) = (shape[0], shape[1]);
    if oc % (4 * ic) != 0 {
        return Err(format!("{name}.upscale_conv: {oc} outputs for {ic} channels"));
    }
    let zratio = oc / (4 * ic);
    // flat index (x y z c): keep z = 0
    let mut w = Vec::with_capacity(4 * ic * ic);
    let mut b = Vec::with_capacity(4 * ic);
    for g in 0..4 {
        for ch in 0..ic {
            let row = (g * zratio) * ic + ch;
            w.extend_from_slice(&full[row * ic..(row + 1) * ic]);
            b.push(bias[row]);
        }
    }
    // the shuffle already produced `ic` channels: the following 3×3×3
    // convolution runs at the block's channel count
    let conv = load_conv(model, &format!("{name}.conv"), threads)?;
    if conv.ic != ic || conv.oc != ic {
        return Err(format!("{name}.conv: {ic} channels expected, got {}→{}", conv.ic, conv.oc));
    }
    Ok(Upsample { w, b, conv, c: ic })
}

impl Upsample {
    fn apply(&self, x: &[f32], h: usize, w: usize, pool: Option<&Pool>, threads: usize) -> Vec<f32> {
        let c = self.c;
        let p = h * w;
        let st = linear_planes(&self.w, &self.b, x, 4 * c, c, p, pool, threads);
        let (ow, oh) = (w * 2, h * 2);
        let mut sh = vec![0f32; c * oh * ow];
        for ry in 0..h {
            for rx in 0..w {
                let pix = ry * w + rx;
                for g in 0..4 {
                    let (gx, gy) = (g / 2, g % 2);
                    let oy = ry * 2 + gx;
                    let ox = rx * 2 + gy;
                    for ch in 0..c {
                        sh[(ch * oh + oy) * ow + ox] = st[(g * c + ch) * p + pix];
                    }
                }
            }
        }
        self.conv.apply(&sh, oh, ow, pool, threads)
    }
}

/// The encoder: `conv_in`, four down blocks (two resnets each, a strided
/// downsampler except on the last), the mid block, `conv_norm_out` → SiLU →
/// `conv_out` (32 channels; the first 16 are the posterior's mean).
struct VaeEncoder {
    key: usize,
    conv_in: Conv2d,
    blocks: Vec<(Vec<ResBlock>, Option<Conv2d>)>,
    mid_res: Vec<ResBlock>,
    mid_attn: Option<VaeAttn>,
    norm_out: Gn,
    conv_out: Conv2d,
}

/// The decoder: `conv_in`, the mid block, four up blocks (three resnets
/// each, an upsampler except on the last), `conv_norm_out` → SiLU → `conv_out`.
struct VaeDecoder {
    key: usize,
    conv_in: Conv2d,
    mid_res: Vec<ResBlock>,
    mid_attn: Option<VaeAttn>,
    blocks: Vec<(Vec<ResBlock>, Option<Upsample>)>,
    norm_out: Gn,
    conv_out: Conv2d,
}

fn load_resnets(model: &Arc<CmfModel>, prefix: &str, threads: usize) -> Result<Vec<ResBlock>, String> {
    let mut v = Vec::new();
    for j in 0.. {
        let name = format!("{prefix}.resnets.{j}");
        if model.tensor(&format!("{name}.conv1.weight")).is_none() {
            break;
        }
        v.push(ResBlock::load(model, &name, threads)?);
    }
    if v.is_empty() {
        return Err(format!("{prefix}: no resnets"));
    }
    Ok(v)
}

impl VaeEncoder {
    fn from_cmf(model: &Arc<CmfModel>, threads: usize) -> Result<VaeEncoder, String> {
        let b = "vae.encoder";
        let conv_in = load_conv(model, &format!("{b}.conv_in"), threads)?;
        let mut blocks = Vec::new();
        for i in 0.. {
            let p = format!("{b}.down_blocks.{i}");
            if model.tensor(&format!("{p}.resnets.0.conv1.weight")).is_none() {
                break;
            }
            let res = load_resnets(model, &p, threads)?;
            let dn = format!("{p}.downsamplers.0.conv");
            let down = if model.tensor(&format!("{dn}.weight")).is_some() {
                Some(load_conv(model, &dn, threads)?)
            } else {
                None
            };
            blocks.push((res, down));
        }
        let mid_res = load_resnets(model, &format!("{b}.mid_block"), threads)?;
        let mid_attn = if model.tensor(&format!("{b}.mid_block.attentions.0.to_q.weight")).is_some() {
            Some(VaeAttn::load(model, &format!("{b}.mid_block.attentions.0"))?)
        } else {
            None
        };
        Ok(VaeEncoder {
            key: Arc::as_ptr(model) as usize,
            conv_in,
            blocks,
            mid_res,
            mid_attn,
            norm_out: load_gn(model, &format!("{b}.conv_norm_out"))?,
            conv_out: load_conv(model, &format!("{b}.conv_out"), threads)?,
        })
    }

    /// `x [3][h][w]` in −1..1 → the posterior's mean `[16][h/8][w/8]`.
    fn encode(&self, x: &[f32], h: usize, w: usize, pool: Option<&Pool>, threads: usize) -> Vec<f32> {
        if let Some(out) = self.encode_dev(x, h, w) {
            return out;
        }
        let mut cur = self.conv_in.apply(x, h, w, pool, threads);
        let (mut hh, mut ww) = (h, w);
        for (res, down) in &self.blocks {
            for r in res {
                cur = r.apply(&cur, hh, ww, pool, threads);
            }
            if let Some(d) = down {
                cur = d.apply_down(&cur, hh, ww, pool, threads);
                hh /= 2;
                ww /= 2;
            }
        }
        cur = self.mid_res[0].apply(&cur, hh, ww, pool, threads);
        if let Some(a) = &self.mid_attn {
            cur = a.apply(&cur, hh, ww, pool, threads);
        }
        for r in &self.mid_res[1..] {
            cur = r.apply(&cur, hh, ww, pool, threads);
        }
        let c = cur.len() / (hh * ww);
        gn_apply(&mut cur, c, hh, ww, &self.norm_out, true, threads);
        let mut out = self.conv_out.apply(&cur, hh, ww, pool, threads);
        let half = out.len() / 2;
        out.truncate(half);
        out
    }
}

impl VaeDecoder {
    fn from_cmf(model: &Arc<CmfModel>, threads: usize) -> Result<VaeDecoder, String> {
        let b = "vae.decoder";
        let conv_in = load_conv(model, &format!("{b}.conv_in"), threads)?;
        let mid_res = load_resnets(model, &format!("{b}.mid_block"), threads)?;
        let mid_attn = if model.tensor(&format!("{b}.mid_block.attentions.0.to_q.weight")).is_some() {
            Some(VaeAttn::load(model, &format!("{b}.mid_block.attentions.0"))?)
        } else {
            None
        };
        let mut blocks = Vec::new();
        for i in 0.. {
            let p = format!("{b}.up_blocks.{i}");
            if model.tensor(&format!("{p}.resnets.0.conv1.weight")).is_none() {
                break;
            }
            let res = load_resnets(model, &p, threads)?;
            let up_name = format!("{p}.upsamplers.0");
            let up = if model.tensor(&format!("{up_name}.upscale_conv.weight")).is_some() {
                Some(load_upsample(model, &up_name, threads)?)
            } else {
                None
            };
            blocks.push((res, up));
        }
        Ok(VaeDecoder {
            key: Arc::as_ptr(model) as usize,
            conv_in,
            mid_res,
            mid_attn,
            blocks,
            norm_out: load_gn(model, &format!("{b}.conv_norm_out"))?,
            conv_out: load_conv(model, &format!("{b}.conv_out"), threads)?,
        })
    }

    /// `z [16][h][w]` (the scaled latent) → the frame `[3][8h][8w]`.
    fn decode(&self, z: &[f32], h: usize, w: usize, pool: Option<&Pool>, threads: usize) -> Vec<f32> {
        if let Some(out) = self.decode_dev(z, h, w) {
            return out;
        }
        let mut cur = self.conv_in.apply(z, h, w, pool, threads);
        let (mut hh, mut ww) = (h, w);
        cur = self.mid_res[0].apply(&cur, hh, ww, pool, threads);
        if let Some(a) = &self.mid_attn {
            cur = a.apply(&cur, hh, ww, pool, threads);
        }
        for r in &self.mid_res[1..] {
            cur = r.apply(&cur, hh, ww, pool, threads);
        }
        for (res, up) in &self.blocks {
            for r in res {
                cur = r.apply(&cur, hh, ww, pool, threads);
            }
            if let Some(u) = up {
                cur = u.apply(&cur, hh, ww, pool, threads);
                hh *= 2;
                ww *= 2;
            }
        }
        let c = cur.len() / (hh * ww);
        gn_apply(&mut cur, c, hh, ww, &self.norm_out, true, threads);
        self.conv_out.apply(&cur, hh, ww, pool, threads)
    }
}

// ── the device programs' op list and geometry ───────────────────────────

impl Conv2d {
    fn sv_op<'a>(&'a self) -> SvVaeOp<'a> {
        SvVaeOp::Conv { w: &self.w, b: &self.b, ic: self.ic, oc: self.oc }
    }
}
impl Gn {
    fn sv_op<'a>(&'a self, c: usize, silu: bool) -> SvVaeOp<'a> {
        SvVaeOp::Gn { w: &self.w, b: &self.b, c, silu }
    }
}
impl ResBlock {
    fn sv_ops<'a>(&'a self, ops: &mut Vec<SvVaeOp<'a>>) {
        let (ic, oc) = (self.conv1.ic, self.conv1.oc);
        ops.push(SvVaeOp::Save);
        ops.push(self.norm1.sv_op(ic, true));
        ops.push(self.conv1.sv_op());
        ops.push(self.norm2.sv_op(oc, true));
        ops.push(self.conv2.sv_op());
        ops.push(SvVaeOp::Add {
            via: self.shortcut.as_ref().map(|s| (s.w.as_slice(), s.b.as_slice())),
        });
    }
}
impl VaeAttn {
    fn sv_ops<'a>(&'a self, ops: &mut Vec<SvVaeOp<'a>>) {
        let c = self.gn.w.len();
        ops.push(SvVaeOp::Save);
        ops.push(SvVaeOp::Attn {
            gn_w: &self.gn.w,
            gn_b: &self.gn.b,
            q: (self.q.0.as_slice(), self.q.1.as_slice()),
            k: (self.k.0.as_slice(), self.k.1.as_slice()),
            v: (self.v.0.as_slice(), self.v.1.as_slice()),
            o: (self.o.0.as_slice(), self.o.1.as_slice()),
            c,
        });
        ops.push(SvVaeOp::Add { via: None });
    }
}
impl Upsample {
    fn sv_ops<'a>(&'a self, ops: &mut Vec<SvVaeOp<'a>>) {
        ops.push(SvVaeOp::Upsample { w: &self.w, b: &self.b, c: self.c });
        ops.push(self.conv.sv_op());
    }
}

impl VaeEncoder {
    /// The chain as the card reads it: the host structures walked in the
    /// order the reference applies them.
    fn ops(&self) -> Vec<SvVaeOp<'_>> {
        let mut ops = Vec::new();
        ops.push(self.conv_in.sv_op());
        for (res, down) in &self.blocks {
            for r in res {
                r.sv_ops(&mut ops);
            }
            if let Some(d) = down {
                ops.push(SvVaeOp::Down { w: &d.w, b: &d.b, ic: d.ic, oc: d.oc });
            }
        }
        for (k, r) in self.mid_res.iter().enumerate() {
            r.sv_ops(&mut ops);
            if k == 0 {
                if let Some(a) = &self.mid_attn {
                    a.sv_ops(&mut ops);
                }
            }
        }
        ops.push(self.norm_out.sv_op(self.norm_out.w.len(), true));
        ops.push(self.conv_out.sv_op());
        ops
    }

    /// The encoder on the card; None: the host path runs.
    fn encode_dev(&self, x: &[f32], h: usize, w: usize) -> Option<Vec<f32>> {
        if !crate::gpu::sv_available() || self.conv_out.oc != 32 {
            return None;
        }
        let downs = self.blocks.iter().filter(|(_, d)| d.is_some()).count();
        let (eh, ew) = (h >> downs, w >> downs);
        let ops = self.ops();
        let (mut out, oc, oh, ow) = crate::gpu::sv_vae(&ops, self.key, x, 3, h, w)?;
        if oc != self.conv_out.oc || (oh, ow) != (eh, ew) || out.len() != oc * oh * ow {
            return None;
        }
        // the posterior's mean: the first half of the channel planes
        out.truncate(16 * oh * ow);
        Some(out)
    }
}

impl VaeDecoder {
    /// The chain as the card reads it.
    fn ops(&self) -> Vec<SvVaeOp<'_>> {
        let mut ops = Vec::new();
        ops.push(self.conv_in.sv_op());
        for (k, r) in self.mid_res.iter().enumerate() {
            r.sv_ops(&mut ops);
            if k == 0 {
                if let Some(a) = &self.mid_attn {
                    a.sv_ops(&mut ops);
                }
            }
        }
        for (res, up) in &self.blocks {
            for r in res {
                r.sv_ops(&mut ops);
            }
            if let Some(u) = up {
                u.sv_ops(&mut ops);
            }
        }
        ops.push(self.norm_out.sv_op(self.norm_out.w.len(), true));
        ops.push(self.conv_out.sv_op());
        ops
    }

    /// The decoder on the card; None: the host path runs.
    fn decode_dev(&self, z: &[f32], h: usize, w: usize) -> Option<Vec<f32>> {
        if !crate::gpu::sv_available() || self.conv_out.oc != 3 {
            return None;
        }
        let ups = self.blocks.iter().filter(|(_, u)| u.is_some()).count();
        let (eh, ew) = (h << ups, w << ups);
        let ops = self.ops();
        let (out, oc, oh, ow) = crate::gpu::sv_vae(&ops, self.key, z, 16, h, w)?;
        if oc != 3 || (oh, ow) != (eh, ew) || out.len() != oc * oh * ow {
            return None;
        }
        Some(out)
    }
}

/// A transformer weight matrix as the card's f16 plane: only the container's
/// own f16 entries; a host-converted matrix keeps the stack on the host.
fn sv_mat(m: &WMat) -> Option<SvMat<'_>> {
    match m {
        WMat::F16 { model, idx, rows, cols } => {
            let bytes = model.entry_bytes(&model.tensors[*idx]);
            Some(SvMat { bytes, rows: *rows, cols: *cols, key: (*idx as u64) | (1u64 << 63) })
        }
        WMat::F32 { .. } => None,
    }
}

fn sv_mod(m: &Mod) -> SvMod<'_> {
    SvMod { scale: &m.scale, shift: &m.shift, gate: &m.gate }
}

fn sv_stream<'a>(s: &'a StreamW, mods: [SvMod<'a>; 2]) -> Option<SvStream<'a>> {
    let mlp_gate = match &s.mlp_gate {
        Some(g) => Some(sv_mat(g)?),
        None => None,
    };
    Some(SvStream {
        qkv: sv_mat(&s.qkv)?,
        qkv_b: s.qkv_b.as_deref(),
        out: sv_mat(&s.out)?,
        out_b: &s.out_b,
        nq: &s.nq,
        nk: &s.nk,
        mlp_in: sv_mat(&s.mlp_in)?,
        mlp_in_b: s.mlp_in_b.as_deref(),
        mlp_gate,
        mlp_out: sv_mat(&s.mlp_out)?,
        mlp_out_b: s.mlp_out_b.as_deref(),
        mods,
    })
}

/// The window plan of one layer kind as the card reads it: the window-major
/// attention rows, the rotation tables in the original token order, and the
/// per-token row of the attention output.
struct SvPlanOwned {
    gv_dst: Vec<u32>,
    gv_src: Vec<u32>,
    gt_dst: Vec<u32>,
    gt_src: Vec<u32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    tcos: Option<Vec<f32>>,
    tsin: Option<Vec<f32>>,
    av_src: Vec<u32>,
    cu: Vec<u32>,
    vid_len: Vec<u32>,
    cat_rows: usize,
}

fn sv_plan_owned(p: &Plan, n_t: usize) -> SvPlanOwned {
    let pairs = p.vid_rope.pairs;
    let n_v = p.tgt.len();
    let n_win = p.vid_len.len();
    let mut gv_dst = Vec::with_capacity(n_v);
    let mut gv_src = Vec::with_capacity(n_v);
    let mut av_src = vec![0u32; n_v];
    let mut cos = vec![0f32; n_v * pairs];
    let mut sin = vec![0f32; n_v * pairs];
    let mut vo = 0usize;
    for (wi, &vl) in p.vid_len.iter().enumerate() {
        let r0 = p.cu[wi];
        for r in 0..vl {
            let pos = vo + r;
            let token = p.tgt[pos];
            let dst = r0 + r;
            gv_dst.push(dst as u32);
            gv_src.push(token as u32);
            av_src[token] = dst as u32;
            cos[token * pairs..(token + 1) * pairs].copy_from_slice(&p.vid_rope.cos[pos * pairs..(pos + 1) * pairs]);
            sin[token * pairs..(token + 1) * pairs].copy_from_slice(&p.vid_rope.sin[pos * pairs..(pos + 1) * pairs]);
        }
        vo += vl;
    }
    let mut gt_dst = Vec::with_capacity(n_win * n_t);
    let mut gt_src = Vec::with_capacity(n_win * n_t);
    for (wi, &vl) in p.vid_len.iter().enumerate() {
        for r in 0..n_t {
            gt_dst.push((p.cu[wi] + vl + r) as u32);
            gt_src.push(r as u32);
        }
    }
    let cu: Vec<u32> = p.cu.iter().map(|&v| v as u32).collect();
    let vid_len: Vec<u32> = p.vid_len.iter().map(|&v| v as u32).collect();
    let cat_rows = *p.cu.last().unwrap_or(&0);
    let (tcos, tsin) = match &p.txt_rope {
        Some(t) => (Some(t.cos.clone()), Some(t.sin.clone())),
        None => (None, None),
    };
    SvPlanOwned { gv_dst, gv_src, gt_dst, gt_src, cos, sin, tcos, tsin, av_src, cu, vid_len, cat_rows }
}

// ── the transformer (NaDiT) ─────────────────────────────────────────────

fn dump_f32(dir: Option<&Path>, name: &str, data: &[f32]) {
    if let Some(d) = dir {
        let _ = std::fs::create_dir_all(d);
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let _ = std::fs::write(d.join(name), bytes);
    }
}

/// The geometry of a packed NaDiT (both releases; `dit.config_json`).
#[derive(Clone, Debug)]
struct DitCfg {
    dim: usize,
    heads: usize,
    emb_dim: usize,
    layers: usize,
    /// Blocks `mm_layers..` share one set of weights (`all`).
    mm_layers: usize,
    txt_in: usize,
    vid_in: usize,
    out_ch: usize,
    patch: [usize; 3],
    swiglu: bool,
    /// `mmrope3d` (3B): integer positions, q and k of text rotated too.
    rope_mm: bool,
    /// The 3B: a final RMS norm and modulation before `vid_out`.
    vid_out_norm: bool,
}

impl DitCfg {
    fn from_cmf(m: &Arc<CmfModel>) -> Result<DitCfg, String> {
        let c = cfg_json(m, "dit.config_json")?;
        let u = |k: &str| -> Result<usize, String> {
            c[k].as_u64().map(|v| v as usize).ok_or_else(|| format!("dit.config_json: no {k}"))
        };
        let patch = c["patch_size"]
            .as_array()
            .ok_or("dit.config_json: no patch_size")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect::<Vec<_>>();
        if patch.len() != 3 {
            return Err("dit.config_json: patch_size is not a triple".into());
        }
        // the config tells the geometry where the packer wrote it; older
        // containers get the same facts read off the tensor names
        let has = |n: &str| m.tensor(n).is_some();
        let layers = u("num_layers")?;
        let swiglu = match c["mlp_type"].as_str() {
            Some(v) => v == "swiglu",
            None => has("dit.blocks.0.mlp.vid.proj_in_gate.weight"),
        };
        let mm_layers = match c["mm_layers"].as_u64() {
            Some(v) => v as usize,
            None => (0..layers)
                .find(|i| has(&format!("dit.blocks.{i}.attn.proj_qkv.all.weight")))
                .unwrap_or(layers),
        };
        let rope_mm = match c["rope_type"].as_str() {
            Some(r) => r == "mmrope3d",
            None => swiglu,
        };
        let vid_out_norm = c["vid_out_ada"]
            .as_bool()
            .unwrap_or_else(|| has("dit.vid_out_norm.weight"));
        let cfg = DitCfg {
            dim: u("vid_dim")?,
            heads: u("heads")?,
            emb_dim: u("emb_dim")?,
            layers,
            mm_layers,
            txt_in: u("txt_in_dim")?,
            vid_in: u("vid_in_channels")?,
            out_ch: u("vid_out_channels")?,
            patch: [patch[0], patch[1], patch[2]],
            swiglu,
            rope_mm,
            vid_out_norm,
        };
        if cfg.patch != [1, 2, 2]
            || cfg.heads * HEAD_DIM != cfg.dim
            || cfg.emb_dim != 6 * cfg.dim
            || cfg.mm_layers > cfg.layers
            || cfg.vid_in != 33
        {
            return Err(format!(
                "unsupported NaDiT geometry: dim {} heads {} patch {:?} in {} emb {}",
                cfg.dim, cfg.heads, cfg.patch, cfg.vid_in, cfg.emb_dim
            ));
        }
        Ok(cfg)
    }
}

/// One stream's (video, text or shared `all`) weights of a block.
struct StreamW {
    /// AdaSingle parameters for `[attn, mlp]`, `[dim]` each.
    shift: [Vec<f32>; 2],
    scale: [Vec<f32>; 2],
    gate: [Vec<f32>; 2],
    qkv: WMat,
    qkv_b: Option<Vec<f32>>,
    out: WMat,
    out_b: Vec<f32>,
    nq: Vec<f32>,
    nk: Vec<f32>,
    mlp_in: WMat,
    mlp_in_b: Option<Vec<f32>>,
    mlp_gate: Option<WMat>,
    mlp_out: WMat,
    mlp_out_b: Option<Vec<f32>>,
}

fn load_stream(m: &Arc<CmfModel>, b: usize, branch: &str, swiglu: bool) -> Result<StreamW, String> {
    let p = format!("dit.blocks.{b}");
    let ada = format!("{p}.ada.{branch}");
    let a = format!("{p}.attn");
    let ml = format!("{p}.mlp");
    let f = |n: &str| cmf_f32(m, n);
    let opt = |n: &str| -> Result<Option<Vec<f32>>, String> {
        if m.tensor(n).is_some() {
            f(n).map(Some)
        } else {
            Ok(None)
        }
    };
    let qkv = WMat::load(m, &format!("{a}.proj_qkv.{branch}.weight"))?;
    let qkv_b = opt(&format!("{a}.proj_qkv.{branch}.bias"))?;
    let out = WMat::load(m, &format!("{a}.proj_out.{branch}.weight"))?;
    let out_b = opt(&format!("{a}.proj_out.{branch}.bias"))?
        .ok_or_else(|| format!("missing {a}.proj_out.{branch}.bias"))?;
    let mb = format!("{ml}.{branch}");
    let mlp_in = WMat::load(m, &format!("{mb}.proj_in.weight"))?;
    let mlp_in_b = opt(&format!("{mb}.proj_in.bias"))?;
    let mlp_gate = if swiglu {
        Some(WMat::load(m, &format!("{mb}.proj_in_gate.weight"))?)
    } else {
        None
    };
    let mlp_out = WMat::load(m, &format!("{mb}.proj_out.weight"))?;
    let mlp_out_b = opt(&format!("{mb}.proj_out.bias"))?;
    let s = StreamW {
        shift: [f(&format!("{ada}.attn_shift"))?, f(&format!("{ada}.mlp_shift"))?],
        scale: [f(&format!("{ada}.attn_scale"))?, f(&format!("{ada}.mlp_scale"))?],
        gate: [f(&format!("{ada}.attn_gate"))?, f(&format!("{ada}.mlp_gate"))?],
        qkv,
        qkv_b,
        out,
        out_b,
        nq: f(&format!("{a}.norm_q.{branch}.weight"))?,
        nk: f(&format!("{a}.norm_k.{branch}.weight"))?,
        mlp_in,
        mlp_in_b,
        mlp_gate,
        mlp_out,
        mlp_out_b,
    };
    Ok(s)
}

/// A block's streams: `txt` is `None` where the block shares its `all`
/// weights (the 3B's blocks from `mm_layers` on).
struct Block {
    vid: Arc<StreamW>,
    txt: Option<Arc<StreamW>>,
    /// The 3B's last block: `vid_only` drops the text stream from the ADAs
    /// and the MLP (its residual then adds the unmodified state twice).
    txt_skip_mlp: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct WinKey {
    shifted: bool,
    win: [usize; 3],
}

/// floor-free Python `round` (ties to even).
fn py_round(x: f64) -> usize {
    x.round_ties_even().max(0.0) as usize
}

/// The windows of `window.py` on a `(t, h, w)` token grid, in its order
/// (width outer, height, time inner): half-open ranges per axis.
fn make_windows(dims: [usize; 3], win: [usize; 3], shifted: bool) -> Vec<[(usize, usize); 3]> {
    let (t, h, w) = (dims[0], dims[1], dims[2]);
    let (rn_t, rn_h, rn_w) = (win[0].max(1), win[1].max(1), win[2].max(1));
    let scale = ((45.0 * 80.0) / (h * w) as f64).sqrt();
    let rh = py_round(h as f64 * scale);
    let rw = py_round(w as f64 * scale);
    let wh = ((rh as f64) / rn_h as f64).ceil().max(1.0) as usize;
    let ww = ((rw as f64) / rn_w as f64).ceil().max(1.0) as usize;
    let wt = ((t.min(30) as f64) / rn_t as f64).ceil().max(1.0) as usize;
    let mut out = Vec::new();
    if !shifted {
        let nt = t.div_ceil(wt);
        let nh = h.div_ceil(wh);
        let nw = w.div_ceil(ww);
        for iw in 0..nw {
            let (w0, w1) = (iw * ww, ((iw + 1) * ww).min(w));
            if w1 <= w0 {
                continue;
            }
            for ih in 0..nh {
                let (h0, h1) = (ih * wh, ((ih + 1) * wh).min(h));
                if h1 <= h0 {
                    continue;
                }
                for it in 0..nt {
                    let (t0, t1) = (it * wt, ((it + 1) * wt).min(t));
                    if t1 <= t0 {
                        continue;
                    }
                    out.push([(t0, t1), (h0, h1), (w0, w1)]);
                }
            }
        }
    } else {
        let st = if wt < t { 0.5 } else { 0.0 };
        let sh = if wh < h { 0.5 } else { 0.0 };
        let sw = if ww < w { 0.5 } else { 0.0 };
        let cnt = |dim: usize, s: f64, ws: usize| -> usize {
            if s == 0.0 {
                1
            } else {
                ((dim as f64 - s) / ws as f64).ceil() as usize + 1
            }
        };
        let nt = cnt(t, st, wt);
        let nh = cnt(h, sh, wh);
        let nw = cnt(w, sw, ww);
        let span = |i: usize, s: f64, ws: usize, dim: usize| -> (usize, usize) {
            let a = ((i as f64 - s) * ws as f64) as i64;
            let b = ((i as f64 - s + 1.0) * ws as f64) as i64;
            (a.max(0) as usize, (b.max(0) as usize).min(dim))
        };
        for iw in 0..nw {
            let (w0, w1) = span(iw, sw, ww, w);
            if w1 <= w0 {
                continue;
            }
            for ih in 0..nh {
                let (h0, h1) = span(ih, sh, wh, h);
                if h1 <= h0 {
                    continue;
                }
                for it in 0..nt {
                    let (t0, t1) = span(it, st, wt, t);
                    if t1 <= t0 {
                        continue;
                    }
                    out.push([(t0, t1), (h0, h1), (w0, w1)]);
                }
            }
        }
    }
    out
}

/// A precomputed rotation table: `cos`/`sin` per (row, pair).
struct RopeTab {
    pairs: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTab {
    fn from_angles(pairs: usize, rows: usize, mut f: impl FnMut(usize, usize) -> f32) -> RopeTab {
        let mut cos = vec![0f32; rows * pairs];
        let mut sin = vec![0f32; rows * pairs];
        for r in 0..rows {
            for j in 0..pairs {
                let a = f(r, j);
                cos[r * pairs + j] = a.cos();
                sin[r * pairs + j] = a.sin();
            }
        }
        RopeTab { pairs, cos, sin }
    }
}

/// The window plan of one layer kind: the partition indices, the attention's
/// concatenation of `[vid ; txt]` per window, and the RoPE tables.
struct Plan {
    /// Window-order rows: row `i` is token `tgt[i]`.
    tgt: Vec<usize>,
    /// Inverse of `tgt` (the window-reverse gather).
    src: Vec<usize>,
    /// Per window: token count and `[t, h, w]`.
    vid_len: Vec<usize>,
    /// The attention's row order: per window the video window then the text.
    tgt_all: Vec<usize>,
    /// `cu_seqlens` of the windows.
    cu: Vec<usize>,
    vid_rope: RopeTab,
    txt_rope: Option<RopeTab>,
}

/// `linspace(-1, 1, steps=n)[i]`.
fn pixel_pos(n: usize, i: usize) -> f32 {
    if n <= 1 {
        -1.0
    } else {
        -1.0 + i as f32 * (2.0 / (n as f32 - 1.0))
    }
}

#[allow(clippy::too_many_arguments)]
fn build_plan(dims: [usize; 3], key: WinKey, freqs: &[f32], rope_mm: bool, n_t: usize) -> Plan {
    let slices = make_windows(dims, key.win, key.shifted);
    let mut tgt = Vec::new();
    let mut vid_len = Vec::new();
    let [tn, hn, wn] = dims;
    for sl in &slices {
        let [(t0, t1), (h0, h1), (w0, w1)] = *sl;
        vid_len.push((t1 - t0) * (h1 - h0) * (w1 - w0));
        for tt in t0..t1 {
            for hh in h0..h1 {
                for ww in w0..w1 {
                    tgt.push((tt * hn + hh) * wn + ww);
                }
            }
        }
    }
    let n_v: usize = vid_len.iter().sum();
    let total: usize = tn * hn * wn;
    assert_eq!(n_v, total, "windows do not partition the token grid");
    let mut src = vec![0usize; n_v];
    for (pos, &r) in tgt.iter().enumerate() {
        src[r] = pos;
    }
    let n_win = slices.len();
    let mut tgt_all = Vec::with_capacity(n_v + n_win * n_t);
    let mut vo = 0;
    for i in 0..n_win {
        for r in 0..vid_len[i] {
            tgt_all.push(vo + r);
        }
        for r in 0..n_t {
            tgt_all.push(n_v + r);
        }
        vo += vid_len[i];
    }
    let mut cu = vec![0usize];
    for i in 0..n_win {
        cu.push(cu[cu.len() - 1] + vid_len[i] + n_t);
    }
    // the video rotation table, rows in window order: the 7B spaces pixel
    // positions over each window's own shape, the 3B takes integer positions
    // inside the window with time offset by the text length (its shared axial
    // table is sliced `[l : l + f, :h, :w]`).
    let pairs = 3 * freqs.len();
    let mut row_pos: Vec<[f32; 3]> = Vec::with_capacity(n_v);
    for sl in slices.iter() {
        let [(t0, t1), (h0, h1), (w0, w1)] = *sl;
        let (dt, dh, dw) = (t1 - t0, h1 - h0, w1 - w0);
        for tt in 0..dt {
            for hh in 0..dh {
                for ww in 0..dw {
                    if rope_mm {
                        row_pos.push([(n_t + tt) as f32, hh as f32, ww as f32]);
                    } else {
                        row_pos.push([pixel_pos(dt, tt), pixel_pos(dh, hh), pixel_pos(dw, ww)]);
                    }
                }
            }
        }
    }
    let nf = freqs.len();
    let vid_rope = RopeTab::from_angles(pairs, n_v, |r, j| {
        let axis = j / nf;
        row_pos[r][axis] * freqs[j % nf]
    });
    let txt_rope = if rope_mm {
        // the text's 1-D language frequencies repeated over the three axial
        // blocks, so every pair `j` sees `pos · freqs[j % nf]` with the
        // integer token position
        Some(RopeTab::from_angles(pairs, n_t, |r, j| r as f32 * freqs[j % nf]))
    } else {
        None
    };
    Plan { tgt, src, vid_len, tgt_all, cu, vid_rope, txt_rope }
}

/// The transformer: the time embedding, the patch layers, the canned text
/// conditioning and the blocks.
struct Dit {
    key: usize,
    cfg: DitCfg,
    pool: Option<Arc<Pool>>,
    emb_in: WMat,
    emb_in_b: Vec<f32>,
    emb_hid: WMat,
    emb_hid_b: Vec<f32>,
    emb_out: WMat,
    emb_out_b: Vec<f32>,
    txt_in: WMat,
    txt_in_b: Vec<f32>,
    vid_in: WMat,
    vid_in_b: Vec<f32>,
    vid_out: WMat,
    vid_out_b: Vec<f32>,
    pos: Vec<f32>,
    vid_out_norm: Option<Vec<f32>>,
    out_ada: Option<(Vec<f32>, Vec<f32>)>,
    freqs: Vec<f32>,
    block_win: Vec<WinKey>,
    blocks: Vec<Block>,
}

impl Dit {
    fn from_cmf(model: &Arc<CmfModel>, pool: Option<Arc<Pool>>) -> Result<Dit, String> {
        let cfg = DitCfg::from_cmf(model)?;
        let raw = cfg_json(model, "dit.config_json")?;
        let f = |n: &str| cmf_f32(model, n);
        let emb_in = WMat::load(model, "dit.emb_in.proj_in.weight")?;
        let emb_hid = WMat::load(model, "dit.emb_in.proj_hid.weight")?;
        let emb_out = WMat::load(model, "dit.emb_in.proj_out.weight")?;
        let txt_in = WMat::load(model, "dit.txt_in.weight")?;
        let vid_in = WMat::load(model, "dit.vid_in.proj.weight")?;
        let vid_out = WMat::load(model, "dit.vid_out.proj.weight")?;
        if vid_in.cols() != cfg.patch.iter().product::<usize>() * cfg.vid_in || vid_out.rows() != cfg.out_ch * cfg.patch.iter().product::<usize>() {
            return Err("vid_in/vid_out do not match the patch size".into());
        }
        let pos = f("dit.positive_conditioning")?;
        if pos.len() != TXT_LEN * cfg.txt_in {
            return Err(format!("positive_conditioning: {} values for {TXT_LEN}×{}", pos.len(), cfg.txt_in));
        }
        let vid_out_norm = if cfg.vid_out_norm {
            Some(f("dit.vid_out_norm.weight")?)
        } else {
            None
        };
        let out_ada = if cfg.vid_out_norm {
            Some((f("dit.vid_out_ada.out_shift")?, f("dit.vid_out_ada.out_scale")?))
        } else {
            None
        };
        let freqs = f("dit.blocks.0.attn.rope.rope.freqs")?;
        let wm = raw["window_method"]
            .as_array()
            .ok_or("dit.config_json: no window_method")?;
        let wl = raw["window"]
            .as_array()
            .ok_or("dit.config_json: no window")?;
        if wm.len() != cfg.layers || wl.len() != cfg.layers {
            return Err("dit.config_json: window tables of the wrong length".into());
        }
        let mut block_win = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let name = wm[i].as_str().unwrap_or("");
            let shifted = match name {
                "720pwin_by_size_bysize" => false,
                "720pswin_by_size_bysize" => true,
                o => return Err(format!("window_method {o}: unsupported")),
            };
            let w = wl[i]
                .as_array()
                .map(|a| -> Vec<usize> { a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect() })
                .unwrap_or_default();
            if w.len() != 3 {
                return Err(format!("window of block {i} is not a triple"));
            }
            block_win.push(WinKey { shifted, win: [w[0], w[1], w[2]] });
        }
        let mut blocks = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let (vid, txt, txt_skip_mlp) = if i < cfg.mm_layers {
                (
                    Arc::new(load_stream(model, i, "vid", cfg.swiglu)?),
                    Some(Arc::new(load_stream(model, i, "txt", cfg.swiglu)?)),
                    false,
                )
            } else {
                let s = Arc::new(load_stream(model, i, "all", cfg.swiglu)?);
                (s, None, i + 1 == cfg.layers)
            };
            blocks.push(Block { vid, txt, txt_skip_mlp });
        }
        Ok(Dit {
            key: Arc::as_ptr(model) as usize,
            cfg,
            pool,
            emb_in,
            emb_in_b: f("dit.emb_in.proj_in.bias")?,
            emb_hid,
            emb_hid_b: f("dit.emb_in.proj_hid.bias")?,
            emb_out,
            emb_out_b: f("dit.emb_in.proj_out.bias")?,
            txt_in,
            txt_in_b: f("dit.txt_in.bias")?,
            vid_in,
            vid_in_b: f("dit.vid_in.proj.bias")?,
            vid_out,
            vid_out_b: f("dit.vid_out.proj.bias")?,
            pos,
            vid_out_norm,
            out_ada,
            freqs,
            block_win,
            blocks,
        })
    }

    /// The time conditioning `emb` (`[emb_dim]`) at the one-step timestep.
    fn time_embed(&self) -> Vec<f32> {
        let mut x = timestep_embedding(TIMESTEP);
        x = lin_bias(&x, 1, &self.emb_in, Some(&self.emb_in_b), None);
        for v in x.iter_mut() {
            *v = silu(*v);
        }
        x = lin_bias(&x, 1, &self.emb_hid, Some(&self.emb_hid_b), None);
        for v in x.iter_mut() {
            *v = silu(*v);
        }
        lin_bias(&x, 1, &self.emb_out, Some(&self.emb_out_b), None)
    }

    /// The block stack on the card, in place on x and t. None: the host
    /// path runs. The weight matrices must be the container's own f16
    /// entries; a host-converted matrix keeps the stack on the host.
    #[allow(clippy::too_many_arguments)]
    fn forward_dev(
        &self,
        x: &mut [f32],
        t: &mut [f32],
        emb: &[f32],
        plans: &[Plan],
        block_plan: &[usize],
        n_v: usize,
        n_t: usize,
    ) -> Option<()> {
        let dim = self.cfg.dim;
        let mut mods_all: Vec<([Mod; 2], [Mod; 2])> = Vec::with_capacity(self.blocks.len());
        for b in self.blocks.iter() {
            let vm = mods_of(emb, dim, &b.vid);
            let ts: &StreamW = b.txt.as_deref().unwrap_or(&b.vid);
            let tm = mods_of(emb, dim, ts);
            mods_all.push((vm, tm));
        }
        let mut blocks: Vec<SvBlock> = Vec::with_capacity(self.blocks.len());
        for (bi, b) in self.blocks.iter().enumerate() {
            let (vm, tm) = &mods_all[bi];
            let vmods = [sv_mod(&vm[0]), sv_mod(&vm[1])];
            let tmods = [sv_mod(&tm[0]), sv_mod(&tm[1])];
            let vid = sv_stream(&b.vid, vmods)?;
            let txt = match b.txt.as_deref() {
                Some(tw) => Some(sv_stream(tw, tmods)?),
                None => None,
            };
            blocks.push(SvBlock { vid, txt, txt_skip_mlp: b.txt_skip_mlp });
        }
        let owned: Vec<SvPlanOwned> = plans.iter().map(|p| sv_plan_owned(p, n_t)).collect();
        let svplans: Vec<SvPlan> = owned
            .iter()
            .map(|o| SvPlan {
                gv_dst: &o.gv_dst,
                gv_src: &o.gv_src,
                gt_dst: &o.gt_dst,
                gt_src: &o.gt_src,
                cos: &o.cos,
                sin: &o.sin,
                tcos: o.tcos.as_deref(),
                tsin: o.tsin.as_deref(),
                av_src: &o.av_src,
                cu: &o.cu,
                vid_len: &o.vid_len,
                cat_rows: o.cat_rows,
            })
            .collect();
        let mut job = SvDitJob {
            model: self.key,
            dim,
            heads: self.cfg.heads,
            pairs: plans[0].vid_rope.pairs,
            n_v,
            n_t,
            swiglu: self.cfg.swiglu,
            x,
            t,
            blocks: &blocks,
            block_plan,
            plans: &svplans,
        };
        if crate::gpu::sv_dit(&mut job) {
            Some(())
        } else {
            None
        }
    }

    /// The velocity of `vid` `[t·h·w][33]` (noise ∥ latent ∥ ones) —
    /// `[t·h·w][16]`, the same pixel order.
    fn forward(&self, vid: &[f32], dims: [usize; 3], dump: Option<&Path>) -> Result<Vec<f32>, String> {
        let pool = self.pool.as_deref();
        let cfg = &self.cfg;
        let dim = cfg.dim;
        let n_t = TXT_LEN;
        let [pt, ph, pw] = cfg.patch;
        let [ti, hi, wi] = dims;
        if ti % pt != 0 || hi % ph != 0 || wi % pw != 0 {
            return Err(format!("latent {dims:?} is not divisible by the patch {pt}×{ph}×{pw}"));
        }
        let patched = [ti / pt, hi / ph, wi / pw];
        let n_v: usize = patched.iter().product();
        let feat_in = pt * ph * pw * cfg.vid_in;
        let mut pat = vec![0f32; n_v * feat_in];
        {
            let c = cfg.vid_in;
            let mut tok = 0;
            for tt in 0..patched[0] {
                for hh in 0..patched[1] {
                    for ww in 0..patched[2] {
                        let dst = &mut pat[tok * feat_in..(tok + 1) * feat_in];
                        let mut f = 0;
                        for dt in 0..pt {
                            for dh in 0..ph {
                                for dw in 0..pw {
                                    let px = ((tt * pt + dt) * hi + (hh * ph + dh)) * wi + (ww * pw + dw);
                                    dst[f * c..(f + 1) * c].copy_from_slice(&vid[px * c..(px + 1) * c]);
                                    f += 1;
                                }
                            }
                        }
                        tok += 1;
                    }
                }
            }
        }
        let mut x = lin_bias(&pat, n_v, &self.vid_in, Some(&self.vid_in_b), pool);
        dump_f32(dump, "h_vid_in.f32", &x);
        let mut t = lin_bias(&self.pos, n_t, &self.txt_in, Some(&self.txt_in_b), pool);
        dump_f32(dump, "h_txt_in.f32", &t);
        let emb = self.time_embed();
        dump_f32(dump, "h_emb.f32", &emb);
        // the plans of the layer kinds this shape needs
        let mut keys: Vec<WinKey> = Vec::new();
        for k in &self.block_win {
            if !keys.contains(k) {
                keys.push(*k);
            }
        }
        let plans: Vec<Plan> = par_or_serial(keys.len(), |i| {
            let k = keys[i];
            (i, build_plan(patched, k, &self.freqs, cfg.rope_mm, n_t))
        })
        .into_iter()
        .map(|(_, p)| p)
        .collect();
        let block_plan: Vec<usize> = self
            .block_win
            .iter()
            .map(|key| keys.iter().position(|k| k == key).unwrap())
            .collect();
        let mut on_card = false;
        if crate::gpu::sv_available() {
            on_card = self.forward_dev(&mut x, &mut t, &emb, &plans, &block_plan, n_v, n_t).is_some();
        }
        if !on_card {
            for (bi, blk) in self.blocks.iter().enumerate() {
                let plan = &plans[block_plan[bi]];
                block_forward(self, bi, blk, plan, &mut x, &mut t, &emb, dump);
            }
        }
        if let (Some(w), Some((sh, sc))) = (&self.vid_out_norm, &self.out_ada) {
            rms_rows(&mut x, dim, Some(w), NORM_EPS, pool);
            let mut scale = vec![0f32; dim];
            let mut shift = vec![0f32; dim];
            for d in 0..dim {
                scale[d] = emb[d * 6 + 1] + sc[d];
                shift[d] = emb[d * 6] + sh[d];
            }
            ada_in(&mut x, dim, &scale, &shift, pool);
        }
        let y = lin_bias(&x, n_v, &self.vid_out, Some(&self.vid_out_b), pool);
        // unpatch: [n_v][64] → [t·h·w][16]
        let out_ch = cfg.out_ch;
        let cells = pt * ph * pw;
        let n_px: usize = dims.iter().product();
        let mut out = vec![0f32; n_px * out_ch];
        {
            let mut tok = 0;
            for tt in 0..patched[0] {
                for hh in 0..patched[1] {
                    for ww in 0..patched[2] {
                        let src = &y[tok * cells * out_ch..(tok + 1) * cells * out_ch];
                        let mut f = 0;
                        for dt in 0..pt {
                            for dh in 0..ph {
                                for dw in 0..pw {
                                    let px = ((tt * pt + dt) * hi + (hh * ph + dh)) * wi + (ww * pw + dw);
                                    out[px * out_ch..(px + 1) * out_ch].copy_from_slice(&src[f * out_ch..(f + 1) * out_ch]);
                                    f += 1;
                                }
                            }
                        }
                        tok += 1;
                    }
                }
            }
        }
        dump_f32(dump, "h_vid_out.f32", &out);
        Ok(out)
    }
}

/// `f(i) -> T` over a handful of independent jobs on scoped threads (the
/// plans' RoPE tables are independent of the pool).
fn par_or_serial<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if n <= 1 {
        return (0..n).map(f).collect();
    }
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).min(n);
    let slots: Vec<std::sync::Mutex<Option<T>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for t in 0..threads {
            let f = &f;
            let slots = &slots;
            s.spawn(move || {
                let mut i = t;
                while i < n {
                    *slots[i].lock().unwrap() = Some(f(i));
                    i += threads;
                }
            });
        }
    });
    slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

/// `get_timestep_embedding(t, 256, flip_sin_to_cos=False, downscale_freq_shift=0)`.
fn timestep_embedding(t: f32) -> Vec<f32> {
    let half = 128usize;
    let ln = -(10000f64).ln() as f32;
    let mut v = vec![0f32; 2 * half];
    for j in 0..half {
        let e = (ln * j as f32 / half as f32).exp();
        let a = t * e;
        v[j] = a.sin();
        v[half + j] = a.cos();
    }
    v
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `nn.GELU("tanh")`.
#[inline]
fn gelu_tanh(x: f32) -> f32 {
    let c = 0.7978845608028654f32; // sqrt(2 / π)
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

/// `y [n][rows] = x [n][cols] · Wᵀ (+ b)`.
fn lin_bias(x: &[f32], n: usize, m: &WMat, b: Option<&[f32]>, pool: Option<&Pool>) -> Vec<f32> {
    let rows = m.rows();
    let mut y = vec![0f32; n * rows];
    m.matmul(x, n, &mut y, pool);
    if let Some(b) = b {
        rows_mut(&mut y, rows, pool, &|row| {
            for (v, &bv) in row.iter_mut().zip(b) {
                *v += bv;
            }
        });
    }
    y
}

/// `f(row)` over `dim`-wide rows of `x` on the pool.
fn rows_mut(x: &mut [f32], dim: usize, pool: Option<&Pool>, f: &(dyn Fn(&mut [f32]) + Sync)) {
    let n = x.len() / dim;
    let p = x.as_mut_ptr() as usize;
    pool_rows(pool, n, &|lo, hi| {
        for r in lo..hi {
            // SAFETY: disjoint rows.
            let row = unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(r * dim), dim) };
            f(row);
        }
    });
}

/// RMS norm of every `dim`-wide row, in place: `x / sqrt(mean(x²) + eps) · w`.
fn rms_rows(x: &mut [f32], dim: usize, w: Option<&[f32]>, eps: f64, pool: Option<&Pool>) {
    rows_mut(x, dim, pool, &|row| {
        let ss: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / dim as f64;
        let inv = 1.0 / (ss + eps).sqrt();
        match w {
            Some(w) => {
                for (i, v) in row.iter_mut().enumerate() {
                    *v = (*v as f64 * inv) as f32 * w[i];
                }
            }
            None => {
                for v in row.iter_mut() {
                    *v = (*v as f64 * inv) as f32;
                }
            }
        }
    });
}

/// AdaSingle `mode="in"`: `x = x · scale + shift`.
fn ada_in(x: &mut [f32], dim: usize, scale: &[f32], shift: &[f32], pool: Option<&Pool>) {
    rows_mut(x, dim, pool, &|row| {
        for i in 0..dim {
            row[i] = row[i] * scale[i] + shift[i];
        }
    });
}

/// AdaSingle `mode="out"`: `x = x · gate`.
fn ada_out(x: &mut [f32], dim: usize, gate: &[f32], pool: Option<&Pool>) {
    rows_mut(x, dim, pool, &|row| {
        for i in 0..dim {
            row[i] *= gate[i];
        }
    });
}

/// The modulation of one AdaSingle layer: the embedding's slice plus the
/// learned shift/scale/gate.
struct Mod {
    scale: Vec<f32>,
    shift: Vec<f32>,
    gate: Vec<f32>,
}

/// `emb`'s slice for AdaSingle layer `l` (0 attn, 1 mlp): flat `d·6 + l·3 + g`.
fn mods_of(emb: &[f32], dim: usize, s: &StreamW) -> [Mod; 2] {
    let one = |l: usize| -> Mod {
        let mut scale = vec![0f32; dim];
        let mut shift = vec![0f32; dim];
        let mut gate = vec![0f32; dim];
        for d in 0..dim {
            let base = d * 6 + l * 3;
            shift[d] = emb[base] + s.shift[l][d];
            scale[d] = emb[base + 1] + s.scale[l][d];
            gate[d] = emb[base + 2] + s.gate[l][d];
        }
        Mod { scale, shift, gate }
    };
    [one(0), one(1)]
}

/// The MLP: the 7B's `Linear → GELU(tanh) → Linear` or the 3B's SwiGLU.
fn mlp_forward(s: &StreamW, x: &[f32], n: usize, swiglu: bool, pool: Option<&Pool>) -> Vec<f32> {
    let mut h = lin_bias(x, n, &s.mlp_in, s.mlp_in_b.as_deref(), pool);
    let ff = h.len() / n;
    if swiglu {
        let gate = lin_bias(x, n, s.mlp_gate.as_ref().expect("swiglu right"), None, pool);
        let p = (h.as_mut_ptr() as usize, gate.as_ptr() as usize);
        pool_rows(pool, n, &|lo, hi| {
            for r in lo..hi {
                // SAFETY: disjoint rows of two live buffers.
                unsafe {
                    let hr = std::slice::from_raw_parts_mut((p.0 as *mut f32).add(r * ff), ff);
                    let gr = std::slice::from_raw_parts((p.1 as *const f32).add(r * ff), ff);
                    for i in 0..ff {
                        let g = gr[i];
                        hr[i] *= g / (1.0 + (-g).exp());
                    }
                }
            }
        });
    } else {
        rows_mut(&mut h, ff, pool, &|row| {
            for v in row.iter_mut() {
                *v = gelu_tanh(*v);
            }
        });
    }
    lin_bias(&h, n, &s.mlp_out, s.mlp_out_b.as_deref(), pool)
}

/// Rotate the first `2·pairs` dimensions of every head of every row.
fn rope_apply(x: &mut [f32], heads: usize, tab: &RopeTab, pool: Option<&Pool>) {
    let n = x.len() / (heads * HEAD_DIM);
    let pairs = tab.pairs;
    let p = x.as_mut_ptr() as usize;
    pool_rows(pool, n * heads, &|lo, hi| {
        for t in lo..hi {
            let (r, _h) = (t / heads, t % heads);
            // SAFETY: disjoint head rows.
            let row =
                unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(t * HEAD_DIM), HEAD_DIM) };
            let (cs, sn) = (&tab.cos[r * pairs..(r + 1) * pairs], &tab.sin[r * pairs..(r + 1) * pairs]);
            for j in 0..pairs {
                let (x0, x1) = (row[2 * j], row[2 * j + 1]);
                let (c, s) = (cs[j], sn[j]);
                row[2 * j] = x0 * c - x1 * s;
                row[2 * j + 1] = x0 * s + x1 * c;
            }
        }
    });
}

/// The varlen window attention: one softmax over `[vid window ; text]` per
/// window (`cu_seqlens`), scale 1/√128.
fn varlen_attention(q: &[f32], k: &[f32], v: &[f32], plan: &Plan, heads: usize, pool: Option<&Pool>) -> Vec<f32> {
    let hd = HEAD_DIM;
    let rows = plan.cu[plan.cu.len() - 1];
    let mut out = vec![0f32; rows * heads * hd];
    let n_win = plan.vid_len.len();
    let p = out.as_mut_ptr() as usize;
    pool_rows(pool, n_win * heads, &|lo, hi| {
        for t in lo..hi {
            let (wi, hi_) = (t / heads, t % heads);
            let (r0, r1) = (plan.cu[wi], plan.cu[wi + 1]);
            let len = r1 - r0;
            let mut qh = vec![0f32; len * hd];
            let mut kh = vec![0f32; len * hd];
            let mut vt = vec![0f32; hd * len];
            for i in 0..len {
                let row = r0 + i;
                let qo = (row * heads + hi_) * hd;
                qh[i * hd..(i + 1) * hd].copy_from_slice(&q[qo..qo + hd]);
                kh[i * hd..(i + 1) * hd].copy_from_slice(&k[qo..qo + hd]);
                for d in 0..hd {
                    vt[d * len + i] = v[qo + d];
                }
            }
            let mut sc = vec![0f32; len * len];
            host_gemm::gemm_nt_host(&qh, &kh, &mut sc, len, hd, len, None);
            let scale = 1.0 / (hd as f32).sqrt();
            for i in 0..len {
                let row = &mut sc[i * len..(i + 1) * len];
                let mut mx = f32::NEG_INFINITY;
                for x in row.iter_mut() {
                    *x *= scale;
                    mx = mx.max(*x);
                }
                let mut den = 0f64;
                for x in row.iter_mut() {
                    *x = (*x - mx).exp();
                    den += *x as f64;
                }
                let inv = (1.0 / den) as f32;
                for x in row.iter_mut() {
                    *x *= inv;
                }
            }
            let mut oh = vec![0f32; len * hd];
            host_gemm::gemm_nt_host(&sc, &vt, &mut oh, len, len, hd, None);
            for i in 0..len {
                let row = r0 + i;
                let oo = (row * heads + hi_) * hd;
                // SAFETY: each (window, head) writes its own rows and columns.
                let dst = unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(oo), hd) };
                dst.copy_from_slice(&oh[i * hd..(i + 1) * hd]);
            }
        }
    });
    out
}

/// Gather rows `idx` of `src` ([rows][w]) into a new buffer.
fn gather_rows(src: &[f32], w: usize, idx: &[usize]) -> Vec<f32> {
    let mut out = vec![0f32; idx.len() * w];
    for (dst, &s) in idx.iter().enumerate() {
        out[dst * w..(dst + 1) * w].copy_from_slice(&src[s * w..(s + 1) * w]);
    }
    out
}

/// One block (`NaMMSRTransformerBlock`): adaLN attention, then adaLN MLP.
fn block_forward(dit: &Dit, bi: usize, blk: &Block, plan: &Plan, x: &mut [f32], t: &mut [f32], emb: &[f32], dump: Option<&Path>) {
    let cfg = &dit.cfg;
    let dim = cfg.dim;
    let heads = cfg.heads;
    let pool = dit.pool.as_deref();
    let n_v = x.len() / dim;
    let n_t = t.len() / dim;
    let vs = &blk.vid;
    let ts: &StreamW = blk.txt.as_deref().unwrap_or(&blk.vid);
    // the 3B's last block is `vid_only` in its shared ADAs and MLP: the text
    // stream skips the modulation and the MLP, and its residual adds the
    // unmodified state again (doubling it; only the video leaves the model)
    let txt_skip = blk.txt_skip_mlp;
    let vm = mods_of(emb, dim, vs);
    let tm = mods_of(emb, dim, ts);
    let n_win = plan.vid_len.len();
    let n_seq = plan.cu[n_win];

    // ── attention ──
    let x_in = x.to_vec();
    let t_in = t.to_vec();
    rms_rows(x, dim, None, NORM_EPS, pool);
    rms_rows(t, dim, None, NORM_EPS, pool);
    ada_in(x, dim, &vm[0].scale, &vm[0].shift, pool);
    if !txt_skip {
        ada_in(t, dim, &tm[0].scale, &tm[0].shift, pool);
    }
    let qkv_v = lin_bias(x, n_v, &vs.qkv, vs.qkv_b.as_deref(), pool);
    let qkv_t = lin_bias(t, n_t, &ts.qkv, ts.qkv_b.as_deref(), pool);
    if let Some(d) = dump.filter(|_| bi == 0) {
        dump_f32(Some(d), "h_b0_qkv_vid.f32", &qkv_v);
        dump_f32(Some(d), "h_b0_qkv_txt.f32", &qkv_t);
    }
    // split q, k, v of the two streams, the video in window order
    let split = |qkv: &[f32], n: usize, idx: Option<&[usize]>| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut q = vec![0f32; n * dim];
        let mut k = vec![0f32; n * dim];
        let mut v = vec![0f32; n * dim];
        for r in 0..n {
            let src = match idx {
                Some(i) => i[r],
                None => r,
            };
            let row = &qkv[src * 3 * dim..(src + 1) * 3 * dim];
            q[r * dim..(r + 1) * dim].copy_from_slice(&row[..dim]);
            k[r * dim..(r + 1) * dim].copy_from_slice(&row[dim..2 * dim]);
            v[r * dim..(r + 1) * dim].copy_from_slice(&row[2 * dim..]);
        }
        (q, k, v)
    };
    let (mut qv, mut kv, vv) = split(&qkv_v, n_v, Some(&plan.tgt));
    let (mut qt, mut kt, vt) = split(&qkv_t, n_t, None);
    // per-head q/k RMS norms with the learned weight
    head_rms(&mut qv, &vs.nq, pool);
    head_rms(&mut kv, &vs.nk, pool);
    head_rms(&mut qt, &ts.nq, pool);
    head_rms(&mut kt, &ts.nk, pool);
    // RoPE: video always; text too on the 3B (its shared table)
    rope_apply(&mut qv, heads, &plan.vid_rope, pool);
    rope_apply(&mut kv, heads, &plan.vid_rope, pool);
    if let Some(tr) = &plan.txt_rope {
        rope_apply(&mut qt, heads, tr, pool);
        rope_apply(&mut kt, heads, tr, pool);
    }
    // the concatenated window sequence: [vid window ; all text] per window
    let mut qcat = Vec::with_capacity((n_v + n_t) * dim);
    qcat.extend_from_slice(&qv);
    qcat.extend_from_slice(&qt);
    let mut kcat = Vec::with_capacity((n_v + n_t) * dim);
    kcat.extend_from_slice(&kv);
    kcat.extend_from_slice(&kt);
    let mut vcat = Vec::with_capacity((n_v + n_t) * dim);
    vcat.extend_from_slice(&vv);
    vcat.extend_from_slice(&vt);
    let qw = gather_rows(&qcat, dim, &plan.tgt_all);
    let kw = gather_rows(&kcat, dim, &plan.tgt_all);
    let vw = gather_rows(&vcat, dim, &plan.tgt_all);
    let out = varlen_attention(&qw, &kw, &vw, plan, heads, pool);
    // split the attention's rows back: the video windows in window order and
    // the text copies, averaged over the windows (the reference's
    // `unconcat_coalesce`)
    let mut vid_win = vec![0f32; n_v * dim];
    let mut txt = vec![0f32; n_t * dim];
    let mut vo = 0usize;
    for w in 0..n_win {
        let vl = plan.vid_len[w];
        let r0 = plan.cu[w];
        vid_win[vo * dim..(vo + vl) * dim].copy_from_slice(&out[r0 * dim..(r0 + vl) * dim]);
        for r in 0..n_t {
            let src = &out[(r0 + vl + r) * dim..(r0 + vl + r + 1) * dim];
            let dst = &mut txt[r * dim..(r + 1) * dim];
            for d in 0..dim {
                dst[d] += src[d];
            }
        }
        vo += vl;
    }
    let inv = 1.0 / n_win as f32;
    for v in txt.iter_mut() {
        *v *= inv;
    }
    // window reverse, then the output projections
    let vid = gather_rows(&vid_win, dim, &plan.src);
    let mut yv = lin_bias(&vid, n_v, &vs.out, Some(&vs.out_b), pool);
    let mut yt = lin_bias(&txt, n_t, &ts.out, Some(&ts.out_b), pool);
    if let Some(d) = dump.filter(|_| bi == 0) {
        dump_f32(Some(d), "h_b0_attn_vid.f32", &yv);
        dump_f32(Some(d), "h_b0_attn_txt.f32", &yt);
    }
    ada_out(&mut yv, dim, &vm[0].gate, pool);
    if !txt_skip {
        ada_out(&mut yt, dim, &tm[0].gate, pool);
    }
    for i in 0..n_v * dim {
        x[i] = yv[i] + x_in[i];
    }
    for i in 0..n_t * dim {
        t[i] = yt[i] + t_in[i];
    }

    // ── MLP ──
    let x_in = x.to_vec();
    let t_in = t.to_vec();
    rms_rows(x, dim, None, NORM_EPS, pool);
    ada_in(x, dim, &vm[1].scale, &vm[1].shift, pool);
    let mut yv = mlp_forward(vs, x, n_v, cfg.swiglu, pool);
    if let Some(d) = dump.filter(|_| bi == 0) {
        dump_f32(Some(d), "h_b0_mlp_vid.f32", &yv);
    }
    ada_out(&mut yv, dim, &vm[1].gate, pool);
    for i in 0..n_v * dim {
        x[i] = yv[i] + x_in[i];
    }
    if !txt_skip {
        let mut th = t_in.clone();
        rms_rows(&mut th, dim, None, NORM_EPS, pool);
        ada_in(&mut th, dim, &tm[1].scale, &tm[1].shift, pool);
        let mut yt = mlp_forward(ts, &th, n_t, cfg.swiglu, pool);
        if let Some(d) = dump.filter(|_| bi == 0) {
            dump_f32(Some(d), "h_b0_mlp_txt.f32", &yt);
        }
        ada_out(&mut yt, dim, &tm[1].gate, pool);
        for i in 0..n_t * dim {
            t[i] = yt[i] + t_in[i];
        }
    } else {
        for i in 0..n_t * dim {
            t[i] = 2.0 * t_in[i];
        }
    }
    let _ = n_seq;
    if let Some(d) = dump {
        if bi == 0 {
            dump_f32(Some(d), "h_b0_tmp.f32", x);
            dump_f32(Some(d), "h_b0_out_vid.f32", x);
            dump_f32(Some(d), "h_b0_out_txt.f32", t);
        } else if bi == 1 {
            dump_f32(Some(d), "h_b1_out_vid.f32", x);
        }
        if bi + 1 == dit.blocks.len() {
            dump_f32(Some(d), "h_blast_out_vid.f32", x);
        }
    }
}

/// The per-head q/k RMS norm: every 128-wide head vector with `w`.
fn head_rms(x: &mut [f32], w: &[f32], pool: Option<&Pool>) {
    rms_rows(x, HEAD_DIM, Some(w), NORM_EPS, pool);
}

// ── the picture pipeline ────────────────────────────────────────────────

/// SplitMix64 + Box–Muller. Not torch's Philox: the production node's noise
/// stream is not reproduced, so a run meant to match a reference passes the
/// noise explicitly (`UpscaleParams::noise`).
fn gaussian_noise(seed: u64, n: usize) -> Vec<f32> {
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }
        fn unit(&mut self) -> f64 {
            (((self.next() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
        }
    }
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = rng.unit();
        let u2 = rng.unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = std::f64::consts::TAU * u2;
        out.push((r * th.cos()) as f32);
        if out.len() < n {
            out.push((r * th.sin()) as f32);
        }
    }
    out
}

/// The settings of one picture.
#[derive(Clone, Debug)]
pub struct UpscaleParams {
    /// The factor of the short side when `resolution` is not given.
    pub scale: f32,
    /// The short side of the transformed input in pixels.
    pub resolution: Option<usize>,
    /// The cap on the long side after the first resize (0: none).
    pub max_resolution: usize,
    pub color: ColorFix,
    pub alpha: AlphaMode,
    /// Latent noise `[t·h·w][16]` (row-major f32); `None`: generated.
    pub noise: Option<Vec<f32>>,
    pub seed: u64,
}

impl Default for UpscaleParams {
    fn default() -> Self {
        UpscaleParams {
            scale: 4.0,
            resolution: None,
            max_resolution: 0,
            color: ColorFix::Lab,
            alpha: AlphaMode::Original,
            noise: None,
            seed: 42,
        }
    }
}

/// The stages' seconds of one picture.
#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub resize: f64,
    pub encode: f64,
    pub dit: f64,
    pub decode: f64,
    pub color: f64,
    pub total: f64,
}

/// The stage arrays of one run (for `check`).
#[derive(Default)]
struct Stages {
    tf: Vec<f32>,
    latent: Vec<f32>,
    noise: Vec<f32>,
    vel: Vec<f32>,
    x0: Vec<f32>,
    decoded: Vec<f32>,
    final_: Vec<f32>,
}

/// The one-step upscaler: the transformer, the two autoencoder halves and
/// the picture path around them.
pub struct Upscaler {
    pool: Option<Arc<Pool>>,
    threads: usize,
    dit: Dit,
    enc: VaeEncoder,
    dec: VaeDecoder,
}

impl Upscaler {
    pub fn from_cmf(model: &Arc<CmfModel>, pool: Option<Arc<Pool>>) -> Result<Upscaler, String> {
        let threads = match &pool {
            Some(p) => p.n_workers().max(1),
            None => Pool::effective_threads().max(1),
        };
        // a new model: the card's weight cache of the old one is keyed by
        // addresses and container indices that may be reused
        crate::gpu::sv_release();
        let dit = Dit::from_cmf(model, pool.clone())?;
        let enc = VaeEncoder::from_cmf(model, threads)?;
        let dec = VaeDecoder::from_cmf(model, threads)?;
        Ok(Upscaler { pool, threads, dit, enc, dec })
    }

    /// One picture: returns the result and the stages' seconds.
    pub fn run(
        &self,
        pic: &Picture,
        p: &UpscaleParams,
        dump: Option<&Path>,
        progress: &mut dyn FnMut(&str),
    ) -> Result<(Picture, Timings), String> {
        self.pipeline(pic, p, dump, None, progress)
    }

    /// The whole path; `st` collects the stage arrays for `check`.
    fn pipeline(
        &self,
        pic: &Picture,
        p: &UpscaleParams,
        dump: Option<&Path>,
        mut st: Option<&mut Stages>,
        progress: &mut dyn FnMut(&str),
    ) -> Result<(Picture, Timings), String> {
        if pic.w == 0 || pic.h == 0 || pic.rgb.len() != pic.w * pic.h * 3 {
            return Err("empty picture".into());
        }
        let t_all = Instant::now();
        let mut tm = Timings::default();
        let threads = self.threads;
        let pool = self.pool.as_deref();

        // 1. the input transform: bicubic antialias resize to the short side,
        //    the long-side cap, clamp, zero pad to 16, normalize to −1..1
        let t0 = Instant::now();
        let short = pic.w.min(pic.h);
        let res = p.resolution.unwrap_or_else(|| {
            ((short as f64) * p.scale as f64).round_ties_even().max(1.0) as usize
        });
        let (mut cw, mut ch) = tv_size(pic.w, pic.h, res);
        let src = pic.planes();
        let mut x = resize_aa(&src, 3, pic.h, pic.w, ch, cw, threads);
        if p.max_resolution > 0 && cw.max(ch) > p.max_resolution {
            let (nw, nh) = limit_size(cw, ch, p.max_resolution);
            x = resize_aa(&x, 3, ch, cw, nh, nw, threads);
            cw = nw;
            ch = nh;
        }
        let true_w = (cw / 2) * 2;
        let true_h = (ch / 2) * 2;
        let hp = ch + (16 - ch % 16) % 16;
        let wp = cw + (16 - cw % 16) % 16;
        // clamped [0, 1] with the padding zeros
        let mut xp = vec![0f32; 3 * hp * wp];
        for c in 0..3 {
            for y in 0..ch {
                let s = &x[(c * ch + y) * cw..(c * ch + y + 1) * cw];
                let d = &mut xp[(c * hp + y) * wp..(c * hp + y + 1) * wp];
                for (dv, &sv) in d.iter_mut().zip(s) {
                    *dv = sv.clamp(0.0, 1.0);
                }
            }
        }
        let tf: Vec<f32> = xp.iter().map(|v| (v - 0.5) / 0.5).collect();
        dump_f32(dump, "tf.f32", &tf);
        if let Some(s) = st.as_deref_mut() {
            s.tf = tf.clone();
        }
        progress("resize");
        tm.resize = t0.elapsed().as_secs_f64();

        // 2. encode: the posterior's mean, scaled
        let t0 = Instant::now();
        let (lh, lw) = (hp / 8, wp / 8);
        let lsz = lh * lw;
        let enc = self.enc.encode(&tf, hp, wp, pool, threads);
        if enc.len() != 16 * lsz {
            return Err(format!("encode: {} values for {lsz}×16", enc.len()));
        }
        let mut latent = vec![0f32; lsz * 16];
        for c in 0..16 {
            for px in 0..lsz {
                latent[px * 16 + c] = enc[c * lsz + px] * VAE_SCALE;
            }
        }
        dump_f32(dump, "latent.f32", &latent);
        if let Some(s) = st.as_deref_mut() {
            s.latent = latent.clone();
        }
        progress("encode");
        tm.encode = t0.elapsed().as_secs_f64();

        // 3. the noise, the transformer, x0 = noise − velocity
        let t0 = Instant::now();
        let noise: Vec<f32> = match &p.noise {
            Some(n) => {
                if n.len() != lsz * 16 {
                    return Err(format!("noise: {} values for {lsz}×16", n.len()));
                }
                n.clone()
            }
            None => gaussian_noise(p.seed, lsz * 16),
        };
        dump_f32(dump, "noise.f32", &noise);
        if let Some(s) = st.as_deref_mut() {
            s.noise = noise.clone();
        }
        let mut vid = vec![0f32; lsz * 33];
        for px in 0..lsz {
            vid[px * 33..px * 33 + 16].copy_from_slice(&noise[px * 16..px * 16 + 16]);
            vid[px * 33 + 16..px * 33 + 32].copy_from_slice(&latent[px * 16..px * 16 + 16]);
            vid[px * 33 + 32] = 1.0;
        }
        let vel = self.dit.forward(&vid, [1, lh, lw], dump)?;
        dump_f32(dump, "vel.f32", &vel);
        let x0: Vec<f32> = noise.iter().zip(&vel).map(|(n, v)| n - v).collect();
        dump_f32(dump, "x0.f32", &x0);
        if let Some(s) = st.as_deref_mut() {
            s.vel = vel.clone();
            s.x0 = x0.clone();
        }
        progress("dit");
        tm.dit = t0.elapsed().as_secs_f64();

        // 4. decode, cropped to the true size
        let t0 = Instant::now();
        let mut zpl = vec![0f32; 16 * lsz];
        for c in 0..16 {
            for px in 0..lsz {
                zpl[c * lsz + px] = x0[px * 16 + c] / VAE_SCALE;
            }
        }
        let dec = self.dec.decode(&zpl, lh, lw, pool, threads);
        if dec.len() != 3 * hp * wp {
            return Err(format!("decode: {} values for 3×{hp}×{wp}", dec.len()));
        }
        let mut content = vec![0f32; 3 * true_h * true_w];
        for c in 0..3 {
            for y in 0..true_h {
                let s = &dec[(c * hp + y) * wp..(c * hp + y) * wp + true_w];
                content[(c * true_h + y) * true_w..(c * true_h + y + 1) * true_w].copy_from_slice(s);
            }
        }
        dump_f32(dump, "decoded.f32", &content);
        if let Some(s) = st.as_deref_mut() {
            s.decoded = content.clone();
        }
        progress("decode");
        tm.decode = t0.elapsed().as_secs_f64();

        // 5. the colour correction against the resized input
        let t0 = Instant::now();
        let style: Vec<f32> = {
            let mut v = vec![0f32; 3 * true_h * true_w];
            for c in 0..3 {
                for y in 0..true_h {
                    let s = &tf[(c * hp + y) * wp..(c * hp + y) * wp + true_w];
                    v[(c * true_h + y) * true_w..(c * true_h + y + 1) * true_w].copy_from_slice(s);
                }
            }
            v
        };
        let final_ = match p.color {
            ColorFix::None => content,
            ColorFix::Lab => lab_color_transfer(&content, &style, 3, true_h, true_w, threads),
            ColorFix::Wavelet => wavelet_reconstruction(&content, &style, 3, true_h, true_w, threads),
        };
        dump_f32(dump, "final.f32", &final_);
        if let Some(s) = st.as_deref_mut() {
            s.final_ = final_.clone();
        }
        tm.color = t0.elapsed().as_secs_f64();

        // 6. the picture: clamp, scale, truncate to 8 bits
        let n = true_w * true_h;
        let mut rgb = vec![0u8; n * 3];
        for c in 0..3 {
            for i in 0..n {
                let v = final_[c * n + i].clamp(-1.0, 1.0).mul_add(0.5, 0.5) * 255.0;
                rgb[i * 3 + c] = v.clamp(0.0, 255.0) as u8;
            }
        }
        let alpha = match (p.alpha, &pic.alpha) {
            (AlphaMode::Original, Some(a)) => {
                if pic.w == true_w && pic.h == true_h {
                    Some(a.clone())
                } else {
                    Some(resize_lanczos_u8(a, pic.w, pic.h, true_w, true_h))
                }
            }
            // the model has no alpha of its own in this one-frame path: the
            // generated picture is opaque
            (AlphaMode::Model, Some(_)) => Some(vec![255u8; n]),
            _ => None,
        };
        progress("color");
        tm.total = t_all.elapsed().as_secs_f64();
        Ok((Picture { w: true_w, h: true_h, rgb, alpha }, tm))
    }

    /// `cortiq upscale --check DIR`: our stages against the reference dumps
    /// (`scripts/seedvr2/ref_run.py --dump DIR --hooks --noise-file ...`).
    /// `CMF_SEEDVR2_DUMP=DIR` also compares the transformer's activations
    /// when our `h_*.f32` were dumped there (the reference dir's names).
    pub fn check(&self, dir: &Path, pic: &Picture, p: &UpscaleParams) -> Result<(), String> {
        let dump = std::env::var("CMF_SEEDVR2_DUMP").ok();
        let dump_path = dump.as_deref().map(Path::new);
        let mut st = Stages::default();
        self.pipeline(pic, p, dump_path, Some(&mut st), &mut |_| {})?;
        let read = |d: &Path, n: &str| -> Option<Vec<f32>> {
            let b = std::fs::read(d.join(n)).ok()?;
            if b.len() % 4 != 0 {
                return None;
            }
            Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let report = |name: &str, ours: &[f32], reference: &[f32]| {
            if reference.len() != ours.len() {
                println!("{name}: {} values vs reference {}", ours.len(), reference.len());
                return;
            }
            let (mut e, mut s, mut mx) = (0f64, 0f64, 0f64);
            for (a, b) in ours.iter().zip(reference) {
                let d = (*a as f64 - *b as f64).abs();
                e += d * d;
                s += (*b as f64) * (*b as f64);
                if d > mx {
                    mx = d;
                }
            }
            let rel = (e / s.max(1e-30)).sqrt();
            let psnr = if e == 0.0 { f64::INFINITY } else { -10.0 * (e / ours.len() as f64).max(1e-30).log10() };
            println!("{name}: rel {rel:.3e}, max {mx:.3e}, psnr(1.0) {psnr:.2} dB");
        };
        let mut found = false;
        for (name, ours) in [
            ("tf.f32", &st.tf),
            ("latent.f32", &st.latent),
            ("noise.f32", &st.noise),
            ("vel.f32", &st.vel),
            ("x0.f32", &st.x0),
            ("decoded.f32", &st.decoded),
            ("final.f32", &st.final_),
        ] {
            if let Some(r) = read(dir, name) {
                found = true;
                report(name, ours, &r);
            }
        }
        if let Some(d) = dump_path.filter(|d| *d != dir) {
            for name in [
                "h_emb.f32",
                "h_txt_in.f32",
                "h_vid_in.f32",
                "h_b0_qkv_vid.f32",
                "h_b0_qkv_txt.f32",
                "h_b0_attn_vid.f32",
                "h_b0_attn_txt.f32",
                "h_b0_mlp_vid.f32",
                "h_b0_mlp_txt.f32",
                "h_b0_out_vid.f32",
                "h_b0_out_txt.f32",
                "h_b1_out_vid.f32",
                "h_blast_out_vid.f32",
                "h_vid_out.f32",
            ] {
                if let (Some(a), Some(r)) = (read(d, name), read(dir, name)) {
                    found = true;
                    report(name, &a, &r);
                }
            }
        }
        if !found {
            return Err(format!("{}: no reference dumps (tf.f32 ...)", dir.display()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_short_side_resize_keeps_the_proportion() {
        // torchvision: the short side becomes the size, the long side is
        // truncated; a portrait swaps the pair
        assert_eq!(tv_size(176, 120, 480), (704, 480));
        assert_eq!(tv_size(120, 176, 480), (480, 704));
        assert_eq!(tv_size(100, 100, 250), (250, 250));
        // the second resize rounds both sides to the nearest integer
        assert_eq!(limit_size(704, 480, 704), (704, 480));
        assert_eq!(limit_size(1000, 800, 500), (500, 400));
        assert_eq!(limit_size(125, 100, 50), (50, 40));
    }

    #[test]
    fn the_bicubic_taps_keep_a_constant() {
        let (xmins, ws) = resize_weights_aa(120, 480);
        for (xmin, w) in xmins.iter().zip(&ws) {
            let tot: f32 = w.iter().sum();
            assert!((tot - 1.0).abs() < 1e-5, "weights sum to {tot} at {xmin}");
        }
        let x: Vec<f32> = vec![0.25; 3 * 4 * 6];
        let y = resize_aa(&x, 3, 4, 6, 8, 12, 2);
        assert_eq!(y.len(), 3 * 8 * 12);
        assert!(y.iter().all(|v| (v - 0.25).abs() < 1e-5));
    }

    #[test]
    fn the_histogram_match_is_a_permutation_of_the_reference() {
        let src = [3.0f32, 1.0, 2.0, 1.0];
        let r = [10.0f32, 20.0, 30.0, 40.0];
        let out = hist_match(&src, &r);
        let mut s = out.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(s, r);
        // the largest source value took the largest reference value, the
        // middle one the middle, and the tied two the two smallest
        assert_eq!(out[0], 40.0);
        assert_eq!(out[2], 30.0);
        assert!(out[1] != out[3] && out[1].min(out[3]) == 10.0 && out[1].max(out[3]) == 20.0);
    }

    #[test]
    fn the_timestep_embedding_is_sin_then_cos() {
        let v = timestep_embedding(0.0);
        assert_eq!(v.len(), 256);
        assert!(v[..128].iter().all(|x| *x == 0.0));
        assert!(v[128..].iter().all(|x| (*x - 1.0).abs() < 1e-6));
        let v = timestep_embedding(1000.0);
        assert!((v[0] - 1000f32.sin()).abs() < 1e-6);
        assert!((v[128] - 1000f32.cos()).abs() < 1e-6);
        // the last frequency is the finest: 1000 / 10000 at 127/128 of the range
        let a = 1000.0f32 * (-(10000f64).ln() as f32 * 127.0 / 128.0).exp();
        assert!((v[127] - a.sin()).abs() < 1e-4);
    }

    #[test]
    fn the_generated_noise_is_deterministic_and_normal() {
        let a = gaussian_noise(42, 200_000);
        let b = gaussian_noise(42, 200_000);
        let c = gaussian_noise(43, 200_000);
        assert!(a == b && a != c);
        let mean = a.iter().map(|&v| v as f64).sum::<f64>() / a.len() as f64;
        let var = a.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / a.len() as f64 - mean * mean;
        assert!(mean.abs() < 0.02, "mean {mean}");
        assert!((var - 1.0).abs() < 0.02, "var {var}");
    }
}

