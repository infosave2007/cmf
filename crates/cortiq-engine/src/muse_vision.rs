//! Muse Glimmer's pictures: the vision sidecar beside the model file, the tower and a prompt's rows.
//!
//! The text file carries no tower; `cortiq convert --vision-sidecar` writes it once for every quant of the model
//! (`muse-glimmer-1.5-30b.vision.cmf`), found beside the model file. What the reference computes
//! (`MuseGlimmerVisionModel`, `get_image_features`):
//!
//!   resize       to the grid of 28-pixel cells closest to the picture's proportions, at most 4096 cells (a token
//!                each), with torch's antialiased Lanczos; mean 0.5, std 0.5
//!   patches      14×14, `(frame, channel, y, x)`; a still image is two equal frames, so the two halves of the
//!                patch matrix are added once when it is read
//!   positions    a 32×32 table read bilinearly, zero outside. The reference walks the patches in raster order and
//!                the table with height and width exchanged, so on a picture that is not square a patch reads another
//!                patch's place. The model was trained so; it is kept.
//!   50 blocks    pre-LayerNorm, bidirectional attention, exact GELU. Every fourth block and the last attend over the
//!                whole picture, the others inside windows of 32×32 patches. The patches run in window order from the
//!                first block to the last, so a window is a run of rows.
//!   rotary       split halves of a 96-wide head: 24 angles of the column, then 24 of the row, both counted from 1
//!   2×2 merge    by channel: `[channel][cell's four patches]`
//!   adapter      fc1, GELU, fc2, GELU, the projection to the text width, a weightless RMS norm
//!
//! The text model then reads the rows in place of `<|patch|>`'s embeddings, with ordinary one-dimensional positions
//! (its table is stored normalized, as the rows are). Each picture stands between `<|image_start|>` and
//! `<|image_end|>`.

use crate::Pipeline;
use crate::media::RgbFrame;
use crate::onevision2::{attend_host, gelu_rows, layer_norm_rows};
use crate::pool::{Pool, SendMut};
use cortiq_core::CmfModel;
use serde_json::Value;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const ARCH: &str = "muse_glimmer";
const PAD: &str = "<|patch|>";
const START: &str = "<|image_start|>";
const END: &str = "<|image_end|>";

/// The sidecar's geometry and image settings (`provenance.muse_vision`).
#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    /// A block attends over the whole picture (else inside its window).
    pub full: Vec<bool>,
    pub patch: usize,
    pub temporal: usize,
    pub merge: usize,
    /// The side of the position table and of a window, in patches.
    pub grid_side: usize,
    pub eps: f64,
    pub theta: f64,
    pub adapter: usize,
    pub text_hidden: usize,
    pub rms_eps: f64,
    pub max_tokens: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub rescale: f64,
    pub image_id: u32,
}

impl Config {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let at = |p: &str| v.pointer(p).ok_or_else(|| format!("muse vision sidecar: no {p}"));
        let u = |p: &str| at(p)?.as_u64().map(|x| x as usize).ok_or_else(|| format!("muse vision sidecar: {p} is no whole number"));
        let f = |p: &str| at(p)?.as_f64().ok_or_else(|| format!("muse vision sidecar: {p} is no number"));
        let tri = |p: &str| -> Result<[f32; 3], String> {
            let a = at(p)?.as_array().filter(|a| a.len() == 3).ok_or_else(|| format!("muse vision sidecar: {p} needs three numbers"))?;
            Ok([0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32))
        };
        let types = at("/config/vision_config/layer_types")?.as_array().ok_or("muse vision sidecar: layer_types")?;
        let full = types
            .iter()
            .map(|t| match t.as_str() {
                Some("full_attention") => Ok(true),
                Some("window_attention") => Ok(false),
                _ => Err(format!("muse vision sidecar: attention type {t}")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let c = Config {
            hidden: u("/config/vision_config/hidden_size")?,
            heads: u("/config/vision_config/num_attention_heads")?.max(1),
            head_dim: u("/config/vision_config/hidden_size")? / u("/config/vision_config/num_attention_heads")?.max(1),
            inter: u("/config/vision_config/intermediate_size")?,
            full,
            patch: u("/config/vision_config/patch_size")?,
            temporal: u("/config/vision_config/patch_temporal")?,
            merge: u("/config/vision_config/merge_size")?,
            grid_side: u("/config/vision_config/pos_emb_height")?,
            eps: f("/config/vision_config/layer_norm_eps")?,
            theta: f("/config/vision_config/rope_parameters/rope_theta")?,
            adapter: u("/config/projector_hidden_size")?,
            text_hidden: u("/config/text_config/hidden_size")?,
            rms_eps: f("/config/text_config/rms_norm_eps")?,
            max_tokens: u("/processor/max_image_tokens")?,
            mean: tri("/processor/image_mean")?,
            std: tri("/processor/image_std")?,
            rescale: f("/processor/rescale_factor")?,
            image_id: u("/config/image_token_id")? as u32,
        };
        if c.full.len() != u("/config/vision_config/num_hidden_layers")? {
            return Err("muse vision sidecar: layer_types does not name every block".into());
        }
        if c.heads * c.head_dim != c.hidden || c.head_dim % 4 != 0 || c.merge != 2 || c.temporal != 2 || c.patch == 0 || c.grid_side == 0 {
            return Err("muse vision sidecar: a geometry this tower does not have".into());
        }
        if u("/processor/resample")? != 1 {
            return Err("muse vision sidecar: only the Lanczos resize is implemented".into());
        }
        Ok(c)
    }

    /// A merged token's side in pixels.
    fn cell(&self) -> usize {
        self.patch * self.merge
    }
}

/// CPython's hash of a tuple of two small whole numbers.
fn tuple_hash(a: u64, b: u64) -> u64 {
    const P1: u64 = 11_400_714_785_074_694_791;
    const P2: u64 = 14_029_467_366_897_019_727;
    const P5: u64 = 2_870_177_450_012_600_261;
    let mut acc = P5;
    for lane in [a, b] {
        acc = acc.wrapping_add(lane.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
    }
    acc = acc.wrapping_add(2 ^ (P5 ^ 3_527_539));
    if acc == u64::MAX { 1_546_275_796 } else { acc }
}

/// The reference's `smart_resize`, in cells: `(rows, columns)`. Of the up to four grids around the ideal one it takes
/// the first whose proportions are closest, in the order of a Python `set` — and on a square picture two tie, so
/// the set's own order decides between 35×35 and 36×36. That order is CPython's: a table of eight, the tuple's hash.
pub fn choose_grid(height: usize, width: usize, cell: usize, max_tokens: usize) -> (usize, usize) {
    let (mut ih, mut iw) = (height as f64 / cell as f64, width as f64 / cell as f64);
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / ratio).powf(0.5);
        iw = ih * ratio;
    }
    let mut table: [Option<(u64, u64)>; 8] = [None; 8];
    for a in [ih.floor() as u64, ih.ceil() as u64] {
        for b in [iw.floor() as u64, iw.ceil() as u64] {
            let hash = tuple_hash(a, b);
            let (mut i, mut perturb) = (hash & 7, hash);
            while table[i as usize].is_some_and(|g| g != (a, b)) {
                perturb >>= 5;
                i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & 7;
            }
            table[i as usize] = Some((a, b));
        }
    }
    let want = height as f64 / width as f64;
    let mut best: Option<(f64, (u64, u64))> = None;
    for g in table.into_iter().flatten().filter(|g| g.0 >= 1 && g.1 >= 1 && g.0 * g.1 <= max_tokens as u64) {
        let off = (g.0 as f64 / g.1 as f64 - want).abs();
        if best.is_none_or(|(b, _)| off < b) {
            best = Some((off, g));
        }
    }
    match best {
        Some((_, (a, b))) => (a as usize, b as usize),
        // a picture thinner than half a cell
        None => ((ih.round_ties_even() as usize).max(1), (iw.round_ties_even() as usize).max(1)),
    }
}

/// Everything about a patch grid that does not read the picture.
struct Plan {
    /// Window position → raster index.
    order: Vec<u32>,
    /// Where each window starts, and the end.
    bounds: Vec<usize>,
    /// The rotary tables, `[n, head_dim / 2]` in window order.
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// Each merged token's four patches, as window positions.
    cells: Vec<u32>,
}

impl Plan {
    fn new(c: &Config, gh: usize, gw: usize) -> Self {
        let (n, w) = (gh * gw, c.grid_side);
        let mut order = Vec::with_capacity(n);
        let mut bounds = vec![0usize];
        for wy in (0..gh).step_by(w) {
            for wx in (0..gw).step_by(w) {
                for y in wy..(wy + w).min(gh) {
                    order.extend((wx..(wx + w).min(gw)).map(|x| (y * gw + x) as u32));
                }
                bounds.push(order.len());
            }
        }
        let axis = c.head_dim / 2;
        let inv: Vec<f32> = (0..axis / 2).map(|i| 1.0 / (c.theta as f32).powf((2 * i) as f32 / axis as f32)).collect();
        let (mut cos, mut sin) = (Vec::with_capacity(n * axis), Vec::with_capacity(n * axis));
        let mut place = vec![0u32; n];
        for (k, &r) in order.iter().enumerate() {
            place[r as usize] = k as u32;
            let (y, x) = (r as usize / gw, r as usize % gw);
            for p in [x + 1, y + 1] {
                for f in &inv {
                    let (s, co) = (p as f32 * f).sin_cos();
                    cos.push(co);
                    sin.push(s);
                }
            }
        }
        let m = c.merge;
        let mut cells = Vec::with_capacity(n);
        for by in 0..gh / m {
            for bx in 0..gw / m {
                for iy in 0..m {
                    cells.extend((0..m).map(|ix| place[(by * m + iy) * gw + bx * m + ix]));
                }
            }
        }
        Plan { order, bounds, cos, sin, cells }
    }
}

/// The two taps of `index` on an axis of `size` cells read from a table of `side`, half-pixel centres, zero outside.
fn taps(index: usize, size: usize, side: usize) -> [(usize, f32); 2] {
    let src = (index as f32 + 0.5) * side as f32 / size as f32 - 0.5;
    let floor = src.floor();
    [0, 1].map(|o| {
        let at = floor as i64 + o;
        let w = (1.0 - (src - floor - o as f32).abs()).max(0.0);
        if (0..side as i64).contains(&at) { (at as usize, w) } else { (0, 0.0) }
    })
}

/// The tower's small tensors; the matrices stay in the file's map (f16) and are read when they are needed.
pub struct Tower {
    pub cfg: Config,
    file: Arc<CmfModel>,
    /// `[hidden, 3 · patch²]`: the two frames' halves added.
    patch: Vec<f32>,
    pos: Vec<f32>,
    ln_pre: [Vec<f32>; 2],
    ln_post: [Vec<f32>; 2],
    /// Per block: ln1 w b, qkv b, proj b, ln2 w b, fc1 b, fc2 b.
    small: Vec<[Vec<f32>; 8]>,
    pool: Option<Arc<Pool>>,
}

const MATS: [&str; 4] = ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"];

impl Tower {
    pub fn load(file: &Arc<CmfModel>, cfg: &Config) -> Result<Self, String> {
        let small = |name: &str, len: usize| -> Result<Vec<f32>, String> {
            let v = crate::dit::cmf_f32(file, name)?;
            if v.len() != len { Err(format!("muse vision: {name} holds {} values, {len} expected", v.len())) } else { Ok(v) }
        };
        let (d, inter) = (cfg.hidden, cfg.inter);
        let px = 3 * cfg.patch * cfg.patch;
        let both = small("vis.patch.weight", d * px * cfg.temporal)?;
        let mut patch = vec![0f32; d * px];
        for (row, src) in patch.chunks_exact_mut(px).zip(both.chunks_exact(px * cfg.temporal)) {
            for half in src.chunks_exact(px) {
                row.iter_mut().zip(half).for_each(|(a, b)| *a += b);
            }
        }
        let pair = |p: &str| -> Result<[Vec<f32>; 2], String> { Ok([small(&format!("{p}.weight"), d)?, small(&format!("{p}.bias"), d)?]) };
        let t = Tower {
            patch,
            pos: small("vis.pos.weight", cfg.grid_side * cfg.grid_side * d)?,
            ln_pre: pair("vis.ln_pre")?,
            ln_post: pair("vis.ln_post")?,
            small: (0..cfg.full.len())
                .map(|i| {
                    let p = format!("vis.blocks.{i}");
                    let [w1, b1] = pair(&format!("{p}.norm1"))?;
                    let [w2, b2] = pair(&format!("{p}.norm2"))?;
                    Ok([
                        w1,
                        b1,
                        small(&format!("{p}.attn.qkv.bias"), 3 * d)?,
                        small(&format!("{p}.attn.proj.bias"), d)?,
                        w2,
                        b2,
                        small(&format!("{p}.mlp.fc1.bias"), inter)?,
                        small(&format!("{p}.mlp.fc2.bias"), d)?,
                    ])
                })
                .collect::<Result<Vec<_>, String>>()?,
            cfg: cfg.clone(),
            file: file.clone(),
            pool: Pool::from_env(),
        };
        // every matrix is there, f16 and of its size, before the first picture
        for i in 0..cfg.full.len() {
            for (k, (rows, cols)) in [(3 * d, d), (d, d), (inter, d), (d, inter)].into_iter().enumerate() {
                t.half(&format!("vis.blocks.{i}.{}.weight", MATS[k]), rows, cols)?;
            }
        }
        for k in 0..3 {
            t.tail_mat(k)?;
        }
        Ok(t)
    }

    /// A matrix as it lies in the file: f16, row by row.
    fn half(&self, name: &str, rows: usize, cols: usize) -> Result<&[u8], String> {
        let e = self.file.tensor(name).ok_or_else(|| format!("muse vision: no tensor {name}"))?;
        if e.dtype != cortiq_core::TensorDtype::F16 || e.shape != [rows, cols] {
            return Err(format!("muse vision: {name} is {:?} {:?}, f16 [{rows}, {cols}] expected", e.dtype, e.shape));
        }
        let b = self.file.entry_bytes(e);
        if b.len() < rows * cols * 2 { Err(format!("muse vision: {name} is cut short")) } else { Ok(&b[..rows * cols * 2]) }
    }

    /// The adapter's fc1, fc2 and the projection, with their shapes.
    fn tail_mat(&self, k: usize) -> Result<(&[u8], usize, usize), String> {
        let c = &self.cfg;
        let wide = c.hidden * c.merge * c.merge;
        let (name, rows, cols) =
            [("vis.adapter.fc1.weight", c.adapter, wide), ("vis.adapter.fc2.weight", c.adapter, c.adapter), ("vis.projection.weight", c.text_hidden, c.adapter)][k];
        Ok((self.half(name, rows, cols)?, rows, cols))
    }

    /// `(rows, cells, tokens)` of the resized picture: its normalized patches in window order, embedded, with their
    /// positions, after `ln_pre`.
    fn embed(&self, img: &RgbFrame, plan: &Plan) -> Vec<f32> {
        let c = &self.cfg;
        let (gh, gw, p) = (img.height / c.patch, img.width / c.patch, c.patch);
        let (n, px, d) = (gh * gw, 3 * p * p, c.hidden);
        let pool = self.pool.as_deref();
        let shift = c.mean.map(|m| (m as f64 / c.rescale) as f32);
        let div = c.std.map(|s| (s as f64 / c.rescale) as f32);
        let mut rows = vec![0f32; n * px];
        each_row(&mut rows, px, pool, |k, row| {
            let r = plan.order[k] as usize;
            let (y0, x0) = (r / gw * p, r % gw * p);
            for ch in 0..3 {
                for y in 0..p {
                    let src = &img.data[((y0 + y) * img.width + x0) * 3..];
                    for x in 0..p {
                        row[(ch * p + y) * p + x] = (src[x * 3 + ch] as f32 - shift[ch]) / div[ch];
                    }
                }
            }
        });
        let mut x = vec![0f32; n * d];
        crate::fcd_ops::gemm_nt_host(&rows, &self.patch, &mut x, n, px, d, pool);
        // the table's rows run over the picture's width, its columns over the height, both in raster order
        let side = c.grid_side;
        each_row(&mut x, d, pool, |k, row| {
            let r = plan.order[k] as usize;
            for (ty, wy) in taps(r / gh, gw, side) {
                for (tx, wx) in taps(r % gh, gh, side) {
                    let w = wy * wx;
                    if w != 0.0 {
                        let src = &self.pos[(ty * side + tx) * d..];
                        row.iter_mut().zip(src).for_each(|(a, b)| *a += w * b);
                    }
                }
            }
        });
        let mut out = vec![0f32; n * d];
        layer_norm_rows(&x, &self.ln_pre[0], &self.ln_pre[1], c.eps, &mut out, pool);
        out
    }

    /// The picture (its sides whole cells) as the text model's rows, `[tokens, text_hidden]`. `keep`: the tower stays
    /// on the card for the next picture.
    pub fn forward(&self, img: &RgbFrame, keep: bool) -> Result<Vec<f32>, String> {
        self.rows(img, keep, true)
    }

    /// [`Tower::forward`] with every product on the host, whatever card there is: what a check compares the card with.
    #[doc(hidden)]
    pub fn forward_host(&self, img: &RgbFrame) -> Result<Vec<f32>, String> {
        self.rows(img, false, false)
    }

    fn rows(&self, img: &RgbFrame, keep: bool, card: bool) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        if img.height == 0 || img.width == 0 || img.height % c.cell() != 0 || img.width % c.cell() != 0 {
            return Err("muse vision: the picture's sides are not whole cells".into());
        }
        let t0 = std::time::Instant::now();
        let plan = Plan::new(c, img.height / c.patch, img.width / c.patch);
        let x = self.embed(img, &plan);
        let t_in = t0.elapsed().as_secs_f64();
        let there = if card { self.on_device(&x, &plan, keep)? } else { None };
        let mut out = match there {
            Some(rows) => rows,
            None => self.on_host(x, &plan, card)?,
        };
        let eps = c.rms_eps;
        each_row(&mut out, c.text_hidden, self.pool.as_deref(), |_, row| {
            let ms = row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / row.len() as f64;
            let k = 1.0 / (ms + eps).sqrt();
            row.iter_mut().for_each(|v| *v = (*v as f64 * k) as f32);
        });
        if out.iter().any(|v| !v.is_finite()) {
            return Err("muse vision: the tower gave a value that is not finite".into());
        }
        if prof_on() {
            eprintln!("muse vision: {} patches, embedded in {t_in:.3} s, the whole tower {:.3} s", plan.order.len(), t0.elapsed().as_secs_f64());
        }
        Ok(out)
    }

    /// The blocks and the adapter on the card; None without a card that takes them (`CMF_MUSE_VISION_GPU=0`).
    fn on_device(&self, x: &[f32], plan: &Plan, keep: bool) -> Result<Option<Vec<f32>>, String> {
        if std::env::var("CMF_MUSE_VISION_GPU").as_deref() == Ok("0") || !crate::gpu::enabled_here() {
            return Ok(None);
        }
        let c = &self.cfg;
        let (d, inter) = (c.hidden, c.inter);
        let layers = self
            .small
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let m = |k: usize, rows, cols| self.half(&format!("vis.blocks.{i}.{}.weight", MATS[k]), rows, cols);
                Ok(crate::gpu::MuseVitLayer {
                    ln1: [&s[0], &s[1]],
                    qkv: m(0, 3 * d, d)?,
                    qkv_b: &s[2],
                    proj: m(1, d, d)?,
                    proj_b: &s[3],
                    ln2: [&s[4], &s[5]],
                    fc1: m(2, inter, d)?,
                    fc1_b: &s[6],
                    fc2: m(3, d, inter)?,
                    fc2_b: &s[7],
                    full: c.full[i],
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(crate::gpu::muse_vit(&crate::gpu::MuseVitArgs {
            key: self as *const Self as u64,
            keep,
            x,
            layers,
            bounds: &plan.bounds,
            cos: &plan.cos,
            sin: &plan.sin,
            cells: &plan.cells,
            ln_post: [&self.ln_post[0], &self.ln_post[1]],
            tail: [self.tail_mat(0)?.0, self.tail_mat(1)?.0, self.tail_mat(2)?.0],
            hidden: d,
            heads: c.heads,
            head_dim: c.head_dim,
            inter,
            adapter: c.adapter,
            text_hidden: c.text_hidden,
            eps: c.eps as f32,
            prof: prof_on(),
        }))
    }

    /// `y = x · Wᵀ` with an f16 matrix of the file, widened for the product alone. `card`: Apple's GPU may take it.
    #[allow(clippy::too_many_arguments)]
    fn mm(&self, w: &[u8], x: &[f32], n: usize, rows: usize, cols: usize, buf: &mut Vec<f32>, card: bool) -> Vec<f32> {
        let pool = self.pool.as_deref();
        buf.resize(rows * cols, 0.0);
        each_row(&mut buf[..], cols, pool, |r, row| crate::qtensor::f16_row_to_f32(&w[r * cols * 2..(r + 1) * cols * 2], row));
        let mut y = vec![0f32; n * rows];
        if !(card && crate::gpu::enabled_here() && crate::gpu::muse_vit_gemm(x, buf, &mut y, n, cols, rows)) {
            crate::fcd_ops::gemm_nt_host(x, buf, &mut y, n, cols, rows, pool);
        }
        y
    }

    /// The blocks and the adapter on the host, one block's matrices widened at a time.
    fn on_host(&self, mut x: Vec<f32>, plan: &Plan, card: bool) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let (n, d, nh, hd) = (plan.order.len(), c.hidden, c.heads, c.head_dim);
        let pool = self.pool.as_deref();
        let scale = (hd as f32).powf(-0.5);
        let mut buf = Vec::new();
        let mut xn = vec![0f32; n * d];
        let add = |x: &mut [f32], y: &[f32], b: &[f32]| {
            each_row(x, d, pool, |r, row| row.iter_mut().zip(&y[r * d..]).zip(b).for_each(|((a, v), b)| *a += v + b));
        };
        for (i, s) in self.small.iter().enumerate() {
            let m = |k: usize, rows, cols| self.half(&format!("vis.blocks.{i}.{}.weight", MATS[k]), rows, cols);
            layer_norm_rows(&x, &s[0], &s[1], c.eps, &mut xn, pool);
            let mut qkv = self.mm(m(0, 3 * d, d)?, &xn, n, 3 * d, d, &mut buf, card);
            each_row(&mut qkv, 3 * d, pool, |_, row| row.iter_mut().zip(&s[2]).for_each(|(a, b)| *a += b));
            let mut att = vec![0f32; n * d];
            let whole = [0, n];
            let bounds: &[usize] = if c.full[i] { &whole } else { &plan.bounds };
            for w in bounds.windows(2) {
                let (a, b) = (w[0], w[1]);
                let planes = split_heads(&qkv[a * 3 * d..b * 3 * d], &plan.cos[a * hd / 2..b * hd / 2], &plan.sin[a * hd / 2..b * hd / 2], nh, hd, pool);
                attend_host(&planes[0], &planes[1], &planes[2], nh, hd, b - a, scale, &mut att[a * d..b * d], pool);
            }
            let y = self.mm(m(1, d, d)?, &att, n, d, d, &mut buf, card);
            add(&mut x, &y, &s[3]);
            layer_norm_rows(&x, &s[4], &s[5], c.eps, &mut xn, pool);
            let mut ff = self.mm(m(2, c.inter, d)?, &xn, n, c.inter, d, &mut buf, card);
            each_row(&mut ff, c.inter, pool, |_, row| row.iter_mut().zip(&s[6]).for_each(|(a, b)| *a += b));
            gelu_rows(&mut ff, pool);
            let y = self.mm(m(3, d, c.inter)?, &ff, n, d, c.inter, &mut buf, card);
            add(&mut x, &y, &s[7]);
        }
        layer_norm_rows(&x, &self.ln_post[0], &self.ln_post[1], c.eps, &mut xn, pool);
        let m2 = c.merge * c.merge;
        let tokens = n / m2;
        let mut h = vec![0f32; n * d];
        each_row(&mut h, d * m2, pool, |t, row| {
            for (k, &at) in plan.cells[t * m2..(t + 1) * m2].iter().enumerate() {
                for (ch, v) in xn[at as usize * d..(at as usize + 1) * d].iter().enumerate() {
                    row[ch * m2 + k] = *v;
                }
            }
        });
        for k in 0..3 {
            let (w, rows, cols) = self.tail_mat(k)?;
            h = self.mm(w, &h, tokens, rows, cols, &mut buf, card);
            if k < 2 {
                gelu_rows(&mut h, pool);
            }
        }
        Ok(h)
    }
}

/// A run's q, k and v as head-major planes, `[heads][rows][head_dim]`, q and k rotated (split halves).
fn split_heads(qkv: &[f32], cos: &[f32], sin: &[f32], nh: usize, hd: usize, pool: Option<&Pool>) -> [Vec<f32>; 3] {
    let (d, half) = (nh * hd, hd / 2);
    let n = qkv.len() / (3 * d);
    [0usize, 1, 2].map(|part| {
        let mut plane = vec![0f32; n * d];
        each_row(&mut plane, hd, pool, |k, out| {
            let (h, r) = (k / n, k % n);
            let src = &qkv[r * 3 * d + part * d + h * hd..][..hd];
            if part == 2 {
                out.copy_from_slice(src);
                return;
            }
            for j in 0..half {
                let (c, s) = (cos[r * half + j], sin[r * half + j]);
                out[j] = src[j] * c - src[j + half] * s;
                out[j + half] = src[j + half] * c + src[j] * s;
            }
        });
        plane
    })
}

/// `f(row index, row)` over the `width`-wide rows of `x`, across the pool.
fn each_row(x: &mut [f32], width: usize, pool: Option<&Pool>, f: impl Fn(usize, &mut [f32]) + Sync) {
    let rows = x.len() / width.max(1);
    let p = SendMut::new(x.as_mut_ptr());
    let go = |lo: usize, hi: usize| {
        for r in lo..hi {
            // SAFETY: every worker owns whole rows of its own.
            f(r, unsafe { std::slice::from_raw_parts_mut(p.at(r * width), width) });
        }
    };
    match pool {
        Some(pool) => pool.run_rows(rows, &go),
        None => go(0, rows),
    }
}

fn prof_on() -> bool {
    std::env::var_os("CMF_MUSE_PROF").is_some()
}

/// Where a model's vision sidecar is: `CMF_MUSE_VISION` (empty or 0: none), else beside the model.
pub fn sidecar_path(model: &Path) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("CMF_MUSE_VISION") {
        let p = p.trim();
        return (!p.is_empty() && p != "0").then(|| PathBuf::from(p));
    }
    crate::nemochonk_vision::sidecar_beside(model)
}

/// The last pictures' rows by what made them: a chat sends its pictures again with every turn.
type Seen = VecDeque<((u64, u64, usize), Arc<Vec<f32>>)>;
/// Values the kept rows may hold (256 MB).
const SEEN_MAX: usize = 64 << 20;

/// An opened sidecar.
pub struct Vision {
    pub file: Arc<CmfModel>,
    pub cfg: Config,
    tower: Mutex<Option<Arc<Tower>>>,
    seen: Mutex<Seen>,
}

impl Vision {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = Arc::new(CmfModel::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
        let cfg = file
            .header
            .provenance
            .as_ref()
            .and_then(|p| p.get("muse_vision"))
            .ok_or_else(|| format!("{}: not a Muse Glimmer vision sidecar (`cortiq convert --vision-sidecar`)", path.display()))
            .and_then(Config::from_json)?;
        Ok(Vision { file, cfg, tower: Mutex::new(None), seen: Mutex::new(Seen::new()) })
    }

    pub fn tower(&self) -> Result<Arc<Tower>, String> {
        let mut g = self.tower.lock().unwrap();
        if let Some(t) = g.as_ref() {
            return Ok(t.clone());
        }
        let t = Arc::new(Tower::load(&self.file, &self.cfg)?);
        *g = Some(t.clone());
        Ok(t)
    }

    /// Whether the tower may stay on the card beside `model`: the model, its drafter, the tower and 2 GB for the
    /// K/V and the working buffers fit its budget (`CMF_MUSE_VISION_KEEP=0|1` decides otherwise).
    fn keeps(&self, model: &CmfModel) -> bool {
        match std::env::var("CMF_MUSE_VISION_KEEP").as_deref() {
            Ok("0") => return false,
            Ok("1") => return true,
            _ => {}
        }
        let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
        let need = size(&model.path) + size(&crate::dflash::sidecar_path(&model.path)) + size(&self.file.path);
        crate::gpu::vram_budget().saturating_sub(need) >= 2 << 30
    }
}

/// The vision sidecar of a Muse Glimmer file, opened once a path; None for another model or without a sidecar.
pub fn for_model(model: &CmfModel) -> Option<Arc<Vision>> {
    if model.header.arch.arch_name != ARCH {
        return None;
    }
    static OPEN: Mutex<Vec<(PathBuf, Option<Arc<Vision>>)>> = Mutex::new(Vec::new());
    let mut g = OPEN.lock().unwrap();
    if let Some((_, v)) = g.iter().find(|(p, _)| *p == model.path) {
        return v.clone();
    }
    let v = sidecar_path(&model.path).and_then(|p| match Vision::open(&p) {
        Ok(v) => {
            tracing::info!("muse vision: images on, the tower in {}", p.display());
            Some(Arc::new(v))
        }
        Err(e) => {
            tracing::warn!("muse vision: {e}; images off");
            None
        }
    });
    g.push((model.path.clone(), v.clone()));
    v
}

/// Whether `model` is a Muse Glimmer file with its vision sidecar beside it.
pub fn has_vision(model: &CmfModel) -> bool {
    for_model(model).is_some()
}

/// Whether any message carries an image part.
pub fn has_media(messages: &[Value]) -> Result<bool, String> {
    Ok(!images(messages)?.1.is_empty())
}

/// The messages with every picture as `{"type": "image"}`, and the pictures' sources in order.
fn images(messages: &[Value]) -> Result<(Vec<Value>, Vec<Value>), String> {
    crate::sensenova::normalize(messages).map_err(|e| e.replace("SenseNova-Loop", "Muse Glimmer"))
}

/// A prompt ready for the model: its ids and, with pictures, a row for every position.
pub struct Prepared {
    pub token_ids: Vec<u32>,
    pub rows: Option<Vec<f32>>,
}

/// The run's own ceiling on a picture's tokens, below the processor's 4096: `CMF_MUSE_IMAGE_MAX_PIXELS`.
fn run_ceiling() -> Option<usize> {
    std::env::var("CMF_MUSE_IMAGE_MAX_PIXELS").ok()?.trim().parse().ok()
}

/// Render `messages`, run each picture through the tower, write one `<|patch|>` a token between the image markers and
/// give every position its row. `image_max_pixels` lowers the picture's ceiling for this request.
pub fn prepare_for_pipeline(
    pipeline: &Pipeline,
    messages: &[Value],
    tools: Option<&[Value]>,
    thinking: Option<bool>,
    image_max_pixels: Option<usize>,
) -> Result<Prepared, String> {
    let model = pipeline.model.as_ref().ok_or("Muse Glimmer images need a pipeline over a file")?;
    let vision = for_model(model).ok_or("this Muse Glimmer file has no vision sidecar beside it (muse-glimmer-1.5-30b.vision.cmf)")?;
    let (messages, items) = images(messages)?;
    let tok = &pipeline.tokenizer;
    if items.is_empty() {
        return Ok(Prepared { token_ids: tok.try_apply_chat_template_json(&messages, tools, thinking)?, rows: None });
    }
    let text = tok.render_chat_json(&messages, tools, thinking).ok_or("Muse Glimmer: the chat template failed to render")?;
    let (c, h) = (&vision.cfg, pipeline.hidden_size);
    if c.text_hidden != h {
        return Err(format!("Muse Glimmer: the sidecar gives {} wide rows, the text model takes {h}", c.text_hidden));
    }
    if tok.encode(PAD) != [c.image_id] {
        return Err(format!("Muse Glimmer: {PAD} is not token {} in this tokenizer", c.image_id));
    }
    let cell = c.cell();
    let ceiling = [image_max_pixels, run_ceiling()].into_iter().flatten().map(|px| px / (cell * cell)).fold(c.max_tokens, usize::min).max(1);
    let dump = std::env::var_os("CMF_MUSE_VISION_DUMP").map(PathBuf::from);
    let mut expanded = String::with_capacity(text.len());
    let mut pictures: Vec<Arc<Vec<f32>>> = Vec::with_capacity(items.len());
    let mut rest = text.as_str();
    for source in &items {
        let at = rest.find(PAD).ok_or("Muse Glimmer: the template rendered fewer placeholders than images")?;
        expanded.push_str(&rest[..at]);
        rest = &rest[at + PAD.len()..];
        let rows = picture(&vision, model, source, ceiling, dump.as_deref().map(|d| (d, pictures.len())))?;
        expanded.push_str(START);
        expanded.push_str(&PAD.repeat(rows.len() / h));
        expanded.push_str(END);
        pictures.push(rows);
    }
    if rest.contains(PAD) {
        return Err("Muse Glimmer: the template rendered more placeholders than images".into());
    }
    expanded.push_str(rest);
    let ids = tok.with_bos(tok.encode(&expanded));
    let mut rows = Vec::with_capacity(ids.len() * h);
    let mut from = pictures.iter().flat_map(|p| p.chunks_exact(h));
    for &id in &ids {
        if id == c.image_id {
            rows.extend_from_slice(from.next().ok_or("Muse Glimmer: more image tokens than image rows")?);
        } else {
            rows.extend(pipeline.embed_id(id));
        }
    }
    if from.next().is_some() {
        return Err("Muse Glimmer: image rows without a token".into());
    }
    if let Some(dir) = dump {
        std::fs::write(dir.join("ids.json"), serde_json::json!(ids).to_string()).map_err(|e| format!("CMF_MUSE_VISION_DUMP: {e}"))?;
    }
    Ok(Prepared { token_ids: ids, rows: Some(rows) })
}

/// One picture's rows, from the kept ones when the same bytes came before.
fn picture(vision: &Vision, model: &CmfModel, source: &Value, ceiling: usize, dump: Option<(&Path, usize)>) -> Result<Arc<Vec<f32>>, String> {
    use std::hash::{BuildHasher, Hasher};
    static KEYS: std::sync::OnceLock<[std::hash::RandomState; 2]> = std::sync::OnceLock::new();
    let bytes = crate::media::load_image_bytes(source)?;
    let hash = |s: &std::hash::RandomState| {
        let mut h = s.build_hasher();
        h.write(&bytes);
        h.finish()
    };
    let [a, b] = KEYS.get_or_init(Default::default);
    let key = (hash(a), hash(b), ceiling);
    if let Some((_, rows)) = vision.seen.lock().unwrap().iter().find(|(k, _)| *k == key) {
        return Ok(rows.clone());
    }
    let t0 = std::time::Instant::now();
    let frame = crate::media::decode_rgb(&bytes)?;
    let cell = vision.cfg.cell();
    let (gh, gw) = choose_grid(frame.height, frame.width, cell, ceiling);
    let img = crate::egemma2_vision::resize_lanczos_aa(&frame, gh * cell, gw * cell);
    let t_pic = t0.elapsed().as_secs_f64();
    let rows = Arc::new(vision.tower()?.forward(&img, vision.keeps(model))?);
    if prof_on() {
        eprintln!(
            "muse vision: {}x{} as {}x{}, {} tokens: read and resized in {t_pic:.3} s, {:.3} s in all",
            frame.width,
            frame.height,
            gw * cell,
            gh * cell,
            gh * gw,
            t0.elapsed().as_secs_f64()
        );
    }
    // `CMF_MUSE_VISION_DUMP=<dir>`: each picture resized and its rows, for a check against the reference
    if let Some((dir, k)) = dump {
        let out: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("rows_{k}.f32")), out)
            .and_then(|()| std::fs::write(dir.join(format!("picture_{k}_{}x{}.rgb", img.height, img.width)), &img.data))
            .map_err(|e| format!("CMF_MUSE_VISION_DUMP: {e}"))?;
    }
    let mut seen = vision.seen.lock().unwrap();
    seen.push_back((key, rows.clone()));
    while seen.len() > 1 && seen.iter().map(|(_, r)| r.len()).sum::<usize>() > SEEN_MAX {
        seen.pop_front();
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of the reference's `smart_resize` (transformers, Python 3.9 and 3.12), a square's tie included.
    #[test]
    fn grid_is_the_references() {
        for (h, w, max, want) in [
            (1000, 1000, 4096, (36, 36)),
            (512, 512, 4096, (19, 19)),
            (300, 300, 4096, (10, 10)),
            (1080, 1920, 4096, (39, 69)),
            (1920, 1080, 4096, (69, 39)),
            (3024, 4032, 4096, (55, 73)),
            (20, 20, 4096, (1, 1)),
            (10, 900, 4096, (1, 33)),
            (1500, 1500, 1024, (32, 32)),
            (4000, 4000, 4096, (64, 64)),
        ] {
            assert_eq!(choose_grid(h, w, 28, max), want, "{h}x{w}");
        }
    }

    pub(crate) fn tiny() -> Config {
        Config {
            hidden: 32,
            heads: 2,
            head_dim: 16,
            inter: 64,
            full: vec![false, true],
            patch: 2,
            temporal: 2,
            merge: 2,
            grid_side: 4,
            eps: 1e-5,
            theta: 10000.0,
            adapter: 48,
            text_hidden: 40,
            rms_eps: 1e-5,
            max_tokens: 64,
            mean: [0.5; 3],
            std: [0.5; 3],
            rescale: 1.0 / 255.0,
            image_id: 7,
        }
    }

    #[test]
    fn windows_and_cells_cover_every_patch_once() {
        let c = tiny();
        let p = Plan::new(&c, 6, 10);
        // windows of 4x4, 4x4, 4x2 and the lower 2x4, 2x4, 2x2
        assert_eq!(p.bounds, [0, 16, 32, 40, 48, 56, 60]);
        let mut seen = p.order.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..60).collect::<Vec<u32>>());
        assert_eq!(&p.order[..6], [0, 1, 2, 3, 10, 11]);
        // the token at cell row 1, column 2: raster patches 24, 25, 34, 35
        let t = 5 + 2;
        assert_eq!(p.cells[t * 4..t * 4 + 4].iter().map(|&k| p.order[k as usize]).collect::<Vec<_>>(), [24, 25, 34, 35]);
        let mut cells = p.cells.clone();
        cells.sort_unstable();
        assert_eq!(cells, (0..60).collect::<Vec<u32>>());
    }

    #[test]
    fn a_tap_outside_the_table_weighs_nothing() {
        // eight cells over a table of four: the first centre lies at -0.25
        assert_eq!(taps(0, 8, 4), [(0, 0.0), (0, 0.75)]);
        assert_eq!(taps(7, 8, 4), [(3, 0.75), (0, 0.0)]);
        assert_eq!(taps(1, 4, 4), [(1, 1.0), (2, 0.0)]);
    }

    /// The rotation against its definition on one head, and the window's planes in their places.
    #[test]
    fn heads_are_rotated_by_halves() {
        let (nh, hd, n) = (2usize, 4usize, 3usize);
        let qkv: Vec<f32> = (0..n * 3 * nh * hd).map(|i| (i as f32 * 0.37).sin()).collect();
        let ang: Vec<f32> = (0..n * hd / 2).map(|i| i as f32 * 0.21).collect();
        let (cos, sin): (Vec<f32>, Vec<f32>) = ang.iter().map(|a| (a.cos(), a.sin())).unzip();
        let [q, _, v] = split_heads(&qkv, &cos, &sin, nh, hd, None);
        let (r, h) = (2usize, 1usize);
        let src = &qkv[r * 24 + h * hd..][..hd];
        let got = &q[(h * n + r) * hd..][..hd];
        for j in 0..2 {
            let a = ang[r * 2 + j];
            assert!((got[j] - (src[j] * a.cos() - src[j + 2] * a.sin())).abs() < 1e-6);
            assert!((got[j + 2] - (src[j + 2] * a.cos() + src[j] * a.sin())).abs() < 1e-6);
        }
        assert_eq!(&v[(h * n + r) * hd..][..hd], &qkv[r * 24 + 16 + h * hd..][..hd]);
    }
}
