//! Hy4-flash's pictures: the vision tower of the model's own file (`vit.*`).
//!
//! What the reference computes (`HYV4VLVisionModel`, `HYV4VLImageProcessor`): the picture stretched to whole 32x32 cells
//! within the processor's pixel bounds, 16x16 patches in raster order, a learned 128x128 place grid read bilinearly at
//! the picture's size, pre-LayerNorm blocks with bidirectional attention and an exact GELU, then an RMS norm, a 2x2
//! convolution, GELU and a projection to the text model's width. Every row of cells ends with the newline embedding, so
//! a picture of `h` x `w` cells is `h * (w + 1)` positions, all `<|hy_image_pad|>` for the tokenizer.

use crate::dit::{Proj, cmf_f32};
use crate::media::RgbFrame;
use crate::onevision2::{attend_host, gelu_rows, layer_norm_rows};
use crate::pool::Pool;
use cortiq_core::CmfModel;
use serde_json::Value;
use std::sync::Arc;

/// A projection with its bias.
struct Lin {
    w: Proj,
    b: Vec<f32>,
}

struct Block {
    norm1: (Vec<f32>, Vec<f32>),
    norm2: (Vec<f32>, Vec<f32>),
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    fc1: Lin,
    fc2: Lin,
}

/// The vision tower and the picture processor's settings.
pub struct Tower {
    patch_embed: Lin,
    /// The place grid, `[side * side, hidden]` (the file's first row, a class token's, left out).
    places: Vec<f32>,
    side: usize,
    blocks: Vec<Block>,
    norm: Vec<f32>,
    merge: Lin,
    lift: Lin,
    newline: Vec<f32>,
    hidden: usize,
    heads: usize,
    /// The text model's width.
    pub out: usize,
    eps: f64,
    pub patch: usize,
    pub cells: usize,
    mean: [f32; 3],
    std: [f32; 3],
    /// The fewest and the most pixels of a picture.
    pixels: (usize, usize),
    /// The marks before a picture, of its rows and after it.
    pub ids: [u32; 3],
    pool: Option<Arc<Pool>>,
}

/// Whether `model` is a Hy4-flash file with its vision tower.
pub fn has_vision(model: &CmfModel) -> bool {
    model.header.arch.arch_name == crate::hy4::ARCH_NAME && model.tensor("vit.perceive.proj.2.weight").is_some()
}

/// The size (height, width) a picture is stretched to, in whole `cell`s.
pub fn canvas(h: usize, w: usize, cell: usize, fewest: usize, most: usize) -> (usize, usize) {
    let (hf, wf, c) = (h as f64, w as f64, cell as f64);
    let near = |v: f64| (v / c).round_ties_even() as usize * cell;
    let (ch, cw) = (near(hf), near(wf));
    if ch * cw > most {
        let beta = (hf * wf / most as f64).sqrt();
        let down = |v: f64| ((v / beta / c).floor() as usize * cell).max(cell);
        return (down(hf), down(wf));
    }
    if ch * cw < fewest {
        let beta = (fewest as f64 / (hf * wf)).sqrt();
        let up = |v: f64| (v * beta / c).ceil() as usize * cell;
        return (up(hf), up(wf));
    }
    (ch, cw)
}

/// The two grid lines a patch reads along one axis and the second's weight (`F.interpolate`, bilinear, with the scale
/// `(n + 0.1) / side` given).
fn taps(i: usize, n: usize, side: usize) -> (usize, usize, f32) {
    let scale = (n as f64 + 0.1) / side as f64;
    let at = ((i as f64 + 0.5) / scale - 0.5).clamp(0.0, (side - 1) as f64);
    let lo = at.floor() as usize;
    (lo, (lo + 1).min(side - 1), (at - lo as f64) as f32)
}

impl Tower {
    pub fn load(model: &CmfModel) -> Result<Self, String> {
        let p = model.header.provenance.as_ref().and_then(|p| p.get("hy4_flash")).ok_or("hy_v4_flash: no settings in the header")?;
        let vc = &p["vision_config"];
        let dim = |k: &str| vc[k].as_u64().map(|v| v as usize).ok_or_else(|| format!("hy_v4_flash vision_config: {k}"));
        let vec = |name: &str| cmf_f32(model, &format!("vit.{name}"));
        let lin = |name: &str| -> Result<Lin, String> {
            let e = model.tensor(&format!("vit.{name}.weight")).ok_or_else(|| format!("missing tensor vit.{name}.weight"))?;
            let cols = e.shape.iter().skip(1).product();
            Ok(Lin { w: Proj::f32(vec(&format!("{name}.weight"))?, cols), b: vec(&format!("{name}.bias"))? })
        };
        let pair = |name: String| -> Result<_, String> { Ok((vec(&format!("{name}.weight"))?, vec(&format!("{name}.bias"))?)) };
        let blocks = (0..dim("num_hidden_layers")?)
            .map(|i| {
                let at = |k: &str| format!("layers.{i}.{k}");
                Ok(Block {
                    norm1: pair(at("input_layernorm"))?,
                    norm2: pair(at("post_attention_layernorm"))?,
                    q: lin(&at("self_attn.q_proj"))?,
                    k: lin(&at("self_attn.k_proj"))?,
                    v: lin(&at("self_attn.v_proj"))?,
                    o: lin(&at("self_attn.o_proj"))?,
                    fc1: lin(&at("mlp.dense_h_to_4h"))?,
                    fc2: lin(&at("mlp.dense_4h_to_h"))?,
                })
            })
            .collect::<Result<_, String>>()?;
        let (hidden, patch) = (dim("hidden_size")?, dim("patch_size")?);
        let side = dim("max_image_size")? / patch;
        let mut places = vec("embeddings.position_embedding.weight")?;
        if places.len() != (side * side + 1) * hidden {
            return Err(format!("hy_v4_flash: a place grid of {} values, {side}x{side} expected", places.len()));
        }
        places.drain(..hidden);
        let ip = p.pointer("/processor/image_processor").cloned().unwrap_or(Value::Null);
        let tri = |k: &str| [0, 1, 2].map(|i| ip[k][i].as_f64().map_or(0.5, |v| v as f32));
        let count = |k: &str, d: usize| ip["size"][k].as_u64().map_or(d, |v| v as usize);
        let id = |k: &str, d: u32| p[k].as_u64().map_or(d, |v| v as u32);
        Ok(Self {
            patch_embed: lin("embeddings.patch_embedding")?,
            places,
            side,
            blocks,
            norm: vec("perceive.norm.weight")?,
            merge: lin("perceive.proj.0")?,
            lift: lin("perceive.proj.2")?,
            newline: vec("perceive.image_newline")?,
            hidden,
            heads: dim("num_attention_heads")?,
            out: dim("out_hidden_size")?,
            eps: vc["rms_norm_eps"].as_f64().unwrap_or(1e-5),
            patch,
            cells: dim("spatial_merge_size")?,
            mean: tri("image_mean"),
            std: tri("image_std"),
            pixels: (count("shortest_edge", 4096), count("longest_edge", 4_194_304)),
            ids: [id("image_start_token_id", 120118), id("image_token_id", 120120), id("image_end_token_id", 120119)],
            pool: Pool::from_env(),
        })
    }

    fn mm(&self, l: &Lin, x: &[f32]) -> Vec<f32> {
        let (rows, cols) = (l.w.rows(), l.w.cols());
        let n = x.len() / cols;
        let mut y = vec![0f32; n * rows];
        let on_card = match &l.w {
            Proj::F32 { w, .. } => crate::gpu::enabled_here() && crate::gpu::vision_gemm_nt(x, w, &mut y, n, cols, rows),
            _ => false,
        };
        if !on_card {
            l.w.matmat(x, n, &mut y, self.pool.as_deref());
        }
        for row in y.chunks_exact_mut(rows) {
            row.iter_mut().zip(&l.b).for_each(|(v, b)| *v += b);
        }
        y
    }

    fn attend(&self, b: &Block, x: &[f32]) -> Vec<f32> {
        let (d, nh) = (self.hidden, self.heads);
        let (n, hd) = (x.len() / d, d / nh);
        // rows of all heads to a head's rows
        let turned = |y: Vec<f32>| {
            let mut t = vec![0f32; y.len()];
            for (h, t) in t.chunks_exact_mut(n * hd).enumerate() {
                for (row, src) in t.chunks_exact_mut(hd).zip(y.chunks_exact(d)) {
                    row.copy_from_slice(&src[h * hd..(h + 1) * hd]);
                }
            }
            t
        };
        let [q, k, v] = [&b.q, &b.k, &b.v].map(|l| turned(self.mm(l, x)));
        let scale = (hd as f32).sqrt().recip();
        let mut out = vec![0f32; n * d];
        if !(crate::gpu::enabled_here() && n >= 64 && crate::gpu::dit_attention(&q, &k, &v, nh, nh, n, hd, scale, &mut out)) {
            attend_host(&q, &k, &v, nh, hd, n, scale, &mut out, self.pool.as_deref());
        }
        self.mm(&b.o, &out)
    }

    /// The rows of one picture of `gh` x `gw` patches: `[gh / 2 * (gw / 2 + 1), out]`.
    pub fn forward(&self, patches: &[f32], gh: usize, gw: usize) -> Vec<f32> {
        let (d, m, pool) = (self.hidden, self.cells, self.pool.as_deref());
        let mut x = self.mm(&self.patch_embed, patches);
        for y in 0..gh {
            let (y0, y1, fy) = taps(y, gh, self.side);
            for c in 0..gw {
                let (x0, x1, fx) = taps(c, gw, self.side);
                let at = |y: usize, x: usize| &self.places[(y * self.side + x) * d..][..d];
                let (a, b, e, f) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
                for (i, v) in x[(y * gw + c) * d..][..d].iter_mut().enumerate() {
                    *v += (a[i] * (1.0 - fx) + b[i] * fx) * (1.0 - fy) + (e[i] * (1.0 - fx) + f[i] * fx) * fy;
                }
            }
        }
        let mut normed = vec![0f32; x.len()];
        let add = |x: &mut [f32], y: &[f32]| x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
        for (i, b) in self.blocks.iter().enumerate() {
            // the experts fill the card: the tower's weights pass through the little room they leave, four blocks at a time
            if i > 0 && i % 4 == 0 {
                crate::gpu::vision_release();
            }
            layer_norm_rows(&x, &b.norm1.0, &b.norm1.1, self.eps, &mut normed, pool);
            let y = self.attend(b, &normed);
            add(&mut x, &y);
            layer_norm_rows(&x, &b.norm2.0, &b.norm2.1, self.eps, &mut normed, pool);
            let mut y = self.mm(&b.fc1, &normed);
            gelu_rows(&mut y, pool);
            let y = self.mm(&b.fc2, &y);
            add(&mut x, &y);
        }
        crate::flito::rms_rows(&mut x, d, &self.norm, self.eps as f32, pool);
        // a cell as the convolution's weights lie: a channel's four patches side by side
        let (ch, cw, area) = (gh / m, gw / m, m * m);
        let mut cells = vec![0f32; ch * cw * d * area];
        for (at, dst) in cells.chunks_exact_mut(d * area).enumerate() {
            let (y, c) = (at / cw * m, at % cw * m);
            for i in 0..area {
                let src = &x[((y + i / m) * gw + c + i % m) * d..][..d];
                for (k, &v) in src.iter().enumerate() {
                    dst[k * area + i] = v;
                }
            }
        }
        let mut y = self.mm(&self.merge, &cells);
        gelu_rows(&mut y, pool);
        let y = self.mm(&self.lift, &y);
        let mut out = Vec::with_capacity(ch * (cw + 1) * self.out);
        for row in y.chunks_exact(cw * self.out) {
            out.extend_from_slice(row);
            out.extend_from_slice(&self.newline);
        }
        out
    }

    /// A picture as the tower takes it: its patches and how many down and across. `most` caps its pixels.
    pub fn patches(&self, img: &RgbFrame, most: usize) -> Result<(Vec<f32>, usize, usize), String> {
        let (p, cell) = (self.patch, self.patch * self.cells);
        let (long, short) = (img.height.max(img.width), img.height.min(img.width).max(1));
        if long > 200 * short {
            return Err(format!("a picture of {}x{}: its sides differ more than 200 times", img.width, img.height));
        }
        let (h, w) = canvas(img.height, img.width, cell, self.pixels.0, most.clamp(self.pixels.0.max(cell * cell), self.pixels.1));
        let scaled = if (h, w) == (img.height, img.width) { img.clone() } else { crate::egemma2_vision::resize_bicubic_aa(img, h, w) };
        let tab: [[f32; 256]; 3] = [0, 1, 2].map(|c| std::array::from_fn(|v| (v as f32 / 255.0 - self.mean[c]) / self.std[c]));
        let (gh, gw) = (h / p, w / p);
        let mut out = Vec::with_capacity(gh * gw * 3 * p * p);
        for y in 0..gh {
            for x in 0..gw {
                for (c, tab) in tab.iter().enumerate() {
                    for row in y * p..(y + 1) * p {
                        out.extend((x * p..(x + 1) * p).map(|col| tab[scaled.data[(row * w + col) * 3 + c] as usize]));
                    }
                }
            }
        }
        Ok((out, gh, gw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_canvas_is_the_processors() {
        // `smart_resize(h, w, factor=32, min_pixels=4096, max_pixels=4194304)`
        for (h, w, want) in [
            (480, 640, (480, 640)),
            (1080, 1920, (1088, 1920)),
            (4000, 3000, (2336, 1760)),
            (20, 30, (64, 96)),
            (16, 400, (32, 320)),
            (48, 80, (64, 64)),
            (3000, 40, (3008, 32)),
        ] {
            assert_eq!(canvas(h, w, 32, 4096, 4_194_304), want, "{h}x{w}");
        }
    }

    #[test]
    fn places_are_read_at_the_pictures_size() {
        // the whole grid: `(128 + 0.1) / 128` moves the samples by a hair, the ends stay on the grid
        let (lo, hi, f) = taps(0, 128, 128);
        assert_eq!((lo, hi), (0, 1));
        assert!(f.abs() < 1e-3);
        let (lo, _, f) = taps(64, 128, 128);
        assert!((lo as f32 + f - 63.95).abs() < 0.01, "{lo} {f}");
        // half the grid: between the second and the third line
        let (lo, hi, f) = taps(1, 64, 128);
        assert_eq!((lo, hi), (2, 3));
        assert!((f - 0.495).abs() < 0.01, "{f}");
    }
}
