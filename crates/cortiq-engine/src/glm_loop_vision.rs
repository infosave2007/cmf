//! GLM-5.4's pictures: the vision tower of the model's own file and a prompt's picture rows.
//!
//! The tower (`vision.*`): 14x14 patches of two equal frames, blocks of RMS norm, attention with normed queries and
//! keys under a two-axis rotary, and SwiGLU; every 2x2 group of patches becomes one row of the text model's width by a
//! 2x2 convolution and the merger. A picture is `<|begin_of_image|>`, one `<|image|>` a row and `<|end_of_image|>`; its
//! rows sit at (t, t + y, t + x) for the rotary, the text after it goes on from the largest position so far.
//!
//! Pixels as `Glm5NextImageProcessor`: the picture keeps its shape, scaled down only when it is over the token budget,
//! on a black canvas of whole 28x28 cells. The budget is `CMF_GLM_IMAGE_TOKENS` (2048), at most the processor's 8000.

use crate::dit::{Proj, cmf_f32};
use crate::glm_loop::Media;
use crate::media::RgbFrame;
use crate::pool::Pool;
use cortiq_core::CmfModel;
use serde_json::Value;
use std::sync::{Arc, Mutex};

const PLACE: &str = "\u{E000}__GLM_IMG__\u{E000}";

struct Rows(*mut f32);
unsafe impl Send for Rows {}
unsafe impl Sync for Rows {}
impl Rows {
    /// # Safety
    /// The rows of different threads must not overlap.
    #[allow(clippy::mut_from_ref)]
    unsafe fn at(&self, off: usize, len: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}

fn each_row(pool: Option<&Pool>, n: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    match pool {
        Some(p) => p.run_rows(n, f),
        None => f(0, n),
    }
}

/// A projection with its bias.
struct Lin {
    w: Proj,
    b: Option<Vec<f32>>,
}

struct Block {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    qkv: Lin,
    proj: Lin,
    gate: Lin,
    up: Lin,
    down: Lin,
}

/// The vision tower and the picture processor's settings.
pub struct Tower {
    patch_embed: Lin,
    blocks: Vec<Block>,
    post_norm: Vec<f32>,
    downsample: Lin,
    merge_in: Lin,
    merge_norm: (Vec<f32>, Vec<f32>),
    merge_gate: Lin,
    merge_up: Lin,
    merge_down: Lin,
    hidden: usize,
    heads: usize,
    /// The text model's width.
    pub out: usize,
    eps: f32,
    invf: Vec<f32>,
    patch: usize,
    merge: usize,
    frames: usize,
    mean: [f32; 3],
    std: [f32; 3],
    /// The fewest and the most rows of a picture.
    tokens: (usize, usize),
    /// `<|begin_of_image|>`, `<|image|>`, `<|end_of_image|>`.
    ids: [u32; 3],
    pool: Option<Arc<Pool>>,
}

/// Whether `model` is a GLM-5.4, a Hy4-flash or a Ling-3.3-flash file with its vision tower.
pub fn has_vision(model: &CmfModel) -> bool {
    crate::hy4_vision::has_vision(model)
        || crate::ling3_vision::has_vision(model)
        || model.header.arch.arch_name == "glm_loop" && model.tensor("vision.patch_embed.proj.weight").is_some()
}

/// The rows a picture may take: `var`, `most` unless set.
fn budget(var: &str, most: usize) -> usize {
    std::env::var(var).ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v >= 16).unwrap_or(most)
}

/// The canvas (height, width) of a picture, whole `cell`s within `fewest..=most` of them.
pub fn canvas(h: usize, w: usize, cell: usize, fewest: usize, most: usize) -> (usize, usize) {
    let up = |v: usize| v.div_ceil(cell) * cell;
    let area = cell * cell;
    let (mut ch, mut cw) = (up(h), up(w));
    if ch * cw < fewest * area {
        let s = ((fewest * area) as f64 / (h * w) as f64).sqrt();
        ch = up(((h as f64 * s).ceil() as usize).max(1));
        cw = up(((w as f64 * s).ceil() as usize).max(1));
    }
    if ch * cw > most * area {
        let (mut lo, mut hi) = (1, h);
        (ch, cw) = (cell, cell);
        while lo <= hi {
            let mid = (lo + hi) / 2;
            let (a, b) = (up(mid), up(((w * mid) as f64 / h as f64).floor().max(1.0) as usize));
            if a * b <= most * area {
                (ch, cw) = (a, b);
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
    }
    (ch, cw)
}

/// The picture at its scale in the upper left corner of its canvas, black elsewhere.
fn on_canvas(img: &RgbFrame, ch: usize, cw: usize, small: bool) -> RgbFrame {
    let (h, w) = (img.height, img.width);
    let mut s = (ch as f64 / h as f64).min(cw as f64 / w as f64);
    if !small {
        s = s.min(1.0);
    }
    let nh = ((h as f64 * s).floor() as usize).min(ch).max(1);
    let nw = ((w as f64 * s).floor() as usize).min(cw).max(1);
    let scaled = if (nh, nw) == (h, w) { img.clone() } else { crate::egemma2_vision::resize_bicubic_aa(img, nh, nw) };
    let mut data = vec![0u8; ch * cw * 3];
    for (dst, src) in data.chunks_exact_mut(cw * 3).zip(scaled.data.chunks_exact(nw * 3)) {
        dst[..nw * 3].copy_from_slice(src);
    }
    RgbFrame { width: cw, height: ch, data }
}

/// (temporal, height, width) of every position of a prompt of `n`; a picture is (first position, rows down, across).
pub fn places(n: usize, pictures: &[(usize, usize, usize)]) -> Vec<[i32; 3]> {
    let mut out = Vec::with_capacity(n);
    let mut next = 0i32;
    for &(first, gh, gw) in pictures {
        while out.len() < first {
            out.push([next; 3]);
            next += 1;
        }
        for y in 0..gh as i32 {
            for x in 0..gw as i32 {
                out.push([next, next + y, next + x]);
            }
        }
        next += gh.max(gw) as i32;
    }
    while out.len() < n {
        out.push([next; 3]);
        next += 1;
    }
    out
}

impl Tower {
    pub fn load(model: &CmfModel) -> Result<Self, String> {
        let p = model.header.provenance.as_ref().and_then(|p| p.get("glm_loop")).ok_or("glm_loop: no settings in the header")?;
        let vc = &p["vision_config"];
        let dim = |k: &str| vc[k].as_u64().map(|v| v as usize).ok_or_else(|| format!("glm_loop vision_config: {k}"));
        if vc["swiglu_limit"].as_f64().is_some_and(|v| v > 0.0) {
            return Err("glm_loop vision_config: swiglu_limit is not supported".into());
        }
        let vec = |name: String| cmf_f32(model, &format!("vision.{name}"));
        let lin = |name: String| -> Result<Lin, String> {
            let e = model.tensor(&format!("vision.{name}.weight")).ok_or_else(|| format!("missing tensor vision.{name}.weight"))?;
            let cols = e.shape.iter().skip(1).product();
            let b = format!("{name}.bias");
            let b = model.tensor(&format!("vision.{b}")).is_some().then(|| vec(b)).transpose()?;
            Ok(Lin { w: Proj::f32(vec(format!("{name}.weight"))?, cols), b })
        };
        let blocks = (0..dim("depth")?)
            .map(|i| {
                let at = |k: &str| format!("blocks.{i}.{k}");
                Ok(Block {
                    norm1: vec(at("norm1.weight"))?,
                    norm2: vec(at("norm2.weight"))?,
                    q_norm: vec(at("attn.q_norm.weight"))?,
                    k_norm: vec(at("attn.k_norm.weight"))?,
                    qkv: lin(at("attn.qkv"))?,
                    proj: lin(at("attn.proj"))?,
                    gate: lin(at("mlp.gate_proj"))?,
                    up: lin(at("mlp.up_proj"))?,
                    down: lin(at("mlp.down_proj"))?,
                })
            })
            .collect::<Result<_, String>>()?;
        let (hidden, heads) = (dim("hidden_size")?, dim("num_heads")?);
        let axis = hidden / heads / 2;
        let theta = vc["rope_parameters"]["rope_theta"].as_f64().unwrap_or(10000.0);
        let ip = p.pointer("/processor/image_processor").cloned().unwrap_or(Value::Null);
        let tri = |k: &str, d: [f32; 3]| [0, 1, 2].map(|i| ip[k][i].as_f64().map_or(d[i], |v| v as f32));
        let count = |k: &str, d: usize| ip[k].as_u64().map_or(d, |v| v as usize);
        let id = |k: &str, d: u32| p[k].as_u64().map_or(d, |v| v as u32);
        Ok(Self {
            patch_embed: lin("patch_embed.proj".into())?,
            blocks,
            post_norm: vec("post_layernorm.weight".into())?,
            downsample: lin("downsample".into())?,
            merge_in: lin("merger.proj".into())?,
            merge_norm: (vec("merger.post_projection_norm.weight".into())?, vec("merger.post_projection_norm.bias".into())?),
            merge_gate: lin("merger.gate_proj".into())?,
            merge_up: lin("merger.up_proj".into())?,
            merge_down: lin("merger.down_proj".into())?,
            hidden,
            heads,
            out: dim("out_hidden_size")?,
            eps: vc["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            invf: (0..axis / 2).map(|i| (1.0 / theta.powf((2 * i) as f64 / axis as f64)) as f32).collect(),
            patch: dim("patch_size")?,
            merge: dim("spatial_merge_size")?,
            frames: dim("temporal_patch_size")?,
            mean: tri("image_mean", [0.48145466, 0.4578275, 0.40821073]),
            std: tri("image_std", [0.26862954, 0.261_302_6, 0.275_777_1]),
            tokens: (count("min_image_tokens", 16), count("max_image_tokens", 8000)),
            ids: [id("image_start_token_id", 154830), id("image_token_id", 154854), id("image_end_token_id", 154831)],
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
        if let Some(b) = &l.b {
            for row in y.chunks_exact_mut(rows) {
                row.iter_mut().zip(b).for_each(|(v, b)| *v += b);
            }
        }
        y
    }

    fn swiglu(&self, gate: &Lin, up: &Lin, down: &Lin, x: &[f32]) -> Vec<f32> {
        let (mut g, u) = (self.mm(gate, x), self.mm(up, x));
        for (g, u) in g.iter_mut().zip(&u) {
            *g = *g / (1.0 + (-*g).exp()) * u;
        }
        self.mm(down, &g)
    }

    /// The attention of one picture; `turn` holds the cos and sin of `hd / 2` angles a patch.
    fn attend(&self, b: &Block, x: &[f32], turn: &[(f32, f32)]) -> Vec<f32> {
        let (d, nh) = (self.hidden, self.heads);
        let (n, hd) = (x.len() / d, d / nh);
        let half = hd / 2;
        let pool = self.pool.as_deref();
        let qkv = self.mm(&b.qkv, x);
        let [mut q, mut k, mut v] = [0; 3].map(|_| vec![0f32; nh * n * hd]);
        let (qp, kp, vp) = (Rows(q.as_mut_ptr()), Rows(k.as_mut_ptr()), Rows(v.as_mut_ptr()));
        each_row(pool, nh, &|lo, hi| {
            let mut normed = vec![0f32; hd];
            for h in lo..hi {
                // SAFETY: every head has its own rows.
                let [qh, kh, vh] = [&qp, &kp, &vp].map(|p| unsafe { p.at(h * n * hd, n * hd) });
                for p in 0..n {
                    let part = |i: usize| &qkv[(3 * p + i) * d + h * hd..][..hd];
                    for (i, norm, dst) in [(0, &b.q_norm, &mut *qh), (1, &b.k_norm, &mut *kh)] {
                        normed.copy_from_slice(part(i));
                        crate::flito::rms_rows(&mut normed, hd, norm, self.eps, None);
                        let dst = &mut dst[p * hd..(p + 1) * hd];
                        for (j, &(c, s)) in turn[p * half..(p + 1) * half].iter().enumerate() {
                            dst[j] = normed[j] * c - normed[j + half] * s;
                            dst[j + half] = normed[j + half] * c + normed[j] * s;
                        }
                    }
                    vh[p * hd..(p + 1) * hd].copy_from_slice(part(2));
                }
            }
        });
        let scale = (hd as f32).sqrt().recip();
        let mut out = vec![0f32; n * d];
        if crate::gpu::enabled_here() && n >= 64 && crate::gpu::dit_attention(&q, &k, &v, nh, nh, n, hd, scale, &mut out) {
            return self.mm(&b.proj, &out);
        }
        q.iter_mut().for_each(|v| *v *= scale);
        let (mut scores, mut turned, mut got) = (vec![0f32; n * n], vec![0f32; hd * n], vec![0f32; n * hd]);
        for h in 0..nh {
            let of = |t: &'_ [f32]| h * n * hd..h * n * hd + t.len() / nh;
            crate::fcd_ops::gemm_nt(&q[of(&q)], &k[of(&k)], &mut scores, n, hd, n, pool);
            let sp = Rows(scores.as_mut_ptr());
            each_row(pool, n, &|lo, hi| {
                for r in lo..hi {
                    // SAFETY: disjoint rows.
                    let row = unsafe { sp.at(r * n, n) };
                    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    row.iter_mut().for_each(|v| *v = (*v - top).exp());
                    let sum = row.iter().sum::<f32>().recip();
                    row.iter_mut().for_each(|v| *v *= sum);
                }
            });
            for (p, row) in v[of(&v)].chunks_exact(hd).enumerate() {
                for (j, &x) in row.iter().enumerate() {
                    turned[j * n + p] = x;
                }
            }
            crate::fcd_ops::gemm_nt(&scores, &turned, &mut got, n, n, hd, pool);
            for (dst, src) in out.chunks_exact_mut(d).zip(got.chunks_exact(hd)) {
                dst[h * hd..(h + 1) * hd].copy_from_slice(src);
            }
        }
        self.mm(&b.proj, &out)
    }

    /// The rows of one picture of `gh` x `gw` patches, which come in 2x2 groups: `[gh * gw / 4, out]`.
    pub fn forward(&self, patches: &[f32], gh: usize, gw: usize) -> Vec<f32> {
        let (d, m, pool) = (self.hidden, self.merge, self.pool.as_deref());
        let mut turn = Vec::with_capacity(gh * gw * d / self.heads / 2);
        for by in 0..gh / m {
            for bx in 0..gw / m {
                for (y, x) in (0..m * m).map(|i| (by * m + i / m, bx * m + i % m)) {
                    for at in [y, x] {
                        turn.extend(self.invf.iter().map(|f| at as f32 * f).map(|a| (a.cos(), a.sin())));
                    }
                }
            }
        }
        let add = |x: &mut [f32], y: &[f32]| x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
        let normed = |x: &[f32], w: &[f32]| {
            let mut y = x.to_vec();
            crate::flito::rms_rows(&mut y, d, w, self.eps, pool);
            y
        };
        let mut x = self.mm(&self.patch_embed, patches);
        for (i, b) in self.blocks.iter().enumerate() {
            // the experts fill the card: the tower's weights pass through the little room they leave, four blocks at a time
            if i > 0 && i % 4 == 0 {
                crate::gpu::vision_release();
            }
            let y = self.attend(b, &normed(&x, &b.norm1), &turn);
            add(&mut x, &y);
            let y = self.swiglu(&b.gate, &b.up, &b.down, &normed(&x, &b.norm2));
            add(&mut x, &y);
        }
        let x = normed(&x, &self.post_norm);
        // a group as the convolution's weights lie: a channel's four patches side by side
        let cells = m * m;
        let mut groups = vec![0f32; x.len()];
        for (dst, src) in groups.chunks_exact_mut(d * cells).zip(x.chunks_exact(d * cells)) {
            for (i, row) in src.chunks_exact(d).enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    dst[c * cells + i] = v;
                }
            }
        }
        let mut y = self.mm(&self.merge_in, &self.mm(&self.downsample, &groups));
        let (w, b) = &self.merge_norm;
        for row in y.chunks_exact_mut(self.out) {
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / row.len() as f64;
            let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / row.len() as f64;
            let inv = (var + self.eps as f64).sqrt().recip();
            for ((v, w), b) in row.iter_mut().zip(w).zip(b) {
                *v = crate::qwen3vis::gelu_exact(((*v as f64 - mean) * inv) as f32 * w + b);
            }
        }
        self.swiglu(&self.merge_gate, &self.merge_up, &self.merge_down, &y)
    }

    /// A picture as the tower takes it: its patches and how many down and across. `most` caps its rows.
    pub fn patches(&self, img: &RgbFrame, most: usize) -> (Vec<f32>, usize, usize) {
        let (p, m) = (self.patch, self.merge);
        let cell = p * m;
        let fewest = self.tokens.0;
        let (ch, cw) = canvas(img.height, img.width, cell, fewest, most.clamp(fewest, self.tokens.1));
        let img = on_canvas(img, ch, cw, img.height * img.width < fewest * cell * cell);
        let tab: [[f32; 256]; 3] = [0, 1, 2].map(|c| std::array::from_fn(|v| (v as f32 / 255.0 - self.mean[c]) / self.std[c]));
        let (gh, gw) = (ch / p, cw / p);
        let mut out = Vec::with_capacity(gh * gw * 3 * self.frames * p * p);
        for by in 0..gh / m {
            for bx in 0..gw / m {
                for (y, x) in (0..m * m).map(|i| (by * m + i / m, bx * m + i % m)) {
                    for (c, tab) in tab.iter().enumerate() {
                        for _ in 0..self.frames {
                            for row in y * p..(y + 1) * p {
                                out.extend((x * p..(x + 1) * p).map(|col| tab[img.data[(row * cw + col) * 3 + c] as usize]));
                            }
                        }
                    }
                }
            }
        }
        (out, gh, gw)
    }
}

/// The tower of a family.
enum Eyes {
    Glm(Tower),
    Hy4(crate::hy4_vision::Tower),
    Ling(crate::ling3_vision::Tower),
}

impl Eyes {
    /// The width of its rows, the marks before a picture, of its rows and after it, and the family's name.
    fn marks(&self) -> (usize, [u32; 3], &'static str) {
        match self {
            Eyes::Glm(t) => (t.out, t.ids, "GLM-5.4"),
            Eyes::Hy4(t) => (t.out, t.ids, "Hy4-flash"),
            Eyes::Ling(t) => (t.out, t.ids, "Ling-3.3-flash"),
        }
    }

    /// A picture's rows and how many down and across.
    fn look(&self, img: &RgbFrame, max_pixels: Option<usize>) -> Result<(Vec<f32>, usize, usize), String> {
        match self {
            Eyes::Glm(t) => {
                let cell = t.patch * t.merge;
                let most = max_pixels.map_or(usize::MAX, |p| p / (cell * cell)).min(budget("CMF_GLM_IMAGE_TOKENS", 2048));
                let (patches, gh, gw) = t.patches(img, most);
                Ok((t.forward(&patches, gh, gw), gh / t.merge, gw / t.merge))
            }
            Eyes::Hy4(t) => {
                let cell = t.patch * t.cells;
                let most = budget("CMF_HY4_IMAGE_TOKENS", 4096).saturating_mul(cell * cell);
                let (patches, gh, gw) = t.patches(img, most.min(max_pixels.unwrap_or(usize::MAX)))?;
                // a row of cells ends with the newline
                Ok((t.forward(&patches, gh, gw), gh / t.cells, gw / t.cells + 1))
            }
            Eyes::Ling(t) => {
                let most = budget("CMF_LING_IMAGE_TOKENS", 2048).saturating_mul(t.cell());
                let (patches, gh, gw) = t.patches(img, most.min(max_pixels.unwrap_or(usize::MAX)))?;
                Ok(t.forward(&patches, gh, gw))
            }
        }
    }
}

/// The tower of `model`, kept for the next request.
fn tower_of(model: &Arc<CmfModel>) -> Result<Arc<Eyes>, String> {
    static LAST: Mutex<Option<(u64, Arc<Eyes>)>> = Mutex::new(None);
    let mut g = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, t)) = g.as_ref().filter(|(k, _)| *k == model.uid()) {
        return Ok(t.clone());
    }
    let t0 = std::time::Instant::now();
    let t = Arc::new(if crate::hy4_vision::has_vision(model) {
        Eyes::Hy4(crate::hy4_vision::Tower::load(model)?)
    } else if crate::ling3_vision::has_vision(model) {
        Eyes::Ling(crate::ling3_vision::Tower::load(model)?)
    } else {
        Eyes::Glm(Tower::load(model)?)
    });
    tracing::info!("{} vision: tower loaded in {:.2} s", t.marks().2, t0.elapsed().as_secs_f64());
    *g = Some((model.uid(), t.clone()));
    Ok(t)
}

/// `messages` with every picture replaced by its mark, and the pictures. A message without pictures stays as it is.
fn take_pictures(messages: &[Value]) -> Result<(Vec<Value>, Vec<Value>), String> {
    let mut out = messages.to_vec();
    let mut found = Vec::new();
    let is_pic = |p: &Value| {
        matches!(p["type"].as_str(), Some("image" | "image_url" | "input_image")) || p.get("image").is_some() || p.get("image_url").is_some()
    };
    for msg in &mut out {
        let Some(parts) = msg["content"].as_array().filter(|p| p.iter().any(is_pic)) else { continue };
        let mut text = String::new();
        for part in parts {
            if is_pic(part) {
                let src = part.get("image_url").or_else(|| part.get("image")).unwrap_or(part);
                found.push(src.as_str().map_or_else(|| src.clone(), |url| serde_json::json!({ "url": url })));
                text.push_str(PLACE);
            } else if let Some(t) = part.as_str().or_else(|| part["text"].as_str()) {
                text.push_str(t);
            } else {
                return Err(format!("unsupported content part '{}' (text and pictures only)", part["type"].as_str().unwrap_or("")));
            }
        }
        msg["content"] = Value::String(text);
    }
    Ok((out, found))
}

/// Whether any message carries a picture.
pub fn has_media(messages: &[Value]) -> Result<bool, String> {
    Ok(!take_pictures(messages)?.1.is_empty())
}

/// A prompt ready for the model: its ids and, with pictures, their rows and positions.
pub struct Prepared {
    pub token_ids: Vec<u32>,
    pub media: Option<Arc<Media>>,
}

/// Render `messages` with the model's template and run its pictures through the tower. `max_pixels` lowers the budget
/// of every picture of this request.
pub fn prepare(
    pipeline: &crate::Pipeline,
    messages: &[Value],
    tools: Option<&[Value]>,
    thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    max_pixels: Option<usize>,
) -> Result<Prepared, String> {
    let (messages, pictures) = take_pictures(messages)?;
    let tok = pipeline.tokenizer.clone();
    if pictures.is_empty() {
        let token_ids = tok.try_apply_chat_template_json_with_reasoning_effort(&messages, tools, thinking, reasoning_effort)?;
        return Ok(Prepared { token_ids, media: None });
    }
    let model = pipeline.model.as_ref().filter(|m| has_vision(m)).ok_or("this file has no vision tower")?;
    let text = tok.render_chat_or_tekken_json(&messages, tools, thinking, reasoning_effort)?;
    let parts: Vec<&str> = text.split(PLACE).collect();
    if parts.len() != pictures.len() + 1 {
        return Err(format!("the template kept {} of {} pictures", parts.len() - 1, pictures.len()));
    }
    let tower = tower_of(model)?;
    let (width, marks, name) = tower.marks();
    if width != pipeline.hidden_size {
        return Err(format!("{name}: the tower's rows are {width} wide, the text model's {}", pipeline.hidden_size));
    }
    let mut ids = tok.with_bos(tok.encode(parts[0]));
    let (mut rows, mut spans, mut grids) = (Vec::new(), Vec::new(), Vec::new());
    for (src, after) in pictures.iter().zip(&parts[1..]) {
        let frame = crate::media::decode_rgb(&crate::media::load_image_bytes(src)?)?;
        let t0 = std::time::Instant::now();
        let looked = tower.look(&frame, max_pixels);
        crate::gpu::vision_release();
        let (got, down, across) = looked?;
        let n = down * across;
        if got.len() != n * width || got.iter().any(|v| !v.is_finite()) {
            return Err(format!("{name}: the vision tower's rows are not finite"));
        }
        tracing::info!("{name} vision: {}x{}, {n} rows in {:.2} s", frame.width, frame.height, t0.elapsed().as_secs_f64());
        ids.push(marks[0]);
        spans.push((ids.len(), n));
        grids.push((ids.len(), down, across));
        ids.resize(ids.len() + n, marks[1]);
        ids.push(marks[2]);
        rows.extend(got);
        ids.extend(tok.encode(after));
    }
    // Ling's pictures lie around their moment
    let centred = matches!(*tower, Eyes::Ling(_));
    let places = if centred { crate::ling3::places(ids.len(), &grids) } else { places(ids.len(), &grids) };
    Ok(Prepared { token_ids: ids, media: Some(Arc::new(Media { spans, rows, places, centred })) })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Height, width, the most rows and the canvas `smart_resize` gives.
    const CANVASES: [(usize, usize, usize, (usize, usize)); 12] = [
        (480, 640, 2048, (504, 644)),
        (1080, 1920, 2048, (952, 1680)),
        (1080, 1920, 8000, (1092, 1932)),
        (4000, 3000, 2048, (1456, 1092)),
        (4000, 3000, 8000, (2884, 2156)),
        (20, 30, 2048, (112, 140)),
        (1, 500, 2048, (28, 504)),
        (3000, 40, 64, (1792, 28)),
        (2160, 3840, 1024, (672, 1176)),
        (28, 28, 2048, (112, 112)),
        (113, 112, 16, (112, 112)),
        (5000, 5000, 100, (280, 280)),
    ];

    #[test]
    fn a_canvas_is_the_processors() {
        for (h, w, most, want) in CANVASES {
            assert_eq!(canvas(h, w, 28, 16, most), want, "{h}x{w} in {most}");
        }
    }

    #[test]
    fn a_picture_keeps_its_shape_on_black() {
        let img = RgbFrame { width: 60, height: 120, data: vec![200; 60 * 120 * 3] };
        let got = on_canvas(&img, 140, 84, false);
        assert_eq!((got.height, got.width), (140, 84));
        let at = |y: usize, x: usize| got.data[(y * 84 + x) * 3];
        assert_eq!([at(0, 0), at(119, 59), at(119, 60), at(120, 59)], [200, 200, 0, 0]);
    }

    #[test]
    fn pictures_leave_their_marks_in_order() {
        let msgs = [
            serde_json::json!({"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "u1"}}, {"type": "text", "text": "b"}]}),
            serde_json::json!({"role": "user", "content": [{"type": "text", "text": "c"}]}),
            serde_json::json!({"role": "user", "content": [{"type": "image", "image": "u2"}]}),
        ];
        let (out, pics) = take_pictures(&msgs).unwrap();
        assert_eq!(out[0]["content"], format!("a{PLACE}b"));
        assert_eq!(out[1], msgs[1]);
        assert_eq!(out[2]["content"], PLACE);
        assert_eq!(pics, [serde_json::json!({"url": "u1"}), serde_json::json!({"url": "u2"})]);
    }
}
