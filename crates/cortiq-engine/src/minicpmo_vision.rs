//! MiniCPM-o 5.5: the 16x MiniCPMV4_7 vision tower and its image processor.
//! Each view has its own attention mask. Run all views through a group of
//! blocks before advancing, so a sliced photo does not reload the tower
//! once per crop. The two mergers are different: window attention + an
//! MLP with a mean residual after layer 6, then the final MLP to the LLM.

use crate::media::RgbFrame;
use crate::onevision2::{Mat, attend_host, gelu_rows, layer_norm_rows};
use crate::pool::Pool;
use cortiq_core::{CmfModel, TensorDtype};
use image::DynamicImage;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

mod live;
pub use live::LiveVision;

const SCALE: usize = 448;
const PATCH: usize = 14;
pub(crate) const MAX_VIEW_PATCHES: usize = 4096;
const DEFAULT_SLICES: usize = 9;
const VIEWS_PER_BATCH: usize = 16;
const PIXELS: usize = 3 * PATCH * PATCH;
const SIDE: usize = 980 / PATCH;
pub(crate) const D: usize = 1152;
const HEADS: usize = 16;
pub(crate) const HD: usize = D / HEADS;
pub(crate) const INTER: usize = 4304;
const TEXT: usize = 2048;
const EPS: f64 = 1e-6;

/// The thumbnail, then the slices left-to-right, top-to-bottom.
pub struct EncodedImage {
    /// One contiguous [sum(h*w), 2048] array, excluding the markup.
    pub rows: Vec<f32>,
    /// Final (height, width) per view. The processor's tgt_sizes are 4x these.
    pub grids: Vec<(usize, usize)>,
    /// (columns, rows), not counting the thumbnail.
    pub slice_grid: Option<(usize, usize)>,
}

impl EncodedImage {
    /// Replaces the entire "(<image>./</image>)" in the rendered template.
    /// Numbering starts at zero in each prompt; only <unk> receives visual rows.
    pub fn placeholder(&self, image_index: usize) -> String {
        let mut text = format!("<image_id>{image_index}</image_id>");
        for (i, &(h, w)) in self.grids.iter().enumerate() {
            if i > 1
                && self
                    .slice_grid
                    .is_some_and(|(cols, _)| cols != 0 && (i - 1) % cols == 0)
            {
                text.push('\n');
            }
            text.push_str(if i == 0 { "<image>" } else { "<slice>" });
            text.push_str(&"<unk>".repeat(h * w));
            text.push_str(if i == 0 { "</image>" } else { "</slice>" });
        }
        text
    }
}

// MiniCPMVImageProcessor: Python round() is ties-to-even. Truncating the
// height before computing the width matters for non-square images.
fn multiple(x: usize, by: usize) -> usize {
    ((x as f64 / by as f64).round_ties_even() as usize).max(1) * by
}

fn size(width: usize, height: usize) -> Result<(usize, usize), String> {
    let ratio = width as f64 / height as f64;
    let h = (SCALE as f64 / ratio.sqrt()).trunc();
    if h < 1.0 {
        return Err("MiniCPM-o: extreme image aspect ratio".into());
    }
    let w = multiple((h * ratio) as usize, PATCH * 4);
    let h = multiple(h as usize, PATCH * 4);
    // Rounding the short side up to 56 can explode the token budget for
    // pathological aspect ratios. Bound attention before allocating pixels.
    if w / PATCH > MAX_VIEW_PATCHES / (h / PATCH) {
        return Err("MiniCPM-o: too many patches for one view (extreme aspect ratio)".into());
    }
    Ok((w, h))
}

fn slice_grid(w: usize, h: usize, max_slices: usize) -> Option<(usize, usize)> {
    let count = (w * h).div_ceil(SCALE * SCALE).min(max_slices);
    if count <= 1 {
        return None;
    }
    let target = (w as f64 / h as f64).ln();
    let mut best = None;
    let mut error = f64::INFINITY;
    for n in (count - 1).max(2)..=(count + 1).min(max_slices) {
        for cols in 1..=n {
            if n % cols != 0 {
                continue;
            }
            let rows = n / cols;
            let diff = (target - (cols as f64 / rows as f64).ln()).abs();
            if diff < error {
                best = Some((cols, rows));
                error = diff;
            }
        }
    }
    best
}

struct View {
    h: usize,
    w: usize,
    x: Vec<f32>,
}

// Equivalent to unfold(14, stride=14) then Conv2d: raster patches,
// flattened in (channel, patch y, patch x) order.
fn patches(img: &RgbFrame, left: usize, top: usize, width: usize, height: usize) -> View {
    let (h, w) = (height / PATCH, width / PATCH);
    let mut x = Vec::with_capacity(h * w * PIXELS);
    for by in 0..h {
        for bx in 0..w {
            for c in 0..3 {
                for py in 0..PATCH {
                    let i = ((top + by * PATCH + py) * img.width + left + bx * PATCH) * 3;
                    for px in 0..PATCH {
                        x.push((img.data[i + 3 * px + c] as f32 / 255.0 - 0.5) * 2.0);
                    }
                }
            }
        }
    }
    View { h, w, x }
}

type Grid = Option<(usize, usize)>;

fn check_pixels(w: usize, h: usize) -> Result<(), String> {
    if w == 0 || h == 0 || w > 64_000_000 / h {
        return Err("MiniCPM-o: expected a nonempty image up to 64 MP".into());
    }
    Ok(())
}

// Pillow 13 chooses the vertical pass first on a disproportionately
// large reduction in height. Quantization to u8 after the first pass
// means that switching the order changes both pixels and embeddings.
fn resize(rgb: &RgbFrame, h: usize, w: usize) -> RgbFrame {
    use crate::uocr::pil_bicubic;
    let shrink_h = rgb.height.saturating_sub(h);
    if w != rgb.width && shrink_h > 2 * rgb.width.saturating_sub(w) {
        pil_bicubic(&pil_bicubic(rgb, h, rgb.width), h, w)
    } else {
        pil_bicubic(rgb, h, w)
    }
}

struct Tiles {
    cols: usize,
    rows: usize,
    width: usize,
    height: usize,
}

// Offline chat expands videos into ordinary images before the processor.
// Use the same geometry for photos, frame preflight and the actual pixels.
struct Layout {
    thumbnail: (usize, usize),
    tiles: Option<Tiles>,
}

impl Layout {
    fn new(w: usize, h: usize, max_slices: usize) -> Result<Self, String> {
        check_pixels(w, h)?;
        if !(1..=DEFAULT_SLICES).contains(&max_slices) {
            return Err("MiniCPM-o: expected max_slices in 1..=9".into());
        }
        let thumbnail = size(w, h)?;
        let tiles = if let Some((cols, rows)) = slice_grid(w, h, max_slices) {
            let (width, height) = size(multiple(w, cols) / cols, multiple(h, rows) / rows)?;
            Some(Tiles {
                cols,
                rows,
                width,
                height,
            })
        } else {
            None
        };
        Ok(Self { thumbnail, tiles })
    }

    fn frame(rgb: &RgbFrame) -> Result<Self, String> {
        let layout = Self::new(rgb.width, rgb.height, DEFAULT_SLICES)?;
        if rgb.data.len() != rgb.width * rgb.height * 3 {
            return Err("MiniCPM-o: malformed RGB frame".into());
        }
        Ok(layout)
    }

    fn grid(&self) -> Grid {
        self.tiles.as_ref().map(|t| (t.cols, t.rows))
    }

    fn tokens(&self) -> usize {
        let (w, h) = self.thumbnail;
        let pixels = self
            .tiles
            .as_ref()
            .map_or(0, |t| t.cols * t.rows * t.width * t.height);
        (w * h + pixels) / (4 * PATCH).pow(2)
    }

    fn views(&self, rgb: &RgbFrame) -> Vec<View> {
        let (w, h) = self.thumbnail;
        let mut views = vec![patches(&resize(rgb, h, w), 0, 0, w, h)];
        if let Some(t) = &self.tiles {
            let (cw, ch) = (t.width, t.height);
            // Resize only once, before cropping: bicubic taps cross tile edges.
            let full = resize(rgb, ch * t.rows, cw * t.cols);
            for y in 0..t.rows {
                for x in 0..t.cols {
                    views.push(patches(&full, x * cw, y * ch, cw, ch));
                }
            }
        }
        views
    }
}

fn preprocess(image: &DynamicImage, max_slices: usize) -> Result<(Vec<View>, Grid), String> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let layout = Layout::new(w, h, max_slices)?;
    let rgb = RgbFrame::new(w, h, image.to_rgb8().into_raw())?;
    Ok((layout.views(&rgb), layout.grid()))
}

fn bucket(i: usize, n: usize) -> usize {
    // torch.bucketize(i / n, arange(1/70, 1, 1/70), right=True).
    i * SIDE / n
}

// Reorder raster patches as raster 2x2 windows, top left to bottom right.
fn windows(x: &[f32], h: usize, w: usize, d: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for y in (0..h).step_by(2) {
        for col in (0..w).step_by(2) {
            for dy in 0..2 {
                let i = ((y + dy) * w + col) * d;
                out.extend_from_slice(&x[i..i + 2 * d]);
            }
        }
    }
    out
}

fn tensor(m: &CmfModel, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    let mut out = vec![0.; shape.iter().product()];
    read_into(m, name, shape, &mut out)?;
    Ok(out)
}

fn read_into(m: &CmfModel, name: &str, shape: &[usize], out: &mut [f32]) -> Result<(), String> {
    let t = m
        .tensor(name)
        .ok_or_else(|| format!("MiniCPM-o: missing {name}"))?;
    let patch = name == "vpm.embeddings.patch_embedding.weight"
        && t.shape.as_slice() == [D, 3, PATCH, PATCH];
    if !patch && t.shape.as_slice() != shape {
        return Err(format!(
            "MiniCPM-o: {name} has shape {:?}, expected {shape:?}",
            t.shape
        ));
    }
    let bytes = m.entry_bytes(t);
    let width = match t.dtype {
        TensorDtype::F16 | TensorDtype::Bf16 => 2,
        TensorDtype::F32 => 4,
        _ => return Err(format!("MiniCPM-o: unsupported dtype for {name}")),
    };
    if out.len() != shape.iter().product::<usize>() || bytes.len() != out.len() * width {
        return Err(format!("MiniCPM-o: inconsistent byte count for {name}"));
    }
    // The entire contiguous matrix is one SIMD conversion. In particular
    // the projections land directly in the fused QKV buffer without copies.
    if t.dtype == TensorDtype::F16 {
        crate::qtensor::f16_row_to_f32(bytes, out);
        Ok(())
    } else {
        cortiq_core::quant::dequant_tensor(t, bytes, out)
    }
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn load(m: &CmfModel, p: &str, d: usize) -> Result<Self, String> {
        Ok(Self {
            w: tensor(m, &format!("{p}.weight"), &[d])?,
            b: tensor(m, &format!("{p}.bias"), &[d])?,
        })
    }

    fn apply(&self, x: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let mut y = vec![0.; x.len()];
        layer_norm_rows(x, &self.w, &self.b, EPS, &mut y, pool);
        y
    }
}

// On small discrete cards leave the per-operation matrices on the host:
// the CUDA GEMM weight cache would otherwise accumulate video projections
// across batches. The 27 transformer layers still use the resident kernel.
fn small_card() -> bool {
    crate::gpu::enabled_here() && crate::gpu::vram_budget() <= (12u64 << 30)
}

/// The CUDA expert arena must leave this many layers resident beside one view.
pub(crate) fn resident_group() -> usize {
    if !crate::gpu::enabled_here() || std::env::var("CMF_VIT_RESIDENT").as_deref() == Ok("0") {
        0
    } else if small_card() {
        2
    } else {
        4
    }
}

#[derive(Clone, Copy, Default)]
struct Run<'a> {
    pool: Option<&'a Pool>,
    packed_host: bool,
}

struct Linear {
    input: usize,
    w: Mat,
    b: Vec<f32>,
}

impl Linear {
    fn load(m: &CmfModel, p: &str, out: usize, input: usize) -> Result<Self, String> {
        Ok(Self {
            input,
            w: Mat::from_vec(
                tensor(m, &format!("{p}.weight"), &[out, input])?,
                out,
                input,
            ),
            b: tensor(m, &format!("{p}.bias"), &[out])?,
        })
    }

    fn apply(&self, x: &[f32], run: Run<'_>) -> Vec<f32> {
        if run.packed_host {
            return live::linear(self, x, run.pool);
        }
        let n = x.len() / self.input;
        let mut y = vec![0.; n * self.b.len()];
        let mut run = || self.w.matmat(x, n, Some(&self.b), &mut y, run.pool);
        if small_card() {
            crate::gpu::cpu_scope(run);
        } else {
            run();
        }
        y
    }
}

struct Embedding {
    patch: Linear,
    pos: Vec<f32>,
}

impl Embedding {
    fn load(m: &CmfModel) -> Result<Self, String> {
        Ok(Self {
            patch: Linear::load(m, "vpm.embeddings.patch_embedding", D, PIXELS)?,
            pos: tensor(
                m,
                "vpm.embeddings.position_embedding.weight",
                &[SIDE * SIDE, D],
            )?,
        })
    }

    fn apply(&self, views: &mut [View], run: Run<'_>) {
        for v in views {
            v.x = self.patch.apply(&v.x, run);
            for (i, row) in v.x.chunks_exact_mut(D).enumerate() {
                let offset = (bucket(i / v.w, v.h) * SIDE + bucket(i % v.w, v.w)) * D;
                for (x, p) in row.iter_mut().zip(&self.pos[offset..offset + D]) {
                    *x += p;
                }
            }
        }
    }
}

// A separate four-token attention for each spatial window. Operating on the
// fused QKV rows directly avoids a head transpose and hundreds of tiny GEMMs.
fn window_attention(qkv: &[f32], heads: usize, hd: usize) -> Vec<f32> {
    let d = heads * hd;
    let mut out = vec![0.; qkv.len() / 3];
    let scale = (hd as f32).sqrt().recip();
    for (win, dst) in qkv.chunks_exact(12 * d).zip(out.chunks_exact_mut(4 * d)) {
        for (i, row) in dst.chunks_exact_mut(d).enumerate() {
            for (head, y) in row.chunks_exact_mut(hd).enumerate() {
                let q = i * 3 * d + head * hd;
                let mut scores = [0.; 4];
                for (j, score) in scores.iter_mut().enumerate() {
                    let k = j * 3 * d + d + head * hd;
                    *score = win[q..q + hd]
                        .iter()
                        .zip(&win[k..k + hd])
                        .map(|(q, k)| q * k)
                        .sum::<f32>()
                        * scale;
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let probs = scores.map(|s| (s - max).exp());
                let inv = probs.iter().sum::<f32>().recip();
                for (j, p) in probs.iter().enumerate() {
                    let v = j * 3 * d + 2 * d + head * hd;
                    for (a, b) in y.iter_mut().zip(&win[v..v + hd]) {
                        *a += (p * inv) * b;
                    }
                }
            }
        }
    }
    out
}

fn full_attention(qkv: &[f32], pool: Option<&Pool>) -> Vec<f32> {
    let n = qkv.len() / (3 * D);
    let (mut q, mut k, mut v) = (vec![0.; n * D], vec![0.; n * D], vec![0.; n * D]);
    for (i, row) in qkv.chunks_exact(3 * D).enumerate() {
        for h in 0..HEADS {
            let dst = (h * n + i) * HD;
            let src = h * HD;
            q[dst..dst + HD].copy_from_slice(&row[src..src + HD]);
            k[dst..dst + HD].copy_from_slice(&row[D + src..D + src + HD]);
            v[dst..dst + HD].copy_from_slice(&row[2 * D + src..2 * D + src + HD]);
        }
    }
    let scale = (HD as f32).sqrt().recip();
    let mut y = vec![0.; n * D];
    if !(crate::gpu::enabled_here()
        && n >= 64
        && crate::gpu::dit_attention(&q, &k, &v, HEADS, HEADS, n, HD, scale, &mut y))
    {
        attend_host(&q, &k, &v, HEADS, HD, n, scale, &mut y, pool);
    }
    y
}

struct Attention {
    norm: Norm,
    qkv: Linear,
    proj: Linear,
}

impl Attention {
    fn load(m: &CmfModel, p: &str) -> Result<Self, String> {
        let mut w = vec![0.; 3 * D * D];
        let mut b = vec![0.; 3 * D];
        for (i, q) in ['q', 'k', 'v'].into_iter().enumerate() {
            let key = format!("{p}.self_attn.{q}_proj");
            read_into(
                m,
                &format!("{key}.weight"),
                &[D, D],
                &mut w[i * D * D..(i + 1) * D * D],
            )?;
            read_into(m, &format!("{key}.bias"), &[D], &mut b[i * D..(i + 1) * D])?;
        }
        Ok(Self {
            norm: Norm::load(m, &format!("{p}.layer_norm1"), D)?,
            qkv: Linear {
                input: D,
                w: Mat::from_vec(w, 3 * D, D),
                b,
            },
            proj: Linear::load(m, &format!("{p}.self_attn.out_proj"), D, D)?,
        })
    }

    fn add(&self, x: &mut [f32], local: bool, run: Run<'_>) {
        let qkv = self.qkv.apply(&self.norm.apply(x, run.pool), run);
        let y = if local {
            window_attention(&qkv, HEADS, HD)
        } else {
            full_attention(&qkv, run.pool)
        };
        for (a, b) in x.iter_mut().zip(self.proj.apply(&y, run)) {
            *a += b;
        }
    }
}

struct Mlp {
    norm: Norm,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn apply(&self, x: &[f32], exact: bool, run: Run<'_>) -> Vec<f32> {
        let mut h = self.up.apply(&self.norm.apply(x, run.pool), run);
        if exact {
            gelu_rows(&mut h, run.pool);
        } else {
            crate::ltxdit::gelu_tanh_rows(&mut h, run.pool);
        }
        self.down.apply(&h, run)
    }

    fn merger(m: &CmfModel, p: &str, output: usize) -> Result<Self, String> {
        let b = format!("{p}.linear_1.bias");
        let width = m
            .tensor(&b)
            .and_then(|t| t.shape.first().copied())
            .filter(|n| (1..=4 * INTER).contains(n) && (output == D || *n == 4 * D))
            .ok_or_else(|| format!("MiniCPM-o: missing or invalid {b}"))?;
        Ok(Self {
            norm: Norm::load(m, &format!("{p}.pre_norm"), 4 * D)?,
            up: Linear::load(m, &format!("{p}.linear_1"), width, 4 * D)?,
            down: Linear::load(m, &format!("{p}.linear_2"), output, width)?,
        })
    }
}

struct Layer {
    attn: Attention,
    mlp: Mlp,
}

impl Layer {
    fn load(m: &CmfModel, index: usize) -> Result<Self, String> {
        let p = format!("vpm.encoder.layers.{index}");
        Ok(Self {
            attn: Attention::load(m, &p)?,
            mlp: Mlp {
                norm: Norm::load(m, &format!("{p}.layer_norm2"), D)?,
                up: Linear::load(m, &format!("{p}.mlp.fc1"), INTER, D)?,
                down: Linear::load(m, &format!("{p}.mlp.fc2"), D, INTER)?,
            },
        })
    }

    fn device(&self) -> crate::gpu::VitLayer<'_> {
        crate::gpu::VitLayer {
            ln1_w: &self.attn.norm.w,
            ln1_b: &self.attn.norm.b,
            qkv: self.attn.qkv.w.weights(),
            qkv_b: &self.attn.qkv.b,
            proj: self.attn.proj.w.weights(),
            proj_b: &self.attn.proj.b,
            ln2_w: &self.mlp.norm.w,
            ln2_b: &self.mlp.norm.b,
            fc1: self.mlp.up.w.weights(),
            fc1_b: &self.mlp.up.b,
            fc2: self.mlp.down.w.weights(),
            fc2_b: &self.mlp.down.b,
        }
    }

    fn apply(&self, x: &mut [f32], run: Run<'_>) {
        self.attn.add(x, false, run);
        let ffn = self.mlp.apply(x, false, run);
        for (a, b) in x.iter_mut().zip(ffn) {
            *a += b;
        }
    }
}

#[derive(Clone, Copy)]
enum Layers<'a> {
    Mapped(&'a CmfModel),
    Cached(&'a [Layer]),
}

fn stage(
    source: Layers<'_>,
    views: &mut [View],
    start: usize,
    end: usize,
    run: Run<'_>,
) -> Result<(), String> {
    // The resident backends cache a single tower; Metal may alias the host
    // allocations. Never reuse a cache key after dropping a group of weights.
    static NEXT: AtomicU64 = AtomicU64::new(0xc550_0000_0000_0000);
    // ~58 MiB of f32 weights per resident layer; all activations stay
    // one view wide on the card, independent of the video batch size.
    let resident = resident_group();
    let group = resident.max(1);
    for first in (start..end).step_by(group) {
        let range = first..end.min(first + group);
        let loaded;
        let layers = match source {
            Layers::Mapped(m) => {
                loaded = range
                    .map(|i| Layer::load(m, i))
                    .collect::<Result<Vec<_>, _>>()?;
                loaded.as_slice()
            }
            Layers::Cached(layers) => &layers[range],
        };
        let key = NEXT.fetch_add(1, Ordering::Relaxed);
        for v in views.iter_mut() {
            let n = v.h * v.w;
            // No RoPE in this SigLIP tower: use the resident kernel's identity rotation.
            let done = resident != 0
                && crate::gpu::vit_encode(
                    &crate::gpu::VitArgs {
                        key,
                        layers: layers.iter().map(Layer::device).collect(),
                        n,
                        d: D,
                        heads: HEADS,
                        head_dim: HD,
                        inter: INTER,
                        eps: EPS,
                        gelu_tanh: true,
                        quick_gelu: false,
                        rope_halves: true,
                        cos: &vec![1.; n * HD],
                        sin: &vec![0.; n * HD],
                        prof: false,
                    },
                    &mut v.x,
                );
            if !done {
                for layer in layers {
                    layer.apply(&mut v.x, run);
                }
            }
        }
    }
    Ok(())
}

fn add_mean(out: &mut [f32], windows: &[f32], d: usize) {
    for (dst, win) in out.chunks_exact_mut(d).zip(windows.chunks_exact(4 * d)) {
        for i in 0..d {
            dst[i] += (win[i] + win[d + i] + win[2 * d + i] + win[3 * d + i]) * 0.25;
        }
    }
}

struct WindowMerger {
    attention: Attention,
    mlp: Mlp,
}

impl WindowMerger {
    fn load(m: &CmfModel) -> Result<Self, String> {
        let p = "vpm.vit_merger";
        Ok(Self {
            attention: Attention::load(m, p)?,
            mlp: Mlp::merger(m, p, D)?,
        })
    }

    fn apply(&self, views: &mut [View], run: Run<'_>) {
        for v in views {
            let mut grouped = windows(&v.x, v.h, v.w, D);
            self.attention.add(&mut grouped, true, run);
            v.x = self.mlp.apply(&grouped, false, run);
            add_mean(&mut v.x, &grouped, D);
            v.h /= 2;
            v.w /= 2;
        }
    }
}

/// Encode a photo with the checkpoint's default limit of nine slices.
pub fn encode(model: &Arc<CmfModel>, image: &DynamicImage) -> Result<EncodedImage, String> {
    encode_with_limit(model, image, DEFAULT_SLICES)
}

/// A limit of one keeps just the thumbnail (the half-duplex processor).
pub fn encode_with_limit(
    model: &Arc<CmfModel>,
    image: &DynamicImage,
    max_slices: usize,
) -> Result<EncodedImage, String> {
    let (views, slice_grid) = preprocess(image, max_slices)?;
    project(model, views, slice_grid, Pool::from_env().as_deref())
}

/// Visual rows only, before resizing any pixels or loading tower weights.
pub(crate) fn frame_token_count(frames: &[RgbFrame]) -> Result<usize, String> {
    frames.iter().try_fold(0usize, |n, frame| {
        n.checked_add(Layout::frame(frame)?.tokens())
            .ok_or_else(|| "MiniCPM-o: video token count overflow".into())
    })
}

/// ChatCapability.chat uses the photo slice limit on every frame. Batch
/// at most 16 independent views, even if a tile row crosses a batch boundary.
pub fn encode_frames(
    model: &Arc<CmfModel>,
    frames: &[RgbFrame],
) -> Result<Vec<EncodedImage>, String> {
    if frames.is_empty() {
        return Err("MiniCPM-o: no video frames".into());
    }
    let pool = Pool::from_env();
    let mut out = Vec::with_capacity(frames.len());
    let mut batch = Vec::with_capacity(VIEWS_PER_BATCH);
    let flush = |batch: &mut Vec<(usize, View)>, out: &mut [EncodedImage]| -> Result<(), String> {
        let (owners, views): (Vec<_>, Vec<_>) = batch.drain(..).unzip();
        let packed = project(model, views, None, pool.as_deref())?;
        append_views(out, &owners, packed);
        Ok(())
    };
    for (index, frame) in frames.iter().enumerate() {
        let layout = Layout::frame(frame)?;
        out.push(EncodedImage {
            rows: Vec::with_capacity(layout.tokens() * TEXT),
            grids: Vec::new(),
            slice_grid: layout.grid(),
        });
        for view in layout.views(frame) {
            batch.push((index, view));
            if batch.len() == VIEWS_PER_BATCH {
                flush(&mut batch, &mut out)?;
            }
        }
    }
    if !batch.is_empty() {
        flush(&mut batch, &mut out)?;
    }
    Ok(out)
}

fn append_views(out: &mut [EncodedImage], owners: &[usize], packed: EncodedImage) {
    debug_assert_eq!(owners.len(), packed.grids.len());
    let mut offset = 0;
    for (&index, (h, w)) in owners.iter().zip(packed.grids) {
        let end = offset + h * w * TEXT;
        out[index].grids.push((h, w));
        out[index].rows.extend_from_slice(&packed.rows[offset..end]);
        offset = end;
    }
    debug_assert_eq!(offset, packed.rows.len());
}

fn project(
    model: &CmfModel,
    mut views: Vec<View>,
    slice_grid: Grid,
    pool: Option<&Pool>,
) -> Result<EncodedImage, String> {
    if model.arch().hidden_size != TEXT {
        return Err("MiniCPM-o 5.5 requires a 2048-wide language decoder".into());
    }
    let run = Run {
        pool,
        packed_host: false,
    };
    let layers = Layers::Mapped(model);
    Embedding::load(model)?.apply(&mut views, run);
    stage(layers, &mut views, 0, 7, run)?;
    WindowMerger::load(model)?.apply(&mut views, run);
    stage(layers, &mut views, 7, 27, run)?;
    finish(
        &Norm::load(model, "vpm.post_layernorm", D)?,
        &Mlp::merger(model, "resampler.mlp.0", TEXT)?,
        views,
        slice_grid,
        run,
    )
}

fn finish(
    norm: &Norm,
    mlp: &Mlp,
    views: Vec<View>,
    slice_grid: Grid,
    run: Run<'_>,
) -> Result<EncodedImage, String> {
    let mut grids = Vec::with_capacity(views.len());
    let mut packed = Vec::with_capacity(views.iter().map(|v| v.x.len()).sum());
    for v in views {
        grids.push((v.h / 2, v.w / 2));
        packed.extend(windows(&norm.apply(&v.x, run.pool), v.h, v.w, D));
    }
    let rows = mlp.apply(&packed, true, run);
    let count = grids.iter().map(|(h, w)| h * w).sum::<usize>();
    if rows.len() != count * TEXT || !rows.iter().all(|v| v.is_finite()) {
        return Err("MiniCPM-o: invalid projected image rows".into());
    }
    Ok(EncodedImage {
        rows,
        grids,
        slice_grid,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bicubic_rounds_the_vertical_pass_first_for_tall_reductions() {
        use crate::uocr::pil_bicubic;
        let image =
            RgbFrame::new(10, 12, (0..360).map(|i| (i * 79 % 256) as u8).collect()).unwrap();
        let vertical = pil_bicubic(&pil_bicubic(&image, 8, 10), 8, 9);
        assert_ne!(vertical.data, pil_bicubic(&image, 8, 9).data);
        assert_eq!(resize(&image, 8, 9).data, vertical.data);
        assert_eq!(resize(&image, 8, 8).data, pil_bicubic(&image, 8, 8).data);
    }

    #[test]
    fn processor_slices_before_and_after_budget() {
        assert_eq!(slice_grid(448, 448, 9), None);
        assert_eq!(slice_grid(448, 449, 9), Some((1, 2)));
        assert_eq!(slice_grid(1920, 1080, 1), None);
        assert_eq!(slice_grid(1920, 1080, 9), Some((4, 2)));
        assert_eq!(slice_grid(1400, 2100, 9), Some((2, 4)));
        assert_eq!(size(400, 300).unwrap(), (504, 392));
        assert_eq!(size(1920, 1080).unwrap(), (616, 336));
        assert_eq!(multiple(140, 56), 112); // 2.5 -> 2

        // Thumbnail plus two crops. The thumbnail sees the full image,
        // while the two slices keep their own left and right content.
        let img = image::RgbImage::from_fn(900, 480, |x, _| {
            if x < 450 {
                image::Rgb([255, 0, 0])
            } else {
                image::Rgb([0, 0, 255])
            }
        });
        let (views, grid) = preprocess(&DynamicImage::ImageRgb8(img), 9).unwrap();
        assert_eq!(grid, Some((2, 1)));
        assert_eq!(
            views.iter().map(|v| (v.h, v.w)).collect::<Vec<_>>(),
            [(24, 44), (32, 32), (32, 32)]
        );
        assert_eq!(views[1].x[PIXELS], 1.);
        assert_eq!(views[2].x[PIXELS], -1.);
        assert_eq!(views[2].x[PIXELS + 2 * PATCH * PATCH], 1.);
    }

    #[test]
    fn raster_patch_and_position_order() {
        let mut rgb = vec![0; 2 * PIXELS];
        rgb[3] = 255;
        rgb[3 * PATCH + 1] = 255;
        rgb[3 * 2 * PATCH + 2] = 255;
        let frame = RgbFrame::new(2 * PATCH, PATCH, rgb).unwrap();
        let v = patches(&frame, 0, 0, 2 * PATCH, PATCH);
        assert_eq!((v.h, v.w), (1, 2));
        assert_eq!(v.x[0], -1.);
        assert_eq!(v.x[1], 1.);
        assert_eq!(v.x[2 * PATCH * PATCH + PATCH], 1.);
        assert_eq!(v.x[PIXELS + PATCH * PATCH], 1.);
        assert_eq!((bucket(0, 32), bucket(16, 32), bucket(31, 32)), (0, 35, 67));
    }

    #[test]
    fn independent_four_patch_attention_and_mean_residual() {
        let x = windows(&[0., 1., 2., 3., 4., 5., 6., 7.], 2, 4, 1);
        assert_eq!(x, [0., 1., 4., 5., 2., 3., 6., 7.]);
        let mut y = [10., 20.];
        add_mean(&mut y, &x, 1);
        assert_eq!(y, [12.5, 24.5]);

        // Two heads: one weights the first token three times as strongly,
        // one is uniform. A second window has completely different values.
        let mut qkv = Vec::new();
        for base in [0., 100.] {
            for j in 0..4 {
                qkv.extend([
                    3f32.ln(),
                    0.,
                    if j == 0 { 1. } else { 0. },
                    0.,
                    base + j as f32 + 1.,
                    base + j as f32 + 2.,
                ]);
            }
        }
        let out = window_attention(&qkv, 2, 1);
        for (i, pair) in out.chunks_exact(2).enumerate() {
            let base = if i < 4 { 0. } else { 100. };
            assert!((pair[0] - (base + 2.)).abs() < 1e-5);
            assert_eq!(pair[1], base + 3.5);
        }
    }

    #[test]
    fn global_attention_splits_qkv_and_scales_each_head() {
        let mut qkv = vec![0.; 2 * 3 * D];
        qkv[0] = (HD as f32).sqrt();
        qkv[4 * D] = 3f32.ln();
        qkv[5 * D] = 2.;
        qkv[2 * D + HD] = 4.;
        let y = crate::gpu::cpu_scope(|| full_attention(&qkv, None));
        assert!((y[0] - 1.5).abs() < 1e-5);
        assert!((y[D] - 1.).abs() < 1e-5);
        assert_eq!((y[HD], y[D + HD]), (2., 2.));
    }

    #[test]
    fn merger_uses_exact_gelu_only_at_the_text_projection() {
        let mlp = Mlp {
            norm: Norm {
                w: vec![1.; 2],
                b: vec![0.; 2],
            },
            up: Linear {
                input: 2,
                w: Mat::from_vec(vec![2., 1.], 1, 2),
                b: vec![0.],
            },
            down: Linear {
                input: 1,
                w: Mat::from_vec(vec![1.], 1, 1),
                b: vec![1.],
            },
        };
        crate::gpu::cpu_scope(|| {
            let x = [3., 1.];
            assert!((mlp.apply(&x, false, Run::default())[0] - 1.841192).abs() < 1e-5);
            assert!((mlp.apply(&x, true, Run::default())[0] - 1.841345).abs() < 1e-5);
        });
    }

    #[test]
    fn offline_video_uses_the_photo_slice_budget_for_each_frame() {
        let frame = |w, h| RgbFrame::new(w, h, vec![0; 3 * w * h]).unwrap();
        let frames = [frame(900, 480), frame(224, 224), frame(480, 900)];
        let grids = frames.each_ref().map(|f| Layout::frame(f).unwrap().grid());
        assert_eq!(grids, [Some((2, 1)), None, Some((1, 2))]);
        // 6x11 thumbnail + two 8x8 crops, one thumbnail, portrait equivalent.
        assert_eq!(frame_token_count(&frames).unwrap(), 194 + 64 + 194);
        let hd = Layout::new(1920, 1080, DEFAULT_SLICES).unwrap();
        assert_eq!(hd.grid(), Some((4, 2)));
        assert_eq!(hd.tokens(), 66 + 8 * 64);
        assert_eq!(Layout::new(1920, 1080, 1).unwrap().tokens(), 66);
        let broken = RgbFrame {
            width: 4,
            height: 4,
            data: vec![0; 3],
        };
        assert!(frame_token_count(&[broken]).is_err());
    }

    #[test]
    fn video_tiles_cross_a_batch_without_leaking_into_the_next_frame() {
        let mut frames = [Some((1, 2)), None].map(|slice_grid| EncodedImage {
            rows: vec![],
            grids: vec![],
            slice_grid,
        });
        append_views(
            &mut frames,
            &[0, 0],
            EncodedImage {
                rows: [vec![1.; 2 * TEXT], vec![2.; TEXT]].concat(),
                grids: vec![(1, 2), (1, 1)],
                slice_grid: None,
            },
        );
        append_views(
            &mut frames,
            &[0, 1],
            EncodedImage {
                rows: [vec![3.; TEXT], vec![4.; TEXT]].concat(),
                grids: vec![(1, 1), (1, 1)],
                slice_grid: None,
            },
        );
        assert_eq!(
            frames[0].rows,
            [vec![1.; 2 * TEXT], vec![2.; TEXT], vec![3.; TEXT]].concat()
        );
        assert_eq!(frames[1].rows, vec![4.; TEXT]);
        assert_eq!(
            frames[0].placeholder(0),
            "<image_id>0</image_id><image><unk><unk></image><slice><unk></slice>\n<slice><unk></slice>"
        );
        assert_eq!(
            frames[1].placeholder(1),
            "<image_id>1</image_id><image><unk></image>"
        );
    }

    #[test]
    fn placeholders_keep_newlines_only_between_slice_rows() {
        let image = EncodedImage {
            rows: Vec::new(),
            grids: vec![(1, 2), (1, 1), (1, 1), (1, 1), (1, 1)],
            slice_grid: Some((2, 2)),
        };
        let s = "<slice><unk></slice>";
        assert_eq!(
            image.placeholder(3),
            format!("<image_id>3</image_id><image><unk><unk></image>{s}{s}\n{s}{s}")
        );
    }

    /// Compare the converted model with vision_reference.py's independent
    /// CPU forward from the original safetensors. Arrays are LE, row-major.
    #[test]
    #[ignore = "needs a full MiniCPM-o CMF and a vision reference directory"]
    fn vision_reference() {
        let dir = std::path::PathBuf::from(
            std::env::var_os("CMF_MINICPMO_VISION_REF").expect("CMF_MINICPMO_VISION_REF"),
        );
        let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
        let floats = |name: &str| -> Vec<f32> {
            let bytes = read(name);
            assert_eq!(bytes.len() % 4, 0, "{name}: incomplete last value");
            bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect()
        };
        let meta: serde_json::Value = serde_json::from_slice(&read("meta.json")).unwrap();
        let limit = meta["max_slices"].as_u64().unwrap() as usize;
        let image = image::open(dir.join("rgb.png")).unwrap();
        let (views, grid) = preprocess(&image, limit).unwrap();
        assert_eq!(serde_json::json!(grid), meta["slice_grid"]);
        let pixels = floats("patches.f32");
        let positions = read("positions.i32");
        let mut n = 0;
        let mut max_pixel = 0.0f32;
        for view in &views {
            for (i, patch) in view.x.chunks_exact(PIXELS).enumerate() {
                let id = bucket(i / view.w, view.h) * SIDE + bucket(i % view.w, view.w);
                assert_eq!(
                    positions[n * 4..n * 4 + 4],
                    (id as i32).to_le_bytes(),
                    "position of patch {n}"
                );
                for (&a, &b) in patch.iter().zip(&pixels[n * PIXELS..(n + 1) * PIXELS]) {
                    assert!(a.is_finite() && b.is_finite());
                    max_pixel = max_pixel.max((a - b).abs());
                }
                n += 1;
            }
        }
        assert_eq!(n * PIXELS, pixels.len());
        assert_eq!(n * 4, positions.len());
        eprintln!("patches.f32: {n} patches, max_abs={max_pixel:.6e}");
        assert!(max_pixel <= 1e-6, "processor mismatch");
        drop(views);
        drop(pixels);

        let path = std::env::var_os("CMF_MINICPMO_MODEL").expect("CMF_MINICPMO_MODEL");
        let model = Arc::new(CmfModel::open_sharded(path).unwrap());
        let got = encode_with_limit(&model, &image, limit).unwrap();
        assert_eq!(got.slice_grid, grid);
        assert_eq!(serde_json::json!(got.grids), meta["grids"]);
        assert_eq!(got.placeholder(0), meta["placeholder"].as_str().unwrap());
        let reference = floats("embeddings.f32");
        assert_eq!(got.rows.len(), reference.len());
        assert_eq!(got.rows.len(), n / 16 * TEXT);
        let (mut delta, mut energy, mut max_abs, mut min_cos) = (0.0, 0.0, 0.0f64, 1.0f64);
        for (a, b) in got
            .rows
            .chunks_exact(TEXT)
            .zip(reference.chunks_exact(TEXT))
        {
            let (mut aa, mut ab, mut bb) = (0.0, 0.0, 0.0);
            for (&x, &y) in a.iter().zip(b) {
                let (x, y) = (f64::from(x), f64::from(y));
                assert!(x.is_finite() && y.is_finite());
                aa += x * x;
                ab += x * y;
                bb += y * y;
                delta += (x - y).powi(2);
                max_abs = max_abs.max((x - y).abs());
            }
            assert!(aa > 0.0 && bb > 0.0, "all-zero vision embedding");
            energy += bb;
            min_cos = min_cos.min(ab / (aa * bb).sqrt());
        }
        let rel = (delta / energy).sqrt();
        eprintln!(
            "embeddings.f32: {} rows, rel_l2={rel:.6e}, max_abs={max_abs:.6e}, min_row_cos={min_cos:.8}",
            got.rows.len() / TEXT
        );
        assert!(rel <= 0.01 && min_cos >= 0.999, "vision embedding mismatch");
    }
}
