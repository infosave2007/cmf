//! Ling-3.3-flash's pictures: Qwen3-VL's tower ([`crate::qwen3vis`]: 27 blocks over patches of 16) in the model's own file, whose 2x2
//! groups of patches go through the release's projector of two layers (`linear_proj`) to the text model's width.
//!
//! A picture is `<|vision_start|>`, one `<|image_pad|>` a row and `<|vision_end|>`; its rows lie around its moment for the rotary
//! ([`crate::ling3::places`]). Pixels as `BailingMM2ImageProcessor`: both sides scaled to whole 32x32 cells, bicubic. The budget is
//! `CMF_LING_IMAGE_TOKENS` rows (2048), at most the processor's 4096.

use crate::media::RgbFrame;
use crate::qwen3vis::VisionTower;
use cortiq_core::CmfModel;
use serde_json::Value;
use std::sync::Arc;

/// Layers of the tower that are on the card at a time: the experts leave little room.
const TOGETHER: usize = 4;

pub struct Tower {
    vis: VisionTower,
    /// The width of its rows.
    pub out: usize,
    /// `<|vision_start|>`, `<|image_pad|>`, `<|vision_end|>`.
    pub ids: [u32; 3],
    mean: [f32; 3],
    std: [f32; 3],
    /// The fewest and the most pixels of a picture.
    pixels: (usize, usize),
}

/// Whether `model` is a Ling-3.3-flash file with its vision tower.
pub fn has_vision(model: &CmfModel) -> bool {
    model.header.arch.arch_name == crate::ling3::ARCH_NAME && model.tensor("vision.patch_embed.proj.weight").is_some()
}

/// A tensor's name in the file, from the one the tower knows.
fn name(n: &str) -> String {
    let n = match n.split_once('.') {
        Some(("patch_embed", k)) => format!("patch_embed.proj.{k}"),
        Some(("merger", k)) if k.starts_with("linear_fc1") => k.replacen("linear_fc1", "linear_proj.0", 1),
        Some(("merger", k)) if k.starts_with("linear_fc2") => k.replacen("linear_fc2", "linear_proj.2", 1),
        _ => n.to_string(),
    };
    format!("vision.{n}")
}

impl Tower {
    pub fn load(model: &Arc<CmfModel>) -> Result<Self, String> {
        let p = model.header.provenance.as_ref().and_then(|p| p.get(crate::ling3::ARCH_NAME)).ok_or("ling3: no settings in the header")?;
        let mut vis = VisionTower::named_device(model, &p["vision_config"], &name)?;
        vis.run = TOGETHER;
        let ip = p.get("processor").cloned().unwrap_or(Value::Null);
        let tri = |k: &str, d: [f32; 3]| [0, 1, 2].map(|i| ip[k][i].as_f64().map_or(d[i], |v| v as f32));
        let count = |k: &str, d: usize| ip[k].as_u64().map_or(d, |v| v as usize);
        let id = |k: &str, d: u32| p[k].as_u64().map_or(d, |v| v as u32);
        Ok(Self {
            out: vis.out_rows(),
            vis,
            ids: [id("image_start_token_id", 157158), id("image_token_id", 157157), id("image_end_token_id", 157159)],
            mean: tri("image_mean", [0.48145466, 0.4578275, 0.40821073]),
            std: tri("image_std", [0.26862954, 0.261_302_6, 0.275_777_1]),
            pixels: (count("min_pixels", 4096), count("max_pixels", 4_194_304)),
        })
    }

    /// The pixels of a row.
    pub fn cell(&self) -> usize {
        (self.vis.patch_size * self.vis.merge).pow(2)
    }

    /// A picture as the tower takes it: its patches and how many down and across. `most` caps its pixels.
    pub fn patches(&self, img: &RgbFrame, most: usize) -> Result<(Vec<f32>, usize, usize), String> {
        let (p, m) = (self.vis.patch_size, self.vis.merge);
        let (h, w) = crate::lfm3_vl::smart_resize(img.height, img.width, p * m, self.pixels.0, most.clamp(self.pixels.0, self.pixels.1))?;
        let img = if (h, w) == (img.height, img.width) { img.clone() } else { crate::egemma2_vision::resize_bicubic_aa(img, h, w) };
        let tab: [[f32; 256]; 3] = [0, 1, 2].map(|c| std::array::from_fn(|v| (v as f32 / 255.0 - self.mean[c]) / self.std[c]));
        let chw: Vec<f32> = (0..3).flat_map(|c| img.data.iter().skip(c).step_by(3).map(|&v| tab[c][v as usize]).collect::<Vec<_>>()).collect();
        let cfg = crate::mimo_vision::MimoProcessorConfig { patch_size: p, merge_size: m, temporal_patch_size: self.vis.temporal_patch, ..Default::default() };
        // a picture is a film of equal frames
        let frames = vec![chw.as_slice(); self.vis.temporal_patch];
        let (patches, _, gh, gw) = crate::mimo_vision::patchify(&frames, h, w, &cfg)?;
        Ok((patches, gh, gw))
    }

    /// The rows of one picture of `gh` x `gw` patches: `[gh * gw / 4, out]`, and how many down and across.
    pub fn forward(&self, patches: &[f32], gh: usize, gw: usize) -> (Vec<f32>, usize, usize) {
        let rows = self.vis.forward(patches, gh, gw).0;
        (rows, gh / self.vis.merge, gw / self.vis.merge)
    }
}
