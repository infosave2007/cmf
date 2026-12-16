//! Qwen4-35B-A3B's images: the vision sidecar beside the model file and a prompt's image rows.
//!
//! The checkpoint's tower is Qwen3-VL's (`qwen3vis`: 27 blocks at 1152 over 16×16 patches, a 2×2 merger to the
//! text model's 2048, no deepstack); `cortiq convert --vision-sidecar` writes it once for every quant of the model
//! as `qwen4-35b-a3b.vision.cmf`, found beside the model file ([`sidecar_path`]).
//!
//! A prompt with images follows the reference (`Qwen4MoeModel.forward`): the chat template renders an image as
//! `<|vision_start|><|image_pad|><|vision_end|>`, the pad is repeated once per merged patch, and
//! - the input embedding of every pad position is the tower's row for it (`masked_scatter`) — [`Media::apply`];
//! - the n-gram table still reads the token ids, the pads included (`ple_input_ids = input_ids`);
//! - the rotary positions are interleaved MRoPE (sections t 11, h 11, w 10): a pad at merged cell (y, x) of an
//!   image that starts at running position s sits at (s, s + y, s + x), the text after it resumes at
//!   s + max(h, w) ([`crate::sensenova::mrope_positions`], shifted so the last token sits at its plain index:
//!   rotary sees only differences, so decode needs no offset).
//!
//! The pixels go through `Qwen2VLImageProcessor` as the sidecar records it (bicubic resize to multiples of 32 within
//! the pixel limits, mean 0.5 std 0.5), with the run's own ceiling [`max_pixels`] below the processor's 16 MP.

use cortiq_core::CmfModel;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The vision sidecar of a Qwen4 model and its image settings.
pub struct Vision {
    pub file: Arc<CmfModel>,
    tower: Mutex<Option<Arc<crate::qwen3vis::VisionTower>>>,
    min_pixels: usize,
    max_pixels: usize,
    mean: [f32; 3],
    std: [f32; 3],
    rescale: f32,
    /// `<|image_pad|>`.
    pub image_id: u32,
    /// The text model's MRoPE sections `[t, h, w]`.
    pub sections: [usize; 3],
}

/// Where a model's vision sidecar is: `CMF_QWEN_VISION` (empty: none), else beside the model as `<model>.vision.cmf`
/// or `<model>.vis.cmf`, or the family's (`qwen4-35b-a3b-nvfp4.cmf` → `qwen4-35b-a3b.vision.cmf`, as the model pages
/// ship it).
pub fn sidecar_path(model: &Path) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("CMF_QWEN_VISION") {
        let p = p.trim();
        return (!p.is_empty()).then(|| PathBuf::from(p));
    }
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

/// The run's ceiling on an image's pixels (`CMF_QWEN_IMAGE_MAX_PIXELS`, default 1 048 576 = 1024 merged tokens);
/// the processor's own limit (16 MP) still applies above it. A request's `image_max_pixels` lowers it further.
pub fn max_pixels() -> usize {
    std::env::var("CMF_QWEN_IMAGE_MAX_PIXELS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 1024)
        .unwrap_or(1 << 20)
}

impl Vision {
    /// Open a sidecar written by `cortiq convert --vision-sidecar`.
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = Arc::new(CmfModel::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
        let v = file
            .header
            .provenance
            .as_ref()
            .and_then(|p| p.get("qwen4_vision"))
            .cloned()
            .ok_or_else(|| format!("{}: not a Qwen4 vision sidecar (`cortiq convert --vision-sidecar`)", path.display()))?;
        let p = &v["processor"];
        let px = |k: &str, alt: &str| {
            p.get(k)
                .and_then(Value::as_u64)
                .or_else(|| p.pointer(alt).and_then(Value::as_u64))
                .map(|v| v as usize)
                .ok_or_else(|| format!("vision sidecar processor: missing {k}"))
        };
        let tri = |k: &str| -> Result<[f32; 3], String> {
            let a = p.get(k).and_then(Value::as_array).filter(|a| a.len() == 3).ok_or_else(|| format!("vision sidecar processor: {k}"))?;
            Ok([0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32))
        };
        let sec = v["mrope_section"].as_array().filter(|a| a.len() == 3).ok_or("vision sidecar: no mrope_section")?;
        Ok(Self {
            min_pixels: px("min_pixels", "/size/shortest_edge")?,
            max_pixels: px("max_pixels", "/size/longest_edge")?,
            mean: tri("image_mean")?,
            std: tri("image_std")?,
            rescale: p.get("rescale_factor").and_then(Value::as_f64).unwrap_or(1.0 / 255.0) as f32,
            image_id: v
                .pointer("/config/image_token_id")
                .or_else(|| v.get("image_token_id"))
                .and_then(Value::as_u64)
                .ok_or("vision sidecar: no image_token_id")? as u32,
            sections: [0, 1, 2].map(|i| sec[i].as_u64().unwrap_or(0) as usize),
            tower: Mutex::new(None),
            file,
        })
    }

    /// The tower, built on the first image and kept: its GEMMs and attention on the card when the run has one
    /// (`qwen3vis::VisionTower::from_cmf_device`, each step falling back to the host when refused).
    pub fn tower(&self) -> Result<Arc<crate::qwen3vis::VisionTower>, String> {
        let mut g = self.tower.lock().unwrap();
        if let Some(t) = g.as_ref() {
            return Ok(t.clone());
        }
        let t0 = std::time::Instant::now();
        let t = Arc::new(if crate::gpu::enabled_here() {
            crate::qwen3vis::VisionTower::from_cmf_device(&self.file)?
        } else {
            crate::qwen3vis::VisionTower::from_cmf(&self.file)?
        });
        tracing::info!("qwen4 vision: tower loaded from {} in {:.2}s", self.file.path.display(), t0.elapsed().as_secs_f64());
        *g = Some(t.clone());
        Ok(t)
    }
}

/// The vision sidecar of a Qwen4 MoE model file, opened once a path; None for another model or without a sidecar.
pub fn for_model(model: &CmfModel) -> Option<Arc<Vision>> {
    // the Qwen4 stack (`qwen4_exp`); the tower's merger width is checked against the model's at the first image
    if model.header.arch.qwen4_exp.is_none() {
        return None;
    }
    static OPEN: Mutex<Vec<(PathBuf, Option<Arc<Vision>>)>> = Mutex::new(Vec::new());
    let mut g = OPEN.lock().unwrap();
    if let Some((_, v)) = g.iter().find(|(p, _)| *p == model.path) {
        return v.clone();
    }
    let v = sidecar_path(&model.path).and_then(|p| match Vision::open(&p) {
        Ok(v) => {
            tracing::info!("qwen4 vision: images on, the tower in {}", p.display());
            Some(Arc::new(v))
        }
        Err(e) => {
            tracing::warn!("qwen4 vision: {e}; images off");
            None
        }
    });
    g.push((model.path.clone(), v.clone()));
    v
}

/// Whether `model` is a Qwen4 MoE file with a vision sidecar beside it.
pub fn has_vision(model: &CmfModel) -> bool {
    for_model(model).is_some()
}

/// A prompt's images: the tower's rows of its pad positions and the prompt's MRoPE positions.
pub struct Media {
    /// The prompt's ids, pads included.
    ids: Vec<u32>,
    pub hidden: usize,
    /// `(first position, tokens)` of each image, in prompt order.
    spans: Vec<(usize, usize)>,
    /// The spans' rows one after another, `hidden` floats a token.
    rows: Vec<f32>,
    /// Every prompt position's (t, h, w).
    pub mrope: Vec<[i64; 3]>,
    pub sections: [usize; 3],
}

impl Media {
    /// Overwrite the rows of `emb` (positions `pos0..`) that are image pads with the tower's rows.
    pub fn apply(&self, pos0: usize, emb: &mut [f32]) {
        let h = self.hidden;
        let n = emb.len() / h;
        let mut at = 0usize;
        for &(first, count) in &self.spans {
            let lo = first.max(pos0);
            let hi = (first + count).min(pos0 + n);
            for p in lo..hi {
                let src = (at + p - first) * h;
                emb[(p - pos0) * h..(p - pos0 + 1) * h].copy_from_slice(&self.rows[src..src + h]);
            }
            at += count;
        }
    }

    /// Whether the sequence `history` (positions `0..pos0`) followed by `ids` is this prompt or a part of it, or
    /// goes on from it (decode): only then do its rows and positions apply.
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

    /// A prompt's images made by hand, for the stack's tests.
    #[cfg(test)]
    pub(crate) fn for_test(ids: Vec<u32>, hidden: usize, spans: Vec<(usize, usize)>, rows: Vec<f32>, mrope: Vec<[i64; 3]>, sections: [usize; 3]) -> Self {
        Media { ids, hidden, spans, rows, mrope, sections }
    }

    /// The tower's row of position `pos` when it is an image pad of this prompt.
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

    /// Image tokens in the prompt.
    pub fn tokens(&self) -> usize {
        self.spans.iter().map(|s| s.1).sum()
    }
}

/// A prompt ready for the model: its ids and, with images, their rows and positions.
pub struct Prepared {
    pub token_ids: Vec<u32>,
    pub media: Option<Arc<Media>>,
}

/// [`prepare`] with the pipeline's own sidecar.
pub fn prepare_for_pipeline(
    pipeline: &mut crate::Pipeline,
    messages: &[Value],
    tools: Option<&[Value]>,
    thinking: Option<bool>,
    image_max_pixels: Option<usize>,
) -> Result<Prepared, String> {
    let vision = pipeline.qwen4_vision().ok_or("this Qwen4 file has no vision sidecar beside it (qwen4-35b-a3b.vision.cmf)")?;
    prepare(&vision, pipeline, messages, tools, thinking, image_max_pixels)
}

/// Whether any message carries an image part.
pub fn has_media(messages: &[Value]) -> Result<bool, String> {
    Ok(!crate::sensenova::normalize(messages)?.1.is_empty())
}

/// Render `messages`, run each image through the tower, repeat every `<|image_pad|>` once per merged patch and
/// collect the rows and MRoPE positions. `image_max_pixels` lowers the run's ceiling for this request.
pub fn prepare(
    vision: &Vision,
    pipeline: &mut crate::Pipeline,
    messages: &[Value],
    tools: Option<&[Value]>,
    thinking: Option<bool>,
    image_max_pixels: Option<usize>,
) -> Result<Prepared, String> {
    let (messages, items) = crate::sensenova::normalize(messages)?;
    let tok = pipeline.tokenizer.clone();
    if items.is_empty() {
        return Ok(Prepared { token_ids: tok.try_apply_chat_template_json(&messages, tools, thinking)?, media: None });
    }
    let text = tok.render_chat_json(&messages, tools, thinking).ok_or("Qwen4: the chat template failed to render")?;
    const PAD: &str = "<|image_pad|>";
    if tok.encode(PAD) != [vision.image_id] {
        return Err(format!("Qwen4: {PAD} is not token {} in this tokenizer", vision.image_id));
    }
    let tower = vision.tower()?;
    let h = pipeline.hidden_size;
    if tower.out_hidden != h {
        return Err(format!("Qwen4: the vision merger gives {} wide rows, the text model takes {h}", tower.out_hidden));
    }
    let prof = std::env::var_os("CMF_QWEN_PROF").is_some() || std::env::var_os("CMF_SN_PROF").is_some();
    let (p, m) = (tower.patch_size, tower.merge);
    let factor = p * m;
    let ceiling = image_max_pixels.map_or(max_pixels(), |v| v.min(max_pixels())).min(vision.max_pixels).max(vision.min_pixels);
    let mut sources = items.into_iter();
    let mut expanded = String::with_capacity(text.len());
    let mut media_rows: Vec<f32> = Vec::new();
    let mut grids: Vec<(usize, usize)> = Vec::new();
    let mut rest = text.as_str();
    while let Some(at) = rest.find(PAD) {
        expanded.push_str(&rest[..at]);
        rest = &rest[at + PAD.len()..];
        let source = sources.next().ok_or("Qwen4: more image placeholders than images")?;
        let t0 = std::time::Instant::now();
        let frame = crate::media::decode_rgb(&crate::media::load_image_bytes(&source)?)?;
        let (hb, wb) = crate::lfm3_vl::smart_resize(frame.height, frame.width, factor, vision.min_pixels, ceiling)?;
        let resized = if (hb, wb) == (frame.height, frame.width) { frame.clone() } else { crate::egemma2_vision::resize_bicubic_aa(&frame, hb, wb) };
        let plane = hb * wb;
        let mut chw = vec![0f32; 3 * plane];
        for c in 0..3 {
            let mean = vision.mean[c] / vision.rescale;
            let sd = vision.std[c] / vision.rescale;
            for (i, px) in resized.data.chunks_exact(3).enumerate() {
                chw[c * plane + i] = (px[c] as f32 - mean) / sd;
            }
        }
        let cfg = crate::mimo_vision::MimoProcessorConfig { patch_size: p, merge_size: m, temporal_patch_size: tower.temporal_patch, ..Default::default() };
        let frames: Vec<&[f32]> = (0..tower.temporal_patch).map(|_| chw.as_slice()).collect();
        let (patches, _gt, gh, gw) = crate::mimo_vision::patchify(&frames, hb, wb, &cfg)?;
        // the model fills the card: its expert arena makes the tower's room, and gets it back with the prompt
        // (and a run without the CUDA path is refused here, before the tower runs for nothing)
        let t_pic = t0.elapsed().as_secs_f64();
        let release = pipeline.qwen4_vision_room(tower.device_bytes(gh * gw) + (256 << 20))?;
        let t_room = t0.elapsed().as_secs_f64() - t_pic;
        let t1 = std::time::Instant::now();
        let (rows, _deep) = tower.forward(&patches, gh, gw);
        let t_tower = t1.elapsed().as_secs_f64();
        if release {
            crate::gpu::vision_release();
        }
        let tokens = gh * gw / (m * m);
        if rows.len() != tokens * h || rows.iter().any(|v| !v.is_finite()) {
            return Err("Qwen4: the vision tower gave rows of the wrong count or not finite".into());
        }
        // `CMF_QWEN_VISION_DUMP=<dir>`: the tower's input patches and output rows of each image, f32 little endian,
        // with the grid, for a check against a reference tower
        if let Some(dir) = std::env::var_os("CMF_QWEN_VISION_DUMP").map(PathBuf::from) {
            let k = grids.len();
            let write = |name: String, v: &[f32]| {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(dir.join(name), bytes).map_err(|e| format!("CMF_QWEN_VISION_DUMP: {e}"))
            };
            write(format!("pixels_{k}.f32"), &patches)?;
            write(format!("rows_{k}.f32"), &rows)?;
            std::fs::write(dir.join(format!("grid_{k}.json")), format!("{{\"t\":1,\"h\":{gh},\"w\":{gw}}}"))
                .map_err(|e| format!("CMF_QWEN_VISION_DUMP: {e}"))?;
        }
        if prof {
            eprintln!(
                "qwen4 vision: image {} {}x{} resized to {wb}x{hb}, {tokens} tokens: picture {:.3} s, card {:.3} s, tower {:.3} s{}",
                grids.len(),
                frame.width,
                frame.height,
                t_pic,
                t_room,
                t_tower,
                match (crate::gpu::enabled_here(), release) {
                    (false, _) => "",
                    (true, true) => " (its buffers left the card)",
                    (true, false) => " (it stays on the card)",
                }
            );
        }
        expanded.push_str(&PAD.repeat(tokens));
        media_rows.extend(rows);
        grids.push((gh / m, gw / m));
    }
    expanded.push_str(rest);
    if sources.next().is_some() {
        return Err("Qwen4: the template rendered fewer placeholders than images".into());
    }
    let ids = tok.with_bos(tok.encode(&expanded));
    let mut spans = Vec::new();
    let mut mspans = Vec::new();
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] != vision.image_id {
            i += 1;
            continue;
        }
        let (gh, gw) = *grids.get(spans.len()).ok_or("Qwen4: more image tokens than images")?;
        if i + gh * gw > ids.len() || ids[i..i + gh * gw].iter().any(|&t| t != vision.image_id) {
            return Err("Qwen4: an image span is shorter than its grid".into());
        }
        spans.push((i, gh * gw));
        mspans.push((i, 1, gh, gw));
        i += gh * gw;
    }
    if spans.len() != grids.len() || spans.iter().map(|s| s.1).sum::<usize>() * h != media_rows.len() {
        return Err("Qwen4: placeholder and image row counts differ".into());
    }
    let mrope = crate::sensenova::mrope_positions(ids.len(), &mspans);
    // and the prompt's ids with every position's (t, h, w), for a check against the reference's rope index
    if let Some(dir) = std::env::var_os("CMF_QWEN_VISION_DUMP").map(PathBuf::from) {
        let json = serde_json::json!({"ids": ids, "mrope": mrope, "grids": grids});
        std::fs::write(dir.join("prompt.json"), json.to_string()).map_err(|e| format!("CMF_QWEN_VISION_DUMP: {e}"))?;
    }
    Ok(Prepared {
        token_ids: ids.clone(),
        media: Some(Arc::new(Media { ids, hidden: h, spans, rows: media_rows, mrope, sections: vision.sections })),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_rows_land_on_their_positions_across_chunks() {
        let h = 2;
        let m = Media { ids: vec![7, 9, 9, 7, 7, 9], hidden: h, spans: vec![(1, 2), (5, 1)], rows: vec![1., 1., 2., 2., 3., 3.], mrope: Vec::new(), sections: [11, 11, 10] };
        // chunk 0..3 holds the first image's two rows at 1 and 2
        let mut a = vec![0f32; 3 * h];
        m.apply(0, &mut a);
        assert_eq!(a, [0., 0., 1., 1., 2., 2.]);
        // chunk 2..6: the second row of the first image at 2, the second image at 5
        let mut b = vec![9f32; 4 * h];
        m.apply(2, &mut b);
        assert_eq!(b, [2., 2., 9., 9., 9., 9., 3., 3.]);
        assert_eq!(m.tokens(), 3);
        assert_eq!(m.row(2), Some(&[2f32, 2.][..]));
        assert_eq!(m.row(5), Some(&[3f32, 3.][..]));
        assert_eq!(m.row(3), None);
        // the prompt in chunks, then decode past it: covered; another prompt: not
        assert!(m.covers(&[], &[7, 9, 9], 0));
        assert!(m.covers(&[7, 9, 9], &[7, 7, 9], 3));
        assert!(m.covers(&[7, 9, 9, 7, 7, 9, 42], &[5], 7));
        assert!(!m.covers(&[], &[7, 9, 8], 0));
        assert!(!m.covers(&[7, 9, 9, 7, 1, 9], &[5], 6));
    }

    #[test]
    fn sidecar_is_found_by_the_family_name() {
        let dir = std::env::temp_dir().join(format!("q4vis-path-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("qwen4-35b-a3b-nvfp4.cmf");
        assert_eq!(sidecar_path(&model), None);
        std::fs::write(dir.join("qwen4-35b-a3b.vision.cmf"), b"x").unwrap();
        assert_eq!(sidecar_path(&model), Some(dir.join("qwen4-35b-a3b.vision.cmf")));
        std::fs::write(dir.join("qwen4-35b-a3b-nvfp4.vision.cmf"), b"x").unwrap();
        assert_eq!(sidecar_path(&model), Some(dir.join("qwen4-35b-a3b-nvfp4.vision.cmf")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
