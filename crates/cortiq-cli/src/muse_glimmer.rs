//! Muse Glimmer 1.5 (`muse_glimmer`, Meta): the text model onto the ordinary
//! dense stack, with nothing left for the engine to special-case but the
//! layers that carry no rotary position.
//!
//! What the reference computes and how the file says it, every fold exact:
//!
//!   embed        x̂ = x / rms(x), weightless, eps `rms_norm_eps`
//!                → the table's rows are stored normalized; `rms(x)` per row is
//!                  kept as `model.embed_tokens.row_rms`, because the DFlash 2
//!                  drafter reads the rows before that norm
//!   norms        x̂·(1 + w), and the last one x̂·w → every gain stored final
//!   branch norms the same with eps `post_norm_eps` (1e-8), where the file has
//!                one eps → the branch's last matrix is scaled by
//!                s = √(rms_norm_eps / post_norm_eps): s·x/√(s²·ms + e) is
//!                x/√(ms + e/s²)
//!   Q, K         weightless per-head norm, Q × `qk_scale_factor` → `q_norm`
//!                and `k_norm` of constant gains
//!   gate         σ(G·x) over the attention output, element by element → G's
//!                rows ride in `q_proj` (Qwen3.5's layout, as Ripple's do)
//!   logits       c·tanh(m·z/c) → `logit_multiplier` m, `final_logit_softcapping` c

use crate::convert::{TensorMeta, build_arch, encode_f16, open_safetensors, to_f32};
use cortiq_core::ModelArch;
use cortiq_core::format::{CMF_VERSION, CmfHeader, TensorSpec};
use cortiq_core::types::{QuantType, TensorDtype};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub(crate) const ARCH: &str = "muse_glimmer";
pub(crate) const ROW_RMS: &str = "model.embed_tokens.row_rms";

pub(crate) fn is_config(model_type: &str, text_model_type: &str) -> bool {
    model_type.eq_ignore_ascii_case(ARCH) || text_model_type.eq_ignore_ascii_case("muse_glimmer_text")
}

/// Whether `dir` is a Muse Glimmer checkpoint.
pub(crate) fn detect_dir(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .is_some_and(|c| is_config(c.get("model_type").and_then(|v| v.as_str()).unwrap_or(""), ""))
}

/// The layers without rotary position (`layer_rope_theta` 0). Refuses a config
/// the folds above do not describe.
pub(crate) fn no_rope_layers(tc: &serde_json::Value, n_layers: usize) -> anyhow::Result<Vec<bool>> {
    let num = |k: &str| tc.get(k).and_then(|v| v.as_f64());
    let rope = tc.get("rope_parameters");
    let theta = rope
        .and_then(|r| r.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .ok_or_else(|| anyhow::anyhow!("muse_glimmer: rope_parameters.rope_theta missing"))?;
    anyhow::ensure!(
        rope.and_then(|r| r.get("rope_type")).and_then(|v| v.as_str()).unwrap_or("default") == "default",
        "muse_glimmer: only the default rotary positions are supported"
    );
    anyhow::ensure!(
        tc.get("attention_bias").and_then(|v| v.as_bool()) != Some(true),
        "muse_glimmer: attention biases are not supported"
    );
    for k in ["qk_scale_factor", "output_multiplier", "final_logit_softcapping", "rms_norm_eps", "post_norm_eps"] {
        anyhow::ensure!(num(k).is_some_and(|v| v.is_finite() && v > 0.0), "muse_glimmer: config needs a positive {k}");
    }
    let per_layer = tc
        .get("layer_rope_theta")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow::anyhow!("muse_glimmer: config has no layer_rope_theta"))?;
    anyhow::ensure!(per_layer.len() == n_layers, "muse_glimmer: layer_rope_theta names {} layers of {n_layers}", per_layer.len());
    per_layer
        .iter()
        .enumerate()
        .map(|(li, v)| match v.as_f64() {
            Some(t) if t == 0.0 => Ok(true),
            // the reference rotates by the global base whatever the layer names
            Some(t) if t == theta => Ok(false),
            _ => anyhow::bail!("muse_glimmer: layer {li} names rope base {v}, the model's is {theta}"),
        })
        .collect()
}

/// Text only: the vision tower, its adapter and projection stay out.
pub(crate) fn canon(raw: &str) -> Option<String> {
    if raw == "lm_head.weight" {
        return Some(raw.to_string());
    }
    let rest = raw.strip_prefix("model.language_model.").or_else(|| {
        raw.strip_prefix("model.").filter(|r| !r.starts_with("vision_"))
    })?;
    Some(format!("model.{}", rest.replace(".self_attn.gate_proj.", ".self_attn.g_proj.")))
}

fn text<'a>(config: &'a serde_json::Value, k: &str) -> anyhow::Result<f64> {
    config
        .get("text_config")
        .unwrap_or(config)
        .get(k)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| anyhow::anyhow!("muse_glimmer: config has no {k}"))
}

/// One tensor the file stores otherwise than the checkpoint does: its values,
/// and the small tensors it brings along (kept f32).
pub(crate) struct Folded {
    pub vals: Vec<f32>,
    /// The tensor itself stays f32 (a norm's gain).
    pub exact: bool,
    pub beside: Vec<(String, Vec<f32>)>,
}

pub(crate) fn fold(
    arch: &ModelArch,
    config: &serde_json::Value,
    name: &str,
    dtype: &str,
    shape: &[usize],
    bytes: &[u8],
) -> anyhow::Result<Option<Folded>> {
    if arch.arch_name != ARCH {
        return Ok(None);
    }
    let gain = |beside| -> anyhow::Result<Option<Folded>> {
        let vals = to_f32(dtype, bytes)?.iter().map(|w| 1.0 + w).collect();
        Ok(Some(Folded { vals, exact: true, beside }))
    };
    if name == "model.norm.weight" {
        return Ok(Some(Folded { vals: to_f32(dtype, bytes)?, exact: true, beside: Vec::new() }));
    }
    if name == "model.embed_tokens.weight" {
        let mut vals = to_f32(dtype, bytes)?;
        let hs = shape[1];
        let mut rms = Vec::with_capacity(shape[0]);
        for row in vals.chunks_exact_mut(hs) {
            let ms = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / hs as f64;
            let r = (ms + arch.rms_norm_eps).sqrt();
            row.iter_mut().for_each(|v| *v = (*v as f64 / r) as f32);
            rms.push(r as f32);
        }
        return Ok(Some(Folded { vals, exact: false, beside: vec![(ROW_RMS.to_string(), rms)] }));
    }
    if name.ends_with(".input_layernorm.weight") {
        // the attention's weightless norms, once a layer
        let p = name.trim_end_matches("input_layernorm.weight");
        let q = text(config, "qk_scale_factor")? as f32;
        return gain(vec![
            (format!("{p}self_attn.q_norm.weight"), vec![q; arch.head_dim]),
            (format!("{p}self_attn.k_norm.weight"), vec![1.0; arch.head_dim]),
        ]);
    }
    if [".pre_feedforward_layernorm.weight", ".post_attention_layernorm.weight", ".post_feedforward_layernorm.weight"]
        .iter()
        .any(|s| name.ends_with(s))
    {
        return gain(Vec::new());
    }
    if name.ends_with(".self_attn.o_proj.weight") || name.ends_with(".mlp.down_proj.weight") {
        let s = branch_scale(arch.rms_norm_eps, text(config, "post_norm_eps")?);
        let vals = to_f32(dtype, bytes)?.iter().map(|&v| (v as f64 * s) as f32).collect();
        return Ok(Some(Folded { vals, exact: false, beside: Vec::new() }));
    }
    Ok(None)
}

/// What a branch's last matrix is multiplied by for its output norm, run with
/// `eps`, to be the norm the model has with `post_eps`.
fn branch_scale(eps: f64, post_eps: f64) -> f64 {
    (eps / post_eps).sqrt()
}

/// The release's own sampling (`generation_config.json`: T 1.0, top-p 0.95,
/// top-k 64) as the file's defaults. None when it samples nothing.
pub(crate) fn sampling(gen_cfg: &serde_json::Value) -> Option<serde_json::Value> {
    if gen_cfg.get("do_sample").and_then(|v| v.as_bool()) != Some(true) {
        return None;
    }
    let mut out = serde_json::Map::new();
    for k in ["temperature", "top_p", "top_k"] {
        if let Some(v) = gen_cfg.get(k).filter(|v| v.is_number()) {
            out.insert(k.into(), v.clone());
        }
    }
    (!out.is_empty()).then_some(serde_json::Value::Object(out))
}

/// Write the vision sidecar of a Muse Glimmer checkpoint directory (`config.json`, `processor_config.json` and the shard
/// with `model.vision_*`) to `output`. One tower serves every quant of the model: the runtime finds it beside the model
/// file (`cortiq_engine::muse_vision`). The matrices stay f16 (the release's are bf16), the norms, the biases and the
/// position table are f32; a block's q, k and v become one `[3 hidden, hidden]` matrix, which the runtime multiplies once.
pub(crate) fn write_vision_sidecar(dir: &Path, output: &Path) -> anyhow::Result<PathBuf> {
    let read_json = |name: &str| -> anyhow::Result<serde_json::Value> {
        let p = dir.join(name);
        Ok(serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))?)?)
    };
    let config = read_json("config.json")?;
    let processor = read_json("processor_config.json")?;
    let processor = processor.get("image_processor").cloned().ok_or_else(|| anyhow::anyhow!("vision sidecar: processor_config.json has no image_processor"))?;
    let settings = serde_json::json!({ "config": config, "processor": processor });
    // what the runtime refuses, the converter refuses first
    let cfg = cortiq_engine::muse_vision::Config::from_json(&settings).map_err(|e| anyhow::anyhow!(e))?;
    for (at, want) in [("/vision_config/hidden_act", "gelu"), ("/projector_hidden_act", "gelu")] {
        anyhow::ensure!(config.pointer(at).and_then(|v| v.as_str()) == Some(want), "vision sidecar: {at} is not {want}");
    }
    let index = read_json("model.safetensors.index.json")?;
    let mut files: Vec<String> = index
        .get("weight_map")
        .and_then(|m| m.as_object())
        .ok_or_else(|| anyhow::anyhow!("vision sidecar: the index has no weight_map"))?
        .iter()
        .filter(|(k, _)| k.starts_with("model.vision_"))
        .filter_map(|(_, f)| f.as_str().map(str::to_owned))
        .collect();
    files.sort();
    files.dedup();
    let sources = files.iter().map(|f| open_safetensors(&dir.join(f))).collect::<anyhow::Result<Vec<_>>>()?;
    let mut left: HashMap<&str, (usize, &TensorMeta)> = HashMap::new();
    for (i, src) in sources.iter().enumerate() {
        left.extend(src.tensors.iter().filter_map(|m| Some((m.name.strip_prefix("model.vision_")?, (i, m)))));
    }
    let mut take = |name: &str, shape: &[usize]| -> anyhow::Result<Vec<f32>> {
        let (i, m) = left.remove(name).ok_or_else(|| anyhow::anyhow!("vision sidecar: no tensor model.vision_{name}"))?;
        anyhow::ensure!(m.shape == shape, "vision sidecar: {} is {:?}, {shape:?} expected", m.name, m.shape);
        let v = to_f32(&m.dtype, sources[i].bytes(m)).map_err(|e| anyhow::anyhow!("{}: {e}", m.name))?;
        anyhow::ensure!(v.iter().all(|x| x.is_finite() && x.abs() < 65504.0), "vision sidecar: {} holds a value f16 has not", m.name);
        Ok(v)
    };
    let half = |name: String, shape: &[usize], v: &[f32]| TensorSpec { name, dtype: TensorDtype::F16, shape: shape.to_vec(), data: encode_f16(v) };
    let full = |name: String, shape: &[usize], v: &[f32]| TensorSpec {
        name,
        dtype: TensorDtype::F32,
        shape: shape.to_vec(),
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    let (d, inter) = (cfg.hidden, cfg.inter);
    let mut tensors = Vec::new();
    let px = 3 * cfg.temporal * cfg.patch * cfg.patch;
    tensors.push(full("vis.patch.weight".into(), &[d, px], &take("tower.patch_embedder.patch_embedding.weight", &[d, px])?));
    let cells = cfg.grid_side * cfg.grid_side;
    tensors.push(full("vis.pos.weight".into(), &[cells, d], &take("tower.patch_embedder.position_embedding_table.weight", &[cells, d])?));
    for n in ["ln_pre", "ln_post"] {
        for e in ["weight", "bias"] {
            tensors.push(full(format!("vis.{n}.{e}"), &[d], &take(&format!("tower.{n}.{e}"), &[d])?));
        }
    }
    for i in 0..cfg.full.len() {
        let (from, to) = (format!("tower.layers.{i}"), format!("vis.blocks.{i}"));
        for n in ["norm1", "norm2"] {
            for e in ["weight", "bias"] {
                tensors.push(full(format!("{to}.{n}.{e}"), &[d], &take(&format!("{from}.{n}.{e}"), &[d])?));
            }
        }
        let (mut w, mut b) = (Vec::with_capacity(3 * d * d), Vec::with_capacity(3 * d));
        for n in ["q_proj", "k_proj", "v_proj"] {
            w.extend(take(&format!("{from}.attn.{n}.weight"), &[d, d])?);
            b.extend(take(&format!("{from}.attn.{n}.bias"), &[d])?);
        }
        tensors.push(half(format!("{to}.attn.qkv.weight"), &[3 * d, d], &w));
        tensors.push(full(format!("{to}.attn.qkv.bias"), &[3 * d], &b));
        for (n, rows, cols) in [("attn.proj", d, d), ("mlp.fc1", inter, d), ("mlp.fc2", d, inter)] {
            tensors.push(half(format!("{to}.{n}.weight"), &[rows, cols], &take(&format!("{from}.{n}.weight"), &[rows, cols])?));
            tensors.push(full(format!("{to}.{n}.bias"), &[rows], &take(&format!("{from}.{n}.bias"), &[rows])?));
        }
    }
    let wide = d * cfg.merge * cfg.merge;
    for (from, to, rows, cols) in [
        ("adapter.fc1.weight", "vis.adapter.fc1.weight", cfg.adapter, wide),
        ("adapter.fc2.weight", "vis.adapter.fc2.weight", cfg.adapter, cfg.adapter),
        ("projection.weight", "vis.projection.weight", cfg.text_hidden, cfg.adapter),
    ] {
        tensors.push(half(to.into(), &[rows, cols], &take(from, &[rows, cols])?));
    }
    drop(take);
    anyhow::ensure!(left.is_empty(), "vision sidecar: tensors this tower does not have: {:?}", left.keys().take(4).collect::<Vec<_>>());
    let header = CmfHeader {
        format: "cmf".into(),
        version: CMF_VERSION,
        arch: build_arch(&config)?,
        quant_type: QuantType::F16,
        provenance: Some(serde_json::json!({
            "kind": "muse_vision_sidecar",
            "source": "meta-models/Muse-Glimmer-1.5-30B",
            "source_files": files,
            "muse_vision": settings,
            "converter": format!("cortiq {}", env!("CARGO_PKG_VERSION")),
        })),
        tokenizer_config: None,
        section_hashes: None,
        skills: Vec::new(),
        shard: None,
        calibration: None,
        routing: None,
        genome: None,
        lineage: Vec::new(),
        router: None,
        segments: Vec::new(),
    };
    if let Some(dir) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    cortiq_core::CmfModel::write(output, &header, &tensors, None, None)?;
    Ok(output.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms_norm(x: &[f64], eps: f64) -> Vec<f64> {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        x.iter().map(|v| v / (ms + eps).sqrt()).collect()
    }

    /// A branch output as small as the two eps differ on: the scaled matrix
    /// under the file's eps is the model's norm under its own.
    #[test]
    fn branch_scale_is_the_other_eps() {
        let x = [3e-4, -1e-3, 2e-5, 7e-4];
        let s = branch_scale(1e-5, 1e-8);
        let scaled: Vec<f64> = x.iter().map(|v| v * s).collect();
        for (a, b) in rms_norm(&scaled, 1e-5).iter().zip(rms_norm(&x, 1e-8)) {
            assert!((a - b).abs() < 1e-12, "{a} {b}");
        }
        assert!((rms_norm(&x, 1e-5)[1] - rms_norm(&x, 1e-8)[1]).abs() > 0.1, "the test must tell the two apart");
    }

    /// A tiny checkpoint with a tower of the release's shape (windows and whole-picture blocks, the widths the cards'
    /// kernels take), its sidecar, and the same rows from the card, where there is one, as from the host.
    #[test]
    fn vision_sidecar_and_its_tower() {
        let dir = std::env::temp_dir().join(format!("cmf_mg_vis_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (d, inter, ad, th, blocks, patch, side) = (128usize, 256usize, 128usize, 128usize, 3usize, 4usize, 4usize);
        let config = serde_json::json!({
            "model_type": "muse_glimmer", "architectures": ["MuseGlimmerForConditionalGeneration"],
            "image_token_id": 7, "projector_hidden_act": "gelu", "projector_hidden_size": ad,
            "text_config": {
                "model_type": "muse_glimmer_text", "hidden_size": th, "num_hidden_layers": 1, "head_dim": 16,
                "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 96, "vocab_size": 128,
                "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87, "hidden_activation": "silu",
                "layer_types": ["full_attention"], "layer_rope_theta": [0], "sliding_window": 8,
                "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                "output_multiplier": 0.2, "final_logit_softcapping": 20.0,
                "max_position_embeddings": 1024, "tie_word_embeddings": false, "attention_bias": false
            },
            "vision_config": {
                "hidden_act": "gelu", "hidden_size": d, "intermediate_size": inter, "layer_norm_eps": 1e-5,
                "layer_types": ["window_attention", "full_attention", "window_attention"], "merge_size": 2,
                "num_attention_heads": 2, "num_hidden_layers": blocks, "patch_size": patch, "patch_temporal": 2,
                "pos_emb_height": side, "pos_emb_width": side, "rope_parameters": {"rope_theta": 10000.0}
            }
        });
        let processor = serde_json::json!({"image_processor": {
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "rescale_factor": 1.0 / 255.0, "max_image_tokens": 4096, "resample": 1
        }});
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut draw = |n: usize, s: f32| -> Vec<f32> {
            let mut one = || {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((seed >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * s
            };
            (0..n).map(|_| one()).collect()
        };
        let mut all: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut put = |name: String, shape: &[usize], near: f32, s: f32| {
            let v = draw(shape.iter().product(), s).into_iter().map(|v| v + near).collect();
            all.push((format!("model.vision_{name}"), shape.to_vec(), v));
        };
        put("tower.patch_embedder.patch_embedding.weight".into(), &[d, 6 * patch * patch], 0.0, 0.1);
        put("tower.patch_embedder.position_embedding_table.weight".into(), &[side * side, d], 0.0, 0.3);
        for n in ["ln_pre", "ln_post"] {
            put(format!("tower.{n}.weight"), &[d], 1.0, 0.2);
            put(format!("tower.{n}.bias"), &[d], 0.0, 0.1);
        }
        for i in 0..blocks {
            let p = format!("tower.layers.{i}");
            for n in ["norm1", "norm2"] {
                put(format!("{p}.{n}.weight"), &[d], 1.0, 0.2);
                put(format!("{p}.{n}.bias"), &[d], 0.0, 0.1);
            }
            for n in ["q_proj", "k_proj", "v_proj", "proj"] {
                put(format!("{p}.attn.{n}.weight"), &[d, d], 0.0, 0.15);
                put(format!("{p}.attn.{n}.bias"), &[d], 0.0, 0.1);
            }
            for (n, rows, cols) in [("fc1", inter, d), ("fc2", d, inter)] {
                put(format!("{p}.mlp.{n}.weight"), &[rows, cols], 0.0, 0.1);
                put(format!("{p}.mlp.{n}.bias"), &[rows], 0.0, 0.1);
            }
        }
        for (n, rows, cols) in [("adapter.fc1.weight", ad, 4 * d), ("adapter.fc2.weight", ad, ad), ("projection.weight", th, ad)] {
            put(n.into(), &[rows, cols], 0.0, 0.1);
        }
        let (mut head, mut data) = (serde_json::Map::new(), Vec::new());
        for (name, shape, v) in &all {
            let from = data.len();
            data.extend(v.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()));
            head.insert(name.clone(), serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [from, data.len()]}));
        }
        let head = serde_json::to_vec(&head).unwrap();
        let file = [&(head.len() as u64).to_le_bytes()[..], &head, &data].concat();
        std::fs::write(dir.join("model-00001-of-00001.safetensors"), file).unwrap();
        let map: serde_json::Map<String, serde_json::Value> = all.iter().map(|(n, ..)| (n.clone(), "model-00001-of-00001.safetensors".into())).collect();
        let index = serde_json::json!({"weight_map": map});
        for (name, v) in [("config.json", &config), ("processor_config.json", &processor), ("model.safetensors.index.json", &index)] {
            std::fs::write(dir.join(name), v.to_string()).unwrap();
        }
        assert!(detect_dir(&dir));
        let vision = write_vision_sidecar(&dir, &dir.join("tiny.vision.cmf")).and_then(|p| cortiq_engine::muse_vision::Vision::open(&p).map_err(|e| anyhow::anyhow!(e))).unwrap();
        let tower = vision.tower().unwrap();
        // 18 x 10 patches: windows of 4 x 4 and the cut ones at two edges, 45 tokens
        let (h, w) = (18 * patch, 10 * patch);
        let data = (0..h * w * 3).map(|i| ((i * 37 + i / 7 * 11) % 256) as u8).collect();
        let picture = cortiq_engine::media::RgbFrame { height: h, width: w, data };
        let host = tower.forward_host(&picture).unwrap();
        assert_eq!(host.len(), 45 * th);
        // read and kept, then from the card; without room for it, through the two slots
        for (turn, keep) in [true, true, false].into_iter().enumerate() {
            let got = tower.forward(&picture, keep).unwrap();
            let (mut dot, mut a2, mut b2, mut worst) = (0f64, 0f64, 0f64, 0f32);
            for (a, b) in host.iter().zip(&got) {
                (dot, a2, b2) = (dot + (a * b) as f64, a2 + (a * a) as f64, b2 + (b * b) as f64);
                worst = worst.max((a - b).abs());
            }
            let cos = dot / (a2 * b2).sqrt();
            assert!(cos > 0.9999 && worst < 0.1, "turn {turn}: cosine {cos}, worst {worst}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sampling_from_the_release() {
        let g = serde_json::json!({"do_sample": true, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "pad_token_id": 200018});
        assert_eq!(super::sampling(&g), Some(serde_json::json!({"temperature": 1.0, "top_p": 0.95, "top_k": 64})));
        assert_eq!(super::sampling(&serde_json::json!({"temperature": 1.0})), None);
    }

    #[test]
    fn names() {
        for (src, dst) in [
            ("model.language_model.embed_tokens.weight", Some("model.embed_tokens.weight")),
            ("model.language_model.norm.weight", Some("model.norm.weight")),
            ("model.language_model.layers.3.self_attn.gate_proj.weight", Some("model.layers.3.self_attn.g_proj.weight")),
            ("model.language_model.layers.3.mlp.gate_proj.weight", Some("model.layers.3.mlp.gate_proj.weight")),
            ("lm_head.weight", Some("lm_head.weight")),
            ("model.vision_tower.ln_pre.weight", None),
            ("model.vision_adapter.fc1.weight", None),
            ("model.vision_projection.weight", None),
        ] {
            assert_eq!(canon(src).as_deref(), dst, "{src}");
        }
    }
}
