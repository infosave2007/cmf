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

use crate::convert::to_f32;
use cortiq_core::ModelArch;

pub(crate) const ARCH: &str = "muse_glimmer";
pub(crate) const ROW_RMS: &str = "model.embed_tokens.row_rms";

pub(crate) fn is_config(model_type: &str, text_model_type: &str) -> bool {
    model_type.eq_ignore_ascii_case(ARCH) || text_model_type.eq_ignore_ascii_case("muse_glimmer_text")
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
