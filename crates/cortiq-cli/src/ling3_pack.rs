//! Ling-3.3-flash (`bailing_moe_v3_vl`) for the packer by parts (`glmloop_pack`).
//!
//! The release is 562 GB of FP8 (E4M3, one f32 multiplier per 128x128 block).
//! Its tensors get the names the `glm_loop` stack reads: `self_attn` for
//! `attention`, `o_proj` for the latent layers' `dense`, `embed_tokens` for
//! `word_embeddings`; the picture projector goes beside the vision tower.
//! What the release leaves in bf16 or f32 (norms, routers, the short
//! convolutions, the decay's constants, the latent layers' head maps, the
//! vision tower) is stored bit for bit; the vocabulary edges and the index's
//! projections are q8_2f, everything else is q4tp, and in the q2tp-v2 file the
//! routed experts' gate and up projections are 2-bit.

use crate::convert::{Quant, TensorMeta};
use crate::glmloop_pack::{JoinOpts, Release, What, finish_header, read_json};
use anyhow::{anyhow, ensure};
use cortiq_core::format::CmfHeader;
use cortiq_core::types::ModelArch;
use serde_json::{Value, json};

/// The text model's own name in the release's config.
pub const ARCH_NAME: &str = "bailing_hybrid";

pub(crate) const LING: Release = Release {
    arch: ARCH_NAME,
    detect: |c| c["text_config"]["model_type"] == ARCH_NAME,
    fp8: |q| q["quant_method"] == "fp8" && q["fmt"] == "e4m3" && q["weight_block_size"] == json!([128, 128]),
    place,
    kinds_of,
    verbatim,
    experts: "num_experts",
    sparse: |tc, l| tc["first_k_dense_replace"].as_u64().is_some_and(|d| l as u64 >= d),
    header,
};

fn place(src: &str, _n_layers: usize) -> Option<(What, String)> {
    if let Some(r) = src.strip_prefix("model.visual.") {
        return Some((What::Vision, format!("vision.{r}")));
    }
    if src.starts_with("linear_proj.") {
        return Some((What::Vision, format!("vision.{src}")));
    }
    let r = match src {
        "lm_head.weight" => return Some((What::Globals, src.into())),
        "model.word_embeddings.weight" => return Some((What::Globals, "model.embed_tokens.weight".into())),
        "model.norm.weight" => return Some((What::Globals, src.into())),
        _ => src.strip_prefix("model.layers.")?,
    };
    let (li, rest) = r.split_once('.')?;
    let rest = match rest {
        "mlp.gate.expert_bias" => "mlp.gate.e_score_correction_bias".into(),
        _ => match rest.strip_prefix("attention.") {
            Some(a) => format!("self_attn.{}", a.replacen("dense.", "o_proj.", 1)),
            None => rest.to_string(),
        },
    };
    Some((What::Layer(li.parse().ok()?), format!("model.layers.{li}.{rest}")))
}

/// What is q8_2f in every file.
fn edge(name: &str) -> bool {
    matches!(name, "model.embed_tokens.weight" | "lm_head.weight") || [".indexer.wq_b.weight", ".indexer.wk.weight", ".indexer.wk_gate.weight"].iter().any(|e| name.ends_with(e))
}

fn kinds_of(name: &str) -> &'static [(&'static str, Quant)] {
    if name.contains(".mlp.experts.") && !name.ends_with(".down_proj.weight") {
        return &[("gu4", Quant::Q4TiledP), ("gu2", Quant::Q2TiledP)];
    }
    if edge(name) { &[("common", Quant::Q8_2f)] } else { &[("common", Quant::Q4TiledP)] }
}

fn verbatim(name: &str, m: &TensorMeta) -> bool {
    matches!(m.dtype.as_str(), "BF16" | "F32") && !edge(name)
}

fn header(o: &JoinOpts, config: &Value, n_exp: usize, kept_ids: serde_json::Map<String, Value>) -> anyhow::Result<CmfHeader> {
    let tc = &config["text_config"];
    let g = |k: &str| tc[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("{ARCH_NAME}: text_config has no {k}"));
    let n_layers = g("num_hidden_layers")?;
    let no = |k: &str| tc[k].is_null() || tc[k] == false || tc[k] == 0;
    ensure!(
        tc["rope_interleave"] == true
            && tc["indexer_rope_interleave"] == true
            && tc["scoring_func"] == "sigmoid"
            && tc["norm_topk_prob"] == true
            && tc["no_kda_lora"] == true
            && tc["kda_safe_gate"] == true
            && tc["index_weighted_pooling"] == true
            && tc["index_k_norm_type"] == "LayerNorm"
            && tc["gated_attention_proj_granularity_type"] == "head_wise"
            && tc["rope_scaling"].is_null()
            && ["use_attention_residual", "use_power_adaptive_activation", "use_latent_moe", "num_nextn_predict_layers", "use_qkv_bias", "tie_word_embeddings"].iter().all(|k| no(k)),
        "{ARCH_NAME}: a geometry this runtime does not know"
    );
    let groups = tc["layer_group_size"].as_array().filter(|a| a.len() == n_layers).ok_or_else(|| anyhow!("{ARCH_NAME}: layer_group_size does not list the layers"))?;
    let kinds: Vec<&str> = groups.iter().map(|x| if x == 0 { "FullAttention" } else { "Kda" }).collect();
    let (nope, rope) = (g("qk_nope_head_dim")?, g("qk_rope_head_dim")?);
    let arch: ModelArch = serde_json::from_value(json!({
        "arch_name": ARCH_NAME,
        "hidden_size": g("hidden_size")?,
        "intermediate_size": g("intermediate_size")?,
        "num_layers": n_layers,
        "num_attention_heads": g("num_attention_heads")?,
        "num_kv_heads": g("num_key_value_heads")?,
        "head_dim": nope + rope,
        "v_head_dim": g("v_head_dim")?,
        "vocab_size": g("vocab_size")?,
        "layer_types": kinds,
        "rms_norm_eps": tc["rms_norm_eps"].as_f64().unwrap_or(1e-6),
        "rope_theta": tc["rope_theta"].as_f64().ok_or_else(|| anyhow!("{ARCH_NAME}: no rope_theta"))?,
        "max_position_embeddings": g("max_position_embeddings")?,
        "linear_conv_kernel_dim": g("short_conv_kernel_size")?,
        "linear_num_key_heads": g("num_attention_heads")?,
        "linear_num_value_heads": g("num_attention_heads")?,
        "linear_key_head_dim": g("head_dim")?,
        "linear_value_head_dim": g("head_dim")?,
        "kda_gate_lower_bound": tc["kda_lower_bound"].as_f64().ok_or_else(|| anyhow!("{ARCH_NAME}: no kda_lower_bound"))?,
        "mla": {
            "kv_lora_rank": g("kv_lora_rank")?,
            "qk_rope_head_dim": rope,
            "qk_nope_head_dim": nope,
            "v_head_dim": g("v_head_dim")?,
            "q_lora_rank": g("q_lora_rank")?,
        },
        "moe": {
            "num_experts": n_exp,
            "top_k": g("num_experts_per_tok")?,
            "moe_intermediate_size": g("moe_intermediate_size")?,
            "norm_topk_prob": true,
            "shared_expert_intermediate_size": g("moe_shared_expert_intermediate_size")? * g("num_shared_experts")?,
            "router_sigmoid": true,
            "routed_scaling_factor": tc["routed_scaling_factor"].as_f64().unwrap_or(1.0),
        },
    }))?;
    let id = |k: &str| config.get(k);
    let provenance = json!({
        "source": "inclusionAI/Ling-3.3-flash",
        "base_model": "inclusionAI/Ling-3.3-flash",
        "quant": o.quant,
        "license": "MIT",
        ARCH_NAME: {
            "text_config": tc,
            "vision_config": config.get("vision_config"),
            "image_token_id": id("image_token_id"),
            "image_start_token_id": id("vision_start_token_id"),
            "image_end_token_id": id("vision_end_token_id"),
            "video_token_id": id("video_token_id"),
            "rope_layout": "interleaved",
            "processor": read_json(&o.config_dir.join("preprocessor_config.json")).unwrap_or(Value::Null),
        },
    });
    finish_header(o, config, arch, provenance, n_exp, g("num_experts")?, kept_ids)
}

#[cfg(test)]
mod tests {
    use super::super::glmloop_pack::tests::{D, EXPERTS, Src, opts};
    use super::super::glmloop_pack::{JoinOpts, join, part};
    use super::*;
    use cortiq_core::CmfModel;
    use cortiq_core::types::TensorDtype;

    impl Src {
        /// FP8 of one block: a scale for all of it.
        fn block(&mut self, name: &str, r: usize, c: usize) {
            let w = (0..r * c).map(|_| self.rng.fp8()).collect();
            self.put(&format!("{name}.weight"), "F8_E4M3", &[r, c], w);
            self.put(&format!("{name}.weight_scale_inv"), "F32", &[1, 1], 0.004f32.to_le_bytes().to_vec());
        }
        fn f32s(&mut self, name: &str, shape: &[usize]) {
            let n: usize = shape.iter().product();
            let b = (0..n).flat_map(|_| ((self.rng.next() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect();
            self.put(name, "F32", shape, b);
        }
    }

    #[test]
    fn a_release_becomes_a_file() {
        let _env = crate::convert::tests::ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = tempfile::tempdir().unwrap();
        let (dir, parts, out) = (tmp.path().join("hf"), tmp.path().join("parts"), tmp.path().join("a.cmf"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = Src::new();
        s.bf16("model.word_embeddings.weight", &[96, D]);
        s.bf16("lm_head.weight", &[96, D]);
        s.bf16("model.norm.weight", &[D]);
        s.bf16("model.visual.merger.norm.weight", &[8]);
        s.bf16("linear_proj.0.weight", &[D, 32]);
        for l in 0..3 {
            let (p, a) = (format!("model.layers.{l}."), format!("model.layers.{l}.attention."));
            s.bf16(&format!("{p}input_layernorm.weight"), &[D]);
            if l == 2 {
                s.block(&format!("{a}dense"), D, 64);
                s.bf16(&format!("{a}w_kc"), &[2, 16, 32]);
                s.bf16(&format!("{a}indexer.wk.weight"), &[32, D]);
                s.bf16(&format!("{a}indexer.k_norm.bias"), &[32]);
            } else {
                s.block(&format!("{a}o_proj"), D, 64);
                s.bf16(&format!("{a}b_proj.weight"), &[2, D]);
                s.f32s(&format!("{a}dt_bias"), &[64]);
            }
            if l == 0 {
                s.block(&format!("{p}mlp.up_proj"), 96, D);
                continue;
            }
            s.bf16(&format!("{p}mlp.gate.weight"), &[EXPERTS, D]);
            s.f32s(&format!("{p}mlp.gate.expert_bias"), &[EXPERTS]);
            for e in 0..EXPERTS {
                for (k, r, c) in [("gate_proj", 32, D), ("up_proj", 32, D), ("down_proj", D, 32)] {
                    s.block(&format!("{p}mlp.experts.{e}.{k}"), r, c);
                }
            }
        }
        // the release's own settings, with small sizes
        let mut tc: Value = serde_json::from_str(include_str!("../../cortiq-engine/tests/fixtures/ling3/text_config.json")).unwrap();
        for (k, v) in [("hidden_size", D), ("intermediate_size", 96), ("moe_intermediate_size", 32), ("moe_shared_expert_intermediate_size", 32), ("num_hidden_layers", 3), ("num_experts", EXPERTS), ("vocab_size", 96), ("first_k_dense_replace", 1)] {
            tc[k] = json!(v);
        }
        for (k, v) in [("layer_group_size", json!([8, 8, 0])), ("expert_swiglu_limit_list", json!([0, 0, 10])), ("share_expert_swiglu_limit_list", json!([0, 0, 10]))] {
            tc[k] = v;
        }
        let q = json!({ "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128] });
        s.finish(&dir, &json!({ "model_type": "bailing_moe_v3_vl", "quantization_config": q, "text_config": tc, "vision_config": { "depth": 1 }, "image_token_id": 7 }));

        let both = ["gu4".to_string(), "gu2".to_string()];
        for w in [What::Globals, What::Layer(0), What::Layer(1), What::Layer(2), What::Vision] {
            part(&dir, &dir, w, &both, &parts).unwrap();
        }
        join(&JoinOpts { mtp: false, ..opts(&dir, &parts, &["common".to_string(), "gu4".to_string()], &out) }).unwrap();
        let m = CmfModel::open(&out).unwrap();
        assert!(m.verify().is_empty());
        assert_eq!(m.arch().arch_name, ARCH_NAME);
        assert_eq!(m.arch().moe.as_ref().unwrap().num_experts, EXPERTS);
        assert_eq!(m.header.provenance.as_ref().unwrap()[ARCH_NAME]["image_token_id"], 7);
        for (n, d) in [
            ("model.embed_tokens.weight", TensorDtype::Q8_2f),
            ("model.layers.2.self_attn.indexer.wk.weight", TensorDtype::Q8_2f),
            ("model.layers.2.self_attn.indexer.k_norm.bias", TensorDtype::Bf16),
            ("model.layers.2.self_attn.w_kc", TensorDtype::Bf16),
            ("model.layers.2.self_attn.o_proj.weight", TensorDtype::Q4TiledP),
            ("model.layers.1.self_attn.b_proj.weight", TensorDtype::Bf16),
            ("model.layers.1.self_attn.dt_bias", TensorDtype::F32),
            ("model.layers.1.mlp.gate.weight", TensorDtype::Bf16),
            ("model.layers.1.mlp.gate.e_score_correction_bias", TensorDtype::F32),
            ("model.layers.1.mlp.experts.3.up_proj.weight", TensorDtype::Q4TiledP),
            ("vision.merger.norm.weight", TensorDtype::Bf16),
            ("vision.linear_proj.0.weight", TensorDtype::Bf16),
        ] {
            assert_eq!(m.tensor(n).unwrap_or_else(|| panic!("{n}")).dtype, d, "{n}");
        }
    }
}
