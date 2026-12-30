//! MiniCPM-o-5_5. Use the existing Qwen3.5 MoE execution profile for the
//! decoder. Keep the five other namespaces separate, in the vendor layout.

use super::{
    ModelArch, RAW_AUX_COPY_CHUNK, SafeTensors, TensorMeta, build_arch, canon_name, encode_f16,
    open_safetensors, source_tensor_names, to_f32,
};
use anyhow::{Context, Result, ensure};
use cortiq_core::{format::CmfStreamWriter, types::TensorDtype};
use cortiq_engine::tokenizer::Tokenizer;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
};

pub(super) fn text_arch(config: &Value) -> Result<ModelArch> {
    // MiniCPMO constructs the inner config from the root fields, unlike
    // MiniCPM-V 4.7 which supplies a nested text_config.
    ensure!(
        config["version"] == "5.5"
            && config["text_model_type"] == "qwen3_5_moe_text"
            && config["text_config"].is_null(),
        "minicpmo: only MiniCPM-o-5_5 with a qwen3_5_moe_text decoder is supported"
    );
    let mut text = config.clone();
    text["model_type"] = config["text_model_type"].clone();
    // The wrapper advertises one prediction layer; llm.* carries none.
    text["mtp_num_hidden_layers"] = 0.into();
    let arch = build_arch(&text)?;
    ensure!(
        arch.moe.is_some()
            && arch.linear_core.is_some()
            && !arch.tie_word_embeddings
            && config["attn_output_gate"] == true,
        "MiniCPM-o-5_5: expected the untied, gated hybrid MoE decoder"
    );
    Ok(arch)
}

// Never accept unwrapped names: tts.model.layers.* is a different decoder.
pub(super) fn text_name(raw: &str) -> Option<String> {
    let name = raw.strip_prefix("llm.")?;
    if matches!(
        name,
        "model.embed_tokens.weight" | "model.norm.weight" | "lm_head.weight"
    ) || name.starts_with("model.layers.")
    {
        canon_name(name)
    } else {
        None
    }
}

pub(super) fn is_media(name: &str) -> bool {
    matches!(
        name.split_once('.'),
        Some((
            "apm" | "audio_projection_layer" | "vpm" | "resampler" | "tts",
            _
        ))
    )
}

pub(super) struct Pack {
    pub template: String,
    pub stops: Vec<u32>,
    pub metadata: Value,
    pub media: HashSet<String>,
    token2wav: Option<Token2Wav>,
}

const ASSET: &str = "assets/token2wav.safetensors";
const MARK: &str = "minicpmo:token2wav:sha256:";

struct Token2Wav {
    source: SafeTensors,
    sha256: String,
}

// The upstream .pt files are not a safe exchange format. Only accept the
// prepared safetensors asset. Never import vendor code or read a pickle here.
fn token2wav(dir: &Path) -> Result<Option<Token2Wav>> {
    let path = dir.join(ASSET);
    if !path.try_exists()? {
        return Ok(None);
    }
    let mut source = open_safetensors(&path).with_context(|| format!("MiniCPM-o-5_5: {ASSET}"))?;
    let bytes = source
        .mmap
        .as_deref()
        .context("missing Token2wav mapping")?;
    source.tensors.sort_unstable_by_key(|t| t.start);
    let mut end = 0;
    let mut shapes = HashMap::new();
    for t in &source.tensors {
        let name = t.name.as_str();
        ensure!(
            name.starts_with("token2wav.flow.")
                || name.starts_with("token2wav.hift.")
                || name.starts_with("token2wav.hift_causal.")
                || matches!(
                    name,
                    "token2wav.voice.codes"
                        | "token2wav.voice.mel"
                        | "token2wav.voice.speaker"
                        | "token2wav.voice.pcm"
                ),
            "{ASSET}: unexpected tensor {name}"
        );
        let size = t.shape.iter().try_fold(4usize, |n, &d| n.checked_mul(d));
        ensure!(
            t.dtype == "F32"
                && t.shape.len() <= 6
                && !t.shape.contains(&0)
                && t.start == end
                && size == Some(t.end - t.start),
            "{ASSET}: expected contiguous F32 data for {name}, got {} {:?}",
            t.dtype,
            t.shape
        );
        end = t.end;
        shapes.insert(name, t.shape.as_slice());
        if name.starts_with("token2wav.voice.") {
            let values = source
                .bytes(t)
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
            for v in values {
                ensure!(v.is_finite(), "{ASSET}: non-finite {name}");
                if name == "token2wav.voice.codes" {
                    ensure!(
                        v.fract() == 0. && (0.0..6561.).contains(&v),
                        "{ASSET}: invalid speech token {v}"
                    );
                }
            }
        }
    }
    ensure!(
        end == bytes.len() - source.data_start,
        "{ASSET}: unindexed payload bytes"
    );
    validate_token2wav(&shapes)?;
    let sha256 = format!("{:x}", Sha256::digest(bytes));
    Ok(Some(Token2Wav { source, sha256 }))
}

// Check the interfaces of the Conformer, DiT, HiFT and bundled prompt
// before committing to a full-size conversion.
fn validate_token2wav(shapes: &HashMap<&str, &[usize]>) -> Result<()> {
    let check = |name: &str, expected: &[usize]| -> Result<()> {
        ensure!(
            shapes.get(name).copied() == Some(expected),
            "{ASSET}: missing or wrong shape for {name}, expected {expected:?}"
        );
        Ok(())
    };
    check("token2wav.flow.input_embedding.weight", &[6561, 512])?;
    check("token2wav.flow.spk_embed_affine_layer.weight", &[80, 192])?;
    check("token2wav.flow.encoder.after_norm.weight", &[512])?;
    check("token2wav.flow.encoder_proj.weight", &[80, 512])?;
    check(
        "token2wav.flow.decoder.estimator.in_proj.weight",
        &[512, 320],
    )?;
    check(
        "token2wav.flow.decoder.estimator.blocks.15.attn.q_norm.weight",
        &[64],
    )?;
    check(
        "token2wav.flow.decoder.estimator.final_layer.linear.weight",
        &[80, 512],
    )?;
    check("token2wav.hift.f0_predictor.classifier.weight", &[1, 512])?;
    check("token2wav.hift.m_source.l_linear.weight", &[1, 9])?;
    for (name, shape) in [("conv_pre", [512, 80, 7]), ("conv_post", [18, 64, 7])] {
        let p = format!("token2wav.hift.{name}");
        check(&format!("{p}.bias"), &[shape[0]])?;
        if shapes.contains_key(format!("{p}.weight").as_str()) {
            check(&format!("{p}.weight"), &shape)?;
        } else {
            let (g, v) = if shapes.contains_key(format!("{p}.weight_g").as_str()) {
                ("weight_g", "weight_v")
            } else {
                (
                    "parametrizations.weight.original0",
                    "parametrizations.weight.original1",
                )
            };
            check(&format!("{p}.{g}"), &[shape[0], 1, 1])?;
            check(&format!("{p}.{v}"), &shape)?;
        }
    }
    if shapes
        .keys()
        .any(|n| n.starts_with("token2wav.hift_causal."))
    {
        ensure!(
            shapes
                .keys()
                .filter(|n| n.starts_with("token2wav.hift_causal."))
                .count()
                == 328,
            "{ASSET}: incomplete causal HiFT weights"
        );
        for (key, shape) in [
            ("conv_pre", [512, 80, 5]),
            ("ups.1", [128, 256, 11]),
            ("conv_post", [18, 64, 7]),
        ] {
            let prefix = format!("token2wav.hift_causal.{key}");
            check(
                &format!("{prefix}.parametrizations.weight.original1"),
                &shape,
            )?;
            check(
                &format!("{prefix}.parametrizations.weight.original0"),
                &[shape[0], 1, 1],
            )?;
            check(&format!("{prefix}.bias"), &[shape[0]])?;
        }
        check(
            "token2wav.hift_causal.f0_predictor.classifier.weight",
            &[1, 512],
        )?;
    }
    let Some(&[tokens]) = shapes.get("token2wav.voice.codes").copied() else {
        anyhow::bail!("{ASSET}: missing or invalid token2wav.voice.codes");
    };
    ensure!(
        matches!(shapes.get("token2wav.voice.pcm").copied(), Some(&[_])),
        "{ASSET}: expected mono token2wav.voice.pcm"
    );
    check("token2wav.voice.mel", &[2 * tokens, 80])?;
    check("token2wav.voice.speaker", &[192])
}

impl Pack {
    pub(super) fn token2wav_count(&self) -> usize {
        self.token2wav
            .as_ref()
            .map_or(0, |a| a.source.tensors.len())
    }

    pub(super) fn matches_final(&self, model: &cortiq_core::CmfModel) -> bool {
        model
            .header
            .provenance
            .as_ref()
            .is_some_and(|p| p["minicpmo"] == self.metadata)
            && self.media.iter().all(|name| model.tensor(name).is_some())
            && model
                .tensors
                .iter()
                .filter(|t| t.name.starts_with("token2wav."))
                .count()
                == self.token2wav_count()
            && self.token2wav.as_ref().is_none_or(|a| {
                a.source.tensors.iter().all(|s| {
                    model.tensor(&s.name).is_some_and(|t| {
                        t.dtype == TensorDtype::F32
                            && t.shape == s.shape
                            && model.entry_bytes(t) == a.source.bytes(s)
                    })
                })
            })
    }

    pub(super) fn check_token2wav_resume(&self, names: &[String], marks: &[String]) -> Result<()> {
        let saved: HashSet<_> = names
            .iter()
            .filter(|n| n.starts_with("token2wav."))
            .collect();
        let mut digests = marks.iter().filter_map(|s| s.strip_prefix(MARK));
        let digest = digests.next();
        if saved.is_empty() && digest.is_none() {
            return Ok(());
        }
        ensure!(
            digests.next().is_none()
                && self
                    .token2wav
                    .as_ref()
                    .is_some_and(|a| digest == Some(a.sha256.as_str())
                        && saved.len() == a.source.tensors.len()
                        && a.source.tensors.iter().all(|t| saved.contains(&t.name))),
            "MiniCPM-o-5_5: {ASSET} missing, changed or incomplete on resume"
        );
        Ok(())
    }

    pub(super) fn emit_token2wav(
        &self,
        writer: &mut CmfStreamWriter,
        marks: &HashSet<String>,
    ) -> Result<()> {
        let Some(asset) = &self.token2wav else {
            return Ok(());
        };
        let mark = format!("{MARK}{}", asset.sha256);
        if marks.contains(&mark) {
            return Ok(());
        }
        for t in &asset.source.tensors {
            writer.push_bounded(
                &t.name,
                TensorDtype::F32,
                &t.shape,
                asset.source.bytes(t),
                RAW_AUX_COPY_CHUNK,
            )?;
        }
        writer.mark(&mark)?;
        Ok(())
    }
}

// Do not send TTS projections or vision kernels through the language
// quantizer, even if a name looks like a Qwen decoder layer. One encoding
// serves all output profiles, without accumulating a shard of media in RAM.
pub(super) fn emit_media(
    m: &TensorMeta,
    raw: &[u8],
    writers: &mut [Option<CmfStreamWriter>],
    active: &[bool],
    pending: &mut [HashSet<String>],
) -> Result<()> {
    let values = to_f32(&m.dtype, raw)?;
    let (dtype, bytes) = if m.shape.len() < 2 {
        (
            TensorDtype::F32,
            values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    } else {
        (TensorDtype::F16, encode_f16(&values))
    };
    for (i, &on) in active.iter().enumerate() {
        if on {
            ensure!(
                pending[i].remove(&m.name),
                "MiniCPM-o-5_5: duplicate or unindexed tensor {}",
                m.name
            );
            writers[i]
                .as_mut()
                .context("MiniCPM-o-5_5: missing writer")?
                .push_bounded(&m.name, dtype, &m.shape, &bytes, RAW_AUX_COPY_CHUNK)?;
        }
    }
    Ok(())
}

/// Check before streaming any weights. IDs come from the same tokenizer as
/// inference; MiniCPMO.terminators includes two stops beyond config.eos.
pub(super) fn preflight(dir: &Path, config: &Value, arch: &ModelArch) -> Result<Pack> {
    let names = source_tensor_names(dir)
        .context("MiniCPM-o-5_5: missing safetensors index or model.safetensors header")?;
    let text: HashSet<_> = names.iter().filter_map(|n| text_name(n)).collect();
    let media: HashSet<_> = names.iter().filter(|n| is_media(n)).cloned().collect();
    ensure!(
        text.len() + media.len() == names.len(),
        "MiniCPM-o-5_5: unexpected or duplicate source tensors"
    );
    for name in [
        "vpm.embeddings.patch_embedding.weight",
        "resampler.mlp.0.linear_1.weight",
        "apm.conv1.weight",
        "audio_projection_layer.linear1.weight",
        "tts.emb_text.weight",
        "tts.head_code.0.parametrizations.weight.original1",
    ] {
        ensure!(
            media.contains(name),
            "MiniCPM-o-5_5: missing multimodal weight {name}"
        );
    }
    for name in [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    ] {
        ensure!(text.contains(name), "MiniCPM-o-5_5: missing llm.{name}");
    }
    for layer in 0..arch.num_layers {
        for weight in ["gate_up_proj", "down_proj"] {
            let name = format!("model.layers.{layer}.mlp.experts.{weight}");
            ensure!(text.contains(&name), "MiniCPM-o-5_5: missing llm.{name}");
        }
    }
    let read_json = |file: &str| -> Result<Value> {
        let data =
            fs::read(dir.join(file)).with_context(|| format!("MiniCPM-o-5_5 requires {file}"))?;
        let obj: Value = serde_json::from_slice(&data)
            .with_context(|| format!("MiniCPM-o-5_5: invalid {file}"))?;
        ensure!(
            obj.is_object(),
            "MiniCPM-o-5_5: expected an object in {file}"
        );
        Ok(obj)
    };
    let processor = read_json("preprocessor_config.json")?;
    ensure!(
        processor["processor_class"] == "MiniCPMOProcessor"
            && config["vision_config"].is_object()
            && config["audio_config"].is_object()
            && config["tts_config"].is_object(),
        "MiniCPM-o-5_5: incomplete or wrong multimodal processor configuration"
    );
    let token2wav = token2wav(dir)?;
    if let Some(a) = &token2wav {
        eprintln!(
            "  MiniCPM-o-5_5: packing {} F32 Token2wav tensors from {ASSET}",
            a.source.tensors.len()
        );
    } else {
        eprintln!(
            "  Warning: MiniCPM-o-5_5: {ASSET} is absent; including vision, audio and TTS weights, but no WAV output"
        );
    }
    let metadata = serde_json::json!({
        "version": "5.5", "text_only": false, "token2wav_included": token2wav.is_some(),
        "token2wav_tensors": token2wav.as_ref().map_or(0, |a| a.source.tensors.len()),
        "token2wav_sha256": token2wav.as_ref().map(|a| &a.sha256),
        "causal_hift_included": token2wav.as_ref().is_some_and(|a| {
            a.source.tensors.iter().any(|t| t.name.starts_with("token2wav.hift_causal."))
        }),
        "config": config, "processor": processor, "tokenizer_config": read_json("tokenizer_config.json")?,
        "media_tensors": media.len(),
    });
    let template = fs::read_to_string(dir.join("chat_template.jinja"))
        .context("MiniCPM-o-5_5 requires the original chat_template.jinja")?;
    let mut tok = Tokenizer::from_file(dir.join("tokenizer.json"))
        .context("MiniCPM-o-5_5: cannot load tokenizer.json")?;
    let id = |token: &str| {
        tok.token_to_id(token)
            .filter(|&n| (n as usize) < arch.vocab_size)
            .with_context(|| format!("MiniCPM-o-5_5: missing or invalid {token}"))
    };
    let stops = vec![id("<|im_end|>")?, id("<|endoftext|>")?, id("<|tts_eos|>")?];
    let bos = id("<|im_start|>")?;
    ensure!(
        config["bos_token_id"] == bos
            && config["eos_token_id"] == stops[0]
            && config["pad_token_id"] == stops[1]
            && !stops.contains(&bos)
            && stops[0] != stops[1]
            && !stops[..2].contains(&stops[2]),
        "MiniCPM-o-5_5: inconsistent tokenizer/config special IDs"
    );
    // The production renderer must accept both branches of the vendor
    // template; a generic ChatML fallback loses the direct answer prefix.
    tok.chat_template = Some(template.clone());
    let messages = [serde_json::json!({"role":"user","content":"Hi"})];
    for (thinking, suffix) in [(false, "<think>\n\n</think>\n\n"), (true, "<think>\n")] {
        let rendered = tok
            .render_chat_or_tekken_json(&messages, None, Some(thinking), None)
            .map_err(|e| anyhow::anyhow!("MiniCPM-o-5_5 chat_template.jinja: {e}"))?;
        ensure!(
            rendered == format!("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n{suffix}"),
            "MiniCPM-o-5_5: unexpected prompt from chat_template.jinja (enable_thinking={thinking})"
        );
    }
    Ok(Pack {
        template,
        stops,
        metadata,
        media,
        token2wav,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::{
        run_convert_multi,
        tests::{ENV_LOCK, tiny_safetensors},
    };
    use cortiq_core::{
        format::CmfModel,
        types::{NormStyle, TensorDtype},
    };
    use serde_json::json;

    fn config() -> Value {
        json!({
            "model_type":"minicpmo", "version":"5.5", "text_model_type":"qwen3_5_moe_text",
            "vision_config":{"patch_size":14},"audio_config":{"num_mel_bins":80},"tts_config":{"num_vq":1},
            "hidden_size":64, "intermediate_size":32, "num_hidden_layers":1,
            "num_attention_heads":4, "num_key_value_heads":1, "head_dim":16,
            "num_experts":2, "num_experts_per_tok":1, "moe_intermediate_size":32,
            "shared_expert_intermediate_size":32, "attn_output_gate":true, "tie_word_embeddings":false,
            "linear_conv_kernel_dim":4, "linear_num_key_heads":4, "linear_num_value_heads":4,
            "linear_key_head_dim":16, "linear_value_head_dim":16, "layer_types":["linear_attention"],
            "rms_norm_eps":0.000001, "mtp_num_hidden_layers":1, "max_position_embeddings":262144,
            "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25},
            "vocab_size":32, "bos_token_id":1, "eos_token_id":2, "pad_token_id":0
        })
    }

    #[test]
    fn wrapper_is_not_a_generic_qwen_or_minicpm_alias() {
        for (k, value) in [("version", "4.5"), ("text_model_type", "qwen3_5_text")] {
            let mut cfg = config();
            cfg[k] = value.into();
            assert!(build_arch(&cfg).is_err());
        }
        for raw in [
            "lm_head.weight",
            "model.norm.weight",
            "tts.model.layers.0.mlp.gate.weight",
            "llm.audio_projection_layer.weight",
            "llm.model.mtp.fc.weight",
        ] {
            assert!(text_name(raw).is_none(), "{raw}");
        }
        assert_eq!(
            canon_name("llm.lm_head.weight").as_deref(),
            Some("llm.lm_head.weight")
        );
    }

    #[test]
    fn original_multimodal_names_to_both_profiles() {
        check_profiles(false);
    }

    #[test]
    fn asset_is_checkpointed_and_preserved_in_both_profiles() {
        check_profiles(true);
    }

    #[test]
    fn token2wav_rejects_bad_or_unrelated_input() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        fs::create_dir(dir.join("assets")).unwrap();
        fs::write(dir.join("assets/flow.pt"), b"not a safetensors file").unwrap();
        assert!(token2wav(dir).unwrap().is_none());
        for bad in [
            u64::MAX.to_le_bytes().to_vec(),
            tiny_safetensors(&[("model.norm.weight", vec![1], vec![0.])]),
            tiny_safetensors(&[(
                "token2wav.flow.input_embedding.weight",
                vec![6561, 512],
                vec![0.],
            )]),
            tiny_safetensors(&[("token2wav.voice.codes", vec![1], vec![6561.])]),
            tiny_safetensors(&[("token2wav.voice.codes", vec![1], vec![3.])]),
        ] {
            fs::write(dir.join(ASSET), bad).unwrap();
            assert!(token2wav(dir).is_err());
        }
    }

    fn write_token2wav(dir: &Path) -> usize {
        let tensors = [
            ("token2wav.flow.input_embedding.weight", vec![6561, 512]),
            (
                "token2wav.flow.spk_embed_affine_layer.weight",
                vec![80, 192],
            ),
            ("token2wav.flow.encoder.after_norm.weight", vec![512]),
            ("token2wav.flow.encoder_proj.weight", vec![80, 512]),
            (
                "token2wav.flow.decoder.estimator.in_proj.weight",
                vec![512, 320],
            ),
            (
                "token2wav.flow.decoder.estimator.blocks.15.attn.q_norm.weight",
                vec![64],
            ),
            (
                "token2wav.flow.decoder.estimator.final_layer.linear.weight",
                vec![80, 512],
            ),
            (
                "token2wav.hift.f0_predictor.classifier.weight",
                vec![1, 512],
            ),
            ("token2wav.hift.m_source.l_linear.weight", vec![1, 9]),
            ("token2wav.hift.conv_pre.bias", vec![512]),
            ("token2wav.hift.conv_pre.weight_g", vec![512, 1, 1]),
            ("token2wav.hift.conv_pre.weight_v", vec![512, 80, 7]),
            ("token2wav.hift.conv_post.bias", vec![18]),
            (
                "token2wav.hift.conv_post.parametrizations.weight.original0",
                vec![18, 1, 1],
            ),
            (
                "token2wav.hift.conv_post.parametrizations.weight.original1",
                vec![18, 64, 7],
            ),
            ("token2wav.voice.codes", vec![1]),
            ("token2wav.voice.mel", vec![2, 80]),
            ("token2wav.voice.speaker", vec![192]),
            ("token2wav.voice.pcm", vec![960]),
        ]
        .map(|(name, shape)| {
            let v = if name.ends_with(".codes") {
                1.
            } else {
                0.123456
            };
            let data = vec![v; shape.iter().product()];
            (name, shape, data)
        });
        fs::create_dir(dir.join("assets")).unwrap();
        fs::write(dir.join(ASSET), tiny_safetensors(&tensors)).unwrap();
        tensors.len()
    }

    fn make_fixture(dir: &Path) -> (Value, Vec<u8>) {
        let cfg = config();
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let processor =
            json!({"processor_class":"MiniCPMOProcessor", "audio_pool_step":5, "patch_size":14});
        fs::write(dir.join("preprocessor_config.json"), processor.to_string()).unwrap();
        fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"bos_token":"<|im_start|>"}"#,
        )
        .unwrap();
        let tokenizer = json!({
            "model":{"vocab":{"x":3}},
            "added_tokens":[
                {"id":0,"content":"<|endoftext|>","special":true},
                {"id":1,"content":"<|im_start|>","special":true},
                {"id":2,"content":"<|im_end|>","special":true},
                {"id":29,"content":"<|tts_eos|>","special":true}
            ]
        });
        fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        fs::write(dir.join("generation_config.json"), r#"{"eos_token_id":2}"#).unwrap();
        let template = concat!(
            "<|im_start|>user\n{{ messages[0].content }}<|im_end|>\n<|im_start|>assistant\n",
            r#"{{ '<think>\n' if enable_thinking else '<think>\n\n</think>\n\n' }}"#
        );
        let values = |name, shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            (
                name,
                shape,
                (0..n).map(|i| (i as f32 * 0.02).sin()).collect(),
            )
        };
        let weights = tiny_safetensors(&[
            values("llm.lm_head.weight", vec![32, 64]),
            values("llm.model.embed_tokens.weight", vec![32, 64]),
            values("llm.model.norm.weight", vec![64]),
            values(
                "llm.model.layers.0.mlp.experts.gate_up_proj",
                vec![2, 64, 64],
            ),
            values("llm.model.layers.0.mlp.experts.down_proj", vec![2, 64, 32]),
            values(
                "llm.model.layers.0.mlp.shared_expert.up_proj.weight",
                vec![32, 64],
            ),
            values("llm.model.layers.0.mlp.gate.weight", vec![2, 64]),
            values(
                "llm.model.layers.0.linear_attn.in_proj_a.weight",
                vec![4, 64],
            ),
            values(
                "llm.model.layers.0.linear_attn.in_proj_qkv.weight",
                vec![192, 64],
            ),
            values("vpm.embeddings.patch_embedding.weight", vec![3, 3, 2, 2]),
            values("apm.conv1.weight", vec![4, 8, 3]),
            values("tts.model.norm.weight", vec![64]),
            values("tts.emb_text.weight", vec![32, 64]),
            values(
                "tts.head_code.0.parametrizations.weight.original1",
                vec![8, 64],
            ),
            values("tts.model.layers.0.mlp.up_proj.weight", vec![32, 64]),
            values("audio_projection_layer.linear1.weight", vec![16, 64]),
            values("resampler.mlp.0.linear_1.weight", vec![16, 64]),
        ]);
        let source = dir.join("model.safetensors");
        fs::write(&source, &weights).unwrap();
        let arch = build_arch(&cfg).unwrap();
        let side = dir.join("chat_template.jinja");
        fs::write(&side, "{{ missing }}").unwrap();
        assert!(preflight(dir, &cfg, &arch).is_err());
        fs::write(&side, template).unwrap();
        fs::write(dir.join("preprocessor_config.json"), "{}").unwrap();
        assert!(preflight(dir, &cfg, &arch).is_err());
        fs::write(dir.join("preprocessor_config.json"), processor.to_string()).unwrap();
        let mut bad = cfg.clone();
        bad["eos_token_id"] = 3.into();
        assert!(preflight(dir, &bad, &arch).is_err());
        (cfg, weights)
    }

    // Exercise the real speech pack without requiring the 72 GB
    // language checkpoint. The reference codes are not generated by the LLM.
    #[test]
    #[ignore = "needs the prepared MiniCPM-o voice pack"]
    fn reference_voice_roundtrip() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        make_fixture(dir);
        fs::create_dir(dir.join("assets")).unwrap();
        let source = std::env::var("CMF_MINICPMO_VOICE").unwrap();
        fs::copy(source, dir.join(ASSET)).unwrap();
        let out = dir.join("voice.cmf");
        run_convert_multi(
            dir.to_str().unwrap(),
            &[("q4tp".into(), out.display().to_string())],
            None,
            None,
            None,
            false,
            |_| {},
        )
        .unwrap();
        let model = std::sync::Arc::new(CmfModel::open(&out).unwrap());
        assert!(model.verify().is_empty());
        let entry = model.tensor("token2wav.voice.codes").unwrap();
        let ids: Vec<_> = model
            .entry_bytes(entry)
            .chunks_exact(4)
            .take(40)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as u32)
            .collect();
        let samples = cortiq_engine::minicpmo::waveform(&model, &ids, 42).unwrap();
        assert_eq!(samples.len(), ids.len() * 960);
        let causal = model
            .tensor("token2wav.hift_causal.conv_pre.bias")
            .is_some();
        assert_eq!(
            model.header.provenance.as_ref().unwrap()["minicpmo"]["causal_hift_included"],
            causal
        );
        let rms = (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt();
        eprintln!("Token2wav: {} samples, rms {rms}", samples.len());
        assert!((1e-5..0.9).contains(&rms));
    }

    fn check_profiles(with_asset: bool) {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let (cfg, weights) = make_fixture(dir);
        let arch = build_arch(&cfg).unwrap();
        let processor: Value =
            serde_json::from_slice(&fs::read(dir.join("preprocessor_config.json")).unwrap())
                .unwrap();
        let template = fs::read_to_string(dir.join("chat_template.jinja")).unwrap();
        let source = dir.join("model.safetensors");
        let outputs = ["q4tp", "q8_2f"].map(|q| {
            (
                q.to_owned(),
                dir.join(format!("{q}.cmf")).display().to_string(),
            )
        });
        let asset_count = if with_asset {
            let n = write_token2wav(dir);
            let pack = preflight(dir, &cfg, &arch).unwrap();
            // Simulate an interruption after the asset landed in one
            // profile but not yet the other, before the first HF shard.
            let out = &outputs[0].1;
            let manifest = format!("{out}.manifest");
            let mut w = CmfStreamWriter::new(out, CmfStreamWriter::head_reserve_for(100, 96))
                .unwrap()
                .with_manifest(&manifest)
                .unwrap();
            pack.emit_token2wav(&mut w, &HashSet::new()).unwrap();
            drop(w);
            let (_, st) = CmfStreamWriter::resume(out, &manifest).unwrap();
            assert_eq!(st.names.len(), n);
            assert!(
                pack.check_token2wav_resume(&st.names, &[format!("{MARK}changed")])
                    .is_err()
            );
            assert!(
                pack.check_token2wav_resume(&st.names[1..], &st.marks)
                    .is_err()
            );
            n
        } else {
            0
        };
        run_convert_multi(
            dir.to_str().unwrap(),
            &outputs,
            None,
            None,
            None,
            with_asset,
            |_| {},
        )
        .unwrap();
        assert_eq!(fs::read(&source).unwrap(), weights);
        if with_asset {
            let resume = || {
                run_convert_multi(
                    dir.to_str().unwrap(),
                    &outputs,
                    None,
                    None,
                    None,
                    true,
                    |_| {},
                )
            };
            resume().unwrap();
            fs::rename(dir.join(ASSET), dir.join("assets/absent")).unwrap();
            assert!(
                resume().is_err(),
                "cannot silently drop the asset on resume"
            );
        }
        for (profile, out) in outputs {
            let model = CmfModel::open(&out).unwrap();
            assert!(model.verify().is_empty());
            let arch = model.arch();
            assert_eq!(arch.arch_name, "qwen3_5_moe_text");
            assert_eq!(arch.norm_style, NormStyle::Gemma);
            assert!(arch.moe.as_ref().unwrap().norm_topk_prob);
            assert!(arch.mtp.is_none());
            assert_eq!(arch.rope_theta, 10_000_000.0);
            assert_eq!(arch.partial_rotary_factor, 0.25);
            let mm = &model.header.provenance.as_ref().unwrap()["minicpmo"];
            assert_eq!(mm["text_only"], false);
            assert_eq!(mm["token2wav_included"], with_asset);
            assert_eq!(mm["token2wav_tensors"], asset_count);
            if with_asset {
                assert_eq!(mm["token2wav_sha256"].as_str().unwrap().len(), 64);
                let t = model.tensor("token2wav.voice.mel").unwrap();
                assert_eq!(t.dtype, TensorDtype::F32);
                assert_eq!(t.shape, [2, 80]);
                assert_eq!(&model.entry_bytes(t)[..4], &0.123456f32.to_le_bytes());
                assert_eq!(
                    model
                        .tensor("token2wav.hift.conv_pre.weight_v")
                        .unwrap()
                        .shape,
                    [512, 80, 7]
                );
            }
            assert_eq!(mm["config"], cfg);
            assert_eq!(mm["processor"], processor);
            assert_eq!(mm["tokenizer_config"]["bos_token"], "<|im_start|>");
            assert_eq!(mm["media_tensors"], 8);
            let tok = model.header.tokenizer_config.as_ref().unwrap();
            assert_eq!(tok.chat_template.as_deref(), Some(template.as_str()));
            assert_eq!(tok.eos_token_ids, [2, 0, 29]);
            assert_eq!((tok.bos_token_id, tok.pad_token_id), (Some(1), Some(0)));
            assert_eq!(model.tensors.len(), 13 + 8 + asset_count);
            let dtype = |name| model.tensor(name).unwrap().dtype;
            assert_eq!(dtype("tts.model.norm.weight"), TensorDtype::F32);
            assert_eq!(
                model
                    .tensor("vpm.embeddings.patch_embedding.weight")
                    .unwrap()
                    .shape,
                [3, 3, 2, 2]
            );
            for n in [
                "vpm.embeddings.patch_embedding.weight",
                "resampler.mlp.0.linear_1.weight",
                "apm.conv1.weight",
                "audio_projection_layer.linear1.weight",
                "tts.emb_text.weight",
                "tts.head_code.0.parametrizations.weight.original1",
                "tts.model.layers.0.mlp.up_proj.weight",
            ] {
                assert_eq!(dtype(n), TensorDtype::F16, "{n}");
            }
            for n in [
                "model.embed_tokens.weight",
                "lm_head.weight",
                "model.layers.0.linear_attn.in_proj_qkv.weight",
            ] {
                assert_eq!(dtype(n), TensorDtype::Q8_2f, "{n}");
            }
            for n in [
                "model.layers.0.linear_attn.in_proj_a.weight",
                "model.layers.0.mlp.gate.weight",
            ] {
                assert_eq!(dtype(n), TensorDtype::F16, "{n}");
            }
            let expert = if profile == "q4tp" {
                TensorDtype::Q4TiledP
            } else {
                TensorDtype::Q8_2f
            };
            for n in [
                "model.layers.0.mlp.experts.0.gate_proj.weight",
                "model.layers.0.mlp.experts.1.down_proj.weight",
                "model.layers.0.mlp.shared_expert.up_proj.weight",
            ] {
                assert_eq!(dtype(n), expert, "{n}");
            }
        }
    }
}
