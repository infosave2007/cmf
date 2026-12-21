//! Pack a Nemotron-H language model (`model_type: nemotron_h`,
//! `NemotronHForCausalLM`: NVIDIA Nemotron 3 Nano 30B-A3B and its
//! post-trained relatives such as Nemotron-Labs Cascade-3) into one `.cmf`.
//!
//! `cortiq convert --model <dir with config.json> --output x.cmf --quant P`
//! detects the model type and comes here; the generic LLM walk is never
//! touched. The runtime is `cortiq_engine::nemotron_lm` over the stack of
//! `cortiq_engine::nemotron_h` (the CPU path and the wgpu decode frame).
//!
//! ## Layout
//!
//! The names `cortiq_engine::nemotron_h::NemotronH::load` reads (the same as
//! the Nemotron 3.5 Transcribe decoder's): `model.embed_tokens.weight`,
//! `model.norm.weight`, `lm_head.weight`, `model.layers.{i}.norm.weight` and
//! per block
//! - Mamba-2: `model.layers.{i}.mixer.{in_proj,out_proj}.weight`,
//!   `conv1d.weight` `[channels, kernel]`, `conv1d.bias`, `A_log`, `D`,
//!   `dt_bias`, `norm.weight` (the gated group RMSNorm);
//! - attention: `model.layers.{i}.mixer.{q,k,v,o}_proj.weight`;
//! - MoE: `model.layers.{i}.mlp.gate.weight`, `…gate.e_score_correction_bias`,
//!   `model.layers.{i}.mlp.experts.{e}.{up,down}_proj.weight`,
//!   `model.layers.{i}.mlp.shared_experts.{up,down}_proj.weight`.
//!
//! The source's `backbone.` prefix becomes `model.`, `embeddings` becomes
//! `embed_tokens`, `norm_f` becomes `norm`, and a MoE block's `mixer.` becomes
//! `mlp.`.
//!
//! ## Profiles (`--quant`)
//!
//! * `q8_2f` (default, `auto`): every matrix q8_2f.
//! * `q4tp`: the routed experts q4tp; the always-active skeleton (Mamba-2
//!   and attention projections, shared experts, embedding and head) q8_2f.
//!
//! The router, the norms, the Mamba-2 scalars and the convolution stay as in
//! the release (bf16/f32). `--tensor-quant PATTERN=QUANT` overrides any
//! matrix. The config (with `layers_block_type` spelled out from
//! `hybrid_override_pattern`) rides in the header provenance under
//! `nemotron_h`; the tokenizer is the VOCAB section, the chat template and
//! the stop ids the tokenizer bundle.

use crate::convert::{Quant, SafeTensors, TensorMeta, open_safetensors, quantize_2d, tensor_quant_override, to_f32};
use cortiq_core::format::{CmfHeader, CmfStreamWriter, TokenizerBundle};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use std::collections::HashMap;
use std::path::Path;

pub const ARCH_NAME: &str = cortiq_engine::nemotron_lm::ARCH_NAME;

/// Is `config` a Nemotron-H causal language model?
pub fn detect(config: &serde_json::Value) -> bool {
    config.get("model_type").and_then(|v| v.as_str()) == Some("nemotron_h")
        && config
            .get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|a| a.iter().any(|s| s.as_str() == Some("NemotronHForCausalLM")))
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Profile {
    Q8,
    Q4,
}

fn parse_profile(s: &str) -> anyhow::Result<Profile> {
    Ok(match s.trim().to_ascii_lowercase().as_str() {
        "auto" | "q8_2f" | "q82f" | "q8" => Profile::Q8,
        "q4tp" | "q4" => Profile::Q4,
        other => anyhow::bail!("{ARCH_NAME}: unknown --quant '{other}' (q8_2f | q4tp | auto)"),
    })
}

fn profile_name(p: Profile) -> &'static str {
    match p {
        Profile::Q8 => "q8_2f",
        Profile::Q4 => "q4tp",
    }
}

/// How one output tensor is stored.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Codec {
    /// the source bytes, verbatim
    Exact,
    /// a 2-D matrix on a quantizing codec
    Matrix(Quant),
}

fn is_routed_expert(name: &str) -> bool {
    name.contains(".mlp.experts.")
}

/// The codec of an output tensor (canonical name) under `profile`.
fn codec_for(name: &str, shape: &[usize], profile: Profile) -> Codec {
    if shape.len() != 2 || shape[0] < 2 || name.ends_with(".mlp.gate.weight") || name.ends_with(".conv1d.weight") {
        return Codec::Exact;
    }
    if let Some(q) = tensor_quant_override(name) {
        return match q {
            Quant::F16 => Codec::Exact,
            q => Codec::Matrix(q),
        };
    }
    if is_routed_expert(name) && profile == Profile::Q4 {
        return Codec::Matrix(Quant::Q4TiledP);
    }
    Codec::Matrix(Quant::Q8_2f)
}

fn exact_dtype(src: &str) -> anyhow::Result<TensorDtype> {
    Ok(match src {
        "BF16" => TensorDtype::Bf16,
        "F16" => TensorDtype::F16,
        "F32" => TensorDtype::F32,
        other => anyhow::bail!("{ARCH_NAME}: unexpected source dtype {other}"),
    })
}

/// Canonical name of a source tensor; None = not a tensor of the stack.
fn canon(raw: &str) -> Option<String> {
    match raw {
        "backbone.embeddings.weight" => return Some("model.embed_tokens.weight".into()),
        "backbone.norm_f.weight" => return Some("model.norm.weight".into()),
        "lm_head.weight" => return Some("lm_head.weight".into()),
        _ => {}
    }
    let rest = raw.strip_prefix("backbone.layers.")?;
    let (idx, tail) = rest.split_once('.')?;
    idx.parse::<usize>().ok()?;
    // MoE blocks live under `mlp.` (router `gate`, experts, shared experts)
    let tail = if tail.starts_with("mixer.gate.") || tail.starts_with("mixer.experts.") || tail.starts_with("mixer.shared_experts.") {
        tail.replacen("mixer.", "mlp.", 1)
    } else {
        tail.to_string()
    };
    Some(format!("model.layers.{idx}.{tail}"))
}

/// `hybrid_override_pattern` → `layers_block_type` (as transformers'
/// `NemotronHConfig.layers_block_type`: `M` Mamba-2, `*` attention, `-` MLP,
/// anything else MoE).
pub fn block_types(config: &serde_json::Value) -> anyhow::Result<Vec<String>> {
    if let Some(a) = config.get("layers_block_type").and_then(|v| v.as_array()) {
        return Ok(a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect());
    }
    let p = config
        .get("hybrid_override_pattern")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("{ARCH_NAME}: config has neither layers_block_type nor hybrid_override_pattern"))?;
    Ok(p.chars()
        .map(|c| match c {
            'M' => "mamba",
            '*' => "attention",
            '-' => "mlp",
            _ => "moe",
        })
        .map(str::to_string)
        .collect())
}

struct Sources {
    files: Vec<SafeTensors>,
    by_name: HashMap<String, (usize, usize)>,
}

impl Sources {
    fn open(dir: &Path) -> anyhow::Result<Self> {
        let mut names: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        names.sort();
        anyhow::ensure!(!names.is_empty(), "{}: no .safetensors shards", dir.display());
        let (mut files, mut by_name) = (Vec::new(), HashMap::new());
        for p in names {
            let st = open_safetensors(&p)?;
            let fi = files.len();
            for (ti, m) in st.tensors.iter().enumerate() {
                by_name.insert(m.name.clone(), (fi, ti));
            }
            files.push(st);
        }
        Ok(Self { files, by_name })
    }

    fn get(&self, name: &str) -> anyhow::Result<(&SafeTensors, &TensorMeta)> {
        let &(f, t) = self.by_name.get(name).ok_or_else(|| anyhow::anyhow!("{ARCH_NAME}: tensor {name} missing"))?;
        Ok((&self.files[f], &self.files[f].tensors[t]))
    }
}

fn read_json(dir: &Path, rel: &str) -> Option<serde_json::Value> {
    std::fs::read(dir.join(rel)).ok().and_then(|b| serde_json::from_slice(&b).ok())
}

/// One output tensor: (canonical name, source name, shape, codec).
struct Job {
    name: String,
    src: String,
    shape: Vec<usize>,
    codec: Codec,
}

/// Convert the checkpoint in `dir` into `output` under the `quant` profile.
pub fn convert(dir: &Path, quant: &str, output: &str) -> anyhow::Result<()> {
    let profile = parse_profile(quant)?;
    let t0 = std::time::Instant::now();
    let mut config = read_json(dir, "config.json").ok_or_else(|| anyhow::anyhow!("{}: no readable config.json", dir.display()))?;
    anyhow::ensure!(detect(&config), "{}: not a Nemotron-H causal LM checkpoint", dir.display());
    let types = block_types(&config)?;
    for t in &types {
        anyhow::ensure!(matches!(t.as_str(), "mamba" | "attention" | "moe"), "{ARCH_NAME}: unsupported block type '{t}'");
    }
    let g = |k: &str| -> anyhow::Result<usize> {
        config.get(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| anyhow::anyhow!("{ARCH_NAME}: config has no {k}"))
    };
    anyhow::ensure!(types.len() == g("num_hidden_layers")?, "{ARCH_NAME}: {} block types for {} layers", types.len(), g("num_hidden_layers")?);
    let (hidden, n_exp, moe_inter) = (g("hidden_size")?, g("n_routed_experts")?, g("moe_intermediate_size")?);
    anyhow::ensure!(config.get("moe_latent_size").is_none_or(|v| v.is_null()), "{ARCH_NAME}: latent MoE projections are not supported");
    anyhow::ensure!(config.get("mlp_hidden_act").and_then(|v| v.as_str()) == Some("relu2"), "{ARCH_NAME}: only relu2 experts are supported");
    anyhow::ensure!(
        config.get("n_group").and_then(|v| v.as_u64()).unwrap_or(1) == 1 && config.get("topk_group").and_then(|v| v.as_u64()).unwrap_or(1) == 1,
        "{ARCH_NAME}: grouped expert selection (n_group > 1) is not supported"
    );
    anyhow::ensure!(!config.get("tie_word_embeddings").and_then(|v| v.as_bool()).unwrap_or(false), "{ARCH_NAME}: tied embeddings are not supported");
    anyhow::ensure!(
        config.get("mamba_dt_limit").or_else(|| config.get("time_step_limit")).is_none_or(|v| {
            v.as_array().is_some_and(|a| a.len() == 2 && a[0].as_f64() == Some(0.0) && a[1].as_f64().is_none_or(f64::is_infinite))
        }),
        "{ARCH_NAME}: a clamped Mamba-2 time step (mamba_dt_limit) is not supported"
    );
    let tokenizer_config = read_json(dir, "tokenizer_config.json");
    let generation = read_json(dir, "generation_config.json");
    let vocab_bytes = std::fs::read(dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{}: tokenizer.json: {e}", dir.display()))?;
    let chat_template = std::fs::read_to_string(dir.join("chat_template.jinja"))
        .ok()
        .or_else(|| tokenizer_config.as_ref()?.get("chat_template")?.as_str().map(str::to_string));

    let src = Sources::open(dir)?;
    // the output's tensors in order: globals, then the blocks
    let mut jobs: Vec<Job> = Vec::new();
    let mut used = std::collections::HashSet::new();
    let mut add = |raw: &str, jobs: &mut Vec<Job>| -> anyhow::Result<()> {
        let name = canon(raw).ok_or_else(|| anyhow::anyhow!("{ARCH_NAME}: no canonical name for {raw}"))?;
        let (_, m) = src.get(raw)?;
        // depthwise conv taps `[channels, 1, kernel]` → `[channels, kernel]`
        let shape = if name.ends_with(".mixer.conv1d.weight") && m.shape.len() == 3 && m.shape[1] == 1 {
            vec![m.shape[0], m.shape[2]]
        } else {
            m.shape.clone()
        };
        let codec = codec_for(&name, &shape, profile);
        used.insert(raw.to_string());
        jobs.push(Job { name, src: raw.to_string(), shape, codec });
        Ok(())
    };
    for raw in ["backbone.embeddings.weight", "backbone.norm_f.weight", "lm_head.weight"] {
        add(raw, &mut jobs)?;
    }
    for (i, t) in types.iter().enumerate() {
        let p = format!("backbone.layers.{i}.");
        add(&format!("{p}norm.weight"), &mut jobs)?;
        match t.as_str() {
            "mamba" => {
                for s in ["in_proj.weight", "out_proj.weight", "conv1d.weight", "conv1d.bias", "A_log", "D", "dt_bias", "norm.weight"] {
                    add(&format!("{p}mixer.{s}"), &mut jobs)?;
                }
            }
            "attention" => {
                for s in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                    add(&format!("{p}mixer.{s}.weight"), &mut jobs)?;
                }
            }
            _ => {
                add(&format!("{p}mixer.gate.weight"), &mut jobs)?;
                add(&format!("{p}mixer.gate.e_score_correction_bias"), &mut jobs)?;
                for e in 0..n_exp {
                    for s in ["up_proj", "down_proj"] {
                        add(&format!("{p}mixer.experts.{e}.{s}.weight"), &mut jobs)?;
                    }
                }
                for s in ["up_proj", "down_proj"] {
                    add(&format!("{p}mixer.shared_experts.{s}.weight"), &mut jobs)?;
                }
            }
        }
    }
    // every source tensor is packed (an MTP head, if a release carries one, is not read yet)
    let mut left: Vec<&String> = src.by_name.keys().filter(|k| !used.contains(*k) && !k.starts_with("mtp.")).collect();
    left.sort();
    anyhow::ensure!(left.is_empty(), "{ARCH_NAME}: source tensors left unpacked: {left:?}");
    for j in &jobs {
        if j.name.contains(".mlp.experts.") {
            let want = if j.name.ends_with("up_proj.weight") { [moe_inter, hidden] } else { [hidden, moe_inter] };
            anyhow::ensure!(j.shape == want, "{}: shape {:?}, expected {want:?}", j.src, j.shape);
        }
    }

    let gap = CmfStreamWriter::head_reserve_for(jobs.len(), 64);
    let tmp = format!("{output}.part");
    let mut w = CmfStreamWriter::new(&tmp, gap).map_err(|e| anyhow::anyhow!("create {tmp}: {e}"))?;
    let mut census: std::collections::BTreeMap<&'static str, (usize, u64, u64)> = Default::default();
    let group_of = |name: &str| -> &'static str {
        if is_routed_expert(name) {
            "experts"
        } else if name.contains("embed_tokens") || name.starts_with("lm_head") {
            "vocabulary"
        } else {
            "skeleton"
        }
    };
    let threads = crate::convert::encode_threads().max(1);
    let mut done = 0usize;
    for batch in jobs.chunks(threads) {
        let enc: Vec<anyhow::Result<(TensorDtype, Vec<u8>)>> = std::thread::scope(|sc| {
            let hs: Vec<_> = batch
                .iter()
                .map(|j| {
                    let src = &src;
                    sc.spawn(move || -> anyhow::Result<(TensorDtype, Vec<u8>)> {
                        let (f, m) = src.get(&j.src)?;
                        let raw = f.bytes(m);
                        Ok(match j.codec {
                            Codec::Exact => (exact_dtype(&m.dtype)?, raw.to_vec()),
                            Codec::Matrix(q) => quantize_2d(q, &to_f32(&m.dtype, raw)?, j.shape[0], j.shape[1]),
                        })
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("encoder thread")).collect()
        });
        for (j, r) in batch.iter().zip(enc) {
            let (dt, bytes) = r?;
            w.push(&j.name, dt, &j.shape, &bytes).map_err(|e| anyhow::anyhow!("write {}: {e}", j.name))?;
            let e = census.entry(group_of(&j.name)).or_default();
            e.0 += 1;
            e.1 += j.shape.iter().product::<usize>() as u64;
            e.2 += bytes.len() as u64;
        }
        let before = done;
        done += batch.len();
        if done / 500 != before / 500 {
            eprintln!("  {done}/{} tensors, {:.0}s", jobs.len(), t0.elapsed().as_secs_f64());
        }
    }
    for (grp, (n, wts, b)) in &census {
        eprintln!("  {grp}: {n} tensors, {:.2} B weights → {:.2} GB", *wts as f64 / 1e9, *b as f64 / 1e9);
    }

    let mut eos: Vec<u32> = match generation.as_ref().and_then(|g| g.get("eos_token_id")) {
        Some(serde_json::Value::Array(a)) => a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect(),
        Some(v) => v.as_u64().map(|v| vec![v as u32]).unwrap_or_default(),
        None => Vec::new(),
    };
    if let Some(e) = config.get("eos_token_id").and_then(|v| v.as_u64())
        && !eos.contains(&(e as u32))
    {
        eos.push(e as u32);
    }
    // the generic loader's layer walk is not this stack's: every block is
    // `FullAttention` to it, the runtime reads the kinds from the record
    let layer_types: Vec<&str> = vec!["FullAttention"; types.len()];
    let arch: ModelArch = serde_json::from_value(serde_json::json!({
        "arch_name": ARCH_NAME,
        "hidden_size": hidden,
        "intermediate_size": g("moe_shared_expert_intermediate_size")?,
        "num_layers": types.len(),
        "num_attention_heads": g("num_attention_heads")?,
        "num_kv_heads": g("num_key_value_heads")?,
        "head_dim": g("head_dim")?,
        "vocab_size": g("vocab_size")?,
        "layer_types": layer_types,
        "rms_norm_eps": config.get("layer_norm_epsilon").and_then(|v| v.as_f64()).unwrap_or(1e-5),
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.0,
        "hidden_act": "relu2",
        "max_position_embeddings": g("max_position_embeddings").unwrap_or(262144),
        "linear_conv_kernel_dim": null,
        "linear_num_key_heads": null,
        "linear_num_value_heads": null,
        "moe": {
            "num_experts": n_exp,
            "top_k": g("num_experts_per_tok")?,
            "moe_intermediate_size": moe_inter,
            "norm_topk_prob": config.get("norm_topk_prob").and_then(|v| v.as_bool()).unwrap_or(true),
            "shared_expert_intermediate_size": g("moe_shared_expert_intermediate_size")?,
            "router_sigmoid": true,
            "routed_scaling_factor": config.get("routed_scaling_factor").and_then(|v| v.as_f64()).unwrap_or(1.0),
        },
    }))?;
    if let Some(o) = config.as_object_mut() {
        o.insert("layers_block_type".into(), serde_json::json!(types));
        for k in ["torch_dtype", "dtype", "transformers_version", "auto_map", "chat_template_jinja", "tokenizer_config"] {
            o.remove(k);
        }
    }
    let base_model = config
        .get("_name_or_path")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
    let provenance = serde_json::json!({
        "source": dir.display().to_string(),
        "base_model": base_model,
        "quant": profile_name(profile),
        // NVIDIA's serving defaults for the Nemotron 3 family: t 1.0, top-p 0.95
        "sampling": crate::convert::sampling_defaults().unwrap_or_else(|| serde_json::json!({ "temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0 })),
        "nemotron_h": { "config": config },
    });
    let bundle = TokenizerBundle {
        chat_template,
        eos_token_ids: eos,
        bos_token_id: None,
        pad_token_id: generation.as_ref().and_then(|g| g.get("pad_token_id")).and_then(|v| v.as_u64()).map(|n| n as u32),
    };
    let header = CmfHeader {
        format: "cmf".into(),
        version: cortiq_core::CMF_VERSION,
        arch,
        quant_type: match profile {
            Profile::Q8 => QuantType::Q8_2f,
            Profile::Q4 => QuantType::Q4Block,
        },
        provenance: Some(provenance),
        tokenizer_config: Some(bundle),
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
    let count = w.tensor_count();
    w.finish(&header, None, Some(&vocab_bytes)).map_err(|e| anyhow::anyhow!("finish {tmp}: {e}"))?;
    std::fs::rename(&tmp, output)?;
    let size = std::fs::metadata(output)?.len();
    eprintln!("{output}: {count} tensors, {:.2} GB ({}) in {:.0}s", size as f64 / 1e9, profile_name(profile), t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_names() {
        assert_eq!(canon("backbone.embeddings.weight").as_deref(), Some("model.embed_tokens.weight"));
        assert_eq!(canon("backbone.norm_f.weight").as_deref(), Some("model.norm.weight"));
        assert_eq!(canon("lm_head.weight").as_deref(), Some("lm_head.weight"));
        assert_eq!(canon("backbone.layers.0.mixer.A_log").as_deref(), Some("model.layers.0.mixer.A_log"));
        assert_eq!(canon("backbone.layers.1.mixer.experts.7.up_proj.weight").as_deref(), Some("model.layers.1.mlp.experts.7.up_proj.weight"));
        assert_eq!(canon("backbone.layers.1.mixer.gate.e_score_correction_bias").as_deref(), Some("model.layers.1.mlp.gate.e_score_correction_bias"));
        assert_eq!(canon("backbone.layers.1.mixer.shared_experts.down_proj.weight").as_deref(), Some("model.layers.1.mlp.shared_experts.down_proj.weight"));
        assert_eq!(canon("backbone.layers.5.mixer.q_proj.weight").as_deref(), Some("model.layers.5.mixer.q_proj.weight"));
        assert_eq!(canon("backbone.layers.5.norm.weight").as_deref(), Some("model.layers.5.norm.weight"));
        assert_eq!(canon("mtp.layers.0.eh_proj.weight"), None);
    }

    #[test]
    fn pattern_to_block_types() {
        let c = serde_json::json!({ "hybrid_override_pattern": "MEM*E-" });
        assert_eq!(block_types(&c).unwrap(), ["mamba", "moe", "mamba", "attention", "moe", "mlp"]);
        let c = serde_json::json!({ "layers_block_type": ["mamba", "moe"], "hybrid_override_pattern": "**" });
        assert_eq!(block_types(&c).unwrap(), ["mamba", "moe"]);
    }

    #[test]
    fn profile_codecs() {
        let _env = crate::convert::tests::ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::convert::set_tensor_quant_overrides(&[]).unwrap();
        let e = "model.layers.1.mlp.experts.7.up_proj.weight";
        assert_eq!(codec_for(e, &[1856, 2688], Profile::Q8), Codec::Matrix(Quant::Q8_2f));
        assert_eq!(codec_for(e, &[1856, 2688], Profile::Q4), Codec::Matrix(Quant::Q4TiledP));
        for n in ["model.layers.0.mixer.in_proj.weight", "model.layers.5.mixer.q_proj.weight", "model.layers.1.mlp.shared_experts.up_proj.weight", "lm_head.weight", "model.embed_tokens.weight"] {
            assert_eq!(codec_for(n, &[4096, 2688], Profile::Q4), Codec::Matrix(Quant::Q8_2f), "{n}");
        }
        assert_eq!(codec_for("model.layers.1.mlp.gate.weight", &[128, 2688], Profile::Q4), Codec::Exact);
        assert_eq!(codec_for("model.layers.0.mixer.conv1d.weight", &[6144, 4], Profile::Q4), Codec::Exact);
        assert_eq!(codec_for("model.layers.0.norm.weight", &[2688], Profile::Q4), Codec::Exact);
    }
}
