//! Pack NVIDIA Nemotron Labs Dory 2.0 (`model_type: dory2`, `Dory2ForCausalLM`)
//! into one `.cmf`. `cortiq convert --model <dir with config.json> --quant P`
//! detects the model type and comes here; the runtime is `cortiq_engine::dory2`.
//!
//! ## Layout
//!
//! The source names stay (`model.layers.{i}.mixer.*`, `model.layers.{i}.norm.weight`,
//! `model.embed_tokens.weight`, `lm_head.weight`), `model.norm_f` becomes `model.norm`, and
//! the adapter of a conditioned layer is `model.layers.{i}.adapter.{down,up}.weight`.
//!
//! The loop conditioning is a small network of the pass and the loop count alone, so its
//! outputs are baked: for every loop count `n` up to `max_loops` and pass `k < n`,
//! - `model.layers.{i}.cond` `[passes, 3·hidden + rank]`: γ, β, gate and the adapter's
//!   gate (a recurrent layer has a row for every `(n, k)`, in the order `n(n−1)/2 + k`;
//!   an output layer one for every `n`, that of its last pass);
//! - `model.loop_seam.cond` `[passes, 4·hidden]`: entry γ, entry β, input mix, exit gate.
//!
//! That is the same arithmetic done once, and 92 million parameters less in the file.
//!
//! ## Profiles (`--quant`)
//!
//! `q8_2f` (default), `q4tp`, `f16`: every projection, the embedding and the head on that
//! codec. The decay and step projections (`a_proj`, `b_proj`), the convolution, norms and
//! scales stay as in the release.

use crate::convert::{Quant, SafeTensors, TensorMeta, open_safetensors, quantize_2d, tensor_quant_override, to_f32};
use cortiq_core::Dory2Config;
use cortiq_core::format::{CmfHeader, CmfStreamWriter, TokenizerBundle};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use std::collections::{HashMap, HashSet};
use std::path::Path;

const ARCH_NAME: &str = cortiq_engine::dory2::ARCH;
/// The loop count a file runs with unless asked otherwise: what NVIDIA recommends.
const DEFAULT_LOOPS: usize = 2;

pub fn detect(config: &serde_json::Value) -> bool {
    config.get("model_type").and_then(|v| v.as_str()) == Some("dory2")
}

fn parse_profile(s: &str) -> anyhow::Result<(Quant, &'static str, QuantType)> {
    Ok(match s.trim().to_ascii_lowercase().as_str() {
        "auto" | "q8_2f" | "q82f" | "q8" => (Quant::Q8_2f, "q8_2f", QuantType::Q8_2f),
        "q4tp" | "q4" => (Quant::Q4TiledP, "q4tp", QuantType::Q4Block),
        "f16" => (Quant::F16, "f16", QuantType::F16),
        other => anyhow::bail!("{ARCH_NAME}: unknown --quant '{other}' (q8_2f | q4tp | f16 | auto)"),
    })
}

/// Matrices that go on the file's codec; everything else stays exact (the loop tables above all: at 4 bits they cost
/// more perplexity, 15.63 -> 16.36, than all the matrices but the head).
pub fn is_matrix(name: &str, shape: &[usize]) -> bool {
    shape.len() == 2 && name.ends_with(".weight") && !name.ends_with(".a_proj.weight") && !name.ends_with(".b_proj.weight") && !name.ends_with(".conv1d.weight")
}

/// The codec of matrix `name` in a file of `q`. The head of a q4tp file is q8_2f: 186 MB, and the file's perplexity
/// over wikitext is 15.16 with it, 15.63 without (f16 14.72, q8_2f 14.76); no other group of matrices moved it by 0.15.
pub fn codec_of(q: Quant, name: &str) -> Quant {
    if q == Quant::Q4TiledP && name == "lm_head.weight" { Quant::Q8_2f } else { q }
}

fn exact_dtype(src: &str) -> anyhow::Result<TensorDtype> {
    Ok(match src {
        "BF16" => TensorDtype::Bf16,
        "F16" => TensorDtype::F16,
        "F32" => TensorDtype::F32,
        other => anyhow::bail!("{ARCH_NAME}: unexpected source dtype {other}"),
    })
}

/// Canonical name of a source tensor that is copied; None: it goes into the baked tables.
fn canon(raw: &str) -> Option<String> {
    if raw == "model.norm_f.weight" {
        return Some("model.norm.weight".into());
    }
    if raw.starts_with("model.loop_conditioner.") {
        return None;
    }
    if let Some((layer, tail)) = raw.split_once(".loop_conditioning.") {
        return match tail {
            "down_proj.weight" => Some(format!("{layer}.adapter.down.weight")),
            "up_proj.weight" => Some(format!("{layer}.adapter.up.weight")),
            _ => None,
        };
    }
    if raw.starts_with("model.loop_seam.") && raw != "model.loop_seam.entry_norm.weight" {
        return None;
    }
    Some(raw.to_string())
}

struct Sources {
    files: Vec<SafeTensors>,
    by_name: HashMap<String, (usize, usize)>,
}

impl Sources {
    fn open(dir: &Path) -> anyhow::Result<Self> {
        let mut names: Vec<_> =
            std::fs::read_dir(dir)?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
        names.sort();
        anyhow::ensure!(!names.is_empty(), "{}: no .safetensors shards", dir.display());
        let (mut files, mut by_name) = (Vec::new(), HashMap::new());
        for p in names {
            let st = open_safetensors(&p)?;
            for (ti, m) in st.tensors.iter().enumerate() {
                by_name.insert(m.name.clone(), (files.len(), ti));
            }
            files.push(st);
        }
        Ok(Self { files, by_name })
    }

    fn get(&self, name: &str) -> anyhow::Result<(&SafeTensors, &TensorMeta)> {
        let &(f, t) = self.by_name.get(name).ok_or_else(|| anyhow::anyhow!("{ARCH_NAME}: tensor {name} missing"))?;
        Ok((&self.files[f], &self.files[f].tensors[t]))
    }

    fn f32(&self, name: &str, n: usize) -> anyhow::Result<Vec<f32>> {
        let (f, m) = self.get(name)?;
        let v = to_f32(&m.dtype, f.bytes(m))?;
        anyhow::ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
        Ok(v)
    }
}

/// `W·x + b`
struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Linear {
    fn read(s: &Sources, name: &str, rows: usize, cols: usize) -> anyhow::Result<Self> {
        Ok(Self { w: s.f32(&format!("{name}.weight"), rows * cols)?, b: s.f32(&format!("{name}.bias"), rows)? })
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        self.w.chunks_exact(x.len()).zip(&self.b).map(|(r, b)| (r.iter().zip(x).map(|(a, c)| *a as f64 * *c as f64).sum::<f64>() + *b as f64) as f32).collect()
    }
}

/// The condition of pass `k` of `n`: sinusoids of the pass's place and of the loop budget,
/// through the two layers of the conditioner.
fn condition(up: &Linear, down: &Linear, half: usize, k: usize, n: usize, max_loops: usize) -> Vec<f32> {
    let mut x = Vec::with_capacity(4 * half);
    for v in [(k + 1) as f64 / n as f64, n.min(max_loops) as f64 / max_loops as f64] {
        let arg = |i: usize| 100.0 * v * (-(100f64.ln()) / half as f64 * i as f64).exp();
        x.extend((0..half).map(|i| arg(i).cos() as f32));
        x.extend((0..half).map(|i| arg(i).sin() as f32));
    }
    let mut h = up.run(&x);
    h.iter_mut().for_each(|v| *v = *v / (1.0 + (-*v).exp()));
    down.run(&h)
}

/// One output tensor.
enum Job {
    Copy { name: String, src: String, shape: Vec<usize>, codec: Option<Quant> },
    Table { name: String, shape: Vec<usize>, data: Vec<f32> },
}

fn read_json(dir: &Path, rel: &str) -> Option<serde_json::Value> {
    std::fs::read(dir.join(rel)).ok().and_then(|b| serde_json::from_slice(&b).ok())
}

/// The header's architecture record.
fn arch_of(config: &serde_json::Value) -> anyhow::Result<ModelArch> {
    let g = |k: &str| config.get(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| anyhow::anyhow!("{ARCH_NAME}: config has no {k}"));
    let types = config.get("layer_types").and_then(|v| v.as_array()).ok_or_else(|| anyhow::anyhow!("{ARCH_NAME}: config has no layer_types"))?;
    let layer_pattern = types
        .iter()
        .map(|t| match t.as_str() {
            Some("linear_attention") => Ok('M'),
            Some("full_attention") => Ok('*'),
            Some("mlp") => Ok('-'),
            other => anyhow::bail!("{ARCH_NAME}: layer type {other:?}"),
        })
        .collect::<anyhow::Result<String>>()?;
    let n = g("num_hidden_layers")?;
    let (n_in, n_rec, n_out) = (g("n_input_layers")?, g("n_recurrent_layers")?, g("n_output_layers")?);
    anyhow::ensure!(layer_pattern.len() == n && n_in + n_rec + n_out == n && n_rec > 0, "{ARCH_NAME}: layer counts disagree");
    anyhow::ensure!(config.get("hidden_act").and_then(|v| v.as_str()) == Some("relu2"), "{ARCH_NAME}: hidden_act");
    anyhow::ensure!(config.get("tie_word_embeddings").and_then(|v| v.as_bool()) == Some(false), "{ARCH_NAME}: tied embeddings");
    anyhow::ensure!(config.get("loop_input_mixing").and_then(|v| v.as_bool()) == Some(true), "{ARCH_NAME}: loop_input_mixing");
    let (nh, nk) = (g("num_attention_heads")?, g("num_key_value_heads")?);
    let (hv, hk) = (g("linear_num_value_heads")?, g("linear_num_key_heads")?);
    anyhow::ensure!(nk > 0 && nh % nk == 0 && hk > 0 && hv % hk == 0, "{ARCH_NAME}: head counts {nh}/{nk}, {hv}/{hk}");
    let max_loops = g("loop_conditioning_max_loops")?;
    let record = Dory2Config {
        n_input_layers: n_in,
        n_recurrent_layers: n_rec,
        n_output_layers: n_out,
        n_recurrent_loops: DEFAULT_LOOPS.min(max_loops),
        max_loops,
        recurrent_kv_cache_mode: config.get("recurrent_kv_cache_mode").and_then(|v| v.as_str()).unwrap_or("per_loop").to_string(),
        layer_pattern,
        value_heads: hv,
        value_head_dim: g("linear_value_head_dim")?,
        key_heads: hk,
        key_head_dim: g("linear_key_head_dim")?,
        householder: g("linear_num_householder")?,
        conv_kernel: g("linear_conv_kernel_dim")?,
        adapter_rank: g("loop_adapter_rank")?,
        turbo: None,
    };
    Ok(serde_json::from_value(serde_json::json!({
        "arch_name": ARCH_NAME,
        "hidden_size": g("hidden_size")?,
        "intermediate_size": g("intermediate_size")?,
        "num_layers": n,
        "num_attention_heads": nh,
        "num_kv_heads": nk,
        "head_dim": g("head_dim")?,
        "vocab_size": g("vocab_size")?,
        // the runtime reads the kinds from the record
        "layer_types": vec!["FullAttention"; n],
        "rms_norm_eps": config.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5),
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.0,
        "hidden_act": "relu2",
        "max_position_embeddings": g("max_position_embeddings")?,
        "linear_conv_kernel_dim": null,
        "linear_num_key_heads": null,
        "linear_num_value_heads": null,
        "dory2": record,
    }))?)
}

/// The baked conditioning: a table per conditioned layer and the seam's.
fn tables(s: &Sources, arch: &ModelArch, n_cond: usize) -> anyhow::Result<Vec<Job>> {
    let r = arch.dory2.as_ref().expect("a dory2 record");
    let (hidden, rank, half) = (arch.hidden_size, r.adapter_rank, n_cond / 2);
    let up = Linear::read(s, "model.loop_conditioner.mlp.0", n_cond, 2 * n_cond)?;
    let down = Linear::read(s, "model.loop_conditioner.mlp.2", n_cond, n_cond)?;
    let passes: Vec<(usize, usize)> = (1..=r.max_loops).flat_map(|n| (0..n).map(move |k| (n, k))).collect();
    let conds: Vec<Vec<f32>> = passes.iter().map(|&(n, k)| condition(&up, &down, half, k, n, r.max_loops)).collect();
    let bake = |name: String, heads: &[(String, usize)], rows: &[usize]| -> anyhow::Result<Job> {
        let lin = heads.iter().map(|(h, n)| Linear::read(s, h, *n, n_cond)).collect::<anyhow::Result<Vec<_>>>()?;
        let width: usize = heads.iter().map(|h| h.1).sum();
        let data: Vec<f32> = rows.iter().flat_map(|&p| lin.iter().flat_map(|l| l.run(&conds[p])).collect::<Vec<f32>>()).collect();
        Ok(Job::Table { name, shape: vec![rows.len(), width], data })
    };
    let every: Vec<usize> = (0..passes.len()).collect();
    let last: Vec<usize> = every.iter().copied().filter(|&p| passes[p].1 + 1 == passes[p].0).collect();
    let mut out = vec![bake(
        "model.loop_seam.cond".into(),
        &["entry_gamma", "entry_beta", "input_mix", "exit_gate"].map(|h| (format!("model.loop_seam.{h}"), hidden)),
        &every,
    )?];
    for li in r.n_input_layers..arch.num_layers {
        let p = format!("model.layers.{li}.loop_conditioning");
        let heads = [("gamma_head", hidden), ("beta_head", hidden), ("gate_head", hidden), ("adapter_gate", rank)].map(|(h, n)| (format!("{p}.{h}"), n));
        let rows = if li < r.n_input_layers + r.n_recurrent_layers { &every } else { &last };
        out.push(bake(format!("model.layers.{li}.cond"), &heads, rows)?);
    }
    Ok(out)
}

/// Convert the checkpoint in `dir` into `output` under the `quant` profile.
pub fn convert(dir: &Path, quant: &str, output: &str) -> anyhow::Result<()> {
    let (codec, profile, quant_type) = parse_profile(quant)?;
    let t0 = std::time::Instant::now();
    let config = read_json(dir, "config.json").ok_or_else(|| anyhow::anyhow!("{}: no readable config.json", dir.display()))?;
    anyhow::ensure!(detect(&config), "{}: not a Dory 2.0 checkpoint", dir.display());
    let arch = arch_of(&config)?;
    let n_cond = config.get("loop_conditioning_hidden_size").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    anyhow::ensure!(n_cond > 0 && n_cond % 2 == 0, "{ARCH_NAME}: loop_conditioning_hidden_size {n_cond}");
    let tokenizer_config = read_json(dir, "tokenizer_config.json");
    let generation = read_json(dir, "generation_config.json");
    let vocab_bytes = std::fs::read(dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{}: tokenizer.json: {e}", dir.display()))?;
    let chat_template = std::fs::read_to_string(dir.join("chat_template.jinja"))
        .ok()
        .or_else(|| tokenizer_config.as_ref()?.get("chat_template")?.as_str().map(str::to_string));

    let src = Sources::open(dir)?;
    let baked = tables(&src, &arch, n_cond)?;
    // globals, then the layers in order
    let mut raws: Vec<&String> = src.by_name.keys().collect();
    let place = |n: &str| n.strip_prefix("model.layers.").and_then(|r| r.split('.').next()).and_then(|i| i.parse::<usize>().ok()).map_or(0, |i| i + 1);
    raws.sort_by(|a, b| place(a).cmp(&place(b)).then(a.cmp(b)));
    let mut jobs: Vec<Job> = Vec::new();
    for raw in raws {
        let Some(name) = canon(raw) else { continue };
        let (_, m) = src.get(raw)?;
        // depthwise taps `[channels, 1, kernel]` → `[channels, kernel]`
        let shape = if m.shape.len() == 3 && m.shape[1] == 1 { vec![m.shape[0], m.shape[2]] } else { m.shape.clone() };
        let codec = is_matrix(&name, &shape).then(|| tensor_quant_override(&name).unwrap_or(codec_of(codec, &name)));
        jobs.push(Job::Copy { name, src: raw.clone(), shape, codec });
    }
    jobs.extend(baked);
    let have: HashSet<&str> = jobs.iter().map(|j| if let Job::Copy { name, .. } | Job::Table { name, .. } = j { name.as_str() } else { "" }).collect();
    for n in ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight", "model.state_update.proj.weight", "model.state_update.base_alpha_raw"] {
        anyhow::ensure!(have.contains(n), "{ARCH_NAME}: {n} missing");
    }

    let gap = CmfStreamWriter::head_reserve_for(jobs.len(), 64);
    let tmp = format!("{output}.part");
    let mut w = CmfStreamWriter::new(&tmp, gap).map_err(|e| anyhow::anyhow!("create {tmp}: {e}"))?;
    let threads = crate::convert::encode_threads().max(1);
    let mut done = 0usize;
    for batch in jobs.chunks(threads) {
        let enc: Vec<anyhow::Result<(TensorDtype, Vec<u8>)>> = std::thread::scope(|sc| {
            let hs: Vec<_> = batch
                .iter()
                .map(|j| {
                    let src = &src;
                    sc.spawn(move || -> anyhow::Result<(TensorDtype, Vec<u8>)> {
                        Ok(match j {
                            Job::Table { data, .. } => (TensorDtype::F32, data.iter().flat_map(|v| v.to_le_bytes()).collect()),
                            Job::Copy { src: name, shape, codec, .. } => {
                                let (f, m) = src.get(name)?;
                                match codec {
                                    Some(q) => quantize_2d(*q, &to_f32(&m.dtype, f.bytes(m))?, shape[0], shape[1]),
                                    None => (exact_dtype(&m.dtype)?, f.bytes(m).to_vec()),
                                }
                            }
                        })
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("encoder thread")).collect()
        });
        for (j, r) in batch.iter().zip(enc) {
            let (dt, bytes) = r?;
            let (Job::Copy { name, shape, .. } | Job::Table { name, shape, .. }) = j;
            w.push(name, dt, shape, &bytes).map_err(|e| anyhow::anyhow!("write {name}: {e}"))?;
        }
        let before = done;
        done += batch.len();
        if done / 100 != before / 100 {
            eprintln!("  {done}/{} tensors, {:.0}s", jobs.len(), t0.elapsed().as_secs_f64());
        }
    }

    let ids = |v: Option<&serde_json::Value>| -> Vec<u32> {
        match v {
            Some(serde_json::Value::Array(a)) => a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect(),
            Some(v) => v.as_u64().map(|v| v as u32).into_iter().collect(),
            None => Vec::new(),
        }
    };
    let mut eos = ids(generation.as_ref().and_then(|g| g.get("eos_token_id")));
    for e in ids(config.get("eos_token_id")) {
        if !eos.contains(&e) {
            eos.push(e);
        }
    }
    let base_model = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let header = CmfHeader {
        format: "cmf".into(),
        version: cortiq_core::CMF_VERSION,
        arch,
        quant_type,
        provenance: Some(serde_json::json!({
            "source": dir.display().to_string(),
            "base_model": base_model,
            "quant": profile,
            // the release's generation_config.json
            "sampling": crate::convert::sampling_defaults().unwrap_or_else(|| serde_json::json!({ "temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0 })),
        })),
        tokenizer_config: Some(TokenizerBundle {
            chat_template,
            eos_token_ids: eos,
            bos_token_id: ids(config.get("bos_token_id")).first().copied(),
            pad_token_id: ids(config.get("pad_token_id")).first().copied(),
        }),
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
    eprintln!("{output}: {count} tensors, {:.2} GB ({profile}) in {:.0}s", std::fs::metadata(output)?.len() as f64 / 1e9, t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_names() {
        assert_eq!(canon("model.norm_f.weight").as_deref(), Some("model.norm.weight"));
        assert_eq!(canon("model.layers.3.mixer.up_proj.weight").as_deref(), Some("model.layers.3.mixer.up_proj.weight"));
        assert_eq!(canon("model.layers.14.loop_conditioning.up_proj.weight").as_deref(), Some("model.layers.14.adapter.up.weight"));
        assert_eq!(canon("model.layers.14.loop_conditioning.gate_head.bias"), None);
        assert_eq!(canon("model.loop_seam.entry_norm.weight").as_deref(), Some("model.loop_seam.entry_norm.weight"));
        assert_eq!(canon("model.loop_seam.input_mix.weight"), None);
        assert_eq!(canon("model.loop_conditioner.mlp.0.weight"), None);
    }

    #[test]
    fn only_projections_go_on_the_codec() {
        for n in ["model.layers.0.mixer.v_proj.weight", "lm_head.weight", "model.layers.20.adapter.down.weight", "model.state_update.proj.weight"] {
            assert!(is_matrix(n, &[256, 3072]), "{n}");
        }
        for n in ["model.layers.0.mixer.a_proj.weight", "model.layers.0.mixer.b_proj.weight", "model.layers.0.mixer.conv1d.weight"] {
            assert!(!is_matrix(n, &[96, 3072]), "{n}");
        }
        assert!(!is_matrix("model.layers.0.norm.weight", &[3072]));
        assert!(!is_matrix("model.layers.20.cond", &[10, 9472]));
        assert_eq!(codec_of(Quant::Q4TiledP, "lm_head.weight"), Quant::Q8_2f);
        assert_eq!(codec_of(Quant::Q4TiledP, "model.embed_tokens.weight"), Quant::Q4TiledP);
    }

    #[test]
    fn the_condition_of_a_pass_reads_its_place_and_the_budget() {
        // An identity-like conditioner: `up` copies the first half, `down` sums nothing in.
        let (half, n) = (2usize, 4usize);
        let mut w = vec![0f32; n * 2 * n];
        for i in 0..n {
            w[i * 2 * n + i] = 1.0;
        }
        let up = Linear { w, b: vec![0.0; n] };
        let mut w = vec![0f32; n * n];
        for i in 0..n {
            w[i * n + i] = 1.0;
        }
        let down = Linear { w, b: vec![0.5; n] };
        let c = condition(&up, &down, half, 0, 2, 4);
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let want = [50f64.cos(), 5f64.cos(), 50f64.sin(), 5f64.sin()].map(|x| silu(x) + 0.5);
        for (a, b) in c.iter().zip(want) {
            assert!((*a as f64 - b).abs() < 1e-5, "{a} {b}");
        }
    }
}
