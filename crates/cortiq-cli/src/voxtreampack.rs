//! `cortiq voxtream-pack`: one CMF file from the three networks VoXtream3
//! (herimor/voxtream3) speaks with.
//!
//! - the VoXtream3 checkpoint (`model.safetensors`, bf16 matrices): the
//!   phoneme, temporal and depth Llama stacks, the semantic head and the
//!   mixture-of-Gaussians head, as `vx.*`;
//! - Kyutai's Mimi codec (`tokenizer-e351c8d8-checkpoint125.safetensors`,
//!   f32), which encodes the voice prompt and decodes the generated frames,
//!   as `mimi.*`;
//! - the ReDimNet2-B3 speaker encoder (`b3-vb2+vox2+cnc2_v0-lm.pt`), as
//!   `spk.*`.
//!
//! Matrices of the stacks and heads are stored as q8_2f (`--quant q8_2f`,
//! the default) or kept bf16 (`--quant bf16`); embedding tables and the MoG
//! codebooks stay bf16, norms f32. Mimi's convolutions are f16, its
//! transformer matrices follow `--quant` (layer scales folded into the
//! output rows first), and its codebooks are precomputed from the EMA sums.
//! The speaker encoder is small and stays f32. The configs the runtime needs
//! (model config, phoneme vocabulary, generator and speaking-rate settings)
//! go to the header's `provenance.voxtream`.

use crate::convert::{open_safetensors, to_f32, SafeTensors};
use crate::torchpt::{Checkpoint, Val};
use anyhow::{Context, anyhow, ensure};
use cortiq_core::CmfModel;
use cortiq_core::format::{CmfHeader, TensorSpec};
use cortiq_core::quant::{encode_q8_2f, f32_to_f16};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use std::path::Path;

/// The generator settings of voxtream 0.3 (`configs/generator.json`), used
/// when the source directory has no copy.
const GENERATOR_DEFAULT: &str = r#"{"num_codebooks":32,"audio_delay_frames":1,"audio_pad_token":2049,"mimi_sr":24000,"mimi_vocab_size":2048,"mimi_frame_ms":80,"spk_enc_sr":16000,"max_prompt_sec":20,"min_prompt_sec":1,"normalize_prompt_loudness":true,"prompt_loudness_lufs":-23.0,"max_phone_tokens":6000,"temperature":0.9,"topk":50,"top_p":0.9,"cfg_gamma":2.0,"cfg_ac_gamma":2.0,"mog_cfg_gamma":2.0,"phoneme_index_map":{"0":[0,1],"1":[0,2],"2":[1,1],"3":[1,2],"4":[2,1],"5":[2,2]},"num_phones_per_frame":2,"spk_rate_window_sec":2.0,"max_audio_length_ms":300000,"frame_repeat_counter":25,"final_phone_hold_frames":4,"start_retry_frames":12,"start_retry_attempts":3,"start_lead_in_frames":1,"stall_kicks":2,"audio_window_size":625,"prompt_attention_bias":1.0,"prompt_attention_bias_start_sec":50.0,"sink_tail_window_divisor":8}"#;

struct Out {
    specs: Vec<TensorSpec>,
    quant: Quant,
}

#[derive(Clone, Copy, PartialEq)]
enum Quant {
    Q8_2f,
    Bf16,
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| f32_to_f16(*x).to_le_bytes()).collect()
}

/// Round-to-nearest-even bf16 bits of an f32.
fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return 0x7fc0;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

impl Out {
    fn push(&mut self, name: impl Into<String>, dtype: TensorDtype, shape: Vec<usize>, data: Vec<u8>) {
        self.specs.push(TensorSpec { name: name.into(), dtype, shape, data });
    }
    fn f32(&mut self, name: impl Into<String>, shape: Vec<usize>, v: &[f32]) {
        self.push(name, TensorDtype::F32, shape, f32_bytes(v));
    }
    fn f16(&mut self, name: impl Into<String>, shape: Vec<usize>, v: &[f32]) {
        self.push(name, TensorDtype::F16, shape, f16_bytes(v));
    }
    /// A bf16 table: the source's own bits when it is bf16, else rounded.
    fn bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, v: &[f32]) {
        let data = v.iter().flat_map(|x| bf16_bits(*x).to_le_bytes()).collect();
        self.push(name, TensorDtype::Bf16, shape, data);
    }
    /// A `[rows, cols]` matrix of a linear layer, by `--quant`.
    fn matrix(&mut self, name: impl Into<String>, rows: usize, cols: usize, v: &[f32]) {
        assert_eq!(v.len(), rows * cols);
        let name = name.into();
        // CMF_VX_KEEP=prefix,prefix: those matrices stay bf16 (precision study).
        let keep = std::env::var("CMF_VX_KEEP").unwrap_or_default();
        if keep.split(',').any(|p| !p.is_empty() && name.starts_with(p)) {
            return self.bf16(name, vec![rows, cols], v);
        }
        match self.quant {
            Quant::Q8_2f if rows >= 16 && cols >= 16 => {
                self.push(name, TensorDtype::Q8_2f, vec![rows, cols], encode_q8_2f(v, rows, cols))
            }
            Quant::Q8_2f => self.f32(name, vec![rows, cols], v),
            Quant::Bf16 => self.bf16(name, vec![rows, cols], v),
        }
    }
}

fn read(st: &SafeTensors, name: &str) -> anyhow::Result<(Vec<usize>, Vec<f32>)> {
    let m = st.tensors.iter().find(|t| t.name == name).ok_or_else(|| anyhow!("{}: no tensor {name}", st.name))?;
    Ok((m.shape.clone(), to_f32(&m.dtype, st.bytes(m))?))
}

/// The VoXtream3 checkpoint.
fn pack_model(out: &mut Out, st: &SafeTensors) -> anyhow::Result<()> {
    let tables = [
        "phone_embeddings.weight",
        "phone_attr_embeddings.weight",
        "lang_embeddings.weight",
        "audio_embeddings.weight",
        "mog_input_special.weight",
        "mog_codebooks",
    ];
    let mut names: Vec<&str> = st.tensors.iter().map(|t| t.name.as_str()).collect();
    names.sort();
    for name in names {
        let (shape, v) = read(st, name)?;
        let cmf = format!("vx.{name}");
        if tables.contains(&name) {
            out.bf16(cmf, shape, &v);
        } else if name == "mog_ar_head" {
            // [levels, 1024, 2050] used as h @ W: one [2048, 1024] matrix a
            // level (the two special columns are never read).
            ensure!(shape.len() == 3 && shape[2] >= 2048, "mog_ar_head {shape:?}");
            let (lv, d, v_all) = (shape[0], shape[1], shape[2]);
            for l in 0..lv {
                let mut t = vec![0f32; 2048 * d];
                for i in 0..d {
                    for o in 0..2048 {
                        t[o * d + i] = v[l * d * v_all + i * v_all + o];
                    }
                }
                out.matrix(format!("vx.mog_ar_head.{l}"), 2048, d, &t);
            }
        } else if name == "mog_head.low_mat" {
            // [components, latent, rank]: rows of `rank` columns.
            ensure!(shape.len() == 3, "low_mat {shape:?}");
            out.matrix(cmf, shape[0] * shape[1], shape[2], &v);
        } else if shape.len() == 2 && shape[0] >= 16 {
            out.matrix(cmf, shape[0], shape[1], &v);
        } else {
            out.f32(cmf, shape, &v);
        }
    }
    Ok(())
}

/// Mimi: returns `latent_scale`'s numerator, ‖E_rest[0]‖_F.
fn pack_mimi(out: &mut Out, st: &SafeTensors) -> anyhow::Result<f64> {
    let codebook = |prefix: &str| -> anyhow::Result<Vec<f32>> {
        let (shape, sum) = read(st, &format!("{prefix}._codebook.embedding_sum"))?;
        let (_, usage) = read(st, &format!("{prefix}._codebook.cluster_usage"))?;
        let dim = shape[1];
        Ok(sum
            .chunks(dim)
            .zip(&usage)
            .flat_map(|(row, &u)| {
                let u = u.max(1e-5);
                row.iter().map(move |x| x / u)
            })
            .collect())
    };
    // Quantizer.
    let e_first = codebook("quantizer.rvq_first.vq.layers.0")?;
    out.f32("mimi.rvq_first.codebook", vec![2048, 256], &e_first);
    let mut e_rest = Vec::with_capacity(31 * 2048 * 256);
    let mut norm0 = 0f64;
    for k in 0..31 {
        let e = codebook(&format!("quantizer.rvq_rest.vq.layers.{k}"))?;
        if k == 0 {
            norm0 = e.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
        }
        e_rest.extend_from_slice(&e);
    }
    out.f16("mimi.rvq_rest.codebooks", vec![31 * 2048, 256], &e_rest);
    for (src, dst) in [
        ("quantizer.rvq_first.input_proj.weight", "mimi.rvq_first.input_proj"),
        ("quantizer.rvq_first.output_proj.weight", "mimi.rvq_first.output_proj"),
        ("quantizer.rvq_rest.input_proj.weight", "mimi.rvq_rest.input_proj"),
        ("quantizer.rvq_rest.output_proj.weight", "mimi.rvq_rest.output_proj"),
    ] {
        let (shape, v) = read(st, src)?;
        out.f32(dst, vec![shape[0], shape[1]], &v);
    }
    // The semantic code's 512-d decoder input, one row a code:
    // output_proj · E_first[c].
    let (_, wout) = read(st, "quantizer.rvq_first.output_proj.weight")?;
    let mut table = vec![0f32; 2048 * 512];
    for c in 0..2048 {
        let e = &e_first[c * 256..(c + 1) * 256];
        for o in 0..512 {
            let w = &wout[o * 256..(o + 1) * 256];
            table[c * 512 + o] = w.iter().zip(e).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
        }
    }
    out.f32("mimi.rvq_first.decoded", vec![2048, 512], &table);
    // Resampling convolutions.
    let (shape, v) = read(st, "downsample.conv.conv.conv.weight")?;
    out.f16("mimi.downsample", shape, &v);
    let (shape, v) = read(st, "upsample.convtr.convtr.convtr.weight")?;
    out.f32("mimi.upsample", shape, &v);
    // Transformers.
    for side in ["encoder", "decoder"] {
        for l in 0..8 {
            let p = format!("{side}_transformer.transformer.layers.{l}");
            let q = format!("mimi.{side}_tf.{l}");
            for n in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"] {
                let (shape, v) = read(st, &format!("{p}.{n}"))?;
                out.f32(format!("{q}.{n}"), shape, &v);
            }
            let (_, ls1) = read(st, &format!("{p}.layer_scale_1.scale"))?;
            let (_, ls2) = read(st, &format!("{p}.layer_scale_2.scale"))?;
            let (_, w) = read(st, &format!("{p}.self_attn.in_proj_weight"))?;
            out.matrix(format!("{q}.in_proj"), 1536, 512, &w);
            let (_, mut w) = read(st, &format!("{p}.self_attn.out_proj.weight"))?;
            for (o, s) in ls1.iter().enumerate() {
                w[o * 512..(o + 1) * 512].iter_mut().for_each(|x| *x *= s);
            }
            out.matrix(format!("{q}.out_proj"), 512, 512, &w);
            let (_, w) = read(st, &format!("{p}.linear1.weight"))?;
            out.matrix(format!("{q}.linear1"), 2048, 512, &w);
            let (_, mut w) = read(st, &format!("{p}.linear2.weight"))?;
            for (o, s) in ls2.iter().enumerate() {
                w[o * 2048..(o + 1) * 2048].iter_mut().for_each(|x| *x *= s);
            }
            out.matrix(format!("{q}.linear2"), 512, 2048, &w);
        }
    }
    // SEANet encoder and decoder convolutions (weights f16, biases f32).
    let mut names: Vec<&str> = st
        .tensors
        .iter()
        .map(|t| t.name.as_str())
        .filter(|n| n.starts_with("encoder.model.") || n.starts_with("decoder.model."))
        .collect();
    names.sort();
    for name in names {
        let (shape, v) = read(st, name)?;
        let short = name.replace(".conv.conv.", ".").replace(".convtr.convtr.", ".");
        if name.ends_with(".bias") {
            out.f32(format!("mimi.{short}"), shape, &v);
        } else {
            out.f16(format!("mimi.{short}"), shape, &v);
        }
    }
    Ok(norm0)
}

/// ReDimNet2: every f32 tensor of the state dict, strides applied.
fn pack_speaker(out: &mut Out, path: &Path) -> anyhow::Result<serde_json::Value> {
    let ck = Checkpoint::open(path)?;
    let sd = Checkpoint::get(&ck.root, "state_dict").ok_or_else(|| anyhow!("{}: no state_dict", path.display()))?;
    let mut n = 0;
    for (name, t) in Checkpoint::tensors(sd) {
        if t.class != "FloatStorage" {
            continue;
        }
        let v = ck.f32(&t)?;
        let shape = if t.shape.is_empty() { vec![1] } else { t.shape.clone() };
        out.f32(format!("spk.{name}"), shape, &v);
        n += 1;
    }
    ensure!(n > 600, "{}: only {n} speaker-encoder tensors", path.display());
    let cfg = Checkpoint::get(&ck.root, "model_config").map(val_json).unwrap_or(serde_json::Value::Null);
    Ok(cfg)
}

fn val_json(v: &Val) -> serde_json::Value {
    use serde_json::Value as J;
    match v {
        Val::None | Val::Mark | Val::Global(_) | Val::Storage { .. } | Val::Tensor(_) | Val::Bytes(_) => J::Null,
        Val::Bool(b) => J::Bool(*b),
        Val::Int(i) => J::from(*i),
        Val::Float(f) => serde_json::Number::from_f64(*f).map_or(J::Null, J::Number),
        Val::Str(s) => J::String(s.clone()),
        Val::List(l) | Val::Tuple(l) => J::Array(l.iter().map(val_json).collect()),
        Val::Dict(d) => J::Object(
            d.iter()
                .filter_map(|(k, v)| match k {
                    Val::Str(k) => Some((k.clone(), val_json(v))),
                    _ => None,
                })
                .collect(),
        ),
    }
}

fn json_file(dir: &Path, name: &str) -> anyhow::Result<Option<serde_json::Value>> {
    let p = dir.join(name);
    if !p.exists() {
        return Ok(None);
    }
    let b = std::fs::read(&p).with_context(|| p.display().to_string())?;
    Ok(Some(serde_json::from_slice(&b).with_context(|| p.display().to_string())?))
}

/// Pack `source` (config.json, model.safetensors, phoneme_vocab.json and,
/// optionally, generator.json / speaking_rate.json), the Mimi checkpoint and
/// the speaker encoder into `output`.
pub fn cmd_voxtream_pack(source: &str, mimi: &str, speaker: &str, output: &str, quant: &str) -> anyhow::Result<()> {
    let dir = Path::new(source);
    let quant = match quant {
        "q8_2f" => Quant::Q8_2f,
        "bf16" => Quant::Bf16,
        q => anyhow::bail!("--quant {q}: use q8_2f or bf16"),
    };
    let config = json_file(dir, "config.json")?.ok_or_else(|| anyhow!("{source}: no config.json"))?;
    ensure!(
        config.get("temp_former").and_then(|v| v.as_str()) == Some("temp_former")
            && config.get("dep_former_head").and_then(|v| v.as_str()) == Some("mog"),
        "{source}: not a VoXtream3 checkpoint (needs temp_former and a mog depth head)"
    );
    let vocab = json_file(dir, "phoneme_vocab.json")?.ok_or_else(|| anyhow!("{source}: no phoneme_vocab.json"))?;
    let generator = match json_file(dir, "generator.json")? {
        Some(g) => g,
        None => serde_json::from_str(GENERATOR_DEFAULT)?,
    };
    let rate = json_file(dir, "speaking_rate.json")?.unwrap_or(serde_json::Value::Null);

    let mut out = Out { specs: Vec::new(), quant };
    let st = open_safetensors(&dir.join("model.safetensors"))?;
    pack_model(&mut out, &st)?;
    let (cb_shape, cb) = read(&st, "mog_codebooks")?;
    ensure!(cb_shape.len() == 3 && cb_shape[1] == 2048, "mog_codebooks {cb_shape:?}");
    let mog_norm0 = cb[..2048 * cb_shape[2]].iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    drop(st);
    let mst = open_safetensors(Path::new(mimi))?;
    let mimi_norm0 = pack_mimi(&mut out, &mst)?;
    drop(mst);
    let spk_config = pack_speaker(&mut out, Path::new(speaker))?;
    let latent_scale = mimi_norm0 / mog_norm0;

    let arch: ModelArch = serde_json::from_value(serde_json::json!({
        "arch_name": "voxtream3",
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_layers": 12,
        "num_attention_heads": 16,
        "num_kv_heads": 4,
        "head_dim": 64,
        "vocab_size": 12300,
        "layer_types": vec!["FullAttention"; 12],
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "hidden_act": "silu",
        "max_position_embeddings": 2048,
        "linear_conv_kernel_dim": null,
        "linear_num_key_heads": null,
        "linear_num_value_heads": null,
    }))
    .context("VoXtream3 CMF architecture")?;
    let header = CmfHeader {
        format: "cmf".into(),
        version: cortiq_core::CMF_VERSION,
        arch,
        quant_type: if quant == Quant::Q8_2f { QuantType::Q8_2f } else { QuantType::BF16 },
        provenance: Some(serde_json::json!({
            "source_model": "herimor/voxtream3",
            "license": "CC-BY-NC-4.0",
            "voxtream": {
                "config": config,
                "phoneme_vocab": vocab,
                "generator": generator,
                "speaking_rate": rate,
                "mimi": {
                    "source": "kyutai/moshiko-pytorch-bf16 tokenizer-e351c8d8-checkpoint125.safetensors",
                    "latent_scale": latent_scale,
                },
                "speaker": {
                    "source": "PalabraAI/redimnet2 v1.0.0 b3-vb2+vox2+cnc2_v0-lm.pt",
                    "model_config": spk_config,
                },
                "packing": { "tool": "cortiq voxtream-pack", "quant": if quant == Quant::Q8_2f { "q8_2f" } else { "bf16" } },
            },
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
    CmfModel::write(output, &header, &out.specs, None, None).map_err(|e| anyhow!("write {output}: {e}"))?;
    let size = std::fs::metadata(output)?.len();
    println!(
        "{output}: {} tensors, {:.1} MB (latent scale {latent_scale:.6})",
        out.specs.len(),
        size as f64 / (1 << 20) as f64
    );
    Ok(())
}
