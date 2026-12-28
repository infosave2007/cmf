//! Fish Audio Drama 3 (`fish_omni`) → CMF, the parts the generic converter
//! does not know: the config of its Qwen3.5-MoE trunk, the codebook tower,
//! the rows of the output head that speech can reach, and the audio codec of
//! `codec.pth`.
//!
//! In the file: the trunk under its usual names (no `lm_head`: a frame's
//! main token is a semantic id or the end of speech) and, beside it,
//! `d3.semantic_head.weight` `[4096, d]`, `d3.eos_head.weight` `[1, d]`,
//! `d3.codebook_embeddings.weight`, the codec `d3.codec.*` and the tower.
//!
//! A tower layer mixes a code's embedding into the hidden state and runs one
//! pre-norm block over time: Qwen3.5's full-attention layer in another
//! layout. `d3.tower.N.*` holds it in the engine's, exactly:
//! `wqkv` cut into `q_proj` (each head's query rows, then its gate rows),
//! `k_proj` and `v_proj`, the rotary channels moved from interleaved pairs to
//! halves (`layers.0.*`, `norm.weight`); `eh_proj · [enorm(e), hnorm(h)]` as
//! `hidden_proj · hnorm(h)` plus a row of `embed.weight`, the embedding table
//! already taken through `enorm` and its half of `eh_proj`. The first layer
//! adds other embeddings to `e`, so it keeps `enorm` and `embed_proj`.
//! Residual codebooks hold 1024 codes: their tables and heads keep those rows.

use crate::convert::{SafeTensors, TensorMeta};
use crate::torchpt::Checkpoint;
use anyhow::{Context, anyhow, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

pub(crate) const MODEL_TYPE: &str = "fish_omni";
/// The shard name of the codec's tensors in a conversion.
pub(crate) const CODEC_SHARD: &str = "drama3_codec.pth";

pub(crate) fn is_drama3_config(config: &Value) -> bool {
    config.get("model_type").and_then(Value::as_str) == Some(MODEL_TYPE)
}

pub(crate) fn is_drama3(dir: &Path) -> bool {
    std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .is_some_and(|c| is_drama3_config(&c))
}

/// The trunk as the Qwen3.5-MoE text config it is, after checking every
/// setting the engine takes for granted.
pub(crate) fn trunk_config(config: &Value) -> anyhow::Result<Value> {
    let mut text = config.get("text_config").cloned().ok_or_else(|| anyhow!("fish_omni: no text_config"))?;
    let tower = config.get("audio_decoder_config").ok_or_else(|| anyhow!("fish_omni: no audio_decoder_config"))?;
    ensure!(
        config["speech_template_version"] == "reference-bracket-v1",
        "fish_omni: speech template {} is not supported",
        config["speech_template_version"]
    );
    for (k, want) in [
        ("attn_output_gate", json!(true)),
        ("hidden_act", json!("silu")),
        ("rotary_interleaved", json!(false)),
        ("shared_expert_gate", json!(true)),
        ("use_qk_norm", json!(true)),
        ("attention_bias", json!(false)),
    ] {
        ensure!(text[k] == want, "fish_omni: text_config.{k} = {} is not supported", text[k]);
    }
    for (k, want) in [
        ("decoder_type", json!("codebook_mtp_shared")),
        ("attention_output_gate", json!(true)),
        ("rotary_interleaved", json!(true)),
        ("vq_feature_placement", json!("backbone_partial")),
        ("vq_backbone_codebooks", json!(1)),
        ("use_moe", json!(false)),
        ("mtp_use_swa", json!(false)),
    ] {
        ensure!(tower[k] == want, "fish_omni: audio_decoder_config.{k} = {} is not supported", tower[k]);
    }
    let (lo, hi) = semantic_range(config)?;
    ensure!(
        Some((hi - lo + 1) as u64) == tower["vocab_size"].as_u64(),
        "fish_omni: the semantic ids and the codebook size disagree"
    );
    // a tower layer runs as a one-layer stack of the trunk's own geometry
    let rope = if text["rope_parameters"].is_object() { text["rope_parameters"].clone() } else { text.clone() };
    for (k, ours, trunk) in [
        ("dim", "hidden_size", &text["hidden_size"]),
        ("n_head", "num_attention_heads", &text["num_attention_heads"]),
        ("n_local_heads", "num_key_value_heads", &text["num_key_value_heads"]),
        ("head_dim", "head_dim", &text["head_dim"]),
        ("norm_eps", "rms_norm_eps", &text["rms_norm_eps"]),
        ("rope_base", "rope_theta", &rope["rope_theta"]),
        ("rotary_percent", "partial_rotary_factor", &rope["partial_rotary_factor"]),
    ] {
        let same = tower[k].as_f64().is_some() && tower[k].as_f64() == trunk.as_f64();
        ensure!(same, "fish_omni: audio_decoder_config.{k} = {} against the trunk's {ours} = {trunk}", tower[k]);
    }
    text["model_type"] = json!("qwen3_5_moe_text");
    // the file has no lm_head: speech reads `d3.semantic_head` / `d3.eos_head`
    text["tie_word_embeddings"] = json!(true);
    Ok(text)
}

fn semantic_range(config: &Value) -> anyhow::Result<(usize, usize)> {
    let id = |k: &str| config[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("fish_omni: no {k}"));
    let (lo, hi) = (id("semantic_start_token_id")?, id("semantic_end_token_id")?);
    ensure!(lo <= hi, "fish_omni: semantic ids {lo}..={hi}");
    Ok((lo, hi))
}

/// Tensors that stay f16 in every profile: what is read by rows, the heads,
/// the projections of the mix and the codec. A tower layer's own matrices
/// follow the profile.
pub(crate) fn keeps_f16(name: &str) -> bool {
    name.starts_with("d3.") && !name.contains(".layers.0.") || name.starts_with("d3.codec.")
}

/// Tensors that stay f32: a voice's codes are the nearest codebook rows.
pub(crate) fn keeps_f32(name: &str) -> bool {
    name.starts_with("d3.codec.") && name.ends_with(".codebook.weight")
}

/// Codes a residual codebook of the codec holds (the tower's tables and
/// heads are as wide as the semantic one's 4096).
const RESIDUAL_CODES: usize = 1024;
/// The shard name of the tower's tensors in a conversion.
pub(crate) const TOWER_SHARD: &str = "drama3_tower.safetensors";
const TOWER_PREFIXES: [&str; 3] = ["audio_decoder.", "audio_decoder_mtp_shared.", "audio_decoder_mtp."];

fn usize_of(v: &Value, k: &str) -> anyhow::Result<usize> {
    v[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("fish_omni: audio_decoder_config has no {k}"))
}

/// The number of tensors `tower_shard` yields.
pub(crate) fn tower_count(config: &Value) -> anyhow::Result<usize> {
    let c = &config["audio_decoder_config"];
    let (shared, books) = (usize_of(c, "shared_enrichment_layers")?, usize_of(c, "num_codebooks")?);
    Ok((shared + books - 1) * 15 + (books - 1) + 3)
}

/// Leave the tower's source tensors out of a shard: `tower_shard` holds them.
pub(crate) fn drop_tower(st: &mut SafeTensors) {
    st.tensors.retain(|m| !TOWER_PREFIXES.iter().any(|p| m.name.starts_with(p)));
}

/// The channel each half-split rotary channel comes from: the source rotates
/// the pairs `(2j, 2j + 1)` of the first `rotary`, the engine `(j, j + r/2)`.
fn half_split(head_dim: usize, rotary: usize) -> Vec<usize> {
    let half = rotary / 2;
    (0..head_dim).map(|j| if j < half { 2 * j } else if j < rotary { 2 * (j - half) + 1 } else { j }).collect()
}

/// `x / rms(x) · (1 + w)`, a row at a time.
fn zero_centered_rms(x: &mut [f32], w: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(w.len()) {
        let ms = row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / w.len() as f64;
        let r = 1.0 / (ms + eps as f64).sqrt();
        for (v, &g) in row.iter_mut().zip(w) {
            *v = (*v as f64 * r * (1.0 + g as f64)) as f32;
        }
    }
}

/// Take the codebook tower out of the source shards and lay it out for the
/// engine (the module's note). Everything but the folded embedding tables is
/// the source's own bf16 values, moved.
pub(crate) fn tower_shard(files: &mut [SafeTensors], config: &Value) -> anyhow::Result<SafeTensors> {
    let c = &config["audio_decoder_config"];
    let (d, ffn, heads, kv, hd) =
        (usize_of(c, "dim")?, usize_of(c, "intermediate_size")?, usize_of(c, "n_head")?, usize_of(c, "n_local_heads")?, usize_of(c, "head_dim")?);
    let (books, codes, shared) = (usize_of(c, "num_codebooks")?, usize_of(c, "vocab_size")?, usize_of(c, "shared_enrichment_layers")?);
    let eps = c["norm_eps"].as_f64().ok_or_else(|| anyhow!("fish_omni: audio_decoder_config has no norm_eps"))? as f32;
    let real = |k: &str| c[k].as_f64().ok_or_else(|| anyhow!("fish_omni: audio_decoder_config has no {k}"));
    let rotary = (hd as f64 * real("rotary_percent")?) as usize;
    ensure!(shared > 0 && rotary <= hd && rotary.is_multiple_of(4) && codes >= RESIDUAL_CODES, "fish_omni: an audio decoder of another shape");
    let mut src: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for st in files.iter_mut() {
        for m in st.tensors.iter().filter(|m| TOWER_PREFIXES.iter().any(|p| m.name.starts_with(p))) {
            ensure!(m.dtype == "BF16", "fish_omni: {} is {}", m.name, m.dtype);
            src.insert(m.name.clone(), st.bytes(m).to_vec());
        }
        drop_tower(st);
    }
    let mut take = |name: String, values: usize| -> anyhow::Result<Vec<u8>> {
        let b = src.remove(&name).ok_or_else(|| anyhow!("fish_omni: no {name}"))?;
        ensure!(b.len() == values * 2, "fish_omni: {name} has {} values, expected {values}", b.len() / 2);
        Ok(b)
    };
    let f32s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect() };
    // rows of `width` values, in the order given
    let rows = |b: &[u8], width: usize, order: &mut dyn Iterator<Item = usize>| -> Vec<u8> {
        order.flat_map(|r| b[r * width * 2..(r + 1) * width * 2].iter().copied()).collect()
    };
    let perm = half_split(hd, rotary);
    let mut out: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for n in 0..shared + books - 1 {
        let (from, table, table_rows) = if n < shared {
            (format!("audio_decoder_mtp_shared.layers.{n}"), "semantic_embedding", codes)
        } else {
            // the first residual layer reads the semantic code, the others a residual one
            (format!("audio_decoder_mtp.layers.{}", n - shared), "codebook_embedding", if n == shared { codes } else { RESIDUAL_CODES })
        };
        let block = format!("{from}.transformer_layer");
        let to = format!("d3.tower.{n}");
        let mut put = |name: &str, shape: Vec<usize>, b: Vec<u8>| out.push((format!("{to}.{name}"), "BF16", shape, b));
        let (qw, kw) = (heads * hd, kv * hd);
        let wqkv = take(format!("{block}.attention.wqkv.weight"), (2 * qw + 2 * kw) * d)?;
        let mut q_rows = (0..heads).flat_map(|h| perm.iter().map(move |&j| h * hd + j).chain((0..hd).map(move |j| qw + h * hd + j)));
        put("layers.0.self_attn.q_proj.weight", vec![2 * qw, d], rows(&wqkv, d, &mut q_rows));
        let mut k_rows = (0..kv).flat_map(|h| perm.iter().map(move |&j| 2 * qw + h * hd + j));
        put("layers.0.self_attn.k_proj.weight", vec![kw, d], rows(&wqkv, d, &mut k_rows));
        put("layers.0.self_attn.v_proj.weight", vec![kw, d], rows(&wqkv, d, &mut (2 * qw + kw..2 * qw + 2 * kw)));
        for (name, src_name) in [("q_norm", "q_norm"), ("k_norm", "k_norm")] {
            let b = take(format!("{block}.attention.{src_name}.weight"), hd)?;
            put(&format!("layers.0.self_attn.{name}.weight"), vec![hd], rows(&b, 1, &mut perm.iter().copied()));
        }
        for (name, src_name, shape) in [
            ("layers.0.self_attn.o_proj.weight", format!("{block}.attention.wo.weight"), vec![d, qw]),
            ("layers.0.input_layernorm.weight", format!("{block}.attention_norm.weight"), vec![d]),
            ("layers.0.post_attention_layernorm.weight", format!("{block}.ffn_norm.weight"), vec![d]),
            ("layers.0.mlp.gate_proj.weight", format!("{block}.feed_forward.w1.weight"), vec![ffn, d]),
            ("layers.0.mlp.up_proj.weight", format!("{block}.feed_forward.w3.weight"), vec![ffn, d]),
            ("layers.0.mlp.down_proj.weight", format!("{block}.feed_forward.w2.weight"), vec![d, ffn]),
            ("norm.weight", format!("{from}.final_layernorm.weight"), vec![d]),
            ("hnorm.weight", format!("{from}.hnorm.weight"), vec![d]),
        ] {
            let b = take(src_name, shape.iter().product())?;
            put(name, shape, b);
        }
        // eh_proj [d, 2d]: the embedding's columns, then the hidden state's
        let eh = take(format!("{from}.eh_proj.weight"), 2 * d * d)?;
        let half = |second: usize| -> Vec<u8> { eh.chunks_exact(4 * d).flat_map(|r| r[second * 2 * d..(second + 1) * 2 * d].iter().copied()).collect() };
        put("hidden_proj.weight", vec![d, d], half(1));
        let enorm = take(format!("{from}.enorm.weight"), d)?;
        let mut emb = take(format!("{from}.{table}.weight"), codes * d)?;
        emb.truncate(table_rows * d * 2);
        if n == 0 {
            put("enorm.weight", vec![d], enorm);
            put("embed_proj.weight", vec![d, d], half(0));
            put("embed.weight", vec![table_rows, d], emb);
        } else {
            let (mut x, w) = (f32s(&emb), f32s(&half(0)));
            zero_centered_rms(&mut x, &f32s(&enorm), eps);
            let mut y = vec![0f32; table_rows * d];
            cortiq_engine::fcd_ops::gemm_nt_host(&x, &w, &mut y, table_rows, d, d, cortiq_engine::pool::Pool::from_env().as_deref());
            out.push((format!("{to}.embed.weight"), "F32", vec![table_rows, d], y.iter().flat_map(|v| v.to_le_bytes()).collect()));
        }
        if n >= shared {
            let mut head = take(format!("audio_decoder_mtp.heads.{}.weight", n - shared), codes * d)?;
            head.truncate(RESIDUAL_CODES * d * 2);
            out.push((format!("{to}.head.weight"), "BF16", vec![RESIDUAL_CODES, d], head));
        }
    }
    // a row for each residual code (codebook 0's own rows are never read: the
    // trunk has the token's embedding, the tower's layers their tables)
    let sums = take("audio_decoder.codebook_embeddings.weight".into(), codes * books * d)?;
    let mut keep = (1..books).flat_map(|b| (0..RESIDUAL_CODES).map(move |r| b * codes + r));
    let n_keep = (books - 1) * RESIDUAL_CODES;
    out.push(("d3.codebook_embeddings.weight".into(), "BF16", vec![n_keep, d], rows(&sums, d, &mut keep)));
    ensure!(src.is_empty(), "fish_omni: tensors of the audio decoder not understood: {:?}", src.keys().take(5).collect::<Vec<_>>());
    debug_assert_eq!(out.len(), tower_count(config)?);
    SafeTensors::from_parts(TOWER_SHARD, out)
}

/// Replace `lm_head.weight` by its rows a frame can draw from: the semantic
/// ids and the end of speech, as two views of the same bytes.
pub(crate) fn split_head(st: &mut SafeTensors, config: &Value) -> anyhow::Result<()> {
    let Some(i) = st.tensors.iter().position(|t| t.name == "lm_head.weight") else {
        return Ok(());
    };
    let (lo, hi) = semantic_range(config)?;
    let eos = config["eos_token_id"].as_u64().ok_or_else(|| anyhow!("fish_omni: no eos_token_id"))? as usize;
    let m = st.tensors.remove(i);
    ensure!(m.shape.len() == 2 && m.shape[0] > hi.max(eos), "fish_omni: lm_head is {:?}", m.shape);
    let row = (m.end - m.start) / m.shape[0];
    for (name, first, rows) in [("d3.semantic_head.weight", lo, hi - lo + 1), ("d3.eos_head.weight", eos, 1)] {
        st.tensors.push(TensorMeta {
            name: name.to_string(),
            dtype: m.dtype.clone(),
            shape: vec![rows, m.shape[1]],
            start: m.start + first * row,
            end: m.start + (first + rows) * row,
        });
    }
    Ok(())
}

/// The number of tensors `codec_shard` yields.
pub(crate) fn codec_count(dir: &Path) -> anyhow::Result<Option<usize>> {
    let path = dir.join("codec.pth");
    if !is_drama3(dir) || !path.exists() {
        return Ok(None);
    }
    let ck = Checkpoint::open_mapped(&path)?;
    Ok(Some(Checkpoint::tensors(&ck.root).iter().filter(|(n, _)| kept(n)).count()))
}

/// Whether a codec tensor makes one of the file's: masks and rotary tables
/// are computed, and a weight norm's gain is folded into its direction.
fn kept(name: &str) -> bool {
    !name.ends_with(".causal_mask") && !name.ends_with(".freqs_cis") && !name.ends_with(".original0") && !name.ends_with(".weight_g")
}

/// `codec.pth` as a source shard: `d3.codec.*` in f32, the weight norms
/// folded (`g · v / ‖v‖` over all but the first axis).
pub(crate) fn codec_shard(dir: &Path) -> anyhow::Result<Option<SafeTensors>> {
    if !is_drama3(dir) {
        return Ok(None);
    }
    let path = dir.join("codec.pth");
    let ck = Checkpoint::open_mapped(&path).context("fish_omni: the audio codec")?;
    let all: BTreeMap<String, _> = Checkpoint::tensors(&ck.root).into_iter().collect();
    ensure!(!all.is_empty(), "{}: no tensors", path.display());
    let read = |name: &str| -> anyhow::Result<(Vec<usize>, Vec<f32>)> {
        let t = all.get(name).ok_or_else(|| anyhow!("codec: no {name}"))?;
        let b = ck.bytes(t)?;
        let v = match t.class.as_str() {
            "FloatStorage" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            "BFloat16Storage" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            c => anyhow::bail!("codec: {name} is a {c}"),
        };
        Ok((t.shape.clone(), v))
    };
    let mut out = Vec::new();
    for name in all.keys().filter(|n| kept(n)) {
        let (shape, mut v) = read(name)?;
        let norm = [
            (".conv.parametrizations.weight.original1", ".conv.parametrizations.weight.original0", ".conv.weight"),
            (".weight_v", ".weight_g", ".weight"),
        ]
        .into_iter()
        .find_map(|(dir_sfx, gain_sfx, to)| name.strip_suffix(dir_sfx).map(|p| (format!("{p}{gain_sfx}"), format!("{p}{to}"))));
        let to = match norm {
            Some((gain, to)) => {
                let (gs, g) = read(&gain)?;
                fold_weight_norm(&mut v, &g).with_context(|| format!("codec: {name} {shape:?} with {gs:?}"))?;
                to
            }
            None => name.clone(),
        };
        out.push((format!("d3.codec.{to}"), shape, v));
    }
    let out = out.into_iter().map(|(n, shape, v)| (n, "F32", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect())).collect();
    SafeTensors::from_parts(CODEC_SHARD, out).map(Some)
}

fn fold_weight_norm(v: &mut [f32], g: &[f32]) -> anyhow::Result<()> {
    ensure!(!g.is_empty() && v.len().is_multiple_of(g.len()), "weight norm: {} values, {} gains", v.len(), g.len());
    let n = v.len() / g.len();
    for (row, &g) in v.chunks_exact_mut(n).zip(g) {
        let norm = row.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
        ensure!(norm > 0.0, "weight norm: a zero direction");
        for x in row.iter_mut() {
            *x = (*x as f64 * g as f64 / norm) as f32;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtypes_of_the_tower() {
        assert!(keeps_f16("d3.tower.5.head.weight") && keeps_f16("d3.tower.0.embed.weight") && keeps_f16("d3.semantic_head.weight"));
        assert!(keeps_f16("d3.codec.quantizer.post_module.layers.0.attention.wo.weight"));
        assert!(!keeps_f16("d3.tower.5.layers.0.self_attn.q_proj.weight") && !keeps_f16("model.embed_tokens.weight"));
        assert!(keeps_f32("d3.codec.quantizer.quantizer.quantizers.0.codebook.weight"));
        assert!(!keeps_f32("d3.codec.decoder.model.0.conv.weight"));
    }

    /// The rotation of the pairs (2j, 2j + 1), moved by `half_split`, is the
    /// rotation of (j, j + r/2) of the moved channels.
    #[test]
    fn the_moved_channels_rotate_alike() {
        let (hd, r) = (12, 8);
        let perm = half_split(hd, r);
        let x: Vec<f32> = (0..hd).map(|v| (v as f32 * 0.7).sin()).collect();
        let ang = |j: usize| (0.3 * (j + 1) as f32).sin_cos();
        let mut pairs = x.clone();
        for j in 0..r / 2 {
            let (s, c) = ang(j);
            (pairs[2 * j], pairs[2 * j + 1]) = (x[2 * j] * c - x[2 * j + 1] * s, x[2 * j + 1] * c + x[2 * j] * s);
        }
        let mut halves: Vec<f32> = perm.iter().map(|&p| x[p]).collect();
        for j in 0..r / 2 {
            let (s, c) = ang(j);
            let (a, b) = (halves[j], halves[j + r / 2]);
            (halves[j], halves[j + r / 2]) = (a * c - b * s, b * c + a * s);
        }
        assert_eq!(halves, perm.iter().map(|&p| pairs[p]).collect::<Vec<_>>());
    }

    /// A tower of 1 shared and 1 residual layer: every tensor lands where the
    /// engine's layer reads it.
    #[test]
    fn a_small_tower_is_laid_out_for_the_engine() {
        let (d, ffn, hd, codes) = (8usize, 6usize, 4usize, 1025usize);
        let config = json!({"audio_decoder_config": {"dim": d, "intermediate_size": ffn, "n_head": 2, "n_local_heads": 1, "head_dim": hd,
            "num_codebooks": 2, "vocab_size": codes, "shared_enrichment_layers": 1, "norm_eps": 1e-6, "rotary_percent": 1.0}});
        // a value's row tells where it came from: bf16 holds these exactly
        let t = |name: &str, shape: &[usize]| -> (String, &'static str, Vec<usize>, Vec<u8>) {
            let width = if shape.len() == 2 { shape[1] } else { 1 };
            let n: usize = shape.iter().product();
            let b = (0..n).flat_map(|i| (((((i / width) % 128) as f32 + 1.0).to_bits() >> 16) as u16).to_le_bytes()).collect();
            (name.to_string(), "BF16", shape.to_vec(), b)
        };
        let mut all = vec![t("audio_decoder.codebook_embeddings.weight", &[2 * codes, d]), t("model.language_model.norm.weight", &[d]), t("audio_decoder_mtp.heads.0.weight", &[codes, d])];
        for (l, table) in [("audio_decoder_mtp_shared.layers.0", "semantic_embedding"), ("audio_decoder_mtp.layers.0", "codebook_embedding")] {
            for (n, s) in [
                ("transformer_layer.attention.wqkv", vec![24, d]),
                ("transformer_layer.attention.wo", vec![d, 8]),
                ("transformer_layer.attention.q_norm", vec![hd]),
                ("transformer_layer.attention.k_norm", vec![hd]),
                ("transformer_layer.attention_norm", vec![d]),
                ("transformer_layer.ffn_norm", vec![d]),
                ("transformer_layer.feed_forward.w1", vec![ffn, d]),
                ("transformer_layer.feed_forward.w2", vec![d, ffn]),
                ("transformer_layer.feed_forward.w3", vec![ffn, d]),
                ("final_layernorm", vec![d]),
                ("enorm", vec![d]),
                ("hnorm", vec![d]),
                ("eh_proj", vec![d, 2 * d]),
                (table, vec![codes, d]),
            ] {
                all.push(t(&format!("{l}.{n}.weight"), &s));
            }
        }
        let mut files = vec![SafeTensors::from_parts("m", all).unwrap()];
        let st = tower_shard(&mut files, &config).unwrap();
        assert_eq!(files[0].tensors.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), ["model.language_model.norm.weight"]);
        assert_eq!(st.tensors.len(), tower_count(&config).unwrap());
        let get = |n: &str| {
            let m = st.tensors.iter().find(|t| t.name == n).unwrap_or_else(|| panic!("no {n}"));
            let b = st.bytes(m);
            let v: Vec<f32> = if m.dtype == "F32" {
                b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
            } else {
                b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
            };
            (m.shape.clone(), v)
        };
        let first = |n: &str| get(n).1.chunks_exact(d).map(|r| r[0]).collect::<Vec<_>>();
        // 2 heads: q rows 0..8, gate rows 8..16, k 16..20, v 20..24 (values are row + 1)
        assert_eq!(first("d3.tower.0.layers.0.self_attn.q_proj.weight"), [1., 3., 2., 4., 9., 10., 11., 12., 5., 7., 6., 8., 13., 14., 15., 16.]);
        assert_eq!(first("d3.tower.1.layers.0.self_attn.k_proj.weight"), [17., 19., 18., 20.]);
        assert_eq!(first("d3.tower.1.layers.0.self_attn.v_proj.weight"), [21., 22., 23., 24.]);
        assert_eq!(get("d3.tower.0.layers.0.self_attn.q_norm.weight").1, [1., 3., 2., 4.]);
        assert_eq!(get("d3.tower.0.embed.weight").0, [codes, d]);
        assert_eq!(get("d3.tower.1.embed.weight").0, [codes, d]);
        assert_eq!(get("d3.tower.1.head.weight").0, [RESIDUAL_CODES, d]);
        assert_eq!(get("d3.codebook_embeddings.weight").0, [RESIDUAL_CODES, d]);
        // a constant row over its rms is 1; enorm's 1 + w is 2..=9; the first
        // column block of eh_proj's row r is all r + 1
        let want: f32 = (2..=9).sum::<i32>() as f32;
        let folded = get("d3.tower.1.embed.weight").1;
        for (r, v) in folded[..d].iter().enumerate() {
            assert!((v / (want * (r + 1) as f32) - 1.0).abs() < 1e-5, "{v}");
        }
        let _ = ffn;
    }

    #[test]
    fn weight_norm_folds_to_the_gain() {
        let mut v = vec![3.0, 4.0, 0.0, 2.0];
        fold_weight_norm(&mut v, &[10.0, 1.0]).unwrap();
        assert_eq!(v, [6.0, 8.0, 0.0, 1.0]);
        assert!(fold_weight_norm(&mut [0.0, 0.0], &[1.0]).is_err());
    }

    #[test]
    fn head_keeps_the_rows_speech_can_reach() {
        let rows: Vec<f32> = (0..20).map(|v| v as f32).collect();
        let mut st = SafeTensors::from_parts("x", vec![("lm_head.weight".into(), "F32", vec![10, 2], rows.iter().flat_map(|v| v.to_le_bytes()).collect())]).unwrap();
        split_head(&mut st, &json!({"semantic_start_token_id": 4, "semantic_end_token_id": 7, "eos_token_id": 1})).unwrap();
        let get = |n: &str| {
            let m = st.tensors.iter().find(|t| t.name == n).unwrap();
            (m.shape.clone(), st.bytes(m).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>())
        };
        assert_eq!(get("d3.semantic_head.weight"), (vec![4, 2], (8..16).map(|v| v as f32).collect()));
        assert_eq!(get("d3.eos_head.weight"), (vec![1, 2], vec![2.0, 3.0]));
        assert!(!st.tensors.iter().any(|t| t.name == "lm_head.weight"));
    }
}
