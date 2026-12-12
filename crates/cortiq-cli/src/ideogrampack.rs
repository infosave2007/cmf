//! Pack a diffusers Ideogram 4.6 dev directory (`Ideogram46Pipeline`) into
//! ONE .cmf that `cortiq imagine file.cmf --prompt …` runs with no other
//! flags (text to image, and editing with `--image`).
//!
//! Layout of the container:
//! - `dit.*` every transformer tensor under its diffusers name. The seven
//!   block projections carry `--quant` (default q8 = q8_2f); `--dit-keep`
//!   names the ones kept at q8_2f over a lower base (`layers.N`, a kind
//!   `to_q`/`to_k`/`to_v`/`to_out`/`w1`/`w2`/`w3`, or `layers.N.<kind>`).
//!   `llm_cond_proj` (53248 → 4608, once per prompt) is q8_2f unless the
//!   base is 16-bit or `--dit-keep llm_cond_proj` keeps it at the source. adaLN, the time MLP, `adaln_proj` and the final
//!   modulation stay at the source bf16 (once per step, rows widened on
//!   the host); the small input/output projections bf16; norms, biases and
//!   the indicator embeddings f32. `to_q`/`to_k` rows and `norm_q`/`norm_k`
//!   are reordered inside every head so dims (j, j+128) become (2j, 2j+1):
//!   rotate-half RoPE becomes the adjacent-pair form the engine's kernels
//!   use, and q·k is unchanged (`cortiq_qk_layout: "pairs"`).
//!   `rope_inv_freq` records the reference's f32 rotary table.
//! - `te.*` Qwen3-VL-8B's language model (36 layers, no final norm: the
//!   pipeline taps 13 residual streams before it), projections at
//!   `--te-quant` (default q8 = q8_2f), `embed_tokens` q8_row, norms f32,
//!   `--te-keep` projections at the source bf16. The vision tower is never
//!   run by this pipeline and is not packed.
//! - `vae.*` the Flux2 autoencoder at the source dtypes: decoder,
//!   `post_quant_conv`, and the encoder with `quant_conv` folded into its
//!   `conv_out`, cut to the 32 mean channels (the pipeline uses the mean
//!   only); the BatchNorm statistics are kept for the shared loader.
//! - `ideogram.config_json` the recipe: latent statistics, taps, sampler,
//!   size limits, default size.
//! - VOCAB = `tokenizer/tokenizer.json`.

use crate::zimagepack::{self as zp, Codec};
use crate::{convert, gguf};
use anyhow::{ensure, Context};
use cortiq_core::format::{CmfHeader, CmfStreamWriter};
use cortiq_core::types::{ModelArch, TensorDtype};
use cortiq_engine::ideogram as ig;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub(crate) const DEFAULT_DIT_CODEC: &str = "q8";
pub(crate) const DEFAULT_TE_CODEC: &str = "q8";
/// Text-encoder projections kept at the source dtype when `--te-keep` is not
/// given: Qwen3-VL-8B's layer 6 MLP writes the massive channels (|h| ~ 13000),
/// and at q8 its down_proj costs the other channels 6-30 % of their size.
pub(crate) const DEFAULT_TE_KEEP: &[&str] = &["layers.6.mlp.down_proj"];

pub(crate) struct PackOpts {
    pub dit: Codec,
    pub te: Codec,
    pub dit_keep: Vec<String>,
    pub te_keep: Vec<String>,
    pub source_sha: bool,
}

/// Is `root` a diffusers Ideogram 4.6 pipeline directory?
pub(crate) fn is_ideogram_root(root: &Path) -> bool {
    std::fs::read(root.join("model_index.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .is_some_and(|v| v["_class_name"] == "Ideogram46Pipeline")
}

const BLOCK_PROJ: [&str; 7] = [
    "attention.to_q.weight",
    "attention.to_k.weight",
    "attention.to_v.weight",
    "attention.to_out.0.weight",
    "feed_forward.w1.weight",
    "feed_forward.w2.weight",
    "feed_forward.w3.weight",
];

/// `--dit-keep` entry against `layers.N.<proj>.weight`.
fn dit_keep_match(name: &str, key: &str) -> bool {
    let Some(rest) = name.strip_prefix("layers.") else {
        return false;
    };
    let (l, proj) = rest.split_once('.').unwrap_or((rest, ""));
    let proj = proj.trim_end_matches(".weight");
    let short = match proj.rsplit('.').next().unwrap_or(proj) {
        "0" => "to_out",
        s => s,
    };
    if let Some(k) = key.strip_prefix("layers.") {
        match k.split_once('.') {
            None => k == l,
            Some((kl, kp)) => kl == l && (kp == proj || kp == short),
        }
    } else {
        key == short || key == proj
    }
}

fn te_keep_match(name: &str, key: &str) -> bool {
    if key.starts_with("layers.") {
        name.starts_with(&format!("{key}.")) || name == key
    } else {
        name.contains(&format!(".{key}."))
    }
}

/// Rows (outer index) of a [heads·hd, …] tensor reordered inside every
/// head: new 2j ← old j, new 2j+1 ← old j + hd/2. `row_bytes` = bytes per
/// outer index.
pub(crate) fn pair_rows(raw: &[u8], heads: usize, hd: usize, row_bytes: usize) -> Vec<u8> {
    let half = hd / 2;
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for j in 0..half {
            for (dst, src) in [(2 * j, j), (2 * j + 1, j + half)] {
                let (d, s) = ((h * hd + dst) * row_bytes, (h * hd + src) * row_bytes);
                out[d..d + row_bytes].copy_from_slice(&raw[s..s + row_bytes]);
            }
        }
    }
    out
}

/// `quant_conv ∘ conv_out` of the encoder, mean channels only, in f64:
/// W'[o] = Σ_m Q[o, m]·W[m], b'[o] = Σ_m Q[o, m]·b[m] + qb[o], o < keep.
pub(crate) fn fold_quant_conv(
    w: &[f32],
    b: &[f32],
    q: &[f32],
    qb: &[f32],
    mid: usize,
    keep: usize,
) -> (Vec<f32>, Vec<f32>) {
    let per = w.len() / mid;
    let mut wo = vec![0f32; keep * per];
    let mut bo = vec![0f32; keep];
    for o in 0..keep {
        for i in 0..per {
            let s: f64 = (0..mid).map(|m| q[o * mid + m] as f64 * w[m * per + i] as f64).sum();
            wo[o * per + i] = s as f32;
        }
        let s: f64 = (0..mid).map(|m| q[o * mid + m] as f64 * b[m] as f64).sum();
        bo[o] = (s + qb[o] as f64) as f32;
    }
    (wo, bo)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(crate) fn pack(root: &Path, out: &str, o: &PackOpts) -> anyhow::Result<()> {
    ensure!(is_ideogram_root(root), "{}: not a diffusers Ideogram46Pipeline directory", root.display());
    let t_all = std::time::Instant::now();
    let read = |rel: &str| -> anyhow::Result<Vec<u8>> {
        std::fs::read(root.join(rel)).with_context(|| format!("{}/{rel}", root.display()))
    };
    let mut dit_cfg: serde_json::Value = serde_json::from_slice(&read("transformer/config.json")?)?;
    ensure!(
        dit_cfg["_class_name"] == "Ideogram46Transformer2DModel",
        "transformer is not Ideogram46Transformer2DModel"
    );
    let heads = dit_cfg["num_attention_heads"].as_u64().context("num_attention_heads")? as usize;
    let hd = dit_cfg["attention_head_dim"].as_u64().context("attention_head_dim")? as usize;
    let theta = dit_cfg["rope_theta"].as_f64().context("rope_theta")?;
    dit_cfg["cortiq_qk_layout"] = serde_json::json!("pairs");
    if hd == 256 && theta == 5e6 {
        let t: Vec<f64> = ig::TORCH_INV_FREQ_5E6_256.iter().map(|&b| f32::from_bits(b) as f64).collect();
        dit_cfg["rope_inv_freq"] = serde_json::json!(t);
    }
    let te_full: serde_json::Value = serde_json::from_slice(&read("text_encoder/config.json")?)?;
    let mut te_cfg = te_full["text_config"].clone();
    ensure!(te_cfg.is_object(), "text_encoder/config.json has no text_config");
    let te_layers = te_cfg["num_hidden_layers"].as_u64().context("num_hidden_layers")? as usize;
    ensure!(te_layers > *ig::QWEN3_VL_TAPS.last().unwrap(), "the text encoder has {te_layers} layers");
    if te_cfg["rope_theta"].is_null() {
        te_cfg["rope_theta"] = te_cfg["rope_parameters"]["rope_theta"].clone();
    }
    te_cfg["final_norm"] = serde_json::json!(false);
    te_cfg["cortiq_tap"] = serde_json::json!("residual streams after layers 0,3,…,33,35, before the final norm");
    let mut vae_cfg: serde_json::Value = serde_json::from_slice(&read("vae/config.json")?)?;
    ensure!(vae_cfg["_class_name"] == "AutoencoderKLFlux2", "vae is not AutoencoderKLFlux2");
    let zc = vae_cfg["latent_channels"].as_u64().context("latent_channels")? as usize;
    vae_cfg["cortiq_encoder"] = serde_json::json!("quant_conv folded into conv_out, mean channels only");
    let recipe = serde_json::json!({
        "latent_shift": ig::LATENT_SHIFT.to_vec(),
        "latent_scale": ig::LATENT_SCALE.to_vec(),
        "taps": ig::QWEN3_VL_TAPS.to_vec(),
        "steps": 12, "mu": 1.25, "std": 2.25, "alpha": 0.25,
        "logsnr_min": -15.0, "logsnr_max": 18.0,
        "patch_size": 2, "reference_patch_size": 4, "ae_scale_factor": 8, "ae_channels": zc,
        "max_text_tokens": 2048, "max_reference_tokens": 20480, "max_reference_pixels": 4096 * 4096,
        "min_image_side": 256, "max_image_side": 8192, "max_image_pixels": 4096 * 4096,
        "max_aspect_ratio": 6.0, "height": 1024, "width": 1024,
    });
    // fail here, not at run time
    ig::IdRecipe::from_json(&recipe).map_err(anyhow::Error::msg)?;
    ig::IdConfig::from_json(&dit_cfg).map_err(anyhow::Error::msg)?;
    let vocab = read("tokenizer/tokenizer.json")?;

    let dit_files = zp::shard_files(
        &root.join("transformer"),
        "diffusion_pytorch_model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors",
    )?;
    let te_files = zp::shard_files(&root.join("text_encoder"), "model.safetensors.index.json", "model.safetensors")?;
    let vae_files = zp::shard_files(
        &root.join("vae"),
        "diffusion_pytorch_model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors",
    )?;
    let mut source_sha = serde_json::Map::new();
    if o.source_sha {
        let files: Vec<PathBuf> = dit_files.iter().chain(&te_files).chain(&vae_files).cloned().collect();
        let hashes: Vec<anyhow::Result<String>> = std::thread::scope(|s| {
            let hs: Vec<_> = files.iter().map(|f| s.spawn(|| zp::sha256_file(f))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (f, h) in files.iter().zip(hashes) {
            let rel = f.strip_prefix(root).unwrap_or(f).display().to_string();
            source_sha.insert(rel, serde_json::json!(h?));
        }
    }

    #[derive(Clone, Copy)]
    enum Xform {
        None,
        PairRows,
    }
    struct Item {
        out: String,
        file: usize,
        t: usize,
        codec: Codec,
        xform: Xform,
    }
    let q8 = Codec::Q(convert::Quant::Q8_2f);
    let sixteen = |c: Codec| matches!(c, Codec::Raw | Codec::Bf16 | Codec::F16 | Codec::F32);
    let mut files: Vec<(PathBuf, Vec<zp::StTensor>, usize)> = Vec::new();
    let mut items: Vec<Item> = Vec::new();
    let mut n_kept = 0usize;
    for f in &dit_files {
        let (ts, size) = zp::st_header(f)?;
        let fi = files.len();
        for (ti, t) in ts.iter().enumerate() {
            let n = t.name.as_str();
            let is_proj = n.starts_with("layers.") && BLOCK_PROJ.iter().any(|p| n.ends_with(p));
            let qk = n.ends_with("attention.to_q.weight")
                || n.ends_with("attention.to_k.weight")
                || n.ends_with("attention.norm_q.weight")
                || n.ends_with("attention.norm_k.weight");
            let codec = if is_proj {
                if o.dit_keep.iter().any(|k| dit_keep_match(n, k)) {
                    n_kept += 1;
                    q8
                } else {
                    o.dit
                }
            } else if n == "llm_cond_proj.weight" {
                // `--dit-keep llm_cond_proj` keeps it at the source dtype: it runs once per prompt, on text features
                // whose few huge channels make its quantization error large
                if sixteen(o.dit) {
                    o.dit
                } else if o.dit_keep.iter().any(|k| k == "llm_cond_proj") {
                    Codec::Raw
                } else {
                    q8
                }
            } else if t.shape.len() == 2 && !n.ends_with("indicator.weight") {
                Codec::Raw
            } else {
                Codec::F32
            };
            items.push(Item {
                out: format!("dit.{n}"),
                file: fi,
                t: ti,
                codec,
                xform: if qk { Xform::PairRows } else { Xform::None },
            });
        }
        files.push((f.clone(), ts, size));
    }
    let n_dit = items.len();
    let n_pair = items.iter().filter(|i| matches!(i.xform, Xform::PairRows)).count();
    ensure!(n_pair > 0 && n_pair % 4 == 0, "found {n_pair} q/k tensors to reorder");
    for f in &te_files {
        let (ts, size) = zp::st_header(f)?;
        let fi = files.len();
        for (ti, t) in ts.iter().enumerate() {
            let Some(n) = t.name.strip_prefix("language_model.") else {
                continue; // the vision tower never runs here
            };
            if n == "norm.weight" {
                continue;
            }
            let codec = if n == "embed_tokens.weight" {
                match o.te {
                    Codec::Q(_) => Codec::Q(convert::Quant::Q8Row),
                    c => c,
                }
            } else if t.shape.len() == 2 && n.ends_with("_proj.weight") {
                if o.te_keep.iter().any(|k| te_keep_match(n, k)) {
                    Codec::Raw
                } else {
                    o.te
                }
            } else {
                Codec::F32
            };
            items.push(Item { out: format!("te.{n}"), file: fi, t: ti, codec, xform: Xform::None });
        }
        files.push((f.clone(), ts, size));
    }
    let n_te = items.len() - n_dit;
    // VAE: everything but the encoder's conv_out / quant_conv streams;
    // those four are folded below.
    let mut fold_src: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
    let mut conv_shape: Vec<usize> = Vec::new();
    for f in &vae_files {
        let (ts, size) = zp::st_header(f)?;
        let fi = files.len();
        let m = {
            let fh = std::fs::File::open(f)?;
            unsafe { memmap2::Mmap::map(&fh)? }
        };
        for (ti, t) in ts.iter().enumerate() {
            let n = t.name.as_str();
            match n {
                "encoder.conv_out.weight" | "encoder.conv_out.bias" | "quant_conv.weight" | "quant_conv.bias" => {
                    if n == "encoder.conv_out.weight" {
                        conv_shape = t.shape.clone();
                    }
                    let key = match n {
                        "encoder.conv_out.weight" => "w",
                        "encoder.conv_out.bias" => "b",
                        "quant_conv.weight" => "q",
                        _ => "qb",
                    };
                    fold_src.insert(key, convert::to_f32(&t.dtype, &m[t.range.clone()])?);
                    continue;
                }
                "bn.num_batches_tracked" => continue,
                _ => {}
            }
            let codec = if t.shape.len() >= 2 { Codec::Raw } else { Codec::F32 };
            items.push(Item { out: format!("vae.{n}"), file: fi, t: ti, codec, xform: Xform::None });
        }
        files.push((f.clone(), ts, size));
    }
    ensure!(fold_src.len() == 4, "vae: encoder.conv_out / quant_conv not found");
    let mid = fold_src["qb"].len();
    ensure!(mid == 2 * zc && fold_src["b"].len() == mid, "vae: quant_conv is not {0}→{0}", 2 * zc);
    let (fw, fb) = fold_quant_conv(&fold_src["w"], &fold_src["b"], &fold_src["q"], &fold_src["qb"], mid, zc);
    ensure!(
        conv_shape.len() == 4 && conv_shape[0] == mid && conv_shape[2] == conv_shape[3],
        "vae: encoder.conv_out has shape {conv_shape:?}"
    );
    let (ic, k) = (conv_shape[1], conv_shape[2]);
    let n_vae = items.len() - n_dit - n_te + 2;
    ensure!(n_dit > 0 && n_te > 0, "no transformer or text-encoder tensors found");

    let extras: Vec<(&str, Vec<u8>)> = vec![
        ("dit.config_json", serde_json::to_vec_pretty(&dit_cfg)?),
        ("te.config_json", serde_json::to_vec_pretty(&te_cfg)?),
        ("vae.config_json", serde_json::to_vec_pretty(&vae_cfg)?),
        ("ideogram.config_json", serde_json::to_vec_pretty(&recipe)?),
    ];
    let count = items.len() + extras.len() + 2;
    eprintln!(
        "ideogram-4.6 pack: {n_dit} dit ({}, {n_kept} kept q8_2f, {n_pair} q/k reordered), {n_te} te ({}), {n_vae} vae",
        zp::codec_name(o.dit),
        zp::codec_name(o.te),
    );

    let out_path = PathBuf::from(out);
    let temp = gguf::qwen_image_temp_path(&out_path)?;
    let threads: usize = std::env::var("CMF_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1);
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let result = (|| -> anyhow::Result<()> {
        let mut w = CmfStreamWriter::new(&temp, CmfStreamWriter::head_reserve_for(count, 64))?;
        for (n, b) in &extras {
            w.push(n, TensorDtype::U8, &[b.len()], b)?;
        }
        w.push("vae.encoder.conv_out.weight", TensorDtype::F32, &[zc, ic, k, k], &f32_bytes(&fw))?;
        w.push("vae.encoder.conv_out.bias", TensorDtype::F32, &[zc], &f32_bytes(&fb))?;
        let mut done = 0usize;
        let mut maps: Vec<Option<memmap2::Mmap>> = (0..files.len()).map(|_| None).collect();
        for chunk in items.chunks(threads.max(2)) {
            let need: std::collections::BTreeSet<usize> = chunk.iter().map(|it| it.file).collect();
            for (i, m) in maps.iter_mut().enumerate() {
                if !need.contains(&i) {
                    *m = None;
                }
            }
            for it in chunk {
                if maps[it.file].is_none() {
                    let (p, _, size) = &files[it.file];
                    let fh = std::fs::File::open(p)?;
                    let m = unsafe { memmap2::Mmap::map(&fh)? };
                    ensure!(m.len() == *size, "{}: size changed", p.display());
                    maps[it.file] = Some(m);
                }
            }
            let encoded: Vec<anyhow::Result<(TensorDtype, Vec<u8>)>> = std::thread::scope(|s| {
                let hs: Vec<_> = chunk
                    .iter()
                    .map(|it| {
                        let t = &files[it.file].1[it.t];
                        let raw = &maps[it.file].as_ref().unwrap()[t.range.clone()];
                        s.spawn(move || match it.xform {
                            Xform::None => zp::encode(t, raw, it.codec),
                            Xform::PairRows => {
                                // to_q / to_k rows are [heads·hd]; norm_q / norm_k are one [hd] vector every head shares
                                let rows = t.shape[0];
                                ensure!(
                                    rows == heads * hd || (t.shape.len() == 1 && rows == hd),
                                    "{}: {} rows, not heads·head_dim or head_dim",
                                    t.name,
                                    rows
                                );
                                let row_bytes = raw.len() / rows;
                                zp::encode(t, &pair_rows(raw, rows / hd, hd, row_bytes), it.codec)
                            }
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (it, enc) in chunk.iter().zip(encoded) {
                let (dt, bytes) = enc.with_context(|| it.out.clone())?;
                let t = &files[it.file].1[it.t];
                *dtype_bytes.entry(format!("{dt:?}")).or_default() += bytes.len() as u64;
                w.push(&it.out, dt, &t.shape, &bytes)?;
                done += 1;
            }
            if done % 64 < chunk.len() || done == items.len() {
                eprintln!("  {done}/{} tensors ({:.0}s)", items.len(), t_all.elapsed().as_secs_f64());
            }
        }
        drop(maps);
        let arch: ModelArch = serde_json::from_value(serde_json::json!({
            "arch_name": ig::ARCH_NAME,
            "hidden_size": te_cfg["hidden_size"],
            "intermediate_size": te_cfg["intermediate_size"],
            "num_layers": te_layers,
            "num_attention_heads": te_cfg["num_attention_heads"],
            "num_kv_heads": te_cfg["num_key_value_heads"],
            "head_dim": te_cfg["head_dim"],
            "vocab_size": te_cfg["vocab_size"],
            "layer_types": vec!["FullAttention"; te_layers],
            "rms_norm_eps": te_cfg["rms_norm_eps"],
            "max_position_embeddings": te_cfg["max_position_embeddings"],
            "linear_conv_kernel_dim": 0, "linear_num_key_heads": 0, "linear_num_value_heads": 0,
        }))?;
        let quant_type = match o.dit {
            Codec::Q(q) => gguf::quant_type_for(q),
            _ => cortiq_core::types::QuantType::F16,
        };
        let header = CmfHeader {
            format: "cmf".into(),
            version: cortiq_core::CMF_VERSION,
            arch,
            quant_type,
            provenance: Some(serde_json::json!({
                "tool": "cortiq imagine-pack",
                "pipeline": "ideogram-4.6-dev",
                "license": "Ideogram Non-Commercial Model Agreement (the source weights' terms apply to this file)",
                "modified": "re-encoded and reordered by cortiq (quantized projections, q/k rows in pair order, \
                             the encoder's quant_conv folded into conv_out); not an official Ideogram release",
                "components": {"te": "qwen3-vl-8b language model (36 layers, 13 pre-norm taps)",
                               "dit": "Ideogram46Transformer2DModel", "vae": "AutoencoderKLFlux2"},
                // the directory name only: a local path does not belong in a
                // published file, and the same source must give the same bytes
                "packed_from": root.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
                "dit_codec": zp::codec_name(o.dit),
                "dit_keep_q8_2f": o.dit_keep,
                "te_codec": zp::codec_name(o.te),
                "te_keep_bf16": o.te_keep,
                "source_sha256": source_sha,
                "tensor_name_policy": "diffusers names under dit./vae., HF language-model names under te.",
            })),
            tokenizer_config: None,
            section_hashes: None,
            skills: vec![],
            shard: None,
            calibration: None,
            routing: None,
            genome: None,
            lineage: Vec::new(),
            router: None,
            segments: Vec::new(),
        };
        w.finish(&header, None, Some(&vocab))?;
        Ok(())
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_file(&temp);
        return Err(e);
    }
    std::fs::rename(&temp, &out_path)?;
    gguf::qwen_image_sync_parent(&out_path)?;
    let sha = zp::sha256_file(&out_path)?;
    let fname = out_path.file_name().and_then(|s| s.to_str()).unwrap_or(out).to_string();
    std::fs::write(format!("{out}.sha256"), format!("{sha}  {fname}\n"))?;
    let size = std::fs::metadata(&out_path)?.len();
    println!(
        "{out}: {count} tensors, {:.3} GB ({:.3} GiB), sha256 {sha}, {:.0}s",
        size as f64 / 1e9,
        size as f64 / (1u64 << 30) as f64,
        t_all.elapsed().as_secs_f64()
    );
    for (k, v) in dtype_bytes {
        println!("  {k}: {:.3} GB", v as f64 / 1e9);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dit_keep_matches_layers_kinds_and_single_tensors() {
        let n = "layers.3.attention.to_out.0.weight";
        assert!(dit_keep_match(n, "layers.3"));
        assert!(!dit_keep_match(n, "layers.31"));
        assert!(dit_keep_match(n, "to_out"));
        assert!(dit_keep_match(n, "layers.3.to_out"));
        assert!(dit_keep_match("layers.0.feed_forward.w2.weight", "w2"));
        assert!(!dit_keep_match("layers.0.feed_forward.w2.weight", "w1"));
    }

    #[test]
    fn pair_rows_moves_half_dims_next_to_each_other() {
        // 2 heads × hd 4, one byte per row
        let raw: Vec<u8> = (0..8).collect();
        assert_eq!(pair_rows(&raw, 2, 4, 1), vec![0, 2, 1, 3, 4, 6, 5, 7]);
    }

    #[test]
    fn folded_conv_equals_conv_then_1x1() {
        // mid 2 channels, 1 input channel, k 1: conv = per-channel scale
        let (w, b) = (vec![2.0f32, 3.0], vec![0.5f32, -1.0]);
        let (q, qb) = (vec![1.0f32, 10.0, 4.0, 5.0], vec![0.25f32, 0.0]);
        let (fw, fb) = fold_quant_conv(&w, &b, &q, &qb, 2, 1);
        // x → (2x + 0.5, 3x − 1) → 1·(2x+0.5) + 10·(3x−1) + 0.25 = 32x − 9.25
        assert_eq!(fw, vec![32.0]);
        assert_eq!(fb, vec![-9.25]);
    }
}
