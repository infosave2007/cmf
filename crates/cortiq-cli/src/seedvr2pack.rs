//! Pack the SeedVR2 checkpoints into ONE .cmf — the fp16 single-file
//! safetensors of the Comfy-Org/SeedVR2 repository (`seedvr2_7b_fp16.safetensors`
//! + `ema_vae_fp16.safetensors`, the files the ComfyUI SeedVR2 node loads).
//!
//! The default codec is `raw`: every tensor keeps its source dtype bytes
//! (F16 stays F16, the two BF16 conditioning tensors stay BF16), so the
//! container is bit-exact with the source and NO quantization is applied.
//! `--quant` / `--vae-quant` pick a codec for the 2-D weights when another
//! form is wanted. Only the 2-D weights take it: the canned conditioning
//! embeddings (BF16 — an F16 pass would make them lossy) and every non-2-D
//! tensor (the conv3d stacks, the norms, the biases) stay at their source
//! dtype, and the count is printed.
//!
//! Layout of the container:
//! - `dit.*`  the NaDiT transformer under its source names: the 36 (7B) or
//!   32 (3B) `mmdit_sr` blocks, `emb_in`/`txt_in`/`vid_in`/`vid_out`, and
//!   the canned `positive_conditioning`/`negative_conditioning` embeddings
//!   (the restoration prompt is baked into the checkpoint — no text encoder
//!   runs at inference).
//! - `vae.*`  the causal 3-D VAE (video_vae_v3, s8 c16 t4) encoder AND
//!   decoder under its source names — the encoder is packed because the
//!   super-resolution pass encodes the input picture.
//! - `dit.config_json`   the NaDiT geometry, derived from the tensor shapes
//!   and checked against them (heads, head_dim, layers, patch, …).
//! - `vae.config_json`   the VAE recipe (scaling factor 0.9152, the tiling
//!   defaults of the ComfyUI node).
//! - `seedvr2.config_json` the production defaults of the one-step sampler
//!   (1 step, cfg 1.0, euler, v_lerp, the lerp schedule T=1000, the
//!   resolution-shifted timesteps, seed 42, lab colour correction).
//!
//! Streaming: both sources are mmapped and converted one tensor at a time
//! (a bounded window encodes in parallel and is written in source order),
//! so the 16.5 GB 7B DiT never sits in RAM. Writes `<out>.sha256`.

use crate::zimagepack::{codec_name, encode, sha256_file, st_header, Codec, StTensor};
use crate::gguf;
use anyhow::{ensure, Context};
use cortiq_core::format::{CmfHeader, CmfStreamWriter};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The default codec: the source dtype bytes, untouched (no quantization).
pub(crate) const DEFAULT_CODEC: &str = "raw";

pub(crate) struct PackOpts {
    pub dit: Codec,
    pub vae: Codec,
    pub source_sha: bool,
}

/// The SeedVR2 recipe constants: the ByteDance configs (`configs_7b/main.yaml`,
/// `configs_3b/main.yaml`) and the defaults the ComfyUI SeedVR2 node forces
/// for the one-step distilled model (`generation_phases.py`: cfg 1.0, 1 step).
/// The geometry that the tensors themselves carry is derived, not assumed.
const VAE_SCALING_FACTOR: f64 = 0.9152;
const PATCH: (usize, usize, usize) = (1, 2, 2);

/// The geometry derived from the tensor shapes of one DiT checkpoint.
struct DitGeom {
    vid_dim: usize,
    txt_in_dim: usize,
    heads: usize,
    head_dim: usize,
    layers: usize,
    emb_dim: usize,
    patch_in: usize,
    patch_out: usize,
    /// SwiGLU (3B) vs the plain GELU-tanh MLP (7B).
    swiglu: bool,
    /// The FFN width, read off `mlp.*.proj_in.weight` (7B 12288, 3B 6912).
    mlp_hidden: usize,
    /// The 3B carries an output-side modulation (`vid_out_ada`) and norm.
    vid_out_ada: bool,
    cond_pos: (usize, usize),
    cond_neg: (usize, usize),
}

fn geom_of(dit: &BTreeMap<String, &StTensor>) -> anyhow::Result<DitGeom> {
    let shape = |n: &str| -> anyhow::Result<&[usize]> {
        dit.get(n).map(|t| t.shape.as_slice()).with_context(|| format!("missing {n}"))
    };
    let vid_dim = shape("vid_in.proj.weight")?[0];
    let patch_in = shape("vid_in.proj.weight")?[1];
    let patch_out = shape("vid_out.proj.weight")?[0];
    let txt_in_dim = shape("txt_in.weight")?[1];
    // The 3B checkpoint splits its stack at `mm_layers`: the early blocks
    // carry separate `.vid`/`.txt` weights, the late ones one shared `.all`
    // copy. The split is read off the tensors themselves.
    let mut layers = 0usize;
    while dit.contains_key(&format!("blocks.{layers}.attn.proj_qkv.all.weight"))
        || dit.contains_key(&format!("blocks.{layers}.attn.proj_qkv.vid.weight"))
    {
        layers += 1;
    }
    ensure!(layers > 0, "no blocks.* tensors: not a SeedVR2 DiT");
    // A hole in the stack would silently cut the model short.
    let past = format!("blocks.{layers}.");
    ensure!(
        !dit.keys().any(|k| k.starts_with(&past)),
        "blocks are not contiguous: blocks.{layers}.* follows {layers} blocks"
    );
    let swiglu = dit.contains_key("blocks.0.mlp.vid.proj_in_gate.weight");
    let mlp_hidden = shape("blocks.0.mlp.vid.proj_in.weight")?[0];
    if !swiglu {
        ensure!(
            mlp_hidden == 4 * vid_dim,
            "blocks.0.mlp.vid.proj_in.weight is {mlp_hidden} wide, 4 * vid_dim = {}",
            4 * vid_dim
        );
    }
    let shared: Vec<bool> = (0..layers)
        .map(|n| dit.contains_key(&format!("blocks.{n}.attn.proj_qkv.all.weight")))
        .collect();
    let first_branch = if shared[0] { "all" } else { "vid" };
    let inner = shape(&format!("blocks.0.attn.proj_qkv.{first_branch}.weight"))?[0] / 3;
    let head_dim = shape(&format!("blocks.0.attn.norm_q.{first_branch}.weight"))?[0];
    ensure!(head_dim > 0 && inner % head_dim == 0, "inner {inner} not divisible by head_dim {head_dim}");
    let heads = inner / head_dim;
    let emb_dim = shape("emb_in.proj_out.weight")?[0];
    ensure!(emb_dim == 6 * vid_dim, "emb_dim {emb_dim} != 6 * vid_dim {}", 6 * vid_dim);
    // The per-block tensors of every layer must all be there.
    let mlp_branches: &[&str] = if swiglu { &["proj_in.weight", "proj_in_gate.weight", "proj_out.weight"] } else { &["proj_in.weight", "proj_out.weight"] };
    let mlp_biases: &[&str] = if swiglu { &[] } else { &["proj_in.bias", "proj_out.bias"] };
    for n in 0..layers {
        let branches: &[&str] = if shared[n] { &["all"] } else { &["vid", "txt"] };
        for b in branches {
            for suf in [
                format!("ada.{b}.attn_gate"), format!("ada.{b}.attn_scale"), format!("ada.{b}.attn_shift"),
                format!("ada.{b}.mlp_gate"), format!("ada.{b}.mlp_scale"), format!("ada.{b}.mlp_shift"),
                format!("attn.norm_k.{b}.weight"), format!("attn.norm_q.{b}.weight"),
                format!("attn.proj_out.{b}.bias"), format!("attn.proj_out.{b}.weight"),
                format!("attn.proj_qkv.{b}.weight"),
            ] {
                ensure!(
                    dit.contains_key(&format!("blocks.{n}.{suf}")),
                    "block {n} is missing blocks.{n}.{suf}"
                );
            }
            for part in mlp_branches.iter().chain(mlp_biases) {
                let name = format!("blocks.{n}.mlp.{b}.{part}");
                ensure!(dit.contains_key(&name), "block {n} is missing {name}");
            }
        }
    }
    for n in [
        "emb_in.proj_in.weight", "emb_in.proj_in.bias",
        "emb_in.proj_hid.weight", "emb_in.proj_hid.bias",
        "emb_in.proj_out.weight", "emb_in.proj_out.bias",
        "txt_in.weight", "txt_in.bias",
        "vid_in.proj.weight", "vid_in.proj.bias",
        "vid_out.proj.weight", "vid_out.proj.bias",
        "positive_conditioning", "negative_conditioning",
    ] {
        ensure!(dit.contains_key(n), "missing {n}");
    }
    let cond_pos = (shape("positive_conditioning")?[0], shape("positive_conditioning")?[1]);
    let cond_neg = (shape("negative_conditioning")?[0], shape("negative_conditioning")?[1]);
    ensure!(cond_pos.1 == txt_in_dim && cond_neg.1 == txt_in_dim,
        "conditioning width != txt_in_dim {txt_in_dim}");
    Ok(DitGeom {
        vid_dim,
        txt_in_dim,
        heads,
        head_dim,
        layers,
        emb_dim,
        patch_in,
        patch_out,
        swiglu,
        mlp_hidden,
        vid_out_ada: dit.contains_key("vid_out_ada.out_shift"),
        cond_pos,
        cond_neg,
    })
}

/// The VAE facts derived from the tensor shapes.
struct VaeGeom {
    latent: usize,
}

fn vae_geom_of(vae: &BTreeMap<String, &StTensor>) -> anyhow::Result<VaeGeom> {
    let shape = |n: &str| -> anyhow::Result<&[usize]> {
        vae.get(n).map(|t| t.shape.as_slice()).with_context(|| format!("missing {n}"))
    };
    let enc_in = shape("encoder.conv_in.weight")?[1];
    ensure!(enc_in == 3, "encoder.conv_in expects 3 input channels, got {enc_in}");
    let enc_out = shape("encoder.conv_out.weight")?[0];
    ensure!(enc_out % 2 == 0, "encoder.conv_out {} is not 2 * latent channels", enc_out);
    let latent = enc_out / 2;
    ensure!(shape("decoder.conv_in.weight")?[1] == latent,
        "decoder.conv_in channels != latent {latent}");
    let dec_out = shape("decoder.conv_out.weight")?[0];
    ensure!(dec_out == 3, "decoder.conv_out expects 3 channels, got {dec_out}");
    for n in [
        "encoder.conv_norm_out.weight", "encoder.conv_norm_out.bias",
        "decoder.conv_norm_out.weight", "decoder.conv_norm_out.bias",
        "encoder.mid_block.attentions.0.to_q.weight",
        "encoder.mid_block.attentions.0.to_k.weight",
        "encoder.mid_block.attentions.0.to_v.weight",
        "encoder.mid_block.attentions.0.group_norm.weight",
        "decoder.mid_block.attentions.0.to_q.weight",
        "decoder.mid_block.attentions.0.to_k.weight",
        "decoder.mid_block.attentions.0.to_v.weight",
        "decoder.mid_block.attentions.0.group_norm.weight",
        "encoder.down_blocks.0.resnets.0.conv1.weight",
        "decoder.up_blocks.0.resnets.0.conv1.weight",
    ] {
        ensure!(vae.contains_key(n), "missing {n}");
    }
    Ok(VaeGeom { latent })
}

/// The window schedule of the ByteDance config: `num_layers // 2 *
/// ["720pwin_by_size_bysize", "720pswin_by_size_bysize"]` — the two methods
/// alternating per layer (plain windows on even layers, shifted on odd).
fn window_methods(layers: usize) -> Vec<String> {
    (0..layers)
        .map(|i| {
            if i % 2 == 0 {
                "720pwin_by_size_bysize".to_string()
            } else {
                "720pswin_by_size_bysize".to_string()
            }
        })
        .collect()
}

pub(crate) fn pack(dit_path: &Path, vae_path: &Path, out: &str, o: &PackOpts) -> anyhow::Result<()> {
    let t_all = std::time::Instant::now();
    let (dit_ts, dit_size) = st_header(dit_path)?;
    let (vae_ts, vae_size) = st_header(vae_path)?;
    let dit_map: BTreeMap<String, &StTensor> = dit_ts.iter().map(|t| (t.name.clone(), t)).collect();
    let vae_map: BTreeMap<String, &StTensor> = vae_ts.iter().map(|t| (t.name.clone(), t)).collect();
    let geom = geom_of(&dit_map)?;
    let vgeom = vae_geom_of(&vae_map)?;

    // The patch geometry: (1,2,2) over 33 input channels is 132, over 16
    // output channels is 64 — checked, not assumed.
    let patch_cells = PATCH.0 * PATCH.1 * PATCH.2;
    ensure!(geom.patch_in == 33 * patch_cells,
        "vid_in.proj expects {} input channels x patch {}, got {}",
        geom.patch_in / patch_cells, PATCH.0 * PATCH.1 * PATCH.2, geom.patch_in);
    ensure!(geom.patch_out == 16 * patch_cells,
        "vid_out.proj expects {} output channels x patch, got {}",
        geom.patch_out / patch_cells, geom.patch_out);

    let variant = if geom.vid_dim == 3072 && geom.layers == 36 {
        "7b"
    } else if geom.vid_dim == 2560 && geom.layers == 32 {
        "3b"
    } else {
        "unknown"
    };
    eprintln!(
        "seedvr2 pack ({variant}): DiT vid_dim {} heads {}x{} layers {} mlp {}; VAE latent {} ch",
        geom.vid_dim, geom.heads, geom.head_dim, geom.layers,
        if geom.swiglu { "swiglu" } else { "gelu_tanh" },
        vgeom.latent
    );

    let shared_from = (0..geom.layers)
        .find(|&n| dit_map.contains_key(&format!("blocks.{n}.attn.proj_qkv.all.weight")))
        .unwrap_or(geom.layers);
    let mut dit_cfg = serde_json::json!({
        "_class_name": "NaDiT",
        "vid_in_channels": 33,
        "vid_out_channels": 16,
        "vid_dim": geom.vid_dim,
        "txt_in_dim": geom.txt_in_dim,
        "txt_dim": geom.vid_dim,
        "emb_dim": geom.emb_dim,
        "heads": geom.heads,
        "head_dim": geom.head_dim,
        // The configs say 4 for both releases; the weights are the fact (the
        // 3B SwiGLU runs 6912 wide, not 4 * 2560).
        "expand_ratio": 4,
        "mlp_hidden": geom.mlp_hidden,
        "norm": "fusedrms",
        "norm_eps": 1e-5f64,
        "ada": "single",
        "qk_bias": false,
        "qk_norm": "fusedrms",
        "patch_size": [PATCH.0, PATCH.1, PATCH.2],
        "num_layers": geom.layers,
        "mlp_type": if geom.swiglu { "swiglu" } else { "normal" },
        "block_type": vec!["mmdit_sr"; geom.layers],
        "window": vec![[4, 3, 3]; geom.layers],
        "window_method": window_methods(geom.layers),
        "vid_out_ada": geom.vid_out_ada,
        "conditioning": {
            "positive": geom.cond_pos, "negative": geom.cond_neg,
            "note": "canned embeddings packed from the checkpoint; no text encoder at inference"
        },
    });
    // The release differences of the ByteDance configs (configs_7b/main.yaml,
    // configs_3b/main.yaml): the 7B rotates q/k with the 3-D RoPE and keeps
    // separate MLP/QKV weights; the 3B uses mmrope3d on its shared tail (from
    // `mm_layers`), has an output-side norm and a text-input norm.
    if geom.swiglu {
        dit_cfg["rope_type"] = "mmrope3d".into();
        dit_cfg["rope_dim"] = serde_json::json!(geom.head_dim);
        dit_cfg["mm_layers"] = serde_json::json!(shared_from);
        dit_cfg["vid_out_norm"] = "fusedrms".into();
        dit_cfg["txt_in_norm"] = "fusedln".into();
        dit_cfg["msa_type"] = serde_json::Value::Null;
    } else {
        dit_cfg["qk_rope"] = true.into();
        dit_cfg["shared_mlp"] = false.into();
        dit_cfg["shared_qkv"] = false.into();
        dit_cfg["rope_type"] = "rope3d".into();
    }
    let vae_cfg = serde_json::json!({
        "_class_name": "VideoAutoencoderKLWrapper",
        "scaling_factor": VAE_SCALING_FACTOR,
        "spatial_downsample_factor": 8,
        "temporal_downsample_factor": 4,
        "latent_channels": vgeom.latent,
        "dtype": "float16",
        "encode_tiled": true, "encode_tile_size": 1024, "encode_tile_overlap": 128,
        "decode_tiled": true, "decode_tile_size": 1024, "decode_tile_overlap": 128,
    });
    // The production defaults: the one-step distilled sampler the ComfyUI
    // node forces (cfg 1.0, 1 step) and the image-upscale workflow settings.
    let recipe = serde_json::json!({
        "steps": 1, "cfg_scale": 1.0, "cfg_rescale": 0.0,
        "sampler": "euler", "prediction_type": "v_lerp",
        "schedule": {"type": "lerp", "T": 1000.0},
        "timestep_transform": true,
        "seed": 42, "vae_seed_offset": 1000000,
        "resolution": 640, "max_resolution": 640,
        "color_correction": "lab",
        "latent_noise_scale": 0.0, "input_noise_scale": 0.0,
        "temporal_overlap": 0, "prepend_frames": 0, "batch_size": 1,
        "offload_device": "cpu", "attention_mode": "sdpa",
        "source": "Comfy-Org/SeedVR2 fp16 single files; ainvfx/ComfyUI-SeedVR2_VideoUpscaler v2.5.24 defaults",
    });

    let extras: Vec<(&str, Vec<u8>)> = vec![
        ("dit.config_json", serde_json::to_vec_pretty(&dit_cfg)?),
        ("vae.config_json", serde_json::to_vec_pretty(&vae_cfg)?),
        ("seedvr2.config_json", serde_json::to_vec_pretty(&recipe)?),
    ];

    // Source provenance: sha256 of both weight files (hashed in parallel).
    let mut source_sha = serde_json::Map::new();
    if o.source_sha {
        let files = [dit_path.to_path_buf(), vae_path.to_path_buf()];
        let hashes: Vec<anyhow::Result<String>> = std::thread::scope(|s| {
            let hs: Vec<_> = files.iter().map(|f| s.spawn(|| sha256_file(f))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (f, h) in files.iter().zip(hashes) {
            source_sha.insert(
                f.file_name().unwrap_or(f.as_os_str()).to_string_lossy().to_string(),
                serde_json::json!(h?),
            );
        }
    }

    // ── the tensor plan: (name out, source file, tensor, codec) ──
    struct Item {
        out: String,
        file: usize,
        t: usize,
        codec: Codec,
    }
    let n_dit = dit_ts.len();
    let n_vae = vae_ts.len();
    let files: Vec<(PathBuf, Vec<StTensor>, usize)> = vec![
        (dit_path.to_path_buf(), dit_ts, dit_size),
        (vae_path.to_path_buf(), vae_ts, vae_size),
    ];
    let mut items: Vec<Item> = Vec::with_capacity(n_dit + n_vae);
    let mut converted = 0usize;
    let mut kept_raw = 0usize;
    for (fi, (_, ts, _)) in files.iter().enumerate() {
        let base = if fi == 0 { o.dit } else { o.vae };
        for (ti, t) in ts.iter().enumerate() {
            // A codec holds 2-D weights only: the canned conditioning
            // embeddings are not weights and stay at their source dtype
            // whatever the codec (a quantized one has no form for them, and
            // an F16 pass would make the BF16 ones lossy), and so does
            // everything else a codec cannot hold (the conv3d stacks, the
            // norms, the biases).
            let codec = if matches!(base, Codec::Raw)
                || t.shape.len() != 2
                || t.name.ends_with("_conditioning")
            {
                if !matches!(base, Codec::Raw) {
                    kept_raw += 1;
                }
                Codec::Raw
            } else {
                converted += 1;
                base
            };
            let prefix = if fi == 0 { "dit." } else { "vae." };
            items.push(Item {
                out: format!("{prefix}{}", t.name),
                file: fi,
                t: ti,
                codec,
            });
        }
    }

    let count = items.len() + extras.len();
    eprintln!(
        "  {} dit + {} vae tensors, codecs: dit={}, vae={}{}",
        n_dit,
        n_vae,
        codec_name(o.dit),
        codec_name(o.vae),
        if converted > 0 {
            format!(", {converted} tensors 2-D converted, {kept_raw} kept raw")
        } else {
            String::new()
        }
    );

    let out_path = PathBuf::from(out);
    let temp = gguf::qwen_image_temp_path(&out_path)?;
    let threads: usize = std::env::var("CMF_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8)
        .max(1);
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let result = (|| -> anyhow::Result<()> {
        let mut w = CmfStreamWriter::new(&temp, CmfStreamWriter::head_reserve_for(count, 64))?;
        for (n, b) in &extras {
            w.push(n, TensorDtype::U8, &[b.len()], b)?;
        }
        let mut done = 0usize;
        let mut maps: Vec<Option<memmap2::Mmap>> = (0..files.len()).map(|_| None).collect();
        for chunk in items.chunks(threads.max(1)) {
            // Map only the sources this window reads; drop the rest.
            let need: std::collections::BTreeSet<usize> =
                chunk.iter().map(|it| it.file).collect();
            for (i, m) in maps.iter_mut().enumerate() {
                if !need.contains(&i) {
                    *m = None;
                }
            }
            for it in chunk {
                if maps[it.file].is_none() {
                    let (p, _, size) = &files[it.file];
                    let fh = std::fs::File::open(p)?;
                    // SAFETY: the sources are read-only checkpoints that this
                    // process does not modify (the same map `s2vpack` takes).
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
                        s.spawn(move || encode(t, raw, it.codec))
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (it, enc) in chunk.iter().zip(encoded) {
                let (dt, bytes) = enc.with_context(|| it.out.clone())?;
                let t = &files[it.file].1[it.t];
                let label = match dt {
                    TensorDtype::Bf16 => "BF16".to_string(),
                    TensorDtype::F16 => "F16".to_string(),
                    TensorDtype::F32 => "F32".to_string(),
                    other => format!("{other:?}"),
                };
                *dtype_bytes.entry(label).or_default() += bytes.len() as u64;
                w.push(&it.out, dt, &t.shape, &bytes)?;
                done += 1;
            }
            if done % 128 < chunk.len() || done == items.len() {
                eprintln!(
                    "  {done}/{} tensors ({:.0}s)",
                    items.len(),
                    t_all.elapsed().as_secs_f64()
                );
            }
        }
        drop(maps);
        let arch: ModelArch = serde_json::from_value(serde_json::json!({
            "arch_name": cortiq_engine::seedvr2::ARCH_NAME,
            "hidden_size": geom.vid_dim,
            "intermediate_size": geom.mlp_hidden,
            "num_layers": geom.layers,
            "num_attention_heads": geom.heads,
            "num_kv_heads": geom.heads,
            "head_dim": geom.head_dim,
            // The restoration prompt is baked in: no vocabulary, no text
            // encoder (the same convention as the KSR packer).
            "vocab_size": 0,
            "hidden_act": if geom.swiglu { "silu" } else { "gelu_tanh" },
            "layer_types": vec!["FullAttention"; geom.layers],
            "rms_norm_eps": 1e-5f64,
            // No positional ceiling: the 3-D RoPE is computed per resolution.
            "max_position_embeddings": 0,
            "linear_conv_kernel_dim": 0, "linear_num_key_heads": 0, "linear_num_value_heads": 0,
        }))
        .context("ModelArch")?;
        let quant_type = match (o.dit, o.vae) {
            (Codec::Q(q), _) | (_, Codec::Q(q)) => gguf::quant_type_for(q),
            // Without a quantized codec the header names the dtype that holds
            // most of the bytes: F16 for the fp16 checkpoints, whatever the
            // raw codec leaves as BF16 or F32.
            _ => match dtype_bytes.iter().max_by_key(|(_, b)| **b).map(|(k, _)| k.as_str()) {
                Some("F32") => QuantType::F32,
                Some("BF16") => QuantType::BF16,
                _ => QuantType::F16,
            },
        };
        let header = CmfHeader {
            format: "cmf".into(),
            version: cortiq_core::CMF_VERSION,
            arch,
            quant_type,
            provenance: Some(serde_json::json!({
                "tool": "cortiq seedvr2-pack",
                "pipeline": "seedvr2",
                "variant": variant,
                "components": {
                    "dit": "NaDiT mmdit_sr (SeedVR2 one-step restoration)",
                    "vae": format!("video_vae_v3 causal 3D VAE, s8 c{} t4", vgeom.latent)
                },
                // Basenames only: the same checkpoints from another directory
                // pack to the same sha256.
                "packed_from": [
                    dit_path.file_name().unwrap_or(dit_path.as_os_str()).to_string_lossy(),
                    vae_path.file_name().unwrap_or(vae_path.as_os_str()).to_string_lossy(),
                ],
                "dit_codec": codec_name(o.dit),
                "vae_codec": codec_name(o.vae),
                "geometry": {
                    "vid_dim": geom.vid_dim, "heads": geom.heads, "head_dim": geom.head_dim,
                    "layers": geom.layers, "mlp": if geom.swiglu { "swiglu" } else { "normal" },
                    "latent_channels": vgeom.latent
                },
                "defaults": recipe,
                "source_sha256": source_sha,
                "tensor_name_policy": "source names under dit./vae.",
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
        w.finish(&header, None, None)?;
        Ok(())
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_file(&temp);
        return Err(e);
    }
    std::fs::rename(&temp, &out_path)?;
    gguf::qwen_image_sync_parent(&out_path)?;
    let sha = sha256_file(&out_path)?;
    let fname = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(out)
        .to_string();
    std::fs::write(format!("{out}.sha256"), format!("{sha}  {fname}\n"))?;
    let size = std::fs::metadata(&out_path)?.len();
    println!(
        "{out}: {} tensors, {:.3} GB ({:.3} GiB), sha256 {sha}, {:.0}s",
        count,
        size as f64 / 1e9,
        size as f64 / (1u64 << 30) as f64,
        t_all.elapsed().as_secs_f64()
    );
    for (k, v) in dtype_bytes {
        println!("  {k}: {:.3} GB", v as f64 / 1e9);
    }
    Ok(())
}

/// The command's arguments for a SeedVR2 container.
pub(crate) struct EngineArgs<'a> {
    pub model: &'a str,
    pub input: &'a [String],
    pub output: &'a str,
    pub scale: usize,
    pub resolution: Option<usize>,
    pub max_resolution: Option<usize>,
    pub tile: usize,
    pub color: &'a str,
    pub alpha: &'a str,
    pub noise: Option<&'a str>,
    pub seed: u64,
    pub timings: bool,
    pub check: Option<&'a str>,
}

/// The file of every picture: `output` itself for one, `NAME_seedvr2.png` in
/// the directory `output` for several (or when it is a directory already).
fn out_paths(input: &[String], output: &str) -> anyhow::Result<Vec<PathBuf>> {
    let dir = Path::new(output);
    if input.len() == 1 && !dir.is_dir() {
        cortiq_engine::seedvr2::Picture::format_of(dir).map_err(anyhow::Error::msg)?;
        if let Some(up) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            ensure!(up.is_dir(), "{output}: there is no directory {}", up.display());
        }
        return Ok(vec![dir.to_path_buf()]);
    }
    std::fs::create_dir_all(dir).with_context(|| format!("{output}: create output dir"))?;
    let mut seen = std::collections::HashSet::new();
    let read: std::collections::HashSet<PathBuf> = input.iter().filter_map(|i| std::fs::canonicalize(i).ok()).collect();
    input
        .iter()
        .map(|i| {
            let stem = Path::new(i).file_stem().and_then(|s| s.to_str()).unwrap_or("picture");
            let out = dir.join(format!("{stem}_seedvr2.png"));
            ensure!(seen.insert(out.clone()), "{i}: another picture of this run is written to {} already", out.display());
            // a glob over a folder of earlier results names them as pictures too
            let taken = std::fs::canonicalize(&out).is_ok_and(|o| read.contains(&o));
            ensure!(!taken, "{i}: its result {} is one of the pictures of this run; name another --output directory", out.display());
            Ok(out)
        })
        .collect()
}

/// A stage of the engine in the page's words.
fn page_stage(stage: &str) -> &'static str {
    match stage {
        "resize" | "encode" => "encoding",
        "dit" => "generating",
        "decode" => "decoding",
        _ => "saving",
    }
}

/// `cortiq upscale` on a SeedVR2 container: one step per picture.
pub(crate) fn upscale_engine(a: EngineArgs) -> anyhow::Result<()> {
    let model = std::sync::Arc::new(
        cortiq_core::CmfModel::open(a.model).map_err(|e| anyhow::anyhow!("{}: {e}", a.model))?,
    );
    ensure!(
        cortiq_engine::seedvr2::is_seedvr2(&model),
        "{}: not a SeedVR2 container (pack one with `cortiq seedvr2-pack`)",
        a.model
    );
    ensure!(!a.input.is_empty(), "pass --input PICTURE (or several)");
    // where every picture goes, before the minutes the first one may take
    let outs = out_paths(a.input, a.output)?;
    let t0 = std::time::Instant::now();
    let up = cortiq_engine::seedvr2::Upscaler::from_cmf(&model, cortiq_engine::pool::Pool::from_env())
        .map_err(anyhow::Error::msg)?;
    let load = t0.elapsed().as_secs_f64();
    let noise = match a.noise {
        Some(path) => {
            let b = std::fs::read(path).with_context(|| path.to_string())?;
            ensure!(b.len() % 4 == 0, "{path}: not a raw f32 file");
            Some(
                b.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<f32>>(),
            )
        }
        None => None,
    };
    let params = cortiq_engine::seedvr2::UpscaleParams {
        scale: a.scale as f32,
        resolution: a.resolution,
        max_resolution: a.max_resolution.unwrap_or(0),
        color: cortiq_engine::seedvr2::ColorFix::parse(a.color).map_err(anyhow::Error::msg)?,
        alpha: cortiq_engine::seedvr2::AlphaMode::parse(a.alpha).map_err(anyhow::Error::msg)?,
        noise,
        seed: a.seed,
        tile: a.tile,
    };
    let dump = std::env::var_os("CMF_SEEDVR2_DUMP").map(PathBuf::from);
    for (i, (input, out_path)) in a.input.iter().zip(&outs).enumerate() {
        let pic = cortiq_engine::seedvr2::Picture::read(Path::new(input)).map_err(anyhow::Error::msg)?;
        if let Some(dir) = a.check {
            up.check(Path::new(dir), &pic, &params).map_err(anyhow::Error::msg)?;
            continue;
        }
        let (_, (w, h)) = params.sizes(pic.w, pic.h).map_err(anyhow::Error::msg)?;
        cortiq_engine::seedvr2::Picture::fits(out_path, w, h).map_err(anyhow::Error::msg)?;
        let (out, tm) = up
            .run(&pic, &params, dump.as_deref(), &mut |stage| {
                if crate::serve_settings::for_a_page() {
                    crate::serve_settings::tell_the_stage(page_stage(stage));
                } else {
                    eprint!("\rseedvr2: {stage:<8}");
                }
            })
            .map_err(anyhow::Error::msg)?;
        eprintln!();
        let t1 = std::time::Instant::now();
        crate::serve_settings::tell_the_stage("saving");
        out.save(out_path).map_err(anyhow::Error::msg)?;
        println!(
            "{}: {}x{} -> {}x{}, {:.2} s",
            out_path.display(),
            pic.w,
            pic.h,
            out.w,
            out.h,
            tm.total
        );
        if a.timings {
            println!(
                "{}",
                serde_json::json!({
                    "pass": i, "input": [pic.w, pic.h], "output": [out.w, out.h],
                    "load_s": load, "resize_s": tm.resize, "encode_s": tm.encode, "dit_s": tm.dit,
                    "decode_s": tm.decode, "color_s": tm.color, "total_s": tm.total,
                    "save_s": t1.elapsed().as_secs_f64()
                })
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    type Item = (&'static str, &'static str, Vec<usize>, Vec<u8>);

    /// A minimal safetensors writer: (name, dtype, shape, bytes) in order.
    fn write_st(path: &Path, tensors: &[Item]) {
        let mut hdr = serde_json::Map::new();
        let mut off = 0usize;
        for (name, dtype, shape, data) in tensors {
            hdr.insert(
                (*name).to_string(),
                serde_json::json!({"dtype": dtype, "shape": shape,
                                   "data_offsets": [off, off + data.len()]}),
            );
            off += data.len();
        }
        let h = serde_json::to_vec(&hdr).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(h.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&h).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
    }

    #[test]
    fn every_picture_has_a_place_before_the_run() {
        let dir = std::env::temp_dir().join(format!("sv2_out_{}", std::process::id()));
        let d = dir.to_str().unwrap();
        let of = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(out_paths(&of(&["a.png"]), &format!("{d}/no/b.png")).is_err());
        assert!(out_paths(&of(&["a.png"]), "b.bmp").is_err());
        assert_eq!(out_paths(&of(&["a.png"]), "b.jpg").unwrap(), [PathBuf::from("b.jpg")]);
        assert_eq!(out_paths(&of(&["x/a.png", "x/b.jpg"]), d).unwrap(), [dir.join("a_seedvr2.png"), dir.join("b_seedvr2.png")]);
        assert_eq!(out_paths(&of(&["a.png"]), d).unwrap(), [dir.join("a_seedvr2.png")]);
        assert!(out_paths(&of(&["x/a.png", "y/a.png"]), d).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn leaked(s: String) -> &'static str {
        Box::leak(s.into_boxed_str())
    }

    /// A tiny but structurally complete SeedVR2 DiT: vid_dim 64, 2 heads of
    /// 32, 2 layers, the plain (7B) MLP. The BF16 conditioning tensors check
    /// that the raw codec keeps the source dtype.
    fn tiny_dit(path: &Path) -> Vec<Item> {
        let f16 = |n: usize| vec![0u8; n * 2];
        let mut v: Vec<Item> = vec![
            ("vid_in.proj.weight", "F16", vec![64, 132], f16(64 * 132)),
            ("vid_in.proj.bias", "F16", vec![64], f16(64)),
            ("txt_in.weight", "F16", vec![64, 5120], f16(64 * 5120)),
            ("txt_in.bias", "F16", vec![64], f16(64)),
            ("emb_in.proj_in.weight", "F16", vec![64, 256], f16(64 * 256)),
            ("emb_in.proj_in.bias", "F16", vec![64], f16(64)),
            ("emb_in.proj_hid.weight", "F16", vec![64, 64], f16(64 * 64)),
            ("emb_in.proj_hid.bias", "F16", vec![64], f16(64)),
            ("emb_in.proj_out.weight", "F16", vec![384, 64], f16(384 * 64)),
            ("emb_in.proj_out.bias", "F16", vec![384], f16(384)),
            ("vid_out.proj.weight", "F16", vec![64, 64], f16(64 * 64)),
            ("vid_out.proj.bias", "F16", vec![64], f16(64)),
            ("positive_conditioning", "BF16", vec![4, 5120], vec![0x3f; 4 * 5120 * 2]),
            ("negative_conditioning", "BF16", vec![4, 5120], vec![0x40; 4 * 5120 * 2]),
        ];
        for n in 0..2 {
            let p = format!("blocks.{n}");
            for stream in ["txt", "vid"] {
                for part in ["attn", "mlp"] {
                    for kind in ["gate", "scale", "shift"] {
                        v.push((leaked(format!("{p}.ada.{stream}.{part}_{kind}")), "F16", vec![64], f16(64)));
                    }
                }
                v.push((leaked(format!("{p}.attn.norm_q.{stream}.weight")), "F16", vec![32], f16(32)));
                v.push((leaked(format!("{p}.attn.norm_k.{stream}.weight")), "F16", vec![32], f16(32)));
                v.push((leaked(format!("{p}.attn.proj_qkv.{stream}.weight")), "F16", vec![192, 64], f16(192 * 64)));
                v.push((leaked(format!("{p}.attn.proj_out.{stream}.weight")), "F16", vec![64, 64], f16(64 * 64)));
                v.push((leaked(format!("{p}.attn.proj_out.{stream}.bias")), "F16", vec![64], f16(64)));
                v.push((leaked(format!("{p}.mlp.{stream}.proj_in.weight")), "F16", vec![256, 64], f16(256 * 64)));
                v.push((leaked(format!("{p}.mlp.{stream}.proj_in.bias")), "F16", vec![256], f16(256)));
                v.push((leaked(format!("{p}.mlp.{stream}.proj_out.weight")), "F16", vec![64, 256], f16(64 * 256)));
                v.push((leaked(format!("{p}.mlp.{stream}.proj_out.bias")), "F16", vec![64], f16(64)));
            }
        }
        write_st(path, &v);
        v
    }

    /// A tiny causal 3-D VAE with the SeedVR2 tensor layout (8 channels, latent 4).
    fn tiny_vae(path: &Path) -> Vec<Item> {
        let f16 = |n: usize| vec![0u8; n * 2];
        let mut v: Vec<Item> = vec![
            ("encoder.conv_in.weight", "F16", vec![8, 3, 3, 3, 3], f16(8 * 3 * 27)),
            ("encoder.conv_in.bias", "F16", vec![8], f16(8)),
            ("encoder.conv_out.weight", "F16", vec![8, 8, 3, 3, 3], f16(8 * 8 * 27)),
            ("encoder.conv_out.bias", "F16", vec![8], f16(8)),
            ("encoder.conv_norm_out.weight", "F16", vec![8], f16(8)),
            ("encoder.conv_norm_out.bias", "F16", vec![8], f16(8)),
            ("decoder.conv_in.weight", "F16", vec![8, 4, 3, 3, 3], f16(8 * 4 * 27)),
            ("decoder.conv_in.bias", "F16", vec![8], f16(8)),
            ("decoder.conv_out.weight", "F16", vec![3, 8, 3, 3, 3], f16(3 * 8 * 27)),
            ("decoder.conv_out.bias", "F16", vec![3], f16(3)),
            ("decoder.conv_norm_out.weight", "F16", vec![8], f16(8)),
            ("decoder.conv_norm_out.bias", "F16", vec![8], f16(8)),
            ("encoder.down_blocks.0.resnets.0.conv1.weight", "F16", vec![8, 8, 3, 3, 3], f16(8 * 8 * 27)),
            ("decoder.up_blocks.0.resnets.0.conv1.weight", "F16", vec![8, 8, 3, 3, 3], f16(8 * 8 * 27)),
        ];
        for side in ["encoder", "decoder"] {
            for n in 0..1 {
                let q = format!("{side}.mid_block.attentions.{n}");
                for part in ["to_q", "to_k", "to_v"] {
                    v.push((leaked(format!("{q}.{part}.weight")), "F16", vec![8, 8], f16(64)));
                    v.push((leaked(format!("{q}.{part}.bias")), "F16", vec![8], f16(8)));
                }
                v.push((leaked(format!("{q}.to_out.0.weight")), "F16", vec![8, 8], f16(64)));
                v.push((leaked(format!("{q}.to_out.0.bias")), "F16", vec![8], f16(8)));
                v.push((leaked(format!("{q}.group_norm.weight")), "F16", vec![8], f16(8)));
                v.push((leaked(format!("{q}.group_norm.bias")), "F16", vec![8], f16(8)));
                let r = format!("{side}.mid_block.resnets.{n}");
                for part in ["norm1", "norm2"] {
                    v.push((leaked(format!("{r}.{part}.weight")), "F16", vec![8], f16(8)));
                    v.push((leaked(format!("{r}.{part}.bias")), "F16", vec![8], f16(8)));
                }
                for part in ["conv1", "conv2"] {
                    v.push((leaked(format!("{r}.{part}.weight")), "F16", vec![8, 8, 3, 3, 3], f16(8 * 8 * 27)));
                    v.push((leaked(format!("{r}.{part}.bias")), "F16", vec![8], f16(8)));
                }
            }
        }
        write_st(path, &v);
        v
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("seedvr2pack_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn pack_roundtrip_raw_is_bit_exact() {
        let dir = tmpdir("rt");
        let dit = dir.join("dit.safetensors");
        let vae = dir.join("vae.safetensors");
        let dit_ts = tiny_dit(&dit);
        let vae_ts = tiny_vae(&vae);
        let out = dir.join("seedvr2.cmf");
        let out_s = out.to_str().unwrap().to_string();

        pack(
            &dit,
            &vae,
            &out_s,
            &PackOpts { dit: Codec::Raw, vae: Codec::Raw, source_sha: false },
        )
        .unwrap();

        let m = cortiq_core::CmfModel::open(&out).unwrap();
        assert_eq!(m.arch().arch_name, "seedvr2");
        // 3 config tensors + every source tensor.
        assert_eq!(m.tensors.len(), dit_ts.len() + vae_ts.len() + 3);
        // The raw codec keeps the source dtype: the BF16 conditioning stays
        // BF16 and the bytes are identical.
        let pos = m.tensor("dit.positive_conditioning").unwrap();
        assert!(matches!(pos.dtype, TensorDtype::Bf16));
        assert_eq!(pos.shape, vec![4, 5120]);
        let bytes = m.tensor_bytes("dit.positive_conditioning").unwrap();
        assert_eq!(bytes, &vec![0x3f; 4 * 5120 * 2]);
        // An F16 weight stays F16 with its shape.
        let qkv = m.tensor("dit.blocks.1.attn.proj_qkv.vid.weight").unwrap();
        assert!(matches!(qkv.dtype, TensorDtype::F16));
        assert_eq!(qkv.shape, vec![192, 64]);
        // A conv3d stays a conv3d.
        let conv = m.tensor("vae.decoder.conv_in.weight").unwrap();
        assert_eq!(conv.shape, vec![8, 4, 3, 3, 3]);
        // The configs are there and carry the derived geometry.
        let cfg: serde_json::Value =
            serde_json::from_slice(m.tensor_bytes("dit.config_json").unwrap()).unwrap();
        assert_eq!(cfg["vid_dim"], 64);
        assert_eq!(cfg["num_layers"], 2);
        assert_eq!(cfg["head_dim"], 32);
        assert_eq!(cfg["heads"], 2);
        assert_eq!(cfg["mlp_type"], "normal");
        let vcfg: serde_json::Value =
            serde_json::from_slice(m.tensor_bytes("vae.config_json").unwrap()).unwrap();
        assert_eq!(vcfg["latent_channels"], 4);
        let recipe: serde_json::Value =
            serde_json::from_slice(m.tensor_bytes("seedvr2.config_json").unwrap()).unwrap();
        assert_eq!(recipe["steps"], 1);
        assert_eq!(recipe["cfg_scale"], 1.0);
        // The header carries the geometry and the sha256 sidecar exists.
        assert_eq!(m.arch().hidden_size, 64);
        assert_eq!(m.arch().num_layers, 2);
        assert!(Path::new(&format!("{out_s}.sha256")).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn quant_codec_applies_to_2d_only() {
        let dir = tmpdir("q2d");
        let dit = dir.join("dit.safetensors");
        let vae = dir.join("vae.safetensors");
        tiny_dit(&dit);
        tiny_vae(&vae);
        let out = dir.join("seedvr2.cmf");
        let out_s = out.to_str().unwrap().to_string();
        pack(
            &dit,
            &vae,
            &out_s,
            &PackOpts {
                dit: Codec::Q(convert_quant_q8()),
                vae: Codec::Q(convert_quant_q8()),
                source_sha: false,
            },
        )
        .unwrap();
        let m = cortiq_core::CmfModel::open(&out).unwrap();
        // A 2-D DiT projection took the quant codec...
        let q = m.tensor("dit.blocks.0.attn.proj_qkv.vid.weight").unwrap();
        assert!(!matches!(q.dtype, TensorDtype::F16), "2-D weight not quantized: {:?}", q.dtype);
        // ...the BF16 conditioning and the conv3d stacks stayed raw.
        assert!(matches!(m.tensor("dit.positive_conditioning").unwrap().dtype, TensorDtype::Bf16));
        assert!(matches!(m.tensor("vae.decoder.conv_in.weight").unwrap().dtype, TensorDtype::F16));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_f16_codec_keeps_the_conditioning_and_the_non_2d_raw() {
        let dir = tmpdir("f16");
        let dit = dir.join("dit.safetensors");
        let vae = dir.join("vae.safetensors");
        tiny_dit(&dit);
        tiny_vae(&vae);
        let out = dir.join("seedvr2.cmf");
        let out_s = out.to_str().unwrap().to_string();
        pack(
            &dit,
            &vae,
            &out_s,
            &PackOpts { dit: Codec::F16, vae: Codec::F16, source_sha: false },
        )
        .unwrap();
        let m = cortiq_core::CmfModel::open(&out).unwrap();
        // The 2-D weight is F16, the conditioning stays the BF16 the
        // checkpoint carries, the conv3d stays raw.
        let q = m.tensor("dit.blocks.0.attn.proj_qkv.vid.weight").unwrap();
        assert!(matches!(q.dtype, TensorDtype::F16));
        assert!(matches!(m.tensor("dit.positive_conditioning").unwrap().dtype, TensorDtype::Bf16));
        assert!(matches!(m.tensor("vae.decoder.conv_in.weight").unwrap().dtype, TensorDtype::F16));
        assert_eq!(m.header.quant_type, cortiq_core::types::QuantType::F16);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn convert_quant_q8() -> crate::convert::Quant {
        crate::convert::Quant::Q8_2f
    }

    #[test]
    fn geom_rejects_a_foreign_checkpoint() {
        let dir = tmpdir("bad");
        let dit = dir.join("dit.safetensors");
        let vae = dir.join("vae.safetensors");
        tiny_vae(&vae);
        // A file without the SeedVR2 tensors must be refused, not packed.
        write_st(&dit, &[("model.layers.0.weight", "F16", vec![8, 8], vec![0; 128])]);
        let out = dir.join("bad.cmf");
        let out_s = out.to_str().unwrap().to_string();
        let err = pack(
            &dit,
            &vae,
            &out_s,
            &PackOpts { dit: Codec::Raw, vae: Codec::Raw, source_sha: false },
        )
        .unwrap_err();
        assert!(err.to_string().contains("vid_in.proj.weight"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn window_methods_alternate() {
        let w = window_methods(4);
        assert_eq!(w[0], "720pwin_by_size_bysize");
        assert_eq!(w[1], "720pswin_by_size_bysize");
        assert_eq!(w[2], "720pwin_by_size_bysize");
        assert_eq!(w[3], "720pswin_by_size_bysize");
        assert_eq!(window_methods(36).len(), 36);
    }
}
