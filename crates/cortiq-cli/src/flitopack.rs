//! Pack Apple's FLiTo image-to-3D generator into ONE .cmf that `cortiq sculpt`
//! runs: the release checkpoint (generator + LiTo tokenizer), Meta's DINOv2
//! ViT-L/14 with registers (its image encoder, which the release leaves to
//! torch.hub) and TRELLIS's sparse-structure decoder (which turns the
//! tokenizer's 16³ latent into the 64³ occupancy grid).
//!
//! Layout:
//! - `dino.*`   DINOv2 under its torch.hub names;
//! - `enc.*`    the generator's learnable RGBA patch embedding and paddings;
//! - `dit.*`    the mean-flow transformer (the EMA copy the release samples);
//! - `vox.*`    the tokenizer's voxel decoder (tokens → 8×16³ latent);
//! - `ss.*`     TRELLIS `ss_dec_conv3d_16l8` (8×16³ → 64³ logits);
//! - `gs.*`     the tokenizer's Gaussian decoder (tokens + cells → Gaussians);
//! - `flito.config_json` the geometry every stage reads.
//!
//! `--quant` is the codec of the 2-D projections of DINOv2's and the
//! transformer's blocks; every other matrix and kernel is f16, vectors f32.

use crate::torchpt::{Checkpoint, Val};
use crate::zimagepack::{Codec, StTensor, codec_name, encode, sha256_file, st_header};
use crate::gguf;
use anyhow::{Context, anyhow, ensure};
use cortiq_core::format::{CmfHeader, CmfStreamWriter};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use std::path::{Path, PathBuf};

/// A projection of a DINOv2 or transformer block that takes `--quant`.
fn is_block_projection(name: &str) -> bool {
    let dino = name.starts_with("dino.blocks.")
        && (name.ends_with(".attn.qkv.weight")
            || name.ends_with(".attn.proj.weight")
            || name.ends_with(".mlp.fc1.weight")
            || name.ends_with(".mlp.fc2.weight"));
    let dit = name.starts_with("dit.shared_blocks.")
        && (name.ends_with(".attn.linear_qkv.weight")
            || name.ends_with(".attn.linear_out.weight")
            || name.ends_with(".mlp.w1.weight")
            || name.ends_with(".mlp.w2.weight")
            || name.ends_with(".mlp.w3.weight"));
    dino || dit
}

/// One source tensor: which file, how to read it.
enum Src {
    /// A torch checkpoint tensor (0 = release, 1 = DINOv2).
    Pt(usize, crate::torchpt::Tensor),
    /// A safetensors tensor of the TRELLIS decoder.
    St(usize),
}

fn torch_dtype(class: &str) -> anyhow::Result<&'static str> {
    Ok(match class {
        "FloatStorage" => "F32",
        "HalfStorage" => "F16",
        "BFloat16Storage" => "BF16",
        c => return Err(anyhow!("tensor storage {c}: not a float tensor")),
    })
}

/// The release's state dict and its recorded configuration.
fn state_dict(ck: &Checkpoint) -> anyhow::Result<Vec<(String, crate::torchpt::Tensor)>> {
    let sd = Checkpoint::get(&ck.root, "state_dict").ok_or_else(|| anyhow!("no state_dict in the checkpoint"))?;
    Ok(Checkpoint::tensors(sd))
}

/// A number recorded in the checkpoint's hyper-parameters.
fn hparam_f64(ck: &Checkpoint, key: &str) -> anyhow::Result<f64> {
    let hp = Checkpoint::get(&ck.root, "hyper_parameters").ok_or_else(|| anyhow!("no hyper_parameters"))?;
    match Checkpoint::get(hp, key) {
        Some(Val::Float(f)) => Ok(*f),
        Some(Val::Int(i)) => Ok(*i as f64),
        other => Err(anyhow!("hyper-parameter {key}: {other:?}")),
    }
}

fn hparam_str(ck: &Checkpoint, key: &str) -> anyhow::Result<String> {
    let hp = Checkpoint::get(&ck.root, "hyper_parameters").ok_or_else(|| anyhow!("no hyper_parameters"))?;
    match Checkpoint::get(hp, key) {
        Some(Val::Str(s)) => Ok(s.clone()),
        other => Err(anyhow!("hyper-parameter {key}: {other:?}")),
    }
}

/// The generator's configuration as the checkpoint records it.
fn dit_params(ck: &Checkpoint) -> anyhow::Result<Vec<(String, Val)>> {
    let hp = Checkpoint::get(&ck.root, "hyper_parameters").ok_or_else(|| anyhow!("no hyper_parameters"))?;
    let vc = Checkpoint::get(hp, "velocity_estimator_config").ok_or_else(|| anyhow!("no velocity_estimator_config"))?;
    let p = Checkpoint::get(vc, "params").ok_or_else(|| anyhow!("no velocity_estimator_config.params"))?;
    match p {
        Val::Dict(items) => Ok(items
            .iter()
            .filter_map(|(k, v)| match k {
                Val::Str(k) => Some((k.clone(), v.clone())),
                _ => None,
            })
            .collect()),
        _ => Err(anyhow!("velocity_estimator_config.params is not a dict")),
    }
}

fn val_json(v: &Val) -> serde_json::Value {
    match v {
        Val::None => serde_json::Value::Null,
        Val::Bool(b) => (*b).into(),
        Val::Int(i) => (*i).into(),
        Val::Float(f) => (*f).into(),
        Val::Str(s) => s.clone().into(),
        Val::List(l) | Val::Tuple(l) => serde_json::Value::Array(l.iter().map(val_json).collect()),
        _ => serde_json::Value::Null,
    }
}

/// `cortiq sculpt-pack`.
pub(crate) fn pack(ckpt: &Path, dino: &Path, ss_dec: &Path, quant: &str, out: &str) -> anyhow::Result<()> {
    let t_all = std::time::Instant::now();
    let codec = crate::zimagepack::parse_codec(quant)?;
    ensure!(
        matches!(codec, Codec::F16 | Codec::Q(_) | Codec::Bf16),
        "--quant {quant}: use f16, bf16 or a 2-D codec such as q8_2f"
    );
    let release = Checkpoint::open_mapped(ckpt).with_context(|| ckpt.display().to_string())?;
    let dinock = Checkpoint::open_mapped(dino).with_context(|| dino.display().to_string())?;
    let (ss_tensors, _) = st_header(ss_dec)?;
    let ss_cfg_path = ss_dec.with_extension("json");
    let ss_cfg: serde_json::Value = match std::fs::read(&ss_cfg_path) {
        Ok(b) => serde_json::from_slice(&b)?,
        Err(_) => serde_json::json!({"name": "SparseStructureDecoder", "args": {
            "out_channels": 1, "latent_channels": 8, "num_res_blocks": 2, "num_res_blocks_middle": 2,
            "channels": [512, 128, 32], "use_fp16": true}}),
    };
    ensure!(
        hparam_str(&release, "patch_encoder_name")? == "dinov2_vitl14_reg_rgba_4_11_17_23",
        "{}: a generator with another image encoder; only FLiTo's (DINOv2 ViT-L/14, layers 4/11/17/23 + RGBA) is packed",
        ckpt.display()
    );

    // name → source
    let mut items: Vec<(String, Src)> = Vec::new();
    for (name, t) in state_dict(&release)? {
        let mapped = if let Some(r) = name.strip_prefix("patch_encoder.") {
            if r.starts_with("dinov2_model.") {
                None
            } else {
                Some(format!("enc.{r}"))
            }
        } else if let Some(r) = name.strip_prefix("velocity_estimator_ema.module.") {
            Some(format!("dit.{r}"))
        } else if let Some(r) = name.strip_prefix("pretrained_tokenizer.voxel_decoder.") {
            Some(format!("vox.{r}"))
        } else if let Some(r) = name.strip_prefix("pretrained_tokenizer.gs_decoder.") {
            Some(format!("gs.{r}"))
        } else {
            None
        };
        if let Some(n) = mapped {
            items.push((n, Src::Pt(0, t)));
        }
    }
    ensure!(items.iter().any(|(n, _)| n.starts_with("dit.shared_blocks.")), "no EMA transformer in the checkpoint");
    ensure!(items.iter().any(|(n, _)| n.starts_with("vox.")), "no voxel decoder in the checkpoint");
    ensure!(items.iter().any(|(n, _)| n.starts_with("gs.")), "no Gaussian decoder in the checkpoint");
    let dino_root = &dinock.root;
    let dino_sd = match Checkpoint::get(dino_root, "state_dict").or_else(|| Checkpoint::get(dino_root, "model")) {
        Some(v) => v,
        None => dino_root,
    };
    let mut n_dino = 0;
    for (name, t) in Checkpoint::tensors(dino_sd) {
        if name == "mask_token" {
            continue; // masked-image pre-training only
        }
        items.push((format!("dino.{name}"), Src::Pt(1, t)));
        n_dino += 1;
    }
    ensure!(n_dino > 300, "{}: {n_dino} tensors, not DINOv2 ViT-L/14 with registers", dino.display());
    ensure!(
        items.iter().any(|(n, _)| n == "dino.register_tokens"),
        "{}: DINOv2 without registers; FLiTo needs dinov2_vitl14_reg",
        dino.display()
    );
    for (i, t) in ss_tensors.iter().enumerate() {
        items.push((format!("ss.{}", t.name), Src::St(i)));
    }
    items.sort_by(|a, b| a.0.cmp(&b.0));

    let cks = [&release, &dinock];
    // SAFETY: a read-only map of a file this process does not change.
    let ss_map = unsafe { memmap2::Mmap::map(&std::fs::File::open(ss_dec)?)? };

    let params = dit_params(&release)?;
    let dit_cfg: serde_json::Map<String, serde_json::Value> = params.iter().map(|(k, v)| (k.clone(), val_json(v))).collect();
    let config = serde_json::json!({
        "pipeline": "flito",
        "source": ckpt.file_name().and_then(|s| s.to_str()).unwrap_or(""),
        "num_latent": hparam_f64(&release, "num_latent")? as u64,
        "latent_mean": hparam_f64(&release, "latent_mean")?,
        "latent_std": hparam_f64(&release, "latent_std")?,
        "t_eps": hparam_f64(&release, "t_eps")?,
        "cond_px": hparam_f64(&release, "cond_width_px")? as u64,
        "patch_encoder": "dinov2_vitl14_reg_rgba_4_11_17_23",
        "dino": {"layers": 24, "dim": 1024, "heads": 16, "patch": 14, "registers": 4, "layer_idxs": [4, 11, 17, 23], "eps": 1e-6},
        "dit": dit_cfg,
        "ss_dec": ss_cfg,
    });
    let extras = [("flito.config_json", serde_json::to_vec_pretty(&config)?)];

    let sha: Vec<String> = std::thread::scope(|s| {
        let paths = [ckpt, dino, ss_dec];
        let hs: Vec<_> = paths.into_iter().map(|p| s.spawn(move || sha256_file(p))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect::<anyhow::Result<_>>()
    })?;

    let out_path = PathBuf::from(out);
    let temp = gguf::qwen_image_temp_path(&out_path)?;
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(16);
    let mut n_quant = 0usize;
    let result = (|| -> anyhow::Result<()> {
        let mut w = CmfStreamWriter::new(&temp, CmfStreamWriter::head_reserve_for(items.len() + extras.len(), 64))?;
        for (n, b) in &extras {
            w.push(n, TensorDtype::U8, &[b.len()], b)?;
        }
        for chunk in items.chunks(threads) {
            let enc: Vec<anyhow::Result<(Vec<usize>, TensorDtype, Vec<u8>)>> = std::thread::scope(|s| {
                let hs: Vec<_> = chunk
                    .iter()
                    .map(|(name, src)| {
                        let ss_map = &ss_map;
                        let ss_tensors = &ss_tensors;
                        s.spawn(move || -> anyhow::Result<(Vec<usize>, TensorDtype, Vec<u8>)> {
                            let (st, raw): (StTensor, std::borrow::Cow<'_, [u8]>) = match src {
                                Src::Pt(f, t) => (
                                    StTensor { name: name.clone(), dtype: torch_dtype(&t.class)?.into(), shape: t.shape.clone(), range: 0..0 },
                                    cks[*f].bytes(t)?,
                                ),
                                Src::St(i) => {
                                    let t = &ss_tensors[*i];
                                    (
                                        StTensor { name: name.clone(), dtype: t.dtype.clone(), shape: t.shape.clone(), range: t.range.clone() },
                                        std::borrow::Cow::Borrowed(&ss_map[t.range.clone()]),
                                    )
                                }
                            };
                            let c = if st.shape.len() == 2 && is_block_projection(name) {
                                codec
                            } else if st.shape.iter().filter(|&&d| d > 1).count() >= 2 {
                                Codec::F16
                            } else {
                                Codec::F32
                            };
                            let (dt, bytes) = encode(&st, &raw, c)?;
                            Ok((st.shape, dt, bytes))
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for ((name, _), e) in chunk.iter().zip(enc) {
                let (shape, dt, bytes) = e.with_context(|| name.clone())?;
                if is_block_projection(name) && shape.len() == 2 {
                    n_quant += 1;
                }
                w.push(name, dt, &shape, &bytes)?;
            }
        }
        let arch: ModelArch = serde_json::from_value(serde_json::json!({
            "arch_name": cortiq_engine::flito::ARCH_NAME,
            "hidden_size": 1536, "intermediate_size": 3072,
            "num_layers": 30, "num_attention_heads": 24,
            "num_kv_heads": 24, "head_dim": 64, "vocab_size": 0,
            "layer_types": vec!["FullAttention"; 30],
            "rms_norm_eps": 1e-6, "max_position_embeddings": 9662,
            "linear_conv_kernel_dim": 0, "linear_num_key_heads": 0, "linear_num_value_heads": 0,
        }))?;
        let header = CmfHeader {
            format: "cmf".into(),
            version: cortiq_core::CMF_VERSION,
            arch,
            quant_type: match codec {
                Codec::Q(q) => gguf::quant_type_for(q),
                Codec::Bf16 => QuantType::BF16,
                _ => QuantType::F16,
            },
            provenance: Some(serde_json::json!({
                "tool": "cortiq sculpt-pack", "pipeline": "flito",
                "components": {
                    "generator": "FLiTo MultiHeadFullSelfDiffusionTransformer (EMA)",
                    "tokenizer": "LiTo voxel + Gaussian decoders",
                    "image_encoder": "DINOv2 ViT-L/14 with registers",
                    "sparse_structure_decoder": "TRELLIS ss_dec_conv3d_16l8",
                },
                "projection_codec": codec_name(codec),
                "source_sha256": {"generator": sha[0], "dinov2": sha[1], "ss_dec": sha[2]},
                "tensor_name_policy": "source names under dino./enc./dit./vox./ss./gs.",
                "licenses": {
                    "generator": "Apple Machine Learning Research Model License (research only)",
                    "dinov2": "Apache-2.0",
                    "ss_dec": "MIT",
                },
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
    println!(
        "{out}: {} tensors ({n_quant} projections at {}), {:.3} GB, {:.0}s",
        items.len() + extras.len(),
        codec_name(codec),
        std::fs::metadata(&out_path)?.len() as f64 / 1e9,
        t_all.elapsed().as_secs_f64()
    );
    Ok(())
}

/// `cortiq sculpt-pack` arguments: a struct of its own (not fields of the
/// `Commands` variant), so `main`'s parse and dispatch frames stay small.
#[derive(clap::Args, Debug)]
pub(crate) struct SculptPackCli {
    /// The FLiTo release checkpoint (flito_1step.ckpt)
    #[arg(long)]
    ckpt: String,
    /// DINOv2's torch.hub weights (dinov2_vitl14_reg4_pretrain.pth)
    #[arg(long)]
    dino: String,
    /// TRELLIS's ss_dec_conv3d_16l8_fp16.safetensors (its .json beside it)
    #[arg(long)]
    ss_dec: String,
    /// Codec of DINOv2's and the transformer's block projections: f16
    /// (the reference's own weights), q8 (= q8_2f, a smaller file), q4tp
    #[arg(long, default_value = "f16")]
    quant: String,
    /// Output .cmf path
    #[arg(long)]
    out: String,
}

/// `cortiq sculpt-pack`.
#[inline(never)]
pub(crate) fn run_pack(a: SculptPackCli) -> anyhow::Result<()> {
    pack(Path::new(&a.ckpt), Path::new(&a.dino), Path::new(&a.ss_dec), &a.quant, &a.out)
}

/// `cortiq sculpt` arguments (a struct of its own, as `SculptPackCli`).
#[derive(clap::Args, Debug)]
pub(crate) struct SculptCli {
    /// The .cmf packed by `sculpt-pack`
    #[arg(long)]
    model: String,
    /// The pictures (RGBA PNG/WebP, object cut out)
    #[arg(long, num_args = 1..)]
    input: Vec<String>,
    /// The Gaussians, .ply (3D Gaussian splatting layout); a directory
    /// when several pictures are given
    #[arg(long, default_value = "sculpt.ply")]
    output: String,
    /// Also render views around the result into this .png strip (a
    /// directory when several pictures are given)
    #[arg(long)]
    render: Option<String>,
    /// Views in the --render strip
    #[arg(long, default_value_t = 4)]
    views: usize,
    /// Side of each rendered view, pixels
    #[arg(long, default_value_t = 512)]
    size: usize,
    /// Seed of the starting noise
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Print the stages' seconds as JSON
    #[arg(long, default_value_t = false)]
    timings: bool,
    /// Dev: compare the stages with reference dumps (scripts/flito/ref_run.py)
    #[arg(long)]
    check: Option<String>,
}

/// `cortiq sculpt`.
#[inline(never)]
pub(crate) fn run_sculpt(a: SculptCli) -> anyhow::Result<()> {
    sculpt(SculptArgs {
        model: a.model,
        input: a.input,
        output: a.output,
        render: a.render,
        views: a.views,
        size: a.size,
        seed: a.seed,
        timings: a.timings,
        check: a.check,
    })
}

pub(crate) struct SculptArgs {
    pub model: String,
    pub input: Vec<String>,
    pub output: String,
    pub render: Option<String>,
    pub views: usize,
    pub size: usize,
    pub seed: u64,
    pub timings: bool,
    pub check: Option<String>,
}

/// A picture as straight RGBA bytes; it must already be cut out.
fn read_rgba(path: &Path) -> anyhow::Result<(Vec<u8>, usize, usize)> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    cortiq_engine::flito::decode_rgba(&b).map_err(|e| anyhow!("{}: {e}", path.display()))
}

/// `cortiq sculpt`: pictures → 3-D Gaussians (`.ply`), with optional views.
pub(crate) fn sculpt(a: SculptArgs) -> anyhow::Result<()> {
    use cortiq_engine::flito;
    let model = std::sync::Arc::new(cortiq_core::CmfModel::open(&a.model).map_err(|e| anyhow!("{}: {e}", a.model))?);
    ensure!(flito::is_flito(&model), "{}: not a FLiTo container (pack one with `cortiq sculpt-pack`)", a.model);
    let t0 = std::time::Instant::now();
    let f = flito::Flito::from_cmf(&model, cortiq_engine::pool::Pool::from_env()).map_err(anyhow::Error::msg)?;
    let load = t0.elapsed().as_secs_f64();
    if let Some(dir) = &a.check {
        return check(&f, Path::new(dir));
    }
    ensure!(!a.input.is_empty(), "pass --input PICTURE (or several)");
    let device = if cortiq_engine::gpu::enabled_here() { cortiq_engine::gpu::backend_name() } else { "cpu".into() };
    if a.input.len() > 1 {
        std::fs::create_dir_all(&a.output).with_context(|| a.output.clone())?;
    }
    let nl = f.cfg.num_latent * f.cfg.dim_latent;
    for (i, input) in a.input.iter().enumerate() {
        let stem = Path::new(input).file_stem().and_then(|s| s.to_str()).unwrap_or("picture").to_string();
        let out_path = match a.input.len() {
            1 => PathBuf::from(&a.output),
            _ => Path::new(&a.output).join(format!("{stem}.ply")),
        };
        let tp = std::time::Instant::now();
        let (px, w, h) = read_rgba(Path::new(input))?;
        let img = flito::prepare_rgba(&px, w, h, f.cfg.cond_px).map_err(anyhow::Error::msg)?;
        let prepare = tp.elapsed().as_secs_f64();
        let noise = flito::gauss_noise(nl, a.seed.wrapping_add(i as u64));
        let parts = a.input.len() * 2;
        crate::serve_settings::tell_the_page("generating", 2 * i + 1, parts);
        let mut r = f.sculpt(&img, &noise, false).map_err(anyhow::Error::msg)?;
        r.timings.prepare = prepare;
        crate::serve_settings::tell_the_page("saving", 2 * i + 2, parts);
        let ts = std::time::Instant::now();
        let file = std::fs::File::create(&out_path).with_context(|| out_path.display().to_string())?;
        let mut wr = std::io::BufWriter::new(file);
        r.gaussians.write_ply(&mut wr)?;
        use std::io::Write as _;
        wr.flush()?;
        let save = ts.elapsed().as_secs_f64();
        println!(
            "{}: {} cells, {} Gaussians in {:.2} s ({device})",
            out_path.display(),
            r.cells.len(),
            r.gaussians.len(),
            r.timings.total
        );
        if let Some(rp) = &a.render {
            let p = match a.input.len() {
                1 => PathBuf::from(rp),
                _ => {
                    std::fs::create_dir_all(rp).with_context(|| rp.clone())?;
                    Path::new(rp).join(format!("{stem}_views.png"))
                }
            };
            let tr = std::time::Instant::now();
            let views = flito::render::orbit(&r.gaussians, a.views.max(1), a.size);
            let (n, s) = (views.len(), a.size);
            let mut strip = vec![0u8; n * s * s * 3];
            for (vi, v) in views.iter().enumerate() {
                for y in 0..s {
                    strip[(y * n * s + vi * s) * 3..(y * n * s + (vi + 1) * s) * 3].copy_from_slice(&v[y * s * 3..(y + 1) * s * 3]);
                }
            }
            let frame = cortiq_engine::media::RgbFrame::new(n * s, s, strip).map_err(anyhow::Error::msg)?;
            cortiq_engine::media::save_png(&p, &frame).map_err(anyhow::Error::msg)?;
            println!("{}: {n} views in {:.2} s", p.display(), tr.elapsed().as_secs_f64());
        }
        if a.timings {
            let t = &r.timings;
            println!(
                "{}",
                serde_json::json!({"device": device, "pass": i, "cells": r.cells.len(), "load_s": load,
                    "prepare_s": t.prepare, "encode_s": t.encode, "generate_s": t.generate, "voxels_s": t.voxels,
                    "gaussians_s": t.gaussians, "total_s": t.total, "save_s": save})
            );
        }
    }
    Ok(())
}

fn read_f32(d: &Path, n: &str) -> anyhow::Result<Vec<f32>> {
    let b = std::fs::read(d.join(n)).with_context(|| d.join(n).display().to_string())?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn compare(name: &str, a: &[f32], b: &[f32]) -> f64 {
    let (mut e, mut s, mut mx) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x as f64 - *y as f64).abs();
        e += d * d;
        s += (*y as f64) * (*y as f64);
        mx = mx.max(d);
    }
    let rel = (e / s.max(1e-30)).sqrt();
    println!("{name}: {} values, relative error {rel:.3e}, max |diff| {mx:.3e}{}", a.len(),
        if a.len() != b.len() { format!(" (lengths {} vs {})", a.len(), b.len()) } else { String::new() });
    rel
}

/// `cortiq sculpt --check DIR`: every stage on the reference's own inputs
/// (`scripts/flito/ref_run.py` dumps), then the whole chain from the
/// prepared picture and the same start noise.
fn check(f: &cortiq_engine::flito::Flito, d: &Path) -> anyhow::Result<()> {
    use cortiq_engine::flito;
    let side = f.cfg.cond_px;
    let rgba = read_f32(d, "rgba.f32")?;
    ensure!(rgba.len() == side * side * 4, "rgba.f32: not a {side}² straight RGBA picture");
    let hw = side * side;
    let mut img = flito::Prepared { side, rgb: vec![0f32; 3 * hw], alpha: vec![0f32; hw] };
    for i in 0..hw {
        let a = rgba[i * 4 + 3];
        img.alpha[i] = a;
        for c in 0..3 {
            img.rgb[c * hw + i] = rgba[i * 4 + c] * a;
        }
    }
    if let Ok(b) = std::fs::read(d.join("input.png")) {
        let (px, w, h) = flito::decode_rgba(&b).map_err(anyhow::Error::msg)?;
        let p = flito::prepare_rgba(&px, w, h, side).map_err(anyhow::Error::msg)?;
        let mut ours = vec![0f32; hw * 4];
        for i in 0..hw {
            let a = p.alpha[i];
            for c in 0..3 {
                ours[i * 4 + c] = if a > 0.0 { p.rgb[c * hw + i] / a } else { 0.0 };
            }
            ours[i * 4 + 3] = a;
        }
        compare("prepare (straight rgba)", &ours, &rgba);
    }
    let t = std::time::Instant::now();
    let cond = f.cond_tokens(&img);
    compare(&format!("cond tokens ({:.1} s)", t.elapsed().as_secs_f64()), &cond, &read_f32(d, "cond.f32")?);
    let x0 = read_f32(d, "x0.f32")?;
    let rcond = read_f32(d, "cond.f32")?;
    let t = std::time::Instant::now();
    let x1 = f.dit_step(&x0, &rcond, f.cfg.t_eps, 1.0);
    let lat = f.unnormalize(&x1);
    let rlat = read_f32(d, "latent.f32")?;
    compare(&format!("latent ({:.1} s)", t.elapsed().as_secs_f64()), &lat, &rlat);
    let t = std::time::Instant::now();
    let ss = f.vox_decode(&rlat);
    let rss = read_f32(d, "ss.f32")?;
    compare(&format!("ss latent ({:.1} s)", t.elapsed().as_secs_f64()), &ss, &rss);
    let t = std::time::Instant::now();
    let (logits, s) = f.ss_decode(&rss);
    let rlog = read_f32(d, "logits.f32")?;
    compare(&format!("occupancy logits ({:.1} s)", t.elapsed().as_secs_f64()), &logits, &rlog);
    let ours = flito::occupied_cells(&logits, s);
    let theirs = flito::occupied_cells(&rlog, s);
    let a: std::collections::HashSet<[u32; 3]> = ours.iter().map(|p| p.map(f32::to_bits)).collect();
    let b: std::collections::HashSet<[u32; 3]> = theirs.iter().map(|p| p.map(f32::to_bits)).collect();
    let inter = a.intersection(&b).count();
    println!("cells: ours {}, reference {}, IoU {:.4}", a.len(), b.len(), inter as f64 / (a.len() + b.len() - inter).max(1) as f64);
    let rc = read_f32(d, "coords.f32")?;
    let cells: Vec<[f32; 3]> = rc.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    ensure!(cells == theirs, "coords.f32 differs from the cells of logits.f32 (order or frame)");
    let t = std::time::Instant::now();
    let (shape, color) = f.gs_decode(&cells, &rlat);
    let el = t.elapsed().as_secs_f64();
    let (rshape, rcolor) = (read_f32(d, "shape.f32")?, read_f32(d, "color.f32")?);
    compare(&format!("gaussian shape ({el:.1} s)"), &shape, &rshape);
    compare("gaussian colour", &color, &rcolor);
    // what a viewer sees: four views of ours against the reference's
    let ours = flito::decode_gaussians(&cells, &shape, &color);
    let theirs = flito::decode_gaussians(&cells, &rshape, &rcolor);
    let (va, vb) = (flito::render::orbit(&ours, 4, 512), flito::render::orbit(&theirs, 4, 512));
    let ps: Vec<String> = va.iter().zip(&vb).map(|(a, b)| format!("{:.1}", flito::render::psnr(a, b))).collect();
    println!("views (4 × 512², same cells): PSNR {} dB", ps.join(" / "));
    // the chain end to end
    let t = std::time::Instant::now();
    let r = f.sculpt(&img, &x0, true).map_err(anyhow::Error::msg)?;
    let tr = r.trace.as_ref().unwrap();
    compare(&format!("chain: latent ({:.1} s total)", t.elapsed().as_secs_f64()), &tr.latent, &rlat);
    let a: std::collections::HashSet<[u32; 3]> = r.cells.iter().map(|p| p.map(f32::to_bits)).collect();
    let inter = a.intersection(&b).count();
    println!("chain: cells {}, reference {}, IoU {:.4}", a.len(), b.len(), inter as f64 / (a.len() + b.len() - inter).max(1) as f64);
    let vc = flito::render::orbit(&r.gaussians, 4, 512);
    let ps: Vec<String> = vc.iter().zip(&vb).map(|(a, b)| format!("{:.1}", flito::render::psnr(a, b))).collect();
    println!("chain: views against the reference's: PSNR {} dB", ps.join(" / "));
    println!("{}", serde_json::to_string(&r.timings)?);
    Ok(())
}
