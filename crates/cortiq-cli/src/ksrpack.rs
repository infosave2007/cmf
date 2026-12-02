//! Pack Kandinsky ImageSR 2.0 (the pruned 2.7B, or the official release) with
//! FLUX.1's autoencoder into ONE .cmf that `cortiq upscale` runs.
//!
//! Layout: `dit.*` the transformer under its own names, the block projections
//! (attention and feed-forward) at `--quant`, everything else at the source
//! precision; `vae.*` encoder and decoder (diffusers names) at the source
//! precision; `dit.config_json`, `vae.config_json`.

use crate::zimagepack::{Codec, StTensor, codec_name, encode, sha256_file, st_header};
use crate::gguf;
use anyhow::{Context, anyhow, ensure};
use cortiq_core::format::{CmfHeader, CmfStreamWriter};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use std::path::{Path, PathBuf};

fn is_block_projection(name: &str) -> bool {
    name.starts_with("visual_transformer_blocks.")
        && name.ends_with(".weight")
        && (name.contains(".to_query.") || name.contains(".to_key.") || name.contains(".to_value.") || name.contains(".out_layer.") || name.contains(".in_layer."))
}

/// The transformer's directory (config.json and one full-precision weight
/// file) inside `src`, the file, and its configuration.
fn transformer(src: &Path) -> anyhow::Result<(PathBuf, serde_json::Value)> {
    let dir = if src.join("transformer/config.json").exists() { src.join("transformer") } else { src.to_path_buf() };
    let cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).with_context(|| format!("{}/config.json", dir.display()))?)?;
    ensure!(
        cfg["_class_name"] == "KandinskyImageSRBakedTransformer3DModel",
        "{}: not a Kandinsky ImageSR transformer",
        dir.display()
    );
    ensure!(cfg["baked_visual_modulation"] == true, "only the release with baked modulation (28 Nov 2026) is packed");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|f| f.extension().is_some_and(|x| x == "safetensors") && !f.to_string_lossy().contains("int8"))
        .collect();
    files.sort();
    match files.len() {
        1 => Ok((files.remove(0), cfg)),
        n => Err(anyhow!("{}: {n} full-precision weight files, expected one", dir.display())),
    }
}

pub(crate) fn pack(src: &Path, vae: Option<&Path>, quant: &str, out: &str) -> anyhow::Result<()> {
    let t_all = std::time::Instant::now();
    let codec = crate::zimagepack::parse_codec(quant)?;
    let (file, cfg) = transformer(src)?;
    let vae_dir = vae.map(Path::to_path_buf).unwrap_or_else(|| src.join("vae"));
    let vae_cfg = std::fs::read(vae_dir.join("config.json"))
        .with_context(|| format!("{}/config.json (pass --vae: a diffusers FLUX.1 `vae` directory)", vae_dir.display()))?;
    let vae_file = vae_dir.join("diffusion_pytorch_model.safetensors");
    let files: Vec<(PathBuf, Vec<StTensor>, usize)> = [file, vae_file]
        .into_iter()
        .map(|f| st_header(&f).map(|(ts, n)| (f, ts, n)))
        .collect::<anyhow::Result<_>>()?;
    let sha: Vec<String> = std::thread::scope(|s| {
        let hs: Vec<_> = files.iter().map(|f| s.spawn(|| sha256_file(&f.0))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect::<anyhow::Result<_>>()
    })?;
    let mut items: Vec<(String, usize, usize, Codec)> = Vec::new();
    for (ti, t) in files[0].1.iter().enumerate() {
        let c = if t.shape.len() == 2 && is_block_projection(&t.name) { codec } else { Codec::Raw };
        items.push((format!("dit.{}", t.name), 0, ti, c));
    }
    for (ti, t) in files[1].1.iter().enumerate() {
        items.push((format!("vae.{}", t.name), 1, ti, Codec::Raw));
    }
    let extras = [("dit.config_json", serde_json::to_vec_pretty(&cfg)?), ("vae.config_json", vae_cfg)];
    let out_path = PathBuf::from(out);
    let temp = gguf::qwen_image_temp_path(&out_path)?;
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(16);
    let result = (|| -> anyhow::Result<()> {
        let maps: Vec<memmap2::Mmap> = files
            .iter()
            .map(|(p, _, _)| -> anyhow::Result<memmap2::Mmap> {
                // SAFETY: a read-only map of a file this process does not change.
                Ok(unsafe { memmap2::Mmap::map(&std::fs::File::open(p)?)? })
            })
            .collect::<anyhow::Result<_>>()?;
        let mut w = CmfStreamWriter::new(&temp, CmfStreamWriter::head_reserve_for(items.len() + extras.len(), 64))?;
        for (n, b) in &extras {
            w.push(n, TensorDtype::U8, &[b.len()], b)?;
        }
        for chunk in items.chunks(threads) {
            let enc: Vec<anyhow::Result<(TensorDtype, Vec<u8>)>> = std::thread::scope(|s| {
                let hs: Vec<_> = chunk
                    .iter()
                    .map(|(_, f, t, c)| {
                        let t = &files[*f].1[*t];
                        let raw = &maps[*f][t.range.clone()];
                        s.spawn(move || encode(t, raw, *c))
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for ((name, f, t, _), e) in chunk.iter().zip(enc) {
                let (dt, bytes) = e.with_context(|| name.clone())?;
                w.push(name, dt, &files[*f].1[*t].shape, &bytes)?;
            }
        }
        let arch: ModelArch = serde_json::from_value(serde_json::json!({
            "arch_name": cortiq_engine::ksr::ARCH_NAME,
            "hidden_size": cfg["model_dim"], "intermediate_size": cfg["ff_dim"],
            "num_layers": cfg["num_visual_blocks"], "num_attention_heads": cfg["attention_heads"].as_u64().unwrap_or(20),
            "num_kv_heads": cfg["attention_heads"].as_u64().unwrap_or(20), "head_dim": 128, "vocab_size": 0,
            "layer_types": vec!["FullAttention"; cfg["num_visual_blocks"].as_u64().unwrap_or(0) as usize],
            "rms_norm_eps": 1e-5, "max_position_embeddings": 4096,
            "linear_conv_kernel_dim": 0, "linear_num_key_heads": 0, "linear_num_value_heads": 0,
        }))?;
        let header = CmfHeader {
            format: "cmf".into(),
            version: cortiq_core::CMF_VERSION,
            arch,
            quant_type: match codec {
                Codec::Q(q) => gguf::quant_type_for(q),
                _ => QuantType::F16,
            },
            provenance: Some(serde_json::json!({
                "tool": "cortiq upscale-pack", "pipeline": "kandinsky-imagesr-2.0",
                "components": {"dit": "KandinskyImageSRBakedTransformer3DModel", "vae": "FLUX.1 AutoencoderKL"},
                "dit_codec": codec_name(codec),
                "source_sha256": {"transformer": sha[0], "vae": sha[1]},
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
    println!(
        "{out}: {} tensors ({} transformer at {}, {} autoencoder), {:.3} GB, {:.0}s",
        items.len() + extras.len(),
        files[0].1.len(),
        codec_name(codec),
        files[1].1.len(),
        std::fs::metadata(&out_path)?.len() as f64 / 1e9,
        t_all.elapsed().as_secs_f64()
    );
    Ok(())
}

/// `cortiq upscale`.
pub(crate) struct UpscaleArgs {
    pub model: String,
    pub input: Vec<String>,
    pub output: String,
    pub scale: usize,
    pub creativity: usize,
    pub overlap: f32,
    pub timings: bool,
}

pub(crate) fn upscale(a: UpscaleArgs) -> anyhow::Result<()> {
    let model = std::sync::Arc::new(cortiq_core::CmfModel::open(&a.model).map_err(|e| anyhow!("{}: {e}", a.model))?);
    ensure!(cortiq_engine::ksr::is_ksr(&model), "{}: not an image upscaler (pack one with `cortiq upscale-pack`)", a.model);
    ensure!(!a.input.is_empty(), "pass --input PICTURE (or several)");
    let t0 = std::time::Instant::now();
    let mut up = cortiq_engine::ksr::Upscaler::from_cmf(&model, cortiq_engine::pool::Pool::from_env()).map_err(anyhow::Error::msg)?;
    let load = t0.elapsed().as_secs_f64();
    let p = cortiq_engine::ksr::UpscaleParams { scale: a.scale, creativity: a.creativity, overlap: a.overlap };
    let device = if cortiq_engine::gpu::enabled_here() { cortiq_engine::gpu::backend_name() } else { "cpu".into() };
    if a.input.len() > 1 {
        std::fs::create_dir_all(&a.output).with_context(|| a.output.clone())?;
    }
    for (i, input) in a.input.iter().enumerate() {
        let out_path = match a.input.len() {
            1 => PathBuf::from(&a.output),
            _ => {
                let stem = Path::new(input).file_stem().and_then(|s| s.to_str()).unwrap_or("picture");
                Path::new(&a.output).join(format!("{stem}_x{}.png", a.scale))
            }
        };
        let img = cortiq_engine::media::read_rgb(Path::new(input)).map_err(anyhow::Error::msg)?;
        let (out, tm) = up
            .run(&img.data, img.height, img.width, &p, &mut |d, n| eprint!("\rupscale: tile {d}/{n}"))
            .map_err(anyhow::Error::msg)?;
        eprintln!();
        let (h, w) = (img.height * a.scale, img.width * a.scale);
        let t0 = std::time::Instant::now();
        let frame = cortiq_engine::media::RgbFrame::new(w, h, out).map_err(anyhow::Error::msg)?;
        cortiq_engine::media::save_png(&out_path, &frame).map_err(anyhow::Error::msg)?;
        println!("{}: {}x{} -> {w}x{h}, {} tiles in {:.2} s ({device})", out_path.display(), img.width, img.height, tm.tiles, tm.total);
        if a.timings {
            println!(
                "{}",
                serde_json::json!({"device": device, "pass": i, "tiles": tm.tiles, "load_s": load, "resize_s": tm.resize,
                    "encode_s": tm.encode, "step_s": tm.step, "decode_s": tm.decode, "blend_s": tm.blend, "total_s": tm.total,
                    "save_s": t0.elapsed().as_secs_f64()})
            );
        }
    }
    Ok(())
}

/// `cortiq upscale --check DIR`: one tile's stages against the reference's
/// dumps (`scripts/ksr/ref_run.py --dump`): the input `up.f32`, the latent
/// `z.f32`, the velocity `v.f32`, the corrected latent `zc.f32` and the
/// decoded picture `px.f32`.
pub(crate) fn check(model: &str, dir: &str) -> anyhow::Result<()> {
    let m = std::sync::Arc::new(cortiq_core::CmfModel::open(model).map_err(|e| anyhow!("{model}: {e}"))?);
    let mut up = cortiq_engine::ksr::Upscaler::from_cmf(&m, cortiq_engine::pool::Pool::from_env()).map_err(anyhow::Error::msg)?;
    let d = Path::new(dir);
    let read = |n: &str| -> anyhow::Result<Vec<f32>> {
        let b = std::fs::read(d.join(n)).with_context(|| n.to_string())?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    };
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("meta.json"))?)?;
    let t = meta["t"].as_f64().context("t")? as f32;
    let report = |name: &str, a: &[f32], b: &[f32], s: f64| {
        let (mut e, mut n, mut mx) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            let d = (*x as f64 - *y as f64).abs();
            e += d * d;
            n += (*y as f64) * (*y as f64);
            mx = mx.max(d);
        }
        println!(
            "{name}: rel {:.3e}, max {mx:.3e}, psnr(1.0) {:.2} dB, {s:.3} s",
            (e / n).sqrt(),
            -10.0 * (e / a.len() as f64).max(1e-30).log10()
        );
    };
    let keep = |n: &str, v: &[f32]| {
        if let Ok(d) = std::env::var("CMF_KSR_DUMP") {
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            let _ = std::fs::write(Path::new(&d).join(n), b);
        }
    };
    let (px_in, z_ref, v_ref, zc_ref, px_ref) = (read("up.f32")?, read("z.f32")?, read("v.f32")?, read("zc.f32")?, read("px.f32")?);
    for pass in 0..2 {
        if pass == 1 {
            println!("-- warm");
        }
        let t0 = std::time::Instant::now();
        let z = up.encode(&px_in);
        keep("z.f32", &z);
        report("encode", &z, &z_ref, t0.elapsed().as_secs_f64());
        let t0 = std::time::Instant::now();
        let v = up.velocity(&z_ref, t).map_err(anyhow::Error::msg)?;
        keep("v.f32", &v);
        report("velocity", &v, &v_ref, t0.elapsed().as_secs_f64());
        let t0 = std::time::Instant::now();
        let px = up.decode(&zc_ref);
        // the reference's picture is [1][h][w][3]
        let n = px.len() / 3;
        let hwc: Vec<f32> = (0..n * 3).map(|i| px[(i % 3) * n + i / 3]).collect();
        report("decode", &hwc, &px_ref, t0.elapsed().as_secs_f64());
    }
    Ok(())
}
