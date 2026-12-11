//! Ideogram 4.6 end to end on a tiny synthetic pipeline: a diffusers
//! `Ideogram46Pipeline` directory with the real tensor names and layouts
//! (a 2-layer DiT with two 256-wide heads, a 36-layer 64-wide Qwen3 text
//! model so all 13 taps exist, a 32-channel Flux2 VAE), packed by
//! `imagine-pack` at q8 and at the source dtypes, then run by `imagine`
//! for text to image and for an edit with snapback. Checks the files load,
//! the images have the asked size, a seed reproduces its bytes and another
//! seed does not.

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn cortiq(args: &[&str]) -> Output {
    cortiq_gpu(args, "0")
}

fn cortiq_gpu(args: &[&str], gpu: &str) -> Output {
    cortiq_gpu_env(args, gpu, &[])
}

fn cortiq_gpu_env(args: &[&str], gpu: &str, env: &[(&str, &str)]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_cortiq"))
        .args(args)
        .envs(env.iter().copied())
        .env("CMF_GPU", gpu)
        .env("CMF_IDEOGRAM_PROF", "1")
        .env("RUST_LOG", "warn")
        .output()
        .expect("spawn cortiq")
}

fn ok(out: &Output) -> String {
    assert!(
        out.status.success(),
        "cortiq failed\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vals(&mut self, n: usize, a: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * a).collect()
    }
}

type T = (String, Vec<usize>, Vec<f32>);

/// Tensors as BF16 (`bf16`) or F32.
fn write_safetensors(path: &Path, tensors: &[T], bf16: bool) {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, shape, vals) in tensors {
        assert_eq!(shape.iter().product::<usize>().max(1), vals.len(), "{name}");
        let start = data.len();
        for v in vals {
            if bf16 {
                let b = v.to_bits();
                let r = ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16;
                data.extend_from_slice(&r.to_le_bytes());
            } else {
                data.extend_from_slice(&v.to_le_bytes());
            }
        }
        let dt = if bf16 { "BF16" } else { "F32" };
        header.insert(
            name.clone(),
            json!({"dtype": dt, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut h = serde_json::to_vec(&Value::Object(header)).unwrap();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(data);
    std::fs::write(path, out).unwrap();
}

const HD: usize = 256;
const DIM: usize = 2 * HD; // two heads of 256, so a q/k norm shared by the heads is tested
const FFN: usize = 512;
const ADALN: usize = 64;
const LAYERS: usize = 2;
const TE_H: usize = 64;
const TE_LAYERS: usize = 36;
const TE_INTER: usize = 128;
const VOCAB: usize = 258;
const ZC: usize = 32;
const VC: usize = 32; // VAE width (GroupNorm 32 groups)

fn lin(t: &mut Vec<T>, r: &mut Rng, n: &str, o: usize, i: usize, bias: bool, a: f32) {
    t.push((format!("{n}.weight"), vec![o, i], r.vals(o * i, a)));
    if bias {
        t.push((format!("{n}.bias"), vec![o], r.vals(o, 0.02)));
    }
}

fn ones(t: &mut Vec<T>, n: &str, len: usize) {
    t.push((n.to_string(), vec![len], vec![1.0; len]));
}

fn dit_tensors(r: &mut Rng) -> Vec<T> {
    let mut t = Vec::new();
    let llm = TE_H * 13;
    lin(&mut t, r, "input_proj", DIM, 4 * ZC, true, 0.1);
    lin(&mut t, r, "ref_latent_proj", DIM, 16 * ZC, true, 0.05);
    ones(&mut t, "llm_cond_norm.weight", llm);
    lin(&mut t, r, "llm_cond_proj", DIM, llm, true, 0.03);
    lin(&mut t, r, "t_embedding.mlp_in", DIM, DIM, true, 0.05);
    lin(&mut t, r, "t_embedding.mlp_out", DIM, DIM, true, 0.05);
    lin(&mut t, r, "adaln_proj", ADALN, DIM, true, 0.05);
    t.push((
        "embed_image_indicator.weight".into(),
        vec![2, DIM],
        r.vals(2 * DIM, 0.02),
    ));
    t.push((
        "reference_latent_indicator.weight".into(),
        vec![2, DIM],
        r.vals(2 * DIM, 0.02),
    ));
    for l in 0..LAYERS {
        let p = format!("layers.{l}");
        for q in ["to_q", "to_k", "to_v", "to_out.0"] {
            lin(
                &mut t,
                r,
                &format!("{p}.attention.{q}"),
                DIM,
                DIM,
                false,
                0.06,
            );
        }
        t.push((
            format!("{p}.attention.norm_q.weight"),
            vec![HD],
            r.vals(HD, 0.2).iter().map(|v| 1.0 + v).collect(),
        ));
        t.push((
            format!("{p}.attention.norm_k.weight"),
            vec![HD],
            r.vals(HD, 0.2).iter().map(|v| 1.0 + v).collect(),
        ));
        lin(
            &mut t,
            r,
            &format!("{p}.feed_forward.w1"),
            FFN,
            DIM,
            false,
            0.06,
        );
        lin(
            &mut t,
            r,
            &format!("{p}.feed_forward.w3"),
            FFN,
            DIM,
            false,
            0.06,
        );
        lin(
            &mut t,
            r,
            &format!("{p}.feed_forward.w2"),
            DIM,
            FFN,
            false,
            0.04,
        );
        for n in [
            "attention_norm1",
            "attention_norm2",
            "ffn_norm1",
            "ffn_norm2",
        ] {
            ones(&mut t, &format!("{p}.{n}.weight"), DIM);
        }
        lin(
            &mut t,
            r,
            &format!("{p}.adaln_modulation"),
            4 * DIM,
            ADALN,
            true,
            0.05,
        );
    }
    lin(&mut t, r, "final_layer.linear", 4 * ZC, DIM, true, 0.05);
    lin(
        &mut t,
        r,
        "final_layer.adaln_modulation",
        DIM,
        ADALN,
        true,
        0.05,
    );
    t
}

fn te_tensors(r: &mut Rng) -> Vec<T> {
    let mut t = Vec::new();
    let (nh, nkv, hd) = (2usize, 1usize, 32usize);
    t.push((
        "language_model.embed_tokens.weight".into(),
        vec![VOCAB, TE_H],
        r.vals(VOCAB * TE_H, 0.5),
    ));
    for l in 0..TE_LAYERS {
        let p = format!("language_model.layers.{l}");
        ones(&mut t, &format!("{p}.input_layernorm.weight"), TE_H);
        ones(
            &mut t,
            &format!("{p}.post_attention_layernorm.weight"),
            TE_H,
        );
        lin(
            &mut t,
            r,
            &format!("{p}.self_attn.q_proj"),
            nh * hd,
            TE_H,
            false,
            0.1,
        );
        lin(
            &mut t,
            r,
            &format!("{p}.self_attn.k_proj"),
            nkv * hd,
            TE_H,
            false,
            0.1,
        );
        lin(
            &mut t,
            r,
            &format!("{p}.self_attn.v_proj"),
            nkv * hd,
            TE_H,
            false,
            0.1,
        );
        lin(
            &mut t,
            r,
            &format!("{p}.self_attn.o_proj"),
            TE_H,
            nh * hd,
            false,
            0.1,
        );
        ones(&mut t, &format!("{p}.self_attn.q_norm.weight"), hd);
        ones(&mut t, &format!("{p}.self_attn.k_norm.weight"), hd);
        lin(
            &mut t,
            r,
            &format!("{p}.mlp.gate_proj"),
            TE_INTER,
            TE_H,
            false,
            0.1,
        );
        lin(
            &mut t,
            r,
            &format!("{p}.mlp.up_proj"),
            TE_INTER,
            TE_H,
            false,
            0.1,
        );
        lin(
            &mut t,
            r,
            &format!("{p}.mlp.down_proj"),
            TE_H,
            TE_INTER,
            false,
            0.1,
        );
    }
    ones(&mut t, "language_model.norm.weight", TE_H);
    // the vision tower the packer must skip
    lin(&mut t, r, "visual.patch_embed.proj", 8, 8, true, 0.1);
    t
}

fn conv(t: &mut Vec<T>, r: &mut Rng, n: &str, o: usize, i: usize, k: usize) {
    let a = 1.0 / ((i * k * k) as f32).sqrt();
    t.push((
        format!("{n}.weight"),
        vec![o, i, k, k],
        r.vals(o * i * k * k, a),
    ));
    t.push((format!("{n}.bias"), vec![o], r.vals(o, 0.02)));
}

fn gnorm(t: &mut Vec<T>, n: &str, c: usize) {
    t.push((format!("{n}.weight"), vec![c], vec![1.0; c]));
    t.push((format!("{n}.bias"), vec![c], vec![0.0; c]));
}

fn resnet(t: &mut Vec<T>, r: &mut Rng, n: &str, c: usize) {
    gnorm(t, &format!("{n}.norm1"), c);
    conv(t, r, &format!("{n}.conv1"), c, c, 3);
    gnorm(t, &format!("{n}.norm2"), c);
    conv(t, r, &format!("{n}.conv2"), c, c, 3);
}

fn mid(t: &mut Vec<T>, r: &mut Rng, n: &str, c: usize) {
    resnet(t, r, &format!("{n}.resnets.0"), c);
    resnet(t, r, &format!("{n}.resnets.1"), c);
    let a = format!("{n}.attentions.0");
    gnorm(t, &format!("{a}.group_norm"), c);
    for q in ["to_q", "to_k", "to_v", "to_out.0"] {
        lin(t, r, &format!("{a}.{q}"), c, c, true, 0.1);
    }
}

fn vae_tensors(r: &mut Rng) -> Vec<T> {
    let mut t = Vec::new();
    conv(&mut t, r, "encoder.conv_in", VC, 3, 3);
    for b in 0..4 {
        resnet(&mut t, r, &format!("encoder.down_blocks.{b}.resnets.0"), VC);
        if b < 3 {
            conv(
                &mut t,
                r,
                &format!("encoder.down_blocks.{b}.downsamplers.0.conv"),
                VC,
                VC,
                3,
            );
        }
    }
    mid(&mut t, r, "encoder.mid_block", VC);
    gnorm(&mut t, "encoder.conv_norm_out", VC);
    conv(&mut t, r, "encoder.conv_out", 2 * ZC, VC, 3);
    conv(&mut t, r, "quant_conv", 2 * ZC, 2 * ZC, 1);
    conv(&mut t, r, "post_quant_conv", ZC, ZC, 1);
    conv(&mut t, r, "decoder.conv_in", VC, ZC, 3);
    mid(&mut t, r, "decoder.mid_block", VC);
    for b in 0..4 {
        for j in 0..2 {
            resnet(&mut t, r, &format!("decoder.up_blocks.{b}.resnets.{j}"), VC);
        }
        if b < 3 {
            conv(
                &mut t,
                r,
                &format!("decoder.up_blocks.{b}.upsamplers.0.conv"),
                VC,
                VC,
                3,
            );
        }
    }
    gnorm(&mut t, "decoder.conv_norm_out", VC);
    conv(&mut t, r, "decoder.conv_out", 3, VC, 3);
    t.push(("bn.running_mean".into(), vec![4 * ZC], r.vals(4 * ZC, 0.1)));
    t.push((
        "bn.running_var".into(),
        vec![4 * ZC],
        r.vals(4 * ZC, 0.2).iter().map(|v| 1.0 + v).collect(),
    ));
    t.push(("bn.num_batches_tracked".into(), vec![], vec![0.0]));
    t
}

fn tokenizer_json() -> Vec<u8> {
    let vocab: serde_json::Map<String, Value> = (0..256u32)
        .map(|b| (format!("<0x{b:02X}>"), json!(b)))
        .collect();
    serde_json::to_vec(&json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 256, "content": "<|im_start|>", "special": true},
            {"id": 257, "content": "<|im_end|>", "special": true},
        ],
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }))
    .unwrap()
}

/// The synthetic pipeline directory (written once per test).
fn pipeline_dir(tag: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "cortiq-ideogram46-synth-{tag}-{}",
        std::process::id()
    ));
    if root.join("model_index.json").exists() {
        return root;
    }
    for d in ["transformer", "text_encoder", "vae", "tokenizer"] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    let w = |rel: &str, v: Value| {
        std::fs::write(root.join(rel), serde_json::to_vec_pretty(&v).unwrap()).unwrap()
    };
    w(
        "model_index.json",
        json!({"_class_name": "Ideogram46Pipeline"}),
    );
    w(
        "transformer/config.json",
        json!({"_class_name": "Ideogram46Transformer2DModel", "adaln_dim": ADALN, "attention_head_dim": HD,
               "in_channels": 4 * ZC, "intermediate_size": FFN, "llm_features_dim": TE_H * 13,
               "mrope_section": [24, 20, 20], "norm_eps": 1e-5, "num_attention_heads": DIM / HD, "num_layers": LAYERS,
               "ref_in_channels": 16 * ZC, "rope_theta": 5000000}),
    );
    w(
        "text_encoder/config.json",
        json!({"model_type": "qwen3_vl", "text_config": {
            "head_dim": 32, "hidden_act": "silu", "hidden_size": TE_H, "intermediate_size": TE_INTER,
            "max_position_embeddings": 4096, "num_attention_heads": 2, "num_hidden_layers": TE_LAYERS,
            "num_key_value_heads": 1, "rms_norm_eps": 1e-6, "vocab_size": VOCAB,
            "rope_parameters": {"mrope_interleaved": true, "mrope_section": [24, 20, 20], "rope_theta": 5000000,
                                "rope_type": "default"}}}),
    );
    w(
        "vae/config.json",
        json!({"_class_name": "AutoencoderKLFlux2", "batch_norm_eps": 1e-4, "block_out_channels": [VC, VC, VC, VC],
               "in_channels": 3, "latent_channels": ZC, "layers_per_block": 1, "norm_num_groups": 32,
               "out_channels": 3, "patch_size": [2, 2], "use_post_quant_conv": true, "use_quant_conv": true}),
    );
    std::fs::write(root.join("tokenizer/tokenizer.json"), tokenizer_json()).unwrap();
    let mut r = Rng(0x1de0_6a46_0000_0001);
    write_safetensors(
        &root.join("transformer/diffusion_pytorch_model.safetensors"),
        &dit_tensors(&mut r),
        true,
    );
    write_safetensors(
        &root.join("text_encoder/model.safetensors"),
        &te_tensors(&mut r),
        true,
    );
    write_safetensors(
        &root.join("vae/diffusion_pytorch_model.safetensors"),
        &vae_tensors(&mut r),
        false,
    );
    root
}

fn png_size(p: &Path) -> (u32, u32) {
    let b = std::fs::read(p).unwrap();
    assert_eq!(&b[1..4], b"PNG", "{} is not a PNG", p.display());
    (
        u32::from_be_bytes(b[16..20].try_into().unwrap()),
        u32::from_be_bytes(b[20..24].try_into().unwrap()),
    )
}

/// A 256x256 PNG reference (a gradient) written with the engine's own encoder.
fn reference_png(dir: &Path) -> PathBuf {
    let p = dir.join("ref.png");
    let (w, h) = (256u32, 256u32);
    let mut px = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            px.extend_from_slice(&[x as u8, y as u8, ((x + y) / 2) as u8]);
        }
    }
    let frame = cortiq_engine::media::RgbFrame::new(w as usize, h as usize, px).unwrap();
    cortiq_engine::media::save_png(&p, &frame).unwrap();
    p
}

#[test]
fn ideogram_pack_and_generate_end_to_end() {
    let root = pipeline_dir("e2e");
    let dir = root.join("out");
    std::fs::create_dir_all(&dir).unwrap();
    let rs = root.to_str().unwrap();
    for (codec, name) in [("q8", "q8.cmf"), ("raw", "raw.cmf"), ("f16", "f16.cmf")] {
        let cmf = dir.join(name);
        let cs = cmf.to_str().unwrap();
        let s = ok(&cortiq(&[
            "imagine-pack",
            rs,
            "--quant",
            codec,
            "--te-quant",
            codec,
            "--out",
            cs,
        ]));
        assert!(s.contains("sha256"), "{s}");
        let run = |out: &str, seed: &str, extra: &[&str]| {
            let o = dir.join(out);
            let mut a = vec![
                "imagine",
                cs,
                "--prompt",
                "a red fox",
                "--steps",
                "2",
                "--seed",
                seed,
                "--out",
            ];
            a.push(o.to_str().unwrap());
            a.extend_from_slice(extra);
            ok(&cortiq(&a));
            o
        };
        let a = run(
            &format!("{codec}_a.png"),
            "7",
            &["--height", "256", "--width", "320"],
        );
        assert_eq!(png_size(&a), (320, 256));
        let b = run(
            &format!("{codec}_b.png"),
            "7",
            &["--height", "256", "--width", "320"],
        );
        assert_eq!(
            std::fs::read(&a).unwrap(),
            std::fs::read(&b).unwrap(),
            "{codec}: a seed must reproduce its image"
        );
        let c = run(
            &format!("{codec}_c.png"),
            "8",
            &["--height", "256", "--width", "320"],
        );
        assert_ne!(
            std::fs::read(&a).unwrap(),
            std::fs::read(&c).unwrap(),
            "{codec}: another seed, another image"
        );
        // an edit: the output takes the reference's size, snapback on and off
        let rf = reference_png(&dir);
        let e = run(
            &format!("{codec}_edit.png"),
            "7",
            &["--image", rf.to_str().unwrap()],
        );
        assert_eq!(png_size(&e), (256, 256));
        let en = run(
            &format!("{codec}_edit_raw.png"),
            "7",
            &["--image", rf.to_str().unwrap(), "--no-snapback"],
        );
        assert_eq!(png_size(&en), (256, 256));
    }
    // flags that do not apply are refused, not ignored
    let cmf = dir.join("q8.cmf");
    let bad = cortiq(&[
        "imagine",
        cmf.to_str().unwrap(),
        "--prompt",
        "x",
        "--cfg",
        "4",
        "--out",
        "/dev/null",
    ]);
    assert!(!bad.status.success());
    // CMF_IDEOGRAM_KEEP=1 leaves the synthetic pipeline and its packs for manual runs
    if std::env::var_os("CMF_IDEOGRAM_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&root);
    } else {
        eprintln!("kept {}", root.display());
    }
}

/// The DiT blocks on this machine's GPU backend (q4tp: Metal, wgpu and CUDA
/// all read it; CUDA and wgpu also q8_2f and f16) against the host path, on the same
/// seed. Needs a device:
/// `cargo test -p cortiq-cli --test ideogram_cli -- --ignored`
/// (`CMF_IDEOGRAM_TEST_GPU=cuda` / `wgpu` for those backends; wgpu on
/// unified memory also needs `CMF_DIT_FUSED=1`).
#[test]
#[ignore]
fn ideogram_device_blocks_match_the_host() {
    let root = pipeline_dir("dev");
    let dir = root.join("out");
    std::fs::create_dir_all(&dir).unwrap();
    // CMF_IDEOGRAM_TEST_GPU picks the backend: 1 (the default one), wgpu, cuda
    let gpu = std::env::var("CMF_IDEOGRAM_TEST_GPU").unwrap_or_else(|_| "1".into());
    // (name, --quant, --dit-keep, CMF_GPU_VRAM_MB): "mix" holds w1/w3 at f16 and the rest at q8_2f, one codec per
    // weight; "f16_stream" runs under a ceiling no weight fits, so every weight streams through the slot
    let codecs: &[(&str, &str, &str, &str)] = if gpu == "cuda" {
        &[
            ("q4tp", "q4tp", "none", ""),
            ("q8", "q8", "none", ""),
            ("f16", "f16", "none", ""),
            ("mix", "f16", "to_q,to_k,to_v,to_out,w2", ""),
            ("f16_stream", "f16", "none", "1"),
        ]
    } else if gpu == "wgpu" {
        &[
            ("q4tp", "q4tp", "none", ""),
            ("q8", "q8", "none", ""),
            ("f16", "f16", "none", ""),
            ("mix", "f16", "to_q,to_k,to_v,to_out,w2", ""),
        ]
    } else {
        &[("q4tp", "q4tp", "none", "")]
    };
    for &(codec, quant, keep, vram) in codecs {
        let cmf = dir.join(format!("{codec}.cmf"));
        let cs = cmf.to_str().unwrap();
        ok(&cortiq(&[
            "imagine-pack",
            root.to_str().unwrap(),
            "--quant",
            quant,
            "--dit-keep",
            keep,
            "--te-quant",
            "q8",
            "--out",
            cs,
        ]));
        let run = |gpu: &str| {
            let o = dir.join(format!("{codec}_gpu{gpu}.png"));
            let env: Vec<(&str, &str)> = if vram.is_empty() || gpu == "0" {
                Vec::new()
            } else {
                vec![("CMF_GPU_VRAM_MB", vram)]
            };
            let out = cortiq_gpu_env(
                &[
                    "imagine",
                    cs,
                    "--prompt",
                    "a red fox",
                    "--steps",
                    "4",
                    "--seed",
                    "3",
                    "--height",
                    "256",
                    "--width",
                    "256",
                    "--out",
                    o.to_str().unwrap(),
                ],
                gpu,
                &env,
            );
            ok(&out);
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            let on = err
                .lines()
                .find(|l| l.contains("dit blocks on"))
                .unwrap_or("")
                .to_string();
            eprintln!("{codec} CMF_GPU={gpu}: {on}");
            if gpu != "0" {
                assert!(
                    !on.ends_with("on cpu") && !err.contains("device declined"),
                    "the device did not run the blocks:\n{err}"
                );
            }
            cortiq_engine::media::read_rgb(&o).unwrap().data
        };
        let (host, dev) = (run("0"), run(&gpu));
        let mse = host
            .iter()
            .zip(&dev)
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum::<f64>()
            / host.len() as f64;
        let psnr = if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0f64 * 255.0 / mse).log10()
        };
        eprintln!("{codec} device vs host: PSNR {psnr:.2} dB");
        assert!(psnr > 30.0, "{codec} device vs host PSNR {psnr:.2} dB");
    }
    let _ = std::fs::remove_dir_all(&root);
}
