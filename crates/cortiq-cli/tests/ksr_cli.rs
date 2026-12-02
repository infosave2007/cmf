//! `cortiq upscale-pack` on a tiny Kandinsky ImageSR release: the container
//! loads, and the transformer's forward keeps the reference's arithmetic where
//! it can be written by hand (closed gates leave the embedder, the empty
//! prompt's bias and the output layer).

use cortiq_engine::ksr::{KsrDit, RMS_EPS};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

const DIM: usize = 512;
const INNER: usize = 128;
const FF: usize = 64;
const N_T: usize = 2;

/// A deterministic value stream in about ±0.5.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32 - 0.5
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let mut head = serde_json::Map::new();
    let mut at = 0usize;
    for (n, shape, v) in tensors {
        assert_eq!(shape.iter().product::<usize>(), v.len(), "{n}");
        head.insert(n.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [at, at + v.len() * 4]}));
        at += v.len() * 4;
    }
    let h = serde_json::to_vec(&head).unwrap();
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    for (_, _, v) in tensors {
        out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    }
    std::fs::write(path, out).unwrap();
}

/// The transformer of two blocks; `gates`: whether the gates are open.
fn release(dir: &Path, gates: bool) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let mut r = Rng(7);
    let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut put = |n: &str, s: &[usize], v: Vec<f32>| t.push((n.to_string(), s.to_vec(), v));
    put("time_embed_table", &[N_T, 8], r.vec(N_T * 8, 1.0));
    put("visual_embeddings.in_layer.weight", &[DIM, 64], r.vec(DIM * 64, 0.2));
    put("visual_embeddings.in_layer.bias", &[DIM], r.vec(DIM, 0.2));
    put("out_layer.modulation.out_layer.weight", &[2 * DIM, 8], r.vec(2 * DIM * 8, 0.2));
    put("out_layer.modulation.out_layer.bias", &[2 * DIM], r.vec(2 * DIM, 0.2));
    put("out_layer.out_layer.weight", &[64, DIM], r.vec(64 * DIM, 0.1));
    put("out_layer.out_layer.bias", &[64], r.vec(64, 0.1));
    for b in 0..2 {
        let p = format!("visual_transformer_blocks.{b}");
        let mut table = r.vec(N_T * 6 * DIM, 0.4);
        if !gates {
            for row in table.chunks_mut(6 * DIM) {
                row[2 * DIM..3 * DIM].fill(0.0);
                row[5 * DIM..].fill(0.0);
            }
        }
        put(&format!("{p}.visual_modulation_table"), &[N_T, 6 * DIM], table);
        put(&format!("{p}.xattn_bias_table"), &[N_T, DIM], r.vec(N_T * DIM, 0.2));
        for n in ["to_query", "to_key", "to_value"] {
            put(&format!("{p}.self_attention.{n}.weight"), &[INNER, DIM], r.vec(INNER * DIM, 0.1));
            put(&format!("{p}.self_attention.{n}.bias"), &[INNER], r.vec(INNER, 0.1));
        }
        put(&format!("{p}.self_attention.out_layer.weight"), &[DIM, INNER], r.vec(DIM * INNER, 0.1));
        put(&format!("{p}.self_attention.out_layer.bias"), &[DIM], r.vec(DIM, 0.1));
        for n in ["query_norm", "key_norm"] {
            put(&format!("{p}.self_attention.{n}.weight"), &[128], r.vec(128, 0.5).iter().map(|v| 1.0 + v).collect());
        }
        put(&format!("{p}.feed_forward.in_layer.weight"), &[FF, DIM], r.vec(FF * DIM, 0.1));
        put(&format!("{p}.feed_forward.out_layer.weight"), &[DIM, FF], r.vec(DIM * FF, 0.1));
    }
    std::fs::create_dir_all(dir.join("vae")).unwrap();
    let cfg = serde_json::json!({
        "_class_name": "KandinskyImageSRBakedTransformer3DModel", "axes_dims": [32, 48, 48], "baked_timesteps": [0.15, 0.244],
        "baked_visual_modulation": true, "ff_dim": FF, "in_visual_dim": 16, "model_dim": DIM, "num_visual_blocks": 2,
        "out_visual_dim": 16, "patch_size": [1, 2, 2], "time_dim": 8, "attention_heads": 1,
    });
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    safetensors(&dir.join("model.safetensors"), &t);
    std::fs::write(dir.join("vae/config.json"), r#"{"latent_channels": 16, "norm_num_groups": 32}"#).unwrap();
    safetensors(
        &dir.join("vae/diffusion_pytorch_model.safetensors"),
        &[("encoder.conv_in.bias".into(), vec![4], vec![0.0; 4])],
    );
    t
}

fn pack(dir: &Path, quant: &str) -> Arc<cortiq_core::CmfModel> {
    let out = dir.join(format!("{quant}.cmf"));
    let s = Command::new(env!("CARGO_BIN_EXE_cortiq"))
        .args(["upscale-pack", dir.to_str().unwrap(), "--quant", quant, "--out", out.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(s.status.success(), "{}", String::from_utf8_lossy(&s.stderr));
    Arc::new(cortiq_core::CmfModel::open(&out).unwrap())
}

#[test]
fn a_packed_transformer_keeps_the_reference_arithmetic() {
    let tmp = std::env::temp_dir().join(format!("cortiq-ksr-{}", std::process::id()));
    let dir = tmp.join("closed");
    std::fs::create_dir_all(&dir).unwrap();
    let src = release(&dir, false);
    let get = |n: &str| &src.iter().find(|t| t.0 == n).unwrap_or_else(|| panic!("{n}")).2;
    let model = pack(&dir, "f16");
    assert!(cortiq_engine::ksr::is_ksr(&model));
    let dit = KsrDit::from_cmf(&model, None).unwrap();
    assert_eq!((dit.dim, dit.inner, dit.ff), (DIM, INNER, FF));
    let ti = dit.t_index(0.244).unwrap();
    assert_eq!(ti, 1);
    let rope = dit.rope(2, 2);
    let mods = dit.mods(ti);
    let tok = Rng(3).vec(4 * 64, 2.0);
    let y = dit.forward_tokens(&tok, &mods, &rope);

    // closed gates: x = embed(tok) + the two cross-attention biases, then the
    // modulated output layer
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let te = &get("time_embed_table")[8..16];
    let modl = |i: usize| -> f32 {
        get("out_layer.modulation.out_layer.weight")[i * 8..(i + 1) * 8].iter().zip(te).map(|(w, &t)| w * silu(t)).sum::<f32>()
            + get("out_layer.modulation.out_layer.bias")[i]
    };
    for r in 0..4 {
        let x: Vec<f32> = (0..DIM)
            .map(|i| {
                let w = &get("visual_embeddings.in_layer.weight")[i * 64..(i + 1) * 64];
                w.iter().zip(&tok[r * 64..]).map(|(a, b)| a * b).sum::<f32>()
                    + get("visual_embeddings.in_layer.bias")[i]
                    + (0..2).map(|b| get(&format!("visual_transformer_blocks.{b}.xattn_bias_table"))[ti * DIM + i]).sum::<f32>()
            })
            .collect();
        let mean = x.iter().sum::<f32>() / DIM as f32;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / DIM as f32;
        let n: Vec<f32> = x.iter().enumerate().map(|(i, v)| (v - mean) / (var + 1e-5).sqrt() * (1.0 + modl(DIM + i)) + modl(i)).collect();
        for o in 0..64 {
            let w = &get("out_layer.out_layer.weight")[o * DIM..(o + 1) * DIM];
            let want = w.iter().zip(&n).map(|(a, b)| a * b).sum::<f32>() + get("out_layer.out_layer.bias")[o];
            let got = y[r * 64 + o];
            assert!((got - want).abs() < 2e-2 * want.abs().max(1.0), "token {r} output {o}: {got} against {want}");
        }
    }
    let _ = RMS_EPS;

    // open gates: eight-bit projections stay close to the half-precision ones
    let dir = tmp.join("open");
    std::fs::create_dir_all(&dir).unwrap();
    release(&dir, true);
    let run = |q: &str| {
        let d = KsrDit::from_cmf(&pack(&dir, q), None).unwrap();
        d.forward_tokens(&tok, &d.mods(ti), &d.rope(2, 2))
    };
    let (f16, q8) = (run("f16"), run("q8"));
    let e: f32 = f16.iter().zip(&q8).map(|(a, b)| (a - b) * (a - b)).sum();
    let n: f32 = f16.iter().map(|a| a * a).sum();
    assert!((e / n).sqrt() < 2e-2, "q8 against f16: {}", (e / n).sqrt());
    assert!(f16 != y, "the open gates change the output");
    std::fs::remove_dir_all(&tmp).ok();
}
