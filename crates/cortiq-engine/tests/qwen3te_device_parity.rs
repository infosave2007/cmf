//! The device's prompt-encoder chain (`gpu::te_chain`) over a stack of mixed
//! codecs — int8 with a column field, int8 rows, f16 and the bf16 matrix an
//! 8-bit encoder keeps at the source dtype — against the host's f32 forward
//! over the same weights dequantized, with the hidden states an image DiT
//! taps. (The host's own int8 products are exact on x86-64 only.)
//!
//! `CMF_GPU=1` on a Mac takes Metal; `CMF_GPU=cuda` and `CMF_GPU=wgpu` name
//! the others. Without a device that has the chain the test says so and
//! passes, except on macOS, where Metal must come up.
//!
//! `CMF_TE_CHECK=<file.cmf>` runs the same comparison on a real encoder
//! (`CMF_TE_CHECK_TOKENS`, default 64; `CMF_TE_CHECK_TAPS=0,3,…`).

use cortiq_core::format::{CMF_VERSION, CmfHeader, CmfModel, TensorSpec};
use cortiq_core::quant::{bf16_to_f32, dequant_q8_2f, dequant_q8_row, encode_q8_2f, f16_to_f32, f32_to_f16};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use cortiq_engine::qwen3te::Qwen3Encoder;
use std::sync::Arc;

const HIDDEN: usize = 256;
const HEADS: usize = 4;
const KV: usize = 2;
const HD: usize = 128;
const INTER: usize = 512;
const LAYERS: usize = 4;
const VOCAB: usize = 97;

/// `compare` parks the GPU for the whole process while the host computes the
/// reference, so a test running beside it would lose its device: every test
/// here holds this for its whole body.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn matrix(name: &str, dtype: TensorDtype, rows: usize, cols: usize, rng: &mut Rng) -> TensorSpec {
    let scale = 2.0 / (cols as f32).sqrt();
    let v: Vec<f32> = (0..rows * cols).map(|_| rng.next() * scale).collect();
    let data = match dtype {
        TensorDtype::Q8_2f => encode_q8_2f(&v, rows, cols),
        TensorDtype::Q8Row => {
            let mut body = Vec::with_capacity(rows * cols + rows * 2);
            let mut scales = Vec::with_capacity(rows * 2);
            for r in v.chunks_exact(cols) {
                let s = r.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
                scales.extend_from_slice(&f32_to_f16(s).to_le_bytes());
                body.extend(r.iter().map(|x| (x / s).round().clamp(-127.0, 127.0) as i8 as u8));
            }
            body.extend(scales);
            body
        }
        TensorDtype::F16 => v.iter().flat_map(|x| f32_to_f16(*x).to_le_bytes()).collect(),
        TensorDtype::Bf16 => v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect(),
        d => panic!("no encoder for {d:?} here"),
    };
    TensorSpec { name: name.into(), dtype, shape: vec![rows, cols], data }
}

/// The same tensor in f32.
fn dequantized(t: &TensorSpec) -> TensorSpec {
    let half = |f: fn(u16) -> f32| -> Vec<f32> {
        t.data.chunks_exact(2).map(|b| f(u16::from_le_bytes([b[0], b[1]]))).collect()
    };
    let v = match t.dtype {
        TensorDtype::Q8_2f | TensorDtype::Q8Row => {
            let mut v = vec![0f32; t.shape[0] * t.shape[1]];
            match t.dtype {
                TensorDtype::Q8Row => dequant_q8_row(&t.data, t.shape[0], t.shape[1], &mut v),
                _ => dequant_q8_2f(&t.data, t.shape[0], t.shape[1], &mut v),
            }
            v
        }
        TensorDtype::F16 => half(f16_to_f32),
        TensorDtype::Bf16 => half(bf16_to_f32),
        _ => return TensorSpec { name: t.name.clone(), dtype: t.dtype, shape: t.shape.clone(), data: t.data.clone() },
    };
    TensorSpec { name: t.name.clone(), dtype: TensorDtype::F32, shape: t.shape.clone(), data: bytes(&v) }
}

/// The stack in one codec throughout, or (`None`) in a mix of four, and its
/// f32 twin.
fn fixture(only: Option<TensorDtype>) -> (Arc<CmfModel>, Arc<CmfModel>, std::path::PathBuf) {
    use TensorDtype as T;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let cfg = serde_json::json!({
        "num_hidden_layers": LAYERS, "hidden_size": HIDDEN, "num_attention_heads": HEADS,
        "num_key_value_heads": KV, "head_dim": HD, "rope_theta": 5e6, "rms_norm_eps": 1e-6, "final_norm": false,
    });
    let cfg = serde_json::to_vec(&cfg).unwrap();
    let mut t = vec![TensorSpec { name: "te.config_json".into(), dtype: T::U8, shape: vec![cfg.len()], data: cfg }];
    t.push(matrix("te.embed_tokens.weight", T::F16, VOCAB, HIDDEN, &mut rng));
    let (qd, kd) = (HEADS * HD, KV * HD);
    for l in 0..LAYERS {
        // layer 0 all int8 with a column field; layer 1 keeps its
        // down_proj in bf16, as Ideogram's encoder keeps layer 6's
        let dt = |w: usize| match (l, w) {
            _ if only.is_some() => only.unwrap(),
            (1, 6) => T::Bf16,
            (2, 0) | (2, 4) => T::F16,
            (3, 2) | (3, 5) => T::Q8Row,
            _ => T::Q8_2f,
        };
        for (w, (name, rows, cols)) in [
            ("self_attn.q_proj", qd, HIDDEN),
            ("self_attn.k_proj", kd, HIDDEN),
            ("self_attn.v_proj", kd, HIDDEN),
            ("self_attn.o_proj", HIDDEN, qd),
            ("mlp.gate_proj", INTER, HIDDEN),
            ("mlp.up_proj", INTER, HIDDEN),
            ("mlp.down_proj", HIDDEN, INTER),
        ]
        .into_iter()
        .enumerate()
        {
            t.push(matrix(&format!("te.layers.{l}.{name}.weight"), dt(w), rows, cols, &mut rng));
        }
        for (name, n) in [
            ("input_layernorm", HIDDEN),
            ("post_attention_layernorm", HIDDEN),
            ("self_attn.q_norm", HD),
            ("self_attn.k_norm", HD),
        ] {
            let v: Vec<f32> = (0..n).map(|_| 1.0 + rng.next()).collect();
            t.push(TensorSpec {
                name: format!("te.layers.{l}.{name}.weight"),
                dtype: T::F32,
                shape: vec![n],
                data: bytes(&v),
            });
        }
    }
    // slack behind the weights: Metal refuses a tensor that ends past the mapped span
    t.push(TensorSpec { name: "pad".into(), dtype: T::F32, shape: vec![8192, 2], data: vec![0u8; 8192 * 8] });
    let arch: ModelArch = serde_json::from_value(serde_json::json!({
        "arch_name": "llama", "hidden_size": HIDDEN, "intermediate_size": INTER, "num_layers": 1,
        "num_attention_heads": HEADS, "num_kv_heads": KV, "head_dim": HD, "vocab_size": VOCAB,
        "layer_types": ["FullAttention"], "rms_norm_eps": 1e-6, "max_position_embeddings": 8,
        "linear_conv_kernel_dim": 0, "linear_num_key_heads": 0, "linear_num_value_heads": 0,
    }))
    .unwrap();
    let header = CmfHeader {
        format: "cmf".into(),
        version: CMF_VERSION,
        arch,
        quant_type: QuantType::F16,
        provenance: None,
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
    let dir = std::env::temp_dir().join(format!("cmf-te-chain-{}-{only:?}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, t: &[TensorSpec]| {
        let path = dir.join(name);
        CmfModel::write(&path, &header, t, None, None).unwrap();
        Arc::new(CmfModel::open(&path).unwrap())
    };
    let model = write("te.cmf", &t);
    let twin = write("f32.cmf", &t.iter().map(dequantized).collect::<Vec<_>>());
    (model, twin, dir)
}

/// The largest relative error of a tapped stream, row by row: a row's error
/// norm over its norm.
fn worst_row(got: &[f32], want: &[f32], hidden: usize) -> f64 {
    got.chunks_exact(hidden)
        .zip(want.chunks_exact(hidden))
        .map(|(g, w)| {
            let e: f64 = g.iter().zip(w).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let s: f64 = w.iter().map(|b| (*b as f64).powi(2)).sum();
            (e / s.max(1e-30)).sqrt()
        })
        .fold(0.0, f64::max)
}

fn show(errs: &[f64]) -> String {
    errs.iter().map(|e| format!("{e:.1e}")).collect::<Vec<_>>().join(" ")
}

/// The device over `model` against the host over `reference`; `None` when no
/// device ran the stack.
fn compare(model: &Arc<CmfModel>, reference: &Arc<CmfModel>, ids: &[u32], taps: &[usize]) -> Option<(Vec<f64>, f64, f64)> {
    let mut enc = Qwen3Encoder::from_cmf(model).unwrap();
    enc.set_exact_q8(true);
    enc.set_device_codecs(true);
    let t = std::time::Instant::now();
    let dev = enc.encode_taps(ids, taps).unwrap();
    let t_dev = t.elapsed().as_secs_f64();
    let ran = enc.device_layers();
    if ran == 0 {
        return None;
    }
    assert_eq!(ran, taps.last().unwrap() + 1, "the device ran part of the stack");
    let _cpu = cortiq_engine::gpu::pause_gpu();
    let mut enc = Qwen3Encoder::from_cmf(reference).unwrap();
    enc.set_exact_q8(true);
    let t = std::time::Instant::now();
    let host = enc.encode_taps(ids, taps).unwrap();
    let t_host = t.elapsed().as_secs_f64();
    assert_eq!(enc.device_layers(), 0, "the reference must be the host's");
    Some((dev.iter().zip(&host).map(|(d, h)| worst_row(d, h, enc.hidden)).collect(), t_dev, t_host))
}

#[test]
fn device_chain_matches_the_host_over_mixed_codecs() {
    let _alone = alone();
    if std::env::var_os("CMF_GPU").is_none() {
        unsafe { std::env::set_var("CMF_GPU", "1") };
    }
    let (model, twin, dir) = fixture(None);
    // ragged row counts: below, at and above the attention and GEMM tiles
    for n in [9usize, 64, 131, 300] {
        let ids: Vec<u32> = (0..n).map(|i| ((i * 31 + 7) % VOCAB) as u32).collect();
        for taps in [&[0usize, 1, 2, 3][..], &[1, 2], &[2]] {
            let Some((errs, ..)) = compare(&model, &twin, &ids, taps) else {
                assert!(!cfg!(target_os = "macos"), "Metal must run the encoder chain");
                eprintln!("no device with the encoder chain — skipping");
                let _ = std::fs::remove_dir_all(&dir);
                return;
            };
            println!("{n} rows, taps {taps:?} on {}: {}", cortiq_engine::gpu::backend_name(), show(&errs));
            assert!(errs.iter().all(|e| *e < 4e-3), "{n} rows, taps {taps:?}: {}", show(&errs));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_codec_alone_matches_the_host() {
    let _alone = alone();
    if std::env::var_os("CMF_GPU").is_none() {
        unsafe { std::env::set_var("CMF_GPU", "1") };
    }
    let ids: Vec<u32> = (0..70).map(|i| ((i * 17 + 3) % VOCAB) as u32).collect();
    for d in [TensorDtype::Q8_2f, TensorDtype::Q8Row, TensorDtype::F16, TensorDtype::Bf16] {
        let (model, twin, dir) = fixture(Some(d));
        let r = compare(&model, &twin, &ids, &[0, LAYERS - 1]);
        let _ = std::fs::remove_dir_all(&dir);
        let Some((errs, ..)) = r else {
            assert!(!cfg!(target_os = "macos"), "Metal must run the encoder chain in {d:?}");
            eprintln!("no device with the encoder chain — skipping");
            return;
        };
        println!("{d:?} on {}: {}", cortiq_engine::gpu::backend_name(), show(&errs));
        assert!(errs.iter().all(|e| *e < 4e-3), "{d:?}: {}", show(&errs));
    }
}

#[test]
fn a_real_encoder_matches_the_host() {
    let Some(path) = std::env::var_os("CMF_TE_CHECK") else { return };
    let _alone = alone();
    let model = Arc::new(CmfModel::open(std::path::Path::new(&path)).unwrap());
    let n: usize = std::env::var("CMF_TE_CHECK_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let taps: Vec<usize> = std::env::var("CMF_TE_CHECK_TAPS")
        .unwrap_or_else(|_| "0,3,6,9,12,15,18,21,24,27,30,33,35".into())
        .split(',')
        .map(|v| v.trim().parse().unwrap())
        .collect();
    // text-like ids spread over the vocabulary, not one repeated token
    let ids: Vec<u32> = (0..n).map(|i| ((i * 7919 + 13) % 50_000) as u32).collect();
    let (errs, t_dev, t_host) = compare(&model, &model, &ids, &taps).expect("no device ran the encoder");
    println!(
        "{n} tokens on {}: device {t_dev:.3} s, host {t_host:.3} s; worst row error per tap {}",
        cortiq_engine::gpu::backend_name(),
        show(&errs)
    );
}
