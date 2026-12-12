//! A tiny Llama with SmolLM2-135M's shape in small (64-wide heads, three to a
//! group), in q8_2f or with the same weights in f32.
#![allow(dead_code)]

use cortiq_core::format::{CMF_VERSION, CmfHeader, CmfModel, TensorSpec};
use cortiq_core::quant::{dequant_q8_2f, encode_q8_2f};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use std::sync::Arc;

pub const HIDDEN: usize = 192;
const INTER: usize = 512;
const HEADS: usize = 3;
pub const LAYERS: usize = 3;
pub const VOCAB: usize = 256;

fn weights(rows: usize, cols: usize, seed: u64, gain: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..rows * cols)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // Uneven columns, so the q8_2f input field is not flat.
            let col = 0.5 + ((i % cols) % 7) as f32 * 0.35;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * gain * col
        })
        .collect()
}

/// `exact`: the same weights, dequantized, in an f32 file.
pub fn tiny_llama(exact: bool) -> Arc<CmfModel> {
    tiny_llama_with(exact, None, Vec::new())
}

/// [`tiny_llama`] with a provenance record and tensors of the caller's.
pub fn tiny_llama_with(exact: bool, provenance: Option<serde_json::Value>, more: Vec<TensorSpec>) -> Arc<CmfModel> {
    let arch: ModelArch = serde_json::from_value(serde_json::json!({
        "arch_name": "llama",
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_kv_heads": 1,
        "head_dim": 64,
        "vocab_size": VOCAB,
        "layer_types": vec!["FullAttention"; LAYERS],
        "rms_norm_eps": 1e-5,
        "rope_theta": 100000.0,
        "max_position_embeddings": 512,
        "tie_word_embeddings": true,
        "linear_conv_kernel_dim": 0,
        "linear_num_key_heads": 0,
        "linear_num_value_heads": 0,
    }))
    .unwrap();
    let header = CmfHeader {
        format: "cmf".into(),
        version: CMF_VERSION,
        arch,
        quant_type: if exact { QuantType::F32 } else { QuantType::Q8_2f },
        provenance,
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
    let mut seed = 0u64;
    let mut mat = |name: String, rows: usize, cols: usize, gain: f32| {
        seed += 1;
        let q8 = encode_q8_2f(&weights(rows, cols, seed, gain), rows, cols);
        let (dtype, data) = if exact {
            let mut w = vec![0f32; rows * cols];
            dequant_q8_2f(&q8, rows, cols, &mut w);
            (TensorDtype::F32, w.iter().flat_map(|v| v.to_le_bytes()).collect())
        } else {
            (TensorDtype::Q8_2f, q8)
        };
        TensorSpec { name, dtype, shape: vec![rows, cols], data }
    };
    let ones = |name: String| TensorSpec {
        name,
        dtype: TensorDtype::F32,
        shape: vec![HIDDEN],
        data: (0..HIDDEN).flat_map(|i| (0.8f32 + (i % 5) as f32 * 0.1).to_le_bytes()).collect(),
    };
    let mut t = vec![mat("model.embed_tokens.weight".into(), VOCAB, HIDDEN, 2.0)];
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        t.push(ones(format!("{p}.input_layernorm.weight")));
        t.push(ones(format!("{p}.post_attention_layernorm.weight")));
        t.push(mat(format!("{p}.self_attn.q_proj.weight"), HIDDEN, HIDDEN, 0.25));
        t.push(mat(format!("{p}.self_attn.k_proj.weight"), 64, HIDDEN, 0.25));
        t.push(mat(format!("{p}.self_attn.v_proj.weight"), 64, HIDDEN, 0.25));
        t.push(mat(format!("{p}.self_attn.o_proj.weight"), HIDDEN, HIDDEN, 0.25));
        t.push(mat(format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 0.25));
        t.push(mat(format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 0.25));
        t.push(mat(format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 0.25));
    }
    t.push(ones("model.norm.weight".into()));
    t.extend(more);
    static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("cmf-tiny-llama-{n}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.cmf");
    CmfModel::write(&path, &header, &t, None, None).unwrap();
    let model = Arc::new(CmfModel::open(&path).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
    model
}

/// Relative distance of two vectors of one position.
pub fn close(host: &[f32], card: &[f32], tol: f32, what: &str) {
    assert_eq!(host.len(), card.len());
    let norm = host.iter().map(|v| v * v).sum::<f32>().sqrt();
    let diff = host.iter().zip(card).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
    assert!(norm > 0.0 && diff <= tol * norm, "{what}: |Δ| {diff} of {norm}");
}
