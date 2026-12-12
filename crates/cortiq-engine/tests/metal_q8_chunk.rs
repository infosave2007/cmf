//! A dense SiLU stack in q8_2f reads its prompt on the Metal chunk graph,
//! not on the host, and decodes through the fused passes (`q8_fuse`,
//! `attend_stream`) to the same logits. The tiny Llama here has SmolLM2-135M's shape in small:
//! a hidden size that is no multiple of 128, which the rows graph refuses,
//! so the chunk graph is the only device path its prompt has.

#![cfg(target_os = "macos")]

use cortiq_core::format::{CMF_VERSION, CmfHeader, CmfModel, TensorSpec};
use cortiq_core::quant::{dequant_q8_2f, encode_q8_2f};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use cortiq_engine::pipeline::Pipeline;
use cortiq_engine::sampler::SamplerConfig;
use std::sync::Arc;
use std::sync::atomic::Ordering;

const HIDDEN: usize = 192;
const INTER: usize = 512;
const HEADS: usize = 3;
const LAYERS: usize = 3;
const VOCAB: usize = 256;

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
fn tiny_llama(exact: bool) -> Arc<CmfModel> {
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
    let dir = std::env::temp_dir().join(format!("cmf-q8chunk-{exact}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.cmf");
    CmfModel::write(&path, &header, &t, None, None).unwrap();
    let model = Arc::new(CmfModel::open(&path).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
    model
}

/// Relative distance of two vectors of one position.
fn close(host: &[f32], card: &[f32], tol: f32, what: &str) {
    assert_eq!(host.len(), card.len());
    let norm = host.iter().map(|v| v * v).sum::<f32>().sqrt();
    let diff = host.iter().zip(card).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
    assert!(norm > 0.0 && diff <= tol * norm, "{what}: |Δ| {diff} of {norm}");
}

#[test]
fn a_dense_silu_q8_2f_prompt_runs_on_the_chunk_graph() {
    unsafe {
        std::env::set_var("CMF_GPU", "metal");
        std::env::remove_var("CMF_METAL_Q82_CHUNK");
    }
    assert!(
        cortiq_engine::gpu_metal::enabled(),
        "Metal did not initialize — check the MSL compile log above"
    );
    let load = |exact| Pipeline::from_model(&tiny_llama(exact), SamplerConfig::default()).expect("load");
    let mut p = load(false);
    // Two chunks: the second attends to rows the first one left.
    let ids: Vec<u32> = (0..150u32).map(|i| (i * 37 + 11) % VOCAB as u32).collect();
    let upto = p.num_layers - 1;
    let read = |p: &mut Pipeline| -> Vec<f32> {
        p.kv_cache.clear();
        p.clear_history();
        let mut h = p.prefill_span_ids(&ids[..90], 0, upto, None).unwrap();
        h.extend(p.prefill_span_ids(&ids[90..], 90, upto, None).unwrap());
        h
    };
    // The host's q8 kernels round the activations to int8; the f32 file is the
    // exact product of the same weights.
    let host = {
        let _cpu = cortiq_engine::gpu::enter_cpu_scope();
        read(&mut load(true))
    };
    let before = cortiq_engine::gpu_metal::METAL_SUBMITS.load(Ordering::Relaxed);
    let card = read(&mut p);
    let submits = cortiq_engine::gpu_metal::METAL_SUBMITS.load(Ordering::Relaxed) - before;
    // One command buffer a layer and the last one, for each chunk.
    assert_eq!(submits, 2 * (LAYERS + 1), "the prompt did not run on the chunk graph");
    assert_eq!(host.len(), card.len());
    for (pos, (a, b)) in host.chunks(HIDDEN).zip(card.chunks(HIDDEN)).enumerate() {
        close(a, b, 2e-2, &format!("position {pos}"));
    }

    // The tokens after it, on the token graph: fused norm, q|k|v, FFN and head.
    let step = |p: &mut Pipeline| -> Vec<Vec<f32>> {
        (0..6).map(|i| p.decode_step_logits(ids[i], ids.len() + i)).collect()
    };
    let host = {
        let _cpu = cortiq_engine::gpu::enter_cpu_scope();
        let mut p = load(true);
        read(&mut p);
        step(&mut p)
    };
    let before = cortiq_engine::gpu_metal::METAL_SUBMITS.load(Ordering::Relaxed);
    let card = step(&mut p);
    assert!(cortiq_engine::gpu_metal::METAL_SUBMITS.load(Ordering::Relaxed) > before, "the tokens did not run on the card");
    for (i, (a, b)) in host.iter().zip(&card).enumerate() {
        close(a, b, 2e-2, &format!("token {i}"));
    }
}
