//! A dense SiLU stack in q8_2f reads its prompt on the Metal chunk graph,
//! not on the host, and decodes through the fused passes (`q8_fuse`,
//! `attend_stream`) to the same logits. The tiny Llama here has SmolLM2-135M's shape in small:
//! a hidden size that is no multiple of 128, which the rows graph refuses,
//! so the chunk graph is the only device path its prompt has.

#![cfg(target_os = "macos")]

mod tiny_llama;

use cortiq_engine::pipeline::Pipeline;
use cortiq_engine::sampler::SamplerConfig;
use std::sync::atomic::Ordering;
use tiny_llama::{HIDDEN, LAYERS, VOCAB, close, tiny_llama};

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
