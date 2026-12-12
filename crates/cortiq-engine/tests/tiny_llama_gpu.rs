//! A narrow-head q8_2f stack on an NVIDIA card: the prompt through the
//! whole-chunk attention (`pf_narrow` on wgpu) and tokens through the folded
//! CUDA graph, against the exact product on the host. The switches
//! (`CMF_PF_NARROW`, `CMF_CUDA_FOLD`, `CMF_CUDA_RT`) are read once a process,
//! so a run checks the way they select. Runs when `CMF_GPU` names the card
//! (`wgpu` with `--features gpu`, `cuda` with `--features cuda`); passes
//! without measuring otherwise.

#![cfg(not(target_os = "macos"))]

mod tiny_llama;

use cortiq_engine::pipeline::Pipeline;
use cortiq_engine::sampler::SamplerConfig;
use tiny_llama::{HIDDEN, VOCAB, close, tiny_llama};

/// The prompt's hidden rows and the logits of the tokens after it.
fn run(exact: bool) -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut p = Pipeline::from_model(&tiny_llama(exact), SamplerConfig::default()).expect("load");
    // Two chunks: the second attends to rows the first one left.
    let ids: Vec<u32> = (0..360u32).map(|i| (i * 37 + 11) % VOCAB as u32).collect();
    let upto = p.num_layers - 1;
    let mut h = p.prefill_span_ids(&ids[..300], 0, upto, None).unwrap();
    h.extend(p.prefill_span_ids(&ids[300..], 300, upto, None).unwrap());
    let steps = (0..6).map(|i| p.decode_step_logits(ids[i], ids.len() + i)).collect();
    (h, steps)
}

#[test]
fn prompt_and_tokens_match_the_host_needs_cmf_gpu() {
    let bk = std::env::var("CMF_GPU").unwrap_or_default();
    if !(bk == "wgpu" || bk == "cuda") || !cortiq_engine::gpu::enabled_here() {
        eprintln!("skipped: CMF_GPU names no card here");
        return;
    }
    let (rows, steps) = {
        let _cpu = cortiq_engine::gpu::enter_cpu_scope();
        run(true)
    };
    let (r, s) = run(false);
    for (pos, (a, b)) in rows.chunks(HIDDEN).zip(r.chunks(HIDDEN)).enumerate() {
        close(a, b, 2e-2, &format!("position {pos}"));
    }
    for (i, (a, b)) in steps.iter().zip(&s).enumerate() {
        close(a, b, 2e-2, &format!("token {i}"));
    }
}
