//! The resident Embryo graph on Apple Metal: a genome with an FFN of 1536 runs natively on the GPU,
//! the prefill in chunks agrees with both the Metal per-position walk and the CPU bounded reference
//! (for SG=0 scalar warps and SG=1 simdgroup_half8x8 MMA), including multi-turn continuations.

#![cfg(target_os = "macos")]

use cortiq_core::CmfModel;
use cortiq_engine::pipeline::Pipeline;
use cortiq_engine::sampler::SamplerConfig;
use std::sync::Arc;

#[path = "common/embryo_synth.rs"]
mod embryo_synth;

fn greedy() -> SamplerConfig {
    SamplerConfig {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        min_p: 0.0,
        seed: Some(0),
        suppress_tokens: vec![],
        penalty_window: 0,
        loop_stop: false,
    }
}

fn set_chunks(on: bool) {
    unsafe {
        if on {
            std::env::remove_var("CMF_EMBRYO_CHUNK");
        } else {
            std::env::set_var("CMF_EMBRYO_CHUNK", "0");
        }
    }
}

fn two_turns(p: &mut Pipeline, a: &[u32], b: &[u32]) -> Vec<u32> {
    let first = p.generate_from_ids(a, 4, None, None).expect("first turn").token_ids;
    let mut ids = a.to_vec();
    ids.extend_from_slice(&first);
    ids.extend_from_slice(b);
    let second = p.generate_from_ids(&ids, 8, None, None).expect("second turn").token_ids;
    [first, second].concat()
}

#[test]
fn metal_resident_embryo_matches_walk_and_cpu() {
    unsafe {
        std::env::set_var("CMF_GPU", "1");
        std::env::set_var("CMF_EMBRYO_RESIDENT", "1");
        std::env::set_var("CMF_EMBRYO_METAL_SG", "0");
    }
    if !cortiq_engine::gpu::enabled_here() {
        eprintln!("embryo on Metal skipped: no device");
        return;
    }

    let geom = embryo_synth::SynthGeom {
        inter: 1536,
        seed: 20261203,
        ..embryo_synth::SynthGeom::tiny_gdn_bounded()
    };
    let path = embryo_synth::synth_genome_path_f16(&geom);
    let model = Arc::new(CmfModel::open(&path).expect("open model"));
    let vocab = model.arch().vocab_size;

    // 1. Compare SG=0 chunked prefill against Metal per-position walk
    for n in [20usize, 100, 200] {
        let ids = embryo_synth::synth_ids(n, 11, vocab);
        let mut p = Pipeline::from_model(&model, greedy()).expect("pipeline");
        set_chunks(true);
        let chunked = p.forward_ids(&ids, None).expect("chunked");
        assert!(p.device_state_bytes().is_some(), "FFN 1536 runs natively on Metal");
        set_chunks(false);
        let walked = p.forward_ids(&ids, None).expect("per position");
        let diff = chunked
            .iter()
            .zip(&walked)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert_eq!(chunked.len(), walked.len());
        assert!(diff < 1e-4, "{n} positions: SG=0 chunks and walk differ by {diff}");
        eprintln!("metal n={n} SG=0 chunk-vs-walk max|Δ|={diff:.3e}");
    }

    // 2. Compare continued two-turn generation (chunked vs walk)
    let ids = embryo_synth::synth_ids(120, 23, vocab);
    let turns = [true, false].map(|chunks| {
        set_chunks(chunks);
        let mut p = Pipeline::from_model(&model, greedy()).expect("pipeline");
        two_turns(&mut p, &ids[..60], &ids[60..])
    });
    assert_eq!(turns[0], turns[1], "a continued turn changed with chunks");

    // 3. Compare SG=1 (simdgroup_half8x8 MMA) vs CPU bounded reference
    unsafe {
        std::env::remove_var("CMF_EMBRYO_METAL_SG");
    }
    set_chunks(true);
    let mut p_sg = Pipeline::from_model(&model, greedy()).expect("pipeline sg");
    let sg_logits = p_sg.forward_ids(&ids[..72], None).expect("sg chunked");
    let sg_tokens = p_sg.generate_from_ids(&ids[..72], 8, None, None).expect("sg gen").token_ids;

    unsafe {
        std::env::set_var("CMF_GPU", "0");
    }
    let mut p_cpu = Pipeline::from_model(&model, greedy()).expect("pipeline cpu");
    let cpu_logits = p_cpu.forward_ids(&ids[..72], None).expect("cpu ref");
    let cpu_tokens = p_cpu.generate_from_ids(&ids[..72], 8, None, None).expect("cpu gen").token_ids;

    let sg_diff = sg_logits
        .iter()
        .zip(&cpu_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!("metal SG=1 vs CPU ref max|Δ|={sg_diff:.3e}, sg_tokens={sg_tokens:?}, cpu_tokens={cpu_tokens:?}");
    assert!(sg_diff < 5e-3, "SG=1 prefill logit diff {sg_diff} >= 5e-3");
    assert_eq!(sg_tokens, cpu_tokens, "SG=1 greedy tokens differ from CPU");
}
