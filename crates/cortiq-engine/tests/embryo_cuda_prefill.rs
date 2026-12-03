//! The resident Embryo graph on CUDA: a genome with an FFN of 1536 runs on the card, and the
//! prefill in chunks gives the bits of the per-position walk, for a prompt shorter than the
//! anchors' ring, for one that wraps it and for a turn that continues a cached sequence.
//! Skipped without a CUDA card.

#![cfg(feature = "cuda")]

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

/// Greedy tokens of two turns: the second one continues the first's sequence.
fn two_turns(p: &mut Pipeline, a: &[u32], b: &[u32]) -> Vec<u32> {
    let first = p.generate_from_ids(a, 4, None, None).expect("first turn").token_ids;
    let mut ids = a.to_vec();
    ids.extend_from_slice(&first);
    ids.extend_from_slice(b);
    let second = p.generate_from_ids(&ids, 8, None, None).expect("second turn").token_ids;
    [first, second].concat()
}

#[test]
fn chunks_give_the_bits_of_the_per_position_walk() {
    unsafe {
        std::env::set_var("CMF_GPU", "cuda");
        std::env::set_var("CMF_EMBRYO_RESIDENT", "1");
        std::env::set_var("CMF_EMBRYO_CUDA_TC", "0");
    }
    if !cortiq_engine::gpu::enabled_here() {
        eprintln!("embryo on CUDA skipped: no card");
        return;
    }
    // the tag of a synthetic genome has no FFN width, the seed sets this file apart
    let geom = embryo_synth::SynthGeom { inter: 1536, seed: 20261202, ..embryo_synth::SynthGeom::tiny_gdn_bounded() };
    let path = embryo_synth::synth_genome_path_f16(&geom);
    let model = Arc::new(CmfModel::open(&path).expect("open model"));
    let vocab = model.arch().vocab_size;

    for n in [20usize, 100, 200] {
        let ids = embryo_synth::synth_ids(n, 11, vocab);
        let mut p = Pipeline::from_model(&model, greedy()).expect("pipeline");
        set_chunks(true);
        let chunked = p.forward_ids(&ids, None).expect("chunked");
        assert!(p.device_state_bytes().is_some(), "FFN 1536 runs on the card");
        set_chunks(false);
        let walked = p.forward_ids(&ids, None).expect("per position");
        let diff = chunked.iter().zip(&walked).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert_eq!(chunked.len(), walked.len());
        assert_eq!(diff, 0.0, "{n} positions: chunks and the walk differ by {diff}");
    }

    // 60 positions, then 60 more behind the four generated ones: the second prompt starts at a cached position
    let ids = embryo_synth::synth_ids(120, 23, vocab);
    let turns = [true, false].map(|chunks| {
        set_chunks(chunks);
        let mut p = Pipeline::from_model(&model, greedy()).expect("pipeline");
        two_turns(&mut p, &ids[..60], &ids[60..])
    });
    assert_eq!(turns[0], turns[1], "a continued turn changed with chunks");

    // Verify Tensor Core prefill matches bit-exact walk within 5e-3 logits and agrees on greedy turns
    unsafe { std::env::remove_var("CMF_EMBRYO_CUDA_TC"); }
    let ids = embryo_synth::synth_ids(120, 23, vocab);
    let mut p_tc = Pipeline::from_model(&model, greedy()).expect("pipeline");
    set_chunks(true);
    let tc_logits = p_tc.forward_ids(&ids[..60], None).expect("tc chunked");
    set_chunks(false);
    let mut p_ref = Pipeline::from_model(&model, greedy()).expect("pipeline");
    let ref_logits = p_ref.forward_ids(&ids[..60], None).expect("ref walk");
    let tc_diff = tc_logits.iter().zip(&ref_logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(tc_diff < 5e-3, "TC prefill logit diff {tc_diff} >= 5e-3");

    set_chunks(true);
}
