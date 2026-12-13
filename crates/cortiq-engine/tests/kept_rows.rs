//! A turbo file on the CPU (`o1_host`): a conversation holds a fixed set of rows per layer.
//! While nothing has been given up it answers as the plain file does, turn after turn; past
//! that its memory stands still.

mod tiny_llama;

use cortiq_core::format::TensorSpec;
use cortiq_core::types::TensorDtype;
use cortiq_engine::pipeline::Pipeline;
use cortiq_engine::sampler::SamplerConfig;
use tiny_llama::{LAYERS, VOCAB, tiny_llama, tiny_llama_with};

fn ids(a: u32, n: u32) -> Vec<u32> {
    (a..a + n).map(|i| (i * i * 7 + i * 37 + 11) % VOCAB as u32).collect()
}

/// f32 weights: the integer kernels round a chunk by its width. `rows`: window, sinks, shared, own.
fn turbo(rows: [usize; 4]) -> Pipeline {
    let host = serde_json::json!({ "o1_host": { "window": rows[0], "sinks": rows[1], "shared": rows[2], "own": rows[3] } });
    let w: Vec<u8> = (0..2 * LAYERS).flat_map(|i| (1.0f32 + i as f32 * 0.1).to_le_bytes()).collect();
    let w = TensorSpec { name: "o1.host.weights".into(), dtype: TensorDtype::F32, shape: vec![2 * LAYERS], data: w };
    Pipeline::from_model(&tiny_llama_with(true, Some(host), vec![w]), greedy()).expect("load")
}

fn greedy() -> SamplerConfig {
    SamplerConfig { temperature: 0.0, repetition_penalty: 1.0, ..SamplerConfig::default() }
}

/// The rows read in f32: an ARM prompt chunk read in f16 (`half_rows`, with its own tests of how
/// near it comes) rounds otherwise than the plain file, and these tests are about which rows are kept.
fn cpu() {
    // SAFETY: both tests set the same values before anything reads them.
    unsafe {
        std::env::set_var("CMF_GPU", "0");
        std::env::set_var("CMF_O1_HALF", "0");
    }
}

#[test]
fn two_turns_answer_as_the_plain_file() {
    cpu();
    let mut plain = Pipeline::from_model(&tiny_llama(true), greedy()).expect("load");
    // Two prompts and two answers, 468 rows, go into 500 places: every row is still somewhere.
    let mut kept = turbo([128, 4, 108, 260]);
    assert!(kept.o1_on_host() && !plain.o1_on_host());
    assert_eq!(kept.o1_host_rows(), Some(500));
    let mut text = ids(0, 300);
    for turn in 0..2 {
        if turn > 0 {
            text.extend(ids(1000, 120));
            assert!(kept.reusable_prefix_len(&text) >= 300, "the second turn reads its own text only");
        }
        let a = plain.generate_from_ids(&text, 24, None, None).unwrap().token_ids;
        let b = kept.generate_from_ids(&text, 24, None, None).unwrap().token_ids;
        assert!(!a.is_empty());
        assert_eq!(a, b, "turn {turn}");
        text.extend(a);
    }
}

#[test]
fn memory_stands_still_and_the_loss_is_scored() {
    cpu();
    let mut p = turbo([128, 4, 32, 64]);
    let mut held = Vec::new();
    for n in [600, 900, 1500] {
        p.generate_from_ids(&ids(n, n), 70, None, None).unwrap();
        held.push(p.kv_cache.total_memory_bytes());
    }
    let row = LAYERS * 2 * 64 * 2;
    // The rows that wait for a place come on top: a chunk and what it leads to.
    assert!(held.iter().all(|&b| b >= 228 * row && b <= (228 + 272 + 24) * row), "{held:?} over {row} a row");
    let text = ids(5, 700);
    let (far, n) = p.nll_ids_o1(&text, 300).unwrap();
    let (exact, m) = p.nll_ids_from(&text, 300).unwrap();
    assert_eq!((n, m), (399, 399));
    assert!(far.is_finite() && exact.is_finite() && far > 0.0);
}
