//! The device scorer keeps a sequence's K/V rows on the card between
//! requests: the next answer choice of one question runs only its scored
//! window over the context rows the previous choice left. Every kept score
//! must equal, bit for bit, the score of a fresh pipeline that runs the same
//! ids from position 0; a new context (here one that shares a preamble)
//! starts from position 0.
//!
//! Needs a plain full-attention .cmf the device scorer takes (SmolLM2 or
//! Llama at q8_2f) and a GPU backend; skips otherwise:
//!
//!     CMF_SCORE_MODEL=/path/model.cmf cargo test -p cortiq-engine \
//!         --features gpu --release --test device_score_keep -- --nocapture

#![cfg(feature = "gpu")]

use std::sync::Arc;

#[test]
fn kept_rows_score_like_a_fresh_sequence() {
    let Ok(path) = std::env::var("CMF_SCORE_MODEL") else {
        eprintln!("CMF_SCORE_MODEL unset — skip");
        return;
    };
    let model = Arc::new(cortiq_core::CmfModel::open_sharded(&path).unwrap());
    let mk = || cortiq_engine::Pipeline::from_model(&model, Default::default()).unwrap();
    let mut warm = mk();
    if let Some(why) = warm.device_score_decline() {
        eprintln!("the device scorer does not take this model ({why}) — skip");
        return;
    }
    let enc = |p: &cortiq_engine::Pipeline, s: &str| p.tokenizer.encode(s);
    let pre = "The following are questions about astronomy.\nQuestion: ";
    let q1 = format!("{pre}Which planet is closest to the Sun?\nAnswer:");
    let q2 = format!("{pre}What is the largest planet of the Solar System?\nAnswer:");
    let mut seqs: Vec<(Vec<u32>, usize)> = Vec::new();
    // one context, four choices; then a question with the same preamble;
    // then the first context once more, shorter than what is kept
    for (q, choices) in [
        (&q1, &[" Mercury", " Venus", " Mars", " the Moon, which is not a planet at all"][..]),
        (&q2, &[" Jupiter", " Saturn"][..]),
        (&q1, &[" Earth"][..]),
    ] {
        let ctx = enc(&warm, q);
        for c in choices {
            let mut ids = ctx.clone();
            ids.extend(enc(&warm, c));
            seqs.push((ids, ctx.len() - 1));
        }
    }
    for (i, (ids, start)) in seqs.iter().enumerate() {
        let kept = warm.score_ids_device(ids, *start).unwrap().expect("the device scorer declined");
        let fresh = mk().score_ids_device(ids, *start).unwrap().expect("the device scorer declined");
        assert_eq!(kept.len(), fresh.len(), "request {i}");
        for (k, f) in kept.iter().zip(&fresh) {
            assert_eq!(k.logprob.to_bits(), f.logprob.to_bits(), "request {i}: kept {} vs fresh {}", k.logprob, f.logprob);
            assert_eq!(k.greedy, f.greedy, "request {i}");
        }
    }
    // the choices after the first of each context ran on kept rows
    let reused = warm.device_score_reused();
    assert!(reused > 0, "no request ran on kept rows: the test compared fresh with fresh");
    eprintln!("{} requests: kept = fresh, {reused} context positions reused", seqs.len());
}
