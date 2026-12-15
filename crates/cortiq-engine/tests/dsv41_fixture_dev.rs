//! DeepSeek-V4.1 regression fixture on the wgpu stack (`gpu_wgpu::dsv41_dev`).
//!
//!     CMF_GPU=wgpu cargo test -p cortiq-engine --features gpu --test dsv41_fixture_dev -- --nocapture
//!
//! The five-layer checkpoint of `dsv41_fixture.rs` (`Fixture::build_tiled`:
//! the stack takes tiles only) against the f64 reference: a token at a time,
//! prompt calls, a step back, two sequences by turns, with every expert on the
//! device and with the experts streamed through slots, and tokens drafted by the
//! file's drafter. Runs with `CMF_GPU`
//! exported only.

#![cfg(feature = "gpu")]
// The fixture's `json!` config nests past the default macro depth.
#![recursion_limit = "256"]

#[path = "common/dsv41_fixture.rs"]
mod dsv41_fixture;

use cortiq_engine::dsv41::{self, Dsv41Cfg, Dsv41Globals, Dsv41Layer, Dsv41State, EngramHash};
use dsv41_fixture::*;

struct Stack {
    globals: Dsv41Globals,
    layers: Vec<Dsv41Layer>,
    cfg: Dsv41Cfg,
    hash: Option<EngramHash>,
}

impl Stack {
    fn open(fx: &Fixture, tag: &str) -> Self {
        let model = fx.open(tag);
        let source = model.arch().deepseek_v41.clone().expect("source config");
        let (cfg, n) = Dsv41Cfg::from_source(&source, model.arch()).expect("parse cfg");
        let (globals, layers, hash) = dsv41::load(&model, &cfg, n, fx.token_map()).expect("load layers");
        Self { globals, layers, cfg, hash }
    }

    fn state(&self) -> Dsv41State {
        Dsv41State::new(&self.cfg, self.hash.clone())
    }

    fn token(&self, st: &mut Dsv41State, t: u32, p: usize) -> Vec<f32> {
        let mut lg = Vec::new();
        dsv41::forward_token(&self.globals, &self.layers, &self.cfg, st, t, p, None, &mut lg);
        assert!(st.window.iter().all(Vec::is_empty), "the host ran position {p}");
        lg
    }

    fn all(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let (mut st, mut lg) = (self.state(), Vec::new());
        assert!(
            dsv41::forward_all(&self.globals, &self.layers, &self.cfg, &mut st, tokens, None, &mut lg),
            "the card did not take {} rows",
            tokens.len()
        );
        lg.chunks(VOCAB).map(<[f32]>::to_vec).collect()
    }
}

fn check(label: &str, got: &[Vec<f32>], want: &[Vec<f64>]) {
    assert!(got.iter().flatten().all(|v| v.is_finite()), "[{label}] non-finite logits");
    let errs = per_position(got, want);
    let (med, (worst, at), agree) = (median(&errs), worst_rel(got, want), argmax_agree(got, want));
    println!("dsv41 wgpu [{label}]: median {med:.3e}, worst {worst:.3e} at {at}, argmax {agree}/{} [{}]", got.len(), fmt_errs(&errs));
    // the wgpu fixture's median (`common/dsv41_gpu.rs`); the worst position is
    // the host's bound: 40 positions meet more one-step BF16 flips than its 12
    assert!(med < 2.5e-2, "[{label}] median {med:.3e}");
    assert!(worst < 0.25, "[{label}] worst {worst:.3e} at {at}");
    assert!(agree + 1 + got.len() / 16 >= got.len(), "[{label}] argmax {agree}/{}", got.len());
}

#[test]
fn wgpu_stack_tracks_f64_reference() {
    if !cortiq_engine::gpu_wgpu::selected_and_up().unwrap_or(false) {
        eprintln!("skipped: CMF_GPU=wgpu runs it");
        return;
    }
    // SAFETY: the only test of this binary, before any engine thread reads them
    unsafe { std::env::set_var("CMF_DSV41_CTX", "1024") };
    let fx = Fixture::build_tiled(RELEASE_COMPRESSED_VOCAB);
    let long: Vec<u32> = (0..40).map(|i| if i < TOKENS.len() { TOKENS[i] } else { (i as u32 * 29 + 7) % VOCAB as u32 }).collect();
    let want = reference_logits(&fx, &long, RefOpts::cortiq());
    for streamed in [false, true] {
        // SAFETY: as above, no thread of the engine reads them meanwhile
        unsafe {
            std::env::set_var("CMF_DSV41_STREAM", if streamed { "1" } else { "0" });
            std::env::set_var("CMF_DSV41_SPEC", "0");
        };
        let s = Stack::open(&fx, if streamed { "wgpu-stream" } else { "wgpu" });
        let tag = |t: &str| format!("{t}{}", if streamed { ", streamed" } else { "" });
        let mut st = s.state();
        let serial: Vec<Vec<f32>> = long.iter().enumerate().map(|(p, &t)| s.token(&mut st, t, p)).collect();
        check(&tag("a token at a time"), &serial, &want);
        // back by a few positions and on again
        let back: Vec<Vec<f32>> = (36..40).map(|p| s.token(&mut st, long[p], p)).collect();
        assert!(back == serial[36..], "[{}] a step back changes the logits", tag("a step back"));
        check(&tag("a call of 12 rows"), &s.all(&long[..12]), &want[..12]);
        check(&tag("a call of 40 rows"), &s.all(&long), &want);
        let (mut st, mut lg) = (s.state(), Vec::new());
        dsv41::forward_chunk(&s.globals, &s.layers, &s.cfg, &mut st, &long[..33], 0, None, &mut lg);
        let mut tail = vec![lg];
        for p in 33..long.len() {
            tail.push(s.token(&mut st, long[p], p));
        }
        check(&tag("33 rows, then tokens"), &tail, &want[32..]);
        // two sequences by turns: each starts over on the device from its tokens
        let (mut a, mut b) = (s.state(), s.state());
        let mut got = Vec::new();
        for (p, &t) in long[..8].iter().enumerate() {
            got.push(s.token(&mut a, t, p));
            s.token(&mut b, long[p + 1], p);
        }
        check(&tag("two sequences by turns"), &got, &want[..8]);
        drop((a, b, st, s));
        // every token's call takes three drafts; the text follows 0 to 3 of them
        // SAFETY: as above
        unsafe { std::env::set_var("CMF_DSV41_SPEC", "3") };
        let s = Stack::open(&fx, if streamed { "wgpu-stream-drafts" } else { "wgpu-drafts" });
        let mut text = long[..9].to_vec();
        for round in 0..9usize {
            for _ in 0..round % 4 {
                text.push(fx.drafted(text[text.len() - 1]));
            }
            text.push((round as u32 * 13 + 5) % VOCAB as u32);
        }
        let want = reference_logits(&fx, &text, RefOpts::cortiq());
        let mut st = s.state();
        let got: Vec<Vec<f32>> = text.iter().enumerate().map(|(p, &t)| s.token(&mut st, t, p)).collect();
        let [rounds, drafts, held] = st.draft_counts();
        println!("dsv41 wgpu [{}]: {rounds} rounds, {drafts} drafts, {held} held", tag("drafts"));
        check(&tag("drafts"), &got, &want);
        assert!(rounds >= 15 && held >= 9, "{rounds} rounds, {held} drafts held");
    }
}
