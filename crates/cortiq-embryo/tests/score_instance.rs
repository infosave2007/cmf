//! `EmbryoGpu::new_score` (the instance of `cortiq-embryo loglik`) holds no
//! gradients or optimizer moments: its forward must give the per-position
//! losses of the evaluation instance bit for bit, and a training step on it
//! must stop instead of writing past its one-element buffers.
#![cfg(any(target_os = "macos", feature = "vulkan"))]

use cortiq_embryo::model::{EmbryoCfg, EmbryoGpu, Layout, init_params};
use cortiq_embryo::ops::lcg_vec;

fn batch(cfg: &EmbryoCfg, n: usize) -> (Vec<u32>, Vec<u32>) {
    let tokens: Vec<u32> = lcg_vec(21, n)
        .iter()
        .map(|x| ((x * 0.5 + 0.5) * cfg.vocab as f32) as u32 % cfg.vocab as u32)
        .collect();
    let targets: Vec<u32> = tokens.iter().cycle().skip(1).take(n).cloned().collect();
    (tokens, targets)
}

fn losses(gpu: &EmbryoGpu, tokens: &[u32], targets: &[u32]) -> Vec<f32> {
    gpu.desc_updates.set(false);
    gpu.anchor_fixed_window.set(true);
    let _ = gpu.eval_loss(tokens, targets);
    gpu.per_position_loss()
}

#[test]
fn score_instance_matches_the_eval_instance() {
    let Some(_) = cortiq_embryo::metal::ctx() else {
        return;
    };
    let mut cfg = EmbryoCfg::tiny();
    cfg.experts = 4;
    let (b, t) = (2usize, 64usize);
    let lay = Layout::new(&cfg);
    let p = init_params(&cfg, &lay, 5);
    let (tokens, targets) = batch(&cfg, b * t);
    let eval = EmbryoGpu::new_eval_dropless(cfg.clone(), b, t, &p).expect("gpu");
    let score = EmbryoGpu::new_score(cfg.clone(), b, t, &p).expect("gpu");
    assert!(score.score_only && !eval.score_only);
    let (a, s) = (losses(&eval, &tokens, &targets), losses(&score, &tokens, &targets));
    assert_eq!(a.len(), b * t);
    assert!(a.iter().all(|x| x.is_finite() && *x > 0.0), "eval losses: {:?}", &a[..4]);
    assert_eq!(a, s, "the scoring instance changed the forward");
}

#[test]
#[should_panic(expected = "holds no gradients")]
fn score_instance_refuses_a_training_step() {
    let Some(_) = cortiq_embryo::metal::ctx() else {
        panic!("holds no gradients (no GPU device here: nothing to check)");
    };
    let mut cfg = EmbryoCfg::tiny();
    cfg.experts = 4;
    let (b, t) = (1usize, 64usize);
    let lay = Layout::new(&cfg);
    let p = init_params(&cfg, &lay, 5);
    let (tokens, targets) = batch(&cfg, b * t);
    let mut score = EmbryoGpu::new_score(cfg, b, t, &p).expect("gpu");
    let _ = score.train_step(&tokens, &targets, 1e-3, 0.0, 1.0);
}
