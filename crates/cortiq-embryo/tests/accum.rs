#![cfg(all(feature = "vulkan", not(target_os = "macos")))]
//! Gradient accumulation (`birth --accum K`): K micro-batches of B/K rows
//! summed in the arena gradient give the mean gradient of one batch of B rows
//! (unequal valid-target counts weighted by their counts), and the routing
//! descriptors' update pooled over the micro-batches equals the update of one
//! pass over the whole batch. Full f32 GEMMs (`CMF_CUDA_TF32=0`): only the
//! order of the sums differs between the two forms.

use cortiq_embryo::model::{EmbryoCfg, EmbryoGpu, Layout, Mixer, init_params};

/// GDN mixer, four routed experts, a bounded anchor with sinks (the 340M's
/// operator families at toy size).
fn cfg() -> EmbryoCfg {
    let mut cfg = EmbryoCfg::tiny();
    cfg.experts = 4;
    cfg.anchor_window = 16;
    cfg.anchor_sink = 2;
    cfg.mixer = Mixer::Gdn;
    cfg.gdn_heads = 2;
    cfg.gdn_dk = 32;
    cfg.gdn_dv = 32;
    cfg
}

fn toks(vocab: usize, seed: u64, n: usize) -> Vec<u32> {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 33) % vocab as u64) as u32
        })
        .collect()
}

fn exact_f32() {
    // read once, when the first test creates the device context
    unsafe { std::env::set_var("CMF_CUDA_TF32", "0") };
}

/// `want` against `got · scale`, element by element, relative to `want`'s largest.
fn close(want: &[f32], got: &[f32], scale: f32, what: &str) {
    assert_eq!(want.len(), got.len(), "{what}: lengths");
    let top = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    let worst = want.iter().zip(got).fold(0f32, |m, (a, b)| m.max((a - b * scale).abs()));
    // an all-zero `want` (e.g. the subspaces no step touches) must stay exactly zero
    assert!(worst <= 1e-4 * top + if top > 0.0 { 1e-7 } else { 0.0 }, "{what}: max |diff| {worst:e} against max |want| {top:e}");
}

#[test]
fn two_micro_batches_sum_to_the_batch_gradient() {
    exact_f32();
    let cfg = cfg();
    let params = init_params(&cfg, &Layout::new(&cfg), 5);
    let t = 64;
    let tokens = toks(cfg.vocab, 1, 2 * t);
    let mut targets = toks(cfg.vocab, 2, 2 * t);
    // unequal valid counts: the second row's last 40 targets masked
    for x in &mut targets[t + 24..] {
        *x = u32::MAX;
    }
    let mut one = EmbryoGpu::new_eval_dropless(cfg.clone(), 2, t, &params).expect("GPU adapter");
    one.desc_updates.set(false);
    let loss = one.grad_step(&tokens, &targets);
    let want = one.g.to_vec();

    let mut acc = EmbryoGpu::new_eval_dropless(cfg.clone(), 1, t, &params).expect("GPU adapter");
    acc.desc_updates.set(false);
    acc.accum_enable();
    let (l1, n1) = acc.accum_micro(&tokens[..t], &targets[..t], true);
    let (l2, n2) = acc.accum_micro(&tokens[t..], &targets[t..], false);
    assert_eq!((n1, n2), (64, 24));
    let mean_loss = (l1 as f64 * n1 as f64 + l2 as f64 * n2 as f64) / (n1 + n2) as f64;
    assert!((mean_loss - loss as f64).abs() < 1e-5, "loss {loss} against the micro-batches' {mean_loss}");
    // g = (n1/n2)·g1 + g2 (the sum in the last micro-batch's normalisation):
    // the batch's mean gradient is g · n2 / (n1 + n2)
    close(&want, &acc.g.to_vec(), n2 as f32 / (n1 + n2) as f32, "accumulated gradient");
}

#[test]
fn pooled_descriptor_update_matches_one_pass() {
    exact_f32();
    let cfg = cfg();
    let params = init_params(&cfg, &Layout::new(&cfg), 9);
    let t = 64;
    let tokens = toks(cfg.vocab, 3, 2 * t);
    let targets = toks(cfg.vocab, 4, 2 * t);
    let mut one = EmbryoGpu::new_eval_dropless(cfg.clone(), 2, t, &params).expect("GPU adapter");
    let mut acc = EmbryoGpu::new_eval_dropless(cfg.clone(), 1, t, &params).expect("GPU adapter");
    // the same seeded descriptors in both (neither seeds μ from its own rows)
    let d: Vec<(String, Vec<f32>)> = one.desc_host().into_iter().map(|(n, x)| (n.to_string(), x)).collect();
    one.set_desc(&d);
    acc.set_desc(&d);
    // one pass: each layer's forward updates μ and the balancing bias over both rows
    one.grad_step(&tokens, &targets);
    acc.accum_enable();
    acc.accum_micro(&tokens[..t], &targets[..t], true);
    acc.accum_micro(&tokens[t..], &targets[t..], false);
    // the micro-batches leave the descriptors as they were until the step's end
    for ((name, before), (_, now)) in d.iter().zip(acc.desc_host()) {
        assert_eq!(before, &now, "{name} moved before the step's end");
    }
    acc.accum_apply(0.0, 0.0, 1.0, 2 * t);
    for ((name, want), (_, got)) in one.desc_host().iter().zip(acc.desc_host()) {
        close(want, &got, 1.0, name);
    }
}

/// The host reference of `subspace_cov_add`: per (layer, expert) Σ over the
/// expert's first min(count, cap) slots of (x − μ)(x − μ)ᵀ, and those counts.
fn host_cov(g: &EmbryoGpu) -> (Vec<f32>, Vec<u32>) {
    let (ne, h, nl, cap) = (g.cfg.experts, g.cfg.hidden, g.cfg.layers, g.moe_cap);
    let mu = g.desc.mu.to_vec();
    let counts: Vec<u32> = g.routing_counts().into_iter().flatten().map(|n| n.min(cap as u32)).collect();
    let mut cov = vec![0f32; nl * ne * h * h];
    for l in 0..nl {
        let hg = g.moe[l].hg.to_vec();
        for e in 0..ne {
            let blk = &mut cov[(l * ne + e) * h * h..(l * ne + e + 1) * h * h];
            for r in 0..counts[l * ne + e] as usize {
                let x: Vec<f64> = (0..h).map(|c| (hg[(e * cap + r) * h + c] - mu[(l * ne + e) * h + c]) as f64).collect();
                for i in 0..h {
                    for j in 0..h {
                        blk[i * h + j] += (x[i] * x[j]) as f32;
                    }
                }
            }
        }
    }
    (cov, counts)
}

#[test]
fn pooled_subspace_covariance_matches_one_pass() {
    exact_f32();
    let cfg = cfg();
    let params = init_params(&cfg, &Layout::new(&cfg), 13);
    let t = 64;
    let tokens = toks(cfg.vocab, 5, 2 * t);
    let targets = toks(cfg.vocab, 6, 2 * t);
    let mut one = EmbryoGpu::new_eval_dropless(cfg.clone(), 2, t, &params).expect("GPU adapter");
    let mut acc = EmbryoGpu::new_eval_dropless(cfg.clone(), 1, t, &params).expect("GPU adapter");
    let d: Vec<(String, Vec<f32>)> = one.desc_host().into_iter().map(|(n, x)| (n.to_string(), x)).collect();
    one.set_desc(&d);
    acc.set_desc(&d);
    one.desc_updates.set(false);
    acc.desc_updates.set(false);
    one.grad_step(&tokens, &targets);
    let mut want = (Vec::new(), Vec::new());
    one.subspace_cov_add(&mut want);
    // the GPU's covariance sums the routed rows only (moe_center zeroes the slots past the count)
    let host = host_cov(&one);
    assert_eq!(want.1, host.1, "rows per (layer, expert)");
    close(&host.0, &want.0, 1.0, "routed-input covariance against the host");
    acc.accum_enable();
    let mut got = (Vec::new(), Vec::new());
    acc.accum_micro(&tokens[..t], &targets[..t], true);
    acc.subspace_cov_add(&mut got);
    acc.accum_micro(&tokens[t..], &targets[t..], false);
    acc.subspace_cov_add(&mut got);
    assert_eq!(want.1, got.1, "rows per (layer, expert)");
    close(&want.0, &got.0, 1.0, "pooled routed-input covariance");
}

/// `sft --train-only` puts the frozen ranges back after every step with a partial write: the device must
/// take the range and keep what it computed everywhere else.
#[test]
fn a_partial_write_keeps_the_rest_of_the_device_copy() {
    exact_f32();
    let cfg = cfg();
    let params = init_params(&cfg, &Layout::new(&cfg), 21);
    let t = 64;
    let (tokens, targets) = (toks(cfg.vocab, 7, t), toks(cfg.vocab, 8, t));
    let mut gpu = EmbryoGpu::new_eval_dropless(cfg, 1, t, &params).expect("GPU adapter");
    gpu.accum_enable();
    let (_, n) = gpu.accum_micro(&tokens, &targets, true);
    gpu.accum_apply(1e-2, 0.0, 1.0, n);
    gpu.p.write_at(7, &params[7..40]);
    let after = gpu.p.to_vec();
    assert_eq!(after[7..40], params[7..40]);
    assert_ne!(after[40..], params[40..], "the step itself is lost");
}
