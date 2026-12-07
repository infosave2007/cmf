//! The compact anchor ring of the resident Embryo graph on Apple Metal (`CMF_EMBRYO_RING`):
//! in each storage (f16, q8, q8 keys + q4 values) the device agrees with the CPU path, which
//! rounds every inserted row to the same values; the chunked prefill (scalar warps and
//! simdgroup MMA) agrees with the per-position walk, also after the ring wraps; and the
//! device ring takes the compact size.

#![cfg(target_os = "macos")]

use cortiq_core::CmfModel;
use cortiq_engine::bounded::RingMode;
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

fn env(k: &str, v: Option<&str>) {
    unsafe {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

/// Logits of the last position of `ids` in a fresh pipeline with the ring `mode`.
fn logits(model: &Arc<CmfModel>, mode: RingMode, ids: &[u32]) -> (Vec<f32>, Option<(u64, u64)>) {
    env("CMF_EMBRYO_RING", Some(mode.name()));
    let mut p = Pipeline::from_model(model, greedy()).expect("pipeline");
    let lg = p.forward_ids(ids, None).expect("forward");
    (lg, p.device_state_bytes())
}

#[test]
fn metal_compact_ring_matches_cpu_rounding() {
    env("CMF_GPU", Some("1"));
    env("CMF_EMBRYO_RESIDENT", Some("1"));
    if !cortiq_engine::gpu::enabled_here() {
        eprintln!("embryo ring on Metal skipped: no device");
        return;
    }
    // FFN 1536 keeps the stack on the native Metal graph; window 128, one KV head of 64.
    let geom = embryo_synth::SynthGeom {
        inter: 1536,
        seed: 20261206,
        ..embryo_synth::SynthGeom::tiny_gdn_bounded()
    };
    let path = embryo_synth::synth_genome_path_f16(&geom);
    let model = Arc::new(CmfModel::open(&path).expect("open model"));
    let vocab = model.arch().vocab_size;
    let modes = [RingMode::F32, RingMode::F16, RingMode::Q8, RingMode::Q8kQ4v];
    // 72 positions fill part of the ring; 300 wrap it twice (the chunk path then walks per position).
    let lens = [72usize, 300];
    let ids: Vec<Vec<u32>> = lens.iter().map(|&n| embryo_synth::synth_ids(n, 31 + n as u64, vocab)).collect();

    // Device: chunks with scalar warps (SG=0), chunks with simdgroup MMA (SG=1), per-position walk.
    let mut dev = Vec::new();
    for &mode in &modes {
        let mut per_len = Vec::new();
        for x in &ids {
            env("CMF_EMBRYO_METAL_SG", Some("0"));
            env("CMF_EMBRYO_CHUNK", None);
            let (sg0, bytes) = logits(&model, mode, x);
            let (_, kv) = bytes.expect("the stack runs on the Metal graph");
            let want = mode.layer_bytes(geom.kvh, geom.window, geom.hd) * geom.anchor_layers.len();
            assert_eq!(kv as usize, want, "{}: device ring bytes", mode.name());
            env("CMF_EMBRYO_METAL_SG", None);
            let (sg1, _) = logits(&model, mode, x);
            env("CMF_EMBRYO_CHUNK", Some("0"));
            let (walk, _) = logits(&model, mode, x);
            env("CMF_EMBRYO_CHUNK", None);
            let (d0, d1) = (max_diff(&sg0, &walk), max_diff(&sg1, &walk));
            eprintln!("{} n={}: chunk SG=0 vs walk {d0:.3e}, SG=1 vs walk {d1:.3e}", mode.name(), x.len());
            assert!(d0 < 1e-4, "{} n={}: SG=0 chunks and walk differ by {d0}", mode.name(), x.len());
            // The MMA prefill forms K/V in f16 GEMMs, about 1e-3 off the scalar walk; a 4-bit value
            // code (a step of amax/7) can move one step on that difference.
            let tol1 = if mode == RingMode::Q8kQ4v { 2e-2 } else { 5e-3 };
            assert!(d1 < tol1, "{} n={}: SG=1 chunks and walk differ by {d1}", mode.name(), x.len());
            per_len.push(walk);
        }
        dev.push(per_len);
    }

    // CPU reference: the same rounding on insert.
    env("CMF_GPU", Some("0"));
    let mut cpu = Vec::new();
    for &mode in &modes {
        cpu.push(ids.iter().map(|x| logits(&model, mode, x).0).collect::<Vec<_>>());
    }
    env("CMF_EMBRYO_RING", None);

    for (mi, &mode) in modes.iter().enumerate() {
        for (li, x) in ids.iter().enumerate() {
            let same = max_diff(&dev[mi][li], &cpu[mi][li]);
            let vs_f32 = max_diff(&dev[mi][li], &cpu[0][li]);
            eprintln!(
                "{} n={}: Metal vs CPU same ring {same:.3e}, Metal vs CPU f32 ring {vs_f32:.3e}",
                mode.name(),
                x.len()
            );
            // The f32 ring gives 4e-6 here (the arithmetic of the two paths); a compact ring adds nothing.
            assert!(same < 1e-4, "{} n={}: Metal and CPU differ by {same}", mode.name(), x.len());
            if matches!(mode, RingMode::Q8 | RingMode::Q8kQ4v) {
                // The device applies the rounding itself: it sits closer to the CPU path that
                // rounds the same way than to the exact ring.
                assert!(same * 4.0 < vs_f32, "{} n={}: {same} vs {vs_f32}", mode.name(), x.len());
            }
        }
    }
}
