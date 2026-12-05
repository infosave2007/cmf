//! Parity of the loop's two modules with the PyTorch reference on the real
//! adapter. Not a unit test: it needs files that are not in the repository,
//! so it runs only when `CMF_QWEN_LOOP_PARITY` names a directory holding
//!
//! * `q.loop.cmf`, the converted adapter (the stand-in main path is `q.cmf`
//!   in the same directory; that file does not have to exist);
//! * `anchor.f32`, `s0.f32`, `entry_t2.f32`, `entry_t3_p1.f32`,
//!   `mix15_in.f32`, `mix15_out.f32`, `s1_t3.f32`, `entry_t3_p2.f32`: the
//!   reference's hook dumps, `[4, 8192]` little-endian f32 each (the last
//!   four positions of one document).
//!
//! The reference computes in f32 on the card, this module sums in f64, so
//! the two agree to rounding, not bitwise: the bound is on the largest
//! difference relative to the row's RMS.

use std::path::{Path, PathBuf};

use crate::qwen4_loop::{Base, LoopAdapter};

fn read(dir: &Path, name: &str) -> Vec<f32> {
    let b = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Largest |a - b| over the row, relative to the RMS of `b`.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let rms = (b.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / b.len() as f64).sqrt();
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max) / rms.max(1e-12)
}

#[test]
fn modules_match_the_reference_on_the_real_adapter() {
    let Ok(dir) = std::env::var("CMF_QWEN_LOOP_PARITY") else {
        eprintln!("skipped: CMF_QWEN_LOOP_PARITY is not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let base = Base { hidden: 2048, hc: 4, layers: 40, ple_layers: &[1] };
    let main = dir.join("q.cmf");
    let t2 = LoopAdapter::load_at(&main, &base, Some("2"), None).unwrap().unwrap();
    let t3 = LoopAdapter::load_at(&main, &base, Some("3"), None).unwrap().unwrap();
    let n = 4 * 2048;
    let anchor = read(&dir, "anchor.f32");
    let s0 = read(&dir, "s0.f32");
    let s1 = read(&dir, "s1_t3.f32");
    let want_e2 = read(&dir, "entry_t2.f32");
    let want_e31 = read(&dir, "entry_t3_p1.f32");
    let want_e32 = read(&dir, "entry_t3_p2.f32");
    let mix_in = read(&dir, "mix15_in.f32");
    let want_mix = read(&dir, "mix15_out.f32");
    let rows = anchor.len() / n;
    assert!(rows >= 1 && anchor.len() == rows * n);
    let m15 = t3.mixer_at(15).expect("a mixer before layer 15");
    let mut worst = [0.0f64; 4];
    // How far the module moves its input, so that "matches" is not "both are the identity".
    let mut moved = [0.0f64; 4];
    for r in 0..rows {
        let s = r * n..(r + 1) * n;
        let mut out = vec![0.0f32; n];
        t2.entry(1, &anchor[s.clone()], &s0[s.clone()], &mut out);
        worst[0] = worst[0].max(rel(&out, &want_e2[s.clone()]));
        moved[0] = moved[0].max(rel(&anchor[s.clone()], &want_e2[s.clone()]));
        t3.entry(1, &anchor[s.clone()], &s0[s.clone()], &mut out);
        worst[1] = worst[1].max(rel(&out, &want_e31[s.clone()]));
        moved[1] = moved[1].max(rel(&anchor[s.clone()], &want_e31[s.clone()]));
        t3.entry(2, &anchor[s.clone()], &s1[s.clone()], &mut out);
        worst[2] = worst[2].max(rel(&out, &want_e32[s.clone()]));
        moved[2] = moved[2].max(rel(&anchor[s.clone()], &want_e32[s.clone()]));
        let mut x = mix_in[s.clone()].to_vec();
        t3.mix(1, m15, &s0[s.clone()], &mut x);
        worst[3] = worst[3].max(rel(&x, &want_mix[s.clone()]));
        moved[3] = moved[3].max(rel(&mix_in[s.clone()], &want_mix[s.clone()]));
    }
    eprintln!("loop parity over {rows} rows, max |d| / rms: entry T2 {:.3e}, entry T3 p1 {:.3e}, entry T3 p2 {:.3e}, mixer 15 {:.3e}", worst[0], worst[1], worst[2], worst[3]);
    eprintln!("the modules move their input by: {:.3e}, {:.3e}, {:.3e}, {:.3e}", moved[0], moved[1], moved[2], moved[3]);
    for (w, m) in worst.iter().zip(&moved) {
        assert!(*w < 1e-5, "the module is {w:.3e} off the reference");
        assert!(*m > 20.0 * *w, "the reference moves its input by {m:.3e}, the error is {w:.3e}: the check tells nothing");
    }
}
