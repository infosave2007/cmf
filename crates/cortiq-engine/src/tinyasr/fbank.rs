//! Kaldi's 80-bin log-mel features as the packs were trained on: 25 ms Povey
//! windows every 10 ms, centred, pre-emphasis 0.97, 20 Hz to 7600 Hz.

use super::net::N_MEL;
use crate::gigaam::ops::{Shared, par};
use crate::pool::Pool;
use rustfft::num_complex::Complex;
use std::sync::Arc;

const WIN: usize = 400;
pub(crate) const HOP: usize = 160;
const FFT: usize = 512;

pub(crate) struct Fbank {
    window: Vec<f32>,
    /// per mel bin: its first frequency and weights
    bands: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn rustfft::Fft<f32>>,
}

impl Fbank {
    pub(crate) fn new() -> Self {
        let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
        let (lo, hi) = (mel(20.0), mel(7600.0));
        let step = (hi - lo) / (N_MEL + 1) as f64;
        let bands = (0..N_MEL)
            .map(|b| {
                let (l, c, r) = (lo + b as f64 * step, lo + (b + 1) as f64 * step, lo + (b + 2) as f64 * step);
                let w: Vec<f32> = (0..FFT / 2)
                    .map(|k| {
                        let m = mel(k as f64 * 16000.0 / FFT as f64);
                        ((m - l) / (c - l)).min((r - m) / (r - c)).max(0.0) as f32
                    })
                    .collect();
                let first = w.iter().position(|v| *v > 0.0).unwrap_or(0);
                let end = w.iter().rposition(|v| *v > 0.0).map_or(first, |i| i + 1);
                (first, w[first..end].to_vec())
            })
            .collect();
        let window = (0..WIN).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (WIN - 1) as f64).cos()).powf(0.85) as f32).collect();
        Self { window, bands, fft: rustfft::FftPlanner::<f32>::new().plan_fft_forward(FFT) }
    }

    pub(crate) fn frames(samples: usize) -> usize {
        (samples + HOP / 2) / HOP
    }

    /// `[frames, 80]`.
    pub(crate) fn features(&self, x: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let n = Self::frames(x.len());
        let mut out = vec![0f32; n * N_MEL];
        let op = Shared(out.as_mut_ptr());
        let len = x.len() as isize;
        par(pool, n, 128, &|a, b| {
            let mut buf = vec![Complex::new(0f32, 0f32); FFT];
            let mut scratch = vec![Complex::new(0f32, 0f32); self.fft.get_inplace_scratch_len()];
            let mut frame = [0f32; WIN];
            let mut power = [0f32; FFT / 2];
            for t in a..b {
                let from = (t * HOP + HOP / 2) as isize - (WIN / 2) as isize;
                for (i, v) in frame.iter_mut().enumerate() {
                    let mut at = from + i as isize;
                    // the ends are mirrored, a clip shorter than a window more than once
                    while at < 0 || at >= len {
                        at = if at < 0 { -1 - at } else { 2 * len - 1 - at };
                    }
                    *v = x[at as usize];
                }
                let mean = frame.iter().sum::<f32>() / WIN as f32;
                frame.iter_mut().for_each(|v| *v -= mean);
                for i in (1..WIN).rev() {
                    frame[i] -= 0.97 * frame[i - 1];
                }
                frame[0] -= 0.97 * frame[0];
                for (i, c) in buf.iter_mut().enumerate() {
                    *c = Complex::new(if i < WIN { frame[i] * self.window[i] } else { 0.0 }, 0.0);
                }
                self.fft.process_with_scratch(&mut buf, &mut scratch);
                for (p, c) in power.iter_mut().zip(&buf) {
                    *p = c.norm_sqr();
                }
                // SAFETY: frame `t` belongs to this range alone.
                let row = unsafe { op.slice(t * N_MEL, N_MEL) };
                for (v, (first, w)) in row.iter_mut().zip(&self.bands) {
                    let e: f32 = w.iter().zip(&power[*first..]).map(|(w, p)| w * p).sum();
                    *v = e.max(f32::EPSILON).ln();
                }
            }
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_lands_in_its_bin() {
        let f = Fbank::new();
        let x: Vec<f32> = (0..16000).map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 16000.0).sin() * 0.3).collect();
        let m = f.features(&x, None);
        assert_eq!(m.len(), 100 * N_MEL);
        let row = &m[50 * N_MEL..51 * N_MEL];
        let peak = (0..N_MEL).max_by(|a, b| row[*a].total_cmp(&row[*b])).unwrap();
        // 1000 Hz is mel 999.9 of 31.7 … 2787.6 in 81 steps
        assert!((27..=29).contains(&peak), "{peak}");
        assert_eq!(f.features(&[0.1; 100], None).len(), N_MEL);
        assert!(f.features(&[], None).is_empty());
    }
}
