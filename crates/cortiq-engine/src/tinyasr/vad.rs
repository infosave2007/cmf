//! Voice activity: Silero VAD (MIT) — a speech probability for every 32 ms
//! of 16 kHz audio — and the cutting of a recording into speech stretches.
//!
//! The network is a 256-point spectrum, four short convolutions over the
//! four frames of a window, and an LSTM cell carried from window to window.
//! Only the cell is sequential, so a long recording is read in stretches by
//! all threads at once, each stretch entered a few seconds early.

use crate::gigaam::ops::{self, Shared, par};
use crate::pool::Pool;
use crate::qtensor::sgemm_public;
use cortiq_core::CmfModel;
use rustfft::num_complex::Complex;
use std::sync::Arc;

/// Samples of a step and of the past put before it.
pub const STEP: usize = 512;
const PAST: usize = 64;
const FFT: usize = 256;
const HOP: usize = 128;
const BINS: usize = FFT / 2 + 1;
/// Steps a stretch is entered before its first one.
const WARM: usize = 94;
/// Steps of a stretch, and of what its convolutions take at once.
const STRETCH: usize = 940;
const BLOCK: usize = 32;

#[derive(Clone, Debug)]
pub struct Settings {
    /// speech begins at a step this likely …
    pub on: f32,
    /// … and ends when steps stay below this
    pub off: f32,
    /// a pause shorter than this does not end speech, seconds
    pub min_silence: f64,
    /// shorter speech is dropped
    pub min_speech: f64,
    /// sound kept around speech
    pub pad: f64,
    /// neighbours closer than this share a segment …
    pub merge_gap: f64,
    /// … of at most this length
    pub max_segment: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self { on: 0.5, off: 0.35, min_silence: 0.3, min_speech: 0.1, pad: 0.3, merge_gap: 1.6, max_segment: 24.0 }
    }
}

struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    ci: usize,
    co: usize,
    stride: usize,
}

pub struct Vad {
    window: Vec<f32>,
    fft: Arc<dyn rustfft::Fft<f32>>,
    convs: Vec<Conv>,
    hidden: usize,
    ih: Vec<f32>,
    hh: Vec<f32>,
    bias: Vec<f32>,
    out: Vec<f32>,
    out_b: f32,
}

impl Vad {
    /// The names its tensors have in a file.
    pub const PREFIX: &str = "vad.";

    pub fn load(m: &CmfModel) -> Result<Self, String> {
        let get = |n: &str| crate::gigaam::tensor_f32(m, &format!("{}{n}", Self::PREFIX));
        let mut convs = Vec::new();
        for (i, stride) in [1usize, 2, 2, 1].into_iter().enumerate() {
            let (w, b) = (get(&format!("encoder.{i}.reparam_conv.weight"))?, get(&format!("encoder.{i}.reparam_conv.bias"))?);
            let co = b.len();
            let ci = w.len() / (3 * co);
            // [co][ci][3] → [co][3][ci]
            let mut last = vec![0f32; w.len()];
            for o in 0..co {
                for c in 0..ci {
                    for k in 0..3 {
                        last[(o * 3 + k) * ci + c] = w[(o * ci + c) * 3 + k];
                    }
                }
            }
            convs.push(Conv { w: last, b, ci, co, stride });
        }
        let mut bias = get("decoder.rnn.bias_ih")?;
        ops::axpy(&mut bias, 1.0, &get("decoder.rnn.bias_hh")?);
        let hidden = bias.len() / 4;
        if convs[0].ci != BINS || convs[3].co != hidden {
            return Err("the voice activity model has an unexpected shape".into());
        }
        Ok(Self {
            window: (0..FFT).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / FFT as f32).cos()).collect(),
            fft: rustfft::FftPlanner::<f32>::new().plan_fft_forward(FFT),
            convs,
            hidden,
            ih: get("decoder.rnn.weight_ih")?,
            hh: get("decoder.rnn.weight_hh")?,
            bias,
            out: get("decoder.decoder.2.weight")?,
            out_b: get("decoder.decoder.2.bias")?[0],
        })
    }

    /// A speech probability for every [`STEP`] samples, the last step filled up with silence.
    pub fn probabilities(&self, x: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let n = x.len().div_ceil(STEP);
        let mut out = vec![0f32; n];
        let op = Shared(out.as_mut_ptr());
        let parts = n.div_ceil(STRETCH);
        par(pool, parts, 1, &|a, b| {
            for part in a..b {
                let (from, to) = (part * STRETCH, ((part + 1) * STRETCH).min(n));
                let warm = from.saturating_sub(WARM);
                let p = self.stretch(x, warm, to);
                // SAFETY: steps from..to belong to this stretch alone.
                unsafe { op.slice(from, to - from) }.copy_from_slice(&p[from - warm..]);
            }
        });
        out
    }

    /// Magnitudes of a step's four frames, `[4][BINS]`: two real transforms in one complex.
    fn spectrum(&self, x: &[f32], step: usize, buf: &mut [Complex<f32>], scratch: &mut [Complex<f32>], out: &mut [f32]) {
        let mut frame = [0f32; PAST + STEP + 64];
        let (start, end) = (step * STEP, ((step + 1) * STEP).min(x.len()));
        let past = start.min(PAST);
        frame[PAST - past..PAST + end - start].copy_from_slice(&x[start - past..end]);
        // the window's end is reflected
        for i in 0..64 {
            frame[PAST + STEP + i] = frame[PAST + STEP - 2 - i];
        }
        for (t, out) in out.chunks_exact_mut(2 * BINS).enumerate() {
            let (a, b) = (&frame[2 * t * HOP..][..FFT], &frame[(2 * t + 1) * HOP..][..FFT]);
            for (((c, a), b), w) in buf.iter_mut().zip(a).zip(b).zip(&self.window) {
                *c = Complex::new(a * w, b * w);
            }
            self.fft.process_with_scratch(buf, scratch);
            let (one, two) = out.split_at_mut(BINS);
            for k in 0..BINS {
                // Z = A + iB with A and B the transforms of real rows
                let (z, y) = (buf[k], buf[(FFT - k) % FFT].conj());
                one[k] = ((z + y) * 0.5).norm();
                two[k] = ((z - y) * 0.5).norm();
            }
        }
    }

    fn stretch(&self, x: &[f32], from: usize, to: usize) -> Vec<f32> {
        let mut buf = vec![Complex::new(0f32, 0f32); FFT];
        let mut scratch = vec![Complex::new(0f32, 0f32); self.fft.get_inplace_scratch_len()];
        let (h, n) = (self.hidden, to - from);
        let mut gates = vec![0f32; n * 4 * h];
        let (mut patch, mut y) = (Vec::new(), Vec::new());
        // everything but the cell looks at one step only, so many go through each product together
        for (b, gates) in gates.chunks_mut(BLOCK * 4 * h).enumerate() {
            let steps = gates.len() / (4 * h);
            let (mut cur, mut len) = (vec![0f32; steps * 4 * BINS], 4usize);
            for (i, spec) in cur.chunks_exact_mut(4 * BINS).enumerate() {
                self.spectrum(x, from + b * BLOCK + i, &mut buf, &mut scratch, spec);
            }
            for c in &self.convs {
                let m = (len - 1) / c.stride + 1;
                patch.clear();
                patch.resize(steps * m * 3 * c.ci, 0f32);
                for (i, p) in patch.chunks_exact_mut(3 * c.ci).enumerate() {
                    let (step, t) = (i / m, i % m);
                    for k in 0..3 {
                        let at = t * c.stride + k;
                        if at >= 1 && at <= len {
                            p[k * c.ci..(k + 1) * c.ci].copy_from_slice(&cur[(step * len + at - 1) * c.ci..][..c.ci]);
                        }
                    }
                }
                y.clear();
                y.resize(steps * m * c.co, 0f32);
                sgemm_public(steps * m, c.co, 3 * c.ci, 1.0, &patch, 3 * c.ci, &c.w, 3 * c.ci, true, &mut y, c.co);
                for row in y.chunks_exact_mut(c.co) {
                    row.iter_mut().zip(&c.b).for_each(|(v, b)| *v = (*v + b).max(0.0));
                }
                std::mem::swap(&mut cur, &mut y);
                len = m;
            }
            debug_assert_eq!(len, 1);
            sgemm_public(steps, 4 * h, h, 1.0, &cur, h, &self.ih, h, true, gates, 4 * h);
        }
        let (mut hs, mut cs, mut back) = (vec![0f32; h], vec![0f32; h], vec![0f32; 4 * h]);
        gates
            .chunks_exact_mut(4 * h)
            .map(|g| {
                ops::dot_rows(&self.hh, h, &hs, 1, &mut back, 4 * h);
                ops::axpy(g, 1.0, &back);
                ops::axpy(g, 1.0, &self.bias);
                super::decode::lstm_step(&mut cs, &mut hs, g);
                let p = self.out_b + self.out.iter().zip(&hs).map(|(w, h)| w * h.max(0.0)).sum::<f32>();
                1.0 / (1.0 + ops::exp_f(-p))
            })
            .collect()
    }
}

/// Speech stretches in seconds, before padding.
pub fn stretches(p: &[f32], s: &Settings) -> Vec<(f64, f64)> {
    let step = STEP as f64 / super::SR as f64;
    let (quiet, least) = ((s.min_silence / step).round().max(1.0) as usize, (s.min_speech / step).round() as usize);
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut open: Option<(usize, usize)> = None;
    for (i, &v) in p.iter().enumerate() {
        match &mut open {
            None if v >= s.on => open = Some((i, i + 1)),
            None => {}
            Some((from, last)) => {
                if v >= s.off {
                    *last = i + 1;
                } else if i + 1 - *last >= quiet {
                    if *last - *from >= least {
                        out.push((*from, *last));
                    }
                    open = None;
                }
            }
        }
    }
    if let Some((from, last)) = open.filter(|(a, b)| b - a >= least) {
        out.push((from, last));
    }
    out.into_iter().map(|(a, b)| (a as f64 * step, b as f64 * step)).collect()
}

/// Cut stretches longer than `s.max_segment` at their least speech-like step.
pub fn split_long(spans: Vec<(f64, f64)>, p: &[f32], s: &Settings) -> Vec<(f64, f64)> {
    let step = STEP as f64 / super::SR as f64;
    let mut out = Vec::new();
    let mut todo: Vec<(f64, f64)> = spans.into_iter().rev().collect();
    while let Some((a, b)) = todo.pop() {
        if b - a <= s.max_segment {
            out.push((a, b));
            continue;
        }
        // somewhere in the last two thirds of what one segment can hold
        let (lo, hi) = (((a + s.max_segment / 3.0) / step) as usize, ((a + s.max_segment) / step) as usize);
        let hi = hi.min(p.len()).max(lo + 1);
        let at = (lo..hi).min_by(|x, y| p[*x].total_cmp(&p[*y]).then(y.cmp(x))).unwrap_or(lo);
        let cut = ((at as f64 + 0.5) * step).clamp(a + step, b - step);
        todo.push((cut, b));
        todo.push((a, cut));
    }
    out
}

/// Pad stretches and join close neighbours of one language into segments.
/// `same(i, j)` says whether stretches `i` and `j` may share one.
pub fn segments(spans: &[(f64, f64)], total: f64, s: &Settings, same: impl Fn(usize, usize) -> bool) -> Vec<(f64, f64, usize)> {
    let mut out: Vec<(f64, f64, usize)> = Vec::new();
    for (i, &(a, b)) in spans.iter().enumerate() {
        if let Some(l) = out.last_mut().filter(|l| a - l.1 <= s.merge_gap && b - l.0 <= s.max_segment && same(l.2, i)) {
            l.1 = b;
            continue;
        }
        out.push((a, b, i));
    }
    // half of the pause at most: a sound belongs to one segment
    let bare = out.clone();
    for (i, o) in out.iter_mut().enumerate() {
        let before = if i == 0 { o.0 } else { (o.0 - bare[i - 1].1) / 2.0 };
        let after = bare.get(i + 1).map_or(total - o.1, |n| (n.0 - o.1) / 2.0);
        o.0 -= s.pad.min(before.max(0.0));
        o.1 += s.pad.min(after.max(0.0));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steps(spans: &[(usize, usize)], n: usize) -> Vec<f32> {
        (0..n).map(|i| if spans.iter().any(|(a, b)| i >= *a && i < *b) { 0.9 } else { 0.05 }).collect()
    }

    #[test]
    fn speech_is_found_and_joined_by_language() {
        let s = Settings::default();
        let p = steps(&[(10, 60), (63, 100), (130, 200), (400, 401)], 500);
        let spans = stretches(&p, &s);
        assert_eq!(spans.len(), 2, "a short pause does not cut, one step is no speech");
        let one = segments(&spans, 16.0, &s, |_, _| true);
        assert_eq!(one.len(), 1);
        let two = segments(&spans, 16.0, &s, |_, _| false);
        assert_eq!(two.len(), 2);
        assert!(two[0].1 <= two[1].0 && two[0].0 < spans[0].0 && two[1].1 > spans[1].1);
    }

    #[test]
    fn long_speech_is_cut_at_its_quietest_step() {
        let s = Settings::default();
        let mut p = vec![0.9f32; 1500];
        p[500] = 0.4;
        let cut = split_long(vec![(0.0, 48.0)], &p, &s);
        assert!((cut[0].1 - 500.5 * 0.032).abs() < 1e-6);
        assert!(cut.iter().all(|(a, b)| b - a <= s.max_segment && b > a));
        assert_eq!(cut.last().unwrap().1, 48.0);
    }
}
