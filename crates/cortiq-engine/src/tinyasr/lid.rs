//! Which language a phrase is in, told by two readings of one signal.
//!
//! The signal is TinyASR's own language model, a Whisper-tiny encoder whose
//! rows are pooled by attention into one vector. Its head names the most
//! likely of the languages it was trained on. Beside it stands the router of
//! this engine ([`crate::router`]): every language has a small affine
//! subspace fitted from that language's clips alone, the vector is written
//! down in each of them, and the language with the least reconstruction
//! error is the one it belongs to. No training joins the languages, so one
//! more takes a few dozen clips and leaves the others as they were.
//!
//! The two err on different clips, so [`Lid::scores`] adds them up. The head
//! hardly ever names some languages (Kyrgyz, Odia), so its opinion of each is
//! first raised by what it falls short on that language's own examples. And a
//! recording seldom changes its language, so [`path`] weighs a change of
//! language between phrases against what it explains.

use super::grid::{Body, Grid, Isa};
use super::net::Program;
use super::pack::{Codes, Data, Tensor, Weights};
use crate::gigaam::ops::{self, Shared, par};
use crate::pool::Pool;
use rustfft::num_complex::Complex;
use std::sync::Arc;

const WIN: usize = 400;
const HOP: usize = 160;
const BINS: usize = WIN / 2 + 1;
const MEL: usize = 80;
/// Samples of an encoder row.
const ROW: usize = 2 * HOP;
/// Rows its positions were trained for: 30 s.
const MAX_ROWS: usize = 1500;
/// A shorter clip is filled up with silence, samples.
const LEAST: usize = 16_000;
/// Encoder rows of a batch.
const BATCH: usize = 12_000;
/// Weight of the router's errors, in units of the least one, beside the head's log-probabilities.
const ROUTER_WEIGHT: f32 = 5.0;
/// Log-probability a change of language between two phrases costs.
pub(crate) const CHANGE: f32 = 6.0;

/// A language of the router: the mean and the main directions of its unit vectors.
#[derive(Clone, Debug)]
pub struct Topology {
    pub code: String,
    pub mean: Vec<f32>,
    pub basis: Vec<f32>,
    /// how far below its first choice the head puts this language on the
    /// language's own clips, the median in log-odds: 0 for one it knows well
    pub missed: f32,
}

/// What was heard in a clip.
#[derive(Clone, Debug, Default)]
pub struct Heard {
    /// the pooled vector, of unit length
    pub phi: Vec<f32>,
    /// the head's log-odds by [`Lid::codes`]
    pub logits: Vec<f32>,
}

pub struct Lid {
    net: Program,
    conv: [(Body, Vec<f32>); 2],
    /// what the attention over rows looks for; its bias changes nothing
    pool: Vec<f32>,
    norm: (Vec<f32>, Vec<f32>),
    head: (Vec<f32>, Vec<f32>),
    /// languages of the head
    pub codes: Vec<String>,
    pub router: Vec<Topology>,
    window: Vec<f32>,
    bands: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn rustfft::Fft<f32>>,
    /// Whisper's positions, `[1500][dim]`
    places: Vec<f32>,
}

/// Slaney's mel filters over the bins of a 400-point spectrum, as (first bin, weights).
fn bands() -> Vec<(usize, Vec<f32>)> {
    let step = 6.4f64.ln() / 27.0;
    let hz = |m: f64| if m < 15.0 { m * 200.0 / 3.0 } else { 1000.0 * ((m - 15.0) * step).exp() };
    let top = 15.0 + 8f64.ln() / step;
    let at = |i: usize| hz(top * i as f64 / (MEL + 1) as f64);
    (0..MEL)
        .map(|b| {
            let (l, c, r) = (at(b), at(b + 1), at(b + 2));
            let w: Vec<f32> = (0..BINS)
                .map(|k| {
                    let f = k as f64 * 16_000.0 / WIN as f64;
                    (((f - l) / (c - l)).min((r - f) / (r - c)).max(0.0) * 2.0 / (r - l)) as f32
                })
                .collect();
            let first = w.iter().position(|v| *v > 0.0).unwrap_or(0);
            let end = w.iter().rposition(|v| *v > 0.0).map_or(first, |i| i + 1);
            (first, w[first..end].to_vec())
        })
        .collect()
}

/// Sines and cosines of the row's number at `dim / 2` rates.
fn places(dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let rate = |i: usize| (-(10_000f64.ln()) / (half - 1) as f64 * i as f64).exp();
    (0..MAX_ROWS * dim).map(|j| (j / dim, j % dim)).map(|(t, i)| if i < half { (t as f64 * rate(i)).sin() } else { (t as f64 * rate(i - half)).cos() } as f32).collect()
}

impl Lid {
    pub fn new(mut w: Weights, codes: Vec<String>, router: Vec<Topology>) -> Result<Self, String> {
        // Stored on the grid it was trained on, 4 bits with a step for 32
        // weights; the kernels take groups of 64, which 8 bits hold closely.
        for t in &mut w.tensors {
            if matches!(&t.data, Data::Codes(c) if !Grid::fits(c)) {
                t.data = Data::Codes(Codes::round(&t.floats(), t.shape[0], 8, 64));
            }
        }
        let w = Arc::new(w);
        let get = |n: &str| w.get(n).map(|t| t.floats()).ok_or_else(|| format!("the language model has no {n}"));
        let conv = |n: &str| -> Result<(Body, Vec<f32>), String> {
            let v = get(&format!("{n}.weight"))?;
            let bias = get(&format!("{n}.bias"))?;
            let (rows, cols) = (bias.len(), v.len() / bias.len().max(1));
            if cols == 0 || cols % 3 != 0 || v.len() != rows * cols {
                return Err(format!("the language model's {n} has an unexpected shape"));
            }
            // [out][in][3] → [out][3][in]: a row of the product is three frames
            let v: Vec<f32> = (0..v.len()).map(|i| (i / cols, i % cols)).map(|(r, c)| v[r * cols + c % (cols / 3) * 3 + c / (cols / 3)]).collect();
            let t = Tensor { name: n.to_string(), shape: vec![rows, cols], data: Data::Codes(Codes::round(&v, rows, 8, 64)) };
            Ok((Body::of(&t, None, Isa::best()), bias))
        };
        let head = (get("head.weight")?, get("head.bias")?);
        let dim = get("norm.weight")?.len();
        if codes.len() != head.1.len() || head.0.len() != dim * codes.len() || router.iter().any(|t| t.mean.len() != dim || t.basis.len() % dim != 0) {
            return Err("the language model and its languages do not match".into());
        }
        Ok(Self {
            conv: [conv("conv1")?, conv("conv2")?],
            pool: get("pool.weight")?,
            norm: (get("head_norm.weight")?, get("head_norm.bias")?),
            head,
            codes,
            router,
            window: (0..WIN).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / WIN as f64).cos()) as f32).collect(),
            bands: bands(),
            places: places(dim),
            fft: rustfft::FftPlanner::<f32>::new().plan_fft_forward(WIN),
            net: Program::listener(w.clone(), MAX_ROWS)?,
        })
    }

    /// Whisper's log-mel of whole rows of a clip, `[2·rows, 80]`, without its padding to 30 s.
    fn mel(&self, x: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let x = &x[..x.len().min(MAX_ROWS * ROW)];
        let len = x.len().max(LEAST).div_ceil(ROW) * ROW;
        let n = len / HOP;
        let mut out = vec![0f32; n * MEL];
        let op = Shared(out.as_mut_ptr());
        // two real frames a complex transform
        par(pool, n / 2, 32, &|a, b| {
            let mut buf = vec![Complex::new(0f32, 0f32); WIN];
            let mut scratch = vec![Complex::new(0f32, 0f32); self.fft.get_inplace_scratch_len()];
            let mut power = [[0f32; BINS]; 2];
            let sample = |t: usize, i: usize| {
                // the ends are mirrored
                let at = ((t * HOP + i) as isize - (WIN / 2) as isize).unsigned_abs();
                let at = if at >= len { 2 * (len - 1) - at } else { at };
                x.get(at).copied().unwrap_or(0.0)
            };
            for pair in a..b {
                for (i, c) in buf.iter_mut().enumerate() {
                    *c = Complex::new(sample(2 * pair, i) * self.window[i], sample(2 * pair + 1, i) * self.window[i]);
                }
                self.fft.process_with_scratch(&mut buf, &mut scratch);
                for k in 0..BINS {
                    let (u, v) = (buf[k], buf[(WIN - k) % WIN]);
                    power[0][k] = 0.25 * ((u.re + v.re).powi(2) + (u.im - v.im).powi(2));
                    power[1][k] = 0.25 * ((u.im + v.im).powi(2) + (v.re - u.re).powi(2));
                }
                // SAFETY: these two frames belong to this pair alone.
                let rows = unsafe { op.slice(2 * pair * MEL, 2 * MEL) };
                for (row, power) in rows.chunks_exact_mut(MEL).zip(&power) {
                    for (o, (first, w)) in row.iter_mut().zip(&self.bands) {
                        *o = power[*first..].iter().zip(w).map(|(p, w)| p * w).sum::<f32>().max(1e-10).log10();
                    }
                }
            }
        });
        let floor = out.iter().fold(f32::MIN, |a, b| a.max(*b)) - 8.0;
        out.iter_mut().for_each(|v| *v = (v.max(floor) + 4.0) / 4.0);
        out
    }

    /// The encoder's input rows of a clip.
    fn rows(&self, x: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let dim = self.net.dim;
        let mut x = self.mel(x, pool);
        let mut cols = MEL;
        for ((body, bias), stride) in self.conv.iter().zip([1usize, 2]) {
            let n = x.len() / cols;
            let m = n / stride;
            // [the frame before | the frame | the frame after]
            let mut near = vec![0f32; m * 3 * cols];
            for (t, near) in near.chunks_exact_mut(3 * cols).enumerate() {
                let at = t * stride;
                let (from, to) = (at.saturating_sub(1), (at + 2).min(n));
                near[(from + 1 - at) * cols..][..(to - from) * cols].copy_from_slice(&x[from * cols..to * cols]);
            }
            let mut y = vec![0f32; m * dim];
            body.mul(&near, m, bias, &mut y, pool);
            let yp = Shared(y.as_mut_ptr());
            par(pool, m, 64, &|a, b| {
                // SAFETY: disjoint row ranges.
                super::net::activate(unsafe { yp.slice(a * dim, (b - a) * dim) }, super::net::Act::Gelu, 1.0);
            });
            (x, cols) = (y, dim);
        }
        let n = x.len();
        ops::axpy(&mut x, 1.0, &self.places[..n]);
        x
    }

    /// Listen to clips of at most 30 s each.
    pub fn hear(&self, clips: &[&[f32]], pool: Option<&Pool>) -> Vec<Heard> {
        let dim = self.net.dim;
        let mut out = Vec::with_capacity(clips.len());
        let mut left = clips;
        while !left.is_empty() {
            let (mut take, mut rows) = (0, 0);
            while take < left.len() && (take == 0 || rows + left[take].len() / ROW <= BATCH) {
                rows += left[take].len().max(LEAST) / ROW;
                take += 1;
            }
            let t = std::time::Instant::now();
            let inputs = every(pool, &left[..take], |c, pool| self.rows(c, pool));
            left = &left[take..];
            let segs: Vec<usize> = inputs.iter().map(|x| x.len() / dim).collect();
            let ready = t.elapsed();
            let refs: Vec<&[f32]> = inputs.iter().map(|x| x.as_slice()).collect();
            let y = super::divided(&segs, |n| crate::gpu::tinyasr_encode(&self.net, &refs[..n], &vec![0; n]), |a, b| self.net.run_host(inputs[a..b].concat(), &segs[a..b], pool));
            let ran = t.elapsed();
            let mut at = 0;
            let planes: Vec<&[f32]> = segs
                .iter()
                .map(|n| {
                    at += n;
                    &y[(at - n) * dim..at * dim]
                })
                .collect();
            out.extend(every(pool, &planes, |rows, _| self.pooled(rows)));
            if std::env::var("CMF_TINYASR_PROF").is_ok_and(|v| v == "1") {
                let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
                eprintln!("language detector: {take} clips, {rows} rows: input {:.1} ms, encoder {:.1}, pooling {:.1}", ms(ready), ms(ran - ready), ms(t.elapsed() - ran));
            }
        }
        out
    }

    /// Rows to one vector, weighted by attention, and the head's opinion of it.
    fn pooled(&self, rows: &[f32]) -> Heard {
        let dim = self.net.dim;
        let n = rows.len() / dim;
        let mut a = vec![0f32; n];
        ops::dot_rows(&self.pool, dim, rows, n, &mut a, 1);
        ops::softmax_scaled(&mut a, 1.0);
        let (mut mean, mut v) = (vec![0f32; dim], vec![0f32; dim]);
        for (r, a) in rows.chunks_exact(dim).zip(&a) {
            ops::axpy(&mut mean, *a, r);
        }
        super::net::layer_norm(&mut v, &mean, &self.norm.0, &self.norm.1);
        let mut logits = self.head.1.clone();
        let mut z = vec![0f32; logits.len()];
        ops::dot_rows(&self.head.0, dim, &v, 1, &mut z, logits.len());
        ops::axpy(&mut logits, 1.0, &z);
        let k = ops::sumsq(&v).sqrt().max(1e-12);
        v.iter_mut().for_each(|x| *x /= k);
        Heard { phi: v, logits }
    }

    /// The reconstruction error of a clip in every topology: the router alone.
    pub fn errors(&self, h: &Heard) -> Vec<f32> {
        self.router.iter().map(|t| crate::router::recon_error(&h.phi, &t.mean, &t.basis, t.basis.len() / h.phi.len())).collect()
    }

    /// Both opinions of every language of `codes` as log-probabilities.
    pub fn scores(&self, h: &Heard, codes: &[&str]) -> Vec<f32> {
        let errors = self.errors(h);
        let of = |c: &&str| {
            let head = self.codes.iter().position(|k| k == c).map_or(-30.0, |i| h.logits[i]);
            let router = self.router.iter().position(|t| t.code == *c).map(|i| (errors[i], self.router[i].missed));
            (head, router)
        };
        both(&codes.iter().map(of).collect::<Vec<_>>())
    }
}

/// Log-probabilities of languages from the head's log-odds and, where a
/// language has a topology, its reconstruction error and [`Topology::missed`].
fn both(languages: &[(f32, Option<(f32, f32)>)]) -> Vec<f32> {
    let mut known: Vec<f32> = languages.iter().filter_map(|l| l.1).map(|(e, _)| e).collect();
    known.sort_by(f32::total_cmp);
    // a language nobody gave examples of stands in the middle
    let (least, middle) = (known.first().copied().unwrap_or(1.0).max(1e-9), known.get(known.len() / 2).copied().unwrap_or(1.0));
    let mut s: Vec<f32> = languages.iter().map(|l| l.0).collect();
    log_softmax(&mut s);
    for (s, (_, router)) in s.iter_mut().zip(languages) {
        let (error, missed) = router.unwrap_or((middle, 0.0));
        *s += missed - ROUTER_WEIGHT * error / least;
    }
    log_softmax(&mut s);
    s
}

/// `f` over the items, results in order: a thread an item, or one item with all the threads.
fn every<T: Sync, U: Send>(pool: Option<&Pool>, items: &[T], f: impl Fn(&T, Option<&Pool>) -> U + Sync) -> Vec<U> {
    if items.len() < 2 || pool.is_none() {
        return items.iter().map(|i| f(i, pool)).collect();
    }
    let done: Vec<std::sync::Mutex<Option<U>>> = items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    par(pool, items.len(), 1, &|a, b| {
        for i in a..b {
            *done[i].lock().unwrap() = Some(f(&items[i], None));
        }
    });
    done.into_iter().map(|d| d.into_inner().unwrap().expect("every item was done")).collect()
}

fn log_softmax(v: &mut [f32]) {
    let top = v.iter().copied().fold(f32::MIN, f32::max);
    let sum = v.iter().map(|x| (x - top).exp()).sum::<f32>().ln() + top;
    v.iter_mut().for_each(|x| *x -= sum);
}

/// The likeliest run of languages over a recording's phrases: the sum of
/// their scores less [`CHANGE`] for every change.
pub(crate) fn path(scores: &[Vec<f32>], change: f32) -> Vec<usize> {
    let Some(first) = scores.first() else { return Vec::new() };
    let mut best = first.clone();
    let mut from: Vec<Vec<usize>> = Vec::with_capacity(scores.len());
    let top = |v: &[f32]| (0..v.len()).max_by(|a, b| v[*a].total_cmp(&v[*b]).then(b.cmp(a))).unwrap_or(0);
    for s in &scores[1..] {
        let k = top(&best);
        let jump = best[k] - change;
        from.push((0..best.len()).map(|i| if best[i] >= jump { i } else { k }).collect());
        best = best.iter().zip(s).map(|(b, s)| b.max(jump) + s).collect();
    }
    let mut out = vec![top(&best)];
    for f in from.iter().rev() {
        out.push(f[*out.last().unwrap()]);
    }
    out.reverse();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_language_the_head_never_names_is_still_found() {
        let first = |l: &[(f32, Option<(f32, f32)>)]| both(l).iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        // the head prefers the neighbour by 9 on this language's own clips
        assert_eq!(first(&[(9.0, Some((0.40, 0.0))), (0.0, Some((0.30, 9.0)))]), 1);
        assert_eq!(first(&[(9.0, Some((0.40, 0.0))), (0.0, Some((0.30, 0.0)))]), 0);
        // and the neighbour's own clips stay with it
        assert_eq!(first(&[(9.0, Some((0.30, 0.0))), (0.0, Some((0.40, 9.0)))]), 0);
        // no topologies: the head decides
        assert_eq!(first(&[(1.0, None), (2.0, None)]), 1);
        assert!((both(&[(1.0, None), (2.0, None)]).iter().map(|v| v.exp()).sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_language_changes_only_for_a_reason() {
        let (a, b, unsure) = (vec![-0.1, -9.0], vec![-9.0, -0.1], vec![-1.2, -0.4]);
        assert_eq!(path(&[a.clone(), unsure.clone(), a.clone()], CHANGE), [0, 0, 0]);
        assert_eq!(path(&[a.clone(), a.clone(), b.clone(), b.clone()], CHANGE), [0, 0, 1, 1]);
        assert_eq!(path(&[a, unsure, b], 0.0), [0, 1, 1]);
        assert_eq!(path(&[], CHANGE), Vec::<usize>::new());
    }

    #[test]
    fn mel_filters_cover_the_spectrum() {
        let b = bands();
        assert_eq!(b.len(), MEL);
        // every bin but the first belongs to one or two filters
        for k in 1..BINS - 1 {
            let n = b.iter().filter(|(f, w)| k >= *f && k < f + w.len()).count();
            assert!((1..=2).contains(&n), "bin {k} in {n} filters");
        }
    }
}
