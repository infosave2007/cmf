//! MiniCPM-o 5.5 mel-to-speech decoders (24 kHz).
//!
//! `decode` uses the original Step-Audio2 / FlashCosyVoice HiFTGenerator
//! (Alibaba, Apache-2.0). `CausalHiFT` uses the distinct CV3 weights. The
//! model takes frame-major 80-bin mel features. Internal signals are
//! channel-major, including the 9 + 9 real and imaginary source channels.
//! Offline excitation noise uses cortiq's seeded normal generator.

mod causal;
pub use causal::CausalHiFT;

use crate::audiovae::Snake;
use crate::gigaam::ops::gemm_nn;
use crate::ltxpipe::Rng;
use crate::pool::Pool;
use cortiq_core::{CmfModel, TensorDtype};
use rustfft::{FftPlanner, num_complex::Complex};
use std::sync::Arc;

const MEL: usize = 80;
const HOP: usize = 480;
const N: usize = 16;
const STEP: usize = 4;
const BINS: usize = N / 2 + 1;
const SPEC: usize = BINS * 2;
const ROOT: &str = "token2wav.hift";

struct Decoder<'a> {
    model: &'a Arc<CmfModel>,
    prefix: &'static str,
    pool: Option<&'a Pool>,
}

impl Decoder<'_> {
    fn check(&self, name: &str, shape: &[usize]) -> Result<(), String> {
        let t = self
            .model
            .tensor(name)
            .ok_or_else(|| format!("missing HiFT tensor {name}"))?;
        if t.dtype != TensorDtype::F32
            || t.shape != shape
            || self.model.entry_bytes(t).len() != 4 * shape.iter().product::<usize>()
        {
            return Err(format!(
                "HiFT: expected complete F32 {name} of shape {shape:?}, got {:?} {:?}",
                t.dtype, t.shape
            ));
        }
        Ok(())
    }

    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        self.check(name, shape)?;
        crate::dit::cmf_f32(self.model, name)
    }

    // PyTorch's weight_norm(dim=0) is per output channel for Conv1d,
    // but per INPUT channel for ConvTranspose1d. Both use storage axis 0.
    fn kernel_parts(
        &self,
        p: &str,
        shape: [usize; 3],
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), String> {
        let direct = format!("{p}.weight");
        if self.model.tensor(&direct).is_some() {
            return Ok((self.tensor(&direct, &shape)?, None));
        }
        let (g, v) = if self.model.tensor(&format!("{p}.weight_g")).is_some() {
            (format!("{p}.weight_g"), format!("{p}.weight_v"))
        } else {
            (
                format!("{p}.parametrizations.weight.original0"),
                format!("{p}.parametrizations.weight.original1"),
            )
        };
        let gain = self.tensor(&g, &[shape[0], 1, 1])?;
        Ok((self.tensor(&v, &shape)?, Some(gain)))
    }

    fn kernel(&self, p: &str, shape: [usize; 3]) -> Result<Vec<f32>, String> {
        let (mut w, gain) = self.kernel_parts(p, shape)?;
        if let Some(gain) = gain {
            normalize(&mut w, &gain).map_err(|e| format!("{p}: {e}"))?;
        }
        Ok(w)
    }

    fn conv(&self, name: &str, ic: usize, oc: usize, k: usize) -> Result<Conv, String> {
        let p = format!("{}.{name}", self.prefix);
        Ok(Conv {
            ic,
            oc,
            k,
            w: self.kernel(&p, [oc, ic, k])?,
            b: self.tensor(&format!("{p}.bias"), &[oc])?,
        })
    }

    fn up(
        &self,
        i: usize,
        x: &[f32],
        ic: usize,
        k: usize,
        stride: usize,
    ) -> Result<Vec<f32>, String> {
        let p = format!("{}.ups.{i}", self.prefix);
        let w = self.kernel(&p, [ic, ic / 2, k])?;
        let b = self.tensor(&format!("{p}.bias"), &[ic / 2])?;
        Ok(transposed(x, &w, &b, ic, k, stride, self.pool))
    }

    fn f0(&self, mel: &[f32]) -> Result<Vec<f32>, String> {
        let frames = mel.len() / MEL;
        let mut y = mel.to_vec();
        for i in [0, 2, 4, 6, 8] {
            let conv = self.conv(
                &format!("f0_predictor.condnet.{i}"),
                if i == 0 { MEL } else { 512 },
                512,
                3,
            )?;
            y = conv.run(&y, 1, 1, self.pool);
            for v in &mut y {
                if *v < 0. {
                    *v = v.exp_m1();
                }
            }
        }
        let p = format!("{}.f0_predictor.classifier", self.prefix);
        let w = self.tensor(&format!("{p}.weight"), &[1, 512])?;
        let b = self.tensor(&format!("{p}.bias"), &[1])?[0];
        let mut f0 = vec![0.; frames];
        gemm_nn(&w, &y, &mut f0, 1, frames, 512, self.pool);
        for v in &mut f0 {
            *v = (*v + b).abs();
        }
        Ok(f0)
    }

    fn block(&self, x: &mut [f32], p: &str, channels: usize, k: usize) -> Result<(), String> {
        let n = x.len() / channels;
        for (j, dilation) in [1, 3, 5].into_iter().enumerate() {
            let mut y = x.to_vec();
            for (branch, d) in [(1, dilation), (2, 1)] {
                let key = format!("{}.{p}.activations{branch}.{j}", self.prefix);
                self.check(&format!("{key}.alpha"), &[channels])?;
                Snake::load(self.model, &key)?.apply_pool(&mut y, n, self.pool);
                let conv = self.conv(&format!("{p}.convs{branch}.{j}"), channels, channels, k)?;
                y = conv.run(&y, 1, d, self.pool);
            }
            for (v, z) in x.iter_mut().zip(y) {
                *v += z;
            }
        }
        Ok(())
    }

    fn synthesize(&self, mel: &[f32], source: &[f32]) -> Result<Vec<f32>, String> {
        let frames = mel.len() / MEL;
        let spec = stft(source);
        let mut x = self
            .conv("conv_pre", MEL, 512, 7)?
            .run(mel, 1, 1, self.pool);
        // (output channels, up stride, up kernel, harmonic down stride,
        // harmonic residual kernel)
        for (i, (c, s, k, ds, sk)) in [(256, 8, 16, 15, 7), (128, 5, 11, 3, 7), (64, 3, 7, 1, 11)]
            .into_iter()
            .enumerate()
        {
            leaky(&mut x, 0.1);
            x = self.up(i, &x, c * 2, k, s)?;
            if i == 2 {
                x = reflect_left(&x, c);
            }
            let down = self.conv(
                &format!("source_downs.{i}"),
                SPEC,
                c,
                if ds == 1 { 1 } else { ds * 2 },
            )?;
            let mut harmonics = down.run(&spec, ds, 1, self.pool);
            if harmonics.len() != x.len() {
                return Err(format!("HiFT: incompatible source length at layer {i}"));
            }
            self.block(&mut harmonics, &format!("source_resblocks.{i}"), c, sk)?;
            for (v, z) in x.iter_mut().zip(harmonics) {
                *v += z;
            }
            let mut sum = vec![0.; x.len()];
            for (j, kernel) in [3, 7, 11].into_iter().enumerate() {
                let mut branch = x.clone();
                self.block(&mut branch, &format!("resblocks.{}", i * 3 + j), c, kernel)?;
                for (v, z) in sum.iter_mut().zip(branch) {
                    *v += z;
                }
            }
            for v in &mut sum {
                *v /= 3.;
            }
            x = sum;
        }
        // Unlike the three upsampling stages, conv_post uses PyTorch's
        // default leaky_relu slope, not the generator's lrelu_slope.
        leaky(&mut x, 0.01);
        let y = self
            .conv("conv_post", 64, SPEC, 7)?
            .run(&x, 1, 1, self.pool);
        if y.len() != (frames * HOP / STEP + 1) * SPEC || !y.iter().all(|v| v.is_finite()) {
            return Err("HiFT: invalid output spectrum".into());
        }
        Ok(istft(&y))
    }
}

fn normalize(w: &mut [f32], gain: &[f32]) -> Result<(), String> {
    let width = w.len() / gain.len();
    for (row, &g) in w.chunks_exact_mut(width).zip(gain) {
        let norm = row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt() as f32;
        if norm == 0. || !norm.is_finite() || !g.is_finite() {
            return Err("invalid weight normalization".into());
        }
        let scale = g / norm;
        for v in row {
            *v *= scale;
        }
    }
    Ok(())
}

fn leaky(x: &mut [f32], slope: f32) {
    for v in x {
        if *v < 0. {
            *v *= slope;
        }
    }
}

fn reflect_left(x: &[f32], channels: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len() + channels);
    for row in x.chunks_exact(x.len() / channels) {
        out.push(row[1]);
        out.extend_from_slice(row);
    }
    out
}

struct Conv {
    ic: usize,
    oc: usize,
    k: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Conv {
    fn run(&self, x: &[f32], stride: usize, dilation: usize, pool: Option<&Pool>) -> Vec<f32> {
        let pad = if stride == 1 {
            dilation * (self.k - 1) / 2
        } else {
            stride / 2
        };
        self.run_padded(x, stride, dilation, pad, pool)
    }

    fn run_padded(
        &self,
        x: &[f32],
        stride: usize,
        dilation: usize,
        pad: usize,
        pool: Option<&Pool>,
    ) -> Vec<f32> {
        let (ic, oc, k) = (self.ic, self.oc, self.k);
        let n = x.len() / ic;
        let m = (n + 2 * pad - dilation * (k - 1) - 1) / stride + 1;
        let mut out = vec![0.; oc * m];
        // Most of HiFT is same-length dilated convolution. The device
        // expands its own columns and returns time-major output.
        if stride == 1 && crate::gpu::enabled_here() {
            let mut y = vec![0.; m * oc];
            if crate::gpu::conv1d_gemm(x, &self.w, ic, oc, n, k, pad, dilation, m, &mut y) {
                crate::voxtream::par_rows(pool, &mut out, m, &|o, row| {
                    for (t, v) in row.iter_mut().enumerate() {
                        *v = y[t * oc + o] + self.b[o];
                    }
                });
                return out;
            }
        }
        // Host: bounded im2col panels in [channel, tap, time] order.
        // Most taps are a single contiguous copy, including dilated ones.
        let span = ((1 << 21) / (ic * k).max(oc)).clamp(1, m);
        let mut cols = vec![0.; ic * k * span];
        let mut y = vec![0.; oc * span];
        for start in (0..m).step_by(span) {
            let count = span.min(m - start);
            for (i, row) in cols[..ic * k * count].chunks_exact_mut(count).enumerate() {
                let src = &x[(i / k) * n..(i / k + 1) * n];
                let offset = start * stride + i % k * dilation;
                if stride == 1 {
                    let left = pad.saturating_sub(offset).min(count);
                    let first = offset.saturating_sub(pad).min(n);
                    let len = (count - left).min(n - first);
                    row[..left].fill(0.);
                    row[left..left + len].copy_from_slice(&src[first..first + len]);
                    row[left + len..].fill(0.);
                } else {
                    for (t, v) in row.iter_mut().enumerate() {
                        *v = src
                            .get((offset + t * stride).wrapping_sub(pad))
                            .copied()
                            .unwrap_or(0.);
                    }
                }
            }
            gemm_nn(
                &self.w,
                &cols[..ic * k * count],
                &mut y[..oc * count],
                oc,
                count,
                ic * k,
                pool,
            );
            for (o, row) in y[..oc * count].chunks_exact(count).enumerate() {
                let at = o * m + start;
                for (dst, &v) in out[at..at + count].iter_mut().zip(row) {
                    *dst = v + self.b[o];
                }
            }
        }
        out
    }
}

// PyTorch ConvTranspose1d [in, out, tap]: project input times in tiles
// then overlap-add. No zero-stuffed signal or transposed weight needed.
fn transposed(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    ic: usize,
    k: usize,
    stride: usize,
    pool: Option<&Pool>,
) -> Vec<f32> {
    let (n, oc) = (x.len() / ic, b.len());
    let pad = (k - stride) / 2;
    let m = (n - 1) * stride + k - 2 * pad;
    let mut out = vec![0.; oc * m];
    for (row, &bias) in out.chunks_exact_mut(m).zip(b) {
        row.fill(bias);
    }
    let span = 512.min(n);
    let mut xt = vec![0.; span * ic];
    let mut y = vec![0.; span * oc * k];
    for start in (0..n).step_by(span) {
        let count = span.min(n - start);
        for (t, row) in xt[..count * ic].chunks_exact_mut(ic).enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                *v = x[i * n + start + t];
            }
        }
        gemm_nn(
            &xt[..count * ic],
            w,
            &mut y[..count * oc * k],
            count,
            oc * k,
            ic,
            pool,
        );
        for (t, row) in y[..count * oc * k].chunks_exact(oc * k).enumerate() {
            let offset = (start + t) * stride;
            let left = pad.saturating_sub(offset);
            let first = offset.saturating_sub(pad);
            let len = (k - left).min(m - first);
            for (o, taps) in row.chunks_exact(k).enumerate() {
                let at = o * m + first;
                for (dst, v) in out[at..at + len].iter_mut().zip(&taps[left..left + len]) {
                    *dst += v;
                }
            }
        }
    }
    out
}

// SineGen2: nearest-neighbour f0 upsampling repeats each value HOP times.
// The subsequent linear downsample samples the *centre* of each repeat,
// so the random initial phase added to sample zero never reaches cumsum.
fn excitation(f0: &[f32], weight: &[f32], bias: f32, seed: u64) -> Vec<f32> {
    let mut sum = [0f64; BINS];
    let mut phase = Vec::with_capacity(f0.len());
    for &hz in f0 {
        for (h, cycles) in sum.iter_mut().enumerate() {
            *cycles += ((hz * (h + 1) as f32 / 24_000.) % 1.) as f64;
        }
        phase.push(sum.map(|v| v as f32 * std::f32::consts::TAU * HOP as f32));
    }
    let mut rng = Rng::new(seed);
    let mut signal = Vec::with_capacity(f0.len() * HOP);
    for t in 0..f0.len() * HOP {
        // interpolate(mode="linear", align_corners=False)
        let pos = ((t as f32 + 0.5) / HOP as f32 - 0.5).max(0.);
        let i = pos as usize;
        let f = pos - i as f32;
        let (a, b) = (&phase[i], &phase[(i + 1).min(phase.len() - 1)]);
        let voiced = f0[t / HOP] > 10.;
        let std = if voiced { 0.003 } else { 0.1 / 3. };
        let mut x = bias;
        for h in 0..BINS {
            let sine = if voiced {
                ((1. - f) * a[h] + f * b[h]).sin() * 0.1
            } else {
                0.
            };
            x += weight[h] * (sine + std * rng.normal());
        }
        signal.push(x.tanh());
    }
    signal
}

fn hann() -> [f32; N] {
    std::array::from_fn(|i| {
        (0.5 - 0.5 * (i as f64 * std::f64::consts::TAU / N as f64).cos()) as f32
    })
}

// Reflect-centred STFT with periodic Hann, n_fft=16, hop=4. Real and
// imaginary channels are concatenated (not interleaved).
fn stft(x: &[f32]) -> Vec<f32> {
    let n = x.len() / STEP + 1;
    let mut y = vec![0.; n * SPEC];
    let window = hann();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(N);
    let mut buf = [Complex::default(); N];
    for t in 0..n {
        for i in 0..N {
            let at = (t * STEP + i).abs_diff(N / 2);
            let at = if at < x.len() {
                at
            } else {
                2 * x.len() - 2 - at
            };
            buf[i] = Complex::new(window[i] * x[at], 0.);
        }
        fft.process(&mut buf);
        for j in 0..BINS {
            y[j * n + t] = buf[j].re;
            y[(j + BINS) * n + t] = buf[j].im;
        }
    }
    y
}

fn inverse(n: usize, bin: impl Fn(usize, usize) -> Complex<f32>) -> Vec<f32> {
    let samples = (n - 1) * STEP;
    let mut out = vec![0.; samples + N];
    let mut energy = vec![0.; samples + N];
    let window = hann();
    let fft = FftPlanner::<f32>::new().plan_fft_inverse(N);
    let mut buf = [Complex::default(); N];
    for t in 0..n {
        for j in 0..BINS {
            buf[j] = bin(t, j);
            if j > 0 && j < N / 2 {
                buf[N - j] = buf[j].conj();
            }
        }
        buf[0].im = 0.;
        buf[N / 2].im = 0.;
        fft.process(&mut buf);
        for j in 0..N {
            let i = t * STEP + j;
            out[i] += buf[j].re * window[j] / N as f32;
            energy[i] += window[j] * window[j];
        }
    }
    for t in 0..samples {
        let i = t + N / 2;
        out[t] = out[i] / energy[i];
    }
    out.truncate(samples);
    out
}

fn istft(x: &[f32]) -> Vec<f32> {
    let n = x.len() / SPEC;
    let mut out = inverse(n, |t, j| {
        let magnitude = x[j * n + t].exp().min(100.);
        let phase = x[(BINS + j) * n + t].sin();
        Complex::from_polar(magnitude, phase)
    });
    for v in &mut out {
        *v = v.clamp(-0.99, 0.99);
    }
    out
}

/// Decode one non-streaming utterance: [frames, 80] -> frames * 480
/// mono f32 samples at 24 kHz. No prompt audio or streaming cache is added.
pub fn decode(model: &Arc<CmfModel>, mel: &[f32], seed: u64) -> Result<Vec<f32>, String> {
    if mel.is_empty()
        || mel.len() % MEL != 0
        || mel.len() / MEL > 6000
        || !mel.iter().all(|v| v.is_finite())
    {
        return Err("HiFT: expected 1..=6000 complete, finite 80-bin mel frames".into());
    }
    let prefix = if model
        .tensor("token2wav.hift.generator.conv_pre.bias")
        .is_some()
    {
        "token2wav.hift.generator"
    } else {
        ROOT
    };
    let pool = Pool::from_env();
    let decoder = Decoder {
        model,
        prefix,
        pool: pool.as_deref(),
    };
    let frames = mel.len() / MEL;
    let mut features = vec![0.; mel.len()];
    for (t, row) in mel.chunks_exact(MEL).enumerate() {
        for c in 0..MEL {
            features[c * frames + t] = row[c];
        }
    }
    let weight = decoder.tensor(&format!("{prefix}.m_source.l_linear.weight"), &[1, BINS])?;
    let bias = decoder.tensor(&format!("{prefix}.m_source.l_linear.bias"), &[1])?[0];
    let f0 = decoder.f0(&features)?;
    let source = excitation(&f0, &weight, bias, seed);
    decoder.synthesize(&features, &source)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_norm_uses_first_storage_axis() {
        let mut v = [3., 4., 0., 0., 0., 0., 5., 12.];
        normalize(&mut v, &[10., -13.]).unwrap();
        assert_eq!(v, [6., 8., 0., 0., 0., 0., -5., -12.]);
        assert!(normalize(&mut [0., 0.], &[1.]).is_err());
    }

    #[test]
    fn dilated_and_strided_convolutions_match_direct_sum() {
        let n = HOP / STEP + 1;
        let x: Vec<_> = (0..2 * n).map(|i| (i % 5) as f32).collect();
        for (k, stride, dilation, m) in [(11, 1, 5, n), (30, 15, 1, 8), (6, 3, 1, 40), (1, 1, 1, n)]
        {
            let conv = Conv {
                ic: 2,
                oc: 3,
                k,
                w: (0..6 * k).map(|i| (i % 4) as f32).collect(),
                b: vec![1., -2., 3.],
            };
            let y = crate::gpu::cpu_scope(|| conv.run(&x, stride, dilation, None));
            assert_eq!(y.len(), 3 * m);
            for o in 0..3 {
                for t in 0..m {
                    let mut expected = conv.b[o];
                    for c in 0..2 {
                        for j in 0..k {
                            let pad = if stride > 1 {
                                stride / 2
                            } else {
                                (k - 1) * dilation / 2
                            };
                            let src = (t * stride + j * dilation).wrapping_sub(pad);
                            if src < n {
                                expected += x[c * n + src] * conv.w[(o * 2 + c) * k + j];
                            }
                        }
                    }
                    assert_eq!(y[o * m + t], expected);
                }
            }
        }
    }

    #[test]
    fn upsampling_overlaps_across_panels_and_reflects_only_on_left() {
        let n = 513;
        let x: Vec<_> = (0..n * 2).map(|i| (i % 7) as f32).collect();
        for (k, s) in [(16, 8), (11, 5), (7, 3)] {
            let w: Vec<_> = (0..6 * k).map(|i| (i % 3) as f32).collect();
            let b = [1., 2., 3.];
            let y = transposed(&x, &w, &b, 2, k, s, None);
            let mut expected = vec![];
            for o in 0..3 {
                let mut row = vec![b[o]; n * s];
                for c in 0..2 {
                    for t in 0..n {
                        for j in 0..k {
                            let at = (t * s + j).wrapping_sub((k - s) / 2);
                            if at < row.len() {
                                row[at] += x[c * n + t] * w[(c * 3 + o) * k + j];
                            }
                        }
                    }
                }
                expected.extend(row);
            }
            assert_eq!(y, expected);
        }
        assert_eq!(
            reflect_left(&[1., 2., 3., 4., 5., 6.], 2),
            [2., 1., 2., 3., 5., 4., 5., 6.]
        );
    }

    #[test]
    fn source_harmonics_and_unvoiced_noise() {
        let mut w = [0.; BINS];
        w[0] = 1.;
        // 12.5 Hz * 480 / 24000 = 1/4 turn, held over this single frame.
        let voiced = excitation(&[12.5], &w, 0., 7);
        let noise = excitation(&[10.], &w, 0., 7);
        assert_eq!(voiced.len(), HOP);
        assert_eq!(voiced, excitation(&[12.5], &w, 0., 7));
        let mut rng = Rng::new(7);
        for i in 0..HOP {
            let v = rng.normal();
            for _ in 1..BINS {
                rng.normal();
            }
            assert!((voiced[i] - (0.1 + 0.003 * v).tanh()).abs() < 1e-6);
            assert!((noise[i] - (v * 0.1 / 3.).tanh()).abs() < 1e-6);
        }
    }

    #[test]
    fn centered_hann_roundtrip_and_spectrum_layout() {
        let x: Vec<_> = (0..2 * HOP).map(|i| (i as f32 * 0.017).cos()).collect();
        let spec = stft(&x);
        let n = x.len() / STEP + 1;
        assert_eq!(spec.len(), SPEC * n);
        assert!(
            spec[BINS * n..(BINS + 1) * n]
                .iter()
                .all(|v| v.abs() < 1e-6)
        );
        let y = inverse(n, |t, j| {
            Complex::new(spec[j * n + t], spec[(BINS + j) * n + t])
        });
        assert_eq!(y.len(), x.len());
        for (a, b) in x.iter().zip(y) {
            assert!((a - b).abs() < 1e-6);
        }
        // DC only: magnitude 6, FFT divisor 16, sum(Hann)/sum(Hann²)=4/3.
        let mut z = vec![-100.; n * SPEC];
        z[..n].fill(6f32.ln());
        z[BINS * n..].fill(0.);
        assert!((istft(&z)[16] - 0.5).abs() < 1e-6);
        z[..n].fill(100.);
        assert_eq!(istft(&z)[16], 0.99);
    }
}
