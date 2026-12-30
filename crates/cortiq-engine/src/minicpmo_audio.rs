//! MiniCPM-o 5.5 offline and duplex audio input, for the original apm.* and
//! audio_projection_layer.* tensors. A clip goes through Whisper-medium,
//! not the text decoder of an ASR model. Its projected frames replace just
//! the `<unk>` tokens inside the audio delimiters in the language prompt.
//!
//! OpenBMB reference (MiniCPM-o-5_5, 360ce87c): processing_minicpmo.py
//! (MiniCPMAAudioProcessor, get_audio_placeholder, audio_feature_extract)
//! and modeling_minicpmo.py (get_audio_embedding, MiniCPMWhisperEncoder).

use crate::{
    attention::softmax_row,
    gigaam::ops::{gemm_nn, gemm_nt},
    onevision2::{gelu_rows, layer_norm_rows},
    pool::Pool,
    qtensor::QTensor,
};
use cortiq_core::{CmfModel, TensorDtype};
use rustfft::{FftPlanner, num_complex::Complex};
use std::sync::{Arc, OnceLock};

mod stream;
pub use stream::AudioStream;

const SR: usize = 16_000;
const SEGMENT: usize = 30 * SR;
const FFT: usize = 400;
const HOP: usize = 160;
const MELS: usize = 80;
const D: usize = 1024;
const HEADS: usize = 16;
const HD: usize = D / HEADS;
const LAYERS: usize = 24;
const CHUNK: usize = 50; // one second at the output of conv2
const POOL: usize = 5;
const OUT: usize = 2048;

/// Number of language-model embeddings for one mono 16 kHz clip.
pub fn token_count(samples: usize) -> usize {
    samples.div_ceil(HOP).div_ceil(2) / POOL
}

fn checked_count(samples: usize) -> Result<usize, String> {
    let n = token_count(samples);
    if n == 0 {
        return Err("MiniCPM-o audio needs at least 1281 mono samples at 16 kHz".into());
    }
    if n + 2 > 262_144 {
        return Err("MiniCPM-o audio alone exceeds the model's context".into());
    }
    Ok(n)
}

/// Replace one `<audio>./</audio>` marker *after* rendering the chat template.
/// Offline chat wraps the entire clip once, even beyond a 30-second boundary.
pub fn placeholder(samples: usize) -> Result<String, String> {
    let n = checked_count(samples)?;
    Ok(format!("<|audio_start|>{}<|audio_end|>", "<unk>".repeat(n)))
}

// Area-normalised Slaney triangles, as in WhisperFeatureExtractor. The ASR
// frontend in whisper.rs has 128 filters; this encoder needs 80, not a crop.
fn filters() -> Vec<Vec<(usize, f32)>> {
    let step = 6.4f64.ln() / 27.0;
    let hi = 15.0 + 8.0f64.ln() / step;
    let edges: Vec<_> = (0..MELS + 2)
        .map(|i| {
            let m = hi * i as f64 / (MELS + 1) as f64;
            if m < 15.0 {
                m * (200.0 / 3.0)
            } else {
                1000.0 * ((m - 15.0) * step).exp()
            }
        })
        .collect();
    edges
        .windows(3)
        .map(|e| {
            let norm = 2.0 / (e[2] - e[0]);
            (0..=FFT / 2)
                .filter_map(|k| {
                    let f = k as f64 * SR as f64 / FFT as f64;
                    let triangle = ((f - e[0]) / (e[1] - e[0])).min((e[2] - f) / (e[2] - e[1]));
                    (triangle > 0.0).then_some((k, (norm * triangle) as f32))
                })
                .collect()
        })
        .collect()
}

// Raw log-power before floor selection. Offline Whisper reflects at the
// padded 30 s boundary; live Whisper reflects at the end of the window.
fn log_power(pcm: &[f32], samples: usize, frames: std::ops::Range<usize>) -> Vec<f32> {
    debug_assert!(samples >= FFT && samples >= pcm.len() && frames.end <= samples / HOP);
    let fft = FftPlanner::<f32>::new().plan_fft_forward(FFT);
    let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
    let mut buf = [Complex::default(); FFT];
    let angle = (std::f64::consts::TAU / FFT as f64) as f32;
    let window: [f32; FFT] = std::array::from_fn(|i| 0.5 - 0.5 * (angle * i as f32).cos());
    let filters = filters();
    let mut mel = Vec::with_capacity(frames.len() * MELS);
    for t in frames {
        for i in 0..FFT {
            let j = (t * HOP + i).abs_diff(FFT / 2);
            let j = if j < samples { j } else { 2 * samples - 2 - j };
            buf[i] = Complex::new(pcm.get(j).copied().unwrap_or(0.0) * window[i], 0.0);
        }
        fft.process_with_scratch(&mut buf, &mut scratch);
        for band in &filters {
            let power: f32 = band.iter().map(|&(k, w)| w * buf[k].norm_sqr()).sum();
            mel.push(power.max(1e-10).log10());
        }
    }
    mel
}

fn peak(values: &[f32]) -> f32 {
    values.iter().copied().fold(-10.0, f32::max)
}

fn normalize(mel: &mut [f32], floor: f32) {
    for v in mel {
        *v = (v.max(floor) + 4.0) * 0.25;
    }
}

/// `[valid mel frame, mel bin]`. Whisper pads the *wave* to 30 s before
/// centred, reflect-padded STFT. Keep even the last overlapping windows
/// for the dynamic floor before trimming by the sample attention mask.
fn log_mel(pcm: &[f32]) -> Vec<f32> {
    debug_assert!(!pcm.is_empty() && pcm.len() <= SEGMENT);
    // Remaining windows are all zero. The last (3001st) STFT frame is discarded.
    let frames = (pcm.len() + FFT / 2).div_ceil(HOP).min(SEGMENT / HOP);
    let mut mel = log_power(pcm, SEGMENT, 0..frames);
    let floor = peak(&mel) - 8.0;
    mel.truncate(pcm.len().div_ceil(HOP) * MELS);
    normalize(&mut mel, floor);
    mel
}

// The published APM compares *post*-CNN key indices with *pre*-CNN
// mel length. Thus valid queries can attend to padded frames, but never
// past the end of their one-second chunk. Keep that prefix of the shared
// batch width, including its exact parity for conv2's right padding.
fn padded_mel_frames(frames: usize, batch_frames: usize) -> usize {
    debug_assert!(frames <= batch_frames && batch_frames <= SEGMENT / HOP);
    let keys = frames.div_ceil(2).next_multiple_of(CHUNK).min(frames);
    batch_frames.min(2 * keys)
}

// Keep the checkpoint's [output, channel, tap] order. The temporal
// convolution has three taps, one sample of zero padding on either side.
fn patches(x: &[f32], channels: usize, stride: usize) -> Vec<f32> {
    let frames = x.len() / channels;
    let mut out = vec![0.0; frames.div_ceil(stride) * channels * 3];
    for (i, row) in out.chunks_exact_mut(3 * channels).enumerate() {
        for tap in 0..3 {
            let Some(t) = (i * stride + tap).checked_sub(1).filter(|&t| t < frames) else {
                continue;
            };
            for (c, patch) in row.chunks_exact_mut(3).enumerate() {
                patch[tap] = x[t * channels + c];
            }
        }
    }
    out
}

fn extend_head(panel: &mut Vec<f32>, src: &[f32], head: usize) {
    panel.reserve(src.len() / HEADS);
    for row in src.chunks_exact(D) {
        panel.extend_from_slice(&row[head * HD..(head + 1) * HD]);
    }
}

// Streaming K/V stay head-major so a new unit neither reprojects nor
// transposes the preceding units. Offline calls need no persistent panels.
#[derive(Default)]
struct LayerKv {
    heads: [(Vec<f32>, Vec<f32>); HEADS],
}

impl LayerKv {
    fn clear(&mut self) {
        for (k, v) in &mut self.heads {
            k.clear();
            v.clear();
        }
    }
}

/// Each query can see all earlier chunks and its entire current chunk.
/// Compute only these score rectangles; scratch per head is at most 50x1500.
fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    pool: Option<&Pool>,
    mut cache: Option<&mut LayerKv>,
) -> Vec<f32> {
    let n = q.len() / D;
    if let Some(cache) = cache.as_deref_mut() {
        for (h, (keys, values)) in cache.heads.iter_mut().enumerate() {
            extend_head(keys, k, h);
            extend_head(values, v, h);
        }
    }
    let cache = cache.as_deref();
    let heads: [OnceLock<Vec<f32>>; HEADS] = std::array::from_fn(|_| OnceLock::new());
    let run = |a: usize, b: usize| {
        for h in a..b {
            let gather = |src: &[f32]| {
                let mut panel = Vec::new();
                extend_head(&mut panel, src, h);
                panel
            };
            let mut q = gather(q);
            let local;
            let (k, v) = if let Some(cache) = cache {
                &cache.heads[h]
            } else {
                local = (gather(k), gather(v));
                &local
            };
            let past = k.len() / HD - n;
            debug_assert_eq!(past % CHUNK, 0);
            q.iter_mut().for_each(|x| *x *= 0.125); // 1 / sqrt(64)
            let mut scores = vec![0.0; CHUNK.min(n) * (past + n)];
            let mut y = vec![0.0; n * HD];
            for start in (0..n).step_by(CHUNK) {
                let end = (start + CHUNK).min(n);
                let keys = past + end;
                let rows = end - start;
                let s = &mut scores[..rows * keys];
                gemm_nt(
                    &q[start * HD..end * HD],
                    &k[..keys * HD],
                    s,
                    rows,
                    keys,
                    HD,
                    None,
                );
                for row in s.chunks_exact_mut(keys) {
                    softmax_row(row);
                }
                gemm_nn(
                    s,
                    &v[..keys * HD],
                    &mut y[start * HD..end * HD],
                    rows,
                    HD,
                    keys,
                    None,
                );
            }
            heads[h].set(y).expect("one job per head");
        }
    };
    match pool {
        Some(p) => p.run_rows_grain(HEADS, 1, &run),
        None => run(0, HEADS),
    }
    let mut out = vec![0.0; n * D];
    for (h, panel) in heads.into_iter().enumerate() {
        let panel = panel.into_inner().expect("all heads completed");
        for (dst, src) in out.chunks_exact_mut(D).zip(panel.chunks_exact(HD)) {
            dst[h * HD..(h + 1) * HD].copy_from_slice(src);
        }
    }
    out
}

fn add(x: &mut [f32], y: &[f32]) {
    debug_assert_eq!(x.len(), y.len());
    for (dst, &src) in x.iter_mut().zip(y) {
        *dst += src;
    }
}

fn pool_projected(x: &[f32], out: &mut Vec<f32>) {
    for group in x.chunks_exact(POOL * OUT) {
        let offset = out.len();
        out.resize(offset + OUT, 0.0);
        for row in group.chunks_exact(OUT) {
            add(&mut out[offset..], row);
        }
        for v in &mut out[offset..] {
            *v /= POOL as f32;
        }
    }
}

struct Encoder<'a> {
    model: &'a Arc<CmfModel>,
    pool: Option<&'a Pool>,
}

impl Encoder<'_> {
    fn check(&self, name: &str, shape: &[usize]) -> Result<(), String> {
        let m = self.model;
        let e = m
            .tensor(name)
            .ok_or_else(|| format!("missing MiniCPM-o audio tensor {name}"))?;
        let size = match e.dtype {
            TensorDtype::F16 | TensorDtype::Bf16 => 2,
            TensorDtype::F32 => 4,
            _ => return Err(format!("{name}: expected floating-point audio weights")),
        };
        if e.shape != shape || m.entry_bytes(e).len() != size * shape.iter().product::<usize>() {
            return Err(format!(
                "{name}: expected complete tensor of shape {shape:?}, got {:?}",
                e.shape
            ));
        }
        Ok(())
    }

    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        self.check(name, shape)?;
        crate::dit::cmf_f32(self.model, name)
    }

    fn bias(&self, name: &str, y: &mut [f32], width: usize) -> Result<(), String> {
        let b = self.tensor(&format!("{name}.bias"), &[width])?;
        for row in y.chunks_exact_mut(width) {
            add(row, &b);
        }
        Ok(())
    }

    fn conv(
        &self,
        name: &str,
        x: &[f32],
        channels: usize,
        stride: usize,
    ) -> Result<Vec<f32>, String> {
        let weight = format!("{name}.weight");
        self.check(&weight, &[D, channels, 3])?;
        let x = patches(x, channels, stride);
        let n = x.len() / (3 * channels);
        let mut y = vec![0.0; n * D];
        // The two F16 im2col filters keep the same [channel, tap] order as
        // patches(). Cache by CMF tensor, not the address of a temporary
        // f32 Vec, which can change on every microphone tick.
        let cuda = crate::gpu::cuda_active() && crate::gpu::enabled_here();
        #[cfg(feature = "cuda")]
        let done = cuda
            && n != 0
            && self.model.tensor_index(&weight).is_some_and(|idx| {
                self.model.tensors[idx].dtype == TensorDtype::F16
                    && crate::gpu_cuda::h3_matmat(self.model, idx, &x, n, D, 3 * channels, &mut y)
            });
        #[cfg(not(feature = "cuda"))]
        let done = false;
        if !done {
            let w = crate::dit::cmf_f32(self.model, &weight)?;
            if cuda {
                crate::fcd_ops::gemm_nt_host(&x, &w, &mut y, n, 3 * channels, D, self.pool);
            } else {
                crate::fcd_ops::gemm_nt(&x, &w, &mut y, n, 3 * channels, D, self.pool);
            }
        }
        self.bias(name, &mut y, D)?;
        gelu_rows(&mut y, self.pool);
        Ok(y)
    }

    fn linear(&self, name: &str, x: &[f32], k: usize, width: usize) -> Result<Vec<f32>, String> {
        let weight = format!("{name}.weight");
        self.check(&weight, &[width, k])?;
        let w = QTensor::from_model_f16_mapped(self.model, &weight)?;
        let n = x.len() / k;
        let mut y = vec![0.0; n * width];
        w.matmat_dev(x, n, &mut y, self.pool);
        // Whisper's keys alone have no bias.
        if !name.ends_with(".k_proj") {
            self.bias(name, &mut y, width)?;
        }
        Ok(y)
    }

    fn norm(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let w = self.tensor(&format!("{name}.weight"), &[D])?;
        let b = self.tensor(&format!("{name}.bias"), &[D])?;
        let mut y = vec![0.0; x.len()];
        layer_norm_rows(x, &w, &b, 1e-5, &mut y, self.pool);
        Ok(y)
    }

    fn layer(&self, i: usize, x: &mut [f32], cache: Option<&mut LayerKv>) -> Result<(), String> {
        let p = format!("apm.layers.{i}");
        let a = self.norm(&format!("{p}.self_attn_layer_norm"), x)?;
        let project = |which: &str| self.linear(&format!("{p}.self_attn.{which}_proj"), &a, D, D);
        let y = attention(
            &project("q")?,
            &project("k")?,
            &project("v")?,
            self.pool,
            cache,
        );
        add(
            x,
            &self.linear(&format!("{p}.self_attn.out_proj"), &y, D, D)?,
        );
        let b = self.norm(&format!("{p}.final_layer_norm"), x)?;
        let mut h = self.linear(&format!("{p}.fc1"), &b, D, 4 * D)?;
        gelu_rows(&mut h, self.pool);
        add(x, &self.linear(&format!("{p}.fc2"), &h, 4 * D, D)?);
        Ok(())
    }

    fn segment(&self, pcm: &[f32], batch_frames: usize, out: &mut Vec<f32>) -> Result<(), String> {
        let tokens = token_count(pcm.len());
        if tokens == 0 {
            return Ok(()); // sub-token remainder after a complete 30 s segment
        }
        let mut mel = log_mel(pcm);
        let width = padded_mel_frames(mel.len() / MELS, batch_frames);
        mel.resize(width * MELS, 0.0);
        let conv = self.conv("apm.conv1", &mel, MELS, 1)?;
        let mut x = self.conv("apm.conv2", &conv, D, 2)?;
        let pos = self.tensor("apm.embed_positions.weight", &[SEGMENT / (2 * HOP), D])?;
        let len = x.len();
        add(&mut x, &pos[..len]);
        for i in 0..LAYERS {
            self.layer(i, &mut x, None)?;
        }
        // Projection is frame-local. Don't project the padding or an
        // incomplete final pool window; ReLU must precede temporal averaging.
        self.project(&x[..tokens * POOL * D], out)
    }

    fn project(&self, x: &[f32], out: &mut Vec<f32>) -> Result<(), String> {
        let x = self.norm("apm.layer_norm", x)?;
        let mut h = self.linear("audio_projection_layer.linear1", &x, D, OUT)?;
        h.iter_mut().for_each(|a| *a = a.max(0.0));
        let features = self.linear("audio_projection_layer.linear2", &h, OUT, OUT)?;
        pool_projected(&features, out);
        Ok(())
    }
}

/// Encode one non-streaming mono clip (16 kHz, normalised float samples).
/// Output is row-major `[token_count(pcm.len()), 2048]`, without delimiter rows.
pub fn encode(model: &Arc<CmfModel>, pcm: &[f32]) -> Result<Vec<f32>, String> {
    encode_in_batch(model, pcm, pcm.len())
}

/// Encode one clip as part of an offline audio batch. `max_samples` is
/// the longest original clip in the prompt (including any reference voice).
/// Clips share only the zero-padding width, never attention or pooling.
pub fn encode_in_batch(
    model: &Arc<CmfModel>,
    pcm: &[f32],
    max_samples: usize,
) -> Result<Vec<f32>, String> {
    let n = checked_count(pcm.len())?;
    if max_samples < pcm.len() {
        return Err("MiniCPM-o batch maximum is shorter than the current audio clip".into());
    }
    let batch_frames = max_samples.min(SEGMENT).div_ceil(HOP);
    if !pcm.iter().all(|sample| sample.is_finite()) {
        return Err("MiniCPM-o audio contains non-finite samples".into());
    }
    let pool = Pool::from_env();
    let enc = Encoder {
        model,
        pool: pool.as_deref(),
    };
    let mut rows = Vec::with_capacity(n * OUT);
    for chunk in pcm.chunks(SEGMENT) {
        enc.segment(chunk, batch_frames, &mut rows)?;
    }
    if rows.len() != n * OUT || !rows.iter().all(|v| v.is_finite()) {
        return Err("invalid MiniCPM-o audio embeddings".into());
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_matches_complete_pool_windows() {
        for (samples, expected) in [
            (1280, 0),
            (1281, 1),
            (1600, 1),
            (2880, 1),
            (2881, 2),
            (SR, 10),
            (SR + SR / 2, 15),
            (SEGMENT, 300),
            (SEGMENT + 1281, 301),
        ] {
            assert_eq!(token_count(samples), expected);
            if expected == 0 {
                assert!(placeholder(samples).is_err());
            } else {
                let text = placeholder(samples).unwrap();
                let body = text
                    .strip_prefix("<|audio_start|>")
                    .unwrap()
                    .strip_suffix("<|audio_end|>")
                    .unwrap();
                assert_eq!(body, "<unk>".repeat(expected));
            }
        }
        assert!(placeholder(usize::MAX).is_err());
    }

    #[test]
    fn slaney_log_mel_matches_independent_stft() {
        // NumPy float64 reference: right-pad to 480000, reflect 200 on
        // either side, rfft with np.hanning(401)[:-1], hop 160, drop last.
        let mut pcm = vec![0.0; 3401];
        pcm[9] = 0.5;
        pcm[219] = -0.25;
        pcm[3399] = 1.0;
        let mel = log_mel(&pcm);
        assert_eq!(mel.len(), 22 * MELS);
        for (frame, band, value) in [
            (0, 0, 0.5956235),
            (0, 13, 0.3128556),
            (0, 79, 0.4758426),
            (1, 39, 0.2637588),
            (7, 0, -1.3998249),
            (21, 79, 0.5784601),
        ] {
            assert!((mel[frame * MELS + band] - value).abs() < 1e-5);
        }
        assert!(log_mel(&[0.0; 1600]).iter().all(|&x| x == -1.5));
    }

    #[test]
    fn convolution_and_pooling_keep_time_order() {
        let x = [1., 2., 3., 4., 5., 6.];
        assert_eq!(
            patches(&x, 2, 2),
            [0., 1., 3., 0., 2., 4., 3., 5., 0., 4., 6., 0.]
        );
        assert_eq!(&patches(&x, 2, 1)[6..12], &[1., 3., 5., 2., 4., 6.]);
        let features: Vec<f32> = (0..11 * OUT).map(|i| (i / OUT) as f32).collect();
        let mut out = Vec::new();
        pool_projected(&features, &mut out);
        assert_eq!(out.len(), 2 * OUT);
        assert_eq!((out[0], out[OUT - 1], out[OUT]), (2., 2., 7.));
    }

    #[test]
    fn mixed_length_audio_preserves_visible_keys_and_conv_padding() {
        for (frames, batch, width) in [
            (128, 128, 128), // 12 tokens, 64 keys when sent alone
            (128, 169, 169), // same tokens, 85 keys with an odd-length companion
            (128, 600, 200), // 100 keys: next second is invisible
            (9, 3000, 18),   // key count capped by original mel length
            (99, 99, 99),
            (99, 100, 100), // same key count, different last conv2 input
            (3000, 3000, 3000),
        ] {
            assert_eq!(padded_mel_frames(frames, batch), width);
            // One channel with nonzero bias exposes the difference between
            // zeros before conv1 and padding after it. Compare against doing
            // both convolutions over the entire padded batch.
            let convolve = |len: usize| {
                let mut x = vec![0.0; len];
                x[..frames].fill(1.0);
                for stride in [1, 2] {
                    x = patches(&x, 1, stride)
                        .chunks_exact(3)
                        .map(|row| row.iter().sum::<f32>() + 1.0)
                        .collect();
                }
                x
            };
            let short = convolve(width);
            let full = convolve(batch);
            for q in 0..frames.div_ceil(2) {
                let chunk_end = (q / CHUNK + 1) * CHUNK;
                let visible = chunk_end.min(frames).min(full.len());
                assert_eq!(&short[..chunk_end.min(short.len())], &full[..visible]);
            }
        }
    }

    #[test]
    fn attention_is_bidirectional_within_each_second_only() {
        let n = CHUNK + 1;
        let q = vec![0.0; n * D];
        let v: Vec<f32> = (0..n * D)
            .map(|i| ((i / D) + (i % D) / HD) as f32)
            .collect();
        let y = attention(&q, &q, &v, None, None);
        for t in [0, 49, 50] {
            for h in 0..HEADS {
                let mean = if t == 50 { 25.0 } else { 24.5 };
                assert!((y[t * D + h * HD] - (mean + h as f32)).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn scaled_dot_and_head_layout() {
        let mut q = vec![0.0; 2 * D];
        let mut k = q.clone();
        let mut v = q.clone();
        q[0] = 8.0;
        k[D] = 3.0f32.ln();
        v[D] = 2.0;
        let y = attention(&q, &k, &v, Some(&Pool::new(2)), None);
        assert!((y[0] - 1.5).abs() < 1e-5);
        assert!((y[D] - 1.0).abs() < 1e-5);
        assert_eq!(y[HD], 0.0);
    }

    /// Compare both sides of the AP tower against independent PyTorch CPU
    /// fixtures from audio_reference.py. Files are little-endian row-major f32.
    #[test]
    #[ignore = "needs a full MiniCPM-o CMF and reference embeddings"]
    fn ap_reference() {
        reference("CMF_MINICPMO_AUDIO_REF", false);
    }

    /// Generate fixtures with scripts/minicpmo/stream_audio_reference.py.
    #[test]
    #[ignore = "needs a full MiniCPM-o CMF and streaming reference embeddings"]
    fn stream_reference() {
        reference("CMF_MINICPMO_STREAM_AUDIO_REF", true);
    }

    fn reference(env: &str, streaming: bool) {
        let dir = std::path::PathBuf::from(std::env::var_os(env).expect(env));
        let read = |name: &str| -> Vec<f32> {
            let bytes = std::fs::read(dir.join(name)).unwrap();
            assert_eq!(bytes.len() % 4, 0, "{name}: incomplete last value");
            bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect()
        };
        let compare = |name: &str, got: &[f32], width: usize, limit: f64| {
            let reference = read(name);
            assert_eq!(got.len(), reference.len(), "{name}: wrong size");
            assert!(!got.is_empty() && got.len() % width == 0);
            let (mut delta, mut energy, mut max_abs, mut min_cos) = (0.0, 0.0, 0.0f64, 1.0f64);
            for (a, b) in got.chunks_exact(width).zip(reference.chunks_exact(width)) {
                let (mut aa, mut ab, mut bb) = (0.0, 0.0, 0.0);
                for (&x, &y) in a.iter().zip(b) {
                    let (x, y) = (f64::from(x), f64::from(y));
                    assert!(x.is_finite() && y.is_finite());
                    aa += x * x;
                    ab += x * y;
                    bb += y * y;
                    delta += (x - y).powi(2);
                    max_abs = max_abs.max((x - y).abs());
                }
                energy += bb;
                if bb > 0.0 {
                    assert!(aa > 0.0, "{name}: all-zero output row");
                    min_cos = min_cos.min(ab / (aa * bb).sqrt());
                }
            }
            let rel = (delta / energy).sqrt();
            eprintln!(
                "{name}: {} rows, rel_l2={rel:.6e}, max_abs={max_abs:.6e}, min_row_cos={min_cos:.8}",
                got.len() / width
            );
            assert!(
                rel <= limit && min_cos >= 0.999,
                "{name}: reference mismatch"
            );
        };
        let pcm = read("pcm.f32");
        let path = std::env::var_os("CMF_MINICPMO_MODEL").expect("CMF_MINICPMO_MODEL");
        let model = Arc::new(CmfModel::open(path).unwrap());
        if streaming {
            assert!(pcm.len() >= 2 * SR && pcm.len() % SR == 0);
            let mut frontend = stream::Mel::default();
            let mel: Vec<_> = pcm.chunks(SR).flat_map(|p| frontend.push(p)).collect();
            compare("mel.f32", &mel, MELS, 0.002);
            let mut stream = AudioStream::default();
            let mut rows = Vec::new();
            for chunk in pcm.chunks(SR) {
                assert!(stream.encode_unit(&model, &chunk[..SR - 1]).is_err());
                let unit = stream.encode_unit(&model, chunk).unwrap();
                assert_eq!(unit.len(), 10 * OUT);
                rows.extend(unit);
            }
            compare("embeddings.f32", &rows, OUT, 0.01);
            stream.reset();
            let first = stream.encode_unit(&model, &pcm[..SR]).unwrap();
            let error = first
                .iter()
                .zip(&rows)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(error < 1e-4, "previous session leaked: {error}");
            return;
        }
        let mel: Vec<f32> = pcm.chunks(SEGMENT).flat_map(log_mel).collect();
        compare("mel.f32", &mel, MELS, 0.002);
        let rows = encode(&model, &pcm).unwrap();
        compare("embeddings.f32", &rows, OUT, 0.01);
        assert!(encode_in_batch(&model, &pcm, pcm.len() - 1).is_err());
        if dir.join("meta.json").is_file() {
            let meta: serde_json::Value =
                serde_json::from_slice(&std::fs::read(dir.join("meta.json")).unwrap()).unwrap();
            if let Some(max) = meta.get("batch_max_samples") {
                let max = usize::try_from(max.as_u64().unwrap()).unwrap();
                let rows = encode_in_batch(&model, &pcm, max).unwrap();
                compare("batch_embeddings.f32", &rows, OUT, 0.01);
            }
        }
    }
}
