//! MiniCPM-o 5.5 Token2wav: speech codes → DiT conditioning.
//!
//! Implements the CosyVoice2 CausalMaskedDiffWithXvec encoder and
//! UpsampleConformerEncoderV2 geometry from the checkpoint's flow.yaml.
//! Offline encoding sees the entire utterance. ConformerStream uses separate
//! token- and mel-rate caches and the real three-code lookahead.

use crate::{
    attention::softmax_row,
    gigaam::ops::{gemm_nn, gemm_nt},
    onevision2::layer_norm_rows,
    pool::Pool,
};
use cortiq_core::{CmfModel, TensorDtype};
use std::{
    borrow::Cow,
    sync::{Arc, OnceLock},
};

mod stream;
pub use stream::ConformerStream;

const D: usize = 512;
const HEADS: usize = 8;
const HD: usize = D / HEADS;
const FF: usize = 2048;
const VOCAB: usize = 6561;
const SPK: usize = 192;
const MEL: usize = 80;
const TILE: usize = 64;

/// ESPnet table in descending offset order: T-1, ..., 0, ..., -(T-1).
/// It is projected per layer, not added to the speech embeddings.
fn positions(n: usize) -> Vec<f32> {
    let mut table = vec![0.0; (2 * n - 1) * D];
    let step = -10_000.0f32.ln() / D as f32;
    for j in (0..D).step_by(2) {
        let freq = (j as f32 * step).exp();
        for i in 0..n {
            let (s, c) = (i as f32 * freq).sin_cos();
            let left = (n - 1 - i) * D + j;
            let right = (n - 1 + i) * D + j;
            table[left] = s;
            table[left + 1] = c;
            table[right] = -s;
            table[right + 1] = c;
        }
    }
    table
}

/// Time-major frames → rows of Conv1d patches with the checkpoint's
/// channel-major, tap-minor layout. Repeating rows here folds the nearest
/// neighbour upsample into the convolution without an intermediate tensor.
fn patches(x: &[f32], channels: usize, kernel: usize, left: usize, repeat: usize) -> Vec<f32> {
    let n = x.len() / channels * repeat;
    let mut rows = vec![0.0; n * channels * kernel];
    for (t, row) in rows.chunks_exact_mut(channels * kernel).enumerate() {
        for tap in 0..kernel {
            if let Some(j) = (t + tap).checked_sub(left).filter(|&j| j < n) {
                let src = &x[j / repeat * channels..];
                for (window, &v) in row.chunks_exact_mut(kernel).zip(src) {
                    window[tap] = v;
                }
            }
        }
    }
    rows
}

/// For queries a..b only keys + (b-a) - 1 relative positions are needed.
/// Tile the two products to avoid materialising a T × (2T-1) shift buffer.
fn attend_head(q: &[f32], k: &[f32], v: &[f32], p: &[f32], u: &[f32], r: &[f32]) -> Vec<f32> {
    let n = q.len() / HD;
    let keys = k.len() / HD;
    debug_assert!(keys >= n && p.len() >= (keys + n - 1) * HD);
    let tile = n.min(TILE);
    let mut y = vec![0.0; n * HD];
    let mut qu = vec![0.0; tile * HD];
    let mut qr = vec![0.0; tile * HD];
    let mut ac = vec![0.0; tile * keys];
    let mut bd = vec![0.0; tile * (keys + tile - 1)];
    for a in (0..n).step_by(TILE) {
        let b = (a + TILE).min(n);
        let rows = b - a;
        let span = keys + rows - 1;
        for (i, &x) in q[a * HD..b * HD].iter().enumerate() {
            qu[i] = x + u[i % HD];
            qr[i] = x + r[i % HD];
        }
        let scores = &mut ac[..rows * keys];
        gemm_nt(&qu[..rows * HD], k, scores, rows, keys, HD, None);
        let pos = &p[(n - b) * HD..(n - b + span) * HD];
        gemm_nt(
            &qr[..rows * HD],
            pos,
            &mut bd[..rows * span],
            rows,
            span,
            HD,
            None,
        );
        for (i, row) in scores.chunks_exact_mut(keys).enumerate() {
            // With a cached prefix the relative table is centred on keys-1,
            // but ESPnet's rel_shift reads P[queries-1-query+key].
            let offset = i * span + rows - 1 - i;
            for (s, &bias) in row.iter_mut().zip(&bd[offset..offset + keys]) {
                *s = (*s + bias) * 0.125;
            }
            softmax_row(row);
        }
        gemm_nn(scores, v, &mut y[a * HD..b * HD], rows, HD, keys, None);
    }
    y
}

fn normalize_speaker(x: &[f32]) -> Result<Vec<f32>, String> {
    if x.len() != SPK || !x.iter().all(|v| v.is_finite()) {
        return Err("MiniCPM-o Token2wav needs a finite 192-element speaker vector".into());
    }
    let norm = x
        .iter()
        .map(|&v| f64::from(v).powi(2))
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    Ok(x.iter().map(|&v| (f64::from(v) / norm) as f32).collect())
}

fn add(x: &mut [f32], y: &[f32]) {
    debug_assert_eq!(x.len(), y.len());
    for (a, &b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

struct Encoder<'a> {
    model: &'a CmfModel,
    pool: Option<&'a Pool>,
}

impl Encoder<'_> {
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Cow<'_, [f32]>, String> {
        let name = format!("token2wav.flow.{name}");
        let e = self
            .model
            .tensor(&name)
            .ok_or_else(|| format!("missing {name}"))?;
        if e.dtype != TensorDtype::F32
            || e.shape != shape
            || e.nbytes != 4 * shape.iter().product::<usize>() as u64
        {
            return Err(format!(
                "{name}: expected F32 {shape:?}, got {:?} {:?}",
                e.dtype, e.shape
            ));
        }
        let bytes = self.model.entry_bytes(e);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: align_to checks alignment, every f32 bit pattern is
            // valid, and the borrowed view cannot outlive the CMF mapping.
            let (prefix, floats, tail) = unsafe { bytes.align_to::<f32>() };
            if prefix.is_empty() && tail.is_empty() {
                return Ok(Cow::Borrowed(floats));
            }
        }
        Ok(Cow::Owned(
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
        ))
    }

    fn norm(&self, name: &str, x: &[f32], eps: f64) -> Result<Vec<f32>, String> {
        let w = self.tensor(&format!("{name}.weight"), &[D])?;
        let b = self.tensor(&format!("{name}.bias"), &[D])?;
        let mut y = vec![0.0; x.len()];
        layer_norm_rows(x, &w, &b, eps, &mut y, self.pool);
        Ok(y)
    }

    // Both Linear and Conv1d after im2col are contiguous rows of weights.
    fn project(&self, name: &str, x: &[f32], shape: &[usize]) -> Result<Vec<f32>, String> {
        let w = self.tensor(&format!("{name}.weight"), shape)?;
        let m = shape[0];
        let k = w.len() / m;
        let n = x.len() / k;
        debug_assert_eq!(n * k, x.len());
        let mut y = vec![0.0; n * m];
        crate::fcd_ops::gemm_nt(x, &w, &mut y, n, k, m, self.pool);
        if !name.ends_with(".linear_pos") {
            let b = self.tensor(&format!("{name}.bias"), &[m])?;
            for row in y.chunks_exact_mut(m) {
                add(row, &b);
            }
        }
        Ok(y)
    }

    fn embed(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let x = self.project(&format!("{name}.out.0"), x, &[D, D])?;
        let mut y = self.norm(&format!("{name}.out.1"), &x, 1e-5)?;
        let scale = (D as f32).sqrt();
        for val in &mut y {
            *val *= scale;
        }
        Ok(y)
    }

    fn attention(
        &self,
        name: &str,
        x: &[f32],
        pe: &[f32],
        cache: Option<&mut stream::Layer>,
    ) -> Result<Vec<f32>, String> {
        let linear = |which: &str, input: &[f32]| {
            self.project(&format!("{name}.linear_{which}"), input, &[D, D])
        };
        let (q, k, v) = (linear("q", x)?, linear("k", x)?, linear("v", x)?);
        let projected;
        let (k, v, p) = if let Some(cache) = cache {
            cache.append(&k, &v, || linear("pos", pe))?
        } else {
            projected = linear("pos", pe)?;
            (&k[..], &v[..], &projected[..])
        };
        let u = self.tensor(&format!("{name}.pos_bias_u"), &[HEADS, HD])?;
        let r = self.tensor(&format!("{name}.pos_bias_v"), &[HEADS, HD])?;
        let heads: [OnceLock<Vec<f32>>; HEADS] = std::array::from_fn(|_| OnceLock::new());
        let run = |lo: usize, hi: usize| {
            for h in lo..hi {
                let range = h * HD..(h + 1) * HD;
                let gather = |z: &[f32]| {
                    let mut rows = Vec::with_capacity(z.len() / HEADS);
                    for row in z.chunks_exact(D) {
                        rows.extend_from_slice(&row[range.clone()]);
                    }
                    rows
                };
                heads[h].get_or_init(|| {
                    attend_head(
                        &gather(&q),
                        &gather(k),
                        &gather(v),
                        &gather(p),
                        &u[range.clone()],
                        &r[range.clone()],
                    )
                });
            }
        };
        match self.pool {
            Some(pool) => pool.run_rows_grain(HEADS, 1, &run),
            None => run(0, HEADS),
        }
        let mut y = vec![0.0; x.len()];
        for (h, panel) in heads.into_iter().enumerate() {
            let head = panel.into_inner().expect("one job per head");
            for (row, slice) in y.chunks_exact_mut(D).zip(head.chunks_exact(HD)) {
                row[h * HD..(h + 1) * HD].copy_from_slice(slice);
            }
        }
        linear("out", &y)
    }

    fn block(
        &self,
        prefix: &str,
        x: &mut [f32],
        pe: &[f32],
        cache: Option<&mut stream::Layer>,
    ) -> Result<(), String> {
        // The block norms use 1e-12; the subsampling and final norms use 1e-5.
        let a = self.norm(&format!("{prefix}.norm_mha"), x, 1e-12)?;
        add(
            x,
            &self.attention(&format!("{prefix}.self_attn"), &a, pe, cache)?,
        );
        let b = self.norm(&format!("{prefix}.norm_ff"), x, 1e-12)?;
        let mut h = self.project(&format!("{prefix}.feed_forward.w_1"), &b, &[FF, D])?;
        crate::dory::silu_rows_plain(&mut h);
        add(
            x,
            &self.project(&format!("{prefix}.feed_forward.w_2"), &h, &[D, FF])?,
        );
        Ok(())
    }

    fn stack(&self, name: &str, depth: usize, x: &mut [f32]) -> Result<(), String> {
        let pe = positions(x.len() / D);
        for layer in 0..depth {
            self.block(&format!("{name}.{layer}"), x, &pe, None)?;
        }
        Ok(())
    }

    fn codes(&self, prompt: &[u32], tokens: &[u32]) -> Result<Vec<f32>, String> {
        let table = self.tensor("input_embedding.weight", &[VOCAB, D])?;
        let mut x = Vec::with_capacity((prompt.len() + tokens.len()) * D);
        for &id in prompt.iter().chain(tokens) {
            let i = id as usize * D;
            x.extend_from_slice(&table[i..i + D]);
        }
        self.embed("encoder.embed", &x)
    }

    fn ahead(&self, x: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        let mut ahead = self.project(
            "encoder.pre_lookahead_layer.conv1",
            &patches(x, D, 4, 0, 1)[..rows * D * 4],
            &[D, D, 4],
        )?;
        for v in &mut ahead {
            if *v < 0.0 {
                *v *= 0.01;
            }
        }
        Ok(ahead)
    }

    fn speech(&self, prompt: &[u32], tokens: &[u32]) -> Result<Vec<f32>, String> {
        let mut x = self.codes(prompt, tokens)?;
        let ahead = self.ahead(&x, x.len() / D)?;
        add(
            &mut x,
            &self.project(
                "encoder.pre_lookahead_layer.conv2",
                &patches(&ahead, D, 3, 2, 1),
                &[D, D, 3],
            )?,
        );
        self.stack("encoder.encoders", 6, &mut x)?;
        let up = self.project(
            "encoder.up_layer.conv",
            &patches(&x, D, 5, 4, 2),
            &[D, D, 5],
        )?;
        let mut y = self.embed("encoder.up_embed", &up)?;
        self.stack("encoder.up_encoders", 4, &mut y)?;
        let y = self.norm("encoder.after_norm", &y, 1e-5)?;
        self.project("encoder_proj", &y, &[MEL, D])
    }
}

/// Offline Token2wav encoder. Supply 25 Hz prompt and generated speech codes
/// without the speech EOS, and the 192-dimensional CampPlus x-vector.
/// Returns (mu, speaker) in frame-major layout. The first 2 * prompt_tokens.len()
/// rows of mu are the prompt; keep them for DiT and crop *after* flow matching.
pub fn encode(
    model: &Arc<CmfModel>,
    prompt_tokens: &[u32],
    tokens: &[u32],
    spk: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if tokens.is_empty()
        || prompt_tokens
            .iter()
            .chain(tokens)
            .any(|&id| id as usize >= VOCAB)
    {
        return Err(
            "MiniCPM-o Token2wav expects speech codes in 0..6561 and a nonempty continuation"
                .into(),
        );
    }
    let speaker = normalize_speaker(spk)?;
    let pool = Pool::from_env();
    let enc = Encoder {
        model,
        pool: pool.as_deref(),
    };
    let s = enc.project("spk_embed_affine_layer", &speaker, &[MEL, SPK])?;
    let mu = enc.speech(prompt_tokens, tokens)?;
    if !s.iter().chain(&mu).all(|x| x.is_finite()) {
        return Err("non-finite MiniCPM-o Token2wav conditioning".into());
    }
    Ok((mu, s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speaker_is_unit_normalized_before_projection() {
        let mut v = vec![0.0; SPK];
        assert_eq!(normalize_speaker(&v).unwrap(), v);
        v[..2].copy_from_slice(&[3., 4.]);
        assert_eq!(&normalize_speaker(&v).unwrap()[..2], &[0.6, 0.8]);
        v[2] = f32::NAN;
        assert!(normalize_speaker(&v).is_err());
        assert!(normalize_speaker(&v[..2]).is_err());
    }

    #[test]
    fn lookahead_and_nearest_upsample_match_conv_layout() {
        let x = [1., 10., 2., 20.];
        assert_eq!(
            patches(&x, 2, 4, 0, 1),
            [
                1., 2., 0., 0., 10., 20., 0., 0., 2., 0., 0., 0., 20., 0., 0., 0.
            ]
        );
        assert_eq!(
            patches(&x, 2, 3, 2, 1),
            [0., 0., 1., 0., 0., 10., 0., 1., 2., 0., 10., 20.]
        );
        let up = patches(&[1., 2., 3.], 1, 5, 4, 2);
        assert_eq!(&up[..5], &[0., 0., 0., 0., 1.]);
        assert_eq!(&up[25..], &[1., 2., 2., 3., 3.]);
    }

    #[test]
    fn espnet_offsets_are_descending_and_interleaved() {
        let pe = positions(3);
        assert_eq!(pe.len(), 5 * D);
        for i in 0..5 {
            let pos = 2.0 - i as f32;
            for k in [0, 2, 256, D - 2] {
                let a = pos * 10000.0f32.powf(-(k as f32) / D as f32);
                assert!((pe[i * D + k] - a.sin()).abs() < 1e-6);
                assert!((pe[i * D + k + 1] - a.cos()).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn tiled_relative_shift_matches_direct_scores() {
        for n in [1, 3, TILE + 3] {
            let panel = |rows: usize, scale: f32| {
                let mut z = vec![0.0; rows * HD];
                for t in 0..rows {
                    z[t * HD] = (t as f32 + 1.0) * scale;
                }
                z
            };
            let (q, k, v, p) = (
                panel(n, 0.02),
                panel(n, 0.04),
                panel(n, 0.01),
                panel(2 * n - 1, 0.1),
            );
            let mut u = [0.0; HD];
            let mut r = [0.0; HD];
            u[0] = -0.5;
            r[0] = 0.75;
            let y = attend_head(&q, &k, &v, &p, &u, &r);
            for i in 0..n {
                let mut sum = 0.0;
                let mut z = 0.0;
                for j in 0..n {
                    let a = (q[i * HD] + u[0]) * k[j * HD];
                    let b = (q[i * HD] + r[0]) * p[(n - 1 - i + j) * HD];
                    let weight = (f64::from(a + b) / 8.0).exp();
                    z += weight;
                    sum += weight * f64::from(v[j * HD]);
                }
                assert!((f64::from(y[i * HD]) - sum / z).abs() < 1e-5);
                assert_eq!(y[i * HD + 1], 0.0);
            }
        }
    }
}
