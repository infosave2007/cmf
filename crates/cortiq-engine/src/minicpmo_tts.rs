//! MiniCPM-o 5.5, non-streaming speech-token decoder (one 25 Hz codebook).
//! This is the 20-layer Llama in the checkpoint's tts.* namespace, not
//! the Qwen text decoder and not the separate Token2wav waveform decoder.
//! Conditioning and sampling follow MiniCPMO._generate_speech_non_streaming
//! and MiniCPMTTS.generate (OpenBMB, MiniCPM-o-5_5).

use crate::{
    attention::{axpy_f32, dot_f32, rope_inv_freq, rope_rotate, softmax_row},
    inference::{rms_norm_into, silu},
    pool::{Pool, SendMut},
    qtensor::{f16_row_to_f32, f16_rows_dot},
    sampler::SplitMix64,
};
use cortiq_core::{
    CmfModel,
    types::{NormStyle, TensorDtype},
};

const LLM: usize = 2048;
const D: usize = 768;
const FF: usize = 3072;
const HD: usize = 64;
const LAYERS: usize = 20;
const CONTEXT: usize = 4096;
const VOCAB: usize = 248144;
const CODES: usize = 6562;
const EOS: u32 = CODES as u32 - 1;

fn bytes<'a>(
    m: &'a CmfModel,
    name: &str,
    shape: &[usize],
    dtype: TensorDtype,
) -> Result<&'a [u8], String> {
    let t = m
        .tensor(name)
        .ok_or_else(|| format!("MiniCPM-o TTS: missing {name}"))?;
    let n = shape.iter().product::<usize>() * if dtype == TensorDtype::F16 { 2 } else { 4 };
    if t.shape != shape || t.dtype != dtype || t.nbytes != n as u64 {
        return Err(format!(
            "MiniCPM-o TTS: expected {name} {dtype:?} {shape:?}, got {:?} {:?}",
            t.dtype, t.shape
        ));
    }
    m.tensor_bytes(name).map_err(|e| e.to_string())
}

fn vector(m: &CmfModel, name: &str) -> Result<Vec<f32>, String> {
    Ok(bytes(m, name, &[D], TensorDtype::F32)?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

#[derive(Clone, Copy)]
struct Matrix<'a> {
    data: &'a [u8],
    cols: usize,
}

impl<'a> Matrix<'a> {
    fn load(m: &'a CmfModel, name: &str, rows: usize, cols: usize) -> Result<Self, String> {
        Ok(Self {
            data: bytes(m, name, &[rows, cols], TensorDtype::F16)?,
            cols,
        })
    }

    fn row(self, index: usize, y: &mut [f32]) {
        assert_eq!(y.len(), self.cols);
        let stride = self.cols * 2;
        f16_row_to_f32(&self.data[index * stride..(index + 1) * stride], y);
    }

    fn apply(self, x: &[f32], y: &mut [f32], pool: Option<&Pool>) {
        project(&[self], x, y, pool);
    }
}

/// Stack equally shaped projections into one row job (Q/K/V, gate/up).
/// The FP16 weights stay mapped, including the 248k-row text embedding.
fn project(mats: &[Matrix<'_>], x: &[f32], y: &mut [f32], pool: Option<&Pool>) {
    let rows = y.len() / mats.len();
    let stride = 2 * x.len();
    assert_eq!(rows * mats.len(), y.len());
    assert!(
        mats.iter()
            .all(|w| w.cols == x.len() && w.data.len() == rows * stride)
    );
    let dst = SendMut::new(y.as_mut_ptr());
    let task = |mut a: usize, end: usize| {
        while a < end {
            let (m, r) = (a / rows, a % rows);
            let n = (end - a).min(rows - r);
            // SAFETY: run_rows assigns disjoint [a,end) intervals of y;
            // the synchronous call joins every worker before y is reused.
            let out = unsafe { std::slice::from_raw_parts_mut(dst.at(a), n) };
            f16_rows_dot(&mats[m].data[r * stride..(r + n) * stride], x, out);
            a += n;
        }
    };
    if let Some(p) = pool {
        p.run_rows(y.len(), &task);
    } else {
        task(0, y.len());
    }
}

struct Block<'a> {
    norm: Vec<f32>,
    post: Vec<f32>,
    qkv: [Matrix<'a>; 3],
    o: Matrix<'a>,
    gate_up: [Matrix<'a>; 2],
    down: Matrix<'a>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl<'a> Block<'a> {
    fn load(m: &'a CmfModel, i: usize, capacity: usize) -> Result<Self, String> {
        let prefix = format!("tts.model.layers.{i}.");
        let norm = |key: &str| vector(m, &format!("{prefix}{key}.weight"));
        let mat = |key: &str, r, c| Matrix::load(m, &format!("{prefix}{key}_proj.weight"), r, c);
        Ok(Self {
            norm: norm("input_layernorm")?,
            post: norm("post_attention_layernorm")?,
            qkv: [
                mat("self_attn.q", D, D)?,
                mat("self_attn.k", D, D)?,
                mat("self_attn.v", D, D)?,
            ],
            o: mat("self_attn.o", D, D)?,
            gate_up: [mat("mlp.gate", FF, D)?, mat("mlp.up", FF, D)?],
            down: mat("mlp.down", D, FF)?,
            keys: Vec::with_capacity(capacity * D),
            values: Vec::with_capacity(capacity * D),
        })
    }

    fn step(&mut self, h: &mut [f32], scratch: &mut Scratch, pool: Option<&Pool>) {
        let pos = self.keys.len() / D;
        rms_norm_into(h, &self.norm, 1e-6, NormStyle::Qwen, &mut scratch.x);
        project(&self.qkv, &scratch.x, &mut scratch.qkv, pool);
        let (q, kv) = scratch.qkv.split_at_mut(D);
        let (k, v) = kv.split_at_mut(D);
        // Hugging Face Llama rotate_half and ordinary causal MHA (12 KV heads).
        for head in q.chunks_exact_mut(HD).chain(k.chunks_exact_mut(HD)) {
            rope_rotate(head, pos, &scratch.freq);
        }
        self.keys.extend_from_slice(k);
        self.values.extend_from_slice(v);
        attend(
            q,
            &self.keys,
            &self.values,
            &mut scratch.x,
            &mut scratch.scores[..=pos],
        );
        self.o.apply(&scratch.x, &mut scratch.delta, pool);
        axpy_f32(h, &scratch.delta, 1.0);
        rms_norm_into(h, &self.post, 1e-6, NormStyle::Qwen, &mut scratch.x);
        project(&self.gate_up, &scratch.x, &mut scratch.ff, pool);
        let (gate, up) = scratch.ff.split_at_mut(FF);
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            *g = silu(*g) * u;
        }
        self.down.apply(gate, &mut scratch.delta, pool);
        axpy_f32(h, &scratch.delta, 1.0);
    }
}

fn attend(q: &[f32], keys: &[f32], values: &[f32], out: &mut [f32], scores: &mut [f32]) {
    let scale = (HD as f32).sqrt().recip();
    for (i, (qh, y)) in q.chunks_exact(HD).zip(out.chunks_exact_mut(HD)).enumerate() {
        let slice = i * HD..(i + 1) * HD;
        for (s, k) in scores.iter_mut().zip(keys.chunks_exact(D)) {
            *s = dot_f32(qh, &k[slice.clone()]) * scale;
        }
        softmax_row(scores);
        y.fill(0.0);
        for (&w, v) in scores.iter().zip(values.chunks_exact(D)) {
            axpy_f32(y, &v[slice.clone()], w);
        }
    }
}

struct Scratch {
    freq: Vec<f32>,
    x: Vec<f32>,
    delta: Vec<f32>,
    qkv: Vec<f32>,
    ff: Vec<f32>,
    scores: Vec<f32>,
}

impl Scratch {
    fn new(capacity: usize) -> Self {
        Self {
            freq: rope_inv_freq(HD, 10_000.0),
            x: vec![0.; D],
            delta: vec![0.; D],
            qkv: vec![0.; 3 * D],
            ff: vec![0.; 2 * FF],
            scores: vec![0.; capacity],
        }
    }
}

// torch.nn.utils.parametrizations.weight_norm(dim=0): one magnitude per
// output code, not the pre-normalized matrix and not one global scale.
fn head_scales(g: Matrix<'_>, v: Matrix<'_>) -> Result<Vec<f32>, String> {
    let mut scale = vec![0.; CODES];
    f16_row_to_f32(g.data, &mut scale);
    let mut row = vec![0.; D];
    for (i, a) in scale.iter_mut().enumerate() {
        v.row(i, &mut row);
        *a /= dot_f32(&row, &row).sqrt();
        if !a.is_finite() {
            return Err(format!("MiniCPM-o TTS: invalid weight norm at code {i}"));
        }
    }
    Ok(scale)
}

fn sample(scores: &mut [f32], history: &[u32], rng: &mut SplitMix64) -> Result<u32, String> {
    if !scores.iter().all(|x| x.is_finite()) {
        return Err("MiniCPM-o TTS: nonfinite audio logits".into());
    }
    for s in scores.iter_mut() {
        *s /= 0.8;
    }
    // The first draw has temperature only. Then apply the sign-safe
    // frequency penalty over the last 16 codes, top-p BEFORE top-k.
    for &id in history.iter().rev().take(16) {
        let s = &mut scores[id as usize];
        *s = if *s < 0.0 { *s * 1.05 } else { *s / 1.05 };
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
    }
    let mut mass: f32 = scores.iter().sum();
    if !history.is_empty() {
        let mut rank: Vec<usize> = (0..scores.len()).collect();
        rank.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        let threshold = 0.85 * mass;
        mass = 0.0;
        for (i, ix) in rank.into_iter().enumerate() {
            if i >= 25 || (i >= 3 && mass >= threshold) {
                scores[ix] = 0.0;
            } else {
                mass += scores[ix];
            }
        }
    }
    let mut r = rng.next_f32() * mass;
    let mut last = 0;
    for (id, &w) in scores.iter().enumerate() {
        if w > 0.0 {
            last = id as u32;
            if r < w {
                return Ok(last);
            }
            r -= w;
        }
    }
    Ok(last)
}

/// Non-streaming MiniCPM-o speech codes, not PCM. Supply ONLY the tokens
/// after the last <|tts_bos|> and before the first terminator. hidden is
/// [text_ids.len(), 2048] after the decoder's final RMSNorm, i.e. the
/// state after consuming each corresponding ID, not the state predicting it.
/// The audio EOS is excluded; a last code at the requested cap is retained.
pub fn generate(
    model: &CmfModel,
    text_ids: &[u32],
    hidden: &[f32],
    max_new_tokens: usize,
    seed: u64,
) -> Result<Vec<u32>, String> {
    let cfg = model
        .header
        .provenance
        .as_ref()
        .and_then(|p| p.pointer("/minicpmo/config/tts_config"))
        .ok_or("MiniCPM-o TTS: missing decoder configuration")?;
    if cfg["backbone_model"] != "llama"
        || cfg["condition_type"] != "tokens_and_hidden_merge"
        || cfg["num_hidden_layers"] != LAYERS
        || cfg["num_attention_heads"] != D / HD
        || cfg["num_key_value_heads"] != D / HD
        || cfg["num_vq"] != 1
        || cfg["normalize_projected_hidden_type"] != "l2_norm"
        || cfg["normalize_projected_hidden"] != true
        || cfg["disable_spk_emb"] != true
        || cfg["attention_type"] != "full_attention"
        || cfg["projector_type"] != "mlp"
        || cfg["llm_dim"] != LLM
        || cfg["text_eos_token_id"] != 248101
        || cfg["audio_bos_token_id"] != 248100
    {
        return Err("MiniCPM-o TTS: unsupported decoder geometry or conditioning".into());
    }
    let n = text_ids.len();
    if n == 0
        || n > CONTEXT - 2
        || hidden.len() != n * LLM
        || !hidden.iter().all(|x| x.is_finite())
        || text_ids.iter().any(|&id| id as usize >= VOCAB)
    {
        return Err("MiniCPM-o TTS: expected aligned text IDs and finite 2048-wide states".into());
    }
    if max_new_tokens == 0 || max_new_tokens > CONTEXT - n - 1 {
        return Err("MiniCPM-o TTS: speech budget exceeds the 4096-position decoder window".into());
    }

    let capacity = n + 2 + max_new_tokens - 1;
    let text = Matrix::load(model, "tts.emb_text.weight", VOCAB, D)?;
    let codes = Matrix::load(model, "tts.emb_code.0.weight", CODES, D)?;
    let w1 = Matrix::load(model, "tts.projector_semantic.linear1.weight", D, LLM)?;
    let w2 = Matrix::load(model, "tts.projector_semantic.linear2.weight", D, D)?;
    let b1 = vector(model, "tts.projector_semantic.linear1.bias")?;
    let b2 = vector(model, "tts.projector_semantic.linear2.bias")?;
    let head = Matrix::load(
        model,
        "tts.head_code.0.parametrizations.weight.original1",
        CODES,
        D,
    )?;
    let g = Matrix::load(
        model,
        "tts.head_code.0.parametrizations.weight.original0",
        CODES,
        1,
    )?;
    let scale = head_scales(g, head)?;
    let norm = vector(model, "tts.model.norm.weight")?;
    let mut layers = (0..LAYERS)
        .map(|i| Block::load(model, i, capacity))
        .collect::<Result<Vec<_>, _>>()?;
    let workers = Pool::from_env();
    let pool = workers.as_deref();
    let mut s = Scratch::new(capacity);
    let mut h = vec![0.; D];
    let mut logits = vec![0.; CODES];
    let mut rng = SplitMix64::new(seed);
    let mut generated = Vec::with_capacity(max_new_tokens);

    for pos in 0..capacity {
        if pos < n {
            text.row(text_ids[pos] as usize, &mut h);
            w1.apply(&hidden[pos * LLM..(pos + 1) * LLM], &mut s.x, pool);
            for (a, b) in s.x.iter_mut().zip(&b1) {
                *a = (*a + b).max(0.0);
            }
            w2.apply(&s.x, &mut s.delta, pool);
            axpy_f32(&mut s.delta, &b2, 1.0);
            let inv = dot_f32(&s.delta, &s.delta).sqrt().max(1e-12).recip();
            axpy_f32(&mut h, &s.delta, inv);
        } else if pos == n {
            text.row(248101, &mut h); // text EOS, no semantic projection
        } else if pos == n + 1 {
            text.row(248100, &mut h); // audio BOS in the text table
        } else {
            codes.row(generated[pos - n - 2] as usize, &mut h);
        }
        for layer in &mut layers {
            layer.step(&mut h, &mut s, pool);
        }
        if pos < n + 1 {
            continue;
        }
        rms_norm_into(&h, &norm, 1e-6, NormStyle::Qwen, &mut s.x);
        head.apply(&s.x, &mut logits, pool);
        for (l, a) in logits.iter_mut().zip(&scale) {
            *l *= a;
        }
        let next = sample(&mut logits, &generated, &mut rng)?;
        if next == EOS {
            break;
        }
        generated.push(next);
    }
    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_rows_across_projection_and_worker_boundaries() {
        // Non-multiple-of-four row count exercises the tail of the FP16 SIMD kernel.
        let raw = |value: f32| {
            cortiq_core::quant::f32_to_f16(value)
                .to_le_bytes()
                .repeat(37 * 32)
        };
        let data = [raw(0.25), raw(-0.5), raw(1.5)];
        let weights = data.each_ref().map(|data| Matrix { data, cols: 32 });
        let mut y = [f32::NAN; 111];
        project(&weights, &[1.; 32], &mut y, Some(&Pool::new(2)));
        for (row, want) in y.chunks_exact(37).zip([8., -16., 48.]) {
            assert!(row.iter().all(|&v| v == want));
        }
    }

    #[test]
    fn each_attention_head_reads_its_own_cached_rows() {
        let mut y = vec![0.; D];
        let v: Vec<_> = (0..3 * D)
            .map(|i| ((i / HD) % (D / HD) + 2 * (i / D)) as f32)
            .collect();
        attend(&vec![0.; D], &vec![0.; 3 * D], &v, &mut y, &mut [0.; 3]);
        for (i, row) in y.chunks_exact(HD).enumerate() {
            assert!(row.iter().all(|x| (x - (i + 2) as f32).abs() < 1e-5));
        }
    }

    #[test]
    fn first_draw_has_no_filters_then_limits_candidates() {
        let mut rng = SplitMix64::new(42);
        let mut scores = [0.; 64];
        sample(&mut scores, &[], &mut rng).unwrap();
        assert!(scores.iter().all(|&s| s == 1.));
        let mut scores = [0.; 64];
        for (i, s) in scores.iter_mut().enumerate() {
            *s = -(i as f32) * 0.001;
        }
        sample(&mut scores, &[0], &mut rng).unwrap();
        assert_eq!(scores.iter().filter(|&&s| s > 0.).count(), 25);
        let mut scores = [0.; 64];
        scores[0] = 12.;
        sample(&mut scores, &[3], &mut rng).unwrap();
        assert_eq!(scores.iter().filter(|&&s| s > 0.).count(), 3);
        assert!(sample(&mut [f32::NAN], &[], &mut rng).is_err());
    }
}
