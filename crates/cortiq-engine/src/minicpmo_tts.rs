//! MiniCPM-o 5.5 speech-token decoder (one 25 Hz codebook).
//! This is the 20-layer Llama in the checkpoint's tts.* namespace, not
//! the Qwen text decoder and not the separate Token2wav waveform decoder.
//! Offline and duplex conditioning follow OpenBMB's MiniCPMTTS.generate
//! and generate_chunk, respectively (MiniCPM-o-5_5).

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
use std::sync::Arc;

const LLM: usize = 2048;
const D: usize = 768;
const FF: usize = 3072;
const HD: usize = 64;
const LAYERS: usize = 20;
const CONTEXT: usize = 4096;
const VOCAB: usize = 248144;
const CODES: usize = 6562;
const EOS: u32 = CODES as u32 - 1;
const TEXT_EOS: usize = 248101;
const AUDIO_BOS: usize = 248100;
// cap_duplex.py requests 26 draws. Only 25 enter the KV and the waveform.
const UNIT_DRAWS: usize = 26;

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

#[derive(Clone, Copy)]
enum Sampling {
    Offline,
    Duplex { suppress_eos: bool },
}

impl Sampling {
    fn for_unit(start: usize, n: usize, end_of_turn: bool) -> Result<Self, String> {
        // One audio BOS, optional text EOS, and at most 25 cached codes.
        if start + n + usize::from(end_of_turn) + UNIT_DRAWS > CONTEXT {
            return Err(
                "MiniCPM-o TTS: duplex turn exceeds the 4096-position decoder window".into(),
            );
        }
        Ok(Self::Duplex {
            suppress_eos: start != 0 && !end_of_turn,
        })
    }
}

fn sample(
    scores: &mut [f32],
    history: &[u32],
    rng: &mut SplitMix64,
    mode: Sampling,
) -> Result<u32, String> {
    if !scores.iter().all(|x| x.is_finite()) {
        return Err("MiniCPM-o TTS: nonfinite audio logits".into());
    }
    for s in scores.iter_mut() {
        *s /= 0.8;
    }
    // Repetition history is local to the current call, not the KV history.
    for &id in history.iter().rev().take(16) {
        let s = &mut scores[id as usize];
        *s = if *s < 0.0 { *s * 1.05 } else { *s / 1.05 };
    }
    if matches!(mode, Sampling::Duplex { suppress_eos: true }) {
        scores[EOS as usize] = f32::NEG_INFINITY;
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
    }
    let mut mass: f32 = scores.iter().sum();
    if !mass.is_finite() || mass <= 0.0 {
        return Err("MiniCPM-o TTS: invalid audio distribution".into());
    }
    // Only offline generate applies the top-p/top-k warpers. generate_chunk
    // runs the repetition processor alone and samples the full distribution.
    if matches!(mode, Sampling::Offline) && !history.is_empty() {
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

fn validate_unit(text_ids: &[u32], hidden: &[f32]) -> Result<(), String> {
    let n = text_ids.len();
    if n > CONTEXT - 2
        || hidden.len() != n * LLM
        || !hidden.iter().all(|x| x.is_finite())
        || text_ids.iter().any(|&id| id as usize >= VOCAB)
    {
        return Err("MiniCPM-o TTS: expected aligned text IDs and finite 2048-wide states".into());
    }
    Ok(())
}

// Each iteration first consumes the previous code (initially audio BOS).
// generate_chunk omits the unconsumed final draw, even when it is not EOS.
// This keeps the cached prefix exactly aligned with the returned codes.
fn draw_codes(
    mode: Sampling,
    attempts: usize,
    mut draw: impl FnMut(&[u32]) -> Result<u32, String>,
) -> Result<Vec<u32>, String> {
    let mut codes = Vec::with_capacity(attempts);
    for i in 0..attempts {
        let next = draw(&codes)?;
        if next == EOS || (i + 1 == attempts && matches!(mode, Sampling::Duplex { .. })) {
            break;
        }
        codes.push(next);
    }
    Ok(codes)
}

struct Decoder<'a> {
    text: Matrix<'a>,
    codes: Matrix<'a>,
    w1: Matrix<'a>,
    w2: Matrix<'a>,
    b1: Vec<f32>,
    b2: Vec<f32>,
    head: Matrix<'a>,
    scale: Vec<f32>,
    norm: Vec<f32>,
    layers: Vec<Block<'a>>,
    workers: Option<Arc<Pool>>,
    scratch: Scratch,
    h: Vec<f32>,
    logits: Vec<f32>,
    rng: SplitMix64,
}

impl<'a> Decoder<'a> {
    fn load(model: &'a CmfModel, seed: u64, capacity: usize) -> Result<Self, String> {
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
            || cfg["text_eos_token_id"] != TEXT_EOS
            || cfg["audio_bos_token_id"] != AUDIO_BOS
        {
            return Err("MiniCPM-o TTS: unsupported decoder geometry or conditioning".into());
        }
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
        let layers = (0..LAYERS)
            .map(|i| Block::load(model, i, capacity))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            text,
            codes,
            w1,
            w2,
            b1,
            b2,
            head,
            scale,
            norm,
            layers,
            workers: Pool::from_env(),
            scratch: Scratch::new(CONTEXT),
            h: vec![0.; D],
            logits: vec![0.; CODES],
            rng: SplitMix64::new(seed),
        })
    }

    fn advance(&mut self, cancelled: &dyn Fn() -> bool) -> Result<(), String> {
        for layer in &mut self.layers {
            // A listener can take over even in the middle of a token.
            // push_interruptible clears all layers after such an interruption.
            if cancelled() {
                return Err("MiniCPM-o TTS: interrupted".into());
            }
            layer.step(&mut self.h, &mut self.scratch, self.workers.as_deref());
        }
        Ok(())
    }

    fn condition(&mut self, id: u32, hidden: &[f32]) {
        let s = &mut self.scratch;
        let pool = self.workers.as_deref();
        self.text.row(id as usize, &mut self.h);
        self.w1.apply(hidden, &mut s.x, pool);
        for (a, b) in s.x.iter_mut().zip(&self.b1) {
            *a = (*a + b).max(0.);
        }
        self.w2.apply(&s.x, &mut s.delta, pool);
        axpy_f32(&mut s.delta, &self.b2, 1.);
        let inv = dot_f32(&s.delta, &s.delta).sqrt().max(1e-12).recip();
        axpy_f32(&mut self.h, &s.delta, inv);
    }

    fn unit(
        &mut self,
        text_ids: &[u32],
        hidden: &[f32],
        end_of_turn: bool,
        mode: Sampling,
        attempts: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<u32>, String> {
        // Every text ID is paired with the hidden state *after* consuming
        // that ID, not with the state that predicted it.
        for (&id, row) in text_ids.iter().zip(hidden.chunks_exact(LLM)) {
            self.condition(id, row);
            self.advance(cancelled)?;
        }
        if end_of_turn {
            self.text.row(TEXT_EOS, &mut self.h);
            self.advance(cancelled)?;
        }
        self.text.row(AUDIO_BOS, &mut self.h);
        draw_codes(mode, attempts, |history| {
            if let Some(&prev) = history.last() {
                self.codes.row(prev as usize, &mut self.h);
            }
            self.advance(cancelled)?;
            rms_norm_into(
                &self.h,
                &self.norm,
                1e-6,
                NormStyle::Qwen,
                &mut self.scratch.x,
            );
            self.head
                .apply(&self.scratch.x, &mut self.logits, self.workers.as_deref());
            for (l, a) in self.logits.iter_mut().zip(&self.scale) {
                *l *= a;
            }
            sample(&mut self.logits, history, &mut self.rng, mode)
        })
    }
}

/// Native 25 Hz code stream for one live duplex conversation. The model
/// mapping, normalized head, pool and scratch are kept for the whole session.
/// Only the TTS KV positions are per turn; the sampler continues across turns.
pub struct DuplexTts<'a> {
    decoder: Decoder<'a>,
}

impl<'a> DuplexTts<'a> {
    pub fn new(model: &'a CmfModel, seed: u64) -> Result<Self, String> {
        // Grow on demand rather than reserving 480 MiB for every live caller.
        Ok(Self {
            decoder: Decoder::load(model, seed, 64)?,
        })
    }

    /// Number of positions already consumed by the TTS decoder in this turn.
    pub fn cached_positions(&self) -> usize {
        self.decoder.layers[0].keys.len() / D
    }

    /// Drop a partial turn on barge-in. The next speaking unit is a first
    /// unit, with fresh RoPE positions and EOS enabled.
    pub fn interrupt(&mut self) {
        for layer in &mut self.decoder.layers {
            layer.keys.clear();
            layer.values.clear();
        }
    }

    /// Consume just this unit's LLM tokens and aligned [tokens, 2048] states.
    /// Exclude the listen/speak decision and chunk terminators; include a
    /// generated turn_eos and set end_of_turn. Empty speaking units are valid.
    /// The returned 0..=25 S3 codes never include the audio EOS.
    pub fn push(
        &mut self,
        ids: &[u32],
        hidden: &[f32],
        end_of_turn: bool,
    ) -> Result<Vec<u32>, String> {
        self.push_interruptible(ids, hidden, end_of_turn, || false)
    }

    /// Poll a caller's interrupt flag or generation counter during synthesis.
    /// A cancelled/incomplete unit returns Err and leaves no usable partial KV.
    pub fn push_interruptible(
        &mut self,
        ids: &[u32],
        hidden: &[f32],
        end_of_turn: bool,
        cancelled: impl Fn() -> bool,
    ) -> Result<Vec<u32>, String> {
        let start = self.cached_positions();
        let result = (|| {
            if cancelled() {
                return Err("MiniCPM-o TTS: interrupted".into());
            }
            validate_unit(ids, hidden)?;
            let mode = Sampling::for_unit(start, ids.len(), end_of_turn)?;
            let codes =
                self.decoder
                    .unit(ids, hidden, end_of_turn, mode, UNIT_DRAWS, &cancelled)?;
            if cancelled() {
                return Err("MiniCPM-o TTS: interrupted".into());
            }
            debug_assert_eq!(
                self.cached_positions(),
                start + ids.len() + usize::from(end_of_turn) + 1 + codes.len()
            );
            Ok(codes)
        })();
        if end_of_turn || result.is_err() {
            self.interrupt();
        }
        result
    }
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
    validate_unit(text_ids, hidden)?;
    let n = text_ids.len();
    if n == 0 || max_new_tokens == 0 || max_new_tokens > CONTEXT - n - 1 {
        return Err("MiniCPM-o TTS: expected nonempty text and a speech budget within the 4096-position decoder window".into());
    }
    Decoder::load(model, seed, n + 1 + max_new_tokens)?.unit(
        text_ids,
        hidden,
        true,
        Sampling::Offline,
        max_new_tokens,
        &|| false,
    )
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
        sample(&mut scores, &[], &mut rng, Sampling::Offline).unwrap();
        assert!(scores.iter().all(|&s| s == 1.));
        let mut scores = [0.; 64];
        for (i, s) in scores.iter_mut().enumerate() {
            *s = -(i as f32) * 0.001;
        }
        sample(&mut scores, &[0], &mut rng, Sampling::Offline).unwrap();
        assert_eq!(scores.iter().filter(|&&s| s > 0.).count(), 25);
        let mut scores = [0.; 64];
        scores[0] = 12.;
        sample(&mut scores, &[3], &mut rng, Sampling::Offline).unwrap();
        assert_eq!(scores.iter().filter(|&&s| s > 0.).count(), 3);
        assert!(sample(&mut [f32::NAN], &[], &mut rng, Sampling::Offline).is_err());
    }

    #[test]
    fn duplex_returns_only_the_codes_consumed_by_the_cache() {
        let mode = Sampling::for_unit(0, 1, false).unwrap();
        let mut draws = 0;
        let codes = draw_codes(mode, UNIT_DRAWS, |history| {
            assert!(history.iter().copied().eq(0..draws));
            draws += 1;
            Ok(draws - 1)
        })
        .unwrap();
        assert_eq!(draws, 26);
        assert!(codes.iter().copied().eq(0..25));
        assert!(
            draw_codes(mode, UNIT_DRAWS, |_| Ok(EOS))
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            draw_codes(mode, UNIT_DRAWS, |h| Ok([3, 4, EOS][h.len()])).unwrap(),
            [3, 4]
        );
        assert_eq!(
            draw_codes(Sampling::Offline, 2, |_| Ok(42)).unwrap(),
            [42, 42]
        );
    }

    #[test]
    fn duplex_masks_eos_only_between_units_and_uses_no_offline_warpers() {
        let mut rng = SplitMix64::new(17);
        let mut scores = vec![0.; CODES];
        for (start, end_of_turn) in [(0, false), (1, true), (0, true)] {
            scores.fill(-100.);
            scores[EOS as usize] = 100.;
            let mode = Sampling::for_unit(start, 0, end_of_turn).unwrap();
            assert_eq!(sample(&mut scores, &[], &mut rng, mode).unwrap(), EOS);
        }
        let mode = Sampling::for_unit(1, 0, false).unwrap();
        scores.fill(0.);
        scores[EOS as usize] = 100.;
        assert_ne!(sample(&mut scores, &[4, 4], &mut rng, mode).unwrap(), EOS);
        assert_eq!(scores[EOS as usize], 0.);
        assert_eq!(scores.iter().filter(|&&s| s > 0.).count(), CODES - 1);
    }

    #[test]
    fn duplex_accepts_empty_units_but_checks_alignment_and_turn_capacity() {
        assert!(validate_unit(&[], &[]).is_ok());
        assert!(validate_unit(&[1], &[]).is_err());
        assert!(validate_unit(&[1], &[f32::NAN; LLM]).is_err());
        assert!(validate_unit(&[VOCAB as u32], &[0.; LLM]).is_err());
        let start = CONTEXT - UNIT_DRAWS;
        assert!(Sampling::for_unit(start, 0, false).is_ok());
        assert!(Sampling::for_unit(start, 0, true).is_err());
        assert!(Sampling::for_unit(start, 1, false).is_err());
        assert!(Sampling::for_unit(start - 2, 1, true).is_ok());
    }

    #[test]
    #[ignore = "needs CMF_MINICPMO_MODEL pointing to a full MiniCPM-o CMF"]
    fn duplex_keeps_real_cache_and_cancels_mid_token() {
        let path = std::env::var_os("CMF_MINICPMO_MODEL").expect("CMF_MINICPMO_MODEL");
        let model = CmfModel::open(path).unwrap();
        let mut tts = DuplexTts::new(&model, 42).unwrap();
        let ids = [27];
        let hidden = [0.01; LLM];
        let t0 = std::time::Instant::now();
        let first = tts.push(&ids, &hidden, false).unwrap();
        let t1 = std::time::Instant::now();
        assert!(first.len() <= 25 && first.iter().all(|&c| c < EOS));
        assert_eq!(tts.cached_positions(), 2 + first.len());
        let before = tts.cached_positions();
        let prefix = tts.decoder.layers[0].keys.clone();
        let middle = tts.push(&[], &[], false).unwrap();
        let t2 = std::time::Instant::now();
        assert_eq!(middle.len(), 25);
        assert_eq!(tts.cached_positions(), before + 26);
        assert!(tts.decoder.layers[0].keys.starts_with(&prefix));
        assert!(tts.decoder.layers.iter().all(|layer| {
            layer.keys.len() == (before + 26) * D && layer.values.len() == layer.keys.len()
        }));
        let end = tts.push(&ids, &hidden, true).unwrap();
        eprintln!(
            "duplex TTS (codes, time): first ({}, {:?}), continuation ({}, {:?}), final ({}, {:?})",
            first.len(),
            t1 - t0,
            middle.len(),
            t2 - t1,
            end.len(),
            t2.elapsed()
        );
        assert!(end.len() <= 25 && end.iter().all(|&c| c < EOS));
        assert_eq!(tts.cached_positions(), 0);

        let polls = std::cell::Cell::new(0);
        let cancelled = tts.push_interruptible(&ids, &hidden, false, || {
            polls.set(polls.get() + 1);
            polls.get() == 6
        });
        assert_eq!(cancelled.unwrap_err(), "MiniCPM-o TTS: interrupted");
        assert!(
            tts.decoder
                .layers
                .iter()
                .all(|layer| layer.keys.is_empty() && layer.values.is_empty())
        );
        tts.push(&ids, &hidden, false).unwrap();
        assert!(tts.cached_positions() > 0);
        tts.interrupt();
        assert_eq!(tts.cached_positions(), 0);
    }
}
