//! StepAudio2 Token2wav's setup_cache / inference_chunk path. Keep the two
//! attention rates separate rather than duplicating the token-rate cache to
//! fit the mel-rate tensor (UpsampleConformerEncoderV2.forward_chunk).

use super::*;

const LOOKAHEAD: usize = 3;
const HISTORY: usize = 50; // 100 mel frames, in addition to the voice prompt
const MAX_CODES: usize = 500; // Flow's attention buffer holds 1000 mel frames

#[derive(Clone, Default)]
pub(super) struct Layer {
    keys: Vec<f32>,
    values: Vec<f32>,
    // The same projected offsets are used across chunks and turns.
    relative: Arc<[f32]>,
}

type AttentionRows<'a> = (&'a [f32], &'a [f32], &'a [f32]);

impl Layer {
    fn has_positions(&self, keys: usize) -> bool {
        self.relative.len() >= (2 * keys - 1) * D
    }

    pub(super) fn append(
        &mut self,
        keys: &[f32],
        values: &[f32],
        project: impl FnOnce() -> Result<Vec<f32>, String>,
    ) -> Result<AttentionRows<'_>, String> {
        self.keys.extend_from_slice(keys);
        self.values.extend_from_slice(values);
        let total = self.keys.len() / D;
        if !self.has_positions(total) {
            self.relative = project()?.into();
        }
        // Offsets total-1 .. -(queries-1) are all the rectangular shift reads.
        let first = self.relative.len() / D / 2 + 1 - total;
        let count = total + keys.len() / D - 1;
        Ok((
            &self.keys,
            &self.values,
            &self.relative[first * D..(first + count) * D],
        ))
    }

    fn retain(&mut self, prompt: usize, tail: usize) {
        for rows in [&mut self.keys, &mut self.values] {
            if rows.len() > (prompt + tail) * D {
                let start = rows.len() - tail * D;
                rows.copy_within(start.., prompt * D);
                rows.truncate((prompt + tail) * D);
            }
        }
    }
}

// Both convolution histories are two rows at token rate. Upsample1D
// stores four repeated rows; repeating the two-row prefix here is identical.
fn causal_patches(x: &[f32], previous: &[f32], repeat: usize) -> (Vec<f32>, Vec<f32>) {
    debug_assert_eq!(previous.len(), 2 * D);
    let kernel = 2 * repeat + 1;
    let joined = [previous, x].concat();
    let mut rows = patches(&joined, D, kernel, 0, repeat);
    rows.truncate(x.len() * repeat * kernel);
    (rows, joined[x.len()..].to_vec())
}

fn check(cancelled: &impl Fn() -> bool) -> Result<(), String> {
    if cancelled() {
        Err("MiniCPM-o conformer: interrupted".into())
    } else {
        Ok(())
    }
}

#[derive(Clone)]
struct Cache {
    prompt: usize,
    ahead: Vec<f32>,
    up: Vec<f32>,
    token: [Layer; 6],
    mel: [Layer; 4],
}

impl Cache {
    fn empty(prompt: usize) -> Self {
        Self {
            prompt,
            ahead: vec![0.0; 2 * D],
            up: vec![0.0; 2 * D],
            token: Default::default(),
            mel: Default::default(),
        }
    }

    fn stack(
        enc: &Encoder<'_>,
        name: &str,
        x: &mut [f32],
        layers: &mut [Layer],
        reserve: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Result<(), String> {
        let keys = (layers[0].keys.len() + x.len()) / D;
        // Warm the usual 25-code (plus short final) range once. A larger
        // custom chunk can grow the table without changing the offsets.
        let pe = if layers.iter().any(|kv| !kv.has_positions(keys)) {
            positions(keys.max(reserve))
        } else {
            Vec::new()
        };
        for (i, kv) in layers.iter_mut().enumerate() {
            check(cancelled)?;
            enc.block(&format!("{name}.{i}"), x, &pe, Some(kv))?;
        }
        Ok(())
    }

    fn forward(
        &mut self,
        enc: &Encoder<'_>,
        tokens: &[u32],
        last: bool,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        check(cancelled)?;
        let n = if last {
            tokens.len()
        } else {
            tokens.len().saturating_sub(LOOKAHEAD)
        };
        let past = self.token[0].keys.len() / D;
        if n == 0 || n > MAX_CODES - past || tokens.iter().any(|&t| t as usize >= VOCAB) {
            return Err("invalid MiniCPM-o conformer codes, lookahead or history length".into());
        }
        // A final call zero-pads *after* the embedding, not with code ID 0.
        // The valid windows of conv1 omit the last three inputs otherwise.
        let mut x = enc.codes(&[], tokens)?;
        let ahead = enc.ahead(&x, n)?;
        x.truncate(n * D);
        let (rows, next_ahead) = causal_patches(&ahead, &self.ahead, 1);
        add(
            &mut x,
            &enc.project("encoder.pre_lookahead_layer.conv2", &rows, &[D, D, 3])?,
        );
        let reserve = (self.prompt + HISTORY + 28).min(MAX_CODES);
        Self::stack(
            enc,
            "encoder.encoders",
            &mut x,
            &mut self.token,
            reserve,
            cancelled,
        )?;
        check(cancelled)?;
        let (rows, next_up) = causal_patches(&x, &self.up, 2);
        let up = enc.project("encoder.up_layer.conv", &rows, &[D, D, 5])?;
        let mut y = enc.embed("encoder.up_embed", &up)?;
        Self::stack(
            enc,
            "encoder.up_encoders",
            &mut y,
            &mut self.mel,
            2 * reserve,
            cancelled,
        )?;
        let y = enc.norm("encoder.after_norm", &y, 1e-5)?;
        let mu = enc.project("encoder_proj", &y, &[MEL, D])?;
        if mu.len() != 2 * n * MEL || !mu.iter().all(|v| v.is_finite()) {
            return Err("invalid MiniCPM-o streaming conformer output".into());
        }
        check(cancelled)?;
        // Commit both rates together only after all layers have succeeded.
        self.ahead = next_ahead;
        self.up = next_up;
        for kv in &mut self.token {
            kv.retain(self.prompt, HISTORY);
        }
        for kv in &mut self.mel {
            kv.retain(2 * self.prompt, 2 * HISTORY);
        }
        Ok(mu)
    }

    fn rewind(&mut self, codes: usize) {
        for (layers, rows) in [(&mut self.token[..], codes), (&mut self.mel[..], 2 * codes)] {
            for kv in layers {
                kv.keys.truncate(rows * D);
                kv.values.truncate(rows * D);
            }
        }
    }
}

/// Cached 25 Hz code → 50 Hz conditioning encoder. The voice snapshot and
/// projected relative tables are shared on clone and on turn reset.
#[derive(Clone)]
pub struct ConformerStream {
    model: Arc<CmfModel>,
    pool: Option<Arc<Pool>>,
    prompt: Arc<Cache>,
    current: Arc<Cache>,
    finished: bool,
}

impl ConformerStream {
    /// Warm the prompt as Token2wav.set_stream_cache does. Supply the original
    /// voice codes, not their repeated prefix. Returns the state, prompt
    /// `mu[2 * prompt_tokens.len(), 80]` and projected speaker vector [80].
    pub fn new(
        model: &Arc<CmfModel>,
        prompt_tokens: &[u32],
        spk: &[f32],
    ) -> Result<(Self, Vec<f32>, Vec<f32>), String> {
        Self::new_interruptible(model, prompt_tokens, spk, || false)
    }

    /// Check for disconnect or cancellation between prompt layers.
    pub fn new_interruptible(
        model: &Arc<CmfModel>,
        prompt_tokens: &[u32],
        spk: &[f32],
        cancelled: impl Fn() -> bool,
    ) -> Result<(Self, Vec<f32>, Vec<f32>), String> {
        check(&cancelled)?;
        if !(LOOKAHEAD..MAX_CODES).contains(&prompt_tokens.len()) {
            return Err("invalid MiniCPM-o streaming voice prompt length".into());
        }
        let pool = Pool::for_duplex();
        let enc = Encoder {
            model,
            pool: pool.as_deref(),
        };
        let s = enc.project(
            "spk_embed_affine_layer",
            &normalize_speaker(spk)?,
            &[MEL, SPK],
        )?;
        if !s.iter().all(|v| v.is_finite()) {
            return Err("invalid MiniCPM-o streaming speaker projection".into());
        }
        let mut prompt = Cache::empty(prompt_tokens.len());
        let ids = [prompt_tokens, &prompt_tokens[..LOOKAHEAD]].concat();
        let mu = prompt.forward(&enc, &ids, false, &cancelled)?;
        let prompt = Arc::new(prompt);
        let stream = Self {
            model: Arc::clone(model),
            pool,
            current: Arc::clone(&prompt),
            prompt,
            finished: false,
        };
        Ok((stream, mu, s))
    }

    pub fn reset(&mut self) {
        self.current = Arc::clone(&self.prompt);
        self.finished = false;
    }

    /// Non-final calls include three *real* lookahead codes. Keep them as
    /// the first three codes of the next call. A final call consumes all
    /// remaining codes. Output is row-major [2 * consumed, 80].
    pub fn push(&mut self, tokens: &[u32], last_chunk: bool) -> Result<Vec<f32>, String> {
        self.push_interruptible(tokens, last_chunk, || false)
    }

    /// Cancellation leaves the last completed chunk intact.
    pub fn push_interruptible(
        &mut self,
        tokens: &[u32],
        last_chunk: bool,
        cancelled: impl Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        if self.finished {
            return Err("MiniCPM-o conformer: reset before starting another turn".into());
        }
        check(&cancelled)?;
        if last_chunk && tokens.is_empty() {
            self.finished = true;
            return Ok(Vec::new());
        }
        let enc = Encoder {
            model: &self.model,
            pool: self.pool.as_deref(),
        };
        let state = Arc::make_mut(&mut self.current);
        let old = state.token[0].keys.len() / D;
        let result = state.forward(&enc, tokens, last_chunk, &cancelled);
        if result.is_err() {
            state.rewind(old);
        } else {
            self.finished = last_chunk;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_overlap_is_equivalent_even_for_a_single_code_tail() {
        let data: Vec<_> = (0..9 * D).map(|x| x as f32).collect();
        for repeat in [1, 2] {
            let mut history = vec![0.; 2 * D];
            let mut result = Vec::new();
            for chunk in data.chunks(4 * D) {
                let (rows, tail) = causal_patches(chunk, &history, repeat);
                result.extend(rows);
                history = tail;
            }
            assert_eq!(
                result,
                patches(&data, D, 2 * repeat + 1, 2 * repeat, repeat)
            );
            assert_eq!(history, &data[7 * D..]);
        }
    }

    #[test]
    fn relative_rows_remain_centred_after_a_split_and_trim() {
        let rows: Vec<_> = (0..13 * D).map(|v| (v / D) as f32).collect();
        let mut cache = Layer::default();
        let (_, _, p) = cache
            .append(&rows[..7 * D], &rows[..7 * D], || Ok(positions(16)))
            .unwrap();
        assert_eq!(p, positions(7));
        let (_, _, p) = cache
            .append(&rows[7 * D..], &rows[7 * D..], || panic!("reprojection"))
            .unwrap();
        assert_eq!(p, &positions(13)[..18 * D]);
        cache.retain(3, 4);
        assert_eq!(cache.keys, [&rows[..3 * D], &rows[9 * D..]].concat());
        assert_eq!(cache.keys, cache.values);
        let (_, _, p) = cache
            .append(&rows[..D], &rows[..D], || panic!("reprojection"))
            .unwrap();
        assert_eq!(p, &positions(8)[..8 * D]);
    }

    #[test]
    fn rectangular_attention_matches_padded_espnet_reshape() {
        // Materialise the vendor shift literally: prepend a zero column,
        // reshape (queries, 2*keys) to (2*keys, queries), drop the first
        // row, reshape back to (queries, 2*keys-1), then slice to keys.
        for n in [1, 7, TILE + 1] {
            let keys = n + 11;
            let panel = |rows: usize, scale: f32| {
                let mut p = vec![0.; rows * HD];
                for i in 0..rows {
                    p[i * HD] = (i as f32 + 1.) * scale;
                }
                p
            };
            let q = panel(n, 0.02);
            let k = panel(keys, 0.04);
            let v = panel(keys, 0.03);
            let p = panel(2 * keys - 1, 0.05);
            let y = attend_head(&q, &k, &v, &p, &[0.; HD], &[0.; HD]);
            let mut padded = Vec::new();
            for qi in q.chunks_exact(HD) {
                padded.push(0.);
                padded.extend(p.chunks_exact(HD).map(|pi| qi[0] * pi[0]));
            }
            for (i, bias) in padded[n..].chunks_exact(2 * keys - 1).enumerate() {
                let mut scores: Vec<_> = (0..keys)
                    .map(|j| (q[i * HD] * k[j * HD] + bias[j]) / 8.)
                    .collect();
                softmax_row(&mut scores);
                let expected: f32 = (0..keys).map(|j| scores[j] * v[j * HD]).sum();
                assert!((y[i * HD] - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    #[ignore = "needs a full CMF with Token2wav and stream_conformer_reference.py fixtures"]
    fn conformer_reference() {
        let dir = std::path::PathBuf::from(
            std::env::var_os("CMF_MINICPMO_CONFORMER_REF").expect("CMF_MINICPMO_CONFORMER_REF"),
        );
        let read = |name: &str| {
            let data = std::fs::read(dir.join(name)).unwrap();
            assert_eq!(data.len() % 4, 0);
            data.chunks_exact(4)
                .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let compare = |name: &str, got: &[f32]| {
            let want = read(name);
            assert!(!got.is_empty() && got.len() == want.len());
            let mut error = 0.0;
            let mut energy = 0.0;
            let mut max = 0.0f64;
            for (&g, &w) in got.iter().zip(&want) {
                let d = f64::from(g) - f64::from(w);
                max = max.max(d.abs());
                error += d * d;
                energy += f64::from(w).powi(2);
            }
            let rel = (error / energy).sqrt();
            eprintln!(
                "{name}: {} rows rel_l2={rel:.6e} max_abs={max:.6e}",
                got.len() / MEL
            );
            assert!(rel < 0.002, "{name} differs from CPU reference");
        };
        let model =
            Arc::new(CmfModel::open(std::env::var_os("CMF_MINICPMO_MODEL").unwrap()).unwrap());
        let codes: Vec<_> = crate::dit::cmf_f32(&model, "token2wav.voice.codes")
            .unwrap()
            .into_iter()
            .map(|v| v as u32)
            .collect();
        let speaker = crate::dit::cmf_f32(&model, "token2wav.voice.speaker").unwrap();
        let (mut stream, mu, spk) = ConformerStream::new(&model, &codes, &speaker).unwrap();
        compare("prompt.f32", &mu);
        compare("speaker.f32", &spk);
        let ids: Vec<_> = read("codes.f32").into_iter().map(|v| v as u32).collect();
        assert!(stream.push(&ids[..3], false).is_err());
        assert!(stream.push(&[0, 1, 2, 6561], false).is_err());
        // Interrupt in the upsampled stack, then replay the exact same codes.
        let ticks = std::cell::Cell::new(0);
        assert!(
            stream
                .push_interruptible(&ids[..10], false, || {
                    ticks.set(ticks.get() + 1);
                    ticks.get() == 11
                })
                .unwrap_err()
                .contains("interrupted")
        );
        let mut start = 0;
        for (i, n) in [7, 25, 25, 25, 3].into_iter().enumerate() {
            let last = start + n == ids.len();
            let end = start + n + if last { 0 } else { LOOKAHEAD };
            let got = stream.push(&ids[start..end], last).unwrap();
            assert_eq!(got.len(), n * 2 * MEL);
            compare(&format!("chunk{i}.f32"), &got);
            start += n;
            assert_eq!(
                stream.current.token[0].keys.len(),
                (codes.len() + start.min(HISTORY)) * D
            );
            assert_eq!(
                stream.current.mel[0].keys.len(),
                (codes.len() + start.min(HISTORY)) * D * 2
            );
        }
        assert!(stream.push(&ids[..10], false).is_err());
        stream.reset();
        compare("chunk0.f32", &stream.push(&ids[..10], false).unwrap());
        assert!(stream.push(&[], true).unwrap().is_empty());
    }
}
