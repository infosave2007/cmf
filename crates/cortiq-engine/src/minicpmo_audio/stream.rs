//! One microphone second per duplex unit. See cap_duplex.py (default
//! parameters and streaming_prefill), utils.encode_audio_streaming,
//! StreamingMelProcessorExact and MiniCPMO.get_audio_embedding_streaming.

use super::*;
use std::sync::Weak;

const LEAD: usize = 35 * SR / 1000;
const CARRY: usize = LEAD % HOP;
const CONTEXT: usize = 2; // 20 ms of mel on each side, except at the start
const SLIDE: usize = 10 * SR;
const POSITIONS: usize = SEGMENT / (2 * HOP);

#[derive(Default)]
pub(super) struct Mel {
    // Window includes the unconsumed 5 ms at the end. Only stable log-power
    // peaks need to be retained, not a full spectrogram or old CNN outputs.
    pcm: Vec<f32>,
    peaks: Vec<f32>,
}

impl Mel {
    pub(super) fn push(&mut self, pcm: &[f32]) -> Vec<f32> {
        debug_assert_eq!(pcm.len(), SR);
        let first = self.pcm.is_empty();
        if first {
            // The host pads to 1035 ms, but the extractor takes a hop-aligned
            // 1030 ms. Each subsequent 1000 ms starts with the 80-sample carry.
            self.pcm.resize(LEAD, 0.0);
        }
        self.pcm.extend_from_slice(pcm);
        if self.pcm.len() - CARRY >= SEGMENT {
            self.pcm.drain(..SLIDE);
            self.peaks.drain(..SLIDE / HOP);
            // The two leftmost windows now reflect at a new boundary.
            let signal = &self.pcm[..self.pcm.len() - CARRY];
            let left = log_power(signal, signal.len(), 0..(FFT / 2).div_ceil(HOP));
            for (dst, row) in self.peaks.iter_mut().zip(left.chunks_exact(MELS)) {
                *dst = peak(row);
            }
        }
        let signal = &self.pcm[..self.pcm.len() - CARRY];
        let frames = signal.len() / HOP;
        // The final frame reflects at the right edge: include its peak in
        // this unit's floor, but never emit it or cache it for the next unit.
        let stable = frames - 1;
        let width = SR / HOP + CONTEXT + if first { 0 } else { CONTEXT };
        let start = stable - width;
        let mut mel = log_power(signal, signal.len(), start..frames);
        self.peaks.truncate(start);
        self.peaks
            .extend(mel.chunks_exact(MELS).take(width).map(peak));
        let floor = if signal.len() < 5 * SR {
            -10.0
        } else {
            peak(&self.peaks).max(peak(&mel[width * MELS..])) - 8.0
        };
        mel.truncate(width * MELS);
        normalize(&mut mel, floor);
        mel
    }
}

/// Microphone state for a single live MiniCPM-o 5.5 session. This is
/// independent of the system voice prompt and of the LLM/TTS caches.
#[derive(Default)]
pub struct AudioStream {
    mel: Mel,
    kv: Vec<LayerKv>,
    past: usize,
    positions: Vec<f32>,
    model: Option<Weak<CmfModel>>,
    pool: Option<Arc<Pool>>,
}

// OpenBMB checks the length *before* stripping CNN context, but only
// commits the 50 actual rows to KV. This is not the mel window's slide.
fn reset_due(past: usize, mel_frames: usize) -> bool {
    past + mel_frames.div_ceil(2) >= POSITIONS
}

impl AudioStream {
    pub const UNIT_SAMPLES: usize = SR;
    pub const UNIT_ROWS: usize = CHUNK / POOL;

    /// Reset on a new session, not on listen/speak transitions or turn ends.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// One second of 16 kHz mono float microphone audio -> row-major
    /// `[10, 2048]`, without slot delimiters. Buffer transport fragments and
    /// pad any final partial second with silence before calling.
    pub fn encode_unit(&mut self, model: &Arc<CmfModel>, pcm: &[f32]) -> Result<Vec<f32>, String> {
        if pcm.len() != Self::UNIT_SAMPLES || !pcm.iter().all(|v| v.is_finite()) {
            return Err(
                "MiniCPM-o duplex expects exactly 16000 finite mono samples at 16 kHz".into(),
            );
        }
        if let Some(owner) = &self.model {
            if owner.as_ptr() != Arc::as_ptr(model) {
                return Err("reset the MiniCPM-o audio stream before changing models".into());
            }
        } else {
            self.pool = Pool::for_duplex();
            self.model = Some(Arc::downgrade(model));
            self.kv.resize_with(LAYERS, LayerKv::default);
        }
        let result = self.forward(model, pcm);
        if result.is_err() {
            // A failed layer leaves the individual KV cursors out of sync.
            self.reset();
        }
        result
    }

    fn forward(&mut self, model: &Arc<CmfModel>, pcm: &[f32]) -> Result<Vec<f32>, String> {
        let enc = Encoder {
            model,
            pool: self.pool.as_deref(),
        };
        if self.positions.is_empty() {
            self.positions = enc.tensor("apm.embed_positions.weight", &[POSITIONS, D])?;
        }
        let mel = self.mel.push(pcm);
        if reset_due(self.past, mel.len() / MELS) {
            for kv in &mut self.kv {
                kv.clear();
            }
            self.past = 0;
        }
        let conv = enc.conv("apm.conv1", &mel, MELS, 1)?;
        let mut x = enc.conv("apm.conv2", &conv, D, 2)?;
        // Keep the two-frame overlap through both convolutions, then drop
        // one CNN row at each edge (only at the right for the first unit).
        let end = x.len() - D;
        let x = &mut x[end - CHUNK * D..end];
        add(x, &self.positions[self.past * D..(self.past + CHUNK) * D]);
        for (i, kv) in self.kv.iter_mut().enumerate() {
            enc.layer(i, x, Some(kv))?;
        }
        let mut rows = Vec::with_capacity(Self::UNIT_ROWS * OUT);
        enc.project(x, &mut rows)?;
        if rows.len() != Self::UNIT_ROWS * OUT || !rows.iter().all(|v| v.is_finite()) {
            return Err("invalid MiniCPM-o duplex audio embeddings".into());
        }
        self.past += CHUNK;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_mel_matches_full_recomputation_at_window_edges() {
        let mut stream = Mel::default();
        let mut mic = vec![0.0; 560];
        for unit in 1..=40 {
            let mut x = vec![0.0; SR];
            // Distinguish the 35 ms left pad from the hop-aligned 30 ms
            // first chunk. Include impulses near both reflection edges.
            x[7] = 0.01;
            x[SR - 1] = 0.02;
            if unit == 5 {
                x[SR - 81] = 1.0;
            } else if unit == 10 {
                x[SR - 560 + 11] = 0.5;
            }
            mic.extend_from_slice(&x);
            let got = stream.push(&x);
            assert_eq!(got.len() / MELS, if unit == 1 { 102 } else { 104 });
            assert!(stream.pcm.len() < SEGMENT && stream.peaks.len() < SEGMENT / HOP);
            if !matches!(unit, 1 | 2 | 4 | 5 | 6 | 29 | 30 | 31 | 40) {
                continue;
            }
            // Reference recomputes the whole sliding STFT on every tick.
            let drop = match unit {
                1..=29 => 0,
                30..=39 => 10 * SR,
                _ => 20 * SR,
            };
            let window = &mic[drop..mic.len() - 80];
            let mut full = log_power(window, window.len(), 0..window.len() / HOP);
            let floor = if unit < 5 { -10.0 } else { peak(&full) - 8.0 };
            normalize(&mut full, floor);
            let end = (unit * SR - drop) / HOP + 2;
            let start = end.saturating_sub(104);
            assert_eq!(got, &full[start * MELS..end * MELS], "unit {unit}");
        }
    }

    #[test]
    fn kv_advances_only_by_core_frames_and_resets_before_overflow() {
        let mut past = 0;
        let mut resets = vec![];
        for unit in 1..=60 {
            if reset_due(past, if unit == 1 { 102 } else { 104 }) {
                resets.push(unit);
                past = 0;
            }
            past += CHUNK;
            assert!(past < POSITIONS);
        }
        assert_eq!(resets, [30, 59]);
    }

    #[test]
    fn cached_attention_matches_offline_chunk_mask_and_clear() {
        let split = CHUNK * D;
        let values = |p: usize| -> Vec<f32> {
            (0..2 * split)
                .map(|i| ((i % p) as f32 - 30.) / 64.)
                .collect()
        };
        let (q, k, v) = (values(73), values(53), values(61));
        let full = attention(&q, &k, &v, None, None);
        let mut cache = LayerKv::default();
        let pool = Pool::new(2);
        let step = |at: usize, kv: &mut LayerKv| {
            attention(
                &q[at..at + split],
                &k[at..at + split],
                &v[at..at + split],
                Some(&pool),
                Some(kv),
            )
        };
        assert_eq!(step(0, &mut cache), &full[..split]);
        assert_eq!(step(split, &mut cache), &full[split..]);
        cache.clear();
        assert_eq!(step(0, &mut cache), &full[..split]);
    }
}
