//! MiniCPM-o 5.5 explicit duplex units (OpenBMB cap_duplex.py). One live
//! session owns one pipeline. An input unit may arrive while the previous
//! unit is being spoken; the speech worker never borrows the pipeline.
use super::{Pipeline, PrefillIn};
use crate::{
    gpu, inference,
    minicpmo::{self as omni, Canvas},
    minicpmo_audio::{self as audio, AudioStream},
    minicpmo_vision as vision,
    sampler::{SamplerConfig, SamplerScratch, SplitMix64, sample_with_scratch},
};
use cortiq_core::CmfModel;
use std::sync::{Arc, atomic::Ordering};

pub fn supported(model: &CmfModel) -> bool {
    omni::can_speak(model)
        && model.header.provenance.as_ref().is_some_and(|p| {
            p.pointer("/minicpmo/causal_hift_included")
                .is_some_and(|v| v == true)
                && p.pointer("/minicpmo/config/duplex_slot_protocol")
                    .is_some_and(|v| v == true)
        })
        && model
            .tensor("token2wav.hift_causal.conv_pre.bias")
            .is_some()
}

/// A model with a voice pack may still be on an incompatible device path.
/// Check this before the browser asks for microphone or camera access.
pub fn backend_supported() -> bool {
    !gpu::enabled_here()
        || ((gpu::cuda_active() || gpu::wgpu_active())
            && gpu::wgpu_graph_on(gpu::GraphPhase::Decode)
            && gpu::wgpu_graph_on(gpu::GraphPhase::Prefill)
            && std::env::var("CMF_BATCH_K")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .is_none_or(|k| k >= 2))
}

struct Tokens {
    unit: u32,
    end: u32,
    video: [u32; 2],
    audio: [u32; 2],
    spoken: [u32; 2],
    image: [u32; 2],
    listen: u32,
    speak: u32,
    chunk: u32,
    chunk_tts: u32,
    turn_end: u32,
    pad: u32,
}

impl Tokens {
    fn new(pipe: &Pipeline) -> Result<Self, String> {
        let id = |s: &str| {
            pipe.tokenizer
                .token_to_id(s)
                .filter(|&i| (i as usize) < pipe.vocab_size)
                .ok_or_else(|| format!("MiniCPM-o live: missing {s}"))
        };
        let ids = Self {
            unit: id("<unit>")?,
            end: id("</unit>")?,
            video: [id("<user_video_slot>")?, id("</user_video_slot>")?],
            audio: [id("<user_audio_slot>")?, id("</user_audio_slot>")?],
            spoken: [id("<ai_spoken_slot>")?, id("</ai_spoken_slot>")?],
            image: [id("<image>")?, id("</image>")?],
            listen: id("<|listen|>")?,
            speak: id("<|speak|>")?,
            chunk: id("<|chunk_eos|>")?,
            chunk_tts: id("<|chunk_tts_eos|>")?,
            turn_end: id("<|turn_eos|>")?,
            pad: id("<|tts_pad|>")?,
        };
        if [
            ids.unit,
            ids.end,
            ids.listen,
            ids.speak,
            ids.chunk,
            ids.chunk_tts,
            ids.turn_end,
            ids.pad,
        ]
        .iter()
        .any(|&i| i >= 248144)
            || ids.turn_end != 248143
        {
            return Err("MiniCPM-o live: unexpected control IDs for the TTS vocabulary".into());
        }
        Ok(ids)
    }
}

// Only on the boundary of an explicit barge-in: a very short remainder
// or voice still present at the end of the block is not a turn boundary.
// Let the slot classifier decide on a complete, already finished question.
// The rest of the call (including overlapping speech) uses no audio gate.
fn yield_floor(pcm: &[f32], before: usize) -> bool {
    if before > pcm.len() / 2 {
        return true;
    }
    let tail = &pcm[pcm.len().saturating_sub(1920)..]; // 120 ms at 16 kHz
    tail.iter().map(|x| x * x).sum::<f32>() > 0.004_f32.powi(2) * tail.len() as f32
}

fn speak_probability(listen: f32, speak: f32) -> Result<f32, String> {
    if !listen.is_finite() || !speak.is_finite() {
        return Err("MiniCPM-o live: invalid decision logits".into());
    }
    Ok(1. / (1. + (listen - speak).exp()))
}

#[derive(Debug)]
pub struct Unit {
    pub text: String,
    pub speaking: bool,
    pub end_of_turn: bool,
    pub p_speak: f32,
    pub ids: Vec<u32>,
    pub hidden: Vec<f32>,
}

pub struct Duplex<'p> {
    pipe: &'p mut Pipeline,
    model: Arc<CmfModel>,
    ids: Tokens,
    mic: AudioStream,
    // The trailing delimiter rows have no consumers until the next unit.
    closing: Vec<f32>,
    decision: [Vec<f32>; 2],
    pos: usize,
    canvas: i64,
    speaking: bool,
    interrupted_at: Option<usize>,
    rng: SplitMix64,
    recent: Vec<u32>,
    sampling: SamplerConfig,
    scratch: SamplerScratch,
}

impl Drop for Duplex<'_> {
    fn drop(&mut self) {
        self.pipe.prompt_mrope = None;
        self.pipe.speech_states = None;
        self.pipe.graph_want_logits = false;
        self.pipe.graph_logits = None;
        self.pipe.graph_failed.store(false, Ordering::Relaxed);
        self.pipe.reset_session();
    }
}

impl<'p> Duplex<'p> {
    pub fn new(pipe: &'p mut Pipeline, seed: u64) -> Result<Self, String> {
        let model = pipe
            .model
            .clone()
            .filter(|m| supported(m))
            .ok_or("MiniCPM-o live: expected a complete duplex CMF")?;
        if !pipe.can_prefill_batched()
            || pipe.o1_active()
            || pipe.gpu_plan.is_some()
            || pipe.dyn_router.is_some()
            || pipe.hidden_size != 2048
            || pipe.mrope_sections != Some([11, 11, 10])
        {
            return Err("MiniCPM-o live requires a standard, unsplit 5.5 pipeline".into());
        }
        let ids = Tokens::new(pipe)?;
        let sampling = SamplerConfig {
            temperature: 0.7,
            top_k: 100,
            top_p: 0.8,
            min_p: 0.,
            repetition_penalty: 1.05,
            penalty_window: 512,
            presence_penalty: 0.,
            ..Default::default()
        };
        if !backend_supported()
            || (gpu::enabled_here() && (pipe.generation_batch_k() < 2 || pipe.graph_refused()))
        {
            return Err(
                "MiniCPM-o live requires matching GPU prefill and decode graphs or CPU execution"
                    .into(),
            );
        }
        pipe.graph_failed.store(false, Ordering::Relaxed);
        pipe.reset_session();
        pipe.graph_logits = None;
        pipe.graph_want_logits = false;
        pipe.prompt_mrope = None;
        pipe.speech_states = Some(vec![]);
        // The slot decision is a two-class softmax, not a sample from
        // the vocabulary. Read two rows once rather than scanning a ~0.5 GB
        // matrix for every second of silence.
        let head = &pipe.weights.lm_head;
        if head.rows() < pipe.vocab_size
            || head.cols() != pipe.hidden_size
            || pipe.head_clusters.is_some()
        {
            return Err("MiniCPM-o live: unsupported slot classifier".into());
        }
        let decision = [ids.listen, ids.speak].map(|id| {
            let mut row = vec![0.; pipe.hidden_size];
            head.row_f32(id as usize, &mut row);
            row
        });
        let mut s = Self {
            pipe,
            model,
            ids,
            mic: AudioStream::default(),
            closing: vec![],
            decision,
            pos: 0,
            canvas: 0,
            speaking: false,
            interrupted_at: None,
            rng: SplitMix64::new(seed),
            recent: vec![],
            sampling,
            scratch: SamplerScratch::default(),
        };
        let mut rows =
            s.text_rows("<|im_start|>system\nStreaming Omni Conversation.\n<|audio_start|>");
        rows.extend(audio::encode(&s.model, &omni::voice(&s.model, "pcm")?)?);
        rows.extend(s.text_rows("<|audio_end|><|im_end|>"));
        s.append(&rows, &[], false)?;
        Ok(s)
    }

    fn text_rows(&self, text: &str) -> Vec<f32> {
        self.pipe
            .tokenizer
            .encode(text)
            .into_iter()
            .flat_map(|id| self.pipe.embed_id(id))
            .collect()
    }

    /// The waveform worker shares the immutable CMF, never the pipeline state.
    pub fn model(&self) -> Arc<CmfModel> {
        Arc::clone(&self.model)
    }

    /// Do not rewind the GDN state or move the canvas under already-rotated K.
    /// Only the response lock and the independent waveform worker are reset.
    pub fn interrupt(&mut self, samples_before_interrupt: usize) {
        self.speaking = false;
        self.interrupted_at = Some(samples_before_interrupt);
    }

    fn append(
        &mut self,
        rows: &[f32],
        images: &[Canvas],
        want_logits: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let width = self.pipe.hidden_size;
        let n = rows.len() / width;
        if n == 0 || rows.len() % width != 0 || rows.iter().any(|v| !v.is_finite()) {
            return Err("MiniCPM-o live: invalid embeddings".into());
        }
        if self.pos + n > self.pipe.kv_cache.max_seq_len {
            return Err("MiniCPM-o live: context is full; start a new session".into());
        }
        if !images.is_empty() || self.pipe.prompt_mrope.is_some() {
            let (coords, next) = omni::append_positions(self.canvas, n, images)?;
            let table = self
                .pipe
                .prompt_mrope
                .get_or_insert_with(|| vec![[0; 3]; self.pos]);
            if table.len() != self.pos {
                return Err("MiniCPM-o live: stale canvas".into());
            }
            table.extend(coords);
            self.canvas = next;
        } else {
            self.canvas += n as i64;
        }
        let pipe = &mut *self.pipe;
        let k = pipe.generation_batch_k();
        let limit = if k > 1 {
            k
        } else {
            pipe.prefill_chunk().max(2)
        };
        let mut at = 0;
        let mut h = Vec::new();
        while at < n {
            if pipe.cancel.load(Ordering::Relaxed) {
                return Err("MiniCPM-o live: cancelled".into());
            }
            let mut end = (at + limit).min(n);
            if limit > 2 && end + 1 == n {
                end -= 1;
            }
            let part = &rows[at * width..end * width];
            pipe.graph_logits = None;
            if end == at + 1 {
                pipe.graph_want_logits = want_logits && (gpu::cuda_active() || gpu::wgpu_active());
                h = pipe.forward_layers(part, self.pos, None);
                pipe.graph_want_logits = false;
                if pipe.graph_failed.swap(false, Ordering::Relaxed)
                    || (gpu::enabled_here() && pipe.graph_refused())
                {
                    return Err("MiniCPM-o live: device step failed".into());
                }
            } else {
                let batch = pipe.prefill_input_rows(PrefillIn::Hidden(part), self.pos, None)?;
                if batch.len() != part.len() {
                    return Err("MiniCPM-o live: short prefill".into());
                }
                h = batch[batch.len() - width..].to_vec();
            }
            self.pos += end - at;
            at = end;
        }
        let hidden =
            inference::rms_norm(&h, &pipe.weights.final_norm, pipe.rms_eps, pipe.norm_style);
        if !want_logits {
            return Ok((vec![], hidden));
        }
        let logits = pipe
            .graph_logits
            .take()
            .unwrap_or_else(|| pipe.lm_head_forward(&hidden));
        if logits.len() != pipe.vocab_size || !hidden.iter().all(|v| v.is_finite()) {
            return Err("MiniCPM-o live: invalid decoder output".into());
        }
        Ok((logits, hidden))
    }

    fn sample_inside(&mut self, mut logits: Vec<f32>) -> Result<u32, String> {
        // The TTS text table ends just before the slot extension. The LLM
        // alone knows these delimiters; only the protocol may inject them.
        logits.truncate(248144);
        for t in [
            self.ids.listen,
            self.ids.speak,
            self.ids.unit,
            self.ids.end,
            self.ids.pad,
        ] {
            logits[t as usize] = f32::NEG_INFINITY;
        }
        // Two draws as in StreamDecoder.decode: the original (untruncated)
        // probability of chunk_eos, then text sampling with chunk_eos masked.
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !top.is_finite() {
            return Err("MiniCPM-o live: no finite logits".into());
        }
        let mass: f32 = logits.iter().map(|&x| (x - top).exp()).sum();
        let eos = &mut logits[self.ids.chunk as usize];
        if self.rng.next_f32() * mass < (*eos - top).exp() {
            return Ok(self.ids.chunk);
        }
        *eos = f32::NEG_INFINITY;
        Ok(sample_with_scratch(
            &logits,
            &self.sampling,
            self.sampling.penalty_past(&self.recent, false),
            &mut self.rng,
            &mut self.scratch,
        ))
    }

    /// Process exactly one second. A camera image, if supplied, precedes
    /// the user's audio. In the slot protocol the *last* decision logits
    /// are those after <ai_spoken_slot>, not after the microphone rows.
    pub fn unit(
        &mut self,
        pcm: &[f32],
        image: Option<vision::EncodedImage>,
        interrupted: impl Fn() -> bool,
    ) -> Result<Option<Unit>, String> {
        // Fuse the previous slot's close into this prefill. Offsets into
        // the MRoPE canvas include those rows, even across an interruption.
        let mut rows = std::mem::take(&mut self.closing);
        rows.extend(self.pipe.embed_id(self.ids.unit));
        let mut images = Vec::new();
        if let Some(view) = image {
            if view.grids.len() != 1
                || view.slice_grid.is_some()
                || view.grids[0]
                    .0
                    .checked_mul(view.grids[0].1)
                    .and_then(|n| n.checked_mul(2048))
                    != Some(view.rows.len())
            {
                return Err("MiniCPM-o live: expected one camera view".into());
            }
            rows.extend(self.pipe.embed_id(self.ids.video[0]));
            images.push(Canvas {
                start: rows.len() / 2048,
                thumb: view.grids[0],
                tiles: None,
            });
            rows.extend(self.pipe.embed_id(self.ids.image[0]));
            rows.extend(view.rows);
            rows.extend(self.pipe.embed_id(self.ids.image[1]));
            rows.extend(self.pipe.embed_id(self.ids.video[1]));
        }
        rows.extend(self.pipe.embed_id(self.ids.audio[0]));
        rows.extend(self.mic.encode_unit(&self.model, pcm)?);
        rows.extend(self.pipe.embed_id(self.ids.audio[1]));
        rows.extend(self.pipe.embed_id(self.ids.spoken[0]));
        let (_, hidden) = self.append(&rows, &images, false)?;
        let mut pair = self
            .decision
            .each_ref()
            .map(|r| crate::attention::dot_f32(&hidden, r));
        self.pipe.finish_head_row(&mut pair);
        let p_speak = speak_probability(pair[0], pair[1])?;
        let hold = self
            .interrupted_at
            .take()
            .is_some_and(|n| yield_floor(pcm, n));
        let continuing = self.speaking;
        let speak = !hold && (continuing || p_speak > 0.30);
        let mut unit = Unit {
            text: String::new(),
            speaking: speak,
            end_of_turn: false,
            p_speak,
            ids: vec![],
            hidden: vec![],
        };
        let mut closing = Vec::new();
        let mut cancelled = interrupted();
        if speak && !cancelled {
            self.speaking = true;
            let (mut logits, _) = self.append(&self.pipe.embed_id(self.ids.speak), &[], true)?;
            for j in 1..20 {
                if interrupted() {
                    cancelled = true;
                    break;
                }
                let id = if j == 19 {
                    self.ids.chunk
                } else {
                    self.sample_inside(logits)?
                };
                if unit.end_of_turn || id == self.ids.chunk || id == self.ids.chunk_tts {
                    // A stray word after turn_eos must not reopen the speech
                    // lock or prevent the causal vocoder from flushing.
                    let close = if id == self.ids.chunk_tts {
                        id
                    } else {
                        self.ids.chunk
                    };
                    closing.extend(self.pipe.embed_id(close));
                    break;
                }
                let (next, row) = self.append(&self.pipe.embed_id(id), &[], true)?;
                logits = next;
                unit.ids.push(id);
                unit.hidden.extend(row);
                unit.end_of_turn = id == self.ids.turn_end;
                self.speaking = !unit.end_of_turn;
                if id < 248000 {
                    self.recent.push(id);
                }
            }
            unit.text = self.pipe.tokenizer.decode(&unit.ids);
            // The first sample after interrupt can be just turn_eos for
            // the cancelled turn. There is no acoustic history left to
            // flush. Sending it to a fresh TTS would invent a vocalization
            // and retrigger barge-in during the user's new question.
            if !continuing && unit.ids == [self.ids.turn_end] {
                unit.speaking = false;
                unit.end_of_turn = false;
                unit.text.clear();
                unit.ids.clear();
                unit.hidden.clear();
            }
        } else if !cancelled {
            closing.extend(self.pipe.embed_id(self.ids.listen));
        }
        closing.extend(self.pipe.embed_id(self.ids.spoken[1]));
        closing.extend(self.pipe.embed_id(self.ids.end));
        self.closing = closing;
        if cancelled || interrupted() {
            self.speaking = false;
            return Ok(None);
        }
        Ok(Some(unit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "needs a full 5.5 CMF with both vocoders"]
    fn minicpmo_voice_stream_demo() {
        let model = Arc::new(
            CmfModel::open(std::path::Path::new(
                &std::env::var("CMF_MINICPMO_MODEL").unwrap(),
            ))
            .unwrap(),
        );
        let t = std::time::Instant::now();
        let mut voice = WaveformStream::new(&model, 55, || false).unwrap();
        let mut tts = crate::minicpmo_tts::DuplexTts::new(&model, 56).unwrap();
        eprintln!("duplex voice startup: {:?}", t.elapsed());
        let mut spoken = 0;
        for (i, ids) in [vec![123, 423, 500], vec![171], vec![248143]]
            .into_iter()
            .enumerate()
        {
            let t = std::time::Instant::now();
            let unit = Unit {
                text: String::new(),
                speaking: true,
                end_of_turn: i == 2,
                p_speak: 1.,
                hidden: vec![0.; ids.len() * 2048],
                ids,
            };
            let codes = tts.push(&unit.ids, &unit.hidden, unit.end_of_turn).unwrap();
            let tt = t.elapsed();
            let pcm = voice.push(&codes, unit.end_of_turn, || false).unwrap();
            eprintln!("duplex stage TTS {tt:?} waveform {:?}", t.elapsed() - tt);
            eprintln!(
                "duplex voice unit {i}: {} samples in {:?}",
                pcm.len(),
                t.elapsed()
            );
            if i == 1 {
                assert!(spoken + pcm.len() > 0, "no audio before end of turn");
            }
            spoken += pcm.len();
            assert!(pcm.iter().all(|x| x.is_finite()));
        }
        assert!(spoken > 0 && !voice.flushed);
        assert_eq!(voice.pending, [SILENCE; 3]);
    }
    #[test]
    fn minicpmo_live_barge_in_respects_short_complete_questions() {
        let mut pcm = vec![0.; 16_000];
        pcm[1500..9800].fill(0.05);
        assert!(!yield_floor(&pcm, 1000));
        assert!(yield_floor(&pcm, 15_500));
        pcm[14_400..].fill(0.04);
        assert!(yield_floor(&pcm, 6400));
    }

    #[test]
    fn minicpmo_live_binary_decision_is_stable() {
        assert_eq!(speak_probability(-1000., 1000.).unwrap(), 1.);
        assert_eq!(speak_probability(42., 42.).unwrap(), 0.5);
        assert!(speak_probability(1., 0.).unwrap() < 0.30);
        assert!(speak_probability(f32::NAN, 2.).is_err());
    }
    #[test]
    fn minicpmo_live_canvas_append_does_not_rebase_history() {
        let im = |start, thumb| Canvas {
            start,
            thumb,
            tiles: None,
        };
        let (mut p, a) = omni::append_positions(0, 12, &[im(2, (2, 3))]).unwrap();
        let prefix = p.clone();
        let (q, b) = omni::append_positions(a, 1, &[]).unwrap();
        p.extend(q);
        let (q, c) = omni::append_positions(b, 14, &[im(1, (3, 3))]).unwrap();
        p.extend(q);
        let (full, end) = omni::append_positions(0, 27, &[im(2, (2, 3)), im(14, (3, 3))]).unwrap();
        assert_eq!(p[..12], prefix);
        assert_eq!(p, full);
        assert_eq!(c, end);
        assert_eq!(p[12], [a; 3]);
        assert!(end < 27);
    }
}

use crate::{
    minicpmo_conformer::ConformerStream, minicpmo_flow::FlowStream, minicpmo_hift::CausalHiFT,
};

const SILENCE: u32 = 4218;
const LOOKAHEAD: usize = 3;
const FRAME: usize = 25;

/// Owns no LLM scratch. The pipeline can continue listening while the
/// previous unit moves through the speech decoder and waveform stages.
pub struct WaveformStream<'m> {
    encoder: ConformerStream,
    flow: FlowStream<'m>,
    vocoder: CausalHiFT,
    pending: Vec<u32>,
    flushed: bool,
}

impl<'m> WaveformStream<'m> {
    pub fn new(
        model: &'m Arc<CmfModel>,
        seed: u64,
        cancelled: impl Fn() -> bool,
    ) -> Result<Self, String> {
        let (encoder, mu, speaker) = ConformerStream::new_interruptible(
            model,
            &omni::reference_codes(model)?,
            &omni::voice(model, "speaker")?,
            &cancelled,
        )?;
        let flow = FlowStream::new_interruptible(
            model,
            &mu,
            &speaker,
            &omni::voice(model, "mel")?,
            seed,
            cancelled,
        )?;
        Ok(Self {
            encoder,
            flow,
            vocoder: CausalHiFT::new(model, seed.wrapping_add(2))?,
            pending: vec![SILENCE; 3],
            flushed: false,
        })
    }
    pub fn interrupt(&mut self) {
        self.encoder.reset();
        self.flow.reset();
        self.vocoder.reset();
        self.pending.clear();
        self.pending.resize(3, SILENCE);
        self.flushed = false;
    }

    /// Fresh acoustic codes from DuplexTts. It is safe to produce the
    /// next unit of codes on another worker while this one is playing.
    pub fn push(
        &mut self,
        codes: &[u32],
        end_of_turn: bool,
        cancelled: impl Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        let result = (|| {
            self.pending.extend(codes);
            let mut pcm = Vec::new();
            // OpenBMB's first-flush policy can emit a partial first window.
            // Three lookahead codes are re-used, never synthesized twice.
            let first = !self.flushed && !end_of_turn;
            while self.pending.len() >= if first { 10 } else { FRAME + LOOKAHEAD } {
                let n = self.pending.len().min(FRAME + LOOKAHEAD);
                let mu = self
                    .encoder
                    .push_interruptible(&self.pending[..n], false, &cancelled)?;
                let mel = self.flow.push_interruptible(&mu, &cancelled)?;
                if cancelled() {
                    return Err("MiniCPM-o live: interrupted".to_owned());
                }
                pcm.extend(self.vocoder.push(&mel, false)?);
                self.pending.drain(..n - LOOKAHEAD);
                self.flushed = true;
            }
            if end_of_turn {
                if !self.flushed && self.pending.len() < 8 {
                    self.pending.resize(8, SILENCE);
                }
                let mel = if self.pending.is_empty() {
                    vec![]
                } else {
                    let mu = self
                        .encoder
                        .push_interruptible(&self.pending, true, &cancelled)?;
                    self.flow.push_interruptible(&mu, &cancelled)?
                };
                if cancelled() {
                    return Err("MiniCPM-o live: interrupted".to_owned());
                }
                pcm.extend(self.vocoder.push(&mel, true)?);
            }
            Ok(pcm)
        })();
        if end_of_turn || result.is_err() {
            self.interrupt();
        }
        result
    }
}
