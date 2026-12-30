//! StepAudio2 CausalConditionalCFM.forward_chunk. Each Euler timestep has a
//! separate history at each DiT block. The *whole new chunk* is visible to
//! each query; this is not a causal mask or offline prefix re-synthesis.

use super::*;
use crate::{attention::softmax_row, host_gemm::sgemm_strided, pool::SendMut};

// flow_matching.py's attention buffer, and token2wav.py's retained tail.
const WINDOW: usize = 1000;
const TAIL: usize = 100;
const PLANES: usize = 2 * 2 * HEADS; // K/V, CFG lane, head
const PER_FRAME: usize = PLANES * HD;
const UNIT: usize = 50; // 25 speech codes at the upsampled rate
const SLACK: usize = 3 * UNIT;

#[derive(Default)]
pub(super) struct AttentionScratch {
    scores: Vec<f32>,
}

// All heads have the same window inside their plane. Only the distance
// between heads changes: each matrix handed to SGEMM is still contiguous.
#[derive(Clone, Copy)]
struct Window<'a> {
    data: &'a [f32],
    start: usize,
    frames: usize,
}

impl Window<'_> {
    fn plane(&self, i: usize) -> &[f32] {
        let offset = i * (self.data.len() / PLANES) + self.start * HD;
        &self.data[offset..offset + self.frames * HD]
    }
}

#[derive(Default)]
pub(super) struct BlockCache {
    // Immutable after warmup. Returning to the reference voice doesn't
    // require replaying the ten-step ODE or copying the prompt K/V.
    prompt_kv: Vec<f32>,
    prompt_cnn: Vec<f32>,
    kv: Vec<f32>,
    start: usize,
    frames: usize,
    phase: usize,
    cnn: Vec<f32>,
}

impl BlockCache {
    fn seal_prompt(&mut self) {
        self.prompt_kv = std::mem::take(&mut self.kv);
        self.prompt_cnn.clone_from(&self.cnn);
    }

    fn reset(&mut self) {
        self.kv.clear();
        self.start = 0;
        self.frames = self.prompt_kv.len() / PER_FRAME;
        self.cnn.clone_from(&self.prompt_cnn);
    }

    fn current(&self) -> Window<'_> {
        Window {
            data: if self.kv.is_empty() {
                &self.prompt_kv
            } else {
                &self.kv
            },
            start: self.start,
            frames: self.frames,
        }
    }

    // decoder_dit.Attention.forward_chunk prepends each fresh block. Leave
    // room at the front so this normally writes just the new frames. Slide
    // back to the right edge only when the preceding gap has been spent.
    fn prepend(&mut self, new: &[f32], n: usize) {
        let total = self.frames + n;
        assert!(n > 0 && total <= WINDOW && new.len() == n * PER_FRAME);
        let pitch = self.kv.len() / PER_FRAME;
        if pitch < total {
            // First unit of a turn, or an unusually large custom chunk.
            // Reserve once, without zero-filling a second copy of the prompt.
            let prompt = self.prompt_kv.len() / PER_FRAME;
            let pitch = (prompt + TAIL + SLACK.min(prompt.max(n))).clamp(total, WINDOW);
            let start = (pitch - total).saturating_sub(self.phase);
            let mut next = if self.kv.is_empty() {
                std::mem::take(&mut self.kv)
            } else {
                Vec::new()
            };
            next.reserve_exact(pitch * PER_FRAME);
            let old = self.current();
            for (i, part) in new.chunks_exact(n * HD).enumerate() {
                next.resize((i * pitch + start) * HD, 0.);
                next.extend_from_slice(part);
                next.extend_from_slice(old.plane(i));
            }
            next.resize(pitch * PER_FRAME, 0.);
            self.kv = next;
            self.start = start;
        } else {
            let start = self.start.checked_sub(n).unwrap_or(pitch - total);
            for (plane, part) in self
                .kv
                .chunks_exact_mut(pitch * HD)
                .zip(new.chunks_exact(n * HD))
            {
                if self.start < n {
                    plane.copy_within(
                        self.start * HD..(self.start + self.frames) * HD,
                        (start + n) * HD,
                    );
                }
                plane[start * HD..(start + n) * HD].copy_from_slice(part);
            }
            self.start = start;
        }
        self.frames = total;
    }

    // Keep [first prompt_len, last 100] of the *prepended* window. This
    // deliberately is not a FIFO. The large prefix doesn't move at trim.
    fn trim(&mut self) {
        let prompt = self.prompt_kv.len() / PER_FRAME;
        if self.frames <= prompt + TAIL {
            return;
        }
        let end = self.start + self.frames;
        let stride = self.kv.len() / PLANES;
        for plane in self.kv.chunks_exact_mut(stride) {
            plane.copy_within((end - TAIL) * HD..end * HD, (self.start + prompt) * HD);
        }
        self.frames = prompt + TAIL;
    }

    pub(super) fn convolutions(&mut self) -> (&mut [f32], &mut [f32]) {
        // [conv1/conv2, lane, two previous frames, D].
        self.cnn.resize(8 * D, 0.);
        self.cnn.split_at_mut(4 * D)
    }

    pub(super) fn attend(
        &mut self,
        qkv: &[f32],
        out: &mut [f32],
        n: usize,
        pool: Option<&Pool>,
        work: &mut AttentionScratch,
    ) {
        let (q, new) = qkv.split_at(out.len());
        if self.frames == 0 {
            // setup_cache: full bidirectional attention inside the prompt.
            attention(qkv, out, n, pool);
            self.kv.extend_from_slice(new);
            self.frames = n;
            return;
        }
        self.prepend(new, n);
        // Evicted rows still contribute to this call's softmax.
        attend_chunk(q, self.current(), out, n, pool, &mut work.scores);
        self.trim();
    }
}

// Rectangular SDPA: scores [new, new + old]. One worker owns each head
// plane. The strided result writes [lane, frame, head, HD] directly.
fn attend_chunk(
    q: &[f32],
    kv: Window<'_>,
    out: &mut [f32],
    n: usize,
    pool: Option<&Pool>,
    scores: &mut Vec<f32>,
) {
    let total = kv.frames;
    assert!(0 < n && n <= total && total <= WINDOW);
    assert_eq!(q.len(), 2 * D * n);
    assert_eq!(out.len(), q.len());
    assert!(kv.data.len() % PER_FRAME == 0 && kv.start + total <= kv.data.len() / PER_FRAME);
    let dst = SendMut::new(out.as_mut_ptr());
    let scale = (HD as f32).sqrt().recip();
    scores.resize(2 * HEADS * n * total, 0.);
    par_rows(pool, scores, n * total, &|head, s| {
        let queries = &q[head * n * HD..(head + 1) * n * HD];
        let keys = kv.plane(head);
        let values = kv.plane(head + 2 * HEADS);
        // SAFETY: [n,HD] times [HD,total] reads this head's two planes
        // and writes exactly this worker's exclusive [n,total] scores.
        unsafe {
            sgemm_strided(
                n,
                HD,
                total,
                scale,
                queries.as_ptr(),
                HD as isize,
                1,
                keys.as_ptr(),
                1,
                HD as isize,
                s.as_mut_ptr(),
                total as isize,
                1,
            );
        }
        for row in s.chunks_exact_mut(total) {
            softmax_row(row);
        }
        let offset = (head / HEADS) * n * D + (head % HEADS) * HD;
        // SAFETY: output rows are D apart. Within a lane each head owns
        // its disjoint HD columns, and the lanes are n*D apart. par_rows
        // joins all writers before the output is read by the projection.
        unsafe {
            sgemm_strided(
                n,
                total,
                HD,
                1.,
                s.as_ptr(),
                total as isize,
                1,
                values.as_ptr(),
                HD as isize,
                1,
                dst.at(offset),
                D as isize,
                1,
            );
        }
    });
}

/// Incremental flow-matching decoder for a single reference voice.
/// Accepts the Conformer stream's already projected, frame-major mu and
/// speaker embedding. No S3 lookahead is added or removed at this stage.
pub struct FlowStream<'a> {
    solver: Solver<'a>,
    speaker: Vec<f32>,
    noise: Vec<f32>,
    cache: Vec<BlockCache>,
}

impl<'a> FlowStream<'a> {
    pub fn new(
        model: &'a CmfModel,
        prompt_mu: &[f32],
        speaker: &[f32],
        prompt_mels: &[f32],
        seed: u64,
    ) -> Result<Self, String> {
        Self::new_interruptible(model, prompt_mu, speaker, prompt_mels, seed, || false)
    }

    /// Prime all attention and convolution caches using the reference mel as
    /// the conditional lane's full context, discarding the synthesized mel.
    pub fn new_interruptible(
        model: &'a CmfModel,
        prompt_mu: &[f32],
        speaker: &[f32],
        prompt_mels: &[f32],
        seed: u64,
        cancelled: impl Fn() -> bool,
    ) -> Result<Self, String> {
        check_interrupt(&cancelled)?;
        Self::with_noise(
            model,
            prompt_mu,
            speaker,
            prompt_mels,
            gaussian(seed, WINDOW * MEL),
            &cancelled,
        )
    }

    // Supplying x0 directly also permits reproducible PyTorch comparisons.
    fn with_noise(
        model: &'a CmfModel,
        prompt_mu: &[f32],
        speaker: &[f32],
        prompt_mels: &[f32],
        noise: Vec<f32>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Self, String> {
        if noise.len() != WINDOW * MEL || !noise.iter().all(|x| x.is_finite()) {
            return Err("MiniCPM-o flow: invalid stream noise".into());
        }
        validate(prompt_mu, speaker, &[])?;
        if prompt_mu.len() != prompt_mels.len()
            || prompt_mu.len() >= WINDOW * MEL
            || !prompt_mels.iter().all(|x| x.is_finite())
        {
            return Err("MiniCPM-o flow: expected matching finite stream prompt mu/mel [p,80], 0 < p < 1000".into());
        }
        let solver = Solver::load(model, cancelled, Pool::for_duplex())?;
        let mut cache: Vec<_> = (0..STEPS * BLOCKS).map(|_| BlockCache::default()).collect();
        solver.run(
            prompt_mu,
            speaker,
            prompt_mels,
            noise[..prompt_mu.len()].to_vec(),
            Some(&mut cache),
            cancelled,
        )?;
        for (i, entry) in cache.iter_mut().enumerate() {
            // Stagger compactions over three units rather than moving
            // all 160 histories in the same audio callback.
            entry.phase = (i % 3) * UNIT;
            entry.seal_prompt();
        }
        check_interrupt(cancelled)?;
        Ok(Self {
            solver,
            speaker: speaker.to_vec(),
            noise,
            cache,
        })
    }

    /// Current attention length (including voice prompt, after trimming).
    pub fn cached_frames(&self) -> usize {
        self.cache[0].frames
    }

    /// Return to the warm reference state on turn completion or barge-in.
    pub fn reset(&mut self) {
        for entry in &mut self.cache {
            entry.reset();
        }
    }

    pub fn push(&mut self, mu: &[f32]) -> Result<Vec<f32>, String> {
        self.push_interruptible(mu, || false)
    }

    /// Return exactly one mel frame per new mu frame, no prefix. On error
    /// no partial caches survive: the next call starts at the prompt.
    pub fn push_interruptible(
        &mut self,
        mu: &[f32],
        cancelled: impl Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        let result = (|| {
            check_interrupt(&cancelled)?;
            // An empty final call simply drains the downstream vocoder.
            if mu.is_empty() {
                return Ok(Vec::new());
            }
            validate(mu, &self.speaker, &[])?;
            // CausalConditionalCFM.forward_chunk slices rand_noise using
            // the *trimmed attention length*, not cumulative audio time.
            let start = self.cached_frames() * MEL;
            let x = self
                .noise
                .get(start..start + mu.len())
                .ok_or("MiniCPM-o flow: chunk plus history exceeds 1000 mel frames")?;
            self.solver.run(
                mu,
                &self.speaker,
                &[],
                x.to_vec(),
                Some(&mut self.cache),
                &cancelled,
            )
        })();
        if result.is_err() {
            self.reset();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_crosses_unit_boundaries_but_not_guidance_lanes() {
        let x = (0..2 * 7 * D).map(|i| i as f32).collect::<Vec<_>>();
        let mut expected = vec![0.; 3 * x.len()];
        causal_windows(&x, &mut expected, 7, None, None);
        let mut cache = BlockCache::default();
        for (start, n) in [(0, 2), (2, 1), (3, 4)] {
            let part = x
                .chunks_exact(7 * D)
                .flat_map(|lane| lane[start * D..(start + n) * D].iter().copied())
                .collect::<Vec<_>>();
            let mut y = vec![0.; 3 * part.len()];
            let (first, second) = cache.convolutions();
            assert!(second.iter().all(|&x| x == 0.));
            causal_windows(&part, &mut y, n, None, Some(first));
            for (lane, actual) in y.chunks_exact(3 * n * D).enumerate() {
                let p = (lane * 7 + start) * 3 * D;
                assert_eq!(actual, &expected[p..p + actual.len()]);
            }
            if start == 0 {
                cache.seal_prompt();
            }
        }
        assert_ne!(cache.cnn, cache.prompt_cnn);
        cache.reset();
        assert_eq!(cache.cnn, cache.prompt_cnn);
    }

    #[test]
    fn rectangular_attention_matches_independent_weighted_sum() {
        let (n, total) = (3, 8);
        let q = (0..2 * n * D)
            .map(|i| (i % 17) as f32 / 17.)
            .collect::<Vec<_>>();
        let kv = (0..PER_FRAME * total)
            .map(|i| (i % 37) as f32 / 19. - 1.)
            .collect::<Vec<_>>();
        let (k, v) = kv.split_at(kv.len() / 2);
        let mut out = vec![f32::NAN; q.len()];
        let window = Window {
            data: &kv,
            start: 0,
            frames: total,
        };
        attend_chunk(&q, window, &mut out, n, None, &mut Vec::new());
        for head in 0..2 * HEADS {
            for t in 0..n {
                let qi = (head * n + t) * HD;
                let mut expected = [0.; HD];
                let mut mass = 0.;
                for j in 0..total {
                    let p = (head * total + j) * HD;
                    let dot: f32 = (0..HD).map(|c| q[qi + c] * k[p + c]).sum();
                    let w = (dot / (HD as f32).sqrt()).exp();
                    mass += w;
                    for c in 0..HD {
                        expected[c] += w * v[p + c];
                    }
                }
                let base = ((head / HEADS) * n + t) * D + (head % HEADS) * HD;
                for c in 0..HD {
                    assert!((expected[c] / mass - out[base + c]).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn attend_before_trim_and_retain_newest_prefix_plus_oldest_tail() {
        let mut cache = BlockCache::default();
        let mut work = AttentionScratch::default();
        let mut history = Vec::new();
        let pool = Pool::new(2);
        let mut offset = 0;
        for n in [4, 49, 50, 6, 11] {
            // Zero queries give an exact average over new AND old frames.
            // Make every V plane and time distinguishable.
            let len = 2 * n * D;
            let mut qkv = vec![0.; 3 * len];
            let mut y = vec![0.; len];
            let fresh = (offset..offset + n).map(|f| f as f32).collect::<Vec<_>>();
            for (h, plane) in qkv[2 * len..].chunks_exact_mut(n * HD).enumerate() {
                for (row, &value) in plane.chunks_exact_mut(HD).zip(&fresh) {
                    row.fill(value + h as f32);
                }
            }
            history.splice(..0, fresh);
            cache.attend(&qkv, &mut y, n, Some(&pool), &mut work);
            if offset == 0 {
                cache.seal_prompt();
            }
            let mean = history.iter().sum::<f32>() / history.len() as f32;
            for (i, row) in y.chunks_exact(HD).enumerate() {
                let h = (i / (n * HEADS)) * HEADS + i % HEADS;
                assert!(row.iter().all(|&x| (x - mean - h as f32).abs() < 2e-4));
            }
            if history.len() > 4 + TAIL {
                history.drain(4..history.len() - TAIL);
            }
            let window = cache.current();
            assert_eq!(window.frames, history.len());
            for h in 0..2 * HEADS {
                let plane = window.plane(h + 2 * HEADS);
                for (row, &tag) in plane.chunks_exact(HD).zip(&history) {
                    assert!(row.iter().all(|&x| x == tag + h as f32));
                }
            }
            offset += n;
        }
        cache.reset();
        assert_eq!(cache.frames, 4);
        assert_eq!(cache.current().data, cache.prompt_kv);
    }

    #[test]
    fn sliding_planes_match_explicit_prepend_attention_then_trim() {
        // Nonzero Q, K and V distinguish a reversed or misplaced key from
        // a mere V permutation. A short prompt exercises slab growth too.
        let tensor = |len: usize, tag: usize| {
            (0..len)
                .map(|i| ((i * 13 + tag * 17) % 997) as f32 / 512. - 1.)
                .collect::<Vec<_>>()
        };
        let p = 11;
        let mut cache = BlockCache {
            prompt_kv: tensor(p * PER_FRAME, 0),
            frames: p,
            ..Default::default()
        };
        let mut work = AttentionScratch::default();
        let mut scores = Vec::new();
        for turn in 0..2 {
            let mut reference = cache.prompt_kv.clone();
            for (i, n) in [14, 50, 38, 8, 5, 21, 6].into_iter().enumerate() {
                let qkv = tensor(6 * n * D, turn * 10 + i + 1);
                let (q, fresh) = qkv.split_at(2 * n * D);
                let old = reference.len() / PER_FRAME;
                let total = n + old;
                let mut joined = Vec::with_capacity(total * PER_FRAME);
                for (a, b) in fresh
                    .chunks_exact(n * HD)
                    .zip(reference.chunks_exact(old * HD))
                {
                    joined.extend_from_slice(a);
                    joined.extend_from_slice(b);
                }
                let all = Window {
                    data: &joined,
                    start: 0,
                    frames: total,
                };
                let mut expected = vec![0.; q.len()];
                let mut actual = vec![0.; q.len()];
                attend_chunk(q, all, &mut expected, n, None, &mut scores);
                cache.attend(&qkv, &mut actual, n, None, &mut work);
                assert_eq!(actual, expected, "turn {turn} unit {i}");
                reference.clear();
                for (h, plane) in joined.chunks_exact(total * HD).enumerate() {
                    let base = reference.len();
                    if total <= p + TAIL {
                        reference.extend_from_slice(plane);
                    } else {
                        reference.extend_from_slice(&plane[..p * HD]);
                        reference.extend_from_slice(&plane[(total - TAIL) * HD..]);
                    }
                    assert_eq!(cache.current().plane(h), &reference[base..]);
                }
            }
            cache.reset();
        }
    }

    #[test]
    fn full_voice_history_compacts_only_every_third_regular_unit() {
        const PROMPT: usize = 728;
        let mut shifts = [0; 3];
        for (phase, shifts) in shifts.iter_mut().enumerate() {
            let mut cache = BlockCache {
                prompt_kv: vec![0.; PROMPT * PER_FRAME],
                frames: PROMPT,
                phase: phase * UNIT,
                ..Default::default()
            };
            let mut reference = vec![0.; PROMPT];
            let mut fresh = vec![0.; UNIT * PER_FRAME];
            for tick in 1..=12 {
                fresh.fill(tick as f32);
                let moving = !cache.kv.is_empty() && cache.start < UNIT;
                cache.prepend(&fresh, UNIT);
                if tick > 3 && moving {
                    *shifts += 1;
                }
                reference.splice(..0, std::iter::repeat_n(tick as f32, UNIT));
                cache.trim();
                if reference.len() > PROMPT + TAIL {
                    reference.drain(PROMPT..reference.len() - TAIL);
                }
                let window = cache.current();
                assert_eq!(window.frames, reference.len());
                for h in [0, PLANES / 2, PLANES - 1] {
                    let rows = window.plane(h).chunks_exact(HD);
                    assert!(
                        rows.zip(&reference)
                            .all(|(row, &tag)| row[0] == tag && row[HD - 1] == tag)
                    );
                }
            }
        }
        assert_eq!(shifts, [3; 3]);
    }

    #[test]
    #[ignore = "needs a full MiniCPM-o CMF and scripts/minicpmo/stream_flow_reference.py fixtures"]
    fn reference() {
        let root = std::path::PathBuf::from(
            std::env::var_os("CMF_MINICPMO_STREAM_FLOW_REF").expect("CMF_MINICPMO_STREAM_FLOW_REF"),
        );
        let read = |name: &str| {
            let data = std::fs::read(root.join(format!("{name}.f32"))).unwrap();
            assert_eq!(data.len() % 4, 0);
            data.chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let path = std::env::var_os("CMF_MINICPMO_MODEL").expect("CMF_MINICPMO_MODEL");
        let model = CmfModel::open(path).unwrap();
        let prompt = read("prompt");
        let p = prompt.len() / MEL;
        let mut stream = FlowStream::with_noise(
            &model,
            &read("prompt_mu"),
            &read("speaker"),
            &prompt,
            read("noise"),
            &|| false,
        )
        .unwrap();
        assert_eq!(stream.cached_frames(), p);
        let mut frames = p;
        for i in 0..4 {
            let mu = read(&format!("mu{i}"));
            let expected = read(&format!("mel{i}"));
            let t = std::time::Instant::now();
            let y = stream.push(&mu).unwrap();
            frames = (frames + mu.len() / MEL).min(p + TAIL);
            assert_eq!(stream.cached_frames(), frames);
            assert_eq!(y.len(), expected.len());
            let diff = y
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .collect::<Vec<_>>();
            let mae = diff.iter().sum::<f32>() / diff.len() as f32;
            let peak = diff.into_iter().fold(0., f32::max);
            eprintln!(
                "DiT unit {i}: {:?}, cache={frames}, MAE={mae:.6}, peak={peak:.6}",
                t.elapsed()
            );
            assert!(mae < 0.001 && peak < 0.01);
        }

        // Abort halfway through a later stage of the ODE: all 160 entries
        // must return to the immutable prompt, even those already updated.
        let polls = std::cell::Cell::new(0);
        let failed = stream.push_interruptible(&read("mu3"), || {
            polls.set(polls.get() + 1);
            polls.get() == BLOCKS + 5
        });
        assert_eq!(failed.unwrap_err(), "MiniCPM-o flow: interrupted");
        assert_eq!(stream.cached_frames(), p);
        assert!(
            stream
                .cache
                .iter()
                .all(|b| b.kv.is_empty() && b.cnn == b.prompt_cnn)
        );
        let y = stream.push(&read("mu0")).unwrap();
        assert!(
            y.iter()
                .zip(read("mel0"))
                .all(|(a, b)| (a - b).abs() < 0.01)
        );
        stream.reset();
        assert!(stream.push(&[]).unwrap().is_empty());
        assert_eq!(stream.cached_frames(), p);
    }
}
