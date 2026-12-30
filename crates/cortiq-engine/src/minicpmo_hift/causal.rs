//! Streaming CV3 vocoder for the MiniCPM-o 5.5 duplex turn.
//!
//! OpenBMB minicpmo-utils 2.0.7: stepaudio2/causal_vocoder/{generator,
//! bounded_vocoder}.py and token2wav.py. Instead of rerunning the decoder
//! over its receptive field on every call, keep each convolution's actual
//! left activations. Three future mel frames feed F0, four more feed
//! conv_pre, and one frame covers overlap at the inverse STFT.

use super::*;

const PREFIX: &str = "token2wav.hift_causal";
const PITCH_RIGHT: usize = 3;
const PRE_RIGHT: usize = 4;
const DELAY: usize = (PITCH_RIGHT + PRE_RIGHT + 1) * HOP;
const BLOCK: usize = 50; // 25 speech tokens; larger calls are tiled internally.
const RATE: usize = 24_000;

/// Clone snapshots share the immutable, normalized weights, not the caches.
#[derive(Clone)]
pub struct CausalHiFT {
    weights: Arc<Weights>,
    state: State,
    seed: u64,
}

impl CausalHiFT {
    /// Use the default duplex turn policy. The upstream flow receives three
    /// silence tokens before speech; don't insert those tokens a second time.
    pub fn new(model: &Arc<CmfModel>, seed: u64) -> Result<Self, String> {
        let d = Decoder {
            model,
            prefix: PREFIX,
            pool: None,
        };
        Ok(Self {
            weights: Arc::new(Weights::load(&d)?),
            state: State::new(seed),
            seed,
        })
    }

    /// Discard unplayed audio on interruption, retaining the loaded model.
    pub fn reset(&mut self) {
        self.state = State::new(self.seed);
    }

    /// Fresh [time, 80] mel only. An empty final call drains all pending
    /// samples. Like Token2wav._stream_vocode, prepend eight frames of silence
    /// to the first non-final packet that actually contains audio.
    pub fn push(&mut self, mel: &[f32], finalize: bool) -> Result<Vec<f32>, String> {
        if self.state.finalized {
            return if finalize && mel.is_empty() {
                Ok(Vec::new())
            } else {
                Err("causal HiFT: reset before starting another utterance".into())
            };
        }
        if mel.len() % MEL != 0 || mel.len() / MEL > 6000 || !mel.iter().all(|v| v.is_finite()) {
            return Err("causal HiFT: expected at most 6000 fresh finite 80-bin mel frames".into());
        }
        let mut out = Vec::new();
        let state = &mut self.state;
        let floor = state.turn.floor(mel);
        for (i, part) in mel.chunks(BLOCK * MEL).enumerate() {
            if i == 0 && !floor.is_empty() {
                state.mel.extend_from_slice(&floor);
                state.mel.extend_from_slice(&part[floor.len()..]);
            } else {
                state.mel.extend_from_slice(part);
            }
            state.advance(&self.weights, false, &mut out)?;
        }
        if finalize {
            state.advance(&self.weights, true, &mut out)?;
            state.finalized = true;
        }
        if !out.iter().all(|v| v.is_finite()) {
            return Err("causal HiFT: non-finite audio".into());
        }
        Ok(state.turn.gate(out, finalize))
    }
}

// cap_duplex defaults: flatten the first two frames to per-bin minima;
// suppress the transient 3 * 40 ms into the turn with a ±30 ms cosine dip.
#[derive(Clone, Default)]
struct Turn {
    flattened: usize,
    played: usize,
}

impl Turn {
    fn floor(&mut self, mel: &[f32]) -> Vec<f32> {
        let n = (2 - self.flattened).min(mel.len() / MEL);
        if n == 0 {
            return Vec::new();
        }
        self.flattened += n;
        let mut low = [f32::INFINITY; MEL];
        for row in mel.chunks_exact(MEL) {
            for (v, &x) in low.iter_mut().zip(row) {
                *v = v.min(x);
            }
        }
        low.repeat(n)
    }

    fn gate(&mut self, mut samples: Vec<f32>, finalize: bool) -> Vec<f32> {
        if samples.is_empty() {
            return samples;
        }
        let first = self.played == 0;
        let centre = 6 * HOP;
        let radius = RATE * 30 / 1000;
        let start = (centre - radius)
            .saturating_sub(self.played)
            .min(samples.len());
        let end = (centre + radius)
            .saturating_sub(self.played)
            .min(samples.len());
        for (i, v) in samples[start..end].iter_mut().enumerate() {
            let t = (self.played + start + i).abs_diff(centre) as f64 / radius as f64;
            *v *= (0.5 - 0.5 * (std::f64::consts::PI * t).cos()) as f32;
        }
        self.played = self.played.saturating_add(samples.len());
        if first && !finalize {
            let mut packet = vec![0.; DELAY];
            packet.extend(samples);
            packet
        } else {
            samples
        }
    }
}

struct Weights {
    pitch: Pitch,
    harmonics: Vec<f32>,
    bias: f32,
    pre: Conv,
    stages: Vec<Stage>,
    post: Conv,
    pool: Option<Arc<Pool>>,
}

impl Weights {
    fn load(d: &Decoder<'_>) -> Result<Self, String> {
        let mut stages = Vec::new();
        for (i, (c, up, k, down, sk)) in
            [(256, 8, 16, 15, 7), (128, 5, 11, 3, 7), (64, 3, 7, 1, 11)]
                .into_iter()
                .enumerate()
        {
            let mut branches = Vec::new();
            for (j, kernel) in [3, 7, 11].into_iter().enumerate() {
                branches.push(ResBlock::load(
                    d,
                    &format!("resblocks.{}", 3 * i + j),
                    c,
                    kernel,
                )?);
            }
            stages.push(Stage {
                up,
                down,
                expand: d.conv(&format!("ups.{i}"), 2 * c, c, k)?,
                project: d.conv(
                    &format!("source_downs.{i}"),
                    SPEC,
                    c,
                    if down == 1 { 1 } else { 2 * down },
                )?,
                source: ResBlock::load(d, &format!("source_resblocks.{i}"), c, sk)?,
                branches,
            });
        }
        Ok(Self {
            pitch: Pitch::load(d)?,
            harmonics: d.tensor(&format!("{PREFIX}.m_source.l_linear.weight"), &[1, BINS])?,
            bias: d.tensor(&format!("{PREFIX}.m_source.l_linear.bias"), &[1])?[0],
            pre: d.conv("conv_pre", MEL, 512, PRE_RIGHT + 1)?,
            stages,
            post: d.conv("conv_post", 64, SPEC, 7)?,
            pool: Pool::for_duplex(),
        })
    }
}

// F0 errors accumulate as oscillator phase drift, so normalize and evaluate
// all five convolutions in f64, as in BoundedVocoder. Pack the kernels as
// [out, tap, in]: a temporal window is a contiguous row of frame-major input.
struct PitchConv {
    ic: usize,
    k: usize,
    w: Vec<f64>,
    b: Vec<f32>,
}

impl PitchConv {
    fn load(d: &Decoder<'_>, layer: usize) -> Result<Self, String> {
        let (ic, k) = if layer == 0 { (MEL, 4) } else { (512, 3) };
        let name = format!("{PREFIX}.f0_predictor.condnet.{}", layer * 2);
        let (v, gain) = d.kernel_parts(&name, [512, ic, k])?;
        let mut w = vec![0.; v.len()];
        for (o, row) in v.chunks_exact(ic * k).enumerate() {
            let scale = if let Some(g) = &gain {
                let norm = row
                    .iter()
                    .map(|&x| f64::from(x).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if norm == 0. || !norm.is_finite() || !g[o].is_finite() {
                    return Err(format!("causal HiFT: invalid pitch weights at {name}"));
                }
                f64::from(g[o]) / norm
            } else {
                1.
            };
            for c in 0..ic {
                for j in 0..k {
                    w[(o * k + j) * ic + c] = f64::from(row[c * k + j]) * scale;
                }
            }
        }
        Ok(Self {
            ic,
            k,
            w,
            b: d.tensor(&format!("{name}.bias"), &[512])?,
        })
    }

    fn run(&self, x: &[f64], frames: usize) -> Vec<f64> {
        let width = self.ic * self.k;
        let oc = self.b.len();
        assert_eq!(x.len(), (frames + self.k - 1) * self.ic);
        assert_eq!(self.w.len(), width * oc);
        let mut out = vec![0.; frames * oc];
        // SAFETY: the final input row starts at (frames-1)*ic and reads
        // k*ic values. A/B overlap only their own read-only windows. Output
        // has frames*oc distinct elements and aliases neither input.
        unsafe {
            matrixmultiply::dgemm(
                frames,
                width,
                oc,
                1.,
                x.as_ptr(),
                self.ic as isize,
                1,
                self.w.as_ptr(),
                1,
                width as isize,
                0.,
                out.as_mut_ptr(),
                oc as isize,
                1,
            );
        }
        for row in out.chunks_exact_mut(oc) {
            for (v, &b) in row.iter_mut().zip(&self.b) {
                *v += f64::from(b);
                if *v < 0. {
                    *v = v.exp_m1();
                }
            }
        }
        out
    }
}

struct Pitch {
    layers: Vec<PitchConv>,
    classifier: Vec<f32>,
    bias: f32,
}

impl Pitch {
    fn load(d: &Decoder<'_>) -> Result<Self, String> {
        Ok(Self {
            layers: (0..5)
                .map(|i| PitchConv::load(d, i))
                .collect::<Result<_, _>>()?,
            classifier: d.tensor(
                &format!("{PREFIX}.f0_predictor.classifier.weight"),
                &[1, 512],
            )?,
            bias: d.tensor(&format!("{PREFIX}.f0_predictor.classifier.bias"), &[1])?[0],
        })
    }

    fn predict(&self, mel: &[f32], frames: usize, history: &mut [Vec<f64>; 4]) -> Vec<f32> {
        let mut x: Vec<f64> = mel.iter().map(|&v| f64::from(v)).collect();
        // Right padding occurs only on flush. Otherwise these are the next
        // three real frames and are retained in the mel queue.
        x.resize((frames + PITCH_RIGHT) * MEL, 0.);
        x = self.layers[0].run(&x, frames);
        for (layer, cache) in self.layers[1..].iter().zip(history) {
            cache.resize(2 * 512, 0.);
            cache.extend_from_slice(&x);
            x = layer.run(cache, frames);
            cache.drain(..frames * 512);
        }
        x.chunks_exact(512)
            .map(|row| {
                let dot: f64 = row
                    .iter()
                    .zip(&self.classifier)
                    .map(|(a, &b)| a * f64::from(b))
                    .sum();
                (dot + f64::from(self.bias)).abs() as f32
            })
            .collect()
    }
}

// SineGen2 constructs rand_ini and a five-minute torch.rand noise table
// on CPU. They are not in the state dict. Replay the float32 MT stream
// lazily (24 low bits per draw), instead of allocating 247 MiB per turn.
#[derive(Clone)]
struct Noise {
    mt: [u32; 624],
    index: usize,
    left: usize,
    seed: u32,
}

impl Noise {
    fn new(seed: u64) -> Self {
        let mut noise = Self {
            mt: [0; 624],
            index: 624,
            left: 0,
            seed: seed as u32,
        };
        noise.rewind();
        noise
    }

    fn rewind(&mut self) {
        self.mt[0] = self.seed;
        for i in 1..624 {
            let x = self.mt[i - 1];
            self.mt[i] = (x ^ (x >> 30))
                .wrapping_mul(1812433253)
                .wrapping_add(i as u32);
        }
        self.index = 624;
        self.left = (300 * RATE + 1) * BINS;
        // rand_ini is sampled but its contribution disappears when taking
        // the midpoint of the first repeated F0 frame.
        for _ in 0..BINS {
            self.next();
        }
    }

    fn next(&mut self) -> f32 {
        if self.left == 0 {
            self.rewind();
        }
        if self.index == 624 {
            for i in 0..624 {
                let x = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
                self.mt[i] = self.mt[(i + 397) % 624] ^ (x >> 1) ^ ((x & 1) * 0x9908_b0df);
            }
            self.index = 0;
        }
        let mut x = self.mt[self.index];
        self.index += 1;
        self.left -= 1;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c_5680;
        x ^= (x << 15) & 0xefc6_0000;
        x ^= x >> 18;
        (x & 0xff_ffff) as f32 / 16_777_216.
    }
}

#[derive(Clone)]
struct Oscillator {
    phase: [f64; BINS],
    noise: Noise,
}

impl Oscillator {
    fn new(seed: u64) -> Self {
        Self {
            phase: [0.; BINS],
            noise: Noise::new(seed),
        }
    }

    fn extend(&mut self, source: &mut Vec<f32>, f0: &[f32], w: &[f32], bias: f32) {
        source.reserve(f0.len() * HOP);
        for &hz in f0 {
            let voiced = hz > 10.;
            let amplitude = if voiced { 0.003 } else { 0.1 / 3. };
            let mut sine = [0.; BINS];
            for (h, phase) in self.phase.iter_mut().enumerate() {
                let step = (hz * (h + 1) as f32 / RATE as f32) % 1.;
                *phase = (*phase + f64::from(step) * HOP as f64).fract();
                if voiced {
                    sine[h] = (*phase * std::f64::consts::TAU).sin() as f32 * 0.1;
                }
            }
            for _ in 0..HOP {
                let mut x = bias;
                for h in 0..BINS {
                    x += w[h] * (sine[h] + amplitude * self.noise.next());
                }
                source.push(x.tanh());
            }
        }
    }
}

// Concatenate two channel-major [channels, time] signals. Histories can
// be longer than the fresh input (notably 50 taps in a dilated block).
fn prepend(past: &[f32], current: &[f32], channels: usize) -> Vec<f32> {
    let (a, b) = (past.len() / channels, current.len() / channels);
    let mut out = Vec::with_capacity(past.len() + current.len());
    for c in 0..channels {
        out.extend_from_slice(&past[c * a..(c + 1) * a]);
        out.extend_from_slice(&current[c * b..(c + 1) * b]);
    }
    out
}

fn tail(x: &[f32], channels: usize, n: usize, dst: &mut Vec<f32>) {
    dst.clear();
    for row in x.chunks_exact(x.len() / channels) {
        dst.extend_from_slice(&row[row.len() - n..]);
    }
}

impl Conv {
    fn causal(
        &self,
        x: &[f32],
        cache: &mut Vec<f32>,
        stride: usize,
        dilation: usize,
        pool: Option<&Pool>,
    ) -> Vec<f32> {
        if self.k == 1 {
            return self.run_padded(x, stride, dilation, 0, pool);
        }
        let history = dilation * (self.k - 1) + 1 - stride;
        if cache.is_empty() {
            // CausalConv1dDownSample pads stride-1 on the very first
            // block: the centre-aligned STFT has one extra column there.
            let initial = if stride > 1 { stride - 1 } else { history };
            cache.resize(self.ic * initial, 0.);
        }
        let padded = prepend(cache, x, self.ic);
        tail(&padded, self.ic, history, cache);
        self.run_padded(&padded, stride, dilation, 0, pool)
    }
}

struct ResBlock {
    layers: Vec<(Snake, Conv, usize)>,
}

type BlockCache = [Vec<f32>; 6];

impl ResBlock {
    fn load(d: &Decoder<'_>, name: &str, channels: usize, k: usize) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(6);
        for (j, dilation) in [1, 3, 5].into_iter().enumerate() {
            for (branch, dil) in [(1, dilation), (2, 1)] {
                let key = format!("{PREFIX}.{name}.activations{branch}.{j}");
                d.check(&format!("{key}.alpha"), &[channels])?;
                let snake = Snake::load(d.model, &key)?;
                let conv = d.conv(&format!("{name}.convs{branch}.{j}"), channels, channels, k)?;
                layers.push((snake, conv, dil));
            }
        }
        Ok(Self { layers })
    }

    fn apply(&self, x: &mut [f32], cache: &mut BlockCache, pool: Option<&Pool>) {
        let n = x.len() / self.layers[0].1.ic;
        for (pair, tails) in self.layers.chunks_exact(2).zip(cache.chunks_exact_mut(2)) {
            let mut y = x.to_vec();
            for ((snake, conv, dil), saved) in pair.iter().zip(tails) {
                snake.apply_pool(&mut y, n, pool);
                y = conv.causal(&y, saved, 1, *dil, pool);
            }
            for (v, z) in x.iter_mut().zip(y) {
                *v += z;
            }
        }
    }
}

struct Stage {
    up: usize,
    down: usize,
    expand: Conv,
    project: Conv,
    source: ResBlock,
    branches: Vec<ResBlock>,
}

#[derive(Clone, Default)]
struct StageCache {
    up: Vec<f32>,
    down: Vec<f32>,
    source: BlockCache,
    branches: [BlockCache; 3],
}

impl Stage {
    fn apply(
        &self,
        mut x: Vec<f32>,
        spec: &[f32],
        first: bool,
        cache: &mut StageCache,
        pool: Option<&Pool>,
    ) -> Result<Vec<f32>, String> {
        leaky(&mut x, 0.1);
        // CV3 uses nearest-neighbour interpolation and a causal Conv1d,
        // not the original generator's transposed convolution.
        let mut repeated = vec![0.; x.len() * self.up];
        for (row, value) in repeated.chunks_exact_mut(self.up).zip(x) {
            row.fill(value);
        }
        let mut x = self.expand.causal(&repeated, &mut cache.up, 1, 1, pool);
        drop(repeated);
        if self.down == 1 && first {
            x = reflect_left(&x, self.expand.oc);
        }
        let mut source = self
            .project
            .causal(spec, &mut cache.down, self.down, 1, pool);
        if source.len() != x.len() {
            return Err("causal HiFT: source and decoder are out of sync".into());
        }
        self.source.apply(&mut source, &mut cache.source, pool);
        for (v, z) in x.iter_mut().zip(source) {
            *v += z;
        }
        let mut sum = vec![0.; x.len()];
        for (block, saved) in self.branches.iter().zip(&mut cache.branches) {
            let mut y = x.clone();
            block.apply(&mut y, saved, pool);
            for (v, z) in sum.iter_mut().zip(y) {
                *v += z;
            }
        }
        for v in &mut sum {
            *v /= 3.;
        }
        Ok(sum)
    }
}

// The centred source transform shares one column between adjacent chunks.
// Only the first chunk gets that column (and reflection on its left edge).
fn source_stft(source: &mut Vec<f32>, frames: usize, first: bool, finalize: bool) -> Vec<f32> {
    let past = if first { 0 } else { N / 2 };
    let end = past + frames * HOP;
    let stop = end + if finalize { 0 } else { N / 2 };
    let spectrum = stft(&source[..stop]);
    let skip = if first { 0 } else { N / 2 / STEP + 1 };
    let count = frames * HOP / STEP + usize::from(first);
    let mut out = Vec::with_capacity(count * SPEC);
    for row in spectrum.chunks_exact(spectrum.len() / SPEC) {
        out.extend_from_slice(&row[skip..skip + count]);
    }
    source.drain(..end - N / 2);
    out
}

#[derive(Clone, Default)]
struct Synthesis {
    spectrum: Vec<f32>,
    waiting: Vec<f32>,
}

impl Synthesis {
    // Three columns overlap the next 16-point inverse transform. All but
    // the last four PCM samples are stable. Keep those columns, not a
    // previously decoded waveform requiring crossfades at chunk boundaries.
    fn append(&mut self, spectrum: Vec<f32>, finalize: bool, out: &mut Vec<f32>) {
        let first = self.spectrum.is_empty();
        let joined = if first {
            spectrum
        } else {
            prepend(&self.spectrum, &spectrum, SPEC)
        };
        let pcm = istft(&joined);
        let lo = if first { 0 } else { STEP };
        let hi = pcm.len() - if finalize { 0 } else { STEP };
        out.append(&mut self.waiting);
        out.extend_from_slice(&pcm[lo..hi]);
        if !finalize {
            tail(&joined, SPEC, 3, &mut self.spectrum);
            // Token2wav delays a whole mel frame, not only the four
            // samples that need the next transform.
            self.waiting.extend(out.drain(out.len() - (HOP - STEP)..));
        } else {
            self.spectrum.clear();
        }
    }
}

#[derive(Clone)]
struct State {
    turn: Turn,
    mel: Vec<f32>,
    pitch: [Vec<f64>; 4],
    oscillator: Oscillator,
    source: Vec<f32>,
    stages: [StageCache; 3],
    post: Vec<f32>,
    synth: Synthesis,
    finalized: bool,
}

impl State {
    fn new(seed: u64) -> Self {
        Self {
            turn: Turn::default(),
            mel: Vec::new(),
            pitch: Default::default(),
            oscillator: Oscillator::new(seed),
            source: Vec::new(),
            stages: Default::default(),
            post: Vec::new(),
            synth: Synthesis::default(),
            finalized: false,
        }
    }

    fn advance(&mut self, w: &Weights, finalize: bool, out: &mut Vec<f32>) -> Result<(), String> {
        let received = self.mel.len() / MEL;
        let voiced = if finalize {
            received
        } else {
            received.saturating_sub(PITCH_RIGHT)
        };
        // The N/2 samples of STFT history don't make a complete frame.
        let predicted = self.source.len() / HOP;
        if voiced > predicted {
            let f0 = w.pitch.predict(
                &self.mel[predicted * MEL..],
                voiced - predicted,
                &mut self.pitch,
            );
            if !f0.iter().all(|v| v.is_finite()) {
                return Err("causal HiFT: invalid F0".into());
            }
            self.oscillator
                .extend(&mut self.source, &f0, &w.harmonics, w.bias);
        }
        let frames = if finalize {
            voiced
        } else {
            voiced.saturating_sub(PRE_RIGHT)
        };
        if frames == 0 {
            return Ok(());
        }
        let first = self.synth.spectrum.is_empty();
        let spec = source_stft(&mut self.source, frames, first, finalize);
        let width = frames + PRE_RIGHT;
        let mut features = vec![0.; MEL * width];
        for (i, row) in self.mel[..voiced * MEL].chunks_exact(MEL).enumerate() {
            for (c, &v) in row.iter().enumerate() {
                features[c * width + i] = v;
            }
        }
        self.mel.drain(..frames * MEL);
        let pool = w.pool.as_deref();
        let mut x = w.pre.run_padded(&features, 1, 1, 0, pool);
        for (stage, cache) in w.stages.iter().zip(&mut self.stages) {
            x = stage.apply(x, &spec, first, cache, pool)?;
        }
        leaky(&mut x, 0.01);
        let y = w.post.causal(&x, &mut self.post, 1, 1, pool);
        if y.len() != spec.len() || !y.iter().all(|v| v.is_finite()) {
            return Err("causal HiFT: invalid spectrum".into());
        }
        self.synth.append(y, finalize, out);
        debug_assert!(self.mel.len() <= (PITCH_RIGHT + PRE_RIGHT) * MEL);
        debug_assert!(self.source.len() <= N / 2 + PRE_RIGHT * HOP);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice(x: &[f32], channels: usize, start: usize, count: usize) -> Vec<f32> {
        x.chunks_exact(x.len() / channels)
            .flat_map(|row| &row[start..start + count])
            .copied()
            .collect()
    }

    #[test]
    fn torch_noise_continues_across_chunks_and_wraps_at_table_end() {
        // CPU torch.rand(700, generator=torch.Generator().manual_seed(55))
        // at indices 9 and 624, i.e. skipping rand_ini, then the next twist.
        let mut noise = Noise::new(55);
        assert_eq!(noise.next(), 0.18738014);
        for _ in 10..624 {
            noise.next();
        }
        assert_eq!(noise.next(), 0.63668185);
        noise.left = 0;
        assert_eq!(noise.next(), 0.18738014);
        let mut osc = Oscillator::new(55);
        let mut first = Vec::new();
        let w = [0.25; BINS];
        osc.extend(&mut first, &[77., 0.], &w, 0.);
        let mut snapshot = osc.clone();
        osc.extend(&mut first, &[150., 33.], &w, 0.);
        let mut replay = Vec::new();
        snapshot.extend(&mut replay, &[150., 33.], &w, 0.);
        assert_eq!(&first[2 * HOP..], replay);
        let mut all = Vec::new();
        Oscillator::new(55).extend(&mut all, &[77., 0., 150., 33.], &w, 0.);
        assert_eq!(first, all);
    }

    #[test]
    fn pitch_windows_advance_one_frame_not_one_kernel() {
        let conv = PitchConv {
            ic: 2,
            k: 2,
            w: vec![1., 0., 0., 2., 0., 1., 1., 0.],
            b: vec![2., 1.],
        };
        let y = conv.run(&[1., 2., 3., 4., 5., 6.], 2);
        assert_eq!(y, [11., 6., 17., 10.]);
    }

    #[test]
    fn cached_dilations_and_strides_match_direct_left_convolution() {
        for (k, stride, dilation, first, next) in
            [(11, 1, 5, 2, 65), (30, 15, 1, 16, 60), (6, 3, 1, 7, 15)]
        {
            let conv = Conv {
                ic: 2,
                oc: 1,
                k,
                w: (0..2 * k).map(|i| (i % 7) as f32).collect(),
                b: vec![2.],
            };
            let n = first + next;
            let x: Vec<_> = (0..n * 2).map(|i| (i % 13) as f32).collect();
            let mut cache = Vec::new();
            let mut y = conv.causal(&slice(&x, 2, 0, first), &mut cache, stride, dilation, None);
            y.extend(conv.causal(
                &slice(&x, 2, first, next),
                &mut cache,
                stride,
                dilation,
                None,
            ));
            let left = if stride == 1 {
                (k - 1) * dilation
            } else {
                stride - 1
            };
            assert_eq!(y.len(), n / stride);
            for (t, value) in y.into_iter().enumerate() {
                let mut expected = 2.;
                for c in 0..2 {
                    for j in 0..k {
                        let p = t * stride + j * dilation;
                        if p >= left {
                            expected += x[c * n + p - left] * conv.w[c * k + j];
                        }
                    }
                }
                assert_eq!(value, expected);
            }
        }
    }

    #[test]
    fn transform_boundaries_keep_overlap_and_final_four_samples() {
        let signal: Vec<_> = (0..6 * HOP).map(|i| (i as f32 * 0.012).cos()).collect();
        let mut source = signal.clone();
        let reference = stft(&signal);
        let spectrum: Vec<_> = (0..reference.len())
            .map(|i| ((i % 19) as f32 - 9.) * 0.045)
            .collect();
        let mut synthesis = Synthesis::default();
        let mut pcm = Vec::new();
        let mut column = 0;
        for (n, first, last) in [(1, true, false), (3, false, false), (2, false, true)] {
            let block = source_stft(&mut source, n, first, last);
            let width = n * HOP / STEP + usize::from(first);
            assert_eq!(block, slice(&reference, SPEC, column, width));
            synthesis.append(slice(&spectrum, SPEC, column, width), last, &mut pcm);
            column += width;
            assert_eq!(pcm.len(), (column - 1) * STEP - if last { 0 } else { HOP });
        }
        assert_eq!(pcm, istft(&spectrum));
        assert!(synthesis.waiting.is_empty());
    }

    #[test]
    fn duplex_gate_excludes_delay_from_notch_clock() {
        let mut turn = Turn::default();
        let mel = [vec![5.; MEL], vec![-1.; MEL], vec![2.; MEL]].concat();
        assert_eq!(turn.floor(&mel), vec![-1.; 2 * MEL]);
        assert!(turn.floor(&mel).is_empty());
        assert!(turn.gate(Vec::new(), false).is_empty());
        let first = turn.gate(vec![1.; 6 * HOP], false);
        assert_eq!(&first[..DELAY], vec![0.; DELAY]);
        let second = turn.gate(vec![1.; 2 * HOP], true);
        assert_eq!(second[0], 0.);
        assert_eq!(second[720], 1.);
        assert_eq!(first[first.len() - 1], second[1]);
        assert_eq!(Turn::default().gate(vec![1.; 8], true), vec![1.; 8]);
    }

    /// Fixture generated by scripts/minicpmo/causal_hift_reference.py.
    #[test]
    #[ignore = "requires duplex CMF and the pinned CPU HiFT fixture"]
    fn causal_hift_reference() {
        let dir = std::path::PathBuf::from(
            std::env::var_os("CMF_MINICPMO_HIFT_REF").expect("CMF_MINICPMO_HIFT_REF"),
        );
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("meta.json")).unwrap()).unwrap();
        let read = |name: &str| -> Vec<f32> {
            let bytes = std::fs::read(dir.join(name)).unwrap();
            assert_eq!(bytes.len() % 4, 0);
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        let compare = |name: &str, y: &[f32], limit: f64| {
            let target = read(name);
            assert_eq!(target.len(), y.len());
            let (mut error, mut energy, mut max) = (0., 0., 0f64);
            for (&v, &r) in y.iter().zip(&target) {
                assert!(v.is_finite() && r.is_finite());
                let diff = f64::from(v) - f64::from(r);
                error += diff * diff;
                energy += f64::from(r).powi(2);
                max = max.max(diff.abs());
            }
            let rel = (error / energy).sqrt();
            eprintln!("{name}: n={} rel_l2={rel:.6e} max_abs={max:.6e}", y.len());
            assert!(rel < limit, "{name}: causal reference mismatch");
        };
        let model = Arc::new(
            CmfModel::open_sharded(
                std::env::var_os("CMF_MINICPMO_MODEL").expect("CMF_MINICPMO_MODEL"),
            )
            .unwrap(),
        );
        let mut decoder = CausalHiFT::new(&model, meta["seed"].as_u64().unwrap()).unwrap();
        let mel = read("mel.f32");
        let mut pcm = Vec::new();
        let mut pitch = Vec::new();
        let mut pitch_mel = Vec::new();
        let mut history = Default::default();
        let mut turn = Turn::default();
        let sizes = meta["sizes"].as_array().unwrap();
        let mut start = 0;
        for i in 0..=sizes.len() {
            let last = i == sizes.len();
            let size = if last {
                0
            } else {
                sizes[i].as_u64().unwrap() as usize
            };
            let fresh = &mel[start * MEL..(start + size) * MEL];
            let flat = turn.floor(fresh);
            pitch_mel.extend_from_slice(&flat);
            pitch_mel.extend_from_slice(&fresh[flat.len()..]);
            let available = if last {
                pitch_mel.len() / MEL
            } else {
                (pitch_mel.len() / MEL).saturating_sub(PITCH_RIGHT)
            };
            if available > 0 {
                pitch.extend(
                    decoder
                        .weights
                        .pitch
                        .predict(&pitch_mel, available, &mut history),
                );
                pitch_mel.drain(..available * MEL);
            }
            let packet = decoder.push(fresh, last).unwrap();
            assert_eq!(packet.len(), meta["packets"][i].as_u64().unwrap() as usize);
            assert!(decoder.state.mel.len() <= 7 * MEL);
            assert!(decoder.state.source.len() <= N / 2 + PRE_RIGHT * HOP);
            pcm.extend(packet);
            start += size;
        }
        assert_eq!(start * MEL, mel.len());
        assert!(decoder.push(&[], true).unwrap().is_empty());
        assert!(decoder.push(&mel[..MEL], false).is_err());
        decoder.reset();
        assert!(decoder.push(&[f32::NAN; MEL], false).is_err());
        assert!(decoder.push(&mel[..MEL], false).unwrap().is_empty());
        assert_eq!(decoder.push(&[], true).unwrap().len(), HOP);
        compare("f0.f32", &pitch, 1e-5);
        compare(
            "pcm.f32",
            &pcm,
            if crate::gpu::enabled_here() {
                0.05
            } else {
                0.01
            },
        );
    }
}
