//! Fish Audio Drama 3: text → speech frames.
//!
//! A frame is 10 codes, ~46 ms of audio (`fish_dac`). The trunk, a
//! Qwen3.5-MoE stack, reads one row a frame: the token of the frame's
//! semantic code and the embedding of its second code, over √2. Its
//! final-normed state gives the next semantic code (or the end of speech)
//! and enters the codebook tower: 4 shared layers that read that code, then
//! 9 residual ones, each reading the code before it and giving the next.
//! Every tower layer attends over time, on a cache of its own: a one-layer
//! Qwen3.5 stack here, a `Pipeline` over a view of the file, so it runs
//! wherever the trunk does (the converter lays the weights out, `drama3pack`).
//!
//! The prompt, the text chunks with the first and the latest one read back
//! as history, and the repetition-aware sampling follow fishaudio/fish-speech
//! (`fish_omni`).

use crate::fish_dac::CODEBOOKS;
use crate::pipeline::Pipeline;
use crate::pool::Pool;
use crate::qwen3_tts::vec_n;
use crate::sampler::SplitMix64;
use cortiq_core::CmfModel;
#[cfg(any(feature = "cuda", feature = "gpu"))]
use cortiq_core::TensorDtype;
use cortiq_core::types::LayerType;
use serde_json::Value;
use std::sync::Arc;

/// The codes of a frame: the semantic one, then 9 residual.
pub type Frame = [u32; CODEBOOKS];

/// Main tokens a repeated draw is looked up in, and the redraw's sampling.
const REPEAT_WINDOW: usize = 16;
const REDRAW: (f32, usize, f32) = (1.0, 30, 0.95);
/// Candidates of a residual code at most (more cost likeness to the voice).
const BOOK_TOP_K: usize = 30;
/// Prompt rows a request may have.
const MAX_PROMPT_ROWS: usize = 8192;
/// Frames of one text chunk, ~27.9 s.
pub const CHUNK_FRAMES: usize = 600;
/// UTF-8 bytes of a text chunk, and the speakers in it.
const CHUNK_BYTES: usize = 300;
const CHUNK_SPEAKERS: usize = 3;
const MAX_SPEAKER: u32 = 15;

/// Whether the file is a Drama 3 conversion.
pub fn is_drama3(model: &CmfModel) -> bool {
    model.header.provenance.as_ref().is_some_and(|p| p.get("drama3").is_some())
}

#[derive(Clone, Debug)]
struct Config {
    hidden: usize,
    semantic: u32,
    codes: usize,
    eos: u32,
    shared: usize,
    residual_codes: usize,
}

impl Config {
    fn from_model(model: &CmfModel) -> Result<Self, String> {
        let c = model.header.provenance.as_ref().and_then(|p| p.pointer("/drama3/config")).ok_or("drama3: the file has no provenance.drama3.config")?;
        let get = |p: &str| c.pointer(p).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| format!("drama3: config lacks {p}"));
        let books = get("/audio_decoder_config/num_codebooks")?;
        if books != CODEBOOKS {
            return Err(format!("drama3: {books} codebooks a frame, the codec has {CODEBOOKS}"));
        }
        let rows = model.tensor("d3.codebook_embeddings.weight").ok_or("drama3: no d3.codebook_embeddings.weight")?.shape[0];
        Ok(Self {
            hidden: get("/audio_decoder_config/dim")?,
            semantic: get("/semantic_start_token_id")? as u32,
            codes: get("/audio_decoder_config/vocab_size")?,
            eos: get("/eos_token_id")? as u32,
            shared: get("/audio_decoder_config/shared_enrichment_layers")?,
            residual_codes: rows / (books - 1),
        })
    }
}

/// How frames are drawn: the authors' server settings (SGLang-Omni). The main
/// token has no `top_k` of its own: with a cap of 30 one line in four fell
/// silent after its first phrase and ran on to the limit.
#[derive(Clone, Debug)]
pub struct Options {
    pub temperature: f32,
    pub top_p: f32,
    /// Candidates of the main token, 0: all; the other codes take 30 of them
    /// at most.
    pub top_k: usize,
    pub seed: u64,
    /// Frames of one text chunk at most.
    pub max_frames: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { temperature: 1.0, top_p: 0.9, top_k: 0, seed: 0, max_frames: CHUNK_FRAMES }
    }
}

impl Options {
    fn book_top_k(&self) -> usize {
        if self.top_k == 0 { BOOK_TOP_K } else { self.top_k.min(BOOK_TOP_K) }
    }
}

/// A recorded voice: its transcript and codes.
#[derive(Clone, Debug)]
pub struct Voice {
    pub text: String,
    pub frames: Vec<Frame>,
}

/// What was said.
#[derive(Clone, Debug, Default)]
pub struct Speech {
    pub frames: Vec<Frame>,
    /// Each text chunk and its number of frames.
    pub chunks: Vec<(String, usize)>,
    /// A chunk ran into `max_frames` before the end of speech.
    pub cut: bool,
    pub prompt_rows: usize,
    pub prefill_s: f64,
    /// Seconds in the trunk and in the tower, over every frame.
    pub trunk_s: f64,
    pub tower_s: f64,
}

/// A prompt row: a text token, or a frame of speech.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    Text(u32),
    Speech(Frame),
}

/// The tower on a card, a frame at once: what its backends share.
#[cfg(any(feature = "cuda", feature = "gpu"))]
pub mod card {
    use cortiq_core::CmfModel;
    use std::sync::Arc;

    /// Words of the call's numbers: 16 recent tokens, the settings of a
    /// residual draw and of the main token's redraw, 11 uniform numbers, the
    /// main token's top_k (0: none).
    pub const PARAMS: usize = 16 + 3 + 3 + 11 + 1;
    /// The candidates a draw with a top_k may keep at most.
    pub const TOP_K: usize = 64;

    /// What a tower layer has besides its block, f16 rows as in the file; a
    /// norm holds `w` of a scale `1 + w`.
    pub struct LayerIn {
        pub hnorm: Vec<f32>,
        pub final_norm: Vec<f32>,
        pub hidden_proj: Vec<u16>,
        pub table: Vec<u16>,
        pub head: Option<Vec<u16>>,
    }

    pub struct TowerIn {
        pub hidden: usize,
        pub layers: Vec<LayerIn>,
        pub enorm: Vec<f32>,
        pub embed_proj: Vec<u16>,
        pub main_head: Vec<u16>,
    }

    /// One tower layer's block for a call: its file, sequence and description.
    pub struct Block<'a> {
        pub model: Arc<CmfModel>,
        pub kv_id: u64,
        pub layer: crate::gpu::GraphLayer<'a>,
    }

    /// The geometry the blocks share.
    pub struct Geometry<'a> {
        pub invf: &'a [f32],
        pub nh: usize,
        pub nkv: usize,
        pub hd: usize,
        pub rd: usize,
        pub scale: f32,
        pub eps: f32,
        pub cap: usize,
    }

    pub enum Tower {
        #[cfg(feature = "cuda")]
        Cuda(crate::gpu_cuda::drama3::Tower),
        #[cfg(feature = "gpu")]
        Wgpu(crate::gpu_wgpu::drama3::Tower),
    }

    impl Tower {
        /// Whether this thread's backend has the tower.
        pub fn here() -> bool {
            #[cfg(feature = "cuda")]
            if crate::gpu::cuda_active() {
                return true;
            }
            #[cfg(feature = "gpu")]
            if crate::gpu::wgpu_active() {
                return true;
            }
            false
        }

        pub fn new(w: &TowerIn) -> Result<Self, String> {
            #[cfg(feature = "cuda")]
            if crate::gpu::cuda_active() {
                return crate::gpu_cuda::drama3::Tower::new(w).map(Self::Cuda);
            }
            #[cfg(feature = "gpu")]
            if crate::gpu::wgpu_active() {
                return crate::gpu_wgpu::drama3::Tower::new(w).map(Self::Wgpu);
            }
            Err("no card".into())
        }

        /// The next frame follows another prompt.
        pub fn restart(&mut self) {
            #[cfg(feature = "gpu")]
            #[allow(irrefutable_let_patterns)]
            if let Self::Wgpu(t) = self {
                t.restart();
            }
        }

        /// The frame behind the row at `position`: `h0` is the trunk's state
        /// of it, `own` the sum of its other codes' embeddings, `params` the
        /// call's numbers, `hint` the rows to make room for. The main token's
        /// code is -1 at the end of speech. Err(false): declined before any
        /// cache moved.
        #[allow(clippy::too_many_arguments)]
        pub fn frame(&mut self, blocks: &[Block], g: &Geometry, h0: &[f32], own: &[f32], params: &[f32; PARAMS], position: usize, hint: usize) -> Result<Vec<i32>, bool> {
            match self {
                #[cfg(feature = "cuda")]
                Self::Cuda(t) => t.frame(blocks, g, h0, own, params, position, hint),
                #[cfg(feature = "gpu")]
                Self::Wgpu(t) => t.frame(blocks, g, h0, own, params, position, hint),
            }
        }
    }
}

/// Teacher-forced log-probabilities, for checks against the reference.
pub struct Score {
    /// The trunk's final-normed state of every row.
    pub hidden: Vec<f32>,
    /// Per row but the last: the next row's main token among the end of
    /// speech and the semantic codes, `[4097]`.
    pub main: Vec<f32>,
    /// Per row but the last: ln p of the next row's 9 residual codes.
    pub books: Vec<[f32; CODEBOOKS - 1]>,
}

struct TowerLayer {
    pipe: Pipeline,
    hnorm: Vec<f32>,
    /// `[d][d]`: the hidden state's half of `eh_proj`.
    hidden_proj: Vec<f32>,
    /// `[residual codes][d]`; the shared layers have none.
    head: Option<Vec<f32>>,
}

const NO_VOCAB: &[u8] = br#"{"model":{"type":"BPE","vocab":{},"merges":[]}}"#;

impl TowerLayer {
    fn load(model: &Arc<CmfModel>, n: usize, d: usize, codes: usize, head: Option<usize>, pool: &Option<Arc<Pool>>) -> Result<Self, String> {
        let p = format!("d3.tower.{n}.");
        let mut arch = model.header.arch.clone();
        arch.num_layers = 1;
        arch.layer_types = vec![LayerType::FullAttention];
        arch.moe = None;
        arch.mtp = None;
        arch.intermediate_size = model.tensor(&format!("{p}layers.0.mlp.gate_proj.weight")).ok_or_else(|| format!("drama3: no {p}layers.0.mlp.gate_proj.weight"))?.shape[0];
        arch.vocab_size = codes;
        arch.tie_word_embeddings = true;
        (arch.linear_conv_kernel_dim, arch.linear_num_key_heads, arch.linear_num_value_heads) = (None, None, None);
        (arch.linear_key_head_dim, arch.linear_value_head_dim) = (None, None);
        let rename = |name: &str| -> Option<String> {
            let r = name.strip_prefix(&p)?;
            if r.starts_with("layers.") || r == "norm.weight" {
                return Some(format!("model.{r}"));
            }
            (r == "embed.weight").then(|| "model.embed_tokens.weight".into())
        };
        let mut view = CmfModel::open_view(&model.path, &rename, arch).map_err(|e| format!("drama3: tower layer {n}: {e}"))?;
        // a layer reads no text, and the trunk's vocabulary takes half a second
        view.vocab = Some(NO_VOCAB.to_vec());
        let mut pipe = Pipeline::from_model(&Arc::new(view), crate::SamplerConfig::default()).map_err(|e| format!("drama3: tower layer {n}: {e}"))?;
        pipe.speech_share_pool(pool.clone());
        Ok(Self {
            pipe,
            hnorm: zero_centered(vec_n(model, &format!("{p}hnorm.weight"), d)?),
            hidden_proj: vec_n(model, &format!("{p}hidden_proj.weight"), d * d)?,
            head: head.map(|rows| vec_n(model, &format!("{p}head.weight"), rows * d)).transpose()?,
        })
    }
}

/// The released norms hold `w` of a scale `1 + w`.
fn zero_centered(mut w: Vec<f32>) -> Vec<f32> {
    w.iter_mut().for_each(|v| *v += 1.0);
    w
}

/// The uniform numbers of a frame: the main token's draw, its redraw's, the
/// nine codes'. A frame takes all of them, so a seed means the same frames on
/// the host and in the card's graph.
const DRAWS: usize = CODEBOOKS + 1;

/// Everything besides the trunk.
pub struct Drama3 {
    cfg: Config,
    layers: Vec<TowerLayer>,
    /// The first layer's embedding half of the mix: its norm and projection.
    enorm: Vec<f32>,
    embed_proj: Vec<f32>,
    /// `[9 · 1024][d]`: a row for each residual code.
    sums: crate::qtensor::QTensor,
    /// `[1 + 4096][d]`: the end of speech, then the semantic codes.
    main_head: Vec<f32>,
    eps: f32,
    pool: Option<Arc<Pool>>,
    #[cfg(any(feature = "cuda", feature = "gpu"))]
    model: Arc<CmfModel>,
    /// The tower on the card, a frame at once; `None` once it was refused.
    #[cfg(any(feature = "cuda", feature = "gpu"))]
    card: Option<Option<card::Tower>>,
}

fn matmul(x: &[f32], w: &[f32], n: usize, d: usize, pool: Option<&Pool>) -> Vec<f32> {
    let m = w.len() / d;
    let mut y = vec![0f32; n * m];
    crate::host_gemm::gemm_nt_auto(x, w, &mut y, n, d, m, pool);
    y
}

impl Drama3 {
    pub fn from_model(model: &Arc<CmfModel>, pool: Option<Arc<Pool>>) -> Result<Self, String> {
        let cfg = Config::from_model(model)?;
        let d = cfg.hidden;
        let layers = (0..cfg.shared + CODEBOOKS - 1)
            .map(|n| {
                let codes = if n <= cfg.shared { cfg.codes } else { cfg.residual_codes };
                TowerLayer::load(model, n, d, codes, (n >= cfg.shared).then_some(cfg.residual_codes), &pool)
            })
            .collect::<Result<_, _>>()?;
        let mut main_head = vec_n(model, "d3.eos_head.weight", d)?;
        main_head.extend(vec_n(model, "d3.semantic_head.weight", cfg.codes * d)?);
        Ok(Self {
            layers,
            enorm: zero_centered(vec_n(model, "d3.tower.0.enorm.weight", d)?),
            embed_proj: vec_n(model, "d3.tower.0.embed_proj.weight", d * d)?,
            sums: crate::qtensor::QTensor::from_model_f16_mapped(model, "d3.codebook_embeddings.weight")?,
            main_head,
            eps: model.header.arch.rms_norm_eps as f32,
            cfg,
            pool,
            #[cfg(any(feature = "cuda", feature = "gpu"))]
            model: model.clone(),
            #[cfg(any(feature = "cuda", feature = "gpu"))]
            card: None,
        })
    }

    fn semantic(&self, token: u32) -> bool {
        (self.cfg.semantic..self.cfg.semantic + self.cfg.codes as u32).contains(&token)
    }

    /// The sum of a frame's embeddings of codebooks `books`.
    fn code_sum(&self, f: &Frame, books: std::ops::Range<usize>) -> Vec<f32> {
        let n = self.cfg.residual_codes;
        let (mut sum, mut row) = (vec![0f32; self.cfg.hidden], vec![0f32; self.cfg.hidden]);
        for b in books {
            self.sums.row_f32((b - 1) * n + (f[b] as usize).min(n - 1), &mut row);
            sum.iter_mut().zip(&row).for_each(|(a, v)| *a += v);
        }
        sum
    }

    /// The trunk's input row.
    fn trunk_row(&self, trunk: &Pipeline, row: &Row) -> Vec<f32> {
        match row {
            Row::Text(id) => trunk.embed_id(*id),
            Row::Speech(f) => {
                let mut x = trunk.embed_id(self.cfg.semantic + f[0]);
                let k = std::f32::consts::FRAC_1_SQRT_2;
                x.iter_mut().zip(self.code_sum(f, 1..2)).for_each(|(a, b)| *a = (*a + b) * k);
                x
            }
        }
    }

    /// The input of tower layer `l` for `n` rows: `hidden` `[n][d]`, the code
    /// each row reads (`None`: the row's label is text) and, for the first
    /// layer, the frame of the row itself, whose other codes it adds.
    fn mix(&self, l: usize, hidden: &[f32], codes: &[Option<u32>], own: &[Row]) -> Vec<f32> {
        let (d, n, pool) = (self.cfg.hidden, codes.len(), self.pool.as_deref());
        let layer = &self.layers[l];
        let normed = |x: &[f32], w: &[f32]| -> Vec<f32> { x.chunks_exact(d).flat_map(|r| crate::qwen3_tts::rms(r, w, self.eps)).collect() };
        let mut x = matmul(&normed(hidden, &layer.hnorm), &layer.hidden_proj, n, d, pool);
        if l == 0 {
            let mut e = vec![0f32; n * d];
            for ((e, c), own) in e.chunks_exact_mut(d).zip(codes).zip(own) {
                if let Some(c) = c {
                    e.copy_from_slice(&layer.pipe.embed_id(*c));
                }
                if let Row::Speech(f) = own {
                    e.iter_mut().zip(self.code_sum(f, 2..CODEBOOKS)).for_each(|(a, b)| *a += b);
                }
            }
            let y = matmul(&normed(&e, &self.enorm), &self.embed_proj, n, d, pool);
            x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
        } else {
            for (x, c) in x.chunks_exact_mut(d).zip(codes) {
                if let Some(c) = c {
                    x.iter_mut().zip(layer.pipe.embed_id(*c)).for_each(|(a, b)| *a += b);
                }
            }
        }
        x
    }

    /// The code tower layer `l` reads of a frame.
    fn read_code(&self, l: usize, f: &Frame) -> u32 {
        f[l.saturating_sub(self.cfg.shared)]
    }

    /// Fill the tower's caches: row `p` is labelled with row `p + 1`. With
    /// `keep`, each residual layer's rows are handed over (layer, rows).
    fn tower_prefill(&mut self, hidden: &[f32], rows: &[Row], keep: &mut dyn FnMut(usize, &TowerLayer, &[f32])) -> Result<(), String> {
        let n = rows.len() - 1;
        #[cfg(any(feature = "cuda", feature = "gpu"))]
        if let Some(Some(t)) = &mut self.card {
            t.restart();
        }
        if n == 0 {
            self.layers.iter_mut().for_each(|l| l.pipe.reset_session());
            return Ok(());
        }
        let mut h = hidden[..n * self.cfg.hidden].to_vec();
        for l in 0..self.layers.len() {
            let codes: Vec<Option<u32>> = rows[1..]
                .iter()
                .map(|r| match r {
                    Row::Speech(f) => Some(self.read_code(l, f)),
                    Row::Text(_) => None,
                })
                .collect();
            let x = self.mix(l, &h, &codes, &rows[..n]);
            h = self.layers[l].pipe.speech_prefill_rows(&x)?;
            if l >= self.cfg.shared {
                keep(l - self.cfg.shared, &self.layers[l], &h);
            }
        }
        Ok(())
    }

    /// The end of speech's logit, then the semantic codes'.
    fn main_logits(&self, hidden: &[f32]) -> Vec<f32> {
        let d = self.cfg.hidden;
        matmul(hidden, &self.main_head, hidden.len() / d, d, self.pool.as_deref())
    }

    /// The tower and the main token on the card, a graph a frame. `None`: the
    /// host walks the layers.
    #[cfg(any(feature = "cuda", feature = "gpu"))]
    fn card_frame(&mut self, hidden: &[f32], own: &Row, position: usize, recent: &[u32], o: &Options, u: &[f32; DRAWS]) -> Option<Result<Option<Frame>, String>> {
        use card::{LayerIn, PARAMS, TOP_K, Tower, TowerIn};
        if o.top_k > TOP_K || !Tower::here() || std::env::var("CMF_D3_GRAPH").as_deref() == Ok("0") {
            return None;
        }
        let d = self.cfg.hidden;
        if self.card.is_none() {
            // f16 in the file, and on the card
            let f16 = |name: &str| -> Option<Vec<u16>> {
                let t = self.model.tensor(name).filter(|t| t.dtype == TensorDtype::F16)?;
                Some(self.model.entry_bytes(t).chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
            };
            let less_one = |w: &[f32]| -> Vec<f32> { w.iter().map(|v| v - 1.0).collect() };
            let tables = || -> Option<TowerIn> {
                let layer = |(l, t): (usize, &TowerLayer)| {
                    let name = |x: &str| format!("d3.tower.{l}.{x}.weight");
                    Some(LayerIn {
                        hnorm: less_one(&t.hnorm),
                        final_norm: t.pipe.speech_final_norm().to_vec(),
                        hidden_proj: f16(&name("hidden_proj"))?,
                        table: f16(&name("embed"))?,
                        head: if t.head.is_some() { Some(f16(&name("head"))?) } else { None },
                    })
                };
                let mut main_head = f16("d3.eos_head.weight")?;
                main_head.extend(f16("d3.semantic_head.weight")?);
                Some(TowerIn {
                    hidden: d,
                    layers: self.layers.iter().enumerate().map(layer).collect::<Option<_>>()?,
                    enorm: less_one(&self.enorm),
                    embed_proj: f16("d3.tower.0.embed_proj.weight")?,
                    main_head,
                })
            };
            let made = tables().ok_or("its tables are not f16".to_string()).and_then(|w| Tower::new(&w)).map_err(|e| tracing::warn!("Drama 3: the tower stays off the card's graph: {e}")).ok();
            self.card = Some(made);
        }
        let mut card = self.card.as_mut()?.take()?;
        let blocks: Vec<_> = self.layers.iter().map(|l| l.pipe.speech_block()).collect::<Option<_>>()?;
        let mut p = [0f32; PARAMS];
        p[..REPEAT_WINDOW].fill(-1.0);
        for (p, &t) in p.iter_mut().zip(recent) {
            // the main head's index: 0 is the end of speech
            *p = if self.semantic(t) { (t - self.cfg.semantic + 1) as f32 } else { -1.0 };
        }
        p[16..19].copy_from_slice(&[o.temperature, o.top_p, o.book_top_k() as f32]);
        p[19..22].copy_from_slice(&[REDRAW.0, REDRAW.2, REDRAW.1 as f32]);
        p[22..22 + DRAWS].copy_from_slice(u);
        p[22 + DRAWS] = o.top_k as f32;
        let sum = match own {
            Row::Speech(f) => self.code_sum(f, 2..CODEBOOKS),
            Row::Text(_) => vec![0f32; d],
        };
        let got = card.frame(&blocks, &self.layers[0].pipe.speech_geometry(), hidden, &sum, &p, position, position + 1 + CHUNK_FRAMES);
        if got != Err(false) {
            self.card = Some(Some(card));
        }
        match got {
            Ok(c) if c[0] < 0 => Some(Ok(None)),
            Ok(c) => Some(Ok(Some(std::array::from_fn(|i| c[i] as u32)))),
            Err(true) => Some(Err("drama3: the tower's graph failed on the card".into())),
            Err(false) => None,
        }
    }

    /// The frame after `own`, whose row has `position` and final-normed
    /// trunk state `hidden`; `None` at the end of speech.
    fn next_frame(&mut self, hidden: &[f32], own: &Row, position: usize, recent: &[u32], o: &Options, rng: &mut SplitMix64) -> Result<Option<Frame>, String> {
        let (d, eos, semantic) = (self.cfg.hidden, self.cfg.eos, self.cfg.semantic);
        let u: [f32; DRAWS] = std::array::from_fn(|_| rng.next_f32());
        #[cfg(any(feature = "cuda", feature = "gpu"))]
        if let Some(f) = self.card_frame(hidden, own, position, recent, o, &u) {
            return f;
        }
        let token = |i: usize| if i == 0 { eos } else { semantic + i as u32 - 1 };
        let logits = self.main_logits(hidden);
        let mut main = sample(&logits, o.temperature, o.top_k, o.top_p, u[0]);
        if main != 0 && recent.contains(&token(main)) {
            main = sample(&logits, REDRAW.0, REDRAW.1, REDRAW.2, u[1]);
        }
        if main == 0 {
            return Ok(None);
        }
        let mut f = [0u32; CODEBOOKS];
        f[0] = main as u32 - 1;
        let mut h = hidden.to_vec();
        for l in 0..self.layers.len() {
            let x = self.mix(l, &h, &[Some(self.read_code(l, &f))], std::slice::from_ref(own));
            h = self.layers[l].pipe.speech_step(&x, position);
            if let Some(head) = &self.layers[l].head {
                let logits = matmul(&h, head, 1, d, self.pool.as_deref());
                let b = l - self.cfg.shared + 1;
                f[b] = sample(&logits, o.temperature, o.book_top_k(), o.top_p, u[b + 1]) as u32;
            }
        }
        Ok(Some(f))
    }

    /// Frames after `prompt`, up to the end of speech or `o.max_frames`.
    /// `heard` gets each frame as it is drawn and stops the speech with
    /// `false`.
    pub fn generate(&mut self, trunk: &mut Pipeline, prompt: &[Row], o: &Options, rng: &mut SplitMix64, out: &mut Speech, heard: &mut dyn FnMut(&Frame) -> bool) -> Result<Vec<Frame>, String> {
        if prompt.is_empty() || prompt.len() > MAX_PROMPT_ROWS {
            return Err(format!("drama3: a prompt of {} rows, 1 to {MAX_PROMPT_ROWS} fit", prompt.len()));
        }
        let d = self.cfg.hidden;
        let t = std::time::Instant::now();
        let rows: Vec<f32> = prompt.iter().flat_map(|r| self.trunk_row(trunk, r)).collect();
        let all = trunk.speech_prefill_rows(&rows)?;
        self.tower_prefill(&all, prompt, &mut |_, _, _| ())?;
        out.prompt_rows += prompt.len();
        out.prefill_s += t.elapsed().as_secs_f64();
        let mut hidden = all[all.len() - d..].to_vec();
        let mut own = prompt[prompt.len() - 1];
        let token = |r: &Row| match r {
            Row::Text(id) => *id,
            Row::Speech(f) => self.cfg.semantic + f[0],
        };
        let mut recent: Vec<u32> = prompt[prompt.len().saturating_sub(REPEAT_WINDOW)..].iter().map(token).collect();
        let mut frames = Vec::new();
        let mut position = prompt.len() - 1;
        loop {
            let t = std::time::Instant::now();
            let next = self.next_frame(&hidden, &own, position, &recent, o, rng)?;
            out.tower_s += t.elapsed().as_secs_f64();
            let Some(f) = next else { break };
            frames.push(f);
            if !heard(&f) {
                break;
            }
            if frames.len() == o.max_frames {
                out.cut = true;
                break;
            }
            recent.push(self.cfg.semantic + f[0]);
            if recent.len() > REPEAT_WINDOW {
                recent.remove(0);
            }
            own = Row::Speech(f);
            position += 1;
            let t = std::time::Instant::now();
            hidden = trunk.speech_step(&self.trunk_row(trunk, &own), position);
            out.trunk_s += t.elapsed().as_secs_f64();
        }
        Ok(frames)
    }

    /// Speak `text` (its long version chunk by chunk) with the given voices.
    pub fn speak(&mut self, trunk: &mut Pipeline, text: &str, voices: &[Voice], o: &Options, heard: &mut dyn FnMut(&Frame) -> bool) -> Result<Speech, String> {
        validate(text, "the text")?;
        let mut rng = SplitMix64::new(o.seed);
        let mut out = Speech::default();
        let mut history: Vec<Voice> = Vec::new();
        let mut on = true;
        for chunk in split_text(text) {
            // the first chunk and the latest one, dropped when they do not fit
            let mut prompt = self.prompt(trunk, &chunk, voices, &history)?;
            while prompt.len() > MAX_PROMPT_ROWS && !history.is_empty() {
                history.pop();
                prompt = self.prompt(trunk, &chunk, voices, &history)?;
            }
            let frames = self.generate(trunk, &prompt, o, &mut rng, &mut out, &mut |f| {
                on = heard(f);
                on
            })?;
            out.frames.extend_from_slice(&frames);
            out.chunks.push((chunk.clone(), frames.len()));
            if !on {
                break;
            }
            if !frames.is_empty() {
                history.truncate(1);
                history.push(Voice { text: chunk, frames });
            }
        }
        Ok(out)
    }

    /// The prompt's rows. Every literal is tokenized on its own, as the
    /// reference does: joined, the ids at the seams differ.
    pub fn prompt(&self, trunk: &Pipeline, text: &str, voices: &[Voice], history: &[Voice]) -> Result<Vec<Row>, String> {
        const END: &str = "<|im_end|>\n";
        const ANSWER: &str = "<|im_start|>assistant\n<|voice|>";
        let mut rows = Vec::new();
        let say = |rows: &mut Vec<Row>, s: &str| rows.extend(trunk.tokenizer.encode(s).into_iter().map(Row::Text));
        let codes = |rows: &mut Vec<Row>, v: &Voice| -> Result<(), String> {
            if v.frames.is_empty() {
                return Err("drama3: a voice without speech".into());
            }
            rows.extend(v.frames.iter().map(|f| Row::Speech(*f)));
            Ok(())
        };
        say(&mut rows, "<|im_start|>system\n");
        say(&mut rows, if voices.is_empty() { "convert the provided text to speech" } else { "convert the provided text to speech reference to the following:" });
        for (i, v) in voices.iter().enumerate() {
            validate(&v.text, "the reference's transcript")?;
            // the tag follows "Text: ", white space before it moves behind
            let tagged = with_speaker(&v.text);
            let body = tagged.trim_start();
            let tag = speaker_tag(body).map_or(0, |t| t.1);
            let lead = &tagged[..tagged.len() - body.len()];
            say(&mut rows, &format!("\n\n[Reference {}]\nText: {}{lead}{}\nSpeech: ", i + 1, &body[..tag], &body[tag..]));
            codes(&mut rows, v)?;
        }
        say(&mut rows, END);
        for v in history {
            for s in ["<|im_start|>user\n", &with_speaker(&v.text), END, ANSWER] {
                say(&mut rows, s);
            }
            codes(&mut rows, v)?;
            say(&mut rows, END);
        }
        for s in ["<|im_start|>user\n", &with_speaker(text), END, ANSWER] {
            say(&mut rows, s);
        }
        Ok(rows)
    }

    /// A row by its main token and codes, as the reference stores it.
    pub fn row(&self, main: u32, codes: Frame) -> Row {
        if self.semantic(main) { Row::Speech(codes) } else { Row::Text(main) }
    }

    /// Run `rows` teacher-forced.
    pub fn score(&mut self, trunk: &mut Pipeline, rows: &[Row]) -> Result<Score, String> {
        let d = self.cfg.hidden;
        let x: Vec<f32> = rows.iter().flat_map(|r| self.trunk_row(trunk, r)).collect();
        let hidden = trunk.speech_prefill_rows(&x)?;
        let mut main = self.main_logits(&hidden[..(rows.len() - 1) * d]);
        main.chunks_exact_mut(1 + self.cfg.codes).for_each(log_softmax);
        let mut books = vec![[f32::NAN; CODEBOOKS - 1]; rows.len() - 1];
        let (n, pool) = (self.cfg.residual_codes, self.pool.clone());
        self.tower_prefill(&hidden, rows, &mut |b, layer, h| {
            let mut lp = matmul(h, layer.head.as_ref().expect("a residual layer has a head"), h.len() / d, d, pool.as_deref());
            for ((lp, out), r) in lp.chunks_exact_mut(n).zip(&mut books).zip(&rows[1..]) {
                if let Row::Speech(f) = r {
                    log_softmax(lp);
                    out[b] = lp[(f[b + 1] as usize).min(n - 1)];
                }
            }
        })?;
        Ok(Score { hidden, main, books })
    }
}

fn log_softmax(x: &mut [f32]) {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum = x.iter().map(|&v| ((v - top) as f64).exp()).sum::<f64>().ln() as f32;
    x.iter_mut().for_each(|v| *v -= top + sum);
}

/// An index of `logits`: the `top_k` (0: all) most probable at `temperature`, those
/// whose cumulated probability passes `top_p` left out, but for the first;
/// `u` in [0, 1) picks among them.
fn sample(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, u: f32) -> usize {
    let t = temperature.max(1e-5);
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let p = |i: usize| (((logits[i] - top) / t) as f64).exp();
    let total: f64 = (0..logits.len()).map(p).sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let down = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b));
    let k = if top_k == 0 { logits.len() } else { top_k.min(logits.len()) };
    if k < order.len() {
        order.select_nth_unstable_by(k - 1, down);
        order.truncate(k);
    }
    order.sort_unstable_by(down);
    let (mut cum, mut kept, mut mass) = (0f64, 0, 0f64);
    for &i in &order {
        cum += p(i) / total;
        if kept > 0 && cum > top_p as f64 {
            break;
        }
        kept += 1;
        mass += p(i);
    }
    let mut r = u as f64 * mass;
    for &i in &order[..kept] {
        r -= p(i);
        if r < 0.0 {
            return i;
        }
    }
    order[kept - 1]
}

// ───────────────────────────── the text ─────────────────────────────

/// `<|speaker:N|>` at the start of `s`: the speaker and the tag's length.
fn speaker_tag(s: &str) -> Option<(u32, usize)> {
    let digits = s.strip_prefix("<|speaker:")?;
    let n = digits.bytes().take_while(u8::is_ascii_digit).count();
    (n > 0 && digits[n..].starts_with("|>")).then(|| (digits[..n].parse().unwrap_or(u32::MAX), "<|speaker:".len() + n + 2))
}

/// `<|speaker:0|>` before a text that does not name its speaker.
fn with_speaker(text: &str) -> String {
    if speaker_tag(text.trim_start()).is_some() { text.to_string() } else { format!("<|speaker:0|> {text}") }
}

/// A text the prompt can carry: not empty, none of the tokens the prompt
/// itself is built of, speakers 0 to 15.
fn validate(text: &str, what: &str) -> Result<(), String> {
    if text.trim().is_empty() {
        return Err(format!("drama3: {what} is empty"));
    }
    for t in ["<|im_start|>", "<|im_end|>", "<|voice|>", "<|text|>", "<|interleave|>", "<|semantic:"] {
        if text.contains(t) {
            return Err(format!("drama3: {what} holds {t}, a token of the prompt itself"));
        }
    }
    for (at, _) in text.match_indices("<|speaker") {
        let ok = speaker_tag(&text[at..]).is_some_and(|(n, len)| n <= MAX_SPEAKER && text[at..at + len] == format!("<|speaker:{n}|>"));
        if !ok {
            return Err(format!("drama3: {what}: speakers are <|speaker:0|> to <|speaker:{MAX_SPEAKER}|>"));
        }
    }
    Ok(())
}

/// The length of a span at the start of `s` that is never cut: a special
/// token, a tag with its closing one, a `[cue]`.
fn uncut(s: &str) -> Option<usize> {
    if let Some(r) = s.strip_prefix("<|") {
        let n = r.find(['|', '>'])?;
        return r[n..].starts_with("|>").then_some(n + 4);
    }
    if let Some(r) = s.strip_prefix('[') {
        let n = r.find(['[', ']'])?;
        return r[n..].starts_with(']').then_some(n + 2);
    }
    let r = s.strip_prefix('<')?;
    if !r.starts_with(|c: char| c.is_ascii_alphabetic()) {
        return None;
    }
    let name = &r[..r.find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-')).unwrap_or(r.len())];
    let open = r.find('>')?;
    let close = format!("</{name}>");
    r[open + 1..].find(&close).map(|n| 1 + open + 1 + n + close.len())
}

/// Pieces of `text`, `true` where a piece must stay whole.
fn pieces(text: &str) -> Vec<(String, bool)> {
    let (mut out, mut free, mut at) = (Vec::new(), 0, 0);
    while at < text.len() {
        if let Some(n) = uncut(&text[at..]) {
            if at > free {
                out.push((text[free..at].to_string(), false));
            }
            out.push((text[at..at + n].to_string(), true));
            at += n;
            free = at;
        } else {
            at += text[at..].chars().next().map_or(1, char::len_utf8);
        }
    }
    if free < text.len() {
        out.push((text[free..].to_string(), false));
    }
    out
}

/// Free pieces longer than `limit` bytes cut after each of `marks`.
fn cut_after(list: Vec<(String, bool)>, limit: usize, marks: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    for (text, whole) in list {
        if whole || text.len() <= limit {
            out.push((text, whole));
            continue;
        }
        let c: Vec<char> = text.chars().collect();
        let mut cur = String::new();
        for (i, &ch) in c.iter().enumerate() {
            cur.push(ch);
            // a decimal point stays inside its number
            let decimal = ch == '.' && i > 0 && c[i - 1].is_numeric() && c.get(i + 1).is_some_and(|n| n.is_numeric());
            if marks.contains(ch) && !decimal {
                out.push((std::mem::take(&mut cur), false));
            }
        }
        if !cur.is_empty() {
            out.push((cur, false));
        }
    }
    out
}

/// Chunks of about `limit` bytes: cut at sentence ends, then at clause
/// marks, spaces and anywhere, and packed back together.
fn split_by_length(text: &str, limit: usize) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    if text.len() <= limit {
        return vec![text.to_string()];
    }
    let mut list = cut_after(pieces(text), 0, ".!?;。！？；…\n");
    list = cut_after(list, limit, ",:，：、");
    list = cut_after(list, limit, " ");
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut add = |piece: &str| {
        if !cur.is_empty() && cur.len() + piece.len() > limit {
            chunks.push(std::mem::take(&mut cur));
        }
        cur.push_str(piece);
    };
    for (text, whole) in &list {
        if *whole || text.len() <= limit {
            add(text);
            continue;
        }
        let mut part = String::new();
        for ch in text.chars() {
            if !part.is_empty() && part.len() + ch.len_utf8() > limit {
                add(&std::mem::take(&mut part));
            }
            part.push(ch);
        }
        add(&part);
    }
    chunks.push(cur);
    chunks.iter().map(|c| c.trim().to_string()).filter(|c| !c.is_empty()).collect()
}

/// The chunks a text is spoken in: by length, or, when it names speakers, by
/// their turns, at most three speakers a chunk.
pub fn split_text(text: &str) -> Vec<String> {
    let tags: Vec<(usize, u32, usize)> = text.match_indices("<|speaker:").filter_map(|(at, _)| speaker_tag(&text[at..]).map(|(n, len)| (at, n, len))).collect();
    if tags.is_empty() {
        return split_by_length(text, CHUNK_BYTES);
    }
    let mut turns = vec![(0u32, &text[..tags[0].0])];
    for (i, &(at, n, len)) in tags.iter().enumerate() {
        turns.push((n, &text[at + len..tags.get(i + 1).map_or(text.len(), |t| t.0)]));
    }
    let (mut chunks, mut batch, mut speakers, mut size) = (Vec::new(), Vec::<String>::new(), Vec::<u32>::new(), 0);
    for (n, body) in turns {
        for piece in split_by_length(body, CHUNK_BYTES) {
            let turn = format!("<|speaker:{n}|> {piece}");
            let crowded = !speakers.contains(&n) && speakers.len() >= CHUNK_SPEAKERS;
            if crowded || (!batch.is_empty() && size + turn.len() > CHUNK_BYTES) {
                chunks.push(std::mem::take(&mut batch).join("\n"));
                speakers.clear();
                size = 0;
            }
            if !speakers.contains(&n) {
                speakers.push(n);
            }
            size += turn.len();
            batch.push(turn);
        }
    }
    if !batch.is_empty() {
        chunks.push(batch.join("\n"));
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_text_is_cut_at_sentences_and_keeps_its_cues() {
        let s = "A sentence of the story goes on for a while, with 3.14 in it. ".repeat(12);
        let c = split_text(&s);
        assert!(c.len() > 1 && c.iter().all(|c| c.len() <= CHUNK_BYTES && c.ends_with('.')), "{c:?}");
        assert_eq!(c.join(" "), s.trim());
        assert_eq!(split_text("One. Two."), ["One. Two."]);
        let cue = format!("[{}] Yes.", "a long cue, with commas. And dots, ".repeat(12));
        assert!(split_text(&cue)[0].starts_with('[') && split_text(&cue)[0].contains(']'));
        assert!(split_text(" \n").is_empty());
    }

    #[test]
    fn turns_are_packed_by_speakers() {
        let t = "<|speaker:0|> Hi. <|speaker:1|> Hello. <|speaker:0|> Go. <|speaker:2|> Now. <|speaker:3|> Wait.";
        assert_eq!(split_text(t), ["<|speaker:0|>  Hi. \n<|speaker:1|>  Hello. \n<|speaker:0|>  Go. \n<|speaker:2|>  Now. ", "<|speaker:3|>  Wait."]);
    }

    #[test]
    fn the_prompt_s_own_tokens_are_refused() {
        assert!(validate("Hello <|speaker:15|> there", "x").is_ok());
        for bad in ["", " \n", "a <|im_end|>", "<|semantic:5|>", "<|speaker:16|>", "<|speaker:01|>", "<|speaker|>"] {
            assert!(validate(bad, "x").is_err(), "{bad:?}");
        }
        assert_eq!(with_speaker("Hi"), "<|speaker:0|> Hi");
        assert_eq!(with_speaker(" <|speaker:2|> Hi"), " <|speaker:2|> Hi");
    }

    #[test]
    fn uncut_spans() {
        assert_eq!(uncut("<|speaker:1|> x"), Some(13));
        assert_eq!(uncut("[a cue] x"), Some(7));
        assert_eq!(uncut("[a [b] x"), None);
        assert_eq!(uncut("<whisper>a. b</whisper> c"), Some(23));
        assert_eq!(uncut("< 3"), None);
    }

    /// A small model with random weights: one trunk layer, the 13 of the tower.
    /// The blocks' matrices are q8_2f, or with `plain` the same numbers in f16.
    fn small(path: &std::path::Path, plain: bool) -> Arc<CmfModel> {
        use cortiq_core::format::{CMF_VERSION, CmfHeader, TensorSpec};
        use cortiq_core::quant::{dequant_q8_2f, encode_q8_2f, f32_to_f16};
        use cortiq_core::types::TensorDtype;
        let (d, hd, inter, codes, books) = (256usize, 256usize, 512usize, 128usize, 64usize);
        // 4 heads with a gate each, 2 K/V heads
        let (q, kv) = (4 * hd, 2 * hd);
        let mut rng = SplitMix64::new(11);
        let mut specs = Vec::new();
        let mut add = |name: String, shape: Vec<usize>, by: f32, half: bool| {
            let mut v: Vec<f32> = (0..shape.iter().product()).map(|_| (rng.next_f32() - 0.5) * by).collect();
            let mut data = Vec::new();
            let block = !half && shape.len() == 2;
            if block {
                data = encode_q8_2f(&v, shape[0], shape[1]);
                dequant_q8_2f(&data, shape[0], shape[1], &mut v);
            }
            let dtype = if block && !plain { TensorDtype::Q8_2f } else { TensorDtype::F16 };
            if dtype == TensorDtype::F16 {
                data = v.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
            }
            specs.push(TensorSpec { name, dtype, shape, data });
        };
        let mut layer = |p: &str, by: f32| {
            for (n, r, c) in [("self_attn.q_proj", 2 * q, d), ("self_attn.k_proj", kv, d), ("self_attn.v_proj", kv, d), ("self_attn.o_proj", d, q), ("mlp.gate_proj", inter, d), ("mlp.up_proj", inter, d), ("mlp.down_proj", d, inter)] {
                add(format!("{p}.{n}.weight"), vec![r, c], by, false);
            }
            for (n, r) in [("self_attn.q_norm", hd), ("self_attn.k_norm", hd), ("input_layernorm", d), ("post_attention_layernorm", d)] {
                add(format!("{p}.{n}.weight"), vec![r], 0.2, false);
            }
        };
        layer("model.layers.0", 0.3);
        (0..13).for_each(|l| layer(&format!("d3.tower.{l}.layers.0"), 0.2));
        add("model.embed_tokens.weight".into(), vec![16 + codes, d], 2.0, true);
        add("model.norm.weight".into(), vec![d], 0.2, true);
        add("d3.semantic_head.weight".into(), vec![codes, d], 0.6, true);
        // (the end of speech is never among the likely tokens)
        add("d3.eos_head.weight".into(), vec![1, d], 0.0, true);
        add("d3.codebook_embeddings.weight".into(), vec![9 * books, d], 2.0, true);
        add("d3.tower.0.enorm.weight".into(), vec![d], 0.2, true);
        add("d3.tower.0.embed_proj.weight".into(), vec![d, d], 0.2, true);
        for l in 0..13 {
            add(format!("d3.tower.{l}.embed.weight"), vec![if l <= 4 { codes } else { books }, d], 2.0, true);
            add(format!("d3.tower.{l}.norm.weight"), vec![d], 0.2, true);
            add(format!("d3.tower.{l}.hnorm.weight"), vec![d], 0.2, true);
            add(format!("d3.tower.{l}.hidden_proj.weight"), vec![d, d], 0.2, true);
            if l >= 4 {
                add(format!("d3.tower.{l}.head.weight"), vec![books, d], 0.6, true);
            }
        }
        let header: CmfHeader = serde_json::from_value(serde_json::json!({
            "format": "cmf", "version": CMF_VERSION, "quant_type": "Q8_2F",
            "arch": {
                "arch_name": "qwen3_5_text", "hidden_size": d, "intermediate_size": inter, "num_layers": 1, "num_attention_heads": 4, "num_kv_heads": 2,
                "head_dim": hd, "vocab_size": 16 + codes, "layer_types": ["FullAttention"], "rms_norm_eps": 1e-6, "norm_style": "gemma", "rope_theta": 1e7,
                "tie_word_embeddings": true, "partial_rotary_factor": 0.25, "attention_sink": false, "max_position_embeddings": 4096
            },
            "provenance": {"drama3": {"config": {
                "semantic_start_token_id": 16, "eos_token_id": 1,
                "audio_decoder_config": {"num_codebooks": CODEBOOKS, "dim": d, "vocab_size": codes, "shared_enrichment_layers": 4}
            }}}
        }))
        .unwrap();
        CmfModel::write(path, &header, &specs, None, Some(NO_VOCAB)).unwrap();
        Arc::new(CmfModel::open(path).unwrap())
    }

    /// Every code drawn a step at a time is the likeliest one of the same row
    /// in one pass over all of them, on the matrices in f16. Past the sizes
    /// the card's graphs are first recorded for: a graph that saw only the
    /// first keys drew noise.
    #[test]
    fn steps_equal_one_pass() {
        let path = |n: &str| std::env::temp_dir().join(format!("cmf-drama3-{n}-{}.cmf", std::process::id()));
        // (the host's integer kernels are too coarse for random weights)
        #[cfg(any(feature = "cuda", feature = "gpu"))]
        let on_card = card::Tower::here();
        #[cfg(not(any(feature = "cuda", feature = "gpu")))]
        let on_card = false;
        let (steps, whole) = (small(&path("a"), !on_card), small(&path("b"), true));
        let mut trunk = Pipeline::from_model(&whole, crate::SamplerConfig::default()).unwrap();
        let mut d3 = Drama3::from_model(&steps, None).unwrap();
        let prompt: Vec<Row> = (2..12).map(Row::Text).collect();
        let o = Options { temperature: 0.0, max_frames: 560, ..Options::default() };
        let frames = d3.generate(&mut trunk, &prompt, &o, &mut SplitMix64::new(3), &mut Speech::default(), &mut |_| true).unwrap();
        assert_eq!(frames.len(), 560);
        #[cfg(any(feature = "cuda", feature = "gpu"))]
        assert_eq!(matches!(d3.card, Some(Some(_))), on_card, "the frames are the card's");
        let _host = crate::gpu::pause_gpu();
        d3 = Drama3::from_model(&whole, None).unwrap();
        let rows: Vec<Row> = prompt.iter().copied().chain(frames.iter().map(|f| Row::Speech(*f))).collect();
        let x: Vec<f32> = rows.iter().flat_map(|r| d3.trunk_row(&trunk, r)).collect();
        let hidden = trunk.speech_prefill_rows(&x).unwrap();
        let (d, p) = (d3.cfg.hidden, prompt.len() - 1);
        // how far below the likeliest code the drawn one lies, in deviations
        // of the row's logits: a draw between near equals may fall either way
        let mut short = Vec::new();
        d3.tower_prefill(&hidden, &rows, &mut |b, l, h| {
            let lg = matmul(&h[p * d..], l.head.as_ref().unwrap(), h.len() / d - p, d, None);
            for (f, r) in frames.iter().zip(lg.chunks_exact(64)) {
                let mean = r.iter().sum::<f32>() / 64.0;
                let dev = (r.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 64.0).sqrt();
                short.push((r.iter().fold(f32::MIN, |m, &v| m.max(v)) - r[f[b + 1] as usize]) / dev);
            }
        })
        .unwrap();
        ["a", "b"].iter().for_each(|n| drop(std::fs::remove_file(path(n))));
        // (a book's 560 frames after another's)
        let mean = |from: usize| short.chunks_exact(560).flat_map(|b| &b[from..]).sum::<f32>() / (9 * (560 - from)) as f32;
        let distinct = frames.iter().collect::<std::collections::HashSet<_>>().len();
        eprintln!("{distinct} distinct frames; short of the best by {:.4}, the last hundred by {:.4}", mean(0), mean(460));
        assert!(distinct > 100 && mean(0) < 0.02 && mean(460) < 0.02);
    }

    /// The card draws what the host draws from the same uniform numbers, with
    /// a top_k and, at a temperature that lets most codes in, without one.
    #[test]
    #[cfg(any(feature = "cuda", feature = "gpu"))]
    fn the_card_draws_as_the_host() {
        if !card::Tower::here() {
            return;
        }
        let path = std::env::temp_dir().join(format!("cmf-drama3-draw-{}.cmf", std::process::id()));
        let model = small(&path, false);
        let mut trunk = Pipeline::from_model(&model, crate::SamplerConfig::default()).unwrap();
        let mut d3 = Drama3::from_model(&model, None).unwrap();
        let prompt: Vec<Row> = (2..12).map(Row::Text).collect();
        for (top_k, temperature) in [(0, 1.0), (0, 4.0), (30, 1.0)] {
            let o = Options { temperature, top_k, max_frames: 1, ..Options::default() };
            let mut first = |seed: u64, host: bool| {
                if host {
                    d3.card = Some(None);
                } else if matches!(d3.card, Some(None)) {
                    d3.card = None;
                }
                let f = d3.generate(&mut trunk, &prompt, &o, &mut SplitMix64::new(seed), &mut Speech::default(), &mut |_| true).unwrap();
                f.first().map(|f| (f[0], f[1]))
            };
            let card: Vec<_> = (0..40).map(|s| first(s, false)).collect();
            let host: Vec<_> = (0..40).map(|s| first(s, true)).collect();
            let same = card.iter().zip(&host).filter(|(a, b)| a == b).count();
            let kinds = card.iter().flatten().map(|f| f.0).collect::<std::collections::HashSet<_>>().len();
            eprintln!("top_k {top_k} temperature {temperature}: {same} of 40 the same, {kinds} main codes");
            assert!(same >= 37 && kinds > 3, "{card:?} {host:?}");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_tower_layer_has_an_empty_vocabulary() {
        assert!(crate::tokenizer::Tokenizer::from_bytes(NO_VOCAB).is_ok());
    }

    #[test]
    fn sampling_keeps_the_head_of_the_distribution() {
        let mut rng = SplitMix64::new(1);
        let l = [0.0f32, 3.0, 2.0, -1.0];
        assert!((0..200).all(|_| sample(&l, 1.0, 1, 1.0, rng.next_f32()) == 1));
        // p(1) = 0.69, p(2) = 0.25: the second passes 0.9, so only the first stays
        assert!((0..200).all(|_| sample(&l, 1.0, 30, 0.9, rng.next_f32()) == 1));
        let n = (0..2000).filter(|_| sample(&l, 1.0, 2, 1.0, rng.next_f32()) == 2).count();
        assert!((400..700).contains(&n), "{n}");
        // no top_k: the third is taken too
        let n = (0..2000).filter(|_| sample(&l, 1.0, 0, 1.0, rng.next_f32()) == 0).count();
        assert!((30..110).contains(&n), "{n}");
        // a first token past top_p is still kept
        assert_eq!(sample(&l, 1.0, 30, 0.1, rng.next_f32()), 1);
    }
}
