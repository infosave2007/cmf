//! VoXtream3 (herimor/voxtream3): streaming zero-shot text-to-speech in 80
//! languages, from a `cortiq voxtream-pack` CMF file.
//!
//! Every 80 ms frame:
//! - a 6-layer phoneme transformer (run once over the whole text) gives one
//!   vector per phoneme row; a pointer picks one or two rows for the frame;
//! - the 12-layer temporal transformer reads the frame input (phoneme rows +
//!   the previous frame's 4 embedded codebooks + its MoG latent) and its
//!   semantic head gives a joint (duration state, semantic code) distribution;
//!   the state moves the phoneme pointer, the code is sampled (top-k 50);
//! - a 2-layer depth transformer predicts acoustic codebooks 1–3 greedily;
//! - a mixture-of-Gaussians head gives the 256-d latent of codebooks 4–31
//!   (the mean of the most likely component);
//! - Mimi decodes the semantic code and the acoustic latent to 1920 samples.
//!
//! Classifier-free guidance runs a conditional and an unconditional row
//! together (the second sees no prompt audio, speaker, language or text).
//! The reference is voxtream 0.3 (`model.py`, `generator.py`,
//! `utils/{model,mog,sink_attention}.py`) on its f32 CPU path.

use crate::pool::Pool;
use crate::qtensor::QTensor;
use crate::sampler::SplitMix64;
use cortiq_core::CmfModel;
use cortiq_core::quant::{bf16_to_f32, f16_to_f32};
use cortiq_core::types::TensorDtype;
use serde_json::Value;
use std::sync::Arc;

/// Output sample rate.
pub const SAMPLE_RATE: u32 = 24_000;
/// Samples per frame (80 ms).
pub const FRAME: usize = 1920;
const D: usize = 1024;
/// Ids per audio codebook: 2048 codes, UNK, PAD.
const VA: usize = 2050;
const UNK: u32 = 2048;
const PAD: u32 = 2049;
/// Embedded codebooks (0..3); 4..31 enter as a latent.
const EMB_BOOKS: usize = 4;
const BOOKS: usize = 32;
const STATES: usize = 6;
const LATENT: usize = 256;
/// Phoneme row specials.
pub const ROW_BOS: u32 = 1;
pub const ROW_EOS: u32 = 2;
pub const ROW_UNK: u32 = 3;
pub const ROW_PROMPT: u32 = 4;

/// Whether the file is a VoXtream3 package.
pub fn is_voxtream(model: &CmfModel) -> bool {
    model.header.provenance.as_ref().is_some_and(|p| p.get("voxtream").is_some())
}

pub(crate) fn prov(model: &CmfModel) -> Result<&Value, String> {
    model.header.provenance.as_ref().and_then(|p| p.get("voxtream")).ok_or_else(|| "voxtream: no provenance.voxtream".to_string())
}

/// Generation settings (the package's `generator` and model config).
#[derive(Clone, Debug)]
pub struct VxConfig {
    pub languages: Vec<String>,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub cfg_gamma: f32,
    pub cfg_ac_gamma: f32,
    pub mog_cfg_gamma: f32,
    /// state -> (pointer shift, rows this frame).
    pub index_map: [(usize, usize); STATES],
    pub max_frames: usize,
    pub frame_repeat: usize,
    pub final_hold: usize,
    pub retry_frames: usize,
    pub retry_attempts: usize,
    pub stall_kicks: usize,
    pub audio_window: usize,
    pub prompt_bias: f32,
    pub prompt_bias_start: usize,
    pub tail_divisor: usize,
    pub max_phone_tokens: usize,
    pub max_prompt_sec: f32,
    pub min_prompt_sec: f32,
    pub loudness_lufs: Option<f64>,
    pub latent_scale: f32,
    pub phone_window: usize,
    pub max_look_ahead: usize,
    /// Speaking-rate table: syllables a second -> (state histogram, weight, cfg gamma).
    pub rates: Vec<(f32, [f32; STATES], f32, f32)>,
}

impl VxConfig {
    pub fn from_model(model: &CmfModel) -> Result<Self, String> {
        let p = prov(model)?;
        let c = p.get("config").ok_or("voxtream: no config")?;
        let g = p.get("generator").ok_or("voxtream: no generator settings")?;
        let f = |v: &Value, k: &str, d: f64| v.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
        let u = |v: &Value, k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map_or(d, |x| x as usize);
        let languages = c
            .get("languages")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let mut index_map = [(0, 1), (0, 2), (1, 1), (1, 2), (2, 1), (2, 2)];
        if let Some(m) = g.get("phoneme_index_map").and_then(|v| v.as_object()) {
            for (k, v) in m {
                if let (Ok(s), Some(a)) = (k.parse::<usize>(), v.as_array())
                    && s < STATES
                    && a.len() == 2
                {
                    index_map[s] = (a[0].as_u64().unwrap_or(0) as usize, a[1].as_u64().unwrap_or(1) as usize);
                }
            }
        }
        let frame_ms = f(g, "mimi_frame_ms", 80.0);
        let mut rates = Vec::new();
        if let Some(r) = p.get("speaking_rate").and_then(|v| v.as_object()) {
            for (k, v) in r {
                let Ok(key) = k.parse::<f32>() else { continue };
                let dur: Vec<f32> = v
                    .get("duration_state")
                    .or_else(|| v.get("duration"))
                    .and_then(|x| x.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_f64().map(|x| x as f32)).collect())
                    .unwrap_or_default();
                if dur.len() != STATES {
                    continue;
                }
                let mut d = [0f32; STATES];
                d.copy_from_slice(&dur);
                rates.push((key, d, f(v, "weight", 2.0) as f32, f(v, "cfg_gamma", 2.0) as f32));
            }
            rates.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        let latent_scale = p.get("mimi").and_then(|m| m.get("latent_scale")).and_then(|x| x.as_f64()).ok_or("voxtream: no mimi.latent_scale")? as f32;
        Ok(Self {
            languages,
            temperature: f(g, "temperature", 0.9) as f32,
            top_k: u(g, "topk", 50),
            top_p: f(g, "top_p", 0.9) as f32,
            cfg_gamma: f(g, "cfg_gamma", 2.0) as f32,
            cfg_ac_gamma: f(g, "cfg_ac_gamma", 2.0) as f32,
            mog_cfg_gamma: f(g, "mog_cfg_gamma", 2.0) as f32,
            index_map,
            max_frames: (f(g, "max_audio_length_ms", 300000.0) / frame_ms) as usize,
            frame_repeat: u(g, "frame_repeat_counter", 25),
            final_hold: u(g, "final_phone_hold_frames", 4),
            retry_frames: u(g, "start_retry_frames", 12),
            retry_attempts: u(g, "start_retry_attempts", 3),
            stall_kicks: u(g, "stall_kicks", 2),
            audio_window: u(g, "audio_window_size", 625),
            prompt_bias: f(g, "prompt_attention_bias", 1.0) as f32,
            prompt_bias_start: (f(g, "prompt_attention_bias_start_sec", 50.0) * 1000.0 / frame_ms).round() as usize,
            tail_divisor: u(g, "sink_tail_window_divisor", 8),
            max_phone_tokens: u(g, "max_phone_tokens", 6000),
            max_prompt_sec: f(g, "max_prompt_sec", 20.0) as f32,
            min_prompt_sec: f(g, "min_prompt_sec", 1.0) as f32,
            loudness_lufs: if g.get("normalize_prompt_loudness").and_then(|x| x.as_bool()).unwrap_or(true) {
                Some(f(g, "prompt_loudness_lufs", -23.0))
            } else {
                None
            },
            latent_scale,
            phone_window: u(c, "phone_window_size", 625),
            max_look_ahead: u(c, "max_look_ahead", 5),
            rates,
        })
    }

    /// The language token of a code (index + 1), or an error listing them.
    pub fn language_id(&self, code: &str) -> Result<usize, String> {
        let base = code.split(['-', '_']).next().unwrap_or(code).to_ascii_lowercase();
        let pick = if self.languages.iter().any(|l| l == &code.to_ascii_lowercase()) { code.to_ascii_lowercase() } else { base };
        self.languages
            .iter()
            .position(|l| *l == pick)
            .map(|i| i + 1)
            .ok_or_else(|| format!("voxtream: no language {code:?}; it speaks {}", self.languages.join(", ")))
    }
}

// ───────────────────────────── weights ─────────────────────────────

/// A mapped table read a row at a time (bf16, f16 or f32).
pub(crate) struct Table {
    model: Arc<CmfModel>,
    idx: usize,
    pub rows: usize,
    pub cols: usize,
    dtype: TensorDtype,
}

impl Table {
    pub(crate) fn load(model: &Arc<CmfModel>, name: &str) -> Result<Self, String> {
        let idx = model.tensor_index(name).ok_or_else(|| format!("voxtream: no tensor {name}"))?;
        let e = &model.tensors[idx];
        let cols = *e.shape.last().unwrap_or(&1);
        let rows = e.shape.iter().product::<usize>() / cols.max(1);
        if !matches!(e.dtype, TensorDtype::Bf16 | TensorDtype::F16 | TensorDtype::F32) {
            return Err(format!("voxtream: {name} is {:?}, need a float table", e.dtype));
        }
        Ok(Self { model: model.clone(), idx, rows, cols, dtype: e.dtype })
    }

    /// `out += scale · row r`.
    pub(crate) fn add_row(&self, r: usize, scale: f32, out: &mut [f32]) {
        let b = self.model.entry_bytes(&self.model.tensors[self.idx]);
        let c = self.cols;
        match self.dtype {
            TensorDtype::Bf16 => {
                for (i, o) in out[..c].iter_mut().enumerate() {
                    let p = (r * c + i) * 2;
                    *o += scale * bf16_to_f32(u16::from_le_bytes([b[p], b[p + 1]]));
                }
            }
            TensorDtype::F16 => {
                for (i, o) in out[..c].iter_mut().enumerate() {
                    let p = (r * c + i) * 2;
                    *o += scale * f16_to_f32(u16::from_le_bytes([b[p], b[p + 1]]));
                }
            }
            _ => {
                for (i, o) in out[..c].iter_mut().enumerate() {
                    let p = (r * c + i) * 4;
                    *o += scale * f32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]);
                }
            }
        }
    }

    pub(crate) fn row(&self, r: usize) -> Vec<f32> {
        let mut v = vec![0f32; self.cols];
        self.add_row(r, 1.0, &mut v);
        v
    }

    pub(crate) fn all(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.add_row(r, 1.0, &mut v[r * self.cols..]);
        }
        v
    }
}

/// A linear layer (no bias).
pub(crate) struct Lin(pub QTensor);

impl Lin {
    pub(crate) fn load(model: &Arc<CmfModel>, name: &str) -> Result<Self, String> {
        QTensor::from_model(model, name).map(Lin).map_err(|e| format!("voxtream: {e}"))
    }
    pub(crate) fn rows(&self) -> usize {
        self.0.rows()
    }
    /// `y[n][rows] = x[n][cols] · Wᵀ`.
    pub(crate) fn apply(&self, x: &[f32], n: usize, pool: Option<&Pool>) -> Vec<f32> {
        let mut y = vec![0f32; n * self.rows()];
        self.apply_into(x, n, &mut y, pool);
        y
    }
    /// Float activations always: the int8 activation split of the 8-bit
    /// kernels flips VoXtream's near-tie acoustic tokens (teacher-forced
    /// a1..a3 agreement 87 % -> 96 %, latent error 12.8 % -> 4.2 %).
    pub(crate) fn apply_into(&self, x: &[f32], n: usize, y: &mut [f32], pool: Option<&Pool>) {
        crate::qtensor::float_activations_scope(|| {
            let (c, r) = (self.0.cols(), self.rows());
            if n == 1 {
                self.0.matvec(&x[..c], &mut y[..r], pool);
            } else if n == 2 && pair_fused() {
                let (y1, y2) = y[..2 * r].split_at_mut(r);
                self.0.matvec2(&x[..c], &x[c..2 * c], y1, y2, pool);
            } else if let Some((q, rs, cf)) = self.0.q8_2f_codes().filter(|_| n >= 16 && host_gemm_on()) {
                // Prompt prefill, phoneme encoder, Mimi encoder: the f32
                // GEMM over dequantized weight panels (AVX2 6×16 kernel),
                // ~3× the batched float-activation dot on x86.
                crate::host_gemm::q8_gemm(q, rs, Some(cf), &x[..n * c], n, r, c, &mut y[..n * r], pool);
            } else {
                self.0.matmat(&x[..n * self.0.cols()], n, &mut y[..n * self.rows()], pool);
            }
        })
    }
}

/// Run `f(lo, hi)` over disjoint blocks of `0..n` on the pool; on this
/// thread alone when the job is small (`n · per_item` under 64k).
pub(crate) fn par_blocks(pool: Option<&Pool>, n: usize, per_item: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let th = pool.map_or(1, |p| p.n_workers() + 1);
    if th == 1 || n < 2 || n.saturating_mul(per_item) < 1 << 16 {
        f(0, n);
        return;
    }
    let per = n.div_ceil(4 * th).max(1);
    crate::host_gemm::run_tasks(pool, n.div_ceil(per), &|t| f(t * per, ((t + 1) * per).min(n)));
}

/// `f(row index, row)` on every `w`-wide row of `x`, over the pool.
pub(crate) fn par_rows(pool: Option<&Pool>, x: &mut [f32], w: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    let n = x.len() / w.max(1);
    let p = crate::pool::SendMutT::new(x.as_mut_ptr());
    par_blocks(pool, n, w, &|lo, hi| {
        for r in lo..hi {
            // SAFETY: rows lo..hi of x are this block's alone.
            let row = unsafe { std::slice::from_raw_parts_mut(p.at(r * w), w) };
            f(r, row);
        }
    });
}

/// `x[i] = f(x[i])` over the pool.
pub(crate) fn par_map(pool: Option<&Pool>, x: &mut [f32], f: &(dyn Fn(f32) -> f32 + Sync)) {
    let p = crate::pool::SendMutT::new(x.as_mut_ptr());
    par_blocks(pool, x.len(), 8, &|lo, hi| {
        // SAFETY: elements lo..hi of x are this block's alone.
        let s = unsafe { std::slice::from_raw_parts_mut(p.at(lo), hi - lo) };
        s.iter_mut().for_each(|v| *v = f(*v));
    });
}

/// `x[i] += y[i]` over the pool.
pub(crate) fn par_add(pool: Option<&Pool>, x: &mut [f32], y: &[f32]) {
    let p = crate::pool::SendMutT::new(x.as_mut_ptr());
    par_blocks(pool, x.len().min(y.len()), 2, &|lo, hi| {
        // SAFETY: elements lo..hi of x are this block's alone.
        let s = unsafe { std::slice::from_raw_parts_mut(p.at(lo), hi - lo) };
        s.iter_mut().zip(&y[lo..hi]).for_each(|(a, b)| *a += b);
    });
}

/// The guided pair (conditional + unconditional row) as two-input
/// matvecs: each weight row is read once for both rows and Q/K/V and
/// gate/up share a pool dispatch. `CMF_VX_PAIR=0` keeps the batched
/// `matmat` path (A/B switch).
fn pair_fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_VX_PAIR").map_or(true, |v| v != "0"))
}

/// Wide batches (n ≥ 16) of q8_2f weights through `host_gemm::q8_gemm`
/// on x86 (`CMF_VX_GEMM=0` keeps `matmat`).
fn host_gemm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(target_arch = "x86_64") && std::env::var("CMF_VX_GEMM").map_or(true, |v| v != "0"))
}

/// Frames a Mimi decoder call takes once the speech has started
/// (`CMF_VX_DECODE_CHUNK`, default 8; 1 decodes frame by frame).
fn decode_chunk() -> usize {
    std::env::var("CMF_VX_DECODE_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n >= 1).unwrap_or(8)
}

fn vec_f32(model: &Arc<CmfModel>, name: &str) -> Result<Vec<f32>, String> {
    Ok(Table::load(model, name)?.all())
}

/// torchtune RMSNorm, eps 1e-5, `x̂ · w` (`gemma`: `x̂ · (1 + w)`, eps 1e-6).
fn rms_norm(x: &[f32], w: &[f32], eps: f32, gemma: bool, out: &mut [f32]) {
    let n = w.len();
    for (xr, or) in x.chunks(n).zip(out.chunks_mut(n)) {
        let ms = xr.iter().map(|&v| v * v).sum::<f32>() / n as f32;
        let r = 1.0 / (ms + eps).sqrt();
        for ((o, &v), &g) in or.iter_mut().zip(xr).zip(w) {
            *o = if gemma { v * r * (1.0 + g) } else { v * r * g };
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

// ─────────────────────────── Llama stacks ───────────────────────────

struct Layer {
    wq: Lin,
    wk: Lin,
    wv: Lin,
    wo: Lin,
    w1: Lin,
    w2: Lin,
    w3: Lin,
    sa: Vec<f32>,
    mlp: Vec<f32>,
}

/// One torchtune llama3.2 decoder stack (no embeddings, no output head).
pub(crate) struct Stack {
    layers: Vec<Layer>,
    norm: Vec<f32>,
    heads: usize,
    kv: usize,
    hd: usize,
    /// RoPE angle per pair (llama3 scaling applied).
    theta: Vec<f32>,
}

/// Llama-3 scaled RoPE frequencies (scale 32, low 1, high 4, old ctx 8192).
fn llama3_theta(hd: usize, base: f64) -> Vec<f32> {
    (0..hd / 2)
        .map(|i| {
            let freq = (1.0 / (base as f32).powf((2 * i) as f32 / hd as f32)) as f64;
            let wavelen = 2.0 * std::f64::consts::PI / freq;
            let (lo, hi, scale) = (8192.0 / 1.0, 8192.0 / 4.0, 32.0);
            let t = if wavelen < hi {
                freq
            } else if wavelen > lo {
                freq / scale
            } else {
                let s = (8192.0 / wavelen - 1.0) / (4.0 - 1.0);
                (1.0 - s) * freq / scale + s * freq
            };
            t as f32
        })
        .collect()
}

/// Interleaved-pair rotation of `heads` vectors of `hd` at position `pos`.
fn rope(x: &mut [f32], heads: usize, hd: usize, pos: usize, theta: &[f32]) {
    for h in 0..heads {
        let v = &mut x[h * hd..(h + 1) * hd];
        for (i, &t) in theta.iter().enumerate() {
            let a = pos as f32 * t;
            let (s, c) = (a as f64).sin_cos();
            let (s, c) = (s as f32, c as f32);
            let (x0, x1) = (v[2 * i], v[2 * i + 1]);
            v[2 * i] = x0 * c - x1 * s;
            v[2 * i + 1] = x1 * c + x0 * s;
        }
    }
}

/// Keys and values of one layer for one batch row: `[kv][cap][hd]`.
#[derive(Clone)]
pub(crate) struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
    cap: usize,
}

impl Kv {
    fn new(kv: usize, cap: usize, hd: usize) -> Self {
        Self { k: vec![0f32; kv * cap * hd], v: vec![0f32; kv * cap * hd], cap }
    }
}

/// A stack's caches: `[layer][batch row]`, plus the slots written.
pub(crate) struct Cache {
    kv: Vec<Vec<Kv>>,
    pub len: usize,
}

impl Stack {
    fn load(model: &Arc<CmfModel>, prefix: &str, heads: usize, kv: usize) -> Result<Self, String> {
        let mut layers = Vec::new();
        for l in 0.. {
            let p = format!("{prefix}.layers.{l}");
            if model.tensor_index(&format!("{p}.attn.q_proj.weight")).is_none() {
                break;
            }
            layers.push(Layer {
                wq: Lin::load(model, &format!("{p}.attn.q_proj.weight"))?,
                wk: Lin::load(model, &format!("{p}.attn.k_proj.weight"))?,
                wv: Lin::load(model, &format!("{p}.attn.v_proj.weight"))?,
                wo: Lin::load(model, &format!("{p}.attn.output_proj.weight"))?,
                w1: Lin::load(model, &format!("{p}.mlp.w1.weight"))?,
                w2: Lin::load(model, &format!("{p}.mlp.w2.weight"))?,
                w3: Lin::load(model, &format!("{p}.mlp.w3.weight"))?,
                sa: vec_f32(model, &format!("{p}.sa_norm.scale"))?,
                mlp: vec_f32(model, &format!("{p}.mlp_norm.scale"))?,
            });
        }
        if layers.is_empty() {
            return Err(format!("voxtream: no layers under {prefix}"));
        }
        let hd = D / heads;
        Ok(Self { layers, norm: vec_f32(model, &format!("{prefix}.norm.scale"))?, heads, kv, hd, theta: llama3_theta(hd, 500000.0) })
    }

    pub(crate) fn cache(&self, batch: usize, cap: usize) -> Cache {
        Cache { kv: (0..self.layers.len()).map(|_| (0..batch).map(|_| Kv::new(self.kv, cap, self.hd)).collect()).collect(), len: 0 }
    }

    /// Run `s` new positions of `b` rows (`x` laid out `[b][s][D]`, updated
    /// in place to the final-normed output). Their keys go to slots
    /// `cache.len..cache.len + s` at RoPE positions `pos[..s]`; query `j`
    /// (slot `cache.len + j`) sees key slots `range(slot)` (inclusive), each
    /// with `bias(key slot, query slot)` added to its score.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &mut [f32],
        b: usize,
        s: usize,
        pos: &[usize],
        cache: &mut Cache,
        range: &(dyn Fn(usize) -> (usize, usize) + Sync),
        bias: Option<&(dyn Fn(usize, usize) -> f32 + Sync)>,
        pool: Option<&Pool>,
    ) {
        let n = b * s;
        let (h, kvh, hd) = (self.heads, self.kv, self.hd);
        let base = cache.len;
        assert!(base + s <= cache.kv[0][0].cap, "voxtream: cache full");
        let mut hbuf = vec![0f32; n * D];
        let mut att = vec![0f32; n * h * hd];
        let scale = 1.0 / (hd as f32).sqrt();
        for (li, layer) in self.layers.iter().enumerate() {
            rms_norm(x, &layer.sa, 1e-5, false, &mut hbuf);
            let (mut q, mut k, v) = if n == 2 && pair_fused() {
                // Decode step of the guided pair: Q, K and V of both rows
                // under one pool dispatch, each weight row read once.
                let (mut q, mut k, mut v) = (vec![0f32; 2 * h * hd], vec![0f32; 2 * kvh * hd], vec![0f32; 2 * kvh * hd]);
                {
                    let (q1, q2) = q.split_at_mut(h * hd);
                    let (k1, k2) = k.split_at_mut(kvh * hd);
                    let (v1, v2) = v.split_at_mut(kvh * hd);
                    crate::qtensor::float_activations_scope(|| {
                        QTensor::matvec2_many([&layer.wq.0, &layer.wk.0, &layer.wv.0], &hbuf[..D], &hbuf[D..], [q1, k1, v1], [q2, k2, v2], pool)
                    });
                }
                (q, k, v)
            } else {
                (layer.wq.apply(&hbuf, n, pool), layer.wk.apply(&hbuf, n, pool), layer.wv.apply(&hbuf, n, pool))
            };
            for bi in 0..b {
                for j in 0..s {
                    let r = bi * s + j;
                    rope(&mut q[r * h * hd..(r + 1) * h * hd], h, hd, pos[j], &self.theta);
                    rope(&mut k[r * kvh * hd..(r + 1) * kvh * hd], kvh, hd, pos[j], &self.theta);
                    let c = &mut cache.kv[li][bi];
                    for g in 0..kvh {
                        let dst = (g * c.cap + base + j) * hd;
                        c.k[dst..dst + hd].copy_from_slice(&k[(r * kvh + g) * hd..(r * kvh + g + 1) * hd]);
                        c.v[dst..dst + hd].copy_from_slice(&v[(r * kvh + g) * hd..(r * kvh + g + 1) * hd]);
                    }
                }
            }
            let caches = &cache.kv[li];
            let att_ptr = crate::pool::SendMutT::new(att.as_mut_ptr());
            let qref = &q;
            crate::host_gemm::run_tasks(pool, b * h * s, &|t| {
                let (bi, rem) = (t / (h * s), t % (h * s));
                let (hi, j) = (rem / s, rem % s);
                let g = hi / (h / kvh);
                let c = &caches[bi];
                let qv = &qref[((bi * s + j) * h + hi) * hd..][..hd];
                let slot = base + j;
                let (lo, hi_k) = range(slot);
                let mut sc = Vec::with_capacity(hi_k + 1 - lo);
                let mut mx = f32::NEG_INFINITY;
                for ks in lo..=hi_k {
                    let kv = &c.k[(g * c.cap + ks) * hd..][..hd];
                    let mut d = 0f32;
                    for (a, bb) in qv.iter().zip(kv) {
                        d += a * bb;
                    }
                    let mut v = d * scale;
                    if let Some(bf) = bias {
                        v += bf(ks, slot);
                    }
                    mx = mx.max(v);
                    sc.push(v);
                }
                let mut sum = 0f32;
                for v in sc.iter_mut() {
                    *v = (*v - mx).exp();
                    sum += *v;
                }
                let inv = 1.0 / sum;
                let out = unsafe { std::slice::from_raw_parts_mut(att_ptr.at(((bi * s + j) * h + hi) * hd), hd) };
                out.fill(0.0);
                for (ks, p) in (lo..=hi_k).zip(&sc) {
                    let vv = &c.v[(g * c.cap + ks) * hd..][..hd];
                    let w = p * inv;
                    for (o, a) in out.iter_mut().zip(vv) {
                        *o += w * a;
                    }
                }
            });
            let o = layer.wo.apply(&att, n, pool);
            for (xv, ov) in x.iter_mut().zip(&o) {
                *xv += ov;
            }
            rms_norm(x, &layer.mlp, 1e-5, false, &mut hbuf);
            let (mut g1, u) = if n == 2 && pair_fused() {
                let f = layer.w1.rows();
                let (mut g1, mut u) = (vec![0f32; 2 * f], vec![0f32; 2 * f]);
                {
                    let (g1a, g1b) = g1.split_at_mut(f);
                    let (ua, ub) = u.split_at_mut(f);
                    crate::qtensor::float_activations_scope(|| {
                        QTensor::matvec2_many([&layer.w1.0, &layer.w3.0], &hbuf[..D], &hbuf[D..], [g1a, ua], [g1b, ub], pool)
                    });
                }
                (g1, u)
            } else {
                (layer.w1.apply(&hbuf, n, pool), layer.w3.apply(&hbuf, n, pool))
            };
            for (a, bb) in g1.iter_mut().zip(&u) {
                *a = silu(*a) * bb;
            }
            let dn = layer.w2.apply(&g1, n, pool);
            for (xv, dv) in x.iter_mut().zip(&dn) {
                *xv += dv;
            }
        }
        cache.len = base + s;
        let raw = x.to_vec();
        rms_norm(&raw, &self.norm, 1e-5, false, x);
    }
}

// ─────────────────────────── the model ───────────────────────────

struct MogLayer {
    pre: Vec<f32>,
    gate: Lin,
    up: Lin,
    down: Lin,
    post: Vec<f32>,
}

pub struct VoxModel {
    pub cfg: VxConfig,
    phone: Stack,
    temp: Stack,
    dep: Stack,
    phone_emb: Table,
    attr_emb: Table,
    lang_emb: Table,
    audio_emb: Table,
    input_special: Table,
    codebooks: Table,
    sem_head: Lin,
    spk_proj: Lin,
    prefix_proj: Lin,
    temp_proj: Lin,
    input_proj: Lin,
    input_bias: Vec<f32>,
    step_emb: Vec<f32>,
    ar_head: Vec<Lin>,
    mog: Vec<MogLayer>,
    mog_norm: Vec<f32>,
    proj_logits: Lin,
    proj_mus: QTensor,
    proj_mu_res: Lin,
    proj_log_std: Vec<f32>,
    low_mat: QTensor,
    rank: usize,
}

/// One utterance's inputs.
pub struct Prompt {
    /// Mimi codes of the voice prompt, `[32][T]`.
    pub codes: Vec<Vec<u32>>,
    /// L2-normalized 192-d speaker embedding.
    pub speaker: Vec<f32>,
}

/// What a generated frame carries (for parity checks and the decoder).
#[derive(Clone, Debug)]
pub struct FrameOut {
    pub state: usize,
    pub tokens: [u32; 4],
    pub latent: Vec<f32>,
}

/// The caller's answer to a frame: whether its audio was audible (the
/// end-of-text hold waits for speech) and whether to stop the draw.
#[derive(Clone, Copy, Debug, Default)]
pub struct Step {
    pub audible: bool,
    pub stop: bool,
}

/// Choices forced from outside (parity checks against a reference run).
pub struct Forced {
    pub states: Vec<usize>,
    pub sem: Vec<u32>,
    /// Teacher forcing (parity): the reference's codebooks 1..3 and its
    /// acoustic latents replace this engine's as the next frame's input.
    pub acoustic: Vec<[u32; 3]>,
    pub latents: Vec<Vec<f32>>,
}

impl VoxModel {
    pub fn from_model(model: &Arc<CmfModel>) -> Result<Self, String> {
        let cfg = VxConfig::from_model(model)?;
        let mut mog = Vec::new();
        for i in 0..3 {
            let p = format!("vx.mog_head.mlp.{i}");
            mog.push(MogLayer {
                pre: vec_f32(model, &format!("{p}.pre_norm.weight"))?,
                gate: Lin::load(model, &format!("{p}.gate_proj.weight"))?,
                up: Lin::load(model, &format!("{p}.up_proj.weight"))?,
                down: Lin::load(model, &format!("{p}.down_proj.weight"))?,
                post: vec_f32(model, &format!("{p}.post_norm.weight"))?,
            });
        }
        let low_mat = QTensor::from_model(model, "vx.mog_head.low_mat").map_err(|e| format!("voxtream: {e}"))?;
        let rank = low_mat.cols();
        Ok(Self {
            phone: Stack::load(model, "vx.phone_former", 8, 2)?,
            temp: Stack::load(model, "vx.temp_former", 16, 4)?,
            dep: Stack::load(model, "vx.dep_former", 8, 2)?,
            phone_emb: Table::load(model, "vx.phone_embeddings.weight")?,
            attr_emb: Table::load(model, "vx.phone_attr_embeddings.weight")?,
            lang_emb: Table::load(model, "vx.lang_embeddings.weight")?,
            audio_emb: Table::load(model, "vx.audio_embeddings.weight")?,
            input_special: Table::load(model, "vx.mog_input_special.weight")?,
            codebooks: Table::load(model, "vx.mog_codebooks")?,
            sem_head: Lin::load(model, "vx.sem_head.weight")?,
            spk_proj: Lin::load(model, "vx.spk_emb_proj.weight")?,
            prefix_proj: Lin::load(model, "vx.mog_prefix_proj.weight")?,
            temp_proj: Lin::load(model, "vx.mog_temp_proj.weight")?,
            input_proj: Lin::load(model, "vx.mog_input_proj.weight")?,
            input_bias: vec_f32(model, "vx.mog_input_proj.bias")?,
            step_emb: vec_f32(model, "vx.mog_step_embedding")?,
            ar_head: (0..3).map(|l| Lin::load(model, &format!("vx.mog_ar_head.{l}"))).collect::<Result<_, _>>()?,
            mog,
            mog_norm: vec_f32(model, "vx.mog_head.mlp.3.weight")?,
            proj_logits: Lin::load(model, "vx.mog_head.proj_logits.weight")?,
            proj_mus: QTensor::from_model(model, "vx.mog_head.proj_mus.weight").map_err(|e| format!("voxtream: {e}"))?,
            proj_mu_res: Lin::load(model, "vx.mog_head.proj_mu_res.weight")?,
            proj_log_std: vec_f32(model, "vx.mog_head.proj_log_std.weight")?,
            low_mat,
            rank,
            cfg,
        })
    }

    /// The phoneme transformer over the whole sequence: rows `[L][7]` of the
    /// conditional row (the unconditional row masks every text row to UNK).
    /// `prompt_rows` = T + 1. Returns `[2][L][D]`.
    pub fn encode_phonemes(&self, rows: &[[u32; 7]], prompt_rows: usize, lang: usize, pool: Option<&Pool>) -> Vec<f32> {
        const OFF: [usize; 6] = [0, 4, 6, 11, 13, 31];
        let l = rows.len();
        let mut x = vec![0f32; 2 * l * D];
        for b in 0..2 {
            for (r, row) in rows.iter().enumerate() {
                let dst = &mut x[(b * l + r) * D..(b * l + r + 1) * D];
                let row = if b == 1 && r >= prompt_rows { [ROW_UNK, 0, 0, 0, 0, 0, 0] } else { *row };
                self.phone_emb.add_row(row[0] as usize, 1.0, dst);
                for k in 0..6 {
                    self.attr_emb.add_row(row[k + 1] as usize + OFF[k], 1.0, dst);
                }
                self.lang_emb.add_row(if b == 0 { lang } else { 0 }, 1.0, dst);
            }
        }
        let mut cache = self.phone.cache(2, l);
        let pos: Vec<usize> = (0..l).collect();
        let (win, la) = (self.cfg.phone_window, self.cfg.max_look_ahead);
        let range = move |q: usize| (q.saturating_sub(win - 1), (q + la).min(l - 1));
        // Keys of every row must exist before any query reads ahead: the
        // stack writes all of a layer's keys before its attention, so one
        // pass over all rows is exact.
        self.phone.forward(&mut x, 2, l, &pos, &mut cache, &range, None, pool);
        x
    }

    /// Speaker projection of both rows: `[2][D]`, the second all zero.
    pub fn speaker(&self, e: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let mut s = self.spk_proj.apply(e, 1, pool);
        s.resize(2 * D, 0.0);
        s
    }

    /// The temporal input of a prompt frame `a[32]` for batch row `b`.
    fn prompt_input(&self, a: &[u32; BOOKS], dst: &mut [f32], pool: Option<&Pool>) {
        for (c, &t) in a.iter().take(EMB_BOOKS).enumerate() {
            self.audio_emb.add_row(c * VA + t as usize, 1.0, dst);
        }
        let valid = a[EMB_BOOKS..].iter().all(|&t| t < UNK);
        if valid {
            let mut z = vec![0f32; LATENT];
            for (c, &t) in a.iter().enumerate().skip(EMB_BOOKS) {
                self.codebooks.add_row((c - 1) * 2048 + (t.min(2047)) as usize, 1.0, &mut z);
            }
            let p = self.input_proj.apply(&z, 1, pool);
            for ((d, pv), bv) in dst.iter_mut().zip(&p).zip(&self.input_bias) {
                *d += pv + bv;
            }
        } else {
            let m = a[EMB_BOOKS..].iter().copied().max().unwrap_or(PAD);
            self.input_special.add_row(m.saturating_sub(UNK) as usize, 1.0, dst);
        }
    }

    /// Generate one utterance. `rows` = BOS, PROMPT×T, text rows, EOS.
    /// `on_frame(index, frame)` receives every frame in order (the first
    /// one carries no audio of its own: Mimi decodes frame k's latent with
    /// frame k − 1's semantic code).
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        prompt: &Prompt,
        rows: &[[u32; 7]],
        lang: usize,
        rng: &mut SplitMix64,
        rate: Option<f32>,
        forced: Option<&Forced>,
        pool: Option<&Pool>,
        on_frame: &mut dyn FnMut(usize, &FrameOut) -> Step,
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let t = prompt.codes.first().map_or(0, |c| c.len());
        if prompt.codes.len() != BOOKS || t == 0 {
            return Err("voxtream: the prompt needs 32 codebooks of at least one frame".into());
        }
        let p = t + 1;
        let l = rows.len();
        let eos_row = l - 1;
        let t_enc = std::time::Instant::now();
        let phone = self.encode_phonemes(rows, p, lang, pool);
        let spk = self.speaker(&prompt.speaker, pool);
        // Debug: CMF_VX_DUMP=dir writes the phoneme rows (row 0) and the first
        // twelve semantic logits (both rows) as little-endian f32.
        let dump = std::env::var("CMF_VX_DUMP").ok().map(std::path::PathBuf::from);
        let dump_f32 = |name: &str, v: &[f32], append: bool| {
            if let Some(d) = &dump {
                use std::io::Write;
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                let mut f = std::fs::OpenOptions::new().create(true).write(true).append(append).truncate(!append).open(d.join(name)).expect("dump");
                f.write_all(&bytes).expect("dump");
            }
        };
        dump_f32("phone.f32", &phone[..l * D], false);
        dump_f32("logits.f32", &[], false);

        // Delayed prompt frames [P][32], both rows.
        let mut delayed = vec![[PAD; BOOKS]; p];
        for j in 1..p {
            delayed[j][0] = prompt.codes[0][j - 1];
        }
        for j in 2..p {
            for c in 1..BOOKS {
                delayed[j][c] = prompt.codes[c][j - 2];
            }
        }
        let mut xp = vec![0f32; 2 * p * D];
        for b in 0..2 {
            for j in 0..p {
                let dst = &mut xp[(b * p + j) * D..(b * p + j + 1) * D];
                let e = &phone[(b * l + j) * D..(b * l + j + 1) * D];
                for (d, v) in dst.iter_mut().zip(e) {
                    *d = 2.0 * v;
                }
                let mut a = delayed[j];
                if b == 1 {
                    for v in a.iter_mut() {
                        if *v != PAD {
                            *v = UNK;
                        }
                    }
                }
                self.prompt_input(&a, dst, pool);
            }
        }

        // CMF_VX_PROF=1: seconds per stage, printed at the end.
        let prof_on = std::env::var("CMF_VX_PROF").is_ok_and(|v| v == "1");
        let mut prof = [0f64; 6]; // temporal, semantic, depth, mog, other, prefill
        let mut restarts = 0usize;
        let enc_s = t_enc.elapsed().as_secs_f64();
        let mut tick = std::time::Instant::now();
        let mut lap = |slot: usize, prof: &mut [f64; 6]| {
            if prof_on {
                let now = std::time::Instant::now();
                prof[slot] += (now - tick).as_secs_f64();
                tick = now;
            }
        };
        // Temporal stack with the sink rules.
        let win = cfg.audio_window;
        let tail_limit = (win / cfg.tail_divisor).min(win.saturating_sub(p + 1));
        let mut tcache = self.temp.cache(2, win + 1);
        let mut tail: std::collections::VecDeque<Vec<f32>> = Default::default();
        let mut offset = 0usize;
        let (bias_v, bias_start) = (cfg.prompt_bias, cfg.prompt_bias_start);
        // Prefill the prompt.
        let mut x = xp.clone();
        {
            let pos: Vec<usize> = (0..p).collect();
            let range = |q: usize| (0, q);
            self.temp.forward(&mut x, 2, p, &pos, &mut tcache, &range, None, pool);
        }
        let mut last_h = vec![0f32; 2 * D];
        for b in 0..2 {
            last_h[b * D..(b + 1) * D].copy_from_slice(&x[(b * p + p - 1) * D..(b * p + p) * D]);
        }

        // Loop state.
        let mut pointer = p - 1;
        let mut counter: std::collections::HashMap<(usize, usize), usize> = Default::default();
        let mut eos_idx = usize::MAX;
        let mut kicks = 0usize;
        let mut anchor: isize = -1;
        let mut restarted: std::collections::HashSet<isize> = Default::default();
        let mut restart_pending = false;
        let mut onset: Option<usize> = None;
        let mut cur_cnt = [1f32; STATES];
        let mut history: std::collections::VecDeque<usize> = Default::default();
        let rate_cfg = rate.map(|r| self.rate_settings(r));
        let mut latent_input: Vec<f32> = Vec::new();
        let mut global = p; // global position of the next temporal input
        let mut frame_rows = [p - 1, p - 1];
        let mut prev_tokens = [0u32; 4];
        lap(5, &mut prof);
        for idx in 0..cfg.max_frames {
            lap(4, &mut prof);
            if idx > 0 {
                // The next temporal input: phoneme rows + the previous frame.
                let mut xin = vec![0f32; 2 * D];
                for b in 0..2 {
                    let dst = &mut xin[b * D..(b + 1) * D];
                    for &r in &frame_rows {
                        let e = &phone[(b * l + r) * D..(b * l + r + 1) * D];
                        for (d, v) in dst.iter_mut().zip(e) {
                            *d += v;
                        }
                    }
                    for (c, &tok) in prev_tokens.iter().enumerate() {
                        self.audio_emb.add_row(c * VA + tok as usize, 1.0, dst);
                    }
                    for (d, v) in dst.iter_mut().zip(&latent_input) {
                        *d += v;
                    }
                }
                // Sink attention: rebuild when the local window is full.
                let local = global - offset;
                if local >= win || restart_pending {
                    restart_pending = false;
                    while tail.len() > tail_limit {
                        tail.pop_front();
                    }
                    let s = p + tail.len();
                    let mut xr = vec![0f32; 2 * s * D];
                    for b in 0..2 {
                        xr[b * s * D..(b * s + p) * D].copy_from_slice(&xp[b * p * D..(b + 1) * p * D]);
                        for (i, tv) in tail.iter().enumerate() {
                            xr[(b * s + p + i) * D..(b * s + p + i + 1) * D].copy_from_slice(&tv[b * D..(b + 1) * D]);
                        }
                    }
                    tcache.len = 0;
                    offset = global - s;
                    let pos: Vec<usize> = (0..s).collect();
                    let range = |q: usize| (0, q);
                    let off = offset;
                    let bias = move |k: usize, q: usize| if k < p && (q + off).saturating_sub(p) >= bias_start { bias_v } else { 0.0 };
                    lap(0, &mut prof);
                    self.temp.forward(&mut xr, 2, s, &pos, &mut tcache, &range, Some(&bias), pool);
                    lap(5, &mut prof);
                    restarts += 1;
                }
                let local = global - offset;
                let mut xs = xin.clone();
                let off = offset;
                let range = |q: usize| (0, q);
                let bias = move |k: usize, q: usize| if k < p && (q + off).saturating_sub(p) >= bias_start { bias_v } else { 0.0 };
                self.temp.forward(&mut xs, 2, 1, &[local], &mut tcache, &range, Some(&bias), pool);
                tail.push_back(xin);
                while tail.len() > tail_limit {
                    tail.pop_front();
                }
                last_h.copy_from_slice(&xs);
                global += 1;
            }

            // Semantic head, guidance, state and code.
            lap(0, &mut prof);
            let logits = self.sem_head.apply(&last_h, 2, pool);
            if idx < 12 {
                dump_f32("logits.f32", &logits, true);
            }
            let (lc, lu) = logits.split_at(STATES * VA);
            let gamma = rate_cfg.as_ref().map_or(cfg.cfg_gamma, |r| r.2);
            let mut state_logit = [0f32; STATES];
            for (s, sl) in state_logit.iter_mut().enumerate() {
                let row = &lc[s * VA..(s + 1) * VA];
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                *sl = m + row.iter().map(|&v| ((v - m) as f64).exp()).sum::<f64>().ln() as f32;
            }
            if let Some((target, w, _)) = rate_cfg.as_ref() {
                let ts: f32 = target.iter().sum();
                let cs: f32 = cur_cnt.iter().sum();
                for s in 0..STATES {
                    state_logit[s] += w * (target[s] / ts).ln() - w * (cur_cnt[s] / cs).ln();
                }
            }
            let state = match forced.and_then(|f| f.states.get(idx)) {
                Some(&s) => s,
                None => sample_top_p(&state_logit, cfg.temperature, cfg.top_p, rng),
            };
            let tok_logits: Vec<f32> = (0..VA).map(|c| gamma * lc[state * VA + c] + (1.0 - gamma) * lu[state * VA + c]).collect();
            let c0 = match forced.and_then(|f| f.sem.get(idx)) {
                Some(&c) => c,
                None => sample_top_k(&tok_logits, cfg.temperature, cfg.top_k, rng) as u32,
            };
            cur_cnt[state] += 1.0;
            history.push_back(state);
            if history.len() > 25 {
                let o = history.pop_front().unwrap();
                cur_cnt[o] -= 1.0;
            }

            lap(1, &mut prof);
            // Depth transformer: codebooks 1..3, greedy under guidance.
            let mut u = last_h.clone();
            for (uv, sv) in u.iter_mut().zip(&spk) {
                *uv += sv;
            }
            let mut dcache = self.dep.cache(2, 4);
            let mut dx = vec![0f32; 2 * 2 * D];
            for b in 0..2 {
                dx[(b * 2) * D..(b * 2 + 1) * D].copy_from_slice(&u[b * D..(b + 1) * D]);
                self.audio_emb.add_row(c0 as usize, 1.0, &mut dx[(b * 2 + 1) * D..(b * 2 + 2) * D]);
            }
            let causal = |q: usize| (0, q);
            self.dep.forward(&mut dx, 2, 2, &[0, 1], &mut dcache, &causal, None, pool);
            let mut h = vec![0f32; 2 * D];
            for b in 0..2 {
                h[b * D..(b + 1) * D].copy_from_slice(&dx[(b * 2 + 1) * D..(b * 2 + 2) * D]);
            }
            let mut prefix = vec![0f32; LATENT];
            let mut ac = [0u32; 3];
            for lvl in 0..3 {
                let lg = self.ar_head[lvl].apply(&h, 2, pool);
                let (c, un) = lg.split_at(2048);
                let mut best = (f32::NEG_INFINITY, 0usize);
                for i in 0..2048 {
                    let g = cfg.cfg_ac_gamma * c[i] + (1.0 - cfg.cfg_ac_gamma) * un[i];
                    if g > best.0 {
                        best = (g, i);
                    }
                }
                ac[lvl] = best.1 as u32;
                self.codebooks.add_row(lvl * 2048 + best.1, 1.0, &mut prefix);
                if lvl < 2 {
                    let mut ex = vec![0f32; 2 * D];
                    for b in 0..2 {
                        self.audio_emb.add_row((lvl + 1) * VA + best.1, 1.0, &mut ex[b * D..(b + 1) * D]);
                    }
                    self.dep.forward(&mut ex, 2, 1, &[lvl + 2], &mut dcache, &causal, None, pool);
                    h = ex;
                }
            }

            lap(2, &mut prof);
            // MoG head: codebooks 4..31 as one latent.
            let tp = self.temp_proj.apply(&u, 2, pool);
            let pp = self.prefix_proj.apply(&prefix, 1, pool);
            let mut mx = h.clone();
            for b in 0..2 {
                for i in 0..D {
                    mx[b * D + i] += self.step_emb[i] + tp[b * D + i] + pp[i];
                }
            }
            let f = self.mog_mlp(&mx, 2, pool);
            let fg: Vec<f32> = (0..D).map(|i| f[D + i] + cfg.mog_cfg_gamma * (f[i] - f[D + i])).collect();
            let comp = self.proj_logits.apply(&fg, 1, pool);
            let k = comp.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0;
            let ls = self.proj_log_std.iter().zip(&fg).map(|(a, b)| a * b).sum::<f32>().max(-4.0);
            let mut pk = vec![0f32; self.rank];
            let mut scratch = vec![0f32; D];
            for (r, pv) in pk.iter_mut().enumerate() {
                *pv = self.proj_mus.row_dot(k * self.rank + r, &fg, &mut scratch);
            }
            let res = self.proj_mu_res.apply(&fg, 1, pool);
            let mut z = vec![0f32; LATENT];
            let mut sr = vec![0f32; self.rank];
            let e = ls.exp();
            for (i, zv) in z.iter_mut().enumerate() {
                *zv = e * self.low_mat.row_dot(k * LATENT + i, &pk, &mut sr) + res[i];
            }
            let mut li = self.input_proj.apply(&z, 1, pool);
            for (a, b) in li.iter_mut().zip(&self.input_bias) {
                *a += b;
            }
            latent_input = li;
            let latent: Vec<f32> = prefix.iter().zip(&z).map(|(a, b)| a + b).collect();
            lap(3, &mut prof);
            let frame = FrameOut { state, tokens: [c0, ac[0], ac[1], ac[2]], latent };
            prev_tokens = frame.tokens;
            if let Some(f) = forced {
                if let (Some(a), Some(lat)) = (f.acoustic.get(idx), f.latents.get(idx)) {
                    prev_tokens = [c0, a[0], a[1], a[2]];
                    let mut zr = lat.clone();
                    for (lvl, &t) in a.iter().enumerate() {
                        self.codebooks.add_row(lvl * 2048 + t as usize, -1.0, &mut zr);
                    }
                    let mut li = self.input_proj.apply(&zr, 1, pool);
                    for (x, b) in li.iter_mut().zip(&self.input_bias) {
                        *x += b;
                    }
                    latent_input = li;
                }
            }
            let step = on_frame(idx, &frame);
            if idx >= 1 && onset.is_none() && step.audible {
                onset = Some(idx);
            }
            let eos_reached = eos_idx <= idx;
            if !eos_reached {
                // Pointer update.
                let (shift, nrows) = cfg.index_map[state];
                let mut start = pointer + shift;
                let mut key = (start, start + nrows);
                let mut kicked = false;
                if let Some(&rep) = counter.get(&key) {
                    if start + 1 >= eos_row && rep >= cfg.final_hold && onset.is_some_and(|o| idx - o >= cfg.final_hold) {
                        start += 1;
                        key = (start, start + nrows);
                    } else if rep > cfg.frame_repeat {
                        start += 1;
                        key = (start, start + nrows);
                        kicked = true;
                    }
                }
                if kicked {
                    kicks += 1;
                    if kicks == 1 {
                        anchor = pointer as isize;
                    }
                } else if shift > 0 {
                    kicks = 0;
                    anchor = -1;
                }
                let rows_next: [usize; 2] = if start >= eos_row {
                    eos_idx = idx;
                    [eos_row, eos_row]
                } else {
                    let a = start.min(eos_row);
                    let b2 = if nrows > 1 { (start + 1).min(eos_row) } else { a };
                    [a, b2]
                };
                pointer = rows_next[1];
                *counter.entry(key).or_insert(0) += 1;
                frame_rows = rows_next;
                // Stall restart.
                if cfg.stall_kicks > 0 && kicks >= cfg.stall_kicks && !restarted.contains(&anchor) && eos_idx > idx {
                    restarted.insert(anchor);
                    let a = anchor.max(0) as usize;
                    pointer = a;
                    frame_rows = [a, a];
                    counter.retain(|k, _| k.0 < a);
                    kicks = 0;
                    anchor = -1;
                    restart_pending = true;
                    tail.clear();
                }
            }
            if step.stop || eos_reached {
                break;
            }
        }
        lap(4, &mut prof);
        if prof_on {
            eprintln!(
                "vx prof: phonemes+inputs {:.3} s · prefill {:.3} ({} restarts) · temporal {:.3} · semantic {:.3} · depth {:.3} · mog {:.3} · other (callback, pointer) {:.3}",
                enc_s, prof[5], restarts, prof[0], prof[1], prof[2], prof[3], prof[4]
            );
        }
        Ok(())
    }

    fn mog_mlp(&self, x: &[f32], n: usize, pool: Option<&Pool>) -> Vec<f32> {
        let mut x = x.to_vec();
        let mut hb = vec![0f32; n * D];
        for l in &self.mog {
            rms_norm(&x, &l.pre, 1e-6, true, &mut hb);
            let mut g = l.gate.apply(&hb, n, pool);
            let u = l.up.apply(&hb, n, pool);
            for (a, b) in g.iter_mut().zip(&u) {
                *a = gelu_tanh(*a) * b;
            }
            let d = l.down.apply(&g, n, pool);
            let mut pn = vec![0f32; n * D];
            rms_norm(&d, &l.post, 1e-6, true, &mut pn);
            for (a, b) in x.iter_mut().zip(&pn) {
                *a += b;
            }
        }
        let mut out = vec![0f32; n * D];
        rms_norm(&x, &self.mog_norm, 1e-6, true, &mut out);
        out
    }

    /// Speaking-rate guidance for `r` syllables a second: (target, weight, gamma).
    fn rate_settings(&self, r: f32) -> ([f32; STATES], f32, f32) {
        let t = &self.cfg.rates;
        if t.is_empty() {
            return ([1.0; STATES], 0.0, self.cfg.cfg_gamma);
        }
        let pick = |e: &(f32, [f32; STATES], f32, f32)| (e.1, e.2, e.3);
        if r <= t[0].0 {
            return pick(&t[0]);
        }
        if r >= t[t.len() - 1].0 {
            return pick(&t[t.len() - 1]);
        }
        let hi = t.iter().position(|e| e.0 > r).unwrap();
        let (a, b) = (&t[hi - 1], &t[hi]);
        let al = (r - a.0) / (b.0 - a.0);
        let (sa, sb): (f32, f32) = (a.1.iter().sum(), b.1.iter().sum());
        let total = sa + al * (sb - sa);
        let mut d = [0f32; STATES];
        for s in 0..STATES {
            let pa = a.1[s] / sa;
            let pb = b.1[s] / sb;
            d[s] = (total * (pa + al * (pb - pa))).round_ties_even().max(1.0);
        }
        (d, a.2 + al * (b.2 - a.2), a.3 + al * (b.3 - a.3))
    }
}

/// softmax(x / temp) → keep the smallest top set whose mass reaches `p` → draw.
fn sample_top_p(x: &[f32], temp: f32, p: f32, rng: &mut SplitMix64) -> usize {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut pr: Vec<(usize, f64)> = x.iter().enumerate().map(|(i, &v)| (i, (((v - m) / temp) as f64).exp())).collect();
    let s: f64 = pr.iter().map(|e| e.1).sum();
    pr.iter_mut().for_each(|e| e.1 /= s);
    pr.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut cum = 0f64;
    let mut keep = Vec::new();
    for e in pr {
        if cum > p as f64 {
            break;
        }
        cum += e.1;
        keep.push(e);
    }
    draw(&keep, rng)
}

/// softmax(x / temp) over the `k` largest → draw.
fn sample_top_k(x: &[f32], temp: f32, k: usize, rng: &mut SplitMix64) -> usize {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|a, b| x[*b].total_cmp(&x[*a]));
    idx.truncate(k.max(1));
    let m = x[idx[0]];
    let keep: Vec<(usize, f64)> = idx.iter().map(|&i| (i, (((x[i] - m) / temp) as f64).exp())).collect();
    draw(&keep, rng)
}

fn draw(w: &[(usize, f64)], rng: &mut SplitMix64) -> usize {
    let total: f64 = w.iter().map(|e| e.1).sum();
    let mut u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * total;
    for e in w {
        if u < e.1 {
            return e.0;
        }
        u -= e.1;
    }
    w.last().map_or(0, |e| e.0)
}

// ─────────────────────────── whole utterances ───────────────────────────

/// Loudness of mono audio by ITU-R BS.1770 (K-weighting, 400 ms blocks,
/// 75 % overlap, absolute and relative gates), as voxtream's
/// `measure_loudness` computes it; `None` when too short or silent.
pub fn loudness(x: &[f32], sr: u32) -> Option<f64> {
    let sr_f = sr as f64;
    if x.len() < (0.4 * sr_f) as usize {
        return None;
    }
    let biquad = |g: f64, q: f64, fc: f64, shelf: bool| -> ([f64; 3], [f64; 3]) {
        let a = 10f64.powf(g / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * (fc / sr_f);
        let alpha = w0.sin() / (2.0 * q);
        let c = w0.cos();
        let (b, a_) = if shelf {
            let sa = 2.0 * a.sqrt() * alpha;
            (
                [a * ((a + 1.0) + (a - 1.0) * c + sa), -2.0 * a * ((a - 1.0) + (a + 1.0) * c), a * ((a + 1.0) + (a - 1.0) * c - sa)],
                [(a + 1.0) - (a - 1.0) * c + sa, 2.0 * ((a - 1.0) - (a + 1.0) * c), (a + 1.0) - (a - 1.0) * c - sa],
            )
        } else {
            ([(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0], [1.0 + alpha, -2.0 * c, 1.0 - alpha])
        };
        let a0 = a_[0];
        ([b[0] / a0, b[1] / a0, b[2] / a0], [1.0, a_[1] / a0, a_[2] / a0])
    };
    let mut y: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    for (b, a) in [biquad(4.0, 1.0 / 2f64.sqrt(), 1500.0, true), biquad(0.0, 0.5, 38.0, false)] {
        let (mut z1, mut z2) = (0f64, 0f64);
        for v in y.iter_mut() {
            let o = b[0] * *v + z1;
            z1 = b[1] * *v - a[1] * o + z2;
            z2 = b[2] * *v - a[2] * o;
            *v = o;
        }
    }
    let mut e = vec![0f64; y.len() + 1];
    for (i, v) in y.iter().enumerate() {
        e[i + 1] = e[i] + v * v;
    }
    let count = ((x.len() as f64 / sr_f - 0.4) / (0.4 * 0.25)).round_ties_even() as i64 + 1;
    if count < 1 {
        return None;
    }
    let mut power = Vec::new();
    for b in 0..count as usize {
        let lo = (0.4 * (b as f64 * 0.25) * sr_f) as usize;
        let hi = ((0.4 * (b as f64 * 0.25 + 1.0) * sr_f) as usize).min(x.len());
        power.push((e[hi] - e[lo.min(hi)]) / (0.4 * sr_f));
    }
    let lk = |p: f64| -0.691 + 10.0 * p.log10();
    let kept: Vec<f64> = power.iter().copied().filter(|&p| lk(p) >= -70.0).collect();
    if kept.is_empty() {
        return None;
    }
    let thr = lk(kept.iter().sum::<f64>() / kept.len() as f64) - 10.0;
    let kept: Vec<f64> = power.iter().copied().filter(|&p| lk(p) > thr && lk(p) > -70.0).collect();
    if kept.is_empty() {
        return None;
    }
    let l = lk(kept.iter().sum::<f64>() / kept.len() as f64);
    l.is_finite().then_some(l)
}

/// Whether a frame is louder than −50 dBFS (voxtream's `frame_has_speech`).
pub fn frame_has_speech(x: &[f32]) -> bool {
    if x.is_empty() {
        return false;
    }
    let p = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
    10.0 * (p + 1e-12).log10() > -50.0
}

/// The three networks of a package and their settings.
pub struct Voxtream {
    pub model: VoxModel,
    pub mimi: crate::voxtream_mimi::Mimi,
    pub spk: crate::voxtream_spk::Redim,
    pub pool: Option<Arc<Pool>>,
}

/// Seconds spent in each part of an utterance.
#[derive(Clone, Debug, Default)]
pub struct Timing {
    pub prompt: f64,
    pub phonemes: f64,
    pub frames: f64,
    pub decode: f64,
    pub frames_n: usize,
    pub draws: usize,
}

impl Voxtream {
    pub fn from_model(model: &Arc<CmfModel>, pool: Option<Arc<Pool>>) -> Result<Self, String> {
        let m = VoxModel::from_model(model)?;
        let mimi = crate::voxtream_mimi::Mimi::from_model(model, m.cfg.latent_scale)?;
        let spk = crate::voxtream_spk::Redim::from_model(model)?;
        Ok(Self { model: m, mimi, spk, pool })
    }

    /// Codes and speaker embedding of a voice prompt (mono audio at `sr`):
    /// loudness-normalized, at most `max_prompt_sec` long.
    pub fn prompt(&self, wav: &[f32], sr: u32) -> Result<Prompt, String> {
        let cfg = &self.model.cfg;
        let pool = self.pool.as_deref();
        let mut x = wav.to_vec();
        if let Some(target) = cfg.loudness_lufs
            && let Some(l) = loudness(&x, sr)
        {
            let g = 10f64.powf((target - l) / 20.0) as f32;
            x.iter_mut().for_each(|v| *v *= g);
            let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            if peak > 1.0 {
                x.iter_mut().for_each(|v| *v /= peak);
            }
        }
        if (x.len() as f32) < sr as f32 * cfg.min_prompt_sec {
            return Err(format!("voxtream: the voice prompt is shorter than {} s", cfg.min_prompt_sec));
        }
        x.truncate((sr as f32 * cfg.max_prompt_sec) as usize);
        let t0 = std::time::Instant::now();
        let w24 = crate::mimo_audio::resample_sinc(&x, sr, SAMPLE_RATE);
        let codes = self.mimi.encode(&w24, pool);
        let t1 = std::time::Instant::now();
        let w16 = crate::mimo_audio::resample_sinc(&x, sr, 16_000);
        let mut e = self.spk.embed(&w16, pool);
        if std::env::var("CMF_VX_PROF").is_ok_and(|v| v == "1") {
            eprintln!("vx prof: prompt mimi encode {:.3} s · speaker {:.3}", (t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
        }
        let n = e.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        e.iter_mut().for_each(|v| *v /= n);
        Ok(Prompt { codes, speaker: e })
    }

    /// Speak `text_rows` (text phoneme rows, no prompt rows, no EOS) in the
    /// prompt's voice: the draw-and-retry of voxtream's `generate_stream`
    /// (a draw that stays silent for its first 13 frames is drawn again with
    /// another seed, up to 3 times; the output starts at most one silent
    /// frame before the speech).
    pub fn speak(
        &self,
        prompt: &Prompt,
        text_rows: &[[u32; 7]],
        lang: usize,
        seed: u64,
        rate: Option<f32>,
        timing: &mut Timing,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.model.cfg;
        let t = prompt.codes.first().map_or(0, |c| c.len());
        let mut rows = Vec::with_capacity(t + 2 + text_rows.len());
        rows.push([ROW_BOS, 0, 0, 0, 0, 0, 0]);
        rows.extend(std::iter::repeat_n([ROW_PROMPT, 0, 0, 0, 0, 0, 0], t));
        let budget = cfg.max_phone_tokens.saturating_sub(t + 2);
        rows.extend(text_rows.iter().take(budget));
        rows.push([ROW_EOS, 0, 0, 0, 0, 0, 0]);
        let attempts = cfg.retry_attempts;
        for attempt in 0..=attempts {
            let fallback = attempt == attempts;
            let s = if attempt == 0 || fallback { seed } else { seed.wrapping_add(1_000_003u64.wrapping_mul(attempt as u64)) };
            let mut rng = SplitMix64::new(s);
            let (out, started) = self.draw(prompt, &rows, lang, &mut rng, rate, None, !fallback, timing)?;
            timing.draws += 1;
            if started || fallback {
                return Ok(out);
            }
        }
        unreachable!()
    }

    /// One draw, decoded frame by frame. With `trim`, the silence before
    /// the speech is cut to one frame and a draw that stays silent past
    /// `retry_frames` is abandoned (returns `started = false`).
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        prompt: &Prompt,
        rows: &[[u32; 7]],
        lang: usize,
        rng: &mut SplitMix64,
        rate: Option<f32>,
        forced: Option<&Forced>,
        trim: bool,
        timing: &mut Timing,
    ) -> Result<(Vec<f32>, bool), String> {
        let pool = self.pool.as_deref();
        // Once the speech has started (its onset is known to the
        // generator), frames are decoded `chunk` at a time: the codec reads
        // its weights once per call, and a call of several frames computes
        // what the same frames one by one would (causal states, the same
        // attention window per position).
        let chunk = decode_chunk();
        let mut dec = self.mimi.decoder(chunk);
        let mut sem_prev = 0u32;
        let mut out = Vec::new();
        let mut held: Vec<Vec<f32>> = Vec::new();
        let mut started = !trim;
        let mut heard = false;
        let mut pending: Vec<(u32, Vec<f32>)> = Vec::new();
        let mut failed = false;
        let limit = self.model.cfg.retry_frames;
        let t0 = std::time::Instant::now();
        let mut dec_s = 0f64;
        self.model.generate(prompt, rows, lang, rng, rate, forced, pool, &mut |idx, f| {
            timing.frames_n += 1;
            if idx == 0 {
                sem_prev = f.tokens[0];
                return Step::default();
            }
            let item = (sem_prev, f.latent.clone());
            sem_prev = f.tokens[0];
            if heard && started {
                pending.push(item);
                if pending.len() >= chunk {
                    let td = std::time::Instant::now();
                    out.extend(self.mimi.decode(&mut dec, &pending, pool));
                    dec_s += td.elapsed().as_secs_f64();
                    pending.clear();
                }
                return Step { audible: true, stop: false };
            }
            let td = std::time::Instant::now();
            let audio = self.mimi.decode(&mut dec, &[item], pool);
            dec_s += td.elapsed().as_secs_f64();
            let audible = frame_has_speech(&audio);
            heard |= audible;
            if started {
                out.extend_from_slice(&audio);
            } else if audible {
                started = true;
                if let Some(h) = held.last() {
                    out.extend_from_slice(h);
                }
                out.extend_from_slice(&audio);
            } else if held.len() < limit {
                held.push(audio);
            } else {
                failed = true;
                return Step { audible, stop: true };
            }
            Step { audible, stop: false }
        })?;
        if !pending.is_empty() {
            let td = std::time::Instant::now();
            out.extend(self.mimi.decode(&mut dec, &pending, pool));
            dec_s += td.elapsed().as_secs_f64();
        }
        timing.decode += dec_s;
        timing.frames += t0.elapsed().as_secs_f64() - dec_s;
        Ok((out, started && !failed))
    }
}
