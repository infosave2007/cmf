//! Hy4-flash (`hy_v4_flash`) text runtime.
//!
//! Transcribed from the reference `modeling_hy_v4_flash.py`
//! (transformers PR #50903), not inferred from tensor names. The stack:
//!
//! * four residual streams with identity hyper-connections (iHC): each
//!   sub-layer folds the streams with `pre = σ(·) + eps` and returns its
//!   output to every stream with `post = 2·σ(·) + eps`; the streams are never
//!   mixed (no Sinkhorn matrix);
//! * gated MLA (q through a 1024 rank, a 512 latent, 192+64 wide heads, V 256)
//!   with learned sinks and a sandwich norm on the O projection; 30 sliding
//!   layers (64 heads, a 512-position window, RoPE base 1e4) and 12 sparse
//!   ones (32 heads, base 1e7) that attend to everything up to 2048 positions
//!   and past that to the 2048 their compressed indexer recalls (groups of 4);
//! * a dense first FFN, then 41 latent MoE blocks: the router and the shared
//!   expert read the 3072-wide token, the 16-of-512 routed experts a
//!   1536-wide projection of it, their sum projected back; a norm closes the
//!   block;
//! * Engram memory before the attention of layers 1, 11, 21 and 31: bigram
//!   and trigram hashes index a 165M-row table, the rows gate into every
//!   stream.
//!
//! The converter (`cortiq-cli/src/hy4pack.rs`) stores the rotary rows
//! half-split, MLA heads rope first, and the Engram rows already through the
//! model's fp8 round trip.

use crate::glm_loop::{Media, place_of};
use crate::loader::{Overlay, load_f32, load_matrix};
use crate::pool::Pool;
use crate::qtensor::QTensor;
use cortiq_core::{CmfError, CmfModel, ModelArch, NormStyle};
use std::sync::Arc;

pub const ARCH_NAME: &str = "hy_v4_flash";

/// The nn.RMSNorm epsilon of the Engram block. `eps=None` there, and torch's
/// fused RMSNorm then takes the epsilon of its accumulation type (f32) even
/// for bf16 activations — not `finfo(bfloat16).eps`. It matters: the streams
/// the gate's query norms have an RMS near 0.03, so 2^-7 would shrink every
/// query (and with it the gate) about threefold.
const ENGRAM_EPS: f64 = f32::EPSILON as f64;

fn err(s: impl Into<String>) -> CmfError {
    CmfError::Parse(format!("hy_v4_flash: {}", s.into()))
}

/// `CMF_HY4_KEEP=FILE`: the routed experts of a cut without cutting the
/// file — `{"<layer>": [kept expert ids], ...}`; every other expert of a
/// listed layer gets a selection bias of -1e30, so no row ever picks it and
/// the picks' weights renormalize over the kept ones, as in a `moe-defrag`
/// cut of that set. Layers not listed keep all their experts.
fn keep_mask(li: usize, mut bias: Vec<f32>) -> Vec<f32> {
    static KEEP: std::sync::OnceLock<Option<std::collections::HashMap<usize, Vec<usize>>>> = std::sync::OnceLock::new();
    let keep = KEEP.get_or_init(|| {
        let path = std::env::var("CMF_HY4_KEEP").ok()?;
        let text = std::fs::read_to_string(&path).map_err(|e| tracing::warn!("CMF_HY4_KEEP {path}: {e}")).ok()?;
        let v: std::collections::HashMap<String, Vec<usize>> = serde_json::from_str(&text).map_err(|e| tracing::warn!("CMF_HY4_KEEP {path}: {e}")).ok()?;
        let m: std::collections::HashMap<usize, Vec<usize>> = v.into_iter().filter_map(|(k, ids)| Some((k.parse().ok()?, ids))).collect();
        tracing::info!("hy_v4_flash: CMF_HY4_KEEP masks {} layers' routed experts ({path})", m.len());
        Some(m)
    });
    if let Some(ids) = keep.as_ref().and_then(|m| m.get(&li)) {
        let mut on = vec![false; bias.len()];
        for &e in ids {
            if e < on.len() {
                on[e] = true;
            }
        }
        for (b, &o) in bias.iter_mut().zip(&on) {
            if !o {
                *b = -1e30;
            }
        }
    }
    bias
}

/// `CMF_HY4_ALIAS=FILE`: resonance substitutes (`cortiq hy4-alias`) —
/// `{"<layer>": [source id of every expert]}`; expert `e` of a listed layer
/// is loaded from expert `alias[e]`'s tensors, so the router keeps choosing
/// among all experts with its own weights and a dropped expert's pick is
/// computed by its substitute (the cut with an alias table, without cutting).
fn alias_of(li: usize, e: usize) -> usize {
    static ALIAS: std::sync::OnceLock<Option<std::collections::HashMap<usize, Vec<usize>>>> = std::sync::OnceLock::new();
    let a = ALIAS.get_or_init(|| {
        let path = std::env::var("CMF_HY4_ALIAS").ok()?;
        let text = std::fs::read_to_string(&path).map_err(|e| tracing::warn!("CMF_HY4_ALIAS {path}: {e}")).ok()?;
        let v: std::collections::HashMap<String, Vec<usize>> = serde_json::from_str(&text).map_err(|e| tracing::warn!("CMF_HY4_ALIAS {path}: {e}")).ok()?;
        let m: std::collections::HashMap<usize, Vec<usize>> = v.into_iter().filter_map(|(k, ids)| Some((k.parse().ok()?, ids))).collect();
        tracing::info!("hy_v4_flash: CMF_HY4_ALIAS maps {} layers' routed experts ({path})", m.len());
        Some(m)
    });
    a.as_ref().and_then(|m| m.get(&li)).and_then(|v| v.get(e)).copied().unwrap_or(e)
}

/// `CMF_HY4_ABSENT=FILE`: `{"<layer>": [present expert ids]}` — the other
/// experts of a listed layer are absent: the router still chooses its top-k
/// among all of them with the full model's weights, and an absent pick adds
/// nothing (its weight 0, the rest not renormalized). 1/0 per expert.
fn absent_mask(li: usize, ne: usize) -> Option<Vec<f32>> {
    static PRESENT: std::sync::OnceLock<Option<std::collections::HashMap<usize, Vec<usize>>>> = std::sync::OnceLock::new();
    let m = PRESENT.get_or_init(|| {
        let path = std::env::var("CMF_HY4_ABSENT").ok()?;
        let text = std::fs::read_to_string(&path).map_err(|e| tracing::warn!("CMF_HY4_ABSENT {path}: {e}")).ok()?;
        let v: std::collections::HashMap<String, Vec<usize>> = serde_json::from_str(&text).map_err(|e| tracing::warn!("CMF_HY4_ABSENT {path}: {e}")).ok()?;
        let m: std::collections::HashMap<usize, Vec<usize>> = v.into_iter().filter_map(|(k, ids)| Some((k.parse().ok()?, ids))).collect();
        tracing::info!("hy_v4_flash: CMF_HY4_ABSENT: {} layers' routed experts outside the list add nothing ({path})", m.len());
        Some(m)
    });
    let ids = m.as_ref()?.get(&li)?;
    let mut p = vec![0f32; ne];
    for &e in ids {
        if e < ne {
            p[e] = 1.0;
        }
    }
    Some(p)
}

fn f(model: &CmfModel, name: &str) -> Result<Vec<f32>, CmfError> {
    load_f32(model, name, &Overlay::None).map_err(err)
}

fn t(model: &Arc<CmfModel>, name: &str) -> Result<QTensor, CmfError> {
    load_matrix(model, name, false, &Overlay::None)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rms_w(x: &[f32], w: &[f32], eps: f64) -> Vec<f32> {
    crate::inference::rms_norm(x, w, eps, NormStyle::Qwen)
}

fn rms_plain(x: &mut [f32], eps: f64) {
    let ms = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len().max(1) as f64;
    let r = 1.0 / (ms + eps).sqrt() as f32;
    for v in x.iter_mut() {
        *v *= r;
    }
}

fn bf16_round(x: f32) -> f32 {
    let b = x.to_bits();
    if x.is_nan() {
        return x;
    }
    f32::from_bits((b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) << 16)
}

fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as f32;
    let mag = if exp == 0 { man * (2f32).powi(-9) } else { (1.0 + man / 8.0) * (2f32).powi(exp - 7) };
    sign * mag
}

/// The axis (time, height, width) the `i`-th of `half` frequencies turns by: the three take turns, the last two of
/// 32 stay with time (`mrope_section` 12, 10, 10).
fn axis(i: usize, half: usize) -> usize {
    if i < half * 15 / 16 { i % 3 } else { 0 }
}

/// Half-split rotation of `v[..rd]` at the place `at` (`rd / 2` frequencies; a text token's three axes are the same).
pub(crate) fn rope_half(v: &mut [f32], invf: &[f32], at: [i32; 3]) {
    let half = invf.len();
    for i in 0..half {
        let a = at[axis(i, half)] as f64 * invf[i] as f64;
        let (s, c) = (a.sin() as f32, a.cos() as f32);
        let (x0, x1) = (v[i], v[i + half]);
        v[i] = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

thread_local! {
    /// The pictures of the prompt whose graph call this thread makes.
    static PICS: std::cell::RefCell<Option<Arc<Media>>> = const { std::cell::RefCell::new(None) };
}

/// While it lives, this thread's graph calls turn their rows by the places of `pics`.
struct Turned;

impl Turned {
    fn by(pics: &Option<Arc<Media>>) -> Self {
        PICS.with(|p| p.borrow_mut().clone_from(pics));
        Self
    }
}

impl Drop for Turned {
    fn drop(&mut self) {
        PICS.with(|p| *p.borrow_mut() = None);
    }
}

/// (sin, cos) of every frequency at each of `positions` when the call's prompt has pictures.
pub(crate) fn picture_turns(invf: &[f32], positions: impl Iterator<Item = usize>) -> Option<Vec<f32>> {
    PICS.with(|p| {
        let p = p.borrow();
        let pics = p.as_deref()?;
        let mut out = Vec::new();
        for pos in positions {
            let at = pics.place(pos);
            for (i, &f) in invf.iter().enumerate() {
                let (s, c) = (at[axis(i, invf.len())] as f32 * f).sin_cos();
                out.extend([s, c]);
            }
        }
        Some(out)
    })
}

/// The frequencies that turn position `pos` by its place's angles in a
/// kernel that multiplies them by the position, when the call's prompt has
/// pictures.
pub(crate) fn picture_invf(invf: &[f32], pos: usize) -> Option<Vec<f32>> {
    PICS.with(|p| {
        let p = p.borrow();
        let at = p.as_deref()?.place(pos);
        Some(invf.iter().enumerate().map(|(i, &f)| (at[axis(i, invf.len())] as f64 * f as f64 / pos.max(1) as f64) as f32).collect())
    })
}

/// One identity hyper-connection: `[2·hc, hc·dim]` mixes, their bases and
/// the two group scales.
pub struct Hc {
    pub function: Vec<f32>,
    pub base: Vec<f32>,
    pub scale: [f32; 2],
}

impl Hc {
    /// The mixes `function · flat · rsqrt(mean(flat²) + eps)`.
    fn mixes(&self, flat: &[f32], rows: usize, eps: f64, pool: Option<&Pool>) -> Vec<f32> {
        let n = flat.len();
        let ms = flat.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64;
        let r = 1.0 / (ms + eps).sqrt() as f32;
        let mut out = vec![0f32; rows];
        let f = &self.function;
        let work = |i: usize| -> f32 { f[i * n..(i + 1) * n].iter().zip(flat).map(|(a, b)| a * b).sum::<f32>() * r };
        match pool {
            Some(p) => {
                let cells: Vec<std::sync::atomic::AtomicU32> = (0..rows).map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
                p.run_rows(rows, &|a, b| {
                    for i in a..b {
                        cells[i].store(work(i).to_bits(), std::sync::atomic::Ordering::Relaxed);
                    }
                });
                for (o, c) in out.iter_mut().zip(&cells) {
                    *o = f32::from_bits(c.load(std::sync::atomic::Ordering::Relaxed));
                }
            }
            None => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = work(i);
                }
            }
        }
        out
    }

    /// (pre, post) of the sub-layer: `σ(m·s₀ + b) + eps`, `mag·σ(m·s₁ + b) + eps`.
    fn split(&self, flat: &[f32], hc: usize, eps: f64, hc_eps: f32, mag: f32, pool: Option<&Pool>) -> (Vec<f32>, Vec<f32>) {
        let m = self.mixes(flat, 2 * hc, eps, pool);
        let pre = (0..hc).map(|j| sigmoid(m[j] * self.scale[0] + self.base[j]) + hc_eps).collect();
        let post = (0..hc).map(|j| mag * sigmoid(m[hc + j] * self.scale[1] + self.base[hc + j]) + hc_eps).collect();
        (pre, post)
    }
}

pub struct Indexer {
    /// `[ih·id, q_rank]`, each head `[id - rope | rope]` (rope half-split).
    pub q: QTensor,
    /// `[ih, hidden]` head weights.
    pub hw: Vec<f32>,
    /// `[id, hidden]` token key, then its norm.
    pub tk: Vec<f32>,
    pub tk_norm: Vec<f32>,
    /// `[id, id]` pooling value and gate projections (f32), the pooled key's
    /// norm and the intra-group position embedding `[ratio, id]`.
    pub kv: Vec<f32>,
    pub kg: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub ape: Vec<f32>,
}

pub struct Attn {
    pub q_a: QTensor,
    pub q_a_norm: Vec<f32>,
    /// `[nh·(rope + nope), q_rank]`, every head rope first.
    pub q_b: QTensor,
    /// `[lora + rope, hidden]`.
    pub kv_a: QTensor,
    pub kv_a_norm: Vec<f32>,
    /// `[nh·(nope + v), lora]`, per head `[k_nope | v]`.
    pub kv_b: QTensor,
    /// `[nh·v, hidden]` elementwise output gate.
    pub gate: QTensor,
    pub o: QTensor,
    pub post_norm: Vec<f32>,
    pub sinks: Vec<f32>,
    pub nh: usize,
    pub sliding: bool,
    pub indexer: Option<Indexer>,
    kvb_f32: std::sync::OnceLock<Vec<f32>>,
}

pub struct Moe {
    /// `[E, hidden]` f32 router, the selection bias.
    pub router: Vec<f32>,
    pub bias: Vec<f32>,
    /// `[latent, hidden]`, `[hidden, latent]`.
    pub down: QTensor,
    pub up: QTensor,
    pub shared: [QTensor; 3],
    pub out_norm: Vec<f32>,
    /// (gate, up, down) of every routed expert.
    pub experts: Vec<[QTensor; 3]>,
    /// Per expert 1 present / 0 absent: an absent expert stays in the
    /// router's choice and its pick's weight becomes 0 (no renormalization
    /// over the rest). The graph reads the selection bias followed by it.
    pub present: Option<Vec<f32>>,
    pub bias_ext: Option<Vec<f32>>,
    /// Experts the file lacks (absent, standing on another's tensors).
    pub missing: Vec<bool>,
}

pub enum Ffn {
    Dense { gate: QTensor, up: QTensor, down: QTensor, out_norm: Vec<f32> },
    Moe(Moe),
}

pub struct Engram {
    pub table: String,
    pub table_scale: String,
    pub hd: usize,
    pub lookup: Vec<u32>,
    pub mult: Vec<u64>,
    /// Hash modulus and table row offset of every head (orders major).
    pub moduli: Vec<u64>,
    pub offsets: Vec<u64>,
    pub head_norms: Vec<f32>,
    pub key: Vec<QTensor>,
    pub key_b: Vec<Vec<f32>>,
    pub value: QTensor,
    pub value_b: Vec<f32>,
    pub norm_key: Vec<Vec<f32>>,
    pub norm_query: Vec<Vec<f32>>,
    pub gamma: Vec<f32>,
    /// `[hc, hidden]`.
    pub hc_scales: Vec<f32>,
}

pub struct Layer {
    pub attn_hc: Hc,
    pub ffn_hc: Hc,
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub attn: Attn,
    pub ffn: Ffn,
    pub engram: Option<Engram>,
}

pub struct Globals {
    pub model: Arc<CmfModel>,
    pub embed: QTensor,
    pub lm_head: QTensor,
    pub norm: Vec<f32>,
    pub head_fn: Vec<f32>,
    pub head_base: Vec<f32>,
    pub head_scale: f32,
    /// Hy4.1-flash's own block drafter.
    pub dfly: Option<Dfly>,
}

pub struct Cfg {
    pub dim: usize,
    pub hc: usize,
    pub eps: f64,
    pub hc_eps: f32,
    pub mag: f32,
    pub rope: usize,
    pub nope: usize,
    pub v: usize,
    pub lora: usize,
    pub scale: f32,
    pub window: usize,
    pub invf_swa: Vec<f32>,
    pub invf_dsa: Vec<f32>,
    pub ix_nh: usize,
    pub ix_hd: usize,
    pub ratio: usize,
    pub group_topk: usize,
    /// Positions past which a sparse layer selects (group_topk · ratio).
    pub candidate: usize,
    pub top_k: usize,
    pub route_scale: f32,
    pub limit: f32,
    pub latent: usize,
    pub pad_id: u32,
    pub image_id: u32,
    pub video_id: u32,
    pub max_ngram: usize,
    pub n_per_ngram: usize,
}

/// One layer's cache: the normalized latent and the rotated shared key per
/// position (a sliding layer keeps its window from `base` on), and on the
/// sparse layers the indexer's token keys and pooled group keys.
#[derive(Default)]
struct LayerState {
    lat: Vec<f32>,
    kr: Vec<f32>,
    base: usize,
    tkeys: Vec<f32>,
    gkeys: Vec<f32>,
}

pub struct State {
    pub pos: usize,
    pub tokens: Vec<u32>,
    layers: Vec<LayerState>,
    /// The sequence's device key (process-unique: a pipeline reuses one model
    /// for many prompts).
    sequence_id: u64,
    /// The sequence runs on the card's graphs: None not tried yet, Some(false)
    /// the host runs it, Some(true) the card holds its states.
    graph: Option<bool>,
    /// The prompt's pictures, their rows and places (`Pipeline::generate_glm_media`).
    pub pics: Option<Arc<Media>>,
    /// Where the drafter goes on from (`spec_round`).
    tail: Option<Tail>,
    spec: SpecState,
    /// The card lost the sequence: the request ends with an error.
    pub(crate) failed: bool,
}

static NEXT_SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl State {
    pub fn reset(&mut self, n_layers: usize) {
        self.off_card();
        (self.tail, self.spec) = (None, SpecState::default());
        self.sequence_id = NEXT_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.pos = 0;
        self.tokens.clear();
        self.layers = (0..n_layers).map(|_| LayerState::default()).collect();
    }

    fn kv_id(&self) -> u64 {
        (1u64 << 61) | self.sequence_id
    }

    /// The card has taken a call of this conversation: its caches are there.
    fn on_card(&mut self) {
        self.graph = Some(true);
        SERVED.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// The card has declined the first call of this conversation: it may have made some of its caches before it ran out.
    fn no_caches(&self) {
        if self.graph.is_none() {
            crate::gpu::graph_kv_reset(self.kv_id());
        }
    }

    fn off_card(&mut self) {
        if self.graph == Some(true) {
            crate::gpu::graph_kv_reset(self.kv_id());
        }
        room::ROOM.leave(self.kv_id());
        self.graph = None;
    }

    /// The embeddings of `ids` from position `start` on into `rows`: a picture's own where one stands.
    fn embed(&self, g: &Globals, ids: &[u32], start: usize, rows: &mut [f32]) {
        let dim = rows.len() / ids.len().max(1);
        for (j, (&t, row)) in ids.iter().zip(rows.chunks_exact_mut(dim)).enumerate() {
            match self.pics.as_ref().and_then(|p| p.row(start + j, dim)) {
                Some(e) => row.copy_from_slice(e),
                None if (t as usize) < g.embed.rows() => g.embed.row_f32(t as usize, row),
                None => {}
            }
        }
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.off_card();
    }
}

fn layer_count(tc: &serde_json::Value) -> usize {
    tc["layer_types"].as_array().map_or(0, |a| a.len())
}

/// DFly2.1 (`hy4pack::drafts`, `model.dfly.*`): five plain layers over a block
/// of `[the last token, masks]` that read the target's own caches
/// (`gpu_cuda::DflyDev`), the target's last state fused into the block's first
/// rows, and a low-rank correction of each row's logits by the draft before.
pub struct Dfly {
    layers: Vec<DflyLayer>,
    norm: Vec<f32>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh: QTensor,
    gates: Vec<f32>,
    hidden_norm: Vec<f32>,
    embed_norm: Vec<f32>,
    fix: [QTensor; 4],
    slot_scale: Vec<f32>,
    conf: Vec<f32>,
    conf_b: f32,
    eps: f32,
    mask: u32,
    #[cfg(feature = "cuda")]
    dev: std::sync::Mutex<DflyCard>,
}

struct DflyLayer {
    target: usize,
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_a: QTensor,
    q_a_norm: Vec<f32>,
    q_b: QTensor,
    kv_a: QTensor,
    kv_a_norm: Vec<f32>,
    kv_b: QTensor,
    gate: QTensor,
    o: QTensor,
    o_norm: Vec<f32>,
    sinks: Vec<f32>,
    mlp: [QTensor; 3],
}

#[cfg(feature = "cuda")]
#[derive(Default)]
enum DflyCard {
    #[default]
    New,
    On(Box<crate::gpu_cuda::DflyDev>),
    /// It did not go on the card: said once, ordinary steps from then on.
    Off,
}

impl Dfly {
    /// None: a file without one, or `CMF_HY4_DFLY=0`. Where less than about a
    /// fifth of the experts has room on the card only with `CMF_HY4_DFLY=1`:
    /// every row of a check brings experts of its own over the bus there, and
    /// the drafts cost more than they save (tok/s without and with them: q2tp
    /// at 16 GB 28.7 and 26.4, q4tp at 24 GB 25.9 and 24.8).
    fn load(model: &Arc<CmfModel>, prov: &serde_json::Value, target_layers: usize) -> Result<Option<Self>, CmfError> {
        let asked = std::env::var("CMF_HY4_DFLY");
        if model.tensor("model.dfly.final_norm.weight").is_none() || !crate::gpu::cuda_active() || asked.as_deref() == Ok("0") {
            return Ok(None);
        }
        let experts: u64 = model.tensors.iter().filter(|e| e.name.contains(".mlp.experts.")).map(|e| e.nbytes as u64).sum();
        if crate::gpu::vram_budget().saturating_sub(10 << 30) < experts / 5 && asked.as_deref() != Ok("1") {
            return Ok(None);
        }
        let c = prov.get("dfly").ok_or_else(|| err("no dfly record"))?;
        let list = |k: &str| -> Vec<usize> { c[k].as_array().map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect()).unwrap_or_default() };
        let targets = list("dfly_target_kv_layers");
        // what the block on the card runs: DFly2.1 as Hy4.1-flash has it
        let as_known = c["dfly_num_hidden_layers"].as_u64() == Some(targets.len() as u64)
            && targets == list("dfly_target_index_layer")
            && targets.iter().all(|&t| t < target_layers)
            && c["dfly_sample_from_anchor"] == true
            && c["dfly_attn_causal"] == true
            && c["dfly_mtp_fusion"] == "fuse012"
            && c["dfly_enable_logit_correction"] == true
            && c["dfly_confidence_head_with_lc"] == true
            && c["dfly_has_own_lm_head"] != true
            && c["dfly_enable_ihc"] != true
            && c["dfly_context_local_window"].as_u64().unwrap_or(0) == 0;
        if targets.is_empty() || !as_known {
            return Err(err("a drafter of another kind than DFly2.1"));
        }
        let d = "model.dfly.";
        let v = |n: &str| f(model, &format!("{d}{n}"));
        let m = |n: &str| t(model, &format!("{d}{n}"));
        let layers = targets
            .iter()
            .enumerate()
            .map(|(i, &target)| {
                let a = format!("{i}.self_attn.");
                Ok(DflyLayer {
                    target,
                    in_norm: v(&format!("{i}.input_layernorm.weight"))?,
                    post_norm: v(&format!("{i}.post_attention_layernorm.weight"))?,
                    q_a: m(&format!("{a}q_a_proj.weight"))?,
                    q_a_norm: v(&format!("{a}q_a_layernorm.weight"))?,
                    q_b: m(&format!("{a}q_b_proj.weight"))?,
                    kv_a: m(&format!("{a}kv_a_proj_with_mqa.weight"))?,
                    kv_a_norm: v(&format!("{a}kv_a_layernorm.weight"))?,
                    kv_b: m(&format!("{a}kv_b_proj.weight"))?,
                    gate: m(&format!("{a}gate_proj.weight"))?,
                    o: m(&format!("{a}o_proj.weight"))?,
                    o_norm: v(&format!("{a}post_proj_norm.weight"))?,
                    sinks: v(&format!("{a}sinks"))?,
                    mlp: [m(&format!("{i}.mlp.gate_proj.weight"))?, m(&format!("{i}.mlp.up_proj.weight"))?, m(&format!("{i}.mlp.down_proj.weight"))?],
                })
            })
            .collect::<Result<Vec<_>, CmfError>>()?;
        let me = Self {
            layers,
            norm: v("final_norm.weight")?,
            enorm: v("fusion.enorm.weight")?,
            hnorm: v("fusion.hnorm.weight")?,
            eh: m("fusion.eh_proj.weight")?,
            gates: [v("fusion.gate")?, v("fusion.gate1")?, v("fusion.gate2")?].concat(),
            hidden_norm: v("correction.hidden_norm.weight")?,
            embed_norm: v("correction.embed_norm.weight")?,
            fix: [m("correction.gate_proj.weight")?, m("correction.up_proj.weight")?, m("correction.down_proj.weight")?, m("correction.out_proj.weight")?],
            slot_scale: v("correction.slot_scale")?,
            conf: v("confidence.weight")?,
            conf_b: v("confidence.bias")?.first().copied().unwrap_or(0.0),
            eps: c["dfly_rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            mask: c["dfly_mask_token_id"].as_u64().ok_or_else(|| err("dfly_mask_token_id"))? as u32,
            #[cfg(feature = "cuda")]
            dev: Default::default(),
        };
        // the target's plan leaves room for it: its matrices, and what a block works in
        let bytes: usize = model.tensors.iter().filter(|e| e.name.starts_with(d)).map(|e| model.entry_bytes(e).len()).sum();
        crate::gpu::draft_room_set(model.uid(), (bytes * 9 / 8 + (256 << 20)) as u64);
        Ok(Some(me))
    }

    /// The drafts behind `last` at position `pos` (`Dev::draft`), the block
    /// put on the card at the first call.
    #[cfg(feature = "cuda")]
    fn draft(&self, g: &Globals, cfg: &Cfg, st: &State, last: u32, n: usize, more: impl FnMut(&[(u32, f32)]) -> bool) -> Vec<(u32, f32)> {
        use crate::gpu_cuda::{DflyDev, DflyLayerIn, DflySpecIn};
        let Some(tail) = st.tail.as_ref().filter(|t| t.pos == st.pos) else { return Vec::new() };
        let mut dev = self.dev.lock().unwrap();
        if matches!(*dev, DflyCard::New) {
            let made = (|| -> Result<DflyDev, String> {
                let w = |t| gw(t).ok_or_else(|| "a matrix of a codec the card does not take".to_string());
                let kv_b: Vec<Vec<f32>> = self
                    .layers
                    .iter()
                    .map(|l| {
                        let cols = l.kv_b.cols();
                        let mut v = vec![0f32; l.kv_b.rows() * cols];
                        v.chunks_exact_mut(cols).enumerate().for_each(|(r, row)| l.kv_b.row_f32(r, row));
                        v
                    })
                    .collect();
                let first = self.layers.first().ok_or("no layers")?;
                let layers = self
                    .layers
                    .iter()
                    .zip(&kv_b)
                    .map(|(l, kv_b)| {
                        Ok(DflyLayerIn {
                            target: l.target,
                            in_norm: &l.in_norm,
                            post_norm: &l.post_norm,
                            q_a: w(&l.q_a)?,
                            q_a_norm: &l.q_a_norm,
                            q_b: w(&l.q_b)?,
                            kv_a: w(&l.kv_a)?,
                            kv_a_norm: &l.kv_a_norm,
                            kv_b,
                            gate: w(&l.gate)?,
                            o: w(&l.o)?,
                            o_norm: &l.o_norm,
                            sinks: &l.sinks,
                            mlp: [w(&l.mlp[0])?, w(&l.mlp[1])?, w(&l.mlp[2])?],
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let spec = DflySpecIn {
                    hs: cfg.dim,
                    nh: first.sinks.len(),
                    rope: cfg.rope,
                    nope: cfg.nope,
                    vd: cfg.v,
                    lora: cfg.lora,
                    scale: cfg.scale,
                    eps: self.eps,
                    inv_freq: &cfg.invf_dsa,
                    ffn: first.mlp[0].rows(),
                    layers,
                    norm: &self.norm,
                    enorm: &self.enorm,
                    hnorm: &self.hnorm,
                    eh: w(&self.eh)?,
                    gates: &self.gates,
                    hidden_norm: &self.hidden_norm,
                    embed_norm: &self.embed_norm,
                    fix: [w(&self.fix[0])?, w(&self.fix[1])?, w(&self.fix[2])?, w(&self.fix[3])?],
                    fix_ffn: self.fix[0].rows(),
                    rank: self.fix[3].cols(),
                    slot_scale: &self.slot_scale,
                    conf: &self.conf,
                    conf_b: self.conf_b,
                    head: w(&g.lm_head)?,
                    vocab: g.lm_head.rows(),
                };
                DflyDev::new(&g.model, &spec, cfg.candidate + cfg.ratio)
            })();
            *dev = match made {
                Ok(d) => {
                    tracing::info!("hy_v4_flash: the file's drafter is on the card");
                    DflyCard::On(Box::new(d))
                }
                Err(e) => {
                    tracing::warn!("hy_v4_flash: the file's drafter stays off the card: {e}");
                    DflyCard::Off
                }
            };
            crate::gpu::draft_room_set(g.model.uid(), 0);
        }
        let DflyCard::On(d) = &mut *dev else { return Vec::new() };
        let embed = |t: u32, row: &mut [f32]| if (t as usize) < g.embed.rows() { g.embed.row_f32(t as usize, row) } else { row.fill(0.0) };
        let mut mask = vec![0f32; cfg.dim];
        embed(self.mask, &mut mask);
        let _turned = Turned::by(&st.pics);
        match d.draft(st.kv_id(), st.pos, tail.row, last, &tail.hidden, &mask, &embed, n, more) {
            Ok(v) => v,
            Err(e) => {
                tracing::debug!("hy_v4_flash: no drafts at {}: {e}", st.pos);
                Vec::new()
            }
        }
    }
}

/// The target's state after its final norm at the last position it has taken
/// (`pos` of them), and that position's row in its last call.
struct Tail {
    pos: usize,
    row: usize,
    hidden: Vec<f32>,
}

/// What the drafts of this conversation have been worth.
#[derive(Default)]
struct SpecState {
    wide: bool,
    pace: Pace,
    repeats: Repeats,
    trust: Trust,
    /// Where the last round ended: a round that begins elsewhere is the first after a prompt.
    end: usize,
    /// Whether the last round went without drafts: only then is the next such step a replay of a recorded one.
    one: bool,
}

/// How often this conversation's drafts hold against how often the drafter says they will: it is surer of itself on a text
/// it cannot guess, the more so where the answer is sampled.
#[derive(Default)]
struct Trust {
    held: f32,
    told: f32,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl Trust {
    /// Drafts, by the drafter's word, before the text's own say counts as much.
    const PRIOR: f32 = 6.0;

    /// By how much a draft's chance is to be taken.
    fn factor(&self) -> f32 {
        ((self.held + Self::PRIOR) / (self.told + Self::PRIOR)).clamp(0.3, 1.1)
    }

    /// What a round's drafts were said to be worth, up to the first that did not hold, and how many held.
    fn add(&mut self, told: impl Iterator<Item = f32>, held: usize) {
        (self.held, self.told) = (0.97 * self.held + held as f32, 0.97 * self.told + told.take(held + 1).sum::<f32>());
    }
}

/// How often what followed the last tokens before follows them again. Every round makes the guess and the next one compares
/// it with what was written, so it is known without a pass.
struct Repeats {
    guess: Vec<u32>,
    at: usize,
    chance: f32,
}

impl Default for Repeats {
    fn default() -> Self {
        Self { guess: Vec::new(), at: 0, chance: 0.5 }
    }
}

/// What a drafted row adds to a pass, in ms, a running mean (0: none yet).
static MORE_ROW_MS: std::sync::Mutex<f32> = std::sync::Mutex::new(0.0);

impl Repeats {
    fn look(&mut self, ids: &[u32], most: usize) {
        for (own, guess) in ids.get(self.at..).unwrap_or_default().iter().zip(&self.guess) {
            self.chance = 0.85 * self.chance + if own == guess { 0.15 } else { 0.0 };
            if own != guess {
                break;
            }
        }
        (self.guess, self.at) = (crate::nemochonk::nc_lookup_continuation(ids, 2, most), ids.len());
    }

    /// How many of the guess a pass should take along: each is worth its chance, and costs `share` of a pass of one row.
    fn worth(&self, share: f32) -> usize {
        (1..=self.guess.len()).take_while(|&i| self.chance.powi(i as i32) > share).count()
    }

    /// A pass of `rows` drafts more than one took `ms`, one of a single row takes `plain`.
    fn add(rows: usize, ms: f32, plain: f32) {
        let more = (ms - plain).max(0.0) / rows as f32;
        let mut m = MORE_ROW_MS.lock().unwrap();
        // a wait for the disk says nothing
        if plain > 0.0 && more < 4.0 * plain {
            *m = if *m == 0.0 { more } else { 0.8 * *m + 0.2 * more };
        }
    }

    fn share(plain: f32) -> f32 {
        let more = *MORE_ROW_MS.lock().unwrap();
        if more > 0.0 && plain > 0.0 { (1.05 * more / plain).clamp(0.05, 0.9) } else { 0.15 }
    }
}

/// Whether the drafter's rounds give tokens faster than rounds of one row, by the clock: where a text cannot be guessed the
/// drafter sits out a stretch, a longer one each time it does no better.
#[derive(Default)]
struct Pace {
    rounds: u32,
    ms: f32,
    tokens: f32,
    /// Rounds still to go without the drafter, and the last stretch.
    out: u32,
    stretch: u32,
}

impl Pace {
    const LOOK: u32 = 12;

    /// A round of the drafter: `ms` with its drafts for `tokens`; `plain` is what a round of one row takes.
    fn add(&mut self, ms: f32, tokens: usize, plain: f32) {
        self.rounds += 1;
        self.ms = 0.95 * self.ms + ms;
        self.tokens = 0.95 * self.tokens + tokens as f32;
        // a text that could not be guessed so far is tried for less long; a few rounds are mostly chance, so not each one is a verdict
        if self.rounds < if self.stretch > 0 { Self::LOOK / 2 } else { Self::LOOK } || self.rounds % (Self::LOOK / 2) != 0 || plain <= 0.0 {
            return;
        }
        if self.ms > if self.rounds < 2 * Self::LOOK { 1.05 } else { 1.0 } * plain * self.tokens {
            self.stretch = (2 * self.stretch).clamp(16, 256);
            *self = Self { out: self.stretch, stretch: self.stretch, ..Self::default() };
        } else if self.rounds >= 2 * Self::LOOK {
            self.stretch = 0;
        }
    }

    /// Tokens a millisecond with the drafter, 0 while the rounds are few.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn speed(&self) -> f32 {
        if 2 * self.rounds >= Self::LOOK && self.ms > 0.0 { self.tokens / self.ms } else { 0.0 }
    }

    /// Whether this round goes without the drafter.
    fn sits_out(&mut self) -> bool {
        let out = self.out > 0;
        self.out = self.out.saturating_sub(1);
        out
    }
}

/// The time of a round of one row, up to where the sparse layers read an index and past it.
static ONE_ROW: std::sync::Mutex<[OneRow; 2]> = std::sync::Mutex::new([OneRow::NONE; 2]);

/// A running mean, taken anew now and then: while the drafts go on nothing else says what a round without them takes.
#[derive(Clone, Copy)]
struct OneRow {
    /// 0: none yet.
    ms: f32,
    /// Rounds still to go without drafts, and the fastest of them: whatever is made ready in one only slows it.
    due: u32,
    low: f32,
    /// Rounds with drafts since the last one without.
    age: u32,
}

impl OneRow {
    const NONE: Self = Self { ms: 0.0, due: 3, low: f32::INFINITY, age: 0 };
    /// So many rounds with drafts, and the time is due again.
    const OLD: u32 = 64;

    fn add(&mut self, ms: f32) {
        self.age = 0;
        if self.due > 0 {
            (self.due, self.low) = (self.due - 1, self.low.min(ms));
            if self.due == 0 || self.ms == 0.0 {
                self.ms = self.low;
            }
        } else if ms * 4.0 < self.ms {
            self.ms = ms;
        } else if ms < 4.0 * self.ms {
            self.ms += 0.1 * (ms - self.ms);
        }
    }

    /// A round with drafts.
    fn pass(&mut self) {
        self.age += 1;
        if self.age >= Self::OLD && self.due == 0 {
            (self.due, self.low) = (2, f32::INFINITY);
        }
    }
}

/// How many drafts a check of one conversation should take, 0 as well: each is worth its chance. A step without any is a
/// recorded one on CUDA, so the first draft costs `first`, more than the `row` of every other; `step` is the second window's.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn drafts_worth(told: &[f32], first: f32, row: f32, step: f32) -> usize {
    let (mut sum, mut best) = (0.0f32, (0.0f32, 0usize));
    for (i, p) in told.iter().enumerate() {
        sum += p - if i == 0 { first } else { row } - if i + 1 == crate::nemochonk::WINDOW { step } else { 0.0 };
        if sum > best.0 {
            best = (sum, i + 1);
        }
    }
    best.1
}

/// What a check of drafts costs here, from the rounds so far, for both ranges of [`ONE_ROW`].
static DRAFT_COST: std::sync::Mutex<[Price; 2]> = std::sync::Mutex::new([Price::NONE; 2]);

#[derive(Clone, Copy)]
struct Price {
    cost: crate::nemochonk::DraftCost,
    /// By how much the rounds whose drafts all stayed behind outnumber the checks.
    held_back: u32,
    /// The time of a round of one row when the first of these checks was made.
    plain: f32,
}

impl Price {
    const NONE: Self = Self { cost: crate::nemochonk::DraftCost::NONE, held_back: 0, plain: 0.0 };

    /// A round of one row takes `ms` now. Where the card or the disk was slow for a while or no longer is, the checks so far
    /// say nothing about the next ones.
    fn beside(&mut self, ms: f32) {
        if !(0.8 * self.plain..=1.25 * self.plain).contains(&ms) {
            *self = Self { plain: ms, ..Self::NONE };
        }
    }

    /// A round of the drafter: `k` of the `made` drafts went along and `tokens` came of it.
    fn add(&mut self, k: usize, ms: f32, made: usize, draft_ms: f32, tokens: usize) {
        if k > 0 {
            self.held_back = self.held_back.saturating_sub(1);
            // what a second window adds is read against the line of the others: not before there is one
            if k < crate::nemochonk::WINDOW || self.cost.times().is_some() {
                self.cost.add(k + 1, ms, made, draft_ms, tokens);
            }
        } else if made > 0 {
            self.held_back += 1;
            if self.held_back == 16 {
                // too dear for so long: the next checks say it anew
                *self = Self { plain: self.plain, ..Self::NONE };
            }
        }
    }
}

/// `ids` from the sequence's position on in one pass of the card, every row's
/// logits into `rows` and its state after the stack returned. None: declined
/// (nothing moved), or lost and the host has taken the sequence over.
#[allow(clippy::too_many_arguments)]
pub fn step_rows(g: &Globals, layers: &[Layer], cfg: &Cfg, st: &mut State, ids: &[u32], rows: &mut Vec<f32>, pool: Option<&Pool>) -> Option<Vec<f32>> {
    use crate::gpu::{BatchGraphOutcome, SpecTail};
    #[cfg(feature = "cuda")]
    if let Some(p) = common::passes(g, cfg) {
        match p.step(g, layers, cfg, st, ids) {
            Ok((lg, h)) => {
                *rows = lg;
                st.tokens.extend_from_slice(ids);
                st.pos += ids.len();
                return Some(h);
            }
            Err(common::Not::Taken) => {}
            Err(common::Not::Finished) => {
                host_replay(g, layers, cfg, st, pool);
                return None;
            }
        }
    }
    let (n, start, dim) = (ids.len(), st.pos, cfg.dim);
    let mut all = st.tokens.clone();
    all.extend_from_slice(ids);
    let eng = engram_rows(g, layers, cfg, &all, start..start + n)?;
    let gl = graph_layers(g, layers, cfg, &eng, start + n)?;
    let (nh, hd, scale, inter) = graph_geom(layers, cfg);
    let mut h = vec![0f32; n * dim];
    st.embed(g, ids, start, &mut h);
    let _turned = Turned::by(&st.pics);
    let o1: Vec<Option<Vec<crate::nystrom::O1DeviceView<'_>>>> = (0..gl.len()).map(|_| None).collect();
    let positions: Vec<usize> = (start..start + n).collect();
    let spec = SpecTail { lm: gw(&g.lm_head)?, lm_rows: g.lm_head.rows(), final_norm: &g.norm, logits_out: rows, pick: None };
    let out = crate::gpu::forward_batch_graph_at(
        &g.model, st.kv_id(), 0, &gl, &cfg.invf_swa, &mut h, nh, nh, hd, cfg.rope, dim, inter, &positions, GRAPH_CAP, false, cfg.eps as f32, scale, n, &o1, 0, Some(spec), None,
    );
    match out {
        BatchGraphOutcome::Completed => {
            st.tokens.extend_from_slice(ids);
            st.pos = start + n;
            Some(h)
        }
        BatchGraphOutcome::Declined => None,
        BatchGraphOutcome::Failed => {
            host_replay(g, layers, cfg, st, pool);
            None
        }
    }
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod room;

/// Answers that are written at the same time in common passes of a CUDA card: a pass of eight rows takes about twice what
/// one of a single row does. `CMF_HY4_SHARED=0`: each conversation has its own passes, by turns.
#[cfg(feature = "cuda")]
mod common {
    use super::*;
    use crate::gpu::{BatchGraphOutcome, SpecTail};
    use crate::passes;
    use std::sync::Mutex;

    /// Rows of a pass (the small path's most).
    const ROWS: usize = 16;

    /// A step as its own thread has prepared it: the Engram rows, the embeddings, the pictures.
    pub(super) struct Ready {
        eng: Vec<(Vec<f32>, Vec<bool>)>,
        h: Vec<f32>,
        pics: Option<Arc<Media>>,
    }

    pub(super) enum Not {
        /// Nothing has moved.
        Taken,
        /// The card has lost it.
        Finished,
    }

    pub(super) struct Common {
        uid: u64,
        passes: passes::Passes<Ready>,
        dev: Mutex<()>,
    }

    pub(super) fn passes(g: &Globals, cfg: &Cfg) -> Option<Arc<Common>> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static ALL: Mutex<Vec<Arc<Common>>> = Mutex::new(Vec::new());
        if !crate::gpu::cuda_active() || !*ON.get_or_init(|| std::env::var("CMF_HY4_SHARED").as_deref() != Ok("0")) {
            return None;
        }
        let (uid, mut all) = (g.model.uid(), ALL.lock().unwrap());
        if let Some(c) = all.iter().find(|c| c.uid == uid) {
            return Some(c.clone());
        }
        all.retain(|c| Arc::strong_count(c) > 1);
        all.push(Arc::new(Common { uid, passes: passes::Passes::new(ROWS, g.lm_head.rows() + cfg.dim), dev: Mutex::new(()) }));
        all.last().cloned()
    }

    impl Common {
        /// Conversations beside `st` that are being answered now.
        pub(super) fn others(&self, st: &State) -> usize {
            self.passes.others(st.kv_id())
        }

        /// The logits of `ids` from the conversation's position on, and the rows' states after the stack.
        pub(super) fn step(&self, g: &Globals, layers: &[Layer], cfg: &Cfg, st: &State, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>), Not> {
            let (n, start) = (ids.len(), st.pos);
            let mut all = st.tokens.clone();
            all.extend_from_slice(ids);
            let eng = engram_rows(g, layers, cfg, &all, start..start + n).ok_or(Not::Taken)?;
            let mut h = vec![0f32; n * cfg.dim];
            st.embed(g, ids, start, &mut h);
            let ready = Ready { eng, h, pics: st.pics.clone() };
            // pictures have places of their own, which a call reads as one table: such a talk has its own passes
            let alone = if st.pics.is_some() { st.kv_id() as usize } else { 0 };
            let step = passes::Step { id: st.kv_id(), seq: Arc::new(Mutex::new(ready)), ids: ids.to_vec(), pos: start, loops: alone, snap: n > 1 };
            let out = self.passes.step(step, &self.dev, |_, steps| run(g, layers, cfg, steps));
            match out {
                Ok(mut lg) => {
                    let h = lg.split_off(n * g.lm_head.rows());
                    Ok((lg, h))
                }
                Err(e) if e == LOST => Err(Not::Finished),
                Err(_) => Err(Not::Taken),
            }
        }
    }

    const LOST: &str = "lost";

    /// One pass: of every step its rows' logits, then its rows' states.
    fn run(g: &Globals, layers: &[Layer], cfg: &Cfg, steps: &[passes::Step<Ready>]) -> Result<Vec<f32>, String> {
        let no = || "declined".to_string();
        let (dim, vocab) = (cfg.dim, g.lm_head.rows());
        let mut ready: Vec<_> = steps.iter().map(|s| s.seq.lock().unwrap()).collect();
        let mut eng = std::mem::take(&mut ready[0].eng);
        let mut h = std::mem::take(&mut ready[0].h);
        for r in &ready[1..] {
            for (all, (mem, on)) in eng.iter_mut().zip(&r.eng) {
                all.0.extend_from_slice(mem);
                all.1.extend_from_slice(on);
            }
            h.extend_from_slice(&r.h);
        }
        let _turned = Turned::by(&ready[0].pics);
        let positions: Vec<usize> = steps.iter().flat_map(|s| s.pos..s.pos + s.ids.len()).collect();
        let (n, end) = (positions.len(), steps.iter().map(|s| s.pos + s.ids.len()).max().unwrap_or(0));
        let gl = graph_layers(g, layers, cfg, &eng, end).ok_or_else(no)?;
        let (nh, hd, scale, inter) = graph_geom(layers, cfg);
        let o1: Vec<Option<Vec<crate::nystrom::O1DeviceView<'_>>>> = (0..gl.len()).map(|_| None).collect();
        let mut lg = Vec::with_capacity(n * (vocab + dim));
        let spec = SpecTail { lm: gw(&g.lm_head).ok_or_else(no)?, lm_rows: vocab, final_norm: &g.norm, logits_out: &mut lg, pick: None };
        if steps.len() > 1 {
            crate::gpu_cuda::shared_rows_arm(steps.iter().map(|s| (s.id, s.pos, s.ids.len())).collect());
        }
        let out = crate::gpu::forward_batch_graph_at(
            &g.model, steps[0].id, 0, &gl, &cfg.invf_swa, &mut h, nh, nh, hd, cfg.rope, dim, inter, &positions, GRAPH_CAP, false, cfg.eps as f32, scale, n, &o1, 0, Some(spec), None,
        );
        crate::gpu_cuda::shared_rows_arm(Vec::new());
        match out {
            BatchGraphOutcome::Completed if steps.len() == 1 => {
                lg.extend_from_slice(&h);
                Ok(lg)
            }
            BatchGraphOutcome::Completed => {
                let (mut out, mut at) = (Vec::with_capacity(n * (vocab + dim)), 0);
                for s in steps {
                    let to = at + s.ids.len();
                    out.extend_from_slice(&lg[at * vocab..to * vocab]);
                    out.extend_from_slice(&h[at * dim..to * dim]);
                    at = to;
                }
                Ok(out)
            }
            BatchGraphOutcome::Declined => Err(no()),
            BatchGraphOutcome::Failed => Err(LOST.into()),
        }
    }
}

/// The token at `next_pos` (the last of `all_ids`) with a few drafts behind it, checked in one pass on the card: drafts of
/// the text's own repeats, else of the file's drafter, as many as their chances are worth here. None: an ordinary step.
/// `CMF_HY4_SPEC=0`: never; `CMF_HY4_DRAFTS=<n>`: always so many.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(unused_mut, unused_variables))]
pub fn spec_round(
    g: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    st: &mut State,
    next_pos: usize,
    all_ids: &[u32],
    budget: usize,
    is_stop: &dyn Fn(u32) -> bool,
    pick: Option<crate::nemochonk::SpecPick<'_>>,
    pool: Option<&Pool>,
) -> Option<crate::nemochonk::SpecRound> {
    #[cfg(feature = "cuda")]
    use crate::nemochonk::DraftCost;
    use crate::nemochonk::nc_lookup_continuation;
    static FIXED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    const MOST: usize = 7;
    if budget == 0
        || next_pos == 0
        || all_ids.len() != next_pos + 1
        || st.graph != Some(true)
        || st.pos != next_pos
        || !crate::gpu::cuda_active()
        || !*ON.get_or_init(|| std::env::var("CMF_HY4_SPEC").as_deref() != Ok("0"))
    {
        return None;
    }
    let fixed = *FIXED.get_or_init(|| std::env::var("CMF_HY4_DRAFTS").ok()?.trim().parse().ok().map(|k: usize| k.min(MOST)));
    let (token, start) = (all_ids[next_pos], std::time::Instant::now());
    // the pass that leaves the sparse layers' dense range starts at its end: before it their K/V rows are read, past it no more written
    let room = if next_pos < cfg.candidate { cfg.candidate - next_pos } else { usize::MAX };
    let most = MOST.min(budget).min(room - 1);
    // the first round after a prompt makes what the others find ready: its time says nothing about them
    let (first_round, range) = (st.spec.end != next_pos, usize::from(next_pos >= cfg.candidate));
    let plain = ONE_ROW.lock().unwrap()[range];
    let mut drafts = Vec::new();
    // what followed the last tokens where the text had them before
    let before = if g.dfly.is_some() { nc_lookup_continuation(all_ids, 3, most) } else { Vec::new() };
    if g.dfly.is_some() {
        // alone only while the answer copies a stretch: else the drafter knows more
        if st.spec.wide {
            drafts.clone_from(&before);
        }
    } else {
        let r = &mut st.spec.repeats;
        r.look(all_ids, most);
        // a small card fetches the experts of every drafted row over the bus
        drafts.extend_from_slice(&r.guess[..fixed.unwrap_or_else(|| r.worth(Repeats::share(plain.ms))).min(r.guess.len())]);
    }
    let (looked_up, mut made, mut same, mut drew) = (!drafts.is_empty(), 0, 0, false);
    let mut guessed: Vec<(u32, f32)> = Vec::new();
    #[cfg(feature = "cuda")]
    let beside = common::passes(g, cfg).map_or(0, |p| p.others(st));
    #[cfg(not(feature = "cuda"))]
    let beside = 0usize;
    #[cfg(feature = "cuda")]
    let look_again = fixed.is_none() && beside == 0 && !first_round && plain.due > 0;
    #[cfg(feature = "cuda")]
    if let (false, Some(d), true) = (looked_up || look_again, &g.dfly, most > 0 && fixed != Some(0) && !(fixed.is_none() && st.spec.pace.sits_out())) {
        drew = true;
        // alone, all in the tokens the same time gives otherwise: with the drafter so far or without it, whichever is faster
        let alone = (beside == 0 && plain.ms > 0.0).then(|| DRAFT_COST.lock().unwrap()[range].cost.times()).flatten().map(|t| {
            let speed = st.spec.pace.speed().max(1.0 / plain.ms);
            [(t[0] - plain.ms).max(t[1]) * speed, t[1] * speed, t[2] * speed, t[3] * speed]
        });
        let (row, draft, step) = if let Some([_, row, step, draft]) = alone { (row, draft, step) } else {
            let cost = DRAFT_COST.lock().unwrap()[range].cost;
            let (row, draft, step) = cost.shares();
            // in a pass with others a token costs a part of its time, and a draft as much as before
            let dear = if beside > 0 { (cost.row_beside(beside) / row).max(1.0) } else { 1.0 };
            (row * dear, draft * dear, step * dear)
        };
        let (mut chance, sure) = (1.0f32, if fixed.is_none() { st.spec.trust.factor() } else { 1.0 });
        let (mut told, mut said): (Vec<f32>, Vec<f32>) = Default::default();
        let got = d.draft(g, cfg, st, token, fixed.unwrap_or(MOST).min(most), |d| {
            let (at, mut p) = (d.len() - 1, d[d.len() - 1].1);
            if fixed.is_none() && same == at && before.get(at) == Some(&d[at].0) {
                // the text and the drafter say the same: half the doubt
                same += 1;
                p = 1.0 - (1.0 - p) * 0.5;
            }
            said.push(p);
            chance *= (p * sure).min(1.0);
            told.push(chance);
            fixed.is_some() || chance >= (row + draft) / 0.75
        });
        made = got.len();
        if made > told.len() {
            said.push(got[made - 1].1);
            told.push(chance * (got[made - 1].1 * sure).min(1.0));
        }
        let n = match (made > 0 && fixed.is_none(), alone) {
            (true, Some([first, ..])) => drafts_worth(&told, first, row, step),
            (true, None) if told[0] <= row => 0,
            (true, None) => DraftCost::worth(&told, row, step),
            (false, _) => made,
        };
        drafts.extend(got[..n].iter().map(|d| d.0));
        guessed = got.iter().map(|d| d.0).zip(said).collect();
        // the drafter followed the text all the way: the text goes on alone
        if n >= 3 && same >= n && n == made && told[n - 1] >= 0.6 {
            drafts.extend_from_slice(&before[n..]);
        }
    }
    let draft_ms = start.elapsed().as_secs_f32() * 1e3;
    let k = drafts.len();
    let ids: Vec<u32> = std::iter::once(token).chain(drafts.iter().copied()).collect();
    let (check, mut rows) = (std::time::Instant::now(), Vec::new());
    let h = step_rows(g, layers, cfg, st, &ids, &mut rows, pool)?;
    let vocab = g.lm_head.rows();
    let mut pick = pick;
    let (mut accepted, mut bonus) = (Vec::with_capacity(k), 0);
    for (i, row) in rows.chunks_exact(vocab).enumerate() {
        let t = match pick.as_mut() {
            Some(draw) => draw(row, &accepted),
            None => crate::sampler::argmax(row),
        };
        if i < k && t == drafts[i] && !is_stop(t) {
            accepted.push(t);
        } else {
            bonus = t;
            break;
        }
    }
    let a = accepted.len();
    if a < k {
        // what did not hold is written over by the next pass
        st.pos = next_pos + a + 1;
        st.tokens.truncate(st.pos);
        #[cfg(feature = "cuda")]
        for li in 0..layers.len() {
            crate::gpu_cuda::kv_set_stored(st.kv_id(), li, st.pos);
        }
    }
    let ms = check.elapsed().as_secs_f32() * 1e3;
    past_dense(st, cfg, next_pos);
    st.tail = g.dfly.is_some().then(|| Tail { pos: st.pos, row: a, hidden: rms_w(&h[a * cfg.dim..(a + 1) * cfg.dim], &g.norm, cfg.eps) });
    st.spec.wide = k >= 5 && a == k && (looked_up || same >= 3);
    if !guessed.is_empty() {
        // the round's own tokens, one more than its drafts, say what became of the guesses
        let own = accepted.iter().chain(std::iter::once(&bonus));
        let held = guessed.iter().zip(own).take_while(|(g, t)| g.0 == **t).count();
        // where every token at hand was guessed, the guess after them has not been tried
        let tried = guessed.len().min(a + 1);
        st.spec.trust.add(guessed[..tried].iter().map(|g| g.1), held);
    }
    if looked_up {
        if g.dfly.is_none() && beside == 0 {
            Repeats::add(k, ms, plain.ms);
        }
    } else if beside == 0 && !first_round {
        // what a round costs is read off rounds of one's own
        let (mut one, mut cost) = (ONE_ROW.lock().unwrap(), DRAFT_COST.lock().unwrap());
        let (cost, one) = (&mut cost[range], &mut one[range]);
        if k == 0 && st.spec.one {
            one.add(ms);
            cost.beside(one.ms);
        }
        // the first draft of all loads the drafter's kernels
        static LOADED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if drew && LOADED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            cost.add(k, ms, made, draft_ms, a + 1);
            st.spec.pace.add(ms + draft_ms, a + 1, one.ms);
        }
    }
    if k > 0 {
        ONE_ROW.lock().unwrap()[range].pass();
    }
    st.spec.one = k == 0;
    st.spec.end = st.pos;
    tracing::debug!(
        "{ARCH_NAME}: {k} drafts of {made} ({}) in {draft_ms:.1} ms, {a} held, check {:.1} ms",
        if looked_up { "text" } else if same > 0 { "drafter and text" } else { "drafter" },
        check.elapsed().as_secs_f32() * 1e3
    );
    Some(crate::nemochonk::SpecRound { drafted: k, accepted, logits: Vec::new(), bonus: Some(bonus) })
}

fn inv_freq(theta: f64, rope: usize) -> Vec<f32> {
    (0..rope / 2).map(|i| (1.0 / theta.powf(2.0 * i as f64 / rope as f64)) as f32).collect()
}

/// A model's parts, the same for every conversation, and a fresh state.
pub type Loaded = (Arc<Globals>, Arc<Vec<Layer>>, Arc<Cfg>, State);

/// The parts are shared by the conversations of a server: the card's plan goes by their addresses, so a copy for each
/// would have it built anew at every turn from one to another.
pub fn load(model: &Arc<CmfModel>, arch: &ModelArch) -> Result<Loaded, CmfError> {
    type Parts = (std::sync::Weak<Globals>, std::sync::Weak<Vec<Layer>>, std::sync::Weak<Cfg>);
    static LOADED: std::sync::Mutex<Vec<(u64, Parts)>> = std::sync::Mutex::new(Vec::new());
    reserve(model, 1);
    // (1.7 GB of the 4-bit file: places for experts, or room for a conversation more)
    crate::gpu::note_packed_codes();
    let mut all = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    all.retain(|(_, p)| p.0.strong_count() > 0);
    let held = all.iter().find(|(uid, _)| *uid == model.uid()).and_then(|(_, p)| Some((p.0.upgrade()?, p.1.upgrade()?, p.2.upgrade()?)));
    let (g, layers, cfg) = match held {
        Some(p) => p,
        None => {
            let (g, layers, cfg) = parts(model, arch)?;
            let p = (Arc::new(g), Arc::new(layers), Arc::new(cfg));
            all.push((model.uid(), (Arc::downgrade(&p.0), Arc::downgrade(&p.1), Arc::downgrade(&p.2))));
            p
        }
    };
    let mut state = State { pos: 0, tokens: Vec::new(), layers: Vec::new(), sequence_id: 0, graph: None, pics: None, tail: None, spec: SpecState::default(), failed: false };
    state.reset(layers.len());
    Ok((g, layers, cfg, state))
}

fn parts(model: &Arc<CmfModel>, arch: &ModelArch) -> Result<(Globals, Vec<Layer>, Cfg), CmfError> {
    let prov = model.header.provenance.as_ref().and_then(|p| p.get("hy4_flash")).ok_or_else(|| err("header has no hy4_flash record"))?;
    let tc = prov.get("text_config").ok_or_else(|| err("no text_config"))?;
    let u = |k: &str| -> Result<usize, CmfError> {
        tc.get(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| err(format!("text_config.{k}")))
    };
    let fl = |k: &str, d: f64| tc.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
    if prov.get("rope_layout").and_then(|v| v.as_str()) != Some("half_split") {
        return Err(err("the file's rotary layout is not the converter's half-split one"));
    }
    let mla = arch.mla.as_ref().ok_or_else(|| err("missing MLA geometry"))?;
    let (rope, nope, v, lora) = (mla.qk_rope_head_dim, mla.qk_nope_head_dim, mla.v_head_dim, mla.kv_lora_rank);
    let theta = |lt: &str, d: f64| tc["rope_parameters"][lt]["rope_theta"].as_f64().unwrap_or(d);
    let cfg = Cfg {
        dim: arch.hidden_size,
        hc: u("hc_mult")?,
        eps: arch.rms_norm_eps,
        hc_eps: fl("hc_eps", 1e-6) as f32,
        mag: fl("hc_magnitude", 2.0) as f32,
        rope,
        nope,
        v,
        lora,
        scale: ((rope + nope) as f32).sqrt().recip(),
        // `CMF_HY4_WINDOW=<n>`: another sliding window for both paths (a check)
        window: std::env::var("CMF_HY4_WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(u("sliding_window")?),
        invf_swa: inv_freq(theta("sliding_attention", 1e4), rope),
        invf_dsa: inv_freq(theta("deepseek_sparse_attention", 1e7), rope),
        ix_nh: u("compressed_indexer_num_attention_heads")?,
        ix_hd: u("compressed_indexer_head_dim")?,
        ratio: u("compressed_indexer_compress_ratio")?,
        group_topk: u("compressed_indexer_group_topk")?,
        candidate: u("compressed_indexer_group_topk")? * u("compressed_indexer_compress_ratio")?,
        top_k: u("num_experts_per_tok")?,
        route_scale: fl("routed_scaling_factor", 1.0) as f32,
        limit: fl("swiglu_limit", 0.0) as f32,
        latent: u("routed_expert_hidden_size")?,
        pad_id: u("engram_pad_id")? as u32,
        image_id: prov.get("image_token_id").and_then(|v| v.as_u64()).unwrap_or(120120) as u32,
        video_id: prov.get("video_token_id").and_then(|v| v.as_u64()).unwrap_or(120124) as u32,
        max_ngram: u("engram_max_ngram_size")?,
        n_per_ngram: u("engram_n_head_per_ngram")?,
    };
    let layer_types: Vec<&str> = tc["layer_types"].as_array().ok_or_else(|| err("layer_types"))?.iter().map(|v| v.as_str().unwrap_or("")).collect();
    let mlp_types: Vec<&str> = tc["mlp_layer_types"].as_array().ok_or_else(|| err("mlp_layer_types"))?.iter().map(|v| v.as_str().unwrap_or("")).collect();
    let hs = f(model, "model.hc_head.scale")?;
    let globals = Globals {
        model: model.clone(),
        embed: t(model, "model.embed_tokens.weight")?,
        lm_head: t(model, "lm_head.weight")?,
        norm: f(model, "model.norm.weight")?,
        head_fn: f(model, "model.hc_head.fn")?,
        head_base: f(model, "model.hc_head.base")?,
        head_scale: *hs.first().ok_or_else(|| err("hc_head.scale"))?,
        dfly: Dfly::load(model, prov, layer_count(tc)).unwrap_or_else(|e| {
            tracing::warn!("hy_v4_flash: the file's drafter stays out: {e}");
            None
        }),
    };
    let n_exp = arch.moe.as_ref().map_or(0, |m| m.num_experts);
    let hc = cfg.hc;
    let mut layers = Vec::with_capacity(arch.num_layers);
    // 48 rows a token out of 61 GB of Engram tables: by default the kernel reads 128 KB around each, 8 GB for a prompt of a
    // thousand tokens on a host that does not hold the file (`CMF_HY4_ENGRAM_ADVISE=0`: so again)
    if std::env::var("CMF_HY4_ENGRAM_ADVISE").as_deref() != Ok("0") {
        crate::expert_store::advise_random(model, |n| n.contains("engram.table"));
    }
    for li in 0..arch.num_layers {
        let p = format!("model.layers.{li}.");
        let hc_of = |kind: &str| -> Result<Hc, CmfError> {
            let s = f(model, &format!("{p}{kind}.scale"))?;
            if s.len() != 2 {
                return Err(err(format!("{p}{kind}.scale has {} values", s.len())));
            }
            Ok(Hc { function: f(model, &format!("{p}{kind}.fn"))?, base: f(model, &format!("{p}{kind}.base"))?, scale: [s[0], s[1]] })
        };
        let a = format!("{p}self_attn.");
        let sliding = layer_types.get(li).copied() == Some("sliding_attention");
        let q_b = t(model, &format!("{a}q_b_proj.weight"))?;
        let nh = q_b.rows() / (rope + nope);
        let indexer = if sliding {
            None
        } else {
            let i = format!("{a}indexer.");
            Some(Indexer {
                q: t(model, &format!("{i}query_projection.weight"))?,
                hw: f(model, &format!("{i}head_weight_projection.weight"))?,
                tk: f(model, &format!("{i}token_key_projection.weight"))?,
                tk_norm: f(model, &format!("{i}token_key_norm.weight"))?,
                kv: f(model, &format!("{i}key_value_projection.weight"))?,
                kg: f(model, &format!("{i}key_gate_projection.weight"))?,
                k_norm: f(model, &format!("{i}key_norm.weight"))?,
                ape: f(model, &format!("{i}intra_group_ape"))?,
            })
        };
        let attn = Attn {
            q_a: t(model, &format!("{a}q_a_proj.weight"))?,
            q_a_norm: f(model, &format!("{a}q_a_layernorm.weight"))?,
            q_b,
            kv_a: t(model, &format!("{a}kv_a_proj_with_mqa.weight"))?,
            kv_a_norm: f(model, &format!("{a}kv_a_layernorm.weight"))?,
            kv_b: t(model, &format!("{a}kv_b_proj.weight"))?,
            gate: t(model, &format!("{a}gate_proj.weight"))?,
            o: t(model, &format!("{a}o_proj.weight"))?,
            post_norm: f(model, &format!("{a}post_proj_norm.weight"))?,
            sinks: f(model, &format!("{a}sinks"))?,
            nh,
            sliding,
            indexer,
            kvb_f32: std::sync::OnceLock::new(),
        };
        let m = format!("{p}mlp.");
        let ffn = if mlp_types.get(li).copied() == Some("dense") {
            Ffn::Dense {
                gate: t(model, &format!("{m}gate_proj.weight"))?,
                up: t(model, &format!("{m}up_proj.weight"))?,
                down: t(model, &format!("{m}down_proj.weight"))?,
                out_norm: f(model, &format!("{m}post_fc2_norm.weight"))?,
            }
        } else {
            // a `moe-defrag` cut with absent experts (CMF_DEFRAG_ABSENT) lacks
            // their tensors: they stay in the router's choice, add nothing, and
            // stand on the first present expert's tensors (never computed)
            let has = |e: usize| model.tensor(&format!("{m}experts.{e}.gate_proj.weight")).is_some();
            let first = (0..n_exp).map(|e| alias_of(li, e)).find(|&e| has(e)).ok_or_else(|| err(format!("layer {li}: no routed expert in the file")))?;
            let mut missing = vec![false; n_exp];
            let mut experts = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let mut src = alias_of(li, e);
                if !has(src) {
                    missing[e] = true;
                    src = first;
                }
                let x = format!("{m}experts.{src}.");
                experts.push([
                    t(model, &format!("{x}gate_proj.weight"))?,
                    t(model, &format!("{x}up_proj.weight"))?,
                    t(model, &format!("{x}down_proj.weight"))?,
                ]);
            }
            let bias = keep_mask(li, f(model, &format!("{m}gate.e_score_correction_bias"))?);
            let mut present = absent_mask(li, bias.len());
            if missing.iter().any(|&v| v) {
                let p = present.get_or_insert_with(|| vec![1.0; bias.len()]);
                for (pv, &mi) in p.iter_mut().zip(&missing) {
                    if mi {
                        *pv = 0.0;
                    }
                }
            }
            let bias_ext = present.as_ref().map(|p| bias.iter().chain(p).copied().collect());
            Ffn::Moe(Moe {
                router: f(model, &format!("{m}gate.weight"))?,
                bias,
                present,
                bias_ext,
                missing,
                down: t(model, &format!("{m}latent_down.weight"))?,
                up: t(model, &format!("{m}latent_up.weight"))?,
                shared: [
                    t(model, &format!("{m}shared_experts.gate_proj.weight"))?,
                    t(model, &format!("{m}shared_experts.up_proj.weight"))?,
                    t(model, &format!("{m}shared_experts.down_proj.weight"))?,
                ],
                out_norm: f(model, &format!("{m}combine_output_norm.weight"))?,
                experts,
            })
        };
        let engram = match tc.get("engram").and_then(|e| e.get(format!("{li}"))) {
            None => None,
            Some(meta) => {
                let d = format!("{p}engram.");
                let lid = meta["layer_id"].as_u64().ok_or_else(|| err("engram layer_id"))? as usize;
                let mult: Vec<u64> = meta["multipliers"].as_array().ok_or_else(|| err("engram multipliers"))?.iter().filter_map(|v| v.as_u64()).collect();
                let moduli: Vec<u64> = tc["engram_layer_head_vocab_sizes"][format!("{lid}")]
                    .as_array()
                    .ok_or_else(|| err("engram head vocab sizes"))?
                    .iter()
                    .flat_map(|o| o.as_array().into_iter().flatten().filter_map(|v| v.as_u64()))
                    .collect();
                let mut offsets = Vec::with_capacity(moduli.len());
                let mut acc = 0u64;
                for &mo in &moduli {
                    offsets.push(acc);
                    acc += mo;
                }
                let te = model.tensor(&format!("{d}table")).ok_or_else(|| err(format!("{d}table")))?;
                if te.shape.len() != 2 || te.shape[0] as u64 != acc {
                    return Err(err(format!("{d}table rows {:?} != {acc}", te.shape)));
                }
                let hd = te.shape[1];
                let lb = model.tensor_bytes(&format!("{d}lookup"))?;
                let lookup = lb.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
                Some(Engram {
                    table: format!("{d}table"),
                    table_scale: format!("{d}table_scale"),
                    hd,
                    lookup,
                    mult,
                    moduli,
                    offsets,
                    head_norms: f(model, &format!("{d}head_norms"))?,
                    key: (0..hc).map(|j| t(model, &format!("{d}key_projs.{j}.weight"))).collect::<Result<_, _>>()?,
                    key_b: (0..hc).map(|j| f(model, &format!("{d}key_projs.{j}.bias"))).collect::<Result<_, _>>()?,
                    value: t(model, &format!("{d}value_proj.weight"))?,
                    value_b: f(model, &format!("{d}value_proj.bias"))?,
                    norm_key: (0..hc).map(|j| f(model, &format!("{d}norm_key.{j}.weight"))).collect::<Result<_, _>>()?,
                    norm_query: (0..hc).map(|j| f(model, &format!("{d}norm_query.{j}.weight"))).collect::<Result<_, _>>()?,
                    gamma: f(model, &format!("{d}pre_gamma"))?,
                    hc_scales: f(model, &format!("{d}hc_scales"))?,
                })
            }
        };
        layers.push(Layer {
            attn_hc: hc_of("attn_hc")?,
            ffn_hc: hc_of("ffn_hc")?,
            input_norm: f(model, &format!("{p}input_layernorm.weight"))?,
            post_norm: f(model, &format!("{p}post_attention_layernorm.weight"))?,
            attn,
            ffn,
            engram,
        });
    }
    warm_engram(model, &layers, false);
    // the card's banks are filled plane by plane, the file goes by expert
    if std::env::var("CMF_HY4_READ_COLD").as_deref() != Ok("0") {
        crate::gpu::read_cold_banks(model.uid());
    }
    Ok((globals, layers, cfg))
}

impl Engram {
    /// The table rows (one per hash head) of the n-gram ending at `pos`.
    pub fn rows(&self, tokens: &[u32], pos: usize, cfg: &Cfg) -> Vec<u64> {
        let table = self.lookup.len();
        let comp = |p: Option<usize>| -> u64 {
            let t = p.map_or(cfg.pad_id, |p| tokens[p]) as usize;
            let t = if t < table { t } else { cfg.pad_id as usize };
            self.lookup[t] as u64
        };
        let mixed: Vec<u64> = (0..cfg.max_ngram).map(|k| comp(pos.checked_sub(k)).wrapping_mul(self.mult[k])).collect();
        let mut out = Vec::with_capacity(self.moduli.len());
        for n in 2..=cfg.max_ngram {
            let mut mix = mixed[0];
            for m in &mixed[1..n] {
                mix ^= *m;
            }
            let o0 = (n - 2) * cfg.n_per_ngram;
            for h in 0..cfg.n_per_ngram {
                out.push(self.offsets[o0 + h] + mix % self.moduli[o0 + h]);
            }
        }
        out
    }

    /// The looked-up memory `[heads · hd]`: every row decoded (bf16 of
    /// e4m3 times its scale, the reference's round trip) and RMS-normed.
    pub fn memory(&self, model: &CmfModel, rows: &[u64]) -> Result<Vec<f32>, CmfError> {
        let tab = model.tensor_bytes(&self.table)?;
        let sc = model.tensor_bytes(&self.table_scale)?;
        let hd = self.hd;
        let mut out = Vec::with_capacity(rows.len() * hd);
        for (h, &r) in rows.iter().enumerate() {
            let r = r as usize;
            let s = f32::from_bits((u16::from_le_bytes([sc[2 * r], sc[2 * r + 1]]) as u32) << 16);
            let row: Vec<f32> = tab[r * hd..(r + 1) * hd].iter().map(|&b| bf16_round(e4m3(b) * s)).collect();
            out.extend(rms_w(&row, &self.head_norms[h * hd..(h + 1) * hd], ENGRAM_EPS));
        }
        Ok(out)
    }

    /// Add the Engram residual to the `hc` streams.
    pub fn apply(&self, streams: &mut [f32], mem: &[f32], cfg: &Cfg, pool: Option<&Pool>) {
        let dim = cfg.dim;
        let mut value = vec![0f32; dim];
        self.value.matvec(mem, &mut value, pool);
        for (v, b) in value.iter_mut().zip(&self.value_b) {
            *v += b;
        }
        rms_plain(&mut value, ENGRAM_EPS);
        for (v, g) in value.iter_mut().zip(&self.gamma) {
            *v *= g;
        }
        let inv = (dim as f32).sqrt().recip();
        for j in 0..cfg.hc {
            let mut k = vec![0f32; dim];
            self.key[j].matvec(mem, &mut k, pool);
            for (v, b) in k.iter_mut().zip(&self.key_b[j]) {
                *v += b;
            }
            let k = rms_w(&k, &self.norm_key[j], ENGRAM_EPS);
            let s = &mut streams[j * dim..(j + 1) * dim];
            let q = rms_w(s, &self.norm_query[j], ENGRAM_EPS);
            let g = k.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() * inv;
            let g = g.abs().max(1e-6).sqrt() * g.signum() * (g != 0.0) as u8 as f32;
            let gate = sigmoid(g);
            let hs = &self.hc_scales[j * dim..(j + 1) * dim];
            for ((x, &m), &c) in s.iter_mut().zip(&value).zip(hs) {
                *x += gate * m + c * m;
            }
        }
    }
}

/// The groups a sparse query recalls past `cfg.candidate` positions:
/// the `group_topk − 1` best complete groups before its own, then its own.
fn select_groups(ix: &Indexer, ls: &LayerState, x: &[f32], q_resid: &[f32], (pos, at): (usize, [i32; 3]), cfg: &Cfg, pool: Option<&Pool>) -> Vec<usize> {
    let (ih, id) = (cfg.ix_nh, cfg.ix_hd);
    let own = pos / cfg.ratio;
    let mut iq = vec![0f32; ih * id];
    ix.q.matvec(q_resid, &mut iq, pool);
    for h in 0..ih {
        rope_half(&mut iq[h * id + id - cfg.rope..(h + 1) * id], &cfg.invf_dsa, at);
    }
    let hscale = (ih as f32).sqrt().recip() * (id as f32).sqrt().recip();
    let hw: Vec<f32> = (0..ih).map(|h| ix.hw[h * cfg.dim..(h + 1) * cfg.dim].iter().zip(x).map(|(a, b)| a * b).sum::<f32>() * hscale).collect();
    let n = own.min(ls.gkeys.len() / id);
    let mut scored: Vec<(usize, f32)> = (0..n)
        .map(|g| {
            let k = &ls.gkeys[g * id..(g + 1) * id];
            let s = (0..ih)
                .map(|h| {
                    let d = iq[h * id..(h + 1) * id].iter().zip(k).map(|(a, b)| a * b).sum::<f32>();
                    hw[h] * d.max(0.0)
                })
                .sum::<f32>();
            (g, s)
        })
        .collect();
    let keep = (cfg.group_topk - 1).min(scored.len());
    scored.sort_unstable_by(|(ga, sa), (gb, sb)| sb.partial_cmp(sa).unwrap_or(std::cmp::Ordering::Equal).then(ga.cmp(gb)));
    scored.truncate(keep);
    let mut out: Vec<usize> = scored.into_iter().map(|(g, _)| g).collect();
    out.push(own);
    out
}

/// Pool the just-completed group `g` of a sparse layer's token keys into its
/// key: `Σ_slot softmax_slot(kg·k + ape) ⊙ (kv·k)`, normed, rotated at the
/// group's first position.
fn pool_group(ix: &Indexer, ls: &mut LayerState, g: usize, at: [i32; 3], cfg: &Cfg) {
    let id = cfg.ix_hd;
    let r = cfg.ratio;
    let mut vals = vec![0f32; r * id];
    let mut gates = vec![0f32; r * id];
    for s in 0..r {
        let k = &ls.tkeys[(g * r + s) * id..(g * r + s + 1) * id];
        for d in 0..id {
            vals[s * id + d] = ix.kv[d * id..(d + 1) * id].iter().zip(k).map(|(a, b)| a * b).sum();
            gates[s * id + d] = ix.kg[d * id..(d + 1) * id].iter().zip(k).map(|(a, b)| a * b).sum::<f32>() + ix.ape[s * id + d];
        }
    }
    let mut pooled = vec![0f32; id];
    for d in 0..id {
        let mx = (0..r).map(|s| gates[s * id + d]).fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = (0..r).map(|s| (gates[s * id + d] - mx).exp()).sum();
        pooled[d] = (0..r).map(|s| (gates[s * id + d] - mx).exp() / z * vals[s * id + d]).sum();
    }
    let mut key = rms_w(&pooled, &ix.k_norm, cfg.eps);
    rope_half(&mut key[id - cfg.rope..], &cfg.invf_dsa, at);
    ls.gkeys.extend_from_slice(&key);
}

impl Attn {
    fn kvb(&self) -> &[f32] {
        self.kvb_f32.get_or_init(|| {
            let (rows, cols) = (self.kv_b.rows(), self.kv_b.cols());
            let mut v = vec![0f32; rows * cols];
            for (r, row) in v.chunks_exact_mut(cols).enumerate() {
                self.kv_b.row_f32(r, row);
            }
            v
        })
    }

    fn forward(&self, x: &[f32], ls: &mut LayerState, pos: usize, pics: Option<&Media>, cfg: &Cfg, pool: Option<&Pool>) -> Vec<f32> {
        let at = place_of(pics, pos);
        let (nh, rope, nope, vd, lora) = (self.nh, cfg.rope, cfg.nope, cfg.v, cfg.lora);
        let hd = rope + nope;
        let invf = if self.sliding { &cfg.invf_swa } else { &cfg.invf_dsa };
        let mut qa = vec![0f32; self.q_a.rows()];
        self.q_a.matvec(x, &mut qa, pool);
        let q_resid = rms_w(&qa, &self.q_a_norm, cfg.eps);
        let mut q = vec![0f32; nh * hd];
        self.q_b.matvec(&q_resid, &mut q, pool);
        let mut kv = vec![0f32; lora + rope];
        self.kv_a.matvec(x, &mut kv, pool);
        let lat = rms_w(&kv[..lora], &self.kv_a_norm, cfg.eps);
        let mut kr = kv[lora..].to_vec();
        rope_half(&mut kr, invf, at);
        for h in 0..nh {
            rope_half(&mut q[h * hd..h * hd + rope], invf, at);
        }
        ls.lat.extend_from_slice(&lat);
        ls.kr.extend_from_slice(&kr);
        let mut gate = vec![0f32; nh * vd];
        self.gate.matvec(x, &mut gate, pool);

        // the positions this query attends to
        let n_have = ls.lat.len() / lora;
        let positions: Vec<usize> = if self.sliding {
            let lo = (pos + 1).saturating_sub(cfg.window);
            (lo..=pos).collect()
        } else {
            let ix = self.indexer.as_ref().expect("a sparse layer has its indexer");
            let mut tk = vec![0f32; cfg.ix_hd];
            for (d, o) in tk.iter_mut().enumerate() {
                *o = ix.tk[d * cfg.dim..(d + 1) * cfg.dim].iter().zip(x).map(|(a, b)| a * b).sum();
            }
            let tk = rms_w(&tk, &ix.tk_norm, cfg.eps);
            ls.tkeys.extend_from_slice(&tk);
            if (pos + 1) % cfg.ratio == 0 {
                let g = pos / cfg.ratio;
                pool_group(ix, ls, g, place_of(pics, g * cfg.ratio), cfg);
            }
            if pos < cfg.candidate {
                (0..=pos).collect()
            } else {
                let mut p = Vec::with_capacity(cfg.candidate);
                for g in select_groups(ix, ls, x, &q_resid, (pos, at), cfg, pool) {
                    for s in g * cfg.ratio..((g + 1) * cfg.ratio).min(pos + 1) {
                        p.push(s);
                    }
                }
                p
            }
        };
        let kvb = self.kvb();
        let mut merged = vec![0f32; nh * vd];
        let base = ls.base;
        debug_assert!(n_have + base > pos);
        let head = |h: usize, out: &mut [f32]| {
            let qh = &q[h * hd..(h + 1) * hd];
            let wk = &kvb[h * (nope + vd) * lora..(h * (nope + vd) + nope) * lora];
            let wv = &kvb[(h * (nope + vd) + nope) * lora..(h + 1) * (nope + vd) * lora];
            // absorbed query over the latent
            let mut ql = vec![0f32; lora];
            for r in 0..nope {
                let qv = qh[rope + r];
                for (o, &w) in ql.iter_mut().zip(&wk[r * lora..(r + 1) * lora]) {
                    *o += qv * w;
                }
            }
            let scores: Vec<f32> = positions
                .iter()
                .map(|&p| {
                    let i = p - base;
                    let l = &ls.lat[i * lora..(i + 1) * lora];
                    let k = &ls.kr[i * rope..(i + 1) * rope];
                    (ql.iter().zip(l).map(|(a, b)| a * b).sum::<f32>() + qh[..rope].iter().zip(k).map(|(a, b)| a * b).sum::<f32>()) * cfg.scale
                })
                .collect();
            let sink = self.sinks[h];
            let mx = scores.iter().copied().fold(sink, f32::max);
            let z = scores.iter().map(|&s| (s - mx).exp()).sum::<f32>() + (sink - mx).exp();
            let mut ol = vec![0f32; lora];
            for (&p, &s) in positions.iter().zip(&scores) {
                let w = (s - mx).exp() / z;
                let i = p - base;
                for (o, &l) in ol.iter_mut().zip(&ls.lat[i * lora..(i + 1) * lora]) {
                    *o += w * l;
                }
            }
            for (d, o) in out.iter_mut().enumerate() {
                *o = wv[d * lora..(d + 1) * lora].iter().zip(&ol).map(|(a, b)| a * b).sum();
            }
        };
        match pool {
            Some(p) => {
                let ptr = merged.as_mut_ptr() as usize;
                p.run_rows(nh, &|a, b| {
                    for h in a..b {
                        // SAFETY: each head writes its own disjoint vd-wide slice
                        let out = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(h * vd), vd) };
                        head(h, out);
                    }
                });
            }
            None => {
                for (h, out) in merged.chunks_mut(vd).enumerate() {
                    head(h, out);
                }
            }
        }
        for (m, g) in merged.iter_mut().zip(&gate) {
            *m *= sigmoid(*g);
        }
        let mut out = vec![0f32; cfg.dim];
        self.o.matvec(&merged, &mut out, pool);
        // a sliding layer forgets what left its window
        if self.sliding && ls.lat.len() / lora > 2 * cfg.window {
            let drop = ls.lat.len() / lora - cfg.window;
            ls.lat.drain(..drop * lora);
            ls.kr.drain(..drop * rope);
            ls.base += drop;
        }
        rms_w(&out, &self.post_norm, cfg.eps)
    }
}

fn swiglu(g: &mut [f32], u: &[f32], limit: f32) {
    for (a, &b) in g.iter_mut().zip(u) {
        let (ga, ub) = if limit > 0.0 { (a.min(limit), b.clamp(-limit, limit)) } else { (*a, b) };
        *a = ga / (1.0 + (-ga).exp()) * ub;
    }
}

fn dense(gate: &QTensor, up: &QTensor, down: &QTensor, x: &[f32], limit: f32, pool: Option<&Pool>) -> Vec<f32> {
    let mut g = vec![0f32; gate.rows()];
    let mut u = vec![0f32; up.rows()];
    gate.matvec(x, &mut g, pool);
    up.matvec(x, &mut u, pool);
    swiglu(&mut g, &u, limit);
    let mut out = vec![0f32; down.rows()];
    down.matvec(&g, &mut out, pool);
    out
}

impl Moe {
    /// The selected experts and their mixing weights.
    pub fn route(&self, x: &[f32], cfg: &Cfg) -> Vec<(usize, f32)> {
        let dim = cfg.dim;
        let ne = self.bias.len();
        let scores: Vec<f32> = (0..ne).map(|e| sigmoid(self.router[e * dim..(e + 1) * dim].iter().zip(x).map(|(a, b)| a * b).sum())).collect();
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_unstable_by(|&a, &b| (scores[b] + self.bias[b]).partial_cmp(&(scores[a] + self.bias[a])).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        order.truncate(cfg.top_k);
        let sum: f32 = order.iter().map(|&e| scores[e]).sum::<f32>() + 1e-20;
        order.into_iter().map(|e| (e, scores[e] / sum * cfg.route_scale * self.present.as_ref().map_or(1.0, |p| p[e]))).collect()
    }

    fn forward(&self, x: &[f32], cfg: &Cfg, pool: Option<&Pool>) -> Vec<f32> {
        let picks = self.route(x, cfg);
        let mut lat = vec![0f32; cfg.latent];
        self.down.matvec(x, &mut lat, pool);
        let mut acc = vec![0f32; cfg.latent];
        for &(e, w) in &picks {
            if w == 0.0 {
                continue;
            }
            let [g, u, d] = &self.experts[e];
            let y = dense(g, u, d, &lat, cfg.limit, pool);
            for (a, v) in acc.iter_mut().zip(&y) {
                *a += w * v;
            }
        }
        let mut routed = vec![0f32; cfg.dim];
        self.up.matvec(&acc, &mut routed, pool);
        let sh = dense(&self.shared[0], &self.shared[1], &self.shared[2], x, 0.0, pool);
        for (r, s) in routed.iter_mut().zip(&sh) {
            *r += s;
        }
        rms_w(&routed, &self.out_norm, cfg.eps)
    }
}

/// `CMF_HY4_DUMP=<dir>,<pos>,<pos>…`: the host stack writes every layer's
/// attention output and streams at those positions (`<dir>/<kind>_l<li>_p<pos>.f32`),
/// for a layer-by-layer diff against the reference.
fn dump(li: usize, pos: usize, kind: &str, v: &[f32]) {
    static CFG: std::sync::OnceLock<Option<(String, Vec<usize>)>> = std::sync::OnceLock::new();
    let cfg = CFG.get_or_init(|| {
        let s = std::env::var("CMF_HY4_DUMP").ok()?;
        let mut it = s.split(',');
        let dir = it.next()?.to_string();
        Some((dir, it.filter_map(|p| p.parse().ok()).collect()))
    });
    if let Some((dir, ps)) = cfg {
        if ps.contains(&pos) {
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{dir}/{kind}_l{li}_p{pos}.f32"), b);
        }
    }
}

/// One routed FFN's SFq calibration rows (`capture`): the latent input of
/// every captured token (f16, `latent` wide), its `top_k` picks and their
/// mixing weights, as the forward routes them.
pub struct CapLayer {
    pub li: usize,
    pub x: Vec<u16>,
    pub picks: Vec<u16>,
    pub w: Vec<f32>,
}

impl Moe {
    /// The picks and mixing weights from the router's logits (`route`'s rule).
    fn route_logits(&self, logits: &[f32], cfg: &Cfg) -> Vec<(usize, f32)> {
        let ne = self.bias.len();
        let scores: Vec<f32> = logits[..ne].iter().map(|&l| sigmoid(l)).collect();
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_unstable_by(|&a, &b| (scores[b] + self.bias[b]).partial_cmp(&(scores[a] + self.bias[a])).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        order.truncate(cfg.top_k);
        let sum: f32 = order.iter().map(|&e| scores[e]).sum::<f32>() + 1e-20;
        order.into_iter().map(|e| (e, scores[e] / sum * cfg.route_scale * self.present.as_ref().map_or(1.0, |p| p[e]))).collect()
    }
}

/// SFq calibration: every window through the card's prompt graph (CUDA
/// hybrid) with the capture armed; per routed FFN, the latent rows of the
/// window's tokens and the router's picks. A window is followed by one more
/// token so all of its own rows take the batch path. Each routed FFN's rows
/// of a window go to `sink` as they come; returns the tokens captured.
pub fn capture(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    windows: &[Vec<u32>],
    sink: &mut dyn FnMut(&CapLayer) -> Result<(), String>,
    mut nll: Option<&mut Vec<f32>>,
) -> Result<usize, String> {
    let moe: Vec<usize> = layers.iter().enumerate().filter(|(_, l)| matches!(l.ffn, Ffn::Moe(_))).map(|(i, _)| i).collect();
    let ne = layers.iter().find_map(|l| match &l.ffn {
        Ffn::Moe(m) => Some(m.bias.len()),
        _ => None,
    });
    let ne = ne.ok_or("no routed FFN")?;
    let dim = cfg.latent;
    let t0 = std::time::Instant::now();
    let mut done = 0usize;
    for (wi, w) in windows.iter().enumerate() {
        if w.is_empty() {
            continue;
        }
        if !crate::gpu::hy4_capture_begin(moe.len(), dim, ne) {
            return Err("the capture needs the CUDA backend (CMF_GPU=cuda)".into());
        }
        state.reset(layers.len());
        let mut ids = w.clone();
        ids.push(*w.last().unwrap());
        let mut lg = Vec::new();
        // with `nll`: the window's rows kept, every row's loss on its next token
        // (the last row of a window has none: NaN), in the order of the picks
        let taken = match nll.as_mut() {
            Some(out) => {
                let mut hrows = Vec::new();
                let t = prompt_rows(globals, layers, cfg, state, w, 0, None, Some(&mut hrows));
                if t == w.len() && hrows.len() == w.len() * cfg.dim {
                    out.extend(row_nll(globals, cfg, &hrows, w));
                    ids.len()
                } else {
                    t
                }
            }
            None => forward_prompt(globals, layers, cfg, state, &ids, 0, None, &mut lg),
        };
        let rows = crate::gpu::hy4_capture_take().ok_or("the capture lost its rows")?;
        if taken != ids.len() || rows.len() != moe.len() {
            return Err(format!("window {wi}: the card's prompt graph took {taken} of {} rows ({} routed FFNs captured)", ids.len(), rows.len()));
        }
        for (k, (lat, logits)) in rows.iter().enumerate() {
            let n = lat.len() / dim;
            if n < w.len() || logits.len() < n * ne {
                return Err(format!("window {wi}: layer {} captured {n} rows of {}", moe[k], w.len()));
            }
            let Ffn::Moe(m) = &layers[moe[k]].ffn else { unreachable!() };
            let mut o = CapLayer { li: moe[k], x: Vec::with_capacity(w.len() * dim), picks: Vec::with_capacity(w.len() * cfg.top_k), w: Vec::with_capacity(w.len() * cfg.top_k) };
            o.x.extend(lat[..w.len() * dim].iter().map(|&v| cortiq_core::quant::f32_to_f16(v)));
            for r in 0..w.len() {
                for (e, wt) in m.route_logits(&logits[r * ne..(r + 1) * ne], cfg) {
                    o.picks.push(e as u16);
                    o.w.push(wt);
                }
            }
            sink(&o)?;
        }
        done += w.len();
        tracing::info!("hy_v4_flash capture: window {}/{} ({done} tokens, {:.0} s)", wi + 1, windows.len(), t0.elapsed().as_secs_f64());
    }
    state.reset(layers.len());
    Ok(done)
}

/// Every row's loss on the window's next token from the stack's rows
/// (`hrows`, before the final norm); the last row NaN.
fn row_nll(globals: &Globals, cfg: &Cfg, hrows: &[f32], w: &[u32]) -> Vec<f32> {
    let (n, dim) = (w.len(), cfg.dim);
    let vocab = globals.lm_head.rows();
    let mut res = vec![f32::NAN; n];
    const B: usize = 64;
    let mut out = vec![0f32; B * vocab];
    let mut xs = vec![0f32; B * dim];
    let mut r0 = 0;
    while r0 + 1 < n {
        let b = B.min(n - 1 - r0);
        for j in 0..b {
            let x = rms_w(&hrows[(r0 + j) * dim..(r0 + j + 1) * dim], &globals.norm, cfg.eps);
            xs[j * dim..(j + 1) * dim].copy_from_slice(&x);
        }
        globals.lm_head.matmat(&xs[..b * dim], b, &mut out[..b * vocab], None);
        for j in 0..b {
            let row = &out[j * vocab..(j + 1) * vocab];
            let target = (w[r0 + j + 1] as usize).min(vocab - 1);
            let best = row.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v)) as f64;
            let den: f64 = row.iter().map(|&v| ((v as f64) - best).exp()).sum();
            res[r0 + j] = (den.ln() - (row[target] as f64 - best)) as f32;
        }
        r0 += b;
    }
    res
}

/// Fold the streams with `pre`.
fn fold(streams: &[f32], pre: &[f32], dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; dim];
    for (j, &p) in pre.iter().enumerate() {
        for (o, &s) in out.iter_mut().zip(&streams[j * dim..(j + 1) * dim]) {
            *o += p * s;
        }
    }
    out
}

/// Return `y` to every stream with its `post` weight.
fn expand(streams: &mut [f32], post: &[f32], y: &[f32], dim: usize) {
    for (j, &p) in post.iter().enumerate() {
        for (s, &v) in streams[j * dim..(j + 1) * dim].iter_mut().zip(y) {
            *s += p * v;
        }
    }
}

const GRAPH_CAP: usize = 1 << 20;

/// What the caches of a conversation are made of, in numbers a position: K and V of all sliding layers, of all sparse ones,
/// the indexer's latents and keys; the window, the sparse layers' dense range.
struct Caches {
    sliding: usize,
    sparse: usize,
    index: usize,
    window: usize,
    dense: usize,
}

impl Caches {
    fn of(model: &CmfModel) -> Option<Self> {
        let mla = model.header.arch.mla.as_ref()?;
        let tc = &model.header.provenance.as_ref()?["hy4_flash"]["text_config"];
        let u = |k: &str| tc[k].as_u64().map(|v| v as usize);
        let (window, ratio) = (u("sliding_window")?, u("compressed_indexer_compress_ratio")?);
        let id = u("compressed_indexer_head_dim")?;
        let hd = mla.qk_rope_head_dim + mla.qk_nope_head_dim;
        let mut me = Self { sliding: 0, sparse: 0, index: 0, window, dense: u("compressed_indexer_group_topk")? * ratio };
        for li in 0..model.header.arch.num_layers {
            let a = format!("model.layers.{li}.self_attn.");
            let nh = *model.tensor(&format!("{a}q_b_proj.weight"))?.shape.first()? / hd;
            let row = nh * (hd + mla.v_head_dim);
            if model.tensor(&format!("{a}indexer.token_key_norm.weight")).is_some() {
                me.sparse += row;
                me.index += mla.kv_lora_rank + mla.qk_rope_head_dim + id + id.div_ceil(ratio);
            } else {
                me.sliding += row;
            }
        }
        Some(me)
    }

    /// Bytes on a wgpu card, in f32: the sliding layers' rings of twice their window, the sparse layers' rows of their dense
    /// range, the indexer's caches of every position.
    fn wgpu(&self, positions: usize) -> u64 {
        4 * (self.sliding * (2 * self.window).next_power_of_two() + self.sparse * self.dense.min(positions.next_power_of_two()) + self.index * positions) as u64
    }

    /// Bytes on a CUDA card between its prompt's calls (`gpu_cuda::kv_trim`): K and V in f16, the sparse layers' only in their
    /// dense range, the indexer's in f32 and in powers of two.
    #[cfg(feature = "cuda")]
    fn cuda(&self, positions: usize) -> u64 {
        (2 * self.sliding * (self.window + 255) + (self.near() + self.index_of(self.dense)).max(self.index_of(positions))) as u64
    }

    #[cfg(feature = "cuda")]
    fn index_of(&self, positions: usize) -> usize {
        4 * self.index * positions.next_power_of_two().max(4096)
    }

    /// The sparse layers' K/V of a conversation in its dense range.
    #[cfg(feature = "cuda")]
    fn near(&self) -> usize {
        2 * self.sparse * (self.dense + (self.dense / 8).max(256))
    }
}

/// Bytes a conversation of `positions` keeps on a wgpu card.
pub fn talk_bytes(model: &CmfModel, positions: usize) -> Option<u64> {
    Some(Caches::of(model)?.wgpu(positions))
}

/// Room for `talks` conversations beside the weights on a wgpu card, on top of
/// the backend's own reserve (2.5 GiB at least), which holds the chunks'
/// buffers and 0.75 GiB of the first conversation: with 512 rows a chunk a
/// card had up to 7.6 GiB in use beside the weights, 6.3 of them a
/// conversation at the default context. The first question about the card sets it up,
/// `wgpu_active` too: ask for the room before.
fn reserve(model: &CmfModel, talks: u64) -> Option<u64> {
    let talk = talk_bytes(model, crate::gpu::context_cap(model))?;
    crate::gpu::wgpu_reserve_at_least((talks * talk).saturating_sub(3 << 28));
    Some(talk)
}

/// The conversations `serve` takes at once: `asked` by name, else as many of
/// `most` as find room beside the weights on the card (a card that runs out of
/// memory fails the request, a wgpu one is lost to the whole process). Called
/// before the card is set up: it leaves the first one's room.
pub fn serve_slots(model: &CmfModel, most: usize, asked: bool) -> usize {
    SERVER.store(true, std::sync::atomic::Ordering::Relaxed);
    let Some(talk) = reserve(model, if asked { most as u64 } else { 1 }) else { return most };
    #[cfg(feature = "cuda")]
    if crate::gpu::cuda_active() {
        return cuda_slots(model, most, asked);
    }
    if asked || !crate::gpu::wgpu_active() {
        return most;
    }
    let budget = crate::gpu::vram_budget();
    let on_card = card_weights(model, &["model.dfly."]);
    1 + (budget.saturating_sub(on_card + on_card / 40) / talk).min(most.max(1) as u64 - 1) as usize
}

/// Bytes of the weights that go on a card, without those of `not`.
fn card_weights(model: &CmfModel, not: &[&str]) -> u64 {
    let off = |n: &str| ["engram.table", "vit.", "embed_tokens"].iter().chain(not).any(|p| n.contains(p));
    model.tensors.iter().filter(|e| !off(&e.name)).map(|e| e.nbytes as u64).sum()
}

/// The same on CUDA. With every weight on the card: what is left for them, whatever was asked for. Where the experts take turns
/// there, each conversation costs places of theirs: two from 40 GiB on, one on a smaller card, and the plan keeps the room.
#[cfg(feature = "cuda")]
fn cuda_slots(model: &CmfModel, most: usize, asked: bool) -> usize {
    let Some(caches) = Caches::of(model) else { return most };
    let (talk, budget) = (caches.cuda(crate::gpu::context_cap(model)), crate::gpu::vram_budget());
    // (a hundredth less than in the file: `gpu::note_packed_codes`)
    let weights_all = card_weights(model, &[]) / 100 * 99;
    let peer_cards = crate::gpu_cuda::peer_vram_cards();
    let weights = if peer_cards > 1 {
        let exp: u64 = model
            .tensors
            .iter()
            .filter(|e| e.name.contains(".experts.") && !["engram.table", "vit.", "embed_tokens"].iter().any(|p| e.name.contains(p)))
            .map(|e| e.nbytes as u64)
            .sum::<u64>()
            / 100
            * 99;
        let dense = weights_all.saturating_sub(exp);
        dense.max(weights_all.div_ceil(peer_cards as u64))
    } else {
        weights_all
    };
    let room = budget.saturating_sub(weights + CUDA_WORK);
    tracing::info!(
        "{ARCH_NAME}: {:.1} GB of weights ({} card(s), {:.1} GB on primary), {:.1} GB left for conversations of up to {:.1} GB each",
        weights_all as f64 / 1e9,
        peer_cards,
        weights as f64 / 1e9,
        room as f64 / 1e9,
        talk as f64 / 1e9
    );
    match (room / talk) as usize {
        0 => {
            let slots = if asked { most } else { most.min(if budget >= 40 << 30 { 2 } else { 1 }) };
            crate::gpu::plan_extra_reserve(model.uid(), (slots.max(1) as u64 - 1) * talk);
            slots
        }
        fit => fit.min(most.max(1)),
    }
}

/// What the plans' tables and rows, the drafter's buffers and a prompt's small calls take on a CUDA card.
#[cfg(feature = "cuda")]
const CUDA_WORK: u64 = 4 << 30;

/// `serve` runs the model: the host never takes a conversation over from a card that has answered (`SERVED`), it would take
/// minutes and every core from the others.
static SERVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SERVED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The card has turned a conversation down: the request ends with an error, if it is not for the host (`false`).
fn turned_down(state: &mut State, n_layers: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if !SERVER.load(Relaxed) || !SERVED.load(Relaxed) {
        return false;
    }
    #[cfg(feature = "cuda")]
    if crate::gpu::cuda_active() {
        tracing::info!("{ARCH_NAME}: {}", crate::gpu_cuda::room_told(state.kv_id()));
    }
    tracing::error!("{ARCH_NAME}: the card has no room for the conversation (`CMF_SERVE_SLOTS` sets how many at once); the request ends");
    state.reset(n_layers);
    state.failed = true;
    true
}

/// An answer has left the sparse layers' dense range since `before`: their K/V rows on the card are read no more.
fn past_dense(state: &State, cfg: &Cfg, before: usize) {
    #[cfg(feature = "cuda")]
    if before < cfg.candidate && state.pos >= cfg.candidate && crate::gpu::cuda_active() {
        crate::gpu_cuda::kv_trim(state.kv_id(), cfg.candidate);
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (state, cfg, before);
}

/// From here on a card takes a prompt in long calls (28 GiB covers 32 GB cards, since `vram_budget()` is `total_mem - 2 GiB ≈ 29.7 GiB`),
/// and its plan keeps the room for them (`gpu_cuda::hyb`).
pub(crate) const BIG_CARD: u64 = 28 << 30;

/// Rows of the next call of a prompt with `left` rows to go on CUDA (`room::Room::rows`), `most` at most; None: the request has
/// been stopped while it waited for room.
#[cfg(feature = "cuda")]
fn cuda_chunk(g: &Globals, cfg: &Cfg, state: &State, most: usize, left: usize) -> Option<usize> {
    // a smaller card's plan has kept the room of such a call (the reserve of `HybPlan`), and its slots take the rest: what is
    // free says nothing there, and calls of half the rows brought the experts over the bus twice as often
    if crate::gpu::vram_budget() < BIG_CARD {
        return Some(most);
    }
    let (id, new) = (state.kv_id(), state.graph != Some(true));
    let Some(caches) = Caches::of(&g.model).filter(|_| crate::gpu_cuda::talks_room(id).is_some()) else { return Some(most) };
    // (an answer behind it, what one of 4,096 tokens needs)
    let to = state.pos + left;
    let base = caches.cuda((to + 4096).min(crate::gpu::context_cap(&g.model)).max(to)) as usize;
    let card = Talk { id, dense: cfg.candidate };
    room::ROOM.rows(id, base, new, most.min(left.max(room::SMALL)), left, 2 * caches.sliding, &card)
}

/// The card of conversation `id`, whose sparse layers read K/V rows below position `dense`.
#[cfg(feature = "cuda")]
struct Talk {
    id: u64,
    dense: usize,
}

#[cfg(feature = "cuda")]
impl room::Card for Talk {
    fn total(&self) -> usize {
        crate::gpu_cuda::talks_room(self.id).unwrap_or(usize::MAX)
    }
    fn held(&self, id: u64) -> usize {
        crate::gpu_cuda::kv_held(id)
    }
    fn free(&self, id: u64) {
        tracing::debug!("{ARCH_NAME}: the caches of conversation {id}, which is over, go: a prompt has more use for their {} MB", self.held(id) >> 20);
        crate::gpu::graph_kv_reset(id);
    }
    fn shrink(&self) {
        crate::gpu_cuda::kv_trim(self.id, self.dense);
    }
    fn work(&self, bytes: usize) {
        crate::gpu_cuda::work_room(self.id, bytes);
    }
    fn stopped(&self) -> bool {
        crate::glm_loop_talks::stopped()
    }
}

/// The answer is over, however it has ended: what the conversation holds of a CUDA card waits for its next turn, or for a prompt
/// with more use for the room (`room::given`). Without `kept` nothing can go on from here.
pub fn over(state: &State, kept: bool) {
    #[cfg(feature = "cuda")]
    if crate::gpu::cuda_active() {
        room::ROOM.over(state.kv_id(), if kept { state.pos } else { 0 });
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (state, kept);
}

/// A request goes on with the conversation. False: the card has given its caches away meanwhile, and it is read anew.
pub fn goes_on(state: &State) -> bool {
    #[cfg(feature = "cuda")]
    if state.graph == Some(true) && crate::gpu::cuda_active() {
        room::ROOM.back(state.kv_id());
        return crate::gpu_cuda::kv_held(state.kv_id()) > 0;
    }
    #[cfg(not(feature = "cuda"))]
    let _ = state;
    true
}

/// While it lives a prompt is being read (`room::Room`).
struct Reading(u64);

impl Drop for Reading {
    fn drop(&mut self) {
        room::ROOM.read(self.0);
    }
}

fn graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HY4_GRAPH").as_deref() != Ok("0"))
}

fn gw(t: &QTensor) -> Option<crate::gpu::GraphW<'_>> {
    if let Some((_, i, kind, rs)) = t.graph_weight_or_blr() {
        return Some(crate::gpu::GraphW { idx: i, kind, row_scale: rs, data: &[], prism: crate::gpu::GraphPrismOp::None, affine: false });
    }
    t.as_f32().map(|d| crate::gpu::GraphW { idx: 0, kind: 4, row_scale: &[], data: d, prism: crate::gpu::GraphPrismOp::None, affine: false })
}

fn gf(d: &[f32]) -> crate::gpu::GraphW<'_> {
    crate::gpu::GraphW { idx: 0, kind: 4, row_scale: &[], data: d, prism: crate::gpu::GraphPrismOp::None, affine: false }
}

/// The call's Engram memory rows of every Engram layer (the host's hash and
/// table read), for the tokens at `positions` of `tokens`. None too when the
/// client has left meanwhile: off a slow disk a chunk's rows take long.
fn engram_rows(globals: &Globals, layers: &[Layer], cfg: &Cfg, tokens: &[u32], positions: std::ops::Range<usize>) -> Option<Vec<(Vec<f32>, Vec<bool>)>> {
    // the tables' rows are reads of a large mapping, a page each: they fault
    // in in parallel (`CMF_HY4_ENGRAM_THREADS`, 32; on a pod whose page cache
    // cannot hold the 63 GB of tables, one thread took 5-15 s a 512-row chunk)
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let threads = *THREADS.get_or_init(|| std::env::var("CMF_HY4_ENGRAM_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32).max(1));
    let pos: Vec<usize> = positions.collect();
    let stop = crate::glm_loop_talks::stop_flag();
    ROWS_ASKED.store(SINCE.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
    let left = || stop.as_ref().is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed));
    let mut out = Vec::new();
    // a token's 64 rows (and their scales) lie on pages of their own: asked for one after another, on a host that does not
    // hold the tables they were half the token's time
    if pos.len() < threads {
        for e in layers.iter().filter_map(|l| l.engram.as_ref()) {
            let (Ok(tab), Ok(sc)) = (globals.model.tensor_bytes(&e.table), globals.model.tensor_bytes(&e.table_scale)) else { return None };
            for &p in &pos {
                let rows = e.rows(tokens, p, cfg);
                let parts = rows.iter().map(|&r| r as usize).flat_map(|r| [&tab[r * e.hd..(r + 1) * e.hd], &sc[2 * r..2 * r + 2]]);
                crate::expert_store::rows_will_need(&globals.model, parts);
            }
        }
    }
    for l in layers {
        let Some(e) = &l.engram else { continue };
        let width = e.hd * e.moduli.len();
        let per = pos.len().div_ceil(threads).max(16);
        let parts: Vec<Option<Vec<f32>>> = std::thread::scope(|sc| {
            let hs: Vec<_> = pos
                .chunks(per)
                .map(|ch| {
                    let left = &left;
                    sc.spawn(move || {
                        let mut mem = Vec::with_capacity(ch.len() * width);
                        for &p in ch {
                            if ch.len() > 1 && left() {
                                return None;
                            }
                            let rows = e.rows(tokens, p, cfg);
                            mem.extend(e.memory(&globals.model, &rows).ok()?);
                        }
                        Some(mem)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().ok().flatten()).collect()
        });
        let mut mem = Vec::with_capacity(pos.len() * width);
        for p in parts {
            mem.extend(p?);
        }
        let on: Vec<bool> = pos
            .iter()
            .map(|&p| {
                let t = tokens[p];
                t != cfg.image_id && t != cfg.video_id && t != cfg.pad_id
            })
            .collect();
        out.push((mem, on));
    }
    Some(out)
}

/// The stack as graph layers for a call ending at `end` positions (None: a
/// weight the graphs cannot address, or `CMF_HY4_DEVICE_INDEXER=0` past the
/// sparse layers' dense range).
fn graph_layers<'a>(globals: &'a Globals, layers: &'a [Layer], cfg: &'a Cfg, eng: &'a [(Vec<f32>, Vec<bool>)], end: usize) -> Option<Vec<crate::gpu::GraphLayer<'a>>> {
    use crate::gpu::{GraphAct, GraphAttn, GraphEngram, GraphFfn, GraphHyIndexer, GraphLayer, GraphMhc, GraphMhcDsv4, GraphMhcHead, GraphMlaHy, GraphMoeDetachedShared, GraphMoeLatent};
    // `CMF_HY4_DEVICE_INDEXER=0`: the card stops at the dense range of the sparse layers
    if end > cfg.candidate && std::env::var("CMF_HY4_DEVICE_INDEXER").as_deref() == Ok("0") {
        return None;
    }
    let last = layers.len().checked_sub(1)?;
    let mut ei = 0usize;
    let mut out = Vec::with_capacity(layers.len());
    for (li, l) in layers.iter().enumerate() {
        let a = &l.attn;
        let attn = GraphAttn::Mla {
            q_a: Some(gw(&a.q_a)?),
            q_a_norm: Some(&a.q_a_norm),
            q: gw(&a.q_b)?,
            kv_a: gw(&a.kv_a)?,
            kv_a_norm: &a.kv_a_norm,
            kv_b: gw(&a.kv_b)?,
            o: gw(&a.o)?,
            nh: a.nh,
            rope: cfg.rope,
            nope: cfg.nope,
            v_dim: cfg.v,
            lora: cfg.lora,
            scale: cfg.scale,
            no_rope: false,
            cpu_k: &[],
            cpu_v: &[],
            cpu_base: 0,
            dsa: None,
            hy: Some(GraphMlaHy {
                gate: gw(&a.gate)?,
                sinks: &a.sinks,
                window: a.sliding.then_some(cfg.window),
                invf: if a.sliding { &cfg.invf_swa } else { &cfg.invf_dsa },
                indexer: match &a.indexer {
                    Some(ix) => Some(GraphHyIndexer {
                        q: gw(&ix.q)?,
                        hw: &ix.hw,
                        tk: &ix.tk,
                        tk_norm: &ix.tk_norm,
                        kv: &ix.kv,
                        kg: &ix.kg,
                        k_norm: &ix.k_norm,
                        ape: &ix.ape,
                        ih: cfg.ix_nh,
                        id: cfg.ix_hd,
                        ratio: cfg.ratio,
                        group_topk: cfg.group_topk,
                        kv_b: a.kvb(),
                    }),
                    None => None,
                },
            }),
        };
        let (ffn, ffn_out) = match &l.ffn {
            Ffn::Dense { gate, up, down, out_norm } => (
                GraphFfn::Dense { gate: gw(gate)?, up: gw(up)?, down: gw(down)?, act: GraphAct::Silu, limit: 0.0, hot: None },
                &out_norm[..],
            ),
            Ffn::Moe(m) => {
                let e0 = m.experts.first()?;
                let gu_q2 = e0[0].mapped_q2tp().is_some();
                if !(gu_q2 || e0[0].mapped_q4tp().is_some()) || e0[2].mapped_q4tp().is_none() {
                    return None;
                }
                // absent experts: no tensors on the card (usize::MAX), which only
                // the CUDA hybrid knows; elsewhere the layer stays on the host
                if m.missing.iter().any(|&v| v) && !crate::gpu::cuda_active() {
                    return None;
                }
                let experts = m
                    .experts
                    .iter()
                    .zip(&m.missing)
                    .map(|([g, u, d], &mi)| if mi { Some((usize::MAX, usize::MAX, usize::MAX)) } else { Some((g.model_idx()?, u.model_idx()?, d.model_idx()?)) })
                    .collect::<Option<Vec<_>>>()?;
                (
                    GraphFfn::Moe {
                        router: gf(&m.router),
                        shared_gate: gf(&m.router),
                        experts,
                        n_exp: m.experts.len(),
                        top_k: cfg.top_k,
                        inter: e0[0].rows(),
                        act: GraphAct::Silu,
                        norm_topk: true,
                        q4tp: true,
                        gu_q2,
                        q82: false,
                        sigmoid: true,
                        sigmoid_denom_eps: 1e-20,
                        bias: Some(m.bias_ext.as_deref().unwrap_or(&m.bias)),
                        has_shared: false,
                        detached_shared: Some(GraphMoeDetachedShared {
                            gate: gw(&m.shared[0])?,
                            up: gw(&m.shared[1])?,
                            down: gw(&m.shared[2])?,
                            width: m.shared[0].rows(),
                        }),
                        shared_gated: false,
                        route_scale: cfg.route_scale,
                        limit: cfg.limit,
                        shared_limit: Some(0.0),
                        latent: Some(GraphMoeLatent { down: gw(&m.down)?, up: gw(&m.up)?, dim: cfg.latent }),
                    },
                    &m.out_norm[..],
                )
            }
        };
        let engram = match &l.engram {
            Some(e) => {
                let (mem, on) = eng.get(ei)?;
                ei += 1;
                Some(GraphEngram {
                    mem,
                    on,
                    mem_dim: e.hd * e.moduli.len(),
                    value: gw(&e.value)?,
                    value_b: &e.value_b,
                    keys: e.key.iter().map(gw).collect::<Option<Vec<_>>>()?,
                    key_b: e.key_b.iter().map(|v| &v[..]).collect(),
                    norm_key: e.norm_key.iter().map(|v| &v[..]).collect(),
                    norm_query: e.norm_query.iter().map(|v| &v[..]).collect(),
                    gamma: &e.gamma,
                    hc_scales: &e.hc_scales,
                    eps: ENGRAM_EPS as f32,
                })
            }
            None => None,
        };
        out.push(GraphLayer {
            mhc: Some(GraphMhc {
                attn_w: &l.attn_hc.function,
                attn_b: &l.attn_hc.base,
                ffn_w: &l.ffn_hc.function,
                ffn_b: &l.ffn_hc.base,
                enter: li == 0,
                leave: li == last,
                iters: 0,
                pre_scale: 1.0,
                dsv4: Some(GraphMhcDsv4 {
                    attn_scale: [l.attn_hc.scale[0], l.attn_hc.scale[1], 0.0],
                    ffn_scale: [l.ffn_hc.scale[0], l.ffn_hc.scale[1], 0.0],
                    eps: cfg.hc_eps,
                    rms_eps: cfg.eps as f32,
                    ihc: Some(cfg.mag),
                }),
                head: (li == last).then_some(GraphMhcHead { w: &globals.head_fn, base: &globals.head_base, scale: globals.head_scale }),
            }),
            input_norm: &l.input_norm,
            attn,
            post_norm: &l.post_norm,
            ffn,
            attn_out_norm: Some(&a.post_norm),
            ffn_out_norm: Some(ffn_out),
            layer_scale: None,
            engram,
        });
    }
    Some(out)
}

/// The call-wide geometry: the widest query heads, head width, softmax
/// scale and the widest FFN.
fn graph_geom(layers: &[Layer], cfg: &Cfg) -> (usize, usize, f32, usize) {
    let nh = layers.iter().map(|l| l.attn.nh).max().unwrap_or(1);
    let inter = layers
        .iter()
        .map(|l| match &l.ffn {
            Ffn::Dense { gate, .. } => gate.rows(),
            Ffn::Moe(m) => m.experts.first().map_or(0, |e| e[0].rows()).max(m.shared[0].rows()),
        })
        .max()
        .unwrap_or(0);
    (nh, cfg.rope + cfg.nope, cfg.scale, inter)
}

/// The tokens the host reads again when the card gives a sequence up.
const HOST_REPLAY: usize = 512;

/// The host takes the sequence over from the card: its tokens replayed
/// through the host stack.
///
/// A longer conversation than `HOST_REPLAY` is not read again: `failed`, and
/// the request ends with an error.
fn host_replay(globals: &Globals, layers: &[Layer], cfg: &Cfg, state: &mut State, pool: Option<&Pool>) {
    if turned_down(state, layers.len()) {
        return;
    }
    if state.tokens.len() > HOST_REPLAY {
        tracing::error!("hy_v4_flash: the card cannot go on after {} tokens; the request ends", state.tokens.len());
        state.reset(layers.len());
        state.failed = true;
        return;
    }
    let toks = std::mem::take(&mut state.tokens);
    tracing::warn!("hy_v4_flash: the host replays {} tokens the card held", toks.len());
    state.reset(layers.len());
    state.graph = Some(false);
    let mut scratch = Vec::new();
    for (p, &t) in toks.iter().enumerate() {
        host_token(globals, layers, cfg, state, t, p, pool, &mut scratch, false);
    }
}

/// A prompt's positions `start..` through the card's batch graph (the rows in
/// chunks), its last one through the token graph with the logits. Returns
/// the positions taken (0: none, the caller goes a token at a time).
#[allow(clippy::too_many_arguments)]
pub fn forward_prompt(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    start: usize,
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
) -> usize {
    if ids.len() < 2 {
        return 0;
    }
    let body = ids.len() - 1;
    let done = prompt_rows(globals, layers, cfg, state, &ids[..body], start, pool, None);
    if done < body {
        return done;
    }
    forward_token(globals, layers, cfg, state, ids[body], start + body, pool, logits, true);
    ids.len()
}

/// `ids` from `start` on through the card's prompt graph, a chunk a call
/// (`CMF_HY4_PROMPT_CHUNK`: 2048 on a CUDA card of 32 GB and more, 512 under
/// it; `hy4_wgpu_rows` on the others); with `keep`, every row's hidden state
/// after the stack (the head's fold, before the final norm) appended to it.
/// Returns the rows the card took.
#[allow(clippy::too_many_arguments)]
fn prompt_rows(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    start: usize,
    pool: Option<&Pool>,
    mut keep: Option<&mut Vec<f32>>,
) -> usize {
    use crate::gpu::BatchGraphOutcome;
    if ids.is_empty() || !graph_on() || !(crate::gpu::cuda_active() || crate::gpu::wgpu_active()) {
        return 0;
    }
    if start == 0 || state.pos != start {
        state.reset(layers.len());
    }
    if state.graph == Some(false) || (start > 0 && state.graph != Some(true)) {
        return 0;
    }
    let model = globals.model.clone();
    let (nh, hd, scale, inter) = graph_geom(layers, cfg);
    let dim = cfg.dim;
    // long calls: a streamed layer's experts cross the bus once a call (the
    // CUDA hybrid runs a long prompt a layer at a time), and the Engram rows
    // of a call fault in together — 2048 rows on a card of 32 GB and more
    // (wgpu: its own chunk, `gpu_wgpu::hy4_wgpu_rows`)
    let big = crate::gpu::vram_budget() >= BIG_CARD;
    #[cfg(feature = "gpu")]
    let small = if crate::gpu::wgpu_active() { Some(crate::gpu_wgpu::hy4_wgpu_rows()) } else { None };
    #[cfg(not(feature = "gpu"))]
    let small: Option<usize> = None;
    let named = std::env::var("CMF_HY4_PROMPT_CHUNK").ok().and_then(|v| v.trim().parse::<usize>().ok());
    let most = named
        .unwrap_or(if big { 2048 } else { 512 })
        .min(small.unwrap_or(usize::MAX))
        .max(1);
    let body = ids.len();
    let mut done = 0usize;
    #[cfg(feature = "cuda")]
    let mut most = most;
    #[cfg(feature = "cuda")]
    let (cuda, _reading) = (crate::gpu::cuda_active(), Reading(state.kv_id()));
    let mut all: Vec<u32> = state.tokens.clone();
    all.extend_from_slice(ids);
    let timing = std::env::var_os("CMF_CUDA_PROF").is_some();
    while done < body && !crate::glm_loop_talks::stopped() {
        #[cfg(feature = "cuda")]
        let chunk = match cuda && named.is_none() {
            true => match cuda_chunk(globals, cfg, state, most, body - done) {
                Some(rows) => rows,
                None => return done,
            },
            false => most,
        };
        #[cfg(not(feature = "cuda"))]
        let chunk = most;
        let end = (done + chunk).min(body);
        let k = end - done;
        let t0 = std::time::Instant::now();
        let Some(eng) = engram_rows(globals, layers, cfg, &all, start + done..start + end) else { return done };
        let t1 = std::time::Instant::now();
        let Some(gl) = graph_layers(globals, layers, cfg, &eng, start + end) else { return done };
        let t2 = std::time::Instant::now();
        let o1: Vec<Option<Vec<crate::nystrom::O1DeviceView<'_>>>> = (0..gl.len()).map(|_| None).collect();
        let mut h = vec![0.0f32; k * dim];
        state.embed(globals, &ids[done..end], start + done, &mut h);
        let _turned = Turned::by(&state.pics);
        let positions: Vec<usize> = (start + done..start + end).collect();
        let outcome = crate::gpu::forward_batch_graph_at(
            &model, state.kv_id(), 0, &gl, &cfg.invf_swa, &mut h, nh, nh, hd, cfg.rope, dim, inter, &positions, GRAPH_CAP, false, cfg.eps as f32, scale, k, &o1, 0, None, None,
        );
        if timing {
            tracing::info!(
                "hy_v4_flash prompt chunk of {k} rows: engram rows {:.2} s, layer views {:.2} s, the card {:.2} s",
                (t1 - t0).as_secs_f64(),
                (t2 - t1).as_secs_f64(),
                t2.elapsed().as_secs_f64()
            );
        }
        match outcome {
            BatchGraphOutcome::Completed => {
                if state.graph.is_none() {
                    tracing::info!("hy_v4_flash: the prompt runs on the card's batch graph");
                }
                state.on_card();
                warm_tables(globals, layers);
                state.tokens.extend_from_slice(&ids[done..end]);
                state.pos = start + end;
                past_dense(state, cfg, start + done);
                done = end;
                if let Some(kp) = keep.as_deref_mut() {
                    kp.extend_from_slice(&h);
                }
            }
            BatchGraphOutcome::Declined => {
                // nothing has run yet: a card that had less room than the others said goes on in shorter calls
                #[cfg(feature = "cuda")]
                if cuda && (state.graph == Some(true) || SERVED.load(std::sync::atomic::Ordering::Relaxed)) {
                    let id = state.kv_id();
                    if k <= room::SMALL {
                        // no shorter ones: whoever is over makes room, and then the request ends
                        state.no_caches();
                        if room::ROOM.clear(&Talk { id, dense: cfg.candidate }) {
                            continue;
                        }
                        turned_down(state, layers.len());
                        return done;
                    }
                    tracing::info!("{ARCH_NAME}: no room for a call of {k} rows at {}, on in shorter ones: {}", start + done, crate::gpu_cuda::room_told(id));
                    state.no_caches();
                    crate::gpu_cuda::work_room(id, 0);
                    if state.graph == Some(true) {
                        crate::gpu_cuda::kv_trim(id, cfg.candidate);
                    }
                    most = (k / 2).max(room::SMALL);
                    continue;
                }
                state.no_caches();
                turned_down(state, layers.len());
                return done;
            }
            BatchGraphOutcome::Failed => {
                host_replay(globals, layers, cfg, state, pool);
                return done;
            }
        }
    }
    #[cfg(feature = "cuda")]
    if cuda && body > cfg.window / 2 {
        crate::gpu_cuda::kv_trim(state.kv_id(), cfg.candidate);
    }
    done
}

/// When a call last read Engram rows, in ms of `SINCE`.
static ROWS_ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SINCE: std::sync::LazyLock<std::time::Instant> = std::sync::LazyLock::new(std::time::Instant::now);

/// Read `names`' bytes into the page cache by four threads, a piece at a
/// time; their size, None once the model is unloaded. While an answer reads
/// rows of its own, one thread goes on: a row behind 32 MB of others waits.
fn read_ahead(model: &std::sync::Weak<CmfModel>, names: &[String]) -> Option<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    const PIECE: usize = 2 << 20;
    let sizes: Vec<usize> = names.iter().map(|n| Some(model.upgrade()?.tensor_bytes(n).ok()?.len())).collect::<Option<_>>()?;
    let pieces: Vec<(usize, usize)> = sizes.iter().enumerate().flat_map(|(i, &n)| (0..n.div_ceil(PIECE)).map(move |p| (i, p * PIECE))).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let busy = || SINCE.elapsed().as_millis() as u64 <= ROWS_ASKED.load(Relaxed) + 300;
    let (next, pieces, busy) = (&next, &pieces, &busy);
    std::thread::scope(|sc| {
        for t in 0..4 {
            sc.spawn(move || {
                let file = model.upgrade().and_then(|m| std::fs::File::open(&m.path).ok());
                let mut buf = vec![0u8; 256 << 10];
                while let Some(&(i, at)) = {
                    while t > 0 && busy() && next.load(Relaxed) < pieces.len() {
                        std::thread::sleep(std::time::Duration::from_millis(50));
                    }
                    pieces.get(next.fetch_add(1, Relaxed))
                } {
                    let Some(m) = model.upgrade() else { return };
                    let Ok(b) = m.tensor_bytes(&names[i]) else { return };
                    let b = &b[at..(at + PIECE).min(b.len())];
                    crate::expert_store::read_piece(&m, b);
                    if let Some(f) = &file {
                        crate::expert_store::keep_piece(f, &m, b, &mut buf);
                    }
                }
            });
        }
    });
    model.upgrade().map(|_| sizes.iter().sum())
}

/// A row of the Engram tables the page cache lacks is a read of its own and
/// its scale another, 128 a token: a disk of ten thousand reads a second
/// gives a prompt of 4,000 tokens in a minute. So the scales (1.3 GB) are
/// read when the model loads, and again after the first prompt (the experts
/// have their places by then), with the tables where the memory nothing else
/// needs holds them (`CMF_HY4_ENGRAM_WARM=0`: neither).
fn warm_engram(model: &Arc<CmfModel>, layers: &[Layer], tables: bool) {
    if !cfg!(target_os = "linux") || !graph_on() || std::env::var("CMF_HY4_ENGRAM_WARM").as_deref() == Ok("0") {
        return;
    }
    let names: Vec<String> = layers.iter().filter_map(|l| l.engram.as_ref()).map(|e| if tables { e.table.clone() } else { e.table_scale.clone() }).collect();
    // the drafter goes on the card at the first answer: before the tables, or it waits behind them
    let drafter: Vec<String> = model.tensors.iter().filter(|e| tables && e.name.starts_with("model.dfly.")).map(|e| e.name.clone()).collect();
    // the scales read at the load, and the words' rows, are gone from the cache once the experts went through it: 124 MB of a
    // page each beside a first prompt of 1,084 tokens, 14 to 22 s where it takes 2 to 6
    let small: Vec<String> = layers
        .iter()
        .filter_map(|l| l.engram.as_ref())
        .map(|e| e.table_scale.clone())
        .chain(["model.embed_tokens.weight".to_string()].into_iter().filter(|n| model.tensor(n).is_some()))
        .collect();
    let model = Arc::downgrade(model);
    let _ = std::thread::Builder::new().name("hy4-engram-warm".into()).spawn(move || {
        if !tables {
            let _ = read_ahead(&model, &names);
            return;
        }
        let _ = read_ahead(&model, &drafter);
        let _ = read_ahead(&model, &small);
        let t0 = std::time::Instant::now();
        let size: usize = names.iter().filter_map(|n| Some(model.upgrade()?.tensor_bytes(n).ok()?.len())).sum();
        let room = crate::fcd::available_ram_bytes().unwrap_or(0) as usize;
        if room < size + size / 8 + (8 << 30) {
            tracing::info!("hy_v4_flash: the Engram tables ({:.0} GB) stay on the disk, {:.0} GB of memory free", size as f64 / 1e9, room as f64 / 1e9);
        } else if read_ahead(&model, &names).is_some() && read_ahead(&model, &small).is_some() {
            tracing::info!("hy_v4_flash: the Engram tables ({:.0} GB) are in memory after {:.0} s", size as f64 / 1e9, t0.elapsed().as_secs_f64());
        }
    });
}

/// `warm_engram`'s tables, once a process.
fn warm_tables(globals: &Globals, layers: &[Layer]) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| warm_engram(&globals.model, layers, true));
}

/// Perplexity on the card's prompt graph (`CMF_HY4_NLL_BATCH=0`: the token
/// path): the rows of `ids[..n−1]` through the stack in long calls, the final
/// norm and the head on the host, `nll` of every next token from `from` on.
/// None when the card does not take the window (the caller scores it the
/// token way). The same function the token path computes, chunked the way a
/// prompt is.
pub fn nll(globals: &Globals, layers: &[Layer], cfg: &Cfg, state: &mut State, ids: &[u32], from: usize, pool: Option<&Pool>) -> Option<(f64, usize)> {
    if std::env::var("CMF_HY4_NLL_BATCH").as_deref() == Ok("0") || ids.len() < 2 {
        return None;
    }
    let n = ids.len() - 1;
    let dim = cfg.dim;
    let t0 = std::time::Instant::now();
    state.reset(layers.len());
    let mut rows = Vec::with_capacity(n * dim);
    if prompt_rows(globals, layers, cfg, state, &ids[..n], 0, pool, Some(&mut rows)) != n || rows.len() != n * dim {
        state.reset(layers.len());
        return None;
    }
    state.reset(layers.len());
    let t_rows = t0.elapsed().as_secs_f64();
    let vocab = globals.lm_head.rows();
    let (mut nll, mut cnt) = (0f64, 0usize);
    const B: usize = 64;
    let mut out = vec![0f32; B * vocab];
    let mut xs = vec![0f32; B * dim];
    let mut r0 = from.min(n);
    while r0 < n {
        let b = B.min(n - r0);
        for j in 0..b {
            let x = rms_w(&rows[(r0 + j) * dim..(r0 + j + 1) * dim], &globals.norm, cfg.eps);
            xs[j * dim..(j + 1) * dim].copy_from_slice(&x);
        }
        globals.lm_head.matmat(&xs[..b * dim], b, &mut out[..b * vocab], pool);
        for j in 0..b {
            let row = &out[j * vocab..(j + 1) * vocab];
            let target = ids[r0 + j + 1] as usize;
            let best = row.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v)) as f64;
            let den: f64 = row.iter().map(|&v| ((v as f64) - best).exp()).sum();
            nll += den.ln() - (row[target.min(vocab - 1)] as f64 - best);
            cnt += 1;
        }
        r0 += b;
    }
    tracing::info!("hy_v4_flash nll: {n} rows through the card in {t_rows:.1} s ({:.1} rows/s), the head on the host {:.1} s", n as f64 / t_rows.max(1e-9), t0.elapsed().as_secs_f64() - t_rows);
    #[cfg(feature = "cuda")]
    if std::env::var_os("CMF_CUDA_PROF").is_some() {
        crate::gpu_cuda::perf_report();
    }
    Some((nll, cnt))
}

/// One token through the card's graph: the embedding in, the logits out.
#[allow(clippy::too_many_arguments)]
fn graph_token(globals: &Globals, layers: &[Layer], cfg: &Cfg, state: &State, token_id: u32, position: usize, pool: Option<&Pool>, logits: &mut Vec<f32>, want_logits: bool) -> crate::gpu::TokenGraphOutcome {
    use crate::gpu::TokenGraphOutcome;
    if !graph_on() || !(crate::gpu::cuda_active() || crate::gpu::wgpu_active()) {
        return TokenGraphOutcome::Declined;
    }
    let Some(head) = gw(&globals.lm_head) else { return TokenGraphOutcome::Declined };
    let mut toks = state.tokens.clone();
    toks.push(token_id);
    let Some(eng) = engram_rows(globals, layers, cfg, &toks, position..position + 1) else { return TokenGraphOutcome::Declined };
    let Some(gl) = graph_layers(globals, layers, cfg, &eng, position + 1) else { return TokenGraphOutcome::Declined };
    let (nh, hd, scale, inter) = graph_geom(layers, cfg);
    let mut h = vec![0.0f32; cfg.dim];
    state.embed(globals, &[token_id], position, &mut h);
    let _turned = Turned::by(&state.pics);
    let o1: Vec<Option<Vec<crate::nystrom::O1DeviceView<'_>>>> = (0..gl.len()).map(|_| None).collect();
    let vocab = globals.lm_head.rows();
    logits.clear();
    let out = crate::gpu::forward_token_graph(
        &globals.model, state.kv_id(), &gl, &o1, 0, &cfg.invf_swa, &mut h, nh, nh, hd, scale, cfg.rope, cfg.dim, inter, position, GRAPH_CAP, false, cfg.eps as f32,
        want_logits.then_some((&head, vocab)), &globals.norm, logits, &[], 1, None, None, None, 0, false,
    );
    if matches!(out, TokenGraphOutcome::Completed) && want_logits && logits.is_empty() {
        // the card had no room for the head: the hidden is back instead
        host_head(globals, cfg, &h, logits, pool);
    }
    out
}

/// One token: on the card's graph while the card holds the sequence (or it
/// takes it at position 0), else through the host stack.
#[allow(clippy::too_many_arguments)]
pub fn forward_token(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    token_id: u32,
    position: usize,
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) {
    use crate::gpu::TokenGraphOutcome;
    if position == 0 || state.pos != position {
        if position != 0 && state.pos != position {
            tracing::warn!("hy_v4_flash: position {position} after {}; the sequence restarts", state.pos);
        }
        state.reset(layers.len());
    }
    let try_graph = match state.graph {
        Some(true) => true,
        None => position == 0,
        Some(false) => false,
    };
    if try_graph {
        match graph_token(globals, layers, cfg, state, token_id, position, pool, logits, want_logits) {
            TokenGraphOutcome::Completed => {
                if state.graph.is_none() {
                    tracing::info!("hy_v4_flash: decode runs on the card's token graph");
                }
                state.on_card();
                warm_tables(globals, layers);
                state.tokens.push(token_id);
                state.pos = position + 1;
                past_dense(state, cfg, position);
                return;
            }
            // the card held the sequence and cannot go on: the host replays it
            TokenGraphOutcome::Declined if state.graph == Some(true) => host_replay(globals, layers, cfg, state, pool),
            TokenGraphOutcome::Declined => {
                state.no_caches();
                if !turned_down(state, layers.len()) {
                    state.graph = Some(false);
                }
            }
            TokenGraphOutcome::Failed => host_replay(globals, layers, cfg, state, pool),
        }
        if state.failed {
            // whoever looks at them sees that they are none
            logits.clear();
            logits.resize(if want_logits { globals.lm_head.rows() } else { 0 }, f32::NAN);
            return;
        }
    }
    host_token(globals, layers, cfg, state, token_id, position, pool, logits, want_logits);
}

/// One token through the host stack; the logits when asked.
#[allow(clippy::too_many_arguments)]
fn host_token(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    token_id: u32,
    position: usize,
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) {
    if position == 0 {
        state.layers = (0..layers.len()).map(|_| LayerState::default()).collect();
        state.tokens.clear();
    }
    state.tokens.push(token_id);
    let dim = cfg.dim;
    let hc = cfg.hc;
    let mut h = vec![0f32; dim];
    state.embed(globals, &[token_id], position, &mut h);
    let mut streams: Vec<f32> = (0..hc).flat_map(|_| h.iter().copied()).collect();
    let engram_on = token_id != cfg.image_id && token_id != cfg.video_id && token_id != cfg.pad_id;
    for (li, l) in layers.iter().enumerate() {
        if let (Some(e), true) = (&l.engram, engram_on) {
            let rows = e.rows(&state.tokens, position, cfg);
            match e.memory(&globals.model, &rows) {
                Ok(mem) => {
                    dump(li, position, "engmem", &mem);
                    let before = streams.clone();
                    e.apply(&mut streams, &mem, cfg, pool);
                    let d: Vec<f32> = streams.iter().zip(&before).map(|(a, b)| a - b).collect();
                    dump(li, position, "engout", &d);
                }
                Err(er) => tracing::error!("hy_v4_flash: layer {li} Engram: {er}"),
            }
        }
        let (pre, post) = l.attn_hc.split(&streams, hc, cfg.eps, cfg.hc_eps, cfg.mag, pool);
        let x = rms_w(&fold(&streams, &pre, dim), &l.input_norm, cfg.eps);
        let y = l.attn.forward(&x, &mut state.layers[li], position, state.pics.as_deref(), cfg, pool);
        dump(li, position, "attn", &y);
        expand(&mut streams, &post, &y, dim);
        let (pre, post) = l.ffn_hc.split(&streams, hc, cfg.eps, cfg.hc_eps, cfg.mag, pool);
        let x = rms_w(&fold(&streams, &pre, dim), &l.post_norm, cfg.eps);
        let y = match &l.ffn {
            Ffn::Dense { gate, up, down, out_norm } => rms_w(&dense(gate, up, down, &x, 0.0, pool), out_norm, cfg.eps),
            Ffn::Moe(m) => m.forward(&x, cfg, pool),
        };
        expand(&mut streams, &post, &y, dim);
        dump(li, position, "streams", &streams);
    }
    state.pos = position + 1;
    if !want_logits {
        return;
    }
    // the head's fold: σ(mixes · scale + base) + eps
    let n = streams.len();
    let ms = streams.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64;
    let r = 1.0 / (ms + cfg.eps).sqrt() as f32;
    let pre: Vec<f32> = (0..hc)
        .map(|j| {
            let m = globals.head_fn[j * n..(j + 1) * n].iter().zip(&streams).map(|(a, b)| a * b).sum::<f32>() * r;
            sigmoid(m * globals.head_scale + globals.head_base[j]) + cfg.hc_eps
        })
        .collect();
    host_head(globals, cfg, &fold(&streams, &pre, dim), logits, pool);
}

/// The logits of a stack's last row, its streams folded.
fn host_head(globals: &Globals, cfg: &Cfg, h: &[f32], logits: &mut Vec<f32>, pool: Option<&Pool>) {
    logits.clear();
    logits.resize(globals.lm_head.rows(), 0.0);
    globals.lm_head.matvec(&rms_w(h, &globals.norm, cfg.eps), logits, pool);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeats_are_drafted_where_they_pay() {
        // a text that says the same again: the chance grows by itself, without a pass
        let text: Vec<u32> = (0..60).chain(0..60).collect();
        let mut r = Repeats::default();
        for n in 62..90 {
            r.look(&text[..n], 7);
        }
        assert!(r.chance > 0.95 && r.guess == text[90 - 1..96]);
        assert_eq!((r.worth(0.15), r.worth(0.7)), (7, 7));
        // two tokens that come back with another one after them each time
        let text: Vec<u32> = (0..60).flat_map(|i| [1, 2, 100 + i]).collect();
        let mut r = Repeats::default();
        for n in 3..text.len() {
            r.look(&text[..n], 7);
        }
        assert!(r.worth(0.7) == 0, "{}", r.chance);
    }

    #[test]
    fn a_drafter_that_costs_more_than_it_brings_sits_out() {
        let mut p = Pace::default();
        for _ in 0..Pace::LOOK {
            assert!(!p.sits_out());
            p.add(20.0, 1, 14.0);
        }
        assert_eq!((0..100).take_while(|_| p.sits_out()).count(), 16);
        for _ in 0..Pace::LOOK / 2 {
            p.add(20.0, 1, 14.0);
        }
        assert_eq!((0..100).take_while(|_| p.sits_out()).count(), 32);
        // where it pays it goes on, and the stretches start anew
        for _ in 0..200 {
            p.add(24.0, 3, 14.0);
            assert!(!p.sits_out());
        }
        assert_eq!(p.stretch, 0);
    }

    #[test]
    fn the_first_draft_pays_for_leaving_the_recorded_step() {
        // likely ones go along, one that hardly ever holds stays behind though its row alone would be worth it
        assert_eq!(drafts_worth(&[0.35, 0.1], 0.41, 0.2, 0.3), 0);
        assert_eq!(drafts_worth(&[0.6, 0.15], 0.41, 0.2, 0.3), 1);
        // the ones after it may earn what the first does not
        assert_eq!(drafts_worth(&[0.7, 0.6, 0.5], 0.75, 0.3, 0.3), 3);
        // past the window only together
        assert_eq!(drafts_worth(&[0.9, 0.85, 0.8, 0.6], 0.41, 0.35, 0.3), 3);
        assert_eq!(drafts_worth(&[0.99, 0.98, 0.97, 0.96, 0.95], 0.41, 0.35, 0.3), 5);
        assert_eq!(drafts_worth(&[], 0.41, 0.2, 0.3), 0);
    }

    #[test]
    fn the_time_of_one_row_is_taken_again() {
        let mut one = OneRow::NONE;
        for ms in [15.0, 11.4, 11.6] {
            assert!(one.due > 0);
            one.add(ms);
        }
        assert!(one.due == 0 && one.ms == 11.4, "{}", one.ms);
        // a round that waited for the disk is left out
        one.add(900.0);
        assert!(one.ms == 11.4);
        // after many rounds with drafts two say it anew, though one of them waited for another's prompt
        (0..OneRow::OLD).for_each(|_| one.pass());
        assert_eq!(one.due, 2);
        one.add(500.0);
        one.add(12.0);
        assert!(one.due == 0 && one.ms == 12.0, "{}", one.ms);
    }

    #[test]
    fn a_card_that_was_slow_for_a_while_is_priced_anew() {
        let mut p = Price::NONE;
        p.beside(11.4);
        for k in [1, 2, 3].into_iter().cycle().take(30) {
            p.add(k, 14.0 + 2.0 * k as f32, k, 1.6, 2);
        }
        let [two, more, ..] = p.cost.times().unwrap();
        assert!((two - 16.0).abs() < 0.2 && (more - 2.0).abs() < 0.2, "{two} {more}");
        // a few per cent are the text's growth, twice the time is another card
        p.beside(12.5);
        assert!(p.cost.times().is_some());
        p.beside(23.0);
        assert!(p.cost.times().is_none() && p.plain == 23.0);
        // checks of a second window alone say nothing yet; a price that keeps every draft back is asked for again
        (0..20).for_each(|_| p.add(6, 27.0, 7, 2.0, 5));
        assert!(p.cost.times().is_none());
        (0..20).for_each(|i| p.add(1 + i % 3, 60.0, 3, 1.6, 1));
        assert!(p.cost.times().is_some());
        (0..16).for_each(|_| p.add(0, 11.4, 1, 1.6, 1));
        assert!(p.cost.times().is_none() && p.held_back == 0 && p.plain == 23.0);
    }

    #[test]
    fn a_drafter_too_sure_of_itself_is_believed_less() {
        let mut t = Trust::default();
        assert_eq!(t.factor(), 1.0);
        // told 0.8 and 0.8, the first holds every other time
        for i in 0..60 {
            t.add([0.8, 0.8].into_iter(), i % 2);
        }
        assert!((0.42..0.55).contains(&t.factor()), "{}", t.factor());
        // where it is right it is believed as it says
        let mut t = Trust::default();
        for i in 0..60 {
            t.add([0.8].into_iter(), usize::from(i % 5 != 0));
        }
        assert!((0.95..1.05).contains(&t.factor()), "{}", t.factor());
    }

    #[test]
    fn half_split_rotation_matches_the_interleaved_reference() {
        // interleaved pairs (x0, y0, x1, y1) rotate pair i by pos·f_i;
        // de-interleaved (x0, x1, y0, y1) must give the same numbers
        let invf = [0.5f32, 0.25];
        let pos = 3;
        let inter = [1.0f32, 2.0, 3.0, 4.0];
        let mut want = [0f32; 4];
        for i in 0..2 {
            let a = pos as f32 * invf[i];
            let (x, y) = (inter[2 * i], inter[2 * i + 1]);
            want[2 * i] = x * a.cos() - y * a.sin();
            want[2 * i + 1] = y * a.cos() + x * a.sin();
        }
        let mut half = [inter[0], inter[2], inter[1], inter[3]];
        rope_half(&mut half, &invf, [pos as i32; 3]);
        let got = [half[0], half[2], half[1], half[3]];
        for (a, b) in want.iter().zip(&got) {
            assert!((a - b).abs() < 1e-5, "{want:?} vs {got:?}");
        }
    }

    #[test]
    fn e4m3_decodes_the_ocp_values() {
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0x7e), 448.0);
        assert_eq!(e4m3(0x01), 2f32.powi(-9));
        assert_eq!(e4m3(0xb8), -1.0);
    }
}
