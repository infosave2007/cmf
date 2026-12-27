//! GLM-5.4 (`glm_loop`) runtime: a decoder whose middle layers run twice.
//!
//! * The layers `[prelude, prelude + region)` are one shared region that runs
//!   `cycles` times. A cycle starts at `h`, ends at `r`, and hands on
//!   `h + beta * (r - h)` with `beta = sigmoid(gate[cycle](h / rms(h)))`.
//! * Attention is MLA with rotary keys: a position is kept as its normalized
//!   latent and one rotary key shared by the heads, `[nope | rope]` channels,
//!   adjacent pairs rotated together (mRoPE: a pair takes its angle from the
//!   temporal, height or width position; for text the three are equal).
//! * DSA: some layers run an indexer that picks the `topk` past positions the
//!   layer reads, the others read what the last such layer picked. While a
//!   sequence is no longer than `topk` this is plain causal attention.
//! * Every visit of a layer keeps its own keys and values. From the second
//!   cycle on, a region layer reads two banks under one softmax: the first
//!   cycle's, at the positions the first cycle picked (its own included), and
//!   the cycle's own over the last `window` positions.
//! * MoE: sigmoid router, a bias that only takes part in the choice, weights
//!   normalized over the choice and scaled, one shared expert beside them.
//!
//! The reference's orthonormal Hadamard on the indexer's queries and keys is
//! left out: it does not change their products.
//!
//! Ling-3.3-flash (`ling3`) runs here too: no loop, most layers Kimi delta
//! attention, the others this MLA with the heads' maps apart, a gate a head
//! and an indexer over blocks of positions, the experts chosen by groups.

use crate::inference::{rms_norm, rms_norm_into};
use crate::linear_core::{KdaCfg, KdaWeights};
use crate::loader::{Overlay, load_f32, load_matrix};
use crate::pool::Pool;
use crate::qtensor::QTensor;
use cortiq_core::{CmfError, CmfModel, ModelArch, NormStyle};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

pub const ARCH_NAME: &str = "glm_loop";

/// Whether this stack runs `arch_name`: GLM-5.4 or Ling-3.3-flash.
pub fn runs(arch_name: &str) -> bool {
    [ARCH_NAME, crate::ling3::ARCH_NAME].contains(&arch_name)
}

static SEQUENCES: AtomicU64 = AtomicU64::new(1);

fn err(s: impl Into<String>) -> CmfError {
    CmfError::Parse(format!("{ARCH_NAME}: {}", s.into()))
}

pub(crate) fn vec_of(model: &CmfModel, name: &str) -> Result<Vec<f32>, CmfError> {
    load_f32(model, name, &Overlay::None).map_err(err)
}

pub(crate) fn mat_of(model: &Arc<CmfModel>, name: &str) -> Result<QTensor, CmfError> {
    load_matrix(model, name, false, &Overlay::None)
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub dim: usize,
    pub vocab: usize,
    pub nh: usize,
    pub nope: usize,
    pub rope: usize,
    pub v: usize,
    pub lora: usize,
    pub q_lora: usize,
    pub eps: f64,
    pub prelude: usize,
    pub region: usize,
    pub cycles: usize,
    pub window: usize,
    pub ix_nh: usize,
    pub ix_hd: usize,
    pub topk: usize,
    /// Positions one key of the index stands for (1; Ling-3.3-flash 4): it picks `topk / block` whole blocks, and a row always
    /// reads the block it stands in.
    pub block: usize,
    pub experts: usize,
    /// The experts lie in so many groups, and a row chooses in so many of them.
    pub groups: (usize, usize),
    pub top_k: usize,
    pub route_scale: f32,
    pub inter: usize,
    pub moe_inter: usize,
    /// Which position (temporal, height, width) turns each rotary pair, and its frequency.
    pub axes: Vec<u8>,
    pub invf: Vec<f32>,
    /// `(layer, cycle)` of every visit, in execution order.
    pub visits: Vec<(usize, usize)>,
    /// The layers of Kimi delta attention, where there are any.
    pub kda: Option<KdaCfg>,
}

impl Cfg {
    pub fn hd(&self) -> usize {
        self.nope + self.rope
    }

    /// The first visit of `cycle`'s pass over the region.
    pub fn cycle_start(&self, cycle: usize) -> usize {
        self.prelude + cycle * self.region
    }

    /// The most positions a row reads of a bank: whole blocks, and what it stands in of its own.
    pub fn reads(&self) -> usize {
        self.topk + self.block - 1
    }

    /// The visit whose bank a later cycle's visit reads beside its own.
    pub fn first_pass(&self, visit: usize) -> Option<usize> {
        let (layer, cycle) = self.visits[visit];
        (cycle > 0).then_some(layer)
    }
}

pub struct Indexer {
    pub wq: QTensor,
    pub wk: QTensor,
    pub kn_w: Vec<f32>,
    pub kn_b: Vec<f32>,
    /// `[ix_nh, dim]`
    pub wp: Vec<f32>,
    pub blocks: Option<Blocks>,
}

/// A key of the index for a block of positions: theirs, mixed channel by channel by `softmax(gate(x) + ape)`.
pub struct Blocks {
    pub gate: QTensor,
    /// `[block, ix_hd]`
    pub ape: Vec<f32>,
}

/// The heads' own maps from their plain query channels to the latents, and from these to their values.
pub enum Maps {
    /// `kv_b`, `[nh * (nope + v), lora]`.
    Joined(QTensor),
    /// The file and the names of `w_kc` `[nh, nope, lora]` and `w_vc` `[nh, lora, v]` in it.
    Apart(Arc<CmfModel>, [String; 2]),
}

pub struct Attn {
    pub qa: QTensor,
    pub qn: Vec<f32>,
    pub qb: QTensor,
    pub kva: QTensor,
    pub kvn: Vec<f32>,
    pub kvb: Maps,
    pub o: QTensor,
    pub ix: Option<Indexer>,
    /// `[nh, dim]`: what a head says is weighed by the sigmoid of its row's product with the input.
    pub gate: Option<Vec<f32>>,
    /// `kvb` in f32, made on the host's first use.
    kvb_f32: OnceLock<Vec<f32>>,
}

impl Attn {
    /// The heads' maps as `kv_b` has them, `[nh * (nope + v), lora]`: a head's keys, then its values.
    pub fn maps(&self, cfg: &Cfg, pool: Option<&Pool>) -> Result<Vec<f32>, CmfError> {
        let (lora, stride) = (cfg.lora, cfg.nope + cfg.v);
        let mut w = vec![0.0f32; cfg.nh * stride * lora];
        match &self.kvb {
            Maps::Joined(t) => {
                let ptr = crate::audiovae::SendPtr(w.as_mut_ptr());
                // SAFETY: every row is written by one worker.
                over(pool, t.rows(), &|r| t.row_f32(r, unsafe { ptr.row(r * lora, lora) }));
            }
            Maps::Apart(model, [kc, vc]) => {
                let (kc, vc) = (vec_of(model, kc)?, vec_of(model, vc)?);
                if kc.len() != cfg.nh * cfg.nope * lora || vc.len() != cfg.nh * cfg.v * lora {
                    return Err(err("the heads' maps have another shape"));
                }
                for (h, head) in w.chunks_exact_mut(stride * lora).enumerate() {
                    let (keys, values) = head.split_at_mut(cfg.nope * lora);
                    keys.copy_from_slice(&kc[h * cfg.nope * lora..(h + 1) * cfg.nope * lora]);
                    for (i, row) in vc[h * cfg.v * lora..(h + 1) * cfg.v * lora].chunks_exact(cfg.v).enumerate() {
                        row.iter().enumerate().for_each(|(d, &x)| values[d * lora + i] = x);
                    }
                }
            }
        }
        Ok(w)
    }
}

/// gate, up, down
pub type Glu = [QTensor; 3];

pub struct Moe {
    /// `[experts, dim]`
    pub gate: Vec<f32>,
    pub bias: Vec<f32>,
    pub shared: Glu,
    pub experts: Vec<Glu>,
    /// Its experts' gates end at so much, their ups at it and its negative; 0: they do not.
    pub limit: f32,
}

/// What a layer reads the conversation by.
pub enum Mix {
    /// MLA: every position is kept, as its latent.
    Latent(Box<Attn>),
    /// Kimi delta attention: a state of one size, however long the conversation is.
    Delta(Box<KdaWeights>),
}

pub enum Ffn {
    Dense(Glu),
    Moe(Moe),
}

pub struct Layer {
    pub in_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub mix: Mix,
    pub ffn: Ffn,
}

impl Layer {
    pub fn latent(&self) -> Option<&Attn> {
        match &self.mix {
            Mix::Latent(a) => Some(a),
            Mix::Delta(_) => None,
        }
    }

    pub fn index(&self) -> Option<&Indexer> {
        self.latent()?.ix.as_ref()
    }
}

/// The draft layer: `eh([enorm(embed) | hnorm(hidden)])`, one more decoder layer, its own output norm.
pub struct Mtp {
    pub eh: QTensor,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub layer: Layer,
    pub norm: Vec<f32>,
}

pub struct Globals {
    pub model: Arc<CmfModel>,
    pub embed: QTensor,
    pub lm_head: QTensor,
    pub norm: Vec<f32>,
    /// One `(weight, bias)` per cycle.
    pub gates: Vec<(Vec<f32>, f32)>,
    pub mtp: Option<Mtp>,
}

/// The keys and values of one visit, a row a position. The later cycles read
/// only their last `window` rows; the rest stay, so that a conversation can go
/// back to an earlier turn.
#[derive(Default, Clone)]
struct Bank {
    lat: Vec<f32>,
    rk: Vec<f32>,
}

impl Bank {
    fn row(&self, i: usize, cfg: &Cfg) -> (&[f32], &[f32]) {
        (&self.lat[i * cfg.lora..(i + 1) * cfg.lora], &self.rk[i * cfg.rope..(i + 1) * cfg.rope])
    }
}

pub struct State {
    pub sequence_id: u64,
    pub pos: usize,
    /// The conversation so far: what the card reads again after another one has taken its caches.
    pub tokens: Vec<u32>,
    /// The card could not go on with it: the request ends with an error.
    pub failed: bool,
    /// The host's caches hold this conversation.
    on_host: bool,
    banks: Vec<Bank>,
    /// Indexer keys, per layer that has an indexer.
    ix_keys: Vec<Keys>,
    /// The delta layers' states.
    delta: Vec<Vec<f32>>,
    /// Some layers are such: the conversation goes back only to where its state has been kept, behind the first `mark` tokens.
    recurrent: bool,
    mark: usize,
    pub spec: SpecState,
}

/// The index's keys of a conversation, and with [`Blocks`] what the positions add to theirs.
#[derive(Default, Clone)]
pub(crate) struct Keys {
    pub keys: Vec<f32>,
    pub parts: Vec<f32>,
}

impl Drop for State {
    fn drop(&mut self) {
        crate::glm_loop_talks::over(self.sequence_id);
    }
}

/// What the drafts of this conversation have been worth.
#[derive(Default, Clone, Copy)]
pub struct SpecState {
    pub rest: u32,
    pub gain: f32,
    pub wide: bool,
}

impl State {
    pub fn new(cfg: &Cfg, layers: usize) -> Self {
        Self {
            sequence_id: SEQUENCES.fetch_add(1, Ordering::Relaxed),
            pos: 0,
            tokens: Vec::new(),
            failed: false,
            on_host: false,
            banks: vec![Bank::default(); cfg.visits.len()],
            ix_keys: vec![Keys::default(); layers],
            delta: vec![Vec::new(); if cfg.kda.is_some() { layers } else { 0 }],
            recurrent: cfg.kda.is_some(),
            mark: 0,
            spec: SpecState::default(),
        }
    }

    pub fn clear(&mut self) {
        // a question or two are read again sooner than looked for
        if self.tokens.len() >= 64 && !self.on_host && crate::gpu::glm_loop_holds(self.sequence_id) {
            if self.recurrent {
                crate::nemochonk::MARKS.lock().unwrap().insert(self.sequence_id, self.mark);
            }
            crate::glm_loop_talks::park(self.sequence_id, std::mem::take(&mut self.tokens));
        } else {
            crate::glm_loop_talks::over(self.sequence_id);
        }
        self.sequence_id = SEQUENCES.fetch_add(1, Ordering::Relaxed);
        self.host_clear();
        self.tokens.clear();
        self.mark = 0;
        self.spec = SpecState::default();
    }

    fn host_clear(&mut self) {
        self.pos = 0;
        self.on_host = false;
        for b in &mut self.banks {
            *b = Bank::default();
        }
        self.ix_keys.iter_mut().for_each(|k| *k = Keys::default());
        self.delta.iter_mut().for_each(Vec::clear);
    }
}

/// The prompt's pictures as the decoder takes them.
#[derive(Default)]
pub struct Media {
    /// The first position of every picture and how many it owns.
    pub spans: Vec<(usize, usize)>,
    /// Their embeddings, one after another, `[positions, dim]`.
    pub rows: Vec<f32>,
    /// Temporal, height and width positions of the prompt.
    pub places: Vec<[i32; 3]>,
    /// A picture's rows lie around its moment (Ling-3.3-flash), and the text goes on from the moment, not from the furthest row.
    pub centred: bool,
}

impl Media {
    /// The embedding at a position, when a picture owns it.
    pub fn row(&self, pos: usize, dim: usize) -> Option<&[f32]> {
        let mut at = 0;
        for &(first, count) in &self.spans {
            if (first..first + count).contains(&pos) {
                let i = (at + pos - first) * dim;
                return self.rows.get(i..i + dim);
            }
            at += count;
        }
        None
    }

    /// The rotary positions of a token: the prompt's own, then on from where they end.
    pub fn place(&self, pos: usize) -> [i32; 3] {
        self.places.get(pos).copied().unwrap_or_else(|| {
            let last = if self.centred { self.places.last().map(|p| p[0]) } else { self.places.iter().flatten().max().copied() };
            let next = last.map_or(0, |m| m + 1);
            [next + (pos - self.places.len()) as i32; 3]
        })
    }
}

pub(crate) fn place_of(pics: Option<&Media>, pos: usize) -> [i32; 3] {
    pics.map_or([pos as i32; 3], |p| p.place(pos))
}

/// cos and sin of every rotary pair at a position.
pub fn turns(cfg: &Cfg, at: [i32; 3], dst: &mut [f32]) {
    for (i, (&a, &f)) in cfg.axes.iter().zip(&cfg.invf).enumerate() {
        let t = at[a as usize] as f32 * f;
        dst[2 * i] = t.cos();
        dst[2 * i + 1] = t.sin();
    }
}

/// The embeddings and angles of `ids` from position `pos0` on, for a card.
pub(crate) fn enter(g: &Globals, cfg: &Cfg, ids: &[u32], pos0: usize, pics: Option<&Media>, rows: &mut [f32], cs: &mut [f32]) {
    for (r, ((&t, row), cs)) in ids.iter().zip(rows.chunks_exact_mut(cfg.dim)).zip(cs.chunks_exact_mut(cfg.rope)).enumerate() {
        match pics.and_then(|p| p.row(pos0 + r, cfg.dim)) {
            Some(e) => row.copy_from_slice(e),
            None => g.embed.row_f32(t as usize, row),
        }
        turns(cfg, place_of(pics, pos0 + r), cs);
    }
}

pub(crate) fn turn(x: &mut [f32], cs: &[f32]) {
    for (p, c) in x.chunks_exact_mut(2).zip(cs.chunks_exact(2)) {
        (p[0], p[1]) = (p[0] * c[0] - p[1] * c[1], p[1] * c[0] + p[0] * c[1]);
    }
}

pub(crate) fn load_glu(m: &Arc<CmfModel>, p: &str) -> Result<Glu, CmfError> {
    Ok([mat_of(m, &format!("{p}.gate_proj.weight"))?, mat_of(m, &format!("{p}.up_proj.weight"))?, mat_of(m, &format!("{p}.down_proj.weight"))?])
}

/// The latent attention of the layer `p`; `blocks`, `apart`: as Ling-3.3-flash has it.
pub(crate) fn load_attn(m: &Arc<CmfModel>, p: &str, full: bool, ling: bool) -> Result<Attn, CmfError> {
    let a = format!("{p}self_attn.");
    let w = |n: &str| mat_of(m, &format!("{a}{n}.weight"));
    let v = |n: &str| vec_of(m, &format!("{a}{n}"));
    let ix = if full {
        Some(Indexer {
            wq: w("indexer.wq_b")?,
            wk: w("indexer.wk")?,
            kn_w: v("indexer.k_norm.weight")?,
            kn_b: v("indexer.k_norm.bias")?,
            wp: v("indexer.weights_proj.weight")?,
            blocks: if ling { Some(Blocks { gate: w("indexer.wk_gate")?, ape: v("indexer.wk_gate_ape")? }) } else { None },
        })
    } else {
        None
    };
    Ok(Attn {
        qa: w("q_a_proj")?,
        qn: v("q_a_layernorm.weight")?,
        qb: w("q_b_proj")?,
        kva: w("kv_a_proj_with_mqa")?,
        kvn: v("kv_a_layernorm.weight")?,
        kvb: if ling { Maps::Apart(m.clone(), ["w_kc", "w_vc"].map(|n| format!("{a}{n}"))) } else { Maps::Joined(w("kv_b_proj")?) },
        o: w("o_proj")?,
        ix,
        gate: if ling { Some(v("g_proj.weight")?) } else { None },
        kvb_f32: OnceLock::new(),
    })
}

pub(crate) fn load_layer(m: &Arc<CmfModel>, p: &str, mix: Mix, dense: bool, experts: usize, limit: f32) -> Result<Layer, CmfError> {
    let f = format!("{p}mlp");
    let ffn = if dense {
        Ffn::Dense(load_glu(m, &f)?)
    } else {
        Ffn::Moe(Moe {
            limit,
            gate: vec_of(m, &format!("{f}.gate.weight"))?,
            bias: vec_of(m, &format!("{f}.gate.e_score_correction_bias"))?,
            shared: load_glu(m, &format!("{f}.shared_experts"))?,
            experts: (0..experts).map(|e| load_glu(m, &format!("{f}.experts.{e}"))).collect::<Result<_, _>>()?,
        })
    };
    Ok(Layer {
        in_norm: vec_of(m, &format!("{p}input_layernorm.weight"))?,
        post_norm: vec_of(m, &format!("{p}post_attention_layernorm.weight"))?,
        mix,
        ffn,
    })
}

/// Which of the temporal, height and width positions turns each rotary pair:
/// they take turns, one whose section is used up is passed over.
fn mrope_axes(section: &[usize]) -> Vec<u8> {
    let mut left = section.to_vec();
    (0..section.iter().sum::<usize>())
        .map(|pair| {
            let mut a = pair % left.len();
            while left[a] == 0 {
                a = (a + 1) % left.len();
            }
            left[a] -= 1;
            a as u8
        })
        .collect()
}

pub fn load(model: &Arc<CmfModel>, arch: &ModelArch) -> Result<(Globals, Vec<Layer>, Cfg, State), CmfError> {
    if arch.arch_name == crate::ling3::ARCH_NAME {
        return crate::ling3::load(model, arch);
    }
    let prov = model.header.provenance.as_ref().and_then(|p| p.get("glm_loop")).ok_or_else(|| err("the header has no provenance.glm_loop"))?;
    let tc = prov.get("text_config").ok_or_else(|| err("the header has no text_config"))?;
    let u = |k: &str| tc.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).ok_or_else(|| err(format!("text_config has no {k}")));
    let n_layers = u("num_hidden_layers")?;
    let (prelude, region, cycles, coda) = (u("loop_prelude_layers")?, u("loop_layers")?, u("loop_cycles")?, u("loop_coda_layers")?);
    if prelude + region + coda != n_layers || cycles == 0 {
        return Err(err(format!("{prelude} + {region} + {coda} layers of {n_layers}, {cycles} cycles")));
    }
    // for measurements: fewer cycles than the model was trained with
    let cycles = std::env::var("CMF_GLM_CYCLES").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(cycles, |n| n.clamp(1, cycles));
    let kinds = |k: &str, yes: &str| -> Option<Vec<bool>> {
        let v: Vec<bool> = tc.get(k)?.as_array()?.iter().map(|x| x.as_str() == Some(yes)).collect();
        (v.len() == n_layers).then_some(v)
    };
    let full = kinds("indexer_types", "full").unwrap_or_else(|| (0..n_layers).map(|i| i < 3 || i % 4 == 2).collect());
    let first_dense = u("first_k_dense_replace").unwrap_or(0);
    let dense = kinds("mlp_layer_types", "dense").unwrap_or_else(|| (0..n_layers).map(|i| i < first_dense).collect());
    let rp = tc.get("rope_parameters").ok_or_else(|| err("text_config has no rope_parameters"))?;
    let theta = rp.get("rope_theta").and_then(|x| x.as_f64()).unwrap_or(arch.rope_theta);
    let rope = u("qk_rope_head_dim")?;
    let section: Vec<usize> = rp
        .get("mrope_section")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
        .unwrap_or_else(|| vec![rope / 2]);
    if section.iter().sum::<usize>() * 2 != rope {
        return Err(err(format!("mrope_section {section:?} for {rope} rotary channels")));
    }
    let experts = arch.moe.as_ref().map(|m| m.num_experts).ok_or_else(|| err("the header has no moe"))?;
    let mut visits: Vec<(usize, usize)> = (0..prelude).map(|l| (l, 0)).collect();
    for c in 0..cycles {
        visits.extend((prelude..prelude + region).map(|l| (l, c)));
    }
    visits.extend((prelude + region..n_layers).map(|l| (l, 0)));
    let cfg = Cfg {
        dim: u("hidden_size")?,
        vocab: u("vocab_size")?,
        nh: u("num_attention_heads")?,
        nope: u("qk_nope_head_dim")?,
        rope,
        v: u("v_head_dim")?,
        lora: u("kv_lora_rank")?,
        q_lora: u("q_lora_rank")?,
        eps: tc.get("rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(arch.rms_norm_eps),
        prelude,
        region,
        cycles,
        window: u("loop_swa_window")?,
        ix_nh: u("index_n_heads")?,
        ix_hd: u("index_head_dim")?,
        topk: u("index_topk")?,
        block: 1,
        experts,
        groups: (1, 1),
        top_k: u("num_experts_per_tok")?,
        route_scale: tc.get("routed_scaling_factor").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
        inter: u("intermediate_size")?,
        moe_inter: u("moe_intermediate_size")?,
        axes: mrope_axes(&section),
        // the reference computes these in f32
        invf: (0..rope / 2).map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / rope as f32)).collect(),
        visits,
        kda: None,
    };
    let layer = |p: &str, full: bool, dense: bool, experts: usize| load_layer(model, p, Mix::Latent(Box::new(load_attn(model, p, full, false)?)), dense, experts, 0.0);
    let layers = (0..n_layers).map(|i| layer(&format!("model.layers.{i}."), full[i], dense[i], experts)).collect::<Result<Vec<_>, _>>()?;
    if layers.first().is_none_or(|l| l.index().is_none()) {
        return Err(err("the first layer has no indexer"));
    }
    let gates = (0..cycles)
        .map(|c| {
            let b = vec_of(model, &format!("loop_region_gate_1_{c}.bias"))?;
            Ok((vec_of(model, &format!("loop_region_gate_1_{c}.weight"))?, b.first().copied().unwrap_or(0.0)))
        })
        .collect::<Result<Vec<_>, CmfError>>()?;
    let mtp = if model.tensor("model.mtp.0.eh_proj.weight").is_some() {
        let p = "model.mtp.0.";
        let kept = model.tensor("model.mtp.0.mlp.gate.weight").map_or(experts, |t| t.shape[0]);
        Some(Mtp {
            eh: mat_of(model, &format!("{p}eh_proj.weight"))?,
            enorm: vec_of(model, &format!("{p}enorm.weight"))?,
            hnorm: vec_of(model, &format!("{p}hnorm.weight"))?,
            layer: layer(p, true, false, kept)?,
            norm: vec_of(model, &format!("{p}shared_head.norm.weight"))?,
        })
    } else {
        None
    };
    let globals = Globals {
        model: model.clone(),
        embed: mat_of(model, "model.embed_tokens.weight")?,
        lm_head: mat_of(model, "lm_head.weight")?,
        norm: vec_of(model, "model.norm.weight")?,
        gates,
        mtp,
    };
    let state = State::new(&cfg, n_layers);
    Ok((globals, layers, cfg, state))
}

pub(crate) fn over(pool: Option<&Pool>, n: usize, f: &(dyn Fn(usize) + Sync)) {
    match pool {
        Some(p) if n > 1 => p.run_rows(n, &|lo, hi| (lo..hi).for_each(f)),
        _ => (0..n).for_each(f),
    }
}

fn norm_rows(x: &[f32], w: &[f32], eps: f64) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (o, r) in out.chunks_exact_mut(w.len()).zip(x.chunks_exact(w.len())) {
        rms_norm_into(r, w, eps, NormStyle::Qwen, o);
    }
    out
}

pub(crate) fn mm(w: &QTensor, x: &[f32], n: usize, pool: Option<&Pool>) -> Vec<f32> {
    let mut out = vec![0.0f32; n * w.rows()];
    if n == 1 { w.matvec(x, &mut out, pool) } else { w.matmat(x, n, &mut out, pool) }
    out
}

/// What the rows of a batch read: `None` = every position up to the row's own.
pub(crate) type Picks = Vec<Option<Vec<u32>>>;

/// The indexer of a layer over `n` rows at `pos0`: its keys join `keys`, then each row picks its positions.
#[allow(clippy::too_many_arguments)]
fn pick(ix: &Indexer, cfg: &Cfg, xn: &[f32], qr: &[f32], n: usize, pos0: usize, cs: &[f32], keys: &mut Vec<f32>, pool: Option<&Pool>) -> Picks {
    let (nh, hd, dim) = (cfg.ix_nh, cfg.ix_hd, cfg.dim);
    let mut k = mm(&ix.wk, xn, n, pool);
    for (r, k) in k.chunks_exact_mut(hd).enumerate() {
        let x = k.to_vec();
        crate::nemochonk::layer_norm(&x, &ix.kn_w, &ix.kn_b, 1e-6, k);
        turn(&mut k[..cfg.rope], &cs[r * cfg.rope..(r + 1) * cfg.rope]);
    }
    keys.truncate(pos0 * hd);
    keys.extend_from_slice(&k);
    if pos0 + n <= cfg.topk {
        return vec![None; n];
    }
    let mut q = mm(&ix.wq, qr, n, pool);
    for (i, q) in q.chunks_exact_mut(hd).enumerate() {
        let r = i / nh;
        turn(&mut q[..cfg.rope], &cs[r * cfg.rope..(r + 1) * cfg.rope]);
    }
    let scale = (hd as f32).powf(-0.5) * (nh as f32).powf(-0.5);
    let keys = &keys[..];
    let picks: Vec<OnceLock<Option<Vec<u32>>>> = (0..n).map(|_| OnceLock::new()).collect();
    over(pool, n, &|r| {
        let len = pos0 + r + 1;
        if len <= cfg.topk {
            let _ = picks[r].set(None);
            return;
        }
        let x = &xn[r * dim..(r + 1) * dim];
        let w: Vec<f32> = (0..nh).map(|h| dot(&ix.wp[h * dim..(h + 1) * dim], x) * scale).collect();
        let score: Vec<f32> = keys[..len * hd]
            .chunks_exact(hd)
            .map(|k| (0..nh).map(|h| w[h] * dot(&q[(r * nh + h) * hd..(r * nh + h + 1) * hd], k).max(0.0)).sum())
            .collect();
        let mut order: Vec<u32> = (0..len as u32).collect();
        order.select_nth_unstable_by(cfg.topk - 1, |&a, &b| score[b as usize].total_cmp(&score[a as usize]).then(a.cmp(&b)));
        order.truncate(cfg.topk);
        order.sort_unstable();
        let _ = picks[r].set(Some(order));
    });
    picks.into_iter().map(|p| p.into_inner().unwrap_or(None)).collect()
}

/// MLA with `kv_b` absorbed: per head the query goes through the keys' half
/// once, scores are its products with the latents, the latents' mix goes
/// through the values' half.
#[allow(clippy::too_many_arguments)]
fn attend(a: &Attn, cfg: &Cfg, q: &[f32], n: usize, pos0: usize, own: &Bank, first: Option<&Bank>, picks: &Picks, pool: Option<&Pool>) -> Vec<f32> {
    let (nh, hd, nope, v, lora) = (cfg.nh, cfg.hd(), cfg.nope, cfg.v, cfg.lora);
    let stride = nope + v;
    let kvb = a.kvb_f32.get_or_init(|| a.maps(cfg, pool).unwrap_or_else(|e| panic!("{e}")));
    let scale = (hd as f32).powf(-0.5);
    let mut out = vec![0.0f32; n * nh * v];
    let ptr = crate::audiovae::SendPtr(out.as_mut_ptr());
    over(pool, n * nh, &|i| {
        let (r, h) = (i / nh, i % nh);
        let p = pos0 + r;
        let qh = &q[i * hd..(i + 1) * hd];
        let mut qp = vec![0.0f32; lora];
        for (d, &x) in qh[..nope].iter().enumerate() {
            axpy(&mut qp, x, &kvb[(h * stride + d) * lora..(h * stride + d + 1) * lora]);
        }
        let mut rows: Vec<(&[f32], &[f32])> = Vec::new();
        let bank = first.unwrap_or(own);
        match &picks[r] {
            None => rows.extend((0..=p).map(|j| bank.row(j, cfg))),
            Some(s) => rows.extend(s.iter().map(|&j| bank.row(j as usize, cfg))),
        }
        if first.is_some() {
            rows.extend(((p + 1).saturating_sub(cfg.window)..=p).map(|j| own.row(j, cfg)));
        }
        let mut s: Vec<f32> = rows.iter().map(|(l, k)| (dot(&qp, l) + dot(&qh[nope..], k)) * scale).collect();
        let top = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0.0;
        for x in &mut s {
            *x = (*x - top).exp();
            z += *x;
        }
        let mut mix = vec![0.0f32; lora];
        for (x, (l, _)) in s.iter().zip(&rows) {
            axpy(&mut mix, x / z, l);
        }
        // SAFETY: every row and head writes its own slice.
        for (d, o) in unsafe { ptr.row(i * v, v) }.iter_mut().enumerate() {
            let at = h * stride + nope + d;
            *o = dot(&kvb[at * lora..(at + 1) * lora], &mix);
        }
    });
    out
}

fn glu(w: &Glu, x: &[f32], n: usize, limit: f32, pool: Option<&Pool>) -> Vec<f32> {
    let mut g = mm(&w[0], x, n, pool);
    let u = mm(&w[1], x, n, pool);
    for (g, &u) in g.iter_mut().zip(&u) {
        let s = *g * sigmoid(*g);
        *g = if limit > 0.0 { s.min(limit) * u.clamp(-limit, limit) } else { s * u };
    }
    mm(&w[2], &g, n, pool)
}

/// The experts of one row, the best first, with their weights.
pub fn route(m: &Moe, cfg: &Cfg, x: &[f32]) -> Vec<(usize, f32)> {
    let s: Vec<f32> = m.gate.chunks_exact(cfg.dim).map(|g| sigmoid(dot(g, x))).collect();
    let mut order: Vec<usize> = (0..s.len()).collect();
    let (groups, chosen) = cfg.groups;
    if chosen < groups {
        let each = s.len() / groups;
        // a group is worth its two best
        let worth = |g: usize| {
            let (a, b) = (g * each..(g + 1) * each).map(|e| s[e] + m.bias[e]).fold((f32::NEG_INFINITY, f32::NEG_INFINITY), |(a, b), v| if v > a { (v, a) } else { (a, b.max(v)) });
            a + b
        };
        let mut best: Vec<(usize, f32)> = (0..groups).map(|g| (g, worth(g))).collect();
        best.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        order.retain(|e| best[..chosen].iter().any(|g| g.0 == e / each));
    }
    order.sort_unstable_by(|&a, &b| (s[b] + m.bias[b]).total_cmp(&(s[a] + m.bias[a])).then(a.cmp(&b)));
    order.truncate(cfg.top_k);
    let sum = order.iter().map(|&e| s[e]).sum::<f32>() + 1e-20;
    order.into_iter().map(|e| (e, s[e] / sum * cfg.route_scale)).collect()
}

fn moe(m: &Moe, cfg: &Cfg, li: usize, x: &[f32], n: usize, pool: Option<&Pool>) -> Vec<f32> {
    let dim = cfg.dim;
    let picks: Vec<Vec<(usize, f32)>> = x.chunks_exact(dim).map(|r| route(m, cfg, r)).collect();
    for p in &picks {
        crate::pipeline::moe_trace_at(li as i32, &p.iter().map(|e| e.0).collect::<Vec<_>>());
    }
    let mut out = glu(&m.shared, x, n, m.limit, pool);
    let mut rows: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = Default::default();
    for (r, p) in picks.iter().enumerate() {
        for &(e, w) in p {
            rows.entry(e).or_default().push((r, w));
        }
    }
    for (e, rs) in rows {
        let part: Vec<f32> = rs.iter().flat_map(|&(r, _)| x[r * dim..(r + 1) * dim].iter().copied()).collect();
        let y = glu(&m.experts[e], &part, rs.len(), m.limit, pool);
        for (&(r, w), y) in rs.iter().zip(y.chunks_exact(dim)) {
            axpy(&mut out[r * dim..(r + 1) * dim], w, y);
        }
    }
    out
}

/// The rows of `xs` through the experts a card does not hold: `away`, (expert, row) in the experts' order; a row of output each.
pub(crate) fn host_experts(cfg: &Cfg, moe: &Moe, away: &[(usize, usize)], xs: &[&[f32]]) -> Result<Vec<f32>, String> {
    let dim = cfg.dim;
    let mut y = Vec::new();
    let pairs: Vec<(usize, usize, f32)> = away.iter().map(|&(e, r)| (e, r, 1.0)).collect();
    host_experts_with(cfg, moe, &pairs, None, xs, |scr| {
        y.clear();
        y.extend_from_slice(&scr.y[..pairs.len() * dim]);
    })?;
    Ok(y)
}

/// Reusable scratch buffers for [`host_experts_sum`] and [`host_experts`], avoiding ~50 MB/layer heap page faults.
#[derive(Default)]
struct HostScratch {
    gu: Vec<f32>,
    mid: Vec<f32>,
    y: Vec<f32>,
}

/// The rows of `xs` through the experts a card does not hold: `away`, (expert, row, weight) in the experts' order, accumulated
/// directly into `out[dest * dim..]` where `dest = place.map_or(r, |p| p[r] as usize)`. `first`: zero `out` before adding.
pub(crate) fn host_experts_sum(
    cfg: &Cfg,
    moe: &Moe,
    away: &[(usize, usize, f32)],
    place: Option<&[u32]>,
    xs: &[&[f32]],
    out: &mut [f32],
    first: bool,
) -> Result<(), String> {
    if first {
        out.fill(0.0);
    }
    if away.is_empty() {
        return Ok(());
    }
    let dim = cfg.dim;
    host_experts_with(cfg, moe, away, place, xs, |scr| {
        for (&(_, r, w), y) in away.iter().zip(scr.y[..away.len() * dim].chunks_exact(dim)) {
            let dest = place.map_or(r, |p| p[r] as usize);
            out[dest * dim..(dest + 1) * dim].iter_mut().zip(y).for_each(|(o, &v)| *o += w * v);
        }
    })
}

fn host_experts_with(
    cfg: &Cfg,
    moe: &Moe,
    away: &[(usize, usize, f32)],
    place: Option<&[u32]>,
    xs: &[&[f32]],
    on_done: impl FnOnce(&HostScratch),
) -> Result<(), String> {
    use crate::qtensor::{HostBatch, float_activations_scope, q2tp_host_rows, q4tp_host_rows, tiledp_matmat_host_own_then};
    const OUT: &str = "an expert outside the file";
    let (dim, inter, total) = (cfg.dim, cfg.moe_inter, away.len());
    let mut sets: Vec<(usize, Vec<usize>)> = Vec::new();
    for &(e, r, _) in away {
        let xi = place.map_or(r, |p| p[r] as usize);
        match sets.last_mut() {
            Some((l, rows)) if *l == e => rows.push(xi),
            _ => sets.push((e, vec![xi])),
        }
    }
    let Some(first) = sets.first() else { return Ok(()) };
    // the threads below take one job at a time, whichever card or stack asks
    static TURN: std::sync::Mutex<HostScratch> = std::sync::Mutex::new(HostScratch { gu: Vec::new(), mid: Vec::new(), y: Vec::new() });
    let mut scr = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let model = moe.experts[first.0][0].model_arc().ok_or(OUT)?;
    let held = crate::nemochonk_host::ExpertBytes::of(&model);
    let pool = crate::nemochonk_host::host_pool();
    // y = W x of the matrices `js` of every expert, its rows' outputs one after another, those of `js` behind each other
    let run = |js: &[usize], xs: &[&[f32]], offs: &[Vec<usize>], out: &mut [f32], rows: usize| -> Result<(), String> {
        let mut rest = &mut *out;
        let mut batch = Vec::with_capacity(sets.len() * js.len());
        let mut exact = true;
        for ((e, _), x_offs) in sets.iter().zip(offs) {
            for &j in js {
                let w = &moe.experts[*e][j];
                let dtype = w.model_dtype().ok_or(OUT)?;
                exact = dtype == cortiq_core::TensorDtype::Q4TiledP;
                let (own, tail) = rest.split_at_mut(x_offs.len() * rows);
                rest = tail;
                batch.push(HostBatch { dtype, bytes: held.get(w.model_idx().ok_or(OUT)?), rows, x_offs, out: own });
            }
        }
        let done = match exact {
            true => q4tp_host_rows(&mut batch, xs, Some(pool)) || float_activations_scope(|| tiledp_matmat_host_own_then(&mut batch, xs, Some(pool), true, None)),
            false => q2tp_host_rows(&mut batch, xs, Some(pool)) || tiledp_matmat_host_own_then(&mut batch, xs, Some(pool), false, None),
        };
        if !done {
            // no kernel for the codec here: the tensors' own way
            let mut to = out.chunks_exact_mut(rows);
            for ((e, _), x_offs) in sets.iter().zip(offs) {
                for &j in js {
                    for (&x, y) in x_offs.iter().zip(&mut to) {
                        moe.experts[*e][j].matvec(xs[x], y, Some(pool));
                    }
                }
            }
        }
        Ok(())
    };
    let offs: Vec<Vec<usize>> = sets.iter().map(|s| s.1.clone()).collect();
    let t = std::time::Instant::now();
    // an expert's gate rows, then its up rows: one round of the threads for both; grow only, never free between layers
    let (gu_need, mid_need, y_need) = (2 * total * inter, total * inter, total * dim);
    if scr.gu.len() < gu_need {
        scr.gu.resize(gu_need, 0.0);
    }
    if scr.mid.len() < mid_need {
        scr.mid.resize(mid_need, 0.0);
    }
    if scr.y.len() < y_need {
        scr.y.resize(y_need, 0.0);
    }
    let HostScratch { gu, mid, y } = &mut *scr;
    run(&[0, 1], xs, &offs, &mut gu[..gu_need], inter)?;
    let t_gu = t.elapsed();
    let mut at = 0;
    for (_, rows) in &sets {
        let n = rows.len() * inter;
        let (g, u) = gu[2 * at..2 * (at + n)].split_at(n);
        silu_mul(g, u, &mut mid[at..at + n], moe.limit);
        at += n;
    }
    let t_mid = t.elapsed();
    let mids: Vec<&[f32]> = mid[..mid_need].chunks_exact(inter).collect();
    let mut at = 0;
    let own: Vec<Vec<usize>> = sets
        .iter()
        .map(|s| {
            at += s.1.len();
            (at - s.1.len()..at).collect()
        })
        .collect();
    run(&[2], &mids, &own, &mut y[..y_need], dim)?;
    host_times(sets.len(), [t_gu, t_mid - t_gu, t.elapsed() - t_mid]);
    on_done(&scr);
    Ok(())
}

/// `CMF_GLM_PROF`: where the host's part of a layer's experts goes, a line every 1024 calls.
fn host_times(experts: usize, parts: [std::time::Duration; 3]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SUM: std::sync::Mutex<([f64; 3], usize, usize)> = std::sync::Mutex::new(([0.0; 3], 0, 0));
    if !*ON.get_or_init(|| std::env::var_os("CMF_GLM_PROF").is_some()) {
        return;
    }
    let mut s = SUM.lock().unwrap();
    s.0.iter_mut().zip(parts).for_each(|(a, b)| *a += b.as_secs_f64() * 1e6);
    (s.1, s.2) = (s.1 + 1, s.2 + experts);
    if s.1 == 1024 {
        let [gu, act, down] = s.0.map(|x| x / 1024.0);
        eprintln!("glm_loop host: {:.2} experts a call, gate and up {gu:.0} us, their product {act:.0}, down {down:.0}", s.2 as f64 / 1024.0);
        *s = ([0.0; 3], 0, 0);
    }
}

/// out = silu(g) * u; with a `limit` the one at most that, the other within it and its negative.
pub(crate) fn silu_mul(g: &[f32], u: &[f32], out: &mut [f32], limit: f32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: checked above.
        return unsafe { silu_mul_avx2(g, u, out, limit) };
    }
    silu_mul_all(g, u, out, limit)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn silu_mul_avx2(g: &[f32], u: &[f32], out: &mut [f32], limit: f32) {
    silu_mul_all(g, u, out, limit)
}

#[inline(always)]
fn silu_mul_all(g: &[f32], u: &[f32], out: &mut [f32], limit: f32) {
    if limit > 0.0 { silu_mul_body::<true>(g, u, out, limit) } else { silu_mul_body::<false>(g, u, out, 0.0) }
}

/// The exponential as 2^n e^r with e^r by its series up to r^7, |r| <= ln 2 / 2: right to about 2e-7, and a loop the compiler
/// turns into vectors, which it does not with the library's.
#[inline(always)]
fn silu_mul_body<const BOUND: bool>(g: &[f32], u: &[f32], out: &mut [f32], limit: f32) {
    for ((o, &g), &u) in out.iter_mut().zip(g).zip(u) {
        let x = (-g).clamp(-87.0, 88.0);
        // the number of twos sits in the low bits of the sum
        let k = x * std::f32::consts::LOG2_E + 12_582_912.0;
        let n = k - 12_582_912.0;
        let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
        let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0)))))));
        let two = f32::from_bits((k.to_bits() << 23).wrapping_add(0x3F80_0000));
        *o = if BOUND { (g / (1.0 + p * two)).min(limit) * u.max(-limit).min(limit) } else { g * u / (1.0 + p * two) };
    }
}

struct Rows<'a> {
    n: usize,
    pos0: usize,
    /// cos and sin of the rotary pairs, `[n, rope]`
    cs: &'a [f32],
}

/// One visit of a layer. `first` is the first cycle's bank, with the picks made there.
#[allow(clippy::too_many_arguments)]
fn visit(l: &Layer, li: usize, cfg: &Cfg, h: &mut [f32], at: &Rows<'_>, own: &mut Bank, first: Option<&Bank>, picks: &mut Picks, keys: &mut Keys, delta: &mut Vec<f32>, pool: Option<&Pool>) {
    let n = at.n;
    let xn = norm_rows(h, &l.in_norm, cfg.eps);
    let y = match (&l.mix, &cfg.kda) {
        (Mix::Latent(a), _) => latent(a, cfg, &xn, at, own, first, picks, keys, pool),
        (Mix::Delta(w), Some(k)) => crate::linear_core::kda_forward_batch(&xn, n, w, k, delta, pool),
        (Mix::Delta(_), None) => unreachable!("a delta layer without its geometry"),
    };
    axpy(h, 1.0, &y);
    let xn = norm_rows(h, &l.post_norm, cfg.eps);
    let y = match &l.ffn {
        Ffn::Dense(w) => glu(w, &xn, n, 0.0, pool),
        Ffn::Moe(m) => moe(m, cfg, li, &xn, n, pool),
    };
    axpy(h, 1.0, &y);
}

/// The latent attention of a visit over its normed rows.
#[allow(clippy::too_many_arguments)]
fn latent(a: &Attn, cfg: &Cfg, xn: &[f32], at: &Rows<'_>, own: &mut Bank, first: Option<&Bank>, picks: &mut Picks, keys: &mut Keys, pool: Option<&Pool>) -> Vec<f32> {
    let n = at.n;
    let qr = norm_rows(&mm(&a.qa, &xn, n, pool), &a.qn, cfg.eps);
    let mut q = mm(&a.qb, &qr, n, pool);
    for (i, q) in q.chunks_exact_mut(cfg.hd()).enumerate() {
        let r = i / cfg.nh;
        turn(&mut q[cfg.nope..], &at.cs[r * cfg.rope..(r + 1) * cfg.rope]);
    }
    let mut kv = mm(&a.kva, &xn, n, pool);
    own.lat.truncate(at.pos0 * cfg.lora);
    own.rk.truncate(at.pos0 * cfg.rope);
    for (r, kv) in kv.chunks_exact_mut(cfg.lora + cfg.rope).enumerate() {
        let (lat, rk) = kv.split_at_mut(cfg.lora);
        own.lat.extend(rms_norm(lat, &a.kvn, cfg.eps, NormStyle::Qwen));
        turn(rk, &at.cs[r * cfg.rope..(r + 1) * cfg.rope]);
        own.rk.extend_from_slice(rk);
    }
    if first.is_none()
        && let Some(ix) = &a.ix
    {
        *picks = match &ix.blocks {
            Some(b) => crate::ling3::pick(ix, b, cfg, xn, &qr, n, at.pos0, at.cs, keys, pool),
            None => pick(ix, cfg, xn, &qr, n, at.pos0, at.cs, &mut keys.keys, pool),
        };
    }
    let mut y = attend(a, cfg, &q, n, at.pos0, own, first, picks, pool);
    if let Some(gate) = &a.gate {
        for (i, y) in y.chunks_exact_mut(cfg.v).enumerate() {
            let (r, h) = (i / cfg.nh, i % cfg.nh);
            let g = sigmoid(dot(&gate[h * cfg.dim..(h + 1) * cfg.dim], &xn[r * cfg.dim..(r + 1) * cfg.dim]));
            y.iter_mut().for_each(|v| *v *= g);
        }
    }
    mm(&a.o, &y, n, pool)
}

/// `beta` of a cycle for one row: how much of the cycle's change is kept.
fn beta(gate: &(Vec<f32>, f32), h: &[f32]) -> f32 {
    let ms = h.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / h.len() as f64;
    let inv = 1.0 / (ms + f32::EPSILON as f64).sqrt() as f32;
    sigmoid(dot(&gate.0, h) * inv + gate.1)
}

/// `ids` at `pos0` on the host; the hidden rows after the last layer, before the output norm.
#[allow(clippy::too_many_arguments)]
fn host_rows(g: &Globals, layers: &[Layer], cfg: &Cfg, st: &mut State, ids: &[u32], pos0: usize, pool: Option<&Pool>, pics: Option<&Media>) -> Vec<f32> {
    let (n, dim) = (ids.len(), cfg.dim);
    let mut h = vec![0.0f32; n * dim];
    let mut cs = vec![0.0f32; n * cfg.rope];
    for (r, &t) in ids.iter().enumerate() {
        let row = &mut h[r * dim..(r + 1) * dim];
        match pics.and_then(|p| p.row(pos0 + r, dim)) {
            Some(e) => row.copy_from_slice(e),
            None => g.embed.row_f32(t as usize, row),
        }
        turns(cfg, place_of(pics, pos0 + r), &mut cs[r * cfg.rope..(r + 1) * cfg.rope]);
    }
    let at = Rows { n, pos0, cs: &cs };
    if pos0 == 0 {
        st.delta.iter_mut().for_each(Vec::clear);
    }
    let mut none = Vec::new();
    let mut picks: Picks = vec![None; n];
    let mut region: Vec<Picks> = Vec::new();
    // the first cycle's last picks: where the layers after the region go on
    let mut start: Vec<f32> = Vec::new();
    for vi in 0..cfg.visits.len() {
        let (li, cycle) = cfg.visits[vi];
        let inside = (cfg.prelude..cfg.prelude + cfg.region).contains(&li);
        if inside && li == cfg.prelude {
            start = h.clone();
        }
        let (before, rest) = st.banks.split_at_mut(vi);
        let own = &mut rest[0];
        if let Some(fi) = cfg.first_pass(vi) {
            let mut p = std::mem::take(&mut region[li - cfg.prelude]);
            visit(&layers[li], li, cfg, &mut h, &at, own, Some(&before[fi]), &mut p, &mut st.ix_keys[li], &mut none, pool);
            region[li - cfg.prelude] = p;
        } else {
            visit(&layers[li], li, cfg, &mut h, &at, own, None, &mut picks, &mut st.ix_keys[li], st.delta.get_mut(li).unwrap_or(&mut none), pool);
            if inside {
                region.push(picks.clone());
            }
        }
        if inside && li + 1 == cfg.prelude + cfg.region {
            for (h, s) in h.chunks_exact_mut(dim).zip(start.chunks_exact(dim)) {
                let b = beta(&g.gates[cycle], s);
                for (h, &s) in h.iter_mut().zip(s) {
                    *h = s + b * (*h - s);
                }
            }
        }
    }
    st.on_host = true;
    st.pos = pos0 + n;
    st.tokens.truncate(pos0);
    st.tokens.extend_from_slice(ids);
    h
}

fn head(g: &Globals, cfg: &Cfg, h: &[f32], pool: Option<&Pool>, logits: &mut Vec<f32>) {
    let x = norm_rows(h, &g.norm, cfg.eps);
    *logits = mm(&g.lm_head, &x, h.len() / cfg.dim, pool);
}

/// The logits of every row of `ids`, a fresh conversation on the host.
pub fn all_logits(g: &Globals, layers: &[Layer], cfg: &Cfg, st: &mut State, ids: &[u32], pool: Option<&Pool>, pics: Option<&Media>) -> Vec<f32> {
    st.clear();
    let h = host_rows(g, layers, cfg, st, ids, 0, pool, pics);
    let mut out = Vec::new();
    head(g, cfg, &h, pool, &mut out);
    out
}

/// What the draft layer says after each token of `ids[1..]` on the host: its
/// logits, row `i` for the token after `ids[i + 1]`.
pub fn draft_logits(g: &Globals, layers: &[Layer], cfg: &Cfg, ids: &[u32], pool: Option<&Pool>, normed: bool) -> Option<Vec<f32>> {
    let m = g.mtp.as_ref()?;
    let mut st = State::new(cfg, layers.len());
    let h = host_rows(g, layers, cfg, &mut st, ids, 0, pool, None);
    let (n, dim) = (ids.len() - 1, cfg.dim);
    let h = if normed { norm_rows(&h, &g.norm, cfg.eps) } else { h };
    let hn = norm_rows(&h[..n * dim], &m.hnorm, cfg.eps);
    let mut x = vec![0.0f32; 2 * n * dim];
    let mut cs = vec![0.0f32; n * cfg.rope];
    let mut e = vec![0.0f32; dim];
    for r in 0..n {
        g.embed.row_f32(ids[r + 1] as usize, &mut e);
        rms_norm_into(&e, &m.enorm, cfg.eps, NormStyle::Qwen, &mut x[2 * r * dim..(2 * r + 1) * dim]);
        x[(2 * r + 1) * dim..(2 * r + 2) * dim].copy_from_slice(&hn[r * dim..(r + 1) * dim]);
        turns(cfg, [r as i32 + 1; 3], &mut cs[r * cfg.rope..(r + 1) * cfg.rope]);
    }
    let mut y = mm(&m.eh, &x, n, pool);
    let at = Rows { n, pos0: 0, cs: &cs };
    visit(&m.layer, layers.len(), cfg, &mut y, &at, &mut Bank::default(), None, &mut vec![None; n], &mut Keys::default(), &mut Vec::new(), pool);
    let y = norm_rows(&y, &m.norm, cfg.eps);
    Some(mm(&g.lm_head, &y, n, pool))
}

/// The positions one conversation may take on the card: `CMF_GLM_CTX`, else `CMF_MAX_SEQ`, 32768 by default.
pub fn context() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        ["CMF_GLM_CTX", "CMF_MAX_SEQ"].iter().find_map(|k| std::env::var(k).ok()?.trim().parse::<usize>().ok()).map_or(32_768, |n| n.clamp(256, 1 << 20))
    })
}

/// Parts of short prompts the card has read between two layers of a longer one since the start.
pub fn read_aside() -> u64 {
    crate::glm_loop_talks::ASIDE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Why the card has not run something.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum No {
    /// It does not take this model at all: the host runs it.
    Card,
    /// The conversation has lost its caches: its text has to be read again.
    Seat,
    /// The call failed.
    Failed,
    /// Nobody waits for the answer any more.
    Left,
    /// Not now: a long prompt has the card, or nobody gives up a seat for this one. It does not leave `glm_loop_talks`.
    Busy,
}

/// Run `ids` at `start` on the card, the logits of the last `want` rows. The card keeps the caches of some conversations: when
/// others have taken this one's place, its tokens are read again first. [`No::Card`] alone leaves them to the host: after a
/// failure that would read the conversation again for hours.
#[allow(clippy::too_many_arguments)]
fn card_run(g: &Globals, layers: &[Layer], cfg: &Cfg, st: &mut State, ids: &[u32], start: usize, want: usize, logits: &mut Vec<f32>, pics: Option<&Media>) -> Result<(), No> {
    if start == 0 && st.on_host {
        st.host_clear();
    }
    if crate::gpu::cuda_poisoned().is_some() {
        st.failed = true;
        return Err(No::Failed);
    }
    if st.on_host || st.tokens.len() < start || !crate::gpu::enabled() {
        return Err(No::Card);
    }
    let id = st.sequence_id;
    st.tokens.truncate(start);
    if st.mark > start {
        st.mark = 0;
    }
    let (mut again, mut lost) = (true, 0);
    loop {
        let mut ran = Ok(());
        if start > 0 && !crate::gpu::glm_loop_holds(id) {
            tracing::debug!("{ARCH_NAME}: the card has lost this conversation, its {start} tokens are read again");
            ran = crate::gpu::glm_loop_forward(g, layers, cfg, id, &st.tokens, 0, 0, logits, pics);
        }
        match ran.and_then(|()| crate::gpu::glm_loop_forward(g, layers, cfg, id, ids, start, want, logits, pics)) {
            Ok(()) => {
                st.tokens.extend_from_slice(ids);
                st.pos = start + ids.len();
                if ids.len() > 1 && want == 1 {
                    st.mark = st.pos;
                }
                return Ok(());
            }
            // another one has taken its place since
            Err(No::Seat) if lost < 8 => lost += 1,
            Err(No::Failed) if again && crate::gpu::cuda_poisoned().is_none() => again = false,
            Err(e) => {
                st.failed = matches!(e, No::Seat | No::Failed);
                return Err(e);
            }
        }
    }
}

/// How much of `ids` has been read already: the common beginning, at most all but the last token, with this conversation,
/// or with one that is parked and then takes its place.
pub fn cached_prefix(st: &mut State, ids: &[u32]) -> usize {
    if st.recurrent {
        return recurrent_prefix(st, ids);
    }
    let ids = &ids[..ids.len().saturating_sub(1)];
    let own = st.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count();
    let Some((seq, tokens)) = crate::glm_loop_talks::unpark(ids, own) else { return own };
    st.clear();
    (st.sequence_id, st.tokens) = (seq, tokens);
    st.pos = st.tokens.len();
    st.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count()
}

/// [`cached_prefix`] with delta layers: their state stands behind the last token, and the card keeps it as it was behind the
/// last prompt.
fn recurrent_prefix(st: &mut State, ids: &[u32]) -> usize {
    use crate::nemochonk::{MARKS, reach};
    if st.on_host || !crate::gpu::enabled() {
        return 0;
    }
    let mut own = if crate::gpu::glm_loop_holds(st.sequence_id) { reach(&st.tokens, st.mark, ids) } else { 0 };
    let mut marks = MARKS.lock().unwrap();
    if let Some((seq, tokens, n)) = crate::glm_loop_talks::unpark_by(own, |seq, t| reach(t, marks.get(&seq).copied().unwrap_or(0), ids)) {
        // the one that was here waits in its place
        if st.tokens.len() >= 64 && crate::gpu::glm_loop_holds(st.sequence_id) {
            marks.insert(st.sequence_id, st.mark);
            crate::glm_loop_talks::park(st.sequence_id, std::mem::take(&mut st.tokens));
        } else {
            crate::glm_loop_talks::over(st.sequence_id);
        }
        st.mark = marks.remove(&seq).unwrap_or(0);
        (st.sequence_id, st.tokens, own) = (seq, tokens, n);
    }
    marks.retain(|&s, _| crate::glm_loop_talks::holds(s));
    drop(marks);
    if own > 0 {
        st.tokens.truncate(own);
        st.pos = own;
    }
    own
}

/// Fill the host's caches up to `start`: they are empty when the card has run this conversation so far.
fn host_catch_up(g: &Globals, layers: &[Layer], cfg: &Cfg, st: &mut State, start: usize, pool: Option<&Pool>, pics: Option<&Media>) {
    if start == 0 {
        st.host_clear();
        return;
    }
    if (st.on_host && (st.pos == start || st.pos > start && !st.recurrent)) || st.tokens.len() < start {
        return;
    }
    tracing::warn!("{ARCH_NAME}: the card stops at position {start}; the processor reads the conversation again and goes on");
    let past = st.tokens[..start].to_vec();
    st.host_clear();
    host_prompt(g, layers, cfg, st, &past, 0, pool, pics);
}

/// The host reads a prompt in blocks, so that a long one does not hold all its rows at once.
#[allow(clippy::too_many_arguments)]
fn host_prompt(g: &Globals, layers: &[Layer], cfg: &Cfg, st: &mut State, ids: &[u32], start: usize, pool: Option<&Pool>, pics: Option<&Media>) -> Vec<f32> {
    let mut last = Vec::new();
    let mut at = start;
    for part in ids.chunks(256) {
        let h = host_rows(g, layers, cfg, st, part, at, pool, pics);
        last = h[h.len() - cfg.dim..].to_vec();
        at += part.len();
    }
    last
}

#[allow(clippy::too_many_arguments)]
pub fn forward_token(g: &Globals, layers: &[Layer], cfg: &Cfg, st: &mut State, token: u32, pos: usize, pool: Option<&Pool>, logits: &mut Vec<f32>, want: bool, pics: Option<&Media>) {
    match card_run(g, layers, cfg, st, &[token], pos, usize::from(want), logits, pics) {
        Ok(()) => return,
        Err(No::Card) => {}
        Err(_) => {
            // whoever looks at them sees that they are none
            logits.clear();
            logits.resize(if want { g.lm_head.rows() } else { 0 }, f32::NAN);
            return;
        }
    }
    host_catch_up(g, layers, cfg, st, pos, pool, pics);
    let h = host_rows(g, layers, cfg, st, &[token], pos, pool, pics);
    if want {
        head(g, cfg, &h, pool, logits);
    }
}

/// Read `ids` at `start`; the logits after the last one. Returns how many were taken: none when the card has failed
/// (`State::failed`).
#[allow(clippy::too_many_arguments)]
pub fn forward_prompt(g: &Globals, layers: &[Layer], cfg: &Cfg, st: &mut State, ids: &[u32], start: usize, pool: Option<&Pool>, logits: &mut Vec<f32>, pics: Option<&Media>) -> usize {
    if ids.len() < 2 {
        return 0;
    }
    match card_run(g, layers, cfg, st, ids, start, 1, logits, pics) {
        Ok(()) => return ids.len(),
        Err(No::Card) => {}
        Err(_) => return 0,
    }
    host_catch_up(g, layers, cfg, st, start, pool, pics);
    let h = host_prompt(g, layers, cfg, st, ids, start, pool, pics);
    head(g, cfg, &h, pool, logits);
    ids.len()
}

/// What a check of drafts costs here, from the rounds so far.
static DRAFT_COST: std::sync::Mutex<RowPrice> = std::sync::Mutex::new(RowPrice::NEW);

/// What a round takes where the host computes a part of the experts: nearly as much for every further row as for the first one.
/// The times fall while the experts of a talk find their places, so a row's price comes from neighbouring rounds alone.
#[derive(Clone, Copy)]
struct RowPrice {
    /// The first row, in ms, and the round before: its rows, its time.
    one: f32,
    last: (f32, f32),
    /// Over pairs of neighbours, each counting for 5 % less with every later one: the rows between them squared, and times the ms.
    apart: f32,
    apart_ms: f32,
    /// Tokens, all the time, drafts made and theirs, alike.
    tokens: f32,
    ms: f32,
    drafts: f32,
    draft_ms: f32,
}

impl RowPrice {
    /// Before there were any: a further row as a part of the first one, and how many pairs that is worth.
    const FIRST: (f32, f32) = (0.65, 4.0);
    const NEW: Self = Self { one: 0.0, last: (0.0, 0.0), apart: 0.0, apart_ms: 0.0, tokens: 0.0, ms: 0.0, drafts: 0.0, draft_ms: 0.0 };

    /// A further row, in ms.
    fn row(&self) -> f32 {
        let (part, pairs) = Self::FIRST;
        ((self.apart_ms + pairs * part * self.one) / (self.apart + pairs)).clamp(0.1 * self.one, self.one)
    }

    fn add(&mut self, rows: usize, ms: f32, drafts: usize, draft_ms: f32, tokens: usize) {
        let n = rows as f32;
        for v in [&mut self.apart, &mut self.apart_ms, &mut self.tokens, &mut self.ms, &mut self.drafts, &mut self.draft_ms] {
            *v *= 0.95;
        }
        if self.one == 0.0 {
            self.one = ms / (1.0 + Self::FIRST.0 * (n - 1.0));
        } else {
            let by = n - self.last.0;
            if by != 0.0 {
                // one that waited for the disk says nothing of a row
                let row = ((ms - self.last.1) / by).clamp(0.0, 1.5 * self.one);
                self.apart += by * by;
                self.apart_ms += by * by * row;
            }
            let one = (ms - self.row() * (n - 1.0)).clamp(0.3 * self.one, 3.0 * self.one);
            self.one += 0.2 * (one - self.one);
        }
        self.last = (n, ms);
        self.tokens += tokens as f32;
        self.ms += ms + draft_ms;
        self.drafts += drafts as f32;
        self.draft_ms += draft_ms;
    }

    /// A further row, and a draft, in tokens that the same time gives without them.
    fn shares(&self) -> (f32, f32) {
        if self.one == 0.0 {
            return (Self::FIRST.0, 0.02);
        }
        // never slower than without any drafts
        let speed = (self.tokens / self.ms).max(1.0 / self.one);
        ((self.row() * speed).min(0.95), (self.draft_ms / self.drafts.max(1.0) * speed).min(0.3))
    }

    /// The share of a row in a round that has one for each of `others` conversations too.
    fn beside(&self, others: usize) -> f32 {
        let k = others as f32;
        if self.one == 0.0 {
            return (0.15 + 0.15 * k).min(0.75);
        }
        let (row, speed) = (self.row(), (self.tokens / self.ms).max(1.0 / self.one));
        // so many tokens in the time of a round alone, and one more for each of the others
        (row * (speed * self.one + k) / (self.one + k * row)).clamp(0.03, 0.95)
    }

    /// How many drafts with these chances to stand are worth their rows: none, too.
    fn worth(chances: &[f32], row: f32) -> usize {
        let (mut sum, mut best) = (0.0f32, (0.0f32, 0usize));
        for (i, p) in chances.iter().enumerate() {
            sum += p - row;
            if sum > best.0 {
                best = (sum, i + 1);
            }
        }
        best.1
    }
}

/// The token at `next_pos` (the last of `all_ids`) with a few drafts behind it, checked in one pass on the card: drafts of
/// the text's own repeats, else of the file's draft layer, as many as its chances are worth here. None: no drafts, an
/// ordinary step. `CMF_GLM_SPEC=0`: never; `CMF_GLM_DRAFTS`: always so many.
#[allow(clippy::too_many_arguments)]
pub fn spec_round(
    g: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    st: &mut State,
    next_pos: usize,
    all_ids: &[u32],
    budget: usize,
    pics: Option<&Media>,
    is_stop: &dyn Fn(u32) -> bool,
    pick: Option<crate::nemochonk::SpecPick<'_>>,
) -> Option<crate::nemochonk::SpecRound> {
    use crate::nemochonk::nc_lookup_continuation;
    static FIXED: OnceLock<Option<usize>> = OnceLock::new();
    const MOST: usize = crate::gpu::GLM_LOOP_STEP - 1;
    // a delta layer's state cannot go back behind a draft that did not hold
    if st.recurrent || budget == 0 || next_pos == 0 || all_ids.len() != next_pos + 1 || st.on_host || !crate::gpu::glm_loop_holds(st.sequence_id) {
        return None;
    }
    let fixed = *FIXED.get_or_init(|| std::env::var("CMF_GLM_DRAFTS").ok()?.trim().parse().ok().map(|k: usize| k.clamp(1, MOST)));
    let (token, start) = (all_ids[next_pos], std::time::Instant::now());
    // the rows of a pass are shared by those who are being answered
    let others = crate::glm_loop_talks::STEPS.talking(st.sequence_id) - 1;
    let budget = budget.min((MOST + 1) / (others + 1) - 1);
    if budget == 0 {
        return None;
    }
    let by_layer = g.mtp.is_some();
    let mut drafts = Vec::new();
    // what followed the last tokens where the text had them before
    let before = if by_layer { nc_lookup_continuation(all_ids, 3, MOST.min(budget)) } else { Vec::new() };
    if by_layer {
        // alone only while the answer copies a stretch: else the layer knows more
        if st.spec.wide {
            drafts.clone_from(&before);
        }
    } else if st.spec.rest == 0 {
        drafts = nc_lookup_continuation(all_ids, 2, if st.spec.wide { MOST } else { 3 }.min(budget));
    }
    let (looked_up, mut made, mut same, mut sure) = (!drafts.is_empty(), 0, 0, 0.0);
    if !looked_up {
        st.spec.rest = st.spec.rest.saturating_sub(1);
        let cost = *DRAFT_COST.lock().unwrap();
        let (mut row, draft) = cost.shares();
        if others > 0 {
            row = cost.beside(others);
        }
        let mut chance = 1.0f32;
        let mut told: Vec<f32> = Vec::new();
        let text = fixed.is_none();
        let got = crate::gpu::glm_loop_draft(g, layers, cfg, st.sequence_id, token, next_pos, fixed.unwrap_or(5).min(budget), pics, |d| {
            let (at, mut p) = (d.len() - 1, d[d.len() - 1].1);
            if text && same == at && before.get(at) == Some(&d[at].0) {
                // the text and the layer say the same: half the doubt
                same += 1;
                p = 1.0 - (1.0 - p) * 0.5;
            }
            chance *= p;
            told.push(chance);
            // a further draft holds in about three cases of four when those before it did
            fixed.is_some() || chance >= (row + draft) / 0.75
        });
        made = got.len();
        sure = told.first().copied().unwrap_or(0.0);
        let n = if got.is_empty() || fixed.is_some() {
            made
        } else {
            RowPrice::worth(&told, row)
        };
        drafts.extend(got[..n].iter().map(|d| d.0));
        // the layer followed the text all the way: the text goes on alone
        if n >= 3 && same >= n && n == made && told[n - 1] >= 0.6 {
            drafts.extend_from_slice(&before[n..]);
        }
    }
    // alone, a step without drafts is a round too: its time says what the first row takes
    if drafts.is_empty() && (made == 0 || others > 0) {
        return None;
    }
    let draft_ms = start.elapsed().as_secs_f32() * 1e3;
    let k = drafts.len();
    let ids: Vec<u32> = std::iter::once(token).chain(drafts.iter().copied()).collect();
    let (check, mut rows) = (std::time::Instant::now(), Vec::new());
    if card_run(g, layers, cfg, st, &ids, next_pos, k + 1, &mut rows, pics).is_err() {
        return None;
    }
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
    // what did not hold is written over by the next pass
    st.tokens.truncate(next_pos + a + 1);
    st.pos = st.tokens.len();
    st.spec.wide = a == k && if by_layer { k >= 5 && (looked_up || same >= 3) } else { looked_up && k >= 3 };
    if looked_up {
        st.spec.gain = 0.8 * st.spec.gain + 0.2 * a as f32;
        st.spec.rest = if a == 0 && st.spec.gain < 0.35 { 8 } else { 0 };
    } else if others == 0 {
        let mut cost = DRAFT_COST.lock().unwrap();
        cost.add(k + 1, check.elapsed().as_secs_f32() * 1e3, made, draft_ms, a + 1);
        tracing::debug!("{ARCH_NAME}: a row for {:.0} ms, {:.0} each further one, a share of {:.2}", cost.one, cost.row(), cost.shares().0);
    }
    tracing::debug!("{ARCH_NAME}: {k} drafts of {made} ({}, the first {sure:.2}) in {draft_ms:.1} ms, {a} held, check {:.1} ms", if looked_up { "text" } else if same > 0 { "layer and text" } else { "layer" }, check.elapsed().as_secs_f32() * 1e3);
    Some(crate::nemochonk::SpecRound { drafted: k, accepted, logits: Vec::new(), bonus: Some(bonus) })
}

#[cfg(test)]
mod price_tests {
    use super::RowPrice;

    /// Rounds that become three times faster while they go on, as with a new talk: the price of a row stays what it is.
    #[test]
    fn a_rows_price_survives_the_warming_up() {
        let mut c = RowPrice::NEW;
        for i in 0..60 {
            let (rows, slow) = ([2, 5, 4, 6, 3, 1][i % 6], 1.0 + 2.0 * (-(i as f32) / 8.0).exp());
            c.add(rows, slow * (40.0 + 95.0 * rows as f32), rows - 1, 2.5 * (rows - 1) as f32, 1 + rows / 2);
        }
        assert!((c.row() - 95.0).abs() < 12.0, "a row for {}", c.row());
        assert!((c.one - 135.0).abs() < 20.0, "the first for {}", c.one);
        // a draft that stands every other time is not worth its row, one that nearly always does is
        let (row, _) = c.shares();
        assert_eq!(RowPrice::worth(&[0.5, 0.3], row), 0);
        assert_eq!(RowPrice::worth(&[0.95, 0.4], row), 1);
    }

    /// Where a further row costs little, all the likely drafts go.
    #[test]
    fn cheap_rows_take_more_drafts() {
        let mut c = RowPrice::NEW;
        for i in 0..40 {
            let rows = [4, 3, 5, 2][i % 4];
            c.add(rows, 30.0 + 3.0 * rows as f32, rows - 1, 0.5 * (rows - 1) as f32, rows);
        }
        assert!(c.row() < 5.0, "a row for {}", c.row());
        assert_eq!(RowPrice::worth(&[0.9, 0.7, 0.5, 0.35], c.shares().0), 4);
    }
}
