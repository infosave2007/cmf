//! `cortiq skill bake` for the Qwen4 MoE family: one gain σ(m) per expert neuron (every routed expert and the
//! shared one, a column of its `down_proj`), trained on the frozen model by the answer-span loss with the
//! gradient through the whole stack — the recipe of the dense families' Phase A (`skillbake`), for a model
//! whose FFN is a routed set of experts. The step runs on a CUDA card (`gpu_cuda::bake_q4_step`): the
//! experts' matrices are loaded there once, the rest of the weights are kept as f32 masters on the host.
//!
//! A record is scored whole, teacher-forced, never truncated: past the full attention's index budget (2048
//! tokens for Qwen4-35B-A3B) a query sees the key blocks the runtime's index keeps, as it does in generation
//! (`gpu_cuda::bake_q4`: tiled attention, experts in bands of tokens, layer inputs on the host for a record
//! whose saves do not fit the card). `CMF_BAKE_Q4_MAX_TOKENS` (65536) bounds a record.

// the step lives on the card: a build without CUDA keeps the types and the host reference only
#![cfg_attr(not(feature = "cuda"), allow(dead_code, unused_imports))]

use super::*;
use crate::skillbake::{BakeHyper, answer_targets, answer_values};

/// The held-out score of one mask.
#[derive(Clone, Debug, Default)]
pub struct Q4Held {
    pub ppl: f64,
    pub token_accuracy: f64,
    /// Whole verdicts, as the dense bake grades them: an answer value (a top-level value of the answer's JSON
    /// object; without a value map the whole scored span) is right when every token of it is the argmax.
    pub whole_micro: f64,
    /// The mean over the tags of each tag's whole-verdict accuracy (without tags: the micro value).
    pub whole_macro: f64,
    /// Per tag: its accuracy and its number of values.
    pub per_tag: Vec<(String, f64, usize)>,
    pub records: usize,
    pub tokens: usize,
}

pub struct Q4Checkpoint {
    pub step: usize,
    pub held: Q4Held,
}

pub struct Q4BakeReport {
    pub base: Q4Held,
    pub best: Q4Held,
    pub best_step: usize,
    pub checkpoints: Vec<Q4Checkpoint>,
    /// The selected mask logits per layer `[(experts + 1) × inter]`, the shared expert last.
    pub logits: Vec<Vec<f32>>,
    /// With `CMF_BAKE_Q4_PLE_GAINS=1`: the layer of the n-gram table and the logits of its channel gains
    /// `[pdim]` (a gain scales one channel of the table's embedding, so one column of `key_proj` and `value_proj`).
    pub ple: Option<(usize, Vec<f32>)>,
    pub experts: usize,
    pub inter: usize,
    /// The gains' ceiling of the run (`CMF_BAKE_Q4_GAIN_MAX`): a gain is `gain_max·σ(logit)`.
    pub gain_max: f32,
    pub sec: f64,
}

#[cfg(not(feature = "cuda"))]
pub fn skill_bake_q4(_model: &Arc<CmfModel>, _chunks: &[Vec<u32>], _held_n: usize, _hy: &BakeHyper, _log: impl FnMut(&str)) -> Result<Q4BakeReport, String> {
    Err("skill bake: the Qwen4 MoE family is baked on a CUDA card (build with --features cuda, run with CMF_GPU=cuda)".into())
}

fn sigmoid_f(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A matrix of the file as row-major f32.
fn dense(t: &QTensor) -> Vec<f32> {
    let (r, c) = (t.rows(), t.cols());
    let mut v = vec![0f32; r * c];
    for (i, row) in v.chunks_exact_mut(c).enumerate() {
        t.row_f32(i, row);
    }
    v
}

struct HcM {
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Option<Vec<f32>>,
}

impl HcM {
    fn of(g: &GatedResidual) -> Self {
        Self { norm: g.norm.clone(), down: dense(&g.down), up: dense(&g.up), inject: g.inject.as_ref().map(dense) }
    }
}

enum AttnM {
    Gdn { wqkv: Vec<f32>, wz: Vec<f32>, wa: Vec<f32>, wb: Vec<f32>, wout: Vec<f32> },
    Full { wqkv: Vec<f32>, wo: Vec<f32>, wix: Vec<f32> },
}

struct LayerM {
    attn_hc: HcM,
    mlp_hc: HcM,
    attn: AttnM,
    /// The router's rows, then the shared expert's gate row.
    router: Vec<f32>,
}

struct PleM {
    key: Vec<f32>,
    value: Vec<f32>,
}

/// Adam over the mask logits (β 0.9 / 0.999), the gradient clipped to a global norm of 1 first: the dense
/// bake's Phase-A optimizer.
struct Adam {
    m: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    t: i32,
    lr: f64,
}

impl Adam {
    fn new(sizes: &[usize], lr: f64) -> Self {
        Self { m: sizes.iter().map(|&n| vec![0.0; n]).collect(), v: sizes.iter().map(|&n| vec![0.0; n]).collect(), t: 0, lr }
    }

    fn step(&mut self, params: &mut [Vec<f32>], grads: &[Vec<f64>]) {
        const B1: f64 = 0.9;
        const B2: f64 = 0.999;
        const EPS: f64 = 1e-8;
        const CLIP: f64 = 1.0;
        let gn = grads.iter().flat_map(|g| g.iter().map(|x| x * x)).sum::<f64>().sqrt();
        let clip = if gn > CLIP { CLIP / gn } else { 1.0 };
        self.t += 1;
        let (bc1, bc2) = (1.0 - B1.powi(self.t), 1.0 - B2.powi(self.t));
        for (pi, p) in params.iter_mut().enumerate() {
            for (j, x) in p.iter_mut().enumerate() {
                let g = grads[pi][j] * clip;
                let m = &mut self.m[pi][j];
                let v = &mut self.v[pi][j];
                *m = B1 * *m + (1.0 - B1) * g;
                *v = B2 * *v + (1.0 - B2) * g * g;
                *x -= (self.lr * (*m / bc1) / ((*v / bc2).sqrt() + EPS)) as f32;
            }
        }
    }
}

/// The scored rows of a record: its answer span, or every row without one.
fn targets_of(ids: &[u32], hy: &BakeHyper) -> Vec<usize> {
    match &hy.answer_span {
        Some(sp) => match answer_targets(ids, sp) {
            Some((first, last)) => (first.max(1)..=last).collect(),
            None => Vec::new(),
        },
        None => (1..ids.len()).collect(),
    }
}

/// Threads that gather a record's embedding and n-gram rows: `CMF_BAKE_Q4_GATHER_THREADS` (32; they wait on the
/// disk more than they compute).
#[cfg(feature = "cuda")]
fn gather_threads() -> usize {
    std::env::var("CMF_BAKE_Q4_GATHER_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32).max(1)
}

/// The longest record the bake takes: `CMF_BAKE_Q4_MAX_TOKENS` (65536).
fn max_tokens() -> usize {
    std::env::var("CMF_BAKE_Q4_MAX_TOKENS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(65536)
}

/// The rotary table of `positions` positions, `[position][pair] → (cos, sin)`: the runtime's angles.
fn rope_table(inv_freq: &[f32], half_rot: usize, positions: usize) -> Vec<f32> {
    let mut rope = Vec::with_capacity(positions * half_rot * 2);
    for pos in 0..positions {
        for &fr in inv_freq.iter().take(half_rot) {
            let a = pos as f32 * fr;
            rope.push(a.cos());
            rope.push(a.sin());
        }
    }
    rope
}

/// An expert matrix for the card: its codes when the card decodes them (`QTensor::dev_form`), else its values.
#[cfg(feature = "cuda")]
fn expert_mat(t: &QTensor, rows: usize, cols: usize, li: usize) -> Result<crate::gpu_cuda::Q4Mat<'_>, String> {
    use crate::gpu_cuda::Q4Mat;
    if t.rows() != rows || t.cols() != cols {
        return Err(format!("skill bake (qwen4): layer {li} has an expert of another shape"));
    }
    Ok(match t.dev_form() {
        Some(f) => Q4Mat::Form(f),
        None => Q4Mat::Values(dense(t)),
    })
}

/// The stack ready for the card's step: the experts' planes loaded, the other weights as f32 masters.
#[cfg(feature = "cuda")]
struct Prepared {
    globals: Globals,
    layers: Vec<Layer>,
    cfg: Cfg,
    lm: Vec<LayerM>,
    ple: Option<(usize, PleM)>,
    head_hc: HcM,
    lm_head: Vec<f32>,
    /// `[position][rotary pair] → (cos, sin)`, the runtime's table, for the index budget's positions (a longer
    /// record builds its own).
    rope: Vec<f32>,
    inv_freq: Vec<f32>,
    experts: usize,
    inter: usize,
    top_k: usize,
    norm_topk: bool,
}

#[cfg(feature = "cuda")]
fn hc_of(m: &HcM) -> crate::gpu_cuda::Q4Hc<'_> {
    crate::gpu_cuda::Q4Hc { norm: &m.norm, down: &m.down, up: &m.up, inject: m.inject.as_deref() }
}

#[cfg(feature = "cuda")]
impl Prepared {
    fn new(model: &Arc<CmfModel>, log: &mut impl FnMut(&str)) -> Result<Self, String> {
        use crate::gpu_cuda::{Q4Mat, q4_plane_layer, q4_planes_begin, q4_planes_bytes};
        let t0 = std::time::Instant::now();
        let arch = model.arch().clone();
        if arch.yarn.is_some() {
            return Err("skill bake (qwen4): a YaRN position table is not supported".into());
        }
        let (globals, layers, cfg, _state) = load(model, &arch).map_err(|e| e.to_string())?;
        if globals.looped.is_some() {
            return Err("skill bake (qwen4): the model carries a loop adapter; bake the stock stack".into());
        }
        let (nl, hsz, hc) = (layers.len(), cfg.hidden, cfg.hc);
        let first = layers.first().ok_or("skill bake (qwen4): no layers")?;
        let (experts, inter) = first.expert_geometry();
        let (top_k, norm_topk) = (first.moe.top_k, first.moe.norm_topk_prob);
        for (li, l) in layers.iter().enumerate() {
            let m = &l.moe;
            if l.expert_geometry() != (experts, inter)
                || m.top_k != top_k
                || m.norm_topk_prob != norm_topk
                || m.router_sigmoid
                || m.expert_bias.is_some()
                || (m.routed_scaling - 1.0).abs() > 1e-9
                || m.per_expert_scale.is_some()
                || m.mask.is_some()
                || m.resonance.is_some()
                || !m.grown.is_empty()
                || m.route_tau.is_some()
                || l.latent.is_some()
                || !matches!(&m.shared, Some((_, Some(_))))
                || m.experts.iter().any(|e| e.segs.len() > 1)
            {
                return Err(format!("skill bake (qwen4): layer {li} has a router or expert layout this bake does not train"));
            }
        }
        if experts == 0 || top_k == 0 || top_k > experts {
            return Err("skill bake (qwen4): no routed experts".into());
        }
        let e1 = experts + 1;
        log(&format!("qwen4 bake: {nl} layers, {experts} experts x {inter} neurons + shared, top-{top_k}, hidden {hsz} x {hc} streams"));

        // ── the experts on the card, in their codes ──
        let half = q4_planes_begin(nl, e1, inter, hsz)?;
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(32);
        let (mut coded, mut values) = (0usize, 0usize);
        for (li, l) in layers.iter().enumerate() {
            let shared = &l.moe.shared.as_ref().expect("checked above").0;
            let routed: &[crate::pipeline::DenseFfn] = &l.moe.experts;
            let of = |e: usize| if e < experts { &routed[e] } else { shared };
            let mat = |t, rows, cols| expert_mat(t, rows, cols, li);
            // (gate, up, down) of every expert, the shared one last; the matrices the card cannot decode as values
            let mut done: Vec<Option<Result<[Q4Mat<'_>; 3], String>>> = (0..e1).map(|_| None).collect();
            std::thread::scope(|sc| {
                let per = e1.div_ceil(threads);
                for (ci, out) in done.chunks_mut(per).enumerate() {
                    let (of, mat) = (&of, &mat);
                    sc.spawn(move || {
                        for (k, slot) in out.iter_mut().enumerate() {
                            let d = of(ci * per + k);
                            *slot = Some((|| Ok([mat(&d.gate_proj, inter, hsz)?, mat(&d.up_proj, inter, hsz)?, mat(&d.down_proj, hsz, inter)?]))());
                        }
                    });
                }
            });
            let mut gu: Vec<Q4Mat<'_>> = Vec::with_capacity(2 * e1);
            let mut down: Vec<Q4Mat<'_>> = Vec::with_capacity(e1);
            for x in done {
                let [g, u, dn] = x.expect("filled above")?;
                for m in [&g, &u, &dn] {
                    match m {
                        Q4Mat::Form(_) => coded += 1,
                        Q4Mat::Values(_) => values += 1,
                    }
                }
                gu.push(g);
                gu.push(u);
                down.push(dn);
            }
            q4_plane_layer(li, &gu, &down)?;
            if li == 0 || (li + 1) % 8 == 0 || li + 1 == nl {
                log(&format!(
                    "  experts on the card: layer {}/{nl}, {:.1} GB ({coded} matrices in their codes, {values} as {} values; {:.0}s)",
                    li + 1,
                    q4_planes_bytes() as f64 / 1e9,
                    if half { "bf16" } else { "f32" },
                    t0.elapsed().as_secs_f64()
                ));
            }
        }

        // ── the rest of the stack as f32 masters ──
        let mut lm: Vec<LayerM> = Vec::with_capacity(nl);
        let mut ple: Option<(usize, PleM)> = None;
        for (li, l) in layers.iter().enumerate() {
            let attn = match &l.mixer {
                Mixer::Gdn(g) => AttnM::Gdn { wqkv: dense(&g.in_proj_qkv), wz: dense(&g.in_proj_z), wa: dense(&g.in_proj_a), wb: dense(&g.in_proj_b), wout: dense(&g.out_proj) },
                Mixer::Qsa(a) => {
                    let mut wqkv = dense(&a.q_proj);
                    wqkv.extend_from_slice(&dense(&a.k_proj));
                    wqkv.extend_from_slice(&dense(&a.v_proj));
                    AttnM::Full { wqkv, wo: dense(&a.o_proj), wix: dense(&a.index_qk) }
                }
            };
            let mut router = dense(&l.moe.router);
            let gate = l.moe.shared.as_ref().and_then(|s| s.1.as_ref()).expect("checked above");
            router.extend_from_slice(&dense(gate));
            if router.len() != e1 * hsz {
                return Err(format!("skill bake (qwen4): layer {li} router shape"));
            }
            if let Some(p) = &l.ple {
                if ple.is_some() {
                    return Err("skill bake (qwen4): more than one layer with n-gram features".into());
                }
                ple = Some((li, PleM { key: dense(&p.key_proj), value: dense(&p.value_proj) }));
            }
            lm.push(LayerM { attn_hc: HcM::of(&l.attn_hc), mlp_hc: HcM::of(&l.mlp_hc), attn, router });
        }
        let head_hc = HcM::of(&globals.head_hc);
        let lm_head = dense(&globals.lm_head);
        let half_rot = cfg.rotary_dim / 2;
        let inv_freq = crate::attention::rope_inv_freq(cfg.rotary_dim, arch.rope_theta as f32);
        let rope = rope_table(&inv_freq, half_rot, cfg.index_budget);
        log(&format!("  masters ready ({:.0}s)", t0.elapsed().as_secs_f64()));
        Ok(Self { globals, layers, cfg, lm, ple, head_hc, lm_head, rope, inv_freq, experts, inter, top_k, norm_topk })
    }

    /// The n-gram table's channels (the gains `run` takes past the layers' own), 0 without a table.
    fn ple_dim(&self) -> usize {
        self.ple.as_ref().map_or(0, |(_, p)| p.value.len() / self.cfg.hidden)
    }

    /// A record's token embeddings (`[token][hidden]`) and, with a table, its n-gram rows (`[token][ple_dim]`),
    /// read by `gather_threads()` threads at once, each on its own run of tokens. The table's rows are scattered
    /// over a ~25 GB mapping (three pages a row), so on a host whose page cache does not hold it every row is a
    /// disk read: one after another they cost ~4 ms a token (70 of an 87 s step at 18K tokens on a G4); side by
    /// side they arrive at the disk's queue depth.
    fn gather(&self, ids: &[u32]) -> (Vec<f32>, Option<Vec<f32>>) {
        let (cfg, hsz, n) = (&self.cfg, self.cfg.hidden, ids.len());
        let threads = gather_threads().clamp(1, n.max(1));
        let per = n.div_ceil(threads);
        let embed_t = &self.globals.embed;
        let mut embed = vec![0f32; n * hsz];
        let table = self.ple.as_ref().map(|(li, _)| self.layers[*li].ple.as_ref().expect("the layer with the features"));
        let pdim = self.ple_dim();
        let mut ple = table.map(|_| vec![0f32; n * pdim]);
        std::thread::scope(|sc| {
            let mut ple_parts: Vec<Option<&mut [f32]>> = match ple.as_mut() {
                Some(v) => v.chunks_mut(per * pdim).map(Some).collect(),
                None => Vec::new(),
            };
            ple_parts.resize_with(n.div_ceil(per), || None);
            for ((c, e), p) in embed.chunks_mut(per * hsz).enumerate().zip(ple_parts) {
                sc.spawn(move || {
                    let t0 = c * per;
                    for (j, row) in e.chunks_exact_mut(hsz).enumerate() {
                        embed_t.row_f32(ids[t0 + j] as usize, row);
                    }
                    if let (Some(w), Some(p)) = (table, p) {
                        for (j, row) in p.chunks_exact_mut(pdim).enumerate() {
                            let t = t0 + j;
                            row.copy_from_slice(&ple_embedding(w, cfg, &ids[..t], ids[t]));
                        }
                    }
                });
            }
        });
        (embed, ple)
    }

    /// Read-ahead of a record's n-gram rows (the next one's, while the card runs this one): advice from detached
    /// threads, so its rows are in the page cache when `gather` reads them.
    fn prefetch(&self, ids: &[u32]) {
        if self.ple.is_some() {
            ple_prefetch_min(&self.layers, &self.cfg, &[], ids, 1);
        }
    }

    /// One record through the card with `gains` (`[layer][(experts + 1) × inter]`, then optionally the n-gram
    /// table's channel gains `[ple_dim]`): the NLL and the argmax of each scored row (`targets`: the rows whose
    /// token is predicted), and with `grad` the gradient of the mean NLL by the gains, laid out as they are.
    fn run(&self, ids: &[u32], targets: &[usize], gains: &[Vec<f32>], grad: bool) -> Result<(Vec<f32>, Vec<u32>, Vec<Vec<f32>>), String> {
        use crate::gpu_cuda::{BakeGdn, BakeGdnW, BkAttn, BkFull, Q4Ix, Q4Layer, Q4Ple, Q4Step, bake_q4_step};
        let (cfg, hsz, n) = (&self.cfg, self.cfg.hidden, ids.len());
        let nl = self.layers.len();
        let ple_gain: Option<&[f32]> = match gains.len() {
            x if x == nl => None,
            x if x == nl + 1 && self.ple.is_some() && gains[nl].len() == self.ple_dim() => Some(&gains[nl]),
            x => return Err(format!("skill bake (qwen4): {x} gain groups against {nl} layers{}", if self.ple.is_some() { " (and the n-gram table)" } else { "" })),
        };
        if n > max_tokens() {
            return Err(format!("skill bake (qwen4): a record of {n} tokens is over CMF_BAKE_Q4_MAX_TOKENS ({})", max_tokens()));
        }
        let target_ids: Vec<u32> = targets.iter().map(|&r| ids[r]).collect();
        let tg = std::time::Instant::now();
        let (embed, ple_emb) = self.gather(ids);
        if std::env::var("CMF_BAKE_RES_PROF").as_deref() == Ok("1") {
            eprintln!("[bake-q4-host] {n} tokens: embedding and n-gram rows gathered in {:.1} ms on {} threads", tg.elapsed().as_secs_f64() * 1e3, gather_threads());
        }
        let half_rot = cfg.rotary_dim / 2;
        let long_rope: Vec<f32>;
        let rope: &[f32] = if n * half_rot * 2 <= self.rope.len() {
            &self.rope[..n * half_rot * 2]
        } else {
            long_rope = rope_table(&self.inv_freq, half_rot, n);
            &long_rope
        };
        let ql: Vec<Q4Layer> = self
            .layers
            .iter()
            .zip(&self.lm)
            .zip(gains)
            .map(|((l, m), gain)| {
                let attn = match (&l.mixer, &m.attn) {
                    (Mixer::Gdn(g), AttnM::Gdn { wqkv, wz, wa, wb, wout }) => BkAttn::Gdn(
                        BakeGdn { nv: cfg.gdn.num_v_heads, nk: cfg.gdn.num_k_heads, dk: cfg.gdn.key_head_dim, dv: cfg.gdn.value_head_dim, kk: cfg.gdn.conv_kernel, eps: cfg.gdn.rms_eps as f32, conv: &g.conv1d, a_log: &g.a_log, dt_bias: &g.dt_bias, norm: &g.norm },
                        BakeGdnW { wqkv, wz, wa, wb, wout, hsz },
                    ),
                    (Mixer::Qsa(a), AttnM::Full { wqkv, wo, .. }) => BkAttn::Full(BkFull { wqkv, wo, q_norm: Some(&a.q_norm), k_norm: Some(&a.k_norm), gated: true, nh: cfg.n_heads, nkv: cfg.n_kv_heads, hd: cfg.head_dim, rope, half: half_rot, window: None }),
                    _ => unreachable!("the masters follow the layers"),
                };
                let ix = match (&l.mixer, &m.attn) {
                    (Mixer::Qsa(a), AttnM::Full { wix, .. }) => Some(Q4Ix {
                        wqk: wix,
                        q_norm: &a.index_q_norm,
                        k_norm: &a.index_k_norm,
                        heads: cfg.index_heads,
                        dim: cfg.index_dim,
                        budget: cfg.index_budget,
                        cr: cfg.compress_ratio,
                        rot: cfg.rotary_dim,
                        inv_freq: &self.inv_freq,
                        eps: cfg.eps,
                    }),
                    _ => None,
                };
                Q4Layer { ix, attn_hc: hc_of(&m.attn_hc), mlp_hc: hc_of(&m.mlp_hc), attn, router: &m.router, gain }
            })
            .collect();
        let ple = self.ple.as_ref().zip(ple_emb.as_ref()).map(|((li, pm), emb)| {
            let w = self.layers[*li].ple.as_ref().expect("the layer with the features");
            (*li, Q4Ple { emb, key: &pm.key, value: &pm.value, norm_key: &w.norm_key, norm_query: &w.norm_query, norm_conv: &w.norm_conv, conv: &w.conv, kernel: cfg.ple_kernel, dilation: cfg.ple_dilation, gain: ple_gain })
        });
        let st = Q4Step {
            layers: ql,
            head_hc: hc_of(&self.head_hc),
            embed: &embed,
            t: n,
            hsz,
            hc: cfg.hc,
            eps: cfg.eps as f32,
            experts: self.experts,
            inter: self.inter,
            top_k: self.top_k,
            norm_topk: self.norm_topk,
            gdn_sigmoid: cfg.gdn.output_gate_sigmoid,
            lm: &self.lm_head,
            targets,
            target_ids: &target_ids,
            scale: 1.0 / targets.len() as f32,
            grad,
            ple,
        };
        let o = bake_q4_step(&st)?;
        let mut dg = o.dgain;
        if grad && ple_gain.is_some() {
            // CMF_BAKE_Q4_PLE_OFF=1 takes the table out: its gains then have no gradient
            dg.push(if o.dple.is_empty() { vec![0.0; self.ple_dim()] } else { o.dple });
        }
        Ok((o.nll, o.argmax, dg))
    }
}

#[cfg(feature = "cuda")]
pub fn skill_bake_q4(model: &Arc<CmfModel>, chunks: &[Vec<u32>], held_n: usize, hy: &BakeHyper, mut log: impl FnMut(&str)) -> Result<Q4BakeReport, String> {
    let t0 = std::time::Instant::now();
    // As the dense bake's Phase A: plain f32 products unless CMF_BAKE_A_STRICT=0 lets them ride the tensor
    // cores (TF32, or bf16 operands under CMF_BAKE_RES_BF16=1).
    let strict = std::env::var("CMF_BAKE_A_STRICT").map(|v| v != "0").unwrap_or(true);
    crate::gpu::bake_precision_strict(strict);
    let r = Prepared::new(model, &mut log).and_then(|pr| bake_loop(&pr, chunks, held_n, hy, &mut log, t0));
    crate::gpu_cuda::q4_planes_free();
    crate::gpu::bake_precision_strict(false);
    r
}

#[cfg(feature = "cuda")]
fn bake_loop(pr: &Prepared, chunks: &[Vec<u32>], held_n: usize, hy: &BakeHyper, log: &mut impl FnMut(&str), t0: std::time::Instant) -> Result<Q4BakeReport, String> {
    let (nl, experts, inter) = (pr.layers.len(), pr.experts, pr.inter);
    let e1 = experts + 1;

    // ── records ──
    let held_n = held_n.min(chunks.len());
    let usable = |ids: &Vec<u32>| ids.len() >= 2 && ids.len() <= max_tokens() && !targets_of(ids, hy).is_empty();
    let held: Vec<(usize, &Vec<u32>)> = chunks[..held_n].iter().enumerate().filter(|(_, c)| usable(c)).collect();
    let train: Vec<&Vec<u32>> = chunks[held_n..].iter().filter(|c| usable(c)).collect();
    let dropped = chunks.len() - held.len() - train.len();
    if dropped > 0 {
        log(&format!("  {dropped} records left out: longer than {} tokens, or without a scored span", max_tokens()));
    }
    if train.is_empty() && hy.steps_a > 0 {
        return Err("skill bake (qwen4): no training record fits".into());
    }
    let run = |ids: &[u32], gains: &[Vec<f32>], grad: bool| pr.run(ids, &targets_of(ids, hy), gains, grad);
    // a gain is gmax·σ(logit): gmax 1 only damps a neuron, gmax 2 can also raise it (CMF_BAKE_Q4_GAIN_MAX)
    let gmax = crate::skillbake::q4_gain_max();

    // the held-out score of a mask (hard gates: a gate under tau is closed)
    let hard = |logits: &[Vec<f32>]| -> Vec<Vec<f32>> {
        logits
            .iter()
            .map(|r| {
                r.iter()
                    .map(|&x| {
                        let s = gmax * sigmoid_f(x);
                        if s > hy.tau {
                            if hy.soft_fold { s } else { 1.0 }
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect()
    };
    let tags: Option<&crate::skillbake::HeldTags> = hy.held_tags.as_ref();
    let score = |gains: &[Vec<f32>]| -> Result<Q4Held, String> {
        let (mut nll, mut tok, mut ok_tok, mut whole, mut asked) = (0f64, 0usize, 0usize, 0usize, 0usize);
        let ntag = tags.map_or(0, |t| t.names.len());
        let mut by_tag = vec![(0usize, 0usize); ntag];
        for (hi, &(ri, ids)) in held.iter().enumerate() {
            if let Some((_, next)) = held.get(hi + 1) {
                pr.prefetch(next);
            }
            let (n, am, _) = run(ids, gains, false)?;
            let tg = targets_of(ids, hy);
            nll += n.iter().map(|&x| x as f64).sum::<f64>();
            tok += n.len();
            let hit: std::collections::HashMap<usize, bool> = tg.iter().zip(&am).map(|(&r, &a)| (r, a == ids[r])).collect();
            ok_tok += hit.values().filter(|&&h| h).count();
            // the answer's values (the dense bake's whole verdicts), or the whole span
            let groups: Vec<Vec<usize>> = match hy.answer_span.as_ref().and_then(|sp| Some((answer_targets(ids, sp)?, sp.values.as_ref()?))) {
                Some(((first, last), text)) => answer_values(ids, first.max(1), last, text),
                None => vec![tg.clone()],
            };
            let right = groups.iter().filter(|g| g.iter().all(|q| hit.get(q).copied().unwrap_or(false))).count();
            whole += right;
            asked += groups.len();
            if let Some(t) = tags
                && let Some(&tag) = t.of.get(ri)
                && tag < ntag
            {
                by_tag[tag].1 += groups.len();
                by_tag[tag].0 += right;
            }
        }
        let per_tag: Vec<(String, f64, usize)> = tags
            .map(|t| t.names.iter().zip(&by_tag).filter(|(_, c)| c.1 > 0).map(|(nm, c)| (nm.clone(), c.0 as f64 / c.1 as f64, c.1)).collect())
            .unwrap_or_default();
        let micro = whole as f64 / asked.max(1) as f64;
        let mac = if per_tag.is_empty() { micro } else { per_tag.iter().map(|t| t.1).sum::<f64>() / per_tag.len() as f64 };
        Ok(Q4Held { ppl: (nll / tok.max(1) as f64).exp(), token_accuracy: ok_tok as f64 / tok.max(1) as f64, whole_micro: micro, whole_macro: mac, per_tag, records: held.len(), tokens: tok })
    };
    let line = |h: &Q4Held| format!("PPL {:.3} | whole-answer macro {:.2}% micro {:.2}% | token {:.2}% ({} records, {} tokens)", h.ppl, h.whole_macro * 100.0, h.whole_micro * 100.0, h.token_accuracy * 100.0, h.records, h.tokens);

    let ones: Vec<Vec<f32>> = (0..nl).map(|_| vec![1.0f32; e1 * inter]).collect();
    let base = if held.is_empty() || std::env::var("CMF_BAKE_SKIP_BASELINE").as_deref() == Ok("1") { Q4Held::default() } else { score(&ones)? };
    log(&format!("  [base] {} ({:.0}s)", line(&base), t0.elapsed().as_secs_f64()));

    // ── Phase A: the mask ──
    // CMF_BAKE_Q4_PLE_GAINS=1: the n-gram table's channels get gains too, one group past the layers'
    let ple_n = if std::env::var("CMF_BAKE_Q4_PLE_GAINS").as_deref() == Ok("1") { pr.ple_dim() } else { 0 };
    if ple_n == 0 && std::env::var("CMF_BAKE_Q4_PLE_GAINS").as_deref() == Ok("1") {
        log("  CMF_BAKE_Q4_PLE_GAINS=1, but the model has no n-gram table: the experts' gains only");
    }
    let mut logits: Vec<Vec<f32>> = match &hy.mask_logits {
        Some(l) => {
            if l.len() < nl || l[..nl].iter().any(|r| r.len() != e1 * inter) {
                return Err("skill bake (qwen4): --mask-from holds another model's mask".into());
            }
            let mut l = l.clone();
            match (l.len() > nl, ple_n > 0) {
                (true, true) if l[nl].len() != ple_n => return Err("skill bake (qwen4): --mask-from holds another table's gains".into()),
                (true, false) => {
                    log("  --mask-from holds n-gram table gains; without CMF_BAKE_Q4_PLE_GAINS=1 they are left out");
                    l.truncate(nl);
                }
                (false, true) => l.push(vec![hy.mask_init; ple_n]),
                _ => {}
            }
            l
        }
        None => (0..nl).map(|_| vec![hy.mask_init; e1 * inter]).chain((ple_n > 0).then(|| vec![hy.mask_init; ple_n])).collect(),
    };
    if ple_n > 0 {
        log(&format!("  the n-gram table's {ple_n} channels (layer {}) get gains as well", pr.ple.as_ref().map_or(0, |p| p.0)));
    }
    if gmax > 1.0 {
        log(&format!("  gains up to {gmax}x: a neuron can be raised as well as damped (CMF_BAKE_Q4_GAIN_MAX)"));
    }
    // a run that starts from saved logits says where it starts
    if hy.mask_logits.is_some() && !held.is_empty() {
        let h = score(&hard(&logits))?;
        log(&format!("  [loaded] held {} ({:.0}s)", line(&h), t0.elapsed().as_secs_f64()));
    }
    let sizes: Vec<usize> = logits.iter().map(Vec::len).collect();
    let mut adam = Adam::new(&sizes, hy.lr_a);
    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut seed = hy.seed | 1;
    let mut shuffle = |v: &mut Vec<usize>| {
        for i in (1..v.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            v.swap(i, (seed % (i as u64 + 1)) as usize);
        }
    };
    shuffle(&mut order);
    // the longest record goes first: a card that takes it takes the run
    if let Some(at) = (0..order.len()).max_by_key(|&i| train[order[i]].len()) {
        order.swap(0, at);
    }
    let better = |a: &Q4Held, b: &Q4Held| if hy.checkpoint_accuracy { (a.whole_macro, -a.ppl) > (b.whole_macro, -b.ppl) } else { a.ppl < b.ppl };
    let mut best: Option<(usize, Q4Held, Vec<Vec<f32>>)> = None;
    let mut checkpoints = Vec::new();
    let (mut run_nll, mut run_tok, mut run_steps, mut t_last) = (0f64, 0usize, 0usize, std::time::Instant::now());
    let mut skipped = 0usize;
    for step in 0..hy.steps_a {
        let at = step % train.len();
        if step > 0 && at == 0 {
            shuffle(&mut order);
        }
        let ids = train[order[at]];
        // the next record's n-gram rows come into the page cache while the card runs this one
        pr.prefetch(train[order[(at + 1) % train.len()]]);
        let gains: Vec<Vec<f32>> = logits.iter().map(|r| r.iter().map(|&x| gmax * sigmoid_f(x)).collect()).collect();
        let (nll, _, dgain) = match run(ids, &gains, true) {
            Ok(o) => o,
            // a record the card has no room for is left out, the run goes on
            Err(e) if e.contains("OUT_OF_MEMORY") && step > 0 => {
                skipped += 1;
                log(&format!("  [A] step {}: a record of {} tokens does not fit the card, left out ({skipped} so far)", step + 1, ids.len()));
                continue;
            }
            Err(e) => return Err(e),
        };
        run_nll += nll.iter().map(|&x| x as f64).sum::<f64>();
        run_tok += nll.len();
        run_steps += 1;
        // through gmax·σ(m): d gain / d m = gain·(1 − gain/gmax)
        let grads: Vec<Vec<f64>> = dgain
            .iter()
            .zip(&gains)
            .map(|(d, g)| d.iter().zip(g).map(|(&d, &s)| d as f64 * s as f64 * (1.0 - s as f64 / gmax as f64)).collect())
            .collect();
        adam.step(&mut logits, &grads);
        let done = step + 1;
        if done % 50 == 0 || done == hy.steps_a || done <= 3 {
            log(&format!("  [A] step {done}: train nll {:.4} ({} tok) [{:.2}s per step]", run_nll / run_tok.max(1) as f64, run_tok, t_last.elapsed().as_secs_f64() / run_steps as f64));
            (run_nll, run_tok, run_steps, t_last) = (0.0, 0, 0, std::time::Instant::now());
        }
        if (done % hy.eval_every.max(1) == 0 || done == hy.steps_a) && !held.is_empty() {
            let h = score(&hard(&logits))?;
            log(&format!("  [A] step {done}: held {} ({:.0}s)", line(&h), t0.elapsed().as_secs_f64()));
            if let Some(dir) = &hy.checkpoint_dir {
                let doc = serde_json::json!({
                    "schema": "cmf-bake-checkpoint-v1",
                    "family": "qwen4_moe",
                    "experts": experts,
                    "inter": inter,
                    "step": done,
                    "tau": hy.tau,
                    "soft_fold": hy.soft_fold,
                    "gain_max": gmax,
                    "ppl": h.ppl,
                    "accuracy": h.whole_macro,
                    "micro_accuracy": h.whole_micro,
                    "token_accuracy": h.token_accuracy,
                    "per_tag": h.per_tag.iter().map(|t| serde_json::json!([t.0, t.1, t.2])).collect::<Vec<_>>(),
                    "selected_logits": &logits[..nl],
                    "ple_layer": (ple_n > 0).then(|| pr.ple.as_ref().map(|p| p.0)).flatten(),
                    "ple_logits": logits.get(nl),
                });
                let path = format!("{dir}/phase-a-step-{done}.json");
                match serde_json::to_vec(&doc).map_err(|e| e.to_string()).and_then(|b| std::fs::write(&path, b).map_err(|e| e.to_string())) {
                    Ok(()) => log(&format!("  [A] checkpoint written: {path}")),
                    Err(e) => log(&format!("  [A] checkpoint NOT written ({path}): {e}")),
                }
            }
            if best.as_ref().is_none_or(|b| better(&h, &b.1)) {
                best = Some((done, h.clone(), logits.clone()));
            }
            checkpoints.push(Q4Checkpoint { step: done, held: h });
            (run_nll, run_tok, run_steps, t_last) = (0.0, 0, 0, std::time::Instant::now());
        }
    }
    let (best_step, best_h, mut best_logits) = match best {
        Some(b) => b,
        None => (hy.steps_a, Q4Held::default(), logits),
    };
    let ple = match (best_logits.len() > nl, &pr.ple) {
        (true, Some((li, _))) => best_logits.pop().map(|l| (*li, l)),
        _ => None,
    };
    Ok(Q4BakeReport { base, best: best_h, best_step, checkpoints, logits: best_logits, ple, experts, inter, gain_max: gmax, sec: t0.elapsed().as_secs_f64() })
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::qwen4_loop::testkit::Rng;
    use cortiq_core::CMF_VERSION;
    use cortiq_core::format::{CmfHeader, TensorSpec};
    use cortiq_core::quant::{encode_q8_2f, f32_to_f16};
    use cortiq_core::types::QuantType;

    const H: usize = 128;
    const HC: usize = 4;
    const LOW: usize = 8;
    const VOCAB: usize = 96;
    const EXPERTS: usize = 6;
    const INTER: usize = 32;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    /// A multiple of 32: the attention kernels reduce a head by whole warps (the real model's is 256).
    const HEAD_DIM: usize = 32;
    const IX_HEADS: usize = 2;
    const IX_DIM: usize = 16;
    /// GDN: value heads, key heads, key and value head widths (the real model's 128, so the same kernels
    /// run), conv kernel.
    const GDN: (usize, usize, usize, usize, usize) = (2, 1, 128, 128, 4);
    const PLE_ROW: usize = 8;
    const PLE_HEADS_PER: usize = 2;
    const PLE_KERNEL: usize = 3;
    const NGRAM: usize = 3;

    fn f32s(name: String, shape: &[usize], vals: Vec<f32>) -> TensorSpec {
        TensorSpec { name, dtype: TensorDtype::F32, shape: shape.to_vec(), data: vals.iter().flat_map(|v| v.to_le_bytes()).collect() }
    }

    fn f16s(name: String, rows: usize, cols: usize, rng: &mut Rng, scale: f32) -> TensorSpec {
        let data = rng.vec(rows * cols, scale).into_iter().flat_map(|v| f32_to_f16(v).to_le_bytes()).collect();
        TensorSpec { name, dtype: TensorDtype::F16, shape: vec![rows, cols], data }
    }

    fn q8(name: String, rows: usize, cols: usize, rng: &mut Rng, scale: f32) -> TensorSpec {
        let v = rng.vec(rows * cols, scale);
        TensorSpec { name, dtype: TensorDtype::Q8_2f, shape: vec![rows, cols], data: encode_q8_2f(&v, rows, cols) }
    }

    fn hc_w(specs: &mut Vec<TensorSpec>, rng: &mut Rng, p: &str, inject: bool, knobs: u32) {
        let n = HC * H;
        specs.push(f32s(format!("{p}hc_norm.weight"), &[n], rng.vec(n, 0.1)));
        specs.push(f16s(format!("{p}input_mix_weight_down.weight"), LOW, n, rng, 0.1));
        specs.push(f16s(format!("{p}input_mix_weight_up.weight"), n, LOW, rng, if knobs & 8 != 0 { 0.0 } else { 0.5 }));
        if inject {
            specs.push(f16s(format!("{p}block_inject_weight.weight"), HC, n, rng, if knobs & 4 != 0 { 0.0 } else { 0.1 }));
        }
    }

    /// A small stack of the Qwen4-35B-A3B kind: three GDN layers and a full-attention one, n-gram features
    /// into the second layer, routed experts with a shared one, the experts as q8_2f (the published file's
    /// codec).
    fn tiny(tag: &str) -> (std::path::PathBuf, Arc<CmfModel>) {
        tiny_of(tag, "gggf", true)
    }

    fn tiny_of(tag: &str, kinds: &str, ple: bool) -> (std::path::PathBuf, Arc<CmfModel>) {
        tiny_knobs(tag, kinds, ple, 0)
    }

    /// `kinds`: a layer a letter, `g` a GDN one and `f` a full-attention one; `ple`: n-gram features into the
    /// second layer. `knobs` silence a block of every layer after the first (a bisect of the backward):
    /// 1 the mixer's output, 2 the router and the shared gate, 4 the injection gate, 8 the fold's gate.
    fn tiny_knobs(tag: &str, kinds: &str, ple: bool, knobs: u32) -> (std::path::PathBuf, Arc<CmfModel>) {
        let full: Vec<bool> = kinds.bytes().map(|b| b == b'f').collect();
        let layers = full.len();
        let (nv, nk, dk, dv, kk) = GDN;
        let (cdim, vd) = (2 * nk * dk + nv * dv, nv * dv);
        let mut rng = Rng(0x0C1C_51ED);
        let r = &mut rng;
        let types: Vec<&str> = full.iter().map(|&f| if f { "FullAttention" } else { "LinearAttention" }).collect();
        let arch: ModelArch = serde_json::from_value(serde_json::json!({
            "arch_name": "qwen4_exp",
            "hidden_size": H,
            "intermediate_size": INTER,
            "num_layers": layers,
            "num_attention_heads": HEADS,
            "num_kv_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "vocab_size": VOCAB,
            "layer_types": types,
            "rms_norm_eps": 0.000001,
            "partial_rotary_factor": 0.5,
            "max_position_embeddings": 4096,
            "linear_conv_kernel_dim": kk,
            "linear_num_key_heads": nk,
            "linear_num_value_heads": nv,
            "linear_key_head_dim": dk,
            "linear_value_head_dim": dv,
            "moe": {
                "num_experts": EXPERTS,
                "top_k": 2,
                "moe_intermediate_size": INTER,
                "norm_topk_prob": true,
                "shared_expert_intermediate_size": INTER
            },
            "qwen4_exp": {
                "hc_count": HC,
                "hc_lowrank": LOW,
                "indexer_n_heads": IX_HEADS,
                "indexer_kv_heads": 1,
                "indexer_head_dim": IX_DIM,
                "indexer_budget": 64,
                "indexer_compress_ratio": 2,
                "ple_layer_ids": if ple { vec![2usize] } else { Vec::new() },
                "ple_embed_dim": PLE_ROW * PLE_HEADS_PER * (NGRAM - 1),
                "ple_conv_kernel_size": PLE_KERNEL,
                "ngram_size": NGRAM,
                "heads_per_ngram": PLE_HEADS_PER,
                "ngram_vocab_size_base": 50,
                "make_ngram_vocab_size_divisible_by": 1,
                "split_ngram_parts": 1,
                "seed": 7
            }
        }))
        .expect("arch");
        let mut specs = vec![f16s("model.embed_tokens.weight".into(), VOCAB, H, r, 1.0), f16s("lm_head.weight".into(), VOCAB, H, r, 0.2)];
        hc_w(&mut specs, r, "model.hyper_connection_mixer.", false, 0);
        for li in 0..layers {
            let p = format!("model.layers.{li}.");
            let kn = if li > 0 { knobs } else { 0 };
            hc_w(&mut specs, r, &format!("{p}attn_hyper_connection."), true, kn);
            hc_w(&mut specs, r, &format!("{p}mlp_hyper_connection."), true, kn);
            if !full[li] {
                let q = format!("{p}linear_attn.");
                for (n, rows, cols) in [("in_proj_qkv", cdim, H), ("in_proj_z", vd, H), ("in_proj_a", nv, H), ("in_proj_b", nv, H), ("out_proj", H, vd)] {
                    specs.push(f16s(format!("{q}{n}.weight"), rows, cols, r, if kn & 1 != 0 && n == "out_proj" { 0.0 } else { 0.08 }));
                }
                specs.push(f32s(format!("{q}conv1d.weight"), &[cdim, 1, kk], r.vec(cdim * kk, 0.5)));
                specs.push(f32s(format!("{q}A_log"), &[nv], r.vec(nv, 0.5)));
                specs.push(f32s(format!("{q}dt_bias"), &[nv], r.vec(nv, 0.5)));
                specs.push(f32s(format!("{q}norm.weight"), &[dv], r.vec(dv, 0.5).into_iter().map(|v| 1.0 + v).collect()));
            } else {
                let q = format!("{p}self_attn.");
                for (n, rows, cols) in [
                    ("q_proj", HEADS * HEAD_DIM * 2, H),
                    ("k_proj", KV_HEADS * HEAD_DIM, H),
                    ("v_proj", KV_HEADS * HEAD_DIM, H),
                    ("o_proj", H, HEADS * HEAD_DIM),
                    ("indexer.index_qk_proj", (IX_HEADS + 1) * IX_DIM, H),
                ] {
                    specs.push(f16s(format!("{q}{n}.weight"), rows, cols, r, if kn & 1 != 0 && n == "o_proj" { 0.0 } else { 0.08 }));
                }
                for (n, len) in [("q_norm", HEAD_DIM), ("k_norm", HEAD_DIM), ("indexer.q_norm", IX_DIM), ("indexer.k_norm", IX_DIM)] {
                    specs.push(f32s(format!("{q}{n}.weight"), &[len], r.vec(len, 0.1)));
                }
            }
            if li == 1 && ple {
                let q = format!("{p}ple.");
                let qc = arch.qwen4_exp.as_ref().expect("descriptor");
                let (_, sizes, _) = ple_tables(qc, VOCAB, 0);
                let rows = sizes.iter().sum::<i64>() as usize;
                let pdim = PLE_ROW * PLE_HEADS_PER * (NGRAM - 1);
                specs.push(f16s(format!("{q}ple_embedding.ngram_embedding.shard_0.weight"), rows, PLE_ROW, r, 0.5));
                specs.push(f16s(format!("{q}key_proj.weight"), HC * H, pdim, r, 0.3));
                specs.push(f16s(format!("{q}value_proj.weight"), H, pdim, r, 0.3));
                for n in ["norm_key", "norm_query", "norm_conv"] {
                    specs.push(f32s(format!("{q}{n}.weight"), &[HC * H], r.vec(HC * H, 0.1)));
                }
                specs.push(f32s(format!("{q}conv1d.weight"), &[HC * H, 1, PLE_KERNEL], r.vec(HC * H * PLE_KERNEL, 0.5)));
            }
            specs.push(f16s(format!("{p}mlp.gate.weight"), EXPERTS, H, r, if kn & 2 != 0 { 0.0 } else { 0.2 }));
            specs.push(f16s(format!("{p}mlp.shared_expert_gate.weight"), 1, H, r, if kn & 2 != 0 { 0.0 } else { 0.1 }));
            let mut expert = |e: &str| {
                for (n, rows, cols) in [("gate_proj", INTER, H), ("up_proj", INTER, H), ("down_proj", H, INTER)] {
                    let name = format!("{p}mlp.{e}.{n}.weight");
                    specs.push(q8(name, rows, cols, r, 0.15));
                }
            };
            for e in 0..EXPERTS {
                expert(&format!("experts.{e}"));
            }
            expert("shared_expert");
        }
        let header = CmfHeader {
            format: "cmf".into(),
            version: CMF_VERSION,
            arch,
            quant_type: QuantType::F32,
            provenance: None,
            tokenizer_config: None,
            section_hashes: None,
            skills: Vec::new(),
            shard: None,
            calibration: None,
            routing: None,
            genome: None,
            lineage: Vec::new(),
            router: None,
            segments: Vec::new(),
        };
        let dir = std::env::temp_dir().join(format!("cortiq-qwen4-bake-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.cmf");
        CmfModel::write(&path, &header, &specs, None, None).unwrap();
        (dir, Arc::new(CmfModel::open(&path).unwrap()))
    }

    fn ids(n: usize, seed: u64) -> Vec<u32> {
        let mut rng = Rng(seed);
        (0..n).map(|_| ((rng.next() * 0.5 + 0.5) * VOCAB as f32) as u32 % VOCAB as u32).collect()
    }

    /// The runtime's NLL of every row after the first, a token a call on the host.
    fn host_nll(model: &Arc<CmfModel>, ids: &[u32]) -> Vec<f64> {
        let arch = model.arch().clone();
        let (globals, layers, cfg, mut state) = load(model, &arch).unwrap();
        let inv = crate::attention::rope_inv_freq(cfg.rotary_dim, arch.rope_theta as f32);
        let mut logits = Vec::new();
        let mut out = Vec::new();
        for t in 0..ids.len() - 1 {
            forward_tokens(&globals, &layers, &cfg, &mut state, &ids[t..t + 1], t, &inv, None, &mut logits, true);
            let mx = logits.iter().cloned().fold(f32::MIN, f32::max) as f64;
            let lse = mx + logits.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln();
            out.push(lse - logits[ids[t + 1] as usize] as f64);
        }
        out
    }

    /// The card's decode of the experts' codes (q8_2f, q4tp, q2tp, plain values) against `row_f32`: bit for bit in
    /// the f32 planes, the same value rounded to the nearest bf16 in the half ones.
    #[test]
    fn q4_plane_decode_is_the_host_rows() {
        use cortiq_core::quant::{GROUP_SIZE, Q2TP_CHUNK, Q4TP_NIB, q4tp_code_stride, q4tp_put_code};
        use cortiq_core::types::TensorDtype;
        let _gpu_env = crate::gpu::test_gpu_env("0");
        if !crate::gpu_cuda::ctx_ready() {
            eprintln!("no CUDA device: skipped");
            return;
        }
        const R: usize = 8;
        const C: usize = 96;
        let gpr = C / GROUP_SIZE;
        let mut rng = Rng(0xC0DE);
        // a tiled payload by hand: the lanes, the row ladders (f16 log2 start, f16 log2 step), the 5-bit codes
        let tiled = |rng: &mut Rng, q2: bool| -> Vec<u8> {
            let lane = if q2 { Q2TP_CHUNK } else { Q4TP_NIB };
            let mut b: Vec<u8> = (0..R * gpr * lane).map(|_| ((rng.next() * 0.5 + 0.5) * 255.0) as u8).collect();
            for _ in 0..R {
                b.extend_from_slice(&f32_to_f16(-7.0 + rng.next()).to_le_bytes());
                b.extend_from_slice(&f32_to_f16(0.15 + 0.05 * rng.next()).to_le_bytes());
            }
            let stride = q4tp_code_stride(gpr);
            let mut codes = vec![0u8; R * stride];
            for r in 0..R {
                for g in 0..gpr {
                    q4tp_put_code(&mut codes[r * stride..(r + 1) * stride], g, ((rng.next() * 0.5 + 0.5) * 29.0) as usize);
                }
            }
            b.extend_from_slice(&codes);
            b
        };
        let specs = vec![
            q8("p.q8".into(), R, C, &mut rng, 0.3),
            TensorSpec { name: "p.q4".into(), dtype: TensorDtype::Q4TiledP, shape: vec![R, C], data: tiled(&mut rng, false) },
            TensorSpec { name: "p.q2".into(), dtype: TensorDtype::Q2TiledP, shape: vec![R, C], data: tiled(&mut rng, true) },
            f16s("p.f16".into(), R, C, &mut rng, 0.3),
        ];
        let (dir, base) = tiny_of("planes", "g", false);
        let path = dir.join("planes.cmf");
        CmfModel::write(&path, &base.header, &specs, None, None).unwrap();
        let m = Arc::new(CmfModel::open(&path).unwrap());
        let ts: Vec<QTensor> = ["p.q8", "p.q4", "p.q2", "p.f16"].iter().map(|n| t(&m, n).unwrap()).collect();
        let mats: Vec<crate::gpu_cuda::Q4Mat> = ts.iter().map(|x| expert_mat(x, R, C, 0).unwrap()).collect();
        let coded = mats.iter().filter(|x| matches!(x, crate::gpu_cuda::Q4Mat::Form(_))).count();
        assert_eq!(coded, 3, "q8_2f, q4tp and q2tp go to the card in their codes");
        let mut want = vec![0f32; 4 * R * C];
        for (k, x) in ts.iter().enumerate() {
            for r in 0..R {
                x.row_f32(r, &mut want[(k * R + r) * C..(k * R + r + 1) * C]);
            }
        }
        let rne = |x: f32| -> f32 {
            let b = x.to_bits();
            f32::from_bits(((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16)
        };
        for half in [false, true] {
            let got = crate::gpu_cuda::q4_plane_probe(&mats, R, C, half).unwrap();
            for (k, name) in ["q8_2f", "q4tp", "q2tp", "values"].iter().enumerate() {
                let span = k * R * C..(k + 1) * R * C;
                let off = got[span.clone()].iter().zip(&want[span]).filter(|&(&g, &w)| g.to_bits() != if half { rne(w) } else { w }.to_bits()).count();
                assert_eq!(off, 0, "{name} (bf16 {half}): {off} of {} values leave the host's", R * C);
            }
        }
        crate::gpu_cuda::q4_planes_free();
        drop(ts);
        drop(m);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A record past the index's budget (the sparse attention picks its blocks) on the card against the runtime;
    /// then the long way (layer inputs on the host, the experts in bands, small attention tiles) against the step
    /// that keeps its saves on the card, and the gradient against finite differences.
    #[test]
    fn q4_long_record_matches_the_runtime() {
        let _gpu_env = crate::gpu::test_gpu_env("0");
        if !crate::gpu_cuda::ctx_ready() {
            eprintln!("no CUDA device: skipped");
            return;
        }
        crate::gpu::bake_precision_strict(true);
        let exact = std::env::var("CMF_SDOT").as_deref() == Ok("0");
        // bf16 planes (CMF_BAKE_RES_BF16=1): the forward within bf16's reach, no finite differences
        let bf16 = std::env::var("CMF_BAKE_RES_BF16").as_deref() == Ok("1");
        const LAYERS: usize = 4;
        let e1 = EXPERTS + 1;
        // budget 64 at compress ratio 2: the index acts from position 65 on
        let (dir, model) = tiny_of("long", "gfgf", true);
        let rec = ids(200, 0x10C);
        let want = host_nll(&model, &rec);
        let pr = Prepared::new(&model, &mut |_: &str| {}).unwrap();
        let ones: Vec<Vec<f32>> = (0..LAYERS).map(|_| vec![1.0f32; e1 * INTER]).collect();
        let targets: Vec<usize> = (1..rec.len()).collect();
        let (nll, _, _) = pr.run(&rec, &targets, &ones, false).unwrap();
        let d: Vec<f64> = nll.iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).collect();
        let (early, late) = (d[..64].iter().cloned().fold(0.0, f64::max), d[64..].iter().cloned().fold(0.0, f64::max));
        eprintln!("long record: worst row before the index {early:.2e}, under it {late:.2e} (exact host {exact}, bf16 {bf16})");
        let tol = if bf16 { 0.08 } else if exact { 2e-3 } else { 0.05 };
        assert!(early.max(late) < tol, "the card's long record leaves the runtime: {early} / {late}");

        let mut rng = Rng(0xD1FF);
        let gains: Vec<Vec<f32>> = (0..LAYERS).map(|_| (0..e1 * INTER).map(|_| 0.9 + 0.08 * rng.next()).collect()).collect();
        let tg: Vec<usize> = (100..rec.len()).collect();
        let (n_saved, _, g_saved) = pr.run(&rec, &tg, &gains, true).unwrap();
        let knobs = [("CMF_BAKE_Q4_SAVES_GB", "0"), ("CMF_BAKE_Q4_BAND", "48"), ("CMF_BAKE_Q4_TILE_KB", "1")];
        // SAFETY: the bake's knobs, read on this thread under the GPU test lock only
        for (k, v) in knobs {
            unsafe { std::env::set_var(k, v) };
        }
        let long = pr.run(&rec, &tg, &gains, true);
        for (k, _) in knobs {
            unsafe { std::env::remove_var(k) };
        }
        let (n_long, _, g_long) = long.unwrap();
        let dn = n_saved.iter().zip(&n_long).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        let mut rel = 0.0f32;
        for li in 0..LAYERS {
            let top = g_saved[li].iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-12);
            let dd = g_saved[li].iter().zip(&g_long[li]).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
            rel = rel.max(dd / top);
        }
        eprintln!("long way against the saved one: nll {dn:.2e}, gradient {rel:.2e} of its largest entry");
        assert!(dn < 1e-4 && rel < 1e-3, "the long way leaves the saved one: nll {dn}, gradient {rel}");
        if bf16 {
            drop(pr);
            crate::gpu_cuda::q4_planes_free();
            crate::gpu::bake_precision_strict(false);
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }

        let loss = |g: &[Vec<f32>]| -> f64 {
            let (n, _, _) = pr.run(&rec, &tg, g, false).unwrap();
            n.iter().map(|&x| x as f64).sum::<f64>() / n.len() as f64
        };
        let (mut checked, mut bad) = (0, 0);
        let l0 = loss(&gains);
        let close = |an: f64, fd: f64| (fd - an).abs() <= 0.05 * an.abs().max(fd.abs()) + 2e-4;
        // layer 0 feeds the n-gram gate of layer 1, which the step holds constant
        for li in 1..LAYERS {
            let mut top: Vec<usize> = (0..e1 * INTER).collect();
            top.sort_by(|&a, &b| g_saved[li][b].abs().total_cmp(&g_saved[li][a].abs()));
            for &j in top.iter().take(2) {
                let h = 4e-3f32;
                let (mut gp, mut gm) = (gains.clone(), gains.clone());
                gp[li][j] += h;
                gm[li][j] -= h;
                let (lp, lm) = (loss(&gp), loss(&gm));
                let (fd, right, left) = ((lp - lm) / (2.0 * h as f64), (lp - l0) / h as f64, (l0 - lm) / h as f64);
                let an = g_saved[li][j] as f64;
                // past the budget the index's choice of blocks is a step: a nudge may move a block in or out on one
                // side, and the loss jumps there; the gradient is the slope of the smooth side
                let ok = close(an, fd) || close(an, right) || close(an, left);
                let note = if close(an, fd) { "" } else if ok { "  (one side crosses a block choice)" } else { "  <-- off" };
                eprintln!("  layer {li} gain {j}: analytic {an:+.5e} differences {fd:+.5e} (sides {right:+.5e} / {left:+.5e}){note}");
                checked += 1;
                bad += !ok as usize;
            }
        }
        drop(pr);
        crate::gpu_cuda::q4_planes_free();
        crate::gpu::bake_precision_strict(false);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(bad == 0, "{bad} of {checked} gain gradients of the long record leave their finite differences");
    }

    /// The n-gram table's channel gains: the card's step with them against the runtime on a model whose
    /// `key_proj` / `value_proj` columns carry them (the fold), and their gradient against finite differences.
    #[test]
    fn q4_ple_gains_are_the_folded_columns() {
        use cortiq_core::types::TensorDtype;
        let _gpu_env = crate::gpu::test_gpu_env("0");
        if !crate::gpu_cuda::ctx_ready() {
            eprintln!("no CUDA device: skipped");
            return;
        }
        crate::gpu::bake_precision_strict(true);
        let exact = std::env::var("CMF_SDOT").as_deref() == Ok("0");
        let bf16 = std::env::var("CMF_BAKE_RES_BF16").as_deref() == Ok("1");
        const LAYERS: usize = 4;
        let e1 = EXPERTS + 1;
        let (dir, model) = tiny_of("pleg", "gfgf", true);
        let pdim = PLE_ROW * PLE_HEADS_PER * (NGRAM - 1);
        let mut rng = Rng(0x9A1);
        let g: Vec<f32> = (0..pdim).map(|_| 0.75 + 0.25 * rng.next()).collect();
        // the fold: the same model, the table's projections f32 with their columns scaled
        let specs: Vec<TensorSpec> = model
            .tensors
            .iter()
            .map(|e| {
                if e.name.contains(".ple.") && (e.name.ends_with("key_proj.weight") || e.name.ends_with("value_proj.weight")) {
                    let x = t(&model, &e.name).unwrap();
                    let (rows, cols) = (x.rows(), x.cols());
                    let mut v = vec![0f32; rows * cols];
                    for r in 0..rows {
                        x.row_f32(r, &mut v[r * cols..(r + 1) * cols]);
                    }
                    for row in v.chunks_exact_mut(cols) {
                        for (w, &gj) in row.iter_mut().zip(&g) {
                            *w *= gj;
                        }
                    }
                    f32s(e.name.clone(), &[rows, cols], v)
                } else {
                    TensorSpec { name: e.name.clone(), dtype: e.dtype, shape: e.shape.clone(), data: model.tensor_bytes(&e.name).unwrap().to_vec() }
                }
            })
            .collect();
        let folded_path = dir.join("folded.cmf");
        CmfModel::write(&folded_path, &model.header, &specs, None, None).unwrap();
        assert!(specs.iter().any(|x| x.dtype == TensorDtype::F32 && x.name.ends_with("value_proj.weight")));
        let folded = Arc::new(CmfModel::open(&folded_path).unwrap());
        let rec = ids(120, 0x51);
        let want = host_nll(&folded, &rec);
        let plain = host_nll(&model, &rec);
        let pr = Prepared::new(&model, &mut |_: &str| {}).unwrap();
        assert_eq!(pr.ple_dim(), pdim);
        let mut gains: Vec<Vec<f32>> = (0..LAYERS).map(|_| vec![1.0f32; e1 * INTER]).collect();
        gains.push(g.clone());
        let targets: Vec<usize> = (1..rec.len()).collect();
        let (nll, _, _) = pr.run(&rec, &targets, &gains, false).unwrap();
        let diff = |a: &[f64]| nll.iter().zip(a).map(|(&x, &y)| (x as f64 - y).abs()).fold(0.0, f64::max);
        let (to_folded, to_plain) = (diff(&want), diff(&plain));
        eprintln!("table gains on the card against the folded model: worst row {to_folded:.2e}; against the plain one {to_plain:.2e}");
        let tol = if bf16 { 0.08 } else if exact { 2e-3 } else { 0.05 };
        assert!(to_folded < tol && to_folded < 0.2 * to_plain, "the card's table gains are not the folded columns: {to_folded} / {to_plain}");
        if bf16 {
            drop(pr);
            crate::gpu_cuda::q4_planes_free();
            crate::gpu::bake_precision_strict(false);
            drop(folded);
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }

        // the gradient on a record inside the index's budget: no block choice to step over
        let rec = ids(60, 0x52);
        let tg: Vec<usize> = (20..rec.len()).collect();
        let (_, _, dg) = pr.run(&rec, &tg, &gains, true).unwrap();
        assert_eq!(dg.len(), LAYERS + 1);
        let loss = |gs: &[Vec<f32>]| -> f64 {
            let (n, _, _) = pr.run(&rec, &tg, gs, false).unwrap();
            n.iter().map(|&x| x as f64).sum::<f64>() / n.len() as f64
        };
        let mut top: Vec<usize> = (0..pdim).collect();
        top.sort_by(|&a, &b| dg[LAYERS][b].abs().total_cmp(&dg[LAYERS][a].abs()));
        let (mut checked, mut bad) = (0, 0);
        for &j in top.iter().take(4) {
            let h = 4e-3f32;
            let (mut gp, mut gm) = (gains.clone(), gains.clone());
            gp[LAYERS][j] += h;
            gm[LAYERS][j] -= h;
            let fd = (loss(&gp) - loss(&gm)) / (2.0 * h as f64);
            let an = dg[LAYERS][j] as f64;
            let ok = (fd - an).abs() <= 0.05 * an.abs().max(fd.abs()) + 2e-4;
            eprintln!("  table channel {j}: analytic {an:+.5e} differences {fd:+.5e}{}", if ok { "" } else { "  <-- off" });
            checked += 1;
            bad += !ok as usize;
        }
        drop(pr);
        crate::gpu_cuda::q4_planes_free();
        crate::gpu::bake_precision_strict(false);
        drop(folded);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(bad == 0, "{bad} of {checked} table gain gradients leave their finite differences");
    }

    /// A bisect of the backward: the first layer's gain gradient against central differences, with blocks
    /// of the second layer silenced one by one.
    #[test]
    #[ignore]
    fn q4_gradient_bisect() {
        let _gpu_env = crate::gpu::test_gpu_env("0");
        if !crate::gpu_cuda::ctx_ready() {
            return;
        }
        let e1 = EXPERTS + 1;
        crate::gpu::bake_precision_strict(true);
        for kinds in ["gg", "gf"] {
            for knobs in [0u32, 1, 3, 7, 15, 2, 4, 8, 14] {
                let (dir, model) = tiny_knobs(&format!("k-{kinds}-{knobs}"), kinds, false, knobs);
                let rec = ids(40, 0x1D5);
                let pr = Prepared::new(&model, &mut |_: &str| {}).unwrap();
                let mut rng = Rng(0xD1FF);
                let gains: Vec<Vec<f32>> = (0..2).map(|_| (0..e1 * INTER).map(|_| 0.9 + 0.08 * rng.next()).collect()).collect();
                let tg: Vec<usize> = (20..rec.len()).collect();
                let loss = |g: &[Vec<f32>]| -> f64 {
                    let (n, _, _) = pr.run(&rec, &tg, g, false).unwrap();
                    n.iter().map(|&x| x as f64).sum::<f64>() / n.len() as f64
                };
                let (_, _, dg) = pr.run(&rec, &tg, &gains, true).unwrap();
                let mut top: Vec<usize> = (0..e1 * INTER).collect();
                top.sort_by(|&a, &b| dg[0][b].abs().total_cmp(&dg[0][a].abs()));
                let mut line = String::new();
                for &j in top.iter().take(5) {
                    let h = 0.02f32;
                    let (mut gp, mut gm) = (gains.clone(), gains.clone());
                    gp[0][j] += h;
                    gm[0][j] -= h;
                    let fd = (loss(&gp) - loss(&gm)) / (2.0 * h as f64);
                    let an = dg[0][j] as f64;
                    line += &format!(" e{}:{:+.1}%", j / INTER, (an / fd - 1.0) * 100.0);
                }
                eprintln!("{kinds} knobs {knobs:2}: analytic against differences{line}");
                drop(pr);
                crate::gpu_cuda::q4_planes_free();
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }

    /// The whole way of a skill, on the files `Q4T_KEEP` holds: the base model with the gains of a bake's
    /// checkpoint on the card against the runtime on the model the CLI folded them into
    /// (`skill export --gains-from`, `skill apply` → `full.cmf`).
    #[test]
    #[ignore]
    fn q4_folded_model_is_the_gained_one() {
        let _gpu_env = crate::gpu::test_gpu_env("0");
        let Ok(k) = std::env::var("Q4T_KEEP") else { return };
        if !crate::gpu_cuda::ctx_ready() {
            return;
        }
        crate::gpu::bake_precision_strict(true);
        let base = Arc::new(CmfModel::open(format!("{k}/tiny.cmf")).unwrap());
        let full = Arc::new(CmfModel::open(format!("{k}/full.cmf")).unwrap());
        let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{k}/phase-a-step-40.json")).unwrap()).unwrap();
        let gmax = doc.get("gain_max").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let row = |r: &serde_json::Value| -> Vec<f32> { r.as_array().unwrap().iter().map(|x| gmax * sigmoid_f(x.as_f64().unwrap() as f32)).collect() };
        let mut gains: Vec<Vec<f32>> = doc["selected_logits"].as_array().unwrap().iter().map(row).collect();
        // a bake under CMF_BAKE_Q4_PLE_GAINS=1: the n-gram table's gains ride past the layers'
        if let Some(p) = doc.get("ple_logits").filter(|v| v.is_array()) {
            gains.push(row(p));
        }
        let rec = ids(40, 0x1D5);
        let targets: Vec<usize> = (1..rec.len()).collect();
        let pr = Prepared::new(&base, &mut |_: &str| {}).unwrap();
        let ones: Vec<Vec<f32>> = gains.iter().map(|g| vec![1.0; g.len()]).collect();
        eprintln!("gain groups: {} (layers {})", gains.len(), base.arch().num_layers);
        let (plain, _, _) = pr.run(&rec, &targets, &ones, false).unwrap();
        let (gained, _, _) = pr.run(&rec, &targets, &gains, false).unwrap();
        drop(pr);
        crate::gpu_cuda::q4_planes_free();
        crate::gpu::bake_precision_strict(false);
        let want = host_nll(&full, &rec);
        let diff = |a: &[f32]| a.iter().zip(&want).map(|(&x, &y)| (x as f64 - y).abs()).fold(0.0, f64::max);
        eprintln!("folded model against the gained base: worst row {:.2e}; against the plain base {:.2e}", diff(&gained), diff(&plain));
        // the fold encodes the scaled columns as q8_2f again: close, not bit for bit
        assert!(diff(&gained) < 0.02 && diff(&gained) < 0.2 * diff(&plain));
    }

    /// The card's step against the runtime on the host (the same NLL per row) and against finite
    /// differences (the gradient by the gains), then a short bake.
    #[test]
    fn q4_step_matches_the_runtime_and_its_own_differences() {
        let _gpu_env = crate::gpu::test_gpu_env("0");
        if !crate::gpu_cuda::ctx_ready() {
            eprintln!("no CUDA device: skipped");
            return;
        }
        let bf16 = std::env::var("CMF_BAKE_RES_BF16").as_deref() == Ok("1");
        // plain f32 products: TF32 rounds its operands, and a finite difference then reads a staircase
        crate::gpu::bake_precision_strict(true);
        // the host's q8 products are the dequantized ones under CMF_SDOT=0 only
        let exact = std::env::var("CMF_SDOT").as_deref() == Ok("0");
        // block by block first: where a difference comes from
        for (kinds, ple) in [("g", false), ("f", false), ("gg", false), ("gg", true), ("gf", false), ("gggf", true)] {
            let (dir, model) = tiny_of(&format!("b-{kinds}-{ple}"), kinds, ple);
            let rec = ids(40, 0x1D5);
            let want = host_nll(&model, &rec);
            let pr = Prepared::new(&model, &mut |_: &str| {}).unwrap();
            let ones: Vec<Vec<f32>> = (0..kinds.len()).map(|_| vec![1.0f32; (EXPERTS + 1) * INTER]).collect();
            let targets: Vec<usize> = (1..rec.len()).collect();
            let (nll, _, _) = pr.run(&rec, &targets, &ones, false).unwrap();
            let d: Vec<f64> = nll.iter().zip(&want).map(|(&a, &b)| a as f64 - b).collect();
            let worst = d.iter().map(|x| x.abs()).fold(0.0, f64::max);
            eprintln!("blocks {kinds} ple {ple}: worst {worst:.2e}; rows 1..8 {:?}", d.iter().take(8).map(|x| format!("{x:+.1e}")).collect::<Vec<_>>());
            drop(pr);
            crate::gpu_cuda::q4_planes_free();
            let _ = std::fs::remove_dir_all(&dir);
        }
        {
            const LAYERS: usize = 4;
            let (dir, model) = tiny("q8");
            let rec = ids(40, 0x1D5);
            let want = host_nll(&model, &rec);
            let mut log = |l: &str| eprintln!("{l}");
            let pr = Prepared::new(&model, &mut log).unwrap();
            let e1 = EXPERTS + 1;
            let ones: Vec<Vec<f32>> = (0..LAYERS).map(|_| vec![1.0f32; e1 * INTER]).collect();
            let targets: Vec<usize> = (1..rec.len()).collect();
            let (nll, _, _) = pr.run(&rec, &targets, &ones, false).unwrap();
            let worst = nll.iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max);
            let mean = want.iter().sum::<f64>() / want.len() as f64;
            eprintln!("host mean nll {mean:.5}, worst row difference {worst:.2e} (exact host {exact}, bf16 {bf16})");
            let tol = if bf16 { 0.08 } else if exact { 2e-3 } else { 0.05 };
            assert!(worst < tol, "the card's forward leaves the runtime: {worst}");

            if !bf16 {
                // the gradient by the gains: the largest entries of a few layers against central differences
                let mut rng = Rng(0xD1FF);
                let gains: Vec<Vec<f32>> = (0..LAYERS).map(|_| (0..e1 * INTER).map(|_| 0.9 + 0.08 * rng.next()).collect()).collect();
                let tg: Vec<usize> = (20..rec.len()).collect();
                let loss = |g: &[Vec<f32>]| -> f64 {
                    let (n, _, _) = pr.run(&rec, &tg, g, false).unwrap();
                    n.iter().map(|&x| x as f64).sum::<f64>() / n.len() as f64
                };
                let (_, _, dg) = pr.run(&rec, &tg, &gains, true).unwrap();
                let (mut checked, mut bad) = (0, 0);
                for li in 0..LAYERS {
                    let mut top: Vec<usize> = (0..e1 * INTER).collect();
                    top.sort_by(|&a, &b| dg[li][b].abs().total_cmp(&dg[li][a].abs()));
                    // the three largest, and the largest of the shared expert
                    let shared = (EXPERTS * INTER..e1 * INTER).max_by(|&a, &b| dg[li][a].abs().total_cmp(&dg[li][b].abs())).unwrap();
                    for &j in top.iter().take(3).chain([&shared]) {
                        let h = 4e-3f32;
                        let mut gp = gains.clone();
                        gp[li][j] += h;
                        let mut gm = gains.clone();
                        gm[li][j] -= h;
                        let fd = (loss(&gp) - loss(&gm)) / (2.0 * h as f64);
                        let an = dg[li][j] as f64;
                        let ok = (fd - an).abs() <= 0.05 * an.abs().max(fd.abs()) + 2e-4;
                        eprintln!("  layer {li} gain {j} (expert {}): analytic {an:+.5e} differences {fd:+.5e}{}", j / INTER, if ok { "" } else { "  <-- off" });
                        checked += 1;
                        // layer 0 feeds the n-gram gate of layer 1, which the step holds constant
                        bad += (!ok && li > 0) as usize;
                    }
                }
                assert!(bad == 0, "{bad} of {checked} gain gradients leave their finite differences");
            }
            drop(pr);
            crate::gpu_cuda::q4_planes_free();
            crate::gpu::bake_precision_strict(false);

            // a short bake: the base score is the runtime's, the mask learns the training records
            let chunks: Vec<Vec<u32>> = (0..10).map(|i| ids(32, 0x77 + i)).collect();
            // Q4T_KEEP=<dir>: the model and the bake's checkpoints stay there, for the CLI's export and fold
            let keep = std::env::var("Q4T_KEEP").ok();
            if let Some(k) = &keep {
                std::fs::create_dir_all(k).unwrap();
                std::fs::copy(dir.join("m.cmf"), format!("{k}/tiny.cmf")).unwrap();
            }
            let hy = BakeHyper { steps_a: 40, eval_every: 20, lr_a: 0.05, mask_init: 4.0, tau: 0.001, soft_fold: true, checkpoint_dir: keep.clone(), ..Default::default() };
            let mut lines = Vec::new();
            let rep = skill_bake_q4(&model, &chunks, 2, &hy, |l| {
                eprintln!("{l}");
                lines.push(l.to_string());
            })
            .unwrap();
            let host: f64 = chunks[..2].iter().map(|c| host_nll(&model, c).iter().sum::<f64>()).sum::<f64>() / (2.0 * 31.0);
            assert!((rep.base.ppl.ln() - host).abs() < tol, "base score {} against the runtime's {}", rep.base.ppl.ln(), host);
            assert_eq!(rep.logits.len(), LAYERS);
            assert!(rep.checkpoints.len() == 2 && rep.logits.iter().all(|r| r.len() == e1 * INTER && r.iter().all(|x| x.is_finite())));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
