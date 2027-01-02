//! Exact text-only Qwen3.8-Flash-Next (`qwen4_exp`) stack.
//!
//! The implementation deliberately composes `QTensor` projections instead
//! of owning backend-specific buffers.  Consequently q4tp weights use the
//! same CPU/Vulkan/DX12/Metal kernels, resident arena and expert LRU as every
//! other CMF model; weights that do not fit VRAM remain mmap-backed in RAM.

use crate::linear_core::{GdnCfg, GdnWeights, gdn_forward, gdn_forward_batch};
use crate::loader::{Overlay, build_ffn_at, load_f32, load_matrix};
use crate::pipeline::{FfnKind, MoeFfn, dense_ffn, moe_ffn_batch_after, moe_ffn_experts, moe_ffn_route};
use crate::pool::Pool;
use crate::qtensor::QTensor;
use crate::qwen4_loop::{KvPolicy, LoopAdapter};
use cortiq_core::{CmfError, CmfModel, LayerType, ModelArch, Qwen4ExpConfig, TensorDtype};
use std::cmp::Ordering;
use std::sync::Arc;

#[cfg(feature = "cuda")]
#[path = "qwen4_talks.rs"]
mod talks;

/// `cortiq skill bake` for this family: a gain per expert neuron, trained on a CUDA card.
#[path = "qwen4_bake.rs"]
pub mod bake;

const PRIME_1: u64 = 10_007;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;

pub struct GatedResidual {
    pub(crate) norm: Vec<f32>,
    pub(crate) down: QTensor,
    pub(crate) up: QTensor,
    pub(crate) inject: Option<QTensor>,
    /// Directory indices of the same three matrices: the device frame binds
    /// the file bytes directly (f16/f32/q8_2f), the host path keeps the
    /// dequantized `QTensor` views above.
    down_idx: Option<usize>,
    up_idx: Option<usize>,
    inject_idx: Option<usize>,
}

/// Directory indices of every skeleton matrix the device frame binds for
/// one layer. `None` when a tensor is missing from the file: the device
/// path then stays off and the host path runs as before.
struct LayerIdx {
    /// qkv, z, a, b, out
    gdn: Option<[usize; 5]>,
    /// q, k, v, o, index_qk
    qsa: Option<[usize; 5]>,
    /// key_proj, value_proj
    ple: Option<(usize, usize)>,
    router: usize,
    shared_gate: Option<usize>,
}

pub struct QsaWeights {
    pub(crate) q_proj: QTensor,
    pub(crate) k_proj: QTensor,
    pub(crate) v_proj: QTensor,
    pub(crate) o_proj: QTensor,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) index_qk: QTensor,
    pub(crate) index_q_norm: Vec<f32>,
    pub(crate) index_k_norm: Vec<f32>,
}

pub struct PleWeights {
    shards: Vec<QTensor>,
    rows_per_shard: usize,
    row_dim: usize,
    pub(crate) key_proj: QTensor,
    pub(crate) value_proj: QTensor,
    pub(crate) norm_key: Vec<f32>,
    pub(crate) norm_query: Vec<f32>,
    pub(crate) norm_conv: Vec<f32>,
    pub(crate) conv: Vec<f32>,
    multipliers: Vec<i64>,
    vocab_sizes: Vec<i64>,
    offsets: Vec<i64>,
}

pub enum Mixer {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

/// A latent MoE layer (Edge0): the routed experts read and write a
/// `dim`-wide copy of the token. Expert `e` belongs to group `labels[e]`;
/// group `g` reads `D_g · x` (rows `g·dim..(g+1)·dim` of `down`) and its
/// experts' weighted outputs go back through `U_g` (columns
/// `g·dim..(g+1)·dim` of `up`), so the layer's routed part is
/// `U · concat_g(Σ_{e ∈ g} w_e · E_e(D_g · x))`. The shared expert and the
/// router work at full width as in the base model.
pub struct Latent {
    /// D: `[groups·dim, hidden]`.
    pub(crate) down: QTensor,
    /// U: `[hidden, groups·dim]`.
    pub(crate) up: QTensor,
    /// The group of every routed expert.
    pub(crate) labels: Vec<u8>,
    pub(crate) dim: usize,
    pub(crate) groups: usize,
    pub(crate) down_idx: Option<usize>,
    pub(crate) up_idx: Option<usize>,
}

impl Latent {
    fn load(model: &Arc<CmfModel>, prefix: &str, n_experts: usize, hidden: usize) -> Result<Option<Self>, CmfError> {
        let dn = format!("{prefix}mlp.latent_down.weight");
        if model.tensor(&dn).is_none() {
            return Ok(None);
        }
        let un = format!("{prefix}mlp.latent_up.weight");
        let ln = format!("{prefix}mlp.latent_groups");
        let down = t(model, &dn)?;
        let up = t(model, &un)?;
        let labels = model.tensor_bytes(&ln).map_err(|_| err(format!("{ln} missing")))?.to_vec();
        if labels.len() != n_experts {
            return Err(err(format!("{ln}: {} labels for {n_experts} experts", labels.len())));
        }
        let groups = labels.iter().copied().max().map_or(0, |g| g as usize + 1);
        if groups == 0 || down.rows() % groups != 0 {
            return Err(err(format!("{dn}: {} rows do not split into {groups} groups", down.rows())));
        }
        let dim = down.rows() / groups;
        if down.cols() != hidden || up.rows() != hidden || up.cols() != groups * dim {
            return Err(err(format!(
                "{prefix}: latent D {}x{} / U {}x{} do not fit hidden {hidden}, {groups} groups of {dim}",
                down.rows(),
                down.cols(),
                up.rows(),
                up.cols()
            )));
        }
        Ok(Some(Self {
            down,
            up,
            labels,
            dim,
            groups,
            down_idx: model.tensor_index(&dn),
            up_idx: model.tensor_index(&un),
        }))
    }
}

/// The host latent MoE of one token (see [`Latent`]): the base model's
/// routing and shared expert, the routed experts between D and U.
pub(crate) fn latent_moe(m: &MoeFfn, lat: &Latent, x: &[f32], pool: Option<&crate::pool::Pool>) -> Vec<f32> {
    let r = moe_ffn_route(m, x, pool, None);
    let (dim, gl) = (lat.dim, lat.groups * lat.dim);
    let mut used = vec![false; lat.groups];
    for &e in &r.idx {
        used[lat.labels[e] as usize] = true;
    }
    let mut xl = vec![0f32; gl];
    lat.down.matvec(x, &mut xl, pool);
    let mut acc = vec![0f32; gl];
    for &e in &r.idx {
        let w = r.p[e] / r.wsum * m.per_expert_scale.as_ref().map_or(1.0, |v| v[e]);
        let g = lat.labels[e] as usize;
        let y = dense_ffn(&m.experts[e], &xl[g * dim..(g + 1) * dim], pool);
        for (a, v) in acc[g * dim..(g + 1) * dim].iter_mut().zip(&y) {
            *a += w * v;
        }
    }
    let mut out = vec![0f32; lat.up.rows()];
    lat.up.matvec(&acc, &mut out, pool);
    if let Some((se, gate)) = &m.shared {
        let so = dense_ffn(se, x, pool);
        let g = gate.as_ref().map_or(1.0, |gate| {
            let mut gl = [0.0f32; 1];
            gate.matvec(x, &mut gl, pool);
            1.0 / (1.0 + (-gl[0]).exp())
        });
        for (o, s) in out.iter_mut().zip(&so) {
            *o += g * s;
        }
    }
    let _ = used;
    out
}

pub struct Layer {
    pub(crate) attn_hc: GatedResidual,
    pub(crate) mlp_hc: GatedResidual,
    pub(crate) mixer: Mixer,
    pub(crate) moe: MoeFfn,
    pub(crate) ple: Option<PleWeights>,
    /// Directory triples for the 512 routed experts.  The dynamic GPU cache
    /// binds by directory index; keeping the table beside the layer avoids
    /// rebuilding 24,576 triples on every token.
    expert_ids: Vec<(usize, usize, usize)>,
    /// Qwen carries one gated shared expert per layer. It has the same
    /// geometry as a routed expert but owns a pinned cache line, exactly as
    /// the established dynamic DSV4 pool does for its shared branch.
    shared_ids: Option<(usize, usize, usize)>,
    idx: Option<LayerIdx>,
    /// The latent D/U pair of an Edge0 layer (None: experts at full width).
    pub(crate) latent: Option<Latent>,
    /// The host's read-ahead, where the file is larger than the RAM.
    ahead: Option<Arc<crate::moe_read::Ahead>>,
}

impl Layer {
    /// (routed experts, intermediate width of one) — `(0, 0)` for a layer
    /// without experts.
    pub fn expert_geometry(&self) -> (usize, usize) {
        let inter = self.moe.experts.first().map_or(0, |d| d.gate_proj.rows());
        (self.moe.experts.len(), inter)
    }

    /// Ask for matrices the host is about to read; the bytes the page cache did not hold.
    fn ask<'a>(&self, qs: impl IntoIterator<Item = &'a QTensor>) -> usize {
        self.ahead.as_ref().map_or(0, |a| a.ask(qs))
    }

    /// Ask for the experts this layer is likely to pick: its routing of the state the layer below starts its own
    /// experts with. Three in four are right, and the disk reads them while the pool is busy below.
    fn guess(&self, hyper: &[f32], cfg: &Cfg, pool: Option<&Pool>) {
        let Some(ahead) = self.ahead.as_ref().filter(|a| a.guesses()) else { return };
        let (x, _) = hc_mix(&self.mlp_hc, hyper, cfg, pool);
        let mut score = vec![0.0f32; self.moe.router.rows()];
        self.moe.router.matvec(&x, &mut score, pool);
        let mut idx: Vec<usize> = (0..score.len()).collect();
        idx.sort_unstable_by(|&a, &b| score[b].total_cmp(&score[a]));
        idx.truncate(self.moe.top_k);
        ahead.maybe(crate::moe_read::experts(&self.moe, &idx));
    }

    /// Zero-shot lookahead from the previous layer's MoE input `x2`: score this
    /// layer's router on the CPU (~40 us), take the top `k_pred` experts, and
    /// push the ones not currently resident in the GPU arena into `out`.
    fn guess_cold_from_x2(
        &self,
        x2: &[f32],
        slot_for: &[u32],
        layer_idx: usize,
        n_experts: usize,
        k_pred: usize,
        scores: &mut Vec<f32>,
        idx: &mut Vec<usize>,
        out: &mut Vec<usize>,
    ) {
        let rows = self.moe.router.rows().min(self.moe.experts.len());
        if rows == 0 || k_pred == 0 {
            return;
        }
        scores.clear();
        scores.resize(self.moe.router.rows(), 0.0);
        self.moe.router.matvec(x2, scores, None);
        idx.clear();
        idx.extend(0..rows);
        let k = k_pred.min(rows);
        if k < rows {
            idx.select_nth_unstable_by(k - 1, |&a, &b| scores[b].total_cmp(&scores[a]));
            idx.truncate(k);
        }
        idx.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let base = layer_idx * n_experts;
        for &e in idx.iter() {
            if base + e < slot_for.len() && slot_for[base + e] == u32::MAX {
                out.push(e);
            }
        }
    }

    /// The matrices every token reads before the layer's experts.
    fn dense(&self) -> Vec<&QTensor> {
        let mixer = match &self.mixer {
            Mixer::Gdn(w) => vec![&w.in_proj_qkv, &w.in_proj_z, &w.out_proj],
            Mixer::Qsa(w) => vec![&w.index_qk, &w.q_proj, &w.k_proj, &w.v_proj, &w.o_proj],
        };
        let hc = [&self.attn_hc, &self.mlp_hc].into_iter().flat_map(|h| [&h.down, &h.up]);
        let shared = self.moe.shared.iter().flat_map(|(d, gate)| [&d.gate_proj, &d.up_proj, &d.down_proj].into_iter().chain(gate));
        hc.chain(mixer).chain([&self.moe.router]).chain(shared).collect()
    }
}

pub struct Globals {
    pub(crate) embed: QTensor,
    pub(crate) lm_head: QTensor,
    pub(crate) head_hc: GatedResidual,
    lm_head_idx: Option<usize>,
    /// The embedding table, re-read on the card by the MTP draft chain.
    embed_idx: Option<usize>,
    /// Every skeleton matrix the device frame reads, for the one-time
    /// upload-and-pin before the expert arena takes the rest of the card.
    skeleton_idxs: Vec<usize>,
    /// The recurrent-depth adapter (`qwen4_loop`) when the core layers run more than once per token; None is
    /// the stock forward. The pass count is the adapter's for as long as the stack lives: the state of an extra
    /// pass is only valid under the count it was written at.
    pub(crate) looped: Option<LoopAdapter>,
}

#[derive(Clone)]
pub struct Cfg {
    pub(crate) hidden: usize,
    pub(crate) hc: usize,
    pub(crate) eps: f64,
    pub(crate) n_heads: usize,
    pub(crate) n_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) rotary_dim: usize,
    pub(crate) index_heads: usize,
    pub(crate) index_kv_heads: usize,
    pub(crate) index_dim: usize,
    pub(crate) index_budget: usize,
    pub(crate) compress_ratio: usize,
    pub(crate) gdn: GdnCfg,
    ngram_size: usize,
    heads_per_ngram: usize,
    pub(crate) ple_kernel: usize,
    pub(crate) ple_dilation: usize,
    eos: u32,
}

#[derive(Default)]
struct QsaState {
    raw_keys: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

#[derive(Default)]
struct LayerState {
    gdn: Vec<f32>,
    qsa: QsaState,
    /// Chronological normalized PLE values, at most (kernel-1)*dilation rows.
    ple_history: Vec<f32>,
    ple_history_rows: usize,
}

pub struct State {
    hyper: Vec<f32>,
    layers: Vec<LayerState>,
    /// A looped stack under the per-loop cache: the core layers' state for the extra passes,
    /// `[pass - 1][layer - core_start]`. Pass `p` reads and writes set `p` alone, so it sees what pass `p` of
    /// the earlier tokens left; pass 0 and the layers outside the core use `layers`. Every set holds the same
    /// positions as `layers`. Empty without a loop and under the last-loop cache.
    loop_layers: Vec<Vec<LayerState>>,
    /// A looped token's anchor: the hyper state entering the core, which every extra pass starts from.
    loop_anchor: Vec<f32>,
    /// The hyper state the pass before left after the core's last layer.
    loop_prev: Vec<f32>,
    /// The last-loop cache: every core GDN layer's packed state as this token found it, `[layer - core_start]`.
    loop_keep: Vec<Vec<f32>>,
    token_history: Vec<u32>,
    gpu_pool: Option<QwenGpuPool>,
    pub pos: usize,
    /// Device-resident token path (`gpu_wgpu::qwen4`): the hyper state,
    /// GDN/QSA/PLE caches and the frame scratch live on the card.
    #[cfg(feature = "gpu")]
    dev: Option<crate::gpu_wgpu::qwen4::Dev>,
    /// Routed winners per layer from the previous token: the arena admits
    /// experts one token late, because the route is decided on the card
    /// and only read back with the cold list.
    picks_prev: Vec<Vec<usize>>,
    /// The device path refused once (setup or mid-token); stay on the host.
    device_off: bool,
    /// Positions the host-side caches (`layers`) hold. The device path
    /// advances `pos` and `token_history` but keeps its caches on the card,
    /// so after it turns off mid-sequence this lags `pos` and the host path
    /// replays the history first.
    host_pos: usize,
    /// The CUDA device path (`gpu_cuda::qwen4`): the whole stack on the card
    /// through cuBLAS, taken instead of the wgpu one under `CMF_GPU=cuda`.
    #[cfg(feature = "cuda")]
    cuda: Option<crate::gpu_cuda::qwen4::Dev>,
    /// The place on a card several conversations share (`talks`): `cuda` is then here for the length of a call.
    #[cfg(feature = "cuda")]
    seat: Option<talks::Seat>,
    /// While it has the shared card: that card and the place on it, to read other prompts beside its own.
    #[cfg(feature = "cuda")]
    place: Option<(Arc<talks::Card>, usize)>,
    /// The last logits of a prompt that was read beside another one (`talks::read_beside`).
    #[cfg(feature = "cuda")]
    read: Option<Vec<f32>>,
    /// The CUDA path refused (setup or mid-sequence); stay off it.
    cuda_off: bool,
    /// The images of the prompt this sequence started with (`qwen4_vision`): their rows replace the pads'
    /// embeddings and the prompt's positions turn by interleaved MRoPE, while the sequence holds that prompt
    /// (`Media::covers`). Kept through `reset`: a replay from position 0 sees them again.
    media: Option<std::sync::Arc<crate::qwen4_vision::Media>>,
    /// A prompt with images ran (part of) its positions on a path without them (only the CUDA path has them).
    media_lost: bool,
    /// How deep the MTP head drafts on the CUDA path, from what its drafts have been worth (`DraftDepth`).
    cuda_draft: DraftDepth,
    /// Whose drafts a round takes where the MTP head and the DFlash block are both loaded.
    #[cfg(feature = "cuda")]
    cuda_race: DraftRace,
    /// How deep the MTP head drafts on the Vulkan/wgpu path (`DraftDepth`).
    vk_draft: DraftDepth,
    /// Check mode (`CMF_QWEN_CUDA_CHECK=1`): the host path's own state over
    /// the same tokens, to compare every stage against.
    #[cfg(feature = "cuda")]
    cuda_ref: Option<Box<State>>,
    /// The copy cursor of the CUDA path's speculation rounds.
    #[cfg(feature = "cuda")]
    cuda_copy: CopyCur,
    #[cfg(feature = "gpu")]
    profile: Option<ExpertProfile>,
    /// The next device forward is a verify window: snapshot the recurrent
    /// state per token and return every token's logits in `window_rows`.
    verify_window: bool,
    window_rows: Option<WindowRows>,
    /// When the last speculative round ended (the host time between rounds, under the profiler).
    round_end: Option<std::time::Instant>,
    /// The wgpu cards this stack is cut over (`set_cards`; fewer than two: one card, this state's).
    #[cfg(feature = "gpu")]
    split_cards: Vec<usize>,
    /// The runs before this state's own, each on its card with a device state of its own (`forward_tokens_device`).
    #[cfg(feature = "gpu")]
    split: Vec<SplitSeg>,
    /// The layers of the model this state's device holds, when the stack is cut.
    #[cfg(feature = "gpu")]
    span: Option<(usize, usize)>,
    /// A run of a cut stack: where the hidden rows of the run before come from (a forward then starts from them
    /// instead of the embeddings, taking them when its first chain is submitted), whether this run hands its rows
    /// on instead of running the head, and the rows it left.
    #[cfg(feature = "gpu")]
    hyper_feed: Option<std::sync::mpsc::Receiver<Vec<f32>>>,
    #[cfg(feature = "gpu")]
    hyper_out: bool,
    #[cfg(feature = "gpu")]
    hyper_got: Option<Vec<f32>>,
    #[cfg(feature = "gpu")]
    mtp: Option<MtpHead>,
    mtp_tried: bool,
    /// Every routed expert of every layer holds an arena slot (a model cut
    /// to fit the card, `moe-defrag --keep`): no winner can be cold, so a
    /// whole token, prompt chunks included, goes out as one chained
    /// submission instead of one fenced frame per layer.
    #[cfg(feature = "gpu")]
    resident_all: bool,
    /// A prompt chunk still running on the card (resident mode): its
    /// readback is collected when the next chunk has been submitted, so the
    /// card works while the host encodes. Drained before anything reads
    /// device results.
    #[cfg(feature = "gpu")]
    inflight: Option<crate::gpu_wgpu::qwen4::Pending>,
    /// This sequence's routing so far, `[layer][expert]` winner counts: the prompt's own
    /// narrow bundle of experts, and the pack router's signal (`prompt_done`).
    #[cfg(feature = "gpu")]
    route_hist: Vec<u32>,
    #[cfg(feature = "gpu")]
    route_tokens: usize,
    /// `route_hist` when the φ dump last wrote a window (`CMF_QWEN_PHI_DUMP`).
    #[cfg(feature = "gpu")]
    phi_last: Vec<u32>,
    #[cfg(feature = "gpu")]
    phi_last_tokens: usize,
    /// `route_hist` / `route_tokens` at the last request-phase boundary
    /// (`CMF_QWEN_ROUTE_ROWS`); `row_gen`: the prompt is done, decode routing accrues.
    #[cfg(feature = "gpu")]
    row_snap: Vec<u32>,
    #[cfg(feature = "gpu")]
    row_snap_tokens: usize,
    #[cfg(feature = "gpu")]
    row_gen: bool,
    /// The expert core (`CMF_QWEN_CORE`) is pinned in the arena.
    #[cfg(feature = "gpu")]
    core_pinned: bool,
    /// The expert packs of `CMF_QWEN_PACKS`, read on first use (inner None: none).
    #[cfg(feature = "gpu")]
    packs: Option<Option<PackSet>>,
    /// Decode keeps its routing to the arena's experts (`CMF_QWEN_MASK=1`, set after a
    /// prompt by `prompt_done`): no cold winner, the whole token chained as on a resident
    /// model. The next prompt is exact again.
    #[cfg(feature = "gpu")]
    masked: bool,
    /// A copy round's frame (`CMF_QWEN_COPY_FRAME`): the next device forward may take more
    /// than `TMAX` tokens under the mask, through the prompt-frame kernels.
    #[cfg(feature = "gpu")]
    copy_frame: bool,
    /// That frame verifies drafts: checkpoint the recurrent state first and bring every
    /// row's argmax back in `frame_ids` (megabytes of rows stay on the card).
    #[cfg(feature = "gpu")]
    frame_check: bool,
    #[cfg(feature = "gpu")]
    frame_ids: Option<Vec<u32>>,
    /// Tokens the copy rounds in a row gave with every draft accepted: how far the copy has
    /// held is how far the next round trusts it (a frame's size).
    #[cfg(feature = "gpu")]
    copy_run: usize,
    /// Tokens the request still takes after the one in hand (`set_draft_budget`).
    #[cfg(feature = "gpu")]
    draft_budget: usize,
    /// The temperature the block drafter's drafts are drawn at (`set_draft_draw`); 0: the best of each row. And the
    /// numbers they are drawn with, apart from the sampler's.
    #[cfg(feature = "gpu")]
    draft_draw: f32,
    /// What the request's draws ask of a row, where a card may cut it (`set_top_ask`).
    #[cfg(feature = "cuda")]
    top_ask: Option<crate::gpu_cuda::qwen4::TopAsk>,
    /// Its penalties, for the rows a card cuts, and the text whose tokens `marks` holds.
    #[cfg(feature = "cuda")]
    top_pen: Option<crate::gpu_cuda::qwen4::Penalty>,
    #[cfg(feature = "cuda")]
    top_text: Vec<u32>,
    #[cfg(feature = "cuda")]
    draft_rng: crate::sampler::SplitMix64,
    /// The caller samples the next forward greedily and reads nothing else of its row
    /// (`set_greedy_argmax`): the wgpu path may bring back the argmax alone.
    #[cfg(feature = "gpu")]
    greedy_argmax: bool,
    /// The token that forward picked on the card (`take_greedy_id`).
    #[cfg(feature = "gpu")]
    greedy_id: Option<u32>,
    /// The position whose final hyper state the device's `r_last` holds (`Dev::keep_r`):
    /// the last forward's last row, or a window's last accepted one. None when the last
    /// forward kept none (a prompt chunk without the draft head's fill, a run of a cut
    /// stack that hands its rows on).
    #[cfg(feature = "gpu")]
    r_last_pos: Option<usize>,
}

/// Summed wall time and count of expert uploads (every thread), for the
/// per-token profile line: against the admission wall time it says whether
/// the uploads overlap.
pub(crate) static FILL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static FILL_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Wall time of the parallel fill sections (against FILL_NS: their overlap).
pub(crate) static FILLS_WALL_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// An expert's (gate, up, down) bytes straight from the model's mapping.
#[cfg(feature = "gpu")]
fn expert_slices(model: &CmfModel, t: (usize, usize, usize)) -> Option<[&[u8]; 3]> {
    let bytes = model.primary_bytes();
    let part = |i: usize| -> Option<&[u8]> {
        let e = model.tensors.get(i)?;
        let abs = model.entry_abs_offset(e)?;
        bytes.get(abs..abs + e.nbytes as usize)
    };
    Some([part(t.0)?, part(t.1)?, part(t.2)?])
}

/// `CMF_QWEN_FILL_TRACE=1`: one line per admission (caller, layer, expert, slot).
fn fill_trace() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("CMF_QWEN_FILL_TRACE").as_deref() == Ok("1"))
}

pub(crate) struct QwenGpuPool {
    /// Layers whose remap is encoded in a frame that has not run yet: no
    /// admission may evict their experts until that frame is done.
    pub(crate) hold_layers: [Option<usize>; 2],
    /// The last `staging` slots never enter the LRU: a frame's cold winners
    /// are uploaded there (token slot × rank) and read by the next frame's
    /// cold pass, so no admission or eviction can touch them in between.
    staging_base: usize,
    staging: usize,
    /// The pinned staging ring admissions go through (flushed before every
    /// frame submit); None uploads directly.
    #[cfg(feature = "gpu")]
    stager: Option<crate::gpu_wgpu::qwen4::Stager>,
    /// The host-heap tier admissions copy from by DMA (`HostTier`); None
    /// uploads through `write_buffer` (or the staging ring).
    #[cfg(feature = "gpu")]
    pub(crate) tier: Option<Arc<crate::gpu_wgpu::qwen4::HostTier>>,
    /// Persistent workers for the admission copies (`CMF_QWEN_ADMIT_THREADS`,
    /// default 16; 0 spawns scoped threads per batch as before).
    admit_pool: Option<Arc<Pool>>,
    /// The host tiers behind this arena (RAM tier, then the file), set by
    /// the device path; None reads experts straight from the memory map.
    pub(crate) store: Option<Arc<crate::expert_store::ExpertStore>>,
    /// The bank's expert layout (q4tp, q2tp gate/up, or mxfp4).
    #[cfg(feature = "gpu")]
    pub(crate) codec: crate::gpu_wgpu::MoeBankCodec,
    pub(crate) segment_slots: usize,
    floor: usize,
    n_experts: usize,
    fetch_quota: usize,
    fetch_min_seen: u16,
    fetch_max_env: &'static str,
    fetch_min_env: &'static str,
    owner: Vec<Option<(usize, usize)>>,
    /// Qwen has one fixed expert count on every layer.  A dense
    /// `[layer][expert]` map avoids hundreds of hash lookups per layer and
    /// makes clearing/rebuilding the cache allocation-free.
    slot_for: Vec<u32>,
    shared_slot: Vec<u32>,
    seen: Vec<u16>,
    seen_epoch: Vec<u32>,
    /// Reverse-filled so `pop()` preserves the old 0,1,2... allocation
    /// order while avoiding an O(capacity) `position(None)` scan per fill.
    free: Vec<usize>,
    occupancy: Vec<usize>,
    last: Vec<u64>,
    clock: u64,
    /// `[layer][expert]`: experts no admission may evict (the shared core, `set_pins`).
    pin: Vec<bool>,
    /// Slots `ensure_layer` admitted (a streamed prompt's whole-bank sweep), oldest first:
    /// the transient window the next layers of the sweep take their slots from, so the
    /// resident working set of the layers ahead survives the sweep.
    sweep_slots: Vec<usize>,
    /// Per slot: `layer * n_experts + expert + 1` of the sweep admission that owns it, 0 = none.
    sweep_of: Vec<u32>,
}

/// An admission whose serial bookkeeping is complete but whose reserved
/// expert fills have not run yet.
///
/// This is deliberately a narrow, consuming lease over [`QwenGpuPool`].  A
/// caller may use [`Self::cold_ids`] only to overlap discardable host work
/// with the fills.  It must call [`Self::finish`] before using any slot: a
/// failed upload invalidates the whole admission and returns `None`.  Dropping
/// an unfinished lease removes its unfilled reservations, so no stale logical
/// slot can escape an abandoned overlap attempt.
#[cfg(feature = "gpu")]
#[must_use = "a pending admission must be finished or deliberately dropped"]
pub(crate) struct QwenGpuPendingEnsure<'pool, 'input> {
    pool: Option<&'pool mut QwenGpuPool>,
    model: &'input Arc<CmfModel>,
    picks: &'input [usize],
    triples: &'input [(usize, usize, usize)],
    layer: usize,
    base: usize,
    shared_slot: u32,
    plan: Vec<(usize, usize)>,
}

#[cfg(feature = "gpu")]
impl QwenGpuPendingEnsure<'_, '_> {
    /// Routed picks which are definitely absent after reservation.  The
    /// order is the caller's route order, including any duplicate input, so
    /// it can be compared directly to the completed remap.
    pub(crate) fn cold_ids(&self) -> Option<Vec<usize>> {
        let pool = self.pool.as_deref()?;
        cold_picks_from_slots(&pool.slot_for, self.base, pool.n_experts, self.picks)
    }

    /// Complete the reserved fills and return the same remap contract as
    /// [`QwenGpuPool::ensure`].  This consumes the lease, ending its mutable
    /// borrow of the pool before the caller submits uploads or encodes a
    /// frame.
    pub(crate) fn finish(self) -> Option<(Vec<u32>, u32)> {
        self.finish_inner(false)
            .map(|(remap, shared_slot, _)| (remap, shared_slot))
    }

    /// Complete the fills and submit any staged uploads before returning the
    /// remap. This is for a caller whose next operation is a separate DSV4
    /// frame rather than the generic Qwen frame that normally flushes itself.
    /// The upload queue is flushed even when an admitted fill failed, matching
    /// MiniCPM tail's existing failed-admission cleanup contract.
    pub(crate) fn finish_and_flush(self) -> Option<(Vec<u32>, u32, usize)> {
        self.finish_inner(true)
    }

    fn finish_inner(mut self, flush_uploads: bool) -> Option<(Vec<u32>, u32, usize)> {
        // Taking the pool makes `Drop` a no-op. From this point this method
        // owns the same cleanup responsibility as the old monolithic
        // `ensure` implementation.
        let pool = self.pool.take()?;
        let model = self.model;
        let triples = self.triples;
        let layer = self.layer;
        let base = self.base;
        let shared_slot = self.shared_slot;
        let plan = std::mem::take(&mut self.plan);
        // phase 2: the uploads, in parallel (they were one after another:
        // at a 12 GB budget that was the larger half of every token)
        let ok = pool.run_fills(model, layer, &plan, triples, false);
        let mut failed = false;
        for (&(slot, e), ok) in plan.iter().zip(&ok) {
            if !ok {
                pool.owner[slot] = None;
                pool.slot_for[base + e] = u32::MAX;
                pool.occupancy[layer] = pool.occupancy[layer].saturating_sub(1);
                pool.free.push(slot);
                failed = true;
            }
        }
        let result = if failed || triples.len() != pool.n_experts {
            None
        } else {
            let remap = pool.slot_for[base..base + pool.n_experts].to_vec();
            Some((remap, shared_slot, pool.segment_slots))
        };
        if flush_uploads {
            pool.flush_uploads();
        }
        result
    }
}

#[cfg(feature = "gpu")]
impl Drop for QwenGpuPendingEnsure<'_, '_> {
    fn drop(&mut self) {
        let Some(pool) = self.pool.as_deref_mut() else {
            return;
        };
        // A lease can be discarded after its caller has started speculative
        // CPU work but before any GPU bytes were written. Clear only the
        // reservations still owned by this exact plan; an old evicted expert
        // remains absent rather than being incorrectly remapped to bytes it
        // no longer owns.
        for &(slot, expert) in &self.plan {
            let Some(key) = self.base.checked_add(expert) else {
                continue;
            };
            if pool.owner.get(slot).copied().flatten() == Some((self.layer, expert))
                && pool.slot_for.get(key) == Some(&(slot as u32))
            {
                pool.owner[slot] = None;
                pool.slot_for[key] = u32::MAX;
                if let Some(occupancy) = pool.occupancy.get_mut(self.layer) {
                    *occupancy = occupancy.saturating_sub(1);
                }
                pool.free.push(slot);
            }
        }
    }
}

/// Select misses from a post-reservation logical slot map in the exact route
/// order.  Kept pure so an overlap caller can validate its optimistic host
/// work without opening a GPU device.
#[cfg(feature = "gpu")]
fn cold_picks_from_slots(
    slot_for: &[u32],
    base: usize,
    n_experts: usize,
    picks: &[usize],
) -> Option<Vec<usize>> {
    let slots = slot_for.get(base..base.checked_add(n_experts)?)?;
    let mut cold = Vec::with_capacity(picks.len());
    for &expert in picks {
        let slot = *slots.get(expert)?;
        if slot == u32::MAX {
            cold.push(expert);
        }
    }
    Some(cold)
}

/// Parse a bounded pool percentage without allowing a malformed operator
/// knob to turn into an unbounded allocation.  Kept pure so the Qwen and GLM
/// policies can be regression-tested without initializing a GPU adapter.
fn bounded_pool_pct(raw: Option<&str>, default: usize, min: usize, max: usize) -> usize {
    raw.and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
        .clamp(min, max)
}

fn bounded_pool_slots(raw: Option<&str>, safe: usize, cap_override: bool) -> usize {
    let floor = if cap_override { safe.min(8) } else { 8 };
    raw.and_then(|v| v.parse::<usize>().ok())
        .map(|v| if cap_override { v.min(safe) } else { v })
        .unwrap_or(safe)
        .max(floor)
}

/// Divide a resident arena only over layers that can actually reach it.
///
/// `floor` counts every owner, including a layer's pinned shared expert.  Do
/// not round this up: when a deliberately small operator-provided arena has
/// fewer slots than active layers, a larger floor would promise more protected
/// slots than exist and turn the fallback into an accidental global policy.
/// The caller's normal own-layer/global fallbacks still make progress at zero.
fn active_layer_floor(capacity: usize, active_layers: usize) -> usize {
    capacity / active_layers.max(1)
}

/// The positions the sequence has taken (the next token's position).
pub(crate) fn position(state: &State) -> usize {
    state.pos
}

impl State {
    pub fn new(n_layers: usize) -> Self {
        Self {
            hyper: Vec::new(),
            layers: (0..n_layers).map(|_| LayerState::default()).collect(),
            loop_layers: Vec::new(),
            loop_anchor: Vec::new(),
            loop_prev: Vec::new(),
            loop_keep: Vec::new(),
            token_history: Vec::new(),
            gpu_pool: None,
            pos: 0,
            #[cfg(feature = "gpu")]
            dev: None,
            picks_prev: vec![Vec::new(); n_layers],
            device_off: false,
            host_pos: 0,
            #[cfg(feature = "cuda")]
            cuda: None,
            #[cfg(feature = "cuda")]
            seat: None,
            #[cfg(feature = "cuda")]
            place: None,
            #[cfg(feature = "cuda")]
            read: None,
            cuda_off: false,
            media: None,
            media_lost: false,
            cuda_draft: DraftDepth::default(),
            #[cfg(feature = "cuda")]
            cuda_race: DraftRace::default(),
            vk_draft: DraftDepth::default(),
            #[cfg(feature = "cuda")]
            cuda_ref: None,
            #[cfg(feature = "cuda")]
            cuda_copy: CopyCur::default(),
            #[cfg(feature = "gpu")]
            profile: None,
            verify_window: false,
            window_rows: None,
            round_end: None,
            #[cfg(feature = "gpu")]
            split_cards: Vec::new(),
            #[cfg(feature = "gpu")]
            split: Vec::new(),
            #[cfg(feature = "gpu")]
            span: None,
            #[cfg(feature = "gpu")]
            hyper_feed: None,
            #[cfg(feature = "gpu")]
            hyper_out: false,
            #[cfg(feature = "gpu")]
            hyper_got: None,
            #[cfg(feature = "gpu")]
            mtp: None,
            mtp_tried: false,
            #[cfg(feature = "gpu")]
            resident_all: false,
            #[cfg(feature = "gpu")]
            inflight: None,
            #[cfg(feature = "gpu")]
            route_hist: Vec::new(),
            #[cfg(feature = "gpu")]
            route_tokens: 0,
            #[cfg(feature = "gpu")]
            phi_last: Vec::new(),
            #[cfg(feature = "gpu")]
            phi_last_tokens: 0,
            #[cfg(feature = "gpu")]
            row_snap: Vec::new(),
            #[cfg(feature = "gpu")]
            row_snap_tokens: 0,
            #[cfg(feature = "gpu")]
            row_gen: false,
            #[cfg(feature = "gpu")]
            core_pinned: false,
            #[cfg(feature = "gpu")]
            packs: None,
            #[cfg(feature = "gpu")]
            masked: false,
            #[cfg(feature = "gpu")]
            copy_frame: false,
            #[cfg(feature = "gpu")]
            frame_check: false,
            #[cfg(feature = "gpu")]
            frame_ids: None,
            #[cfg(feature = "gpu")]
            copy_run: 0,
            #[cfg(feature = "gpu")]
            draft_budget: usize::MAX,
            #[cfg(feature = "gpu")]
            draft_draw: 0.0,
            #[cfg(feature = "cuda")]
            top_ask: None,
            #[cfg(feature = "cuda")]
            top_pen: None,
            #[cfg(feature = "cuda")]
            top_text: Vec::new(),
            #[cfg(feature = "cuda")]
            draft_rng: crate::sampler::SplitMix64::from_entropy(),
            #[cfg(feature = "gpu")]
            greedy_argmax: false,
            #[cfg(feature = "gpu")]
            greedy_id: None,
            #[cfg(feature = "gpu")]
            r_last_pos: None,
        }
    }

    /// The next forward's row goes to a plain argmax and nowhere else (temperature 0,
    /// no penalties, no dump, no confidence): a single-token wgpu decode then reduces
    /// it on the card and returns only the id (`take_greedy_id`), not the logits. The
    /// caller turns it off after that forward. `CMF_QWEN_DEV_ARGMAX=0` ignores it.
    pub fn set_greedy_argmax(&mut self, on: bool) {
        #[cfg(feature = "gpu")]
        {
            self.greedy_argmax = on;
            self.greedy_id = None;
        }
        #[cfg(not(feature = "gpu"))]
        let _ = on;
    }

    /// The id the last forward picked on the card under `set_greedy_argmax`; None when
    /// it returned logits as usual (another path ran it, or it declined).
    pub fn take_greedy_id(&mut self) -> Option<u32> {
        #[cfg(feature = "gpu")]
        {
            self.greedy_id.take()
        }
        #[cfg(not(feature = "gpu"))]
        None
    }

    /// Whether other conversations answer on the same card just now (`qwen4_talks`); without drafts one alone counts too: the
    /// card then cuts its row down to the few values a draw needs, where the host went through all 248,320 with the card
    /// waiting (0.8 ms a token beside an A100).
    pub(crate) fn beside_others(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.seat.as_ref().is_some_and(|s| s.beside(no_drafts()));
        #[cfg(not(feature = "cuda"))]
        false
    }

    /// How many more tokens the request takes after the one in hand: a copy frame drafts
    /// no further (a window's seven drafts overshoot by little, a frame's would not).
    #[cfg(feature = "gpu")]
    pub fn set_draft_budget(&mut self, n: usize) {
        self.draft_budget = n;
    }

    /// The request samples at `temperature`, and its draws take the shares a draft came from into account
    /// (`SpecPick`): the block drafter's drafts are then drawn as well, at a part of that temperature
    /// (`CMF_QWEN_DRAFT_DRAW=<part>`, 0: never). A request with a seed of its own keeps the best drafts: its text is
    /// then the one the seed gives without a drafter. `None`: the best drafts.
    #[cfg(feature = "gpu")]
    pub fn set_draft_draw(&mut self, temperature: Option<f32>, seeded: bool) {
        static PART: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let set = *PART.get_or_init(|| std::env::var("CMF_QWEN_DRAFT_DRAW").ok().and_then(|v| v.trim().parse().ok()));
        let part = if seeded { 0.0 } else { set.unwrap_or(0.4).max(0.0) };
        self.draft_draw = temperature.map_or(0.0, |t| t.min(2.0) * part);
    }

    /// The request's draws need no more of a row than its largest values and the row's sum (`sampler::cuts_rows`), at
    /// `temperature`, with the tokens of `barred` left out: a CUDA card then sends those down instead of the rows.
    /// `penalties`: the repetition and the presence penalty and the text they go by, put on the rows before the cut.
    #[cfg(feature = "cuda")]
    pub fn set_top_ask(&mut self, globals: &Globals, temperature: Option<f32>, barred: &[u32], penalties: Option<(f32, f32, &[u32])>) {
        self.follow_text(globals.lm_head.rows(), penalties.filter(|_| temperature.is_some()));
        self.top_ask = temperature.filter(|_| barred.len() <= 4).map(|temperature| crate::gpu_cuda::qwen4::TopAsk {
            temperature,
            bar: std::array::from_fn(|i| barred.get(i).map_or(-1, |&t| t as i32)),
        });
    }

    /// The marks of the text's tokens in `top_pen`: those since the last call, all of them for another text.
    #[cfg(feature = "cuda")]
    fn follow_text(&mut self, vocab: usize, penalties: Option<(f32, f32, &[u32])>) {
        let Some((repetition, presence, text)) = penalties else {
            self.top_pen = None;
            return;
        };
        let words = vocab.div_ceil(32);
        let pen = match &mut self.top_pen {
            Some(p) if p.marks.len() == words && text.starts_with(&self.top_text) => p,
            old => {
                self.top_text.clear();
                old.insert(crate::gpu_cuda::qwen4::Penalty { repetition, presence, marks: Arc::new(vec![0; words]), held: Vec::new() })
            }
        };
        (pen.repetition, pen.presence) = (repetition, presence);
        let new = &text[self.top_text.len()..];
        if !new.is_empty() {
            let marks = Arc::make_mut(&mut pen.marks);
            for &t in new.iter().filter(|&&t| (t as usize) < vocab) {
                marks[t as usize / 32] |= 1 << (t % 32);
            }
            self.top_text.extend_from_slice(new);
        }
    }

    pub(crate) fn reset(&mut self) {
        #[cfg(feature = "gpu")]
        if let Some(p) = self.inflight.take() {
            let _ = p.wait();
        }
        self.hyper.clear();
        self.token_history.clear();
        self.pos = 0;
        self.host_pos = 0;
        #[cfg(feature = "cuda")]
        {
            self.cuda_copy = CopyCur::default();
        }
        #[cfg(feature = "gpu")]
        {
            if self.row_gen {
                route_row("gen", &self.route_hist, self.route_tokens, &mut self.row_snap, &mut self.row_snap_tokens);
                self.row_gen = false;
            }
            trace_flush();
            self.route_hist.iter_mut().for_each(|c| *c = 0);
            self.route_tokens = 0;
            self.phi_last.iter_mut().for_each(|c| *c = 0);
            self.phi_last_tokens = 0;
            self.row_snap.iter_mut().for_each(|c| *c = 0);
            self.row_snap_tokens = 0;
            // the draft head's context belongs to the sequence, its card state too
            self.r_last_pos = None;
            if let Some(h) = self.mtp.as_mut() {
                h.reset_context();
            }
        }
        for st in &mut self.layers {
            *st = LayerState::default();
        }
        // the extra passes' sets stand at the same position as `layers`: they start over with it
        for st in self.loop_layers.iter_mut().flatten() {
            *st = LayerState::default();
        }
        self.loop_anchor.clear();
        self.loop_prev.clear();
        self.loop_keep.iter_mut().for_each(Vec::clear);
    }
}

#[cfg(feature = "gpu")]
impl QwenGpuPool {
    pub(crate) fn create(
        model: &Arc<CmfModel>,
        inter: usize,
        hidden: usize,
        n_layers: usize,
        n_experts: usize,
        gu_q2: bool,
    ) -> Option<Self> {
        Self::create_with_policy(
            model,
            inter,
            hidden,
            n_layers,
            n_experts,
            crate::gpu_wgpu::MoeBankCodec::from_gu_q2(gu_q2),
            "CMF_QWEN_POOL_PCT",
            75,
            25,
            85,
            "CMF_QWEN_EXPERT_SLOTS",
            "CMF_QWEN_FETCH_MAX",
            "CMF_QWEN_FETCH_MIN_SEEN",
            None,
            0,
        )
    }

    /// The device token path sizes the arena itself: the skeleton is already
    /// resident and pinned, so the slot count is whatever the budget still
    /// holds after it and a cache reserve, not a percentage of the card.
    pub(crate) fn create_explicit(
        model: &Arc<CmfModel>,
        inter: usize,
        hidden: usize,
        n_layers: usize,
        n_experts: usize,
        gu_q2: bool,
        slots: usize,
        staging: usize,
    ) -> Option<Self> {
        Self::create_with_policy(
            model,
            inter,
            hidden,
            n_layers,
            n_experts,
            crate::gpu_wgpu::MoeBankCodec::from_gu_q2(gu_q2),
            "CMF_QWEN_POOL_PCT",
            75,
            25,
            85,
            "CMF_QWEN_EXPERT_SLOTS",
            "CMF_QWEN_FETCH_MAX",
            "CMF_QWEN_FETCH_MIN_SEEN",
            Some(slots),
            staging,
        )
        .map(|mut pool| {
            // Admissions go straight through the queue (`write_buffer`) by
            // default; CMF_QWEN_STAGE_MB=<n> puts them through a pinned
            // staging ring of n MB per buffer. Measured on an RTX 3090 with
            // the file in the page cache, the ring lost at every budget: the
            // card waited ~25 ms longer per 8-token prompt frame (prompt
            // ingest 48-49 -> 56-60 tok/s without it), and decode of a
            // 200-token story went 32.0/32.3 -> 33.6/34.0 tok/s at the full
            // card and 17.1/17.7 -> 19.5/19.4 at 12 GB (131 cold experts a
            // token). The ring was introduced on hosts whose page cache could
            // not hold the file; there it may still win.
            let stage_mb = std::env::var("CMF_QWEN_STAGE_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            pool.stager = crate::gpu_wgpu::qwen4::Stager::new(stage_mb);
            // Spawning a thread per expert and batch (mmap + munmap of its
            // stack) contends with the copies' own page faults on the
            // address-space lock: a pool of parked workers instead.
            let admit_threads = std::env::var("CMF_QWEN_ADMIT_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(16);
            pool.admit_pool = (admit_threads > 0).then(|| Arc::new(Pool::new(admit_threads)));
            // A cold expert costs the host hundreds of microseconds; the
            // device path admits on the first miss and fetches at least a
            // handful per layer and token. Both stay operator-tunable.
            pool.fetch_min_seen = std::env::var("CMF_QWEN_FETCH_MIN_SEEN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1);
            pool.fetch_quota = std::env::var("CMF_QWEN_FETCH_MAX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(pool.fetch_quota.max(16));
            pool
        })
    }

    /// Apply MiniCPM's narrow CPU-tail policy after generic construction.
    /// Generic Qwen/device callers deliberately retain the constructor's
    /// all-layer policy; MiniCPM knows that only its graph-produced tail can
    /// touch this bank.
    ///
    /// The floor is policy-only: it never changes an admitted slot, router
    /// score, route, or remap.  It merely changes which already-resident
    /// routed expert is considered first for a future replacement.  The
    /// two-worker admission default is likewise placement-only.  An explicit
    /// `CMF_QWEN_ADMIT_THREADS` always wins, including an explicit `0`.
    pub(crate) fn configure_minicpm_tail(&mut self, active_layers: usize) {
        let layers = active_layers.clamp(1, self.occupancy.len().max(1));
        self.floor = active_layer_floor(self.staging_base, layers);
        if std::env::var_os("CMF_QWEN_ADMIT_THREADS").is_none() {
            // MiniCPM's top-8 tail has only a handful of 1.7-MB admissions
            // per layer.  The generic 16-worker Qwen default causes page
            // fault/copy contention here; two parked workers leave the CPU
            // cold-expert correction and the graph driver room to run.
            self.admit_pool = Some(Arc::new(Pool::new(2)));
        }
    }

    /// The MTP head's own bank: exactly `slots` slots (whole segments), no
    /// carve-out — it is sized before the main arena, which leaves the
    /// reserve.
    pub(crate) fn create_exact(
        model: &Arc<CmfModel>,
        inter: usize,
        hidden: usize,
        n_experts: usize,
        gu_q2: bool,
        slots: usize,
    ) -> Option<Self> {
        Self::create_with_policy(
            model,
            inter,
            hidden,
            1,
            n_experts,
            crate::gpu_wgpu::MoeBankCodec::from_gu_q2(gu_q2),
            "CMF_QWEN_MTP_BANK",
            75,
            25,
            85,
            "CMF_QWEN_MTP_BANK_SLOTS",
            "CMF_QWEN_FETCH_MAX",
            "CMF_QWEN_FETCH_MIN_SEEN",
            Some(slots),
            0,
        )
    }

    /// Bytes one routed expert occupies in the arena (gate + up + down).
    pub(crate) fn per_expert_bytes(inter: usize, hidden: usize, gu_q2: bool) -> Option<usize> {
        let gu = cortiq_core::quant::expected_nbytes(
            if gu_q2 {
                TensorDtype::Q2TiledP
            } else {
                TensorDtype::Q4TiledP
            },
            &[inter, hidden],
        )?;
        let dn = cortiq_core::quant::expected_nbytes(TensorDtype::Q4TiledP, &[hidden, inter])?;
        2usize.checked_mul(gu)?.checked_add(dn)
    }

    /// A free slot, else a slot of the streamed prompt's sweep window (`sweep_victim`), else
    /// the least recently used one (`lru_victim`); never a shared slot or one of `protect`
    /// (this layer's current winners).
    fn victim(&mut self, layer: usize, protect: &[usize]) -> Option<usize> {
        if let Some(s) = self.free.pop() {
            self.sweep_of[s] = 0;
            return Some(s);
        }
        let s = self.sweep_victim(layer, protect).or_else(|| self.lru_victim(layer, protect))?;
        self.sweep_of[s] = 0;
        Some(s)
    }

    /// The newest slot of the sweep window another layer's whole-bank admission still owns:
    /// a streamed prompt visits the layers 0..n in order, so the slots the previous layer
    /// just took are the ones needed again last. Without the window the layer floor sits
    /// above the average occupancy of a full arena and the plain LRU evicts the residents of
    /// the layers the sweep reaches next, which then come back from the file every sweep.
    fn sweep_victim(&mut self, layer: usize, protect: &[usize]) -> Option<usize> {
        let ne = self.n_experts;
        let mut i = self.sweep_slots.len();
        while i > 0 {
            i -= 1;
            let slot = self.sweep_slots[i];
            let live = match self.owner[slot] {
                Some((l, e)) if e != usize::MAX && self.sweep_of[slot] as usize == l * ne + e + 1 => Some((l, e)),
                _ => None,
            };
            let Some((l, e)) = live else {
                self.sweep_slots.remove(i);
                continue;
            };
            if self.pin.get(l * ne + e).copied().unwrap_or(false) {
                self.sweep_of[slot] = 0;
                self.sweep_slots.remove(i);
                continue;
            }
            if (l == layer && protect.contains(&e)) || self.hold_layers.contains(&Some(l)) {
                continue;
            }
            self.sweep_slots.remove(i);
            return Some(slot);
        }
        None
    }

    /// The sweep window is over (the prompt is read): admissions go back to the plain LRU.
    pub(crate) fn sweep_clear(&mut self) {
        self.sweep_slots.clear();
        self.sweep_of.fill(0);
    }

    /// The least recently used slot of a layer above its working-set floor, else one of
    /// this layer's own, else any. Within each tier the experts seen once go before those
    /// seen twice or more (`CMF_QWEN_LFU_EVICT`, on unless `0`), as long as the latter were
    /// used within [`HOT_WINDOW`]: `seen` is aged only when its expert is picked again, so
    /// without the window the experts of an old subject would hold their slots for good.
    fn lru_victim(&self, layer: usize, protect: &[usize]) -> Option<usize> {
        let hold = self.hold_layers;
        let (pin, ne) = (&self.pin, self.n_experts);
        let lfu = lfu_evict_on();
        let rank = |slot: usize, owner: (usize, usize)| -> (u8, u64) {
            let seen = self.seen.get(owner.0 * ne + owner.1).copied().unwrap_or(0);
            (u8::from(lfu && hot(seen, self.last[slot], self.clock)), self.last[slot])
        };
        let eligible = |owner: (usize, usize)| {
            owner.1 != usize::MAX
                && !pin.get(owner.0 * ne + owner.1).copied().unwrap_or(false)
                && (owner.0 != layer || !protect.contains(&owner.1))
                // a frame already encoded against this layer's remap is in
                // flight: its slots must stay what the remap says
                && !hold.contains(&Some(owner.0))
        };
        // Preserve a per-layer working set. A plain global LRU collapses
        // under the deterministic 0..47 layer sweep: late layers evict early
        // ones immediately before their next visit (the same failure
        // measured in DSV4).
        self.owner
            .iter()
            .enumerate()
            .filter_map(|(slot, &o)| {
                o.filter(|&x| {
                    eligible(x) && self.occupancy.get(x.0).copied().unwrap_or(0) > self.floor
                })
                .map(|x| (slot, x))
            })
            .min_by_key(|&(slot, x)| rank(slot, x))
            .map(|(slot, _)| slot)
            .or_else(|| {
                self.owner
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, &o)| {
                        o.filter(|&x| eligible(x) && x.0 == layer).map(|x| (slot, x))
                    })
                    .min_by_key(|&(slot, x)| rank(slot, x))
                    .map(|(slot, _)| slot)
            })
            .or_else(|| {
                self.owner
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, &o)| o.filter(|&x| eligible(x)).map(|x| (slot, x)))
                    .min_by_key(|&(slot, x)| rank(slot, x))
                    .map(|(slot, _)| slot)
            })
    }

    /// Record routed warm hits for tokens of a multi-token frame so LRU/LFU
    /// recency and frequency stay accurate across all tokens, not just the last.
    pub(crate) fn touch_picks(&mut self, layer: usize, picks: &[usize]) {
        self.clock = self.clock.saturating_add(1);
        let now = self.clock;
        let epoch = (now / 64).min(u32::MAX as u64) as u32;
        let base = layer * self.n_experts;
        for &expert in picks {
            if expert >= self.n_experts {
                continue;
            }
            let key = base + expert;
            let delta = epoch.saturating_sub(self.seen_epoch[key]);
            self.seen[key] = if delta >= u16::BITS {
                0
            } else {
                self.seen[key] >> delta
            };
            self.seen_epoch[key] = epoch;
            self.seen[key] = self.seen[key].saturating_add(1);
            let slot = self.slot_for[key];
            if slot != u32::MAX {
                self.last[slot as usize] = now;
                self.sweep_of[slot as usize] = 0;
            }
        }
    }

    /// Admit one expert right now (a routed winner the arena did not hold),
    /// regardless of the admission hysteresis. Returns its slot.
    pub(crate) fn admit_now(
        &mut self,
        model: &Arc<CmfModel>,
        layer: usize,
        expert: usize,
        triples: &[(usize, usize, usize)],
        protect: &[usize],
    ) -> Option<u32> {
        if expert >= self.n_experts || triples.len() != self.n_experts {
            return None;
        }
        let key = layer * self.n_experts + expert;
        if self.slot_for[key] != u32::MAX {
            return Some(self.slot_for[key]);
        }
        let victim = self.victim(layer, protect)?;
        if !self.fill_slot(model, victim, layer, expert, triples[expert]) {
            if self.owner[victim].is_none() {
                self.free.push(victim);
            }
            return None;
        }
        if let Some(old) = self.owner[victim] {
            self.dropped(old);
            if old.1 == usize::MAX {
                self.shared_slot[old.0] = u32::MAX;
            } else {
                self.slot_for[old.0 * self.n_experts + old.1] = u32::MAX;
                self.occupancy[old.0] = self.occupancy[old.0].saturating_sub(1);
            }
        }
        self.clock = self.clock.saturating_add(1);
        self.owner[victim] = Some((layer, expert));
        self.slot_for[key] = victim as u32;
        self.occupancy[layer] += 1;
        self.seen[key] = self.seen[key].max(1);
        self.last[victim] = self.clock;
        Some(victim as u32)
    }

    /// Upload one expert into `slot`: through the staging ring when there
    /// is one with room, else straight through the queue.
    #[cfg(feature = "gpu")]
    fn fill_slot(
        &self,
        model: &Arc<CmfModel>,
        slot: usize,
        layer: usize,
        expert: usize,
        triple: (usize, usize, usize),
    ) -> bool {
        let t0 = std::time::Instant::now();
        let key = layer * self.n_experts + expert;
        // the host-heap tier: a DMA copy when it holds the expert; else the
        // expert goes into the tier first (one memcpy into host RAM) when it
        // has a slot, and through the queue otherwise
        let tier = self.tier.as_ref();
        if tier.is_some_and(|t| t.hit(key, slot)) {
            if slot < self.staging_base
                && let Some(store) = self.store.as_ref()
            {
                store.note_vram(layer, expert, true);
            }
            return true;
        }
        let up = |parts: [&[u8]; 3]| -> bool {
            if tier.is_some_and(|t| t.fill(key, Some(slot), parts)) {
                return true;
            }
            crate::gpu_wgpu::qwen4::upload_expert_parts(self.stager.as_ref(), model, slot, parts)
        };
        let stored = self
            .store
            .as_ref()
            .and_then(|store| store.with_expert(layer, expert, true, up));
        let ok = match stored {
            Some(ok) => ok,
            None => {
                if tier.is_some()
                    && let Some(parts) = expert_slices(model, triple)
                {
                    up(parts)
                } else if let Some(st) = self.stager.as_ref()
                    && crate::gpu_wgpu::qwen4::stage_expert(st, model, slot, triple)
                {
                    true
                } else {
                    crate::gpu_wgpu::dsv4_global_slot_fill(model, slot, triple)
                }
            }
        };
        // an arena slot (not a frame's staging slot): the RAM tier's copy
        // of this expert is now redundant
        if ok && slot < self.staging_base
            && let Some(store) = self.store.as_ref()
        {
            store.note_vram(layer, expert, true);
        }
        FILL_NS.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        FILL_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ok
    }

    /// `fill_slot` for every `(slot, expert)` job of `layer`, in parallel:
    /// on the admission pool when there is one, else one scoped thread per
    /// job (`chunked`: at most 32 threads). One result per job.
    #[cfg(feature = "gpu")]
    fn run_fills(
        &self,
        model: &Arc<CmfModel>,
        layer: usize,
        jobs: &[(usize, usize)],
        triples: &[(usize, usize, usize)],
        chunked: bool,
    ) -> Vec<bool> {
        let t0 = std::time::Instant::now();
        let me = self;
        // `current_device` is thread-local.  Unlike the persistent `Pool`
        // path below (which propagates its descriptor's device), the scoped
        // admission fallback creates fresh threads.  Preserve the caller's
        // adapter there too: a fill on adapter 0 followed by a frame on
        // adapter N would otherwise make a valid logical slot name stale
        // physical bytes.
        let device = crate::gpu::current_device();
        let out: Vec<bool> = if jobs.len() <= 1 {
            jobs.iter()
                .map(|&(slot, e)| me.fill_slot(model, slot, layer, e, triples[e]))
                .collect()
        } else if let Some(pool) = self.admit_pool.as_ref() {
            let done: Vec<std::sync::atomic::AtomicBool> = jobs
                .iter()
                .map(|_| std::sync::atomic::AtomicBool::new(false))
                .collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            pool.run(&|_, _| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(slot, e)) = jobs.get(i) else { break };
                    let ok = me.fill_slot(model, slot, layer, e, triples[e]);
                    done[i].store(ok, std::sync::atomic::Ordering::Relaxed);
                }
            });
            done.iter()
                .map(|d| d.load(std::sync::atomic::Ordering::Relaxed))
                .collect()
        } else if chunked {
            const ADMIT_THREADS: usize = 32;
            let nth = jobs.len().min(ADMIT_THREADS);
            let per = jobs.len().div_ceil(nth);
            std::thread::scope(|scope| {
                let handles: Vec<_> = jobs
                    .chunks(per)
                    .map(|part| {
                        let model = model.clone();
                        let h = scope.spawn(move || {
                            crate::gpu::with_device(device, || {
                                part.iter()
                                    .map(|&(slot, e)| {
                                        me.fill_slot(&model, slot, layer, e, triples[e])
                                    })
                                    .collect::<Vec<bool>>()
                            })
                        });
                        (part.len(), h)
                    })
                    .collect();
                // a panicked thread fails its whole part, keeping the
                // results aligned with `jobs`
                handles
                    .into_iter()
                    .flat_map(|(n, h)| h.join().unwrap_or_else(|_| vec![false; n]))
                    .collect()
            })
        } else {
            std::thread::scope(|scope| {
                let hs: Vec<_> = jobs
                    .iter()
                    .map(|&(slot, e)| {
                        let model = model.clone();
                        let triple = triples[e];
                        scope.spawn(move || {
                            crate::gpu::with_device(device, || {
                                me.fill_slot(&model, slot, layer, e, triple)
                            })
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap_or(false)).collect()
            })
        };
        FILLS_WALL_NS.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        out
    }

    /// An arena slot gave up `old`: the RAM tier wants it back.
    fn dropped(&self, old: (usize, usize)) {
        if old.1 != usize::MAX
            && let Some(store) = self.store.as_ref()
        {
            store.note_vram(old.0, old.1, false);
        }
    }

    /// Submit what the staging ring and the host tier hold ahead of the
    /// next frame.
    #[cfg(feature = "gpu")]
    pub(crate) fn flush_uploads(&mut self) {
        if let Some(st) = self.stager.as_mut() {
            st.flush();
        }
        if let Some(cb) = self.tier.as_ref().and_then(|t| t.take()) {
            crate::gpu_wgpu::qwen4::submit_cb(cb);
        }
    }

    /// The staged uploads as a command buffer to submit ahead of a frame
    /// in the same queue submission; `rearm_uploads` follows the submit.
    /// (With both a staging ring and a host tier, the ring's copies go out
    /// on their own submission first: they target other slots.)
    pub(crate) fn take_uploads(&mut self) -> Option<wgpu::CommandBuffer> {
        let staged = self.stager.as_mut().and_then(|st| st.take());
        let tiered = self.tier.as_ref().and_then(|t| t.take());
        match (staged, tiered) {
            (Some(a), Some(b)) => {
                crate::gpu_wgpu::qwen4::submit_cb(a);
                Some(b)
            }
            (a, b) => a.or(b),
        }
    }

    /// A submission that followed every copy `take_uploads` handed out has
    /// completed: the host tier may reuse the slots they read.
    pub(crate) fn uploads_done(&self) {
        if let Some(t) = self.tier.as_ref() {
            t.done();
        }
    }

    pub(crate) fn rearm_uploads(&mut self) {
        if let Some(st) = self.stager.as_mut() {
            st.rearm();
        }
    }

    /// Upload a frame's cold winners into the staging slots of token slot
    /// `tok` (rank `j` each), outside the LRU. Returns the slot per expert,
    /// `None` where the upload failed or no staging exists.
    pub(crate) fn stage_cold(
        &self,
        model: &Arc<CmfModel>,
        layer: usize,
        tok: usize,
        experts: &[usize],
        triples: &[(usize, usize, usize)],
        top_k: usize,
    ) -> Vec<Option<u32>> {
        if self.staging == 0 || (tok + 1) * top_k > self.staging || triples.len() != self.n_experts
        {
            return vec![None; experts.len()];
        }
        let base = self.staging_base + tok * top_k;
        if fill_trace() {
            eprintln!("fill staging tok={tok} experts={experts:?}");
        }
        let jobs: Vec<(usize, usize)> = experts
            .iter()
            .enumerate()
            .filter(|&(_, &e)| e < self.n_experts)
            .map(|(j, &e)| (base + j, e))
            .collect();
        let ok = self.run_fills(model, layer, &jobs, triples, false);
        let mut out = vec![None; experts.len()];
        let mut ji = 0;
        for (j, &e) in experts.iter().enumerate() {
            if e < self.n_experts {
                if ok[ji] {
                    out[j] = Some(jobs[ji].0 as u32);
                }
                ji += 1;
            }
        }
        out
    }

    /// `admit_now` for a layer's whole cold list: slots are reserved in
    /// order, the uploads (a 1.7 MB memcpy each) run on parallel threads.
    /// Returns one slot per expert, `None` where the arena could not take it.
    pub(crate) fn admit_many(
        &mut self,
        model: &Arc<CmfModel>,
        layer: usize,
        experts: &[usize],
        triples: &[(usize, usize, usize)],
        protect: &[usize],
        allow_defer: bool,
        admit_min_seen: u16,
    ) -> Vec<Option<u32>> {
        if triples.len() != self.n_experts {
            return vec![None; experts.len()];
        }
        let plan = self.reserve_many_gated(layer, experts, protect, allow_defer, admit_min_seen);
        let uploads: Vec<(usize, usize)> = plan
            .iter()
            .filter_map(|(_, p)| p.filter(|&(_, e)| e != usize::MAX))
            .collect();
        let failed = self.upload_reserved(model, layer, &uploads, triples, false);
        Self::plan_slots(plan, &failed)
    }

    /// Phase 1 of an admission: a slot per expert, reserved in order (the
    /// bookkeeping is serial). `(expert, Some((slot, expert)))` for a new
    /// reservation that still needs its upload, `(expert, Some((slot,
    /// usize::MAX)))` for one already resident, `(expert, None)` where the
    /// arena could not take it (or deferred to staging under 2-hit gating).
    fn reserve_many_gated(
        &mut self,
        layer: usize,
        experts: &[usize],
        protect: &[usize],
        allow_defer: bool,
        admit_min_seen: u16,
    ) -> Vec<(usize, Option<(usize, usize)>)> {
        let mut plan: Vec<(usize, Option<(usize, usize)>)> = Vec::with_capacity(experts.len());
        let epoch = (self.clock / 64).min(u32::MAX as u64) as u32;
        for &expert in experts {
            if expert >= self.n_experts {
                plan.push((expert, None));
                continue;
            }
            let key = layer * self.n_experts + expert;
            if self.slot_for[key] != u32::MAX {
                plan.push((expert, Some((self.slot_for[key] as usize, usize::MAX))));
                continue;
            }
            if allow_defer && admit_min_seen > 1 && self.free.is_empty() {
                let delta = epoch.saturating_sub(self.seen_epoch[key]);
                let cur = if delta >= u16::BITS {
                    0
                } else {
                    self.seen[key] >> delta
                };
                let next = cur.saturating_add(1);
                self.seen_epoch[key] = epoch;
                self.seen[key] = next;
                if next < admit_min_seen {
                    plan.push((expert, None));
                    continue;
                }
            }
            let Some(victim) = self.victim(layer, protect) else {
                plan.push((expert, None));
                continue;
            };
            // take the slot now so a later expert of this list cannot pick it
            let old = self.owner[victim].take();
            if let Some(old) = old {
                self.dropped(old);
                if old.1 == usize::MAX {
                    self.shared_slot[old.0] = u32::MAX;
                } else {
                    self.slot_for[old.0 * self.n_experts + old.1] = u32::MAX;
                    self.occupancy[old.0] = self.occupancy[old.0].saturating_sub(1);
                }
            }
            self.owner[victim] = Some((layer, expert));
            self.slot_for[key] = victim as u32;
            self.occupancy[layer] += 1;
            self.seen[key] = self.seen[key].max(1);
            self.clock = self.clock.saturating_add(1);
            self.last[victim] = self.clock;
            if fill_trace() {
                eprintln!("fill cold layer={layer} expert={expert} slot={victim}");
            }
            plan.push((expert, Some((victim, expert))));
        }
        plan
    }

    /// Phase 2: the reserved uploads (a 1.7 MB memcpy each) on parallel
    /// threads; a failed one rolls its reservation back. `pooled` spreads
    /// them over at most `ADMIT_THREADS` threads instead of one thread per
    /// expert. Returns the experts that failed.
    fn upload_reserved(
        &mut self,
        model: &Arc<CmfModel>,
        layer: usize,
        uploads: &[(usize, usize)],
        triples: &[(usize, usize, usize)],
        pooled: bool,
    ) -> Vec<usize> {
        if let Some(store) = self.store.as_ref() {
            let es: Vec<usize> = uploads.iter().map(|&(_, e)| e).collect();
            store.prefetch(layer, &es);
        }
        // host-tier hits are a queued copy each: no thread for those
        let mut hit = vec![false; uploads.len()];
        if let Some(t) = self.tier.as_ref() {
            for (i, &(slot, e)) in uploads.iter().enumerate() {
                if t.hit(layer * self.n_experts + e, slot) {
                    hit[i] = true;
                    if slot < self.staging_base
                        && let Some(store) = self.store.as_ref()
                    {
                        store.note_vram(layer, e, true);
                    }
                }
            }
        }
        let all = uploads;
        let rest: Vec<(usize, usize)> = all
            .iter()
            .zip(&hit)
            .filter(|(_, h)| !**h)
            .map(|(&u, _)| u)
            .collect();
        let results = self.run_fills(model, layer, &rest, triples, pooled);
        let mut rest_ok = results.into_iter();
        let results: Vec<bool> = hit
            .iter()
            .map(|&h| h || rest_ok.next().unwrap_or(false))
            .collect();
        let uploads = all;
        let mut failed: Vec<usize> = Vec::new();
        for (i, &(slot, e)) in uploads.iter().enumerate() {
            if !results.get(i).copied().unwrap_or(false) {
                // roll the reservation back: the slot holds nothing usable now
                self.owner[slot] = None;
                self.slot_for[layer * self.n_experts + e] = u32::MAX;
                self.occupancy[layer] = self.occupancy[layer].saturating_sub(1);
                self.free.push(slot);
                failed.push(e);
            }
        }
        failed
    }

    fn plan_slots(plan: Vec<(usize, Option<(usize, usize)>)>, failed: &[usize]) -> Vec<Option<u32>> {
        plan.into_iter()
            .map(|(expert, p)| match p {
                Some((slot, _)) if !failed.contains(&expert) => Some(slot as u32),
                _ => None,
            })
            .collect()
    }

    /// `admit_many` for every token of a frame at once: the slots are
    /// reserved token by token in order, exactly as consecutive
    /// `admit_many` calls reserve them (same victims, same slots), and all
    /// the frame's uploads then run in one parallel batch instead of one
    /// small batch per token. `reqs`: each token's cold experts and its
    /// protected picks. (`CMF_QWEN_ADMIT_BATCH=0`: per token.)
    pub(crate) fn admit_frame(
        &mut self,
        model: &Arc<CmfModel>,
        layer: usize,
        reqs: &[(Vec<usize>, Vec<usize>)],
        triples: &[(usize, usize, usize)],
        top_k: usize,
        admit_min_seen: u16,
    ) -> Vec<Vec<Option<u32>>> {
        if triples.len() != self.n_experts {
            return reqs.iter().map(|(e, _)| vec![None; e.len()]).collect();
        }
        let plans: Vec<_> = reqs
            .iter()
            .enumerate()
            .map(|(ti, (experts, protect))| {
                let allow_defer = self.staging > 0 && (ti + 1) * top_k <= self.staging;
                self.reserve_many_gated(layer, experts, protect, allow_defer, admit_min_seen)
            })
            .collect();
        // A slot reserved twice in the frame (a later token evicted an
        // earlier token's fresh admission) ends up holding the later
        // expert, as with per-token admission: upload only that one.
        let mut uploads: Vec<(usize, usize)> = Vec::new();
        for plan in &plans {
            for &(_, p) in plan {
                if let Some((slot, e)) = p.filter(|&(_, e)| e != usize::MAX) {
                    uploads.retain(|&(s, _)| s != slot);
                    uploads.push((slot, e));
                }
            }
        }
        let failed = self.upload_reserved(model, layer, &uploads, triples, true);
        plans
            .into_iter()
            .map(|plan| Self::plan_slots(plan, &failed))
            .collect()
    }

    /// Fill free slots with the given `(layer, expert)` pairs in order, the
    /// hottest first, until the arena is full. Returns how many went in.
    pub(crate) fn prefill(
        &mut self,
        model: &Arc<CmfModel>,
        ranked: &[(usize, usize)],
        triples: &[Vec<(usize, usize, usize)>],
    ) -> usize {
        if let Some(store) = self.store.clone() {
            return self.prefill_parallel(model, ranked, triples, &store);
        }
        let mut n = 0;
        for &(layer, expert) in ranked {
            if self.free.is_empty() {
                break;
            }
            if layer >= triples.len() || expert >= self.n_experts {
                continue;
            }
            let key = layer * self.n_experts + expert;
            if self.slot_for[key] != u32::MAX {
                continue;
            }
            let Some(&triple) = triples[layer].get(expert) else {
                continue;
            };
            let Some(slot) = self.free.pop() else { break };
            if !crate::gpu_wgpu::dsv4_global_slot_fill(model, slot, triple) {
                self.free.push(slot);
                break;
            }
            self.owner[slot] = Some((layer, expert));
            self.slot_for[key] = slot as u32;
            self.occupancy[layer] += 1;
            self.seen[key] = self.seen[key].max(1);
            self.clock = self.clock.saturating_add(1);
            self.last[slot] = self.clock;
            n += 1;
        }
        n
    }

    /// `prefill` through the host tiers: the slots are planned serially, the
    /// reads and uploads run on many threads (a fast drive needs a deep
    /// queue), and the queue is flushed every few hundred experts so wgpu's
    /// write staging never holds the whole arena at once.
    fn prefill_parallel(
        &mut self,
        model: &Arc<CmfModel>,
        ranked: &[(usize, usize)],
        triples: &[Vec<(usize, usize, usize)>],
        store: &Arc<crate::expert_store::ExpertStore>,
    ) -> usize {
        let mut plan: Vec<(usize, usize, usize)> = Vec::new();
        for &(layer, expert) in ranked {
            if layer >= triples.len() || expert >= self.n_experts {
                continue;
            }
            let key = layer * self.n_experts + expert;
            if self.slot_for[key] != u32::MAX {
                continue;
            }
            let Some(slot) = self.free.pop() else { break };
            plan.push((slot, layer, expert));
        }
        let threads = std::thread::available_parallelism()
            .map_or(8, |n| n.get())
            .clamp(4, 32);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let done: Vec<std::sync::atomic::AtomicBool> = (0..plan.len())
            .map(|_| std::sync::atomic::AtomicBool::new(false))
            .collect();
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&(slot, layer, expert)) = plan.get(i) else {
                            break;
                        };
                        // into VRAM only: a RAM copy of an arena expert is
                        // redundant (the background loader takes the rest)
                        let ok = store
                            .with_expert(layer, expert, false, |parts| {
                                crate::gpu_wgpu::qwen4::upload_expert_parts(
                                    None, model, slot, parts,
                                )
                            })
                            .unwrap_or(false);
                        done[i].store(ok, std::sync::atomic::Ordering::Relaxed);
                        if i % 384 == 383 {
                            crate::gpu_wgpu::qwen4::flush_writes();
                        }
                    }
                });
            }
        });
        crate::gpu_wgpu::qwen4::flush_writes();
        let mut n = 0;
        for (i, &(slot, layer, expert)) in plan.iter().enumerate() {
            if !done[i].load(std::sync::atomic::Ordering::Relaxed) {
                self.free.push(slot);
                continue;
            }
            let key = layer * self.n_experts + expert;
            self.owner[slot] = Some((layer, expert));
            self.slot_for[key] = slot as u32;
            self.occupancy[layer] += 1;
            self.seen[key] = self.seen[key].max(1);
            self.clock = self.clock.saturating_add(1);
            self.last[slot] = self.clock;
            store.note_vram(layer, expert, true);
            n += 1;
        }
        n
    }

    /// The streamed layer's bank (or just its winners and the slots that
    /// survive the sweep). Misses get slots — never one of this layer's own,
    /// a shared expert's or a held layer's — and are uploaded in one parallel batch.
    /// The layer's remap and shared slot; None when the arena cannot hold them all.
    #[cfg(feature = "gpu")]
    fn ensure_layer(
        &mut self,
        model: &Arc<CmfModel>,
        layer: usize,
        triples: &[(usize, usize, usize)],
        shared: Option<(usize, usize, usize)>,
        wanted: Option<&[bool]>,
    ) -> Option<(Vec<u32>, u32)> {
        let ne = self.n_experts;
        if triples.len() != ne || wanted.is_some_and(|m| m.len() != ne)
            || self.staging_base < ne + self.shared_slot.len() + 1
        {
            return None;
        }
        let (_, shared_slot) = self.ensure(model, layer, &[], triples, shared)?;
        let all: Vec<usize> = (0..ne).collect();
        self.clock = self.clock.saturating_add(1);
        let now = self.clock;
        let base = layer * ne;
        if layer == 0 {
            // a new sweep: drop the window's dead and repeated entries (a slot keeps its newest place)
            let mut once = vec![false; self.owner.len()];
            let mut live: Vec<usize> = Vec::with_capacity(self.sweep_slots.len());
            for &slot in self.sweep_slots.iter().rev() {
                let tagged = matches!(self.owner[slot], Some((l, e)) if e != usize::MAX && self.sweep_of[slot] as usize == l * ne + e + 1);
                if tagged && !once[slot] {
                    once[slot] = true;
                    live.push(slot);
                }
            }
            live.reverse();
            self.sweep_slots = live;
        }
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        for e in 0..ne {
            let s = self.slot_for[base + e];
            if s != u32::MAX {
                self.last[s as usize] = now;
                continue;
            }
            let Some(v) = self.victim(layer, &all) else {
                // undo the slots taken so far: nothing was uploaded yet
                for &(slot, e2) in &jobs {
                    self.owner[slot] = None;
                    self.slot_for[base + e2] = u32::MAX;
                    self.occupancy[layer] = self.occupancy[layer].saturating_sub(1);
                    self.free.push(slot);
                }
                return None;
            };
            if let Some(old) = self.owner[v] {
                self.dropped(old);
                if old.1 == usize::MAX {
                    self.shared_slot[old.0] = u32::MAX;
                } else {
                    self.slot_for[old.0 * ne + old.1] = u32::MAX;
                    self.occupancy[old.0] = self.occupancy[old.0].saturating_sub(1);
                }
            }
            self.owner[v] = Some((layer, e));
            self.slot_for[base + e] = v as u32;
            self.occupancy[layer] += 1;
            self.seen[base + e] = self.seen[base + e].max(1);
            self.last[v] = now;
            jobs.push((v, e));
        }
        // The next layer pops this layer's newest reservations first
        // (sweep_victim). Only those slots may skip a read: leaving the
        // survivors cold changes how the tail sums its experts. Reserve
        // everything first so seen counts, victims and timestamps match.
        if let Some(wanted) = wanted
            && self.free.is_empty() && self.pin.is_empty()
            && let Some(next) = self.slot_for.get(base + ne..base + 2 * ne)
        {
            let transient = next.iter().filter(|&&s| s == u32::MAX).count();
            let first = jobs.len().saturating_sub(transient);
            let keep = first + compact_sweep(&mut jobs[first..], wanted, &mut self.slot_for[base..base + ne]);
            for &(slot, expert) in &jobs[first..keep] {
                self.owner[slot] = Some((layer, expert));
            }
            for &(slot, _) in &jobs[keep..] {
                self.owner[slot] = None;
                self.free.push(slot);
                self.occupancy[layer] -= 1;
            }
            jobs.truncate(keep);
        }
        if let Some(store) = self.store.as_ref() {
            let es: Vec<usize> = jobs.iter().map(|&(_, e)| e).collect();
            store.prefetch(layer, &es);
        }
        let ok = self.run_fills(model, layer, &jobs, triples, true);
        if ok.iter().any(|&x| !x) {
            for (&(slot, e), &good) in jobs.iter().zip(&ok) {
                if !good {
                    self.owner[slot] = None;
                    self.slot_for[base + e] = u32::MAX;
                    self.occupancy[layer] = self.occupancy[layer].saturating_sub(1);
                    self.free.push(slot);
                }
            }
            return None;
        }
        for &(slot, e) in &jobs {
            self.sweep_of[slot] = (base + e + 1) as u32;
            self.sweep_slots.push(slot);
        }
        Some((self.slot_for[base..base + ne].to_vec(), shared_slot))
    }

    /// Make the arena hold `ranked` (hottest first) as far as it fits: routed experts
    /// outside the target give their slots up, then the target is admitted in order.
    /// (evicted, admitted).
    #[cfg(feature = "gpu")]
    pub(crate) fn repack(
        &mut self,
        model: &Arc<CmfModel>,
        ranked: &[(usize, usize)],
        triples: &[Vec<(usize, usize, usize)>],
    ) -> (usize, usize) {
        let ne = self.n_experts;
        let pinned = self.shared_slot.iter().filter(|&&s| s != u32::MAX).count();
        let room = self.staging_base.saturating_sub(pinned);
        let target: Vec<(usize, usize)> = ranked
            .iter()
            .copied()
            .filter(|&(l, e)| l < triples.len() && e < ne)
            .take(room)
            .collect();
        let mut want = vec![false; self.slot_for.len()];
        for &(l, e) in &target {
            want[l * ne + e] = true;
        }
        let mut evicted = 0;
        for slot in 0..self.staging_base {
            if let Some((l, e)) = self.owner[slot]
                && e != usize::MAX
                && !want[l * ne + e]
                && !self.pin.get(l * ne + e).copied().unwrap_or(false)
            {
                self.dropped((l, e));
                self.slot_for[l * ne + e] = u32::MAX;
                self.occupancy[l] = self.occupancy[l].saturating_sub(1);
                self.owner[slot] = None;
                self.free.push(slot);
                evicted += 1;
            }
        }
        // the target's missing experts into the freed slots, layer by layer in one
        // parallel batch each, through `fill_slot` (a DMA from the host tier when it
        // holds the expert; `prefill` would write every one through the queue)
        let now = self.clock.saturating_add(1);
        self.clock = now;
        let mut by_layer: Vec<Vec<(usize, usize)>> = vec![Vec::new(); triples.len()];
        for &(l, e) in &target {
            let key = l * ne + e;
            if self.slot_for[key] != u32::MAX {
                self.last[self.slot_for[key] as usize] = now;
                continue;
            }
            let Some(slot) = self.free.pop() else { break };
            self.owner[slot] = Some((l, e));
            self.slot_for[key] = slot as u32;
            self.occupancy[l] += 1;
            self.seen[key] = self.seen[key].max(1);
            self.last[slot] = now;
            by_layer[l].push((slot, e));
        }
        let mut admitted = 0;
        for (l, jobs) in by_layer.iter().enumerate() {
            if jobs.is_empty() {
                continue;
            }
            let ok = self.run_fills(model, l, jobs, &triples[l], true);
            for (&(slot, e), &good) in jobs.iter().zip(&ok) {
                if good {
                    admitted += 1;
                } else {
                    self.owner[slot] = None;
                    self.slot_for[l * ne + e] = u32::MAX;
                    self.occupancy[l] = self.occupancy[l].saturating_sub(1);
                    self.free.push(slot);
                }
            }
        }
        (evicted, admitted)
    }

    /// The live `(layer, expert) → slot` row and the layer's pinned shared
    /// slot, without admitting anything.
    pub(crate) fn remap_snapshot(&self, layer: usize) -> (Vec<u32>, u32) {
        let base = layer * self.n_experts;
        (
            self.slot_for[base..base + self.n_experts].to_vec(),
            self.shared_slot.get(layer).copied().unwrap_or(u32::MAX),
        )
    }

    /// DeepSeek V4.1 uses the same segmented, model-wide bank as Qwen's
    /// dynamic MoE path, but its routed experts are Q4TP in the production
    /// profile.  Keep the policy knob architecture-specific while sharing
    /// the allocator and LRU implementation.
    pub(crate) fn create_for_dsv41(
        model: &Arc<CmfModel>,
        inter: usize,
        hidden: usize,
        n_layers: usize,
        n_experts: usize,
        gu_q2: bool,
    ) -> Option<Self> {
        Self::create_with_policy(
            model,
            inter,
            hidden,
            n_layers,
            n_experts,
            crate::gpu_wgpu::MoeBankCodec::from_gu_q2(gu_q2),
            "CMF_DSV41_POOL_PCT",
            75,
            25,
            85,
            "CMF_DSV41_EXPERT_SLOTS",
            "CMF_DSV41_FETCH_MAX",
            "CMF_DSV41_FETCH_MIN_SEEN",
            None,
            0,
        )
    }

    /// [`create_for_dsv41`](Self::create_for_dsv41) for any bank codec —
    /// the mxfp4 experts of a `convert --quant fp4` file included.
    pub(crate) fn create_for_dsv41_codec(
        model: &Arc<CmfModel>,
        inter: usize,
        hidden: usize,
        n_layers: usize,
        n_experts: usize,
        codec: crate::gpu_wgpu::MoeBankCodec,
    ) -> Option<Self> {
        Self::create_with_policy(
            model,
            inter,
            hidden,
            n_layers,
            n_experts,
            codec,
            "CMF_DSV41_POOL_PCT",
            75,
            25,
            85,
            "CMF_DSV41_EXPERT_SLOTS",
            "CMF_DSV41_FETCH_MAX",
            "CMF_DSV41_FETCH_MIN_SEEN",
            None,
            0,
        )
    }

    /// GLM-5.3-Flash's Q2 expert arena shares the card with a much larger
    /// static attention/control footprint and with transient cold-expert
    /// staging allocations.  Keep that model-specific policy here while
    /// reusing the same LRU/cache machinery as Qwen.  The lower default is
    /// intentionally applied before the common allocator's workspace carve
    /// out; it treats the configured budget as a physical envelope rather
    /// than as a promise that the whole budget may become resident weights.
    pub(crate) fn create_for_glm(
        model: &Arc<CmfModel>,
        inter: usize,
        hidden: usize,
        n_layers: usize,
        n_experts: usize,
        gu_q2: bool,
    ) -> Option<Self> {
        Self::create_with_policy(
            model,
            inter,
            hidden,
            n_layers,
            n_experts,
            crate::gpu_wgpu::MoeBankCodec::from_gu_q2(gu_q2),
            "CMF_GLM_POOL_PCT",
            40,
            20,
            40,
            "CMF_GLM_EXPERT_SLOTS",
            "CMF_GLM_FETCH_MAX",
            "CMF_GLM_FETCH_MIN_SEEN",
            None,
            0,
        )
    }

    fn create_with_policy(
        model: &Arc<CmfModel>,
        inter: usize,
        hidden: usize,
        n_layers: usize,
        n_experts: usize,
        codec: crate::gpu_wgpu::MoeBankCodec,
        pct_env: &str,
        default_pct: usize,
        min_pct: usize,
        max_pct: usize,
        slots_env: &str,
        fetch_max_env: &'static str,
        fetch_min_env: &'static str,
        explicit_slots: Option<usize>,
        staging: usize,
    ) -> Option<Self> {
        if !crate::gpu_wgpu::dsv4_global_moe_supported() {
            return None;
        }
        let gu_q2 = codec.gu_q2();
        // Only the V4.1 allocator knows the mxfp4 bank.
        if codec == crate::gpu_wgpu::MoeBankCodec::Mxfp4 && pct_env != "CMF_DSV41_POOL_PCT" {
            return None;
        }
        let (gu, dn) = codec.lens(inter, hidden)?;
        let per = 2usize.checked_mul(gu)?.checked_add(dn)?;
        let budget = crate::gpu_wgpu::dsv4_vram_budget()? as usize;
        // The Q8_2f attention/GDN skeleton, f32 HyperConnection projections,
        // KV/state and the full-vocabulary head live next to this arena. The
        // common allocator subtracts another 2-4 GiB workspace below this
        // request. Qwen's 75% profile preserves locality. GLM has a separate
        // physical-card envelope: the measured RTX-3090 budget can use the
        // full 100% request (the allocator subtracts workspace below), while
        // the 16-GB compatibility profile stays at the proven 40% cap. The
        // global allocator still subtracts its workspace reserve and refuses
        // an unsafe allocation.
        let max_pct = if pct_env == "CMF_GLM_POOL_PCT" && budget >= 20_000_000_000 {
            // A 24-GiB card has room for the measured static trunk plus a
            // larger expert arena.  The allocator below still subtracts its
            // workspace reserve and rounds the result, while the 16-GiB
            // compatibility budget remains capped at the conservative 40%.
            100
        } else {
            max_pct
        };
        let default_pct = if pct_env == "CMF_GLM_POOL_PCT" && budget >= 20_000_000_000 {
            100
        } else {
            default_pct
        };
        let pool_pct = bounded_pool_pct(
            std::env::var(pct_env).ok().as_deref(),
            default_pct,
            min_pct,
            max_pct,
        );
        let safe_requested = budget.saturating_mul(pool_pct) / 100 / per.max(1);
        // GLM's explicit slot knob is still subject to the same
        // physical-envelope cap as its percentage policy.  This prevents
        // `CMF_GPU_VRAM_MB=16000` plus an oversized slot override from
        // recreating pod-7's physical OOM.  Qwen retains its established
        // operator-controlled slot override semantics.
        let bounded_override = pct_env == "CMF_GLM_POOL_PCT" || pct_env == "CMF_DSV41_POOL_PCT";
        let requested = match explicit_slots {
            Some(n) => n.max(1),
            None => bounded_pool_slots(
                std::env::var(slots_env).ok().as_deref(),
                safe_requested,
                bounded_override,
            ),
        };
        // V4.1: never more slots than the model has experts (each layer's
        // routed experts and its shared one), whole S16 segments, plus the
        // allocator's workspace carve-out (it subtracts that from the
        // request). A small V4.1 file (the test fixtures) otherwise sized
        // its bank from 75 % of the card: 147,168 slots for the five-layer
        // GPU fixture under a 4 GiB budget, and without a budget bound most
        // of a 96 GB card. No-op for the 1017 release (40 x 385 = 15,400
        // slots, far above any card's request).
        let requested = if pct_env == "CMF_DSV41_POOL_PCT" {
            let needed = n_layers
                .saturating_mul(n_experts.saturating_add(1))
                .div_ceil(16)
                .saturating_mul(16);
            requested.min(
                needed.saturating_add(
                    crate::gpu_wgpu::dsv4_global_moe_workspace_slots(per).unwrap_or(0),
                ),
            )
        } else {
            requested
        };
        let (capacity, segment_slots) = if pct_env == "CMF_DSV41_POOL_PCT" {
            crate::gpu_wgpu::dsv4_global_moe_create_for_dsv41_codec(
                model, requested, inter, hidden, codec,
            )?
        } else if explicit_slots.is_some() && pct_env == "CMF_QWEN_POOL_PCT" {
            // the device path: the caller already left its reserve and the
            // workspace (see the arena sizing in `forward_tokens_device`)
            crate::gpu_wgpu::dsv4_global_moe_create_s8_exact(
                model, requested, inter, hidden, gu_q2,
            )?
        } else if pct_env == "CMF_QWEN_MTP_BANK" {
            // the draft head's bank: exactly its experts, no workspace
            // carve-out (the main arena already left the card's reserve)
            crate::gpu_wgpu::dsv4_global_moe_create_slots(model, requested, inter, hidden, gu_q2)?
        } else {
            // Generic Qwen/GLM/DSV4 callers keep the established S8 bank.
            crate::gpu_wgpu::dsv4_global_moe_create(model, requested, inter, hidden, gu_q2)?
        };
        let (auto_quota, auto_min_seen) = crate::gpu_wgpu::dsv4_fetch_defaults();
        let fetch_quota = std::env::var(fetch_max_env)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(auto_quota);
        // GLM routes through a 45-layer sweep with a larger cold-expert
        // penalty. Q2's mixed profile waits for three observations so
        // one-shot routes do not trigger a synchronous upload; Q4 keeps the
        // first-recurrence policy because its larger rows make CPU misses
        // more expensive. Qwen retains its established hysteresis.
        let glm_policy = pct_env == "CMF_GLM_POOL_PCT";
        let fetch_min_seen = std::env::var(fetch_min_env)
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            // Repair-8's first-recurrence policy is the measured GLM
            // baseline. Repair-9's Q2-specific three-observation gate
            // regressed throughput and is intentionally removed here;
            // persistent-device scheduling must not be substituted by an
            // admission heuristic.
            .unwrap_or(if glm_policy || pct_env == "CMF_DSV41_POOL_PCT" {
                1
            } else {
                auto_min_seen.max(2)
            });
        if std::env::var_os("CMF_QWEN_PROF").is_some()
            || std::env::var_os("CMF_GLM_PROF").is_some()
            || std::env::var_os("CMF_DSV41_PROF").is_some()
        {
            eprintln!(
                "dynamic-pool capacity={capacity} segment_slots={segment_slots} requested={requested} pct={pool_pct} env={pct_env} fetch_quota={fetch_quota} min_seen={fetch_min_seen} gu={}",
                codec.label()
            );
        }
        let staging = staging.min(capacity / 2);
        let staging_base = capacity - staging;
        Some(Self {
            hold_layers: [None, None],
            staging_base,
            staging,
            #[cfg(feature = "gpu")]
            stager: None,
            #[cfg(feature = "gpu")]
            tier: None,
            admit_pool: None,
            store: None,
            codec,
            segment_slots,
            floor: (staging_base / n_layers.max(1)).max(2),
            n_experts,
            fetch_quota,
            fetch_min_seen,
            fetch_max_env,
            fetch_min_env,
            owner: vec![None; capacity],
            slot_for: vec![u32::MAX; n_layers.checked_mul(n_experts)?],
            shared_slot: vec![u32::MAX; n_layers],
            seen: vec![0; n_layers.checked_mul(n_experts)?],
            seen_epoch: vec![0; n_layers.checked_mul(n_experts)?],
            free: (0..staging_base).rev().collect(),
            occupancy: vec![0; n_layers.max(1)],
            last: vec![0; capacity],
            clock: 0,
            pin: Vec::new(),
            sweep_slots: Vec::new(),
            sweep_of: vec![0; capacity],
        })
    }

    /// Pin `core` (`[layer] -> experts`): no admission evicts a pinned expert.
    pub(crate) fn set_pins(&mut self, core: &[Vec<usize>]) {
        let ne = self.n_experts;
        self.pin = vec![false; self.slot_for.len()];
        for (l, row) in core.iter().enumerate() {
            for &e in row {
                if let Some(p) = self.pin.get_mut(l * ne + e) {
                    *p = true;
                }
            }
        }
    }

    /// Reserve slots for an admission without starting its potentially slow
    /// fills.  Normal callers should use [`Self::ensure`]; this split form is
    /// only for an exact caller that can overlap independent, discardable CPU
    /// work with the fills and validates the completed remap before use.
    pub(crate) fn begin_ensure<'pool, 'input>(
        &'pool mut self,
        model: &'input Arc<CmfModel>,
        layer: usize,
        picks: &'input [usize],
        triples: &'input [(usize, usize, usize)],
        shared: Option<(usize, usize, usize)>,
    ) -> Option<QwenGpuPendingEnsure<'pool, 'input>> {
        self.clock = self.clock.saturating_add(1);
        let now = self.clock;
        let shared_slot = if let Some(triple) = shared {
            let slot = *self.shared_slot.get(layer)?;
            if slot != u32::MAX {
                self.last[slot as usize] = now;
                slot
            } else {
                let slot = self.free.pop().or_else(|| {
                    self.owner
                        .iter()
                        .enumerate()
                        // A shared expert is pinned for the model lifetime.
                        .filter(|(_, o)| o.is_some_and(|(_, e)| e != usize::MAX))
                        .min_by_key(|(slot, _)| self.last[*slot])
                        .map(|(slot, _)| slot)
                })?;
                if !crate::gpu_wgpu::dsv4_global_slot_fill(model, slot, triple) {
                    if self.owner[slot].is_none() {
                        self.free.push(slot);
                    }
                    return None;
                }
                if let Some(old) = self.owner[slot] {
                    if old.1 == usize::MAX {
                        self.shared_slot[old.0] = u32::MAX;
                    } else {
                        self.slot_for[old.0 * self.n_experts + old.1] = u32::MAX;
                        self.occupancy[old.0] = self.occupancy[old.0].saturating_sub(1);
                    }
                }
                self.owner[slot] = Some((layer, usize::MAX));
                self.shared_slot[layer] = slot as u32;
                self.occupancy[layer] += 1;
                self.last[slot] = now;
                slot as u32
            }
        } else {
            0
        };
        // The HashMap implementation decayed every observed key by scanning
        // the whole table each 64 layer calls. With a dense 48×512 table that
        // scan is unnecessary: apply the same shifts lazily when a key is
        // next touched. Admission only examines current picks, so behaviour is
        // identical while idle experts cost zero work.
        let epoch = (now / 64).min(u32::MAX as u64) as u32;
        let base = layer.checked_mul(self.n_experts)?;
        for &expert in picks {
            if expert >= self.n_experts {
                return None;
            }
            let key = base + expert;
            let delta = epoch.saturating_sub(self.seen_epoch[key]);
            self.seen[key] = if delta >= u16::BITS {
                0
            } else {
                self.seen[key] >> delta
            };
            self.seen_epoch[key] = epoch;
            self.seen[key] = self.seen[key].saturating_add(1);
            let slot = self.slot_for[key];
            if slot != u32::MAX {
                self.last[slot as usize] = now;
                self.sweep_of[slot as usize] = 0;
            }
        }
        let quota = std::env::var(self.fetch_max_env)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(self.fetch_quota);
        let min_seen = std::env::var(self.fetch_min_env)
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(self.fetch_min_seen);
        // phase 1: reserve a slot per prefetch (the bookkeeping is serial)
        let mut plan: Vec<(usize, usize)> = Vec::new();
        for &expert in picks {
            let key = base + expert;
            if self.slot_for[key] != u32::MAX || plan.len() >= quota || self.seen[key] < min_seen {
                continue;
            }
            if triples.get(expert).is_none() {
                return None;
            }
            let victim = self.victim(layer, picks)?;
            if let Some(old) = self.owner[victim] {
                self.dropped(old);
                if old.1 == usize::MAX {
                    self.shared_slot[old.0] = u32::MAX;
                } else {
                    self.slot_for[old.0 * self.n_experts + old.1] = u32::MAX;
                    self.occupancy[old.0] = self.occupancy[old.0].saturating_sub(1);
                }
            }
            self.owner[victim] = Some((layer, expert));
            self.slot_for[key] = victim as u32;
            self.occupancy[layer] += 1;
            self.last[victim] = now;
            if fill_trace() {
                eprintln!(
                    "fill prefetch layer={layer} expert={expert} slot={victim} seen={}",
                    self.seen[key]
                );
            }
            plan.push((victim, expert));
        }
        Some(QwenGpuPendingEnsure {
            pool: Some(self),
            model,
            picks,
            triples,
            layer,
            base,
            shared_slot,
            plan,
        })
    }

    pub(crate) fn ensure(
        &mut self,
        model: &Arc<CmfModel>,
        layer: usize,
        picks: &[usize],
        triples: &[(usize, usize, usize)],
        shared: Option<(usize, usize, usize)>,
    ) -> Option<(Vec<u32>, u32)> {
        self.begin_ensure(model, layer, picks, triples, shared)?.finish()
    }
}

fn err(s: impl Into<String>) -> CmfError {
    CmfError::Parse(format!("qwen4_exp: {}", s.into()))
}

fn f(model: &CmfModel, name: &str) -> Result<Vec<f32>, CmfError> {
    load_f32(model, name, &Overlay::None).map_err(err)
}

fn t(model: &Arc<CmfModel>, name: &str) -> Result<QTensor, CmfError> {
    load_matrix(model, name, false, &Overlay::None)
}

/// A matrix the file keeps in half precision. With no device the host reads
/// it from the mapping: the f32 copies of the hyper-connections alone were
/// 1.3 GB of a phone's memory for Qwen4-35B-A3B, and the f32 kernel, which
/// keeps the scalar order of the sums, took a third of a token. A device
/// path builds its graphs from the f32 view and keeps it.
fn t_half(model: &Arc<CmfModel>, name: &str) -> Result<QTensor, CmfError> {
    if crate::gpu::backend_name() != "cpu" {
        return t(model, name);
    }
    QTensor::from_model_f16_mapped(model, name).map_err(err)
}

fn load_hc(model: &Arc<CmfModel>, prefix: &str, inject: bool) -> Result<GatedResidual, CmfError> {
    Ok(GatedResidual {
        norm: f(model, &format!("{prefix}hc_norm.weight"))?,
        down: t_half(model, &format!("{prefix}input_mix_weight_down.weight"))?,
        up: t_half(model, &format!("{prefix}input_mix_weight_up.weight"))?,
        inject: inject
            .then(|| t_half(model, &format!("{prefix}block_inject_weight.weight")))
            .transpose()?,
        down_idx: model.tensor_index(&format!("{prefix}input_mix_weight_down.weight")),
        up_idx: model.tensor_index(&format!("{prefix}input_mix_weight_up.weight")),
        inject_idx: inject
            .then(|| model.tensor_index(&format!("{prefix}block_inject_weight.weight")))
            .flatten(),
    })
}

impl GatedResidual {
    /// A mix of a drafter's sidecar (`dflash::PartBehind`): its card path reads the tensors themselves.
    pub(crate) fn of_parts(norm: Vec<f32>, down: QTensor, up: QTensor, inject: Option<QTensor>) -> Self {
        Self { norm, down, up, inject, down_idx: None, up_idx: None, inject_idx: None }
    }

    fn idxs(&self) -> Vec<usize> {
        let mut v = Vec::new();
        v.extend(self.down_idx);
        v.extend(self.up_idx);
        v.extend(self.inject_idx);
        v
    }
}

/// Resolve the device frame's matrices for one layer by name.
fn layer_idx(model: &CmfModel, p: &str, is_gdn: bool, has_ple: bool) -> Option<LayerIdx> {
    let ix = |n: String| model.tensor_index(&n);
    let gdn = if is_gdn {
        let q = format!("{p}linear_attn.");
        Some([
            ix(format!("{q}in_proj_qkv.weight"))?,
            ix(format!("{q}in_proj_z.weight"))?,
            ix(format!("{q}in_proj_a.weight"))?,
            ix(format!("{q}in_proj_b.weight"))?,
            ix(format!("{q}out_proj.weight"))?,
        ])
    } else {
        None
    };
    let qsa = if !is_gdn {
        let q = format!("{p}self_attn.");
        Some([
            ix(format!("{q}q_proj.weight"))?,
            ix(format!("{q}k_proj.weight"))?,
            ix(format!("{q}v_proj.weight"))?,
            ix(format!("{q}o_proj.weight"))?,
            ix(format!("{q}indexer.index_qk_proj.weight"))?,
        ])
    } else {
        None
    };
    let ple = if has_ple {
        Some((
            ix(format!("{p}ple.key_proj.weight"))?,
            ix(format!("{p}ple.value_proj.weight"))?,
        ))
    } else {
        None
    };
    Some(LayerIdx {
        gdn,
        qsa,
        ple,
        router: ix(format!("{p}mlp.gate.weight"))?,
        shared_gate: ix(format!("{p}mlp.shared_expert_gate.weight")),
    })
}

fn load_gdn(model: &Arc<CmfModel>, prefix: &str) -> Result<GdnWeights, CmfError> {
    Ok(GdnWeights {
        in_proj_qkv: t(model, &format!("{prefix}in_proj_qkv.weight"))?,
        in_proj_z: t(model, &format!("{prefix}in_proj_z.weight"))?,
        in_proj_a: t(model, &format!("{prefix}in_proj_a.weight"))?,
        in_proj_b: t(model, &format!("{prefix}in_proj_b.weight"))?,
        conv1d: f(model, &format!("{prefix}conv1d.weight"))?,
        a_log: f(model, &format!("{prefix}A_log"))?,
        dt_bias: f(model, &format!("{prefix}dt_bias"))?,
        norm: f(model, &format!("{prefix}norm.weight"))?,
        out_proj: t(model, &format!("{prefix}out_proj.weight"))?,
    })
}

fn load_qsa(model: &Arc<CmfModel>, prefix: &str) -> Result<QsaWeights, CmfError> {
    Ok(QsaWeights {
        q_proj: t(model, &format!("{prefix}q_proj.weight"))?,
        k_proj: t(model, &format!("{prefix}k_proj.weight"))?,
        v_proj: t(model, &format!("{prefix}v_proj.weight"))?,
        o_proj: t(model, &format!("{prefix}o_proj.weight"))?,
        q_norm: f(model, &format!("{prefix}q_norm.weight"))?,
        k_norm: f(model, &format!("{prefix}k_norm.weight"))?,
        index_qk: t(model, &format!("{prefix}indexer.index_qk_proj.weight"))?,
        index_q_norm: f(model, &format!("{prefix}indexer.q_norm.weight"))
            .or_else(|_| f(model, &format!("{prefix}indexer.q_layernorm.weight")))?,
        index_k_norm: f(model, &format!("{prefix}indexer.k_norm.weight"))
            .or_else(|_| f(model, &format!("{prefix}indexer.k_layernorm.weight")))?,
    })
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

fn is_prime(value: usize) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut d = 3usize;
    while d <= value / d {
        if value.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

fn nth_prime_after(start: usize, count: usize) -> usize {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

fn ple_tables(
    qc: &Qwen4ExpConfig,
    vocab: usize,
    ple_index: usize,
) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let max_mul = i64::MAX as u64 / vocab.max(1) as u64;
    let half_bound = (max_mul / 2).max(1);
    let base = qc.seed.wrapping_add(PRIME_1.wrapping_mul(ple_index as u64));
    let multipliers = (0..qc.ngram_size)
        .map(|i| {
            let v = base.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((i + 1) as u64));
            (2 * (splitmix64(v) % half_bound) + 1) as i64
        })
        .collect();
    let heads = (qc.ngram_size - 1) * qc.heads_per_ngram;
    let mut sizes = Vec::with_capacity(heads);
    let mut offsets = Vec::with_capacity(heads);
    let mut off = 0i64;
    for head in 0..heads {
        let global = ple_index * heads + head;
        let sz = nth_prime_after(qc.ngram_vocab_size_base - 1, global + 1) as i64;
        sizes.push(sz);
        offsets.push(off);
        off += sz;
    }
    (multipliers, sizes, offsets)
}

fn load_ple(
    model: &Arc<CmfModel>,
    prefix: &str,
    qc: &Qwen4ExpConfig,
    vocab: usize,
    ple_index: usize,
) -> Result<PleWeights, CmfError> {
    let mut shards = Vec::with_capacity(qc.split_ngram_parts);
    for si in 0..qc.split_ngram_parts {
        shards.push(t(
            model,
            &format!("{prefix}ple_embedding.ngram_embedding.shard_{si}.weight"),
        )?);
    }
    let first = shards
        .first()
        .ok_or_else(|| err("PLE has no embedding shards"))?;
    let (rows_per_shard, row_dim) = (first.rows(), first.cols());
    if shards
        .iter()
        .any(|s| s.rows() != rows_per_shard || s.cols() != row_dim)
    {
        return Err(err("PLE embedding shard shapes disagree"));
    }
    let (multipliers, vocab_sizes, offsets) = ple_tables(qc, vocab, ple_index);
    Ok(PleWeights {
        shards,
        rows_per_shard,
        row_dim,
        key_proj: t(model, &format!("{prefix}key_proj.weight"))?,
        value_proj: t(model, &format!("{prefix}value_proj.weight"))?,
        norm_key: f(model, &format!("{prefix}norm_key.weight"))?,
        norm_query: f(model, &format!("{prefix}norm_query.weight"))?,
        norm_conv: f(model, &format!("{prefix}norm_conv.weight"))?,
        conv: f(model, &format!("{prefix}conv1d.weight"))?,
        multipliers,
        vocab_sizes,
        offsets,
    })
}

/// The model read last is Qwen4-35B-A3B (`qwen4_moe`): the speed switches measured on it default on there
/// (`measured_default`). `load` sets it before any device path of the model starts.
static QWEN4_MOE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The default of a speed switch measured on Qwen4-35B-A3B alone (an L4, KL against bf16 within the paths' noise):
/// on for that model, off for the rest of the family until measured there.
pub(crate) fn measured_default() -> bool {
    QWEN4_MOE.load(std::sync::atomic::Ordering::Relaxed)
}

/// A speed switch: `env` = "1" on, "0" off, unset `measured_default`.
pub(crate) fn measured_switch(env: &str) -> bool {
    match std::env::var(env).ok().as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => measured_default(),
    }
}

/// Load the dedicated stack. All large matrices remain mmap-backed QTensor
/// views, so loading does not allocate a second copy of the model.
type Stack = (Arc<Globals>, Arc<Vec<Layer>>, Cfg);

/// `load`, once for all the pipelines of a model (the slots of a server): they share the stack's host side, 300 MB of row
/// and column scales for an 8-bit file, and each has a `State` of its own.
pub fn load_shared(model: &Arc<CmfModel>, arch: &ModelArch) -> Result<(Arc<Globals>, Arc<Vec<Layer>>, Cfg, State), CmfError> {
    type Kept = (usize, std::sync::Weak<Globals>, std::sync::Weak<Vec<Layer>>, Cfg);
    static STACKS: std::sync::Mutex<Vec<Kept>> = std::sync::Mutex::new(Vec::new());
    let mut stacks = STACKS.lock().unwrap_or_else(|e| e.into_inner());
    stacks.retain(|s| s.1.strong_count() > 0 && s.2.strong_count() > 0);
    // (the stack holds the model: while it stands the address is that model's)
    let at = Arc::as_ptr(model) as usize;
    let found: Option<Stack> = stacks.iter().filter(|s| s.0 == at).find_map(|s| Some((s.1.upgrade()?, s.2.upgrade()?, s.3.clone())));
    if let Some((globals, layers, cfg)) = found {
        let mut state = State::new(layers.len());
        loop_host_only(&globals, &mut state);
        return Ok((globals, layers, cfg, state));
    }
    // An 8-bit tensor's scales lie behind its values: opened one by one with the system reading ahead, the experts of a
    // 56 GB file cost 27 GB of reads and half a minute. The scales' pages are asked for together, and nothing around them.
    let whole = |random: bool| crate::expert_store::advise_whole(model, random);
    whole(true);
    let tails = model.tensors.iter().filter(|e| e.dtype == TensorDtype::Q8_2f && e.shape.len() == 2 && e.name.contains(".experts."));
    crate::expert_store::rows_will_need(model, tails.filter_map(|e| model.entry_bytes(e).get(e.shape[0] * e.shape[1]..)));
    let loaded = load(model, arch);
    whole(false);
    let (globals, layers, cfg, state) = loaded?;
    let (globals, layers) = (Arc::new(globals), Arc::new(layers));
    stacks.push((at, Arc::downgrade(&globals), Arc::downgrade(&layers), cfg.clone()));
    Ok((globals, layers, cfg, state))
}

pub fn load(
    model: &Arc<CmfModel>,
    arch: &ModelArch,
) -> Result<(Globals, Vec<Layer>, Cfg, State), CmfError> {
    QWEN4_MOE.store(arch.arch_name == "qwen4_moe", std::sync::atomic::Ordering::Relaxed);
    let qc = arch
        .qwen4_exp
        .as_ref()
        .ok_or_else(|| err("missing qwen4_exp descriptor"))?;
    if qc.hc_count == 0 || qc.indexer_compress_ratio == 0 || qc.ngram_size < 2 {
        return Err(err("invalid zero geometry"));
    }
    let gdn = GdnCfg {
        num_v_heads: arch.linear_num_value_heads.unwrap_or(48),
        num_k_heads: arch.linear_num_key_heads.unwrap_or(16),
        key_head_dim: arch.linear_key_head_dim.unwrap_or(128),
        value_head_dim: arch.linear_value_head_dim.unwrap_or(128),
        conv_kernel: arch.linear_conv_kernel_dim.unwrap_or(4),
        hidden_size: arch.hidden_size,
        rms_eps: arch.rms_norm_eps,
        output_gate_sigmoid: true,
    };
    let eos = model
        .header
        .tokenizer_config
        .as_ref()
        // The generation bundle lists both <|im_end|> and <|endoftext|>.
        // PLE segmentation uses text_config.eos_token_id, which for this
        // release is the pad/BOS id (248044), not the first generation stop.
        .and_then(|tc| {
            tc.pad_token_id
                .or(tc.bos_token_id)
                .or_else(|| tc.eos_token_ids.last().copied())
        })
        .unwrap_or(248_044);
    let cfg = Cfg {
        hidden: arch.hidden_size,
        hc: qc.hc_count,
        eps: arch.rms_norm_eps,
        n_heads: arch.num_attention_heads,
        n_kv_heads: arch.num_kv_heads,
        head_dim: arch.head_dim,
        rotary_dim: ((arch.head_dim as f32 * arch.partial_rotary_factor) as usize).max(2),
        index_heads: qc.indexer_n_heads,
        index_kv_heads: qc.indexer_kv_heads,
        index_dim: qc.indexer_head_dim,
        index_budget: qc.indexer_budget,
        compress_ratio: qc.indexer_compress_ratio,
        gdn,
        ngram_size: qc.ngram_size,
        heads_per_ngram: qc.heads_per_ngram,
        ple_kernel: qc.ple_conv_kernel_size,
        ple_dilation: qc.ngram_size,
        eos,
    };
    if cfg.n_heads % cfg.n_kv_heads != 0 || cfg.index_kv_heads != 1 {
        return Err(err("unsupported QSA head grouping"));
    }

    // The loop adapter beside the file (`<stem>.loop.cmf`) and the pass count of this run, settled before the
    // stack is read: more than one pass with no adapter for it, or an adapter of another function or another
    // base, is an error here and never a stock run under a looped name.
    let ple_layers: Vec<usize> = qc.ple_layer_ids.iter().filter_map(|&id| id.checked_sub(1)).collect();
    let loop_err = |e: String| CmfError::Parse(format!("qwen4 loop: {e}"));
    let looped = LoopAdapter::load(
        model,
        &crate::qwen4_loop::Base { hidden: cfg.hidden, hc: cfg.hc, layers: arch.num_layers, ple_layers: &ple_layers },
    )
    .map_err(loop_err)?;
    if let Some(a) = &looped {
        // The CUDA path walks the passes on the card (`gpu_cuda::qwen4`) and the wgpu frames walk them over an
        // unrolled device stack (`loop_on_wgpu`); anywhere else a looped token is the host path's
        // (`loop_host_only`), and there a run that forbids the host path cannot be served. On a card that switch
        // keeps its meaning: a card that refuses the stack ends the run with the reason.
        if !loop_on_card(a) && std::env::var("CMF_QWEN_HOST_FALLBACK").is_ok_and(|v| v.trim() == "0") {
            return Err(loop_err(format!(
                "T={} passes run on a CUDA card, on a wgpu card (per_loop cache) or on the host path, and CMF_QWEN_HOST_FALLBACK=0 forbids the host path; unset it, or run one pass ({}=1)",
                a.passes(),
                crate::qwen4_loop::ENV_LOOPS
            )));
        }
        a.announce(&loop_place(a));
    }
    // A looped run and the one-pass run beside it are told what the other runs on (`qwen4_loop::arms_note`).
    crate::qwen4_loop::announce_arms(&model.path, looped.is_some(), looped.as_ref().map_or_else(loop_backend_walks, loop_on_card));

    let head_hc = load_hc(model, "model.hyper_connection_mixer.", false)?;
    let lm_head_idx = model.tensor_index("lm_head.weight");
    let embed_idx = model.tensor_index("model.embed_tokens.weight");
    let mut skeleton_idxs: Vec<usize> = head_hc.idxs();
    skeleton_idxs.extend(lm_head_idx);
    // with an MTP sidecar the draft chain re-embeds on the card: the table
    // joins the skeleton so the expert arena is sized around it
    if std::env::var("CMF_QWEN_MTP").as_deref() != Ok("0")
        && std::env::var("CMF_QWEN_MTP_DEVICE_DRAFT").as_deref() == Ok("1")
    {
        let side = cortiq_core::mtp_sidecar_path(&model.path);
        if mtp_embedded(model) || (side != model.path && side.exists()) {
            skeleton_idxs.extend(embed_idx);
        }
    }
    let globals_partial = (
        t(model, "model.embed_tokens.weight")?,
        t(model, "lm_head.weight")?,
        head_hc,
    );
    let ahead = (crate::gpu::backend_name() == "cpu").then(|| crate::moe_read::Ahead::new(model)).flatten().map(Arc::new);
    let mut layers = Vec::with_capacity(arch.num_layers);
    let mut ple_index = 0usize;
    for li in 0..arch.num_layers {
        let p = format!("model.layers.{li}.");
        let mixer = match arch.layer_types.get(li) {
            Some(LayerType::LinearAttention) => {
                Mixer::Gdn(load_gdn(model, &format!("{p}linear_attn."))?)
            }
            _ => Mixer::Qsa(load_qsa(model, &format!("{p}self_attn."))?),
        };
        let ple = if qc.ple_layer_ids.contains(&(li + 1)) {
            let w = load_ple(model, &format!("{p}ple."), qc, arch.vocab_size, ple_index)?;
            ple_index += 1;
            Some(w)
        } else {
            None
        };
        let mut moe = match build_ffn_at(model, arch, &p, false, &Overlay::None)? {
            FfnKind::Moe(m) => m,
            _ => return Err(err(format!("layer {li} is not MoE"))),
        };
        if let Ok(r) = t_half(model, &format!("{p}mlp.gate.weight"))
            && (r.rows(), r.cols()) == (moe.router.rows(), moe.router.cols())
        {
            moe.router = r;
        }
        let expert_ids: Vec<_> = moe
            .experts
            .iter()
            .map(|e| {
                Some((
                    e.gate_proj.model_idx()?,
                    e.up_proj.model_idx()?,
                    e.down_proj.model_idx()?,
                ))
            })
            .collect::<Option<_>>()
            .ok_or_else(|| err(format!("layer {li} experts are not mmap-backed")))?;
        let shared_ids = moe
            .shared
            .as_ref()
            .and_then(|(e, _)| {
                Some((
                    e.gate_proj.model_idx()?,
                    e.up_proj.model_idx()?,
                    e.down_proj.model_idx()?,
                ))
            })
            .ok_or_else(|| err(format!("layer {li} shared expert is not mmap-backed")))?;
        let attn_hc = load_hc(model, &format!("{p}attn_hyper_connection."), true)?;
        let mlp_hc = load_hc(model, &format!("{p}mlp_hyper_connection."), true)?;
        let idx = layer_idx(model, &p, matches!(mixer, Mixer::Gdn(_)), ple.is_some());
        let latent = Latent::load(model, &p, moe.experts.len(), arch.hidden_size)?;
        if let Some(lt) = &latent {
            #[cfg(feature = "gpu")]
            LATENT_LOADED.store(true, std::sync::atomic::Ordering::Relaxed);
            // the device frame reads D, U and the shared expert as resident skeleton weights
            skeleton_idxs.extend(lt.down_idx);
            skeleton_idxs.extend(lt.up_idx);
            if let Some((se, _)) = &moe.shared {
                skeleton_idxs.extend([se.gate_proj.model_idx(), se.up_proj.model_idx(), se.down_proj.model_idx()].into_iter().flatten());
            }
        }
        skeleton_idxs.extend(attn_hc.idxs());
        skeleton_idxs.extend(mlp_hc.idxs());
        if let Some(ix) = &idx {
            skeleton_idxs.extend(ix.gdn.iter().flatten().copied());
            skeleton_idxs.extend(ix.qsa.iter().flatten().copied());
            if let Some((k, v)) = ix.ple {
                skeleton_idxs.extend([k, v]);
            }
            skeleton_idxs.push(ix.router);
            skeleton_idxs.extend(ix.shared_gate);
        }
        layers.push(Layer {
            attn_hc,
            mlp_hc,
            mixer,
            moe,
            ple,
            expert_ids,
            shared_ids: Some(shared_ids),
            idx,
            latent,
            ahead: ahead.clone(),
        });
    }
    let globals = Globals {
        embed: globals_partial.0,
        lm_head: globals_partial.1,
        head_hc: globals_partial.2,
        lm_head_idx,
        embed_idx,
        skeleton_idxs,
        looped,
    };
    let mut state = State::new(layers.len());
    loop_host_only(&globals, &mut state);
    if let Some(ahead) = &ahead {
        let t0 = std::time::Instant::now();
        let (kept, of) = ahead.keep(&layers.iter().flat_map(Layer::dense).chain([&globals.lm_head]).collect::<Vec<_>>());
        if std::env::var_os("CMF_QWEN_PROF").is_some() {
            eprintln!("qwen-prof keep {} of {} MB in {:.2}s", kept >> 20, of >> 20, t0.elapsed().as_secs_f64());
        }
    }
    Ok((globals, layers, cfg, state))
}

/// Passes of the core layers per token: 1 for a stock stack, T under a loop adapter (`qwen4_loop`).
pub fn loop_passes(globals: &Globals) -> usize {
    globals.looped.as_ref().map_or(1, LoopAdapter::passes)
}

/// Whether the CUDA card walks a looped stack's passes: the CUDA backend is the selected one. Its walk of a step
/// is the adapter's own (`gpu_cuda::qwen4`, `LoopAdapter::schedule`).
fn loop_on_cuda() -> bool {
    #[cfg(feature = "cuda")]
    {
        crate::gpu_cuda::selected()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Whether the wgpu device frames are the ones a stack of this process would take: the wgpu backend is the
/// selected one and the frames are not switched off.
fn loop_backend_wgpu() -> bool {
    #[cfg(feature = "gpu")]
    {
        !loop_on_cuda() && crate::gpu_wgpu::selected() && std::env::var("CMF_QWEN_DEVICE").as_deref() != Ok("0")
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// Whether the wgpu device frames walk this looped stack's passes (`forward_tokens_card`): the backend is theirs
/// and the cache is the per-loop one. The frames keep a layer's state by device slot, and a looped stack is laid
/// out with a slot for every visit of a layer in the token's walk (`LoopAdapter::device_slots`), which is that
/// cache; the last-loop cache, where a pass's writes are set aside, keeps to the host path on this backend.
fn loop_on_wgpu(a: &LoopAdapter) -> bool {
    a.kv() == KvPolicy::PerLoop && loop_backend_wgpu()
}

/// A card walks this looped stack's passes, the CUDA one or the wgpu one.
fn loop_on_card(a: &LoopAdapter) -> bool {
    loop_on_cuda() || loop_on_wgpu(a)
}

/// The backend in use walks a looped stack on its card (under the default cache), for the note a one-pass run
/// beside an adapter is given about its other arm.
fn loop_backend_walks() -> bool {
    loop_on_cuda() || loop_backend_wgpu()
}

/// Speculation rounds under a looped stack, on a card that walks its passes with the per-loop cache;
/// `CMF_QWEN_LOOP_MTP=0` turns them off. The window that verifies the drafts is a looped pass like any step, and
/// the rows it does not keep are taken back in every pass's state (on the wgpu card every device slot keeps its
/// own window snapshots, the unrolled ones included), so each token that stands is the looped model's. The draft
/// head was trained on the stock model's states; a looped stack accepts its drafts about as often (61 % of them
/// at two passes and 67 % at three on the L4 under CUDA, q4tp), and the text parts from the run without drafts
/// only where the stock model's does: at a near-tie that the window's precision decides the other way.
fn loop_drafts(a: &LoopAdapter) -> bool {
    loop_on_card(a) && a.kv() == KvPolicy::PerLoop && !std::env::var("CMF_QWEN_LOOP_MTP").is_ok_and(|v| v.trim() == "0")
}

/// The card does not take this stack (or stopped taking it): the sequence goes on along the host path. A looped
/// run is then no longer on the code a one-pass run of the same command uses, and says so once
/// (`qwen4_loop::arms_note`; the load line could not know).
#[cfg(feature = "cuda")]
fn cuda_refused(globals: &Globals, state: &mut State) {
    state.cuda_off = true;
    if globals.looped.is_some() {
        loop_left_card();
    }
}

/// Where a looped stack runs and whether it drafts, for the load line.
fn loop_place(a: &LoopAdapter) -> String {
    let drafts = if loop_drafts(a) { "MTP drafts on (CMF_QWEN_LOOP_MTP=0 turns them off)" } else { "MTP drafts off" };
    if loop_on_cuda() {
        format!("CUDA card (the host path if it refuses the stack), {drafts}")
    } else if loop_on_wgpu(a) {
        format!("wgpu card, a state slot for every pass of a core layer (the host path if it refuses the stack), {drafts}")
    } else if loop_backend_wgpu() {
        // the last-loop cache under the wgpu backend
        format!("host path (the wgpu card walks the per_loop cache alone), {drafts}")
    } else {
        format!("host path, {drafts}")
    }
}

/// A looped stack (T > 1) keeps off the wgpu device frames wherever they would not walk its passes
/// (`loop_on_wgpu`: another backend, the last-loop cache) or cannot (a stack cut over several cards: the anchor,
/// the exits and every pass's state are one card's): a token the stock frames answered would be the stock model's
/// under a looped name. `device_off` is set at load and again at every forward (a new cut of the stack,
/// `set_cards`, clears it); `forward_tokens_card`, `forward_cards`, `forward_stream_device` and `spec_round_card`
/// read it before they do anything. Where the frames do walk the passes they refuse what they do not carry
/// themselves and set it then. The CUDA path walks the passes itself, so its switch is set only in a build
/// without it; when the card refuses a looped stack `cuda_forward` sets it. Either way the sequence goes on along
/// the host path, which walks the passes too.
fn loop_host_only(globals: &Globals, state: &mut State) {
    let Some(a) = globals.looped.as_ref() else { return };
    if !loop_on_wgpu(a) {
        state.device_off = true;
    }
    #[cfg(feature = "gpu")]
    if state.split_cards.len() > 1 && !state.device_off {
        host_fallback_or_exit("a looped stack is not cut over several wgpu cards");
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("qwen4 loop: a looped stack is not cut over several wgpu cards; it runs on the host path");
        }
        loop_left_card();
        state.device_off = true;
    }
    if !cfg!(feature = "cuda") {
        state.cuda_off = true;
    }
}

/// A looped sequence that started (or was to start) on a card goes on along the host path: it is then no longer
/// on the code a one-pass run of the same command uses, and says so once (`qwen4_loop::arms_note`; the load line
/// could not know).
#[cfg(any(feature = "gpu", feature = "cuda"))]
fn loop_left_card() {
    crate::qwen4_loop::announce_arms(std::path::Path::new(""), true, false);
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn group_rms_zero_into(x: &[f32], weight: &[f32], group: usize, eps: f64, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    debug_assert!(group > 0 && x.len().is_multiple_of(group));
    for (gi, chunk) in x.chunks(group).enumerate() {
        let ss = chunk.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
        let inv = (ss / group as f64 + eps).sqrt().recip() as f32;
        let off = gi * group;
        for j in 0..group {
            out[off + j] = chunk[j] * inv * (1.0 + weight[off + j]);
        }
    }
}

fn group_rms_zero(x: &[f32], weight: &[f32], group: usize, eps: f64) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    group_rms_zero_into(x, weight, group, eps, &mut out);
    out
}

fn hc_mix(
    w: &GatedResidual,
    hyper: &[f32],
    cfg: &Cfg,
    pool: Option<&Pool>,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let mut normed = crate::attention::take_buf(hyper.len());
    group_rms_zero_into(hyper, &w.norm, cfg.hidden, cfg.eps, &mut normed);
    let mut low = crate::attention::take_buf(w.down.rows());
    // `down` and the four-row injection gate read the same normalized
    // 4-stream state. Run their rows under one pool publication: on the
    // Qwen stack this removes 96 barriers per token while preserving each
    // row's exact dot-product order.
    let mut inject = w.inject.as_ref().map(|iw| vec![0.0f32; iw.rows()]);
    match (&w.inject, inject.as_mut()) {
        (Some(iw), Some(inj)) => {
            QTensor::matvec_many([&w.down, iw], &normed, [&mut low, inj], pool)
        }
        _ => w.down.matvec(&normed, &mut low, pool),
    }
    for v in &mut low {
        *v = silu(*v / cfg.hc as f32);
    }
    let mut mix = crate::attention::take_buf(hyper.len());
    w.up.matvec(&low, &mut mix, pool);
    let mut folded = vec![0.0f32; cfg.hidden];
    for stream in 0..cfg.hc {
        let off = stream * cfg.hidden;
        for d in 0..cfg.hidden {
            folded[d] += sigmoid(mix[off + d]) * normed[off + d] / cfg.hc as f32;
        }
    }
    let inject = inject.map(|mut v| {
        for x in &mut v {
            *x = 2.0 * sigmoid(*x / cfg.hc as f32);
        }
        v
    });
    crate::attention::recycle_buf(&mut mix);
    crate::attention::recycle_buf(&mut low);
    crate::attention::recycle_buf(&mut normed);
    (folded, inject)
}

/// [`hc_mix`] over the hyper states of `b` tokens; the injection weights come `hc` a token.
fn hc_mix_batch(w: &GatedResidual, hypers: &[f32], b: usize, cfg: &Cfg, pool: Option<&Pool>) -> (Vec<f32>, Vec<f32>) {
    let n = cfg.hc * cfg.hidden;
    let mm = |q: &QTensor, xs: &[f32]| {
        let mut out = vec![0.0f32; b * q.rows()];
        q.matmat(xs, b, &mut out, pool);
        out
    };
    let mut normed = vec![0.0f32; b * n];
    for (x, y) in hypers.chunks(n).zip(normed.chunks_mut(n)) {
        group_rms_zero_into(x, &w.norm, cfg.hidden, cfg.eps, y);
    }
    let mut low = mm(&w.down, &normed);
    for v in &mut low {
        *v = silu(*v / cfg.hc as f32);
    }
    let mix = mm(&w.up, &low);
    let mut folded = vec![0.0f32; b * cfg.hidden];
    for ((folded, mix), normed) in folded.chunks_mut(cfg.hidden).zip(mix.chunks(n)).zip(normed.chunks(n)) {
        for (mix, normed) in mix.chunks(cfg.hidden).zip(normed.chunks(cfg.hidden)) {
            for d in 0..cfg.hidden {
                folded[d] += sigmoid(mix[d]) * normed[d] / cfg.hc as f32;
            }
        }
    }
    let mut inject = w.inject.as_ref().map_or(Vec::new(), |iw| mm(iw, &normed));
    for x in &mut inject {
        *x = 2.0 * sigmoid(*x / cfg.hc as f32);
    }
    (folded, inject)
}

fn inject(hyper: &mut [f32], block: &[f32], weights: &[f32], cfg: &Cfg) {
    for stream in 0..cfg.hc {
        let off = stream * cfg.hidden;
        for d in 0..cfg.hidden {
            hyper[off + d] += weights[stream] * block[d];
        }
    }
}

fn trace_stats(label: &str, li: usize, position: usize, values: &[f32]) {
    if std::env::var_os("CMF_QWEN_TRACE").is_none() {
        return;
    }
    let mut sumsq = 0.0f64;
    let mut max = 0.0f32;
    let mut finite = 0usize;
    for &v in values {
        if v.is_finite() {
            sumsq += (v as f64) * (v as f64);
            max = max.max(v.abs());
            finite += 1;
        }
    }
    let rms = if finite == 0 {
        f64::NAN
    } else {
        (sumsq / finite as f64).sqrt()
    };
    eprintln!(
        "qwen4_exp pos={position} layer={li:02} {label}: rms={rms:.6} max={max:.6} finite={finite}/{}",
        values.len()
    );
}

fn dump_values(label: &str, li: usize, position: usize, values: &[f32]) {
    let Some(root) = std::env::var_os("CMF_QWEN_DUMP") else {
        return;
    };
    if let Ok(wanted) = std::env::var("CMF_QWEN_DUMP_LAYER")
        && wanted.parse::<usize>().ok() != Some(li)
    {
        return;
    }
    let root = std::path::PathBuf::from(root);
    if std::fs::create_dir_all(&root).is_err() {
        return;
    }
    let bytes = unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    };
    let _ = std::fs::write(
        root.join(format!("p{position:06}_l{li:02}_{label}.f32")),
        bytes,
    );
}

/// `CMF_QWEN_DEVICE_TAP=<layer>`: the host path's intermediates of that
/// layer, kept for the device path to compare against (check mode).
static TAP: std::sync::Mutex<Vec<(String, usize, usize, Vec<f32>)>> =
    std::sync::Mutex::new(Vec::new());

fn tap_layer() -> Option<usize> {
    std::env::var("CMF_QWEN_DEVICE_TAP").ok()?.parse().ok()
}

#[cfg(feature = "cuda")]
thread_local! {
    /// Check mode of the CUDA path: while armed, every stage the host path
    /// observes on this thread is kept (label, layer, values).
    static CUDA_TAP: std::cell::RefCell<Option<Vec<(String, usize, Vec<f32>)>>> = const { std::cell::RefCell::new(None) };
}

fn observe(label: &str, li: usize, position: usize, values: &[f32]) {
    #[cfg(feature = "cuda")]
    CUDA_TAP.with(|t| {
        if let Some(rows) = t.borrow_mut().as_mut() {
            rows.push((label.to_string(), li, values.to_vec()));
        }
    });
    if tap_layer() == Some(li) && position < 3 {
        TAP.lock()
            .unwrap()
            .push((label.to_string(), li, position, values.to_vec()));
    }
    trace_stats(label, li, position, values);
    dump_values(label, li, position, values);
}

fn rms_zero_head(v: &mut [f32], weight: &[f32], head_dim: usize, eps: f64) {
    for head in v.chunks_mut(head_dim) {
        let ss = head.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
        let inv = (ss / head_dim as f64 + eps).sqrt().recip() as f32;
        for (x, &w) in head.iter_mut().zip(weight) {
            *x *= inv * (1.0 + w);
        }
    }
}

thread_local! {
    /// The images of the prompt the host path is running on this thread (`host_media`): `rope` turns a position of
    /// the prompt by its interleaved MRoPE table and an image pad's embedding is the tower's row. The host path runs
    /// a sequence's attention on the thread that called it.
    static HOST_MEDIA: std::cell::RefCell<Option<std::sync::Arc<crate::qwen4_vision::Media>>> = const { std::cell::RefCell::new(None) };
}

/// Puts the previous host images back when dropped.
struct HostMedia(Option<std::sync::Arc<crate::qwen4_vision::Media>>);

impl Drop for HostMedia {
    fn drop(&mut self) {
        let prev = self.0.take();
        HOST_MEDIA.with(|m| *m.borrow_mut() = prev);
    }
}

/// The host path runs with `media` (or without images) until the guard drops.
fn host_media(media: Option<std::sync::Arc<crate::qwen4_vision::Media>>) -> HostMedia {
    HostMedia(HOST_MEDIA.with(|m| m.replace(media)))
}

/// Sync the active prompt's interleaved MRoPE table to a wgpu/Metal `Dev`.
#[cfg(feature = "gpu")]
fn sync_wgpu_mrope(dev: &mut crate::gpu_wgpu::qwen4::Dev) -> Result<(), String> {
    HOST_MEDIA.with(|m| {
        let borrow = m.borrow();
        let table = borrow
            .as_ref()
            .filter(|_| std::env::var("CMF_QWEN_MROPE").as_deref() != Ok("0"));
        dev.set_mrope(
            table.map_or(0, |m| std::ptr::from_ref(m.as_ref()) as usize),
            table.map(|m| (&m.mrope[..], m.sections)),
        )
    })
}

/// The tower's row of position `pos` when the host path runs a prompt with images and `pos` is an image pad.
fn host_media_row(pos: usize, dst: &mut [f32]) {
    HOST_MEDIA.with(|m| {
        if let Some(r) = m.borrow().as_ref().and_then(|m| m.row(pos)) {
            dst.copy_from_slice(r);
        }
    });
}

fn rope(v: &mut [f32], pos: usize, inv_freq: &[f32], rotary_dim: usize) {
    let rd = rotary_dim.min(v.len()).min(inv_freq.len() * 2);
    let half = rd / 2;
    let p3 = HOST_MEDIA.with(|m| m.borrow().as_ref().and_then(|m| m.mrope.get(pos).map(|p| (*p, m.sections))));
    for i in 0..half {
        let at = match p3 {
            Some((p, sec)) => p[crate::sensenova::mrope_axis(i, sec)] as f32,
            None => pos as f32,
        };
        let a = (at * inv_freq[i]).cos();
        let b = (at * inv_freq[i]).sin();
        let x1 = v[i];
        let x2 = v[i + half];
        v[i] = x1 * a - x2 * b;
        v[i + half] = x2 * a + x1 * b;
    }
}

fn selected_tokens(
    q: &[f32],
    raw_keys: &[f32],
    npos: usize,
    w: &QsaWeights,
    cfg: &Cfg,
    inv_freq: &[f32],
) -> Vec<usize> {
    let cr = cfg.compress_ratio;
    let complete = npos / cr;
    let mut scores = Vec::with_capacity(complete);
    for block in 0..complete {
        let mut k = vec![0.0f32; cfg.index_dim];
        for ti in block * cr..(block + 1) * cr {
            let src = &raw_keys[ti * cfg.index_dim..(ti + 1) * cfg.index_dim];
            for (d, &x) in src.iter().enumerate() {
                k[d] += x / cr as f32;
            }
        }
        rms_zero_head(&mut k, &w.index_k_norm, cfg.index_dim, cfg.eps);
        rope(
            &mut k,
            block * cr,
            inv_freq,
            cfg.rotary_dim.min(cfg.index_dim),
        );
        let mut s = 0.0f32;
        for h in 0..cfg.index_heads {
            let qh = &q[h * cfg.index_dim..(h + 1) * cfg.index_dim];
            let dot = qh.iter().zip(&k).map(|(&a, &b)| a * b).sum::<f32>();
            s += dot.max(0.0);
        }
        scores.push((block, s / (cfg.index_dim as f32).sqrt()));
    }
    let keep = (cfg.index_budget / cr).min(complete);
    if complete > keep {
        // Ties (all-negative blocks score 0) go to the lower block, as on the card.
        scores.select_nth_unstable_by(keep, |a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        scores.truncate(keep);
    }
    let mut out = Vec::with_capacity(keep * cr + cr.saturating_sub(1));
    for (block, _) in scores {
        out.extend(block * cr..(block + 1) * cr);
    }
    out.extend(complete * cr..npos);
    out
}

fn qsa_forward(
    x: &[f32],
    w: &QsaWeights,
    cfg: &Cfg,
    st: &mut QsaState,
    position: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
) -> Vec<f32> {
    let mut iqk =
        crate::attention::take_buf((cfg.index_heads + cfg.index_kv_heads) * cfg.index_dim);
    let mut qg = crate::attention::take_buf(cfg.n_heads * cfg.head_dim * 2);
    let mut k = crate::attention::take_buf(cfg.n_kv_heads * cfg.head_dim);
    let mut v = crate::attention::take_buf(cfg.n_kv_heads * cfg.head_dim);
    // Indexer QK and attention Q/K/V all read the same folded state. Their
    // q8-family rows are independent, so publish one virtual row range to
    // the pool instead of four back-to-back barriers.
    QTensor::matvec_many(
        [&w.index_qk, &w.q_proj, &w.k_proj, &w.v_proj],
        x,
        [&mut iqk, &mut qg, &mut k, &mut v],
        pool,
    );
    let mut merged = qsa_attend(&iqk, &qg, &mut k, &v, w, cfg, st, position, inv_freq);
    let mut out = vec![0.0f32; cfg.hidden];
    w.o_proj.matvec(&merged, &mut out, pool);
    crate::attention::recycle_buf(&mut merged);
    crate::attention::recycle_buf(&mut v);
    crate::attention::recycle_buf(&mut k);
    crate::attention::recycle_buf(&mut qg);
    crate::attention::recycle_buf(&mut iqk);
    out
}

/// [`qsa_forward`] over `b` consecutive positions from `position`: the projections read their rows once for the
/// batch, the attention goes through the positions in order.
#[allow(clippy::too_many_arguments)]
fn qsa_forward_batch(
    xs: &[f32],
    b: usize,
    w: &QsaWeights,
    cfg: &Cfg,
    st: &mut QsaState,
    position: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
) -> Vec<f32> {
    let mm = |q: &QTensor, xs: &[f32]| {
        let mut out = vec![0.0f32; b * q.rows()];
        q.matmat(xs, b, &mut out, pool);
        out
    };
    let (iqk, qg, mut k, v) = (mm(&w.index_qk, xs), mm(&w.q_proj, xs), mm(&w.k_proj, xs), mm(&w.v_proj, xs));
    let mut merged = Vec::with_capacity(b * cfg.n_heads * cfg.head_dim);
    let rows = iqk.chunks(iqk.len() / b).zip(qg.chunks(qg.len() / b)).zip(k.chunks_mut(v.len() / b)).zip(v.chunks(v.len() / b));
    for (t, (((iqk, qg), k), v)) in rows.enumerate() {
        merged.extend(qsa_attend(iqk, qg, k, v, w, cfg, st, position + t, inv_freq));
    }
    mm(&w.o_proj, &merged)
}

/// The attention of one position from its projected rows; its key and value join the state.
#[allow(clippy::too_many_arguments)]
fn qsa_attend(
    iqk: &[f32],
    qg: &[f32],
    k: &mut [f32],
    v: &[f32],
    w: &QsaWeights,
    cfg: &Cfg,
    st: &mut QsaState,
    position: usize,
    inv_freq: &[f32],
) -> Vec<f32> {
    let qlen = cfg.index_heads * cfg.index_dim;
    let mut iq = crate::attention::take_buf(qlen);
    iq.copy_from_slice(&iqk[..qlen]);
    rms_zero_head(&mut iq, &w.index_q_norm, cfg.index_dim, cfg.eps);
    for h in 0..cfg.index_heads {
        rope(
            &mut iq[h * cfg.index_dim..(h + 1) * cfg.index_dim],
            position,
            inv_freq,
            cfg.rotary_dim.min(cfg.index_dim),
        );
    }
    st.raw_keys.extend_from_slice(&iqk[qlen..]);

    let mut q = crate::attention::take_buf(cfg.n_heads * cfg.head_dim);
    let mut gate = crate::attention::take_buf(q.len());
    for h in 0..cfg.n_heads {
        let src = h * cfg.head_dim * 2;
        let dst = h * cfg.head_dim;
        q[dst..dst + cfg.head_dim].copy_from_slice(&qg[src..src + cfg.head_dim]);
        gate[dst..dst + cfg.head_dim]
            .copy_from_slice(&qg[src + cfg.head_dim..src + cfg.head_dim * 2]);
    }
    rms_zero_head(&mut q, &w.q_norm, cfg.head_dim, cfg.eps);
    rms_zero_head(k, &w.k_norm, cfg.head_dim, cfg.eps);
    for h in 0..cfg.n_heads {
        rope(
            &mut q[h * cfg.head_dim..(h + 1) * cfg.head_dim],
            position,
            inv_freq,
            cfg.rotary_dim,
        );
    }
    for h in 0..cfg.n_kv_heads {
        rope(
            &mut k[h * cfg.head_dim..(h + 1) * cfg.head_dim],
            position,
            inv_freq,
            cfg.rotary_dim,
        );
    }
    st.keys.extend_from_slice(k);
    st.values.extend_from_slice(v);
    let npos = position + 1;
    let selected = selected_tokens(&iq, &st.raw_keys, npos, w, cfg, inv_freq);
    let groups = cfg.n_heads / cfg.n_kv_heads;
    let scale = (cfg.head_dim as f32).sqrt().recip();
    let mut merged = crate::attention::take_buf(cfg.n_heads * cfg.head_dim);
    for qh in 0..cfg.n_heads {
        let kvh = qh / groups;
        let qs = &q[qh * cfg.head_dim..(qh + 1) * cfg.head_dim];
        let mut scores = Vec::with_capacity(selected.len());
        let mut max = f32::NEG_INFINITY;
        for &ti in &selected {
            let ko = (ti * cfg.n_kv_heads + kvh) * cfg.head_dim;
            let s = qs
                .iter()
                .zip(&st.keys[ko..ko + cfg.head_dim])
                .map(|(&a, &b)| a * b)
                .sum::<f32>()
                * scale;
            max = max.max(s);
            scores.push(s);
        }
        let z = scores.iter().map(|&s| (s - max).exp()).sum::<f32>();
        let out = &mut merged[qh * cfg.head_dim..(qh + 1) * cfg.head_dim];
        for (&ti, &score) in selected.iter().zip(&scores) {
            let p = (score - max).exp() / z.max(f32::MIN_POSITIVE);
            let vo = (ti * cfg.n_kv_heads + kvh) * cfg.head_dim;
            for d in 0..cfg.head_dim {
                out[d] += p * st.values[vo + d];
            }
        }
        let go = qh * cfg.head_dim;
        for d in 0..cfg.head_dim {
            out[d] *= sigmoid(gate[go + d]);
        }
    }
    crate::attention::recycle_buf(&mut gate);
    crate::attention::recycle_buf(&mut q);
    crate::attention::recycle_buf(&mut iq);
    merged
}

fn shifted_token(history: &[u32], current: u32, shift: usize, eos: u32) -> u32 {
    if shift == 0 {
        return current;
    }
    if history.len() < shift {
        return eos;
    }
    let source = history.len() - shift;
    if history[source + 1..].contains(&eos) || history.last() == Some(&eos) {
        eos
    } else {
        history[source]
    }
}

/// The n-gram rows of `ids` named to the read-ahead before the first layer runs: their numbers depend on the
/// tokens alone, and each is three pages of its own in a table the page cache does not hold.
fn ple_ahead(layers: &[Layer], cfg: &Cfg, history: &[u32], ids: &[u32]) {
    let Some(ahead) = layers.first().and_then(|l| l.ahead.as_ref()) else { return };
    let tail = &history[history.len().saturating_sub(cfg.ngram_size)..];
    let mut hist: Vec<u32> = Vec::with_capacity(tail.len() + ids.len());
    hist.extend_from_slice(tail);
    let mut spans = Vec::new();
    for &id in ids {
        for w in layers.iter().filter_map(|l| l.ple.as_ref()) {
            for r in ple_row_ids(w, cfg, &hist, id) {
                let r = r as usize;
                w.shards[r / w.rows_per_shard].row_spans(r % w.rows_per_shard, &mut spans);
            }
        }
        hist.push(id);
    }
    ahead.hint(&spans);
}

fn ple_embedding(w: &PleWeights, cfg: &Cfg, history: &[u32], token: u32, pool: Option<&Pool>) -> Vec<f32> {
    let ids = ple_row_ids(w, cfg, history, token);
    let mut out = vec![0.0f32; ids.len() * w.row_dim];
    // each row is a read of its own from a table of gigabytes: all at once
    let dst = crate::pool::SendMut::new(out.as_mut_ptr());
    let read = |s: usize, e: usize| {
        for hi in s..e {
            // SAFETY: one row of `out` a head, each head taken once.
            ple_row(w, ids[hi], unsafe { std::slice::from_raw_parts_mut(dst.at(hi * w.row_dim), w.row_dim) });
        }
    };
    match pool {
        Some(p) => p.run_rows(ids.len(), &read),
        None => read(0, ids.len()),
    }
    out
}

/// One n-gram table row, dequantized into `dst` (`row_dim` long).
fn ple_row(w: &PleWeights, id: i64, dst: &mut [f32]) {
    let global = id as usize;
    let shard = global / w.rows_per_shard;
    let local = global % w.rows_per_shard;
    debug_assert!(shard < w.shards.len());
    w.shards[shard].row_f32(local, dst);
}

/// Write a token's n-gram head row ids into caller-provided `shifted` (`ngram_size`) and `out` slices.
fn ple_row_ids_into(w: &PleWeights, cfg: &Cfg, history: &[u32], token: u32, shifted: &mut [i64], out: &mut [i64]) {
    for (s, dst) in shifted[..cfg.ngram_size].iter_mut().enumerate() {
        *dst = shifted_token(history, token, s, cfg.eos) as i64;
    }
    let mut k = 0;
    for ngram in 2..=cfg.ngram_size {
        let mut mixed = shifted[0].wrapping_mul(w.multipliers[0]);
        for p in 1..ngram {
            mixed ^= shifted[p].wrapping_mul(w.multipliers[p]);
        }
        let h0 = (ngram - 2) * cfg.heads_per_ngram;
        for hi in h0..h0 + cfg.heads_per_ngram {
            out[k] = mixed.rem_euclid(w.vocab_sizes[hi]) + w.offsets[hi];
            k += 1;
        }
    }
}

/// The table rows a token's n-gram heads read, in head order.
fn ple_row_ids(w: &PleWeights, cfg: &Cfg, history: &[u32], token: u32) -> Vec<i64> {
    let n_heads = cfg.ngram_size.saturating_sub(1) * cfg.heads_per_ngram;
    let mut shifted = vec![0i64; cfg.ngram_size];
    let mut ids = vec![0i64; n_heads];
    ple_row_ids_into(w, cfg, history, token, &mut shifted, &mut ids);
    ids
}

/// Room in the page cache for what the host still reads (`CMF_QWEN_CACHE_TRIM`, on by default on the CUDA path;
/// 0 = off): once the device holds its weights and the arena is prefilled, the file's pages other than the n-gram
/// table are dropped from this process's mapping and from the page cache (they are on the card, or come back on
/// demand), and the table is read ahead, as much of it as the RAM still holds beside `beside` bytes: the embedding
/// rows and the rows' scales first (a row then waits for one page instead of two), then the codes. A host whose RAM
/// does not hold the whole file then keeps the table (the decode steps' random reads) instead of the pages the load
/// happened to read last. The kernel cuts one `MADV_WILLNEED` at the device's read-ahead (128 KiB by default), so
/// the table is read with `pread` from a few threads. From a background thread; returns at once. `drop`: false
/// keeps the pages (experts outside the arena that nothing pins are read from them, `beside` bytes of them).
#[cfg(feature = "cuda")]
fn cache_trim(layers: &[Layer], embed: &QTensor, drop: bool, beside: usize) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if std::env::var("CMF_QWEN_CACHE_TRIM").is_ok_and(|v| v.trim() == "0") {
            return;
        }
        let Some(model) = layers.iter().find_map(|l| l.ple.as_ref()?.shards.first()?.model_arc()) else { return };
        // SAFETY: plain sysconf query.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let mut keep: Vec<(usize, usize)> = Vec::new();
        let (mut first, mut codes): (Vec<(usize, usize)>, Vec<(usize, usize)>) = (Vec::new(), Vec::new());
        if let Some(b) = embed.mapped_bytes() {
            keep.push((b.as_ptr() as usize, b.len()));
            first.push((b.as_ptr() as usize, b.len()));
        }
        for l in layers {
            let Some(pw) = l.ple.as_ref() else { continue };
            for sh in &pw.shards {
                if let Some(b) = sh.mapped_bytes() {
                    let at = b.as_ptr() as usize;
                    keep.push((at, b.len()));
                    let body = if sh.mapped_q8_2f().is_some() { (sh.rows() * sh.cols()).min(b.len()) } else { b.len() };
                    codes.push((at, body));
                    if body < b.len() {
                        first.push((at + body, b.len() - body));
                    }
                }
            }
        }
        for v in [&mut keep, &mut first, &mut codes] {
            v.sort_unstable();
            v.dedup();
        }
        let _ = std::thread::Builder::new().name("cache-trim".into()).spawn(move || {
            let t0 = std::time::Instant::now();
            let Ok(f) = std::fs::File::open(&model.path) else { return };
            let fd = std::os::fd::AsRawFd::as_raw_fd(&f);
            let in_keep = |a: usize, n: usize| keep.iter().any(|&(k, kl)| a < k + kl && k < a + n);
            let (mut dropped, mut spans) = (0usize, 0usize);
            // what lies side by side goes as one: a 4-bit expert's matrices are half a MiB each and most of the file, and
            // pages left behind push the table's own out of the cache
            let mut runs: Vec<(usize, usize, usize)> = Vec::new();
            let mut all: Vec<_> = model.tensors.iter().filter(|e| drop && e.shard == 0).collect();
            all.sort_unstable_by_key(|e| model.entry_bytes(e).as_ptr() as usize);
            for e in all {
                let b = model.entry_bytes(e);
                let (a, n) = (b.as_ptr() as usize, b.len());
                if n == 0 || in_keep(a, n) {
                    continue;
                }
                let Some(abs) = model.entry_abs_offset(e) else { continue };
                match runs.last_mut() {
                    Some(r) if a >= r.0 && a <= r.1 + page && !in_keep(r.1, (a - r.1.min(a)).max(1)) => r.1 = r.1.max(a + n),
                    _ => runs.push((a, a + n, abs)),
                }
            }
            for (a, z, abs) in runs {
                // whole pages inside the run only, so a neighbour that is kept keeps its pages
                let start = a.div_ceil(page) * page;
                let end = z / page * page;
                if end < start + (1 << 20) {
                    continue;
                }
                let off = abs + (start - a);
                // SAFETY: whole pages of our read-only file mapping; a later read faults them back in.
                unsafe {
                    libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_DONTNEED);
                    libc::posix_fadvise(fd, off as libc::off_t, (end - start) as libc::off_t, libc::POSIX_FADV_DONTNEED);
                }
                dropped += end - start;
                spans += 1;
            }
            // the table's pages by their place in the file (the primary one: a part in another file is left to its faults)
            let map = model.primary_bytes();
            let (base, len) = (map.as_ptr() as usize, map.len());
            let table: usize = first.iter().chain(&codes).map(|s| s.1).sum();
            let mut left = mem_available().saturating_sub(beside + (2 << 30));
            const BLOCK: usize = 1 << 20;
            let mut jobs: Vec<(u64, usize)> = Vec::new();
            for &(a, n) in first.iter().chain(&codes) {
                if a < base || a + n > base + len {
                    continue;
                }
                let n = n.min(left);
                left -= n;
                let at = a - base;
                jobs.extend((0..n.div_ceil(BLOCK)).map(|i| ((at + i * BLOCK) as u64, BLOCK.min(n - i * BLOCK))));
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let read = std::sync::atomic::AtomicUsize::new(0);
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    sc.spawn(|| {
                        let mut buf = vec![0u8; BLOCK];
                        while let Some(&(at, n)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                            if std::os::unix::fs::FileExt::read_exact_at(&f, &mut buf[..n], at).is_ok() {
                                read.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                    });
                }
            });
            let read = read.into_inner();
            PLE_IN_RAM.store(read == table && table > 0, std::sync::atomic::Ordering::Relaxed);
            eprintln!(
                "qwen4 cuda: page cache: {:.1} GB in {spans} stretches dropped, {:.1} of the n-gram table's {:.1} GB read ahead, in {:.1} s",
                dropped as f64 / 1e9,
                read as f64 / 1e9,
                table as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            );
        });
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = (layers, embed, drop, beside);
}

/// The n-gram table in RAM for good (`CMF_QWEN_PLE_LOCK`, on by default on the CUDA path; 0 = off): a decode
/// step reads a few of its ~90-byte rows on three pages each of a ~26 GB mapping, and a host whose page cache
/// does not keep the table (a 62 GB container with a 67 GB file) waits on the disk inside the step (thousands of
/// major faults in a request). The table's pages are registered with the CUDA driver (pinned) from a background
/// thread when the whole file fits beside it: the available RAM (the container's limit, if lower) must exceed the
/// file by 8 GB. Pinning the table where it does not (a 62 GB container, a 67 GB file) evicts the pages a prompt
/// needs and made every prompt wait on the disk (TTFT 12-15 s instead of 1.5-3 s). `CMF_QWEN_PLE_LOCK=1` pins
/// whatever the memory, `0` never. Returns at once.
#[cfg(feature = "cuda")]
fn ple_lock(layers: &[Layer]) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        static DONE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        let mode = std::env::var("CMF_QWEN_PLE_LOCK").ok().map(|v| v.trim().to_string());
        if DONE.set(()).is_err() || mode.as_deref() == Some("0") {
            return;
        }
        // SAFETY: plain sysconf query.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut file = 0u64;
        for l in layers {
            let Some(pw) = l.ple.as_ref() else { continue };
            if file == 0 {
                file = pw.shards.first().and_then(|s| s.model_arc()).and_then(|m| std::fs::metadata(&m.path).ok()).map_or(0, |md| md.len());
            }
            for sh in &pw.shards {
                if let Some(b) = sh.mapped_bytes() {
                    let (a, len) = (b.as_ptr() as usize, b.len());
                    let start = a / page * page;
                    spans.push((start, (a + len).div_ceil(page) * page - start));
                }
            }
        }
        spans.sort_unstable();
        spans.dedup();
        let bytes: usize = spans.iter().map(|s| s.1).sum();
        if bytes == 0 {
            return;
        }
        let avail = mem_available();
        let need = (file as usize).max(bytes) + (8 << 30);
        if mode.as_deref() != Some("1") && avail < need {
            eprintln!(
                "qwen4: n-gram table: {:.1} GB of a {:.1} GB file, {:.1} GB of RAM available: left to the page cache",
                bytes as f64 / 1e9,
                file as f64 / 1e9,
                avail as f64 / 1e9
            );
            return;
        }
        crate::gpu_cuda::qwen4::pin_host_for_good("n-gram table", spans);
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = layers;
}

/// Bytes of the n-gram tables' file pages (the decode steps' random host reads).
#[cfg(feature = "cuda")]
pub(crate) fn ple_table_bytes(layers: &[Layer]) -> usize {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for l in layers {
        let Some(pw) = l.ple.as_ref() else { continue };
        for sh in &pw.shards {
            if let Some(b) = sh.mapped_bytes() {
                spans.push((b.as_ptr() as usize, b.len()));
            }
        }
    }
    spans.sort_unstable();
    spans.dedup();
    spans.iter().map(|s| s.1).sum()
}

/// Bytes of RAM this process may still take: MemAvailable, or the container's memory limit minus its anonymous
/// memory when lower (0 where neither can be read).
#[cfg(all(feature = "cuda", not(any(target_os = "linux", target_os = "android"))))]
pub(crate) fn mem_available() -> usize {
    0
}

/// Bytes of RAM this process may still take: MemAvailable, or the container's memory limit minus its anonymous
/// memory when lower.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "android")))]
pub(crate) fn mem_available() -> usize {
    let kb = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok()))
        .unwrap_or(0);
    let mut avail = kb * 1024;
    // the container's limit minus what it cannot give back: anonymous memory and
    // pinned pages (its page cache can be). cgroup v2, else v1 (RunPod: a 503 GB host
    // under a 46.6 GiB v1 limit, where MemAvailable alone pinned past it into the OOM killer)
    let stat = |path: &str, keys: &[&str]| -> Option<usize> {
        let m = std::fs::read_to_string(path).ok()?;
        let mut sum = None;
        for k in keys {
            if let Some(v) = m.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok()) {
                sum = Some(sum.unwrap_or(0) + v);
            }
        }
        sum
    };
    let read = |p: &str| std::fs::read_to_string(p).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let limits = [
        (read("/sys/fs/cgroup/memory.max"), stat("/sys/fs/cgroup/memory.stat", &["anon ", "unevictable "])),
        (
            read("/sys/fs/cgroup/memory/memory.limit_in_bytes").filter(|&l| l < (1usize << 60)),
            stat("/sys/fs/cgroup/memory/memory.stat", &["total_rss ", "total_unevictable "]),
        ),
    ];
    for (max, held) in limits {
        if let (Some(max), Some(held)) = (max, held) {
            avail = avail.min(max.saturating_sub(held));
        }
    }
    avail
}

/// Threads that ask the kernel for a prompt chunk's n-gram rows ahead of the
/// gather (`CMF_QWEN_PLE_PREFETCH`, default 32; 0 turns the read-ahead off).
#[cfg(feature = "gpu")]
fn ple_prefetch_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CMF_QWEN_PLE_PREFETCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(32)
            .min(256)
    })
}

/// Read-ahead for a prompt chunk's n-gram rows. A row of the table is ~90
/// bytes on three pages of a ~26 GB mapping, so a host whose page cache does
/// not hold the table takes three disk reads per row: 160 thousand faults
/// for a 3.4K-token prompt, which the gather takes a few at a time, one per
/// pool worker. The row ids depend on the tokens alone, so the pages are
/// named before the first frame is built and handed to the kernel as
/// `MADV_WILLNEED` from detached threads: the reads then run at the disk's
/// queue depth while the first frame and layer 0 occupy the card, and the
/// gather finds the rows in the page cache. Advice only; returns the number
/// of rows asked for.
#[cfg(feature = "gpu")]
fn ple_prefetch(layers: &[Layer], cfg: &Cfg, history: &[u32], ids: &[u32]) -> usize {
    ple_prefetch_min(layers, cfg, history, ids, 64)
}

/// `ple_prefetch` for chunks of at least `min_ids` tokens. A verify window (4 tokens) takes it too: its rows sit
/// on ~100 pages, which the pool's few workers otherwise fault in one after another inside the round (14-34 ms
/// on a host whose page cache does not hold the table); advised together they arrive in about one disk latency.
#[cfg(feature = "gpu")]
fn ple_prefetch_min(layers: &[Layer], cfg: &Cfg, history: &[u32], ids: &[u32], min_ids: usize) -> usize {
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
    {
        let threads = ple_prefetch_threads();
        if threads == 0 || ids.len() < min_ids.max(1) {
            return 0;
        }
        let t0 = std::time::Instant::now();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut rows = 0usize;
        let mut model = None;
        let tail = &history[history.len().saturating_sub(cfg.ngram_size)..];
        let mut hist: Vec<u32> = Vec::with_capacity(tail.len() + ids.len());
        hist.extend_from_slice(tail);
        for l in layers {
            let Some(pw) = l.ple.as_ref() else { continue };
            if model.is_none() {
                model = pw.shards.first().and_then(|s| s.model_arc());
            }
            hist.truncate(tail.len());
            for &id in ids {
                for r in ple_row_ids(pw, cfg, &hist, id) {
                    let global = r as usize;
                    if let Some(s) = pw.shards.get(global / pw.rows_per_shard) {
                        rows += usize::from(s.row_spans(global % pw.rows_per_shard, &mut spans));
                    }
                }
                hist.push(id);
            }
        }
        let Some(model) = model else { return 0 };
        if spans.is_empty() {
            return 0;
        }
        let ntok = ids.len();
        let prof = std::env::var_os("CMF_QWEN_PROF").is_some();
        // the page list, its sort and the advice itself stay off the request's thread
        let _ = std::thread::Builder::new().name("ple-readahead".into()).spawn(move || {
            // SAFETY: plain sysconf query.
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
            let mut pages: Vec<usize> = Vec::with_capacity(spans.len() + spans.len() / 8);
            for &(a, len) in &spans {
                pages.extend(a / page..=(a + len - 1) / page);
            }
            pages.sort_unstable();
            pages.dedup();
            // adjacent pages go to the kernel as one range
            let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
            for &p in &pages {
                match runs.last_mut() {
                    Some((s, n)) if *s + *n == p => *n += 1,
                    _ => runs.push((p, 1)),
                }
            }
            let threads = threads.min(runs.len().div_ceil(512)).max(1);
            let runs = &runs;
            std::thread::scope(|sc| {
                for t in 0..threads {
                    sc.spawn(move || {
                        for &(p, n) in runs.iter().skip(t).step_by(threads) {
                            // SAFETY: whole pages of our read-only mapping,
                            // which `model` keeps alive; advice only.
                            unsafe {
                                libc::madvise(
                                    (p * page) as *mut libc::c_void,
                                    n * page,
                                    libc::MADV_WILLNEED,
                                );
                            }
                        }
                    });
                }
            });
            if prof {
                eprintln!(
                    "qwen4-ple: read-ahead of {} pages in {} ranges for {ntok} tokens on {threads} threads, issued in {:.1}ms",
                    pages.len(),
                    runs.len(),
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            drop(model);
        });
        rows
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
    {
        let _ = (layers, cfg, history, ids, min_ids);
        0
    }
}

/// The n-gram rows of every PLE layer for every token of a frame, each
/// against its own history: `[layer][token]` → heads × `row_dim`. The rows
/// are scattered over a ~25 GB table, so on a host whose page cache does
/// not hold the file every row is a disk read; read one after another they
/// cost tens of milliseconds per token. They are independent, so the pool
/// reads them all at once.
fn ple_frame_rows(
    layers: &[Layer],
    cfg: &Cfg,
    history: &[u32],
    ids: &[u32],
    pool: Option<&Pool>,
) -> Vec<Vec<Vec<f32>>> {
    ple_rows_of(layers, cfg, history, ids, pool, None)
}

/// The whole n-gram table has been read into the page cache: a few of its rows come faster on the thread that asks than by
/// read-ahead or the pool.
#[cfg(feature = "cuda")]
static PLE_IN_RAM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
fn ple_host_pinned() -> bool {
    #[cfg(feature = "cuda")]
    {
        crate::gpu_cuda::qwen4::PLE_HOST_PINNED.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// The n-gram rows of tokens `from..` of `ids` (which follow `history`), one after another into `out`, as many as fit it.
#[cfg(feature = "cuda")]
fn ple_rows_into(pw: &PleWeights, cfg: &Cfg, history: &[u32], ids: &[u32], from: usize, out: &mut [f32], pool: Option<&Pool>) {
    let n_heads = cfg.ngram_size.saturating_sub(1) * cfg.heads_per_ngram;
    let row_len = n_heads * pw.row_dim;
    let n = out.len() / row_len;
    // the tokens a row can look back at, then the rows' own
    let back = cfg.ngram_size.min(from);
    let mut hist: Vec<u32> = history[history.len() - (cfg.ngram_size - back).min(history.len())..].to_vec();
    hist.extend_from_slice(&ids[from - back..from + n]);
    let tail = hist.len() - n;
    let hist = &hist[..];
    let base = crate::pool::SendMut::new(out.as_mut_ptr());
    let work = |s: usize, e: usize| {
        let (mut shifted, mut rid) = (vec![0i64; cfg.ngram_size], vec![0i64; n_heads]);
        for t in s..e {
            ple_row_ids_into(pw, cfg, &hist[..tail + t], hist[tail + t], &mut shifted, &mut rid);
            for (h, &id) in rid.iter().enumerate() {
                // SAFETY: each (token, head) writes its own `row_dim` floats of `out`, once
                ple_row(pw, id, unsafe { std::slice::from_raw_parts_mut(base.at(t * row_len + h * pw.row_dim), pw.row_dim) });
            }
        }
    };
    match pool {
        Some(p) if n > 1 => p.run_rows(n, &work),
        _ => work(0, n),
    }
}

/// The n-gram rows of layer `l` for the tokens of several conversations, each given as what came before and its own tokens:
/// one row a token, in order. All of them are read at once, or the conversations' page reads would wait for one another.
#[cfg(feature = "cuda")]
fn ple_rows_beside(l: &Layer, cfg: &Cfg, parts: &[(&[u32], &[u32])], pool: Option<&Pool>) -> Vec<Vec<f32>> {
    let Some(pw) = l.ple.as_ref() else { return Vec::new() };
    let n_heads = cfg.ngram_size.saturating_sub(1) * cfg.heads_per_ngram;
    let n = parts.iter().map(|p| p.1.len()).sum::<usize>();
    let mut at = Vec::with_capacity(n * n_heads);
    let (mut shifted, mut rid) = (vec![0i64; cfg.ngram_size], vec![0i64; n_heads]);
    for (history, ids) in parts {
        let mut hist = history[history.len().saturating_sub(cfg.ngram_size)..].to_vec();
        for &id in *ids {
            ple_row_ids_into(pw, cfg, &hist, id, &mut shifted, &mut rid);
            at.extend_from_slice(&rid);
            hist.push(id);
        }
    }
    let mut rows = vec![vec![0f32; n_heads * pw.row_dim]; n];
    let dst: Vec<crate::pool::SendMut> = rows.iter_mut().map(|r| crate::pool::SendMut::new(r.as_mut_ptr())).collect();
    let work = |s: usize, e: usize| {
        for (i, &id) in (s..e).zip(&at[s..e]) {
            // SAFETY: each (token, head) item writes its own `row_dim` floats of its token's row, once
            ple_row(pw, id, unsafe { std::slice::from_raw_parts_mut(dst[i / n_heads].at(i % n_heads * pw.row_dim), pw.row_dim) });
        }
    };
    // (rows that lie in memory are read sooner than the pool wakes)
    match pool.filter(|_| n > 1 && !ple_host_pinned() && !PLE_IN_RAM.load(std::sync::atomic::Ordering::Relaxed)) {
        Some(p) => p.run_rows(at.len(), &work),
        None => work(0, at.len()),
    }
    rows
}

/// `ple_frame_rows`, for layer `only` alone when given (the others empty).
fn ple_rows_of(
    layers: &[Layer],
    cfg: &Cfg,
    history: &[u32],
    ids: &[u32],
    pool: Option<&Pool>,
    only: Option<usize>,
) -> Vec<Vec<Vec<f32>>> {
    let mut out: Vec<Vec<Vec<f32>>> = Vec::with_capacity(layers.len());
    let tail = &history[history.len().saturating_sub(cfg.ngram_size)..];
    let tail_len = tail.len();
    let mut hist: Vec<u32> = Vec::with_capacity(tail_len + ids.len());
    hist.extend_from_slice(tail);
    hist.extend_from_slice(ids);
    let n_heads = cfg.ngram_size.saturating_sub(1) * cfg.heads_per_ngram;
    let use_pool = pool.filter(|_| ids.len() > 1 && !(ids.len() <= 8 && ple_host_pinned()));
    for (li, l) in layers.iter().enumerate() {
        let Some(pw) = l.ple.as_ref().filter(|_| only.is_none_or(|o| o == li)) else {
            out.push(Vec::new());
            continue;
        };
        let row_len = n_heads * pw.row_dim;
        let mut rows: Vec<Vec<f32>> = vec![Vec::new(); ids.len()];
        let base = rows.as_mut_ptr() as usize;
        let hist_ref = &hist;
        let work = |s: usize, e: usize| {
            let mut shifted_stack = [0i64; 16];
            let mut rid_stack = [0i64; 32];
            let mut shifted_heap = Vec::new();
            let mut rid_heap = Vec::new();
            let shifted: &mut [i64] = if cfg.ngram_size <= shifted_stack.len() {
                &mut shifted_stack[..cfg.ngram_size]
            } else {
                shifted_heap.resize(cfg.ngram_size, 0);
                &mut shifted_heap
            };
            let rid: &mut [i64] = if n_heads <= rid_stack.len() {
                &mut rid_stack[..n_heads]
            } else {
                rid_heap.resize(n_heads, 0);
                &mut rid_heap
            };
            for t in s..e {
                ple_row_ids_into(pw, cfg, &hist_ref[..tail_len + t], ids[t], shifted, rid);
                let mut row = vec![0.0f32; row_len];
                for (h, &id) in rid.iter().enumerate() {
                    ple_row(pw, id, &mut row[h * pw.row_dim..(h + 1) * pw.row_dim]);
                }
                // SAFETY: workers receive disjoint `[s, e)` ranges over `rows` and join before `rows` is read.
                unsafe { *(base as *mut Vec<f32>).add(t) = row };
            }
        };
        match use_pool {
            // a decode window: every (token, head) row on its own, or two or three tokens' dozens of page reads
            // queue up behind two or three workers
            Some(p) if ids.len() <= 8 => {
                let mut at = Vec::with_capacity(ids.len() * n_heads);
                let (mut shifted, mut rid) = (vec![0i64; cfg.ngram_size], vec![0i64; n_heads]);
                for (t, &id) in ids.iter().enumerate() {
                    ple_row_ids_into(pw, cfg, &hist_ref[..tail_len + t], id, &mut shifted, &mut rid);
                    at.extend_from_slice(&rid);
                    rows[t] = vec![0.0f32; row_len];
                }
                let dst: Vec<crate::pool::SendMut> = rows.iter_mut().map(|r| crate::pool::SendMut::new(r.as_mut_ptr())).collect();
                p.run_rows(at.len(), &|s, e| {
                    for (i, &id) in (s..e).zip(&at[s..e]) {
                        let (t, h) = (i / n_heads, i % n_heads);
                        // SAFETY: each (token, head) item writes its own `row_dim` floats of `rows[t]`, once.
                        ple_row(pw, id, unsafe { std::slice::from_raw_parts_mut(dst[t].at(h * pw.row_dim), pw.row_dim) });
                    }
                });
            }
            Some(p) => p.run_rows(ids.len(), &work),
            _ => work(0, ids.len()),
        }
        out.push(rows);
    }
    out
}

fn ple_forward(
    hyper: &[f32],
    token: u32,
    history: &[u32],
    w: &PleWeights,
    cfg: &Cfg,
    st: &mut LayerState,
    pool: Option<&Pool>,
) -> Vec<f32> {
    let emb = ple_embedding(w, cfg, history, token, pool);
    let mut key = vec![0.0f32; cfg.hc * cfg.hidden];
    let mut value = vec![0.0f32; cfg.hidden];
    w.key_proj.matvec(&emb, &mut key, pool);
    w.value_proj.matvec(&emb, &mut value, pool);
    let key = group_rms_zero(&key, &w.norm_key, cfg.hidden, cfg.eps);
    let query = group_rms_zero(hyper, &w.norm_query, cfg.hidden, cfg.eps);
    let mut gated = vec![0.0f32; cfg.hc * cfg.hidden];
    for stream in 0..cfg.hc {
        let off = stream * cfg.hidden;
        let dot = key[off..off + cfg.hidden]
            .iter()
            .zip(&query[off..off + cfg.hidden])
            .map(|(&a, &b)| a * b)
            .sum::<f32>()
            / (cfg.hidden as f32).sqrt();
        let signed_root = dot.signum() * dot.abs().max(1e-6).sqrt();
        let g = sigmoid(signed_root);
        for d in 0..cfg.hidden {
            gated[off + d] = g * value[d];
        }
    }
    let normed = group_rms_zero(&gated, &w.norm_conv, cfg.hidden, cfg.eps);
    let hist_cap = (cfg.ple_kernel - 1) * cfg.ple_dilation;
    let width = gated.len();
    let mut conv = vec![0.0f32; width];
    for channel in 0..width {
        let mut sum = w.conv[channel * cfg.ple_kernel + cfg.ple_kernel - 1] * normed[channel];
        for tap in 0..cfg.ple_kernel - 1 {
            let lag = (cfg.ple_kernel - 1 - tap) * cfg.ple_dilation;
            if lag <= st.ple_history_rows {
                let row = st.ple_history_rows - lag;
                sum +=
                    w.conv[channel * cfg.ple_kernel + tap] * st.ple_history[row * width + channel];
            }
        }
        conv[channel] = silu(sum);
    }
    if hist_cap > 0 {
        if st.ple_history_rows < hist_cap {
            st.ple_history.extend_from_slice(&normed);
            st.ple_history_rows += 1;
        } else {
            st.ple_history.copy_within(width.., 0);
            let off = (hist_cap - 1) * width;
            st.ple_history[off..off + width].copy_from_slice(&normed);
        }
    }
    for (o, &g) in conv.iter_mut().zip(&gated) {
        *o += g;
    }
    conv
}

#[cfg(feature = "gpu")]
fn dynamic_moe_gpu(
    layer: &Layer,
    li: usize,
    x: &[f32],
    state: &mut State,
    pool: Option<&Pool>,
) -> Option<(Vec<f32>, Vec<usize>)> {
    // the expert pool below is the wgpu one
    #[cfg(feature = "cuda")]
    if crate::gpu_cuda::selected() {
        return None;
    }
    let m = &layer.moe;
    if !crate::gpu::enabled_here()
        || m.router_sigmoid
        || !m.norm_topk_prob
        || (m.routed_scaling - 1.0).abs() > 1e-9
        || m.per_expert_scale.is_some()
        || m.route_tau.is_some()
        || m.mask.is_some()
    {
        return None;
    }
    let model = m.experts.first()?.gate_proj.model_arc()?;
    let gu_q2 = m
        .experts
        .first()
        .is_some_and(|e| e.gate_proj.model_dtype() == Some(TensorDtype::Q2TiledP));
    let dynamic_mode = std::env::var("CMF_QWEN_DYNAMIC_MOE").ok();
    let dynamic_enabled = match dynamic_mode.as_deref() {
        Some("1") => true,
        Some("0") => false,
        // Q2 gate/up experts are small enough for a useful model-wide cache
        // on a 16 GB class card. Q4 moves twice as much cold data and measured
        // substantially slower than its CPU/GPU auto plan, so it remains
        // opt-in. Unsupported backends and smaller cards fall through to the
        // exact CPU path; this also makes the same artifact safe on Metal.
        None | Some("auto") => {
            gu_q2
                && crate::gpu_wgpu::dsv4_global_moe_supported()
                && crate::gpu_wgpu::dsv4_vram_budget().is_some_and(|b| b >= 14_000_000_000)
        }
        Some(_) => false,
    };
    if !dynamic_enabled {
        return None;
    }
    if state.gpu_pool.is_none() {
        state.gpu_pool = QwenGpuPool::create(
            &model,
            m.experts.first()?.gate_proj.rows(),
            x.len(),
            state.layers.len(),
            m.experts.len(),
            gu_q2,
        );
    }
    let mut logits = vec![0.0f32; m.experts.len()];
    m.router.matvec(x, &mut logits, pool);
    let (picks, probabilities, wsum) = crate::pipeline::moe_route(&logits, m, None);
    let (remap, shared_slot) =
        state
            .gpu_pool
            .as_mut()?
            .ensure(&model, li, &picks, &layer.expert_ids, layer.shared_ids)?;
    let shared_weight = m.shared.as_ref().map_or(1.0, |(_, gate)| {
        gate.as_ref().map_or(1.0, |gate| {
            let mut y = [0.0f32; 1];
            gate.matvec(x, &mut y, pool);
            sigmoid(y[0])
        })
    });
    let has_shared = m.shared.is_some();
    let mut mix_weights = vec![0.0f32; m.experts.len()];
    for &expert in &picks {
        mix_weights[expert] =
            probabilities[expert] / wsum * m.per_expert_scale.as_ref().map_or(1.0, |v| v[expert]);
    }
    let cold_ids: Vec<_> = picks
        .iter()
        .copied()
        .filter(|&expert| remap[expert] == u32::MAX)
        .collect();
    let cold_jobs: Vec<_> = cold_ids
        .iter()
        .copied()
        .map(|expert| (&m.experts[expert], mix_weights[expert]))
        .collect();
    let gp = state.gpu_pool.as_ref()?;
    let weights = crate::gpu_wgpu::Dsv4MoeW {
        router: &[],
        experts: &layer.expert_ids,
        logits: &logits,
        // With forced ids this is a weight table, not selection bias. The
        // preweighted flag keeps the shader from exponentiating/reducing it.
        bias: Some(&mix_weights),
        mask: None,
        forced: Some(&picks),
        remap: Some(&remap),
        global: Some(crate::gpu_wgpu::Dsv4GlobalMoe {
            pool_uid: model.uid(),
            shared_slot,
            segment_slots: gp.segment_slots as u32,
        }),
        has_shared,
        shared_weight,
        preweighted: true,
        qwen_softmax: true,
    };
    let geom = crate::gpu_wgpu::Dsv4MoeGeom {
        hidden: x.len(),
        inter: m.experts.first()?.gate_proj.rows(),
        top_k: m.top_k,
        route_scale: 1.0,
        swiglu_limit: 0.0,
        gu_q2,
        bf16: false,
    };
    let mut out = vec![0.0f32; x.len()];
    let mut cold = Vec::new();
    let mut cold_x = Vec::new();
    let (frame_ok, mut cold_cpu) = std::thread::scope(|scope| {
        // The resident kernels know no tubes: every winner's come below.
        let cpu = (!cold_jobs.is_empty())
            .then(|| scope.spawn(|| crate::pipeline::moe_cold_experts_cpu_with(&cold_jobs, x, pool, false)));
        let ok = crate::gpu_wgpu::dsv4_moe_frame(
            &model,
            &weights,
            geom,
            x,
            &mut cold,
            &mut cold_x,
            None,
            None,
            &mut out,
        );
        let early = cpu
            .map(|job| job.join().ok())
            .flatten()
            .unwrap_or_else(|| vec![0.0; x.len()]);
        (ok, early)
    });
    if !frame_ok
        || cold.len() != cold_jobs.len()
        || cold.iter().map(|&(e, _)| e).ne(cold_ids.iter().copied())
    {
        return None;
    }
    // The GPU returned the cold ids as a contract check; the CPU work used
    // the exact host route and ran concurrently with the resident kernels.
    for (o, c) in out.iter_mut().zip(&cold_cpu) {
        *o += c;
    }
    crate::attention::recycle_buf(&mut cold_cpu);
    // The experts' hot neurons (`hot-bake --experts`), resident or cold alike, and the
    // shared expert's tube (`--shared-q8`).
    for &e in &picks {
        crate::pipeline::expert_tubes_add(&m.experts[e], x, mix_weights[e], &mut out, pool);
    }
    if let Some((se, _)) = &m.shared {
        crate::pipeline::expert_tubes_add(se, x, shared_weight, &mut out, pool);
    }
    Some((out, picks))
}

/// Host time of a token by stage, summed over every layer and pass (`CMF_QWEN_PROF`).
#[derive(Default)]
struct StepTimes {
    ple: std::time::Duration,
    attn_hc: std::time::Duration,
    mixer: std::time::Duration,
    mlp_hc: std::time::Duration,
    moe: std::time::Duration,
    /// Bytes the page cache did not hold when they were asked for.
    read: usize,
}

impl std::fmt::Display for StepTimes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ple={:.3}s attn_hc={:.3}s mixer={:.3}s mlp_hc={:.3}s moe={:.3}s read={:.0}MB",
            self.ple.as_secs_f64(),
            self.attn_hc.as_secs_f64(),
            self.mixer.as_secs_f64(),
            self.mlp_hc.as_secs_f64(),
            self.moe.as_secs_f64(),
            self.read as f64 / 1e6,
        )
    }
}

/// A stage's tap name: the stage's own in pass 0, so a stock run and the first pass of a looped one read the
/// same; an extra pass of a looped stack carries its number (`attn_out_p2`).
pub(crate) fn pass_label(label: &'static str, pass: usize) -> std::borrow::Cow<'static, str> {
    if pass == 0 {
        std::borrow::Cow::Borrowed(label)
    } else {
        std::borrow::Cow::Owned(format!("{label}_p{pass}"))
    }
}

/// A layer up to its experts, over the hyper state: the PLE side channel, the attention-side HC mix, the
/// layer's mixer (GDN or QSA) and its injection, then the MLP-side HC mix. Returns the MoE's input and the
/// weights its output is injected with. `pass` picks the recurrent
/// state the layer reads and extends: pass 0 the stack's own (`State::layers`), an extra pass of a looped stack
/// under the per-loop cache a set of its own (`State::loop_layers`), which holds what that same pass left at
/// the earlier positions.
#[allow(clippy::too_many_arguments)]
fn layer_front(
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    looped: Option<&LoopAdapter>,
    li: usize,
    pass: usize,
    token_id: u32,
    position: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    times: &mut StepTimes,
) -> (Vec<f32>, Vec<f32>) {
    let layer = &layers[li];
    // Feed the logical layer into the shared residency manager. This lets
    // Vulkan/DX12/Metal keep the hottest projections in VRAM while older
    // layers fall back to the mmap-backed CPU representation.
    crate::gpu::set_layer(li as i64);
    let st = match looped.map(|a| (a.state_set(pass), a.core().0)) {
        Some((set, core_start)) if set > 0 => &mut state.loop_layers[set - 1][li - core_start],
        _ => &mut state.layers[li],
    };
    if let Some(ple) = &layer.ple
        && std::env::var_os("CMF_QWEN_NO_PLE").is_none()
    {
        let t0 = std::time::Instant::now();
        let side = ple_forward(
            &state.hyper,
            token_id,
            &state.token_history,
            ple,
            cfg,
            st,
            pool,
        );
        for (h, s) in state.hyper.iter_mut().zip(side) {
            *h += s;
        }
        times.ple += t0.elapsed();
        observe(&pass_label("post_ple", pass), li, position, &state.hyper);
    }
    let t0 = std::time::Instant::now();
    let (mixed, inject_w) = hc_mix(&layer.attn_hc, &state.hyper, cfg, pool);
    times.attn_hc += t0.elapsed();
    observe(&pass_label("attn_in", pass), li, position, &mixed);
    let t0 = std::time::Instant::now();
    let block = match &layer.mixer {
        Mixer::Gdn(w) => gdn_forward(&mixed, w, &cfg.gdn, &mut st.gdn, pool),
        Mixer::Qsa(w) => qsa_forward(&mixed, w, cfg, &mut st.qsa, position, inv_freq, pool),
    };
    times.mixer += t0.elapsed();
    observe(&pass_label("attn_out", pass), li, position, &block);
    inject(
        &mut state.hyper,
        &block,
        inject_w.as_deref().expect("layer HC has injection"),
        cfg,
    );
    observe(&pass_label("post_attn", pass), li, position, &state.hyper);
    let t0 = std::time::Instant::now();
    let (mixed, inject_w) = hc_mix(&layer.mlp_hc, &state.hyper, cfg, pool);
    times.mlp_hc += t0.elapsed();
    observe(&pass_label("moe_in", pass), li, position, &mixed);
    (mixed, inject_w.expect("layer HC has injection"))
}

/// One layer: [`layer_front`], then the MoE and its injection.
#[allow(clippy::too_many_arguments)]
fn layer_step(
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    looped: Option<&LoopAdapter>,
    li: usize,
    pass: usize,
    token_id: u32,
    position: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    times: &mut StepTimes,
) {
    let layer = &layers[li];
    let (mixed, inject_w) = layer_front(layers, cfg, state, looped, li, pass, token_id, position, inv_freq, pool, times);
    let t0 = std::time::Instant::now();
    // The card's expert arena admits a layer's winners one token late and counts on one visit of a layer per
    // token; a looped stack visits its core layers once per pass, so its experts stay on the host.
    #[cfg(feature = "gpu")]
    let gpu_moe = if layer.latent.is_some() || looped.is_some() {
        None
    } else {
        dynamic_moe_gpu(layer, li, &mixed, state, pool)
    };
    #[cfg(not(feature = "gpu"))]
    let gpu_moe: Option<(Vec<f32>, Vec<usize>)> = None;
    let block = match gpu_moe {
        Some((block, _)) => block,
        None => match &layer.latent {
            Some(lat) => latent_moe(&layer.moe, lat, &mixed, pool),
            // `moe_ffn` already routed once. The old implementation ran
            // the 512×hidden router a SECOND time merely to predict a
            // future cache fill, but the dynamic path computes the exact
            // current route before dispatch and never consumed that
            // prediction. Removing it saves 48 matrix passes per token.
            None => {
                let route = moe_ffn_route(&layer.moe, &mixed, pool, None);
                times.read += layer.ask(crate::moe_read::experts(&layer.moe, &route.idx));
                if let Some(next) = layers.get(li + 1) {
                    next.guess(&state.hyper, cfg, pool);
                }
                moe_ffn_experts(&layer.moe, &mixed, &route, pool)
            }
        },
    };
    times.moe += t0.elapsed();
    observe(&pass_label("moe_out", pass), li, position, &block);
    inject(
        &mut state.hyper,
        &block,
        &inject_w,
        cfg,
    );
    observe(&pass_label("post_moe", pass), li, position, &state.hyper);
}

/// The last-loop cache, before an extra pass runs core layer `li`: put the layer's recurrent state back to what
/// this token found. A GDN layer takes its packed state (conv ring and S) from the copy made before pass 0; a
/// QSA layer drops the rows the pass before appended for this position, and the pass appends its own. What the
/// last pass writes is then the only trace the token leaves.
fn loop_rewind(layer: &Layer, cfg: &Cfg, state: &mut State, li: usize, core_start: usize, position: usize) {
    let st = &mut state.layers[li];
    match &layer.mixer {
        Mixer::Gdn(_) => st.gdn.clone_from(&state.loop_keep[li - core_start]),
        Mixer::Qsa(_) => {
            st.qsa.raw_keys.truncate(position * cfg.index_kv_heads * cfg.index_dim);
            st.qsa.keys.truncate(position * cfg.n_kv_heads * cfg.head_dim);
            st.qsa.values.truncate(position * cfg.n_kv_heads * cfg.head_dim);
        }
    }
}

/// A token through a looped stack (`qwen4_loop`, T > 1): the layers before the core once, the core T times, the
/// layers after it once.
///
/// ```text
/// anchor = hyper after layer core_start - 1
/// pass 0:  the core as the stock stack runs it                       -> exit s_0
/// pass p:  hyper = entry_p(anchor, s_{p-1})
///          for each core layer L:  hyper = mix_p(hyper, s_{p-1}) if L is a mixer layer;  layer L
///                                                                    -> exit s_p
/// ```
///
/// The message of every mixer of pass `p` is the whole exit of pass `p - 1`, which is complete before pass `p`
/// starts. Under the per-loop cache pass `p` runs on state set `p` at every position, so all sets advance one
/// position a token; under the last-loop cache there is one set, every pass of a token starts from the state
/// the token found (`loop_rewind`) and only the last pass's writes stay.
#[allow(clippy::too_many_arguments)]
fn loop_token(
    adapter: &LoopAdapter,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    token_id: u32,
    position: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    times: &mut StepTimes,
) {
    let (cs, ce) = adapter.core();
    let passes = adapter.passes();
    let last_loop = adapter.kv() == KvPolicy::LastLoop;
    // The extra passes' sets, made when the first token arrives (every set is then empty, as `layers` is).
    let sets = if last_loop { 0 } else { passes - 1 };
    if state.loop_layers.len() != sets || state.loop_layers.iter().any(|set| set.len() != ce - cs) {
        state.loop_layers = (0..sets).map(|_| (cs..ce).map(|_| LayerState::default()).collect()).collect();
    }
    let looped = Some(adapter);
    for li in 0..cs {
        layer_step(layers, cfg, state, looped, li, 0, token_id, position, inv_freq, pool, times);
    }
    state.loop_anchor.clone_from(&state.hyper);
    observe("loop_anchor", cs, position, &state.loop_anchor);
    if last_loop {
        state.loop_keep.resize_with(ce - cs, Vec::new);
        for li in cs..ce {
            if matches!(layers[li].mixer, Mixer::Gdn(_)) {
                state.loop_keep[li - cs].clone_from(&state.layers[li].gdn);
            }
        }
    }
    for li in cs..ce {
        layer_step(layers, cfg, state, looped, li, 0, token_id, position, inv_freq, pool, times);
    }
    for p in 1..passes {
        state.loop_prev.clone_from(&state.hyper);
        adapter.entry(p, &state.loop_anchor, &state.loop_prev, &mut state.hyper);
        observe(&format!("loop_entry_p{p}"), cs, position, &state.hyper);
        for li in cs..ce {
            if let Some(m) = adapter.mixer_at(li) {
                adapter.mix(p, m, &state.loop_prev, &mut state.hyper);
                observe(&format!("loop_mix_p{p}"), li, position, &state.hyper);
            }
            if last_loop {
                loop_rewind(&layers[li], cfg, state, li, cs, position);
            }
            layer_step(layers, cfg, state, looped, li, p, token_id, position, inv_freq, pool, times);
        }
    }
    for li in ce..layers.len() {
        layer_step(layers, cfg, state, looped, li, 0, token_id, position, inv_freq, pool, times);
    }
}

/// Decode one token and return full-vocabulary logits. The state is entirely
/// host-owned; GPU use is opportunistic per projection and therefore safe to
/// change between requests or even between layers.
pub fn forward_token(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    token_id: u32,
    position: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) {
    loop_host_only(globals, state);
    #[cfg(feature = "cuda")]
    if cuda_forward(globals, layers, cfg, state, &[token_id], position, inv_freq, pool, logits, want_logits) {
        return;
    }
    // a sequence of a prompt with images (a replay of its history included) on the host path
    let _media = host_media(state.media.clone().filter(|m| m.covers(&state.token_history, &[token_id], position)));
    #[cfg(feature = "gpu")]
    if forward_token_device(
        globals,
        layers,
        cfg,
        state,
        token_id,
        position,
        inv_freq,
        pool,
        logits,
        want_logits,
    ) {
        return;
    }
    let prof = std::env::var_os("CMF_QWEN_PROF").is_some();
    if position == 0 {
        host_spin(pool);
    }
    #[cfg(feature = "gpu")]
    let gpu_moe_before = if prof {
        use std::sync::atomic::Ordering;
        Some((
            crate::gpu_wgpu::MOE_ENC_NS.load(Ordering::Relaxed),
            crate::gpu_wgpu::MOE_WAIT_NS.load(Ordering::Relaxed),
            crate::gpu_wgpu::MOE_GPU_NS[0].load(Ordering::Relaxed),
            crate::gpu_wgpu::MOE_GPU_N.load(Ordering::Relaxed),
            crate::gpu_wgpu::DSV4_FILLS.load(Ordering::Relaxed),
            crate::gpu_wgpu::DSV4_FILL_BYTES.load(Ordering::Relaxed),
        ))
    } else {
        None
    };
    let token_t0 = std::time::Instant::now();
    let mut times = StepTimes::default();
    // A token at a position the sequence has passed: the caller stepped back (a scorer walking a trie of
    // continuations returns to a branch point and takes the next branch). The tokens before `position` are
    // still the sequence: they are kept through the reset, and the replay below rebuilds the caches over them,
    // every pass's state set of a looped stack included (the replay is this forward). Under the reset alone the
    // token would run with nothing before it, its attention reading rows that were never stored.
    let kept = (position > 0 && position < state.pos && position <= state.token_history.len()).then(|| {
        let mut history = std::mem::take(&mut state.token_history);
        history.truncate(position);
        history
    });
    if position == 0 || state.pos != position {
        state.reset();
    }
    let stepped_back = kept.is_some();
    if let Some(history) = kept {
        state.token_history = history;
    }
    if state.host_pos != position && state.token_history.len() == position {
        // The device path ran positions host_pos..position and then turned
        // off (a refused frame): the host's K/V, GDN and PLE caches never
        // saw them, and attention would index keys that were never stored.
        // Rebuild them from the token history (slow, but the text stays
        // that of the device path). A step back comes here too, with the
        // tokens it kept.
        if stepped_back {
            tracing::debug!("qwen4: host caches rebuilt over {position} tokens after a step back");
        } else {
            tracing::warn!(
                "qwen4: host caches rebuilt over {position} tokens after the device path turned off"
            );
        }
        if std::env::var_os("CMF_QWEN_PROF").is_some() {
            eprintln!("qwen4: replaying {position} tokens on the host path");
        }
        let history = std::mem::take(&mut state.token_history);
        state.reset();
        for (p, &id) in history.iter().enumerate() {
            let mut lg = Vec::new();
            forward_token(
                globals, layers, cfg, state, id, p, inv_freq, pool, &mut lg, false,
            );
        }
    }
    // Every token starts from its own embedding. Only recurrent/KV/PLE
    // caches cross token boundaries; carrying the prior token's final hyper
    // state here would turn the Transformer residual into an accidental RNN.
    let mut emb = vec![0.0f32; cfg.hidden];
    if (token_id as usize) < globals.embed.rows() {
        globals.embed.row_f32(token_id as usize, &mut emb);
    }
    host_media_row(position, &mut emb);
    observe("embedding", 0, position, &emb);
    state.hyper.clear();
    state.hyper.reserve(cfg.hc * cfg.hidden);
    for _ in 0..cfg.hc {
        state.hyper.extend_from_slice(&emb);
    }
    ple_ahead(layers, cfg, &state.token_history, &[token_id]);
    match globals.looped.as_ref() {
        None => {
            for li in 0..layers.len() {
                layer_step(layers, cfg, state, None, li, 0, token_id, position, inv_freq, pool, &mut times);
            }
        }
        Some(adapter) => loop_token(adapter, layers, cfg, state, token_id, position, inv_freq, pool, &mut times),
    }
    crate::gpu::set_layer(-1);
    let head_t0 = std::time::Instant::now();
    host_logits(globals, layers.len(), cfg, state, position, pool, logits, want_logits);
    let head_dt = head_t0.elapsed();
    state.token_history.push(token_id);
    state.pos = position + 1;
    state.host_pos = position + 1;
    if prof {
        eprintln!(
            "qwen-prof pos={position} total={:.3}s {times} head={:.3}s",
            token_t0.elapsed().as_secs_f64(),
            head_dt.as_secs_f64(),
        );
        #[cfg(feature = "gpu")]
        if let Some((enc0, wait0, card0, calls0, fills0, fill_bytes0)) = gpu_moe_before {
            use std::sync::atomic::Ordering;
            let enc = crate::gpu_wgpu::MOE_ENC_NS.load(Ordering::Relaxed) - enc0;
            let wait = crate::gpu_wgpu::MOE_WAIT_NS.load(Ordering::Relaxed) - wait0;
            let card = crate::gpu_wgpu::MOE_GPU_NS[0].load(Ordering::Relaxed) - card0;
            let calls = crate::gpu_wgpu::MOE_GPU_N.load(Ordering::Relaxed) - calls0;
            let fills = crate::gpu_wgpu::DSV4_FILLS.load(Ordering::Relaxed) - fills0;
            let fill_bytes = crate::gpu_wgpu::DSV4_FILL_BYTES.load(Ordering::Relaxed) - fill_bytes0;
            eprintln!(
                "qwen-moe-gpu pos={position} calls={calls} fills={fills} fill={:.1}MB encode={:.1}ms wait={:.1}ms card={:.1}ms",
                fill_bytes as f64 / 1e6,
                enc as f64 / 1e6,
                wait as f64 / 1e6,
                card as f64 / 1e6,
            );
        }
    }
}

#[cfg(feature = "gpu")]
fn device_geom(cfg: &Cfg, moe: &MoeFfn, gu_q2: bool) -> crate::gpu_wgpu::qwen4::Geom {
    use crate::gpu_wgpu::qwen4::{GdnGeom, Geom};
    Geom {
        hidden: cfg.hidden,
        hc: cfg.hc,
        eps: cfg.eps as f32,
        n_heads: cfg.n_heads,
        n_kv_heads: cfg.n_kv_heads,
        head_dim: cfg.head_dim,
        rotary_dim: cfg.rotary_dim,
        index_heads: cfg.index_heads,
        index_dim: cfg.index_dim,
        index_budget: cfg.index_budget,
        compress_ratio: cfg.compress_ratio,
        gdn: GdnGeom {
            nv: cfg.gdn.num_v_heads,
            nk: cfg.gdn.num_k_heads,
            dk: cfg.gdn.key_head_dim,
            dv: cfg.gdn.value_head_dim,
            kk: cfg.gdn.conv_kernel,
        },
        ple_kernel: cfg.ple_kernel,
        ple_dilation: cfg.ple_dilation,
        top_k: moe.top_k,
        n_experts: moe.experts.len(),
        inter: moe.experts.first().map_or(0, |e| e.gate_proj.rows()),
        gu_q2,
    }
}

#[cfg(feature = "gpu")]
fn device_layer_w<'a>(
    layer: &'a Layer,
    ix: &LayerIdx,
) -> Option<crate::gpu_wgpu::qwen4::LayerW<'a>> {
    use crate::gpu_wgpu::qwen4::{HcW, LayerW, MixerW, PleW};
    let hc = |g: &'a GatedResidual| -> Option<HcW<'a>> {
        Some(HcW {
            norm: &g.norm,
            down: g.down_idx?,
            up: g.up_idx?,
            inject: g.inject_idx,
        })
    };
    let mixer = match &layer.mixer {
        Mixer::Gdn(w) => {
            let [qkv, z, a, b, out] = ix.gdn?;
            MixerW::Gdn {
                qkv,
                z,
                a,
                b,
                out,
                conv1d: &w.conv1d,
                a_log: &w.a_log,
                dt_bias: &w.dt_bias,
                norm: &w.norm,
            }
        }
        Mixer::Qsa(w) => {
            let [q, k, v, o, index_qk] = ix.qsa?;
            MixerW::Qsa {
                q,
                k,
                v,
                o,
                index_qk,
                q_norm: &w.q_norm,
                k_norm: &w.k_norm,
                iq_norm: &w.index_q_norm,
                ik_norm: &w.index_k_norm,
            }
        }
    };
    let ple = match (&layer.ple, ix.ple) {
        (Some(w), Some((key_proj, value_proj))) => Some(PleW {
            key_proj,
            value_proj,
            norm_key: &w.norm_key,
            norm_query: &w.norm_query,
            norm_conv: &w.norm_conv,
            conv: &w.conv,
        }),
        (None, None) => None,
        _ => return None,
    };
    Some(LayerW {
        attn_hc: hc(&layer.attn_hc)?,
        mlp_hc: hc(&layer.mlp_hc)?,
        mixer,
        ple,
        router: ix.router,
        shared_gate: ix.shared_gate,
    })
}

#[cfg(feature = "gpu")]
#[allow(clippy::type_complexity)]
static DEV_TAP: std::sync::Mutex<Vec<(usize, usize, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(feature = "gpu")]
fn tap_compare(label: &str, host: &[f32], dev: &[f32]) {
    let n = host.len().min(dev.len());
    let mut max_abs = 0.0f32;
    let mut at = 0usize;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let d = (host[i] - dev[i]).abs();
        if d > max_abs {
            max_abs = d;
            at = i;
        }
        dot += host[i] as f64 * dev[i] as f64;
        na += host[i] as f64 * host[i] as f64;
        nb += dev[i] as f64 * dev[i] as f64;
    }
    eprintln!(
        "qwen4-tap {label:>10}: cos={:.6} max_abs={max_abs:.4} at {at} (host {:.4} dev {:.4}) |host|={:.3} |dev|={:.3} n={n}",
        dot / (na.sqrt() * nb.sqrt()).max(1e-30),
        host.get(at).copied().unwrap_or(0.0),
        dev.get(at).copied().unwrap_or(0.0),
        na.sqrt(),
        nb.sqrt()
    );
}

/// Routing hits per `(layer, expert)` observed by the device path, and the
/// sidecar that carries them between runs (`CMF_QWEN_PROFILE`): a warm arena
/// from the first token instead of a few hundred tokens of LRU learning.
/// The routing profile a run warms its experts by: `CMF_QWEN_PROFILE`, else one beside the model, `<model>.profile`
/// or the family's (`qwen4-35b-a3b-nvfp4.cmf` → `qwen4-35b-a3b.profile`, as the model pages ship it).
/// `CMF_QWEN_PROFILE=` (empty) runs without one. Returns the profile and where it came from.
#[cfg(feature = "gpu")]
pub(crate) fn routing_profile(model: Option<&std::path::Path>, n_layers: usize, n_experts: usize) -> Option<(ExpertProfile, String)> {
    if let Ok(path) = std::env::var("CMF_QWEN_PROFILE") {
        let path = path.trim().to_string();
        return if path.is_empty() { None } else { ExpertProfile::load(&path, n_layers, n_experts).map(|p| (p, path)) };
    }
    let model = model?;
    let mut tries = vec![model.with_extension("profile")];
    if let Some(stem) = model.file_stem().and_then(|s| s.to_str()) {
        let mut name = stem;
        while let Some((head, _)) = name.rsplit_once('-') {
            tries.push(model.with_file_name(format!("{head}.profile")));
            name = head;
        }
    }
    tries.into_iter().find_map(|p| {
        let path = p.to_string_lossy().into_owned();
        ExpertProfile::load(&path, n_layers, n_experts).map(|pr| (pr, path))
    })
}

#[cfg(feature = "gpu")]
pub(crate) struct ExpertProfile {
    n_layers: usize,
    n_experts: usize,
    counts: Vec<u32>,
    tokens: u64,
}

#[cfg(feature = "gpu")]
impl ExpertProfile {
    const MAGIC: &'static [u8; 8] = b"CMFQ4PF\0";

    fn new(n_layers: usize, n_experts: usize) -> Self {
        Self {
            n_layers,
            n_experts,
            counts: vec![0; n_layers * n_experts],
            tokens: 0,
        }
    }

    /// A profile of routing `counts` `[layer · expert]` over `tokens` (Nemotron-H's frame keeps them too).
    pub(crate) fn from_counts(n_layers: usize, n_experts: usize, counts: Vec<u32>, tokens: u64) -> Self {
        debug_assert_eq!(counts.len(), n_layers * n_experts);
        Self {
            n_layers,
            n_experts,
            counts,
            tokens,
        }
    }

    /// Routing counts `[layer · expert]`.
    pub(crate) fn counts(&self) -> &[u32] {
        &self.counts
    }

    pub(crate) fn load(path: &str, n_layers: usize, n_experts: usize) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        // Strata's expert profile (`STRP`, version 1): five u32 (version, layers, experts, slots wanted,
        // pairs) and the ranked (u16 layer, u16 expert) pairs, hottest first; the rank becomes a count
        if bytes.len() >= 24 && &bytes[..4] == b"STRP" {
            let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
            let (ver, nl, ne, pairs) = (rd(4), rd(8), rd(12), rd(20));
            if ver != 1 || nl != n_layers || ne != n_experts || bytes.len() < 24 + 4 * pairs {
                return None;
            }
            let mut counts = vec![0u32; nl * ne];
            for i in 0..pairs {
                let o = 24 + 4 * i;
                let (l, e) = (u16::from_le_bytes([bytes[o], bytes[o + 1]]) as usize, u16::from_le_bytes([bytes[o + 2], bytes[o + 3]]) as usize);
                if l < nl && e < ne && counts[l * ne + e] == 0 {
                    counts[l * ne + e] = (pairs - i) as u32;
                }
            }
            return Some(Self { n_layers, n_experts, counts, tokens: 0 });
        }
        if bytes.len() < 24 || &bytes[..8] != Self::MAGIC {
            return None;
        }
        let rd = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let (nl, ne) = (rd(8) as usize, rd(16) as usize);
        if nl != n_layers || ne != n_experts || bytes.len() < 32 + nl * ne * 4 {
            return None;
        }
        let tokens = rd(24);
        let counts = bytes[32..32 + nl * ne * 4]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Some(Self {
            n_layers,
            n_experts,
            counts,
            tokens,
        })
    }

    pub(crate) fn save(&self, path: &str) {
        let mut out = Vec::with_capacity(32 + self.counts.len() * 4);
        out.extend_from_slice(Self::MAGIC);
        out.extend_from_slice(&(self.n_layers as u64).to_le_bytes());
        out.extend_from_slice(&(self.n_experts as u64).to_le_bytes());
        out.extend_from_slice(&self.tokens.to_le_bytes());
        for &c in &self.counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
        if let Err(e) = std::fs::write(path, out) {
            tracing::warn!("expert profile not saved to {path}: {e}");
        }
    }

    fn note(&mut self, layer: usize, picks: &[usize]) {
        for &e in picks {
            if let Some(c) = self.counts.get_mut(layer * self.n_experts + e) {
                *c = c.saturating_add(1);
            }
        }
    }

    /// `(layer, expert)` pairs, hottest first, zero counts left out.
    /// Every picked expert's count, as `ranked` orders them.
    pub(crate) fn ranked_counts(&self) -> Vec<u32> {
        let mut c: Vec<u32> = self.counts.iter().copied().filter(|&c| c > 0).collect();
        c.sort_unstable_by(|a, b| b.cmp(a));
        c
    }

    pub(crate) fn ranked(&self) -> Vec<(usize, usize)> {
        let mut v: Vec<(u32, usize, usize)> = self
            .counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(i, &c)| (c, i / self.n_experts, i % self.n_experts))
            .collect();
        v.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        v.into_iter().map(|(_, l, e)| (l, e)).collect()
    }
}

/// `CMF_QWEN_ROUTE_WSTAT=1` (with `CMF_QWEN_LEAN=0`, so the route is read back): how light the routed winners'
/// tail is — the share of winners under 1/2/3/5/8/10 % of their token's routing and the routing they carry.
#[cfg(feature = "gpu")]
fn route_wstat() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_ROUTE_WSTAT").as_deref() == Ok("1"))
}

/// One token's routed (expert, weight bits) pairs into the tail statistics; a line every 9600 token-layers.
#[cfg(feature = "gpu")]
fn note_route_weights(pairs: &[u32]) {
    const CUTS: [f32; 6] = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10];
    // token-layers, winners, winners under each cut, their routing
    static ACC: std::sync::Mutex<(u64, u64, [u64; 6], [f64; 6])> = std::sync::Mutex::new((0, 0, [0; 6], [0.0; 6]));
    let mut a = ACC.lock().unwrap();
    a.0 += 1;
    for pr in pairs.chunks_exact(2) {
        if pr[0] == u32::MAX {
            continue;
        }
        let w = f32::from_bits(pr[1]);
        a.1 += 1;
        for (i, &c) in CUTS.iter().enumerate() {
            if w < c {
                a.2[i] += 1;
                a.3[i] += f64::from(w);
            }
        }
    }
    if a.0 % 9600 == 0 {
        let share: Vec<String> = a.2.iter().map(|&n| format!("{:.1}", 100.0 * n as f64 / a.1.max(1) as f64)).collect();
        let mass: Vec<String> = a.3.iter().map(|&m| format!("{:.2}", 100.0 * m / a.0 as f64)).collect();
        eprintln!(
            "route weights: {} token-layers, {:.2} winners each; under 1/2/3/5/8/10 %: {} % of the winners, {} % of the routing",
            a.0,
            a.1 as f64 / a.0 as f64,
            share.join("/"),
            mass.join("/")
        );
    }
}

/// Vocabulary rows the device draft chain's head projects
/// (`CMF_QWEN_DRAFT_VOCAB`, 0 = the whole vocabulary): by default 65 536 on a V100, Apple Metal, and for a
/// `shallow` head (`MtpHead::shallow`), where it was measured, and the whole vocabulary otherwise.
#[cfg(feature = "gpu")]
fn draft_vocab_rows(shallow: bool) -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("CMF_QWEN_DRAFT_VOCAB").ok().and_then(|v| v.trim().parse().ok()))
        .unwrap_or_else(|| if crate::gpu_wgpu::qwen4::volta() || crate::gpu_wgpu::qwen4::apple_metal() || shallow { 65536 } else { 0 })
}

/// The draft chain on the card, with the embedding table there (`CMF_QWEN_MTP_DEVICE_DRAFT`): by default on a
/// V100 and for a `shallow` head, where it was measured; elsewhere the table would take expert slots, so it is on
/// only when asked for. Qwen4-35B-A3B q2tp on an L4, greedy 192 tokens, one draft a round: the chain on the card
/// with the 65 536-row vocabulary 57.6 / 59.9 tok/s (prose / code review) against 53.6 / 56.5 on the host, 50.6
/// without the head; text identical.
#[cfg(feature = "gpu")]
fn device_draft(shallow: bool) -> bool {
    match std::env::var("CMF_QWEN_MTP_DEVICE_DRAFT").ok().as_deref().map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => crate::gpu_wgpu::qwen4::volta() || shallow,
    }
}

/// The draft gate (`CMF_QWEN_DRAFT_MINP`, 0 = off): a draft joins the verify
/// window while the chain's cumulative confidence (the product of the
/// probabilities its head gave its own picks) stays at or above this. And
/// whether the chain reports its confidences at all (the gate, or
/// `CMF_QWEN_DRAFT_CONF=1` to print them with the gate off).
#[cfg(feature = "gpu")]
fn draft_gate() -> (f32, bool) {
    static V: std::sync::OnceLock<(f32, bool)> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let minp = std::env::var("CMF_QWEN_DRAFT_MINP")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|p| p.is_finite() && *p > 0.0)
            .map_or(0.0, |p| p.min(1.0));
        let report = minp > 0.0 || std::env::var("CMF_QWEN_DRAFT_CONF").as_deref() == Ok("1");
        (minp, report)
    })
}

/// Drafts by the head's own chances (`CMF_QWEN_DRAFT_CHANCE=GO:KEEP`, `0` = off): the chain runs a cell at a time and
/// ends once the chance of all its drafts together is under GO, and the window verifies those whose chance is at least
/// KEEP. By default 0.7:0.35 for a `shallow` head on Apple Metal, where the chances were measured (Qwen4-35B-A3B q4tp on
/// an M5, 469 rounds of four drafts: a chance of 0.98 held 94 %, 0.55 43 %, 0.25 20 %).
#[cfg(feature = "gpu")]
fn draft_chance(shallow: bool) -> Option<(f32, f32)> {
    static V: std::sync::OnceLock<Option<Option<(f32, f32)>>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("CMF_QWEN_DRAFT_CHANCE").ok().map(|v| draft_chance_parse(&v)))
        .unwrap_or_else(|| (shallow && crate::gpu_wgpu::qwen4::apple_metal()).then_some((0.7, 0.35)))
}

#[cfg(feature = "gpu")]
fn draft_chance_parse(raw: &str) -> Option<(f32, f32)> {
    let (go, keep) = raw.trim().split_once(':').unwrap_or((raw.trim(), "0.3"));
    let chance = |v: &str| v.trim().parse::<f32>().ok().filter(|p| *p > 0.0 && *p <= 1.0);
    chance(go).zip(chance(keep))
}

/// How many of a chain's drafts the gate keeps: the longest prefix whose
/// cumulative confidence is at least `minp`, never fewer than one (the
/// round's bonus token rides the same window either way).
#[cfg(feature = "gpu")]
fn draft_gate_keep(conf: &[f32], minp: f32) -> usize {
    if minp <= 0.0 {
        return conf.len();
    }
    let mut cum = 1.0f32;
    let mut keep = 0;
    for &p in conf {
        cum *= p;
        // a NaN confidence ends the prefix too
        if cum.is_nan() || cum < minp {
            break;
        }
        keep += 1;
    }
    keep.max(1).min(conf.len())
}

/// Suffix drafts (`CMF_QWEN_SUFFIX=EXT:STRONG:MAX`, off by default): drafts
/// read off the context itself, at no card time. `strong`: a context tail
/// of at least this many tokens that occurred before is continued from
/// there with no draft chain at all; `ext`: the chain's drafts are extended
/// the same way when the tail with them on it (this many tokens) occurred
/// before; `max`: drafts a window carries at most. 0 turns a mode off.
#[cfg(feature = "gpu")]
#[derive(Clone, Copy, Debug, PartialEq)]
struct SuffixCfg {
    ext: usize,
    strong: usize,
    max: usize,
}

#[cfg(feature = "gpu")]
fn suffix_parse(raw: &str) -> Option<SuffixCfg> {
    let mut it = raw.split(':').map(|v| v.trim().parse::<usize>().ok());
    let ext = it.next()??;
    let strong = it.next().unwrap_or(Some(0))?;
    let max = it.next().unwrap_or(Some(usize::MAX))?;
    let max = max.clamp(1, crate::gpu_wgpu::qwen4::TMAX - 1);
    (ext > 0 || strong > 0).then_some(SuffixCfg { ext, strong, max })
}

/// Unset: eight tokens of the context met again give three drafts beside a `shallow` head on Apple Metal, where a
/// window of four rows costs 51 ms and one of eight 120 (Qwen4-35B-A3B q4tp, M5); off elsewhere.
#[cfg(feature = "gpu")]
fn suffix_cfg(shallow: bool) -> Option<SuffixCfg> {
    static V: std::sync::OnceLock<Option<Option<SuffixCfg>>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("CMF_QWEN_SUFFIX").ok().map(|v| suffix_parse(&v)))
        .unwrap_or_else(|| (shallow && crate::gpu_wgpu::qwen4::apple_metal()).then_some(SuffixCfg { ext: 0, strong: 8, max: 3 }))
}

/// The writing system of a character, for the draft head's row lists (`draft_list`): 0 for Latin and for what every
/// text uses.
#[cfg(feature = "gpu")]
fn script_of(c: char) -> u8 {
    match c as u32 {
        0x0400..=0x052F => 1,                                                       // Cyrillic
        0x0370..=0x03FF | 0x1F00..=0x1FFF => 2,                                     // Greek
        0x0530..=0x05FF | 0x10A0..=0x10FF => 3,                                     // Armenian, Hebrew, Georgian
        0x0600..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF => 4, // Arabic
        0x0900..=0x0DFF => 5,                                                       // the scripts of India
        0x0E00..=0x109F | 0x1780..=0x17FF => 6,                                     // Thai, Lao, Tibetan, Burmese, Khmer
        0x1100..=0x11FF | 0x3000..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF | 0xFF00..=0xFFEF | 0x20000..=0x3FFFF => 7, // CJK
        _ => 0,
    }
}

/// The writing system of every token of a `tokenizer.json` with byte-level pieces, by id; empty when it is not one.
#[cfg(feature = "gpu")]
fn token_scripts(json: &[u8], rows: usize) -> Vec<u8> {
    #[derive(serde::Deserialize)]
    struct Model {
        vocab: std::collections::HashMap<String, u32>,
    }
    #[derive(serde::Deserialize)]
    struct Tok {
        model: Model,
    }
    let Ok(tok) = serde_json::from_slice::<Tok>(json) else { return Vec::new() };
    // the GPT-2 table: a printable byte is its own character, the others follow from U+0100
    let mut byte = std::collections::HashMap::with_capacity(256);
    let mut next = 256u32;
    for b in 0..=255u32 {
        let own = (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
        byte.insert(char::from_u32(if own { b } else { next }).unwrap_or_default(), b as u8);
        next += u32::from(!own);
    }
    let mut out = vec![0u8; rows];
    let mut buf = Vec::new();
    for (piece, id) in tok.model.vocab {
        buf.clear();
        buf.extend(piece.chars().filter_map(|c| byte.get(&c)));
        if let (Some(o), Ok(text)) = (out.get_mut(id as usize), std::str::from_utf8(&buf)) {
            *o = text.chars().map(script_of).find(|&k| k > 0).unwrap_or(0);
        }
    }
    out
}

/// The most frequent rows of the vocabulary, in every list.
#[cfg(feature = "gpu")]
const LIST_COMMON: usize = 16384;

/// The writing system whose list covers the text: at least nine in ten of its last tokens are common rows or that
/// system's (`top`: where the special tokens begin, which do not count).
#[cfg(feature = "gpu")]
fn list_script(tail: &[u32], scripts: &[u8], top: usize) -> Option<u8> {
    let past = || tail.iter().map(|&t| t as usize).filter(|t| (LIST_COMMON..top).contains(t));
    let mut held = [0usize; 8];
    for t in past() {
        held[scripts.get(t).map_or(0, |&k| k as usize & 7)] += 1;
    }
    let k = (1..8).max_by_key(|&k| held[k]).filter(|&k| held[k] > 0)?;
    ((past().count() - held[k]) * 10 <= tail.len()).then_some(k as u8)
}

/// `CMF_QWEN_DRAFT_LIST=0`: text outside the head's vocabulary prefix drafts over the whole vocabulary. By default a
/// `shallow` head on Apple Metal drafts it over the common rows and those of its writing system (`list_script`):
/// Russian on Qwen4-35B-A3B 35 thousand rows of 248, a draft 2 ms on an M5 and not 5.5.
#[cfg(feature = "gpu")]
fn draft_list_on(shallow: bool) -> bool {
    match std::env::var("CMF_QWEN_DRAFT_LIST").ok().as_deref().map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => shallow && crate::gpu_wgpu::qwen4::apple_metal(),
    }
}

/// `CMF_QWEN_COPY_FRAME=N[:F]`: a copy round (`CMF_QWEN_SUFFIX`'s strong match) that has
/// held for a while verifies up to N drafts as one frame of the prompt kernels (31, 63,
/// 127 or 255 drafts: 32 to 256 tokens) instead of a window of `TMAX`. A frame carries no
/// more drafts than F times the tokens the copy has given so far (default 2). Unset:
/// windows.
#[cfg(feature = "gpu")]
fn copy_frame_cfg() -> Option<(usize, f32)> {
    static V: std::sync::OnceLock<Option<(usize, f32)>> = std::sync::OnceLock::new();
    *V.get_or_init(|| copy_frame_parse(&std::env::var("CMF_QWEN_COPY_FRAME").ok()?))
}

/// `CMF_QWEN_FRAME_DEBUG=1`: a copy frame reads every row's logits back and prints the
/// card's row ids beside the host's argmax of the same rows. A probe, not a release path.
#[cfg(feature = "gpu")]
fn copy_frame_debug() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_FRAME_DEBUG").as_deref() == Ok("1"))
}

#[cfg(feature = "gpu")]
fn copy_frame_parse(raw: &str) -> Option<(usize, f32)> {
    let mut it = raw.split(':');
    let n = it.next()?.trim().parse::<usize>().ok()?;
    let f = match it.next() {
        Some(v) => v.trim().parse::<f32>().ok().filter(|f| f.is_finite() && *f > 0.0)?,
        None => 2.0,
    };
    (n >= COPY_FRAMES[COPY_FRAMES.len() - 1]).then_some((n.min(crate::gpu_wgpu::qwen4::TROWS - 1), f))
}

/// The drafts a copy frame carries, largest first: a few fixed sizes, so that each builds
/// its bind groups once. A frame's launches cost what they cost whatever it carries (RTX
/// 5090: 84 ms for 32 tokens, 110 ms for 64, where a window of 8 takes 24 ms), so a frame
/// of 16 tokens (70 ms) would lose to two windows.
#[cfg(feature = "gpu")]
const COPY_FRAMES: [usize; 4] = [255, 127, 63, 31];

/// The drafts of the next copy frame: the largest size within the configured most, the
/// copy's run so far times the factor, and what the request still takes. None: a window.
#[cfg(feature = "gpu")]
fn copy_frame_drafts(most: usize, factor: f32, run: usize, budget: usize) -> Option<usize> {
    let lim = most.min(budget).min((run as f32 * factor) as usize);
    COPY_FRAMES.into_iter().find(|&k| k <= lim)
}

/// The longest earlier occurrence of the context's tail (at least `min_m`
/// tokens; the latest one on a tie): its length and the index of its last
/// token. Length 0: the tail did not occur before.
#[cfg(feature = "gpu")]
fn suffix_find(ids: &[u32], min_m: usize) -> (usize, usize) {
    // a match this long is as good as any longer one
    const CAP: usize = 32;
    let n = ids.len();
    if min_m == 0 || n <= min_m {
        return (0, 0);
    }
    let last = ids[n - 1];
    let (mut best_m, mut best_j) = (0usize, 0usize);
    for j in (min_m - 1..n - 1).rev() {
        if ids[j] != last {
            continue;
        }
        let mut m = 1;
        while m < CAP && m <= j && ids[j - m] == ids[n - 1 - m] {
            m += 1;
        }
        if m > best_m {
            (best_m, best_j) = (m, j);
            if m >= CAP {
                break;
            }
        }
    }
    if best_m < min_m { (0, 0) } else { (best_m, best_j) }
}

/// The longest earlier occurrence of the context's tail (at least `min_m`
/// tokens; the latest one on a tie) and the up to `max_out` tokens that
/// followed it there. An occurrence that runs into the tail itself (a
/// period shorter than the draft) continues through its own prediction.
/// `(0, [])` when the tail did not occur before.
#[cfg(feature = "gpu")]
fn suffix_draft(ids: &[u32], min_m: usize, max_out: usize) -> (usize, Vec<u32>) {
    let n = ids.len();
    if min_m == 0 || max_out == 0 || n <= min_m {
        return (0, Vec::new());
    }
    let (best_m, best_j) = suffix_find(ids, min_m);
    if best_m < min_m {
        return (0, Vec::new());
    }
    let mut out: Vec<u32> = Vec::with_capacity(max_out);
    for i in 0..max_out {
        let p = best_j + 1 + i;
        out.push(if p < n { ids[p] } else { out[p - n] });
    }
    (best_m, out)
}

/// Tokens a copy may be interrupted by before the cursor lets go of its source.
#[cfg(feature = "cuda")]
const GAP_MAX: usize = 12;

/// The copy rounds of the CUDA path. The model's answer often follows an
/// earlier text of the context token by token, with insertions at the same
/// places (an edit: the same comment line before every `def`). The cursor
/// keeps the source position the next token should come from, and learns the
/// insertions as rules `(token before, token after) -> inserted tokens`, so
/// that a draft carries the insertion across, not only the copy.
#[cfg(feature = "cuda")]
#[derive(Default)]
struct CopyCur {
    /// Tokens of the context already accounted for.
    seen: usize,
    /// The index of the context token the next token should repeat.
    at: Option<usize>,
    /// Tokens that came as expected since the cursor was last disturbed.
    run: usize,
    /// Tokens inserted since the last copied one.
    gap: Vec<u32>,
    last_gap: Vec<u32>,
    /// (token before, token after) -> (inserted tokens, times they came).
    rules: std::collections::HashMap<(u32, u32), (Vec<u32>, u8)>,
}

#[cfg(feature = "cuda")]
impl CopyCur {
    fn key(ids: &[u32], at: usize) -> Option<(u32, u32)> {
        (at >= 1 && at < ids.len()).then(|| (ids[at - 1], ids[at]))
    }

    fn start(&mut self, at: usize, run: usize) {
        self.at = Some(at);
        self.run = run;
        self.gap.clear();
    }

    fn drop_cursor(&mut self) {
        self.at = None;
        self.run = 0;
        self.gap.clear();
    }

    /// Account for the tokens of `ids` the cursor has not seen.
    fn account(&mut self, ids: &[u32]) {
        if self.seen > ids.len() {
            *self = Self::default();
        }
        for j in self.seen..ids.len() {
            let Some(at) = self.at else { break };
            if at >= j {
                self.drop_cursor();
                break;
            }
            let key = Self::key(ids, at);
            if ids[j] == ids[at] {
                if !self.gap.is_empty() {
                    let g = std::mem::take(&mut self.gap);
                    if let Some(key) = key {
                        match self.rules.get_mut(&key) {
                            Some((rg, hits)) if *rg == g => *hits = hits.saturating_add(1),
                            _ => {
                                self.rules.insert(key, (g.clone(), 1));
                            }
                        }
                    }
                    self.last_gap = g;
                } else if let Some(key) = key
                    && let Some(r) = self.rules.get_mut(&key)
                {
                    // an insertion was expected here and did not come
                    if r.1 <= 1 {
                        self.rules.remove(&key);
                    } else {
                        r.1 -= 1;
                    }
                }
                self.at = Some(at + 1);
                self.run += 1;
            } else {
                self.gap.push(ids[j]);
                let expected = key.and_then(|k| self.rules.get(&k)).is_some_and(|(rg, _)| rg.starts_with(&self.gap));
                if !expected {
                    self.run = 0;
                }
                if self.gap.len() > GAP_MAX {
                    self.drop_cursor();
                    break;
                }
            }
        }
        self.seen = ids.len();
    }

    /// Up to `most` tokens the answer should continue with: the rest of an
    /// insertion in progress, then the copy with the insertions the rules know
    /// (seen twice at least). Empty: the cursor cannot say what comes next.
    fn draft(&self, ids: &[u32], most: usize) -> Vec<u32> {
        let Some(at) = self.at else { return Vec::new() };
        let mut out: Vec<u32> = Vec::with_capacity(most);
        let mut skip = None;
        if !self.gap.is_empty() {
            let g = &self.gap;
            let rule = Self::key(ids, at).and_then(|k| self.rules.get(&k)).map(|(rg, _)| rg.as_slice());
            let rest: &[u32] = match rule {
                Some(rg) if rg.len() >= g.len() && rg[..g.len()] == g[..] => &rg[g.len()..],
                _ if self.last_gap.len() >= g.len() && self.last_gap[..g.len()] == g[..] => &self.last_gap[g.len()..],
                _ => return Vec::new(),
            };
            out.extend_from_slice(&rest[..rest.len().min(most)]);
            skip = Some(at);
        }
        let mut i = at;
        while out.len() < most && i < ids.len() {
            if i >= 1
                && skip != Some(i)
                && let Some((rg, hits)) = self.rules.get(&(ids[i - 1], ids[i]))
                && *hits >= 2
            {
                for &t in rg {
                    if out.len() < most {
                        out.push(t);
                    }
                }
                if out.len() >= most {
                    break;
                }
            }
            out.push(ids[i]);
            i += 1;
        }
        out
    }
}

/// The copy rounds of the CUDA path are on unless `CMF_QWEN_SUFFIX=0` (or
/// another value `suffix_parse` refuses); unset: a strong match of 8 tokens,
/// windows of 7 drafts.
#[cfg(feature = "cuda")]
fn cuda_copy_cfg() -> Option<SuffixCfg> {
    static V: std::sync::OnceLock<Option<SuffixCfg>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("CMF_QWEN_SUFFIX") {
        Ok(v) => suffix_parse(&v),
        Err(_) => Some(SuffixCfg { ext: 4, strong: 8, max: 7 }),
    })
}

/// How many drafts a verify window is worth. A window's cost grows with its rows (four V100: about 13 ms and
/// 9 ms a row), so a draft pays only while it is likely to stand: on code the head's three drafts hold 86 % of
/// the time and all three go in; on prose after a long context each holds about 69 % given the one before, the
/// second and third stand 48 % and 33 % of the time, and one draft a round writes 9 % faster than three. Kept
/// here: for each draft position, how often it stood when the ones before it did (a moving mean). A round
/// drafts the positions whose chance to stand is at least `CMF_QWEN_DRAFT_KEEP` (`draft_keep`, `vk_draft_keep`;
/// 0 = always the head's depth), every eighth round the whole depth so the deeper positions are seen again.
/// A `shallow` head (`MtpHead::shallow`) starts from what its drafts measured (`SHALLOW_HELD`) instead of 0.9 a
/// position, and its eighth rounds go one draft deeper than pays, not to the whole depth: from 0.9 a 150-token
/// answer spent most of its rounds on three drafts that stand a fifth of the time (Qwen4-35B-A3B on an L4, Vulkan:
/// 54.6 tok/s with the head against 53.4 without it, one draft a round 57.6).
#[derive(Clone, Copy, Debug)]
pub(crate) struct DraftDepth {
    held: [f32; 8],
    rounds: u32,
}

impl Default for DraftDepth {
    fn default() -> Self {
        Self { held: [0.9; 8], rounds: 0 }
    }
}

/// How often a draft of Qwen4-35B-A3B's head stood given the ones before it (L4, q2tp, prose and code review:
/// 58-72 %, 32-55 %, 12-24 %), the start of a `shallow` head's `DraftDepth`.
const SHALLOW_HELD: [f32; 8] = [0.65, 0.45, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1];

#[cfg_attr(not(any(feature = "cuda", feature = "gpu")), allow(dead_code))]
impl DraftDepth {
    fn k(&self, kmax: usize, keep: f32, shallow: bool) -> usize {
        let explore = self.rounds.is_multiple_of(8);
        if keep <= 0.0 || (explore && !shallow) {
            return kmax;
        }
        let held = if shallow && self.rounds == 0 { &SHALLOW_HELD } else { &self.held };
        let (mut p, mut k) = (1.0f32, 0usize);
        for &c in held.iter().take(kmax) {
            p *= c;
            if p < keep {
                break;
            }
            k += 1;
        }
        let k = if explore && self.rounds > 0 { k + 1 } else { k };
        k.clamp(1, kmax.max(1))
    }

    /// The chances the next round goes by.
    #[cfg(feature = "cuda")]
    fn held(&self) -> [f32; 8] {
        if self.rounds == 0 { SHALLOW_HELD } else { self.held }
    }

    /// A round of `k` drafts of which the first `a` stood.
    fn note(&mut self, k: usize, a: usize, shallow: bool) {
        if shallow && self.rounds == 0 {
            self.held = SHALLOW_HELD;
        }
        self.rounds = self.rounds.wrapping_add(1);
        for (i, c) in self.held.iter_mut().enumerate().take(k) {
            if a >= i {
                *c += (f32::from(u8::from(a > i)) - *c) / 16.0;
            }
        }
    }
}

/// How often a draft of the DFlash block stands given the ones before it, by its share of its row's candidates:
/// Qwen4-35B-A3B q8_2f, every position of eight answers (code, JSON, prose, Russian; greedy and sampled).
const FLASH_HELD: [(f32, f32); 8] = [(0.0, 0.0), (0.1, 0.03), (0.3, 0.2), (0.5, 0.4), (0.7, 0.48), (0.85, 0.7), (0.95, 0.93), (1.0, 0.985)];

/// Which of two drafters writes a round, the DFlash block or the MTP head, where both are loaded (`race_on`). The
/// block writes up to seven drafts and is right for long runs of code and JSON; on prose, and most of all on text that
/// is not English, it often misses the first word, which the head has right more often and cheaper (Qwen4-35B-A3B
/// q8_2f on two V100, tok/s with the block / with the head: JSON 290 / 189, Russian 122 / 144). Both are judged by one
/// measure, the tokens a round is expected to write over what it takes: the block by the shares of the drafts it has
/// just made, the head by how often its drafts have stood (`DraftDepth`). While the running mean of the difference is
/// the head's, the block rests, for 2 rounds first and up to 16, and then is asked again.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug)]
struct DraftRace {
    /// A window of `k` drafts takes `v0 + v1 k` ms: the sums of a fading least-squares line over (k, ms).
    line: [f64; 5],
    /// What a block costs, and one draft of the head (with half a draft's worth of its own overhead).
    block_ms: f64,
    head_ms: f64,
    /// The block's gain over the head, tokens a ms.
    gain: f64,
    wait: u32,
    back: u32,
    /// The position of the last round.
    at: usize,
    /// Rounds measured, the first few of them (`note`).
    seen: u32,
}

#[cfg(feature = "cuda")]
impl Default for DraftRace {
    fn default() -> Self {
        // two V100 with every expert on the cards: 10.7 ms for one draft, 19.7 for seven
        let mut r = Self { line: [0.0; 5], block_ms: 1.8, head_ms: 0.55, gain: 0.015, wait: 0, back: 2, at: 0, seen: 0 };
        (0..3).for_each(|_| [(1, 10.7), (3, 13.7), (7, 19.7)].iter().for_each(|&(k, ms)| r.window(k, ms)));
        r
    }
}

#[cfg(feature = "cuda")]
impl DraftRace {
    /// A window of `k` drafts took `ms`.
    fn window(&mut self, k: usize, ms: f64) {
        let k = k as f64;
        for (s, v) in self.line.iter_mut().zip([1.0, k, k * k, ms, k * ms]) {
            *s = *s * 0.98 + v;
        }
    }

    /// The ms of a window of `k` drafts.
    fn cost(&self, k: usize) -> f64 {
        let [n, sk, skk, st, skt] = self.line;
        let det = n * skk - sk * sk;
        let mean = st / n;
        // rounds of one depth only say nothing of the slope: a seventh of the whole a draft
        let v1 = if det > 1e-3 * n * n { ((n * skt - sk * st) / det).clamp(0.02 * mean, 0.5 * mean) } else { mean / 7.0 };
        (mean + v1 * (k as f64 - sk / n)).max(0.2 * mean)
    }

    /// The depth at which drafts that stand with the chances `held` (each given the ones before it; before the draft is
    /// known and with it, `flash_chances`) write the most tokens a ms beside `base(k)` ms of drafting, and that rate.
    fn best(&self, held: impl Iterator<Item = (f32, f32)>, base: impl Fn(usize) -> f64) -> (usize, f64) {
        let (mut p, mut tokens, mut best) = (1.0f64, 1.0f64, (1usize, 0.0f64));
        for (i, (before, with)) in held.enumerate() {
            let ms = base(i + 1) + self.cost(i + 1);
            // (the first one that does not pay ends it: those after it know what it is)
            if (tokens + p * f64::from(before)) / ms <= best.1 {
                break;
            }
            p *= f64::from(with);
            tokens += p;
            best = (i + 1, tokens / ms);
        }
        best
    }

    /// Whether the block is asked in the round at position `pos`. The first round of an answer (`pos` is not a round
    /// ahead of the last one) asks it whatever the text before was: code comes after prose. The prices stay.
    fn asks(&mut self, pos: usize) -> bool {
        if pos < self.at || pos - self.at > 16 {
            (self.gain, self.wait, self.back) = (0.015, 0, 2);
        }
        self.at = pos;
        if self.wait > 0 {
            self.wait -= 1;
            return false;
        }
        true
    }

    /// The block's drafts came with the shares `conf`, drawn from `dist` at `sharp` or the best ones: how many of them to
    /// verify. `held`: the head's chances.
    fn block(&mut self, conf: &[f32], dist: &[crate::sampler::Sparse], sharp: f32, held: &[f32]) -> usize {
        let (k, rate) = self.best(flash_chances(conf, dist, sharp, flash_held), |_| self.block_ms);
        let (_, head) = self.best(held.iter().map(|&c| (c, c)), |k| self.head_ms * (k as f64 + 0.5));
        self.gain += 0.3 * (rate - head - self.gain);
        if self.gain < 0.0 {
            (self.wait, self.back, self.gain) = (self.back, (self.back * 2).min(16), 0.0);
        } else if self.gain > 0.05 * head {
            self.back = 2;
        }
        k.min(conf.len()).max(1)
    }

    /// How many drafts a round of the head writes, `kmax` at most: as many as pay for their rows and their own time by
    /// the chances `depth` has measured, in every eighth round one more, so that the next one's chance is measured too.
    fn head(&self, depth: &DraftDepth, kmax: usize) -> usize {
        let (k, _) = self.best(depth.held().iter().map(|&c| (c, c)).take(kmax), |k| self.head_ms * (k as f64 + 0.5));
        let explore = depth.rounds > 0 && depth.rounds.is_multiple_of(8);
        (k + usize::from(explore)).clamp(1, kmax.max(1))
    }

    /// A round of `k` drafts, by the block or by the head, took `draft` ms to write and `verify` ms to check.
    /// (A sample counts as four times the usual at most: a stall of the machine is no price of a drafter.)
    fn note(&mut self, block: bool, k: usize, draft: f64, verify: f64) {
        // the prices it starts with are two V100's: the first rounds of a run bring all of them to this machine's pace,
        // the quickest of them counts (the others wait for kernels and caches)
        const FIRST: u32 = 6;
        let pace = verify / self.cost(k);
        if self.seen == 0 || self.seen < FIRST && pace < 1.0 {
            let pace = pace.clamp(0.1, 4.0);
            self.line[3..].iter_mut().for_each(|v| *v *= pace);
            self.block_ms *= pace;
            self.head_ms *= pace;
        }
        self.seen = (self.seen + 1).min(FIRST);
        let verify = verify.min(4.0 * self.cost(k));
        let draft = draft.min(4.0 * if block { self.block_ms } else { self.head_ms * (k as f64 + 0.5) });
        self.window(k, verify);
        if block {
            self.block_ms += (draft - self.block_ms) / 16.0;
        } else {
            self.head_ms += (draft / (k as f64 + 0.5) - self.head_ms) / 16.0;
        }
    }
}

/// [`FLASH_HELD`] between its points.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn flash_held(share: f32) -> f32 {
    let c = share.clamp(0.0, 1.0);
    let i = FLASH_HELD.iter().position(|&(x, _)| c <= x).unwrap_or(FLASH_HELD.len() - 1).max(1);
    let ((x0, y0), (x1, y1)) = (FLASH_HELD[i - 1], FLASH_HELD[i]);
    y0 + (y1 - y0) * (c - x0) / (x1 - x0)
}

/// `CMF_QWEN_DRAFT_KEEP` when it is set (`DraftDepth`).
#[cfg_attr(not(any(feature = "cuda", feature = "gpu")), allow(dead_code))]
fn draft_keep_env() -> Option<f32> {
    static V: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_DRAFT_KEEP").ok().and_then(|v| v.trim().parse().ok()))
}

/// The CUDA path's `DraftDepth` threshold. `shallow`: the head's drafts stand less often (Qwen4-35B-A3B,
/// `MtpHead::shallow`).
#[cfg_attr(not(any(feature = "cuda", feature = "gpu")), allow(dead_code))]
fn draft_keep(shallow: bool) -> f32 {
    draft_keep_env().unwrap_or_else(|| {
        // V100 (compute capability 7.0), where a window's rows are dear: 0.4
        #[cfg(feature = "cuda")]
        if crate::gpu_cuda::volta() {
            return 0.40;
        }
        // L4, Qwen4-35B-A3B q2tp, greedy 192 tokens, decode tok/s for 3 / 2 / 1 drafts a round (51.8 and 50.3
        // without the head): prose 60.6 / 67.2 / 70.3, code review 63.9 / 72.7 / 70.2. The second draft pays where
        // it stands about a third of the time (code review 37 %, prose 20 %), the third nowhere: 0.3 drafts one on
        // prose and two on code review. Elsewhere the head's full depth until measured.
        if shallow { 0.30 } else { 0.0 }
    })
}

/// The Vulkan/wgpu path's `DraftDepth` threshold (`draft_keep`).
#[cfg(feature = "gpu")]
fn vk_draft_keep(shallow: bool) -> f32 {
    draft_keep_env().unwrap_or({
        // L4, Qwen4-35B-A3B q2tp: a window row costs about 4 ms of a 20 ms token and a draft 3.5 ms, so the second
        // draft pays only where it stands more than a third of the time; decode tok/s for 3 / 2 / 1 drafts a round
        // (50.4 and 50.0 without the head): prose 43.4 / 50.1 / 53.6, code review 47.2 / 54.5 / 56.5
        if shallow { 0.40 } else { 0.0 }
    })
}

#[cfg(feature = "cuda")]
fn fast_settle_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_FAST_SETTLE").ok().as_deref().map(str::trim) != Some("0"))
}

/// One speculation round on the CUDA card: the copy cursor drafts, the card
/// verifies the window (or a frame of up to 255 drafts with
/// `CMF_QWEN_COPY_FRAME`) in one pass and keeps the rows that stand.
/// `None`: the caller decodes one token plainly.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_spec_round(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    next_pos: usize,
    all_ids: &[u32],
    pool: Option<&Pool>,
    is_stop: &dyn Fn(u32) -> bool,
    mut pick: Option<SpecPick<'_>>,
) -> Option<SpecRound> {
    if state.cuda_off || next_pos == 0 || all_ids.len() != next_pos + 1 || state.pos != next_pos || state.token_history.len() != next_pos {
        return None;
    }
    if state.seat.is_none() {
        return cuda_round_held(globals, layers, cfg, state, next_pos, all_ids, pool, is_stop, pick);
    }
    if let Some(r) = cuda_round_beside(globals, layers, cfg, state, next_pos, all_ids, pool, is_stop, &mut pick) {
        return r;
    }
    cuda_turn(globals, layers, state, |state| cuda_round_held(globals, layers, cfg, state, next_pos, all_ids, pool, is_stop, pick))
}

/// `cuda_spec_round` with the card in hand (`cuda_turn`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_round_held(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    next_pos: usize,
    all_ids: &[u32],
    pool: Option<&Pool>,
    is_stop: &dyn Fn(u32) -> bool,
    mut pick: Option<SpecPick<'_>>,
) -> Option<SpecRound> {
    // a drafter behind the MTP head has nothing to start from once the head is off: the copy drafts take over
    if let Some(d) = state.cuda.as_mut()
        && d.flash_behind()
        && !d.has_mtp()
    {
        d.flash_off();
    }
    let sc = if std::env::var_os("CMF_QWEN_SUFFIX").is_none() && state.cuda.as_ref().is_some_and(|d| d.flash_len() > 0) {
        None
    } else {
        cuda_copy_cfg()
    };
    let tape = match state.cuda.as_ref() {
        Some(d) if d.pos == next_pos => d.tape(),
        _ => return None,
    };
    // a sampled round draws from the rows' logits on the host: a window of the rows the card keeps
    let budget = if pick.is_some() { state.draft_budget.min(crate::gpu_cuda::qwen4::ROWS_KEPT - 1) } else { state.draft_budget };
    let mut drafts: Vec<u32> = Vec::new();
    if let Some(sc) = sc {
        state.cuda_copy.account(all_ids);
        if state.cuda_copy.at.is_none() && sc.strong > 0 {
            let (m, j) = suffix_find(all_ids, sc.strong);
            if m >= sc.strong {
                state.cuda_copy.start(j + 1, 1);
            }
        }
        if state.cuda_copy.at.is_some() {
            let run = state.cuda_copy.run;
            let mut most = (1 + 2 * run).min(sc.max);
            if let Some((fmax, factor)) = copy_frame_cfg() {
                let lim = fmax.min(budget).min((run as f32 * factor) as usize).min(tape.saturating_sub(1));
                if lim >= 63 {
                    most = lim;
                }
            }
            most = most.min(budget);
            if most > 0 {
                drafts = state.cuda_copy.draft(all_ids, most);
            }
        }
    }
    // no copy to follow: the MTP head drafts
    let copied = !drafts.is_empty();
    let depth = state.cuda_draft;
    // `CMF_QWEN_NCU=<n>`: round number n is the profiler's range, its block draft first, then its window
    static ROUNDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let ncu_round = std::env::var("CMF_QWEN_NCU").ok().and_then(|v| v.trim().parse::<usize>().ok());
    let ncu_on = ncu_round == Some(ROUNDS.load(std::sync::atomic::Ordering::Relaxed));
    let t_draft0 = std::time::Instant::now();
    // the block drafter beside the file, a whole round in one pass; the MTP head loaded beside it takes the rounds it
    // writes better (`DraftRace`)
    let mut block = false;
    // what each of the block's drafts was drawn from, where they were drawn
    let mut drawn: Vec<crate::sampler::Sparse> = Vec::new();
    let race = state.cuda.as_ref().is_some_and(|d| d.flash_len() > 0 && d.has_mtp() && !d.flash_behind()) && !draft_trace();
    let asked = !race || (drafts.is_empty() && budget > 0 && state.cuda_race.asks(next_pos));
    // the block alone where experts come and go: a further draft brings experts of its own, and its price is the machine's
    let priced = !race && dflash_keep_env().is_none() && state.cuda.as_mut().is_some_and(|d| d.flash_len() > 0 && !d.flash_behind() && d.partly()) && !draft_trace();
    if race && let Some(dev) = state.cuda.as_mut() {
        dev.flash_rest(!asked);
    }
    if drafts.is_empty()
        && budget > 0
        && asked
        && let Some(dev) = state.cuda.as_mut()
        && dev.flash_len() > 0
    {
        let kmax = dev.flash_len().min(budget).min(tape.saturating_sub(1));
        let (mut row, mut conf) = (vec![0f32; cfg.hidden], Vec::new());
        if (all_ids[next_pos] as usize) < globals.embed.rows() {
            globals.embed.row_f32(all_ids[next_pos] as usize, &mut row);
        }
        if ncu_on {
            dev.profiler_range(true);
        }
        let rng = &mut state.draft_rng;
        let draw = (pick.is_some() && state.draft_draw > 1e-3 && !draft_trace())
            .then(|| crate::gpu_cuda::qwen4::DraftDraw { sharp: 1.0 / state.draft_draw, at: std::array::from_fn(|_| rng.next_f32()) });
        let sharp = draw.as_ref().map_or(1.0, |d| d.sharp);
        let recent = &all_ids[all_ids.len().saturating_sub(256)..];
        let anchor = all_ids[next_pos];
        let drafted = match state.mtp.as_ref() {
            // the head drafts the first token, the block those after it
            Some(head) if dev.flash_behind() => dev.draft_behind(&head.layer, anchor, &row, next_pos, kmax, recent, draw.as_ref(), &mut drafts, &mut conf, &mut drawn),
            _ => dev.flash_draft(anchor, &row, next_pos, kmax, recent, draw.as_ref(), &mut drafts, &mut conf, &mut drawn),
        };
        if ncu_on {
            dev.profiler_range(false);
        }
        match drafted {
            Ok(true) if draft_trace() => {
                eprint!("dtrace {next_pos} flash {drafts:?} {conf:?}");
                drafts.clear();
            }
            Ok(true) => {
                let keep = if race {
                    let head = state.mtp.as_ref().map_or(1, |h| h.k).min(depth.held.len());
                    state.cuda_race.block(&conf, &drawn, sharp, &depth.held()[..head])
                } else if priced {
                    state.cuda_race.block(&conf, &drawn, sharp, &[])
                } else {
                    flash_keep(&conf, &drawn, sharp)
                };
                drafts.truncate(keep);
                block = true;
            }
            Ok(false) => drafts.clear(),
            Err(e) => {
                eprintln!("qwen4 cuda: the DFlash drafter failed ({e}); it stays off");
                drafts.clear();
                dev.flash_off();
            }
        }
    }
    if drafts.is_empty() && budget > 0 {
        if let (Some(head), Some(dev)) = (state.mtp.as_ref(), state.cuda.as_mut()) {
            if dev.has_mtp() {
                let embed = |id: u32, row: &mut [f32]| {
                    if (id as usize) < globals.embed.rows() {
                        globals.embed.row_f32(id as usize, row);
                    }
                };
                let kmax = head.k.min(budget).min(tape.saturating_sub(1)).min(7);
                let kmax = match draft_keep_env() {
                    _ if draft_trace() => kmax,
                    // the race knows what a row costs here
                    None if race => state.cuda_race.head(&depth, kmax),
                    _ => depth.k(kmax, draft_keep(head.shallow), head.shallow),
                };
                let mut out: Vec<u32> = Vec::new();
                match dev.draft(&head.layer, &embed, all_ids[next_pos], next_pos, kmax, &all_ids[all_ids.len().saturating_sub(256)..], &mut out) {
                    Ok(true) => drafts = out,
                    Ok(false) => {}
                    Err(e) => {
                        eprintln!("qwen4 cuda: the MTP head failed ({e}); it stays off");
                        dev.mtp_off();
                    }
                }
            }
        }
    }
    if draft_trace() {
        eprint!(" mtp {drafts:?}");
        drafts.truncate(1);
    }
    let t_draft = t_draft0.elapsed();
    let k = drafts.len();
    if k == 0 {
        return None;
    }
    ROUNDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let ids: Vec<u32> = std::iter::once(all_ids[next_pos]).chain(drafts.iter().copied()).collect();
    if !std::env::var_os("CMF_QWEN_NO_PLE").is_some()
        && !ple_host_pinned()
        && std::env::var("CMF_QWEN_WINDOW_PREFETCH").map(|v| v.trim() != "0").unwrap_or(true)
    {
        // the window's n-gram rows are known now: their pages are asked for before the pass needs them
        ple_prefetch_min(layers, cfg, &state.token_history, &ids, 1);
    }
    let mut dev = state.cuda.take()?;
    let h = cfg.hidden;
    let no_ple = std::env::var_os("CMF_QWEN_NO_PLE").is_some();
    let prof = std::env::var_os("CMF_QWEN_PROF").is_some();
    let t_round = std::time::Instant::now();
    if ncu_on {
        dev.profiler_range(true);
    }
    let res = (|| -> Result<(usize, Vec<f32>, Option<u32>), String> {
        let mut emb = vec![0.0f32; ids.len() * h];
        for (row, &id) in emb.chunks_mut(h).zip(&ids) {
            if (id as usize) < globals.embed.rows() {
                globals.embed.row_f32(id as usize, row);
            }
        }
        let t_host = t_round.elapsed();
        let mut row_ids: Vec<u32> = Vec::new();
        let t_spec = std::time::Instant::now();
        let history = &state.token_history;
        let rows_of = |li: usize| {
            if no_ple { Vec::new() } else { ple_rows_of(layers, cfg, history, &ids, pool, Some(li)).into_iter().nth(li).unwrap_or_default() }
        };
        let pen = state.top_pen.clone().filter(|_| state.top_ask.is_some()).map(|p| crate::gpu_cuda::qwen4::Penalty { held: ids[1..].to_vec(), ..p });
        dev.rows_ahead(pick.is_some(), state.top_ask, pen);
        dev.spec(layers, &emb, &rows_of, next_pos, &mut row_ids)?;
        let t_spec = t_spec.elapsed();
        let t_settle = std::time::Instant::now();
        if row_ids.len() != ids.len() {
            return Err("qwen4 cuda: a window came back short".into());
        }
        let mut a = 0;
        let mut bonus = None;
        let mut logits: Vec<f32> = Vec::new();
        if draft_trace() {
            let id = match pick.as_mut() {
                Some(pick) => pick(crate::sampler::Row::Whole(dev.window_row(0, &mut Vec::new())?), &[], None).unwrap_or(row_ids[0]),
                None if is_stop(row_ids[0]) => {
                    // (a barred id: the sampler draws from the row, as after a round without the trace)
                    dev.settle(1, &mut logits)?;
                    return Ok((0, logits, None));
                }
                None => row_ids[0],
            };
            eprintln!(" token {id}");
            dev.settle_fast(1)?;
            return Ok((0, logits, Some(id)));
        }
        let mut t_draw = std::time::Duration::ZERO;
        if let Some(pick) = pick.as_mut() {
            // sampled: the plain sampler's draw at each row, a draft held while the draw is it
            let (mut buf, mut cand) = (Vec::new(), Vec::new());
            loop {
                let from = if block && a < k { drawn.get(a).map(|q| (&q[..], drafts[a])) } else { None };
                let mut s = None;
                if let Some((lmax, sum)) = dev.window_top(a, &mut cand) {
                    s = pick(crate::sampler::Row::Top { cand: &mut cand, lmax, sum }, &drafts[..a], from);
                    if s.is_none() {
                        dev.top_short();
                    }
                }
                let s = match s {
                    Some(s) => s,
                    None => pick(crate::sampler::Row::Whole(dev.window_row(a, &mut buf)?), &drafts[..a], from).unwrap_or(row_ids[a]),
                };
                // behind the last draft it is the next token as it is
                if a == k || s != drafts[a] || is_stop(s) {
                    bonus = Some(s);
                    break;
                }
                a += 1;
            }
            t_draw = t_settle.elapsed();
        } else {
            while a < k && row_ids[a] == drafts[a] && !is_stop(drafts[a]) {
                a += 1;
            }
            if fast_settle_on() && !is_stop(row_ids[a]) {
                bonus = Some(row_ids[a]);
            }
        }
        // the next token, or the row it is drawn from, is here already: nothing to wait for
        let settled = if fast_settle_on() && (bonus.is_some() || !logits.is_empty()) {
            dev.settle_fast(a + 1)?
        } else {
            dev.settle(a + 1, &mut logits)?
        };
        let t_settle = t_settle.elapsed();
        if !settled {
            // too long a window to settle in part: the rows that stand run again
            bonus = None;
            let part: Vec<Vec<Vec<f32>>> = if no_ple { Vec::new() } else { ple_frame_rows(layers, cfg, &state.token_history, &ids[..a + 1], pool) };
            dev.forward(layers, &emb[..(a + 1) * h], &part, next_pos, Some(&mut logits))?;
        }
        if prof {
            eprintln!(
                "qwen4 cuda: round of {k} drafts, {a} accepted: host rows {:.1} ms, whole {:.1} ms",
                t_host.as_secs_f64() * 1e3,
                t_round.elapsed().as_secs_f64() * 1e3
            );
        }
        if std::env::var_os("CMF_QWEN_ROUND_LOG").is_some() {
            eprintln!(
                "qwen4 cuda: round {} k={k} a={a} draft {:.1} ms verify {:.1} ms lean={} spec {:.1} ms (queued in {:.1}) settle {:.1} ms (draws {:.1}) host {:.1} ms",
                if copied {
                    "copy"
                } else if block {
                    "dflash"
                } else {
                    "mtp"
                },
                t_draft.as_secs_f64() * 1e3,
                t_round.elapsed().as_secs_f64() * 1e3,
                u8::from(dev.lean_was()),
                t_spec.as_secs_f64() * 1e3,
                dev.launch_ms,
                t_settle.as_secs_f64() * 1e3,
                t_draw.as_secs_f64() * 1e3,
                t_host.as_secs_f64() * 1e3
            );
        }
        if bonus.is_some() {
            // the next token is drawn already
            logits.clear();
        }
        Ok((a, logits, bonus))
    })();
    if ncu_on {
        dev.profiler_range(false);
    }
    match res {
        Ok((a, logits, bonus)) => {
            state.token_history.extend_from_slice(&ids[..a + 1]);
            state.pos = next_pos + a + 1;
            state.cuda = Some(dev);
            if (race || priced && block) && !copied {
                let ms = |t: std::time::Duration| t.as_secs_f64() * 1e3;
                state.cuda_race.note(block, k, ms(t_draft), ms(t_round.elapsed()));
            }
            if !copied && !block {
                let shallow = state.mtp.as_ref().is_some_and(|h| h.shallow);
                state.cuda_draft.note(k, a, shallow);
            }
            Some(SpecRound { accepted: drafts[..a].to_vec(), logits, drafted: k, bonus })
        }
        Err(e) => {
            host_fallback_or_exit(&e);
            eprintln!("qwen4 cuda: {e}; the sequence continues on the host path");
            drop(dev);
            cuda_refused(globals, state);
            None
        }
    }
}

/// `CMF_QWEN_ADMIT_BATCH=0`: a multi-token frame admits its cold winners
/// token by token (the slots are the same either way; the batch only
/// runs the uploads of the whole frame in parallel).
#[cfg(feature = "gpu")]
fn admit_batch_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_QWEN_ADMIT_BATCH").as_deref() != Ok("0"))
}

/// Token-level profile of the device path (`CMF_QWEN_PROF`).
#[cfg(feature = "gpu")]
#[derive(Default)]
struct DevProf {
    encode: std::time::Duration,
    wait: std::time::Duration,
    cold_cpu: std::time::Duration,
    admit: std::time::Duration,
    head: std::time::Duration,
    cold_experts: usize,
    cold_dev: usize,
    layers_with_cold: usize,
    chains: usize,
    aborted: usize,
    /// finishing encoders into command buffers (encode-ahead included)
    finish: std::time::Duration,
    /// spin on the frame's fence only
    spin: std::time::Duration,
    /// from the fence to the next submit: cold parse, admissions, finalize
    post: std::time::Duration,
    /// gathering the frame's PLE n-gram rows from the mapped table
    ple: std::time::Duration,
    /// zero-shot lookahead hits vs actual cold experts (`CMF_QWEN_PROF`)
    la_hits: usize,
    la_cold_total: usize,
    /// GPU stage times from the timestamp probe (`CMF_QWEN_TS=1`), ns,
    /// indexed by `TS_NAMES`
    gpu: [f64; 17],
    gpu_last_end: Option<f64>,
}

/// How long an expert seen twice or more is kept ahead of the ones seen once: ticks of the pool's clock, which moves once
/// a layer and once an admission, so about a thousand tokens of a 40-layer model.
#[cfg(feature = "gpu")]
const HOT_WINDOW: u64 = 64 * 1024;

/// Whether an expert picked `seen` times, at `last` for the last time, is to be kept ahead of the ones seen once.
#[cfg(feature = "gpu")]
fn hot(seen: u16, last: u64, now: u64) -> bool {
    seen >= 2 && now.saturating_sub(last) <= HOT_WINDOW
}

/// `CMF_QWEN_LFU_EVICT`: 2-tier frequency-aware eviction (protect >=2-hit experts).
/// Enabled by default (measured -3.7% to -5.3% cold experts on M4 24 GB); set `0` for pure LRU.
#[cfg(feature = "gpu")]
fn lfu_evict_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_QWEN_LFU_EVICT").as_deref() != Ok("0"))
}

#[cfg(feature = "gpu")]
const TS_NAMES: [&str; 17] = [
    "pending", "ple", "attn_hc", "gdn_proj", "gdn_rec", "gdn_out", "qsa_proj", "qsa_attn",
    "qsa_out", "moe_hc", "router", "route", "gu", "dn", "tail", "head", "idle",
];

#[cfg(feature = "gpu")]
impl DevProf {
    /// Fold one frame's marks (`TS_MARKS` of them) into the stage sums.
    fn gpu_note(&mut self, fi: usize, n: usize, m: &[f64], gdn: Option<bool>) {
        if m.len() < 13 {
            return;
        }
        let d = |a: usize, b: usize| (m[b] - m[a]).max(0.0);
        if let Some(prev) = self.gpu_last_end {
            self.gpu[16] += (m[0] - prev).max(0.0);
        }
        self.gpu_last_end = Some(m[8]);
        self.gpu[0] += d(0, 1);
        if fi >= n {
            self.gpu[15] += d(7, 8);
            return;
        }
        self.gpu[1] += d(1, 2);
        self.gpu[2] += d(2, 3);
        let o = if gdn == Some(true) { 3 } else { 6 };
        self.gpu[o] += d(3, 9);
        self.gpu[o + 1] += d(9, 10);
        self.gpu[o + 2] += d(10, 4);
        self.gpu[9] += d(4, 5);
        self.gpu[10] += d(5, 11);
        self.gpu[11] += d(11, 6);
        self.gpu[12] += d(6, 12);
        self.gpu[13] += d(12, 7);
        self.gpu[14] += d(7, 8);
    }
}

/// A model with latent layers (Edge0) is loaded: its prompt chunks are sized for the experts' staging.
pub(crate) static LATENT_LOADED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Layers a prompt chunk's submission takes when some latent experts are read
/// from system memory (`CMF_QWEN_CHAIN` overrides).
const PROMPT_CHAIN_HOSTED: usize = 4;

/// The whole token on the card. Returns `false` when the device path is
/// not available (the caller then runs the host path); a refusal after
/// the first token of a sequence is reported once and turns the path off.
/// Tokens one device frame carries; the prompt is fed in chunks of this many.
#[cfg(feature = "gpu")]
pub fn prefill_chunk() -> usize {
    // CUDA runs a chunk as plain GEMMs over all of its tokens
    #[cfg(feature = "cuda")]
    if crate::gpu_cuda::selected() {
        // a latent model (Edge0) with part of its experts on the host carries those up once a chunk: a long chunk
        // is what its prompt speed comes from (Edge0-145B within 24 GB: 4096 tokens a chunk read a 4K prompt at
        // 2072 tok/s, 1024 at 852, for 4 % of the decode speed); a card under 20 GB has no room for its scratch
        let lean = if LATENT_LOADED.load(std::sync::atomic::Ordering::Relaxed) {
            match crate::gpu_cuda::vram_budget() >> 30 {
                20.. => 4096,
                14..=19 => 2048,
                _ => 1024,
            }
        } else if crate::gpu_cuda::qwen4::layer_major_prompt_on() {
            2048
        } else {
            1024
        };
        return std::env::var("CMF_QWEN_CUDA_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(if crate::gpu_cuda::qwen4::lean_card() {
                lean
            } else if crate::gpu_cuda::vram_budget() >= 72 << 30 {
                // 2 % over 8192 on prompts of 27,000 and 91,000 tokens, for 1.4 GB of scratch
                crate::gpu_cuda::qwen4::MAX_CHUNK
            } else if crate::gpu_cuda::vram_budget() >= 36 << 30 {
                // an expert's weights are read once for more rows: 5 % over 4096 on Qwen4-35B-A3B for 0.8 GB of scratch
                8192
            } else {
                4096
            })
            .clamp(1, crate::gpu_cuda::qwen4::MAX_CHUNK);
    }
    // `forward_tokens` cuts a chunk into TROWS-token frames when every expert is
    // resident; otherwise it streams the chunk layer by layer (`forward_stream_device`,
    // several frames), or cuts it into eight-token frames when that is off
    let rows = crate::gpu_wgpu::qwen4::TROWS;
    let dflt = if stream_on() { rows * stream_frames() } else { rows };
    std::env::var("CMF_QWEN_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(dflt)
        .clamp(1, rows * 64)
}

/// The layer-major prompt for a card that cannot hold every expert
/// (`forward_stream_device`); `CMF_QWEN_STREAM=0` keeps the eight-token frames.
#[cfg(feature = "gpu")]
fn stream_on() -> bool {
    std::env::var("CMF_QWEN_STREAM").as_deref() != Ok("0")
}

/// Frames (TROWS tokens each) of a streamed prompt chunk: `CMF_QWEN_STREAM_TOKENS` tokens,
/// 4096, or 2048 under an 11 GiB budget (a 12 GB card; its bank takes ~52 KiB a token).
#[cfg(feature = "gpu")]
fn stream_frames() -> usize {
    let rows = crate::gpu_wgpu::qwen4::TROWS;
    std::env::var("CMF_QWEN_STREAM_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| {
            if crate::gpu_wgpu::qwen4::vram_budget().is_some_and(|b| b < 11 << 30) { 2048 } else { 4096 }
        })
        .div_ceil(rows)
        .clamp(1, 64)
}

#[cfg(not(feature = "gpu"))]
pub fn prefill_chunk() -> usize {
    1
}

/// Tokens of a prompt one `forward_tokens` call takes: a chunk (`prefill_chunk`); with the stack over several
/// CUDA cards, sixteen chunks, which the cards run as a pipeline, every card on a part of its own (`cuda_run`;
/// the pipeline fills once a call: three parts' time).
/// The caller looks at its cancel flag between calls.
pub fn prefill_call() -> usize {
    #[cfg(feature = "cuda")]
    if crate::gpu_cuda::selected() {
        if crate::gpu_cuda::qwen4::pipe_on() && crate::gpu_cuda::spread_ords().0.len() > 1 {
            return prefill_chunk().saturating_mul(16);
        }
        if crate::gpu_cuda::qwen4::layer_major_prompt_on() {
            return prefill_chunk().max(32768);
        }
        // one card with room for whole chunks: a few a call, the host rows of each made while the card runs the one before
        if crate::gpu_cuda::qwen4::pipe_on() && !crate::gpu_cuda::qwen4::lean_card() {
            return prefill_chunk().saturating_mul(ONE_CARD_CHUNKS);
        }
    }
    prefill_chunk()
}

/// Prompt tokens one call of the host path takes (`prompt_host`): the caller looks at its cancel flag between two.
/// `CMF_QWEN_HOST_CHUNK`; 1 = token by token.
fn host_chunk() -> usize {
    std::env::var("CMF_QWEN_HOST_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256).max(1)
}

/// How many conversations `serve` answers at once with this model on a CUDA card, `asked` at the most. A looped stack
/// (`<stem>.loop.cmf`) and one with latent experts keep one conversation's state.
#[cfg(feature = "cuda")]
pub fn serve_slots(model: &CmfModel, asked: usize) -> usize {
    let looped = model.path.with_extension("loop.cmf").exists() && std::env::var(crate::qwen4_loop::ENV_LOOPS).as_deref().map(str::trim) != Ok("1");
    let latent = model.tensors.iter().any(|t| t.name.ends_with("mlp.latent_down.weight"));
    if looped || latent { asked.min(1) } else { asked.min(crate::gpu_cuda::qwen4::talks::MOST) }
}

#[cfg(not(feature = "cuda"))]
pub fn serve_slots(_: &CmfModel, asked: usize) -> usize {
    asked.min(1)
}

/// Where the call that starts at `pos` of a prompt of `len` tokens ends: [`prefill_call_for`] tokens on. On the host
/// the last few tokens join the call before them: a call reads every layer's weights, whatever its length.
pub fn prefill_end(globals: &Globals, state: &State, pos: usize, len: usize) -> usize {
    let call = prefill_call_for(globals, state);
    let end = (pos + call).min(len);
    if call == host_chunk() && !crate::gpu::enabled_here() && len - end < call / 4 { len } else { end }
}

/// [`prefill_call`] for this stack. A looped stack whose passes no card walks reads its prompt on the host path,
/// where a call is a plain loop over its tokens however many it is given: it takes one token a call, so the
/// caller's look at its cancel flag comes after every token and not after a chunk sized for a card. With a live
/// device (CUDA or wgpu) the card walks the passes of a whole chunk, and the call is the stock one; the first
/// call of a sequence, which builds the device or records its refusal, is one token too.
pub fn prefill_call_for(globals: &Globals, state: &State) -> usize {
    match globals.looped.as_ref() {
        Some(a) if !loop_card_live(a, state) => 1,
        None if !crate::gpu::enabled_here() => host_chunk(),
        _ => prefill_call(),
    }
}

/// A device that walks this looped stack's passes exists and has not been turned off: the CUDA one, or the wgpu
/// frames' unrolled stack.
fn loop_card_live(a: &LoopAdapter, state: &State) -> bool {
    #[cfg(feature = "cuda")]
    if loop_on_cuda() {
        return !state.cuda_off && state.cuda.is_some();
    }
    #[cfg(feature = "gpu")]
    if loop_on_wgpu(a) {
        return !state.device_off && state.dev.is_some();
    }
    let _ = (a, state);
    false
}

/// Several consecutive tokens (`ids` at `pos0..`), logits of the last one
/// when `want_logits`. The device path runs them in one frame per layer;
/// otherwise each token takes the host path.
#[allow(clippy::too_many_arguments)]
/// Debug (`CMF_QWEN_TOPLOG=1`): the five largest logits of the last row
/// after a chunked prompt, for comparing prompt-frame kernels.
fn top_log(logits: &[f32], vocab: usize) {
    if vocab == 0 || logits.len() < vocab {
        return;
    }
    let row = &logits[logits.len() - vocab..];
    let mut ix: Vec<usize> = (0..vocab).collect();
    ix.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    let top: Vec<String> = ix[..5].iter().map(|&i| format!("{i}:{:.4}", row[i])).collect();
    eprintln!("[toplog] {}", top.join(" "));
}

/// `CMF_QWEN_CUDA_CHECK=1`: the host path runs the same tokens and every
/// stage of the chunk's last token is compared (slow: a host token each).
#[cfg(feature = "cuda")]
fn cuda_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_QWEN_CUDA_CHECK").as_deref() == Ok("1"))
}

/// The smallest part of a prompt a card takes in the pipeline over several cards (`cuda_run`).
#[cfg(feature = "cuda")]
const PIPE_MIN: usize = 256;

/// Chunks of a prompt one call gives a single card (`prefill_call`): the caller looks at its cancel flag between calls.
#[cfg(feature = "cuda")]
const ONE_CARD_CHUNKS: usize = 4;

/// `ids` at `pos0..` through the CUDA device, in chunks of its capacity;
/// `history` are the tokens before them (the n-gram tables hash it).
/// With `CMF_QWEN_TEACHER_DUMP=<dir>` every row of these passes goes to the
/// teacher dump (`gpu_cuda::qwen4::Teacher`: its token, position, final hyper
/// state and top-k logits): the device gets the ids by position for the call
/// (`Dev::teacher_ids`) and none outlive it, so a pass of other tokens (a
/// window's re-run) is not dumped.
/// With `score` the chunks are scored on the way (`Scored`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_run(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    dev: &mut crate::gpu_cuda::qwen4::Dev,
    history: &[u32],
    ids: &[u32],
    pos0: usize,
    pool: Option<&Pool>,
    logits: Option<&mut Vec<f32>>,
    score: Option<&mut Scored>,
    media: Option<&crate::qwen4_vision::Media>,
) -> Result<(), String> {
    // a sequence of the prompt with images turns its positions by the prompt's table; any other by its own
    let media = media.filter(|m| m.covers(history, ids, pos0));
    // `CMF_QWEN_MROPE=0`: the image rows at plain positions (a check of what the table does, not a mode to run)
    let table = media.filter(|_| std::env::var("CMF_QWEN_MROPE").as_deref() != Ok("0"));
    dev.set_mrope(table.map_or(0, |m| std::ptr::from_ref(m) as usize), table.map(|m| (&m.mrope[..], m.sections)))?;
    dev.teacher_ids(pos0, ids);
    let r = cuda_run_chunks(globals, layers, cfg, dev, history, ids, pos0, pool, logits, score, media);
    dev.teacher_ids(0, &[]);
    r
}

/// The first row of a chunk of `rows` rows at position `pos0` that a score starting at position `start` takes
/// (`rows`: none of them, the chunk only builds the state the later ones are scored on).
#[cfg(any(feature = "cuda", test))]
fn score_from(pos0: usize, rows: usize, start: usize) -> usize {
    start.saturating_sub(pos0).min(rows)
}

/// A teacher-forced score that rides a prompt's chunk walk (`cuda_run_chunks`, a walk from position 0): every
/// chunk goes through the card and stands exactly as a prompt's does, and its rows at positions `start..` are
/// scored there against the token that follows each (`Dev::forward_score`), so a chunk brings back two words a
/// scored row instead of a vocabulary of logits a token.
#[cfg(feature = "cuda")]
struct Scored<'a> {
    /// `next[p]`: the token after the one at position `p`.
    next: &'a [u32],
    /// The first scored position.
    start: usize,
    /// The sum of `-ln p(next)` over the scored positions, in f64, and their count.
    nll: f64,
    cnt: usize,
    /// Scored positions whose most likely token was the one that followed.
    top1: usize,
    /// `CMF_PPL_TRACE`: a line a scored position, as the serial scorer prints (without the two logits, which
    /// stay on the card).
    trace: bool,
    /// The walk stopped at a row whose log-probability was not finite: the `Err` is the score's, the card's
    /// chunk stands and its device is whole.
    bad: bool,
    lp: Vec<f32>,
    arg: Vec<u32>,
}

#[cfg(feature = "cuda")]
impl Scored<'_> {
    /// One chunk of the walk, `rows` tokens at position `pos0` (their embedding rows `emb`, a layer's n-gram rows
    /// from `ple`), through the card and scored. A row whose log-probability is not finite (a NaN or infinite
    /// logit, a target outside the vocabulary) ends the score with an `Err` and `bad` set: a sum with it in is
    /// not a measure.
    fn chunk(
        &mut self,
        dev: &mut crate::gpu_cuda::qwen4::Dev,
        layers: &[Layer],
        emb: &[f32],
        ple: &dyn Fn(usize) -> Vec<Vec<f32>>,
        pos0: usize,
        rows: usize,
    ) -> Result<(), String> {
        let from = score_from(pos0, rows, self.start);
        let targets = self
            .next
            .get(pos0 + from..pos0 + rows)
            .ok_or_else(|| format!("qwen4 cuda: no next tokens for the rows at {}..{}", pos0 + from, pos0 + rows))?;
        dev.forward_score(layers, emb, ple, pos0, from, targets, &mut self.lp, &mut self.arg)?;
        if self.lp.len() != targets.len() || self.arg.len() != targets.len() {
            return Err(format!("qwen4 cuda: {} scores came back for {} rows at {}", self.lp.len(), targets.len(), pos0 + from));
        }
        for (j, ((&lp, &top), &target)) in self.lp.iter().zip(&self.arg).zip(targets).enumerate() {
            let pos = pos0 + from + j;
            if !lp.is_finite() {
                self.bad = true;
                return Err(format!("qwen4 cuda: the log-probability of token {target} at position {pos} is {lp}"));
            }
            self.nll -= lp as f64;
            self.cnt += 1;
            self.top1 += usize::from(top == target);
            if self.trace && pos < 10_000 {
                eprintln!("pos {pos:3} tgt {target:6} nll {:7.3} | top1 {top:6}", -lp);
            }
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
fn fill_embed_rows(embed: &QTensor, ids: &[u32], emb: &mut [f32], h: usize, pool: Option<&Pool>) {
    let rows = embed.rows();
    let do_range = |start: usize, end: usize, dst: &mut [f32]| {
        for (row, &id) in dst.chunks_mut(h).zip(&ids[start..end]) {
            if (id as usize) < rows {
                embed.row_f32(id as usize, row);
            }
        }
    };
    if ids.len() >= 128 && let Some(pool) = pool {
        let base = emb.as_mut_ptr() as usize;
        // SAFETY: `pool.run_rows` hands disjoint `[start, end)` ranges across threads and joins before return.
        pool.run_rows(ids.len(), &|start, end| {
            let dst = unsafe { std::slice::from_raw_parts_mut((base as *mut f32).add(start * h), (end - start) * h) };
            do_range(start, end, dst);
        });
    } else {
        do_range(0, ids.len(), emb);
    }
}

/// `cuda_run` without the teacher dump's ids. A scored walk (`score`) brings no logits back.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_run_chunks(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    dev: &mut crate::gpu_cuda::qwen4::Dev,
    history: &[u32],
    ids: &[u32],
    pos0: usize,
    pool: Option<&Pool>,
    mut logits: Option<&mut Vec<f32>>,
    mut score: Option<&mut Scored>,
    media: Option<&crate::qwen4_vision::Media>,
) -> Result<(), String> {
    let h = cfg.hidden;
    let chunk = dev.chunk().max(1);
    let no_ple = std::env::var_os("CMF_QWEN_NO_PLE").is_some();
    let prof = std::env::var_os("CMF_QWEN_PROF").is_some();
    // a prompt's n-gram rows leave the disk while the first chunk runs
    if !no_ple && !ple_host_pinned() && ids.len() >= 64 {
        ple_prefetch(layers, cfg, history, ids);
    }
    // the history of a later chunk also holds the chunks before it
    let mut grown: Vec<u32> = Vec::new();
    if score.is_none() && dev.can_layer_major(ids.len()) {
        let t0 = std::time::Instant::now();
        let mut emb = vec![0.0f32; ids.len() * h];
        fill_embed_rows(&globals.embed, ids, &mut emb, h, pool);
        if let Some(m) = media {
            m.apply(pos0, &mut emb);
        }
        let ple = if no_ple { Vec::new() } else { ple_frame_rows(layers, cfg, history, ids, pool) };
        if prof {
            eprintln!("qwen4 cuda: host rows of {} tokens {:.1} ms", ids.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
        if dev.forward_layer_major(layers, &emb, &ple, pos0, logits.as_deref_mut())? {
            return Ok(());
        }
    }
    // several chunks over several cards: a pipeline, every card on a chunk of its own (`Dev::forward_parts`),
    // this thread making a chunk's host rows while the cards run the ones before. Not for a scored walk: the
    // pipeline brings back the last chunk's logits alone, and every chunk of a score brings its rows' results,
    // so its chunks take the cards one after another.
    // One card takes whole chunks the same way: it stood idle while this thread made the rows of the next one.
    if score.is_none() && ids.len() >= 1024 && dev.sends_ahead() && crate::gpu_cuda::qwen4::pipe_on() {
        // parts of one size, or the last one reads every expert for a few rows
        let part = ids.len().div_ceil(ids.len().div_ceil(chunk)).next_multiple_of(8).min(chunk);
        let fill = |from: usize, layer: Option<usize>, out: &mut [f32]| match layer {
            None => {
                out.fill(0.0);
                fill_embed_rows(&globals.embed, &ids[from..from + out.len() / h], out, h, pool);
                if let Some(m) = media {
                    m.apply(pos0 + from, out);
                }
            }
            Some(li) => match layers[li].ple.as_ref().filter(|_| !no_ple) {
                Some(pw) => ple_rows_into(pw, cfg, history, ids, from, out, pool),
                None => out.fill(0.0),
            },
        };
        if !no_ple {
            return dev.forward_ahead(layers, ids.len(), part, &fill, pos0, logits);
        }
    }
    let ahead = dev.cards() > 1 || (chunk >= PIPE_MIN && ids.len() > chunk && !crate::gpu_cuda::qwen4::lean_card());
    if ahead && !dev.want_trace && crate::gpu_cuda::qwen4::pipe_on() && ids.len() >= 2 * PIPE_MIN && score.is_none() {
        // The part a card takes at a time. A part costs a card about 90 ms whatever its rows (every expert of
        // its layers is read once a part, 17 GB a card) and 0.185 ms a token on a V100, and with four cards a
        // prompt of N tokens in parts of p takes (N / p + 3) parts: the least at p = sqrt(N * 90 / (3 * 0.185)),
        // about sqrt(160 N): 576 tokens for a prompt of 2 000, 1 024 for 6 000, 2 000 for 24 000. No fewer
        // than 256 tokens and no more than the device's chunk; `CMF_QWEN_PIPE_ROWS` names the size.
        let chunk = std::env::var("CMF_QWEN_PIPE_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or_else(|| if dev.cards() > 1 { (((160 * ids.len()) as f64).sqrt() as usize).next_multiple_of(64) } else { chunk })
            .clamp(PIPE_MIN, chunk.max(PIPE_MIN))
            .min(chunk);
        let n_chunks = ids.len().div_ceil(chunk);
        let mut prep = |j: usize| -> Result<crate::gpu_cuda::qwen4::Part, String> {
            let (off, end) = (j * chunk, ((j + 1) * chunk).min(ids.len()));
            let part = &ids[off..end];
            let t0 = std::time::Instant::now();
            let mut emb = vec![0.0f32; part.len() * h];
            fill_embed_rows(&globals.embed, part, &mut emb, h, pool);
            if let Some(m) = media {
                m.apply(pos0 + off, &mut emb);
            }
            let ple = if no_ple {
                Vec::new()
            } else if off == 0 {
                ple_frame_rows(layers, cfg, history, part, pool)
            } else {
                if grown.is_empty() {
                    grown.extend_from_slice(history);
                }
                grown.extend_from_slice(&ids[grown.len() - history.len()..off]);
                ple_frame_rows(layers, cfg, &grown, part, pool)
            };
            if prof {
                eprintln!("qwen4 cuda: host rows of {} tokens {:.1} ms", part.len(), t0.elapsed().as_secs_f64() * 1e3);
            }
            Ok(crate::gpu_cuda::qwen4::Part { emb, ple })
        };
        if n_chunks > 1 {
            return dev.forward_parts(layers, n_chunks, &mut prep, pos0, pos0 + ids.len(), logits);
        }
    }
    let mut off = 0usize;
    while off < ids.len() {
        let end = (off + chunk).min(ids.len());
        let part = &ids[off..end];
        let t0 = std::time::Instant::now();
        let mut emb = vec![0.0f32; part.len() * h];
        fill_embed_rows(&globals.embed, part, &mut emb, h, pool);
        if let Some(m) = media {
            m.apply(pos0 + off, &mut emb);
        }
        // a decode step or a window asks for a layer's rows when the pass gets there
        let lazy = !no_ple && part.len() <= 8 && off == 0;
        let ple = if no_ple || lazy {
            Vec::new()
        } else if off == 0 {
            ple_frame_rows(layers, cfg, history, part, pool)
        } else {
            if grown.is_empty() {
                grown.extend_from_slice(history);
            }
            grown.extend_from_slice(&ids[grown.len() - history.len()..off]);
            ple_frame_rows(layers, cfg, &grown, part, pool)
        };
        if prof && part.len() > 1 {
            eprintln!("qwen4 cuda: host rows of {} tokens {:.1} ms", part.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
        let lg = if end == ids.len() { logits.take() } else { None };
        if let Some(sc) = score.as_deref_mut() {
            // the chunk as below, with the same n-gram rows asked for the same way, and its rows scored
            let rows_of = |li: usize| ple_rows_of(layers, cfg, history, part, pool, Some(li)).into_iter().nth(li).unwrap_or_default();
            let eager = |li: usize| ple.get(li).cloned().unwrap_or_default();
            let rows: &dyn Fn(usize) -> Vec<Vec<f32>> = if lazy { &rows_of } else { &eager };
            sc.chunk(dev, layers, &emb, rows, pos0 + off, part.len())?;
        } else if lazy {
            let rows_of = |li: usize| ple_rows_of(layers, cfg, history, part, pool, Some(li)).into_iter().nth(li).unwrap_or_default();
            dev.forward_lazy(layers, &emb, &rows_of, pos0 + off, lg)?;
        } else {
            dev.forward(layers, &emb, &ple, pos0 + off, lg)?;
        }
        off = end;
    }
    Ok(())
}

/// The prompt has run on the CUDA card: the arena is refilled with what this request needs
/// (see `prompt_done` of the wgpu path): the task's pack (`CMF_QWEN_PACKS`, named by
/// `CMF_QWEN_TASK_HINT`) blended with the prompt's own routing (`CMF_QWEN_PACK_MIX`, the
/// prompt's share, default 0.5; 1 without a pack); `CMF_QWEN_PACK_SWAP` bounds the experts
/// brought in (default 4096). Off unless `CMF_QWEN_SELF_PACK=1`: on the CUDA card the refill
/// from the prompt's own routing alone changed the decode speed by less than the run-to-run
/// spread (with zero copy too), and the python pack on a writing task made it slower.
#[cfg(feature = "cuda")]
fn cuda_prompt_done(layers: &[Layer], state: &mut State) {
    if std::env::var("CMF_QWEN_SELF_PACK").as_deref() != Ok("1") {
        return;
    }
    let (n, ne) = (layers.len(), layers.first().map_or(0, |l| l.moe.experts.len()));
    if n == 0 || ne == 0 || state.cuda.is_none() {
        return;
    }
    if state.packs.is_none() {
        state.packs = Some(PackSet::load(n, ne));
    }
    let packs = state.packs.as_ref().and_then(|p| p.as_ref());
    // the pack: named from outside, or the router's choice on the prompt's routing
    let weighted: Vec<(usize, f32)> = match packs {
        Some(p) => match p.hint_weights() {
            Some(w) => w,
            None => state
                .cuda
                .as_ref()
                .and_then(|d| p.decide(&d.route_hist(), ne))
                .map(|(i, _)| vec![(i, 1.0)])
                .unwrap_or_default(),
        },
        None => Vec::new(),
    };
    let pack: Option<Vec<f32>> = packs.filter(|_| !weighted.is_empty()).map(|p| {
        let mut pk = vec![0f32; n * ne];
        for &(i, w) in &weighted {
            for l in 0..n {
                let row = &p.profiles[i].counts[l * ne..(l + 1) * ne];
                let ps = row.iter().map(|&c| c as f32).sum::<f32>().max(1.0);
                for (o, &c) in pk[l * ne..(l + 1) * ne].iter_mut().zip(row) {
                    *o += w * c as f32 / ps;
                }
            }
        }
        pk
    });
    let mix: f32 = if pack.is_some() { std::env::var("CMF_QWEN_PACK_MIX").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5f32).clamp(0.0, 1.0) } else { 1.0 };
    let max_swap = std::env::var("CMF_QWEN_PACK_SWAP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4096);
    let t0 = std::time::Instant::now();
    let name = weighted.first().and_then(|&(i, _)| packs.map(|p| p.names[i].clone())).unwrap_or_else(|| "prompt routing".into());
    let Some(dev) = state.cuda.as_mut() else { return };
    match dev.retarget(layers, pack.as_deref(), mix, max_swap) {
        Ok((out, inn)) => {
            if std::env::var_os("CMF_QWEN_PROF").is_some() || std::env::var_os("CMF_QWEN_PACK_LOG").is_some() {
                eprintln!("qwen4 cuda: pack {name} (prompt share {mix}): {out} experts out, {inn} in, {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        Err(e) => eprintln!("qwen4 cuda: pack: {e}"),
    }
}

/// `CMF_QWEN_HOST_FALLBACK=0`: a stack the cards refused does not continue on the host: the process ends with
/// the reason (exit code 3). For a file meant for the cards alone: on a host without the fast expert kernel the
/// host path of a 110 GB file is not a way to serve it, and the fall to it is a single line in the log.
#[cfg(any(feature = "gpu", feature = "cuda"))]
fn host_fallback_or_exit(why: &str) {
    if std::env::var("CMF_QWEN_HOST_FALLBACK").is_ok_and(|v| v.trim() == "0") {
        eprintln!("qwen4: {why}; CMF_QWEN_HOST_FALLBACK=0: the host path is not taken, stopping");
        std::process::exit(3);
    }
}

/// `CMF_QWEN_MTP=0` leaves an answer without drafts (`pipeline.rs`): the block drafters stay off the card with the head,
/// or every token would still be put into their caches (80 us a conversation on an A100).
#[cfg(feature = "cuda")]
fn no_drafts() -> bool {
    std::env::var("CMF_QWEN_MTP").as_deref() == Ok("0")
}

/// Whether the rounds' drafts come from the DFlash 2 sidecar beside the file (`<stem>.dflash.cmf`): it is there and
/// `CMF_DFLASH=0` or `CMF_DFLASH_PICK=mtp` does not leave it out. The MTP head is then loaded beside it only where
/// the two share the rounds (`race_on`).
#[cfg(feature = "cuda")]
fn flash_beside(layers: &[Layer]) -> bool {
    !no_drafts()
        && std::env::var("CMF_DFLASH").as_deref() != Ok("0")
        && std::env::var("CMF_DFLASH_PICK").as_deref() != Ok("mtp")
        && (crate::gpu_cuda::spread_ords().0.len() <= 1 || crate::gpu_cuda::qwen4::multi_dflash_on())
        && model_of(layers).is_some_and(|m| crate::dflash::sidecar_path(&m.path).exists())
}

/// Whether the MTP head and the DFlash drafter share the rounds of an answer (`DraftRace`): `CMF_DFLASH_PICK=auto`, and
/// unset where it was measured, on V100 and on one Blackwell card (a PRO 6000, the NVFP4 file, sampled: 593 tok/s with
/// both, 554 with the block alone, 551 with the head alone; Russian 428, 368, 463), and on an RTX 3060 (the `q4tp` file,
/// greedy: 104 with both, 97 with the block alone; Russian 80 and 70). `dflash` and `mtp` pin one of them,
/// `CMF_DFLASH=1` (the web panel's "DFlash") the block.
#[cfg(feature = "cuda")]
fn race_on(layers: &[Layer]) -> bool {
    match std::env::var("CMF_DFLASH_PICK").as_deref().map(str::trim) {
        Ok("auto") => return true,
        Ok("dflash" | "mtp") => return false,
        _ => {}
    }
    if std::env::var("CMF_DFLASH").as_deref().map(str::trim) == Ok("1") {
        return false;
    }
    let one = crate::gpu_cuda::spread_ords().0.len() <= 1;
    if one && crate::gpu_cuda::cc_86() {
        return true;
    }
    // The file-size test counts the 11.4 GB host n-gram table. On an L4 the
    // Q4TP experts (15.7 GiB) fit alongside both drafters. Avoid displacing
    // experts on a busy or capped card just to add the second drafter.
    if one && measured_default() && crate::gpu_cuda::device_name().as_deref() == Some("NVIDIA L4") {
        return layers.first().and_then(|l| l.moe.experts.first()).is_some_and(|e| e.gate_proj.model_dtype() == Some(TensorDtype::Q4TiledP))
            && crate::gpu_cuda::card_free().min(crate::gpu_cuda::card_total()) >= 21 << 30;
    }
    (crate::gpu_cuda::volta() || one && crate::gpu_cuda::cc_major() == 12) && cards_hold(layers)
}

/// Whether the cards hold the whole file with 2 GB to spare: only then is there room for a second drafter. Where experts
/// come and go, the MTP head's half a gigabyte is worth more as their places (two V100 kept to 16 GB: 125 tok/s with
/// both drafters, 134 with the DFlash block alone; one Blackwell card with 16 GB free: 461 and 465). An RTX 3060, whose
/// steps are long and whose bus is wide, is faster with both ([`race_on`]). `CMF_DFLASH_PICK=auto` loads both all the same.
#[cfg(feature = "cuda")]
fn cards_hold(layers: &[Layer]) -> bool {
    let file = model_of(layers).and_then(|m| std::fs::metadata(&m.path).ok()).map_or(u64::MAX, |m| m.len());
    let cards = crate::gpu_cuda::spread_ords().0.len() as u64;
    file.saturating_add(2 << 30) <= cards * crate::gpu_cuda::vram_budget()
}

/// `CMF_QWEN_DRAFT_TRACE=1`: every round drafts with both, the answer moves by one token, and the round's drafts, their
/// scores and the token go to the log: what each drafter would have given at every position.
#[cfg(feature = "cuda")]
fn draft_trace() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_DRAFT_TRACE").is_ok_and(|v| v.trim() == "1"))
}

/// The model file the layers' experts are mapped from.
#[cfg(any(feature = "cuda", feature = "gpu"))]
fn model_of(layers: &[Layer]) -> Option<Arc<CmfModel>> {
    layers.first().and_then(|l| l.moe.experts.first()).and_then(|f| f.gate_proj.model_arc())
}

/// Whether the wgpu path should load `<stem>.dflash.cmf` beside the target file: by default on an Apple M5, where it
/// was measured, elsewhere with `CMF_DFLASH=1`.
#[cfg(feature = "gpu")]
fn wgpu_flash_beside(layers: &[Layer]) -> bool {
    let want = match std::env::var("CMF_DFLASH").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => crate::gpu_wgpu::metal4::m5(),
    };
    want
        && std::env::var("CMF_DFLASH_PICK").as_deref() != Ok("mtp")
        && model_of(layers).is_some_and(|m| crate::dflash::sidecar_path(&m.path).exists())
}

/// Whether a block drafter that starts from the MTP head's draft (`<stem>.dmtp.cmf`) lies beside the file and may run:
/// `CMF_DFLASH=0` and a `CMF_DFLASH_PICK` that names another drafter leave it out.
#[cfg(feature = "cuda")]
fn behind_beside(layers: &[Layer]) -> bool {
    !no_drafts()
        && std::env::var("CMF_DFLASH").as_deref() != Ok("0")
        && !matches!(std::env::var("CMF_DFLASH_PICK").as_deref().map(str::trim), Ok("mtp" | "dflash" | "auto"))
        && (crate::gpu_cuda::spread_ords().0.len() <= 1 || crate::gpu_cuda::qwen4::multi_dflash_on())
        && model_of(layers).is_some_and(|m| crate::dflash::dmtp_path(&m.path).exists())
}

/// A block drafter's tensors and the target's embedding rows of its mask tokens, one a row after the anchor. With `head`
/// (the MTP head is there) the drafter that starts from its draft comes first, else the plain DFlash 2 block.
#[cfg(feature = "cuda")]
fn flash_parts(globals: &Globals, layers: &[Layer], head: bool) -> Option<crate::gpu_cuda::qwen4::FlashParts> {
    let model = model_of(layers)?;
    let found = if head && behind_beside(layers) {
        crate::dflash::Parts::behind_target(&model)
    } else if flash_beside(layers) {
        crate::dflash::Parts::for_target(&model)
    } else {
        None
    };
    match found? {
        Ok(p) => {
            let (h, run) = (globals.embed.cols(), p.g.behind.as_ref().is_some_and(|b| b.mask_run));
            let mut mask = vec![0f32; (p.g.block - 1) * h];
            for (j, row) in mask.chunks_exact_mut(h).enumerate() {
                let id = p.g.mask_token as usize + if run { j } else { 0 };
                if id < globals.embed.rows() {
                    globals.embed.row_f32(id, row);
                }
            }
            Some((p, mask))
        }
        Err(e) => {
            eprintln!("qwen4 cuda: the DFlash sidecar is left out: {e}");
            None
        }
    }
}

/// `CMF_QWEN_DFLASH_KEEP`, where it is set.
#[cfg(any(feature = "cuda", feature = "gpu"))]
fn dflash_keep_env() -> Option<f32> {
    static V: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_DFLASH_KEEP").ok().and_then(|v| v.trim().parse().ok()))
}

/// How many of a block's drafts a round verifies: those whose chance to stand with all before them (the product of the
/// selector's shares) is at least `CMF_QWEN_DFLASH_KEEP`, one at the least.
#[cfg(any(feature = "cuda", feature = "gpu"))]
fn flash_keep(conf: &[f32], dist: &[crate::sampler::Sparse], sharp: f32) -> usize {
    let keep = dflash_keep_env().unwrap_or(0.4);
    let mut p = 1f32;
    let held = |(before, with): &(f32, f32)| {
        let on = p * before >= keep;
        p *= with;
        on
    };
    flash_chances(conf, dist, sharp, |c| c).take_while(held).count().max(1).min(conf.len())
}

/// The chance of each of a block's drafts to stand, by `chance` of its share of its row's candidates (`conf`): before the
/// draft is known, and with it. The two are one for the best candidates. A draft that was drawn (from `dist`, at `sharp`)
/// may be left out for what its row is and for the drafts before it, never for what it is itself: with only the likely ones
/// verified (`sampler::sample_beside`) and a plain draw in place of the others, likely tokens came more often than the
/// model has them. Shares 0.5, 0.3, 0.15, 0.05, a draft kept from 0.4 on: 0.63, 0.17, 0.15, 0.06.
#[cfg(any(feature = "cuda", feature = "gpu"))]
fn flash_chances<'a>(conf: &'a [f32], dist: &'a [crate::sampler::Sparse], sharp: f32, chance: impl Fn(f32) -> f32 + 'a) -> impl Iterator<Item = (f32, f32)> + 'a {
    conf.iter().enumerate().map(move |(i, &c)| {
        let with = chance(c);
        let Some(q) = dist.get(i).filter(|q| !q.is_empty()) else { return (with, with) };
        // the row's shares as `conf` counts them, without the draw's temperature
        let all: f32 = q.iter().map(|x| x.1.powf(1.0 / sharp)).sum();
        (q.iter().map(|x| x.1 * chance(x.1.powf(1.0 / sharp) / all)).sum(), with)
    })
}

/// `f` with the device in `state.cuda`, where the conversations of a server share one (`talks`): the call waits for its
/// turn on the card, with this conversation's state in the layers, and gives the card back. A `State` with a device of its
/// own calls `f` as it is.
#[cfg(feature = "cuda")]
fn cuda_turn<T>(globals: &Globals, layers: &[Layer], state: &mut State, f: impl FnOnce(&mut State) -> T) -> T {
    if state.cuda_off || !crate::gpu_cuda::selected() {
        return f(state);
    }
    if state.seat.is_none() && state.cuda.is_none() {
        state.seat = talks::sit(globals, layers);
    }
    let Some(seat) = state.seat.take() else { return f(state) };
    match seat.enter() {
        talks::Entered::Dev(d) => state.cuda = Some(*d),
        talks::Entered::Make => {}
        talks::Entered::Read(logits) => {
            (state.seat, state.read) = (Some(seat), Some(logits));
            return f(state);
        }
        talks::Entered::Dead => {
            host_fallback_or_exit("the card is lost to its conversations");
            cuda_refused(globals, state);
            return f(state);
        }
    }
    let back = talks::Back::new(&seat);
    state.place = Some(seat.place());
    let r = f(state);
    state.place = None;
    back.leave(state.cuda.take(), state.cuda_off);
    if !state.cuda_off {
        state.seat = Some(seat);
    }
    r
}

/// The MTP head's host side, for the drafts (the file's; `CMF_QWEN_MTP=0` leaves it out).
#[cfg(feature = "cuda")]
fn cuda_head(state: &mut State, layers: &[Layer]) {
    if state.mtp.is_none()
        && !state.mtp_tried
        && (state.cuda.as_ref().is_some_and(|d| d.has_mtp()) || state.seat.as_ref().is_some_and(|s| s.has_mtp()))
        && let Some(model) = model_of(layers)
    {
        state.mtp_tried = true;
        state.mtp = MtpHead::load(&model, model.arch());
    }
}

/// The step of a conversation whose turn is beside others' (`talks`): one common window for all of them. `None`: it goes
/// alone. `pick`: see `cuda_spec_round`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_round_beside(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    next_pos: usize,
    all_ids: &[u32],
    pool: Option<&Pool>,
    is_stop: &dyn Fn(u32) -> bool,
    pick: &mut Option<SpecPick<'_>>,
) -> Option<Option<SpecRound>> {
    use crate::gpu_cuda::qwen4::talks::MOST;
    if !state.seat.as_ref()?.beside(no_drafts()) {
        return None;
    }
    let budget = state.draft_budget.min(MOST - 1);
    let mut drafts: Vec<u32> = Vec::new();
    if budget > 0
        && let Some(sc) = cuda_copy_cfg()
    {
        state.cuda_copy.account(all_ids);
        if state.cuda_copy.at.is_none() && sc.strong > 0 {
            let (m, j) = suffix_find(all_ids, sc.strong);
            if m >= sc.strong {
                state.cuda_copy.start(j + 1, 1);
            }
        }
        if state.cuda_copy.at.is_some() {
            let most = (1 + 2 * state.cuda_copy.run).min(sc.max).min(budget);
            drafts = state.cuda_copy.draft(all_ids, most);
        }
    }
    let shallow = state.mtp.as_ref().is_some_and(|h| h.shallow);
    let kmax = state.mtp.as_ref().map_or(0, |h| h.k.min(budget));
    let kmax = if kmax > 0 { state.cuda_draft.k(kmax, draft_keep(shallow), shallow) } else { 0 };
    let ask = state.top_ask.filter(|t| pick.is_some() && crate::gpu_cuda::qwen4::cuts_top(t, globals.lm_head.rows()));
    let rng = &mut state.draft_rng;
    let draw = (pick.is_some() && state.draft_draw > 1e-3)
        .then(|| crate::gpu_cuda::qwen4::DraftDraw { sharp: 1.0 / state.draft_draw, at: std::array::from_fn(|_| rng.next_f32()) });
    let step = talks::Step {
        draw,
        budget,
        pos: next_pos,
        anchor: all_ids[next_pos],
        drafts,
        kmax,
        recent: all_ids[all_ids.len().saturating_sub(256)..].to_vec(),
        tail: state.token_history[state.token_history.len().saturating_sub(cfg.ngram_size)..].to_vec(),
        ask,
        pen: state.top_pen.clone().filter(|_| ask.is_some()),
        whole: pick.is_some() && ask.is_none(),
    };
    let seat = state.seat.take()?;
    let said = seat.step(step, &talks::Model { globals, layers, cfg, head: state.mtp.as_ref(), pool });
    // (the seat is this conversation's whatever becomes of the round)
    let r = 'round: {
    match said {
        talks::Said::Alone => None,
        talks::Said::Failed(e) => {
            host_fallback_or_exit(&e);
            eprintln!("qwen4 cuda: {e}; the sequence continues on the host path");
            cuda_refused(globals, state);
            return Some(None);
        }
        talks::Said::Rows { row0, drafts, ids, drawn, head } => {
            let mut open = talks::Open(&seat, 0);
            let k = drafts.len();
            let (mut a, mut bonus) = (0, None);
            let mut logits: Vec<f32> = Vec::new();
            let row = |r: usize| -> Option<Vec<f32>> {
                seat.peek(|dev| {
                    let mut buf = Vec::new();
                    dev.window_row(row0 + r, &mut buf).map(<[f32]>::to_vec)
                })?
                .map_err(|e| eprintln!("{e}"))
                .ok()
            };
            if let Some(pick) = pick.as_mut() {
                let mut cand = Vec::new();
                loop {
                    let from = if a < k { drawn.get(a).map(|q| (&q[..], drafts[a])) } else { None };
                    let mut s = None;
                    if let Some((lmax, sum)) = seat.peek(|dev| dev.window_top(row0 + a, &mut cand)).flatten() {
                        s = pick(crate::sampler::Row::Top { cand: &mut cand, lmax, sum }, &drafts[..a], from);
                        if s.is_none() {
                            seat.peek(|dev| dev.top_short());
                        }
                    }
                    let s = match s {
                        Some(s) => s,
                        None => {
                            let Some(whole) = row(a) else { break 'round None };
                            pick(crate::sampler::Row::Whole(&whole), &drafts[..a], from).unwrap_or(ids[a])
                        }
                    };
                    if a == k || s != drafts[a] || is_stop(s) {
                        bonus = Some(s);
                        break;
                    }
                    a += 1;
                }
            } else {
                while a < k && ids[a] == drafts[a] && !is_stop(drafts[a]) {
                    a += 1;
                }
                if is_stop(ids[a]) {
                    // (a barred id: the sampler draws from the row)
                    let Some(whole) = row(a) else { break 'round None };
                    logits = whole;
                } else {
                    bonus = Some(ids[a]);
                }
            }
            open.1 = a + 1;
            drop(open);
            state.token_history.extend(std::iter::once(all_ids[next_pos]).chain(drafts[..a].iter().copied()));
            state.pos = next_pos + a + 1;
            if head && k > 0 {
                state.cuda_draft.note(k, a, shallow);
            }
            Some(Some(SpecRound { accepted: drafts[..a].to_vec(), logits, drafted: k, bonus }))
        }
    }
    };
    state.seat = Some(seat);
    r
}

/// One token of a plain decode beside other conversations, its row of logits in `logits` when `want`. `None`: it goes alone.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_token_beside(globals: &Globals, layers: &[Layer], cfg: &Cfg, state: &mut State, id: u32, pool: Option<&Pool>, logits: &mut Vec<f32>, want: bool) -> Option<bool> {
    if state.cuda_off || state.pos == 0 || state.token_history.len() != state.pos || !state.seat.as_ref()?.beside(false) {
        return None;
    }
    let tail = state.token_history[state.token_history.len().saturating_sub(cfg.ngram_size)..].to_vec();
    let step = talks::Step { pos: state.pos, anchor: id, drafts: Vec::new(), kmax: 0, draw: None, budget: 0, recent: Vec::new(), tail, ask: None, pen: None, whole: want };
    let seat = state.seat.take()?;
    let said = seat.step(step, &talks::Model { globals, layers, cfg, head: state.mtp.as_ref(), pool });
    let r = match said {
        talks::Said::Alone => None,
        talks::Said::Failed(e) => {
            host_fallback_or_exit(&e);
            eprintln!("qwen4 cuda: {e}; the sequence continues on the host path");
            cuda_refused(globals, state);
            return Some(false);
        }
        talks::Said::Rows { row0, .. } => {
            let mut open = talks::Open(&seat, 0);
            let got = !want
                || seat
                    .peek(|dev| {
                        let mut buf = Vec::new();
                        dev.window_row(row0, &mut buf).map(|r| {
                            logits.clear();
                            logits.extend_from_slice(r);
                        })
                    })
                    .is_some_and(|r| r.is_ok());
            if !want {
                logits.clear();
            }
            open.1 = usize::from(got);
            drop(open);
            if got {
                state.token_history.push(id);
                state.pos += 1;
            }
            got.then_some(true)
        }
    };
    state.seat = Some(seat);
    r
}

/// The stack's device on the CUDA card (`state.cuda`), made by the first call. Returns `false` when the CUDA
/// path is not this stack's: another backend is selected, the path was turned off, or the card refused the stack
/// (`state.cuda_off` then stays set). `cuda_forward` and `score_ids` both start here.
#[cfg(feature = "cuda")]
fn cuda_open(globals: &Globals, layers: &[Layer], cfg: &Cfg, state: &mut State, inv_freq: &[f32], pool: Option<&Pool>) -> bool {
    if state.cuda_off || !crate::gpu_cuda::selected() {
        return false;
    }
    // the wgpu device path never runs beside this one
    state.device_off = true;
    if !crate::gpu::enabled_here() || std::env::var("CMF_QWEN_DEVICE").as_deref() == Ok("0") {
        return false;
    }
    if !crate::gpu_cuda::enabled() {
        host_fallback_or_exit("the CUDA backend is not available");
        cuda_refused(globals, state);
        return false;
    }
    if state.cuda.is_none() {
        ple_lock(layers);
        // the file's MTP draft head (`CMF_QWEN_MTP=0` leaves it out); a looped stack that runs no draft round
        // (`loop_drafts`) leaves it out too, with its experts and its cache
        if state.mtp.is_none() && !state.mtp_tried {
            state.mtp_tried = true;
            if globals.looped.as_ref().is_none_or(loop_drafts)
                && (!flash_beside(layers) || behind_beside(layers) || race_on(layers))
                && let Some(model) = layers.first().and_then(|l| l.moe.experts.first()).and_then(|f| f.gate_proj.model_arc())
            {
                state.mtp = MtpHead::load(&model, model.arch());
            }
        }
        let fcs = state.mtp.as_ref().and_then(|h| {
            Some((t(&h.side, "model.mtp.fc_embedding.weight").ok()?, t(&h.side, "model.mtp.fc_hidden.weight").ok()?))
        });
        let parts = state.mtp.as_ref().zip(fcs.as_ref()).map(|(h, (fe, fh))| crate::gpu_cuda::qwen4::MtpParts {
            layer: &h.layer,
            mixer: &h.mixer,
            enorm: &h.enorm,
            hnorm: &h.hnorm,
            fc_e: fe,
            fc_h: fh,
        });
        // a card too small for the MTP head's experts beside the model runs without the head
        let flash = flash_parts(globals, layers, parts.is_some());
        let made = match crate::gpu_cuda::qwen4::Dev::new(globals, layers, cfg, inv_freq, prefill_chunk(), parts.as_ref(), flash.as_ref()) {
            Err(e) if parts.is_some() && e.contains("room for") => {
                eprintln!("qwen4 cuda: {e}; the MTP head stays off to make room");
                state.mtp = None;
                let flash = flash_parts(globals, layers, false);
                crate::gpu_cuda::qwen4::Dev::new(globals, layers, cfg, inv_freq, prefill_chunk(), None, flash.as_ref())
            }
            r => r,
        };
        match made {
            Ok(mut d) => {
                // the MTP head's experts stay in the arena
                if let Some(head) = state.mtp.as_ref() {
                    match d.warm_mtp(&head.layer) {
                        Ok(n) if n > 0 => {
                            if std::env::var_os("CMF_QWEN_PROF").is_some() {
                                eprintln!("qwen4 cuda: {n} experts of the MTP head resident");
                            }
                        }
                        Ok(_) => {}
                        Err(e) => {
                            eprintln!("qwen4 cuda: the MTP head's experts: {e}; it stays off");
                            d.mtp_off();
                        }
                    }
                }
                // `CMF_QWEN_PROFILE`: the experts earlier runs used most go in first
                let ne = layers.first().map_or(0, |l| l.moe.experts.len());
                let mpath = layers.first().and_then(|l| l.moe.experts.first()).and_then(|f| f.gate_proj.model_arc()).map(|m| m.path.clone());
                let profile = routing_profile(mpath.as_deref(), layers.len(), ne).map(|(pr, from)| {
                    eprintln!("qwen4 cuda: routing profile {from}");
                    pr
                });
                let ranked = profile.as_ref().map(|pr| pr.ranked()).unwrap_or_default();
                if layers.iter().any(|l| l.latent.is_some()) {
                    // a latent model's experts go to its bank, the hottest first by the routing profile when the
                    // card holds a part
                    let lp = profile.as_ref().map(|pr| pr.ranked());
                    let t0 = std::time::Instant::now();
                    match d.lat_fill(layers, lp.as_deref().unwrap_or(&[])) {
                        Ok(n) => eprintln!(
                            "qwen4 cuda: {n} of {} latent experts on the card{} in {:.1}s",
                            layers.len() * ne,
                            if lp.is_some() { " (hottest first by the routing profile)" } else { "" },
                            t0.elapsed().as_secs_f64()
                        ),
                        Err(e) => {
                            host_fallback_or_exit(&e);
                            eprintln!("qwen4 cuda: {e}; staying on the host path");
                            cuda_refused(globals, state);
                            return false;
                        }
                    }
                } else {
                    // before the prefill pins the experts' pages: a pinned page stays on its node
                    d.host_nodes(layers, &ranked, pool);
                    let t0 = std::time::Instant::now();
                    match d.prefill(layers, &ranked) {
                        Ok(n) => {
                            if let Some(pr) = profile.as_ref() {
                                eprintln!(
                                    "qwen4 cuda: arena prefilled with {n} of {} profiled experts ({} tokens of history) in {:.2}s",
                                    ranked.len(),
                                    pr.tokens,
                                    t0.elapsed().as_secs_f64()
                                );
                            } else if n > 0 {
                                eprintln!(
                                    "qwen4 cuda: arena prefilled with {n} experts (no profile; default layer-balanced fill) in {:.2}s",
                                    t0.elapsed().as_secs_f64()
                                );
                            }
                        }
                        Err(e) => eprintln!("qwen4 cuda: prefill: {e}"),
                    }
                    d.cpu_bench(layers);
                }
                let spill = d.has_unpinned_spill();
                if spill {
                    eprintln!("qwen4 cuda: the experts' file pages stay in the page cache (some are neither on a card nor pinned)");
                }
                // the table's rows are random reads: a fault takes its own page, not the device's read-ahead (8 MiB on
                // some hosts, which pushed the rest of the table out of the page cache)
                if let Some(model) = layers.iter().find_map(|l| l.ple.as_ref()?.shards.first()?.model_arc()) {
                    crate::expert_store::advise_random(&model, |n| n.contains("ngram_embedding.shard_"));
                }
                cache_trim(layers, &globals.embed, !spill, if spill { d.spill_bytes() } else { 0 });
                state.cuda = Some(d)
            }
            Err(e) => {
                host_fallback_or_exit(&e);
                eprintln!("qwen4 cuda: {e}; staying on the host path");
                cuda_refused(globals, state);
                return false;
            }
        }
    }
    true
}

/// The whole stack of `ids` at `position..` on the CUDA card
/// (`gpu_cuda::qwen4`). Returns `false` when that path is not available or
/// has refused: the caller then runs the tokens on the host path, which
/// replays the history into its own caches first.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_forward(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    position: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) -> bool {
    if let &[id] = ids
        && position == state.pos
        && let Some(r) = cuda_token_beside(globals, layers, cfg, state, id, pool, logits, want_logits)
    {
        return r;
    }
    // a prompt may be read beside another one while it waits for its turn
    if ids.len() > 1 && state.media.is_none() && !state.cuda_off && !cuda_check_on() && crate::gpu_cuda::selected() {
        if state.seat.is_none() && state.cuda.is_none() {
            state.seat = talks::sit(globals, layers);
        }
        if let Some(seat) = &state.seat
            && (position == 0 || position == state.pos && position == state.token_history.len())
        {
            seat.offer(if position == 0 { &[] } else { &state.token_history }, ids, position, want_logits, cfg);
        }
    }
    cuda_turn(globals, layers, state, |state| {
        let Some(read) = state.read.take() else {
            return cuda_forward_held(globals, layers, cfg, state, ids, position, inv_freq, pool, logits, want_logits);
        };
        if position == 0 {
            state.reset();
        }
        cuda_head(state, layers);
        state.token_history.extend_from_slice(ids);
        state.pos = position + ids.len();
        *logits = read;
        true
    })
}

/// `cuda_forward` with the card in hand (`cuda_turn`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_forward_held(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    position: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) -> bool {
    if ids.is_empty() || !cuda_open(globals, layers, cfg, state, inv_freq, pool) {
        return false;
    }
    cuda_head(state, layers);
    let Some(mut dev) = state.cuda.take() else {
        return false;
    };
    let check = cuda_check_on();
    dev.want_trace = check;
    let res = (|| -> Result<bool, String> {
        // A token at a position the sequence has passed: the caller stepped back (a scorer walking a trie of
        // continuations returns to a branch point). The tokens before `position` are still the sequence: they
        // are kept through the reset, and the branch below runs them again on the card, every pass's state set
        // of a looped stack included. They are put back before the device's own reset, with the state standing
        // at `position`: if the card fails here, the host path finds the same history and replays it itself.
        let kept = (position > 0 && position < state.pos && position <= state.token_history.len()).then(|| {
            let mut history = std::mem::take(&mut state.token_history);
            history.truncate(position);
            history
        });
        if position == 0 || state.pos != position {
            state.reset();
            if let Some(history) = kept {
                state.token_history = history;
                state.pos = position;
            }
            dev.reset()?;
        }
        if dev.pos != position {
            // the host path ran these positions (or the sequence does not
            // start at its beginning, which only the host path can serve)
            if state.token_history.len() != position {
                return Ok(false);
            }
            dev.reset()?;
            cuda_run(globals, layers, cfg, &mut dev, &[], &state.token_history, 0, pool, None, None, state.media.as_deref())?;
        }
        if let Some((card, talk)) = &state.place
            && state.media.is_none()
            && !check
            && talks::read_beside(
                card,
                *talk,
                &mut dev,
                &talks::Model { globals, layers, cfg, head: None, pool },
                &state.token_history,
                ids,
                position,
                want_logits,
                logits,
            )?
        {
            return Ok(true);
        }
        cuda_run(
            globals,
            layers,
            cfg,
            &mut dev,
            &state.token_history,
            ids,
            position,
            pool,
            if want_logits { Some(&mut *logits) } else { None },
            None,
            state.media.as_deref(),
        )?;
        Ok(true)
    })();
    match res {
        Ok(true) => {
            if check {
                cuda_check(globals, layers, cfg, state, &dev, ids, position, inv_freq, pool, want_logits);
            }
            state.token_history.extend_from_slice(ids);
            state.pos = position + ids.len();
            if !want_logits {
                logits.clear();
            }
            state.cuda = Some(dev);
            if want_logits && position == 0 && ids.len() >= 32 {
                cuda_prompt_done(layers, state);
            }
            true
        }
        Ok(false) => {
            state.cuda = Some(dev);
            false
        }
        Err(e) => {
            host_fallback_or_exit(&e);
            eprintln!("qwen4 cuda: {e}; the sequence continues on the host path");
            drop(dev);
            cuda_refused(globals, state);
            false
        }
    }
}

/// `score_ids` on the CUDA card: `None` when the card does not take the stack (`cuda_open`), or in the check
/// mode (`CMF_QWEN_CUDA_CHECK=1`), whose comparison with the host path belongs to the token-by-token forward.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_score(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    start: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
) -> Option<Result<(f64, usize), String>> {
    let n = ids.len().checked_sub(1).filter(|&n| n > 0)?;
    if cuda_check_on() || !cuda_open(globals, layers, cfg, state, inv_freq, pool) {
        return None;
    }
    let mut dev = state.cuda.take()?;
    dev.want_trace = false;
    let chunk = dev.chunk().max(1);
    let t0 = std::time::Instant::now();
    let mut sc = Scored {
        next: &ids[1..],
        start,
        nll: 0.0,
        cnt: 0,
        top1: 0,
        trace: std::env::var("CMF_PPL_TRACE").is_ok(),
        bad: false,
        lp: Vec::new(),
        arg: Vec::new(),
    };
    // A sequence of its own from position 0, as `cuda_forward` starts one: the host state and the card's cleared.
    // Then the tokens in the calls a card's prompt comes in (`prefill_call`: the device is in hand, and it walks
    // a looped stack's passes over a whole chunk), each with the tokens before it as its history and the host
    // state moved on after it, as `cuda_forward` does after a call that stood.
    state.reset();
    let call = prefill_call().max(1);
    let mut run = dev.reset();
    let mut pos = 0;
    while run.is_ok() && pos < n {
        let end = (pos + call).min(n);
        run = cuda_run(globals, layers, cfg, &mut dev, &state.token_history, &ids[pos..end], pos, pool, None, Some(&mut sc), None);
        if run.is_ok() {
            state.token_history.extend_from_slice(&ids[pos..end]);
            state.pos = end;
            pos = end;
        }
    }
    match run {
        Ok(()) => {
            state.cuda = Some(dev);
            let secs = t0.elapsed().as_secs_f64();
            tracing::info!(
                "qwen4 nll: {n} rows through the card in chunks of {chunk} in {secs:.1} s ({:.1} rows/s), {} scored on it, the next token the most likely one at {}",
                n as f64 / secs.max(1e-9),
                sc.cnt,
                sc.top1
            );
            Some(Ok((sc.nll, sc.cnt)))
        }
        // a row without a finite score: the card did its work and keeps its device; the host state goes back to
        // an empty sequence, so the next forward starts both over
        Err(e) if sc.bad => {
            state.cuda = Some(dev);
            state.reset();
            Some(Err(e))
        }
        Err(e) => {
            // the device's state is undefined after an error: it goes, and the path stays off as after any
            // refusal in the middle of a sequence; the part of the sum made so far is dropped with it
            host_fallback_or_exit(&e);
            drop(dev);
            cuda_refused(globals, state);
            state.reset();
            Some(Err(format!("{e}; the score stopped on the card after {} scored rows and is not continued on the host", sc.cnt)))
        }
    }
}

/// Check mode: run `ids` through the host path on its own state and compare
/// every stage of the last token with the device's trace.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_check(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    dev: &crate::gpu_cuda::qwen4::Dev,
    ids: &[u32],
    position: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    want_logits: bool,
) {
    if position == 0 || state.cuda_ref.is_none() {
        let mut r = Box::new(State::new(layers.len()));
        r.cuda_off = true;
        r.device_off = true;
        state.cuda_ref = Some(r);
    }
    let Some(host) = state.cuda_ref.as_mut() else {
        return;
    };
    if host.pos != position {
        eprintln!("qwen4 cuda check: the host reference is at {} and the chunk at {position}; not compared", host.pos);
        return;
    }
    let mut host_logits = Vec::new();
    let mut tap = Vec::new();
    // the reference turns the same image rows and positions (`forward_token` finds them in `host.media`)
    host.media = state.media.clone();
    for (i, &id) in ids.iter().enumerate() {
        let last = i + 1 == ids.len();
        if last {
            CUDA_TAP.with(|t| *t.borrow_mut() = Some(Vec::new()));
        }
        // exact float activations: the default int8-activation kernels differ
        // from any f32 path by more than the device does
        crate::qtensor::float_activations_scope(|| {
            crate::gpu::cpu_scope(|| {
                forward_token(
                    globals,
                    layers,
                    cfg,
                    host,
                    id,
                    position + i,
                    inv_freq,
                    pool,
                    &mut host_logits,
                    last && want_logits,
                );
            })
        });
        if last {
            tap = CUDA_TAP.with(|t| t.borrow_mut().take()).unwrap_or_default();
        }
    }
    // relative error of a stage: the largest difference over the host's largest value
    let rel = |a: &[f32], b: &[f32]| -> f32 {
        if a.len() != b.len() {
            return f32::INFINITY;
        }
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let diff = a.iter().zip(b).fold(0f32, |m, (x, y)| if (x - y).is_nan() { f32::INFINITY } else { m.max((x - y).abs()) });
        diff / scale
    };
    let at = position + ids.len() - 1;
    let mut worst = (0f32, "", 0usize);
    let mut lines: Vec<String> = Vec::new();
    let mut cur = usize::MAX;
    for (label, li, dv) in &dev.trace {
        let Some((_, _, hv)) = tap.iter().find(|(l, i, _)| l == label && i == li) else {
            continue;
        };
        let r = rel(hv, dv);
        if r > worst.0 || worst.1.is_empty() {
            worst = (r, label.as_ref(), *li);
        }
        if *label == "logits" {
            let arg = |v: &[f32]| v.iter().enumerate().fold((0usize, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0;
            let (ha, da) = (arg(hv), arg(dv));
            lines.push(format!(
                "qwen4 cuda check pos {at} logits: rel {r:.2e}, argmax host {ha} cuda {da} ({})",
                if ha == da { "same" } else { "DIFFERENT" }
            ));
            continue;
        }
        if *li != cur {
            cur = *li;
            lines.push(format!("qwen4 cuda check pos {at} L{li}:"));
        }
        if let Some(line) = lines.last_mut() {
            line.push_str(&format!(" {label} {r:.1e}"));
        }
    }
    if ids.len() > 1 || std::env::var_os("CMF_QWEN_CUDA_CHECK_ALL").is_some() {
        for l in &lines {
            eprintln!("{l}");
        }
    } else if let Some(l) = lines.iter().rev().find(|l| l.contains(" logits: ")) {
        eprintln!("{l}");
    }
    eprintln!(
        "qwen4 cuda check pos {at}: {} stages compared, worst {} at layer {} rel {:.2e}",
        dev.trace.len(),
        worst.1,
        worst.2,
        worst.0
    );
}

/// The teacher-forced score of `ids` on the CUDA card: the tokens `ids[..n - 1]` run from position 0 as a prompt
/// does (the calls of `prefill_call_for` and in them the chunks of the device's capacity, the same embedding and
/// n-gram rows, positions and committed state as `forward_tokens` gives a prompt; a looped stack walks its
/// passes, a row a chunk under the last-loop cache), and every position `p >= start` is scored on the card
/// against `ids[p + 1]`: a chunk brings back its rows' log-probabilities instead of a vocabulary of logits a
/// token. Returns the sum of `-ln p` (f64) and the count. Over several cards the chunks take the cards one
/// after another (the prompt pipeline of `Dev::forward_parts` brings back its last chunk's logits alone).
///
/// `None`: the card does not take this stack (a build without the `cuda` feature, another backend selected, the
/// CUDA path turned off for this state, the card refusing the stack when the device is made), or there is
/// nothing to score; nothing was scored and the caller scores its own way.
///
/// `Some(Err)`: the card failed on the way, or a scored row's log-probability was not finite (a NaN or infinite
/// logit, a token outside the vocabulary). The sum made so far is dropped, never continued on the host, and the
/// state is an empty sequence (position 0). After a failure of the card its device is gone and the CUDA path is
/// off for this state, as after a failed forward.
///
/// After `Some(Ok)` the state is what a prompt of `ids[..n - 1]` leaves: the sequence stands at position
/// `n - 1` on the card with those tokens as its history, and may be continued with `ids[n - 1]`.
#[allow(clippy::too_many_arguments)]
pub fn score_ids(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    start: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
) -> Option<Result<(f64, usize), String>> {
    loop_host_only(globals, state);
    #[cfg(feature = "cuda")]
    {
        cuda_turn(globals, layers, state, |state| cuda_score(globals, layers, cfg, state, ids, start, inv_freq, pool))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (layers, cfg, ids, start, inv_freq, pool);
        None
    }
}

/// The images of the next prompt (`qwen4_vision::prepare`), or none for a prompt of text.
pub fn set_media(state: &mut State, media: Option<std::sync::Arc<crate::qwen4_vision::Media>>) {
    state.media = media;
    state.media_lost = false;
}

/// Whether a prompt with images ran on a path without them (only the CUDA path has them): its answer is not the
/// model's.
pub fn media_lost(state: &State) -> bool {
    state.media_lost
}

/// The card is about to run the vision tower beside this stack: open the CUDA path and free `need` bytes on the
/// tower's card. Returns whether the tower's buffers should leave the card after it (the arena gave way to them,
/// or the card has little room left beside them). On wgpu/Metal the tower runs on the device and its buffers leave
/// afterward to preserve room for the model; without a GPU it runs on the host path (`false`).
#[allow(clippy::too_many_arguments)]
pub fn vision_room(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    need: u64,
) -> Result<bool, String> {
    #[cfg(feature = "cuda")]
    return cuda_turn(globals, layers, state, |state| {
        if !cuda_open(globals, layers, cfg, state, inv_freq, pool) {
            if !loop_on_cuda() && crate::gpu::enabled_here() && !state.device_off {
                return Ok(true);
            }
            if crate::gpu::enabled_here() && !state.device_off {
                return Err("Qwen4 images run on the CUDA path, wgpu/Metal, or the CPU (CMF_GPU=0)".into());
            }
            return Ok(false);
        }
        let ordinal = crate::gpu_cuda::ctx_ordinal().ok_or("Qwen4 images: no CUDA card for the vision tower")?;
        let Some(dev) = state.cuda.as_mut() else {
            return Ok(true);
        };
        // the tower stays on the card for the next picture when the card has room for it and a prompt beside it
        // (4 GiB over its own); it leaves when the arena gave way or the card is tight. `CMF_QWEN_VISION_KEEP`
        // 0/1 says so instead.
        let (gave, free) = dev.make_room(ordinal, need)?;
        Ok(match std::env::var("CMF_QWEN_VISION_KEEP").as_deref() {
            Ok("0") => true,
            Ok("1") => false,
            _ => gave > 0 || free < need + (4 << 30),
        })
    });
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (globals, layers, cfg, inv_freq, pool, need);
        Ok(crate::gpu::enabled_here() && !state.device_off)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn forward_tokens(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    pos0: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) {
    loop_host_only(globals, state);
    #[cfg(feature = "cuda")]
    if cuda_forward(globals, layers, cfg, state, ids, pos0, inv_freq, pool, logits, want_logits) {
        return;
    }
    // the images of the prompt: CUDA and wgpu/Metal sync their MRoPE tables before running layers
    let media = state.media.clone().filter(|m| m.covers(&state.token_history, ids, pos0));
    let _media = host_media(media);
    #[cfg(feature = "gpu")]
    if ids.len() > 1 && state.masked {
        state.masked = false;
        if let Some(d) = state.dev.as_mut() {
            d.set_masked(false);
        }
    }
    // a new prompt after a decode: the decode's routing is one row (`CMF_QWEN_ROUTE_ROWS`)
    #[cfg(feature = "gpu")]
    if ids.len() > 1 && state.row_gen {
        route_row("gen", &state.route_hist, state.route_tokens, &mut state.row_snap, &mut state.row_snap_tokens);
        state.row_gen = false;
        trace_mark(1);
        trace_flush();
    } else if ids.len() > 1 && pos0 == 0 {
        trace_mark(1);
    }
    forward_tokens_stream(globals, layers, cfg, state, ids, pos0, inv_freq, pool, logits, want_logits);
    // the prompt's last chunk: the arena gets the narrow bundle this request needs
    #[cfg(feature = "gpu")]
    if want_logits && ids.len() > 1 {
        prompt_done(layers, state);
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_tokens_stream(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    pos0: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) {
    if prompt_host(globals, layers, cfg, state, ids, pos0, inv_freq, pool, logits, want_logits) {
        return;
    }
    // A prompt chunk on a card that cannot hold every expert streams layer by layer:
    // the sequence's first frame builds (or resets) the device state the usual way, the
    // body streams, a last frame of at most TMAX tokens brings the logits.
    #[cfg(feature = "gpu")]
    {
        use crate::gpu_wgpu::qwen4 as q4;
        if stream_on() && !state.resident_all && !state.device_off && ids.len() > 3 * q4::TMAX {
            // the chunk's n-gram rows leave the disk while the first frame and layer 0 run
            let seen = pos0.min(state.token_history.len());
            ple_prefetch(layers, cfg, &state.token_history[..seen], ids);
            let head = if state.dev.is_none() || pos0 == 0 || state.pos != pos0 { q4::TMAX } else { 0 };
            if head > 0 {
                let mut lg = Vec::new();
                forward_tokens_split(globals, layers, cfg, state, &ids[..head], pos0, inv_freq, pool, &mut lg, false);
            }
            let tail = if want_logits { q4::TMAX } else { 0 };
            let (a, b) = (head, ids.len() - tail);
            if !state.resident_all
                && !state.device_off
                && b > a + q4::TMAX
                && forward_stream_device(globals, layers, cfg, state, &ids[a..b], pos0 + a, inv_freq, pool)
            {
                if tail > 0 {
                    forward_tokens_split(globals, layers, cfg, state, &ids[b..], pos0 + b, inv_freq, pool, logits, want_logits);
                } else {
                    logits.clear();
                }
                return;
            }
            forward_tokens_split(globals, layers, cfg, state, &ids[head..], pos0 + head, inv_freq, pool, logits, want_logits);
            return;
        }
    }
    forward_tokens_split(globals, layers, cfg, state, ids, pos0, inv_freq, pool, logits, want_logits)
}

#[allow(clippy::too_many_arguments)]
fn forward_tokens_split(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    pos0: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) {
    // Frames take TMAX tokens, or TROWS on a resident cut model (no cold pass);
    // a chunk asking for logits ends on a frame of at most TMAX tokens, so the
    // head runs over a small frame.
    #[cfg(feature = "gpu")]
    {
        use crate::gpu_wgpu::qwen4 as q4;
        // a cut stack's first prompt: one small frame builds the runs on their cards, the rest follows below
        if state.split_cards.len() > 1 && !state.resident_all && !state.device_off && ids.len() > q4::TMAX + q4::TROWS {
            let mut lg = Vec::new();
            forward_tokens_split(globals, layers, cfg, state, &ids[..q4::TMAX], pos0, inv_freq, pool, &mut lg, false);
            forward_tokens_split(globals, layers, cfg, state, &ids[q4::TMAX..], pos0 + q4::TMAX, inv_freq, pool, logits, want_logits);
            return;
        }
        // a stack cut over several cards, built and resident: the prompt's frames go through the cards as a
        // pipeline (`forward_cards`)
        if state.split_cards.len() > 1
            && !state.split.is_empty()
            && state.resident_all
            && !state.device_off
            && !state.verify_window
            && ids.len() > q4::TROWS
        {
            let mut chunks = Vec::new();
            let mut at = 0usize;
            while at < ids.len() {
                let rem = ids.len() - at;
                let n = if want_logits && rem > q4::TMAX {
                    (rem - q4::TMAX).min(q4::TROWS)
                } else {
                    rem.min(if want_logits { q4::TMAX } else { q4::TROWS })
                };
                chunks.push((at, n));
                at += n;
            }
            if forward_cards(globals, layers, cfg, state, ids, &chunks, pos0, inv_freq, pool, logits, want_logits) {
                return;
            }
        }
    }
    #[cfg(feature = "gpu")]
    {
        use crate::gpu_wgpu::qwen4 as q4;
        let big = state.resident_all && !state.device_off;
        let cap = if big { q4::TROWS } else { q4::TMAX };
        if ids.len() > q4::TMAX && (ids.len() > cap || want_logits) {
            let mut at = 0usize;
            while at < ids.len() {
                let rem = ids.len() - at;
                let big = state.resident_all && !state.device_off;
                let n = if !big {
                    rem.min(q4::TMAX)
                } else if want_logits && rem > q4::TMAX {
                    (rem - q4::TMAX).min(q4::TROWS)
                } else {
                    rem.min(if want_logits { q4::TMAX } else { q4::TROWS })
                };
                let last = at + n == ids.len();
                let mut lg = Vec::new();
                forward_tokens_split(
                    globals,
                    layers,
                    cfg,
                    state,
                    &ids[at..at + n],
                    pos0 + at,
                    inv_freq,
                    pool,
                    &mut lg,
                    want_logits && last,
                );
                if last {
                    *logits = lg;
                }
                at += n;
            }
            if want_logits && std::env::var("CMF_QWEN_TOPLOG").as_deref() == Ok("1") {
                top_log(logits, globals.lm_head.rows());
            }
            return;
        }
    }
    #[cfg(feature = "gpu")]
    if !ids.is_empty()
        && (ids.len() <= crate::gpu_wgpu::qwen4::TMAX
            || (state.resident_all && !want_logits && ids.len() <= crate::gpu_wgpu::qwen4::TROWS))
        && forward_tokens_device(
            globals,
            layers,
            cfg,
            state,
            ids,
            pos0,
            inv_freq,
            pool,
            logits,
            want_logits,
        )
    {
        return;
    }
    for (i, &id) in ids.iter().enumerate() {
        let last = i + 1 == ids.len();
        let mut lg = Vec::new();
        forward_token(
            globals,
            layers,
            cfg,
            state,
            id,
            pos0 + i,
            inv_freq,
            pool,
            &mut lg,
            want_logits && last,
        );
        if last {
            *logits = lg;
        }
    }
}

/// A prompt chunk on the host, layer by layer and the layer's matrices over the whole chunk. A layer reads only
/// what the layer below left for each token and what it kept itself of the tokens before, so the order changes
/// nothing; in a file larger than the RAM it is what a prompt costs: every layer's weights, and the experts the
/// chunk's tokens share, come off the disk once a chunk and not once a token. False = not this run's to take (a
/// device, a looped stack, a latent one, a tap or a trace that follows single tokens); nothing was changed.
#[allow(clippy::too_many_arguments)]
fn prompt_host(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    pos0: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) -> bool {
    if ids.len() < 2
        || host_chunk() < 2
        || globals.looped.is_some()
        || layers.iter().any(|l| l.latent.is_some())
        || crate::gpu::enabled_here()
        || (pos0 > 0 && (state.pos != pos0 || state.host_pos != pos0))
        || tap_layer().is_some()
        || ["CMF_QWEN_TRACE", "CMF_QWEN_DUMP", "CMF_MOE_TRACE"].iter().any(|v| std::env::var_os(v).is_some())
    {
        return false;
    }
    let t0 = std::time::Instant::now();
    let mut times = StepTimes::default();
    if pos0 == 0 {
        state.reset();
        host_spin(pool);
    }
    let seen = state.token_history.len();
    ple_ahead(layers, cfg, &state.token_history, ids);
    let (b, n) = (ids.len(), cfg.hc * cfg.hidden);
    // the hyper state of every token, one after another
    let mut hypers = vec![0.0f32; b * n];
    for (t, (&id, h)) in ids.iter().zip(hypers.chunks_mut(n)).enumerate() {
        if (id as usize) < globals.embed.rows() {
            let (first, rest) = h.split_at_mut(cfg.hidden);
            globals.embed.row_f32(id as usize, first);
            host_media_row(pos0 + t, first);
            rest.chunks_mut(cfg.hidden).for_each(|c| c.copy_from_slice(first));
        }
    }
    let inject_all = |hypers: &mut [f32], block: &[f32], w: &[f32]| {
        for ((h, x), w) in hypers.chunks_mut(n).zip(block.chunks(cfg.hidden)).zip(w.chunks(cfg.hc)) {
            inject(h, x, w, cfg);
        }
    };
    for (li, layer) in layers.iter().enumerate() {
        crate::gpu::set_layer(li as i64);
        let st = &mut state.layers[li];
        if let Some(ple) = &layer.ple
            && std::env::var_os("CMF_QWEN_NO_PLE").is_none()
        {
            let t0 = std::time::Instant::now();
            for (t, (&id, h)) in ids.iter().zip(hypers.chunks_mut(n)).enumerate() {
                // the n-gram heads read the tokens before this one
                state.token_history.truncate(seen);
                state.token_history.extend_from_slice(&ids[..t]);
                let side = ple_forward(h, id, &state.token_history, ple, cfg, st, pool);
                h.iter_mut().zip(side).for_each(|(h, s)| *h += s);
            }
            times.ple += t0.elapsed();
        }
        let t0 = std::time::Instant::now();
        if li == 0 {
            times.read += layer.ask(layer.dense());
        }
        let (mixed, w) = hc_mix_batch(&layer.attn_hc, &hypers, b, cfg, pool);
        times.attn_hc += t0.elapsed();
        let t0 = std::time::Instant::now();
        let block = match &layer.mixer {
            Mixer::Gdn(w) => gdn_forward_batch(&mixed, b, w, &cfg.gdn, &mut st.gdn, pool),
            Mixer::Qsa(w) => qsa_forward_batch(&mixed, b, w, cfg, &mut st.qsa, pos0, inv_freq, pool),
        };
        times.mixer += t0.elapsed();
        inject_all(&mut hypers, &block, &w);
        let t0 = std::time::Instant::now();
        let (mixed, w) = hc_mix_batch(&layer.mlp_hc, &hypers, b, cfg, pool);
        times.mlp_hc += t0.elapsed();
        let t0 = std::time::Instant::now();
        let block = moe_ffn_batch_after(&layer.moe, &mixed, b, cfg.hidden, pool, None, |picked| {
            times.read += layer.ask(crate::moe_read::experts(&layer.moe, picked));
            // and behind them what the next layer starts with
            if let Some(next) = layers.get(li + 1) {
                times.read += next.ask(next.dense());
            }
        });
        times.moe += t0.elapsed();
        inject_all(&mut hypers, &block, &w);
    }
    crate::gpu::set_layer(-1);
    state.hyper.clear();
    state.hyper.extend_from_slice(&hypers[(b - 1) * n..]);
    host_logits(globals, layers.len(), cfg, state, pos0 + b - 1, pool, logits, want_logits);
    state.token_history.truncate(seen);
    state.token_history.extend_from_slice(ids);
    state.pos = pos0 + b;
    state.host_pos = state.pos;
    if std::env::var_os("CMF_QWEN_PROF").is_some() {
        eprintln!("qwen-prof prompt of {b} at {pos0} total={:.3}s {times}", t0.elapsed().as_secs_f64());
    }
    true
}

/// Qwen4Exp publishes hundreds of short HC/router/q8 jobs per token.
/// On the 20-worker 4090 pod, letting workers park between them costs
/// 3.5 tok/s; 200k bounded spins sustains 7.8-7.9. Scale with the real
/// pool and cap it. ARM keeps the established 4k default (200k was a
/// measured regression on Apple silicon); an explicit env always wins.
fn host_spin(_pool: Option<&Pool>) {
    #[cfg(target_arch = "x86_64")]
    if std::env::var_os("CMF_POOL_SPIN").is_none()
        && let Some(workers) = _pool
    {
        workers.set_spin_budget((workers.n_workers() * 10_000).clamp(30_000, 200_000));
    }
}

/// The last token's row of the vocabulary, or an empty one when nobody asks for it.
#[allow(clippy::too_many_arguments)]
fn host_logits(globals: &Globals, depth: usize, cfg: &Cfg, state: &State, position: usize, pool: Option<&Pool>, logits: &mut Vec<f32>, want: bool) {
    logits.clear();
    if want {
        let (hidden, _) = hc_mix(&globals.head_hc, &state.hyper, cfg, pool);
        observe("head_in", depth, position, &hidden);
        logits.resize(globals.lm_head.rows(), 0.0);
        globals.lm_head.matvec(&hidden, logits, pool);
        observe("logits", depth, position, logits);
    }
}

/// GPTQ calibration capture: `ids` from position 0 through the device
/// frames, with the MoE input rows and router logits of layers `lo..hi`
/// copied out after routing. Returns per layer `[ids.len()][hidden + n_experts]`.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
pub fn capture_window(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    lo: usize,
    hi: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
) -> Result<Vec<Vec<f32>>, String> {
    use crate::gpu_wgpu::qwen4 as q4;
    // The capture reads one row a token from a layer's device frame, and a looped stack's core layers see T MoE
    // inputs a token (one a pass, on the unrolled frames or on the host path): it has no place for them.
    if let Some(a) = &globals.looped {
        return Err(format!(
            "the calibration capture takes one MoE input a token from a layer, and a core layer of a looped stack (T={}) sees one a pass; capture with {}=1",
            a.passes(),
            crate::qwen4_loop::ENV_LOOPS
        ));
    }
    let first = layers.first().ok_or("no layers")?;
    let hidden = first.moe.experts.first().ok_or("no experts")?.gate_proj.cols();
    let ne = first.moe.experts.len();
    let hi = hi.min(layers.len());
    if lo >= hi || !q4::capture_begin(lo, hi, hidden, ne) {
        return Err("capture unavailable".into());
    }
    let mut out = vec![Vec::with_capacity(ids.len() * (hidden + ne)); hi - lo];
    let chunk = prefill_chunk();
    let mut pos = 0;
    let res = (|| {
        while pos < ids.len() {
            let end = (pos + chunk).min(ids.len());
            let mut lg = Vec::new();
            forward_tokens(globals, layers, cfg, state, &ids[pos..end], pos, inv_freq, pool, &mut lg, false);
            let (rows, written) = q4::capture_read(end - pos).ok_or("capture readback")?;
            if written < hi - lo {
                return Err(format!("the device path ran {written} of {} captured layer frames (host fallback?)", hi - lo));
            }
            for (k, r) in rows.into_iter().enumerate() {
                out[k].extend(r);
            }
            pos = end;
        }
        Ok(())
    })();
    q4::capture_end();
    res.map(|_| out)
}

/// Directory triples (gate, up, down tensor indices) of layer `li`'s routed
/// experts, and of its shared expert when it has one.
pub fn expert_dirs(layers: &[Layer], li: usize) -> Option<(Vec<(usize, usize, usize)>, Option<(usize, usize, usize)>)> {
    let l = layers.get(li)?;
    Some((l.expert_ids.clone(), l.shared_ids))
}

/// A run of layers of a stack cut over several wgpu cards: its card, the layers, and a state of its own (the
/// device buffers, K/V and recurrent state of these layers live on that card).
#[cfg(feature = "gpu")]
struct SplitSeg {
    card: usize,
    lo: usize,
    hi: usize,
    state: Box<State>,
}

/// Cut the stack over the wgpu cards `cards` (`--gpus N`): even runs of layers in order, each on its card; the
/// token's hidden rows pass from card to card through the host. Fewer than two cards: one card. A sequence
/// starts over. Latent experts (Edge0) only: the cut of a full-width stack has not been run.
#[cfg(feature = "gpu")]
pub(crate) fn set_cards(layers: &[Layer], state: &mut State, cards: &[usize]) -> Result<(), String> {
    if cards.len() > 1 {
        if !layers.iter().all(|l| l.latent.is_some()) {
            return Err("the Fast Code stack is cut over several wgpu cards for latent-expert files (Edge0) only; use CMF_GPU=cuda".into());
        }
        if cards.len() > layers.len() {
            return Err(format!("{} cards for {} layers", cards.len(), layers.len()));
        }
    }
    let want: &[usize] = if cards.len() > 1 { cards } else { &[] };
    if state.split_cards != want {
        state.reset();
        state.split_cards = want.to_vec();
        state.split.clear();
        state.span = None;
        state.dev = None;
        state.gpu_pool = None;
        state.mtp = None;
        state.mtp_tried = false;
        state.resident_all = false;
        state.device_off = false;
    }
    Ok(())
}

/// The runs of a cut stack, made at its first forward: the ones before the last get states of their own, the
/// last stays in `state` (with the head and the draft head).
#[cfg(feature = "gpu")]
fn make_split(state: &mut State, n_layers: usize) {
    let n = state.split_cards.len().min(n_layers);
    let cut: Vec<usize> = (0..=n).map(|i| i * n_layers / n).collect();
    state.split = (0..n - 1)
        .map(|i| {
            let mut s = State::new(cut[i + 1] - cut[i]);
            // the draft head belongs to the last run
            s.mtp_tried = true;
            s.span = Some((cut[i], cut[i + 1]));
            s.hyper_out = true;
            SplitSeg { card: state.split_cards[i], lo: cut[i], hi: cut[i + 1], state: Box::new(s) }
        })
        .collect();
    state.span = Some((cut[n - 1], n_layers));
    eprintln!(
        "qwen4-device: {} layers over {} cards {:?}, cut at {:?}; the hidden rows pass through the host",
        n_layers,
        n,
        &state.split_cards[..n],
        &cut[1..n]
    );
}

/// The skeleton tensors a run of a cut stack keeps on its card: its layers' own, and the model-wide ones on
/// the last card.
#[cfg(feature = "gpu")]
fn span_skeleton(model: &cortiq_core::CmfModel, idxs: &[usize], span: (usize, usize), last: bool) -> Vec<usize> {
    let layer_of = |name: &str| -> Option<usize> {
        let at = name.find("layers.")?;
        name[at + 7..].split('.').next()?.parse().ok()
    };
    idxs.iter()
        .copied()
        .filter(|&i| {
            model.tensors.get(i).is_some_and(|t| match layer_of(&t.name) {
                Some(l) => (span.0..span.1).contains(&l),
                None => last,
            })
        })
        .collect()
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn forward_token_device(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    token_id: u32,
    position: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) -> bool {
    forward_tokens_device(
        globals,
        layers,
        cfg,
        state,
        &[token_id],
        position,
        inv_freq,
        pool,
        logits,
        want_logits,
    )
}

/// The device forward of `ids`: on one card, or run by run over the cards of a cut stack (`forward_cards`).
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn forward_tokens_device(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    pos0: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) -> bool {
    if state.split_cards.len() < 2 {
        return forward_tokens_card(globals, layers, cfg, state, ids, pos0, inv_freq, pool, logits, want_logits);
    }
    forward_cards(globals, layers, cfg, state, ids, &[(0, ids.len())], pos0, inv_freq, pool, logits, want_logits)
}

/// One run's borrows handed to its card's thread for a call of `forward_cards`.
#[cfg(feature = "gpu")]
struct RunRefs<'a> {
    globals: &'a Globals,
    layers: &'a [Layer],
    state: &'a mut State,
}
// SAFETY: a run's thread has its own `State` and its own layers (the slices are disjoint) for the length of the
// call, and the calling thread joins it before the borrows end; of `Globals` the runs before the last read only
// plain index lists, the embedding table the first alone, the head the last alone.
#[cfg(feature = "gpu")]
unsafe impl Send for RunRefs<'_> {}

/// The chunks `(offset, rows)` of `ids` through the cards of a cut stack, in order: every run before the last on
/// a thread of its own, the last on this one. A run hands a chunk's hidden rows to the next and goes on with the
/// next chunk, so the cards of a long prompt work at once, each on a chunk of its own; within one chunk (a
/// decode step, a verify window) a run's commands are encoded while the card before computes. Only the last
/// chunk of the last run gives `logits`.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn forward_cards(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    chunks: &[(usize, usize)],
    pos0: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) -> bool {
    if state.device_off {
        return false;
    }
    if state.split.is_empty() {
        make_split(state, layers.len());
    }
    let mut segs = std::mem::take(&mut state.split);
    let (last_lo, last_card) = (segs.last().map_or(0, |s| s.hi), state.split_cards[segs.len()]);
    let verify = state.verify_window;
    let ok = std::thread::scope(|sc| {
        let mut feed: Option<std::sync::mpsc::Receiver<Vec<f32>>> = None;
        let mut hs = Vec::with_capacity(segs.len());
        for seg in segs.iter_mut() {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(1);
            let from = feed.replace(rx);
            let (card, lo, hi) = (seg.card, seg.lo, seg.hi);
            let run = RunRefs { globals, layers: &layers[lo..hi], state: &mut seg.state };
            hs.push(sc.spawn(move || {
                let run = run;
                let RunRefs { globals, layers, state: s } = run;
                s.verify_window = verify;
                s.hyper_feed = from;
                s.hyper_got = None;
                let ok = crate::gpu::with_device(card, || {
                    chunks.iter().all(|&(at, len)| {
                        let mut none = Vec::new();
                        forward_tokens_card(globals, layers, cfg, s, &ids[at..at + len], pos0 + at, inv_freq, None, &mut none, false)
                            && s.hyper_got.take().is_some_and(|rows| tx.send(rows).is_ok())
                    })
                });
                // a run that stops lets its neighbours stop too: its channels close
                s.hyper_feed = None;
                ok
            }));
        }
        state.hyper_feed = feed;
        let mut ok = crate::gpu::with_device(last_card, || {
            chunks.iter().enumerate().all(|(j, &(at, len))| {
                let head = want_logits && j + 1 == chunks.len();
                forward_tokens_card(globals, &layers[last_lo..], cfg, state, &ids[at..at + len], pos0 + at, inv_freq, pool, logits, head)
            })
        });
        state.hyper_feed = None;
        for h in hs {
            ok &= h.join().unwrap_or(false);
        }
        ok
    });
    state.split = segs;
    if !ok {
        // the runs have moved on unevenly: the sequence cannot continue on the cards
        host_fallback_or_exit("a run of the cut stack refused a frame");
        state.device_off = true;
        state.split.clear();
    }
    ok
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn forward_tokens_card(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    pos0: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) -> bool {
    use crate::gpu_wgpu::qwen4 as q4;
    let ntok = ids.len();
    // a copy frame: a decode forward past TMAX tokens, with or without logits (no far
    // field: its spec stash holds a window)
    let frame_ok = state.copy_frame
        && (state.resident_all || state.masked)
        && state.dev.as_ref().is_some_and(|d| d.o1.is_none());
    let cap = if (state.resident_all && !want_logits) || frame_ok { q4::TROWS } else { q4::TMAX };
    if ntok == 0 || ntok > cap {
        return false;
    }
    let position = pos0;
    let token_id = ids[0];
    if state.device_off
        || std::env::var("CMF_QWEN_DEVICE").as_deref() == Ok("0")
        || !crate::gpu::enabled_here()
    {
        return false;
    }
    fn off(state: &mut State, why: &str) -> bool {
        if !state.device_off {
            host_fallback_or_exit(why);
            tracing::warn!("qwen4 device path off: {why}");
            if std::env::var_os("CMF_QWEN_PROF").is_some() {
                eprintln!("qwen4-device: off ({why})");
            }
        }
        state.device_off = true;
        false
    }
    if !q4::available() {
        return off(state, "kernels or the global expert arena unavailable");
    }
    let Some(first) = layers.first() else {
        return off(state, "no layers");
    };
    let Some(e0) = first.moe.experts.first() else {
        return off(state, "no experts");
    };
    let Some(model) = e0.gate_proj.model_arc() else {
        return off(state, "experts are not mmap-backed");
    };
    // latent layers (Edge0) run their own MoE stage beside an arena that serves nothing
    let latent = first.latent.is_some();
    if latent && !layers.iter().all(|l| l.latent.is_some()) {
        return off(state, "latent and full-width layers mixed");
    }
    let gu_q2 = !latent && e0.gate_proj.model_dtype() == Some(TensorDtype::Q2TiledP);
    if !latent && !gu_q2 && e0.gate_proj.model_dtype() != Some(TensorDtype::Q4TiledP) {
        return off(state, "expert gate/up are neither q2tp nor q4tp");
    }
    if first.moe.router_sigmoid
        || !first.moe.norm_topk_prob
        || first.moe.route_tau.is_some()
        || first.moe.mask.is_some()
        || (first.moe.routed_scaling - 1.0).abs() > 1e-9
    {
        return off(state, "non-Qwen routing settings");
    }
    let g = device_geom(cfg, &first.moe, gu_q2);
    let prof = std::env::var_os("CMF_QWEN_PROF").is_some();
    let check = std::env::var("CMF_QWEN_DEVICE_CHECK").as_deref() == Ok("1");
    let t_token = std::time::Instant::now();
    // A looped stack (`qwen4_loop`) goes over the card unrolled: one device slot for every visit of a layer in
    // the token's walk (the layers before the core, the core once a pass, the layers after it), each with its
    // own recurrent state, caches, snapshots and cached launches. A frame index below is a slot; `slots` gives
    // the stack layer it runs (weights, experts, n-gram rows, routing) and what the loop does to the hyper
    // state in front of it (`q4::encode_loop_hook`, on the card). None: a stock stack, a frame a layer.
    let looped = globals.looped.as_ref();
    if let Some(a) = looped {
        // what the unrolled stack does not carry runs on the host path, which walks the passes too
        let why = if a.kv() != KvPolicy::PerLoop {
            Some("a looped stack under the last-loop cache")
        } else if latent {
            Some("a looped stack with latent experts")
        } else if state.span.is_some() || state.hyper_out || state.hyper_feed.is_some() || state.split_cards.len() > 1 {
            Some("a looped stack cut over several cards")
        } else {
            None
        };
        if let Some(why) = why {
            loop_left_card();
            return off(state, why);
        }
    }
    let slots: Option<Vec<crate::qwen4_loop::DevSlot>> = looped.map(|a| a.device_slots(layers.len()));
    let slots = slots.as_deref();
    // the stack layer frame `f` runs
    let phys = |f: usize| slots.map_or(f, |s| s[f].phys);
    let kind = |l: &Layer| (matches!(l.mixer, Mixer::Gdn(_)), l.ple.is_some());
    // every device slot's kind (GDN or attention, with a PLE history or without), in slot order
    let slot_kinds = || -> Vec<(bool, bool)> {
        match slots {
            Some(s) => s.iter().map(|x| kind(&layers[x.phys])).collect(),
            None => layers.iter().map(kind).collect(),
        }
    };

    // ── first use: device state, resident skeleton, the expert arena ──
    if state.dev.is_none() {
        if layers.iter().any(|l| l.idx.is_none()) || globals.lm_head_idx.is_none() {
            return off(state, "skeleton tensors missing from the directory");
        }
        let kinds = slot_kinds();
        let Some(mut dev) = q4::Dev::new(model.uid(), &g, &kinds) else {
            return off(state, "device state allocation refused");
        };
        if let (Some(a), Some(s)) = (looped, slots)
            && !dev.set_loop(&g, a, s)
        {
            loop_left_card();
            return off(state, "the loop's kernels or its device rows refused");
        }
        let skel_idxs = match state.span {
            Some(span) => span_skeleton(&model, &globals.skeleton_idxs, span, !state.hyper_out),
            None => globals.skeleton_idxs.clone(),
        };
        if latent {
            let t0 = std::time::Instant::now();
            // The card takes the layers' expert banks its budget has room for beside the skeleton, the draft head
            // and the working memory; the banks of the other layers stay in host-visible system memory and the
            // kernels read them over the bus (`CMF_QWEN_LAT_VRAM_LAYERS=<n>` fixes how many go to the card).
            let bank = layers.iter().find_map(|l| q4::lat::LatDev::bank_bytes(l.latent.as_ref()?, &l.moe)).unwrap_or(0);
            let skel: u64 = skel_idxs.iter().filter_map(|&i| model.tensors.get(i)).map(|t| t.nbytes).sum();
            let room = crate::gpu_wgpu::device_vram_budget().saturating_sub(skel + (3u64 << 30));
            let on_card = std::env::var("CMF_QWEN_LAT_VRAM_LAYERS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(if bank == 0 { usize::MAX } else { (room / bank) as usize });
            let mut lats = Vec::with_capacity(layers.len());
            let mut placed = 0usize;
            // a bank the card refused moves its layer and every later one to system memory
            let mut card_full = false;
            for l in layers {
                let Some(lt) = l.latent.as_ref() else {
                    lats.push(None);
                    continue;
                };
                let on_host = card_full || placed >= on_card;
                placed += 1;
                let d = match q4::lat::LatDev::new(&model, lt, &l.moe, cfg.hidden, on_host) {
                    None if !on_host => {
                        card_full = true;
                        tracing::warn!("qwen4 device: the card refused layer {}'s latent experts; it and the later layers go to system memory", placed - 1);
                        q4::lat::LatDev::new(&model, lt, &l.moe, cfg.hidden, true)
                    }
                    d => d,
                };
                match d {
                    Some(d) => lats.push(Some(d)),
                    None if on_host || card_full => return off(state, "latent experts do not fit the card and system memory cannot hold them for it"),
                    None => return off(state, "latent experts do not load"),
                }
            }
            let held: u64 = lats.iter().flatten().map(|d| d.bytes()).sum();
            let hosted: u64 = lats.iter().flatten().map(|d| d.host_bytes()).sum();
            tracing::info!(
                "qwen4 device: latent experts resident ({} MB on the card, {} MB in system memory) in {:.2}s",
                held >> 20,
                hosted >> 20,
                t0.elapsed().as_secs_f64()
            );
            if prof || hosted > 0 {
                eprintln!(
                    "qwen4-device: latent experts: {} MB on the card, {} MB in system memory (read over the bus), in {:.2}s",
                    held >> 20,
                    hosted >> 20,
                    t0.elapsed().as_secs_f64()
                );
            }
            dev.lat = lats;
        }
        // The attention layers' far field: the file's turbo header or `CMF_QWEN_O1`. Under a loop it is not
        // armed: its state and query traces are kept by stack layer, and a core layer has one cache a pass here.
        // The layers then attend exactly, as the looped host path does.
        if looped.is_some() {
            if crate::qwen4_o1::Qwen4O1::from_model(&model).is_some() {
                static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("qwen4 loop: the attention far field (O(1)) is not armed under the loop on the wgpu card; the attention layers stay exact");
                }
            }
        } else if let Some(o1) = crate::qwen4_o1::Qwen4O1::from_model(&model) {
            match o1.check(g.head_dim) {
                Ok(()) => {
                    let (m, w, sink, seal) = (o1.o1.m, o1.o1.w, o1.o1.sink, o1.o1.seal);
                    let exact = o1.exact.as_ref().map_or(0, |x| x.budget);
                    if dev.set_o1(&g, o1) {
                        tracing::info!("qwen4 O(1): {m} landmarks, window {w}, {sink} sinks, {exact} exact rows, seal at {seal}");
                    }
                }
                Err(e) => tracing::warn!("{e}; the attention layers stay exact"),
            }
        }
        // The experts' hot neurons (`hot-bake --experts`): one q8_2f tube per routed
        // expert, resident on the card beside the skeleton.
        let tubes: Vec<Vec<Option<(usize, usize, usize)>>> = layers
            .iter()
            .map(|l| {
                l.moe
                    .experts
                    .iter()
                    .map(|e| match e.segs.as_slice() {
                        [s] => Some((s.gate.model_idx()?, s.up.model_idx()?, s.down.model_idx()?)),
                        _ => None,
                    })
                    .collect()
            })
            .collect();
        if layers.iter().any(|l| l.moe.experts.iter().any(|e| e.segs.len() > 1)) {
            return off(state, "an expert with more than one tube");
        }
        // The shared expert's tube (`hot-bake --shared-q8`: the whole expert at eight bits).
        let shared: Vec<Option<(usize, usize, usize)>> = layers
            .iter()
            .map(|l| match l.moe.shared.as_ref().map(|(se, _)| se.segs.as_slice()) {
                Some([s]) => Some((s.gate.model_idx()?, s.up.model_idx()?, s.down.model_idx()?)),
                _ => None,
            })
            .collect();
        if layers.iter().any(|l| l.moe.shared.as_ref().is_some_and(|(se, _)| se.segs.len() > 1)) {
            return off(state, "a shared expert with more than one tube");
        }
        let t0 = std::time::Instant::now();
        let Some(bytes) = q4::prewarm(&model, &skel_idxs) else {
            return off(state, "skeleton does not fit the VRAM budget");
        };
        tracing::info!(
            "qwen4 device: {} skeleton tensors resident ({} MB) in {:.2}s",
            skel_idxs.len(),
            bytes >> 20,
            t0.elapsed().as_secs_f64()
        );
        // The tubes after the skeleton, so the budget check sees what is up.
        if tubes.iter().flatten().any(Option::is_some) || shared.iter().any(Option::is_some) {
            if !dev.set_tubes(&model, &g, &tubes, &shared) {
                return off(state, "expert tubes do not load or do not fit the VRAM budget");
            }
            tracing::info!("qwen4 tubes: {} MB of expert tubes resident", dev.tube_bytes() >> 20);
        }
        if prof {
            eprintln!(
                "qwen4-device: skeleton {} MB resident in {:.2}s",
                bytes >> 20,
                t0.elapsed().as_secs_f64()
            );
        }
        state.dev = Some(dev);
        // the winners of the token before, per device slot: a pass admits what its own pass routed to
        state.picks_prev = vec![Vec::new(); kinds.len()];
    }
    if state.gpu_pool.is_none() {
        // The draft head's skeleton and its 512-expert bank come first, so
        // the main arena is sized from what is left. A looped stack that runs no draft round
        // (`loop_drafts`) leaves the head in the file. When a DFlash 2 sidecar lies beside the
        // model (single card, non-looped), load it instead of `.mtp.cmf`.
        if state.mtp.is_none() && !state.mtp_tried {
            state.mtp_tried = true;
            let mut dflash_on = false;
            if looped.is_none() && state.split_cards.len() < 2 && wgpu_flash_beside(layers) {
                match crate::dflash::Parts::for_target(&*model) {
                    Some(Ok(parts)) => {
                        let mut mask = vec![0f32; globals.embed.cols()];
                        if (parts.g.mask_token as usize) < globals.embed.rows() {
                            globals.embed.row_f32(parts.g.mask_token as usize, &mut mask);
                        }
                        match q4::dflash::Flash::new(&parts, cfg.hidden, globals.lm_head.rows(), layers.len(), &mask) {
                            Ok(df) => {
                                if let Some(dev) = state.dev.as_mut() {
                                    dev.dflash = Some(df);
                                    dflash_on = true;
                                }
                            }
                            Err(e) => eprintln!("qwen4 wgpu: DFlash drafter left out: {e}"),
                        }
                    }
                    Some(Err(e)) => eprintln!("qwen4 wgpu: DFlash sidecar left out: {e}"),
                    None => {}
                }
            }
            if !dflash_on {
                state.mtp = if looped.is_none_or(loop_drafts) { MtpHead::load(&model, model.arch()) } else { None };
                let prewarm_embed = device_draft(state.mtp.as_ref().is_some_and(|h| h.shallow))
                    .then_some(globals.embed_idx)
                    .flatten()
                    .map(|idx| (&model, idx));
                if let Some(head) = state.mtp.as_mut()
                    && let Err(why) = head.setup(&device_geom(cfg, &head.layer.moe, gu_q2), gu_q2, prewarm_embed)
                {
                    tracing::warn!("qwen4 MTP off: {why}");
                    state.mtp = None;
                }
            }
        }
        let Some(budget) = q4::vram_budget() else {
            return off(state, "no VRAM budget");
        };
        let resident = q4::resident_bytes() + state.dev.as_ref().map_or(0, |d| d.dflash_own_bytes());
        let Some(per) = QwenGpuPool::per_expert_bytes(g.inter, g.hidden, gu_q2) else {
            return off(state, "expert geometry");
        };
        let reserve_asked = std::env::var("CMF_QWEN_KV_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok());
        // 768 MiB beside the allocator's own driver reserve covers the
        // frame scratch and f32 K/V to ~16k context; raise it for longer
        // sequences (`CMF_QWEN_KV_RESERVE_MB`), lower it for more experts.
        let reserve_stock = reserve_asked.unwrap_or(768);
        // A looped stack's extra slots (the core once more per extra pass). What they hold before a token runs
        // is taken off the budget as it is: their recurrent state and their caches at the first capacity, the
        // hooks' token rows and the adapter's planes. What they grow by with the sequence comes out of the
        // reserve like the stock caches' growth, so the default reserve is scaled to the count of attention
        // caches (`grow_reserve`); a reserve given by name is taken as given.
        let extra_kinds: Vec<(bool, bool)> =
            slots.map_or_else(Vec::new, |s| s.iter().filter(|x| x.pass > 0).map(|x| kind(&layers[x.phys])).collect());
        let (reserve_mb, loop_state, loop_rows) = match looped {
            Some(a) => {
                let attn = |k: &&(bool, bool)| !k.0;
                let stock_caches = layers.iter().filter(|l| !matches!(l.mixer, Mixer::Gdn(_))).count() + usize::from(state.mtp.is_some());
                let scaled = crate::qwen4_loop::grow_reserve(reserve_stock << 20, stock_caches, extra_kinds.iter().filter(attn).count());
                let reserve = if reserve_asked.is_some() { reserve_stock } else { scaled.div_ceil(1 << 20) };
                (reserve, q4::Dev::state_bytes(&g, &extra_kinds), q4::Dev::loop_bytes(&g, a))
            }
            None => (reserve_stock, 0, 0),
        };
        // The verify window's recurrent-state snapshots (`ensure_snaps`,
        // one row per window position on every GDN and PLE layer) are
        // allocated later, out of the reserve. The 768 MiB default held the
        // four rows of the default k = 3 on the test cards; a longer window
        // (k up to 7, eight rows) reserves its extra rows on top.
        let window = state.mtp.as_ref().map_or(0, |h| h.k + 1);
        // (the extra slots of a looped stack were not on the test cards: every row of their window is counted)
        let snap_loop = q4::Dev::snap_bytes(&g, &extra_kinds, window.min(MTP_MEASURED_WINDOW));
        let snap_extra = q4::Dev::snap_bytes(&g, &slot_kinds(), window.saturating_sub(MTP_MEASURED_WINDOW)) + snap_loop;
        // every byte the loop's extra slots take before a token runs
        let loop_fixed = loop_state + loop_rows + snap_loop;
        // The generic bank allocator would carve another (budget/10)
        // clamped to 2-4 GiB below the request, a workspace for the DSV4/GLM
        // paths that this path never uses: its KV and frames live in the
        // reserve above. Below a 24 GiB budget the carve-out stays as slack
        // for long prompts (without it an 8 GB card ran out of memory at 6K
        // tokens of a 16K prompt), but gives way to the smallest arena the
        // path runs with: every layer's shared expert, one layer's routed
        // experts and the streamed prompt's one slot more
        // (`forward_stream_device`), the cold passes' staging and a few slots
        // the allocator may round off. An 8 GB card otherwise had no room for
        // the shared experts and ran on the host. `CMF_QWEN_WORKSPACE_MB` sets it.
        let n_layers = layers.len();
        // A cut model the card holds whole takes exactly its experts (every
        // routed one, the shared ones, a little slack), not the whole budget:
        // the rest of the card stays free (a 40-48 GB card runs it whole).
        let whole = n_layers * g.n_experts + n_layers + q4::TMAX * g.top_k + 64;
        // Apple silicon (`uma_budget`: seven eighths of Metal's working set): where the whole stack (skeleton,
        // reserve, every expert) fits the budget, the workspace carve-out below goes, and what the budget keeps
        // past the stack is the slack the carve-out stood for. With the carve-out a 32 GB M5 (budget 22.4 GB)
        // held 10380 of the 10408 slots Qwen4-35B-A3B q4tp runs whole, so a few experts a token came from the
        // file.
        let need_whole = resident + (reserve_mb << 20) + snap_extra + loop_state + loop_rows + whole as u64 * per as u64;
        let uma_whole = cfg!(target_os = "macos")
            && !latent
            && std::env::var("CMF_QWEN_RESIDENT").as_deref() != Ok("0")
            && need_whole <= budget;
        let workspace = std::env::var("CMF_QWEN_WORKSPACE_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|m| m << 20)
            .unwrap_or(if budget >= 24 << 30 || uma_whole {
                0
            } else {
                let least = (layers.len() + g.n_experts + 8 + q4::TMAX * g.top_k) as u64 * per as u64;
                // what a looped stack's extra slots hold is not slack: it comes off the room first, so the
                // carve-out gives way to the smallest arena after it, as it does on a stock stack
                let room = budget.saturating_sub(resident).saturating_sub(reserve_mb << 20).saturating_sub(loop_fixed);
                (budget / 10).clamp(2 << 30, 4 << 30).min(room.saturating_sub(least))
            });
        if let (Some(a), Some(s)) = (looped, slots) {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let (cs, ce) = a.core();
                eprintln!(
                    "qwen4 loop: on the wgpu card: T={} passes of layers {cs}..{}, {} state slots for {} layers ({} extra: {} GDN, {} attention); the extra slots hold {} MiB at 4096 positions and grow with the sequence, the hooks' rows and the adapter's planes {} MiB, window snapshots {} MiB, K/V reserve {} MiB (a stock stack keeps {} MiB; CMF_QWEN_KV_RESERVE_MB sets it)",
                    a.passes(),
                    ce - 1,
                    s.len(),
                    layers.len(),
                    a.extra_slots(),
                    extra_kinds.iter().filter(|k| k.0).count(),
                    extra_kinds.iter().filter(|k| !k.0).count(),
                    loop_state.div_ceil(1 << 20),
                    loop_rows.div_ceil(1 << 20),
                    snap_extra.div_ceil(1 << 20),
                    reserve_mb,
                    reserve_stock,
                );
            }
        }
        let free = budget
            .saturating_sub(resident)
            .saturating_sub(reserve_mb << 20)
            .saturating_sub(workspace)
            .saturating_sub(snap_extra)
            .saturating_sub(loop_state + loop_rows);
        let mut slots = (free / per as u64) as usize;
        if std::env::var("CMF_QWEN_RESIDENT").as_deref() != Ok("0") && slots >= whole {
            slots = whole;
        }
        if latent {
            slots = slots.min(64);
        }
        // staging for the cold passes: one slot per token slot and rank
        let staging = q4::TMAX * g.top_k;
        let Some(arena) = QwenGpuPool::create_explicit(
            &model,
            g.inter,
            g.hidden,
            n_layers,
            g.n_experts,
            gu_q2,
            slots,
            staging,
        ) else {
            return off(state, "expert arena allocation refused");
        };
        if prof {
            eprintln!(
                "qwen4-device: budget {} MB{}, skeleton resident {} MB, reserve {} MB, workspace {} MB, window snapshots beyond {MTP_MEASURED_WINDOW} rows {} MB, arena request {} slots ({} MB), got {} slots",
                budget >> 20,
                if uma_whole { " (Apple: whole, no workspace)" } else { "" },
                resident >> 20,
                reserve_mb,
                workspace >> 20,
                snap_extra >> 20,
                slots,
                (slots as u64 * per as u64) >> 20,
                arena.owner.len()
            );
        }
        let (cap_slots, cap_staging) = (arena.staging_base, arena.staging);
        state.gpu_pool = Some(arena);
        let pinned = {
            let arena = state.gpu_pool.as_mut().unwrap();
            layers.iter().enumerate().all(|(li, l)| {
                l.latent.is_some()
                    || arena
                        .ensure(&model, li, &[], &l.expert_ids, l.shared_ids)
                        .is_some_and(|(_, s)| s != u32::MAX)
            })
        };
        if !pinned {
            return off(state, "shared expert could not be pinned");
        }
        let n_experts = g.n_experts;
        let triples: Vec<Vec<(usize, usize, usize)>> =
            layers.iter().map(|l| l.expert_ids.clone()).collect();
        // The host tiers behind the arena: a RAM tier sized from free memory
        // and direct reads from the file (see `expert_store`).
        let store = (std::env::var("CMF_QWEN_STORE").as_deref() != Ok("0") && !latent)
            .then(|| {
                crate::expert_store::ExpertStore::new(&model, &triples, n_experts, cap_slots)
            })
            .flatten();
        // n-gram rows are random reads: no read-around on a fault
        let advised =
            crate::expert_store::advise_random(&model, |n| n.contains("ngram_embedding.shard_"));
        if let Some(store) = store.as_ref() {
            state.gpu_pool.as_mut().unwrap().store = Some(store.clone());
            if prof {
                eprintln!(
                    "qwen4-device: expert store io {:?}, RAM tier {} experts, n-gram table {} MiB advised random",
                    store.io_mode(),
                    store.tier_capacity(),
                    advised >> 20
                );
            }
        }
        let mut profile = routing_profile(Some(model.path.as_path()), layers.len(), n_experts).map(|(pr, from)| {
            tracing::info!("qwen4 device: routing profile {from}");
            pr
        });
        let mut warm_order: Vec<(usize, usize)> = Vec::new();
        if let Some(pr) = profile.as_ref() {
            let ranked = pr.ranked();
            warm_order = ranked.clone();
            let t0 = std::time::Instant::now();
            let n = state
                .gpu_pool
                .as_mut()
                .map_or(0, |a| a.prefill(&model, &ranked, &triples));
            tracing::info!(
                "qwen4 device: arena prefilled with {n} of {} profiled experts ({} tokens of history) in {:.2}s",
                ranked.len(),
                pr.tokens,
                t0.elapsed().as_secs_f64()
            );
            if prof {
                eprintln!(
                    "qwen4-device: arena prefilled with {n} of {} profiled experts in {:.2}s (capacity {} slots, {} staging)",
                    ranked.len(),
                    t0.elapsed().as_secs_f64(),
                    cap_slots,
                    cap_staging
                );
            }
        }
        // A cut model that fits the card whole: every routed expert gets its
        // slot now (profiled ones first, then the rest), and the frames chain
        // the whole token. `CMF_QWEN_RESIDENT=0` keeps the per-layer frames.
        if std::env::var("CMF_QWEN_RESIDENT").as_deref() != Ok("0")
            && cap_slots >= layers.len() * n_experts
        {
            let mut seen = vec![false; layers.len() * n_experts];
            let mut all: Vec<(usize, usize)> = Vec::with_capacity(seen.len());
            for &(l, e) in &warm_order {
                if l < layers.len() && e < n_experts && !std::mem::replace(&mut seen[l * n_experts + e], true) {
                    all.push((l, e));
                }
            }
            for l in 0..layers.len() {
                for e in 0..n_experts {
                    if !seen[l * n_experts + e] {
                        all.push((l, e));
                    }
                }
            }
            let t0 = std::time::Instant::now();
            let arena = state.gpu_pool.as_mut().unwrap();
            arena.prefill(&model, &all, &triples);
            let held = arena.slot_for.iter().take(layers.len() * n_experts).filter(|&&s| s != u32::MAX).count();
            state.resident_all = held == layers.len() * n_experts;
            tracing::info!(
                "qwen4 device: {held} of {} routed experts resident in {:.2}s{}",
                layers.len() * n_experts,
                t0.elapsed().as_secs_f64(),
                if state.resident_all { " — whole-token chained frames" } else { "" }
            );
        }
        // The host-heap tier behind the arena (Linux): admissions become DMA
        // copies (`HostTier`). On by default when the arena cannot hold every
        // expert (`CMF_QWEN_HTIER_MB=auto` sizes it for every expert the arena
        // cannot hold, =<MiB> to that size, =0 off): the streamed prompt admits
        // whole layer banks. Measured on the RTX 3090 (no resizable BAR, §8.7
        // of the device doc) with eight-token frames it added only 2-5 % of
        // steady decode and ingest, while pinning 28-37 GiB held up the frames
        // beside it (first token of a one-shot run +7-11 s) and squeezed the
        // page cache. Whatever
        // is asked, it never pins more than half of the memory this process
        // can still take (cgroup and MemAvailable) nor comes within 16 GiB
        // of it.
        {
            let n_keys = layers.len() * n_experts;
            let want_slots = n_keys.saturating_sub(cap_slots) + cap_slots / 8;
            let stride = (per as u64).div_ceil(256) * 256 + 1024;
            let want = want_slots as u64 * stride;
            // Unset: on when the arena cannot hold every expert — a streamed prompt
            // admits whole layer banks, which the queue's writes take at under 1 GB/s
            // and DMA from the tier at PCIe speed (16 GB card: prompt 110 → 356 tok/s).
            // `CMF_QWEN_HTIER_MB=0` keeps it off.
            let asked = match std::env::var("CMF_QWEN_HTIER_MB").ok().as_deref() {
                None | Some("") if cap_slots < n_keys && !latent => want,
                None | Some("") => 0,
                Some("auto") => want,
                Some(v) => v.parse::<u64>().map_or(0, |mb| mb << 20),
            };
            let cap_bytes = if asked == 0 {
                0
            } else {
                crate::expert_store::host_available_bytes().map_or(0, |avail| {
                    asked
                        .min(avail / 2)
                        .min(avail.saturating_sub(16 << 30))
                })
            };
            if cap_bytes > 0 {
                let t0 = std::time::Instant::now();
                let tier = q4::HostTier::new(&model, n_keys, cap_bytes);
                if prof {
                    match tier.as_ref() {
                        Some(t) => eprintln!(
                            "qwen4-device: host tier {} slots ({} MiB, first GiB in {:.0} ms, the rest in the background after the first frame)",
                            t.capacity(),
                            (t.capacity() as u64 * t.stride()) >> 20,
                            t0.elapsed().as_secs_f64() * 1e3
                        ),
                        None => eprintln!("qwen4-device: host tier unavailable"),
                    }
                }
                // CMF_QWEN_HTIER_FILL=<threads> (default 8, 0 = lazy only):
                // copy every expert the arena does not hold into the tier
                // in the background, the profiled ones first, so prompt
                // ingest admits by DMA alone.
                let fill_threads = std::env::var("CMF_QWEN_HTIER_FILL")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(8);
                if let Some(t) = tier.as_ref()
                    && fill_threads > 0
                {
                    let arena = state.gpu_pool.as_ref().unwrap();
                    let mut order: Vec<usize> = Vec::with_capacity(n_keys);
                    let mut seen = vec![false; n_keys];
                    let ranked = profile.as_ref().map(|p| p.ranked()).unwrap_or_default();
                    for &(l, e) in &ranked {
                        if l < layers.len() && e < n_experts {
                            let k = l * n_experts + e;
                            if !seen[k] && arena.slot_for[k] == u32::MAX {
                                seen[k] = true;
                                order.push(k);
                            }
                        }
                    }
                    for e in 0..n_experts {
                        for l in 0..layers.len() {
                            let k = l * n_experts + e;
                            if !seen[k] && arena.slot_for[k] == u32::MAX {
                                seen[k] = true;
                                order.push(k);
                            }
                        }
                    }
                    let flat: Vec<(usize, usize, usize)> =
                        triples.iter().flat_map(|r| r.iter().copied()).collect();
                    if flat.len() == n_keys {
                        t.start_fill(model.clone(), Arc::new(flat), order, fill_threads);
                    }
                }
                state.gpu_pool.as_mut().unwrap().tier = tier;
            }
        }
        // a latent model's experts are all on the card in their layers' banks
        if latent {
            state.resident_all = true;
        }
        if std::env::var_os("CMF_QWEN_PROFILE_SAVE").is_some() && profile.is_none() {
            profile = Some(ExpertProfile::new(layers.len(), n_experts));
        }
        // A loaded profile has done its work once it warmed the arena: it would only
        // count this run's routing for nobody (nothing saves it), and a live profile
        // keeps every layer frame copying its cold lists and MoE inputs back to the host
        // and every prompt chunk waiting for that readback.
        state.profile = if std::env::var_os("CMF_QWEN_PROFILE_SAVE").is_some() { profile } else { None };
        // Warm the RAM tier in the background: the profiled experts the
        // arena could not take, then every other expert (layer by layer
        // interleaved) while the tier has room for what VRAM lacks.
        if let Some(store) = store.as_ref() {
            let mut seen = vec![false; layers.len() * n_experts];
            for &(l, e) in &warm_order {
                if l < layers.len() && e < n_experts {
                    seen[l * n_experts + e] = true;
                }
            }
            for e in 0..n_experts {
                for l in 0..layers.len() {
                    if !seen[l * n_experts + e] {
                        warm_order.push((l, e));
                    }
                }
            }
            store.start_background(warm_order);
        }
    }
    if position == 0 || state.pos != position {
        state.reset();
        let ok = state.dev.as_mut().is_some_and(|d| d.reset());
        if !ok {
            return off(state, "device reset failed");
        }
    }
    // a masked decode (`CMF_QWEN_MASK`) has no cold winner either
    let frame_mode = state.copy_frame && ntok > q4::TMAX;
    let resident_all = state.resident_all || (state.masked && (ntok <= q4::TMAX || frame_mode));
    // the frame verifies drafts: every row's argmax comes back with the last row
    let frame_verify = frame_mode && want_logits && state.frame_check;
    let snapshot = state.verify_window;
    let row_argmax = want_logits && state.frame_check && (frame_mode || snapshot);
    let frame_dbg = frame_verify && copy_frame_debug();
    // A prompt chunk nobody reads anything back from (resident mode: no cold
    // winner to complete; no logits, no window, no profile) is left running
    // while the next one is encoded. Anything else first drains it.
    // a run of a cut stack hands its rows on: they are read back at once
    let export = state.hyper_out;
    // A plain greedy step (`set_greedy_argmax`): the head's argmax on the card, four
    // bytes back instead of the ~1 MB row; the caller takes the id as the token.
    state.greedy_id = None;
    let greedy = state.greedy_argmax
        && want_logits
        && ntok == 1
        && !snapshot
        && !export
        && !frame_mode
        && !check
        && std::env::var("CMF_QWEN_DEV_ARGMAX").as_deref() != Ok("0");
    let defer_readback = resident_all
        && !want_logits
        && !export
        && ntok > 1
        && !state.verify_window
        && state.profile.is_none()
        && std::env::var("CMF_QWEN_PIPELINE").as_deref() != Ok("0")
        && std::env::var_os("CMF_QWEN_DUMP_HYPER").is_none();
    if !defer_readback && let Some(p) = state.inflight.take() {
        if p.wait().is_none() {
            return off(state, "readback");
        }
    }
    // The draft head's context (`MtpHead::fill_from`): every forward hands its rows to the
    // head when their final state is there, sampled or speculative, so a sequence that
    // drafts later (a greedy turn after a sampled one, on the same served sequence) finds
    // an entry at every earlier position. A verify window waits for its acceptance
    // (`mtp_settle`). The backbone's last R, which this forward overwrites, is staged for
    // the head first while its position is still owed (paired with this forward's first
    // token); a plain decode step stages only that, and its fill waits for a batch.
    let fill_ctx = !export
        && !check
        && !q4::capture_on()
        && state.mtp.as_ref().is_some_and(MtpHead::fill_ready);
    if fill_ctx
        && position > 0
        && state.r_last_pos == Some(position - 1)
        && let (Some(head), Some(dev)) = (state.mtp.as_mut(), state.dev.as_ref())
    {
        let hg = device_geom(cfg, &head.layer.moe, gu_q2);
        head.stage_lead(globals, cfg, &hg, inv_freq, dev, position - 1, token_id);
    }
    let end_fill = fill_ctx && !snapshot && !frame_verify;
    // A chunk without logits still ends on a frame of its own then: the last layer's MoE
    // output into its rows, and its last R kept (`q4::encode_settle`).
    let settle = end_fill && !want_logits;
    if let Err(e) = sync_wgpu_mrope(state.dev.as_mut().unwrap()) {
        tracing::warn!("qwen4 wgpu MRoPE sync failed: {e}");
        state.media_lost = true;
    }
    let dev = state.dev.as_mut().unwrap();
    let arena = state.gpu_pool.as_mut().unwrap();

    // ── the tokens ──
    let mut pf = DevProf::default();
    let cold_on_device = std::env::var("CMF_QWEN_COLD_DEVICE").as_deref() != Ok("0");
    // Several tokens per frame rule the gated chain out (one frame per layer).
    // Sealed O(1) layers dispatch directly: a chain's aborted frame would still
    // run their state pushes, and a row pushed twice is a row evicted twice.
    // With every expert resident no winner is cold, so nothing gates: the
    // whole token (or prompt chunk) and the head go out as one submission.
    let chain_env = std::env::var("CMF_QWEN_CHAIN").ok().and_then(|v| v.parse::<usize>().ok());
    // (A sealed far field dispatches its layers directly, which only an
    // aborted chain frame could double; with every expert resident no frame
    // aborts, so the far field chains too.)
    let chain_len = if dev.o1.is_some() && !resident_all {
        1
    } else if resident_all {
        // A token (or a verify window) goes out in a few chains, each encoded
        // while the card runs the one before (`CMF_QWEN_CHAINS`, default 4):
        // only the first chain's host encode is exposed (PRO 6000, 4K, plain
        // decode: 1 chain 72.6 tok/s, 2–3 78.3, 4 79.7). A prompt chunk stays
        // one chain (its chunks already overlap the host, `defer_readback`).
        let chains = std::env::var("CMF_QWEN_CHAINS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .max(1);
        let split = want_logits && (ntok <= crate::gpu_wgpu::qwen4::TMAX || frame_mode);
        // Latent experts read from system memory make a prompt chunk's one
        // submission long enough for the driver to give up on the device
        // (Edge0-145B within 32 GB on an A40: lost after ~17 s in the chunk
        // past 2048 positions; amdgpu resets its ring after 10 s): such a
        // chunk goes out four layers a submission (the 4.7K prompt then went
        // through to decode).
        let hosted = dev.lat.iter().flatten().any(|d| d.host_bytes() > 0);
        let whole = if hosted { PROMPT_CHAIN_HOSTED } else { layers.len() + 1 };
        chain_env
            .unwrap_or(if split { (layers.len() + 1).div_ceil(chains) } else { whole })
            .max(1)
    } else if ntok > 1 || looped.is_some() {
        // (a looped stack's hooks dispatch directly, and a gated chain's aborted frame would run them all the
        // same: on a card that cannot hold every expert it goes a fenced frame a slot, `CMF_QWEN_CHAIN` or not)
        1
    } else {
        std::env::var("CMF_QWEN_CHAIN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1)
    };
    // the layer frames of a forward: the device slots (a stock stack: its layers)
    let n = slots.map_or(layers.len(), <[_]>::len);
    let top_k = g.top_k;
    // a layer frame's readback: the cold lists of every token, then the
    // MoE inputs of every token
    let cs = q4::cold_stride(&g);
    let hidden_bytes = cfg.hidden * 4;
    let cold_part = (ntok * cs).div_ceil(16) * 16;
    // With every expert resident nothing in a layer frame's readback is acted
    // on (no cold winner, no profile, no probe): the frames copy nothing out
    // and only the head's logits come back.
    let lean = resident_all
        && state.profile.is_none()
        && !check
        && std::env::var_os("CMF_QWEN_DUMP_HYPER").is_none()
        && std::env::var("CMF_QWEN_LEAN").as_deref() != Ok("0");
    let frame_bytes = if lean { 0 } else { cold_part + (ntok * hidden_bytes).div_ceil(16) * 16 };
    if snapshot {
        dev.ensure_snaps(&g, ntok);
    }
    let mut cold_vec: Vec<Option<Vec<f32>>> = vec![None; ntok];
    let mut cold_slots: Vec<Vec<(u32, f32)>> = vec![Vec::with_capacity(top_k); ntok];
    let mut failed: Option<&'static str> = None;
    let head_hc = device_hc_w(&globals.head_hc);
    let lm_head_idx = globals.lm_head_idx.unwrap_or(usize::MAX);
    // The readback stage of a chain holds its layer frames and, on the
    // head, the logits of the last token, or of every position of a verify
    // window. A 248k vocabulary is ~0.95 MiB a row: the initial 4 MiB stage
    // holds a window of four (MTP k = 3); five rows (k = 4) overran it.
    let logit_rows = match (want_logits, snapshot) {
        (false, _) => 0,
        // (the greedy id rides in the 16 bytes added below)
        (true, false) if greedy => 0,
        // (a copy frame's ids ride behind its one row)
        (true, false) if frame_dbg => ntok + 1,
        (true, false) => 1 + usize::from(frame_verify),
        (true, true) => ntok + usize::from(row_argmax),
    };
    let stage_need = q4::chain_stage_bytes(
        chain_len.min(n),
        frame_bytes,
        logit_rows,
        q4::head_stride(&model, lm_head_idx).unwrap_or(0),
    )
    .saturating_add(if greedy { 16 } else { 0 })
    .max(if export { dev.hyper_bytes(ntok) + 16 } else { 0 });
    if !dev.ensure_stage(stage_need) {
        failed = Some("readback stage allocation");
    }
    // a copy frame keeps no per-token snapshot: the state before it, whole
    if frame_verify && !dev.checkpoint(&g) {
        failed = Some("copy frame checkpoint");
    }
    // a later run of a cut stack starts from the rows the run before leaves: taken when the first chain is
    // submitted, so this run's commands are encoded while that card computes
    let mut feed_due = state.hyper_feed.is_some();
    if !feed_due {
        for (t, &id) in ids.iter().enumerate() {
            let mut emb = vec![0.0f32; cfg.hidden];
            if (id as usize) < globals.embed.rows() {
                globals.embed.row_f32(id as usize, &mut emb);
                host_media_row(pos0 + t, &mut emb);
            }
            dev.seed(t, &emb, cfg.hc);
        }
    }
    // the PLE rows of every token of the chunk, against its own history
    let tp = std::time::Instant::now();
    let ple_rows = ple_frame_rows(layers, cfg, &state.token_history, ids, pool);
    pf.ple += tp.elapsed();
    // Frames 0..n are the layers, frame n the head (or the settle frame of a chunk
    // without logits whose rows go to the draft head). A chain of frames goes
    // out in one submission; its layers are gated on the card so that a
    // cold expert in one of them leaves every later frame unexecuted, and
    // the chain resumes after the miss once the arena admitted it.
    let frames_total = if want_logits || export || settle { n + 1 } else { n };
    // nothing can miss when every expert is resident: plain dispatches
    dev.gated = chain_len > 1 && !resident_all;
    let mut fi = 0usize;
    let mut vocab_out = 0usize;
    let free_run = lean
        && resident_all
        && !dev.gated
        && !q4::ts_probe()
        && std::env::var("CMF_QWEN_FREE_RUN").as_deref() != Ok("0");
    // Single-frame chains are encoded one frame ahead, while the card runs
    // the current one: with one frame per chain the next chain always
    // starts at the next frame, miss or not.
    // It is finished into a command buffer right there: wgpu records the
    // real commands at finish, and doing it after the fence would put that
    // replay between one frame's fence and the next frame's submit.
    let mut prepared: Option<(q4::FrameBatch, u64, Option<usize>, usize)> = None;
    let dump_hyper = std::env::var("CMF_QWEN_DUMP_HYPER").ok();
    let mut t_fence: Option<std::time::Instant> = None;
    // Zero-shot lookahead prefetch (`W_gate[L+1] @ h[L]` on CPU, ~40 us):
    // predict next layer(s)' cold experts while the GPU executes `pl`.
    // Opt-in via `CMF_QWEN_LOOKAHEAD=1`, or default-on on macOS `mmap` (where
    // speculative prefetch does not bypass `F_NOCACHE` or walk Linux resident caches).
    let la_env = std::env::var("CMF_QWEN_LOOKAHEAD").unwrap_or_default();
    let store_nocache = arena.store.as_ref().is_some_and(|s| s.is_nocache());
    // A single ungated frame can return its picks while the GPU is still
    // computing its warm experts. The next frame consumes both results in
    // the usual order, including during MTP verification.
    let early_route = store_nocache && !resident_all && chain_len == 1 && cold_on_device
        && ntok <= q4::TMAX && !latent && !gu_q2 && slots.is_none() && dev.o1.is_none()
        && (g.n_experts, g.hidden, g.inter) == (256, 2048, 512)
        && !check && !export && !feed_due && dump_hyper.is_none() && state.span.is_none()
        && state.profile.is_none() && q4::can_split_route() && !q4::capture_on()
        && std::env::var("CMF_QWEN_EARLY_ROUTE").as_deref() != Ok("0");
    let store_mmap = arena
        .store
        .as_ref()
        .is_some_and(|s| s.io_mode() == crate::expert_store::IoMode::Mmap);
    let lookahead_on = !resident_all
        && !lean
        && !check
        && !store_nocache
        && match la_env.as_str() {
            "1" => true,
            "0" => false,
            _ => cfg!(target_os = "macos") && store_mmap,
        };
    let lookahead_k = std::env::var("CMF_QWEN_LOOKAHEAD_K")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(top_k + 4)
        .max(1);
    let lookahead_depth = std::env::var("CMF_QWEN_LOOKAHEAD_DEPTH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 3);
    let lookahead_ask = std::env::var("CMF_QWEN_LOOKAHEAD_ASK").as_deref() == Ok("1");
    let lookahead_ahead_mode = std::env::var("CMF_QWEN_LOOKAHEAD_MODE").as_deref() == Ok("ahead");
    let admit_min_seen = std::env::var("CMF_QWEN_ADMIT_MIN_SEEN")
        .ok()
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(1)
        .max(1);
    let mut la_x2: Vec<f32> = Vec::new();
    let mut la_scores: Vec<f32> = Vec::new();
    let mut la_idx: Vec<usize> = Vec::new();
    let mut la_cold: Vec<usize> = Vec::new();
    let mut la_pred_pairs: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut la_pred_prev: Vec<Vec<usize>> = if prof && lookahead_on {
        vec![Vec::new(); layers.len()]
    } else {
        Vec::new()
    };
    // the row stride of the head's logits in the stage (bytes)
    let mut lstride_out = 0usize;
    while fi < frames_total && failed.is_none() {
        // the frame that hands a cut stack's rows on starts a chain: the last layer's injection is then the
        // chain head's pending one
        let end_of = |from: usize| (from + chain_len).min(if export && from < n { n } else { frames_total });
        let hi = end_of(fi);
        let t0 = std::time::Instant::now();
        let encode_chain = |lo: usize,
                            hi: usize,
                            dev: &mut q4::Dev,
                            arena: &mut QwenGpuPool,
                            picks_prev: &[Vec<usize>],
                            pf: &mut DevProf,
                            vocab_out: &mut usize|
         -> Result<
            (q4::FrameBatch, u64, Option<usize>, usize),
            &'static str,
        > {
            let mut enc = q4::new_encoder("qwen4-chain").ok_or("encoder")?;
            let mut route = None;
            // (the launch probe needs CMF_QWEN_CHAINS=1: the next chain's encode would clear this one's marks)
            q4::dts_reset();
            let merge = q4::merge_guard(&enc);
            q4::ts_mark(&mut enc, 0);
            // chain head: the previous frame's MoE output with its cold winners
            if !q4::encode_pending(&mut enc, dev, &g, ntok) {
                return Err("pending inject");
            }
            q4::pending_done(dev);
            q4::ts_mark(&mut enc, 1);
            let mut stage_off = 0u64;
            let mut logits_off = None;
            let mut lstride = 0usize;
            for f in lo..hi {
                let inject_prev = f > lo;
                if f == n && export {
                    for i in 2..8 {
                        q4::ts_mark(&mut enc, i);
                    }
                    if !dev.export_rows(&mut enc, stage_off, ntok) {
                        return Err("the hidden rows overrun the readback stage");
                    }
                    logits_off = Some(stage_off as usize);
                    stage_off += dev.hyper_bytes(ntok).div_ceil(16) * 16;
                    continue;
                }
                if f == n && !want_logits {
                    // the settle frame: the last layer's MoE output into the rows (a
                    // chain head took it already), their last R kept, no logits
                    for i in 2..8 {
                        q4::ts_mark(&mut enc, i);
                    }
                    if inject_prev && !q4::encode_settle(&mut enc, dev, &g, ntok) {
                        return Err("settle frame declined");
                    }
                    dev.keep_r(&mut enc, ntok - 1);
                    if let Some(df) = dev.dflash.as_mut() {
                        df.encode_keep(&mut enc, pos0, ntok);
                    }
                    continue;
                }
                if f == n {
                    for i in 2..8 {
                        q4::ts_mark(&mut enc, i);
                    }
                    let hw = head_hc.as_ref().ok_or("head hyper-connection indices")?;
                    // logits of the chunk's last token; of every token in a
                    // verify window
                    let first = if snapshot || frame_dbg { 0 } else { ntok - 1 };
                    let (lb, vocab, ls) = q4::encode_head(
                        &mut enc,
                        dev,
                        &model,
                        &g,
                        hw,
                        lm_head_idx,
                        inject_prev,
                        ntok,
                    )
                    .ok_or("head frame declined")?;
                    // The last position's final hyper state, for the MTP's next cell: taken
                    // after the head, whose mix (or the inject in front of it) has just added
                    // the last layer's MoE output to the state when that output was still
                    // pending in this chain (every expert resident: the head rides the
                    // layers' chain). Taken before it, the first draft of every round after
                    // a fully accepted one saw a state without the last layer's MLP branch.
                    dev.keep_r(&mut enc, ntok - 1);
                    if let Some(df) = dev.dflash.as_mut() {
                        df.encode_keep(&mut enc, pos0, ntok);
                    }
                    *vocab_out = vocab;
                    if greedy {
                        let idb = q4::encode_greedy_id(&mut enc, dev, &lb, vocab).ok_or("greedy argmax")?;
                        if !q4::copy_to_stage(&mut enc, dev, &idb, 0, stage_off, 4) {
                            return Err("the greedy id overruns the readback stage");
                        }
                        logits_off = Some(stage_off as usize);
                        stage_off += 16;
                        continue;
                    }
                    let bytes = ((ntok - first) * ls) as u64;
                    if !q4::copy_to_stage(&mut enc, dev, &lb, (first * ls) as u64, stage_off, bytes)
                    {
                        return Err("logits overrun the readback stage");
                    }
                    logits_off = Some(stage_off as usize);
                    lstride = ls;
                    stage_off += bytes.div_ceil(16) * 16;
                    if row_argmax {
                        // every row's argmax, behind the last row
                        let idb = q4::encode_argmax_rows(&mut enc, dev, &lb, vocab, ls, ntok)
                            .ok_or("copy frame argmax")?;
                        if !q4::copy_to_stage(&mut enc, dev, &idb, 0, stage_off, (ntok * 4) as u64) {
                            return Err("copy frame ids overrun the readback stage");
                        }
                        stage_off += ((ntok * 4) as u64).div_ceil(16) * 16;
                    }
                    continue;
                }
                // the slot's stack layer: its weights, its experts in the arena, its n-gram rows
                let pl = phys(f);
                let layer = &layers[pl];
                let ix = layer.idx.as_ref().ok_or("layer index")?;
                let w = device_layer_w(layer, ix).ok_or("layer weights")?;
                let ta = std::time::Instant::now();
                let (remap, shared_slot) = if layer.latent.is_some() {
                    (vec![0u32; layer.moe.experts.len()], 0)
                } else {
                    match arena.ensure(&model, pl, &picks_prev[f], &layer.expert_ids, layer.shared_ids) {
                        Some(r) => r,
                        None => arena.remap_snapshot(pl),
                    }
                };
                pf.admit += ta.elapsed();
                if shared_slot == u32::MAX {
                    return Err("shared expert slot");
                }
                // The loop's act in front of the slot (the anchor kept, an extra pass's entry, a mixer) reads
                // and writes whole hyper rows on the card. The block the frame before left pending enters the
                // state first: a chain head's by `encode_pending` above, inside a chain by the hook's own
                // inject launch; the layer is then encoded with nothing pending.
                let mut inject_layer = inject_prev;
                if let Some(slot) = slots.map(|s| s[f]).filter(|s| s.acts()) {
                    if !q4::encode_loop_hook(&mut enc, dev, &g, f, slot, inject_prev, ntok) {
                        return Err("loop hook declined");
                    }
                    inject_layer = false;
                }
                // All slots present: no I/O to overlap, keep the single submit.
                let early = early_route && remap.contains(&u32::MAX);
                let out = q4::encode_layer_with_admission(
                    &mut enc,
                    dev,
                    &model,
                    &g,
                    &w,
                    f,
                    pos0,
                    ntok,
                    inv_freq,
                    &remap,
                    shared_slot,
                    &ple_rows[pl],
                    inject_layer,
                    snapshot,
                    early.then_some(q4::RouteSplit::Early(&mut route)),
                )
                .ok_or("layer frame declined")?;
                if lean {
                    continue;
                }
                let dst = route.as_mut().unwrap_or(&mut enc);
                if !q4::copy_to_stage(dst, dev, &out.cold, 0, stage_off, (ntok * cs) as u64)
                    || !q4::copy_to_stage(
                        dst,
                        dev,
                        &out.x2,
                        0,
                        stage_off + cold_part as u64,
                        (ntok * hidden_bytes) as u64,
                    )
                {
                    return Err("layer frame overruns the readback stage");
                }
                stage_off += frame_bytes as u64;
            }
            q4::ts_mark(&mut enc, 8);
            q4::ts_resolve(&mut enc);
            dev.arm_chain(lo, hi);
            drop(merge);
            let tf = std::time::Instant::now();
            let cb = q4::finish_routed_frame(enc, route);
            pf.finish += tf.elapsed();
            Ok((cb, stage_off, logits_off, lstride))
        };
        let (cb, stage_off, logits_off, ls) = match prepared.take() {
            Some(p) => p,
            None => match encode_chain(
                fi,
                hi,
                dev,
                arena,
                &state.picks_prev,
                &mut pf,
                &mut vocab_out,
            ) {
                Ok(frame) => frame,
                Err(why) => {
                    failed = Some(why);
                    break;
                }
            },
        };
        if ls != 0 {
            lstride_out = ls;
        }
        pf.encode += t0.elapsed();
        // the chain head's pending inject gets the previous frame's cold data
        if !q4::finalize_pending(dev, &g, ntok, &cold_vec, &cold_slots) {
            failed = Some("finalize");
            break;
        }
        let t0 = std::time::Instant::now();
        // A layer chain of a lean frame with every expert resident brings nothing back (no frame can miss, nothing is
        // copied out): it is left running and the next chain follows it into the queue as soon as it is encoded; only
        // the chain with the head is waited on. A fence per chain cost the card an idle gap per chain — the next
        // chain's queue submission ran after it (`CMF_QWEN_FREE_RUN=0`: the fence per chain).
        if std::mem::take(&mut feed_due) {
            let rows = state.hyper_feed.as_ref().and_then(|rx| rx.recv().ok());
            if !rows.is_some_and(|r| dev.seed_rows(&r, ntok)) {
                failed = Some("the rows of the run before");
                break;
            }
        }
        if free_run && hi < frames_total && stage_off == 0 && arena.tier.is_none() {
            let uploads = arena.take_uploads();
            if q4::submit_indexed(uploads, cb).is_none() {
                failed = Some("submit");
                break;
            }
            arena.rearm_uploads();
            for f in fi..hi.min(n) {
                dev.commit(f);
            }
            pf.wait += t0.elapsed();
            pf.chains += 1;
            fi = hi;
            continue;
        }
        // staged admissions land before the frame that reads their slots:
        // their copies go first in the frame's own queue submission
        let uploads = arena.take_uploads();
        let Some(pend) = q4::submit_frame(dev, uploads, cb, stage_off) else {
            failed = Some("submit");
            break;
        };
        arena.rearm_uploads();
        if defer_readback && hi >= frames_total {
            // this chunk runs while the caller feeds the next; the previous
            // one's stage is collected now (it holds nothing to act on)
            if let Some(prev) = state.inflight.replace(pend)
                && prev.wait().is_none()
            {
                failed = Some("readback");
                break;
            }
            arena.uploads_done();
            pf.chains += 1;
            fi = hi;
            continue;
        }
        if let Some(tf) = t_fence.take() {
            pf.post += tf.elapsed();
        }
        // one frame per chain (or every chain with all experts resident: no
        // frame can miss, so the next chain always starts at `hi`): the next
        // chain is encoded while this one runs
        arena.hold_layers = [None, None];
        if (chain_len == 1 || resident_all) && hi < frames_total {
            let te = std::time::Instant::now();
            match encode_chain(
                hi,
                end_of(hi),
                dev,
                arena,
                &state.picks_prev,
                &mut pf,
                &mut vocab_out,
            ) {
                Ok(frame) => prepared = Some(frame),
                Err(why) => {
                    failed = Some(why);
                    break;
                }
            }
            pf.encode += te.elapsed();
            // its remap is now fixed: the admissions below must not evict
            // that layer's experts, nor this layer's own winners of the frame.
            // The settle frame alone (a chunk without logits whose rows go to the
            // draft head) holds nothing: without the fill the chunk ends on this
            // frame and its admissions run unheld, and a hold here would make them
            // evict other slots. The arena, so which winners are warm or cold and
            // so the backbone's sums, must not depend on `CMF_QWEN_MTP_FILL`; a
            // winner of the last layer one of its own later tokens evicts in
            // between only feeds the head's fill a wrong expert.
            arena.hold_layers = if settle && hi == n {
                [None, None]
            } else {
                [(hi < n).then(|| phys(hi)), (fi < n).then(|| phys(fi))]
            };
        }
        let ts = std::time::Instant::now();
        let Some(bytes) = pend.wait() else {
            failed = Some("readback");
            break;
        };
        arena.uploads_done();
        pf.spin += ts.elapsed();
        pf.wait += t0.elapsed();
        if let Some(m) = q4::ts_read() {
            pf.gpu_note(fi, n, &m, (fi < n).then(|| matches!(layers[phys(fi)].mixer, Mixer::Gdn(_))));
        }
        t_fence = Some(std::time::Instant::now());
        pf.chains += 1;
        // the first frame of the chain that routed to a cold expert
        let mut miss_at: Option<usize> = None;
        let mut off = 0usize;
        'frames: for f in fi..hi {
            if f == n {
                break;
            }
            // the slot's stack layer and its pass (0 outside a looped stack's extra passes)
            let (pl, pass) = slots.map_or((f, 0), |s| (s[f].phys, s[f].pass));
            let layer = &layers[pl];
            dev.commit(f);
            if lean {
                continue 'frames;
            }
            if let Some(dir) = dump_hyper.as_deref()
                && let Some(rows) = q4::read_hyper(dev, ntok, cfg.hc * cfg.hidden)
            {
                let _ = std::fs::create_dir_all(&dir);
                // an extra pass's rows carry its number, as the host taps do (`pass_label`)
                let of_pass = if pass > 0 { format!("_p{pass}") } else { String::new() };
                for (t, row) in rows.iter().enumerate() {
                    let path = std::path::Path::new(dir)
                        .join(format!("pos{:05}_layer{pl:02}{of_pass}.f32", pos0 + t));
                    let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let _ = std::fs::write(path, bytes);
                }
            }
            let mut any_cold_in_frame = false;
            let frame_off = off;
            off += frame_bytes;
            if lookahead_on && ntok > 0 {
                // Zero-shot lookahead using the last token's MoE input `x2` (already in `bytes`).
                // Issue prefetch for `f + 1 ..= f + lookahead_depth` BEFORE admitting `pl` so SSD
                // reads overlap with `pl`'s Metal upload and GPU compute.
                let last_x_off = frame_off + cold_part + (ntok - 1) * hidden_bytes;
                la_x2.clear();
                la_x2.extend(
                    bytes[last_x_off..last_x_off + cfg.hidden * 4]
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                );
                let io_pread = arena
                    .store
                    .as_ref()
                    .is_some_and(|s| s.io_mode() == crate::expert_store::IoMode::Pread);
                let use_ahead = (!io_pread || lookahead_ahead_mode)
                    && layers[pl].ahead.as_ref().is_some_and(|a| a.guesses());
                la_pred_pairs.clear();
                for step in 1..=lookahead_depth {
                    if f + step >= n {
                        break;
                    }
                    let next_pl = phys(f + step);
                    let next_layer = &layers[next_pl];
                    if next_layer.latent.is_some() {
                        continue;
                    }
                    la_cold.clear();
                    next_layer.guess_cold_from_x2(
                        &la_x2,
                        &arena.slot_for,
                        next_pl,
                        g.n_experts,
                        lookahead_k,
                        &mut la_scores,
                        &mut la_idx,
                        &mut la_cold,
                    );
                    if !la_cold.is_empty() {
                        if io_pread
                            && !lookahead_ahead_mode
                            && let Some(store) = arena.store.as_ref()
                        {
                            store.rdadvise_experts(next_pl, &la_cold);
                        }
                        if prof && !la_pred_prev.is_empty() {
                            la_pred_prev[next_pl].clear();
                            la_pred_prev[next_pl].extend_from_slice(&la_cold);
                        }
                        if use_ahead {
                            la_pred_pairs.push((next_pl, la_cold.clone()));
                        }
                    } else if prof && !la_pred_prev.is_empty() {
                        la_pred_prev[next_pl].clear();
                    }
                }
                if use_ahead && !la_pred_pairs.is_empty() {
                    if let Some(ahead) = layers[pl].ahead.as_ref() {
                        let qs: Vec<&QTensor> = la_pred_pairs
                            .iter()
                            .flat_map(|(npl, es)| crate::moe_read::experts(&layers[*npl].moe, es))
                            .collect();
                        ahead.maybe(qs);
                    }
                }
            }
            // Several tokens: reserve every token's cold winners in token
            // order (the slots per-token admission would pick) and upload
            // them in one parallel batch.
            let mut pre_slots: Vec<Option<Vec<Option<u32>>>> = vec![None; ntok];
            if cold_on_device && ntok > 1 && admit_batch_env() {
                let ta = std::time::Instant::now();
                let mut toks = Vec::new();
                let mut reqs = Vec::new();
                let mut ask_eids: Vec<usize> = Vec::new();
                for t in 0..ntok {
                    let w_off = frame_off + t * cs;
                    let word = |j: usize| {
                        let b = &bytes[w_off + 4 * j..w_off + 4 * j + 4];
                        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
                    };
                    let eids: Vec<usize> = (0..top_k)
                        .map(|j| word(2 * j))
                        .filter(|&e| e != u32::MAX && (e as usize) < layer.moe.experts.len())
                        .map(|e| e as usize)
                        .collect();
                    if eids.is_empty() {
                        continue;
                    }
                    if lookahead_ask {
                        ask_eids.extend_from_slice(&eids);
                    }
                    let picks: Vec<usize> = (0..top_k)
                        .map(|j| word(2 * top_k + 2 * j))
                        .filter(|&e| e != u32::MAX && (e as usize) < g.n_experts)
                        .map(|e| e as usize)
                        .collect();
                    toks.push(t);
                    reqs.push((eids, picks));
                }
                if !reqs.is_empty() {
                    if lookahead_ask && !ask_eids.is_empty() {
                        ask_eids.sort_unstable();
                        ask_eids.dedup();
                        layer.ask(crate::moe_read::experts(&layer.moe, &ask_eids));
                    }
                    let got = arena.admit_frame(
                        &model,
                        pl,
                        &reqs,
                        &layer.expert_ids,
                        top_k,
                        admit_min_seen,
                    );
                    for (t, sl) in toks.into_iter().zip(got) {
                        pre_slots[t] = Some(sl);
                    }
                }
                pf.admit += ta.elapsed();
            }
            let mut trace_row: Option<Vec<u16>> = (!check && trace_on()).then(|| Vec::with_capacity(ntok * top_k));
            for t in 0..ntok {
                let w_off = frame_off + t * cs;
                let words: Vec<u32> = bytes[w_off..w_off + 4 * top_k * 4]
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                let x_off = frame_off + cold_part + t * hidden_bytes;
                let picks: Vec<usize> = (0..top_k)
                    .map(|j| words[2 * top_k + 2 * j])
                    .filter(|&e| e != u32::MAX && (e as usize) < g.n_experts)
                    .map(|e| e as usize)
                    .collect();
                if let Some(pr) = state.profile.as_mut() {
                    pr.note(pl, &picks);
                }
                note_route(&mut state.route_hist, layers.len(), g.n_experts, pl, &picks);
                if route_wstat() {
                    note_route_weights(&words[2 * top_k..4 * top_k]);
                }
                if let Some(tr) = trace_row.as_mut() {
                    tr.extend((0..top_k).map(|j| picks.get(j).map_or(u16::MAX, |&e| e as u16)));
                }
                if check && ntok == 1 && tap_layer() == Some(pl) && position < 3 && f + 1 == hi {
                    // the frame's scratch is still the layer's own: read it
                    let bufs = q4::tap_bufs(dev, &g);
                    let h = cfg.hidden;
                    let parts: Vec<(&wgpu::Buffer, u64)> = vec![
                        (&bufs[0], (h * 4) as u64),
                        (&bufs[1], (h * 4) as u64),
                        (&bufs[2], (h * 4) as u64),
                        (&bufs[3], (h * 4) as u64),
                        (&bufs[4], (cfg.hc * h * 4) as u64),
                    ];
                    if let Some(enc) = q4::new_encoder("qwen4-tap")
                        && let Some(tb) = q4::submit_readback(enc, &parts)
                    {
                        let fl = |o: usize, cnt: usize| -> Vec<f32> {
                            tb[o..o + cnt * 4]
                                .chunks_exact(4)
                                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                                .collect()
                        };
                        let al = |cnt: usize| ((cnt * 4) as u64).div_ceil(16) as usize * 16;
                        let mut o = 0;
                        let x = fl(o, h);
                        o += al(h);
                        let blk = fl(o, h);
                        o += al(h);
                        let x2v = fl(o, h);
                        o += al(h);
                        let mo = fl(o, h);
                        o += al(h);
                        let hyper = fl(o, cfg.hc * h);
                        DEV_TAP
                            .lock()
                            .unwrap()
                            .push((position, pass, x, blk, x2v, mo, hyper));
                    }
                }
                let any_cold = (0..top_k).any(|j| words[2 * j] != u32::MAX);
                if t + 1 == ntok {
                    state.picks_prev[f] = picks.clone();
                } else if !resident_all && lfu_evict_on() {
                    arena.touch_picks(pl, &picks);
                }
                cold_slots[t].clear();
                cold_vec[t] = None;
                if !any_cold {
                    continue;
                }
                any_cold_in_frame = true;
                // Cold winners: admitted to the arena right away and computed
                // by the card at the head of the next chain; only what the
                // arena cannot take is completed on the host.
                let ta = std::time::Instant::now();
                let x2: Vec<f32> = bytes[x_off..x_off + cfg.hidden * 4]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                let mut jobs: Vec<(&crate::pipeline::DenseFfn, f32)> = Vec::new();
                let cold_list: Vec<(usize, f32)> = (0..top_k)
                    .filter_map(|j| {
                        let e = words[2 * j];
                        (e != u32::MAX && (e as usize) < layer.moe.experts.len())
                            .then(|| (e as usize, f32::from_bits(words[2 * j + 1])))
                    })
                    .collect();
                let eids: Vec<usize> = cold_list.iter().map(|&(e, _)| e).collect();
                if prof && !la_pred_prev.is_empty() {
                    pf.la_cold_total += eids.len();
                    let pred = &la_pred_prev[pl];
                    pf.la_hits += eids.iter().filter(|e| pred.contains(e)).count();
                }
                // into the arena when it has room (the next token then finds
                // them warm), the rest into this token slot's staging slots
                let slots = if cold_on_device {
                    let allow_defer = arena.staging > 0 && (t + 1) * top_k <= arena.staging;
                    let mut s = match pre_slots[t].take() {
                        Some(s) if s.len() == eids.len() => s,
                        _ => {
                            if lookahead_ask && !eids.is_empty() {
                                layer.ask(crate::moe_read::experts(&layer.moe, &eids));
                            }
                            arena.admit_many(
                                &model,
                                pl,
                                &eids,
                                &layer.expert_ids,
                                &picks,
                                allow_defer,
                                admit_min_seen,
                            )
                        }
                    };
                    if s.iter().any(Option::is_none) {
                        let rest: Vec<usize> = eids
                            .iter()
                            .zip(&s)
                            .filter(|(_, x)| x.is_none())
                            .map(|(&e, _)| e)
                            .collect();
                        let mut staged = arena
                            .stage_cold(&model, pl, t, &rest, &layer.expert_ids, top_k)
                            .into_iter();
                        for x in s.iter_mut().filter(|x| x.is_none()) {
                            *x = staged.next().flatten();
                        }
                    }
                    s
                } else {
                    vec![None; eids.len()]
                };
                for (&(e, wgt), slot) in cold_list.iter().zip(slots) {
                    match slot {
                        Some(sl) => cold_slots[t].push((sl, wgt)),
                        None => jobs.push((&layer.moe.experts[e], wgt)),
                    }
                }
                pf.admit += ta.elapsed();
                pf.cold_experts += cold_slots[t].len() + jobs.len();
                pf.cold_dev += cold_slots[t].len();
                if !jobs.is_empty() {
                    let tc = std::time::Instant::now();
                    // the card adds every winner's tube (`q4t_tube_*`)
                    cold_vec[t] = Some(crate::pipeline::moe_cold_experts_cpu_with(&jobs, &x2, pool, false));
                    pf.cold_cpu += tc.elapsed();
                }
                if check
                    && ntok == 1
                    && tap_layer() == Some(pl)
                    && position < 3
                    && let Some(cv) = cold_vec[t].as_ref()
                    && let Some(last) = DEV_TAP.lock().unwrap().last_mut()
                {
                    for (m, c) in last.5.iter_mut().zip(cv) {
                        *m += c;
                    }
                }
            }
            if let Some(tr) = trace_row {
                trace_frame(pos0, pl, ntok, top_k, &tr);
            }
            if any_cold_in_frame {
                pf.layers_with_cold += 1;
                miss_at = Some(f);
                break 'frames;
            }
        }
        match miss_at {
            Some(j) => {
                // frames after the miss did not run: the chain resumes there
                dev.discard(j + 1, hi);
                pf.aborted += hi - (j + 1);
                fi = j + 1;
            }
            None => {
                if let Some(lo) = logits_off {
                    let stride = lstride_out;
                    let read = |o: usize| -> Vec<f32> {
                        bytes[o..o + vocab_out * 4]
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .collect()
                    };
                    if greedy {
                        // the id alone came back: the caller commits it as the token
                        let Some(b) = bytes.get(lo..lo + 4) else {
                            failed = Some("greedy id readback");
                            break;
                        };
                        let id = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        if id as usize >= vocab_out {
                            failed = Some("greedy id out of the vocabulary");
                            break;
                        }
                        state.greedy_id = Some(id);
                        logits.clear();
                    } else if export {
                        let len = ntok * cfg.hc * cfg.hidden * 4;
                        state.hyper_got = bytes.get(lo..lo + len).map(|b| {
                            b.chunks_exact(4).map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
                        });
                    } else if snapshot {
                        if row_argmax {
                            let io = lo + (ntok * stride).div_ceil(16) * 16;
                            state.frame_ids = bytes.get(io..io + ntok * 4).map(|b| {
                                b.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
                            });
                        }
                        // the rows stay as the card wrote them: the round reads their argmax in place and turns
                        // only the row it samples from into floats
                        state.window_rows =
                            Some(WindowRows { bytes, lo, stride, vocab: vocab_out, rows: ntok });
                    } else {
                        let back = if frame_dbg { ntok } else { 1 };
                        *logits = read(lo + (back - 1) * stride);
                        if frame_verify {
                            let io = lo + (back * stride).div_ceil(16) * 16;
                            state.frame_ids = bytes.get(io..io + ntok * 4).map(|b| {
                                b.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
                            });
                        }
                        if frame_dbg {
                            // the host's argmax of every row (highest index on a tie, as the card's)
                            let host: Vec<(u32, f32, f32)> = (0..ntok)
                                .map(|r| {
                                    let row = read(lo + r * stride);
                                    let (mut bi, mut bv, mut second) = (0usize, f32::MIN, f32::MIN);
                                    for (i, &v) in row.iter().enumerate() {
                                        if v >= bv {
                                            second = bv;
                                            bv = v;
                                            bi = i;
                                        } else if v > second {
                                            second = v;
                                        }
                                    }
                                    (bi as u32, bv, bv - second)
                                })
                                .collect();
                            eprintln!(
                                "qwen4-frame-debug nt={ntok} card={:?} host={:?} margin={:?}",
                                state.frame_ids.as_deref().unwrap_or(&[]),
                                host.iter().map(|h| h.0).collect::<Vec<_>>(),
                                host.iter().map(|h| (h.2 * 100.0).round() / 100.0).collect::<Vec<_>>(),
                            );
                        }
                    }
                }
                fi = hi;
            }
        }
    }
    arena.flush_uploads();
    if let Some(why) = failed {
        return off(state, why);
    }
    // A token boundary never carries an injection: the next token reseeds
    // the hyper state from its embedding. (A chain that ends with the head
    // leaves the flag set by its layers; without this the next token's
    // first chain would inject this token's last MoE output.)
    dev.clear_pending();
    if !want_logits {
        logits.clear();
    }
    if !check {
        state.token_history.extend_from_slice(ids);
        state.pos = pos0 + ntok;
        if !lean {
            state.route_tokens += ntok;
            phi_dump(&state.route_hist, state.route_tokens, &mut state.phi_last, &mut state.phi_last_tokens);
        }
    }
    if let Some(d) = state.dev.as_mut() {
        d.pos = pos0 + ntok;
        // A prompt past the seal goes over to the far field (a verify window
        // waits for its accepted rows: `decode_spec_device` seals then).
        if !check && !snapshot && d.o1_seal_at().is_some_and(|at| pos0 + ntok >= at) {
            d.seal(&g, pos0 + ntok);
        }
    }
    // the head or the settle frame kept the last row's R
    state.r_last_pos = (frames_total > n && !export).then_some(pos0 + ntok - 1);
    // Every row but the last knows its next token: into the draft head's context, behind
    // the run staged above (queued behind this forward, nothing waits on it). A single
    // row (a plain decode step) has none of its own: its staged R waits for a batch.
    if end_fill
        && let (Some(head), Some(d)) = (state.mtp.as_mut(), state.dev.as_ref())
    {
        let hg = device_geom(cfg, &head.layer.moe, gu_q2);
        head.fill_from(globals, cfg, &hg, inv_freq, d, pos0, ids, ntok - 1);
    }
    if let (Some(pr), Ok(path)) = (
        state.profile.as_mut(),
        std::env::var("CMF_QWEN_PROFILE_SAVE"),
    ) {
        pr.tokens += ntok as u64;
        if pr.tokens % 32 < ntok as u64 {
            pr.save(&path);
        }
    }
    if prof {
        let store_line = arena
            .store
            .as_ref()
            .map(|s| s.report())
            .unwrap_or_default();
        let fill_ns = FILL_NS.swap(0, std::sync::atomic::Ordering::Relaxed);
        let fill_n = FILL_N.swap(0, std::sync::atomic::Ordering::Relaxed);
        let fills_wall = FILLS_WALL_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
        let store_line = match arena.tier.as_ref() {
            Some(t) => {
                use std::sync::atomic::Ordering::Relaxed;
                format!(
                    "{store_line} htier hits={} fills={} fill_sum={:.1}ms nofit={} online={} bg_fills={}",
                    t.hits.swap(0, Relaxed),
                    t.fills.swap(0, Relaxed),
                    t.fill_ns.swap(0, Relaxed) as f64 / 1e6,
                    t.misses.swap(0, Relaxed),
                    t.online(),
                    t.bg_fills.load(Relaxed)
                )
            }
            None => store_line,
        };
        let la_line = if pf.la_cold_total > 0 {
            format!(
                " lookahead={}/{} ({:.1}%)",
                pf.la_hits,
                pf.la_cold_total,
                100.0 * pf.la_hits as f64 / pf.la_cold_total as f64
            )
        } else {
            String::new()
        };
        eprintln!(
            "qwen4-device pos={position} ntok={ntok} total={:.1}ms encode={:.1}ms finish={:.1}ms wait={:.1}ms spin={:.1}ms post={:.1}ms ple={:.1}ms cold_cpu={:.1}ms admit={:.1}ms chains={} aborted_frames={} cold={} experts ({} on device) in {} layers fills={fill_n} fill_sum={:.1}ms fill_wall={fills_wall:.1}ms {store_line}{la_line}",
            t_token.elapsed().as_secs_f64() * 1e3,
            pf.encode.as_secs_f64() * 1e3,
            pf.finish.as_secs_f64() * 1e3,
            pf.wait.as_secs_f64() * 1e3,
            pf.spin.as_secs_f64() * 1e3,
            pf.post.as_secs_f64() * 1e3,
            pf.ple.as_secs_f64() * 1e3,
            pf.cold_cpu.as_secs_f64() * 1e3,
            pf.admit.as_secs_f64() * 1e3,
            pf.chains,
            pf.aborted,
            pf.cold_experts,
            pf.cold_dev,
            pf.layers_with_cold,
            fill_ns as f64 / 1e6,
        );
    }
    if prof && pf.gpu_last_end.is_some() {
        let mut line = format!("qwen4-ts pos={position} ntok={ntok}");
        for (name, v) in TS_NAMES.iter().zip(pf.gpu) {
            line.push_str(&format!(" {name}={:.2}", v / 1e6));
        }
        line.push_str(&format!(" busy={:.2} ms", pf.gpu[..16].iter().sum::<f64>() / 1e6));
        eprintln!("{line}");
    }
    if check && ntok == 1 {
        // The host path keeps its own state; run it on every token (its
        // caches must see the whole sequence) and compare the logits where
        // both produced them.
        let dev_logits = logits.clone();
        let mut host = Vec::new();
        state.device_off = true;
        forward_token(
            globals,
            layers,
            cfg,
            state,
            token_id,
            position,
            inv_freq,
            pool,
            &mut host,
            want_logits,
        );
        state.device_off = false;
        if let Some(tl) = tap_layer() {
            let dev_taps = std::mem::take(&mut *DEV_TAP.lock().unwrap());
            let host_taps = std::mem::take(&mut *TAP.lock().unwrap());
            for (pos, pass, x, blk, x2, mo, hyper) in &dev_taps {
                // the card's pass `pass` of the layer against the host's same pass: a stage's host tap carries
                // the pass in its name (`pass_label`)
                let find = |lab: &'static str| {
                    let lab = pass_label(lab, *pass);
                    host_taps
                        .iter()
                        .find(|(l, li, p, _)| *l == lab && *li == tl && p == pos)
                        .map(|(_, _, _, v)| v.as_slice())
                };
                if *pass > 0 {
                    eprintln!("qwen4-tap layer {tl} pass {pass} pos {pos}:");
                } else {
                    eprintln!("qwen4-tap layer {tl} pos {pos}:");
                }
                if let Some(h) = find("attn_in") {
                    tap_compare("attn_in", h, x);
                }
                if let Some(h) = find("attn_out") {
                    tap_compare("attn_out", h, blk);
                }
                if let Some(h) = find("post_attn") {
                    tap_compare("post_attn", h, hyper);
                }
                if let Some(h) = find("moe_in") {
                    tap_compare("moe_in", h, x2);
                }
                if let Some(h) = find("moe_out") {
                    tap_compare("moe_res", h, mo);
                }
            }
        }
        if !want_logits {
            return true;
        }
        let n = host.len().min(dev_logits.len());
        let mut max_abs = 0.0f32;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            max_abs = max_abs.max((host[i] - dev_logits[i]).abs());
            dot += host[i] as f64 * dev_logits[i] as f64;
            na += host[i] as f64 * host[i] as f64;
            nb += dev_logits[i] as f64 * dev_logits[i] as f64;
        }
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |a, (i, &x)| {
                    if x > a.1 { (i, x) } else { a }
                })
                .0
        };
        eprintln!(
            "qwen4-check pos={position} cos={:.6} max_abs={max_abs:.4} argmax host={} dev={}",
            dot / (na.sqrt() * nb.sqrt()).max(1e-30),
            argmax(&host),
            argmax(&dev_logits)
        );
        *logits = dev_logits;
    }
    true
}

/// A prompt chunk of several TROWS-token frames, layer by layer, on a card that cannot
/// hold every expert: each layer's whole bank is admitted once and runs every frame of the
/// chunk, the frames' cross-layer state (hyper rows, MoE output, inject weights) parked in
/// `Dev::stream_bank` between them. Nothing is read back and no winner is cold, so the
/// frames run the resident model's kernels; the card keeps one layer queued while the host
/// admits the next. False (nothing done) when the chunk does not qualify; a failure past
/// the first admission turns the device path off.
/// Prompt tokens a looped stack has streamed (the tests' look at which prompt path ran).
#[cfg(all(test, feature = "gpu"))]
static LOOP_STREAMED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Keep winners in the front of a transient run of slots. Do not reorder
/// the slots: returning the suffix to the free stack makes the next layer
/// pop exactly the same slots in exactly the same order as a full sweep.
#[cfg(feature = "gpu")]
fn compact_sweep(jobs: &mut [(usize, usize)], wanted: &[bool], slots: &mut [u32]) -> usize {
    let mut keep = 0;
    for i in 0..jobs.len() {
        let expert = jobs[i].1;
        if wanted[expert] {
            jobs[keep].1 = expert;
            slots[expert] = jobs[keep].0 as u32;
            keep += 1;
        } else {
            slots[expert] = u32::MAX;
        }
    }
    keep
}

/// The last column is the already pinned shared expert, not a routed ID.
/// Admit each winner once but keep every token's original rank order (and
/// therefore the exact order of its weighted sum).
#[cfg(feature = "gpu")]
fn remap_stream_winners(
    rows: &mut [u32],
    top_k: usize,
    ne: usize,
    shared: u32,
    fill: impl FnOnce(&[bool]) -> Option<Vec<u32>>,
) -> Option<()> {
    let stride = top_k + 1;
    if rows.is_empty() || rows.len() % stride != 0 || shared == u32::MAX {
        return None;
    }
    let mut wanted = vec![false; ne];
    for row in rows.chunks_exact(stride) {
        if row[top_k] != shared {
            return None;
        }
        for &id in &row[..top_k] {
            *wanted.get_mut(id as usize)? = true;
        }
    }
    let slots = fill(&wanted)?;
    for row in rows.chunks_exact_mut(stride) {
        for id in &mut row[..top_k] {
            *id = *slots.get(*id as usize).filter(|&&s| s != u32::MAX)?;
        }
    }
    Some(())
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn forward_stream_device(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    pos0: usize,
    inv_freq: &[f32],
    pool: Option<&Pool>,
) -> bool {
    use crate::gpu_wgpu::qwen4 as q4;
    use std::time::{Duration, Instant};
    let ntok = ids.len();
    if ntok <= q4::TMAX
        || state.device_off
        || state.split_cards.len() > 1
        || state.resident_all
        || state.verify_window
        || state.pos != pos0
        || state.profile.is_some()
        || state.dev.is_none()
        || state.gpu_pool.is_none()
        || q4::capture_on()
        || std::env::var_os("CMF_QWEN_DUMP_HYPER").is_some()
        || std::env::var("CMF_QWEN_DEVICE_CHECK").as_deref() == Ok("1")
        // (the prompt then goes through the frames of `forward_tokens_card`: the other path to compare with)
        || std::env::var("CMF_QWEN_STREAM").as_deref() == Ok("0")
    {
        return false;
    }
    let Some(first) = layers.first() else { return false };
    let Some(e0) = first.moe.experts.first() else { return false };
    let Some(model) = e0.gate_proj.model_arc() else { return false };
    let gu_q2 = e0.gate_proj.model_dtype() == Some(TensorDtype::Q2TiledP);
    let g = device_geom(cfg, &first.moe, gu_q2);
    // A looped stack streams its unrolled slots: a slot runs over every frame before the next slot, as a layer
    // does in a stock stack, with the slot's stack layer in the arena (a core layer is admitted once a pass).
    // The loop's act in front of a slot reads what an earlier slot's hook kept for the same rows, so each
    // frame's anchor and exit wait in the bank beside its hyper rows (`Dev::loop_swap`).
    let slots: Option<Vec<crate::qwen4_loop::DevSlot>> = globals.looped.as_ref().map(|a| a.device_slots(layers.len()));
    let n = slots.as_ref().map_or(layers.len(), Vec::len);
    if state.dev.as_ref().is_some_and(|d| d.slots() != n) {
        return false;
    }
    let phys = |f: usize| slots.as_ref().map_or(f, |s| s[f].phys);
    let frames: Vec<(usize, usize)> =
        (0..ntok).step_by(q4::TROWS).map(|a| (a, (ntok - a).min(q4::TROWS))).collect();
    if state.gpu_pool.as_ref().is_some_and(|a| a.staging_base < g.n_experts + layers.len() + 1) {
        return false;
    }
    let cs = q4::cold_stride(&g);
    let cap_bytes = (n * frames.len() * q4::TROWS * cs) as u64;
    {
        if let Err(e) = sync_wgpu_mrope(state.dev.as_mut().unwrap()) {
            tracing::warn!("qwen4 wgpu MRoPE sync failed: {e}");
            state.media_lost = true;
        }
        let dev = state.dev.as_mut().unwrap();
        if dev.o1.is_some() || !dev.stream_bank(&g, frames.len()) || !dev.route_cap_ensure(cap_bytes) {
            return false;
        }
        dev.gated = false;
    }
    let prof = std::env::var_os("CMF_QWEN_PROF").is_some();
    let t_all = Instant::now();
    // a chunk the previous call left running
    if let Some(p) = state.inflight.take()
        && p.wait().is_none()
    {
        state.device_off = true;
        return false;
    }
    {
        let dev = state.dev.as_ref().unwrap();
        let mut emb = vec![0.0f32; cfg.hidden];
        for (k, &(a, nt)) in frames.iter().enumerate() {
            for t in 0..nt {
                emb.fill(0.0);
                let id = ids[a + t] as usize;
                if id < globals.embed.rows() {
                    globals.embed.row_f32(id, &mut emb);
                    host_media_row(pos0 + a + t, &mut emb);
                }
                dev.seed_bank(k, t, &emb, cfg.hc);
            }
        }
    }
    let (mut t_admit, mut t_ple, mut t_enc, mut t_wait) = (Duration::ZERO, Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let (mut t_sub, mut waits, mut quick_waits) = (Duration::ZERO, 0usize, 0usize);
    // probes: a host pause before each layer's wait (does the card run while the host works?)
    // and the launch profile of every layer's first frame
    let lag_ms = std::env::var("CMF_QWEN_STREAM_LAG_MS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    let stream_dts = std::env::var("CMF_QWEN_STREAM_DTS").as_deref() == Ok("1") && q4::dts_on();
    if stream_dts {
        q4::dts_stream_line(None);
    }
    // With F_NOCACHE every unnecessary admission means an actual disk read.
    // A single prompt frame can keep its rows live and route before admission.
    // Larger prompts amortize the full-bank upload across their frames.
    // On M4 the extra readback stops paying for itself as picks approach
    // the whole bank. Count body rows only (the head and tail run separately).
    let selective = ntok <= 128 && frames.len() == 1 && slots.is_none() && !gu_q2
        && (g.n_experts, g.hidden, g.inter) == (256, 2048, 512)
        && state.gpu_pool.as_ref().is_some_and(|a| a.pin.is_empty() && a.store.as_ref().is_some_and(|s| s.is_nocache()))
        && q4::can_split_route()
        && std::env::var("CMF_QWEN_STREAM_SPARSE").as_deref() != Ok("0");
    let identity: Vec<u32> = if selective { (0..g.n_experts as u32).collect() } else { Vec::new() };
    let fill_n0 = FILL_N.load(std::sync::atomic::Ordering::Relaxed);
    let mut prev: Option<wgpu::SubmissionIndex> = None;
    let mut failed: Option<&'static str> = None;
    'layers: for f in 0..n {
        let pl = phys(f);
        let layer = &layers[pl];
        let Some(ix) = layer.idx.as_ref() else {
            failed = Some("layer index");
            break;
        };
        let Some(w) = device_layer_w(layer, ix) else {
            failed = Some("layer weights");
            break;
        };
        let arena = state.gpu_pool.as_mut().unwrap();
        arena.hold_layers = [None, None];
        let ta = Instant::now();
        // While free slots remain, this layer's uploads normally survive:
        // keep overlapping them with the GPU instead of waiting for picks.
        let split = selective && f + 1 < n && arena.free.len() < g.n_experts;
        let full;
        let (remap, shared_slot) = if split {
            // Shared experts are pinned at device setup. The routed slots
            // need not exist until this frame has its picks.
            let Some(&shared) = arena.shared_slot.get(pl).filter(|&&s| s != u32::MAX) else {
                failed = Some("missing pinned shared expert");
                break;
            };
            (identity.as_slice(), shared)
        } else if let Some((map, shared)) = arena.ensure_layer(&model, pl, &layer.expert_ids, layer.shared_ids, None) {
            full = map;
            (full.as_slice(), shared)
        } else {
            failed = Some("the arena cannot hold a layer's experts");
            break;
        };
        if f + 1 < n
            && std::env::var("CMF_QWEN_LOOKAHEAD").as_deref() == Ok("1")
            && let Some(store) = arena.store.as_ref()
            && store.io_mode() == crate::expert_store::IoMode::Pread
            && !store.is_nocache()
        {
            let next_pl = phys(f + 1);
            let next_base = next_pl * g.n_experts;
            let cold_next: Vec<usize> = (0..g.n_experts)
                .filter(|&e| {
                    next_base + e < arena.slot_for.len()
                        && arena.slot_for[next_base + e] == u32::MAX
                })
                .collect();
            if !cold_next.is_empty() {
                store.rdadvise_experts(next_pl, &cold_next);
            }
        }
        t_admit += ta.elapsed();
        let tp = Instant::now();
        let rows = if layer.ple.is_some() {
            ple_rows_of(layers, cfg, &state.token_history, ids, pool, Some(pl)).swap_remove(pl)
        } else {
            Vec::new()
        };
        t_ple += tp.elapsed();
        let act = slots.as_ref().map(|s| s[f]).filter(|s| s.acts());
        let dev = state.dev.as_mut().unwrap();
        for (k, &(a, nt)) in frames.iter().enumerate() {
            let te = Instant::now();
            let Some(mut enc) = q4::new_encoder("qwen4-stream") else {
                failed = Some("encoder");
                break 'layers;
            };
            let dts = stream_dts && k == 0;
            if dts {
                q4::dts_reset();
            }
            if (!selective || f == 0) && !dev.stream_swap(&mut enc, &g, k, nt, false, f > 0) {
                failed = Some("bank");
                break 'layers;
            }
            let ple: &[Vec<f32>] = if rows.is_empty() { &[] } else { &rows[a..a + nt] };
            // The hook lands the block the slot before left pending itself, so the layer is encoded with
            // nothing pending (as in `forward_tokens_card`). The anchor's slot has nothing parked yet: its
            // hook writes the anchor half, and the exit half is written by the entry that first reads it.
            let mut inject_layer = f > 0;
            if let Some(slot) = act {
                if (!slot.anchor && !dev.loop_swap(&mut enc, k, nt, false))
                    || !q4::encode_loop_hook(&mut enc, dev, &g, f, slot, f > 0, nt)
                    || !dev.loop_swap(&mut enc, k, nt, true)
                {
                    failed = Some("loop hook declined");
                    break 'layers;
                }
                inject_layer = false;
            }
            let blocked_before = t_admit + t_wait;
            let mut admit = |ids: &mut [u32], waited: Duration| {
                t_wait += waited;
                waits += 1;
                quick_waits += usize::from(waited < Duration::from_micros(300));
                remap_stream_winners(ids, g.top_k, g.n_experts, shared_slot, |wanted| {
                    let t = Instant::now();
                    let (map, shared) = arena.ensure_layer(&model, pl, &layer.expert_ids, layer.shared_ids, Some(wanted))?;
                    t_admit += t.elapsed();
                    (shared == shared_slot).then_some(map)
                })
            };
            if q4::encode_layer_with_admission(
                &mut enc, dev, &model, &g, &w, f, pos0 + a, nt, inv_freq, remap, shared_slot, ple, inject_layer, false,
                if split { Some(q4::RouteSplit::Admit(&mut admit)) } else { None },
            ).is_none() {
                failed = Some("layer frame declined");
                break 'layers;
            }
            // the next layer adds this MoE output itself (`inject_prev`)
            dev.clear_pending();
            dev.route_cap_copy(&mut enc, &g, ((f * frames.len() + k) * q4::TROWS * cs) as u64, nt);
            // No intervening frame overwrites hyper, MO or the injection
            // weights. Save the final state for the MTP head's fill pass.
            if (!selective || f + 1 == n) && !dev.stream_swap(&mut enc, &g, k, nt, true, true) {
                failed = Some("bank");
                break 'layers;
            }
            if dts {
                q4::dts_flush(&mut enc);
            }
            let cb = q4::finish_frame(enc);
            t_enc += te.elapsed().saturating_sub(t_admit + t_wait - blocked_before);
            let ts = Instant::now();
            let uploads = if k == 0 { arena.take_uploads() } else { None };
            let Some(idx) = q4::submit_indexed(uploads, cb) else {
                failed = Some("submit");
                break 'layers;
            };
            dev.commit(f);
            t_sub += ts.elapsed();
            if dts {
                // the marks are read before the next frame reuses the query set
                if !q4::wait_submission(idx.clone()) {
                    failed = Some("wait");
                    break 'layers;
                }
                q4::dts_take();
            }
            // A selective frame has already waited for the earlier layer
            // when reading this one's routes. Only the last submit remains.
            if k + 1 == frames.len()
                && let Some(p) = prev.replace(idx)
                && !split
            {
                if lag_ms > 0 {
                    std::thread::sleep(Duration::from_millis(lag_ms));
                }
                // the card holds this layer while the host admits the next
                let tw = Instant::now();
                if !q4::wait_submission(p) {
                    failed = Some("wait");
                    break 'layers;
                }
                let w = tw.elapsed();
                waits += 1;
                quick_waits += usize::from(w < Duration::from_micros(300));
                t_wait += w;
            }
        }
        // (the host tier gets its slots back only once the card ran every copy: at the end)
        state.gpu_pool.as_mut().unwrap().rearm_uploads();
    }
    if let Some(p) = prev.take() {
        let tw = Instant::now();
        if !q4::wait_submission(p) && failed.is_none() {
            failed = Some("wait");
        }
        t_wait += tw.elapsed();
    }
    if let Some(a) = state.gpu_pool.as_mut() {
        a.uploads_done();
        a.flush_uploads();
    }
    if stream_dts {
        q4::dts_stream_line(Some(&format!("qwen4-stream-dts pos={pos0} ntok={ntok}")));
    }
    if let Some(why) = failed {
        tracing::warn!("qwen4 device path off: streamed prompt: {why}");
        state.device_off = true;
        return false;
    }
    let dev = state.dev.as_mut().unwrap();
    dev.clear_pending();
    dev.pos = pos0 + ntok;
    // every frame's winners into the sequence's routing
    let tr = Instant::now();
    if let Some(bytes) = dev.route_cap_read(cap_bytes) {
        let k_top = g.top_k;
        for f in 0..n {
            for (k, &(_, nt)) in frames.iter().enumerate() {
                for t in 0..nt {
                    let base = ((f * frames.len() + k) * q4::TROWS + t) * cs;
                    let picks: Vec<usize> = (0..k_top)
                        .filter_map(|j| {
                            let o = base + 4 * (2 * k_top + 2 * j);
                            let e = u32::from_le_bytes(bytes.get(o..o + 4)?.try_into().ok()?);
                            (e != u32::MAX && (e as usize) < g.n_experts).then_some(e as usize)
                        })
                        .collect();
                    // (a core layer's routing is counted once a pass, as the frames of a decode step count it)
                    note_route(&mut state.route_hist, layers.len(), g.n_experts, phys(f), &picks);
                }
            }
        }
        state.route_tokens += ntok;
        phi_dump(&state.route_hist, state.route_tokens, &mut state.phi_last, &mut state.phi_last_tokens);
    }
    let t_route = tr.elapsed();
    // The draft head's context (`MtpHead::fill_from`): the frames' rows wait in the bank
    // without the last layer's MoE output, so each comes back, takes it
    // (`q4::encode_settle`) and goes to the head, frame by frame; the chunk's last R is
    // kept for the forward after it. Nothing here runs the backbone's layers again, and
    // the backbone reads none of it (the next forward seeds its rows from the embedding).
    let r_prev = state.r_last_pos.take();
    let t_fill = Instant::now();
    if let Some(head) = state.mtp.as_mut().filter(|h| h.fill_ready()) {
        let hg = device_geom(cfg, &head.layer.moe, gu_q2);
        // the stream itself keeps no R: the backbone's last one is still the forward
        // before's, staged ahead of the first frame's rows
        if pos0 > 0 && r_prev == Some(pos0 - 1) {
            head.stage_lead(globals, cfg, &hg, inv_freq, dev, pos0 - 1, ids[0]);
        }
        for (k, &(a, nt)) in frames.iter().enumerate() {
            let last = k + 1 == frames.len();
            let Some(mut enc) = q4::new_encoder("qwen4-stream-settle") else { break };
            let merge = q4::merge_guard(&enc);
            if !dev.stream_swap(&mut enc, &g, k, nt, false, true) || !q4::encode_settle(&mut enc, dev, &g, nt) {
                break;
            }
            if last {
                dev.keep_r(&mut enc, nt - 1);
            }
            drop(merge);
            q4::submit_only(enc);
            if last {
                state.r_last_pos = Some(pos0 + ntok - 1);
            }
            head.fill_from(globals, cfg, &hg, inv_freq, dev, pos0 + a, &ids[a..], nt - usize::from(last));
        }
    }
    let t_fill = t_fill.elapsed();
    state.token_history.extend_from_slice(ids);
    state.pos = pos0 + ntok;
    #[cfg(test)]
    if slots.is_some() {
        LOOP_STREAMED.fetch_add(ntok, std::sync::atomic::Ordering::Relaxed);
    }
    if prof {
        eprintln!(
            "qwen4-stream draft-head fill encoded in {:.1}ms",
            t_fill.as_secs_f64() * 1e3
        );
        eprintln!(
            "qwen4-stream routing read in {:.1}ms",
            t_route.as_secs_f64() * 1e3
        );
        eprintln!(
            "qwen4-stream pos={pos0} ntok={ntok} frames={} total={:.1}ms admit={:.1}ms ple={:.1}ms encode={:.1}ms wait={:.1}ms fills={} submit={:.1}ms quick_waits={quick_waits}/{waits}",
            frames.len(),
            t_all.elapsed().as_secs_f64() * 1e3,
            t_admit.as_secs_f64() * 1e3,
            t_ple.as_secs_f64() * 1e3,
            t_enc.as_secs_f64() * 1e3,
            t_wait.as_secs_f64() * 1e3,
            FILL_N.load(std::sync::atomic::Ordering::Relaxed) - fill_n0,
            t_sub.as_secs_f64() * 1e3,
        );
    }
    true
}

/// Count one token's winners of layer `f` into `hist` (`[layers][experts]`, sized on
/// first use).
#[cfg(feature = "gpu")]
fn note_route(hist: &mut Vec<u32>, n_layers: usize, ne: usize, f: usize, picks: &[usize]) {
    if hist.len() != n_layers * ne {
        *hist = vec![0; n_layers * ne];
    }
    for &e in picks {
        if let Some(c) = hist.get_mut(f * ne + e) {
            *c = c.saturating_add(1);
        }
    }
}

/// `CMF_QWEN_PHI_DUMP=<file>`: every `CMF_QWEN_PHI_WINDOW` tokens (default 128, at
/// frame granularity) append the window's routing counts, `[layers][experts]` u32 LE —
/// the rows `cortiq qwen-packs` fits a pack's topology on.
#[cfg(feature = "gpu")]
fn phi_dump(hist: &[u32], tokens: usize, last: &mut Vec<u32>, last_tokens: &mut usize) {
    let Ok(path) = std::env::var("CMF_QWEN_PHI_DUMP") else { return };
    let w = std::env::var("CMF_QWEN_PHI_WINDOW").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(128).max(1);
    if tokens < *last_tokens + w || hist.is_empty() {
        return;
    }
    if last.len() != hist.len() {
        *last = vec![0; hist.len()];
    }
    let mut row = Vec::with_capacity(hist.len() * 4);
    for (h, l) in hist.iter().zip(last.iter()) {
        row.extend_from_slice(&h.saturating_sub(*l).to_le_bytes());
    }
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = f.write_all(&row);
    }
    last.copy_from_slice(hist);
    *last_tokens = tokens;
}

/// `CMF_QWEN_ROUTE_ROWS=<prefix>`: one row per request phase, appended to `<prefix>.prompt`
/// (at the prompt's end) or `<prefix>.gen` (at the next prompt or reset): the phase's
/// token count, then its `[layers][experts]` winner counts, u32 LE.
#[cfg(feature = "gpu")]
fn route_row(kind: &str, hist: &[u32], tokens: usize, snap: &mut Vec<u32>, snap_tokens: &mut usize) {
    let Ok(prefix) = std::env::var("CMF_QWEN_ROUTE_ROWS") else { return };
    if hist.is_empty() {
        return;
    }
    if snap.len() != hist.len() {
        *snap = vec![0; hist.len()];
    }
    let mut row = Vec::with_capacity(hist.len() * 4 + 4);
    row.extend_from_slice(&(tokens.saturating_sub(*snap_tokens) as u32).to_le_bytes());
    for (h, s) in hist.iter().zip(snap.iter()) {
        row.extend_from_slice(&h.saturating_sub(*s).to_le_bytes());
    }
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{prefix}.{kind}")) {
        let _ = f.write_all(&row);
    }
    snap.copy_from_slice(hist);
    *snap_tokens = tokens;
}

/// `CMF_QWEN_ROUTE_TRACE=<file>`: every decode frame's winners (a frame = one layer of a
/// window of at most TMAX tokens): pos0 u32, layer u16, ntok u16, then ntok × top_k
/// expert ids u16 (u16::MAX: none), LE — what an arena policy is replayed on.
#[cfg(feature = "gpu")]
static ROUTE_TRACE: std::sync::Mutex<Option<std::io::BufWriter<std::fs::File>>> = std::sync::Mutex::new(None);

#[cfg(feature = "gpu")]
fn trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CMF_QWEN_ROUTE_TRACE").is_some())
}

#[cfg(feature = "gpu")]
fn trace_frame(pos0: usize, layer: usize, ntok: usize, top_k: usize, picks: &[u16]) {
    use std::io::Write;
    let mut g = ROUTE_TRACE.lock().unwrap();
    if g.is_none() {
        let Ok(path) = std::env::var("CMF_QWEN_ROUTE_TRACE") else { return };
        match std::fs::OpenOptions::new().create(true).append(true).open(path) {
            Ok(f) => *g = Some(std::io::BufWriter::with_capacity(1 << 20, f)),
            Err(_) => return,
        }
    }
    let w = g.as_mut().unwrap();
    let mut rec = Vec::with_capacity(8 + ntok * top_k * 2);
    rec.extend_from_slice(&(pos0 as u32).to_le_bytes());
    rec.extend_from_slice(&(layer as u16).to_le_bytes());
    rec.extend_from_slice(&(ntok as u16).to_le_bytes());
    for &p in picks.iter().take(ntok * top_k) {
        rec.extend_from_slice(&p.to_le_bytes());
    }
    let _ = w.write_all(&rec);
}

/// A request boundary in the trace: pos0 = u32::MAX, layer 1 = a prompt starts, 2 = its decode starts.
#[cfg(feature = "gpu")]
fn trace_mark(kind: u16) {
    if trace_on() {
        trace_frame(u32::MAX as usize, kind as usize, 0, 0, &[]);
    }
}

#[cfg(feature = "gpu")]
fn trace_flush() {
    use std::io::Write;
    if let Some(w) = ROUTE_TRACE.lock().unwrap().as_mut() {
        let _ = w.flush();
    }
}

/// Expert packs (`CMF_QWEN_PACKS=<dir>`): narrow bundles of experts, one per task
/// (rust, web, python, php, …), each a routing profile of its task's text, chosen per
/// request by the patent-1 resonance router: every pack keeps an isolated topology (a
/// mean and principal rows, `router::fit_descriptor`) of its own routing signature φ,
/// and the prompt goes to the pack whose topology reconstructs its φ best (argmin
/// reconstruction error). φ is the model's own routing of the prompt: the winner counts
/// of the first `phi_layers` layers, each layer a distribution, the whole unit-normed.
#[cfg(feature = "gpu")]
struct PackSet {
    phi_layers: usize,
    names: Vec<String>,
    subs: Vec<(Vec<f32>, Vec<f32>, usize)>,
    profiles: Vec<ExpertProfile>,
}

#[cfg(feature = "gpu")]
impl PackSet {
    fn load(n_layers: usize, ne: usize) -> Option<Self> {
        let dir = std::env::var("CMF_QWEN_PACKS").ok()?;
        let path = std::path::Path::new(&dir).join("router.json");
        let v: serde_json::Value = match std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()) {
            Some(v) => v,
            None => {
                // no topologies: the packs are chosen by name only (`CMF_QWEN_TASK_HINT`)
                let mut set = PackSet { phi_layers: 0, names: Vec::new(), subs: Vec::new(), profiles: Vec::new() };
                let mut files: Vec<_> = std::fs::read_dir(&dir).ok()?.flatten().map(|e| e.path()).collect();
                files.sort();
                for p in files {
                    let Some(name) = p.file_name().and_then(|s| s.to_str()).and_then(|s| s.strip_suffix(".profile")) else {
                        continue;
                    };
                    if let Some(pr) = ExpertProfile::load(&p.to_string_lossy(), n_layers, ne) {
                        set.names.push(name.to_string());
                        set.profiles.push(pr);
                    }
                }
                if set.names.is_empty() {
                    tracing::warn!("qwen4 packs: {} unreadable and no profiles", path.display());
                    return None;
                }
                return Some(set);
            }
        };
        let phi_layers = v["phi_layers"].as_u64()? as usize;
        let mut set = PackSet { phi_layers, names: Vec::new(), subs: Vec::new(), profiles: Vec::new() };
        for p in v["packs"].as_array()? {
            let name = p["name"].as_str()?.to_string();
            let d = &p["descriptor"];
            let rank = d["rank"].as_u64()? as usize;
            let mean = crate::router::decode_f16(d["mean"].as_str()?)?;
            let basis = crate::router::decode_f16(d["basis"].as_str()?)?;
            let dim = phi_layers * ne;
            let prof = ExpertProfile::load(&std::path::Path::new(&dir).join(format!("{name}.profile")).to_string_lossy(), n_layers, ne);
            match prof {
                Some(pr) if mean.len() == dim && basis.len() == rank * dim => {
                    set.names.push(name);
                    set.subs.push((mean, basis, rank));
                    set.profiles.push(pr);
                }
                _ => tracing::warn!("qwen4 packs: pack {name} skipped (profile or topology does not fit this model)"),
            }
        }
        (!set.names.is_empty()).then_some(set)
    }

    /// `CMF_QWEN_TASK_HINT` as `label=weight,…` (two or more known labels): the packs and
    /// their weights, summing to 1.
    fn hint_weights(&self) -> Option<Vec<(usize, f32)>> {
        let text = std::fs::read_to_string(std::env::var("CMF_QWEN_TASK_HINT").ok()?).ok()?;
        let mut w: Vec<(usize, f32)> = text
            .trim()
            .split(',')
            .filter_map(|kv| {
                let (k, v) = kv.split_once('=')?;
                let i = self.names.iter().position(|n| n == k.trim())?;
                Some((i, v.trim().parse::<f32>().ok()?.max(0.0)))
            })
            .collect();
        let s: f32 = w.iter().map(|x| x.1).sum();
        if w.len() < 2 || s <= 0.0 {
            return None;
        }
        w.iter_mut().for_each(|x| x.1 /= s);
        Some(w)
    }

    /// The pack whose topology reconstructs φ best, and every pack's error.
    fn decide(&self, hist: &[u32], ne: usize) -> Option<(usize, Vec<f32>)> {
        // a task named from outside (a text router: `CMF_QWEN_TASK_HINT=<file>` holds the label)
        if let Some(label) = std::env::var("CMF_QWEN_TASK_HINT").ok().and_then(|p| std::fs::read_to_string(p).ok())
            && let Some(i) = self.names.iter().position(|n| n == label.trim())
        {
            return Some((i, Vec::new()));
        }
        if let Some(w) = self.hint_weights()
            && let Some(&(i, _)) = w.iter().max_by(|a, b| a.1.total_cmp(&b.1))
        {
            return Some((i, Vec::new()));
        }
        if self.subs.is_empty() {
            return None;
        }
        let phi = route_phi(hist, ne, self.phi_layers)?;
        let errs: Vec<f32> = self.subs.iter().map(|(m, b, r)| crate::router::recon_error(&phi, m, b, *r)).collect();
        let best = errs.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1))?.0;
        Some((best, errs))
    }
}

/// φ of a routing histogram: the first `layers` layers' winner distributions, unit-normed.
fn route_phi(hist: &[u32], ne: usize, layers: usize) -> Option<Vec<f32>> {
    if hist.len() < layers * ne || layers == 0 {
        return None;
    }
    let mut phi = Vec::with_capacity(layers * ne);
    for l in 0..layers {
        let row = &hist[l * ne..(l + 1) * ne];
        let s = row.iter().map(|&c| c as f32).sum::<f32>().max(1.0);
        phi.extend(row.iter().map(|&c| c as f32 / s));
    }
    let n = phi.iter().map(|v| v * v).sum::<f32>().sqrt();
    if n <= 0.0 {
        return None;
    }
    phi.iter_mut().for_each(|v| *v /= n);
    Some(phi)
}

/// The expert core of `CMF_QWEN_CORE=<profile>` (`[layer] -> experts` with a nonzero
/// count), read once.
#[cfg(feature = "gpu")]
fn core_set(n_layers: usize, ne: usize) -> Option<Vec<Vec<usize>>> {
    static CORE: std::sync::OnceLock<Option<Vec<Vec<usize>>>> = std::sync::OnceLock::new();
    CORE.get_or_init(|| {
        let path = std::env::var("CMF_QWEN_CORE").ok()?;
        let Some(p) = ExpertProfile::load(&path, n_layers, ne) else {
            tracing::warn!("qwen4 core: {path} does not fit this model");
            return None;
        };
        let core: Vec<Vec<usize>> =
            (0..n_layers).map(|l| (0..ne).filter(|&e| p.counts[l * ne + e] > 0).collect()).collect();
        eprintln!("qwen4-core: {} experts pinned ({} a layer on average)", core.iter().map(Vec::len).sum::<usize>(), core.iter().map(Vec::len).sum::<usize>() / n_layers.max(1));
        Some(core)
    })
    .clone()
}

/// The prompt has run: on a card that cannot hold every expert, the arena is refilled
/// with the narrow bundle this request needs — the chosen pack's experts blended with
/// the prompt's own routing (`CMF_QWEN_PACK_MIX`, the prompt's share, default 0.5; 1
/// without packs). Each layer gets the same share of the arena, ranked by score.
/// Without packs the arena stays as the prompt left it unless `CMF_QWEN_SELF_PACK=1`, as
/// on CUDA: the refill drops every resident expert a short prompt did not route to, and
/// the next request reads them back (Qwen4-35B-A3B on a 24 GB M4: a 116-token prompt's
/// first token 27 s with it, 3.8 s without; decode 7.1 and 9.5 tok/s).
#[cfg(feature = "gpu")]
fn prompt_done(layers: &[Layer], state: &mut State) {
    route_row("prompt", &state.route_hist, state.route_tokens, &mut state.row_snap, &mut state.row_snap_tokens);
    state.row_gen = true;
    trace_mark(2);
    if let Some(a) = state.gpu_pool.as_mut() {
        a.sweep_clear();
    }
    if state.resident_all || state.device_off || state.gpu_pool.is_none() || state.route_tokens == 0 {
        return;
    }
    let Some(model) = layers.first().and_then(|l| l.moe.experts.first()).and_then(|e| e.gate_proj.model_arc()) else {
        return;
    };
    let n = layers.len();
    let ne = state.gpu_pool.as_ref().unwrap().n_experts;
    if state.route_hist.len() != n * ne {
        return;
    }
    if state.packs.is_none() {
        state.packs = Some(PackSet::load(n, ne));
    }
    let t0 = std::time::Instant::now();
    let packs = state.packs.as_ref().unwrap().as_ref();
    let choice = packs.and_then(|p| p.decide(&state.route_hist, ne));
    if packs.is_none() && std::env::var("CMF_QWEN_SELF_PACK").as_deref() != Ok("1") {
        return;
    }
    let mix: f32 = match choice {
        None => 1.0,
        Some(_) => std::env::var("CMF_QWEN_PACK_MIX").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5f32).clamp(0.0, 1.0),
    };
    // the chosen pack, or several close tasks at once (`CMF_QWEN_TASK_HINT` holding
    // `label=weight,label=weight`: the text router's probabilities), each a per-layer share
    let weighted: Vec<(usize, f32)> = match packs.and_then(PackSet::hint_weights) {
        Some(w) => w,
        None => choice.as_ref().map(|(i, _)| vec![(*i, 1.0)]).unwrap_or_default(),
    };
    // per layer: experts by blended share, then round-robin over the layers by rank
    let mut per_layer: Vec<Vec<(f32, usize)>> = Vec::with_capacity(n);
    for l in 0..n {
        let h = &state.route_hist[l * ne..(l + 1) * ne];
        let hs = h.iter().map(|&c| c as f32).sum::<f32>().max(1.0);
        let mut pk = vec![0f32; ne];
        for &(i, w) in &weighted {
            let row = &packs.unwrap().profiles[i].counts[l * ne..(l + 1) * ne];
            let ps = row.iter().map(|&c| c as f32).sum::<f32>().max(1.0);
            for (p, &c) in pk.iter_mut().zip(row) {
                *p += w * c as f32 / ps;
            }
        }
        let mut v: Vec<(f32, usize)> = (0..ne)
            .map(|e| {
                let own = h[e] as f32 / hs;
                (mix * own + (1.0 - mix) * pk[e], e)
            })
            .filter(|&(sc, _)| sc > 0.0)
            .collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        per_layer.push(v);
    }
    // the expert core every task shares (`CMF_QWEN_CORE=<profile>`: its nonzero experts)
    // stays in the arena for good and leads the ranking; the request loads the rest
    let core = core_set(n, ne);
    let mut ranked: Vec<(usize, usize)> = Vec::new();
    if let Some(c) = core.as_ref() {
        for (l, row) in c.iter().enumerate() {
            ranked.extend(row.iter().map(|&e| (l, e)));
        }
    }
    let in_core = |l: usize, e: usize| core.as_ref().is_some_and(|c| c[l].contains(&e));
    let mut cursor = vec![0usize; n];
    for _ in 0..ne {
        for (l, v) in per_layer.iter().enumerate() {
            while let Some(&(_, e)) = v.get(cursor[l]) {
                cursor[l] += 1;
                if !in_core(l, e) {
                    ranked.push((l, e));
                    break;
                }
            }
        }
    }
    let triples: Vec<Vec<(usize, usize, usize)>> = layers.iter().map(|l| l.expert_ids.clone()).collect();
    let arena = state.gpu_pool.as_mut().unwrap();
    if let Some(c) = core.as_ref()
        && !state.core_pinned
    {
        arena.set_pins(c);
        state.core_pinned = true;
    }
    let (evicted, admitted) = arena.repack(&model, &ranked, &triples);
    arena.flush_uploads();
    // every layer must hold its top_k for a masked ranking
    let k_top = layers[0].moe.top_k;
    let enough = (0..n).all(|l| arena.occupancy.get(l).copied().unwrap_or(0) > k_top);
    if std::env::var("CMF_QWEN_MASK").as_deref() == Ok("1") && enough {
        state.masked = true;
        if let Some(d) = state.dev.as_mut() {
            d.set_masked(true);
        }
    }
    let name = choice.as_ref().map_or("prompt routing", |(i, _)| packs.unwrap().names[*i].as_str());
    tracing::info!(
        "qwen4 packs: {name} for this request ({} prompt tokens, prompt share {mix}), {evicted} experts out, {admitted} in, {:.0} ms",
        state.route_tokens,
        t0.elapsed().as_secs_f64() * 1e3
    );
    if std::env::var_os("CMF_QWEN_PROF").is_some() || std::env::var_os("CMF_QWEN_PACK_LOG").is_some() {
        let errs = choice.as_ref().map(|(_, e)| {
            packs.unwrap().names.iter().zip(e).map(|(nm, x)| format!("{nm}={x:.4}")).collect::<Vec<_>>().join(" ")
        });
        eprintln!(
            "qwen4-pack {name} tokens={} mix={mix} out={evicted} in={admitted} {:.0}ms errors: {}",
            state.route_tokens,
            t0.elapsed().as_secs_f64() * 1e3,
            errs.unwrap_or_default()
        );
    }
}

/// Fit the packs' router (`cortiq qwen-packs`): `dir` holds per pack `<name>.phi` (the
/// windows `CMF_QWEN_PHI_DUMP` wrote over that task's text) and `<name>.profile`. Each
/// pack's topology is fitted on its own windows alone (summed `blocks` at a time, so short
/// and long prompts are both seen), the last ones held out; `router.json` gets written
/// and the report holds the held-out argmin accuracy per pack.
pub fn fit_packs(dir: &str, phi_layers: usize, rank: usize, blocks: &[usize]) -> Result<String, String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| format!("{dir}: {e}"))?
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".phi")).map(str::to_string))
        .collect();
    names.sort();
    if names.is_empty() {
        return Err(format!("{dir}: no <name>.phi files"));
    }
    let mut report = String::new();
    let mut packs = Vec::new();
    let mut holds: Vec<(usize, Vec<Vec<f32>>)> = Vec::new();
    for (pi, name) in names.iter().enumerate() {
        let prof = std::fs::read(format!("{dir}/{name}.profile")).map_err(|e| format!("{name}.profile: {e}"))?;
        if prof.len() < 32 || &prof[..8] != b"CMFQ4PF\0" {
            return Err(format!("{name}.profile is not a routing profile"));
        }
        let rd = |o: usize| u64::from_le_bytes(prof[o..o + 8].try_into().unwrap()) as usize;
        let (nl, ne) = (rd(8), rd(16));
        let raw = std::fs::read(format!("{dir}/{name}.phi")).map_err(|e| format!("{name}.phi: {e}"))?;
        let w = nl * ne * 4;
        if raw.len() < w || raw.len() % w != 0 {
            return Err(format!("{name}.phi: not whole {nl}x{ne} rows"));
        }
        let rows: Vec<Vec<u32>> = raw
            .chunks_exact(w)
            .map(|r| r.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
            .collect();
        let mut phis: Vec<Vec<f32>> = Vec::new();
        for &b in blocks {
            for grp in rows.chunks(b.max(1)) {
                if grp.len() < b.max(1) {
                    continue;
                }
                let mut sum = vec![0u32; nl * ne];
                for r in grp {
                    for (s, &v) in sum.iter_mut().zip(r) {
                        *s += v;
                    }
                }
                if let Some(p) = route_phi(&sum, ne, phi_layers) {
                    phis.push(p);
                }
            }
        }
        let d = crate::router::fit_descriptor(&phis, phi_layers, rank).ok_or(format!("{name}: too few windows ({})", phis.len()))?;
        let hold = d.holdout.as_deref().and_then(crate::router::decode_f16).unwrap_or_default();
        let dim = phi_layers * ne;
        holds.push((pi, hold.chunks_exact(dim).map(|c| c.to_vec()).collect()));
        report.push_str(&format!("{name}: {} windows ({} raw), rank {}\n", phis.len(), rows.len(), d.rank));
        packs.push(serde_json::json!({ "name": name, "descriptor": d, "windows": phis.len() }));
    }
    // held-out argmin over every pack's topology, as decided at run time
    let subs: Vec<(Vec<f32>, Vec<f32>, usize)> = packs
        .iter()
        .map(|p| {
            let d = &p["descriptor"];
            (
                crate::router::decode_f16(d["mean"].as_str().unwrap_or("")).unwrap_or_default(),
                crate::router::decode_f16(d["basis"].as_str().unwrap_or("")).unwrap_or_default(),
                d["rank"].as_u64().unwrap_or(1) as usize,
            )
        })
        .collect();
    let (mut ok, mut tot) = (0usize, 0usize);
    for (pi, hs) in &holds {
        let mut right = 0;
        let mut confused: std::collections::BTreeMap<&str, usize> = Default::default();
        for h in hs {
            let errs: Vec<f32> = subs.iter().map(|(m, b, r)| crate::router::recon_error(h, m, b, *r)).collect();
            let best = errs.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0).unwrap_or(0);
            if best == *pi {
                right += 1;
            } else {
                *confused.entry(names[best].as_str()).or_default() += 1;
            }
        }
        ok += right;
        tot += hs.len();
        report.push_str(&format!("held-out {}: {right}/{} {:?}\n", names[*pi], hs.len(), confused));
    }
    report.push_str(&format!("held-out total: {ok}/{tot}\n"));
    let out = serde_json::json!({ "phi_layers": phi_layers, "rank": rank, "blocks": blocks, "packs": packs });
    std::fs::write(format!("{dir}/router.json"), serde_json::to_vec_pretty(&out).map_err(|e| e.to_string())?)
        .map_err(|e| format!("router.json: {e}"))?;
    Ok(report)
}

#[cfg(feature = "gpu")]
fn device_hc_w(g: &GatedResidual) -> Option<crate::gpu_wgpu::qwen4::HcW<'_>> {
    Some(crate::gpu_wgpu::qwen4::HcW {
        norm: &g.norm,
        down: g.down_idx?,
        up: g.up_idx?,
        inject: g.inject_idx,
    })
}

/// The verify window (k + 1 positions) the 768 MiB default of
/// `CMF_QWEN_KV_RESERVE_MB` was measured with: MTP k = 3.
#[cfg(feature = "gpu")]
const MTP_MEASURED_WINDOW: usize = 4;

/// Drafts per MTP round from `CMF_QWEN_MTP_K` (default 3), and whether the
/// value had to be clamped. The verify window, the last accepted token plus
/// k drafts, is one device frame, so k + 1 <= TMAX: k in 1..=7.
#[cfg(feature = "gpu")]
fn mtp_k(raw: Option<&str>) -> (usize, bool) {
    let max = crate::gpu_wgpu::qwen4::TMAX - 1;
    match raw.map(|v| v.trim().parse::<usize>()) {
        None => (3, false),
        Some(Ok(v)) => (v.clamp(1, max), !(1..=max).contains(&v)),
        Some(Err(_)) => (3, true),
    }
}

/// A verify window's logits as they came off the card: `rows` rows of `vocab` little-endian f32, row `t` at
/// `lo + t·stride` of `bytes`.
struct WindowRows {
    bytes: Vec<u8>,
    lo: usize,
    stride: usize,
    vocab: usize,
    rows: usize,
}

impl WindowRows {
    fn row(&self, t: usize) -> &[u8] {
        let o = self.lo + t * self.stride;
        &self.bytes[o..o + self.vocab * 4]
    }

    fn floats(&self, t: usize) -> Vec<f32> {
        let src = self.row(t);
        let mut v = vec![0.0f32; self.vocab];
        // SAFETY: `src.len() == self.vocab * 4` and `v` is exclusively owned with `self.vocab` f32 elements.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), v.as_mut_ptr() as *mut u8, self.vocab * 4) };
        v
    }
}

/// The first index of the largest value in a row of little-endian f32; a NaN never wins and a row without a value
/// above −∞ answers 0 — what a scalar first-maximum fold answers, as two passes the compiler turns into vector code
/// (the fold's compare-and-carry chain ran a quarter of a millisecond per 248 320-entry row, four rows a round).
fn argmax_le(row: &[u8]) -> usize {
    const L: usize = 16;
    let val = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let mut m = [f32::NEG_INFINITY; L];
    let mut it = row.chunks_exact(4 * L);
    for c in &mut it {
        for (j, b) in c.chunks_exact(4).enumerate() {
            let x = val(b);
            m[j] = if x > m[j] { x } else { m[j] };
        }
    }
    let mut best = f32::NEG_INFINITY;
    for &x in &m {
        best = if x > best { x } else { best };
    }
    for b in it.remainder().chunks_exact(4) {
        let x = val(b);
        best = if x > best { x } else { best };
    }
    if best == f32::NEG_INFINITY {
        return 0;
    }
    for (ci, c) in row.chunks(4 * L).enumerate() {
        let mut hit = false;
        for b in c.chunks_exact(4) {
            hit |= val(b) == best;
        }
        if hit {
            return ci * L + c.chunks_exact(4).position(|b| val(b) == best).unwrap_or(0);
        }
    }
    0
}

/// One speculative round's outcome, in the shape the generation loop
/// consumes: the drafts the model confirmed, the logits the loop samples
/// its own next token from, how many were drafted.
#[cfg(feature = "gpu")]
pub struct SpecRound {
    pub accepted: Vec<u32>,
    pub logits: Vec<f32>,
    pub drafted: usize,
    /// A sampled round (`SpecPick`): the token drawn at the first row whose draft it did not match, the next token
    /// as it is (drawing again from that row would favour the rejected draft); `logits` is then empty.
    pub bonus: Option<u32>,
}

/// A sampled round's draw for one verify row: the row's logits and the drafts accepted before it in this round
/// (the history past the committed tokens), the token the plain sampler picks there. A draft holds while the draw
/// equals it, as llama.cpp's `common_sampler_sample_and_accept_n`: every emitted token is a draw of the plain
/// sampler from the main model's row, so the stream is distributed as the plain decode's. A draft that was itself drawn
/// comes with the shares it was drawn from, and the draw takes them into account (`sampler::sample_beside`): the token
/// is distributed the same and is the draft more often.
/// A row cut to its largest values (`sampler::Row::Top`) may not reach as deep as the draw has to: `None`, and the whole
/// row is asked about.
pub type SpecPick<'a> = &'a mut dyn FnMut(crate::sampler::Row<'_>, &[u32], Option<(&[(u32, f32)], u32)>) -> Option<u32>;

/// The Qwen3.8-Flash-Next multi-token-prediction head from the sidecar
/// `<stem>.mtp.cmf`: one hyper-connected hybrid layer (QSA attention, its
/// own 512 routed experts and shared expert) between a fused input and a
/// final mixer, sharing the main model's embedding and lm_head.
///
///   e = fc_embedding(rms(embed(tok))·(1+w_e))
///   h = fc_hidden(rms_{hc·hidden}(R)·(1+w_h)) per stream
///   R' = h + e → attention HC → QSA → MLP HC → MoE → inject → mixer → head
///
/// Cell i pairs the main model's final hyper state at position i with the
/// token at i+1 (rope position i) and predicts the token at i+2; its own
/// state feeds the next draft of a chain. Drafts only propose: the verify
/// window decides every emitted token.
///
/// The head's attention reads its own cache over every earlier position, so
/// that cache holds an entry for each one, built like a cell's from the
/// backbone's final state of the position and the token after it (`fill_from`,
/// `CMF_QWEN_MTP_FILL`): every prompt row, every accepted row of a window
/// (replacing what the chained draft states wrote there), and every plain
/// decode step's position, sampled or not (staged, then filled in batches).
#[cfg(feature = "gpu")]
pub struct MtpHead {
    side: Arc<CmfModel>,
    layer: Layer,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    fc_e: usize,
    fc_h: usize,
    mixer: GatedResidual,
    skeleton: Vec<usize>,
    dev: Option<crate::gpu_wgpu::qwen4::Dev>,
    arena: Option<QwenGpuPool>,
    pub k: usize,
    /// The head's drafts stand less often than Qwen3.8-Flash-Next's (Qwen4-35B-A3B, `qwen4_moe`): a round drafts
    /// only as deep as pays by default (`draft_keep`).
    pub shallow: bool,
    pub drafted: u64,
    pub accepted: u64,
    pub rounds: u64,
    /// Positions `0..filled` of this sequence hold their backbone-built entry in the
    /// head's cache (as far as the fill reached them: a stretch it could not see stays
    /// a gap, logged where it opens); the staged run (`lead`) follows them.
    filled: usize,
    /// The staged run: the R of positions `filled..filled + lead.len()` (each the backbone's
    /// `Dev::r_last` before the forward that overwrote it) waits in rows `0..lead.len()` of
    /// the head's hyper state, `lead[i]` the token after its position. A plain decode step
    /// has no row of its own to fill, so its R waits here; the run goes into the cache with
    /// the next forward that has rows of its own, before the next draft chain reads the
    /// cache, or once `LEAD_ROWS` wait: one batched pass for many steps, not one per step.
    lead: Vec<u32>,
    /// The writing system of each token (`token_scripts`), read on a thread of its own while the head loads.
    scripts: Arc<std::sync::OnceLock<Vec<u8>>>,
    /// The rows the drafts of a text in each writing system are taken from.
    lists: [Option<crate::gpu_wgpu::qwen4::RowList>; 8],
    /// A fill was refused in this sequence: no more until the next one starts.
    fill_off: bool,
    /// The cache zeroing a new sequence owes (`reset_context`), done where the head's
    /// commands are encoded (`clear_if_due`).
    clear_due: bool,
}

/// The main file carries the MTP draft head itself (`model.mtp.*`).
fn mtp_embedded(model: &CmfModel) -> bool {
    model.tensor("model.mtp.layers.0.self_attn.q_proj.weight").is_some()
}

#[cfg(feature = "gpu")]
impl MtpHead {
    /// Open the draft head: inside the main file, or the sidecar beside it.
    pub fn load(main: &Arc<CmfModel>, arch: &ModelArch) -> Option<Self> {
        if std::env::var("CMF_QWEN_MTP").as_deref() == Ok("0") {
            return None;
        }
        // The draft head rides inside the main file (`moe-defrag --merge`)
        // or in the `<stem>.mtp.cmf` sidecar beside it.
        let side = if mtp_embedded(main) {
            // A second handle on the same file: its own uid keys the head's
            // own expert bank and frame state apart from the backbone's
            // (one uid would hand the backbone the head's 520-slot pool).
            match CmfModel::open(&main.path) {
                Ok(m) => Arc::new(m),
                Err(e) => {
                    tracing::warn!("qwen4 MTP head in {}: {e}", main.path.display());
                    return None;
                }
            }
        } else {
            let path = cortiq_core::mtp_sidecar_path(&main.path);
            if path == main.path || !path.exists() {
                return None;
            }
            match CmfModel::open(&path) {
                Ok(m) => Arc::new(m),
                Err(e) => {
                    tracing::warn!("qwen4 MTP sidecar {}: {e}", path.display());
                    return None;
                }
            }
        };
        let path = side.path.clone();
        let sa = side.arch();
        if sa.arch_name != arch.arch_name
            || sa.hidden_size != arch.hidden_size
            || sa.vocab_size != arch.vocab_size
        {
            tracing::warn!(
                "qwen4 MTP sidecar {}: geometry differs from the backbone",
                path.display()
            );
            return None;
        }
        let p = "model.mtp.layers.0.";
        let build =
            || -> Result<(Layer, GatedResidual, Vec<f32>, Vec<f32>, usize, usize), CmfError> {
                let mixer = Mixer::Qsa(load_qsa(&side, &format!("{p}self_attn."))?);
                let moe = match build_ffn_at(&side, sa, p, false, &Overlay::None)? {
                    FfnKind::Moe(m) => m,
                    _ => return Err(err("MTP layer is not MoE")),
                };
                let expert_ids: Vec<_> = moe
                    .experts
                    .iter()
                    .map(|e| {
                        Some((
                            e.gate_proj.model_idx()?,
                            e.up_proj.model_idx()?,
                            e.down_proj.model_idx()?,
                        ))
                    })
                    .collect::<Option<_>>()
                    .ok_or_else(|| err("MTP experts are not mmap-backed"))?;
                let shared_ids = moe
                    .shared
                    .as_ref()
                    .and_then(|(e, _)| {
                        Some((
                            e.gate_proj.model_idx()?,
                            e.up_proj.model_idx()?,
                            e.down_proj.model_idx()?,
                        ))
                    })
                    .ok_or_else(|| err("MTP shared expert is not mmap-backed"))?;
                let attn_hc = load_hc(&side, &format!("{p}attn_hyper_connection."), true)?;
                let mlp_hc = load_hc(&side, &format!("{p}mlp_hyper_connection."), true)?;
                let idx = layer_idx(&side, p, false, false);
                let layer = Layer {
                    attn_hc,
                    mlp_hc,
                    mixer,
                    moe,
                    ple: None,
                    expert_ids,
                    shared_ids: Some(shared_ids),
                    idx,
                    latent: None,
                    ahead: None,
                };
                let mixer_hc = load_hc(&side, "model.mtp.hyper_connection_mixer.", false)?;
                let enorm = f(&side, "model.mtp.enorm.weight")?;
                let hnorm = f(&side, "model.mtp.hnorm.weight")?;
                let fc_e = side
                    .tensor_index("model.mtp.fc_embedding.weight")
                    .ok_or_else(|| err("fc_embedding"))?;
                let fc_h = side
                    .tensor_index("model.mtp.fc_hidden.weight")
                    .ok_or_else(|| err("fc_hidden"))?;
                Ok((layer, mixer_hc, enorm, hnorm, fc_e, fc_h))
            };
        let (layer, mixer, enorm, hnorm, fc_e, fc_h) = match build() {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("qwen4 MTP sidecar {}: {e}", path.display());
                return None;
            }
        };
        let ix = layer.idx.as_ref()?;
        let mut skeleton: Vec<usize> = Vec::new();
        skeleton.extend(layer.attn_hc.idxs());
        skeleton.extend(layer.mlp_hc.idxs());
        skeleton.extend(mixer.idxs());
        skeleton.extend(ix.qsa.iter().flatten().copied());
        skeleton.push(ix.router);
        skeleton.extend(ix.shared_gate);
        skeleton.extend([fc_e, fc_h]);
        let raw = std::env::var("CMF_QWEN_MTP_K").ok();
        let (k, clamped) = mtp_k(raw.as_deref());
        if clamped {
            tracing::warn!(
                "CMF_QWEN_MTP_K={} is outside 1..={}: the verify window (k + 1 positions) is one device frame of at most {} tokens; using k = {k}",
                raw.as_deref().unwrap_or(""),
                crate::gpu_wgpu::qwen4::TMAX - 1,
                crate::gpu_wgpu::qwen4::TMAX
            );
        }
        let shallow = sa.arch_name == "qwen4_moe";
        tracing::info!("qwen4 MTP: draft head from {} (k = {k})", path.display());
        let scripts = Arc::new(std::sync::OnceLock::new());
        if draft_list_on(shallow) {
            let (main, out, rows) = (main.clone(), scripts.clone(), arch.vocab_size);
            let read = move || {
                let _ = out.set(main.vocab.as_deref().map(|v| token_scripts(v, rows)).unwrap_or_default());
            };
            let _ = std::thread::Builder::new().name("qwen4-scripts".into()).spawn(read);
        }
        Some(Self {
            side,
            layer,
            enorm,
            hnorm,
            fc_e,
            fc_h,
            mixer,
            skeleton,
            dev: None,
            arena: None,
            k,
            shallow,
            drafted: 0,
            accepted: 0,
            rounds: 0,
            filled: 0,
            lead: Vec::new(),
            scripts,
            lists: Default::default(),
            fill_off: false,
            clear_due: false,
        })
    }

    /// Resident skeleton, all 512 experts in their own arena bank.
    fn setup(
        &mut self,
        g: &crate::gpu_wgpu::qwen4::Geom,
        gu_q2: bool,
        prewarm_embed: Option<(&Arc<CmfModel>, usize)>,
    ) -> Result<(), &'static str> {
        use crate::gpu_wgpu::qwen4 as q4;
        if self.dev.is_some() && self.arena.is_some() {
            return Ok(());
        }
        let dev = q4::Dev::new(self.side.uid(), g, &[(false, false)]).ok_or("MTP device state")?;
        q4::prewarm(&self.side, &self.skeleton).ok_or("MTP skeleton does not fit")?;
        if let Some((m, idx)) = prewarm_embed {
            let _ = q4::prewarm(m, &[idx]);
        }
        let n_exp = self.layer.moe.experts.len();
        // whole segments of 8: the shared expert needs one slot beyond the 512
        let mut arena =
            QwenGpuPool::create_exact(&self.side, g.inter, g.hidden, n_exp, gu_q2, n_exp + 8)
                .ok_or("MTP expert bank")?;
        arena
            .ensure(
                &self.side,
                0,
                &[],
                &self.layer.expert_ids,
                self.layer.shared_ids,
            )
            .filter(|(_, s)| *s != u32::MAX)
            .ok_or("MTP shared expert")?;
        let all: Vec<(usize, usize)> = (0..n_exp).map(|e| (0, e)).collect();
        let got = arena.prefill(
            &self.side,
            &all,
            std::slice::from_ref(&self.layer.expert_ids),
        );
        if got < n_exp {
            return Err("MTP experts do not all fit their bank");
        }
        self.dev = Some(dev);
        self.arena = Some(arena);
        Ok(())
    }

    /// The context fill can run: it is on (`CMF_QWEN_MTP_FILL`), the head sits on the card
    /// and no fill of this sequence was refused.
    fn fill_ready(&self) -> bool {
        mtp_fill_on() && !self.fill_off && self.dev.is_some() && self.arena.is_some()
    }

    /// A new sequence: nothing of the last one is the head's context any more. Its cache is
    /// to be zeroed, so a position the fill could not reach reads as no context rather than
    /// as another request's (serve keeps the head's card state between requests). With
    /// `CMF_QWEN_MTP_FILL=0` the cache stays as it was, as before the fill.
    fn reset_context(&mut self) {
        self.filled = 0;
        self.lead.clear();
        self.fill_off = false;
        self.clear_due = mtp_fill_on();
    }

    /// The zeroing `reset_context` owes, before the sequence's first fill or draft. Not in
    /// `reset_context` itself: `State::reset` also runs on the caller's thread, whose
    /// current card need not be the head's (a stack cut over cards keeps the head on the
    /// last one), while the fill and the drafts run on the head's card.
    fn clear_if_due(&mut self) {
        if std::mem::take(&mut self.clear_due)
            && let Some(d) = self.dev.as_mut()
        {
            d.clear_caches();
        }
    }

    /// A fill was refused: the head drafts from its own cells for the rest of the sequence.
    fn refuse(&mut self) {
        self.fill_off = true;
        self.lead.clear();
        tracing::warn!("qwen4 MTP: the card refused the draft head's context fill; the head drafts from its own cells for the rest of this sequence");
    }

    /// The fill is about to write from position `from` on while positions `filled..from` hold
    /// no entry: a forward the fill could not follow (a card capture, the device check, a
    /// cut stack's run that hands its rows on) left them. The draft head reads zero keys
    /// there; nothing else is wrong, so this is a note, not a warning.
    fn note_gap(&self, from: usize) {
        if from > self.filled {
            tracing::debug!(
                "qwen4 MTP: positions {}..{from} have no entry in the draft head's context",
                self.filled
            );
        }
    }

    /// Stage the backbone's last R (`main`'s `r_last`, the final state of position `pos`)
    /// before the forward about to run overwrites it, with `next`, that forward's first
    /// token, the token after `pos`. The R joins the staged run (`lead`) in the head's hyper
    /// state; the fill after the forward takes the run with the forward's own rows. A run
    /// that cannot grow (full, or `pos` past its end) goes into the cache first. A position
    /// already staged or filled is left as it is.
    #[allow(clippy::too_many_arguments)]
    fn stage_lead(
        &mut self,
        globals: &Globals,
        cfg: &Cfg,
        g: &crate::gpu_wgpu::qwen4::Geom,
        inv_freq: &[f32],
        main: &crate::gpu_wgpu::qwen4::Dev,
        pos: usize,
        next: u32,
    ) {
        use crate::gpu_wgpu::qwen4 as q4;
        let owed = self.filled + self.lead.len();
        if !self.fill_ready() || pos < owed {
            return;
        }
        if (pos > owed || self.lead.len() >= LEAD_ROWS) && !self.flush_lead(globals, cfg, g, inv_freq, main) {
            return;
        }
        if pos > self.filled {
            self.note_gap(pos);
            self.filled = pos;
        }
        let Some(hd) = self.dev.as_ref() else { return };
        let Some(mut enc) = q4::new_encoder("qwen4-mtp-lead") else { return };
        if hd.copy_r_last_from(&mut enc, main, self.lead.len()) {
            q4::submit_only(enc);
            self.lead.push(next);
        }
    }

    /// The staged run into the head's cache on its own: before a draft chain reads the cache
    /// (its cells also write the head rows the run waits in), or when the run cannot grow.
    /// False when the fill is off or was refused now.
    fn flush_lead(
        &mut self,
        globals: &Globals,
        cfg: &Cfg,
        g: &crate::gpu_wgpu::qwen4::Geom,
        inv_freq: &[f32],
        main: &crate::gpu_wgpu::qwen4::Dev,
    ) -> bool {
        if self.lead.is_empty() {
            return self.fill_ready();
        }
        if !self.fill_ready() {
            self.lead.clear();
            return false;
        }
        self.clear_if_due();
        let next = std::mem::take(&mut self.lead);
        if self.fill_rows(globals, cfg, g, inv_freq, main, next.len(), self.filled, &next).is_none() {
            self.refuse();
            return false;
        }
        self.filled += next.len();
        true
    }

    /// The context fill after a backbone forward of `ids` from position `pos`, whose hyper
    /// rows `0..rows` hold their final state (every stream, after the last layer's MoE):
    /// row i's entry pairs that state with the token after it, `ids[i + 1]`, at position
    /// `pos + i`, behind the staged run when it ends at `pos - 1` (the run's last R is then
    /// paired with `ids[0]`). This is the drafter's first pass over the target's tokens in
    /// vLLM's EAGLE proposer: the head's attention then reads an entry for every earlier
    /// position, built from the backbone, where the cells alone left zero keys over the
    /// prompt and the chained draft states' entries at accepted positions. The last row's
    /// own entry is the next draft chain's first cell (or the next forward's staged R). A
    /// forward without rows of its own (`rows == 0`: a plain decode step) leaves the staged
    /// run waiting. Only the head's state is written; the backbone's is read.
    #[allow(clippy::too_many_arguments)]
    fn fill_from(
        &mut self,
        globals: &Globals,
        cfg: &Cfg,
        g: &crate::gpu_wgpu::qwen4::Geom,
        inv_freq: &[f32],
        main: &crate::gpu_wgpu::qwen4::Dev,
        pos: usize,
        ids: &[u32],
        rows: usize,
    ) {
        if rows == 0 || rows >= ids.len() || !self.fill_ready() {
            return;
        }
        self.clear_if_due();
        // a run that does not end where these rows start goes in on its own
        if self.filled + self.lead.len() != pos && !self.flush_lead(globals, cfg, g, inv_freq, main) {
            return;
        }
        let lead = std::mem::take(&mut self.lead);
        let start = if lead.is_empty() {
            self.note_gap(pos);
            pos
        } else {
            self.filled
        };
        let mut next = lead;
        let staged = next.len();
        next.extend_from_slice(&ids[1..=rows]);
        if self.fill_rows(globals, cfg, g, inv_freq, main, staged, start, &next).is_none() {
            self.refuse();
            return;
        }
        self.filled = self.filled.max(pos + rows);
    }

    /// `fill_from`'s layer passes: positions `pos..pos + next.len()`, the first `lead` states
    /// in the head's rows `0..lead` (the staged run), the others' in the backbone's rows
    /// `0..`. Each pass takes `TROWS` rows at most: the backbone's rows into the head's
    /// hyper state behind the run, the head's input over every row at once
    /// (`encode_mtp_rows`), the head's layer up to its caches (`Dev::cache_only`). None
    /// when a pass is refused (nothing of it submitted).
    #[allow(clippy::too_many_arguments)]
    fn fill_rows(
        &mut self,
        globals: &Globals,
        cfg: &Cfg,
        g: &crate::gpu_wgpu::qwen4::Geom,
        inv_freq: &[f32],
        main: &crate::gpu_wgpu::qwen4::Dev,
        lead: usize,
        pos: usize,
        next: &[u32],
    ) -> Option<()> {
        use crate::gpu_wgpu::qwen4 as q4;
        let ix = self.layer.idx.as_ref()?;
        let w = device_layer_w(&self.layer, ix)?;
        let (remap, shared_slot) = self.arena.as_ref()?.remap_snapshot(0);
        let hd = self.dev.as_mut()?;
        if let Err(e) = sync_wgpu_mrope(hd) {
            tracing::warn!("qwen4 mtp MRoPE sync failed: {e}");
            return None;
        }
        let hidden = cfg.hidden;
        let mut emb = vec![0.0f32; next.len().min(q4::TROWS) * hidden];
        let (mut done, mut from) = (0usize, 0usize);
        while done < next.len() {
            // (the run is at most `LEAD_ROWS` long: it fits the first pass)
            let lead_here = if done == 0 { lead } else { 0 };
            let n = (next.len() - done).min(q4::TROWS);
            let main_rows = n - lead_here;
            for (i, (row, &id)) in emb.chunks_exact_mut(hidden).zip(&next[done..done + n]).enumerate() {
                row.fill(0.0);
                if (id as usize) < globals.embed.rows() {
                    globals.embed.row_f32(id as usize, row);
                    host_media_row(pos + done + i + 1, row);
                }
            }
            let mut enc = q4::new_encoder("qwen4-mtp-fill")?;
            let merge = q4::merge_guard(&enc);
            if main_rows > 0 && !hd.copy_rows_from(&mut enc, main, from, lead_here, main_rows) {
                return None;
            }
            if !q4::encode_mtp_rows(
                &mut enc,
                hd,
                &self.side,
                g,
                &emb[..n * hidden],
                &self.enorm,
                &self.hnorm,
                self.fc_e,
                self.fc_h,
                n,
            ) {
                return None;
            }
            hd.cache_only = true;
            let out = q4::encode_layer(
                &mut enc,
                hd,
                &self.side,
                g,
                &w,
                0,
                pos + done,
                n,
                inv_freq,
                &remap,
                shared_slot,
                &[],
                false,
                false,
            );
            hd.cache_only = false;
            out?;
            drop(merge);
            q4::submit_only(enc);
            done += n;
            from += main_rows;
        }
        Some(())
    }
}

/// The longest staged run of the draft head's fill (`MtpHead::lead`): plain decode steps
/// stage their R one copy each and go into the head's cache together, one batched pass for
/// this many steps instead of a pass per step. The run waits in the head's hyper rows, so
/// it must fit one frame with room to spare.
#[cfg(feature = "gpu")]
const LEAD_ROWS: usize = 64;
#[cfg(feature = "gpu")]
const _: () = assert!(LEAD_ROWS < crate::gpu_wgpu::qwen4::TROWS);

/// The draft head's context fill (`CMF_QWEN_MTP_FILL`, default on): its cache gets an
/// entry for every position, built from the backbone's final state there and the token
/// after it (`MtpHead::fill_from`), over the prompt, every accepted row of a verify window
/// and every plain decode step (a sampled turn too: a greedy turn after it on the same
/// served sequence drafts over it), and a new sequence starts from a zeroed cache. `=0`
/// leaves the cache to the draft cells alone, as before: the head then attends over zero
/// keys at every prompt position and over the chained draft states' entries at accepted
/// ones. The backbone's output is the same either way (the fill never changes which
/// experts the backbone's arena holds); only the drafts (and so the speed) differ.
#[cfg(feature = "gpu")]
fn mtp_fill_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_QWEN_MTP_FILL").as_deref() != Ok("0"))
}

/// The verify window's accepted rows into the draft head's context (`MtpHead::fill_from`):
/// rows `0..a` of the window `ids` from `next_pos` hold their final state and the token
/// after each is known (the accepted drafts, the backbone's own picks), behind the staged
/// run when no draft chain wrote position `next_pos - 1` (a copy round's window staged its
/// R). They replace the entries the chained draft states wrote there. The row past them
/// waits for its token, the round's bonus: the next chain's first cell writes it, or the
/// next forward stages it. With nothing accepted the staged run waits too.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn mtp_settle(
    globals: &Globals,
    cfg: &Cfg,
    state: &mut State,
    gu_q2: bool,
    inv_freq: &[f32],
    next_pos: usize,
    ids: &[u32],
    a: usize,
) {
    if crate::gpu_wgpu::qwen4::capture_on() {
        return;
    }
    if let (Some(head), Some(dev)) = (state.mtp.as_mut(), state.dev.as_ref())
        && head.fill_ready()
    {
        let g = device_geom(cfg, &head.layer.moe, gu_q2);
        head.fill_from(globals, cfg, &g, inv_freq, dev, next_pos, ids, a);
    }
}

/// One speculative round: `k` greedy drafts from the MTP head, verified in
/// one batched forward of the main model (`all_ids[next_pos]` plus the
/// drafts at `next_pos..`). Returns `None` when the device path or the
/// head is unavailable; the caller then decodes plainly.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
pub fn spec_round(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    next_pos: usize,
    all_ids: &[u32],
    inv_freq: &[f32],
    pool: Option<&Pool>,
    is_stop: &dyn Fn(u32) -> bool,
    pick: Option<SpecPick<'_>>,
) -> Option<SpecRound> {
    // Under a looped stack a round runs only where a card walks the passes and verifies the drafts in a looped
    // window (`loop_drafts`): the CUDA card, or the wgpu frames' unrolled stack.
    if let Some(a) = globals.looped.as_ref()
        && !loop_drafts(a)
    {
        return None;
    }
    #[cfg(feature = "cuda")]
    if crate::gpu_cuda::selected() {
        return cuda_spec_round(globals, layers, cfg, state, next_pos, all_ids, pool, is_stop, pick);
    }
    // a cut stack drafts and accepts on the last run's card (the draft head lives there)
    if let Some(&card) = state.split_cards.get(state.split.len()).filter(|_| !state.split.is_empty()) {
        return crate::gpu::with_device(card, || {
            spec_round_card(globals, layers, cfg, state, next_pos, all_ids, inv_freq, pool, is_stop, pick)
        });
    }
    spec_round_card(globals, layers, cfg, state, next_pos, all_ids, inv_freq, pool, is_stop, pick)
}

/// The recurrent state of the runs before the last, back to the window's row `a` as the last run's is.
#[cfg(feature = "gpu")]
fn split_rollback(state: &mut State, g: &crate::gpu_wgpu::qwen4::Geom, a: usize, k: usize, next_pos: usize) -> bool {
    for seg in &mut state.split {
        let s = &mut *seg.state;
        let restored = crate::gpu::with_device(seg.card, || {
            s.dev.as_mut().is_some_and(|d| {
                let ok = d.restore(g, a + 1);
                d.pos = next_pos + a + 1;
                ok
            })
        });
        if !restored || s.token_history.len() < k - a {
            return false;
        }
        let keep = s.token_history.len() - (k - a);
        s.token_history.truncate(keep);
        s.pos = next_pos + a + 1;
    }
    true
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn spec_round_card(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    next_pos: usize,
    all_ids: &[u32],
    inv_freq: &[f32],
    pool: Option<&Pool>,
    is_stop: &dyn Fn(u32) -> bool,
    mut pick: Option<SpecPick<'_>>,
) -> Option<SpecRound> {
    use crate::gpu_wgpu::qwen4 as q4;
    if state.device_off || state.dev.is_none() || next_pos == 0 || all_ids.len() != next_pos + 1 {
        return None;
    }
    let has_dflash = state.dev.as_ref().is_some_and(|d| d.has_dflash());
    if !has_dflash && state.mtp.is_none() && !state.mtp_tried {
        state.mtp_tried = true;
        let model = layers.first()?.moe.experts.first()?.gate_proj.model_arc()?;
        state.mtp = MtpHead::load(&model, model.arch());
    }
    let first = layers.first()?;
    let e0 = first.moe.experts.first()?;
    let gu_q2 = e0.gate_proj.model_dtype() == Some(TensorDtype::Q2TiledP);
    let g = device_geom(cfg, &first.moe, gu_q2);
    let prof = std::env::var_os("CMF_QWEN_PROF").is_some();
    let t_round = std::time::Instant::now();
    // the host between two rounds: sampling the round's last row, detokenizing and streaming its tokens
    let t_gap = state.round_end.take().map(|t| t.elapsed()).unwrap_or_default();
    if prof && (t_gap.is_zero() || t_gap.as_millis() > 100) {
        // a request's first round: its context, for offline draft studies
        eprintln!("qwen4-ctx pos={next_pos} ids={:?}", all_ids);
    }
    // the window's first token is known now: its n-gram rows come off the disk while the head drafts
    #[cfg(target_os = "macos")]
    ple_prefetch_min(layers, cfg, &state.token_history, &all_ids[next_pos..], 1);
    // ── drafts ──
    let sfx = suffix_cfg(state.mtp.as_ref().is_some_and(|h| h.shallow));
    // The context repeating itself (an edit of a file it was shown, a test
    // after a test): what followed its tail before is the draft, and no
    // chain runs.
    // A copy that has held goes on as a frame (`CMF_QWEN_COPY_FRAME`).
    let frame_k = copy_frame_cfg()
        .filter(|_| {
            (state.resident_all || state.masked)
                && state.split.is_empty()
                && state.dev.as_ref().is_some_and(|d| d.o1.is_none())
        })
        .and_then(|(most, factor)| copy_frame_drafts(most, factor, state.copy_run, state.draft_budget))
        // a copy frame brings back the last row's logits alone: a sampled round draws from every row
        .filter(|_| pick.is_none());
    let copy = sfx.filter(|s| s.strong > 0 && (state.mtp.is_some() || has_dflash)).and_then(|s| {
        let (m, cont) = suffix_draft(all_ids, s.strong, frame_k.unwrap_or(s.max));
        (m > 0).then_some((m, cont))
    });
    let copied = copy.is_some();
    // a continuation that fits a window goes as a window, snapshots and all
    let framed = frame_k.is_some() && copy.as_ref().is_some_and(|(_, cont)| cont.len() + 1 > q4::TMAX);
    let mut sfx_note = String::new();
    let (k, drafts, conf) = if let Some((m, cont)) = copy {
        sfx_note = format!(" sfx={}:{m}", if framed { "frame" } else { "copy" });
        (cont.len(), cont, Vec::new())
    } else if has_dflash {
        let main_model = e0.gate_proj.model_arc()?;
        let lm_head = globals.lm_head_idx?;
        let anchor = all_ids[next_pos];
        let mut emb = vec![0.0f32; cfg.hidden];
        if (anchor as usize) < globals.embed.rows() {
            globals.embed.row_f32(anchor as usize, &mut emb);
        }
        let draft_rows = {
            let cut = {
                static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                *V.get_or_init(|| {
                    std::env::var("CMF_QWEN_DRAFT_VOCAB")
                        .ok()
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(65536)
                })
            };
            let top = globals.embed.rows().saturating_sub(1024);
            let tail = &all_ids[all_ids.len().saturating_sub(64)..];
            let out = tail.iter().filter(|&&t| (cut..top).contains(&(t as usize))).count();
            if cut > 0 && tail.len() >= 16 && out * 10 <= tail.len() { cut } else { 0 }
        };
        let kmax = state.draft_budget.min(q4::dflash::MAX_BLOCK - 1);
        let mut drafts = Vec::with_capacity(kmax);
        let mut conf = Vec::with_capacity(kmax);
        let ok = state
            .dev
            .as_mut()?
            .dflash
            .as_mut()?
            .draft(&main_model, lm_head, anchor, &emb, next_pos, kmax, draft_rows, &mut drafts, &mut conf)?;
        if !ok || drafts.is_empty() {
            return None;
        }
        let kept = flash_keep(&conf, &[], 1.0);
        drafts.truncate(kept);
        (drafts.len(), drafts, conf)
    } else {
        let head = state.mtp.as_mut()?;
        // The draft head routes over its own expert set: a backbone cut to
        // K experts a layer (`moe-defrag --keep`) keeps the head's full 512,
        // so its frames take the head's geometry, not the backbone's.
        let g = device_geom(cfg, &head.layer.moe, gu_q2);
        let prewarm_embed = device_draft(head.shallow)
            .then(|| globals.embed_idx.map(|idx| (e0.gate_proj.model_arc(), idx)))
            .flatten();
        let prewarm_ref = prewarm_embed.as_ref().and_then(|(m, idx)| m.as_ref().map(|m| (m, *idx)));
        if let Err(why) = head.setup(&g, gu_q2, prewarm_ref) {
            tracing::warn!("qwen4 MTP off: {why}");
            state.mtp = None;
            return None;
        }
        // a new sequence's zeroed cache, when no fill came first (`MtpHead::clear_if_due`)
        head.clear_if_due();
        // by the head's own chances where that is on (not beside a gate or a depth asked for by hand)
        let chance = draft_chance(head.shallow)
            .filter(|_| device_draft(head.shallow) && draft_gate().0 <= 0.0 && draft_keep_env().is_none());
        let k = match chance {
            Some(_) => head.k,
            None => head.k.min(state.vk_draft.k(head.k, vk_draft_keep(head.shallow), head.shallow)),
        }
        .min(state.draft_budget);
        if k == 0 {
            return None;
        }
        // The plain decode steps' staged R into the cache before the cells read it (and
        // before they write the head rows the run waits in).
        if let Some(main_dev) = state.dev.as_ref() {
            head.flush_lead(globals, cfg, &g, inv_freq, main_dev);
        }
        let mdev = head.dev.as_mut()?;
        // The fill keeps the head's caches as long as the context; the chain's cells reach
        // `k - 1` past it, and growing them between two cells of one submit loses the
        // earlier cells' entries (`Dev::reserve_positions`).
        if mtp_fill_on() {
            mdev.reserve_positions(&g, next_pos - 1 + k);
        }
        let arena = head.arena.as_mut()?;
        let (remap, shared_slot) = arena.remap_snapshot(0);
        let ix = head.layer.idx.as_ref()?;
        let w = device_layer_w(&head.layer, ix)?;
        let mixer_w = device_hc_w(&head.mixer)?;
        let main_dev = state.dev.as_ref()?;
        let main_model = e0.gate_proj.model_arc()?;
        let lm_head = globals.lm_head_idx?;
        // a host round trip reads one logits row per cell back
        if !mdev.ensure_stage(q4::chain_stage_bytes(
            0,
            0,
            1,
            q4::head_stride(&main_model, lm_head)?,
        )) {
            return None;
        }
        let mut drafts: Vec<u32> = Vec::with_capacity(k);
        // the chain's confidence in each draft (the device chain, when asked)
        let mut conf: Vec<f32> = Vec::new();
        let tok_in = all_ids[next_pos];
        // ── the whole chain in one submit: each cell's argmax is re-embedded
        // on the card for the next; the host reads k ids, not k×vocab logits ──
        let device_chain = device_draft(head.shallow);
        // The chain's head reads a vocabulary prefix (`CMF_QWEN_DRAFT_VOCAB`
        // rows, 0 = all): a draft outside it is a draft the window rejects,
        // never a wrong token. Text whose ids sit above the prefix (CJK,
        // Cyrillic) takes the full head while it lasts: at most one of the
        // last tokens in ten may lie past it (the chat template's special
        // tokens at the top of the vocabulary do not count).
        let draft_rows = {
            let cut = draft_vocab_rows(head.shallow);
            let top = globals.embed.rows().saturating_sub(1024);
            let tail = &all_ids[all_ids.len().saturating_sub(64)..];
            let out = tail.iter().filter(|&&t| (cut..top).contains(&(t as usize))).count();
            if cut > 0 && tail.len() >= 16 && out * 10 <= tail.len() { cut } else { 0 }
        };
        // … or, where its writing system is known, the rows such a text uses
        let list = if draft_rows == 0 && device_chain && draft_list_on(head.shallow) {
            let top = globals.embed.rows().saturating_sub(1024);
            let tail = &all_ids[all_ids.len().saturating_sub(64)..];
            head.scripts.get().and_then(|scripts| {
                let k = list_script(tail, scripts, top)?;
                let slot = &mut head.lists[k as usize];
                if slot.is_none() {
                    let rows: Vec<u32> =
                        (0..top as u32).filter(|&t| (t as usize) < LIST_COMMON || scripts.get(t as usize) == Some(&k)).collect();
                    *slot = q4::RowList::new(&rows, k as usize);
                }
                slot.as_ref()
            })
        } else {
            None
        };
        let mut chained = false;
        let (minp, report) = draft_gate();
        let minp = chance.map_or(minp, |(_, keep)| keep);
        let conf_buf = if report || chance.is_some() { q4::draft_conf_buf() } else { None };
        if device_chain
            && let Some(embed_idx) = globals.embed_idx
            && let Some(ids_buf) = q4::draft_ids(tok_in)
        {
            // the cells `from..to` in one submit, their ids and chances back
            let mut run = |from: usize, to: usize| -> Option<(Vec<u32>, Vec<f32>)> {
                let mut enc = q4::new_encoder("qwen4-mtp-draft")?;
                let merge = q4::merge_guard(&enc);
                let k = to - from;
                for j in from..to {
                    let cell = next_pos - 1 + j;
                    // the cells share one submit: each gets its own frame salt
                    // so its position uniforms and bind groups are its own
                    let _salt = q4::frame_salt(j);
                    let r = if j == 0 {
                        q4::whole(&main_dev.r_last)
                    } else {
                        mdev.hyper(0)
                    };
                    q4::encode_draft_gather(
                        &mut enc,
                        mdev,
                        &main_model,
                        &g,
                        embed_idx,
                        &ids_buf,
                        j,
                    )?;
                    if !q4::encode_mtp_input(
                        &mut enc,
                        mdev,
                        &head.side,
                        &g,
                        None,
                        &head.enorm,
                        &head.hnorm,
                        head.fc_e,
                        head.fc_h,
                        r,
                    ) {
                        return None;
                    }
                    q4::encode_layer(
                        &mut enc,
                        mdev,
                        &head.side,
                        &g,
                        &w,
                        0,
                        cell,
                        1,
                        inv_freq,
                        &remap,
                        shared_slot,
                        &[],
                        false,
                        false,
                    )?;
                    if !q4::encode_pending(&mut enc, mdev, &g, 1)
                        || !q4::finalize_pending(mdev, &g, 1, &[None], &[Vec::new()])
                    {
                        return None;
                    }
                    q4::pending_done(mdev);
                    if let Some(list) = list {
                        q4::encode_draft_listed(
                            &mut enc,
                            mdev,
                            &head.side,
                            &main_model,
                            &g,
                            &mixer_w,
                            lm_head,
                            list,
                            &ids_buf,
                            conf_buf.as_ref(),
                            j + 1,
                        )?;
                        continue;
                    }
                    let (lb, vocab, _) = q4::encode_head_with(
                        &mut enc,
                        mdev,
                        &head.side,
                        &main_model,
                        &g,
                        &mixer_w,
                        lm_head,
                        false,
                        1,
                        draft_rows,
                    )?;
                    q4::encode_argmax(&mut enc, mdev, &lb, vocab, &ids_buf, j + 1, draft_rows > 0)?;
                    if let Some(cb) = &conf_buf {
                        q4::encode_draft_conf(&mut enc, mdev, &lb, vocab, &ids_buf, cb, j + 1, draft_rows > 0)?;
                    }
                }
                let at = (from as u64 + 1) * 4;
                if !q4::copy_to_stage(&mut enc, mdev, &ids_buf, at, 0, (k * 4) as u64) {
                    return None;
                }
                let mut read = k * 4;
                if let Some(cb) = &conf_buf {
                    if !q4::copy_to_stage(&mut enc, mdev, cb, at, read as u64, (k * 4) as u64) {
                        return None;
                    }
                    read += k * 4;
                }
                drop(merge);
                let bytes = q4::submit_chain(mdev, enc, read as u64)?.wait()?;
                let word = |b: &[u8]| [b[0], b[1], b[2], b[3]];
                Some((
                    bytes[..k * 4].chunks_exact(4).map(|b| u32::from_le_bytes(word(b))).collect(),
                    bytes[k * 4..read].chunks_exact(4).map(|b| f32::from_le_bytes(word(b))).collect(),
                ))
            };
            if let Some((go, _)) = chance.filter(|_| conf_buf.is_some()) {
                let mut p = 1.0f32;
                for j in 0..k {
                    // a cell that did not run ends the chain; the ones before it stand
                    let Some((d, c)) = run(j, j + 1) else { break };
                    drafts.extend(d);
                    conf.extend(&c);
                    p *= c.first().copied().unwrap_or(0.0);
                    if p.is_nan() || p < go {
                        break;
                    }
                }
                chained = !drafts.is_empty();
            } else if let Some((d, c)) = run(0, k) {
                drafts = d;
                conf = c;
                chained = true;
            }
        }
        if !chained {
            // host round trip per cell (the embedding table is not on the card)
            let mut tok_in = tok_in;
            for j in 0..k {
                let cell = next_pos - 1 + j;
                let mut emb = vec![0.0f32; cfg.hidden];
                if (tok_in as usize) < globals.embed.rows() {
                    globals.embed.row_f32(tok_in as usize, &mut emb);
                }
                let r = if j == 0 {
                    q4::whole(&main_dev.r_last)
                } else {
                    mdev.hyper(0)
                };
                let mut enc = q4::new_encoder("qwen4-mtp-draft")?;
                let merge = q4::merge_guard(&enc);
                if !q4::encode_mtp_input(
                    &mut enc,
                    mdev,
                    &head.side,
                    &g,
                    Some(&emb),
                    &head.enorm,
                    &head.hnorm,
                    head.fc_e,
                    head.fc_h,
                    r,
                ) {
                    return None;
                }
                q4::encode_layer(
                    &mut enc,
                    mdev,
                    &head.side,
                    &g,
                    &w,
                    0,
                    cell,
                    1,
                    inv_freq,
                    &remap,
                    shared_slot,
                    &[],
                    false,
                    false,
                )?;
                if !q4::encode_pending(&mut enc, mdev, &g, 1)
                    || !q4::finalize_pending(mdev, &g, 1, &[None], &[Vec::new()])
                {
                    return None;
                }
                q4::pending_done(mdev);
                let (lb, vocab, _) = q4::encode_head_with(
                    &mut enc,
                    mdev,
                    &head.side,
                    &main_model,
                    &g,
                    &mixer_w,
                    lm_head,
                    false,
                    1,
                    draft_rows,
                )?;
                let got = if report
                    && let Some(cb) = &conf_buf
                    && let Some(ids_buf) = q4::draft_ids(tok_in)
                {
                    q4::encode_argmax(&mut enc, mdev, &lb, vocab, &ids_buf, j + 1, draft_rows > 0)?;
                    q4::encode_draft_conf(&mut enc, mdev, &lb, vocab, &ids_buf, cb, j + 1, draft_rows > 0)?;
                    if !q4::copy_to_stage(&mut enc, mdev, &ids_buf, ((j + 1) * 4) as u64, 0, 4)
                        || !q4::copy_to_stage(&mut enc, mdev, cb, ((j + 1) * 4) as u64, 16, 4)
                    {
                        return None;
                    }
                    drop(merge);
                    let bytes = q4::submit_chain(mdev, enc, 20)?.wait()?;
                    let id = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    let p = f32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
                    (id, Some(p))
                } else if let Some(idb) = q4::encode_greedy_id(&mut enc, mdev, &lb, vocab) {
                    if !q4::copy_to_stage(&mut enc, mdev, &idb, 0, 0, 4) {
                        return None;
                    }
                    drop(merge);
                    let bytes = q4::submit_chain(mdev, enc, 4)?.wait()?;
                    (u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]), None)
                } else {
                    if !q4::copy_to_stage(&mut enc, mdev, &lb, 0, 0, (vocab * 4) as u64) {
                        return None;
                    }
                    drop(merge);
                    let bytes = q4::submit_chain(mdev, enc, (vocab * 4) as u64)?.wait()?;
                    let mut best = (0usize, f32::NEG_INFINITY);
                    for (i, ch) in bytes[..vocab * 4].chunks_exact(4).enumerate() {
                        let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        if v > best.1 {
                            best = (i, v);
                        }
                    }
                    (best.0 as u32, None)
                };
                drafts.push(got.0);
                if let Some(p) = got.1 {
                    conf.push(p);
                }
                tok_in = got.0;
            }
        }
        // The chain's first cell wrote position `next_pos - 1` from the backbone's R: that
        // entry is the context's own. Its cells overwrote the head's rows, which a run still
        // staged would have read (none is: it went in before the chain).
        head.lead.clear();
        if head.fill_ready() {
            head.note_gap(next_pos - 1);
        }
        head.filled = head.filled.max(next_pos);
        // the gate: the window verifies the drafts the chain still believed in
        let k = drafts.len();
        let kept = if conf.len() == k { draft_gate_keep(&conf, minp) } else { k };
        drafts.truncate(kept);
        // The chain's drafts continued by the context: where the tail with
        // the drafts on it occurred before, what followed it there rides the
        // same window (the chain agreeing with the old text is the evidence).
        if let Some(s) = sfx.filter(|s| s.ext > 0 && kept == k && k < s.max) {
            let mut ctx = all_ids.to_vec();
            ctx.extend_from_slice(&drafts);
            let (m, cont) = suffix_draft(&ctx, s.ext, s.max - k);
            if m > 0 {
                sfx_note = format!(" sfx=ext:{m}+{}", cont.len());
                drafts.extend(cont);
            }
        }
        (drafts.len(), drafts, conf)
    };
    let t_draft = t_round.elapsed();
    // ── verify: the window through the main model, every token's logits ──
    let mut ids = Vec::with_capacity(k + 1);
    ids.push(all_ids[next_pos]);
    ids.extend_from_slice(&drafts);
    let mut last_logits = Vec::new();
    let mut bonus = None;
    let (a, logits, t_accept) = if framed {
        // ── a copy frame: the prompt kernels over the whole stretch, every row's argmax
        // taken on the card; the last row's logits come back with the ids ──
        state.copy_frame = true;
        state.frame_check = true;
        state.frame_ids = None;
        let ok = forward_tokens_device(
            globals,
            layers,
            cfg,
            state,
            &ids,
            next_pos,
            inv_freq,
            pool,
            &mut last_logits,
            true,
        );
        state.frame_check = false;
        state.copy_frame = false;
        let t_accept = std::time::Instant::now();
        let rows = state.frame_ids.take().filter(|r| ok && r.len() == k + 1)?;
        let mut a = 0usize;
        while a < k && rows[a] == drafts[a] && !is_stop(drafts[a]) {
            a += 1;
        }
        let t_accept = t_accept.elapsed();
        if a < k {
            // The frame ran past the copy's end and kept no per-token snapshot: back to
            // the state before it, then the accepted stretch again, on its own. Its last
            // row is the next token's logits.
            let dev = state.dev.as_mut()?;
            if !dev.restore_checkpoint(&g) {
                return None;
            }
            dev.pos = next_pos;
            let keep = state.token_history.len() - (k + 1);
            state.token_history.truncate(keep);
            state.pos = next_pos;
            state.copy_frame = a + 1 > q4::TMAX;
            let ok = forward_tokens_device(
                globals,
                layers,
                cfg,
                state,
                &ids[..a + 1],
                next_pos,
                inv_freq,
                pool,
                &mut last_logits,
                true,
            );
            state.copy_frame = false;
            if !ok {
                return None;
            }
            sfx_note.push_str(&format!(" redo={}", a + 1));
        } else {
            // the whole frame held: its rows into the draft head's context (a redo fills
            // its own rows as any forward does)
            mtp_settle(globals, cfg, state, gu_q2, inv_freq, next_pos, &ids, a);
        }
        (a, last_logits, t_accept)
    } else {
        state.verify_window = true;
        state.frame_check = true;
        state.frame_ids = None;
        let ok = forward_tokens_device(
            globals,
            layers,
            cfg,
            state,
            &ids,
            next_pos,
            inv_freq,
            pool,
            &mut last_logits,
            true,
        );
        state.frame_check = false;
        state.verify_window = false;
        let t_accept = std::time::Instant::now();
        let rows = state.frame_ids.take().filter(|r| ok && r.len() == k + 1);
        let Some(win) = state.window_rows.take().filter(|w| ok && w.rows == k + 1) else {
            return None;
        };
        let mut a = 0usize;
        if let Some(pick) = pick.as_mut() {
            // sampled: the plain sampler's draw at each row, a draft held while the draw is it
            while a < k {
                let s = pick(crate::sampler::Row::Whole(&win.floats(a)), &drafts[..a], None)?;
                if s != drafts[a] || is_stop(s) {
                    bonus = Some(s);
                    break;
                }
                a += 1;
            }
        } else {
            while a < k
                && rows.as_ref().map_or_else(|| argmax_le(win.row(a)) as u32, |r| r[a]) == drafts[a]
                && !is_stop(drafts[a])
            {
                a += 1;
            }
        }
        let logits = if bonus.is_some() { Vec::new() } else { win.floats(a) };
        drop(win);
        let t_accept = t_accept.elapsed();
        // Sealed O(1) layers: the accepted rows' keys and values go from the spec
        // stash into the ring and the far field; the rejected rows never happened.
        if let Some(uid) = state.dev.as_ref().filter(|d| d.o1_sealed()).map(|d| d.uid()) {
            if !crate::gpu_wgpu::o1_spec_commit(uid, next_pos, a + 1) {
                return None;
            }
        }
        // ── roll back what the rejected drafts changed ──
        if a < k {
            let dev = state.dev.as_mut()?;
            if !dev.restore(&g, a + 1) {
                return None;
            }
            let keep = state.token_history.len() - (k - a);
            state.token_history.truncate(keep);
            state.pos = next_pos + a + 1;
            dev.pos = state.pos;
            // the last accepted position's R for the next round's first cell
            state.r_last_pos = None;
            if let Some(mut enc) = q4::new_encoder("qwen4-keep-r") {
                dev.keep_r(&mut enc, a);
                q4::submit_only(enc);
                state.r_last_pos = Some(next_pos + a);
            }
            if !split_rollback(state, &g, a, k, next_pos) {
                return None;
            }
        }
        // the accepted rows into the draft head's context, over the chain states' entries
        if has_dflash {
            if let Some(dev) = state.dev.as_mut() {
                dev.dflash_stand(next_pos + a + 1);
            }
        } else {
            mtp_settle(globals, cfg, state, gu_q2, inv_freq, next_pos, &ids, a);
        }
        (a, logits, t_accept)
    };
    // how long the copy has held: the next frame's size
    state.copy_run = if copied && a == k { state.copy_run + k + 1 } else { 0 };
    if !copied {
        let shallow = state.mtp.as_ref().is_some_and(|h| h.shallow);
        state.vk_draft.note(k, a, shallow);
    }
    if let Some(d) = state.dev.as_mut() {
        if d.o1_seal_at().is_some_and(|at| state.pos >= at) {
            d.seal(&g, state.pos);
        }
    }
    if has_dflash && !copied {
        if let Some(df) = state.dev.as_mut().and_then(|d| d.dflash.as_mut()) {
            df.rounds += 1;
            df.drafted += k as u64;
            df.accepted += a as u64;
            if prof {
                eprintln!(
                    "qwen4-dflash round={} drafted={k} accepted={a} draft={:.1}ms total={:.1}ms accept={:.2}ms gap={:.2}ms (acceptance {:.1}%) ids={:?} conf={:?} tok={}",
                    df.rounds,
                    t_draft.as_secs_f64() * 1e3,
                    t_round.elapsed().as_secs_f64() * 1e3,
                    t_accept.as_secs_f64() * 1e3,
                    t_gap.as_secs_f64() * 1e3,
                    df.accepted as f64 * 100.0 / df.drafted.max(1) as f64,
                    drafts,
                    conf.iter().map(|p| (p * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
                    all_ids[next_pos]
                );
            }
        }
    } else if let Some(head) = state.mtp.as_mut() {
        head.rounds += 1;
        head.drafted += k as u64;
        head.accepted += a as u64;
        if prof {
            eprintln!(
                "qwen4-mtp round={} drafted={k} accepted={a} draft={:.1}ms total={:.1}ms accept={:.2}ms gap={:.2}ms (acceptance {:.1}%) ids={:?}{}{} tok={}",
                head.rounds,
                t_draft.as_secs_f64() * 1e3,
                t_round.elapsed().as_secs_f64() * 1e3,
                t_accept.as_secs_f64() * 1e3,
                t_gap.as_secs_f64() * 1e3,
                head.accepted as f64 * 100.0 / head.drafted.max(1) as f64,
                drafts,
                if conf.is_empty() {
                    String::new()
                } else {
                    format!(" conf={:?}", conf.iter().map(|p| (p * 1000.0).round() / 1000.0).collect::<Vec<_>>())
                },
                sfx_note,
                all_ids[next_pos]
            );
        }
    }
    state.round_end = Some(std::time::Instant::now());
    Some(SpecRound {
        accepted: drafts[..a].to_vec(),
        logits,
        drafted: k,
        bonus,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "gpu")]
    #[test]
    fn transient_sweep_keeps_slot_order_for_every_mask() {
        let ids = [3, 0, 4, 2];
        let order = [21, 47, 8, 29];
        for mask in 0..32 {
            let wanted: Vec<_> = (0..5).map(|i| mask & (1 << i) != 0).collect();
            for missing in 0..=5 {
                let mut slots = [47, 17, 29, 21, 8];
                let mut jobs = std::array::from_fn::<_, 4, _>(|i| (order[i], ids[i]));
                let first = jobs.len().saturating_sub(missing);
                let keep = first + compact_sweep(&mut jobs[first..], &wanted, &mut slots);
                assert_eq!(slots[1], 17);
                assert_eq!(keep, first + ids[first..].iter().filter(|&&i| wanted[i]).count());
                for (pos, &i) in ids.iter().enumerate() {
                    if pos < first {
                        assert_eq!(jobs[pos], (order[pos], i));
                        assert_eq!(slots[i], order[pos] as u32);
                    } else if wanted[i] {
                        assert!(jobs[first..keep].contains(&(slots[i] as usize, i)));
                    } else {
                        assert_eq!(slots[i], u32::MAX);
                    }
                }
                // victim() empties free before it pops the sweep window.
                let mut free: Vec<_> = jobs[keep..].iter().map(|j| j.0).collect();
                let mut sweep: Vec<_> = jobs[..keep].iter().map(|j| j.0).collect();
                for &slot in order.iter().rev().take(missing) {
                    assert_eq!(free.pop().or_else(|| sweep.pop()), Some(slot));
                }
                assert!(free.is_empty());
                assert_eq!(sweep, order[..first]);
            }
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn stream_winners_preserve_ranks_and_shared_slot() {
        // Three rows, repeated IDs, shared slot numerically equal to an ID.
        let mut rows = [3, 1, 1, 1, 3, 1, 4, 3, 1];
        let result = remap_stream_winners(&mut rows, 2, 5, 1, |wanted| {
            assert_eq!(wanted, [false, true, false, true, true]);
            Some(vec![u32::MAX, 43, u32::MAX, 18, 7])
        });
        assert_eq!(result, Some(()));
        assert_eq!(rows, [18, 43, 1, 43, 18, 1, 7, 18, 1]);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn stream_winners_reject_incomplete_rows_and_missing_experts() {
        for row in [vec![], vec![2, 1], vec![0, 1, 9], vec![0, 3, 7], vec![u32::MAX, 1, 7]] {
            let mut row = row;
            assert!(remap_stream_winners(&mut row, 2, 3, 7, |_| panic!("invalid row admitted")).is_none());
        }
        for map in [None, Some(vec![4]), Some(vec![4, u32::MAX, 5])] {
            assert!(remap_stream_winners(&mut [0, 1, 7], 2, 3, 7, |_| map).is_none());
        }
    }

    /// Two drafts drawn at 0.4 of the temperature and the rule that leaves the second one out: the token after the first
    /// comes as often as the model's own shares say, whatever the rule.
    #[cfg(any(feature = "cuda", feature = "gpu"))]
    #[test]
    fn drafts_left_out_leave_the_distribution_as_it_is() {
        use crate::sampler::{Sparse, SplitMix64, spec_accept_or_correct_sparse};
        let model: Sparse = vec![(0, 0.5), (1, 0.3), (2, 0.15), (3, 0.05)];
        let sharp = 2.5f32;
        let sum: f32 = model.iter().map(|x| x.1.powf(sharp)).sum();
        let drafter: Sparse = model.iter().map(|x| (x.0, x.1.powf(sharp) / sum)).collect();
        let mut rng = SplitMix64::new(7);
        let draw = |p: &Sparse, rng: &mut SplitMix64| {
            let mut r = rng.next_f32();
            p.iter().find(|x| { r -= x.1; r < 0.0 }).unwrap_or(&p[p.len() - 1]).0
        };
        let share = |d: u32| model[d as usize].1;
        // (a first draft sure to stand; the rule that looks at the second itself gives 0.62 for the likeliest)
        for by_itself in [false, true] {
            let (n, mut came) = (200_000, [0f32; 4]);
            for _ in 0..n {
                let d = draw(&drafter, &mut rng);
                let dist = [vec![(9, 1.0)], drafter.clone()];
                let kept = flash_keep(&[1.0, share(d)], if by_itself { &[] } else { &dist }, sharp);
                let t = if kept == 2 { spec_accept_or_correct_sparse(&model, &drafter, d, &mut rng, &mut Vec::new()).unwrap_or(d) } else { draw(&model, &mut rng) };
                came[t as usize] += 1.0 / n as f32;
            }
            let off = came.iter().zip(&model).map(|(a, b)| (a - b.1).abs()).fold(0f32, f32::max);
            assert_eq!(off < 0.01, !by_itself, "{came:?}");
        }
        // the best candidates: what they are is known from the row, the rule may look at them
        assert_eq!(flash_keep(&[0.9, 0.8, 0.5, 0.9], &[], 1.0), 2);
    }


    #[cfg(feature = "gpu")]
    #[test]
    fn pending_admission_cold_picks_keep_route_order() {
        let slots = [3, u32::MAX, 7, u32::MAX, 11, u32::MAX, 13, u32::MAX];
        assert_eq!(
            cold_picks_from_slots(&slots, 4, 4, &[3, 1, 0, 1]),
            Some(vec![3, 1, 1])
        );
        assert_eq!(cold_picks_from_slots(&slots, 4, 4, &[4]), None);
        assert_eq!(cold_picks_from_slots(&slots, 5, 4, &[0]), None);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn draft_gate_keeps_the_confident_prefix() {
        // off: every draft stays
        assert_eq!(draft_gate_keep(&[0.1, 0.1, 0.1], 0.0), 3);
        // cumulative: 0.9, 0.72, 0.36
        assert_eq!(draft_gate_keep(&[0.9, 0.8, 0.5], 0.5), 2);
        assert_eq!(draft_gate_keep(&[0.9, 0.8, 0.5], 0.3), 3);
        // never fewer than one draft, and a later confident cell does not rescue a cut chain
        assert_eq!(draft_gate_keep(&[0.2, 0.99, 0.99], 0.5), 1);
        assert_eq!(draft_gate_keep(&[0.9, 0.3, 0.99], 0.5), 1);
        assert_eq!(draft_gate_keep(&[f32::NAN, 0.9], 0.5), 1);
        assert_eq!(draft_gate_keep(&[], 0.5), 0);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn a_draft_list_is_the_texts_own_writing_system() {
        // "Ġп" and "ри" as byte-level pieces, a Latin word, a Han character, a lone byte
        let json = r#"{"model":{"vocab":{"ĠÐ¿":20000,"ÑĢÐ¸":20001,"word":20002,"ä¸Ń":20003,"Ð":20004},"merges":[]}}"#;
        let k = token_scripts(json.as_bytes(), 20010);
        assert_eq!(&k[20000..20005], &[1, 1, 0, 7, 0]);
        assert!(token_scripts(b"{}", 8).is_empty());
        let russian: Vec<u32> = (0..40).map(|i| if i % 2 == 0 { 20000 } else { 13 }).collect();
        assert_eq!(list_script(&russian, &k, 100_000), Some(1));
        // one token in ten of something else, and no more
        let mix = |n: usize| [vec![20002u32; n], vec![20001; 20 - n]].concat();
        assert_eq!(list_script(&mix(2), &k, 100_000), Some(1));
        assert_eq!(list_script(&mix(3), &k, 100_000), None);
        // common rows and special tokens name no writing system
        assert_eq!(list_script(&[5, 6, 7, 99_999], &k, 90_000), None);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn draft_chance_parses_or_is_off() {
        assert_eq!(draft_chance_parse("0.5:0.25"), Some((0.5, 0.25)));
        assert_eq!(draft_chance_parse(" 0.7 "), Some((0.7, 0.3)));
        for off in ["0", "", "x", "0.5:0", "1.5:0.3", "NaN"] {
            assert_eq!(draft_chance_parse(off), None, "{off:?}");
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn copy_frame_grows_with_the_copy_and_stops_at_the_request() {
        assert_eq!(copy_frame_parse("63"), Some((63, 2.0)));
        assert_eq!(copy_frame_parse("31:1"), Some((31, 1.0)));
        assert_eq!(copy_frame_parse("999"), Some((255, 2.0)));
        // fewer drafts than the smallest frame, a factor that is none
        assert_eq!(copy_frame_parse("15"), None);
        assert_eq!(copy_frame_parse("63:0"), None);
        assert_eq!(copy_frame_parse("x"), None);
        // nothing copied yet: a window; two windows of eight held: 32 tokens, then 64,
        // 128, 256
        assert_eq!(copy_frame_drafts(255, 2.0, 0, usize::MAX), None);
        assert_eq!(copy_frame_drafts(255, 2.0, 8, usize::MAX), None);
        assert_eq!(copy_frame_drafts(255, 2.0, 16, usize::MAX), Some(31));
        assert_eq!(copy_frame_drafts(255, 2.0, 48, usize::MAX), Some(63));
        assert_eq!(copy_frame_drafts(255, 2.0, 112, usize::MAX), Some(127));
        assert_eq!(copy_frame_drafts(255, 2.0, 240, usize::MAX), Some(255));
        assert_eq!(copy_frame_drafts(255, 4.0, 8, usize::MAX), Some(31));
        assert_eq!(copy_frame_drafts(63, 1.0, 16, usize::MAX), None);
        assert_eq!(copy_frame_drafts(63, 1.0, 32, usize::MAX), Some(31));
        // the configured most and the request's end bound it
        assert_eq!(copy_frame_drafts(31, 2.0, 500, usize::MAX), Some(31));
        assert_eq!(copy_frame_drafts(63, 2.0, 500, 40), Some(31));
        assert_eq!(copy_frame_drafts(63, 2.0, 500, 30), None);
    }

    #[cfg(feature = "gpu")]
    #[cfg(feature = "cuda")]
    #[test]
    fn copy_cursor_copies_and_learns_insertions() {
        // a plain copy
        let mut ids: Vec<u32> = vec![5, 6, 7, 8, 9, 1, 5];
        let mut cur = CopyCur::default();
        cur.account(&ids);
        cur.start(1, 1);
        assert_eq!(cur.draft(&ids, 4), vec![6, 7, 8, 9]);
        ids.extend([6, 7]);
        cur.account(&ids);
        assert_eq!(cur.at, Some(3));
        assert_eq!(cur.draft(&ids, 3), vec![8, 9, 1]);

        // an insertion before every 4: seen once it is only remembered, seen twice it is drafted
        let p: Vec<u32> = vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
        let mut ids = p.clone();
        ids.push(1);
        let mut cur = CopyCur::default();
        cur.account(&ids);
        cur.start(1, 1);
        ids.extend([2, 3, 100, 101, 4, 1, 2, 3]);
        cur.account(&ids);
        assert_eq!(cur.rules.get(&(3, 4)), Some(&(vec![100, 101], 1)));
        assert_eq!(cur.draft(&ids, 3), vec![4, 1, 2]);
        // the second time the insertion comes: inside it the rest of it is drafted, then the copy goes on
        ids.push(100);
        cur.account(&ids);
        assert_eq!(cur.draft(&ids, 3), vec![101, 4, 1]);
        ids.extend([101, 4, 1, 2, 3]);
        cur.account(&ids);
        assert_eq!(cur.rules.get(&(3, 4)).map(|r| r.1), Some(2));
        assert_eq!(&cur.draft(&ids, 4)[..3], &[100, 101, 4]);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn suffix_draft_continues_the_latest_longest_occurrence() {
        // the tail [1, 2, 3] occurred at 0..3; 9, 8 followed it
        assert_eq!(suffix_draft(&[1, 2, 3, 9, 8, 7, 1, 2, 3], 3, 2), (3, vec![9, 8]));
        // too short a match, an empty context, nothing asked for
        assert_eq!(suffix_draft(&[1, 2, 3, 9, 8, 7, 1, 2, 3], 4, 2), (0, vec![]));
        assert_eq!(suffix_draft(&[], 1, 2), (0, vec![]));
        assert_eq!(suffix_draft(&[1, 2, 1, 2], 2, 0), (0, vec![]));
        // the longer of two occurrences wins over the later one
        assert_eq!(suffix_draft(&[5, 1, 2, 3, 4, 0, 2, 3, 6, 0, 1, 2, 3], 2, 1), (3, vec![4]));
        // equal length: the later one
        assert_eq!(suffix_draft(&[2, 3, 4, 0, 2, 3, 6, 0, 2, 3], 2, 1), (3, vec![6]));
        // a period shorter than the draft runs through its own prediction
        assert_eq!(suffix_draft(&[7, 1, 2, 1, 2, 1, 2], 2, 5), (4, vec![1, 2, 1, 2, 1]));
        assert_eq!(suffix_draft(&[4, 4, 4], 1, 3), (2, vec![4, 4, 4]));
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn suffix_cfg_parses_and_clamps_to_the_frame() {
        let max = crate::gpu_wgpu::qwen4::TMAX - 1;
        assert_eq!(suffix_parse("6:12:5"), Some(SuffixCfg { ext: 6, strong: 12, max: 5 }));
        assert_eq!(suffix_parse("6"), Some(SuffixCfg { ext: 6, strong: 0, max }));
        assert_eq!(suffix_parse("0:8:99"), Some(SuffixCfg { ext: 0, strong: 8, max }));
        assert_eq!(suffix_parse("0:0"), None);
        assert_eq!(suffix_parse("x"), None);
        assert_eq!(suffix_parse(""), None);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn mtp_k_parses_and_clamps_to_the_frame() {
        assert_eq!(mtp_k(None), (3, false));
        for k in 1..=7 {
            assert_eq!(mtp_k(Some(&k.to_string())), (k, false));
        }
        assert_eq!(mtp_k(Some("0")), (1, true));
        assert_eq!(mtp_k(Some("8")), (7, true));
        assert_eq!(mtp_k(Some("four")), (3, true));
        // every accepted k leaves a window that fits one frame
        assert!(mtp_k(Some("99")).0 < crate::gpu_wgpu::qwen4::TMAX);
    }

    #[test]
    fn qwen4_score_takes_every_position_from_start_once() {
        // a document of n tokens runs its first n - 1; whatever the chunk (one row under the last-loop cache of a
        // looped stack), the rows scored are the positions start..n - 1, each once and in order
        for n in [2usize, 3, 9, 100] {
            let run = n - 1;
            for chunk in [1usize, 2, 7, 8, 64, 4096] {
                for start in [0usize, 1, 5, 8, 98, 99, 100, 500] {
                    let (mut pos, mut scored) = (0usize, Vec::new());
                    while pos < run {
                        let rows = chunk.min(run - pos);
                        let from = score_from(pos, rows, start);
                        assert!(from <= rows);
                        scored.extend(pos + from..pos + rows);
                        pos += rows;
                    }
                    let want: Vec<usize> = (start.min(run)..run).collect();
                    assert_eq!(scored, want, "n {n}, chunk {chunk}, start {start}");
                }
            }
        }
        // a chunk wholly before the start scores no row, one at or after it every row, one across it the rest
        assert_eq!(score_from(0, 8, 8), 8);
        assert_eq!(score_from(8, 8, 8), 0);
        assert_eq!(score_from(4, 8, 6), 2);
    }

    /// An expert in use is kept ahead of the ones seen once; one of an old subject is not.
    #[cfg(feature = "gpu")]
    #[test]
    fn a_favourite_expert_loses_its_place_when_unused() {
        let now = 10 * HOT_WINDOW;
        assert!(hot(2, now, now) && hot(9, now - HOT_WINDOW, now));
        assert!(!hot(1, now, now) && !hot(9, now - HOT_WINDOW - 1, now));
    }

    #[test]
    fn dynamic_pool_percent_is_bounded_per_policy() {
        // GLM's 40% default leaves a physical-VRAM reserve for static
        // attention/control tensors and transient cold-expert staging; the
        // operator may tune it, but never outside the policy envelope.
        assert_eq!(bounded_pool_pct(None, 40, 20, 60), 40);
        assert_eq!(bounded_pool_pct(Some("55"), 40, 20, 40), 40);
        assert_eq!(bounded_pool_pct(Some("999"), 40, 20, 40), 40);
        assert_eq!(bounded_pool_pct(Some("0"), 40, 20, 40), 20);
        assert_eq!(bounded_pool_pct(Some("bad"), 40, 20, 40), 40);
        // Qwen retains its established wider range independently.
        assert_eq!(bounded_pool_pct(Some("90"), 75, 25, 85), 85);
        assert_eq!(bounded_pool_slots(Some("9999"), 752, true), 752);
        assert_eq!(bounded_pool_slots(Some("9999"), 752, false), 9999);
    }

    #[test]
    fn active_tail_floor_uses_only_reachable_layers() {
        // The MiniCPM 35B graph leaves 13 of 40 MoE layers in its CPU tail.
        // A 512-slot arena therefore protects 39 owners per active layer,
        // not the generic 12-owner all-layer floor.
        assert_eq!(active_layer_floor(512, 40), 12);
        assert_eq!(active_layer_floor(512, 13), 39);
        assert!(active_layer_floor(512, 13) * 13 <= 512);
        // Never over-promise protected residency on an intentionally tiny
        // operator override.
        assert_eq!(active_layer_floor(16, 13), 1);
        assert_eq!(active_layer_floor(12, 13), 0);
    }

    #[test]
    fn deterministic_hash_tables_match_contract() {
        let q = Qwen4ExpConfig {
            hc_count: 4,
            hc_lowrank: 320,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            ple_layer_ids: vec![2],
            ple_embed_dim: 2560,
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 8,
            ngram_vocab_size_base: 20_000_000,
            make_ngram_vocab_size_divisible_by: 128,
            split_ngram_parts: 128,
            seed: 1234,
            latent_dim: None,
            latent_groups: None,
        };
        let (m, sizes, offsets) = ple_tables(&q, 248_320, 0);
        assert_eq!(
            m,
            [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        assert!(m.iter().all(|x| x & 1 == 1));
        assert_eq!(sizes.len(), 16);
        assert!(sizes.iter().all(|&x| is_prime(x as usize)));
        assert_eq!(offsets[0], 0);
        assert_eq!(offsets[1], sizes[0]);
    }

    #[test]
    fn eos_breaks_ngram_context_only_after_it() {
        let eos = 99;
        assert_eq!(shifted_token(&[1, 2], 3, 1, eos), 2);
        assert_eq!(shifted_token(&[1, eos], 3, 1, eos), eos);
        assert_eq!(shifted_token(&[1, 2], eos, 1, eos), 2);
        assert_eq!(shifted_token(&[], 3, 2, eos), eos);
    }

    // ── a looped stack (`qwen4_loop`) on the host path ──
    //
    // A made-up stack with the real one's shape: two streams of eight, six layers with GDN and QSA mixers in
    // turn, a routed MoE with a gated shared expert in every layer, no PLE. The core is layers 1..=4, with
    // cross-pass mixers before layers 2 and 4.

    use crate::pipeline::{Act, DenseFfn};
    use crate::qwen4_loop::testkit::{Rng, adapter, record};

    const LOOP_HIDDEN: usize = 8;
    const LOOP_HC: usize = 2;
    const LOOP_LAYERS: usize = 6;
    const LOOP_CORE: (usize, usize) = (1, 5);
    const LOOP_MIXERS: [usize; 2] = [2, 4];
    const LOOP_VOCAB: usize = 16;
    /// Nine positions: the QSA index then drops whole blocks of keys, so a pass reads a chosen part of its set.
    const LOOP_IDS: [u32; 9] = [3, 7, 1, 12, 7, 0, 9, 15, 4];

    struct LoopStack {
        globals: Globals,
        layers: Vec<Layer>,
        cfg: Cfg,
        inv_freq: Vec<f32>,
    }

    fn loop_mat(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> QTensor {
        QTensor::from_f32(rng.vec(rows * cols, scale), rows, cols)
    }

    fn loop_hc(rng: &mut Rng, cfg: &Cfg, inject: bool) -> GatedResidual {
        let n = cfg.hc * cfg.hidden;
        GatedResidual {
            norm: rng.vec(n, 0.1),
            down: loop_mat(rng, 3, n, 0.5),
            up: loop_mat(rng, n, 3, 0.5),
            inject: inject.then(|| loop_mat(rng, cfg.hc, n, 0.5)),
            down_idx: None,
            up_idx: None,
            inject_idx: None,
        }
    }

    fn loop_dense(rng: &mut Rng, hidden: usize, inter: usize) -> DenseFfn {
        DenseFfn {
            gate_proj: loop_mat(rng, inter, hidden, 0.5),
            up_proj: loop_mat(rng, inter, hidden, 0.5),
            down_proj: loop_mat(rng, hidden, inter, 0.5),
            act: Act::Silu,
            down_t: None,
            segs: Vec::new(),
        }
    }

    fn loop_moe(rng: &mut Rng, hidden: usize) -> MoeFfn {
        MoeFfn {
            router: loop_mat(rng, 4, hidden, 1.0),
            experts: (0..4).map(|_| loop_dense(rng, hidden, 6)).collect(),
            top_k: 2,
            norm_topk_prob: true,
            router_sigmoid: false,
            sigmoid_denom_eps: 1e-6,
            expert_bias: None,
            routed_scaling: 1.0,
            route_tau: None,
            shared: Some((loop_dense(rng, hidden, 6), Some(loop_mat(rng, 1, hidden, 0.5)))),
            stats: crate::pipeline::Tally::new(Vec::new()),
            act_sq: crate::pipeline::Tally::new(Vec::new()),
            act_rows: crate::pipeline::Tally::new(Vec::new()),
            mask: None,
            per_expert_scale: None,
            router_input_norm: false,
            resonance: None,
            grown: Vec::new(),
        }
    }

    fn loop_mixer(rng: &mut Rng, cfg: &Cfg, li: usize) -> Mixer {
        let h = cfg.hidden;
        if li.is_multiple_of(2) {
            let g = &cfg.gdn;
            let vd = g.num_v_heads * g.value_head_dim;
            Mixer::Gdn(GdnWeights {
                in_proj_qkv: loop_mat(rng, g.conv_dim(), h, 0.5),
                in_proj_z: loop_mat(rng, vd, h, 0.5),
                in_proj_a: loop_mat(rng, g.num_v_heads, h, 0.5),
                in_proj_b: loop_mat(rng, g.num_v_heads, h, 0.5),
                conv1d: rng.vec(g.conv_dim() * g.conv_kernel, 0.5),
                a_log: rng.vec(g.num_v_heads, 0.5),
                dt_bias: rng.vec(g.num_v_heads, 0.5),
                norm: rng.vec(g.value_head_dim, 0.5).into_iter().map(|v| 1.0 + v).collect(),
                out_proj: loop_mat(rng, h, vd, 0.5),
            })
        } else {
            Mixer::Qsa(QsaWeights {
                q_proj: loop_mat(rng, cfg.n_heads * cfg.head_dim * 2, h, 0.5),
                k_proj: loop_mat(rng, cfg.n_kv_heads * cfg.head_dim, h, 0.5),
                v_proj: loop_mat(rng, cfg.n_kv_heads * cfg.head_dim, h, 0.5),
                o_proj: loop_mat(rng, h, cfg.n_heads * cfg.head_dim, 0.5),
                q_norm: rng.vec(cfg.head_dim, 0.1),
                k_norm: rng.vec(cfg.head_dim, 0.1),
                index_qk: loop_mat(rng, (cfg.index_heads + cfg.index_kv_heads) * cfg.index_dim, h, 0.5),
                index_q_norm: rng.vec(cfg.index_dim, 0.1),
                index_k_norm: rng.vec(cfg.index_dim, 0.1),
            })
        }
    }

    /// The stack, the same weights at every call; `looped` is the adapter it runs under (None: stock).
    fn loop_stack(looped: Option<LoopAdapter>) -> LoopStack {
        let cfg = Cfg {
            hidden: LOOP_HIDDEN,
            hc: LOOP_HC,
            eps: 1e-6,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            rotary_dim: 4,
            index_heads: 1,
            index_kv_heads: 1,
            index_dim: 4,
            index_budget: 4,
            compress_ratio: 2,
            gdn: GdnCfg {
                num_v_heads: 2,
                num_k_heads: 2,
                key_head_dim: 2,
                value_head_dim: 2,
                conv_kernel: 3,
                hidden_size: LOOP_HIDDEN,
                rms_eps: 1e-6,
                output_gate_sigmoid: true,
            },
            ngram_size: 2,
            heads_per_ngram: 1,
            ple_kernel: 2,
            ple_dilation: 1,
            eos: 0,
        };
        let mut rng = Rng(0x51ED_270B);
        let layers = (0..LOOP_LAYERS)
            .map(|li| Layer {
                attn_hc: loop_hc(&mut rng, &cfg, true),
                mlp_hc: loop_hc(&mut rng, &cfg, true),
                mixer: loop_mixer(&mut rng, &cfg, li),
                moe: loop_moe(&mut rng, cfg.hidden),
                ple: None,
                expert_ids: Vec::new(),
                shared_ids: None,
                idx: None,
                latent: None,
                ahead: None,
            })
            .collect();
        let globals = Globals {
            embed: loop_mat(&mut rng, LOOP_VOCAB, cfg.hidden, 1.0),
            lm_head: loop_mat(&mut rng, LOOP_VOCAB, cfg.hidden, 1.0),
            head_hc: loop_hc(&mut rng, &cfg, false),
            lm_head_idx: None,
            embed_idx: None,
            skeleton_idxs: Vec::new(),
            looped,
        };
        LoopStack { globals, layers, cfg, inv_freq: vec![1.0, 0.01] }
    }

    /// An adapter for the stack; `gates` 0 is the adapter whose every gate is exactly zero.
    fn loop_adapter(passes: usize, kv: KvPolicy, gates: f32) -> LoopAdapter {
        adapter(record(LOOP_HC, LOOP_HIDDEN, LOOP_CORE, &LOOP_MIXERS, 3), passes, kv, gates, 0xA11CE)
    }

    /// Logits of `ids` at positions `from..`, through `forward_token`.
    fn loop_run(fx: &LoopStack, state: &mut State, ids: &[u32], from: usize) -> Vec<Vec<f32>> {
        crate::gpu::cpu_scope(|| {
            ids.iter()
                .enumerate()
                .map(|(i, &id)| {
                    let mut logits = Vec::new();
                    forward_token(&fx.globals, &fx.layers, &fx.cfg, state, id, from + i, &fx.inv_freq, None, &mut logits, true);
                    logits
                })
                .collect()
        })
    }

    fn loop_bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
        rows.iter().map(|r| r.iter().map(|v| v.to_bits()).collect()).collect()
    }

    fn loop_copy(st: &LayerState) -> LayerState {
        LayerState {
            gdn: st.gdn.clone(),
            qsa: QsaState { raw_keys: st.qsa.raw_keys.clone(), keys: st.qsa.keys.clone(), values: st.qsa.values.clone() },
            ple_history: st.ple_history.clone(),
            ple_history_rows: st.ple_history_rows,
        }
    }

    /// The looped token written out over whole stock states, with nothing of `loop_token`'s bookkeeping. Per
    /// loop: one stock state per pass, pass `p` running its core layers on state `p` alone. Last loop: one
    /// state, whose core layers are put back from a whole copy made before pass 0, ahead of every extra pass.
    fn loop_reference(fx: &LoopStack, a: &LoopAdapter, ids: &[u32]) -> Vec<Vec<f32>> {
        let (cs, ce) = a.core();
        let per_loop = a.kv() == KvPolicy::PerLoop;
        let mut states: Vec<State> = (0..if per_loop { a.passes() } else { 1 }).map(|_| State::new(fx.layers.len())).collect();
        let mut times = StepTimes::default();
        crate::gpu::cpu_scope(|| {
            ids.iter()
                .enumerate()
                .map(|(pos, &id)| {
                    let mut step = |st: &mut State, li: usize| {
                        layer_step(&fx.layers, &fx.cfg, st, None, li, 0, id, pos, &fx.inv_freq, None, &mut times)
                    };
                    let mut emb = vec![0f32; fx.cfg.hidden];
                    fx.globals.embed.row_f32(id as usize, &mut emb);
                    states[0].hyper = emb.repeat(fx.cfg.hc);
                    for li in 0..cs {
                        step(&mut states[0], li);
                    }
                    let anchor = states[0].hyper.clone();
                    let found: Vec<LayerState> = (cs..ce).map(|li| loop_copy(&states[0].layers[li])).collect();
                    for li in cs..ce {
                        step(&mut states[0], li);
                    }
                    let mut exit = std::mem::take(&mut states[0].hyper);
                    for p in 1..a.passes() {
                        let set = if per_loop { p } else { 0 };
                        let mut x = vec![0f32; anchor.len()];
                        a.entry(p, &anchor, &exit, &mut x);
                        for li in cs..ce {
                            if let Some(m) = a.mixer_at(li) {
                                a.mix(p, m, &exit, &mut x);
                            }
                            if !per_loop {
                                states[0].layers[li] = loop_copy(&found[li - cs]);
                            }
                            states[set].hyper = x;
                            step(&mut states[set], li);
                            x = std::mem::take(&mut states[set].hyper);
                        }
                        exit = x;
                    }
                    states[0].hyper = exit;
                    for li in ce..fx.layers.len() {
                        step(&mut states[0], li);
                    }
                    let (hidden, _) = hc_mix(&fx.globals.head_hc, &states[0].hyper, &fx.cfg, None);
                    let mut logits = vec![0f32; fx.globals.lm_head.rows()];
                    fx.globals.lm_head.matvec(&hidden, &mut logits, None);
                    logits
                })
                .collect()
        })
    }

    // ── a prompt with an image on the host path (`qwen4_vision::Media`) ──

    /// The fixture's prompt with a 2×2 image (four tokens) at positions 2..6, its rows `rows` (the ids' own
    /// embeddings when None) and its positions from `mrope_positions` (or the plain ones when `plain`).
    fn image_prompt(fx: &LoopStack, rows: Option<Vec<f32>>, plain: bool) -> std::sync::Arc<crate::qwen4_vision::Media> {
        let h = fx.cfg.hidden;
        let rows = rows.unwrap_or_else(|| {
            let mut r = vec![0f32; 4 * h];
            for (row, &id) in r.chunks_mut(h).zip(&LOOP_IDS[2..6]) {
                fx.globals.embed.row_f32(id as usize, row);
            }
            r
        });
        let n = LOOP_IDS.len();
        let mrope = if plain { (0..n as i64).map(|p| [p; 3]).collect() } else { crate::sensenova::mrope_positions(n, &[(2, 1, 2, 2)]) };
        // two rotary frequencies: the first turns by t, the second by h
        std::sync::Arc::new(crate::qwen4_vision::Media::for_test(LOOP_IDS.to_vec(), h, vec![(2, 4)], rows, mrope, [1, 1, 0]))
    }

    /// The last logits of the prompt through `forward_tokens` (the host's batched prompt) and through
    /// `forward_token` one token at a time.
    fn image_logits(fx: &LoopStack, media: Option<std::sync::Arc<crate::qwen4_vision::Media>>) -> (Vec<f32>, Vec<f32>) {
        crate::gpu::cpu_scope(|| {
            let mut st = State::new(LOOP_LAYERS);
            st.media = media.clone();
            let mut batch = Vec::new();
            forward_tokens(&fx.globals, &fx.layers, &fx.cfg, &mut st, &LOOP_IDS, 0, &fx.inv_freq, None, &mut batch, true);
            let mut st = State::new(LOOP_LAYERS);
            st.media = media;
            let rows = loop_run(fx, &mut st, &LOOP_IDS, 0);
            (batch, rows.last().cloned().unwrap_or_default())
        })
    }

    #[test]
    fn qwen4_image_rows_and_positions_reach_the_host_path() {
        let fx = loop_stack(None);
        let close = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-4 * (1.0 + x.abs()));
        let (text, text_tok) = image_logits(&fx, None);
        assert!(close(&text, &text_tok));
        // the ids' own rows at their plain positions: the text's logits, bit for bit
        let (same, same_tok) = image_logits(&fx, Some(image_prompt(&fx, None, true)));
        assert_eq!(loop_bits(&[same, same_tok]), loop_bits(&[text.clone(), text_tok]));
        // the tower's rows, then their 2-D positions too: each changes the answer, and the batched prompt
        // agrees with the token-by-token one
        let mut rng = Rng(0x1A6E);
        let rows = rng.vec(4 * fx.cfg.hidden, 1.0);
        let (img, img_tok) = image_logits(&fx, Some(image_prompt(&fx, Some(rows.clone()), true)));
        assert!(close(&img, &img_tok));
        assert!(!close(&img, &text));
        let (pos, pos_tok) = image_logits(&fx, Some(image_prompt(&fx, Some(rows), false)));
        assert!(close(&pos, &pos_tok));
        assert!(!close(&pos, &img));
    }

    #[test]
    fn qwen4_loop_zero_gates_leave_the_stock_logits() {
        // Every extra pass then starts from the anchor and takes no message: it repeats pass 0 on a state that
        // saw what pass 0's saw, so the stack gives the stock rows unless a pass disturbed another's state.
        let stock = loop_stack(None);
        let want = loop_bits(&loop_run(&stock, &mut State::new(LOOP_LAYERS), &LOOP_IDS, 0));
        for kv in [KvPolicy::PerLoop, KvPolicy::LastLoop] {
            for passes in [2, 3, 5] {
                let fx = loop_stack(Some(loop_adapter(passes, kv, 0.0)));
                let got = loop_bits(&loop_run(&fx, &mut State::new(LOOP_LAYERS), &LOOP_IDS, 0));
                assert_eq!(got, want, "T={passes} {}", kv.name());
            }
        }
    }

    #[test]
    fn qwen4_loop_per_loop_runs_each_pass_on_a_state_of_its_own() {
        let stock = loop_bits(&loop_run(&loop_stack(None), &mut State::new(LOOP_LAYERS), &LOOP_IDS, 0));
        for passes in [2, 3, 4] {
            let fx = loop_stack(Some(loop_adapter(passes, KvPolicy::PerLoop, 0.4)));
            let got = loop_run(&fx, &mut State::new(LOOP_LAYERS), &LOOP_IDS, 0);
            assert!(got.iter().flatten().all(|v| v.is_finite()));
            let want = loop_reference(&fx, &loop_adapter(passes, KvPolicy::PerLoop, 0.4), &LOOP_IDS);
            assert_eq!(loop_bits(&got), loop_bits(&want), "T={passes}");
            // the passes do something: no row is the stock one
            assert!(loop_bits(&got).iter().zip(&stock).all(|(g, s)| g != s), "T={passes}");
        }
    }

    #[test]
    fn qwen4_loop_last_loop_keeps_the_last_pass_alone() {
        for passes in [2, 3, 4] {
            let fx = loop_stack(Some(loop_adapter(passes, KvPolicy::LastLoop, 0.4)));
            let got = loop_run(&fx, &mut State::new(LOOP_LAYERS), &LOOP_IDS, 0);
            assert!(got.iter().flatten().all(|v| v.is_finite()));
            let want = loop_reference(&fx, &loop_adapter(passes, KvPolicy::LastLoop, 0.4), &LOOP_IDS);
            assert_eq!(loop_bits(&got), loop_bits(&want), "T={passes}");
        }
    }

    #[test]
    fn qwen4_loop_cache_policies_part_after_the_first_token() {
        // At position 0 every pass starts from an empty state under either policy. From position 1 on a pass
        // reads its own earlier writes under one and the last pass's under the other.
        let rows = |kv| {
            let fx = loop_stack(Some(loop_adapter(3, kv, 0.4)));
            loop_bits(&loop_run(&fx, &mut State::new(LOOP_LAYERS), &LOOP_IDS, 0))
        };
        let (per, last) = (rows(KvPolicy::PerLoop), rows(KvPolicy::LastLoop));
        assert_eq!(per[0], last[0]);
        assert!(per[1..].iter().zip(&last[1..]).all(|(a, b)| a != b));
    }

    #[test]
    fn qwen4_loop_state_sets_keep_step() {
        let n = LOOP_IDS.len();
        let (cs, ce) = LOOP_CORE;
        let fx = loop_stack(Some(loop_adapter(3, KvPolicy::PerLoop, 0.4)));
        let cfg = &fx.cfg;
        let (raw, kv) = (n * cfg.index_kv_heads * cfg.index_dim, n * cfg.n_kv_heads * cfg.head_dim);
        let holds = |st: &LayerState, li: usize| match &fx.layers[li].mixer {
            Mixer::Gdn(_) => st.gdn.len() == cfg.gdn.state_len() && st.qsa.keys.is_empty(),
            Mixer::Qsa(_) => st.qsa.raw_keys.len() == raw && st.qsa.keys.len() == kv && st.qsa.values.len() == kv,
        };
        let mut state = State::new(LOOP_LAYERS);
        loop_run(&fx, &mut state, &LOOP_IDS, 0);
        assert!((0..LOOP_LAYERS).all(|li| holds(&state.layers[li], li)));
        assert_eq!(state.loop_layers.len(), 2);
        for set in &state.loop_layers {
            assert_eq!(set.len(), ce - cs);
            assert!((cs..ce).all(|li| holds(&set[li - cs], li)));
        }
        // a pass's set is its own: pass 1 did not store what pass 0 stored
        assert_ne!(state.loop_layers[0][0].qsa.keys, state.layers[cs].qsa.keys);
        assert_ne!(state.loop_layers[0][0].qsa.keys, state.loop_layers[1][0].qsa.keys);

        // one set under the last-loop cache, a row a position whatever the pass count
        let fx = loop_stack(Some(loop_adapter(3, KvPolicy::LastLoop, 0.4)));
        let mut state = State::new(LOOP_LAYERS);
        loop_run(&fx, &mut state, &LOOP_IDS, 0);
        assert!(state.loop_layers.is_empty());
        assert!((0..LOOP_LAYERS).all(|li| holds(&state.layers[li], li)));
    }

    #[test]
    fn qwen4_loop_reset_and_replay_act_on_every_set() {
        for kv in [KvPolicy::PerLoop, KvPolicy::LastLoop] {
            let fx = loop_stack(Some(loop_adapter(3, kv, 0.4)));
            let mut state = State::new(LOOP_LAYERS);
            let whole = loop_bits(&loop_run(&fx, &mut state, &LOOP_IDS, 0));

            state.reset();
            let empty = |st: &LayerState| st.gdn.is_empty() && st.qsa.raw_keys.is_empty() && st.qsa.keys.is_empty() && st.qsa.values.is_empty();
            assert!(state.layers.iter().chain(state.loop_layers.iter().flatten()).all(empty), "{}", kv.name());
            assert!(state.loop_anchor.is_empty() && state.loop_prev.is_empty() && state.loop_keep.iter().all(Vec::is_empty));

            // The host caches fall behind the sequence (a device path that turned off): the next token rebuilds
            // them from the token history, every set with them.
            let mut state = State::new(LOOP_LAYERS);
            loop_run(&fx, &mut state, &LOOP_IDS[..5], 0);
            state.host_pos = 0;
            let tail = loop_bits(&loop_run(&fx, &mut state, &LOOP_IDS[5..], 5));
            assert_eq!(tail, whole[5..], "{}", kv.name());

            // a second sequence on the same state starts from nothing
            let again = loop_bits(&loop_run(&fx, &mut state, &LOOP_IDS, 0));
            assert_eq!(again, whole, "{}", kv.name());
        }
    }

    #[test]
    fn qwen4_loop_a_step_back_reruns_the_kept_tokens() {
        // A scorer's trie walk: the sequence stands past a branch point and the next token is asked for at
        // it. The branch must read what a fresh run of the kept tokens leaves, in every state set.
        let (cs, ce) = LOOP_CORE;
        let branch: [u32; 3] = [11, 2, 14];
        let cases = [None, Some((3, KvPolicy::PerLoop)), Some((2, KvPolicy::PerLoop)), Some((3, KvPolicy::LastLoop))];
        for case in cases {
            let fx = loop_stack(case.map(|(passes, kv)| loop_adapter(passes, kv, 0.4)));
            let what = case.map_or("stock".to_string(), |(passes, kv)| format!("T={passes} {}", kv.name()));
            let mut state = State::new(LOOP_LAYERS);
            // the stack stands at the end of the whole sequence every time, on the one state
            for at in [6usize, 1, 4] {
                let mut ids = LOOP_IDS[..at].to_vec();
                ids.extend_from_slice(&branch);
                let want = loop_bits(&loop_run(&fx, &mut State::new(LOOP_LAYERS), &ids, 0));
                loop_run(&fx, &mut state, &LOOP_IDS, 0);
                let got = loop_bits(&loop_run(&fx, &mut state, &branch, at));
                assert_eq!(got, want[at..], "{what}: branch at {at}");
                assert_eq!((state.pos, state.host_pos), (ids.len(), ids.len()), "{what}: branch at {at}");
                assert_eq!(state.token_history, ids, "{what}: branch at {at}");
                // every set holds the branch's positions and no row of the sequence it left
                let rows = ids.len() * fx.cfg.n_kv_heads * fx.cfg.head_dim;
                let sets = match case {
                    Some((passes, KvPolicy::PerLoop)) => passes - 1,
                    _ => 0,
                };
                assert_eq!(state.loop_layers.len(), sets, "{what}");
                for li in (cs..ce).filter(|&li| matches!(fx.layers[li].mixer, Mixer::Qsa(_))) {
                    assert_eq!(state.layers[li].qsa.keys.len(), rows, "{what}: layer {li}");
                    for set in &state.loop_layers {
                        assert_eq!(set[li - cs].qsa.keys.len(), rows, "{what}: layer {li}");
                    }
                }
            }
            // a step back inside the branch itself: the walk goes on from a deeper node
            let mut ids = LOOP_IDS[..4].to_vec();
            ids.extend_from_slice(&[branch[0], 5]);
            let want = loop_bits(&loop_run(&fx, &mut State::new(LOOP_LAYERS), &ids, 0));
            let got = loop_bits(&loop_run(&fx, &mut state, &[5], 5));
            assert_eq!(got, want[5..], "{what}: second branch");
        }
    }

    #[test]
    fn qwen4_loop_prompt_goes_a_token_a_call() {
        // with no card selected nothing of a looped prompt runs on one: a call of more tokens would only hide
        // them from the caller's cancel flag
        let _gpu_env = crate::gpu::test_gpu_env("0");
        let fx = loop_stack(Some(loop_adapter(2, KvPolicy::PerLoop, 0.4)));
        assert_eq!(prefill_call_for(&fx.globals, &State::new(LOOP_LAYERS)), 1);
        // a stock stack keeps the chunk its backend takes
        let stock = if crate::gpu::enabled_here() { prefill_call() } else { host_chunk() };
        assert_eq!(prefill_call_for(&loop_stack(None).globals, &State::new(LOOP_LAYERS)), stock);
        let (looped, plain, state) = (&fx.globals, &loop_stack(None).globals, &State::new(LOOP_LAYERS));
        crate::gpu::cpu_scope(|| {
            let n = host_chunk();
            assert_eq!(prefill_end(looped, state, 3, 100), 4);
            assert_eq!(prefill_end(plain, state, 0, n + n / 8), n + n / 8);
            assert_eq!(prefill_end(plain, state, 0, n + n / 2), n);
            assert_eq!(prefill_end(plain, state, n, n + n / 2), n + n / 2);
        });
    }

    #[test]
    fn qwen4_loop_keeps_the_stack_off_the_cards() {
        // no card is selected: every looped stack is the host path's
        let _gpu_env = crate::gpu::test_gpu_env("0");
        let fx = loop_stack(Some(loop_adapter(2, KvPolicy::PerLoop, 0.4)));
        assert_eq!(loop_passes(&fx.globals), 2);
        let mut state = State::new(LOOP_LAYERS);
        // whatever cleared the switches (a new cut of the stack does), a forward sets them again first
        // (the CUDA switch only where no CUDA path is built: that path walks the passes itself)
        let cuda_off = !cfg!(feature = "cuda");
        loop_run(&fx, &mut state, &LOOP_IDS[..1], 0);
        assert!(state.device_off && state.cuda_off == cuda_off);
        state.device_off = false;
        state.cuda_off = false;
        let mut logits = Vec::new();
        crate::gpu::cpu_scope(|| forward_tokens(&fx.globals, &fx.layers, &fx.cfg, &mut state, &LOOP_IDS[1..3], 1, &fx.inv_freq, None, &mut logits, true));
        assert!(state.device_off && state.cuda_off == cuda_off);
        assert_eq!(state.pos, 3);

        let stock = loop_stack(None);
        assert_eq!(loop_passes(&stock.globals), 1);
        let mut state = State::new(LOOP_LAYERS);
        loop_host_only(&stock.globals, &mut state);
        assert!(!state.device_off && !state.cuda_off);
    }

    /// Under the wgpu backend the frames walk the per-loop cache (an unrolled device stack) and leave the
    /// last-loop cache to the host path; the load line says which.
    #[cfg(feature = "gpu")]
    #[test]
    fn qwen4_loop_wgpu_card_takes_the_per_loop_cache() {
        let _gpu_env = crate::gpu::test_gpu_env("wgpu");
        if loop_on_cuda() || std::env::var("CMF_QWEN_DEVICE").as_deref() == Ok("0") {
            return;
        }
        let (per, last) = (loop_adapter(2, KvPolicy::PerLoop, 0.4), loop_adapter(2, KvPolicy::LastLoop, 0.4));
        assert!(loop_on_wgpu(&per) && loop_on_card(&per) && !loop_on_wgpu(&last) && !loop_on_card(&last));
        assert!(loop_place(&per).starts_with("wgpu card, a state slot for every pass"), "{}", loop_place(&per));
        assert!(loop_place(&last).starts_with("host path (the wgpu card walks the per_loop cache alone)"), "{}", loop_place(&last));
        if std::env::var_os("CMF_QWEN_LOOP_MTP").is_none() {
            assert!(loop_drafts(&per) && loop_place(&per).contains("MTP drafts on"));
        }
        assert!(!loop_drafts(&last) && loop_place(&last).ends_with("MTP drafts off"));
        for (a, off) in [(per, false), (last, true)] {
            let fx = loop_stack(Some(a));
            let mut state = State::new(LOOP_LAYERS);
            loop_host_only(&fx.globals, &mut state);
            assert_eq!(state.device_off, off);
            // no device state is up yet: the first call of a prompt is one token
            assert_eq!(prefill_call_for(&fx.globals, &state), 1);
        }
    }

    #[test]
    fn qwen4_loop_prefill_is_the_token_loop() {
        // a prompt chunk and the same ids token by token leave the same row
        let fx = loop_stack(Some(loop_adapter(3, KvPolicy::PerLoop, 0.4)));
        let by_token = loop_bits(&loop_run(&fx, &mut State::new(LOOP_LAYERS), &LOOP_IDS, 0));
        let mut state = State::new(LOOP_LAYERS);
        let mut logits = Vec::new();
        crate::gpu::cpu_scope(|| forward_tokens(&fx.globals, &fx.layers, &fx.cfg, &mut state, &LOOP_IDS, 0, &fx.inv_freq, None, &mut logits, true));
        assert_eq!(loop_bits(&[logits]), by_token[LOOP_IDS.len() - 1..]);
    }

    #[test]
    fn qwen4_host_prompt_by_layers_is_the_token_loop() {
        // in one chunk and in two, and the token after the prompt finds the same state
        let fx = loop_stack(None);
        let by_token = loop_run(&fx, &mut State::new(LOOP_LAYERS), &LOOP_IDS, 0);
        let close = |got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len());
            assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-4), "{got:?} {want:?}");
        };
        let n = LOOP_IDS.len() - 1;
        for cut in [n, 4] {
            let mut state = State::new(LOOP_LAYERS);
            let mut logits = Vec::new();
            crate::gpu::cpu_scope(|| {
                for (a, b) in [(0, cut), (cut, n)].into_iter().filter(|(a, b)| a < b) {
                    assert!(prompt_host(&fx.globals, &fx.layers, &fx.cfg, &mut state, &LOOP_IDS[a..b], a, &fx.inv_freq, None, &mut logits, true));
                    close(&logits, &by_token[b - 1]);
                }
            });
            assert_eq!(state.token_history, LOOP_IDS[..n]);
            close(&loop_run(&fx, &mut state, &LOOP_IDS[n..], n)[0], &by_token[n]);
        }
    }

    #[test]
    fn qwen4_loop_taps_of_an_extra_pass_carry_its_number() {
        assert_eq!(pass_label("attn_out", 0), "attn_out");
        assert_eq!(pass_label("attn_out", 2), "attn_out_p2");
    }

    // ── a looped stack on the wgpu card (`forward_tokens_card` over the unrolled device stack) ──
    //
    // The host fixture's shape at widths the device kernels take, written as a CMF file: the frames bind the
    // file's bytes (f16 hyper-connection, projection and router matrices, q4tp experts, a q8_2f head). Six layers
    // with GDN and QSA mixers in turn, the core layers 1..=4 with cross-pass mixers before layers 2 and 4.
    #[cfg(feature = "gpu")]
    mod card {
        use super::super::*;
        use super::loop_bits;
        use crate::qwen4_loop::testkit::{Rng, adapter, record};
        use cortiq_core::CMF_VERSION;
        use cortiq_core::format::{CmfHeader, TensorSpec};
        use cortiq_core::quant::{GROUP_SIZE, encode_q8_2f, f32_to_f16, q4tp_code_stride, q4tp_put_code, q4tp_sections};
        use cortiq_core::types::QuantType;

        const HIDDEN: usize = 256;
        const LAYERS: usize = 6;
        const CORE: (usize, usize) = (1, 5);
        const MIXERS: [usize; 2] = [2, 4];
        const VOCAB: usize = 64;
        const EXPERTS: usize = 8;
        const INTER: usize = 64;
        const LOW: usize = 16;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 32;
        const IX_HEADS: usize = 2;
        const IX_DIM: usize = 32;
        /// GDN: value heads, key heads, key and value head widths, conv kernel.
        const GDN: (usize, usize, usize, usize, usize) = (4, 2, 32, 32, 4);

        struct Stack {
            dir: std::path::PathBuf,
            model: Arc<CmfModel>,
            /// Hyper-connection streams.
            hc: usize,
            inv_freq: Vec<f32>,
        }

        impl Drop for Stack {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.dir);
            }
        }

        fn f32s(name: String, shape: &[usize], vals: Vec<f32>) -> TensorSpec {
            TensorSpec { name, dtype: TensorDtype::F32, shape: shape.to_vec(), data: vals.iter().flat_map(|v| v.to_le_bytes()).collect() }
        }

        fn f16s(name: String, rows: usize, cols: usize, rng: &mut Rng, scale: f32) -> TensorSpec {
            let data = rng.vec(rows * cols, scale).into_iter().flat_map(|v| f32_to_f16(v).to_le_bytes()).collect();
            TensorSpec { name, dtype: TensorDtype::F16, shape: vec![rows, cols], data }
        }

        /// A valid q4tp matrix: random nibbles and rung codes under a per-row ladder that puts the weights near
        /// +-0.1.
        fn q4tp(name: String, rows: usize, cols: usize, rng: &mut Rng) -> TensorSpec {
            let bits = |rng: &mut Rng| {
                rng.next();
                rng.0 >> 33
            };
            let gpr = cols / GROUP_SIZE;
            let stride = q4tp_code_stride(gpr);
            let (params_off, codes_off, _) = q4tp_sections(rows, cols);
            let mut b = vec![0u8; codes_off + rows * stride];
            for byte in b[..params_off].iter_mut() {
                *byte = bits(rng) as u8;
            }
            for r in 0..rows {
                let p = params_off + r * 4;
                let (lo, st) = (-7.0 + 0.25 * rng.next(), 0.06 + 0.01 * rng.next());
                b[p..p + 2].copy_from_slice(&f32_to_f16(lo).to_le_bytes());
                b[p + 2..p + 4].copy_from_slice(&f32_to_f16(st).to_le_bytes());
                let crow = &mut b[codes_off + r * stride..codes_off + (r + 1) * stride];
                for g in 0..gpr {
                    q4tp_put_code(crow, g, (bits(rng) % 32) as usize);
                }
            }
            TensorSpec { name, dtype: TensorDtype::Q4TiledP, shape: vec![rows, cols], data: b }
        }

        fn hc_mix_w(specs: &mut Vec<TensorSpec>, rng: &mut Rng, p: &str, streams: usize, inject: bool) {
            let n = streams * HIDDEN;
            specs.push(f32s(format!("{p}hc_norm.weight"), &[n], rng.vec(n, 0.1)));
            specs.push(f16s(format!("{p}input_mix_weight_down.weight"), LOW, n, rng, 0.1));
            specs.push(f16s(format!("{p}input_mix_weight_up.weight"), n, LOW, rng, 0.5));
            if inject {
                specs.push(f16s(format!("{p}block_inject_weight.weight"), streams, n, rng, 0.1));
            }
        }

        /// The stack with `hc` streams as a file in a directory of its own, the same weights at every call.
        fn stack(tag: &str, hc: usize) -> Stack {
            let (nv, nk, dk, dv, kk) = GDN;
            let (cdim, vd) = (2 * nk * dk + nv * dv, nv * dv);
            let h = HIDDEN;
            let mut rng = Rng(0x51ED_C4FD);
            let r = &mut rng;
            let mut specs = vec![f16s("model.embed_tokens.weight".into(), VOCAB, h, r, 1.0)];
            let head = r.vec(VOCAB * h, 0.2);
            specs.push(TensorSpec { name: "lm_head.weight".into(), dtype: TensorDtype::Q8_2f, shape: vec![VOCAB, h], data: encode_q8_2f(&head, VOCAB, h) });
            hc_mix_w(&mut specs, r, "model.hyper_connection_mixer.", hc, false);
            for li in 0..LAYERS {
                let p = format!("model.layers.{li}.");
                hc_mix_w(&mut specs, r, &format!("{p}attn_hyper_connection."), hc, true);
                hc_mix_w(&mut specs, r, &format!("{p}mlp_hyper_connection."), hc, true);
                if li.is_multiple_of(2) {
                    let q = format!("{p}linear_attn.");
                    for (n, rows, cols) in [("in_proj_qkv", cdim, h), ("in_proj_z", vd, h), ("in_proj_a", nv, h), ("in_proj_b", nv, h), ("out_proj", h, vd)] {
                        specs.push(f16s(format!("{q}{n}.weight"), rows, cols, r, 0.08));
                    }
                    specs.push(f32s(format!("{q}conv1d.weight"), &[cdim, 1, kk], r.vec(cdim * kk, 0.5)));
                    specs.push(f32s(format!("{q}A_log"), &[nv], r.vec(nv, 0.5)));
                    specs.push(f32s(format!("{q}dt_bias"), &[nv], r.vec(nv, 0.5)));
                    specs.push(f32s(format!("{q}norm.weight"), &[dv], r.vec(dv, 0.5).into_iter().map(|v| 1.0 + v).collect()));
                } else {
                    let q = format!("{p}self_attn.");
                    for (n, rows, cols) in [
                        ("q_proj", HEADS * HEAD_DIM * 2, h),
                        ("k_proj", KV_HEADS * HEAD_DIM, h),
                        ("v_proj", KV_HEADS * HEAD_DIM, h),
                        ("o_proj", h, HEADS * HEAD_DIM),
                        ("indexer.index_qk_proj", (IX_HEADS + 1) * IX_DIM, h),
                    ] {
                        specs.push(f16s(format!("{q}{n}.weight"), rows, cols, r, 0.08));
                    }
                    for (n, len) in [("q_norm", HEAD_DIM), ("k_norm", HEAD_DIM), ("indexer.q_norm", IX_DIM), ("indexer.k_norm", IX_DIM)] {
                        specs.push(f32s(format!("{q}{n}.weight"), &[len], r.vec(len, 0.1)));
                    }
                }
                specs.push(f16s(format!("{p}mlp.gate.weight"), EXPERTS, h, r, 0.2));
                specs.push(f16s(format!("{p}mlp.shared_expert_gate.weight"), 1, h, r, 0.1));
                let expert = |specs: &mut Vec<TensorSpec>, r: &mut Rng, e: &str| {
                    for (n, rows, cols) in [("gate_proj", INTER, h), ("up_proj", INTER, h), ("down_proj", h, INTER)] {
                        specs.push(q4tp(format!("{p}mlp.{e}.{n}.weight"), rows, cols, r));
                    }
                };
                for e in 0..EXPERTS {
                    expert(&mut specs, r, &format!("experts.{e}"));
                }
                expert(&mut specs, r, "shared_expert");
            }
            let types: Vec<&str> = (0..LAYERS).map(|li| if li.is_multiple_of(2) { "LinearAttention" } else { "FullAttention" }).collect();
            let arch: ModelArch = serde_json::from_value(serde_json::json!({
                "arch_name": "qwen4_exp",
                "hidden_size": h,
                "intermediate_size": INTER,
                "num_layers": LAYERS,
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
                    "hc_count": hc,
                    "hc_lowrank": LOW,
                    "indexer_n_heads": IX_HEADS,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": IX_DIM,
                    "indexer_budget": 4,
                    "indexer_compress_ratio": 2,
                    "ple_layer_ids": Vec::<usize>::new(),
                    "ple_embed_dim": 0,
                    "ple_conv_kernel_size": 2,
                    "ngram_size": 2,
                    "heads_per_ngram": 1,
                    "ngram_vocab_size_base": 0,
                    "make_ngram_vocab_size_divisible_by": 1,
                    "split_ngram_parts": 1,
                    "seed": 0
                }
            }))
            .expect("arch");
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
            let dir = std::env::temp_dir().join(format!("cortiq-qwen4-loop-card-{}-{tag}-{hc}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("m.cmf");
            CmfModel::write(&path, &header, &specs, None, None).unwrap();
            let model = Arc::new(CmfModel::open(&path).unwrap());
            let half = HEAD_DIM / 4;
            Stack { dir, model, hc, inv_freq: (0..half).map(|i| 10_000f32.powf(-(i as f32) / half as f32)).collect() }
        }

        /// The stack's ids: positions enough for the QSA index to drop blocks of keys and for a prompt chunk of
        /// more than one frame.
        fn ids(n: usize) -> Vec<u32> {
            let mut rng = Rng(0x1D5);
            (0..n).map(|_| ((rng.next() * 0.5 + 0.5) * VOCAB as f32) as u32 % VOCAB as u32).collect()
        }

        fn loop_adapter(fx: &Stack, passes: usize, gates: f32) -> LoopAdapter {
            adapter(record(fx.hc, HIDDEN, CORE, &MIXERS, 6), passes, KvPolicy::PerLoop, gates, 0xCA7D)
        }

        /// Whether the wgpu device is up for a test that holds `CMF_GPU=wgpu`; a test without one is skipped.
        fn card_up() -> bool {
            let up = crate::gpu_wgpu::selected_and_up() == Some(true);
            if !up {
                eprintln!("no wgpu device: skipped");
            }
            up
        }

        /// The stack loaded for one sequence, under the adapter it runs with (None: stock).
        struct Run<'a> {
            fx: &'a Stack,
            globals: Globals,
            layers: Vec<Layer>,
            cfg: Cfg,
            state: State,
            at: usize,
        }

        impl<'a> Run<'a> {
            fn new(fx: &'a Stack, looped: Option<LoopAdapter>) -> Self {
                let (mut globals, layers, cfg, state) = load(&fx.model, fx.model.arch()).expect("the stack loads");
                globals.looped = looped;
                Self { fx, globals, layers, cfg, state, at: 0 }
            }

            /// The next `ids` in one call, the logits of the last. `card`: on the device, which must take the
            /// call; else on the host path alone at its exact precision (the int8 activation rows of the default
            /// host kernels are an approximation the card does not make).
            fn feed(&mut self, ids: &[u32], card: bool) -> Vec<f32> {
                let mut logits = Vec::new();
                let mut go = || forward_tokens(&self.globals, &self.layers, &self.cfg, &mut self.state, ids, self.at, &self.fx.inv_freq, None, &mut logits, true);
                if card {
                    go();
                    assert!(self.state.dev.is_some() && !self.state.device_off, "the card took position {}", self.at);
                } else {
                    crate::gpu::cpu_scope(|| crate::qtensor::float_activations_scope(go));
                }
                assert_eq!(logits.len(), VOCAB);
                self.at += ids.len();
                logits
            }

            /// A draft round's verify window without the draft head (`spec_round_card`): `ids` in one frame with
            /// the recurrent state kept per token, then every row past the first `keep` taken back. The logits
            /// of the kept rows.
            fn window(&mut self, ids: &[u32], keep: usize) -> Vec<Vec<f32>> {
                let mut logits = Vec::new();
                self.state.verify_window = true;
                let ok = forward_tokens_device(&self.globals, &self.layers, &self.cfg, &mut self.state, ids, self.at, &self.fx.inv_freq, None, &mut logits, true);
                self.state.verify_window = false;
                assert!(ok && !self.state.device_off, "the card took the window at {}", self.at);
                let win = self.state.window_rows.take().expect("the window's rows");
                assert_eq!(win.rows, ids.len());
                if keep < ids.len() {
                    let g = device_geom(&self.cfg, &self.layers[0].moe, false);
                    let dev = self.state.dev.as_mut().unwrap();
                    assert!(dev.restore(&g, keep));
                    let cut = self.state.token_history.len() - (ids.len() - keep);
                    self.state.token_history.truncate(cut);
                    self.state.pos = self.at + keep;
                    dev.pos = self.state.pos;
                }
                self.at += keep;
                (0..keep).map(|t| win.floats(t)).collect()
            }
        }

        /// The logits rows of `ids`: the first `prompt` as one prompt call (its last row), every later id a
        /// decode step.
        fn rows(fx: &Stack, looped: Option<LoopAdapter>, ids: &[u32], prompt: usize, card: bool) -> Vec<Vec<f32>> {
            rows_whole(fx, looped, ids, prompt, card).0
        }

        /// `rows`, and whether the card held every expert of the stack while it ran them (its budget decides).
        fn rows_whole(fx: &Stack, looped: Option<LoopAdapter>, ids: &[u32], prompt: usize, card: bool) -> (Vec<Vec<f32>>, bool) {
            let mut run = Run::new(fx, looped);
            let mut out = vec![run.feed(&ids[..prompt], card)];
            out.extend(ids[prompt..].iter().map(|id| run.feed(std::slice::from_ref(id), card)));
            (out, run.state.resident_all)
        }

        /// The largest difference of two runs' rows, relative to the largest logit of the second.
        fn apart(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
            assert_eq!(a.len(), b.len());
            let (mut d, mut m) = (0f32, 0f32);
            for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
                assert!(x.is_finite() && y.is_finite());
                d = d.max((x - y).abs());
                m = m.max(y.abs());
            }
            d / m.max(1e-30)
        }

        /// What separates the card's f32 sums from the host path on this stack (measured: 2e-6 on Metal).
        const CARD_TOL: f32 = 1e-4;

        /// The same against the host on this card. Matrix units take f16 operands in prompt frames, about 1e-4 of
        /// the logits here, and that can turn a close choice (the experts, the blocks the QSA index keeps): on an L4
        /// 3.3e-3 in one row of two prompts, 2e-6 with `CMF_COOP=0`. The host alone moves by up to 0.3 when the
        /// embeddings' last f16 bits change. The bound is the one of these kernels' own test (`pair_coop_matches_scalar`);
        /// a loop that went wrong is off by `moved`, half the logits.
        fn card_tol() -> f32 {
            let units = crate::gpu_wgpu::coop_matrix_active() || crate::gpu_wgpu::metal4::on();
            if units { 3e-2 } else { CARD_TOL }
        }

        /// One pass through the unrolled path (the slot map of a one-pass adapter is the identity, and the loop
        /// has no act): the stock frames' logits, bit for bit. Two streams and four: with four the mixes are the
        /// HC v3 kernels where the adapter builds them.
        #[test]
        fn qwen4_loop_card_one_pass_is_the_stock_frames() {
            let _gpu_env = crate::gpu::test_gpu_env("wgpu");
            if !card_up() {
                return;
            }
            let ids = ids(36);
            for hc in [2, 4] {
                let fx = stack("one-pass", hc);
                for prompt in [6, 30] {
                    let stock = rows(&fx, None, &ids, prompt, true);
                    let one = rows(&fx, Some(loop_adapter(&fx, 1, 0.3)), &ids, prompt, true);
                    assert_eq!(loop_bits(&one), loop_bits(&stock), "{hc} streams, a prompt of {prompt}");
                }
            }
        }

        /// Zero gates: every extra pass starts from the anchor and takes no message, so it repeats pass 0 on a
        /// state of its own that saw what pass 0's saw. The stock logits come back unless a pass disturbed
        /// another's slot, a hook ran out of order, or the anchor was kept without the block before it. With
        /// four streams the stock frames take that block into the HC v3 mix where the hooked frames land it
        /// first: the same sum, bit for bit. That holds on a card with a slot for every expert. A card with fewer
        /// sums a block in two parts, the winners it holds and the ones staged for the frame (the cold pass), and
        /// an extra pass finds resident what the pass before it staged: the same terms in another order, so the
        /// logits agree to the f32 sums' rounding there.
        #[test]
        fn qwen4_loop_card_zero_gates_repeat_the_stock_logits() {
            let _gpu_env = crate::gpu::test_gpu_env("wgpu");
            if !card_up() {
                return;
            }
            let ids = ids(36);
            for hc in [2, 4] {
                let fx = stack("zero-gates", hc);
                for prompt in [6, 30] {
                    let (stock, stock_whole) = rows_whole(&fx, None, &ids, prompt, true);
                    for passes in [2, 3] {
                        let (got, whole) = rows_whole(&fx, Some(loop_adapter(&fx, passes, 0.0)), &ids, prompt, true);
                        if stock_whole && whole {
                            assert_eq!(loop_bits(&got), loop_bits(&stock), "{hc} streams, T={passes}, a prompt of {prompt}");
                        } else {
                            let d = apart(&got, &stock);
                            eprintln!("qwen4 loop card: zero gates, {hc} streams, T={passes}, a prompt of {prompt}, experts streamed through the card's slots: {d:.3e} from the stock logits");
                            assert!(d <= CARD_TOL, "{hc} streams, T={passes}, a prompt of {prompt}: {d}");
                        }
                    }
                }
            }
        }

        /// The card against the looped host path, token by token: a prompt chunk of one frame (6 tokens) or of
        /// three (30: 8, 14 and 8), then decode steps. The loop moves the logits by a large part of their size,
        /// and the card follows the host to what its f32 sums cost. Two streams: this fixture's four-stream
        /// stock stack parts from the host at the first position whose attention index drops a block, so the
        /// host is no reference for it.
        #[test]
        fn qwen4_loop_card_matches_the_looped_host() {
            let _gpu_env = crate::gpu::test_gpu_env("wgpu");
            if !card_up() {
                return;
            }
            let fx = stack("host", 2);
            let ids = ids(36);
            for prompt in [6, 30] {
                let stock_host = rows(&fx, None, &ids, prompt, false);
                let base = apart(&rows(&fx, None, &ids, prompt, true), &stock_host);
                eprintln!("qwen4 loop card: stock stack, a prompt of {prompt}: card vs host {base:.3e}");
                assert!(base <= card_tol(), "the stock stack on the card: {base}");
                for passes in [2, 3] {
                    let card = rows(&fx, Some(loop_adapter(&fx, passes, 0.3)), &ids, prompt, true);
                    let host = rows(&fx, Some(loop_adapter(&fx, passes, 0.3)), &ids, prompt, false);
                    let (d, moved) = (apart(&card, &host), apart(&host, &stock_host));
                    eprintln!("qwen4 loop card: T={passes}, a prompt of {prompt}: card vs host {d:.3e}, looped vs stock {moved:.3e}");
                    assert!(moved >= 0.05, "T={passes}: the loop moves the logits ({moved})");
                    assert!(d <= card_tol(), "T={passes}, a prompt of {prompt}: {d}");
                }
            }
        }

        /// A prompt longer than a stream frame (`TROWS` rows): on a card that streams its prompt the slots run
        /// frame after frame, each frame's anchor and exit parked between them; the rows after the prompt are
        /// the looped host's whichever path read it.
        #[test]
        fn qwen4_loop_card_prompt_over_two_frames() {
            let _gpu_env = crate::gpu::test_gpu_env("wgpu");
            if !card_up() {
                return;
            }
            let fx = stack("frames", 2);
            let prompt = crate::gpu_wgpu::qwen4::TROWS + 44;
            let ids = ids(prompt + 4);
            let stock_host = rows(&fx, None, &ids, prompt, false);
            let base = apart(&rows(&fx, None, &ids, prompt, true), &stock_host);
            eprintln!("qwen4 loop card: stock stack, a prompt of {prompt}: card vs host {base:.3e}");
            assert!(base <= card_tol(), "the stock stack on the card: {base}");
            for passes in [2, 3] {
                let before = super::super::LOOP_STREAMED.load(std::sync::atomic::Ordering::Relaxed);
                let card = rows(&fx, Some(loop_adapter(&fx, passes, 0.3)), &ids, prompt, true);
                let streamed = super::super::LOOP_STREAMED.load(std::sync::atomic::Ordering::Relaxed) - before;
                let host = rows(&fx, Some(loop_adapter(&fx, passes, 0.3)), &ids, prompt, false);
                let (d, moved) = (apart(&card, &host), apart(&host, &stock_host));
                eprintln!("qwen4 loop card: T={passes}, a prompt of {prompt} ({streamed} tokens streamed): card vs host {d:.3e}, looped vs stock {moved:.3e}");
                assert!(moved >= 0.05, "T={passes}: the loop moves the logits ({moved})");
                assert!(d <= card_tol(), "T={passes}, a prompt of {prompt}: {d}");
            }
        }

        /// A draft round's window over the unrolled slots: four tokens in one frame, the last two of them
        /// drafts that do not stand, taken back in every pass's state; the sequence then goes on with the
        /// tokens that do. Every row the round keeps and every row after it is the looped host's.
        #[test]
        fn qwen4_loop_card_window_takes_back_every_pass() {
            let _gpu_env = crate::gpu::test_gpu_env("wgpu");
            if !card_up() {
                return;
            }
            let fx = stack("window", 2);
            let ids = ids(14);
            for passes in [2, 3] {
                let host = rows(&fx, Some(loop_adapter(&fx, passes, 0.3)), &ids, 6, false);
                let mut run = Run::new(&fx, Some(loop_adapter(&fx, passes, 0.3)));
                let mut got = vec![run.feed(&ids[..6], true)];
                // positions 6 and 7 stand; the two drafts behind them are other tokens than the sequence's
                let wrong = |id: u32| (id + 1 + VOCAB as u32 / 2) % VOCAB as u32;
                got.extend(run.window(&[ids[6], ids[7], wrong(ids[8]), wrong(ids[9])], 2));
                assert_eq!((run.at, run.state.pos), (8, 8));
                got.extend(ids[8..].iter().map(|id| run.feed(std::slice::from_ref(id), true)));
                let d = apart(&got, &host);
                eprintln!("qwen4 loop card: T={passes}, a window of four with two rows taken back: card vs host {d:.3e}");
                assert!(d <= card_tol(), "T={passes}: {d}");
                // the same window with nothing taken back leaves other rows behind it: the drafts were seen
                let mut kept = Run::new(&fx, Some(loop_adapter(&fx, passes, 0.3)));
                kept.feed(&ids[..6], true);
                kept.window(&[ids[6], ids[7], wrong(ids[8]), wrong(ids[9])], 4);
                let after = kept.feed(&ids[10..11], true);
                assert!(apart(&[after], &host[5..6]) > 100.0 * CARD_TOL, "T={passes}: the drafts change what follows them");
            }
        }
    }
}
