//! DFlash 2: a drafter that proposes a block of tokens in one pass.
//!
//! The drafter is a few Qwen3-shaped layers beside its target. It never reads
//! the target's tokens before the anchor: what it knows of the text comes from
//! several of the target's layer outputs, joined a row at a time and projected
//! into every draft layer's keys and values.
//!
//! ```text
//! context   t = norm(FC · [target layer outputs of a row])
//!           K_l = rot(norm(Wk_l · t)), V_l = Wv_l · t          kept per position
//!           (a layer may be without rotation, and each has a window of its own)
//! block     rows = [anchor, MASK, …, MASK] at positions a, a + 1, …
//!           x = norm(h); x, d = conv_in(x)                     grouped causal conv over the rows
//!           q, k, v = W · x; attention over K_l, V_l before a and the block's own rows (not causal)
//!           h += conv_out(O · y, d); the MLP is wrapped the same way
//! tokens    logits = head · norm(h) (the target's head), its top candidates re-scored
//!           in order by the selector: unary + (P[prev] ⊙ S·h) · C[candidate]
//! ```
//!
//! Row j ≥ 1 of the block drafts the token at position a + j. The sidecar
//! (`<stem>.dflash.cmf`, namespace `dflash.`) is written by `cortiq convert
//! --dflash-sidecar`; the embedding and the head are the target's.

use crate::pool::Pool;
use crate::qtensor::{QTensor, sgemm_public};
use crate::qwen4_exp::GatedResidual;
use cortiq_core::quant::f16_to_f32;
use cortiq_core::format::SelectionDescriptor;
use cortiq_core::{CmfModel, TensorDtype};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const SIDECAR_ARCH: &str = "dflash2_sidecar";
/// Where a sidecar's header keeps its router (`RouteFit`), under `provenance`.
pub const ROUTE_KEY: &str = "dflash_route";
pub const NAMESPACE: &str = "dflash.";
/// Positions past a layer's window a drafter still keeps the context for:
/// the rounds the next block is anchored further on by.
pub const BLOCK_SLACK: usize = 256;
/// Context rows projected per pass: bounds the joined-taps buffer.
const CONTEXT_CHUNK: usize = 64;
/// The same through wgpu's matrix units, which unpack a matrix once a pass: Muse Glimmer's first round after a long
/// prompt took 1.6 s on an L4 at 64 rows, most of it 36 unpacks of a 221M-weight matrix.
const CONTEXT_CHUNK_WGPU: usize = 512;
/// Context rows that may wait unsettled (`queue_context`): 100 KB a row on
/// the 27B's five tapped layers.
const PENDING_ROWS: usize = 512;

/// `<stem>.dflash.cmf` beside the target `<stem>.cmf`.
pub fn sidecar_path(main: &Path) -> PathBuf {
    let name = main.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if name.ends_with(".dflash.cmf") {
        return main.to_path_buf();
    }
    let stem = name.strip_suffix(".cmf").unwrap_or(&name);
    main.with_file_name(format!("{stem}.dflash.cmf"))
}

/// `<stem>.dmtp.cmf`: a block drafter that starts from the MTP head's draft (`Geometry::behind`). A name of its own, so
/// that a release which does not know it goes on with the `.dflash.cmf` beside it.
pub fn dmtp_path(main: &Path) -> PathBuf {
    let name = main.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if name.ends_with(".dmtp.cmf") {
        return main.to_path_buf();
    }
    let stem = name.strip_suffix(".cmf").unwrap_or(&name);
    main.with_file_name(format!("{stem}.dmtp.cmf"))
}

/// Routed experts: a CUDA plan streams them into slots of their own.
#[cfg(feature = "cuda")]
fn routed(main: &CmfModel) -> bool {
    main.tensors.iter().any(|t| t.name.contains(".experts."))
}

/// Whether a drafter lies beside `main` and the selected card holds both of them whole, with a gigabyte for the K/V:
/// a drafter that pushes the trunk's layers off the card costs more than its drafts save. On CUDA three eighths of the
/// trunk may be missing: the gate/up pairs past the card take turns in a slot of it (`gpu_cuda::hyb::PairSlot`; Muse
/// Glimmer's q2tp on an RTX 3060 12 GB: 54 tok/s with the drafter, 23 without).
pub fn fits_beside(main: &CmfModel) -> bool {
    let Ok(side) = std::fs::metadata(sidecar_path(&main.path)) else { return false };
    if cfg!(target_os = "macos") || !crate::gpu::enabled() {
        return false;
    }
    // the embedding table stays with the host
    let trunk: u64 = main.tensors.iter().filter(|t| !t.name.contains("embed_tokens")).map(|t| t.nbytes as u64).sum();
    #[cfg(feature = "cuda")]
    if crate::gpu::cuda_active() && trunk - trunk / 8 * 3 + side.len() + (1 << 29) <= crate::gpu_cuda::card_free() as u64 {
        return !routed(main);
    }
    trunk + side.len() + (1 << 30) <= crate::gpu::vram_budget()
}

/// A drafter behind the target's MTP head (DMTP, arXiv 2611.37561). The head's draft T1 is the block's second row, so
/// the rows from it on draft what follows T1; the head's hidden row is added to T1's embedding through a low-rank map:
///
/// ```text
/// rows      [anchor, T1 + up (down norm(h_head)), MASK, ...], each repeated into the streams of a hyper state R
/// half      x = mix(R); x, d = conv_in(x); y = sub-layer(x); R += conv_out(y, d) 2 sigmoid(inject norm(R) / streams)
/// attention o ((softmax(q k) v) sigmoid(gate x)), a quarter of a head rotated
/// tokens    logits = head mix_last(R) of the rows from T1 on, then the selector with T1 before the first of them
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Behind {
    /// Streams of the block's hyper state and the rank of their mix.
    pub streams: usize,
    pub lowrank: usize,
    /// Dimensions of a head that turn with the position, from its first on.
    pub rotary_dims: usize,
    /// Rank of the map from the head's hidden row to T1's embedding.
    pub residual_rank: usize,
    /// The MLP half's output is cut to +-this; 0: it is not.
    pub clip: f32,
    /// Row `j` takes the token `mask_token + j - 1`, not the same one in every row.
    pub mask_run: bool,
}

/// What a DFlash 2 checkpoint's config fixes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Geometry {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    /// Rows of a block: the anchor and `block − 1` drafts.
    pub block: usize,
    pub mask_token: u32,
    pub conv_group: usize,
    pub conv_kernel: usize,
    pub selector_rank: usize,
    pub selector_top: usize,
    /// The target's layers whose outputs a context row joins, zero-based:
    /// the output of layer `id`, before any norm.
    pub taps: Vec<usize>,
    pub target_layers: usize,
    /// Positions a block row sees back; 0 is all of them.
    pub window: usize,
    /// The same per layer where the layers differ (a full-attention layer
    /// among sliding ones: 0). Empty: `window` for every layer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub windows: Vec<usize>,
    /// Layers whose queries and keys carry no rotary position.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub no_rope: Vec<usize>,
    pub rope_theta: f64,
    pub eps: f64,
    /// A block row sees the block's rows up to its own only (SpecForge's causal drafters); without it every one.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub causal: bool,
    /// A drafter that starts from the MTP head's draft, in a `<stem>.dmtp.cmf`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub behind: Option<Behind>,
}

impl Geometry {
    /// The geometry a sidecar declares.
    pub fn of(model: &CmfModel) -> Result<Self, String> {
        if model.arch().arch_name != SIDECAR_ARCH {
            return Err(format!("{} is not a DFlash sidecar", model.arch().arch_name));
        }
        let v = model.header.provenance.as_ref().and_then(|p| p.get("dflash")).ok_or("the sidecar's header has no dflash record")?;
        let g: Self = serde_json::from_value(v.clone()).map_err(|e| format!("the sidecar's dflash record: {e}"))?;
        if g.layers == 0
            || g.block < 2
            || g.taps.is_empty()
            || g.kv_heads == 0
            || g.heads % g.kv_heads != 0
            || g.head_dim % 2 != 0
            || g.conv_group == 0
            || g.hidden % g.conv_group != 0
            || !(g.windows.is_empty() || g.windows.len() == g.layers)
            || g.no_rope.iter().any(|&l| l >= g.layers)
            || g.behind.as_ref().is_some_and(|b| {
                g.block < 3 || b.streams == 0 || b.lowrank == 0 || b.residual_rank == 0 || b.rotary_dims % 2 != 0 || b.rotary_dims > g.head_dim
            })
        {
            return Err(format!("unsupported DFlash geometry {g:?}"));
        }
        Ok(g)
    }

    /// Width of a context row as the target hands it over.
    pub fn tap_width(&self) -> usize {
        self.taps.len() * self.hidden
    }

    /// Positions a block row of `layer` sees back; 0 is all of them.
    pub fn window_of(&self, layer: usize) -> usize {
        self.windows.get(layer).copied().unwrap_or(self.window)
    }

    /// Whether `layer` rotates its queries and keys by position.
    pub fn rotary(&self, layer: usize) -> bool {
        !self.no_rope.contains(&layer)
    }
}

struct Conv {
    /// `[stage][offset][hidden]`: stage 0 goes before the sub-layer, 1 after.
    base: Vec<f32>,
    proj: Small,
}

/// A small matrix (a kernel projection, the selector's) unpacked to f32: the
/// host has it applied to a block's rows before a submission to the device
/// would come back.
struct Small {
    w: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Small {
    fn of(t: QTensor) -> Self {
        let (rows, cols) = (t.rows(), t.cols());
        let mut w = vec![0f32; rows * cols];
        for (r, row) in w.chunks_exact_mut(cols).enumerate() {
            t.row_f32(r, row);
        }
        Self { w, rows, cols }
    }

    /// `[b][rows]` from `x`, `[b][cols]`. The rows go across the pool's
    /// threads: `sgemm_public` runs one thread on x86, and a block's ten
    /// kernel projections took 260 ms of a 340 ms block that way.
    fn apply(&self, x: &[f32], b: usize, pool: Option<&Pool>) -> Vec<f32> {
        let (rows, cols) = (self.rows, self.cols);
        let mut out = vec![0f32; b * rows];
        let Some(pool) = pool.filter(|_| b * rows * cols >= 1 << 20 && rows >= 64) else {
            sgemm_public(b, rows, cols, 1.0, x, cols, &self.w, cols, true, &mut out, rows);
            return out;
        };
        struct SendPtr(*mut f32);
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}
        impl SendPtr {
            fn at(&self, i: usize) -> *mut f32 {
                // SAFETY: callers index inside the buffer the pointer came from.
                unsafe { self.0.add(i) }
            }
        }
        let dst = SendPtr(out.as_mut_ptr());
        pool.run_rows(rows, &|r0, r1| {
            let n = r1 - r0;
            let mut part = vec![0f32; b * n];
            sgemm_public(b, n, cols, 1.0, x, cols, &self.w[r0 * cols..r1 * cols], cols, true, &mut part, n);
            for bi in 0..b {
                // SAFETY: the chunks' row ranges are disjoint, so no two
                // workers write the same element; `out` outlives the run.
                unsafe {
                    std::ptr::copy_nonoverlapping(part[bi * n..].as_ptr(), dst.at(bi * rows + r0), n);
                }
            }
        });
        out
    }
}

struct Layer {
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q: QTensor,
    k: QTensor,
    v: QTensor,
    o: QTensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate: QTensor,
    up: QTensor,
    down: QTensor,
    attn_conv: Conv,
    mlp_conv: Conv,
}

/// A layer's keys and values of the context positions, per KV head, a row of
/// `head_dim` per position.
#[derive(Default)]
struct Ctx {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Rows that fell out of the layer's window and were let go: the layer
    /// holds positions `first + dropped .. first + len`.
    dropped: usize,
}

pub struct Drafter {
    pub g: Geometry,
    /// The sidecar's router, when it carries one.
    pub route: Option<Route>,
    model: Arc<CmfModel>,
    fc: QTensor,
    hidden_norm: Vec<f32>,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    sel: Small,
    /// Directory indices of the predecessor and successor codebooks.
    books: [usize; 2],
    inv_freq: Vec<f32>,
    ctx: Vec<Ctx>,
    /// The context covers positions `first .. first + len`; a layer holds
    /// the part of them its window still reaches (`Ctx::dropped`).
    first: usize,
    len: usize,
    /// Rows that wait to become context (`queue_context`): their layer
    /// outputs, from position `first + len` on.
    pending: Vec<f32>,
    /// Matrices go to the device when it takes them.
    device: bool,
    /// Matrices that read the same rows go to the device in one submission
    /// (`CMF_DFLASH_FUSED=0`: a submission each).
    fused: bool,
    /// The block as one submission on wgpu (`gpu_wgpu::dflash_dev`), built
    /// at the first block; `Err` once it declined.
    #[cfg(feature = "gpu")]
    dev: std::sync::Mutex<Option<Result<crate::gpu_wgpu::dflash_dev::Dev, ()>>>,
    /// The same on CUDA (`gpu_cuda::DflashDev`), its context made on the card.
    #[cfg(feature = "cuda")]
    cdev: std::sync::Mutex<Option<Result<crate::gpu_cuda::DflashDev, ()>>>,
    /// The trunk's `CmfModel::uid` while its CUDA plan keeps room for these weights (0: it does not).
    #[cfg(feature = "cuda")]
    beside: u64,
}

fn vector(model: &CmfModel, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let name = format!("{NAMESPACE}{name}");
    let e = model.tensor(&name).ok_or_else(|| format!("the sidecar has no {name}"))?;
    if e.dtype != TensorDtype::F32 || e.shape.iter().product::<usize>() != len {
        return Err(format!("{name}: {:?} {:?}, expected {len} f32", e.dtype, e.shape));
    }
    Ok(model.entry_bytes(e).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// Where a block's time goes (`CMF_DFLASH_TIME=1`): microseconds in the kernel
/// projections, the attention projections, the attention itself, its output
/// projection, the MLP, and the blocks counted.
static STAGE_US: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

fn stage_timed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_DFLASH_TIME").is_ok())
}

/// Run `f`, its time added to stage `i` when the stages are timed.
fn stage<T>(i: usize, f: impl FnOnce() -> T) -> T {
    if !stage_timed() {
        return f();
    }
    let t = std::time::Instant::now();
    let r = f();
    STAGE_US[i].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    r
}

/// A line of the stages' average milliseconds a block, when they are timed.
pub fn stage_report() -> Option<String> {
    let v: Vec<f64> = STAGE_US.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed) as f64).collect();
    (stage_timed() && v[5] > 0.0).then(|| {
        let ms = |i: usize| v[i] / 1e3 / v[5];
        format!("a block: kernel projections {:.1} ms, q k v {:.1}, attention {:.1}, o {:.1}, MLP {:.1}", ms(0), ms(1), ms(2), ms(3), ms(4))
    })
}

/// Which drafter a round is for, as the sidecar keeps it: a subspace of the
/// target's rows at the tip for the rounds this block won and one for the
/// rounds the target's own MTP chain won, each fitted on its own rows alone
/// (`router::fit_descriptor`, the engine's recon-argmin routing). `cortiq
/// dflash-route-fit` writes it.
#[derive(Clone, Serialize, Deserialize)]
pub struct RouteFit {
    pub block: SelectionDescriptor,
    pub chain: SelectionDescriptor,
    /// Rounds each was fitted on.
    pub block_rows: usize,
    pub chain_rows: usize,
}

struct Subspace {
    mean: Vec<f32>,
    basis: Vec<f32>,
    rank: usize,
}

impl Subspace {
    fn of(d: &SelectionDescriptor, hidden: usize) -> Result<Self, String> {
        let (mean, basis) = (crate::router::decode_f16(&d.mean), crate::router::decode_f16(&d.basis));
        match (mean, basis) {
            (Some(mean), Some(basis)) if mean.len() == hidden && basis.len() == d.rank * hidden => Ok(Self { mean, basis, rank: d.rank }),
            _ => Err(format!("a router subspace is not {hidden} wide at rank {}", d.rank)),
        }
    }
}

/// A sidecar's router, ready to read rows.
pub struct Route {
    block: Subspace,
    chain: Subspace,
}

impl Route {
    pub fn of(fit: &RouteFit, hidden: usize) -> Result<Self, String> {
        Ok(Self { block: Subspace::of(&fit.block, hidden)?, chain: Subspace::of(&fit.chain, hidden)? })
    }

    /// How much better the block's subspace holds the target's row `row`
    /// than the chain's does: above zero the round is the block's.
    pub fn margin(&self, row: &[f32]) -> f32 {
        let n = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        let unit: Vec<f32> = row.iter().map(|v| v / n).collect();
        let err = |s: &Subspace| crate::router::recon_error(&unit, &s.mean, &s.basis, s.rank);
        err(&self.chain) - err(&self.block)
    }
}

fn matrix(model: &Arc<CmfModel>, name: &str, rows: usize, cols: usize) -> Result<QTensor, String> {
    let name = format!("{NAMESPACE}{name}");
    let t = QTensor::from_model(model, &name)?;
    if t.rows() != rows || t.cols() != cols {
        return Err(format!("{name}: [{}, {}], expected [{rows}, {cols}]", t.rows(), t.cols()));
    }
    Ok(t)
}

/// `x · rsqrt(mean(x²) + eps) ⊙ w`, a row of `w.len()` at a time.
fn rms(x: &mut [f32], w: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(w.len()) {
        let ms = row.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / w.len() as f64;
        let s = 1.0 / (ms as f32 + eps).sqrt();
        for (v, g) in row.iter_mut().zip(w) {
            *v = *v * s * g;
        }
    }
}

/// A draft layer's tensors as the sidecar holds them.
pub(crate) struct PartLayer {
    pub in_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub attn_base: Vec<f32>,
    pub mlp_base: Vec<f32>,
    pub attn_proj: QTensor,
    pub mlp_proj: QTensor,
    pub q: QTensor,
    pub k: QTensor,
    pub v: QTensor,
    pub o: QTensor,
    pub gate: QTensor,
    pub up: QTensor,
    pub down: QTensor,
}

/// The tensors of a drafter behind the MTP head (`Behind`) that a plain block does not have.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct PartBehind {
    /// Per layer: the mix before attention, the one before the MLP, the attention's output gate.
    pub layers: Vec<(GatedResidual, GatedResidual, QTensor)>,
    pub mixer: GatedResidual,
    /// T1's residual: the norm of the head's hidden row, the map down and up.
    pub norm: Vec<f32>,
    pub down: QTensor,
    pub up: QTensor,
}

/// The sidecar's tensors for a target whose device runs the block inside its own passes
/// (`gpu_cuda/qwen4/dflash.rs`): nothing is unpacked here.
pub(crate) struct Parts {
    pub g: Geometry,
    pub layers: Vec<PartLayer>,
    /// What a drafter behind the MTP head has beside them.
    pub behind: Option<PartBehind>,
    pub fc: QTensor,
    pub hidden_norm: Vec<f32>,
    pub norm: Vec<f32>,
    pub sel: QTensor,
    pub inv_freq: Vec<f32>,
    books: [usize; 2],
    model: Arc<CmfModel>,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl Parts {
    /// The sidecar beside `main`, when there is one; it must have been converted for this very file.
    pub(crate) fn for_target(main: &CmfModel) -> Option<Result<Self, String>> {
        Self::at(sidecar_path(&main.path), main)
    }

    /// The same of the drafter that starts from the MTP head's draft (`dmtp_path`).
    pub(crate) fn behind_target(main: &CmfModel) -> Option<Result<Self, String>> {
        Self::at(dmtp_path(&main.path), main)
    }

    fn at(path: PathBuf, main: &CmfModel) -> Option<Result<Self, String>> {
        path.exists().then(|| {
            let p = Self::of(Arc::new(CmfModel::open(&path).map_err(|e| format!("{}: {e}", path.display()))?))?;
            bound(&p.model, &p.g, main).map(|()| p)
        })
    }

    fn of(model: Arc<CmfModel>) -> Result<Self, String> {
        let g = Geometry::of(&model)?;
        let (hs, ffn, qd, kd) = (g.hidden, g.intermediate, g.heads * g.head_dim, g.kv_heads * g.head_dim);
        let conv = 2 * g.conv_kernel * (hs / g.conv_group);
        // such a drafter's norms are stored around zero, and mixes stand where a plain block has its layer norms
        let hyper = g.behind.is_some();
        let gain = |w: Vec<f32>| -> Vec<f32> { if hyper { w.into_iter().map(|x| x + 1.0).collect() } else { w } };
        let layers = (0..g.layers)
            .map(|i| {
                let p = format!("layers.{i}");
                let v = |n: &str, len: usize| vector(&model, &format!("{p}.{n}"), len);
                let own = |n: &str, len: usize| if hyper { Ok(Vec::new()) } else { v(n, len) };
                let m = |n: &str, r: usize, c: usize| matrix(&model, &format!("{p}.{n}.weight"), r, c);
                Ok(PartLayer {
                    in_norm: own("input_layernorm.weight", hs)?,
                    post_norm: own("post_attention_layernorm.weight", hs)?,
                    q_norm: gain(v("self_attn.q_norm.weight", g.head_dim)?),
                    k_norm: gain(v("self_attn.k_norm.weight", g.head_dim)?),
                    attn_base: v("attention_conv.base_kernel", 2 * g.conv_kernel * hs)?,
                    mlp_base: v("mlp_conv.base_kernel", 2 * g.conv_kernel * hs)?,
                    attn_proj: m("attention_conv.kernel_projection", conv, hs)?,
                    mlp_proj: m("mlp_conv.kernel_projection", conv, hs)?,
                    q: m("self_attn.q_proj", qd, hs)?,
                    k: m("self_attn.k_proj", kd, hs)?,
                    v: m("self_attn.v_proj", kd, hs)?,
                    o: m("self_attn.o_proj", hs, qd)?,
                    gate: m("mlp.gate_proj", ffn, hs)?,
                    up: m("mlp.up_proj", ffn, hs)?,
                    down: m("mlp.down_proj", hs, ffn)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let behind = g
            .behind
            .as_ref()
            .map(|b| -> Result<PartBehind, String> {
                let w = b.streams * hs;
                let mix = |p: &str, inject: bool| -> Result<GatedResidual, String> {
                    let m = |n: &str, r: usize, c: usize| matrix(&model, &format!("{p}.{n}.weight"), r, c);
                    Ok(GatedResidual::of_parts(
                        vector(&model, &format!("{p}.hc_norm.weight"), w)?,
                        m("input_mix_weight_down", b.lowrank, w)?,
                        m("input_mix_weight_up", w, b.lowrank)?,
                        inject.then(|| m("block_inject_weight", b.streams, w)).transpose()?,
                    ))
                };
                let layers = (0..g.layers)
                    .map(|i| {
                        let p = format!("layers.{i}");
                        let gate = matrix(&model, &format!("{p}.self_attn.output_gate_proj.weight"), qd, hs)?;
                        Ok((mix(&format!("{p}.attn_hc"), true)?, mix(&format!("{p}.mlp_hc"), true)?, gate))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let c = "mtp_prefix_conditioner";
                Ok(PartBehind {
                    layers,
                    mixer: mix("hc_mixer", false)?,
                    norm: vector(&model, &format!("{c}.norm.weight"), hs)?,
                    down: matrix(&model, &format!("{c}.down_proj.weight"), b.residual_rank, hs)?,
                    up: matrix(&model, &format!("{c}.proj.weight"), hs, b.residual_rank)?,
                })
            })
            .transpose()?;
        Ok(Self {
            layers,
            behind,
            fc: matrix(&model, "fc.weight", hs, g.tap_width())?,
            hidden_norm: gain(vector(&model, "hidden_norm.weight", hs)?),
            norm: if hyper { Vec::new() } else { vector(&model, "norm.weight", hs)? },
            sel: matrix(&model, "candidate_selector.hidden_projection.weight", g.selector_rank, hs)?,
            inv_freq: inv_freq(&g),
            books: [book(&model, &g, "predecessor_codebook")?, book(&model, &g, "successor_codebook")?],
            model,
            g,
        })
    }

    /// The selector's codebooks, f16 `[vocab][rank]`: the rows of the token before, of the candidate.
    pub(crate) fn pred(&self) -> &[u8] {
        self.model.entry_bytes(&self.model.tensors[self.books[0]])
    }

    pub(crate) fn succ(&self) -> &[u8] {
        self.model.entry_bytes(&self.model.tensors[self.books[1]])
    }

    /// Backing model archive and `(pred, succ)` tensor indices for zero-copy host selector walk.
    #[cfg(feature = "gpu")]
    pub(crate) fn book_refs(&self) -> (Arc<CmfModel>, usize, usize) {
        (self.model.clone(), self.books[0], self.books[1])
    }
}

/// Whether the sidecar `side` drafts for `main`: its geometry, and the trunk it was converted for.
fn bound(side: &CmfModel, g: &Geometry, main: &CmfModel) -> Result<(), String> {
    let a = main.arch();
    if a.num_layers != g.target_layers || a.hidden_size != g.hidden || a.vocab_size != g.vocab {
        return Err(format!("it drafts for {} layers of {} over {} tokens", g.target_layers, g.hidden, g.vocab));
    }
    let want = side.header.provenance.as_ref().and_then(|p| p["base_binding"]["trunk_hash64"].as_str().map(str::to_string));
    let have = format!("{:016x}", main.trunk_hash());
    if want.as_deref() != Some(have.as_str()) {
        let want_arch = side.header.provenance.as_ref().and_then(|p| p["base_binding"]["arch_name"].as_str());
        if want_arch == Some(a.arch_name.as_str()) && std::env::var("CMF_DFLASH_ANY_TRUNK").as_deref() == Ok("1") {
            eprintln!(
                "qwen4 cuda: DFlash sidecar trunk {} differs from {have} (same arch {} and geometry); continuing via CMF_DFLASH_ANY_TRUNK=1",
                want.as_deref().unwrap_or("?"),
                a.arch_name
            );
            return Ok(());
        }
        return Err(format!("it was converted for the trunk {}, this one is {have}", want.as_deref().unwrap_or("?")));
    }
    Ok(())
}

/// The index of a selector codebook in the sidecar.
fn book(model: &CmfModel, g: &Geometry, name: &str) -> Result<usize, String> {
    let name = format!("{NAMESPACE}candidate_selector.{name}");
    let i = model.tensor_index(&name).ok_or_else(|| format!("the sidecar has no {name}"))?;
    let e = &model.tensors[i];
    if e.dtype != TensorDtype::F16 || e.shape != [g.vocab, g.selector_rank] {
        return Err(format!("{name}: {:?} {:?}, expected f16 [{}, {}]", e.dtype, e.shape, g.vocab, g.selector_rank));
    }
    Ok(i)
}

fn inv_freq(g: &Geometry) -> Vec<f32> {
    let dims = g.behind.as_ref().map_or(g.head_dim, |b| b.rotary_dims);
    (0..dims / 2).map(|i| (g.rope_theta.powf(-(2.0 * i as f64) / dims as f64)) as f32).collect()
}

impl Drafter {
    /// The drafter of `main`'s sidecar, when it has one.
    pub fn beside(main: &Path) -> Option<Result<Self, String>> {
        let p = sidecar_path(main);
        p.exists().then(|| CmfModel::open(&p).map_err(|e| format!("{}: {e}", p.display())).and_then(|m| Self::new(Arc::new(m))))
    }

    /// The drafter of `main`'s sidecar when there is one: it must have been
    /// converted for this very trunk.
    pub fn for_target(main: &CmfModel) -> Option<Result<Self, String>> {
        let r = Self::beside(&main.path)?;
        Some(r.and_then(|d| bound(&d.model, &d.g, main).map(|()| d)))
    }

    pub fn new(model: Arc<CmfModel>) -> Result<Self, String> {
        let g = Geometry::of(&model)?;
        if g.behind.is_some() {
            return Err("a drafter behind the target's MTP head runs on CUDA only".into());
        }
        let (hs, ffn, qd, kd) = (g.hidden, g.intermediate, g.heads * g.head_dim, g.kv_heads * g.head_dim);
        let conv = |p: &str| -> Result<Conv, String> {
            Ok(Conv {
                base: vector(&model, &format!("{p}.base_kernel"), 2 * g.conv_kernel * hs)?,
                proj: Small::of(matrix(&model, &format!("{p}.kernel_projection.weight"), 2 * g.conv_kernel * (hs / g.conv_group), hs)?),
            })
        };
        let layers = (0..g.layers)
            .map(|i| {
                let p = format!("layers.{i}");
                Ok(Layer {
                    in_norm: vector(&model, &format!("{p}.input_layernorm.weight"), hs)?,
                    post_norm: vector(&model, &format!("{p}.post_attention_layernorm.weight"), hs)?,
                    q: matrix(&model, &format!("{p}.self_attn.q_proj.weight"), qd, hs)?,
                    k: matrix(&model, &format!("{p}.self_attn.k_proj.weight"), kd, hs)?,
                    v: matrix(&model, &format!("{p}.self_attn.v_proj.weight"), kd, hs)?,
                    o: matrix(&model, &format!("{p}.self_attn.o_proj.weight"), hs, qd)?,
                    q_norm: vector(&model, &format!("{p}.self_attn.q_norm.weight"), g.head_dim)?,
                    k_norm: vector(&model, &format!("{p}.self_attn.k_norm.weight"), g.head_dim)?,
                    gate: matrix(&model, &format!("{p}.mlp.gate_proj.weight"), ffn, hs)?,
                    up: matrix(&model, &format!("{p}.mlp.up_proj.weight"), ffn, hs)?,
                    down: matrix(&model, &format!("{p}.mlp.down_proj.weight"), hs, ffn)?,
                    attn_conv: conv(&format!("{p}.attention_conv"))?,
                    mlp_conv: conv(&format!("{p}.mlp_conv"))?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        // a router that does not read is a sidecar without one
        let route = model
            .header
            .provenance
            .as_ref()
            .and_then(|p| p.get(ROUTE_KEY))
            .and_then(|v| serde_json::from_value::<RouteFit>(v.clone()).ok())
            .and_then(|fit| Route::of(&fit, hs).map_err(|e| tracing::warn!("DFlash sidecar: {e}")).ok());
        Ok(Self {
            route,
            fc: matrix(&model, "fc.weight", hs, g.tap_width())?,
            hidden_norm: vector(&model, "hidden_norm.weight", hs)?,
            norm: vector(&model, "norm.weight", hs)?,
            sel: Small::of(matrix(&model, "candidate_selector.hidden_projection.weight", g.selector_rank, hs)?),
            books: [book(&model, &g, "predecessor_codebook")?, book(&model, &g, "successor_codebook")?],
            inv_freq: inv_freq(&g),
            ctx: (0..g.layers).map(|_| Ctx { k: vec![Vec::new(); g.kv_heads], v: vec![Vec::new(); g.kv_heads], dropped: 0 }).collect(),
            first: 0,
            len: 0,
            pending: Vec::new(),
            device: crate::gpu::enabled(),
            fused: std::env::var("CMF_DFLASH_FUSED").as_deref() != Ok("0"),
            #[cfg(feature = "gpu")]
            dev: std::sync::Mutex::new(None),
            #[cfg(feature = "cuda")]
            cdev: std::sync::Mutex::new(None),
            #[cfg(feature = "cuda")]
            beside: 0,
            layers,
            model,
            g,
        })
    }

    /// The device block, built on first use where wgpu runs the model and
    /// `CMF_DFLASH_DEV` is not 0. The context held so far goes to the card
    /// with it. The loader calls this once the drafter exists so the build
    /// (kernels, 2.3 GB of sidecar weights) is paid at load, not in the
    /// first round (measured 480 ms there).
    #[cfg(feature = "gpu")]
    pub fn dev_ready(&self) -> bool {
        // these blocks let every row see every row: a causal drafter runs on the host, or inside the Qwen4 stack's
        // own passes (`Parts`)
        if self.g.causal {
            return false;
        }
        #[cfg(feature = "cuda")]
        if crate::gpu::cuda_active() {
            return self.cuda_ready();
        }
        use crate::gpu_wgpu::dflash_dev::{Dev, LayerSpec, Spec};
        let mut slot = self.dev.lock().unwrap();
        if slot.is_none() {
            // Not yet a wgpu context, or the device not wanted: nothing is
            // decided, the next call asks again.
            if !(self.device && crate::gpu_wgpu::selected() && crate::gpu_wgpu::enabled()) {
                return false;
            }
            let built = if crate::gpu_wgpu::dflash_dev::wanted() {
                let g = &self.g;
                let idx = |name: &str| self.model.tensor_index(&format!("{NAMESPACE}{name}"));
                let layers: Option<Vec<LayerSpec>> = self
                    .layers
                    .iter()
                    .enumerate()
                    .map(|(i, l)| {
                        let p = format!("layers.{i}");
                        Some(LayerSpec {
                            in_norm: l.in_norm.clone(),
                            post_norm: l.post_norm.clone(),
                            q_norm: l.q_norm.clone(),
                            k_norm: l.k_norm.clone(),
                            attn_base: l.attn_conv.base.clone(),
                            mlp_base: l.mlp_conv.base.clone(),
                            window: g.window_of(i),
                            rotary: g.rotary(i),
                            q: self.tiled(&l.q)?,
                            k: self.tiled(&l.k)?,
                            v: self.tiled(&l.v)?,
                            o: self.tiled(&l.o)?,
                            gate: self.tiled(&l.gate)?,
                            up: self.tiled(&l.up)?,
                            down: self.tiled(&l.down)?,
                            attn_proj: idx(&format!("{p}.attention_conv.kernel_projection.weight"))?,
                            mlp_proj: idx(&format!("{p}.mlp_conv.kernel_projection.weight"))?,
                        })
                    })
                    .collect();
                let spec = layers.and_then(|layers| {
                    Some(Spec {
                        hs: g.hidden,
                        ffn: g.intermediate,
                        hd: g.head_dim,
                        nh: g.heads,
                        kv: g.kv_heads,
                        kn: g.conv_kernel,
                        gs: g.conv_group,
                        block: g.block,
                        eps: g.eps as f32,
                        layers,
                        norm: self.norm.clone(),
                        inv_freq: self.inv_freq.clone(),
                        sel: idx("candidate_selector.hidden_projection.weight")?,
                        sel_rank: g.selector_rank,
                    })
                });
                match spec {
                    Some(spec) => match Dev::new(self.model.clone(), spec) {
                        Ok(mut dev) => {
                            for li in 0..self.layers.len() {
                                self.dev_refill(&mut dev, li);
                            }
                            tracing::info!("DFlash drafter: the block runs on the device as one submission");
                            Ok(dev)
                        }
                        Err(e) => {
                            tracing::info!("DFlash drafter: the block stays on the host ({e})");
                            Err(())
                        }
                    },
                    None => Err(()),
                }
            } else {
                Err(())
            };
            *slot = Some(built);
        }
        matches!(slot.as_ref(), Some(Ok(_)))
    }

    /// The trunk's CUDA plan, built first, leaves this block its room on the card: every matrix but the codebooks, its
    /// context and rows.
    #[cfg(feature = "cuda")]
    pub fn reserve_beside(&mut self, trunk: &CmfModel) {
        if self.device && crate::gpu::cuda_active() {
            let books: u64 = self.books.iter().map(|&i| self.model.tensors[i].nbytes as u64).sum();
            let all: u64 = self.model.tensors.iter().map(|t| t.nbytes as u64).sum();
            self.beside = trunk.uid();
            let ctx: usize = (0..self.g.layers).map(|li| crate::gpu_cuda::dflash_context_bytes(self.g.window_of(li), self.g.kv_heads * self.g.head_dim)).sum();
            let own = (all - books) + (all - books) / 64 + ctx as u64 + (56 << 20);
            crate::gpu::draft_room_set(self.beside, own);
            let head: u64 = trunk.tensors.iter().filter(|t| !t.name.contains("embed_tokens")).map(|t| t.nbytes as u64).sum();
            if head + own + (1 << 30) > crate::gpu::vram_budget() && !routed(trunk) {
                crate::gpu::note_tight_card();
            }
        }
    }

    /// A long prompt is about to be read on a card short of room: this block and the trunk's weights off it
    /// (`gpu_cuda::prompt_room`), its room kept for after the prompt. The context stays on the host.
    #[cfg(feature = "cuda")]
    pub fn make_room(&mut self, kv_id: u64, trunk: &CmfModel) -> bool {
        let slot = self.cdev.get_mut().unwrap();
        if self.beside != trunk.uid() || !matches!(slot, Some(Ok(_))) || !crate::gpu_cuda::prompt_room(kv_id, trunk, self.model.uid()) {
            return false;
        }
        *slot = None;
        self.reserve_beside(trunk);
        true
    }

    /// The CUDA block (`gpu_cuda::DflashDev`), built once the hybrid arm's
    /// kernels are: the sidecar's matrices on the card and the context held
    /// so far with them. `CMF_DFLASH_DEV=0` keeps the block on the host.
    #[cfg(feature = "cuda")]
    fn cuda_ready(&self) -> bool {
        let mut slot = self.cdev.lock().unwrap();
        if slot.is_none() {
            if !self.device || std::env::var("CMF_DFLASH_DEV").as_deref() == Ok("0") {
                *slot = Some(Err(()));
            } else if !crate::gpu_cuda::hybrid_kernels_ready() {
                // the trunk's first call builds them: ask again then
                return false;
            } else {
                let t0 = std::time::Instant::now();
                let built = self.cuda_build();
                crate::gpu::draft_room_set(self.beside, 0);
                match built {
                    Ok(mut dev) => {
                        // the context's room now, before the trunk's head takes what is left
                        for li in 0..self.ctx.len() {
                            let _ = dev.reserve(li, 1);
                        }
                        let (hd, kv) = (self.g.head_dim, self.g.kv_heads);
                        for (li, c) in self.ctx.iter().enumerate() {
                            let rows = c.k.first().map(|h| h.len() / hd).unwrap_or(0);
                            if rows == 0 {
                                continue;
                            }
                            let (mut k, mut v) = (vec![0f32; rows * kv * hd], vec![0f32; rows * kv * hd]);
                            for r in 0..rows {
                                for h in 0..kv {
                                    k[(r * kv + h) * hd..][..hd].copy_from_slice(&c.k[h][r * hd..][..hd]);
                                    v[(r * kv + h) * hd..][..hd].copy_from_slice(&c.v[h][r * hd..][..hd]);
                                }
                            }
                            let _ = dev.push_rows(li, c.dropped, &k, &v);
                        }
                        tracing::info!("DFlash drafter: the block runs on the CUDA card (built in {:.1} s)", t0.elapsed().as_secs_f64());
                        *slot = Some(Ok(dev));
                    }
                    Err(e) => {
                        tracing::info!("DFlash drafter: the block stays on the host ({e})");
                        *slot = Some(Err(()));
                    }
                }
            }
        }
        matches!(slot.as_ref(), Some(Ok(_)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_build(&self) -> Result<crate::gpu_cuda::DflashDev, String> {
        use crate::gpu::{GraphPrismOp, GraphW};
        fn gw(t: &QTensor) -> Result<GraphW<'_>, String> {
            let (_, idx, kind, rs) = t.graph_weight().ok_or("a matrix without a graph weight")?;
            Ok(GraphW { idx, kind, row_scale: rs, data: &[], prism: GraphPrismOp::None, affine: false })
        }
        // a matrix to f32 rows, the rows across the host's threads
        fn dense(t: &QTensor) -> Vec<f32> {
            let (rows, cols) = (t.rows(), t.cols());
            let mut w = vec![0f32; rows * cols];
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
            let per = rows.div_ceil(threads);
            std::thread::scope(|sc| {
                for (ci, chunk) in w.chunks_mut(per * cols).enumerate() {
                    sc.spawn(move || {
                        for (r, row) in chunk.chunks_exact_mut(cols).enumerate() {
                            t.row_f32(ci * per + r, row);
                        }
                    });
                }
            });
            w
        }
        let g = &self.g;
        // the eight-bit matrices the tiles take as they are (a third of a gigabyte less than their f16 in Muse
        // Glimmer's sidecar)
        let tiled = |t: &QTensor| t.graph_weight().is_some_and(|(m, i, ..)| matches!(m.tensors[i].dtype, cortiq_core::TensorDtype::Q8_2f | cortiq_core::TensorDtype::Q8Row));
        let pr = 2 * g.conv_kernel * (g.hidden / g.conv_group);
        let projs: Vec<Option<QTensor>> = (0..self.layers.len())
            .flat_map(|i| ["attention_conv", "mlp_conv"].map(|c| (i, c)))
            .map(|(i, c)| matrix(&self.model, &format!("layers.{i}.{c}.kernel_projection.weight"), pr, g.hidden).ok().filter(|t| pr % 16 == 0 && tiled(t)))
            .collect();
        let layers = self
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                Ok(crate::gpu_cuda::DflashLayerIn {
                    in_norm: &l.in_norm,
                    post_norm: &l.post_norm,
                    q_norm: &l.q_norm,
                    k_norm: &l.k_norm,
                    attn_base: &l.attn_conv.base,
                    mlp_base: &l.mlp_conv.base,
                    attn_proj: &l.attn_conv.proj.w,
                    mlp_proj: &l.mlp_conv.proj.w,
                    attn_proj_w: projs[2 * i].as_ref().map(gw).transpose()?,
                    mlp_proj_w: projs[2 * i + 1].as_ref().map(gw).transpose()?,
                    window: g.window_of(i),
                    rotary: g.rotary(i),
                    q: gw(&l.q)?,
                    k: gw(&l.k)?,
                    v: gw(&l.v)?,
                    o: gw(&l.o)?,
                    gate: gw(&l.gate)?,
                    up: gw(&l.up)?,
                    down: gw(&l.down)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let t0 = std::time::Instant::now();
        let fc_w = if tiled(&self.fc) { Some(gw(&self.fc)?) } else { None };
        let fc = if fc_w.is_some() { Vec::new() } else { dense(&self.fc) };
        tracing::debug!("DFlash drafter: fc to f32 in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        let spec = crate::gpu_cuda::DflashSpecIn {
            hs: g.hidden,
            ffn: g.intermediate,
            hd: g.head_dim,
            nh: g.heads,
            kv: g.kv_heads,
            kn: g.conv_kernel,
            gs: g.conv_group,
            block: g.block,
            eps: g.eps as f32,
            sel_rank: g.selector_rank,
            tw: g.tap_width(),
            layers,
            norm: &self.norm,
            hidden_norm: &self.hidden_norm,
            inv_freq: &self.inv_freq,
            fc: &fc,
            fc_w,
            sel: &self.sel.w,
        };
        crate::gpu_cuda::DflashDev::new(&self.model, &spec)
    }

    /// Every context row of `layer` the host holds, to the device.
    #[cfg(feature = "gpu")]
    fn dev_refill(&self, dev: &mut crate::gpu_wgpu::dflash_dev::Dev, layer: usize) {
        let hd = self.g.head_dim;
        let c = &self.ctx[layer];
        let rows = c.k.first().map(|h| h.len() / hd).unwrap_or(0);
        // grown or not, the rows go up as they are
        let _ = dev.reserve(layer, c.dropped + rows);
        self.dev_refill_held(dev, layer);
    }

    /// The rows the host holds for `layer`, into a device buffer that has
    /// room for them.
    #[cfg(feature = "gpu")]
    fn dev_refill_held(&self, dev: &mut crate::gpu_wgpu::dflash_dev::Dev, layer: usize) {
        let (hd, kv) = (self.g.head_dim, self.g.kv_heads);
        let c = &self.ctx[layer];
        let rows = c.k.first().map(|h| h.len() / hd).unwrap_or(0);
        if rows == 0 {
            return;
        }
        let mut k = vec![0f32; rows * kv * hd];
        let mut v = vec![0f32; rows * kv * hd];
        for r in 0..rows {
            for h in 0..kv {
                k[(r * kv + h) * hd..][..hd].copy_from_slice(&c.k[h][r * hd..][..hd]);
                v[(r * kv + h) * hd..][..hd].copy_from_slice(&c.v[h][r * hd..][..hd]);
            }
        }
        dev.push_rows(layer, c.dropped, &k, &v);
    }

    /// Keep every matrix on the host (a parity check, a device that is busy).
    pub fn host_only(&mut self) {
        self.device = false;
    }

    /// The position the next context row belongs to.
    pub fn next_position(&self) -> usize {
        self.first + self.len + self.pending.len() / self.g.tap_width()
    }

    /// The positions the context covers: its first, and one past its last
    /// (rows that wait to be settled included).
    pub fn span(&self) -> (usize, usize) {
        (self.first, self.next_position())
    }

    pub fn reset(&mut self) {
        self.truncate(0);
        self.first = 0;
    }

    /// Forget the context from position `pos` on (a rewind of the target).
    pub fn truncate(&mut self, pos: usize) {
        let held = self.first + self.len;
        self.pending.truncate(pos.saturating_sub(held) * self.g.tap_width());
        let keep = pos.saturating_sub(self.first).min(self.len);
        let hd = self.g.head_dim;
        for c in &mut self.ctx {
            let rows = keep.saturating_sub(c.dropped);
            for h in c.k.iter_mut().chain(c.v.iter_mut()) {
                h.truncate(rows * hd);
            }
            c.dropped = c.dropped.min(keep);
        }
        self.len = keep;
    }

    /// A layer's keys and values of the positions it holds, for one KV head:
    /// rows of `head_dim`, the last of them the last settled position's.
    pub fn context(&self, layer: usize, kv_head: usize) -> (&[f32], &[f32]) {
        (&self.ctx[layer].k[kv_head], &self.ctx[layer].v[kv_head])
    }

    fn mm(&self, w: &QTensor, x: &[f32], b: usize, pool: Option<&Pool>) -> Vec<f32> {
        let mut out = vec![0f32; b * w.rows()];
        if !(self.device && w.device_matmat(x, b, &mut out)) {
            w.matmat(x, b, &mut out, pool);
        }
        out
    }


    /// The sidecar's directory index of a four-bit matrix the device can take.
    fn tiled(&self, w: &QTensor) -> Option<usize> {
        w.mapped_q4tp().filter(|(m, _)| Arc::ptr_eq(m, &self.model)).map(|(_, i)| i)
    }

    /// Several matrices over the same rows: one submission where the device
    /// takes them together (four-bit matrices on Metal), a call each otherwise.
    fn many(&self, ws: &[&QTensor], x: &[f32], b: usize, pool: Option<&Pool>) -> Vec<Vec<f32>> {
        let mut outs: Vec<Vec<f32>> = ws.iter().map(|w| vec![0f32; b * w.rows()]).collect();
        if self.device && self.fused {
            let jobs: Option<Vec<(usize, usize, usize, usize)>> = ws.iter().map(|w| self.tiled(w).map(|i| (i, w.rows(), w.cols(), w.rows()))).collect();
            if let Some(jobs) = jobs {
                let mut refs: Vec<&mut [f32]> = outs.iter_mut().map(|o| o.as_mut_slice()).collect();
                // a block's rows on the narrow kernel, a prompt's on the wide one
                if b <= 8 && crate::gpu::q4tp_rows8_many(&self.model, &jobs, x, b, &mut refs) {
                    return outs;
                }
                let wide: Vec<(usize, usize, usize)> = jobs.iter().map(|j| (j.0, j.1, j.2)).collect();
                if crate::gpu::q4tp_matmat_many(&self.model, &wide, x, b, &mut refs) {
                    return outs;
                }
            }
        }
        for (w, o) in ws.iter().zip(outs.iter_mut()) {
            if !(self.device && w.device_matmat(x, b, o)) {
                w.matmat(x, b, o, pool);
            }
        }
        outs
    }

    /// A layer's MLP, `down · (silu(gate · x) ⊙ up · x)`: one submission where
    /// the device takes the three matrices together.
    fn mlp(&self, l: &Layer, x: &[f32], b: usize, pool: Option<&Pool>) -> Vec<f32> {
        if self.device && self.fused {
            if let (Some(g), Some(u), Some(d)) = (self.tiled(&l.gate), self.tiled(&l.up), self.tiled(&l.down)) {
                let (hs, ffn) = (self.g.hidden, self.g.intermediate);
                let mut out = vec![0f32; b * hs];
                if (b <= 8 && crate::gpu::q4tp_rows8_ffn(&self.model, g, u, d, x, b, hs, ffn, &mut out))
                    || crate::gpu::q4tp_ffn(&self.model, g, u, d, x, b, hs, ffn, &mut out)
                {
                    return out;
                }
            }
        }
        let mut gu = self.many(&[&l.gate, &l.up], x, b, pool);
        let u = gu.pop().unwrap();
        let mut a = gu.pop().unwrap();
        for (a, u) in a.iter_mut().zip(&u) {
            *a = *a / (1.0 + (-*a).exp()) * u;
        }
        self.mm(&l.down, &a, b, pool)
    }

    /// Rotate `x` (rows of `head_dim`, `heads` per position) to the position
    /// of each row: `pos(r)` for the r-th group of `heads` rows.
    fn rotate(&self, x: &mut [f32], heads: usize, pos: impl Fn(usize) -> usize) {
        let (hd, half) = (self.g.head_dim, self.g.head_dim / 2);
        let mut cs = vec![(0f32, 0f32); half];
        for (r, row) in x.chunks_exact_mut(heads * hd).enumerate() {
            let p = pos(r) as f32;
            for (c, f) in cs.iter_mut().zip(&self.inv_freq) {
                let a = p * f;
                *c = (a.cos(), a.sin());
            }
            for h in row.chunks_exact_mut(hd) {
                let (lo, hi) = h.split_at_mut(half);
                for i in 0..half {
                    let (c, s) = cs[i];
                    let (a, b) = (lo[i], hi[i]);
                    lo[i] = a * c - b * s;
                    hi[i] = b * c + a * s;
                }
            }
        }
    }

    /// Add the target's rows of positions `pos ..` to the context: `taps` is
    /// `n` rows of the tapped layers' outputs, joined in the order of
    /// `Geometry::taps`. Rows at positions already held replace them and
    /// what follows; a gap starts the context over.
    pub fn push_context(&mut self, pos: usize, taps: &[f32], pool: Option<&Pool>) {
        self.queue_context(pos, taps, pool);
        self.settle(pool);
    }

    /// `push_context` put off: the rows wait until a block is about to read
    /// them (`settle`), so a target that decodes a stretch without this
    /// drafter pays nothing for them. At most `PENDING_ROWS` wait; past that
    /// the oldest go through the drafter's matrices a batch at a time.
    pub fn queue_context(&mut self, pos: usize, taps: &[f32], pool: Option<&Pool>) {
        let tw = self.g.tap_width();
        assert!(taps.len() % tw == 0, "dflash: a context row is {tw} wide");
        if pos > self.next_position() || pos < self.first {
            self.truncate(0);
            self.first = pos;
        } else {
            self.truncate(pos);
        }
        self.pending.extend_from_slice(taps);
        // past the limit the oldest rows go through at once (in chunks of
        // `CONTEXT_CHUNK` inside): one move of what stays, not one a chunk
        let held = self.pending.len() / tw;
        // CUDA: as many as the widest window reads wait (a text the chain
        // keeps never pays for them; the first block settles them at once)
        let limit = if crate::gpu::cuda_active() && (0..self.g.layers).all(|l| self.g.window_of(l) > 0) {
            PENDING_ROWS.max((0..self.g.layers).map(|l| self.g.window_of(l)).max().unwrap_or(0) + BLOCK_SLACK)
        } else {
            PENDING_ROWS
        };
        if held > limit {
            let over = (held - limit).next_multiple_of(CONTEXT_CHUNK).min(held);
            let rows: Vec<f32> = self.pending.drain(..over * tw).collect();
            self.settle_rows(self.first + self.len, &rows, pool);
        }
    }

    /// Make every waiting row context.
    pub fn settle(&mut self, pool: Option<&Pool>) {
        if self.pending.is_empty() {
            return;
        }
        let rows = std::mem::take(&mut self.pending);
        self.settle_rows(self.first + self.len, &rows, pool);
    }

    fn context_chunk(&self) -> usize {
        if self.device && cfg!(all(feature = "gpu", not(target_os = "macos"))) { CONTEXT_CHUNK_WGPU } else { CONTEXT_CHUNK }
    }

    fn settle_rows(&mut self, pos: usize, taps: &[f32], pool: Option<&Pool>) {
        let t_settle = std::time::Instant::now();
        let (hs, tw, hd, kv) = (self.g.hidden, self.g.tap_width(), self.g.head_dim, self.g.kv_heads);
        let eps = self.g.eps as f32;
        // the CUDA block's context takes rows a quarter of a thousand at a time
        #[cfg(feature = "cuda")]
        let per = if crate::gpu::cuda_active() { crate::gpu_cuda::DFLASH_SETTLE_MAX } else { self.context_chunk() };
        #[cfg(not(feature = "cuda"))]
        let per = self.context_chunk();
        for (ci, chunk) in taps.chunks(per * tw).enumerate() {
            let (n, at) = (chunk.len() / tw, pos + ci * per);
            // CUDA: the rows made on the card, the host keeping a copy
            #[cfg(feature = "cuda")]
            if crate::gpu::cuda_active() && self.cuda_ready() {
                let rows = match self.cdev.lock().unwrap().as_mut() {
                    Some(Ok(dev)) => dev.settle(at - self.first, at, chunk, n).map_err(|e| tracing::warn!("DFlash context on the card: {e}")).ok(),
                    _ => None,
                };
                if let Some(rows) = rows {
                    for (li, (k, v)) in rows.into_iter().enumerate() {
                        let c = &mut self.ctx[li];
                        for r in 0..n {
                            for h in 0..kv {
                                let o = (r * kv + h) * hd;
                                c.k[h].extend_from_slice(&k[o..o + hd]);
                                c.v[h].extend_from_slice(&v[o..o + hd]);
                            }
                        }
                    }
                    self.len += n;
                    continue;
                }
            }
            let mut t = self.mm(&self.fc, chunk, n, pool);
            rms(&mut t, &self.hidden_norm, eps);
            debug_assert_eq!(t.len(), n * hs);
            let ws: Vec<&QTensor> = self.layers.iter().flat_map(|l| [&l.k, &l.v]).collect();
            let mut kvs = self.many(&ws, &t, n, pool).into_iter();
            for li in 0..self.layers.len() {
                let l = &self.layers[li];
                let (mut k, v) = (kvs.next().unwrap(), kvs.next().unwrap());
                rms(&mut k, &l.k_norm, eps);
                if self.g.rotary(li) {
                    self.rotate(&mut k, kv, |r| at + r);
                }
                #[cfg(feature = "gpu")]
                if let Some(Ok(dev)) = self.dev.lock().unwrap().as_mut() {
                    let at = at - self.first;
                    if dev.reserve(li, at + n) {
                        dev.push_rows(li, at, &k, &v);
                    } else {
                        // the buffer grew and is empty: everything held so far, then these rows
                        self.dev_refill_held(dev, li);
                        dev.push_rows(li, at, &k, &v);
                    }
                }
                let c = &mut self.ctx[li];
                for r in 0..n {
                    for h in 0..kv {
                        let o = (r * kv + h) * hd;
                        c.k[h].extend_from_slice(&k[o..o + hd]);
                        c.v[h].extend_from_slice(&v[o..o + hd]);
                    }
                }
            }
            self.len += n;
        }
        if std::env::var_os("CMF_DFLASH_TIME").is_some() {
            eprintln!("dflash context: {} rows in {:.1} ms", taps.len() / tw, t_settle.elapsed().as_secs_f64() * 1e3);
        }
        // no row of a layer sees further back than its window: drop what fell out of it
        for (li, c) in self.ctx.iter_mut().enumerate() {
            let (w, held) = (self.g.window_of(li), self.len - c.dropped);
            if w > 0 && held > 2 * w {
                let cut = held - w;
                for h in c.k.iter_mut().chain(c.v.iter_mut()) {
                    h.drain(..cut * hd);
                }
                c.dropped += cut;
            }
        }
    }

    /// The first stage of a row convolution: the rows convolved, and the
    /// second stage's kernels (computed from the same rows).
    fn conv_in(&self, c: &Conv, x: &[f32], rows: usize, pool: Option<&Pool>) -> (Vec<f32>, Vec<f32>) {
        let d = stage(0, || c.proj.apply(x, rows, pool));
        (self.conv(c, 0, x, &d, rows), d)
    }

    /// `y[r] = Σ_o (base[stage][o] + d[r][stage][o][group]) ⊙ x[r − o]`.
    fn conv(&self, c: &Conv, stage: usize, x: &[f32], d: &[f32], rows: usize) -> Vec<f32> {
        let (hs, gs, kn) = (self.g.hidden, self.g.conv_group, self.g.conv_kernel);
        let groups = hs / gs;
        let mut y = vec![0f32; rows * hs];
        for r in 0..rows {
            let out = &mut y[r * hs..(r + 1) * hs];
            for o in 0..kn.min(r + 1) {
                let src = &x[(r - o) * hs..(r - o + 1) * hs];
                let base = &c.base[(stage * kn + o) * hs..(stage * kn + o + 1) * hs];
                let dyn_ = &d[r * 2 * kn * groups + (stage * kn + o) * groups..][..groups];
                for g in 0..groups {
                    let k = dyn_[g];
                    for i in g * gs..(g + 1) * gs {
                        out[i] += (base[i] + k) * src[i];
                    }
                }
            }
        }
        y
    }

    /// One block: the rows `[anchor, MASK…]` at positions `anchor_pos ..`,
    /// from their embeddings `h` (`block` rows of `hidden`). Returns every
    /// row after the last norm; row j ≥ 1 drafts the token at `anchor_pos + j`.
    pub fn block(&self, anchor_pos: usize, mut h: Vec<f32>, pool: Option<&Pool>) -> Vec<f32> {
        let g = &self.g;
        let (hs, hd, nh, kv, rows) = (g.hidden, g.head_dim, g.heads, g.kv_heads, g.block);
        assert_eq!(h.len(), rows * hs, "dflash: a block is {rows} rows");
        debug_assert!(self.pending.is_empty(), "dflash: rows wait to become context (settle)");
        let (rep, eps, scale) = (nh / kv, g.eps as f32, (hd as f32).powf(-0.5));
        let m = rep * rows;
        let (mut qg, mut sc, mut og) = (vec![0f32; m * hd], Vec::new(), vec![0f32; m * hd]);
        let (mut kb, mut vb) = (vec![0f32; rows * hd], vec![0f32; rows * hd]);
        for (li, l) in self.layers.iter().enumerate() {
            // the layer's context rows before the anchor, as far back as its first row sees
            let (c, window) = (&self.ctx[li], g.window_of(li));
            let base = self.first + c.dropped;
            let hi = anchor_pos.min(self.first + self.len).max(base);
            let lo = if window > 0 { (anchor_pos + 1).saturating_sub(window).clamp(base, hi) } else { base };
            let n = hi - lo;
            let (clo, chi) = ((lo - base) * hd, (hi - base) * hd);
            sc.clear();
            sc.resize(m * (n + rows), 0f32);
            let mut x = h.clone();
            rms(&mut x, &l.in_norm, eps);
            let (x, ad) = self.conv_in(&l.attn_conv, &x, rows, pool);
            let mut qkv = stage(1, || self.many(&[&l.q, &l.k, &l.v], &x, rows, pool));
            let t_attn = stage_timed().then(std::time::Instant::now);
            let v = qkv.pop().unwrap();
            let mut k = qkv.pop().unwrap();
            let mut q = qkv.pop().unwrap();
            rms(&mut q, &l.q_norm, eps);
            rms(&mut k, &l.k_norm, eps);
            if g.rotary(li) {
                self.rotate(&mut q, nh, |r| anchor_pos + r);
                self.rotate(&mut k, kv, |r| anchor_pos + r);
            }
            let mut y = vec![0f32; rows * nh * hd];
            for gi in 0..kv {
                for qi in 0..rep {
                    for r in 0..rows {
                        let src = (r * nh + gi * rep + qi) * hd;
                        qg[(qi * rows + r) * hd..][..hd].copy_from_slice(&q[src..src + hd]);
                    }
                }
                for r in 0..rows {
                    kb[r * hd..][..hd].copy_from_slice(&k[(r * kv + gi) * hd..][..hd]);
                    vb[r * hd..][..hd].copy_from_slice(&v[(r * kv + gi) * hd..][..hd]);
                }
                // scores of every (head, row) over the context and the block's rows
                let w = n + rows;
                if n > 0 {
                    sgemm_public(m, n, hd, scale, &qg, hd, &c.k[gi][clo..chi], hd, true, &mut sc, w);
                }
                sgemm_public(m, rows, hd, scale, &qg, hd, &kb, hd, true, &mut sc[n..], w);
                for i in 0..m {
                    let row = &mut sc[i * w..(i + 1) * w];
                    // a row further on sees less far back
                    if window > 0 {
                        let from = (anchor_pos + i % rows + 1).saturating_sub(window);
                        row[..from.saturating_sub(lo).min(n)].fill(f32::NEG_INFINITY);
                    }
                    if g.causal {
                        row[n + i % rows + 1..].fill(f32::NEG_INFINITY);
                    }
                    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f32;
                    for s in row.iter_mut() {
                        *s = (*s - top).exp();
                        sum += *s;
                    }
                    row.iter_mut().for_each(|s| *s /= sum);
                }
                sgemm_public(m, hd, rows, 1.0, &sc[n..], w, &vb, hd, false, &mut og, hd);
                if n > 0 {
                    let mut oc = vec![0f32; m * hd];
                    sgemm_public(m, hd, n, 1.0, &sc, w, &c.v[gi][clo..chi], hd, false, &mut oc, hd);
                    og.iter_mut().zip(&oc).for_each(|(a, b)| *a += b);
                }
                for qi in 0..rep {
                    for r in 0..rows {
                        let dst = (r * nh + gi * rep + qi) * hd;
                        y[dst..dst + hd].copy_from_slice(&og[(qi * rows + r) * hd..][..hd]);
                    }
                }
            }
            if let Some(t) = t_attn {
                STAGE_US[2].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            let o = stage(3, || self.many(&[&l.o], &y, rows, pool).pop().unwrap());
            let o = self.conv(&l.attn_conv, 1, &o, &ad, rows);
            h.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

            let mut x = h.clone();
            rms(&mut x, &l.post_norm, eps);
            let (x, md) = self.conv_in(&l.mlp_conv, &x, rows, pool);
            let d = stage(4, || self.mlp(l, &x, rows, pool));
            let d = self.conv(&l.mlp_conv, 1, &d, &md, rows);
            h.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
        rms(&mut h, &self.norm, eps);
        if stage_timed() {
            STAGE_US[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        h
    }

    /// The block on the device as one submission, the head and the selector's
    /// projection in it: the logits of the `k` rows after the anchor under
    /// `head` (its whole table) and the selector's rows of them. None where
    /// the device declines; the host block runs then.
    #[cfg(feature = "gpu")]
    pub fn block_dev(&self, anchor_pos: usize, h: &[f32], k: usize, head: &QTensor) -> Option<(Vec<f32>, Vec<f32>)> {
        use crate::gpu_wgpu::dflash_dev::{CtxRange, kind_of};
        if k == 0 || k >= self.g.block || !self.dev_ready() {
            return None;
        }
        // CUDA: the head over its first rows (the drafts' shortlist,
        // `CMF_DFLASH_VOCAB`, 65536 by default)
        #[cfg(feature = "cuda")]
        if crate::gpu::cuda_active() {
            let (hmodel, hidx, hkind, hrs) = head.graph_weight()?;
            let hgw = crate::gpu::GraphW { idx: hidx, kind: hkind, row_scale: hrs, data: &[], prism: crate::gpu::GraphPrismOp::None, affine: false };
            let width = std::env::var("CMF_DFLASH_VOCAB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(65536).clamp(self.g.selector_top, head.rows());
            let g = &self.g;
            let ranges: Vec<(usize, usize, usize)> = (0..self.layers.len())
                .map(|li| {
                    let (c, window) = (&self.ctx[li], g.window_of(li));
                    let base = self.first + c.dropped;
                    let hi = anchor_pos.min(self.first + self.len).max(base);
                    let lo = if window > 0 { (anchor_pos + 1).saturating_sub(window).clamp(base, hi) } else { base };
                    (lo - self.first, hi - lo, lo)
                })
                .collect();
            let mut slot = self.cdev.lock().unwrap();
            let Some(Ok(dev)) = slot.as_mut() else { return None };
            // rows the card let go of (a context cut back): from the host's copy
            for (li, r) in ranges.iter().enumerate() {
                if r.1 > 0 && dev.lost(li, r.0) {
                    let (c, hd, kv) = (&self.ctx[li], g.head_dim, g.kv_heads);
                    let from = r.0 - c.dropped;
                    let gather = |hs: &[Vec<f32>]| -> Vec<f32> { (from..from + r.1).flat_map(|t| hs[..kv].iter().flat_map(move |h| h[t * hd..][..hd].iter().copied())).collect() };
                    if !dev.push_rows(li, r.0, &gather(&c.k), &gather(&c.v)) {
                        return None;
                    }
                }
            }
            return match dev.block(anchor_pos, h, &ranges, hmodel, &hgw, head.rows(), width, k) {
                Ok(out) => {
                    if stage_timed() {
                        STAGE_US[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    Some(out)
                }
                Err(e) => {
                    tracing::warn!("DFlash block on the card: {e}");
                    None
                }
            };
        }
        let (hmodel, hidx) = head.mapped_device_gemm()?;
        let kind = kind_of(hmodel, hidx)?;
        let g = &self.g;
        let ranges: Vec<CtxRange> = (0..self.layers.len())
            .map(|li| {
                let (c, window) = (&self.ctx[li], g.window_of(li));
                let base = self.first + c.dropped;
                let hi = anchor_pos.min(self.first + self.len).max(base);
                let lo = if window > 0 { (anchor_pos + 1).saturating_sub(window).clamp(base, hi) } else { base };
                CtxRange { lo: lo - self.first, n: hi - lo }
            })
            .collect();
        let mut slot = self.dev.lock().unwrap();
        let Some(Ok(dev)) = slot.as_mut() else { return None };
        let out = dev.block(anchor_pos, self.first, h, &ranges, (hmodel, hidx, head.rows(), head.cols(), kind), head.rows(), k)?;
        if stage_timed() {
            STAGE_US[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Some((out.logits, out.hp))
    }

    fn book_row(&self, book: usize, token: u32, dst: &mut [f32]) {
        let e = &self.model.tensors[self.books[book]];
        let rank = self.g.selector_rank;
        let bytes = &self.model.entry_bytes(e)[token as usize * rank * 2..][..rank * 2];
        for (d, b) in dst.iter_mut().zip(bytes.chunks_exact(2)) {
            *d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        }
    }

    /// The drafted tokens of the rows `hidden` (rows of the block after the
    /// anchor's, after the last norm) from their logits under the target's
    /// head: each row's top candidates re-scored against the token chosen
    /// before it, starting from the anchor. The logits may cover only the
    /// head's first rows (a shortlist of the vocabulary). Returns the chosen
    /// tokens and, for reference, every row's own top token.
    pub fn select(&self, hidden: &[f32], logits: &[f32], anchor: u32) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
        let n = hidden.len() / self.g.hidden;
        let hp = self.sel.apply(hidden, n, None);
        self.select_with(&hp, logits, anchor, n)
    }

    /// `select` with the selector's projection of the rows already made
    /// (`hp`, `n` rows of `selector_rank`).
    ///
    /// The third list is each chosen token's share among its row's candidates (a softmax of their scores): how sure the
    /// selector is of it, given the one before.
    pub fn select_with(&self, hp: &[f32], logits: &[f32], anchor: u32, n: usize) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
        let (rank, top, vocab) = (self.g.selector_rank, self.g.selector_top, self.g.vocab);
        let width = logits.len() / n.max(1);
        assert!(logits.len() == n * width && (top..=vocab).contains(&width), "dflash: logits of {n} rows over the head's rows");
        assert!(hp.len() >= n * rank, "dflash: the selector's rows");
        let (mut prev, mut chosen, mut plain, mut shares) = (anchor, Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let mut scores = Vec::with_capacity(top);
        let (mut pc, mut sc) = (vec![0f32; rank], vec![0f32; rank]);
        for j in 0..n {
            let cand = top_k(&logits[j * width..(j + 1) * width], top);
            plain.push(cand[0].1);
            self.book_row(0, prev, &mut pc);
            pc.iter_mut().zip(&hp[j * rank..(j + 1) * rank]).for_each(|(p, h)| *p *= h);
            let mut best = (f32::NEG_INFINITY, cand[0].1);
            scores.clear();
            for &(unary, tok) in &cand {
                self.book_row(1, tok, &mut sc);
                let s = unary + pc.iter().zip(&sc).map(|(a, b)| a * b).sum::<f32>();
                scores.push(s);
                if s > best.0 {
                    best = (s, tok);
                }
            }
            prev = best.1;
            chosen.push(prev);
            shares.push(1.0 / scores.iter().map(|s| (s - best.0).exp()).sum::<f32>());
        }
        (chosen, plain, shares)
    }

    /// The likeliest tree of at most `most` drafts by the selector's scores (`select_with`'s arguments).
    pub fn select_tree(&self, hp: &[f32], logits: &[f32], anchor: u32, n: usize, most: usize) -> Vec<Draft> {
        let (rank, top, vocab) = (self.g.selector_rank, self.g.selector_top, self.g.vocab);
        let width = logits.len() / n.max(1);
        assert!(logits.len() == n * width && (top..=vocab).contains(&width), "dflash: logits of {n} rows over the head's rows");
        assert!(hp.len() >= n * rank, "dflash: the selector's rows");
        // a position's candidates and their successor rows, made when a draft first reaches it
        let mut at: Vec<Option<(Vec<(f32, u32)>, Vec<f32>)>> = vec![None; n];
        let mut pc = vec![0f32; rank];
        grow_tree(anchor, n, most, |j, prev| {
            let (cand, succ) = at[j].get_or_insert_with(|| {
                let cand = top_k(&logits[j * width..(j + 1) * width], top);
                let mut succ = vec![0f32; top * rank];
                cand.iter().zip(succ.chunks_exact_mut(rank)).for_each(|(c, s)| self.book_row(1, c.1, s));
                (cand, succ)
            });
            self.book_row(0, prev, &mut pc);
            pc.iter_mut().zip(&hp[j * rank..(j + 1) * rank]).for_each(|(p, h)| *p *= h);
            let mut s: Vec<(f32, u32)> =
                cand.iter().zip(succ.chunks_exact(rank)).map(|(c, r)| (c.0 + pc.iter().zip(r).map(|(a, b)| a * b).sum::<f32>(), c.1)).collect();
            let most = s.iter().fold(f32::NEG_INFINITY, |m, x| m.max(x.0));
            let sum: f32 = s.iter_mut().map(|x| { x.0 = (x.0 - most).exp(); x.0 }).sum();
            s.iter_mut().for_each(|x| x.0 /= sum);
            s
        })
    }
}

/// A draft of a tree: the row it follows (0: the anchor, i: draft i - 1), its place after the anchor, and the chance
/// that it stands with all before it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draft {
    pub token: u32,
    pub after: usize,
    pub depth: usize,
    pub p: f32,
}

/// The likeliest tree of at most `most` drafts over `depth` positions: `next(depth, token)` gives the tokens that may
/// follow `token` there with their chances. Best first, so any prefix is the likeliest tree of its size.
pub fn grow_tree(anchor: u32, depth: usize, most: usize, mut next: impl FnMut(usize, u32) -> Vec<(f32, u32)>) -> Vec<Draft> {
    let mut out: Vec<Draft> = Vec::with_capacity(most);
    let mut open: Vec<Draft> = Vec::new();
    let (mut from, mut row) = (Draft { token: anchor, after: 0, depth: 0, p: 1.0 }, 0usize);
    while out.len() < most {
        if from.depth < depth {
            open.extend(next(from.depth, from.token).into_iter().map(|(p, token)| Draft { token, after: row, depth: from.depth + 1, p: p * from.p }));
        }
        let Some(best) = (0..open.len()).reduce(|a, b| if open[b].p > open[a].p { b } else { a }) else { break };
        from = open.swap_remove(best);
        out.push(from);
        row = out.len();
    }
    out
}

/// The same tree with every draft behind the one it follows where it can be: the likeliest path first, in consecutive rows.
pub fn paths_first(tree: &[Draft]) -> Vec<Draft> {
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); tree.len() + 1];
    for (i, d) in tree.iter().enumerate() {
        kids[d.after].push(i);
    }
    // (best first: a parent's children come in the order of their chances)
    let (mut out, mut stack) = (Vec::with_capacity(tree.len()), Vec::new());
    stack.extend(kids[0].iter().rev().map(|&i| (i, 0usize)));
    while let Some((i, after)) = stack.pop() {
        out.push(Draft { after, ..tree[i] });
        let row = out.len();
        stack.extend(kids[i + 1].iter().rev().map(|&k| (k, row)));
    }
    out
}

/// Every row of a tree's window (the anchor, then the drafts): the rows on its path, its own with them, and its depth.
pub fn tree_rows(tree: &[Draft]) -> Vec<(u32, u32)> {
    let mut rows = vec![(1u32, 0u32)];
    for (i, d) in tree.iter().enumerate() {
        rows.push((rows[d.after].0 | 1 << (i + 1), d.depth as u32));
    }
    rows
}

/// How many of a block's drafts are worth a verify row each: those whose chance to stand with all before them, the
/// product of their `shares`, is at least `keep`; one at the least.
pub fn worth(shares: &[f32], keep: f32) -> usize {
    let mut p = 1f32;
    let sure = shares.iter().take_while(|&&s| {
        p *= s;
        p >= keep
    });
    sure.count().max(1).min(shares.len())
}

/// The `k` largest of `x` with their indices, largest first.
pub fn top_k(x: &[f32], k: usize) -> Vec<(f32, u32)> {
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (i, &v) in x.iter().enumerate() {
        if best.len() == k && v <= best[k - 1].0 {
            continue;
        }
        let at = best.partition_point(|b| b.0 >= v);
        best.insert(at, (v, i as u32));
        best.truncate(k);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_orders_and_keeps_first_of_equals() {
        let x = [0.5, 2.0, -1.0, 2.0, 3.5, 0.0];
        assert_eq!(top_k(&x, 3), vec![(3.5, 4), (2.0, 1), (2.0, 3)]);
        assert_eq!(top_k(&x, 1), vec![(3.5, 4)]);
    }

    #[test]
    fn a_tree_grows_by_the_chance_of_its_paths() {
        // after any token: 10 d + 1 at 0.6, 10 d + 2 at 0.3, 10 d + 3 at 0.1
        let next = |d: usize, _: u32| vec![(0.3, 10 * d as u32 + 2), (0.6, 10 * d as u32 + 1), (0.1, 10 * d as u32 + 3)];
        let t = grow_tree(7, 3, 6, next);
        // 0.6, 0.36, 0.3, 0.216, 0.18 (2 after 1, or 1 after 2), 0.18
        assert_eq!(t.iter().map(|d| d.depth).collect::<Vec<_>>(), [1, 2, 1, 3, 2, 2]);
        assert_eq!((t[0].token, t[1].token, t[2].token, t[3].token), (1, 11, 2, 21));
        assert!(t.windows(2).all(|w| w[1].p <= w[0].p + 1e-6));
        assert_eq!(grow_tree(7, 3, 4, next), t[..4]);
        // the likeliest path takes the first rows, every draft comes after the one it follows
        let o = paths_first(&t);
        assert_eq!(o.len(), t.len());
        assert_eq!(o[..3].iter().map(|d| (d.token, d.after, d.depth)).collect::<Vec<_>>(), [(1, 0, 1), (11, 1, 2), (21, 2, 3)]);
        assert!(o.iter().enumerate().all(|(i, d)| d.after <= i && d.depth == if d.after == 0 { 1 } else { o[d.after - 1].depth + 1 }));
        let rows = tree_rows(&o);
        assert_eq!(rows[..4], [(1, 0), (3, 1), (7, 2), (15, 3)]);
        assert!(rows.iter().enumerate().all(|(i, r)| r.0 >> i == 1 && r.0.count_ones() == r.1 + 1));
        // no more positions than asked for, and an empty one ends it
        assert_eq!(grow_tree(7, 1, 9, next).len(), 3);
        assert!(grow_tree(7, 0, 9, next).is_empty());
    }

    #[test]
    fn drafts_worth_a_row() {
        let s = [0.9, 0.8, 0.5, 0.9, 0.4];
        assert_eq!(worth(&s, 0.3), 4); // 0.9, 0.72, 0.36, 0.324, 0.13
        assert_eq!(worth(&s, 0.5), 2);
        assert_eq!(worth(&s, 0.0), 5);
        assert_eq!(worth(&[0.1, 0.9], 0.3), 1);
        assert_eq!(worth(&[], 0.3), 0);
    }

    #[test]
    fn sidecar_name() {
        assert_eq!(sidecar_path(Path::new("/m/a.cmf")), PathBuf::from("/m/a.dflash.cmf"));
        assert_eq!(sidecar_path(Path::new("/m/a.dflash.cmf")), PathBuf::from("/m/a.dflash.cmf"));
        assert_eq!(dmtp_path(Path::new("/m/a.cmf")), PathBuf::from("/m/a.dmtp.cmf"));
        assert_eq!(dmtp_path(Path::new("/m/a.dmtp.cmf")), PathBuf::from("/m/a.dmtp.cmf"));
    }

    #[test]
    fn a_record_without_an_mtp_head_reads_as_before() {
        let plain = r#"{"hidden":64,"intermediate":128,"layers":2,"heads":4,"kv_heads":2,"head_dim":16,"vocab":100,"block":8,"mask_token":90,
            "conv_group":16,"conv_kernel":2,"selector_rank":8,"selector_top":16,"taps":[1,3],"target_layers":4,"window":2048,"rope_theta":1e7,"eps":1e-6}"#;
        let mut g: Geometry = serde_json::from_str(plain).unwrap();
        assert_eq!(g.behind, None);
        assert!(!serde_json::to_string(&g).unwrap().contains("behind"));
        g.behind = Some(Behind { streams: 4, lowrank: 256, rotary_dims: 4, residual_rank: 256, clip: 1000.0, mask_run: true });
        assert_eq!(serde_json::from_str::<Geometry>(&serde_json::to_string(&g).unwrap()).unwrap(), g);
    }
}
