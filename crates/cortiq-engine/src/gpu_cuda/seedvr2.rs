//! SeedVR2 (NaDiT and the 3-D VAE) on CUDA: the block stack and the VAE halves
//! as resident device programs.
//!
//! The transformer runs the two residual streams over one block after another:
//! the norms and AdaSingle modulations into f16 panels, the projections as
//! cuBLAS f16 GEMMs with f32 accumulation, the q/k head norm and the 3-D
//! rotation folded into the window gather, one flash attention per window
//! segment (a warp a query row, f32 online softmax), the output gather with the
//! text pooled by its mean over the windows, the gated residuals, GELU or
//! SwiGLU, and the gated MLP residual.
//!
//! The VAE half keeps its activation NHWC in f32 in the two arrays of
//! `seedvr2_plan`: a 3x3 convolution is a kernel that lays a band of rows out
//! with its border (the norm, or the upsampler's pixel shuffle, applied on the
//! way) and f32 GEMMs that read the windows where they lie, a downsampler the
//! same over its windows at stride 2 with the far zero row and column, a 1x1 a
//! plain GEMM, the mid-block attention Q K^T -> softmax -> P V over query
//! chunks.
//!
//! The host keeps its own path and stays the reference: any refusal here
//! (`false` / `None`) falls back to it. `CMF_SEEDVR2_CUDA=0` keeps the host
//! path.

use super::*;
use crate::gpu::{SvDitJob, SvMat, SvStream, SvVaeOp};
use crate::seedvr2_plan::{self as plan, SvAttn, SvConv, SvNorm, SvWork};
use std::collections::HashMap;

const SV_SRC: &str = include_str!("seedvr2.cu");
/// The norms' epsilon.
const NORM_EPS: f32 = 1e-5;

fn enabled() -> bool {
    std::env::var("CMF_SEEDVR2_CUDA").as_deref() != Ok("0")
}

#[derive(Clone, Copy)]
struct SvFuncs {
    norm: cs::CUfunction,
    bias32: cs::CUfunction,
    qkg: cs::CUfunction,
    heads: cs::CUfunction,
    flash: cs::CUfunction,
    gath: cs::CUfunction,
    gath16: cs::CUfunction,
    gres: cs::CUfunction,
    act: cs::CUfunction,
    softmax: cs::CUfunction,
    d2hwc: cs::CUfunction,
    hwc2d: cs::CUfunction,
    band: cs::CUfunction,
    band_up: cs::CUfunction,
    unband: cs::CUfunction,
    win: cs::CUfunction,
    bias_rows: cs::CUfunction,
    gn_part: cs::CUfunction,
    gn_fin: cs::CUfunction,
    gn_apply: cs::CUfunction,
    add: cs::CUfunction,
}

fn funcs(st: &mut SvState, c: &Ctx) -> Res<SvFuncs> {
    if let Some(f) = st.funcs {
        return Ok(f);
    }
    let m = compile(SV_SRC, Vec::new(), c.arch)?;
    let f = SvFuncs {
        norm: func(m, "sv_norm")?,
        bias32: func(m, "sv_bias_f32")?,
        qkg: func(m, "sv_qkg")?,
        heads: func(m, "sv_heads")?,
        flash: func(m, "sv_flash")?,
        gath: func(m, "sv_gath")?,
        gath16: func(m, "sv_gath16")?,
        gres: func(m, "sv_gres")?,
        act: func(m, "sv_act")?,
        softmax: func(m, "sv_softmax")?,
        d2hwc: func(m, "sv_d2hwc")?,
        hwc2d: func(m, "sv_hwc2d")?,
        band: func(m, "sv_band")?,
        band_up: func(m, "sv_band_up")?,
        unband: func(m, "sv_unband")?,
        win: func(m, "sv_win")?,
        bias_rows: func(m, "sv_bias_rows")?,
        gn_part: func(m, "sv_gn_part")?,
        gn_fin: func(m, "sv_gn_fin")?,
        gn_apply: func(m, "sv_gn_apply")?,
        add: func(m, "sv_add")?,
    };
    st.funcs = Some(f);
    Ok(f)
}

/// The card's SeedVR2 state: the compiled kernels, the container the weights
/// came from, the f16 weight planes, the f32 vectors and convolution taps, and
/// the working buffers (they only grow). Dropped by `seedvr2_release` or when
/// the container changes.
#[derive(Default)]
pub(super) struct SvState {
    funcs: Option<SvFuncs>,
    model: usize,
    mats: HashMap<usize, Arc<Buf>>,
    vecs: HashMap<(usize, usize), Arc<Buf>>,
    convs: HashMap<(usize, usize, usize, usize), Arc<Buf>>,
    bufs: HashMap<&'static str, Buf>,
    bytes: u64,
}

impl SvState {
    pub(super) fn clear(&mut self) {
        self.model = 0;
        self.mats.clear();
        self.vecs.clear();
        self.convs.clear();
        self.bufs.clear();
        self.bytes = 0;
    }

    fn adopt(&mut self, c: &Ctx, model: usize) -> Res<()> {
        if self.model != model {
            // queued work may still read the old container's planes
            c.sync()?;
            let keep = self.funcs;
            self.clear();
            self.funcs = keep;
            self.model = model;
        }
        Ok(())
    }

    /// A working buffer of at least `bytes`, kept between calls.
    fn buf(&mut self, c: &Ctx, name: &'static str, bytes: usize) -> Res<u64> {
        if let Some(b) = self.bufs.get(name) {
            if b.bytes >= bytes {
                return Ok(b.ptr);
            }
            c.sync()?;
            self.bufs.remove(name);
        }
        let b = Buf::direct(buf_bytes(bytes))?;
        let p = b.ptr;
        self.bufs.insert(name, b);
        Ok(p)
    }

    /// Room on the card for the working buffers `wants`, for `coming` bytes
    /// the call brings itself (`half` says whose weights they are) and for
    /// `flex.0` more buffers of one size each, between `flex.1` and `flex.2`
    /// bytes: that size. What this backend holds but does not need now
    /// (another stage's buffers, then the other half's weights) gives way
    /// before the call is refused.
    fn make_room(&mut self, c: &Ctx, wants: &[(&'static str, usize)], flex: (&[&'static str], usize, usize), half: Half, coming: usize) -> Res<usize> {
        let (names, least, most) = flex;
        let fixed: usize = wants.iter().map(|w| w.1).sum::<usize>() + coming + ROOM_SPARE;
        let held = |s: &Self| s.bufs.values().map(|b| b.bytes).sum::<usize>();
        let mut avail = card_free() + held(self);
        if fixed + names.len() * least > avail {
            // queued work may still read what goes
            c.sync()?;
            match half {
                Half::Autoencoder => self.mats.clear(),
                Half::Transformer => {
                    self.convs.clear();
                    self.vecs.clear();
                }
            }
            avail = card_free() + held(self);
        }
        if fixed + names.len() * least > avail {
            return Err(format!("{} MB of weights and buffers, the card has {} MB for them", (fixed + names.len() * least) >> 20, avail >> 20));
        }
        let each = ((avail - fixed) / names.len().max(1)).clamp(least, most.max(least));
        let short = |s: &Self, n: &str, b: usize| s.bufs.get(n).is_none_or(|x| x.bytes < b);
        let grow: usize = wants.iter().copied().chain(names.iter().map(|n| (*n, each))).filter(|(n, b)| short(self, n, *b)).map(|(_, b)| b).sum();
        if grow + coming + ROOM_SPARE > card_free() {
            c.sync()?;
            // one much larger than this call needs goes as well: what it has
            // too much is promised to the others
            self.bufs.retain(|n, b| wants.iter().any(|(w, x)| w == n && b.bytes >= *x && b.bytes <= buf_bytes(*x)));
        }
        Ok(each)
    }
}

/// Whose weights a call brings to the card.
#[derive(Clone, Copy)]
enum Half {
    Transformer,
    Autoencoder,
}

/// What a working buffer of `bytes` takes.
fn buf_bytes(bytes: usize) -> usize {
    bytes.max(64).next_multiple_of(2 << 20)
}

/// What a plane of `values` f32 takes: the driver hands out whole 2 MB pages,
/// small ones share them.
fn plane_bytes(values: usize) -> usize {
    let b = values * 4 + 64;
    b.next_multiple_of(if b < 1 << 20 { 4096 } else { 2 << 20 })
}

/// A plane's allocation beyond its values (the driver hands out whole 2 MB pages).
const PLANE_SPARE: usize = 2 << 20;

/// What a call leaves free beside its own buffers.
const ROOM_SPARE: usize = 128 << 20;

/// A weight matrix's f16 plane on the card, one continuous copy.
fn mat_buf(c: &Ctx, st: &mut SvState, rest: &mut State, model: usize, m: &SvMat<'_>) -> Res<u64> {
    st.adopt(c, model)?;
    if let Some(b) = st.mats.get(&m.idx) {
        return Ok(b.ptr);
    }
    let b = Buf::direct(m.rows * m.cols * 2 + 64)?;
    let p = b.ptr;
    if m.decodes_on_card() {
        // through MiniMax-H3's slot: the packed bytes go up, the card decodes
        unsafe { super::h3::expand(c, rest, m.model, m.idx, p, false, true)? };
    } else {
        let half = m.half()?;
        if half.is_empty() || half.len() != m.rows * m.cols * 2 {
            return Err("a weight matrix whose bytes do not match its shape".into());
        }
        unsafe { htod(p, &half)? };
    }
    st.bytes += b.bytes as u64;
    st.mats.insert(m.idx, Arc::new(b));
    Ok(p)
}

/// A host f32 vector on the card, kept by the address and length of the slice
/// (the caller's weights outlive the call).
fn vec_buf(c: &Ctx, st: &mut SvState, model: usize, v: &[f32]) -> Res<u64> {
    if v.is_empty() {
        return Err("an empty vector".into());
    }
    st.adopt(c, model)?;
    let key = (v.as_ptr() as usize, v.len());
    if let Some(b) = st.vecs.get(&key) {
        return Ok(b.ptr);
    }
    let b = Buf::direct(v.len() * 4 + 64)?;
    unsafe { htod(b.ptr, v)? };
    let p = b.ptr;
    st.bytes += b.bytes as u64;
    st.vecs.insert(key, Arc::new(b));
    Ok(p)
}

/// A 3x3 convolution weight `[oc][ic][9]` as `[3][oc][3 ic]` on the card: for
/// each row of the window its three pixels side by side, as they lie in the
/// operand, so a window row is one dense GEMM operand.
fn conv_taps(c: &Ctx, st: &mut SvState, model: usize, w: &[f32], oc: usize, ic: usize) -> Res<u64> {
    if w.len() != oc * ic * 9 {
        return Err("a convolution weight of the wrong size".into());
    }
    st.adopt(c, model)?;
    let key = (w.as_ptr() as usize, w.len(), oc, ic);
    if let Some(b) = st.convs.get(&key) {
        return Ok(b.ptr);
    }
    let mut t = vec![0f32; w.len()];
    for (dy, half) in t.chunks_exact_mut(oc * 3 * ic).enumerate() {
        for (o, row) in half.chunks_exact_mut(3 * ic).enumerate() {
            for (i, tap) in w[o * ic * 9..(o + 1) * ic * 9].chunks_exact(9).enumerate() {
                for dx in 0..3 {
                    row[dx * ic + i] = tap[dy * 3 + dx];
                }
            }
        }
    }
    let b = Buf::direct(t.len() * 4 + 64)?;
    unsafe { htod(b.ptr, &t)? };
    let p = b.ptr;
    st.bytes += b.bytes as u64;
    st.convs.insert(key, Arc::new(b));
    Ok(p)
}

// ════════════════════════════════════════════════════════════════════
// The transformer stack.
// ════════════════════════════════════════════════════════════════════

fn check_stream(s: &SvStream<'_>, dim: usize, ff: usize, swiglu: bool) -> Res<()> {
    if s.qkv.rows != 3 * dim || s.qkv.cols != dim || s.out.rows != dim || s.out.cols != dim {
        return Err("a stream's attention projections".into());
    }
    if s.mlp_in.rows != ff || s.mlp_in.cols != dim || s.mlp_out.rows != dim || s.mlp_out.cols != ff {
        return Err("a stream's feed-forward projections".into());
    }
    if let Some(g) = s.mlp_gate.as_ref() {
        if g.rows != ff || g.cols != dim {
            return Err("a stream's mlp_gate".into());
        }
    }
    if swiglu && s.mlp_gate.is_none() {
        return Err("a SwiGLU stream without its gate".into());
    }
    if s.nq.len() < 128 || s.nk.len() < 128 {
        return Err("a stream's head norms".into());
    }
    if s.out_b.len() != dim {
        return Err("a stream's out bias".into());
    }
    if s.qkv_b.is_some_and(|b| b.len() != 3 * dim) || s.mlp_in_b.is_some_and(|b| b.len() != ff) || s.mlp_out_b.is_some_and(|b| b.len() != dim) {
        return Err("a stream's bias".into());
    }
    for m in s.mods.iter() {
        if m.scale.len() != dim || m.shift.len() != dim || m.gate.len() != dim {
            return Err("a stream's modulation".into());
        }
    }
    Ok(())
}

/// `rows` rows of `x` through RMS norm + modulation (flags 1 = learned weight,
/// 2 = AdaSingle scale/shift from `mods` at `off`) into the f16 panel `out`.
#[allow(clippy::too_many_arguments)]
unsafe fn norm_k(c: &Ctx, f: &SvFuncs, x: u64, out: u64, mods: u64, rows: usize, dim: usize, flags: i32, off: usize) -> Res<()> {
    let (wptr, di, sco, sho) = (0u64, dim as i32, off as i32, (off + dim) as i32);
    unsafe { c.launch(f.norm, (rows as u32, 1), 256, 0, kargs!(x, wptr, mods, out, di, flags, sco, sho, NORM_EPS)) }
}

/// `y` (f32 `[rows][3*dim]` from the GEMM) plus the qkv bias.
#[allow(clippy::too_many_arguments)]
unsafe fn bias_k(c: &Ctx, f: &SvFuncs, y: u64, b: u64, n: i64, cols: i32, bcols: i32) -> Res<()> {
    if b == 0 {
        return Ok(());
    }
    let grid = ((n as u64).div_ceil(256)).max(1) as u32;
    unsafe { c.launch(f.bias32, (grid, 1), 256, 0, kargs!(y, b, n, cols, bcols)) }
}

/// `out[rows][out_cols] = act[rows][k] * w[out_cols][k]^T` as an f16 GEMM.
unsafe fn gemm_h(c: &Ctx, out_cols: usize, rows: usize, k: usize, w: u64, act: u64, out: u64) -> Res<()> {
    unsafe { c.gemm(true, false, out_cols, rows, k, 1.0, w, k, act, k, 0.0, out, out_cols, Gemm::Half) }
}

/// The gated residual into the stream `x`.
#[allow(clippy::too_many_arguments)]
unsafe fn gres_k(c: &Ctx, f: &SvFuncs, x: u64, y: u64, mods: u64, b: u64, rows: usize, dim: usize, hasg: i32, hasb: i32, goff: usize, mode: i32) -> Res<()> {
    let (n, di, go) = ((rows * dim) as i64, dim as i32, goff as i32);
    let grid = ((n as u64).div_ceil(256)).max(1) as u32;
    unsafe { c.launch(f.gres, (grid, 1), 256, 0, kargs!(x, y, mods, b, n, di, hasg, hasb, go, mode)) }
}

/// One stream's MLP: the norm + modulation, the input projection (and the
/// gate for SwiGLU), the nonlinearity into its f16 panel, the output
/// projection and the gated residual.
#[allow(clippy::too_many_arguments)]
unsafe fn mlp_stream(
    c: &Ctx, st: &mut SvState, rest: &mut State, f: &SvFuncs, swiglu: bool, model: usize, s: &SvStream<'_>,
    x: u64, xn: u64, xa: u64, h: u64, g: u64, y: u64, mods: u64,
    rows: usize, dim: usize, ff: usize, flags: i32, moff: usize,
) -> Res<()> {
    unsafe {
        norm_k(c, f, x, xn, mods, rows, dim, flags, moff)?;
        let wi = mat_buf(c, st, rest, model, &s.mlp_in)?;
        gemm_h(c, ff, rows, dim, wi, xn, h)?;
        if swiglu {
            let wg = mat_buf(c, st, rest, model, s.mlp_gate.as_ref().ok_or("a SwiGLU stream without its gate")?)?;
            gemm_h(c, ff, rows, dim, wg, xn, g)?;
        }
        let bp = match s.mlp_in_b {
            Some(v) => vec_buf(c, st, model, v)?,
            None => 0u64,
        };
        let (hasb, n, cols, mode) = (if bp != 0 { 1i32 } else { 0i32 }, (rows * ff) as i64, ff as i32, if swiglu { 1i32 } else { 0i32 });
        let grid = ((n as u64).div_ceil(256)).max(1) as u32;
        c.launch(f.act, (grid, 1), 256, 0, kargs!(h, g, bp, xa, n, cols, mode, hasb))?;
        let wo = mat_buf(c, st, rest, model, &s.mlp_out)?;
        gemm_h(c, dim, rows, ff, wo, xa, y)?;
        let bo = match s.mlp_out_b {
            Some(v) => vec_buf(c, st, model, v)?,
            None => 0u64,
        };
        gres_k(c, f, x, y, mods, bo, rows, dim, 1, if bo != 0 { 1 } else { 0 }, moff + 2 * dim, 0)
    }
}

/// One plan's device tables.
struct PlanDev {
    gv_dst: u64,
    gv_src: u64,
    gv_len: usize,
    gt_dst: u64,
    gt_src: u64,
    gt_len: usize,
    cos: u64,
    sin: u64,
    tcos: u64,
    tsin: u64,
    trope: i32,
    av_src: u64,
    cu: u64,
    vl: u64,
    nwin: usize,
    max_tiles: usize,
    /// For the tensor cores' attention: the window of each gathered row (video,
    /// text), and each window's rows and the start of its v planes, whose rows
    /// are rounded up to 16.
    gv_win: u64,
    gt_win: u64,
    cv: u64,
    wins: Vec<(usize, usize, usize)>,
}

/// A table uploaded for the call, kept alive in `keep`.
fn put<T: Copy>(keep: &mut Vec<Buf>, v: &[T]) -> Res<u64> {
    let b = Buf::from_slice(v)?;
    let p = b.ptr;
    keep.push(b);
    Ok(p)
}

unsafe fn dit_run(c: &Ctx, st: &mut SvState, rest: &mut State, tensor: Option<cs::CUfunction>, job: &mut SvDitJob<'_>) -> Res<()> {
    let tc = tensor.is_some();
    let (dim, heads, pairs) = (job.dim, job.heads, job.pairs);
    let (n_v, n_t) = (job.n_v, job.n_t);
    let model = job.model;
    if dim == 0 || !dim.is_multiple_of(128) || heads * 128 != dim || 2 * pairs > 128 {
        return Err("a transformer geometry the GEMMs cannot take".into());
    }
    if n_v == 0 || n_t == 0 || job.x.len() != n_v * dim || job.t.len() != n_t * dim {
        return Err("streams of the wrong size".into());
    }
    let nb = job.blocks.len();
    if nb == 0 || job.block_plan.len() != nb || job.plans.is_empty() {
        return Err("an empty block stack".into());
    }
    let ff = job.blocks[0].vid.mlp_in.rows;
    if ff == 0 || !ff.is_multiple_of(8) {
        return Err("a feed-forward width the GEMMs cannot take".into());
    }
    for (bi, b) in job.blocks.iter().enumerate() {
        if job.block_plan[bi] >= job.plans.len() {
            return Err("a block without a plan".into());
        }
        check_stream(&b.vid, dim, ff, job.swiglu)?;
        if let Some(t) = b.txt.as_ref() {
            check_stream(t, dim, ff, job.swiglu)?;
        }
    }
    let cat_max = job.plans.iter().map(|p| p.cat_rows).max().unwrap_or(0);
    if cat_max < n_v + n_t {
        return Err("a plan without rows".into());
    }
    // The planes not yet on the card and this stack's activations, against
    // the card's room before anything is uploaded.
    st.adopt(c, model)?;
    let missing = |st: &SvState| -> Vec<usize> {
        job.blocks.iter().map(|b| b.mats().filter(|m| !st.mats.contains_key(&m.idx)).map(|m| m.rows * m.cols * 2 + PLANE_SPARE).sum()).collect()
    };
    // the plans' index and rotation tables, which go up for this call
    let tables: usize = job.plans.iter().map(|p| {
        let rows = [p.gv_dst.len(), p.gv_src.len(), p.gt_dst.len(), p.gt_src.len(), p.av_src.len(), p.cos.len(), p.sin.len()];
        rows.into_iter().chain([p.tcos, p.tsin].map(|t| t.map_or(0, |t| t.len()))).map(plane_bytes).sum::<usize>()
    }).sum();
    let gates = if job.swiglu { ff } else { 0 };
    // every window's v rows rounded up to 16
    let v_rows = job.plans.iter().map(|p| p.cat_rows + 15 * p.vid_len.len()).max().unwrap_or(0);
    let wants = [
        ("sv x", n_v * dim * 4),
        ("sv t", n_t * dim * 4),
        ("sv xn_v", n_v * dim * 2),
        ("sv xn_t", n_t * dim * 2),
        ("sv xa_v", n_v * ff * 2),
        ("sv xa_t", n_t * ff * 2),
        ("sv qkv_v", n_v * 3 * dim * 4),
        ("sv qkv_t", n_t * 3 * dim * 4),
        // q, k and v in f16 (v in rounded windows), or all three in f32
        ("sv qkv_w", if tc { (2 * cat_max + v_rows) * dim * 2 } else { cat_max * 3 * dim * 4 }),
        ("sv att", cat_max * dim * if tc { 2 } else { 4 }),
        ("sv y_v", n_v * dim * 4),
        ("sv y_t", n_t * dim * 4),
        ("sv h_v", n_v * ff * 4),
        ("sv g_v", (n_v * gates * 4).max(64)),
        ("sv h_t", n_t * ff * 4),
        ("sv g_t", (n_t * gates * 4).max(64)),
    ];
    // All of them beside the buffers, or, on a card too small for that, one
    // block's at a time.
    let all: usize = missing(st).iter().sum();
    if st.make_room(c, &wants, (&[], 0, 0), Half::Transformer, all + tables).is_err() {
        let slot = job.blocks.iter().map(|b| b.mats().map(|m| m.rows * m.cols * 2 + PLANE_SPARE).sum()).max().unwrap_or(0);
        if let Err(e) = st.make_room(c, &wants, (&[], 0, 0), Half::Transformer, slot + tables) {
            // the planes an earlier picture left may be what is in the way
            if st.mats.is_empty() {
                return Err(e);
            }
            c.sync()?;
            st.mats.clear();
            st.make_room(c, &wants, (&[], 0, 0), Half::Transformer, slot + tables)?;
        }
    }
    // The plans' index and rotation tables, the modulations, then the buffers.
    let mut keep: Vec<Buf> = Vec::new();
    let mut pdev: Vec<PlanDev> = Vec::with_capacity(job.plans.len());
    for p in job.plans.iter() {
        if p.gv_dst.len() != p.gv_src.len() || p.gt_dst.len() != p.gt_src.len() || p.av_src.len() != n_v {
            return Err("a plan of the wrong size".into());
        }
        let nwin = p.vid_len.len();
        if nwin == 0 || p.cu.len() != nwin + 1 {
            return Err("a plan's windows".into());
        }
        if p.cu[nwin] as usize != p.cat_rows || p.cat_rows < n_v + nwin * n_t {
            return Err("a plan's window prefix sums".into());
        }
        if p.cos.len() != n_v * pairs || p.sin.len() != n_v * pairs {
            return Err("a plan's video rotation table".into());
        }
        let (tcos, tsin, trope) = match (p.tcos, p.tsin) {
            (Some(a), Some(b)) => {
                if a.len() != n_t * pairs || b.len() != n_t * pairs {
                    return Err("a plan's text rotation table".into());
                }
                (put(&mut keep, a)?, put(&mut keep, b)?, 1i32)
            }
            (None, None) => (0u64, 0u64, 0i32),
            _ => return Err("a plan's text rotation table".into()),
        };
        let mut max_tiles = 0usize;
        for w in 0..nwin {
            let len = (p.cu[w + 1] - p.cu[w]) as usize;
            max_tiles = max_tiles.max(len.div_ceil(8));
        }
        if max_tiles == 0 || max_tiles > 0x3fff_ffff {
            return Err("a window grid over the dispatch limit".into());
        }
        let mut cv = vec![0u32; nwin + 1];
        for w in 0..nwin {
            cv[w + 1] = cv[w] + (p.cu[w + 1] - p.cu[w]).next_multiple_of(16);
        }
        if cv[nwin] as usize > v_rows {
            return Err("a plan with more windows than counted".into());
        }
        let wins = (0..nwin).map(|w| (p.cu[w] as usize, (p.cu[w + 1] - p.cu[w]) as usize, cv[w] as usize)).collect();
        let of = |dst: &[u32]| -> Vec<u32> { dst.iter().map(|d| p.cu.partition_point(|c| c <= d) as u32 - 1).collect() };
        pdev.push(PlanDev {
            gv_win: put(&mut keep, &of(p.gv_dst))?,
            gt_win: put(&mut keep, &of(p.gt_dst))?,
            cv: put(&mut keep, &cv)?,
            wins,
            gv_dst: put(&mut keep, p.gv_dst)?,
            gv_src: put(&mut keep, p.gv_src)?,
            gv_len: p.gv_dst.len(),
            gt_dst: put(&mut keep, p.gt_dst)?,
            gt_src: put(&mut keep, p.gt_src)?,
            gt_len: p.gt_dst.len(),
            cos: put(&mut keep, p.cos)?,
            sin: put(&mut keep, p.sin)?,
            tcos,
            tsin,
            trope,
            av_src: put(&mut keep, p.av_src)?,
            cu: put(&mut keep, p.cu)?,
            vl: put(&mut keep, p.vid_len)?,
            nwin,
            max_tiles,
        });
    }
    // [block][stream][layer][scale, shift, gate][dim]
    let mut mvec: Vec<f32> = Vec::new();
    let mut moff: Vec<(usize, usize)> = vec![(0, 0); nb];
    for (bi, b) in job.blocks.iter().enumerate() {
        let v = mvec.len();
        for sm in b.vid.mods.iter() {
            mvec.extend_from_slice(sm.scale);
            mvec.extend_from_slice(sm.shift);
            mvec.extend_from_slice(sm.gate);
        }
        let t = match b.txt.as_ref() {
            Some(ts) => {
                let at = mvec.len();
                for sm in ts.mods.iter() {
                    mvec.extend_from_slice(sm.scale);
                    mvec.extend_from_slice(sm.shift);
                    mvec.extend_from_slice(sm.gate);
                }
                at
            }
            None => v,
        };
        moff[bi] = (v, t);
    }
    let mods = put(&mut keep, &mvec)?;
    let f = funcs(st, c)?;
    let mut b = [0u64; 16];
    for (at, (n, bytes)) in b.iter_mut().zip(wants) {
        *at = st.buf(c, n, bytes)?;
    }
    let [xb, tb, xn_v, xn_t, xa_v, xa_t, qkv_v, qkv_t, qkv_w, att, y_v, y_t, h_v, g_v, h_t, g_t] = b;
    unsafe {
        cu::memcpy_htod_async(xb, job.x, c.stream).map_err(derr)?;
        cu::memcpy_htod_async(tb, job.t, c.stream).map_err(derr)?;
        if tc {
            // the rows past a window's end have a weight of zero, which only a
            // finite value keeps at zero
            cu::memset_d8_async(qkv_w, 0, (2 * cat_max + v_rows) * dim * 2, c.stream).map_err(derr)?;
        }
    }
    // Which blocks' planes pass through instead of staying: the last ones,
    // when what is free now does not take them all.
    let need = missing(st);
    let mut room = card_free().saturating_sub(ROOM_SPARE);
    let mut pass = vec![false; nb];
    if need.iter().sum::<usize>() > room {
        room = room.saturating_sub(need.iter().copied().max().unwrap_or(0));
        for (p, n) in pass.iter_mut().zip(&need) {
            *p = *n > room;
            room -= if *p { 0 } else { *n };
        }
    }
    let scale = 1.0f32 / 128f32.sqrt();
    let di = dim as i32;
    let pi = pairs as i32;
    let invn = pdev.iter().map(|p| 1.0f32 / p.nwin as f32).collect::<Vec<f32>>();
    for (bi, b) in job.blocks.iter().enumerate() {
        let pidx = job.block_plan[bi];
        let pd = &pdev[pidx];
        let vid = &b.vid;
        let ts = b.txt.as_ref().unwrap_or(&b.vid);
        let skip = b.txt_skip_mlp;
        let (vo, to) = moff[bi];
        let nwi = pd.nwin as i32;
        let iv = invn[pidx];
        unsafe {
            // ── attention: norm + modulation, the projections, the window gather
            norm_k(c, &f, xb, xn_v, mods, n_v, dim, 2, vo)?;
            norm_k(c, &f, tb, xn_t, mods, n_t, dim, if skip { 0 } else { 2 }, to)?;
            let wq = mat_buf(c, st, rest, model, &vid.qkv)?;
            gemm_h(c, 3 * dim, n_v, dim, wq, xn_v, qkv_v)?;
            let bq = match vid.qkv_b {
                Some(v) => vec_buf(c, st, model, v)?,
                None => 0u64,
            };
            bias_k(c, &f, qkv_v, bq, (n_v * 3 * dim) as i64, (3 * dim) as i32, (3 * dim) as i32)?;
            let wqt = mat_buf(c, st, rest, model, &ts.qkv)?;
            gemm_h(c, 3 * dim, n_t, dim, wqt, xn_t, qkv_t)?;
            let bqt = match ts.qkv_b {
                Some(v) => vec_buf(c, st, model, v)?,
                None => 0u64,
            };
            bias_k(c, &f, qkv_t, bqt, (n_t * 3 * dim) as i64, (3 * dim) as i32, (3 * dim) as i32)?;
            let nq = vec_buf(c, st, model, vid.nq)?;
            let nk = vec_buf(c, st, model, vid.nk)?;
            let nqt = vec_buf(c, st, model, ts.nq)?;
            let nkt = vec_buf(c, st, model, ts.nk)?;
            let (gv, gt) = ((pd.gv_len as u32, heads as u32), (pd.gt_len as u32, heads as u32));
            let (nv, nt) = (n_v as i32, n_t as i32);
            let gath = if let Some(fl) = tensor {
                let (k16, v16) = (qkv_w + (cat_max * dim * 2) as u64, qkv_w + (2 * cat_max * dim * 2) as u64);
                c.launch(f.heads, gv, 128, 0, kargs!(qkv_v, pd.gv_dst, pd.gv_src, pd.gv_win, pd.cu, pd.cv, pd.cos, pd.sin, nq, nk, qkv_w, k16, v16, di, pi, 1i32))?;
                c.launch(f.heads, gt, 128, 0, kargs!(qkv_t, pd.gt_dst, pd.gt_src, pd.gt_win, pd.cu, pd.cv, pd.tcos, pd.tsin, nqt, nkt, qkv_w, k16, v16, di, pi, pd.trope))?;
                for &(s0, n, v0) in &pd.wins {
                    let (at, vat) = ((s0 * dim * 2) as u64, (v0 * dim * 2) as u64);
                    let (ni, ns, nh) = (n as i32, n.next_multiple_of(16) as i32, heads as i32);
                    c.launch(fl, (n.div_ceil(64) as u32, heads as u32), 128, 0, kargs!(qkv_w + at, k16 + at, v16 + vat, att + at, ni, ns, nh, scale, 1i32))?;
                }
                f.gath16
            } else {
                c.launch(f.qkg, gv, 128, 0, kargs!(qkv_v, pd.gv_dst, pd.gv_src, pd.cos, pd.sin, nq, nk, qkv_w, di, pi, 1i32))?;
                c.launch(f.qkg, gt, 128, 0, kargs!(qkv_t, pd.gt_dst, pd.gt_src, pd.tcos, pd.tsin, nqt, nkt, qkv_w, di, pi, pd.trope))?;
                if heads > 65535 || pd.nwin > 65535 {
                    return Err("a window grid over the dispatch limit".into());
                }
                c.launch_3d(f.flash, (pd.max_tiles as u32, heads as u32, pd.nwin as u32), 256, 0, kargs!(qkv_w, pd.cu, att, di, scale, nwi))?;
                f.gath
            };
            c.launch(gath, blocks(n_v * dim), 256, 0, kargs!(att, pd.av_src, pd.cu, pd.vl, xn_v, nv, di, 0i32, nwi, iv))?;
            c.launch(gath, blocks(n_t * dim), 256, 0, kargs!(att, 0u64, pd.cu, pd.vl, xn_t, nt, di, 1i32, nwi, iv))?;
            // ── the output projections and the gated residuals
            let wo = mat_buf(c, st, rest, model, &vid.out)?;
            gemm_h(c, dim, n_v, dim, wo, xn_v, y_v)?;
            let wot = mat_buf(c, st, rest, model, &ts.out)?;
            gemm_h(c, dim, n_t, dim, wot, xn_t, y_t)?;
            let obv = vec_buf(c, st, model, vid.out_b)?;
            let obt = vec_buf(c, st, model, ts.out_b)?;
            gres_k(c, &f, xb, y_v, mods, obv, n_v, dim, 1, 1, vo + 2 * dim, 0)?;
            gres_k(c, &f, tb, y_t, mods, obt, n_t, dim, if skip { 0 } else { 1 }, 1, to + 2 * dim, 0)?;
            // ── the MLPs
            mlp_stream(c, st, rest, &f, job.swiglu, model, vid, xb, xn_v, xa_v, h_v, g_v, y_v, mods, n_v, dim, ff, 2, vo + 3 * dim)?;
            if skip {
                gres_k(c, &f, tb, 0u64, mods, 0u64, n_t, dim, 0, 0, 0, 1)?;
            } else {
                mlp_stream(c, st, rest, &f, job.swiglu, model, ts, tb, xn_t, xa_t, h_t, g_t, y_t, mods, n_t, dim, ff, 2, to + 3 * dim)?;
            }
        }
        if pass[bi] {
            c.sync()?;
            b.mats().for_each(|m| drop(st.mats.remove(&m.idx)));
        }
    }
    let mut ov = vec![0f32; n_v * dim];
    let mut ot = vec![0f32; n_t * dim];
    unsafe {
        cu::memcpy_dtoh_async(&mut ov, xb, c.stream).map_err(derr)?;
        cu::memcpy_dtoh_async(&mut ot, tb, c.stream).map_err(derr)?;
    }
    c.sync()?;
    if ov.iter().chain(ot.iter()).any(|x| !x.is_finite()) {
        return Err("a stream came back with a value that is not finite".into());
    }
    job.x.copy_from_slice(&ov);
    job.t.copy_from_slice(&ot);
    drop(keep);
    Ok(())
}

/// `f`, with the time of each kernel on stderr under `CMF_SEEDVR2_KT=1`.
fn timed<T>(c: &Ctx, what: &str, f: impl FnOnce() -> Res<T>) -> Res<T> {
    if std::env::var("CMF_SEEDVR2_KT").as_deref() != Ok("1") {
        return f();
    }
    kt_start();
    let t0 = std::time::Instant::now();
    let r = f();
    let _ = c.sync();
    kt_stop_as(what);
    eprintln!("{what}: {:.2} ms of the call", t0.elapsed().as_secs_f64() * 1e3);
    r
}

/// The transformer stack on the card. `false`: nothing was written and the
/// caller runs its host path.
pub fn seedvr2_dit(job: &mut SvDitJob<'_>) -> bool {
    if !enabled() {
        return false;
    }
    let Some(c) = ctx() else { return false };
    if c.current().is_err() {
        return false;
    }
    let mut st = c.st.lock().unwrap();
    // the engine's flash attention on the tensor cores, where the card has them
    let tensor = if std::env::var("CMF_SEEDVR2_FLASH").as_deref() == Ok("0") { None } else { st.h3.flash(c, 128, false) };
    let mut sv = std::mem::take(&mut st.h3.sv);
    let ran = timed(c, "seedvr2 dit", || unsafe { dit_run(c, &mut sv, &mut st, tensor, job) });
    st.h3.sv = sv;
    match ran {
        Ok(()) => true,
        Err(e) => {
            let _ = c.sync();
            decline("seedvr2 dit", &e);
            st.h3.sv.clear();
            false
        }
    }
}

// ════════════════════════════════════════════════════════════════════
// The VAE half: one encoder or decoder chain over a [c][h][w] frame.
// ════════════════════════════════════════════════════════════════════

/// How the autoencoder's products run: `CMF_SEEDVR2_VAE_PREC` = `f32`, `tf32`.
fn vae_prec() -> Gemm {
    static P: OnceLock<Gemm> = OnceLock::new();
    *P.get_or_init(|| match std::env::var("CMF_SEEDVR2_VAE_PREC").as_deref() {
        Ok("tf32") => Gemm::Tf32,
        _ => Gemm::F32,
    })
}

/// The blocks of 256 threads over `n` values.
fn blocks(n: usize) -> (u32, u32) {
    (n.div_ceil(256).max(1) as u32, 1)
}

/// A 1x1 convolution over `n` pixels: the f32 GEMM plus its bias.
#[allow(clippy::too_many_arguments)]
unsafe fn point(
    c: &Ctx, st: &mut SvState, model: usize, f: &SvFuncs, act: u64, out: u64,
    w: &[f32], b: &[f32], ic: usize, oc: usize, n: usize,
) -> Res<()> {
    let wp = vec_buf(c, st, model, w)?;
    let bp = vec_buf(c, st, model, b)?;
    let (total, oci) = ((n * oc) as i64, oc as i32);
    unsafe {
        c.gemm(true, false, oc, n, ic, 1.0, wp, ic, act, ic, 0.0, out, oc, vae_prec())?;
        c.launch(f.bias_rows, blocks(n * oc), 256, 0, kargs!(out, bp, total, oci))
    }
}

/// The values of a group one block of the statistics takes.
const GN_PIECE: usize = 32768;

/// The most pieces a group of a `px`-pixel activation of `ch` channels falls in.
fn gn_pieces(ch: usize, px: usize) -> (usize, usize) {
    let rows = GN_PIECE / (ch / 32).max(1);
    (rows, px.div_ceil(rows))
}

/// The statistics of GroupNorm(32) over `px` pixels, and the affine's planes.
unsafe fn gn_stats(c: &Ctx, st: &mut SvState, model: usize, f: &SvFuncs, act: u64, n: &SvNorm<'_>, ch: usize, px: usize) -> Res<(u64, u64, u64)> {
    let wp = vec_buf(c, st, model, n.w)?;
    let bp = vec_buf(c, st, model, n.b)?;
    let (rows, pieces) = gn_pieces(ch, px);
    let part = st.buf(c, "sv vae part", 32 * pieces * 16)?;
    let stats = st.buf(c, "sv vae stats", 32 * 8)?;
    let (ci, hw, ri, pi, all) = (ch as i32, px as i64, rows as i32, pieces as i32, (px * (ch / 32)) as i64);
    unsafe {
        c.launch(f.gn_part, (pieces as u32, 32), 256, 0, kargs!(act, part, ci, hw, ri, pi))?;
        c.launch(f.gn_fin, (32, 1), 256, 0, kargs!(part, stats, pi, all))?;
    }
    Ok((stats, wp, bp))
}

/// A 3x3 convolution of the frame `h` x `w` in `src`, a band of rows at a time.
///
/// The operand of a band lies with a border of one pixel, so a window row is
/// `3 ic` values in a row, and the windows of every third pixel follow one
/// another without a gap: the operand is read where it lies, three GEMMs for
/// each of the window's three rows, their results three pixels apart. Nothing
/// is copied out per tap. The windows that run over the end of a row write the
/// two border columns of the result, which are dropped.
#[allow(clippy::too_many_arguments)]
unsafe fn conv(c: &Ctx, st: &mut SvState, model: usize, f: &SvFuncs, s: &SvConv<'_>, h: usize, w: usize, src: u64, dst: u64, cap: usize) -> Res<()> {
    let (ic, oc) = (s.ic, s.oc);
    let (k, k3) = (ic as i32, 3 * ic);
    let taps = conv_taps(c, st, model, s.w, oc, ic)?;
    let bias = vec_buf(c, st, model, s.b)?;
    let row_taps = |dy: usize| taps + (dy * oc * k3 * 4) as u64;
    let oci = oc as i32;
    if s.down {
        let (oh, ow) = (h / 2, w / 2);
        let most = (cap / (ow * k3 * 4)).clamp(1, oh);
        let win = st.buf(c, "sv vae band", most * ow * k3 * 4)?;
        let (hi, wi) = (h as i32, w as i32);
        for r0 in (0..oh).step_by(most) {
            let px = most.min(oh - r0) * ow;
            let (r, total) = (r0 as i32, (px * k3) as u32);
            for dy in 0..3usize {
                let d = dy as i32;
                unsafe {
                    c.launch(f.win, blocks(px * k3), 256, 0, kargs!(src, win, hi, wi, k, r, d, total))?;
                    c.gemm(true, false, oc, px, k3, 1.0, row_taps(dy), k3, win, k3, if dy == 0 { 0.0 } else { 1.0 }, dst + (r0 * ow * oc * 4) as u64, oc, vae_prec())?;
                }
            }
        }
        let total = (oh * ow * oc) as i64;
        return unsafe { c.launch(f.bias_rows, blocks(oh * ow * oc), 256, 0, kargs!(dst, bias, total, oci)) };
    }
    // the frame the convolution reads: the raised one behind an upsampler
    let (fh, fw) = if s.up.is_some() { (2 * h, 2 * w) } else { (h, w) };
    let pitch = fw + 2;
    let stats = match &s.norm {
        Some(n) => unsafe { gn_stats(c, st, model, f, src, n, ic, h * w)? },
        None => (0, 0, 0),
    };
    let silu = s.norm.is_some_and(|n| n.silu) as i32;
    let most = (cap / (pitch * ic.max(oc) * 4)).saturating_sub(2).clamp(1, fh);
    // two pixels past the end: the last windows of the last row look there
    let band = st.buf(c, "sv vae band", ((most + 2) * pitch + 2) * ic * 4)?;
    let res = st.buf(c, "sv vae out", most * pitch * oc * 4)?;
    let up = match &s.up {
        Some((uw, ub)) => {
            let raw = st.buf(c, "sv vae raw", (most / 2 + 2).min(h) * w * 4 * ic * 4)?;
            Some((vec_buf(c, st, model, uw)?, vec_buf(c, st, model, ub)?, raw))
        }
        None => None,
    };
    let edge = if src == dst && most < fh { st.buf(c, "sv vae edge", fw * ic * 4)? } else { 0 };
    let (hi, wi) = (fh as i32, fw as i32);
    for r0 in (0..fh).step_by(most) {
        let rows = most.min(fh - r0);
        let (r, vals) = (r0 as i32, (rows + 2) * pitch * ic);
        let total = vals as u32;
        unsafe {
            if let Some((uw, ub, raw)) = up {
                let (a, b) = (r0.saturating_sub(1) / 2, (r0 + rows).min(fh - 1) / 2);
                c.gemm(true, false, 4 * ic, (b + 1 - a) * w, ic, 1.0, uw, ic, src + (a * w * ic * 4) as u64, ic, 0.0, raw, 4 * ic, vae_prec())?;
                let rr0 = a as i32;
                c.launch(f.band_up, blocks(vals), 256, 0, kargs!(raw, band, ub, hi, wi, k, r, rr0, total))?;
            } else {
                let above = if r0 > 0 { edge } else { 0 };
                c.launch(f.band, blocks(vals), 256, 0, kargs!(src, above, band, stats.0, stats.1, stats.2, hi, wi, k, r, silu, total))?;
            }
            for dy in 0..3usize {
                for p in 0..3usize {
                    let at = band + ((dy * pitch + p) * ic * 4) as u64;
                    let n = (rows * pitch - p).div_ceil(3);
                    c.gemm(true, false, oc, n, k3, 1.0, row_taps(dy), k3, at, k3, if dy == 0 { 0.0 } else { 1.0 }, res + (p * oc * 4) as u64, 3 * oc, vae_prec())?;
                }
            }
            if edge != 0 && r0 + rows < fh {
                cu::memcpy_dtod_async(edge, src + ((r0 + rows - 1) * fw * ic * 4) as u64, fw * ic * 4, c.stream).map_err(derr)?;
            }
            let total = (rows * fw * oc) as u32;
            c.launch(f.unband, blocks(rows * fw * oc), 256, 0, kargs!(res, dst + (r0 * fw * oc * 4) as u64, bias, wi, oci, total))?;
        }
    }
    Ok(())
}

/// The query rows of the attention scored at once.
const ATT_ROWS: usize = 512;

/// The mid block's attention over `p` tokens of `ch` values: the projections of
/// the normed activation, QK^T, the softmax and P V a band of queries at a
/// time, the output projection into `dst`.
#[allow(clippy::too_many_arguments)]
unsafe fn attn(c: &Ctx, st: &mut SvState, model: usize, f: &SvFuncs, s: &SvAttn<'_>, ch: usize, p: usize, src: u64, dst: u64) -> Res<()> {
    let bytes = p * ch * 4;
    let x = st.buf(c, "sv vae att", bytes)?;
    let q = st.buf(c, "sv vae q", bytes)?;
    let k = st.buf(c, "sv vae k", bytes)?;
    let v = st.buf(c, "sv vae v", bytes)?;
    let nq = ATT_ROWS.min(p);
    let sc = st.buf(c, "sv vae sc", nq * p * 4)?;
    let scale = 1.0f32 / (ch as f32).sqrt();
    let (pi, n, ci, plain) = (p as i32, (p * ch) as i64, ch as i32, 0i32);
    unsafe {
        let (stats, gw, gb) = gn_stats(c, st, model, f, src, &s.norm, ch, p)?;
        c.launch(f.gn_apply, blocks(p * ch), 256, 0, kargs!(src, x, stats, gw, gb, n, ci, plain))?;
        point(c, st, model, f, x, q, s.q.0, s.q.1, ch, ch, p)?;
        point(c, st, model, f, x, k, s.k.0, s.k.1, ch, ch, p)?;
        point(c, st, model, f, x, v, s.v.0, s.v.1, ch, ch, p)?;
        for q0 in (0..p).step_by(nq) {
            let n = nq.min(p - q0);
            let at = (q0 * ch * 4) as u64;
            c.gemm(true, false, p, n, ch, 1.0, k, ch, q + at, ch, 0.0, sc, p, vae_prec())?;
            c.launch(f.softmax, (n as u32, 1), 256, 0, kargs!(sc, pi, scale))?;
            c.gemm(false, false, ch, n, p, 1.0, v, ch, sc, p, 0.0, x + at, ch, vae_prec())?;
        }
        point(c, st, model, f, x, dst, s.o.0, s.o.1, ch, ch, p)
    }
}

/// The working memory a band of a convolution takes when the card has room.
const BAND: usize = 1 << 30;

unsafe fn vae_run(
    c: &Ctx, st: &mut SvState, ops: &[SvVaeOp<'_>], model: usize,
    x: &[f32], c0: usize, h0: usize, w0: usize,
) -> Res<(Vec<f32>, usize, usize, usize)> {
    let p = plan::plan(ops, c0, h0, w0)?;
    if x.len() != c0 * h0 * w0 {
        return Err("an input of the wrong size".into());
    }
    st.adopt(c, model)?;
    let f = funcs(st, c)?;
    let (at, oc, oh, ow) = p.out;
    let io = x.len().max(oc * oh * ow) * 4;
    let mut wants = vec![("sv vae a", p.arr[0] * 4), ("sv vae b", p.arr[1] * 4), ("sv vae in", io)];
    if p.attn > 0 {
        wants.extend(["sv vae att", "sv vae q", "sv vae k", "sv vae v"].map(|n| (n, p.attn * 4)));
        wants.push(("sv vae sc", p.attn_px * ATT_ROWS * 4));
    }
    // the weights this half has not brought yet go up between its steps
    let coming = p.weights().into_iter().filter(|(w, conv)| match conv {
        Some((oc, ic)) => !st.convs.contains_key(&(w.as_ptr() as usize, w.len(), *oc, *ic)),
        None => !st.vecs.contains_key(&(w.as_ptr() as usize, w.len())),
    }).map(|(w, _)| plane_bytes(w.len())).sum();
    let cap = st.make_room(c, &wants, (&["sv vae band", "sv vae out", "sv vae raw"], BAND / 4, BAND), Half::Autoencoder, coming)?;
    let arr = [st.buf(c, "sv vae a", p.arr[0] * 4)?, st.buf(c, "sv vae b", p.arr[1] * 4)?];
    let pin = st.buf(c, "sv vae in", io)?;
    let (n0, c0i, hw0) = (x.len() as i64, c0 as i32, (h0 * w0) as i32);
    unsafe {
        cu::memcpy_htod_async(pin, x, c.stream).map_err(derr)?;
        c.launch(f.d2hwc, blocks(x.len()), 256, 0, kargs!(pin, arr[0], n0, c0i, hw0))?;
        for s in &p.steps {
            let (src, dst, px) = (arr[s.src], arr[s.dst], s.h * s.w);
            match &s.work {
                SvWork::Conv(v) => conv(c, st, model, &f, v, s.h, s.w, src, dst, cap)?,
                SvWork::Point { w, b, oc } => point(c, st, model, &f, src, dst, w, b, s.c, *oc, px)?,
                SvWork::Attn(a) => attn(c, st, model, &f, a, s.c, px, src, dst)?,
                SvWork::Add { via: None, .. } => {
                    let n = (px * s.c) as i64;
                    c.launch(f.add, blocks(px * s.c), 256, 0, kargs!(dst, src, n))?;
                }
                SvWork::Add { via: Some((w, b)), sc } => {
                    let most = (cap / (s.c * 4)).clamp(1, px);
                    let t = st.buf(c, "sv vae out", most * s.c * 4)?;
                    for p0 in (0..px).step_by(most) {
                        let m = most.min(px - p0);
                        let n = (m * s.c) as i64;
                        point(c, st, model, &f, src + (p0 * sc * 4) as u64, t, w, b, *sc, s.c, m)?;
                        c.launch(f.add, blocks(m * s.c), 256, 0, kargs!(dst + (p0 * s.c * 4) as u64, t, n))?;
                    }
                }
            }
        }
        let (n, ci, hw) = ((oc * oh * ow) as i64, oc as i32, (oh * ow) as i32);
        c.launch(f.hwc2d, blocks(oc * oh * ow), 256, 0, kargs!(arr[at], pin, n, ci, hw))?;
    }
    let mut out = vec![0f32; oc * oh * ow];
    unsafe { cu::memcpy_dtoh_async(&mut out, pin, c.stream).map_err(derr)? };
    c.sync()?;
    if out.iter().any(|v| !v.is_finite()) {
        return Err("the activation came back with a value that is not finite".into());
    }
    Ok((out, oc, oh, ow))
}

/// A SeedVR2 VAE half on the card. `None`: the caller runs its host path.
pub fn seedvr2_vae(
    ops: &[SvVaeOp<'_>], model: usize, x: &[f32], c: usize, h: usize, w: usize,
) -> Option<(Vec<f32>, usize, usize, usize)> {
    if !enabled() {
        return None;
    }
    let c_ = ctx()?;
    if c_.current().is_err() {
        return None;
    }
    let mut st = c_.st.lock().unwrap();
    match timed(c_, "seedvr2 vae", || unsafe { vae_run(c_, &mut st.h3.sv, ops, model, x, c, h, w) }) {
        Ok(r) => Some(r),
        Err(e) => {
            let _ = c_.sync();
            decline("seedvr2 vae", &e);
            st.h3.sv.clear();
            None
        }
    }
}

/// Whether this backend has a SeedVR2 device path at all.
pub fn seedvr2_available() -> bool {
    enabled() && ctx().is_some()
}

/// Drop the card-side SeedVR2 weights and working buffers.
pub fn seedvr2_release() {
    if let Some(c) = ctx() {
        // the buffers are freed in the context they were made in, which a
        // thread that has not called the card yet does not have
        if c.current().is_err() {
            return;
        }
        if let Ok(mut st) = c.st.lock() {
            let _ = c.sync();
            st.h3.sv.clear();
        }
    }
}
