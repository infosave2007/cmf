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
//! The VAE half keeps its activation NHWC in f32: a 3x3 convolution is nine
//! shifted patch GEMMs (f32, the zero padding in the shift kernel), a
//! downsampler the same at stride 2 with the far zero row and column, a 1x1 a
//! plain GEMM, GroupNorm(32) the statistics and affine kernels, the mid-block
//! attention Q K^T -> softmax -> P V over query chunks, an upsampler the 1x1 to
//! four times the channels, the 2x pixel shuffle and the collapsed 3x3.
//!
//! The host keeps its own path and stays the reference: any refusal here
//! (`false` / `None`) falls back to it. `CMF_SEEDVR2_CUDA=0` keeps the host
//! path.

use super::*;
use crate::gpu::{SvDitJob, SvMat, SvStream, SvVaeOp};
use std::collections::HashMap;

const SV_SRC: &str = include_str!("seedvr2.cu");
/// The norms' epsilon.
const NORM_EPS: f32 = 1e-5;

fn enabled() -> bool {
    std::env::var("CMF_SEEDVR2_CUDA").as_deref() != Ok("0")
}

/// `CMF_GPU_VRAM_MB`: the ceiling on the process's footprint on the card.
fn ceiling() -> Option<u64> {
    std::env::var("CMF_GPU_VRAM_MB").ok().and_then(|v| v.parse::<u64>().ok()).map(|mb| mb << 20)
}

#[derive(Clone, Copy)]
struct SvFuncs {
    norm: cs::CUfunction,
    bias32: cs::CUfunction,
    qkg: cs::CUfunction,
    flash: cs::CUfunction,
    gath: cs::CUfunction,
    gres: cs::CUfunction,
    act: cs::CUfunction,
    softmax: cs::CUfunction,
    d2hwc: cs::CUfunction,
    hwc2d: cs::CUfunction,
    shift: cs::CUfunction,
    bias_rows: cs::CUfunction,
    gn_stats: cs::CUfunction,
    gn_apply: cs::CUfunction,
    pixshuf: cs::CUfunction,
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
        flash: func(m, "sv_flash")?,
        gath: func(m, "sv_gath")?,
        gres: func(m, "sv_gres")?,
        act: func(m, "sv_act")?,
        softmax: func(m, "sv_softmax")?,
        d2hwc: func(m, "sv_d2hwc")?,
        hwc2d: func(m, "sv_hwc2d")?,
        shift: func(m, "sv_shift")?,
        bias_rows: func(m, "sv_bias_rows")?,
        gn_stats: func(m, "sv_gn_stats")?,
        gn_apply: func(m, "sv_gn_apply")?,
        pixshuf: func(m, "sv_pixshuf")?,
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
    mats: HashMap<(u64, usize), Arc<Buf>>,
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
        let b = Buf::direct(bytes.max(64).next_multiple_of(2 << 20))?;
        let p = b.ptr;
        self.bufs.insert(name, b);
        Ok(p)
    }
}

/// A weight matrix's f16 plane on the card (the container's own bytes, one
/// continuous copy), by its key and size.
fn mat_buf(c: &Ctx, st: &mut SvState, model: usize, m: &SvMat<'_>) -> Res<u64> {
    let n = m.rows * m.cols;
    if m.rows == 0 || m.cols == 0 || m.bytes.len() != n * 2 {
        return Err("a weight matrix whose bytes do not match its shape".into());
    }
    st.adopt(c, model)?;
    let key = (m.key, n);
    if let Some(b) = st.mats.get(&key) {
        return Ok(b.ptr);
    }
    let b = Buf::direct(n * 2 + 64)?;
    unsafe { htod(b.ptr, m.bytes)? };
    let p = b.ptr;
    st.bytes += b.bytes as u64;
    st.mats.insert(key, Arc::new(b));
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

/// A 3x3 convolution weight `[oc][ic][9]` rearranged tap-major `[9][oc][ic]` on
/// the card, so each tap of the convolution is one dense GEMM operand.
fn conv_taps(c: &Ctx, st: &mut SvState, model: usize, w: &[f32], oc: usize, ic: usize) -> Res<u64> {
    if w.len() != oc * ic * 9 {
        return Err("a convolution weight of the wrong size".into());
    }
    st.adopt(c, model)?;
    let key = (w.as_ptr() as usize, w.len(), oc, ic);
    if let Some(b) = st.convs.get(&key) {
        return Ok(b.ptr);
    }
    let n = oc * ic;
    let mut t = vec![0f32; 9 * n];
    for o in 0..oc {
        for i in 0..ic {
            let src = (o * ic + i) * 9;
            for tap in 0..9 {
                t[tap * n + o * ic + i] = w[src + tap];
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
    c: &Ctx, st: &mut SvState, f: &SvFuncs, swiglu: bool, model: usize, s: &SvStream<'_>,
    x: u64, xn: u64, xa: u64, h: u64, g: u64, y: u64, mods: u64,
    rows: usize, dim: usize, ff: usize, flags: i32, moff: usize,
) -> Res<()> {
    unsafe {
        norm_k(c, f, x, xn, mods, rows, dim, flags, moff)?;
        let wi = mat_buf(c, st, model, &s.mlp_in)?;
        gemm_h(c, ff, rows, dim, wi, xn, h)?;
        if swiglu {
            let wg = mat_buf(c, st, model, s.mlp_gate.as_ref().ok_or("a SwiGLU stream without its gate")?)?;
            gemm_h(c, ff, rows, dim, wg, xn, g)?;
        }
        let bp = match s.mlp_in_b {
            Some(v) => vec_buf(c, st, model, v)?,
            None => 0u64,
        };
        let (hasb, n, cols, mode) = (if bp != 0 { 1i32 } else { 0i32 }, (rows * ff) as i64, ff as i32, if swiglu { 1i32 } else { 0i32 });
        let grid = ((n as u64).div_ceil(256)).max(1) as u32;
        c.launch(f.act, (grid, 1), 256, 0, kargs!(h, g, bp, xa, n, cols, mode, hasb))?;
        let wo = mat_buf(c, st, model, &s.mlp_out)?;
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
}

/// A table uploaded for the call, kept alive in `keep`.
fn put<T: Copy>(keep: &mut Vec<Buf>, v: &[T]) -> Res<u64> {
    let b = Buf::from_slice(v)?;
    let p = b.ptr;
    keep.push(b);
    Ok(p)
}

unsafe fn dit_run(c: &Ctx, st: &mut SvState, job: &mut SvDitJob<'_>) -> Res<()> {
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
    // The planes not yet on the card (unique keys) and this stack's
    // activations, against the card's room before anything is uploaded.
    let mut keys: HashMap<(u64, usize), u64> = HashMap::new();
    for b in job.blocks.iter() {
        for s in std::iter::once(&b.vid).chain(b.txt.as_ref()) {
            for m in [&s.qkv, &s.out, &s.mlp_in, &s.mlp_out].into_iter().chain(s.mlp_gate.as_ref()) {
                keys.entry((m.key, m.rows * m.cols)).or_insert((m.rows * m.cols * 2) as u64);
            }
        }
    }
    st.adopt(c, model)?;
    let mut need = 0u64;
    for (k, b) in keys.iter() {
        if !st.mats.contains_key(k) {
            need += *b;
        }
    }
    let act: u64 = (n_v as u64 * dim as u64 * 4 + n_t as u64 * dim as u64 * 4)
        + (n_v as u64 * dim as u64 * 2 + n_t as u64 * dim as u64 * 2)
        + (n_v as u64 * ff as u64 * 2 + n_t as u64 * ff as u64 * 2)
        + (n_v as u64 * 3 * dim as u64 * 4 + n_t as u64 * 3 * dim as u64 * 4)
        + cat_max as u64 * 3 * dim as u64 * 4
        + cat_max as u64 * dim as u64 * 4
        + (n_v as u64 * dim as u64 * 4 + n_t as u64 * dim as u64 * 4)
        + (n_v as u64 * ff as u64 * 4 + n_t as u64 * ff as u64 * 4) * (if job.swiglu { 2 } else { 1 });
    let (free, total) = cu::mem_get_info().map_err(derr)?;
    let room = match ceiling() {
        Some(cap) => (cap as i64 - (total - free) as i64).min(free as i64),
        None => free as i64,
    };
    if (need + act + (512 << 20)) as i64 > room {
        return Err(format!(
            "the stack needs {} MB of planes and {} MB of activations, over the card's {} MB room",
            need >> 20,
            act >> 20,
            room.max(0) >> 20
        ));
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
        pdev.push(PlanDev {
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
    let xb = st.buf(c, "sv x", n_v * dim * 4)?;
    let tb = st.buf(c, "sv t", n_t * dim * 4)?;
    let xn_v = st.buf(c, "sv xn_v", n_v * dim * 2)?;
    let xn_t = st.buf(c, "sv xn_t", n_t * dim * 2)?;
    let xa_v = st.buf(c, "sv xa_v", n_v * ff * 2)?;
    let xa_t = st.buf(c, "sv xa_t", n_t * ff * 2)?;
    let qkv_v = st.buf(c, "sv qkv_v", n_v * 3 * dim * 4)?;
    let qkv_t = st.buf(c, "sv qkv_t", n_t * 3 * dim * 4)?;
    let qkv_w = st.buf(c, "sv qkv_w", cat_max * 3 * dim * 4)?;
    let att = st.buf(c, "sv att", cat_max * dim * 4)?;
    let y_v = st.buf(c, "sv y_v", n_v * dim * 4)?;
    let y_t = st.buf(c, "sv y_t", n_t * dim * 4)?;
    let h_v = st.buf(c, "sv h_v", n_v * ff * 4)?;
    let g_v = st.buf(c, "sv g_v", if job.swiglu { n_v * ff * 4 } else { 64 })?;
    let h_t = st.buf(c, "sv h_t", n_t * ff * 4)?;
    let g_t = st.buf(c, "sv g_t", if job.swiglu { n_t * ff * 4 } else { 64 })?;
    unsafe {
        cu::memcpy_htod_async(xb, job.x, c.stream).map_err(derr)?;
        cu::memcpy_htod_async(tb, job.t, c.stream).map_err(derr)?;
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
            let wq = mat_buf(c, st, model, &vid.qkv)?;
            gemm_h(c, 3 * dim, n_v, dim, wq, xn_v, qkv_v)?;
            let bq = match vid.qkv_b {
                Some(v) => vec_buf(c, st, model, v)?,
                None => 0u64,
            };
            bias_k(c, &f, qkv_v, bq, (n_v * 3 * dim) as i64, (3 * dim) as i32, (3 * dim) as i32)?;
            let wqt = mat_buf(c, st, model, &ts.qkv)?;
            gemm_h(c, 3 * dim, n_t, dim, wqt, xn_t, qkv_t)?;
            let bqt = match ts.qkv_b {
                Some(v) => vec_buf(c, st, model, v)?,
                None => 0u64,
            };
            bias_k(c, &f, qkv_t, bqt, (n_t * 3 * dim) as i64, (3 * dim) as i32, (3 * dim) as i32)?;
            let nq = vec_buf(c, st, model, vid.nq)?;
            let nk = vec_buf(c, st, model, vid.nk)?;
            c.launch(f.qkg, (pd.gv_len as u32, heads as u32), 128, 0, kargs!(qkv_v, pd.gv_dst, pd.gv_src, pd.cos, pd.sin, nq, nk, qkv_w, di, pi, 1i32))?;
            let nqt = vec_buf(c, st, model, ts.nq)?;
            let nkt = vec_buf(c, st, model, ts.nk)?;
            c.launch(f.qkg, (pd.gt_len as u32, heads as u32), 128, 0, kargs!(qkv_t, pd.gt_dst, pd.gt_src, pd.tcos, pd.tsin, nqt, nkt, qkv_w, di, pi, pd.trope))?;
            if pd.max_tiles > 0x3fff_ffff || heads > 65535 || pd.nwin > 65535 {
                return Err("a window grid over the dispatch limit".into());
            }
            c.launch_3d(f.flash, (pd.max_tiles as u32, heads as u32, pd.nwin as u32), 256, 0, kargs!(qkv_w, pd.cu, att, di, scale, nwi))?;
            let nv = n_v as i32;
            let nt = n_t as i32;
            let gv = (((n_v * dim) as u64).div_ceil(256)).max(1) as u32;
            let gt = (((n_t * dim) as u64).div_ceil(256)).max(1) as u32;
            c.launch(f.gath, (gv, 1), 256, 0, kargs!(att, pd.av_src, pd.cu, pd.vl, xn_v, nv, nv, di, 0i32, nwi, iv))?;
            c.launch(f.gath, (gt, 1), 256, 0, kargs!(att, 0u64, pd.cu, pd.vl, xn_t, nt, nt, di, 1i32, nwi, iv))?;
            // ── the output projections and the gated residuals
            let wo = mat_buf(c, st, model, &vid.out)?;
            gemm_h(c, dim, n_v, dim, wo, xn_v, y_v)?;
            let wot = mat_buf(c, st, model, &ts.out)?;
            gemm_h(c, dim, n_t, dim, wot, xn_t, y_t)?;
            let obv = vec_buf(c, st, model, vid.out_b)?;
            let obt = vec_buf(c, st, model, ts.out_b)?;
            gres_k(c, &f, xb, y_v, mods, obv, n_v, dim, 1, 1, vo + 2 * dim, 0)?;
            gres_k(c, &f, tb, y_t, mods, obt, n_t, dim, if skip { 0 } else { 1 }, 1, to + 2 * dim, 0)?;
            // ── the MLPs
            mlp_stream(c, st, &f, job.swiglu, model, vid, xb, xn_v, xa_v, h_v, g_v, y_v, mods, n_v, dim, ff, 2, vo + 3 * dim)?;
            if skip {
                gres_k(c, &f, tb, 0u64, mods, 0u64, n_t, dim, 0, 0, 0, 1)?;
            } else {
                mlp_stream(c, st, &f, job.swiglu, model, ts, tb, xn_t, xa_t, h_t, g_t, y_t, mods, n_t, dim, ff, 2, to + 3 * dim)?;
            }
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
    match unsafe { dit_run(c, &mut st.h3.sv, job) } {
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

/// A 1x1 convolution over `n` pixels: the f32 GEMM plus its bias.
#[allow(clippy::too_many_arguments)]
unsafe fn point(
    c: &Ctx, st: &mut SvState, model: usize, f: &SvFuncs, act: u64, out: u64,
    w: &[f32], b: &[f32], ic: usize, oc: usize, n: usize,
) -> Res<()> {
    if w.len() != oc * ic || b.len() != oc {
        return Err("a 1x1 convolution of the wrong size".into());
    }
    let wp = vec_buf(c, st, model, w)?;
    let bp = vec_buf(c, st, model, b)?;
    let total = (n * oc) as i64;
    let grid = ((total as u64).div_ceil(256)).max(1) as u32;
    let oci = oc as i32;
    unsafe {
        c.gemm(true, false, oc, n, ic, 1.0, wp, ic, act, ic, 0.0, out, oc, Gemm::F32)?;
        c.launch(f.bias_rows, (grid, 1), 256, 0, kargs!(out, bp, total, oci))
    }
}

/// GroupNorm(32) affine (and SiLU when `silu`) in place over the NHWC
/// activation.
#[allow(clippy::too_many_arguments)]
unsafe fn gn_op(
    c: &Ctx, st: &mut SvState, model: usize, f: &SvFuncs, act: u64, stats: u64,
    w: &[f32], b: &[f32], ch: usize, h: usize, w_: usize, silu: bool,
) -> Res<()> {
    let wp = vec_buf(c, st, model, w)?;
    let bp = vec_buf(c, st, model, b)?;
    let (ci, hwi, si) = (ch as i32, (h * w_) as i32, silu as i32);
    let total = (ch * h * w_) as i64;
    let grid = ((total as u64).div_ceil(256)).max(1) as u32;
    unsafe {
        c.launch(f.gn_stats, (32, 1), 256, 0, kargs!(act, stats, ci, hwi))?;
        c.launch(f.gn_apply, (grid, 1), 256, 0, kargs!(act, stats, wp, bp, total, ci, si))
    }
}

/// A 3x3 convolution: nine shifted patch GEMMs into the NHWC output, then the
/// bias. `stride` 1 with `pad1` 1 is the zero-padded convolution; stride 2
/// with `pad1` 0 is the downsampler (its zero row and column on the far side).
#[allow(clippy::too_many_arguments)]
unsafe fn conv_op(
    c: &Ctx, st: &mut SvState, model: usize, f: &SvFuncs, act: u64, out: u64,
    w: &[f32], b: &[f32], ic: usize, oc: usize, h: usize, w_: usize,
    stride: i32, pad1: i32, oh: usize, ow: usize,
) -> Res<()> {
    if w.len() != oc * ic * 9 || b.len() != oc {
        return Err("a 3x3 convolution of the wrong size".into());
    }
    let wp = conv_taps(c, st, model, w, oc, ic)?;
    let bp = vec_buf(c, st, model, b)?;
    let pixels = oh * ow;
    if pixels == 0 {
        return Err("a convolution with no output".into());
    }
    let max_rows = ((16usize << 20) / (ic * 4)).max(1);
    let tile = st.buf(c, "sv vae tile", max_rows.min(pixels) * ic * 4)?;
    let (hi, wi, ici, owi) = (h as i32, w_ as i32, ic as i32, ow as i32);
    unsafe {
        for r0 in (0..pixels).step_by(max_rows) {
            let rows = max_rows.min(pixels - r0);
            let total = (rows * ic) as i64;
            let grid = ((total as u64).div_ceil(256)).max(1) as u32;
            let r0i = r0 as i32;
            for tap in 0..9usize {
                let (dy, dx) = ((tap / 3) as i32, (tap % 3) as i32);
                c.launch(f.shift, (grid, 1), 256, 0, kargs!(act, tile, hi, wi, ici, owi, r0i, stride, pad1, dy, dx, total))?;
                c.gemm(
                    true,
                    false,
                    oc,
                    rows,
                    ic,
                    1.0,
                    wp + (tap * oc * ic * 4) as u64,
                    ic,
                    tile,
                    ic,
                    if tap == 0 { 0.0 } else { 1.0 },
                    out + (r0 * oc * 4) as u64,
                    oc,
                    Gemm::F32,
                )?;
            }
        }
        let total = (pixels * oc) as i64;
        let grid = ((total as u64).div_ceil(256)).max(1) as u32;
        let oci = oc as i32;
        c.launch(f.bias_rows, (grid, 1), 256, 0, kargs!(out, bp, total, oci))
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn vae_run(
    c: &Ctx, st: &mut SvState, ops: &[SvVaeOp<'_>], model: usize,
    x: &[f32], c0: usize, h0: usize, w0: usize,
) -> Res<(Vec<f32>, usize, usize, usize)> {
    if ops.is_empty() || x.is_empty() || c0 == 0 || h0 == 0 || w0 == 0 || x.len() != c0 * h0 * w0 {
        return Err("no stages, or an input of the wrong size".into());
    }
    st.adopt(c, model)?;
    let f = funcs(st, c)?;
    // The geometry and the largest activation over the chain.
    let (mut ch, mut hh, mut ww) = (c0, h0, w0);
    let mut act_max = x.len();
    let mut attn_max = 0usize;
    let mut saved_c = 0usize;
    for op in ops.iter() {
        match op {
            SvVaeOp::Conv { w, b, ic, oc } => {
                if *ic != ch || *oc == 0 || w.len() != oc * ic * 9 || b.len() != *oc {
                    return Err(format!("a convolution takes {ic} channels, the activation has {ch}"));
                }
                ch = *oc;
            }
            SvVaeOp::Down { w, b, ic, oc } => {
                if *ic != ch || *oc == 0 || w.len() != oc * ic * 9 || b.len() != *oc {
                    return Err(format!("a downsampler takes {ic} channels, the activation has {ch}"));
                }
                if hh < 3 || ww < 3 {
                    return Err("a downsampler on a frame that small".into());
                }
                hh = (hh + 1 - 3) / 2 + 1;
                ww = (ww + 1 - 3) / 2 + 1;
                ch = *oc;
            }
            SvVaeOp::Point { w, b, ic, oc } => {
                if *ic != ch || *oc == 0 || w.len() != oc * ic || b.len() != *oc {
                    return Err(format!("a 1x1 convolution takes {ic} channels, the activation has {ch}"));
                }
                ch = *oc;
            }
            SvVaeOp::Gn { w, b, c: gc, .. } => {
                if *gc != ch || w.len() != ch || b.len() != ch || ch % 32 != 0 {
                    return Err("a GroupNorm of the wrong shape".into());
                }
            }
            SvVaeOp::Save => {
                saved_c = ch;
            }
            SvVaeOp::Add { via } => {
                if let Some((w, b)) = via {
                    if saved_c == 0 || w.len() != ch * saved_c || b.len() != ch {
                        return Err("a shortcut convolution of the wrong shape".into());
                    }
                } else if saved_c != ch {
                    return Err("an add of two streams of different widths".into());
                }
            }
            SvVaeOp::Attn { gn_w, gn_b, q, k, v, o, c: ac } => {
                let cc = *ac;
                if cc != ch || cc == 0 || gn_w.len() != cc || gn_b.len() != cc {
                    return Err("an attention of the wrong width".into());
                }
                for (w, b) in [q, k, v, o] {
                    if w.len() != cc * cc || b.len() != cc {
                        return Err("an attention projection of the wrong shape".into());
                    }
                }
                attn_max = attn_max.max(hh * ww * cc);
            }
            SvVaeOp::Upsample { w, b, c: uc } => {
                let cc = *uc;
                if cc != ch || cc == 0 || w.len() != 4 * cc * cc || b.len() != 4 * cc {
                    return Err("an upsampler of the wrong shape".into());
                }
                hh *= 2;
                ww *= 2;
            }
        }
        act_max = act_max.max(ch * hh * ww);
    }
    let (free, total) = cu::mem_get_info().map_err(derr)?;
    let room = match ceiling() {
        Some(cap) => (cap as i64 - (total - free) as i64).min(free as i64),
        None => free as i64,
    };
    let need = (act_max * 4 * 3 + (16 << 20) + attn_max * 4 * 8 + (64 << 20)) as i64;
    if need > room {
        return Err(format!("the VAE chain needs {} MB, the card has {} MB", need >> 20, room.max(0) >> 20));
    }
    let l = act_max * 4;
    let cur0 = st.buf(c, "sv vae a", l)?;
    let oth0 = st.buf(c, "sv vae b", l)?;
    let psave = st.buf(c, "sv vae save", l)?;
    let stats = st.buf(c, "sv vae stats", 32 * 8)?;
    let pin = st.buf(c, "sv vae in", x.len() * 4)?;
    let mut cur = cur0;
    let mut oth = oth0;
    let (mut ch, mut hh, mut ww) = (c0, h0, w0);
    let mut saved_c = 0usize;
    let n0 = x.len() as i64;
    let c0i = c0 as i32;
    let hw0i = (h0 * w0) as i32;
    let g0 = ((n0 as u64).div_ceil(256)).max(1) as u32;
    unsafe {
        cu::memcpy_htod_async(pin, x, c.stream).map_err(derr)?;
        c.launch(f.d2hwc, (g0, 1), 256, 0, kargs!(pin, cur, n0, c0i, hw0i))?;
    }
    let dbg = std::env::var("CMF_SEEDVR2_VAE_DBG").as_deref() == Ok("1");
    for (oi, op) in ops.iter().enumerate() {
        if dbg {
            eprintln!("sv vae dbg op {oi} c {ch} h {hh} w {ww}");
        }
        match op {
            SvVaeOp::Conv { w, b, ic, oc } => {
                unsafe { conv_op(c, st, model, &f, cur, oth, w, b, *ic, *oc, hh, ww, 1, 1, hh, ww)? };
                std::mem::swap(&mut cur, &mut oth);
                ch = *oc;
            }
            SvVaeOp::Down { w, b, ic, oc } => {
                let oh = (hh + 1 - 3) / 2 + 1;
                let ow = (ww + 1 - 3) / 2 + 1;
                unsafe { conv_op(c, st, model, &f, cur, oth, w, b, *ic, *oc, hh, ww, 2, 0, oh, ow)? };
                std::mem::swap(&mut cur, &mut oth);
                ch = *oc;
                hh = oh;
                ww = ow;
            }
            SvVaeOp::Point { w, b, ic, oc } => {
                let n = hh * ww;
                unsafe { point(c, st, model, &f, cur, oth, w, b, *ic, *oc, n)? };
                std::mem::swap(&mut cur, &mut oth);
                ch = *oc;
            }
            SvVaeOp::Gn { w, b, c: gc, silu } => {
                unsafe { gn_op(c, st, model, &f, cur, stats, w, b, *gc, hh, ww, *silu)? };
            }
            SvVaeOp::Save => {
                let bytes = ch * hh * ww * 4;
                unsafe { cu::memcpy_dtod_async(psave, cur, bytes, c.stream).map_err(derr)? };
                saved_c = ch;
            }
            SvVaeOp::Add { via } => {
                let n = (ch * hh * ww) as i64;
                let grid = ((n as u64).div_ceil(256)).max(1) as u32;
                match via {
                    Some((w, b)) => {
                        let p = hh * ww;
                        unsafe {
                            point(c, st, model, &f, psave, oth, w, b, saved_c, ch, p)?;
                            c.launch(f.add, (grid, 1), 256, 0, kargs!(cur, oth, n))?;
                        }
                    }
                    None => unsafe {
                        c.launch(f.add, (grid, 1), 256, 0, kargs!(cur, psave, n))?;
                    },
                }
            }
            SvVaeOp::Attn { gn_w, gn_b, q, k, v, o, c: ac } => {
                let cc = *ac;
                let p = hh * ww;
                unsafe {
                    gn_op(c, st, model, &f, cur, stats, gn_w, gn_b, cc, hh, ww, false)?;
                    let pq = st.buf(c, "sv vae q", p * cc * 4)?;
                    let pk = st.buf(c, "sv vae k", p * cc * 4)?;
                    let pv = st.buf(c, "sv vae v", p * cc * 4)?;
                    let patt = st.buf(c, "sv vae att", p * cc * 4)?;
                    point(c, st, model, &f, cur, pq, q.0, q.1, cc, cc, p)?;
                    point(c, st, model, &f, cur, pk, k.0, k.1, cc, cc, p)?;
                    point(c, st, model, &f, cur, pv, v.0, v.1, cc, cc, p)?;
                    let nq = 512usize.min(p);
                    let sc = st.buf(c, "sv vae sc", nq * p * 4)?;
                    let scale = 1.0f32 / (cc as f32).sqrt();
                    let pi = p as i32;
                    for q0 in (0..p).step_by(nq) {
                        let n = nq.min(p - q0);
                        c.gemm(true, false, p, n, cc, 1.0, pk, cc, pq + (q0 * cc * 4) as u64, cc, 0.0, sc, p, Gemm::F32)?;
                        c.launch(f.softmax, (n as u32, 1), 256, 0, kargs!(sc, pi, scale))?;
                        c.gemm(false, false, cc, n, p, 1.0, pv, cc, sc, p, 0.0, patt + (q0 * cc * 4) as u64, cc, Gemm::F32)?;
                    }
                    point(c, st, model, &f, patt, cur, o.0, o.1, cc, cc, p)?;
                }
            }
            SvVaeOp::Upsample { w, b, c: uc } => {
                let cc = *uc;
                let p = hh * ww;
                let orig_w = ww;
                unsafe {
                    point(c, st, model, &f, cur, oth, w, b, cc, 4 * cc, p)?;
                    let total = (4 * p * cc) as i64;
                    let grid = ((total as u64).div_ceil(256)).max(1) as u32;
                    let wi = orig_w as i32;
                    let ci = cc as i32;
                    c.launch(f.pixshuf, (grid, 1), 256, 0, kargs!(oth, cur, wi, ci, total))?;
                }
                hh *= 2;
                ww *= 2;
            }
        }
        if dbg {
            c.sync()?;
        }
    }
    let n = (ch * hh * ww) as i64;
    let grid = ((n as u64).div_ceil(256)).max(1) as u32;
    let ci = ch as i32;
    let hwi = (hh * ww) as i32;
    unsafe { c.launch(f.hwc2d, (grid, 1), 256, 0, kargs!(cur, oth, n, ci, hwi))? };
    let mut out = vec![0f32; ch * hh * ww];
    unsafe { cu::memcpy_dtoh_async(&mut out, oth, c.stream).map_err(derr)? };
    c.sync()?;
    if out.iter().any(|v| !v.is_finite()) {
        return Err("the activation came back with a value that is not finite".into());
    }
    Ok((out, ch, hh, ww))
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
    match unsafe { vae_run(c_, &mut st.h3.sv, ops, model, x, c, h, w) } {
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
        if let Ok(mut st) = c.st.lock() {
            let _ = c.sync();
            st.h3.sv.clear();
        }
    }
}
