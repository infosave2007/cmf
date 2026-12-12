//! The LFM3-VL vision tower on CUDA (`gpu::lfm3_vis_encode`), the twin of
//! `gpu_metal::lfm_vis`: the patch embedding, every layer and the projector
//! with the activations on the card, one upload of the patches and one
//! readback of the text rows.
//!
//! The products are cuBLAS f32 GEMMs over the weights' f32 planes
//! (`plane_of`: the f16 of the file, widened exactly); TF32 and f16 operands
//! let a few rows of a large picture drift. The norms, the residual add and
//! the SiLU gate are d1's (`ls_*`), the LayerNorm and the bias + GELU `vit`'s;
//! the gated convolution over the patch grid, the q/k norm with a frame's
//! angle table and the attention in tiles of queries are the tower's own.

use super::*;
use crate::gpu::{Lfm3VisArgs, Lfm3VisMixer, SetW};
use std::sync::Mutex;

const LV_SRC: &str = include_str!("lfm_vis.cu");

/// The tower's small tensors, kept per model: each layer's two norms, then its
/// taps `[k·k][channel]` or its q and k norms.
struct Tower {
    uid: u64,
    emb_norm: Buf,
    layers: Vec<[Buf; 4]>,
    ln: [Buf; 2],
    l1_b: Buf,
    l2_b: Buf,
}

#[derive(Clone, Copy)]
struct LvFuncs {
    conv: cs::CUfunction,
    qk: cs::CUfunction,
    attn: cs::CUfunction,
}

struct LvState {
    f: Option<LvFuncs>,
    tower: Option<Tower>,
}

// SAFETY: the functions and allocations are used under the context's state lock.
unsafe impl Send for LvState {}

static STATE: Mutex<LvState> = Mutex::new(LvState { f: None, tower: None });

/// The tower over `patches`; `false` = declined (said once), the host runs it.
pub fn lfm3_vis_encode(a: &Lfm3VisArgs, patches: &[f32], out: &mut [f32]) -> bool {
    let Some(c) = ctx() else { return false };
    if c.current().is_err() {
        return false;
    }
    let mut st = c.st.lock().unwrap();
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    // the tower's planes may grow the plane cache into free memory, as d1's do
    let grow = PLANES_GROW.swap(true, Ordering::Relaxed);
    let r = unsafe { run(c, &mut st, &mut s, a, patches, out) };
    PLANES_GROW.store(grow, Ordering::Relaxed);
    match r {
        Ok(()) => true,
        Err(e) => {
            let _ = c.sync();
            decline("LFM3-VL tower", &e);
            false
        }
    }
}

unsafe fn run(c: &Ctx, st: &mut State, s: &mut LvState, a: &Lfm3VisArgs, patches: &[f32], out: &mut [f32]) -> Res<()> {
    let t0 = std::time::Instant::now();
    let (gt, gh, gw) = a.grid;
    let (l, n) = (gh * gw, gt * gh * gw);
    let (d, hd, inter) = (a.hidden, a.head_dim, a.inter);
    let (qd, kvd) = (a.heads * hd, a.kv_heads * hd);
    let (ph, th) = (a.l1.1, a.l2.1);
    let tokens = n / (a.merge * a.merge);
    if n > 65_535 || hd != 64 || d % 4 != 0 {
        return Err("a tower shape outside the kernels".into());
    }
    let shape = |w: SetW| -> Res<()> {
        let (kind, rows, cols, _) = packed(a.model, w.0)?;
        if kind != crate::gpu::GRAPH_KIND_F16 || (rows, cols) != (w.1, w.2) {
            return Err(format!("tensor {} is not the f16 [{}, {}] the tower reads", w.0, w.1, w.2));
        }
        Ok(())
    };
    // the whole tower checked before anything is queued
    [a.patchifier, a.l1, a.l2].into_iter().try_for_each(shape)?;
    for y in &a.layers {
        match &y.mixer {
            Lfm3VisMixer::Conv { in_proj, out_proj, .. } => [*in_proj, *out_proj].into_iter().try_for_each(shape)?,
            Lfm3VisMixer::Attn { q, k, v, o, .. } => [*q, *k, *v, *o].into_iter().try_for_each(shape)?,
        }
        [y.w1, y.w3, y.w2].into_iter().try_for_each(shape)?;
    }
    let f = st.h3.funcs(c)?;
    let (ln, act) = vit::norm_act(c)?;
    if s.f.is_none() {
        let m = compile(LV_SRC, Vec::new(), c.arch)?;
        s.f = Some(LvFuncs { conv: func(m, "lv_conv")?, qk: func(m, "lv_qk")?, attn: func(m, "lv_attn")? });
    }
    let lv = s.f.expect("set above");
    let uid = a.model.uid();
    if s.tower.as_ref().is_none_or(|t| t.uid != uid || t.layers.len() != a.layers.len()) {
        s.tower = None;
        let up = Buf::from_slice;
        let kk = a.kernel * a.kernel;
        let mut layers = Vec::with_capacity(a.layers.len());
        for y in &a.layers {
            let (first, second) = match &y.mixer {
                Lfm3VisMixer::Conv { taps, .. } => {
                    let turned: Vec<f32> = (0..kk * d).map(|i| taps[(i % d) * kk + i / d]).collect();
                    (up(&turned)?, up(&[0.0f32; 4])?)
                }
                Lfm3VisMixer::Attn { q_norm, k_norm, .. } => (up(q_norm)?, up(k_norm)?),
            };
            layers.push([up(y.op_norm)?, up(y.ffn_norm)?, first, second]);
        }
        s.tower = Some(Tower {
            uid,
            emb_norm: up(a.emb_norm)?,
            layers,
            ln: [up(a.ln_w)?, up(a.ln_b)?],
            l1_b: up(a.l1_b)?,
            l2_b: up(a.l2_b)?,
        });
    }
    let t = s.tower.as_ref().expect("set above");
    let pix = st.h3.buf(c, "lv pix", patches.len() * 4)?;
    let x = st.h3.buf(c, "lv x", n * d * 4)?;
    let xn = st.h3.buf(c, "lv xn", n * d * 4)?;
    let dl = st.h3.buf(c, "lv d", n * d * 4)?;
    let wide = st.h3.buf(c, "lv wide", n * (3 * d).max(inter).max(qd) * 4)?;
    let ub = st.h3.buf(c, "lv u", n * inter.max(kvd) * 4)?;
    let vb = st.h3.buf(c, "lv v", n * kvd * 4)?;
    let mb = st.h3.buf(c, "lv m", n * d.max(qd).max(inter) * 4)?;
    let csb = st.h3.buf(c, "lv cos", a.cos.len() * 4)?;
    let snb = st.h3.buf(c, "lv sin", a.sin.len() * 4)?;
    let p1 = st.h3.buf(c, "lv p1", tokens * ph * 4)?;
    let p2 = st.h3.buf(c, "lv p2", tokens * th * 4)?;
    unsafe {
        cu::memcpy_htod_async(pix, patches, c.stream).map_err(derr)?;
        cu::memcpy_htod_async(csb, a.cos, c.stream).map_err(derr)?;
        cu::memcpy_htod_async(snb, a.sin, c.stream).map_err(derr)?;
    }
    let rows = (n as u32, 1u32);
    let lanes = |total: usize| (total.div_ceil(256) as u32, 1u32);
    let (n_i, d_i, hd_i, l_i, zero) = (n as i32, d as i32, hd as i32, l as i32, 0i32);
    let (nh_i, nkv_i, eps) = (a.heads as i32, a.kv_heads as i32, a.norm_eps);
    let (gh_i, gw_i, m_i, k_i) = (gh as i32, gw as i32, a.merge as i32, a.kernel as i32);
    let scale = (hd as f32).powf(-0.5);
    let cells = (n * inter) as u64;
    unsafe {
        let mm = |st: &mut State, w: SetW, x: u64, y: u64, k: usize| ls_mm(c, st, a.model, w, x, y, k, Gemm::F32);
        let rms = |x: u64, w: &Buf, y: u64| c.launch(f.ls_rms, rows, 256, 0, kargs!(x, w.ptr, y, d_i, zero, eps));
        let add = || {
            let none = 0u64;
            c.launch(f.ls_norm_add, rows, 256, 0, kargs!(x, dl, none, d_i, zero, eps, zero))
        };
        mm(st, a.patchifier, pix, dl, n)?;
        rms(dl, &t.emb_norm, x)?;
        for (y, b) in a.layers.iter().zip(&t.layers) {
            rms(x, &b[0], xn)?;
            match &y.mixer {
                Lfm3VisMixer::Conv { in_proj, out_proj, .. } => {
                    mm(st, *in_proj, xn, wide, n)?;
                    c.launch(lv.conv, lanes(n * d), 256, 0, kargs!(wide, b[2].ptr, mb, n_i, d_i, gh_i, gw_i, m_i, k_i))?;
                    mm(st, *out_proj, mb, dl, n)?;
                }
                Lfm3VisMixer::Attn { q, k, v, o, .. } => {
                    mm(st, *q, xn, wide, n)?;
                    mm(st, *k, xn, ub, n)?;
                    mm(st, *v, xn, vb, n)?;
                    for (buf, norm, heads) in [(wide, &b[2], nh_i), (ub, &b[3], nkv_i)] {
                        c.launch(lv.qk, (heads as u32, n as u32), 32, 0, kargs!(buf, norm.ptr, csb, snb, heads, hd_i, l_i, eps))?;
                    }
                    let grid = (l.div_ceil(32) as u32, a.heads as u32, gt as u32);
                    c.launch_3d(lv.attn, grid, 128, 0, kargs!(wide, ub, vb, mb, l_i, nh_i, nkv_i, scale))?;
                    mm(st, *o, mb, dl, n)?;
                }
            }
            add()?;
            rms(x, &b[1], xn)?;
            mm(st, y.w1, xn, wide, n)?;
            mm(st, y.w3, xn, ub, n)?;
            c.launch(f.ls_silu_mul, lanes(n * inter), 256, 0, kargs!(wide, ub, mb, cells))?;
            mm(st, y.w2, mb, dl, n)?;
            add()?;
        }
        let ln_eps = a.ln_eps;
        c.launch(ln, rows, 256, 0, kargs!(x, t.ln[0].ptr, t.ln[1].ptr, xn, n_i, d_i, ln_eps))?;
        for (w, src, dst, bias, gelu) in [(a.l1, xn, p1, &t.l1_b, 1i32), (a.l2, p1, p2, &t.l2_b, 0)] {
            mm(st, w, src, dst, tokens)?;
            let (total, cols) = ((tokens * w.1) as u64, w.1 as i32);
            c.launch(act, lanes(tokens * w.1), 256, 0, kargs!(dst, bias.ptr, total, cols, gelu))?;
        }
        cu::memcpy_dtoh_async(out, p2, c.stream).map_err(derr)?;
    }
    c.sync()?;
    if a.prof {
        eprintln!("lfm3-vl cuda: {n} patches, {} layers: {:.1} ms", a.layers.len(), t0.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}
