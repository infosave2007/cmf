//! Resident FP16 Tensor-Core Pixtral ViT (`mistral_large5` vision sidecar) on CUDA.
//!
//! Holds all F16 projection weights and F32 RMSNorm vectors on the CUDA card with the
//! most free VRAM (`>= weights + scratch + 512 MiB`), keeping the residual stream in F32
//! while running cuBLAS FP16 GEMMs and strided-batched head attention end-to-end on card.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use super::{
    bl, card_free, compile, cs, cu, ctx_at, derr, device_list, func, htod, Buf, CardGuard, Ctx, Gemm, Res,
};
use crate::gpu::{NcVitArgs, NcVitRawArgs};

const SRC: &str = include_str!("nemochonk_vit.cu");
const MARGIN_BYTES: usize = 512 << 20;
/// Memory the attention's scores may take at once: a large picture goes some heads, or some rows of one, at a time.
#[cfg(not(test))]
const SCORE_BYTES: usize = 512 << 20;
/// Six rows of one head for the 16 patches of `synthetic_pixtral_tower_cuda_resident_parity`.
#[cfg(test)]
const SCORE_BYTES: usize = 6 * 6 * 16;

/// Heads and rows of `n` patches whose scores (f32) and shares (f16) are held at once.
fn score_parts(n: usize, heads: usize) -> (usize, usize) {
    let heads_at_once = (SCORE_BYTES / (6 * n * n).max(1)).clamp(1, heads.max(1));
    let rows = if heads_at_once > 1 { n } else { (SCORE_BYTES / (6 * n).max(1)).clamp(1, n.max(1)) };
    (heads_at_once, rows)
}

struct VitFuncs {
    _module: cs::CUmodule,
    f32_to_f16: cs::CUfunction,
    rmsnorm_f32: cs::CUfunction,
    rmsnorm_to_f16: cs::CUfunction,
    rope2d_pack_f16: cs::CUfunction,
    softmax_f16: cs::CUfunction,
    unpack_f16: cs::CUfunction,
    swiglu_f16: cs::CUfunction,
    unfold_f16: cs::CUfunction,
    gelu_f16: cs::CUfunction,
}

// SAFETY: loaded CUmodule and CUfunction handles belong to `Ctx` for process lifetime.
unsafe impl Send for VitFuncs {}
unsafe impl Sync for VitFuncs {}

fn funcs_for(c: &'static Ctx) -> Res<Arc<VitFuncs>> {
    static MODS: OnceLock<Mutex<HashMap<i32, Arc<VitFuncs>>>> = OnceLock::new();
    let map = MODS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(f) = map.lock().unwrap().get(&c.ordinal).cloned() {
        return Ok(f);
    }
    let m = compile(SRC, Vec::new(), c.arch)?;
    let vf = Arc::new(VitFuncs {
        _module: m,
        f32_to_f16: func(m, "nc_vit_f32_to_f16")?,
        rmsnorm_f32: func(m, "nc_vit_rmsnorm_f32")?,
        rmsnorm_to_f16: func(m, "nc_vit_rmsnorm_to_f16")?,
        rope2d_pack_f16: func(m, "nc_vit_rope2d_pack_f16")?,
        softmax_f16: func(m, "nc_vit_softmax_f16")?,
        unpack_f16: func(m, "nc_vit_unpack_f16")?,
        swiglu_f16: func(m, "nc_vit_swiglu_f16")?,
        unfold_f16: func(m, "nc_vit_unfold_f16")?,
        gelu_f16: func(m, "nc_vit_gelu_f16")?,
    });
    let mut g = map.lock().unwrap();
    Ok(g.entry(c.ordinal).or_insert_with(|| vf.clone()).clone())
}

struct DevLayer {
    attn_norm: Buf,
    ffn_norm: Buf,
    wq: Buf,
    wk: Buf,
    wv: Buf,
    wo: Buf,
    w1: Buf,
    w2: Buf,
    w3: Buf,
}

#[derive(Default)]
struct Scratch {
    upload_f32: Option<Buf>,
    patches_f16: Option<Buf>,
    x_a: Option<Buf>,
    x_b: Option<Buf>,
    xn_f16: Option<Buf>,
    q_f16: Option<Buf>,
    k_f16: Option<Buf>,
    v_f16: Option<Buf>,
    qh_f16: Option<Buf>,
    kh_f16: Option<Buf>,
    vh_f16: Option<Buf>,
    scores_f32: Option<Buf>,
    probs_f16: Option<Buf>,
    oh_f16: Option<Buf>,
    attn_f16: Option<Buf>,
    g1_f16: Option<Buf>,
    g3_f16: Option<Buf>,
    cos_f32: Option<Buf>,
    sin_f32: Option<Buf>,
    unfolded_f16: Option<Buf>,
    merged_f16: Option<Buf>,
    hid_f16: Option<Buf>,
    out_f32: Option<Buf>,
}

fn ensure_buf(slot: &mut Option<Buf>, bytes: usize) -> Res<u64> {
    let need = bytes.max(64);
    if slot.as_ref().is_none_or(|b| b.bytes < need) {
        *slot = None;
        *slot = Some(Buf::direct(need)?);
    }
    Ok(slot.as_ref().unwrap().ptr)
}

struct ResidentVit {
    c: &'static Ctx,
    fx: Arc<VitFuncs>,
    hidden: usize,
    out_hidden: usize,
    heads: usize,
    head_dim: usize,
    inter: usize,
    patch_in: usize,
    merge: usize,
    eps: f32,
    gelu_tanh: bool,
    patch_conv: Buf,
    ln_pre: Buf,
    layers: Vec<DevLayer>,
    pre_mm_norm: Option<Buf>,
    merging_layer: Buf,
    adapter_in: Buf,
    adapter_out: Buf,
    scratch: Mutex<Scratch>,
}

fn cache() -> &'static Mutex<HashMap<u64, Arc<ResidentVit>>> {
    static CACHE: OnceLock<Mutex<HashMap<u64, Arc<ResidentVit>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

unsafe fn f16_mat(c: &Ctx, fx: &VitFuncs, stage: &mut Option<Buf>, data: &[f32]) -> Res<Buf> {
    let src_bytes = data.len() * 4;
    let src = ensure_buf(stage, src_bytes)?;
    if !data.is_empty() {
        unsafe { htod(src, data)? };
    }
    let dst = Buf::direct((data.len() * 2).max(64))?;
    let n = data.len();
    if n > 0 {
        unsafe {
            c.launch(
                fx.f32_to_f16,
                (n.div_ceil(256) as u32, 1),
                256,
                0,
                kargs!(src, dst.ptr, n),
            )?;
        }
        // the next matrix goes through the same stage: not before this one is read out of it
        c.sync()?;
    }
    Ok(dst)
}

pub(super) unsafe fn gemm_f16(
    c: &Ctx,
    ta: bool,
    tb: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: u64,
    lda: usize,
    b: u64,
    ldb: usize,
    beta: f32,
    cptr: u64,
    ldc: usize,
    c_f32: bool,
) -> Res<()> {
    if c_f32 {
        return unsafe { c.gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, cptr, ldc, Gemm::Half) };
    }
    let op = |t| if t { bl::cublasOperation_t::CUBLAS_OP_T } else { bl::cublasOperation_t::CUBLAS_OP_N };
    let st = unsafe {
        bl::cublasGemmEx(
            c.blas,
            op(ta),
            op(tb),
            m as i32,
            n as i32,
            k as i32,
            std::ptr::from_ref(&alpha).cast(),
            a as *const c_void,
            bl::cudaDataType::CUDA_R_16F,
            lda as i32,
            b as *const c_void,
            bl::cudaDataType::CUDA_R_16F,
            ldb as i32,
            std::ptr::from_ref(&beta).cast(),
            cptr as *mut c_void,
            bl::cudaDataType::CUDA_R_16F,
            ldc as i32,
            bl::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            bl::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    };
    if st as u32 != 0 {
        return Err(format!("cuBLAS f16 gemm {m}x{n}x{k}: {st:?}"));
    }
    Ok(())
}

unsafe fn gemm_batched_f16(
    c: &Ctx,
    ta: bool,
    tb: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: u64,
    lda: usize,
    stride_a: usize,
    b: u64,
    ldb: usize,
    stride_b: usize,
    cptr: u64,
    ldc: usize,
    stride_c: usize,
    count: usize,
    c_f32: bool,
) -> Res<()> {
    let op = |t| if t { bl::cublasOperation_t::CUBLAS_OP_T } else { bl::cublasOperation_t::CUBLAS_OP_N };
    let beta = 0.0f32;
    let c_ty = if c_f32 { bl::cudaDataType::CUDA_R_32F } else { bl::cudaDataType::CUDA_R_16F };
    let st = unsafe {
        bl::cublasGemmStridedBatchedEx(
            c.blas,
            op(ta),
            op(tb),
            m as i32,
            n as i32,
            k as i32,
            std::ptr::from_ref(&alpha).cast(),
            a as *const c_void,
            bl::cudaDataType::CUDA_R_16F,
            lda as i32,
            stride_a as i64,
            b as *const c_void,
            bl::cudaDataType::CUDA_R_16F,
            ldb as i32,
            stride_b as i64,
            std::ptr::from_ref(&beta).cast(),
            cptr as *mut c_void,
            c_ty,
            ldc as i32,
            stride_c as i64,
            count as i32,
            bl::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            bl::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    };
    if st as u32 != 0 {
        return Err(format!("cuBLAS f16 batched gemm {count}x{m}x{n}x{k}: {st:?}"));
    }
    Ok(())
}

unsafe fn upload_f16_bytes(raw: &[u8]) -> Res<Buf> {
    let dst = Buf::direct(raw.len() + 64)?;
    if !raw.is_empty() {
        unsafe { htod(dst.ptr, raw)? };
    }
    Ok(dst)
}

fn pick_best_card(need: usize) -> Res<&'static Ctx> {
    let list = device_list();
    let mut best: Option<(&'static Ctx, usize)> = None;
    for &ord in &list {
        let Ok(rc) = ctx_at(ord) else { continue };
        let free = {
            let _on = CardGuard::enter(rc);
            card_free()
        };
        // Break ties toward later cards so GPU 0 retains maximum room for LLM dense trunk.
        if free >= need && best.as_ref().is_none_or(|&(_, b)| free >= b) {
            best = Some((rc, free));
        }
    }
    best.map(|(c, _)| c)
        .ok_or_else(|| format!("nemochonk ViT needs {:.2} GiB free VRAM", need as f64 / 1e9))
}

impl ResidentVit {
    fn weights_bytes(a: &NcVitArgs<'_>) -> usize {
        let mut f16_elems = a.patch_conv.len()
            + a.merging_layer.len()
            + a.adapter_in.len()
            + a.adapter_out.len();
        let mut f32_elems = a.ln_pre.len() + a.pre_mm_norm.map_or(0, |s| s.len());
        for blk in &a.blocks {
            f32_elems += blk.attn_norm.len() + blk.ffn_norm.len();
            f16_elems += blk.wq.len()
                + blk.wk.len()
                + blk.wv.len()
                + blk.wo.len()
                + blk.w1.len()
                + blk.w2.len()
                + blk.w3.len();
        }
        f16_elems * 2 + f32_elems * 4
    }

    fn raw_weights_bytes(a: &NcVitRawArgs<'_>) -> usize {
        let mut f16_bytes = a.patch_conv_f16.len()
            + a.merging_layer_f16.len()
            + a.adapter_in_f16.len()
            + a.adapter_out_f16.len();
        let mut f32_elems = a.ln_pre.len() + a.pre_mm_norm.map_or(0, |s| s.len());
        for blk in &a.blocks {
            f32_elems += blk.attn_norm.len() + blk.ffn_norm.len();
            f16_bytes += blk.wq_f16.len()
                + blk.wk_f16.len()
                + blk.wv_f16.len()
                + blk.wo_f16.len()
                + blk.w1_f16.len()
                + blk.w2_f16.len()
                + blk.w3_f16.len();
        }
        f16_bytes + f32_elems * 4
    }

    fn load_f16(a: &NcVitRawArgs<'_>) -> Res<Self> {
        let need = Self::raw_weights_bytes(a) + MARGIN_BYTES;
        let c = pick_best_card(need)?;
        let _on = CardGuard::enter(c);
        let fx = funcs_for(c)?;

        let patch_conv = unsafe { upload_f16_bytes(a.patch_conv_f16)? };
        let ln_pre = Buf::from_slice(a.ln_pre)?;
        let mut layers = Vec::with_capacity(a.blocks.len());
        for blk in &a.blocks {
            layers.push(DevLayer {
                attn_norm: Buf::from_slice(blk.attn_norm)?,
                ffn_norm: Buf::from_slice(blk.ffn_norm)?,
                wq: unsafe { upload_f16_bytes(blk.wq_f16)? },
                wk: unsafe { upload_f16_bytes(blk.wk_f16)? },
                wv: unsafe { upload_f16_bytes(blk.wv_f16)? },
                wo: unsafe { upload_f16_bytes(blk.wo_f16)? },
                w1: unsafe { upload_f16_bytes(blk.w1_f16)? },
                w2: unsafe { upload_f16_bytes(blk.w2_f16)? },
                w3: unsafe { upload_f16_bytes(blk.w3_f16)? },
            });
        }
        let pre_mm_norm = match a.pre_mm_norm {
            Some(v) => Some(Buf::from_slice(v)?),
            None => None,
        };
        let merging_layer = unsafe { upload_f16_bytes(a.merging_layer_f16)? };
        let adapter_in = unsafe { upload_f16_bytes(a.adapter_in_f16)? };
        let adapter_out = unsafe { upload_f16_bytes(a.adapter_out_f16)? };
        c.sync()?;

        Ok(Self {
            c,
            fx,
            hidden: a.hidden,
            out_hidden: a.out_hidden,
            heads: a.heads,
            head_dim: a.head_dim,
            inter: a.inter,
            patch_in: a.patch_in,
            merge: a.merge,
            eps: a.eps as f32,
            gelu_tanh: a.gelu_tanh,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_norm,
            merging_layer,
            adapter_in,
            adapter_out,
            scratch: Mutex::new(Scratch::default()),
        })
    }

    fn load(a: &NcVitArgs<'_>) -> Res<Self> {
        let need = Self::weights_bytes(a) + MARGIN_BYTES;
        let c = pick_best_card(need)?;
        let _on = CardGuard::enter(c);
        let fx = funcs_for(c)?;

        let mut stage: Option<Buf> = None;
        let patch_conv = unsafe { f16_mat(c, &fx, &mut stage, a.patch_conv)? };
        let ln_pre = Buf::from_slice(a.ln_pre)?;
        let mut layers = Vec::with_capacity(a.blocks.len());
        for blk in &a.blocks {
            layers.push(DevLayer {
                attn_norm: Buf::from_slice(blk.attn_norm)?,
                ffn_norm: Buf::from_slice(blk.ffn_norm)?,
                wq: unsafe { f16_mat(c, &fx, &mut stage, blk.wq)? },
                wk: unsafe { f16_mat(c, &fx, &mut stage, blk.wk)? },
                wv: unsafe { f16_mat(c, &fx, &mut stage, blk.wv)? },
                wo: unsafe { f16_mat(c, &fx, &mut stage, blk.wo)? },
                w1: unsafe { f16_mat(c, &fx, &mut stage, blk.w1)? },
                w2: unsafe { f16_mat(c, &fx, &mut stage, blk.w2)? },
                w3: unsafe { f16_mat(c, &fx, &mut stage, blk.w3)? },
            });
        }
        let pre_mm_norm = match a.pre_mm_norm {
            Some(v) => Some(Buf::from_slice(v)?),
            None => None,
        };
        let merging_layer = unsafe { f16_mat(c, &fx, &mut stage, a.merging_layer)? };
        let adapter_in = unsafe { f16_mat(c, &fx, &mut stage, a.adapter_in)? };
        let adapter_out = unsafe { f16_mat(c, &fx, &mut stage, a.adapter_out)? };
        c.sync()?;
        drop(stage);

        let patch_in = a.patch_conv.len() / a.hidden.max(1);
        Ok(Self {
            c,
            fx,
            hidden: a.hidden,
            out_hidden: a.out_hidden,
            heads: a.heads,
            head_dim: a.head_dim,
            inter: a.inter,
            patch_in,
            merge: a.merge,
            eps: a.eps as f32,
            gelu_tanh: a.gelu_tanh,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_norm,
            merging_layer,
            adapter_in,
            adapter_out,
            scratch: Mutex::new(Scratch::default()),
        })
    }

    /// Bytes a picture of `n` patches takes beside the buffers that are there.
    fn lacks(&self, n: usize) -> usize {
        let (d, inner, half, mm) = (self.hidden, self.heads * self.head_dim, self.head_dim / 2, self.merge * self.merge);
        let (heads, rows) = score_parts(n, self.heads);
        let a_patch = 6 * self.patch_in + 10 * d + 16 * inner + 4 * self.inter + 8 * half + 2 * d + (2 * d + 6 * self.out_hidden) / mm.max(1);
        let need = n * a_patch + 6 * heads * rows * n;
        let sc = self.scratch.lock().unwrap();
        let held: usize = [
            &sc.upload_f32, &sc.patches_f16, &sc.x_a, &sc.x_b, &sc.xn_f16, &sc.q_f16, &sc.k_f16, &sc.v_f16, &sc.qh_f16, &sc.kh_f16,
            &sc.vh_f16, &sc.scores_f32, &sc.probs_f16, &sc.oh_f16, &sc.attn_f16, &sc.g1_f16, &sc.g3_f16, &sc.cos_f32, &sc.sin_f32,
            &sc.unfolded_f16, &sc.merged_f16, &sc.hid_f16, &sc.out_f32,
        ]
        .iter()
        .map(|b| b.as_ref().map_or(0, |b| b.bytes))
        .sum();
        // allocations go by pages of 2 MB
        if need > held { need - held + (64 << 20) } else { 0 }
    }

    fn run(&self, patches: &[f32], cos: &[f32], sin: &[f32], h_p: usize, w_p: usize) -> Res<Vec<f32>> {
        let n = h_p * w_p;
        let m = self.merge;
        let h_m = h_p / m;
        let w_m = w_p / m;
        let n_merged = h_m * w_m;
        let d = self.hidden;
        let nh = self.heads;
        let hd = self.head_dim;
        let inner = nh * hd;
        let half = hd / 2;
        let merge_in = d * m * m;
        if n == 0 || n_merged == 0 || patches.len() != n * self.patch_in || cos.len() < n * half || sin.len() < n * half {
            return Err("invalid ViT dimensions".into());
        }

        let _on = CardGuard::enter(self.c);
        let mut sc = self.scratch.lock().unwrap();
        let up_ptr = ensure_buf(&mut sc.upload_f32, patches.len() * 4)?;
        let patches_f16 = ensure_buf(&mut sc.patches_f16, patches.len() * 2)?;
        let x_a = ensure_buf(&mut sc.x_a, n * d * 4)?;
        let x_b = ensure_buf(&mut sc.x_b, n * d * 4)?;
        let xn_f16 = ensure_buf(&mut sc.xn_f16, n * d * 2)?;
        let q_f16 = ensure_buf(&mut sc.q_f16, n * inner * 2)?;
        let k_f16 = ensure_buf(&mut sc.k_f16, n * inner * 2)?;
        let v_f16 = ensure_buf(&mut sc.v_f16, n * inner * 2)?;
        let qh_f16 = ensure_buf(&mut sc.qh_f16, nh * n * hd * 2)?;
        let kh_f16 = ensure_buf(&mut sc.kh_f16, nh * n * hd * 2)?;
        let vh_f16 = ensure_buf(&mut sc.vh_f16, nh * n * hd * 2)?;
        let (heads, rows) = score_parts(n, nh);
        let scores_f32 = ensure_buf(&mut sc.scores_f32, heads * rows * n * 4)?;
        let probs_f16 = ensure_buf(&mut sc.probs_f16, heads * rows * n * 2)?;
        let oh_f16 = ensure_buf(&mut sc.oh_f16, nh * n * hd * 2)?;
        let attn_f16 = ensure_buf(&mut sc.attn_f16, n * inner * 2)?;
        let g1_f16 = ensure_buf(&mut sc.g1_f16, n * self.inter * 2)?;
        let g3_f16 = ensure_buf(&mut sc.g3_f16, n * self.inter * 2)?;
        let cos_f32 = ensure_buf(&mut sc.cos_f32, n * half * 4)?;
        let sin_f32 = ensure_buf(&mut sc.sin_f32, n * half * 4)?;
        let unfolded_f16 = ensure_buf(&mut sc.unfolded_f16, n_merged * merge_in * 2)?;
        let merged_f16 = ensure_buf(&mut sc.merged_f16, n_merged * d * 2)?;
        let hid_f16 = ensure_buf(&mut sc.hid_f16, n_merged * self.out_hidden * 2)?;
        let out_f32 = ensure_buf(&mut sc.out_f32, n_merged * self.out_hidden * 4)?;

        let c = self.c;
        let fx = &self.fx;
        unsafe {
            cu::memcpy_htod_async(up_ptr, patches, c.stream).map_err(derr)?;
            cu::memcpy_htod_async(cos_f32, &cos[..n * half], c.stream).map_err(derr)?;
            cu::memcpy_htod_async(sin_f32, &sin[..n * half], c.stream).map_err(derr)?;
            let np = patches.len();
            c.launch(fx.f32_to_f16, (np.div_ceil(256) as u32, 1), 256, 0, kargs!(up_ptr, patches_f16, np))?;

            let (n_i, d_i, nh_i, hd_i) = (n as i32, d as i32, nh as i32, hd as i32);
            let eps = self.eps;

            // patch_conv [d, patch_in] @ patches^T -> x_b [n, d] F32, then ln_pre -> x_a [n, d] F32
            gemm_f16(c, true, false, d, n, self.patch_in, 1.0, self.patch_conv.ptr, self.patch_in, patches_f16, self.patch_in, 0.0, x_b, d, true)?;
            c.launch(fx.rmsnorm_f32, (n as u32, 1), 256, 0, kargs!(x_b, self.ln_pre.ptr, eps, x_a, n_i, d_i))?;

            let scale = (hd as f32).sqrt().recip();
            let n_inter = n * self.inter;

            for blk in &self.layers {
                c.launch(fx.rmsnorm_to_f16, (n as u32, 1), 256, 0, kargs!(x_a, blk.attn_norm.ptr, eps, xn_f16, n_i, d_i))?;
                gemm_f16(c, true, false, inner, n, d, 1.0, blk.wq.ptr, d, xn_f16, d, 0.0, q_f16, inner, false)?;
                gemm_f16(c, true, false, inner, n, d, 1.0, blk.wk.ptr, d, xn_f16, d, 0.0, k_f16, inner, false)?;
                gemm_f16(c, true, false, inner, n, d, 1.0, blk.wv.ptr, d, xn_f16, d, 0.0, v_f16, inner, false)?;

                c.launch(fx.rope2d_pack_f16, (n as u32, nh as u32), 128, 0, kargs!(q_f16, k_f16, v_f16, cos_f32, sin_f32, qh_f16, kh_f16, vh_f16, n_i, nh_i, hd_i))?;
                for h in (0..nh).step_by(heads) {
                    let count = heads.min(nh - h);
                    for r in (0..n).step_by(rows) {
                        let nr = rows.min(n - r);
                        let (head, row) = ((h * n * hd * 2) as u64, (r * hd * 2) as u64);
                        gemm_batched_f16(c, true, false, n, nr, hd, scale, kh_f16 + head, hd, n * hd, qh_f16 + head + row, hd, n * hd, scores_f32, n, nr * n, count, true)?;
                        let att_rows = (count * nr) as i32;
                        c.launch(fx.softmax_f16, (att_rows as u32, 1), 256, 0, kargs!(scores_f32, probs_f16, att_rows, n_i))?;
                        gemm_batched_f16(c, false, false, hd, nr, n, 1.0, vh_f16 + head, hd, n * hd, probs_f16, n, nr * n, oh_f16 + head + row, hd, n * hd, count, false)?;
                    }
                }
                c.launch(fx.unpack_f16, (n as u32, nh as u32), 128, 0, kargs!(oh_f16, attn_f16, n_i, nh_i, hd_i))?;
                gemm_f16(c, true, false, d, n, inner, 1.0, blk.wo.ptr, inner, attn_f16, inner, 1.0, x_a, d, true)?;

                c.launch(fx.rmsnorm_to_f16, (n as u32, 1), 256, 0, kargs!(x_a, blk.ffn_norm.ptr, eps, xn_f16, n_i, d_i))?;
                gemm_f16(c, true, false, self.inter, n, d, 1.0, blk.w1.ptr, d, xn_f16, d, 0.0, g1_f16, self.inter, false)?;
                gemm_f16(c, true, false, self.inter, n, d, 1.0, blk.w3.ptr, d, xn_f16, d, 0.0, g3_f16, self.inter, false)?;
                c.launch(fx.swiglu_f16, (n_inter.div_ceil(256) as u32, 1), 256, 0, kargs!(g1_f16, g3_f16, n_inter))?;
                gemm_f16(c, true, false, d, n, self.inter, 1.0, blk.w2.ptr, self.inter, g1_f16, self.inter, 1.0, x_a, d, true)?;
            }

            let x_pre = if let Some(ref pre) = self.pre_mm_norm {
                c.launch(fx.rmsnorm_f32, (n as u32, 1), 256, 0, kargs!(x_a, pre.ptr, eps, x_b, n_i, d_i))?;
                x_b
            } else {
                x_a
            };

            let (hm_i, wm_i, wp_i, m_i) = (h_m as i32, w_m as i32, w_p as i32, m as i32);
            c.launch(fx.unfold_f16, (n_merged as u32, 1), 256, 0, kargs!(x_pre, unfolded_f16, hm_i, wm_i, wp_i, m_i, d_i))?;
            gemm_f16(c, true, false, d, n_merged, merge_in, 1.0, self.merging_layer.ptr, merge_in, unfolded_f16, merge_in, 0.0, merged_f16, d, false)?;
            gemm_f16(c, true, false, self.out_hidden, n_merged, d, 1.0, self.adapter_in.ptr, d, merged_f16, d, 0.0, hid_f16, self.out_hidden, false)?;
            let hid_elems = n_merged * self.out_hidden;
            let tanh_i = i32::from(self.gelu_tanh);
            c.launch(fx.gelu_f16, (hid_elems.div_ceil(256) as u32, 1), 256, 0, kargs!(hid_f16, hid_elems, tanh_i))?;
            gemm_f16(c, true, false, self.out_hidden, n_merged, self.out_hidden, 1.0, self.adapter_out.ptr, self.out_hidden, hid_f16, self.out_hidden, 0.0, out_f32, self.out_hidden, true)?;

            let mut out = vec![0.0f32; hid_elems];
            cu::memcpy_dtoh_async(&mut out, out_f32, c.stream).map_err(derr)?;
            c.sync()?;
            Ok(out)
        }
    }
}

pub(crate) fn preload(a: &NcVitRawArgs<'_>) -> bool {
    if a.key == 0 || a.blocks.is_empty() || a.head_dim % 2 != 0 {
        return false;
    }
    if cache().lock().unwrap().contains_key(&a.key) {
        return true;
    }
    let loaded = match ResidentVit::load_f16(a) {
        Ok(v) => Arc::new(v),
        Err(e) => {
            tracing::warn!("nemochonk ViT direct F16 CUDA preload declined ({e}); falling back");
            return false;
        }
    };
    cache().lock().unwrap().entry(a.key).or_insert(loaded);
    true
}

pub(crate) fn run_key(
    key: u64,
    patches: &[f32],
    cos: &[f32],
    sin: &[f32],
    h_p: usize,
    w_p: usize,
) -> Option<Vec<f32>> {
    if key == 0 {
        return None;
    }
    let vit = cache().lock().unwrap().get(&key).cloned()?;
    match vit.run(patches, cos, sin, h_p, w_p) {
        Ok(out) => Some(out),
        Err(e) => {
            tracing::warn!("nemochonk ViT resident CUDA failed ({e}); falling back");
            None
        }
    }
}

pub(crate) fn forward(a: &NcVitArgs<'_>) -> Option<Vec<f32>> {
    if a.key == 0 || a.blocks.is_empty() || a.head_dim % 2 != 0 {
        return None;
    }
    let vit = {
        let map = cache().lock().unwrap();
        map.get(&a.key).cloned()
    };
    let vit = match vit {
        Some(v) => v,
        None => {
            let loaded = match ResidentVit::load(a) {
                Ok(v) => Arc::new(v),
                Err(e) => {
                    tracing::warn!("nemochonk ViT resident CUDA declined ({e}); falling back");
                    return None;
                }
            };
            let mut map = cache().lock().unwrap();
            map.entry(a.key).or_insert_with(|| loaded.clone()).clone()
        }
    };
    match vit.run(a.patches, a.cos, a.sin, a.h_p, a.w_p) {
        Ok(out) => Some(out),
        Err(e) => {
            tracing::warn!("nemochonk ViT resident CUDA failed ({e}); falling back");
            None
        }
    }
}

/// What a picture of `n` patches needs free, and on which card (`None`: any): the tower's `weights` if they are not there yet,
/// else its buffers.
pub(crate) fn lacks(key: u64, weights: usize, n: usize) -> (usize, Option<i32>) {
    match cache().lock().unwrap().get(&key).cloned() {
        Some(vit) => (vit.lacks(n), Some(vit.c.ordinal)),
        None => (weights + MARGIN_BYTES, None),
    }
}

#[allow(dead_code)]
pub(crate) fn release(key: u64) {
    cache().lock().unwrap().remove(&key);
}
