//! DeepSeek-V4.1 vision tower encoder on CUDA (`gpu::dsv41_vit_encode`):
//! keeps patch embeddings, 32 pre-norm ViT blocks (2-D RoPE + tiled FlashAttention
//! + chunked SwiGLU), padded `ratio × ratio` unfold, and the 2-layer GELU aligner
//! on the card using BF16 (`cc >= 8`) / F16 (`cc == 7`) Tensor Core GEMMs.
//! Streams weights layer-by-layer via ping-pong pinned staging on constrained
//! cards (<= 24 GB) with ~150-200 MB peak VRAM and 0 MB retained after the pass.

use super::*;
use std::sync::Mutex;

const SRC: &str = include_str!("dsv41_vit.cu");

#[derive(Clone, Copy)]
struct Fx {
    to16: cs::CUfunction,
    rms16: cs::CUfunction,
    rms_f32: cs::CUfunction,
    split_rope: cs::CUfunction,
    softmax: cs::CUfunction,
    flash_tc: cs::CUfunction,
    flash_16: cs::CUfunction,
    add: cs::CUfunction,
    bias_f32: cs::CUfunction,
    swiglu: cs::CUfunction,
    unfold: cs::CUfunction,
    gelu: cs::CUfunction,
}

struct DevLin {
    w: Buf,
    b: Option<Buf>,
}

struct DevBlock {
    norm1: Buf,
    wqkv: DevLin,
    wo: DevLin,
    norm2: Buf,
    w1: DevLin,
    w2: DevLin,
}

struct DevTower {
    key: u64,
    bf16: bool,
    patch: DevLin,
    blocks: Vec<DevBlock>,
    norm: Buf,
    al1: DevLin,
    al2: DevLin,
}

#[derive(Default)]
struct State {
    fx: Option<Fx>,
    tower: Option<DevTower>,
}

// SAFETY: accessed only under `c.st` + `STATE` mutex with `c.current()` held.
unsafe impl Send for State {}

static STATE: Mutex<State> = Mutex::new(State { fx: None, tower: None });

struct PinnedBuf {
    ptr: *mut u8,
    bytes: usize,
}

impl PinnedBuf {
    fn new(bytes: usize) -> Res<Self> {
        let bytes = bytes.max(256);
        let p = unsafe { cu::malloc_host(bytes, 0) }.map_err(|e| format!("dsv41 vit pinned alloc {bytes}: {e:?}"))?;
        Ok(Self { ptr: p.cast::<u8>(), bytes })
    }

    fn slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: exclusively owned by `&mut self` for `self.bytes`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated by `cu::malloc_host` above.
            let _ = unsafe { cu::free_host(self.ptr.cast()) };
        }
    }
}

struct StreamCopy {
    stream: cs::CUstream,
    ev_up: [cs::CUevent; 2],
    ev_done: [cs::CUevent; 2],
}

impl StreamCopy {
    fn new() -> Res<Self> {
        let stream = cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?;
        let ev = || cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr);
        let ev_up = [ev()?, ev()?];
        let ev_done = [ev()?, ev()?];
        Ok(Self { stream, ev_up, ev_done })
    }
}

impl Drop for StreamCopy {
    fn drop(&mut self) {
        unsafe {
            let _ = cu::ctx::synchronize();
            let _ = cu::stream::synchronize(self.stream);
            let _ = cu::stream::destroy(self.stream);
            for e in self.ev_up.into_iter().chain(self.ev_done) {
                let _ = cu::event::destroy(e);
            }
        }
    }
}

fn funcs(c: &Ctx, s: &mut State) -> Res<Fx> {
    if let Some(fx) = s.fx {
        return Ok(fx);
    }
    let m = compile(SRC, Vec::new(), c.arch)?;
    let fx = Fx {
        to16: func(m, "d4v_f32_to_16")?,
        rms16: func(m, "d4v_rms_16")?,
        rms_f32: func(m, "d4v_rms_f32")?,
        split_rope: func(m, "d4v_split_rope_16")?,
        softmax: func(m, "d4v_softmax_16")?,
        flash_tc: func(m, "d4v_flash_attn_tc")?,
        flash_16: func(m, "d4v_flash_attn_16")?,
        add: func(m, "d4v_add")?,
        bias_f32: func(m, "d4v_bias_f32")?,
        swiglu: func(m, "d4v_swiglu_16")?,
        unfold: func(m, "d4v_unfold_16")?,
        gelu: func(m, "d4v_gelu_16")?,
    };
    s.fx = Some(fx);
    Ok(fx)
}

fn blocks(total: usize) -> (u32, u32) {
    (total.div_ceil(256).max(1) as u32, 1)
}

fn rows_grid(rows: usize) -> (u32, u32) {
    (rows.clamp(1, 65_535) as u32, rows.div_ceil(65_535).max(1) as u32)
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    if u & 0x7fff_ffff > 0x7f80_0000 {
        ((u >> 16) | 0x40) as u16
    } else {
        ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
    }
}

fn pack_16_into(src: &[f32], dst: &mut [u16], bf16: bool) {
    assert_eq!(src.len(), dst.len());
    let run = |s: &[f32], d: &mut [u16]| {
        if bf16 {
            for (&v, o) in s.iter().zip(d.iter_mut()) {
                *o = f32_to_bf16_bits(v);
            }
        } else {
            for (&v, o) in s.iter().zip(d.iter_mut()) {
                *o = cortiq_core::quant::f32_to_f16(v);
            }
        }
    };
    if src.len() < 65_536 {
        run(src, dst);
        return;
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
    let chunk = src.len().div_ceil(threads).next_multiple_of(256);
    std::thread::scope(|sc| {
        for (s, d) in src.chunks(chunk).zip(dst.chunks_mut(chunk)) {
            sc.spawn(move || run(s, d));
        }
    });
}

fn pack_16(src: &[f32], bf16: bool) -> Vec<u16> {
    let mut dst = vec![0u16; src.len()];
    pack_16_into(src, &mut dst, bf16);
    dst
}

fn up_lin(l: &crate::gpu::Dsv41VitLinear<'_>, bf16: bool) -> Res<DevLin> {
    let w16 = pack_16(l.w.as_ref(), bf16);
    let w = Buf::from_slice(&w16)?;
    let b = l.b.map(Buf::from_slice).transpose()?;
    Ok(DevLin { w, b })
}

fn bptr(b: &Option<Buf>) -> u64 {
    b.as_ref().map_or(0, |x| x.ptr)
}

fn tower_weight_bytes(w: &crate::gpu::Dsv41VitWeights<'_>) -> usize {
    let lin = |l: &crate::gpu::Dsv41VitLinear<'_>| l.w.len() * 2 + l.b.map_or(0, |b| b.len() * 4);
    let blk = |b: &crate::gpu::Dsv41VitBlock<'_>| b.norm1.len() * 4 + lin(&b.wqkv) + lin(&b.wo) + b.norm2.len() * 4 + lin(&b.w1) + lin(&b.w2);
    lin(&w.patch_embed) + w.blocks.iter().map(blk).sum::<usize>() + w.norm.len() * 4 + lin(&w.aligner_w1) + lin(&w.aligner_w2)
}

struct BlockSlots {
    total: usize,
    norm1: (usize, usize),
    wqkv_w: (usize, usize),
    wqkv_b: Option<(usize, usize)>,
    wo_w: (usize, usize),
    wo_b: Option<(usize, usize)>,
    norm2: (usize, usize),
    w1_w: (usize, usize),
    w1_b: Option<(usize, usize)>,
    w2_w: (usize, usize),
    w2_b: Option<(usize, usize)>,
}

impl BlockSlots {
    fn from_block(b: &crate::gpu::Dsv41VitBlock<'_>) -> Self {
        let mut at = 0usize;
        let mut alloc = |bytes: usize| -> (usize, usize) {
            let off = at;
            at = (at + bytes).next_multiple_of(256);
            (off, bytes)
        };
        let norm1 = alloc(b.norm1.len() * 4);
        let wqkv_w = alloc(b.wqkv.w.len() * 2);
        let wqkv_b = b.wqkv.b.map(|v| alloc(v.len() * 4));
        let wo_w = alloc(b.wo.w.len() * 2);
        let wo_b = b.wo.b.map(|v| alloc(v.len() * 4));
        let norm2 = alloc(b.norm2.len() * 4);
        let w1_w = alloc(b.w1.w.len() * 2);
        let w1_b = b.w1.b.map(|v| alloc(v.len() * 4));
        let w2_w = alloc(b.w2.w.len() * 2);
        let w2_b = b.w2.b.map(|v| alloc(v.len() * 4));
        Self { total: at, norm1, wqkv_w, wqkv_b, wo_w, wo_b, norm2, w1_w, w1_b, w2_w, w2_b }
    }

    fn pack_into(&self, b: &crate::gpu::Dsv41VitBlock<'_>, dst: &mut [u8], bf16: bool) {
        let put_f32 = |dst: &mut [u8], (off, bytes): (usize, usize), src: &[f32]| {
            // SAFETY: `src.len() * 4 == bytes` and `dst[off..off + bytes]` is in bounds.
            let raw = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), bytes) };
            dst[off..off + bytes].copy_from_slice(raw);
        };
        let put_w16 = |dst: &mut [u8], (off, bytes): (usize, usize), src: &[f32]| {
            // SAFETY: `off` is 256-aligned so `dst[off..].as_mut_ptr()` is 2-aligned.
            let u16_dst = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().add(off).cast::<u16>(), bytes / 2) };
            pack_16_into(src, u16_dst, bf16);
        };
        put_f32(dst, self.norm1, b.norm1);
        put_w16(dst, self.wqkv_w, b.wqkv.w.as_ref());
        if let (Some(slot), Some(bias)) = (self.wqkv_b, b.wqkv.b) {
            put_f32(dst, slot, bias);
        }
        put_w16(dst, self.wo_w, b.wo.w.as_ref());
        if let (Some(slot), Some(bias)) = (self.wo_b, b.wo.b) {
            put_f32(dst, slot, bias);
        }
        put_f32(dst, self.norm2, b.norm2);
        put_w16(dst, self.w1_w, b.w1.w.as_ref());
        if let (Some(slot), Some(bias)) = (self.w1_b, b.w1.b) {
            put_f32(dst, slot, bias);
        }
        put_w16(dst, self.w2_w, b.w2.w.as_ref());
        if let (Some(slot), Some(bias)) = (self.w2_b, b.w2.b) {
            put_f32(dst, slot, bias);
        }
    }

    fn dev_block(&self, base: u64) -> DevBlock {
        let view = |(off, bytes): (usize, usize)| Buf { ptr: base + off as u64, bytes, owned: false, slab: None };
        DevBlock {
            norm1: view(self.norm1),
            wqkv: DevLin { w: view(self.wqkv_w), b: self.wqkv_b.map(view) },
            wo: DevLin { w: view(self.wo_w), b: self.wo_b.map(view) },
            norm2: view(self.norm2),
            w1: DevLin { w: view(self.w1_w), b: self.w1_b.map(view) },
            w2: DevLin { w: view(self.w2_w), b: self.w2_b.map(view) },
        }
    }
}

/// Whether the tower for `key` is already cached on the CUDA device.
pub fn dsv41_vit_cached(key: u64) -> bool {
    if std::env::var("CMF_DSV41_VIT_CUDA").as_deref() == Ok("0") || std::env::var("CMF_DSV41_VIT_STREAM").as_deref() == Ok("1") {
        return false;
    }
    let Some(c) = ctx() else { return false };
    if c.current().is_err() {
        return false;
    }
    let bf16 = cc_major() >= 8;
    STATE.lock().unwrap().tower.as_ref().is_some_and(|t| t.key == key && t.bf16 == bf16)
}

/// Encode a DeepSeek-V4.1 image on CUDA (`out`: `[out_h * out_w, text_dim]`).
/// `false` declines cleanly so the host path handles it (`CMF_DSV41_VIT_CUDA=0` forces decline).
pub fn dsv41_vit_encode(a: &crate::gpu::Dsv41VitArgs<'_>, out: &mut [f32]) -> bool {
    if std::env::var("CMF_DSV41_VIT_CUDA").as_deref() == Ok("0") {
        return false;
    }
    let Some(c) = ctx() else { return false };
    if c.current().is_err() {
        return false;
    }
    let _st = c.st.lock().unwrap();
    let mut s = STATE.lock().unwrap();
    match unsafe { run(c, &mut s, a, out) } {
        Ok(()) => true,
        Err(e) => {
            let _ = c.sync();
            decline("dsv41 vit encode", &e);
            false
        }
    }
}

/// Release any resident DeepSeek-V4.1 vision tower weights when `c.st` is already held.
pub(super) fn release_locked(c: &Ctx) {
    let _ = c.sync();
    STATE.lock().unwrap().tower = None;
}

/// Release any resident DeepSeek-V4.1 vision tower weights (`gpu::vision_release`).
pub(super) fn release() {
    let Some(c) = ctx() else { return };
    if c.current().is_err() {
        return;
    }
    let _st = c.st.lock().unwrap();
    release_locked(c);
}

unsafe fn mm16(c: &Ctx, gemm: Gemm, w: &Buf, x16: u64, y: u64, k: usize, m: usize, rows: usize) -> Res<()> {
    unsafe { c.gemm(true, false, m, rows, k, 1.0, w.ptr, k, x16, k, 0.0, y, m, gemm) }
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_block(
    c: &Ctx,
    fx: Fx,
    gemm: Gemm,
    bf16: bool,
    bf_i: i32,
    n: usize,
    mlp_chunk: usize,
    d: usize,
    nh: usize,
    hd: usize,
    inter: usize,
    eps: f32,
    scale: f32,
    cs_ptr: u64,
    sn_ptr: u64,
    xb: &Buf,
    x16: &Buf,
    wide: &Buf,
    q16: &Buf,
    k16: &Buf,
    v16: &Buf,
    fallback: Option<(&Buf, &Buf)>,
    tmp: &Buf,
    act16: &Buf,
    blk: &DevBlock,
) -> Res<()> {
    let (n_i, d_i, nh_i, hd_i, inter_i) = (n as i32, d as i32, nh as i32, hd as i32, inter as i32);
    let tot_d = (n * d) as u64;
    unsafe {
        c.launch(fx.rms16, rows_grid(n), 256, 0, kargs!(xb.ptr, blk.norm1.ptr, x16.ptr, n_i, d_i, eps, bf_i))?;
        mm16(c, gemm, &blk.wqkv.w, x16.ptr, wide.ptr, d, 3 * d, n)?;
        let qkv_bias = bptr(&blk.wqkv.b);
        c.launch(fx.split_rope, blocks(nh * n * hd), 256, 0, kargs!(wide.ptr, qkv_bias, cs_ptr, sn_ptr, q16.ptr, k16.ptr, v16.ptr, n_i, nh_i, hd_i, bf_i))?;
        if let Some((sc, p16)) = fallback {
            let plane = (n * hd * 2) as u64;
            for h in 0..nh {
                let (qh, kh, vh) = (q16.ptr + h as u64 * plane, k16.ptr + h as u64 * plane, v16.ptr + h as u64 * plane);
                c.gemm(true, false, n, n, hd, scale, kh, hd, qh, hd, 0.0, sc.ptr, n, gemm)?;
                c.launch(fx.softmax, rows_grid(n), 256, 0, kargs!(sc.ptr, p16.ptr, n_i, bf_i))?;
                c.gemm(false, false, hd, n, n, 1.0, vh, hd, p16.ptr, n, 0.0, tmp.ptr + (h * hd * 4) as u64, nh * hd, gemm)?;
            }
        } else if bf16 && hd == 64 && cc_major() >= 8 {
            c.launch_3d(
                fx.flash_tc,
                (n.div_ceil(64).max(1) as u32, nh as u32, 1),
                128,
                0,
                kargs!(q16.ptr, k16.ptr, v16.ptr, tmp.ptr, n_i, nh_i, scale),
            )?;
        } else {
            let smem = 64 * hd * 2;
            c.launch_3d(
                fx.flash_16,
                (n.div_ceil(8).max(1) as u32, nh as u32, 1),
                256,
                smem,
                kargs!(q16.ptr, k16.ptr, v16.ptr, tmp.ptr, n_i, nh_i, hd_i, scale, bf_i),
            )?;
        }
        c.launch(fx.to16, blocks(n * d), 256, 0, kargs!(tmp.ptr, x16.ptr, tot_d, bf_i))?;
        mm16(c, gemm, &blk.wo.w, x16.ptr, tmp.ptr, d, d, n)?;
        let wo_bias = bptr(&blk.wo.b);
        c.launch(fx.add, blocks(n * d), 256, 0, kargs!(xb.ptr, tmp.ptr, wo_bias, tot_d, d_i))?;

        let w1_bias = bptr(&blk.w1.b);
        let w2_bias = bptr(&blk.w2.b);
        for r0 in (0..n).step_by(mlp_chunk) {
            let m = (n - r0).min(mlp_chunk);
            let m_i = m as i32;
            let row_off_f32 = (r0 * d * 4) as u64;
            let xb_off = xb.ptr + row_off_f32;
            let tmp_off = tmp.ptr + row_off_f32;
            let x16_off = x16.ptr + (r0 * d * 2) as u64;
            c.launch(fx.rms16, rows_grid(m), 256, 0, kargs!(xb_off, blk.norm2.ptr, x16_off, m_i, d_i, eps, bf_i))?;
            mm16(c, gemm, &blk.w1.w, x16_off, wide.ptr, d, 2 * inter, m)?;
            c.launch(fx.swiglu, blocks(m * inter), 256, 0, kargs!(wide.ptr, w1_bias, act16.ptr, m_i, inter_i, bf_i))?;
            mm16(c, gemm, &blk.w2.w, act16.ptr, tmp_off, inter, d, m)?;
            c.launch(fx.add, blocks(m * d), 256, 0, kargs!(xb_off, tmp_off, w2_bias, (m * d) as u64, d_i))?;
        }
    }
    Ok(())
}

unsafe fn run(c: &Ctx, s: &mut State, a: &crate::gpu::Dsv41VitArgs<'_>, out: &mut [f32]) -> Res<()> {
    let n = a.n_vit_h * a.n_vit_w;
    let (d, nh, hd, inter, ratio, td) = (a.d, a.heads, a.head_dim, a.inter, a.ratio, a.text_dim);
    let out_h = a.n_vit_h.div_ceil(ratio);
    let out_w = a.n_vit_w.div_ceil(ratio);
    let out_rows = out_h * out_w;
    let al_in = d * ratio * ratio;
    let patch_in = if a.d > 0 { a.patches.len() / n.max(1) } else { 0 };
    if n == 0 || out_rows == 0 || nh * hd != d || a.cos.len() != n * (hd / 2) || a.sin.len() != n * (hd / 2) || out.len() != out_rows * td || patch_in == 0 || a.patches.len() != n * patch_in {
        return Err("dsv41 vit shape outside the CUDA kernels".into());
    }

    let fx = funcs(c, s)?;
    let bf16 = cc_major() >= 8;
    let gemm = if bf16 { Gemm::Bf16 } else { Gemm::Half };
    let bf_i = i32::from(bf16);

    let force_stream = std::env::var("CMF_DSV41_VIT_STREAM").as_deref() == Ok("1");
    let keep_cached = !force_stream && s.tower.as_ref().is_some_and(|t| t.key == a.key && t.bf16 == bf16);
    let resident = if keep_cached {
        true
    } else {
        let Some(w) = a.weights.as_ref() else {
            return Err("dsv41 vit cache missed without weights".into());
        };
        let wbytes = tower_weight_bytes(w);
        let allow_keep = card_total() > (24 << 30) || std::env::var("CMF_DSV41_VIT_KEEP").as_deref() == Ok("1");
        if !force_stream && allow_keep && card_free() >= wbytes + (2 << 30) {
            s.tower = None;
            let blocks_dev = w
                .blocks
                .iter()
                .map(|b| {
                    Ok(DevBlock {
                        norm1: Buf::from_slice(b.norm1)?,
                        wqkv: up_lin(&b.wqkv, bf16)?,
                        wo: up_lin(&b.wo, bf16)?,
                        norm2: Buf::from_slice(b.norm2)?,
                        w1: up_lin(&b.w1, bf16)?,
                        w2: up_lin(&b.w2, bf16)?,
                    })
                })
                .collect::<Res<Vec<_>>>()?;
            s.tower = Some(DevTower {
                key: a.key,
                bf16,
                patch: up_lin(&w.patch_embed, bf16)?,
                blocks: blocks_dev,
                norm: Buf::from_slice(w.norm)?,
                al1: up_lin(&w.aligner_w1, bf16)?,
                al2: up_lin(&w.aligner_w2, bf16)?,
            });
            true
        } else {
            s.tower = None;
            false
        }
    };

    let t0 = std::time::Instant::now();
    let flash_on = std::env::var("CMF_DSV41_VIT_FLASH").as_deref() != Ok("0") && hd <= 128;
    let mlp_chunk = n.min(2048);

    let patch_f32 = Buf::from_slice(a.patches)?;
    let patch_16 = Buf::new(n * patch_in * 2)?;
    let xb = Buf::new(n * d * 4)?;
    let x16 = Buf::new(n * d * 2)?;

    let scale = (hd as f32).powf(-0.5);
    let (d_i, td_i) = (d as i32, td as i32);

    // 1. Patch embedding
    unsafe {
        c.launch(fx.to16, blocks(n * patch_in), 256, 0, kargs!(patch_f32.ptr, patch_16.ptr, (n * patch_in) as u64, bf_i))?;
        if resident {
            let t = s.tower.as_ref().expect("resident");
            mm16(c, gemm, &t.patch.w, patch_16.ptr, xb.ptr, patch_in, d, n)?;
            let pb = bptr(&t.patch.b);
            c.launch(fx.bias_f32, blocks(n * d), 256, 0, kargs!(xb.ptr, pb, (n * d) as u64, d_i))?;
        } else {
            let w = a.weights.as_ref().expect("weights");
            let p = up_lin(&w.patch_embed, bf16)?;
            mm16(c, gemm, &p.w, patch_16.ptr, xb.ptr, patch_in, d, n)?;
            let pb = bptr(&p.b);
            c.launch(fx.bias_f32, blocks(n * d), 256, 0, kargs!(xb.ptr, pb, (n * d) as u64, d_i))?;
        }
    }
    drop(patch_f32);
    drop(patch_16);

    let wide = Buf::new((n * 3 * d).max(mlp_chunk * 2 * inter) * 4)?;
    let (q16, k16, v16) = (Buf::new(n * d * 2)?, Buf::new(n * d * 2)?, Buf::new(n * d * 2)?);
    let fallback_bufs = if flash_on { None } else { Some((Buf::new(n * n * 4)?, Buf::new(n * n * 2)?)) };
    let tmp = Buf::new(n * d * 4)?;
    let act16 = Buf::new(mlp_chunk * inter * 2)?;
    let (cs, sn) = (Buf::from_slice(a.cos)?, Buf::from_slice(a.sin)?);

    // 2. ViT blocks
    let n_blocks = if resident {
        let t = s.tower.as_ref().expect("resident");
        let fb = fallback_bufs.as_ref().map(|(a, b)| (a, b));
        for blk in &t.blocks {
            unsafe {
                run_block(
                    c, fx, gemm, bf16, bf_i, n, mlp_chunk, d, nh, hd, inter, a.eps, scale, cs.ptr, sn.ptr, &xb, &x16, &wide, &q16, &k16, &v16, fb, &tmp, &act16, blk,
                )?;
            }
        }
        t.blocks.len()
    } else {
        let w = a.weights.as_ref().expect("weights");
        let layouts: Vec<BlockSlots> = w.blocks.iter().map(BlockSlots::from_block).collect();
        let max_bytes = layouts.iter().map(|l| l.total).max().unwrap_or(0);
        if !w.blocks.is_empty() && max_bytes > 0 {
            let mut host_slots = [PinnedBuf::new(max_bytes)?, PinnedBuf::new(max_bytes)?];
            let dev_slots = [Buf::new(max_bytes)?, Buf::new(max_bytes)?];
            let scopy = StreamCopy::new()?;
            let fb = fallback_bufs.as_ref().map(|(a, b)| (a, b));

            // Pack and enqueue block 0 before entering the overlap loop.
            layouts[0].pack_into(&w.blocks[0], host_slots[0].slice_mut(), bf16);
            unsafe {
                cu::memcpy_htod_async(dev_slots[0].ptr, &host_slots[0].slice_mut()[..layouts[0].total], scopy.stream).map_err(derr)?;
                cs::cuEventRecord(scopy.ev_up[0], scopy.stream).result().map_err(derr)?;
            }

            for i in 0..w.blocks.len() {
                let slot = i & 1;
                unsafe {
                    cs::cuStreamWaitEvent(c.stream, scopy.ev_up[slot], 0).result().map_err(derr)?;
                }
                let blk_dev = layouts[i].dev_block(dev_slots[slot].ptr);
                unsafe {
                    run_block(
                        c, fx, gemm, bf16, bf_i, n, mlp_chunk, d, nh, hd, inter, a.eps, scale, cs.ptr, sn.ptr, &xb, &x16, &wide, &q16, &k16, &v16, fb, &tmp, &act16, &blk_dev,
                    )?;
                    cs::cuEventRecord(scopy.ev_done[slot], c.stream).result().map_err(derr)?;
                }

                if i + 1 < w.blocks.len() {
                    let next_slot = (i + 1) & 1;
                    if i >= 1 {
                        // Ensure the prior upload from `host_slots[next_slot]` has finished before CPU overwrites it.
                        unsafe {
                            cs::cuEventSynchronize(scopy.ev_up[next_slot]).result().map_err(derr)?;
                        }
                    }
                    layouts[i + 1].pack_into(&w.blocks[i + 1], host_slots[next_slot].slice_mut(), bf16);
                    unsafe {
                        if i >= 1 {
                            cs::cuStreamWaitEvent(scopy.stream, scopy.ev_done[next_slot], 0).result().map_err(derr)?;
                        }
                        cu::memcpy_htod_async(dev_slots[next_slot].ptr, &host_slots[next_slot].slice_mut()[..layouts[i + 1].total], scopy.stream).map_err(derr)?;
                        cs::cuEventRecord(scopy.ev_up[next_slot], scopy.stream).result().map_err(derr)?;
                    }
                }
            }
            c.sync()?;
        }
        w.blocks.len()
    };

    // Drop ViT attention/MLP scratch before allocating aligner buffers.
    drop(wide);
    drop(q16);
    drop(k16);
    drop(v16);
    drop(fallback_bufs);
    drop(act16);
    drop(cs);
    drop(sn);
    drop(x16);

    // 3. Final ViT RMSNorm + ratio x ratio unfold + 2-layer GELU Aligner
    let (vh_i, vw_i, r_i) = (a.n_vit_h as i32, a.n_vit_w as i32, ratio as i32);
    let unf16 = Buf::new(out_rows * al_in * 2)?;
    unsafe {
        if resident {
            let t = s.tower.as_ref().expect("resident");
            c.launch(fx.rms_f32, rows_grid(n), 256, 0, kargs!(xb.ptr, t.norm.ptr, tmp.ptr, n as i32, d_i, a.eps))?;
        } else {
            let w = a.weights.as_ref().expect("weights");
            let nw = Buf::from_slice(w.norm)?;
            c.launch(fx.rms_f32, rows_grid(n), 256, 0, kargs!(xb.ptr, nw.ptr, tmp.ptr, n as i32, d_i, a.eps))?;
        }
        c.launch(fx.unfold, blocks(out_rows * al_in), 256, 0, kargs!(tmp.ptr, unf16.ptr, vh_i, vw_i, d_i, r_i, bf_i))?;
    }
    drop(xb);
    drop(tmp);

    let al_hid = Buf::new(out_rows * td * 4)?;
    let al_hid16 = Buf::new(out_rows * td * 2)?;
    let al_out = Buf::new(out_rows * td * 4)?;
    unsafe {
        if resident {
            let t = s.tower.as_ref().expect("resident");
            mm16(c, gemm, &t.al1.w, unf16.ptr, al_hid.ptr, al_in, td, out_rows)?;
            let b1 = bptr(&t.al1.b);
            c.launch(fx.gelu, blocks(out_rows * td), 256, 0, kargs!(al_hid.ptr, b1, al_hid16.ptr, (out_rows * td) as u64, td_i, bf_i))?;
            mm16(c, gemm, &t.al2.w, al_hid16.ptr, al_out.ptr, td, td, out_rows)?;
            let b2 = bptr(&t.al2.b);
            c.launch(fx.bias_f32, blocks(out_rows * td), 256, 0, kargs!(al_out.ptr, b2, (out_rows * td) as u64, td_i))?;
        } else {
            let w = a.weights.as_ref().expect("weights");
            let al1 = up_lin(&w.aligner_w1, bf16)?;
            mm16(c, gemm, &al1.w, unf16.ptr, al_hid.ptr, al_in, td, out_rows)?;
            let b1 = bptr(&al1.b);
            c.launch(fx.gelu, blocks(out_rows * td), 256, 0, kargs!(al_hid.ptr, b1, al_hid16.ptr, (out_rows * td) as u64, td_i, bf_i))?;
            drop(al1);
            let al2 = up_lin(&w.aligner_w2, bf16)?;
            mm16(c, gemm, &al2.w, al_hid16.ptr, al_out.ptr, td, td, out_rows)?;
            let b2 = bptr(&al2.b);
            c.launch(fx.bias_f32, blocks(out_rows * td), 256, 0, kargs!(al_out.ptr, b2, (out_rows * td) as u64, td_i))?;
        }
        cu::memcpy_dtoh_async(out, al_out.ptr, c.stream).map_err(derr)?;
    }
    c.sync()?;
    if !out.iter().all(|v| v.is_finite()) {
        return Err("dsv41 vit came back with non-finite values".into());
    }
    if a.prof || std::env::var("CMF_DSV41_VIT_PROF").as_deref() == Ok("1") {
        eprintln!(
            "dsv41 vit (cuda, {}, {}, {}): {} layers over {n} -> {out_rows} rows, {:.3} s",
            if resident { "resident" } else { "streamed" },
            if bf16 { "bf16" } else { "f16" },
            if flash_on { "flash" } else { "gemm" },
            n_blocks,
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
