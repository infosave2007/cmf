//! Fused q8_2f passes of the dense token decode.
//!
//! A q8_2f layer ran ten dependent stages a token (norm, q|k|v, RoPE, attend,
//! O, residual + norm, gate|up, SiLU, down, residual), each behind a barrier:
//! on a small model the GPU spent more time draining between them than in
//! them. Here a layer is five: norm + q|k|v + RoPE + K/V append, the attend,
//! O + residual, norm + gate|up + SiLU, down + residual. The head takes the
//! final norm the same way.
//!
//! The q4tp files have had the epilogue half of this for a while
//! (`q4tp_matvec_m_add`, `_gu`, `q4tp_qkv_rope`); the norm fold is new here.
//!
//! The kernels live in their own library, compiled the first time a q8_2f
//! plan asks for them. `CMF_METAL_Q8FUSE=0` keeps the separate passes,
//! `CMF_METAL_NORMFOLD=0` the separate norms (A/B letters q and n);
//! `CMF_METAL_Q8FUSE_MSL=<file>` swaps the source without a rebuild.

use super::{Ctx, WeightArena};
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions, MTLSize};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

const MSL: &str = include_str!("q8_fuse_msl.metal");

/// Pipelines by `NORM` (and, for the matvec, by `ADD`).
pub(super) struct Pipes {
    mv: [[ComputePipelineState; 2]; 2],
    gu: [ComputePipelineState; 2],
    qkv: [ComputePipelineState; 2],
    /// f16 K/V mirrors.
    qkv_h: [ComputePipelineState; 2],
}

static PIPES: OnceLock<Result<Pipes, String>> = OnceLock::new();

/// The compiled kernels, or None (said once) when the library failed.
pub(super) fn pipes(c: &Ctx) -> Option<&'static Pipes> {
    let r = PIPES.get_or_init(|| {
        let src = match std::env::var("CMF_METAL_Q8FUSE_MSL") {
            Ok(path) => std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?,
            Err(_) => MSL.to_string(),
        };
        let opts = metal::CompileOptions::new();
        opts.set_language_version(metal::MTLLanguageVersion::V3_0);
        let lib = c
            ._device
            .new_library_with_source(&src, &opts)
            .map_err(|e| format!("q8 fuse MSL compile: {e}"))?;
        let pso = |name: &str, norm: bool, add: bool| -> Result<ComputePipelineState, String> {
            let fc = metal::FunctionConstantValues::new();
            for (i, v) in [norm, add].iter().enumerate() {
                fc.set_constant_value_at_index(
                    v as *const bool as *const c_void,
                    metal::MTLDataType::Bool,
                    i as u64,
                );
            }
            let f = lib
                .get_function(name, Some(fc))
                .map_err(|e| format!("kernel {name}: {e}"))?;
            c._device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("pipeline {name}: {e}"))
        };
        Ok(Pipes {
            mv: [
                [pso("q8fu_mv", false, false)?, pso("q8fu_mv", false, true)?],
                [pso("q8fu_mv", true, false)?, pso("q8fu_mv", true, true)?],
            ],
            gu: [pso("q8fu_gu", false, false)?, pso("q8fu_gu", true, false)?],
            qkv: [pso("q8fu_qkv", false, false)?, pso("q8fu_qkv", true, false)?],
            qkv_h: [pso("q8fu_qkv_h", false, false)?, pso("q8fu_qkv_h", true, false)?],
        })
    });
    match r {
        Ok(p) => Some(p),
        Err(e) => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!("fused q8_2f Metal kernels unavailable ({e}) — separate passes");
            }
            None
        }
    }
}

/// One q8_2f projection: arena offset, row scales, column field.
#[derive(Clone)]
pub(super) struct Q8 {
    pub abs: usize,
    pub rs: Buffer,
    pub col: Buffer,
}

/// An RMSNorm folded into the pass that reads it.
#[derive(Clone, Copy)]
pub(super) struct Norm<'a> {
    pub w: &'a [f32],
    /// Gemma's convention: the weight is stored as w − 1.
    pub gemma: bool,
    pub eps: f32,
}

/// `col ⊙ w` for the folded norm, built once per (projection, norm) pair and
/// rebuilt when either changes behind its address.
fn field(c: &Ctx, col: &Buffer, norm: Option<Norm<'_>>) -> Buffer {
    let Some(n) = norm else { return col.clone() };
    type Key = (usize, usize, usize, bool);
    static CACHE: OnceLock<Mutex<HashMap<Key, (Buffer, u64)>>> = OnceLock::new();
    // the field covers the norm's width: the caller checked cols == hidden
    let cf = unsafe { std::slice::from_raw_parts(col.contents() as *const f32, n.w.len()) };
    let key = (col.contents() as usize, n.w.as_ptr() as usize, n.w.len(), n.gemma);
    let fp = crate::gpu::fp_f32(cf) ^ crate::gpu::fp_f32(n.w).rotate_left(1);
    let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
    if let Some((b, f)) = cache.get(&key) {
        if *f == fp {
            return b.clone();
        }
    }
    crate::gpu::probe_note_cold();
    let add = if n.gemma { 1.0 } else { 0.0 };
    let v: Vec<f32> = cf.iter().zip(n.w).map(|(c, w)| c * (w + add)).collect();
    let b = c._device.new_buffer_with_data(
        v.as_ptr() as *const c_void,
        (v.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    cache.insert(key, (b.clone(), fp));
    b
}

fn bytes<T>(enc: &ComputeCommandEncoderRef, slot: u64, v: &T) {
    enc.set_bytes(slot, std::mem::size_of::<T>() as u64, v as *const T as *const c_void);
}

const SGS: u64 = 8;

fn go(enc: &ComputeCommandEncoderRef, quads: usize) {
    enc.dispatch_thread_groups(
        MTLSize::new((quads as u64).div_ceil(SGS), 1, 1),
        MTLSize::new(SGS * 32, 1, 1),
    );
}

/// `y = W·x` / `y += W·x`, x normed on the way when `norm` is given.
/// `rows % 4 == 0`, `cols % 4 == 0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn enc_mv(
    c: &Ctx,
    p: &Pipes,
    enc: &ComputeCommandEncoderRef,
    fbuf: &WeightArena,
    w: &Q8,
    norm: Option<Norm<'_>>,
    x: &Buffer,
    y: &Buffer,
    add: bool,
    (rows, cols): (usize, usize),
) {
    enc.set_compute_pipeline_state(&p.mv[norm.is_some() as usize][add as usize]);
    fbuf.bind(enc, 0, w.abs);
    enc.set_buffer(1, Some(x), 0);
    enc.set_buffer(2, Some(&w.rs), 0);
    enc.set_buffer(3, Some(y), 0);
    enc.set_buffer(4, Some(&field(c, &w.col, norm)), 0);
    bytes(enc, 5, &[(cols / 4) as u32, rows as u32]);
    bytes(enc, 6, &norm.map_or(0.0f32, |n| n.eps));
    go(enc, rows / 4);
}

/// `act = silu(G·x) ⊙ (U·x)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn enc_gu(
    c: &Ctx,
    p: &Pipes,
    enc: &ComputeCommandEncoderRef,
    fbuf: &WeightArena,
    (g, u): (&Q8, &Q8),
    norm: Option<Norm<'_>>,
    x: &Buffer,
    act: &Buffer,
    (rows, cols): (usize, usize),
) {
    enc.set_compute_pipeline_state(&p.gu[norm.is_some() as usize]);
    fbuf.bind(enc, 0, g.abs);
    fbuf.bind(enc, 1, u.abs);
    enc.set_buffer(2, Some(x), 0);
    enc.set_buffer(3, Some(&g.rs), 0);
    enc.set_buffer(4, Some(&u.rs), 0);
    enc.set_buffer(5, Some(&field(c, &g.col, norm)), 0);
    enc.set_buffer(6, Some(&field(c, &u.col, norm)), 0);
    enc.set_buffer(7, Some(act), 0);
    bytes(enc, 8, &[(cols / 4) as u32, rows as u32]);
    bytes(enc, 9, &norm.map_or(0.0f32, |n| n.eps));
    go(enc, rows / 4);
}

/// Geometry of the fused q|k|v pass.
pub(super) struct QkvDims {
    pub cols: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub rd: usize,
    pub pos: usize,
    /// Mirror row this token's K/V land in, of `cap`.
    pub st0: usize,
    pub cap: usize,
    pub rope_scale: f32,
}

/// q|k|v, RoPE and the K/V append: Q rotated into `qout`, K and V into the mirror.
#[allow(clippy::too_many_arguments)]
pub(super) fn enc_qkv(
    c: &Ctx,
    p: &Pipes,
    enc: &ComputeCommandEncoderRef,
    fbuf: &WeightArena,
    qkv: [&Q8; 3],
    norm: Option<Norm<'_>>,
    x: &Buffer,
    qout: &Buffer,
    (kbuf, vbuf): (&Buffer, &Buffer),
    invf: &Buffer,
    d: &QkvDims,
) {
    let set = if super::kv_f16() { &p.qkv_h } else { &p.qkv };
    enc.set_compute_pipeline_state(&set[norm.is_some() as usize]);
    for (i, w) in qkv.iter().enumerate() {
        fbuf.bind(enc, i as u64, w.abs);
        enc.set_buffer(8 + i as u64, Some(&w.rs), 0);
        enc.set_buffer(11 + i as u64, Some(&field(c, &w.col, norm)), 0);
    }
    for (i, b) in [x, qout, kbuf, vbuf, invf].into_iter().enumerate() {
        enc.set_buffer(3 + i as u64, Some(b), 0);
    }
    bytes(enc, 14, &[(d.cols / 4) as u32, d.nh as u32, d.nkv as u32, d.hd as u32]);
    bytes(enc, 15, &[d.rd as u32, d.pos as u32, d.st0 as u32, d.cap as u32]);
    bytes(enc, 16, &[norm.map_or(0.0f32, |n| n.eps), d.rope_scale]);
    go(enc, (d.nh + 2 * d.nkv) * d.hd / 4);
}
