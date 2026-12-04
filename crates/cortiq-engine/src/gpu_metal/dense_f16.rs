//! Dense f16 projections on the Metal graphs: an f16 CMF file (every
//! projection and the head stored as half, SmolLM2-360M f16 and the like).
//!
//! The graphs knew only quantized projection kinds, so an f16 file never
//! took them: every matvec ran on the host (SmolLM2-360M f16 on the M4:
//! 36 tok/s decode against 149 for its q8_2f twin). These two kernels read
//! the half rows straight from the file's arena: `f16_matvec_r4` for the
//! token graph, `f16_mul_mm` (f32 operand tiles) for prompt chunks.
//!
//! The kernels live in their own library, compiled the first time an f16
//! projection asks for them. `CMF_METAL_F16=0` keeps f16 files off the
//! graphs; `CMF_METAL_F16_MSL=<file>` swaps the source without a rebuild.

use super::{Ctx, WeightArena};
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLSize};
use std::ffi::c_void;
use std::sync::OnceLock;

const MSL: &str = include_str!("dense_f16_msl.metal");

pub(super) struct Pipes {
    mv: ComputePipelineState,
    mm: ComputePipelineState,
}

static PIPES: OnceLock<Result<Pipes, String>> = OnceLock::new();

/// Whether f16 projections may take the graphs (`CMF_METAL_F16=0`: no).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_METAL_F16").as_deref() != Ok("0"))
}

/// The compiled kernels, or None (said once) when the library failed.
pub(super) fn pipes(c: &Ctx) -> Option<&'static Pipes> {
    let r = PIPES.get_or_init(|| {
        let src = match std::env::var("CMF_METAL_F16_MSL") {
            Ok(path) => std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?,
            Err(_) => MSL.to_string(),
        };
        let opts = metal::CompileOptions::new();
        opts.set_language_version(metal::MTLLanguageVersion::V3_0);
        let lib = c
            ._device
            .new_library_with_source(&src, &opts)
            .map_err(|e| format!("dense f16 MSL compile: {e}"))?;
        let pso = |name: &str| -> Result<ComputePipelineState, String> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| format!("kernel {name}: {e}"))?;
            c._device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("pipeline {name}: {e}"))
        };
        Ok(Pipes {
            mv: pso("f16_matvec_r4")?,
            mm: pso("f16_mul_mm")?,
        })
    });
    match r {
        Ok(p) => Some(p),
        Err(e) => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!("dense f16 Metal kernels unavailable ({e}) — f16 projections stay off the graphs");
            }
            None
        }
    }
}

fn set_u32(enc: &ComputeCommandEncoderRef, slot: u64, v: u32) {
    enc.set_bytes(slot, 4, &v as *const u32 as *const c_void);
}

/// `y = W·x` for one position: W half `[rows × cols]` at `abs`, `cols % 4 == 0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn enc_matvec(
    p: &Pipes,
    enc: &ComputeCommandEncoderRef,
    fbuf: &WeightArena,
    abs: usize,
    x: &Buffer,
    y: &Buffer,
    rows: usize,
    cols: usize,
) {
    enc.set_compute_pipeline_state(&p.mv);
    fbuf.bind(enc, 0, abs);
    enc.set_buffer(1, Some(x), 0);
    enc.set_buffer(2, Some(y), 0);
    set_u32(enc, 3, (cols / 4) as u32);
    set_u32(enc, 4, rows as u32);
    let sgs = 8u64;
    enc.dispatch_thread_groups(
        MTLSize::new((rows as u64).div_ceil(sgs * 4), 1, 1),
        MTLSize::new(sgs * 32, 1, 1),
    );
}

/// `Y[nb × rows] = X[nb × cols] · Wᵀ` for a prompt chunk, `cols % 32 == 0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn enc_matmat(
    p: &Pipes,
    enc: &ComputeCommandEncoderRef,
    fbuf: &WeightArena,
    abs: usize,
    xs: &Buffer,
    y: &Buffer,
    nb: usize,
    rows: usize,
    cols: usize,
) {
    enc.set_compute_pipeline_state(&p.mm);
    fbuf.bind(enc, 0, abs);
    enc.set_buffer(1, Some(xs), 0);
    enc.set_buffer(2, Some(y), 0);
    set_u32(enc, 3, cols as u32);
    set_u32(enc, 4, rows as u32);
    set_u32(enc, 5, nb as u32);
    enc.dispatch_thread_groups(
        MTLSize::new((nb as u64).div_ceil(32), (rows as u64).div_ceil(64), 1),
        MTLSize::new(128, 1, 1),
    );
}
