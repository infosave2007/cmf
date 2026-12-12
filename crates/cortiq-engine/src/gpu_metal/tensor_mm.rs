//! GEMMs through Metal 4's `matmul2d` (`tensor_mm_msl.metal`), which runs on
//! the matrix units in the GPU cores of Apple10 (M5, A19): simdgroup
//! matrices, which every other kernel here multiplies with, do not reach
//! them. On Apple9 (M3, M4) the same call is shader code, a little faster
//! than ours (d1-2B, 580 rows on an M4: 649 → 617 ms of GEMMs for q8_2f), so
//! both families take it; `CMF_METAL_TENSOR=1` takes it on any device with
//! Metal 4, `0` on none.
//!
//! X is cast to f16 once per GEMM (a row past 2^14 by a power of two, which
//! the result takes back), the weights are read where the file maps them:
//! q8_2f codes as int8, f16 rows as they are, q4tp either written out in f16
//! first or as uint4 with the group scales applied to the sums of 32 columns.

use super::{Ctx, WeightArena, io_buf_grow};
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLSize};
use objc::{msg_send, sel, sel_impl};
use std::ffi::c_void;
use std::sync::OnceLock;

const TMSL: &str = include_str!("tensor_mm_msl.metal");

/// How the file holds a weight.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Codec {
    Q8_2f,
    Q4tp,
    F16,
}

pub(super) struct TensorMm {
    x16: ComputePipelineState,
    i8: ComputePipelineState,
    f16: ComputePipelineState,
    scales: ComputePipelineState,
    /// The nibble GEMM, or None: the weight is written out in f16 first.
    nib: Option<ComputePipelineState>,
    plane: ComputePipelineState,
    /// The result tile (batch rows, weight rows) and its SIMD groups.
    tile: [u64; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TmArgs {
    nb: u32,
    rows: u32,
    cols: u32,
    ldy: u32,
    y_off: u32,
    flags: u32,
    pad: [u32; 2],
}

/// One GEMM: `y[b][y_off + r] = Σ x[b][k]·w[r][k]`, rows of `y` `ldy` apart.
pub(super) struct Gemm<'a> {
    pub(super) codec: Codec,
    /// The weight's offset in the file arena.
    pub(super) abs: usize,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) x: X<'a>,
    pub(super) nb: usize,
    pub(super) y: &'a Buffer,
    pub(super) ldy: usize,
    pub(super) y_off: usize,
}

/// What a GEMM multiplies the weight with, `[nb][cols]` f32.
#[derive(Clone, Copy)]
pub(super) enum X<'a> {
    Rows(&'a Buffer),
    /// The rows the GEMM before this one had.
    Again(&'a Buffer),
    /// SiLU(gate)·up, the two planes each from a byte offset.
    Gated([(&'a Buffer, u64); 2]),
}

/// The operands a forward writes out, sized once for its largest GEMM.
pub(super) struct Operands {
    x16: Buffer,
    up: Buffer,
    sums: Buffer,
    scales: Buffer,
    plane: Option<Buffer>,
    /// `x16` holds the last X without a weight's input field.
    plain: std::cell::Cell<bool>,
}

static MM: OnceLock<Option<TensorMm>> = OnceLock::new();

fn supports(c: &Ctx, family: i64) -> bool {
    // SAFETY: `-[MTLDevice supportsFamily:]` takes any integer; metal-rs'
    // enum ends before these families.
    let yes: objc::runtime::BOOL = unsafe { msg_send![&*c._device, supportsFamily: family] };
    yes != objc::runtime::NO
}

/// What a test asks for instead of the device's own choice: 1 = `matmul2d`
/// on any device with Metal 4, 2 = on none.
#[cfg(test)]
static IN_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// For a test: the GEMMs go through `matmul2d`, or do not, until this is dropped.
#[cfg(test)]
pub(crate) struct TestUnits {
    _gpu: crate::gpu::TestGpuEnv,
}

#[cfg(test)]
pub(crate) fn in_test(units: bool) -> TestUnits {
    let _gpu = crate::gpu::test_gpu_env("metal");
    IN_TEST.store(if units { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
    TestUnits { _gpu }
}

#[cfg(test)]
impl Drop for TestUnits {
    fn drop(&mut self) {
        IN_TEST.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether this device's GEMMs go through `matmul2d`.
fn wanted(c: &Ctx) -> bool {
    const APPLE9: i64 = 1009;
    const METAL4: i64 = 5002;
    static ON: OnceLock<[bool; 2]> = OnceLock::new();
    let [metal4, units] = *ON.get_or_init(|| {
        let metal4 = supports(c, METAL4);
        let units = match std::env::var("CMF_METAL_TENSOR").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => supports(c, APPLE9),
        };
        [metal4, units]
    });
    #[cfg(test)]
    let units = match IN_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        0 => units,
        v => v == 1,
    };
    metal4 && units
}

/// The pipelines, where they are wanted and compile.
pub(super) fn get(c: &Ctx) -> Option<&'static TensorMm> {
    if !wanted(c) {
        return None;
    }
    MM.get_or_init(|| {
        build(c)
            .inspect_err(|e| tracing::warn!("Metal 4 GEMM unavailable ({e}) — simdgroup matrices multiply"))
            .ok()
    })
    .as_ref()
}

const APPLE10: i64 = 1010;

fn build(c: &Ctx) -> Result<TensorMm, String> {
    // `64x32x4`: another result tile, for measurements.
    let tile = std::env::var("CMF_METAL_TENSOR_TILE")
        .ok()
        .and_then(|s| {
            let v: Vec<u64> = s.split('x').filter_map(|x| x.parse().ok()).collect();
            <[u64; 3]>::try_from(v).ok()
        })
        .unwrap_or([32, 32, 1]);
    let opts = metal::CompileOptions::new();
    // SAFETY: MTLLanguageVersion4_0, past the end of metal-rs' enum; the
    // Metal 4 family means an OS that knows it.
    unsafe {
        let () = msg_send![&*opts, setLanguageVersion: 0x4_0000u64];
    }
    let src = format!("#define TM_M {}\n#define TM_N {}\n#define TM_SG {}\n{TMSL}", tile[0], tile[1], tile[2]);
    let lib = c._device.new_library_with_source(&src, &opts).map_err(|e| format!("tensor_mm compile: {e}"))?;
    let pso = |name: &str| -> Result<ComputePipelineState, String> {
        let f = lib.get_function(name, None).map_err(|e| format!("kernel {name}: {e}"))?;
        c._device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| format!("pipeline {name}: {e}"))
    };
    let nib = match std::env::var("CMF_METAL_TENSOR_Q4").as_deref() {
        Ok("nib") => true,
        Ok("f16") => false,
        _ => supports(c, APPLE10),
    };
    Ok(TensorMm {
        x16: pso("tm_x16")?,
        i8: pso("tm_mm_i8")?,
        f16: pso("tm_mm_f16")?,
        scales: pso("tm_q4tp_scales")?,
        // An OS before the 4-bit tensors leaves the kernel out.
        nib: if nib { pso("tm_mm_nib").ok() } else { None },
        plane: pso("tm_q4tp_plane")?,
        tile,
    })
}

impl TensorMm {
    /// Whether a weight goes this way: a q4tp one that has to be written out
    /// only up to 32 M weights (64 MB), which leaves out a vocabulary's head.
    pub(super) fn takes(&self, codec: Codec, rows: usize, cols: usize) -> bool {
        codec != Codec::Q4tp || self.nib.is_some() || rows * cols <= 1 << 25
    }

    /// The buffers for X of up to `x_floats`, `nb` rows of them, and q4tp
    /// weights of up to `q4_weights`.
    pub(super) fn operands(&self, c: &Ctx, nb: usize, x_floats: usize, q4_weights: usize) -> Operands {
        Operands {
            x16: io_buf_grow(c, 91_000_000_041, x_floats * 2),
            up: io_buf_grow(c, 91_000_000_043, nb * 4),
            sums: io_buf_grow(c, 91_000_000_047, if q4_weights > 0 { x_floats / 32 * 4 } else { 4 }),
            scales: io_buf_grow(c, 91_000_000_053, q4_weights / 32 * 4),
            plane: (q4_weights > 0 && self.nib.is_none())
                .then(|| io_buf_grow(c, 91_000_000_059, q4_weights * 2)),
            plain: std::cell::Cell::new(false),
        }
    }

    pub(super) fn encode(&self, enc: &ComputeCommandEncoderRef, fbuf: &WeightArena, o: &Operands, g: &Gemm) {
        let (n, rows, cols) = (g.nb as u64, g.rows as u64, g.cols as u64);
        let args = |flags: u32| {
            let a = TmArgs {
                nb: g.nb as u32,
                rows: g.rows as u32,
                cols: g.cols as u32,
                ldy: g.ldy as u32,
                y_off: g.y_off as u32,
                flags,
                pad: [0; 2],
            };
            enc.set_bytes(5, std::mem::size_of::<TmArgs>() as u64, &a as *const TmArgs as *const c_void);
        };
        let field = g.codec == Codec::Q8_2f;
        if field || !(matches!(g.x, X::Again(_)) && o.plain.get()) {
            let ([x, up], gated) = match g.x {
                X::Rows(x) | X::Again(x) => ([(x, 0); 2], 0),
                X::Gated(planes) => (planes, 4),
            };
            enc.set_compute_pipeline_state(&self.x16);
            enc.set_buffer(0, Some(x.0), x.1);
            enc.set_buffer(1, Some(&o.x16), 0);
            enc.set_buffer(2, Some(&o.up), 0);
            // The input field lies behind the codes and the row scales.
            fbuf.bind(enc, 3, if field { g.abs + g.rows * g.cols + g.rows * 2 } else { g.abs });
            enc.set_buffer(4, Some(&o.sums), 0);
            enc.set_buffer(6, Some(up.0), up.1);
            args(field as u32 + if g.codec == Codec::Q4tp { 2 } else { 0 } + gated);
            enc.dispatch_thread_groups(MTLSize::new(n, 1, 1), MTLSize::new(256, 1, 1));
            o.plain.set(!field);
        }
        if g.codec == Codec::Q4tp {
            enc.set_compute_pipeline_state(&self.scales);
            fbuf.bind(enc, 0, g.abs);
            enc.set_buffer(1, Some(&o.scales), 0);
            args(0);
            enc.dispatch_threads(MTLSize::new(cols / 32, rows, 1), MTLSize::new(32, 8, 1));
            if let Some(plane) = &o.plane {
                enc.set_compute_pipeline_state(&self.plane);
                enc.set_buffer(2, Some(plane), 0);
                enc.dispatch_threads(MTLSize::new(cols / 8, rows, 1), MTLSize::new(32, 8, 1));
            }
        }
        let nib = self.nib.as_ref().filter(|_| g.codec == Codec::Q4tp);
        enc.set_compute_pipeline_state(match g.codec {
            Codec::Q8_2f => &self.i8,
            _ => nib.unwrap_or(&self.f16),
        });
        enc.set_buffer(0, Some(&o.x16), 0);
        match &o.plane {
            Some(plane) if g.codec == Codec::Q4tp => enc.set_buffer(1, Some(plane), 0),
            _ => fbuf.bind(enc, 1, g.abs),
        }
        enc.set_buffer(2, Some(g.y), 0);
        enc.set_buffer(3, Some(&o.up), 0);
        if nib.is_some() {
            enc.set_buffer(4, Some(&o.scales), 0);
            enc.set_buffer(6, Some(&o.sums), 0);
        } else {
            fbuf.bind(enc, 4, if field { g.abs + g.rows * g.cols } else { g.abs });
        }
        args(field as u32);
        let [tm, tn, sg] = self.tile;
        enc.dispatch_thread_groups(
            MTLSize::new(rows.div_ceil(tn), n.div_ceil(tm), 1),
            MTLSize::new(32 * sg, 1, 1),
        );
    }
}
