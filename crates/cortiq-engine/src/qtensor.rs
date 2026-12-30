//! QTensor — weight tensor with pluggable storage.
//!
//! Two backings, one interface:
//! - `F32`   — owned dense floats (small models, tests). Every operation
//!   is bit-identical to the historical `&[f32]` code paths.
//! - `Mapped` — quantized bytes zero-copy from the CMF mmap (`q8_row` /
//!   `q8_2f`). The matvec is fused: int8 rows × f32 activations, the
//!   q8_2f column field folds into a pre-scale of the input
//!   (`x'[i] = col[i]·x[i]`), so the inner loop is the same i8 dot as
//!   q8_row. This is what lets a 15B file run in a few GB of RSS.
//!
//! Extension point: new dtypes = new match arm here, nothing else moves.

use crate::pool::{Pool, matvec_rows, matvec_rows2};
use cortiq_core::quant::{
    GROUP_SIZE, Q1_TILE, Q2TP_CHUNK, Q4_TILE, Q4TP_NIB, f16_to_f32, q2tp_ladder, q2tp_sections,
    q4tp_code, q4tp_ladder, q4tp_sections,
};
use cortiq_core::{CmfModel, TensorDtype};
use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// `mxfp4` (OCP MX FP4) CPU kernels.
mod mxfp4;
/// `nvfp4` (NVIDIA NVFP4) CPU kernels.
mod nvfp4;

/// Whole q4tp experts on the host's cores (AVX-512 VNNI): the misses of a
/// card's expert arena.
#[cfg(target_arch = "x86_64")]
mod moe_fast;

/// A few rows through several q2tp experts at once (AVX-512 VBMI).
#[cfg(target_arch = "x86_64")]
mod q2_host;

/// [`q2_host::q2_rows`]; false, with nothing done, on another processor.
pub(crate) fn q2tp_host_rows(sets: &mut [HostBatch<'_>], xs: &[&[f32]], pool: Option<&Pool>) -> bool {
    #[cfg(target_arch = "x86_64")]
    return q2_host::q2_rows(sets, xs, pool);
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (sets, xs, pool);
        false
    }
}

/// A few rows through several q4tp experts at once (AVX2).
#[cfg(target_arch = "x86_64")]
mod q4_host;

/// [`q4_host::q4_rows`]; false, with nothing done, on another processor.
pub(crate) fn q4tp_host_rows(sets: &mut [HostBatch<'_>], xs: &[&[f32]], pool: Option<&Pool>) -> bool {
    #[cfg(target_arch = "x86_64")]
    return q4_host::q4_rows(sets, xs, pool);
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (sets, xs, pool);
        false
    }
}

/// [`q4_host::experts`]; false on another processor.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn q4tp_host_experts(experts: &[(&QTensor, &QTensor, &QTensor)], groups: &[Vec<usize>], xs: &[f32], out: &mut [f32], pool: Option<&Pool>) -> bool {
    #[cfg(target_arch = "x86_64")]
    return q4_host::experts(experts, groups, xs, out, pool);
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (experts, groups, xs, out, pool);
        false
    }
}

/// Whether [`q4tp_host_rows`] computes here: AVX2 without the wide registers.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn host_q4_ready() -> bool {
    #[cfg(target_arch = "x86_64")]
    return q4_host::ready();
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// D5 GPU-matmat gate telemetry: large-GEMM calls that reached the gate
/// vs those the q8_2f device kernel actually consumed (SAM3 profiling).
pub static MATMAT_GATE: AtomicU64 = AtomicU64::new(0);
pub static MATMAT_GPU_HIT: AtomicU64 = AtomicU64::new(0);

/// A matrix as [`QTensor::dev_form`] gives it: its stored codes and the f32 scales they multiply.
pub enum DevForm<'a> {
    /// w[r][c] = (code · row[r]) · col[c]; `col` is all ones for q8_row.
    Q8 { codes: &'a [u8], row: Vec<f32>, col: Vec<f32> },
    /// w[r][c] = (nibble − 8) · scales[r·gpr + c / 32]: 16 bytes a group of 32, the low nibble first.
    Q4 { nib: &'a [u8], scales: Vec<f32> },
    /// w[r][c] = (crumb − center) · scales[r·gpr + c / 32]: 8 bytes a group, the low crumb first.
    Q2 { chunks: &'a [u8], scales: Vec<f32>, center: f32 },
}

pub enum QTensor {
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    Mapped {
        model: Arc<CmfModel>,
        /// Index into the model's tensor directory.
        idx: usize,
        dtype: TensorDtype,
        rows: usize,
        cols: usize,
        /// Per-row scales, dequantized to f32 up front (tiny).
        row_scale: Vec<f32>,
        /// q8_2f column field (θ), dequantized up front; empty for q8_row.
        col_field: Vec<f32>,
        /// Vbit only: byte offset of each row's packed data within the
        /// tensor blob (`[rows + 1]`, computed once at load — the per-
        /// matvec prefix scan over row bit-widths was O(rows) each call).
        vbit_offsets: Vec<usize>,
        /// q8-family decode repack (load-time, optional): rows in groups
        /// of 4, interleaved in 16-byte units — one 64-byte line per
        /// iteration feeds all 4 sdot lanes, ONE sequential weight
        /// stream per worker instead of four (this is where llama.cpp's
        /// repacked Q8 kernels get their bandwidth). Empty = off
        /// (CMF_REPACK=0, non-SDOT arch, or an ineligible shape). Trades
        /// an anonymous copy of the quants for mmap pages that go cold.
        repack: Vec<u8>,
    },
    /// Binary low-rank (`blr`): ±1 paths, signs from the mmap, scales as
    /// f32 (docs/BLR_NVG.md §3). Every device-graph accessor answers `None`
    /// for it (whole-token graphs decline to per-op/host paths); the CPU
    /// kernels live in `crate::blr`, the per-op wgpu kernels in
    /// `gpu_wgpu::blr`.
    Blr(Box<crate::blr::BlrTensor>),
}

/// Load-time q8 repack gate (see `Mapped::repack`). OPT-IN
/// (`CMF_REPACK=1`): the single-stream hypothesis LOST on Apple Silicon
/// (M4, interleaved A/B: decode 101 vs 94 tok/s — four adjacent row
/// streams per worker feed the prefetcher MORE memory-level parallelism
/// than one); kept as an experiment flag for x86, where the tradeoff
/// may land differently. It was on by default on Android, where it loses
/// too: on a Snapdragon 778G SmolLM2-1.7B q8_2f decodes at 5.5 tok/s in
/// 4.0 GB with the copy and at 7.1 in 2.3 GB without (360M: 25 and 30),
/// and Qwen4-35B-A3B q2tp, 2.3 GB of it q8, is killed for memory at load.
fn repack_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CMF_REPACK").map(|v| v == "1").unwrap_or(false)
    })
}

/// Interleave q8 rows for the decode kernel: group g holds rows
/// 4g..4g+4 as [r0[c], r1[c], r2[c], r3[c]] per 16-byte chunk c. Only
/// full groups are packed — tail rows keep reading the mmap layout.
fn q8_repack(bytes: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    #[cfg(target_arch = "aarch64")]
    let arch_ok = sdot_enabled();
    #[cfg(not(target_arch = "aarch64"))]
    let arch_ok = false;
    if !arch_ok || !repack_enabled() || rows < 256 || cols % 16 != 0 {
        return Vec::new();
    }
    q8_repack_layout(bytes, rows, cols)
}

/// The pure layout transform behind `q8_repack` (tested directly —
/// the gate depends on arch and env).
fn q8_repack_layout(bytes: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let groups = rows / 4;
    let mut rep = vec![0u8; groups * 4 * cols];
    for g in 0..groups {
        let dst = &mut rep[g * 4 * cols..(g + 1) * 4 * cols];
        for c in 0..cols / 16 {
            for lane in 0..4 {
                let src = (g * 4 + lane) * cols + c * 16;
                dst[c * 64 + lane * 16..c * 64 + lane * 16 + 16]
                    .copy_from_slice(&bytes[src..src + 16]);
            }
        }
    }
    rep
}

/// Prefix-sum of vbit row payload offsets (absolute within the tensor
/// bytes). `offsets[r]..offsets[r+1]` is row r's packed data.
fn vbit_row_offsets(bytes: &[u8], rows: usize, cols: usize) -> Vec<usize> {
    let ng = cols / GROUP_SIZE;
    let bits = &bytes[..rows];
    let mut offsets = Vec::with_capacity(rows + 1);
    let mut off = rows + rows * ng * 2;
    for r in 0..rows {
        offsets.push(off);
        off += (cols * bits[r] as usize).div_ceil(8);
    }
    offsets.push(off);
    offsets
}

/// `CMF_X86_BLOCKED` / `CMF_GPU_LMHEAD` / `CMF_GPU_SPLIT`, read once. They
/// used to be read from the environment on every large matvec and on every
/// matmat in six places — microseconds each, but also a knob that could
/// change under a running process, which is not a thing a kernel choice
/// should be able to do mid-sequence.
fn blocked_enabled() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match BLOCKED_OVERRIDE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| {
                std::env::var("CMF_X86_BLOCKED")
                    .map(|v| v != "0")
                    .unwrap_or(true)
            })
        }
    }
}

static BLOCKED_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Force the blocked GEMM on or off, ignoring the environment; `None`
/// restores it. For tests that need to run BOTH paths and compare them:
/// `blocked_enabled` caches its answer for the life of the process, which
/// is right when the environment is the only input, but leaves a test that
/// flips `CMF_X86_BLOCKED` between two calls comparing a path against
/// itself — or against whatever a test running in parallel latched first.
pub fn set_blocked_override(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    BLOCKED_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

fn gpu_lmhead_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CMF_GPU_LMHEAD")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

fn gpu_split_frac() -> f32 {
    // MiMo's banked verification projects every row on the device. Plain
    // decode must not quantize half of its O/head activation on the CPU.
    if FULL_GPU_Q8.get() {
        return 1.0;
    }
    static F: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("CMF_GPU_SPLIT")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.5)
            .clamp(0.0, 1.0)
    })
}

impl QTensor {
    pub fn from_f32(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        debug_assert_eq!(data.len(), rows * cols);
        Self::F32 { data, rows, cols }
    }

    /// Wrap a directory tensor without dequantizing the payload.
    /// Falls back to dequantized f32 for dtypes without a fused kernel.
    pub fn from_model(model: &Arc<CmfModel>, name: &str) -> Result<Self, String> {
        Self::from_model_with(model, name, false)
    }

    /// `from_model` for the text pipeline's loader: an f16 file keeps its
    /// matrices mapped when no CUDA/wgpu graph runs (see the F16 arm). The
    /// other stacks (speech, image, video) read their f16 weights through
    /// f32 views and keep the copy.
    pub fn from_model_text(model: &Arc<CmfModel>, name: &str) -> Result<Self, String> {
        Self::from_model_with(model, name, true)
    }

    /// `from_model` that keeps an f16 matrix mapped on every backend: for a
    /// stack whose device path reads the container by tensor index (the
    /// Ideogram DiT blocks on CUDA) and whose host path takes the mapped f16
    /// kernels, where the f32 copy is only twice the RAM (35 GB for that
    /// DiT). Other dtypes load as `from_model` loads them.
    pub fn from_model_f16_mapped(model: &Arc<CmfModel>, name: &str) -> Result<Self, String> {
        let idx = model
            .tensor_index(name)
            .ok_or_else(|| format!("tensor '{name}' not found in CMF directory"))?;
        let entry = &model.tensors[idx];
        let mapped = entry.dtype == TensorDtype::F16
            && entry.shape.len() == 2
            && entry.shape[1] % 16 == 0
            && model.entry_bytes(entry).len() >= entry.shape[0] * entry.shape[1] * 2
            && std::env::var("CMF_F16_MMAP").as_deref() != Ok("0");
        if !mapped {
            return Self::from_model(model, name);
        }
        Ok(Self::Mapped {
            model: model.clone(),
            idx,
            dtype: entry.dtype,
            rows: entry.shape[0],
            cols: entry.shape[1],
            row_scale: Vec::new(),
            col_field: Vec::new(),
            vbit_offsets: Vec::new(),
            repack: Vec::new(),
        })
    }

    fn from_model_with(model: &Arc<CmfModel>, name: &str, text: bool) -> Result<Self, String> {
        // Indexed lookup: the linear directory scan made pipeline build
        // O(N²) on MoE/skills files with thousands of tensors.
        let idx = model
            .tensor_index(name)
            .ok_or_else(|| format!("tensor '{name}' not found in CMF directory"))?;
        let entry = &model.tensors[idx];
        if entry.shape.len() != 2 {
            return Err(format!("QTensor::from_model needs 2-D, got '{name}'"));
        }
        let (rows, cols) = (entry.shape[0], entry.shape[1]);
        let bytes = model.entry_bytes(entry);

        match entry.dtype {
            TensorDtype::Q8Row | TensorDtype::Q8_2f => {
                let n = rows * cols;
                let scales_off = n;
                let row_scale: Vec<f32> = (0..rows)
                    .map(|o| {
                        f16_to_f32(u16::from_le_bytes([
                            bytes[scales_off + o * 2],
                            bytes[scales_off + o * 2 + 1],
                        ]))
                    })
                    .collect();
                let col_field: Vec<f32> = if entry.dtype == TensorDtype::Q8_2f {
                    let col_off = n + rows * 2;
                    (0..cols)
                        .map(|i| {
                            f16_to_f32(u16::from_le_bytes([
                                bytes[col_off + i * 2],
                                bytes[col_off + i * 2 + 1],
                            ]))
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                Ok(Self::Mapped {
                    model: model.clone(),
                    idx,
                    dtype: entry.dtype,
                    rows,
                    cols,
                    row_scale,
                    col_field,
                    vbit_offsets: Vec::new(),
                    repack: q8_repack(bytes, rows, cols),
                })
            }
            // vbit: fused kernel unpacks variable-bit rows from mmap.
            TensorDtype::Vbit if cols % GROUP_SIZE == 0 => Ok(Self::Mapped {
                model: model.clone(),
                idx,
                dtype: entry.dtype,
                rows,
                cols,
                row_scale: Vec::new(),
                col_field: Vec::new(),
                vbit_offsets: vbit_row_offsets(bytes, rows, cols),
                repack: Vec::new(),
            }),
            // vbit_ro (§4.2): the offset table comes straight from the
            // file — no load-time prefix scan; kernels are shared with
            // legacy vbit (they consume absolute offsets either way).
            TensorDtype::VbitRo if cols % GROUP_SIZE == 0 => {
                let (_, off_off, packed_off) = cortiq_core::quant::vbit_ro_sections(rows, cols);
                let offsets: Vec<usize> = (0..=rows)
                    .map(|r| packed_off + cortiq_core::quant::vbit_ro_offset(bytes, off_off, r))
                    .collect();
                Ok(Self::Mapped {
                    model: model.clone(),
                    idx,
                    dtype: entry.dtype,
                    rows,
                    cols,
                    row_scale: Vec::new(),
                    col_field: Vec::new(),
                    vbit_offsets: offsets,
                    repack: Vec::new(),
                })
            }
            // q4_block: fused kernel reads nibbles straight from mmap —
            // a 14B q4 file no longer explodes into ×8 f32 RAM.
            // q4_tiled (§4.3): interleaved [scale][nibbles] tiles — one
            // sequential memory stream (measured ×1.66 ARM / ×1.13 AVX2
            // at kernel level over the split layout).
            TensorDtype::Q4Tiled if cols % GROUP_SIZE == 0 => Ok(Self::Mapped {
                model: model.clone(),
                idx,
                dtype: entry.dtype,
                rows,
                cols,
                row_scale: Vec::new(),
                col_field: Vec::new(),
                vbit_offsets: Vec::new(),
                repack: Vec::new(),
            }),
            // q4tp (§4.10): nibbles from mmap, scale from the row ladder —
            // 7.3% less file than q4t at the same 4-bit grid.
            TensorDtype::Q4TiledP if cols % GROUP_SIZE == 0 => Ok(Self::Mapped {
                model: model.clone(),
                idx,
                dtype: entry.dtype,
                rows,
                cols,
                row_scale: Vec::new(),
                col_field: Vec::new(),
                vbit_offsets: Vec::new(),
                repack: Vec::new(),
            }),
            // q2tp: 2-bit chunks from mmap, scale from the same row ladder.
            TensorDtype::Q2TiledP if cols % GROUP_SIZE == 0 => Ok(Self::Mapped {
                model: model.clone(),
                idx,
                dtype: entry.dtype,
                rows,
                cols,
                row_scale: Vec::new(),
                col_field: Vec::new(),
                vbit_offsets: Vec::new(),
                repack: Vec::new(),
            }),
            TensorDtype::Q4Block if cols % GROUP_SIZE == 0 => Ok(Self::Mapped {
                model: model.clone(),
                idx,
                dtype: entry.dtype,
                rows,
                cols,
                row_scale: Vec::new(),
                col_field: Vec::new(),
                vbit_offsets: Vec::new(),
                repack: Vec::new(),
            }),
            // q1: binary sign-bit tiles from mmap (1-bit-trained models).
            // q1g: the same signs as planes with one scale per 128-group.
            TensorDtype::Q1 if cols % GROUP_SIZE == 0 => Ok(Self::Mapped {
                model: model.clone(),
                idx,
                dtype: entry.dtype,
                rows,
                cols,
                row_scale: Vec::new(),
                col_field: Vec::new(),
                vbit_offsets: Vec::new(),
                repack: Vec::new(),
            }),
            TensorDtype::Q1G if cols % cortiq_core::quant::Q1G_GROUP == 0 => Ok(Self::Mapped {
                model: model.clone(),
                idx,
                dtype: entry.dtype,
                rows,
                cols,
                row_scale: Vec::new(),
                col_field: Vec::new(),
                vbit_offsets: Vec::new(),
                repack: Vec::new(),
            }),
            // mxfp4: E2M1 codes + E8M0 scales straight from the mmap (the
            // native FP4 expert codec; `qtensor::mxfp4`).
            TensorDtype::Mxfp4 if cols % cortiq_core::mxfp4::GROUP == 0 => Ok(Self::Mapped {
                model: model.clone(),
                idx,
                dtype: entry.dtype,
                rows,
                cols,
                row_scale: Vec::new(),
                col_field: Vec::new(),
                vbit_offsets: Vec::new(),
                repack: Vec::new(),
            }),
            // nvfp4: E2M1 codes + UE4M3 scales + tensor factor straight from
            // the mmap (`qtensor::nvfp4`).
            TensorDtype::Nvfp4 if cols % cortiq_core::nvfp4::GROUP == 0 => Ok(Self::Mapped {
                model: model.clone(),
                idx,
                dtype: entry.dtype,
                rows,
                cols,
                row_scale: Vec::new(),
                col_field: Vec::new(),
                vbit_offsets: Vec::new(),
                repack: Vec::new(),
            }),
            // q1t (ternary + outlier overlay): fused per-row dequant kernel
            // reads straight from mmap — a 12B q1t stays ~its file size in
            // RAM instead of dequantizing to ~48 GB of f32.
            TensorDtype::Q1T if cols % GROUP_SIZE == 0 => Ok(Self::Mapped {
                model: model.clone(),
                idx,
                dtype: entry.dtype,
                rows,
                cols,
                row_scale: Vec::new(),
                col_field: Vec::new(),
                vbit_offsets: Vec::new(),
                repack: Vec::new(),
            }),
            // blr: factored kernels over the packed signs. CMF_BLR_DENSE=1
            // dequantizes to f32 instead (A/B parity runs).
            TensorDtype::BinaryLowRank if std::env::var("CMF_BLR_DENSE").as_deref() != Ok("1") => {
                Ok(Self::Blr(Box::new(crate::blr::BlrTensor::from_model(
                    model, idx,
                )?)))
            }
            // Native f16 weights stay memory-mapped on disk/pagecache (half RAM & bandwidth)
            // and stream through fused AVX-512F / AVX2+F16C / NEON SIMD kernels. The Embryo
            // stack always (its CPU kernels and GPU packers read them mapped); a text model's
            // f16 file (`quant_type` F16, `from_model_text`) too when no CUDA/wgpu graph runs:
            // there the f32 copy fed only the scalar f32 reference kernel, four times slower
            // than q8, the Metal graph takes the mapped rows (`gpu_metal::dense_f16`) and the
            // CUDA graph reads them as kind `GRAPH_KIND_F16`. A mapped f16 matrix has no wgpu
            // graph kind, and a quantized file's f16 matrices stay f32 copies on every backend:
            // Flint 1.1's f16 router alone sent its CUDA decode from 92 tok/s to 2.6 (graph
            // refused). `CMF_F16_MMAP=0` keeps the f32 copy everywhere.
            TensorDtype::F16
                if cols % 16 == 0
                    && (model.header.arch.arch_name == "cortiq_embryo"
                        || (text
                            && model.header.quant_type == cortiq_core::QuantType::F16
                            && !crate::gpu::graph_reads_f32_views()))
                    && rows
                        .checked_mul(cols)
                        .and_then(|n| n.checked_mul(2))
                        .is_some_and(|n| bytes.len() >= n)
                    && std::env::var("CMF_F16_MMAP").as_deref() != Ok("0") =>
            {
                Ok(Self::Mapped {
                    model: model.clone(),
                    idx,
                    dtype: entry.dtype,
                    rows,
                    cols,
                    row_scale: Vec::new(),
                    col_field: Vec::new(),
                    vbit_offsets: Vec::new(),
                    repack: Vec::new(),
                })
            }
            // No fused kernel yet → dequantize once (correct, more RAM).
            _ => {
                let mut data = vec![0.0f32; rows * cols];
                cortiq_core::quant::dequant_tensor(entry, bytes, &mut data)?;
                Ok(Self::from_f32(data, rows, cols))
            }
        }
    }

    /// Binary low-rank tensor? Fused multi-tensor kernels refuse it and fall
    /// back to per-tensor calls.
    pub fn is_blr(&self) -> bool {
        matches!(self, Self::Blr(_))
    }

    /// The matrix in a form a CUDA kernel turns into the values of [`Self::row_f32`], bit for bit and with the
    /// products in the same order (`gpu_cuda::bake_q4`'s expert planes keep their codes on the card this way):
    /// the q8 family, q4tp and q2tp. None for every other storage, and for a model under the Prism contract (its
    /// matrices live in a rotated basis the descriptor-aware host path undoes).
    pub fn dev_form(&self) -> Option<DevForm<'_>> {
        if self.has_prism_contract() {
            return None;
        }
        let Self::Mapped { dtype, row_scale, col_field, .. } = self else { return None };
        let (rows, cols) = (self.rows(), self.cols());
        let bytes = self.quant_bytes();
        match dtype {
            TensorDtype::Q8Row | TensorDtype::Q8_2f => Some(DevForm::Q8 {
                codes: &bytes[..rows * cols],
                row: row_scale.clone(),
                col: if *dtype == TensorDtype::Q8_2f { col_field.clone() } else { vec![1.0; cols] },
            }),
            TensorDtype::Q4TiledP | TensorDtype::Q2TiledP if cols % GROUP_SIZE == 0 => {
                let q2 = *dtype == TensorDtype::Q2TiledP;
                let v = if q2 { Q4tpView::new_q2(bytes, rows, cols) } else { Q4tpView::new(bytes, rows, cols) };
                let gpr = cols / GROUP_SIZE;
                let mut scales = vec![0f32; rows * gpr];
                for (r, sc) in scales.chunks_exact_mut(gpr).enumerate() {
                    v.scales_into(r, gpr, sc);
                }
                Some(if q2 {
                    // 1.0 only for a Prism affine target, which never gets here
                    DevForm::Q2 { chunks: &v.nib[..rows * gpr * Q2TP_CHUNK], scales, center: 1.5 }
                } else {
                    DevForm::Q4 { nib: &v.nib[..rows * gpr * Q4TP_NIB], scales }
                })
            }
            _ => None,
        }
    }

    pub fn mapped_dtype(&self) -> Option<TensorDtype> {
        match self {
            Self::Mapped { dtype, .. } => Some(*dtype),
            _ => None,
        }
    }

    /// The file and the directory index of a mapped tensor.
    pub(crate) fn mapped(&self) -> Option<(&Arc<CmfModel>, usize)> {
        match self {
            Self::Mapped { model, idx, .. } => Some((model, *idx)),
            _ => None,
        }
    }

    pub(crate) fn mapped_raw_bytes(&self) -> &[u8] {
        self.quant_bytes()
    }

    /// Memory-mapped `mxfp4` tensor? Like `blr`, it has no row-range kernel
    /// in the fused multi-tensor jobs: those run it per tensor.
    pub fn is_mxfp4(&self) -> bool {
        matches!(
            self,
            Self::Mapped {
                dtype: TensorDtype::Mxfp4,
                ..
            }
        )
    }

    /// Memory-mapped `nvfp4` tensor? No row-range kernel in the fused
    /// multi-tensor jobs either.
    pub fn is_nvfp4(&self) -> bool {
        matches!(
            self,
            Self::Mapped {
                dtype: TensorDtype::Nvfp4,
                ..
            }
        )
    }

    /// Codecs the fused multi-tensor jobs (`matvec_many`, the SwiGLU and
    /// MoE row kernels) do not carry: they fall back to per-tensor calls.
    fn per_tensor_only(&self) -> bool {
        self.is_blr() || self.is_mxfp4() || self.is_nvfp4()
    }

    /// (model, idx) of a `blr` tensor, for the wgpu graphs only (their
    /// `blr` stage kernels, kind [`crate::gpu::GRAPH_KIND_BLR`]). Kept apart
    /// from [`graph_weight`](Self::graph_weight), which stays None for
    /// `blr`: every other graph consumer keys its kernels on that answer.
    /// A file with a Prism contract keeps the per-op path.
    pub fn graph_blr(&self) -> Option<(&Arc<CmfModel>, usize)> {
        match self {
            Self::Blr(t) if !crate::prism::has_contract(&t.model) => Some((&t.model, t.idx)),
            _ => None,
        }
    }

    /// [`graph_weight`](Self::graph_weight), then the Prism descriptor
    /// form, then a `blr` tensor as kind [`crate::gpu::GRAPH_KIND_BLR`] —
    /// the wgpu token and batch graph builders' lookup.
    pub(crate) fn graph_weight_or_blr(
        &self,
    ) -> Option<(&std::sync::Arc<CmfModel>, usize, u8, &[f32])> {
        self.graph_weight()
            .or_else(|| self.graph_weight_descriptor())
            .or_else(|| {
                self.graph_blr()
                    .map(|(m, i)| (m, i, crate::gpu::GRAPH_KIND_BLR, &[][..]))
            })
    }

    /// Binary-weight-mapped tensor, q1 or q1g? (GPU gates: the binary CPU
    /// kernels are compute-bound, so offload pays at much smaller shapes
    /// than q8.)
    pub(crate) fn is_q1(&self) -> bool {
        matches!(
            self,
            Self::Mapped {
                dtype: TensorDtype::Q1 | TensorDtype::Q1G,
                ..
            }
        )
    }

    /// The binary-weight view (q1 tiles or q1g planes) the shared CPU row
    /// drivers take; None for every other storage.
    fn bin_w(&self) -> Option<BinW<'_>> {
        match self {
            Self::Mapped {
                dtype: TensorDtype::Q1,
                ..
            } => Some(BinW::Q1(self.quant_bytes())),
            Self::Mapped {
                dtype: TensorDtype::Q1G,
                rows,
                cols,
                ..
            } => Some(BinW::q1g(self.quant_bytes(), *rows, *cols)),
            _ => None,
        }
    }

    /// Owned-f32 view (data, rows, cols) — the GDN a/b gate projections
    /// arrive dequantized (force-f16 in the converter → F32 in RAM).
    pub(crate) fn f32_parts(&self) -> Option<(&[f32], usize, usize)> {
        match self {
            Self::F32 { data, rows, cols } => Some((data, *rows, *cols)),
            _ => None,
        }
    }

    /// (directory idx, rows, cols) of a q1-mapped tensor — the
    /// whole-block GPU path resolves offsets itself.
    /// (idx, rows, cols) of a mapped tensor the whole-token GPU graph can drive
    /// — Q1, Q1T or Q4-block (it resolves the offset and picks the kernel by
    /// dtype). Q4-block lets a precise down_proj/lm_head stay on-device.
    /// Named `q1_parts` for historical reasons.
    pub(crate) fn q1_parts(&self) -> Option<(usize, usize, usize)> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            #[cfg(target_os = "macos")]
            Self::Mapped {
                dtype: TensorDtype::Q1T,
                ..
            } if !crate::gpu::metal_q1t_enabled() => None,
            Self::Mapped {
                idx,
                dtype:
                    TensorDtype::Q1
                    | TensorDtype::Q1G
                    | TensorDtype::Q1T
                    | TensorDtype::Q4Block
                    | TensorDtype::Q4Tiled
                    // Q2TiledP deliberately absent: the Metal graph has no
                    // q2tp kernel, and advertising it here made the block
                    // plan truncate mid-run at the first q2tp layer.
                    | TensorDtype::Q4TiledP
                    | TensorDtype::Q8Row
                    | TensorDtype::Q8_2f,
                rows,
                cols,
                ..
            } => Some((*idx, *rows, *cols)),
            _ => None,
        }
    }

    /// `(directory idx, rows, cols)` for the native Metal token graph.  The
    /// historical q1 graph gate intentionally refuses every Prism tensor so
    /// an untransformed q2 payload cannot slip into the resident path.  The
    /// Metal2 graph is descriptor-aware and admits only the production
    /// q2tp-affine forward targets; ordinary q1/q4 callers retain the old
    /// `q1_parts` behaviour.
    #[cfg(target_os = "macos")]
    pub(crate) fn metal_graph_parts(&self) -> Option<(usize, usize, usize)> {
        if let Some((model, idx, kind, _)) = self.graph_weight_descriptor() {
            let name = &model.tensors[idx].name;
            let forward = kind == 9 && crate::prism::is_forward_weight(model, name);
            let affine = kind == 9 && crate::prism::is_affine_target(model, name);
            if forward && affine {
                let e = model.tensors.get(idx)?;
                return Some((idx, *e.shape.first()?, *e.shape.get(1)?));
            }
        }
        // Dense half rows of an f16 file (`gpu_metal::dense_f16`); the
        // Embryo stack keeps its own graph.
        if let Some(p) = self.f16_parts() {
            return Some(p);
        }
        self.q1_parts()
    }

    /// (directory idx, rows, cols) of a mapped f16 matrix outside the Embryo
    /// stack (an f16 file under `from_model_text`): the Metal chunk-prefill
    /// graph's `MmKind::F16` slot, empty row scales like q4t.
    #[cfg(target_os = "macos")]
    pub(crate) fn f16_parts(&self) -> Option<(usize, usize, usize)> {
        match self {
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::F16,
                rows,
                cols,
                ..
            } if model.header.arch.arch_name != "cortiq_embryo" => Some((*idx, *rows, *cols)),
            _ => None,
        }
    }

    /// (directory idx, rows, cols) of a q4_tiled mapped tensor. The
    /// chunk-prefill graph takes it in the same 4-tuple slot as
    /// `q8_row_parts` with an EMPTY row_scale — q4t carries its scales
    /// inside the 18-byte tiles, and the empty slice is what tells the
    /// encoder to reach for the q4t kernels.
    pub(crate) fn q4t_parts(&self) -> Option<(usize, usize, usize)> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            Self::Mapped {
                idx,
                dtype: TensorDtype::Q4Tiled,
                rows,
                cols,
                ..
            } => Some((*idx, *rows, *cols)),
            _ => None,
        }
    }

    /// (directory idx, rows, cols) of a q4tp mapped tensor. Same empty-scale
    /// slot as `q4t_parts` in the chunk graph — the encoder tells the two
    /// apart by the tensor's dtype, not by the slot.
    pub(crate) fn q4tp_parts(&self) -> Option<(usize, usize, usize)> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            Self::Mapped {
                idx,
                dtype: TensorDtype::Q4TiledP,
                rows,
                cols,
                ..
            } => Some((*idx, *rows, *cols)),
            _ => None,
        }
    }

    /// (directory idx, rows, cols, row_scale) of a plain q8_row mapped
    /// tensor — the chunk-prefill GPU graph resolves offsets itself.
    /// q8_2f is excluded on purpose: its column field would need a
    /// prescale stage on the device.
    pub(crate) fn q8_row_parts(&self) -> Option<(usize, usize, usize, &[f32])> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            Self::Mapped {
                idx,
                dtype: TensorDtype::Q8Row,
                rows,
                cols,
                row_scale,
                col_field,
                ..
            } if col_field.is_empty() => Some((*idx, *rows, *cols, row_scale)),
            _ => None,
        }
    }

    /// (directory idx, rows, cols, row_scale, col_field) of a q8_2f mapped
    /// tensor — the chunk-prefill graph stages x·col on the device first.
    pub(crate) fn q8_2f_parts(&self) -> Option<(usize, usize, usize, &[f32], &[f32])> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            Self::Mapped {
                idx,
                dtype: TensorDtype::Q8_2f,
                rows,
                cols,
                row_scale,
                col_field,
                ..
            } if col_field.len() == *cols => Some((*idx, *rows, *cols, row_scale, col_field)),
            _ => None,
        }
    }

    /// The per-column factors of a tensor that can take others for a while
    /// (`field_role`): q8_2f always has them, a mapped f16 matrix has none
    /// until they are set (empty = all 1).
    pub(crate) fn columns(&self) -> Option<&[f32]> {
        match self {
            Self::Mapped { dtype: TensorDtype::Q8_2f | TensorDtype::F16, col_field, .. } => Some(col_field),
            _ => None,
        }
    }

    /// Replace the per-column factors; the codes stay as they are. The caller
    /// checked the kind and the length with `columns`. Only the host kernels
    /// read them from an f16 matrix.
    pub(crate) fn set_columns(&mut self, new: Vec<f32>) {
        if let Self::Mapped { dtype: TensorDtype::Q8_2f | TensorDtype::F16, col_field, cols, .. } = self {
            debug_assert!(new.len() == *cols || new.is_empty());
            *col_field = new;
        }
    }

    /// The layout this tensor is stored in, when it is mapped from a model.
    /// The frames branch on it — a q2tp gate against a q4tp down is a real
    /// combination in the 2-bit profile and needs a different kernel.
    pub fn model_dtype(&self) -> Option<cortiq_core::TensorDtype> {
        match self {
            Self::Mapped { dtype, .. } => Some(*dtype),
            _ => None,
        }
    }

    /// The tensor's index in the model directory, when it is mapped from one.
    /// The GPU frames bind by index rather than by name — a name lookup per
    /// layer per token is not free, and the index is what the device cache is
    /// keyed on anyway.
    pub fn model_idx(&self) -> Option<usize> {
        match self {
            Self::Mapped { idx, .. } => Some(*idx),
            _ => None,
        }
    }

    /// The model this tensor is mapped from, when it is mapped at all. The
    /// GPU frames need the container to reach the bytes; a QTensor already
    /// holds it, and threading a second handle down every call site to say
    /// the same thing invites the two to disagree.
    pub fn model_arc(&self) -> Option<std::sync::Arc<cortiq_core::CmfModel>> {
        match self {
            Self::Mapped { model, .. } => Some(model.clone()),
            _ => None,
        }
    }

    /// The mapped byte ranges decoding row `r` reads, as (address, length),
    /// appended to `out`: what a caller hands the kernel as read-ahead advice
    /// before a batch of row lookups in a table the page cache does not
    /// hold. `false`, and nothing appended, for a tensor that is not mapped
    /// or a codec whose rows have no fixed address.
    pub fn row_spans(&self, r: usize, out: &mut Vec<(usize, usize)>) -> bool {
        let Self::Mapped { dtype, .. } = self else {
            return false;
        };
        let Some(spans) = row_span_offsets(*dtype, self.rows(), self.cols(), r) else {
            return false;
        };
        let base = self.quant_bytes().as_ptr() as usize;
        out.extend(spans.iter().filter(|s| s.1 > 0).map(|&(o, n)| (base + o, n)));
        true
    }

    /// Whether this mapped tensor belongs to the Prism/Bonsai transform
    /// contract.  Device graphs do not carry the descriptor, so callers use
    /// this conservative predicate to stay on the descriptor-aware CPU path
    /// instead of silently executing an unrotated matrix.
    pub(crate) fn has_prism_contract(&self) -> bool {
        matches!(self, Self::Mapped { model, .. } if crate::prism::has_contract(model))
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::Mapped { rows, .. } => *rows,
            Self::Blr(t) => t.rows,
        }
    }

    /// Mapped q4t handle (model + directory index) — the fused GPU FFN
    /// needs the raw file coordinates of its three projections.
    pub(crate) fn mapped_q4t(&self) -> Option<(&Arc<CmfModel>, usize)> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q4Tiled,
                ..
            } => Some((model, *idx)),
            _ => None,
        }
    }

    /// Same slot as `mapped_q4t` for a q4tp tensor — the fused DiT FFN picks
    /// its kernels by which of the two answers.
    pub fn mapped_q4tp(&self) -> Option<(&Arc<CmfModel>, usize)> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q4TiledP,
                ..
            } => Some((model, *idx)),
            _ => None,
        }
    }

    /// (model, tensor idx) for a mapped weight in ANY codec the fused device
    /// paths can run — four-bit tiled or either int8 layout.
    ///
    /// The fused DiT chains asked for `mapped_q4tp` by name, so an eight-bit
    /// container never reached them and rendered through per-op GEMMs even
    /// after those kernels learned its codec. The gate is what the codec has
    /// a device GEMM for, not which codec it is.
    pub fn mapped_device_gemm(&self) -> Option<(&Arc<CmfModel>, usize)> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q4TiledP | TensorDtype::Q8Row | TensorDtype::Q8_2f,
                ..
            } => Some((model, *idx)),
            _ => None,
        }
    }

    /// (model, tensor idx) for a q8_2f mapped weight — the eight-bit slot of
    /// the MoE graph ladder (int8 body, f16 row scales, f16 column field).
    pub fn mapped_q8_2f(&self) -> Option<(&Arc<CmfModel>, usize)> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q8_2f,
                ..
            } => Some((model, *idx)),
            _ => None,
        }
    }

    /// (model, tensor idx) for a q2tp mapped weight — the 2-bit twin of
    /// `mapped_q4tp`, used by the mixed MoE profile.
    pub fn mapped_q2tp(&self) -> Option<(&Arc<CmfModel>, usize)> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q2TiledP,
                ..
            } => Some((model, *idx)),
            _ => None,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::Mapped { cols, .. } => *cols,
            Self::Blr(t) => t.cols,
        }
    }

    /// (model, tensor idx) for a q1 mapped weight — the wgpu token graph
    /// keys its resident VRAM cache by idx. None for any other dtype/kind.
    pub fn mapped_q1(&self) -> Option<(&std::sync::Arc<CmfModel>, usize)> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q1,
                ..
            } => Some((model, *idx)),
            _ => None,
        }
    }

    /// (model, idx, kind, row_scale) for a graph-capable mapped weight.
    /// kind: 0=q8_row (per-row scales), 1=q1, 2=q4_block, 3=q1t
    /// (tile-embedded, no rs), 5=q4_tiled, 6=q4tp, 7=q8_2f (both scale
    /// planes live inside the tensor), 9=q2tp, 10=q1g (sign + scale
    /// planes), 16=f16 (a text model's f16 file, CUDA only). None for
    /// `vbit` and for f16 under any other backend.
    ///
    /// The old comment here claimed q4_block was unhandled while the arm
    /// right below mapped it, and it named q8_2f as unhandled after that
    /// stopped being true — a stale comment on this function is how a
    /// model silently loses the graph, so it is worth keeping honest.
    pub fn graph_weight(&self) -> Option<(&std::sync::Arc<CmfModel>, usize, u8, &[f32])> {
        if self.has_prism_contract() {
            return None;
        }
        self.graph_weight_descriptor()
    }

    /// Descriptor-aware graph handle used only by the Prism token graph.
    /// Ordinary graph callers continue to use [`graph_weight`] and therefore
    /// remain fail-closed until they provide the same explicit transform
    /// contract.
    pub(crate) fn graph_weight_descriptor(
        &self,
    ) -> Option<(&std::sync::Arc<CmfModel>, usize, u8, &[f32])> {
        match self {
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q8Row,
                row_scale,
                ..
            } => Some((model, *idx, 0, row_scale.as_slice())),
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q1,
                ..
            } => Some((model, *idx, 1, &[])),
            // Kind 10, never 1: q1g's sign and scale planes are a different
            // walk from q1's 6-byte tiles (the kind-2/5 mixup taught that).
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q1G,
                ..
            } => Some((model, *idx, 10, &[])),
            // Q4Tiled is kind 5, NOT 2: both carried 2 historically, and
            // the wgpu token graph fed 18B interleaved tiles to the
            // split-layout q4b kernel — garbage output on q4t models
            // (caught by an end-to-end answer check on real Vulkan).
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q4Tiled,
                ..
            } => Some((model, *idx, 5, &[])),
            // Kind 6, not 5: q4tp's nibble stride and scale planes differ,
            // and feeding them to the q4t kernel is exactly the mistake that
            // produced garbage when Q4Tiled shared kind 2 with Q4Block.
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q4TiledP,
                ..
            } => Some((model, *idx, 6, &[])),
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q4Block,
                ..
            } => Some((model, *idx, 2, &[])),
            // q8_2f carries BOTH scale planes after the int8 body (rows
            // f16, then cols f16), so the graph takes the whole tensor
            // and the kernel reads them where they lie — no host-side
            // prescale, which is what the per-op path does instead.
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q8_2f,
                ..
            } => Some((model, *idx, 7, &[])),
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q1T,
                ..
            } => Some((model, *idx, 3, &[])),
            // Kind 9: the 2-bit plane on the q4tp ladder (dense FFN gate/up
            // of the q2tp profile). Its own kernel — 8 bytes a group where
            // q4tp has 16, and rung 0 is the exact zero.
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::Q2TiledP,
                ..
            } => Some((model, *idx, 9, &[])),
            // A text model's f16 file, mapped by `from_model_text`: CUDA's
            // dense arm reads the halves where they lie. No other backend
            // has a kernel for it (Metal takes `f16_parts`), and the Embryo
            // stack's f16 matrices go to its own packers.
            Self::Mapped {
                model,
                idx,
                dtype: TensorDtype::F16,
                ..
            } if crate::gpu::cuda_active() && model.header.arch.arch_name != "cortiq_embryo" => {
                Some((model, *idx, crate::gpu::GRAPH_KIND_F16, &[]))
            }
            _ => None,
        }
    }

    /// Dense f32 view — only for owned tensors. Masked/sparse execution
    /// paths require it; quantized weights don't support masks yet.
    /// The parts of a `q8_2f` tensor: codes by row, row scales, column field.
    pub fn q8_2f_codes(&self) -> Option<(&[u8], &[f32], &[f32])> {
        match self {
            Self::Mapped { dtype: TensorDtype::Q8_2f, row_scale, col_field, .. } => {
                Some((self.quant_bytes(), row_scale, col_field))
            }
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32 { data, .. } => Some(data),
            Self::Mapped { .. } | Self::Blr(_) => None,
        }
    }

    /// The tensor's bytes in the file, for a device that takes them as they are.
    pub fn mapped_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Mapped { .. } => Some(self.quant_bytes()),
            _ => None,
        }
    }

    fn quant_bytes(&self) -> &[u8] {
        match self {
            Self::Mapped { model, idx, .. } => model.entry_bytes(&model.tensors[*idx]),
            Self::Blr(t) => t.bytes(),
            Self::F32 { .. } => unreachable!("quant_bytes on F32"),
        }
    }

    /// Dequantize one row into `dst` (embedding lookup).
    pub fn row_f32(&self, r: usize, dst: &mut [f32]) {
        let cols = self.cols();
        debug_assert_eq!(dst.len(), cols);
        match self {
            Self::F32 { data, .. } => dst.copy_from_slice(&data[r * cols..(r + 1) * cols]),
            Self::Blr(t) => t.row_f32(r, dst),
            Self::Mapped {
                model,
                idx,
                dtype,
                row_scale,
                col_field,
                vbit_offsets,
                ..
            } => {
                if *dtype == TensorDtype::F16 {
                    let raw = &self.quant_bytes()[r * cols * 2..(r + 1) * cols * 2];
                    f16_row_to_f32(raw, dst);
                    return;
                }
                if *dtype == TensorDtype::Q4Tiled {
                    let bytes = self.quant_bytes();
                    let gpr = cols / GROUP_SIZE;
                    for gi in 0..gpr {
                        let tile = &bytes[(r * gpr + gi) * Q4_TILE..(r * gpr + gi + 1) * Q4_TILE];
                        let s = f16_to_f32(u16::from_le_bytes([tile[0], tile[1]]));
                        for (k, &b) in tile[2..].iter().enumerate() {
                            dst[gi * GROUP_SIZE + k * 2] = ((b & 0x0F) as f32 - 8.0) * s;
                            dst[gi * GROUP_SIZE + k * 2 + 1] = (((b >> 4) & 0x0F) as f32 - 8.0) * s;
                        }
                    }
                    if crate::prism::is_inverse_embedding(model, &model.tensors[*idx].name) {
                        crate::prism::inverse_embedding(model, dst);
                    }
                    return;
                }
                if *dtype == TensorDtype::Q4TiledP {
                    let bytes = self.quant_bytes();
                    let gpr = cols / GROUP_SIZE;
                    let v = Q4tpView::new(bytes, self.rows(), cols);
                    let mut sc = vec![0f32; gpr];
                    v.scales_into(r, gpr, &mut sc);
                    for gi in 0..gpr {
                        let tile = &v.nib[(r * gpr + gi) * Q4TP_NIB..(r * gpr + gi + 1) * Q4TP_NIB];
                        let s = sc[gi];
                        for (k, &b) in tile.iter().enumerate() {
                            dst[gi * GROUP_SIZE + k * 2] = ((b & 0x0F) as f32 - 8.0) * s;
                            dst[gi * GROUP_SIZE + k * 2 + 1] = (((b >> 4) & 0x0F) as f32 - 8.0) * s;
                        }
                    }
                    if crate::prism::is_inverse_embedding(model, &model.tensors[*idx].name) {
                        crate::prism::inverse_embedding(model, dst);
                    }
                    return;
                }
                if *dtype == TensorDtype::Q2TiledP {
                    let bytes = self.quant_bytes();
                    let gpr = cols / GROUP_SIZE;
                    let v = Q4tpView::new_q2(bytes, self.rows(), cols);
                    let mut sc = vec![0f32; gpr];
                    v.scales_into(r, gpr, &mut sc);
                    for gi in 0..gpr {
                        let ch =
                            &v.nib[(r * gpr + gi) * Q2TP_CHUNK..(r * gpr + gi + 1) * Q2TP_CHUNK];
                        let s = sc[gi];
                        for (k, &b) in ch.iter().enumerate() {
                            for j in 0..4 {
                                let center = if crate::prism::is_affine_target(
                                    model,
                                    &model.tensors[*idx].name,
                                ) {
                                    1.0
                                } else {
                                    1.5
                                };
                                dst[gi * GROUP_SIZE + k * 4 + j] =
                                    (((b >> (2 * j)) & 3) as f32 - center) * s;
                            }
                        }
                    }
                    if crate::prism::is_inverse_embedding(model, &model.tensors[*idx].name) {
                        crate::prism::inverse_embedding(model, dst);
                    }
                    return;
                }
                if *dtype == TensorDtype::Q4Block {
                    let (packed, scales) = q4_split(self.quant_bytes(), self.rows(), cols);
                    let gpr = cols / GROUP_SIZE;
                    for gi in 0..gpr {
                        let g = r * gpr + gi;
                        let s = f16_to_f32(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
                        for (k, &b) in packed[g * 16..(g + 1) * 16].iter().enumerate() {
                            dst[gi * GROUP_SIZE + k * 2] = ((b & 0x0F) as f32 - 8.0) * s;
                            dst[gi * GROUP_SIZE + k * 2 + 1] = (((b >> 4) & 0x0F) as f32 - 8.0) * s;
                        }
                    }
                    if crate::prism::is_inverse_embedding(model, &model.tensors[*idx].name) {
                        crate::prism::inverse_embedding(model, dst);
                    }
                    return;
                }
                if *dtype == TensorDtype::Mxfp4 {
                    mxfp4::Mx::new(self.quant_bytes(), self.rows(), cols).row_f32(r, dst);
                    if crate::prism::is_inverse_embedding(model, &model.tensors[*idx].name) {
                        crate::prism::inverse_embedding(model, dst);
                    }
                    return;
                }
                if *dtype == TensorDtype::Nvfp4 {
                    nvfp4::Nv::new(self.quant_bytes(), self.rows(), cols).row_f32(r, dst);
                    return;
                }
                if *dtype == TensorDtype::Q1 {
                    let bytes = self.quant_bytes();
                    let gpr = cols / GROUP_SIZE;
                    for gi in 0..gpr {
                        let tile = &bytes[(r * gpr + gi) * Q1_TILE..(r * gpr + gi + 1) * Q1_TILE];
                        let s = f16_to_f32(u16::from_le_bytes([tile[0], tile[1]]));
                        for (j, &b) in tile[2..].iter().enumerate() {
                            for k in 0..8 {
                                dst[gi * GROUP_SIZE + j * 8 + k] =
                                    (((b >> k) & 1) as f32 * 2.0 - 1.0) * s;
                            }
                        }
                    }
                    if crate::prism::is_inverse_embedding(model, &model.tensors[*idx].name) {
                        crate::prism::inverse_embedding(model, dst);
                    }
                    return;
                }
                if *dtype == TensorDtype::Q1G {
                    // The tied Bonsai embedding is q1g too: one row = cols/8
                    // sign bytes + cols/128 scales, same ±s values as q1.
                    let bytes = self.quant_bytes();
                    let sc_off = cortiq_core::quant::q1g_scale_offset(self.rows(), cols);
                    let gpr = cols / GROUP_SIZE;
                    for gi in 0..gpr {
                        let t = r * gpr + gi;
                        let s = f16_to_f32(q1g_scale_bits(bytes, sc_off, t));
                        for (j, &b) in bytes[t * 4..t * 4 + 4].iter().enumerate() {
                            for k in 0..8 {
                                dst[gi * GROUP_SIZE + j * 8 + k] =
                                    (((b >> k) & 1) as f32 * 2.0 - 1.0) * s;
                            }
                        }
                    }
                    if crate::prism::is_inverse_embedding(model, &model.tensors[*idx].name) {
                        crate::prism::inverse_embedding(model, dst);
                    }
                    return;
                }
                if *dtype == TensorDtype::Q1T {
                    let bytes = self.quant_bytes();
                    let gpr = cols / GROUP_SIZE;
                    let base_len = self.rows() * gpr * cortiq_core::quant::Q1T_TILE;
                    for gi in 0..gpr {
                        let off = (r * gpr + gi) * cortiq_core::quant::Q1T_TILE;
                        let s = cortiq_core::quant::f16_to_f32(u16::from_le_bytes([
                            bytes[off],
                            bytes[off + 1],
                        ]));
                        let codes = &bytes[off + 2..off + cortiq_core::quant::Q1T_TILE];
                        for k in 0..GROUP_SIZE {
                            dst[gi * GROUP_SIZE + k] = match cortiq_core::quant::q1t_code(codes, k)
                            {
                                1 => s,
                                2 => -s,
                                _ => 0.0,
                            };
                        }
                    }
                    // Overlay
                    let rows = self.rows();
                    let entries = base_len + (rows + 1) * 4;
                    if entries <= bytes.len() {
                        let ptrs = &bytes[base_len..base_len + (rows + 1) * 4];
                        let r0 = u32::from_le_bytes([
                            ptrs[r * 4],
                            ptrs[r * 4 + 1],
                            ptrs[r * 4 + 2],
                            ptrs[r * 4 + 3],
                        ]) as usize;
                        let r1 = u32::from_le_bytes([
                            ptrs[(r + 1) * 4],
                            ptrs[(r + 1) * 4 + 1],
                            ptrs[(r + 1) * 4 + 2],
                            ptrs[(r + 1) * 4 + 3],
                        ]) as usize;
                        let off = entries + r0 * 4;
                        for i in 0..r1 - r0 {
                            let item = &bytes[off + i * 4..off + i * 4 + 4];
                            let c = u16::from_le_bytes([item[0], item[1]]) as usize;
                            let v = cortiq_core::quant::f16_to_f32(u16::from_le_bytes([
                                item[2], item[3],
                            ]));
                            if c < cols {
                                dst[c] = v;
                            }
                        }
                    }
                    if crate::prism::is_inverse_embedding(model, &model.tensors[*idx].name) {
                        crate::prism::inverse_embedding(model, dst);
                    }
                    return;
                }
                if matches!(dtype, TensorDtype::Vbit | TensorDtype::VbitRo) {
                    let bytes = self.quant_bytes();
                    let rows = self.rows();
                    let ng = cols / GROUP_SIZE;
                    let bits = &bytes[..rows];
                    let sc_off = rows;
                    // Precomputed at load — embedding lookup used to scan
                    // the bit-widths of every preceding row (O(token_id)).
                    let off = vbit_offsets[r];
                    let b = bits[r] as usize;
                    let l = ((1usize << (b - 1)) - 1) as f32;
                    let data = &bytes[off..];
                    let (mut acc, mut nbits, mut byte_idx) = (0u64, 0usize, 0usize);
                    for (i, d) in dst.iter_mut().enumerate() {
                        while nbits < b {
                            acc = (acc << 8) | data[byte_idx] as u64;
                            byte_idx += 1;
                            nbits += 8;
                        }
                        let u = ((acc >> (nbits - b)) & ((1u64 << b) - 1)) as f32;
                        nbits -= b;
                        let so = (r * ng + i / GROUP_SIZE) * 2;
                        let sv = f16_to_f32(u16::from_le_bytes([
                            bytes[sc_off + so],
                            bytes[sc_off + so + 1],
                        ]));
                        *d = (u - l) * sv;
                    }
                    if crate::prism::is_inverse_embedding(model, &model.tensors[*idx].name) {
                        crate::prism::inverse_embedding(model, dst);
                    }
                    return;
                }
                let q = &self.quant_bytes()[r * cols..(r + 1) * cols];
                let s = row_scale[r];
                match dtype {
                    TensorDtype::Q8Row => {
                        for (d, &b) in dst.iter_mut().zip(q) {
                            *d = (b as i8) as f32 * s;
                        }
                    }
                    TensorDtype::Q8_2f => {
                        for (i, (d, &b)) in dst.iter_mut().zip(q).enumerate() {
                            *d = (b as i8) as f32 * s * col_field[i];
                        }
                    }
                    _ => unreachable!(),
                }
                if crate::prism::is_inverse_embedding(model, &model.tensors[*idx].name) {
                    crate::prism::inverse_embedding(model, dst);
                }
            }
        }
    }

    /// Can this tensor's columns be read cheaply (for sparse down_proj)?
    /// True for F32/Q8Row/Q8_2f (per-row scale, direct strided access);
    /// false for group-packed q4/vbit (column access would unpack whole
    /// groups — sparse execution falls back to f32 for those).
    pub fn sparse_col_ok(&self) -> bool {
        match self {
            Self::F32 { .. } => true,
            Self::Blr(_) => false,
            Self::Mapped { dtype, .. } => {
                matches!(dtype, TensorDtype::Q8Row | TensorDtype::Q8_2f)
            }
        }
    }

    /// down_proj [hidden, inter]: accumulate `w · col(c)` into `out`
    /// [hidden] — reads ONLY column `c` (one neuron) from the mmap,
    /// no full-matrix dequant. `out[k] += w · down[k, c]`.
    pub fn add_col_scaled(&self, c: usize, w: f32, out: &mut [f32]) {
        let inter = self.cols();
        let hidden = self.rows();
        debug_assert_eq!(out.len(), hidden);
        match self {
            Self::F32 { data, .. } => {
                for (k, o) in out.iter_mut().enumerate() {
                    *o += w * data[k * inter + c];
                }
            }
            Self::Blr(t) => t.add_col_scaled(c, w, out),
            Self::Mapped {
                dtype,
                row_scale,
                col_field,
                ..
            } => {
                let q = self.quant_bytes();
                if *dtype == TensorDtype::F16 {
                    let w = w * col_field.get(c).unwrap_or(&1.0);
                    for (k, o) in out.iter_mut().enumerate() {
                        let i = 2 * (k * inter + c);
                        *o += w * f16_to_f32(u16::from_le_bytes([q[i], q[i + 1]]));
                    }
                    return;
                }
                let colf = if *dtype == TensorDtype::Q8_2f {
                    col_field[c]
                } else {
                    1.0
                };
                let wc = w * colf;
                for (k, o) in out.iter_mut().enumerate() {
                    let b = q[k * inter + c] as i8 as f32;
                    *o += wc * b * row_scale[k];
                }
            }
        }
    }

    /// Touch the head of row `r` so the DRAM latency of the next
    /// neuron's weights overlaps the current one's arithmetic.
    ///
    /// Scattered rows are what per-token sparsity reads, and a 2 KB
    /// stride is past what the hardware prefetcher follows: without this
    /// every row starts with a cold miss that nothing hides. One touch
    /// per 512 bytes is enough — the rest of the row is a sequential run
    /// the prefetcher does pick up.
    #[inline]
    pub fn prefetch_row(&self, r: usize) {
        let Self::Mapped { dtype, .. } = self else {
            return;
        };
        if !matches!(dtype, TensorDtype::Q8Row | TensorDtype::Q8_2f) {
            return;
        }
        let cols = self.cols();
        let q = self.quant_bytes();
        let (a, b) = (r * cols, (r + 1) * cols);
        if b > q.len() {
            return;
        }
        let mut j = a;
        while j < b {
            unsafe { std::ptr::read_volatile(q.as_ptr().add(j)) };
            j += 512;
        }
    }

    /// `out += w · row(r)` — the transposed twin of `add_col_scaled`.
    ///
    /// A neuron's `down` weights are a COLUMN of `[hidden, inter]`, and a
    /// column is strided: reading one costs a cache line per element, so
    /// per-neuron dynamic sparsity saves arithmetic and no bytes. Stored
    /// transposed (`down_proj.t.weight`, `[inter, hidden]`) the same
    /// weights are a contiguous ROW, and this accumulate reads exactly
    /// the neurons the token asked for.
    pub fn add_row_scaled(&self, r: usize, w: f32, out: &mut [f32], scratch: &mut [f32]) {
        let cols = self.cols();
        debug_assert_eq!(out.len(), cols);
        match self {
            Self::F32 { data, .. } => {
                let row = &data[r * cols..(r + 1) * cols];
                for (o, v) in out.iter_mut().zip(row) {
                    *o += w * v;
                }
            }
            Self::Blr(t) => {
                let tmp = &mut scratch[..cols];
                t.row_f32(r, tmp);
                for (o, v) in out.iter_mut().zip(tmp.iter()) {
                    *o += w * v;
                }
            }
            Self::Mapped {
                dtype,
                row_scale,
                col_field,
                ..
            } => match dtype {
                TensorDtype::Q8Row => {
                    let q = &self.quant_bytes()[r * cols..(r + 1) * cols];
                    let ws = w * row_scale[r];
                    let row: &[i8] =
                        unsafe { std::slice::from_raw_parts(q.as_ptr() as *const i8, q.len()) };
                    axpy_i8_f32(out, row, ws);
                }
                TensorDtype::F16 => {
                    let raw = &self.quant_bytes()[r * cols * 2..(r + 1) * cols * 2];
                    f16_axpy_f32(out, raw, w);
                }
                TensorDtype::Q8_2f => {
                    let q = &self.quant_bytes()[r * cols..(r + 1) * cols];
                    let ws = w * row_scale[r];
                    for ((o, b), c) in out.iter_mut().zip(q).zip(col_field) {
                        *o += ws * c * (*b as i8 as f32);
                    }
                }
                _ => {
                    self.row_f32(r, scratch);
                    for (o, v) in out.iter_mut().zip(scratch.iter()) {
                        *o += w * v;
                    }
                }
            },
        }
    }

    /// Dot of row `r` with `x` (gate/up active-neuron path). Reads only
    /// row `r` from the mmap — no full dequant. q4/vbit dequant the row
    /// into `scratch` first (rare for active-FFN weights).
    pub fn row_dot(&self, r: usize, x: &[f32], scratch: &mut [f32]) -> f32 {
        let cols = self.cols();
        match self {
            Self::F32 { data, .. } => {
                let row = &data[r * cols..(r + 1) * cols];
                row.iter().zip(x).map(|(w, v)| w * v).sum()
            }
            Self::Blr(t) => {
                let tmp = &mut scratch[..cols];
                t.row_f32(r, tmp);
                tmp.iter().zip(x).map(|(w, v)| w * v).sum()
            }
            Self::Mapped {
                model,
                idx,
                dtype,
                row_scale,
                col_field,
                ..
            } => {
                let prism_forward =
                    crate::prism::is_forward_weight(model, &model.tensors[*idx].name);
                if prism_forward {
                    let transformed = crate::prism::forward(model, &x[..cols]);
                    let gpr = cols / GROUP_SIZE;
                    match dtype {
                        TensorDtype::Q2TiledP => {
                            let v = Q4tpView::new_q2(self.quant_bytes(), self.rows(), cols);
                            let mut sc = vec![0f32; gpr];
                            v.scales_into(r, gpr, &mut sc);
                            if crate::prism::is_affine_target(model, &model.tensors[*idx].name) {
                                return q2tp_affine_row_exact(v.nib, r, gpr, &transformed, &sc);
                            }
                            return q2tp_row_exact(v.nib, r, gpr, &transformed, &sc);
                        }
                        _ => {
                            self.row_f32(r, scratch);
                            return scratch.iter().zip(&transformed).map(|(w, v)| w * v).sum();
                        }
                    }
                }
                match dtype {
                    TensorDtype::Q8Row => {
                        let q = &self.quant_bytes()[r * cols..(r + 1) * cols];
                        dot_i8_f32(q, x) * row_scale[r]
                    }
                    TensorDtype::F16 => {
                        let raw = &self.quant_bytes()[r * cols * 2..(r + 1) * cols * 2];
                        f16_dot_f32(raw, x)
                    }
                    TensorDtype::Q8_2f => {
                        let q = &self.quant_bytes()[r * cols..(r + 1) * cols];
                        dot_i8_col_f32(q, x, col_field) * row_scale[r]
                    }
                    _ => {
                        self.row_f32(r, scratch);
                        scratch.iter().zip(x).map(|(w, v)| w * v).sum()
                    }
                }
            }
        }
    }

    /// `out = W · x` (row-major). F32 delegates to the historical
    /// bit-exact path; Mapped runs the fused int8 kernel.
    pub fn matvec(&self, x: &[f32], out: &mut [f32], pool: Option<&Pool>) {
        if self.exact_cpu_default() {
            return float_activations_scope(|| self.matvec(x, out, pool));
        }
        match self {
            // NOTE: `out.len()` DRIVES this arm — it computes that many rows,
            // and `x.len()` is the stride. A short `out` is legitimate here,
            // which is why the check below lives in the Mapped arm only.
            Self::F32 { data, .. } => {
                if !crate::f32_backend::matvec(data, x, out) {
                    matvec_rows(pool, data, x, out);
                }
            }
            Self::Blr(t) => {
                if crate::gpu::enabled_here()
                    && crate::blr::gpu_wanted()
                    && crate::gpu::blr_matmat(t, &x[..t.cols], 1, &mut out[..t.rows])
                {
                    return;
                }
                t.matvec(x, out, pool)
            }
            Self::Mapped {
                model,
                idx,
                dtype,
                rows,
                cols,
                row_scale,
                col_field,
                vbit_offsets,
                repack,
            } => {
                let _ = (model, idx);
                // Every kernel below writes `rows` entries through a raw
                // pointer, so a short `out` is an out-of-bounds WRITE, not a
                // wrong answer: it scribbles on the allocator's metadata and
                // the process aborts much later, somewhere innocent
                // (`double free or corruption`, `corrupted double-linked
                // list`). The debug_assert two of the kernels carried is
                // compiled out of the release — exactly the build where it
                // matters. Fail here instead, while the caller is still on
                // the stack to be named.
                assert!(
                    out.len() >= *rows && x.len() >= *cols,
                    "matvec {rows}x{cols}: out {} (need {rows}), x {} (need {cols})",
                    out.len(),
                    x.len(),
                );
                let prism_forward =
                    crate::prism::is_forward_weight(model, &model.tensors[*idx].name);
                if *dtype == TensorDtype::Q2TiledP
                    && std::env::var("CMF_Q2TP_TRACE").as_deref() == Ok("1")
                {
                    use std::sync::atomic::{AtomicUsize, Ordering};
                    static N: AtomicUsize = AtomicUsize::new(0);
                    let n = N.fetch_add(1, Ordering::Relaxed);
                    if n < 128 {
                        eprintln!(
                            "q2tp-dispatch #{n} name={} prism={} rows={} cols={} gpu={} optin={} layer={}",
                            model.tensors[*idx].name,
                            prism_forward,
                            rows,
                            cols,
                            crate::gpu::enabled_here(),
                            crate::gpu::q2tp_gpu_opt_in(),
                            crate::gpu::cur_layer(),
                        );
                    }
                }
                // Prism stores every manifest-listed forward matrix in the
                // signed-Hadamard basis.  The q2tp WGSL path receives that
                // transformed vector and an explicit affine bit; codecs
                // without a descriptor-aware kernel remain on CPU below.
                if prism_forward {
                    let transformed = crate::prism::forward(model, &x[..*cols]);
                    match dtype {
                        TensorDtype::Q4Block => {
                            q4matvec(self.quant_bytes(), &transformed, *rows, *cols, out, pool)
                        }
                        TensorDtype::Q4Tiled => {
                            q4t_matvec(self.quant_bytes(), &transformed, *rows, *cols, out, pool)
                        }
                        TensorDtype::Q4TiledP => {
                            q4tp_matvec(self.quant_bytes(), &transformed, *rows, *cols, out, pool)
                        }
                        TensorDtype::Q2TiledP => {
                            let affine =
                                crate::prism::is_affine_target(model, &model.tensors[*idx].name);
                            if *rows * *cols >= 8_388_608
                                && crate::gpu::enabled_here()
                                && crate::gpu::q2tp_gpu_opt_in()
                            {
                                let gpu_ok = if affine {
                                    crate::gpu::q2tp_affine_matvec(
                                        model,
                                        *idx,
                                        &transformed,
                                        *rows,
                                        *cols,
                                        out,
                                    )
                                } else {
                                    crate::gpu::q2tp_matvec(
                                        model,
                                        *idx,
                                        &transformed,
                                        *rows,
                                        *cols,
                                        out,
                                    )
                                };
                                if gpu_ok {
                                    return;
                                }
                            }
                            if affine {
                                q2tp_affine_matvec(
                                    self.quant_bytes(),
                                    &transformed,
                                    *rows,
                                    *cols,
                                    out,
                                    pool,
                                )
                            } else {
                                q2tp_matvec(
                                    self.quant_bytes(),
                                    &transformed,
                                    *rows,
                                    *cols,
                                    out,
                                    pool,
                                )
                            }
                        }
                        TensorDtype::Q1 | TensorDtype::Q1G => bin_matvec(
                            self.bin_w().expect("binary dtype"),
                            &transformed,
                            *rows,
                            *cols,
                            out,
                            pool,
                        ),
                        TensorDtype::Q1T => {
                            q1t_matvec(self.quant_bytes(), &transformed, *rows, *cols, out, pool)
                        }
                        TensorDtype::Mxfp4 => {
                            mxfp4::matvec(self.quant_bytes(), &transformed, *rows, *cols, out, pool)
                        }
                        TensorDtype::Nvfp4 => {
                            nvfp4::matvec(self.quant_bytes(), &transformed, *rows, *cols, out, pool)
                        }
                        TensorDtype::Vbit | TensorDtype::VbitRo => vbitmatvec(
                            self.quant_bytes(),
                            vbit_offsets,
                            &transformed,
                            *rows,
                            *cols,
                            out,
                            pool,
                        ),
                        TensorDtype::F16 => {
                            f16_matvec(self.quant_bytes(), &transformed, *rows, *cols, out, pool)
                        }
                        TensorDtype::Q8Row | TensorDtype::Q8_2f => qmatvec(
                            self.quant_bytes(),
                            repack,
                            row_scale,
                            &transformed,
                            col_field,
                            *dtype,
                            *rows,
                            *cols,
                            out,
                            pool,
                        ),
                        _ => unreachable!("unsupported mapped Prism dtype {dtype:?}"),
                    }
                    return;
                }
                if *dtype == TensorDtype::F16 {
                    f16_matvec(self.quant_bytes(), &f16_input(x, col_field), *rows, *cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q4Block {
                    // GPU route (wgpu q4b kernel) for large q4_block matvecs —
                    // gives NVIDIA/AMD/Intel q4 models a GPU path. Probe keeps
                    // the winner; Metal returns false → the CPU kernel below.
                    if *rows * *cols >= 8_388_608 && crate::gpu::enabled_here() {
                        let t0 = std::time::Instant::now();
                        match crate::gpu::probe_arm(crate::gpu::OpClass::Matvec) {
                            crate::gpu::ProbeArm::Gpu => {
                                if crate::gpu::q4b_matvec(model, *idx, x, *rows, *cols, out) {
                                    crate::gpu::probe_record(
                                        crate::gpu::OpClass::Matvec,
                                        true,
                                        t0.elapsed(),
                                    );
                                    return;
                                }
                            }
                            crate::gpu::ProbeArm::CpuTimed => {
                                q4matvec(self.quant_bytes(), x, *rows, *cols, out, pool);
                                crate::gpu::probe_record(
                                    crate::gpu::OpClass::Matvec,
                                    false,
                                    t0.elapsed(),
                                );
                                return;
                            }
                            crate::gpu::ProbeArm::Cpu => {}
                        }
                    }
                    q4matvec(self.quant_bytes(), x, *rows, *cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q4Tiled {
                    // GPU route for large q4t matvecs — the lm_head class,
                    // same shape as the q4tp arm below. The probe keeps the
                    // winner; a backend without the kernel refuses and the
                    // CPU path stays.
                    if *rows * *cols >= 8_388_608 && crate::gpu::enabled_here() {
                        let t0 = std::time::Instant::now();
                        let cls = crate::gpu::matvec_class(*rows, *cols);
                        match crate::gpu::probe_arm(cls) {
                            crate::gpu::ProbeArm::Gpu => {
                                if crate::gpu::q4t_matvec(model, *idx, x, *rows, *cols, out) {
                                    crate::gpu::probe_record(cls, true, t0.elapsed());
                                    return;
                                }
                            }
                            crate::gpu::ProbeArm::CpuTimed => {
                                q4t_matvec(self.quant_bytes(), x, *rows, *cols, out, pool);
                                crate::gpu::probe_record(cls, false, t0.elapsed());
                                return;
                            }
                            crate::gpu::ProbeArm::Cpu => {}
                        }
                    }
                    q4t_matvec(self.quant_bytes(), x, *rows, *cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q4TiledP {
                    // GPU route for large q4tp matvecs — the lm_head class.
                    // On a q4tp checkpoint the head is the biggest single
                    // host matvec left in the decode step, and the batched
                    // kernel at b=1 already exists on both backends. Probe
                    // keeps the winner, same as q4_block above.
                    if *rows * *cols >= 8_388_608 && crate::gpu::enabled_here() {
                        let t0 = std::time::Instant::now();
                        let cls = crate::gpu::matvec_class(*rows, *cols);
                        match crate::gpu::probe_arm(cls) {
                            crate::gpu::ProbeArm::Gpu => {
                                if crate::gpu::q4tp_matvec(model, *idx, x, *rows, *cols, out) {
                                    crate::gpu::probe_record(cls, true, t0.elapsed());
                                    return;
                                }
                            }
                            crate::gpu::ProbeArm::CpuTimed => {
                                q4tp_matvec(self.quant_bytes(), x, *rows, *cols, out, pool);
                                crate::gpu::probe_record(cls, false, t0.elapsed());
                                return;
                            }
                            crate::gpu::ProbeArm::Cpu => {}
                        }
                    }
                    q4tp_matvec(self.quant_bytes(), x, *rows, *cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q2TiledP {
                    q2tp_matvec(self.quant_bytes(), x, *rows, *cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Mxfp4 {
                    self.mxfp4_matvec(x, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Nvfp4 {
                    nvfp4::matvec(self.quant_bytes(), x, *rows, *cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q1 || *dtype == TensorDtype::Q1G {
                    // GPU route for large q1 matvecs (out_proj / lm_head
                    // class): the CPU q1 kernel is load-port-bound at
                    // ~4 GB/s/core, the GPU one is bandwidth-bound — the
                    // probe measures both arms and keeps the winner.
                    let w = self.bin_w().expect("binary dtype");
                    if *rows * *cols >= 8_388_608 && crate::gpu::enabled_here() {
                        let t0 = std::time::Instant::now();
                        let arm = if crate::gpu::q1_force() {
                            crate::gpu::ProbeArm::Gpu
                        } else {
                            crate::gpu::probe_arm(crate::gpu::OpClass::Matvec)
                        };
                        match arm {
                            crate::gpu::ProbeArm::Gpu => {
                                let ok = if *dtype == TensorDtype::Q1G {
                                    crate::gpu::q1g_matvec(model, *idx, x, *rows, *cols, out)
                                } else {
                                    crate::gpu::q1_matvec(model, *idx, x, *rows, *cols, out)
                                };
                                if ok {
                                    crate::gpu::probe_record(
                                        crate::gpu::OpClass::Matvec,
                                        true,
                                        t0.elapsed(),
                                    );
                                    return;
                                }
                            }
                            crate::gpu::ProbeArm::CpuTimed => {
                                bin_matvec(w, x, *rows, *cols, out, pool);
                                crate::gpu::probe_record(
                                    crate::gpu::OpClass::Matvec,
                                    false,
                                    t0.elapsed(),
                                );
                                return;
                            }
                            crate::gpu::ProbeArm::Cpu => {}
                        }
                    }
                    bin_matvec(w, x, *rows, *cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q1T {
                    // GPU route for large q1t matvecs: the ternary BASE dot runs
                    // on the GPU (load-port-bound on CPU, like q1), then the
                    // sparse overlay is added on the CPU. Probe keeps the winner.
                    if *rows * *cols >= 8_388_608 && crate::gpu::enabled_here() {
                        let t0 = std::time::Instant::now();
                        match crate::gpu::probe_arm(crate::gpu::OpClass::Matvec) {
                            crate::gpu::ProbeArm::Gpu => {
                                if crate::gpu::q1t_matvec(model, *idx, x, *rows, *cols, out) {
                                    q1t_add_overlay(self.quant_bytes(), x, *rows, *cols, out, pool);
                                    crate::gpu::probe_record(
                                        crate::gpu::OpClass::Matvec,
                                        true,
                                        t0.elapsed(),
                                    );
                                    return;
                                }
                            }
                            crate::gpu::ProbeArm::CpuTimed => {
                                q1t_matvec(self.quant_bytes(), x, *rows, *cols, out, pool);
                                crate::gpu::probe_record(
                                    crate::gpu::OpClass::Matvec,
                                    false,
                                    t0.elapsed(),
                                );
                                return;
                            }
                            crate::gpu::ProbeArm::Cpu => {}
                        }
                    }
                    q1t_matvec(self.quant_bytes(), x, *rows, *cols, out, pool);
                    return;
                }
                if matches!(dtype, TensorDtype::Vbit | TensorDtype::VbitRo) {
                    vbitmatvec(self.quant_bytes(), vbit_offsets, x, *rows, *cols, out, pool);
                    return;
                }
                let xs = prescale(x, col_field, *dtype);
                // D5: large q8 matrices (lm_head-class) — hybrid
                // CPU∥GPU: split the rows, both sides compute
                // SIMULTANEOUSLY (same math, shared prescale).
                // GPU share: CMF_GPU_SPLIT (0..1, default 0.5).
                if *rows >= crate::gpu::min_rows()
                    && matches!(dtype, TensorDtype::Q8Row | TensorDtype::Q8_2f)
                    && gpu_lmhead_enabled()
                    && crate::gpu::enabled_here()
                {
                    // Runtime probe: alternate the hybrid against the
                    // pure-CPU matvec, keep whichever is faster HERE.
                    let t0 = std::time::Instant::now();
                    match crate::gpu::probe_arm(crate::gpu::OpClass::Matvec) {
                        crate::gpu::ProbeArm::Gpu => {}
                        crate::gpu::ProbeArm::CpuTimed => {
                            qmatvec(
                                self.quant_bytes(),
                                repack,
                                row_scale,
                                x,
                                col_field,
                                *dtype,
                                *rows,
                                *cols,
                                out,
                                pool,
                            );
                            crate::gpu::probe_record(
                                crate::gpu::OpClass::Matvec,
                                false,
                                t0.elapsed(),
                            );
                            return;
                        }
                        crate::gpu::ProbeArm::Cpu => {
                            qmatvec(
                                self.quant_bytes(),
                                repack,
                                row_scale,
                                x,
                                col_field,
                                *dtype,
                                *rows,
                                *cols,
                                out,
                                pool,
                            );
                            return;
                        }
                    }
                    let frac = gpu_split_frac();
                    let cpu_rows = ((*rows as f32) * (1.0 - frac)) as usize;
                    let (out_cpu, out_gpu) = out.split_at_mut(cpu_rows);
                    let bytes = self.quant_bytes();
                    let ok = std::thread::scope(|sc| {
                        let g = sc.spawn(|| {
                            crate::gpu::q8_matvec_range(
                                model,
                                *idx,
                                cpu_rows,
                                &row_scale[cpu_rows..],
                                &xs,
                                *rows - cpu_rows,
                                *cols,
                                out_gpu,
                            )
                        });
                        if cpu_rows > 0 {
                            // Repack prefix covers the full groups of the
                            // CPU half (the split starts at row 0).
                            let rep_cpu = if repack.is_empty() {
                                &[][..]
                            } else {
                                &repack[..(cpu_rows / 4) * 4 * *cols]
                            };
                            qmatvec(
                                &bytes[..cpu_rows * *cols],
                                rep_cpu,
                                &row_scale[..cpu_rows],
                                x,
                                col_field,
                                *dtype,
                                cpu_rows,
                                *cols,
                                out_cpu,
                                pool,
                            );
                        }
                        g.join().unwrap_or(false)
                    });
                    if ok {
                        crate::gpu::probe_record(crate::gpu::OpClass::Matvec, true, t0.elapsed());
                        return;
                    }
                    // GPU failed — CPU finishes its half (rows rebased —
                    // group offsets don't line up, mmap layout only).
                    qmatvec(
                        &bytes[cpu_rows * *cols..(*rows) * *cols],
                        &[],
                        &row_scale[cpu_rows..],
                        x,
                        col_field,
                        *dtype,
                        *rows - cpu_rows,
                        *cols,
                        out_gpu,
                        pool,
                    );
                    return;
                }
                qmatvec(
                    self.quant_bytes(),
                    repack,
                    row_scale,
                    x,
                    col_field,
                    *dtype,
                    *rows,
                    *cols,
                    out,
                    pool,
                );
            }
        }
    }

    /// Fused two-input matvec (MTP verify pair): weights streamed once.
    pub fn matvec2(
        &self,
        x1: &[f32],
        x2: &[f32],
        o1: &mut [f32],
        o2: &mut [f32],
        pool: Option<&Pool>,
    ) {
        if self.exact_cpu_default() {
            return float_activations_scope(|| self.matvec2(x1, x2, o1, o2, pool));
        }
        match self {
            Self::F32 { data, .. } => matvec_rows2(pool, data, x1, x2, o1, o2),
            Self::Blr(_) => {
                self.matvec(x1, o1, pool);
                self.matvec(x2, o2, pool);
            }
            Self::Mapped {
                model,
                idx,
                dtype,
                rows,
                cols,
                row_scale,
                col_field,
                vbit_offsets,
                ..
            } => {
                if crate::prism::is_forward_weight(model, &model.tensors[*idx].name) {
                    let tx1 = crate::prism::forward(model, &x1[..*cols]);
                    let tx2 = crate::prism::forward(model, &x2[..*cols]);
                    match dtype {
                        TensorDtype::Q4Block => {
                            q4matvec2(self.quant_bytes(), &tx1, &tx2, *rows, *cols, o1, o2, pool)
                        }
                        TensorDtype::Q4Tiled => {
                            q4t_matvec2(self.quant_bytes(), &tx1, &tx2, *rows, *cols, o1, o2, pool)
                        }
                        TensorDtype::Q4TiledP => {
                            q4tp_matvec2(self.quant_bytes(), &tx1, &tx2, *rows, *cols, o1, o2, pool)
                        }
                        TensorDtype::Q2TiledP => {
                            if crate::prism::is_affine_target(model, &model.tensors[*idx].name) {
                                q2tp_affine_matvec2(
                                    self.quant_bytes(),
                                    &tx1,
                                    &tx2,
                                    *rows,
                                    *cols,
                                    o1,
                                    o2,
                                    pool,
                                )
                            } else {
                                q2tp_matvec2(
                                    self.quant_bytes(),
                                    &tx1,
                                    &tx2,
                                    *rows,
                                    *cols,
                                    o1,
                                    o2,
                                    pool,
                                )
                            }
                        }
                        TensorDtype::Q1 | TensorDtype::Q1G => bin_matvec2(
                            self.bin_w().expect("binary dtype"),
                            &tx1,
                            &tx2,
                            *rows,
                            *cols,
                            o1,
                            o2,
                            pool,
                        ),
                        TensorDtype::Q1T => {
                            q1t_matvec2(self.quant_bytes(), &tx1, &tx2, *rows, *cols, o1, o2, pool)
                        }
                        TensorDtype::Nvfp4 => nvfp4::matvec2(
                            self.quant_bytes(),
                            &tx1,
                            &tx2,
                            *rows,
                            *cols,
                            o1,
                            o2,
                            pool,
                        ),
                        TensorDtype::Mxfp4 => mxfp4::matvec2(
                            self.quant_bytes(),
                            &tx1,
                            &tx2,
                            *rows,
                            *cols,
                            o1,
                            o2,
                            pool,
                        ),
                        TensorDtype::Vbit | TensorDtype::VbitRo => vbitmatvec2(
                            self.quant_bytes(),
                            vbit_offsets,
                            &tx1,
                            &tx2,
                            *rows,
                            *cols,
                            o1,
                            o2,
                            pool,
                        ),
                        TensorDtype::Q8Row | TensorDtype::Q8_2f => qmatvec2(
                            self.quant_bytes(),
                            row_scale,
                            &tx1,
                            &tx2,
                            col_field,
                            *dtype,
                            *rows,
                            *cols,
                            o1,
                            o2,
                            pool,
                        ),
                        _ => unreachable!("unsupported mapped Prism dtype {dtype:?}"),
                    }
                    return;
                }
                if *dtype == TensorDtype::Q4Block {
                    q4matvec2(self.quant_bytes(), x1, x2, *rows, *cols, o1, o2, pool);
                    return;
                }
                if *dtype == TensorDtype::Q4Tiled {
                    q4t_matvec2(self.quant_bytes(), x1, x2, *rows, *cols, o1, o2, pool);
                    return;
                }
                if *dtype == TensorDtype::Q4TiledP {
                    q4tp_matvec2(self.quant_bytes(), x1, x2, *rows, *cols, o1, o2, pool);
                    return;
                }
                if *dtype == TensorDtype::Q2TiledP {
                    q2tp_matvec2(self.quant_bytes(), x1, x2, *rows, *cols, o1, o2, pool);
                    return;
                }
                if *dtype == TensorDtype::F16 {
                    let (x1, x2) = (f16_input(x1, col_field), f16_input(x2, col_field));
                    f16_matvec2(self.quant_bytes(), &x1, &x2, *rows, *cols, o1, o2, pool);
                    return;
                }
                if *dtype == TensorDtype::Mxfp4 {
                    mxfp4::matvec2(self.quant_bytes(), x1, x2, *rows, *cols, o1, o2, pool);
                    return;
                }
                if *dtype == TensorDtype::Nvfp4 {
                    nvfp4::matvec2(self.quant_bytes(), x1, x2, *rows, *cols, o1, o2, pool);
                    return;
                }
                if let Some(w) = self.bin_w() {
                    bin_matvec2(w, x1, x2, *rows, *cols, o1, o2, pool);
                    return;
                }
                if *dtype == TensorDtype::Q1T {
                    // Fused ternary pair: one row pass, the register
                    // unpack shared across both streams on ARM. (Q1T
                    // lacks a row_scale array — scales live inline in
                    // the tiles — so it must not fall through to the
                    // q8 qmatvec2 below.)
                    q1t_matvec2(self.quant_bytes(), x1, x2, *rows, *cols, o1, o2, pool);
                    return;
                }
                if matches!(dtype, TensorDtype::Vbit | TensorDtype::VbitRo) {
                    vbitmatvec2(
                        self.quant_bytes(),
                        vbit_offsets,
                        x1,
                        x2,
                        *rows,
                        *cols,
                        o1,
                        o2,
                        pool,
                    );
                    return;
                }
                qmatvec2(
                    self.quant_bytes(),
                    row_scale,
                    x1,
                    x2,
                    col_field,
                    *dtype,
                    *rows,
                    *cols,
                    o1,
                    o2,
                    pool,
                );
            }
        }
    }
}

impl QTensor {
    /// Batched matvec (prefill-GEMM): xs — row-major [b, cols],
    /// out — row-major [b, rows]. Element-wise semantics are IDENTICAL
    /// to b matvec calls (same dot kernels in the same order); the win —
    /// the weight row streams from DRAM once per batch, not b times.
    /// `(model, index)` when this is a memory-mapped q4tp tensor — the
    /// identity a device-resident chain needs to hand `tp_matmat` the
    /// weight without going through this struct's own dispatch.
    pub fn q4tp_mapped(&self) -> Option<(&std::sync::Arc<CmfModel>, usize)> {
        if self.has_prism_contract() {
            return None;
        }
        match self {
            Self::Mapped {
                model, idx, dtype, ..
            } if *dtype == TensorDtype::Q4TiledP => Some((model, *idx)),
            _ => None,
        }
    }

    /// `matmat` with the device's dense-plane product tried first, past the
    /// probe (CUDA: `h3_matmat`, the codec's plane cached on the card): for a
    /// stack whose every weight is touched once a forward (a detector), where
    /// the probe never sees a warm weight and keeps the host.
    pub fn matmat_dev(&self, xs_all: &[f32], b: usize, out: &mut [f32], pool: Option<&Pool>) {
        if b >= 8
            && b * self.rows() * self.cols() >= 1 << 24
            && crate::gpu::enabled_here()
            && let Self::Mapped { model, idx, .. } = self
            && crate::gpu::plane_matmat(model, *idx, &xs_all[..b * self.cols()], b, self.rows(), self.cols(), &mut out[..b * self.rows()])
        {
            return;
        }
        self.matmat(xs_all, b, out, pool)
    }

    /// `CMF_CUDA_MM_VERIFY=1`: a device product against f32 rows of the same
    /// weight (and the host's own q4tp product), the first three calls of a
    /// tensor and every 50th after — printed when the device is off by 1e-3.
    fn verify_product(&self, name: &str, xs: &[f32], b: usize, dev: &[f32], pool: Option<&Pool>) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CALLS: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> = std::sync::Mutex::new(None);
        static BAD: AtomicU64 = AtomicU64::new(0);
        let k = {
            let mut m = CALLS.lock().unwrap();
            let e = m.get_or_insert_with(Default::default).entry(name.to_string()).or_insert(0);
            *e += 1;
            *e
        };
        if k > 3 && k % 50 != 0 {
            return;
        }
        let (rows, cols) = (self.rows(), self.cols());
        let mut exact = vec![0f32; b * rows];
        let mut w = vec![0f32; cols];
        for r in 0..rows {
            self.row_f32(r, &mut w);
            for bi in 0..b {
                let x = &xs[bi * cols..(bi + 1) * cols];
                exact[bi * rows + r] = w.iter().zip(x).map(|(a, c)| (*a as f64) * (*c as f64)).sum::<f64>() as f32;
            }
        }
        let mut host = vec![0f32; b * rows];
        q4tp_matmat(self.quant_bytes(), xs, b, rows, cols, &mut host, pool);
        let rel = |a: &[f32]| {
            let d: f64 = a.iter().zip(&exact).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
            let n: f64 = exact.iter().map(|y| (*y as f64).powi(2)).sum();
            (d / n.max(1e-30)).sqrt()
        };
        let (rd, rh) = (rel(&dev[..b * rows]), rel(&host));
        if rd > 1e-3 {
            let bad = BAD.fetch_add(1, Ordering::Relaxed) + 1;
            eprintln!("cuda mm verify #{bad}: {name} b={b} {rows}x{cols} call {k}: device rel {rd:.3e}, host q4tp rel {rh:.3e}");
        } else if k <= 1 {
            eprintln!("cuda mm verify ok: {name} b={b} {rows}x{cols}: device rel {rd:.3e}, host q4tp rel {rh:.3e}");
        }
    }

    pub fn matmat(&self, xs_all: &[f32], b: usize, out: &mut [f32], pool: Option<&Pool>) {
        if self.exact_cpu_default() {
            return float_activations_scope(|| self.matmat(xs_all, b, out, pool));
        }
        let cols = self.cols();
        let rows = self.rows();
        debug_assert_eq!(xs_all.len(), b * cols);
        debug_assert_eq!(out.len(), b * rows);
        let _prof = crate::cpuprof::time(crate::cpuprof::Slot::Matmat);
        // GPTQ calibration: fold this layer's inputs into its Hessian. Only
        // Mapped tensors carry a directory name; the check is a relaxed
        // atomic load, free when not calibrating.
        if crate::gptq_capture::capturing() {
            if let Self::Mapped { model, idx, .. } = self {
                crate::gptq_capture::accumulate(&model.tensors[*idx].name, xs_all, b, cols);
            }
            if let Self::Blr(t) = self {
                crate::gptq_capture::accumulate(t.name(), xs_all, b, cols);
            }
        }
        match self {
            Self::Blr(t) => {
                if crate::gpu::enabled_here()
                    && crate::blr::gpu_wanted()
                    && crate::gpu::blr_matmat(t, &xs_all[..b * cols], b, &mut out[..b * rows])
                {
                    return;
                }
                t.matmat(xs_all, b, out, pool)
            }
            Self::F32 { data, .. } => {
                if crate::f32_backend::matmat(data, xs_all, b, rows, cols, out) {
                    return;
                }
                let out_addr = SendMut(out.as_mut_ptr());
                // Over the batch, four positions a row at a time: four
                // independent chains, each still summing j = 0..cols in the
                // scalar order (bit-identical to the one-at-a-time loop and
                // to `matvec_rows`). The batch is the wide axis of a prefill;
                // the rows may be few (Spark-X2.5's 16-row g_proj spent
                // 17 ms a layer here split over its rows).
                let kernel = |start: usize, end: usize, r0: usize, r1: usize| {
                    let mut bi = start;
                    while bi < end {
                        let n = (end - bi).min(4);
                        for o in r0..r1 {
                            let row = &data[o * cols..(o + 1) * cols];
                            if n == 4 {
                                let x = |k: usize| &xs_all[(bi + k) * cols..(bi + k + 1) * cols];
                                let (x0, x1, x2, x3) = (x(0), x(1), x(2), x(3));
                                let (mut a0, mut a1, mut a2, mut a3) = (0f32, 0f32, 0f32, 0f32);
                                for j in 0..cols {
                                    let w = row[j];
                                    a0 += w * x0[j];
                                    a1 += w * x1[j];
                                    a2 += w * x2[j];
                                    a3 += w * x3[j];
                                }
                                for (k, acc) in [a0, a1, a2, a3].into_iter().enumerate() {
                                    unsafe { *out_addr.at((bi + k) * rows + o) = acc };
                                }
                            } else {
                                for k in 0..n {
                                    let x = &xs_all[(bi + k) * cols..(bi + k + 1) * cols];
                                    let mut acc = 0f32;
                                    for j in 0..cols {
                                        acc += row[j] * x[j];
                                    }
                                    unsafe { *out_addr.at((bi + k) * rows + o) = acc };
                                }
                            }
                        }
                        bi += n;
                    }
                };
                match pool {
                    // A chunk shorter than 256 positions (every prefill
                    // chunk on a Mac) left the whole GEMM on one core: an
                    // f16 CherryPit-1.2-2B scored 512 tokens in minutes.
                    // Split the output rows instead; every element keeps
                    // its own chain, so the result is bit-identical.
                    Some(pool) if b < 256 && rows >= 256 => {
                        pool.run_rows(rows, &|r0, r1| kernel(0, b, r0, r1))
                    }
                    _ => dispatch_rows(pool, b, &|s, e| kernel(s, e, 0, rows)),
                }
            }
            Self::Mapped {
                model,
                idx,
                dtype,
                row_scale,
                col_field,
                vbit_offsets,
                ..
            } => {
                if crate::prism::is_forward_weight(model, &model.tensors[*idx].name) {
                    let mut transformed = Vec::with_capacity(xs_all.len());
                    for bi in 0..b {
                        transformed.extend_from_slice(&crate::prism::forward(
                            model,
                            &xs_all[bi * cols..(bi + 1) * cols],
                        ));
                    }
                    match dtype {
                        TensorDtype::Q4Block => {
                            q4matmat(self.quant_bytes(), &transformed, b, rows, cols, out, pool)
                        }
                        TensorDtype::Q4Tiled => {
                            q4t_matmat(self.quant_bytes(), &transformed, b, rows, cols, out, pool)
                        }
                        TensorDtype::Q4TiledP => {
                            q4tp_matmat(self.quant_bytes(), &transformed, b, rows, cols, out, pool)
                        }
                        TensorDtype::Q2TiledP => {
                            let affine =
                                crate::prism::is_affine_target(model, &model.tensors[*idx].name);
                            // Affine Prism Q2TP has a descriptor-aware GPU
                            // kernel for short/tail batches too.  Unlike the
                            // ordinary Q2TP path, don't force b<32 back to a
                            // scalar CPU matmat: prefill chunks and the final
                            // tail both need to stay on the tested GPU arm.
                            let gpu_batch_ok = if affine {
                                b >= 2
                            } else {
                                b >= 32 && b * rows * cols >= 128_000_000
                            };
                            if gpu_batch_ok
                                && cols % 32 == 0
                                && crate::gpu::enabled_here()
                                && crate::gpu::q2tp_gpu_opt_in()
                            {
                                let gpu_ok = if affine {
                                    crate::gpu::q2tp_affine_matmat(
                                        model,
                                        *idx,
                                        &transformed,
                                        b,
                                        rows,
                                        cols,
                                        out,
                                    )
                                } else {
                                    crate::gpu::q2tp_matmat(
                                        model,
                                        *idx,
                                        &transformed,
                                        b,
                                        rows,
                                        cols,
                                        out,
                                    )
                                };
                                if gpu_ok {
                                    return;
                                }
                            }
                            // A one-token Prism decode is the other short
                            // case.  Use the descriptor-aware matvec kernel
                            // before falling back to the exact CPU path.
                            if affine
                                && b == 1
                                && cols % 32 == 0
                                && crate::gpu::enabled_here()
                                && crate::gpu::q2tp_gpu_opt_in()
                                && crate::gpu::q2tp_affine_matvec(
                                    model,
                                    *idx,
                                    &transformed[..cols],
                                    rows,
                                    cols,
                                    &mut out[..rows],
                                )
                            {
                                return;
                            }
                            if affine {
                                q2tp_affine_matmat(
                                    self.quant_bytes(),
                                    &transformed,
                                    b,
                                    rows,
                                    cols,
                                    out,
                                    pool,
                                )
                            } else {
                                q2tp_matmat(
                                    self.quant_bytes(),
                                    &transformed,
                                    b,
                                    rows,
                                    cols,
                                    out,
                                    pool,
                                )
                            }
                        }
                        TensorDtype::Q1 | TensorDtype::Q1G => bin_matmat(
                            self.bin_w().expect("binary dtype"),
                            &transformed,
                            b,
                            rows,
                            cols,
                            out,
                            pool,
                        ),
                        TensorDtype::Q1T => {
                            q1t_matmat(self.quant_bytes(), &transformed, b, rows, cols, out, pool)
                        }
                        TensorDtype::Mxfp4 => {
                            mxfp4::matmat(self.quant_bytes(), &transformed, b, rows, cols, out, pool)
                        }
                        TensorDtype::Nvfp4 => {
                            nvfp4::matmat(self.quant_bytes(), &transformed, b, rows, cols, out, pool)
                        }
                        TensorDtype::Vbit | TensorDtype::VbitRo => vbitmatmat(
                            self.quant_bytes(),
                            vbit_offsets,
                            &transformed,
                            b,
                            rows,
                            cols,
                            out,
                            pool,
                        ),
                        TensorDtype::F16 => {
                            f16_matmat(self.quant_bytes(), &transformed, b, rows, cols, out, pool)
                        }
                        TensorDtype::Q8Row | TensorDtype::Q8_2f => {
                            let pre: Vec<std::borrow::Cow<'_, [f32]>> = (0..b)
                                .map(|bi| {
                                    prescale(
                                        &transformed[bi * cols..(bi + 1) * cols],
                                        col_field,
                                        *dtype,
                                    )
                                })
                                .collect();
                            qmatmat(self.quant_bytes(), row_scale, &pre, rows, cols, out, pool)
                        }
                        _ => unreachable!("unsupported mapped Prism dtype {dtype:?}"),
                    }
                    return;
                }
                if *dtype == TensorDtype::F16 {
                    f16_matmat(self.quant_bytes(), &f16_input(xs_all, col_field), b, rows, cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q4Block {
                    q4matmat(self.quant_bytes(), xs_all, b, rows, cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Mxfp4 {
                    self.mxfp4_matmat(xs_all, b, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Nvfp4 {
                    nvfp4::matmat(self.quant_bytes(), xs_all, b, rows, cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q4TiledP {
                    // GPU batched q4tp GEMM (dequant + f32nt mul_mm on the
                    // device); the probe keeps whichever beats the CPU arm.
                    // Narrow (prompt-encode) and wide (DiT) batches probe
                    // as separate classes — the regimes have opposite
                    // winners and one shared verdict locked the wrong arm.
                    // Kill switch (gpu::mm_kill): one grossly slow GPU op
                    // (a fair-condition op is ≤~100 ms even at 1024px)
                    // means the device is contended by another process
                    // (e.g. a simulator) — verdicts are per-process, so
                    // without the bail the whole render crawls behind
                    // someone else's queue.
                    // Row-exact batches stay on the host: the device GEMM
                    // is an f32 dequant-sgemm, not the host matvec's sum.
                    //
                    // The native CUDA backend takes every batch of a large
                    // matrix, however narrow, and is not arbitrated against
                    // the host: its plane is built on the card from the
                    // codec's bytes in tens of milliseconds, where a wgpu
                    // weight has an upload to amortise and a narrow batch
                    // tiles badly. A decode-narrow batch (under 8 rows)
                    // takes it only while the plane is cached or fits
                    // without evicting another: a stack larger than the
                    // cache would otherwise rebuild every plane every token
                    // (MiniMax-Music-3's AR at batch 2: 6.4 s a frame).
                    if crate::gpu::cuda_active()
                        && b >= 2
                        && rows * cols >= (1 << 20)
                        && cols % 32 == 0
                        && !row_exact()
                        && crate::gpu::enabled_here()
                    {
                        if let Self::Mapped { model, idx, .. } = self {
                            if (b >= 8 || crate::gpu::cuda_plane_fits(model, *idx))
                                && crate::gpu::q4tp_matmat(model, *idx, xs_all, b, rows, cols, out)
                            {
                                if cuda_mm_verify() {
                                    self.verify_product(&model.tensors[*idx].name, xs_all, b, out, pool);
                                }
                                return;
                            }
                        }
                    }
                    if b >= 32
                        && b * rows * cols >= 128_000_000
                        && cols % 32 == 0
                        && !row_exact()
                        && !crate::gpu::mm_killed()
                        && crate::gpu::enabled_here()
                    {
                        let class = if b >= 128 {
                            crate::gpu::OpClass::MatmatWide
                        } else {
                            crate::gpu::OpClass::Matmat
                        };
                        if let Self::Mapped { model, idx, .. } = self {
                            // In-process A/B (`CMF_MM_AB=1`). Three
                            // wall-clock A/Bs on a shared stand disagreed
                            // with each other by 25% on the same change,
                            // because the machine drifts between processes
                            // and interleaving whole renders does not fix
                            // that. Here both arms run back to back on the
                            // SAME data inside one call, so whatever the
                            // machine is doing, it does to both — and the
                            // disagreement between their outputs falls out
                            // for free. Doubles the work; a diagnostic,
                            // not a mode.
                            if crate::mm_ab::on() {
                                let mut g = vec![0f32; b * rows];
                                let t = std::time::Instant::now();
                                let took = crate::gpu::q4tp_matmat(
                                    model, *idx, xs_all, b, rows, cols, &mut g,
                                );
                                let dg = t.elapsed();
                                let t = std::time::Instant::now();
                                q4tp_matmat(self.quant_bytes(), xs_all, b, rows, cols, out, pool);
                                let dc = t.elapsed();
                                crate::mm_ab::record(b, rows, cols, took, dg, dc, &g, out);
                                return;
                            }
                            let t0 = std::time::Instant::now();
                            // A cold call takes the device arm: its sample
                            // is discarded either way, and the upload is
                            // what the next step needs.
                            let resident = crate::gpu::weight_is_resident(model, *idx);
                            match crate::gpu::probe_arm_cold_prefers_gpu(class, resident) {
                                crate::gpu::ProbeArm::Gpu => {
                                    if crate::gpu::q4tp_matmat(
                                        model, *idx, xs_all, b, rows, cols, out,
                                    ) {
                                        let el = t0.elapsed();
                                        // Work-proportional budget: ~8× the
                                        // fair-device estimate (+20 ms slack).
                                        // An absolute cap missed the worst
                                        // case — contended ops sit at
                                        // 100–240 ms each and still bury a
                                        // render whose fair op is 3–9 ms.
                                        // Cold ops (first PSO build, buffer
                                        // alloc) are exempt: a one-off
                                        // ~50 ms compile is not contention.
                                        let flops = 2.0 * b as f64 * rows as f64 * cols as f64;
                                        let budget = std::time::Duration::from_secs_f64(
                                            flops / 1.5e12 * 8.0 + 0.020,
                                        );
                                        crate::gpu::mm_budget_check(
                                            "q4tp matmat",
                                            el,
                                            budget,
                                            crate::gpu::probe_was_cold() || !resident,
                                        );
                                        crate::gpu::probe_record(class, true, el);
                                        return;
                                    }
                                }
                                crate::gpu::ProbeArm::CpuTimed => {
                                    q4tp_matmat(
                                        self.quant_bytes(),
                                        xs_all,
                                        b,
                                        rows,
                                        cols,
                                        out,
                                        pool,
                                    );
                                    crate::gpu::probe_record(class, false, t0.elapsed());
                                    return;
                                }
                                crate::gpu::ProbeArm::Cpu => {}
                            }
                        }
                    }
                    q4tp_matmat(self.quant_bytes(), xs_all, b, rows, cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q2TiledP {
                    // Same device arm as q4tp, behind the same probe:
                    // the planes differ, the dispatch does not. Without
                    // this a q2tp file ran its widest projections on the
                    // host while the 4-bit one had the card, which is a
                    // codec paying for its size twice.
                    if b >= 32
                        && b * rows * cols >= 128_000_000
                        && cols % 32 == 0
                        && !crate::gpu::mm_killed()
                        && crate::gpu::enabled_here()
                    {
                        let class = if b >= 128 {
                            crate::gpu::OpClass::MatmatWide
                        } else {
                            crate::gpu::OpClass::Matmat
                        };
                        if let Self::Mapped { model, idx, .. } = self {
                            let t0 = std::time::Instant::now();
                            match crate::gpu::probe_arm(class) {
                                crate::gpu::ProbeArm::Gpu => {
                                    if crate::gpu::q2tp_matmat(
                                        model, *idx, xs_all, b, rows, cols, out,
                                    ) {
                                        crate::gpu::probe_record(class, true, t0.elapsed());
                                        return;
                                    }
                                }
                                crate::gpu::ProbeArm::CpuTimed => {
                                    q2tp_matmat(
                                        self.quant_bytes(),
                                        xs_all,
                                        b,
                                        rows,
                                        cols,
                                        out,
                                        pool,
                                    );
                                    crate::gpu::probe_record(class, false, t0.elapsed());
                                    return;
                                }
                                crate::gpu::ProbeArm::Cpu => {}
                            }
                        }
                    }
                    // Without a host arm a q2tp tensor falls through to
                    // the q8 fallback, which reads it at one BYTE per
                    // weight — a 2x overrun that killed pool workers
                    // mid-prefill while the dispatcher waited forever.
                    q2tp_matmat(self.quant_bytes(), xs_all, b, rows, cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q4Tiled {
                    // GPU batched q4t GEMM (dequant + f32nt mul_mm on the
                    // device); the probe keeps whichever beats the CPU arm.
                    // Narrow (prompt-encode) and wide (DiT) batches probe
                    // as separate classes — the regimes have opposite
                    // winners and one shared verdict locked the wrong arm.
                    // Kill switch (gpu::mm_kill): one grossly slow GPU op
                    // (a fair-condition op is ≤~100 ms even at 1024px)
                    // means the device is contended by another process
                    // (e.g. a simulator) — verdicts are per-process, so
                    // without the bail the whole render crawls behind
                    // someone else's queue.
                    if b >= 32
                        && b * rows * cols >= 128_000_000
                        && cols % 32 == 0
                        && !crate::gpu::mm_killed()
                        && crate::gpu::enabled_here()
                    {
                        let class = if b >= 128 {
                            crate::gpu::OpClass::MatmatWide
                        } else {
                            crate::gpu::OpClass::Matmat
                        };
                        if let Self::Mapped { model, idx, .. } = self {
                            let t0 = std::time::Instant::now();
                            match crate::gpu::probe_arm(class) {
                                crate::gpu::ProbeArm::Gpu => {
                                    if crate::gpu::q4t_matmat(
                                        model, *idx, xs_all, b, rows, cols, out,
                                    ) {
                                        let el = t0.elapsed();
                                        // Work-proportional budget: ~8× the
                                        // fair-device estimate (+20 ms slack).
                                        // An absolute cap missed the worst
                                        // case — contended ops sit at
                                        // 100–240 ms each and still bury a
                                        // render whose fair op is 3–9 ms.
                                        // Cold ops (first PSO build, buffer
                                        // alloc) are exempt: a one-off
                                        // ~50 ms compile is not contention.
                                        let flops = 2.0 * b as f64 * rows as f64 * cols as f64;
                                        let budget = std::time::Duration::from_secs_f64(
                                            flops / 1.5e12 * 8.0 + 0.020,
                                        );
                                        crate::gpu::mm_budget_check(
                                            "q4t matmat",
                                            el,
                                            budget,
                                            crate::gpu::probe_was_cold(),
                                        );
                                        crate::gpu::probe_record(class, true, el);
                                        return;
                                    }
                                }
                                crate::gpu::ProbeArm::CpuTimed => {
                                    q4t_matmat(
                                        self.quant_bytes(),
                                        xs_all,
                                        b,
                                        rows,
                                        cols,
                                        out,
                                        pool,
                                    );
                                    crate::gpu::probe_record(class, false, t0.elapsed());
                                    return;
                                }
                                crate::gpu::ProbeArm::Cpu => {}
                            }
                        }
                    }
                    q4t_matmat(self.quant_bytes(), xs_all, b, rows, cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q1 || *dtype == TensorDtype::Q1G {
                    // GPU batched q1 GEMM for wide prefill (q1_mul_mm on the
                    // device); the probe keeps whichever beats the CPU matmat.
                    // q1g has the twin `q1g_mul_mm` (cols % 128 by format).
                    let w = self.bin_w().expect("binary dtype");
                    if b >= 32
                        && b * rows * cols >= 128_000_000
                        && cols % 64 == 0
                        && crate::gpu::enabled_here()
                    {
                        if let Self::Mapped { model, idx, .. } = self {
                            let t0 = std::time::Instant::now();
                            match crate::gpu::probe_arm(crate::gpu::OpClass::Matmat) {
                                crate::gpu::ProbeArm::Gpu => {
                                    let ok = if *dtype == TensorDtype::Q1G {
                                        crate::gpu::q1g_matmat(
                                            model, *idx, xs_all, b, rows, cols, out,
                                        )
                                    } else {
                                        crate::gpu::q1_matmat(
                                            model, *idx, xs_all, b, rows, cols, out,
                                        )
                                    };
                                    if ok {
                                        crate::gpu::probe_record(
                                            crate::gpu::OpClass::Matmat,
                                            true,
                                            t0.elapsed(),
                                        );
                                        return;
                                    }
                                }
                                crate::gpu::ProbeArm::CpuTimed => {
                                    bin_matmat(w, xs_all, b, rows, cols, out, pool);
                                    crate::gpu::probe_record(
                                        crate::gpu::OpClass::Matmat,
                                        false,
                                        t0.elapsed(),
                                    );
                                    return;
                                }
                                crate::gpu::ProbeArm::Cpu => {}
                            }
                        }
                    }
                    bin_matmat(w, xs_all, b, rows, cols, out, pool);
                    return;
                }
                if *dtype == TensorDtype::Q1T {
                    // GPU batched GEMM for wide prefill (base + overlay on the
                    // device); probe keeps the winner vs the CPU matmat.
                    if b >= 32 && b * rows * cols >= 128_000_000 && crate::gpu::enabled_here() {
                        if let Self::Mapped { model, idx, .. } = self {
                            let t0 = std::time::Instant::now();
                            match crate::gpu::probe_arm(crate::gpu::OpClass::Matmat) {
                                crate::gpu::ProbeArm::Gpu => {
                                    if crate::gpu::q1t_matmat(
                                        model, *idx, xs_all, b, rows, cols, out,
                                    ) {
                                        crate::gpu::probe_record(
                                            crate::gpu::OpClass::Matmat,
                                            true,
                                            t0.elapsed(),
                                        );
                                        return;
                                    }
                                }
                                crate::gpu::ProbeArm::CpuTimed => {
                                    q1t_matmat(
                                        self.quant_bytes(),
                                        xs_all,
                                        b,
                                        rows,
                                        cols,
                                        out,
                                        pool,
                                    );
                                    crate::gpu::probe_record(
                                        crate::gpu::OpClass::Matmat,
                                        false,
                                        t0.elapsed(),
                                    );
                                    return;
                                }
                                crate::gpu::ProbeArm::Cpu => {}
                            }
                        }
                    }
                    q1t_matmat(self.quant_bytes(), xs_all, b, rows, cols, out, pool);
                    return;
                }
                if matches!(dtype, TensorDtype::Vbit | TensorDtype::VbitRo) {
                    vbitmatmat(
                        self.quant_bytes(),
                        vbit_offsets,
                        xs_all,
                        b,
                        rows,
                        cols,
                        out,
                        pool,
                    );
                    return;
                }
                // A caller in `float_gemm_scope` (OmniVoice's masked steps)
                // on an x86 host without AVX-512 VNNI and without a device:
                // the f32 GEMM over dequantized weight blocks
                // (`host_gemm::q8_gemm`, the column field folded into the
                // block), activations unquantized — the device GEMM's
                // contract. The A8W8 kernels of `qmatmat` quantize every
                // activation row to int8 (OmniVoice's step-0 argmax 92.4 %
                // against the float reference, 95.9 % without), and their
                // AVX2 2×4 dot kernel ran a 242-row step at a fraction of the
                // FMA rate. VNNI machines keep their int8 kernel.
                #[cfg(target_arch = "x86_64")]
                if b >= 16
                    && FLOAT_GEMM.get()
                    && matches!(dtype, TensorDtype::Q8Row | TensorDtype::Q8_2f)
                    && !row_exact()
                    && x86_float_gemm_on()
                    && !crate::gpu::enabled_here()
                {
                    let cf = (*dtype == TensorDtype::Q8_2f).then_some(col_field.as_slice());
                    crate::host_gemm::q8_gemm(self.quant_bytes(), row_scale, cf, xs_all, b, rows, cols, out, pool);
                    return;
                }
                let _pmp = crate::cpuprof::spans::span("mm.prescale");
                let pre: Vec<std::borrow::Cow<'_, [f32]>> = (0..b)
                    .map(|bi| prescale(&xs_all[bi * cols..(bi + 1) * cols], col_field, *dtype))
                    .collect();
                drop(_pmp);
                // MiMo verification is a 2–4 row decode panel, not a wide
                // prompt GEMM. Keep q8 projections on the same device as
                // decode; the generic b>=8 gate otherwise silently moves
                // every projection back to CPU. The short wgpu matmat uses
                // the same 64-lane reduction as its single-token matvec.
                if row_exact()
                    && (1..=4).contains(&b)
                    && matches!(dtype, TensorDtype::Q8Row | TensorDtype::Q8_2f)
                    && crate::gpu::enabled_here()
                    && crate::gpu::wgpu_active()
                {
                    let flat: Vec<f32> = pre.iter().flat_map(|v| v.iter().copied()).collect();
                    if crate::gpu::q8_matmat(model, *idx, row_scale, &flat, b, rows, cols, out) {
                        return;
                    }
                }
                // D5: large prefill-batch GEMMs — on the GPU (threshold by
                // work volume: submission carries b×rows×cols MACs).
                // Runtime probe: the naive GEMM shader + sync readback
                // lose to the CPU GEMM on slow driver stacks — alternate
                // both arms and keep the winner.
                // CMF_MATMAT_GPU=0: diagnostic off-switch for this D5
                // device arm only (default unchanged). The GPU int8 kernel
                // and the CPU int8 kernel are not bit-comparable and differ
                // ~1e-2/layer (measured on SAM3), which compounds through
                // deep stacks — validation harnesses that need a single
                // changed block per run turn the others off with this.
                if b >= 8
                    && b * rows * cols >= 128_000_000
                    && crate::gpu::enabled_here()
                    && std::env::var("CMF_MATMAT_GPU").as_deref() != Ok("0")
                {
                    if let Self::Mapped { model, idx, .. } = self {
                        MATMAT_GATE.fetch_add(1, Ordering::Relaxed);
                        let t0 = std::time::Instant::now();
                        match crate::gpu::probe_arm(crate::gpu::OpClass::Matmat) {
                            crate::gpu::ProbeArm::Gpu
                                if crate::gpu::probe_deciding(crate::gpu::OpClass::Matmat)
                                    && !crate::gpu::q8_resident_or_upload(model, *idx) =>
                            {
                                // Cold weights during probing: the upload
                                // has started, the count runs on the CPU —
                                // the GPU arm samples on the next touch.
                                let q = self.quant_bytes();
                                qmatmat(q, row_scale, &pre, rows, cols, out, pool);
                                return;
                            }
                            crate::gpu::ProbeArm::Gpu => {
                                // The two-field codec's own entry first, as
                                // `device_matmat` takes it: the column field
                                // folds into the weight plane and the GEMM
                                // runs on the matrix units. The plain int8
                                // entry below is the scalar f32 GEMM — on a
                                // Spark-X2.5 4B prefill it ran q|k|v|o at
                                // host speed.
                                if *dtype == TensorDtype::Q8_2f
                                    && std::env::var("CMF_Q8_2F_DEV").as_deref() != Ok("0")
                                    && crate::gpu::q8_matmat_2f(
                                        model, *idx, row_scale, col_field, xs_all, b, rows,
                                        cols, out,
                                    )
                                {
                                    MATMAT_GPU_HIT.fetch_add(1, Ordering::Relaxed);
                                    crate::gpu::probe_record(
                                        crate::gpu::OpClass::Matmat,
                                        true,
                                        t0.elapsed(),
                                    );
                                    return;
                                }
                                let flat: Vec<f32> =
                                    pre.iter().flat_map(|v| v.iter().copied()).collect();
                                if crate::gpu::q8_matmat(
                                    model, *idx, row_scale, &flat, b, rows, cols, out,
                                ) {
                                    crate::gpu::probe_record(
                                        crate::gpu::OpClass::Matmat,
                                        true,
                                        t0.elapsed(),
                                    );
                                    return;
                                }
                            }
                            crate::gpu::ProbeArm::CpuTimed => {
                                let q = self.quant_bytes();
                                qmatmat(q, row_scale, &pre, rows, cols, out, pool);
                                crate::gpu::probe_record(
                                    crate::gpu::OpClass::Matmat,
                                    false,
                                    t0.elapsed(),
                                );
                                return;
                            }
                            crate::gpu::ProbeArm::Cpu => {}
                        }
                    }
                }
                let q = self.quant_bytes();
                qmatmat(q, row_scale, &pre, rows, cols, out, pool);
            }
        }
    }
}

impl QTensor {
    /// `mxfp4` matvec: the wgpu kernel for lm_head/expert-class shapes when
    /// the probe prefers the device, else the CPU kernels of
    /// `qtensor::mxfp4` (always on native Metal, which has no mxfp4 kernel).
    fn mxfp4_matvec(&self, x: &[f32], out: &mut [f32], pool: Option<&Pool>) {
        let (rows, cols) = (self.rows(), self.cols());
        if let Self::Mapped { model, idx, .. } = self {
            if rows * cols >= 8_388_608 && crate::gpu::enabled_here() {
                let t0 = std::time::Instant::now();
                let cls = crate::gpu::matvec_class(rows, cols);
                match crate::gpu::probe_arm(cls) {
                    crate::gpu::ProbeArm::Gpu => {
                        if crate::gpu::mxfp4_matvec(model, *idx, x, rows, cols, out) {
                            crate::gpu::probe_record(cls, true, t0.elapsed());
                            return;
                        }
                    }
                    crate::gpu::ProbeArm::CpuTimed => {
                        mxfp4::matvec(self.quant_bytes(), x, rows, cols, out, pool);
                        crate::gpu::probe_record(cls, false, t0.elapsed());
                        return;
                    }
                    crate::gpu::ProbeArm::Cpu => {}
                }
            }
        }
        mxfp4::matvec(self.quant_bytes(), x, rows, cols, out, pool);
    }

    /// `mxfp4` batched matvec (`xs` `[b, cols]` → `out` `[b, rows]`): the
    /// device's batched kernel behind the same probe as the other codecs'
    /// GEMMs (never for row-exact batches — the device sums in another
    /// order than the host matvec), else the CPU kernels.
    fn mxfp4_matmat(&self, xs: &[f32], b: usize, out: &mut [f32], pool: Option<&Pool>) {
        let (rows, cols) = (self.rows(), self.cols());
        if let Self::Mapped { model, idx, .. } = self {
            if b >= 2
                && b * rows * cols >= 33_554_432
                && !row_exact()
                && !crate::gpu::mm_killed()
                && crate::gpu::enabled_here()
            {
                let class = if b >= 128 {
                    crate::gpu::OpClass::MatmatWide
                } else {
                    crate::gpu::OpClass::Matmat
                };
                let t0 = std::time::Instant::now();
                match crate::gpu::probe_arm(class) {
                    crate::gpu::ProbeArm::Gpu => {
                        if crate::gpu::mxfp4_matmat(model, *idx, xs, b, rows, cols, out) {
                            crate::gpu::probe_record(class, true, t0.elapsed());
                            return;
                        }
                    }
                    crate::gpu::ProbeArm::CpuTimed => {
                        mxfp4::matmat(self.quant_bytes(), xs, b, rows, cols, out, pool);
                        crate::gpu::probe_record(class, false, t0.elapsed());
                        return;
                    }
                    crate::gpu::ProbeArm::Cpu => {}
                }
            }
        }
        mxfp4::matmat(self.quant_bytes(), xs, b, rows, cols, out, pool);
    }
}

impl QTensor {
    /// The device GEMM this tensor would take, run once on the caller's
    /// data — the startup parity probe's arm, and the one place that knows
    /// which entry point each codec has.
    ///
    /// It exists because the probe used to look for a `q4tp` weight by
    /// name AND dtype, and a container packed any other way was declared
    /// "host path" for the whole render even though its codec had a device
    /// GEMM of its own. A gate that only recognizes one codec is a gate
    /// that silently downgrades every other one.
    pub fn device_matmat(&self, xs: &[f32], b: usize, out: &mut [f32]) -> bool {
        let (rows, cols) = (self.rows(), self.cols());
        let Self::Mapped {
            model,
            idx,
            dtype,
            row_scale,
            col_field,
            ..
        } = self
        else {
            return false;
        };
        if crate::prism::has_contract(model) {
            return false;
        }
        match *dtype {
            TensorDtype::Q4TiledP => crate::gpu::q4tp_matmat(model, *idx, xs, b, rows, cols, out),
            // The two-field codec folds its column field into the
            // activation, which leaves a plain per-row int8 GEMM — the
            // same kernel `q8_row` uses, on both backends.
            TensorDtype::Q8Row | TensorDtype::Q8_2f => {
                // The field belongs to the weight; only a backend that cannot
                // apply it there makes a scaled copy of the activation.
                if *dtype == TensorDtype::Q8_2f
                    && std::env::var("CMF_Q8_2F_DEV").as_deref() != Ok("0")
                    && crate::gpu::q8_matmat_2f(
                        model, *idx, row_scale, col_field, xs, b, rows, cols, out,
                    )
                {
                    return true;
                }
                let flat: Vec<f32> = (0..b)
                    .flat_map(|bi| {
                        prescale(&xs[bi * cols..(bi + 1) * cols], col_field, *dtype).into_owned()
                    })
                    .collect();
                crate::gpu::q8_matmat(model, *idx, row_scale, &flat, b, rows, cols, out)
            }
            _ => false,
        }
    }

    /// Multi-matrix job (roadmap §3 P0): N tensors sharing one input
    /// run under a SINGLE pool dispatch — QKV or gate+up cost one
    /// barrier instead of N. Per-row math is the exact same kernel as
    /// `matvec` (bit-identical outputs); only the dispatch is fused.
    /// Falls back to N sequential matvecs when the set is not a uniform
    /// q8-family/F32 group or there is no pool.
    pub fn matvec_many<const N: usize>(
        ts: [&QTensor; N],
        x: &[f32],
        mut outs: [&mut [f32]; N],
        pool: Option<&Pool>,
    ) {
        if Self::any_exact_cpu_default(&ts) {
            return float_activations_scope(|| Self::matvec_many(ts, x, outs, pool));
        }
        let total_rows: usize = ts.iter().map(|t| t.rows()).sum();
        if ts.iter().any(|t| t.has_prism_contract() || t.per_tensor_only()) {
            // The fused range kernels have no transform descriptor.  Let
            // each tensor's ordinary matvec dispatch perform the explicit
            // signed FWHT (and retain CPU fallback for mixed q2tp/q4tp).
            // blr has no row-range kernel either: per-tensor calls.
            for (t, o) in ts.iter().zip(outs.iter_mut()) {
                t.matvec(x, o, pool);
            }
            return;
        }
        let uniform_q8 = ts.iter().all(|t| {
            matches!(
                t,
                Self::Mapped {
                    dtype: TensorDtype::Q8Row | TensorDtype::Q8_2f,
                    ..
                }
            )
        });
        let uniform_f32 = ts.iter().all(|t| matches!(t, Self::F32 { .. }));
        if uniform_f32 && crate::f32_backend::active() {
            for (t, o) in ts.iter().zip(outs.iter_mut()) {
                t.matvec(x, o, pool);
            }
            return;
        }
        let uniform_q4 = ts.iter().all(|t| {
            matches!(
                t,
                Self::Mapped {
                    dtype: TensorDtype::Q4Block,
                    ..
                }
            )
        });
        let uniform_vbit = ts.iter().all(|t| {
            matches!(
                t,
                Self::Mapped {
                    dtype: TensorDtype::Vbit | TensorDtype::VbitRo,
                    ..
                }
            )
        });
        // q1 and q1g may mix freely: the shared activation split and group
        // sums are layout-independent, only the row kernel differs.
        let uniform_q1 =
            ts.iter().all(|t| t.bin_w().is_some()) && ts.iter().all(|t| t.cols() == ts[0].cols());
        let uniform_q1t = ts.iter().all(|t| {
            matches!(
                t,
                Self::Mapped {
                    dtype: TensorDtype::Q1T,
                    ..
                }
            )
        });
        // q4tp is the skeleton dtype of the big MoE files, and without an arm
        // here every projection that shares an input paid its own pool
        // barrier: DeepSeek-V4's attention step alone hands this function
        // wq_a, wkv and both compressors' pairs off the same hidden state.
        let uniform_q4tp = ts.iter().all(|t| {
            matches!(
                t,
                Self::Mapped {
                    dtype: TensorDtype::Q4TiledP,
                    ..
                }
            )
        }) && ts
            .iter()
            .all(|t| t.cols() == ts[0].cols() && t.cols() % GROUP_SIZE == 0);
        let Some(pool) = pool else {
            for (t, o) in ts.iter().zip(outs.iter_mut()) {
                t.matvec(x, o, None);
            }
            return;
        };
        if total_rows < 256
            || !(uniform_q8
                || uniform_f32
                || uniform_q4
                || uniform_vbit
                || uniform_q1
                || uniform_q1t
                || uniform_q4tp)
        {
            for (t, o) in ts.iter().zip(outs.iter_mut()) {
                t.matvec(x, o, Some(pool));
            }
            return;
        }

        if uniform_q4tp {
            // Every tensor's rows laid end to end in one virtual row space,
            // so the whole set is ONE dispatch. The per-row body is the
            // `q4tp_matvec` arm verbatim — same activation split, same
            // accumulation order — so the outputs are bit-identical to the
            // sequential calls this replaces.
            let cols = ts[0].cols();
            let gpr = cols / GROUP_SIZE;
            let views: [Q4tpView; N] =
                std::array::from_fn(|i| Q4tpView::new(ts[i].quant_bytes(), ts[i].rows(), cols));
            let rows_of: [usize; N] = std::array::from_fn(|i| ts[i].rows());
            let outs_addr: [SendMut; N] = std::array::from_fn(|i| SendMut(outs[i].as_mut_ptr()));
            // flat index -> (which tensor, which of its rows)
            let locate = |flat: usize| -> (usize, usize) {
                let mut acc = 0;
                for (i, &r) in rows_of.iter().enumerate() {
                    if flat < acc + r {
                        return (i, flat - acc);
                    }
                    acc += r;
                }
                (rows_of.len() - 1, 0)
            };
            let (views, outs_addr) = (&views, &outs_addr);
            if a8w8_enabled() {
                let act = split_act(x);
                let act = &act;
                #[cfg(target_arch = "x86_64")]
                let lanes = q4tp_lanes();
                let run = |start: usize, end: usize| {
                    #[cfg(target_arch = "x86_64")]
                    if lanes > 1 && act.xg8.len() == gpr {
                        // L independent accumulator chains per worker —
                        // the plain body's math, lane-interleaved.
                        with_krow(gpr * lanes, |sc| {
                            // SAFETY: a8w8 implies AVX2; each (tensor, row)
                            // pair still belongs to exactly one worker.
                            unsafe {
                                match lanes {
                                    2 => q4tp_many_lanes::<2>(
                                        &views[..],
                                        &locate,
                                        start,
                                        end,
                                        gpr,
                                        &act.xq,
                                        &act.xg8,
                                        act.sx,
                                        &act.outliers,
                                        sc,
                                        &outs_addr[..],
                                    ),
                                    8 => q4tp_many_lanes::<8>(
                                        &views[..],
                                        &locate,
                                        start,
                                        end,
                                        gpr,
                                        &act.xq,
                                        &act.xg8,
                                        act.sx,
                                        &act.outliers,
                                        sc,
                                        &outs_addr[..],
                                    ),
                                    _ => q4tp_many_lanes::<4>(
                                        &views[..],
                                        &locate,
                                        start,
                                        end,
                                        gpr,
                                        &act.xq,
                                        &act.xg8,
                                        act.sx,
                                        &act.outliers,
                                        sc,
                                        &outs_addr[..],
                                    ),
                                }
                            }
                        });
                        return;
                    }
                    crate::cpuprof::count_plain_rows((end - start) as u64);
                    with_krow(gpr, |sc| {
                        for flat in start..end {
                            let (t, r) = locate(flat);
                            let v = &views[t];
                            v.scales_into(r, gpr, sc);
                            let mut acc = dot_q4tp_row_i8(v.nib, r, gpr, &act, sc) * act.sx;
                            for &(j, xv) in &act.outliers {
                                let (w, s) = q4tp_outlier(v.nib, r, gpr, j, sc);
                                acc += w * s * xv;
                            }
                            // SAFETY: one worker owns each (tensor, row) pair.
                            unsafe { *outs_addr[t].at(r) = acc };
                        }
                    });
                };
                pool.run_rows(total_rows, &run);
            } else {
                let run = |start: usize, end: usize| {
                    with_krow(gpr, |sc| {
                        for flat in start..end {
                            let (t, r) = locate(flat);
                            let v = &views[t];
                            v.scales_into(r, gpr, sc);
                            // SAFETY: one worker owns each (tensor, row) pair.
                            unsafe { *outs_addr[t].at(r) = q4tp_row_exact(v.nib, r, gpr, x, sc) };
                        }
                    });
                };
                pool.run_rows(total_rows, &run);
            }
            return;
        }

        if uniform_q1 {
            // One shared activation split + group sums (q1 has no col
            // field; the same input feeds every tensor).
            let outs_addr: [SendMut; N] = std::array::from_fn(|i| SendMut(outs[i].as_mut_ptr()));
            if a8w8_enabled() {
                let act = split_act(x);
                let gsum = q1_group_sums(&act.xq, ts[0].cols() / GROUP_SIZE);
                let (act, gsum) = (&act, &gsum);
                let closures: [_; N] = std::array::from_fn(|i| {
                    let (w, gpr, out) = (
                        ts[i].bin_w().expect("uniform_q1 checked"),
                        ts[i].cols() / GROUP_SIZE,
                        outs_addr[i],
                    );
                    move |s: usize, e: usize| bin_range_a8w8(w, gpr, act, gsum, out, s, e)
                });
                let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                    std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                pool.run_many(&parts);
            } else {
                let closures: [_; N] = std::array::from_fn(|i| {
                    let (w, gpr, out) = (
                        ts[i].bin_w().expect("uniform_q1 checked"),
                        ts[i].cols() / GROUP_SIZE,
                        outs_addr[i],
                    );
                    move |s: usize, e: usize| bin_range_f32(w, gpr, x, out, s, e)
                });
                let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                    std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                pool.run_many(&parts);
            }
            return;
        }

        if uniform_q1t {
            // Q1T batched: one shared activation split + overlay decode,
            // all tensors' rows in ONE pool dispatch (saves N−1 dispatches
            // and N−1 redundant split_act calls per layer).
            let outs_addr: [SendMut; N] = std::array::from_fn(|i| SendMut(outs[i].as_mut_ptr()));
            const TILE: usize = cortiq_core::quant::Q1T_TILE;
            if a8w8_enabled() {
                let act = split_act(x);
                let act = &act;
                let x_ref = x;
                let closures: [_; N] = std::array::from_fn(|i| {
                    let bytes = ts[i].quant_bytes();
                    let (rows, cols) = (ts[i].rows(), ts[i].cols());
                    let gpr = cols / GROUP_SIZE;
                    let (rp_off, ent_off, has_ov) = q1t_overlay(bytes, rows * gpr * TILE, rows);
                    let out = outs_addr[i];
                    move |s: usize, e: usize| {
                        q1t_range_a8w8(bytes, gpr, rp_off, ent_off, has_ov, act, x_ref, out, s, e)
                    }
                });
                let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                    std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                pool.run_many(&parts);
            } else {
                let x_ref = x;
                let closures: [_; N] = std::array::from_fn(|i| {
                    let bytes = ts[i].quant_bytes();
                    let (rows, cols) = (ts[i].rows(), ts[i].cols());
                    let gpr = cols / GROUP_SIZE;
                    let (rp_off, ent_off, has_ov) = q1t_overlay(bytes, rows * gpr * TILE, rows);
                    let out = outs_addr[i];
                    move |s: usize, e: usize| {
                        q1t_range_f32_batch(bytes, gpr, rp_off, ent_off, has_ov, x_ref, out, s, e)
                    }
                });
                let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                    std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                pool.run_many(&parts);
            }
            return;
        }

        if uniform_q4 || uniform_vbit {
            let outs_addr: [SendMut; N] = std::array::from_fn(|i| SendMut(outs[i].as_mut_ptr()));
            // q4/vbit share one activation split — no per-tensor col field.
            if a8w8_enabled() {
                let act = split_act(x);
                let act = &act;
                if uniform_q4 {
                    let closures: [_; N] = std::array::from_fn(|i| {
                        let (packed, scales) =
                            q4_split(ts[i].quant_bytes(), ts[i].rows(), ts[i].cols());
                        let (gpr, cols, out) =
                            (ts[i].cols() / GROUP_SIZE, ts[i].cols(), outs_addr[i]);
                        move |s: usize, e: usize| {
                            q4_range_a8w8(packed, scales, gpr, cols, act, out, s, e)
                        }
                    });
                    let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                        std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                    pool.run_many(&parts);
                } else {
                    let closures: [_; N] = std::array::from_fn(|i| {
                        let Self::Mapped { vbit_offsets, .. } = ts[i] else {
                            unreachable!()
                        };
                        let (bytes, rows, cols, out) = (
                            ts[i].quant_bytes(),
                            ts[i].rows(),
                            ts[i].cols(),
                            outs_addr[i],
                        );
                        move |s: usize, e: usize| {
                            vbit_range_a8w8(bytes, vbit_offsets, x, act, rows, cols, out, s, e)
                        }
                    });
                    let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                        std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                    pool.run_many(&parts);
                }
                return;
            }
            if uniform_q4 {
                let closures: [_; N] = std::array::from_fn(|i| {
                    let (packed, scales) =
                        q4_split(ts[i].quant_bytes(), ts[i].rows(), ts[i].cols());
                    let (gpr, out) = (ts[i].cols() / GROUP_SIZE, outs_addr[i]);
                    move |s: usize, e: usize| q4_range_f32(packed, scales, gpr, x, out, s, e)
                });
                let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                    std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                pool.run_many(&parts);
            } else {
                let closures: [_; N] = std::array::from_fn(|i| {
                    let Self::Mapped { vbit_offsets, .. } = ts[i] else {
                        unreachable!()
                    };
                    let (bytes, rows, cols, out) = (
                        ts[i].quant_bytes(),
                        ts[i].rows(),
                        ts[i].cols(),
                        outs_addr[i],
                    );
                    move |s: usize, e: usize| {
                        vbit_range_f32(bytes, vbit_offsets, x, rows, cols, out, s, e)
                    }
                });
                let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                    std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                pool.run_many(&parts);
            }
            return;
        }

        if uniform_f32 {
            let outs_addr: [SendMut; N] = std::array::from_fn(|i| SendMut(outs[i].as_mut_ptr()));
            let closures: [_; N] = std::array::from_fn(|i| {
                let Self::F32 { data, cols, .. } = ts[i] else {
                    unreachable!()
                };
                let out = outs_addr[i];
                move |start: usize, end: usize| {
                    for o in start..end {
                        let row = &data[o * cols..(o + 1) * cols];
                        let mut sum = 0.0f32;
                        for j in 0..*cols {
                            sum += row[j] * x[j];
                        }
                        // SAFETY: disjoint (tensor, row) cells per worker.
                        unsafe { *out.at(o) = sum };
                    }
                }
            });
            let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
            pool.run_many(&parts);
            return;
        }

        // Uniform q8-family: per-tensor prescale (q8_2f col fields
        // differ per tensor) + the shared range kernels.
        struct Ctx<'a> {
            bytes: &'a [u8],
            #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
            rep: &'a [u8],
            row_scale: &'a [f32],
            cols: usize,
            xs: std::borrow::Cow<'a, [f32]>,
        }
        let ctxs: [Ctx<'_>; N] = std::array::from_fn(|i| {
            let Self::Mapped {
                dtype,
                cols,
                row_scale,
                col_field,
                repack,
                ..
            } = ts[i]
            else {
                unreachable!()
            };
            Ctx {
                bytes: ts[i].quant_bytes(),
                rep: repack,
                row_scale,
                cols: *cols,
                xs: prescale(x, col_field, *dtype),
            }
        });
        let outs_addr: [SendMut; N] = std::array::from_fn(|i| SendMut(outs[i].as_mut_ptr()));
        #[cfg(target_arch = "aarch64")]
        if sdot_enabled() {
            let acts: [SplitAct; N] = std::array::from_fn(|i| split_act(&ctxs[i].xs));
            let closures: [_; N] = std::array::from_fn(|i| {
                let (c, act, out) = (&ctxs[i], &acts[i], outs_addr[i]);
                move |start: usize, end: usize| {
                    q8_range_sdot(c.bytes, c.rep, c.row_scale, act, c.cols, out, start, end)
                }
            });
            let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
            pool.run_many(&parts);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if avx2_a8w8_enabled() {
            let acts: [SplitAct; N] = std::array::from_fn(|i| split_act(&ctxs[i].xs));
            let closures: [_; N] = std::array::from_fn(|i| {
                let (c, act, out) = (&ctxs[i], &acts[i], outs_addr[i]);
                move |start: usize, end: usize| {
                    q8_range_avx2(c.bytes, c.row_scale, act, c.cols, out, start, end)
                }
            });
            let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
            pool.run_many(&parts);
            return;
        }
        let closures: [_; N] = std::array::from_fn(|i| {
            let (c, out) = (&ctxs[i], outs_addr[i]);
            move |start: usize, end: usize| {
                q8_range_f32(c.bytes, c.row_scale, &c.xs, c.cols, out, start, end)
            }
        });
        let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
            std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
        pool.run_many(&parts);
    }
}

impl QTensor {
    /// Pair-input multi-matrix job: N tensors × 2 shared inputs under a
    /// single pool dispatch — the MTP/pair decode path publishes one job
    /// for Q/K/V (and one for gate+up) instead of one per tensor.
    /// Per-row math is exactly `matvec2`'s kernels; bit-identical.
    #[allow(clippy::needless_range_loop)]
    pub fn matvec2_many<const N: usize>(
        ts: [&QTensor; N],
        x1: &[f32],
        x2: &[f32],
        mut o1s: [&mut [f32]; N],
        mut o2s: [&mut [f32]; N],
        pool: Option<&Pool>,
    ) {
        if Self::any_exact_cpu_default(&ts) {
            return float_activations_scope(|| {
                Self::matvec2_many(ts, x1, x2, o1s, o2s, pool)
            });
        }
        let total_rows: usize = ts.iter().map(|t| t.rows()).sum();
        if ts.iter().any(|t| t.has_prism_contract() || t.per_tensor_only()) {
            for i in 0..N {
                ts[i].matvec2(x1, x2, o1s[i], o2s[i], pool);
            }
            return;
        }
        let uniform_q8 = ts.iter().all(|t| {
            matches!(
                t,
                Self::Mapped {
                    dtype: TensorDtype::Q8Row | TensorDtype::Q8_2f,
                    ..
                }
            )
        });
        let uniform_f32 = ts.iter().all(|t| matches!(t, Self::F32 { .. }));
        let uniform_q4 = ts.iter().all(|t| {
            matches!(
                t,
                Self::Mapped {
                    dtype: TensorDtype::Q4Block,
                    ..
                }
            )
        });
        let uniform_vbit = ts.iter().all(|t| {
            matches!(
                t,
                Self::Mapped {
                    dtype: TensorDtype::Vbit | TensorDtype::VbitRo,
                    ..
                }
            )
        });
        let fusable = pool.is_some()
            && total_rows >= 256
            && (uniform_q8 || uniform_f32 || uniform_q4 || uniform_vbit);
        if !fusable {
            for i in 0..N {
                ts[i].matvec2(x1, x2, o1s[i], o2s[i], pool);
            }
            return;
        }
        let pool = pool.unwrap();

        if uniform_q4 || uniform_vbit {
            let p1: [SendMut; N] = std::array::from_fn(|i| SendMut(o1s[i].as_mut_ptr()));
            let p2: [SendMut; N] = std::array::from_fn(|i| SendMut(o2s[i].as_mut_ptr()));
            // q4/vbit share activation splits — no per-tensor col field.
            if a8w8_enabled() {
                let a1 = split_act(x1);
                let a2 = split_act(x2);
                let (a1, a2) = (&a1, &a2);
                if uniform_q4 {
                    let closures: [_; N] = std::array::from_fn(|i| {
                        let (packed, scales) =
                            q4_split(ts[i].quant_bytes(), ts[i].rows(), ts[i].cols());
                        let (gpr, cols, o1, o2) =
                            (ts[i].cols() / GROUP_SIZE, ts[i].cols(), p1[i], p2[i]);
                        move |s: usize, e: usize| {
                            q4_range2_a8w8(packed, scales, gpr, cols, a1, a2, o1, o2, s, e)
                        }
                    });
                    let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                        std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                    pool.run_many(&parts);
                } else {
                    let closures: [_; N] = std::array::from_fn(|i| {
                        let Self::Mapped { vbit_offsets, .. } = ts[i] else {
                            unreachable!()
                        };
                        let (bytes, rows, cols, o1, o2) = (
                            ts[i].quant_bytes(),
                            ts[i].rows(),
                            ts[i].cols(),
                            p1[i],
                            p2[i],
                        );
                        move |s: usize, e: usize| {
                            vbit_range2_a8w8(
                                bytes,
                                vbit_offsets,
                                x1,
                                x2,
                                a1,
                                a2,
                                rows,
                                cols,
                                o1,
                                o2,
                                s,
                                e,
                            )
                        }
                    });
                    let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                        std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                    pool.run_many(&parts);
                }
                return;
            }
            if uniform_q4 {
                let closures: [_; N] = std::array::from_fn(|i| {
                    let (packed, scales) =
                        q4_split(ts[i].quant_bytes(), ts[i].rows(), ts[i].cols());
                    let (gpr, o1, o2) = (ts[i].cols() / GROUP_SIZE, p1[i], p2[i]);
                    move |s: usize, e: usize| {
                        q4_range2_f32(packed, scales, gpr, x1, x2, o1, o2, s, e)
                    }
                });
                let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                    std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                pool.run_many(&parts);
            } else {
                let closures: [_; N] = std::array::from_fn(|i| {
                    let Self::Mapped { vbit_offsets, .. } = ts[i] else {
                        unreachable!()
                    };
                    let (bytes, rows, cols, o1, o2) = (
                        ts[i].quant_bytes(),
                        ts[i].rows(),
                        ts[i].cols(),
                        p1[i],
                        p2[i],
                    );
                    move |s: usize, e: usize| {
                        vbit_range2_f32(bytes, vbit_offsets, x1, x2, rows, cols, o1, o2, s, e)
                    }
                });
                let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                    std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
                pool.run_many(&parts);
            }
            return;
        }

        if uniform_f32 {
            let p1: [SendMut; N] = std::array::from_fn(|i| SendMut(o1s[i].as_mut_ptr()));
            let p2: [SendMut; N] = std::array::from_fn(|i| SendMut(o2s[i].as_mut_ptr()));
            let closures: [_; N] = std::array::from_fn(|i| {
                let Self::F32 { data, cols, .. } = ts[i] else {
                    unreachable!()
                };
                let (o1, o2) = (p1[i], p2[i]);
                move |start: usize, end: usize| {
                    for o in start..end {
                        let row = &data[o * cols..(o + 1) * cols];
                        let (mut s1, mut s2) = (0.0f32, 0.0f32);
                        for j in 0..*cols {
                            s1 += row[j] * x1[j];
                            s2 += row[j] * x2[j];
                        }
                        // SAFETY: disjoint (tensor, row) cells per worker.
                        unsafe {
                            *o1.at(o) = s1;
                            *o2.at(o) = s2;
                        }
                    }
                }
            });
            let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
            pool.run_many(&parts);
            return;
        }

        struct Ctx<'a> {
            bytes: &'a [u8],
            row_scale: &'a [f32],
            cols: usize,
            xs1: std::borrow::Cow<'a, [f32]>,
            xs2: std::borrow::Cow<'a, [f32]>,
        }
        let ctxs: [Ctx<'_>; N] = std::array::from_fn(|i| {
            let Self::Mapped {
                dtype,
                cols,
                row_scale,
                col_field,
                ..
            } = ts[i]
            else {
                unreachable!()
            };
            Ctx {
                bytes: ts[i].quant_bytes(),
                row_scale,
                cols: *cols,
                xs1: prescale(x1, col_field, *dtype),
                xs2: prescale(x2, col_field, *dtype),
            }
        });
        let p1: [SendMut; N] = std::array::from_fn(|i| SendMut(o1s[i].as_mut_ptr()));
        let p2: [SendMut; N] = std::array::from_fn(|i| SendMut(o2s[i].as_mut_ptr()));
        #[cfg(target_arch = "aarch64")]
        if sdot_enabled() {
            let acts: [(SplitAct, SplitAct); N] =
                std::array::from_fn(|i| (split_act(&ctxs[i].xs1), split_act(&ctxs[i].xs2)));
            let closures: [_; N] = std::array::from_fn(|i| {
                let (c, a, o1, o2) = (&ctxs[i], &acts[i], p1[i], p2[i]);
                move |start: usize, end: usize| {
                    q8_range2_sdot(c.bytes, c.row_scale, &a.0, &a.1, c.cols, o1, o2, start, end)
                }
            });
            let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
            pool.run_many(&parts);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if avx2_a8w8_enabled() {
            let acts: [(SplitAct, SplitAct); N] =
                std::array::from_fn(|i| (split_act(&ctxs[i].xs1), split_act(&ctxs[i].xs2)));
            let closures: [_; N] = std::array::from_fn(|i| {
                let (c, a, o1, o2) = (&ctxs[i], &acts[i], p1[i], p2[i]);
                move |start: usize, end: usize| {
                    q8_range2_avx2(c.bytes, c.row_scale, &a.0, &a.1, c.cols, o1, o2, start, end)
                }
            });
            let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
                std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
            pool.run_many(&parts);
            return;
        }
        let closures: [_; N] = std::array::from_fn(|i| {
            let (c, o1, o2) = (&ctxs[i], p1[i], p2[i]);
            move |start: usize, end: usize| {
                q8_range2_f32(
                    c.bytes,
                    c.row_scale,
                    &c.xs1,
                    &c.xs2,
                    c.cols,
                    o1,
                    o2,
                    start,
                    end,
                )
            }
        });
        let parts: [(usize, &(dyn Fn(usize, usize) + Sync)); N] =
            std::array::from_fn(|i| (ts[i].rows(), &closures[i] as _));
        pool.run_many(&parts);
    }

    /// Fused gate+up matvec with SiLU·mul: for each row r, computes
    /// `silu(gate·x) * (up·x)` and writes to `out[r]`. ONE pool dispatch,
    /// no intermediate g/u buffers, no separate silu pass. Falls back
    /// (returns false) for unsupported dtype combos.
    pub fn matvec_silu_mul(
        gate: &QTensor,
        up: &QTensor,
        x: &[f32],
        out: &mut [f32],
        pool: Option<&Pool>,
    ) -> bool {
        Self::matvec_silu_mul_limited(gate, up, x, out, 0.0, pool)
    }

    /// Fused gate+up+SiLU with the GLM asymmetrical clamp.  `limit == 0`
    /// preserves the historical unclamped helper; a positive limit clamps
    /// `up` to both sides and `gate` only from above, matching the GLM
    /// SwiGLU reference.  Keeping the limit in the row kernel avoids the two
    /// intermediate vectors and the extra combine pass on the Q2TP experts.
    pub fn matvec_silu_mul_limited(
        gate: &QTensor,
        up: &QTensor,
        x: &[f32],
        out: &mut [f32],
        limit: f32,
        pool: Option<&Pool>,
    ) -> bool {
        #[cfg(target_os = "android")]
        if let Some(done) = Self::npu_silu_mul(gate, up, x, out, limit, pool) {
            return done;
        }
        Self::matvec_silu_mul_cpu(gate, up, x, out, limit, pool)
    }

    /// The q4tp bytes of a matrix the NPU lane can take (not a Prism
    /// matrix: its rotation lives outside the bytes).
    #[cfg(target_os = "android")]
    fn npu_q4tp(&self) -> Option<(&[u8], usize, usize)> {
        match self {
            Self::Mapped { dtype: TensorDtype::Q4TiledP, rows, cols, .. } if !self.has_prism_contract() => {
                Some((self.quant_bytes(), *rows, *cols))
            }
            _ => None,
        }
    }

    /// The NPU lane of the fused gate+up (`npu.rs`): `up` on the Hexagon DSP
    /// while this thread's pool computes `gate`. `None`: no lane for this
    /// pair, the caller takes the CPU kernel. While the lane's trial is open
    /// the calls alternate between the two paths and both are timed.
    #[cfg(target_os = "android")]
    fn npu_silu_mul(
        gate: &QTensor,
        up: &QTensor,
        x: &[f32],
        out: &mut [f32],
        limit: f32,
        pool: Option<&Pool>,
    ) -> Option<bool> {
        // Off unless asked for: a token is bound by DDR, which the CPU and the
        // DSP share, so on the phones measured so far the split does not pay
        // (`CMF_NPU_DECODE=1` turns it on; the trial then still decides).
        if !a8w8_enabled() || !crate::npu::decode_wanted() {
            return None;
        }
        let (gb, rows, cols) = gate.npu_q4tp()?;
        let (ub, urows, ucols) = up.npu_q4tp()?;
        if (urows, ucols) != (rows, cols) {
            return None;
        }
        let lg = npu_lane_q4tp(crate::npu::Mode::Decode, gb, rows, cols)?;
        let lu = npu_lane_q4tp(crate::npu::Mode::Decode, ub, rows, cols)?;
        let inter = rows;
        let t0 = std::time::Instant::now();
        let full_cpu = |out: &mut [f32]| {
            // The CPU's own best for this pair: the fused kernel, or two
            // ordinary matvecs where it declines.
            if !Self::matvec_silu_mul_cpu(gate, up, x, out, limit, pool) {
                let mut g = vec![0f32; inter];
                let mut u = vec![0f32; inter];
                gate.matvec(x, &mut g, pool);
                up.matvec(x, &mut u, pool);
                for r in 0..inter {
                    out[r] = silu_mul_limited(g[r], u[r], limit);
                }
            }
        };
        let timed = match crate::npu::arm(crate::npu::Mode::Decode) {
            crate::npu::Arm::Cpu => {
                full_cpu(out);
                crate::npu::trial_sample(crate::npu::Mode::Decode, false, t0.elapsed().as_micros() as u64);
                return Some(true);
            }
            crate::npu::Arm::Npu { timed } => timed,
        };
        // Rows `row0..` of both matrices go to the DSP as one call; the CPU's
        // fused kernel computes rows `..row0` meanwhile. The activation is the
        // same int8 split the CPU kernel makes (it makes it again inside), so
        // the two halves of `out` are the same arithmetic up to the Q15
        // rounding of the scales; the few outliers are added here in float.
        let row0 = lg.row0;
        let act = split_act(x);
        let mut pending = crate::npu::start(&lg, Some(&lu), &act.xq);
        if crate::npu::sync_mode() {
            // no overlap: for measuring the two costs apart
            if let Some(p) = pending.as_mut() {
                p.wait();
            }
        }
        let tg = std::time::Instant::now();
        ROW_LIMIT.with(|c| c.set(row0));
        let cpu_ok = Self::matvec_silu_mul_cpu(gate, up, x, out, limit, pool);
        ROW_LIMIT.with(|c| c.set(usize::MAX));
        let gate_us = tg.elapsed().as_micros() as u64;
        let pre_us = (tg - t0).as_micros() as u64;
        let tw = std::time::Instant::now();
        let y = pending.take().and_then(|p| p.finish());
        let wait_us = tw.elapsed().as_micros() as u64;
        let ok = match (cpu_ok, y) {
            (true, Some(y)) => {
                let k = act.sx * lg.unit();
                let (yg, yu) = y.split_at(lg.tiles * 32);
                for r in row0..inter {
                    let i = r - row0;
                    let mut gv = yg[i] as f32 * lg.row_max[i] * k;
                    let mut uv = yu[i] as f32 * lu.row_max[i] * k;
                    for &(j, xv) in &act.outliers {
                        let (w, s) = lg.weight(i, j);
                        gv += w * s * xv;
                        let (w, s) = lu.weight(i, j);
                        uv += w * s * xv;
                    }
                    out[r] = silu_mul_limited(gv, uv, limit);
                }
                true
            }
            (cpu_ok, y) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    eprintln!("[cortiq] npu: fell back to the CPU (fused kernel took the rows: {cpu_ok}, DSP answered: {})", y.is_some())
                });
                full_cpu(out);
                false
            }
        };
        crate::npu::prof(pre_us, gate_us, wait_us, t0.elapsed().as_micros() as u64);
        if timed && ok {
            crate::npu::trial_sample(crate::npu::Mode::Decode, true, t0.elapsed().as_micros() as u64);
        }
        Some(true)
    }

    fn matvec_silu_mul_cpu(
        gate: &QTensor,
        up: &QTensor,
        x: &[f32],
        out: &mut [f32],
        limit: f32,
        pool: Option<&Pool>,
    ) -> bool {
        if gate.exact_cpu_default() || up.exact_cpu_default() {
            return float_activations_scope(|| {
                Self::matvec_silu_mul_cpu(gate, up, x, out, limit, pool)
            });
        }
        if gate.has_prism_contract()
            || up.has_prism_contract()
            || gate.per_tensor_only()
            || up.per_tensor_only()
        {
            // The fused gate/up kernels consume x directly.  Prism requires
            // a per-matrix signed FWHT, so the caller must use two ordinary
            // descriptor-aware matvecs instead of an unrotated fast path.
            return false;
        }
        let inter = gate.rows();
        debug_assert_eq!(up.rows(), inter);
        debug_assert_eq!(out.len(), inter);
        debug_assert_eq!(gate.cols(), up.cols());
        if !a8w8_enabled() {
            return false;
        }
        let act = split_act(x);
        let act = &act;
        let x_ref = x;
        let out_addr = SendMut(out.as_mut_ptr());

        match (gate, up) {
            // Q4Block gate + Q4Block up (most common mobile q4 models)
            (
                Self::Mapped {
                    dtype: TensorDtype::Q4Block,
                    ..
                },
                Self::Mapped {
                    dtype: TensorDtype::Q4Block,
                    ..
                },
            ) => {
                let (gp, gs) = q4_split(gate.quant_bytes(), gate.rows(), gate.cols());
                let (up_p, up_s) = q4_split(up.quant_bytes(), up.rows(), up.cols());
                let gpr = gate.cols() / GROUP_SIZE;
                let cols = gate.cols();
                let run = move |start: usize, end: usize| {
                    for r in start..end {
                        let mut gv = dot_q4_row_i8(gp, gs, r * gpr, gpr, &act.xq) * act.sx;
                        let mut uv = dot_q4_row_i8(up_p, up_s, r * gpr, gpr, &act.xq) * act.sx;
                        for &(j, xv) in &act.outliers {
                            let flat = r * cols + j;
                            let gb = gp[flat / 2];
                            let gn = if flat & 1 == 0 { gb & 0x0F } else { gb >> 4 };
                            let gsc = f16_to_f32(u16::from_le_bytes([
                                gs[(flat / GROUP_SIZE) * 2],
                                gs[(flat / GROUP_SIZE) * 2 + 1],
                            ]));
                            gv += ((gn as i32 - 8) as f32) * gsc * xv;
                            let ub = up_p[flat / 2];
                            let un = if flat & 1 == 0 { ub & 0x0F } else { ub >> 4 };
                            let usc = f16_to_f32(u16::from_le_bytes([
                                up_s[(flat / GROUP_SIZE) * 2],
                                up_s[(flat / GROUP_SIZE) * 2 + 1],
                            ]));
                            uv += ((un as i32 - 8) as f32) * usc * xv;
                        }
                        // SAFETY: disjoint row ranges per worker.
                        unsafe { *out_addr.at(r) = silu_mul_limited(gv, uv, limit) };
                    }
                };
                dispatch_rows(pool, inter, &run);
                true
            }
            // Q4Tiled gate + Q4Tiled up — one row pass, both tile
            // streams sequential, silu·mul fused (same per-row math as
            // `q4t_matvec`).
            (
                Self::Mapped {
                    dtype: TensorDtype::Q4Tiled,
                    ..
                },
                Self::Mapped {
                    dtype: TensorDtype::Q4Tiled,
                    ..
                },
            ) => {
                let g_bytes = gate.quant_bytes();
                let u_bytes = up.quant_bytes();
                let gpr = gate.cols() / GROUP_SIZE;
                let run = move |start: usize, end: usize| {
                    for r in start..end {
                        let mut gv = dot_q4t_row_i8(g_bytes, r, gpr, &act.xq) * act.sx;
                        let mut uv = dot_q4t_row_i8(u_bytes, r, gpr, &act.xq) * act.sx;
                        for &(j, xv) in &act.outliers {
                            let (w, s) = q4t_outlier(g_bytes, r, gpr, j);
                            gv += w * s * xv;
                            let (w, s) = q4t_outlier(u_bytes, r, gpr, j);
                            uv += w * s * xv;
                        }
                        // SAFETY: disjoint row ranges per worker.
                        unsafe { *out_addr.at(r) = silu_mul_limited(gv, uv, limit) };
                    }
                };
                dispatch_rows(pool, inter, &run);
                true
            }
            // Q4TiledP gate + Q4TiledP up — the same fused row pass, with
            // each row's two ladders built once and spent on both streams.
            (
                Self::Mapped {
                    dtype: TensorDtype::Q4TiledP,
                    ..
                },
                Self::Mapped {
                    dtype: TensorDtype::Q4TiledP,
                    ..
                },
            ) => {
                let cols = gate.cols();
                let gpr = cols / GROUP_SIZE;
                let gv_view = Q4tpView::new(gate.quant_bytes(), inter, cols);
                let uv_view = Q4tpView::new(up.quant_bytes(), inter, cols);
                #[cfg(target_arch = "x86_64")]
                let lanes = q4tp_lanes();
                let run = |start: usize, end: usize| {
                    #[cfg(target_arch = "x86_64")]
                    if lanes > 1 && act.xg8.len() == gpr {
                        // L independent accumulator chains per worker —
                        // the plain arm's math, lane-interleaved.
                        with_krows(gpr * lanes, |gsc, usc| {
                            // SAFETY: a8w8 implies AVX2; disjoint row ranges.
                            unsafe {
                                match lanes {
                                    2 => q4tp_gateup_lanes::<2>(
                                        &gv_view, &uv_view, start, end, gpr, &act.xq,
                                        &act.xg8, act.sx, limit, &act.outliers, gsc, usc,
                                        out_addr,
                                    ),
                                    8 => q4tp_gateup_lanes::<8>(
                                        &gv_view, &uv_view, start, end, gpr, &act.xq,
                                        &act.xg8, act.sx, limit, &act.outliers, gsc, usc,
                                        out_addr,
                                    ),
                                    _ => q4tp_gateup_lanes::<4>(
                                        &gv_view, &uv_view, start, end, gpr, &act.xq,
                                        &act.xg8, act.sx, limit, &act.outliers, gsc, usc,
                                        out_addr,
                                    ),
                                }
                            }
                        });
                        return;
                    }
                    crate::cpuprof::count_plain_rows((end - start) as u64);
                    with_krows(gpr, |gsc, usc| {
                        for r in start..end {
                            gv_view.scales_into(r, gpr, gsc);
                            uv_view.scales_into(r, gpr, usc);
                            let mut gv =
                                dot_q4tp_row_i8(gv_view.nib, r, gpr, &act, gsc) * act.sx;
                            let mut uv =
                                dot_q4tp_row_i8(uv_view.nib, r, gpr, &act, usc) * act.sx;
                            for &(j, xv) in &act.outliers {
                                let (w, s) = q4tp_outlier(gv_view.nib, r, gpr, j, gsc);
                                gv += w * s * xv;
                                let (w, s) = q4tp_outlier(uv_view.nib, r, gpr, j, usc);
                                uv += w * s * xv;
                            }
                            // SAFETY: disjoint row ranges per worker.
                            unsafe { *out_addr.at(r) = silu_mul_limited(gv, uv, limit) };
                        }
                    });
                };
                dispatch_rows(pool, inter, &run);
                true
            }
            // Q1 gate + Q1 up — one row pass over both sign streams,
            // silu·mul fused (the per-row math of `q1_range_a8w8`); the
            // activation group sums are shared by both streams. Without
            // this arm a q1 dense FFN paid two dispatches + a combine
            // loop — the exact barrier this function exists to remove.
            // q1g (and a q1/q1g mix) rides the same arm through `BinW`.
            (
                Self::Mapped {
                    dtype: TensorDtype::Q1 | TensorDtype::Q1G,
                    ..
                },
                Self::Mapped {
                    dtype: TensorDtype::Q1 | TensorDtype::Q1G,
                    ..
                },
            ) => {
                let gw = gate.bin_w().expect("binary dtype matched");
                let uw = up.bin_w().expect("binary dtype matched");
                let gpr = gate.cols() / GROUP_SIZE;
                let gsum = q1_group_sums(&act.xq, gpr);
                let gsum = &gsum;
                let run = move |start: usize, end: usize| {
                    for r in start..end {
                        let mut gv = gw.dot_i8(r, gpr, &act.xq, gsum) * act.sx;
                        let mut uv = uw.dot_i8(r, gpr, &act.xq, gsum) * act.sx;
                        for &(j, xv) in &act.outliers {
                            let (w, s) = gw.outlier(r, gpr, j);
                            gv += w * s * xv;
                            let (w, s) = uw.outlier(r, gpr, j);
                            uv += w * s * xv;
                        }
                        // SAFETY: disjoint row ranges per worker.
                        unsafe { *out_addr.at(r) = silu_mul_limited(gv, uv, limit) };
                    }
                };
                dispatch_rows(pool, inter, &run);
                true
            }
            // Q2TiledP gate + Q2TiledP up — the 2-bit expert pair (MoE
            // FFNs of the W2 class): one row pass, both ladders built
            // once, integer code dots with shared group sums.
            (
                Self::Mapped {
                    dtype: TensorDtype::Q2TiledP,
                    ..
                },
                Self::Mapped {
                    dtype: TensorDtype::Q2TiledP,
                    ..
                },
            ) => {
                let cols = gate.cols();
                let gpr = cols / GROUP_SIZE;
                let gv_view = Q4tpView::new_q2(gate.quant_bytes(), inter, cols);
                let uv_view = Q4tpView::new_q2(up.quant_bytes(), inter, cols);
                let q2 = Q2Act::new(&act.xq, gpr);
                let q2 = &q2;
                let run = move |start: usize, end: usize| {
                    with_krows(gpr, |gsc, usc| {
                        for r in start..end {
                            gv_view.scales_into(r, gpr, gsc);
                            uv_view.scales_into(r, gpr, usc);
                            let mut gv =
                                dot_q2tp_row_i8(gv_view.nib, r, gpr, q2, gsc) * act.sx;
                            let mut uv =
                                dot_q2tp_row_i8(uv_view.nib, r, gpr, q2, usc) * act.sx;
                            for &(j, xv) in &act.outliers {
                                let (w, s) = q2tp_outlier(gv_view.nib, r, gpr, j, gsc);
                                gv += w * s * xv;
                                let (w, s) = q2tp_outlier(uv_view.nib, r, gpr, j, usc);
                                uv += w * s * xv;
                            }
                            // SAFETY: disjoint row ranges per worker.
                            unsafe { *out_addr.at(r) = silu_mul_limited(gv, uv, limit) };
                        }
                    });
                };
                dispatch_rows(pool, inter, &run);
                true
            }
            // Q8Row gate + Q8Row up — one row pass over both i8 streams.
            // Q8_2f stays out on purpose: its column field prescales the
            // activations PER TENSOR, which breaks this fn's shared
            // split_act contract — it keeps the two-dispatch path.
            (
                Self::Mapped {
                    dtype: TensorDtype::Q8Row,
                    row_scale: g_rs,
                    ..
                },
                Self::Mapped {
                    dtype: TensorDtype::Q8Row,
                    row_scale: u_rs,
                    ..
                },
            ) => {
                let g_bytes = gate.quant_bytes();
                let u_bytes = up.quant_bytes();
                let cols = gate.cols();
                let run = move |start: usize, end: usize| {
                    for r in start..end {
                        let gv = q8_row_dot(&g_bytes[r * cols..(r + 1) * cols], act) * g_rs[r];
                        let uv = q8_row_dot(&u_bytes[r * cols..(r + 1) * cols], act) * u_rs[r];
                        // SAFETY: disjoint row ranges per worker.
                        unsafe { *out_addr.at(r) = silu_mul_limited(gv, uv, limit) };
                    }
                };
                dispatch_rows(pool, inter, &run);
                true
            }
            // Q1T gate + Q1T up
            (
                Self::Mapped {
                    dtype: TensorDtype::Q1T,
                    ..
                },
                Self::Mapped {
                    dtype: TensorDtype::Q1T,
                    ..
                },
            ) => {
                const TILE: usize = cortiq_core::quant::Q1T_TILE;
                let g_bytes = gate.quant_bytes();
                let u_bytes = up.quant_bytes();
                let gpr = gate.cols() / GROUP_SIZE;
                let (g_rp, g_ent, g_ov) = q1t_overlay(g_bytes, inter * gpr * TILE, inter);
                let (u_rp, u_ent, u_ov) = q1t_overlay(u_bytes, inter * gpr * TILE, inter);
                let run = move |start: usize, end: usize| {
                    for r in start..end {
                        let mut gv = q1t_dot_row_i8(g_bytes, r, gpr, &act.xq) * act.sx;
                        let mut uv = q1t_dot_row_i8(u_bytes, r, gpr, &act.xq) * act.sx;
                        for &(j, xv) in &act.outliers {
                            gv += q1t_base_weight(g_bytes, r, gpr, j) * xv;
                            uv += q1t_base_weight(u_bytes, r, gpr, j) * xv;
                        }
                        gv += q1t_row_outlier_correction(g_bytes, r, g_rp, g_ent, g_ov, x_ref);
                        uv += q1t_row_outlier_correction(u_bytes, r, u_rp, u_ent, u_ov, x_ref);
                        // SAFETY: disjoint row ranges per worker.
                        unsafe { *out_addr.at(r) = silu_mul_limited(gv, uv, limit) };
                    }
                };
                dispatch_rows(pool, inter, &run);
                true
            }
            _ => false,
        }
    }

    /// Every routed expert's fused gate/up/SiLU under ONE pool dispatch.
    ///
    /// The per-expert path pays a pool barrier per expert per stage: at 9
    /// experts over 40 layers that is ~720 barriers a token, and a decode
    /// profile of Qwen3.6-35B-A3B showed the pool parked in
    /// `psynch_cvwait` about twice as long as it spent computing. Laying
    /// every expert's rows end-to-end in one virtual row space collapses
    /// the stage to a single dispatch. The per-row body is the
    /// single-expert q4tp arm verbatim, so outputs are bit-identical.
    ///
    /// `false` = something is outside the fused q4tp kernel (dtype, shape,
    /// or a transformed tensor); the caller walks the ordinary per-expert
    /// path. Float activations use the same exact scalar rows, still fused
    /// under one pool dispatch.
    pub fn moe_gate_up_many(
        pairs: &[(&QTensor, &QTensor)],
        x: &[f32],
        outs: &mut [Vec<f32>],
        pool: Option<&Pool>,
    ) -> bool {
        Self::moe_gate_up_many_limited(pairs, x, outs, 0.0, pool)
    }

    /// Batched gate/up/SiLU with the optional GLM clamp.  The public legacy
    /// helper above keeps its historical unclamped semantics; callers that
    /// implement a reference with a positive SwiGLU limit use this variant.
    pub fn moe_gate_up_many_limited(
        pairs: &[(&QTensor, &QTensor)],
        x: &[f32],
        outs: &mut [Vec<f32>],
        limit: f32,
        pool: Option<&Pool>,
    ) -> bool {
        if Self::any_exact_cpu_default_pairs(pairs) {
            return float_activations_scope(|| {
                Self::moe_gate_up_many_limited(pairs, x, outs, limit, pool)
            });
        }
        if pairs.is_empty() || pairs.len() != outs.len() {
            return false;
        }
        if pairs.iter().any(|(g, u)| g.per_tensor_only() || u.per_tensor_only()) {
            return false;
        }
        if !a8w8_enabled() {
            if limit > 0.0 {
                // The exact-row fallback applies no SwiGLU clamp; the
                // caller's per-expert path carries it instead.
                return false;
            }
            let groups = vec![vec![0]; pairs.len()];
            return Self::moe_gate_up_rows(pairs, &groups, x, outs, pool);
        }
        let inter = pairs[0].0.rows();
        let cols = pairs[0].0.cols();
        if cols % GROUP_SIZE != 0 {
            return false;
        }
        let gpr = cols / GROUP_SIZE;
        // Uniform layout across every routed pair: q4tp, or the 2-bit
        // profile's q2tp gate/up (the W2 class). Mixed sets refuse.
        let q2 = matches!(
            pairs[0].0,
            Self::Mapped {
                dtype: TensorDtype::Q2TiledP,
                ..
            }
        );
        let want = if q2 {
            TensorDtype::Q2TiledP
        } else {
            TensorDtype::Q4TiledP
        };
        let mut views = Vec::with_capacity(pairs.len() * 2);
        for ((g, u), o) in pairs.iter().zip(outs.iter()) {
            let both = matches!(g, Self::Mapped { dtype, .. } if *dtype == want)
                && matches!(u, Self::Mapped { dtype, .. } if *dtype == want);
            if !both
                || g.rows() != inter
                || u.rows() != inter
                || g.cols() != cols
                || u.cols() != cols
                || o.len() != inter
            {
                return false;
            }
            let mk = if q2 { Q4tpView::new_q2 } else { Q4tpView::new };
            views.push(mk(g.quant_bytes(), inter, cols));
            views.push(mk(u.quant_bytes(), inter, cols));
        }
        let act = split_act(x);
        let q2act = q2.then(|| Q2Act::new(&act.xq, gpr));
        let (act, q2act) = (&act, &q2act);
        let ptrs: Vec<SendMut> = outs.iter_mut().map(|o| SendMut(o.as_mut_ptr())).collect();
        let (views, ptrs) = (&views, &ptrs);
        let run = |start: usize, end: usize| {
            with_krows(gpr, |gsc, usc| {
                for flat in start..end {
                    let (e, r) = (flat / inter, flat % inter);
                    let gv_view = &views[e * 2];
                    let uv_view = &views[e * 2 + 1];
                    gv_view.scales_into(r, gpr, gsc);
                    uv_view.scales_into(r, gpr, usc);
                    let (mut gv, mut uv) = if let Some(a) = q2act {
                        (
                            dot_q2tp_row_i8(gv_view.nib, r, gpr, a, gsc) * act.sx,
                            dot_q2tp_row_i8(uv_view.nib, r, gpr, a, usc) * act.sx,
                        )
                    } else {
                        (
                            dot_q4tp_row_i8(gv_view.nib, r, gpr, &act, gsc) * act.sx,
                            dot_q4tp_row_i8(uv_view.nib, r, gpr, &act, usc) * act.sx,
                        )
                    };
                    for &(j, xv) in &act.outliers {
                        let (og, ou) = if q2 {
                            (
                                q2tp_outlier(gv_view.nib, r, gpr, j, gsc),
                                q2tp_outlier(uv_view.nib, r, gpr, j, usc),
                            )
                        } else {
                            (
                                q4tp_outlier(gv_view.nib, r, gpr, j, gsc),
                                q4tp_outlier(uv_view.nib, r, gpr, j, usc),
                            )
                        };
                        gv += og.0 * og.1 * xv;
                        uv += ou.0 * ou.1 * xv;
                    }
                    // SAFETY: one worker owns each (expert, row) pair.
                    unsafe { *ptrs[e].at(r) = silu_mul_limited(gv, uv, limit) };
                }
            });
        };
        dispatch_rows(pool, pairs.len() * inter, &run);
        true
    }

    /// Every routed expert's down projection, weighted and summed into
    /// `out`, under ONE pool dispatch.
    ///
    /// Partitioned by OUTPUT row rather than by expert: each row is owned
    /// by a single worker, so the experts are summed in the caller's order
    /// — the same sequence of f32 adds the serial `out[i] += w·eo[i]` loop
    /// performs, hence bit-identical. Partitioning by expert instead would
    /// race on the shared accumulator.
    pub fn moe_down_many(
        downs: &[&QTensor],
        gs: &[Vec<f32>],
        weights: &[f32],
        out: &mut [f32],
        pool: Option<&Pool>,
    ) -> bool {
        if Self::any_exact_cpu_default(downs) {
            return float_activations_scope(|| {
                Self::moe_down_many(downs, gs, weights, out, pool)
            });
        }
        if downs.is_empty() || downs.len() != gs.len() || downs.len() != weights.len() {
            return false;
        }
        if downs.iter().any(|d| d.per_tensor_only()) {
            return false;
        }
        if !a8w8_enabled() {
            let mut terms = vec![vec![0.0; out.len()]; downs.len()];
            if !Self::moe_down_rows(downs, &vec![1; downs.len()], gs, &mut terms, pool) {
                return false;
            }
            out.fill(0.0);
            for (row, &w) in terms.iter().zip(weights) {
                for (o, &v) in out.iter_mut().zip(row) {
                    *o += w * v;
                }
            }
            return true;
        }
        let rows = out.len();
        let cols = downs[0].cols();
        if cols % GROUP_SIZE != 0 {
            return false;
        }
        let gpr = cols / GROUP_SIZE;
        let mut views = Vec::with_capacity(downs.len());
        for (d, g) in downs.iter().zip(gs.iter()) {
            if !matches!(
                d,
                Self::Mapped {
                    dtype: TensorDtype::Q4TiledP,
                    ..
                }
            ) || d.rows() != rows
                || d.cols() != cols
                || g.len() != cols
            {
                return false;
            }
            views.push(Q4tpView::new(d.quant_bytes(), rows, cols));
        }
        // One int8 split per expert — the activation vectors differ.
        let acts: Vec<SplitAct> = gs.iter().map(|g| split_act(g)).collect();
        // Partitioned by OUTPUT row, with the experts folded inside: each
        // row is owned by one worker, so they are summed in the caller's
        // order — the same f32 sequence the serial `out[i] += w·eo[i]`
        // loop produces. Partitioning by expert instead would either race
        // on the accumulator or need a scratch plane and a second pass;
        // measured, that variant was a wash, so this keeps the simpler
        // shape.
        let out_addr = SendMut(out.as_mut_ptr());
        let (views, acts, weights) = (&views, &acts, &weights);
        let run = |start: usize, end: usize| {
            with_krow(gpr, |sc| {
                for r in start..end {
                    let mut acc = 0f32;
                    for (e, v) in views.iter().enumerate() {
                        v.scales_into(r, gpr, sc);
                        let a = &acts[e];
                        let mut d = dot_q4tp_row_i8(v.nib, r, gpr, &a, sc) * a.sx;
                        for &(j, xv) in &a.outliers {
                            let (w, s) = q4tp_outlier(v.nib, r, gpr, j, sc);
                            d += w * s * xv;
                        }
                        acc += weights[e] * d;
                    }
                    // SAFETY: disjoint row ranges per worker.
                    unsafe { *out_addr.at(r) = acc };
                }
            });
        };
        dispatch_rows(pool, rows, &run);
        true
    }

    /// `moe_gate_up_many` for SEVERAL tokens at once, decode-exact: expert
    /// `e` (`pairs[e]`, q4tp) serves the tokens `groups[e]` (row indices
    /// into `xs`, each `cols` wide). Every (expert, token) output is
    /// bit-identical to `moe_gate_up_many` run on that token alone — the
    /// same int8 activation split, VNNI dots, outlier terms and inline
    /// SiLU — while each weight row is read once for all the tokens routed
    /// to its expert (the speculative verify's expert sharing). `outs` is
    /// flat in (expert, token-of-group) order. False = not covered (not
    /// q4tp): the caller takes the per-token path. With float activations,
    /// the exact scalar row kernel replaces the int8 dot without changing
    /// the shared dispatch or route-order reduction.
    pub fn moe_gate_up_rows(
        pairs: &[(&QTensor, &QTensor)],
        groups: &[Vec<usize>],
        xs: &[f32],
        outs: &mut [Vec<f32>],
        pool: Option<&Pool>,
    ) -> bool {
        if Self::any_exact_cpu_default_pairs(pairs) {
            return float_activations_scope(|| {
                Self::moe_gate_up_rows(pairs, groups, xs, outs, pool)
            });
        }
        if pairs.is_empty() || pairs.len() != groups.len() {
            return false;
        }
        if pairs.iter().any(|(g, u)| g.per_tensor_only() || u.per_tensor_only()) {
            return false;
        }
        let inter = pairs[0].0.rows();
        let cols = pairs[0].0.cols();
        let n_pairs: usize = groups.iter().map(|g| g.len()).sum();
        if cols == 0 || cols % GROUP_SIZE != 0 || outs.len() != n_pairs || xs.len() % cols != 0 {
            return false;
        }
        let b = xs.len() / cols;
        let gpr = cols / GROUP_SIZE;
        let mut views = Vec::with_capacity(pairs.len() * 2);
        for (g, u) in pairs {
            let q4tp = |t: &QTensor| {
                matches!(
                    t,
                    Self::Mapped {
                        dtype: TensorDtype::Q4TiledP,
                        ..
                    }
                )
            };
            if g.has_prism_contract()
                || u.has_prism_contract()
                || !q4tp(g)
                || !q4tp(u)
                || g.rows() != inter
                || u.rows() != inter
                || g.cols() != cols
                || u.cols() != cols
            {
                return false;
            }
            views.push(Q4tpView::new(g.quant_bytes(), inter, cols));
            views.push(Q4tpView::new(u.quant_bytes(), inter, cols));
        }
        if outs.iter().any(|o| o.len() != inter) || groups.iter().flatten().any(|&t| t >= b) {
            return false;
        }
        let quantized = a8w8_enabled();
        let acts: Vec<SplitAct> = if quantized {
            (0..b)
                .map(|t| split_act(&xs[t * cols..(t + 1) * cols]))
                .collect()
        } else {
            Vec::new()
        };
        let mut offs = Vec::with_capacity(groups.len());
        let mut o = 0usize;
        for g in groups {
            offs.push(o);
            o += g.len();
        }
        let ptrs: Vec<SendMut> = outs.iter_mut().map(|o| SendMut(o.as_mut_ptr())).collect();
        let (views, ptrs, acts, offs) = (&views, &ptrs, &acts, &offs);
        let run = |start: usize, end: usize| {
            let (mut gsc, mut usc) = (vec![0f32; gpr], vec![0f32; gpr]);
            for flat in start..end {
                let (e, r) = (flat / inter, flat % inter);
                let (gv_view, uv_view) = (&views[e * 2], &views[e * 2 + 1]);
                gv_view.scales_into(r, gpr, &mut gsc);
                uv_view.scales_into(r, gpr, &mut usc);
                for (k, &t) in groups[e].iter().enumerate() {
                    if !quantized {
                        let x = &xs[t * cols..(t + 1) * cols];
                        let gv = q4tp_row_exact(gv_view.nib, r, gpr, x, &gsc);
                        let uv = q4tp_row_exact(uv_view.nib, r, gpr, x, &usc);
                        unsafe { *ptrs[offs[e] + k].at(r) = (gv / (1.0 + (-gv).exp())) * uv };
                        continue;
                    }
                    let act = &acts[t];
                    let mut gv = dot_q4tp_row_i8(gv_view.nib, r, gpr, &act, &gsc) * act.sx;
                    let mut uv = dot_q4tp_row_i8(uv_view.nib, r, gpr, &act, &usc) * act.sx;
                    for &(j, xv) in &act.outliers {
                        let og = q4tp_outlier(gv_view.nib, r, gpr, j, &gsc);
                        let ou = q4tp_outlier(uv_view.nib, r, gpr, j, &usc);
                        gv += og.0 * og.1 * xv;
                        uv += ou.0 * ou.1 * xv;
                    }
                    let silu_g = gv / (1.0 + (-gv).exp());
                    // SAFETY: one worker owns each (expert, row) cell of
                    // every output of the expert's group.
                    unsafe { *ptrs[offs[e] + k].at(r) = silu_g * uv };
                }
            }
        };
        dispatch_rows(pool, pairs.len() * inter, &run);
        true
    }

    /// The per-(expert, token) down terms `moe_down_many` weights and sums,
    /// for SEVERAL tokens: `outs[p][o] = down_e[o] · gs[p]` (int8 split of
    /// `gs[p]`, VNNI dot, outlier terms — bit-identical to that kernel's
    /// `d`), each down row read once for its expert's whole group. The
    /// caller sums `w·d` per token in its route order, which reproduces
    /// `moe_down_many`'s f32 sequence exactly. Layout as `moe_gate_up_rows`.
    pub fn moe_down_rows(
        downs: &[&QTensor],
        group_lens: &[usize],
        gs: &[Vec<f32>],
        outs: &mut [Vec<f32>],
        pool: Option<&Pool>,
    ) -> bool {
        if Self::any_exact_cpu_default(downs) {
            return float_activations_scope(|| {
                Self::moe_down_rows(downs, group_lens, gs, outs, pool)
            });
        }
        if downs.is_empty() || downs.len() != group_lens.len() {
            return false;
        }
        if downs.iter().any(|d| d.per_tensor_only()) {
            return false;
        }
        let rows = downs[0].rows();
        let cols = downs[0].cols();
        let n_pairs: usize = group_lens.iter().sum();
        if cols == 0 || cols % GROUP_SIZE != 0 || gs.len() != n_pairs || outs.len() != n_pairs {
            return false;
        }
        let gpr = cols / GROUP_SIZE;
        let mut views = Vec::with_capacity(downs.len());
        for d in downs {
            if d.has_prism_contract()
                || !matches!(
                    d,
                    Self::Mapped {
                        dtype: TensorDtype::Q4TiledP,
                        ..
                    }
                )
                || d.rows() != rows
                || d.cols() != cols
            {
                return false;
            }
            views.push(Q4tpView::new(d.quant_bytes(), rows, cols));
        }
        if gs.iter().any(|g| g.len() != cols) || outs.iter().any(|o| o.len() != rows) {
            return false;
        }
        let quantized = a8w8_enabled();
        let acts: Vec<SplitAct> = if quantized {
            gs.iter().map(|g| split_act(g)).collect()
        } else {
            Vec::new()
        };
        let mut offs = Vec::with_capacity(group_lens.len());
        let mut o = 0usize;
        for &l in group_lens {
            offs.push(o);
            o += l;
        }
        let ptrs: Vec<SendMut> = outs.iter_mut().map(|o| SendMut(o.as_mut_ptr())).collect();
        let (views, ptrs, acts, offs) = (&views, &ptrs, &acts, &offs);
        let run = |start: usize, end: usize| {
            let mut sc = vec![0f32; gpr];
            for flat in start..end {
                let (e, r) = (flat / rows, flat % rows);
                let v = &views[e];
                v.scales_into(r, gpr, &mut sc);
                for k in 0..group_lens[e] {
                    if !quantized {
                        let d = q4tp_row_exact(v.nib, r, gpr, &gs[offs[e] + k], &sc);
                        unsafe { *ptrs[offs[e] + k].at(r) = d };
                        continue;
                    }
                    let a = &acts[offs[e] + k];
                    let mut d = dot_q4tp_row_i8(v.nib, r, gpr, &a, &sc) * a.sx;
                    for &(j, xv) in &a.outliers {
                        let (w, s) = q4tp_outlier(v.nib, r, gpr, j, &sc);
                        d += w * s * xv;
                    }
                    // SAFETY: one worker owns each (expert, row) cell.
                    unsafe { *ptrs[offs[e] + k].at(r) = d };
                }
            }
        };
        dispatch_rows(pool, downs.len() * rows, &run);
        true
    }

    /// Whole experts for SEVERAL tokens in one dispatch: expert `e`
    /// (`experts[e]` = its gate, up and down, q4tp) serves the tokens
    /// `groups[e]` (row indices into `xs`, each `hidden` wide), and
    /// `out[p]` (`hidden` wide, flat in (expert, token-of-group) order) is
    /// the term `down_e · (silu(gate_e · x) ⊙ (up_e · x))` the caller weights
    /// and sums. The math of `moe_gate_up_rows` followed by `moe_down_rows`
    /// (the same int8 activation split, outlier terms and SiLU) with every
    /// row's sum taken in sixteen float lanes and the SiLU's exponent a
    /// sixteen-lane polynomial, so a value differs from theirs by rounding
    /// only; the work is one dispatch and one pass over the weights at the
    /// speed of the memory bus (see `qtensor/moe_fast.rs`). False =
    /// not covered (no AVX-512 VNNI, not q4tp, float activations, a shape
    /// outside 64-wide steps): the caller takes the two row kernels.
    pub fn moe_expert_rows_fast(
        experts: &[(&QTensor, &QTensor, &QTensor)],
        groups: &[Vec<usize>],
        xs: &[f32],
        out: &mut [f32],
        pool: Option<&Pool>,
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            moe_fast::run(experts, groups, xs, out, pool)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (experts, groups, xs, out, pool);
            false
        }
    }

    /// Turn the clock of [`QTensor::moe_expert_rows_fast`] on or off; returns what it was.
    pub fn moe_expert_rows_fast_prof(on: bool) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            moe_fast::PROF_ON.swap(on, Ordering::Relaxed)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = on;
            false
        }
    }

    /// What the clock of [`QTensor::moe_expert_rows_fast`] summed since the last call, as one line; `None`
    /// when the kernel did not run.
    pub fn moe_expert_rows_fast_prof_take() -> Option<String> {
        #[cfg(target_arch = "x86_64")]
        {
            let p = moe_fast::prof_take();
            let (calls, parts, experts) = (p[0], p[1], p[2]);
            if calls == 0 || parts == 0 || experts == 0 {
                return None;
            }
            // thread time a phase took of an expert, microseconds
            let us = |ns: u64| ns as f64 / 1e3 / experts as f64;
            let call = |ns: u64| ns as f64 / 1e3 / calls as f64;
            Some(format!(
                "{calls} calls of {:.1} threads, {experts} experts, {} pairs, outliers {:.1} a token row and {:.1} a gate row; \
                 a call {:.0} us of setup ({:.0} the tokens' split) and {:.0} us of wall; thread time an expert, us: \
                 entry {:.0}, gate/up {:.0}, gate rows {:.0}, down {:.0}, waiting {:.0}",
                parts as f64 / calls as f64,
                p[3],
                p[5] as f64 / p[4].max(1) as f64,
                p[6] as f64 / p[3].max(1) as f64,
                call(p[7]),
                call(p[8]),
                call(p[9]),
                us(p[10]),
                us(p[11]),
                us(p[12]),
                us(p[13]),
                us(p[14]),
            ))
        }
        #[cfg(not(target_arch = "x86_64"))]
        None
    }

    /// Set a knob of [`QTensor::moe_expert_rows_fast`] for the calls to come: 0 = the bytes of weights a
    /// row prefetches ahead of itself, 1 and 2 = the blocks of rows a core takes at a time of gate/up
    /// and of down. For a measurement that compares them in one process; the defaults come from
    /// `CMF_QWEN_CPU_PF` and `CMF_QWEN_CPU_CLAIM`. Returns the knob's value before the call.
    pub fn moe_expert_rows_fast_tune(knob: usize, value: usize) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            moe_fast::set_tune(knob, value)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (knob, value);
            0
        }
    }

    /// Latent (Edge0) experts on the host: expert `i` = `experts[i]` (gate, up `[ff, cols]`, down
    /// `[cols, ff]`, all `nvfp4` file tensors) takes the input rows `groups[i]` of `xs` (`[row][cols]`);
    /// `out` gets one `[cols]` row per pair, expert after expert. False: a tensor is not `nvfp4` of
    /// those shapes.
    pub fn nvfp4_latent_rows(
        experts: &[(&QTensor, &QTensor, &QTensor)],
        groups: &[Vec<usize>],
        xs: &[f32],
        out: &mut [f32],
        pool: Option<&Pool>,
    ) -> bool {
        let Some(&(g0, _, _)) = experts.first() else { return true };
        let (ff, cols) = (g0.rows(), g0.cols());
        let mut views = Vec::with_capacity(experts.len());
        for &(g, u, d) in experts {
            let ok = [g, u, d].iter().all(|t| t.is_nvfp4())
                && g.rows() == ff
                && u.rows() == ff
                && g.cols() == cols
                && u.cols() == cols
                && d.rows() == cols
                && d.cols() == ff;
            if !ok {
                return false;
            }
            views.push((g.quant_bytes(), u.quant_bytes(), d.quant_bytes()));
        }
        let pairs: usize = groups.iter().map(|g| g.len()).sum();
        if out.len() < pairs * cols || groups.len() != experts.len() {
            return false;
        }
        nvfp4::latent_rows(&views, ff, cols, groups, xs, out, pool);
        true
    }

    /// Whether this host has the cores for [`QTensor::moe_expert_rows_fast`] (AVX-512 VNNI with the int8
    /// activation path on).
    pub fn moe_expert_rows_fast_available() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            avx512vnni_enabled() && a8w8_enabled()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }
}

/// Batched q8 kernel: same math as qmatvec, the row makes a single
/// pass from memory for the whole batch.
/// Accelerate CBLAS — the Apple AMX matrix units, the same engine
/// llama.cpp's `-ngl 0` prefill rides via ggml-blas.
#[cfg(target_os = "macos")]
mod accel_blas {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        pub fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn accel_gemm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_ACCEL").map(|v| v != "0").unwrap_or(true))
}

/// Does a batch of `b` through a `rows × cols` matrix go to the matrix unit?
/// A large matrix always; a smaller one when the batch makes up for it. By the
/// size of the matrix alone the attention of a 576-wide model (q 576 × 576, k
/// and v 192 × 576) stayed on the int8 dots and took 1.5 s of a 2 048-token
/// prompt, its FFN with three times the weights 0.6 s. Tiny test models stay
/// on the exact integer path.
#[cfg(target_os = "macos")]
fn accel_pays(b: usize, rows: usize, cols: usize) -> bool {
    b >= 8
        && (rows * cols >= 500_000 || (rows * cols >= 50_000 && b * rows * cols >= 16_000_000))
        && accel_gemm_enabled()
}

/// Off macOS the "accel" GEMM is the portable NEON micro-kernel below —
/// same entry point, so the batched-attention path opens on mobile.
#[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
pub(crate) fn accel_gemm_enabled() -> bool {
    true
}

/// On x86-64 the "accel" GEMM is the AVX2 micro-kernel below, so the
/// batched attention opens there too; `CMF_CPU_ATTEND=0` keeps the
/// per-position attend, and a CPU without AVX2/FMA never leaves it.
#[cfg(all(target_arch = "x86_64", not(target_os = "macos")))]
pub(crate) fn accel_gemm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::env::var("CMF_CPU_ATTEND").map(|v| v != "0").unwrap_or(true)
    })
}

/// Any other architecture has no CPU micro-GEMM: the per-position attend.
#[cfg(not(any(target_os = "macos", target_arch = "aarch64", target_arch = "x86_64")))]
#[allow(dead_code)]
pub(crate) fn accel_gemm_enabled() -> bool {
    false
}

/// Portable NEON f32 GEMM (row-major, optional Bᵀ), the mobile stand-in for
/// Accelerate in the batched attention (Q·Kᵀ and P·V): C[m,n] = alpha·A[m,k]
/// × B, `b_mat` as [k,n], or as [n,k] with `b_rows_are_n`. Both sides are
/// copied into strips the 8×12 kernel reads in order, 256 of the sum's terms
/// at a time, so a strip of B stays in L1 and the strips of A in L2.
///
/// A cell is one chain of fmas in the order of the sum, as in the 4×8 loop
/// this replaced, so it holds the same bits; only the tail rows and columns,
/// which that loop summed without fma, may differ in the last one. It read B
/// where it lay
/// and got half of what the core can do: a Cortex-A78 at 2.05 GHz (Snapdragon
/// 778G, 16.4 billion fmas a second) ran Q·Kᵀ at 8.9 and P·V over 1 412 rows
/// at 6.9, and the two were 44 % of a 4 096-token prompt of a 360M model.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn neon_gemm_rm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b_mat: &[f32],
    ldb: usize,
    b_rows_are_n: bool,
    c: &mut [f32],
    ldc: usize,
) {
    const KC: usize = 256;
    if m == 0 || n == 0 {
        return;
    }
    assert!(ldc >= n && c.len() >= (m - 1) * ldc + n);
    if k == 0 {
        (0..m).for_each(|r| c[r * ldc..r * ldc + n].fill(0.0));
        return;
    }
    let (rows, width) = if b_rows_are_n { (n, k) } else { (k, n) };
    assert!(lda >= k && a.len() >= (m - 1) * lda + k);
    assert!(ldb >= width && b_mat.len() >= (rows - 1) * ldb + width);
    thread_local! {
        static STRIPS: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    STRIPS.with(|s| {
        let (pa, pb) = &mut *s.borrow_mut();
        let deep = KC.min(k);
        pa.resize(m.next_multiple_of(GEMM_MR) * deep, 0.0);
        pb.resize(n.next_multiple_of(GEMM_NR) * deep, 0.0);
        for pc in (0..k).step_by(KC) {
            let kb = KC.min(k - pc);
            for (j, t) in (0..n).step_by(GEMM_NR).zip(pb.chunks_exact_mut(GEMM_NR * kb)) {
                let w = GEMM_NR.min(n - j);
                if b_rows_are_n {
                    gemm_strip::<GEMM_NR>(&b_mat[j * ldb + pc..], ldb, w, kb, t);
                } else {
                    for (p, t) in t.chunks_exact_mut(GEMM_NR).enumerate() {
                        let row = &b_mat[(pc + p) * ldb + j..];
                        match row.first_chunk::<GEMM_NR>() {
                            Some(row) if w == GEMM_NR => t.copy_from_slice(row),
                            _ => {
                                t[..w].copy_from_slice(&row[..w]);
                                t[w..].fill(0.0);
                            }
                        }
                    }
                }
            }
            for (i, t) in (0..m).step_by(GEMM_MR).zip(pa.chunks_exact_mut(GEMM_MR * kb)) {
                gemm_strip::<GEMM_MR>(&a[i * lda + pc..], lda, GEMM_MR.min(m - i), kb, t);
            }
            let (first, al) = (pc == 0, if pc + kb == k { alpha } else { 1.0 });
            for (j, tb) in (0..n).step_by(GEMM_NR).zip(pb.chunks_exact(GEMM_NR * kb)) {
                let w = GEMM_NR.min(n - j);
                for (i, ta) in (0..m).step_by(GEMM_MR).zip(pa.chunks_exact(GEMM_MR * kb)) {
                    let h = GEMM_MR.min(m - i);
                    if h == GEMM_MR && w == GEMM_NR {
                        // SAFETY: both strips are `kb` deep; the tile lies in C (asserted above).
                        unsafe { gemm_kernel_8x12(kb, ta, tb, c.as_mut_ptr().add(i * ldc + j), ldc, first, al) };
                        continue;
                    }
                    let mut tile = [0f32; GEMM_MR * GEMM_NR];
                    for (r, t) in tile.chunks_exact_mut(GEMM_NR).enumerate().take(h) {
                        t[..w].copy_from_slice(&c[(i + r) * ldc + j..][..w]);
                    }
                    // SAFETY: the tile is the kernel's own size.
                    unsafe { gemm_kernel_8x12(kb, ta, tb, tile.as_mut_ptr(), GEMM_NR, first, al) };
                    for (r, t) in tile.chunks_exact(GEMM_NR).enumerate().take(h) {
                        c[(i + r) * ldc + j..][..w].copy_from_slice(&t[..w]);
                    }
                }
            }
        }
    });
}

/// Rows and columns of [`gemm_kernel_8x12`].
#[cfg(target_arch = "aarch64")]
const GEMM_MR: usize = 8;
#[cfg(target_arch = "aarch64")]
const GEMM_NR: usize = 12;

/// `h` rows of `x` (`stride` apart), `kb` values each, interleaved into `t` `N` at a
/// time; the missing rows of a short strip are zeros.
#[cfg(target_arch = "aarch64")]
fn gemm_strip<const N: usize>(x: &[f32], stride: usize, h: usize, kb: usize, t: &mut [f32]) {
    use core::arch::aarch64::*;
    assert!(h >= 1 && h <= N && N % 4 == 0 && t.len() >= N * kb && x.len() >= (h - 1) * stride + kb);
    let mut p = 0;
    if h == N {
        while p + 4 <= kb {
            for r in (0..N).step_by(4) {
                // SAFETY: four rows of four values inside `x`, sixteen places inside `t` (asserted above).
                unsafe {
                    let row = |i: usize| vld1q_f32(x.as_ptr().add((r + i) * stride + p));
                    let (a, b) = (vtrnq_f32(row(0), row(1)), vtrnq_f32(row(2), row(3)));
                    let o = t.as_mut_ptr().add(p * N + r);
                    vst1q_f32(o, vcombine_f32(vget_low_f32(a.0), vget_low_f32(b.0)));
                    vst1q_f32(o.add(N), vcombine_f32(vget_low_f32(a.1), vget_low_f32(b.1)));
                    vst1q_f32(o.add(2 * N), vcombine_f32(vget_high_f32(a.0), vget_high_f32(b.0)));
                    vst1q_f32(o.add(3 * N), vcombine_f32(vget_high_f32(a.1), vget_high_f32(b.1)));
                }
            }
            p += 4;
        }
    }
    for (p, t) in t[..N * kb].chunks_exact_mut(N).enumerate().skip(p) {
        for (r, t) in t.iter_mut().enumerate() {
            *t = if r < h { x[r * stride + p] } else { 0.0 };
        }
    }
}

/// One 8×12 tile: `c = (c + a·b)·alpha` over `kb` terms, or `c = a·b·alpha` with `first`.
/// `a` holds eight values a term, `b` twelve.
///
/// # Safety
/// `a` and `b` hold `kb` terms, `kb` > 0, and `c` has eight rows of twelve values `ldc` apart.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gemm_kernel_8x12(kb: usize, a: &[f32], b: &[f32], c: *mut f32, ldc: usize, first: bool, alpha: f32) {
    use core::arch::asm;
    debug_assert!(kb > 0 && a.len() >= GEMM_MR * kb && b.len() >= GEMM_NR * kb);
    // SAFETY: the caller's contract; every vector register is declared clobbered.
    unsafe {
        asm!(
            "dup v7.4s, {alpha:v}.s[0]",
            "cbnz {first:w}, 3f",
            "mov {r}, {c}",
            "ldp q8, q9, [{r}]", "ldr q10, [{r}, #32]", "add {r}, {r}, {ldc}",
            "ldp q11, q12, [{r}]", "ldr q13, [{r}, #32]", "add {r}, {r}, {ldc}",
            "ldp q14, q15, [{r}]", "ldr q16, [{r}, #32]", "add {r}, {r}, {ldc}",
            "ldp q17, q18, [{r}]", "ldr q19, [{r}, #32]", "add {r}, {r}, {ldc}",
            "ldp q20, q21, [{r}]", "ldr q22, [{r}, #32]", "add {r}, {r}, {ldc}",
            "ldp q23, q24, [{r}]", "ldr q25, [{r}, #32]", "add {r}, {r}, {ldc}",
            "ldp q26, q27, [{r}]", "ldr q28, [{r}, #32]", "add {r}, {r}, {ldc}",
            "ldp q29, q30, [{r}]", "ldr q31, [{r}, #32]",
            "b 2f",
            "3:",
            "movi v8.2d, #0", "movi v9.2d, #0", "movi v10.2d, #0", "movi v11.2d, #0",
            "movi v12.2d, #0", "movi v13.2d, #0", "movi v14.2d, #0", "movi v15.2d, #0",
            "movi v16.2d, #0", "movi v17.2d, #0", "movi v18.2d, #0", "movi v19.2d, #0",
            "movi v20.2d, #0", "movi v21.2d, #0", "movi v22.2d, #0", "movi v23.2d, #0",
            "movi v24.2d, #0", "movi v25.2d, #0", "movi v26.2d, #0", "movi v27.2d, #0",
            "movi v28.2d, #0", "movi v29.2d, #0", "movi v30.2d, #0", "movi v31.2d, #0",
            "2:",
            "ldp q2, q3, [{b}], #32", "ldr q4, [{b}], #16", "ldp q0, q1, [{a}], #32",
            "fmla v8.4s, v2.4s, v0.s[0]", "fmla v9.4s, v3.4s, v0.s[0]", "fmla v10.4s, v4.4s, v0.s[0]",
            "fmla v11.4s, v2.4s, v0.s[1]", "fmla v12.4s, v3.4s, v0.s[1]", "fmla v13.4s, v4.4s, v0.s[1]",
            "fmla v14.4s, v2.4s, v0.s[2]", "fmla v15.4s, v3.4s, v0.s[2]", "fmla v16.4s, v4.4s, v0.s[2]",
            "fmla v17.4s, v2.4s, v0.s[3]", "fmla v18.4s, v3.4s, v0.s[3]", "fmla v19.4s, v4.4s, v0.s[3]",
            "fmla v20.4s, v2.4s, v1.s[0]", "fmla v21.4s, v3.4s, v1.s[0]", "fmla v22.4s, v4.4s, v1.s[0]",
            "fmla v23.4s, v2.4s, v1.s[1]", "fmla v24.4s, v3.4s, v1.s[1]", "fmla v25.4s, v4.4s, v1.s[1]",
            "fmla v26.4s, v2.4s, v1.s[2]", "fmla v27.4s, v3.4s, v1.s[2]", "fmla v28.4s, v4.4s, v1.s[2]",
            "fmla v29.4s, v2.4s, v1.s[3]", "fmla v30.4s, v3.4s, v1.s[3]", "fmla v31.4s, v4.4s, v1.s[3]",
            "subs {k}, {k}, #1", "b.ne 2b",
            "fmul v8.4s, v8.4s, v7.4s", "fmul v9.4s, v9.4s, v7.4s", "fmul v10.4s, v10.4s, v7.4s",
            "fmul v11.4s, v11.4s, v7.4s", "fmul v12.4s, v12.4s, v7.4s", "fmul v13.4s, v13.4s, v7.4s",
            "fmul v14.4s, v14.4s, v7.4s", "fmul v15.4s, v15.4s, v7.4s", "fmul v16.4s, v16.4s, v7.4s",
            "fmul v17.4s, v17.4s, v7.4s", "fmul v18.4s, v18.4s, v7.4s", "fmul v19.4s, v19.4s, v7.4s",
            "fmul v20.4s, v20.4s, v7.4s", "fmul v21.4s, v21.4s, v7.4s", "fmul v22.4s, v22.4s, v7.4s",
            "fmul v23.4s, v23.4s, v7.4s", "fmul v24.4s, v24.4s, v7.4s", "fmul v25.4s, v25.4s, v7.4s",
            "fmul v26.4s, v26.4s, v7.4s", "fmul v27.4s, v27.4s, v7.4s", "fmul v28.4s, v28.4s, v7.4s",
            "fmul v29.4s, v29.4s, v7.4s", "fmul v30.4s, v30.4s, v7.4s", "fmul v31.4s, v31.4s, v7.4s",
            "stp q8, q9, [{c}]", "str q10, [{c}, #32]", "add {c}, {c}, {ldc}",
            "stp q11, q12, [{c}]", "str q13, [{c}, #32]", "add {c}, {c}, {ldc}",
            "stp q14, q15, [{c}]", "str q16, [{c}, #32]", "add {c}, {c}, {ldc}",
            "stp q17, q18, [{c}]", "str q19, [{c}, #32]", "add {c}, {c}, {ldc}",
            "stp q20, q21, [{c}]", "str q22, [{c}, #32]", "add {c}, {c}, {ldc}",
            "stp q23, q24, [{c}]", "str q25, [{c}, #32]", "add {c}, {c}, {ldc}",
            "stp q26, q27, [{c}]", "str q28, [{c}, #32]", "add {c}, {c}, {ldc}",
            "stp q29, q30, [{c}]", "str q31, [{c}, #32]",
            a = inout(reg) a.as_ptr() => _, b = inout(reg) b.as_ptr() => _, c = inout(reg) c => _,
            k = inout(reg) kb => _, r = out(reg) _, ldc = in(reg) ldc * 4, first = in(reg) first as u32,
            alpha = in(vreg) alpha,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _,
            out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _, out("v25") _,
            out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }
}

/// Off-macOS aarch64: the batched attention rides the NEON micro-GEMM.
#[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sgemm_rm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b_mat: &[f32],
    ldb: usize,
    b_rows_are_n: bool,
    c: &mut [f32],
    ldc: usize,
) {
    neon_gemm_rm(m, n, k, alpha, a, lda, b_mat, ldb, b_rows_are_n, c, ldc);
}

/// The portable micro-GEMM of the batched causal attention: NEON on
/// aarch64, AVX2 on x86-64. Same contract as `neon_gemm_rm`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn micro_gemm_rm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b_mat: &[f32],
    ldb: usize,
    b_rows_are_n: bool,
    c: &mut [f32],
    ldc: usize,
) {
    neon_gemm_rm(m, n, k, alpha, a, lda, b_mat, ldb, b_rows_are_n, c, ldc);
}

/// The portable micro-GEMM of the batched causal attention (x86-64 arm).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn micro_gemm_rm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b_mat: &[f32],
    ldb: usize,
    b_rows_are_n: bool,
    c: &mut [f32],
    ldc: usize,
) {
    x86_gemm_rm(m, n, k, alpha, a, lda, b_mat, ldb, b_rows_are_n, c, ldc);
}

/// Off-macOS x86-64: the batched attention rides the AVX2 micro-GEMM.
#[cfg(all(target_arch = "x86_64", not(target_os = "macos")))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sgemm_rm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b_mat: &[f32],
    ldb: usize,
    b_rows_are_n: bool,
    c: &mut [f32],
    ldc: usize,
) {
    x86_gemm_rm(m, n, k, alpha, a, lda, b_mat, ldb, b_rows_are_n, c, ldc);
}

/// Portable x86-64 f32 GEMM (row-major, optional Bᵀ): the x86 twin of
/// `neon_gemm_rm` for the batched causal attention (Q·Kᵀ and P·V). An
/// AVX2+FMA 4×16 micro-kernel with A broadcast against B panels, blocked
/// so a 128-column × 256-row slab of B stays in L2 while the rows of A
/// stream past it (the P·V multiply has k = context, so without the k
/// blocking V would be re-read once per four rows). Same contract:
/// C[m,n] = alpha·A[m,k] × B, B stored [k,n] — or [n,k] with
/// `b_rows_are_n`, which packs Bᵀ first (the attention callers never
/// take that arm: they pack Kᵀ themselves). Not a BLAS: the shapes are
/// attention panels, and the goal is the end of the per-position
/// quadratic wall on x86, not peak GEMM. Scalar on a CPU without
/// AVX2/FMA.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn x86_gemm_rm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b_mat: &[f32],
    ldb: usize,
    b_rows_are_n: bool,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    debug_assert!(a.len() >= (m - 1) * lda + k);
    debug_assert!(c.len() >= (m - 1) * ldc + n);
    if b_rows_are_n {
        debug_assert!(k == 0 || b_mat.len() >= (n - 1) * ldb + k);
        let mut bt = vec![0f32; k * n];
        for j in 0..n {
            for (p, &v) in b_mat[j * ldb..j * ldb + k].iter().enumerate() {
                bt[p * n + j] = v;
            }
        }
        return x86_gemm_rm(m, n, k, alpha, a, lda, &bt, n, false, c, ldc);
    }
    if k == 0 {
        for r in 0..m {
            c[r * ldc..r * ldc + n].fill(0.0);
        }
        return;
    }
    debug_assert!(b_mat.len() >= (k - 1) * ldb + n);
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the bounds hold (asserted above), and both features were
        // just detected on this CPU.
        unsafe { x86_gemm_avx2(m, n, k, alpha, a, lda, b_mat, ldb, c, ldc) }
    } else {
        for r in 0..m {
            for j in 0..n {
                let mut acc = 0f32;
                for p in 0..k {
                    acc += a[r * lda + p] * b_mat[p * ldb + j];
                }
                c[r * ldc + j] = acc * alpha;
            }
        }
    }
}

/// The AVX2+FMA body of `x86_gemm_rm` (B stored [k,n]). Loop nest:
/// column block (128) → k block (256) → four rows of A → 16-column
/// panel; the first k block starts the accumulators at zero, later ones
/// resume from C, the last one applies `alpha`.
///
/// # Safety
/// The caller has checked `avx2` and `fma` and the slice bounds
/// (`a` ≥ (m−1)·lda + k, `b` ≥ (k−1)·ldb + n, `c` ≥ (m−1)·ldc + n).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn x86_gemm_avx2(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    use core::arch::x86_64::*;
    const NC: usize = 128;
    const KC: usize = 256;
    unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let cp = c.as_mut_ptr();
        let al = _mm256_set1_ps(alpha);
        let mut jc = 0usize;
        while jc < n {
            let jend = (jc + NC).min(n);
            let mut pc = 0usize;
            while pc < k {
                let pend = (pc + KC).min(k);
                let (first, last) = (pc == 0, pend == k);
                let mut i = 0usize;
                while i < m {
                    let mi = (m - i).min(4);
                    let mut j = jc;
                    while j < jend {
                        let nj = (jend - j).min(16);
                        if mi == 4 && nj == 16 {
                            let a0 = ap.add(i * lda);
                            let a1 = ap.add((i + 1) * lda);
                            let a2 = ap.add((i + 2) * lda);
                            let a3 = ap.add((i + 3) * lda);
                            let c0 = cp.add(i * ldc + j);
                            let c1 = cp.add((i + 1) * ldc + j);
                            let c2 = cp.add((i + 2) * ldc + j);
                            let c3 = cp.add((i + 3) * ldc + j);
                            let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21, mut c30, mut c31) =
                                if first {
                                    let z = _mm256_setzero_ps();
                                    (z, z, z, z, z, z, z, z)
                                } else {
                                    (
                                        _mm256_loadu_ps(c0),
                                        _mm256_loadu_ps(c0.add(8)),
                                        _mm256_loadu_ps(c1),
                                        _mm256_loadu_ps(c1.add(8)),
                                        _mm256_loadu_ps(c2),
                                        _mm256_loadu_ps(c2.add(8)),
                                        _mm256_loadu_ps(c3),
                                        _mm256_loadu_ps(c3.add(8)),
                                    )
                                };
                            for p in pc..pend {
                                let bb = bp.add(p * ldb + j);
                                let b0 = _mm256_loadu_ps(bb);
                                let b1 = _mm256_loadu_ps(bb.add(8));
                                let x0 = _mm256_broadcast_ss(&*a0.add(p));
                                c00 = _mm256_fmadd_ps(x0, b0, c00);
                                c01 = _mm256_fmadd_ps(x0, b1, c01);
                                let x1 = _mm256_broadcast_ss(&*a1.add(p));
                                c10 = _mm256_fmadd_ps(x1, b0, c10);
                                c11 = _mm256_fmadd_ps(x1, b1, c11);
                                let x2 = _mm256_broadcast_ss(&*a2.add(p));
                                c20 = _mm256_fmadd_ps(x2, b0, c20);
                                c21 = _mm256_fmadd_ps(x2, b1, c21);
                                let x3 = _mm256_broadcast_ss(&*a3.add(p));
                                c30 = _mm256_fmadd_ps(x3, b0, c30);
                                c31 = _mm256_fmadd_ps(x3, b1, c31);
                            }
                            if last {
                                c00 = _mm256_mul_ps(c00, al);
                                c01 = _mm256_mul_ps(c01, al);
                                c10 = _mm256_mul_ps(c10, al);
                                c11 = _mm256_mul_ps(c11, al);
                                c20 = _mm256_mul_ps(c20, al);
                                c21 = _mm256_mul_ps(c21, al);
                                c30 = _mm256_mul_ps(c30, al);
                                c31 = _mm256_mul_ps(c31, al);
                            }
                            _mm256_storeu_ps(c0, c00);
                            _mm256_storeu_ps(c0.add(8), c01);
                            _mm256_storeu_ps(c1, c10);
                            _mm256_storeu_ps(c1.add(8), c11);
                            _mm256_storeu_ps(c2, c20);
                            _mm256_storeu_ps(c2.add(8), c21);
                            _mm256_storeu_ps(c3, c30);
                            _mm256_storeu_ps(c3.add(8), c31);
                        } else {
                            // Row-at-a-time tail: fewer than four rows left,
                            // or a panel narrower than 16 columns.
                            for r in 0..mi {
                                let ar = ap.add((i + r) * lda);
                                let cr = cp.add((i + r) * ldc + j);
                                let mut q = 0usize;
                                while q + 8 <= nj {
                                    let mut acc = if first {
                                        _mm256_setzero_ps()
                                    } else {
                                        _mm256_loadu_ps(cr.add(q))
                                    };
                                    for p in pc..pend {
                                        acc = _mm256_fmadd_ps(
                                            _mm256_broadcast_ss(&*ar.add(p)),
                                            _mm256_loadu_ps(bp.add(p * ldb + j + q)),
                                            acc,
                                        );
                                    }
                                    if last {
                                        acc = _mm256_mul_ps(acc, al);
                                    }
                                    _mm256_storeu_ps(cr.add(q), acc);
                                    q += 8;
                                }
                                while q < nj {
                                    let mut acc = if first { 0.0 } else { *cr.add(q) };
                                    for p in pc..pend {
                                        acc += *ar.add(p) * *bp.add(p * ldb + j + q);
                                    }
                                    if last {
                                        acc *= alpha;
                                    }
                                    *cr.add(q) = acc;
                                    q += 1;
                                }
                            }
                        }
                        j += nj;
                    }
                    i += mi;
                }
                pc = pend;
            }
            jc = jend;
        }
    }
}

/// Row-major f32 GEMM, exposed for offline tools (the AWNP pass builds a
/// per-layer projection and applies it to every expert; a naive triple loop
/// would turn a two-minute job into half an hour).
#[allow(clippy::too_many_arguments)]
pub fn sgemm_public(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b_mat: &[f32],
    ldb: usize,
    b_rows_are_n: bool,
    c: &mut [f32],
    ldc: usize,
) {
    #[cfg(any(target_os = "macos", target_arch = "aarch64"))]
    {
        sgemm_rm(m, n, k, alpha, a, lda, b_mat, ldb, b_rows_are_n, c, ldc);
    }
    // x86 without Accelerate has no sgemm_rm (the specialized paths there are
    // quantized kernels): the packed AVX/FMA/AVX-512 kernels of
    // matrixmultiply, single-threaded — offline callers split rows across
    // their own threads.
    #[cfg(not(any(target_os = "macos", target_arch = "aarch64")))]
    {
        if m == 0 || n == 0 {
            return;
        }
        assert!(a.len() >= (m - 1) * lda + k && c.len() >= (m - 1) * ldc + n);
        let (rsb, csb) = if b_rows_are_n { (1, ldb as isize) } else { (ldb as isize, 1) };
        assert!(k == 0 || b_mat.len() > if b_rows_are_n { (n - 1) * ldb + k - 1 } else { (k - 1) * ldb + n - 1 });
        // SAFETY: the asserts above bound every element the strides reach.
        unsafe {
            matrixmultiply::sgemm(
                m,
                k,
                n,
                alpha,
                a.as_ptr(),
                lda as isize,
                1,
                b_mat.as_ptr(),
                rsb,
                csb,
                0.0,
                c.as_mut_ptr(),
                ldc as isize,
                1,
            );
        }
    }
}

/// Row-major f32 GEMM on Accelerate: C[m,n] = alpha·A[m,k] × B(ᵀ).
/// `b_rows_are_n` = true multiplies by Bᵀ where B is stored [n, k].
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sgemm_rm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b_mat: &[f32],
    ldb: usize,
    b_rows_are_n: bool,
    c: &mut [f32],
    ldc: usize,
) {
    debug_assert!(a.len() >= (m - 1) * lda + k);
    debug_assert!(c.len() >= (m - 1) * ldc + n);
    // Test hook: route the attention GEMMs through the portable NEON
    // micro-kernel ON APPLE SILICON — how the mobile batched attend is
    // measured without a phone in the loop. (Intel macOS has no NEON —
    // the hook is a no-op there, Accelerate continues below.)
    #[cfg(target_arch = "aarch64")]
    if std::env::var("CMF_FORCE_NEON_GEMM")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        return neon_gemm_rm(m, n, k, alpha, a, lda, b_mat, ldb, b_rows_are_n, c, ldc);
    }
    unsafe {
        accel_blas::cblas_sgemm(
            101, // RowMajor
            111, // NoTrans A
            if b_rows_are_n { 112 } else { 111 },
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            lda as i32,
            b_mat.as_ptr(),
            ldb as i32,
            0.0,
            c.as_mut_ptr(),
            ldc as i32,
        );
    }
}

/// Prefill GEMM through Accelerate (macOS): dequantize q8 rows into
/// f32 tiles (scale folded in, pool-parallel) and multiply each tile
/// on the AMX with one row-major sgemm. Tiles live in cache, weights
/// stream once. Numerics are f32-GEMM (not the int8 dot): prefill
/// logits shift within f32 rounding — tolerance-class, like every
/// reduction-order change; decode (M=1) never takes this path.
#[cfg(target_os = "macos")]
fn qmatmat_accel(
    q: &[u8],
    row_scale: &[f32],
    pre: &[std::borrow::Cow<'_, [f32]>],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    // NOTE: double-buffering the dequant against the sgemm (a scoped
    // thread driving the pool on tile k+1 while the caller multiplies
    // tile k) was tried and LOST ~6%: Accelerate's sgemm is itself
    // multithreaded, and the dequant workers just steal its cores.
    const TR: usize = 2048;
    let b = pre.len();
    thread_local! {
        static XPANEL: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        static WTILE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    XPANEL.with(|xp| {
        WTILE.with(|wt| {
            let mut xpanel = xp.borrow_mut();
            xpanel.clear();
            for x in pre {
                xpanel.extend_from_slice(x);
            }
            let mut wtile = wt.borrow_mut();
            wtile.resize(TR * cols, 0.0);
            let mut r0 = 0usize;
            while r0 < rows {
                let tr = TR.min(rows - r0);
                // Dequant the tile (scale folded) — pool-parallel.
                let wt_addr = SendMut(wtile.as_mut_ptr());
                let run = |start: usize, end: usize| {
                    for r in start..end {
                        let row = &q[(r0 + r) * cols..(r0 + r + 1) * cols];
                        let s = row_scale[r0 + r];
                        // SAFETY: workers cover disjoint r ranges.
                        let dst =
                            unsafe { std::slice::from_raw_parts_mut(wt_addr.at(r * cols), cols) };
                        for (d, &v) in dst.iter_mut().zip(row) {
                            *d = (v as i8) as f32 * s;
                        }
                    }
                };
                dispatch_rows(pool, tr, &run);
                // C[b, tr] (at column r0 of out[b, rows]) = X · Wtileᵀ
                unsafe {
                    accel_blas::cblas_sgemm(
                        101, // RowMajor
                        111, // NoTrans A
                        112, // Trans B
                        b as i32,
                        tr as i32,
                        cols as i32,
                        1.0,
                        xpanel.as_ptr(),
                        cols as i32,
                        wtile.as_ptr(),
                        cols as i32,
                        0.0,
                        out.as_mut_ptr().add(r0),
                        rows as i32,
                    );
                }
                r0 += tr;
            }
        })
    });
}

fn qmatmat(
    q: &[u8],
    row_scale: &[f32],
    pre: &[std::borrow::Cow<'_, [f32]>],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    let b = pre.len();
    debug_assert_eq!(out.len(), b * rows);
    let _p = crate::cpuprof::spans::span("mm.qmatmat");
    // Big prefill batches ride the AMX (roadmap PR3): the row×batch
    // SDOT loop below peaks near the CPU's dot throughput, an order
    // below the matrix units. Small tensors and tiny test models stay
    // on the exact integer path.
    #[cfg(target_os = "macos")]
    if accel_pays(b, rows, cols) {
        qmatmat_accel(q, row_scale, pre, rows, cols, out, pool);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if sdot_enabled() {
        let all = split_cows_pooled(pre, pool);
        let out_addr = SendMut(out.as_mut_ptr());
        // Blocked 2×4 (mobile prefill: no AMX to fall back on — this
        // path IS the ARM prefill GEMM off Apple silicon), a panel of
        // columns at a time so that a row meets them in cache.
        let blocked_ok = blocked_enabled();
        let use_i8mm = i8mm_enabled();
        if blocked_ok {
            let panel = arm_panel(cols);
            let run = |start: usize, end: usize| {
                for (pi, acts) in all.chunks(panel).enumerate() {
                let abase = pi * panel;
                let mut o = start;
                while o < end {
                    if o + 2 <= end {
                        let r0 = &q[o * cols..(o + 1) * cols];
                        let r1 = &q[(o + 1) * cols..(o + 2) * cols];
                        let mut bi = 0usize;
                        while bi + 4 <= acts.len() {
                            let xs = [
                                acts[bi].xq.as_slice(),
                                acts[bi + 1].xq.as_slice(),
                                acts[bi + 2].xq.as_slice(),
                                acts[bi + 3].xq.as_slice(),
                            ];
                            let d = if use_i8mm {
                                unsafe { dot_i8_smmla_2x4(r0, r1, xs) }
                            } else {
                                unsafe { dot_i8_sdot_2x4(r0, r1, xs) }
                            };
                            for (r, row) in [r0, r1].into_iter().enumerate() {
                                for k in 0..4 {
                                    let act = &acts[bi + k];
                                    let mut v = d[r][k] as f32 * act.sx;
                                    for &(j, xv) in &act.outliers {
                                        v += (row[j] as i8) as f32 * xv;
                                    }
                                    unsafe {
                                        *out_addr.at((abase + bi + k) * rows + o + r) = v * row_scale[o + r]
                                    };
                                }
                            }
                            bi += 4;
                        }
                        while bi < acts.len() {
                            for (r, row) in [r0, r1].into_iter().enumerate() {
                                let v = row_dot_sdot(row, &acts[bi]) * row_scale[o + r];
                                unsafe { *out_addr.at((abase + bi) * rows + o + r) = v };
                            }
                            bi += 1;
                        }
                        o += 2;
                    } else {
                        let row = &q[o * cols..(o + 1) * cols];
                        for (bi, act) in acts.iter().enumerate() {
                            let v = row_dot_sdot(row, act) * row_scale[o];
                            unsafe { *out_addr.at((abase + bi) * rows + o) = v };
                        }
                        o += 1;
                    }
                }
                }
            };
            dispatch_rows(pool, rows, &run);
            return;
        }
        let run = |start: usize, end: usize| {
            for o in start..end {
                let row = &q[o * cols..(o + 1) * cols];
                for (bi, act) in all.iter().enumerate() {
                    let v = row_dot_sdot(row, act) * row_scale[o];
                    unsafe { *out_addr.at(bi * rows + o) = v };
                }
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    // x86 A8W8 batch. Non-VNNI parts take the BLOCKED 2×4 kernel
    // (roadmap P0: two weight rows' abs() stay in registers across four
    // activation streams); VNNI machines keep the per-row bias-trick
    // dot, which is already throughput-bound there.
    #[cfg(target_arch = "x86_64")]
    if avx2_a8w8_enabled() {
        let acts = {
            let _psa = crate::cpuprof::spans::span("mm.split_act");
            let a: Vec<SplitAct> = pre.iter().map(|x| split_act(x)).collect();
            drop(_psa);
            a
        };
        let out_addr = SendMut(out.as_mut_ptr());
        // CMF_X86_BLOCKED=0 forces the per-row path (paired in-process
        // A/B on noisy shared-vCPU hosts).
        let blocked_ok = blocked_enabled();
        if !avx512vnni_enabled() && blocked_ok && !row_exact() {
            let run = |start: usize, end: usize| {
                let mut o = start;
                while o < end {
                    if o + 2 <= end {
                        let r0 = &q[o * cols..(o + 1) * cols];
                        let r1 = &q[(o + 1) * cols..(o + 2) * cols];
                        let mut bi = 0usize;
                        while bi + 4 <= acts.len() {
                            let xs = [
                                acts[bi].xq.as_slice(),
                                acts[bi + 1].xq.as_slice(),
                                acts[bi + 2].xq.as_slice(),
                                acts[bi + 3].xq.as_slice(),
                            ];
                            let d = unsafe { dot_i8_i8_avx2_2x4(r0, r1, xs) };
                            for (r, row) in [r0, r1].into_iter().enumerate() {
                                for k in 0..4 {
                                    let act = &acts[bi + k];
                                    let mut v = d[r][k] as f32 * act.sx;
                                    for &(j, xv) in &act.outliers {
                                        v += (row[j] as i8) as f32 * xv;
                                    }
                                    unsafe {
                                        *out_addr.at((bi + k) * rows + o + r) = v * row_scale[o + r]
                                    };
                                }
                            }
                            bi += 4;
                        }
                        while bi < acts.len() {
                            for (r, row) in [r0, r1].into_iter().enumerate() {
                                let v = row_dot_avx2(row, &acts[bi]) * row_scale[o + r];
                                unsafe { *out_addr.at(bi * rows + o + r) = v };
                            }
                            bi += 1;
                        }
                        o += 2;
                    } else {
                        let row = &q[o * cols..(o + 1) * cols];
                        for (bi, act) in acts.iter().enumerate() {
                            let v = row_dot_avx2(row, act) * row_scale[o];
                            unsafe { *out_addr.at(bi * rows + o) = v };
                        }
                        o += 1;
                    }
                }
            };
            dispatch_rows(pool, rows, &run);
            return;
        }
        let run = |start: usize, end: usize| {
            for o in start..end {
                let row = &q[o * cols..(o + 1) * cols];
                for (bi, act) in acts.iter().enumerate() {
                    let v = row_dot_avx2(row, act) * row_scale[o];
                    unsafe { *out_addr.at(bi * rows + o) = v };
                }
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    // Exact float activations — an Embryo or Flint file's default, and
    // `CMF_SDOT=0`. This was a scalar loop: an Embryo-340M q8_2f prompt
    // read at 8.6 tok/s on an x86 core while the token path, on the
    // vector dot below, read 90. Every cell is now that dot, the one
    // `qmatvec` takes, so a batched prefill equals the token path cell for
    // cell; on x86 four tokens share one widening of the row.
    let out_addr = SendMut(out.as_mut_ptr());
    // ARM: the row widened once for a panel of columns, four of them at a
    // time, each summed as `dot_i8_f32` sums it. Embryo-340M on a phone:
    // 1 536 x 576 and 512 columns 6 -> 15 billion products a second.
    #[cfg(target_arch = "aarch64")]
    {
        let panel = arm_panel(4 * cols);
        let run = |start: usize, end: usize| {
            let mut wide = vec![0f32; cols];
            for (pi, xs) in pre.chunks(panel).enumerate() {
                for o in start..end {
                    let row = &q[o * cols..(o + 1) * cols];
                    let s = row_scale[o];
                    let (fours, rest) = xs.split_at(xs.len() & !3);
                    if !fours.is_empty() {
                        // SAFETY: neon is in every aarch64; `cols` values each.
                        unsafe { widen_i8_neon(row, &mut wide) };
                    }
                    for (f, x) in fours.chunks_exact(4).enumerate() {
                        // SAFETY: as above.
                        let d = unsafe { dot_wide_f32_x4_neon(&wide, [&x[0], &x[1], &x[2], &x[3]]) };
                        for (k, v) in d.into_iter().enumerate() {
                            // SAFETY: disjoint row ranges per worker.
                            unsafe { *out_addr.at((pi * panel + f * 4 + k) * rows + o) = v * s };
                        }
                    }
                    for (k, x) in rest.iter().enumerate() {
                        let v = dot_i8_f32(row, x) * s;
                        // SAFETY: disjoint row ranges per worker.
                        unsafe { *out_addr.at((pi * panel + fours.len() + k) * rows + o) = v };
                    }
                }
            }
        };
        dispatch_rows(pool, rows, &run);
    }
    #[cfg(not(target_arch = "aarch64"))]
    let run = |start: usize, end: usize| {
        for o in start..end {
            let row = &q[o * cols..(o + 1) * cols];
            let s = row_scale[o];
            let mut bi = 0usize;
            #[cfg(target_arch = "x86_64")]
            if avx2_enabled() {
                while bi + 4 <= b {
                    let xs = [&*pre[bi], &*pre[bi + 1], &*pre[bi + 2], &*pre[bi + 3]];
                    // SAFETY: AVX2+FMA checked; every stream holds `cols` values.
                    let d = unsafe { dot_i8_f32_avx2_x4(row, xs) };
                    for (k, v) in d.into_iter().enumerate() {
                        // SAFETY: disjoint row ranges per worker.
                        unsafe { *out_addr.at((bi + k) * rows + o) = v * s };
                    }
                    bi += 4;
                }
            }
            while bi < b {
                let v = dot_i8_f32(row, &pre[bi]) * s;
                // SAFETY: disjoint row ranges per worker.
                unsafe { *out_addr.at(bi * rows + o) = v };
                bi += 1;
            }
        }
    };
    #[cfg(not(target_arch = "aarch64"))]
    dispatch_rows(pool, rows, &run);
}

/// Split rows across pool workers (shared qmatvec pattern). Self-balancing
/// — see `Pool::run_rows` for why a static 1/n split is wrong here.
thread_local! {
    /// Rows a fused kernel dispatched from this thread may compute (`npu_silu_mul`:
    /// the rest of the rows are on the NPU). `usize::MAX`: all of them.
    static ROW_LIMIT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

fn dispatch_rows(pool: Option<&Pool>, rows: usize, run: &(dyn Fn(usize, usize) + Sync)) {
    let rows = rows.min(ROW_LIMIT.with(|c| c.get()));
    match pool {
        Some(pool) if rows >= 256 => pool.run_rows(rows, run),
        _ => run(0, rows),
    }
}

/// Split a q4_block blob into (packed nibbles, f16 group scales).
fn q4_split(bytes: &[u8], rows: usize, cols: usize) -> (&[u8], &[u8]) {
    let groups = rows * cols / GROUP_SIZE;
    bytes.split_at(groups * 16)
}

/// SIMD unpack for the dominant vbit width B=4 (94% of rows on the
/// log2-shape calibration): 16 packed bytes -> 32 centered i8 values.
/// vbit packs MSB-first, so the HIGH nibble is the even element
/// (opposite of q4_block's lo-first interleave). Centering is u-7.
#[inline]
fn vbit_fill4(data: &[u8], buf: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return vbit_fill4_neon(data, buf);
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_enabled() {
        return unsafe { vbit_fill4_avx2(data, buf) };
    }
    #[allow(unreachable_code)]
    for (blk, chunk) in buf.chunks_exact_mut(8).enumerate() {
        let u = unpack8::<4>(&data[blk * 4..]);
        for k in 0..8 {
            chunk[k] = (u[k] - 7) as i8 as u8;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vbit_fill4_neon(data: &[u8], buf: &mut [u8]) {
    // SAFETY: buf.len() is a multiple of GROUP_SIZE=32; data holds
    // buf.len()/2 packed bytes (validated at load).
    unsafe {
        use core::arch::aarch64::*;
        let n = buf.len();
        let mask = vdupq_n_u8(0x0F);
        let seven = vdupq_n_s8(7);
        let mut g = 0usize;
        while g * 32 + 32 <= n {
            let b = vld1q_u8(data.as_ptr().add(g * 16));
            let hi = vshrq_n_u8::<4>(b);
            let lo = vandq_u8(b, mask);
            let z0 = vsubq_s8(vreinterpretq_s8_u8(vzip1q_u8(hi, lo)), seven);
            let z1 = vsubq_s8(vreinterpretq_s8_u8(vzip2q_u8(hi, lo)), seven);
            vst1q_u8(buf.as_mut_ptr().add(g * 32), vreinterpretq_u8_s8(z0));
            vst1q_u8(buf.as_mut_ptr().add(g * 32 + 16), vreinterpretq_u8_s8(z1));
            g += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vbit_fill4_avx2(data: &[u8], buf: &mut [u8]) {
    // SAFETY: see vbit_fill4_neon.
    unsafe {
        use core::arch::x86_64::*;
        let n = buf.len();
        let mask = _mm_set1_epi8(0x0F);
        let seven = _mm256_set1_epi8(7);
        let mut g = 0usize;
        while g * 32 + 32 <= n {
            let b = _mm_loadu_si128(data.as_ptr().add(g * 16) as *const __m128i);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(b), mask);
            let lo = _mm_and_si128(b, mask);
            let z = _mm256_sub_epi8(
                _mm256_set_m128i(_mm_unpackhi_epi8(hi, lo), _mm_unpacklo_epi8(hi, lo)),
                seven,
            );
            _mm256_storeu_si256(buf.as_mut_ptr().add(g * 32) as *mut __m256i, z);
            g += 1;
        }
    }
}

/// Unpack 8 MSB-first B-bit values from exactly B bytes (fixed shifts —
/// no serial bit-buffer, auto-vectorizable). Every 32-value group starts
/// byte-aligned (32·B/8 is integral for B∈3..8), so groups decompose
/// into 4 such blocks.
#[inline(always)]
fn unpack8<const B: usize>(data: &[u8]) -> [i32; 8] {
    let mut acc = 0u64;
    for i in 0..B {
        acc = (acc << 8) | data[i] as u64;
    }
    let mask = (1u64 << B) - 1;
    let mut out = [0i32; 8];
    for (k, o) in out.iter_mut().enumerate() {
        *o = ((acc >> ((7 - k) * B)) & mask) as i32;
    }
    out
}

/// Fused vbit matvec straight from the mapped bytes (spec §3, P13
/// FIG.3): [u8 bits: rows][f16 scales: rows·cols/32][bit-packed rows,
/// MSB-first, byte-padded]. Row data offsets are precomputed at load
/// (`vbit_row_offsets`) — the per-call prefix scan was O(rows) pure
/// overhead on every matvec.
#[allow(clippy::too_many_arguments)]
fn vbitmatvec(
    bytes: &[u8],
    offsets: &[usize],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(out.len(), rows);
    debug_assert_eq!(offsets.len(), rows + 1);

    // SDOT path: unpack the row to centered i8 once, then per-group
    // int8 dot against the quantized activations — same A8W8 contract
    // as q8 (bounded noise; CMF_SDOT=0 keeps the exact scalar path).
    if a8w8_enabled() {
        let act = split_act(x);
        let out_addr = SendMut(out.as_mut_ptr());
        let run = move |start: usize, end: usize| {
            vbit_range_a8w8(bytes, offsets, x, &act, rows, cols, out_addr, start, end)
        };
        dispatch_rows(pool, rows, &run);
        return;
    }

    let out_addr = SendMut(out.as_mut_ptr());
    let run = move |start: usize, end: usize| {
        vbit_range_f32(bytes, offsets, x, rows, cols, out_addr, start, end)
    };
    dispatch_rows(pool, rows, &run);
}

/// One vbit row range via the A8W8 int8 path — kernel body of
/// `vbitmatvec`, extracted so multi-matrix jobs can drive it for
/// several tensors in one dispatch (b=8 rows go exact f32).
#[allow(clippy::too_many_arguments)]
fn vbit_range_a8w8(
    bytes: &[u8],
    offsets: &[usize],
    x: &[f32],
    act: &SplitAct,
    rows: usize,
    cols: usize,
    out: SendMut,
    start: usize,
    end: usize,
) {
    let ng = cols / GROUP_SIZE;
    let bits = &bytes[..rows];
    let sc_off = rows;
    let row_dot = |r: usize| -> f32 {
        let b = bits[r] as usize;
        let l = (1i32 << (b - 1)) - 1;
        let mask = (1u64 << b) - 1;
        let data = &bytes[offsets[r]..offsets[r + 1]];
        if b == 8 {
            // u−L reaches 128 → does not fit i8; exact f32 path.
            let (mut acc, mut nbits, mut idx) = (0u64, 0usize, 0usize);
            let mut dot = 0f32;
            for g in 0..ng {
                let so = (r * ng + g) * 2;
                let sgf = f16_to_f32(u16::from_le_bytes([
                    bytes[sc_off + so],
                    bytes[sc_off + so + 1],
                ]));
                let xg = &x[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
                let mut gd = 0f32;
                for &xv in xg.iter() {
                    if nbits < 8 {
                        acc = (acc << 8) | data[idx] as u64;
                        idx += 1;
                        nbits += 8;
                    }
                    let u = ((acc >> (nbits - 8)) & 0xFF) as i32;
                    nbits -= 8;
                    gd += (u - l) as f32 * xv;
                }
                dot += gd * sgf;
            }
            return dot;
        }
        // Per-worker scratch: this closure runs for every row of the
        // tensor (lm_head ≈ 150k rows/token) — a heap allocation per
        // row was measurable pure overhead.
        thread_local! {
            static VBIT_SCRATCH: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        #[inline(always)]
        fn fill<const B: usize>(data: &[u8], l: i32, buf: &mut [u8]) {
            for (blk, chunk) in buf.chunks_exact_mut(8).enumerate() {
                let u = unpack8::<B>(&data[blk * B..]);
                for k in 0..8 {
                    chunk[k] = (u[k] - l) as i8 as u8;
                }
            }
        }
        let _ = mask;
        VBIT_SCRATCH.with(|scratch| {
            let mut buf = scratch.borrow_mut();
            buf.resize(cols, 0);
            match b {
                3 => fill::<3>(data, l, &mut buf),
                4 => vbit_fill4(data, &mut buf),
                5 => fill::<5>(data, l, &mut buf),
                6 => fill::<6>(data, l, &mut buf),
                _ => unreachable!(),
            }
            let mut dot = 0f32;
            for g in 0..ng {
                let so = (r * ng + g) * 2;
                let s = f16_to_f32(u16::from_le_bytes([
                    bytes[sc_off + so],
                    bytes[sc_off + so + 1],
                ]));
                let d = dot_i8_i8(
                    &buf[g * GROUP_SIZE..(g + 1) * GROUP_SIZE],
                    &act.xq[g * GROUP_SIZE..(g + 1) * GROUP_SIZE],
                ) as f32
                    * act.sx;
                dot += d * s;
            }
            for &(j, xv) in &act.outliers {
                let so = (r * ng + j / GROUP_SIZE) * 2;
                let s = f16_to_f32(u16::from_le_bytes([
                    bytes[sc_off + so],
                    bytes[sc_off + so + 1],
                ]));
                // xq is zeroed at outlier slots — add the exact term.
                dot += (buf[j] as i8) as f32 * s * xv;
            }
            dot
        })
    };
    for r in start..end {
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out.at(r) = row_dot(r) };
    }
}

/// Exact scalar vbit row range (same extraction, non-SDOT path).
#[allow(clippy::too_many_arguments)]
fn vbit_range_f32(
    bytes: &[u8],
    offsets: &[usize],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: SendMut,
    start: usize,
    end: usize,
) {
    let ng = cols / GROUP_SIZE;
    let bits = &bytes[..rows];
    let sc_off = rows;
    // Per-bit-width specialized inner loops: the compiler unrolls the
    // constant shifts (the generic bit-buffer loop was branch-bound —
    // 5.6 vs 13.2 tok/s q4 on the 0.8B).
    #[inline(always)]
    fn dot_row<const B: usize>(
        data: &[u8],
        bytes: &[u8],
        sc_off: usize,
        r: usize,
        ng: usize,
        x: &[f32],
    ) -> f32 {
        let l = ((1i32 << (B - 1)) - 1) as f32;
        let gbytes = GROUP_SIZE * B / 8;
        let mut dot = 0f32;
        for g in 0..ng {
            let so = (r * ng + g) * 2;
            let s = f16_to_f32(u16::from_le_bytes([
                bytes[sc_off + so],
                bytes[sc_off + so + 1],
            ]));
            let xg = &x[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
            let gd0 = &data[g * gbytes..(g + 1) * gbytes];
            let mut gd = 0f32;
            for blk in 0..GROUP_SIZE / 8 {
                let u = unpack8::<B>(&gd0[blk * B..]);
                let xb = &xg[blk * 8..blk * 8 + 8];
                for k in 0..8 {
                    gd += (u[k] as f32 - l) * xb[k];
                }
            }
            dot += gd * s;
        }
        dot
    }
    for r in start..end {
        let data = &bytes[offsets[r]..offsets[r + 1]];
        let v = match bits[r] {
            3 => dot_row::<3>(data, bytes, sc_off, r, ng, x),
            4 => dot_row::<4>(data, bytes, sc_off, r, ng, x),
            5 => dot_row::<5>(data, bytes, sc_off, r, ng, x),
            6 => dot_row::<6>(data, bytes, sc_off, r, ng, x),
            8 => dot_row::<8>(data, bytes, sc_off, r, ng, x),
            b => unreachable!("vbit bit-width {b} (validated at load)"),
        };
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out.at(r) = v };
    }
}

/// Fused two-input vbit matvec: each row is unpacked from the mmap ONCE
/// and dotted against BOTH activations (MTP verify / pair prefill used
/// to run two full matvecs — double weight traffic and double unpack).
/// Per-input math is identical to `vbitmatvec` → same accuracy contract.
#[allow(clippy::too_many_arguments)]
fn vbitmatvec2(
    bytes: &[u8],
    offsets: &[usize],
    x1: &[f32],
    x2: &[f32],
    rows: usize,
    cols: usize,
    o1: &mut [f32],
    o2: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(o1.len(), rows);
    debug_assert_eq!(o2.len(), rows);

    if a8w8_enabled() {
        let a1 = split_act(x1);
        let a2 = split_act(x2);
        let p1 = SendMut(o1.as_mut_ptr());
        let p2 = SendMut(o2.as_mut_ptr());
        let run = move |start: usize, end: usize| {
            vbit_range2_a8w8(
                bytes, offsets, x1, x2, &a1, &a2, rows, cols, p1, p2, start, end,
            )
        };
        dispatch_rows(pool, rows, &run);
        return;
    }

    let p1 = SendMut(o1.as_mut_ptr());
    let p2 = SendMut(o2.as_mut_ptr());
    let run = move |start: usize, end: usize| {
        vbit_range2_f32(bytes, offsets, x1, x2, rows, cols, p1, p2, start, end)
    };
    dispatch_rows(pool, rows, &run);
}

/// Two-input vbit row range via the A8W8 int8 path — kernel body of
/// `vbitmatvec2`, extracted for pair multi-matrix jobs (b=8 rows go
/// exact f32 for both lanes, bits streamed once).
#[allow(clippy::too_many_arguments)]
fn vbit_range2_a8w8(
    bytes: &[u8],
    offsets: &[usize],
    x1: &[f32],
    x2: &[f32],
    a1: &SplitAct,
    a2: &SplitAct,
    rows: usize,
    cols: usize,
    p1: SendMut,
    p2: SendMut,
    start: usize,
    end: usize,
) {
    let ng = cols / GROUP_SIZE;
    let bits = &bytes[..rows];
    let sc_off = rows;
    let row_dots = |r: usize| -> (f32, f32) {
        let b = bits[r] as usize;
        let l = (1i32 << (b - 1)) - 1;
        let data = &bytes[offsets[r]..offsets[r + 1]];
        if b == 8 {
            // u−L reaches 128 → does not fit i8; exact f32 path,
            // bits still streamed once for both lanes.
            let (mut acc, mut nbits, mut idx) = (0u64, 0usize, 0usize);
            let (mut d1, mut d2) = (0f32, 0f32);
            for g in 0..ng {
                let so = (r * ng + g) * 2;
                let sgf = f16_to_f32(u16::from_le_bytes([
                    bytes[sc_off + so],
                    bytes[sc_off + so + 1],
                ]));
                let (mut g1, mut g2) = (0f32, 0f32);
                for k in 0..GROUP_SIZE {
                    if nbits < 8 {
                        acc = (acc << 8) | data[idx] as u64;
                        idx += 1;
                        nbits += 8;
                    }
                    let u = ((acc >> (nbits - 8)) & 0xFF) as i32;
                    nbits -= 8;
                    let w = (u - l) as f32;
                    g1 += w * x1[g * GROUP_SIZE + k];
                    g2 += w * x2[g * GROUP_SIZE + k];
                }
                d1 += g1 * sgf;
                d2 += g2 * sgf;
            }
            return (d1, d2);
        }
        thread_local! {
            static VBIT_SCRATCH2: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        #[inline(always)]
        fn fill<const B: usize>(data: &[u8], l: i32, buf: &mut [u8]) {
            for (blk, chunk) in buf.chunks_exact_mut(8).enumerate() {
                let u = unpack8::<B>(&data[blk * B..]);
                for k in 0..8 {
                    chunk[k] = (u[k] - l) as i8 as u8;
                }
            }
        }
        VBIT_SCRATCH2.with(|scratch| {
            let mut buf = scratch.borrow_mut();
            buf.resize(cols, 0);
            match b {
                3 => fill::<3>(data, l, &mut buf),
                4 => vbit_fill4(data, &mut buf),
                5 => fill::<5>(data, l, &mut buf),
                6 => fill::<6>(data, l, &mut buf),
                _ => unreachable!(),
            }
            let (mut d1, mut d2) = (0f32, 0f32);
            for g in 0..ng {
                let so = (r * ng + g) * 2;
                let s = f16_to_f32(u16::from_le_bytes([
                    bytes[sc_off + so],
                    bytes[sc_off + so + 1],
                ]));
                let wg = &buf[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
                let v1 = dot_i8_i8(wg, &a1.xq[g * GROUP_SIZE..(g + 1) * GROUP_SIZE]) as f32 * a1.sx;
                let v2 = dot_i8_i8(wg, &a2.xq[g * GROUP_SIZE..(g + 1) * GROUP_SIZE]) as f32 * a2.sx;
                d1 += v1 * s;
                d2 += v2 * s;
            }
            for &(j, xv) in &a1.outliers {
                let so = (r * ng + j / GROUP_SIZE) * 2;
                let s = f16_to_f32(u16::from_le_bytes([
                    bytes[sc_off + so],
                    bytes[sc_off + so + 1],
                ]));
                d1 += (buf[j] as i8) as f32 * s * xv;
            }
            for &(j, xv) in &a2.outliers {
                let so = (r * ng + j / GROUP_SIZE) * 2;
                let s = f16_to_f32(u16::from_le_bytes([
                    bytes[sc_off + so],
                    bytes[sc_off + so + 1],
                ]));
                d2 += (buf[j] as i8) as f32 * s * xv;
            }
            (d1, d2)
        })
    };
    for r in start..end {
        let (v1, v2) = row_dots(r);
        // SAFETY: disjoint row ranges per worker.
        unsafe {
            *p1.at(r) = v1;
            *p2.at(r) = v2;
        }
    }
}

/// Two-input exact scalar vbit row range (same extraction) —
/// per-bit-width specialized, two accumulators per row; per-lane
/// accumulation order matches `vbitmatvec` exactly.
#[allow(clippy::too_many_arguments)]
fn vbit_range2_f32(
    bytes: &[u8],
    offsets: &[usize],
    x1: &[f32],
    x2: &[f32],
    rows: usize,
    cols: usize,
    p1: SendMut,
    p2: SendMut,
    start: usize,
    end: usize,
) {
    let ng = cols / GROUP_SIZE;
    let bits = &bytes[..rows];
    let sc_off = rows;
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn dot_row2<const B: usize>(
        data: &[u8],
        bytes: &[u8],
        sc_off: usize,
        r: usize,
        ng: usize,
        x1: &[f32],
        x2: &[f32],
    ) -> (f32, f32) {
        let l = ((1i32 << (B - 1)) - 1) as f32;
        let gbytes = GROUP_SIZE * B / 8;
        let (mut d1, mut d2) = (0f32, 0f32);
        for g in 0..ng {
            let so = (r * ng + g) * 2;
            let s = f16_to_f32(u16::from_le_bytes([
                bytes[sc_off + so],
                bytes[sc_off + so + 1],
            ]));
            let x1g = &x1[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
            let x2g = &x2[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
            let gd0 = &data[g * gbytes..(g + 1) * gbytes];
            let (mut g1, mut g2) = (0f32, 0f32);
            for blk in 0..GROUP_SIZE / 8 {
                let u = unpack8::<B>(&gd0[blk * B..]);
                for k in 0..8 {
                    let w = u[k] as f32 - l;
                    g1 += w * x1g[blk * 8 + k];
                    g2 += w * x2g[blk * 8 + k];
                }
            }
            d1 += g1 * s;
            d2 += g2 * s;
        }
        (d1, d2)
    }
    for r in start..end {
        let data = &bytes[offsets[r]..offsets[r + 1]];
        let (v1, v2) = match bits[r] {
            3 => dot_row2::<3>(data, bytes, sc_off, r, ng, x1, x2),
            4 => dot_row2::<4>(data, bytes, sc_off, r, ng, x1, x2),
            5 => dot_row2::<5>(data, bytes, sc_off, r, ng, x1, x2),
            6 => dot_row2::<6>(data, bytes, sc_off, r, ng, x1, x2),
            8 => dot_row2::<8>(data, bytes, sc_off, r, ng, x1, x2),
            b => unreachable!("vbit bit-width {b} (validated at load)"),
        };
        // SAFETY: disjoint row ranges per worker.
        unsafe {
            *p1.at(r) = v1;
            *p2.at(r) = v2;
        }
    }
}

// ───────────────────── q4_tiled kernels (§4.3) ─────────────────────

/// One q4_tiled row dot on the A8W8 int8 path: per 32-group the tile
/// is ONE sequential read — [f16 scale][16B nibbles] — versus the two
/// distant streams of the split layout. Values/order identical to the
/// split kernels.
#[inline]
#[allow(unreachable_code)]
fn dot_q4t_row_i8(bytes: &[u8], r: usize, gpr: usize, xq: &[i8]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_q4t_row_sdot(bytes, r, gpr, xq);
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if vnni_tiles_enabled() {
            return dot_q4t_row_vnni(bytes, r, gpr, xq);
        }
        return dot_q4t_row_avx2(bytes, r, gpr, xq);
    }
    let mut acc = 0f32;
    for gi in 0..gpr {
        let tile = &bytes[(r * gpr + gi) * Q4_TILE..(r * gpr + gi + 1) * Q4_TILE];
        let s = f16_to_f32(u16::from_le_bytes([tile[0], tile[1]]));
        let mut d = 0i32;
        for (k, &b) in tile[2..].iter().enumerate() {
            d += ((b & 0x0F) as i32 - 8) * xq[gi * GROUP_SIZE + k * 2] as i32
                + (((b >> 4) & 0x0F) as i32 - 8) * xq[gi * GROUP_SIZE + k * 2 + 1] as i32;
        }
        acc += d as f32 * s;
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4t_row_sdot(bytes: &[u8], r: usize, gpr: usize, xq: &[i8]) -> f32 {
    // SAFETY: callers uphold slice-length contracts (18B tile per group,
    // xq.len() == gpr·GROUP_SIZE).
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let lomask = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        let mut acc = 0f32;
        for gi in 0..gpr {
            let t = bytes.as_ptr().add((r * gpr + gi) * Q4_TILE);
            let s = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let b = vld1q_u8(t.add(2));
            let lo = vandq_u8(b, lomask);
            let hi = vshrq_n_u8::<4>(b);
            let e0 = vsubq_s8(vreinterpretq_s8_u8(vzip1q_u8(lo, hi)), eight);
            let e1 = vsubq_s8(vreinterpretq_s8_u8(vzip2q_u8(lo, hi)), eight);
            let x0 = vld1q_s8(xq.as_ptr().add(gi * GROUP_SIZE));
            let x1 = vld1q_s8(xq.as_ptr().add(gi * GROUP_SIZE + 16));
            let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
            asm!(
                "sdot {a0:v}.4s, {e0:v}.16b, {x0:v}.16b",
                "sdot {a1:v}.4s, {e1:v}.16b, {x1:v}.16b",
                a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                e0 = in(vreg) e0, x0 = in(vreg) x0, e1 = in(vreg) e1, x1 = in(vreg) x1,
                options(pure, nomem, nostack),
            );
            acc += vaddvq_s32(vaddq_s32(a0, a1)) as f32 * s;
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4t_row_avx2(bytes: &[u8], r: usize, gpr: usize, xq: &[i8]) -> f32 {
    // SAFETY: see dot_q4t_row_sdot.
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi16(1);
        let mut acc = 0f32;
        for gi in 0..gpr {
            let t = bytes.as_ptr().add((r * gpr + gi) * Q4_TILE);
            let s = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let b = _mm_loadu_si128(t.add(2) as *const __m128i);
            let lo = _mm_and_si128(b, lomask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(b), lomask);
            let w = _mm256_sub_epi8(
                _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)),
                eight,
            );
            let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
            let d = _mm256_madd_epi16(p16, ones);
            let hi128 = _mm256_extracti128_si256::<1>(d);
            let s128 = _mm_add_epi32(_mm256_castsi256_si128(d), hi128);
            let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
            let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
            acc += _mm_cvtsi128_si32(s32) as f32 * s;
        }
        acc
    }
}

/// VNNI twin of `dot_q4t_row_avx2`: same unpack, `vpdpbusd` replaces
/// the maddubs+madd pair (see `dpbusd_hsum` — sums are bit-identical).
/// 256-bit VL encoding, so the VEX `vpsignb` stays usable.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4t_row_vnni(bytes: &[u8], r: usize, gpr: usize, xq: &[i8]) -> f32 {
    // SAFETY: see dot_q4t_row_sdot.
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let mut acc = 0f32;
        for gi in 0..gpr {
            let t = bytes.as_ptr().add((r * gpr + gi) * Q4_TILE);
            let s = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let b = _mm_loadu_si128(t.add(2) as *const __m128i);
            let lo = _mm_and_si128(b, lomask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(b), lomask);
            let w = _mm256_sub_epi8(
                _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)),
                eight,
            );
            let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let d = dpbusd_hsum(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
            acc += d as f32 * s;
        }
        acc
    }
}

/// One q4_tiled row against FOUR activation streams: the nibble unpack
/// and abs() happen once per group instead of once per (group,
/// activation) — the unpack is the dominant per-element cost of the
/// tiled format (roadmap P0 portable blocking, q4t leg).
#[cfg(target_arch = "x86_64")]
// `fma` is NOT implied by `avx2`: without it LLVM lowers _mm256_fmadd_ps
// to a libm call per lane — measured 2x slower than the reduction this
// kernel replaces. The runtime gate (`avx2_enabled`) already requires
// both features, so declaring it here is safe.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4t_row_1x4_avx2(bytes: &[u8], r: usize, gpr: usize, xs: [&[i8]; 4]) -> [f32; 4] {
    // SAFETY: callers uphold the 18B-tile and xq-length contracts.
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi16(1);
        // One f32 accumulator VECTOR per activation, reduced once at the
        // end. Folding each group's i32 lanes to a scalar inside the loop
        // costs an extracti128 + three shift/add + a movd — a cross-lane
        // dependency chain per (group, activation), 288 of them per row at
        // cols=2304. The per-group scale is what forces a float
        // accumulator; it does not force a horizontal sum.
        //
        // The four accumulators are NAMED, not an array: as `[__m256; 4]`
        // indexed by a loop variable LLVM keeps them in memory and every
        // group pays four 32-byte loads and stores. That alone made this
        // kernel 2x SLOWER than the per-group reduction it replaces
        // (measured on the EPYC box: 150 s vs 71 s for two 256² steps).
        let mut f0 = _mm256_setzero_ps();
        let mut f1 = _mm256_setzero_ps();
        let mut f2 = _mm256_setzero_ps();
        let mut f3 = _mm256_setzero_ps();
        for gi in 0..gpr {
            let t = bytes.as_ptr().add((r * gpr + gi) * Q4_TILE);
            let s = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let sv = _mm256_set1_ps(s);
            let bb = _mm_loadu_si128(t.add(2) as *const __m128i);
            let lo = _mm_and_si128(bb, lomask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(bb), lomask);
            let w = _mm256_sub_epi8(
                _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)),
                eight,
            );
            let aw = _mm256_abs_epi8(w);
            let off = gi * GROUP_SIZE;
            let dot = |xq: &[i8]| {
                let x = _mm256_loadu_si256(xq.as_ptr().add(off) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w));
                _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones))
            };
            f0 = _mm256_fmadd_ps(dot(xs[0]), sv, f0);
            f1 = _mm256_fmadd_ps(dot(xs[1]), sv, f1);
            f2 = _mm256_fmadd_ps(dot(xs[2]), sv, f2);
            f3 = _mm256_fmadd_ps(dot(xs[3]), sv, f3);
        }
        [
            hsum256_ps(f0),
            hsum256_ps(f1),
            hsum256_ps(f2),
            hsum256_ps(f3),
        ]
    }
}

/// Horizontal sum of eight f32 lanes — the one cross-lane reduction the
/// blocked kernels pay, once per row instead of once per group.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: core::arch::x86_64::__m256) -> f32 {
    // SAFETY: pure register arithmetic on the caller's vector.
    unsafe {
        use core::arch::x86_64::*;
        let hi = _mm256_extractf128_ps::<1>(v);
        let s = _mm_add_ps(_mm256_castps256_ps128(v), hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }
}

/// VNNI twin of `dot_q4t_row_1x4_avx2` (see `dpbusd_hsum`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4t_row_1x4_vnni(bytes: &[u8], r: usize, gpr: usize, xs: [&[i8]; 4]) -> [f32; 4] {
    // SAFETY: callers uphold the 18B-tile and xq-length contracts.
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        // Same shape as the AVX2 twin: accumulate in f32 vectors and pay
        // one cross-lane reduction per row, not per (group, activation).
        let mut f0 = _mm256_setzero_ps();
        let mut f1 = _mm256_setzero_ps();
        let mut f2 = _mm256_setzero_ps();
        let mut f3 = _mm256_setzero_ps();
        for gi in 0..gpr {
            let t = bytes.as_ptr().add((r * gpr + gi) * Q4_TILE);
            let s = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let sv = _mm256_set1_ps(s);
            let bb = _mm_loadu_si128(t.add(2) as *const __m128i);
            let lo = _mm_and_si128(bb, lomask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(bb), lomask);
            let w = _mm256_sub_epi8(
                _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)),
                eight,
            );
            let aw = _mm256_abs_epi8(w);
            let off = gi * GROUP_SIZE;
            let dot = |xq: &[i8]| {
                let x = _mm256_loadu_si256(xq.as_ptr().add(off) as *const __m256i);
                _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(
                    _mm256_setzero_si256(),
                    aw,
                    _mm256_sign_epi8(x, w),
                ))
            };
            f0 = _mm256_fmadd_ps(dot(xs[0]), sv, f0);
            f1 = _mm256_fmadd_ps(dot(xs[1]), sv, f1);
            f2 = _mm256_fmadd_ps(dot(xs[2]), sv, f2);
            f3 = _mm256_fmadd_ps(dot(xs[3]), sv, f3);
        }
        let acc = [
            hsum256_ps(f0),
            hsum256_ps(f1),
            hsum256_ps(f2),
            hsum256_ps(f3),
        ];
        acc
    }
}

/// ARM twin of `dot_q4t_row_1x4_avx2`: one nibble unpack per group
/// serves FOUR activation streams. Per stream the group order and f32
/// accumulation match `dot_q4t_row_sdot` exactly — batch == matvec
/// bit-for-bit.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4t_row_1x4_sdot(bytes: &[u8], r: usize, gpr: usize, xs: [&[i8]; 4]) -> [f32; 4] {
    // SAFETY: callers uphold the 18B-tile and xq-length contracts.
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let lomask = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        let mut acc = [0f32; 4];
        for gi in 0..gpr {
            let t = bytes.as_ptr().add((r * gpr + gi) * Q4_TILE);
            let s = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let b = vld1q_u8(t.add(2));
            let lo = vandq_u8(b, lomask);
            let hi = vshrq_n_u8::<4>(b);
            let e0 = vsubq_s8(vreinterpretq_s8_u8(vzip1q_u8(lo, hi)), eight);
            let e1 = vsubq_s8(vreinterpretq_s8_u8(vzip2q_u8(lo, hi)), eight);
            for (k, xq) in xs.iter().enumerate() {
                let x0 = vld1q_s8(xq.as_ptr().add(gi * GROUP_SIZE));
                let x1 = vld1q_s8(xq.as_ptr().add(gi * GROUP_SIZE + 16));
                let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
                asm!(
                    "sdot {a0:v}.4s, {e0:v}.16b, {x0:v}.16b",
                    "sdot {a1:v}.4s, {e1:v}.16b, {x1:v}.16b",
                    a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                    e0 = in(vreg) e0, x0 = in(vreg) x0, e1 = in(vreg) e1, x1 = in(vreg) x1,
                    options(pure, nomem, nostack),
                );
                acc[k] += vaddvq_s32(vaddq_s32(a0, a1)) as f32 * s;
            }
        }
        acc
    }
}

/// Exact-term correction for A8W8 outliers on a tiled row.
#[inline]
fn q4t_outlier(bytes: &[u8], r: usize, gpr: usize, j: usize) -> (f32, f32) {
    let gi = j / GROUP_SIZE;
    let k = j % GROUP_SIZE;
    let tile = &bytes[(r * gpr + gi) * Q4_TILE..(r * gpr + gi + 1) * Q4_TILE];
    let s = f16_to_f32(u16::from_le_bytes([tile[0], tile[1]]));
    let byte = tile[2 + k / 2];
    let nib = if k & 1 == 0 { byte & 0x0F } else { byte >> 4 };
    ((nib as i32 - 8) as f32, s)
}

/// Exact scalar q4_tiled row (CMF_SDOT=0 contract) — same pairwise
/// accumulation shape as `q4_range_f32`.
#[inline]
fn q4t_row_exact(bytes: &[u8], r: usize, gpr: usize, x: &[f32]) -> f32 {
    let mut acc = 0f32;
    for gi in 0..gpr {
        let tile = &bytes[(r * gpr + gi) * Q4_TILE..(r * gpr + gi + 1) * Q4_TILE];
        let s = f16_to_f32(u16::from_le_bytes([tile[0], tile[1]]));
        let xg = &x[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE];
        let mut ga = 0f32;
        for (k, &b) in tile[2..].iter().enumerate() {
            ga += ((b & 0x0F) as f32 - 8.0) * xg[k * 2]
                + (((b >> 4) & 0x0F) as f32 - 8.0) * xg[k * 2 + 1];
        }
        acc += ga * s;
    }
    acc
}

/// Split view of a `q4tp` payload. The three planes are resolved once per
/// matvec instead of per row — `q4tp_sections` is cheap, but doing it inside
/// the row loop would put a division on the hot path for nothing.
/// Where row `r` of a coded matrix lives inside its bytes, as up to three
/// (offset, length) ranges (a zero length marks an unused one). A q4t row is
/// one run of tiles; a q4tp row is its nibbles, its two ladder parameters
/// and its scale codes, in three sections of the tensor.
fn row_span_offsets(
    dtype: TensorDtype,
    rows: usize,
    cols: usize,
    r: usize,
) -> Option<[(usize, usize); 3]> {
    if r >= rows {
        return None;
    }
    if dtype == TensorDtype::Q8_2f {
        // the codes and the row's f16 scale; the f16 column field behind the scales is the whole tensor's, a page
        // or two that every row reads
        return Some([(r * cols, cols), (rows * cols + 2 * r, 2), (0, 0)]);
    }
    if cols % GROUP_SIZE != 0 {
        return None;
    }
    let gpr = cols / GROUP_SIZE;
    match dtype {
        TensorDtype::Q4Tiled => Some([(r * gpr * Q4_TILE, gpr * Q4_TILE), (0, 0), (0, 0)]),
        TensorDtype::Q4TiledP => {
            let (params, codes, stride) = q4tp_sections(rows, cols);
            Some([
                (r * gpr * Q4TP_NIB, gpr * Q4TP_NIB),
                (params + r * 4, 4),
                (codes + r * stride, stride),
            ])
        }
        _ => None,
    }
}

struct Q4tpView<'a> {
    nib: &'a [u8],
    params: &'a [u8],
    codes: &'a [u8],
    stride: usize,
    /// q2tp reads the ladder with rung 0 = exact zero.
    zero_rung: bool,
}

impl<'a> Q4tpView<'a> {
    fn new(bytes: &'a [u8], rows: usize, cols: usize) -> Self {
        let (params_off, codes_off, stride) = q4tp_sections(rows, cols);
        Self {
            nib: &bytes[..params_off],
            params: &bytes[params_off..codes_off],
            codes: &bytes[codes_off..],
            stride,
            zero_rung: false,
        }
    }

    /// The q2tp view: identical params/codes planes, 8 B weight chunks.
    fn new_q2(bytes: &'a [u8], rows: usize, cols: usize) -> Self {
        let (params_off, codes_off, stride) = q2tp_sections(rows, cols);
        Self {
            nib: &bytes[..params_off],
            params: &bytes[params_off..codes_off],
            codes: &bytes[codes_off..],
            stride,
            zero_rung: true,
        }
    }

    /// Expand row `r`'s per-tile scales into `out` (length `gpr`).
    ///
    /// Doing this once per row — rather than decoding a 5-bit code inside the
    /// tile loop — is what makes the format free at runtime. Random access to
    /// a packed 5-bit field costs a division, two bounds checks and a branch;
    /// the tile's actual work is two `sdot`s, so per-tile decoding dominated
    /// the kernel and cost 5x (measured: 1.4 vs 6.9 tok/s on Nanbeige-3B).
    /// Walking the plane sequentially with a bit accumulator is ~3 ops.
    /// Eight 5-bit codes are exactly five bytes, so a whole group of
    /// eight decodes from one little-endian word at fixed shifts. The
    /// bit-accumulator this replaces carried a data-dependent `while
    /// have < 5` refill whose branch sat in the innermost loop of every
    /// q4tp row; a decode profile put this function above the dot
    /// products it feeds. Same bitstream, same codes — just no branch
    /// and eight independent extractions.
    /// `avx2_enabled()` and `ladder_4` are compiled only for x86-64, so a
    /// plain `cfg!(target_arch = ...)` guard is NOT enough: `cfg!` is a
    /// runtime `false` on other targets, yet both arms still get compiled
    /// and the x86-only symbols do not exist there at all (aarch64 build:
    /// E0425). This associated fn IS a compile-time `cfg` — the whole
    /// branch, symbol references included, is dropped on non-x86 targets,
    /// and the non-x86 arm falls straight through to the scalar ladder.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn ladder_via_avx2(&self) -> bool {
        avx2_enabled()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[inline]
    fn ladder_via_avx2(&self) -> bool {
        false
    }

    #[inline]
    fn scales_into(&self, r: usize, gpr: usize, out: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        ladders_of(self.params, r, self.zero_rung, |tab| self.rungs_into(tab, r, gpr, out));
        #[cfg(not(target_arch = "aarch64"))]
        self.rungs_into(&self.ladder(r), r, gpr, out);
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[inline]
    fn ladder(&self, r: usize) -> [f32; 32] {
        if self.zero_rung {
            q2tp_ladder(self.params, r)
        } else if self.ladder_via_avx2() {
            // One lane of the 4-wide vector ladder (the other three are
            // duplicates) — every q4tp scale in the process then comes
            // from the SAME ladder bits, whichever call site decoded it.
            // `ladder_via_avx2()` is cfg-gated, so on non-x86 targets
            // this arm is never taken and never even compiled with the
            // x86-only symbols in scope.
            #[cfg(target_arch = "x86_64")]
            let tab = {
                let p = &self.params[r * 4..r * 4 + 4];
                let lo = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
                let st = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
                let mut tabc = [0f32; 128];
                unsafe { ladder_4(&[lo; 4], &[st; 4], &mut tabc) };
                let mut t = [0f32; 32];
                for (g, o) in t.iter_mut().enumerate() {
                    *o = tabc[g * 4];
                }
                t
            };
            // On a non-x86 target the arm is unreachable (the `cfg!`
            // above is false), so it decodes through the scalar ladder —
            // the very path this branch would have fallen back to.
            #[cfg(not(target_arch = "x86_64"))]
            let tab = q4tp_ladder(self.params, r);
            tab
        } else {
            q4tp_ladder(self.params, r)
        }
    }

    /// Row `r`'s scales out of its ladder.
    #[inline]
    fn rungs_into(&self, tab: &[f32; 32], r: usize, gpr: usize, out: &mut [f32]) {
        let codes = &self.codes[r * self.stride..(r + 1) * self.stride];
        let out = &mut out[..gpr];
        let mut chunks = out.chunks_exact_mut(8);
        let mut ci = 0usize;
        for c in &mut chunks {
            let w = u64::from(codes[ci])
                | u64::from(codes[ci + 1]) << 8
                | u64::from(codes[ci + 2]) << 16
                | u64::from(codes[ci + 3]) << 24
                | u64::from(codes[ci + 4]) << 32;
            for (k, o) in c.iter_mut().enumerate() {
                *o = tab[((w >> (5 * k)) & 31) as usize];
            }
            ci += 5;
        }
        // Fewer than eight codes left, in at most five bytes.
        let w = codes[ci..].iter().take(5).rev().fold(0u64, |w, &b| w << 8 | u64::from(b));
        for (k, o) in chunks.into_remainder().iter_mut().enumerate() {
            *o = tab[((w >> (5 * k)) & 31) as usize];
        }
    }
}

/// Row `r`'s ladder, decoded with the rest of its eight: a ladder is 31
/// products one after another, so a row alone waits for each of them, and a
/// fifth of a 4-bit token went there. A worker walks its rows in order and
/// finds seven of eight ready. What is kept is known by the parameters it was
/// made of, not by where they lie; two sets, for loops over a pair of matrices.
#[cfg(target_arch = "aarch64")]
#[inline]
fn ladders_of<R>(params: &[u8], r: usize, zero_rung: bool, f: impl FnOnce(&[f32; 32]) -> R) -> R {
    struct Eight {
        of: [u8; 32],
        zero_rung: bool,
        ready: bool,
        rungs: [[f32; 32]; 8],
    }
    const NONE: Eight = Eight { of: [0; 32], zero_rung: false, ready: false, rungs: [[0.0; 32]; 8] };
    thread_local! {
        static KEPT: std::cell::RefCell<([Eight; 2], usize)> = const { std::cell::RefCell::new(([NONE, NONE], 0)) };
    }
    let first = r & !7;
    let mut of = [0u8; 32];
    let have = &params[first * 4..params.len().min(first * 4 + 32)];
    of[..have.len()].copy_from_slice(have);
    KEPT.with(|k| {
        let (sets, next) = &mut *k.borrow_mut();
        let at = sets.iter().position(|s| s.ready && s.zero_rung == zero_rung && s.of == of).unwrap_or_else(|| {
            let at = *next;
            *next ^= 1;
            let s = &mut sets[at];
            (s.of, s.zero_rung, s.ready) = (of, zero_rung, true);
            ladder_8(&of, zero_rung, &mut s.rungs);
            at
        });
        f(&sets[at].rungs[r - first])
    })
}

/// `2^x` of four f16 numbers, the f32 nearest to it, as `q4tp_ladder` has it
/// (a test goes through every f16 there is). The sum is the Taylor one in f64, its first dropped term
/// under 1e-12.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn exp2_f16(x: core::arch::aarch64::uint16x4_t) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    let wide: float32x4_t;
    // SAFETY: pure register arithmetic; `fcvtl` from f16 is in every aarch64.
    unsafe {
        core::arch::asm!("fcvtl {w:v}.4s, {x:v}.4h", x = in(vreg) x, w = out(vreg) wide, options(pure, nomem, nostack));
    }
    // Past these ends the answer is infinity or zero, as it is at them.
    let wide = vminq_f32(vmaxq_f32(wide, vdupq_n_f32(-200.0)), vdupq_n_f32(200.0));
    let two = |x: float64x2_t| {
        let n = vrndnq_f64(x);
        let r = vmulq_n_f64(vsubq_f64(x, n), std::f64::consts::LN_2);
        const C: [f64; 10] = [
            1.0 / 3_628_800.0,
            1.0 / 362_880.0,
            1.0 / 40_320.0,
            1.0 / 5_040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
        ];
        let mut p = vdupq_n_f64(C[0]);
        for c in &C[1..] {
            p = vfmaq_f64(vdupq_n_f64(*c), p, r);
        }
        p = vfmaq_f64(vdupq_n_f64(1.0), p, r);
        let pow = vshlq_n_s64::<52>(vaddq_s64(vcvtq_s64_f64(n), vdupq_n_s64(1023)));
        vmulq_f64(p, vreinterpretq_f64_s64(pow))
    };
    vcombine_f32(vcvt_f32_f64(two(vcvt_f64_f32(vget_low_f32(wide)))), vcvt_f32_f64(two(vcvt_high_f64_f32(wide))))
}

/// [`q4tp_ladder`] ([`q2tp_ladder`] with `zero_rung`) of eight rows, the same
/// products in the same order, so the same bits.
#[cfg(target_arch = "aarch64")]
fn ladder_8(params: &[u8; 32], zero_rung: bool, out: &mut [[f32; 32]; 8]) {
    use core::arch::aarch64::*;
    // SAFETY: each half reads 16 bytes of `params` and writes 32 floats of
    // its own four rows.
    unsafe {
        let z = vdupq_n_f32(0.0);
        let half = |at: usize| {
            let p = vld2_u16(params.as_ptr().add(at).cast());
            (exp2_f16(p.0), exp2_f16(p.1))
        };
        let (a, b) = (half(0), half(16));
        let (mut t, m) = ([a.0, b.0], [a.1, b.1]);
        let mut left = zero_rung;
        for c in (0..32).step_by(4) {
            let mut v = [[z; 4]; 2];
            for i in 0..4 {
                if std::mem::take(&mut left) {
                    continue;
                }
                (v[0][i], v[1][i]) = (t[0], t[1]);
                t = [vmulq_f32(t[0], m[0]), vmulq_f32(t[1], m[1])];
            }
            for (v, out) in v.iter().zip(out.chunks_exact_mut(4)) {
                let (a, b) = (vtrnq_f32(v[0], v[1]), vtrnq_f32(v[2], v[3]));
                vst1q_f32(out[0].as_mut_ptr().add(c), vcombine_f32(vget_low_f32(a.0), vget_low_f32(b.0)));
                vst1q_f32(out[1].as_mut_ptr().add(c), vcombine_f32(vget_low_f32(a.1), vget_low_f32(b.1)));
                vst1q_f32(out[2].as_mut_ptr().add(c), vcombine_f32(vget_high_f32(a.0), vget_high_f32(b.0)));
                vst1q_f32(out[3].as_mut_ptr().add(c), vcombine_f32(vget_high_f32(a.1), vget_high_f32(b.1)));
            }
        }
    }
}

/// Integer dot of one q4tp row against split activations, every group by its
/// scale. On ARM a batch tile ([`dot_q4tp_2x4_sdot`]) holds the same bits.
#[inline]
fn dot_q4tp_row_i8(nib: &[u8], r: usize, gpr: usize, act: &SplitAct, scales: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        debug_assert!(act.planes.len() >= gpr * GROUP_SIZE && act.xg8.len() >= gpr);
        let row = &nib[r * gpr * Q4TP_NIB..(r + 1) * gpr * Q4TP_NIB];
        // SAFETY: `gpr` groups in every slice; a8w8 asks for dotprod.
        unsafe { dot_q4tp_row_sdot(row, &act.planes, &act.xg8[..gpr], &scales[..gpr]) }
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if vnni_tiles_enabled() {
            return dot_q4tp_row_vnni(nib, r, gpr, &act.xq, scales);
        }
        return dot_q4tp_row_avx2(nib, r, gpr, &act.xq, scales);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut acc = 0f32;
        for gi in 0..gpr {
            let tile = &nib[(r * gpr + gi) * Q4TP_NIB..(r * gpr + gi + 1) * Q4TP_NIB];
            let s = scales[gi];
            let mut d = 0i32;
            for (k, &b) in tile.iter().enumerate() {
                d += ((b & 0x0F) as i32 - 8) * act.xq[gi * GROUP_SIZE + k * 2] as i32
                    + (((b >> 4) & 0x0F) as i32 - 8) * act.xq[gi * GROUP_SIZE + k * 2 + 1] as i32;
            }
            acc += d as f32 * s;
        }
        acc
    }
}

/// Four groups a step, a lane of the sum each: the nibbles stay where they
/// lie (`planes` has the activations as the low and the high ones read them),
/// their offset of 8 comes off as `8 · Σx`, an integer f32 holds exactly, and
/// one conversion and one fma serve the four. The groups past the last four
/// take a step with zeros beside them.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4tp_row_sdot(row: &[u8], planes: &[i8], xsum: &[f32], scales: &[f32]) -> f32 {
    // SAFETY: callers hand one row of tiles and as many groups of the rest.
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let gpr = scales.len();
        let (lomask, eight, z) = (vdupq_n_u8(0x0F), vdupq_n_f32(8.0), vdupq_n_s32(0));
        let mut acc = vdupq_n_f32(0.0);
        let group = |gi: usize| -> int32x4_t {
            let b = vld1q_u8(row.as_ptr().add(gi * Q4TP_NIB));
            let x = planes.as_ptr().add(gi * GROUP_SIZE);
            let (x0, x1) = (vld1q_s8(x), vld1q_s8(x.add(16)));
            let mut d = z;
            asm!(
                "sdot {d:v}.4s, {lo:v}.16b, {x0:v}.16b",
                "sdot {d:v}.4s, {hi:v}.16b, {x1:v}.16b",
                d = inout(vreg) d, lo = in(vreg) vandq_u8(b, lomask), hi = in(vreg) vshrq_n_u8::<4>(b),
                x0 = in(vreg) x0, x1 = in(vreg) x1,
                options(pure, nomem, nostack),
            );
            d
        };
        let sum4 = |a, b, c, d| vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d)));
        for g in (0..gpr / 4 * 4).step_by(4) {
            let d = sum4(group(g), group(g + 1), group(g + 2), group(g + 3));
            let d = vfmsq_f32(d, vld1q_f32(xsum.as_ptr().add(g)), eight);
            acc = vfmaq_f32(acc, d, vld1q_f32(scales.as_ptr().add(g)));
        }
        if gpr % 4 != 0 {
            let g = gpr / 4 * 4;
            let mut d = [z; 4];
            let (mut x, mut s) = ([0f32; 4], [0f32; 4]);
            for i in 0..gpr - g {
                (d[i], x[i], s[i]) = (group(g + i), xsum[g + i], scales[g + i]);
            }
            let d = vfmsq_f32(sum4(d[0], d[1], d[2], d[3]), vld1q_f32(x.as_ptr()), eight);
            acc = vfmaq_f32(acc, d, vld1q_f32(s.as_ptr()));
        }
        vaddvq_f32(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4tp_row_avx2(nib: &[u8], r: usize, gpr: usize, xq: &[i8], scales: &[f32]) -> f32 {
    // SAFETY: see dot_q4tp_row_sdot.
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi16(1);
        let mut acc = 0f32;
        for gi in 0..gpr {
            let t = nib.as_ptr().add((r * gpr + gi) * Q4TP_NIB);
            let s = *scales.get_unchecked(gi);
            let b = _mm_loadu_si128(t as *const __m128i);
            let lo = _mm_and_si128(b, lomask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(b), lomask);
            let w = _mm256_sub_epi8(
                _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)),
                eight,
            );
            let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
            let d = _mm256_madd_epi16(p16, ones);
            let hi128 = _mm256_extracti128_si256::<1>(d);
            let s128 = _mm_add_epi32(_mm256_castsi256_si128(d), hi128);
            let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
            let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
            acc += _mm_cvtsi128_si32(s32) as f32 * s;
        }
        acc
    }
}

/// VNNI twin of `dot_q4tp_row_avx2` (see `dot_q4t_row_vnni` for why the
/// 256-bit VL encoding is the one to use here).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4tp_row_vnni(nib: &[u8], r: usize, gpr: usize, xq: &[i8], scales: &[f32]) -> f32 {
    // SAFETY: see dot_q4tp_row_sdot.
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let mut acc = 0f32;
        for gi in 0..gpr {
            let t = nib.as_ptr().add((r * gpr + gi) * Q4TP_NIB);
            let s = *scales.get_unchecked(gi);
            let b = _mm_loadu_si128(t as *const __m128i);
            let lo = _mm_and_si128(b, lomask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(b), lomask);
            let w = _mm256_sub_epi8(
                _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)),
                eight,
            );
            let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            acc += dpbusd_hsum(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)) as f32 * s;
        }
        acc
    }
}

/// `2^x` for a 4-lane vector (range-reduced degree-6 polynomial).
/// ≤1 ulp vs libm `exp2f` — f32's own precision rounds the polynomial
/// home. Used only by [`q4tp_scales_lanes`]; see the ladder note there.
///
/// # Safety
/// AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn exp2_128(x: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    unsafe {
        use core::arch::x86_64::*;
        // floor via trunc with a below-integer correction.
        let tr = _mm_cvttps_epi32(x);
        // Compare against cvt(tr), NOT a bit-cast: the bit pattern of a
        // negative i32 is a NaN and cmplt against it is always false.
        let below = _mm_and_si128(
            _mm_castps_si128(_mm_cmplt_ps(x, _mm_cvtepi32_ps(tr))),
            _mm_set1_epi32(1),
        );
        let n = _mm_sub_epi32(tr, below); // floor(x)
        let r = _mm_sub_ps(x, _mm_cvtepi32_ps(n)); // x - floor(x) ∈ [0,1)
        // 2^r = exp(r·ln2) ≈ Σ aₖrᵏ, aₖ = ln2ᵏ/k!, k = 1..9 (Horner).
        // At r ∈ [0,1) the a₁₀ term is 7.1e-9 — below f32's own ulp.
        // The coefficients are carried at full decimal precision on
        // purpose: truncating them to an f32 spelling (what
        // `excessive_precision` suggests) would round the constants before
        // they reach the AVX registers. `approx_constant` fires on a₁ =
        // LN_2, but the table must stay internally consistent, so both
        // lints are allowed for this table only.
        #[allow(clippy::excessive_precision, clippy::approx_constant)]
        let a = [
            6.931_471_805_599_453e-1,
            2.402_265_069_591_007e-1,
            5.550_410_866_482_158e-2,
            9.618_129_107_628_477e-3,
            1.333_355_814_642_844e-3,
            1.540_353_039_338_161e-4,
            1.525_273_380_405_984e-5,
            1.321_548_679_014_431e-6,
            1.017_808_600_923_969_6e-7,
        ];
        let mut p = _mm_set1_ps(a[8]);
        for &c in a[..8].iter().rev() {
            p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(c));
        }
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.0));
        // Combine: p ∈ [1,2) carries the mantissa; n the exponent.
        // Underflow (n < −126) → 0; our args are f16-derived, so this
        // only matters for pathological rows.
        // bits(p) already carries exponent 127; adding n<<23 (mod 2^32,
        // correct for negative n too) retargets it to 127+n.
        let ncl = _mm_min_epi32(
            _mm_max_epi32(n, _mm_set1_epi32(-126)),
            _mm_set1_epi32(127),
        );
        let mut bits = _mm_add_epi32(_mm_castps_si128(p), _mm_slli_epi32(ncl, 23));
        let over = _mm_cmpgt_epi32(n, _mm_set1_epi32(127));
        bits = _mm_or_si128(
            _mm_andnot_si128(over, bits),
            _mm_and_si128(over, _mm_set1_epi32(0x007F_8000)),
        );
        let zero = _mm_cmplt_ps(x, _mm_set1_ps(-149.0));
        _mm_andnot_ps(zero, _mm_castsi128_ps(bits))
    }
}

/// Horizontal helper: the four lanes of `v` as `[f32; 4]`.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn lanes4(v: core::arch::x86_64::__m128) -> [f32; 4] {
    use core::arch::x86_64::*;
    unsafe {
        [
            _mm_cvtss_f32(v),
            _mm_cvtss_f32(_mm_shuffle_ps(v, v, 0x55)),
            _mm_cvtss_f32(_mm_shuffle_ps(v, v, 0xAA)),
            _mm_cvtss_f32(_mm_shuffle_ps(v, v, 0xFF)),
        ]
    }
}

/// FOUR rows' 32-run q4tp ladders at once into `[group * 4 + lane]`.
/// The chain is `t = exp2(lo); t *= exp2(st)` — per lane this is the
/// scalar `q4tp_ladder` recurrence run as `vmulps`, bit-identical; only
/// `exp2` is replaced (≤1 ulp, see [`exp2_128`]).
///
/// # Safety
/// AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ladder_4(lo4: &[f32; 4], st4: &[f32; 4], tabc: &mut [f32; 128]) {
    unsafe {
        use core::arch::x86_64::*;
        let ratio = exp2_128(_mm_loadu_ps(st4.as_ptr()));
        let mut t = exp2_128(_mm_loadu_ps(lo4.as_ptr()));
        tabc[0..4].copy_from_slice(&lanes4(t));
        for c in 1..32 {
            t = _mm_mul_ps(t, ratio);
            tabc[c * 4..c * 4 + 4].copy_from_slice(&lanes4(t));
        }
    }
}

/// Decode eight contiguous rows at once. The f32 ladder keeps the
/// multiplication order of ladder_4, with two four-row blocks side by side.
/// # Safety
/// AVX2 + F16C, eight complete Q4 rows starting at r, a positive multiple
/// of eight groups per row, and space for eight rows of scales.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn q4tp_scales_eight(v: &Q4tpView<'_>, r: usize, gpr: usize, sc: &mut [f32]) {
    use core::arch::x86_64::*;
    debug_assert!(sc.len() >= 8 * gpr && v.params.len() >= (r + 8) * 4);
    debug_assert!(!v.zero_rung && gpr != 0 && gpr % 8 == 0);
    // SAFETY: each 128-bit load spans four complete (lo, step) pairs.
    // The gathered indices are at most 31 * 8 + 7 in the 256-float table.
    unsafe {
        let params = |row: usize| {
            let v = _mm256_cvtph_ps(_mm_loadu_si128(v.params.as_ptr().add(4 * row).cast()));
            let ord = _mm256_permutevar8x32_ps(v, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
            (exp2_128(_mm256_castps256_ps128(ord)), exp2_128(_mm256_extractf128_ps::<1>(ord)))
        };
        let (a, x) = params(r);
        let (b, y) = params(r + 4);
        let mut t = _mm256_set_m128(b, a);
        let ratio = _mm256_set_m128(y, x);
        let mut tab = [0.0f32; 256];
        _mm256_storeu_ps(tab.as_mut_ptr(), t);
        for k in 1..32 {
            t = _mm256_mul_ps(t, ratio);
            _mm256_storeu_ps(tab.as_mut_ptr().add(8 * k), t);
        }
        for (l, dst) in sc.chunks_exact_mut(gpr).take(8).enumerate() {
            let off = (r + l) * v.stride;
            let codes = &v.codes[off..off + (gpr / 8) * 5];
            for (c, code) in dst.as_chunks_mut::<8>().0.iter_mut().zip(codes.as_chunks::<5>().0) {
                let lo = u32::from_le_bytes(code[..4].try_into().unwrap());
                let hi = u32::from_le_bytes(code[1..].try_into().unwrap());
                // Two overlapping loads cover exactly five bytes; code
                // four begins at bit 12 in the word starting at byte one.
                let pair = _mm256_set_m128i(_mm_set1_epi32(hi as i32), _mm_set1_epi32(lo as i32));
                let ix = _mm256_srlv_epi32(pair, _mm256_setr_epi32(0, 5, 10, 15, 12, 17, 22, 27));
                let ix = _mm256_slli_epi32::<3>(_mm256_and_si256(ix, _mm256_set1_epi32(31)));
                let values = _mm256_i32gather_ps::<4>(tab.as_ptr().add(l), ix);
                _mm256_storeu_ps(c.as_mut_ptr(), values);
            }
        }
    }
}

/// Decode FOUR rows' q4tp group scales at once. The scalar
/// [`Q4tpView::scales_into`] costs ~364 cycles a row — two libm `exp2`
/// calls plus the 31-step serial `t *= ratio` ladder chain — and the
/// ladder is 17 % of every decode token. Here the chains run as one
/// 4-lane vector: `t[c] = t[c-1] * ratio` is `vmulps`, bit-identical to
/// the scalar f32 chain (and to `q4tp_ladder`'s definition), so the only
/// bit change is `exp2` (≤1 ulp, see [`exp2_128`]); the dequant reference
/// shares this function. Output layout is `[row][group]`.
///
/// Only for `Q4TiledP` views (`!zero_rung`); rows need not be
/// contiguous. Falls back per incomplete tail chunk.
///
/// # Safety
/// AVX2; `out` must hold `rows.len() * gpr` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4tp_scales_lanes(
    vs: &[&Q4tpView<'_>],
    rows: &[usize],
    gpr: usize,
    out: &mut [f32],
) {
    use core::arch::x86_64::*;
    debug_assert_eq!(vs.len(), rows.len());
    debug_assert!(out.len() >= rows.len() * gpr);
    let mut done = 0usize;
    for (ci, chunk) in rows.chunks(4).enumerate() {
        let vchunk = &vs[ci * 4..ci * 4 + chunk.len()];
        if chunk.len() < 4 || vchunk.iter().any(|v| v.zero_rung) {
            for (l, &r) in chunk.iter().enumerate() {
                vchunk[l].scales_into(r, gpr, &mut out[(done + l) * gpr..(done + l + 1) * gpr]);
            }
            done += chunk.len();
            continue;
        }
        let (r0, r1, r2, r3) = (chunk[0], chunk[1], chunk[2], chunk[3]);
        let v0 = vchunk[0];
        let v1 = vchunk[1];
        let v2 = vchunk[2];
        let v3 = vchunk[3];
        // Gather the four (lo, st) f16 pairs — 4 B per row.
        let mut lo = [0f32; 4];
        let mut st = [0f32; 4];
        for (l, r) in [r0, r1, r2, r3].iter().enumerate() {
            let o = *r * 4;
            let vv = vchunk[l];
            lo[l] = cortiq_core::quant::f16_to_f32(u16::from_le_bytes([
                vv.params[o],
                vv.params[o + 1],
            ]));
            st[l] = cortiq_core::quant::f16_to_f32(u16::from_le_bytes([
                vv.params[o + 2],
                vv.params[o + 3],
            ]));
        }
        let lo_v = _mm_loadu_ps(lo.as_ptr());
        let st_v = _mm_loadu_ps(st.as_ptr());
        let ratio = exp2_128(st_v);
        let mut t = exp2_128(lo_v);
        // tab layout [group * 4 + lane] — contiguous stores per step.
        let mut tabc = [0f32; 32 * 4];
        tabc[0..4].copy_from_slice(&[
            _mm_cvtss_f32(t),
            _mm_cvtss_f32(_mm_shuffle_ps(t, t, 0x55)),
            _mm_cvtss_f32(_mm_shuffle_ps(t, t, 0xAA)),
            _mm_cvtss_f32(_mm_shuffle_ps(t, t, 0xFF)),
        ]);
        for c in 1..32 {
            t = _mm_mul_ps(t, ratio);
            tabc[c * 4..c * 4 + 4].copy_from_slice(&[
                _mm_cvtss_f32(t),
                _mm_cvtss_f32(_mm_shuffle_ps(t, t, 0x55)),
                _mm_cvtss_f32(_mm_shuffle_ps(t, t, 0xAA)),
                _mm_cvtss_f32(_mm_shuffle_ps(t, t, 0xFF)),
            ]);
        }
        // Scalar code walks (per row), reading tabc[group * 4 + lane].
        let vs4 = [v0, v1, v2, v3];
        for (l, &r) in [r0, r1, r2, r3].iter().enumerate() {
            let v = vs4[l];
            let codes = &v.codes[r * v.stride..(r + 1) * v.stride];
            let dst = &mut out[(done + l) * gpr..(done + l + 1) * gpr];
            // Eight 5-bit codes fit in two overlapping 32-bit loads, even
            // at the end of the last row. Code 4 starts at bit 20 - 8 of hi.
            // Count full blocks by groups, not bytes: seven codes also take five bytes.
            let (chunks, rest) = dst.as_chunks_mut::<8>();
            let (blocks, tail) = codes.split_at(chunks.len() * 5);
            for (c, code) in chunks.iter_mut().zip(blocks.as_chunks::<5>().0) {
                let lo = u32::from_le_bytes(code[..4].try_into().unwrap());
                let hi = u32::from_le_bytes(code[1..].try_into().unwrap());
                for k in 0..4 {
                    c[k] = tabc[(((lo >> (5 * k)) & 31) as usize) * 4 + l];
                    c[k + 4] = tabc[(((hi >> (12 + 5 * k)) & 31) as usize) * 4 + l];
                }
            }
            for (k, o) in rest.iter_mut().enumerate() {
                *o = tabc[q4tp_code(tail, k) * 4 + l];
            }
        }
        done += 4;
    }
}

/// Decode-lane count for the q4tp row loops: how many rows one worker
/// steps through with independent `acc += d * scale` chains in ONE body.
/// The per-group AVX2 dot is a ~17-cycle dependent chain per 32 weights;
/// a single row serializes on it, overlapping rows reaches the uop-issue
/// bound instead. Each row keeps its own group order, so every output is
/// bit-identical to the plain row loop. `CMF_Q4TP_LANES=1` restores it;
/// 2/4/8 are the supported lane counts (default 4).
fn q4tp_lanes() -> usize {
    #[cfg(not(target_arch = "x86_64"))]
    {
        1
    }
    #[cfg(target_arch = "x86_64")]
    {
        static ON: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let n: usize = std::env::var("CMF_Q4TP_LANES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4);
            match n {
                1 => 1,
                2 => 2,
                8 => 8,
                _ => 4,
            }
        })
    }
}

/// One q4tp group tile unpacked to interleaved weights in 0..=16 — the
/// raw nibbles, WITHOUT the −8 shift. The correction travels in
/// `SplitAct::xg8` instead (each vertical lane subtracts `Σx`, and the
/// 8-lane reduction makes that `8·Σx` overall), which lets `vpmaddubsw`
/// consume the unsigned codes directly and deletes the per-byte `vpaddb`
/// + `vpabsb`/`vpsignb` — two of them port-5 ops in the old row
/// kernel's innermost loop.
///
/// # Safety
/// AVX2; `tile` must point at 16 valid weight bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q4tp_unpack_w(tile: *const u8) -> core::arch::x86_64::__m256i {
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm_set1_epi8(0x0F);
        let b = _mm_loadu_si128(tile as *const __m128i);
        let lo = _mm_and_si128(b, lomask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(b), lomask);
        _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi))
    }
}

/// Σ over 32 columns of `w·x` as i32x8 lane partials: `vpmaddubsw`
/// (|w| ≤ 15, |x| ≤ 127 — pair sums ≤ 3810, no saturation) then `vpmaddwd`.
/// Exact in any association.
///
/// # Safety
/// AVX2; `xp` must point at 32 valid i8 activation bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q4tp_madd_wx(
    w: core::arch::x86_64::__m256i,
    xp: *const i8,
) -> core::arch::x86_64::__m256i {
    unsafe {
        use core::arch::x86_64::*;
        let ones = _mm256_set1_epi16(1);
        let x = _mm256_loadu_si256(xp as *const __m256i);
        _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), ones)
    }
}

/// THE shared end-of-row reduction of the vertical f32 accumulator.
/// Every a8w8 q4tp path — the decode lane drivers and the row-exact
/// matmat cells — must reduce through this one function, or the
/// matvec↔matmat bitwise parity test breaks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q4tp_hsum256(acc: core::arch::x86_64::__m256) -> f32 {
    unsafe {
        use core::arch::x86_64::*;
        let a = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
        let c = _mm_add_ss(b, _mm_shuffle_ps(b, b, 0x55));
        _mm_cvtss_f32(c)
    }
}

/// The `− 8·Σx` term of a q4tp a8w8 row: `8 · Σ_g Σx_g · scale_g`, an f32
/// dot over the groups. Every vertical-cell path subtracts it after its
/// horizontal sum through this one function, so their bits agree.
#[cfg(target_arch = "x86_64")]
#[inline]
fn q4tp_xg8_corr(xg8: &[f32], sc: &[f32]) -> f32 {
    let n = sc.len().min(xg8.len());
    8.0 * crate::attention::dot_f32(&xg8[..n], &sc[..n])
}

/// One (row, activation) cell computed the vertical way: per group,
/// `Σ(w+8)·x as f32 · scale` fused into lane-wise f32x8 accumulators, one
/// horizontal reduction, then the `8·Σx` term (`q4tp_xg8_corr`). Used by the lane drivers' tails
/// and by the row-exact matmat column loop so both land on identical bits.
///
/// # Safety
/// AVX2; `gpr` groups must be covered by `xq`/`sc`/`xg8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn q4tp_cell_dot_v(
    nib: *const u8,
    r: usize,
    gpr: usize,
    xp: *const i8,
    sc: *const f32,
    xg8: *const f32,
) -> f32 {
    unsafe {
        use core::arch::x86_64::*;
        let mut acc = _mm256_setzero_ps();
        for gi in 0..gpr {
            let w = q4tp_unpack_w(nib.add((r * gpr + gi) * Q4TP_NIB));
            let d = q4tp_madd_wx(w, xp.add(gi * GROUP_SIZE));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(*sc.add(gi)), acc);
        }
        q4tp_hsum256(acc)
            - q4tp_xg8_corr(
                std::slice::from_raw_parts(xg8, gpr),
                std::slice::from_raw_parts(sc, gpr),
            )
    }
}

/// Row `r` of a row-exact q4tp matmat against one activation panel (up to
/// four columns at a time): each weight group is unpacked ONCE and fed to
/// four independent column accumulators — the cell math of
/// [`q4tp_cell_dot_v`], gi-ascending, so every cell equals the decode
/// matvec's bits while the columns overlap their latency chains and the
/// unpack is shared. This is the AVX2 twin of the avx512-only blocked
/// kernel: without it, Broadwell prefill re-decodes every row once per
/// column (7 tok/s measured against q8_2f's 24).
///
/// # Safety
/// AVX2 (caller gates on `a8w8_enabled()` + `xg8.len() == gpr`);
/// `out` cells for this row are this worker's alone.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4tp_matmat_row_cols_v(
    v: &Q4tpView<'_>,
    r: usize,
    gpr: usize,
    acts: &[SplitAct],
    sc: &[f32],
    abase: usize,
    rows: usize,
    out: SendMut,
) {
    use core::arch::x86_64::*;
    debug_assert_eq!(sc.len(), gpr);
    let n = acts.len();
    let mut bi = 0usize;
    while bi + 4 <= n {
        let a: [&SplitAct; 4] = [&acts[bi], &acts[bi + 1], &acts[bi + 2], &acts[bi + 3]];
        let mut accs = [_mm256_setzero_ps(); 4];
        for gi in 0..gpr {
            let w = q4tp_unpack_w(v.nib.as_ptr().add((r * gpr + gi) * Q4TP_NIB));
            let sb = _mm256_set1_ps(*sc.get_unchecked(gi));
            for (k, act) in a.iter().enumerate() {
                let xp = act.xq.as_ptr().add(gi * GROUP_SIZE);
                let d = q4tp_madd_wx(w, xp);
                accs[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sb, accs[k]);
            }
        }
        for k in 0..4 {
            let act = a[k];
            let mut acc = (q4tp_hsum256(accs[k]) - q4tp_xg8_corr(&act.xg8, sc)) * act.sx;
            for &(j, xv) in &act.outliers {
                let (w, s) = q4tp_outlier(v.nib, r, gpr, j, sc);
                acc += w * s * xv;
            }
            // SAFETY: disjoint (bi, r) cells per worker.
            unsafe { *out.at((abase + bi + k) * rows + r) = acc };
        }
        bi += 4;
    }
    // Remainder columns (1..=3): one vertical cell each.
    while bi < n {
        let act = &acts[bi];
        let mut acc = q4tp_cell_dot_v(
            v.nib.as_ptr(),
            r,
            gpr,
            act.xq.as_ptr(),
            sc.as_ptr(),
            act.xg8.as_ptr(),
        ) * act.sx;
        for &(j, xv) in &act.outliers {
            let (w, s) = q4tp_outlier(v.nib, r, gpr, j, sc);
            acc += w * s * xv;
        }
        // SAFETY: disjoint (bi, r) cells per worker.
        unsafe { *out.at((abase + bi) * rows + r) = acc };
        bi += 1;
    }
}

/// Columns per activation panel of the q4tp batch: `CMF_Q4TP_PANEL`, else
/// 256 — and on x86-64 as many as fill half the core's L2 (`cols` int8
/// bytes a column), a multiple of four from 8 to 256. A panel of 256
/// columns of a 2560-wide row is 655 KB: on a 512 KB L2 (Zen 1/2) every
/// weight row streamed the whole panel from L3 again.
fn q4tp_panel_cols(cols: usize) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(v) = *ENV.get_or_init(|| {
        std::env::var("CMF_Q4TP_PANEL")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v: &usize| *v > 0)
    }) {
        return v;
    }
    #[cfg(target_arch = "x86_64")]
    {
        ((l2_bytes() / 2) / cols.max(1)).clamp(8, 256) & !3
    }
    #[cfg(target_arch = "aarch64")]
    {
        // A pair of rows opened for the tile pays over every column of the
        // panel, so here it is as wide as a core's L2 takes.
        (192 * 1024 / cols.max(1)).clamp(8, 128) & !3
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = cols;
        256
    }
}

/// Columns of a prompt chunk one pass over a worker's rows takes on ARM,
/// `bytes` each: a multiple of four from 8 to 64, about 96 KB in all. Every
/// weight row meets the whole panel, so it has to stay in the cores' own
/// cache; a chunk of 512 columns of an 8 192-wide row is 4 MB, and each of
/// the 2 048 rows streamed it from memory again. Snapdragon 778G, four
/// Cortex-A78, 512 columns: q8 2 048 x 2 048 47 -> 89 billion products a
/// second, q4tp 2 048 x 8 192 24 -> 43 by the panel alone.
#[cfg(target_arch = "aarch64")]
fn arm_panel(bytes: usize) -> usize {
    (96 * 1024 / bytes.max(1)).clamp(8, 64) & !3
}

/// The per-core L2 size (Linux sysfs; 1 MB when unknown).
#[cfg(target_arch = "x86_64")]
fn l2_bytes() -> usize {
    static L2: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *L2.get_or_init(|| {
        let s = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index2/size").unwrap_or_default();
        let s = s.trim();
        let (num, mul) = match s.strip_suffix('K') {
            Some(n) => (n, 1024),
            None => match s.strip_suffix('M') {
                Some(n) => (n, 1024 * 1024),
                None => (s, 1),
            },
        };
        num.parse::<usize>().ok().map(|n| n * mul).filter(|&b| b >= 64 * 1024).unwrap_or(1 << 20)
    })
}

/// `CMF_Q4TP_FMA=0` keeps the row-exact vertical cell
/// (`q4tp_matmat_row_cols_v`) for a batch on an AVX2 CPU (A/B only).
#[cfg(target_arch = "x86_64")]
fn q4tp_fma_x86() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::env::var("CMF_Q4TP_FMA").map(|v| v != "0").unwrap_or(true)
    })
}

/// Two weight rows (`r`, `r + 1`) against a panel of activation columns,
/// the tuned AVX2 shape for a batch that need not be row-exact: four
/// columns at a time (two or three for a short panel), so each group
/// is unpacked once for all B columns and each column's 32 bytes are loaded
/// once for two rows. Per group and cell the loop is `vpmaddubsw`, `vpmaddwd`, a convert and one FMA by the group
/// scale — the vertical cell's `− 8·Σx` correction leaves the loop and is
/// taken once per cell as `8 · Σ_g Σx_g · scale_g` (an f32 dot over the
/// groups). The same products as the vertical cell, summed in another
/// order: tolerance-class against the matvec, like the ARM tuned shape.
/// Columns past the last group of B take the vertical cell, row by row.
///
/// # Safety
/// AVX2 and FMA (`q4tp_fma_x86`); every column carries `xg8` of `gpr`
/// groups; `out` cells (`(abase + k)·rows + r`, `r + 1`) disjoint per worker.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn q4tp_matmat_2rows_fma<const B: usize>(
    v: &Q4tpView<'_>,
    r: usize,
    gpr: usize,
    acts: &[SplitAct],
    sc0: &[f32],
    sc1: &[f32],
    abase: usize,
    rows: usize,
    out: SendMut,
) {
    use core::arch::x86_64::*;
    const { assert!(B >= 2 && B <= 4) };
    debug_assert!(sc0.len() == gpr && sc1.len() == gpr);
    let n = acts.len();
    let nib = v.nib.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mut bi = 0usize;
    unsafe {
        while bi + B <= n {
            let a: [&SplitAct; B] = std::array::from_fn(|i| &acts[bi + i]);
            let xp = a.map(|act| act.xq.as_ptr());
            let mut c0 = [_mm256_setzero_ps(); B];
            let mut c1 = [_mm256_setzero_ps(); B];
            for gi in 0..gpr {
                let w0 = q4tp_unpack_w(nib.add((r * gpr + gi) * Q4TP_NIB));
                let w1 = q4tp_unpack_w(nib.add(((r + 1) * gpr + gi) * Q4TP_NIB));
                let s0 = _mm256_set1_ps(*sc0.get_unchecked(gi));
                let s1 = _mm256_set1_ps(*sc1.get_unchecked(gi));
                for k in 0..B {
                    let x = _mm256_loadu_si256(xp[k].add(gi * GROUP_SIZE) as *const __m256i);
                    let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x), ones);
                    let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x), ones);
                    c0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), s0, c0[k]);
                    c1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), s1, c1[k]);
                }
            }
            for (row, cr, scr) in [(r, &c0, sc0), (r + 1, &c1, sc1)] {
                for k in 0..B {
                    let act = a[k];
                    let mut acc = (q4tp_hsum256(cr[k]) - q4tp_xg8_corr(&act.xg8, scr)) * act.sx;
                    for &(j, xv) in &act.outliers {
                        let (w, s) = q4tp_outlier(v.nib, row, gpr, j, scr);
                        acc += w * s * xv;
                    }
                    // SAFETY: disjoint (bi, r) cells per worker.
                    *out.at((abase + bi + k) * rows + row) = acc;
                }
            }
            bi += B;
        }
        if bi < n {
            q4tp_matmat_row_cols_v(v, r, gpr, &acts[bi..], sc0, abase + bi, rows, out);
            q4tp_matmat_row_cols_v(v, r + 1, gpr, &acts[bi..], sc1, abase + bi, rows, out);
        }
    }
}

/// Rows `start..end` of a single-output q4tp a8w8 matvec, `L` independent
/// accumulator chains wide. Per row: scales decoded once, groups stepped
/// in ascending `gi` with `acc += d as f32 * scale` (the exact plain-row
/// order), then the `* sx` scale and the outlier corrections in list
/// order — the plain row loop's arithmetic, line for line.
///
/// # Safety
/// AVX2 (callers gate on `a8w8_enabled()`); `out` disjoint per row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4tp_matvec_lanes<const L: usize>(
    v: &Q4tpView<'_>,
    start: usize,
    end: usize,
    gpr: usize,
    xq: &[i8],
    xg8: &[f32],
    sx: f32,
    outliers: &[(usize, f32)],
    sc: &mut [f32],
    out: SendMut,
) {
    use core::arch::x86_64::*;
    debug_assert!(L >= 2 && sc.len() >= L * gpr && xg8.len() == gpr);
    crate::cpuprof::count_lane_rows((end - start) as u64);
    let mut base = start;
    while base + L <= end {
        let _t0 = crate::cpuprof::time(crate::cpuprof::Slot::GuScales);
        let mut rows = [0usize; L];
        for l in 0..L {
            rows[l] = base + l;
        }
        let v4: [&Q4tpView; L] = [v; L];
        q4tp_scales_lanes(&v4, &rows, gpr, sc);
        drop(_t0);
        let _t1 = crate::cpuprof::time(crate::cpuprof::Slot::GuDots);
        let mut accs = [_mm256_setzero_ps(); L];
        for gi in 0..gpr {
            let xp = xq.as_ptr().add(gi * GROUP_SIZE);
            for l in 0..L {
                let w = q4tp_unpack_w(v.nib.as_ptr().add((rows[l] * gpr + gi) * Q4TP_NIB));
                let d = q4tp_madd_wx(w, xp);
                let sb = _mm256_set1_ps(*sc.get_unchecked(l * gpr + gi));
                accs[l] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sb, accs[l]);
            }
        }
        drop(_t1);
        let _t2 = crate::cpuprof::time(crate::cpuprof::Slot::GuPost);
        for l in 0..L {
            let r = rows[l];
            let scl = &sc[l * gpr..(l + 1) * gpr];
            let mut acc = (q4tp_hsum256(accs[l]) - q4tp_xg8_corr(xg8, scl)) * sx;
            for &(j, xv) in outliers {
                let (w, s) = q4tp_outlier(v.nib, r, gpr, j, scl);
                acc += w * s * xv;
            }
            // SAFETY: one lane owns each row.
            unsafe { *out.at(r) = acc };
        }
        drop(_t2);
        base += L;
    }
    // Partial lane batch (and any tail): one vertical cell per row —
    // the same reduction shape as the lanes above and as the row-exact
    // matmat, so bits agree across every path.
    for r in base..end {
        let scl = &mut sc[..gpr];
        v.scales_into(r, gpr, scl);
        let scl: &[f32] = scl;
        let mut acc = q4tp_cell_dot_v(v.nib.as_ptr(), r, gpr, xq.as_ptr(), scl.as_ptr(), xg8.as_ptr())
            * sx;
        for &(j, xv) in outliers {
            let (w, s) = q4tp_outlier(v.nib, r, gpr, j, scl);
            acc += w * s * xv;
        }
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out.at(r) = acc };
    }
}

/// Rows `start..end` of the fused SwiGLU gate+up q4tp arm, `L` chains
/// wide: both projections' scales decoded per lane, both group loops
/// stepped in the plain arm's per-row order, then `silu_mul_limited`
/// over the outlier-corrected pair — bit-identical to the plain arm.
///
/// # Safety
/// AVX2 (callers gate on `a8w8_enabled()`); `out` disjoint per row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4tp_gateup_lanes<const L: usize>(
    gv: &Q4tpView<'_>,
    uv: &Q4tpView<'_>,
    start: usize,
    end: usize,
    gpr: usize,
    xq: &[i8],
    xg8: &[f32],
    sx: f32,
    limit: f32,
    outliers: &[(usize, f32)],
    gsc: &mut [f32],
    usc: &mut [f32],
    out: SendMut,
) {
    use core::arch::x86_64::*;
    debug_assert!(
        L >= 2 && gsc.len() >= L * gpr && usc.len() >= L * gpr && xg8.len() == gpr
    );
    crate::cpuprof::count_lane_rows((end - start) as u64);
    let mut base = start;
    while base + L <= end {
        let _t0 = crate::cpuprof::time(crate::cpuprof::Slot::GuScales);
        let mut rows = [0usize; L];
        for l in 0..L {
            rows[l] = base + l;
        }
        let gv4: [&Q4tpView; L] = [gv; L];
        let uv4: [&Q4tpView; L] = [uv; L];
        q4tp_scales_lanes(&gv4, &rows, gpr, gsc);
        q4tp_scales_lanes(&uv4, &rows, gpr, usc);
        drop(_t0);
        let _t1 = crate::cpuprof::time(crate::cpuprof::Slot::GuDots);
        let mut ag = [_mm256_setzero_ps(); L];
        let mut au = [_mm256_setzero_ps(); L];
        for gi in 0..gpr {
            let xp = xq.as_ptr().add(gi * GROUP_SIZE);
            for l in 0..L {
                let w = q4tp_unpack_w(gv.nib.as_ptr().add((rows[l] * gpr + gi) * Q4TP_NIB));
                let d = q4tp_madd_wx(w, xp);
                let sb = _mm256_set1_ps(*gsc.get_unchecked(l * gpr + gi));
                ag[l] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sb, ag[l]);
            }
            for l in 0..L {
                let w = q4tp_unpack_w(uv.nib.as_ptr().add((rows[l] * gpr + gi) * Q4TP_NIB));
                let d = q4tp_madd_wx(w, xp);
                let sb = _mm256_set1_ps(*usc.get_unchecked(l * gpr + gi));
                au[l] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sb, au[l]);
            }
        }
        drop(_t1);
        let _t2 = crate::cpuprof::time(crate::cpuprof::Slot::GuPost);
        for l in 0..L {
            let r = rows[l];
            let gs = &gsc[l * gpr..(l + 1) * gpr];
            let us = &usc[l * gpr..(l + 1) * gpr];
            let mut g = (q4tp_hsum256(ag[l]) - q4tp_xg8_corr(xg8, gs)) * sx;
            let mut u = (q4tp_hsum256(au[l]) - q4tp_xg8_corr(xg8, us)) * sx;
            for &(j, xv) in outliers {
                let (w, s) = q4tp_outlier(gv.nib, r, gpr, j, gs);
                g += w * s * xv;
                let (w, s) = q4tp_outlier(uv.nib, r, gpr, j, us);
                u += w * s * xv;
            }
            // SAFETY: one lane owns each row.
            unsafe { *out.at(r) = silu_mul_limited(g, u, limit) };
        }
        drop(_t2);
        base += L;
    }
    // Partial lane batch (and any tail): one vertical cell per stream.
    for r in base..end {
        let g = &mut gsc[..gpr];
        let u = &mut usc[..gpr];
        gv.scales_into(r, gpr, g);
        uv.scales_into(r, gpr, u);
        let (g, u): (&[f32], &[f32]) = (g, u);
        let mut gv_ =
            q4tp_cell_dot_v(gv.nib.as_ptr(), r, gpr, xq.as_ptr(), g.as_ptr(), xg8.as_ptr()) * sx;
        let mut uv_ =
            q4tp_cell_dot_v(uv.nib.as_ptr(), r, gpr, xq.as_ptr(), u.as_ptr(), xg8.as_ptr()) * sx;
        for &(j, xv) in outliers {
            let (w, s) = q4tp_outlier(gv.nib, r, gpr, j, g);
            gv_ += w * s * xv;
            let (w, s) = q4tp_outlier(uv.nib, r, gpr, j, u);
            uv_ += w * s * xv;
        }
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out.at(r) = silu_mul_limited(gv_, uv_, limit) };
    }
}

/// Flat-space sibling of [`q4tp_matvec_lanes`] for `matvec_many`: the
/// virtual row space spans several tensors, so each lane resolves its
/// (tensor, row) pair through the caller's `locate`, then runs the plain
/// per-row math of the fused q4tp arm.
///
/// # Safety
/// AVX2 (callers gate on `a8w8_enabled()`); `outs` disjoint per row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4tp_many_lanes<const L: usize>(
    views: &[Q4tpView<'_>],
    locate: &(dyn Fn(usize) -> (usize, usize)),
    start: usize,
    end: usize,
    gpr: usize,
    xq: &[i8],
    xg8: &[f32],
    sx: f32,
    outliers: &[(usize, f32)],
    sc: &mut [f32],
    outs: &[SendMut],
) {
    use core::arch::x86_64::*;
    debug_assert!(L >= 2 && sc.len() >= L * gpr && xg8.len() == gpr);
    crate::cpuprof::count_lane_rows((end - start) as u64);
    let mut base = start;
    while base + L <= end {
        let _t0 = crate::cpuprof::time(crate::cpuprof::Slot::GuScales);
        let mut tk = [0usize; L];
        let mut rows = [0usize; L];
        for l in 0..L {
            let (t, r) = locate(base + l);
            tk[l] = t;
            rows[l] = r;
        }
        let v4: [&Q4tpView; L] = std::array::from_fn(|l| &views[tk[l]]);
        q4tp_scales_lanes(&v4, &rows, gpr, sc);
        drop(_t0);
        let _t1 = crate::cpuprof::time(crate::cpuprof::Slot::GuDots);
        let mut accs = [_mm256_setzero_ps(); L];
        for gi in 0..gpr {
            let xp = xq.as_ptr().add(gi * GROUP_SIZE);
            for l in 0..L {
                let w = q4tp_unpack_w(
                    views[tk[l]].nib.as_ptr().add((rows[l] * gpr + gi) * Q4TP_NIB),
                );
                let d = q4tp_madd_wx(w, xp);
                let sb = _mm256_set1_ps(*sc.get_unchecked(l * gpr + gi));
                accs[l] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sb, accs[l]);
            }
        }
        drop(_t1);
        let _t2 = crate::cpuprof::time(crate::cpuprof::Slot::GuPost);
        for l in 0..L {
            let (t, r) = (tk[l], rows[l]);
            let scl = &sc[l * gpr..(l + 1) * gpr];
            let mut acc = (q4tp_hsum256(accs[l]) - q4tp_xg8_corr(xg8, scl)) * sx;
            for &(j, xv) in outliers {
                let (w, s) = q4tp_outlier(views[t].nib, r, gpr, j, scl);
                acc += w * s * xv;
            }
            // SAFETY: one lane owns each (tensor, row) pair.
            unsafe { *outs[t].at(r) = acc };
        }
        drop(_t2);
        base += L;
    }
    // Partial lane batch (and any tail): one vertical cell per row.
    for flat in base..end {
        let (t, r) = locate(flat);
        let v = &views[t];
        let scl = &mut sc[..gpr];
        v.scales_into(r, gpr, scl);
        let scl: &[f32] = scl;
        let mut acc =
            q4tp_cell_dot_v(v.nib.as_ptr(), r, gpr, xq.as_ptr(), scl.as_ptr(), xg8.as_ptr()) * sx;
        for &(j, xv) in outliers {
            let (w, s) = q4tp_outlier(v.nib, r, gpr, j, scl);
            acc += w * s * xv;
        }
        // SAFETY: one worker owns each (tensor, row) pair.
        unsafe { *outs[t].at(r) = acc };
    }
}

/// Exact scalar q4tp row — the `CMF_SDOT=0` contract, same pairwise
/// accumulation shape as `q4t_row_exact`.
#[inline]
fn q4tp_row_exact(nib: &[u8], r: usize, gpr: usize, x: &[f32], scales: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_enabled() {
        // Keep the scalar pair/group reduction order, not a vector sum.
        return unsafe { q4tp_row_float_avx2(nib, r, gpr, x, scales) };
    }
    q4tp_row_float_scalar(nib, r, gpr, x, scales)
}

#[inline]
fn q4tp_row_float_scalar(nib: &[u8], r: usize, gpr: usize, x: &[f32], scales: &[f32]) -> f32 {
    let mut acc = 0f32;
    for gi in 0..gpr {
        let tile = &nib[(r * gpr + gi) * Q4TP_NIB..(r * gpr + gi + 1) * Q4TP_NIB];
        let s = scales[gi];
        let xg = &x[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE];
        let mut ga = 0f32;
        for (k, &b) in tile.iter().enumerate() {
            ga += ((b & 0x0F) as f32 - 8.0) * xg[k * 2]
                + (((b >> 4) & 0x0F) as f32 - 8.0) * xg[k * 2 + 1];
        }
        acc += ga * s;
    }
    acc
}

/// Vectorize unpack, conversion and multiplication, but preserve every
/// pair addition and the scalar accumulation order. No activation rounding
/// or FMA: bit-identical to the float scalar row, including its group scale.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4tp_row_float_avx2(nib: &[u8], r: usize, gpr: usize, x: &[f32], scales: &[f32]) -> f32 {
    // SAFETY: caller checks AVX2 and provides the same complete 32-element
    // groups as the scalar row. Loads/stores are explicitly unaligned.
    unsafe {
        use core::arch::x86_64::*;
        let mask = _mm_set1_epi8(15);
        let eight = _mm_set1_epi8(8);
        let order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
        let mut acc = 0.0f32;
        for gi in 0..gpr {
            let packed = _mm_loadu_si128(nib.as_ptr().add((r * gpr + gi) * Q4TP_NIB).cast());
            let lo = _mm_and_si128(packed, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
            let w0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), eight);
            let w1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), eight);
            let xp = x.as_ptr().add(gi * GROUP_SIZE);
            let a = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0)),
                _mm256_loadu_ps(xp),
            );
            let b = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w0))),
                _mm256_loadu_ps(xp.add(8)),
            );
            let c = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1)),
                _mm256_loadu_ps(xp.add(16)),
            );
            let d = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w1))),
                _mm256_loadu_ps(xp.add(24)),
            );
            let mut pairs = [0.0f32; 16];
            _mm256_storeu_ps(
                pairs.as_mut_ptr(),
                _mm256_permutevar8x32_ps(_mm256_hadd_ps(a, b), order),
            );
            _mm256_storeu_ps(
                pairs.as_mut_ptr().add(8),
                _mm256_permutevar8x32_ps(_mm256_hadd_ps(c, d), order),
            );
            let mut ga = 0.0f32;
            for v in pairs {
                ga += v;
            }
            acc += ga * scales[gi];
        }
        acc
    }
}

/// The prompt and decode host paths must use the same device gate. The
/// single-row reference stays available for A/B via CMF_DSV41_HOST_AVX2=0.
#[cfg(target_arch = "x86_64")]
pub(crate) fn q4tp_host_groups_enabled(cols: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cols != 0 && cols % (8 * GROUP_SIZE) == 0 && *ON.get_or_init(|| {
        avx2_enabled() && std::env::var("CMF_DSV41_HOST_AVX2").map(|v| v != "0").unwrap_or(true)
    })
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn q4tp_host_groups_enabled(_cols: usize) -> bool {
    false
}

/// The exact host path computes eight adjacent groups at once. Transpose
/// the activations once per input, not once per weight row. A 256-bit load
/// spans two groups, so a lane-local transpose of four loads puts the even
/// groups in the low half and the odd ones in the high half.
///
/// `fma`: for the FMA kernel, which leaves the weight of nibble `j` of its
/// 32-bit word where it is, at 16^j times its value; the activations that
/// meet it are 2^28 / 16^j times theirs, so every product is 2^28 times the
/// plain one, to the bit.
#[cfg(target_arch = "x86_64")]
fn q4tp_float_groups_input_into(x: &[f32], packed: &mut Vec<f32>, fma: bool) {
    assert_eq!(x.len() % (8 * GROUP_SIZE), 0, "expected whole blocks of eight q4tp groups");
    packed.resize(x.len(), 0.0);
    if avx2_enabled() {
        // SAFETY: AVX2 is available. Both slices contain the same number of complete blocks.
        unsafe {
            if fma {
                q4tp_pack_avx2::<true>(x, packed);
            } else {
                q4tp_pack_avx2::<false>(x, packed);
            }
        }
    } else {
        q4tp_pack_scalar(x, packed, fma);
    }
}

#[cfg(target_arch = "x86_64")]
fn q4tp_pack_scalar(x: &[f32], packed: &mut [f32], fma: bool) {
    for (block, dst) in x.chunks_exact(8 * GROUP_SIZE).zip(packed.chunks_exact_mut(8 * GROUP_SIZE)) {
        for (k, lane) in dst.chunks_exact_mut(8).enumerate() {
            let up = if fma { (1u32 << (28 - 4 * (k % 8))) as f32 } else { 1.0 };
            for (d, g) in lane.iter_mut().zip([0, 2, 4, 6, 1, 3, 5, 7]) {
                *d = block[g * GROUP_SIZE + k] * up;
            }
        }
    }
}

/// Four 8 x 8 transposes per block. Each half-register holds one column of
/// the four even or odd groups, joined only for the final store.
///
/// # Safety
/// AVX2; both slices have the same length, a multiple of eight groups.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4tp_pack_avx2<const FMA: bool>(x: &[f32], packed: &mut [f32]) {
    use core::arch::x86_64::*;
    const { assert!(GROUP_SIZE % 8 == 0) }
    for (block, dst) in x.chunks_exact(8 * GROUP_SIZE).zip(packed.chunks_exact_mut(8 * GROUP_SIZE)) {
        for k in (0..GROUP_SIZE).step_by(8) {
            // SAFETY: each load takes k..k+8 from a group in 0..8, and the
            // eight stores write consecutive, disjoint columns of this block.
            unsafe {
                let load = |g: usize| _mm256_loadu_ps(block.as_ptr().add(g * GROUP_SIZE + k));
                let transpose = |g: usize| {
                    let (a, b, c, d) = (load(g), load(g + 2), load(g + 4), load(g + 6));
                    let (ab, cd) = (_mm256_unpacklo_ps(a, b), _mm256_unpacklo_ps(c, d));
                    let (ef, gh) = (_mm256_unpackhi_ps(a, b), _mm256_unpackhi_ps(c, d));
                    [
                        _mm256_shuffle_ps::<0x44>(ab, cd),
                        _mm256_shuffle_ps::<0xee>(ab, cd),
                        _mm256_shuffle_ps::<0x44>(ef, gh),
                        _mm256_shuffle_ps::<0xee>(ef, gh),
                    ]
                };
                let (even, odd) = (transpose(0), transpose(1));
                for i in 0..4 {
                    let mut lo = _mm256_permute2f128_ps::<0x20>(even[i], odd[i]);
                    let mut hi = _mm256_permute2f128_ps::<0x31>(even[i], odd[i]);
                    if FMA {
                        lo = _mm256_mul_ps(lo, _mm256_set1_ps((1u32 << (28 - 4 * i)) as f32));
                        hi = _mm256_mul_ps(hi, _mm256_set1_ps((1u32 << (12 - 4 * i)) as f32));
                    }
                    let p = dst.as_mut_ptr().add((k + i) * 8);
                    _mm256_storeu_ps(p, lo);
                    _mm256_storeu_ps(p.add(4 * 8), hi);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn q4tp_float_groups_input(x: &[f32], fma: bool) -> Vec<f32> {
    let mut packed = Vec::with_capacity(x.len());
    q4tp_float_groups_input_into(x, &mut packed, fma);
    packed
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    static Q4TP_XP_TLS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Keep the scalar sequence of 16 pair sums *within* each group, but run
/// that dependency chain across eight groups in parallel. Only the final
/// sum of scaled groups is serial. No FMA, activation quantization or weight repacking.
///
/// # Safety
/// AVX2; a complete q4tp row, a multiple of eight groups, and its scales.
/// `xp` is the result of `q4tp_float_groups_input` for this input.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4tp_row_float_groups_avx2(
    nib: &[u8],
    r: usize,
    gpr: usize,
    xp: &[f32],
    scales: &[f32],
) -> f32 {
    use core::arch::x86_64::*;
    debug_assert_eq!(gpr % 8, 0);
    debug_assert!(nib.len() >= (r + 1) * gpr * Q4TP_NIB);
    debug_assert!(xp.len() >= gpr * GROUP_SIZE && scales.len() >= gpr);
    let mut acc = 0.0f32;
    // SAFETY: each iteration reads 8 complete 16-byte groups, 8 scales
    // and 32 vectors of 8 activations. No load requires alignment.
    unsafe {
        for gi in (0..gpr).step_by(8) {
            let w = nib.as_ptr().add((r * gpr + gi) * Q4TP_NIB);
            let a = _mm256_loadu_si256(w.cast());
            let b = _mm256_loadu_si256(w.add(32).cast());
            let c = _mm256_loadu_si256(w.add(64).cast());
            let d = _mm256_loadu_si256(w.add(96).cast());
            let ab0 = _mm256_unpacklo_epi32(a, b);
            let ab1 = _mm256_unpackhi_epi32(a, b);
            let cd0 = _mm256_unpacklo_epi32(c, d);
            let cd1 = _mm256_unpackhi_epi32(c, d);
            let words = [
                _mm256_unpacklo_epi64(ab0, cd0),
                _mm256_unpackhi_epi64(ab0, cd0),
                _mm256_unpacklo_epi64(ab1, cd1),
                _mm256_unpackhi_epi64(ab1, cd1),
            ];
            let mut ga = _mm256_setzero_ps();
            for (k, word) in words.into_iter().enumerate() {
                let x = xp.as_ptr().add(gi * GROUP_SIZE + k * 64);
                // Toggle each sign bit to map 0..15 to -8..7, then
                // sign-extend each nibble at a fixed shift.
                let signed = _mm256_xor_si256(word, _mm256_set1_epi8(0x88u8 as i8));
                macro_rules! pair {
                    ($i:literal) => {{
                        let lo = _mm256_srai_epi32::<28>(_mm256_slli_epi32::<{28 - 8 * $i}>(signed));
                        let hi = _mm256_srai_epi32::<28>(_mm256_slli_epi32::<{24 - 8 * $i}>(signed));
                        let u = _mm256_mul_ps(_mm256_cvtepi32_ps(lo), _mm256_loadu_ps(x.add(16 * $i)));
                        let v = _mm256_mul_ps(_mm256_cvtepi32_ps(hi), _mm256_loadu_ps(x.add(16 * $i + 8)));
                        ga = _mm256_add_ps(ga, _mm256_add_ps(u, v));
                    }};
                }
                pair!(0);
                pair!(1);
                pair!(2);
                pair!(3);
            }
            let ordered = _mm256_permutevar8x32_ps(ga, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            let scaled = _mm256_mul_ps(ordered, _mm256_loadu_ps(scales.as_ptr().add(gi)));
            let mut terms = [0.0; 8];
            _mm256_storeu_ps(terms.as_mut_ptr(), scaled);
            for t in terms {
                acc += t;
            }
        }
    }
    acc
}

/// Whether the AVX2+FMA FP32 multi-accumulator host kernel is active.
/// Disable via `CMF_DSV41_HOST_FMA=0` for clean A/B comparisons.
#[cfg(target_arch = "x86_64")]
pub(crate) fn q4tp_host_fma_enabled(cols: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    q4tp_host_groups_enabled(cols)
        && *ON.get_or_init(|| {
            std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::env::var("CMF_DSV41_HOST_FMA").as_deref() != Ok("0")
        })
}

/// The exact rows' kernel on this machine: 0 the ordered one, 1 AVX2 + FMA, 2 AVX-512, which gives the bits of 1 (its
/// inputs are packed as for 0). `CMF_HOST_AVX512=0` stays with 1 (A/B only).
#[cfg(target_arch = "x86_64")]
fn q4tp_host_level(cols: usize) -> u8 {
    static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !q4tp_host_fma_enabled(cols) {
        return 0;
    }
    1 + u8::from(*WIDE.get_or_init(|| {
        std::is_x86_feature_detected!("avx512f") && std::env::var("CMF_HOST_AVX512").as_deref() != Ok("0")
    }))
}

/// Add the eight groups of four independent cells in their original order.
/// In each register the even groups are in the low half and the odd ones
/// in the high half. Transpose the cells, not the order of accumulation.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q4tp_add_groups4(
    mut acc: core::arch::x86_64::__m128,
    scaled: &[core::arch::x86_64::__m256],
) -> core::arch::x86_64::__m128 {
    use core::arch::x86_64::*;
    let (ab0, ab1) = (_mm256_unpacklo_ps(scaled[0], scaled[1]), _mm256_unpackhi_ps(scaled[0], scaled[1]));
    let (cd0, cd1) = (_mm256_unpacklo_ps(scaled[2], scaled[3]), _mm256_unpackhi_ps(scaled[2], scaled[3]));
    let two = [
        _mm256_shuffle_ps::<0x44>(ab0, cd0),
        _mm256_shuffle_ps::<0xEE>(ab0, cd0),
        _mm256_shuffle_ps::<0x44>(ab1, cd1),
        _mm256_shuffle_ps::<0xEE>(ab1, cd1),
    ];
    for t in two {
        acc = _mm_add_ps(acc, _mm256_castps256_ps128(t));
        acc = _mm_add_ps(acc, _mm256_extractf128_ps::<1>(t));
    }
    acc
}

/// `q4tp_rows_float_multi_avx2::<R, B, true>` on 512-bit registers, to the bit: a register holds a group's two sums,
/// of its even and of its odd weights, for eight groups. A nibble becomes its weight by one look-up in a table of
/// sixteen, so the inputs are packed plain, and eight groups' scales come out of a row's ladder by another.
///
/// # Safety
/// AVX-512F, AVX2 and FMA; `gpr % 8 == 0`, whole rows `r..r + R` in `v`, `ladders` theirs, `B` inputs of
/// `q4tp_float_groups_input(_, false)` of `gpr` groups.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn q4tp_rows_float_multi_avx512<const R: usize, const B: usize>(
    v: &Q4tpView<'_>,
    r: usize,
    gpr: usize,
    xps: [&[f32]; B],
    ladders: &[[f32; 32]; R],
    out: &mut [[f32; B]; R],
) {
    use core::arch::x86_64::*;
    debug_assert_eq!(gpr % 8, 0);
    debug_assert!(v.nib.len() >= (r + R) * gpr * Q4TP_NIB && v.codes.len() >= (r + R - 1) * v.stride + gpr / 8 * 5);
    // the order of the groups in a register, as the inputs are packed
    const ORDER: [i32; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    // SAFETY: the caller's contract; every load below stays inside the rows, codes and inputs it names.
    unsafe {
        let weights = _mm512_setr_ps(-8., -7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.);
        // word `k` of the eight groups, twice
        let pick: [__m512i; 4] = std::array::from_fn(|k| {
            let i: [i32; 16] = std::array::from_fn(|l| ORDER[l % 8] * 4 + k as i32);
            _mm512_loadu_si512(i.as_ptr().cast())
        });
        let nibble: [__m512i; 4] = std::array::from_fn(|i| {
            let i: [i32; 16] = std::array::from_fn(|l| (8 * i + l / 8 * 4) as i32);
            _mm512_loadu_si512(i.as_ptr().cast())
        });
        let code: [i64; 8] = std::array::from_fn(|l| 5 * ORDER[l] as i64);
        let code = _mm512_loadu_si512(code.as_ptr().cast());
        let base = v.nib.as_ptr().add(r * gpr * Q4TP_NIB);
        let mut acc4 = [_mm_setzero_ps(); B];
        let mut acc = [[0.0f32; B]; R];
        for gi in (0..gpr).step_by(8) {
            let mut words = [[_mm512_setzero_si512(); 4]; R];
            let mut scales = [_mm256_setzero_ps(); R];
            for q in 0..R {
                let w = base.add((q * gpr + gi) * Q4TP_NIB);
                // the same place R rows on, as in the AVX2 kernel
                let on = w.wrapping_add(R * gpr * Q4TP_NIB);
                _mm_prefetch::<_MM_HINT_T0>(on.cast());
                _mm_prefetch::<_MM_HINT_T0>(on.wrapping_add(64).cast());
                let (a, b) = (_mm512_loadu_si512(w.cast()), _mm512_loadu_si512(w.add(64).cast()));
                // no closures over registers in this loop: `array::map` has no target features, so each would be a call
                for k in 0..4 {
                    words[q][k] = _mm512_permutex2var_epi32(a, pick[k], b);
                }
                // eight codes of five bits are five bytes; the look-up reads the low five bits of each
                let c = v.codes.as_ptr().add((r + q) * v.stride + gi / 8 * 5);
                let five = u64::from(c.cast::<u32>().read_unaligned()) | u64::from(*c.add(4)) << 32;
                let rungs = _mm512_cvtepi64_epi32(_mm512_srlv_epi64(_mm512_set1_epi64(five as i64), code));
                let ladder = ladders[q].as_ptr();
                scales[q] = _mm512_castps512_ps256(_mm512_permutex2var_ps(
                    _mm512_loadu_ps(ladder),
                    _mm512_castsi256_si512(rungs),
                    _mm512_loadu_ps(ladder.add(16)),
                ));
            }
            let mut sum = [[_mm512_setzero_ps(); B]; R];
            for k in 0..4 {
                for i in 0..4 {
                    for q in 0..R {
                        let w = _mm512_permutexvar_ps(_mm512_srlv_epi32(words[q][k], nibble[i]), weights);
                        for b in 0..B {
                            let x = _mm512_loadu_ps(xps[b].as_ptr().add(gi * GROUP_SIZE + k * 64 + 16 * i));
                            sum[q][b] = _mm512_fmadd_ps(w, x, sum[q][b]);
                        }
                    }
                }
            }
            for b in 0..B {
                let mut scaled = [_mm256_setzero_ps(); R];
                for q in 0..R {
                    let odd = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(sum[q][b])));
                    scaled[q] = _mm256_mul_ps(_mm256_add_ps(_mm512_castps512_ps256(sum[q][b]), odd), scales[q]);
                }
                if R == 4 {
                    acc4[b] = q4tp_add_groups4(acc4[b], &scaled);
                } else {
                    for q in 0..R {
                        let mut terms = [0.0f32; 8];
                        _mm256_storeu_ps(terms.as_mut_ptr(), scaled[q]);
                        for l in [0, 4, 1, 5, 2, 6, 3, 7] {
                            acc[q][b] += terms[l];
                        }
                    }
                }
            }
        }
        if R == 4 {
            for b in 0..B {
                let mut rows = [0.0f32; 4];
                _mm_storeu_ps(rows.as_mut_ptr(), acc4[b]);
                for q in 0..R {
                    acc[q][b] = rows[q];
                }
            }
        }
        *out = acc;
    }
}

/// Rows `start..end` of `B` inputs by `q4tp_rows_float_multi_avx512`, four rows at a time.
///
/// # Safety
/// As `q4tp_rows_float_multi_avx512`; the worker owns `start..end` of every output row of `rows`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn q4tp_host_float_chunk_avx512<const B: usize>(
    v: &Q4tpView<'_>,
    start: usize,
    end: usize,
    xps: [&[f32]; B],
    cols: usize,
    rows: usize,
    out_off: usize,
    out: SendMut,
) {
    let gpr = cols / GROUP_SIZE;
    let mut r = start;
    // SAFETY: the caller's contract.
    unsafe {
        while r + 4 <= end {
            let mut ladders = [[0.0f32; 32]; 4];
            if v.zero_rung {
                ladders = std::array::from_fn(|q| v.ladder(r + q));
            } else {
                let half = |o: usize| -> [f32; 4] {
                    std::array::from_fn(|q| f16_to_f32(u16::from_le_bytes([v.params[(r + q) * 4 + o], v.params[(r + q) * 4 + o + 1]])))
                };
                let mut steps = [0.0f32; 128];
                ladder_4(&half(0), &half(2), &mut steps);
                turn_4x32(&steps, &mut ladders);
            }
            let mut vals = [[0.0f32; B]; 4];
            q4tp_rows_float_multi_avx512::<4, B>(v, r, gpr, xps, &ladders, &mut vals);
            for (q, vals) in vals.iter().enumerate() {
                for (b, val) in vals.iter().enumerate() {
                    *out.at((out_off + b) * rows + r + q) = *val;
                }
            }
            r += 4;
        }
        for r in r..end {
            let mut vals = [[0.0f32; B]; 1];
            q4tp_rows_float_multi_avx512::<1, B>(v, r, gpr, xps, &[v.ladder(r)], &mut vals);
            for (b, val) in vals[0].iter().enumerate() {
                *out.at((out_off + b) * rows + r) = *val;
            }
        }
    }
}

/// `ladder_4`'s steps, four rows beside each other, as a row after a row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn turn_4x32(steps: &[f32; 128], rows: &mut [[f32; 32]; 4]) {
    use core::arch::x86_64::*;
    for c in (0..32).step_by(4) {
        // SAFETY: sixteen steps from `c * 4 <= 112` on, four places of each row from `c <= 28` on.
        unsafe {
            let s = |i: usize| _mm_loadu_ps(steps.as_ptr().add((c + i) * 4));
            let (mut a, mut b, mut d, mut e) = (s(0), s(1), s(2), s(3));
            _MM_TRANSPOSE4_PS(&mut a, &mut b, &mut d, &mut e);
            for (row, x) in rows.iter_mut().zip([a, b, d, e]) {
                _mm_storeu_ps(row.as_mut_ptr().add(c), x);
            }
        }
    }
}

/// Share q4tp weight unpacking and scales across B packed inputs. FMA
/// accumulates even and odd products separately; the ordered variant must
/// instead round both products and sum each pair before adding it to ga.
/// The arithmetic choice is compile-time, not a branch in the dot loop.
/// The FMA variant masks a nibble out and takes its offset off in place: two
/// shifts a nibble would both wait for the one port that shifts on Haswell and
/// Broadwell. Its inputs are packed with `fma`. R rows from `r` on go side by
/// side: their chains of sums fill the cycles one row's chain waits for
/// itself, and every row keeps its own order of sums.
///
/// # Safety
/// Caller must ensure `avx2` + `fma`, `gpr % 8 == 0`, valid `nib` rows `r..r + R`, valid `scales[..R * gpr]`,
/// and `B` packed inputs of length >= `gpr * GROUP_SIZE`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4tp_rows_float_multi_avx2<const R: usize, const B: usize, const FMA: bool>(
    nib: &[u8],
    r: usize,
    gpr: usize,
    xps: [&[f32]; B],
    scales: &[f32],
    out: &mut [[f32; B]; R],
) {
    use core::arch::x86_64::*;
    debug_assert_eq!(gpr % 8, 0);
    debug_assert!(nib.len() >= (r + R) * gpr * Q4TP_NIB);
    debug_assert!(scales.len() >= R * gpr);
    let mut acc = [[0.0f32; B]; R];
    let mut acc4 = _mm_setzero_ps();
    let mut tail = _mm_setzero_ps();
    unsafe {
        let base_w = nib.as_ptr().add(r * gpr * Q4TP_NIB);
        for gi in (0..gpr).step_by(8) {
            let mut words = [[_mm256_setzero_si256(); 4]; R];
            for (q, words) in words.iter_mut().enumerate() {
                let w = base_w.add((q * gpr + gi) * Q4TP_NIB);
                if R > 1 {
                    // the same place R rows on: a short row ends before the
                    // processor has seen a stream in it
                    let on = w.wrapping_add(R * gpr * Q4TP_NIB);
                    _mm_prefetch::<_MM_HINT_T0>(on.cast());
                    _mm_prefetch::<_MM_HINT_T0>(on.wrapping_add(64).cast());
                } else if gi + 16 < gpr {
                    _mm_prefetch::<_MM_HINT_T0>(w.add(256).cast());
                    _mm_prefetch::<_MM_HINT_T0>(w.add(320).cast());
                }
                let a = _mm256_loadu_si256(w.cast());
                let b = _mm256_loadu_si256(w.add(32).cast());
                let c = _mm256_loadu_si256(w.add(64).cast());
                let d = _mm256_loadu_si256(w.add(96).cast());
                let ab0 = _mm256_unpacklo_epi32(a, b);
                let ab1 = _mm256_unpackhi_epi32(a, b);
                let cd0 = _mm256_unpacklo_epi32(c, d);
                let cd1 = _mm256_unpackhi_epi32(c, d);
                *words = [
                    _mm256_unpacklo_epi64(ab0, cd0),
                    _mm256_unpackhi_epi64(ab0, cd0),
                    _mm256_unpacklo_epi64(ab1, cd1),
                    _mm256_unpackhi_epi64(ab1, cd1),
                ];
            }
            let xor88 = _mm256_set1_epi8(0x88u8 as i8);
            let mut ga = [[_mm256_setzero_ps(); B]; R];
            let mut gb = [[_mm256_setzero_ps(); B]; R];
            for k in 0..4 {
                let xoff = gi * GROUP_SIZE + k * 64;
                macro_rules! pair_b {
                    ($i:literal) => {{
                        for q in 0..R {
                            let word = words[q][k];
                            let (fl, fh) = if FMA {
                                let in_place = |j: u32| {
                                    let (mask, eight) = ((0xFu32 << (4 * j)) as i32, (8u32 << (4 * j)) as i32);
                                    _mm256_cvtepi32_ps(_mm256_sub_epi32(
                                        _mm256_and_si256(word, _mm256_set1_epi32(mask)),
                                        _mm256_set1_epi32(eight),
                                    ))
                                };
                                (in_place(2 * $i), in_place(2 * $i + 1))
                            } else {
                                let signed = _mm256_xor_si256(word, xor88);
                                (
                                    _mm256_cvtepi32_ps(_mm256_srai_epi32::<28>(_mm256_slli_epi32::<{28 - 8 * $i}>(signed))),
                                    _mm256_cvtepi32_ps(_mm256_srai_epi32::<28>(_mm256_slli_epi32::<{24 - 8 * $i}>(signed))),
                                )
                            };
                            for bi in 0..B {
                                let x = xps[bi].as_ptr().add(xoff + 16 * $i);
                                if FMA {
                                    ga[q][bi] = _mm256_fmadd_ps(fl, _mm256_loadu_ps(x), ga[q][bi]);
                                    gb[q][bi] = _mm256_fmadd_ps(fh, _mm256_loadu_ps(x.add(8)), gb[q][bi]);
                                } else {
                                    let lo = _mm256_mul_ps(fl, _mm256_loadu_ps(x));
                                    let hi = _mm256_mul_ps(fh, _mm256_loadu_ps(x.add(8)));
                                    ga[q][bi] = _mm256_add_ps(ga[q][bi], _mm256_add_ps(lo, hi));
                                }
                            }
                        }
                    }};
                }
                pair_b!(0);
                pair_b!(1);
                pair_b!(2);
                pair_b!(3);
            }
            if FMA && (4..=6).contains(&(R * B)) {
                // Reduce four independent results and keep any remaining
                // cells in a second register, never reordering their sums.
                let mut scaled = [_mm256_setzero_ps(); 8];
                let perm = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
                for q in 0..R {
                    let scv = _mm256_permutevar8x32_ps(_mm256_loadu_ps(scales.as_ptr().add(q * gpr + gi)), perm);
                    for bi in 0..B {
                        let sum = _mm256_add_ps(ga[q][bi], gb[q][bi]);
                        let plain = _mm256_mul_ps(sum, _mm256_set1_ps(1.0 / (1u32 << 28) as f32));
                        scaled[q * B + bi] = _mm256_mul_ps(plain, scv);
                    }
                }
                acc4 = q4tp_add_groups4(acc4, &scaled);
                if R * B > 4 {
                    tail = q4tp_add_groups4(tail, &scaled[4..]);
                }
                continue;
            }
            let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            for q in 0..R {
                let scv = _mm256_loadu_ps(scales.as_ptr().add(q * gpr + gi));
                for bi in 0..B {
                    let sum = if FMA {
                        _mm256_mul_ps(_mm256_add_ps(ga[q][bi], gb[q][bi]), _mm256_set1_ps(1.0 / (1u32 << 28) as f32))
                    } else {
                        ga[q][bi]
                    };
                    let ordered = _mm256_permutevar8x32_ps(sum, perm);
                    let scaled = _mm256_mul_ps(ordered, scv);
                    let mut terms = [0.0f32; 8];
                    _mm256_storeu_ps(terms.as_mut_ptr(), scaled);
                    for t in terms {
                        acc[q][bi] += t;
                    }
                }
            }
        }
        if FMA && (4..=6).contains(&(R * B)) {
            // Four contiguous f32 cells, in row-major order.
            _mm_storeu_ps(acc.as_flattened_mut().as_mut_ptr(), acc4);
            if R * B > 4 {
                let mut rest = [0.0f32; 4];
                _mm_storeu_ps(rest.as_mut_ptr(), tail);
                acc.as_flattened_mut()[4..].copy_from_slice(&rest[..R * B - 4]);
            }
        }
    }
    *out = acc;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4tp_host_float_chunk<const B: usize, const LEVEL: u8>(
    v: &Q4tpView<'_>,
    start: usize,
    end: usize,
    xps: [&[f32]; B],
    cols: usize,
    rows: usize,
    out_off: usize,
    out: SendMut,
) {
    if LEVEL == 2 {
        // SAFETY: level 2 says that the processor has AVX-512F, and the inputs are packed for it.
        return unsafe { q4tp_host_float_chunk_avx512::<B>(v, start, end, xps, cols, rows, out_off, out) };
    }
    let gpr = cols / GROUP_SIZE;
    let mut start = start;
    // One input per expert is the common decode miss, even when the
    // verifier processes several tokens. Share ladder setup between two
    // four-row dots without changing the order of their accumulations.
    if B == 1 && LEVEL == 1 && !v.zero_rung && gpr != 0 && std::is_x86_feature_detected!("f16c") {
        with_krow(8 * gpr, |sc| {
            while start + 8 <= end {
                // SAFETY: the caller validated the rows and AVX2/FMA.
                // These eight rows belong to this worker, even on a split job.
                unsafe {
                    q4tp_scales_eight(v, start, gpr, sc);
                    for offset in [0, 4] {
                        let mut vals = [[0.0f32; B]; 4];
                        q4tp_rows_float_multi_avx2::<4, B, true>(v.nib, start + offset, gpr, xps, &sc[offset * gpr..], &mut vals);
                        for (q, row) in vals.iter().enumerate() {
                            *out.at(out_off * rows + start + offset + q) = row[0];
                        }
                    }
                }
                start += 8;
            }
        });
        if start == end {
            return;
        }
    }
    with_krow(4 * gpr, |sc| {
        for r in (start..end).step_by(4) {
            let n = (end - r).min(4);
            let ids = [r, r + 1, r + 2, r + 3];
            unsafe {
                q4tp_scales_lanes(&[v; 4][..n], &ids[..n], gpr, sc);
                // sixteen registers hold the sums of four rows of one input,
                // or of two rows of up to three
                let mut i = 0;
                if LEVEL == 1 && B == 1 && n == 4 {
                    let mut vals = [[0.0f32; B]; 4];
                    q4tp_rows_float_multi_avx2::<4, B, true>(v.nib, r, gpr, xps, sc, &mut vals);
                    for (q, vals) in vals.iter().enumerate() {
                        *out.at(out_off * rows + r + q) = vals[0];
                    }
                    i = 4;
                }
                while LEVEL == 1 && B <= 3 && i + 2 <= n {
                    let mut vals = [[0.0f32; B]; 2];
                    q4tp_rows_float_multi_avx2::<2, B, true>(v.nib, r + i, gpr, xps, &sc[i * gpr..(i + 2) * gpr], &mut vals);
                    for (q, vals) in vals.iter().enumerate() {
                        for bi in 0..B {
                            *out.at((out_off + bi) * rows + r + i + q) = vals[bi];
                        }
                    }
                    i += 2;
                }
                for i in i..n {
                    let mut vals = [[0.0f32; B]; 1];
                    let (sc, vals) = (&sc[i * gpr..(i + 1) * gpr], &mut vals);
                    if LEVEL == 1 {
                        q4tp_rows_float_multi_avx2::<1, B, true>(v.nib, r + i, gpr, xps, sc, vals);
                    } else {
                        q4tp_rows_float_multi_avx2::<1, B, false>(v.nib, r + i, gpr, xps, sc, vals);
                    }
                    for bi in 0..B {
                        *out.at((out_off + bi) * rows + r + i) = vals[0][bi];
                    }
                }
            }
        }
    });
}

/// Up to five ordered inputs (a short DSpark verify) or six FMA inputs
/// share a pass over the weights. Keep the original ordered single-row path.
///
/// # Safety
/// Same invariants as `q4tp_rows_float_multi_avx2`. The worker owns the
/// range start..end in each output row of stride rows.
#[cfg(target_arch = "x86_64")]
unsafe fn q4tp_host_float_multi_dispatch<const LEVEL: u8>(
    v: &Q4tpView<'_>,
    start: usize,
    end: usize,
    xps: &[&[f32]],
    cols: usize,
    rows: usize,
    out: SendMut,
) {
    let mut at = 0usize;
    while at < xps.len() {
        let left = (xps.len() - at).min(if LEVEL > 0 { 6 } else { 5 });
        // SAFETY: q4tp_host_groups_enabled checks AVX2 + FMA capability
        // and block alignment. Callers validated all input/output extents.
        unsafe {
            match left {
                1 if LEVEL == 0 => {
                    let dst = SendMut(out.at(at * rows));
                    q4tp_host_float_groups(v, start, end, xps[at], cols, rows, dst);
                    at += 1;
                }
                1 => {
                    q4tp_host_float_chunk::<1, LEVEL>(v, start, end, [xps[at]], cols, rows, at, out);
                    at += 1;
                }
                2 => {
                    q4tp_host_float_chunk::<2, LEVEL>(v, start, end, [xps[at], xps[at + 1]], cols, rows, at, out);
                    at += 2;
                }
                3 => {
                    q4tp_host_float_chunk::<3, LEVEL>(v, start, end, [xps[at], xps[at + 1], xps[at + 2]], cols, rows, at, out);
                    at += 3;
                }
                4 => {
                    q4tp_host_float_chunk::<4, LEVEL>(v, start, end, [xps[at], xps[at + 1], xps[at + 2], xps[at + 3]], cols, rows, at, out);
                    at += 4;
                }
                5 => {
                    q4tp_host_float_chunk::<5, LEVEL>(v, start, end, [xps[at], xps[at + 1], xps[at + 2], xps[at + 3], xps[at + 4]], cols, rows, at, out);
                    at += 5;
                }
                _ => {
                    q4tp_host_float_chunk::<6, LEVEL>(v, start, end, [xps[at], xps[at + 1], xps[at + 2], xps[at + 3], xps[at + 4], xps[at + 5]], cols, rows, at, out);
                    at += 6;
                }
            }
        }
    }
}

/// `q4tp_host_float_multi_dispatch` by `q4tp_host_level`.
///
/// # Safety
/// As `q4tp_host_float_multi_dispatch`, `level` and the packing of `xps` from `q4tp_host_level`.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn q4tp_host_float_rows(
    level: u8,
    v: &Q4tpView<'_>,
    start: usize,
    end: usize,
    xps: &[&[f32]],
    cols: usize,
    rows: usize,
    out: SendMut,
) {
    // SAFETY: the caller's contract.
    unsafe {
        match level {
            2 => q4tp_host_float_multi_dispatch::<2>(v, start, end, xps, cols, rows, out),
            1 => q4tp_host_float_multi_dispatch::<1>(v, start, end, xps, cols, rows, out),
            _ => q4tp_host_float_multi_dispatch::<0>(v, start, end, xps, cols, rows, out),
        }
    }
}

/// An input of `q4tp_rows_vnni`: every group of 32 columns as 16-bit integers times the group's own step.
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
struct Fixed16 {
    /// By 128 columns, four planes of 32: plane `p` holds columns `4 t + p`, a nibble's place in a 16-bit word.
    m: Vec<i16>,
    /// By 128 columns, sixteen lanes, four a group: 8 times the group's sum (a stored nibble is its weight plus 8), and
    /// its step.
    eight: Vec<i32>,
    step: Vec<f32>,
}

#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
impl Fixed16 {
    fn new(x: &[f32]) -> Self {
        let mut f = Self { m: vec![0; x.len()], eight: vec![0; x.len() / 8], step: vec![0.0; x.len() / 8] };
        for (g, x) in x.chunks_exact(GROUP_SIZE).enumerate() {
            let most = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let step = most / 32767.0;
            let inv = if step > 0.0 && step.is_finite() { 1.0 / step } else { 0.0 };
            let (block, at, mut sum) = (g / 4 * 128, g % 4 * 8, 0i32);
            for (c, v) in x.iter().enumerate() {
                let v = (v * inv).round().clamp(-32767.0, 32767.0) as i16;
                f.m[block + c % 4 * 32 + at + c / 4] = v;
                sum += v as i32;
            }
            f.eight[g * 4..g * 4 + 4].fill(8 * sum);
            f.step[g * 4..g * 4 + 4].fill(step);
        }
        f
    }
}

#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
fn q4tp_vnni_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::env::var("CMF_HOST_VNNI").as_deref() != Ok("0")
    })
}

/// Rows `start..end` (whole fours from `start` on, the rest one by one) of a q4tp matrix over `xs`, into
/// `out[i * rows + r]`: a group's product is exact in 32 bits, the groups are summed four at a time in their order. The
/// nibbles are unpacked once for all the inputs, and an input's sums do not depend on the others.
///
/// # Safety
/// AVX-512 F, BW and VNNI; whole rows in `v`, `gpr` a multiple of 8, inputs of `gpr` groups; the worker owns
/// `start..end` of every input's rows of `out`.
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn q4tp_rows_vnni(v: &Q4tpView<'_>, start: usize, end: usize, gpr: usize, xs: &[Fixed16], rows: usize, out: SendMut, scales: &mut Vec<f32>) {
    use core::arch::x86_64::*;
    scales.resize(gpr * 4, 0.0);
    // SAFETY: the caller's contract; every access below stays inside the rows, codes and inputs it names.
    unsafe {
        let low = _mm512_set1_epi16(15);
        for r in (start..end).step_by(4) {
            // (a last row stands for those past the end)
            let row = |q: usize| (r + q).min(end - 1);
            for q in 0..4 {
                let (ladder, codes) = (v.ladder(row(q)), &v.codes[row(q) * v.stride..]);
                for g8 in 0..gpr / 8 {
                    let c = &codes[g8 * 5..g8 * 5 + 5];
                    let five = u64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])) | u64::from(c[4]) << 32;
                    for g in 0..8 {
                        *scales.get_unchecked_mut((g8 * 8 + g) * 4 + q) = ladder[(five >> (5 * g)) as usize & 31];
                    }
                }
            }
            let base: [*const u8; 4] = std::array::from_fn(|q| v.nib.as_ptr().add(row(q) * gpr * Q4TP_NIB));
            for (xs, at) in xs.chunks(8).zip((0..).step_by(8)) {
                let mut acc = [_mm512_setzero_ps(); 8];
                for b in 0..gpr / 4 {
                    let mut w = [[low; 4]; 4];
                    for q in 0..4 {
                        let p = base[q].add(b * 64);
                        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(4 * gpr * Q4TP_NIB).cast());
                        let z = _mm512_loadu_si512(p.cast());
                        w[q] = [
                            _mm512_and_si512(z, low),
                            _mm512_and_si512(_mm512_srli_epi16::<4>(z), low),
                            _mm512_and_si512(_mm512_srli_epi16::<8>(z), low),
                            _mm512_srli_epi16::<12>(z),
                        ];
                    }
                    let sc = _mm512_loadu_ps(scales.as_ptr().add(b * 16));
                    for (x, acc) in xs.iter().zip(&mut acc) {
                        let m = x.m.as_ptr().add(b * 128);
                        let x4: [__m512i; 4] = std::array::from_fn(|p| _mm512_loadu_si512(m.add(p * 32).cast()));
                        let d: [__m512i; 4] = std::array::from_fn(|q| {
                            let a = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w[q][0], x4[0]);
                            let a = _mm512_dpwssd_epi32(a, w[q][1], x4[1]);
                            let a = _mm512_dpwssd_epi32(a, w[q][2], x4[2]);
                            _mm512_dpwssd_epi32(a, w[q][3], x4[3])
                        });
                        // a group's four sums of four rows: one lane a row
                        let ab = _mm512_add_epi32(_mm512_unpacklo_epi32(d[0], d[1]), _mm512_unpackhi_epi32(d[0], d[1]));
                        let cd = _mm512_add_epi32(_mm512_unpacklo_epi32(d[2], d[3]), _mm512_unpackhi_epi32(d[2], d[3]));
                        let s = _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
                        let s = _mm512_sub_epi32(s, _mm512_loadu_si512(x.eight.as_ptr().add(b * 16).cast()));
                        let k = _mm512_mul_ps(sc, _mm512_loadu_ps(x.step.as_ptr().add(b * 16)));
                        *acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), k, *acc);
                    }
                }
                for (i, acc) in acc.iter().enumerate().take(xs.len()) {
                    let mut t = [0.0f32; 16];
                    _mm512_storeu_ps(t.as_mut_ptr(), *acc);
                    for q in 0..(end - r).min(4) {
                        *out.at((at + i) * rows + r + q) = (t[q] + t[4 + q]) + (t[8 + q] + t[12 + q]);
                    }
                }
            }
        }
    }
}

/// `q4tp_host_pair` runs here on inputs `cols` wide.
#[cfg(feature = "cuda")]
pub(crate) fn q4tp_host_pair_ready(cols: usize) -> bool {
    q4tp_host_groups_enabled(cols)
}

/// It takes the integer rows there (`q4tp_rows_vnni`).
#[cfg(feature = "cuda")]
pub(crate) fn q4tp_host_pair_fast() -> bool {
    #[cfg(target_arch = "x86_64")]
    return q4tp_vnni_enabled();
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Rows `from..rows` of a q4tp gate/up pair, silu(gate) * up of every input (`cols` floats each) into `out`
/// `[xs.len()][rows - from]`: over 16-bit inputs where the processor multiplies integers (`q4tp_rows_vnni`), else by the
/// exact rows' kernel. A row's bits depend on its input alone, not on the inputs beside it.
/// `scratch`: the products of both matrices. False: the processor or the shape is not the kernel's.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4tp_host_pair(
    gate: &[u8],
    up: &[u8],
    (rows, cols): (usize, usize),
    from: usize,
    xs: &[&[f32]],
    out: &mut [f32],
    scratch: &mut Vec<f32>,
    pool: &Pool,
) -> bool {
    let (n, off) = (xs.len(), rows.saturating_sub(from));
    let (_, codes, stride) = q4tp_sections(rows, cols);
    if !q4tp_host_groups_enabled(cols) || xs.iter().any(|x| x.len() != cols) || out.len() < n * off || gate.len().min(up.len()) < codes + rows * stride {
        return false;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (scratch, pool);
        false
    }
    #[cfg(target_arch = "x86_64")]
    {
        let (level, ints) = (q4tp_host_level(cols), q4tp_vnni_enabled());
        let mut fixed: Vec<std::sync::OnceLock<Fixed16>> = Vec::new();
        let mut packed: Vec<Vec<f32>> = Vec::new();
        if ints {
            fixed.resize_with(n, Default::default);
            pool.run(&|w, of| (w..n).step_by(of.max(1)).for_each(|i| { let _ = fixed[i].set(Fixed16::new(xs[i])); }));
        } else {
            packed.extend(xs.iter().map(|x| q4tp_float_groups_input(x, level == 1)));
        }
        let fixed: Vec<Fixed16> = fixed.into_iter().filter_map(|f| f.into_inner()).collect();
        let xps: Vec<&[f32]> = packed.iter().map(|x| &x[..]).collect();
        let (vg, vu) = (Q4tpView::new(gate, rows, cols), Q4tpView::new(up, rows, cols));
        if scratch.len() < 2 * n * rows {
            scratch.resize(2 * n * rows, 0.0);
        }
        let (g, u) = scratch.split_at_mut(n * rows);
        let (g, u, out) = (SendMut(g.as_mut_ptr()), SendMut(u.as_mut_ptr()), SendMut(out.as_mut_ptr()));
        // channels in stretches whose products stay in a core's cache until they are joined
        dispatch_rows(Some(pool), off, &|start, end| {
            let mut scales = Vec::new();
            for a in (start..end).step_by(64) {
                let b = (a + 64).min(end);
                // SAFETY: whole payloads and inputs (checked above); this worker owns channels a..b of all three outputs
                unsafe {
                    if ints {
                        q4tp_rows_vnni(&vg, from + a, from + b, cols / GROUP_SIZE, &fixed, rows, g, &mut scales);
                        q4tp_rows_vnni(&vu, from + a, from + b, cols / GROUP_SIZE, &fixed, rows, u, &mut scales);
                    } else {
                        q4tp_host_float_rows(level, &vg, from + a, from + b, &xps, cols, rows, g);
                        q4tp_host_float_rows(level, &vu, from + a, from + b, &xps, cols, rows, u);
                    }
                    for i in 0..n {
                        for r in a..b {
                            let g = *g.at(i * rows + from + r);
                            *out.at(i * off + r) = g / (1.0 + (-g).exp()) * *u.at(i * rows + from + r);
                        }
                    }
                }
            }
        });
        true
    }
}

/// # Safety
/// AVX2 and complete q4tp rows. Each input in `xp` holds `cols` floats in
/// whole eight-group blocks. The worker owns `out[bi*rows + start..bi*rows
/// + end]` for every input bi.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4tp_host_float_groups(
    v: &Q4tpView<'_>,
    start: usize,
    end: usize,
    xp: &[f32],
    cols: usize,
    rows: usize,
    out: SendMut,
) {
    debug_assert_eq!(xp.len() % cols, 0);
    debug_assert!(end <= rows);
    let gpr = cols / GROUP_SIZE;
    with_krow(4 * gpr, |sc| {
        for r in (start..end).step_by(4) {
            let n = (end - r).min(4);
            let ids = [r, r + 1, r + 2, r + 3];
            // SAFETY: the four-row ladder also handles a short final chunk.
            // Share scales across inputs; reuse each packed activation for
            // the four rows before advancing to the next prompt token.
            unsafe {
                q4tp_scales_lanes(&[v; 4][..n], &ids[..n], gpr, sc);
                for (bi, x) in xp.chunks_exact(cols).enumerate() {
                    for i in 0..n {
                        *out.at(bi * rows + r + i) = q4tp_row_float_groups_avx2(
                            v.nib, r + i, gpr, x, &sc[i * gpr..(i + 1) * gpr],
                        );
                    }
                }
            }
        }
    });
}

/// Single weight of a q4tp tensor — the a8w8 outlier path, which restores
/// activation outliers at full precision after the int8 pass.
#[inline]
fn q4tp_outlier(nib: &[u8], r: usize, gpr: usize, j: usize, scales: &[f32]) -> (f32, f32) {
    let (gi, k) = (j / GROUP_SIZE, j % GROUP_SIZE);
    let byte = nib[(r * gpr + gi) * Q4TP_NIB + k / 2];
    let n = if k & 1 == 0 { byte & 0x0F } else { byte >> 4 };
    ((n as i32 - 8) as f32, scales[gi])
}

/// Fused q4tp matvec (dispatch mirrors `q4t_matvec`).
fn q4tp_matvec(
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(out.len(), rows);
    let gpr = cols / GROUP_SIZE;
    let v = Q4tpView::new(bytes, rows, cols);
    let out_addr = SendMut(out.as_mut_ptr());
    if a8w8_enabled() {
        let act = split_act(x);
        #[cfg(target_arch = "x86_64")]
        let lanes = q4tp_lanes();
        let run = |start: usize, end: usize| {
            #[cfg(target_arch = "x86_64")]
            if lanes > 1 && act.xg8.len() == gpr {
                // L independent accumulator chains per worker — the plain
                // row body's math, lane-interleaved.
                with_krow(gpr * lanes, |sc| {
                    // SAFETY: a8w8 implies AVX2; disjoint row ranges.
                    unsafe {
                        match lanes {
                            2 => q4tp_matvec_lanes::<2>(
                                &v, start, end, gpr, &act.xq, &act.xg8, act.sx,
                                &act.outliers, sc, out_addr,
                            ),
                            8 => q4tp_matvec_lanes::<8>(
                                &v, start, end, gpr, &act.xq, &act.xg8, act.sx,
                                &act.outliers, sc, out_addr,
                            ),
                            _ => q4tp_matvec_lanes::<4>(
                                &v, start, end, gpr, &act.xq, &act.xg8, act.sx,
                                &act.outliers, sc, out_addr,
                            ),
                        }
                    }
                });
                return;
            }
            crate::cpuprof::count_plain_rows((end - start) as u64);
            // One scratch row of scales per worker — borrowed, not minted.
            with_krow(gpr, |sc| {
                for r in start..end {
                    v.scales_into(r, gpr, sc);
                    let mut acc = dot_q4tp_row_i8(v.nib, r, gpr, &act, sc) * act.sx;
                    for &(j, xv) in &act.outliers {
                        let (w, s) = q4tp_outlier(v.nib, r, gpr, j, sc);
                        acc += w * s * xv;
                    }
                    // SAFETY: disjoint row ranges per worker.
                    unsafe { *out_addr.at(r) = acc }
                }
            })
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = |start: usize, end: usize| {
        with_krow(gpr, |sc| {
            for r in start..end {
                v.scales_into(r, gpr, sc);
                // SAFETY: disjoint row ranges per worker.
                unsafe { *out_addr.at(r) = q4tp_row_exact(v.nib, r, gpr, x, sc) };
            }
        })
    };
    dispatch_rows(pool, rows, &run);
}

/// Rows of a q4tp or q2tp payload held outside a `QTensor` (`bytes`: the
/// tensor's bytes as the file holds them, no prism, row scale or column
/// field) times `x`, on the host: the row kernels a mapped tensor's `matvec`
/// runs, the int8 activations where they are on, or with `exact` the float
/// rows (q4tp). The CUDA backend's experts in host memory, computed beside
/// the card. False: another codec, or a payload shorter than the shape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tiledp_rows_host(
    dtype: TensorDtype,
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
    exact: bool,
) -> bool {
    if cols % GROUP_SIZE != 0 || x.len() < cols || out.len() < rows {
        return false;
    }
    let (x, out) = (&x[..cols], &mut out[..rows]);
    match dtype {
        TensorDtype::Q4TiledP => {
            let (_, codes, stride) = cortiq_core::quant::q4tp_sections(rows, cols);
            if bytes.len() < codes + rows * stride {
                return false;
            }
            if !exact {
                q4tp_matvec(bytes, x, rows, cols, out, pool);
                return true;
            }
            let gpr = cols / GROUP_SIZE;
            let v = Q4tpView::new(bytes, rows, cols);
            let out_addr = SendMut(out.as_mut_ptr());
            #[cfg(target_arch = "x86_64")]
            if q4tp_host_fma_enabled(cols) {
                Q4TP_XP_TLS.with(|cell| {
                    let mut xp = cell.borrow_mut();
                    let level = q4tp_host_level(cols);
                    q4tp_float_groups_input_into(x, &mut xp, level == 1);
                    let xp_slice: &[f32] = &xp;
                    let run = |start: usize, end: usize| {
                        // SAFETY: `q4tp_host_fma_enabled` verified AVX2 + FMA and 8-group alignment.
                        unsafe { q4tp_host_float_rows(level, &v, start, end, &[xp_slice], cols, rows, out_addr) };
                    };
                    dispatch_rows(pool, rows, &run);
                });
                return true;
            }
            let run = |start: usize, end: usize| {
                with_krow(gpr, |sc| {
                    for r in start..end {
                        v.scales_into(r, gpr, sc);
                        // SAFETY: disjoint row ranges per worker.
                        unsafe { *out_addr.at(r) = q4tp_row_exact(v.nib, r, gpr, x, sc) };
                    }
                })
            };
            dispatch_rows(pool, rows, &run);
            true
        }
        TensorDtype::Q2TiledP => {
            let (_, codes, stride) = cortiq_core::quant::q2tp_sections(rows, cols);
            if bytes.len() < codes + rows * stride {
                return false;
            }
            q2tp_matvec(bytes, x, rows, cols, out, pool);
            true
        }
        _ => false,
    }
}

/// One payload of `tiledp_rows_host_many`: a q4tp or q2tp payload's `rows`
/// against input `x` (an index into the call's inputs), into `out`.
pub(crate) struct HostRows<'a> {
    pub dtype: TensorDtype,
    pub bytes: &'a [u8],
    pub rows: usize,
    pub x: usize,
    pub out: &'a mut [f32],
}

/// Several q4tp / q2tp payloads' rows, each against one of `xs` (all `cols`
/// wide), in one dispatch of the pool: a decode row's host experts, every
/// gate and up of a layer at once, then every down. The kernels of
/// `tiledp_rows_host`, row for row the same sums: with `exact` the float rows
/// (q4tp), else the int8 ones, an input quantized once however many payloads
/// take it. False, nothing written: int8 rows off, or a codec or shape
/// outside them.
pub(crate) fn tiledp_rows_host_many(sets: &mut [HostRows<'_>], xs: &[&[f32]], cols: usize, pool: Option<&Pool>, exact: bool) -> bool {
    if xs.iter().any(|x| x.len() < cols) {
        return false;
    }
    let xs: Vec<&[f32]> = xs.iter().map(|x| &x[..cols]).collect();
    tiledp_rows_host_own(sets, &xs, pool, exact)
}

/// [`tiledp_rows_host_many`] where a payload has as many columns as its input has values: NemoChonk's experts
/// without their dead neurons are of different widths.
pub(crate) fn tiledp_rows_host_own(sets: &mut [HostRows<'_>], xs: &[&[f32]], pool: Option<&Pool>, exact: bool) -> bool {
    if xs.iter().any(|x| x.len() % GROUP_SIZE != 0) || sets.iter().any(|s| s.x >= xs.len()) {
        return false;
    }
    if exact {
        let mut views = Vec::with_capacity(sets.len());
        for s in sets.iter() {
            let cols = xs[s.x].len();
            let (_, codes, stride) = cortiq_core::quant::q4tp_sections(s.rows, cols);
            if s.dtype != TensorDtype::Q4TiledP || s.out.len() < s.rows || s.bytes.len() < codes + s.rows * stride {
                return false;
            }
            views.push(Q4tpView::new(s.bytes, s.rows, cols));
        }
        let mut first = vec![0usize; sets.len() + 1];
        for (i, s) in sets.iter().enumerate() {
            first[i + 1] = first[i] + s.rows;
        }
        let xi: Vec<usize> = sets.iter().map(|s| s.x).collect();
        let outs: Vec<SendMut> = sets.iter_mut().map(|s| SendMut(s.out.as_mut_ptr())).collect();
        #[cfg(target_arch = "x86_64")]
        let packed: Vec<Option<Vec<f32>>> = xs
            .iter()
            .map(|x| q4tp_host_groups_enabled(x.len()).then(|| q4tp_float_groups_input(x, q4tp_host_level(x.len()) == 1)))
            .collect();
        let (views, first, xi, outs) = (&views, &first, &xi, &outs);
        let run = move |start: usize, end: usize| {
            let mut i = first.partition_point(|&f| f <= start).saturating_sub(1);
            while i + 1 < first.len() && first[i] < end {
                let (a, b) = (start.max(first[i]) - first[i], end.min(first[i + 1]) - first[i]);
                let (v, x, out) = (&views[i], xs[xi[i]], outs[i]);
                #[cfg(target_arch = "x86_64")]
                if let Some(input) = &packed[xi[i]] {
                    // SAFETY: input packing checked AVX2 and whole blocks;
                    // this worker owns just the validated rows a..b.
                    let (rows, cols) = (first[i + 1] - first[i], x.len());
                    let level = q4tp_host_level(cols);
                    if level > 0 {
                        unsafe { q4tp_host_float_rows(level, v, a, b, &[&input[..]], cols, rows, out) };
                    } else {
                        unsafe { q4tp_host_float_groups(v, a, b, input, cols, rows, out) };
                    }
                    i += 1;
                    continue;
                }
                let gpr = x.len() / GROUP_SIZE;
                with_krow(gpr, |sc| {
                    for r in a..b {
                        v.scales_into(r, gpr, sc);
                        // SAFETY: disjoint rows per worker, inside the payload's `out`
                        unsafe { *out.at(r) = q4tp_row_exact(v.nib, r, gpr, x, sc) };
                    }
                });
                i += 1;
            }
        };
        dispatch_rows(pool, first[sets.len()], &run);
        return true;
    }
    if !a8w8_enabled() {
        return false;
    }
    let mut views = Vec::with_capacity(sets.len());
    for s in sets.iter() {
        if s.out.len() < s.rows {
            return false;
        }
        let cols = xs[s.x].len();
        let (q2, (_, codes, stride)) = match s.dtype {
            TensorDtype::Q4TiledP => (false, cortiq_core::quant::q4tp_sections(s.rows, cols)),
            TensorDtype::Q2TiledP => (true, cortiq_core::quant::q2tp_sections(s.rows, cols)),
            _ => return false,
        };
        if s.bytes.len() < codes + s.rows * stride {
            return false;
        }
        views.push((if q2 { Q4tpView::new_q2(s.bytes, s.rows, cols) } else { Q4tpView::new(s.bytes, s.rows, cols) }, q2));
    }
    let acts: Vec<SplitAct> = xs.iter().map(|x| split_act(x)).collect();
    let q2acts: Vec<Option<Q2Act<'_>>> = acts.iter().enumerate().map(|(i, a)| sets.iter().any(|s| s.x == i && s.dtype == TensorDtype::Q2TiledP).then(|| Q2Act::new(&a.xq, xs[i].len() / GROUP_SIZE))).collect();
    let mut first = vec![0usize; sets.len() + 1];
    for (i, s) in sets.iter().enumerate() {
        first[i + 1] = first[i] + s.rows;
    }
    let xi: Vec<usize> = sets.iter().map(|s| s.x).collect();
    let outs: Vec<SendMut> = sets.iter_mut().map(|s| SendMut(s.out.as_mut_ptr())).collect();
    #[cfg(target_arch = "x86_64")]
    let lanes = q4tp_lanes();
    let (views, acts, q2acts, first, xi, outs) = (&views, &acts, &q2acts, &first, &xi, &outs);
    let run = move |start: usize, end: usize| {
        // the payloads whose rows meet [start, end), each its share
        let mut i = first.partition_point(|&f| f <= start).saturating_sub(1);
        while i + 1 < first.len() && first[i] < end {
            let (a, b) = (start.max(first[i]) - first[i], end.min(first[i + 1]) - first[i]);
            let ((v, q2), act, out) = (&views[i], &acts[xi[i]], outs[i]);
            let gpr = xs[xi[i]].len() / GROUP_SIZE;
            i += 1;
            if a >= b {
                continue;
            }
            if *q2 {
                let Some(q2a) = q2acts[xi[i - 1]].as_ref() else { continue };
                q2tp_i8_range(v, a, b, gpr, act, q2a, out);
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if lanes > 1 && act.xg8.len() == gpr {
                with_krow(gpr * lanes, |sc| {
                    // SAFETY: a8w8 implies AVX2; disjoint row ranges
                    unsafe {
                        match lanes {
                            2 => q4tp_matvec_lanes::<2>(v, a, b, gpr, &act.xq, &act.xg8, act.sx, &act.outliers, sc, out),
                            8 => q4tp_matvec_lanes::<8>(v, a, b, gpr, &act.xq, &act.xg8, act.sx, &act.outliers, sc, out),
                            _ => q4tp_matvec_lanes::<4>(v, a, b, gpr, &act.xq, &act.xg8, act.sx, &act.outliers, sc, out),
                        }
                    }
                });
                continue;
            }
            with_krow(gpr, |sc| {
                for r in a..b {
                    v.scales_into(r, gpr, sc);
                    let mut acc = dot_q4tp_row_i8(v.nib, r, gpr, act, sc) * act.sx;
                    for &(j, xv) in &act.outliers {
                        let (w, s) = q4tp_outlier(v.nib, r, gpr, j, sc);
                        acc += w * s * xv;
                    }
                    // SAFETY: disjoint rows per worker, inside the payload's `out`
                    unsafe { *out.at(r) = acc };
                }
            });
        }
    };
    dispatch_rows(pool, first[sets.len()], &run);
    true
}

/// Where the host experts' time goes, while `HOST_PROF_ON`: nanoseconds of the
/// pool's jobs, of work summed over the threads, of the threads' late starts
/// summed, and the number of jobs.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) static HOST_PROF_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) static HOST_PROF: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Multi-row payload for `tiledp_matmat_host_many`: a q4tp payload's `rows`
/// against one or more inputs (`xs[i]` for `i in x_offs`), into `out`
/// (`[x_offs.len()][rows]`).
pub(crate) struct HostBatch<'a> {
    pub dtype: TensorDtype,
    pub bytes: &'a [u8],
    pub rows: usize,
    pub x_offs: &'a [usize],
    pub out: &'a mut [f32],
}

/// Batched multi-row host GEMM for several exact q4tp experts in a single pool
/// dispatch. Every expert's weights are streamed once across its `x_offs`
/// inputs, cutting DDR4 traffic by `B` during draft verification.
pub(crate) fn tiledp_matmat_host_many(
    sets: &mut [HostBatch<'_>],
    xs: &[&[f32]],
    cols: usize,
    pool: Option<&Pool>,
    exact: bool,
) -> bool {
    tiledp_matmat_host_many_then(sets, xs, cols, pool, exact, None)
}

/// `tiledp_matmat_host_many`, with `then` over every finished stretch of
/// output rows on the thread that computed it: an activation applied
/// afterwards would be one thread's work while the others wait.
pub(crate) fn tiledp_matmat_host_many_then(
    sets: &mut [HostBatch<'_>],
    xs: &[&[f32]],
    cols: usize,
    pool: Option<&Pool>,
    exact: bool,
    then: Option<&(dyn Fn(&mut [f32]) + Sync)>,
) -> bool {
    if xs.iter().any(|x| x.len() < cols) {
        return false;
    }
    let xs: Vec<&[f32]> = xs.iter().map(|x| &x[..cols]).collect();
    tiledp_matmat_host_own_then(sets, &xs, pool, exact, then)
}

/// [`tiledp_matmat_host_many_then`] where a payload has as many columns as its inputs have values, the same for all
/// of a payload's own.
pub(crate) fn tiledp_matmat_host_own_then(
    sets: &mut [HostBatch<'_>],
    xs: &[&[f32]],
    pool: Option<&Pool>,
    exact: bool,
    then: Option<&(dyn Fn(&mut [f32]) + Sync)>,
) -> bool {
    let mut widths = Vec::with_capacity(sets.len());
    for s in sets.iter() {
        let Some(x) = s.x_offs.first().and_then(|&xi| xs.get(xi)) else { return false };
        let fits = |&xi: &usize| xs.get(xi).is_some_and(|y| y.len() == x.len());
        if x.len() % GROUP_SIZE != 0 || !s.x_offs.iter().all(fits) || s.out.len() < s.x_offs.len() * s.rows {
            return false;
        }
        widths.push(x.len());
    }
    if sets.is_empty() {
        return true;
    }
    if !exact {
        if !a8w8_enabled()
            || sets.iter().any(|s| s.dtype != TensorDtype::Q2TiledP)
            || xs.iter().any(|x| x.len() % GROUP_SIZE != 0)
        {
            return false;
        }
        let widest = widths.iter().max().map_or(0, |w| w / GROUP_SIZE);
        let mut views = Vec::with_capacity(sets.len());
        for (s, &cols) in sets.iter().zip(&widths) {
            let (_, codes, stride) = cortiq_core::quant::q2tp_sections(s.rows, cols);
            if s.bytes.len() < codes + s.rows * stride {
                return false;
            }
            views.push(Q4tpView::new_q2(s.bytes, s.rows, cols));
        }
        let acts: Vec<SplitAct> = split_columns(&|i| xs[i], xs.len(), pool);
        let q2s: Vec<Q2Act<'_>> = acts.iter().zip(xs).map(|(a, x)| Q2Act::new(&a.xq, x.len() / GROUP_SIZE)).collect();
        let mut first = vec![0usize; sets.len() + 1];
        for (i, s) in sets.iter().enumerate() {
            first[i + 1] = first[i] + s.rows;
        }
        let x_offs: Vec<&[usize]> = sets.iter().map(|s| s.x_offs).collect();
        let outs: Vec<SendMut> = sets.iter_mut().map(|s| SendMut(s.out.as_mut_ptr())).collect();
        let run = |start: usize, end: usize| {
            with_krow(widest, |sc| {
                let mut i = first.partition_point(|&f| f <= start).saturating_sub(1);
                while i + 1 < first.len() && first[i] < end {
                    let (a, b) = (start.max(first[i]) - first[i], end.min(first[i + 1]) - first[i]);
                    let rows = first[i + 1] - first[i];
                    let (v, xis, out) = (&views[i], x_offs[i], outs[i]);
                    let (bx, gpr) = (xis.len(), widths[i] / GROUP_SIZE);
                    let sc = &mut sc[..gpr];
                    for r in a..b {
                        v.scales_into(r, gpr, sc);
                        let put = |bi: usize, raw_acc: f32| {
                            let act = &acts[xis[bi]];
                            let mut acc = raw_acc * act.sx;
                            for &(j, xv) in &act.outliers {
                                let (w, s) = q2tp_outlier(v.nib, r, gpr, j, sc);
                                acc += w * s * xv;
                            }
                            // SAFETY: disjoint row range `a..b` per worker, inside `out`.
                            unsafe { *out.at(bi * rows + r) = acc };
                        };
                        let mut bi = 0;
                        while bi + 4 <= bx {
                            let four = [&q2s[xis[bi]], &q2s[xis[bi + 1]], &q2s[xis[bi + 2]], &q2s[xis[bi + 3]]];
                            let accs = dot_q2tp_rows_i8(v.nib, r, gpr, four, sc);
                            accs.into_iter().enumerate().for_each(|(k, acc)| put(bi + k, acc));
                            bi += 4;
                        }
                        for bi in bi..bx {
                            put(bi, dot_q2tp_row_i8(v.nib, r, gpr, &q2s[xis[bi]], sc));
                        }
                    }
                    if let Some(then) = then {
                        for bi in 0..bx {
                            // SAFETY: the stretch this worker has just written.
                            then(unsafe { std::slice::from_raw_parts_mut(out.at(bi * rows + a), b - a) });
                        }
                    }
                    i += 1;
                }
            });
        };
        dispatch_rows(pool, first[sets.len()], &run);
        return true;
    }
    if !float_activations_active() {
        return false;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (sets, pool);
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !widths.iter().all(|&cols| q4tp_host_groups_enabled(cols)) {
            return false;
        }
        let mut views = Vec::with_capacity(sets.len());
        for (s, &cols) in sets.iter().zip(&widths) {
            let (_, codes, stride) = cortiq_core::quant::q4tp_sections(s.rows, cols);
            if s.dtype != TensorDtype::Q4TiledP || s.bytes.len() < codes + s.rows * stride {
                return false;
            }
            views.push(Q4tpView::new(s.bytes, s.rows, cols));
        }
        // whether the kernels take whole blocks of eight groups is the same for every such width
        let level = q4tp_host_level(widths[0]);
        // Most prompt and draft rows hit on the cards. Pack only the inputs
        // referenced by a host job, once even when several experts share one.
        // The width checks above cover every referenced input.
        let mut packed = vec![Vec::new(); xs.len()];
        for &xi in sets.iter().flat_map(|s| s.x_offs) {
            if packed[xi].is_empty() {
                q4tp_float_groups_input_into(xs[xi], &mut packed[xi], level == 1);
            }
        }
        let mut first = vec![0usize; sets.len() + 1];
        for (i, s) in sets.iter().enumerate() {
            first[i + 1] = first[i] + s.rows;
        }
        // Build each expert's input list once, not on every pool grain.
        let inputs: Vec<Vec<&[f32]>> = sets.iter()
            .map(|s| s.x_offs.iter().map(|&xi| packed[xi].as_slice()).collect())
            .collect();
        let outs: Vec<SendMut> = sets.iter_mut().map(|s| SendMut(s.out.as_mut_ptr())).collect();
        let run = |start: usize, end: usize| {
            let mut i = first.partition_point(|&f| f <= start).saturating_sub(1);
            while i + 1 < first.len() && first[i] < end {
                let (a, b) = (start.max(first[i]) - first[i], end.min(first[i + 1]) - first[i]);
                let rows = first[i + 1] - first[i];
                let (v, xps, out, cols) = (&views[i], &inputs[i], outs[i], widths[i]);
                // SAFETY: validated full group blocks, payloads and outputs;
                // each worker owns a..b for every token in this expert.
                unsafe {
                    q4tp_host_float_rows(level, v, a, b, xps, cols, rows, out);
                    if let Some(then) = then {
                        for bi in 0..xps.len() {
                            then(std::slice::from_raw_parts_mut(out.at(bi * rows + a), b - a));
                        }
                    }
                }
                i += 1;
            }
        };
        // Keep worker boundaries on full ladder tiles. The AVX2 single-input
        // path decodes eight rows together; the other paths need four.
        let rows = first[sets.len()].min(ROW_LIMIT.with(|c| c.get()));
        let dispatch = |job: &(dyn Fn(usize, usize) + Sync)| match pool {
            Some(p) if rows >= 256 => {
                let tile = if level == 1 && std::is_x86_feature_detected!("f16c") && inputs.iter().any(|x| x.len() == 1) { 8 } else { 4 };
                let grain = (rows / ((p.n_workers() + 1) * 8)).max(16).next_multiple_of(tile);
                p.run_rows_grain(rows, grain, job);
            }
            _ => job(0, rows),
        };
        use std::sync::atomic::Ordering::Relaxed;
        if !HOST_PROF_ON.load(Relaxed) {
            dispatch(&run);
            return true;
        }
        let t0 = std::time::Instant::now();
        // (no lock here: the threads would sleep at it, and what is measured would be the lock)
        thread_local! {
            static LAST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        }
        static JOBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let job = JOBS.fetch_add(1, Relaxed) + 1;
        dispatch(&|start, end| {
            let t = std::time::Instant::now();
            if LAST.replace(job) != job {
                HOST_PROF[2].fetch_add((t - t0).as_nanos() as u64, Relaxed);
            }
            run(start, end);
            HOST_PROF[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        });
        HOST_PROF[0].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        HOST_PROF[3].fetch_add(1, Relaxed);
        true
    }
}

/// `b` rows of activations (`xs`, `b * cols`) through a q4tp or q2tp payload
/// held outside a `QTensor` into `out` (`b * rows`, a row's outputs together):
/// the batched kernels a mapped tensor's `matmat` runs (int8 activations
/// where they are on). The CUDA backend's host experts of a prompt call.
/// False: another codec, or a payload shorter than the shape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tiledp_matmat_host(
    dtype: TensorDtype,
    bytes: &[u8],
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) -> bool {
    tiledp_matmat_host_panels(dtype, bytes, xs, b, rows, cols, out, pool, false)
}

/// Short prompt batches of a single off-card expert. Decode four rows' scale
/// ladders together, and share the unpack over two or three columns instead
/// of sending each remainder column through the whole matrix separately.
///
/// # Safety
/// AVX2 + FMA. A validated q4tp view; 2..=7 whole input and output vectors.
#[cfg(target_arch = "x86_64")]
unsafe fn q4tp_short_panel(
    v: &Q4tpView<'_>,
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    let (b, gpr) = (xs.len() / cols, cols / GROUP_SIZE);
    let acts = split_acts_pooled(xs, b, cols, pool);
    debug_assert!(acts.iter().all(|a| a.xg8.len() == gpr));
    let dst = SendMut(out.as_mut_ptr());
    // 5 = 3 + 2 instead of 4 + a single column. No panel has a tail.
    let first = if b == 5 { 3 } else { b.min(4) };
    dispatch_rows(pool, rows, &|start, end| {
        with_krow(4 * gpr, |sc| {
            for r in (start..end).step_by(4) {
                let n = (end - r).min(4);
                let ids = [r, r + 1, r + 2, r + 3];
                // SAFETY: the worker owns these rows of every input, and
                // split_acts_pooled supplies one xg8 correction per group.
                unsafe {
                    q4tp_scales_lanes(&[v; 4][..n], &ids[..n], gpr, sc);
                    for i in (0..n).step_by(2) {
                        let sc0 = &sc[i * gpr..(i + 1) * gpr];
                        if i + 1 == n {
                            q4tp_matmat_row_cols_v(v, r + i, gpr, &acts, sc0, 0, rows, dst);
                            break;
                        }
                        let sc1 = &sc[(i + 1) * gpr..(i + 2) * gpr];
                        let panel = |at, xs: &[SplitAct]| match xs.len() {
                            2 => q4tp_matmat_2rows_fma::<2>(v, r + i, gpr, xs, sc0, sc1, at, rows, dst),
                            3 => q4tp_matmat_2rows_fma::<3>(v, r + i, gpr, xs, sc0, sc1, at, rows, dst),
                            4 => q4tp_matmat_2rows_fma::<4>(v, r + i, gpr, xs, sc0, sc1, at, rows, dst),
                            _ => unreachable!(),
                        };
                        panel(0, &acts[..first]);
                        if first < b {
                            panel(first, &acts[first..]);
                        }
                    }
                }
            }
        })
    });
}

/// Like `tiledp_matmat_host`, with optional short AVX2 panels for NemoChonk
/// on CUDA. This never selects a different activation mode.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tiledp_matmat_host_panels(
    dtype: TensorDtype,
    bytes: &[u8],
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
    short: bool,
) -> bool {
    if cols % GROUP_SIZE != 0 || xs.len() < b * cols || out.len() < b * rows {
        return false;
    }
    let (xs, out) = (&xs[..b * cols], &mut out[..b * rows]);
    match dtype {
        TensorDtype::Q4TiledP => {
            let (_, codes, stride) = cortiq_core::quant::q4tp_sections(rows, cols);
            if bytes.len() < codes + rows * stride {
                return false;
            }
            #[cfg(target_arch = "x86_64")]
            if float_activations_active() && q4tp_host_groups_enabled(cols) {
                let v = Q4tpView::new(bytes, rows, cols);
                let dst = SendMut(out.as_mut_ptr());
                let level = q4tp_host_level(cols);
                Q4TP_XP_TLS.with(|cell| {
                    // Every token ends at an eight-group boundary, so one
                    // transpose of the whole batch preserves its row layout.
                    let mut xp = cell.borrow_mut();
                    q4tp_float_groups_input_into(xs, &mut xp, level == 1);
                    if b <= 16 {
                        let mut xps_arr: [&[f32]; 16] = [&[]; 16];
                        for (i, ch) in xp.chunks_exact(cols).enumerate() {
                            xps_arr[i] = ch;
                        }
                        let xps = &xps_arr[..b];
                        dispatch_rows(pool, rows, &|start, end| {
                            // SAFETY: AVX2+FMA, group width and payload sizes checked;
                            // the worker owns this row range for every input.
                            unsafe { q4tp_host_float_rows(level, &v, start, end, xps, cols, rows, dst) };
                        });
                    } else {
                        let xps: Vec<&[f32]> = xp.chunks_exact(cols).collect();
                        dispatch_rows(pool, rows, &|start, end| {
                            // SAFETY: AVX2+FMA, group width and payload sizes checked;
                            // the worker owns this row range for every input.
                            unsafe { q4tp_host_float_rows(level, &v, start, end, &xps, cols, rows, dst) };
                        });
                    }
                });
                return true;
            }
            #[cfg(target_arch = "x86_64")]
            if short
                && (2..=7).contains(&b)
                && cols > 0
                && !row_exact()
                && a8w8_enabled()
                && q4tp_fma_x86()
                && !q4tp_blocked_x86()
            {
                // SAFETY: validated above; A8W8 is already the selected activation mode.
                unsafe { q4tp_short_panel(&Q4tpView::new(bytes, rows, cols), xs, rows, cols, out, pool) };
                return true;
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = short;
            q4tp_matmat(bytes, xs, b, rows, cols, out, pool);
            true
        }
        TensorDtype::Q2TiledP => {
            let (_, codes, stride) = cortiq_core::quant::q2tp_sections(rows, cols);
            if bytes.len() < codes + rows * stride {
                return false;
            }
            q2tp_matmat(bytes, xs, b, rows, cols, out, pool);
            true
        }
        _ => false,
    }
}

/// Fused two-input q4tp matvec — the SwiGLU gate/up pair. Weights and the
/// row ladder are read once and spent on both activation streams.
#[allow(clippy::too_many_arguments)]
fn q4tp_matvec2(
    bytes: &[u8],
    x1: &[f32],
    x2: &[f32],
    rows: usize,
    cols: usize,
    o1: &mut [f32],
    o2: &mut [f32],
    pool: Option<&Pool>,
) {
    let gpr = cols / GROUP_SIZE;
    let v = Q4tpView::new(bytes, rows, cols);
    let (p1, p2) = (SendMut(o1.as_mut_ptr()), SendMut(o2.as_mut_ptr()));
    let run = |start: usize, end: usize| {
        let mut sc = vec![0f32; gpr];
        for r in start..end {
            v.scales_into(r, gpr, &mut sc);
            // SAFETY: disjoint row ranges per worker.
            unsafe {
                *p1.at(r) = q4tp_row_exact(v.nib, r, gpr, x1, &sc);
                *p2.at(r) = q4tp_row_exact(v.nib, r, gpr, x2, &sc);
            }
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// One q2tp outlier weight at column `j` of row `r`: the 2-bit code and
/// its group scale, mirrored on `q4tp_outlier`.
#[inline]
fn q2tp_outlier(chunks: &[u8], r: usize, gpr: usize, j: usize, scales: &[f32]) -> (f32, f32) {
    let (gi, k) = (j / GROUP_SIZE, j % GROUP_SIZE);
    let byte = chunks[(r * gpr + gi) * Q2TP_CHUNK + k / 4];
    let c = (byte >> (2 * (k % 4))) & 3;
    (c as f32 - 1.5, scales[gi])
}

/// Unpack 8 packed q2tp bytes (32 2-bit codes) in registers with zero table lookups.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q2tp_unpack_avx2(ch: *const u8) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    // SAFETY: caller ensures `ch` holds at least 8 bytes (`Q2TP_CHUNK`).
    let raw = unsafe { _mm_loadl_epi64(ch.cast()) };
    let v = _mm256_cvtepu8_epi32(raw);
    let t0 = _mm256_and_si256(v, _mm256_set1_epi32(0x03));
    let t1 = _mm256_and_si256(_mm256_slli_epi32(v, 6), _mm256_set1_epi32(0x0300));
    let t2 = _mm256_and_si256(_mm256_slli_epi32(v, 12), _mm256_set1_epi32(0x0300_00));
    let t3 = _mm256_and_si256(_mm256_slli_epi32(v, 18), _mm256_set1_epi32(0x0300_0000u32 as i32));
    _mm256_or_si256(_mm256_or_si256(t0, t1), _mm256_or_si256(t2, t3))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32_avx2(quad: core::arch::x86_64::__m256i) -> i32 {
    use core::arch::x86_64::*;
    let sum128 = _mm_add_epi32(_mm256_castsi256_si128(quad), _mm256_extracti128_si256(quad, 1));
    let sum64 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0b01_00_11_10));
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, _mm_shuffle_epi32(sum64, 0b10_11_00_01)))
}

/// Eight packed q2tp bytes against 32 signed activation bytes using register unpacking.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q2tp_code_dot_avx2(ch: &[u8], x: &[i8]) -> i32 {
    use core::arch::x86_64::*;
    debug_assert!(ch.len() >= Q2TP_CHUNK && x.len() >= GROUP_SIZE);
    let codes = unsafe { q2tp_unpack_avx2(ch.as_ptr()) };
    let xv = unsafe { _mm256_loadu_si256(x.as_ptr().cast()) };
    let pair = _mm256_maddubs_epi16(codes, xv);
    let quad = _mm256_madd_epi16(pair, _mm256_set1_epi16(1));
    unsafe { hsum_epi32_avx2(quad) }
}

/// One row unpacked once against `K` pre-quantized activation vectors.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q2tp_rows_avx2<const K: usize>(
    chunks: &[u8],
    r: usize,
    gpr: usize,
    acts: [&Q2Act; K],
    scales: &[f32],
) -> [f32; K] {
    use core::arch::x86_64::*;
    let mut acc = [0.0f32; K];
    let base = r * gpr * Q2TP_CHUNK;
    let ones = _mm256_set1_epi16(1);
    for gi in 0..gpr {
        // SAFETY: `chunks` has `gpr * Q2TP_CHUNK` bytes per row and `acts[m].xq` has `gpr * GROUP_SIZE`.
        let codes = unsafe { q2tp_unpack_avx2(chunks.as_ptr().add(base + gi * Q2TP_CHUNK)) };
        let sc = scales[gi];
        for m in 0..K {
            let xv = unsafe { _mm256_loadu_si256(acts[m].xq.as_ptr().add(gi * GROUP_SIZE).cast()) };
            let pair = _mm256_maddubs_epi16(codes, xv);
            let dot = unsafe { hsum_epi32_avx2(_mm256_madd_epi16(pair, ones)) };
            acc[m] += sc * (dot as f32 - 1.5 * acts[m].sums[gi] as f32);
        }
    }
    acc
}

/// Add one group's `[f32; 4]` partial dot products (`q0..q3`, each 8×`i32`)
/// into `acc_v` across 4 consecutive rows in parallel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q2tp_reduce_4rows_avx2(
    q0: core::arch::x86_64::__m256i,
    q1: core::arch::x86_64::__m256i,
    q2: core::arch::x86_64::__m256i,
    q3: core::arch::x86_64::__m256i,
    sc: core::arch::x86_64::__m128,
    hv: core::arch::x86_64::__m128,
    acc_v: core::arch::x86_64::__m128,
) -> core::arch::x86_64::__m128 {
    use core::arch::x86_64::*;
    let s01 = _mm256_hadd_epi32(q0, q1);
    let s23 = _mm256_hadd_epi32(q2, q3);
    let s0123 = _mm256_hadd_epi32(s01, s23);
    let dots = _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256::<1>(s0123));
    _mm_add_ps(acc_v, _mm_mul_ps(sc, _mm_add_ps(_mm_cvtepi32_ps(dots), hv)))
}

/// Four consecutive rows against one activation vector: loads `xv` once per group.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q2tp_4rows_avx2(
    chunks: &[u8],
    r0: usize,
    gpr: usize,
    q2a: &Q2Act<'_>,
    sc4: &[f32],
) -> [f32; 4] {
    use core::arch::x86_64::*;
    let row_bytes = gpr * Q2TP_CHUNK;
    let p0 = unsafe { chunks.as_ptr().add(r0 * row_bytes) };
    let p1 = unsafe { p0.add(row_bytes) };
    let p2 = unsafe { p1.add(row_bytes) };
    let p3 = unsafe { p2.add(row_bytes) };
    let ones = _mm256_set1_epi16(1);
    let mut acc_v = _mm_setzero_ps();
    for gi in 0..gpr {
        let off = gi * Q2TP_CHUNK;
        let xv = unsafe { _mm256_loadu_si256(q2a.xq.as_ptr().add(gi * GROUP_SIZE).cast()) };
        let q0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unsafe { q2tp_unpack_avx2(p0.add(off)) }, xv), ones);
        let q1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unsafe { q2tp_unpack_avx2(p1.add(off)) }, xv), ones);
        let q2 = _mm256_madd_epi16(_mm256_maddubs_epi16(unsafe { q2tp_unpack_avx2(p2.add(off)) }, xv), ones);
        let q3 = _mm256_madd_epi16(_mm256_maddubs_epi16(unsafe { q2tp_unpack_avx2(p3.add(off)) }, xv), ones);
        let sc = _mm_set_ps(sc4[3 * gpr + gi], sc4[2 * gpr + gi], sc4[gpr + gi], sc4[gi]);
        let hv = _mm_set1_ps(-1.5 * q2a.sums[gi] as f32);
        acc_v = unsafe { q2tp_reduce_4rows_avx2(q0, q1, q2, q3, sc, hv, acc_v) };
    }
    let mut acc = [0.0f32; 4];
    unsafe { _mm_storeu_ps(acc.as_mut_ptr(), acc_v) };
    acc
}

/// One row unpacked once against `K` pre-quantized activation vectors using
/// 256-bit YMM AVX-512 VNNI (`vpdpbusd`) to avoid 512-bit ZMM downclocking.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512vl,avx512vnni")]
unsafe fn dot_q2tp_rows_avx512vnni<const K: usize>(
    chunks: &[u8],
    r: usize,
    gpr: usize,
    acts: [&Q2Act; K],
    scales: &[f32],
) -> [f32; K] {
    use core::arch::x86_64::*;
    let mut acc = [0.0f32; K];
    let base = r * gpr * Q2TP_CHUNK;
    let zero256 = _mm256_setzero_si256();
    for gi in 0..gpr {
        // SAFETY: `chunks` has `gpr * Q2TP_CHUNK` bytes per row and `acts[m].xq` has `gpr * GROUP_SIZE`.
        let codes = unsafe { q2tp_unpack_avx2(chunks.as_ptr().add(base + gi * Q2TP_CHUNK)) };
        let sc = scales[gi];
        for m in 0..K {
            let xv = unsafe { _mm256_loadu_si256(acts[m].xq.as_ptr().add(gi * GROUP_SIZE).cast()) };
            let quad = _mm256_dpbusd_epi32(zero256, codes, xv);
            let dot = unsafe { hsum_epi32_avx2(quad) };
            acc[m] += sc * (dot as f32 - 1.5 * acts[m].sums[gi] as f32);
        }
    }
    acc
}

/// Four consecutive rows against one activation vector using 256-bit YMM VNNI
/// (`vpdpbusd`), avoiding 512-bit ZMM downclocking while vectorizing all 4 sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512vl,avx512vnni")]
unsafe fn q2tp_4rows_avx512vnni(
    chunks: &[u8],
    r0: usize,
    gpr: usize,
    q2a: &Q2Act<'_>,
    sc4: &[f32],
) -> [f32; 4] {
    use core::arch::x86_64::*;
    let row_bytes = gpr * Q2TP_CHUNK;
    let p0 = unsafe { chunks.as_ptr().add(r0 * row_bytes) };
    let p1 = unsafe { p0.add(row_bytes) };
    let p2 = unsafe { p1.add(row_bytes) };
    let p3 = unsafe { p2.add(row_bytes) };
    let zero256 = _mm256_setzero_si256();
    let mut acc_v = _mm_setzero_ps();
    for gi in 0..gpr {
        let off = gi * Q2TP_CHUNK;
        let xv = unsafe { _mm256_loadu_si256(q2a.xq.as_ptr().add(gi * GROUP_SIZE).cast()) };
        let q0 = _mm256_dpbusd_epi32(zero256, unsafe { q2tp_unpack_avx2(p0.add(off)) }, xv);
        let q1 = _mm256_dpbusd_epi32(zero256, unsafe { q2tp_unpack_avx2(p1.add(off)) }, xv);
        let q2 = _mm256_dpbusd_epi32(zero256, unsafe { q2tp_unpack_avx2(p2.add(off)) }, xv);
        let q3 = _mm256_dpbusd_epi32(zero256, unsafe { q2tp_unpack_avx2(p3.add(off)) }, xv);
        let sc = _mm_set_ps(sc4[3 * gpr + gi], sc4[2 * gpr + gi], sc4[gpr + gi], sc4[gi]);
        let hv = _mm_set1_ps(-1.5 * q2a.sums[gi] as f32);
        acc_v = unsafe { q2tp_reduce_4rows_avx2(q0, q1, q2, q3, sc, hv, acc_v) };
    }
    let mut acc = [0.0f32; 4];
    unsafe { _mm_storeu_ps(acc.as_mut_ptr(), acc_v) };
    acc
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn q2tp_avx2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Opt-in via `CMF_Q2TP_AVX512=1`: on Intel Xeon Cascade Lake even 256-bit
/// `vpdpbusd` throttled to ~1.86 tok/s vs 3.93 tok/s for vectorized 4-row AVX2.
#[cfg(target_arch = "x86_64")]
#[inline]
fn q2tp_avx512vnni_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("CMF_Q2TP_AVX512").as_deref() == Some(std::ffi::OsStr::new("1"))
            && std::env::var_os("CMF_AVX512").as_deref() != Some(std::ffi::OsStr::new("0"))
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    })
}

/// Quantized activations as the q2tp rows read them: the group sums the
/// half-integer grid asks for and, on ARM, the bytes in the order the 2-bit
/// fields unpack in, laid out once per product and not once per row.
struct Q2Act<'a> {
    xq: &'a [i8],
    sums: Vec<i32>,
    /// Two groups (64 bytes) at a time: the bytes of every fourth position
    /// together, as `c & 3`, `c >> 2 & 3`, .. of sixteen code bytes lie.
    #[cfg(target_arch = "aarch64")]
    lanes: Vec<i8>,
    /// `1.5 · sums`.
    #[cfg(target_arch = "aarch64")]
    half: Vec<f32>,
}

impl<'a> Q2Act<'a> {
    fn new(xq: &'a [i8], gpr: usize) -> Self {
        let sums = q1_group_sums(xq, gpr);
        #[cfg(target_arch = "aarch64")]
        let lanes = (0..gpr / 2 * 64).map(|i| xq[i / 64 * 64 + i % 16 * 4 + i / 16 % 4]).collect();
        #[cfg(target_arch = "aarch64")]
        let half = sums.iter().map(|&s| 1.5 * s as f32).collect();
        Self {
            xq,
            sums,
            #[cfg(target_arch = "aarch64")]
            lanes,
            #[cfg(target_arch = "aarch64")]
            half,
        }
    }
}

/// [`dot_q2tp_row_i8`] over `K` activation vectors: the row's codes unpack
/// once for all of them, and each vector gets the bits it gets alone.
#[inline]
fn dot_q2tp_rows_i8<const K: usize>(
    chunks: &[u8],
    r: usize,
    gpr: usize,
    acts: [&Q2Act; K],
    scales: &[f32],
) -> [f32; K] {
    #[cfg(target_arch = "aarch64")]
    {
        let row = &chunks[r * gpr * Q2TP_CHUNK..(r + 1) * gpr * Q2TP_CHUNK];
        debug_assert!(scales.len() >= gpr && acts.iter().all(|a| a.half.len() == gpr));
        // SAFETY: the slices above hold `gpr` groups; every caller is gated
        // by `a8w8_enabled()`, which asks for dotprod.
        let mut acc = unsafe { dot_q2tp_rows_sdot(row, gpr, acts, scales) };
        // the groups past the last four
        for (acc, a) in acc.iter_mut().zip(acts) {
            for gi in gpr / 4 * 4..gpr {
                *acc += scales[gi] * (q2tp_group_dot(row, gi, a.xq) as f32 - a.half[gi]);
            }
        }
        acc
    }
    #[cfg(target_arch = "x86_64")]
    {
        if q2tp_avx512vnni_enabled() {
            // SAFETY: AVX-512F/BW/VNNI checked; `chunks` and `acts` carry `gpr` full groups per row.
            return unsafe { dot_q2tp_rows_avx512vnni(chunks, r, gpr, acts, scales) };
        }
        if q2tp_avx2_enabled() {
            // SAFETY: AVX2 checked; `chunks` and `acts` carry `gpr` full groups per row.
            return unsafe { dot_q2tp_rows_avx2(chunks, r, gpr, acts, scales) };
        }
        acts.map(|a| dot_q2tp_row_i8(chunks, r, gpr, a, scales))
    }
    #[cfg(all(not(target_arch = "aarch64"), not(target_arch = "x86_64")))]
    {
        acts.map(|a| dot_q2tp_row_i8(chunks, r, gpr, a, scales))
    }
}

/// One group's code dot, the plain loop.
#[cfg(target_arch = "aarch64")]
fn q2tp_group_dot(row: &[u8], gi: usize, xq: &[i8]) -> i32 {
    let xg = &xq[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE];
    let code = |k: usize| (row[gi * Q2TP_CHUNK + k / 4] >> (2 * (k % 4)) & 3) as i32;
    xg.iter().enumerate().map(|(k, &x)| code(k) * x as i32).sum()
}

/// Four groups a step: 32 code bytes unpack into eight vectors of codes,
/// eight SDOTs a token turn them into four group dots, and the scales apply
/// to the four at once.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q2tp_rows_sdot<const K: usize>(
    row: &[u8],
    gpr: usize,
    acts: [&Q2Act; K],
    scales: &[f32],
) -> [f32; K] {
    use core::arch::aarch64::*;
    use core::arch::asm;
    // SAFETY: `gpr` groups of codes, scales and activations (see the caller).
    unsafe {
        let three = vdupq_n_u8(3);
        let mut acc = [vdupq_n_f32(0.0); K];
        for bi in 0..gpr / 4 {
            let p = row.as_ptr().add(bi * 4 * Q2TP_CHUNK);
            let (b0, b1) = (vld1q_u8(p), vld1q_u8(p.add(16)));
            let c = [
                vandq_u8(b0, three),
                vandq_u8(vshrq_n_u8::<2>(b0), three),
                vandq_u8(vshrq_n_u8::<4>(b0), three),
                vshrq_n_u8::<6>(b0),
                vandq_u8(b1, three),
                vandq_u8(vshrq_n_u8::<2>(b1), three),
                vandq_u8(vshrq_n_u8::<4>(b1), three),
                vshrq_n_u8::<6>(b1),
            ];
            let sc = vld1q_f32(scales.as_ptr().add(bi * 4));
            for (acc, a) in acc.iter_mut().zip(acts) {
                let x = a.lanes.as_ptr().add(bi * 4 * GROUP_SIZE);
                let (mut d0, mut d1) = (vdupq_n_s32(0), vdupq_n_s32(0));
                asm!(
                    "ldp {x0:q}, {x1:q}, [{x}]",
                    "ldp {x2:q}, {x3:q}, [{x}, #32]",
                    "sdot {d0:v}.4s, {c0:v}.16b, {x0:v}.16b",
                    "sdot {d0:v}.4s, {c1:v}.16b, {x1:v}.16b",
                    "sdot {d0:v}.4s, {c2:v}.16b, {x2:v}.16b",
                    "sdot {d0:v}.4s, {c3:v}.16b, {x3:v}.16b",
                    "ldp {x0:q}, {x1:q}, [{x}, #64]",
                    "ldp {x2:q}, {x3:q}, [{x}, #96]",
                    "sdot {d1:v}.4s, {c4:v}.16b, {x0:v}.16b",
                    "sdot {d1:v}.4s, {c5:v}.16b, {x1:v}.16b",
                    "sdot {d1:v}.4s, {c6:v}.16b, {x2:v}.16b",
                    "sdot {d1:v}.4s, {c7:v}.16b, {x3:v}.16b",
                    x = in(reg) x,
                    d0 = inout(vreg) d0, d1 = inout(vreg) d1,
                    c0 = in(vreg) c[0], c1 = in(vreg) c[1], c2 = in(vreg) c[2], c3 = in(vreg) c[3],
                    c4 = in(vreg) c[4], c5 = in(vreg) c[5], c6 = in(vreg) c[6], c7 = in(vreg) c[7],
                    x0 = out(vreg) _, x1 = out(vreg) _, x2 = out(vreg) _, x3 = out(vreg) _,
                    options(pure, readonly, nostack),
                );
                let d = vcvtq_f32_s32(vpaddq_s32(d0, d1));
                *acc = vfmaq_f32(*acc, sc, vsubq_f32(d, vld1q_f32(a.half.as_ptr().add(bi * 4))));
            }
        }
        acc.map(|a| vaddvq_f32(a))
    }
}

/// Integer dot of one q2tp row against pre-quantized activations:
/// Σ_g s_g · (Σ c·xq − 1.5·Σ xq). The half-integer grid (c − 1.5)
/// becomes exact integer math through the group sums — the same trick
/// every a8w8 kernel in this file rides.
#[inline]
fn dot_q2tp_row_i8(
    chunks: &[u8],
    r: usize,
    gpr: usize,
    act: &Q2Act,
    scales: &[f32],
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    return dot_q2tp_rows_i8(chunks, r, gpr, [act], scales)[0];
    #[cfg(target_arch = "x86_64")]
    if q2tp_avx512vnni_enabled() {
        return dot_q2tp_rows_i8(chunks, r, gpr, [act], scales)[0];
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (xq, gsum) = (act.xq, &act.sums);
        let mut acc = 0f32;
        let base = r * gpr * Q2TP_CHUNK;
        #[cfg(not(target_arch = "x86_64"))]
        let mut codes = [0i8; GROUP_SIZE];
        #[cfg(target_arch = "x86_64")]
        // Cache the process-wide AVX2 decision; probing it for every 32-weight
        // group adds a branch to the hottest Q2TP row loop while retaining the
        // established table-load AVX2 arithmetic (and without coupling this path
        // to the separate FMA-gated A8W8 switch).
        let avx2 = q2tp_avx2_enabled();
        for gi in 0..gpr {
            let ch = &chunks[base + gi * Q2TP_CHUNK..base + (gi + 1) * Q2TP_CHUNK];
            let xg = &xq[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE];
            #[cfg(target_arch = "x86_64")]
            let dot: i32 = if avx2 {
                // SAFETY: the runtime feature check gates the target-feature body;
                // the group slices above are exactly 8 and 32 bytes long.
                unsafe { q2tp_code_dot_avx2(ch, xg) }
            } else {
                ch.iter()
                    .enumerate()
                    .map(|(k, &b)| {
                        ((b & 3) as i32) * xg[k * 4] as i32
                            + (((b >> 2) & 3) as i32) * xg[k * 4 + 1] as i32
                            + (((b >> 4) & 3) as i32) * xg[k * 4 + 2] as i32
                            + (((b >> 6) & 3) as i32) * xg[k * 4 + 3] as i32
                    })
                    .sum()
            };
            #[cfg(not(target_arch = "x86_64"))]
            let dot: i32 = {
                for (k, &b) in ch.iter().enumerate() {
                    codes[k * 4] = (b & 3) as i8;
                    codes[k * 4 + 1] = ((b >> 2) & 3) as i8;
                    codes[k * 4 + 2] = ((b >> 4) & 3) as i8;
                    codes[k * 4 + 3] = ((b >> 6) & 3) as i8;
                }
                codes
                    .iter()
                    .zip(xg)
                    .map(|(&c, &x)| c as i32 * x as i32)
                    .sum()
            };
            acc += scales[gi] * (dot as f32 - 1.5 * gsum[gi] as f32);
        }
        acc
    }
}

/// Exact f32 dot of one q2tp row: 2-bit fields LSB-first, (c − 1.5)·s.
/// Scalar on purpose — the 2-bit class targets the GPU graph; the CPU
/// path exists for parity gates and small-machine fallback.
fn q2tp_row_exact(chunks: &[u8], r: usize, gpr: usize, x: &[f32], scales: &[f32]) -> f32 {
    q2tp_row_exact_center(chunks, r, gpr, x, scales, 1.5)
}

/// Fused Prism affine row: the derived correction is applied inside the
/// decoded code, avoiding a second accumulated dot and avoiding cancellation
/// between `B=(c-1.5)s` and `+.5s` for long 5120/17408 rows.
#[inline]
fn q2tp_affine_row_exact(chunks: &[u8], r: usize, gpr: usize, x: &[f32], scales: &[f32]) -> f32 {
    q2tp_row_exact_center(chunks, r, gpr, x, scales, 1.0)
}

#[inline]
fn q2tp_row_exact_center(
    chunks: &[u8],
    r: usize,
    gpr: usize,
    x: &[f32],
    scales: &[f32],
    center: f32,
) -> f32 {
    let mut acc = 0f32;
    for gi in 0..gpr {
        let ch = &chunks[(r * gpr + gi) * Q2TP_CHUNK..(r * gpr + gi + 1) * Q2TP_CHUNK];
        let s = scales[gi];
        let xb = &x[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE];
        let mut g = 0f32;
        for (k, &b) in ch.iter().enumerate() {
            g += ((b & 3) as f32 - center) * xb[k * 4]
                + (((b >> 2) & 3) as f32 - center) * xb[k * 4 + 1]
                + (((b >> 4) & 3) as f32 - center) * xb[k * 4 + 2]
                + (((b >> 6) & 3) as f32 - center) * xb[k * 4 + 3];
        }
        acc += s * g;
    }
    acc
}

fn q2tp_matvec(
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    q2tp_matvec_mode(bytes, x, rows, cols, out, pool, false);
}

fn q2tp_affine_matvec(
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    q2tp_matvec_mode(bytes, x, rows, cols, out, pool, true);
}

/// Shared i8 q2tp range runner used by `q2tp_matvec_mode` and `tiledp_rows_host_many`.
fn q2tp_i8_range(v: &Q4tpView<'_>, start: usize, end: usize, gpr: usize, act: &SplitAct, q2: &Q2Act<'_>, out_addr: SendMut) {
    #[cfg(target_arch = "x86_64")]
    {
        let vnni512 = q2tp_avx512vnni_enabled();
        if (vnni512 || q2tp_avx2_enabled()) && end - start >= 4 {
            with_krow(gpr * 4, |sc4| {
                let mut r = start;
                while r + 4 <= end {
                    for i in 0..4 {
                        v.scales_into(r + i, gpr, &mut sc4[i * gpr..(i + 1) * gpr]);
                    }
                    // SAFETY: SIMD feature runtime-checked and 4 rows guaranteed inside `r..end`.
                    let mut accs = if vnni512 {
                        unsafe { q2tp_4rows_avx512vnni(v.nib, r, gpr, q2, sc4) }
                    } else {
                        unsafe { q2tp_4rows_avx2(v.nib, r, gpr, q2, sc4) }
                    };
                for i in 0..4 {
                    accs[i] *= act.sx;
                    let sc = &sc4[i * gpr..(i + 1) * gpr];
                    for &(j, xv) in &act.outliers {
                        let (w, s) = q2tp_outlier(v.nib, r + i, gpr, j, sc);
                        accs[i] += w * s * xv;
                    }
                    // SAFETY: disjoint row range per worker.
                    unsafe { *out_addr.at(r + i) = accs[i] };
                }
                r += 4;
            }
            for r in r..end {
                v.scales_into(r, gpr, &mut sc4[..gpr]);
                let mut acc = dot_q2tp_row_i8(v.nib, r, gpr, q2, &sc4[..gpr]) * act.sx;
                for &(j, xv) in &act.outliers {
                    let (w, s) = q2tp_outlier(v.nib, r, gpr, j, &sc4[..gpr]);
                    acc += w * s * xv;
                }
                // SAFETY: disjoint row range per worker.
                unsafe { *out_addr.at(r) = acc };
            }
        });
        return;
        }
    }
    with_krow(gpr, |sc| {
        for r in start..end {
            v.scales_into(r, gpr, sc);
            let mut acc = dot_q2tp_row_i8(v.nib, r, gpr, q2, sc) * act.sx;
            for &(j, xv) in &act.outliers {
                let (w, s) = q2tp_outlier(v.nib, r, gpr, j, sc);
                acc += w * s * xv;
            }
            // SAFETY: disjoint row ranges per worker.
            unsafe { *out_addr.at(r) = acc };
        }
    });
}

fn q2tp_matvec_mode(
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
    affine: bool,
) {
    debug_assert_eq!(out.len(), rows);
    let gpr = cols / GROUP_SIZE;
    let v = Q4tpView::new_q2(bytes, rows, cols);
    let out_addr = SendMut(out.as_mut_ptr());
    // a8w8 fast path (CMF_SDOT=0 keeps the exact scalar walk): integer
    // code dots + group sums, exact outlier correction — the same
    // contract as every sibling kernel; measured 2-bit rows were the
    // only scalar holdout in the family.
    if !affine && a8w8_enabled() {
        let act = split_act(x);
        let q2 = Q2Act::new(&act.xq, gpr);
        let (act, q2) = (&act, &q2);
        let run = move |start: usize, end: usize| q2tp_i8_range(&v, start, end, gpr, act, q2, out_addr);
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = |start: usize, end: usize| {
        with_krow(gpr, |sc| {
            for r in start..end {
                v.scales_into(r, gpr, sc);
                // SAFETY: disjoint row ranges per worker.
                unsafe {
                    *out_addr.at(r) = if affine {
                        q2tp_affine_row_exact(v.nib, r, gpr, x, sc)
                    } else {
                        q2tp_row_exact(v.nib, r, gpr, x, sc)
                    }
                };
            }
        })
    };
    dispatch_rows(pool, rows, &run);
}

/// Fused two-input q2tp matvec — the SwiGLU gate/up pair.
#[allow(clippy::too_many_arguments)]
fn q2tp_matvec2(
    bytes: &[u8],
    x1: &[f32],
    x2: &[f32],
    rows: usize,
    cols: usize,
    o1: &mut [f32],
    o2: &mut [f32],
    pool: Option<&Pool>,
) {
    q2tp_matvec2_mode(bytes, x1, x2, rows, cols, o1, o2, pool, false);
}

#[allow(clippy::too_many_arguments)]
fn q2tp_affine_matvec2(
    bytes: &[u8],
    x1: &[f32],
    x2: &[f32],
    rows: usize,
    cols: usize,
    o1: &mut [f32],
    o2: &mut [f32],
    pool: Option<&Pool>,
) {
    q2tp_matvec2_mode(bytes, x1, x2, rows, cols, o1, o2, pool, true);
}

#[allow(clippy::too_many_arguments)]
fn q2tp_matvec2_mode(
    bytes: &[u8],
    x1: &[f32],
    x2: &[f32],
    rows: usize,
    cols: usize,
    o1: &mut [f32],
    o2: &mut [f32],
    pool: Option<&Pool>,
    affine: bool,
) {
    let gpr = cols / GROUP_SIZE;
    let v = Q4tpView::new_q2(bytes, rows, cols);
    let (p1, p2) = (SendMut(o1.as_mut_ptr()), SendMut(o2.as_mut_ptr()));
    let run = |start: usize, end: usize| {
        let mut sc = vec![0f32; gpr];
        for r in start..end {
            v.scales_into(r, gpr, &mut sc);
            // SAFETY: disjoint row ranges per worker.
            unsafe {
                *p1.at(r) = if affine {
                    q2tp_affine_row_exact(v.nib, r, gpr, x1, &sc)
                } else {
                    q2tp_row_exact(v.nib, r, gpr, x1, &sc)
                };
                *p2.at(r) = if affine {
                    q2tp_affine_row_exact(v.nib, r, gpr, x2, &sc)
                } else {
                    q2tp_row_exact(v.nib, r, gpr, x2, &sc)
                };
            }
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// Test doors into the host 2-bit kernels: the stand's heap corruption
/// pointed at down-shaped tensors, and the private fns need a way to be
/// held to a reference without a model file around them.
pub fn q2tp_matvec_for_test(bytes: &[u8], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    // The facade IS the reference: encoder oracles hold requant output
    // to the exact scalar walk. The production dispatch may take the i8
    // fast path, whose error scale is the ACTIVATIONS' — a different
    // claim than the encoder correctness these tests pin.
    let gpr = cols / GROUP_SIZE;
    let v = Q4tpView::new_q2(bytes, rows, cols);
    with_krow(gpr, |sc| {
        for r in 0..rows {
            v.scales_into(r, gpr, sc);
            out[r] = q2tp_row_exact(v.nib, r, gpr, x, sc);
        }
    });
}

/// Test door for the descriptor-specific fused affine decode.  Production
/// callers select this through a validated Prism header, never by dtype alone.
pub fn q2tp_affine_matvec_for_test(
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    q2tp_affine_matvec(bytes, x, rows, cols, out, None);
}

pub fn q2tp_matmat_for_test(
    bytes: &[u8],
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    q2tp_matmat(bytes, xs_all, b, rows, cols, out, None);
}

/// Batched q2tp matmat: the rows of `q2tp_matvec`, every column at once.
fn q2tp_matmat(
    bytes: &[u8],
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    q2tp_matmat_mode(bytes, xs_all, b, rows, cols, out, pool, false);
}

fn q2tp_affine_matmat(
    bytes: &[u8],
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    q2tp_matmat_mode(bytes, xs_all, b, rows, cols, out, pool, true);
}

fn q2tp_matmat_mode(
    bytes: &[u8],
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
    affine: bool,
) {
    debug_assert_eq!(out.len(), b * rows);
    let gpr = cols / GROUP_SIZE;
    let v = Q4tpView::new_q2(bytes, rows, cols);
    let out_addr = SendMut(out.as_mut_ptr());
    // The integer rows of `q2tp_matvec_mode`, a row's codes and scales read
    // once for every column: each column gets the bits of its own matvec.
    if !affine && a8w8_enabled() {
        let acts = split_columns(&|bi| &xs_all[bi * cols..(bi + 1) * cols], b, pool);
        let q2: Vec<Q2Act> = acts.iter().map(|a| Q2Act::new(&a.xq, gpr)).collect();
        let (acts, q2) = (&acts, &q2);
        let run = |start: usize, end: usize| {
            with_krow(gpr, |sc| {
                for r in start..end {
                    v.scales_into(r, gpr, sc);
                    let put = |bi: usize, acc: f32| {
                        let act = &acts[bi];
                        let mut acc = acc * act.sx;
                        for &(j, xv) in &act.outliers {
                            let (w, s) = q2tp_outlier(v.nib, r, gpr, j, sc);
                            acc += w * s * xv;
                        }
                        // SAFETY: disjoint row ranges per worker.
                        unsafe { *out_addr.at(bi * rows + r) = acc };
                    };
                    let mut bi = 0;
                    while bi + 4 <= b {
                        let four = [&q2[bi], &q2[bi + 1], &q2[bi + 2], &q2[bi + 3]];
                        let accs = dot_q2tp_rows_i8(v.nib, r, gpr, four, sc);
                        accs.into_iter().enumerate().for_each(|(k, acc)| put(bi + k, acc));
                        bi += 4;
                    }
                    for bi in bi..b {
                        put(bi, dot_q2tp_row_i8(v.nib, r, gpr, &q2[bi], sc));
                    }
                }
            })
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = |start: usize, end: usize| {
        let mut sc = vec![0f32; gpr];
        for r in start..end {
            v.scales_into(r, gpr, &mut sc);
            for bi in 0..b {
                let x = &xs_all[bi * cols..(bi + 1) * cols];
                // SAFETY: disjoint row ranges per worker.
                unsafe {
                    *out_addr.at(bi * rows + r) = if affine {
                        q2tp_affine_row_exact(v.nib, r, gpr, x, &sc)
                    } else {
                        q2tp_row_exact(v.nib, r, gpr, x, &sc)
                    }
                };
            }
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// Which q4tp batch kernel to run: 1 = the previous one, 2 = the tuned
/// one, 0 = decide from the CPU. An atomic rather than a `OnceLock` so a
/// benchmark can alternate the two inside one process, where the machine's
/// mood — a shared box drifts ±25% between runs — is the same for both.
/// What the two mean is per-architecture: on x86 the blocked AVX-512 path
/// against the per-column one, on ARM the two-row tile against the same.
#[allow(dead_code)]
static Q4TP_ALT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests that store `Q4TP_ALT` hold this, so one test's kernel pick does
/// not leak into another's bit-exact comparison running in parallel.
#[cfg(test)]
static Q4TP_ALT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Blocking pays on x86 only with 512-bit VNNI. With AVX2 alone, four
/// columns sharing an unpack still measured slower than the per-column
/// path (23.2 ms against 19.4 on a 48-thread EPYC), because that path
/// already dequantizes the row once — so the blocked kernel bought a
/// second unpack-free pass at the price of half the vector width.
#[cfg(target_arch = "x86_64")]
fn q4tp_blocked_x86() -> bool {
    match Q4TP_ALT.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        // A forced ON still asks the CPU. The switch exists so a bench can
        // pick a kernel, not so it can promise instructions the machine
        // does not have — CI caught that as a SIGILL on a runner without
        // AVX-512, where the parity test had turned the path on by hand.
        2 => avx512vnni_enabled(),
        // Deliberately not cached back into the switch: both gates below
        // hold their own `OnceLock`, and latching their answer here would
        // make a test's override outlive the test that set it.
        _ => blocked_enabled() && avx512vnni_enabled(),
    }
}

/// Two weight rows against eight columns. The activation load is the
/// same for both rows, so it is paid once for twice the arithmetic, and
/// sixteen accumulator chains run where eight did — which is what a kernel
/// retiring 0.29 instructions a cycle is short of. Register pressure is
/// the limit: sixteen `zmm` accumulators, two weight tiles, one
/// activation, of thirty-two.
///
/// Four rows by four columns spends the same sixteen accumulators the
/// other way and measured worse — 1488 GFLOP/s against 1644 — so the
/// unpack, which four rows pay twice as often, costs more than the extra
/// sharing of one activation load buys.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_q4tp_2x8_avx512(
    nib: &[u8],
    r0: usize,
    gpr: usize,
    xs: [&[i8]; 8],
    sc0: &[f32],
    sc1: &[f32],
) -> [[f32; 8]; 2] {
    // SAFETY: as dot_q4tp_row_1x8_avx512, two adjacent rows at once; the
    // caller guarantees r0 + 1 < rows and the ISA.
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm256_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let zero = _mm512_setzero_si512();
        let mut v0 = [_mm512_setzero_ps(); 8];
        let mut v1 = [_mm512_setzero_ps(); 8];
        let pairs = gpr / 2;
        let unpack = |r: usize, gi: usize| -> (__m512i, __mmask64) {
            let t = nib.as_ptr().add((r * gpr + gi) * Q4TP_NIB);
            let bb = _mm256_loadu_si256(t as *const __m256i);
            let lo = _mm256_and_si256(bb, lomask);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(bb), lomask);
            let ul = _mm256_sub_epi8(_mm256_unpacklo_epi8(lo, hi), eight);
            let uh = _mm256_sub_epi8(_mm256_unpackhi_epi8(lo, hi), eight);
            let cat = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ul), uh);
            let w = _mm512_shuffle_i64x2::<0b11_01_10_00>(cat, cat);
            (_mm512_abs_epi8(w), _mm512_movepi8_mask(w))
        };
        for gp in 0..pairs {
            let gi = gp * 2;
            let (wa0, neg0) = unpack(r0, gi);
            let (wa1, neg1) = unpack(r0 + 1, gi);
            let off = gi * GROUP_SIZE;
            let sv = |sc: &[f32]| {
                _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(*sc.get_unchecked(gi))),
                    _mm256_set1_ps(*sc.get_unchecked(gi + 1)),
                )
            };
            let s0 = sv(sc0);
            let s1 = sv(sc1);
            for k in 0..8 {
                let xv = _mm512_loadu_si512(xs[k].as_ptr().add(off) as *const __m512i);
                let d0 = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
                    zero,
                    wa0,
                    _mm512_mask_sub_epi8(xv, neg0, zero, xv),
                ));
                let d1 = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
                    zero,
                    wa1,
                    _mm512_mask_sub_epi8(xv, neg1, zero, xv),
                ));
                v0[k] = _mm512_fmadd_ps(d0, s0, v0[k]);
                v1[k] = _mm512_fmadd_ps(d1, s1, v1[k]);
            }
        }
        let mut acc = [[0f32; 8]; 2];
        for k in 0..8 {
            acc[0][k] = _mm512_reduce_add_ps(v0[k]);
            acc[1][k] = _mm512_reduce_add_ps(v1[k]);
        }
        if gpr % 2 == 1 {
            let off = (gpr - 1) * GROUP_SIZE;
            for j in off..off + GROUP_SIZE {
                let (w0, sa) = q4tp_outlier(nib, r0, gpr, j, sc0);
                let (w1, sb) = q4tp_outlier(nib, r0 + 1, gpr, j, sc1);
                for k in 0..8 {
                    let x = *xs[k].get_unchecked(j) as f32;
                    acc[0][k] += w0 * sa * x;
                    acc[1][k] += w1 * sb * x;
                }
            }
        }
        acc
    }
}

/// The same, eight columns at a time. One unpack then feeds twice as many
/// activation streams, so a wide batch reads the weight tile half as
/// often; the price is eight accumulators live at once. Measured 9.0 ->
/// 8.3 ms at 9216x2304, b=296 on a 48-thread EPYC 9B45.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_q4tp_row_1x8_avx512(
    nib: &[u8],
    r: usize,
    gpr: usize,
    xs: [&[i8]; 8],
    scales: &[f32],
) -> [f32; 8] {
    // SAFETY: as dot_q4tp_row_1x4_avx2; caller guarantees the ISA.
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm256_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let zero = _mm512_setzero_si512();
        let (mut v0, mut v1, mut v2, mut v3) = (
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
        );
        let (mut v4, mut v5, mut v6, mut v7) = (
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
        );
        let pairs = gpr / 2;
        for gp in 0..pairs {
            let gi = gp * 2;
            let t = nib.as_ptr().add((r * gpr + gi) * Q4TP_NIB);
            let bb = _mm256_loadu_si256(t as *const __m256i);
            let lo = _mm256_and_si256(bb, lomask);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(bb), lomask);
            // `unpack` works per 128-bit lane, so the halves come out as
            // [A.lo, B.lo] and [A.hi, B.hi]; the shuffle reorders the four
            // 128-bit lanes into the weights' natural order, which is what
            // the straight activation load expects.
            let ul = _mm256_sub_epi8(_mm256_unpacklo_epi8(lo, hi), eight);
            let uh = _mm256_sub_epi8(_mm256_unpackhi_epi8(lo, hi), eight);
            let cat = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ul), uh);
            let w = _mm512_shuffle_i64x2::<0b11_01_10_00>(cat, cat);
            let wabs = _mm512_abs_epi8(w);
            let neg = _mm512_movepi8_mask(w);
            let off = gi * GROUP_SIZE;
            let sv = _mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(_mm256_set1_ps(*scales.get_unchecked(gi))),
                _mm256_set1_ps(*scales.get_unchecked(gi + 1)),
            );
            let dot = |x: &[i8]| -> __m512 {
                let xv = _mm512_loadu_si512(x.as_ptr().add(off) as *const __m512i);
                let sx = _mm512_mask_sub_epi8(xv, neg, zero, xv);
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, wabs, sx))
            };
            v0 = _mm512_fmadd_ps(dot(xs[0]), sv, v0);
            v1 = _mm512_fmadd_ps(dot(xs[1]), sv, v1);
            v2 = _mm512_fmadd_ps(dot(xs[2]), sv, v2);
            v3 = _mm512_fmadd_ps(dot(xs[3]), sv, v3);
            v4 = _mm512_fmadd_ps(dot(xs[4]), sv, v4);
            v5 = _mm512_fmadd_ps(dot(xs[5]), sv, v5);
            v6 = _mm512_fmadd_ps(dot(xs[6]), sv, v6);
            v7 = _mm512_fmadd_ps(dot(xs[7]), sv, v7);
        }
        let mut acc = [
            _mm512_reduce_add_ps(v0),
            _mm512_reduce_add_ps(v1),
            _mm512_reduce_add_ps(v2),
            _mm512_reduce_add_ps(v3),
            _mm512_reduce_add_ps(v4),
            _mm512_reduce_add_ps(v5),
            _mm512_reduce_add_ps(v6),
            _mm512_reduce_add_ps(v7),
        ];
        // An odd group count leaves one group over; the narrow kernel
        // finishes it rather than the tail being a special case here.
        if gpr % 2 == 1 {
            let off = (gpr - 1) * GROUP_SIZE;
            for j in off..off + GROUP_SIZE {
                let (w, s) = q4tp_outlier(nib, r, gpr, j, scales);
                let ws = w * s;
                for k in 0..8 {
                    acc[k] += ws * *xs[k].get_unchecked(j) as f32;
                }
            }
        }
        acc
    }
}

/// The same four columns, 512 bits wide. Two groups (64 weights) ride one
/// unpack and one `vpdpbusd`, where AVX2 needs two unpacks and four
/// `maddubs`/`madd` pairs — about 2.3x fewer instructions for the same
/// arithmetic. The two groups carry different scales, so the fma takes a
/// vector whose halves hold each group's scale rather than a broadcast.
///
/// There is no 512-bit `vpsignb`, so the activation's sign is applied by
/// negating under a mask taken from the weight's sign bits. That mask is
/// per-tile, so it is hoisted out of the column loop and the per-column
/// cost stays exactly one instruction, as with `sign_epi8`. Weights of
/// zero are not zeroed by the mask trick and do not need to be: their
/// magnitude is zero, so the product is.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_q4tp_row_1x4_avx512(
    nib: &[u8],
    r: usize,
    gpr: usize,
    xs: [&[i8]; 4],
    scales: &[f32],
) -> [f32; 4] {
    // SAFETY: as dot_q4tp_row_1x4_avx2; caller guarantees the ISA.
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm256_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let zero = _mm512_setzero_si512();
        let (mut v0, mut v1, mut v2, mut v3) = (
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
        );
        let pairs = gpr / 2;
        for gp in 0..pairs {
            let gi = gp * 2;
            let t = nib.as_ptr().add((r * gpr + gi) * Q4TP_NIB);
            let bb = _mm256_loadu_si256(t as *const __m256i);
            let lo = _mm256_and_si256(bb, lomask);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(bb), lomask);
            // `unpack` works per 128-bit lane, so the halves come out as
            // [A.lo, B.lo] and [A.hi, B.hi]; the shuffle reorders the four
            // 128-bit lanes into the weights' natural order, which is what
            // the straight activation load expects.
            let ul = _mm256_sub_epi8(_mm256_unpacklo_epi8(lo, hi), eight);
            let uh = _mm256_sub_epi8(_mm256_unpackhi_epi8(lo, hi), eight);
            let cat = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ul), uh);
            let w = _mm512_shuffle_i64x2::<0b11_01_10_00>(cat, cat);
            let wabs = _mm512_abs_epi8(w);
            let neg = _mm512_movepi8_mask(w);
            let off = gi * GROUP_SIZE;
            let sv = _mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(_mm256_set1_ps(*scales.get_unchecked(gi))),
                _mm256_set1_ps(*scales.get_unchecked(gi + 1)),
            );
            let dot = |x: &[i8]| -> __m512 {
                let xv = _mm512_loadu_si512(x.as_ptr().add(off) as *const __m512i);
                let sx = _mm512_mask_sub_epi8(xv, neg, zero, xv);
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, wabs, sx))
            };
            v0 = _mm512_fmadd_ps(dot(xs[0]), sv, v0);
            v1 = _mm512_fmadd_ps(dot(xs[1]), sv, v1);
            v2 = _mm512_fmadd_ps(dot(xs[2]), sv, v2);
            v3 = _mm512_fmadd_ps(dot(xs[3]), sv, v3);
        }
        let mut acc = [
            _mm512_reduce_add_ps(v0),
            _mm512_reduce_add_ps(v1),
            _mm512_reduce_add_ps(v2),
            _mm512_reduce_add_ps(v3),
        ];
        // An odd group count leaves one group over; the narrow kernel
        // finishes it rather than the tail being a special case here.
        if gpr % 2 == 1 {
            let off = (gpr - 1) * GROUP_SIZE;
            for j in off..off + GROUP_SIZE {
                let (w, s) = q4tp_outlier(nib, r, gpr, j, scales);
                let ws = w * s;
                for k in 0..4 {
                    acc[k] += ws * *xs[k].get_unchecked(j) as f32;
                }
            }
        }
        acc
    }
}

/// Four groups (32 bytes each, the even places before the odd ones) as eight
/// vectors that hold four bytes of every group: summed over the eight, an
/// SDOT leaves one group's dot in each lane.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn groups_across(g: [[core::arch::aarch64::int8x16_t; 2]; 4]) -> [core::arch::aarch64::int8x16_t; 8] {
    use core::arch::aarch64::*;
    let mut out = [vdupq_n_s8(0); 8];
    for half in 0..2 {
        let w = g.map(|g| vreinterpretq_s32_s8(g[half]));
        let (a, b) = (vtrnq_s32(w[0], w[1]), vtrnq_s32(w[2], w[3]));
        let low = |x, y| vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(x), vreinterpretq_s64_s32(y)));
        let high = |x, y| vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(x), vreinterpretq_s64_s32(y)));
        let o = 4 * half;
        (out[o], out[o + 1], out[o + 2], out[o + 3]) = (low(a.0, b.0), low(a.1, b.1), high(a.0, b.0), high(a.1, b.1));
    }
    out
}

/// Bytes of one open q4tp row, and of one column beside it: whole fours of groups.
#[cfg(target_arch = "aarch64")]
fn q4tp_open_len(gpr: usize) -> usize {
    gpr.next_multiple_of(4) * GROUP_SIZE
}

/// Row `r` of a q4tp matrix as i8 in [`groups_across`] order, zeros after the last group.
#[cfg(target_arch = "aarch64")]
fn q4tp_open_row(nib: &[u8], r: usize, gpr: usize, out: &mut [i8]) {
    use core::arch::aarch64::*;
    let row = &nib[r * gpr * Q4TP_NIB..(r + 1) * gpr * Q4TP_NIB];
    for (tiles, out) in row.chunks(4 * Q4TP_NIB).zip(out.chunks_exact_mut(4 * GROUP_SIZE)) {
        // SAFETY: whole tiles in, four groups out.
        unsafe {
            let (lomask, eight) = (vdupq_n_u8(0x0F), vdupq_n_s8(8));
            let mut g = [[vdupq_n_s8(0); 2]; 4];
            for (g, t) in g.iter_mut().zip(tiles.chunks_exact(Q4TP_NIB)) {
                let b = vld1q_u8(t.as_ptr());
                let part = |x| vsubq_s8(vreinterpretq_s8_u8(x), eight);
                *g = [part(vandq_u8(b, lomask)), part(vshrq_n_u8::<4>(b))];
            }
            for (i, v) in groups_across(g).into_iter().enumerate() {
                vst1q_s8(out.as_mut_ptr().add(16 * i), v);
            }
        }
    }
}

/// Four columns in [`groups_across`] order, a vector of each in turn.
#[cfg(target_arch = "aarch64")]
fn q4tp_open_columns(acts: &[SplitAct], gpr: usize, out: &mut [i8]) {
    use core::arch::aarch64::*;
    for (c, a) in acts.iter().enumerate() {
        let groups = a.planes[..gpr * GROUP_SIZE].chunks(4 * GROUP_SIZE);
        for (x, out) in groups.zip(out.chunks_exact_mut(4 * 4 * GROUP_SIZE)) {
            // SAFETY: whole groups in, a quarter of sixteen out.
            unsafe {
                let mut g = [[vdupq_n_s8(0); 2]; 4];
                for (g, x) in g.iter_mut().zip(x.chunks_exact(GROUP_SIZE)) {
                    *g = [vld1q_s8(x.as_ptr()), vld1q_s8(x.as_ptr().add(16))];
                }
                for (i, v) in groups_across(g).into_iter().enumerate() {
                    vst1q_s8(out.as_mut_ptr().add(16 * (4 * i + c)), v);
                }
            }
        }
    }
}

/// Two open q4tp rows against four open columns: eight SDOTs of a cell run
/// into one vector that then holds four groups' dots, so the conversion and
/// the fma, half of the work when each group had its own, come once in four.
/// A cell is [`dot_q4tp_row_sdot`]'s bit for bit.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4tp_2x4_sdot(w: [&[i8]; 2], x: &[i8], s: [&[f32]; 2]) -> [[f32; 4]; 2] {
    let fours = s[0].len() / 4;
    assert!(s[1].len() == s[0].len() && w.iter().all(|w| w.len() >= fours * 128) && x.len() >= fours * 512);
    // SAFETY: the lengths asserted above.
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let z = vdupq_n_f32(0.0);
        // Named, not an array: an indexed one does not stay in registers.
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
        for f in 0..fours {
            let (mut p, mut q, mut xs) = (w[0].as_ptr().add(f * 128), w[1].as_ptr().add(f * 128), x.as_ptr().add(f * 512));
            let i = vdupq_n_s32(0);
            let (mut d0, mut d1, mut d2, mut d3) = (i, i, i, i);
            let (mut e0, mut e1, mut e2, mut e3) = (i, i, i, i);
            macro_rules! step {
                () => {
                    asm!(
                        "ldr {p0:q}, [{p}], #16",
                        "ldr {q0:q}, [{q}], #16",
                        "ldp {x0:q}, {x1:q}, [{x}], #32",
                        "ldp {x2:q}, {x3:q}, [{x}], #32",
                        "sdot {d0:v}.4s, {p0:v}.16b, {x0:v}.16b",
                        "sdot {e0:v}.4s, {q0:v}.16b, {x0:v}.16b",
                        "sdot {d1:v}.4s, {p0:v}.16b, {x1:v}.16b",
                        "sdot {e1:v}.4s, {q0:v}.16b, {x1:v}.16b",
                        "sdot {d2:v}.4s, {p0:v}.16b, {x2:v}.16b",
                        "sdot {e2:v}.4s, {q0:v}.16b, {x2:v}.16b",
                        "sdot {d3:v}.4s, {p0:v}.16b, {x3:v}.16b",
                        "sdot {e3:v}.4s, {q0:v}.16b, {x3:v}.16b",
                        p = inout(reg) p, q = inout(reg) q, x = inout(reg) xs,
                        d0 = inout(vreg) d0, d1 = inout(vreg) d1, d2 = inout(vreg) d2, d3 = inout(vreg) d3,
                        e0 = inout(vreg) e0, e1 = inout(vreg) e1, e2 = inout(vreg) e2, e3 = inout(vreg) e3,
                        p0 = out(vreg) _, q0 = out(vreg) _,
                        x0 = out(vreg) _, x1 = out(vreg) _, x2 = out(vreg) _, x3 = out(vreg) _,
                        options(pure, readonly, nostack),
                    )
                };
            }
            step!();
            step!();
            step!();
            step!();
            step!();
            step!();
            step!();
            step!();
            let _ = (p, q, xs);
            let (s0, s1) = (vld1q_f32(s[0].as_ptr().add(4 * f)), vld1q_f32(s[1].as_ptr().add(4 * f)));
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(d0), s0);
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(d1), s0);
            a2 = vfmaq_f32(a2, vcvtq_f32_s32(d2), s0);
            a3 = vfmaq_f32(a3, vcvtq_f32_s32(d3), s0);
            b0 = vfmaq_f32(b0, vcvtq_f32_s32(e0), s1);
            b1 = vfmaq_f32(b1, vcvtq_f32_s32(e1), s1);
            b2 = vfmaq_f32(b2, vcvtq_f32_s32(e2), s1);
            b3 = vfmaq_f32(b3, vcvtq_f32_s32(e3), s1);
        }
        [
            [vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2), vaddvq_f32(a3)],
            [vaddvq_f32(b0), vaddvq_f32(b1), vaddvq_f32(b2), vaddvq_f32(b3)],
        ]
    }
}

fn cuda_mm_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_CUDA_MM_VERIFY").as_deref() == Ok("1"))
}

/// Fused q4tp matmat — the same three arms `q4t_matmat` has. Shipping only
/// the scalar one made Nanbeige-3B decode at 1.2 tok/s against q4t's 5.9:
/// the format was fine, the missing arms were the whole regression.
///
/// Under `row_exact()` every cell is summed in `q4tp_matvec`'s order on
/// every architecture; the mode is read once, so one call never mixes
/// the two contracts when a concurrent scope opens or closes mid-call.
/// Copy rows `row0..` of a q4tp matrix into the NPU module's tiled layout
/// (`npu.rs`): the codes byte for byte, each group's scale as a Q15 ratio of
/// the row's largest. `buf` is `ceil((rows - row0)/32) * gpr * npu::REC` bytes.
#[cfg(target_os = "android")]
fn npu_fill_q4tp(bytes: &[u8], rows: usize, cols: usize, buf: &mut [u8], row0: usize) -> Option<crate::npu::Tiled> {
    const REC: usize = crate::npu::REC;
    let gpr = cols / GROUP_SIZE;
    let tiles = (rows - row0).div_ceil(32);
    if buf.len() != tiles * gpr * REC {
        return None;
    }
    buf.fill(0);
    let v = Q4tpView::new(bytes, rows, cols);
    let mut scales = vec![0f32; gpr];
    let mut row_max = vec![0f32; rows - row0];
    for r in row0..rows {
        v.scales_into(r, gpr, &mut scales);
        let mx = scales.iter().fold(0f32, |a, &s| a.max(s.abs()));
        row_max[r - row0] = mx;
        let inv = if mx > 0.0 { 32767.0 / mx } else { 0.0 };
        let (t, lane) = ((r - row0) / 32, (r - row0) % 32);
        for g in 0..gpr {
            let rec = &mut buf[(t * gpr + g) * REC..(t * gpr + g + 1) * REC];
            let src = &v.nib[(r * gpr + g) * Q4TP_NIB..(r * gpr + g + 1) * Q4TP_NIB];
            for j in 0..4 {
                rec[j * 128 + lane * 4..j * 128 + lane * 4 + 4].copy_from_slice(&src[4 * j..4 * j + 4]);
            }
            let q = ((scales[g] * inv).round() as i32).clamp(-32767, 32767);
            rec[512 + lane * 4..512 + lane * 4 + 4].copy_from_slice(&(q << 16).to_le_bytes());
        }
    }
    // A group's integer sum is below 2^15; `gpr` of them, shifted, must stay inside an i32.
    let shift = (15u32.saturating_sub(gpr.next_power_of_two().trailing_zeros())).min(8);
    Some(crate::npu::Tiled { tiles, gpr, shift, row_max })
}

#[cfg(target_os = "android")]
fn npu_lane_q4tp(mode: crate::npu::Mode, bytes: &[u8], rows: usize, cols: usize) -> Option<std::sync::Arc<crate::npu::Lane>> {
    crate::npu::lane_for(mode, bytes.as_ptr() as usize, rows, cols, &|buf, row0| {
        npu_fill_q4tp(bytes, rows, cols, buf, row0)
    })
}

/// The NPU split of a prompt chunk's q4tp `matmat`: rows `row0..` for all
/// `b` vectors on the DSP while the CPU kernel computes rows `..row0`.
/// `false`: no lane for this matrix — the caller runs the CPU kernel.
#[cfg(target_os = "android")]
#[allow(clippy::too_many_arguments)]
fn npu_q4tp_matmat(bytes: &[u8], xs_all: &[f32], b: usize, rows: usize, cols: usize, out: &mut [f32], pool: Option<&Pool>) -> bool {
    use crate::npu::Mode::Batch;
    if b < 4 || !a8w8_enabled() || row_exact() {
        return false;
    }
    let Some(lane) = npu_lane_q4tp(Batch, bytes, rows, cols) else {
        return false;
    };
    let t0 = std::time::Instant::now();
    // Nanoseconds per vector per million weights: the trial's matrices differ in shape.
    let per_vec = |t0: std::time::Instant| (t0.elapsed().as_nanos() as u64) * 1_000_000 / (b * rows * cols) as u64;
    let timed = match crate::npu::arm(Batch) {
        crate::npu::Arm::Cpu => {
            q4tp_matmat_with(bytes, xs_all, b, rows, cols, out, pool, false);
            crate::npu::trial_sample(Batch, false, per_vec(t0));
            return true;
        }
        crate::npu::Arm::Npu { timed } => timed,
    };
    // The same per-vector int8 split the CPU kernel makes (it makes it
    // again inside): integers to the DSP, outliers added here in float.
    let acts = split_acts_pooled(xs_all, b, cols, pool);
    let mut xq = vec![0i8; b * cols];
    for (dst, a) in xq.chunks_exact_mut(cols).zip(&acts) {
        dst.copy_from_slice(&a.xq);
    }
    let pending = crate::npu::start_batch(&lane, b, &xq);
    let row0 = lane.row0;
    ROW_LIMIT.with(|c| c.set(row0));
    q4tp_matmat_with(bytes, xs_all, b, rows, cols, out, pool, false);
    ROW_LIMIT.with(|c| c.set(usize::MAX));
    match pending.and_then(|p| p.finish()) {
        Some(y) => {
            let n = lane.tiles * 32;
            for (bi, a) in acts.iter().enumerate() {
                let k = a.sx * lane.unit();
                let yb = &y[bi * n..(bi + 1) * n];
                let ob = &mut out[bi * rows..(bi + 1) * rows];
                for r in row0..rows {
                    let i = r - row0;
                    let mut v = yb[i] as f32 * lane.row_max[i] * k;
                    for &(j, xv) in &a.outliers {
                        let (w, s) = lane.weight(i, j);
                        v += w * s * xv;
                    }
                    ob[r] = v;
                }
            }
            if timed {
                crate::npu::trial_sample(Batch, true, per_vec(t0));
            }
        }
        None => q4tp_matmat_with(bytes, xs_all, b, rows, cols, out, pool, false),
    }
    true
}

fn q4tp_matmat(
    bytes: &[u8],
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    #[cfg(target_os = "android")]
    if npu_q4tp_matmat(bytes, xs_all, b, rows, cols, out, pool) {
        return;
    }
    q4tp_matmat_with(bytes, xs_all, b, rows, cols, out, pool, row_exact())
}

/// `q4tp_matmat` with the row-exact mode passed in rather than read from
/// the shared counter: `exact` = each cell equals its token's matvec bit
/// for bit, otherwise the fast blocked / AMX arms are free to reorder.
#[allow(clippy::too_many_arguments)]
fn q4tp_matmat_with(
    bytes: &[u8],
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
    exact: bool,
) {
    debug_assert_eq!(out.len(), b * rows);
    let gpr = cols / GROUP_SIZE;
    let v = Q4tpView::new(bytes, rows, cols);

    // Wide batches ride the AMX through a dequant-tile sgemm, as in q4t.
    // An f32 GEMM over dequantized weights is not the matvec's int8 sum,
    // so a row-exact batch never takes it.
    #[cfg(target_os = "macos")]
    if !exact && accel_pays(b, rows, cols) {
        dequant_matmat_accel(
            &|r, dst| {
                let mut sc = [0f32; 32];
                let mut scv;
                let s: &[f32] = if gpr <= 32 {
                    v.scales_into(r, gpr, &mut sc);
                    &sc[..gpr]
                } else {
                    scv = vec![0f32; gpr];
                    v.scales_into(r, gpr, &mut scv);
                    &scv
                };
                for gi in 0..gpr {
                    let tile = &v.nib[(r * gpr + gi) * Q4TP_NIB..(r * gpr + gi + 1) * Q4TP_NIB];
                    for (k, &bb) in tile.iter().enumerate() {
                        dst[gi * GROUP_SIZE + k * 2] = ((bb & 0x0F) as f32 - 8.0) * s[gi];
                        dst[gi * GROUP_SIZE + k * 2 + 1] =
                            (((bb >> 4) & 0x0F) as f32 - 8.0) * s[gi];
                    }
                }
            },
            xs_all,
            b,
            rows,
            cols,
            out,
            pool,
        );
        return;
    }

    let out_addr = SendMut(out.as_mut_ptr());
    if a8w8_enabled() {
        let acts = split_acts_pooled(xs_all, b, cols, pool);
        let acts = &acts;
        // ARM stays blocked under `exact` too: a tile's cells are the
        // matvec's bit for bit. The columns are laid out for it once.
        #[cfg(target_arch = "aarch64")]
        let blocked_ok = sdot_enabled()
            && blocked_enabled()
            && Q4TP_ALT.load(std::sync::atomic::Ordering::Relaxed) != 1;
        // x86 gets the same blocking: one tile unpack spent on four
        // columns. Without it every column re-decoded the row, which is
        // why a 48-core EPYC measured a sixth of an M4's per-core rate.
        // The gate is `avx2_enabled`, as in q4t — `sdot_enabled` answers
        // for ARM's dotprod and is hard-wired false everywhere else, so
        // asking it here left the whole blocked path unreachable on x86.
        #[cfg(target_arch = "x86_64")]
        let blocked_ok = q4tp_blocked_x86() && !exact;
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let blocked_ok = {
            let _ = exact;
            false
        };
        // Columns are swept in panels that fit L2. Without this a
        // row-pair walks every activation in the batch — 4.8 MB at
        // 512x512 — and does it again for the next pair, so the whole
        // batch streams out of the shared cache once per row. Measured
        // 800 GB/s of it, flat across batch sizes, which is the signature
        // of a loop bound by traffic rather than by arithmetic. A panel of
        // 256 columns is 590 KB beside 221 KB of this worker's weights:
        // both stay resident and the batch crosses L3 once instead of
        // once per row.
        let panel_cols = q4tp_panel_cols(cols).next_multiple_of(4);
        #[cfg(target_arch = "aarch64")]
        let (four, mut open) = (4 * q4tp_open_len(gpr), vec![0i8; if blocked_ok { b / 4 * 4 * q4tp_open_len(gpr) } else { 0 }]);
        #[cfg(target_arch = "aarch64")]
        if blocked_ok {
            let to = crate::pool::SendMutT::new(open.as_mut_ptr());
            let lay = |s: usize, e: usize| {
                for c in s..e {
                    // SAFETY: a worker's own fours of columns.
                    let out = unsafe { std::slice::from_raw_parts_mut(to.at(c * four), four) };
                    q4tp_open_columns(&acts[4 * c..4 * c + 4], gpr, out);
                }
            };
            match pool {
                Some(p) if b >= 64 => p.run_rows(b / 4, &lay),
                _ => lay(0, b / 4),
            }
        }
        #[cfg(target_arch = "aarch64")]
        let open = &open;
        let run = |start: usize, end: usize| {
            for abase in (0..acts.len()).step_by(panel_cols) {
                let alen = (acts.len() - abase).min(panel_cols);
                let mut sc = vec![0f32; gpr];
                #[cfg(target_arch = "x86_64")]
                let mut r_lo = start;
                #[cfg(target_arch = "x86_64")]
                if blocked_ok && alen >= 8 {
                    let mut sc1 = vec![0f32; gpr];
                    while r_lo + 2 <= end {
                        v.scales_into(r_lo, gpr, &mut sc);
                        v.scales_into(r_lo + 1, gpr, &mut sc1);
                        let mut bi = 0usize;
                        while bi + 8 <= alen {
                            let xs = [
                                acts[abase + bi].xq.as_slice(),
                                acts[abase + bi + 1].xq.as_slice(),
                                acts[abase + bi + 2].xq.as_slice(),
                                acts[abase + bi + 3].xq.as_slice(),
                                acts[abase + bi + 4].xq.as_slice(),
                                acts[abase + bi + 5].xq.as_slice(),
                                acts[abase + bi + 6].xq.as_slice(),
                                acts[abase + bi + 7].xq.as_slice(),
                            ];
                            let d = unsafe { dot_q4tp_2x8_avx512(v.nib, r_lo, gpr, xs, &sc, &sc1) };
                            for (row, dr, scr) in [(r_lo, &d[0], &sc), (r_lo + 1, &d[1], &sc1)] {
                                for k in 0..8 {
                                    let act = &acts[abase + bi + k];
                                    let mut acc = dr[k] * act.sx;
                                    for &(j, xv) in &act.outliers {
                                        let (w, s) = q4tp_outlier(v.nib, row, gpr, j, scr);
                                        acc += w * s * xv;
                                    }
                                    // SAFETY: disjoint (bi, r) cells per worker.
                                    unsafe { *out_addr.at((abase + bi + k) * rows + row) = acc };
                                }
                            }
                            bi += 8;
                        }
                        // Columns past the last group of eight, both rows —
                        // the same single-row kernel the tail below uses.
                        for row in [r_lo, r_lo + 1] {
                            let scr: &[f32] = if row == r_lo { &sc } else { &sc1 };
                            for b2 in bi..alen {
                                let act = &acts[abase + b2];
                                let xs4 = [
                                    act.xq.as_slice(),
                                    act.xq.as_slice(),
                                    act.xq.as_slice(),
                                    act.xq.as_slice(),
                                ];
                                let d =
                                    unsafe { dot_q4tp_row_1x4_avx512(v.nib, row, gpr, xs4, scr) };
                                let mut acc = d[0] * act.sx;
                                for &(j, xv) in &act.outliers {
                                    let (w, s) = q4tp_outlier(v.nib, row, gpr, j, scr);
                                    acc += w * s * xv;
                                }
                                // SAFETY: disjoint (bi, r) cells per worker.
                                unsafe { *out_addr.at((abase + b2) * rows + row) = acc };
                            }
                        }
                        r_lo += 2;
                    }
                }
                // AVX2 without VNNI, a batch that need not be row-exact:
                // two rows against four columns with FMA
                // (`q4tp_matmat_2rows_fma`); an odd last row falls to the
                // vertical cell below.
                #[cfg(target_arch = "x86_64")]
                if !blocked_ok
                    && !exact
                    && alen >= 4
                    && q4tp_fma_x86()
                    && acts[abase..abase + alen].iter().all(|a| a.xg8.len() == gpr)
                {
                    let mut sc1 = vec![0f32; gpr];
                    while r_lo + 2 <= end {
                        v.scales_into(r_lo, gpr, &mut sc);
                        v.scales_into(r_lo + 1, gpr, &mut sc1);
                        // SAFETY: AVX2+FMA checked; cells disjoint per
                        // (worker, bi, r).
                        unsafe {
                            q4tp_matmat_2rows_fma::<4>(
                                &v,
                                r_lo,
                                gpr,
                                &acts[abase..abase + alen],
                                &sc,
                                &sc1,
                                abase,
                                rows,
                                out_addr,
                            )
                        };
                        r_lo += 2;
                    }
                }
                // ARM: two rows opened once for the whole panel; columns past
                // the last four take the row dot, and an odd last row goes
                // through the tile twice.
                #[cfg(target_arch = "aarch64")]
                let mut r_lo = start;
                #[cfg(target_arch = "aarch64")]
                if blocked_ok && alen >= 4 {
                    let wide = gpr.next_multiple_of(4);
                    let mut scs = [vec![0f32; wide], vec![0f32; wide]];
                    let mut rows2 = [vec![0i8; q4tp_open_len(gpr)], vec![0i8; q4tp_open_len(gpr)]];
                    while r_lo < end {
                        let rs = [r_lo, (r_lo + 1).min(end - 1)];
                        for i in 0..2 {
                            v.scales_into(rs[i], gpr, &mut scs[i]);
                            q4tp_open_row(v.nib, rs[i], gpr, &mut rows2[i]);
                        }
                        let mut bi = 0usize;
                        while bi + 4 <= alen {
                            let a = &acts[abase + bi..abase + bi + 4];
                            let x = &open[(abase + bi) / 4 * four..][..four];
                            // SAFETY: dotprod is `blocked_ok`.
                            let d = unsafe { dot_q4tp_2x4_sdot([&rows2[0], &rows2[1]], x, [&scs[0], &scs[1]]) };
                            for i in 0..2 {
                                for (k, act) in a.iter().enumerate() {
                                    let mut acc = d[i][k] * act.sx;
                                    for &(j, xv) in &act.outliers {
                                        let (w, s) = q4tp_outlier(v.nib, rs[i], gpr, j, &scs[i]);
                                        acc += w * s * xv;
                                    }
                                    // SAFETY: disjoint (bi, r) cells per worker.
                                    unsafe { *out_addr.at((abase + bi + k) * rows + rs[i]) = acc };
                                }
                            }
                            bi += 4;
                        }
                        for i in 0..2 {
                            for b2 in bi..alen {
                                let act = &acts[abase + b2];
                                let mut acc = dot_q4tp_row_i8(v.nib, rs[i], gpr, act, &scs[i]) * act.sx;
                                for &(j, xv) in &act.outliers {
                                    let (w, s) = q4tp_outlier(v.nib, rs[i], gpr, j, &scs[i]);
                                    acc += w * s * xv;
                                }
                                // SAFETY: disjoint (bi, r) cells per worker.
                                unsafe { *out_addr.at((abase + b2) * rows + rs[i]) = acc };
                            }
                        }
                        r_lo = rs[1] + 1;
                    }
                }
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                let row_start = r_lo;
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let row_start = start;
                for r in row_start..end {
                    v.scales_into(r, gpr, &mut sc);
                    let mut bi = 0usize;
                    #[cfg(target_arch = "x86_64")]
                    if blocked_ok {
                        while bi + 8 <= alen {
                            let xs = [
                                acts[abase + bi].xq.as_slice(),
                                acts[abase + bi + 1].xq.as_slice(),
                                acts[abase + bi + 2].xq.as_slice(),
                                acts[abase + bi + 3].xq.as_slice(),
                                acts[abase + bi + 4].xq.as_slice(),
                                acts[abase + bi + 5].xq.as_slice(),
                                acts[abase + bi + 6].xq.as_slice(),
                                acts[abase + bi + 7].xq.as_slice(),
                            ];
                            let d = unsafe { dot_q4tp_row_1x8_avx512(v.nib, r, gpr, xs, &sc) };
                            for k in 0..8 {
                                let act = &acts[abase + bi + k];
                                let mut acc = d[k] * act.sx;
                                for &(j, xv) in &act.outliers {
                                    let (w, s) = q4tp_outlier(v.nib, r, gpr, j, &sc);
                                    acc += w * s * xv;
                                }
                                // SAFETY: disjoint (bi, r) cells per worker.
                                unsafe { *out_addr.at((abase + bi + k) * rows + r) = acc };
                            }
                            bi += 8;
                        }
                        while bi + 4 <= alen {
                            let xs = [
                                acts[abase + bi].xq.as_slice(),
                                acts[abase + bi + 1].xq.as_slice(),
                                acts[abase + bi + 2].xq.as_slice(),
                                acts[abase + bi + 3].xq.as_slice(),
                            ];
                            let d = unsafe { dot_q4tp_row_1x4_avx512(v.nib, r, gpr, xs, &sc) };
                            for k in 0..4 {
                                let act = &acts[abase + bi + k];
                                let mut acc = d[k] * act.sx;
                                for &(j, xv) in &act.outliers {
                                    let (w, s) = q4tp_outlier(v.nib, r, gpr, j, &sc);
                                    acc += w * s * xv;
                                }
                                // SAFETY: disjoint (bi, r) cells per worker.
                                unsafe { *out_addr.at((abase + bi + k) * rows + r) = acc };
                            }
                            bi += 4;
                        }
                    }
                    let _ = blocked_ok;
                    // AVX2: the vertical column panel shares each group's
                    // unpack across four columns and keeps the row-exact
                    // cell bits (see `q4tp_matmat_row_cols_v`). Falls
                    // through to the single-column loop only when a column
                    // lacks its per-group correction.
                    #[cfg(target_arch = "x86_64")]
                    if acts[abase..abase + alen]
                        .iter()
                        .all(|a| a.xg8.len() == gpr)
                    {
                        // SAFETY: a8w8 implies AVX2; cells stay disjoint
                        // per (worker, bi, r).
                        unsafe {
                            q4tp_matmat_row_cols_v(
                                &v,
                                r,
                                gpr,
                                &acts[abase + bi..abase + alen],
                                &sc,
                                abase + bi,
                                rows,
                                out_addr,
                            )
                        };
                        bi = alen;
                    }
                    while bi < alen {
                        let act = &acts[abase + bi];
                        let mut acc = dot_q4tp_row_i8(v.nib, r, gpr, &act, &sc) * act.sx;
                        for &(j, xv) in &act.outliers {
                            let (w, s) = q4tp_outlier(v.nib, r, gpr, j, &sc);
                            acc += w * s * xv;
                        }
                        // SAFETY: disjoint (bi, r) cells per worker range.
                        unsafe { *out_addr.at((abase + bi) * rows + r) = acc };
                        bi += 1;
                    }
                }
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }

    let run = |start: usize, end: usize| {
        let mut sc = vec![0f32; gpr];
        for r in start..end {
            v.scales_into(r, gpr, &mut sc);
            for bi in 0..b {
                let x = &xs_all[bi * cols..(bi + 1) * cols];
                // SAFETY: disjoint (bi, r) cells per worker range.
                unsafe { *out_addr.at(bi * rows + r) = q4tp_row_exact(v.nib, r, gpr, x, &sc) };
            }
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// Fused q4_tiled matvec (dispatch mirrors `q4matvec`).
fn q4t_matvec(
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(out.len(), rows);
    let gpr = cols / GROUP_SIZE;
    let out_addr = SendMut(out.as_mut_ptr());
    if a8w8_enabled() {
        let act = split_act(x);
        let run = move |start: usize, end: usize| {
            for r in start..end {
                let mut acc = dot_q4t_row_i8(bytes, r, gpr, &act.xq) * act.sx;
                for &(j, xv) in &act.outliers {
                    let (w, s) = q4t_outlier(bytes, r, gpr, j);
                    acc += w * s * xv;
                }
                // SAFETY: disjoint row ranges per worker.
                unsafe { *out_addr.at(r) = acc };
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = move |start: usize, end: usize| {
        for r in start..end {
            // SAFETY: disjoint row ranges per worker.
            unsafe { *out_addr.at(r) = q4t_row_exact(bytes, r, gpr, x) };
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// Fused two-input q4_tiled matvec (weights read once per pair).
#[allow(clippy::too_many_arguments)]
fn q4t_matvec2(
    bytes: &[u8],
    x1: &[f32],
    x2: &[f32],
    rows: usize,
    cols: usize,
    o1: &mut [f32],
    o2: &mut [f32],
    pool: Option<&Pool>,
) {
    let gpr = cols / GROUP_SIZE;
    let p1 = SendMut(o1.as_mut_ptr());
    let p2 = SendMut(o2.as_mut_ptr());
    if a8w8_enabled() {
        let a1 = split_act(x1);
        let a2 = split_act(x2);
        let run = move |start: usize, end: usize| {
            for r in start..end {
                let mut v1 = dot_q4t_row_i8(bytes, r, gpr, &a1.xq) * a1.sx;
                let mut v2 = dot_q4t_row_i8(bytes, r, gpr, &a2.xq) * a2.sx;
                for &(j, xv) in &a1.outliers {
                    let (w, s) = q4t_outlier(bytes, r, gpr, j);
                    v1 += w * s * xv;
                }
                for &(j, xv) in &a2.outliers {
                    let (w, s) = q4t_outlier(bytes, r, gpr, j);
                    v2 += w * s * xv;
                }
                // SAFETY: disjoint row ranges per worker.
                unsafe {
                    *p1.at(r) = v1;
                    *p2.at(r) = v2;
                }
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = move |start: usize, end: usize| {
        for r in start..end {
            // SAFETY: disjoint row ranges per worker.
            unsafe {
                *p1.at(r) = q4t_row_exact(bytes, r, gpr, x1);
                *p2.at(r) = q4t_row_exact(bytes, r, gpr, x2);
            }
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// Batched q4_tiled matmat: each row's tiles stream once per microbatch.
#[allow(clippy::too_many_arguments)]
/// Prefill GEMM through Accelerate for group-quantized codecs: a
/// caller-supplied row dequantizer fills f32 tiles (pool-parallel) and
/// each tile rides the AMX with one sgemm — the generic sibling of
/// `qmatmat_accel` (q8). Numerics are f32-GEMM (tolerance class);
/// decode (b=1) never takes this path.
#[cfg(target_os = "macos")]
fn dequant_matmat_accel(
    dequant_row: &(dyn Fn(usize, &mut [f32]) + Sync),
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    const TR: usize = 2048;
    thread_local! {
        static WTILE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    WTILE.with(|wt| {
        let mut wtile = wt.borrow_mut();
        wtile.resize(TR * cols, 0.0);
        let mut r0 = 0usize;
        while r0 < rows {
            let tr = TR.min(rows - r0);
            let wt_addr = SendMut(wtile.as_mut_ptr());
            let run = |start: usize, end: usize| {
                for r in start..end {
                    // SAFETY: workers cover disjoint r ranges.
                    let dst = unsafe { std::slice::from_raw_parts_mut(wt_addr.at(r * cols), cols) };
                    dequant_row(r0 + r, dst);
                }
            };
            dispatch_rows(pool, tr, &run);
            unsafe {
                accel_blas::cblas_sgemm(
                    101, // RowMajor
                    111, // NoTrans A
                    112, // Trans B
                    b as i32,
                    tr as i32,
                    cols as i32,
                    1.0,
                    xs_all.as_ptr(),
                    cols as i32,
                    wtile.as_ptr(),
                    cols as i32,
                    0.0,
                    out.as_mut_ptr().add(r0),
                    rows as i32,
                );
            }
            r0 += tr;
        }
    });
}

fn q4t_matmat(
    bytes: &[u8],
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(out.len(), b * rows);
    let gpr = cols / GROUP_SIZE;
    // Wide batches ride the AMX like q8's qmatmat: on Apple silicon
    // the dequant-tile sgemm is an order above the SDOT row loop for
    // prefill shapes (imagegen DiT forwards are exactly this).
    #[cfg(target_os = "macos")]
    if accel_pays(b, rows, cols) {
        dequant_matmat_accel(
            &|r, dst| {
                for gi in 0..gpr {
                    let tile = &bytes[(r * gpr + gi) * Q4_TILE..(r * gpr + gi + 1) * Q4_TILE];
                    let s = f16_to_f32(u16::from_le_bytes([tile[0], tile[1]]));
                    for (k, &bb) in tile[2..].iter().enumerate() {
                        dst[gi * GROUP_SIZE + k * 2] = ((bb & 0x0F) as f32 - 8.0) * s;
                        dst[gi * GROUP_SIZE + k * 2 + 1] = (((bb >> 4) & 0x0F) as f32 - 8.0) * s;
                    }
                }
            },
            xs_all,
            b,
            rows,
            cols,
            out,
            pool,
        );
        return;
    }
    let out_addr = SendMut(out.as_mut_ptr());
    if a8w8_enabled() {
        let acts: Vec<SplitAct> = (0..b)
            .map(|bi| split_act(&xs_all[bi * cols..(bi + 1) * cols]))
            .collect();
        let acts = &acts;
        #[cfg(target_arch = "x86_64")]
        let blocked_ok = avx2_enabled() && blocked_enabled();
        #[cfg(target_arch = "aarch64")]
        let blocked_ok = sdot_enabled() && blocked_enabled();
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let blocked_ok = false;
        let run = move |start: usize, end: usize| {
            for r in start..end {
                let mut bi = 0usize;
                #[cfg(target_arch = "aarch64")]
                if blocked_ok {
                    while bi + 4 <= acts.len() {
                        let xs = [
                            acts[bi].xq.as_slice(),
                            acts[bi + 1].xq.as_slice(),
                            acts[bi + 2].xq.as_slice(),
                            acts[bi + 3].xq.as_slice(),
                        ];
                        let d = unsafe { dot_q4t_row_1x4_sdot(bytes, r, gpr, xs) };
                        for k in 0..4 {
                            let act = &acts[bi + k];
                            let mut acc = d[k] * act.sx;
                            for &(j, xv) in &act.outliers {
                                let (w, sc) = q4t_outlier(bytes, r, gpr, j);
                                acc += w * sc * xv;
                            }
                            // SAFETY: disjoint (bi, r) cells per worker.
                            unsafe { *out_addr.at((bi + k) * rows + r) = acc };
                        }
                        bi += 4;
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if blocked_ok {
                    while bi + 4 <= acts.len() {
                        let xs = [
                            acts[bi].xq.as_slice(),
                            acts[bi + 1].xq.as_slice(),
                            acts[bi + 2].xq.as_slice(),
                            acts[bi + 3].xq.as_slice(),
                        ];
                        let d = unsafe {
                            if vnni_tiles_enabled() {
                                dot_q4t_row_1x4_vnni(bytes, r, gpr, xs)
                            } else {
                                dot_q4t_row_1x4_avx2(bytes, r, gpr, xs)
                            }
                        };
                        for k in 0..4 {
                            let act = &acts[bi + k];
                            let mut acc = d[k] * act.sx;
                            for &(j, xv) in &act.outliers {
                                let (w, sc) = q4t_outlier(bytes, r, gpr, j);
                                acc += w * sc * xv;
                            }
                            // SAFETY: disjoint (bi, r) cells per worker.
                            unsafe { *out_addr.at((bi + k) * rows + r) = acc };
                        }
                        bi += 4;
                    }
                }
                let _ = blocked_ok;
                while bi < acts.len() {
                    let act = &acts[bi];
                    let mut acc = dot_q4t_row_i8(bytes, r, gpr, &act.xq) * act.sx;
                    for &(j, xv) in &act.outliers {
                        let (w, s) = q4t_outlier(bytes, r, gpr, j);
                        acc += w * s * xv;
                    }
                    // SAFETY: disjoint (bi, r) cells per worker range.
                    unsafe { *out_addr.at(bi * rows + r) = acc };
                    bi += 1;
                }
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = move |start: usize, end: usize| {
        for r in start..end {
            for bi in 0..b {
                let x = &xs_all[bi * cols..(bi + 1) * cols];
                // SAFETY: disjoint (bi, r) cells per worker range.
                unsafe { *out_addr.at(bi * rows + r) = q4t_row_exact(bytes, r, gpr, x) };
            }
        }
    };
    dispatch_rows(pool, rows, &run);
}

// ── q1 (dtype 12): binary weights, [f16 scale][4B sign bits] per
// 32-group tile. The kernel family mirrors q4_tiled: one sequential
// stream of 6-byte tiles, per-tile integer dot × scale, exact outlier
// correction (A8W8 contract), exact scalar path under CMF_SDOT=0. ──

/// Per-32-group sums of the quantized activation — the ±1 identity's
/// shared half: `dot = −2·sdot(mask, x) − gsum[g]`, computed ONCE per
/// matvec and reused by every row.
fn q1_group_sums(xq: &[i8], gpr: usize) -> Vec<i32> {
    (0..gpr)
        .map(|gi| {
            xq[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE]
                .iter()
                .map(|&v| v as i32)
                .sum()
        })
        .collect()
}

/// One q1 row via the A8W8 int8 path — mask-SDOT on ARM (no ±1
/// expansion at all), scalar bit loop elsewhere (AVX2 queued with the
/// x86 pass).
#[inline]
#[allow(unreachable_code)]
/// AVX2 q1 row via the same ±1 identity as the ARM sdot kernel: the
/// sign bits expand to a {0, −1} byte mask through shuffle+cmpeq, the
/// masked activation sums through maddubs(1, x&mask), and
/// `dot = −(2·masked_sum + Σx_group)` — bit-identical integer math.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q1_row_avx2(bytes: &[u8], r: usize, gpr: usize, xq: &[i8], gsum: &[i32]) -> f32 {
    // SAFETY: callers uphold the 6B-tile and xq/gsum length contracts.
    unsafe {
        use core::arch::x86_64::*;
        // Byte j of the mask must replicate bits-byte j/8.
        let expand = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bitsel = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc = 0f32;
        for gi in 0..gpr {
            let t = bytes.as_ptr().add((r * gpr + gi) * Q1_TILE);
            let s = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let bits = u32::from_le_bytes([*t.add(2), *t.add(3), *t.add(4), *t.add(5)]);
            let bc = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), expand);
            let mask = _mm256_cmpeq_epi8(_mm256_and_si256(bc, bitsel), bitsel);
            let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let sel = _mm256_and_si256(x, mask);
            // Σ of selected i8 lanes: maddubs(1u8, sel_i8) pairs → madd.
            let p16 = _mm256_maddubs_epi16(ones8, sel);
            let d32 = _mm256_madd_epi16(p16, ones16);
            let hi128 = _mm256_extracti128_si256::<1>(d32);
            let s128 = _mm_add_epi32(_mm256_castsi256_si128(d32), hi128);
            let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
            let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
            let msum = _mm_cvtsi128_si32(s32);
            // The and-select keeps x UN-negated (unlike ARM's −1-mask
            // sdot): d = Σ_set − Σ_unset = 2·Σ_set − Σ_all.
            let d = 2 * msum - gsum[gi];
            acc += d as f32 * s;
        }
        acc
    }
}

/// VNNI twin of `dot_q1_row_avx2`: the masked-select sum goes through
/// one `vpdpbusd(1u8, sel)` (see `dpbusd_hsum` — bit-identical).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q1_row_vnni(bytes: &[u8], r: usize, gpr: usize, xq: &[i8], gsum: &[i32]) -> f32 {
    // SAFETY: callers uphold the 6B-tile and xq/gsum length contracts.
    unsafe {
        use core::arch::x86_64::*;
        let expand = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bitsel = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let ones8 = _mm256_set1_epi8(1);
        let mut acc = 0f32;
        for gi in 0..gpr {
            let t = bytes.as_ptr().add((r * gpr + gi) * Q1_TILE);
            let s = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let bits = u32::from_le_bytes([*t.add(2), *t.add(3), *t.add(4), *t.add(5)]);
            let bc = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), expand);
            let mask = _mm256_cmpeq_epi8(_mm256_and_si256(bc, bitsel), bitsel);
            let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let msum = dpbusd_hsum(ones8, _mm256_and_si256(x, mask));
            let d = 2 * msum - gsum[gi];
            acc += d as f32 * s;
        }
        acc
    }
}

/// VNNI twin of `dot_q1_row_1x4_avx2` (see `dpbusd_hsum`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q1_row_1x4_vnni(
    bytes: &[u8],
    r: usize,
    gpr: usize,
    xs: [&[i8]; 4],
    gsums: [&[i32]; 4],
) -> [f32; 4] {
    // SAFETY: callers uphold the 6B-tile and xq/gsum length contracts.
    unsafe {
        use core::arch::x86_64::*;
        let expand = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bitsel = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let ones8 = _mm256_set1_epi8(1);
        let mut acc = [0f32; 4];
        for gi in 0..gpr {
            let t = bytes.as_ptr().add((r * gpr + gi) * Q1_TILE);
            let s = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let bits = u32::from_le_bytes([*t.add(2), *t.add(3), *t.add(4), *t.add(5)]);
            let bc = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), expand);
            let mask = _mm256_cmpeq_epi8(_mm256_and_si256(bc, bitsel), bitsel);
            for (k, xq) in xs.iter().enumerate() {
                let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
                let msum = dpbusd_hsum(ones8, _mm256_and_si256(x, mask));
                let d = 2 * msum - gsums[k][gi];
                acc[k] += d as f32 * s;
            }
        }
        acc
    }
}

/// The blocked 1×4 flavor: the expanded bit mask serves four activation
/// streams per group (mask build once, four select+reduce chains).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q1_row_1x4_avx2(
    bytes: &[u8],
    r: usize,
    gpr: usize,
    xs: [&[i8]; 4],
    gsums: [&[i32]; 4],
) -> [f32; 4] {
    // SAFETY: callers uphold the 6B-tile and xq/gsum length contracts.
    unsafe {
        use core::arch::x86_64::*;
        let expand = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bitsel = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc = [0f32; 4];
        for gi in 0..gpr {
            let t = bytes.as_ptr().add((r * gpr + gi) * Q1_TILE);
            let s = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let bits = u32::from_le_bytes([*t.add(2), *t.add(3), *t.add(4), *t.add(5)]);
            let bc = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), expand);
            let mask = _mm256_cmpeq_epi8(_mm256_and_si256(bc, bitsel), bitsel);
            for (k, xq) in xs.iter().enumerate() {
                let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
                let sel = _mm256_and_si256(x, mask);
                let p16 = _mm256_maddubs_epi16(ones8, sel);
                let d32 = _mm256_madd_epi16(p16, ones16);
                let hi128 = _mm256_extracti128_si256::<1>(d32);
                let s128 = _mm_add_epi32(_mm256_castsi256_si128(d32), hi128);
                let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
                let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
                let msum = _mm_cvtsi128_si32(s32);
                let d = 2 * msum - gsums[k][gi];
                acc[k] += d as f32 * s;
            }
        }
        acc
    }
}

#[allow(unreachable_code)]
fn dot_q1_row_i8(bytes: &[u8], r: usize, gpr: usize, xq: &[i8], gsum: &[i32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_q1_row_sdot(bytes, r, gpr, xq, gsum);
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_enabled() {
        unsafe {
            if vnni_tiles_enabled() {
                return dot_q1_row_vnni(bytes, r, gpr, xq, gsum);
            }
            return dot_q1_row_avx2(bytes, r, gpr, xq, gsum);
        }
    }
    let _ = gsum;
    let mut acc = 0f32;
    for gi in 0..gpr {
        let tile = &bytes[(r * gpr + gi) * Q1_TILE..(r * gpr + gi + 1) * Q1_TILE];
        let s = f16_to_f32(u16::from_le_bytes([tile[0], tile[1]]));
        let mut d = 0i32;
        for (j, &b) in tile[2..].iter().enumerate() {
            for k in 0..8 {
                let w = ((b >> k) & 1) as i32 * 2 - 1;
                d += w * xq[gi * GROUP_SIZE + j * 8 + k] as i32;
            }
        }
        acc += d as f32 * s;
    }
    acc
}

/// SDOT q1 row via the ±1 identity: the vtst mask (0xFF where the bit
/// is set, i.e. −1 as i8) feeds `sdot` DIRECTLY — no expansion to ±1
/// lanes at all — and `dot = −(2·sdot(mask, x) + Σx_group)`, with the
/// per-group activation sums shared across every row of the matvec.
/// Four tiles (128 weights) per iteration: integer dots reduce through
/// a vpaddq tree into ONE i32x4 that meets its four scales in a single
/// fused f32 multiply-add. Integer math throughout — bit-identical to
/// the scalar ±1 reference.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q1_row_sdot(bytes: &[u8], r: usize, gpr: usize, xq: &[i8], gsum: &[i32]) -> f32 {
    // SAFETY: callers uphold slice-length contracts (6B tile per group,
    // xq.len() == gpr·GROUP_SIZE, gsum.len() == gpr).
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        const MASKS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let m = vld1q_u8(MASKS.as_ptr());
        // One tile's −Σ_set(x) as an UNREDUCED i32x4 (two mask-sdots).
        macro_rules! tile_dot {
            ($t:expr, $x:expr) => {{
                let v0 = vcombine_u8(vdup_n_u8(*$t.add(2)), vdup_n_u8(*$t.add(3)));
                let v1 = vcombine_u8(vdup_n_u8(*$t.add(4)), vdup_n_u8(*$t.add(5)));
                let w0 = vreinterpretq_s8_u8(vtstq_u8(v0, m));
                let w1 = vreinterpretq_s8_u8(vtstq_u8(v1, m));
                let x0 = vld1q_s8($x);
                let x1 = vld1q_s8($x.add(16));
                let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
                asm!(
                    "sdot {a0:v}.4s, {w0:v}.16b, {x0:v}.16b",
                    "sdot {a1:v}.4s, {w1:v}.16b, {x1:v}.16b",
                    a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                    w0 = in(vreg) w0, x0 = in(vreg) x0, w1 = in(vreg) w1, x1 = in(vreg) x1,
                    options(pure, nomem, nostack),
                );
                vaddq_s32(a0, a1)
            }};
        }
        // TBL unpack over PAIR loads: one vld1q covers two 6B tiles
        // ([s s b b b b][s s b b b b] + 4B slack), TBL replicates each
        // bit-byte across 8 lanes for vtst, and the four scales gather
        // through tbl2 into one fcvtl — the 16 ld1r broadcast loads and
        // 4 branchy software f16 conversions per 128 weights (the
        // measured load-port wall of this kernel) become 2 vector
        // loads + 9 table lookups. Integer math order is unchanged —
        // bit-identical results (FCVTL is exact on every f16).
        const IW00: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
        const IW01: [u8; 16] = [4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5];
        const IW10: [u8; 16] = [8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9];
        const IW11: [u8; 16] = [
            10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
        ];
        const ISC: [u8; 8] = [0, 1, 6, 7, 16, 17, 22, 23];
        let (iw00, iw01) = (vld1q_u8(IW00.as_ptr()), vld1q_u8(IW01.as_ptr()));
        let (iw10, iw11) = (vld1q_u8(IW10.as_ptr()), vld1q_u8(IW11.as_ptr()));
        let isc = vld1_u8(ISC.as_ptr());
        // One tile's −Σ_set(x) from a TBL-unpacked pair load.
        macro_rules! tile_dot_tbl {
            ($ld:expr, $i0:expr, $i1:expr, $x:expr) => {{
                let w0 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8($ld, $i0), m));
                let w1 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8($ld, $i1), m));
                let x0 = vld1q_s8($x);
                let x1 = vld1q_s8($x.add(16));
                let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
                asm!(
                    "sdot {a0:v}.4s, {w0:v}.16b, {x0:v}.16b",
                    "sdot {a1:v}.4s, {w1:v}.16b, {x1:v}.16b",
                    a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                    w0 = in(vreg) w0, x0 = in(vreg) x0, w1 = in(vreg) w1, x1 = in(vreg) x1,
                    options(pure, nomem, nostack),
                );
                vaddq_s32(a0, a1)
            }};
        }
        let base = bytes.as_ptr().add(r * gpr * Q1_TILE);
        let row_base = r * gpr * Q1_TILE;
        let abs_end = bytes.len();
        let xp = xq.as_ptr();
        let gp = gsum.as_ptr();
        let mut accv = vdupq_n_f32(0.0);
        let mut gi = 0;
        // The second pair load reads 4B past tile gi+3 — stay inside
        // the payload slice (only the file's final tiles fall back).
        while gi + 4 <= gpr && row_base + (gi + 4) * Q1_TILE + 4 <= abs_end {
            let t0 = base.add(gi * Q1_TILE);
            let ld_a = vld1q_u8(t0);
            let ld_b = vld1q_u8(t0.add(2 * Q1_TILE));
            let d0 = tile_dot_tbl!(ld_a, iw00, iw01, xp.add(gi * GROUP_SIZE));
            let d1 = tile_dot_tbl!(ld_a, iw10, iw11, xp.add((gi + 1) * GROUP_SIZE));
            let d2 = tile_dot_tbl!(ld_b, iw00, iw01, xp.add((gi + 2) * GROUP_SIZE));
            let d3 = tile_dot_tbl!(ld_b, iw10, iw11, xp.add((gi + 3) * GROUP_SIZE));
            // [−Σ0, −Σ1, −Σ2, −Σ3] → dots = −(2·Σset_neg + gsum)
            let neg = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
            let g = vld1q_s32(gp.add(gi));
            let dots = vnegq_s32(vaddq_s32(vshlq_n_s32::<1>(neg), g));
            let sc16 = vqtbl2_u8(uint8x16x2_t(ld_a, ld_b), isc);
            let scf: float32x4_t;
            asm!(
                "fcvtl {o:v}.4s, {i:v}.4h",
                o = out(vreg) scf, i = in(vreg) sc16,
                options(pure, nomem, nostack),
            );
            accv = vfmaq_f32(accv, vcvtq_f32_s32(dots), scf);
            gi += 4;
        }
        let mut acc = vaddvq_f32(accv);
        while gi < gpr {
            let t = base.add(gi * Q1_TILE);
            let s = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let d = vaddvq_s32(tile_dot!(t, xp.add(gi * GROUP_SIZE)));
            acc += (-(2 * d + *gp.add(gi))) as f32 * s;
            gi += 1;
        }
        acc
    }
}

/// Blocked q1 1×4: one TBL unpack of the tile pair serves FOUR
/// activation streams (prefill amortization — the same idea as the
/// AVX2 twin; per stream the group order, fma order and tail match the
/// single-row kernel exactly, so batch == matvec bit-for-bit).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q1_row_1x4_sdot(
    bytes: &[u8],
    r: usize,
    gpr: usize,
    xs: [&[i8]; 4],
    gs: [&[i32]; 4],
) -> [f32; 4] {
    // SAFETY: same slice-length contracts as `dot_q1_row_sdot`, ×4.
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        const MASKS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        const IW00: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
        const IW01: [u8; 16] = [4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5];
        const IW10: [u8; 16] = [8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9];
        const IW11: [u8; 16] = [
            10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
        ];
        const ISC: [u8; 8] = [0, 1, 6, 7, 16, 17, 22, 23];
        let m = vld1q_u8(MASKS.as_ptr());
        let (iw00, iw01) = (vld1q_u8(IW00.as_ptr()), vld1q_u8(IW01.as_ptr()));
        let (iw10, iw11) = (vld1q_u8(IW10.as_ptr()), vld1q_u8(IW11.as_ptr()));
        let isc = vld1_u8(ISC.as_ptr());
        macro_rules! sdot2 {
            ($w0:expr, $w1:expr, $x:expr) => {{
                let x0 = vld1q_s8($x);
                let x1 = vld1q_s8($x.add(16));
                let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
                asm!(
                    "sdot {a0:v}.4s, {w0:v}.16b, {x0:v}.16b",
                    "sdot {a1:v}.4s, {w1:v}.16b, {x1:v}.16b",
                    a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                    w0 = in(vreg) $w0, x0 = in(vreg) x0, w1 = in(vreg) $w1, x1 = in(vreg) x1,
                    options(pure, nomem, nostack),
                );
                vaddq_s32(a0, a1)
            }};
        }
        let base = bytes.as_ptr().add(r * gpr * Q1_TILE);
        let row_base = r * gpr * Q1_TILE;
        let abs_end = bytes.len();
        let mut accv = [vdupq_n_f32(0.0); 4];
        let mut gi = 0;
        while gi + 4 <= gpr && row_base + (gi + 4) * Q1_TILE + 4 <= abs_end {
            let t0 = base.add(gi * Q1_TILE);
            let ld_a = vld1q_u8(t0);
            let ld_b = vld1q_u8(t0.add(2 * Q1_TILE));
            // Unpack ONCE — eight ±mask vectors serve all four streams.
            let w00 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(ld_a, iw00), m));
            let w01 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(ld_a, iw01), m));
            let w10 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(ld_a, iw10), m));
            let w11 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(ld_a, iw11), m));
            let w20 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(ld_b, iw00), m));
            let w21 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(ld_b, iw01), m));
            let w30 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(ld_b, iw10), m));
            let w31 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(ld_b, iw11), m));
            let sc16 = vqtbl2_u8(uint8x16x2_t(ld_a, ld_b), isc);
            let scf: float32x4_t;
            asm!(
                "fcvtl {o:v}.4s, {i:v}.4h",
                o = out(vreg) scf, i = in(vreg) sc16,
                options(pure, nomem, nostack),
            );
            for k in 0..4 {
                let xp = xs[k].as_ptr();
                let d0 = sdot2!(w00, w01, xp.add(gi * GROUP_SIZE));
                let d1 = sdot2!(w10, w11, xp.add((gi + 1) * GROUP_SIZE));
                let d2 = sdot2!(w20, w21, xp.add((gi + 2) * GROUP_SIZE));
                let d3 = sdot2!(w30, w31, xp.add((gi + 3) * GROUP_SIZE));
                let neg = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                let g = vld1q_s32(gs[k].as_ptr().add(gi));
                let dots = vnegq_s32(vaddq_s32(vshlq_n_s32::<1>(neg), g));
                accv[k] = vfmaq_f32(accv[k], vcvtq_f32_s32(dots), scf);
            }
            gi += 4;
        }
        let mut acc = [
            vaddvq_f32(accv[0]),
            vaddvq_f32(accv[1]),
            vaddvq_f32(accv[2]),
            vaddvq_f32(accv[3]),
        ];
        while gi < gpr {
            let t = base.add(gi * Q1_TILE);
            let sc = f16_to_f32(u16::from_le_bytes([*t, *t.add(1)]));
            let v0 = vcombine_u8(vdup_n_u8(*t.add(2)), vdup_n_u8(*t.add(3)));
            let v1 = vcombine_u8(vdup_n_u8(*t.add(4)), vdup_n_u8(*t.add(5)));
            let w0 = vreinterpretq_s8_u8(vtstq_u8(v0, m));
            let w1 = vreinterpretq_s8_u8(vtstq_u8(v1, m));
            for k in 0..4 {
                let d = vaddvq_s32(sdot2!(w0, w1, xs[k].as_ptr().add(gi * GROUP_SIZE)));
                acc[k] += (-(2 * d + *gs[k].as_ptr().add(gi))) as f32 * sc;
            }
            gi += 1;
        }
        acc
    }
}

/// (weight ±1, scale) of one q1 element — the exact outlier term.
#[inline]
fn q1_outlier(bytes: &[u8], r: usize, gpr: usize, j: usize) -> (f32, f32) {
    let gi = j / GROUP_SIZE;
    let k = j % GROUP_SIZE;
    let tile = &bytes[(r * gpr + gi) * Q1_TILE..(r * gpr + gi + 1) * Q1_TILE];
    let s = f16_to_f32(u16::from_le_bytes([tile[0], tile[1]]));
    let bit = (tile[2 + k / 8] >> (k % 8)) & 1;
    ((bit as i32 * 2 - 1) as f32, s)
}

/// Exact scalar q1 row (CMF_SDOT=0 contract).
#[inline]
fn q1_row_exact(bytes: &[u8], r: usize, gpr: usize, x: &[f32]) -> f32 {
    let mut acc = 0f32;
    for gi in 0..gpr {
        let tile = &bytes[(r * gpr + gi) * Q1_TILE..(r * gpr + gi + 1) * Q1_TILE];
        let s = f16_to_f32(u16::from_le_bytes([tile[0], tile[1]]));
        let xg = &x[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE];
        let mut ga = 0f32;
        for (j, &b) in tile[2..].iter().enumerate() {
            for k in 0..8 {
                ga += (((b >> k) & 1) as f32 * 2.0 - 1.0) * xg[j * 8 + k];
            }
        }
        acc += ga * s;
    }
    acc
}

/// One binary-weight row range via A8W8 (the body of `bin_matvec`'s hot
/// loop, extracted so multi-matrix jobs drive the same kernel).
#[allow(clippy::too_many_arguments)]
fn bin_range_a8w8(
    w: BinW,
    gpr: usize,
    act: &SplitAct,
    gsum: &[i32],
    out: SendMut,
    start: usize,
    end: usize,
) {
    for r in start..end {
        let mut acc = w.dot_i8(r, gpr, &act.xq, gsum) * act.sx;
        for &(j, xv) in &act.outliers {
            let (wv, s) = w.outlier(r, gpr, j);
            acc += wv * s * xv;
        }
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out.at(r) = acc };
    }
}

/// Exact-scalar binary-weight row range (CMF_SDOT=0 contract).
fn bin_range_f32(w: BinW, gpr: usize, x: &[f32], out: SendMut, start: usize, end: usize) {
    for r in start..end {
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out.at(r) = w.row_exact(r, gpr, x) };
    }
}

/// A binary (±s) weight in either of its layouts: `q1` 6-byte tiles, or
/// `q1g` planes with one scale per 128-group. The row drivers — matvec,
/// matvec2, matmat, the multi-projection job and the fused gate/up pair —
/// are written once against this; only the per-row kernels differ, and
/// the match costs one predictable branch per row. `gpr` is always the
/// row's count of 32-tiles (cols / 32): the activation group sums and the
/// tile walk are shared by both layouts.
#[derive(Clone, Copy)]
pub(crate) enum BinW<'a> {
    Q1(&'a [u8]),
    Q1g {
        bytes: &'a [u8],
        /// Byte offset of the f16 scale plane (= rows · cols/8).
        sc_off: usize,
        /// Row count: the q1 kernels treat the payload's final row
        /// specially (see `dot_q1g_row_sdot`), and q1g mirrors that.
        rows: usize,
    },
}

impl<'a> BinW<'a> {
    fn q1g(bytes: &'a [u8], rows: usize, cols: usize) -> Self {
        Self::Q1g {
            bytes,
            sc_off: cortiq_core::quant::q1g_scale_offset(rows, cols),
            rows,
        }
    }

    #[inline]
    fn dot_i8(self, r: usize, gpr: usize, xq: &[i8], gsum: &[i32]) -> f32 {
        match self {
            Self::Q1(b) => dot_q1_row_i8(b, r, gpr, xq, gsum),
            Self::Q1g {
                bytes,
                sc_off,
                rows,
            } => dot_q1g_row_i8(bytes, sc_off, rows, r, gpr, xq, gsum),
        }
    }

    #[inline]
    fn row_exact(self, r: usize, gpr: usize, x: &[f32]) -> f32 {
        match self {
            Self::Q1(b) => q1_row_exact(b, r, gpr, x),
            Self::Q1g { bytes, sc_off, .. } => q1g_row_exact(bytes, sc_off, r, gpr, x),
        }
    }

    #[inline]
    fn outlier(self, r: usize, gpr: usize, j: usize) -> (f32, f32) {
        match self {
            Self::Q1(b) => q1_outlier(b, r, gpr, j),
            Self::Q1g { bytes, sc_off, .. } => q1g_outlier(bytes, sc_off, r, gpr, j),
        }
    }

    /// Blocked 1×4 row (one unpack, four activation streams).
    ///
    /// # Safety
    /// The SDOT/dotprod target feature must be present (`sdot_enabled`).
    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn dot_1x4_sdot(
        self,
        r: usize,
        gpr: usize,
        xs: [&[i8]; 4],
        gs: [&[i32]; 4],
    ) -> [f32; 4] {
        // SAFETY: forwarded caller contract.
        unsafe {
            match self {
                Self::Q1(b) => dot_q1_row_1x4_sdot(b, r, gpr, xs, gs),
                Self::Q1g {
                    bytes,
                    sc_off,
                    rows,
                } => dot_q1g_row_1x4_sdot(bytes, sc_off, rows, r, gpr, xs, gs),
            }
        }
    }

    /// Blocked 1×4 row on x86 (VNNI when the tile switch is on).
    ///
    /// # Safety
    /// AVX2 must be present (`avx2_enabled`).
    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn dot_1x4_x86(self, r: usize, gpr: usize, xs: [&[i8]; 4], gs: [&[i32]; 4]) -> [f32; 4] {
        // SAFETY: forwarded caller contract.
        unsafe {
            match (self, vnni_tiles_enabled()) {
                (Self::Q1(b), true) => dot_q1_row_1x4_vnni(b, r, gpr, xs, gs),
                (Self::Q1(b), false) => dot_q1_row_1x4_avx2(b, r, gpr, xs, gs),
                (Self::Q1g { bytes, sc_off, .. }, true) => {
                    dot_q1g_row_1x4_vnni(bytes, sc_off, r, gpr, xs, gs)
                }
                (Self::Q1g { bytes, sc_off, .. }, false) => {
                    dot_q1g_row_1x4_avx2(bytes, sc_off, r, gpr, xs, gs)
                }
            }
        }
    }
}

// ── q1g (dtype 20): binary weights, ONE f16 scale per 128-group, in sign
// and scale PLANES (`[bits: rows·cols/8][f16: rows·cols/128]`). Same
// kernel family as q1 and — deliberately — the same float accumulation
// order (one `acc += d·s` per 32-tile, the group's scale reused four
// times), so a q1g repack of a q1 tensor whose tile scales agree gives
// the same f32 outputs bit for bit on every path. The win is the stream:
// 18 bytes per 128 weights instead of 24, the bits 16-byte aligned. ──

/// Sign bits of q1g tile `t` (flat 32-tile index `r·gpr + gi`).
#[inline]
fn q1g_bits(bytes: &[u8], t: usize) -> u32 {
    u32::from_le_bytes([
        bytes[t * 4],
        bytes[t * 4 + 1],
        bytes[t * 4 + 2],
        bytes[t * 4 + 3],
    ])
}

/// Raw f16 bits of the scale of the 128-group holding q1g tile `t`.
#[inline]
fn q1g_scale_bits(bytes: &[u8], sc_off: usize, t: usize) -> u16 {
    let o = sc_off + (t / 4) * 2;
    u16::from_le_bytes([bytes[o], bytes[o + 1]])
}

/// One q1g row via the A8W8 int8 path (dispatch twin of `dot_q1_row_i8`).
#[allow(unreachable_code)]
#[allow(clippy::too_many_arguments)]
fn dot_q1g_row_i8(
    bytes: &[u8],
    sc_off: usize,
    rows: usize,
    r: usize,
    gpr: usize,
    xq: &[i8],
    gsum: &[i32],
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_q1g_row_sdot(bytes, sc_off, rows, r, gpr, xq, gsum);
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_enabled() {
        unsafe {
            if vnni_tiles_enabled() {
                return dot_q1g_row_vnni(bytes, sc_off, r, gpr, xq, gsum);
            }
            return dot_q1g_row_avx2(bytes, sc_off, r, gpr, xq, gsum);
        }
    }
    let _ = (gsum, rows);
    let mut acc = 0f32;
    for gi in 0..gpr {
        let t = r * gpr + gi;
        let s = f16_to_f32(q1g_scale_bits(bytes, sc_off, t));
        let bits = q1g_bits(bytes, t);
        let mut d = 0i32;
        for k in 0..GROUP_SIZE {
            let w = ((bits >> k) & 1) as i32 * 2 - 1;
            d += w * xq[gi * GROUP_SIZE + k] as i32;
        }
        acc += d as f32 * s;
    }
    acc
}

/// Four tiles' unreduced `i32×8` partial sums → `[Σ0, Σ1, Σ2, Σ3]` in one
/// hadd tree: 3 hadds + 1 add for four tiles where the per-tile reduce of
/// the q1 kernels costs 7 ops each. Integer math, so any order gives the
/// q1 kernel's per-tile sums exactly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q1g_hsum4(
    d0: core::arch::x86_64::__m256i,
    d1: core::arch::x86_64::__m256i,
    d2: core::arch::x86_64::__m256i,
    d3: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m128i {
    // SAFETY: pure register math.
    unsafe {
        use core::arch::x86_64::*;
        let h = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1), _mm256_hadd_epi32(d2, d3));
        _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h))
    }
}

/// One 128-group's epilogue, in q1's float order: `d = 2·Σset − Σx` per
/// tile (exact i32 → exact f32), then `acc += d·s` tile by tile — four
/// separately rounded multiply/add pairs, the q1 kernels' sequence.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q1g_group_acc(
    acc: f32,
    msum4: core::arch::x86_64::__m128i,
    gsum4: &[i32],
    s: f32,
) -> f32 {
    // SAFETY: gsum4 holds the group's four tile sums (callers slice it).
    unsafe {
        use core::arch::x86_64::*;
        let g = _mm_loadu_si128(gsum4.as_ptr() as *const __m128i);
        let d = _mm_cvtepi32_ps(_mm_sub_epi32(_mm_slli_epi32::<1>(msum4), g));
        let mut f = [0f32; 4];
        _mm_storeu_ps(f.as_mut_ptr(), d);
        let mut acc = acc;
        for v in f {
            acc += v * s;
        }
        acc
    }
}

/// AVX2 q1g row: `dot_q1_row_avx2`'s mask/select/maddubs per tile, but the
/// four tiles of a 128-group reduce together (`q1g_hsum4`) and the scale
/// converts once per group — bit-identical results (integer sums, then
/// q1's per-tile float sequence), fewer horizontal ops and f16 decodes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q1g_row_avx2(
    bytes: &[u8],
    sc_off: usize,
    r: usize,
    gpr: usize,
    xq: &[i8],
    gsum: &[i32],
) -> f32 {
    // SAFETY: callers uphold the plane-length and xq/gsum contracts
    // (gpr % 4 == 0, xq.len() == gpr·32, gsum.len() == gpr).
    unsafe {
        use core::arch::x86_64::*;
        let expand = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bitsel = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let bp = bytes.as_ptr().add(r * gpr * 4);
        let mut acc = 0f32;
        let mut gi = 0;
        while gi < gpr {
            let s = f16_to_f32(q1g_scale_bits(bytes, sc_off, r * gpr + gi));
            let mut d = [_mm256_setzero_si256(); 4];
            for (k, dk) in d.iter_mut().enumerate() {
                let t = gi + k;
                let bits = (bp.add(t * 4) as *const u32).read_unaligned();
                let bc = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), expand);
                let mask = _mm256_cmpeq_epi8(_mm256_and_si256(bc, bitsel), bitsel);
                let x = _mm256_loadu_si256(xq.as_ptr().add(t * GROUP_SIZE) as *const __m256i);
                let sel = _mm256_and_si256(x, mask);
                *dk = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, sel), ones16);
            }
            let m4 = q1g_hsum4(d[0], d[1], d[2], d[3]);
            acc = q1g_group_acc(acc, m4, &gsum[gi..gi + 4], s);
            gi += 4;
        }
        acc
    }
}

/// VNNI twin of `dot_q1g_row_avx2`: `vpdpbusd(1u8, sel)` per tile (the
/// same i32 lanes as maddubs+madd — bounded products), same group reduce.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q1g_row_vnni(
    bytes: &[u8],
    sc_off: usize,
    r: usize,
    gpr: usize,
    xq: &[i8],
    gsum: &[i32],
) -> f32 {
    // SAFETY: callers uphold the plane-length and xq/gsum contracts.
    unsafe {
        use core::arch::x86_64::*;
        let expand = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bitsel = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let ones8 = _mm256_set1_epi8(1);
        let bp = bytes.as_ptr().add(r * gpr * 4);
        let mut acc = 0f32;
        let mut gi = 0;
        while gi < gpr {
            let s = f16_to_f32(q1g_scale_bits(bytes, sc_off, r * gpr + gi));
            let mut d = [_mm256_setzero_si256(); 4];
            for (k, dk) in d.iter_mut().enumerate() {
                let t = gi + k;
                let bits = (bp.add(t * 4) as *const u32).read_unaligned();
                let bc = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), expand);
                let mask = _mm256_cmpeq_epi8(_mm256_and_si256(bc, bitsel), bitsel);
                let x = _mm256_loadu_si256(xq.as_ptr().add(t * GROUP_SIZE) as *const __m256i);
                *dk = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones8, _mm256_and_si256(x, mask));
            }
            let m4 = q1g_hsum4(d[0], d[1], d[2], d[3]);
            acc = q1g_group_acc(acc, m4, &gsum[gi..gi + 4], s);
            gi += 4;
        }
        acc
    }
}

/// Blocked 1×4 AVX2 q1g row: each tile's mask is built once and serves
/// four activation streams; per stream, the group reduce and float order
/// of `dot_q1g_row_avx2` (so batch == matvec bit for bit).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q1g_row_1x4_avx2(
    bytes: &[u8],
    sc_off: usize,
    r: usize,
    gpr: usize,
    xs: [&[i8]; 4],
    gsums: [&[i32]; 4],
) -> [f32; 4] {
    // SAFETY: callers uphold the plane-length and xq/gsum contracts.
    unsafe {
        use core::arch::x86_64::*;
        let expand = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bitsel = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let bp = bytes.as_ptr().add(r * gpr * 4);
        let mut acc = [0f32; 4];
        let mut gi = 0;
        while gi < gpr {
            let s = f16_to_f32(q1g_scale_bits(bytes, sc_off, r * gpr + gi));
            // d[stream][tile]
            let mut d = [[_mm256_setzero_si256(); 4]; 4];
            for t in 0..4 {
                let bits = (bp.add((gi + t) * 4) as *const u32).read_unaligned();
                let bc = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), expand);
                let mask = _mm256_cmpeq_epi8(_mm256_and_si256(bc, bitsel), bitsel);
                for (k, xq) in xs.iter().enumerate() {
                    let x = _mm256_loadu_si256(
                        xq.as_ptr().add((gi + t) * GROUP_SIZE) as *const __m256i
                    );
                    let sel = _mm256_and_si256(x, mask);
                    d[k][t] = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, sel), ones16);
                }
            }
            for k in 0..4 {
                let m4 = q1g_hsum4(d[k][0], d[k][1], d[k][2], d[k][3]);
                acc[k] = q1g_group_acc(acc[k], m4, &gsums[k][gi..gi + 4], s);
            }
            gi += 4;
        }
        acc
    }
}

/// VNNI twin of `dot_q1g_row_1x4_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q1g_row_1x4_vnni(
    bytes: &[u8],
    sc_off: usize,
    r: usize,
    gpr: usize,
    xs: [&[i8]; 4],
    gsums: [&[i32]; 4],
) -> [f32; 4] {
    // SAFETY: callers uphold the plane-length and xq/gsum contracts.
    unsafe {
        use core::arch::x86_64::*;
        let expand = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bitsel = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let ones8 = _mm256_set1_epi8(1);
        let bp = bytes.as_ptr().add(r * gpr * 4);
        let mut acc = [0f32; 4];
        let mut gi = 0;
        while gi < gpr {
            let s = f16_to_f32(q1g_scale_bits(bytes, sc_off, r * gpr + gi));
            let mut d = [[_mm256_setzero_si256(); 4]; 4];
            for t in 0..4 {
                let bits = (bp.add((gi + t) * 4) as *const u32).read_unaligned();
                let bc = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), expand);
                let mask = _mm256_cmpeq_epi8(_mm256_and_si256(bc, bitsel), bitsel);
                for (k, xq) in xs.iter().enumerate() {
                    let x = _mm256_loadu_si256(
                        xq.as_ptr().add((gi + t) * GROUP_SIZE) as *const __m256i
                    );
                    d[k][t] = _mm256_dpbusd_epi32(
                        _mm256_setzero_si256(),
                        ones8,
                        _mm256_and_si256(x, mask),
                    );
                }
            }
            for k in 0..4 {
                let m4 = q1g_hsum4(d[k][0], d[k][1], d[k][2], d[k][3]);
                acc[k] = q1g_group_acc(acc[k], m4, &gsums[k][gi..gi + 4], s);
            }
            gi += 4;
        }
        acc
    }
}

/// SDOT q1g row: the `dot_q1_row_sdot` math on the plane layout. One
/// aligned 16-byte load carries a whole 128-group's signs (q1 needs two
/// pair loads and a TBL gather of four scales for the same weights), TBL
/// replicates each sign byte across 8 lanes for vtst, and the group's ONE
/// scale converts once (FCVTL, exact) and broadcasts. Lane order, the
/// vpaddq tree, the fma into the four lane accumulators and the tail are
/// the q1 kernel's — including its quirk: q1's pair load reads 4 bytes
/// past the 4th tile, so the payload's final four tiles (last row) take
/// the scalar tail there. q1g has no overread, but takes the same tail on
/// the last row to stay bit-identical to q1.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_q1g_row_sdot(
    bytes: &[u8],
    sc_off: usize,
    rows: usize,
    r: usize,
    gpr: usize,
    xq: &[i8],
    gsum: &[i32],
) -> f32 {
    // SAFETY: callers uphold the plane-length and xq/gsum contracts
    // (gpr % 4 == 0, xq.len() == gpr·32, gsum.len() == gpr).
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        const MASKS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        // Tile t of the group = sign bytes 4t..4t+4 of the 16-byte load.
        const IW: [[u8; 16]; 8] = [
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3],
            [4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7],
            [8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9],
            [
                10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
            ],
            [
                12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
            ],
            [
                14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
            ],
        ];
        let m = vld1q_u8(MASKS.as_ptr());
        let iw: [uint8x16_t; 8] = core::array::from_fn(|i| vld1q_u8(IW[i].as_ptr()));
        macro_rules! tile_dot {
            ($w0:expr, $w1:expr, $x:expr) => {{
                let x0 = vld1q_s8($x);
                let x1 = vld1q_s8($x.add(16));
                let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
                asm!(
                    "sdot {a0:v}.4s, {w0:v}.16b, {x0:v}.16b",
                    "sdot {a1:v}.4s, {w1:v}.16b, {x1:v}.16b",
                    a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                    w0 = in(vreg) $w0, x0 = in(vreg) x0, w1 = in(vreg) $w1, x1 = in(vreg) x1,
                    options(pure, nomem, nostack),
                );
                vaddq_s32(a0, a1)
            }};
        }
        macro_rules! tbl_mask {
            ($ld:expr, $i:expr) => {
                vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8($ld, iw[$i]), m))
            };
        }
        let bp = bytes.as_ptr().add(r * gpr * 4);
        let xp = xq.as_ptr();
        let gp = gsum.as_ptr();
        let vec_end = if r + 1 == rows { gpr - 4 } else { gpr };
        let mut accv = vdupq_n_f32(0.0);
        let mut gi = 0;
        while gi + 4 <= vec_end {
            let ld = vld1q_u8(bp.add(gi * 4));
            let d0 = tile_dot!(tbl_mask!(ld, 0), tbl_mask!(ld, 1), xp.add(gi * GROUP_SIZE));
            let d1 = tile_dot!(
                tbl_mask!(ld, 2),
                tbl_mask!(ld, 3),
                xp.add((gi + 1) * GROUP_SIZE)
            );
            let d2 = tile_dot!(
                tbl_mask!(ld, 4),
                tbl_mask!(ld, 5),
                xp.add((gi + 2) * GROUP_SIZE)
            );
            let d3 = tile_dot!(
                tbl_mask!(ld, 6),
                tbl_mask!(ld, 7),
                xp.add((gi + 3) * GROUP_SIZE)
            );
            let neg = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
            let g = vld1q_s32(gp.add(gi));
            let dots = vnegq_s32(vaddq_s32(vshlq_n_s32::<1>(neg), g));
            let h = vdup_n_u16(q1g_scale_bits(bytes, sc_off, r * gpr + gi));
            let scf: float32x4_t;
            asm!(
                "fcvtl {o:v}.4s, {i:v}.4h",
                o = out(vreg) scf, i = in(vreg) h,
                options(pure, nomem, nostack),
            );
            accv = vfmaq_f32(accv, vcvtq_f32_s32(dots), scf);
            gi += 4;
        }
        let mut acc = vaddvq_f32(accv);
        while gi < gpr {
            let t = bp.add(gi * 4);
            let s = f16_to_f32(q1g_scale_bits(bytes, sc_off, r * gpr + gi));
            let v0 = vcombine_u8(vdup_n_u8(*t), vdup_n_u8(*t.add(1)));
            let v1 = vcombine_u8(vdup_n_u8(*t.add(2)), vdup_n_u8(*t.add(3)));
            let w0 = vreinterpretq_s8_u8(vtstq_u8(v0, m));
            let w1 = vreinterpretq_s8_u8(vtstq_u8(v1, m));
            let d = vaddvq_s32(tile_dot!(w0, w1, xp.add(gi * GROUP_SIZE)));
            acc += (-(2 * d + *gp.add(gi))) as f32 * s;
            gi += 1;
        }
        acc
    }
}

/// Blocked q1g 1×4: one unpack of the group serves four activation
/// streams; per stream bit-identical to `dot_q1g_row_sdot` (and so to the
/// q1 1×4 kernel, same last-row tail).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_q1g_row_1x4_sdot(
    bytes: &[u8],
    sc_off: usize,
    rows: usize,
    r: usize,
    gpr: usize,
    xs: [&[i8]; 4],
    gs: [&[i32]; 4],
) -> [f32; 4] {
    // SAFETY: same contracts as `dot_q1g_row_sdot`, ×4.
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        const MASKS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        const IW: [[u8; 16]; 8] = [
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3],
            [4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7],
            [8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9],
            [
                10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
            ],
            [
                12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
            ],
            [
                14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
            ],
        ];
        let m = vld1q_u8(MASKS.as_ptr());
        let iw: [uint8x16_t; 8] = core::array::from_fn(|i| vld1q_u8(IW[i].as_ptr()));
        macro_rules! sdot2 {
            ($w0:expr, $w1:expr, $x:expr) => {{
                let x0 = vld1q_s8($x);
                let x1 = vld1q_s8($x.add(16));
                let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
                asm!(
                    "sdot {a0:v}.4s, {w0:v}.16b, {x0:v}.16b",
                    "sdot {a1:v}.4s, {w1:v}.16b, {x1:v}.16b",
                    a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                    w0 = in(vreg) $w0, x0 = in(vreg) x0, w1 = in(vreg) $w1, x1 = in(vreg) x1,
                    options(pure, nomem, nostack),
                );
                vaddq_s32(a0, a1)
            }};
        }
        let bp = bytes.as_ptr().add(r * gpr * 4);
        let vec_end = if r + 1 == rows { gpr - 4 } else { gpr };
        let mut accv = [vdupq_n_f32(0.0); 4];
        let mut gi = 0;
        while gi + 4 <= vec_end {
            let ld = vld1q_u8(bp.add(gi * 4));
            // Unpack ONCE — eight ±mask vectors serve all four streams.
            let w: [int8x16_t; 8] =
                core::array::from_fn(|i| vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(ld, iw[i]), m)));
            let h = vdup_n_u16(q1g_scale_bits(bytes, sc_off, r * gpr + gi));
            let scf: float32x4_t;
            asm!(
                "fcvtl {o:v}.4s, {i:v}.4h",
                o = out(vreg) scf, i = in(vreg) h,
                options(pure, nomem, nostack),
            );
            for k in 0..4 {
                let xp = xs[k].as_ptr();
                let d0 = sdot2!(w[0], w[1], xp.add(gi * GROUP_SIZE));
                let d1 = sdot2!(w[2], w[3], xp.add((gi + 1) * GROUP_SIZE));
                let d2 = sdot2!(w[4], w[5], xp.add((gi + 2) * GROUP_SIZE));
                let d3 = sdot2!(w[6], w[7], xp.add((gi + 3) * GROUP_SIZE));
                let neg = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                let g = vld1q_s32(gs[k].as_ptr().add(gi));
                let dots = vnegq_s32(vaddq_s32(vshlq_n_s32::<1>(neg), g));
                accv[k] = vfmaq_f32(accv[k], vcvtq_f32_s32(dots), scf);
            }
            gi += 4;
        }
        let mut acc = [
            vaddvq_f32(accv[0]),
            vaddvq_f32(accv[1]),
            vaddvq_f32(accv[2]),
            vaddvq_f32(accv[3]),
        ];
        while gi < gpr {
            let t = bp.add(gi * 4);
            let sc = f16_to_f32(q1g_scale_bits(bytes, sc_off, r * gpr + gi));
            let v0 = vcombine_u8(vdup_n_u8(*t), vdup_n_u8(*t.add(1)));
            let v1 = vcombine_u8(vdup_n_u8(*t.add(2)), vdup_n_u8(*t.add(3)));
            let w0 = vreinterpretq_s8_u8(vtstq_u8(v0, m));
            let w1 = vreinterpretq_s8_u8(vtstq_u8(v1, m));
            for k in 0..4 {
                let d = vaddvq_s32(sdot2!(w0, w1, xs[k].as_ptr().add(gi * GROUP_SIZE)));
                acc[k] += (-(2 * d + *gs[k].as_ptr().add(gi))) as f32 * sc;
            }
            gi += 1;
        }
        acc
    }
}

/// (weight ±1, scale) of one q1g element — the exact outlier term.
#[inline]
fn q1g_outlier(bytes: &[u8], sc_off: usize, r: usize, gpr: usize, j: usize) -> (f32, f32) {
    let t = r * gpr + j / GROUP_SIZE;
    let k = j % GROUP_SIZE;
    let s = f16_to_f32(q1g_scale_bits(bytes, sc_off, t));
    let bit = (bytes[t * 4 + k / 8] >> (k % 8)) & 1;
    ((bit as i32 * 2 - 1) as f32, s)
}

/// Exact scalar q1g row (CMF_SDOT=0 contract) — `q1_row_exact`'s order.
#[inline]
fn q1g_row_exact(bytes: &[u8], sc_off: usize, r: usize, gpr: usize, x: &[f32]) -> f32 {
    let mut acc = 0f32;
    for gi in 0..gpr {
        let t = r * gpr + gi;
        let s = f16_to_f32(q1g_scale_bits(bytes, sc_off, t));
        let xg = &x[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE];
        let mut ga = 0f32;
        for (j, &b) in bytes[t * 4..t * 4 + 4].iter().enumerate() {
            for k in 0..8 {
                ga += (((b >> k) & 1) as f32 * 2.0 - 1.0) * xg[j * 8 + k];
            }
        }
        acc += ga * s;
    }
    acc
}

/// q1t per-row overlay locator. After the base (`base_len`) come
/// `[u32 row_ptr[rows+1]]` then `[(u16 col, f16 val)]` grouped by row (row
/// `r`'s entries are `[row_ptr[r], row_ptr[r+1])`). Returns
/// `(row_ptr offset, entries offset, present)`.
fn q1t_overlay(bytes: &[u8], base_len: usize, rows: usize) -> (usize, usize, bool) {
    let entries = base_len + (rows + 1) * 4;
    (base_len, entries, entries <= bytes.len())
}

/// Read `row_ptr[r]` from the overlay's prefix-sum table.
#[inline]
fn q1t_rowptr(bytes: &[u8], rp_off: usize, r: usize) -> usize {
    let o = rp_off + r * 4;
    u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as usize
}

/// Byte → the 5 ternary signs it packs `{−1,0,+1}` as f32, precomputed so
/// decoding a q1t code is a table load, not the base-3 divide/modulo per
/// weight (division is ~20–40× the cost of a load). Built at compile time.
const SIGN5: [[f32; 5]; 256] = {
    let mut lut = [[0.0f32; 5]; 256];
    let pow3 = [1u16, 3, 9, 27, 81];
    let mut byte = 0usize;
    while byte < 256 {
        let mut i = 0usize;
        while i < 5 {
            let code = (byte as u16 / pow3[i]) % 3;
            lut[byte][i] = if code == 1 {
                1.0
            } else if code == 2 {
                -1.0
            } else {
                0.0
            };
            i += 1;
        }
        byte += 1;
    }
    lut
};

/// Same table, as i8 signs — the operand for the int8 SDOT base kernel.
const SIGN5_I8: [[i8; 5]; 256] = {
    let mut lut = [[0i8; 5]; 256];
    let pow3 = [1u16, 3, 9, 27, 81];
    let mut byte = 0usize;
    while byte < 256 {
        let mut i = 0usize;
        while i < 5 {
            let code = (byte as u16 / pow3[i]) % 3;
            lut[byte][i] = if code == 1 {
                1
            } else if code == 2 {
                -1
            } else {
                0
            };
            i += 1;
        }
        byte += 1;
    }
    lut
};

/// The same 5 i8 signs packed into a u64 (`[s0 s1 s2 s3 s4 0 0 0]`, LE) so the
/// group unpack is 7 unaligned u64 stores at offsets 0,5,10,…,30 instead of
/// six 5-byte copies + LUT indexing — each store's trailing zeros are fixed by
/// the next store, and the last one runs 6 B past the 32nd weight (the unpack
/// buffer is padded to 40). This is the decode/prefill hot inner op.
const SIGN5_U64: [u64; 256] = {
    let mut lut = [0u64; 256];
    let pow3 = [1u16, 3, 9, 27, 81];
    let mut byte = 0usize;
    while byte < 256 {
        let mut v = 0u64;
        let mut i = 0usize;
        while i < 5 {
            let code = (byte as u16 / pow3[i]) % 3;
            let s: u8 = if code == 1 {
                1
            } else if code == 2 {
                0xFF
            } else {
                0
            };
            v |= (s as u64) << (i * 8);
            i += 1;
        }
        lut[byte] = v;
        byte += 1;
    }
    lut
};

/// Ternary base weight at `(row r, col j)` = `sign(code)·s_group`. Used to add
/// back activation-outlier columns, whose `x` was zeroed for the int8 bulk dot
/// (`split_act`). At a weight-outlier position the code is 0, so this is 0 and
/// the overlay correction owns that column — no double counting.
#[inline]
fn q1t_base_weight(bytes: &[u8], r: usize, gpr: usize, j: usize) -> f32 {
    const TILE: usize = cortiq_core::quant::Q1T_TILE;
    let off = (r * gpr + j / GROUP_SIZE) * TILE;
    let s = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
    let within = j % GROUP_SIZE;
    SIGN5[bytes[off + 2 + within / 5] as usize][within % 5] * s
}

/// One 32-group int8 dot via two SDOTs. Bit-exact vs the scalar i8 sum
/// (integer accumulation is order-independent).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn sdot32_i8(w: *const i8, x: *const i8) -> i32 {
    // SAFETY: caller guarantees 32 readable i8 at each pointer.
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let w0 = vld1q_s8(w);
        let w1 = vld1q_s8(w.add(16));
        let x0 = vld1q_s8(x);
        let x1 = vld1q_s8(x.add(16));
        let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
        asm!(
            "sdot {a0:v}.4s, {w0:v}.16b, {x0:v}.16b",
            "sdot {a1:v}.4s, {w1:v}.16b, {x1:v}.16b",
            a0 = inout(vreg) a0, a1 = inout(vreg) a1,
            w0 = in(vreg) w0, x0 = in(vreg) x0, w1 = in(vreg) w1, x1 = in(vreg) x1,
            options(pure, nomem, nostack),
        );
        vaddvq_s32(vaddq_s32(a0, a1))
    }
}

/// One 32-group int8 dot via AVX2: signed·signed as `maddubs(|w|, sign(x,w))`
/// then `madd` and a horizontal reduce (the same idiom as `dot_q4t_row_avx2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn i8dot32_avx2(w: *const i8, x: *const i8) -> i32 {
    // SAFETY: caller guarantees 32 readable i8 at each pointer.
    unsafe {
        use core::arch::x86_64::*;
        let wv = _mm256_loadu_si256(w as *const __m256i);
        let xv = _mm256_loadu_si256(x as *const __m256i);
        let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv));
        let d = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
        let hi128 = _mm256_extracti128_si256::<1>(d);
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(d), hi128);
        let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
        _mm_cvtsi128_si32(s32)
    }
}

/// Unpack one q1t group's base-3 codes into 32 i8 signs via 7 unaligned u64
/// stores (see `SIGN5_U64`). `dst` MUST have ≥ 40 bytes: the 7th store writes
/// `dst[30..38]`. Stores go in order so each one's trailing zeros are
/// overwritten by the next; the final 6 padding bytes are unused by the dot.
#[inline]
fn q1t_unpack_group_i8(codes: *const u8, dst: &mut [i8]) {
    debug_assert!(dst.len() >= 40);
    // SAFETY: codes points at 7 readable bytes; dst has ≥ 40 bytes so every
    // 8-byte store at offset bi*5 (bi ≤ 6 → ≤ 30) stays in bounds.
    unsafe {
        let p = dst.as_mut_ptr();
        for bi in 0..7 {
            core::ptr::write_unaligned(
                p.add(bi * 5) as *mut u64,
                SIGN5_U64[*codes.add(bi) as usize],
            );
        }
    }
}

/// One 32-group int8 dot, arch-dispatched (the matmat inner loop, where the
/// row's signs are unpacked once and dotted against every batch input).
/// Callers are gated by `a8w8_enabled()`, so the target-feature arms are
/// reachable; the scalar arm is a non-SIMD-arch fallback.
#[inline]
fn q1t_i8dot32(w: *const i8, x: *const i8) -> i32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return sdot32_i8(w, x);
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        return i8dot32_avx2(w, x);
    }
    #[allow(unreachable_code)]
    unsafe {
        let mut s = 0i32;
        for k in 0..GROUP_SIZE {
            s += *w.add(k) as i32 * *x.add(k) as i32;
        }
        s
    }
}

#[inline]
unsafe fn q1t_unpack_reg_u64s(codes: *const u8) -> (u64, u64, u64, u64) {
    let (s0, s1, s2, s3, s4, s5, s6) = unsafe {
        (
            SIGN5_U64[*codes as usize],
            SIGN5_U64[*codes.add(1) as usize],
            SIGN5_U64[*codes.add(2) as usize],
            SIGN5_U64[*codes.add(3) as usize],
            SIGN5_U64[*codes.add(4) as usize],
            SIGN5_U64[*codes.add(5) as usize],
            SIGN5_U64[*codes.add(6) as usize],
        )
    };

    let u0 = s0 | (s1 << 40);
    let u1 = (s1 >> 24) | (s2 << 16) | (s3 << 56);
    let u2 = (s3 >> 8) | (s4 << 32);
    let u3 = (s4 >> 32) | (s5 << 8) | (s6 << 48);

    (u0, u1, u2, u3)
}

/// One q1t row's int8 base dot: `Σ_group s·dot(signs, xq)` (before the shared
/// `sx`). Direct register unpacking (zero stack stores/loads, no STLF stalls).
/// ARM SDOT.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q1t_dot_row_sdot(bytes: &[u8], r: usize, gpr: usize, xq: &[i8]) -> f32 {
    use core::arch::aarch64::*;
    use core::arch::asm;
    unsafe {
        const TILE: usize = cortiq_core::quant::Q1T_TILE;
        let mut acc = 0f32;
        let bytes_ptr = bytes.as_ptr();
        let xq_ptr = xq.as_ptr();
        let row_off = r * gpr * TILE;

        let gpr2 = gpr & !1;
        let mut gi = 0;
        while gi < gpr2 {
            let off0 = row_off + gi * TILE;
            let off1 = off0 + TILE;
            let s0 = f16_to_f32(u16::from_le_bytes([
                *bytes_ptr.add(off0),
                *bytes_ptr.add(off0 + 1),
            ]));
            let s1 = f16_to_f32(u16::from_le_bytes([
                *bytes_ptr.add(off1),
                *bytes_ptr.add(off1 + 1),
            ]));

            let (u0_0, u1_0, u2_0, u3_0) = q1t_unpack_reg_u64s(bytes_ptr.add(off0 + 2));
            let (u0_1, u1_1, u2_1, u3_1) = q1t_unpack_reg_u64s(bytes_ptr.add(off1 + 2));

            let w0_0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u0_0), vcreate_u64(u1_0)));
            let w1_0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u2_0), vcreate_u64(u3_0)));
            let w0_1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u0_1), vcreate_u64(u1_1)));
            let w1_1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u2_1), vcreate_u64(u3_1)));

            let x0_0 = vld1q_s8(xq_ptr.add(gi * GROUP_SIZE));
            let x1_0 = vld1q_s8(xq_ptr.add(gi * GROUP_SIZE + 16));
            let x0_1 = vld1q_s8(xq_ptr.add((gi + 1) * GROUP_SIZE));
            let x1_1 = vld1q_s8(xq_ptr.add((gi + 1) * GROUP_SIZE + 16));

            let (mut a0_0, mut a1_0) = (vdupq_n_s32(0), vdupq_n_s32(0));
            let (mut a0_1, mut a1_1) = (vdupq_n_s32(0), vdupq_n_s32(0));
            asm!(
                "sdot {a0_0:v}.4s, {w0_0:v}.16b, {x0_0:v}.16b",
                "sdot {a1_0:v}.4s, {w1_0:v}.16b, {x1_0:v}.16b",
                "sdot {a0_1:v}.4s, {w0_1:v}.16b, {x0_1:v}.16b",
                "sdot {a1_1:v}.4s, {w1_1:v}.16b, {x1_1:v}.16b",
                a0_0 = inout(vreg) a0_0, a1_0 = inout(vreg) a1_0,
                a0_1 = inout(vreg) a0_1, a1_1 = inout(vreg) a1_1,
                w0_0 = in(vreg) w0_0, x0_0 = in(vreg) x0_0, w1_0 = in(vreg) w1_0, x1_0 = in(vreg) x1_0,
                w0_1 = in(vreg) w0_1, x0_1 = in(vreg) x0_1, w1_1 = in(vreg) w1_1, x1_1 = in(vreg) x1_1,
                options(pure, nomem, nostack),
            );
            let d0 = vaddvq_s32(vaddq_s32(a0_0, a1_0));
            let d1 = vaddvq_s32(vaddq_s32(a0_1, a1_1));
            acc += d0 as f32 * s0 + d1 as f32 * s1;
            gi += 2;
        }

        if gi < gpr {
            let off = row_off + gi * TILE;
            let s = f16_to_f32(u16::from_le_bytes([
                *bytes_ptr.add(off),
                *bytes_ptr.add(off + 1),
            ]));
            let (u0, u1, u2, u3) = q1t_unpack_reg_u64s(bytes_ptr.add(off + 2));
            let w0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u0), vcreate_u64(u1)));
            let w1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u2), vcreate_u64(u3)));
            let x0 = vld1q_s8(xq_ptr.add(gi * GROUP_SIZE));
            let x1 = vld1q_s8(xq_ptr.add(gi * GROUP_SIZE + 16));
            let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
            asm!(
                "sdot {a0:v}.4s, {w0:v}.16b, {x0:v}.16b",
                "sdot {a1:v}.4s, {w1:v}.16b, {x1:v}.16b",
                a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                w0 = in(vreg) w0, x0 = in(vreg) x0, w1 = in(vreg) w1, x1 = in(vreg) x1,
                options(pure, nomem, nostack),
            );
            let d = vaddvq_s32(vaddq_s32(a0, a1));
            acc += d as f32 * s;
        }
        acc
    }
}

/// x86 AVX2 mirror of `q1t_dot_row_sdot` (maddubs int8 dot per group).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q1t_dot_row_avx2(bytes: &[u8], r: usize, gpr: usize, xq: &[i8]) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        const TILE: usize = cortiq_core::quant::Q1T_TILE;
        let mut acc = 0f32;
        let bytes_ptr = bytes.as_ptr();
        let xq_ptr = xq.as_ptr();
        let row_off = r * gpr * TILE;

        let ones = _mm256_set1_epi16(1);
        for gi in 0..gpr {
            let off = row_off + gi * TILE;
            let s = f16_to_f32(u16::from_le_bytes([
                *bytes_ptr.add(off),
                *bytes_ptr.add(off + 1),
            ]));
            let (u0, u1, u2, u3) = q1t_unpack_reg_u64s(bytes_ptr.add(off + 2));
            let wv = _mm256_set_epi64x(u3 as i64, u2 as i64, u1 as i64, u0 as i64);
            let xv = _mm256_loadu_si256(xq_ptr.add(gi * GROUP_SIZE) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv));
            let d256 = _mm256_madd_epi16(p16, ones);
            let d128 = _mm_add_epi32(
                _mm256_castsi256_si128(d256),
                _mm256_extracti128_si256(d256, 1),
            );
            let d64 = _mm_add_epi32(d128, _mm_shuffle_epi32(d128, 0xee));
            let d32 = _mm_cvtsi128_si32(_mm_add_epi32(d64, _mm_shuffle_epi32(d64, 0x55)));
            acc += d32 as f32 * s;
        }
        acc
    }
}

/// VNNI twin of `q1t_dot_row_avx2` (see `dpbusd_hsum`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn q1t_dot_row_vnni(bytes: &[u8], r: usize, gpr: usize, xq: &[i8]) -> f32 {
    use core::arch::x86_64::*;
    // SAFETY: same tile/xq contracts as `q1t_dot_row_avx2`.
    unsafe {
        const TILE: usize = cortiq_core::quant::Q1T_TILE;
        let mut acc = 0f32;
        let bytes_ptr = bytes.as_ptr();
        let xq_ptr = xq.as_ptr();
        let row_off = r * gpr * TILE;
        for gi in 0..gpr {
            let off = row_off + gi * TILE;
            let s = f16_to_f32(u16::from_le_bytes([
                *bytes_ptr.add(off),
                *bytes_ptr.add(off + 1),
            ]));
            let (u0, u1, u2, u3) = q1t_unpack_reg_u64s(bytes_ptr.add(off + 2));
            let wv = _mm256_set_epi64x(u3 as i64, u2 as i64, u1 as i64, u0 as i64);
            let xv = _mm256_loadu_si256(xq_ptr.add(gi * GROUP_SIZE) as *const __m256i);
            let d = dpbusd_hsum(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv));
            acc += d as f32 * s;
        }
        acc
    }
}

/// Per-row int8 base dot, dispatched once per row (matvec decode hot path).
/// Callers are gated by `a8w8_enabled()`, so the target-feature kernels are
/// reachable.
#[inline]
fn q1t_dot_row_i8(bytes: &[u8], r: usize, gpr: usize, xq: &[i8]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return q1t_dot_row_sdot(bytes, r, gpr, xq);
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if vnni_tiles_enabled() {
            return q1t_dot_row_vnni(bytes, r, gpr, xq);
        }
        return q1t_dot_row_avx2(bytes, r, gpr, xq);
    }
    #[allow(unreachable_code)]
    {
        const TILE: usize = cortiq_core::quant::Q1T_TILE;
        let mut acc = 0f32;
        let mut sg = [0i8; GROUP_SIZE + 8]; // +8 slack for the u64-store unpack
        for gi in 0..gpr {
            let off = (r * gpr + gi) * TILE;
            let s = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
            q1t_unpack_group_i8(bytes.as_ptr().wrapping_add(off + 2), &mut sg);
            let mut d = 0i32;
            for k in 0..GROUP_SIZE {
                d += sg[k] as i32 * xq[gi * GROUP_SIZE + k] as i32;
            }
            acc += d as f32 * s;
        }
        acc
    }
}

/// Σ over a row's outliers of `value·x[col]` — the correction that adds the
/// overlay's exact weights on top of the base dot. INVARIANT: the encoder
/// writes ternary code 0 at every outlier position (`quantize_q1t`), so the
/// base contributes nothing there and this is a plain `value·x`, not
/// `(value − base)·x` — no scattered per-outlier scale read. Row `r`'s entries
/// are the contiguous slice `[row_ptr[r], row_ptr[r+1])`, so no binary search.
fn q1t_row_outlier_correction(
    bytes: &[u8],
    r: usize,
    rp_off: usize,
    entries_off: usize,
    has_ov: bool,
    x: &[f32],
) -> f32 {
    if !has_ov {
        return 0.0;
    }
    let (c0, c1) = (
        q1t_rowptr(bytes, rp_off, r),
        q1t_rowptr(bytes, rp_off, r + 1),
    );
    let mut corr = 0f32;
    for p in c0..c1 {
        let e = entries_off + p * 4;
        let col = u16::from_le_bytes([bytes[e], bytes[e + 1]]) as usize;
        let val = f16_to_f32(u16::from_le_bytes([bytes[e + 2], bytes[e + 3]]));
        corr += val * x[col];
    }
    corr
}

/// Dequantize one q1t row into `buf[..cols]` via the sign LUT (no division),
/// then apply the row's outliers (its `[row_ptr[r], row_ptr[r+1])` slice).
/// Used by the batched (prefill) path where the decode amortizes over the batch.
fn q1t_dequant_row(
    bytes: &[u8],
    r: usize,
    gpr: usize,
    rp_off: usize,
    entries_off: usize,
    has_ov: bool,
    buf: &mut [f32],
) {
    const TILE: usize = cortiq_core::quant::Q1T_TILE;
    for g in 0..gpr {
        let off = (r * gpr + g) * TILE;
        let s = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        let codes = &bytes[off + 2..off + TILE];
        let bc = g * GROUP_SIZE;
        // 6 full bytes (30 codes) + a 7th byte holding the last 2.
        for bi in 0..6 {
            let lut = &SIGN5[codes[bi] as usize];
            let d = &mut buf[bc + bi * 5..bc + bi * 5 + 5];
            for i in 0..5 {
                d[i] = lut[i] * s;
            }
        }
        let lut = &SIGN5[codes[6] as usize];
        buf[bc + 30] = lut[0] * s;
        buf[bc + 31] = lut[1] * s;
    }
    if !has_ov {
        return;
    }
    let (c0, c1) = (
        q1t_rowptr(bytes, rp_off, r),
        q1t_rowptr(bytes, rp_off, r + 1),
    );
    for p in c0..c1 {
        let e = entries_off + p * 4;
        let col = u16::from_le_bytes([bytes[e], bytes[e + 1]]) as usize;
        buf[col] = f16_to_f32(u16::from_le_bytes([bytes[e + 2], bytes[e + 3]]));
    }
}

/// Add the sparse outlier overlay onto a base dot already in `out` (the GPU
/// computes the ternary base; the overlay stays on the CPU — its entries are
/// few and its per-row gather doesn't vectorize on the GPU). Row-parallel.
fn q1t_add_overlay(
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    const TILE: usize = cortiq_core::quant::Q1T_TILE;
    let gpr = cols / GROUP_SIZE;
    let (rp_off, ent_off, has_ov) = q1t_overlay(bytes, rows * gpr * TILE, rows);
    if !has_ov {
        return;
    }
    let out_addr = SendMut(out.as_mut_ptr());
    let run = move |start: usize, end: usize| {
        for r in start..end {
            let corr = q1t_row_outlier_correction(bytes, r, rp_off, ent_off, has_ov, x);
            // SAFETY: disjoint rows; add onto the base the GPU already wrote.
            unsafe { *out_addr.at(r) += corr };
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// Q1T row range via the A8W8 int8 path — shared activation split,
/// per-row: base SDOT dot + outlier correction + overlay.
#[allow(clippy::too_many_arguments)]
fn q1t_range_a8w8(
    bytes: &[u8],
    gpr: usize,
    rp_off: usize,
    ent_off: usize,
    has_ov: bool,
    act: &SplitAct,
    x: &[f32],
    out: SendMut,
    start: usize,
    end: usize,
) {
    for r in start..end {
        let mut acc = q1t_dot_row_i8(bytes, r, gpr, &act.xq) * act.sx;
        for &(j, xv) in &act.outliers {
            acc += q1t_base_weight(bytes, r, gpr, j) * xv;
        }
        acc += q1t_row_outlier_correction(bytes, r, rp_off, ent_off, has_ov, x);
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out.at(r) = acc };
    }
}

/// Q1T row range via the f32 path (no SDOT) — for matvec_many batched
/// dispatch when a8w8 is unavailable.
#[allow(clippy::too_many_arguments)]
fn q1t_range_f32_batch(
    bytes: &[u8],
    gpr: usize,
    rp_off: usize,
    ent_off: usize,
    has_ov: bool,
    x: &[f32],
    out: SendMut,
    start: usize,
    end: usize,
) {
    const TILE: usize = cortiq_core::quant::Q1T_TILE;
    let mut sg = [0f32; GROUP_SIZE];
    for r in start..end {
        let mut acc = 0f32;
        for g in 0..gpr {
            let off = (r * gpr + g) * TILE;
            let s = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
            let codes = &bytes[off + 2..off + TILE];
            let xg = &x[g * GROUP_SIZE..g * GROUP_SIZE + GROUP_SIZE];
            for bi in 0..6 {
                sg[bi * 5..bi * 5 + 5].copy_from_slice(&SIGN5[codes[bi] as usize]);
            }
            let lut = &SIGN5[codes[6] as usize];
            sg[30] = lut[0];
            sg[31] = lut[1];
            let mut gsum = 0f32;
            for k in 0..GROUP_SIZE {
                gsum += sg[k] * xg[k];
            }
            acc += s * gsum;
        }
        acc += q1t_row_outlier_correction(bytes, r, rp_off, ent_off, has_ov, x);
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out.at(r) = acc };
    }
}

/// Ternary (q1t) matvec — decode+dot straight from mmap, one group at a time:
/// no per-ROW buffer, no division (the sign LUT), and a tiny per-group sign
/// buffer so the 32-wide dot vectorizes. This is the decode hot path.
fn q1t_matvec(
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(out.len(), rows);
    const TILE: usize = cortiq_core::quant::Q1T_TILE;
    let gpr = cols / GROUP_SIZE;
    let (rp_off, ent_off, has_ov) = q1t_overlay(bytes, rows * gpr * TILE, rows);
    let out_addr = SendMut(out.as_mut_ptr());
    // int8 SDOT base dot (ARM dotprod): ~4× the f32 arithmetic. x → i8 once
    // (`split_act`), activation outliers added back exactly in f32, weight
    // overlay on top. ARM SDOT / x86 AVX2; CMF_SDOT=0 keeps the exact f32 path.
    if a8w8_enabled() {
        let act = split_act(x);
        let act = &act;
        let run = move |start: usize, end: usize| {
            for r in start..end {
                let mut acc = q1t_dot_row_i8(bytes, r, gpr, &act.xq) * act.sx;
                for &(j, xv) in &act.outliers {
                    acc += q1t_base_weight(bytes, r, gpr, j) * xv;
                }
                acc += q1t_row_outlier_correction(bytes, r, rp_off, ent_off, has_ov, x);
                // SAFETY: disjoint row ranges per worker.
                unsafe { *out_addr.at(r) = acc };
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = move |start: usize, end: usize| {
        // Per-group signs, unpacked contiguously so the dot below is a clean
        // 32-wide reduction the autovectorizer turns into f32x4 FMAs — the
        // 5-values-per-byte base-3 layout won't SIMD in place.
        let mut sg = [0f32; GROUP_SIZE];
        for r in start..end {
            let mut acc = 0f32;
            for g in 0..gpr {
                let off = (r * gpr + g) * TILE;
                let s = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
                let codes = &bytes[off + 2..off + TILE];
                let xg = &x[g * GROUP_SIZE..g * GROUP_SIZE + GROUP_SIZE];
                for bi in 0..6 {
                    sg[bi * 5..bi * 5 + 5].copy_from_slice(&SIGN5[codes[bi] as usize]);
                }
                let lut = &SIGN5[codes[6] as usize];
                sg[30] = lut[0];
                sg[31] = lut[1];
                let mut gsum = 0f32;
                for k in 0..GROUP_SIZE {
                    gsum += sg[k] * xg[k];
                }
                acc += s * gsum;
            }
            acc += q1t_row_outlier_correction(bytes, r, rp_off, ent_off, has_ov, x);
            unsafe { *out_addr.at(r) = acc };
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// Fused-pair twin of `q1t_dot_row_sdot`: ONE register unpack of the
/// ternary codes serves BOTH activation streams (the unpack chain is
/// the dominant per-row cost — MTP verify pairs paid it twice). Per
/// stream the group order and f32 accumulation match the single-row
/// kernel exactly, so pair == 2×matvec bit-for-bit.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q1t_dot_row_sdot2(bytes: &[u8], r: usize, gpr: usize, xa: &[i8], xb: &[i8]) -> [f32; 2] {
    use core::arch::aarch64::*;
    use core::arch::asm;
    // SAFETY: same slice-length contracts as `q1t_dot_row_sdot`, ×2.
    unsafe {
        const TILE: usize = cortiq_core::quant::Q1T_TILE;
        let bytes_ptr = bytes.as_ptr();
        let row_off = r * gpr * TILE;
        let xp = [xa.as_ptr(), xb.as_ptr()];
        let mut acc = [0f32; 2];
        macro_rules! sdot2 {
            ($w0:expr, $w1:expr, $x:expr) => {{
                let x0 = vld1q_s8($x);
                let x1 = vld1q_s8($x.add(16));
                let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
                asm!(
                    "sdot {a0:v}.4s, {w0:v}.16b, {x0:v}.16b",
                    "sdot {a1:v}.4s, {w1:v}.16b, {x1:v}.16b",
                    a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                    w0 = in(vreg) $w0, x0 = in(vreg) x0, w1 = in(vreg) $w1, x1 = in(vreg) x1,
                    options(pure, nomem, nostack),
                );
                vaddvq_s32(vaddq_s32(a0, a1))
            }};
        }
        let gpr2 = gpr & !1;
        let mut gi = 0;
        while gi < gpr2 {
            let off0 = row_off + gi * TILE;
            let off1 = off0 + TILE;
            let s0 = f16_to_f32(u16::from_le_bytes([
                *bytes_ptr.add(off0),
                *bytes_ptr.add(off0 + 1),
            ]));
            let s1 = f16_to_f32(u16::from_le_bytes([
                *bytes_ptr.add(off1),
                *bytes_ptr.add(off1 + 1),
            ]));
            let (u0_0, u1_0, u2_0, u3_0) = q1t_unpack_reg_u64s(bytes_ptr.add(off0 + 2));
            let (u0_1, u1_1, u2_1, u3_1) = q1t_unpack_reg_u64s(bytes_ptr.add(off1 + 2));
            let w0_0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u0_0), vcreate_u64(u1_0)));
            let w1_0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u2_0), vcreate_u64(u3_0)));
            let w0_1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u0_1), vcreate_u64(u1_1)));
            let w1_1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u2_1), vcreate_u64(u3_1)));
            for k in 0..2 {
                let d0 = sdot2!(w0_0, w1_0, xp[k].add(gi * GROUP_SIZE));
                let d1 = sdot2!(w0_1, w1_1, xp[k].add((gi + 1) * GROUP_SIZE));
                acc[k] += d0 as f32 * s0 + d1 as f32 * s1;
            }
            gi += 2;
        }
        if gi < gpr {
            let off = row_off + gi * TILE;
            let s = f16_to_f32(u16::from_le_bytes([
                *bytes_ptr.add(off),
                *bytes_ptr.add(off + 1),
            ]));
            let (u0, u1, u2, u3) = q1t_unpack_reg_u64s(bytes_ptr.add(off + 2));
            let w0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u0), vcreate_u64(u1)));
            let w1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(u2), vcreate_u64(u3)));
            for k in 0..2 {
                let d = sdot2!(w0, w1, xp[k].add(gi * GROUP_SIZE));
                acc[k] += d as f32 * s;
            }
        }
        acc
    }
}

/// Fused Q1T pair matvec: ONE pass over the rows serves both
/// activation streams — on ARM the ternary register unpack happens
/// once per tile pair (`q1t_dot_row_sdot2`); elsewhere the second dot
/// rides the row's L1-warm tile bytes. Per stream the math matches
/// `q1t_matvec` exactly.
fn q1t_matvec2(
    bytes: &[u8],
    x1: &[f32],
    x2: &[f32],
    rows: usize,
    cols: usize,
    o1: &mut [f32],
    o2: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(o1.len(), rows);
    debug_assert_eq!(o2.len(), rows);
    const TILE: usize = cortiq_core::quant::Q1T_TILE;
    let gpr = cols / GROUP_SIZE;
    let (rp_off, ent_off, has_ov) = q1t_overlay(bytes, rows * gpr * TILE, rows);
    let out1 = SendMut(o1.as_mut_ptr());
    let out2 = SendMut(o2.as_mut_ptr());
    if a8w8_enabled() {
        let a1 = split_act(x1);
        let a2 = split_act(x2);
        let (a1, a2) = (&a1, &a2);
        let run = move |start: usize, end: usize| {
            for r in start..end {
                #[cfg(target_arch = "aarch64")]
                // a8w8 on aarch64 ⇔ sdot_enabled(), so the kernel's
                // target features are present.
                let ds = unsafe { q1t_dot_row_sdot2(bytes, r, gpr, &a1.xq, &a2.xq) };
                #[cfg(not(target_arch = "aarch64"))]
                let ds = [
                    q1t_dot_row_i8(bytes, r, gpr, &a1.xq),
                    q1t_dot_row_i8(bytes, r, gpr, &a2.xq),
                ];
                let mut acc1 = ds[0] * a1.sx;
                for &(j, xv) in &a1.outliers {
                    acc1 += q1t_base_weight(bytes, r, gpr, j) * xv;
                }
                acc1 += q1t_row_outlier_correction(bytes, r, rp_off, ent_off, has_ov, x1);
                let mut acc2 = ds[1] * a2.sx;
                for &(j, xv) in &a2.outliers {
                    acc2 += q1t_base_weight(bytes, r, gpr, j) * xv;
                }
                acc2 += q1t_row_outlier_correction(bytes, r, rp_off, ent_off, has_ov, x2);
                // SAFETY: disjoint row ranges per worker.
                unsafe {
                    *out1.at(r) = acc1;
                    *out2.at(r) = acc2;
                }
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = move |start: usize, end: usize| {
        // Exact path (CMF_SDOT=0): unpack the sign LUT once per group,
        // dot both streams — same op order per stream as `q1t_matvec`.
        let mut sg = [0f32; GROUP_SIZE];
        for r in start..end {
            let mut acc1 = 0f32;
            let mut acc2 = 0f32;
            for g in 0..gpr {
                let off = (r * gpr + g) * TILE;
                let s = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
                let codes = &bytes[off + 2..off + TILE];
                for bi in 0..6 {
                    sg[bi * 5..bi * 5 + 5].copy_from_slice(&SIGN5[codes[bi] as usize]);
                }
                let lut = &SIGN5[codes[6] as usize];
                sg[30] = lut[0];
                sg[31] = lut[1];
                let xg1 = &x1[g * GROUP_SIZE..g * GROUP_SIZE + GROUP_SIZE];
                let xg2 = &x2[g * GROUP_SIZE..g * GROUP_SIZE + GROUP_SIZE];
                let mut gsum1 = 0f32;
                for k in 0..GROUP_SIZE {
                    gsum1 += sg[k] * xg1[k];
                }
                acc1 += s * gsum1;
                let mut gsum2 = 0f32;
                for k in 0..GROUP_SIZE {
                    gsum2 += sg[k] * xg2[k];
                }
                acc2 += s * gsum2;
            }
            acc1 += q1t_row_outlier_correction(bytes, r, rp_off, ent_off, has_ov, x1);
            acc2 += q1t_row_outlier_correction(bytes, r, rp_off, ent_off, has_ov, x2);
            // SAFETY: disjoint row ranges per worker.
            unsafe {
                *out1.at(r) = acc1;
                *out2.at(r) = acc2;
            }
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// Ternary (q1t) matmat (prefill) — dequant each row once, dot the whole
/// batch against it (amortizes the per-row decode).
fn q1t_matmat(
    bytes: &[u8],
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(out.len(), b * rows);
    const TILE: usize = cortiq_core::quant::Q1T_TILE;
    let gpr = cols / GROUP_SIZE;
    let (rp_off, ent_off, has_ov) = q1t_overlay(bytes, rows * gpr * TILE, rows);
    let out_addr = SendMut(out.as_mut_ptr());
    // int8 prefill (ARM SDOT / x86 AVX2): quantize the B inputs once, unpack
    // each weight row's signs to i8 ONCE, then int8-dot against every input —
    // the row sign-decode amortizes over the whole batch. CMF_SDOT=0 → f32.
    if a8w8_enabled() {
        let acts: Vec<SplitAct> = (0..b)
            .map(|bi| split_act(&xs[bi * cols..(bi + 1) * cols]))
            .collect();
        let acts = &acts;
        let run = move |start: usize, end: usize| {
            let mut sg = vec![0i8; cols + 8]; // row signs, i8 (+8 unpack slack)
            let mut sc = vec![0f32; gpr]; // per-group scales
            let mut accs = vec![0f32; b]; // per-batch accumulators, reused per row
            for r in start..end {
                for g in 0..gpr {
                    let off = (r * gpr + g) * TILE;
                    sc[g] = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
                    q1t_unpack_group_i8(
                        bytes.as_ptr().wrapping_add(off + 2),
                        &mut sg[g * GROUP_SIZE..],
                    );
                }
                for bi in 0..b {
                    let act = &acts[bi];
                    let mut isum = 0f32;
                    for g in 0..gpr {
                        let d = q1t_i8dot32(
                            sg.as_ptr().wrapping_add(g * GROUP_SIZE),
                            act.xq.as_ptr().wrapping_add(g * GROUP_SIZE),
                        );
                        isum += d as f32 * sc[g];
                    }
                    let mut acc = isum * act.sx;
                    for &(j, xv) in &act.outliers {
                        acc += q1t_base_weight(bytes, r, gpr, j) * xv;
                    }
                    accs[bi] = acc;
                }
                // Overlay ONCE per row for the whole batch: read each (col, val)
                // from mmap a single time (was b× — the re-read dominated prefill)
                // and fan it out over the batch via the cached inputs.
                if has_ov {
                    let (c0, c1) = (
                        q1t_rowptr(bytes, rp_off, r),
                        q1t_rowptr(bytes, rp_off, r + 1),
                    );
                    for p in c0..c1 {
                        let e = ent_off + p * 4;
                        let col = u16::from_le_bytes([bytes[e], bytes[e + 1]]) as usize;
                        let val = f16_to_f32(u16::from_le_bytes([bytes[e + 2], bytes[e + 3]]));
                        for bi in 0..b {
                            accs[bi] += val * xs[bi * cols + col];
                        }
                    }
                }
                for bi in 0..b {
                    unsafe { *out_addr.at(bi * rows + r) = accs[bi] };
                }
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = move |start: usize, end: usize| {
        let mut buf = vec![0f32; cols];
        for r in start..end {
            q1t_dequant_row(bytes, r, gpr, rp_off, ent_off, has_ov, &mut buf);
            for bi in 0..b {
                let xr = &xs[bi * cols..(bi + 1) * cols];
                let mut acc = 0f32;
                for j in 0..cols {
                    acc += buf[j] * xr[j];
                }
                unsafe { *out_addr.at(bi * rows + r) = acc };
            }
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// q1-tile entry points of the binary drivers (the tests' handles; the
/// runtime goes through `QTensor::bin_w`).
#[cfg(test)]
fn q1_matvec(
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    bin_matvec(BinW::Q1(bytes), x, rows, cols, out, pool)
}

/// Binary-weight matvec (q1 or q1g): A8W8 rows with the shared group
/// sums, or the exact scalar walk under CMF_SDOT=0.
fn bin_matvec(w: BinW, x: &[f32], rows: usize, cols: usize, out: &mut [f32], pool: Option<&Pool>) {
    debug_assert_eq!(out.len(), rows);
    let gpr = cols / GROUP_SIZE;
    let out_addr = SendMut(out.as_mut_ptr());
    if a8w8_enabled() {
        let act = split_act(x);
        let gsum = q1_group_sums(&act.xq, gpr);
        let (act, gsum) = (&act, &gsum);
        let run =
            move |start: usize, end: usize| bin_range_a8w8(w, gpr, act, gsum, out_addr, start, end);
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = move |start: usize, end: usize| bin_range_f32(w, gpr, x, out_addr, start, end);
    dispatch_rows(pool, rows, &run);
}

/// Fused two-input q1 matvec (weights read once per pair).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn q1_matvec2(
    bytes: &[u8],
    x1: &[f32],
    x2: &[f32],
    rows: usize,
    cols: usize,
    o1: &mut [f32],
    o2: &mut [f32],
    pool: Option<&Pool>,
) {
    bin_matvec2(BinW::Q1(bytes), x1, x2, rows, cols, o1, o2, pool)
}

/// Fused two-input binary-weight matvec (q1 or q1g).
#[allow(clippy::too_many_arguments)]
fn bin_matvec2(
    w: BinW,
    x1: &[f32],
    x2: &[f32],
    rows: usize,
    cols: usize,
    o1: &mut [f32],
    o2: &mut [f32],
    pool: Option<&Pool>,
) {
    let gpr = cols / GROUP_SIZE;
    let p1 = SendMut(o1.as_mut_ptr());
    let p2 = SendMut(o2.as_mut_ptr());
    if a8w8_enabled() {
        let a1 = split_act(x1);
        let a2 = split_act(x2);
        let g1 = q1_group_sums(&a1.xq, gpr);
        let g2 = q1_group_sums(&a2.xq, gpr);
        let (a1, a2, g1, g2) = (&a1, &a2, &g1, &g2);
        let run = move |start: usize, end: usize| {
            for r in start..end {
                let mut v1 = w.dot_i8(r, gpr, &a1.xq, g1) * a1.sx;
                let mut v2 = w.dot_i8(r, gpr, &a2.xq, g2) * a2.sx;
                for &(j, xv) in &a1.outliers {
                    let (wv, s) = w.outlier(r, gpr, j);
                    v1 += wv * s * xv;
                }
                for &(j, xv) in &a2.outliers {
                    let (wv, s) = w.outlier(r, gpr, j);
                    v2 += wv * s * xv;
                }
                // SAFETY: disjoint row ranges per worker.
                unsafe {
                    *p1.at(r) = v1;
                    *p2.at(r) = v2;
                }
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = move |start: usize, end: usize| {
        for r in start..end {
            // SAFETY: disjoint row ranges per worker.
            unsafe {
                *p1.at(r) = w.row_exact(r, gpr, x1);
                *p2.at(r) = w.row_exact(r, gpr, x2);
            }
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// Batched q1 matmat: each row's tiles stream once per microbatch.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn q1_matmat(
    bytes: &[u8],
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    bin_matmat(BinW::Q1(bytes), xs_all, b, rows, cols, out, pool)
}

/// Batched binary-weight matmat (q1 or q1g).
#[allow(clippy::too_many_arguments)]
fn bin_matmat(
    w: BinW,
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(out.len(), b * rows);
    let gpr = cols / GROUP_SIZE;
    let out_addr = SendMut(out.as_mut_ptr());
    if a8w8_enabled() {
        let acts: Vec<(SplitAct, Vec<i32>)> = (0..b)
            .map(|bi| {
                let act = split_act(&xs_all[bi * cols..(bi + 1) * cols]);
                let gsum = q1_group_sums(&act.xq, gpr);
                (act, gsum)
            })
            .collect();
        let acts = &acts;
        #[cfg(target_arch = "x86_64")]
        let blocked_ok = avx2_enabled() && blocked_enabled();
        #[cfg(target_arch = "aarch64")]
        let blocked_ok = sdot_enabled() && blocked_enabled();
        let run = move |start: usize, end: usize| {
            for r in start..end {
                let mut bi = 0usize;
                // Blocked 1×4: the unpacked bit mask serves four
                // activation streams per group.
                #[cfg(target_arch = "aarch64")]
                if blocked_ok {
                    while bi + 4 <= acts.len() {
                        let xs = [
                            acts[bi].0.xq.as_slice(),
                            acts[bi + 1].0.xq.as_slice(),
                            acts[bi + 2].0.xq.as_slice(),
                            acts[bi + 3].0.xq.as_slice(),
                        ];
                        let gs = [
                            acts[bi].1.as_slice(),
                            acts[bi + 1].1.as_slice(),
                            acts[bi + 2].1.as_slice(),
                            acts[bi + 3].1.as_slice(),
                        ];
                        // SAFETY: blocked_ok checked SDOT.
                        let d = unsafe { w.dot_1x4_sdot(r, gpr, xs, gs) };
                        for k in 0..4 {
                            let (act, _) = &acts[bi + k];
                            let mut acc = d[k] * act.sx;
                            for &(j, xv) in &act.outliers {
                                let (wv, sc) = w.outlier(r, gpr, j);
                                acc += wv * sc * xv;
                            }
                            // SAFETY: disjoint (bi, r) cells per worker.
                            unsafe { *out_addr.at((bi + k) * rows + r) = acc };
                        }
                        bi += 4;
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if blocked_ok {
                    while bi + 4 <= acts.len() {
                        let xs = [
                            acts[bi].0.xq.as_slice(),
                            acts[bi + 1].0.xq.as_slice(),
                            acts[bi + 2].0.xq.as_slice(),
                            acts[bi + 3].0.xq.as_slice(),
                        ];
                        let gs = [
                            acts[bi].1.as_slice(),
                            acts[bi + 1].1.as_slice(),
                            acts[bi + 2].1.as_slice(),
                            acts[bi + 3].1.as_slice(),
                        ];
                        // SAFETY: blocked_ok checked AVX2.
                        let d = unsafe { w.dot_1x4_x86(r, gpr, xs, gs) };
                        for k in 0..4 {
                            let (act, _) = &acts[bi + k];
                            let mut acc = d[k] * act.sx;
                            for &(j, xv) in &act.outliers {
                                let (wv, sc) = w.outlier(r, gpr, j);
                                acc += wv * sc * xv;
                            }
                            // SAFETY: disjoint (bi, r) cells per worker.
                            unsafe { *out_addr.at((bi + k) * rows + r) = acc };
                        }
                        bi += 4;
                    }
                }
                while bi < acts.len() {
                    let (act, gsum) = &acts[bi];
                    let mut acc = w.dot_i8(r, gpr, &act.xq, gsum) * act.sx;
                    for &(j, xv) in &act.outliers {
                        let (wv, s) = w.outlier(r, gpr, j);
                        acc += wv * s * xv;
                    }
                    // SAFETY: disjoint (bi, r) cells per worker range.
                    unsafe { *out_addr.at(bi * rows + r) = acc };
                    bi += 1;
                }
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }
    let run = move |start: usize, end: usize| {
        for r in start..end {
            for bi in 0..b {
                let x = &xs_all[bi * cols..(bi + 1) * cols];
                // SAFETY: disjoint (bi, r) cells per worker range.
                unsafe { *out_addr.at(bi * rows + r) = w.row_exact(r, gpr, x) };
            }
        }
    };
    dispatch_rows(pool, rows, &run);
}

/// Fused q4_block matvec straight from the mapped bytes. SDOT path when
/// dotprod is available (port of vmfcore `dot_q4_block_sdot`, measured
/// +23% on q4 decode): nibbles → centered i8, int8×int8 `sdot` per
/// 32-group, exact outlier correction — the same A8W8 contract as q8.
/// `CMF_SDOT=0` keeps the exact scalar path.
fn q4matvec(
    bytes: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(out.len(), rows);
    let (packed, scales) = q4_split(bytes, rows, cols);
    let gpr = cols / GROUP_SIZE;
    let out_addr = SendMut(out.as_mut_ptr());

    if a8w8_enabled() {
        let act = split_act(x);
        let run = move |start: usize, end: usize| {
            q4_range_a8w8(packed, scales, gpr, cols, &act, out_addr, start, end)
        };
        dispatch_rows(pool, rows, &run);
        return;
    }

    let run =
        move |start: usize, end: usize| q4_range_f32(packed, scales, gpr, x, out_addr, start, end);
    dispatch_rows(pool, rows, &run);
}

/// One q4 row via the A8W8 int8 path — SDOT on ARM, AVX2 maddubs on
/// x86 (scalar fallback is unreachable: callers gate on a8w8_enabled).
#[inline]
#[allow(unreachable_code)]
/// One UNPACKED q4 row (centered i8 in `buf`) against four activation
/// streams: the 32-byte weight chunk and its abs() load once per group,
/// the per-group f16 scale decodes once — four maddubs+reduce chains
/// instead of four full (load, abs, dot) rounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4b_row_1x4_avx2(
    buf: &[u8],
    scales: &[u8],
    g0: usize,
    gpr: usize,
    xs: [&[i8]; 4],
) -> [f32; 4] {
    // SAFETY: callers uphold buffer contracts (buf.len() == gpr·32).
    unsafe {
        use core::arch::x86_64::*;
        let ones = _mm256_set1_epi16(1);
        let mut acc = [0f32; 4];
        for gi in 0..gpr {
            let s = f16_to_f32(u16::from_le_bytes([
                scales[(g0 + gi) * 2],
                scales[(g0 + gi) * 2 + 1],
            ]));
            let w = _mm256_loadu_si256(buf.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let aw = _mm256_abs_epi8(w);
            for (k, xq) in xs.iter().enumerate() {
                let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w));
                let d = _mm256_madd_epi16(p16, ones);
                let hi128 = _mm256_extracti128_si256::<1>(d);
                let s128 = _mm_add_epi32(_mm256_castsi256_si128(d), hi128);
                let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
                let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
                acc[k] += _mm_cvtsi128_si32(s32) as f32 * s;
            }
        }
        acc
    }
}

/// VNNI twin of `dot_q4b_row_1x4_avx2` (see `dpbusd_hsum`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4b_row_1x4_vnni(
    buf: &[u8],
    scales: &[u8],
    g0: usize,
    gpr: usize,
    xs: [&[i8]; 4],
) -> [f32; 4] {
    // SAFETY: callers uphold buffer contracts (buf.len() == gpr·32).
    unsafe {
        use core::arch::x86_64::*;
        let mut acc = [0f32; 4];
        for gi in 0..gpr {
            let s = f16_to_f32(u16::from_le_bytes([
                scales[(g0 + gi) * 2],
                scales[(g0 + gi) * 2 + 1],
            ]));
            let w = _mm256_loadu_si256(buf.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let aw = _mm256_abs_epi8(w);
            for (k, xq) in xs.iter().enumerate() {
                let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
                let d = dpbusd_hsum(aw, _mm256_sign_epi8(x, w));
                acc[k] += d as f32 * s;
            }
        }
        acc
    }
}

/// The vbit flavor of the blocked 1×4: the per-activation A8W8 scale
/// folds in PER GROUP as `(d·sx)·s` — bit-matching the single-matvec
/// accumulation order (the q4_block flavor applies sx once at the end,
/// matching ITS single path; the two conventions are historical and
/// each blocked leg must mirror its own).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4b_row_1x4_sx_avx2(
    buf: &[u8],
    scales: &[u8],
    g0: usize,
    gpr: usize,
    xs: [&[i8]; 4],
    sxs: [f32; 4],
) -> [f32; 4] {
    // SAFETY: callers uphold buffer contracts (buf.len() == gpr·32).
    unsafe {
        use core::arch::x86_64::*;
        let ones = _mm256_set1_epi16(1);
        let mut acc = [0f32; 4];
        for gi in 0..gpr {
            let s = f16_to_f32(u16::from_le_bytes([
                scales[(g0 + gi) * 2],
                scales[(g0 + gi) * 2 + 1],
            ]));
            let w = _mm256_loadu_si256(buf.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let aw = _mm256_abs_epi8(w);
            for (k, xq) in xs.iter().enumerate() {
                let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w));
                let d = _mm256_madd_epi16(p16, ones);
                let hi128 = _mm256_extracti128_si256::<1>(d);
                let s128 = _mm_add_epi32(_mm256_castsi256_si128(d), hi128);
                let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
                let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
                acc[k] += (_mm_cvtsi128_si32(s32) as f32 * sxs[k]) * s;
            }
        }
        acc
    }
}

/// VNNI twin of `dot_q4b_row_1x4_sx_avx2` (see `dpbusd_hsum`; the
/// per-group `(d·sx)·s` fold mirrors the vbit single path).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4b_row_1x4_sx_vnni(
    buf: &[u8],
    scales: &[u8],
    g0: usize,
    gpr: usize,
    xs: [&[i8]; 4],
    sxs: [f32; 4],
) -> [f32; 4] {
    // SAFETY: callers uphold buffer contracts (buf.len() == gpr·32).
    unsafe {
        use core::arch::x86_64::*;
        let mut acc = [0f32; 4];
        for gi in 0..gpr {
            let s = f16_to_f32(u16::from_le_bytes([
                scales[(g0 + gi) * 2],
                scales[(g0 + gi) * 2 + 1],
            ]));
            let w = _mm256_loadu_si256(buf.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let aw = _mm256_abs_epi8(w);
            for (k, xq) in xs.iter().enumerate() {
                let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
                let d = dpbusd_hsum(aw, _mm256_sign_epi8(x, w));
                acc[k] += (d as f32 * sxs[k]) * s;
            }
        }
        acc
    }
}

#[allow(unreachable_code)]
fn dot_q4_row_i8(packed: &[u8], scales: &[u8], g0: usize, gpr: usize, xq: &[i8]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_q4_row_sdot(packed, scales, g0, gpr, xq);
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        return dot_q4_row_avx2(packed, scales, g0, gpr, xq);
    }
    let mut acc = 0f32;
    for gi in 0..gpr {
        let g = g0 + gi;
        let s = f16_to_f32(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
        let mut d = 0i32;
        for (k, &b) in packed[g * 16..(g + 1) * 16].iter().enumerate() {
            d += ((b & 0x0F) as i32 - 8) * xq[gi * GROUP_SIZE + k * 2] as i32
                + (((b >> 4) & 0x0F) as i32 - 8) * xq[gi * GROUP_SIZE + k * 2 + 1] as i32;
        }
        acc += d as f32 * s;
    }
    acc
}

/// Two-activation q4 row via the A8W8 int8 path (see `dot_q4_row_i8`).
#[inline]
#[allow(unreachable_code)]
fn dot_q4_row_i8_2(
    packed: &[u8],
    scales: &[u8],
    g0: usize,
    gpr: usize,
    xq1: &[i8],
    xq2: &[i8],
) -> (f32, f32) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_q4_row_sdot2(packed, scales, g0, gpr, xq1, xq2);
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        return dot_q4_row_avx2_2(packed, scales, g0, gpr, xq1, xq2);
    }
    (
        dot_q4_row_i8(packed, scales, g0, gpr, xq1),
        dot_q4_row_i8(packed, scales, g0, gpr, xq2),
    )
}

/// One q4 row range via SDOT (kernel body of `q4matvec`, extracted so
/// multi-matrix jobs can drive it for several tensors in one dispatch).
#[allow(clippy::too_many_arguments)]
fn q4_range_a8w8(
    packed: &[u8],
    scales: &[u8],
    gpr: usize,
    cols: usize,
    act: &SplitAct,
    out: SendMut,
    start: usize,
    end: usize,
) {
    for r in start..end {
        let mut acc = dot_q4_row_i8(packed, scales, r * gpr, gpr, &act.xq) * act.sx;
        // xq is zeroed at outlier slots — add the exact terms.
        for &(j, xv) in &act.outliers {
            let flat = r * cols + j;
            let byte = packed[flat / 2];
            let nib = if flat & 1 == 0 {
                byte & 0x0F
            } else {
                byte >> 4
            };
            let s = f16_to_f32(u16::from_le_bytes([
                scales[(flat / GROUP_SIZE) * 2],
                scales[(flat / GROUP_SIZE) * 2 + 1],
            ]));
            acc += ((nib as i32 - 8) as f32) * s * xv;
        }
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out.at(r) = acc };
    }
}

/// Two-input q4 row range via the A8W8 int8 path — kernel body of
/// `q4matvec2`, extracted for pair multi-matrix jobs.
#[allow(clippy::too_many_arguments)]
fn q4_range2_a8w8(
    packed: &[u8],
    scales: &[u8],
    gpr: usize,
    cols: usize,
    a1: &SplitAct,
    a2: &SplitAct,
    p1: SendMut,
    p2: SendMut,
    start: usize,
    end: usize,
) {
    for r in start..end {
        let (s1, s2) = dot_q4_row_i8_2(packed, scales, r * gpr, gpr, &a1.xq, &a2.xq);
        let mut acc1 = s1 * a1.sx;
        let mut acc2 = s2 * a2.sx;
        // xq is zeroed at outlier slots — add the exact terms.
        let fix = |outliers: &[(usize, f32)], acc: &mut f32| {
            for &(j, xv) in outliers {
                let flat = r * cols + j;
                let byte = packed[flat / 2];
                let nib = if flat & 1 == 0 {
                    byte & 0x0F
                } else {
                    byte >> 4
                };
                let s = f16_to_f32(u16::from_le_bytes([
                    scales[(flat / GROUP_SIZE) * 2],
                    scales[(flat / GROUP_SIZE) * 2 + 1],
                ]));
                *acc += ((nib as i32 - 8) as f32) * s * xv;
            }
        };
        fix(&a1.outliers, &mut acc1);
        fix(&a2.outliers, &mut acc2);
        // SAFETY: disjoint row ranges per worker.
        unsafe {
            *p1.at(r) = acc1;
            *p2.at(r) = acc2;
        }
    }
}

/// Exact scalar q4 row range (same extraction, non-SDOT path).
fn q4_range_f32(
    packed: &[u8],
    scales: &[u8],
    gpr: usize,
    x: &[f32],
    out: SendMut,
    start: usize,
    end: usize,
) {
    for r in start..end {
        let mut acc = 0f32;
        for gi in 0..gpr {
            let g = r * gpr + gi;
            let s = f16_to_f32(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let pk = &packed[g * 16..(g + 1) * 16];
            let xg = &x[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE];
            let mut ga = 0f32;
            for (k, &b) in pk.iter().enumerate() {
                ga += ((b & 0x0F) as f32 - 8.0) * xg[k * 2]
                    + (((b >> 4) & 0x0F) as f32 - 8.0) * xg[k * 2 + 1];
            }
            acc += ga * s;
        }
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out.at(r) = acc };
    }
}

/// Fused two-input q4 matvec: nibbles are unpacked ONCE per group and
/// dotted against both activations (was: two full matvecs — double
/// weight traffic). Per-lane math matches `q4matvec` exactly.
#[allow(clippy::too_many_arguments)]
fn q4matvec2(
    bytes: &[u8],
    x1: &[f32],
    x2: &[f32],
    rows: usize,
    cols: usize,
    o1: &mut [f32],
    o2: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(o1.len(), rows);
    debug_assert_eq!(o2.len(), rows);
    let (packed, scales) = q4_split(bytes, rows, cols);
    let gpr = cols / GROUP_SIZE;

    if a8w8_enabled() {
        let a1 = split_act(x1);
        let a2 = split_act(x2);
        let p1 = SendMut(o1.as_mut_ptr());
        let p2 = SendMut(o2.as_mut_ptr());
        let run = move |start: usize, end: usize| {
            q4_range2_a8w8(packed, scales, gpr, cols, &a1, &a2, p1, p2, start, end)
        };
        dispatch_rows(pool, rows, &run);
        return;
    }

    let p1 = SendMut(o1.as_mut_ptr());
    let p2 = SendMut(o2.as_mut_ptr());
    let run = move |start: usize, end: usize| {
        q4_range2_f32(packed, scales, gpr, x1, x2, p1, p2, start, end)
    };
    dispatch_rows(pool, rows, &run);
}

/// Two-input exact scalar q4 row range (same extraction).
#[allow(clippy::too_many_arguments)]
fn q4_range2_f32(
    packed: &[u8],
    scales: &[u8],
    gpr: usize,
    x1: &[f32],
    x2: &[f32],
    p1: SendMut,
    p2: SendMut,
    start: usize,
    end: usize,
) {
    for r in start..end {
        let (mut acc1, mut acc2) = (0f32, 0f32);
        for gi in 0..gpr {
            let g = r * gpr + gi;
            let s = f16_to_f32(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let pk = &packed[g * 16..(g + 1) * 16];
            let x1g = &x1[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE];
            let x2g = &x2[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE];
            let (mut g1, mut g2) = (0f32, 0f32);
            for (k, &b) in pk.iter().enumerate() {
                let wl = (b & 0x0F) as f32 - 8.0;
                let wh = ((b >> 4) & 0x0F) as f32 - 8.0;
                g1 += wl * x1g[k * 2] + wh * x1g[k * 2 + 1];
                g2 += wl * x2g[k * 2] + wh * x2g[k * 2 + 1];
            }
            acc1 += g1 * s;
            acc2 += g2 * s;
        }
        // SAFETY: disjoint row ranges per worker.
        unsafe {
            *p1.at(r) = acc1;
            *p2.at(r) = acc2;
        }
    }
}

thread_local! {
    /// Per-worker decoded-row scratch for the batched q4/vbit kernels
    /// (centered i8 for SDOT, f32 for the exact/scalar paths).
    static ROW_I8: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    static ROW_F32: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Batched q4 matmat: each weight row is unpacked from the mmap ONCE
/// and dotted against ALL b activations (prefill used to fall back to b
/// full matvecs — b× weight traffic and b× nibble decode). Per-position
/// math matches `q4matvec` exactly: same group order, same accumulation.
/// `out` is row-major [b, rows] like `qmatmat`.
#[allow(clippy::too_many_arguments)]
fn q4matmat(
    bytes: &[u8],
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(xs_all.len(), b * cols);
    debug_assert_eq!(out.len(), b * rows);
    let (packed, scales) = q4_split(bytes, rows, cols);
    let gpr = cols / GROUP_SIZE;
    let gscale = |g: usize| f16_to_f32(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));

    if a8w8_enabled() {
        let acts: Vec<SplitAct> = (0..b)
            .map(|bi| split_act(&xs_all[bi * cols..(bi + 1) * cols]))
            .collect();
        let acts = &acts;
        let out_addr = SendMut(out.as_mut_ptr());
        let run = move |start: usize, end: usize| {
            ROW_I8.with(|rb| {
                let mut buf = rb.borrow_mut();
                buf.resize(cols, 0);
                for r in start..end {
                    // Unpack the row's nibbles to centered i8 once
                    // (element 2k = low nibble, 2k+1 = high — flat order,
                    // same as dot_q4_row_sdot's zip).
                    for gi in 0..gpr {
                        let g = r * gpr + gi;
                        for (k, &bt) in packed[g * 16..(g + 1) * 16].iter().enumerate() {
                            buf[gi * GROUP_SIZE + k * 2] = ((bt & 0x0F) as i32 - 8) as i8 as u8;
                            buf[gi * GROUP_SIZE + k * 2 + 1] =
                                (((bt >> 4) & 0x0F) as i32 - 8) as i8 as u8;
                        }
                    }
                    let mut bi = 0usize;
                    #[cfg(target_arch = "x86_64")]
                    if avx2_enabled() && blocked_enabled() {
                        while bi + 4 <= acts.len() {
                            let xs = [
                                acts[bi].xq.as_slice(),
                                acts[bi + 1].xq.as_slice(),
                                acts[bi + 2].xq.as_slice(),
                                acts[bi + 3].xq.as_slice(),
                            ];
                            let d = unsafe {
                                if vnni_tiles_enabled() {
                                    dot_q4b_row_1x4_vnni(&buf, scales, r * gpr, gpr, xs)
                                } else {
                                    dot_q4b_row_1x4_avx2(&buf, scales, r * gpr, gpr, xs)
                                }
                            };
                            for k in 0..4 {
                                let act = &acts[bi + k];
                                let mut acc = d[k] * act.sx;
                                for &(j, xv) in &act.outliers {
                                    acc += (buf[j] as i8) as f32
                                        * gscale((r * cols + j) / GROUP_SIZE)
                                        * xv;
                                }
                                // SAFETY: disjoint (bi, r) cells per worker.
                                unsafe { *out_addr.at((bi + k) * rows + r) = acc };
                            }
                            bi += 4;
                        }
                    }
                    while bi < acts.len() {
                        let act = &acts[bi];
                        let mut acc = 0f32;
                        for gi in 0..gpr {
                            let d = dot_i8_i8(
                                &buf[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE],
                                &act.xq[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE],
                            );
                            acc += d as f32 * gscale(r * gpr + gi);
                        }
                        acc *= act.sx;
                        // xq is zeroed at outlier slots — exact terms.
                        for &(j, xv) in &act.outliers {
                            acc += (buf[j] as i8) as f32 * gscale((r * cols + j) / GROUP_SIZE) * xv;
                        }
                        // SAFETY: disjoint (bi, r) cells per worker row range.
                        unsafe { *out_addr.at(bi * rows + r) = acc };
                        bi += 1;
                    }
                }
            })
        };
        dispatch_rows(pool, rows, &run);
        return;
    }

    let out_addr = SendMut(out.as_mut_ptr());
    let run = move |start: usize, end: usize| {
        ROW_F32.with(|rb| {
            let mut buf = rb.borrow_mut();
            buf.resize(cols, 0.0);
            for r in start..end {
                // Decode raw (nib − 8) values once; scales stay per-group
                // so the accumulation order matches q4matvec bit-for-bit.
                for gi in 0..gpr {
                    let g = r * gpr + gi;
                    for (k, &bt) in packed[g * 16..(g + 1) * 16].iter().enumerate() {
                        buf[gi * GROUP_SIZE + k * 2] = (bt & 0x0F) as f32 - 8.0;
                        buf[gi * GROUP_SIZE + k * 2 + 1] = ((bt >> 4) & 0x0F) as f32 - 8.0;
                    }
                }
                for bi in 0..b {
                    let x = &xs_all[bi * cols..(bi + 1) * cols];
                    let mut acc = 0f32;
                    for gi in 0..gpr {
                        let mut ga = 0f32;
                        // Pairwise (lo + hi) addition, matching
                        // q4matvec's `ga += lo·x + hi·x` shape exactly —
                        // a flat one-per-element loop rounds differently
                        // and broke bit-parity on the scalar (x86) path.
                        for k in 0..GROUP_SIZE / 2 {
                            let e = gi * GROUP_SIZE + k * 2;
                            ga += buf[e] * x[e] + buf[e + 1] * x[e + 1];
                        }
                        acc += ga * gscale(r * gpr + gi);
                    }
                    // SAFETY: disjoint (bi, r) cells per worker row range.
                    unsafe { *out_addr.at(bi * rows + r) = acc };
                }
            }
        })
    };
    dispatch_rows(pool, rows, &run);
}

/// Batched vbit matmat: each variable-bit row is decoded from the mmap
/// ONCE for the whole microbatch. Same per-position math as
/// `vbitmatvec` (SDOT A8W8 with exact outliers / exact f32 for b=8 rows
/// and the scalar path).
#[allow(clippy::too_many_arguments)]
fn vbitmatmat(
    bytes: &[u8],
    offsets: &[usize],
    xs_all: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(xs_all.len(), b * cols);
    debug_assert_eq!(out.len(), b * rows);
    debug_assert_eq!(offsets.len(), rows + 1);
    let ng = cols / GROUP_SIZE;
    let bits = &bytes[..rows];
    let sc_off = rows;
    let gscale = |r: usize, g: usize| {
        let so = (r * ng + g) * 2;
        f16_to_f32(u16::from_le_bytes([
            bytes[sc_off + so],
            bytes[sc_off + so + 1],
        ]))
    };

    // Decode row r's raw (u − L) values into `dst` (f32, unscaled).
    let decode_f32 = |r: usize, dst: &mut [f32]| {
        let bw = bits[r] as usize;
        let l = ((1i32 << (bw - 1)) - 1) as f32;
        let data = &bytes[offsets[r]..offsets[r + 1]];
        let (mut acc, mut nbits, mut idx) = (0u64, 0usize, 0usize);
        for d in dst.iter_mut() {
            while nbits < bw {
                acc = (acc << 8) | data[idx] as u64;
                idx += 1;
                nbits += 8;
            }
            let u = ((acc >> (nbits - bw)) & ((1u64 << bw) - 1)) as f32;
            nbits -= bw;
            *d = u - l;
        }
    };

    if a8w8_enabled() {
        let acts: Vec<SplitAct> = (0..b)
            .map(|bi| split_act(&xs_all[bi * cols..(bi + 1) * cols]))
            .collect();
        let acts = &acts;
        let out_addr = SendMut(out.as_mut_ptr());
        let run = move |start: usize, end: usize| {
            for r in start..end {
                let bw = bits[r] as usize;
                if bw == 8 {
                    // u−L reaches 128 → no i8 path; decode once, exact
                    // f32 dots for every position (same as vbitmatvec).
                    ROW_F32.with(|rb| {
                        let mut buf = rb.borrow_mut();
                        buf.resize(cols, 0.0);
                        decode_f32(r, &mut buf);
                        for bi in 0..b {
                            let x = &xs_all[bi * cols..(bi + 1) * cols];
                            let mut dot = 0f32;
                            for g in 0..ng {
                                let mut gd = 0f32;
                                for k in 0..GROUP_SIZE {
                                    gd += buf[g * GROUP_SIZE + k] * x[g * GROUP_SIZE + k];
                                }
                                dot += gd * gscale(r, g);
                            }
                            // SAFETY: disjoint (bi, r) cells per worker range.
                            unsafe { *out_addr.at(bi * rows + r) = dot };
                        }
                    });
                    continue;
                }
                let l = (1i32 << (bw - 1)) - 1;
                let data = &bytes[offsets[r]..offsets[r + 1]];
                ROW_I8.with(|rb| {
                    let mut buf = rb.borrow_mut();
                    buf.resize(cols, 0);
                    #[inline(always)]
                    fn fill<const B: usize>(data: &[u8], l: i32, buf: &mut [u8]) {
                        for (blk, chunk) in buf.chunks_exact_mut(8).enumerate() {
                            let u = unpack8::<B>(&data[blk * B..]);
                            for k in 0..8 {
                                chunk[k] = (u[k] - l) as i8 as u8;
                            }
                        }
                    }
                    match bw {
                        3 => fill::<3>(data, l, &mut buf),
                        4 => vbit_fill4(data, &mut buf),
                        5 => fill::<5>(data, l, &mut buf),
                        6 => fill::<6>(data, l, &mut buf),
                        _ => unreachable!("vbit bit-width {bw} (validated at load)"),
                    }
                    let mut bi = 0usize;
                    // The vbit scale table shares q4_block's layout
                    // (contiguous f16 per (row·ng + g)), so the same
                    // blocked 1×4 kernel serves the decoded row.
                    #[cfg(target_arch = "x86_64")]
                    if avx2_enabled() && blocked_enabled() {
                        while bi + 4 <= acts.len() {
                            let xs = [
                                acts[bi].xq.as_slice(),
                                acts[bi + 1].xq.as_slice(),
                                acts[bi + 2].xq.as_slice(),
                                acts[bi + 3].xq.as_slice(),
                            ];
                            let sxs = [
                                acts[bi].sx,
                                acts[bi + 1].sx,
                                acts[bi + 2].sx,
                                acts[bi + 3].sx,
                            ];
                            let d = unsafe {
                                if vnni_tiles_enabled() {
                                    dot_q4b_row_1x4_sx_vnni(
                                        &buf,
                                        &bytes[sc_off..],
                                        r * ng,
                                        ng,
                                        xs,
                                        sxs,
                                    )
                                } else {
                                    dot_q4b_row_1x4_sx_avx2(
                                        &buf,
                                        &bytes[sc_off..],
                                        r * ng,
                                        ng,
                                        xs,
                                        sxs,
                                    )
                                }
                            };
                            for k in 0..4 {
                                let act = &acts[bi + k];
                                let mut dot = d[k];
                                for &(j, xv) in &act.outliers {
                                    dot += (buf[j] as i8) as f32 * gscale(r, j / GROUP_SIZE) * xv;
                                }
                                // SAFETY: disjoint (bi, r) cells per worker.
                                unsafe { *out_addr.at((bi + k) * rows + r) = dot };
                            }
                            bi += 4;
                        }
                    }
                    while bi < acts.len() {
                        let act = &acts[bi];
                        let mut dot = 0f32;
                        for g in 0..ng {
                            let d = dot_i8_i8(
                                &buf[g * GROUP_SIZE..(g + 1) * GROUP_SIZE],
                                &act.xq[g * GROUP_SIZE..(g + 1) * GROUP_SIZE],
                            ) as f32
                                * act.sx;
                            dot += d * gscale(r, g);
                        }
                        for &(j, xv) in &act.outliers {
                            dot += (buf[j] as i8) as f32 * gscale(r, j / GROUP_SIZE) * xv;
                        }
                        // SAFETY: disjoint (bi, r) cells per worker range.
                        unsafe { *out_addr.at(bi * rows + r) = dot };
                        bi += 1;
                    }
                });
            }
        };
        dispatch_rows(pool, rows, &run);
        return;
    }

    let out_addr = SendMut(out.as_mut_ptr());
    let run = move |start: usize, end: usize| {
        ROW_F32.with(|rb| {
            let mut buf = rb.borrow_mut();
            buf.resize(cols, 0.0);
            for r in start..end {
                decode_f32(r, &mut buf);
                for bi in 0..b {
                    let x = &xs_all[bi * cols..(bi + 1) * cols];
                    let mut dot = 0f32;
                    for g in 0..ng {
                        let mut gd = 0f32;
                        for k in 0..GROUP_SIZE {
                            gd += buf[g * GROUP_SIZE + k] * x[g * GROUP_SIZE + k];
                        }
                        dot += gd * gscale(r, g);
                    }
                    // SAFETY: disjoint (bi, r) cells per worker range.
                    unsafe { *out_addr.at(bi * rows + r) = dot };
                }
            }
        })
    };
    dispatch_rows(pool, rows, &run);
}

/// Build a GPU batch job for a q8-family mapped tensor (primary
/// shard): prescaled input + directory coordinates. None → not
/// GPU-eligible, caller stays on the CPU.
pub(crate) fn gpu_batch_job<'a>(
    t: &'a QTensor,
    x: &[f32],
) -> Option<(std::sync::Arc<CmfModel>, crate::gpu::BatchJob<'a>)> {
    match t {
        QTensor::Mapped {
            model,
            idx,
            dtype: dt @ (TensorDtype::Q8Row | TensorDtype::Q8_2f),
            rows,
            cols,
            row_scale,
            col_field,
            ..
        } => Some((
            model.clone(),
            crate::gpu::BatchJob {
                idx: *idx,
                rows: *rows,
                cols: *cols,
                row_scale,
                xs: prescale(x, col_field, *dt).into_owned(),
                layout: crate::gpu::BatchLayout::Q8,
            },
        )),
        // q1: raw f32 activations, tile-embedded scales.
        QTensor::Mapped {
            model,
            idx,
            dtype: TensorDtype::Q1,
            rows,
            cols,
            ..
        } => Some((
            model.clone(),
            crate::gpu::BatchJob {
                idx: *idx,
                rows: *rows,
                cols: *cols,
                row_scale: &[],
                xs: x.to_vec(),
                layout: crate::gpu::BatchLayout::Q1,
            },
        )),
        // q1g: same raw-f32 contract, sign + scale planes.
        QTensor::Mapped {
            model,
            idx,
            dtype: TensorDtype::Q1G,
            rows,
            cols,
            ..
        } => Some((
            model.clone(),
            crate::gpu::BatchJob {
                idx: *idx,
                rows: *rows,
                cols: *cols,
                row_scale: &[],
                xs: x.to_vec(),
                layout: crate::gpu::BatchLayout::Q1g,
            },
        )),
        // q4_tiled / q4tp: raw f32 activations; the scales live in the
        // payload (inline tiles / row ladder), so row_scale stays empty.
        // The GDN projection batch already runs these layouts on Metal —
        // this arm lets the attention QKV batch reach the same kernels.
        QTensor::Mapped {
            model,
            idx,
            dtype: dt @ (TensorDtype::Q4Tiled | TensorDtype::Q4TiledP),
            rows,
            cols,
            ..
        } => Some((
            model.clone(),
            crate::gpu::BatchJob {
                idx: *idx,
                rows: *rows,
                cols: *cols,
                row_scale: &[],
                xs: x.to_vec(),
                layout: if *dt == TensorDtype::Q4Tiled {
                    crate::gpu::BatchLayout::Q4t
                } else {
                    crate::gpu::BatchLayout::Q4tp
                },
            },
        )),
        _ => None,
    }
}

thread_local! {
    static PRESCALE_BUF1: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    static PRESCALE_BUF2: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The input of an f16 matrix with the column factors set for a while, see
/// [`QTensor::set_columns`]; as it is when there are none.
fn f16_input<'a>(xs: &'a [f32], col_field: &[f32]) -> std::borrow::Cow<'a, [f32]> {
    if col_field.is_empty() {
        return std::borrow::Cow::Borrowed(xs);
    }
    xs.chunks(col_field.len()).flat_map(|x| x.iter().zip(col_field).map(|(a, c)| a * c)).collect()
}

pub(crate) fn prescale<'a>(
    x: &'a [f32],
    col_field: &[f32],
    dtype: TensorDtype,
) -> std::borrow::Cow<'a, [f32]> {
    if dtype == TensorDtype::Q8_2f {
        x.iter().zip(col_field).map(|(a, c)| a * c).collect()
    } else {
        std::borrow::Cow::Borrowed(x)
    }
}

/// θ col-field fold for q8_2f activations. Borrowed pass-through for
/// every other dtype, using thread-local buffers to eliminate per-matvec allocations.
pub(crate) fn prescale_with<R, F: FnOnce(&[f32]) -> R>(
    x: &[f32],
    col_field: &[f32],
    dtype: TensorDtype,
    buf_id: u8,
    f: F,
) -> R {
    if dtype == TensorDtype::Q8_2f {
        if buf_id == 1 {
            PRESCALE_BUF1.with(|b| {
                let mut buf = b.borrow_mut();
                buf.clear();
                buf.extend(x.iter().zip(col_field).map(|(a, c)| a * c));
                f(&buf)
            })
        } else {
            PRESCALE_BUF2.with(|b| {
                let mut buf = b.borrow_mut();
                buf.clear();
                buf.extend(x.iter().zip(col_field).map(|(a, c)| a * c));
                f(&buf)
            })
        }
    } else {
        f(x)
    }
}

// ───────────────────── x86-64 AVX2 kernels (roadmap этап 2) ─────────────────────

/// AVX2+FMA available? Default ON when the CPU supports both;
/// `CMF_AVX2=0` disables (falls back to the autovectorized loops).
#[cfg(target_arch = "x86_64")]
pub(crate) fn avx2_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CMF_AVX2").map(|v| v != "0").unwrap_or(true)
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    })
}

/// AVX2 A8W8 allowed? The quantized-activation contract is switched by
/// the SAME env as the ARM SDOT path: `CMF_SDOT=0` keeps exact kernels
/// (the golden-parity exact gate relies on it) — AVX2 f32 kernels stay
/// active either way, they are exact (regrouped sums only).
#[cfg(target_arch = "x86_64")]
fn avx2_a8w8_enabled() -> bool {
    if FLOAT_ACTIVATIONS.get() {
        return false;
    }
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        avx2_enabled() && std::env::var("CMF_SDOT").map(|v| v != "0").unwrap_or(true)
    })
}

thread_local! {
    static FULL_GPU_Q8: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Match the graph's full-device q8 projection precision on MiMo's host
/// tail. Does not enable the GPU or bypass a CPU-only/device-refusal gate.
pub(crate) fn enter_full_gpu_q8_scope() -> impl Drop {
    struct Restore(bool, std::marker::PhantomData<std::rc::Rc<()>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FULL_GPU_Q8.set(self.0);
        }
    }
    Restore(FULL_GPU_Q8.replace(true), std::marker::PhantomData)
}

thread_local! {
    static FLOAT_GEMM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with wide int8 products (`matmat`, 16 rows or more) as f32
/// GEMMs over dequantized weight blocks on x86 machines without AVX-512
/// VNNI (`host_gemm::q8_gemm`). Thread-local: the products of the calling
/// thread only. OmniVoice's masked steps enter it.
pub(crate) fn float_gemm_scope<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FLOAT_GEMM.set(self.0);
        }
    }
    let _restore = Restore(FLOAT_GEMM.replace(true));
    f()
}

/// `CMF_X86_SGEMM=0` keeps the int8 kernels inside `float_gemm_scope`
/// (A/B); VNNI machines keep them always.
#[cfg(target_arch = "x86_64")]
fn x86_float_gemm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CMF_X86_SGEMM").map(|v| v != "0").unwrap_or(true) && !avx512vnni_enabled()
    })
}

// Dynamic MiMo experts must not change activation precision when a cache
// fill moves them from CPU to GPU. Thread-local: only the cold-expert
// dispatch selects float kernels; concurrent pipelines keep their policy.
thread_local! {
    static FLOAT_ACTIVATIONS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Flint's released Q2/Q4 profiles are unusually sensitive to activation
/// quantization in the host-side attention path. With the normal A8W8
/// default, a short greedy decode can diverge after the first token even
/// though the selected-expert Metal path itself is unchanged. An Embryo file
/// carries a router fitted on the exact φ, which A8W8 moves by 4e-3, and its
/// CPU decode costs the same without it. Keep the reference float-activation
/// contract for both unless the operator has explicitly selected an
/// `CMF_SDOT` policy.
fn exact_cpu_default_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CMF_SDOT").is_none())
}

impl QTensor {
    #[inline]
    fn exact_cpu_default(&self) -> bool {
        !FLOAT_ACTIVATIONS.get()
            && exact_cpu_default_enabled()
            && matches!(
                self,
                Self::Mapped { model, dtype, .. } if *dtype != TensorDtype::F16 && matches!(model.header.arch.arch_name.as_str(), "flint" | "cortiq_embryo")
                    // Dory on q8 runs as fast on float activations and exact; on
                    // q4tp int8 is 4.7× on an M4 for 0.1 % of perplexity.
                    || (model.header.arch.arch_name == "dory" && *dtype == TensorDtype::Q8_2f)
            )
    }

    #[inline]
    fn any_exact_cpu_default(ts: &[&QTensor]) -> bool {
        ts.iter().any(|t| t.exact_cpu_default())
    }

    #[inline]
    fn any_exact_cpu_default_pairs(pairs: &[(&QTensor, &QTensor)]) -> bool {
        pairs
            .iter()
            .any(|(gate, up)| gate.exact_cpu_default() || up.exact_cpu_default())
    }
}

/// Run `f` with the exact float-activation contract on this thread: the
/// 4-bit and 8-bit kernels skip the int8 activation split (`CMF_SDOT=0`
/// semantics, scoped). For parity tests and diagnostics — e.g. an `mxfp4`
/// model then computes bit for bit what its dequantized f32 twin computes.
pub fn with_float_activations<R>(f: impl FnOnce() -> R) -> R {
    float_activations_scope(f)
}

/// Active on the current thread. `Pool` snapshots this with its job
/// descriptor and installs it on persistent workers, so a scoped quantized
/// matvec cannot accidentally choose a different kernel on a worker.
#[inline]
pub(crate) fn float_activations_active() -> bool {
    FLOAT_ACTIVATIONS.get()
}

/// Restores the current thread's float-activation state on drop. The `Rc`
/// marker deliberately keeps the guard on the thread that created it: this
/// policy is thread-local, not a portable capability.
pub(crate) struct FloatActivationsScope {
    previous: bool,
    _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Drop for FloatActivationsScope {
    fn drop(&mut self) {
        FLOAT_ACTIVATIONS.set(self.previous);
    }
}

#[inline]
pub(crate) fn enter_float_activations_scope() -> FloatActivationsScope {
    FloatActivationsScope {
        previous: FLOAT_ACTIVATIONS.replace(true),
        _not_send: std::marker::PhantomData,
    }
}

/// Run `f` with exact float activations (no A8W8 int8 activation
/// quantization in the quantized matvecs). The persistent row pool carries
/// this scope into a dispatched job and restores each worker afterwards.
/// Public for parity tests that compare the default kernels with the strict
/// ones in one process; `CMF_SDOT=0` is the process-wide equivalent.
#[doc(hidden)]
pub fn float_activations_scope<R>(f: impl FnOnce() -> R) -> R {
    let _scope = enter_float_activations_scope();
    f()
}

/// Row-exact batching: while set, the x86 batched kernels (`qmatmat`,
/// `q4tp_matmat`) compute every (weight row, token) cell with the
/// single-token kernel instead of the blocked 2×4 / 1×4 / 1×8 tiles, so a
/// token's result does not depend on the batch it rides in and equals its
/// matvec. On ARM `q4tp_matmat` keeps its 1×4 tile but in the matvec's
/// reduction order, and no q4tp batch takes the AMX or device GEMM. The
/// MiMo speculative verify holds it (`row_exact_scope`) — its accepted
/// rows must be the rows plain decode would have produced.
// Shared with pool workers, so overlapping requests must keep the mode
// enabled until the LAST scope leaves. Saving/restoring a global bool is
// incorrect when two threads enter and leave in a non-LIFO order.
static ROW_EXACT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn row_exact() -> bool {
    ROW_EXACT.load(std::sync::atomic::Ordering::Acquire) != 0
}

fn counted_row_exact_scope<R>(active: &std::sync::atomic::AtomicUsize, f: impl FnOnce() -> R) -> R {
    struct Restore<'a>(&'a std::sync::atomic::AtomicUsize);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
    }
    active.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    let _restore = Restore(active);
    f()
}

/// Run `f` with row-exact batching on (also released on unwind).
pub(crate) fn row_exact_scope<R>(f: impl FnOnce() -> R) -> R {
    counted_row_exact_scope(&ROW_EXACT, f)
}

/// A8W8 quantized-activation path available on THIS machine? One
/// switch across architectures: ARM dotprod (CMF_SDOT) or x86 AVX2
/// (CMF_AVX2 + the same CMF_SDOT exact-contract override).
#[inline]
pub(crate) fn a8w8_enabled() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        sdot_enabled()
    }
    #[cfg(target_arch = "x86_64")]
    {
        avx2_a8w8_enabled()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        false
    }
}

/// int8·int8 dot dispatch: SDOT on ARM; AVX-512 VNNI (vpdpbusd) or AVX2
/// maddubs on x86. Callers are gated by `a8w8_enabled()`.
#[inline]
#[allow(unreachable_code)]
fn dot_i8_i8(w: &[u8], xq: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_i8_sdot(w, xq);
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if avx512vnni_enabled() {
            return dot_i8_i8_vnni(w, xq);
        }
        return dot_i8_i8_avx2(w, xq);
    }
    w.iter()
        .zip(xq)
        .map(|(&a, &b)| (a as i8) as i32 * b as i32)
        .sum()
}

/// AVX-512 VNNI available? (F+BW+VL+VNNI; `CMF_AVX512=0` falls back to
/// AVX2.) VL matters: short 32-byte groups (q4/vbit) ride the 256-bit
/// `vpdpbusd` encoding.
#[cfg(target_arch = "x86_64")]
fn avx512vnni_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CMF_AVX512")
            .map(|v| v != "0")
            .unwrap_or(true)
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    })
}

/// Grouped-codec VNNI arms (the q4t/q4b/q1/q1t tile kernels): default
/// ON where AVX-512 VNNI exists (`CMF_VNNI_TILES=0` opt-out). Measured
/// on Ryzen 7950X (Zen4, 3 alternating process pairs, blocked GEMM
/// 4864×896 b=256): q4t 63→68 GF/s (+8%), q1 53→56 (+6%), q4b 72→75
/// (+4%) — consistent, no leg regressed. The tile kernels keep a
/// horizontal reduce per 32-weight group, so the `vpdpbusd` saving is
/// smaller than the long-dot q8 win (+13%), but it is real and free.
#[cfg(target_arch = "x86_64")]
fn vnni_tiles_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CMF_VNNI_TILES")
            .map(|v| v != "0")
            .unwrap_or(true)
            && avx512vnni_enabled()
    })
}

/// One 256-bit u8×i8 dot → i32 via `vpdpbusd` into a fresh accumulator
/// plus the same horizontal reduce the AVX2 kernels use. Products are
/// bounded (|w| ≤ 8 or ≤ 1), so maddubs never saturated — the i32 sum
/// is bit-identical to the maddubs+madd pair it replaces.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn dpbusd_hsum(aw: core::arch::x86_64::__m256i, xs: core::arch::x86_64::__m256i) -> i32 {
    // SAFETY: pure register math.
    unsafe {
        use core::arch::x86_64::*;
        let d = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw, xs);
        let hi128 = _mm256_extracti128_si256::<1>(d);
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(d), hi128);
        let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
        _mm_cvtsi128_si32(s32)
    }
}

/// int8·int8 via AVX-512 VNNI: `vpdpbusd` fuses the maddubs+madd+add
/// triple into one u8×i8 dot-accumulate. AVX-512 has no vpsignb, so the
/// |w|·sign(x,w) trick becomes |w| × (x negated where w<0) via a mask
/// subtract — w==0 lanes contribute 0 through |w|=0 either way.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_i8_i8_vnni(w: &[u8], xq: &[i8]) -> i32 {
    // SAFETY: callers uphold slice-length contracts (see call sites).
    unsafe {
        use core::arch::x86_64::*;
        let n = w.len();
        let mut j = 0usize;
        let mut total: i32;
        // 4 independent accumulators: vpdpbusd is its own loop-carried
        // dependency (~5-cycle latency) — a single-acc loop runs
        // latency-bound and LOSES to the AVX2 maddubs kernel, measured
        // on Granite Rapids.
        {
            #[inline(always)]
            unsafe fn step(
                w: *const u8,
                x: *const i8,
                acc: core::arch::x86_64::__m512i,
            ) -> core::arch::x86_64::__m512i {
                unsafe {
                    use core::arch::x86_64::*;
                    let wv = _mm512_loadu_si512(w as *const _);
                    let xv = _mm512_loadu_si512(x as *const _);
                    let aw = _mm512_abs_epi8(wv);
                    let neg = _mm512_movepi8_mask(wv);
                    let sx = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                    _mm512_dpbusd_epi32(acc, aw, sx)
                }
            }
            let (mut a0, mut a1, mut a2, mut a3) = (
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
            );
            while j + 256 <= n {
                a0 = step(w.as_ptr().add(j), xq.as_ptr().add(j), a0);
                a1 = step(w.as_ptr().add(j + 64), xq.as_ptr().add(j + 64), a1);
                a2 = step(w.as_ptr().add(j + 128), xq.as_ptr().add(j + 128), a2);
                a3 = step(w.as_ptr().add(j + 192), xq.as_ptr().add(j + 192), a3);
                j += 256;
            }
            while j + 64 <= n {
                a0 = step(w.as_ptr().add(j), xq.as_ptr().add(j), a0);
                j += 64;
            }
            let s01 = _mm512_add_epi32(a0, a1);
            let s23 = _mm512_add_epi32(a2, a3);
            total = _mm512_reduce_add_epi32(_mm512_add_epi32(s01, s23));
        }
        // 32-wide (q4/vbit groups are exactly 32 bytes).
        if j + 32 <= n {
            let wv = _mm256_loadu_si256(w.as_ptr().add(j) as *const __m256i);
            let xv = _mm256_loadu_si256(xq.as_ptr().add(j) as *const __m256i);
            let d = _mm256_dpbusd_epi32(
                _mm256_setzero_si256(),
                _mm256_abs_epi8(wv),
                _mm256_sign_epi8(xv, wv),
            );
            let hi128 = _mm256_extracti128_si256::<1>(d);
            let s128 = _mm_add_epi32(_mm256_castsi256_si128(d), hi128);
            let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
            let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
            total += _mm_cvtsi128_si32(s32);
            j += 32;
        }
        while j < n {
            total += (w[j] as i8) as i32 * xq[j] as i32;
            j += 1;
        }
        total
    }
}

/// `dot_i8_f32_avx2` for four activation streams over one i8 row: the row
/// is widened to f32 once for all four. Each stream keeps that kernel's two
/// accumulators, its reduction and its scalar tail, so every result is
/// bit-identical to the one-stream call.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_f32_avx2_x4(w: &[u8], xs: [&[f32]; 4]) -> [f32; 4] {
    // SAFETY: callers uphold slice-length contracts (every stream and the
    // row hold at least `xs[0].len()` values).
    unsafe {
        use core::arch::x86_64::*;
        let n = xs[0].len();
        let wp = w.as_ptr();
        let p = [xs[0].as_ptr(), xs[1].as_ptr(), xs[2].as_ptr(), xs[3].as_ptr()];
        let mut a0 = [_mm256_setzero_ps(); 4];
        let mut a1 = [_mm256_setzero_ps(); 4];
        let mut j = 0usize;
        while j + 16 <= n {
            let wb = _mm_loadu_si128(wp.add(j) as *const __m128i);
            let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wb));
            let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wb)));
            for k in 0..4 {
                a0[k] = _mm256_fmadd_ps(lo, _mm256_loadu_ps(p[k].add(j)), a0[k]);
                a1[k] = _mm256_fmadd_ps(hi, _mm256_loadu_ps(p[k].add(j + 8)), a1[k]);
            }
            j += 16;
        }
        let mut out = [0f32; 4];
        for k in 0..4 {
            let acc = _mm256_add_ps(a0[k], a1[k]);
            let hi128 = _mm256_extractf128_ps::<1>(acc);
            let s128 = _mm_add_ps(_mm256_castps256_ps128(acc), hi128);
            let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
            let s32 = _mm_add_ss(s64, _mm_shuffle_ps::<1>(s64, s64));
            let mut sum = _mm_cvtss_f32(s32);
            let mut t = j;
            while t < n {
                sum += (*wp.add(t) as i8) as f32 * *p[k].add(t);
                t += 1;
            }
            out[k] = sum;
        }
        out
    }
}

/// i8 row · f32 x via AVX2/FMA (x86 mirror of `dot_i8_f32_neon`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_f32_avx2(w: &[u8], x: &[f32]) -> f32 {
    // SAFETY: callers uphold slice-length contracts (see call sites).
    unsafe {
        use core::arch::x86_64::*;
        let n = x.len();
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut j = 0usize;
        while j + 16 <= n {
            let wb = _mm_loadu_si128(wp.add(j) as *const __m128i);
            let lo = _mm256_cvtepi8_epi32(wb);
            let hi = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wb));
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), _mm256_loadu_ps(xp.add(j)), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), _mm256_loadu_ps(xp.add(j + 8)), a1);
            j += 16;
        }
        let acc = _mm256_add_ps(a0, a1);
        let hi128 = _mm256_extractf128_ps::<1>(acc);
        let s128 = _mm_add_ps(_mm256_castps256_ps128(acc), hi128);
        let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        let s32 = _mm_add_ss(s64, _mm_shuffle_ps::<1>(s64, s64));
        let mut sum = _mm_cvtss_f32(s32);
        while j < n {
            sum += (*wp.add(j) as i8) as f32 * *xp.add(j);
            j += 1;
        }
        sum
    }
}

/// int8(weight)·int8(activation) → i32 via AVX2 maddubs — the x86
/// analogue of the SDOT A8W8 path. `maddubs` takes u8×i8, so the
/// standard sign trick applies: |w| × sign(x, w) ≡ w × x per lane.
/// Pair saturation is safe: |w|≤128, |x|≤127 → 2·128·127 < 32767.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i8_avx2(w: &[u8], xq: &[i8]) -> i32 {
    // SAFETY: callers uphold slice-length contracts (see call sites).
    unsafe {
        use core::arch::x86_64::*;
        let n = w.len();
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_si256();
        let mut j = 0usize;
        while j + 32 <= n {
            let wv = _mm256_loadu_si256(w.as_ptr().add(j) as *const __m256i);
            let xv = _mm256_loadu_si256(xq.as_ptr().add(j) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
            j += 32;
        }
        let hi128 = _mm256_extracti128_si256::<1>(acc);
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), hi128);
        let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
        let mut s = _mm_cvtsi128_si32(s32);
        while j < n {
            s += (w[j] as i8) as i32 * xq[j] as i32;
            j += 1;
        }
        s
    }
}

/// smmla 2×4: one instruction covers a 2-row × 2-activation × 8-deep
/// tile (32 MACs vs sdot's 16) — the weight pair loads once per 8-k
/// slice as a combined 2×8 register and meets two activation pairs.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn dot_i8_smmla_2x4(w0: &[u8], w1: &[u8], xs: [&[i8]; 4]) -> [[i32; 4]; 2] {
    // SAFETY: callers uphold slice-length contracts.
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let n = w0.len();
        let w0p = w0.as_ptr() as *const i8;
        let w1p = w1.as_ptr() as *const i8;
        // acc01 holds [c(r0,x0) c(r0,x1) c(r1,x0) c(r1,x1)]; acc23 the
        // same for x2/x3.
        let mut acc01 = vdupq_n_s32(0);
        let mut acc23 = vdupq_n_s32(0);
        let mut i = 0usize;
        while i + 8 <= n {
            let wa = vcombine_s8(vld1_s8(w0p.add(i)), vld1_s8(w1p.add(i)));
            let xb01 = vcombine_s8(
                vld1_s8(xs[0].as_ptr().add(i)),
                vld1_s8(xs[1].as_ptr().add(i)),
            );
            let xb23 = vcombine_s8(
                vld1_s8(xs[2].as_ptr().add(i)),
                vld1_s8(xs[3].as_ptr().add(i)),
            );
            asm!(
                "smmla {a01:v}.4s, {w:v}.16b, {x01:v}.16b",
                "smmla {a23:v}.4s, {w:v}.16b, {x23:v}.16b",
                a01 = inout(vreg) acc01, a23 = inout(vreg) acc23,
                w = in(vreg) wa, x01 = in(vreg) xb01, x23 = in(vreg) xb23,
                options(pure, nomem, nostack),
            );
            i += 8;
        }
        let mut out = [[0i32; 4]; 2];
        let a01: [i32; 4] = core::mem::transmute(acc01);
        let a23: [i32; 4] = core::mem::transmute(acc23);
        out[0][0] = a01[0];
        out[0][1] = a01[1];
        out[1][0] = a01[2];
        out[1][1] = a01[3];
        out[0][2] = a23[0];
        out[0][3] = a23[1];
        out[1][2] = a23[2];
        out[1][3] = a23[3];
        if i < n {
            for (k, x) in xs.iter().enumerate() {
                for j in i..n {
                    out[0][k] += (w0[j] as i8) as i32 * x[j] as i32;
                    out[1][k] += (w1[j] as i8) as i32 * x[j] as i32;
                }
            }
        }
        out
    }
}

/// ARM twin of the x86 blocked prefill GEMM: two weight rows stay in
/// registers across four activation streams, eight sdot accumulators.
/// (The per-row form re-read each W row once per activation.)
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i8_sdot_2x4(w0: &[u8], w1: &[u8], xs: [&[i8]; 4]) -> [[i32; 4]; 2] {
    // SAFETY: callers uphold slice-length contracts.
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let n = w0.len();
        let w0p = w0.as_ptr() as *const i8;
        let w1p = w1.as_ptr() as *const i8;
        let mut acc = [[vdupq_n_s32(0); 4]; 2];
        let mut i = 0usize;
        while i + 16 <= n {
            let wv0 = vld1q_s8(w0p.add(i));
            let wv1 = vld1q_s8(w1p.add(i));
            for (k, x) in xs.iter().enumerate() {
                let xv = vld1q_s8(x.as_ptr().add(i));
                let (mut a0, mut a1) = (acc[0][k], acc[1][k]);
                asm!(
                    "sdot {a0:v}.4s, {w0:v}.16b, {x:v}.16b",
                    "sdot {a1:v}.4s, {w1:v}.16b, {x:v}.16b",
                    a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                    w0 = in(vreg) wv0, w1 = in(vreg) wv1, x = in(vreg) xv,
                    options(pure, nomem, nostack),
                );
                acc[0][k] = a0;
                acc[1][k] = a1;
            }
            i += 16;
        }
        let mut out = [[0i32; 4]; 2];
        for r in 0..2 {
            for k in 0..4 {
                out[r][k] = vaddvq_s32(acc[r][k]);
            }
        }
        if i < n {
            for (k, x) in xs.iter().enumerate() {
                for j in i..n {
                    out[0][k] += (w0[j] as i8) as i32 * x[j] as i32;
                    out[1][k] += (w1[j] as i8) as i32 * x[j] as i32;
                }
            }
        }
        out
    }
}

/// Blocked 2 weight rows × 4 activations for the prefill GEMM
/// (roadmap P0: packed panels + multi-row accumulators). The two rows'
/// abs() live in registers across all four activation streams; the
/// sign-fixup is recomputed per pair (the price of the maddubs trick).
/// Returns raw i8·i8 dots; the caller applies scales and outliers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i8_avx2_2x4(w0: &[u8], w1: &[u8], xs: [&[i8]; 4]) -> [[i32; 4]; 2] {
    // SAFETY: callers uphold slice-length contracts.
    unsafe {
        use core::arch::x86_64::*;
        let n = w0.len();
        let ones = _mm256_set1_epi16(1);
        let mut acc = [[_mm256_setzero_si256(); 4]; 2];
        let mut j = 0usize;
        while j + 32 <= n {
            let wv0 = _mm256_loadu_si256(w0.as_ptr().add(j) as *const __m256i);
            let wv1 = _mm256_loadu_si256(w1.as_ptr().add(j) as *const __m256i);
            let aw0 = _mm256_abs_epi8(wv0);
            let aw1 = _mm256_abs_epi8(wv1);
            for (k, x) in xs.iter().enumerate() {
                let xv = _mm256_loadu_si256(x.as_ptr().add(j) as *const __m256i);
                let p0 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xv, wv0));
                acc[0][k] = _mm256_add_epi32(acc[0][k], _mm256_madd_epi16(p0, ones));
                let p1 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xv, wv1));
                acc[1][k] = _mm256_add_epi32(acc[1][k], _mm256_madd_epi16(p1, ones));
            }
            j += 32;
        }
        let mut out = [[0i32; 4]; 2];
        for r in 0..2 {
            for k in 0..4 {
                let a = acc[r][k];
                let hi128 = _mm256_extracti128_si256::<1>(a);
                let s128 = _mm_add_epi32(_mm256_castsi256_si128(a), hi128);
                let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
                let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
                out[r][k] = _mm_cvtsi128_si32(s32);
            }
        }
        if j < n {
            for (k, x) in xs.iter().enumerate() {
                for i in j..n {
                    out[0][k] += (w0[i] as i8) as i32 * x[i] as i32;
                    out[1][k] += (w1[i] as i8) as i32 * x[i] as i32;
                }
            }
        }
        out
    }
}

/// AVX2/VNNI q8 row dot with exact outlier correction (x86 mirror of
/// `row_dot_sdot` — same A8W8 contract). With AVX-512 VNNI the row goes
/// through the bias trick: Σ(w+128)·x via pure `vpdpbusd` (no per-lane
/// sign fixups), corrected by −128·Σx with Σx precomputed per split.
#[cfg(target_arch = "x86_64")]
#[inline]
fn row_dot_avx2(row: &[u8], act: &SplitAct) -> f32 {
    let dot = if avx512vnni_enabled() && row.len() >= 64 {
        (unsafe { dot_u8p128_i8_vnni(row, &act.xq) }) - 128 * act.xsum
    } else {
        unsafe { dot_i8_i8_avx2(row, &act.xq) }
    };
    let mut acc = dot as f32 * act.sx;
    for &(j, xv) in &act.outliers {
        acc += (row[j] as i8) as f32 * xv;
    }
    acc
}

/// Σ (w[i]+128)·x[i] via pure `vpdpbusd` — the caller subtracts
/// 128·Σx. Four independent accumulators (dpbusd is ~5-cycle latency;
/// a single-acc loop runs latency-bound, measured on Granite Rapids).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_u8p128_i8_vnni(w: &[u8], xq: &[i8]) -> i32 {
    // SAFETY: callers uphold slice-length contracts (see call sites).
    unsafe {
        use core::arch::x86_64::*;
        let n = w.len();
        let flip = _mm512_set1_epi8(-128); // XOR 0x80: i8 w → u8 (w+128)
        #[inline(always)]
        unsafe fn step(
            w: *const u8,
            x: *const i8,
            flip: core::arch::x86_64::__m512i,
            acc: core::arch::x86_64::__m512i,
        ) -> core::arch::x86_64::__m512i {
            unsafe {
                use core::arch::x86_64::*;
                let wv = _mm512_xor_si512(_mm512_loadu_si512(w as *const _), flip);
                _mm512_dpbusd_epi32(acc, wv, _mm512_loadu_si512(x as *const _))
            }
        }
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
        );
        let mut j = 0usize;
        while j + 256 <= n {
            a0 = step(w.as_ptr().add(j), xq.as_ptr().add(j), flip, a0);
            a1 = step(w.as_ptr().add(j + 64), xq.as_ptr().add(j + 64), flip, a1);
            a2 = step(w.as_ptr().add(j + 128), xq.as_ptr().add(j + 128), flip, a2);
            a3 = step(w.as_ptr().add(j + 192), xq.as_ptr().add(j + 192), flip, a3);
            j += 256;
        }
        while j + 64 <= n {
            a0 = step(w.as_ptr().add(j), xq.as_ptr().add(j), flip, a0);
            j += 64;
        }
        let mut total = _mm512_reduce_add_epi32(_mm512_add_epi32(
            _mm512_add_epi32(a0, a1),
            _mm512_add_epi32(a2, a3),
        ));
        // Scalar tail: (w as i8) + 128 ≡ (w as u8) ^ 0x80.
        while j < n {
            total += ((w[j] ^ 0x80) as i32) * xq[j] as i32;
            j += 1;
        }
        total
    }
}

/// One q4 row via AVX2: nibbles → centered i8 (unpacklo/hi restores the
/// writer's flat order, same as the NEON vzip pair), maddubs against
/// the pre-quantized activation group, × the group's f16 scale. Pair
/// saturation safe: |w|≤8, |x|≤127 → 2·8·127 ≪ 32767. Mirror of
/// `dot_q4_row_sdot`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4_row_avx2(packed: &[u8], scales: &[u8], g0: usize, gpr: usize, xq: &[i8]) -> f32 {
    // SAFETY: callers uphold slice-length contracts (16 packed bytes and
    // 2 scale bytes per group; xq.len() == gpr·GROUP_SIZE).
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi16(1);
        let mut acc = 0f32;
        for gi in 0..gpr {
            let g = g0 + gi;
            let s = f16_to_f32(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let b = _mm_loadu_si128(packed.as_ptr().add(g * 16) as *const __m128i);
            let lo = _mm_and_si128(b, lomask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(b), lomask);
            let w = _mm256_sub_epi8(
                _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)),
                eight,
            );
            let x = _mm256_loadu_si256(xq.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
            let d = _mm256_madd_epi16(p16, ones);
            let hi128 = _mm256_extracti128_si256::<1>(d);
            let s128 = _mm_add_epi32(_mm256_castsi256_si128(d), hi128);
            let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
            let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
            acc += _mm_cvtsi128_si32(s32) as f32 * s;
        }
        acc
    }
}

/// Two-activation q4 row via AVX2: nibbles unpacked ONCE per group,
/// both activations dotted against the same centered i8 register.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4_row_avx2_2(
    packed: &[u8],
    scales: &[u8],
    g0: usize,
    gpr: usize,
    xq1: &[i8],
    xq2: &[i8],
) -> (f32, f32) {
    // SAFETY: callers uphold slice-length contracts (see dot_q4_row_avx2).
    unsafe {
        use core::arch::x86_64::*;
        let lomask = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi16(1);
        let (mut acc1, mut acc2) = (0f32, 0f32);
        #[inline(always)]
        unsafe fn hsum(d: core::arch::x86_64::__m256i) -> i32 {
            unsafe {
                use core::arch::x86_64::*;
                let hi128 = _mm256_extracti128_si256::<1>(d);
                let s128 = _mm_add_epi32(_mm256_castsi256_si128(d), hi128);
                let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
                let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
                _mm_cvtsi128_si32(s32)
            }
        }
        for gi in 0..gpr {
            let g = g0 + gi;
            let s = f16_to_f32(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let b = _mm_loadu_si128(packed.as_ptr().add(g * 16) as *const __m128i);
            let lo = _mm_and_si128(b, lomask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(b), lomask);
            let w = _mm256_sub_epi8(
                _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)),
                eight,
            );
            let aw = _mm256_abs_epi8(w);
            let x1 = _mm256_loadu_si256(xq1.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let x2 = _mm256_loadu_si256(xq2.as_ptr().add(gi * GROUP_SIZE) as *const __m256i);
            let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x1, w)), ones);
            let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x2, w)), ones);
            acc1 += hsum(d1) as f32 * s;
            acc2 += hsum(d2) as f32 * s;
        }
        (acc1, acc2)
    }
}

/// One q8 row range via AVX2 (x86 mirror of `q8_range_sdot`).
#[cfg(target_arch = "x86_64")]
fn q8_range_avx2(
    q: &[u8],
    row_scale: &[f32],
    act: &SplitAct,
    cols: usize,
    out_addr: SendMut,
    start: usize,
    end: usize,
) {
    for o in start..end {
        let v = row_dot_avx2(&q[o * cols..(o + 1) * cols], act) * row_scale[o];
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out_addr.at(o) = v };
    }
}

/// Two-input q8 row range via AVX2 (x86 mirror of `q8_range2_sdot`).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn q8_range2_avx2(
    q: &[u8],
    row_scale: &[f32],
    a1: &SplitAct,
    a2: &SplitAct,
    cols: usize,
    p1: SendMut,
    p2: SendMut,
    start: usize,
    end: usize,
) {
    for o in start..end {
        let row = &q[o * cols..(o + 1) * cols];
        // SAFETY: disjoint row ranges per worker.
        unsafe {
            *p1.at(o) = row_dot_avx2(row, a1) * row_scale[o];
            *p2.at(o) = row_dot_avx2(row, a2) * row_scale[o];
        }
    }
}

// ───────────────────── A8W8 SDOT path (port of vmfcore, ×1.78 decode) ─────────────────────

/// ARMv8.6 i8mm (smmla): 32 int8 MACs per instruction vs sdot's 16 —
/// yet MEASURED 2.4× SLOWER than the blocked sdot on Apple silicon
/// (108 vs 264 GF/s): the on-the-fly vcombine packing and the two-
/// accumulator dependency chain swamp the MAC advantage, and Apple's
/// four SIMD pipes already keep sdot fed. OPT-IN (CMF_I8MM=1) for
/// field trials on Cortex-A710/X-class parts with two pipes, where the
/// balance may differ; a pre-interleaved weight layout (repack infra)
/// is the known path if it ever earns its keep.
#[cfg(target_arch = "aarch64")]
fn i8mm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CMF_I8MM").map(|v| v == "1").unwrap_or(false)
            && std::arch::is_aarch64_feature_detected!("i8mm")
    })
}

/// SDOT enabled? Default ON when the CPU has ARMv8.2 dotprod;
/// `CMF_SDOT=0` disables (falls back to i8×f32 NEON).
/// (On non-ARM release builds only the test tolerance switch calls it.)
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn sdot_enabled() -> bool {
    if FLOAT_ACTIVATIONS.get() {
        return false;
    }
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let want = std::env::var("CMF_SDOT").map(|v| v != "0").unwrap_or(true);
        if !want {
            return false;
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return true;
            }
            #[cfg(target_os = "android")]
            {
                if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
                    if cpuinfo.lines().any(|l| {
                        (l.starts_with("Features") || l.starts_with("features"))
                            && l.contains("asimddp")
                    }) {
                        return true;
                    }
                }
            }
            false
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    })
}

/// Two-field activation split (≡ vmfcore `q8_split_prep`): outlier
/// channels (>8·rms) are computed exactly in f32; the bulk (outliers
/// zeroed → clean absmax) goes through int8 SDOT. Computed ONCE per
/// matvec, shared by all rows/workers.
struct SplitAct {
    xq: Vec<i8>,
    sx: f32,
    outliers: Vec<(usize, f32)>,
    /// Σ xq — the VNNI bias-trick correction (`(w+128)·x` sums need
    /// `−128·Σx`); one i32 per split, computed once per matvec.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    xsum: i32,
    /// `Σ xq` per 32-element group, already f32 — the q4tp `(w+8)·x − 8·Σx`
    /// correction for the VERTICAL accumulator: the f32x8 partials reduce
    /// through an 8-lane horizontal sum, and each lane subtracts this once,
    /// so the row total carries exactly `8·Σx`. Precomputing it lets the
    /// AVX2 kernels drop the per-byte `vpaddb`/`vpabsb`/`vpsignb` (two of
    /// the three sat on port 5) and feed the raw unsigned nibbles straight
    /// to `vpmaddubsw`. Every value is an integer ≤ 32·127, so both the
    /// f32 conversion and each lane's subtraction are exact and the cell
    /// equals the old `(nib − 8)` dot bit for bit.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    xg8: Vec<f32>,
    /// `xq` with the even places of each group before the odd ones, the order
    /// the low and the high nibbles of a q4tp tile come in.
    #[cfg(target_arch = "aarch64")]
    planes: Vec<i8>,
}

#[cfg(target_arch = "aarch64")]
fn planes_of(xq: &[i8]) -> Vec<i8> {
    use core::arch::aarch64::*;
    let mut out = XQ_FREE.with(|f| f.borrow_mut().pop()).unwrap_or_default();
    out.clear();
    let whole = xq.len() / GROUP_SIZE * GROUP_SIZE;
    out.reserve(whole);
    for at in (0..whole).step_by(GROUP_SIZE) {
        // SAFETY: a group of `xq`, and as much of the room reserved above.
        unsafe {
            let x = vld2q_s8(xq.as_ptr().add(at));
            vst1q_s8(out.as_mut_ptr().add(at), x.0);
            vst1q_s8(out.as_mut_ptr().add(at + 16), x.1);
        }
    }
    // SAFETY: the loop wrote all of it.
    unsafe { out.set_len(whole) };
    out
}

thread_local! {
    /// Recycled xq buffers: split_act runs for every matvec (~200/token)
    /// and its hidden-size allocation was steady-state heap churn.
    static XQ_FREE: std::cell::RefCell<Vec<Vec<i8>>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Recycled per-group correction buffers (see `SplitAct::xg8`).
    static XG8_FREE: std::cell::RefCell<Vec<Vec<f32>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Pop a recycled `xg8` buffer, or mint one; filled by [`xg8_of`].
fn xg8_take() -> Vec<f32> {
    let mut v = XG8_FREE.with(|f| f.borrow_mut().pop()).unwrap_or_default();
    v.clear();
    v
}

impl Drop for SplitAct {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.xq);
        if buf.capacity() > 0 {
            XQ_FREE.with(|f| {
                let mut f = f.borrow_mut();
                if f.len() < 16 {
                    f.push(buf);
                }
            });
        }
        #[cfg(target_arch = "aarch64")]
        {
            let buf = std::mem::take(&mut self.planes);
            if buf.capacity() > 0 {
                XQ_FREE.with(|f| {
                    let mut f = f.borrow_mut();
                    if f.len() < 16 {
                        f.push(buf);
                    }
                });
            }
        }
        let buf = std::mem::take(&mut self.xg8);
        if buf.capacity() > 0 {
            XG8_FREE.with(|f| {
                let mut f = f.borrow_mut();
                if f.len() < 16 {
                    f.push(buf);
                }
            });
        }
    }
}

/// Fill `out` with `Σ xq` per group — see [`SplitAct::xg8`]. A tail
/// shorter than one group is dropped (`chunks_exact`); kernels guard on
/// `xg8.len() == gpr`.
fn xg8_fill(xq: &[i8], out: &mut Vec<f32>) {
    out.clear();
    out.extend(xq.chunks_exact(GROUP_SIZE).map(|c| {
        let mut s = 0i32;
        for &v in c {
            s += v as i32;
        }
        s as f32
    }));
}

thread_local! {
    /// One scratch row per WORKER, kept for the life of the thread.
    ///
    /// The kernels take a row of group scales per dispatch, and a fresh
    /// `vec![0f32; gpr]` inside the closure is one allocation per worker per
    /// dispatch — on the release checkpoint about six thousand a token, a
    /// quarter of everything the benchmark counts.
    static KROW: UnsafeCell<Vec<f32>> = const { UnsafeCell::new(Vec::new()) };
    /// Two scratch rows for a gate/up pair.  Q2TP and Q4TP fused SwiGLU
    /// decode each projection's ladder independently, but both ladders have
    /// the same lifetime; retaining them per worker removes two heap trips
    /// from every dispatched expert pair.
    static KROWS: UnsafeCell<[Vec<f32>; 2]> =
        const { UnsafeCell::new([Vec::new(), Vec::new()]) };
}

/// Borrow `n` floats of the calling worker's scratch. Nothing inside a
/// kernel body borrows it again, which is what keeps the RefCell honest.
#[inline]
fn with_krow<R>(n: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    KROW.with(|s| {
        // SAFETY: `KROW` is thread-local and this function does not recurse;
        // each worker has exclusive access to its own scratch row.
        let b = unsafe { &mut *s.get() };
        if b.len() < n {
            b.resize(n, 0.0);
        }
        f(&mut b[..n])
    })
}

/// `t.round().clamp(-127.0, 127.0) as i8`, bit for bit, without the libm
/// call. On baseline x86-64 (no SSE4.1 `roundps`) `f32::round` is a
/// function call per element, and split_act runs it over every hidden
/// state before every matvec: measured 27 us a call on a 2048-wide
/// activation on an EPYC 7763 — 5.4 ms of a 55 ms decode token, all of
/// it on the caller's thread while thirty workers wait. Clamping first is
/// equivalent (round is monotonic and ±127 are integers), and after the
/// clamp `t - trunc(t)` is exact, so the half-away-from-zero decision is
/// the one `round` makes. NaN clamps to NaN and converts to 0, as before.
/// The loop vectorizes (cvttps2dq + compare/select).
#[inline(always)]
fn q8_round(t: f32) -> i8 {
    let t = t.clamp(-127.0, 127.0);
    let i = t as i32;
    let f = t - i as f32;
    let r = if f >= 0.5 {
        i + 1
    } else if f <= -0.5 {
        i - 1
    } else {
        i
    };
    r as i8
}

#[inline]
fn with_krows<R>(n: usize, f: impl FnOnce(&mut [f32], &mut [f32]) -> R) -> R {
    KROWS.with(|s| {
        // SAFETY: KROWS is thread-local and no kernel body recursively calls
        // this helper; each participant owns its two vectors exclusively.
        let b = unsafe { &mut *s.get() };
        for row in b.iter_mut() {
            if row.len() < n {
                row.resize(n, 0.0);
            }
        }
        let (a, b) = b.split_at_mut(1);
        f(&mut a[0][..n], &mut b[0][..n])
    })
}

#[inline]
fn silu_mul_limited(mut gate: f32, mut up: f32, limit: f32) -> f32 {
    if limit > 0.0 {
        up = up.clamp(-limit, limit);
        gate = gate.min(limit);
    }
    gate / (1.0 + crate::attention::exp_lane(-gate)) * up
}

/// `split_act` of every column of a batch, the columns spread over the
/// pool from 16 on. Each column's split is its own (the same bits as the
/// serial loop); serially it was 25 µs a column, 6 ms of a Spark-4B
/// prefill token on an 8-thread EPYC while the workers idled.
fn split_acts_pooled(xs_all: &[f32], b: usize, cols: usize, pool: Option<&Pool>) -> Vec<SplitAct> {
    split_columns(&|bi| &xs_all[bi * cols..(bi + 1) * cols], b, pool)
}

/// [`split_acts_pooled`] over columns that are not one slice (`qmatmat`'s,
/// with the column field folded in).
#[cfg(target_arch = "aarch64")]
fn split_cows_pooled(pre: &[std::borrow::Cow<'_, [f32]>], pool: Option<&Pool>) -> Vec<SplitAct> {
    split_columns(&|bi| &pre[bi], pre.len(), pool)
}

fn split_columns<'a>(column: &(dyn Fn(usize) -> &'a [f32] + Sync), b: usize, pool: Option<&Pool>) -> Vec<SplitAct> {
    match pool {
        Some(p) if b >= 16 => {
            let slots: Vec<std::sync::Mutex<Option<SplitAct>>> =
                (0..b).map(|_| std::sync::Mutex::new(None)).collect();
            p.run_rows(b, &|start, end| {
                for bi in start..end {
                    let a = split_act(column(bi));
                    *slots[bi].lock().unwrap_or_else(|e| e.into_inner()) = Some(a);
                }
            });
            slots
                .into_iter()
                .map(|m| {
                    m.into_inner()
                        .unwrap_or_else(|e| e.into_inner())
                        .expect("every column split")
                })
                .collect()
        }
        _ => (0..b).map(|bi| split_act(column(bi))).collect(),
    }
}

fn split_act(x: &[f32]) -> SplitAct {
    let _prof = crate::cpuprof::time(crate::cpuprof::Slot::SplitAct);
    #[cfg(target_arch = "aarch64")]
    if let Some(a) = split_act_neon(x) {
        return a;
    }
    let n = x.len();
    let rms = (x.iter().map(|&v| (v * v) as f64).sum::<f64>() / n.max(1) as f64).sqrt() as f32;
    let thr = 8.0 * rms;
    // One pass: collect outliers and the bulk absmax (outliers excluded —
    // identical to the old zero-then-fold over a copied buffer, minus the
    // full-vector copy).
    let mut outliers: Vec<(usize, f32)> = Vec::new();
    let mut amax = 0f32;
    for (j, &v) in x.iter().enumerate() {
        let a = v.abs();
        if a > thr {
            outliers.push((j, v));
        } else if a > amax {
            amax = a;
        }
    }
    let sx = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let inv = 1.0 / sx;
    crate::cpuprof::count_outliers(outliers.len() as u64);
    let mut xq = XQ_FREE.with(|f| f.borrow_mut().pop()).unwrap_or_default();
    xq.clear();
    xq.reserve(n);
    if outliers.is_empty() {
        xq.extend(
            x.iter()
                .map(|&v| q8_round(v * inv)),
        );
    } else {
        // Outlier slots quantize to 0 (their exact term is added later).
        xq.extend(x.iter().map(|&v| {
            if v.abs() > thr {
                0
            } else {
                q8_round(v * inv)
            }
        }));
    }
    let xsum = xq.iter().map(|&v| v as i32).sum();
    let mut xg8 = xg8_take();
    xg8_fill(&xq, &mut xg8);
    #[cfg(target_arch = "aarch64")]
    let planes = planes_of(&xq);
    SplitAct {
        xq,
        sx,
        outliers,
        xsum,
        xg8,
        #[cfg(target_arch = "aarch64")]
        planes,
    }
}

/// [`split_act`] of whole groups without outliers, which is nearly every one:
/// the caller does it alone while its workers wait, and the plain loops took
/// it one value at a time. `None`: there is an outlier, or a short group.
#[cfg(target_arch = "aarch64")]
fn split_act_neon(x: &[f32]) -> Option<SplitAct> {
    use core::arch::aarch64::*;
    let n = x.len();
    if n == 0 || n % GROUP_SIZE != 0 {
        return None;
    }
    let (squares, amax) = x.chunks_exact(16).fold(([0f32; 4], 0f32), |(s, m), c| {
        // SAFETY: sixteen values of `x`.
        unsafe {
            let v = vld1q_f32_x4(c.as_ptr());
            let two = |a, b| vfmaq_f32(vmulq_f32(a, a), b, b);
            let s = vaddq_f32(vld1q_f32(s.as_ptr()), vaddq_f32(two(v.0, v.1), two(v.2, v.3)));
            let top = |a, b| vmaxq_f32(vabsq_f32(a), vabsq_f32(b));
            let mut out = [0f32; 4];
            vst1q_f32(out.as_mut_ptr(), s);
            (out, m.max(vmaxvq_f32(vmaxq_f32(top(v.0, v.1), top(v.2, v.3)))))
        }
    });
    let rms = (squares.iter().map(|v| *v as f64).sum::<f64>() / n as f64).sqrt() as f32;
    // NaN goes the plain way too.
    if !(amax <= 8.0 * rms) || !rms.is_finite() {
        return None;
    }
    let sx = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let inv = 1.0 / sx;
    crate::cpuprof::count_outliers(0);
    let take = || XQ_FREE.with(|f| f.borrow_mut().pop()).unwrap_or_default();
    let (mut xq, mut planes, mut xg8) = (take(), take(), xg8_take());
    (xq.clear(), planes.clear());
    (xq.reserve(n), planes.reserve(n), xg8.reserve(n / GROUP_SIZE));
    let mut xsum = 0i32;
    for (g, x) in x.chunks_exact(GROUP_SIZE).enumerate() {
        // SAFETY: a group of `x`, and as much of the room reserved above.
        unsafe {
            // To the nearest, halves away from zero: `q8_round`.
            let four = |i: usize| vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x.as_ptr().add(4 * i)), inv));
            let eight = |i: usize| vqmovn_high_s32(vqmovn_s32(four(2 * i)), four(2 * i + 1));
            let a = vqmovn_high_s16(vqmovn_s16(eight(0)), eight(1));
            let b = vqmovn_high_s16(vqmovn_s16(eight(2)), eight(3));
            let at = g * GROUP_SIZE;
            vst1q_s8(xq.as_mut_ptr().add(at), a);
            vst1q_s8(xq.as_mut_ptr().add(at + 16), b);
            vst1q_s8(planes.as_mut_ptr().add(at), vuzp1q_s8(a, b));
            vst1q_s8(planes.as_mut_ptr().add(at + 16), vuzp2q_s8(a, b));
            let sum = i32::from(vaddlvq_s8(a)) + i32::from(vaddlvq_s8(b));
            xsum += sum;
            xg8.push(sum as f32);
        }
    }
    // SAFETY: the loop wrote `n` values of each.
    unsafe { (xq.set_len(n), planes.set_len(n)) };
    Some(SplitAct { xq, sx, outliers: Vec::new(), xsum, xg8, planes })
}

fn split_act_q8_2f(x: &[f32], col: &[f32]) -> SplitAct {
    let _prof = crate::cpuprof::time(crate::cpuprof::Slot::SplitAct);
    #[cfg(target_arch = "aarch64")]
    {
        let v: Vec<f32> = x.iter().zip(col).map(|(a, c)| a * c).collect();
        if let Some(a) = split_act_neon(&v) {
            return a;
        }
    }
    let n = x.len();
    let rms = (x
        .iter()
        .zip(col)
        .map(|(&a, &c)| {
            let v = a * c;
            (v * v) as f64
        })
        .sum::<f64>()
        / n.max(1) as f64)
        .sqrt() as f32;
    let thr = 8.0 * rms;

    let mut outliers = Vec::new();
    let mut amax = 0f32;
    for (j, (&a, &c)) in x.iter().zip(col).enumerate() {
        let v = a * c;
        let s = v.abs();
        if s > thr {
            outliers.push((j, v));
        } else if s > amax {
            amax = s;
        }
    }

    let sx = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let inv = 1.0 / sx;
    let mut xq = XQ_FREE.with(|f| f.borrow_mut().pop()).unwrap_or_default();
    xq.clear();
    xq.reserve(n);
    if outliers.is_empty() {
        xq.extend(
            x.iter()
                .zip(col)
                .map(|(&a, &c)| q8_round((a * c) * inv)),
        );
    } else {
        xq.extend(x.iter().zip(col).map(|(&a, &c)| {
            let v = a * c;
            if v.abs() > thr {
                0
            } else {
                q8_round(v * inv)
            }
        }));
    }
    let xsum = xq.iter().map(|&v| v as i32).sum();
    let mut xg8 = xg8_take();
    xg8_fill(&xq, &mut xg8);
    #[cfg(target_arch = "aarch64")]
    let planes = planes_of(&xq);
    SplitAct {
        xq,
        sx,
        outliers,
        xsum,
        xg8,
        #[cfg(target_arch = "aarch64")]
        planes,
    }
}

/// int8(weight)·int8(activation) → i32 via `sdot` (inline asm — the
/// vdotq intrinsic is unstable; port of vmfcore `dot_i8_sdot`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i8_sdot(w: &[u8], xq: &[i8]) -> i32 {
    // SAFETY: callers uphold slice-length contracts (see call sites).
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let wp = w.as_ptr() as *const i8;
        let n = w.len();
        let (mut a0, mut a1, mut a2, mut a3) = (
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
        );
        let mut i = 0;
        while i + 64 <= n {
            let (w0, x0) = (vld1q_s8(wp.add(i)), vld1q_s8(xq.as_ptr().add(i)));
            let (w1, x1) = (vld1q_s8(wp.add(i + 16)), vld1q_s8(xq.as_ptr().add(i + 16)));
            let (w2, x2) = (vld1q_s8(wp.add(i + 32)), vld1q_s8(xq.as_ptr().add(i + 32)));
            let (w3, x3) = (vld1q_s8(wp.add(i + 48)), vld1q_s8(xq.as_ptr().add(i + 48)));
            asm!(
                "sdot {a0:v}.4s, {w0:v}.16b, {x0:v}.16b",
                "sdot {a1:v}.4s, {w1:v}.16b, {x1:v}.16b",
                "sdot {a2:v}.4s, {w2:v}.16b, {x2:v}.16b",
                "sdot {a3:v}.4s, {w3:v}.16b, {x3:v}.16b",
                a0 = inout(vreg) a0, a1 = inout(vreg) a1, a2 = inout(vreg) a2, a3 = inout(vreg) a3,
                w0 = in(vreg) w0, x0 = in(vreg) x0, w1 = in(vreg) w1, x1 = in(vreg) x1,
                w2 = in(vreg) w2, x2 = in(vreg) x2, w3 = in(vreg) w3, x3 = in(vreg) x3,
                options(pure, nomem, nostack),
            );
            i += 64;
        }
        while i + 16 <= n {
            let (wv, xv) = (vld1q_s8(wp.add(i)), vld1q_s8(xq.as_ptr().add(i)));
            asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.16b",
                 a = inout(vreg) a0, w = in(vreg) wv, x = in(vreg) xv, options(pure, nomem, nostack));
            i += 16;
        }
        let mut s = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
        while i < n {
            s += (*wp.add(i)) as i32 * xq[i] as i32;
            i += 1;
        }
        s
    }
}

/// Row-blocked SDOT: 4 output rows per pass — the activation chunk is
/// loaded once and reused, 4 independent accumulators hide sdot latency
/// (port of vmfcore `dot_i8_sdot_4rows`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i8_sdot_4rows(w0: &[u8], w1: &[u8], w2: &[u8], w3: &[u8], xq: &[i8]) -> [i32; 4] {
    // SAFETY: callers uphold slice-length contracts (see call sites).
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let n = xq.len();
        let px = xq.as_ptr();
        let (p0, p1, p2, p3) = (
            w0.as_ptr() as *const i8,
            w1.as_ptr() as *const i8,
            w2.as_ptr() as *const i8,
            w3.as_ptr() as *const i8,
        );
        let (mut a0, mut a1, mut a2, mut a3) = (
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
        );
        let mut i = 0;
        while i + 16 <= n {
            let x = vld1q_s8(px.add(i));
            let v0 = vld1q_s8(p0.add(i));
            let v1 = vld1q_s8(p1.add(i));
            let v2 = vld1q_s8(p2.add(i));
            let v3 = vld1q_s8(p3.add(i));
            asm!(
                "sdot {a0:v}.4s, {v0:v}.16b, {x:v}.16b",
                "sdot {a1:v}.4s, {v1:v}.16b, {x:v}.16b",
                "sdot {a2:v}.4s, {v2:v}.16b, {x:v}.16b",
                "sdot {a3:v}.4s, {v3:v}.16b, {x:v}.16b",
                a0 = inout(vreg) a0, a1 = inout(vreg) a1, a2 = inout(vreg) a2, a3 = inout(vreg) a3,
                v0 = in(vreg) v0, v1 = in(vreg) v1, v2 = in(vreg) v2, v3 = in(vreg) v3, x = in(vreg) x,
                options(pure, nomem, nostack),
            );
            i += 16;
        }
        let mut r = [
            vaddvq_s32(a0),
            vaddvq_s32(a1),
            vaddvq_s32(a2),
            vaddvq_s32(a3),
        ];
        while i < n {
            let xi = *px.add(i) as i32;
            r[0] += (*p0.add(i)) as i32 * xi;
            r[1] += (*p1.add(i)) as i32 * xi;
            r[2] += (*p2.add(i)) as i32 * xi;
            r[3] += (*p3.add(i)) as i32 * xi;
            i += 1;
        }
        r
    }
}

/// 4 interleaved rows in one pass: the repacked group is [r0[c], r1[c],
/// r2[c], r3[c]] per 16-byte chunk, so each iteration reads ONE 64-byte
/// line plus the shared activation chunk — a single sequential weight
/// stream per worker. Per-row accumulation is the same one-accumulator
/// scheme as `dot_i8_sdot_4rows`; integer sums are exact, so outputs
/// are bit-identical to the mmap-layout kernel.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i8_sdot_4rows_il(g: &[u8], xq: &[i8]) -> [i32; 4] {
    // SAFETY: callers uphold slice-length contracts (g.len() == 4·n,
    // n % 16 == 0 — guaranteed by the repack gate).
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let n = xq.len();
        let px = xq.as_ptr();
        let pg = g.as_ptr() as *const i8;
        let (mut a0, mut a1, mut a2, mut a3) = (
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
        );
        let mut i = 0;
        while i + 16 <= n {
            let x = vld1q_s8(px.add(i));
            let base = pg.add(4 * i);
            let v0 = vld1q_s8(base);
            let v1 = vld1q_s8(base.add(16));
            let v2 = vld1q_s8(base.add(32));
            let v3 = vld1q_s8(base.add(48));
            asm!(
                "sdot {a0:v}.4s, {v0:v}.16b, {x:v}.16b",
                "sdot {a1:v}.4s, {v1:v}.16b, {x:v}.16b",
                "sdot {a2:v}.4s, {v2:v}.16b, {x:v}.16b",
                "sdot {a3:v}.4s, {v3:v}.16b, {x:v}.16b",
                a0 = inout(vreg) a0, a1 = inout(vreg) a1, a2 = inout(vreg) a2, a3 = inout(vreg) a3,
                v0 = in(vreg) v0, v1 = in(vreg) v1, v2 = in(vreg) v2, v3 = in(vreg) v3, x = in(vreg) x,
                options(pure, nomem, nostack),
            );
            i += 16;
        }
        [
            vaddvq_s32(a0),
            vaddvq_s32(a1),
            vaddvq_s32(a2),
            vaddvq_s32(a3),
        ]
    }
}

/// One q8 row range via SDOT (4-row blocks + tail) — the body of
/// `qmatvec`'s hot loop, extracted so multi-matrix jobs can drive the
/// SAME kernel for several tensors under one pool dispatch. `rep` — the
/// load-time interleaved repack (empty = mmap layout only); rows outside
/// full 4-row groups always come from the mmap layout.
#[cfg(target_arch = "aarch64")]
fn q8_range_sdot(
    q: &[u8],
    rep: &[u8],
    row_scale: &[f32],
    act: &SplitAct,
    cols: usize,
    out_addr: SendMut,
    start: usize,
    end: usize,
) {
    let mut o = start;
    // Leading rows to the group boundary (repack path only): the pool
    // splits row ranges arbitrarily, groups are absolute.
    if !rep.is_empty() {
        while o < end && o % 4 != 0 {
            let v = row_dot_sdot(&q[o * cols..(o + 1) * cols], act) * row_scale[o];
            unsafe { *out_addr.at(o) = v };
            o += 1;
        }
    }
    while o + 4 <= end {
        let r = if rep.is_empty() {
            unsafe {
                dot_i8_sdot_4rows(
                    &q[o * cols..(o + 1) * cols],
                    &q[(o + 1) * cols..(o + 2) * cols],
                    &q[(o + 2) * cols..(o + 3) * cols],
                    &q[(o + 3) * cols..(o + 4) * cols],
                    &act.xq,
                )
            }
        } else {
            unsafe { dot_i8_sdot_4rows_il(&rep[o * cols..(o + 4) * cols], &act.xq) }
        };
        for k in 0..4 {
            let mut acc = r[k] as f32 * act.sx;
            for &(j, xv) in &act.outliers {
                acc += (q[(o + k) * cols + j] as i8) as f32 * xv;
            }
            // SAFETY: disjoint row ranges per worker.
            unsafe { *out_addr.at(o + k) = acc * row_scale[o + k] };
        }
        o += 4;
    }
    while o < end {
        let v = row_dot_sdot(&q[o * cols..(o + 1) * cols], act) * row_scale[o];
        unsafe { *out_addr.at(o) = v };
        o += 1;
    }
}

/// Two-input q8 row range via SDOT — `qmatvec2`'s hot loop, extracted
/// for the fused pair multi-matrix job (`matvec2_many`).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn q8_range2_sdot(
    q: &[u8],
    row_scale: &[f32],
    a1: &SplitAct,
    a2: &SplitAct,
    cols: usize,
    p1: SendMut,
    p2: SendMut,
    start: usize,
    end: usize,
) {
    for o in start..end {
        let row = &q[o * cols..(o + 1) * cols];
        // SAFETY: disjoint row ranges per worker.
        unsafe {
            *p1.at(o) = row_dot_sdot(row, a1) * row_scale[o];
            *p2.at(o) = row_dot_sdot(row, a2) * row_scale[o];
        }
    }
}

/// Two-input q8 row range, f32 kernel (non-SDOT) — same extraction.
#[allow(clippy::too_many_arguments)]
fn q8_range2_f32(
    q: &[u8],
    row_scale: &[f32],
    x1: &[f32],
    x2: &[f32],
    cols: usize,
    p1: SendMut,
    p2: SendMut,
    start: usize,
    end: usize,
) {
    for o in start..end {
        let row = &q[o * cols..(o + 1) * cols];
        // SAFETY: disjoint row ranges per worker.
        unsafe {
            *p1.at(o) = dot_i8_f32(row, x1) * row_scale[o];
            *p2.at(o) = dot_i8_f32(row, x2) * row_scale[o];
        }
    }
}

/// Scalar/NEON-f32 q8 row range (non-SDOT platforms) — same extraction.
fn q8_range_f32(
    q: &[u8],
    row_scale: &[f32],
    xs: &[f32],
    cols: usize,
    out_addr: SendMut,
    start: usize,
    end: usize,
) {
    for o in start..end {
        let v = dot_i8_f32(&q[o * cols..(o + 1) * cols], xs) * row_scale[o];
        // SAFETY: disjoint row ranges per worker.
        unsafe { *out_addr.at(o) = v };
    }
}

/// One q8 row against a split activation, portable: the per-arch fast
/// dots where they exist, the exact scalar loop elsewhere. The scalar
/// arm is also the test oracle for both fast arms.
#[inline]
fn q8_row_dot(row: &[u8], act: &SplitAct) -> f32 {
    #[cfg(target_arch = "aarch64")]
    return row_dot_sdot(row, act);
    #[cfg(target_arch = "x86_64")]
    return row_dot_avx2(row, act);
    #[allow(unreachable_code)]
    q8_row_dot_scalar(row, act)
}

#[allow(dead_code)]
fn q8_row_dot_scalar(row: &[u8], act: &SplitAct) -> f32 {
    let mut acc = 0i32;
    for (k, &b) in row.iter().enumerate() {
        acc += (b as i8) as i32 * act.xq[k] as i32;
    }
    let mut acc = acc as f32 * act.sx;
    for &(j, xv) in &act.outliers {
        acc += (row[j] as i8) as f32 * xv;
    }
    acc
}

/// SDOT row dot with exact outlier correction:
/// `dot = sdot(w, xq)·sx + Σ_outl w[j]·x[j]` (then × row_scale by caller).
#[cfg(target_arch = "aarch64")]
#[inline]
fn row_dot_sdot(row: &[u8], act: &SplitAct) -> f32 {
    let mut acc = unsafe { dot_i8_sdot(row, &act.xq) } as f32 * act.sx;
    for &(j, xv) in &act.outliers {
        acc += (row[j] as i8) as f32 * xv;
    }
    acc
}

/// One q4 row via SDOT: each 32-group's nibbles unpack to centered i8
/// (nib−8 ∈ [−8,7]), int8×int8 `sdot` against the pre-quantized
/// activation group, × the group's f16 scale. Returns Σ_g dot_g·s_g;
/// the caller multiplies by the activation scale and adds the exact
/// outlier terms (port of vmfcore `dot_q4_block_sdot`, +23% measured).
/// Nibble order matches the writer: element 2k = low nibble, 2k+1 = high
/// → zip(lo,hi) restores flat order.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_row_sdot(packed: &[u8], scales: &[u8], g0: usize, gpr: usize, xq: &[i8]) -> f32 {
    // SAFETY: callers uphold slice-length contracts (16 packed bytes and
    // 2 scale bytes per group; xq.len() == gpr·GROUP_SIZE).
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let lomask = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        let mut acc = 0f32;
        for gi in 0..gpr {
            let g = g0 + gi;
            let s = f16_to_f32(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let b = vld1q_u8(packed.as_ptr().add(g * 16));
            let lo = vandq_u8(b, lomask);
            let hi = vshrq_n_u8::<4>(b);
            let e0 = vsubq_s8(vreinterpretq_s8_u8(vzip1q_u8(lo, hi)), eight);
            let e1 = vsubq_s8(vreinterpretq_s8_u8(vzip2q_u8(lo, hi)), eight);
            let x0 = vld1q_s8(xq.as_ptr().add(gi * GROUP_SIZE));
            let x1 = vld1q_s8(xq.as_ptr().add(gi * GROUP_SIZE + 16));
            let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
            asm!(
                "sdot {a0:v}.4s, {e0:v}.16b, {x0:v}.16b",
                "sdot {a1:v}.4s, {e1:v}.16b, {x1:v}.16b",
                a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                e0 = in(vreg) e0, x0 = in(vreg) x0, e1 = in(vreg) e1, x1 = in(vreg) x1,
                options(pure, nomem, nostack),
            );
            acc += vaddvq_s32(vaddq_s32(a0, a1)) as f32 * s;
        }
        acc
    }
}

/// Two-activation q4 row via SDOT: the nibble unpack (the expensive
/// part) happens ONCE per group; both pre-quantized activations are
/// dotted against the same centered i8 registers. Per-lane math matches
/// `dot_q4_row_sdot` exactly.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_row_sdot2(
    packed: &[u8],
    scales: &[u8],
    g0: usize,
    gpr: usize,
    xq1: &[i8],
    xq2: &[i8],
) -> (f32, f32) {
    // SAFETY: callers uphold slice-length contracts (16 packed bytes and
    // 2 scale bytes per group; xq*.len() == gpr·GROUP_SIZE).
    unsafe {
        use core::arch::aarch64::*;
        use core::arch::asm;
        let lomask = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        let (mut acc1, mut acc2) = (0f32, 0f32);
        for gi in 0..gpr {
            let g = g0 + gi;
            let s = f16_to_f32(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let b = vld1q_u8(packed.as_ptr().add(g * 16));
            let lo = vandq_u8(b, lomask);
            let hi = vshrq_n_u8::<4>(b);
            let e0 = vsubq_s8(vreinterpretq_s8_u8(vzip1q_u8(lo, hi)), eight);
            let e1 = vsubq_s8(vreinterpretq_s8_u8(vzip2q_u8(lo, hi)), eight);
            let x10 = vld1q_s8(xq1.as_ptr().add(gi * GROUP_SIZE));
            let x11 = vld1q_s8(xq1.as_ptr().add(gi * GROUP_SIZE + 16));
            let x20 = vld1q_s8(xq2.as_ptr().add(gi * GROUP_SIZE));
            let x21 = vld1q_s8(xq2.as_ptr().add(gi * GROUP_SIZE + 16));
            let (mut a0, mut a1, mut b0, mut b1) = (
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
                vdupq_n_s32(0),
            );
            asm!(
                "sdot {a0:v}.4s, {e0:v}.16b, {x10:v}.16b",
                "sdot {a1:v}.4s, {e1:v}.16b, {x11:v}.16b",
                "sdot {b0:v}.4s, {e0:v}.16b, {x20:v}.16b",
                "sdot {b1:v}.4s, {e1:v}.16b, {x21:v}.16b",
                a0 = inout(vreg) a0, a1 = inout(vreg) a1,
                b0 = inout(vreg) b0, b1 = inout(vreg) b1,
                e0 = in(vreg) e0, e1 = in(vreg) e1,
                x10 = in(vreg) x10, x11 = in(vreg) x11,
                x20 = in(vreg) x20, x21 = in(vreg) x21,
                options(pure, nomem, nostack),
            );
            acc1 += vaddvq_s32(vaddq_s32(a0, a1)) as f32 * s;
            acc2 += vaddvq_s32(vaddq_s32(b0, b1)) as f32 * s;
        }
        (acc1, acc2)
    }
}

// ───────────────────── fused int8 kernels ─────────────────────

/// `acc += w · row` where the row is centered i8 — NEON widen+fma on
/// aarch64, scalar elsewhere. The KV-cache q8 value path rides on this.
#[inline]
pub(crate) fn axpy_i8_f32(acc: &mut [f32], row: &[i8], w: f32) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return axpy_i8_f32_neon(acc, row, w);
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_enabled() {
        return unsafe { axpy_i8_f32_avx2(acc, row, w) };
    }
    #[allow(unreachable_code)]
    {
        for (a, &b) in acc.iter_mut().zip(row) {
            *a += w * b as f32;
        }
    }
}

/// i8→f32 axpy via AVX2/FMA (x86 mirror of `axpy_i8_f32_neon`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_i8_f32_avx2(acc: &mut [f32], row: &[i8], w: f32) {
    // SAFETY: callers uphold slice-length contracts (see call sites).
    unsafe {
        use core::arch::x86_64::*;
        let n = acc.len().min(row.len());
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let wv = _mm256_set1_ps(w);
        let mut j = 0usize;
        while j + 16 <= n {
            let rb = _mm_loadu_si128(rp.add(j) as *const __m128i);
            let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(rb));
            let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(rb)));
            let v0 = _mm256_fmadd_ps(wv, lo, _mm256_loadu_ps(ap.add(j)));
            let v1 = _mm256_fmadd_ps(wv, hi, _mm256_loadu_ps(ap.add(j + 8)));
            _mm256_storeu_ps(ap.add(j), v0);
            _mm256_storeu_ps(ap.add(j + 8), v1);
            j += 16;
        }
        while j < n {
            *ap.add(j) += w * (*rp.add(j)) as f32;
            j += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_i8_f32_neon(acc: &mut [f32], row: &[i8], w: f32) {
    // SAFETY: callers uphold slice-length contracts (see call sites).
    unsafe {
        use core::arch::aarch64::*;
        let n = acc.len().min(row.len());
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let wv = vdupq_n_f32(w);
        let mut j = 0usize;
        while j + 16 <= n {
            let rb = vld1q_s8(rp.add(j));
            let lo = vmovl_s8(vget_low_s8(rb));
            let hi = vmovl_s8(vget_high_s8(rb));
            for (off, half) in [(0, lo), (8, hi)] {
                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(half)));
                let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(half)));
                let o = j + off;
                vst1q_f32(ap.add(o), vfmaq_f32(vld1q_f32(ap.add(o)), wv, f0));
                vst1q_f32(ap.add(o + 4), vfmaq_f32(vld1q_f32(ap.add(o + 4)), wv, f1));
            }
            j += 16;
        }
        while j < n {
            *ap.add(j) += w * (*rp.add(j)) as f32;
            j += 1;
        }
    }
}

/// i8 row · f32 x. NEON on aarch64 (ported from vmfcore `dot_i8_f32_neon`,
/// ≈9× scalar), scalar elsewhere.
#[inline]
pub(crate) fn dot_i8_f32(w: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_i8_f32_neon(w, x);
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_enabled() {
        return unsafe { dot_i8_f32_avx2(w, x) };
    }
    #[allow(unreachable_code)]
    {
        let mut sum = 0.0f32;
        for (j, &b) in w.iter().enumerate() {
            sum += (b as i8) as f32 * x[j];
        }
        sum
    }
}

/// i8 row · (x ⊙ col_field) — the q8_2f row dot with the θ col-field
/// folded into the product (no prescaled copy of x). NEON on aarch64,
/// scalar elsewhere. Used by the active-neuron path `row_dot`.
#[inline]
fn dot_i8_col_f32(w: &[u8], x: &[f32], col: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_i8_col_f32_neon(w, x, col);
    }
    #[allow(unreachable_code)]
    {
        let mut sum = 0.0f32;
        for (j, &b) in w.iter().enumerate() {
            sum += (b as i8) as f32 * x[j] * col[j];
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_i8_col_f32_neon(w: &[u8], x: &[f32], col: &[f32]) -> f32 {
    // SAFETY: callers uphold slice-length contracts (see call sites).
    unsafe {
        use core::arch::aarch64::*;
        let n = x.len();
        let wp = w.as_ptr() as *const i8;
        let xp = x.as_ptr();
        let cp = col.as_ptr();
        let (mut a0, mut a1, mut a2, mut a3) = (
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
        );
        let mut j = 0usize;
        while j + 16 <= n {
            let wb = vld1q_s8(wp.add(j));
            let lo = vmovl_s8(vget_low_s8(wb));
            let hi = vmovl_s8(vget_high_s8(wb));
            let w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
            let w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)));
            let w2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
            let w3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)));
            a0 = vfmaq_f32(
                a0,
                w0,
                vmulq_f32(vld1q_f32(xp.add(j)), vld1q_f32(cp.add(j))),
            );
            a1 = vfmaq_f32(
                a1,
                w1,
                vmulq_f32(vld1q_f32(xp.add(j + 4)), vld1q_f32(cp.add(j + 4))),
            );
            a2 = vfmaq_f32(
                a2,
                w2,
                vmulq_f32(vld1q_f32(xp.add(j + 8)), vld1q_f32(cp.add(j + 8))),
            );
            a3 = vfmaq_f32(
                a3,
                w3,
                vmulq_f32(vld1q_f32(xp.add(j + 12)), vld1q_f32(cp.add(j + 12))),
            );
            j += 16;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        while j < n {
            sum += (*wp.add(j)) as f32 * *xp.add(j) * *cp.add(j);
            j += 1;
        }
        sum
    }
}

/// An i8 row as f32.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn widen_i8_neon(w: &[u8], out: &mut [f32]) {
    debug_assert_eq!(w.len(), out.len());
    // SAFETY: reads and writes stay below `n` in both slices.
    unsafe {
        use core::arch::aarch64::*;
        let n = w.len();
        let (wp, op) = (w.as_ptr() as *const i8, out.as_mut_ptr());
        let mut j = 0usize;
        while j + 16 <= n {
            let wb = vld1q_s8(wp.add(j));
            let (lo, hi) = (vmovl_s8(vget_low_s8(wb)), vmovl_s8(vget_high_s8(wb)));
            vst1q_f32(op.add(j), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))));
            vst1q_f32(op.add(j + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))));
            vst1q_f32(op.add(j + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))));
            vst1q_f32(op.add(j + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))));
            j += 16;
        }
        while j < n {
            *op.add(j) = *wp.add(j) as f32;
            j += 1;
        }
    }
}

/// A widened row against four columns: each sum is [`dot_i8_f32_neon`]'s, lane
/// for lane and tail for tail, so a batch equals the token path bit for bit.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_wide_f32_x4_neon(w: &[f32], xs: [&[f32]; 4]) -> [f32; 4] {
    debug_assert!(xs.iter().all(|x| x.len() == w.len()));
    // SAFETY: every slice holds `w.len()` values.
    unsafe {
        use core::arch::aarch64::*;
        let n = w.len();
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        let mut j = 0usize;
        while j + 16 <= n {
            let p = w.as_ptr().add(j);
            let ws = [vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))];
            for (a, x) in acc.iter_mut().zip(xs) {
                let x = x.as_ptr().add(j);
                a[0] = vfmaq_f32(a[0], ws[0], vld1q_f32(x));
                a[1] = vfmaq_f32(a[1], ws[1], vld1q_f32(x.add(4)));
                a[2] = vfmaq_f32(a[2], ws[2], vld1q_f32(x.add(8)));
                a[3] = vfmaq_f32(a[3], ws[3], vld1q_f32(x.add(12)));
            }
            j += 16;
        }
        let mut out = [0f32; 4];
        for (o, (a, x)) in out.iter_mut().zip(acc.iter().zip(xs)) {
            *o = vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
            for i in j..n {
                *o += w[i] * x[i];
            }
        }
        out
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_i8_f32_neon(w: &[u8], x: &[f32]) -> f32 {
    // SAFETY: callers uphold slice-length contracts (see call sites).
    unsafe {
        use core::arch::aarch64::*;
        let n = x.len();
        let wp = w.as_ptr() as *const i8;
        let xp = x.as_ptr();
        let (mut a0, mut a1, mut a2, mut a3) = (
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
        );
        let mut j = 0usize;
        while j + 16 <= n {
            let wb = vld1q_s8(wp.add(j));
            let lo = vmovl_s8(vget_low_s8(wb));
            let hi = vmovl_s8(vget_high_s8(wb));
            let w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
            let w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)));
            let w2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
            let w3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)));
            a0 = vfmaq_f32(a0, w0, vld1q_f32(xp.add(j)));
            a1 = vfmaq_f32(a1, w1, vld1q_f32(xp.add(j + 4)));
            a2 = vfmaq_f32(a2, w2, vld1q_f32(xp.add(j + 8)));
            a3 = vfmaq_f32(a3, w3, vld1q_f32(xp.add(j + 12)));
            j += 16;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        while j < n {
            sum += (*wp.add(j)) as f32 * *xp.add(j);
            j += 1;
        }
        sum
    }
}

#[allow(clippy::too_many_arguments)]
fn qmatvec(
    q: &[u8],
    rep: &[u8],
    row_scale: &[f32],
    x: &[f32],
    col_field: &[f32],
    dtype: TensorDtype,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    debug_assert_eq!(out.len(), rows);
    #[cfg(not(target_arch = "aarch64"))]
    let _ = rep;

    #[cfg(target_arch = "aarch64")]
    if sdot_enabled() {
        let act = if dtype == TensorDtype::Q8_2f {
            split_act_q8_2f(x, col_field)
        } else {
            split_act(x)
        };
        let out_addr = SendMut(out.as_mut_ptr());
        let run_range = |start: usize, end: usize| {
            q8_range_sdot(q, rep, row_scale, &act, cols, out_addr, start, end)
        };
        match pool {
            Some(pool) if rows >= 256 => pool.run_rows(rows, &run_range),
            _ => run_range(0, rows),
        }
        return;
    }
    // x86 A8W8 via AVX2 maddubs — same quantized-activation contract as
    // the SDOT path (CMF_AVX2=0 keeps the exact i8×f32 loop).
    #[cfg(target_arch = "x86_64")]
    if avx2_a8w8_enabled() {
        let act = if dtype == TensorDtype::Q8_2f {
            split_act_q8_2f(x, col_field)
        } else {
            split_act(x)
        };
        let out_addr = SendMut(out.as_mut_ptr());
        let run_range = |start: usize, end: usize| {
            q8_range_avx2(q, row_scale, &act, cols, out_addr, start, end)
        };
        match pool {
            Some(pool) if rows >= 256 => pool.run_rows(rows, &run_range),
            _ => run_range(0, rows),
        }
        return;
    }

    prescale_with(x, col_field, dtype, 1, |xs| {
        let out_addr = SendMut(out.as_mut_ptr());
        let run_range = move |start: usize, end: usize| {
            for o in start..end {
                let v = dot_i8_f32(&q[o * cols..(o + 1) * cols], xs) * row_scale[o];
                // SAFETY: disjoint row ranges per worker.
                unsafe { *out_addr.at(o) = v };
            }
        };
        match pool {
            Some(pool) if rows >= 256 => pool.run_rows(rows, &run_range),
            _ => run_range(0, rows),
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn qmatvec2(
    q: &[u8],
    row_scale: &[f32],
    x1: &[f32],
    x2: &[f32],
    col_field: &[f32],
    dtype: TensorDtype,
    rows: usize,
    cols: usize,
    o1: &mut [f32],
    o2: &mut [f32],
    pool: Option<&Pool>,
) {
    #[cfg(target_arch = "aarch64")]
    if sdot_enabled() {
        let a1s = if dtype == TensorDtype::Q8_2f {
            split_act_q8_2f(x1, col_field)
        } else {
            split_act(x1)
        };
        let a2s = if dtype == TensorDtype::Q8_2f {
            split_act_q8_2f(x2, col_field)
        } else {
            split_act(x2)
        };
        let p1 = SendMut(o1.as_mut_ptr());
        let p2 = SendMut(o2.as_mut_ptr());
        let run_range = |start: usize, end: usize| {
            q8_range2_sdot(q, row_scale, &a1s, &a2s, cols, p1, p2, start, end)
        };
        match pool {
            Some(pool) if rows >= 256 => pool.run_rows(rows, &run_range),
            _ => run_range(0, rows),
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_a8w8_enabled() {
        let a1s = if dtype == TensorDtype::Q8_2f {
            split_act_q8_2f(x1, col_field)
        } else {
            split_act(x1)
        };
        let a2s = if dtype == TensorDtype::Q8_2f {
            split_act_q8_2f(x2, col_field)
        } else {
            split_act(x2)
        };
        let p1 = SendMut(o1.as_mut_ptr());
        let p2 = SendMut(o2.as_mut_ptr());
        let run_range = |start: usize, end: usize| {
            q8_range2_avx2(q, row_scale, &a1s, &a2s, cols, p1, p2, start, end)
        };
        match pool {
            Some(pool) if rows >= 256 => pool.run_rows(rows, &run_range),
            _ => run_range(0, rows),
        }
        return;
    }

    prescale_with(x1, col_field, dtype, 1, |x1s| {
        prescale_with(x2, col_field, dtype, 2, |x2s| {
            let p1 = SendMut(o1.as_mut_ptr());
            let p2 = SendMut(o2.as_mut_ptr());
            let run_range = move |start: usize, end: usize| {
                for o in start..end {
                    let row = &q[o * cols..(o + 1) * cols];
                    let s1 = dot_i8_f32(row, x1s) * row_scale[o];
                    let s2 = dot_i8_f32(row, x2s) * row_scale[o];
                    // SAFETY: disjoint row ranges per worker.
                    unsafe {
                        *p1.at(o) = s1;
                        *p2.at(o) = s2;
                    }
                }
            };
            match pool {
                Some(pool) if rows >= 256 => pool.run_rows(rows, &run_range),
                _ => run_range(0, rows),
            }
        });
    });
}

#[derive(Clone, Copy)]
struct SendMut(*mut f32);
unsafe impl Send for SendMut {}
unsafe impl Sync for SendMut {}

impl SendMut {
    #[inline]
    fn at(self, i: usize) -> *mut f32 {
        unsafe { self.0.add(i) }
    }
}

#[cfg(test)]
mod tests {

    /// `q8_round` must be `round().clamp(±127) as i8` bit for bit: every
    /// half-integer, their neighbours one ulp either side, the clamp
    /// boundary, huge values, infinities and NaN, plus a dense sweep.
    #[test]
    fn q8_round_is_round_clamp() {
        let reference = |t: f32| t.round().clamp(-127.0, 127.0) as i8;
        let mut probe = vec![
            0.0f32,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            1e30,
            -1e30,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
        ];
        for k in -300i32..=300 {
            let h = k as f32 * 0.5;
            let up = f32::from_bits(h.to_bits() + 1);
            let down = f32::from_bits(h.to_bits().wrapping_sub(1));
            for t in [h, up, down] {
                probe.push(t);
                probe.push(-t);
            }
        }
        let mut t = -140.0f32;
        while t < 140.0 {
            probe.push(t);
            t += 0.000_731;
        }
        for t in probe {
            assert_eq!(q8_round(t), reference(t), "t = {t:e} ({:#x})", t.to_bits());
        }
    }

    use super::*;

    /// The f32 `matmat` walks the batch four positions a row at a time; every
    /// output must still be the scalar-order sum `matvec` gives, bit for bit
    /// (a 7-row batch covers the four-wide block and the remainder).
    #[test]
    fn f32_matmat_equals_matvec_bitwise() {
        let (rows, cols, b) = (5usize, 37usize, 7usize);
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 7919 % 113) as f32 - 56.0) / 37.0).collect();
        let xs: Vec<f32> = (0..b * cols).map(|i| ((i * 104_729 % 97) as f32 - 48.0) / 29.0).collect();
        let t = QTensor::from_f32(w, rows, cols);
        let mut out = vec![0f32; b * rows];
        t.matmat(&xs, b, &mut out, None);
        for bi in 0..b {
            let mut one = vec![0f32; rows];
            t.matvec(&xs[bi * cols..(bi + 1) * cols], &mut one, None);
            for o in 0..rows {
                assert_eq!(out[bi * rows + o].to_bits(), one[o].to_bits(), "bi {bi} row {o}");
            }
        }
    }

    /// A short batch on a pool splits the f32 GEMM over its output rows
    /// (it used to run on one core); the sums must not change by a bit.
    #[test]
    fn f32_matmat_row_split_on_pool_is_bitwise() {
        let (rows, cols, b) = (300usize, 37usize, 7usize);
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 7919 % 113) as f32 - 56.0) / 37.0).collect();
        let xs: Vec<f32> = (0..b * cols).map(|i| ((i * 104_729 % 97) as f32 - 48.0) / 29.0).collect();
        let t = QTensor::from_f32(w, rows, cols);
        let mut alone = vec![0f32; b * rows];
        t.matmat(&xs, b, &mut alone, None);
        let pool = Pool::new(3);
        let mut split = vec![0f32; b * rows];
        t.matmat(&xs, b, &mut split, Some(&pool));
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&alone), bits(&split));
    }

    #[test]
    fn q2tp_rows_match_the_integer_sum_and_each_other() {
        for gpr in [1usize, 2, 3, 4, 7, 8, 64] {
            let (rows, cols) = (3, gpr * GROUP_SIZE);
            let mix = |i: usize, k: u32| (i as u32).wrapping_mul(2654435761).wrapping_add(k).rotate_left(k % 31) as u8;
            let chunks: Vec<u8> = (0..rows * gpr * Q2TP_CHUNK).map(|i| mix(i, 7)).collect();
            let scales: Vec<f32> = (0..gpr).map(|g| 0.01 + (g * 13 % 17) as f32 * 0.003).collect();
            let xs: Vec<Vec<i8>> = (0..4).map(|t| (0..cols).map(|i| (mix(i, 11 + t) as i8).max(-127)).collect()).collect();
            let acts: Vec<Q2Act> = xs.iter().map(|x| Q2Act::new(x, gpr)).collect();
            for r in 0..rows {
                let four = dot_q2tp_rows_i8(&chunks, r, gpr, [&acts[0], &acts[1], &acts[2], &acts[3]], &scales);
                for (x, (act, got)) in xs.iter().zip(acts.iter().zip(four)) {
                    // Σ s·(c − 1.5)·x in f64, from the packed bytes
                    let want: f64 = (0..cols)
                        .map(|j| {
                            let (c, s) = q2tp_outlier(&chunks, r, gpr, j, &scales);
                            c as f64 * s as f64 * x[j] as f64
                        })
                        .sum();
                    assert!((want - got as f64).abs() <= 1e-3 * (1.0 + want.abs()), "gpr {gpr} row {r}: {want} {got}");
                    assert_eq!(got.to_bits(), dot_q2tp_row_i8(&chunks, r, gpr, act, &scales).to_bits());
                }
            }
        }
    }

    #[test]
    fn q2tp_i8_dot_matches_exact_on_grid() {
        // On-grid activations (±1 → sx=1/127, xq=±127 dequantizes
        // exactly, no outliers) must make the integer path agree with
        // the exact scalar walk to f32 rounding.
        let (rows, cols) = (5, 64);
        let gpr = cols / GROUP_SIZE;
        // Synthetic codes plane + a flat ladder: scales_into is not under
        // test here, so drive dot_q2tp_row_i8 / q2tp_row_exact directly
        // with hand-made scales.
        let chunks: Vec<u8> = (0..rows * gpr * Q2TP_CHUNK)
            .map(|i| (i as u32).wrapping_mul(2654435761) as u8)
            .collect();
        let scales: Vec<f32> = (0..gpr).map(|g| 0.5 + g as f32 * 0.25).collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let act = split_act(&x);
        assert!(
            act.outliers.is_empty(),
            "on-grid input must have no outliers"
        );
        let q2 = Q2Act::new(&act.xq, gpr);
        for r in 0..rows {
            let exact = q2tp_row_exact(&chunks, r, gpr, &x, &scales);
            let fast = dot_q2tp_row_i8(&chunks, r, gpr, &q2, &scales) * act.sx;
            assert!(
                (exact - fast).abs() <= exact.abs() * 1e-5 + 1e-5,
                "row {r}: exact {exact} vs i8 {fast}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q2tp_avx2_dot_matches_scalar_for_random_patterns() {
        // Compare the release AVX2 integer dot against the scalar oracle over
        // arbitrary packed bytes/activation signs.  This guards the exact
        // table-load path used after rejecting a faster-looking decoder whose
        // full-checkpoint greedy output drifted.
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x9e3779b9u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for _ in 0..20_000 {
            let mut ch = [0u8; Q2TP_CHUNK];
            let mut x = [0i8; GROUP_SIZE];
            for b in &mut ch {
                *b = next() as u8;
            }
            for v in &mut x {
                *v = (next() >> 24) as i8;
            }
            let mut reference = 0i32;
            for (k, &b) in ch.iter().enumerate() {
                reference += (b & 3) as i32 * x[k * 4] as i32;
                reference += ((b >> 2) & 3) as i32 * x[k * 4 + 1] as i32;
                reference += ((b >> 4) & 3) as i32 * x[k * 4 + 2] as i32;
                reference += ((b >> 6) & 3) as i32 * x[k * 4 + 3] as i32;
            }
            // SAFETY: guarded by the runtime AVX2 feature check and fixed
            // 8-byte/32-byte slice lengths above.
            let got = unsafe { q2tp_code_dot_avx2(&ch, &x) };
            assert_eq!(got, reference, "packed q2 lane mismatch");
        }
    }

    #[test]
    fn q2tp_affine_fuses_half_scale_correction_without_changing_raw_decode() {
        let (rows, cols) = (1usize, GROUP_SIZE);
        let mut bytes = vec![0u8; Q2TP_CHUNK + 4 + 1];
        // Repeating symbols 0,1,2,0 at unit scale.  q2tp's raw B is
        // (c-1.5), while the affine Prism operator is (c-1.0).
        bytes[..Q2TP_CHUNK].fill(0x24); // codes 0,1,2,0 in LSB-first order
        bytes[Q2TP_CHUNK..Q2TP_CHUNK + 2].copy_from_slice(&0u16.to_le_bytes());
        bytes[Q2TP_CHUNK + 2..Q2TP_CHUNK + 4].copy_from_slice(&0u16.to_le_bytes());
        bytes[Q2TP_CHUNK + 4] = 1; // dtype16 rung 1 = 1.0
        let x = vec![1.0f32; cols];
        let mut raw = vec![0.0f32; rows];
        let mut affine = vec![0.0f32; rows];
        q2tp_matvec_for_test(&bytes, &x, rows, cols, &mut raw);
        q2tp_affine_matvec_for_test(&bytes, &x, rows, cols, &mut affine);
        assert_eq!(raw, vec![-24.0]);
        assert_eq!(affine, vec![-8.0]);
        assert!((affine[0] - (raw[0] + 0.5 * cols as f32)).abs() < 1e-6);
    }

    #[test]
    fn q2tp_host_many_matches_per_row_matmat() {
        let (rows, cols, b) = (9usize, 64usize, 7usize);
        let (lad_off, codes, stride) = cortiq_core::quant::q2tp_sections(rows, cols);
        let mut bytes = vec![0u8; codes + rows * stride];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = ((i * 73 + 19) % 251) as u8;
        }
        // Force valid non-zero f16 ladders at `lad_off..codes` and valid rung codes in `1..=30`.
        let gpr = cols / GROUP_SIZE;
        for r in 0..rows {
            let rung = cortiq_core::quant::f32_to_f16(0.25 + r as f32 * 0.05).to_le_bytes();
            let lo = lad_off + r * 4;
            bytes[lo..lo + 2].copy_from_slice(&rung);
            bytes[lo + 2..lo + 4].copy_from_slice(&cortiq_core::quant::f32_to_f16(0.01).to_le_bytes());
            let c0 = codes + r * stride;
            bytes[c0..c0 + gpr].fill(1);
        }
        let xs: Vec<Vec<f32>> = (0..b).map(|t| (0..cols).map(|c| ((t * 17 + c * 13) % 29) as f32 * 0.12 - 1.5).collect()).collect();
        let xrefs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let x_offs: Vec<usize> = (0..b).collect();
        let mut out_many = vec![0.0f32; b * rows];
        let mut batches = vec![HostBatch {
            dtype: TensorDtype::Q2TiledP,
            bytes: &bytes,
            rows,
            x_offs: &x_offs,
            out: &mut out_many,
        }];
        let pool = Pool::new(2);
        assert!(tiledp_matmat_host_many(&mut batches, &xrefs, cols, Some(&pool), false));
        for (t, x) in xs.iter().enumerate() {
            let mut single = vec![0.0f32; rows];
            assert!(tiledp_rows_host(TensorDtype::Q2TiledP, &bytes, x, rows, cols, &mut single, None, false));
            for r in 0..rows {
                assert_eq!(out_many[t * rows + r].to_bits(), single[r].to_bits(), "token {t} row {r}");
            }
        }
    }

    /// Under exact float activations (an Embryo file's default) the batched
    /// q8 GEMM of a prefill must compute what the token path's `qmatvec`
    /// computes, bit for bit: four-token blocks, the token tail, a 16-lane
    /// body and a scalar column tail.
    #[test]
    fn exact_q8_matmat_equals_token_matvec_cell_for_cell() {
        use std::borrow::Cow;
        super::float_activations_scope(|| {
            let (rows, cols, b) = (5usize, 70usize, 7usize);
            let q: Vec<u8> = (0..rows * cols).map(|i| ((i * 37 + 11) % 255) as u8).collect();
            let row_scale: Vec<f32> = (0..rows).map(|r| 0.01 + r as f32 * 0.003).collect();
            let xs: Vec<Vec<f32>> = (0..b)
                .map(|t| (0..cols).map(|j| ((t * 31 + j * 17) % 23) as f32 * 0.137 - 1.4).collect())
                .collect();
            let pre: Vec<Cow<'_, [f32]>> = xs.iter().map(|x| Cow::Borrowed(x.as_slice())).collect();
            let mut out = vec![0f32; b * rows];
            super::qmatmat(&q, &row_scale, &pre, rows, cols, &mut out, None);
            for (t, x) in xs.iter().enumerate() {
                let mut one = vec![0f32; rows];
                super::qmatvec(
                    &q,
                    &[],
                    &row_scale,
                    x,
                    &[],
                    cortiq_core::TensorDtype::Q8Row,
                    rows,
                    cols,
                    &mut one,
                    None,
                );
                for r in 0..rows {
                    assert_eq!(out[t * rows + r].to_bits(), one[r].to_bits(), "token {t} row {r}");
                }
            }
        });
    }

    /// The strip GEMM holds in every cell one chain of fmas in the order of the
    /// sum, whatever the tails, the strides and the depth blocks.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_gemm_is_one_chain_of_fmas_a_cell() {
        for (m, n, k) in [(1usize, 1usize, 1usize), (8, 12, 4), (9, 133, 16), (7, 11, 3), (128, 64, 600), (13, 25, 257), (3, 12, 0)] {
            let (lda, ldb, ldt, ldc) = (k + 3, n + 2, k + 5, n + 1);
            let num = |i: usize| ((i * 37 + 11) % 101) as f32 * 0.013 - 0.6;
            let a: Vec<f32> = (0..m * lda).map(num).collect();
            let b: Vec<f32> = (0..k * ldb).map(|i| num(i * 3)).collect();
            let mut t = vec![7.0f32; n * ldt];
            for p in 0..k {
                for j in 0..n {
                    t[j * ldt + p] = b[p * ldb + j];
                }
            }
            for (way, b, ldb) in [(false, &b, ldb), (true, &t, ldt)] {
                let mut c = vec![9.0f32; m * ldc];
                super::neon_gemm_rm(m, n, k, 0.3, &a, lda, b, ldb, way, &mut c, ldc);
                for i in 0..m {
                    for j in 0..n {
                        let mut sum = 0f32;
                        for p in 0..k {
                            sum = a[i * lda + p].mul_add(t[j * ldt + p], sum);
                        }
                        assert_eq!(c[i * ldc + j].to_bits(), (sum * 0.3).to_bits(), "{m}x{n}x{k} {way} cell {i},{j}");
                    }
                    assert_eq!(c[i * ldc + n], 9.0, "past the row");
                }
            }
        }
    }

    /// The ARM prompt panels (`arm_panel`) are an order of work, not another
    /// sum: a batch wider than a panel, with a column tail, a row tail and
    /// the pool, holds in every cell what that column alone gives.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn arm_prompt_panels_change_no_bit() {
        use std::borrow::Cow;
        let _alt = super::Q4TP_ALT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !super::sdot_enabled() {
            return;
        }
        let pool = crate::pool::Pool::new(3);
        // Under `accel_pays`, or macOS would take the whole batch to the AMX.
        for &(rows, cols, b) in &[(33usize, 96usize, 71usize), (130, 576, 70), (2, 2304, 11), (1, 64, 5)] {
            let xs: Vec<Vec<f32>> = (0..b)
                .map(|t| (0..cols).map(|j| ((t * 131 + j * 17) % 97) as f32 * 0.037 - 1.7 + if j == t { 40.0 } else { 0.0 }).collect())
                .collect();
            let pre: Vec<Cow<'_, [f32]>> = xs.iter().map(|x| Cow::Borrowed(x.as_slice())).collect();
            let same = |what: &str, all: &[f32], one: &dyn Fn(&Cow<'_, [f32]>, &mut [f32])| {
                let mut o = vec![0f32; rows];
                for (t, x) in pre.iter().enumerate() {
                    one(x, &mut o);
                    for r in 0..rows {
                        assert_eq!(all[t * rows + r].to_bits(), o[r].to_bits(), "{what} {rows}x{cols} column {t} row {r}");
                    }
                }
            };
            let q: Vec<u8> = (0..rows * cols).map(|i| ((i * 37 + 11) % 255) as u8).collect();
            let row_scale: Vec<f32> = (0..rows).map(|r| 0.01 + r as f32 * 0.003).collect();
            let mut all = vec![0f32; b * rows];
            super::qmatmat(&q, &row_scale, &pre, rows, cols, &mut all, Some(&pool));
            same("q8", &all, &|x, o| super::qmatmat(&q, &row_scale, std::slice::from_ref(x), rows, cols, o, None));
            super::float_activations_scope(|| {
                super::qmatmat(&q, &row_scale, &pre, rows, cols, &mut all, Some(&pool));
                same("q8 f32", &all, &|x, o| super::qmatmat(&q, &row_scale, std::slice::from_ref(x), rows, cols, o, None));
            });

            let n = cortiq_core::quant::expected_nbytes(cortiq_core::TensorDtype::Q4TiledP, &[rows, cols]).unwrap();
            let mut bytes: Vec<u8> = (0..n).map(|i| (i * 61 % 251) as u8).collect();
            let (params, _, _) = cortiq_core::quant::q4tp_sections(rows, cols);
            for r in 0..rows {
                let o = params + r * 4;
                bytes[o..o + 2].copy_from_slice(&cortiq_core::quant::f32_to_f16(-4.0).to_le_bytes());
                bytes[o + 2..o + 4].copy_from_slice(&cortiq_core::quant::f32_to_f16(0.1).to_le_bytes());
            }
            let (view, gpr) = (super::Q4tpView::new(&bytes, rows, cols), cols / 32);
            let flat: Vec<f32> = xs.concat();
            super::q4tp_matmat_with(&bytes, &flat, b, rows, cols, &mut all, Some(&pool), false);
            // Every cell is the row dot's, of the whole fours and of the tail.
            same("q4tp", &all, &|x, o| {
                let act = super::split_act(x);
                let mut sc = vec![0f32; gpr];
                for (r, o) in o.iter_mut().enumerate() {
                    view.scales_into(r, gpr, &mut sc);
                    *o = super::dot_q4tp_row_i8(view.nib, r, gpr, &act, &sc) * act.sx;
                    for &(j, xv) in &act.outliers {
                        let (w, s) = super::q4tp_outlier(view.nib, r, gpr, j, &sc);
                        *o += w * s * xv;
                    }
                }
            });
        }
    }

    /// The vector split is the plain one's bytes, and steps aside for an outlier.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn a_split_in_vectors_is_the_plain_one() {
        for n in [32usize, 96, 960, 2560] {
            let x: Vec<f32> = (0..n).map(|j| (((j * 7919) % 1009) as f32 - 504.0) * 0.0037).collect();
            let a = super::split_act_neon(&x).expect("no outlier here");
            let top = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert_eq!(a.sx, top / 127.0);
            let want: Vec<i8> = x.iter().map(|v| super::q8_round(v * (1.0 / a.sx))).collect();
            assert_eq!(a.xq, want);
            assert_eq!(a.planes, super::planes_of(&want));
            let mut sums = Vec::new();
            super::xg8_fill(&want, &mut sums);
            assert_eq!(a.xg8, sums);
            assert_eq!(a.xsum, want.iter().map(|v| *v as i32).sum::<i32>());
            let mut far = x.clone();
            far[n / 2] = 1e4;
            assert!(super::split_act_neon(&far).is_none() == (n > 64));
            far[n / 2] = f32::NAN;
            assert!(super::split_act_neon(&far).is_none());
        }
        assert!(super::split_act_neon(&[1.0; 40]).is_none());
        let zero = super::split_act_neon(&[0.0; 64]).unwrap();
        assert!(zero.sx == 1.0 && zero.xq.iter().all(|v| *v == 0));
    }

    /// A value alone and a value in a vector: one exponent, one activation.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn one_exponent_for_a_value_and_a_vector() {
        let x: Vec<f32> = (0..4001).map(|i| (i as f32 - 2000.0) * 0.0553).chain([0.0, -0.0, 1e30, -1e3, 87.9, -88.1]).collect();
        let u: Vec<f32> = (0..x.len()).map(|i| 0.5 - (i % 7) as f32).collect();
        let mut g = x.clone();
        crate::attention::silu_mul(&mut g, &u);
        for ((x, u), g) in x.iter().zip(&u).zip(&g) {
            let alone = crate::inference::silu(*x) * u;
            assert_eq!(alone.to_bits(), g.to_bits(), "silu({x})");
            assert_eq!(super::silu_mul_limited(*x, *u, 0.0).to_bits(), g.to_bits());
            let want = *x as f64 / (1.0 + (-*x as f64).exp()) * *u as f64;
            assert!((*g as f64 - want).abs() <= 1e-6 * want.abs() + 1e-30, "silu({x}): {g} against {want}");
        }
    }

    /// Every f16 number's power of two is the one the plain ladder takes.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn powers_of_two_are_the_ladders() {
        let mut off = 0;
        for at in (0..=u16::MAX).step_by(4) {
            let x: [u16; 4] = std::array::from_fn(|i| at + i as u16);
            let mut got = [0f32; 4];
            // SAFETY: four u16 in, four f32 out.
            unsafe { core::arch::aarch64::vst1q_f32(got.as_mut_ptr(), super::exp2_f16(core::arch::aarch64::vld1_u16(x.as_ptr()))) };
            for (x, got) in x.iter().zip(got) {
                let x = cortiq_core::quant::f16_to_f32(*x);
                let want = (x as f64).exp2() as f32;
                if x.is_finite() && want.to_bits() != got.to_bits() {
                    off += 1;
                    eprintln!("2^{x}: {want:e} against {got:e}");
                }
            }
        }
        assert_eq!(off, 0);
    }

    /// The ladders come eight rows at a time and stay a while: whatever the
    /// order of the rows and of the matrices, a row's are its own, and a row
    /// dot is the sum of its products.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q4tp_rows_decoded_together_are_the_rows() {
        let (rows, cols) = (21usize, 32 * 11);
        let gpr = cols / 32;
        let make = |seed: usize| {
            let n = cortiq_core::quant::expected_nbytes(cortiq_core::TensorDtype::Q4TiledP, &[rows, cols]).unwrap();
            let mut bytes: Vec<u8> = (0..n).map(|i| ((i + seed) * 61 % 251) as u8).collect();
            let (params, _, _) = cortiq_core::quant::q4tp_sections(rows, cols);
            for r in 0..rows {
                let o = params + r * 4;
                bytes[o..o + 2].copy_from_slice(&cortiq_core::quant::f32_to_f16(-5.0 + (r * 7 + seed) as f32 * 0.03).to_le_bytes());
                bytes[o + 2..o + 4].copy_from_slice(&cortiq_core::quant::f32_to_f16(0.05 + r as f32 * 0.01).to_le_bytes());
            }
            bytes
        };
        let all = [make(1), make(2), make(3)];
        let x: Vec<f32> = (0..cols).map(|j| ((j * 17) % 97) as f32 * 0.037 - 1.7).collect();
        let act = super::split_act(&x);
        for i in 0..rows * 3 * 2 {
            let (m, r) = (i % 3, if i % 2 == 0 { i / 3 % rows } else { (i * 13) % rows });
            for zero_rung in [false, true] {
                let mut v = super::Q4tpView::new(&all[m], rows, cols);
                v.zero_rung = zero_rung;
                let tab = if zero_rung { super::q2tp_ladder(v.params, r) } else { super::q4tp_ladder(v.params, r) };
                let mut sc = vec![0f32; gpr];
                v.scales_into(r, gpr, &mut sc);
                let codes = &v.codes[r * v.stride..];
                for (g, s) in sc.iter().enumerate() {
                    assert_eq!(s.to_bits(), tab[super::q4tp_code(codes, g)].to_bits(), "matrix {m} row {r} group {g}");
                }
                if !super::sdot_enabled() {
                    continue;
                }
                let want: f64 = (0..cols)
                    .map(|j| {
                        let (w, s) = super::q4tp_outlier(v.nib, r, gpr, j, &sc);
                        w as f64 * s as f64 * act.xq[j] as f64
                    })
                    .sum();
                let size: f64 = sc.iter().map(|s| *s as f64 * 127.0).sum();
                let got = super::dot_q4tp_row_i8(v.nib, r, gpr, &act, &sc) as f64;
                assert!((got - want).abs() <= 1e-5 * size, "matrix {m} row {r}: {got} against {want}");
            }
        }
    }

    #[test]
    fn q8_row_dot_fast_matches_scalar() {
        // The per-arch fast dot must agree with the exact scalar oracle
        // (same contract the fused q8 FFN arm rides on).
        let cols = 96;
        let row: Vec<u8> = (0..cols)
            .map(|i| ((i * 37 % 251) - 125) as i8 as u8)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.13).sin()).collect();
        let act = split_act(&x);
        let fast = q8_row_dot(&row, &act);
        let scalar = q8_row_dot_scalar(&row, &act);
        assert!(
            (fast - scalar).abs() <= scalar.abs() * 1e-5 + 1e-5,
            "fast {fast} vs scalar {scalar}"
        );
    }

    #[test]
    fn f32_matvec_matches_matvec_rows_bitexact() {
        let (rows, cols) = (300, 40);
        let w: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.017).sin()).collect();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.05).cos()).collect();
        let qt = QTensor::from_f32(w.clone(), rows, cols);

        let mut a = vec![0.0f32; rows];
        matvec_rows(None, &w, &x, &mut a);
        let mut b = vec![0.0f32; rows];
        qt.matvec(&x, &mut b, None);
        assert_eq!(a, b);
    }

    #[test]
    fn sdot_kernel_exact_on_grid() {
        // Activations already on the i8 grid (±1 with amax=1 → sx=1/127,
        // xq=±127 dequantizes EXACTLY) → the SDOT path must match the
        // exact f32 dot to float rounding. This isolates kernel
        // correctness from quantization noise.
        eprintln!("sdot_enabled = {}", sdot_enabled());
        let (rows, cols) = (9, 80); // odd rows → exercises 4-row + tail
        let w: Vec<u8> = (0..rows * cols)
            .map(|i| (((i * 37) % 251) as i32 - 125) as i8 as u8)
            .collect();
        let scales: Vec<f32> = (0..rows).map(|o| 0.005 + o as f32 * 0.001).collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| match i % 3 {
                0 => 1.0,
                1 => -1.0,
                _ => 0.0,
            })
            .collect();
        let mut a = vec![0.0f32; rows];
        qmatvec(
            &w,
            &[],
            &scales,
            &x,
            &[],
            TensorDtype::Q8Row,
            rows,
            cols,
            &mut a,
            None,
        );
        for o in 0..rows {
            let mut acc = 0.0f32;
            for j in 0..cols {
                acc += (w[o * cols + j] as i8) as f32 * x[j];
            }
            let expect = acc * scales[o];
            assert!(
                (a[o] - expect).abs() < 1e-3 * expect.abs().max(1e-3),
                "row {o}: {} vs {expect}",
                a[o]
            );
        }
    }

    #[test]
    fn q1_tbl_fast_path_matches_reference() {
        // gpr = 8 exercises the TBL pair-load fast loop, and the LAST
        // row's final 4-tile window trips the 4B-overread guard (the
        // payload ends exactly at the last tile) — both paths must
        // agree with the dequant reference.
        let (rows, cols) = (5, 256);
        let gpr = cols / GROUP_SIZE;
        let mut bytes = Vec::new();
        for t in 0..rows * gpr {
            let s = 0.007 + (t % 11) as f32 * 0.004;
            bytes.extend_from_slice(&cortiq_core::quant::f32_to_f16(s).to_le_bytes());
            for j in 0..4 {
                bytes.push(((t * 53 + j * 89 + 7) % 249) as u8);
            }
        }
        let x: Vec<f32> = (0..cols)
            .map(|i| if (i * 5) % 7 < 3 { 1.0 } else { -1.0 })
            .collect();
        let mut w = vec![0.0f32; rows * cols];
        cortiq_core::quant::dequant_q1(&bytes, &mut w);
        let mut got = vec![0.0f32; rows];
        q1_matvec(&bytes, &x, rows, cols, &mut got, None);
        for o in 0..rows {
            let expect: f32 = (0..cols).map(|j| w[o * cols + j] * x[j]).sum();
            assert!(
                (got[o] - expect).abs() < 1e-3 * expect.abs().max(1e-3),
                "row {o}: {} vs {expect}",
                got[o]
            );
        }
        // Blocked 1×4 batch (b=5: one quad + remainder) must equal the
        // single-matvec path bit-for-bit.
        let b = 5usize;
        let mut xs_all = Vec::new();
        for bi in 0..b {
            xs_all.extend(x.iter().map(|v| if bi % 2 == 0 { *v } else { -*v }));
        }
        let mut mm = vec![0.0f32; b * rows];
        q1_matmat(&bytes, &xs_all, b, rows, cols, &mut mm, None);
        for bi in 0..b {
            let mut single = vec![0.0f32; rows];
            q1_matvec(
                &bytes,
                &xs_all[bi * cols..(bi + 1) * cols],
                rows,
                cols,
                &mut single,
                None,
            );
            assert_eq!(&mm[bi * rows..(bi + 1) * rows], &single[..], "stream {bi}");
        }
    }

    #[test]
    fn q1_kernels_match_exact_reference() {
        // Synthetic q1 payload: 6-byte tiles [f16 scale][4B bits].
        let (rows, cols) = (7, 96);
        let gpr = cols / GROUP_SIZE;
        let mut bytes = Vec::new();
        for t in 0..rows * gpr {
            let s = 0.01 + (t % 13) as f32 * 0.003;
            bytes.extend_from_slice(&cortiq_core::quant::f32_to_f16(s).to_le_bytes());
            for j in 0..4 {
                bytes.push(((t * 31 + j * 97) % 251) as u8);
            }
        }
        // On-grid activations (±1, amax 1) → the SDOT path is exact.
        let x: Vec<f32> = (0..cols)
            .map(|i| if i % 3 == 0 { 1.0 } else { -1.0 })
            .collect();
        // Reference through the core dequant.
        let mut w = vec![0.0f32; rows * cols];
        cortiq_core::quant::dequant_q1(&bytes, &mut w);
        let mut expect = vec![0.0f32; rows];
        for o in 0..rows {
            expect[o] = (0..cols).map(|j| w[o * cols + j] * x[j]).sum();
        }
        let mut got = vec![0.0f32; rows];
        q1_matvec(&bytes, &x, rows, cols, &mut got, None);
        for o in 0..rows {
            assert!(
                (got[o] - expect[o]).abs() < 1e-3 * expect[o].abs().max(1e-3),
                "row {o}: {} vs {}",
                got[o],
                expect[o]
            );
        }
        // Pair and batch paths agree with the single path.
        let x2: Vec<f32> = x.iter().map(|v| -v).collect();
        let (mut a1, mut a2) = (vec![0.0f32; rows], vec![0.0f32; rows]);
        q1_matvec2(&bytes, &x, &x2, rows, cols, &mut a1, &mut a2, None);
        assert_eq!(a1, got);
        let mut xs = x.clone();
        xs.extend_from_slice(&x2);
        let mut mm = vec![0.0f32; 2 * rows];
        q1_matmat(&bytes, &xs, 2, rows, cols, &mut mm, None);
        assert_eq!(&mm[..rows], got.as_slice());
        assert_eq!(&mm[rows..], a2.as_slice());
    }

    /// A Bonsai-shaped q1 payload (one f16 scale per 128-group, stored in
    /// all four tiles; pseudo-random signs) and its q1g repack.
    fn q1_q1g_pair(rows: usize, cols: usize, salt: usize) -> (Vec<u8>, Vec<u8>) {
        let tiles = rows * cols / GROUP_SIZE;
        let mut q1 = Vec::with_capacity(tiles * Q1_TILE);
        for t in 0..tiles {
            let s = 0.004 + ((t / 4 * 37 + salt) % 29) as f32 * 0.0011;
            q1.extend_from_slice(&cortiq_core::quant::f32_to_f16(s).to_le_bytes());
            let bits = ((t * 2_654_435_761 + salt * 40_503) as u32).rotate_left((t % 31) as u32);
            q1.extend_from_slice(&bits.to_le_bytes());
        }
        let rp = cortiq_core::quant::repack_q1_to_q1g(&q1, rows, cols, 0.0);
        assert_eq!(rp.differing, 0, "uniform scales repack exactly");
        (q1, rp.data)
    }

    /// Activations off the int8 grid with two outlier channels, so the
    /// A8W8 path quantizes AND takes the exact outlier correction.
    fn q1g_test_x(cols: usize, salt: usize) -> Vec<f32> {
        let mut x: Vec<f32> = (0..cols)
            .map(|i| ((i * 13 + salt * 7) as f32 * 0.071).sin() * 0.9)
            .collect();
        x[3 % cols] = 41.0;
        x[(cols / 2 + 5) % cols] = -37.5;
        x
    }

    /// Every CPU row kernel of q1g returns the q1 kernel's f32 BIT FOR BIT
    /// on a uniform-scale repack: A8W8 rows (SIMD of this machine, and the
    /// x86 AVX2/VNNI twins directly), the exact scalar rows (CMF_SDOT=0
    /// contract), the outlier term, the drivers (matvec, matvec2, matmat
    /// with the blocked 1×4 quad + remainder) — including gpr = 4 and the
    /// last row, where q1's pair load falls back to its scalar tail.
    #[test]
    fn q1g_cpu_kernels_equal_q1_bit_for_bit() {
        for &(rows, cols) in &[(3usize, 128usize), (5, 256), (9, 2048), (2, 6144)] {
            let gpr = cols / GROUP_SIZE;
            let (q1, q1g) = q1_q1g_pair(rows, cols, rows + cols);
            let (wa, wb) = (BinW::Q1(&q1), BinW::q1g(&q1g, rows, cols));
            let x = q1g_test_x(cols, rows);
            let act = split_act(&x);
            assert!(!act.outliers.is_empty(), "test wants the outlier path");
            let gsum = q1_group_sums(&act.xq, gpr);
            for r in 0..rows {
                let (a, b) = (wa.row_exact(r, gpr, &x), wb.row_exact(r, gpr, &x));
                assert_eq!(a.to_bits(), b.to_bits(), "{rows}x{cols} exact row {r}");
                let (a, b) = (
                    wa.dot_i8(r, gpr, &act.xq, &gsum),
                    wb.dot_i8(r, gpr, &act.xq, &gsum),
                );
                assert_eq!(a.to_bits(), b.to_bits(), "{rows}x{cols} i8 row {r}");
                for j in [0, 31, 32, 127, cols - 1] {
                    let (a, b) = (wa.outlier(r, gpr, j), wb.outlier(r, gpr, j));
                    assert_eq!(
                        (a.0.to_bits(), a.1.to_bits()),
                        (b.0.to_bits(), b.1.to_bits())
                    );
                }
                #[cfg(target_arch = "x86_64")]
                if avx2_enabled() {
                    let sc = cortiq_core::quant::q1g_scale_offset(rows, cols);
                    // SAFETY: AVX2 checked; payloads sized for (rows, cols).
                    unsafe {
                        let a = dot_q1_row_avx2(&q1, r, gpr, &act.xq, &gsum);
                        let b = dot_q1g_row_avx2(&q1g, sc, r, gpr, &act.xq, &gsum);
                        assert_eq!(a.to_bits(), b.to_bits(), "avx2 row {r}");
                    }
                    if std::is_x86_feature_detected!("avx512vnni")
                        && std::is_x86_feature_detected!("avx512bw")
                        && std::is_x86_feature_detected!("avx512vl")
                    {
                        // SAFETY: VNNI family detected just above.
                        unsafe {
                            let a = dot_q1_row_vnni(&q1, r, gpr, &act.xq, &gsum);
                            let b = dot_q1g_row_vnni(&q1g, sc, r, gpr, &act.xq, &gsum);
                            assert_eq!(a.to_bits(), b.to_bits(), "vnni row {r}");
                        }
                    }
                }
            }
            // Drivers: single, pair, batch (b = 5: one blocked quad + one).
            let (mut ga, mut gb) = (vec![0f32; rows], vec![0f32; rows]);
            bin_matvec(wa, &x, rows, cols, &mut ga, None);
            bin_matvec(wb, &x, rows, cols, &mut gb, None);
            assert_eq!(ga, gb, "{rows}x{cols} matvec");
            let x2 = q1g_test_x(cols, rows + 1);
            let (mut a1, mut a2, mut b1, mut b2) = (
                vec![0f32; rows],
                vec![0f32; rows],
                vec![0f32; rows],
                vec![0f32; rows],
            );
            bin_matvec2(wa, &x, &x2, rows, cols, &mut a1, &mut a2, None);
            bin_matvec2(wb, &x, &x2, rows, cols, &mut b1, &mut b2, None);
            assert_eq!((&a1, &a2), (&b1, &b2), "{rows}x{cols} matvec2");
            let b = 5usize;
            let xs: Vec<f32> = (0..b).flat_map(|k| q1g_test_x(cols, k * 3 + 2)).collect();
            let (mut ma, mut mb) = (vec![0f32; b * rows], vec![0f32; b * rows]);
            bin_matmat(wa, &xs, b, rows, cols, &mut ma, None);
            bin_matmat(wb, &xs, b, rows, cols, &mut mb, None);
            assert_eq!(ma, mb, "{rows}x{cols} matmat");
            // The blocked 1×4 kernels directly (the driver only takes them
            // under CMF_X86_BLOCKED / SDOT, a process-wide switch).
            let acts: Vec<(SplitAct, Vec<i32>)> = (0..4)
                .map(|k| {
                    let a = split_act(&xs[k * cols..(k + 1) * cols]);
                    let g = q1_group_sums(&a.xq, gpr);
                    (a, g)
                })
                .collect();
            let xq4: [&[i8]; 4] = std::array::from_fn(|k| acts[k].0.xq.as_slice());
            let gs4: [&[i32]; 4] = std::array::from_fn(|k| acts[k].1.as_slice());
            for r in 0..rows {
                #[cfg(target_arch = "x86_64")]
                if avx2_enabled() {
                    // SAFETY: AVX2 checked; payloads sized for (rows, cols).
                    let (a, b) = unsafe {
                        (
                            wa.dot_1x4_x86(r, gpr, xq4, gs4),
                            wb.dot_1x4_x86(r, gpr, xq4, gs4),
                        )
                    };
                    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "1x4 row {r}");
                }
                #[cfg(target_arch = "aarch64")]
                if sdot_enabled() {
                    // SAFETY: SDOT checked; payloads sized for (rows, cols).
                    let (a, b) = unsafe {
                        (
                            wa.dot_1x4_sdot(r, gpr, xq4, gs4),
                            wb.dot_1x4_sdot(r, gpr, xq4, gs4),
                        )
                    };
                    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "1x4 row {r}");
                }
                let _ = (r, &xq4, &gs4);
            }
        }
    }

    /// CPU kernel A/B, q1 vs q1g matvec (A8W8 path of this machine, the
    /// exact path too), Bonsai-1.7B decode shapes, arms alternated every
    /// round, medians printed. `CMF_THREADS` sets the pool (default 8).
    /// `cargo test -p cortiq-engine --release --lib q1g_cpu_matvec_speed --
    /// --ignored --nocapture`
    #[test]
    #[ignore]
    fn q1g_cpu_matvec_speed() {
        use crate::pool::Pool;
        let threads = std::env::var("CMF_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8usize);
        let pool = Pool::new(threads);
        for &(name, rows, cols, reps) in &[
            ("gate/up_proj", 6144usize, 2048usize, 41usize),
            ("down_proj", 2048, 6144, 41),
            ("lm_head", 151_669, 2048, 9),
        ] {
            let (q1, q1g) = q1_q1g_pair(rows, cols, 3);
            let (wa, wb) = (BinW::Q1(&q1), BinW::q1g(&q1g, rows, cols));
            let x = q1g_test_x(cols, 1);
            let mut out = vec![0f32; rows];
            let mut time = |w: BinW| {
                let t0 = std::time::Instant::now();
                bin_matvec(w, &x, rows, cols, &mut out, Some(&pool));
                t0.elapsed().as_secs_f64()
            };
            let _ = (time(wa), time(wb));
            let (mut ta, mut tb) = (Vec::new(), Vec::new());
            for r in 0..reps {
                if r % 2 == 0 {
                    ta.push(time(wa));
                    tb.push(time(wb));
                } else {
                    tb.push(time(wb));
                    ta.push(time(wa));
                }
            }
            ta.sort_by(|a, b| a.partial_cmp(b).unwrap());
            tb.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (ma, mb) = (ta[reps / 2], tb[reps / 2]);
            eprintln!(
                "cpu x{threads} a8w8={} {name:>12} {rows}x{cols}: q1 {:8.1} us | q1g {:8.1} us | q1g/q1 time {:.3}",
                a8w8_enabled(),
                ma * 1e6,
                mb * 1e6,
                mb / ma
            );
        }
    }

    /// Column factors set on a mapped f16 matrix act as scaled weights on every
    /// host path, and taking them off leaves the matrix as it was.
    #[test]
    fn f16_column_factors_scale_the_weights() {
        use crate::pool::Pool;
        use cortiq_core::{CmfHeader, CmfModel, TensorSpec, quant::f32_to_f16};
        let (rows, cols) = (48usize, 64usize);
        // Factors and weights whose products are exact in f16.
        let factor: Vec<f32> = (0..cols).map(|c| [1.0, 0.5, 0.0, 0.25][c % 4]).collect();
        let weight = |i: usize| ((i * 37 % 101) as f32 - 50.0) / 16.0;
        let data = |f: &dyn Fn(usize) -> f32| (0..rows * cols).flat_map(|i| f32_to_f16(f(i)).to_le_bytes()).collect::<Vec<u8>>();
        let header: CmfHeader = serde_json::from_value(serde_json::json!({
            "format": "cmf", "version": cortiq_core::CMF_VERSION,
            "arch": {"arch_name": "tiny-f16", "hidden_size": rows,
                "intermediate_size": cols, "num_layers": 1, "num_attention_heads": 2,
                "num_kv_heads": 1, "head_dim": 24, "vocab_size": rows,
                "layer_types": ["FullAttention"], "rms_norm_eps": 1e-6,
                "max_position_embeddings": 8},
            "quant_type": "F16"
        }))
        .unwrap();
        let spec = |name: &str, data: Vec<u8>| TensorSpec { name: name.into(), dtype: TensorDtype::F16, shape: vec![rows, cols], data };
        let specs = [spec("plain", data(&weight)), spec("scaled", data(&|i| weight(i) * factor[i % cols]))];
        let dir = std::env::temp_dir().join(format!("cmf-f16-columns-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.cmf");
        CmfModel::write(&path, &header, &specs, None, None).unwrap();
        let model = Arc::new(CmfModel::open(&path).unwrap());
        let t = |n: &str| QTensor::from_model_f16_mapped(&model, n).unwrap();
        let (mut plain, scaled) = (t("plain"), t("scaled"));
        assert_eq!(plain.columns(), Some(&[][..]));
        let (pool, b) = (Pool::new(3), 5);
        let xs: Vec<f32> = (0..b * cols).map(|i| ((i * 29 % 67) as f32 - 33.0) / 32.0).collect();
        let run = |q: &QTensor| {
            let (mut one, mut many, mut col) = (vec![0f32; rows], vec![0f32; b * rows], vec![1f32; rows]);
            let (mut o1, mut o2) = (vec![0f32; rows], vec![0f32; rows]);
            q.matvec(&xs[..cols], &mut one, Some(&pool));
            q.matvec2(&xs[..cols], &xs[cols..2 * cols], &mut o1, &mut o2, Some(&pool));
            q.matmat(&xs, b, &mut many, Some(&pool));
            q.add_col_scaled(5, 2.0, &mut col);
            [one, o1, o2, many, col].concat()
        };
        let (before, want) = (run(&plain), run(&scaled));
        assert_ne!(before, want);
        plain.set_columns(factor.clone());
        for (a, b) in run(&plain).iter().zip(&want) {
            assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "{a} {b}");
        }
        plain.set_columns(Vec::new());
        assert_eq!(run(&plain), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The mapped QTensor paths a real Bonsai q1g file takes — matvec, the
    /// multi-projection job (all-q1g and q1/q1g mixed), the fused gate/up
    /// with SiLU, matmat, matvec2 and the embedding row — equal the q1
    /// tensor they were repacked from, bit for bit.
    #[test]
    fn q1g_mapped_tensor_paths_equal_q1() {
        use crate::pool::Pool;
        use cortiq_core::{CmfHeader, CmfModel, TensorSpec};
        let (rows, cols) = (300usize, 256usize);
        let (gq1, gq1g) = q1_q1g_pair(rows, cols, 1);
        let (uq1, uq1g) = q1_q1g_pair(rows, cols, 2);
        let header: CmfHeader = serde_json::from_value(serde_json::json!({
            "format": "cmf", "version": cortiq_core::CMF_VERSION,
            "arch": {"arch_name": "tiny-q1g", "hidden_size": cols,
                "intermediate_size": rows, "num_layers": 1, "num_attention_heads": 2,
                "num_kv_heads": 1, "head_dim": 128, "vocab_size": rows,
                "layer_types": ["FullAttention"], "rms_norm_eps": 1e-6,
                "max_position_embeddings": 8},
            "quant_type": "VBIT"
        }))
        .unwrap();
        let spec = |name: &str, dtype, data: &Vec<u8>| TensorSpec {
            name: name.into(),
            dtype,
            shape: vec![rows, cols],
            data: data.clone(),
        };
        let specs = [
            spec("g1", TensorDtype::Q1, &gq1),
            spec("u1", TensorDtype::Q1, &uq1),
            spec("gg", TensorDtype::Q1G, &gq1g),
            spec("ug", TensorDtype::Q1G, &uq1g),
        ];
        let dir = std::env::temp_dir().join(format!("cmf-q1g-mapped-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.cmf");
        CmfModel::write(&path, &header, &specs, None, None).unwrap();
        let model = Arc::new(CmfModel::open(&path).unwrap());
        assert!(model.verify().is_empty(), "{:?}", model.verify());
        let t = |n: &str| QTensor::from_model(&model, n).unwrap();
        let (g1, u1, gg, ug) = (t("g1"), t("u1"), t("gg"), t("ug"));
        assert_eq!(gg.model_dtype(), Some(TensorDtype::Q1G));
        assert!(gg.is_q1() && gg.graph_weight().map(|w| w.2) == Some(10));
        let pool = Pool::new(3);
        let x = q1g_test_x(cols, 4);
        let run = |a: &QTensor| {
            let mut o = vec![0f32; rows];
            a.matvec(&x, &mut o, Some(&pool));
            o
        };
        assert_eq!(run(&g1), run(&gg), "matvec");
        let many = |a: &QTensor, b: &QTensor| {
            let (mut oa, mut ob) = (vec![0f32; rows], vec![0f32; rows]);
            QTensor::matvec_many([a, b], &x, [&mut oa, &mut ob], Some(&pool));
            (oa, ob)
        };
        let want = many(&g1, &u1);
        assert_eq!(want, many(&gg, &ug), "matvec_many q1g");
        assert_eq!(want, many(&g1, &ug), "matvec_many mixed");
        assert_eq!(want, (run(&g1), run(&u1)), "matvec_many == singles");
        let fused = |g: &QTensor, u: &QTensor| {
            let mut o = vec![0f32; rows];
            let ok = QTensor::matvec_silu_mul(g, u, &x, &mut o, Some(&pool));
            (ok, o)
        };
        let (ok_a, fa) = fused(&g1, &u1);
        let (ok_b, fb) = fused(&gg, &ug);
        assert_eq!(ok_a, ok_b, "q1g takes the fused arm whenever q1 does");
        assert_eq!(fa, fb, "fused gate/up");
        let b = 6usize;
        let xs: Vec<f32> = (0..b).flat_map(|k| q1g_test_x(cols, k + 9)).collect();
        let mm = |a: &QTensor| {
            let mut o = vec![0f32; b * rows];
            a.matmat(&xs, b, &mut o, Some(&pool));
            o
        };
        assert_eq!(mm(&g1), mm(&gg), "matmat");
        let x2 = q1g_test_x(cols, 77);
        let pair = |a: &QTensor| {
            let (mut o1, mut o2) = (vec![0f32; rows], vec![0f32; rows]);
            a.matvec2(&x, &x2, &mut o1, &mut o2, Some(&pool));
            (o1, o2)
        };
        assert_eq!(pair(&g1), pair(&gg), "matvec2");
        for r in [0, 1, rows / 2, rows - 1] {
            let (mut ra, mut rb) = (vec![0f32; cols], vec![0f32; cols]);
            g1.row_f32(r, &mut ra);
            gg.row_f32(r, &mut rb);
            assert_eq!(ra, rb, "embedding row {r}");
        }
        drop((g1, u1, gg, ug, model));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A `blr` tensor read from a real CMF file: it maps to the factored
    /// arm (not a dense copy), declines every device-graph accessor, and
    /// every QTensor entry point a layer may take — matvec, matvec2,
    /// matmat (table loop and GEMM sizes), the multi-tensor job mixed with
    /// a q8_row sibling, the fused gate/up refusal, rows and columns — equals
    /// the dense reference built by the core dequant.
    #[test]
    fn blr_mapped_tensor_paths_equal_dense() {
        use crate::pool::Pool;
        use cortiq_core::{CmfHeader, CmfModel, TensorSpec};
        let (rows, cols, r) = (96usize, 128usize, 16usize);
        let mut rng = crate::blr::tests::Rng(41);
        let gate = crate::blr::tests::make(&mut rng, rows, cols, r, 2);
        let up = crate::blr::tests::make(&mut rng, rows, cols, r, 1);
        // q8_row sibling: [int8 rows·cols][f16 row scale · rows].
        let mut q8: Vec<u8> = (0..rows * cols)
            .map(|i| (((i * 89) % 253) as i32 - 126) as i8 as u8)
            .collect();
        for o in 0..rows {
            q8.extend_from_slice(&cortiq_core::quant::f32_to_f16(0.002 + o as f32 * 1e-4).to_le_bytes());
        }
        let header: CmfHeader = serde_json::from_value(serde_json::json!({
            "format": "cmf", "version": cortiq_core::CMF_VERSION,
            "arch": {"arch_name": "tiny-blr", "hidden_size": cols,
                "intermediate_size": rows, "num_layers": 1, "num_attention_heads": 2,
                "num_kv_heads": 1, "head_dim": 64, "vocab_size": rows,
                "layer_types": ["FullAttention"], "rms_norm_eps": 1e-6,
                "max_position_embeddings": 8},
            "quant_type": "Q8_2F"
        }))
        .unwrap();
        let specs = [
            TensorSpec {
                name: "g".into(),
                dtype: TensorDtype::BinaryLowRank,
                shape: vec![rows, cols],
                data: gate.clone(),
            },
            TensorSpec {
                name: "u".into(),
                dtype: TensorDtype::BinaryLowRank,
                shape: vec![rows, cols],
                data: up.clone(),
            },
            TensorSpec {
                name: "q".into(),
                dtype: TensorDtype::Q8Row,
                shape: vec![rows, cols],
                data: q8,
            },
        ];
        let dir = std::env::temp_dir().join(format!("cmf-blr-mapped-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.cmf");
        CmfModel::write(&path, &header, &specs, None, None).unwrap();
        let model = Arc::new(CmfModel::open(&path).unwrap());
        assert!(model.verify().is_empty(), "{:?}", model.verify());
        let t = |n: &str| QTensor::from_model(&model, n).unwrap();
        let (g, u, q) = (t("g"), t("u"), t("q"));
        assert!(g.is_blr() && u.is_blr() && !q.is_blr());
        assert!(g.graph_weight().is_none() && g.graph_weight_descriptor().is_none());
        assert!(g.as_f32().is_none() && g.model_idx().is_none());
        assert!(g.mapped_device_gemm().is_none() && g.q1_parts().is_none());
        assert!(!g.sparse_col_ok());
        assert_eq!((g.rows(), g.cols()), (rows, cols));
        let deq = |bytes: &[u8]| {
            let mut w = vec![0f32; rows * cols];
            cortiq_core::blr::dequant_blr(bytes, rows, cols, &mut w).unwrap();
            w
        };
        let (wg, wu) = (deq(&gate), deq(&up));
        let mv = |w: &[f32], x: &[f32]| -> Vec<f32> {
            (0..rows)
                .map(|i| (0..cols).map(|j| w[i * cols + j] * x[j]).sum())
                .collect()
        };
        let close = |a: &[f32], b: &[f32], what: &str| {
            let s = b.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-30);
            let e = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
            assert!(e / s < 1e-5, "{what}: rel {}", e / s);
        };
        let pool = Pool::new(3);
        let x: Vec<f32> = (0..cols).map(|_| rng.f()).collect();
        let x2: Vec<f32> = (0..cols).map(|_| rng.f()).collect();
        let mut o = vec![0f32; rows];
        g.matvec(&x, &mut o, Some(&pool));
        close(&o, &mv(&wg, &x), "matvec");
        let (mut o1, mut o2) = (vec![0f32; rows], vec![0f32; rows]);
        g.matvec2(&x, &x2, &mut o1, &mut o2, Some(&pool));
        close(&o1, &mv(&wg, &x), "matvec2 a");
        close(&o2, &mv(&wg, &x2), "matvec2 b");
        for b in [2usize, 5] {
            let xs: Vec<f32> = (0..b * cols).map(|_| rng.f()).collect();
            let mut om = vec![0f32; b * rows];
            g.matmat(&xs, b, &mut om, Some(&pool));
            for t in 0..b {
                close(
                    &om[t * rows..(t + 1) * rows],
                    &mv(&wg, &xs[t * cols..(t + 1) * cols]),
                    "matmat",
                );
            }
        }
        // Multi-tensor job mixed with a q8_row sibling: per-tensor fallback,
        // the q8_row output identical to its own matvec.
        let (mut a, mut bq, mut c) = (vec![0f32; rows], vec![0f32; rows], vec![0f32; rows]);
        QTensor::matvec_many([&g, &q, &u], &x, [&mut a, &mut bq, &mut c], Some(&pool));
        close(&a, &mv(&wg, &x), "matvec_many blr gate");
        close(&c, &mv(&wu, &x), "matvec_many blr up");
        let mut qo = vec![0f32; rows];
        q.matvec(&x, &mut qo, Some(&pool));
        assert_eq!(bq, qo, "matvec_many q8_row sibling");
        let mut f = vec![0f32; rows];
        assert!(!QTensor::matvec_silu_mul(&g, &u, &x, &mut f, Some(&pool)));
        let mut row = vec![0f32; cols];
        g.row_f32(rows / 3, &mut row);
        close(&row, &wg[(rows / 3) * cols..(rows / 3 + 1) * cols], "row_f32");
        let mut scratch = vec![0f32; cols];
        let d = g.row_dot(7, &x, &mut scratch);
        let want: f32 = (0..cols).map(|j| wg[7 * cols + j] * x[j]).sum();
        assert!((d - want).abs() < 1e-4 * (1.0 + want.abs()), "row_dot");
        let mut col = vec![0f32; rows];
        g.add_col_scaled(cols / 2, 1.5, &mut col);
        let want: Vec<f32> = (0..rows).map(|i| 1.5 * wg[i * cols + cols / 2]).collect();
        close(&col, &want, "add_col_scaled");
        drop((g, u, q, model));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn repack_is_bit_identical() {
        // The interleaved-repack kernel must produce EXACTLY the same
        // bits as the mmap-layout kernel: integer accumulation is order-
        // exact, the f32 epilogue is identical. Odd rows exercise the
        // tail; direct range calls exercise unaligned pool splits.
        let (rows, cols) = (267, 96); // 66 groups + 3 tail rows, cols % 16 == 0
        let w: Vec<u8> = (0..rows * cols)
            .map(|i| (((i * 89) % 253) as i32 - 126) as i8 as u8)
            .collect();
        let scales: Vec<f32> = (0..rows).map(|o| 0.003 + o as f32 * 0.0007).collect();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin() * 2.0).collect();
        let rep = q8_repack_layout(&w, rows, cols);
        // Group interleave round-trips.
        for g in 0..rows / 4 {
            for c in 0..cols / 16 {
                for lane in 0..4 {
                    assert_eq!(
                        &rep[g * 4 * cols + c * 64 + lane * 16
                            ..g * 4 * cols + c * 64 + lane * 16 + 16],
                        &w[(g * 4 + lane) * cols + c * 16..(g * 4 + lane) * cols + c * 16 + 16],
                    );
                }
            }
        }
        let mut a = vec![0.0f32; rows];
        qmatvec(
            &w,
            &[],
            &scales,
            &x,
            &[],
            TensorDtype::Q8Row,
            rows,
            cols,
            &mut a,
            None,
        );
        let mut b = vec![0.0f32; rows];
        qmatvec(
            &w,
            &rep,
            &scales,
            &x,
            &[],
            TensorDtype::Q8Row,
            rows,
            cols,
            &mut b,
            None,
        );
        assert_eq!(a, b, "full-range repack output diverged");

        #[cfg(target_arch = "aarch64")]
        if sdot_enabled() {
            // Unaligned range split (pool workers get arbitrary bounds).
            let act = split_act(&x);
            let mut c1 = vec![0.0f32; rows];
            let mut c2 = vec![0.0f32; rows];
            q8_range_sdot(
                &w,
                &[],
                &scales,
                &act,
                cols,
                SendMut(c1.as_mut_ptr()),
                3,
                rows - 2,
            );
            q8_range_sdot(
                &w,
                &rep,
                &scales,
                &act,
                cols,
                SendMut(c2.as_mut_ptr()),
                3,
                rows - 2,
            );
            assert_eq!(c1, c2, "unaligned-range repack output diverged");
        }
    }

    #[test]
    fn sdot_a8w8_noise_is_bounded() {
        // Off-grid activations: A8 quantization noise must stay small in
        // relative L2 over the whole output (realistic accuracy contract;
        // vmfcore measured argmax-identical decode on real models).
        let (rows, cols) = (16, 512);
        let w: Vec<u8> = (0..rows * cols)
            .map(|i| (((i * 37) % 251) as i32 - 125) as i8 as u8)
            .collect();
        let scales = vec![0.01f32; rows];
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.21).sin()).collect();
        let mut a = vec![0.0f32; rows];
        qmatvec(
            &w,
            &[],
            &scales,
            &x,
            &[],
            TensorDtype::Q8Row,
            rows,
            cols,
            &mut a,
            None,
        );
        let (mut num, mut den) = (0f64, 0f64);
        for o in 0..rows {
            let mut acc = 0.0f32;
            for j in 0..cols {
                acc += (w[o * cols + j] as i8) as f32 * x[j];
            }
            let expect = acc * scales[o];
            num += ((a[o] - expect) as f64).powi(2);
            den += (expect as f64).powi(2);
        }
        let rel = (num / den.max(1e-12)).sqrt();
        assert!(rel < 0.05, "A8W8 relative L2 error too high: {rel}");
    }

    #[test]
    fn i8_dot_neon_matches_scalar() {
        let n = 100;
        let w: Vec<u8> = (0..n).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut scalar = 0.0f32;
        for j in 0..n {
            scalar += (w[j] as i8) as f32 * x[j];
        }
        let fast = dot_i8_f32(&w, &x);
        assert!((scalar - fast).abs() < 1e-3 * scalar.abs().max(1.0));
    }

    /// Fused vbit matvec must match full dequant_vbit + dense matvec.
    #[test]
    fn vbitmatvec_matches_full_dequant() {
        let (rows, cols) = (6, 64);
        let ng = cols / GROUP_SIZE;
        // Hand-craft: bits per row, f16 scales, packed rows.
        let bits: Vec<u8> = vec![3, 4, 5, 6, 8, 4];
        let mut bytes = bits.clone();
        for g in 0..rows * ng {
            let s = 0.02 + 0.001 * g as f32;
            bytes.extend_from_slice(&cortiq_core::quant::f32_to_f16(s).to_le_bytes());
        }
        for r in 0..rows {
            let b = bits[r] as usize;
            let (mut acc, mut nb) = (0u64, 0usize);
            let mut rowbytes = Vec::new();
            for i in 0..cols {
                let v = ((i * 7 + r * 13) % (1 << b)) as u64;
                acc = (acc << b) | v;
                nb += b;
                while nb >= 8 {
                    nb -= 8;
                    rowbytes.push(((acc >> nb) & 0xFF) as u8);
                }
            }
            if nb > 0 {
                rowbytes.push(((acc << (8 - nb)) & 0xFF) as u8);
            }
            bytes.extend_from_slice(&rowbytes);
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.19).sin()).collect();

        let mut reference = vec![0f32; rows * cols];
        cortiq_core::quant::dequant_vbit(&bytes, rows, cols, &mut reference).unwrap();
        let mut expect = vec![0f32; rows];
        for r in 0..rows {
            expect[r] = reference[r * cols..(r + 1) * cols]
                .iter()
                .zip(&x)
                .map(|(w, xv)| w * xv)
                .sum();
        }
        let mut got = vec![0f32; rows];
        let offsets = vbit_row_offsets(&bytes, rows, cols);
        vbitmatvec(&bytes, &offsets, &x, rows, cols, &mut got, None);
        // SDOT path quantizes activations to i8 (A8W8): bounded noise,
        // same contract as q8 (exact path is pinned by CMF_SDOT=0 in
        // the golden-parity gate).
        let tol = if a8w8_enabled() { 6e-2 } else { 1e-4 };
        let scale = expect.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        for r in 0..rows {
            assert!(
                (got[r] - expect[r]).abs() < tol * scale,
                "row {r}: {} vs {}",
                got[r],
                expect[r]
            );
        }
    }

    /// Fused q4 matvec must match the reference full-dequant + dense
    /// matvec bit-for-bit in structure (same f32 math, group order).
    /// vbit matmat: the blocked 1×4 leg must match the per-row path
    /// (paired env toggle; larger shape so both code paths engage).
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vbit_matmat_blocked_matches_per_row() {
        let (rows, cols, b) = (64usize, 128usize, 9usize);
        let ng = cols / GROUP_SIZE;
        let bits: Vec<u8> = (0..rows).map(|r| [3u8, 4, 5, 6][r % 4]).collect();
        let mut bytes = bits.clone();
        for g in 0..rows * ng {
            let sc = 0.02 + 0.0005 * g as f32;
            bytes.extend_from_slice(&cortiq_core::quant::f32_to_f16(sc).to_le_bytes());
        }
        for r in 0..rows {
            let bw = bits[r] as usize;
            let (mut acc, mut nb) = (0u64, 0usize);
            let mut rowbytes = Vec::new();
            for i in 0..cols {
                let v = ((i * 7 + r * 13) % (1 << bw)) as u64;
                acc = (acc << bw) | v;
                nb += bw;
                while nb >= 8 {
                    nb -= 8;
                    rowbytes.push(((acc >> nb) & 0xFF) as u8);
                }
            }
            if nb > 0 {
                rowbytes.push(((acc << (8 - nb)) & 0xFF) as u8);
            }
            bytes.extend_from_slice(&rowbytes);
        }
        let x: Vec<f32> = (0..b * cols)
            .map(|i| ((i * 13 + 7) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let offsets = vbit_row_offsets(&bytes, rows, cols);
        let mut y_a = vec![0f32; b * rows];
        let mut y_b = vec![0f32; b * rows];
        unsafe { std::env::set_var("CMF_X86_BLOCKED", "1") };
        vbitmatmat(&bytes, &offsets, &x, b, rows, cols, &mut y_a, None);
        unsafe { std::env::set_var("CMF_X86_BLOCKED", "0") };
        vbitmatmat(&bytes, &offsets, &x, b, rows, cols, &mut y_b, None);
        unsafe { std::env::remove_var("CMF_X86_BLOCKED") };
        let max_d = y_a
            .iter()
            .zip(&y_b)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-4, "vbit blocked ≠ per-row: max|Δ| = {max_d}");
    }

    /// q4t blocked 1×4 (SDOT on ARM, AVX2 on x86) must equal the
    /// per-row path exactly: same nibble unpack, same group order,
    /// same f32 accumulation — batch == matvec bit-for-bit. b=9 covers
    /// two full 1×4 blocks plus a remainder through the single-row
    /// kernel. (Both paths produce identical output, so the shared
    /// CMF_X86_BLOCKED env var racing with other tests cannot flip
    /// the verdict — worst case both sides take the same path.)
    #[test]
    fn q4t_matmat_blocked_matches_per_row() {
        let (rows, cols, b) = (16usize, 64usize, 9usize);
        let gpr = cols / GROUP_SIZE;
        let mut bytes = vec![0u8; rows * gpr * Q4_TILE];
        for r in 0..rows {
            for g in 0..gpr {
                let t = (r * gpr + g) * Q4_TILE;
                let sc = 0.02 + 0.001 * (r * gpr + g) as f32;
                bytes[t..t + 2].copy_from_slice(&cortiq_core::quant::f32_to_f16(sc).to_le_bytes());
                for k in 0..16 {
                    bytes[t + 2 + k] = ((r * 31 + g * 7 + k * 13) % 251) as u8;
                }
            }
        }
        let x: Vec<f32> = (0..b * cols)
            .map(|i| ((i * 13 + 7) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let mut y_blk = vec![0f32; b * rows];
        let mut y_row = vec![0f32; b * rows];
        unsafe { std::env::set_var("CMF_X86_BLOCKED", "1") };
        q4t_matmat(&bytes, &x, b, rows, cols, &mut y_blk, None);
        unsafe { std::env::set_var("CMF_X86_BLOCKED", "0") };
        q4t_matmat(&bytes, &x, b, rows, cols, &mut y_row, None);
        unsafe { std::env::remove_var("CMF_X86_BLOCKED") };
        assert_eq!(y_blk, y_row, "q4t blocked 1x4 ≠ per-row");
    }

    /// The wide-batch Accelerate arm of q4t_matmat vs a brute-force
    /// f32 dequant matmul: both are f32 GEMMs, so only reduction
    /// order differs — tight tolerance.
    /// A synthetic q4tp payload: random nibbles plus a per-row ladder whose
    /// span varies row to row, so the codes actually exercise the full 0..31
    /// range rather than clustering on one rung.
    fn synth_q4tp(rows: usize, cols: usize) -> Vec<u8> {
        use cortiq_core::quant::{f32_to_f16, q4tp_code_stride, q4tp_put_code};
        let gpr = cols / GROUP_SIZE;
        let stride = q4tp_code_stride(gpr);
        let (params_off, codes_off, _) = q4tp_sections(rows, cols);
        let mut b = vec![0u8; codes_off + rows * stride];
        for r in 0..rows {
            for g in 0..gpr {
                let t = (r * gpr + g) * Q4TP_NIB;
                for k in 0..16 {
                    b[t + k] = ((r * 31 + g * 7 + k * 13) % 251) as u8;
                }
            }
            let lo = -6.0 - 0.03 * (r % 17) as f32;
            let step = 0.01 + 0.004 * (r % 11) as f32;
            let p = params_off + r * 4;
            b[p..p + 2].copy_from_slice(&f32_to_f16(lo).to_le_bytes());
            b[p + 2..p + 4].copy_from_slice(&f32_to_f16(step).to_le_bytes());
            let crow = &mut b[codes_off + r * stride..codes_off + (r + 1) * stride];
            for g in 0..gpr {
                q4tp_put_code(crow, g, (r * 5 + g * 3) % 32);
            }
        }
        b
    }

    /// The same weights re-expressed as q4_tiled, so the proven kernel can
    /// be the reference: each tile stores the ladder scale its code selects.
    /// Only the f16 rounding of that scale separates the two payloads.
    fn q4tp_as_q4t(bytes: &[u8], rows: usize, cols: usize) -> Vec<u8> {
        let gpr = cols / GROUP_SIZE;
        let v = Q4tpView::new(bytes, rows, cols);
        let mut out = vec![0u8; rows * gpr * Q4_TILE];
        let mut sc = vec![0f32; gpr];
        for r in 0..rows {
            v.scales_into(r, gpr, &mut sc);
            for g in 0..gpr {
                let t = (r * gpr + g) * Q4_TILE;
                let s = sc[g];
                out[t..t + 2].copy_from_slice(&cortiq_core::quant::f32_to_f16(s).to_le_bytes());
                let src = (r * gpr + g) * Q4TP_NIB;
                out[t + 2..t + Q4_TILE].copy_from_slice(&v.nib[src..src + Q4TP_NIB]);
            }
        }
        out
    }

    /// The exact (`CMF_SDOT=0`) path must reproduce `dequant_q4tp` to f32
    /// rounding — that scalar routine is the format's definition, and the
    /// kernels re-derive the scale from the ladder independently. Call the
    /// row kernel directly: `matmat` picks the int8 arm when a8w8 is on,
    /// so routing through it would test the other path by accident.
    #[test]
    fn q4tp_exact_path_matches_dequant_reference() {
        let (rows, cols) = (256usize, 512usize);
        let gpr = cols / GROUP_SIZE;
        let bytes = synth_q4tp(rows, cols);
        let mut w = vec![0f32; rows * cols];
        cortiq_core::quant::dequant_q4tp(&bytes, rows, cols, &mut w);

        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 13 + 7) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let v = Q4tpView::new(&bytes, rows, cols);
        let mut sc = vec![0f32; gpr];
        for r in 0..rows {
            v.scales_into(r, gpr, &mut sc);
            let got = q4tp_row_exact(v.nib, r, gpr, &x, &sc);
            let want: f32 = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
            // These dot products cancel down to ~1e-3 from terms of ~5e-2, so
            // the meaningful yardstick is the summed magnitude, not the result:
            // against the result any reordering of a 512-term f32 sum "fails".
            let mag: f32 = (0..cols).map(|c| (w[r * cols + c] * x[c]).abs()).sum();
            assert!(
                (got - want).abs() <= 1e-5 * mag,
                "row {r}: kernel {got} vs dequant {want}"
            );
        }
    }

    /// The int8 (a8w8) path can't be checked against an f32 reference — the
    /// activation quantization dominates. Check it against the q4t kernel it
    /// was ported from instead, on payloads holding the same weights: that
    /// isolates exactly what the port could break (16 B stride, ladder
    /// lookup, nibble unpack) from what it deliberately shares.
    #[test]
    fn q4tp_matvec_matches_the_q4t_kernel_it_was_ported_from() {
        let (rows, cols) = (256usize, 512usize);
        let bytes = synth_q4tp(rows, cols);
        let twin = q4tp_as_q4t(&bytes, rows, cols);
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 13 + 7) % 97) as f32 / 97.0 - 0.5)
            .collect();

        let mut got = vec![0f32; rows];
        q4tp_matvec(&bytes, &x, rows, cols, &mut got, None);
        let mut want = vec![0f32; rows];
        q4t_matvec(&twin, &x, rows, cols, &mut want, None);

        // Scale is f16 in the twin and f32 here, so allow that rounding on
        // top of the summed magnitude (same cancellation argument as above).
        let mut w = vec![0f32; rows * cols];
        cortiq_core::quant::dequant_q4tp(&bytes, rows, cols, &mut w);
        for r in 0..rows {
            let mag: f32 = (0..cols).map(|c| (w[r * cols + c] * x[c]).abs()).sum();
            assert!(
                (got[r] - want[r]).abs() <= 1e-3 * mag,
                "row {r}: q4tp {} vs q4t {}",
                got[r],
                want[r]
            );
        }
    }

    /// `matmat` carries three arms (Accelerate, blocked int8 1x4, scalar).
    /// Batch 5 crosses the blocked kernel's stride, so this exercises the
    /// 1x4 path AND its scalar tail in one run — the blocked kernel is new
    /// code and its four accumulators are exactly what tends to go wrong.
    #[test]
    fn q4tp_matmat_matches_the_q4t_kernel_it_was_ported_from() {
        let (rows, cols, b) = (256usize, 512usize, 5usize);
        let bytes = synth_q4tp(rows, cols);
        let twin = q4tp_as_q4t(&bytes, rows, cols);
        let xs: Vec<f32> = (0..b * cols)
            .map(|i| ((i * 29 + 11) % 89) as f32 / 89.0 - 0.5)
            .collect();

        let mut got = vec![0f32; b * rows];
        q4tp_matmat(&bytes, &xs, b, rows, cols, &mut got, None);
        let mut want = vec![0f32; b * rows];
        q4t_matmat(&twin, &xs, b, rows, cols, &mut want, None);

        let mut w = vec![0f32; rows * cols];
        cortiq_core::quant::dequant_q4tp(&bytes, rows, cols, &mut w);
        for t in 0..b {
            for r in 0..rows {
                let mag: f32 = (0..cols)
                    .map(|c| (w[r * cols + c] * xs[t * cols + c]).abs())
                    .sum();
                let (g, wa) = (got[t * rows + r], want[t * rows + r]);
                assert!(
                    (g - wa).abs() <= 1e-3 * mag,
                    "batch {t} row {r}: q4tp {g} vs q4t {wa}"
                );
            }
        }
    }

    #[test]
    fn q4tp_matvec2_matches_the_single_stream_kernel() {
        let (rows, cols) = (128usize, 256usize);
        let gpr = cols / GROUP_SIZE;
        let bytes = synth_q4tp(rows, cols);
        let xs: Vec<f32> = (0..2 * cols)
            .map(|i| ((i * 29 + 11) % 89) as f32 / 89.0 - 0.5)
            .collect();

        let (mut o1, mut o2) = (vec![0f32; rows], vec![0f32; rows]);
        q4tp_matvec2(
            &bytes,
            &xs[..cols],
            &xs[cols..],
            rows,
            cols,
            &mut o1,
            &mut o2,
            None,
        );

        // matvec2 takes the exact path for both streams, so the single-row
        // kernel is an exact reference — no tolerance for path differences.
        let v = Q4tpView::new(&bytes, rows, cols);
        let mut sc = vec![0f32; gpr];
        for r in 0..rows {
            v.scales_into(r, gpr, &mut sc);
            assert_eq!(o1[r], q4tp_row_exact(v.nib, r, gpr, &xs[..cols], &sc));
            assert_eq!(o2[r], q4tp_row_exact(v.nib, r, gpr, &xs[cols..], &sc));
        }
    }

    /// q4tp must not COST speed — it exists to save bytes, and a format that
    /// trades 7% of a file for a slower model is a bad trade. This guard is
    /// here because correctness tests happily passed while `q4tp_matmat` was
    /// missing its int8 and Accelerate arms and the model ran 5x slower.
    /// Measured on M-series: 0.97-1.04x, i.e. parity (16 B tiles are better
    /// aligned than q4t's 18 B, which pays for the scale indirection).
    #[test]
    fn q4tp_matvec_keeps_pace_with_q4t() {
        let (rows, cols) = (4096usize, 3072usize);
        let bytes = synth_q4tp(rows, cols);
        let twin = q4tp_as_q4t(&bytes, rows, cols);
        let x: Vec<f32> = (0..cols).map(|i| (i % 97) as f32 / 97.0 - 0.5).collect();
        let mut o = vec![0f32; rows];
        let n = 12;
        let mut best = (f64::MAX, f64::MAX);
        // Interleaved A/B, minimum statistic: this machine throttles, and a
        // mean over a thermal ramp reliably indicts whichever ran second.
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                q4t_matvec(&twin, &x, rows, cols, &mut o, None);
            }
            best.0 = best.0.min(t0.elapsed().as_secs_f64());
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                q4tp_matvec(&bytes, &x, rows, cols, &mut o, None);
            }
            best.1 = best.1.min(t0.elapsed().as_secs_f64());
        }
        let ratio = best.1 / best.0;
        println!(
            "q4t {:.3} ms | q4tp {:.3} ms | {ratio:.2}x",
            best.0 * 1e3 / n as f64,
            best.1 * 1e3 / n as f64
        );
        assert!(ratio < 2.0, "q4tp matvec {ratio:.2}x slower than q4t");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn q4t_matmat_accel_matches_dequant_reference() {
        if !accel_gemm_enabled() {
            return; // CMF_ACCEL=0
        }
        let (rows, cols, b) = (512usize, 1024usize, 8usize); // ≥500K → accel arm
        let gpr = cols / GROUP_SIZE;
        let mut bytes = vec![0u8; rows * gpr * Q4_TILE];
        for r in 0..rows {
            for g in 0..gpr {
                let t = (r * gpr + g) * Q4_TILE;
                let sc = 0.02 + 0.0005 * ((r * gpr + g) % 64) as f32;
                bytes[t..t + 2].copy_from_slice(&cortiq_core::quant::f32_to_f16(sc).to_le_bytes());
                for k in 0..16 {
                    bytes[t + 2 + k] = ((r * 31 + g * 7 + k * 13) % 251) as u8;
                }
            }
        }
        let x: Vec<f32> = (0..b * cols)
            .map(|i| ((i * 13 + 7) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let mut got = vec![0f32; b * rows];
        q4t_matmat(&bytes, &x, b, rows, cols, &mut got, None);
        // Brute-force reference off the same tiles.
        let mut w = vec![0f32; rows * cols];
        for r in 0..rows {
            for g in 0..gpr {
                let t = (r * gpr + g) * Q4_TILE;
                let s = f16_to_f32(u16::from_le_bytes([bytes[t], bytes[t + 1]]));
                for (k, &bb) in bytes[t + 2..t + Q4_TILE].iter().enumerate() {
                    w[r * cols + g * GROUP_SIZE + k * 2] = ((bb & 0x0F) as f32 - 8.0) * s;
                    w[r * cols + g * GROUP_SIZE + k * 2 + 1] =
                        (((bb >> 4) & 0x0F) as f32 - 8.0) * s;
                }
            }
        }
        for bi in 0..b {
            for r in 0..rows {
                let want: f32 = (0..cols).map(|j| x[bi * cols + j] * w[r * cols + j]).sum();
                let d = (got[bi * rows + r] - want).abs();
                assert!(
                    d <= want.abs().max(1.0) * 1e-4,
                    "accel q4t GEMM diverged at ({bi},{r}): {} vs {want}",
                    got[bi * rows + r]
                );
            }
        }
    }

    /// A 576-wide model's attention matrices: too small for the matrix unit
    /// by themselves, a prompt's batch takes them there (`accel_pays`), q8 and
    /// f16 alike, to the f64 product; a short batch stays on the int8 dots.
    #[cfg(target_os = "macos")]
    #[test]
    fn small_matrices_take_the_matrix_unit_with_a_long_batch() {
        if !accel_gemm_enabled() {
            return; // CMF_ACCEL=0
        }
        assert!(accel_pays(512, 192, 576) && accel_pays(64, 576, 576));
        assert!(!accel_pays(32, 576, 576) && !accel_pays(4, 2048, 2048) && !accel_pays(4096, 64, 64));
        for (rows, cols, b) in [(576usize, 576usize, 64usize), (192, 576, 150)] {
            let x: Vec<f32> = (0..b * cols).map(|i| ((i * 13 + 7) % 97) as f32 / 97.0 - 0.5).collect();
            let code = |r: usize, j: usize| ((r * 31 + j * 7) % 251) as u8 as i8;
            let q: Vec<u8> = (0..rows * cols).map(|i| code(i / cols, i % cols) as u8).collect();
            let scale: Vec<f32> = (0..rows).map(|r| 0.01 + r as f32 * 1e-5).collect();
            let half: Vec<u8> = (0..rows * cols)
                .flat_map(|i| cortiq_core::quant::f32_to_f16(code(i / cols, i % cols) as f32 * 0.25).to_le_bytes())
                .collect();
            let pre: Vec<std::borrow::Cow<'_, [f32]>> = x.chunks(cols).map(std::borrow::Cow::Borrowed).collect();
            let (mut a, mut c) = (vec![0f32; b * rows], vec![0f32; b * rows]);
            qmatmat(&q, &scale, &pre, rows, cols, &mut a, None);
            f16_matmat(&half, &x, b, rows, cols, &mut c, None);
            for bi in (0..b).step_by(7) {
                for r in 0..rows {
                    let want: f64 = (0..cols).map(|j| x[bi * cols + j] as f64 * code(r, j) as f64).sum();
                    let (ga, gc) = (a[bi * rows + r] as f64 / scale[r] as f64, c[bi * rows + r] as f64 * 4.0);
                    assert!((ga - want).abs() < 2e-2 && (gc - want).abs() < 2e-2, "({bi},{r}): {ga}, {gc} vs {want}");
                }
            }
        }
    }

    #[test]
    fn q4matvec_matches_full_dequant() {
        let (rows, cols) = (8, 64);
        let groups = rows * cols / GROUP_SIZE;
        // Hand-craft a q4_block blob: nibbles then f16 scales.
        let mut bytes = Vec::with_capacity(groups * 16 + groups * 2);
        for i in 0..groups * 16 {
            bytes.push((((i * 7 + 3) % 256) & 0xFF) as u8);
        }
        for g in 0..groups {
            let s = 0.01 + 0.003 * g as f32;
            bytes.extend_from_slice(&cortiq_core::quant::f32_to_f16(s).to_le_bytes());
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.17).sin()).collect();

        let mut reference = vec![0.0f32; rows * cols];
        cortiq_core::quant::dequant_q4_block(&bytes, &mut reference);
        let mut expect = vec![0.0f32; rows];
        for r in 0..rows {
            expect[r] = reference[r * cols..(r + 1) * cols]
                .iter()
                .zip(&x)
                .map(|(w, xv)| w * xv)
                .sum();
        }

        let mut got = vec![0.0f32; rows];
        q4matvec(&bytes, &x, rows, cols, &mut got, None);
        // SDOT path quantizes activations to i8 (A8W8): bounded noise,
        // same contract as q8/vbit (exact path is pinned by CMF_SDOT=0
        // in the golden-parity gate).
        let tol = if a8w8_enabled() { 6e-2 } else { 1e-4 };
        let scale = expect.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
        for r in 0..rows {
            assert!(
                (got[r] - expect[r]).abs() < tol * scale,
                "row {r}: {} vs {}",
                got[r],
                expect[r]
            );
        }
    }

    /// Fused two-input vbit matvec must equal two single matvecs exactly
    /// (same per-lane accumulation order on both scalar and SDOT paths).
    #[test]
    fn vbitmatvec2_equals_two_singles() {
        let (rows, cols) = (6, 64);
        let ng = cols / GROUP_SIZE;
        let bits: Vec<u8> = vec![3, 4, 5, 6, 8, 4];
        let mut bytes = bits.clone();
        for g in 0..rows * ng {
            let s = 0.02 + 0.001 * g as f32;
            bytes.extend_from_slice(&cortiq_core::quant::f32_to_f16(s).to_le_bytes());
        }
        for r in 0..rows {
            let b = bits[r] as usize;
            let (mut acc, mut nb) = (0u64, 0usize);
            let mut rowbytes = Vec::new();
            for i in 0..cols {
                let v = ((i * 7 + r * 13) % (1 << b)) as u64;
                acc = (acc << b) | v;
                nb += b;
                while nb >= 8 {
                    nb -= 8;
                    rowbytes.push(((acc >> nb) & 0xFF) as u8);
                }
            }
            if nb > 0 {
                rowbytes.push(((acc << (8 - nb)) & 0xFF) as u8);
            }
            bytes.extend_from_slice(&rowbytes);
        }
        let x1: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.19).sin()).collect();
        let x2: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).cos()).collect();
        let offsets = vbit_row_offsets(&bytes, rows, cols);

        let (mut a1, mut a2) = (vec![0f32; rows], vec![0f32; rows]);
        vbitmatvec(&bytes, &offsets, &x1, rows, cols, &mut a1, None);
        vbitmatvec(&bytes, &offsets, &x2, rows, cols, &mut a2, None);
        let (mut b1, mut b2) = (vec![0f32; rows], vec![0f32; rows]);
        vbitmatvec2(
            &bytes, &offsets, &x1, &x2, rows, cols, &mut b1, &mut b2, None,
        );
        assert_eq!(a1, b1, "fused vbit lane 1 must be bit-identical");
        assert_eq!(a2, b2, "fused vbit lane 2 must be bit-identical");
    }

    /// Fused two-input q4 matvec must equal two single matvecs exactly.
    #[test]
    fn q4matvec2_equals_two_singles() {
        let (rows, cols) = (8, 128);
        let groups = rows * cols / GROUP_SIZE;
        let mut bytes = Vec::with_capacity(groups * 16 + groups * 2);
        for i in 0..groups * 16 {
            bytes.push((((i * 7 + 3) % 256) & 0xFF) as u8);
        }
        for g in 0..groups {
            let s = 0.01 + 0.003 * g as f32;
            bytes.extend_from_slice(&cortiq_core::quant::f32_to_f16(s).to_le_bytes());
        }
        // Include an outlier channel so the SDOT correction path is
        // exercised in the pair kernel too.
        let mut x1: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.17).sin()).collect();
        x1[9] = 250.0;
        let x2: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.23).cos()).collect();

        let (mut a1, mut a2) = (vec![0f32; rows], vec![0f32; rows]);
        q4matvec(&bytes, &x1, rows, cols, &mut a1, None);
        q4matvec(&bytes, &x2, rows, cols, &mut a2, None);
        let (mut b1, mut b2) = (vec![0f32; rows], vec![0f32; rows]);
        q4matvec2(&bytes, &x1, &x2, rows, cols, &mut b1, &mut b2, None);
        assert_eq!(a1, b1, "fused q4 lane 1 must be bit-identical");
        assert_eq!(a2, b2, "fused q4 lane 2 must be bit-identical");
    }

    /// Multi-matrix job must equal separate matvecs exactly — same
    /// kernels, only the dispatch is fused.
    #[test]
    fn matvec_many_equals_separate_matvecs() {
        use crate::pool::Pool;
        let (r1, r2, cols) = (300, 200, 64);
        let mk = |salt: usize, rows: usize| {
            QTensor::from_f32(
                (0..rows * cols)
                    .map(|i| ((i * 7 + salt) % 97) as f32 / 97.0 - 0.5)
                    .collect(),
                rows,
                cols,
            )
        };
        let (a, b) = (mk(1, r1), mk(5, r2));
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).sin()).collect();
        let pool = Pool::new(3);

        let (mut ea, mut eb) = (vec![0f32; r1], vec![0f32; r2]);
        a.matvec(&x, &mut ea, Some(&pool));
        b.matvec(&x, &mut eb, Some(&pool));
        let (mut ga, mut gb) = (vec![0f32; r1], vec![0f32; r2]);
        QTensor::matvec_many([&a, &b], &x, [&mut ga, &mut gb], Some(&pool));
        assert_eq!(ea, ga, "fused multi-matrix lane 1 must be bit-identical");
        assert_eq!(eb, gb, "fused multi-matrix lane 2 must be bit-identical");
    }

    /// The public Q4TP operator must take the real mapped matvec_many arm,
    /// rather than the F32 fallback above.  Build a tiny valid CMF so both
    /// handles retain their mmap payloads, then compare the fused dispatch
    /// with two ordinary mapped matvec calls bit-for-bit.
    #[test]
    fn q4tp_matvec_many_equals_separate_matvecs() {
        use crate::pool::Pool;
        use cortiq_core::{CMF_VERSION, CmfHeader, CmfModel, QuantType, TensorSpec};

        let (r1, r2, cols) = (300usize, 200usize, 64usize);
        let arch: cortiq_core::ModelArch = serde_json::from_value(serde_json::json!({
            "arch_name": "tiny-q4tp",
            "hidden_size": cols,
            "intermediate_size": cols * 2,
            "num_layers": 1,
            "num_attention_heads": 2,
            "num_kv_heads": 1,
            "head_dim": 32,
            "vocab_size": r1,
            "layer_types": ["FullAttention"],
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 8,
            "linear_conv_kernel_dim": 0,
            "linear_num_key_heads": 0,
            "linear_num_value_heads": 0
        }))
        .unwrap();
        let header = CmfHeader {
            format: "cmf".into(),
            version: CMF_VERSION,
            arch,
            quant_type: QuantType::Q4Block,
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
        let specs = [
            TensorSpec {
                name: "q".into(),
                dtype: TensorDtype::Q4TiledP,
                shape: vec![r1, cols],
                data: synth_q4tp(r1, cols),
            },
            TensorSpec {
                name: "kv".into(),
                dtype: TensorDtype::Q4TiledP,
                shape: vec![r2, cols],
                data: synth_q4tp(r2, cols),
            },
        ];
        let dir = std::env::temp_dir().join(format!("cmf-q4tp-many-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.cmf");
        CmfModel::write(&path, &header, &specs, None, None).unwrap();
        let model = Arc::new(CmfModel::open(&path).unwrap());
        let (a, b) = (
            QTensor::from_model(&model, "q").unwrap(),
            QTensor::from_model(&model, "kv").unwrap(),
        );
        assert_eq!(a.model_dtype(), Some(TensorDtype::Q4TiledP));
        assert_eq!(b.model_dtype(), Some(TensorDtype::Q4TiledP));
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 17 + 3) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let pool = Pool::new(3);
        let (mut ea, mut eb) = (vec![0.0f32; r1], vec![0.0f32; r2]);
        a.matvec(&x, &mut ea, Some(&pool));
        b.matvec(&x, &mut eb, Some(&pool));
        let (mut ga, mut gb) = (vec![0.0f32; r1], vec![0.0f32; r2]);
        QTensor::matvec_many([&a, &b], &x, [&mut ga, &mut gb], Some(&pool));
        assert_eq!(ea, ga, "Q4TP fused lane 1 must be bit-identical");
        assert_eq!(eb, gb, "Q4TP fused lane 2 must be bit-identical");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The fast expert kernel (`moe_fast`): its scales are bit for bit
    /// those of `scales_into`, whole experts equal `moe_gate_up_rows` +
    /// `moe_down_rows` up to the rounding of a sixteen-lane sum, with
    /// activation outliers on both stages, empty groups, groups past four
    /// tokens, and the same bits with and without a pool.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_expert_rows_match_the_row_kernels() {
        use crate::pool::Pool;
        use cortiq_core::{CMF_VERSION, CmfHeader, CmfModel, QuantType, TensorSpec};

        // The scales, every row width the code decode has a path for.
        for (rows, cols) in [(32usize, 2560usize), (16, 640), (48, 192), (16, 64)] {
            let bytes = synth_q4tp(rows, cols);
            let v = Q4tpView::new(&bytes, rows, cols);
            let gpr = cols / GROUP_SIZE;
            for r0 in (0..rows).step_by(16) {
                let Some(got) = moe_fast::block_scales(&v, r0, gpr) else {
                    eprintln!("fast_expert_rows: no AVX-512 VNNI here, skipped");
                    return;
                };
                for i in 0..16 {
                    let mut want = vec![0f32; gpr];
                    v.scales_into(r0 + i, gpr, &mut want);
                    assert_eq!(
                        want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        got[i * gpr..(i + 1) * gpr].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "scales of row {} ({rows}x{cols})",
                        r0 + i
                    );
                }
            }
        }

        let (h, inter, ne) = (256usize, 640usize, 5usize);
        let arch: cortiq_core::ModelArch = serde_json::from_value(serde_json::json!({
            "arch_name": "tiny-q4tp-moe",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_layers": 1,
            "num_attention_heads": h / 32,
            "num_kv_heads": 1,
            "head_dim": 32,
            "vocab_size": 8,
            "layer_types": ["FullAttention"],
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 8,
            "linear_conv_kernel_dim": 0,
            "linear_num_key_heads": 0,
            "linear_num_value_heads": 0
        }))
        .unwrap();
        let header = CmfHeader {
            format: "cmf".into(),
            version: CMF_VERSION,
            arch,
            quant_type: QuantType::Q4Block,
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
        let mut specs = Vec::new();
        for e in 0..ne {
            for (k, (n, r, c)) in [("g", inter, h), ("u", inter, h), ("d", h, inter)]
                .into_iter()
                .enumerate()
            {
                let mut data = synth_q4tp(r, c);
                for (i, byte) in data[..r * (c / GROUP_SIZE) * Q4TP_NIB]
                    .iter_mut()
                    .enumerate()
                {
                    *byte ^= ((i * (e * 3 + k + 1)) % 251) as u8;
                }
                specs.push(TensorSpec {
                    name: format!("{n}{e}"),
                    dtype: TensorDtype::Q4TiledP,
                    shape: vec![r, c],
                    data,
                });
            }
        }
        let dir = std::env::temp_dir().join(format!("cmf-moe-fast-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.cmf");
        CmfModel::write(&path, &header, &specs, None, None).unwrap();
        let model = Arc::new(CmfModel::open(&path).unwrap());
        let t = |n: String| QTensor::from_model(&model, &n).unwrap();
        let g: Vec<QTensor> = (0..ne).map(|e| t(format!("g{e}"))).collect();
        let u: Vec<QTensor> = (0..ne).map(|e| t(format!("u{e}"))).collect();
        let d: Vec<QTensor> = (0..ne).map(|e| t(format!("d{e}"))).collect();
        let b = 6usize;
        let mut xs: Vec<f32> = (0..b * h)
            .map(|i| ((i * 31 + 7) % 89) as f32 / 89.0 - 0.5)
            .collect();
        xs[5] = 9.0; // an activation outlier on token 0
        // Expert -> its tokens: five (a full chunk and one more), one, none, three, two.
        let groups: Vec<Vec<usize>> = vec![vec![0, 1, 2, 3, 4], vec![5], vec![], vec![2, 0, 5], vec![1, 3]];
        let lens: Vec<usize> = groups.iter().map(|v| v.len()).collect();
        let n_pairs: usize = lens.iter().sum();
        let pool = Pool::new(3);
        let close = |want: &[f32], got: &[f32], rel: f32, what: &str| {
            assert_eq!(want.len(), got.len(), "{what}: length");
            let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(top > 0.0, "{what}: an all-zero reference proves nothing");
            for (i, (w, v)) in want.iter().zip(got).enumerate() {
                assert!((w - v).abs() <= rel * top, "{what}: [{i}] {w} vs {v} (scale {top})");
            }
        };

        // The reference: the two row kernels.
        let pairs: Vec<(&QTensor, &QTensor)> = (0..ne).map(|e| (&g[e], &u[e])).collect();
        let mut gs: Vec<Vec<f32>> = (0..n_pairs).map(|_| vec![0f32; inter]).collect();
        assert!(QTensor::moe_gate_up_rows(&pairs, &groups, &xs, &mut gs, Some(&pool)));
        let downs: Vec<&QTensor> = d.iter().collect();
        let mut ds: Vec<Vec<f32>> = (0..n_pairs).map(|_| vec![0f32; h]).collect();
        assert!(QTensor::moe_down_rows(&downs, &lens, &gs, &mut ds, Some(&pool)));

        let triples: Vec<(&QTensor, &QTensor, &QTensor)> = (0..ne).map(|e| (&g[e], &u[e], &d[e])).collect();
        let mut out = vec![0f32; n_pairs * h];
        let mut gs_fast = Vec::new();
        if !moe_fast::run_stages(&triples, &groups, &xs, &mut out, Some(&pool), None, Some(&mut gs_fast)) {
            eprintln!("fast_expert_rows: the int8 activation kernels are off here, skipped");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        close(&gs.concat(), &gs_fast, 1e-4, "gate and up");
        close(&ds.concat(), &out, 1e-2, "whole experts");

        // The down stage alone on the reference's gate rows, one of them
        // with an outlier (the gate rows of a real expert have them).
        let mut gs_out = gs.clone();
        let top = gs.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        gs_out[0][3] = 40.0 * top;
        let mut ds_out: Vec<Vec<f32>> = (0..n_pairs).map(|_| vec![0f32; h]).collect();
        assert!(QTensor::moe_down_rows(&downs, &lens, &gs_out, &mut ds_out, Some(&pool)));
        let mut out2 = vec![0f32; n_pairs * h];
        assert!(moe_fast::run_stages(&triples, &groups, &xs, &mut out2, Some(&pool), Some(&gs_out.concat()), None));
        close(&ds_out.concat(), &out2, 1e-4, "down");

        // The same bits on the calling thread alone, and a refusal the caller can fall back from.
        let mut out3 = vec![0f32; n_pairs * h];
        assert!(QTensor::moe_expert_rows_fast(&triples, &groups, &xs, &mut out3, None));
        assert_eq!(
            out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out3.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "pooled and serial runs must agree bit for bit"
        );
        // A pool on two NUMA nodes gives each side half of every matrix's rows: the same bits again.
        pool.mark_two_nodes(true);
        let mut out4 = vec![0f32; n_pairs * h];
        assert!(QTensor::moe_expert_rows_fast(&triples, &groups, &xs, &mut out4, Some(&pool)));
        let mut out5 = vec![0f32; n_pairs * h];
        assert!(moe_fast::run_stages(&triples, &groups, &xs, &mut out5, Some(&pool), Some(&gs_out.concat()), None));
        pool.mark_two_nodes(false);
        assert_eq!(
            out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out4.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "the rows split over two sides must agree bit for bit"
        );
        assert_eq!(
            out2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out5.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "the down rows split over two sides must agree bit for bit"
        );
        let mut short = vec![0f32; n_pairs * h - 1];
        assert!(!QTensor::moe_expert_rows_fast(&triples, &groups, &xs, &mut short, Some(&pool)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The MiMo speculative verify's kernels: several tokens' MoE through
    /// `moe_gate_up_rows` / `moe_down_rows` (+ the caller's route-order sum)
    /// is bit-identical to each token alone through `moe_gate_up_many` /
    /// `moe_down_many` (decode), and a row-exact `q4tp_matmat` of five
    /// tokens (wide enough for the blocked tiles) equals five matvecs.
    #[test]
    fn multi_token_moe_rows_equal_single_token_decode() {
        use crate::pool::Pool;
        use cortiq_core::{CMF_VERSION, CmfHeader, CmfModel, QuantType, TensorSpec};

        let (h, inter, ne) = (64usize, 128usize, 3usize);
        let arch: cortiq_core::ModelArch = serde_json::from_value(serde_json::json!({
            "arch_name": "tiny-q4tp-moe",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_layers": 1,
            "num_attention_heads": 2,
            "num_kv_heads": 1,
            "head_dim": 32,
            "vocab_size": 8,
            "layer_types": ["FullAttention"],
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 8,
            "linear_conv_kernel_dim": 0,
            "linear_num_key_heads": 0,
            "linear_num_value_heads": 0
        }))
        .unwrap();
        let header = CmfHeader {
            format: "cmf".into(),
            version: CMF_VERSION,
            arch,
            quant_type: QuantType::Q4Block,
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
        let mut specs = Vec::new();
        for e in 0..ne {
            for (k, (n, r, c)) in [("g", inter, h), ("u", inter, h), ("d", h, inter)]
                .into_iter()
                .enumerate()
            {
                // Distinct experts: perturb only the nibble plane (any byte
                // is a valid pair of codes; the ladder stays intact).
                let mut data = synth_q4tp(r, c);
                for (i, byte) in data[..r * (c / GROUP_SIZE) * Q4TP_NIB]
                    .iter_mut()
                    .enumerate()
                {
                    *byte ^= ((i * (e * 3 + k + 1)) % 251) as u8;
                }
                specs.push(TensorSpec {
                    name: format!("{n}{e}"),
                    dtype: TensorDtype::Q4TiledP,
                    shape: vec![r, c],
                    data,
                });
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "cmf-moe-rows-{}-{}",
            std::process::id(),
            FLOAT_ACTIVATIONS.get()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.cmf");
        CmfModel::write(&path, &header, &specs, None, None).unwrap();
        let model = Arc::new(CmfModel::open(&path).unwrap());
        let t = |n: String| QTensor::from_model(&model, &n).unwrap();
        let g: Vec<QTensor> = (0..ne).map(|e| t(format!("g{e}"))).collect();
        let u: Vec<QTensor> = (0..ne).map(|e| t(format!("u{e}"))).collect();
        let d: Vec<QTensor> = (0..ne).map(|e| t(format!("d{e}"))).collect();
        let b = 4usize;
        let mut xs: Vec<f32> = (0..b * h)
            .map(|i| ((i * 31 + 7) % 89) as f32 / 89.0 - 0.5)
            .collect();
        xs[5] = 9.0; // an activation outlier on token 0
        // Token -> (experts in route order, weights).
        let routes: Vec<(Vec<usize>, Vec<f32>)> = vec![
            (vec![2, 0], vec![0.6, 0.4]),
            (vec![0, 1, 2], vec![0.2, 0.5, 0.3]),
            (vec![1], vec![1.0]),
            (vec![2, 1, 0], vec![0.25, 0.25, 0.5]),
        ];
        let pool = Pool::new(3);
        // Decode reference, token by token.
        let mut want = vec![0f32; b * h];
        for (tk, (idx, w)) in routes.iter().enumerate() {
            let x = &xs[tk * h..(tk + 1) * h];
            let pairs: Vec<(&QTensor, &QTensor)> = idx.iter().map(|&e| (&g[e], &u[e])).collect();
            let mut gs: Vec<Vec<f32>> = idx.iter().map(|_| vec![0f32; inter]).collect();
            assert!(QTensor::moe_gate_up_many(&pairs, x, &mut gs, Some(&pool)));
            if FLOAT_ACTIVATIONS.get() {
                for (slot, &e) in idx.iter().enumerate() {
                    let (mut gate, mut up) = (vec![0.0; inter], vec![0.0; inter]);
                    g[e].matvec(x, &mut gate, Some(&pool));
                    u[e].matvec(x, &mut up, Some(&pool));
                    for (v, u) in gate.iter_mut().zip(up) {
                        *v = (*v / (1.0 + (-*v).exp())) * u;
                    }
                    assert_eq!(gs[slot], gate, "float gate/up must equal ordinary matvecs");
                }
            }
            let downs: Vec<&QTensor> = idx.iter().map(|&e| &d[e]).collect();
            assert!(QTensor::moe_down_many(
                &downs,
                &gs,
                w,
                &mut want[tk * h..(tk + 1) * h],
                Some(&pool)
            ));
        }
        if FLOAT_ACTIVATIONS.get() {
            for (tk, (idx, w)) in routes.iter().enumerate() {
                let mut scalar = vec![0.0; h];
                for (&e, &weight) in idx.iter().zip(w) {
                    let (mut gate, mut up, mut down) =
                        (vec![0.0; inter], vec![0.0; inter], vec![0.0; h]);
                    g[e].matvec(&xs[tk * h..(tk + 1) * h], &mut gate, Some(&pool));
                    u[e].matvec(&xs[tk * h..(tk + 1) * h], &mut up, Some(&pool));
                    for (v, u) in gate.iter_mut().zip(up) {
                        *v = (*v / (1.0 + (-*v).exp())) * u;
                    }
                    d[e].matvec(&gate, &mut down, Some(&pool));
                    for (v, d) in scalar.iter_mut().zip(down) {
                        *v += weight * d;
                    }
                }
                assert_eq!(
                    &want[tk * h..(tk + 1) * h],
                    scalar,
                    "float many equals scalar experts"
                );
            }
        }
        // All four tokens at once, grouped by expert.
        let mut experts: Vec<usize> = Vec::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (tk, (idx, _)) in routes.iter().enumerate() {
            for &e in idx {
                match experts.iter().position(|&x| x == e) {
                    Some(k) => groups[k].push(tk),
                    None => {
                        experts.push(e);
                        groups.push(vec![tk]);
                    }
                }
            }
        }
        let n_pairs: usize = groups.iter().map(|g| g.len()).sum();
        let pairs: Vec<(&QTensor, &QTensor)> = experts.iter().map(|&e| (&g[e], &u[e])).collect();
        let mut gs: Vec<Vec<f32>> = (0..n_pairs).map(|_| vec![0f32; inter]).collect();
        assert!(QTensor::moe_gate_up_rows(
            &pairs,
            &groups,
            &xs,
            &mut gs,
            Some(&pool)
        ));
        let downs: Vec<&QTensor> = experts.iter().map(|&e| &d[e]).collect();
        let lens: Vec<usize> = groups.iter().map(|g| g.len()).collect();
        let mut ds: Vec<Vec<f32>> = (0..n_pairs).map(|_| vec![0f32; h]).collect();
        assert!(QTensor::moe_down_rows(
            &downs,
            &lens,
            &gs,
            &mut ds,
            Some(&pool)
        ));
        let slot = |tk: usize, e: usize| {
            let k = experts.iter().position(|&x| x == e).unwrap();
            groups[..k].iter().map(|g| g.len()).sum::<usize>()
                + groups[k].iter().position(|&x| x == tk).unwrap()
        };
        let mut got = vec![0f32; b * h];
        for (tk, (idx, w)) in routes.iter().enumerate() {
            for i in 0..h {
                let mut acc = 0f32;
                for (&e, &we) in idx.iter().zip(w) {
                    acc += we * ds[slot(tk, e)][i];
                }
                got[tk * h + i] = acc;
            }
        }
        assert!(want.iter().any(|v| *v != 0.0));
        assert_eq!(
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "multi-token MoE must equal decode bit for bit"
        );

        // Row-exact q4tp_matmat: five tokens (a blocked 1x4 tile + tail
        // otherwise) equal five matvecs.
        let b5 = 5usize;
        let x5: Vec<f32> = (0..b5 * h)
            .map(|i| ((i * 13 + 5) % 71) as f32 / 71.0 - 0.5)
            .collect();
        let mut mm = vec![0f32; b5 * inter];
        row_exact_scope(|| g[1].matmat(&x5, b5, &mut mm, Some(&pool)));
        for tk in 0..b5 {
            let mut mv = vec![0f32; inter];
            g[1].matvec(&x5[tk * h..(tk + 1) * h], &mut mv, Some(&pool));
            assert_eq!(
                mv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                mm[tk * inter..(tk + 1) * inter]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "row-exact matmat token {tk}"
            );
        }
        // Other concurrent tests/requests may still hold the shared mode.
        // Nested, overlapping and unwind restoration is checked separately.
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The row-exact fix must not touch the fast path. Outside the scope
    /// ARM runs the same two-row tile, whose cells are the matvec's bits.
    /// Inside the scope every column equals its token's matvec. `q4tp_matmat_with`
    /// takes the mode as an argument, so a concurrent test holding the
    /// shared scope cannot flip it under this one.
    #[test]
    fn q4tp_matmat_fast_path_unchanged_outside_row_exact() {
        use crate::pool::Pool;
        use std::sync::atomic::Ordering::Relaxed;
        let _alt = Q4TP_ALT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The tuned shape, which is also what an unset switch picks.
        Q4TP_ALT.store(2, Relaxed);
        let pool = Pool::new(3);
        // Under 500k cells, so macOS keeps the matmat off the AMX; the
        // second shape runs across pool workers (rows >= 256) with 32
        // groups of accumulation and a tail after two 1x4 tiles.
        for &(rows, cols, b) in &[(64usize, 256usize, 7usize), (320, 1024, 9)] {
            let bytes = synth_q4tp(rows, cols);
            let mut xs: Vec<f32> = (0..b * cols)
                .map(|i| ((i * 29 + 11) % 83) as f32 / 83.0 - 0.5)
                .collect();
            xs[3] = 7.5; // an activation outlier on token 0
            let run = |exact: bool| {
                let mut out = vec![0f32; b * rows];
                q4tp_matmat_with(&bytes, &xs, b, rows, cols, &mut out, Some(&pool), exact);
                out
            };
            let (fast, exact) = (run(false), run(true));
            #[cfg(not(target_arch = "aarch64"))]
            let _ = fast;
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let mut matvecs = vec![0f32; b * rows];
            for (bi, o) in matvecs.chunks_mut(rows).enumerate() {
                q4tp_matvec(
                    &bytes,
                    &xs[bi * cols..(bi + 1) * cols],
                    rows,
                    cols,
                    o,
                    Some(&pool),
                );
            }
            assert!(matvecs.iter().any(|v| *v != 0.0));
            assert_eq!(
                bits(&exact),
                bits(&matvecs),
                "{rows}x{cols} b={b}: row-exact matmat must equal per-token matvecs"
            );
            #[cfg(target_arch = "aarch64")]
            assert_eq!(bits(&fast), bits(&exact), "{rows}x{cols} b={b}: one kernel, one answer");
        }
        Q4TP_ALT.store(0, Relaxed);
    }

    #[test]
    fn row_exact_scopes_survive_overlap_nesting_and_unwind() {
        use std::sync::{Barrier, atomic::{AtomicUsize, Ordering}};
        // A private counter makes this restoration test independent of
        // numerical tests concurrently using the production counter.
        let active = AtomicUsize::new(0);
        counted_row_exact_scope(&active, || {
            assert_eq!(active.load(Ordering::Acquire), 1);
            counted_row_exact_scope(&active, || {
                assert_eq!(active.load(Ordering::Acquire), 2);
            });
            assert_eq!(active.load(Ordering::Acquire), 1);
        });
        assert_eq!(active.load(Ordering::Acquire), 0);

        let both_entered = Barrier::new(2);
        let release_last = Barrier::new(2);
        std::thread::scope(|s| {
            let first = s.spawn(|| counted_row_exact_scope(&active, || {
                both_entered.wait();
            }));
            let last = s.spawn(|| counted_row_exact_scope(&active, || {
                both_entered.wait();
                release_last.wait();
            }));
            first.join().unwrap();
            let after_first = active.load(Ordering::Acquire);
            release_last.wait();
            last.join().unwrap();
            assert_eq!(after_first, 1, "second request must remain exact");
        });
        assert_eq!(active.load(Ordering::Acquire), 0);
        let panic = std::panic::catch_unwind(|| {
            counted_row_exact_scope(&active, || panic!("scope unwind"));
        });
        assert!(panic.is_err());
        assert_eq!(active.load(Ordering::Acquire), 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn nemochonk_short_panels_match_single_column_tails() {
        if !a8w8_enabled() || !q4tp_fma_x86() {
            return;
        }
        let pool = Pool::new(2);
        for (rows, cols) in [(33, 1536), (17, 6144), (257, 288)] {
            let bytes = synth_q4tp(rows, cols);
            for b in 2..=7 {
                let mut xs: Vec<f32> = (0..b * cols)
                    .map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 500.0)
                    .collect();
                for (i, row) in xs.chunks_exact_mut(cols).enumerate() {
                    row[7 * i] = 32.0;
                }
                let mut want = vec![f32::NAN; b * rows];
                let mut got = want.clone();
                q4tp_matmat_with(&bytes, &xs, b, rows, cols, &mut want, Some(&pool), true);
                // Exercise the kernel even on AVX-512 hosts where dispatch would skip it.
                // SAFETY: checked AVX2 + FMA above, whole vectors of the declared shape.
                unsafe {
                    q4tp_short_panel(&Q4tpView::new(&bytes, rows, cols), &xs, rows, cols, &mut got, Some(&pool));
                }
                for (i, (a, z)) in want.into_iter().zip(got).enumerate() {
                    assert!(a.is_finite());
                    assert_eq!(a.to_bits(), z.to_bits(), "{rows}x{cols}, b={b}, cell {i}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn nemochonk_short_panels_respect_precision_scopes() {
        let (rows, cols, b) = (27, 288, 3);
        let bytes = synth_q4tp(rows, cols);
        let xs: Vec<f32> = (0..b * cols).map(|i| (i % 31) as f32 / 31.0 - 0.5).collect();
        let compare = || {
            let dt = TensorDtype::Q4TiledP;
            let mut want = vec![f32::NAN; b * rows];
            let mut got = want.clone();
            assert!(tiledp_matmat_host(dt, &bytes, &xs, b, rows, cols, &mut want, None));
            assert!(tiledp_matmat_host_panels(dt, &bytes, &xs, b, rows, cols, &mut got, None, true));
            assert_eq!(want, got);
        };
        float_activations_scope(compare);
        row_exact_scope(compare);
    }

    /// The host's prompt and draft verification use the same ordered float
    /// sums as separate exact decode rows, including worker and group tails.
    #[test]
    fn tiledp_matmat_host_float_is_exact() {
        let pool = Pool::with_spin(3, 4000);
        let dt = TensorDtype::Q4TiledP;
        for (rows, cols) in [(19, 5120), (17, 2304), (269, 256), (267, 288)] {
            let bytes = synth_q4tp(rows, cols);
            for b in [0, 1, 3, 8, 13] {
                let xs: Vec<f32> = (0..b * cols)
                    .map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 500.0)
                    .collect();
                let mut got = vec![f32::NAN; b * rows + 1];
                assert!(float_activations_scope(|| {
                    tiledp_matmat_host(dt, &bytes, &xs, b, rows, cols, &mut got, Some(&pool))
                }));
                assert!(got[b * rows].is_nan());
                let mut one = vec![0.0; rows];
                for (bi, x) in xs.chunks_exact(cols).enumerate() {
                    assert!(tiledp_rows_host(dt, &bytes, x, rows, cols, &mut one, None, true));
                    for (r, expected) in one.iter().enumerate() {
                        assert_eq!(
                            got[bi * rows + r].to_bits(),
                            expected.to_bits(),
                            "cols={cols} b={b} input={bi} row={r}"
                        );
                    }
                }
            }
        }
    }

    /// `tiledp_rows_host` on one DeepSeek-V4.1-Flash expert (gate and up
    /// 2304x5120, down 5120x2304, q4tp): the float rows and the int8 ones
    /// agree, and with `CMF_HOST_EXPERT_BENCH=<threads>` both are timed (64
    /// experts' bytes, so the reads come from memory and not the cache).
    #[test]
    fn tiledp_rows_host_expert() {
        let (dim, inter) = (5120usize, 2304usize);
        let g = synth_q4tp(inter, dim);
        let d = synth_q4tp(dim, inter);
        let x: Vec<f32> = (0..dim).map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 500.0).collect();
        let a: Vec<f32> = (0..inter).map(|i| ((i * 104729 % 997) as f32 - 498.0) / 400.0).collect();
        let (mut e1, mut e2) = (vec![0f32; inter], vec![0f32; inter]);
        assert!(tiledp_rows_host(TensorDtype::Q4TiledP, &g, &x, inter, dim, &mut e1, None, true));
        assert!(tiledp_rows_host(TensorDtype::Q4TiledP, &g, &x, inter, dim, &mut e2, None, false));
        let (num, den) = e1.iter().zip(&e2).fold((0f64, 0f64), |(n, d), (p, q)| (n + ((p - q) as f64).powi(2), d + (*p as f64).powi(2)));
        let rms = (num / den.max(1e-30)).sqrt();
        eprintln!("host expert: int8 rows off the float ones by {rms:.2e} (relative RMS)");
        assert!(rms < 2e-2, "int8 rows off the float ones by {rms:.2e}");
        assert!(!tiledp_rows_host(TensorDtype::Q4TiledP, &g[..g.len() / 2], &x, inter, dim, &mut e1, None, true));
        // a prompt call's rows of the expert together: as each row alone
        let b = 5;
        let xs: Vec<f32> = (0..b * dim).map(|i| ((i * 6151 % 1013) as f32 - 506.0) / 450.0).collect();
        let mut all = vec![0f32; b * inter];
        assert!(tiledp_matmat_host(TensorDtype::Q4TiledP, &g, &xs, b, inter, dim, &mut all, None));
        for r in 0..b {
            let mut one = vec![0f32; inter];
            assert!(tiledp_rows_host(TensorDtype::Q4TiledP, &g, &xs[r * dim..(r + 1) * dim], inter, dim, &mut one, None, false));
            let (num, den) = one.iter().zip(&all[r * inter..(r + 1) * inter]).fold((0f64, 0f64), |(n, d), (p, q)| (n + ((p - q) as f64).powi(2), d + (*p as f64).powi(2)));
            let rms = (num / den.max(1e-30)).sqrt();
            assert!(rms < 5e-3, "row {r} of a batch off its matvec by {rms:.2e}");
        }
        assert!(!tiledp_matmat_host(TensorDtype::Q4TiledP, &g[..g.len() / 2], &xs, b, inter, dim, &mut all, None));
        // several payloads in one dispatch (q2tp gate/up, q4tp down, as the
        // CUDA backend's cold tier holds them): each as it alone, bit for bit
        let g2 = synth_q2tp(inter, dim);
        let pool2 = Pool::with_spin(4, 400_000);
        let mut solo = vec![vec![0f32; inter]; 3];
        assert!(tiledp_rows_host(TensorDtype::Q2TiledP, &g2, &x, inter, dim, &mut solo[0], Some(&pool2), false));
        assert!(tiledp_rows_host(TensorDtype::Q4TiledP, &g, &x, inter, dim, &mut solo[1], Some(&pool2), false));
        assert!(tiledp_rows_host(TensorDtype::Q2TiledP, &g2, &x, inter, dim, &mut solo[2], Some(&pool2), false));
        let mut many = vec![vec![0f32; inter]; 3];
        {
            let mut it = many.iter_mut();
            let (m0, m1, m2) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
            let mut sets = vec![
                HostRows { dtype: TensorDtype::Q2TiledP, bytes: &g2, rows: inter, x: 0, out: m0 },
                HostRows { dtype: TensorDtype::Q4TiledP, bytes: &g, rows: inter, x: 0, out: m1 },
                HostRows { dtype: TensorDtype::Q2TiledP, bytes: &g2, rows: inter, x: 0, out: m2 },
            ];
            assert!(tiledp_rows_host_many(&mut sets, &[&x], dim, Some(&pool2), false) || !a8w8_enabled());
        }
        if a8w8_enabled() {
            assert_eq!(solo, many, "a payload of a batch off its own call");
            let mut dn1 = vec![0f32; dim];
            assert!(tiledp_rows_host(TensorDtype::Q4TiledP, &d, &a, dim, inter, &mut dn1, Some(&pool2), false));
            let mut dn2 = vec![0f32; 2 * dim];
            let (p, q) = dn2.split_at_mut(dim);
            let a2: Vec<f32> = a.iter().map(|v| -v).collect();
            let mut sets = vec![HostRows { dtype: TensorDtype::Q4TiledP, bytes: &d, rows: dim, x: 1, out: q }, HostRows { dtype: TensorDtype::Q4TiledP, bytes: &d, rows: dim, x: 0, out: p }];
            assert!(tiledp_rows_host_many(&mut sets, &[&a, &a2], inter, Some(&pool2), false));
            assert_eq!(dn1, dn2[..dim], "a down of a batch off its own call");
        }
        // the float rows: each payload of a batch as its own exact call, bit for bit
        {
            let (mut e1, mut e2) = (vec![0f32; inter], vec![0f32; dim]);
            assert!(tiledp_rows_host(TensorDtype::Q4TiledP, &g, &x, inter, dim, &mut e1, Some(&pool2), true));
            assert!(tiledp_rows_host(TensorDtype::Q4TiledP, &d, &a, dim, inter, &mut e2, Some(&pool2), true));
            let (mut f1, mut f2) = (vec![0f32; 2 * inter], vec![0f32; dim]);
            let (p, q) = f1.split_at_mut(inter);
            let mut sets = vec![HostRows { dtype: TensorDtype::Q4TiledP, bytes: &g, rows: inter, x: 0, out: p }, HostRows { dtype: TensorDtype::Q4TiledP, bytes: &g, rows: inter, x: 0, out: q }];
            assert!(tiledp_rows_host_many(&mut sets, &[&x], dim, Some(&pool2), true));
            assert_eq!(e1, f1[..inter], "an exact gate of a batch off its own call");
            assert_eq!(e1, f1[inter..], "an exact up of a batch off its own call");
            let mut sets = vec![HostRows { dtype: TensorDtype::Q4TiledP, bytes: &d, rows: dim, x: 0, out: &mut f2 }];
            assert!(tiledp_rows_host_many(&mut sets, &[&a], inter, Some(&pool2), true));
            assert_eq!(e2, f2, "an exact down of a batch off its own call");
            let mut sets = vec![HostRows { dtype: TensorDtype::Q2TiledP, bytes: &g2, rows: inter, x: 0, out: &mut e1 }];
            assert!(!tiledp_rows_host_many(&mut sets, &[&x], dim, Some(&pool2), true), "exact rows of a q2tp payload");
        }
        let Some(threads) = std::env::var("CMF_HOST_EXPERT_BENCH").ok().and_then(|v| v.trim().parse::<usize>().ok()) else { return };
        let pool = Pool::with_spin(threads.max(1), 400_000);
        let n = 64;
        let gs_: Vec<Vec<u8>> = (0..n).map(|_| g.clone()).collect();
        let us: Vec<Vec<u8>> = (0..n).map(|_| g.clone()).collect();
        let ds: Vec<Vec<u8>> = (0..n).map(|_| d.clone()).collect();
        let bytes = (g.len() * 2 + d.len()) as f64;
        for exact in [true, false] {
            let (mut go, mut uo, mut dn) = (vec![0f32; inter], vec![0f32; inter], vec![0f32; dim]);
            for round in 0..3 {
                let t = std::time::Instant::now();
                for k in 0..n {
                    tiledp_rows_host(TensorDtype::Q4TiledP, &gs_[k], &x, inter, dim, &mut go, Some(&pool), exact);
                    tiledp_rows_host(TensorDtype::Q4TiledP, &us[k], &x, inter, dim, &mut uo, Some(&pool), exact);
                    tiledp_rows_host(TensorDtype::Q4TiledP, &ds[k], &a, dim, inter, &mut dn, Some(&pool), exact);
                }
                let s = t.elapsed().as_secs_f64() / n as f64;
                eprintln!(
                    "host expert ({}, {threads} threads, round {round}): {:.3} ms, {:.1} GB/s",
                    if exact { "float" } else { "int8" },
                    s * 1e3,
                    bytes / s / 1e9
                );
            }
        }
        // a layer's picks batched (two dispatches), q4tp, float and int8 rows
        for exact in [true, false] {
            for per in [1usize, 2, 4] {
                let mut gu = vec![0f32; 2 * per * inter];
                let mut dn = vec![0f32; per * dim];
                for round in 0..3 {
                    let t = std::time::Instant::now();
                    for k in (0..n).step_by(per) {
                        let (gs, us2) = gu.split_at_mut(per * inter);
                        let mut sets: Vec<HostRows<'_>> = Vec::new();
                        for (j, (gc, uc)) in gs.chunks_mut(inter).zip(us2.chunks_mut(inter)).enumerate() {
                            sets.push(HostRows { dtype: TensorDtype::Q4TiledP, bytes: &gs_[(k + j) % n], rows: inter, x: 0, out: gc });
                            sets.push(HostRows { dtype: TensorDtype::Q4TiledP, bytes: &us[(k + j) % n], rows: inter, x: 0, out: uc });
                        }
                        tiledp_rows_host_many(&mut sets, &[&x], dim, Some(&pool), exact);
                        let xs: Vec<&[f32]> = (0..per).map(|_| &a[..]).collect();
                        let mut sets: Vec<HostRows<'_>> = dn.chunks_mut(dim).enumerate().map(|(j, o)| HostRows { dtype: TensorDtype::Q4TiledP, bytes: &ds[(k + j) % n], rows: dim, x: j, out: o }).collect();
                        tiledp_rows_host_many(&mut sets, &xs, inter, Some(&pool), exact);
                    }
                    let s = t.elapsed().as_secs_f64() / n as f64;
                    eprintln!(
                        "host expert ({}, {per} a dispatch, {threads} threads, round {round}): {:.3} ms, {:.1} GB/s",
                        if exact { "float" } else { "int8" },
                        s * 1e3,
                        bytes / s / 1e9
                    );
                }
            }
        }
    }

    fn synth_q2tp(rows: usize, cols: usize) -> Vec<u8> {
        use cortiq_core::quant::{f32_to_f16, q2tp_sections, q4tp_code_stride, q4tp_put_code, Q2TP_CHUNK};
        let gpr = cols / GROUP_SIZE;
        let stride = q4tp_code_stride(gpr);
        let (params_off, codes_off, _) = q2tp_sections(rows, cols);
        let mut b = vec![0u8; codes_off + rows * stride];
        for (i, v) in b[..params_off].iter_mut().enumerate() {
            *v = ((i / Q2TP_CHUNK * 31 + i % Q2TP_CHUNK * 13) % 251) as u8;
        }
        for r in 0..rows {
            let lo = -6.0 - 0.03 * (r % 17) as f32;
            let step = 0.01 + 0.004 * (r % 11) as f32;
            let p = params_off + r * 4;
            b[p..p + 2].copy_from_slice(&f32_to_f16(lo).to_le_bytes());
            b[p + 2..p + 4].copy_from_slice(&f32_to_f16(step).to_le_bytes());
            let crow = &mut b[codes_off + r * stride..codes_off + (r + 1) * stride];
            for g in 0..gpr {
                q4tp_put_code(crow, g, (r * 5 + g * 3) % 32);
            }
        }
        b
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4tp_scale_blocks_match_individual_rows_with_every_tail() {
        if !avx2_enabled() {
            return;
        }
        let rows = [3, 1, 0, 2];
        for gpr in 1..=24 {
            let cols = gpr * GROUP_SIZE;
            let bytes = synth_q4tp(rows.len(), cols);
            let v = Q4tpView::new(&bytes, rows.len(), cols);
            let mut got = vec![f32::NAN; rows.len() * gpr];
            // SAFETY: AVX2 checked, four valid rows and one output per group.
            unsafe { q4tp_scales_lanes(&[&v; 4], &rows, gpr, &mut got) };
            for (r, scales) in rows.into_iter().zip(got.chunks_exact(gpr)) {
                let mut want = vec![0.0; gpr];
                v.scales_into(r, gpr, &mut want);
                assert!(scales.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "gpr={gpr} row={r}");
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4tp_eight_scales_match_two_four_row_ladders() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c")) {
            return;
        }
        // The last load ends on the last byte of the last row, with a
        // nonzero start and an unaligned destination. Include all 32 codes.
        let ids = [1, 2, 3, 4, 5, 6, 7, 8];
        for gpr in [8, 32, 48, 136, 176, 224] {
            let cols = gpr * GROUP_SIZE;
            let bytes = synth_q4tp(9, cols);
            let v = Q4tpView::new(&bytes, 9, cols);
            let mut expected = vec![0.0; 8 * gpr];
            let mut actual = vec![f32::NAN; 8 * gpr + 2];
            // SAFETY: CPU features checked; rows 1..9 and both outputs are complete.
            unsafe {
                q4tp_scales_lanes(&[&v; 8], &ids, gpr, &mut expected);
                q4tp_scales_eight(&v, 1, gpr, &mut actual[1..=8 * gpr]);
            }
            assert!(actual[0].is_nan() && actual[8 * gpr + 1].is_nan());
            for (i, (&got, want)) in actual[1..].iter().zip(expected).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "gpr={gpr} at {i}");
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4tp_packed_inputs_are_bitwise_scalar() {
        let mut packed = Vec::new();
        for cols in [0, 256, 1536, 5120, 7168, 256] {
            // Offset by one float to exercise unaligned source loads. Grow
            // and shrink the same scratch as experts of different widths do.
            let mut src: Vec<_> = (0..=cols).map(|i| ((i * 7919 % 10009) as f32 - 5004.0) / 127.0).collect();
            let x = &mut src[1..];
            if !x.is_empty() {
                x[..6].copy_from_slice(&[0.0, -0.0, f32::from_bits(1), f32::MIN_POSITIVE, f32::MAX, f32::NEG_INFINITY]);
            }
            for fma in [false, true] {
                let mut expected = vec![0.0; cols];
                q4tp_pack_scalar(x, &mut expected, fma);
                q4tp_float_groups_input_into(x, &mut packed, fma);
                assert_eq!(packed.len(), cols);
                for (i, (a, b)) in packed.iter().zip(expected).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "cols={cols} fma={fma} at={i}");
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4tp_float_ordered_multi_is_bitwise_scalar() {
        if !avx2_enabled() {
            return;
        }
        let rows = 9;
        for cols in [256, 2304, 5120] {
            let gpr = cols / GROUP_SIZE;
            let mut bytes = synth_q4tp(rows, cols);
            bytes[..Q4TP_NIB].fill(0x99); // +1 for all weights of group 0
            let v = Q4tpView::new(&bytes, rows, cols);
            let mut sc = vec![0.0; gpr];
            for b in [2, 3, 4, 5, 6, 9, 11] {
                let mut xs: Vec<f32> = (0..b * cols)
                    .map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 400.0)
                    .collect();
                // Pairwise accumulation gives 1 before scaling; separate
                // even/odd accumulators would give 2.
                xs[..cols].fill(0.0);
                xs[..4].copy_from_slice(&[16777216.0, 1.0, -16777216.0, 1.0]);
                let packed = q4tp_float_groups_input(&xs, false);
                let xps: Vec<&[f32]> = packed.chunks_exact(cols).collect();
                let mut got = vec![f32::NAN; b * rows + 1];
                let dst = SendMut(got.as_mut_ptr());
                // SAFETY: AVX2 + FMA checked above. Complete groups and
                // disjoint ranges with a short tail and a nonzero start.
                unsafe {
                    q4tp_host_float_multi_dispatch::<0>(&v, 0, 3, &xps, cols, rows, dst);
                    q4tp_host_float_multi_dispatch::<0>(&v, 3, rows, &xps, cols, rows, dst);
                }
                assert!(got[b * rows].is_nan());
                for r in 0..rows {
                    v.scales_into(r, gpr, &mut sc);
                    for (bi, x) in xs.chunks_exact(cols).enumerate() {
                        let want = q4tp_row_float_scalar(v.nib, r, gpr, x, &sc);
                        assert_eq!(got[bi * rows + r].to_bits(), want.to_bits(),
                            "cols={cols} b={b} token={bi} row={r}");
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4tp_host_tiles_match_serial_across_expert_boundaries() {
        if !q4tp_host_fma_enabled(256) {
            return;
        }
        // Enough rows to actually dispatch to the pool. Neither expert
        // ends on a tile boundary; two inputs share the second expert.
        let a = synth_q4tp(513, 256);
        let b = synth_q4tp(577, 512);
        let x: Vec<_> = (0..1280).map(|i| ((i * 13 % 103) as f32 - 51.0) / 91.0).collect();
        let xs = [&x[..256], &x[256..768], &x[768..]];
        let pool = Pool::new(3);
        let run = |pool: Option<&Pool>| {
            let mut out = vec![f32::NAN; 513 + 2 * 577];
            let (ya, yb) = out.split_at_mut(513);
            let mut sets = [
                HostBatch { dtype: TensorDtype::Q4TiledP, bytes: &a, rows: 513, x_offs: &[0], out: ya },
                HostBatch { dtype: TensorDtype::Q4TiledP, bytes: &b, rows: 577, x_offs: &[2, 1], out: yb },
            ];
            let then = |r: &mut [f32]| r.iter_mut().for_each(|v| *v += 1.0);
            float_activations_scope(|| {
                assert!(tiledp_matmat_host_own_then(&mut sets, &xs, pool, true, Some(&then)));
            });
            out
        };
        let serial = run(None);
        assert!(serial.iter().all(|v| v.is_finite()));
        let parallel = run(Some(&pool));
        assert!(serial.iter().zip(parallel).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4tp_float_fma_matches_scalar() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        let (rows, cols) = (17usize, 512usize);
        let bytes = synth_q4tp(rows, cols);
        let v = Q4tpView::new(&bytes, rows, cols);
        let gpr = cols / GROUP_SIZE;
        let mut sc = vec![0.0f32; gpr];
        let levels: &[u8] = if std::is_x86_feature_detected!("avx512f") { &[1, 2] } else { &[1] };
        // Include the single-input fast path at a nonzero output offset (6+1).
        for (b, &level) in (1usize..=12).flat_map(|b| levels.iter().map(move |l| (b, l))) {
            let xs: Vec<f32> = (0..b * cols).map(|i| (((i * 7919 + 31) % 1009) as f32 - 504.0) / 400.0).collect();
            let packed: Vec<Vec<f32>> = xs.chunks_exact(cols).map(|x| q4tp_float_groups_input(x, level == 1)).collect();
            let xps: Vec<&[f32]> = packed.iter().map(Vec::as_slice).collect();
            let mut got = vec![0.0f32; b * rows];
            unsafe { q4tp_host_float_rows(level, &v, 0, rows, &xps, cols, rows, SendMut(got.as_mut_ptr())) };
            let mut expected = vec![0.0f32; b * rows];
            for (bi, x) in xs.chunks_exact(cols).enumerate() {
                for r in 0..rows {
                    v.scales_into(r, gpr, &mut sc);
                    expected[bi * rows + r] = q4tp_row_float_scalar(v.nib, r, gpr, x, &sc);
                }
            }
            let (num, den) = expected.iter().zip(&got).fold((0f64, 0f64), |(n, d), (p, q)| (n + ((p - q) as f64).powi(2), d + (*p as f64).powi(2)));
            let rms = (num / den.max(1e-30)).sqrt();
            assert!(rms < 1e-5, "FMA multi-row b={b} rms={rms:.2e}");
            // and to the bit the plain order: even and odd weights of a group
            // fused into a sum each, then the groups' scaled sums one by one
            for (bi, x) in xs.chunks_exact(cols).enumerate() {
                for r in 0..rows {
                    v.scales_into(r, gpr, &mut sc);
                    let mut acc = 0.0f32;
                    for g in 0..gpr {
                        let mut two = [0.0f32; 2];
                        for k in 0..GROUP_SIZE {
                            let byte = v.nib[(r * gpr + g) * Q4TP_NIB + k / 2];
                            let w = ((byte >> (4 * (k % 2))) & 15) as f32 - 8.0;
                            two[k % 2] = w.mul_add(x[g * GROUP_SIZE + k], two[k % 2]);
                        }
                        acc += (two[0] + two[1]) * sc[g];
                    }
                    assert_eq!(got[bi * rows + r].to_bits(), acc.to_bits(), "level {level} b={b} token={bi} row={r}");
                }
            }
        }
        let mut out_a = vec![0.0f32; 5 * rows];
        let mut out_b = vec![0.0f32; 3 * rows];
        let xs_5: Vec<f32> = (0..5 * cols).map(|i| ((i * 6151 % 1013) as f32 - 506.0) / 450.0).collect();
        let x_refs: Vec<&[f32]> = xs_5.chunks_exact(cols).collect();
        let mut single_a = vec![0.0f32; 5 * rows];
        float_activations_scope(|| {
            assert!(tiledp_matmat_host(TensorDtype::Q4TiledP, &bytes, &xs_5, 5, rows, cols, &mut single_a, None));
            let mut batches = vec![
                HostBatch { dtype: TensorDtype::Q4TiledP, bytes: &bytes, rows, x_offs: &[0, 1, 2, 3, 4], out: &mut out_a },
                HostBatch { dtype: TensorDtype::Q4TiledP, bytes: &bytes, rows, x_offs: &[1, 3, 4], out: &mut out_b },
            ];
            assert!(tiledp_matmat_host_many(&mut batches, &x_refs, cols, None, true));
        });
        // `then` sees every output once, whichever thread has the rows
        let pool = Pool::new(3);
        let then = |r: &mut [f32]| r.iter_mut().for_each(|v| *v = v.max(0.0) + 1.0);
        let (mut then_a, mut then_b) = (vec![0.0f32; 5 * rows], vec![0.0f32; 3 * rows]);
        float_activations_scope(|| {
            let mut batches = vec![
                HostBatch { dtype: TensorDtype::Q4TiledP, bytes: &bytes, rows, x_offs: &[0, 1, 2, 3, 4], out: &mut then_a },
                HostBatch { dtype: TensorDtype::Q4TiledP, bytes: &bytes, rows, x_offs: &[1, 3, 4], out: &mut then_b },
            ];
            assert!(tiledp_matmat_host_many_then(&mut batches, &x_refs, cols, Some(&pool), true, Some(&then)));
        });
        for (with, plain) in [(&then_a, &out_a), (&then_b, &out_b)] {
            assert!(with.iter().zip(plain).all(|(w, p)| w.to_bits() == (p.max(0.0) + 1.0).to_bits()));
        }
        let (num, den) = single_a.iter().zip(&out_a).fold((0f64, 0f64), |(n, d), (p, q)| (n + ((p - q) as f64).powi(2), d + (*p as f64).powi(2)));
        assert!((num / den.max(1e-30)).sqrt() < 1e-6);
        for (k, &xi) in [1usize, 3, 4].iter().enumerate() {
            assert_eq!(&out_b[k * rows..(k + 1) * rows], &out_a[xi * rows..(xi + 1) * rows]);
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4tp_float_avx2_is_bitwise_scalar() {
        if !avx2_enabled() {
            return;
        }
        for cols in [32, 64, 96, 256, 2048, 2304, 4096, 5120] {
            let rows = 9;
            let bytes = synth_q4tp(rows, cols);
            let v = Q4tpView::new(&bytes, rows, cols);
            let gpr = cols / GROUP_SIZE;
            let mut sc = vec![0.0; gpr];
            for seed in 1..=5 {
                let xs: Vec<f32> = (0..cols)
                    .map(|i| (((i * 104729 + seed * 8191) % 100003) as f32 - 50001.0) / 7919.0)
                    .collect();
                let mut groups = vec![f32::NAN; rows];
                if gpr % 8 == 0 {
                    let xp = q4tp_float_groups_input(&xs, false);
                    let dst = SendMut(groups.as_mut_ptr());
                    // SAFETY: checked AVX2, complete groups and disjoint
                    // ranges with a non-zero start and short final chunks.
                    unsafe {
                        q4tp_host_float_groups(&v, 0, 3, &xp, cols, rows, dst);
                        assert!(groups[3].is_nan());
                        q4tp_host_float_groups(&v, 3, rows, &xp, cols, rows, dst);
                    }
                }
                for r in 0..rows {
                    v.scales_into(r, gpr, &mut sc);
                    let scalar = q4tp_row_float_scalar(v.nib, r, gpr, &xs, &sc);
                    let vector = unsafe { q4tp_row_float_avx2(v.nib, r, gpr, &xs, &sc) };
                    if gpr % 8 == 0 {
                        assert_eq!(
                            scalar.to_bits(),
                            groups[r].to_bits(),
                            "eight groups: cols={cols} row={r} seed={seed}"
                        );
                    }
                    assert_eq!(
                        scalar.to_bits(),
                        vector.to_bits(),
                        "cols={cols} row={r} seed={seed}"
                    );
                }
            }
        }
    }

    #[test]
    fn multi_token_moe_rows_float_equal_single_token_decode() {
        float_activations_scope(multi_token_moe_rows_equal_single_token_decode);
    }

    #[test]
    fn full_gpu_q8_scope_is_nested_and_thread_local() {
        assert!(!FULL_GPU_Q8.get());
        let before = gpu_split_frac();
        {
            let _guard = enter_full_gpu_q8_scope();
            assert_eq!(gpu_split_frac(), 1.0);
            {
                let _nested = enter_full_gpu_q8_scope();
            }
            assert_eq!(gpu_split_frac(), 1.0);
            std::thread::spawn(|| assert!(!FULL_GPU_Q8.get())).join().unwrap();
        }
        assert!(!FULL_GPU_Q8.get());
        assert_eq!(gpu_split_frac(), before);
    }

    #[test]
    fn float_activation_scope_is_nested_thread_local_and_unwind_safe() {
        assert!(!FLOAT_ACTIVATIONS.get());
        let before = a8w8_enabled();
        float_activations_scope(|| {
            assert!(!a8w8_enabled());
            float_activations_scope(|| assert!(!a8w8_enabled()));
            assert!(FLOAT_ACTIVATIONS.get());
            std::thread::spawn(|| assert!(!FLOAT_ACTIVATIONS.get()))
                .join()
                .unwrap();
        });
        assert!(!FLOAT_ACTIVATIONS.get());
        assert_eq!(a8w8_enabled(), before);
        let _ = std::panic::catch_unwind(|| float_activations_scope(|| panic!("test unwind")));
        assert!(!FLOAT_ACTIVATIONS.get());
    }

    /// Batched q4/vbit matmat must equal per-position matvec calls
    /// exactly (the fallback it replaced) — same kernels, same order.
    #[test]
    fn batched_matmat_equals_per_position_matvec() {
        let (rows, cols, b) = (8, 64, 5);
        // q4 blob.
        let groups = rows * cols / GROUP_SIZE;
        let mut q4 = Vec::new();
        for i in 0..groups * 16 {
            q4.push((((i * 7 + 3) % 256) & 0xFF) as u8);
        }
        for g in 0..groups {
            q4.extend_from_slice(
                &cortiq_core::quant::f32_to_f16(0.01 + 0.003 * g as f32).to_le_bytes(),
            );
        }
        // vbit blob (mixed widths incl. 8).
        let ng = cols / GROUP_SIZE;
        let bits: Vec<u8> = vec![3, 4, 5, 6, 8, 4, 5, 3];
        let mut vb = bits.clone();
        for g in 0..rows * ng {
            vb.extend_from_slice(
                &cortiq_core::quant::f32_to_f16(0.02 + 0.001 * g as f32).to_le_bytes(),
            );
        }
        for r in 0..rows {
            let bw = bits[r] as usize;
            let (mut acc, mut nb) = (0u64, 0usize);
            let mut rowbytes = Vec::new();
            for i in 0..cols {
                let v = ((i * 7 + r * 13) % (1 << bw)) as u64;
                acc = (acc << bw) | v;
                nb += bw;
                while nb >= 8 {
                    nb -= 8;
                    rowbytes.push(((acc >> nb) & 0xFF) as u8);
                }
            }
            if nb > 0 {
                rowbytes.push(((acc << (8 - nb)) & 0xFF) as u8);
            }
            vb.extend_from_slice(&rowbytes);
        }
        let offsets = vbit_row_offsets(&vb, rows, cols);

        let xs: Vec<f32> = (0..b * cols).map(|i| (i as f32 * 0.13).sin()).collect();

        // q4: batch vs singles.
        let mut got = vec![0f32; b * rows];
        q4matmat(&q4, &xs, b, rows, cols, &mut got, None);
        for bi in 0..b {
            let mut expect = vec![0f32; rows];
            q4matvec(
                &q4,
                &xs[bi * cols..(bi + 1) * cols],
                rows,
                cols,
                &mut expect,
                None,
            );
            assert_eq!(
                &got[bi * rows..(bi + 1) * rows],
                &expect[..],
                "q4 batch pos {bi}"
            );
        }

        // vbit: batch vs singles.
        let mut got = vec![0f32; b * rows];
        vbitmatmat(&vb, &offsets, &xs, b, rows, cols, &mut got, None);
        for bi in 0..b {
            let mut expect = vec![0f32; rows];
            vbitmatvec(
                &vb,
                &offsets,
                &xs[bi * cols..(bi + 1) * cols],
                rows,
                cols,
                &mut expect,
                None,
            );
            assert_eq!(
                &got[bi * rows..(bi + 1) * rows],
                &expect[..],
                "vbit batch pos {bi}"
            );
        }
    }

    /// q4_tiled kernels must produce BIT-identical outputs to the q4
    /// split kernels on the same values (same ints, same order — only
    /// the byte placement differs).
    #[test]
    fn q4_tiled_matches_q4_block_bitexact() {
        let (rows, cols, b) = (8usize, 128usize, 3usize);
        let groups = rows * cols / GROUP_SIZE;
        let mut split = Vec::with_capacity(groups * 18);
        for i in 0..groups * 16 {
            split.push((((i * 7 + 3) % 256) & 0xFF) as u8);
        }
        for g in 0..groups {
            split.extend_from_slice(
                &cortiq_core::quant::f32_to_f16(0.01 + 0.003 * g as f32).to_le_bytes(),
            );
        }
        // Re-tile: [scale][nibbles] per group.
        let (packed, scales) = split.split_at(groups * 16);
        let mut tiled = Vec::with_capacity(groups * Q4_TILE);
        for g in 0..groups {
            tiled.extend_from_slice(&scales[g * 2..g * 2 + 2]);
            tiled.extend_from_slice(&packed[g * 16..(g + 1) * 16]);
        }

        let mut x1: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.17).sin()).collect();
        x1[9] = 250.0; // exercise the outlier path
        let x2: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.23).cos()).collect();

        let (mut a, mut t) = (vec![0f32; rows], vec![0f32; rows]);
        q4matvec(&split, &x1, rows, cols, &mut a, None);
        q4t_matvec(&tiled, &x1, rows, cols, &mut t, None);
        assert_eq!(a, t, "q4t matvec must match q4 bit-for-bit");

        let (mut a1, mut a2) = (vec![0f32; rows], vec![0f32; rows]);
        let (mut t1, mut t2) = (vec![0f32; rows], vec![0f32; rows]);
        q4matvec2(&split, &x1, &x2, rows, cols, &mut a1, &mut a2, None);
        q4t_matvec2(&tiled, &x1, &x2, rows, cols, &mut t1, &mut t2, None);
        assert_eq!(a1, t1);
        assert_eq!(a2, t2);

        let xs: Vec<f32> = (0..b * cols).map(|i| (i as f32 * 0.13).sin()).collect();
        let (mut am, mut tm) = (vec![0f32; b * rows], vec![0f32; b * rows]);
        q4matmat(&split, &xs, b, rows, cols, &mut am, None);
        q4t_matmat(&tiled, &xs, b, rows, cols, &mut tm, None);
        assert_eq!(am, tm, "q4t matmat must match q4 bit-for-bit");
    }

    /// q4 SDOT outlier correction: a single huge activation channel
    /// (>8·rms → outlier, zeroed in xq) must still contribute its EXACT
    /// term. On-grid bulk (±1/0 → xq dequantizes exactly) isolates the
    /// correction from A8W8 noise. cols must exceed 64: at n=64 the
    /// 8·rms threshold equals sqrt(v²+rest) ≥ v, so a single outlier
    /// can never qualify (8² = n).
    #[test]
    fn q4matvec_sdot_outlier_exact() {
        let (rows, cols) = (4, 128);
        let groups = rows * cols / GROUP_SIZE;
        let mut bytes = Vec::with_capacity(groups * 16 + groups * 2);
        for i in 0..groups * 16 {
            bytes.push(((i * 11 + 5) % 256) as u8);
        }
        for g in 0..groups {
            let s = 0.02 + 0.002 * g as f32;
            bytes.extend_from_slice(&cortiq_core::quant::f32_to_f16(s).to_le_bytes());
        }
        let mut x: Vec<f32> = (0..cols)
            .map(|i| match i % 3 {
                0 => 1.0,
                1 => -1.0,
                _ => 0.0,
            })
            .collect();
        x[17] = 300.0; // ≫ 8·rms → outlier channel

        let mut reference = vec![0.0f32; rows * cols];
        cortiq_core::quant::dequant_q4_block(&bytes, &mut reference);
        let mut expect = vec![0.0f32; rows];
        for r in 0..rows {
            expect[r] = reference[r * cols..(r + 1) * cols]
                .iter()
                .zip(&x)
                .map(|(w, xv)| w * xv)
                .sum();
        }
        let mut got = vec![0.0f32; rows];
        q4matvec(&bytes, &x, rows, cols, &mut got, None);
        let scale = expect.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
        for r in 0..rows {
            assert!(
                (got[r] - expect[r]).abs() < 2e-3 * scale,
                "row {r}: {} vs {} (outlier term must be exact)",
                got[r],
                expect[r]
            );
        }
    }

    /// The fused q1t matvec must equal the reference (dequant_q1t → dot),
    /// including the ternary zero level and the binary-searched outlier
    /// overlay. Guards the mmap kernel that makes a 12B q1t runnable.
    #[test]
    fn q1t_matvec_matches_reference() {
        use cortiq_core::quant::{dequant_q1t, f32_to_f16};
        let (rows, cols) = (3usize, 64usize); // gpr = 2
        let gpr = cols / GROUP_SIZE;
        let scales = [0.5f32, 0.3, 0.7, 0.2, 0.6, 0.15];
        // Overlay (must be sorted by flat index): a few spikes across rows.
        let outliers: [(u32, f32); 3] = [(5, 9.0), (70, -4.5), (150, 3.25)];
        let is_out = |flat: usize| outliers.iter().any(|&(i, _)| i as usize == flat);
        let mut bytes = Vec::new();
        for r in 0..rows {
            for g in 0..gpr {
                bytes.extend_from_slice(&f32_to_f16(scales[r * gpr + g]).to_le_bytes());
                let mut c = [0u8; 7];
                for k in 0..GROUP_SIZE {
                    // Encoder invariant: code 0 at outlier positions.
                    let code = if is_out(r * cols + g * GROUP_SIZE + k) {
                        0
                    } else {
                        ((k + r * 3 + g) % 3) as u8 // 0,1,2
                    };
                    cortiq_core::quant::q1t_pack(&mut c, k, code);
                }
                bytes.extend_from_slice(&c);
            }
        }
        // Per-row overlay: [u32 row_ptr[rows+1]] then [(u16 col, f16 val)] by
        // row (outliers are sorted by flat index → already grouped by row).
        let mut row_ptr = vec![0u32; rows + 1];
        for &(idx, _) in &outliers {
            row_ptr[idx as usize / cols + 1] += 1;
        }
        for r in 0..rows {
            row_ptr[r + 1] += row_ptr[r];
        }
        for &p in &row_ptr {
            bytes.extend_from_slice(&p.to_le_bytes());
        }
        for &(idx, v) in &outliers {
            bytes.extend_from_slice(&((idx as usize % cols) as u16).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }

        let mut refw = vec![0f32; rows * cols];
        dequant_q1t(&bytes, rows, cols, &mut refw);
        // On-grid activations (±1, amax 1) so the int8 SDOT path reconstructs
        // x exactly and matches the f32 reference (same trick as the q1 test).
        let x: Vec<f32> = (0..cols)
            .map(|j| if j % 3 == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut expect = vec![0f32; rows];
        for r in 0..rows {
            let mut a = 0.0f32;
            for j in 0..cols {
                a += refw[r * cols + j] * x[j];
            }
            expect[r] = a;
        }
        let tol = |e: f32| 1e-3 * e.abs().max(1e-3);
        let mut got = vec![0f32; rows];
        q1t_matvec(&bytes, &x, rows, cols, &mut got, None);
        for r in 0..rows {
            assert!(
                (got[r] - expect[r]).abs() < tol(expect[r]),
                "row {r}: {} vs {}",
                got[r],
                expect[r]
            );
        }
        // matmat (b=2, f32 decode path) must agree too.
        let x2: Vec<f32> = x.iter().chain(x.iter()).copied().collect();
        let mut gm = vec![0f32; 2 * rows];
        q1t_matmat(&bytes, &x2, 2, rows, cols, &mut gm, None);
        for r in 0..rows {
            assert!((gm[r] - expect[r]).abs() < tol(expect[r]));
            assert!((gm[rows + r] - expect[r]).abs() < tol(expect[r]));
        }
        // Fused pair (q1t_matvec2) must equal two single matvecs
        // bit-for-bit: same unpack, same group order, same f32
        // accumulation per stream. Distinct x2 exercises both lanes.
        let xb: Vec<f32> = (0..cols)
            .map(|j| if j % 5 == 0 { -1.0 } else { 1.0 })
            .collect();
        let (mut s1, mut s2) = (vec![0f32; rows], vec![0f32; rows]);
        q1t_matvec(&bytes, &x, rows, cols, &mut s1, None);
        q1t_matvec(&bytes, &xb, rows, cols, &mut s2, None);
        let (mut p1, mut p2) = (vec![0f32; rows], vec![0f32; rows]);
        q1t_matvec2(&bytes, &x, &xb, rows, cols, &mut p1, &mut p2, None);
        assert_eq!(p1, s1, "q1t pair lane 1 ≠ single matvec");
        assert_eq!(p2, s2, "q1t pair lane 2 ≠ single matvec");
    }

    /// Pair == 2×matvec with an ODD group count (the kernel's tail
    /// group) and no overlay section.
    #[test]
    fn q1t_matvec2_odd_gpr_matches_singles() {
        use cortiq_core::quant::{Q1T_TILE, f32_to_f16, q1t_pack};
        let (rows, cols) = (5usize, 96usize); // gpr = 3 → paired + tail
        let gpr = cols / GROUP_SIZE;
        let mut bytes = Vec::with_capacity(rows * gpr * Q1T_TILE);
        for r in 0..rows {
            for g in 0..gpr {
                bytes.extend_from_slice(&f32_to_f16(0.1 + 0.05 * (r + g) as f32).to_le_bytes());
                let mut c = [0u8; 7];
                for k in 0..GROUP_SIZE {
                    q1t_pack(&mut c, k, ((k * 7 + r * 5 + g * 3) % 3) as u8);
                }
                bytes.extend_from_slice(&c);
            }
        }
        let x1: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.31).sin()).collect();
        let x2: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.17).cos()).collect();
        let (mut s1, mut s2) = (vec![0f32; rows], vec![0f32; rows]);
        q1t_matvec(&bytes, &x1, rows, cols, &mut s1, None);
        q1t_matvec(&bytes, &x2, rows, cols, &mut s2, None);
        let (mut p1, mut p2) = (vec![0f32; rows], vec![0f32; rows]);
        q1t_matvec2(&bytes, &x1, &x2, rows, cols, &mut p1, &mut p2, None);
        assert_eq!(p1, s1, "odd-gpr pair lane 1 ≠ single");
        assert_eq!(p2, s2, "odd-gpr pair lane 2 ≠ single");
    }

    // Speed A/B: fused pair (one unpack, two streams) vs two single
    // matvecs. Single-threaded, FFN-sized, min-of paired in-process.
    //   cargo test -p cortiq-engine --release q1t_matvec2_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn q1t_matvec2_speed() {
        use cortiq_core::quant::{Q1T_TILE, f32_to_f16, q1t_pack};
        use std::time::Instant;
        let (rows, cols) = (8192usize, 4096usize);
        let gpr = cols / GROUP_SIZE;
        let mut bytes = Vec::with_capacity(rows * gpr * Q1T_TILE);
        for r in 0..rows {
            for g in 0..gpr {
                let s = 0.1 + ((r + g) % 7) as f32 * 0.01;
                bytes.extend_from_slice(&f32_to_f16(s).to_le_bytes());
                let mut c = [0u8; 7];
                for k in 0..GROUP_SIZE {
                    q1t_pack(&mut c, k, ((k * 7 + r + g) % 3) as u8);
                }
                bytes.extend_from_slice(&c);
            }
        }
        let x1: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.31).sin()).collect();
        let x2: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.17).cos()).collect();
        let (mut s1, mut s2) = (vec![0f32; rows], vec![0f32; rows]);
        let (mut p1, mut p2) = (vec![0f32; rows], vec![0f32; rows]);
        // Warm both paths once.
        q1t_matvec(&bytes, &x1, rows, cols, &mut s1, None);
        q1t_matvec2(&bytes, &x1, &x2, rows, cols, &mut p1, &mut p2, None);
        let (mut t_pair, mut t_two) = (f64::MAX, f64::MAX);
        for _ in 0..8 {
            let t0 = Instant::now();
            q1t_matvec2(&bytes, &x1, &x2, rows, cols, &mut p1, &mut p2, None);
            t_pair = t_pair.min(t0.elapsed().as_secs_f64() * 1000.0);
            let t1 = Instant::now();
            q1t_matvec(&bytes, &x1, rows, cols, &mut s1, None);
            q1t_matvec(&bytes, &x2, rows, cols, &mut s2, None);
            t_two = t_two.min(t1.elapsed().as_secs_f64() * 1000.0);
        }
        assert_eq!(p1, s1);
        assert_eq!(p2, s2);
        println!("q1t pair {rows}x{cols}: fused {t_pair:.2} ms | two singles {t_two:.2} ms");
    }

    // Speed A/B: the base-3-division decode (what the packing commit left in
    // place) vs the fused sign-LUT matvec. Both single-threaded, same bytes.
    //   cargo test -p cortiq-engine q1t_matvec_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn q1t_matvec_speed() {
        use cortiq_core::quant::{Q1T_TILE, f32_to_f16, q1t_code, q1t_pack};
        use std::time::Instant;
        let (rows, cols) = (8192usize, 4096usize); // FFN-sized
        let gpr = cols / GROUP_SIZE;
        let mut bytes = Vec::with_capacity(rows * gpr * Q1T_TILE + 16);
        for r in 0..rows {
            for g in 0..gpr {
                let s = 0.1 + ((r + g) % 7) as f32 * 0.01;
                bytes.extend_from_slice(&f32_to_f16(s).to_le_bytes());
                let mut c = [0u8; 7];
                for k in 0..GROUP_SIZE {
                    q1t_pack(&mut c, k, ((k * 7 + r + g) % 3) as u8);
                }
                bytes.extend_from_slice(&c);
            }
        }
        let (n, stride) = (rows * cols, 40usize); // ~2.5% outliers, per-row overlay
        let mut row_ptr = vec![0u32; rows + 1];
        let mut idx = 0usize;
        while idx < n {
            row_ptr[idx / cols + 1] += 1;
            idx += stride;
        }
        for r in 0..rows {
            row_ptr[r + 1] += row_ptr[r];
        }
        for &p in &row_ptr {
            bytes.extend_from_slice(&p.to_le_bytes());
        }
        let mut idx = 0usize;
        while idx < n {
            bytes.extend_from_slice(&((idx % cols) as u16).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16((idx % 13) as f32 * 0.1 - 0.6).to_le_bytes());
            idx += stride;
        }
        // On-grid ±1 so the fast path's int8 SDOT is exact vs the f32 "slow"
        // reference (the A/B is a timing check; values must still agree).
        let x: Vec<f32> = (0..cols)
            .map(|j| if j % 3 == 0 { 1.0 } else { -1.0 })
            .collect();
        let (rp_off, ent_off, has_ov) = q1t_overlay(&bytes, rows * gpr * Q1T_TILE, rows);

        // "before": base-3 division decode into a buffer, then dot.
        let slow = |out: &mut [f32]| {
            let mut buf = vec![0f32; cols];
            for r in 0..rows {
                for g in 0..gpr {
                    let off = (r * gpr + g) * Q1T_TILE;
                    let s = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
                    let codes = &bytes[off + 2..off + Q1T_TILE];
                    for k in 0..GROUP_SIZE {
                        buf[g * GROUP_SIZE + k] = match q1t_code(codes, k) {
                            1 => s,
                            2 => -s,
                            _ => 0.0,
                        };
                    }
                }
                out[r] = q1t_row_outlier_correction(&bytes, r, rp_off, ent_off, has_ov, &x)
                    + (0..cols).map(|j| buf[j] * x[j]).sum::<f32>();
            }
        };
        let iters = 5;
        let mut a = vec![0f32; rows];
        slow(&mut a); // warm
        let t = Instant::now();
        for _ in 0..iters {
            slow(&mut a);
        }
        let slow_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let mut b = vec![0f32; rows];
        q1t_matvec(&bytes, &x, rows, cols, &mut b, None); // warm
        let t = Instant::now();
        for _ in 0..iters {
            q1t_matvec(&bytes, &x, rows, cols, &mut b, None);
        }
        let fast_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;

        for r in 0..rows {
            assert!((a[r] - b[r]).abs() < 1e-2, "mismatch row {r}");
        }
        println!(
            "q1t matvec {rows}x{cols} (1 thread): div-decode {slow_ms:.2} ms  fused-LUT {fast_ms:.2} ms  => {:.2}x",
            slow_ms / fast_ms
        );
    }
}

#[cfg(test)]
mod row_span_tests {
    use cortiq_core::TensorDtype;

    /// The three ranges `row_span_offsets` names are exactly what decoding a
    /// q4tp row reads: with every other byte of the tensor overwritten the
    /// row's nibbles and scales come back unchanged.
    #[test]
    fn q4tp_row_spans_cover_the_row() {
        let (rows, cols) = (37usize, 160usize);
        let gpr = cols / 32;
        let total = cortiq_core::quant::expected_nbytes(TensorDtype::Q4TiledP, &[rows, cols]).unwrap();
        let (params_off, _, _) = cortiq_core::quant::q4tp_sections(rows, cols);
        let mut bytes: Vec<u8> = (0..total).map(|i| (i * 61 % 251) as u8).collect();
        let lo = cortiq_core::quant::f32_to_f16(-4.0);
        let step = cortiq_core::quant::f32_to_f16(0.1);
        for r in 0..rows {
            let o = params_off + r * 4;
            bytes[o..o + 2].copy_from_slice(&lo.to_le_bytes());
            bytes[o + 2..o + 4].copy_from_slice(&step.to_le_bytes());
        }
        for r in [0usize, 1, 17, rows - 1] {
            let spans = super::row_span_offsets(TensorDtype::Q4TiledP, rows, cols, r).unwrap();
            assert_eq!(spans.iter().map(|s| s.1).sum::<usize>(), total / rows);
            let mut keep = vec![false; total];
            for &(o, n) in &spans {
                keep[o..o + n].fill(true);
            }
            let other: Vec<u8> =
                bytes.iter().zip(&keep).map(|(&b, &k)| if k { b } else { 0x5A }).collect();
            let (a, b) = (super::Q4tpView::new(&bytes, rows, cols), super::Q4tpView::new(&other, rows, cols));
            let (mut sa, mut sb) = (vec![0f32; gpr], vec![0f32; gpr]);
            a.scales_into(r, gpr, &mut sa);
            b.scales_into(r, gpr, &mut sb);
            assert_eq!(sa, sb, "row {r} scales");
            let nib = r * gpr * super::Q4TP_NIB..(r + 1) * gpr * super::Q4TP_NIB;
            assert_eq!(a.nib[nib.clone()], b.nib[nib], "row {r} nibbles");
        }
        assert!(super::row_span_offsets(TensorDtype::Q4TiledP, rows, cols, rows).is_none());
        assert!(super::row_span_offsets(TensorDtype::Q8_2f, rows, cols, rows).is_none());
        // q8_2f: a row's codes and its scale, the column field left out
        let q8 = super::row_span_offsets(TensorDtype::Q8_2f, rows, cols, 5).unwrap();
        assert_eq!(q8, [(5 * cols, cols), (rows * cols + 10, 2), (0, 0)]);
        let q8_total = cortiq_core::quant::expected_nbytes(TensorDtype::Q8_2f, &[rows, cols]).unwrap();
        assert_eq!(rows * (cols + 2) + 2 * cols, q8_total);
        let t = super::row_span_offsets(TensorDtype::Q4Tiled, rows, cols, 3).unwrap();
        assert_eq!(t[0], (3 * gpr * super::Q4_TILE, gpr * super::Q4_TILE));
    }
}

#[cfg(test)]
mod gemm_bench {
    /// `cargo test -p cortiq-engine --release q4tp_matmat_throughput -- --ignored --nocapture`
    /// Times the batched q4tp GEMM at the shapes the image DiT runs
    /// (b=296 tokens, 2304 -> 9216), on synthetic bytes: no model, no
    /// mmap, no thermal drift over minutes — a kernel change shows up
    /// here in seconds where a full render hides it in noise.
    ///
    /// On macOS add `CMF_ACCEL=0`: this shape is over the 500k-cell mark
    /// where the matmat hands off to Accelerate's dequant sgemm, and
    /// without the opt-out both rows below measure the AMX, not the
    /// kernel under test.
    #[test]
    #[ignore]
    fn q4tp_matmat_throughput() {
        let _alt = super::Q4TP_ALT_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // 296 is a prompt-encode batch; the image DiT runs 2085 at
        // 512x512, where the activation panel stops fitting L2 and the
        // loop's shape starts to matter more than its instructions.
        let b: usize = std::env::var("CMF_BENCH_B")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(296);
        let (rows, cols) = (9216usize, 2304usize);
        let (_, _, _) = (rows, cols, b);
        let total =
            cortiq_core::quant::expected_nbytes(cortiq_core::TensorDtype::Q4TiledP, &[rows, cols])
                .unwrap();
        // Random nibbles are fine, but the row params are f16 (lo, step)
        // of a geometric ladder: garbage there gives exp2 of a huge
        // exponent, the scales come back inf, and the whole bench times
        // NaN arithmetic instead of the kernel.
        let (params_off, codes_off, _) = cortiq_core::quant::q4tp_sections(rows, cols);
        let mut bytes: Vec<u8> = (0..total).map(|i| (i * 37 % 251) as u8).collect();
        let lo = cortiq_core::quant::f32_to_f16(-4.0);
        let step = cortiq_core::quant::f32_to_f16(0.1);
        for r in 0..rows {
            let o = params_off + r * 4;
            bytes[o..o + 2].copy_from_slice(&lo.to_le_bytes());
            bytes[o + 2..o + 4].copy_from_slice(&step.to_le_bytes());
        }
        let _ = codes_off;
        let xs: Vec<f32> = (0..b * cols)
            .map(|i| ((i % 97) as f32 - 48.0) / 48.0)
            .collect();
        let mut out = vec![0f32; b * rows];
        let pool = crate::pool::Pool::from_env();
        // A shared 48-core stand drifts ±25% run to run, which is wider
        // than any kernel change worth making. So: alternate the two
        // kernels inside one process and keep the BEST time for
        // each. Interleaving makes both see the same interference, and a
        // minimum is the one statistic another tenant cannot inflate.
        super::q4tp_matmat(&bytes, &xs, b, rows, cols, &mut out, pool.as_deref());
        let reps: usize = std::env::var("CMF_BENCH_REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        let mut best = [f64::MAX; 2];
        let mut sums = [0f32; 2];
        for _ in 0..reps {
            for (k, w) in [(0usize, 1u8), (1usize, 2u8)] {
                super::Q4TP_ALT.store(w, std::sync::atomic::Ordering::Relaxed);
                let t = std::time::Instant::now();
                super::q4tp_matmat(&bytes, &xs, b, rows, cols, &mut out, pool.as_deref());
                best[k] = best[k].min(t.elapsed().as_secs_f64());
                sums[k] = out.iter().take(64).sum::<f32>();
            }
        }
        let flops = 2.0 * b as f64 * rows as f64 * cols as f64;
        for (k, name) in ["previous", "tuned   "].iter().enumerate() {
            println!(
                "q4tp matmat {rows}x{cols} b={b} {name}: {:.1} ms  {:.1} GFLOP/s  (checksum {:.3})",
                best[k] * 1e3,
                flops / best[k] / 1e9,
                sums[k]
            );
        }
        assert!(
            (sums[0] - sums[1]).abs() < 1e-2,
            "the tuned kernel changed the result: {} vs {}",
            sums[0],
            sums[1]
        );
    }

    /// The blocked kernel must agree with the per-column path exactly —
    /// same weights, same activation split, only a different instruction
    /// mix. Shapes are chosen to hit the awkward cases: a column count
    /// that leaves an odd group (the 512-bit kernel does two at a time),
    /// and a batch that does not divide by four.
    #[test]
    fn q4tp_matmat_blocked_matches_scalar() {
        use std::sync::atomic::Ordering::Relaxed;
        let _alt = super::Q4TP_ALT_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // The last shape carries the image DiT's column count — 2304, so
        // 72 groups of accumulation, which is where a reordered sum can
        // actually drift — and runs through the thread pool, since the
        // blocked path splits rows across workers. Its row count stays
        // under 500k cells, and its work under 16M products, on purpose:
        // above that (`accel_pays`) macOS diverts the whole matmat to the
        // Accelerate/AMX dequant sgemm and neither kernel here would run.
        for &(rows, cols, b) in &[
            (64usize, 128usize, 7usize),
            (33, 96, 4),
            (16, 256, 9),
            (192, 2304, 33),
        ] {
            let total = cortiq_core::quant::expected_nbytes(
                cortiq_core::TensorDtype::Q4TiledP,
                &[rows, cols],
            )
            .unwrap();
            let (params_off, _, _) = cortiq_core::quant::q4tp_sections(rows, cols);
            let mut bytes: Vec<u8> = (0..total).map(|i| (i * 61 % 251) as u8).collect();
            let lo = cortiq_core::quant::f32_to_f16(-4.0);
            let step = cortiq_core::quant::f32_to_f16(0.1);
            for r in 0..rows {
                let o = params_off + r * 4;
                bytes[o..o + 2].copy_from_slice(&lo.to_le_bytes());
                bytes[o + 2..o + 4].copy_from_slice(&step.to_le_bytes());
            }
            let xs: Vec<f32> = (0..b * cols)
                .map(|i| ((i % 89) as f32 - 44.0) / 44.0)
                .collect();
            let mut got = vec![0f32; b * rows];
            let mut want = vec![0f32; b * rows];
            let gpr = cols / 32;
            let view = super::Q4tpView::new(&bytes, rows, cols);
            let pool = crate::pool::Pool::from_env();
            super::Q4TP_ALT.store(2, Relaxed);
            super::q4tp_matmat(&bytes, &xs, b, rows, cols, &mut got, pool.as_deref());
            super::Q4TP_ALT.store(1, Relaxed);
            super::q4tp_matmat(&bytes, &xs, b, rows, cols, &mut want, pool.as_deref());
            super::Q4TP_ALT.store(0, Relaxed);
            // Measured against the output's scale, not cell by cell: a
            // dot product of 2304 terms lands near zero wherever the row
            // and the activation nearly cancel, and there a per-cell
            // ratio reports 1e-3 for an absolute error of 5e-6 — f32's
            // own rounding, reordered. What must stay small is the error
            // relative to what the layer actually outputs.
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            let (mut worst, mut at) = (0f32, 0usize);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                if (g - w).abs() > worst {
                    worst = (g - w).abs();
                    at = i;
                }
            }
            assert!(
                worst <= 1e-4 * scale,
                "{rows}x{cols} b={b}: blocked and scalar disagree by {worst:.3e} \
                 (scale {scale:.3e}) at cell {at}: {} vs {}",
                got[at],
                want[at]
            );

            // "Same speed, no quality loss" is a claim about which answer
            // is RIGHT, not about which two agree. Both paths sum the same
            // 2304 products in different orders, so f64 decides: the
            // blocked kernel keeps sixteen partial sums and folds them at
            // the end, which is a shallower addition tree than the
            // per-column path's running scalar, and it must not be worse.
            let (mut e_blocked, mut e_scalar) = (0f64, 0f64);
            for bi in 0..b {
                let act = super::split_act(&xs[bi * cols..(bi + 1) * cols]);
                for r in 0..rows {
                    let mut sc = vec![0f32; gpr];
                    view.scales_into(r, gpr, &mut sc);
                    let mut exact = 0f64;
                    for j in 0..cols {
                        let (w, sq) = super::q4tp_outlier(view.nib, r, gpr, j, &sc);
                        exact += w as f64 * sq as f64 * act.xq[j] as f64;
                    }
                    exact *= act.sx as f64;
                    for &(j, xv) in &act.outliers {
                        let (w, sq) = super::q4tp_outlier(view.nib, r, gpr, j, &sc);
                        exact += w as f64 * sq as f64 * xv as f64;
                    }
                    let i = bi * rows + r;
                    e_blocked = e_blocked.max((got[i] as f64 - exact).abs());
                    e_scalar = e_scalar.max((want[i] as f64 - exact).abs());
                }
            }
            println!(
                "{rows}x{cols} b={b}: worst error vs f64 — blocked {e_blocked:.3e}, \
                 per-column {e_scalar:.3e}"
            );
            // An absolute bar, not a race between the two: at these
            // magnitudes both sit in f32's last bits, and on a small shape
            // whichever one happens to round the unluckiest cell "wins" by
            // a factor the next seed reverses.
            assert!(
                e_blocked <= 1e-5 * scale as f64 && e_scalar <= 1e-5 * scale as f64,
                "{rows}x{cols} b={b}: error against f64 too large — blocked \
                 {e_blocked:.3e}, per-column {e_scalar:.3e}, scale {scale:.3e}"
            );
        }
    }

    /// What the row-exact contract costs a speculative-verify panel on the
    /// host: the same batch through the fast arms, through the row-exact
    /// arms, and as one matvec per token (the other way to be exact).
    /// Arms alternate inside one process and keep their best time.
    /// `CMF_GPU=0 cargo test -p cortiq-engine --release q4tp_matmat_row_exact_cost -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn q4tp_matmat_row_exact_cost() {
        let _alt = super::Q4TP_ALT_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pool = crate::pool::Pool::from_env();
        let reps: usize = std::env::var("CMF_BENCH_REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(30);
        for &(rows, cols) in &[(2048usize, 4096usize), (4096, 2048), (4096, 4096)] {
            let total = cortiq_core::quant::expected_nbytes(
                cortiq_core::TensorDtype::Q4TiledP,
                &[rows, cols],
            )
            .unwrap();
            let (params_off, _, _) = cortiq_core::quant::q4tp_sections(rows, cols);
            let mut bytes: Vec<u8> = (0..total).map(|i| (i * 37 % 251) as u8).collect();
            let lo = cortiq_core::quant::f32_to_f16(-4.0);
            let step = cortiq_core::quant::f32_to_f16(0.1);
            for r in 0..rows {
                let o = params_off + r * 4;
                bytes[o..o + 2].copy_from_slice(&lo.to_le_bytes());
                bytes[o + 2..o + 4].copy_from_slice(&step.to_le_bytes());
            }
            for &b in &[2usize, 4, 5, 8] {
                let xs: Vec<f32> = (0..b * cols)
                    .map(|i| ((i % 97) as f32 - 48.0) / 48.0)
                    .collect();
                let mut out = vec![0f32; b * rows];
                let mut best = [f64::MAX; 3];
                for _ in 0..reps {
                    for (k, best_k) in best.iter_mut().enumerate() {
                        let t = std::time::Instant::now();
                        match k {
                            0 | 1 => super::q4tp_matmat_with(
                                &bytes,
                                &xs,
                                b,
                                rows,
                                cols,
                                &mut out,
                                pool.as_deref(),
                                k == 1,
                            ),
                            _ => {
                                for (bi, o) in out.chunks_mut(rows).enumerate() {
                                    super::q4tp_matvec(
                                        &bytes,
                                        &xs[bi * cols..(bi + 1) * cols],
                                        rows,
                                        cols,
                                        o,
                                        pool.as_deref(),
                                    );
                                }
                            }
                        }
                        *best_k = best_k.min(t.elapsed().as_secs_f64());
                    }
                }
                println!(
                    "q4tp {rows}x{cols} b={b}: fast {:.3} ms, row-exact {:.3} ms, \
                     {b} matvecs {:.3} ms",
                    best[0] * 1e3,
                    best[1] * 1e3,
                    best[2] * 1e3
                );
            }
        }
    }

    /// The q4t twin of the throughput bench, same shape and rules, so the
    /// two quantisations' batch kernels can be read against each other.
    /// `cargo test -p cortiq-engine --release q4t_matmat_throughput -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn q4t_matmat_throughput() {
        let (rows, cols, b) = (9216usize, 2304usize, 296usize);
        let total =
            cortiq_core::quant::expected_nbytes(cortiq_core::TensorDtype::Q4Tiled, &[rows, cols])
                .unwrap();
        // q4t carries a per-group f16 scale in the tile's first two bytes;
        // random bytes there decode to inf and the bench would time NaNs.
        let mut bytes: Vec<u8> = (0..total).map(|i| (i * 37 % 251) as u8).collect();
        let sc = cortiq_core::quant::f32_to_f16(0.02);
        for t in bytes.chunks_mut(super::Q4_TILE) {
            t[..2].copy_from_slice(&sc.to_le_bytes());
        }
        let xs: Vec<f32> = (0..b * cols)
            .map(|i| ((i % 97) as f32 - 48.0) / 48.0)
            .collect();
        let mut out = vec![0f32; b * rows];
        let pool = crate::pool::Pool::from_env();
        super::q4t_matmat(&bytes, &xs, b, rows, cols, &mut out, pool.as_deref());
        let reps: usize = std::env::var("CMF_BENCH_REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        let mut best = f64::MAX;
        for _ in 0..reps {
            let t = std::time::Instant::now();
            super::q4t_matmat(&bytes, &xs, b, rows, cols, &mut out, pool.as_deref());
            best = best.min(t.elapsed().as_secs_f64());
        }
        let flops = 2.0 * b as f64 * rows as f64 * cols as f64;
        println!(
            "q4t matmat {rows}x{cols} b={b}: {:.1} ms  {:.1} GFLOP/s  (checksum {:.3})",
            best * 1e3,
            flops / best / 1e9,
            out.iter().take(64).sum::<f32>()
        );
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod x86_gemm_tests {
    use super::x86_gemm_rm;

    /// The AVX2 two-row FMA q4tp batch kernel against the row-exact
    /// vertical cell (the matvec's bits): odd row counts (the last row
    /// takes the vertical cell), columns past a group of four, a wide
    /// row of 2560 columns (80 groups), outliers in the activations, and
    /// the pool. Measured against the output's scale, as the blocked
    /// kernel's test does.
    #[test]
    fn q4tp_fma_batch_matches_the_row_exact_cell() {
        if !super::q4tp_fma_x86() || !super::a8w8_enabled() {
            return;
        }
        let pool = crate::pool::Pool::from_env();
        for &(rows, cols, b) in &[(33usize, 96usize, 7usize), (64, 256, 13), (257, 2560, 37)] {
            let total = cortiq_core::quant::expected_nbytes(
                cortiq_core::TensorDtype::Q4TiledP,
                &[rows, cols],
            )
            .unwrap();
            let (params_off, _, _) = cortiq_core::quant::q4tp_sections(rows, cols);
            let mut bytes: Vec<u8> = (0..total).map(|i| (i * 61 % 251) as u8).collect();
            let lo = cortiq_core::quant::f32_to_f16(-4.0);
            let step = cortiq_core::quant::f32_to_f16(0.1);
            for r in 0..rows {
                let o = params_off + r * 4;
                bytes[o..o + 2].copy_from_slice(&lo.to_le_bytes());
                bytes[o + 2..o + 4].copy_from_slice(&step.to_le_bytes());
            }
            let mut xs: Vec<f32> = (0..b * cols)
                .map(|i| ((i * 37 % 89) as f32 - 44.0) / 44.0)
                .collect();
            for bi in (0..b).step_by(3) {
                xs[bi * cols + (bi * 7) % cols] = 40.0; // an outlier column
            }
            let mut got = vec![0f32; b * rows];
            let mut want = vec![0f32; b * rows];
            super::q4tp_matmat_with(&bytes, &xs, b, rows, cols, &mut got, pool.as_deref(), false);
            super::q4tp_matmat_with(&bytes, &xs, b, rows, cols, &mut want, pool.as_deref(), true);
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
            assert!(
                worst <= 1e-5 * scale,
                "{rows}x{cols} b={b}: FMA batch and row-exact cell disagree by {worst:.3e} (scale {scale:.3e})"
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn naive(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        b_rows_are_n: bool,
    ) -> Vec<f64> {
        let mut c = vec![0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0f64;
                for p in 0..k {
                    let bv = if b_rows_are_n { b[j * ldb + p] } else { b[p * ldb + j] };
                    acc += a[i * lda + p] as f64 * bv as f64;
                }
                c[i * n + j] = acc * alpha as f64;
            }
        }
        c
    }

    /// The AVX2 micro-GEMM against a double-precision triple loop: both
    /// B layouts, padded leading dimensions, shapes that exercise the
    /// 4×16 kernel, the row and column tails, and the k blocking (k >
    /// 256 resumes the accumulators from C).
    #[test]
    fn x86_gemm_matches_naive_on_odd_shapes() {
        for &(m, n, k) in &[
            (1usize, 1usize, 1usize),
            (4, 16, 256),
            (7, 37, 19),
            (9, 300, 257),
            (64, 1000, 256),
            (5, 256, 1001),
            (13, 129, 512),
            (8, 16, 0),
        ] {
            for &bt in &[false, true] {
                let (lda, ldb, ldc) = (k + 3, if bt { k + 2 } else { n + 5 }, n + 1);
                let a: Vec<f32> = (0..m * lda)
                    .map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0)
                    .collect();
                let brows = if bt { n } else { k.max(1) };
                let b: Vec<f32> = (0..brows * ldb)
                    .map(|i| ((i * 104_729) % 997) as f32 / 498.5 - 1.0)
                    .collect();
                let mut c = vec![f32::NAN; m * ldc];
                x86_gemm_rm(m, n, k, 0.37, &a, lda, &b, ldb, bt, &mut c, ldc);
                let r = naive(m, n, k, 0.37, &a, lda, &b, ldb, bt);
                for i in 0..m {
                    for j in 0..n {
                        let (x, y) = (c[i * ldc + j] as f64, r[i * n + j]);
                        assert!(
                            (x - y).abs() <= 1e-3 * (1.0 + y.abs()),
                            "m{m} n{n} k{k} bt{bt} [{i},{j}]: {x} vs {y}"
                        );
                    }
                    assert!(c[i * ldc + n].is_nan(), "m{m} n{n} k{k}: padding column written");
                }
            }
        }
    }
}


#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);
impl<T> SendConstPtr<T> { #[inline] fn ptr(self) -> *const T { self.0 } }
unsafe impl<T> Send for SendConstPtr<T> {}
unsafe impl<T> Sync for SendConstPtr<T> {}

pub(crate) fn f16_row_to_f32(raw: &[u8], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() % 16 == 0 && !FLOAT_ACTIVATIONS.get() {
            if is_x86_feature_detected!("avx512f") {
                unsafe { f16_row_to_f32_avx512(raw.as_ptr(), dst.as_mut_ptr(), dst.len()) };
                return;
            }
            if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx2") {
                unsafe { f16_row_to_f32_f16c(raw.as_ptr(), dst.as_mut_ptr(), dst.len()) };
                return;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if dst.len() % 8 == 0 && !FLOAT_ACTIVATIONS.get() && std::arch::is_aarch64_feature_detected!("fp16") {
            unsafe { f16_row_to_f32_neon(raw.as_ptr(), dst.as_mut_ptr(), dst.len()) };
            return;
        }
    }
    for (i, d) in dst.iter_mut().enumerate() {
        *d = f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn f16_row_to_f32_avx512(src: *const u8, dst: *mut f32, cols: usize) {
    use std::arch::x86_64::*;
    let mut j = 0;
    while j < cols {
        let h = _mm256_loadu_si256(src.add(j * 2) as *const __m256i);
        _mm512_storeu_ps(dst.add(j), _mm512_cvtph_ps(h));
        j += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f16_row_to_f32_f16c(src: *const u8, dst: *mut f32, cols: usize) {
    use std::arch::x86_64::*;
    let mut j = 0;
    while j < cols {
        let h = _mm_loadu_si128(src.add(j * 2) as *const __m128i);
        _mm256_storeu_ps(dst.add(j), _mm256_cvtph_ps(h));
        j += 8;
    }
}

#[inline]
pub(crate) fn f16_dot_f32(raw: &[u8], x: &[f32]) -> f32 {
    let cols = x.len();
    #[cfg(target_arch = "x86_64")]
    {
        if cols % 16 == 0 && !FLOAT_ACTIVATIONS.get() {
            if is_x86_feature_detected!("avx512f") {
                return unsafe { f16_dot_avx512(raw.as_ptr(), x.as_ptr(), cols) };
            }
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("f16c")
                && is_x86_feature_detected!("fma")
            {
                return unsafe { f16_dot_f16c(raw.as_ptr(), x.as_ptr(), cols) };
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cols % 8 == 0 && !FLOAT_ACTIVATIONS.get() && std::arch::is_aarch64_feature_detected!("fp16") {
            return unsafe { f16_dot_neon(raw.as_ptr(), x.as_ptr(), cols) };
        }
    }
    let mut s = 0.0f32;
    for j in 0..cols {
        s += f16_to_f32(u16::from_le_bytes([raw[2 * j], raw[2 * j + 1]])) * x[j];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn f16_dot_avx512(w: *const u8, x: *const f32, cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_ps();
    let mut j = 0;
    while j < cols {
        let h = _mm256_loadu_si256(w.add(j * 2) as *const __m256i);
        let xv = _mm512_loadu_ps(x.add(j));
        acc = _mm512_fmadd_ps(_mm512_cvtph_ps(h), xv, acc);
        j += 16;
    }
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn f16_dot_f16c(w: *const u8, x: *const f32, cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut j = 0;
    while j < cols {
        let h0 = _mm_loadu_si128(w.add(j * 2) as *const __m128i);
        let h1 = _mm_loadu_si128(w.add((j + 8) * 2) as *const __m128i);
        acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(h0), _mm256_loadu_ps(x.add(j)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(h1), _mm256_loadu_ps(x.add(j + 8)), acc1);
        j += 16;
    }
    let sum = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(sum);
    let lo = _mm256_castps256_ps128(sum);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    _mm_cvtss_f32(s)
}

/// `out[r]` is the product of row `r` of `raw` with `x`.
pub(crate) fn f16_rows_dot(raw: &[u8], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    assert_eq!(raw.len(), out.len() * cols * 2);
    let plain = cols == 0 || cols % 16 != 0 || FLOAT_ACTIVATIONS.get();
    #[cfg(target_arch = "x86_64")]
    if !plain && is_x86_feature_detected!("avx512f") {
        // SAFETY: the sizes were just checked, so was the feature.
        return unsafe { f16_matvec_4_avx512(raw.as_ptr(), x.as_ptr(), out.as_mut_ptr(), 0, out.len(), cols) };
    }
    #[cfg(target_arch = "x86_64")]
    if !plain && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma") {
        // SAFETY: as above.
        return unsafe { f16_matvec_4_f16c(raw.as_ptr(), x.as_ptr(), out.as_mut_ptr(), 0, out.len(), cols) };
    }
    #[cfg(target_arch = "aarch64")]
    if !plain && std::arch::is_aarch64_feature_detected!("fp16") {
        if crate::half_rows::on() {
            // SAFETY: as above.
            unsafe { f16_rows_dot_half(raw.as_ptr(), x, out) };
            if out.iter().all(|x| x.is_finite()) {
                return;
            }
        }
        // Keys in the thousands went past the largest f16: the sum in f32.
        // SAFETY: as above.
        return unsafe { f16_matvec_4_neon(raw.as_ptr(), x.as_ptr(), out.as_mut_ptr(), 0, out.len(), cols) };
    }
    let _ = plain;
    for (o, row) in out.iter_mut().zip(raw.chunks_exact(cols.max(1) * 2)) {
        *o = f16_dot_f32(row, x);
    }
}

/// `out` takes every row of `raw` times its weight. The sums stay in registers over the rows.
pub(crate) fn f16_rows_add(raw: &[u8], w: &[f32], out: &mut [f32]) {
    let cols = out.len();
    assert_eq!(raw.len(), w.len() * cols * 2);
    let plain = cols == 0 || cols % 16 != 0 || FLOAT_ACTIVATIONS.get();
    #[cfg(target_arch = "x86_64")]
    if !plain && is_x86_feature_detected!("avx512f") {
        let mut j = 0;
        while j < cols {
            let n = if cols - j >= 64 { 4 } else { 1 };
            // SAFETY: columns j..j + 16n lie within every row and `out`; the feature was just checked.
            unsafe {
                match n {
                    4 => f16_cols_add_avx512::<4>(raw.as_ptr(), w, out.as_mut_ptr(), j, cols),
                    _ => f16_cols_add_avx512::<1>(raw.as_ptr(), w, out.as_mut_ptr(), j, cols),
                }
            }
            j += 16 * n;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if !plain && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma") {
        let mut j = 0;
        while j < cols {
            let n = if cols - j >= 64 { 8 } else { 2 };
            // SAFETY: columns j..j + 8n lie within every row and `out`; the features were just checked.
            unsafe {
                match n {
                    8 => f16_cols_add_f16c::<8>(raw.as_ptr(), w, out.as_mut_ptr(), j, cols),
                    _ => f16_cols_add_f16c::<2>(raw.as_ptr(), w, out.as_mut_ptr(), j, cols),
                }
            }
            j += 8 * n;
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if !plain && crate::half_rows::on() {
        let mut j = 0;
        while j < cols {
            let n = if cols - j >= 64 { 8 } else { 2 };
            // SAFETY: columns j..j + 8n lie within every row and `out`; the feature was just checked.
            unsafe {
                match n {
                    8 => f16_cols_add_half::<8>(raw.as_ptr(), w, out.as_mut_ptr(), j, cols),
                    _ => f16_cols_add_half::<2>(raw.as_ptr(), w, out.as_mut_ptr(), j, cols),
                }
            }
            j += 8 * n;
        }
        return;
    }
    let _ = plain;
    for (&p, row) in w.iter().zip(raw.chunks_exact(cols.max(1) * 2)) {
        f16_axpy_f32(out, row, p);
    }
}

/// Columns `j..j + 16N` of `f16_rows_add`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn f16_cols_add_avx512<const N: usize>(raw: *const u8, w: &[f32], out: *mut f32, j: usize, cols: usize) {
    use std::arch::x86_64::*;
    let mut a = [_mm512_setzero_ps(); N];
    for (i, a) in a.iter_mut().enumerate() {
        *a = _mm512_loadu_ps(out.add(j + 16 * i));
    }
    for (r, &p) in w.iter().enumerate() {
        let (p, row) = (_mm512_set1_ps(p), raw.add((r * cols + j) * 2));
        for (i, a) in a.iter_mut().enumerate() {
            *a = _mm512_fmadd_ps(p, _mm512_cvtph_ps(_mm256_loadu_si256(row.add(32 * i) as *const __m256i)), *a);
        }
    }
    for (i, a) in a.iter().enumerate() {
        _mm512_storeu_ps(out.add(j + 16 * i), *a);
    }
}

/// Columns `j..j + 8N` of `f16_rows_add`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn f16_cols_add_f16c<const N: usize>(raw: *const u8, w: &[f32], out: *mut f32, j: usize, cols: usize) {
    use std::arch::x86_64::*;
    let mut a = [_mm256_setzero_ps(); N];
    for (i, a) in a.iter_mut().enumerate() {
        *a = _mm256_loadu_ps(out.add(j + 8 * i));
    }
    for (r, &p) in w.iter().enumerate() {
        let (p, row) = (_mm256_set1_ps(p), raw.add((r * cols + j) * 2));
        for (i, a) in a.iter_mut().enumerate() {
            *a = _mm256_fmadd_ps(p, _mm256_cvtph_ps(_mm_loadu_si128(row.add(16 * i) as *const __m128i)), *a);
        }
    }
    for (i, a) in a.iter().enumerate() {
        _mm256_storeu_ps(out.add(j + 8 * i), *a);
    }
}

/// Rows summed in half precision before the sum goes to f32.
#[cfg(target_arch = "aarch64")]
const HALF_ROWS: usize = 32;

/// [`f16_rows_dot`] in half precision itself: a Cortex-A78 widens eight values
/// in four cycles and multiplies them in half a one, so nine tenths of a row
/// went to widening. The query is brought to 1 first, which leaves a sum as
/// far from the top of f16 as the keys are; a lane adds `cols / 8` products
/// and meets the others in f32. Eight rows a pass.
///
/// # Safety
/// `cols % 8 == 0`, `raw` holds `out.len()` rows of them, the CPU has `fp16`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn f16_rows_dot_half(raw: *const u8, x: &[f32], out: &mut [f32]) {
    use core::arch::aarch64::*;
    use core::arch::asm;
    let cols = x.len();
    let top = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    if top == 0.0 {
        return out.fill(0.0);
    }
    HALF.with(|h| {
        let h = &mut *h.borrow_mut();
        h.resize(cols, 0);
        to_half(x, 1.0 / top, h);
        let z = vdupq_n_u16(0);
        for (eight, out) in out.chunks_mut(8).enumerate() {
            let n = out.len();
            // A short last pass reads its first row again in place of the missing ones.
            let row = |i: usize| raw.add((8 * eight + if i < n { i } else { 0 }) * cols * 2);
            let (p0, p1, p2, p3, p4, p5, p6, p7) = (row(0), row(1), row(2), row(3), row(4), row(5), row(6), row(7));
            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = (z, z, z, z, z, z, z, z);
            for j in (0..cols).step_by(8) {
                let at = |p: *const u8| vld1q_u16(p.add(2 * j).cast());
                asm!(
                    "fmla {a0:v}.8h, {w0:v}.8h, {x:v}.8h",
                    "fmla {a1:v}.8h, {w1:v}.8h, {x:v}.8h",
                    "fmla {a2:v}.8h, {w2:v}.8h, {x:v}.8h",
                    "fmla {a3:v}.8h, {w3:v}.8h, {x:v}.8h",
                    "fmla {a4:v}.8h, {w4:v}.8h, {x:v}.8h",
                    "fmla {a5:v}.8h, {w5:v}.8h, {x:v}.8h",
                    "fmla {a6:v}.8h, {w6:v}.8h, {x:v}.8h",
                    "fmla {a7:v}.8h, {w7:v}.8h, {x:v}.8h",
                    a0 = inout(vreg) a0, a1 = inout(vreg) a1, a2 = inout(vreg) a2, a3 = inout(vreg) a3,
                    a4 = inout(vreg) a4, a5 = inout(vreg) a5, a6 = inout(vreg) a6, a7 = inout(vreg) a7,
                    w0 = in(vreg) at(p0), w1 = in(vreg) at(p1), w2 = in(vreg) at(p2), w3 = in(vreg) at(p3),
                    w4 = in(vreg) at(p4), w5 = in(vreg) at(p5), w6 = in(vreg) at(p6), w7 = in(vreg) at(p7),
                    x = in(vreg) vld1q_u16(h.as_ptr().add(j)),
                    options(pure, nomem, nostack),
                );
            }
            // Two rows meet in f16 (four pairs of lanes each), the rest in f32.
            let pair = |a: uint16x8_t, b: uint16x8_t| -> float32x4_t {
                let (lo, hi): (float32x4_t, float32x4_t);
                asm!(
                    "faddp {s:v}.8h, {a:v}.8h, {b:v}.8h",
                    "fcvtl {lo:v}.4s, {s:v}.4h",
                    "fcvtl2 {hi:v}.4s, {s:v}.8h",
                    a = in(vreg) a, b = in(vreg) b, s = out(vreg) _, lo = out(vreg) lo, hi = lateout(vreg) hi,
                    options(pure, nomem, nostack),
                );
                vpaddq_f32(lo, hi)
            };
            let (b0, b1) = (vpaddq_f32(pair(a0, a1), pair(a2, a3)), vpaddq_f32(pair(a4, a5), pair(a6, a7)));
            let mut got = [0f32; 8];
            vst1q_f32(got.as_mut_ptr(), vmulq_n_f32(b0, top));
            vst1q_f32(got.as_mut_ptr().add(4), vmulq_n_f32(b1, top));
            out.copy_from_slice(&got[..n]);
        }
    });
}

#[cfg(target_arch = "aarch64")]
thread_local! {
    static HALF: std::cell::RefCell<Vec<u16>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `x · by` as f16, whole fours of values.
#[cfg(target_arch = "aarch64")]
fn to_half(x: &[f32], by: f32, out: &mut [u16]) {
    use core::arch::aarch64::*;
    assert!(x.len() % 4 == 0 && out.len() == x.len());
    for (x, out) in x.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
        // SAFETY: four f32 in, four u16 out; `fcvtn` to f16 is in every aarch64.
        unsafe {
            let y: uint16x4_t;
            core::arch::asm!("fcvtn {y:v}.4h, {x:v}.4s", x = in(vreg) vmulq_n_f32(vld1q_f32(x.as_ptr()), by),
                y = out(vreg) y, options(pure, nomem, nostack));
            vst1_u16(out.as_mut_ptr(), y);
        }
    }
}

/// Columns `j..j + 8N` of [`f16_rows_add`] in half precision: [`HALF_ROWS`]
/// rows at a time, their weights brought to a sum of 1, so the partial sum is
/// no larger than the rows and what it loses is a share of their own rounding.
///
/// # Safety
/// The columns lie in `out` and in every one of the `w.len()` rows of `raw`;
/// the CPU has `fp16`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn f16_cols_add_half<const N: usize>(raw: *const u8, w: &[f32], out: *mut f32, j: usize, cols: usize) {
    use core::arch::aarch64::*;
    use core::arch::asm;
    let mut p = [0u16; HALF_ROWS];
    for (block, w) in w.chunks(HALF_ROWS).enumerate() {
        let total: f32 = w.iter().map(|w| w.abs()).sum();
        if total == 0.0 {
            continue;
        }
        let mut full = [0f32; HALF_ROWS];
        full[..w.len()].copy_from_slice(w);
        to_half(&full, 1.0 / total, &mut p);
        let mut a = [vdupq_n_u16(0); N];
        for (r, p) in p[..w.len()].iter().enumerate() {
            let (p, row) = (vdupq_n_u16(*p), raw.add(((block * HALF_ROWS + r) * cols + j) * 2));
            for (i, a) in a.iter_mut().enumerate() {
                asm!(
                    "fmla {a:v}.8h, {v:v}.8h, {p:v}.8h",
                    a = inout(vreg) *a, v = in(vreg) vld1q_u16(row.add(16 * i).cast()), p = in(vreg) p,
                    options(pure, nomem, nostack),
                );
            }
        }
        for (i, a) in a.iter().enumerate() {
            let (lo, hi) = f16x8_to_f32x4x2((a as *const uint16x8_t).cast());
            let o = out.add(j + 8 * i);
            vst1q_f32(o, vfmaq_n_f32(vld1q_f32(o), lo, total));
            vst1q_f32(o.add(4), vfmaq_n_f32(vld1q_f32(o.add(4)), hi, total));
        }
    }
}

#[inline]
#[allow(unused_variables)]
pub(crate) fn f16_axpy_f32(out: &mut [f32], raw: &[u8], w: f32) {
    let cols = out.len();
    #[cfg(target_arch = "x86_64")]
    {
        if cols % 16 == 0 && !FLOAT_ACTIVATIONS.get() {
            if is_x86_feature_detected!("avx512f") {
                unsafe { f16_axpy_avx512(out.as_mut_ptr(), raw.as_ptr(), w, cols) };
                return;
            }
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("f16c")
                && is_x86_feature_detected!("fma")
            {
                unsafe { f16_axpy_f16c(out.as_mut_ptr(), raw.as_ptr(), w, cols) };
                return;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cols % 8 == 0 && !FLOAT_ACTIVATIONS.get() && std::arch::is_aarch64_feature_detected!("fp16") {
            unsafe { f16_axpy_neon(out.as_mut_ptr(), raw.as_ptr(), w, cols) };
            return;
        }
    }
    for (j, o) in out.iter_mut().enumerate() {
        *o += w * f16_to_f32(u16::from_le_bytes([raw[2 * j], raw[2 * j + 1]]));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn f16_axpy_avx512(out: *mut f32, raw: *const u8, w: f32, cols: usize) {
    use std::arch::x86_64::*;
    let wv = _mm512_set1_ps(w);
    let mut j = 0;
    while j < cols {
        let h = _mm256_loadu_si256(raw.add(j * 2) as *const __m256i);
        let ov = _mm512_loadu_ps(out.add(j));
        _mm512_storeu_ps(out.add(j), _mm512_fmadd_ps(wv, _mm512_cvtph_ps(h), ov));
        j += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn f16_axpy_f16c(out: *mut f32, raw: *const u8, w: f32, cols: usize) {
    use std::arch::x86_64::*;
    let wv = _mm256_set1_ps(w);
    let mut j = 0;
    while j < cols {
        let h = _mm_loadu_si128(raw.add(j * 2) as *const __m128i);
        let ov = _mm256_loadu_ps(out.add(j));
        _mm256_storeu_ps(out.add(j), _mm256_fmadd_ps(wv, _mm256_cvtph_ps(h), ov));
        j += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn f16_matvec_4_avx512(w: *const u8, x: *const f32, out: *mut f32, r0: usize, r1: usize, cols: usize) {
    use std::arch::x86_64::*;
    let stride = cols * 2;
    let mut r = r0;
    while r + 4 <= r1 {
        let p0 = w.add(r * stride);
        let p1 = p0.add(stride);
        let p2 = p1.add(stride);
        let p3 = p2.add(stride);
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
        );
        let mut j = 0;
        while j < cols {
            let xv = _mm512_loadu_ps(x.add(j));
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(p0.add(j * 2) as *const __m256i)), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(p1.add(j * 2) as *const __m256i)), xv, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(p2.add(j * 2) as *const __m256i)), xv, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(p3.add(j * 2) as *const __m256i)), xv, a3);
            j += 16;
        }
        *out.add(r) = _mm512_reduce_add_ps(a0);
        *out.add(r + 1) = _mm512_reduce_add_ps(a1);
        *out.add(r + 2) = _mm512_reduce_add_ps(a2);
        *out.add(r + 3) = _mm512_reduce_add_ps(a3);
        r += 4;
    }
    while r < r1 {
        *out.add(r) = f16_dot_avx512(w.add(r * stride), x, cols);
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn f16_matvec_4_f16c(w: *const u8, x: *const f32, out: *mut f32, r0: usize, r1: usize, cols: usize) {
    use std::arch::x86_64::*;
    let hsum256 = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    };
    let stride = cols * 2;
    let mut r = r0;
    while r + 4 <= r1 {
        let p0 = w.add(r * stride);
        let p1 = p0.add(stride);
        let p2 = p1.add(stride);
        let p3 = p2.add(stride);
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut j = 0;
        while j < cols {
            let xv = _mm256_loadu_ps(x.add(j));
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(p0.add(j * 2) as *const __m128i)), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(p1.add(j * 2) as *const __m128i)), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(p2.add(j * 2) as *const __m128i)), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(p3.add(j * 2) as *const __m128i)), xv, a3);
            j += 8;
        }
        *out.add(r) = hsum256(a0);
        *out.add(r + 1) = hsum256(a1);
        *out.add(r + 2) = hsum256(a2);
        *out.add(r + 3) = hsum256(a3);
        r += 4;
    }
    while r < r1 {
        *out.add(r) = f16_dot_f16c(w.add(r * stride), x, cols);
        r += 1;
    }
}

#[allow(unused_variables)]
fn f16_matvec(bytes: &[u8], x: &[f32], rows: usize, cols: usize, out: &mut [f32], pool: Option<&Pool>) {
    let n = out.len().min(rows);
    let out_addr = SendMut(out.as_mut_ptr());
    let w_addr = SendConstPtr(bytes.as_ptr());
    let x_addr = SendConstPtr(x.as_ptr());
    let exact = FLOAT_ACTIVATIONS.get() || cols % 16 != 0;
    #[cfg(target_arch = "x86_64")]
    let use_512 = !exact && is_x86_feature_detected!("avx512f");
    #[cfg(target_arch = "x86_64")]
    let use_f16c = !exact && !use_512 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = !exact && std::arch::is_aarch64_feature_detected!("fp16");
    let run_range = move |r0: usize, r1: usize| {
        #[cfg(target_arch = "x86_64")]
        {
            if use_512 {
                unsafe { f16_matvec_4_avx512(w_addr.ptr(), x_addr.ptr(), out_addr.at(0), r0, r1, cols) };
                return;
            }
            if use_f16c {
                unsafe { f16_matvec_4_f16c(w_addr.ptr(), x_addr.ptr(), out_addr.at(0), r0, r1, cols) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { f16_matvec_4_neon(w_addr.ptr(), x_addr.ptr(), out_addr.at(0), r0, r1, cols) };
            return;
        }
        let stride = cols * 2;
        for r in r0..r1 {
            let row = unsafe { std::slice::from_raw_parts(w_addr.ptr().add(r * stride), stride) };
            let mut acc = 0.0f32;
            for j in 0..cols {
                acc += f16_to_f32(u16::from_le_bytes([row[2 * j], row[2 * j + 1]])) * unsafe { *x_addr.ptr().add(j) };
            }
            unsafe { *out_addr.at(r) = acc };
        }
    };
    dispatch_rows(pool, n, &run_range);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn f16_matvec2_4_avx512(w: *const u8, x1: *const f32, x2: *const f32, o1: *mut f32, o2: *mut f32, r0: usize, r1: usize, cols: usize) {
    use std::arch::x86_64::*;
    let stride = cols * 2;
    let mut r = r0;
    while r + 4 <= r1 {
        let p0 = w.add(r * stride);
        let p1 = p0.add(stride);
        let p2 = p1.add(stride);
        let p3 = p2.add(stride);
        let (mut a0, mut a1, mut a2, mut a3) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
        let (mut b0, mut b1, mut b2, mut b3) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
        let mut j = 0;
        while j < cols {
            let x1v = _mm512_loadu_ps(x1.add(j));
            let x2v = _mm512_loadu_ps(x2.add(j));
            let w0 = _mm512_cvtph_ps(_mm256_loadu_si256(p0.add(j * 2) as *const __m256i));
            let w1 = _mm512_cvtph_ps(_mm256_loadu_si256(p1.add(j * 2) as *const __m256i));
            let w2 = _mm512_cvtph_ps(_mm256_loadu_si256(p2.add(j * 2) as *const __m256i));
            let w3 = _mm512_cvtph_ps(_mm256_loadu_si256(p3.add(j * 2) as *const __m256i));
            a0 = _mm512_fmadd_ps(w0, x1v, a0);
            b0 = _mm512_fmadd_ps(w0, x2v, b0);
            a1 = _mm512_fmadd_ps(w1, x1v, a1);
            b1 = _mm512_fmadd_ps(w1, x2v, b1);
            a2 = _mm512_fmadd_ps(w2, x1v, a2);
            b2 = _mm512_fmadd_ps(w2, x2v, b2);
            a3 = _mm512_fmadd_ps(w3, x1v, a3);
            b3 = _mm512_fmadd_ps(w3, x2v, b3);
            j += 16;
        }
        *o1.add(r) = _mm512_reduce_add_ps(a0);
        *o2.add(r) = _mm512_reduce_add_ps(b0);
        *o1.add(r + 1) = _mm512_reduce_add_ps(a1);
        *o2.add(r + 1) = _mm512_reduce_add_ps(b1);
        *o1.add(r + 2) = _mm512_reduce_add_ps(a2);
        *o2.add(r + 2) = _mm512_reduce_add_ps(b2);
        *o1.add(r + 3) = _mm512_reduce_add_ps(a3);
        *o2.add(r + 3) = _mm512_reduce_add_ps(b3);
        r += 4;
    }
    while r < r1 {
        *o1.add(r) = f16_dot_avx512(w.add(r * stride), x1, cols);
        *o2.add(r) = f16_dot_avx512(w.add(r * stride), x2, cols);
        r += 1;
    }
}

#[allow(unused_variables)]
fn f16_matvec2(bytes: &[u8], x1: &[f32], x2: &[f32], rows: usize, cols: usize, o1: &mut [f32], o2: &mut [f32], pool: Option<&Pool>) {
    let n = o1.len().min(o2.len()).min(rows);
    let exact = FLOAT_ACTIVATIONS.get() || cols % 16 != 0;
    #[cfg(target_arch = "x86_64")]
    let use_512 = !exact && is_x86_feature_detected!("avx512f");
    #[cfg(target_arch = "x86_64")]
    if !use_512 {
        f16_matvec(bytes, x1, rows, cols, o1, pool);
        f16_matvec(bytes, x2, rows, cols, o2, pool);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    let use_neon = !exact && std::arch::is_aarch64_feature_detected!("fp16");
    let o1a = SendMut(o1.as_mut_ptr());
    let o2a = SendMut(o2.as_mut_ptr());
    let wa = SendConstPtr(bytes.as_ptr());
    let x1a = SendConstPtr(x1.as_ptr());
    let x2a = SendConstPtr(x2.as_ptr());
    let run_range = move |r0: usize, r1: usize| {
        #[cfg(target_arch = "x86_64")]
        if use_512 {
            unsafe { f16_matvec2_4_avx512(wa.ptr(), x1a.ptr(), x2a.ptr(), o1a.at(0), o2a.at(0), r0, r1, cols) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { f16_matvec2_4_neon(wa.ptr(), x1a.ptr(), x2a.ptr(), o1a.at(0), o2a.at(0), r0, r1, cols) };
            return;
        }
        let stride = cols * 2;
        for r in r0..r1 {
            let row = unsafe { std::slice::from_raw_parts(wa.ptr().add(r * stride), stride) };
            let (mut a1, mut a2) = (0.0f32, 0.0f32);
            for j in 0..cols {
                let v = f16_to_f32(u16::from_le_bytes([row[2 * j], row[2 * j + 1]]));
                a1 += v * unsafe { *x1a.ptr().add(j) };
                a2 += v * unsafe { *x2a.ptr().add(j) };
            }
            unsafe {
                *o1a.at(r) = a1;
                *o2a.at(r) = a2;
            }
        }
    };
    dispatch_rows(pool, n, &run_range);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn f16_matmat_kernel_avx512(w: *const u8, xs: *const f32, out: *mut f32, bi0: usize, bi1: usize, r0: usize, r1: usize, rows: usize, cols: usize) {
    use std::arch::x86_64::*;
    let stride = cols * 2;
    let mut bi = bi0;
    while bi + 4 <= bi1 {
        let x0 = xs.add(bi * cols);
        let x1 = x0.add(cols);
        let x2 = x1.add(cols);
        let x3 = x2.add(cols);
        for r in r0..r1 {
            let pr = w.add(r * stride);
            let (mut a0, mut a1, mut a2, mut a3) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
            let mut j = 0;
            while j < cols {
                let wv = _mm512_cvtph_ps(_mm256_loadu_si256(pr.add(j * 2) as *const __m256i));
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0.add(j)), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1.add(j)), a1);
                a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2.add(j)), a2);
                a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3.add(j)), a3);
                j += 16;
            }
            *out.add(bi * rows + r) = _mm512_reduce_add_ps(a0);
            *out.add((bi + 1) * rows + r) = _mm512_reduce_add_ps(a1);
            *out.add((bi + 2) * rows + r) = _mm512_reduce_add_ps(a2);
            *out.add((bi + 3) * rows + r) = _mm512_reduce_add_ps(a3);
        }
        bi += 4;
    }
    while bi < bi1 {
        f16_matvec_4_avx512(w, xs.add(bi * cols), out.add(bi * rows), r0, r1, cols);
        bi += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn f16_matmat_kernel_f16c(w: *const u8, xs: *const f32, out: *mut f32, bi0: usize, bi1: usize, r0: usize, r1: usize, rows: usize, cols: usize) {
    use std::arch::x86_64::*;
    let hsum256 = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    };
    let stride = cols * 2;
    let mut bi = bi0;
    while bi + 4 <= bi1 {
        let x0 = xs.add(bi * cols);
        let x1 = x0.add(cols);
        let x2 = x1.add(cols);
        let x3 = x2.add(cols);
        for r in r0..r1 {
            let pr = w.add(r * stride);
            let (mut a0, mut a1, mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            let mut j = 0;
            while j < cols {
                let wv = _mm256_cvtph_ps(_mm_loadu_si128(pr.add(j * 2) as *const __m128i));
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0.add(j)), a0);
                a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1.add(j)), a1);
                a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2.add(j)), a2);
                a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3.add(j)), a3);
                j += 8;
            }
            *out.add(bi * rows + r) = hsum256(a0);
            *out.add((bi + 1) * rows + r) = hsum256(a1);
            *out.add((bi + 2) * rows + r) = hsum256(a2);
            *out.add((bi + 3) * rows + r) = hsum256(a3);
        }
        bi += 4;
    }
    while bi < bi1 {
        f16_matvec_4_f16c(w, xs.add(bi * cols), out.add(bi * rows), r0, r1, cols);
        bi += 1;
    }
}

/// One f16 row to f32, `dst.len()` a multiple of 8.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn f16_row_neon(src: &[u8], dst: &mut [f32]) {
    use core::arch::aarch64::*;
    assert!(dst.len() % 8 == 0 && src.len() == dst.len() * 2);
    for (d, w) in dst.chunks_exact_mut(8).zip(src.chunks_exact(16)) {
        // SAFETY: eight f16 in, eight f32 out, bounds checked above.
        unsafe {
            let h = vld1q_u8(w.as_ptr());
            let (lo, hi): (float32x4_t, float32x4_t);
            core::arch::asm!(
                "fcvtl {lo:v}.4s, {h:v}.4h",
                "fcvtl2 {hi:v}.4s, {h:v}.8h",
                h = in(vreg) h, lo = out(vreg) lo, hi = lateout(vreg) hi,
                options(pure, nomem, nostack, preserves_flags)
            );
            vst1q_f32(d.as_mut_ptr(), lo);
            vst1q_f32(d.as_mut_ptr().add(4), hi);
        }
    }
}

#[allow(unused_variables)]
fn f16_matmat(bytes: &[u8], xs_all: &[f32], b: usize, rows: usize, cols: usize, out: &mut [f32], pool: Option<&Pool>) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if !FLOAT_ACTIVATIONS.get() && cols % 16 == 0 && accel_pays(b, rows, cols) {
        // SAFETY: every Apple silicon core converts f16; a row is `cols` long.
        let row = |r: usize, dst: &mut [f32]| unsafe { f16_row_neon(&bytes[r * cols * 2..(r + 1) * cols * 2], dst) };
        dequant_matmat_accel(&row, xs_all, b, rows, cols, out, pool);
        return;
    }
    let out_addr = SendMut(out.as_mut_ptr());
    let wa = SendConstPtr(bytes.as_ptr());
    let xa = SendConstPtr(xs_all.as_ptr());
    let exact = FLOAT_ACTIVATIONS.get() || cols % 16 != 0;
    #[cfg(target_arch = "x86_64")]
    let use_512 = !exact && is_x86_feature_detected!("avx512f");
    #[cfg(target_arch = "x86_64")]
    let use_f16c = !exact && !use_512 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = !exact && std::arch::is_aarch64_feature_detected!("fp16");
    let kernel = move |start: usize, end: usize, r0: usize, r1: usize| {
        #[cfg(target_arch = "x86_64")]
        {
            if use_512 {
                unsafe { f16_matmat_kernel_avx512(wa.ptr(), xa.ptr(), out_addr.at(0), start, end, r0, r1, rows, cols) };
                return;
            }
            if use_f16c {
                unsafe { f16_matmat_kernel_f16c(wa.ptr(), xa.ptr(), out_addr.at(0), start, end, r0, r1, rows, cols) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { f16_matmat_kernel_neon(wa.ptr(), xa.ptr(), out_addr.at(0), start, end, r0, r1, rows, cols) };
            return;
        }
        let stride = cols * 2;
        for bi in start..end {
            let x = unsafe { std::slice::from_raw_parts(xa.ptr().add(bi * cols), cols) };
            for r in r0..r1 {
                let row = unsafe { std::slice::from_raw_parts(wa.ptr().add(r * stride), stride) };
                let mut acc = 0.0f32;
                for j in 0..cols {
                    acc += f16_to_f32(u16::from_le_bytes([row[2 * j], row[2 * j + 1]])) * x[j];
                }
                unsafe { *out_addr.at(bi * rows + r) = acc };
            }
        }
    };
    match pool {
        Some(pool) if b < 256 && rows >= 256 => pool.run_rows(rows, &|r0, r1| kernel(0, b, r0, r1)),
        _ => dispatch_rows(pool, b, &|s, e| kernel(s, e, 0, rows)),
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
#[allow(unsafe_op_in_unsafe_fn)]
#[inline]
unsafe fn f16x8_to_f32x4x2(p: *const u8) -> (core::arch::aarch64::float32x4_t, core::arch::aarch64::float32x4_t) {
    use core::arch::aarch64::*;
    let raw = vld1q_u16(p as *const u16);
    let lo: float32x4_t;
    let hi: float32x4_t;
    core::arch::asm!(
        "fcvtl  {lo}.4s, {raw}.4h",
        "fcvtl2 {hi}.4s, {raw}.8h",
        raw = in(vreg) raw,
        lo = out(vreg) lo,
        hi = out(vreg) hi,
        options(pure, nomem, nostack),
    );
    (lo, hi)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn f16_row_to_f32_neon(src: *const u8, dst: *mut f32, cols: usize) {
    use core::arch::aarch64::*;
    let mut j = 0;
    while j < cols {
        let (lo, hi) = f16x8_to_f32x4x2(src.add(j * 2));
        vst1q_f32(dst.add(j), lo);
        vst1q_f32(dst.add(j + 4), hi);
        j += 8;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn f16_dot_neon(w: *const u8, x: *const f32, cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let mut j = 0;
    while j < cols {
        let (w0, w1) = f16x8_to_f32x4x2(w.add(j * 2));
        a0 = vfmaq_f32(a0, w0, vld1q_f32(x.add(j)));
        a1 = vfmaq_f32(a1, w1, vld1q_f32(x.add(j + 4)));
        j += 8;
    }
    vaddvq_f32(vaddq_f32(a0, a1))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn f16_axpy_neon(out: *mut f32, raw: *const u8, w: f32, cols: usize) {
    use core::arch::aarch64::*;
    let wv = vdupq_n_f32(w);
    let mut j = 0;
    while j < cols {
        let (h0, h1) = f16x8_to_f32x4x2(raw.add(j * 2));
        let o0 = vfmaq_f32(vld1q_f32(out.add(j)), h0, wv);
        let o1 = vfmaq_f32(vld1q_f32(out.add(j + 4)), h1, wv);
        vst1q_f32(out.add(j), o0);
        vst1q_f32(out.add(j + 4), o1);
        j += 8;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn f16_matvec_4_neon(w: *const u8, x: *const f32, out: *mut f32, r0: usize, r1: usize, cols: usize) {
    use core::arch::aarch64::*;
    let stride = cols * 2;
    let mut r = r0;
    while r + 4 <= r1 {
        let p0 = w.add(r * stride);
        let p1 = p0.add(stride);
        let p2 = p1.add(stride);
        let p3 = p2.add(stride);
        let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut b0, mut b1, mut b2, mut b3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut j = 0;
        while j < cols {
            let xlo = vld1q_f32(x.add(j));
            let xhi = vld1q_f32(x.add(j + 4));
            let (w00, w01) = f16x8_to_f32x4x2(p0.add(j * 2));
            let (w10, w11) = f16x8_to_f32x4x2(p1.add(j * 2));
            let (w20, w21) = f16x8_to_f32x4x2(p2.add(j * 2));
            let (w30, w31) = f16x8_to_f32x4x2(p3.add(j * 2));
            a0 = vfmaq_f32(a0, w00, xlo);
            b0 = vfmaq_f32(b0, w01, xhi);
            a1 = vfmaq_f32(a1, w10, xlo);
            b1 = vfmaq_f32(b1, w11, xhi);
            a2 = vfmaq_f32(a2, w20, xlo);
            b2 = vfmaq_f32(b2, w21, xhi);
            a3 = vfmaq_f32(a3, w30, xlo);
            b3 = vfmaq_f32(b3, w31, xhi);
            j += 8;
        }
        *out.add(r) = vaddvq_f32(vaddq_f32(a0, b0));
        *out.add(r + 1) = vaddvq_f32(vaddq_f32(a1, b1));
        *out.add(r + 2) = vaddvq_f32(vaddq_f32(a2, b2));
        *out.add(r + 3) = vaddvq_f32(vaddq_f32(a3, b3));
        r += 4;
    }
    while r < r1 {
        *out.add(r) = f16_dot_neon(w.add(r * stride), x, cols);
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn f16_matvec2_4_neon(w: *const u8, x1: *const f32, x2: *const f32, o1: *mut f32, o2: *mut f32, r0: usize, r1: usize, cols: usize) {
    use core::arch::aarch64::*;
    let stride = cols * 2;
    let mut r = r0;
    while r + 4 <= r1 {
        let p0 = w.add(r * stride);
        let p1 = p0.add(stride);
        let p2 = p1.add(stride);
        let p3 = p2.add(stride);
        let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut b0, mut b1, mut b2, mut b3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut j = 0;
        while j < cols {
            let x1lo = vld1q_f32(x1.add(j));
            let x1hi = vld1q_f32(x1.add(j + 4));
            let x2lo = vld1q_f32(x2.add(j));
            let x2hi = vld1q_f32(x2.add(j + 4));
            let (w00, w01) = f16x8_to_f32x4x2(p0.add(j * 2));
            let (w10, w11) = f16x8_to_f32x4x2(p1.add(j * 2));
            let (w20, w21) = f16x8_to_f32x4x2(p2.add(j * 2));
            let (w30, w31) = f16x8_to_f32x4x2(p3.add(j * 2));
            a0 = vfmaq_f32(vfmaq_f32(a0, w00, x1lo), w01, x1hi);
            b0 = vfmaq_f32(vfmaq_f32(b0, w00, x2lo), w01, x2hi);
            a1 = vfmaq_f32(vfmaq_f32(a1, w10, x1lo), w11, x1hi);
            b1 = vfmaq_f32(vfmaq_f32(b1, w10, x2lo), w11, x2hi);
            a2 = vfmaq_f32(vfmaq_f32(a2, w20, x1lo), w21, x1hi);
            b2 = vfmaq_f32(vfmaq_f32(b2, w20, x2lo), w21, x2hi);
            a3 = vfmaq_f32(vfmaq_f32(a3, w30, x1lo), w31, x1hi);
            b3 = vfmaq_f32(vfmaq_f32(b3, w30, x2lo), w31, x2hi);
            j += 8;
        }
        *o1.add(r) = vaddvq_f32(a0);
        *o2.add(r) = vaddvq_f32(b0);
        *o1.add(r + 1) = vaddvq_f32(a1);
        *o2.add(r + 1) = vaddvq_f32(b1);
        *o1.add(r + 2) = vaddvq_f32(a2);
        *o2.add(r + 2) = vaddvq_f32(b2);
        *o1.add(r + 3) = vaddvq_f32(a3);
        *o2.add(r + 3) = vaddvq_f32(b3);
        r += 4;
    }
    while r < r1 {
        *o1.add(r) = f16_dot_neon(w.add(r * stride), x1, cols);
        *o2.add(r) = f16_dot_neon(w.add(r * stride), x2, cols);
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn f16_matmat_kernel_neon(w: *const u8, xs: *const f32, out: *mut f32, bi0: usize, bi1: usize, r0: usize, r1: usize, rows: usize, cols: usize) {
    use core::arch::aarch64::*;
    let stride = cols * 2;
    let mut bi = bi0;
    while bi + 4 <= bi1 {
        let x0 = xs.add(bi * cols);
        let x1 = x0.add(cols);
        let x2 = x1.add(cols);
        let x3 = x2.add(cols);
        for r in r0..r1 {
            let pr = w.add(r * stride);
            let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let mut j = 0;
            while j < cols {
                let (wlo, whi) = f16x8_to_f32x4x2(pr.add(j * 2));
                a0 = vfmaq_f32(vfmaq_f32(a0, wlo, vld1q_f32(x0.add(j))), whi, vld1q_f32(x0.add(j + 4)));
                a1 = vfmaq_f32(vfmaq_f32(a1, wlo, vld1q_f32(x1.add(j))), whi, vld1q_f32(x1.add(j + 4)));
                a2 = vfmaq_f32(vfmaq_f32(a2, wlo, vld1q_f32(x2.add(j))), whi, vld1q_f32(x2.add(j + 4)));
                a3 = vfmaq_f32(vfmaq_f32(a3, wlo, vld1q_f32(x3.add(j))), whi, vld1q_f32(x3.add(j + 4)));
                j += 8;
            }
            *out.add(bi * rows + r) = vaddvq_f32(a0);
            *out.add((bi + 1) * rows + r) = vaddvq_f32(a1);
            *out.add((bi + 2) * rows + r) = vaddvq_f32(a2);
            *out.add((bi + 3) * rows + r) = vaddvq_f32(a3);
        }
        bi += 4;
    }
    while bi < bi1 {
        f16_matvec_4_neon(w, xs.add(bi * cols), out.add(bi * rows), r0, r1, cols);
        bi += 1;
    }
}
