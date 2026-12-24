//! NVIDIA Nemotron Labs Dory 2.0 on Metal: the board under `dory2_dev`. The weights stay in the file's mapping;
//! `dory2_msl.metal` has the stages between the matvecs.

use super::dory::{Mat, enc_mv, mat, shared};
use super::{Ctx, WeightArena, ctx, file_buffer, set_bytes_t};
use crate::dory2::Dory2;
use crate::dory2_dev::{Board, Dev, Res, Seq, expand, split};
use crate::passes::Talks;
use metal::{Buffer, ComputePipelineState, MTLSize};
use std::collections::HashMap;
use std::sync::Arc;

const MSL: &str = include_str!("dory2_msl.metal");
/// The kernels with 64 threads a group; the others have 32.
const WIDE: [&str; 7] = ["d2_norm", "d2_norm0", "d2_enter", "d2_relu2", "d2_ab", "d2_soft", "d2_softf"];
const FEW_Q8: [&str; 3] = ["d2_q8_2", "d2_q8_3", "d2_q8_4"];
const FEW_Q4: [&str; 3] = ["d2_q4_2", "d2_q4_3", "d2_q4_4"];
const NARROW: [&str; 16] = [
    "d2_mulg", "d2_add", "d2_enter0", "d2_leave", "d2_taps", "d2_scan", "d2_gout", "d2_push", "d2_score", "d2_sum", "d2_fin", "d2_last", "d2_evict",
    "d2_far", "d2_finf", "d2_qtr",
];

#[derive(Clone, Copy)]
pub(crate) struct Metal(&'static Ctx);

pub(crate) struct Kernels {
    pso: HashMap<&'static str, ComputePipelineState>,
    file: Arc<WeightArena>,
}

pub(crate) enum Disp {
    Stage(ComputePipelineState, Vec<Buffer>, u64),
    Mul { file: Arc<WeightArena>, mat: Arc<Mat>, x: Buffer, y: Buffer, k: usize },
    /// Two to four rows from row `from` on, by a kernel that reads a weight once for them.
    Few { pso: ComputePipelineState, file: Arc<WeightArena>, mat: Arc<Mat>, x: Buffer, y: Buffer, from: usize },
}

static TALKS: Talks<Dev<Metal>, Seq<Metal>> = Talks::new();

pub(crate) fn board() -> Option<Metal> {
    ctx().map(Metal)
}

impl Board for Metal {
    type Buf = Buffer;
    type Mat = Arc<Mat>;
    type Disp = Disp;
    type Kernels = Kernels;
    type Cmd = (metal::CommandBuffer, Option<Buffer>);
    const NAME: &'static str = "Metal";

    fn talks() -> &'static Talks<Dev<Self>, Seq<Self>> {
        &TALKS
    }

    fn chunk(self, _: &Dory2) -> usize {
        CHUNK
    }

    fn kernels(self, m: &Dory2) -> Res<Kernels> {
        let c = self.0;
        let model = m.file.as_ref().ok_or("a model that is not a file")?;
        let (file, _) = file_buffer(c, model).ok_or("the file's mapping does not fit the device")?;
        let head = MSL.find("struct Pt").unwrap_or(0);
        let src = MSL[..head].to_string() + &expand(&MSL[head..], m, |k, v| format!("constant uint {k} = {v};\n"), |k, v| format!("constant float {k} = {v:e}f;\n"));
        let opts = metal::CompileOptions::new();
        opts.set_language_version(metal::MTLLanguageVersion::V3_0);
        let lib = c._device.new_library_with_source(&src, &opts).map_err(|e| format!("dory2 MSL compile: {e}"))?;
        let mut pso = HashMap::new();
        for k in WIDE.into_iter().chain(NARROW) {
            let f = lib.get_function(k, None).map_err(|e| format!("kernel {k}: {e}"))?;
            pso.insert(k, c._device.new_compute_pipeline_state_with_function(&f).map_err(|e| format!("pipeline {k}: {e}"))?);
        }
        for k in FEW_Q8.into_iter().chain(FEW_Q4) {
            let f = lib.get_function(k, None).map_err(|e| format!("kernel {k}: {e}"))?;
            pso.insert(k, c._device.new_compute_pipeline_state_with_function(&f).map_err(|e| format!("pipeline {k}: {e}"))?);
        }
        Ok(Kernels { pso, file })
    }

    fn buf(self, bytes: usize) -> Buffer {
        let b = shared(self.0, bytes);
        unsafe { std::ptr::write_bytes(b.contents() as *mut u8, 0, b.length() as usize) };
        b
    }

    fn staging(self, _: usize) -> Buffer {
        // the logits are in memory both see
        shared(self.0, 16)
    }

    fn size(b: &Buffer) -> u64 {
        b.length()
    }

    fn write(self, b: &Buffer, v: &[u8]) {
        assert!(v.len() as u64 <= b.length());
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), b.contents() as *mut u8, v.len()) };
    }

    fn mat(self, t: &crate::qtensor::QTensor) -> Option<Arc<Mat>> {
        mat(self.0, t.mapped()?.0, t).map(Arc::new)
    }

    fn few_rows(self) -> bool {
        true
    }

    fn disp(self, ks: &Kernels, name: &'static str, pairs: &[(u32, &Buffer)]) -> Disp {
        Disp::Stage(ks.pso[name].clone(), pairs.iter().map(|p| p.1.clone()).collect(), if WIDE.contains(&name) { 64 } else { 32 })
    }

    fn mul(self, ks: &Kernels, k: usize, x: &Buffer, mats: &[(&Arc<Mat>, &Buffer)]) -> Option<Vec<(Disp, u32, u32)>> {
        let mut out = Vec::with_capacity(mats.len());
        for &(m, y) in mats {
            if !(2..=8).contains(&k) {
                out.push((Disp::Mul { file: ks.file.clone(), mat: m.clone(), x: x.clone(), y: y.clone(), k }, 0, 0));
                continue;
            }
            for (from, n) in split(k, 4) {
                let name = if matches!(**m, Mat::Q4 { .. }) { FEW_Q4[n - 2] } else { FEW_Q8[n - 2] };
                out.push((Disp::Few { pso: ks.pso[name].clone(), file: ks.file.clone(), mat: m.clone(), x: x.clone(), y: y.clone(), from }, 0, 0));
            }
        }
        Some(out)
    }

    fn copy(self, list: &[(&Buffer, u64, &Buffer, u64, u64)]) {
        // every call waits for its command: nothing of these is in use
        for (a, at, b, to, n) in list {
            assert!(at + n <= a.length() && to + n <= b.length());
            unsafe { std::ptr::copy_nonoverlapping((a.contents() as *const u8).add(*at as usize), (b.contents() as *mut u8).add(*to as usize), *n as usize) };
        }
    }

    fn zero(self, list: &[&Buffer]) {
        for b in list {
            unsafe { std::ptr::write_bytes(b.contents() as *mut u8, 0, b.length() as usize) };
        }
    }

    // the host reads the buffer itself: no staging
    fn cmd(self, steps: &mut dyn Iterator<Item = (&Disp, [u32; 3])>, copy: Option<(&Buffer, &Buffer, u64)>) -> Res<Self::Cmd> {
        let c = self.0;
        metal::objc::rc::autoreleasepool(|| {
            let cmd = c.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            for (d, [x, y, z]) in steps {
                match d {
                    Disp::Stage(pso, bufs, threads) => {
                        enc.set_compute_pipeline_state(pso);
                        for (i, b) in bufs.iter().enumerate() {
                            enc.set_buffer(i as u64, Some(b), 0);
                        }
                        enc.set_threadgroup_memory_length(0, 128);
                        enc.dispatch_thread_groups(MTLSize::new(x as u64, y as u64, z as u64), MTLSize::new(*threads, 1, 1));
                    }
                    Disp::Few { pso, file, mat, x, y, from } => {
                        enc.set_compute_pipeline_state(pso);
                        let (rows, cols) = match &**mat {
                            Mat::Q4 { abs, rows, cols } => {
                                file.bind(enc, 0, *abs);
                                enc.set_buffer(2, Some(y), (from * rows * 4) as u64);
                                set_bytes_t(enc, 3, &((cols / 32) as u32));
                                set_bytes_t(enc, 4, &(*rows as u32));
                                enc.set_threadgroup_memory_length(0, 4 * 2 * 32 * 4);
                                (rows, cols)
                            }
                            Mat::Q8 { abs, rows, cols, rs, col } => {
                                file.bind(enc, 0, *abs);
                                enc.set_buffer(2, Some(rs), 0);
                                enc.set_buffer(3, Some(y), (from * rows * 4) as u64);
                                enc.set_buffer(4, Some(col), 0);
                                set_bytes_t(enc, 5, &((cols / 4) as u32));
                                set_bytes_t(enc, 6, &(*rows as u32));
                                (rows, cols)
                            }
                        };
                        enc.set_buffer(1, Some(x), (from * cols * 4) as u64);
                        enc.dispatch_thread_groups(MTLSize::new((*rows as u64).div_ceil(if matches!(**mat, Mat::Q8 { .. }) { 16 } else { 8 }), 1, 1), MTLSize::new(128, 1, 1));
                    }
                    Disp::Mul { file, mat, x, y, k: 1 } => enc_mv(c, enc, file, mat, x, y),
                    Disp::Mul { file, mat, x, y, k } => match &**mat {
                        Mat::Q4 { abs, rows, cols } => super::enc_q4tp_mm_rows(c, enc, file, *abs, x, 0, y, 0, *k, *rows, *cols),
                        Mat::Q8 { abs, rows, cols, .. } => {
                            let Some(p) = super::moe_q8::pipes(c) else {
                                enc.end_encoding();
                                return Err("a GEMM the device has no kernel for".to_string());
                            };
                            super::moe_q8::enc_mm_rows(p, enc, file, *abs, x, 0, y, 0, *k, *rows, *cols, true);
                        }
                    },
                }
            }
            enc.end_encoding();
            Ok((cmd.to_owned(), copy.map(|(from, ..)| from.clone())))
        })
    }

    fn go(self, (cmd, from): Self::Cmd, read: Option<(&Buffer, &mut [f32])>, meanwhile: &mut dyn FnMut()) -> Res<()> {
        cmd.commit();
        if read.is_some() {
            meanwhile();
        }
        cmd.wait_until_completed();
        if cmd.status() != metal::MTLCommandBufferStatus::Completed {
            return Err("the command buffer failed".into());
        }
        if let (Some(b), Some((_, out))) = (from, read) {
            out.copy_from_slice(unsafe { std::slice::from_raw_parts(b.contents() as *const f32, out.len()) });
        }
        Ok(())
    }

    fn wait(self) {}
}

/// Rows of a prompt chunk: the GEMMs take 32 a group.
const CHUNK: usize = 64;
