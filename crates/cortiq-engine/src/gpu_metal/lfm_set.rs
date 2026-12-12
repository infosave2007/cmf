//! d1's one-pass forward on Metal (`pipeline_masked::forward_masked`): every
//! layer of an LFM3 stack over the whole packed row in ONE command buffer —
//! the batched GEMMs of the chunk prefill (q4tp, and `moe_q8`'s blob GEMM
//! for q8_2f, which reads the weight's input field itself), the short
//! convolution walked over the positions from an empty ring, Q/K norm +
//! RoPE per row, the `set` attention (or causal within a sliding window)
//! and the per-head sigmoid gate. The host path ran each projection as its
//! own submission: 290 ms for a 43-token question on an M4.
//!
//! The kernels live in `lfm_set_msl.metal`, compiled the first time a d1
//! request asks for them; `CMF_D1_DEVICE=0` keeps the host path.

use super::{Ctx, GROUP_SIZE, MmKind, ctx, enc_mul_mm, file_buffer, io_buf_grow, moe_q8, tensor_mm};
use crate::gpu::{SetDims, SetHead, SetLayer, SetMixer, SetW};
use cortiq_core::{CmfModel, TensorDtype};
use tensor_mm::X;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLSize};
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

const LMSL: &str = include_str!("lfm_set_msl.metal");

pub(super) struct Pipes {
    rms: ComputePipelineState,
    pub(super) norm_add: ComputePipelineState,
    sconv: ComputePipelineState,
    qk_rope: ComputePipelineState,
    attn: ComputePipelineState,
    /// The same attention in tiles of 64 queries, for 64- and 128-wide heads.
    flash: Option<[ComputePipelineState; 2]>,
    /// The q8_2f GEMM with exact half weights and f32 activations.
    mm_q8: ComputePipelineState,
    head_gate: ComputePipelineState,
    pub(super) silu_mul: ComputePipelineState,
    gather: ComputePipelineState,
}

static PIPES: OnceLock<Result<Pipes, String>> = OnceLock::new();

pub(super) fn pipes(c: &Ctx) -> Option<&'static Pipes> {
    let r = PIPES.get_or_init(|| {
        let opts = metal::CompileOptions::new();
        opts.set_language_version(metal::MTLLanguageVersion::V3_0);
        let lib = c
            ._device
            .new_library_with_source(LMSL, &opts)
            .map_err(|e| format!("lfm_set MSL compile: {e}"))?;
        let pso = |name: &str| -> Result<ComputePipelineState, String> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| format!("kernel {name}: {e}"))?;
            c._device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("pipeline {name}: {e}"))
        };
        Ok(Pipes {
            rms: pso("ls_rms_rows")?,
            norm_add: pso("ls_norm_add_rows")?,
            sconv: pso("ls_sconv")?,
            qk_rope: pso("ls_qk_rope")?,
            attn: pso("ls_attn")?,
            flash: fragments_as_expected(c, &pso("ls_fragprobe")?)
                .then(|| Ok::<_, String>([pso("ls_flash_64")?, pso("ls_flash_128")?]))
                .transpose()?,
            mm_q8: moe_q8::mm_mode(c, 3)?,
            head_gate: pso("ls_head_gate")?,
            silu_mul: pso("ls_silu_mul")?,
            gather: pso("ls_gather_rows")?,
        })
    });
    match r {
        Ok(p) => Some(p),
        Err(e) => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!("d1 Metal kernels unavailable ({e}) — the host path answers");
            }
            None
        }
    }
}

/// Whether a lane holds the elements of an 8×8 fragment `ls_fc` says it does
/// (the flash kernels mask and normalise the fragments lane by lane).
fn fragments_as_expected(c: &Ctx, probe: &ComputePipelineState) -> bool {
    let out = c
        ._device
        .new_buffer(128 * 4, metal::MTLResourceOptions::StorageModeShared);
    let cmd = c.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(probe);
    enc.set_buffer(0, Some(&out), 0);
    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    // SAFETY: the command buffer completed; the buffer holds 128 floats.
    let v = unsafe { std::slice::from_raw_parts(out.contents() as *const f32, 128) };
    v.chunks(4).all(|r| r[0] == r[2] && r[1] == r[3])
}

pub(super) fn set_u32(enc: &ComputeCommandEncoderRef, slot: u64, v: u32) {
    enc.set_bytes(slot, 4, &v as *const u32 as *const c_void);
}

pub(super) fn set_f32(enc: &ComputeCommandEncoderRef, slot: u64, v: f32) {
    enc.set_bytes(slot, 4, &v as *const f32 as *const c_void);
}

/// The forward's command buffer. Under `CMF_D1_PROF=1` every class of
/// operations goes into buffers of its own, and their GPU times are printed.
struct Run<'a> {
    c: &'a Ctx,
    prof: bool,
    cur: std::cell::Cell<(&'a metal::CommandBufferRef, &'a ComputeCommandEncoderRef, &'static str)>,
    done: std::cell::RefCell<Vec<(&'a metal::CommandBufferRef, &'static str)>>,
}

impl<'a> Run<'a> {
    fn new(c: &'a Ctx) -> Self {
        let cmd = c.queue.new_command_buffer();
        Run {
            c,
            prof: std::env::var("CMF_D1_PROF").as_deref() == Ok("1"),
            cur: std::cell::Cell::new((cmd, cmd.new_compute_command_encoder(), "")),
            done: Default::default(),
        }
    }

    fn enc(&self, class: &'static str) -> &'a ComputeCommandEncoderRef {
        let (cmd, enc, was) = self.cur.get();
        if !self.prof || was == class {
            return enc;
        }
        if was.is_empty() {
            self.cur.set((cmd, enc, class));
            return enc;
        }
        enc.end_encoding();
        cmd.commit();
        self.done.borrow_mut().push((cmd, was));
        let cmd = self.c.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        self.cur.set((cmd, enc, class));
        enc
    }

    fn finish(self, t: usize) -> Result<(), metal::MTLCommandBufferStatus> {
        let (cmd, enc, was) = self.cur.get();
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        let mut done = self.done.into_inner();
        done.push((cmd, was));
        let bad = done.iter().find(|(c, _)| c.status() != metal::MTLCommandBufferStatus::Completed);
        if let Some((c, _)) = bad {
            return Err(c.status());
        }
        if self.prof {
            let mut ms: std::collections::BTreeMap<&str, f64> = Default::default();
            for (c, k) in &done {
                *ms.entry(k).or_default() += super::cmd_gpu_ms(c);
            }
            let all: f64 = ms.values().sum();
            let parts: Vec<String> = ms.iter().map(|(k, v)| format!("{k} {v:.1}")).collect();
            eprintln!("d1 metal: {t} rows: {} ms; GPU {all:.1} ms", parts.join(", "));
        }
        Ok(())
    }
}

/// A resolved projection: its offset in the file arena and its GEMM.
#[derive(Clone, Copy)]
struct Proj {
    abs: usize,
    rows: usize,
    cols: usize,
    q8: bool,
}

impl Proj {
    fn codec(&self) -> tensor_mm::Codec {
        if self.q8 { tensor_mm::Codec::Q8_2f } else { tensor_mm::Codec::Q4tp }
    }
}

fn resolve(model: &CmfModel, safe_len: usize, w: SetW) -> Option<Proj> {
    let (idx, rows, cols) = w;
    let e = model.tensors.get(idx)?;
    if e.shape.as_slice() != [rows, cols] || cols % GROUP_SIZE != 0 {
        return None;
    }
    let abs = model.entry_abs_offset(e)?;
    let (bytes, q8) = match e.dtype {
        TensorDtype::Q4TiledP => (
            cortiq_core::quant::expected_nbytes(TensorDtype::Q4TiledP, &[rows, cols])?,
            false,
        ),
        // The blob GEMM tiles K by 32 and reads the payload, the row
        // scales and the input field from the mapping.
        TensorDtype::Q8_2f if cols % 32 == 0 && abs % 4 == 0 => {
            (moe_q8::tensor_bytes(rows, cols)?, true)
        }
        _ => return None,
    };
    (abs + bytes <= safe_len && e.nbytes as usize >= bytes).then_some(Proj {
        abs,
        rows,
        cols,
        q8,
    })
}

/// The final-normed hidden rows `[t, hidden]` of `rows` (embedding rows
/// `[t, hidden]`) under d1's mask (`state` leading rows, `group[r]` the
/// question of every later row) and, with `head`, the logits of its rows;
/// None when the stack or a weight is outside these kernels (the caller
/// keeps the host path).
#[allow(clippy::too_many_arguments)]
pub fn forward(
    model: &Arc<CmfModel>,
    layers: &[SetLayer],
    d: &SetDims,
    final_norm: &[f32],
    rows: &[f32],
    t: usize,
    state: usize,
    group: &[i32],
    head: Option<&SetHead>,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let c = ctx()?;
    let p = pipes(c)?;
    let hs = d.hidden;
    // Eight rows: the GEMM tiles' measured floor (the chunk prefill's).
    if t < 8
        || rows.len() != t * hs
        || group.len() != t
        || state > t
        || hs % 4 != 0
        || d.hd % 4 != 0
        || d.hd > 256
        || d.nh == 0
    {
        return None;
    }
    let (fbuf, safe_len) = file_buffer(c, model)?;
    let res = |w: SetW| resolve(model, safe_len, w);
    // Validate the whole stack before anything is encoded.
    struct Prep {
        mix: [Proj; 4],
        ffn: [Proj; 3],
    }
    let mut preps = Vec::with_capacity(layers.len());
    let (mut wide, mut inter_max) = (3 * hs, 0usize);
    for l in layers {
        let ffn = [res(l.gate)?, res(l.up)?, res(l.down)?];
        let inter = ffn[0].rows;
        if ffn[1].rows != inter || ffn[2].cols != inter || ffn[0].cols != hs || ffn[2].rows != hs
        {
            return None;
        }
        inter_max = inter_max.max(inter);
        let mix = match &l.mixer {
            SetMixer::Conv {
                in_proj,
                out_proj,
                taps,
                kernel,
            } => {
                let (a, b) = (res(*in_proj)?, res(*out_proj)?);
                if !(1..=16).contains(kernel)
                    || taps.len() != hs * kernel
                    || a.rows != 3 * hs
                    || a.cols != hs
                    || b.rows != hs
                    || b.cols != hs
                {
                    return None;
                }
                [a, b, a, a]
            }
            SetMixer::Attn {
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                head_gate,
                inv_freq,
                rd,
                nkv,
                window,
            } => {
                let w = [res(*wq)?, res(*wk)?, res(*wv)?, res(*wo)?];
                let (qd, kvd) = (d.nh * d.hd, nkv * d.hd);
                if *nkv == 0
                    || d.nh % nkv != 0
                    || w[0].rows != qd
                    || w[1].rows != kvd
                    || w[2].rows != kvd
                    || w[3].cols != qd
                    || w[3].rows != hs
                    || w.iter().take(3).any(|x| x.cols != hs)
                    || *rd > d.hd
                    || rd % 2 != 0
                    || inv_freq.len() < rd / 2
                    || q_norm.is_some_and(|n| n.len() != d.hd)
                    || k_norm.is_some_and(|n| n.len() != d.hd)
                    || head_gate.is_some_and(|g| g.len() != d.nh * hs)
                    || *window == Some(0)
                {
                    return None;
                }
                wide = wide.max(qd);
                w
            }
        };
        preps.push(Prep { mix, ffn });
    }
    // The head over the answer slots: at least eight rows (the GEMM's
    // floor), the first slot repeated.
    let head = match head {
        Some(hd) if !hd.rows.is_empty() => {
            let w = res(hd.w)?;
            if w.cols != hs || hd.rows.iter().any(|&r| r >= t) || hd.rows.len().max(8) > t {
                return None;
            }
            let mut idx: Vec<u32> = hd.rows.iter().map(|&r| r as u32).collect();
            idx.resize(idx.len().max(8), idx[0]);
            Some((w, idx, hd.rows.len()))
        }
        _ => None,
    };
    let kv_max = layers
        .iter()
        .map(|l| match l.mixer {
            SetMixer::Attn { nkv, .. } => nkv * d.hd,
            SetMixer::Conv { .. } => 0,
        })
        .max()
        .unwrap_or(0)
        .max(4);
    let wide = wide.max(inter_max);

    // Scratch, grown per call (`io_buf_grow`: one slot per key).
    let buf = |key: usize, floats: usize| io_buf_grow(c, key, floats.max(1) * 4);
    let h_b = buf(91_000_000_001, t * hs);
    let n_b = buf(91_000_000_003, t * hs);
    let d_b = buf(91_000_000_007, t * hs);
    let x_b = buf(91_000_000_009, t * wide);
    let u_b = buf(91_000_000_013, t * inter_max.max(d.nh * d.hd));
    let k_b = buf(91_000_000_019, t * kv_max);
    let v_b = buf(91_000_000_021, t * kv_max);
    let a_b = buf(91_000_000_027, t * wide);
    let g_b = io_buf_grow(c, 91_000_000_031, t * 4);
    // SAFETY: fresh shared buffers at least this large; no command buffer
    // holds them (this call commits and waits before returning).
    unsafe {
        std::ptr::copy_nonoverlapping(rows.as_ptr(), h_b.contents() as *mut f32, t * hs);
        std::ptr::copy_nonoverlapping(group.as_ptr(), g_b.contents() as *mut i32, t);
    }
    let cb = |data: &[f32]| super::const_buf(c, data);
    let dummy = cb(&[0f32; 4]);
    let run = Run::new(c);
    let rows_tg = |enc: &ComputeCommandEncoderRef| {
        enc.dispatch_thread_groups(MTLSize::new(t as u64, 1, 1), MTLSize::new(256, 1, 1));
    };
    let rms = |x: &Buffer, w: &[f32], o: &Buffer| {
        let enc = run.enc("norms");
        enc.set_compute_pipeline_state(&p.rms);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(&cb(w)), 0);
        enc.set_buffer(2, Some(o), 0);
        set_u32(enc, 3, hs as u32);
        set_u32(enc, 4, d.gemma as u32);
        set_f32(enc, 5, d.eps);
        rows_tg(enc);
    };
    let norm_add = |dl: &Buffer, w: Option<&[f32]>| {
        let enc = run.enc("norms");
        enc.set_compute_pipeline_state(&p.norm_add);
        enc.set_buffer(0, Some(&h_b), 0);
        enc.set_buffer(1, Some(dl), 0);
        enc.set_buffer(2, Some(&w.map(cb).unwrap_or_else(|| dummy.clone())), 0);
        set_u32(enc, 3, hs as u32);
        set_u32(enc, 4, d.gemma as u32);
        set_f32(enc, 5, d.eps);
        set_u32(enc, 6, w.is_some() as u32);
        rows_tg(enc);
    };
    // The matrix units' GEMMs, where the device has them.
    let units = tensor_mm::get(c).map(|u| {
        let all = preps.iter().flat_map(|p| p.mix.iter().chain(&p.ffn)).chain(head.iter().map(|h| &h.0));
        let q4 = all.filter(|w| !w.q8 && u.takes(w.codec(), w.rows, w.cols));
        let q4 = q4.map(|w| w.rows * w.cols).max().unwrap_or(0);
        (u, u.operands(c, t, t * wide, q4))
    });
    let mm_b = |w: &Proj, x: X, y: &Buffer, t: usize| {
        let (codec, abs, rows, cols) = (w.codec(), w.abs, w.rows, w.cols);
        if let Some((u, o)) = units.as_ref().filter(|(u, _)| u.takes(codec, rows, cols)) {
            let g = tensor_mm::Gemm { codec, abs, rows, cols, x, nb: t, y, ldy: rows, y_off: 0 };
            u.encode(run.enc("gemm"), &fbuf, o, &g);
            return;
        }
        let xs = match x {
            X::Rows(x) | X::Again(x) => x,
            X::Gated([(gate, _), (up, _)]) => {
                let enc = run.enc("norms");
                enc.set_compute_pipeline_state(&p.silu_mul);
                enc.set_buffer(0, Some(gate), 0);
                enc.set_buffer(1, Some(up), 0);
                enc.set_buffer(2, Some(&a_b), 0);
                set_u32(enc, 3, (t * w.cols) as u32);
                enc.dispatch_threads(MTLSize::new((t * w.cols) as u64, 1, 1), MTLSize::new(256, 1, 1));
                &a_b
            }
        };
        let enc = run.enc("gemm");
        if w.q8 {
            moe_q8::enc_mm_rows_with(
                &p.mm_q8,
                enc,
                &fbuf,
                w.abs,
                xs,
                0,
                y,
                0,
                t,
                w.rows,
                w.cols,
                true,
            );
        } else {
            enc_mul_mm(c, enc, &fbuf, w.abs, &dummy, MmKind::Q4tp, xs, y, t, w.rows, w.cols);
        }
    };
    let mm = |w: &Proj, x: &Buffer, y: &Buffer| mm_b(w, X::Rows(x), y, t);
    let mm_again = |w: &Proj, x: &Buffer, y: &Buffer| mm_b(w, X::Again(x), y, t);
    for (l, pr) in layers.iter().zip(&preps) {
        rms(&h_b, l.input_norm, &n_b);
        match &l.mixer {
            SetMixer::Conv { taps, kernel, .. } => {
                mm(&pr.mix[0], &n_b, &x_b);
                let enc = run.enc("conv");
                enc.set_compute_pipeline_state(&p.sconv);
                enc.set_buffer(0, Some(&x_b), 0);
                enc.set_buffer(1, Some(&cb(*taps)), 0);
                enc.set_buffer(2, Some(&a_b), 0);
                set_u32(enc, 3, hs as u32);
                set_u32(enc, 4, *kernel as u32);
                enc.dispatch_threads(MTLSize::new(hs as u64, t as u64, 1), MTLSize::new(256, 1, 1));
                mm(&pr.mix[1], &a_b, &d_b);
            }
            SetMixer::Attn {
                q_norm,
                k_norm,
                head_gate,
                inv_freq,
                rd,
                nkv,
                window,
                ..
            } => {
                mm(&pr.mix[0], &n_b, &x_b);
                mm_again(&pr.mix[1], &n_b, &k_b);
                mm_again(&pr.mix[2], &n_b, &v_b);
                let invf = cb(&inv_freq[..rd / 2]);
                for (buf, norm, heads) in [(&x_b, q_norm, d.nh), (&k_b, k_norm, *nkv)] {
                    let enc = run.enc("qk");
                    enc.set_compute_pipeline_state(&p.qk_rope);
                    enc.set_buffer(0, Some(buf), 0);
                    enc.set_buffer(1, Some(&norm.map(cb).unwrap_or_else(|| dummy.clone())), 0);
                    enc.set_buffer(2, Some(&invf), 0);
                    set_u32(enc, 3, heads as u32);
                    set_u32(enc, 4, d.hd as u32);
                    set_u32(enc, 5, *rd as u32);
                    set_u32(enc, 6, norm.is_some() as u32);
                    set_u32(enc, 7, d.gemma as u32);
                    set_f32(enc, 8, d.eps);
                    enc.dispatch_thread_groups(
                        MTLSize::new(heads as u64, t as u64, 1),
                        MTLSize::new(32, 1, 1),
                    );
                }
                let enc = run.enc("attention");
                let flash = p.flash.as_ref().and_then(|f| match d.hd {
                    64 => Some(&f[0]),
                    128 => Some(&f[1]),
                    _ => None,
                });
                enc.set_compute_pipeline_state(flash.unwrap_or(&p.attn));
                enc.set_buffer(0, Some(&x_b), 0);
                enc.set_buffer(1, Some(&k_b), 0);
                enc.set_buffer(2, Some(&v_b), 0);
                enc.set_buffer(3, Some(&a_b), 0);
                enc.set_buffer(4, Some(&g_b), 0);
                let w = window.unwrap_or(0) as u32;
                if flash.is_some() {
                    let args = [t as u32, d.nh as u32, *nkv as u32, state as u32, w, d.scale.to_bits()];
                    enc.set_bytes(5, 24, args.as_ptr() as *const c_void);
                    enc.dispatch_thread_groups(
                        MTLSize::new((t as u64).div_ceil(64), d.nh as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                } else {
                    set_u32(enc, 5, t as u32);
                    set_u32(enc, 6, d.nh as u32);
                    set_u32(enc, 7, *nkv as u32);
                    set_u32(enc, 8, d.hd as u32);
                    set_u32(enc, 9, state as u32);
                    set_u32(enc, 10, w);
                    set_f32(enc, 11, d.scale);
                    enc.dispatch_thread_groups(
                        MTLSize::new(t as u64, d.nh as u64, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
                if let Some(gw) = head_gate {
                    let enc = run.enc("qk");
                    enc.set_compute_pipeline_state(&p.head_gate);
                    enc.set_buffer(0, Some(&a_b), 0);
                    enc.set_buffer(1, Some(&n_b), 0);
                    enc.set_buffer(2, Some(&cb(*gw)), 0);
                    set_u32(enc, 3, d.nh as u32);
                    set_u32(enc, 4, d.hd as u32);
                    set_u32(enc, 5, hs as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new(d.nh as u64, t as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                mm(&pr.mix[3], &a_b, &d_b);
            }
        }
        norm_add(&d_b, l.attn_out_norm);
        rms(&h_b, l.post_norm, &n_b);
        mm(&pr.ffn[0], &n_b, &x_b);
        mm_again(&pr.ffn[1], &n_b, &u_b);
        mm_b(&pr.ffn[2], X::Gated([(&x_b, 0), (&u_b, 0)]), &d_b, t);
        norm_add(&d_b, l.ffn_out_norm);
    }
    rms(&h_b, final_norm, &n_b);
    let logits_b = head.as_ref().map(|(w, idx, _)| {
        let nb = idx.len();
        let ib = c._device.new_buffer_with_data(
            idx.as_ptr() as *const c_void,
            (nb * 4) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        let enc = run.enc("norms");
        enc.set_compute_pipeline_state(&p.gather);
        enc.set_buffer(0, Some(&n_b), 0);
        enc.set_buffer(1, Some(&ib), 0);
        enc.set_buffer(2, Some(&d_b), 0);
        set_u32(enc, 3, hs as u32);
        enc.dispatch_threads(MTLSize::new(hs as u64, nb as u64, 1), MTLSize::new(256, 1, 1));
        let lb = buf(91_000_000_037, nb * w.rows);
        mm_b(w, X::Rows(&d_b), &lb, nb);
        lb
    });
    if let Err(st) = run.finish(t) {
        tracing::warn!("d1 Metal forward: command buffer {st:?}");
        return None;
    }
    let mut out = vec![0f32; t * hs];
    // SAFETY: the command buffer completed; n_b holds t·hs floats.
    unsafe {
        std::ptr::copy_nonoverlapping(n_b.contents() as *const f32, out.as_mut_ptr(), t * hs);
    }
    let mut logits = Vec::new();
    if let (Some((w, _, n)), Some(lb)) = (&head, &logits_b) {
        logits = vec![0f32; n * w.rows];
        // SAFETY: as above; the head wrote at least n·vocab floats.
        unsafe {
            std::ptr::copy_nonoverlapping(lb.contents() as *const f32, logits.as_mut_ptr(), logits.len());
        }
    }
    Some((out, logits))
}
