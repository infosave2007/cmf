//! A prompt chunk's attention with the scores kept in registers.
//!
//! The three-pass form (`Q·Kᵀ`, softmax, `P·V`) writes every score to memory
//! and reads it back five times: a 512-row chunk of a 9-head layer at 7 000
//! positions moves 129 MB of scores per pass, and the softmax alone was 46 %
//! of the chunk on the M4 (SLM4ALL-v1). Here a simdgroup takes eight query
//! rows and folds each step of positions into its output at once: 2.3 TFLOPS
//! against 0.7 over the three passes (9 heads of 64, f16 mirrors).
//!
//! Heads of 32 to 128 dims, multiples of 8 (a wider head's accumulators no
//! longer fit the registers: those keep the GEMMs). `encode_token` is the same
//! walk for a decoded token, its positions split into blocks: 89 GB/s of K/V
//! at 7 000 positions, the per-key kernel ran at half of that. No attention importance:
//! the caller samples it where it is wanted. `CMF_METAL_ATT_STREAM=0` keeps
//! the GEMMs everywhere; `CMF_METAL_ATT_STREAM_MSL=<file>` swaps the source.

use super::Ctx;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions, MTLSize};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

const MSL: &str = include_str!("attend_stream_msl.metal");

type Key = (usize, bool, bool);
type Pipes = (ComputePipelineState, ComputePipelineState);
static PIPES: OnceLock<Mutex<HashMap<Key, Option<Pipes>>>> = OnceLock::new();

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_METAL_ATT_STREAM").as_deref() != Ok("0"))
}

/// The kernels (chunk, token) for (head width, f16 mirrors, sliding window),
/// or None (said once) when they did not compile or the GPU lays its matrices
/// out otherwise.
fn pipe(c: &Ctx, key: Key) -> Option<Pipes> {
    let mut map = PIPES.get_or_init(Default::default).lock().unwrap();
    map.entry(key)
        .or_insert_with(|| {
            build(c, key)
                .inspect_err(|e| tracing::warn!("streaming prompt attention unavailable ({e}) — score GEMMs"))
                .ok()
        })
        .clone()
}

fn build(c: &Ctx, (hd, half, win): Key) -> Result<Pipes, String> {
    let body = match std::env::var("CMF_METAL_ATT_STREAM_MSL") {
        Ok(path) => std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?,
        Err(_) => MSL.to_string(),
    };
    let src = format!(
        "#define KV {}\n#define HD {hd}u\n#define C8 {}\n#define WIN {}\n{body}",
        if half { "half" } else { "float" },
        // a second step of positions in flight, while it fits the registers
        if hd <= 64 { 2 } else { 1 },
        win as u8,
    );
    let opts = metal::CompileOptions::new();
    opts.set_language_version(metal::MTLLanguageVersion::V3_0);
    let lib = c
        ._device
        .new_library_with_source(&src, &opts)
        .map_err(|e| format!("MSL compile: {e}"))?;
    let pso = |name: &str| -> Result<ComputePipelineState, String> {
        let f = lib.get_function(name, None).map_err(|e| format!("kernel {name}: {e}"))?;
        c._device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| format!("pipeline {name}: {e}"))
    };
    static LAYOUT: OnceLock<bool> = OnceLock::new();
    let probe = pso("attend_layout")?;
    if !*LAYOUT.get_or_init(|| layout_ok(c, &probe)) {
        return Err("another simdgroup matrix layout".into());
    }
    let p = (pso("attend_stream")?, pso("attend_token")?);
    for p in [&p.0, &p.1] {
        if p.thread_execution_width() != 32 || p.max_total_threads_per_threadgroup() < SGS * 32 {
            return Err("threadgroup limits".into());
        }
    }
    Ok(p)
}

/// Load a matrix of its own indices and compare every lane's two elements
/// with the (row, column) the kernel assumes.
fn layout_ok(c: &Ctx, p: &ComputePipelineState) -> bool {
    if p.thread_execution_width() != 32 {
        return false;
    }
    let m: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let a = c._device.new_buffer_with_data(
        m.as_ptr() as *const c_void,
        256,
        MTLResourceOptions::StorageModeShared,
    );
    let o = c._device.new_buffer(256, MTLResourceOptions::StorageModeShared);
    let cmd = c.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(p);
    enc.set_buffer(0, Some(&a), 0);
    enc.set_buffer(1, Some(&o), 0);
    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    let got = unsafe { std::slice::from_raw_parts(o.contents() as *const f32, 64) };
    (0..32).all(|l| {
        let (row, col) = ((l >> 4) * 4 + ((l & 7) >> 1), ((l >> 3) & 1) * 4 + (l & 1) * 2);
        let at = (row * 8 + col) as f32;
        got[2 * l] == at && got[2 * l + 1] == at + 1.0
    })
}

const SGS: u64 = 4;

/// Rows of a panel: buffer, byte offset, floats between rows and between heads.
pub(super) struct Panel<'a> {
    pub buf: &'a Buffer,
    pub off: u64,
    pub row: usize,
    pub head: usize,
}

/// Geometry of one chunk's attend: row e of `nb` sees positions
/// 0..=stored+e of the mirror (its last `win` with a window).
pub(super) struct Attend {
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub cap: usize,
    pub stored: usize,
    pub nb: usize,
    pub scale: f32,
    pub win: Option<usize>,
}

/// Heads the register kernels hold.
fn fits(a: &Attend) -> bool {
    enabled()
        && a.hd % 8 == 0
        && (32..=128).contains(&a.hd)
        && a.nkv > 0
        && a.nh % a.nkv == 0
}

fn bytes<T>(enc: &ComputeCommandEncoderRef, slot: u64, v: &T) {
    enc.set_bytes(slot, std::mem::size_of::<T>() as u64, v as *const T as *const c_void);
}

/// One token's attend (`a.nb == 1`): `q` and `out` `[nh][hd]`, the mirrors
/// from byte `kv_off` on (a window's first row), 0..=stored positions from
/// there. `barrier` separates the two dependent passes. False encodes nothing.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_token(
    c: &Ctx,
    enc: &ComputeCommandEncoderRef,
    q: &Buffer,
    (k, v, kv_off): (&Buffer, &Buffer, u64),
    out: &Buffer,
    a: &Attend,
    barrier: &dyn Fn(&ComputeCommandEncoderRef),
) -> bool {
    encode_token_as(super::kv_f16(), c, enc, q, (k, v, kv_off), out, a, barrier)
}

/// `encode_token` with the mirrors' element type given.
#[allow(clippy::too_many_arguments)]
fn encode_token_as(
    half: bool,
    c: &Ctx,
    enc: &ComputeCommandEncoderRef,
    q: &Buffer,
    (k, v, kv_off): (&Buffer, &Buffer, u64),
    out: &Buffer,
    a: &Attend,
    barrier: &dyn Fn(&ComputeCommandEncoderRef),
) -> bool {
    let n = a.stored + 1;
    if !fits(a) || a.nh / a.nkv > 8 {
        return false;
    }
    let Some((_, p)) = pipe(c, (a.hd, half, false)) else {
        return false;
    };
    // Some 15 blocks a group: fewer leave the GPU idle, more cost in the fold
    // (in-process A/B on the M4, 9 heads of 64: at 7 000 positions blocks of
    // 64 / 128 / 256 / 512 ran a token at 0.97 / 0.86 / 0.79 / 0.76 of the
    // per-key kernel).
    let block = match n {
        ..=160 => 16,
        ..=400 => 32,
        ..=1400 => 64,
        ..=3000 => 128,
        ..=5500 => 256,
        _ => 512,
    };
    let nblk = n.div_ceil(block);
    let part = super::io_buf_grow(c, 72_200_000_101 + a.nh * 1024 + a.hd, a.nh * nblk * (a.hd + 2) * 4);
    enc.set_compute_pipeline_state(&p);
    enc.set_buffer(0, Some(q), 0);
    enc.set_buffer(1, Some(k), kv_off);
    enc.set_buffer(2, Some(v), kv_off);
    enc.set_buffer(3, Some(&part), 0);
    bytes(enc, 4, &[a.nkv as u32, (a.nh / a.nkv) as u32, n as u32, a.cap as u32]);
    bytes(enc, 5, &[block as u32, nblk as u32]);
    bytes(enc, 6, &a.scale);
    enc.dispatch_thread_groups(
        MTLSize::new(((a.nkv * nblk) as u64).div_ceil(SGS), 1, 1),
        MTLSize::new(SGS * 32, 1, 1),
    );
    barrier(enc);
    enc.set_compute_pipeline_state(&c.gqacomb);
    enc.set_buffer(0, Some(&part), 0);
    enc.set_buffer(1, Some(out), 0);
    for (i, w) in [a.nh as u32, a.hd as u32, 1, nblk as u32].iter().enumerate() {
        bytes(enc, 2 + i as u64, w);
    }
    enc.dispatch_thread_groups(MTLSize::new(a.nh as u64, 1, 1), MTLSize::new(a.hd as u64, 1, 1));
    true
}

/// Encode the attend, or false with nothing encoded (the shape or the GPU
/// does not fit: the caller's GEMMs take it).
pub(super) fn encode(
    c: &Ctx,
    enc: &ComputeCommandEncoderRef,
    q: &Panel<'_>,
    (k, v): (&Buffer, &Buffer),
    out: &Panel<'_>,
    a: &Attend,
) -> bool {
    encode_as(super::kv_f16(), c, enc, q, (k, v), out, a)
}

/// `encode` with the mirrors' element type given.
fn encode_as(
    half: bool,
    c: &Ctx,
    enc: &ComputeCommandEncoderRef,
    q: &Panel<'_>,
    (k, v): (&Buffer, &Buffer),
    out: &Panel<'_>,
    a: &Attend,
) -> bool {
    if !fits(a) || a.nb < 8 {
        return false;
    }
    let Some((p, _)) = pipe(c, (a.hd, half, a.win.is_some())) else {
        return false;
    };
    enc.set_compute_pipeline_state(&p);
    enc.set_buffer(0, Some(q.buf), q.off);
    enc.set_buffer(1, Some(k), 0);
    enc.set_buffer(2, Some(v), 0);
    enc.set_buffer(3, Some(out.buf), out.off);
    bytes(enc, 4, &[a.nh as u32, (a.nh / a.nkv) as u32, a.nb as u32, a.cap as u32]);
    bytes(enc, 5, &[q.row as u32, q.head as u32, out.row as u32, out.head as u32]);
    bytes(enc, 6, &[a.stored as u32, a.win.map_or(0, |w| w.min(u32::MAX as usize) as u32)]);
    bytes(enc, 7, &a.scale);
    let tiles = (a.nh * a.nb.div_ceil(8)) as u64;
    enc.dispatch_thread_groups(MTLSize::new(tiles.div_ceil(SGS), 1, 1), MTLSize::new(SGS * 32, 1, 1));
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use cortiq_core::quant::{f16_to_f32, f32_to_f16};

    fn rnd(n: usize, seed: u64, gain: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * gain
            })
            .collect()
    }

    /// Row `(head, row)` of the attend in f64, over positions lo..=last.
    fn want(a: &Attend, q: &[f32], k: &[f32], v: &[f32], g: usize, lo: usize, last: usize) -> Vec<f64> {
        let row = |m: &[f32], p: usize, d: usize| m[(g * a.cap + p) * a.hd + d] as f64;
        let s: Vec<f64> = (lo..=last)
            .map(|p| (0..a.hd).map(|d| q[d] as f64 * row(k, p, d)).sum::<f64>() * a.scale as f64)
            .collect();
        let m = s.iter().copied().fold(f64::MIN, f64::max);
        let w: Vec<f64> = s.iter().map(|s| (s - m).exp()).collect();
        let l: f64 = w.iter().sum();
        (0..a.hd)
            .map(|d| w.iter().enumerate().map(|(i, w)| w * row(v, lo + i, d)).sum::<f64>() / l)
            .collect()
    }

    /// Chunk and token attends against f64 on both mirror types: a chunk that
    /// is no multiple of eight rows, a first chunk (row 0 sees one position),
    /// a window, scores wide enough to move the softmax reference.
    #[test]
    fn the_register_attends_match_f64() {
        let _gpu_env = crate::gpu::test_gpu_env("1");
        let Some(c) = super::super::ctx() else {
            eprintln!("gpu test skipped: no Metal device");
            return;
        };
        for (nh, nkv, hd, stored, nb, win, gain) in [
            (9usize, 3usize, 64usize, 301usize, 45usize, None, 4.0f32),
            (9, 3, 64, 0, 64, None, 90.0),
            (4, 4, 32, 70, 9, Some(40usize), 8.0),
            (16, 2, 128, 130, 33, None, 8.0),
            (6, 2, 80, 500, 16, Some(64), 2.0),
        ] {
            let n = stored + nb;
            let a = Attend { nh, nkv, hd, cap: n + 19, stored, nb, scale: 1.0 / (hd as f32).sqrt(), win };
            let q = rnd(nh * nb * hd, 1, gain);
            let mut k = rnd(nkv * a.cap * hd, 2, gain);
            let mut v = rnd(nkv * a.cap * hd, 3, 2.0);
            // what an f16 mirror holds, on both types
            for x in k.iter_mut().chain(v.iter_mut()) {
                *x = f16_to_f32(f32_to_f16(*x));
            }
            let f32b = |d: &[f32]| {
                c._device.new_buffer_with_data(d.as_ptr() as *const c_void, (d.len() * 4) as u64, MTLResourceOptions::StorageModeShared)
            };
            let f16b = |d: &[f32]| {
                let h: Vec<u16> = d.iter().map(|x| f32_to_f16(*x)).collect();
                c._device.new_buffer_with_data(h.as_ptr() as *const c_void, (h.len() * 2) as u64, MTLResourceOptions::StorageModeShared)
            };
            let qb = f32b(&q);
            for half in [false, true] {
                let (kb, vb) = if half { (f16b(&k), f16b(&v)) } else { (f32b(&k), f32b(&v)) };
                let out = f32b(&vec![f32::NAN; nh * nb * hd]);
                let run = |f: &dyn Fn(&ComputeCommandEncoderRef) -> bool| {
                    let cmd = c.queue.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    assert!(f(enc), "{nh}/{nkv}/{hd} half {half}: refused");
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                };
                // a score's own f32 rounding goes through the exponent
                let tol = 2e-5 + 1e-7 * (gain * gain) as f64;
                let close = |got: &[f32], want: &[f64], what: &str| {
                    for (d, (g, w)) in got.iter().zip(want).enumerate() {
                        assert!((*g as f64 - w).abs() < tol, "{nh}/{nkv}/{hd} half {half} {what} dim {d}: {g} vs {w}");
                    }
                };
                run(&|enc| {
                    encode_as(
                        half,
                        c,
                        enc,
                        &Panel { buf: &qb, off: 0, row: hd, head: nb * hd },
                        (&kb, &vb),
                        &Panel { buf: &out, off: 0, row: nh * hd, head: hd },
                        &a,
                    )
                });
                let got = unsafe { std::slice::from_raw_parts(out.contents() as *const f32, nh * nb * hd) };
                for h in 0..nh {
                    for r in 0..nb {
                        let last = stored + r;
                        let lo = win.map_or(0, |w| (last + 1).saturating_sub(w));
                        let w = want(&a, &q[(h * nb + r) * hd..][..hd], &k, &v, h / (nh / nkv), lo, last);
                        close(&got[(r * nh + h) * hd..][..hd], &w, &format!("head {h} row {r}"));
                    }
                }
                // One token over the first `n` positions, from row 5 of every head on.
                let t = Attend { stored: n - 6, nb: 1, win: None, cap: a.cap, ..a };
                let esz = if half { 2 } else { 4 };
                run(&|enc| encode_token_as(half, c, enc, &qb, (&kb, &vb, (5 * hd * esz) as u64), &out, &t, &|_| {}));
                let got = unsafe { std::slice::from_raw_parts(out.contents() as *const f32, nh * hd) };
                for h in 0..nh {
                    let w = want(&a, &q[h * hd..][..hd], &k, &v, h / (nh / nkv), 5, n - 1);
                    close(&got[h * hd..][..hd], &w, &format!("token head {h}"));
                }
            }
        }
    }
}
