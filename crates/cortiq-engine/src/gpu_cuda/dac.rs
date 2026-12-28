//! The convolutions of a DAC waveform decoder or encoder (causal 1-D ones,
//! transposed ones and Snakes over `[T][channels]` rows) on CUDA:
//! `qwen3_tts::DacOp`s in one chain, the rows up once and back once. A
//! convolution is a cuBLAS product a tap, the rows shifted by the tap's delay
//! and `stride` apart; a transposed one a product and its overlap-add. In
//! strict f32, as on the host. The weights and buffers live for the call: a
//! decode comes once a chunk of speech, and the card is the language model's.

use super::*;
use crate::qwen3_tts::DacOp;

const SRC: &str = include_str!("dac.cu");

/// `ops` over each of `parts` (`[t][c]`, windows of one signal); `None`:
/// declined, the host decodes.
pub fn dac_chain(ops: &[DacOp<'_>], parts: &[&[f32]]) -> Option<Vec<Vec<f32>>> {
    if std::env::var("CMF_DAC_CUDA").as_deref() == Ok("0") {
        return None;
    }
    let c = ctx()?;
    let mut st = c.st.lock().unwrap();
    c.current().ok()?;
    match unsafe { run(c, &mut st, ops, parts) } {
        Ok(y) => Some(y),
        Err(e) => {
            let _ = c.sync();
            decline("the speech codec", &e);
            None
        }
    }
}

/// Bias rows, overlap-add, Snake, sum.
pub(super) type DacFuncs = [cs::CUfunction; 4];

unsafe fn run(c: &Ctx, st: &mut State, ops: &[DacOp<'_>], parts: &[&[f32]]) -> Res<Vec<Vec<f32>>> {
    let [bias, ola, snake, add] = match st.h3.dac_funcs {
        Some(f) => f,
        None => {
            let m = compile(SRC, Vec::new(), c.arch)?;
            let f = [func(m, "dac_bias")?, func(m, "dac_ola")?, func(m, "dac_snake")?, func(m, "dac_add")?];
            st.h3.dac_funcs = Some(f);
            f
        }
    };
    let cin0 = ops.iter().find_map(|op| if let DacOp::Conv(v, _) = op { Some(v.parts().2) } else { None }).ok_or("a chain that does not begin with a convolution")?;
    let longest = parts.iter().map(|p| p.len()).max().unwrap_or(0);
    // the widest rows of the chain, and the zeros before them a convolution reads
    let (mut rows, mut width, mut pad, mut raw) = (longest / cin0, longest, 0, 0);
    for op in ops {
        match op {
            DacOp::Conv(v, s) => {
                let (_, _, cin, cout, k, dil) = v.parts();
                pad = pad.max((k - 1) * dil * cin);
                rows = rows.div_ceil(*s);
                width = width.max(rows * cout);
            }
            DacOp::ConvT(v) => {
                let (_, _, _, cout, k, s) = v.parts();
                raw = raw.max(rows * cout * k);
                rows *= s;
                width = width.max(rows * cout);
            }
            _ => (),
        }
    }
    let f4 = |n: usize| Buf::direct(n * 4);
    let (b0, b1, kept, rawb) = (f4(pad + width)?, f4(pad + width)?, f4(width)?, f4(raw.max(16))?);
    let off = (pad * 4) as u64;
    let mut held: HashMap<usize, Buf> = HashMap::new();
    let mut put = |v: &[f32]| -> Res<u64> {
        if let Some(b) = held.get(&(v.as_ptr() as usize)) {
            return Ok(b.ptr);
        }
        let b = Buf::direct(std::mem::size_of_val(v) + 64)?;
        unsafe { htod(b.ptr, v) }?;
        let p = b.ptr;
        held.insert(v.as_ptr() as usize, b);
        Ok(p)
    };
    let grid = |n: usize| (n.div_ceil(256) as u32, 1);
    let mut one = |x: &[f32]| -> Res<Vec<f32>> { unsafe {
        let (mut cur, mut other) = (b0.ptr + off, b1.ptr + off);
        let (mut n, mut t) = (x.len(), x.len() / cin0);
        cu::memcpy_htod_async(cur, x, c.stream).map_err(derr)?;
        for op in ops {
            match op {
                DacOp::Conv(v, s) => {
                    let (w, b, cin, cout, k, dil) = v.parts();
                    // `Conv::apply_strided`: this many zero rows before the first
                    let ahead = (k - 1) * dil + 1;
                    if ahead < *s || t % s != 0 {
                        return Err(format!("a convolution of {ahead} rows, {s} apart, over {t}"));
                    }
                    let (wp, bp) = (put(w)?, put(b)?);
                    let left = (ahead - s) * cin;
                    t /= s;
                    if left > 0 {
                        cs::cuMemsetD32Async(cur - (left * 4) as u64, 0, left, c.stream).result().map_err(derr)?;
                    }
                    let (n64, c_i) = ((t * cout) as u64, cout as i32);
                    c.launch(bias, grid(t * cout), 256, 0, kargs!(other, bp, n64, c_i))?;
                    for j in 0..k {
                        let from = cur - (left * 4) as u64 + (j * dil * cin * 4) as u64;
                        c.gemm(true, false, cout, t, cin, 1.0, wp + (j * cin * 4) as u64, k * cin, from, s * cin, 1.0, other, cout, Gemm::F32)?;
                    }
                    std::mem::swap(&mut cur, &mut other);
                    n = t * cout;
                }
                DacOp::ConvT(v) => {
                    let (w, b, cin, cout, k, s) = v.parts();
                    let (wp, bp) = (put(w)?, put(b)?);
                    c.gemm(true, false, cout * k, t, cin, 1.0, wp, cin, cur, cin, 0.0, rawb.ptr, cout * k, Gemm::F32)?;
                    t *= s;
                    n = t * cout;
                    let (n64, c_i, k_i, s_i) = (n as u64, cout as i32, k as i32, s as i32);
                    c.launch(ola, grid(n), 256, 0, kargs!(rawb.ptr, other, bp, n64, c_i, k_i, s_i))?;
                    std::mem::swap(&mut cur, &mut other);
                }
                DacOp::Snake(v) => {
                    let (a, inv_b) = v.parts();
                    let (ap, bp) = (put(a)?, put(inv_b)?);
                    let (n64, c_i) = (n as u64, a.len() as i32);
                    c.launch(snake, grid(n), 256, 0, kargs!(cur, other, ap, bp, n64, c_i))?;
                    std::mem::swap(&mut cur, &mut other);
                }
                DacOp::Keep => cu::memcpy_dtod_async(kept.ptr, cur, n * 4, c.stream).map_err(derr)?,
                DacOp::Add => {
                    let n64 = n as u64;
                    c.launch(add, grid(n), 256, 0, kargs!(cur, kept.ptr, n64))?;
                }
            }
        }
        let mut y = vec![0f32; n];
        cu::memcpy_dtoh_async(y.as_mut_slice(), cur, c.stream).map_err(derr)?;
        c.sync()?;
        Ok(y)
    } };
    parts.iter().map(|x| one(x)).collect()
}
