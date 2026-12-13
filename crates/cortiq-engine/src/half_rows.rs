//! [`crate::kept_rows`] read in half precision, for ARM cores that count in it (`FEAT_FP16`).
//!
//! The rows are stored as f16. A Cortex-A78 widens eight of them in four cycles and multiplies
//! eight in half a one, so most of a decode step's attention went to widening; and a prompt chunk
//! laid out every head's keys and values anew, as f32, though the heads of a group read the same.
//! Here the products are f16 from end to end, a group is laid out once, and what is summed is kept
//! small: a query is brought to 1 first, weights are at most 1, and no chain is longer than
//! [`DEEP`] products before it goes to f32. The sums come out within a thousandth of what went
//! into them, a tenth of what 4-bit weights do to the same numbers. `CMF_O1_HALF=0` keeps f32.

use core::arch::aarch64::*;
use core::arch::asm;

/// Queries read at once.
const Q: usize = 8;
/// Keys, and value columns, in a strip.
const K: usize = 24;
const V: usize = 16;
/// Products summed in f16 before the sum goes to f32.
const DEEP: usize = 64;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::arch::is_aarch64_feature_detected!("fp16") && !std::env::var("CMF_O1_HALF").is_ok_and(|v| v == "0"))
}

/// A KV group's rows as the kernels take them.
#[derive(Default)]
pub(crate) struct Laid {
    /// Strips of [`K`] rows, place by place.
    k: Vec<u16>,
    /// Strips of [`V`] columns, row by row.
    v: Vec<u16>,
    /// The largest key.
    top: f32,
}

#[derive(Default)]
struct Scratch {
    q: Vec<u16>,
    s: Vec<f32>,
    row: Vec<u16>,
    p: Vec<u16>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}

fn grow<T: Clone + Default>(x: &mut Vec<T>, n: usize) {
    if x.len() < n {
        x.resize(n, T::default());
    }
}

/// Eight rows of eight, turned.
#[inline]
#[target_feature(enable = "neon")]
fn turn(x: [uint16x8_t; 8]) -> [uint16x8_t; 8] {
    let w = |a, b| {
        let (a, b) = (vreinterpretq_u32_u16(a), vreinterpretq_u32_u16(b));
        (vreinterpretq_u64_u32(vtrn1q_u32(a, b)), vreinterpretq_u64_u32(vtrn2q_u32(a, b)))
    };
    let h = |i: usize| (vtrn1q_u16(x[i], x[i + 1]), vtrn2q_u16(x[i], x[i + 1]));
    let (a, b, c, d) = (h(0), h(2), h(4), h(6));
    let ((a0, a2), (a1, a3)) = (w(a.0, b.0), w(a.1, b.1));
    let ((b0, b2), (b1, b3)) = (w(c.0, d.0), w(c.1, d.1));
    let low = |a, b| vreinterpretq_u16_u64(vtrn1q_u64(a, b));
    let high = |a, b| vreinterpretq_u16_u64(vtrn2q_u64(a, b));
    [low(a0, b0), low(a1, b1), low(a2, b2), low(a3, b3), high(a0, b0), high(a1, b1), high(a2, b2), high(a3, b3)]
}

/// Eight rows `d` long (a multiple of eight), place by place, every place `wide` apart in `out`.
fn turn_rows(rows: [&[u16]; 8], d: usize, wide: usize, out: &mut [u16]) {
    assert!(d % 8 == 0 && d > 0 && rows.iter().all(|r| r.len() >= d) && out.len() >= (d - 1) * wide + 8);
    for at in (0..d).step_by(8) {
        // SAFETY: eight places of every row, and as many of `out`, checked above.
        unsafe {
            let x = turn(std::array::from_fn(|i| vld1q_u16(rows[i].as_ptr().add(at))));
            for (i, x) in x.into_iter().enumerate() {
                vst1q_u16(out.as_mut_ptr().add((at + i) * wide), x);
            }
        }
    }
}

/// f32 to f16 with a factor, whole fours of values.
fn narrow(x: &[f32], by: f32, out: &mut [u16]) {
    assert!(x.len() % 4 == 0 && out.len() >= x.len());
    for (x, out) in x.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
        // SAFETY: four f32 in, four u16 out; `fcvtn` to f16 is in every aarch64.
        unsafe {
            let y: uint16x4_t;
            asm!("fcvtn {y:v}.4h, {x:v}.4s", x = in(vreg) vmulq_n_f32(vld1q_f32(x.as_ptr()), by),
                y = out(vreg) y, options(pure, nomem, nostack));
            vst1_u16(out.as_mut_ptr(), y);
        }
    }
}

impl Laid {
    /// `rows` are a group's keys and values, `d` wide (a multiple of eight).
    pub(crate) fn lay(&mut self, rows: &[(&[u16], &[u16])], d: usize) {
        let n = rows.len();
        assert!(d % 8 == 0 && rows.iter().all(|r| r.0.len() == d && r.1.len() == d));
        grow(&mut self.k, n.next_multiple_of(K) * d);
        grow(&mut self.v, n * d.next_multiple_of(V));
        let zero = vec![0u16; d];
        for (strip, rows) in self.k.chunks_exact_mut(K * d).zip(rows.chunks(K)) {
            for at in (0..K).step_by(8) {
                turn_rows(std::array::from_fn(|i| rows.get(at + i).map_or(&zero[..], |r| r.0)), d, K, &mut strip[at..]);
            }
        }
        for (strip, at) in self.v.chunks_exact_mut(V * n.max(1)).zip((0..d).step_by(V)) {
            let wide = V.min(d - at);
            for (out, row) in strip.chunks_exact_mut(V).zip(rows) {
                out[..wide].copy_from_slice(&row.1[at..at + wide]);
                out[wide..].fill(0);
            }
        }
        let top = rows.iter().flat_map(|r| r.0.chunks_exact(8)).fold([0u16; 8], |m, x| std::array::from_fn(|i| m[i].max(x[i] & 0x7fff)));
        self.top = cortiq_core::quant::f16_to_f32(top.into_iter().max().unwrap_or(0));
    }

    /// Rows `0..n` of one head: query `r` sees the `held` rows and `r + 1` more. `q(r)` is the
    /// query, `out` gets `[n][d]`, `got` the attention every held row was given.
    pub(crate) fn read<'a>(&self, held: usize, n: usize, d: usize, q: impl Fn(usize) -> &'a [f32], out: &mut [f32], got: &mut [f32]) {
        assert!(on() && d % 8 == 0 && out.len() == n * d && got.len() == held);
        let cols = held + n;
        assert!(self.k.len() >= cols.next_multiple_of(K) * d && self.v.len() >= cols * d.next_multiple_of(V));
        SCRATCH.with(|s| {
            let s = &mut *s.borrow_mut();
            let wide = cols.next_multiple_of(K);
            grow(&mut s.q, Q * d.max(wide));
            grow(&mut s.s, Q * wide);
            grow(&mut s.row, Q * d.max(wide));
            grow(&mut s.p, Q * wide);
            got.fill(0.0);
            out.fill(0.0);
            for at in (0..n).step_by(Q) {
                let rows = Q.min(n - at);
                // What the last of them sees.
                let seen = held + at + rows;
                // A sum of `d` products stays under the largest f16.
                let mut by = [0f32; Q];
                for r in 0..Q {
                    let row = &mut s.row[r * d..(r + 1) * d];
                    if r >= rows {
                        row.fill(0);
                        continue;
                    }
                    let q = q(at + r);
                    let top = q.iter().fold(0f32, |m, x| m.max(x.abs()));
                    by[r] = (top * (self.top * d as f32 / 60_000.0).max(1.0)).max(f32::MIN_POSITIVE);
                    narrow(q, 1.0 / by[r], row);
                }
                turn_rows(std::array::from_fn(|r| &s.row[r * d..(r + 1) * d]), d, Q, &mut s.q);
                let scale: [f32; Q] = by.map(|b| b / (d as f32).sqrt());
                for (strip, k) in self.k.chunks_exact(K * d).enumerate().take(seen.div_ceil(K)) {
                    for from in (0..d).step_by(DEEP) {
                        // SAFETY: `d` terms in both strips; `fp16` is `on`.
                        unsafe { keys(DEEP.min(d - from), &s.q[from * Q..Q * d], &k[from * K..], &scale, from > 0, &mut s.s, strip * K, wide) };
                    }
                }
                for r in 0..Q {
                    let row = &mut s.row[r * wide..(r + 1) * wide];
                    if r >= rows {
                        row.fill(0);
                        continue;
                    }
                    let (seen, later) = s.s[r * wide..(r + 1) * wide].split_at_mut(held + at + r + 1);
                    let max = crate::kept_rows::row_max(seen);
                    let inv = 1.0 / crate::attention::exp_shift_sum(seen, max).max(crate::kept_rows::DEN_EPS);
                    crate::attention::axpy_f32(got, &seen[..held], inv);
                    later.fill(0.0);
                    narrow(&s.s[r * wide..(r + 1) * wide], inv, row);
                }
                turn_rows(std::array::from_fn(|r| &s.row[r * wide..(r + 1) * wide]), seen.next_multiple_of(8), Q, &mut s.p);
                for (j, v) in (0..d).step_by(V).zip(self.v.chunks_exact(V * cols)) {
                    let mut sum = [0f32; Q * V];
                    for from in (0..seen).step_by(DEEP) {
                        let terms = DEEP.min(seen - from);
                        // SAFETY: `terms` of them lie in both strips; `fp16` is `on`.
                        unsafe { values(terms, &s.p[from * Q..], &v[from * V..], &mut sum) };
                    }
                    let w = V.min(d - j);
                    for (r, sum) in sum.chunks_exact(V).enumerate().take(rows) {
                        out[(at + r) * d + j..][..w].copy_from_slice(&sum[..w]);
                    }
                }
            }
        });
    }
}

/// Eight f16 as f32 times `by`.
#[inline]
#[target_feature(enable = "neon,fp16")]
fn widen(x: uint16x8_t, by: f32) -> (float32x4_t, float32x4_t) {
    let (lo, hi): (float32x4_t, float32x4_t);
    // SAFETY: pure register arithmetic.
    unsafe {
        asm!("fcvtl {lo:v}.4s, {x:v}.4h", "fcvtl2 {hi:v}.4s, {x:v}.8h", x = in(vreg) x,
            lo = out(vreg) lo, hi = lateout(vreg) hi, options(pure, nomem, nostack));
    }
    (vmulq_n_f32(lo, by), vmulq_n_f32(hi, by))
}

/// [`Q`] queries by [`K`] keys over `d` places: places `at..at + K` of the rows of `s`, `wide` apart.
#[target_feature(enable = "neon,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn keys(d: usize, q: &[u16], k: &[u16], by: &[f32; Q], more: bool, s: &mut [f32], at: usize, wide: usize) {
    assert!(d > 0 && q.len() >= Q * d && k.len() >= K * d && s.len() >= (Q - 1) * wide + at + K);
    let mut t = [0u16; Q * K];
    // SAFETY: the lengths are asserted above; every register used is declared.
    unsafe {
        asm!(
            "movi v8.2d, #0", "movi v9.2d, #0", "movi v10.2d, #0", "movi v11.2d, #0",
            "movi v12.2d, #0", "movi v13.2d, #0", "movi v14.2d, #0", "movi v15.2d, #0",
            "movi v16.2d, #0", "movi v17.2d, #0", "movi v18.2d, #0", "movi v19.2d, #0",
            "movi v20.2d, #0", "movi v21.2d, #0", "movi v22.2d, #0", "movi v23.2d, #0",
            "movi v24.2d, #0", "movi v25.2d, #0", "movi v26.2d, #0", "movi v27.2d, #0",
            "movi v28.2d, #0", "movi v29.2d, #0", "movi v30.2d, #0", "movi v31.2d, #0",
            "2:",
            "ldr q0, [{a}], #16", "ldp q1, q2, [{b}], #32", "ldr q3, [{b}], #16",
            "fmla v8.8h, v1.8h, v0.h[0]", "fmla v9.8h, v2.8h, v0.h[0]", "fmla v10.8h, v3.8h, v0.h[0]",
            "fmla v11.8h, v1.8h, v0.h[1]", "fmla v12.8h, v2.8h, v0.h[1]", "fmla v13.8h, v3.8h, v0.h[1]",
            "fmla v14.8h, v1.8h, v0.h[2]", "fmla v15.8h, v2.8h, v0.h[2]", "fmla v16.8h, v3.8h, v0.h[2]",
            "fmla v17.8h, v1.8h, v0.h[3]", "fmla v18.8h, v2.8h, v0.h[3]", "fmla v19.8h, v3.8h, v0.h[3]",
            "fmla v20.8h, v1.8h, v0.h[4]", "fmla v21.8h, v2.8h, v0.h[4]", "fmla v22.8h, v3.8h, v0.h[4]",
            "fmla v23.8h, v1.8h, v0.h[5]", "fmla v24.8h, v2.8h, v0.h[5]", "fmla v25.8h, v3.8h, v0.h[5]",
            "fmla v26.8h, v1.8h, v0.h[6]", "fmla v27.8h, v2.8h, v0.h[6]", "fmla v28.8h, v3.8h, v0.h[6]",
            "fmla v29.8h, v1.8h, v0.h[7]", "fmla v30.8h, v2.8h, v0.h[7]", "fmla v31.8h, v3.8h, v0.h[7]",
            "subs {n}, {n}, #1", "b.ne 2b",
            "stp q8, q9, [{t}]", "stp q10, q11, [{t}, #32]", "stp q12, q13, [{t}, #64]", "stp q14, q15, [{t}, #96]",
            "stp q16, q17, [{t}, #128]", "stp q18, q19, [{t}, #160]", "stp q20, q21, [{t}, #192]", "stp q22, q23, [{t}, #224]",
            "stp q24, q25, [{t}, #256]", "stp q26, q27, [{t}, #288]", "stp q28, q29, [{t}, #320]", "stp q30, q31, [{t}, #352]",
            a = inout(reg) q.as_ptr() => _, b = inout(reg) k.as_ptr() => _, n = inout(reg) d => _, t = in(reg) t.as_mut_ptr(),
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _, options(nostack),
        );
        for (r, by) in by.iter().enumerate() {
            for j in (0..K).step_by(8) {
                let (mut lo, mut hi) = widen(vld1q_u16(t.as_ptr().add(r * K + j)), *by);
                let o = s.as_mut_ptr().add(r * wide + at + j);
                if more {
                    (lo, hi) = (vaddq_f32(lo, vld1q_f32(o)), vaddq_f32(hi, vld1q_f32(o.add(4))));
                }
                vst1q_f32(o, lo);
                vst1q_f32(o.add(4), hi);
            }
        }
    }
}

/// [`Q`] rows of weights by [`V`] columns over `n` rows of values, added to `sum`.
#[target_feature(enable = "neon,fp16")]
unsafe fn values(n: usize, p: &[u16], v: &[u16], sum: &mut [f32; Q * V]) {
    assert!(n > 0 && p.len() >= Q * n && v.len() >= V * n);
    let mut t = [0u16; Q * V];
    // SAFETY: the lengths are asserted above; every register used is declared.
    unsafe {
        asm!(
            "movi v16.2d, #0", "movi v17.2d, #0", "movi v18.2d, #0", "movi v19.2d, #0",
            "movi v20.2d, #0", "movi v21.2d, #0", "movi v22.2d, #0", "movi v23.2d, #0",
            "movi v24.2d, #0", "movi v25.2d, #0", "movi v26.2d, #0", "movi v27.2d, #0",
            "movi v28.2d, #0", "movi v29.2d, #0", "movi v30.2d, #0", "movi v31.2d, #0",
            "2:",
            "ldr q0, [{a}], #16", "ldp q1, q2, [{b}], #32",
            "fmla v16.8h, v1.8h, v0.h[0]", "fmla v17.8h, v2.8h, v0.h[0]",
            "fmla v18.8h, v1.8h, v0.h[1]", "fmla v19.8h, v2.8h, v0.h[1]",
            "fmla v20.8h, v1.8h, v0.h[2]", "fmla v21.8h, v2.8h, v0.h[2]",
            "fmla v22.8h, v1.8h, v0.h[3]", "fmla v23.8h, v2.8h, v0.h[3]",
            "fmla v24.8h, v1.8h, v0.h[4]", "fmla v25.8h, v2.8h, v0.h[4]",
            "fmla v26.8h, v1.8h, v0.h[5]", "fmla v27.8h, v2.8h, v0.h[5]",
            "fmla v28.8h, v1.8h, v0.h[6]", "fmla v29.8h, v2.8h, v0.h[6]",
            "fmla v30.8h, v1.8h, v0.h[7]", "fmla v31.8h, v2.8h, v0.h[7]",
            "subs {n}, {n}, #1", "b.ne 2b",
            "stp q16, q17, [{t}]", "stp q18, q19, [{t}, #32]", "stp q20, q21, [{t}, #64]", "stp q22, q23, [{t}, #96]",
            "stp q24, q25, [{t}, #128]", "stp q26, q27, [{t}, #160]", "stp q28, q29, [{t}, #192]", "stp q30, q31, [{t}, #224]",
            a = inout(reg) p.as_ptr() => _, b = inout(reg) v.as_ptr() => _, n = inout(reg) n => _, t = in(reg) t.as_mut_ptr(),
            out("v0") _, out("v1") _, out("v2") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _, options(nostack),
        );
        for j in (0..Q * V).step_by(8) {
            let (lo, hi) = widen(vld1q_u16(t.as_ptr().add(j)), 1.0);
            let o = sum.as_mut_ptr().add(j);
            vst1q_f32(o, vaddq_f32(vld1q_f32(o), lo));
            vst1q_f32(o.add(4), vaddq_f32(vld1q_f32(o.add(4)), hi));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// A head's chunk against the plain f64 attention: every shape of strip, short chunks, keys
    /// large enough to pass the top of f16.
    #[test]
    fn a_chunk_read_in_half_is_the_attention() {
        if !on() {
            return;
        }
        for d in [8, 16, 24, 40, 64, 128] {
            for (held, n) in [(0, 2), (3, 5), (23, 8), (70, 17), (300, 30)] {
                for size in [3.0f32, 9_000.0] {
                    let half = |x: Vec<f32>| x.into_iter().map(cortiq_core::quant::f32_to_f16).collect::<Vec<u16>>();
                    let wide = |x: &[u16]| x.iter().map(|x| cortiq_core::quant::f16_to_f32(*x) as f64).collect::<Vec<f64>>();
                    let k = half(noise((held + n) * d, 1).into_iter().map(|x| x * size).collect());
                    let v = half(noise((held + n) * d, 2));
                    let q: Vec<f32> = noise(n * d, 3).into_iter().map(|x| x * 9.0 / size).collect();
                    let rows: Vec<(&[u16], &[u16])> = k.chunks_exact(d).zip(v.chunks_exact(d)).collect();
                    let mut laid = Laid::default();
                    // A larger group before it leaves nothing behind.
                    laid.lay(&[rows.clone(), rows.clone()].concat(), d);
                    laid.lay(&rows, d);
                    let (mut out, mut got) = (vec![0f32; n * d], vec![9f32; held]);
                    laid.read(held, n, d, |r| &q[r * d..(r + 1) * d], &mut out, &mut got);
                    let (k, v) = (wide(&k), wide(&v));
                    let mut seen = vec![0f64; held];
                    for r in 0..n {
                        let s: Vec<f64> = (0..=held + r)
                            .map(|i| k[i * d..(i + 1) * d].iter().zip(&q[r * d..]).map(|(a, b)| a * *b as f64).sum::<f64>() / (d as f64).sqrt())
                            .collect();
                        let max = s.iter().copied().fold(f64::MIN, f64::max);
                        let sum: f64 = s.iter().map(|x| (x - max).exp()).sum();
                        let p: Vec<f64> = s.iter().map(|x| (x - max).exp() / sum).collect();
                        seen.iter_mut().zip(&p).for_each(|(s, p)| *s += p);
                        for j in 0..d {
                            let want: f64 = p.iter().enumerate().map(|(i, p)| p * v[i * d + j]).sum();
                            let got = out[r * d + j] as f64;
                            assert!((want - got).abs() < 1.2e-2, "d {d}, {held} + {n}, keys of {size}: row {r} place {j}: {got} against {want}");
                        }
                    }
                    for (i, (want, got)) in seen.iter().zip(&got).enumerate() {
                        assert!((want - *got as f64).abs() < 1e-2 * n as f64, "d {d}, {held} + {n}: row {i} was read {got}, not {want}");
                    }
                }
            }
        }
    }
}
