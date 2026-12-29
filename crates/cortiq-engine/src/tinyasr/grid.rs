//! Products with the packs' own weights, in integers.
//!
//! The encoder's matrices are 4-bit codes with a scale for every 64 of them.
//! Instead of widening them to floats, a frame is rounded to 8 bits (a step
//! and a zero of its own) and the dot product of each group is taken in
//! integers; only the 64-wide partial sums meet a float scale. The codes are
//! laid out for the instruction at hand — `smopa` on an M4's matrix unit,
//! `smmla` / `sdot` on ARM, `vpdpbusd` on AVX-512, `vpmaddubsw` on AVX2 — in blocks of a few rows,
//! every group preceded by its scales.

use super::pack::{Codes, Data, Tensor};
use crate::gigaam::ops::{self, Shared, par};
use crate::pool::Pool;
use crate::qtensor::sgemm_public;
use cortiq_core::quant::f16_to_f32;
use std::sync::OnceLock;

/// Weights under one scale.
const G: usize = 64;
/// Input rows and output rows of the largest tile (the matrix unit keeps its own).
const N: usize = 8;
const R: usize = 16;
/// Partial sums of a tile, `[row of input][row of weights]`.
type Sums = [f32; N * R];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Isa {
    Plain,
    #[cfg(target_arch = "aarch64")]
    Dot,
    #[cfg(target_arch = "aarch64")]
    I8mm,
    #[cfg(target_arch = "aarch64")]
    Sme,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Vnni,
}

impl Isa {
    pub(crate) fn best() -> Self {
        static BEST: OnceLock<Isa> = OnceLock::new();
        *BEST.get_or_init(|| *Self::all().last().unwrap())
    }

    /// The one for products of a few rows: the matrix unit wants 32 at a time.
    pub(crate) fn few() -> Self {
        static FEW: OnceLock<Isa> = OnceLock::new();
        *FEW.get_or_init(|| *Self::all().iter().rfind(|i| i.shape().0 == 8).unwrap())
    }

    /// The matrix unit: one serves a whole cluster of cores, more threads only wait for it.
    fn unit(self) -> bool {
        self.shape().0 == 32
    }

    /// What this processor can run, the fastest last.
    fn all() -> Vec<Self> {
        #[allow(unused_mut)]
        let mut out = vec![Isa::Plain];
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                out.push(Isa::Dot);
            }
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                out.push(Isa::I8mm);
            }
            #[cfg(target_os = "macos")]
            if arm::sysctl(c"hw.optional.arm.FEAT_SME2") == 1 && arm::sysctl(c"hw.optional.arm.sme_max_svl_b") == 64 {
                out.push(Isa::Sme);
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                out.push(Isa::Avx2);
            }
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vnni") {
                out.push(Isa::Vnni);
            }
        }
        out
    }

    /// Input rows of a tile, rows of a block and neighbouring columns kept together.
    fn shape(self) -> (usize, usize, usize) {
        match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => (8, 8, 4),
            #[cfg(target_arch = "x86_64")]
            Isa::Vnni => (8, 16, 4),
            #[cfg(target_arch = "aarch64")]
            Isa::I8mm => (8, 8, 8),
            #[cfg(target_arch = "aarch64")]
            Isa::Sme => (32, 16, 4),
            _ => (8, 4, 8),
        }
    }

    /// Codes a frame value can take: all 8 bits, or 7 where a sum of two 8-bit products would overflow.
    fn top(self, bits: u8) -> i32 {
        match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 if bits > 4 => 127,
            _ => {
                let _ = bits;
                255
            }
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 64]);

/// A matrix laid out for [`Grid::mul`].
pub(crate) struct Grid {
    pub rows: usize,
    pub cols: usize,
    bits: u8,
    isa: Isa,
    /// per block of `r` rows and group of columns: `r` float scales, `r × 64` codes
    data: Vec<Line>,
    /// what a zero shifted by one adds to a row: Σ scale·code
    carry: Vec<f32>,
}

impl Grid {
    fn with(c: &Codes, isa: Isa) -> Self {
        let (_, r, k) = isa.shape();
        let groups = c.cols.div_ceil(G);
        let (own, size) = (c.groups(), r * (4 + G));
        let blocks = c.rows.div_ceil(r);
        let mut data = vec![Line([0; 64]); (blocks * groups * size).div_ceil(64)];
        // SAFETY: plain bytes, exactly the vector's storage.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), data.len() * 64) };
        let mut carry = vec![0f32; blocks * r];
        for row in 0..c.rows {
            let codes = &c.q[row * c.cols..(row + 1) * c.cols];
            for g in 0..groups {
                let at = (row / r * groups + g) * size;
                let s = f16_to_f32(c.scale[row * own + g * G / c.group]);
                bytes[at + row % r * 4..][..4].copy_from_slice(&s.to_ne_bytes());
                let mut sum = 0i32;
                for (i, part) in codes[g * G..((g + 1) * G).min(c.cols)].chunks(k).enumerate() {
                    let to = at + r * 4 + i * r * k + row % r * k;
                    for (b, q) in bytes[to..].iter_mut().zip(part) {
                        *b = *q as u8;
                        sum += *q as i32;
                    }
                }
                carry[row] += s * sum as f32;
            }
        }
        Self { rows: c.rows, cols: c.cols, bits: c.bits, isa, data, carry }
    }

    /// Scales finer than a group, or cut across it, have no place here.
    pub(crate) fn fits(c: &Codes) -> bool {
        c.group % G == 0 || c.group >= c.cols
    }

    /// `y[n, rows] = x[n, cols]·Wᵀ + b`.
    pub(crate) fn mul(&self, x: &[f32], n: usize, bias: &[f32], y: &mut [f32], pool: Option<&Pool>) {
        debug_assert_eq!((x.len(), y.len()), (n * self.cols, n * self.rows));
        let (nt, r, _) = self.isa.shape();
        let wide = self.cols.div_ceil(G) * G;
        let tiles = n.div_ceil(nt);
        let mut q = vec![Line([0; 64]); tiles * nt * wide / 64];
        let mut steps = vec![(0f32, 0f32); n];
        let (qp, sp) = (Shared(q.as_mut_ptr().cast::<u8>()), Shared(steps.as_mut_ptr()));
        let top = self.isa.top(self.bits);
        par(pool, tiles, if nt == 32 { 1 } else { 4 }, &|a, b| {
            for t in a..b {
                let rows = (n - t * nt).min(nt);
                // SAFETY: tile `t` and its rows belong to this range alone.
                let (q, s) = unsafe { (qp.slice(t * nt * wide, nt * wide), sp.slice(t * nt, rows)) };
                self.round(&x[t * nt * self.cols..(t * nt + rows) * self.cols], wide, top, q, s);
            }
        });
        // SAFETY: plain bytes, exactly the vector's storage.
        let q = unsafe { std::slice::from_raw_parts(q.as_ptr().cast::<u8>(), q.len() * 64) };
        #[cfg(target_arch = "aarch64")]
        if self.isa.unit() {
            return self.on_the_unit(q, &steps, bias, y, pool);
        }
        let yp = Shared(y.as_mut_ptr());
        let blocks = self.rows.div_ceil(r);
        // about 32 KB of codes at a time against all the frames
        let share = (32768 / (r * wide)).clamp(1, blocks);
        let work = |a: usize, b: usize| {
            let mut out = [0f32; N * R];
            for block in a * share..(b * share).min(blocks) {
                let kept = (self.rows - block * r).min(r);
                let carry = &self.carry[block * r..(block + 1) * r];
                let bias = if bias.is_empty() { bias } else { &bias[block * r..block * r + kept] };
                for t in 0..tiles {
                    self.tile(block, &q[t * nt * wide..(t + 1) * nt * wide], (n - t * nt).min(nt), &mut out);
                    for (i, &(step, zero)) in steps[t * nt..].iter().take(nt).enumerate() {
                        // SAFETY: these columns of the row belong to this block alone.
                        let to = unsafe { yp.slice((t * nt + i) * self.rows + block * r, kept) };
                        let from = &out[i * r..(i + 1) * r];
                        match (r, kept == r) {
                            (8, true) => settle::<8>(to, from, carry, step, zero, bias),
                            (16, true) => settle::<16>(to, from, carry, step, zero, bias),
                            _ => {
                                for (k, v) in to.iter_mut().enumerate() {
                                    *v = step * (from[k] - zero * carry[k]) + bias.get(k).copied().unwrap_or(0.0);
                                }
                            }
                        }
                    }
                }
            }
        };
        let jobs = blocks.div_ceil(share);
        match pool {
            Some(p) if jobs > 1 => p.run_rows_grain(jobs, 1, &work),
            _ => work(0, jobs),
        }
    }

    /// The whole product on the matrix unit; the steps and the bias after it, since
    /// the unit and the core wait for each other's writes.
    #[cfg(target_arch = "aarch64")]
    fn on_the_unit(&self, q: &[u8], steps: &[(f32, f32)], bias: &[f32], y: &mut [f32], pool: Option<&Pool>) {
        let (nt, r, _) = self.isa.shape();
        let (n, groups) = (steps.len(), self.cols.div_ceil(G));
        // the accumulator keeps line i of 16 in its slice 4·(i mod 4) + i / 4
        let mut zeros = vec![0f32; n.div_ceil(nt) * nt];
        for (i, s) in steps.iter().enumerate() {
            zeros[i / 16 * 16 + i % 4 * 4 + i % 16 / 4] = s.1;
        }
        for block in 0..self.rows.div_ceil(r) {
            let from = block * r;
            // SAFETY: the block and its carry lie inside the storage, `q` and `zeros` hold whole tiles of `n` rows,
            // and the kernel writes `rows` values of each of the `n` rows of `y`; it runs only where detected.
            unsafe {
                let w = self.data.as_ptr().cast::<u8>().add(block * groups * r * (4 + G));
                arm::mopa(w, q.as_ptr(), groups, n, &zeros, &self.carry[from..from + r], y.as_mut_ptr().add(from), self.rows, (self.rows - from).min(r));
            }
        }
        let yp = Shared(y.as_mut_ptr());
        par(pool, n, 32, &|a, b| {
            for i in a..b {
                // SAFETY: row `i` belongs to this range alone.
                scale_add(unsafe { yp.slice(i * self.rows, self.rows) }, steps[i].0, bias);
            }
        });
    }

    /// Round up to a tile of rows to codes, laid out for [`Self::tile`]; their steps and zeros.
    fn round(&self, x: &[f32], wide: usize, top: i32, q: &mut [u8], steps: &mut [(f32, f32)]) {
        // ARM multiplies signed codes, x86 an unsigned by a signed one
        let base = if cfg!(target_arch = "x86_64") && self.isa != Isa::Plain { 0 } else { -128 };
        let mut line = [0u8; 4096];
        let mut long = Vec::new();
        let row: &mut [u8] = if wide <= line.len() {
            &mut line[..wide]
        } else {
            long.resize(wide, 0);
            &mut long
        };
        let (nt, _, k) = self.isa.shape();
        let step_of = |x: &[f32]| {
            let (lo, hi) = range(x);
            let step = ((hi - lo) / top as f32).max(1e-20);
            (step, base - (lo / step).round() as i32)
        };
        #[cfg(target_arch = "aarch64")]
        if self.isa.unit() {
            let mut four = vec![0u8; 4 * wide];
            for (i, (x, st)) in x.chunks(4 * self.cols).zip(steps.chunks_mut(4)).enumerate() {
                for ((x, st), row) in x.chunks_exact(self.cols).zip(st).zip(four.chunks_exact_mut(wide)) {
                    let (step, zero) = step_of(x);
                    codes(x, 1.0 / step, zero, base, base + top, row);
                    row[self.cols..].fill(zero as u8);
                    *st = (step, zero as f32);
                }
                // rows past the last are read as well: whatever they hold is thrown away
                arm::spread(&four, wide, &mut q[i * 16..]);
            }
            return;
        }
        for (i, (x, st)) in x.chunks_exact(self.cols).zip(steps).enumerate() {
            let (step, zero) = step_of(x);
            codes(x, 1.0 / step, zero, base, base + top, row);
            row[self.cols..].fill(zero as u8);
            *st = (step, zero as f32);
            if k == 4 {
                // x86 takes a row's four columns at a time
                q[i * wide..(i + 1) * wide].copy_from_slice(row);
            } else {
                // ARM: eight columns of two neighbouring rows side by side, four pairs to a tile
                for (c, part) in row.chunks_exact(8).enumerate() {
                    q[c * 8 * nt + i * 8..][..8].copy_from_slice(part);
                }
            }
        }
    }

    /// `out[i][row] = Σ_g scale·Σ code·x` of one block for a tile of rounded rows, the first `few` of them.
    #[inline]
    fn tile(&self, block: usize, q: &[u8], few: usize, out: &mut Sums) {
        let (_, r, _) = self.isa.shape();
        let groups = self.cols.div_ceil(G);
        let size = r * (4 + G);
        // SAFETY: the block lies inside the storage; the kernels read `groups` groups of it and of `q`, and run only where detected.
        unsafe {
            let w = self.data.as_ptr().cast::<u8>().add(block * groups * size);
            match self.isa {
                Isa::Plain => plain(w, q, groups, out),
                #[cfg(target_arch = "aarch64")]
                Isa::Dot => arm::dot(w, q.as_ptr(), groups, few, out),
                #[cfg(target_arch = "aarch64")]
                Isa::I8mm if few <= 2 => arm::mmla_pair(w, q.as_ptr(), groups, out),
                #[cfg(target_arch = "aarch64")]
                Isa::I8mm => arm::mmla(w, q.as_ptr(), groups, out),
                #[cfg(target_arch = "aarch64")]
                Isa::Sme => unreachable!("the matrix unit takes whole products"),
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2 => x86::avx2(w, q.as_ptr(), groups, self.bits, few, out),
                #[cfg(target_arch = "x86_64")]
                Isa::Vnni => x86::vnni(w, q.as_ptr(), groups, few, out),
            }
        }
    }
}

/// A matrix as the host multiplies by it.
pub(crate) enum Body {
    Grid(Grid),
    Wide { w: Vec<f32>, rows: usize, cols: usize },
}

impl Body {
    /// Rows `keep` of a stored matrix, or all of them.
    pub(crate) fn of(t: &Tensor, keep: Option<&[u32]>, isa: Isa) -> Self {
        let rows = t.shape.first().copied().unwrap_or(1).max(1);
        let cols = t.len() / rows;
        let all: Vec<u32>;
        let keep = match keep {
            Some(k) => k,
            None => {
                all = (0..rows as u32).collect();
                &all
            }
        };
        match &t.data {
            Data::Codes(c) if Grid::fits(c) => {
                let own = c.groups();
                let q = keep.iter().flat_map(|r| &c.q[*r as usize * cols..(*r as usize + 1) * cols]).copied().collect();
                let scale = keep.iter().flat_map(|r| &c.scale[*r as usize * own..(*r as usize + 1) * own]).copied().collect();
                Body::Grid(Grid::with(&Codes { bits: c.bits, rows: keep.len(), cols, group: c.group, q, scale }, isa))
            }
            _ => {
                let d = t.floats();
                let w = keep.iter().flat_map(|r| &d[*r as usize * cols..(*r as usize + 1) * cols]).copied().collect();
                Body::Wide { w, rows: keep.len(), cols }
            }
        }
    }

    pub(crate) fn rows(&self) -> usize {
        match self {
            Body::Grid(g) => g.rows,
            Body::Wide { rows, .. } => *rows,
        }
    }

    pub(crate) fn cols(&self) -> usize {
        match self {
            Body::Grid(g) => g.cols,
            Body::Wide { cols, .. } => *cols,
        }
    }

    /// `y[n, rows] = x[n, cols]·Wᵀ + b`; no bias when `b` is empty.
    pub(crate) fn mul(&self, x: &[f32], n: usize, bias: &[f32], y: &mut [f32], pool: Option<&Pool>) {
        match self {
            Body::Grid(g) => g.mul(x, n, bias, y, pool),
            Body::Wide { w, rows, cols } => {
                if n < 5 {
                    ops::dot_rows(w, *cols, x, n, y, *rows);
                } else {
                    sgemm_public(n, *rows, *cols, 1.0, x, *cols, w, *cols, true, y, *rows);
                }
                if !bias.is_empty() {
                    y.chunks_exact_mut(*rows).for_each(|r| ops::axpy(r, 1.0, bias));
                }
            }
        }
    }
}

/// A full block's partial sums as values: `step·(sum − zero·carry) + bias`.
#[inline(always)]
fn settle<const R: usize>(to: &mut [f32], from: &[f32], carry: &[f32], step: f32, zero: f32, bias: &[f32]) {
    let to: &mut [f32; R] = to.try_into().unwrap();
    let (from, carry): (&[f32; R], &[f32; R]) = (from.try_into().unwrap(), carry.try_into().unwrap());
    for k in 0..R {
        to[k] = step * (from[k] - zero * carry[k]);
    }
    if let Ok(bias) = <&[f32; R]>::try_from(bias) {
        for k in 0..R {
            to[k] += bias[k];
        }
    }
}

#[inline(always)]
fn scale_add_body(y: &mut [f32], a: f32, b: &[f32]) {
    if b.is_empty() {
        y.iter_mut().for_each(|y| *y *= a);
    } else {
        y.iter_mut().zip(b).for_each(|(y, b)| *y = *y * a + b);
    }
}
crate::gigaam::ops::simd_fn!(
    /// `y ← a·y + b`, no `b` when it is empty.
    scale_add, scale_add_body, (y: &mut [f32], a: f32, b: &[f32])
);

#[inline(always)]
fn range_body(x: &[f32], out: &mut (f32, f32)) {
    let (mut lo, mut hi) = ([0f32; 16], [0f32; 16]);
    let c = x.chunks_exact(16);
    for &v in c.remainder() {
        lo[0] = if v < lo[0] { v } else { lo[0] };
        hi[0] = if v > hi[0] { v } else { hi[0] };
    }
    for c in c {
        for i in 0..16 {
            lo[i] = if c[i] < lo[i] { c[i] } else { lo[i] };
            hi[i] = if c[i] > hi[i] { c[i] } else { hi[i] };
        }
    }
    *out = (lo.iter().fold(0f32, |a, b| a.min(*b)), hi.iter().fold(0f32, |a, b| a.max(*b)));
}

/// Nearest codes; adding 1.5·2²³ leaves the rounded integer in the low bits.
#[inline(always)]
fn codes_body(x: &[f32], inv: f32, zero: i32, lo: i32, hi: i32, out: &mut [u8]) {
    for (o, v) in out.iter_mut().zip(x) {
        let q = ((v * inv + 12_582_912.0).to_bits() as i32).wrapping_sub(0x4B40_0000).wrapping_add(zero);
        let q = if q < lo { lo } else { q };
        *o = (if q > hi { hi } else { q }) as u8;
    }
}

crate::gigaam::ops::simd_fn!(range_into, range_body, (x: &[f32], out: &mut (f32, f32)));
crate::gigaam::ops::simd_fn!(codes, codes_body, (x: &[f32], inv: f32, zero: i32, lo: i32, hi: i32, out: &mut [u8]));

/// The least and the greatest value, zero included.
fn range(x: &[f32]) -> (f32, f32) {
    let mut out = (0.0, 0.0);
    range_into(x, &mut out);
    out
}

/// The definition, in the ARM layout.
unsafe fn plain(w: *const u8, q: &[u8], groups: usize, out: &mut Sums) {
    const N: usize = 8;
    out[..4 * N].fill(0.0);
    for g in 0..groups {
        // SAFETY: the caller passes `groups` groups of 4 × 68 bytes.
        let block = unsafe { std::slice::from_raw_parts(w.add(g * 272), 272) };
        for r in 0..4 {
            let s = f32::from_ne_bytes(block[r * 4..r * 4 + 4].try_into().unwrap());
            for i in 0..N {
                let mut sum = 0i32;
                for c in 0..8 {
                    let (a, b) = (&block[16 + c * 32 + r * 8..][..8], &q[(g * 8 + c) * 8 * N + i * 8..][..8]);
                    sum += a.iter().zip(b).map(|(a, b)| (*a as i8) as i32 * (*b as i8) as i32).sum::<i32>();
                }
                out[i * 4 + r] += s * sum as f32;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::Sums;
    use core::arch::aarch64::*;
    use core::arch::asm;

    /// Eight rows against eight frames, both in pairs: sixteen `[r0x0 r0x1 r1x0 r1x1]`.
    #[target_feature(enable = "neon,i8mm")]
    pub(super) unsafe fn mmla(w: *const u8, q: *const u8, groups: usize, out: &mut Sums) {
        // SAFETY: the caller passes `groups` groups of codes and frames.
        unsafe {
            let mut sum = [[vdupq_n_f32(0.0); 4]; 4];
            for g in 0..groups {
                let w = w.add(g * 544);
                let q = q.add(g * 512);
                let z = vdupq_n_s32(0);
                let (mut a0, mut a1, mut a2, mut a3, mut b0, mut b1, mut b2, mut b3) = (z, z, z, z, z, z, z, z);
                let (mut c0, mut c1, mut c2, mut c3, mut d0, mut d1, mut d2, mut d3) = (z, z, z, z, z, z, z, z);
                for c in 0..8 {
                    let (w, x) = (w.add(32 + c * 64), q.add(c * 64));
                    let (wa, wb, wc, wd) = (vld1q_u8(w), vld1q_u8(w.add(16)), vld1q_u8(w.add(32)), vld1q_u8(w.add(48)));
                    let (x0, x1, x2, x3) = (vld1q_u8(x), vld1q_u8(x.add(16)), vld1q_u8(x.add(32)), vld1q_u8(x.add(48)));
                    asm!(
                        "smmla {a0:v}.4s, {wa:v}.16b, {x0:v}.16b",
                        "smmla {a1:v}.4s, {wa:v}.16b, {x1:v}.16b",
                        "smmla {a2:v}.4s, {wa:v}.16b, {x2:v}.16b",
                        "smmla {a3:v}.4s, {wa:v}.16b, {x3:v}.16b",
                        "smmla {b0:v}.4s, {wb:v}.16b, {x0:v}.16b",
                        "smmla {b1:v}.4s, {wb:v}.16b, {x1:v}.16b",
                        "smmla {b2:v}.4s, {wb:v}.16b, {x2:v}.16b",
                        "smmla {b3:v}.4s, {wb:v}.16b, {x3:v}.16b",
                        "smmla {c0:v}.4s, {wc:v}.16b, {x0:v}.16b",
                        "smmla {c1:v}.4s, {wc:v}.16b, {x1:v}.16b",
                        "smmla {c2:v}.4s, {wc:v}.16b, {x2:v}.16b",
                        "smmla {c3:v}.4s, {wc:v}.16b, {x3:v}.16b",
                        "smmla {d0:v}.4s, {wd:v}.16b, {x0:v}.16b",
                        "smmla {d1:v}.4s, {wd:v}.16b, {x1:v}.16b",
                        "smmla {d2:v}.4s, {wd:v}.16b, {x2:v}.16b",
                        "smmla {d3:v}.4s, {wd:v}.16b, {x3:v}.16b",
                        a0 = inout(vreg) a0, a1 = inout(vreg) a1, a2 = inout(vreg) a2, a3 = inout(vreg) a3,
                        b0 = inout(vreg) b0, b1 = inout(vreg) b1, b2 = inout(vreg) b2, b3 = inout(vreg) b3,
                        c0 = inout(vreg) c0, c1 = inout(vreg) c1, c2 = inout(vreg) c2, c3 = inout(vreg) c3,
                        d0 = inout(vreg) d0, d1 = inout(vreg) d1, d2 = inout(vreg) d2, d3 = inout(vreg) d3,
                        wa = in(vreg) wa, wb = in(vreg) wb, wc = in(vreg) wc, wd = in(vreg) wd,
                        x0 = in(vreg) x0, x1 = in(vreg) x1, x2 = in(vreg) x2, x3 = in(vreg) x3,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }
                let (s, t) = (vld1q_f32(w.cast()), vld1q_f32(w.add(16).cast()));
                // written out: an iterator here costs calls in a build without LTO
                macro_rules! add {
                    ($r:literal, $s:expr, $($i:literal $a:ident),*) => {
                        let s = $s;
                        $(sum[$r][$i] = vfmaq_f32(sum[$r][$i], vcvtq_f32_s32($a), s);)*
                    };
                }
                add!(0, vzip1q_f32(s, s), 0 a0, 1 a1, 2 a2, 3 a3);
                add!(1, vzip2q_f32(s, s), 0 b0, 1 b1, 2 b2, 3 b3);
                add!(2, vzip1q_f32(t, t), 0 c0, 1 c1, 2 c2, 3 c3);
                add!(3, vzip2q_f32(t, t), 0 d0, 1 d1, 2 d2, 3 d3);
            }
            for i in 0..4 {
                let (a, b, c, d) = (sum[0][i], sum[1][i], sum[2][i], sum[3][i]);
                let to = out.as_mut_ptr().add(16 * i);
                // [r0x0 r0x1 r1x0 r1x1], [r2x0 r2x1 r3x0 r3x1] → rows 0–3 of the first frame, then of the second
                vst1q_f32(to, vuzp1q_f32(a, b));
                vst1q_f32(to.add(4), vuzp1q_f32(c, d));
                vst1q_f32(to.add(8), vuzp2q_f32(a, b));
                vst1q_f32(to.add(12), vuzp2q_f32(c, d));
            }
        }
    }

    /// The same for the first two frames alone.
    #[target_feature(enable = "neon,i8mm")]
    pub(super) unsafe fn mmla_pair(w: *const u8, q: *const u8, groups: usize, out: &mut Sums) {
        // SAFETY: the caller passes `groups` groups of codes and frames.
        unsafe {
            let mut sum = [vdupq_n_f32(0.0); 4];
            for g in 0..groups {
                let (w, q) = (w.add(g * 544), q.add(g * 512));
                let z = vdupq_n_s32(0);
                let (mut a, mut b, mut c, mut d) = (z, z, z, z);
                for k in 0..8 {
                    let (w, x) = (w.add(32 + k * 64), vld1q_u8(q.add(k * 64)));
                    let (wa, wb, wc, wd) = (vld1q_u8(w), vld1q_u8(w.add(16)), vld1q_u8(w.add(32)), vld1q_u8(w.add(48)));
                    asm!(
                        "smmla {a:v}.4s, {wa:v}.16b, {x:v}.16b",
                        "smmla {b:v}.4s, {wb:v}.16b, {x:v}.16b",
                        "smmla {c:v}.4s, {wc:v}.16b, {x:v}.16b",
                        "smmla {d:v}.4s, {wd:v}.16b, {x:v}.16b",
                        a = inout(vreg) a, b = inout(vreg) b, c = inout(vreg) c, d = inout(vreg) d,
                        wa = in(vreg) wa, wb = in(vreg) wb, wc = in(vreg) wc, wd = in(vreg) wd, x = in(vreg) x,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }
                let (s, t) = (vld1q_f32(w.cast()), vld1q_f32(w.add(16).cast()));
                sum[0] = vfmaq_f32(sum[0], vcvtq_f32_s32(a), vzip1q_f32(s, s));
                sum[1] = vfmaq_f32(sum[1], vcvtq_f32_s32(b), vzip2q_f32(s, s));
                sum[2] = vfmaq_f32(sum[2], vcvtq_f32_s32(c), vzip1q_f32(t, t));
                sum[3] = vfmaq_f32(sum[3], vcvtq_f32_s32(d), vzip2q_f32(t, t));
            }
            let to = out.as_mut_ptr();
            vst1q_f32(to, vuzp1q_f32(sum[0], sum[1]));
            vst1q_f32(to.add(4), vuzp1q_f32(sum[2], sum[3]));
            vst1q_f32(to.add(8), vuzp2q_f32(sum[0], sum[1]));
            vst1q_f32(to.add(12), vuzp2q_f32(sum[2], sum[3]));
        }
    }

    /// Four rows of `wide` codes (whole groups) to where the matrix unit reads
    /// them: four columns of each of 32 rows together, these four from `q`.
    pub(super) fn spread(rows: &[u8], wide: usize, q: &mut [u8]) {
        assert!(wide % 16 == 0 && rows.len() == 4 * wide && q.len() + 128 >= wide * 32 + 16);
        for c in (0..wide).step_by(16) {
            // SAFETY: the four loads and the four stores of 16 bytes stay inside the slices checked above.
            unsafe {
                let at = |r: usize| vreinterpretq_u32_u8(vld1q_u8(rows.as_ptr().add(r * wide + c)));
                let (a, b, d, e) = (at(0), at(1), at(2), at(3));
                let (ab0, ab1, de0, de1) = (vtrn1q_u32(a, b), vtrn2q_u32(a, b), vtrn1q_u32(d, e), vtrn2q_u32(d, e));
                let pair = |x, y, hi: bool| {
                    let (x, y) = (vreinterpretq_u64_u32(x), vreinterpretq_u64_u32(y));
                    vreinterpretq_u8_u64(if hi { vtrn2q_u64(x, y) } else { vtrn1q_u64(x, y) })
                };
                let to = q.as_mut_ptr().add(c * 32);
                vst1q_u8(to, pair(ab0, de0, false));
                vst1q_u8(to.add(128), pair(ab1, de1, false));
                vst1q_u8(to.add(256), pair(ab0, de0, true));
                vst1q_u8(to.add(384), pair(ab1, de1, true));
            }
        }
    }

    /// A block of 16 rows against `n` frames, 32 at a time, on the matrix unit
    /// (64-byte vectors). The integers of a group gather in tiles 0 and 1, a
    /// `smopa` taking four columns of 16 rows and 16 frames; the partial sums
    /// in values stay on the unit too, in tiles 2 and 3 (lines 2 and 3 of
    /// every four, which `fmla za.s[…, vgx4]` reaches four at a time), since
    /// plain vector arithmetic is slow there. `y[i][row] = Σ − zero·carry`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn mopa(w: *const u8, q: *const u8, groups: usize, n: usize, zeros: &[f32], carry: &[f32], y: *mut f32, stride: usize, kept: usize) {
        debug_assert!(zeros.len() == n.div_ceil(32) * 32 && carry.len() == 16 && kept <= 16);
        let mut spare = [0f32; 16];
        // four columns of 16 rows and 32 frames, twice
        macro_rules! columns {
            ($w0:literal, $w1:literal, $q0:literal, $q1:literal, $q2:literal, $q3:literal) => {
                concat!(
                    "smopa za0.s, p0/m, p0/m, ", $q0, ".b, ", $w0, ".b\n",
                    "smopa za1.s, p0/m, p0/m, ", $q1, ".b, ", $w0, ".b\n",
                    "smopa za0.s, p0/m, p0/m, ", $q2, ".b, ", $w1, ".b\n",
                    "smopa za1.s, p0/m, p0/m, ", $q3, ".b, ", $w1, ".b"
                )
            };
        }
        // a line of sums to its row; past the last frame, to the spare one
        macro_rules! line {
            ($tile:literal, $at:literal) => {
                concat!("cmp {left}, #0\ncsel {p}, {y}, {spare}, gt\nst1w {{", $tile, "h.s[", $at, ", 0]}}, p1, [{p}]\nadd {y}, {y}, {stride}\nsub {left}, {left}, #1")
            };
        }
        // SAFETY: the caller passes whole tiles and has checked for SME2 with
        // 64-byte vectors. The block enters and leaves streaming mode itself,
        // which spoils every vector and predicate register; nothing outside
        // it holds state in ZA.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.b",
                "ptrue pn8.b",
                "whilelt p1.s, xzr, {kept}",
                "ld1w {{z31.s}}, p0/z, [{carry}]",
                "2:",
                "zero {{za}}",
                "ld1w {{z0.s}}, p0/z, [{zeros}]",
                "ld1w {{z1.s}}, p0/z, [{zeros}, #1, mul vl]",
                "add {zeros}, {zeros}, #128",
                "fmops za2.s, p0/m, p0/m, z0.s, z31.s",
                "fmops za3.s, p0/m, p0/m, z1.s, z31.s",
                "mov {p}, {w}",
                "mov {g}, {groups}",
                "3:",
                "ld1w {{z15.s}}, p0/z, [{p}]",
                "add {p}, {p}, #64",
                "zero {{za0.s, za1.s}}",
                "mov w12, #4",
                "4:",
                "ld1b {{z16.b-z19.b}}, pn8/z, [{p}]",
                "ld1b {{z20.b-z23.b}}, pn8/z, [{q}]",
                "ld1b {{z24.b-z27.b}}, pn8/z, [{q}, #4, mul vl]",
                "add {p}, {p}, #256",
                "add {q}, {q}, #512",
                columns!("z16", "z17", "z20", "z21", "z22", "z23"),
                columns!("z18", "z19", "z24", "z25", "z26", "z27"),
                "subs w12, w12, #1",
                "b.ne 4b",
                "mov w12, #0",
                "5:",
                "mov w8, w12",
                "mova {{z0.s-z3.s}}, za0h.s[w12, 0:3]",
                "mova {{z4.s-z7.s}}, za1h.s[w12, 0:3]",
                "scvtf {{z0.s-z3.s}}, {{z0.s-z3.s}}",
                "scvtf {{z4.s-z7.s}}, {{z4.s-z7.s}}",
                "fmla za.s[w8, 2, vgx4], {{z0.s-z3.s}}, z15.s",
                "fmla za.s[w8, 3, vgx4], {{z4.s-z7.s}}, z15.s",
                "add w12, w12, #4",
                "cmp w12, #16",
                "b.lt 5b",
                "subs {g}, {g}, #1",
                "b.ne 3b",
                "mov w12, #0",
                "6:",
                "add w13, w12, #4",
                "add w14, w12, #8",
                "add w15, w12, #12",
                line!("za2", "w12"),
                line!("za2", "w13"),
                line!("za2", "w14"),
                line!("za2", "w15"),
                "add w12, w12, #1",
                "cmp w12, #4",
                "b.lt 6b",
                "mov w12, #0",
                "7:",
                "add w13, w12, #4",
                "add w14, w12, #8",
                "add w15, w12, #12",
                line!("za3", "w12"),
                line!("za3", "w13"),
                line!("za3", "w14"),
                line!("za3", "w15"),
                "add w12, w12, #1",
                "cmp w12, #4",
                "b.lt 7b",
                "cmp {left}, #0",
                "b.gt 2b",
                "smstop",
                w = in(reg) w, q = inout(reg) q => _, groups = in(reg) groups, zeros = inout(reg) zeros.as_ptr() => _,
                carry = in(reg) carry.as_ptr(), y = inout(reg) y => _, stride = in(reg) stride * 4, left = inout(reg) n as isize => _,
                kept = in(reg) kept, spare = in(reg) spare.as_mut_ptr(), p = out(reg) _, g = out(reg) _,
                out("x8") _, out("x12") _, out("x13") _, out("x14") _, out("x15") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _, out("p6") _, out("p7") _,
                out("p8") _, out("p9") _, out("p10") _, out("p11") _, out("p12") _, out("p13") _, out("p14") _, out("p15") _,
                options(nostack),
            );
        }
    }

    /// An integer the system knows about the processor, 0 when it does not.
    #[cfg(target_os = "macos")]
    pub(super) fn sysctl(name: &core::ffi::CStr) -> i32 {
        unsafe extern "C" {
            fn sysctlbyname(name: *const core::ffi::c_char, old: *mut core::ffi::c_void, len: *mut usize, new: *mut core::ffi::c_void, new_len: usize) -> core::ffi::c_int;
        }
        let (mut v, mut len) = (0i32, 4usize);
        // SAFETY: at most `len` bytes are written into `v`.
        let ok = unsafe { sysctlbyname(name.as_ptr(), (&raw mut v).cast(), &mut len, core::ptr::null_mut(), 0) };
        if ok == 0 { v } else { 0 }
    }

    /// The same with `sdot`, a frame at a time.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot(w: *const u8, q: *const u8, groups: usize, few: usize, out: &mut Sums) {
        // SAFETY: the caller passes `groups` groups of codes and frames.
        unsafe {
            for i in 0..few {
                let mut sum = vdupq_n_f32(0.0);
                for g in 0..groups {
                    let w = w.add(g * 272);
                    let (mut a, mut b) = (vdupq_n_s32(0), vdupq_n_s32(0));
                    for c in 0..8 {
                        let x = vreinterpretq_u8_u64(vld1q_dup_u64(q.add(g * 512 + c * 64 + i * 8).cast()));
                        let (wa, wb) = (vld1q_u8(w.add(16 + c * 32)), vld1q_u8(w.add(32 + c * 32)));
                        asm!(
                            "sdot {a:v}.4s, {wa:v}.16b, {x:v}.16b",
                            "sdot {b:v}.4s, {wb:v}.16b, {x:v}.16b",
                            a = inout(vreg) a, b = inout(vreg) b, wa = in(vreg) wa, wb = in(vreg) wb, x = in(vreg) x,
                            options(pure, nomem, nostack, preserves_flags),
                        );
                    }
                    sum = vfmaq_f32(sum, vcvtq_f32_s32(vpaddq_s32(a, b)), vld1q_f32(w.cast()));
                }
                vst1q_f32(out.as_mut_ptr().add(4 * i), sum);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Sums;
    use core::arch::x86_64::*;

    /// Sixteen rows, a lane each, against eight frames.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn vnni(w: *const u8, q: *const u8, groups: usize, few: usize, out: &mut Sums) {
        // SAFETY: the caller passes `groups` groups of codes and frames.
        unsafe {
            let wide = groups * 64;
            let mut sum = [_mm512_setzero_ps(); 8];
            for g in 0..groups {
                let w = w.add(g * 1088);
                let s = _mm512_loadu_ps(w.cast());
                let mut acc = [_mm512_setzero_si512(); 8];
                for c in 0..16 {
                    let codes = _mm512_loadu_si512(w.add(64 + c * 64).cast());
                    for i in 0..few {
                        let x = _mm512_set1_epi32(q.add(i * wide + g * 64 + c * 4).cast::<i32>().read_unaligned());
                        acc[i] = _mm512_dpbusd_epi32(acc[i], x, codes);
                    }
                }
                for i in 0..few {
                    sum[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[i]), s, sum[i]);
                }
            }
            for (i, t) in sum.iter().enumerate() {
                _mm512_storeu_ps(out.as_mut_ptr().add(16 * i), *t);
            }
        }
    }

    /// Eight rows against eight frames, four at a time: 4-bit codes add up
    /// eight pairs in 16 bits before they are widened, 8-bit ones a pair.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn avx2(w: *const u8, q: *const u8, groups: usize, bits: u8, few: usize, out: &mut Sums) {
        // SAFETY: the caller passes `groups` groups of codes and frames.
        unsafe {
            let wide = groups * 64;
            let ones = _mm256_set1_epi16(1);
            let run = if bits == 4 { 8 } else { 1 };
            for half in 0..few.div_ceil(4) {
                let mut sum = [_mm256_setzero_ps(); 4];
                for g in 0..groups {
                    let w = w.add(g * 544);
                    let s = _mm256_loadu_ps(w.cast());
                    let mut acc = [_mm256_setzero_si256(); 4];
                    let mut c = 0;
                    while c < 16 {
                        let mut part = [_mm256_setzero_si256(); 4];
                        for c in c..c + run {
                            let codes = _mm256_loadu_si256(w.add(32 + c * 32).cast());
                            for i in 0..4 {
                                let x = _mm256_set1_epi32(q.add((half * 4 + i) * wide + g * 64 + c * 4).cast::<i32>().read_unaligned());
                                part[i] = _mm256_add_epi16(part[i], _mm256_maddubs_epi16(x, codes));
                            }
                        }
                        for i in 0..4 {
                            acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(part[i], ones));
                        }
                        c += run;
                    }
                    for i in 0..4 {
                        sum[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i]), s, sum[i]);
                    }
                }
                for (i, t) in sum.iter().enumerate() {
                    _mm256_storeu_ps(out.as_mut_ptr().add(8 * (half * 4 + i)), *t);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_agrees_with_the_float_product() {
        let mut seed = 7u64;
        let mut rng = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as i32
        };
        for (rows, cols, bits, group) in [(37usize, 144usize, 4u8, 64usize), (64, 256, 4, 64), (5, 130, 8, 130), (33, 64, 8, 64), (16, 512, 8, 512), (70, 320, 4, 64)] {
            let top = if bits == 4 { 7 } else { 127 };
            let groups = cols.div_ceil(group);
            let c = Codes {
                bits,
                rows,
                cols,
                group,
                q: (0..rows * cols).map(|_| (rng() % (2 * top + 1) - top) as i8).collect(),
                scale: (0..rows * groups).map(|_| cortiq_core::quant::f32_to_f16(0.001 + (rng() % 100) as f32 * 1e-4)).collect(),
            };
            for n in [1, 8, 19, 70] {
                let x: Vec<f32> = (0..n * cols).map(|_| (rng() % 2001 - 700) as f32 * 1e-3).collect();
                let bias: Vec<f32> = (0..rows).map(|r| r as f32 * 0.1).collect();
                let mut row = vec![0f32; cols];
                let (mut want, mut size) = (vec![0f32; n * rows], vec![0f32; rows]);
                for r in 0..rows {
                    c.row(r, &mut row);
                    size[r] = row.iter().map(|w| w.abs()).sum();
                    for i in 0..n {
                        want[i * rows + r] = bias[r] + row.iter().zip(&x[i * cols..]).map(|(a, b)| a * b).sum::<f32>();
                    }
                }
                let mut plain = vec![0f32; n * rows];
                Grid::with(&c, Isa::Plain).mul(&x, n, &bias, &mut plain, None);
                for isa in Isa::all() {
                    let mut y = vec![0f32; n * rows];
                    Grid::with(&c, isa).mul(&x, n, &bias, &mut y, None);
                    for i in 0..n {
                        let (lo, hi) = range(&x[i * cols..(i + 1) * cols]);
                        let step = (hi - lo) / isa.top(bits) as f32;
                        for r in 0..rows {
                            let (at, name) = (i * rows + r, format!("{isa:?} {rows}×{cols} {bits} bits, frame {i} of {n}, row {r}"));
                            // half a step from the rounding of a value, half from that of the zero
                            assert!((y[at] - want[at]).abs() <= step * size[r] * 1.01 + 1e-4, "{name}: {} for {}", y[at], want[at]);
                            if isa.top(bits) == 255 {
                                assert!((y[at] - plain[at]).abs() <= 1e-5 * (size[r] + plain[at].abs()), "{name}: {} for {}", y[at], plain[at]);
                            }
                        }
                    }
                }
            }
        }
    }
}
