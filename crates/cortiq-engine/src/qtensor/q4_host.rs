//! Rows of `q4tp` matrices over 16-bit inputs with AVX2: a card's missed experts on a processor without AVX-512. The float rows
//! beside ([`super::q4tp_rows_float_multi_avx2`]) take 8 weights to a product, these 16, and four rows of a group are summed
//! in one register. On a Xeon E5-2690 v4 a 7168 x 1536 matrix takes one thread 0.80 ms instead of 2.13.
//!
//! An input's group of 32 columns is rounded to integers of at most 32767 times a step of its own; a group's product is exact
//! in 32 bits. The rows come out within 2e-5 of the float ones. `CMF_HOST_INT16=1` turns them on.

use super::*;
use core::arch::x86_64::*;

pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && !std::is_x86_feature_detected!("avx512f")
            && std::env::var("CMF_HOST_INT16").as_deref() == Ok("1")
    })
}

/// Every payload of `sets` over its inputs of `xs`, on all the threads. False, with nothing done: not [`on`], or shapes that are not
/// the kernel's.
pub(super) fn many(sets: &mut [HostBatch<'_>], xs: &[&[f32]], pool: Option<&Pool>) -> bool {
    if !on() || sets.is_empty() {
        return false;
    }
    let mut views = Vec::with_capacity(sets.len());
    for s in sets.iter() {
        let Some(cols) = s.x_offs.first().and_then(|&x| xs.get(x)).map(|x| x.len()) else { return false };
        let (_, codes, stride) = cortiq_core::quant::q4tp_sections(s.rows, cols);
        let fits = cols % (8 * GROUP_SIZE) == 0 && s.x_offs.iter().all(|&x| xs.get(x).is_some_and(|x| x.len() == cols));
        if !fits || s.dtype != TensorDtype::Q4TiledP || s.bytes.len() < codes + s.rows * stride || s.out.len() < s.x_offs.len() * s.rows {
            return false;
        }
        views.push((Q4tpView::new(s.bytes, s.rows, cols), cols / GROUP_SIZE));
    }
    let made: Vec<Input> = xs.iter().map(|x| Input::new(&x[..x.len() / PAIR * PAIR])).collect();
    let inputs: Vec<Vec<&Input>> = sets.iter().map(|s| s.x_offs.iter().map(|&x| &made[x]).collect()).collect();
    let mut first = vec![0usize; sets.len() + 1];
    for (i, s) in sets.iter().enumerate() {
        first[i + 1] = first[i] + s.rows;
    }
    let outs: Vec<SendMut> = sets.iter_mut().map(|s| SendMut(s.out.as_mut_ptr())).collect();
    dispatch_rows(pool, first[sets.len()], &|start, end| {
        let mut i = first.partition_point(|&f| f <= start).saturating_sub(1);
        while i + 1 < first.len() && first[i] < end {
            let (a, b) = (start.max(first[i]) - first[i], end.min(first[i + 1]) - first[i]);
            // SAFETY: `on`; the shapes were looked at above, and each worker has rows of its own.
            unsafe { rows(&views[i].0, a, b, views[i].1, &inputs[i], first[i + 1] - first[i], outs[i]) };
            i += 1;
        }
    });
    true
}

/// Columns a register of weights spans.
const PAIR: usize = 2 * GROUP_SIZE;

pub(super) struct Input {
    /// By two groups four planes of 16: plane `p` holds columns `4 t + p`, a nibble's place in a 16-bit word.
    m: Vec<i16>,
    /// Four lanes a group: 8 times its sum (a stored nibble is its weight plus 8), and its step.
    eight: Vec<i32>,
    step: Vec<f32>,
}

impl Input {
    /// `x`: whole pairs of groups. [`on`] holds.
    pub fn new(x: &[f32]) -> Self {
        let mut f = Self { m: vec![0; x.len()], eight: vec![0; x.len() / 8], step: vec![0.0; x.len() / 8] };
        // SAFETY: the processor has AVX2, and `fill` stays inside the three.
        unsafe { f.fill(x) };
        f
    }

    #[target_feature(enable = "avx2")]
    unsafe fn fill(&mut self, x: &[f32]) {
        assert!(x.len() % PAIR == 0 && self.m.len() == x.len() && self.eight.len() == x.len() / 8 && self.step.len() == x.len() / 8);
        let by_place = _mm256_setr_epi8(
            0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
        );
        for (g, x) in x.chunks_exact(GROUP_SIZE).enumerate() {
            // SAFETY: a group of 32 floats; its planes, sums and steps lie inside `self`.
            unsafe {
                let v: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(x.as_ptr().add(8 * i)));
                let plus = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
                let a: [__m256; 4] = v.map(|v| _mm256_and_ps(v, plus));
                let mut most = [0.0f32; 8];
                _mm256_storeu_ps(most.as_mut_ptr(), _mm256_max_ps(_mm256_max_ps(a[0], a[1]), _mm256_max_ps(a[2], a[3])));
                let step = most.iter().fold(0.0f32, |a, &v| a.max(v)) / 32767.0;
                let inv = if step > 0.0 && step.is_finite() { 1.0 / step } else { 0.0 };
                let w = v.map(|v| _mm256_cvtps_epi32(_mm256_mul_ps(v, _mm256_set1_ps(inv))));
                // columns 0..16 and 16..32 in their order, then in every half the two of a place side by side
                let lo = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(w[0], w[1]));
                let hi = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(w[2], w[3]));
                let ones = _mm256_set1_epi16(1);
                let s = _mm256_add_epi32(_mm256_madd_epi16(lo, ones), _mm256_madd_epi16(hi, ones));
                let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
                let s = _mm_hadd_epi32(s, s);
                let sum = _mm_cvtsi128_si32(_mm_hadd_epi32(s, s));
                let (lo, hi) = (_mm256_shuffle_epi8(lo, by_place), _mm256_shuffle_epi8(hi, by_place));
                let r = [_mm256_castsi256_si128(lo), _mm256_extracti128_si256::<1>(lo), _mm256_castsi256_si128(hi), _mm256_extracti128_si256::<1>(hi)];
                let (a, b) = (_mm_unpacklo_epi32(r[0], r[1]), _mm_unpackhi_epi32(r[0], r[1]));
                let (c, d) = (_mm_unpacklo_epi32(r[2], r[3]), _mm_unpackhi_epi32(r[2], r[3]));
                let planes = [_mm_unpacklo_epi64(a, c), _mm_unpackhi_epi64(a, c), _mm_unpacklo_epi64(b, d), _mm_unpackhi_epi64(b, d)];
                let at = self.m.as_mut_ptr().add(g / 2 * PAIR + g % 2 * 8);
                for (p, plane) in planes.into_iter().enumerate() {
                    _mm_storeu_si128(at.add(16 * p).cast(), plane);
                }
                self.eight[4 * g..4 * g + 4].fill(8 * sum);
                self.step[4 * g..4 * g + 4].fill(step);
            }
        }
    }
}

/// The scales of rows `rows`, group by group, those of a group side by side.
///
/// # Safety
/// AVX2; `rows` in `v`, `gpr` a multiple of 8, room for `4 gpr` in `sc`.
#[target_feature(enable = "avx2")]
unsafe fn scales(v: &Q4tpView<'_>, rows: [usize; 4], gpr: usize, sc: &mut [f32]) {
    let (mut lo, mut step) = ([0.0f32; 4], [0.0f32; 4]);
    for (q, &r) in rows.iter().enumerate() {
        let p = &v.params[4 * r..4 * r + 4];
        lo[q] = cortiq_core::quant::f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
        step[q] = cortiq_core::quant::f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
    }
    let mut rungs = [0.0f32; 128];
    // SAFETY: AVX2 is the caller's word.
    unsafe { ladder_4(&lo, &step, &mut rungs) };
    for (q, &r) in rows.iter().enumerate() {
        let codes = &v.codes[r * v.stride..][..gpr / 8 * 5];
        for (c, sc) in codes.chunks_exact(5).zip(sc[..4 * gpr].chunks_exact_mut(32)) {
            let five = u64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])) | u64::from(c[4]) << 32;
            for g in 0..8 {
                // (both are always inside: a code has 5 bits)
                sc[4 * g + q] = rungs[((five >> (5 * g)) as usize & 31) * 4 + q];
            }
        }
    }
}

/// Rows `start..end` of a matrix of `gpr` groups a row over `xs`, into `out[i * rows + r]`.
///
/// # Safety
/// [`on`]; whole rows in `v`, `gpr` a multiple of 8, inputs of `gpr` groups; the worker owns `start..end` of every input's rows
/// of `out`.
pub(super) unsafe fn rows(v: &Q4tpView<'_>, start: usize, end: usize, gpr: usize, xs: &[&Input], rows: usize, out: SendMut) {
    debug_assert!(gpr % 8 == 0 && v.nib.len() >= end * gpr * Q4TP_NIB && xs.iter().all(|x| x.m.len() == gpr * GROUP_SIZE));
    with_krow(4 * gpr, |sc| {
        for r in (start..end).step_by(4) {
            // the last row stands for those past the end
            let four = [r, (r + 1).min(end - 1), (r + 2).min(end - 1), (r + 3).min(end - 1)];
            // SAFETY: the caller's contract.
            unsafe {
                scales(v, four, gpr, sc);
                for (i, x) in xs.iter().enumerate() {
                    let said = four_rows(v.nib, four, gpr, x, sc);
                    for (q, s) in said.into_iter().enumerate().take(end - r) {
                        *out.at(i * rows + r + q) = s;
                    }
                }
            }
        }
    });
}

/// # Safety
/// As [`rows`], for the rows `four`; `sc` from [`scales`].
#[target_feature(enable = "avx2,fma")]
unsafe fn four_rows(nib: &[u8], four: [usize; 4], gpr: usize, x: &Input, sc: &[f32]) -> [f32; 4] {
    // SAFETY: the caller's contract; every access stays inside the rows, scales and planes it names.
    unsafe {
        let row = |r: usize| nib.as_ptr().add(r * gpr * Q4TP_NIB);
        let base = [row(four[0]), row(four[1]), row(four[2]), row(four[3])];
        let (low8, low16) = (_mm256_set1_epi8(15), _mm256_set1_epi16(15));
        // unknown to the compiler: it would make shifts of the shuffles, and those wait for the products' port
        let odd = std::hint::black_box(_mm256_setr_epi8(
            1, -1, 3, -1, 5, -1, 7, -1, 9, -1, 11, -1, 13, -1, 15, -1, 1, -1, 3, -1, 5, -1, 7, -1, 9, -1, 11, -1, 13, -1, 15, -1,
        ));
        let half = |b: usize, acc: __m256| {
            let m: [__m256i; 4] = std::array::from_fn(|p| _mm256_loadu_si256(x.m.as_ptr().add(b * PAIR + 16 * p).cast()));
            let d: [__m256i; 4] = std::array::from_fn(|q| {
                let w = base[q].add(b * 32);
                if b.is_multiple_of(2) {
                    // the same place four rows on: a short row ends before the processor has seen a stream in it
                    _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(4 * gpr * Q4TP_NIB).cast());
                }
                let z = _mm256_loadu_si256(w.cast());
                // one shift for both halves of the bytes: shifts and products wait for the same port here
                let (l, h) = (_mm256_and_si256(z, low8), _mm256_and_si256(_mm256_srli_epi16::<4>(z), low8));
                let s = _mm256_madd_epi16(_mm256_and_si256(l, low16), m[0]);
                let s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_and_si256(h, low16), m[1]));
                let s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_shuffle_epi8(l, odd), m[2]));
                _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_shuffle_epi8(h, odd), m[3]))
            });
            // a half a group, a lane a row
            let s = _mm256_hadd_epi32(_mm256_hadd_epi32(d[0], d[1]), _mm256_hadd_epi32(d[2], d[3]));
            let s = _mm256_sub_epi32(s, _mm256_loadu_si256(x.eight.as_ptr().add(8 * b).cast()));
            let k = _mm256_mul_ps(_mm256_loadu_ps(sc.as_ptr().add(8 * b)), _mm256_loadu_ps(x.step.as_ptr().add(8 * b)));
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), k, acc)
        };
        let (mut one, mut two) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for b in (0..gpr / 2).step_by(2) {
            one = half(b, one);
            two = half(b + 1, two);
        }
        let s = _mm256_add_ps(one, two);
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s)));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row over every input as the plain product of its unpacked weights, wherever a worker's stretch begins and ends.
    #[test]
    fn rows_over_16_bit_inputs_are_the_product() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
            return;
        }
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for (n, cols) in [(23usize, 1536usize), (9, 256), (6, 7168)] {
            let gpr = cols / GROUP_SIZE;
            let (params, codes, stride) = cortiq_core::quant::q4tp_sections(n, cols);
            let mut bytes: Vec<u8> = (0..codes + n * stride).map(|_| next() as u8).collect();
            for r in 0..n {
                let (lo, step) = (-9.0 + r as f32 / 8.0, 0.21);
                bytes[params + 4 * r..][..2].copy_from_slice(&cortiq_core::quant::f32_to_f16(lo).to_le_bytes());
                bytes[params + 4 * r + 2..][..2].copy_from_slice(&cortiq_core::quant::f32_to_f16(step).to_le_bytes());
            }
            let v = Q4tpView::new(&bytes, n, cols);
            // one plain, one with whole groups of zeros and a value far above the others, one of zeros
            let mut xs: Vec<Vec<f32>> = (0..3).map(|_| (0..cols).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
            xs[1].iter_mut().enumerate().filter(|(c, _)| c / GROUP_SIZE % 3 == 0).for_each(|(_, v)| *v = 0.0);
            xs[1][40] = 900.0;
            xs[2].fill(0.0);
            let inputs: Vec<Input> = xs.iter().map(|x| Input::new(x)).collect();
            let refs: Vec<&Input> = inputs.iter().collect();
            let mut got = vec![f32::NAN; 3 * n];
            for (a, z) in [(0, 5), (5, 6), (6, n)] {
                // SAFETY: `on`, whole rows, stretches that do not meet.
                unsafe { rows(&v, a, z, gpr, &refs, n, SendMut(got.as_mut_ptr())) };
            }
            let mut sc = vec![0.0; gpr];
            for (i, x) in xs.iter().enumerate() {
                for r in 0..n {
                    v.scales_into(r, gpr, &mut sc);
                    let (mut want, mut size, mut most) = (0.0f64, 0.0f64, 0.0f64);
                    for (g, x) in x.chunks_exact(GROUP_SIZE).enumerate() {
                        // a value is off by half a step at most
                        let half = f64::from(x.iter().fold(0.0f32, |a, v| a.max(v.abs()))) / 32767.0 * 0.5001;
                        for (c, &x) in x.iter().enumerate() {
                            let byte = v.nib[(r * gpr + g) * Q4TP_NIB + c / 2];
                            let w = f64::from(i32::from(byte >> (c % 2 * 4) & 15) - 8) * f64::from(sc[g]);
                            want += w * f64::from(x);
                            size += (w * f64::from(x)).abs();
                            most += w.abs() * half;
                        }
                    }
                    let off = (f64::from(got[i * n + r]) - want).abs();
                    assert!(off <= most + 1e-6 * size, "{n} x {cols}, input {i}, row {r}: {} for {want}", got[i * n + r]);
                }
            }
        }
    }
}
