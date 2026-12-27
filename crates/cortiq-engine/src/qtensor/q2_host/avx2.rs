//! The kernel beside with registers of 32 bytes, for processors without AVX-512: 128 codes at a time, and the same inputs.
//! A Xeon E5-2690 v4 took 0.6 ms for an expert of GLM-5.4 a group at a time; its memory gives one in about half of that.

use super::*;
use core::arch::x86_64::*;

/// [`Input::plain`], bit for bit.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn input(x: &[f32], fine: bool) -> Input {
    /// To the nearest whole number, halves away from 0, NaN to 0; `v` within +-127.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn round(v: __m256) -> __m256i {
        let v = _mm256_and_ps(v, _mm256_cmp_ps::<_CMP_ORD_Q>(v, v));
        let i = _mm256_cvttps_epi32(v);
        let f = _mm256_sub_ps(v, _mm256_cvtepi32_ps(i));
        let up = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(f, _mm256_set1_ps(0.5)));
        let down = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LE_OQ>(f, _mm256_set1_ps(-0.5)));
        _mm256_add_epi32(_mm256_sub_epi32(i, up), down)
    }
    /// Four registers of eight numbers as 32 bytes; of every 32 bits' four, the first together, then the second, ..
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn bytes(v: &[__m256i]) -> __m256i {
        let turn = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let b = _mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3]));
        let b = _mm256_permutevar8x32_epi32(b, turn);
        let by_field = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
        _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(b, by_field), turn)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sum(v: &[__m256i]) -> i32 {
        let s = _mm256_add_epi32(_mm256_add_epi32(v[0], v[1]), _mm256_add_epi32(v[2], v[3]));
        let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
        _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s)))
    }
    let n = x.len() / STEP * STEP;
    // SAFETY: every load is of whole registers within the first `n` numbers, every store into lines made here.
    unsafe {
        let at = |i: usize| _mm256_loadu_ps(x.as_ptr().add(i));
        let no_sign = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
        let mut all = [_mm256_setzero_pd(); 2];
        for i in (0..n).step_by(8) {
            let v = _mm256_mul_ps(at(i), at(i));
            all[0] = _mm256_add_pd(all[0], _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
            all[1] = _mm256_add_pd(all[1], _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)));
        }
        let mut four = [0f64; 4];
        _mm256_storeu_pd(four.as_mut_ptr(), _mm256_add_pd(all[0], all[1]));
        let rms = (four.iter().sum::<f64>() / n.max(1) as f64).sqrt() as f32;
        let thr = _mm256_set1_ps(8.0 * rms);
        let (mut top, mut outliers) = (_mm256_setzero_ps(), Vec::new());
        for i in (0..n).step_by(8) {
            let a = _mm256_and_ps(at(i), no_sign);
            let far = _mm256_cmp_ps::<_CMP_GT_OQ>(a, thr);
            let more = _mm256_andnot_ps(far, _mm256_cmp_ps::<_CMP_GT_OQ>(a, top));
            top = _mm256_blendv_ps(top, a, more);
            let mut far = _mm256_movemask_ps(far);
            while far != 0 {
                let j = i + far.trailing_zeros() as usize;
                outliers.push((j, x[j]));
                far &= far - 1;
            }
        }
        let mut eight = [0f32; 8];
        _mm256_storeu_ps(eight.as_mut_ptr(), top);
        let amax = eight.iter().fold(0f32, |m, &v| m.max(v));
        let sx = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = _mm256_set1_ps(1.0 / sx);
        let mut lanes = [Vec::with_capacity(n / 64), Vec::with_capacity(if fine { n / 64 } else { 0 })];
        let mut half = Vec::with_capacity(n / GROUP_SIZE);
        let (lo, hi, less) = (_mm256_set1_ps(-0.5), _mm256_set1_ps(0.5), _mm256_set1_ps(FINE));
        let (least, most) = (_mm256_set1_ps(-127.0), _mm256_set1_ps(127.0));
        for i in (0..n).step_by(STEP) {
            let mut q = [[_mm256_setzero_si256(); STEP / 8]; 2];
            for j in 0..STEP / 8 {
                let v = at(i + 8 * j);
                let far = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_and_ps(v, no_sign), thr));
                let v = _mm256_mul_ps(v, inv);
                // the second operand comes back when either is NaN
                let c = _mm256_min_ps(most, _mm256_max_ps(least, v));
                q[0][j] = _mm256_andnot_si256(far, round(c));
                if fine {
                    let r = _mm256_min_ps(hi, _mm256_max_ps(lo, _mm256_sub_ps(v, _mm256_cvtepi32_ps(q[0][j]))));
                    q[1][j] = _mm256_andnot_si256(far, round(_mm256_div_ps(r, less)));
                }
            }
            for g in 0..GROUPS {
                let (first, rest) = (sum(&q[0][4 * g..4 * g + 4]), sum(&q[1][4 * g..4 * g + 4]));
                half.push(1.5 * first as f32 + 1.5 * rest as f32 * FINE);
            }
            for (q, lanes) in q.iter().zip(&mut lanes).take(1 + usize::from(fine)) {
                let mut step = [Line([0; 64]); 4];
                let to = step.as_mut_ptr().cast::<__m256i>();
                for (h, v) in q.chunks_exact(STEP / 16).enumerate() {
                    let (a, b, c, d) = (bytes(&v[..4]), bytes(&v[4..8]), bytes(&v[8..12]), bytes(&v[12..]));
                    let even = [_mm256_unpacklo_epi64(a, b), _mm256_unpacklo_epi64(c, d)];
                    let odd = [_mm256_unpackhi_epi64(a, b), _mm256_unpackhi_epi64(c, d)];
                    _mm256_store_si256(to.add(h), _mm256_permute2x128_si256::<0x20>(even[0], even[1]));
                    _mm256_store_si256(to.add(2 + h), _mm256_permute2x128_si256::<0x20>(odd[0], odd[1]));
                    _mm256_store_si256(to.add(4 + h), _mm256_permute2x128_si256::<0x31>(even[0], even[1]));
                    _mm256_store_si256(to.add(6 + h), _mm256_permute2x128_si256::<0x31>(odd[0], odd[1]));
                }
                lanes.extend_from_slice(&step);
            }
        }
        Input { lanes, half, sx, outliers }
    }
}

/// A row's scales: its 5-bit rungs, eight at a time, through the ladder.
#[target_feature(enable = "avx2")]
pub(in crate::qtensor) unsafe fn scales(rungs: &[u8], tab: &[f32; 32], out: &mut [f32]) {
    assert!(rungs.len() >= out.len() / 8 * 5);
    // SAFETY: 5 bytes a step are read, the last steps' ones through a copy, and 8 numbers written; an index is five bits.
    unsafe {
        // rung k begins at bit 5 k: the two bytes it lies in, and what brings it to their top
        let two = _mm256_setr_epi8(
            0, 1, -1, -1, 0, 1, -1, -1, 1, 2, -1, -1, 1, 2, -1, -1, //
            2, 3, -1, -1, 3, 4, -1, -1, 3, 4, -1, -1, 4, -1, -1, -1,
        );
        let up = _mm256_setr_epi32(1 << 11, 1 << 6, 1 << 9, 1 << 4, 1 << 7, 1 << 10, 1 << 5, 1 << 8);
        for i in 0..out.len() / 8 {
            let from = &rungs[5 * i..];
            let w = if from.len() >= 8 {
                from.as_ptr().cast::<i64>().read_unaligned()
            } else {
                let mut b = [0u8; 8];
                b[..5].copy_from_slice(&from[..5]);
                i64::from_le_bytes(b)
            };
            let c = _mm256_srli_epi32::<11>(_mm256_mullo_epi16(_mm256_shuffle_epi8(_mm256_set1_epi64x(w), two), up));
            _mm256_storeu_ps(out.as_mut_ptr().add(8 * i), _mm256_i32gather_ps::<4>(tab.as_ptr(), c));
        }
    }
}

/// How far ahead of the row the codes are asked for, in bytes.
#[cfg(not(test))]
#[inline(always)]
fn ahead() -> usize {
    1024
}
#[cfg(test)]
pub(super) static AHEAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1024);
#[cfg(test)]
#[inline(always)]
fn ahead() -> usize {
    AHEAD.load(std::sync::atomic::Ordering::Relaxed)
}

/// A row by `K` inputs, before their own scales; `FINE_TOO`: their second bits as well.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dots<const K: usize, const FINE_TOO: bool>(row: &[u8], xs: [&Input; K], sc: &[f32]) -> [f32; K] {
    // SAFETY: `row` has 64 bytes a step, every input 256 (its second bits too if they are asked for), `sc` 8 numbers; steps come in
    // eights.
    unsafe {
        // a code byte's half as an index gives either of its two fields
        let half = _mm256_set1_epi8(15);
        let low = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3));
        let high = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3));
        // the first bits count 254 of the second ones
        let (one, first) = (_mm256_set1_epi16(1), _mm256_set1_epi16(254));
        // a group is two of the products' 8 sums
        let twice = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
        let mut acc = [_mm256_setzero_ps(); K];
        for i in 0..row.len() / 32 {
            if i % 2 == 0 {
                // the processor's own reading ahead ends with a page of 4 KB, and a row has one or two fifths of that
                _mm_prefetch::<_MM_HINT_T0>(row.as_ptr().wrapping_add(32 * i + ahead()).cast());
            }
            let c = _mm256_loadu_si256(row.as_ptr().add(32 * i).cast());
            // (shifts and products share one port of these processors)
            let (l, h) = (_mm256_and_si256(c, half), _mm256_and_si256(_mm256_srli_epi16::<4>(c), half));
            let (c0, c1) = (_mm256_shuffle_epi8(low, l), _mm256_shuffle_epi8(high, l));
            let (c2, c3) = (_mm256_shuffle_epi8(low, h), _mm256_shuffle_epi8(high, h));
            let s = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(sc.as_ptr().add(4 * i))), twice);
            // the step's four lines, this half of each; eight products of at most 3 by 127 a sum of 16 bits
            let part = 8 * (i / 2) + i % 2;
            let four = |x: *const Line| {
                let x = x.cast::<__m256i>().add(part);
                let a = _mm256_add_epi16(_mm256_maddubs_epi16(c0, _mm256_load_si256(x)), _mm256_maddubs_epi16(c1, _mm256_load_si256(x.add(2))));
                let b = _mm256_add_epi16(_mm256_maddubs_epi16(c2, _mm256_load_si256(x.add(4))), _mm256_maddubs_epi16(c3, _mm256_load_si256(x.add(6))));
                _mm256_add_epi16(a, b)
            };
            for k in 0..K {
                let mut d = _mm256_madd_epi16(four(xs[k].lanes[0].as_ptr()), if FINE_TOO { first } else { one });
                if FINE_TOO {
                    d = _mm256_add_epi32(d, _mm256_madd_epi16(four(xs[k].lanes[1].as_ptr()), one));
                }
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), s, acc[k]);
            }
        }
        let mut out = [0f32; K];
        let unit = _mm256_set1_ps(if FINE_TOO { FINE } else { 1.0 });
        for k in 0..K {
            // the codes stand for c - 1.5
            let mut h = [_mm256_setzero_ps(); 4];
            for i in 0..sc.len() / 32 {
                for (j, h) in h.iter_mut().enumerate() {
                    let at = 32 * i + 8 * j;
                    *h = _mm256_fmadd_ps(_mm256_loadu_ps(sc.as_ptr().add(at)), _mm256_loadu_ps(xs[k].half.as_ptr().add(at)), *h);
                }
            }
            let h = _mm256_add_ps(_mm256_add_ps(h[0], h[1]), _mm256_add_ps(h[2], h[3]));
            let v = _mm256_fmsub_ps(acc[k], unit, h);
            let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            out[k] = _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<1>(v, v)));
        }
        out
    }
}
