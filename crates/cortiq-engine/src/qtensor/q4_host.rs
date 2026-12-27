//! What [`super::q2_host`] is for `q2tp`, for the experts' matrices in `q4tp` (the code file of GLM-5.4 keeps the third one of
//! each that way), on a processor with AVX2 and no more. The exact rows beside take the codes to floats eight at a time: 200 us
//! for a third of an expert on a Xeon E5-2690 v4, where the two others took 260 together. Here the codes stay as the file has
//! them, four to 16 bits, and meet an input of 16 bits: 64 weights in four products, and a group's scale once for all of them.
//!
//! The inputs are off by a 32767th of their largest, those far out left aside and added on their own. `CMF_Q4_HOST=0`: the
//! exact rows.

use super::*;
use core::arch::x86_64::*;

/// Weights a step of the kernel takes; an input has whole eights of them.
const STEP: usize = 64;
const ROWS: usize = 16;
const PIECE: usize = 64;

/// Two registers' worth, on a line of the caches.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([i16; 32]);

/// An input: of every step the numbers that meet the lowest four bits of 16, then those of the next four, ..; the groups' sums
/// by 8, what a number counts, and those added on their own.
struct Input {
    lanes: Vec<Line>,
    half: Vec<f32>,
    unit: f32,
    outliers: Vec<(usize, f32)>,
}

impl Input {
    /// # Safety
    /// The processor has the registers.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn of(x: &[f32]) -> Self {
        let n = x.len() / STEP * STEP;
        // SAFETY: every load is of whole registers within the first `n` numbers, every store into lines made here.
        unsafe {
            let at = |i: usize| _mm256_loadu_ps(x.as_ptr().add(i));
            let no_sign = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
            let mut all = _mm256_setzero_pd();
            for i in (0..n).step_by(8) {
                let v = _mm256_mul_ps(at(i), at(i));
                all = _mm256_add_pd(all, _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v))));
            }
            let mut four = [0f64; 4];
            _mm256_storeu_pd(four.as_mut_ptr(), all);
            let thr = _mm256_set1_ps(8.0 * (four.iter().sum::<f64>() / n.max(1) as f64).sqrt() as f32);
            let (mut top, mut outliers) = (_mm256_setzero_ps(), Vec::new());
            for i in (0..n).step_by(8) {
                let a = _mm256_and_ps(at(i), no_sign);
                let far = _mm256_cmp_ps::<_CMP_GT_OQ>(a, thr);
                top = _mm256_max_ps(_mm256_andnot_ps(far, a), top);
                let mut far = _mm256_movemask_ps(far);
                while far != 0 {
                    let j = i + far.trailing_zeros() as usize;
                    outliers.push((j, x[j]));
                    far &= far - 1;
                }
            }
            let mut eight = [0f32; 8];
            _mm256_storeu_ps(eight.as_mut_ptr(), top);
            let most = eight.iter().fold(0f32, |m, &v| m.max(v));
            let unit = if most > 0.0 { most / 32767.0 } else { 1.0 };
            let inv = _mm256_set1_ps(1.0 / unit);
            let (least, most) = (_mm256_set1_ps(-32767.0), _mm256_set1_ps(32767.0));
            let (mut lanes, mut half) = (Vec::with_capacity(n / 32), Vec::with_capacity(n / GROUP_SIZE));
            // of a register's 16 numbers, the first and the fifth of every half together, then the second and the sixth, ..
            let pairs = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15));
            let turn = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            for i in (0..n).step_by(STEP) {
                let mut q = [_mm256_setzero_si256(); STEP / 8];
                for (j, q) in q.iter_mut().enumerate() {
                    let v = at(i + 8 * j);
                    let far = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_and_ps(v, no_sign), thr));
                    // the second operand comes back when either is NaN
                    let c = _mm256_min_ps(most, _mm256_max_ps(_mm256_mul_ps(v, inv), least));
                    *q = _mm256_andnot_si256(far, _mm256_cvtps_epi32(c));
                }
                for q in q.chunks_exact(4) {
                    let s = _mm256_add_epi32(_mm256_add_epi32(q[0], q[1]), _mm256_add_epi32(q[2], q[3]));
                    let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
                    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
                    half.push(8.0 * _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s))) as f32);
                }
                let w = |j: usize| _mm256_shuffle_epi8(_mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(q[2 * j], q[2 * j + 1])), pairs);
                let (a, b, c, d) = (w(0), w(1), w(2), w(3));
                let (ab, cd) = ([_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b)], [_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d)]);
                let mut step = [Line([0; 32]); 2];
                let to = step.as_mut_ptr().cast::<__m256i>();
                for h in 0..2 {
                    _mm256_store_si256(to.add(2 * h), _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(ab[h], cd[h]), turn));
                    _mm256_store_si256(to.add(2 * h + 1), _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(ab[h], cd[h]), turn));
                }
                lanes.extend_from_slice(&step);
            }
            Self { lanes, half, unit, outliers }
        }
    }
}

/// A row by `K` inputs, in their own units.
///
/// # Safety
/// The processor has the registers; `row` has 16 bytes a group, `sc` a number, the inputs the row's length, whole eights of groups.
#[target_feature(enable = "avx2,fma")]
unsafe fn dots<const K: usize>(row: &[u8], xs: [&Input; K], sc: &[f32]) -> [f32; K] {
    // SAFETY: as said above.
    unsafe {
        let four = _mm256_set1_epi16(15);
        // the upper byte of every 16 bits alone
        let upper = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, -1, 3, -1, 5, -1, 7, -1, 9, -1, 11, -1, 13, -1, 15, -1));
        let each = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
        let mut acc = [_mm256_setzero_ps(); K];
        for i in 0..row.len() / 32 {
            if i % 2 == 0 {
                _mm_prefetch::<_MM_HINT_T0>(row.as_ptr().wrapping_add(32 * i + 2048).cast());
            }
            let c = _mm256_loadu_si256(row.as_ptr().add(32 * i).cast());
            let h = _mm256_srli_epi16::<4>(c);
            let (c0, c1) = (_mm256_and_si256(c, four), _mm256_and_si256(h, four));
            let (c2, c3) = (_mm256_and_si256(_mm256_shuffle_epi8(c, upper), four), _mm256_and_si256(_mm256_shuffle_epi8(h, upper), four));
            let s = _mm256_permutevar_ps(_mm256_castpd_ps(_mm256_broadcast_sd(&*sc.as_ptr().add(2 * i).cast())), each);
            for k in 0..K {
                let x = xs[k].lanes.as_ptr().cast::<__m256i>().add(4 * i);
                let a = _mm256_add_epi32(_mm256_madd_epi16(c0, _mm256_load_si256(x)), _mm256_madd_epi16(c1, _mm256_load_si256(x.add(1))));
                let b = _mm256_add_epi32(_mm256_madd_epi16(c2, _mm256_load_si256(x.add(2))), _mm256_madd_epi16(c3, _mm256_load_si256(x.add(3))));
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(a, b)), s, acc[k]);
            }
        }
        let mut out = [0f32; K];
        for k in 0..K {
            // the codes stand for c - 8
            let mut h = [_mm256_setzero_ps(); 4];
            for i in 0..sc.len() / 8 {
                let (h, at) = (&mut h[i % 4], 8 * i);
                *h = _mm256_fmadd_ps(_mm256_loadu_ps(sc.as_ptr().add(at)), _mm256_loadu_ps(xs[k].half.as_ptr().add(at)), *h);
            }
            let v = _mm256_sub_ps(acc[k], _mm256_add_ps(_mm256_add_ps(h[0], h[1]), _mm256_add_ps(h[2], h[3])));
            let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            out[k] = _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<1>(v, v)));
        }
        out
    }
}

/// None of the wide registers, whose exact rows are quick.
fn here() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_Q4_HOST").as_deref() != Ok("0") && has() && !q2_host::wide())
}

/// Whether [`q4_rows`] takes a set of plain q4tp matrices.
pub(crate) fn ready() -> bool {
    here() && a8w8_enabled()
}

fn has() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

/// `out[i][r]` = row `r` of a set's matrix by its input `i`, all of them in one round of the threads. False, with nothing done:
/// not a processor or matrices for this.
pub(crate) fn q4_rows(sets: &mut [HostBatch<'_>], xs: &[&[f32]], pool: Option<&Pool>) -> bool {
    // `CMF_SDOT=0` asks for the exact kernels
    here() && a8w8_enabled() && rows(sets, xs, pool)
}

fn rows(sets: &mut [HostBatch<'_>], xs: &[&[f32]], pool: Option<&Pool>) -> bool {
    if sets.is_empty() || !has() {
        return false;
    }
    struct Mat<'a> {
        codes: &'a [u8],
        params: &'a [u8],
        rungs: &'a [u8],
        stride: usize,
        gpr: usize,
    }
    let mut mats = Vec::with_capacity(sets.len());
    for s in sets.iter() {
        let Some(cols) = s.x_offs.first().and_then(|&i| xs.get(i)).map(|x| x.len()) else { return false };
        if s.dtype != TensorDtype::Q4TiledP
            || cols == 0
            || cols % (8 * GROUP_SIZE) != 0
            || !s.x_offs.iter().all(|&i| xs.get(i).is_some_and(|x| x.len() == cols))
            || s.out.len() < s.x_offs.len() * s.rows
        {
            return false;
        }
        let (params, rungs, stride) = cortiq_core::quant::q4tp_sections(s.rows, cols);
        if s.bytes.len() < rungs + s.rows * stride {
            return false;
        }
        mats.push(Mat { codes: &s.bytes[..params], params: &s.bytes[params..params + s.rows * 4], rungs: &s.bytes[rungs..rungs + s.rows * stride], stride, gpr: cols / GROUP_SIZE });
    }
    // SAFETY: `has` has seen the processor's features.
    let inputs: Vec<Input> = xs.iter().map(|x| unsafe { Input::of(x) }).collect();
    let mut first = vec![0usize; sets.len() + 1];
    for (i, s) in sets.iter().enumerate() {
        first[i + 1] = first[i] + s.rows;
    }
    let x_offs: Vec<&[usize]> = sets.iter().map(|s| s.x_offs).collect();
    let outs: Vec<SendMut> = sets.iter_mut().map(|s| SendMut(s.out.as_mut_ptr())).collect();
    let powers = q2_host::powers();
    let run = |start: usize, end: usize| {
        let mut i = first.partition_point(|&f| f <= start).saturating_sub(1);
        while i + 1 < first.len() && first[i] < end {
            let (m, xis, out) = (&mats[i], x_offs[i], outs[i]);
            let (a, b) = (start.max(first[i]) - first[i], end.min(first[i + 1]) - first[i]);
            let rows = first[i + 1] - first[i];
            let mut sc = vec![0f32; m.gpr];
            for r0 in (a..b).step_by(ROWS) {
                let n = ROWS.min(b - r0);
                // SAFETY: `has` has seen the features.
                let tabs = unsafe { q2_host::ladders::<0>(powers, &m.params[r0 * 4..(r0 + n) * 4]) };
                for (r, tab) in (r0..r0 + n).zip(&tabs) {
                    let row = &m.codes[r * m.gpr * Q4TP_NIB..(r + 1) * m.gpr * Q4TP_NIB];
                    // SAFETY: as above; the slices hold a whole row's groups.
                    unsafe { q2_host::avx2::scales(&m.rungs[r * m.stride..(r + 1) * m.stride], tab, &mut sc) };
                    let put = |k: usize, raw: f32| {
                        let x = &inputs[xis[k]];
                        let mut v = raw * x.unit;
                        for &(j, x) in &x.outliers {
                            let c = row[j / 2] >> (4 * (j % 2)) & 15;
                            v += (f32::from(c) - 8.0) * sc[j / GROUP_SIZE] * x;
                        }
                        // SAFETY: rows `a..b` are this thread's, inside `out`.
                        unsafe { *out.at(k * rows + r) = v };
                    };
                    let mut k = 0;
                    while k + 4 <= xis.len() {
                        let four = [0, 1, 2, 3].map(|j| &inputs[xis[k + j]]);
                        // SAFETY: as above, and the inputs are as long as the row.
                        unsafe { dots(row, four, &sc) }.into_iter().enumerate().for_each(|(j, v)| put(k + j, v));
                        k += 4;
                    }
                    for k in k..xis.len() {
                        // SAFETY: as above.
                        put(k, unsafe { dots(row, [&inputs[xis[k]]], &sc) }[0]);
                    }
                }
            }
            i += 1;
        }
    };
    match pool {
        Some(pool) if first[sets.len()] >= 256 => pool.run_rows_grain(first[sets.len()], PIECE, &run),
        _ => run(0, first[sets.len()]),
    }
    true
}

/// Whole experts (gate, up, down) for the rows `groups[e]` of `xs`, one output after another in that order, as
/// [`QTensor::moe_expert_rows_fast`] has them on wider registers. False: matrices for the other kernels.
pub(crate) fn experts(experts: &[(&QTensor, &QTensor, &QTensor)], groups: &[Vec<usize>], xs: &[f32], out: &mut [f32], pool: Option<&Pool>) -> bool {
    let Some(&(first, _, down)) = experts.first() else { return false };
    let (inter, cols, hid) = (first.rows(), first.cols(), down.rows());
    let total: usize = groups.iter().map(Vec::len).sum();
    let plain = |t: &QTensor, rows: usize, cols: usize| {
        matches!(t, QTensor::Mapped { dtype: TensorDtype::Q4TiledP, .. }) && !t.has_prism_contract() && !t.per_tensor_only() && (t.rows(), t.cols()) == (rows, cols)
    };
    if !ready()
        || experts.len() != groups.len()
        || cols == 0
        || xs.len() % cols != 0
        || out.len() != total * hid
        || [inter, cols].iter().any(|n| n % (8 * GROUP_SIZE) != 0)
        || !experts.iter().all(|(g, u, d)| plain(g, inter, cols) && plain(u, inter, cols) && plain(d, hid, inter))
        || experts.iter().any(|&(g, u, d)| QTensor::any_exact_cpu_default(&[g, u, d]))
    {
        return false;
    }
    // grown to the largest layer and kept
    static MID: std::sync::Mutex<[Vec<f32>; 2]> = std::sync::Mutex::new([Vec::new(), Vec::new()]);
    let mut mid = MID.lock().unwrap_or_else(|e| e.into_inner());
    let [gu, mid] = &mut *mid;
    gu.resize(gu.len().max(2 * total * inter), 0.0);
    mid.resize(mid.len().max(total * inter), 0.0);
    let set = |w: &'_ QTensor| (TensorDtype::Q4TiledP, w.rows());
    let xs: Vec<&[f32]> = xs.chunks_exact(cols).collect();
    let mut sets = Vec::with_capacity(2 * experts.len());
    let mut rest = &mut gu[..2 * total * inter];
    for (&(g, u, _), x_offs) in experts.iter().zip(groups) {
        for w in [g, u] {
            let (own, tail) = rest.split_at_mut(x_offs.len() * inter);
            rest = tail;
            let (dtype, rows) = set(w);
            sets.push(HostBatch { dtype, bytes: w.quant_bytes(), rows, x_offs, out: own });
        }
    }
    if !q4_rows(&mut sets, &xs, pool) {
        return false;
    }
    drop(sets);
    let (mut at, mut own) = (0, Vec::with_capacity(groups.len()));
    for n in groups.iter().map(Vec::len) {
        let (g, u) = gu[2 * at * inter..2 * (at + n) * inter].split_at(n * inter);
        crate::glm_loop::silu_mul(g, u, &mut mid[at * inter..(at + n) * inter], 0.0);
        own.push((at..at + n).collect::<Vec<usize>>());
        at += n;
    }
    let mids: Vec<&[f32]> = mid[..total * inter].chunks_exact(inter).collect();
    let (mut sets, mut rest) = (Vec::with_capacity(experts.len()), out);
    for (&(_, _, d), x_offs) in experts.iter().zip(&own) {
        let (own, tail) = rest.split_at_mut(x_offs.len() * hid);
        rest = tail;
        let (dtype, rows) = set(d);
        sets.push(HostBatch { dtype, bytes: d.quant_bytes(), rows, x_offs, out: own });
    }
    q4_rows(&mut sets, &mids, pool)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(mut seed: u64) -> impl FnMut() -> u64 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        }
    }

    fn matrix(rows: usize, cols: usize, next: &mut impl FnMut() -> u64) -> Vec<u8> {
        let (params, rungs, stride) = cortiq_core::quant::q4tp_sections(rows, cols);
        let mut b: Vec<u8> = (0..(rungs + rows * stride).div_ceil(8)).flat_map(|_| next().to_le_bytes()).collect();
        b.truncate(rungs + rows * stride);
        for r in 0..rows {
            let two = [-9.0 + (next() % 100) as f32 / 50.0, (next() % 100) as f32 / 400.0].map(cortiq_core::quant::f32_to_f16);
            b[params + r * 4..params + r * 4 + 2].copy_from_slice(&two[0].to_le_bytes());
            b[params + r * 4 + 2..params + r * 4 + 4].copy_from_slice(&two[1].to_le_bytes());
        }
        b
    }

    /// The numbers of the decoded weights, with one, three and five inputs a matrix, one of them with a number far out.
    #[test]
    fn as_the_decoded_weights() {
        if !has() {
            return;
        }
        for cols in [2048, 512, 768] {
            as_decoded(200, cols);
        }
    }

    fn as_decoded(rows: usize, cols: usize) {
        let mut next = numbers(0x1234_5678_9abc_def1);
        let mats: Vec<Vec<u8>> = (0..3).map(|_| matrix(rows, cols, &mut next)).collect();
        let xs: Vec<Vec<f32>> = (0..5).map(|k| (0..cols).map(|i| if k < 3 && i == 77 * (k + 1) { 40.0 } else { (next() % 2001) as f32 / 1000.0 - 1.0 }).collect()).collect();
        let xs: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
        let offs = [vec![2], vec![0, 3, 4], vec![0, 1, 2, 3, 4]];
        let mut outs: Vec<Vec<f32>> = offs.iter().map(|o| vec![0f32; o.len() * rows]).collect();
        let mut sets: Vec<HostBatch<'_>> = mats.iter().zip(&offs).zip(&mut outs).map(|((b, o), out)| HostBatch { dtype: TensorDtype::Q4TiledP, bytes: b, rows, x_offs: o, out }).collect();
        assert!(super::rows(&mut sets, &xs, None));
        let (mut far, mut all) = (0f64, 0f64);
        for (m, o) in offs.iter().enumerate() {
            let mut w = vec![0f32; rows * cols];
            cortiq_core::quant::dequant_q4tp(&mats[m], rows, cols, &mut w);
            for (i, &x) in o.iter().enumerate() {
                for r in 0..rows {
                    let want: f64 = w[r * cols..(r + 1) * cols].iter().zip(xs[x]).map(|(&w, &x)| f64::from(w) * f64::from(x)).sum();
                    all += want * want;
                    far += (f64::from(outs[m][i * rows + r]) - want).powi(2);
                }
            }
        }
        let off = (far / all).sqrt();
        println!("off by {off:.1e}");
        assert!(off < 1e-4);
    }

    /// One thread, an expert's third matrix out of memory: these rows and the exact ones.
    #[test]
    #[ignore]
    fn what_a_row_takes() {
        let (rows, cols) = (6144, 2048);
        let mut next = numbers(77);
        let one = matrix(rows, cols, &mut next);
        let mats: Vec<Vec<u8>> = (0..24).map(|_| one.clone()).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let mut out = vec![0f32; rows];
        for exact in [false, true, false, true] {
            let t = std::time::Instant::now();
            for m in &mats {
                let mut set = [HostBatch { dtype: TensorDtype::Q4TiledP, bytes: m, rows, x_offs: &[0], out: &mut out }];
                assert!(match exact {
                    true => float_activations_scope(|| tiledp_matmat_host_own_then(&mut set, &[&x], None, true, None)),
                    false => super::rows(&mut set, &[&x], None),
                });
            }
            println!("{}: {:.0} ns a row out of memory", if exact { "exact" } else { "16 bits" }, t.elapsed().as_secs_f64() * 1e9 / (mats.len() * rows) as f64);
        }
        let t = std::time::Instant::now();
        let s: f32 = (0..1000).map(|_| unsafe { Input::of(&x) }.half[3]).sum();
        println!("an input {:.1} us ({s})", t.elapsed().as_secs_f64() * 1e3);
    }
}
