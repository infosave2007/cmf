//! Several `q2tp` matrices over a few rows each, on a processor with AVX-512 VNNI and VBMI: the gate and up of the experts a
//! card has no room for. The rows of a 48-thread EPYC 9B45 came at 48 GB/s through [`super::dot_q2tp_rows_i8`], whose codes are
//! spread a group at a time, and memory gives 145. Here 256 codes stay four to a byte as the file has them, and the input is
//! laid out to meet them: four products of 64 bytes and one of floats for all of them.
//!
//! The inputs are the 8-bit ones of [`super::split_act`], and what their rounding leaves as 8 bits more. The eight alone are
//! 1.8 % off, which 106 layer visits of GLM-5.4 made 10 % of the logits. The second products cost next to nothing: the threads
//! wait for memory. `CMF_Q2_HOST=8`: the first bits alone; `CMF_Q2_HOST=0`: the kernels beside. [`avx2`] does the same with
//! registers of 32 bytes.

use super::*;

pub(super) mod avx2;

/// The registers the kernels use.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    Wide,
    Avx2,
}

/// None: the kernels beside.
fn way() -> Option<Way> {
    static ON: std::sync::OnceLock<Option<Way>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var("CMF_Q2_HOST").as_deref() == Ok("0") {
            return None;
        }
        [Way::Wide, Way::Avx2].into_iter().find(|w| w.here())
    })
}

/// Whether the processor has the wide registers.
pub(super) fn wide() -> bool {
    Way::Wide.here()
}

impl Way {
    fn here(self) -> bool {
        match self {
            Way::Wide => {
                std::env::var("CMF_AVX512").as_deref() != Ok("0")
                    && std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512vnni")
                    && std::is_x86_feature_detected!("avx512vbmi")
            }
            Way::Avx2 => std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
        }
    }

    /// # Safety
    /// The processor has the registers.
    unsafe fn input(self, x: &[f32], fine: bool) -> Input {
        unsafe {
            match self {
                Way::Wide => Input::of(x, fine),
                Way::Avx2 => avx2::input(x, fine),
            }
        }
    }

    /// # Safety
    /// The processor has the registers; `rungs` and `out` are a row's, whole steps.
    unsafe fn scales(self, rungs: &[u8], tab: &[f32; 32], out: &mut [f32]) {
        unsafe {
            match self {
                Way::Wide => scales(rungs, tab, out),
                Way::Avx2 => avx2::scales(rungs, tab, out),
            }
        }
    }

    /// # Safety
    /// The processor has the registers; `row`, the inputs and `sc` are of the same whole steps, the inputs `fine` if it is asked.
    unsafe fn dots<const K: usize>(self, fine: bool, row: &[u8], xs: [&Input; K], sc: &[f32]) -> [f32; K] {
        unsafe {
            match (self, fine) {
                (Way::Wide, true) => dots::<K, true>(row, xs, sc),
                (Way::Wide, false) => dots::<K, false>(row, xs, sc),
                (Way::Avx2, true) => avx2::dots::<K, true>(row, xs, sc),
                (Way::Avx2, false) => avx2::dots::<K, false>(row, xs, sc),
            }
        }
    }
}

/// Weights a step of the kernel takes, the groups in them, and the rows whose ladders are made at once.
const STEP: usize = 256;
const GROUPS: usize = STEP / GROUP_SIZE;
const ROWS: usize = 16;

/// What the second bits count of the first ones' unit: they span a half of it either way.
const FINE: f32 = 1.0 / 254.0;

/// Whether the inputs have their second bits.
fn fine() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_Q2_HOST").as_deref() != Ok("8"))
}

/// A line of the caches, where a load of 64 bytes meets no border.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([i8; 64]);

/// An input: of every step the bytes that meet a code byte's lowest field, then those of the next one, ..; the second bits the
/// same way, or nothing; the groups' sums by 1.5. What the bytes count, and what is added on its own.
struct Input {
    lanes: [Vec<Line>; 2],
    half: Vec<f32>,
    sx: f32,
    outliers: Vec<(usize, f32)>,
}

impl Input {
    /// The plain words for [`Self::of`], bit for bit.
    #[cfg(test)]
    fn plain(x: &[f32], fine: bool) -> Self {
        let act = split_act(x);
        let mut rest = Vec::new();
        if fine {
            let inv = 1.0 / act.sx;
            rest.extend(x.iter().zip(&act.xq).map(|(&v, &q)| ((v * inv - f32::from(q)).clamp(-0.5, 0.5) / FINE).round() as i8));
            // these are added on their own
            act.outliers.iter().for_each(|&(j, _)| rest[j] = 0);
        }
        let lanes = [&act.xq, &rest].map(|q| {
            let step = |x: &[i8]| [0, 1, 2, 3].map(|p| Line(std::array::from_fn(|t| x[4 * t + p])));
            q.chunks_exact(STEP).flat_map(step).collect()
        });
        let sums = |q: &[i8]| -> Vec<f32> { q.chunks_exact(GROUP_SIZE).map(|g| 1.5 * g.iter().map(|&v| i32::from(v)).sum::<i32>() as f32).collect() };
        let mut half = sums(&act.xq);
        half.iter_mut().zip(sums(&rest)).for_each(|(a, b)| *a += b * FINE);
        Self { lanes, half, sx: act.sx, outliers: act.outliers.clone() }
    }

    /// The input of `x`, whole steps of it. The caller makes it alone while its threads wait, twice an expert's call: the
    /// plain loops took a third of the time of a call for two experts.
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn of(x: &[f32], fine: bool) -> Self {
        use core::arch::x86_64::*;
        /// To the nearest whole number, halves away from 0, NaN to 0; `v` within +-127.
        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn round(v: __m512) -> __m512i {
            let i = _mm512_maskz_cvttps_epi32(_mm512_cmp_ps_mask::<_CMP_ORD_Q>(v, v), v);
            let f = _mm512_sub_ps(v, _mm512_cvtepi32_ps(i));
            let one = _mm512_set1_epi32(1);
            let up = _mm512_mask_add_epi32(i, _mm512_cmp_ps_mask::<_CMP_GE_OQ>(f, _mm512_set1_ps(0.5)), i, one);
            _mm512_mask_sub_epi32(up, _mm512_cmp_ps_mask::<_CMP_LE_OQ>(f, _mm512_set1_ps(-0.5)), up, one)
        }
        let n = x.len() / STEP * STEP;
        // SAFETY: every load is of whole vectors within the first `n` numbers, every store into lines made here.
        unsafe {
            let at = |i: usize| _mm512_loadu_ps(x.as_ptr().add(i));
            let mut sum = [_mm512_setzero_pd(); 2];
            for i in (0..n).step_by(16) {
                let v = at(i);
                let v = _mm512_mul_ps(v, v);
                sum[0] = _mm512_add_pd(sum[0], _mm512_cvtps_pd(_mm512_castps512_ps256(v)));
                sum[1] = _mm512_add_pd(sum[1], _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)))));
            }
            let rms = (_mm512_reduce_add_pd(_mm512_add_pd(sum[0], sum[1])) / n.max(1) as f64).sqrt() as f32;
            let thr = _mm512_set1_ps(8.0 * rms);
            let (mut top, mut outliers) = (_mm512_setzero_ps(), Vec::new());
            for i in (0..n).step_by(16) {
                let a = _mm512_abs_ps(at(i));
                let mut far = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(a, thr);
                top = _mm512_mask_mov_ps(top, _mm512_cmp_ps_mask::<_CMP_GT_OQ>(a, top) & !far, a);
                while far != 0 {
                    let j = i + far.trailing_zeros() as usize;
                    outliers.push((j, x[j]));
                    far &= far - 1;
                }
            }
            let amax = _mm512_reduce_max_ps(top);
            let sx = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            let inv = _mm512_set1_ps(1.0 / sx);
            let mut lanes = [Vec::with_capacity(n / 64), Vec::with_capacity(if fine { n / 64 } else { 0 })];
            let mut half = Vec::with_capacity(n / GROUP_SIZE);
            let (lo, hi, less) = (_mm512_set1_ps(-0.5), _mm512_set1_ps(0.5), _mm512_set1_ps(FINE));
            for i in (0..n).step_by(STEP) {
                let mut q = [[_mm512_setzero_si512(); 16]; 2];
                for j in 0..16 {
                    let v = at(i + 16 * j);
                    let near = !_mm512_cmp_ps_mask::<_CMP_GT_OQ>(_mm512_abs_ps(v), thr);
                    let v = _mm512_mul_ps(v, inv);
                    // the second operand comes back when either is NaN
                    let c = _mm512_min_ps(_mm512_set1_ps(127.0), _mm512_max_ps(_mm512_set1_ps(-127.0), v));
                    q[0][j] = _mm512_maskz_mov_epi32(near, round(c));
                    if fine {
                        let r = _mm512_min_ps(hi, _mm512_max_ps(lo, _mm512_sub_ps(v, _mm512_cvtepi32_ps(q[0][j]))));
                        q[1][j] = _mm512_maskz_mov_epi32(near, round(_mm512_div_ps(r, less)));
                    }
                }
                for g in 0..GROUPS {
                    let first = _mm512_reduce_add_epi32(_mm512_add_epi32(q[0][2 * g], q[0][2 * g + 1]));
                    let rest = _mm512_reduce_add_epi32(_mm512_add_epi32(q[1][2 * g], q[1][2 * g + 1]));
                    half.push(1.5 * first as f32 + 1.5 * rest as f32 * FINE);
                }
                for (q, lanes) in q.iter().zip(&mut lanes).take(1 + usize::from(fine)) {
                    let mut four = [Line([0; 64]); 4];
                    let to = four.as_mut_ptr().cast::<__m128i>();
                    for (j, v) in q.chunks_exact(4).enumerate() {
                        // four numbers a lane of 32 bits, the first lowest: number 4 t + p is byte p of lane t
                        let low = _mm512_set1_epi32(0xff);
                        // no `map` here: the registers do not go through a function without the features
                        let a = _mm512_packus_epi32(_mm512_and_si512(v[0], low), _mm512_and_si512(v[1], low));
                        let b = _mm512_packus_epi32(_mm512_and_si512(v[2], low), _mm512_and_si512(v[3], low));
                        let b = _mm512_packus_epi16(a, b);
                        let b = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), b);
                        _mm_store_si128(to.add(j), _mm512_cvtepi32_epi8(b));
                        _mm_store_si128(to.add(4 + j), _mm512_cvtepi32_epi8(_mm512_srli_epi32::<8>(b)));
                        _mm_store_si128(to.add(8 + j), _mm512_cvtepi32_epi8(_mm512_srli_epi32::<16>(b)));
                        _mm_store_si128(to.add(12 + j), _mm512_cvtepi32_epi8(_mm512_srli_epi32::<24>(b)));
                    }
                    lanes.extend_from_slice(&four);
                }
            }
            Self { lanes, half, sx, outliers }
        }
    }
}

struct Mat<'a> {
    codes: &'a [u8],
    params: &'a [u8],
    rungs: &'a [u8],
    stride: usize,
    gpr: usize,
}

/// `out[i][r]` = row `r` of a set's matrix by its input `i`, all of them in one round of the threads. False, with nothing done:
/// not a processor or matrices for this.
pub(crate) fn q2_rows(sets: &mut [HostBatch<'_>], xs: &[&[f32]], pool: Option<&Pool>) -> bool {
    way().is_some_and(|w| rows(sets, xs, pool, w, fine()))
}

fn rows(sets: &mut [HostBatch<'_>], xs: &[&[f32]], pool: Option<&Pool>, way: Way, fine: bool) -> bool {
    // `CMF_SDOT=0` asks for the exact kernels
    if !a8w8_enabled() || sets.is_empty() {
        return false;
    }
    let mut mats = Vec::with_capacity(sets.len());
    for s in sets.iter() {
        let Some(cols) = s.x_offs.first().and_then(|&i| xs.get(i)).map(|x| x.len()) else { return false };
        // whole steps, and rungs in whole registers
        if s.dtype != TensorDtype::Q2TiledP
            || cols == 0
            || cols % (64 * GROUP_SIZE) != 0
            || !s.x_offs.iter().all(|&i| xs.get(i).is_some_and(|x| x.len() == cols))
            || s.out.len() < s.x_offs.len() * s.rows
        {
            return false;
        }
        let (params, rungs, stride) = cortiq_core::quant::q2tp_sections(s.rows, cols);
        if s.bytes.len() < rungs + s.rows * stride {
            return false;
        }
        mats.push(Mat { codes: &s.bytes[..params], params: &s.bytes[params..params + s.rows * 4], rungs: &s.bytes[rungs..rungs + s.rows * stride], stride, gpr: cols / GROUP_SIZE });
    }
    // SAFETY: `way` has seen the processor's features.
    let inputs: Vec<Input> = xs.iter().map(|x| unsafe { way.input(x, fine) }).collect();
    let mut first = vec![0usize; sets.len() + 1];
    for (i, s) in sets.iter().enumerate() {
        first[i + 1] = first[i] + s.rows;
    }
    let x_offs: Vec<&[usize]> = sets.iter().map(|s| s.x_offs).collect();
    let outs: Vec<SendMut> = sets.iter_mut().map(|s| SendMut(s.out.as_mut_ptr())).collect();
    let powers = powers();
    let run = |start: usize, end: usize| {
        let mut i = first.partition_point(|&f| f <= start).saturating_sub(1);
        while i + 1 < first.len() && first[i] < end {
            let (m, xis, out) = (&mats[i], x_offs[i], outs[i]);
            let (a, b) = (start.max(first[i]) - first[i], end.min(first[i + 1]) - first[i]);
            let rows = first[i + 1] - first[i];
            let mut sc = vec![0f32; m.gpr];
            for r0 in (a..b).step_by(ROWS) {
                let n = ROWS.min(b - r0);
                // SAFETY: every way has these registers.
                let tabs = unsafe { ladders::<1>(powers, &m.params[r0 * 4..(r0 + n) * 4]) };
                for (r, tab) in (r0..r0 + n).zip(&tabs) {
                    let row = &m.codes[r * m.gpr * Q2TP_CHUNK..(r + 1) * m.gpr * Q2TP_CHUNK];
                    // SAFETY: `way` has seen the features; the slices hold a whole row's groups.
                    unsafe { way.scales(&m.rungs[r * m.stride..(r + 1) * m.stride], tab, &mut sc) };
                    let put = |k: usize, raw: f32| {
                        let act = &inputs[xis[k]];
                        let mut v = raw * act.sx;
                        for &(j, x) in &act.outliers {
                            let (w, s) = q2tp_outlier(m.codes, r, m.gpr, j, &sc);
                            v += w * s * x;
                        }
                        // SAFETY: rows `a..b` are this thread's, inside `out`.
                        unsafe { *out.at(k * rows + r) = v };
                    };
                    let mut k = 0;
                    while k + 4 <= xis.len() {
                        let four = [0, 1, 2, 3].map(|j| &inputs[xis[k + j]]);
                        // SAFETY: as above, and the inputs are as long as the row.
                        unsafe { way.dots(fine, row, four, &sc) }.into_iter().enumerate().for_each(|(j, v)| put(k + j, v));
                        k += 4;
                    }
                    for k in k..xis.len() {
                        // SAFETY: as above.
                        put(k, unsafe { way.dots(fine, row, [&inputs[xis[k]]], &sc) }[0]);
                    }
                }
            }
            i += 1;
        }
    };
    match pool {
        // small pieces: the last ones are waited for, and a layer comes here twice
        Some(pool) if first[sets.len()] >= 256 => pool.run_rows_grain(first[sets.len()], PIECE, &run),
        _ => run(0, first[sets.len()]),
    }
    true
}

/// Rows a thread takes at a time: 10 to 30 us.
const PIECE: usize = 64;

/// 2^x for every `f16`: a matrix asks for two of them a row.
pub(super) fn powers() -> &'static [f32] {
    static ALL: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| (0..=u16::MAX).map(|b| f16_to_f32(b).exp2()).collect())
}

/// The ladders of up to [`ROWS`] rows, each the numbers of [`cortiq_core::quant::q2tp_ladder`], or of `q4tp_ladder`, which has
/// no rung for nothing (`FIRST` 1 or 0): 30 products one after another, which the rows wait for together.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn ladders<const FIRST: usize>(powers: &[f32], params: &[u8]) -> [[f32; 32]; ROWS] {
    use core::arch::x86_64::*;
    let num = |i: usize| powers[usize::from(u16::from_le_bytes([params[i], params[i + 1]]))];
    let (mut at, mut ratio) = ([0f32; ROWS], [0f32; ROWS]);
    for r in 0..params.len() / 4 {
        (at[r], ratio[r]) = (num(r * 4), num(r * 4 + 2));
    }
    let mut out = [[0f32; 32]; ROWS];
    // SAFETY: whole registers of `at` and `ratio`, and eight numbers at rung 8 c of eight rows each.
    unsafe {
        for h in 0..ROWS / 8 {
            let (mut v, by) = (_mm256_loadu_ps(at.as_ptr().add(8 * h)), _mm256_loadu_ps(ratio.as_ptr().add(8 * h)));
            for c in 0..4 {
                let mut m = [_mm256_setzero_ps(); 8];
                for (i, m) in m.iter_mut().enumerate() {
                    if 8 * c + i >= FIRST {
                        *m = v;
                        v = _mm256_mul_ps(v, by);
                    }
                }
                let two = [0, 2, 4, 6].map(|i| (_mm256_unpacklo_ps(m[i], m[i + 1]), _mm256_unpackhi_ps(m[i], m[i + 1])));
                for g in 0..2 {
                    let ((a, b), (c0, d)) = (two[g * 2], two[g * 2 + 1]);
                    let four = [_mm256_shuffle_ps::<0x44>(a, c0), _mm256_shuffle_ps::<0xee>(a, c0), _mm256_shuffle_ps::<0x44>(b, d), _mm256_shuffle_ps::<0xee>(b, d)];
                    for (r, f) in four.into_iter().enumerate() {
                        _mm_storeu_ps(out[8 * h + r].as_mut_ptr().add(8 * c + 4 * g), _mm256_castps256_ps128(f));
                        _mm_storeu_ps(out[8 * h + r + 4].as_mut_ptr().add(8 * c + 4 * g), _mm256_extractf128_ps::<1>(f));
                    }
                }
            }
        }
    }
    out
}

/// A row's scales: its 5-bit rungs, 64 at a time, through the ladder.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn scales(rungs: &[u8], tab: &[f32; 32], out: &mut [f32]) {
    use core::arch::x86_64::*;
    // SAFETY: 40 bytes a step are read, under a mask, and 64 numbers written; the caller has whole steps.
    unsafe {
        let (t0, t1) = (_mm512_loadu_ps(tab.as_ptr()), _mm512_loadu_ps(tab.as_ptr().add(16)));
        let mut five = [0u8; 64];
        for (i, b) in five.iter_mut().enumerate() {
            *b = (i / 8 * 5 + (i % 8).min(4)) as u8;
        }
        let five = _mm512_loadu_si512(five.as_ptr().cast());
        let from = _mm512_set1_epi64(i64::from_le_bytes([0, 5, 10, 15, 20, 25, 30, 35]));
        for i in 0..out.len() / 64 {
            let b = _mm512_maskz_loadu_epi8((1u64 << 40) - 1, rungs.as_ptr().add(40 * i).cast());
            let c = _mm512_and_si512(_mm512_multishift_epi64_epi8(from, _mm512_permutexvar_epi8(five, b)), _mm512_set1_epi8(31));
            let to = out.as_mut_ptr().add(64 * i);
            _mm512_storeu_ps(to, _mm512_permutex2var_ps(t0, _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<0>(c)), t1));
            _mm512_storeu_ps(to.add(16), _mm512_permutex2var_ps(t0, _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(c)), t1));
            _mm512_storeu_ps(to.add(32), _mm512_permutex2var_ps(t0, _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(c)), t1));
            _mm512_storeu_ps(to.add(48), _mm512_permutex2var_ps(t0, _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(c)), t1));
        }
    }
}

/// A row by `K` inputs, before their own scales; `FINE_TOO`: their second bits as well.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dots<const K: usize, const FINE_TOO: bool>(row: &[u8], xs: [&Input; K], sc: &[f32]) -> [f32; K] {
    use core::arch::x86_64::*;
    // SAFETY: `row` has 64 bytes a step, every input 256 (its second bits too if they are asked for), `sc` 8 numbers.
    unsafe {
        let (three, zero) = (_mm512_set1_epi8(3), _mm512_setzero_si512());
        // a group is two of the products' 16 sums
        let twice = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        let mut acc = [_mm512_setzero_ps(); K];
        let less = _mm512_set1_ps(FINE);
        for i in 0..row.len() / 64 {
            let c = _mm512_loadu_si512(row.as_ptr().add(64 * i).cast());
            let c0 = _mm512_and_si512(c, three);
            let c1 = _mm512_and_si512(_mm512_srli_epi16::<2>(c), three);
            let c2 = _mm512_and_si512(_mm512_srli_epi16::<4>(c), three);
            let c3 = _mm512_and_si512(_mm512_srli_epi16::<6>(c), three);
            let s8 = _mm256_loadu_ps(sc.as_ptr().add(GROUPS * i));
            let s = _mm512_permutexvar_ps(twice, _mm512_castps256_ps512(s8));
            let four = |x: *const Line| {
                let mut d = _mm512_dpbusd_epi32(zero, c0, _mm512_load_si512(x.cast()));
                d = _mm512_dpbusd_epi32(d, c1, _mm512_load_si512(x.add(1).cast()));
                d = _mm512_dpbusd_epi32(d, c2, _mm512_load_si512(x.add(2).cast()));
                d = _mm512_dpbusd_epi32(d, c3, _mm512_load_si512(x.add(3).cast()));
                _mm512_cvtepi32_ps(d)
            };
            for k in 0..K {
                let mut d = four(xs[k].lanes[0].as_ptr().add(4 * i));
                if FINE_TOO {
                    d = _mm512_fmadd_ps(four(xs[k].lanes[1].as_ptr().add(4 * i)), less, d);
                }
                acc[k] = _mm512_fmadd_ps(d, s, acc[k]);
            }
        }
        let mut out = [0f32; K];
        for k in 0..K {
            // the codes stand for c - 1.5
            let mut h = _mm512_setzero_ps();
            for i in 0..sc.len() / 16 {
                h = _mm512_fmadd_ps(_mm512_loadu_ps(sc.as_ptr().add(16 * i)), _mm512_loadu_ps(xs[k].half.as_ptr().add(16 * i)), h);
            }
            out[k] = _mm512_reduce_add_ps(_mm512_sub_ps(acc[k], h));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ways this processor has; none is told.
    fn ways() -> Vec<Way> {
        let ways: Vec<Way> = [Way::Wide, Way::Avx2].into_iter().filter(|w| w.here()).collect();
        eprintln!("with {ways:?}");
        ways
    }

    /// The input made with the wide registers is the plain one, bit for bit: odd values, one far out, nothing but zeros.
    #[test]
    fn an_input_is_the_plain_one() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let mut all: Vec<Vec<f32>> = (0..40).map(|k| (0..2048 * (1 + k % 3)).map(|_| next() * next() * [1e-3, 1.0, 300.0][k % 3]).collect()).collect();
        for (k, x) in all.iter_mut().enumerate() {
            if k % 4 == 1 {
                (x[5 * k], x[700 + k]) = (1e3 * x[5 * k].signum(), -2e3);
            }
            if k % 4 == 2 {
                // halves, right between two numbers
                let top = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                x.iter_mut().step_by(3).enumerate().for_each(|(i, v)| *v = (i % 254) as f32 * 0.5 * (top / 127.0));
            }
        }
        all.push(vec![0.0; 2048]);
        all.push((0..2048).map(|i| if i == 9 { f32::NAN } else { i as f32 }).collect());
        for (k, x) in all.iter().enumerate() {
            for (way, fine) in ways().into_iter().flat_map(|w| [(w, true), (w, false)]) {
                let (a, b) = (Input::plain(x, fine), unsafe { way.input(x, fine) });
                assert_eq!((a.sx.to_bits(), a.outliers.len()), (b.sx.to_bits(), b.outliers.len()), "{k}");
                assert!(a.outliers.iter().zip(&b.outliers).all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits()), "{k}");
                assert!(a.half.iter().map(|v| v.to_bits()).eq(b.half.iter().map(|v| v.to_bits())), "{k} {fine}");
                for (a, b) in a.lanes.iter().zip(&b.lanes) {
                    assert!(a.iter().map(|l| l.0).eq(b.iter().map(|l| l.0)), "{k} {fine}");
                }
            }
        }
    }

    /// `cargo test --release .. -- --ignored --nocapture what_an_input_takes`
    #[test]
    #[ignore]
    fn what_an_input_takes() {
        let x: Vec<f32> = (0..6144).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let time = |f: &dyn Fn() -> f32| {
            let t = std::time::Instant::now();
            let s: f32 = (0..2000).map(|_| f()).sum();
            (t.elapsed().as_secs_f64() * 1e6 / 2000.0, s)
        };
        println!("plain {:.1} us", time(&|| Input::plain(&x, true).half[3]).0);
        for way in ways() {
            println!("{way:?} {:.1} us", time(&|| unsafe { way.input(&x, true) }.half[3]).0);
        }
    }

    /// Every row's ladder is the file's own, bit for bit.
    #[test]
    fn ladders_are_the_files() {
        let mut p = Vec::new();
        for r in 0..ROWS {
            for v in [-9.5 + r as f32 * 0.37, r as f32 * 0.021] {
                p.extend(cortiq_core::quant::f32_to_f16(v).to_le_bytes());
            }
        }
        for n in [ROWS, 5] {
            let (two, four) = unsafe { (ladders::<1>(powers(), &p[..n * 4]), ladders::<0>(powers(), &p[..n * 4])) };
            for r in 0..n {
                for (got, want) in [(&two[r], cortiq_core::quant::q2tp_ladder(&p, r)), (&four[r], cortiq_core::quant::q4tp_ladder(&p, r))] {
                    assert!(got.iter().zip(want.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "{r}: {got:?} {want:?}");
                }
            }
        }
    }

    /// One thread, an expert's gate and up and its down: the same few rows again and again, and matrices out of memory; how far
    /// ahead the codes are asked for.
    #[test]
    #[ignore]
    fn what_a_row_takes() {
        for (rows, cols) in [(4096usize, 6144usize), (6144, 2048)] {
            let (_, rungs, stride) = cortiq_core::quant::q2tp_sections(rows, cols);
            let len = rungs + rows * stride;
            let mats: Vec<Vec<u8>> = (0..(160 << 20) / len).map(|m| (0..len).map(|i| ((i * 2_654_435_761 + m) >> 13) as u8 & 0x3f).collect()).collect();
            let x: Vec<f32> = (0..cols).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
            let mut out = vec![0f32; rows];
            let some = cortiq_core::quant::q2tp_sections(256, cols);
            for way in ways() {
                for ahead in [0usize, 512, 1024, 2048, 4096] {
                    avx2::AHEAD.store(ahead, std::sync::atomic::Ordering::Relaxed);
                    let t = std::time::Instant::now();
                    for m in &mats {
                        assert!(super::rows(&mut [HostBatch { dtype: TensorDtype::Q2TiledP, bytes: m, rows, x_offs: &[0], out: &mut out }], &[&x], None, way, true));
                    }
                    let cold = t.elapsed().as_secs_f64() * 1e9 / (mats.len() * rows) as f64;
                    let t = std::time::Instant::now();
                    let few = &mats[0][..some.1 + 256 * some.2];
                    for _ in 0..100 {
                        assert!(super::rows(&mut [HostBatch { dtype: TensorDtype::Q2TiledP, bytes: few, rows: 256, x_offs: &[0], out: &mut out }], &[&x], None, way, true));
                    }
                    let hot = t.elapsed().as_secs_f64() * 1e9 / 25_600.0;
                    let bytes = len as f64 / rows as f64;
                    println!("{way:?} {rows}x{cols}, {ahead} ahead: {cold:.0} ns a row out of memory ({:.1} GB/s), {hot:.0} out of the caches ({:.1})", bytes / cold, bytes / hot);
                }
            }
            let t = std::time::Instant::now();
            let mut s = 0.0;
            for r in 0..2000 {
                s += unsafe { ladders::<1>(powers(), &mats[0][rungs - 64 - (r % 8) * 64..][..64]) }[3][7];
            }
            println!("ladders {:.0} ns a row ({s})", t.elapsed().as_secs_f64() * 1e9 / 32_000.0);
        }
    }

    /// The kernels beside give the same numbers up to the order of their sums, with one, three and five inputs a matrix; with the
    /// second bits the numbers are those of the decoded weights.
    #[test]
    fn as_the_rows_beside() {
        ways().into_iter().for_each(one_way_as_the_rows_beside);
    }

    fn one_way_as_the_rows_beside(with: Way) {
        let (cols, rows) = (6144, 200);
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (params, rungs, stride) = cortiq_core::quant::q2tp_sections(rows, cols);
        let mats: Vec<Vec<u8>> = (0..3)
            .map(|_| {
                let mut b: Vec<u8> = (0..rungs + rows * stride).map(|_| next() as u8).collect();
                for r in 0..rows {
                    let two = [-9.0 + (next() % 100) as f32 / 50.0, (next() % 100) as f32 / 400.0].map(cortiq_core::quant::f32_to_f16);
                    b[params + r * 4..params + r * 4 + 2].copy_from_slice(&two[0].to_le_bytes());
                    b[params + r * 4 + 2..params + r * 4 + 4].copy_from_slice(&two[1].to_le_bytes());
                }
                b
            })
            .collect();
        let xs: Vec<Vec<f32>> = (0..5).map(|k| (0..cols).map(|i| if i == 77 * (k + 1) { 40.0 } else { (next() % 2001) as f32 / 1000.0 - 1.0 }).collect()).collect();
        let xs: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
        let offs = [vec![2], vec![0, 3, 4], vec![0, 1, 2, 3, 4]];
        let mut outs = [0, 1, 2].map(|_| offs.iter().map(|o| vec![0f32; o.len() * rows]).collect::<Vec<_>>());
        for (way, outs) in outs.iter_mut().enumerate() {
            let mut sets: Vec<HostBatch<'_>> = mats.iter().zip(&offs).zip(outs).map(|((b, o), out)| HostBatch { dtype: TensorDtype::Q2TiledP, bytes: b, rows, x_offs: o, out }).collect();
            assert!(if way != 1 { super::rows(&mut sets, &xs, None, with, way == 2) } else { tiledp_matmat_host_own_then(&mut sets, &xs, None, false, None) });
        }
        let [a, b, c] = &outs;
        let (mut far, mut all) = ([0f64; 2], 0f64);
        for (m, o) in offs.iter().enumerate() {
            let mut w = vec![0f32; rows * cols];
            cortiq_core::quant::dequant_q2tp(&mats[m], rows, cols, &mut w);
            for (i, &x) in o.iter().enumerate() {
                for r in 0..rows {
                    let want: f64 = w[r * cols..(r + 1) * cols].iter().zip(xs[x]).map(|(&w, &x)| f64::from(w) * f64::from(x)).sum();
                    all += want * want;
                    for (far, got) in far.iter_mut().zip([&a[m], &c[m]]) {
                        *far += (f64::from(got[i * rows + r]) - want).powi(2);
                    }
                }
            }
        }
        let [eight, more] = far.map(|f| (f / all).sqrt());
        println!("off by {eight:.1e} with 8 bits, {more:.1e} with 16");
        assert!(more < 1e-4 && more * 20.0 < eight, "{eight} {more}");
        for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
            assert!((a - b).abs() <= 2e-5 * b.abs().max(1.0), "{a} {b}");
        }
        assert!(a.iter().flatten().any(|x| x.abs() > 0.1));
    }
}
