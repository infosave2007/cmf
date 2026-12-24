//! Several `q2tp` matrices over a few rows each, on a processor with AVX-512 VNNI and VBMI: the gate and up of the experts a
//! card has no room for. The rows of a 48-thread EPYC 9B45 came at 48 GB/s through [`super::dot_q2tp_rows_i8`], whose codes are
//! spread a group at a time, and memory gives 145. Here 256 codes stay four to a byte as the file has them, and the input is
//! laid out to meet them: four products of 64 bytes and one of floats for all of them.
//!
//! The inputs are the 8-bit ones of [`super::split_act`], and what their rounding leaves as 8 bits more. The eight alone are
//! 1.8 % off, which 106 layer visits of GLM-5.4 made 10 % of the logits. The second products cost next to nothing: the threads
//! wait for memory. `CMF_Q2_HOST=8`: the first bits alone; `CMF_Q2_HOST=0`: the kernels beside.

use super::*;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CMF_Q2_HOST").as_deref() != Ok("0")
            && std::env::var("CMF_AVX512").as_deref() != Ok("0")
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx512vbmi")
    })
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

/// An input: of every step the bytes that meet a code byte's lowest field, then those of the next one, ..; the second bits the
/// same way, or nothing; the groups' sums by 1.5.
struct Input {
    lanes: [Vec<i8>; 2],
    half: Vec<f32>,
}

impl Input {
    fn new(act: &SplitAct, x: &[f32], fine: bool) -> Self {
        let mut rest = Vec::new();
        if fine {
            let inv = 1.0 / act.sx;
            rest.extend(x.iter().zip(&act.xq).map(|(&v, &q)| ((v * inv - f32::from(q)).clamp(-0.5, 0.5) / FINE).round() as i8));
            // these are added on their own
            act.outliers.iter().for_each(|&(j, _)| rest[j] = 0);
        }
        let lanes = [&act.xq, &rest].map(|q| {
            let mut lanes = vec![0i8; q.len()];
            for (to, x) in lanes.chunks_exact_mut(STEP).zip(q.chunks_exact(STEP)) {
                for (p, to) in to.chunks_exact_mut(STEP / 4).enumerate() {
                    to.iter_mut().zip(x[p..].iter().step_by(4)).for_each(|(t, &x)| *t = x);
                }
            }
            lanes
        });
        let sums = |q: &[i8]| -> Vec<f32> { q.chunks_exact(GROUP_SIZE).map(|g| 1.5 * g.iter().map(|&v| i32::from(v)).sum::<i32>() as f32).collect() };
        let mut half = sums(&act.xq);
        half.iter_mut().zip(sums(&rest)).for_each(|(a, b)| *a += b * FINE);
        Self { lanes, half }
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
    rows(sets, xs, pool, None)
}

fn rows(sets: &mut [HostBatch<'_>], xs: &[&[f32]], pool: Option<&Pool>, fine: Option<bool>) -> bool {
    // `CMF_SDOT=0` asks for the exact kernels
    if !on() || !a8w8_enabled() || sets.is_empty() {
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
    let acts = split_columns(&|i| xs[i], xs.len(), pool);
    let fine = fine.unwrap_or_else(self::fine);
    let inputs: Vec<Input> = acts.iter().zip(xs).map(|(a, x)| Input::new(a, x, fine)).collect();
    let mut first = vec![0usize; sets.len() + 1];
    for (i, s) in sets.iter().enumerate() {
        first[i + 1] = first[i] + s.rows;
    }
    let x_offs: Vec<&[usize]> = sets.iter().map(|s| s.x_offs).collect();
    let outs: Vec<SendMut> = sets.iter_mut().map(|s| SendMut(s.out.as_mut_ptr())).collect();
    let run = |start: usize, end: usize| {
        let mut i = first.partition_point(|&f| f <= start).saturating_sub(1);
        while i + 1 < first.len() && first[i] < end {
            let (m, xis, out) = (&mats[i], x_offs[i], outs[i]);
            let (a, b) = (start.max(first[i]) - first[i], end.min(first[i + 1]) - first[i]);
            let rows = first[i + 1] - first[i];
            let mut sc = vec![0f32; m.gpr];
            for r0 in (a..b).step_by(ROWS) {
                let n = ROWS.min(b - r0);
                let tabs = ladders(&m.params[r0 * 4..(r0 + n) * 4]);
                for (r, tab) in (r0..r0 + n).zip(&tabs) {
                    let row = &m.codes[r * m.gpr * Q2TP_CHUNK..(r + 1) * m.gpr * Q2TP_CHUNK];
                    // SAFETY: `on` asks for the features; the slices hold a whole row's groups.
                    unsafe { scales(&m.rungs[r * m.stride..(r + 1) * m.stride], tab, &mut sc) };
                    let put = |k: usize, raw: f32| {
                        let act = &acts[xis[k]];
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
                        unsafe { if fine { dots::<4, true>(row, four, &sc) } else { dots::<4, false>(row, four, &sc) } }.into_iter().enumerate().for_each(|(j, v)| put(k + j, v));
                        k += 4;
                    }
                    for k in k..xis.len() {
                        // SAFETY: as above.
                        put(k, unsafe { if fine { dots::<1, true>(row, [&inputs[xis[k]]], &sc) } else { dots::<1, false>(row, [&inputs[xis[k]]], &sc) } }[0]);
                    }
                }
            }
            i += 1;
        }
    };
    dispatch_rows(pool, first[sets.len()], &run);
    true
}

/// The ladders of up to [`ROWS`] rows, each the numbers of [`cortiq_core::quant::q2tp_ladder`]: 30 products one after another,
/// which the rows wait for together.
fn ladders(params: &[u8]) -> [[f32; 32]; ROWS] {
    let num = |i: usize| f16_to_f32(u16::from_le_bytes([params[i], params[i + 1]]));
    let (mut at, mut ratio) = ([0f32; ROWS], [0f32; ROWS]);
    for r in 0..params.len() / 4 {
        (at[r], ratio[r]) = (num(r * 4).exp2(), num(r * 4 + 2).exp2());
    }
    let mut by_rung = [[0f32; ROWS]; 32];
    for (c, to) in by_rung.iter_mut().enumerate().skip(1) {
        if c > 1 {
            at.iter_mut().zip(&ratio).for_each(|(a, r)| *a *= r);
        }
        *to = at;
    }
    let mut out = [[0f32; 32]; ROWS];
    for (c, v) in by_rung.iter().enumerate() {
        for (row, &v) in out.iter_mut().zip(v) {
            row[c] = v;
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
            let four = |x: *const i8| {
                let mut d = _mm512_dpbusd_epi32(zero, c0, _mm512_loadu_si512(x.cast()));
                d = _mm512_dpbusd_epi32(d, c1, _mm512_loadu_si512(x.add(64).cast()));
                d = _mm512_dpbusd_epi32(d, c2, _mm512_loadu_si512(x.add(128).cast()));
                d = _mm512_dpbusd_epi32(d, c3, _mm512_loadu_si512(x.add(192).cast()));
                _mm512_cvtepi32_ps(d)
            };
            for k in 0..K {
                let mut d = four(xs[k].lanes[0].as_ptr().add(STEP * i));
                if FINE_TOO {
                    d = _mm512_fmadd_ps(four(xs[k].lanes[1].as_ptr().add(STEP * i)), less, d);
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

    /// The kernels beside give the same numbers up to the order of their sums, with one, three and five inputs a matrix; with the
    /// second bits the numbers are those of the decoded weights.
    #[test]
    fn as_the_rows_beside() {
        if !on() {
            eprintln!("skipped: no AVX-512 VBMI");
            return;
        }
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
            assert!(if way != 1 { super::rows(&mut sets, &xs, None, Some(way == 2)) } else { tiledp_matmat_host_own_then(&mut sets, &xs, None, false, None) });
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
