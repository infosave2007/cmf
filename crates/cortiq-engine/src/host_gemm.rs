//! Host f32 GEMM split over the pool, on the packed micro-kernels of
//! `matrixmultiply` (FMA / AVX / AVX-512 on x86 picked at run time).
//!
//! Why it exists: off macOS the engine's f32 GEMM (`fcd_ops::gemm_nt`)
//! was a dot product per output on x86 machines without AVX-512 — every
//! output re-read a whole row of each operand, two loads per multiply —
//! and it split its rows in blocks of 128, so a 242-row product ran on two
//! threads. OmniVoice on a CPU (a 4-core AVX2 Xeon, 32 masked steps of a
//! 28-layer stack over 242 rows) spent most of its time there and in the
//! int8 dot kernels of the q8 projections. A packed kernel keeps a 8×8
//! block of the output in registers and streams both operands once per
//! block: the same arithmetic at the FMA units' rate.
//!
//! The q8 entry keeps the activations f32 (no activation quantization,
//! the device GEMM's contract) and converts each weight once for every row
//! of the batch. On AVX2 + FMA it runs its own kernel (`q8_avx2`): 16
//! weight rows over a block of columns are dequantized and transposed into
//! a panel that stays in L1, and a 6×16 tile of the output is accumulated
//! in twelve registers from it and six batch rows read in place — twelve
//! FMAs for eight loads, where the general 8×8 kernel of matrixmultiply
//! needs nine loads for eight. Elsewhere a block of weight rows is
//! dequantized to f32 in a buffer of the worker and multiplied there.

use crate::pool::Pool;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy)]
struct Out(*mut f32);
// SAFETY: workers write disjoint blocks of the output (see each caller).
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    /// The pointer (a method, so a closure captures the whole Send + Sync
    /// wrapper, not its raw field).
    fn ptr(self) -> *mut f32 {
        self.0
    }
}

/// Run `f(task)` for every task in `0..tasks` over the pool, one task a
/// pull from a shared cursor (tasks of a product are few and uneven).
pub(crate) fn run_tasks(pool: Option<&Pool>, tasks: usize, f: &(dyn Fn(usize) + Sync)) {
    match pool {
        Some(p) if tasks > 1 => {
            let next = AtomicUsize::new(0);
            p.run(&|_w, _n| loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= tasks {
                    break;
                }
                f(t);
            });
        }
        _ => (0..tasks).for_each(f),
    }
}

/// Participants of a pool job (the workers and the caller).
fn threads(pool: Option<&Pool>) -> usize {
    pool.map_or(1, |p| p.n_workers() + 1)
}

/// `c[m × n] = alpha · a[m × k] · b[k × n]`, every operand addressed by a
/// row stride and a column stride (in elements), on this thread.
///
/// # Safety
/// Every element the strides reach must be inside its allocation, and `c`
/// must not alias `a` or `b`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm_strided(
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    a: *const f32,
    rsa: isize,
    csa: isize,
    b: *const f32,
    rsb: isize,
    csb: isize,
    c: *mut f32,
    rsc: isize,
    csc: isize,
) {
    if m == 0 || n == 0 {
        return;
    }
    // SAFETY: forwarded from the caller.
    unsafe { matrixmultiply::sgemm(m, k, n, alpha, a, rsa, csa, b, rsb, csb, 0.0, c, rsc, csc) }
}

/// Output columns a task takes: a multiple of 16 (two 8-wide panels),
/// enough tasks for two a thread.
fn col_block(m: usize, row_blocks: usize, threads: usize) -> usize {
    let want = (2 * threads).div_ceil(row_blocks.max(1)).max(1);
    m.div_ceil(want).next_multiple_of(16).max(16).min(m.max(1))
}

/// `y[n × m] = x[n × k] · w[m × k]ᵀ`, all row-major, over the pool: the
/// output in blocks of up to 256 rows by a column width that gives every
/// thread two tasks.
pub fn gemm_nt(x: &[f32], w: &[f32], y: &mut [f32], n: usize, k: usize, m: usize, pool: Option<&Pool>) {
    assert!(x.len() >= n * k && w.len() >= m * k && y.len() >= n * m, "host_gemm::gemm_nt: buffers shorter than the shape");
    if n == 0 || m == 0 {
        return;
    }
    if k == 0 {
        y[..n * m].fill(0.0);
        return;
    }
    let th = if n * k * m >= 1 << 18 { threads(pool) } else { 1 };
    const RB: usize = 256;
    let rbs = n.div_ceil(RB);
    let cb = col_block(m, rbs, th);
    let cbs = m.div_ceil(cb);
    let yp = Out(y.as_mut_ptr());
    let task = |t: usize| {
        let (ri, ci) = (t / cbs, t % cbs);
        let (r0, c0) = (ri * RB, ci * cb);
        let (rn, cn) = (RB.min(n - r0), cb.min(m - c0));
        // SAFETY: the block [r0, r0 + rn) × [c0, c0 + cn) is inside x, w
        // and y (asserted above) and no other task writes it.
        unsafe {
            sgemm_strided(
                rn,
                k,
                cn,
                1.0,
                x.as_ptr().add(r0 * k),
                k as isize,
                1,
                w.as_ptr().add(c0 * k),
                1,
                k as isize,
                yp.ptr().add(r0 * m + c0),
                m as isize,
                1,
            )
        };
    };
    run_tasks(if th > 1 { pool } else { None }, rbs * cbs, &task);
}

/// `y[n × m] = x[n × k] · w[m × k]ᵀ` where the caller has no device arm of
/// its own left: the engine's `fcd_ops::gemm_nt` while a device is up (its
/// arms and probes unchanged), Accelerate on macOS, else the packed
/// kernels above.
pub(crate) fn gemm_nt_auto(x: &[f32], w: &[f32], y: &mut [f32], n: usize, k: usize, m: usize, pool: Option<&Pool>) {
    if crate::gpu::enabled_here() {
        crate::fcd_ops::gemm_nt(x, w, y, n, k, m, pool);
    } else if cfg!(target_os = "macos") {
        crate::fcd_ops::gemm_nt_host(x, w, y, n, k, m, pool);
    } else {
        gemm_nt(x, w, y, n, k, m, pool);
    }
}

thread_local! {
    /// A worker's dequantized block of weight rows (reused across calls).
    static WBLOCK: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `out[b × rows] = x[b × cols] · (scale_r · q[rows × cols] · field_c)ᵀ` for
/// an int8 weight with a scale per row and, for q8_2f, a field per column
/// (`q` the raw two's-complement bytes). Each task dequantizes a block of
/// weight rows (both scales folded in) into its own buffer and multiplies
/// the whole batch by it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn q8_gemm(
    q: &[u8],
    row_scale: &[f32],
    col_field: Option<&[f32]>,
    x: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    assert!(q.len() >= rows * cols && row_scale.len() >= rows && x.len() >= b * cols && out.len() >= b * rows, "host_gemm::q8_gemm: buffers shorter than the shape");
    assert!(col_field.is_none_or(|f| f.len() >= cols), "host_gemm::q8_gemm: column field shorter than the row");
    if b == 0 || rows == 0 {
        return;
    }
    let th = threads(pool);
    let op = Out(out.as_mut_ptr());
    #[cfg(target_arch = "x86_64")]
    if q8_avx2::available() {
        let pans = rows.div_ceil(q8_avx2::NR);
        let per = pans.div_ceil(2 * th).max(1);
        let task = |t: usize| {
            let (p0, p1) = (t * per, ((t + 1) * per).min(pans));
            WBLOCK.with(|buf| {
                let mut v = buf.borrow_mut();
                v.resize(q8_avx2::KC * q8_avx2::NR + 16, 0.0);
                let off = v.as_ptr().align_offset(64).min(16);
                let f = col_field.map_or(std::ptr::null(), |f| f.as_ptr());
                // SAFETY: AVX2 and FMA are present; the buffers hold the
                // shapes asserted above, the panel buffer KC × 16 floats
                // past `off`, and the output columns of panels p0..p1 are
                // this task's alone.
                unsafe {
                    q8_avx2::panels(q.as_ptr(), row_scale.as_ptr(), f, x.as_ptr(), b, rows, cols, op.ptr(), p0, p1, v.as_mut_ptr().add(off))
                };
            });
        };
        run_tasks(pool, pans.div_ceil(per), &task);
        return;
    }
    let cb = col_block(rows, 1, th).max(32).min(rows);
    let tasks = rows.div_ceil(cb);
    let task = |t: usize| {
        let o0 = t * cb;
        let on = cb.min(rows - o0);
        WBLOCK.with(|buf| {
            let mut wb = buf.borrow_mut();
            wb.resize(on * cols, 0.0);
            for (r, dst) in wb.chunks_exact_mut(cols).enumerate() {
                let s = row_scale[o0 + r];
                let src = &q[(o0 + r) * cols..(o0 + r + 1) * cols];
                match col_field {
                    Some(f) => {
                        for ((d, &v), &c) in dst.iter_mut().zip(src).zip(f) {
                            *d = (v as i8) as f32 * s * c;
                        }
                    }
                    None => {
                        for (d, &v) in dst.iter_mut().zip(src) {
                            *d = (v as i8) as f32 * s;
                        }
                    }
                }
            }
            // SAFETY: the column block [o0, o0 + on) of out is this task's
            // alone; x and the buffer hold the shapes asserted above.
            unsafe {
                sgemm_strided(
                    b,
                    cols,
                    on,
                    1.0,
                    x.as_ptr(),
                    cols as isize,
                    1,
                    wb.as_ptr(),
                    1,
                    cols as isize,
                    op.ptr().add(o0),
                    rows as isize,
                    1,
                )
            };
        });
    };
    run_tasks(pool, tasks, &task);
}

/// The AVX2 + FMA kernel of `q8_gemm` (see the module note).
#[cfg(target_arch = "x86_64")]
mod q8_avx2 {
    use std::arch::x86_64::*;

    /// Batch rows of a tile.
    const MR: usize = 6;
    /// Weight rows of a panel (output columns of a tile).
    pub(super) const NR: usize = 16;
    /// Columns of a panel: 16 KB of f32, in L1 beside six batch rows.
    pub(super) const KC: usize = 256;

    pub(super) fn available() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
    }

    /// 8 × 8 transpose: `out[k]` holds element `k` of every `r[j]`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn tr8(r: &[__m256; 8]) -> [__m256; 8] {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);
        let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
        [
            _mm256_permute2f128_ps::<0x20>(u0, u4),
            _mm256_permute2f128_ps::<0x20>(u1, u5),
            _mm256_permute2f128_ps::<0x20>(u2, u6),
            _mm256_permute2f128_ps::<0x20>(u3, u7),
            _mm256_permute2f128_ps::<0x31>(u0, u4),
            _mm256_permute2f128_ps::<0x31>(u1, u5),
            _mm256_permute2f128_ps::<0x31>(u2, u6),
            _mm256_permute2f128_ps::<0x31>(u3, u7),
        ]
    }

    /// Pack weight rows `0..rn` (≤ 16, `cols` bytes apart from `q`) over
    /// the columns `k0..k0 + kc` into `p[kc × 16]`:
    /// `p[k·16 + j] = q[j][k0 + k] · (s[j] · f[k0 + k])` (`f` null: 1),
    /// rows past `rn` zero.
    ///
    /// # Safety
    /// AVX2 and FMA present; `q`, `s` and `f` cover those rows and columns,
    /// `p` holds `kc × 16` floats.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn pack(q: *const u8, cols: usize, s: *const f32, f: *const f32, rn: usize, k0: usize, kc: usize, p: *mut f32) {
        // SAFETY: the reads and writes stay inside the ranges the caller
        // guarantees.
        unsafe {
            let mut sv = [0f32; NR];
            for (j, v) in sv.iter_mut().enumerate().take(rn) {
                *v = *s.add(j);
            }
            let s_lo = _mm256_loadu_ps(sv.as_ptr());
            let s_hi = _mm256_loadu_ps(sv.as_ptr().add(8));
            let zero = _mm256_setzero_ps();
            let kv = kc / 8 * 8;
            let mut k = 0;
            while k < kv {
                let mut lo = [zero; 8];
                let mut hi = [zero; 8];
                for j in 0..8 {
                    if j < rn {
                        let v = _mm_loadl_epi64(q.add(j * cols + k0 + k) as *const __m128i);
                        lo[j] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
                    }
                    if j + 8 < rn {
                        let v = _mm_loadl_epi64(q.add((j + 8) * cols + k0 + k) as *const __m128i);
                        hi[j] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
                    }
                }
                let (a, b) = (tr8(&lo), tr8(&hi));
                for kk in 0..8 {
                    let (sl, sh) = if f.is_null() {
                        (s_lo, s_hi)
                    } else {
                        let fk = _mm256_broadcast_ss(&*f.add(k0 + k + kk));
                        (_mm256_mul_ps(s_lo, fk), _mm256_mul_ps(s_hi, fk))
                    };
                    _mm256_storeu_ps(p.add((k + kk) * NR), _mm256_mul_ps(a[kk], sl));
                    _mm256_storeu_ps(p.add((k + kk) * NR + 8), _mm256_mul_ps(b[kk], sh));
                }
                k += 8;
            }
            while k < kc {
                let fk = if f.is_null() { 1.0 } else { *f.add(k0 + k) };
                for (j, &sj) in sv.iter().enumerate() {
                    *p.add(k * NR + j) = if j < rn { (*q.add(j * cols + k0 + k) as i8) as f32 * (sj * fk) } else { 0.0 };
                }
                k += 1;
            }
        }
    }

    /// The tile `c[M × nr]` (row stride `ldc`) from `a[M × kc]` (row
    /// stride `lda`) and the panel `p[kc × 16]`: added to `c` when `add`,
    /// else written.
    ///
    /// # Safety
    /// AVX2 and FMA present; every pointer covers the shape above.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn tile<const M: usize>(kc: usize, a: *const f32, lda: usize, p: *const f32, c: *mut f32, ldc: usize, nr: usize, add: bool) {
        // SAFETY: the reads and writes stay inside the shapes the caller
        // guarantees.
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 2]; M];
            for k in 0..kc {
                let b0 = _mm256_loadu_ps(p.add(k * NR));
                let b1 = _mm256_loadu_ps(p.add(k * NR + 8));
                for (i, ai) in acc.iter_mut().enumerate() {
                    let av = _mm256_broadcast_ss(&*a.add(i * lda + k));
                    ai[0] = _mm256_fmadd_ps(av, b0, ai[0]);
                    ai[1] = _mm256_fmadd_ps(av, b1, ai[1]);
                }
            }
            for (i, ai) in acc.iter().enumerate() {
                let ci = c.add(i * ldc);
                if nr == NR {
                    let (mut v0, mut v1) = (ai[0], ai[1]);
                    if add {
                        v0 = _mm256_add_ps(v0, _mm256_loadu_ps(ci));
                        v1 = _mm256_add_ps(v1, _mm256_loadu_ps(ci.add(8)));
                    }
                    _mm256_storeu_ps(ci, v0);
                    _mm256_storeu_ps(ci.add(8), v1);
                } else {
                    let mut t = [0f32; NR];
                    _mm256_storeu_ps(t.as_mut_ptr(), ai[0]);
                    _mm256_storeu_ps(t.as_mut_ptr().add(8), ai[1]);
                    for (j, &v) in t.iter().enumerate().take(nr) {
                        *ci.add(j) = if add { *ci.add(j) + v } else { v };
                    }
                }
            }
        }
    }

    /// Weight panels `pan0..pan1` (16 rows each) against every batch row:
    /// the output columns `16·pan0 .. min(16·pan1, rows)` of
    /// `out[b × rows] = x[b × cols] · (s · q · f)ᵀ`.
    ///
    /// # Safety
    /// AVX2 and FMA present; `q` holds `rows × cols` bytes, `s` `rows`
    /// floats, `f` null or `cols` floats, `x` `b × cols`, `out` `b × rows`,
    /// `buf` `KC × 16`; no other thread writes those output columns.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn panels(
        q: *const u8,
        s: *const f32,
        f: *const f32,
        x: *const f32,
        b: usize,
        rows: usize,
        cols: usize,
        out: *mut f32,
        pan0: usize,
        pan1: usize,
        buf: *mut f32,
    ) {
        // SAFETY: every offset below stays inside the shapes the caller
        // guarantees.
        unsafe {
            for pi in pan0..pan1 {
                let r0 = pi * NR;
                let rn = NR.min(rows - r0);
                let mut k0 = 0;
                while k0 < cols {
                    let kc = KC.min(cols - k0);
                    pack(q.add(r0 * cols), cols, s.add(r0), f, rn, k0, kc, buf);
                    let add = k0 > 0;
                    let mut i = 0;
                    while i < b {
                        let m = MR.min(b - i);
                        let (a, c) = (x.add(i * cols + k0), out.add(i * rows + r0));
                        match m {
                            6 => tile::<6>(kc, a, cols, buf, c, rows, rn, add),
                            5 => tile::<5>(kc, a, cols, buf, c, rows, rn, add),
                            4 => tile::<4>(kc, a, cols, buf, c, rows, rn, add),
                            3 => tile::<3>(kc, a, cols, buf, c, rows, rn, add),
                            2 => tile::<2>(kc, a, cols, buf, c, rows, rn, add),
                            _ => tile::<1>(kc, a, cols, buf, c, rows, rn, add),
                        }
                        i += m;
                    }
                    k0 += kc;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(x: &[f32], w: &[f32], n: usize, k: usize, m: usize) -> Vec<f32> {
        let mut y = vec![0f32; n * m];
        for i in 0..n {
            for o in 0..m {
                y[i * m + o] = (0..k).map(|j| x[i * k + j] as f64 * w[o * k + j] as f64).sum::<f64>() as f32;
            }
        }
        y
    }

    fn data(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn gemm_nt_matches_the_loop_on_odd_shapes() {
        let pool = Pool::new(3);
        for &(n, k, m) in &[(1, 7, 5), (17, 33, 49), (242, 64, 300), (300, 129, 70), (5, 1024, 1030)] {
            let (x, w) = (data(n * k, 1), data(m * k, 2));
            let want = naive(&x, &w, n, k, m);
            for p in [None, Some(&pool)] {
                let mut y = vec![f32::NAN; n * m];
                gemm_nt(&x, &w, &mut y, n, k, m, p);
                let err = y.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(err < 1e-4 * (k as f32).sqrt(), "{n}x{k}x{m}: max err {err}");
            }
        }
    }

    #[test]
    fn q8_gemm_matches_the_dequantized_product() {
        let pool = Pool::new(3);
        // tails of every kind: batch rows past a 6-row tile, weight rows past
        // a 16-row panel, columns past a 256-column block and past 8
        for &(b, rows, cols) in &[(37, 200, 96), (19, 33, 300), (242, 64, 520), (16, 7, 13)] {
            let q: Vec<u8> = data(rows * cols, 3).iter().map(|v| ((v * 127.0) as i8) as u8).collect();
            let scale: Vec<f32> = (0..rows).map(|r| 0.01 + r as f32 * 1e-4).collect();
            let x = data(b * cols, 4);
            let w: Vec<f32> = (0..rows * cols).map(|i| (q[i] as i8) as f32 * scale[i / cols]).collect();
            let tol = 1e-4 * (cols as f32 / 96.0).sqrt().max(1.0);
            let want = naive(&x, &w, b, cols, rows);
            for p in [None, Some(&pool)] {
                let mut out = vec![f32::NAN; b * rows];
                q8_gemm(&q, &scale, None, &x, b, rows, cols, &mut out, p);
                let err = out.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(err < tol, "{b}x{rows}x{cols}: max err {err}");
            }
            // a column field (q8_2f) is the same product with x scaled by it
            let field: Vec<f32> = (0..cols).map(|j| 0.5 + j as f32 / cols as f32).collect();
            let xf: Vec<f32> = x.iter().enumerate().map(|(i, v)| v * field[i % cols]).collect();
            let want = naive(&xf, &w, b, cols, rows);
            let mut out = vec![f32::NAN; b * rows];
            q8_gemm(&q, &scale, Some(&field), &x, b, rows, cols, &mut out, Some(&pool));
            let err = out.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < tol, "{b}x{rows}x{cols} field: max err {err}");
        }
    }
}
