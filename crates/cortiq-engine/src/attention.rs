//! Attention forward pass — GQA with RoPE, head masking, head-major KV.
//!
//! Two entry points:
//! - `multi_head_attention` — the historical f32-slice path with per-head
//!   masking (task masks); untouched, exercised by masked models.
//! - `qwen_attention` / `qwen_attention_pair` — the dense QTensor path:
//!   quantized-from-mmap weights, optional Qwen3.5 extras (per-head
//!   qk-norm, output gate, partial rotary). With extras off and f32
//!   weights the math is identical to the historical path.

use crate::kv_cache::LayerKvCache;
use crate::pool::Pool;
use crate::qtensor::QTensor;

/// Scale-less RMS normalization of one V head (Gemma-4):
/// x ← x / sqrt(mean(x²) + eps). No weight, no +1 — pure normalization.
fn vnorm_head(x: &mut [f32], eps: f64) {
    let ms = x.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>() / x.len().max(1) as f64;
    let inv = 1.0 / (ms + eps).sqrt() as f32;
    for a in x.iter_mut() {
        *a *= inv;
    }
}

/// Precompute RoPE inverse frequencies for a head dimension — powf is
/// paid once per model, not per (head × position × dim) in the hot loop.
pub fn rope_inv_freq(head_dim: usize, base: f32) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| 1.0 / base.powf(2.0 * i as f32 / head_dim as f32))
        .collect()
}

/// Hugging Face-compatible YaRN inverse frequencies. `head_dim` is the
/// rotary dimension (after partial_rotary_factor), not the full head width.
pub fn yarn_inv_freq(
    head_dim: usize,
    base: f32,
    factor: f32,
    original_max_position_embeddings: usize,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<f32> {
    let correction_dim = |rotations: f32| {
        (head_dim as f32
            * (original_max_position_embeddings as f32 / (rotations * 2.0 * std::f32::consts::PI))
                .ln())
            / (2.0 * base.ln())
    };
    let low = correction_dim(beta_fast).floor().max(0.0) as usize;
    let high = correction_dim(beta_slow)
        .ceil()
        .clamp(0.0, (head_dim / 2).saturating_sub(1) as f32) as usize;
    let denom = (high.saturating_sub(low)).max(1) as f32;
    (0..head_dim / 2)
        .map(|i| {
            let extrap = 1.0 / base.powf(2.0 * i as f32 / head_dim as f32);
            let interp = extrap / factor;
            let ramp = ((i.saturating_sub(low)) as f32 / denom).clamp(0.0, 1.0);
            let extrapolation = 1.0 - ramp;
            interp * (1.0 - extrapolation) + extrap * extrapolation
        })
        .collect()
}

/// Rotate one vector in place (RoPE, half-split pairing as in Llama/Qwen).
pub fn rope_rotate(x: &mut [f32], position: usize, inv_freq: &[f32]) {
    rope_rotate_scaled(x, position, inv_freq, 1.0);
}

/// RoPE with an optional post-processing scale on both cos and sin (YaRN).
thread_local! {
    /// (sin, cos) per rotary frequency for the position being rotated.
    static ROPE_TAB: std::cell::RefCell<Vec<(f32, f32)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Fill `tab` with `(position·freq).sin_cos()` per frequency — exactly the
/// values `rope_rotate_scaled` computes inline.
fn rope_table(tab: &mut Vec<(f32, f32)>, position: usize, inv_freq: &[f32]) {
    tab.clear();
    tab.extend(inv_freq.iter().map(|&freq| (position as f32 * freq).sin_cos()));
}

/// `rope_table` of an MRoPE row: frequency `i` turns by the position of
/// its interleaved axis.
fn mrope_table(tab: &mut Vec<(f32, f32)>, pos: [i64; 3], sections: [usize; 3], inv_freq: &[f32]) {
    tab.clear();
    tab.extend(
        inv_freq
            .iter()
            .enumerate()
            .map(|(i, &freq)| (pos[crate::sensenova::mrope_axis(i, sections)] as f32 * freq).sin_cos()),
    );
}

/// `rope_rotate_scaled` with the sin/cos precomputed (bit-identical).
#[inline]
fn rope_rotate_table(x: &mut [f32], tab: &[(f32, f32)], scale: f32) {
    let half = tab.len();
    for (i, &(sin, cos)) in tab.iter().enumerate() {
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = (x0 * cos - x1 * sin) * scale;
        x[i + half] = (x0 * sin + x1 * cos) * scale;
    }
}

pub fn rope_rotate_scaled(x: &mut [f32], position: usize, inv_freq: &[f32], scale: f32) {
    let half = inv_freq.len();
    for (i, &freq) in inv_freq.iter().enumerate() {
        let angle = position as f32 * freq;
        let (sin, cos) = angle.sin_cos();
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = (x0 * cos - x1 * sin) * scale;
        x[i + half] = (x0 * sin + x1 * cos) * scale;
    }
}

/// Single-head attention: softmax(Q·Kᵀ/√d)·V over a contiguous cache.
/// `k_cache`/`v_cache`: `[seq_len × head_dim]`.
/// Returns `([head_dim] output, [seq_len] attention probabilities)` —
/// the probabilities feed attention-importance accumulation for eviction.
pub fn attention_head(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    head_dim: usize,
    seq_len: usize,
) -> (Vec<f32>, Vec<f32>) {
    let scale = 1.0 / (head_dim as f32).sqrt();

    // These two loops are the decode-attention hot path: cost grows
    // linearly with the stored context, so they are NEON-vectorized
    // (regrouped summation only — same products).
    let mut scores = vec![0.0f32; seq_len];
    for s in 0..seq_len {
        let k = &k_cache[s * head_dim..(s + 1) * head_dim];
        scores[s] = dot_f32(q, k) * scale;
    }

    // Numerically stable softmax.
    let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        *s = (*s - max_score).exp();
        sum += *s;
    }
    if sum > 0.0 {
        for s in scores.iter_mut() {
            *s /= sum;
        }
    }

    let mut output = vec![0.0f32; head_dim];
    for s in 0..seq_len {
        let w = scores[s];
        if w.abs() < 1e-12 {
            continue;
        }
        let v = &v_cache[s * head_dim..(s + 1) * head_dim];
        axpy_f32(&mut output, v, w);
    }
    (output, scores)
}

/// f32 dot with 4 independent accumulators — NEON on aarch64, scalar
/// elsewhere. Same products as the sequential loop, regrouped sums.
#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return dot_f32_neon(a, b);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::qtensor::avx2_enabled() {
        return unsafe { dot_f32_avx2(a, b) };
    }
    #[allow(unreachable_code)]
    {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
}

/// f32 dot via AVX2/FMA (x86 mirror of `dot_f32_neon`; regrouped sums).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: callers pass equal-length slices.
    unsafe {
        use core::arch::x86_64::*;
        let n = a.len().min(b.len());
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut j = 0usize;
        while j + 16 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(j)), _mm256_loadu_ps(bp.add(j)), s0);
            s1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(j + 8)),
                _mm256_loadu_ps(bp.add(j + 8)),
                s1,
            );
            j += 16;
        }
        let acc = _mm256_add_ps(s0, s1);
        let hi = _mm256_extractf128_ps::<1>(acc);
        let q = _mm_add_ps(_mm256_castps256_ps128(acc), hi);
        let d = _mm_add_ps(q, _mm_movehl_ps(q, q));
        let s = _mm_add_ss(d, _mm_shuffle_ps::<1>(d, d));
        let mut sum = _mm_cvtss_f32(s);
        while j < n {
            sum += *ap.add(j) * *bp.add(j);
            j += 1;
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: callers pass equal-length slices (head_dim rows).
    unsafe {
        use core::arch::aarch64::*;
        let n = a.len().min(b.len());
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let (mut a0, mut a1, mut a2, mut a3) = (
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
        );
        let mut j = 0usize;
        while j + 16 <= n {
            a0 = vfmaq_f32(a0, vld1q_f32(ap.add(j)), vld1q_f32(bp.add(j)));
            a1 = vfmaq_f32(a1, vld1q_f32(ap.add(j + 4)), vld1q_f32(bp.add(j + 4)));
            a2 = vfmaq_f32(a2, vld1q_f32(ap.add(j + 8)), vld1q_f32(bp.add(j + 8)));
            a3 = vfmaq_f32(a3, vld1q_f32(ap.add(j + 12)), vld1q_f32(bp.add(j + 12)));
            j += 16;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        while j < n {
            sum += *ap.add(j) * *bp.add(j);
            j += 1;
        }
        sum
    }
}

/// exp(x) for one NEON vector — Cephes-style degree-6 polynomial,
/// |rel err| < 2e-7 on the softmax range. The batched-attend softmax
/// calls exp hundreds of millions of times per long prefill; libm's
/// scalar expf there would eat the whole GEMM win.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) unsafe fn vexpq_f32(x: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::float32x4_t {
    // SAFETY: pure register math.
    unsafe {
        use core::arch::aarch64::*;
        let x = vmaxq_f32(x, vdupq_n_f32(-87.0));
        let x = vminq_f32(x, vdupq_n_f32(88.0));
        let n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(std::f32::consts::LOG2_E)));
        // r = x − n·ln2, split hi/lo for accuracy (Cephes).
        let r = vfmsq_f32(x, n, vdupq_n_f32(0.693_359_4));
        let r = vfmsq_f32(r, n, vdupq_n_f32(-2.121_944_4e-4));
        let mut p = vdupq_n_f32(1.987_569_1e-4);
        p = vfmaq_f32(vdupq_n_f32(1.398_2e-3), p, r);
        p = vfmaq_f32(vdupq_n_f32(8.333_452e-3), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.166_579_6e-2), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.666_666_5e-1), p, r);
        p = vfmaq_f32(vdupq_n_f32(5.000_000_3e-1), p, r);
        let r2 = vmulq_f32(r, r);
        let e = vaddq_f32(vaddq_f32(vdupq_n_f32(1.0), r), vmulq_f32(p, r2));
        let pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(
            vcvtq_s32_f32(n),
            vdupq_n_s32(127),
        )));
        vmulq_f32(e, pow2)
    }
}

/// [`vexpq_f32`] of one number, the same steps and the same bits: a lone value
/// and a value in a vector have to agree (a matvec and the batch beside it).
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn exp_lane(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = n.mul_add(-0.693_359_4, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let mut p = 1.987_569_1e-4f32;
    for c in [1.398_2e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_3e-1] {
        p = p.mul_add(r, c);
    }
    let e = (1.0 + r) + p * (r * r);
    e * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

/// `exp` as the vector kernels of this target have it.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub(crate) fn exp_lane(x: f32) -> f32 {
    x.exp()
}

/// `g[i] = silu(g[i]) · u[i]`, the bits of `Act::Silu.combine`.
#[cfg(target_arch = "aarch64")]
pub(crate) fn silu_mul(g: &mut [f32], u: &[f32]) {
    use core::arch::aarch64::*;
    assert_eq!(g.len(), u.len());
    let whole = g.len() / 4 * 4;
    for (g, u) in g.chunks_exact_mut(4).zip(u.chunks_exact(4)) {
        // SAFETY: four values of each; NEON is in every aarch64 target.
        unsafe {
            let x = vld1q_f32(g.as_ptr());
            let s = vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0), vexpq_f32(vnegq_f32(x))));
            vst1q_f32(g.as_mut_ptr(), vmulq_f32(s, vld1q_f32(u.as_ptr())));
        }
    }
    for (g, u) in g[whole..].iter_mut().zip(&u[whole..]) {
        *g = crate::inference::silu(*g) * u;
    }
}

/// Numerically stable in-place softmax of one score row, the plain loop of
/// the targets without a vector form below (32-bit ARM, RISC-V, wasm).
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) fn softmax_row(row: &mut [f32]) {
    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in row.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

/// Numerically stable in-place softmax of one score row — vectorized
/// max / exp / sum on aarch64 (scalar exp only on the tail).
#[cfg(target_arch = "aarch64")]
pub(crate) fn softmax_row(row: &mut [f32]) {
    // SAFETY: slice reads/writes within bounds.
    unsafe {
        use core::arch::aarch64::*;
        let nn = row.len();
        let p = row.as_mut_ptr();
        let mut j = 0usize;
        let mut mv = vdupq_n_f32(f32::NEG_INFINITY);
        while j + 4 <= nn {
            mv = vmaxq_f32(mv, vld1q_f32(p.add(j)));
            j += 4;
        }
        let mut maxs = vmaxvq_f32(mv);
        while j < nn {
            maxs = maxs.max(*p.add(j));
            j += 1;
        }
        if maxs == f32::NEG_INFINITY {
            return;
        }
        let mvv = vdupq_n_f32(maxs);
        let mut sumv = vdupq_n_f32(0.0);
        j = 0;
        while j + 4 <= nn {
            let e = vexpq_f32(vsubq_f32(vld1q_f32(p.add(j)), mvv));
            vst1q_f32(p.add(j), e);
            sumv = vaddq_f32(sumv, e);
            j += 4;
        }
        let mut sum = vaddvq_f32(sumv);
        while j < nn {
            let e = (*p.add(j) - maxs).exp();
            *p.add(j) = e;
            sum += e;
            j += 1;
        }
        if sum > 0.0 {
            let inv = vdupq_n_f32(1.0 / sum);
            j = 0;
            while j + 4 <= nn {
                vst1q_f32(p.add(j), vmulq_f32(vld1q_f32(p.add(j)), inv));
                j += 4;
            }
            while j < nn {
                *p.add(j) *= 1.0 / sum;
                j += 1;
            }
        }
    }
}

/// Numerically stable in-place softmax of one score row on x86-64:
/// AVX2 max / exp / sum (the NEON twin's Cephes polynomial), scalar on a
/// CPU without AVX2/FMA. The batched chunk attend's softmax.
#[cfg(target_arch = "x86_64")]
pub(crate) fn softmax_row(row: &mut [f32]) {
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: both features were just detected on this CPU.
        return unsafe { softmax_row_avx2(row) };
    }
    let maxs = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if maxs == f32::NEG_INFINITY {
        return;
    }
    let mut sum = 0f32;
    for v in row.iter_mut() {
        *v = (*v - maxs).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

/// exp(x) for one AVX2 vector — the Cephes degree-6 polynomial of
/// `vexpq_f32`, |rel err| < 2e-7 on the softmax range.
///
/// # Safety
/// The caller has checked `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_avx2(x: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let x = _mm256_max_ps(x, _mm256_set1_ps(-87.0));
    let x = _mm256_min_ps(x, _mm256_set1_ps(88.0));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
    ));
    // r = x − n·ln2, split hi/lo for accuracy (Cephes).
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
    let mut p = _mm256_set1_ps(1.987_569_1e-4);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.398_2e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_452e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_579_6e-2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_5e-1));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.000_000_3e-1));
    let r2 = _mm256_mul_ps(r, r);
    let e = _mm256_fmadd_ps(p, r2, _mm256_add_ps(_mm256_set1_ps(1.0), r));
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        _mm256_cvtps_epi32(n),
        _mm256_set1_epi32(127),
    )));
    _mm256_mul_ps(e, pow2)
}

/// The AVX2 body of the x86 `softmax_row`.
///
/// # Safety
/// The caller has checked `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_row_avx2(row: &mut [f32]) {
    use core::arch::x86_64::*;
    // SAFETY: every access is within row[..nn].
    unsafe {
        let nn = row.len();
        let p = row.as_mut_ptr();
        let mut j = 0usize;
        let mut mv = _mm256_set1_ps(f32::NEG_INFINITY);
        while j + 8 <= nn {
            mv = _mm256_max_ps(mv, _mm256_loadu_ps(p.add(j)));
            j += 8;
        }
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), mv);
        let mut maxs = lanes.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        while j < nn {
            maxs = maxs.max(*p.add(j));
            j += 1;
        }
        if maxs == f32::NEG_INFINITY {
            return;
        }
        let mvv = _mm256_set1_ps(maxs);
        let mut sumv = _mm256_setzero_ps();
        j = 0;
        while j + 8 <= nn {
            let e = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(p.add(j)), mvv));
            _mm256_storeu_ps(p.add(j), e);
            sumv = _mm256_add_ps(sumv, e);
            j += 8;
        }
        _mm256_storeu_ps(lanes.as_mut_ptr(), sumv);
        let mut sum: f32 = lanes.iter().sum();
        while j < nn {
            let e = (*p.add(j) - maxs).exp();
            *p.add(j) = e;
            sum += e;
            j += 1;
        }
        if sum > 0.0 {
            let inv = _mm256_set1_ps(1.0 / sum);
            j = 0;
            while j + 8 <= nn {
                _mm256_storeu_ps(p.add(j), _mm256_mul_ps(_mm256_loadu_ps(p.add(j)), inv));
                j += 8;
            }
            while j < nn {
                *p.add(j) *= 1.0 / sum;
                j += 1;
            }
        }
    }
}

/// `acc += w · row` (f32 axpy) — NEON on aarch64, scalar elsewhere.
#[inline]
pub(crate) fn axpy_f32(acc: &mut [f32], row: &[f32], w: f32) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return axpy_f32_neon(acc, row, w);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::qtensor::avx2_enabled() {
        return unsafe { axpy_f32_avx2(acc, row, w) };
    }
    #[allow(unreachable_code)]
    {
        for (a, &r) in acc.iter_mut().zip(row) {
            *a += w * r;
        }
    }
}

/// f32 axpy via AVX2/FMA (x86 mirror of `axpy_f32_neon`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(acc: &mut [f32], row: &[f32], w: f32) {
    // SAFETY: callers pass equal-length slices (head_dim rows).
    unsafe {
        use core::arch::x86_64::*;
        let n = acc.len().min(row.len());
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let wv = _mm256_set1_ps(w);
        let mut j = 0usize;
        while j + 8 <= n {
            let v = _mm256_fmadd_ps(wv, _mm256_loadu_ps(rp.add(j)), _mm256_loadu_ps(ap.add(j)));
            _mm256_storeu_ps(ap.add(j), v);
            j += 8;
        }
        while j < n {
            *ap.add(j) += w * *rp.add(j);
            j += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_f32_neon(acc: &mut [f32], row: &[f32], w: f32) {
    // SAFETY: callers pass equal-length slices (head_dim rows).
    unsafe {
        use core::arch::aarch64::*;
        let n = acc.len().min(row.len());
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let wv = vdupq_n_f32(w);
        let mut j = 0usize;
        while j + 4 <= n {
            let v = vfmaq_f32(vld1q_f32(ap.add(j)), wv, vld1q_f32(rp.add(j)));
            vst1q_f32(ap.add(j), v);
            j += 4;
        }
        while j < n {
            *ap.add(j) += w * *rp.add(j);
            j += 1;
        }
    }
}

/// Multi-head GQA attention for one position.
///
/// - `active_heads[h]` — Q-head mask; a KV group whose Q heads are ALL
///   dead is neither projected nor cached (GQA-skip: no FLOPs, no memory).
/// - KV cache is head-major: per-head reads are contiguous slices,
///   no per-head gather copies.
///
/// Weights: `wq [num_heads·head_dim, hidden]`, `wk/wv [num_kv·head_dim, hidden]`,
/// `wo [hidden, num_heads·head_dim]`. Returns `[hidden_size]`.
#[allow(clippy::too_many_arguments)]
pub fn multi_head_attention(
    hidden: &[f32],
    wq: &[f32],
    wk: &[f32],
    wv: &[f32],
    wo: &[f32],
    cache: &mut LayerKvCache,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    hidden_size: usize,
    position: usize,
    active_heads: &[bool],
    inv_freq: &[f32],
) -> Vec<f32> {
    let heads_per_kv = num_heads / num_kv_heads;
    let head_alive = |h: usize| -> bool { active_heads.get(h).copied().unwrap_or(true) };
    // A KV group lives while at least one of its Q heads lives.
    let group_alive: Vec<bool> = (0..num_kv_heads)
        .map(|g| (0..heads_per_kv).any(|i| head_alive(g * heads_per_kv + i)))
        .collect();

    // ── Q projection (live heads only) ──
    let mut q_all = vec![0.0f32; num_heads * head_dim];
    for h in 0..num_heads {
        if !head_alive(h) {
            continue;
        }
        for d in 0..head_dim {
            let row = (h * head_dim + d) * hidden_size;
            let mut sum = 0.0f32;
            for j in 0..hidden_size {
                sum += wq[row + j] * hidden[j];
            }
            q_all[h * head_dim + d] = sum;
        }
        rope_rotate(
            &mut q_all[h * head_dim..(h + 1) * head_dim],
            position,
            inv_freq,
        );
    }

    // ── K/V projection (live groups only) ──
    let mut k_new = vec![0.0f32; num_kv_heads * head_dim];
    let mut v_new = vec![0.0f32; num_kv_heads * head_dim];
    for g in 0..num_kv_heads {
        if !group_alive[g] {
            continue;
        }
        for d in 0..head_dim {
            let row = (g * head_dim + d) * hidden_size;
            let (mut ks, mut vs) = (0.0f32, 0.0f32);
            for j in 0..hidden_size {
                ks += wk[row + j] * hidden[j];
                vs += wv[row + j] * hidden[j];
            }
            k_new[g * head_dim + d] = ks;
            v_new[g * head_dim + d] = vs;
        }
        rope_rotate(
            &mut k_new[g * head_dim..(g + 1) * head_dim],
            position,
            inv_freq,
        );
    }

    cache.append(&k_new, &v_new, &group_alive);

    // ── Per-head attention over contiguous head-major slices ──
    let mut attn_out = vec![0.0f32; num_heads * head_dim];
    let mut imp = vec![0.0f32; cache.seq_len];
    for h in 0..num_heads {
        if !head_alive(h) {
            continue; // dead head contributes zeros
        }
        let g = h / heads_per_kv;
        let stored = cache.head_len(g);
        if stored == 0 {
            continue;
        }
        let _ = stored;
        let (out, probs) = cache.attend(&q_all[h * head_dim..(h + 1) * head_dim], g);
        attn_out[h * head_dim..(h + 1) * head_dim].copy_from_slice(&out);
        for (dst, &p) in imp.iter_mut().zip(&probs) {
            *dst += p;
        }
    }
    // A position's importance is the probability mass that reads it —
    // accumulated for importance-aware eviction.
    cache.accumulate_imp(&imp);

    // ── Output projection ──
    let mut output = vec![0.0f32; hidden_size];
    for i in 0..hidden_size {
        let mut sum = 0.0f32;
        let row = i * num_heads * head_dim;
        for j in 0..(num_heads * head_dim) {
            sum += wo[row + j] * attn_out[j];
        }
        output[i] = sum;
    }
    output
}

/// Fused two-position GQA attention: Q/K/V/O weight rows are streamed
/// from memory once for both positions; the attention itself runs
/// sequentially (position p first — its K/V must be in the cache before
/// position p+1 attends). Dense-only (no head mask): the speculative
/// path uses it for draft verification. Bit-identical to two calls of
/// `multi_head_attention`.
#[allow(clippy::too_many_arguments)]
pub fn multi_head_attention_pair(
    hidden1: &[f32],
    hidden2: &[f32],
    wq: &[f32],
    wk: &[f32],
    wv: &[f32],
    wo: &[f32],
    cache: &mut LayerKvCache,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    hidden_size: usize,
    position: usize,
    inv_freq: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let heads_per_kv = num_heads / num_kv_heads;

    // ── Fused projections: each weight row read once, two dots ──
    let qk_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let mut q1 = vec![0.0f32; qk_dim];
    let mut q2 = vec![0.0f32; qk_dim];
    let mut k1 = vec![0.0f32; kv_dim];
    let mut k2 = vec![0.0f32; kv_dim];
    let mut v1 = vec![0.0f32; kv_dim];
    let mut v2 = vec![0.0f32; kv_dim];
    let proj2 = |w: &[f32], o1: &mut [f32], o2: &mut [f32]| {
        for (o, (d1, d2)) in o1.iter_mut().zip(o2.iter_mut()).enumerate() {
            let row = &w[o * hidden_size..(o + 1) * hidden_size];
            let (mut s1, mut s2) = (0.0f32, 0.0f32);
            for j in 0..hidden_size {
                s1 += row[j] * hidden1[j];
                s2 += row[j] * hidden2[j];
            }
            *d1 = s1;
            *d2 = s2;
        }
    };
    proj2(wq, &mut q1, &mut q2);
    proj2(wk, &mut k1, &mut k2);
    proj2(wv, &mut v1, &mut v2);

    for h in 0..num_heads {
        rope_rotate(
            &mut q1[h * head_dim..(h + 1) * head_dim],
            position,
            inv_freq,
        );
        rope_rotate(
            &mut q2[h * head_dim..(h + 1) * head_dim],
            position + 1,
            inv_freq,
        );
    }
    for g in 0..num_kv_heads {
        rope_rotate(
            &mut k1[g * head_dim..(g + 1) * head_dim],
            position,
            inv_freq,
        );
        rope_rotate(
            &mut k2[g * head_dim..(g + 1) * head_dim],
            position + 1,
            inv_freq,
        );
    }

    // ── Sequential attention: p, then p+1 (causal dependency) ──
    let alive = vec![true; num_kv_heads];
    let attend = |q_all: &[f32], cache: &LayerKvCache| -> Vec<f32> {
        let mut attn_out = vec![0.0f32; qk_dim];
        let mut imp = vec![0.0f32; cache.seq_len];
        for h in 0..num_heads {
            let g = h / heads_per_kv;
            let stored = cache.head_len(g);
            if stored == 0 {
                continue;
            }
            let _ = stored;
            let (out, probs) = cache.attend(&q_all[h * head_dim..(h + 1) * head_dim], g);
            attn_out[h * head_dim..(h + 1) * head_dim].copy_from_slice(&out);
            for (dst, &p) in imp.iter_mut().zip(&probs) {
                *dst += p;
            }
        }
        attn_out.extend_from_slice(&imp); // carry imp back to the caller
        attn_out
    };

    cache.append(&k1, &v1, &alive);
    let mut a1 = attend(&q1, cache);
    let imp1 = a1.split_off(qk_dim);
    cache.accumulate_imp(&imp1);

    cache.append(&k2, &v2, &alive);
    let mut a2 = attend(&q2, cache);
    let imp2 = a2.split_off(qk_dim);
    cache.accumulate_imp(&imp2);

    // ── Fused output projection ──
    let mut out1 = vec![0.0f32; hidden_size];
    let mut out2 = vec![0.0f32; hidden_size];
    for i in 0..hidden_size {
        let row = &wo[i * qk_dim..(i + 1) * qk_dim];
        let (mut s1, mut s2) = (0.0f32, 0.0f32);
        for j in 0..qk_dim {
            s1 += row[j] * a1[j];
            s2 += row[j] * a2[j];
        }
        out1[i] = s1;
        out2[i] = s2;
    }
    (out1, out2)
}

/// Per-head RMS norm with weight (qk-norm). Follows the model's norm
/// style: Qwen3.5/Qwen3-Next are zero-centered `x̂·(1+w)` (gemma-style),
/// classic Qwen/Llama are `x̂·w` — same authority as the layer norms.
#[inline]
pub(crate) fn rmsnorm_head(x: &mut [f32], w: &[f32], eps: f64, style: cortiq_core::NormStyle) {
    let mut ss = 0f64;
    for &v in x.iter() {
        ss += (v as f64) * (v as f64);
    }
    let inv = (1.0 / (ss / x.len() as f64 + eps).sqrt()) as f32;
    match style {
        cortiq_core::NormStyle::Qwen => {
            for (v, &wi) in x.iter_mut().zip(w) {
                *v = *v * inv * wi;
            }
        }
        cortiq_core::NormStyle::Gemma => {
            for (v, &wi) in x.iter_mut().zip(w) {
                *v = *v * inv * (1.0 + wi);
            }
        }
    }
}

/// Interleaved-MRoPE positions of a prompt's rows (SenseNova-Loop image
/// prompts): row `position - base` rotates frequency `i` by its
/// `sensenova::mrope_axis` position instead of the plain one.
#[derive(Clone, Copy)]
pub struct MropeView<'a> {
    pub base: usize,
    pub pos: &'a [[i64; 3]],
    pub sections: [usize; 3],
}

/// Dense attention configuration (no head masks — masked execution uses
/// the historical path).
#[derive(Clone, Copy)]
pub struct QwenAttnCfg<'a> {
    /// MRoPE rows of the prompt being prefilled (None: plain RoPE).
    pub mrope: Option<MropeView<'a>>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub hidden_size: usize,
    pub position: usize,
    /// len = rotary_dim / 2
    pub inv_freq: &'a [f32],
    /// ≤ head_dim; RoPE rotates only the first `rotary_dim` dims.
    pub rotary_dim: usize,
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    /// Qwen3.5: wq rows = 2·nh·hd, per-head [q(hd); gate(hd)];
    /// attention output is multiplied by sigmoid(gate) before o_proj.
    pub output_gate: bool,
    /// Laguna: separate projection followed by softplus. Bool = per-head
    /// projection (broadcast across head_dim), false = per-element.
    pub softplus_gate: Option<(&'a QTensor, bool)>,
    /// Multiplier applied to both RoPE cos and sin (YaRN attention factor).
    pub rope_scale: f32,
    pub rms_eps: f64,
    /// Attention score scale (1/√head_dim unless the arch overrides).
    pub scale: f32,
    /// Gemma-2 attention-logit soft-capping: scores pass tanh(s/c)·c
    /// before the softmax. 0.0 = off.
    pub softcap: f32,
    /// Sliding-window width: attend only the last N positions (Gemma-3
    /// local layers). None = full context.
    pub window: Option<usize>,
    /// Scale-less RMS normalization of each V head before it enters
    /// the cache (Gemma-4).
    pub v_norm: bool,
    /// HunYuan dense: the per-head q/k RMSNorm runs AFTER RoPE
    /// (`ModelArch::qk_norm_after_rope`). False = norm, then rotate.
    pub qk_norm_after_rope: bool,
    /// `softplus_gate` applies sigmoid instead of softplus (Spark-X2.5's
    /// head-wise output gate; Laguna's is softplus).
    pub gate_sigmoid: bool,
    /// Norm-weight semantics for qk-norm (same as the layer norms).
    pub norm_style: cortiq_core::NormStyle,
    /// Qwen2-family q/k/v projection biases (added after the matvecs).
    pub bias: Option<(&'a [f32], &'a [f32], &'a [f32])>,
    pub pool: Option<&'a Pool>,
    /// Width of each V head, ≤ `head_dim` (MiMo-V2: 128 against 192-wide
    /// Q/K heads; every other family: `head_dim`). V projects to
    /// `num_kv_heads·v_head_dim`, is zero-padded to `head_dim` per head
    /// inside the KV cache (the pad rows carry no value, so the attend's
    /// pad dims come out exactly 0), and the attention output is
    /// compacted back to `num_heads·v_head_dim` before o_proj.
    pub v_head_dim: usize,
    /// The rows V projects, when they are not the layer's normed input (Ripple's value
    /// residual: `lerp(embedding, normed, blend)`), laid out as that input is: one position's
    /// row, a pair's two, a chunk's `b`. None = V reads what Q and K read.
    pub value_in: Option<&'a [f32]>,
}

/// `[n × vd]` heads → `[n × hd]`, each head zero-padded at its tail (a V
/// row narrower than the cache's head width). A no-copy move when vd == hd.
pub(crate) fn pad_heads(src: Vec<f32>, n: usize, vd: usize, hd: usize) -> Vec<f32> {
    if vd == hd {
        return src;
    }
    assert!(
        vd < hd && src.len() == n * vd,
        "pad_heads: {} values for {n} heads of {vd} (cache width {hd})",
        src.len()
    );
    let mut out = take_buf(n * hd);
    for h in 0..n {
        out[h * hd..h * hd + vd].copy_from_slice(&src[h * vd..(h + 1) * vd]);
    }
    let mut src = src;
    recycle_buf(&mut src);
    out
}

/// `[rows × n × hd]` → `[rows × n × vd]`: drop each head's pad tail (the
/// inverse of `pad_heads` on the attention output, before o_proj).
pub(crate) fn compact_heads(src: Vec<f32>, n: usize, hd: usize, vd: usize) -> Vec<f32> {
    if vd == hd {
        return src;
    }
    let rows = src.len() / (n * hd);
    assert!(
        vd < hd && src.len() == rows * n * hd,
        "compact_heads: {} values for {n} heads of {hd}",
        src.len()
    );
    let mut out = take_buf(rows * n * vd);
    for r in 0..rows * n {
        out[r * vd..(r + 1) * vd].copy_from_slice(&src[r * hd..r * hd + vd]);
    }
    let mut src = src;
    recycle_buf(&mut src);
    out
}

/// V narrower than the head width is compacted out of the attention
/// output before o_proj, which leaves no defined width for an output gate
/// (Qwen3.5 / Laguna gates are head_dim wide). The loader refuses the
/// combination; this keeps a hand-built cfg from running it silently.
#[inline]
fn check_v_width(cfg: &QwenAttnCfg) {
    assert!(
        cfg.v_head_dim > 0 && cfg.v_head_dim <= cfg.head_dim,
        "v_head_dim {} must be in 1..={}",
        cfg.v_head_dim,
        cfg.head_dim
    );
    assert!(
        cfg.v_head_dim == cfg.head_dim || (!cfg.output_gate && cfg.softplus_gate.is_none()),
        "an attention output gate needs V heads as wide as Q/K heads"
    );
}

/// A layer's sinks are one logit per Q head; anything else is a loader
/// bug that would otherwise attend with some other head's sink.
#[inline]
fn check_sinks(cache: &LayerKvCache, nh: usize) {
    if let Some(s) = cache.sinks.as_deref() {
        assert_eq!(
            s.len(),
            nh,
            "layer sinks: {} logits for {nh} Q heads",
            s.len()
        );
    }
}

/// The learned sink logits of the Q heads `[h0, h1)` of `cache`'s layer
/// (empty when the layer has none).
#[inline]
fn sink_slice(cache: &LayerKvCache, h0: usize, h1: usize) -> &[f32] {
    match cache.sinks.as_deref() {
        Some(s) => &s[h0..h1],
        None => &[],
    }
}

thread_local! {
    /// Recycled projection/attention buffers: the dense attention path
    /// consumed ~7 fresh Vecs per layer per token (roadmap §3 P0).
    static PROJ_FREE: std::cell::RefCell<Vec<Vec<f32>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Take a zeroed buffer of length `n` from the freelist (or allocate).
pub(crate) fn take_buf(n: usize) -> Vec<f32> {
    let mut b = PROJ_FREE.with(|f| f.borrow_mut().pop()).unwrap_or_default();
    b.clear();
    b.resize(n, 0.0);
    b
}

/// Return a buffer to the freelist (leaves an empty Vec behind).
pub(crate) fn recycle_buf(b: &mut Vec<f32>) {
    let b = std::mem::take(b);
    if b.capacity() > 0 {
        PROJ_FREE.with(|f| {
            let mut f = f.borrow_mut();
            if f.len() < 16 {
                f.push(b);
            }
        });
    }
}

struct Projected {
    q: Vec<f32>,
    gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl Drop for Projected {
    fn drop(&mut self) {
        recycle_buf(&mut self.q);
        recycle_buf(&mut self.gate);
        recycle_buf(&mut self.k);
        recycle_buf(&mut self.v);
    }
}

/// Project + split gate + qk-norm + partial RoPE for one position.
fn project_position(
    hidden: &[f32],
    wq: &QTensor,
    wk: &QTensor,
    wv: &QTensor,
    cfg: &QwenAttnCfg,
    position: usize,
) -> Projected {
    let (q_raw, k, v) = project_matvecs(hidden, wq, wk, wv, cfg);
    finish_projection(q_raw, k, v, cfg, position)
}

/// The Q/K/V matvecs of one position (GPU batch or fused CPU dispatch).
fn project_matvecs(
    hidden: &[f32],
    wq: &QTensor,
    wk: &QTensor,
    wv: &QTensor,
    cfg: &QwenAttnCfg,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (_, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let mut q_raw = take_buf(wq.rows());
    let mut k = take_buf(nkv * hd);
    // V heads may be narrower than Q/K (MiMo-V2); padded before the cache.
    let mut v = take_buf(nkv * cfg.v_head_dim);
    if let Some(vin) = cfg.value_in {
        // V has a row of its own: Q and K as one job, V as another.
        QTensor::matvec_many(
            [wq, wk],
            hidden,
            [q_raw.as_mut_slice(), k.as_mut_slice()],
            cfg.pool,
        );
        wv.matvec(&vin[..hidden.len()], &mut v, cfg.pool);
        return (q_raw, k, v);
    }
    // QKV in ONE device submission (этап 4): three matvecs, one poll —
    // gated by the same discrete-card threshold as every GPU op. Any
    // refusal (budget/dtype/shard) falls through to the CPU path.
    // Runtime probe (Batch class): the batch either amortizes its
    // submit+poll on this driver stack or the fused CPU dispatch wins.
    let mut done = false;
    // Prism matrices need one descriptor-aware FWHT per projection, while the
    // fused batch job has no transform metadata.  Bypassing that unsupported
    // probe is deliberate: matvec_many sees the Prism contract and routes
    // each matrix through the correct per-op GPU kernel instead of putting the
    // whole Q/K/V set in cpu_scope after a structural batch decline.
    let prism_projections =
        wq.has_prism_contract() || wk.has_prism_contract() || wv.has_prism_contract();
    if !prism_projections
        && crate::gpu::enabled_here()
        && (wq.rows() >= crate::gpu::min_rows() || wq.is_q1()) {
        let arm = if wq.is_q1() && crate::gpu::q1_force() {
            crate::gpu::ProbeArm::Gpu
        } else {
            crate::gpu::probe_arm(crate::gpu::OpClass::Batch)
        };
        match arm {
            crate::gpu::ProbeArm::Gpu => {
                if let (Some((m, jq)), Some((_, jk)), Some((_, jv))) = (
                    crate::qtensor::gpu_batch_job(wq, hidden),
                    crate::qtensor::gpu_batch_job(wk, hidden),
                    crate::qtensor::gpu_batch_job(wv, hidden),
                ) {
                    let t0 = std::time::Instant::now();
                    done = crate::gpu::matvec_batch(
                        &m,
                        &[jq, jk, jv],
                        &mut [q_raw.as_mut_slice(), k.as_mut_slice(), v.as_mut_slice()],
                    );
                    if done {
                        crate::gpu::probe_record(crate::gpu::OpClass::Batch, true, t0.elapsed());
                    } else {
                        crate::gpu::probe_note_decline(crate::gpu::OpClass::Batch);
                    }
                } else {
                    // No batch job could be built for these weights —
                    // structural, and silence would leave the class
                    // alternating for the life of the process.
                    crate::gpu::probe_note_decline(crate::gpu::OpClass::Batch);
                }
            }
            crate::gpu::ProbeArm::CpuTimed => {
                let t0 = std::time::Instant::now();
                crate::gpu::cpu_scope(|| {
                    QTensor::matvec_many(
                        [wq, wk, wv],
                        hidden,
                        [q_raw.as_mut_slice(), k.as_mut_slice(), v.as_mut_slice()],
                        cfg.pool,
                    )
                });
                crate::gpu::probe_record(crate::gpu::OpClass::Batch, false, t0.elapsed());
                done = true;
            }
            crate::gpu::ProbeArm::Cpu => {
                crate::gpu::cpu_scope(|| {
                    QTensor::matvec_many(
                        [wq, wk, wv],
                        hidden,
                        [q_raw.as_mut_slice(), k.as_mut_slice(), v.as_mut_slice()],
                        cfg.pool,
                    )
                });
                done = true;
            }
        }
    }
    if !done {
        // Multi-matrix job: Q, K and V projections under one pool dispatch.
        QTensor::matvec_many(
            [wq, wk, wv],
            hidden,
            [q_raw.as_mut_slice(), k.as_mut_slice(), v.as_mut_slice()],
            cfg.pool,
        );
    }
    (q_raw, k, v)
}

/// Everything between the QKV matvecs and the attend: bias, gate
/// split, qk-norm, partial RoPE (the shared tail of `project_position`).
pub(crate) fn finish_projection_debug(
    q_raw: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    cfg: &QwenAttnCfg,
    position: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let p = finish_projection(q_raw, k, v, cfg, position);
    (p.q.clone(), p.gate.clone(), p.k.clone(), p.v.clone())
}

/// Per-head qk-norm and partial RoPE in the architecture's order. Qwen3
/// (and every family before HunYuan) norms, then rotates; HunYuan dense
/// rotates, then norms — `cfg.qk_norm_after_rope`. The V norm (Gemma-4)
/// is independent of both and stays with the caller.
pub(crate) fn qk_norm_and_rope(
    cfg: &QwenAttnCfg,
    q: &mut [f32],
    k: &mut [f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    position: usize,
) {
    let rd = cfg.rotary_dim.min(hd);
    let norm = |q: &mut [f32], k: &mut [f32]| {
        if let Some(qw) = cfg.q_norm {
            for h in 0..nh {
                rmsnorm_head(&mut q[h * hd..h * hd + hd], qw, cfg.rms_eps, cfg.norm_style);
            }
        }
        if let Some(kw) = cfg.k_norm {
            for g in 0..nkv {
                rmsnorm_head(&mut k[g * hd..g * hd + hd], kw, cfg.rms_eps, cfg.norm_style);
            }
        }
    };
    // A layer with no RoPE still may have a non-empty pipeline-wide
    // frequency table (Flint's full-attention layers are exactly that
    // profile).  There is no zero-width head slice to rotate: constructing
    // a table from the global frequencies and passing it to that slice used
    // to index `x[0]` and panic before its first token.
    if rd == 0 {
        norm(q, k);
        return;
    }

    // One sin/cos table per position, shared by every head: the angle of
    // frequency i does not depend on the head, and `rope_rotate_scaled`
    // recomputed it for each of the nh + nkv heads — 1152 libm `sin_cos`
    // a layer on MiniCPM5-2B (16 + 2 heads × 64). Same angle expression,
    // same sin_cos, same rotation → bit-identical.
    let rope = |q: &mut [f32], k: &mut [f32]| {
        ROPE_TAB.with(|t| {
            let mut t = t.borrow_mut();
            match cfg.mrope.filter(|m| position >= m.base && position - m.base < m.pos.len()) {
                Some(m) => mrope_table(&mut t, m.pos[position - m.base], m.sections, &cfg.inv_freq[..rd / 2]),
                None => rope_table(&mut t, position, &cfg.inv_freq[..rd / 2]),
            }
            for h in 0..nh {
                rope_rotate_table(&mut q[h * hd..h * hd + rd], &t, cfg.rope_scale);
            }
            for g in 0..nkv {
                rope_rotate_table(&mut k[g * hd..g * hd + rd], &t, cfg.rope_scale);
            }
        })
    };
    if cfg.qk_norm_after_rope {
        rope(q, k);
        norm(q, k);
    } else {
        norm(q, k);
        rope(q, k);
    }
}

fn finish_projection(
    mut q_raw: Vec<f32>,
    mut k: Vec<f32>,
    mut v: Vec<f32>,
    cfg: &QwenAttnCfg,
    position: usize,
) -> Projected {
    let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    if let Some((bq, bk, bv)) = cfg.bias {
        for (x, b) in q_raw.iter_mut().zip(bq) {
            *x += b;
        }
        for (x, b) in k.iter_mut().zip(bk) {
            *x += b;
        }
        for (x, b) in v.iter_mut().zip(bv) {
            *x += b;
        }
    }

    // Gate split: per-head [q(hd); gate(hd)] (vmfcore/HF convention).
    let (mut q, gate) = if cfg.output_gate {
        let mut qn = take_buf(nh * hd);
        let mut g = take_buf(nh * hd);
        for h in 0..nh {
            let src = h * hd * 2;
            let dst = h * hd;
            qn[dst..dst + hd].copy_from_slice(&q_raw[src..src + hd]);
            g[dst..dst + hd].copy_from_slice(&q_raw[src + hd..src + 2 * hd]);
        }
        recycle_buf(&mut q_raw);
        (qn, g)
    } else {
        (q_raw, Vec::new())
    };

    if cfg.v_norm {
        let vd = cfg.v_head_dim;
        for g in 0..nkv {
            vnorm_head(&mut v[g * vd..g * vd + vd], cfg.rms_eps);
        }
    }
    // qk-norm and partial RoPE (first rotary_dim dims of each head), in
    // the architecture's order.
    qk_norm_and_rope(cfg, &mut q, &mut k, nh, nkv, hd, position);
    // V narrower than the cache's head width: zero-pad each head (the
    // output is compacted back before o_proj by the caller).
    let v = pad_heads(v, nkv, cfg.v_head_dim, hd);
    Projected { q, gate, k, v }
}

pub(crate) fn attend_all_heads(
    q: &[f32],
    cache: &LayerKvCache,
    nh: usize,
    heads_per_kv: usize,
    hd: usize,
    scale: f32,
    window: Option<usize>,
    softcap: f32,
) -> (Vec<f32>, Vec<f32>) {
    attend_all_heads_pool(q, cache, nh, heads_per_kv, hd, scale, window, softcap, None)
}

/// `attend_all_heads` as it ran when the cache held `upto` rows, into
/// zeroed caller buffers (`out` = nh·hd, `imp` = the importance row of
/// that moment). The serial group loop verbatim, with every group's rows
/// capped at `upto`.
#[allow(clippy::too_many_arguments)]
fn attend_all_heads_upto(
    q: &[f32],
    cache: &LayerKvCache,
    nh: usize,
    heads_per_kv: usize,
    hd: usize,
    scale: f32,
    window: Option<usize>,
    softcap: f32,
    upto: usize,
    out: &mut [f32],
    imp: &mut [f32],
) {
    check_sinks(cache, nh);
    let nkv = nh / heads_per_kv;
    for g in 0..nkv {
        let stored = cache.head_len(g).min(upto);
        if stored == 0 {
            continue;
        }
        let first = window.map(|w| stored.saturating_sub(w)).unwrap_or(0);
        let span = g * heads_per_kv * hd..(g + 1) * heads_per_kv * hd;
        cache.attend_group_upto(
            &q[span.clone()],
            g,
            &mut out[span],
            imp,
            scale,
            first,
            softcap,
            upto,
            sink_slice(cache, g * heads_per_kv, (g + 1) * heads_per_kv),
        );
    }
}

/// Decode attend below this many (head × stored row) cells stays serial:
/// the pool's barrier costs more than the work.
const ATTEND_PAR_MIN_CELLS: usize = 16 * 96;

/// `row[i] = exp(row[i] − m)` in place, returning Σ row: the softmax's
/// exponent pass without its normalization (the split-K decode attend
/// normalizes after merging its chunks). AVX2 on x86-64 (the softmax
/// row's Cephes polynomial), scalar libm elsewhere.
pub(crate) fn exp_shift_sum(row: &mut [f32], m: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: both features were just detected on this CPU.
        return unsafe { exp_shift_sum_avx2(row, m) };
    }
    #[cfg(target_arch = "aarch64")]
    let (row, head) = {
        use core::arch::aarch64::*;
        let (four, rest) = row.split_at_mut(row.len() / 4 * 4);
        // SAFETY: NEON is in every aarch64 target; each access is one whole chunk of four.
        let head = unsafe {
            let (mv, mut sv) = (vdupq_n_f32(m), vdupq_n_f32(0.0));
            for c in four.chunks_exact_mut(4) {
                let e = vexpq_f32(vsubq_f32(vld1q_f32(c.as_ptr()), mv));
                vst1q_f32(c.as_mut_ptr(), e);
                sv = vaddq_f32(sv, e);
            }
            vaddvq_f32(sv)
        };
        (rest, head)
    };
    #[cfg(not(target_arch = "aarch64"))]
    let head = 0f32;
    let mut s = head;
    for v in row.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    s
}

/// The AVX2 body of `exp_shift_sum`.
///
/// # Safety
/// The caller has checked `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_shift_sum_avx2(row: &mut [f32], m: f32) -> f32 {
    use core::arch::x86_64::*;
    // SAFETY: every access is within row[..n].
    unsafe {
        let n = row.len();
        let p = row.as_mut_ptr();
        let mv = _mm256_set1_ps(m);
        let mut sv = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 8 <= n {
            let e = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(p.add(j)), mv));
            _mm256_storeu_ps(p.add(j), e);
            sv = _mm256_add_ps(sv, e);
            j += 8;
        }
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), sv);
        let mut s: f32 = lanes.iter().sum();
        while j < n {
            let e = (*p.add(j) - m).exp();
            *p.add(j) = e;
            s += e;
            j += 1;
        }
        s
    }
}

/// `CMF_ATTEND_SPLITK=0` keeps the per-head pooled decode attend (A/B).
fn splitk_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_ATTEND_SPLITK").as_deref() != Ok("0"))
}

/// Keys per work unit of the split-K decode attend.
const SPLITK_CHUNK: usize = 256;

/// Split-K decode attend over a long grouped-query context (flash-decoding
/// on the CPU pool). The per-head pooled attend gave each Q head its own
/// job, so every head streamed its group's whole K and V: at 16 000 rows a
/// full layer read 512 MB for 128 MB of cache, at ~4 GB/s on an 8-core
/// EPYC — the decode step's largest cost past 4 000 tokens. Here a job is
/// (KV group, a chunk of `SPLITK_CHUNK` keys): each K and V row is read
/// once for all the group's heads, the chunk keeps its own max and sum
/// (an online softmax), and the chunks merge per head afterwards. The
/// importance row adds each head's final probabilities in the serial
/// (group, head) order. The same scores and exponents as `attend_group`
/// up to the vector exp; the sums run in another order (tolerance-class).
/// F32 cache, no soft-cap, no learned sinks (the caller checks).
#[allow(clippy::too_many_arguments)]
fn attend_split_k(
    q: &[f32],
    cache: &LayerKvCache,
    nh: usize,
    heads_per_kv: usize,
    hd: usize,
    scale: f32,
    window: Option<usize>,
    pool: &crate::pool::Pool,
    longest: usize,
) -> (Vec<f32>, Vec<f32>) {
    let hpk = heads_per_kv;
    let nkv = nh / hpk;
    let (kh, vh) = (cache.k_heads(), cache.v_heads());
    // Per group: visible rows [first, stored), chunked.
    let spans: Vec<(usize, usize)> = (0..nkv)
        .map(|g| {
            let stored = kh[g].len() / hd;
            let first = window.map_or(0, |w| stored.saturating_sub(w)).min(stored);
            (first, stored)
        })
        .collect();
    let mut units: Vec<(usize, usize, usize)> = Vec::new(); // (group, r0, r1)
    for (g, &(first, stored)) in spans.iter().enumerate() {
        let mut r0 = first;
        while r0 < stored {
            let r1 = (r0 + SPLITK_CHUNK).min(stored);
            units.push((g, r0, r1));
            r0 = r1;
        }
    }
    let nu = units.len();
    // probs[h·longest + (p − first_g)]: the chunk's exponents, rescaled
    // to probabilities after the merge. ml[u·hpk + h] = (max, sum);
    // part[(u·hpk + h)·hd ..]: the chunk's un-normalized output.
    let mut probs = take_buf(nh * longest);
    let mut ml = vec![(f32::NEG_INFINITY, 0f32); nu * hpk];
    let mut part = take_buf(nu * hpk * hd);
    {
        let (probs_p, ml_p, part_p) = (
            crate::pool::SendMut::new(probs.as_mut_ptr()),
            SendPair(ml.as_mut_ptr()),
            crate::pool::SendMut::new(part.as_mut_ptr()),
        );
        let (units, spans) = (&units, &spans);
        let run = |u0: usize, u1: usize| {
            for u in u0..u1 {
                let (g, r0, r1) = units[u];
                let first = spans[g].0;
                let (k, v) = (&kh[g], &vh[g]);
                let len = r1 - r0;
                // SAFETY: unit u owns probs columns [r0, r1) of its group's
                // heads, ml[u·hpk..] and part[u·hpk·hd..].
                let rows = |h: usize| unsafe {
                    std::slice::from_raw_parts_mut(
                        probs_p.at((g * hpk + h) * longest + (r0 - first)),
                        len,
                    )
                };
                for p in r0..r1 {
                    let krow = &k[p * hd..(p + 1) * hd];
                    for h in 0..hpk {
                        let qh = &q[(g * hpk + h) * hd..(g * hpk + h + 1) * hd];
                        rows(h)[p - r0] = dot_f32(qh, krow) * scale;
                    }
                }
                let out = unsafe { std::slice::from_raw_parts_mut(part_p.at(u * hpk * hd), hpk * hd) };
                out.fill(0.0);
                for h in 0..hpk {
                    let s = rows(h);
                    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let l = exp_shift_sum(s, m);
                    unsafe { *ml_p.at(u * hpk + h) = (m, l) };
                }
                for p in r0..r1 {
                    let vrow = &v[p * hd..(p + 1) * hd];
                    for h in 0..hpk {
                        let w = rows(h)[p - r0];
                        axpy_f32(&mut out[h * hd..(h + 1) * hd], vrow, w);
                    }
                }
            }
        };
        pool.run_rows(nu, &run);
    }
    // Merge per head: M = max over chunks, Z = Σ l·e^(m − M).
    let mut attn_out = take_buf(nh * hd);
    let mut imp = take_buf(cache.seq_len);
    let mut fac = vec![0f32; nu * hpk];
    for g in 0..nkv {
        let us: Vec<usize> = (0..nu).filter(|&u| units[u].0 == g).collect();
        for h in 0..hpk {
            let mx = us.iter().map(|&u| ml[u * hpk + h].0).fold(f32::NEG_INFINITY, f32::max);
            let z: f32 = us
                .iter()
                .map(|&u| {
                    let (m, l) = ml[u * hpk + h];
                    l * (m - mx).exp()
                })
                .sum();
            let inv = if z > 0.0 { 1.0 / z } else { 0.0 };
            let o = &mut attn_out[(g * hpk + h) * hd..(g * hpk + h + 1) * hd];
            for &u in &us {
                let f = (ml[u * hpk + h].0 - mx).exp() * inv;
                fac[u * hpk + h] = f;
                axpy_f32(o, &part[(u * hpk + h) * hd..(u * hpk + h + 1) * hd], f);
            }
        }
        // Importance: each head's probabilities, (group, head) order.
        let (first, stored) = spans[g];
        let n = imp.len().min(stored);
        for h in 0..hpk {
            for &u in &us {
                let (_, r0, r1) = units[u];
                let r1 = r1.min(n);
                if r1 <= r0 {
                    continue;
                }
                let f = fac[u * hpk + h];
                let row = &probs[(g * hpk + h) * longest + (r0 - first)..][..r1 - r0];
                for (dst, &e) in imp[r0..r1].iter_mut().zip(row) {
                    *dst += e * f;
                }
            }
        }
    }
    recycle_buf(&mut probs);
    recycle_buf(&mut part);
    (attn_out, imp)
}

/// A raw `(max, sum)` pointer the split-K jobs share (disjoint slots).
struct SendPair(*mut (f32, f32));
// SAFETY: each job writes only its own unit's slots.
unsafe impl Send for SendPair {}
unsafe impl Sync for SendPair {}
impl SendPair {
    // A method, so the closure captures &SendPair rather than the raw
    // field (2021 disjoint capture).
    fn at(&self, i: usize) -> *mut (f32, f32) {
        // SAFETY: callers index within the slot array.
        unsafe { self.0.add(i) }
    }
}

/// `attend_all_heads`, one pool job over the heads once the context is
/// long enough. The serial kernel was the whole CPU attention of a decode
/// step on one core: 16 heads × `stored` rows of dot + libm `exp` + axpy,
/// ~70 us a layer at 100 tokens and linear in the context. Each head is
/// attended by the same `attend_group` arithmetic (a group of one head:
/// every per-head loop runs over the same rows in the same order), and
/// the importance sums are added afterwards in the serial path's (group,
/// head) order — output and importance are bit-identical.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_all_heads_pool(
    q: &[f32],
    cache: &LayerKvCache,
    nh: usize,
    heads_per_kv: usize,
    hd: usize,
    scale: f32,
    window: Option<usize>,
    softcap: f32,
    pool: Option<&crate::pool::Pool>,
) -> (Vec<f32>, Vec<f32>) {
    check_sinks(cache, nh);
    let nkv = nh / heads_per_kv.max(1);
    let longest = (0..nkv).map(|g| cache.head_len(g)).max().unwrap_or(0);
    // x86-64 (the architecture it was measured on): the split-K attend
    // for a grouped context of 512 rows or more. `CMF_ATTEND_SPLITK=0`
    // keeps the per-head jobs (bit-identical to the serial attend).
    if let Some(pool) = pool
        && cfg!(target_arch = "x86_64")
        && heads_per_kv >= 2
        && nh % heads_per_kv == 0
        && longest >= 512
        && cache.mode == crate::kv_cache::KvMode::F32
        && softcap == 0.0
        && cache.sinks.is_none()
        && splitk_on()
    {
        return attend_split_k(q, cache, nh, heads_per_kv, hd, scale, window, pool, longest);
    }
    if let Some(pool) = pool
        && nh >= 2
        && nh * longest >= ATTEND_PAR_MIN_CELLS
    {
        let mut attn_out = take_buf(nh * hd);
        let mut imp = take_buf(cache.seq_len);
        // Per-head probabilities, each head's own row: [nh × longest].
        let mut probs = take_buf(nh * longest);
        let (out_p, probs_p) = (
            crate::pool::SendMut::new(attn_out.as_mut_ptr()),
            crate::pool::SendMut::new(probs.as_mut_ptr()),
        );
        let run = |h0: usize, h1: usize| {
            for h in h0..h1 {
                let g = h / heads_per_kv;
                let stored = cache.head_len(g);
                // SAFETY: head h owns out[h·hd..] and probs[h·longest..].
                let (out_h, probs_h) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(out_p.at(h * hd), hd),
                        std::slice::from_raw_parts_mut(probs_p.at(h * longest), longest),
                    )
                };
                if stored == 0 {
                    continue;
                }
                let first = window.map(|w| stored.saturating_sub(w)).unwrap_or(0);
                cache.attend_group(
                    &q[h * hd..(h + 1) * hd],
                    g,
                    out_h,
                    probs_h,
                    scale,
                    first,
                    softcap,
                    sink_slice(cache, h, h + 1),
                );
            }
        };
        pool.run_rows(nh, &run);
        // Importance in the serial order: groups, then their heads. Each
        // probs row is 0 + p exactly, so the sums match attend_group's.
        for g in 0..nkv {
            let stored = cache.head_len(g);
            if stored == 0 {
                continue;
            }
            let n = imp.len().min(stored);
            for h in g * heads_per_kv..(g + 1) * heads_per_kv {
                let row = &probs[h * longest..h * longest + n];
                for (dst, &p) in imp[..n].iter_mut().zip(row) {
                    *dst += p;
                }
            }
        }
        recycle_buf(&mut probs);
        return (attn_out, imp);
    }
    let mut attn_out = take_buf(nh * hd);
    let mut imp = take_buf(cache.seq_len);
    // Grouped GQA kernel: the group's shared K/V storage is streamed
    // once for all its Q-heads (per-head attend re-read it
    // heads_per_kv times). Bit-identical per head — see attend_group.
    let nkv = nh / heads_per_kv;
    for g in 0..nkv {
        let stored = cache.head_len(g);
        if stored == 0 {
            continue;
        }
        let first = window.map(|w| stored.saturating_sub(w)).unwrap_or(0);
        let span = g * heads_per_kv * hd..(g + 1) * heads_per_kv * hd;
        cache.attend_group(
            &q[span.clone()],
            g,
            &mut attn_out[span],
            &mut imp,
            scale,
            first,
            softcap,
            sink_slice(cache, g * heads_per_kv, (g + 1) * heads_per_kv),
        );
    }
    (attn_out, imp)
}

#[inline]
fn apply_gate(ao: &mut [f32], gate: &[f32]) {
    for (a, &g) in ao.iter_mut().zip(gate) {
        *a *= 1.0 / (1.0 + (-g).exp());
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// The gain one projected-gate value gives (sigmoid, or softplus).
pub(crate) fn projected_gate_gain(g: f32, sigmoid: bool) -> f32 {
    if sigmoid {
        1.0 / (1.0 + (-g).exp())
    } else {
        softplus(g)
    }
}

pub(crate) fn apply_projected_gate(
    ao: &mut [f32],
    raw: &[f32],
    per_head: bool,
    head_dim: usize,
    sigmoid: bool,
) {
    let act = |g: f32| projected_gate_gain(g, sigmoid);
    if per_head {
        for (h, &g) in raw.iter().enumerate() {
            let gain = act(g);
            for a in &mut ao[h * head_dim..(h + 1) * head_dim] {
                *a *= gain;
            }
        }
    } else {
        for (a, &g) in ao.iter_mut().zip(raw) {
            *a *= act(g);
        }
    }
}

fn projected_gate(hidden: &[f32], cfg: &QwenAttnCfg) -> Option<Vec<f32>> {
    cfg.softplus_gate.map(|(proj, _)| {
        let mut gate = take_buf(proj.rows());
        proj.matvec(hidden, &mut gate, cfg.pool);
        gate
    })
}

/// The CPU middle of an attention layer whose QKV matvecs already ran
/// (e.g. on the GPU token graph) and whose O projection runs after:
/// bias, gate split, qk-norm, RoPE, KV append, grouped attend, output
/// gate. Bit-identical to `qwen_attention` between its two matvecs.
pub fn qwen_attention_core(
    q_raw: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    cache: &mut LayerKvCache,
    cfg: &QwenAttnCfg,
) -> Vec<f32> {
    let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let heads_per_kv = nh / nkv;
    check_v_width(cfg);
    // A direct caller may have appended the completed boundary without
    // passing through the usual post-row hook. Seal before accepting another
    // exact row so the first row after B cannot re-open ordinary KV growth.
    if cache
        .o1_pending_boundary()
        .is_some_and(|target| cache.seq_len >= target)
    {
        if let Err(err) = cache.o1_seal_checked(nh) {
            cache.o1_abort(err);
        }
    }
    let p = finish_projection(q_raw, k, v, cfg, cfg.position);
    // The Metal sandwich path already ran Q/K/V projections on the device
    // and calls this middle function directly. If a sealed O(1) view refused
    // device admission, keep that path on the streaming state; appending to
    // the now-dropped exact KV here would silently resurrect unbounded cache.
    if cache.o1_sealed() {
        let mut ao = cache.o1_step(&p.q, &p.k, &p.v, nh);
        if cfg.output_gate {
            apply_gate(&mut ao, &p.gate);
        }
        return compact_heads(ao, nh, hd, cfg.v_head_dim);
    }
    // O(1) prefill trace: while a nystrom layer is collecting, the exact
    // prompt pass also records this position's queries for the seal
    // (no-op on plain layers).
    cache.o1_push_q(&p.q);
    // Empty alive slice = every head alive (append's get().unwrap_or(true))
    // — the vec![true; nkv] here was one allocation per layer per token.
    cache.append(&p.k, &p.v, &[]);

    let (mut ao, mut imp) = attend_all_heads_pool(
        &p.q,
        cache,
        nh,
        heads_per_kv,
        hd,
        cfg.scale,
        cfg.window,
        cfg.softcap,
        cfg.pool,
    );
    cache.accumulate_imp(&imp);
    if cfg.output_gate {
        apply_gate(&mut ao, &p.gate);
    }
    // A deferred short-prompt seal is a completed-row barrier. The exact
    // row above is retained in the trace/KV, then conversion happens before
    // the next row can append. A malformed transition is terminal: clear
    // the layer and publish the error for Pipeline's existing failure path.
    // A layer awaiting its exact rows is sealed by the pipeline instead.
    if !cache.o1_await_keep
        && cache
            .o1_pending_boundary()
            .is_some_and(|target| cache.seq_len >= target)
    {
        if let Err(err) = cache.o1_seal_checked(nh) {
            cache.o1_abort(err);
        }
    }
    recycle_buf(&mut imp);
    // V narrower than the head width: the pad dims of every head are
    // exactly 0 (zero V rows), drop them so o_proj reads nh·v_head_dim.
    compact_heads(ao, nh, hd, cfg.v_head_dim)
}

/// Dense GQA attention for one position (QTensor weights, Qwen3.5 extras).
#[allow(clippy::too_many_arguments)]
pub fn qwen_attention(
    hidden: &[f32],
    wq: &QTensor,
    wk: &QTensor,
    wv: &QTensor,
    wo: &QTensor,
    cache: &mut LayerKvCache,
    cfg: &QwenAttnCfg,
) -> Vec<f32> {
    // Once a deferred barrier seals, every following row must use the
    // streaming state. This dispatch also covers sequential fallback rows
    // after a pair/batch was split at the barrier.
    if cache.o1_sealed() {
        return qwen_attention_nystrom(hidden, wq, wk, wv, wo, cache, cfg);
    }
    let prof = crate::cpuprof::time(crate::cpuprof::Slot::Qkv);
    let (q_raw, k, v) = project_matvecs(hidden, wq, wk, wv, cfg);
    drop(prof);
    let mut projected = projected_gate(hidden, cfg);
    let prof = crate::cpuprof::time(crate::cpuprof::Slot::AttnCore);
    let mut ao = qwen_attention_core(q_raw, k, v, cache, cfg);
    drop(prof);
    if let (Some(raw), Some((_, per_head))) = (projected.as_deref(), cfg.softplus_gate) {
        // A gate is refused at load when V is narrower than the head
        // (the core output is compacted), so ao is nh·head_dim here.
        apply_projected_gate(&mut ao, raw, per_head, cfg.head_dim, cfg.gate_sigmoid);
    }
    let mut out = take_buf(cfg.hidden_size);
    let prof = crate::cpuprof::time(crate::cpuprof::Slot::AttnO);
    wo.matvec(&ao, &mut out, cfg.pool);
    drop(prof);
    recycle_buf(&mut ao);
    if let Some(mut gate) = projected.take() {
        recycle_buf(&mut gate);
    }
    out
}

/// `CMF_PREFILL_PROF`: cumulative ns of `qwen_attention_batch`'s stages —
/// projections (q|k|v and a projected gate), the per-position host loop
/// (bias, norms, RoPE, host append), the attend (with its gate), the O
/// projection — and inside the attend, the device call's two host parts:
/// the head-major pack of Q and the call itself (upload, kernels, readback);
/// last, the share of the projections a host-side projected gate takes.
/// The pipeline prints them with its attention/FFN split.
pub(crate) static ATTN_SPLIT: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// `CMF_PREFILL_PROF`: chunks whose layer named a device mirror but went up
/// by the host upload instead (the mirror attend refused them).
pub(crate) static MIRROR_UPLOADS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub(crate) fn attn_split_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CMF_PREFILL_PROF").is_some())
}

/// Batched-chunk exact attention (roadmap §3 P0 «prefill»): Q/K/V and O
/// projections run as chunk-GEMMs — each weight row streams from memory
/// ONCE per chunk instead of once per position — while the attention
/// core stays per-position (causal append order). Per-position math is
/// identical to `qwen_attention` (matmat ≡ per-position matvec by the
/// existing parity tests), so the results match the sequential prefill.
/// `cfg.position` is the chunk's FIRST absolute position.
#[allow(clippy::too_many_arguments)]
pub fn qwen_attention_batch(
    normed_all: &[f32],
    b: usize,
    wq: &QTensor,
    wk: &QTensor,
    wv: &QTensor,
    wo: &QTensor,
    cache: &mut LayerKvCache,
    cfg: &QwenAttnCfg,
) -> Vec<f32> {
    let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let heads_per_kv = nh / nkv;
    let qrows = wq.rows();
    check_v_width(cfg);
    // V row width per position: nkv·v_head_dim (== nkv·hd unless V heads
    // are narrower, MiMo-V2); padded to hd per head before the append.
    let vd = cfg.v_head_dim;
    let vrow = nkv * vd;
    debug_assert_eq!(normed_all.len(), b * cfg.hidden_size);

    // A chunk that reaches the deferred barrier is walked row by row so the
    // completed exact row can seal before the first compressed row. A
    // sealed state also cannot use this append-and-batched-attend path.
    if b > 1 && cache.kept().is_some() {
        return qwen_attention_kept(normed_all, b, wq, wk, wv, wo, cache, cfg);
    }
    if cache.o1_sealed() || cache.o1_boundary_crossed_by(b) {
        let mut out = take_buf(b * cfg.hidden_size);
        for bi in 0..b {
            let mut row_cfg = *cfg;
            row_cfg.position = cfg.position + bi;
            row_cfg.value_in = cfg
                .value_in
                .map(|v| &v[bi * cfg.hidden_size..(bi + 1) * cfg.hidden_size]);
            let row = qwen_attention(
                &normed_all[bi * cfg.hidden_size..(bi + 1) * cfg.hidden_size],
                wq,
                wk,
                wv,
                wo,
                cache,
                &row_cfg,
            );
            out[bi * cfg.hidden_size..(bi + 1) * cfg.hidden_size].copy_from_slice(&row);
        }
        return out;
    }

    // ── chunk-GEMM projections ──
    let split_t0 = std::time::Instant::now();
    let mut q_all = take_buf(b * qrows);
    let mut k_all = take_buf(b * nkv * hd);
    let mut v_all = take_buf(b * vrow);
    // One fused submission when the device is in play: three `matmat`
    // calls upload the SAME normed chunk three times and pay three round
    // trips per layer. Falls through to the per-projection path on any
    // refusal (non-q4t weights, no device, contention kill).
    // GPTQ calibration needs every projection's input folded on the host
    // (`QTensor::matmat`); the fused device submissions below skip it.
    let capturing = crate::gptq_capture::capturing();
    let fused = crate::gpu::enabled_here()
        && !crate::gpu::mm_killed()
        && b >= 32
        && !capturing
        // The fused submissions project q|k|v from one chunk; V with rows of its own goes
        // by the per-projection path.
        && cfg.value_in.is_none()
        && match (wq.mapped_q4t(), wk.mapped_q4t(), wv.mapped_q4t()) {
            (Some((model, iq)), Some((_, ik)), Some((_, iv))) => {
                let (rk, rv) = (wk.rows(), wv.rows());
                let mut cat = take_buf(b * (qrows + rk + rv));
                let ok = crate::gpu::q4t_qkv(
                    model,
                    iq,
                    ik,
                    iv,
                    normed_all,
                    b,
                    cfg.hidden_size,
                    qrows,
                    rk,
                    rv,
                    &mut cat,
                );
                if ok {
                    q_all.copy_from_slice(&cat[..b * qrows]);
                    k_all.copy_from_slice(&cat[b * qrows..b * (qrows + rk)]);
                    v_all.copy_from_slice(&cat[b * (qrows + rk)..b * (qrows + rk + rv)]);
                }
                recycle_buf(&mut cat);
                ok
            }
            _ => false,
        };
    // Any other device codec: q|k|v (and the projected gate) as separate
    // GEMMs on the card, read back in one trip instead of one each.
    let mut projected_all: Option<Vec<f32>> = None;
    let fused = fused
        || (crate::gpu::enabled_here()
            && !crate::gpu::mm_killed()
            && b >= 32
            && !capturing
            && cfg.value_in.is_none()
            && std::env::var("CMF_QKV_KEEP").as_deref() != Ok("0")
            && match (
                wq.mapped_device_gemm(),
                wk.mapped_device_gemm(),
                wv.mapped_device_gemm(),
                cfg.softplus_gate.map(|(p, _)| p.mapped_device_gemm()),
            ) {
                // A projected gate in another codec (Spark keeps its 16-row
                // g_proj in f32) stays a host GEMM below; q|k|v still go.
                (Some((model, iq)), Some((mk, ik)), Some((mv, iv)), gate)
                    if std::sync::Arc::ptr_eq(model, mk) && std::sync::Arc::ptr_eq(model, mv) =>
                {
                    let gate = gate.flatten().filter(|(mg, _)| std::sync::Arc::ptr_eq(model, mg));
                    let (rk, rv) = (wk.rows(), wv.rows());
                    let mut idxs = vec![(iq, qrows), (ik, rk), (iv, rv)];
                    let rg = match (gate, cfg.softplus_gate) {
                        (Some((_, ig)), Some((p, _))) => {
                            idxs.push((ig, p.rows()));
                            p.rows()
                        }
                        _ => 0,
                    };
                    let mut cat = take_buf(b * (qrows + rk + rv + rg));
                    let ok = crate::gpu::gemm_many_keep(model, &idxs, normed_all, b, cfg.hidden_size, &mut cat);
                    if ok {
                        let (e1, e2, e3) = (b * qrows, b * (qrows + rk), b * (qrows + rk + rv));
                        q_all.copy_from_slice(&cat[..e1]);
                        k_all.copy_from_slice(&cat[e1..e2]);
                        v_all.copy_from_slice(&cat[e2..e3]);
                        if rg > 0 {
                            projected_all = Some(cat[e3..e3 + b * rg].to_vec());
                        }
                    }
                    recycle_buf(&mut cat);
                    ok
                }
                _ => false,
            });
    if !fused {
        wq.matmat(normed_all, b, &mut q_all, cfg.pool);
        wk.matmat(normed_all, b, &mut k_all, cfg.pool);
        wv.matmat(cfg.value_in.unwrap_or(normed_all), b, &mut v_all, cfg.pool);
    }
    let t_gate = std::time::Instant::now();
    if projected_all.is_none() {
        projected_all = cfg.softplus_gate.map(|(proj, _)| {
            let mut values = take_buf(b * proj.rows());
            proj.matmat(normed_all, b, &mut values, cfg.pool);
            values
        });
    }
    if attn_split_on() {
        ATTN_SPLIT[6].fetch_add(
            t_gate.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    // ── per-position: bias, gate split, qk-norm, partial RoPE, append;
    //    the attend either runs per position (exact historical order)
    //    or batched over the whole chunk after the appends ──
    // Batched causal attend: Accelerate on macOS, the portable NEON
    // micro-GEMM elsewhere on aarch64 (mobile prefill was per-position
    // — the quadratic wall).
    // The batched attends below (device chunk_attend, the aarch64
    // attend_chunk, the portable fallback) know neither a window nor a
    // learned sink: such layers keep the per-position grouped attend,
    // which carries both.
    // A window wider than every key this chunk can see (the cache's rows
    // plus the chunk) masks nothing: each query's window then starts at
    // row 0, which is exactly the full causal attend — so a short prompt
    // on a sliding layer (Spark-X2.5: 512) keeps the batched attend.
    // Taken only on Spark-X2.5 (`gate_sigmoid`, the one architecture whose
    // prefill parity was measured on it): every other windowed model
    // (Gemma-3, Phi-3, Laguna, ...) keeps its historical per-position
    // attend bit for bit. The identity holds for all of them — widen this
    // after measuring one.
    let window_masks = cfg
        .window
        .is_some_and(|w| !cfg.gate_sigmoid || cache.seq_len + b > w);
    // A window that does mask: the wgpu chunk softmax applies it itself
    // (`chunk_attend_win`), and the portable fallback below honours it too.
    // Spark-X2.5 only, as above.
    let device_window = window_masks && cfg.gate_sigmoid && crate::gpu::chunk_attend_windowed();
    let attend_core = b >= 32
        && cache.mode == crate::kv_cache::KvMode::F32
        && cfg.softcap == 0.0 // capped scores: per-position attend (correctness first)
        && cache.sinks.is_none();
    let attend_ok = attend_core && (!window_masks || device_window);
    // The device can batch it on any architecture. That matters because
    // the CPU twin needs Accelerate or the NEON micro-GEMM, so x86 had
    // no batched attend at all and prefill fell back to a per-position
    // scalar loop — 30% of a 512-token prefill and 46% of a 1024-token
    // one on a 256-core EPYC.
    // Every shape condition `chunk_attend` checks is mirrored here: on a
    // machine with no CPU twin (x86) a refusal after this point would
    // leave the output zeroed, so refusal must be impossible short of a
    // lost device.
    // A projected gate is applied to `ao_all` after the batched attend, so
    // it does not need the device to know it. Admitted for Spark-X2.5's
    // head-wise sigmoid only: Laguna's softplus gate keeps the CPU attend
    // it has always had (no Laguna parity was measured on this arm).
    // (A GPTQ calibration reads the attention each position received, which
    // only the host attends keep.)
    let gpu_attend = attend_ok
        && !crate::gptq_capture::value_mass()
        && crate::gpu::enabled_here()
        && !crate::gpu::mm_killed()
        && !cfg.output_gate
        && (cfg.softplus_gate.is_none() || cfg.gate_sigmoid)
        && nh > 0
        && nkv > 0
        && hd > 0
        && nh % nkv == 0
        && cache.o1.is_none();
    #[cfg(target_arch = "aarch64")]
    let cpu_attend = attend_ok
        && (crate::qtensor::accel_gemm_enabled()
            || std::env::var("CMF_FORCE_NEON_GEMM")
                .map(|v| v == "1")
                .unwrap_or(false));
    // x86-64: the AVX2 micro-GEMM twin (`qtensor::x86_gemm_rm`;
    // `CMF_CPU_ATTEND=0` keeps the per-position attend). `attend_chunk`
    // masks a sliding window itself and bounds its GEMM range to the
    // window, so a windowed layer takes it too, under the device arm's
    // Spark-only rule (the window's parity was measured on Spark). An O(1)
    // layer still collecting its exact prefix takes it as on aarch64: the
    // chunk that ends on the boundary must give the exact pipeline's rows
    // (`o1_prefix_chunk_ending_on_boundary_matches_exact_prefill`).
    #[cfg(target_arch = "x86_64")]
    let cpu_attend = attend_core
        && (!window_masks || cfg.gate_sigmoid)
        && crate::qtensor::accel_gemm_enabled();
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let cpu_attend = false;
    let batched_attend = cpu_attend || gpu_attend;
    // Without a batched attend (no device, a CPU without a micro-GEMM, or
    // a shape the chunk attends refuse)
    // every position used to attend right after its own append, serially
    // on the caller: a scalar-core loop of dot + libm exp + axpy that was
    // 30% of a 512-token and 46% of a 1024-token prefill on a 256-core
    // EPYC. Appending the whole chunk first and attending each position
    // over exactly the rows it would have seen (`upto = s0 + i + 1`) is
    // the same arithmetic per position — so the pool can take the
    // positions in parallel and the result stays bit-identical. The
    // importance rows are added back in position order afterwards.
    let par_positions = !batched_attend
        && cfg.pool.is_some()
        && b >= 2
        && cache.mode == crate::kv_cache::KvMode::F32
        && std::env::var("CMF_PAR_ATTEND").map_or(true, |v| v != "0");
    let stash_q = batched_attend || par_positions;
    let split_t1 = std::time::Instant::now();
    let prof_attend = crate::cpuprof::time(crate::cpuprof::Slot::PrefillAttend);
    let s0 = cache.seq_len;
    let mut ao_all = take_buf(b * nh * hd);
    let mut q_rope_all = if stash_q {
        take_buf(b * nh * hd)
    } else {
        Vec::new()
    };
    let mut gates_all = if stash_q && cfg.output_gate {
        take_buf(b * nh * hd)
    } else {
        Vec::new()
    };
    // Bias, V norm, qk-norm and RoPE are per position and touch nothing but
    // that position's rows: on a pooled host they run across the pool
    // first (in place in q_all / k_all / v_all), and the loop below keeps
    // only the ordered part — the o1 trace, the host append, the stash.
    // Same arithmetic per position, so bit-identical; the serial walk was
    // ~2.3 s of a Spark-4B 8k prefill (36 layers × 8000 positions).
    // Spark-X2.5 only (`gate_sigmoid`), the one architecture this was
    // measured on: every other model keeps the serial walk.
    // `CMF_PAR_ROPE=0` keeps it serial (A/B).
    let pre_rotated = stash_q
        && cfg.gate_sigmoid
        && !cfg.output_gate
        && cache.o1.is_none()
        && b >= 32
        && cfg.pool.is_some()
        && std::env::var("CMF_PAR_ROPE").as_deref() != Ok("0");
    // max |x| over the chunk's rotated queries, keys and values
    // (`gpu::abs_max_or_inf`), for the device attend's f16 operand guard:
    // taken in the pool pass below while the rows are hot, else scanned.
    let qkv_amax = [const { std::sync::atomic::AtomicU32::new(0) }; 3];
    if pre_rotated {
        let pool = cfg.pool.expect("pre_rotated requires a pool");
        let (qp, kp, vp) = (
            crate::pool::SendMut::new(q_all.as_mut_ptr()),
            crate::pool::SendMut::new(k_all.as_mut_ptr()),
            crate::pool::SendMut::new(v_all.as_mut_ptr()),
        );
        let run = |b0: usize, b1: usize| {
            for bi in b0..b1 {
                // SAFETY: position bi owns row bi of each panel.
                let (q, k, v) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(qp.at(bi * qrows), nh * hd),
                        std::slice::from_raw_parts_mut(kp.at(bi * nkv * hd), nkv * hd),
                        std::slice::from_raw_parts_mut(vp.at(bi * vrow), vrow),
                    )
                };
                if let Some((bq, bk, bv)) = cfg.bias {
                    for (x, bb) in q.iter_mut().zip(bq) {
                        *x += bb;
                    }
                    for (x, bb) in k.iter_mut().zip(bk) {
                        *x += bb;
                    }
                    for (x, bb) in v.iter_mut().zip(bv) {
                        *x += bb;
                    }
                }
                if cfg.v_norm {
                    for g in 0..nkv {
                        vnorm_head(&mut v[g * vd..g * vd + vd], cfg.rms_eps);
                    }
                }
                qk_norm_and_rope(cfg, q, k, nh, nkv, hd, cfg.position + bi);
                if gpu_attend {
                    // Non-negative (or +inf): the bit order is the order.
                    for (a, x) in qkv_amax.iter().zip([&*q, &*k, &*v]) {
                        a.fetch_max(
                            crate::gpu::abs_max_or_inf(x).to_bits(),
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                }
            }
        };
        pool.run_rows(b, &run);
    }
    for bi in 0..b {
        let pos = cfg.position + bi;
        let q_raw = &mut q_all[bi * qrows..(bi + 1) * qrows];
        let k = &mut k_all[bi * nkv * hd..(bi + 1) * nkv * hd];
        let v = &mut v_all[bi * vrow..(bi + 1) * vrow];
        if pre_rotated {
            // Already biased, normed and rotated above.
            cache.o1_push_q(&q_raw[..nh * hd]);
            if vd == hd {
                cache.append(k, v, &[]);
            } else {
                let mut vp = pad_heads(v.to_vec(), nkv, vd, hd);
                cache.append(k, &vp, &[]);
                recycle_buf(&mut vp);
            }
            q_rope_all[bi * nh * hd..(bi + 1) * nh * hd].copy_from_slice(&q_raw[..nh * hd]);
            continue;
        }
        if let Some((bq, bk, bv)) = cfg.bias {
            for (x, bb) in q_raw.iter_mut().zip(bq) {
                *x += bb;
            }
            for (x, bb) in k.iter_mut().zip(bk) {
                *x += bb;
            }
            for (x, bb) in v.iter_mut().zip(bv) {
                *x += bb;
            }
        }
        // Gate split: per-head [q(hd); gate(hd)] (see project_position).
        let (mut q, mut gate) = if cfg.output_gate {
            let mut qn = take_buf(nh * hd);
            let mut g = take_buf(nh * hd);
            for hh in 0..nh {
                let src = hh * hd * 2;
                let dst = hh * hd;
                qn[dst..dst + hd].copy_from_slice(&q_raw[src..src + hd]);
                g[dst..dst + hd].copy_from_slice(&q_raw[src + hd..src + 2 * hd]);
            }
            (qn, g)
        } else {
            (take_buf(nh * hd), Vec::new())
        };
        if !cfg.output_gate {
            q.copy_from_slice(&q_raw[..nh * hd]);
        }
        if cfg.v_norm {
            for g in 0..nkv {
                vnorm_head(&mut v[g * vd..g * vd + vd], cfg.rms_eps);
            }
        }
        qk_norm_and_rope(cfg, &mut q, k, nh, nkv, hd, pos);

        cache.o1_push_q(&q);
        if vd == hd {
            cache.append(k, v, &[]);
        } else {
            let mut vp = pad_heads(v.to_vec(), nkv, vd, hd);
            cache.append(k, &vp, &[]);
            recycle_buf(&mut vp);
        }
        if stash_q {
            q_rope_all[bi * nh * hd..(bi + 1) * nh * hd].copy_from_slice(&q);
            if cfg.output_gate {
                gates_all[bi * nh * hd..(bi + 1) * nh * hd].copy_from_slice(&gate);
            }
        } else {
            let (mut ao, mut imp) = attend_all_heads(
                &q,
                cache,
                nh,
                heads_per_kv,
                hd,
                cfg.scale,
                cfg.window,
                cfg.softcap,
            );
            cache.accumulate_imp(&imp);
            if cfg.output_gate {
                apply_gate(&mut ao, &gate);
            }
            if let (Some(all), Some((proj, per_head))) =
                (projected_all.as_deref(), cfg.softplus_gate)
            {
                let raw = &all[bi * proj.rows()..(bi + 1) * proj.rows()];
                apply_projected_gate(&mut ao, raw, per_head, hd, cfg.gate_sigmoid);
            }
            ao_all[bi * nh * hd..(bi + 1) * nh * hd].copy_from_slice(&ao);
            recycle_buf(&mut ao);
            recycle_buf(&mut imp);
        }
        recycle_buf(&mut q);
        recycle_buf(&mut gate);
    }
    let split_t2 = std::time::Instant::now();
    if par_positions {
        let pool = cfg.pool.expect("par_positions requires a pool");
        let s_end = cache.seq_len;
        let row = s0 + b;
        let mut imp_all = take_buf(b * row);
        let (ao_p, imp_p) = (
            crate::pool::SendMut::new(ao_all.as_mut_ptr()),
            crate::pool::SendMut::new(imp_all.as_mut_ptr()),
        );
        let (qr, gr) = (&q_rope_all, &gates_all);
        let proj = projected_all.as_deref();
        let cache_ref: &LayerKvCache = cache;
        let run = |b0: usize, b1: usize| {
            for bi in b0..b1 {
                let upto = s0 + bi + 1;
                let imp_len = upto.min(s_end);
                // SAFETY: position bi owns ao[bi·nh·hd..] and imp[bi·row..].
                let (ao, imp) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(ao_p.at(bi * nh * hd), nh * hd),
                        std::slice::from_raw_parts_mut(imp_p.at(bi * row), imp_len),
                    )
                };
                attend_all_heads_upto(
                    &qr[bi * nh * hd..(bi + 1) * nh * hd],
                    cache_ref,
                    nh,
                    heads_per_kv,
                    hd,
                    cfg.scale,
                    cfg.window,
                    cfg.softcap,
                    upto,
                    ao,
                    imp,
                );
                if cfg.output_gate {
                    apply_gate(ao, &gr[bi * nh * hd..(bi + 1) * nh * hd]);
                }
                if let (Some(all), Some((pj, per_head))) = (proj, cfg.softplus_gate) {
                    let raw = &all[bi * pj.rows()..(bi + 1) * pj.rows()];
                    apply_projected_gate(ao, raw, per_head, hd, cfg.gate_sigmoid);
                }
            }
        };
        pool.run_rows(b, &run);
        for bi in 0..b {
            let imp_len = (s0 + bi + 1).min(s_end);
            cache.accumulate_imp(&imp_all[bi * row..bi * row + imp_len]);
        }
        recycle_buf(&mut imp_all);
    }
    // Set when the device ran the head gate and the O projection too.
    let mut projected_out: Option<Vec<f32>> = None;
    if batched_attend {
        // Head-major pack for the device kernel: [b][nh·hd] -> [nh][b][hd].
        let mut done = false;
        if gpu_attend {
            let t_pack = std::time::Instant::now();
            let mut qhm = take_buf(nh * b * hd);
            for bi in 0..b {
                for h in 0..nh {
                    let src = &q_rope_all[bi * nh * hd + h * hd..bi * nh * hd + (h + 1) * hd];
                    qhm[h * b * hd + bi * hd..h * b * hd + (bi + 1) * hd].copy_from_slice(src);
                }
            }
            let t_dev = std::time::Instant::now();
            let w = if device_window { cfg.window.unwrap_or(0) } else { 0 };
            // The pipeline named the decode graph's device mirror of this
            // layer: append the chunk's rows to it and attend in place
            // (`chunk_attend_mirror`; the host rows above are the same
            // bits). Rows are positions there, so the host rows must be
            // contiguous positions: unevicted, from `base` on (a sliding
            // tail, `trim_window`, starts past 0).
            let host_base = cache.base();
            let mirror = crate::gpu::prefill_mirror()
                .filter(|_| cfg.gate_sigmoid && vd == hd && cfg.position == host_base + s0);
            // The matrix-unit attend casts Q, K and V to f16: its guard
            // takes max |x| over the chunk's queries and over every K/V row
            // the cache holds (those the attend reads among them).
            let pass_max =
                |i: usize| f32::from_bits(qkv_amax[i].load(std::sync::atomic::Ordering::Relaxed));
            let (k_max, v_max) = match mirror {
                // The chunk's rows were measured in the pool pass.
                Some(_) if pre_rotated => {
                    cache.kv_abs_max_after((s0, s0 + b, pass_max(1), pass_max(2)))
                }
                Some(_) => cache.kv_abs_max(),
                None => (f32::INFINITY, f32::INFINITY),
            };
            let q_max = if pre_rotated {
                pass_max(0)
            } else if mirror.is_some() {
                crate::gpu::abs_max_or_inf(&qhm)
            } else {
                f32::INFINITY
            };
            let operand_max = q_max.max(k_max).max(v_max);
            // The whole tail on the card when the O weight has a device GEMM:
            // the head gate (its gains taken here exactly as
            // `apply_projected_gate` takes them) and the O projection read
            // the attention output where it is. `CMF_PREFILL_WO_KEEP=0`
            // brings it home as before (A/B).
            // The card's scan of the O operand gives the host's product bit
            // for bit only while max |gated output| <= 1000
            // (`gpu_wgpu::chunk_attend_mirror_wo`). A softmax average of V
            // rows times a sigmoid gain is at most max |v| (times 1 + ~2^-10
            // for the f16 operands), so max |v| <= 990 vouches for it; past
            // that the output comes home. Spark-X2.5 only, as the mirror.
            let gains = match (projected_all.as_deref(), cfg.softplus_gate) {
                (Some(all), Some((proj, true))) if proj.rows() == nh => Some(Some(
                    all[..b * nh]
                        .iter()
                        .map(|&g| projected_gate_gain(g, cfg.gate_sigmoid))
                        .collect::<Vec<f32>>(),
                )),
                (None, None) => Some(None),
                _ => None,
            };
            if let (Some(t), Some(gains), Some(wo_dev)) = (
                mirror,
                gains.filter(|_| {
                    !cfg.output_gate
                        && v_max <= 990.0
                        && std::env::var("CMF_PREFILL_WO_KEEP").as_deref() != Ok("0")
                }),
                wo.mapped_device_gemm(),
            ) {
                let mut o = vec![0.0f32; b * cfg.hidden_size];
                if crate::gpu::chunk_attend_mirror_wo(
                    t,
                    cache.k_heads(),
                    cache.v_heads(),
                    host_base,
                    &qhm,
                    b,
                    cfg.position,
                    nh,
                    nkv,
                    hd,
                    cfg.scale,
                    cfg.window,
                    w,
                    operand_max,
                    gains.as_deref(),
                    wo_dev,
                    cfg.hidden_size,
                    &mut o,
                ) {
                    projected_out = Some(o);
                    done = true;
                }
            }
            if let Some(t) = mirror.filter(|_| !done) {
                done = crate::gpu::chunk_attend_mirror(
                    t,
                    cache.k_heads(),
                    cache.v_heads(),
                    host_base,
                    &qhm,
                    b,
                    cfg.position,
                    nh,
                    nkv,
                    hd,
                    cfg.scale,
                    cfg.window,
                    w,
                    operand_max,
                    &mut ao_all,
                );
            }
            if !done {
                if mirror.is_some() {
                    MIRROR_UPLOADS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                // Under a masking window only the rows the first query can
                // still see go up: `lo` is the oldest of them.
                let lo = if w > 0 { (s0 + 1).saturating_sub(w) } else { 0 };
                let ks: Vec<&[f32]> = (0..nkv).map(|g| &cache.head_keys(g)[lo * hd..]).collect();
                let vs: Vec<&[f32]> =
                    (0..nkv).map(|g| &cache.head_values(g)[lo * hd..]).collect();
                done = crate::gpu::chunk_attend_win(
                    &qhm,
                    &ks,
                    &vs,
                    b,
                    s0 - lo,
                    nh,
                    nkv,
                    hd,
                    cfg.scale,
                    w,
                    &mut ao_all,
                );
            }
            recycle_buf(&mut qhm);
            if attn_split_on() {
                let t_end = std::time::Instant::now();
                ATTN_SPLIT[4].fetch_add(
                    t_dev.duration_since(t_pack).as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                ATTN_SPLIT[5].fetch_add(
                    t_end.duration_since(t_dev).as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
        }
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if !done {
            cache.attend_chunk(
                &q_rope_all,
                b,
                s0,
                nh,
                heads_per_kv,
                hd,
                &mut ao_all,
                cfg.pool,
                cfg.scale,
                cfg.window,
            );
            done = true;
        }
        if !done {
            // Portable fallback. It exists so a device refusal can never
            // leave `ao_all` untouched: this path is chosen BEFORE the
            // per-position attend is skipped, and a CPU without a
            // micro-GEMM has no other batched attend to fall back to.
            let n = s0 + b;
            struct OutPtr(*mut f32);
            // SAFETY: workers own disjoint query ranges, so the writes
            // through this pointer never overlap.
            unsafe impl Send for OutPtr {}
            unsafe impl Sync for OutPtr {}
            impl OutPtr {
                fn at(&self, i: usize) -> *mut f32 {
                    unsafe { self.0.add(i) }
                }
            }
            let out_ptr = OutPtr(ao_all.as_mut_ptr());
            let (qr, sc) = (&q_rope_all, cfg.scale);
            let win = if device_window { cfg.window } else { None };
            let run = |start: usize, end: usize| {
                for bi in start..end {
                    let lim = s0 + bi + 1;
                    let lo = win.map_or(0, |w| lim.saturating_sub(w));
                    for h in 0..nh {
                        let kv = h / heads_per_kv;
                        let (ks, vs) = (cache.head_keys(kv), cache.head_values(kv));
                        if ks.len() < n * hd || vs.len() < n * hd {
                            continue;
                        }
                        let (ks, vs) = (&ks[lo * hd..], &vs[lo * hd..]);
                        let q = &qr[bi * nh * hd + h * hd..bi * nh * hd + (h + 1) * hd];
                        let mut probs = vec![0f32; lim - lo];
                        let mut mx = f32::NEG_INFINITY;
                        for (j, p) in probs.iter_mut().enumerate() {
                            let krow = &ks[j * hd..(j + 1) * hd];
                            let d: f32 = q.iter().zip(krow).map(|(&a, &b)| a * b).sum();
                            *p = d * sc;
                            mx = mx.max(*p);
                        }
                        let mut sum = 0f32;
                        for p in probs.iter_mut() {
                            *p = (*p - mx).exp();
                            sum += *p;
                        }
                        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                        let base = bi * nh * hd + h * hd;
                        for d in 0..hd {
                            let mut acc = 0f32;
                            for (j, &p) in probs.iter().enumerate() {
                                acc += p * vs[j * hd + d];
                            }
                            // SAFETY: workers own disjoint query ranges.
                            unsafe { *out_ptr.at(base + d) = acc * inv };
                        }
                    }
                }
            };
            match cfg.pool {
                Some(p) => p.run_rows(b, &run),
                None => run(0, b),
            }
        }
        if cfg.output_gate && projected_out.is_none() {
            apply_gate(&mut ao_all, &gates_all);
        }
        if let (Some(all), Some((proj, per_head)), None) =
            (projected_all.as_deref(), cfg.softplus_gate, projected_out.as_ref())
        {
            for bi in 0..b {
                apply_projected_gate(
                    &mut ao_all[bi * nh * hd..(bi + 1) * nh * hd],
                    &all[bi * proj.rows()..(bi + 1) * proj.rows()],
                    per_head,
                    hd,
                    cfg.gate_sigmoid,
                );
            }
        }
    }
    recycle_buf(&mut q_rope_all);
    recycle_buf(&mut gates_all);
    drop(prof_attend);
    let split_t3 = std::time::Instant::now();

    // ── chunk-GEMM output projection ──
    // V narrower than the head width: drop every head's (zero) pad dims so
    // o_proj reads b × nh·v_head_dim.
    let mut ao_all = compact_heads(ao_all, nh, hd, vd);
    let out = match projected_out {
        Some(o) => o,
        None => {
            let mut out = vec![0.0f32; b * cfg.hidden_size];
            wo.matmat(&ao_all, b, &mut out, cfg.pool);
            out
        }
    };
    if attn_split_on() {
        let t4 = std::time::Instant::now();
        for (i, (a, z)) in [(split_t0, split_t1), (split_t1, split_t2), (split_t2, split_t3), (split_t3, t4)]
            .into_iter()
            .enumerate()
        {
            ATTN_SPLIT[i].fetch_add(
                z.duration_since(a).as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }
    recycle_buf(&mut q_all);
    recycle_buf(&mut k_all);
    recycle_buf(&mut v_all);
    recycle_buf(&mut ao_all);
    if let Some(mut values) = projected_all.take() {
        recycle_buf(&mut values);
    }
    // A chunk that ends exactly on the deferred barrier holds only exact
    // rows: it ran batched, and the layer converts here, as the row path
    // does after its boundary row. A layer awaiting its exact rows is sealed
    // by the pipeline once every far-field layer holds them.
    if !cache.o1_await_keep
        && cache
            .o1_pending_boundary()
            .is_some_and(|target| cache.seq_len >= target)
    {
        if let Err(err) = cache.o1_seal_checked(nh) {
            cache.o1_abort(err);
        }
    }
    out
}

/// A chunk of rows over a layer that keeps a fixed set of them (`kept_rows`): the projections as
/// matrix products, then the rows' attention together.
#[allow(clippy::too_many_arguments)]
fn qwen_attention_kept(
    normed_all: &[f32],
    b: usize,
    wq: &QTensor,
    wk: &QTensor,
    wv: &QTensor,
    wo: &QTensor,
    cache: &mut LayerKvCache,
    cfg: &QwenAttnCfg,
) -> Vec<f32> {
    let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let (qr, kr) = (nh * hd, nkv * hd);
    let (mut q, mut k, mut v, mut ao) = (take_buf(b * qr), take_buf(b * kr), take_buf(b * kr), take_buf(b * qr));
    wq.matmat(normed_all, b, &mut q, cfg.pool);
    wk.matmat(normed_all, b, &mut k, cfg.pool);
    wv.matmat(normed_all, b, &mut v, cfg.pool);
    for r in 0..b {
        let (q, k, v) = (&mut q[r * qr..(r + 1) * qr], &mut k[r * kr..(r + 1) * kr], &mut v[r * kr..(r + 1) * kr]);
        if let Some((bq, bk, bv)) = cfg.bias {
            q.iter_mut().zip(bq).for_each(|(x, b)| *x += b);
            k.iter_mut().zip(bk).for_each(|(x, b)| *x += b);
            v.iter_mut().zip(bv).for_each(|(x, b)| *x += b);
        }
        qk_norm_and_rope(cfg, q, k, nh, nkv, hd, cfg.position + r);
    }
    cache.seq_len += b;
    cache.kept_mut().expect("the caller checked").rows(&q, &k, &v, b, &mut ao, cfg.pool);
    let mut out = take_buf(b * cfg.hidden_size);
    wo.matmat(&ao, b, &mut out, cfg.pool);
    [&mut q, &mut k, &mut v, &mut ao].into_iter().for_each(recycle_buf);
    out
}

/// Block-diffusion preview (Clover): every row of the block attends the
/// whole committed prefix AND every row of the block, itself and the
/// rows after it included — the denoiser is bidirectional inside the
/// block. The block's rows are appended for the attend and dropped again,
/// so the cache leaves exactly as it came: the preview never commits.
/// Projections, the output gate, qk-norm and RoPE are those of
/// `qwen_attention_batch`; only the visibility differs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen_attention_preview(
    normed_all: &[f32],
    b: usize,
    wq: &QTensor,
    wk: &QTensor,
    wv: &QTensor,
    wo: &QTensor,
    cache: &mut LayerKvCache,
    cfg: &QwenAttnCfg,
) -> Vec<f32> {
    let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let heads_per_kv = nh / nkv;
    let qrows = wq.rows();
    assert_eq!(cfg.v_head_dim, hd, "block preview: V heads narrower than Q/K");
    assert!(cfg.softplus_gate.is_none() && cache.o1.is_none() && cache.sinks.is_none());
    assert!(cfg.value_in.is_none(), "block preview: V with rows of its own");
    let mut q_all = take_buf(b * qrows);
    let mut k_all = take_buf(b * nkv * hd);
    let mut v_all = take_buf(b * nkv * hd);
    wq.matmat(normed_all, b, &mut q_all, cfg.pool);
    wk.matmat(normed_all, b, &mut k_all, cfg.pool);
    wv.matmat(normed_all, b, &mut v_all, cfg.pool);
    let mut q_rope = take_buf(b * nh * hd);
    let mut gates = if cfg.output_gate { take_buf(b * nh * hd) } else { Vec::new() };
    for bi in 0..b {
        let q_raw = &q_all[bi * qrows..(bi + 1) * qrows];
        let q = &mut q_rope[bi * nh * hd..(bi + 1) * nh * hd];
        if cfg.output_gate {
            // Per-head [q(hd); gate(hd)], as in `qwen_attention_batch`.
            for h in 0..nh {
                q[h * hd..(h + 1) * hd].copy_from_slice(&q_raw[2 * h * hd..(2 * h + 1) * hd]);
                gates[(bi * nh + h) * hd..(bi * nh + h + 1) * hd]
                    .copy_from_slice(&q_raw[(2 * h + 1) * hd..(2 * h + 2) * hd]);
            }
        } else {
            q.copy_from_slice(&q_raw[..nh * hd]);
        }
        let kv = bi * nkv * hd..(bi + 1) * nkv * hd;
        if let Some((bq, bk, bv)) = cfg.bias {
            for (x, bb) in q.iter_mut().zip(bq) {
                *x += bb;
            }
            for (x, bb) in k_all[kv.clone()].iter_mut().zip(bk) {
                *x += bb;
            }
            for (x, bb) in v_all[kv.clone()].iter_mut().zip(bv) {
                *x += bb;
            }
        }
        qk_norm_and_rope(cfg, q, &mut k_all[kv.clone()], nh, nkv, hd, cfg.position + bi);
        cache.append(&k_all[kv.clone()], &v_all[kv], &[]);
    }
    // Every row sees every stored row: the attend of a decode step taken
    // after the whole block was appended.
    let stored = cache.seq_len;
    let mut ao_all = take_buf(b * nh * hd);
    {
        let ao_p = crate::pool::SendMut::new(ao_all.as_mut_ptr());
        let (qr, cache_ref) = (&q_rope, &*cache);
        let run = |b0: usize, b1: usize| {
            let mut imp = take_buf(stored);
            for bi in b0..b1 {
                // SAFETY: row bi owns ao[bi·nh·hd..(bi+1)·nh·hd].
                let ao = unsafe { std::slice::from_raw_parts_mut(ao_p.at(bi * nh * hd), nh * hd) };
                attend_all_heads_upto(
                    &qr[bi * nh * hd..(bi + 1) * nh * hd],
                    cache_ref,
                    nh,
                    heads_per_kv,
                    hd,
                    cfg.scale,
                    None,
                    cfg.softcap,
                    usize::MAX,
                    ao,
                    &mut imp,
                );
            }
            recycle_buf(&mut imp);
        };
        match cfg.pool {
            Some(p) if b > 1 => p.run_rows(b, &run),
            _ => run(0, b),
        }
    }
    cache.truncate_last(b);
    if cfg.output_gate {
        apply_gate(&mut ao_all, &gates);
    }
    let mut out = take_buf(b * cfg.hidden_size);
    wo.matmat(&ao_all, b, &mut out, cfg.pool);
    for buf in [&mut q_all, &mut k_all, &mut v_all, &mut q_rope, &mut gates, &mut ao_all] {
        recycle_buf(buf);
    }
    out
}

/// Dense GQA attention for one DECODE position on a SEALED O(1) layer:
/// projection / qk-norm / partial RoPE / output gate are identical to
/// `qwen_attention`, but the KV cache is replaced by per-KV-group
/// streaming Nyström states (exact window + permanent sinks + landmark
/// skeleton, shared across the group's Q heads). Head masks don't
/// apply — the o1 path is dense, like the masked-on-quantized fallback.
#[allow(clippy::too_many_arguments)]
pub fn qwen_attention_nystrom(
    hidden: &[f32],
    wq: &QTensor,
    wk: &QTensor,
    wv: &QTensor,
    wo: &QTensor,
    cache: &mut LayerKvCache,
    cfg: &QwenAttnCfg,
) -> Vec<f32> {
    check_v_width(cfg);
    let p = project_position(hidden, wq, wk, wv, cfg, cfg.position);
    let mut projected = projected_gate(hidden, cfg);
    let ao = if cache.kept().is_some() {
        cache.seq_len += 1;
        let mut ao = take_buf(cfg.num_heads * cfg.head_dim);
        cache.kept_mut().expect("just seen").rows(&p.q, &p.k, &p.v, 1, &mut ao, cfg.pool);
        ao
    } else {
        cache.o1_step(&p.q, &p.k, &p.v, cfg.num_heads)
    };
    // (p.v was padded to head_dim; drop the zero pad dims again.)
    let mut ao = compact_heads(ao, cfg.num_heads, cfg.head_dim, cfg.v_head_dim);
    if std::env::var("CMF_O1_TRACE").is_ok() {
        eprintln!(
            "o1-trace cpu attn[..8] = {:?} (q[..4]={:?} k[..4]={:?})",
            &ao[..8],
            &p.q[..4],
            &p.k[..4]
        );
    }
    if cfg.output_gate {
        apply_gate(&mut ao, &p.gate);
    }
    if let (Some(raw), Some((_, per_head))) = (projected.as_deref(), cfg.softplus_gate) {
        apply_projected_gate(&mut ao, raw, per_head, cfg.head_dim, cfg.gate_sigmoid);
    }
    let mut out = vec![0.0f32; cfg.hidden_size];
    wo.matvec(&ao, &mut out, cfg.pool);
    if let Some(mut gate) = projected.take() {
        recycle_buf(&mut gate);
    }
    out
}

/// Fused two-position dense attention (speculative verify): projections
/// stream the weights once via `matvec2`; attention runs sequentially
/// (causal dependency through the cache).
#[allow(clippy::too_many_arguments)]
pub fn qwen_attention_pair(
    h1: &[f32],
    h2: &[f32],
    wq: &QTensor,
    wk: &QTensor,
    wv: &QTensor,
    wo: &QTensor,
    cache: &mut LayerKvCache,
    cfg: &QwenAttnCfg,
) -> (Vec<f32>, Vec<f32>) {
    let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let heads_per_kv = nh / nkv;
    check_v_width(cfg);
    let vd = cfg.v_head_dim;

    // Preserve causal ordering across a deferred boundary. The ordinary
    // pair kernel is exact-only and would append both rows before a seal;
    // sequential dispatch lets row B convert and row B+1 use Nyström.
    if cache.o1_sealed()
        || cache.o1_boundary_crossed_by(2)
        || cache
            .o1_pending_boundary()
            .is_some_and(|target| cache.seq_len + 2 == target)
        // V with rows of its own: the fused pair job projects q|k|v from one row.
        || cfg.value_in.is_some()
    {
        let hs = cfg.hidden_size;
        let mut cfg1 = *cfg;
        cfg1.position = cfg.position;
        cfg1.value_in = cfg.value_in.map(|v| &v[..hs]);
        let mut cfg2 = *cfg;
        cfg2.position = cfg.position + 1;
        cfg2.value_in = cfg.value_in.map(|v| &v[hs..2 * hs]);
        return (
            qwen_attention(h1, wq, wk, wv, wo, cache, &cfg1),
            qwen_attention(h2, wq, wk, wv, wo, cache, &cfg2),
        );
    }

    // Fused projections (one weight pass for both positions) — Q, K
    // and V under a single pool dispatch (multi-matrix pair job).
    let mut q1r = take_buf(wq.rows());
    let mut q2r = take_buf(wq.rows());
    let mut k1 = take_buf(nkv * hd);
    let mut k2 = take_buf(nkv * hd);
    let mut v1 = take_buf(nkv * vd);
    let mut v2 = take_buf(nkv * vd);
    QTensor::matvec2_many(
        [wq, wk, wv],
        h1,
        h2,
        [q1r.as_mut_slice(), k1.as_mut_slice(), v1.as_mut_slice()],
        [q2r.as_mut_slice(), k2.as_mut_slice(), v2.as_mut_slice()],
        cfg.pool,
    );
    if let Some((bq, bk, bv)) = cfg.bias {
        for lane in [(&mut q1r, &mut k1, &mut v1), (&mut q2r, &mut k2, &mut v2)] {
            for (x, b) in lane.0.iter_mut().zip(bq) {
                *x += b;
            }
            for (x, b) in lane.1.iter_mut().zip(bk) {
                *x += b;
            }
            for (x, b) in lane.2.iter_mut().zip(bv) {
                *x += b;
            }
        }
    }

    let finish = |mut q_raw: Vec<f32>, k: &mut [f32], pos: usize| -> (Vec<f32>, Vec<f32>) {
        // split + norms + rope, reusing the single-position logic shape
        let (mut q, mut gate) = if cfg.output_gate {
            let mut qn = take_buf(nh * hd);
            let mut g = take_buf(nh * hd);
            for h in 0..nh {
                let src = h * hd * 2;
                let dst = h * hd;
                qn[dst..dst + hd].copy_from_slice(&q_raw[src..src + hd]);
                g[dst..dst + hd].copy_from_slice(&q_raw[src + hd..src + 2 * hd]);
            }
            recycle_buf(&mut q_raw);
            (qn, g)
        } else {
            (q_raw, Vec::new())
        };
        qk_norm_and_rope(cfg, &mut q, k, nh, nkv, hd, pos);
        let _ = &mut gate;
        (q, gate)
    };

    let (mut qa, mut gate1) = finish(q1r, &mut k1, cfg.position);
    let (mut qb, mut gate2) = finish(q2r, &mut k2, cfg.position + 1);
    // V-norm (gemma-4): the closure covers q/k; V is normalized here or
    // the pair prefill caches raw V while singles cache normalized.
    if cfg.v_norm {
        for g in 0..nkv {
            vnorm_head(&mut v1[g * vd..g * vd + vd], cfg.rms_eps);
            vnorm_head(&mut v2[g * vd..g * vd + vd], cfg.rms_eps);
        }
    }
    // V narrower than the head width: zero-pad each head for the cache.
    let mut v1 = pad_heads(v1, nkv, vd, hd);
    let mut v2 = pad_heads(v2, nkv, vd, hd);

    // O(1) prefill trace (see qwen_attention): lane order = position
    // order, so the collected buffer stays position-major.
    cache.o1_push_q(&qa);
    cache.o1_push_q(&qb);
    // Empty alive slice = every head alive (see qwen_attention).
    cache.append(&k1, &v1, &[]);
    let (mut a1, mut imp1) = attend_all_heads(
        &qa,
        cache,
        nh,
        heads_per_kv,
        hd,
        cfg.scale,
        cfg.window,
        cfg.softcap,
    );
    cache.accumulate_imp(&imp1);

    cache.append(&k2, &v2, &[]);
    let (mut a2, mut imp2) = attend_all_heads(
        &qb,
        cache,
        nh,
        heads_per_kv,
        hd,
        cfg.scale,
        cfg.window,
        cfg.softcap,
    );
    cache.accumulate_imp(&imp2);

    if cfg.output_gate {
        apply_gate(&mut a1, &gate1);
        apply_gate(&mut a2, &gate2);
    }
    if let Some((proj, per_head)) = cfg.softplus_gate {
        let mut g1 = take_buf(proj.rows());
        let mut g2 = take_buf(proj.rows());
        proj.matvec2(h1, h2, &mut g1, &mut g2, cfg.pool);
        apply_projected_gate(&mut a1, &g1, per_head, hd, cfg.gate_sigmoid);
        apply_projected_gate(&mut a2, &g2, per_head, hd, cfg.gate_sigmoid);
        recycle_buf(&mut g1);
        recycle_buf(&mut g2);
    }

    // V narrower than the head width: o_proj reads nh·v_head_dim.
    let mut a1 = compact_heads(a1, nh, hd, vd);
    let mut a2 = compact_heads(a2, nh, hd, vd);
    let mut o1 = take_buf(cfg.hidden_size);
    let mut o2 = take_buf(cfg.hidden_size);
    wo.matvec2(&a1, &a2, &mut o1, &mut o2, cfg.pool);
    for b in [
        &mut qa, &mut qb, &mut gate1, &mut gate2, &mut k1, &mut k2, &mut v1, &mut v2, &mut a1,
        &mut a2, &mut imp1, &mut imp2,
    ] {
        recycle_buf(b);
    }
    (o1, o2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::LayerKvCache;

    fn gqa_cache(nkv: usize, hd: usize, rows: usize) -> LayerKvCache {
        let mut c = LayerKvCache::new(nkv, hd);
        c.mode = crate::kv_cache::KvMode::F32;
        for r in 0..rows {
            let k: Vec<f32> = (0..nkv * hd)
                .map(|i| (((r * 31 + i * 7) % 101) as f32 / 101.0 - 0.5) * 3.0)
                .collect();
            let v: Vec<f32> = (0..nkv * hd)
                .map(|i| (((r * 17 + i * 11) % 89) as f32 / 89.0 - 0.5) * 2.0)
                .collect();
            c.append(&k, &v, &[]);
        }
        c
    }

    /// The pooled decode attend (one job over the heads) must equal the
    /// serial grouped kernel bit for bit — output AND importance — at the
    /// MiniCPM5 geometry (16 q-heads over 2 kv-heads, head_dim 128).
    #[test]
    fn pooled_attend_is_bit_identical_to_serial() {
        let (nh, nkv, hd) = (16usize, 2usize, 128usize);
        let pool = crate::pool::Pool::new(3);
        for rows in [7usize, 96, 300] {
            let mut cache = gqa_cache(nkv, hd, rows);
            let q: Vec<f32> = (0..nh * hd)
                .map(|i| (((i * 29) % 113) as f32 / 113.0 - 0.5) * 1.7)
                .collect();
            // Learned sinks (MiMo-V2 SWA layers) ride both kernels too.
            let sinks: Vec<f32> = (0..nh).map(|h| (h as f32 * 0.37).sin() * 3.0).collect();
            for sink in [None, Some(sinks)] {
                cache.sinks = sink.clone();
                for window in [None, Some(50usize)] {
                    let (a, ia) =
                        attend_all_heads(&q, &cache, nh, nh / nkv, hd, 0.088, window, 0.0);
                    let (b, ib) = attend_all_heads_pool(
                        &q,
                        &cache,
                        nh,
                        nh / nkv,
                        hd,
                        0.088,
                        window,
                        0.0,
                        Some(&pool),
                    );
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    let s = sink.is_some();
                    assert_eq!(
                        bits(&a),
                        bits(&b),
                        "out rows={rows} window={window:?} sink={s}"
                    );
                    assert_eq!(
                        bits(&ia),
                        bits(&ib),
                        "imp rows={rows} window={window:?} sink={s}"
                    );
                }
            }
        }
    }

    /// The capped (parallel-prefill) attend equals the incremental one for
    /// a sliding window with learned sinks as well.
    #[test]
    fn capped_attend_with_sinks_and_window_equals_incremental() {
        let (nh, nkv, hd) = (6usize, 2usize, 16usize);
        let total = 20usize;
        let sinks: Vec<f32> = (0..nh).map(|h| h as f32 * 0.6 - 1.5).collect();
        let mut full = gqa_cache(nkv, hd, total);
        full.sinks = Some(sinks.clone());
        for upto in [1usize, 2, 3, 4, 11, 20] {
            let mut partial = gqa_cache(nkv, hd, upto);
            partial.sinks = Some(sinks.clone());
            let q: Vec<f32> = (0..nh * hd)
                .map(|i| (((i * 41 + upto) % 89) as f32 / 89.0 - 0.5) * 2.3)
                .collect();
            let (a, ia) = attend_all_heads(&q, &partial, nh, nh / nkv, hd, 0.25, Some(3), 0.0);
            let mut b = vec![0f32; nh * hd];
            let mut ib = vec![0f32; upto];
            attend_all_heads_upto(
                &q,
                &full,
                nh,
                nh / nkv,
                hd,
                0.25,
                Some(3),
                0.0,
                upto,
                &mut b,
                &mut ib,
            );
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a), bits(&b), "out upto={upto}");
            assert_eq!(bits(&ia), bits(&ib), "imp upto={upto}");
        }
    }

    /// MiMo-V2-shaped layer config: 4 Q heads over `nkv` KV heads, head_dim
    /// 8, V heads 4 wide, partial rotary 4, optional window and sinks.
    #[allow(clippy::too_many_arguments)]
    fn narrow_cfg<'a>(
        nkv: usize,
        inv: &'a [f32],
        position: usize,
        window: Option<usize>,
        pool: Option<&'a crate::pool::Pool>,
    ) -> QwenAttnCfg<'a> {
        QwenAttnCfg {
            mrope: None,
            num_heads: 4,
            num_kv_heads: nkv,
            head_dim: 8,
            hidden_size: 16,
            position,
            inv_freq: inv,
            rotary_dim: 4,
            scale: 1.0 / (8f32).sqrt(),
            softcap: 0.0,
            window,
            v_norm: false,
            qk_norm_after_rope: false,
            gate_sigmoid: false,
            q_norm: None,
            k_norm: None,
            output_gate: false,
            softplus_gate: None,
            rope_scale: 1.0,
            bias: None,
            rms_eps: 1e-6,
            norm_style: cortiq_core::NormStyle::Qwen,
            pool,
            v_head_dim: 4,
            value_in: None,
        }
    }

    #[test]
    fn no_rope_layer_skips_global_frequency_table() {
        // Recursive Flint keeps the normal global frequency table in the
        // pipeline, but its full-attention layers have rotary_dim=0.  A
        // no-RoPE layer must be an identity transform, not a zero-width
        // slice passed to every entry in that table.
        let (nh, nkv, hd) = (2usize, 1usize, 8usize);
        let inv = rope_inv_freq(hd, 10_000.0);
        let cfg = QwenAttnCfg {
            mrope: None,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            hidden_size: nh * hd,
            position: 17,
            inv_freq: &inv,
            rotary_dim: 0,
            scale: 1.0 / (hd as f32).sqrt(),
            softcap: 0.0,
            window: None,
            v_norm: false,
            qk_norm_after_rope: false,
            gate_sigmoid: false,
            q_norm: None,
            k_norm: None,
            output_gate: false,
            softplus_gate: None,
            rope_scale: 1.0,
            bias: None,
            rms_eps: 1e-6,
            norm_style: cortiq_core::NormStyle::Qwen,
            pool: None,
            v_head_dim: hd,
            value_in: None,
        };
        let mut q: Vec<f32> = (0..nh * hd).map(|i| i as f32 - 7.5).collect();
        let mut k: Vec<f32> = (0..nkv * hd).map(|i| i as f32 * 0.25 - 1.0).collect();
        let q_before = q.clone();
        let k_before = k.clone();
        qk_norm_and_rope(&cfg, &mut q, &mut k, nh, nkv, hd, cfg.position);
        assert_eq!(q, q_before);
        assert_eq!(k, k_before);
    }

    /// V heads narrower than Q/K (MiMo-V2: 128 vs 192): the padded-cache /
    /// compacted-output path must equal a direct reference that never pads
    /// — native vd-wide V rows, per-head softmax (with the window and the
    /// learned sink), o_proj over nh·vd — to < 1e-6, position by position.
    #[test]
    fn narrow_v_attention_matches_direct_reference() {
        let (nh, hd, vd, hs, rd) = (4usize, 8usize, 4usize, 16usize, 4usize);
        let inv = rope_inv_freq(rd, 10_000.0);
        for (nkv, window, sinks) in [
            (1usize, None, None),
            (2, Some(3usize), Some(vec![0.4f32, -1.0, 2.0, 0.1])),
            (2, None, Some(vec![-0.3f32, 0.9, 0.0, 1.7])),
        ] {
            let hpk = nh / nkv;
            let wq = synth(nh * hd, hs, 11);
            let wk = synth(nkv * hd, hs, 12);
            let wv = synth(nkv * vd, hs, 13);
            let wo = synth(hs, nh * vd, 14);
            let (fq, fk, fv, fo) = (
                wq.as_f32().unwrap().to_vec(),
                wk.as_f32().unwrap().to_vec(),
                wv.as_f32().unwrap().to_vec(),
                wo.as_f32().unwrap().to_vec(),
            );
            let mut cache = LayerKvCache::new(nkv, hd);
            cache.mode = crate::kv_cache::KvMode::F32;
            cache.sinks = sinks.clone();
            // Reference state: rotated keys and NATIVE-width values.
            let mut ref_k: Vec<Vec<f32>> = Vec::new();
            let mut ref_v: Vec<Vec<f64>> = Vec::new();
            for pos in 0..7usize {
                let x: Vec<f32> = (0..hs)
                    .map(|i| ((i as f32 + 1.0) * (pos as f32 + 0.5) * 0.37).sin())
                    .collect();
                let got = qwen_attention(
                    &x,
                    &wq,
                    &wk,
                    &wv,
                    &wo,
                    &mut cache,
                    &narrow_cfg(nkv, &inv, pos, window, None),
                );
                // ── direct reference ──
                let mv = |w: &[f32], rows: usize| -> Vec<f32> {
                    (0..rows)
                        .map(|r| (0..hs).map(|j| w[r * hs + j] * x[j]).sum::<f32>())
                        .collect()
                };
                let mut q = mv(&fq, nh * hd);
                let mut k = mv(&fk, nkv * hd);
                let v = mv(&fv, nkv * vd);
                for h in 0..nh {
                    rope_rotate(&mut q[h * hd..h * hd + rd], pos, &inv);
                }
                for g in 0..nkv {
                    rope_rotate(&mut k[g * hd..g * hd + rd], pos, &inv);
                }
                ref_k.push(k);
                ref_v.push(v.iter().map(|&a| a as f64).collect());
                let stored = pos + 1;
                let first = window.map(|w| stored.saturating_sub(w)).unwrap_or(0);
                let mut ao = vec![0f64; nh * vd];
                for h in 0..nh {
                    let g = h / hpk;
                    let mut z: Vec<f64> = (first..stored)
                        .map(|p| {
                            (0..hd)
                                .map(|d| q[h * hd + d] as f64 * ref_k[p][g * hd + d] as f64)
                                .sum::<f64>()
                                / (hd as f64).sqrt()
                        })
                        .collect();
                    if let Some(s) = &sinks {
                        z.push(s[h] as f64);
                    }
                    let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = z.iter().map(|&a| (a - m).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    for (j, p) in (first..stored).enumerate() {
                        for d in 0..vd {
                            ao[h * vd + d] += e[j] / sum * ref_v[p][g * vd + d];
                        }
                    }
                }
                for i in 0..hs {
                    let want: f64 = (0..nh * vd)
                        .map(|j| fo[i * nh * vd + j] as f64 * ao[j])
                        .sum();
                    assert!(
                        (got[i] as f64 - want).abs() < 1e-6,
                        "nkv {nkv} window {window:?} sinks {} pos {pos} out[{i}]: {} vs {want}",
                        sinks.is_some(),
                        got[i]
                    );
                }
            }
            // The cache holds V padded to head_dim with exact zeros.
            for g in 0..nkv {
                let vals = cache.head_values(g);
                assert_eq!(vals.len(), 7 * hd);
                for p in 0..7 {
                    assert!(vals[p * hd + vd..(p + 1) * hd].iter().all(|&x| x == 0.0));
                    for d in 0..vd {
                        assert_eq!(vals[p * hd + d] as f64, ref_v[p][g * vd + d]);
                    }
                }
            }
        }
    }

    /// The batched-chunk and the fused-pair attention paths reach the same
    /// narrow-V / sink / window layer: both must be bit-identical to the
    /// single-position path (same kernels, same order).
    #[test]
    fn narrow_v_batch_and_pair_equal_singles() {
        let (hd, vd, hs, rd) = (8usize, 4usize, 16usize, 4usize);
        let inv = rope_inv_freq(rd, 10_000.0);
        let nkv = 2usize;
        let wq = synth(4 * hd, hs, 21);
        let wk = synth(nkv * hd, hs, 22);
        let wv = synth(nkv * vd, hs, 23);
        let wo = synth(hs, 4 * vd, 24);
        let sinks = Some(vec![0.3f32, -0.8, 1.2, 0.0]);
        let xs: Vec<Vec<f32>> = (0..9)
            .map(|p| {
                (0..hs)
                    .map(|i| ((i * 3 + p * 5) as f32 * 0.21).cos())
                    .collect()
            })
            .collect();
        let fresh = || {
            let mut c = LayerKvCache::new(nkv, hd);
            c.mode = crate::kv_cache::KvMode::F32;
            c.sinks = sinks.clone();
            c
        };
        let pool = crate::pool::Pool::new(2);
        for pool in [None, Some(&pool)] {
            for window in [None, Some(3usize)] {
                let mut c1 = fresh();
                let singles: Vec<Vec<f32>> = (0..xs.len())
                    .map(|p| {
                        qwen_attention(
                            &xs[p],
                            &wq,
                            &wk,
                            &wv,
                            &wo,
                            &mut c1,
                            &narrow_cfg(nkv, &inv, p, window, pool),
                        )
                    })
                    .collect();
                // Batched chunks of 4 + 5 positions.
                let mut c2 = fresh();
                let mut batched = Vec::new();
                for (p0, n) in [(0usize, 4usize), (4, 5)] {
                    let flat: Vec<f32> = xs[p0..p0 + n].iter().flatten().copied().collect();
                    let out = qwen_attention_batch(
                        &flat,
                        n,
                        &wq,
                        &wk,
                        &wv,
                        &wo,
                        &mut c2,
                        &narrow_cfg(nkv, &inv, p0, window, pool),
                    );
                    for bi in 0..n {
                        batched.push(out[bi * hs..(bi + 1) * hs].to_vec());
                    }
                }
                // Pairs (the last position single).
                let mut c3 = fresh();
                let mut paired = Vec::new();
                for p in (0..8).step_by(2) {
                    let (a, b) = qwen_attention_pair(
                        &xs[p],
                        &xs[p + 1],
                        &wq,
                        &wk,
                        &wv,
                        &wo,
                        &mut c3,
                        &narrow_cfg(nkv, &inv, p, window, pool),
                    );
                    paired.push(a);
                    paired.push(b);
                }
                paired.push(qwen_attention(
                    &xs[8],
                    &wq,
                    &wk,
                    &wv,
                    &wo,
                    &mut c3,
                    &narrow_cfg(nkv, &inv, 8, window, pool),
                ));
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                for p in 0..xs.len() {
                    let w = window;
                    let pl = pool.is_some();
                    assert_eq!(
                        bits(&singles[p]),
                        bits(&batched[p]),
                        "batch p{p} w{w:?} pool {pl}"
                    );
                    assert_eq!(
                        bits(&singles[p]),
                        bits(&paired[p]),
                        "pair p{p} w{w:?} pool {pl}"
                    );
                }
                assert_eq!(c1.head_values(0), c2.head_values(0));
                assert_eq!(c1.head_values(1), c3.head_values(1));
            }
        }
    }

    /// A position attended after the whole chunk was appended, capped at
    /// the rows it could see (`upto`), equals attending right after its
    /// own append — the contract of the parallel prefill attend.
    #[test]
    fn capped_attend_equals_incremental_attend() {
        let (nh, nkv, hd) = (8usize, 2usize, 64usize);
        let total = 40usize;
        let full = gqa_cache(nkv, hd, total);
        for upto in [1usize, 5, 23, 40] {
            let partial = gqa_cache(nkv, hd, upto);
            let q: Vec<f32> = (0..nh * hd)
                .map(|i| (((i * 37 + upto) % 97) as f32 / 97.0 - 0.5) * 2.1)
                .collect();
            let (a, ia) = attend_all_heads(&q, &partial, nh, nh / nkv, hd, 0.125, None, 0.0);
            let mut b = vec![0f32; nh * hd];
            let mut ib = vec![0f32; upto];
            attend_all_heads_upto(
                &q,
                &full,
                nh,
                nh / nkv,
                hd,
                0.125,
                None,
                0.0,
                upto,
                &mut b,
                &mut ib,
            );
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a), bits(&b), "out upto={upto}");
            assert_eq!(bits(&ia), bits(&ib), "imp upto={upto}");
        }
    }

    fn synth(rows: usize, cols: usize, salt: usize) -> QTensor {
        QTensor::from_f32(
            (0..rows * cols)
                .map(|i| (((i * 13 + salt * 7) % 97) as f32 / 97.0 - 0.5) * 0.4)
                .collect(),
            rows,
            cols,
        )
    }

    /// Every projection path must apply identical semantics: the pair
    /// path (prefill / speculative verify) once missed the q/k/v bias
    /// while singles had it — healthy PPL, garbage generation.
    #[test]
    fn pair_with_bias_matches_two_singles() {
        let (nh, nkv, hd, hs) = (2usize, 1usize, 4usize, 8usize);
        let wq = synth(nh * hd, hs, 1);
        let wk = synth(nkv * hd, hs, 2);
        let wv = synth(nkv * hd, hs, 3);
        let wo = synth(hs, nh * hd, 4);
        let bq: Vec<f32> = (0..nh * hd).map(|i| 0.1 + 0.01 * i as f32).collect();
        let bk: Vec<f32> = (0..nkv * hd).map(|i| -0.2 + 0.02 * i as f32).collect();
        let bv: Vec<f32> = (0..nkv * hd).map(|i| 0.05 * i as f32).collect();
        let inv = rope_inv_freq(hd, 10_000.0);
        let cfg = |position| QwenAttnCfg {
            mrope: None,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            hidden_size: hs,
            position,
            inv_freq: &inv,
            rotary_dim: hd,
            scale: 1.0 / (hd as f32).sqrt(),
            softcap: 0.0,
            window: None,
            v_norm: false,
            qk_norm_after_rope: false,
            gate_sigmoid: false,
            q_norm: None,
            k_norm: None,
            output_gate: false,
            softplus_gate: None,
            rope_scale: 1.0,
            bias: Some((&bq, &bk, &bv)),
            rms_eps: 1e-6,
            norm_style: cortiq_core::NormStyle::Qwen,
            pool: None,
            v_head_dim: hd,
            value_in: None,
        };
        let h1: Vec<f32> = (0..hs).map(|i| (i as f32 * 0.3).sin()).collect();
        let h2: Vec<f32> = (0..hs).map(|i| (i as f32 * 0.7).cos()).collect();

        let mut c_ref = LayerKvCache::new(nkv, hd);
        let r1 = qwen_attention(&h1, &wq, &wk, &wv, &wo, &mut c_ref, &cfg(0));
        let r2 = qwen_attention(&h2, &wq, &wk, &wv, &wo, &mut c_ref, &cfg(1));

        let mut c = LayerKvCache::new(nkv, hd);
        let (p1, p2) = qwen_attention_pair(&h1, &h2, &wq, &wk, &wv, &wo, &mut c, &cfg(0));
        for (a, b) in r1.iter().zip(&p1) {
            assert!((a - b).abs() < 1e-5, "lane1 {a} vs {b}");
        }
        for (a, b) in r2.iter().zip(&p2) {
            assert!((a - b).abs() < 1e-5, "lane2 {a} vs {b}");
        }
    }

    /// gemma-4 V-norm: the pair path once normalized q/k but cached RAW
    /// V — healthy singles, diverging pair prefill.
    #[test]
    fn pair_with_v_norm_matches_two_singles() {
        let (nh, nkv, hd, hs) = (2usize, 1usize, 4usize, 8usize);
        let wq = synth(nh * hd, hs, 5);
        let wk = synth(nkv * hd, hs, 6);
        let wv = synth(nkv * hd, hs, 7);
        let wo = synth(hs, nh * hd, 8);
        let inv = rope_inv_freq(hd, 10_000.0);
        let cfg = |position| QwenAttnCfg {
            mrope: None,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            hidden_size: hs,
            position,
            inv_freq: &inv,
            rotary_dim: hd,
            scale: 1.0 / (hd as f32).sqrt(),
            softcap: 0.0,
            window: None,
            v_norm: true,
            qk_norm_after_rope: false,
            gate_sigmoid: false,
            q_norm: None,
            k_norm: None,
            output_gate: false,
            softplus_gate: None,
            rope_scale: 1.0,
            bias: None,
            rms_eps: 1e-6,
            norm_style: cortiq_core::NormStyle::Qwen,
            pool: None,
            v_head_dim: hd,
            value_in: None,
        };
        let h1: Vec<f32> = (0..hs).map(|i| (i as f32 * 0.4).sin()).collect();
        let h2: Vec<f32> = (0..hs).map(|i| (i as f32 * 0.9).cos()).collect();

        let mut c_ref = LayerKvCache::new(nkv, hd);
        let r1 = qwen_attention(&h1, &wq, &wk, &wv, &wo, &mut c_ref, &cfg(0));
        let r2 = qwen_attention(&h2, &wq, &wk, &wv, &wo, &mut c_ref, &cfg(1));

        let mut c = LayerKvCache::new(nkv, hd);
        let (p1, p2) = qwen_attention_pair(&h1, &h2, &wq, &wk, &wv, &wo, &mut c, &cfg(0));
        for (a, b) in r1.iter().zip(&p1) {
            assert!((a - b).abs() < 1e-5, "lane1 {a} vs {b}");
        }
        for (a, b) in r2.iter().zip(&p2) {
            assert!((a - b).abs() < 1e-5, "lane2 {a} vs {b}");
        }
    }

    #[test]
    fn laguna_per_head_softplus_gate_matches_reference() {
        let (nh, nkv, hd, hs) = (2usize, 1usize, 2usize, 4usize);
        let zeros = |rows, cols| QTensor::from_f32(vec![0.0; rows * cols], rows, cols);
        let wq = zeros(nh * hd, hs);
        let wk = zeros(nkv * hd, hs);
        let wv = QTensor::from_f32(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], nkv * hd, hs);
        let wo = QTensor::from_f32(
            vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            hs,
            nh * hd,
        );
        let gate = QTensor::from_f32(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], nh, hs);
        let inv = rope_inv_freq(hd, 10_000.0);
        let cfg = QwenAttnCfg {
            mrope: None,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            hidden_size: hs,
            position: 0,
            inv_freq: &inv,
            rotary_dim: hd,
            q_norm: None,
            k_norm: None,
            output_gate: false,
            softplus_gate: Some((&gate, true)),
            rope_scale: 1.0,
            rms_eps: 1e-6,
            scale: 1.0 / (hd as f32).sqrt(),
            softcap: 0.0,
            window: None,
            v_norm: false,
            qk_norm_after_rope: false,
            gate_sigmoid: false,
            norm_style: cortiq_core::NormStyle::Qwen,
            bias: None,
            pool: None,
            v_head_dim: hd,
            value_in: None,
        };
        let hidden = vec![0.0, 1.0, 2.0, 3.0];
        let mut cache = LayerKvCache::new(nkv, hd);
        let out = qwen_attention(&hidden, &wq, &wk, &wv, &wo, &mut cache, &cfg);
        let expected = [0.0, softplus(0.0), 0.0, softplus(1.0)];
        for (actual, expected) in out.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
        }
    }

    #[test]
    fn yarn_frequency_endpoints_match_interpolation_contract() {
        let freq = yarn_inv_freq(64, 500_000.0, 128.0, 8192, 32.0, 1.0);
        let base = rope_inv_freq(64, 500_000.0);
        assert_eq!(freq.len(), 32);
        assert!((freq[0] - base[0]).abs() < 1e-7);
        assert!((freq[31] - base[31] / 128.0).abs() < 1e-9);
    }

    #[test]
    fn rope_preserves_norm() {
        let mut q = vec![1.0, 0.0, 0.5, 0.5];
        let before: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        rope_rotate(&mut q, 7, &rope_inv_freq(4, 10000.0));
        let after: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((before - after).abs() < 1e-5);
    }

    #[test]
    fn rope_identity_at_position_zero() {
        let mut q = vec![0.3, -0.7, 1.1, 0.2];
        let orig = q.clone();
        rope_rotate(&mut q, 0, &rope_inv_freq(4, 10000.0));
        for (a, b) in q.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn attention_head_uniform() {
        let head_dim = 4;
        let seq_len = 3;
        let q = vec![1.0; head_dim];
        let k = vec![1.0; seq_len * head_dim];
        let v = vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0,
        ];
        let (out, probs) = attention_head(&q, &k, &v, head_dim, seq_len);
        for d in 0..3 {
            assert!((out[d] - 1.0 / 3.0).abs() < 0.1);
        }
        let mass: f32 = probs.iter().sum();
        assert!((mass - 1.0).abs() < 1e-5, "probs must sum to 1");
    }

    #[test]
    fn dead_group_skips_projection_and_cache() {
        let (heads, kv, hd, hidden) = (4usize, 2usize, 4usize, 8usize);
        let mut cache = LayerKvCache::new(kv, hd);
        let h_in = vec![0.5f32; hidden];
        let wq = vec![0.1f32; heads * hd * hidden];
        let wk = vec![0.1f32; kv * hd * hidden];
        let wv = vec![0.1f32; kv * hd * hidden];
        let wo = vec![0.1f32; hidden * heads * hd];

        // Kill group 1 (Q heads 2 and 3).
        let active = vec![true, true, false, false];
        let inv_freq = rope_inv_freq(hd, 1e4);
        let out = multi_head_attention(
            &h_in, &wq, &wk, &wv, &wo, &mut cache, heads, kv, hd, hidden, 0, &active, &inv_freq,
        );
        assert_eq!(cache.head_len(0), 1, "live group cached");
        assert_eq!(cache.head_len(1), 0, "dead group must not be cached");
        assert!(
            out.iter().any(|&x| x.abs() > 1e-9),
            "live heads still produce output"
        );
    }

    #[test]
    fn attention_pair_equals_two_sequential_calls() {
        let (heads, kv, hd, hidden) = (4usize, 2usize, 4usize, 8usize);
        let mk = |salt: usize, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * 7 + salt * 13) % 89) as f32 / 89.0 - 0.5)
                .collect()
        };
        let h1 = mk(1, hidden);
        let h2 = mk(2, hidden);
        let wq = mk(3, heads * hd * hidden);
        let wk = mk(4, kv * hd * hidden);
        let wv = mk(5, kv * hd * hidden);
        let wo = mk(6, hidden * heads * hd);
        let inv_freq = rope_inv_freq(hd, 1e4);

        // Reference: two sequential single-position calls.
        let mut c_ref = LayerKvCache::new(kv, hd);
        let r1 = multi_head_attention(
            &h1, &wq, &wk, &wv, &wo, &mut c_ref, heads, kv, hd, hidden, 5, &[true; 4], &inv_freq,
        );
        let r2 = multi_head_attention(
            &h2, &wq, &wk, &wv, &wo, &mut c_ref, heads, kv, hd, hidden, 6, &[true; 4], &inv_freq,
        );

        // Fused pair.
        let mut c_pair = LayerKvCache::new(kv, hd);
        let (p1, p2) = multi_head_attention_pair(
            &h1,
            &h2,
            &wq,
            &wk,
            &wv,
            &wo,
            &mut c_pair,
            heads,
            kv,
            hd,
            hidden,
            5,
            &inv_freq,
        );

        assert_eq!(r1, p1, "pair lane 1 must be bit-identical");
        assert_eq!(r2, p2, "pair lane 2 must be bit-identical");
        assert_eq!(c_ref.seq_len, c_pair.seq_len);
        assert_eq!(c_ref.head_keys(0), c_pair.head_keys(0));
    }

    #[test]
    fn masked_equals_dense_when_all_heads_alive() {
        let (heads, kv, hd, hidden) = (2usize, 1usize, 4usize, 8usize);
        let h_in: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.3).sin()).collect();
        let wq: Vec<f32> = (0..heads * hd * hidden)
            .map(|i| (i as f32 * 0.01).cos() * 0.1)
            .collect();
        let wk: Vec<f32> = (0..kv * hd * hidden)
            .map(|i| (i as f32 * 0.02).sin() * 0.1)
            .collect();
        let wv: Vec<f32> = (0..kv * hd * hidden)
            .map(|i| (i as f32 * 0.03).cos() * 0.1)
            .collect();
        let wo: Vec<f32> = (0..hidden * heads * hd)
            .map(|i| (i as f32 * 0.04).sin() * 0.1)
            .collect();

        let mut c1 = LayerKvCache::new(kv, hd);
        let mut c2 = LayerKvCache::new(kv, hd);
        let inv_freq = rope_inv_freq(hd, 1e4);
        let dense = multi_head_attention(
            &h_in,
            &wq,
            &wk,
            &wv,
            &wo,
            &mut c1,
            heads,
            kv,
            hd,
            hidden,
            0,
            &[true, true],
            &inv_freq,
        );
        let masked = multi_head_attention(
            &h_in, &wq, &wk, &wv, &wo, &mut c2, heads, kv, hd, hidden, 0, &[true; 2], &inv_freq,
        );
        for (a, b) in dense.iter().zip(&masked) {
            assert_eq!(a, b, "full mask must be bit-identical to dense");
        }
    }

    /// Spark-X2.5's sliding layer (head-wise sigmoid g_proj gate, window
    /// 6 here) with its tail trimmed after every call answers bit for bit
    /// what the untrimmed cache does — per position, in batched chunks of
    /// 5 and 13 (the per-position and pool-parallel `upto` attends), and in
    /// fused pairs with a 2-row rollback in between.
    #[test]
    fn swa_trim_batch_pair_single_equal() {
        let (nh, nkv, hd, hs) = (4usize, 2usize, 8usize, 16usize);
        let w = 6usize;
        let inv = rope_inv_freq(hd, 10_000.0);
        let wq = synth(nh * hd, hs, 31);
        let wk = synth(nkv * hd, hs, 32);
        let wv = synth(nkv * hd, hs, 33);
        let wo = synth(hs, nh * hd, 34);
        let gp = synth(nh, hs, 35);
        let n = 64usize;
        let xs: Vec<Vec<f32>> = (0..n)
            .map(|p| {
                (0..hs)
                    .map(|i| ((i * 5 + p * 3) as f32 * 0.17).sin())
                    .collect()
            })
            .collect();
        let cfg = |position: usize, pool: Option<&'static crate::pool::Pool>| QwenAttnCfg {
            mrope: None,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            hidden_size: hs,
            position,
            inv_freq: &inv,
            rotary_dim: hd,
            scale: 1.0 / (hd as f32).sqrt(),
            softcap: 0.0,
            window: Some(w),
            v_norm: false,
            qk_norm_after_rope: false,
            gate_sigmoid: true,
            q_norm: None,
            k_norm: None,
            output_gate: false,
            softplus_gate: Some((&gp, true)),
            rope_scale: 1.0,
            bias: None,
            rms_eps: 1e-6,
            norm_style: cortiq_core::NormStyle::Qwen,
            pool,
            v_head_dim: hd,
            value_in: None,
        };
        let fresh = || {
            let mut c = LayerKvCache::new(nkv, hd);
            c.mode = crate::kv_cache::KvMode::F32;
            c
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        static POOL: std::sync::OnceLock<crate::pool::Pool> = std::sync::OnceLock::new();
        let pool: &'static crate::pool::Pool = POOL.get_or_init(|| crate::pool::Pool::new(2));
        for pool in [None, Some(pool)] {
            // Two arms, identical calls; `trim` trims after each one.
            let run = |trim: bool| {
                let (mut cs, mut cb, mut cp) = (fresh(), fresh(), fresh());
                let mut out_s = Vec::new();
                for (p, x) in xs.iter().enumerate() {
                    out_s.push(qwen_attention(
                        x,
                        &wq,
                        &wk,
                        &wv,
                        &wo,
                        &mut cs,
                        &cfg(p, pool),
                    ));
                    if trim {
                        cs.trim_window(w, 2, 4);
                    }
                }
                let mut out_b = Vec::new();
                let mut p0 = 0usize;
                for &b in [5usize, 13].iter().cycle() {
                    if p0 >= n {
                        break;
                    }
                    let b = b.min(n - p0);
                    let flat: Vec<f32> = xs[p0..p0 + b].iter().flatten().copied().collect();
                    let o =
                        qwen_attention_batch(&flat, b, &wq, &wk, &wv, &wo, &mut cb, &cfg(p0, pool));
                    out_b.extend(o.chunks(hs).map(|r| r.to_vec()));
                    if trim {
                        cb.trim_window(w, 2, 4);
                    }
                    p0 += b;
                }
                let mut out_p = Vec::new();
                let mut p = 0usize;
                while p + 1 < n {
                    let (a, b) = qwen_attention_pair(
                        &xs[p],
                        &xs[p + 1],
                        &wq,
                        &wk,
                        &wv,
                        &wo,
                        &mut cp,
                        &cfg(p, pool),
                    );
                    if trim {
                        cp.trim_window(w, 2, 4);
                    }
                    // Every third pair is a rejected draft: roll it back
                    // and run the pair again on other inputs.
                    if (p / 2) % 3 == 1 {
                        cp.truncate_last(2);
                        let (a2, b2) = qwen_attention_pair(
                            &xs[p + 1],
                            &xs[p],
                            &wq,
                            &wk,
                            &wv,
                            &wo,
                            &mut cp,
                            &cfg(p, pool),
                        );
                        out_p.push(a2);
                        out_p.push(b2);
                        if trim {
                            cp.trim_window(w, 2, 4);
                        }
                    } else {
                        out_p.push(a);
                        out_p.push(b);
                    }
                    p += 2;
                }
                (out_s, out_b, out_p, cs.base(), cb.base(), cp.base())
            };
            let (s0, b0, p0, ..) = run(false);
            let (s1, b1, p1, bs, bb, bp) = run(true);
            assert!(bs > 0 && bb > 0 && bp > 0, "the trim fired: {bs} {bb} {bp}");
            let pl = pool.is_some();
            for p in 0..n {
                assert_eq!(bits(&s0[p]), bits(&s1[p]), "single p{p} pool {pl}");
                assert_eq!(bits(&b0[p]), bits(&b1[p]), "batch p{p} pool {pl}");
                // The batched walk is the per-position one, bit for bit.
                assert_eq!(bits(&s0[p]), bits(&b1[p]), "batch vs single p{p} pool {pl}");
            }
            for (p, (a, b)) in p0.iter().zip(&p1).enumerate() {
                assert_eq!(bits(a), bits(b), "pair row {p} pool {pl}");
            }
        }
    }
}

/// HunYuan dense applies the per-head q/k RMSNorm AFTER RoPE. A rotation
/// keeps a head's RMS, so the two orders differ exactly by where the norm
/// WEIGHTS land — which is why the flag exists instead of a weight fold.
#[cfg(test)]
mod qk_norm_order_tests {
    use super::*;

    fn cfg<'a>(
        inv: &'a [f32],
        qw: &'a [f32],
        kw: &'a [f32],
        late: bool,
        hd: usize,
    ) -> QwenAttnCfg<'a> {
        QwenAttnCfg {
            mrope: None,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: hd,
            hidden_size: 4 * hd,
            position: 7,
            inv_freq: inv,
            rotary_dim: hd,
            scale: 1.0 / (hd as f32).sqrt(),
            softcap: 0.0,
            window: None,
            v_norm: false,
            qk_norm_after_rope: late,
            gate_sigmoid: false,
            q_norm: Some(qw),
            k_norm: Some(kw),
            output_gate: false,
            softplus_gate: None,
            rope_scale: 1.0,
            bias: None,
            rms_eps: 1e-6,
            norm_style: cortiq_core::NormStyle::Qwen,
            pool: None,
            v_head_dim: hd,
            value_in: None,
        }
    }

    /// Reference for the late order, written independently of the helper:
    /// rotate every head, then x̂·w with the RMS of the ROTATED head.
    fn late_reference(x: &[f32], w: &[f32], hd: usize, pos: usize, inv: &[f32]) -> Vec<f32> {
        let mut y = x.to_vec();
        for h in 0..x.len() / hd {
            let head = &mut y[h * hd..(h + 1) * hd];
            rope_rotate(head, pos, inv);
            let ss: f64 = head.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv_rms = 1.0 / (ss / hd as f64 + 1e-6).sqrt();
            for (d, v) in head.iter_mut().enumerate() {
                *v = ((*v as f64) * inv_rms) as f32 * w[d];
            }
        }
        y
    }

    #[test]
    fn late_order_matches_reference_and_differs_from_early() {
        let hd = 16;
        let inv = rope_inv_freq(hd, 10_000.0);
        // Non-pair-symmetric norm weights: the only case where the order matters.
        let qw: Vec<f32> = (0..hd).map(|d| 0.5 + 0.1 * d as f32).collect();
        let kw: Vec<f32> = (0..hd).map(|d| 1.5 - 0.05 * d as f32).collect();
        let q0: Vec<f32> = (0..2 * hd).map(|i| ((i * 7) % 11) as f32 * 0.3 - 1.0).collect();
        let k0: Vec<f32> = (0..hd).map(|i| ((i * 5) % 13) as f32 * 0.2 - 1.2).collect();

        let (mut q_late, mut k_late) = (q0.clone(), k0.clone());
        let c_late = cfg(&inv, &qw, &kw, true, hd);
        qk_norm_and_rope(&c_late, &mut q_late, &mut k_late, 2, 1, hd, 7);
        let q_ref = late_reference(&q0, &qw, hd, 7, &inv);
        let k_ref = late_reference(&k0, &kw, hd, 7, &inv);
        for (a, b) in q_late.iter().zip(&q_ref) {
            assert!((a - b).abs() < 1e-5, "q late: {a} vs {b}");
        }
        for (a, b) in k_late.iter().zip(&k_ref) {
            assert!((a - b).abs() < 1e-5, "k late: {a} vs {b}");
        }

        let (mut q_early, mut k_early) = (q0.clone(), k0.clone());
        let c_early = cfg(&inv, &qw, &kw, false, hd);
        qk_norm_and_rope(&c_early, &mut q_early, &mut k_early, 2, 1, hd, 7);
        let dq: f32 = q_early.iter().zip(&q_late).map(|(a, b)| (a - b).abs()).sum();
        assert!(dq > 1e-2, "orders must differ with non-symmetric weights ({dq})");
    }

    #[test]
    fn orders_coincide_for_pair_symmetric_weights() {
        // w_i == w_{i+hd/2}: the rotation commutes with the diagonal scale,
        // so both orders must agree to float precision.
        let hd = 8;
        let inv = rope_inv_freq(hd, 10_000.0);
        let half: Vec<f32> = vec![0.7, 1.3, 0.9, 1.1];
        let w: Vec<f32> = half.iter().chain(&half).copied().collect();
        let q0: Vec<f32> = (0..2 * hd).map(|i| (i as f32 * 0.37).sin()).collect();
        let k0: Vec<f32> = (0..hd).map(|i| (i as f32 * 0.53).cos()).collect();
        let (mut qa, mut ka) = (q0.clone(), k0.clone());
        let (mut qb, mut kb) = (q0.clone(), k0.clone());
        qk_norm_and_rope(&cfg(&inv, &w, &w, true, hd), &mut qa, &mut ka, 2, 1, hd, 7);
        qk_norm_and_rope(&cfg(&inv, &w, &w, false, hd), &mut qb, &mut kb, 2, 1, hd, 7);
        for (a, b) in qa.iter().zip(&qb).chain(ka.iter().zip(&kb)) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }
}

#[cfg(test)]
mod splitk_tests {
    use super::*;
    use crate::kv_cache::{KvMode, LayerKvCache};

    /// The pooled decode attend (split-K on x86-64, per-head jobs
    /// elsewhere) against the serial grouped attend: full context and a
    /// window, a context that is not a multiple of the chunk, output and
    /// importance.
    #[test]
    fn pooled_decode_attend_matches_serial() {
        let (nkv, hd, hpk) = (2usize, 64usize, 4usize);
        let nh = nkv * hpk;
        let pool = crate::pool::Pool::new(3);
        for (n, window) in [(700usize, None), (1300, Some(512usize)), (600, Some(4000))] {
            let mut c = LayerKvCache::new(nkv, hd);
            c.mode = KvMode::F32;
            for p in 0..n {
                let k: Vec<f32> = (0..nkv * hd)
                    .map(|i| ((i * 31 + p * 17 + 3) % 97) as f32 / 48.5 - 1.0)
                    .collect();
                let v: Vec<f32> = (0..nkv * hd)
                    .map(|i| ((i * 13 + p * 29 + 7) % 89) as f32 / 89.0 - 0.5)
                    .collect();
                c.append(&k, &v, &[]);
            }
            let q: Vec<f32> = (0..nh * hd).map(|i| ((i * 11 + 5) % 83) as f32 / 41.5 - 1.0).collect();
            let scale = 1.0 / (hd as f32).sqrt();
            let (o1, i1) = attend_all_heads(&q, &c, nh, hpk, hd, scale, window, 0.0);
            let (o2, i2) =
                attend_all_heads_pool(&q, &c, nh, hpk, hd, scale, window, 0.0, Some(&pool));
            for (i, (a, b)) in o1.iter().zip(&o2).enumerate() {
                assert!((a - b).abs() <= 1e-5, "n{n} {window:?} out[{i}]: {a} vs {b}");
            }
            assert_eq!(i1.len(), i2.len());
            for (i, (a, b)) in i1.iter().zip(&i2).enumerate() {
                assert!((a - b).abs() <= 1e-5 * (1.0 + a.abs()), "n{n} {window:?} imp[{i}]: {a} vs {b}");
            }
        }
    }
}
