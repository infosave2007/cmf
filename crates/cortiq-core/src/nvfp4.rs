//! `nvfp4` (dtype 22): NVIDIA NVFP4 — E2M1 elements with one unsigned E4M3
//! scale per 16 consecutive elements of a row and one f32 scale for the whole
//! tensor.
//!
//! Payload of a `[rows, cols]` tensor (`cols % 16 == 0`):
//!
//! ```text
//! [codes : rows · cols/2 bytes]   byte j of row r = elements 2j (low nibble), 2j+1 (high)
//! [scales: rows · cols/16 bytes]  byte g of row r = UE4M3 scale of elements 16g..16g+16
//! [global: 4 bytes]               f32, little-endian
//! ```
//!
//! Element value = `E2M1(code) · UE4M3(scale) · global`.
//!
//! The UE4M3 decode is ggml's (`ggml_ue4m3_to_fp32`): bit 7 is ignored,
//! exponent bits 6..3, mantissa bits 2..0, bias 7, a zero exponent is the
//! subnormal `m · 2^-9`, and `0x7F` (E4M3's NaN) reads as zero. That is the
//! contract the NVFP4 checkpoints this codec carries were produced and served
//! under, so a re-pack from ggml's `block_nvfp4` keeps every value.
//!
//! The code plane is the `mxfp4` one (`crate::mxfp4`), so the E2M1 tables
//! are shared; only the scale plane (16-element groups, E4M3) and the
//! per-tensor factor differ.

pub use crate::mxfp4::{E2M1_LUT, E2M1_X2_I8};

/// Elements per UE4M3 scale.
pub const GROUP: usize = 16;
/// Code bytes per 16-element group.
pub const GROUP_BYTES: usize = GROUP / 2;
/// Elements of one ggml `block_nvfp4` (four 16-element sub-blocks).
pub const GGML_BLOCK: usize = 64;
/// Bytes of one ggml `block_nvfp4`: four UE4M3 scales, then 32 code bytes.
pub const GGML_BLOCK_BYTES: usize = 4 + GGML_BLOCK / 2;

const fn ue4m3_table(half: bool) -> [f32; 256] {
    let mut t = [0f32; 256];
    let mut x = 0usize;
    while x < 256 {
        let b = x & 0x7F;
        if b != 0 && b != 0x7F {
            let e = (b >> 3) & 0xF;
            let m = (b & 7) as u32;
            // value = m·2^-9 (e = 0) or (8 + m)·2^(e−10): an exact f32 built
            // from its integer significand and a power of two.
            let (sig, exp) = if e == 0 { (m, -9i32) } else { (8 + m, e as i32 - 10) };
            let mut v = sig as f32;
            let mut k = exp + if half { -1 } else { 0 };
            while k < 0 {
                v *= 0.5;
                k += 1;
            }
            while k > 0 {
                v *= 2.0;
                k -= 1;
            }
            t[x] = v;
        }
        x += 1;
    }
    t
}

/// UE4M3 byte → f32 (exact; see the module docs for the bit contract).
pub static UE4M3: [f32; 256] = ue4m3_table(false);
/// UE4M3 byte → f32 / 2: the scale of the doubled int8 weights
/// [`E2M1_X2_I8`] (exact: every entry is a dyadic rational far from f32's
/// subnormal range).
pub static UE4M3_HALF: [f32; 256] = ue4m3_table(true);

/// Byte offset of the scale plane (behind every row's codes).
#[inline]
pub fn scale_offset(rows: usize, cols: usize) -> usize {
    rows * cols / 2
}

/// Byte offset of the f32 global scale.
#[inline]
pub fn global_offset(rows: usize, cols: usize) -> usize {
    rows * cols / 2 + rows * cols / GROUP
}

/// Payload length of a `[rows, cols]` tensor (None for a shape the format
/// does not allow: cols not a positive multiple of 16, or overflow).
pub fn nbytes(rows: usize, cols: usize) -> Option<usize> {
    if cols == 0 || !cols.is_multiple_of(GROUP) {
        return None;
    }
    let n = rows.checked_mul(cols)?;
    (n / 2).checked_add(n / GROUP)?.checked_add(4)
}

/// The f32 global scale of a payload.
#[inline]
pub fn global(bytes: &[u8], rows: usize, cols: usize) -> f32 {
    let o = global_offset(rows, cols);
    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

/// Split a payload into its (codes, scales, global) parts.
#[inline]
pub fn planes(bytes: &[u8], rows: usize, cols: usize) -> (&[u8], &[u8], f32) {
    let off = scale_offset(rows, cols);
    let n = rows * cols / GROUP;
    (&bytes[..off], &bytes[off..off + n], global(bytes, rows, cols))
}

/// Dequantize a full tensor into f32: `(E2M1 · UE4M3) · global`. The first
/// product is exact (a ≤2-bit by a ≤4-bit significand); only the global
/// factor rounds.
pub fn dequant(bytes: &[u8], rows: usize, cols: usize, dst: &mut [f32]) {
    debug_assert_eq!(cols % GROUP, 0);
    debug_assert!(dst.len() >= rows * cols);
    let (codes, scales, g) = planes(bytes, rows, cols);
    let gpr = cols / GROUP;
    for r in 0..rows {
        for k in 0..gpr {
            let s = UE4M3[scales[r * gpr + k] as usize];
            let src = &codes[(r * gpr + k) * GROUP_BYTES..(r * gpr + k + 1) * GROUP_BYTES];
            let out = &mut dst[r * cols + k * GROUP..r * cols + (k + 1) * GROUP];
            for (j, &b) in src.iter().enumerate() {
                out[2 * j] = (E2M1_LUT[(b & 0x0F) as usize] * s) * g;
                out[2 * j + 1] = (E2M1_LUT[(b >> 4) as usize] * s) * g;
            }
        }
    }
}

/// `round_ties_even` for `0 <= x < 2^22` as two additions, so that the encoder's inner loop stays free of calls
/// (baseline x86-64 has no rounding instruction) and vectorizes on every target.
#[inline(always)]
fn round_small(x: f32) -> f32 {
    const M: f32 = 12_582_912.0; // 1.5 * 2^23
    (x + M) - M
}

/// The nearest E2M1 magnitude (0, 0.5, 1, 1.5, 2, 3, 4, 6; ties to the even code) of `a >= 0`, saturating at 6.
#[inline(always)]
fn nearest_e2m1(a: f32) -> f32 {
    let a = a.min(6.0);
    let lo = round_small(a * 2.0) * 0.5;
    let mid = round_small(a);
    let hi = round_small(a * 0.5) * 2.0;
    if a < 2.0 {
        lo
    } else if a < 4.0 {
        mid
    } else {
        hi
    }
}

/// E2M1 code (bits 2..0) of a value [`nearest_e2m1`] returned.
#[inline(always)]
fn e2m1_index(m: f32) -> u8 {
    // twice the magnitude: 0 1 2 3 4 6 8 12
    const IDX: [u8; 13] = [0, 1, 2, 3, 4, 0, 5, 0, 6, 0, 0, 0, 7];
    IDX[(m * 2.0) as usize]
}

/// Largest finite UE4M3 scale (byte 0x7E).
pub const UE4M3_MAX: f32 = 448.0;

/// The tensor factor [`quantize`] uses for a matrix whose largest magnitude is `amax`: the largest element takes
/// the code 6 under the largest scale. 1.0 for an all-zero matrix.
pub fn global_for(amax: f32) -> f32 {
    let g = amax / (6.0 * UE4M3_MAX);
    if g > 0.0 { g } else { 1.0 }
}

/// Encode one 16-element group under the tensor factor whose inverse is `inv_global`: the UE4M3 scale with the
/// least squared error among those from half to four times `amax / 6` (three octaves, 24 codes; the smallest one
/// on a tie), then the nearest E2M1 codes. Zero encodes as code 0, never as -0.
pub fn encode_group(group: &[f32; GROUP], inv_global: f32) -> ([u8; GROUP_BYTES], u8) {
    let mut codes = [0u8; GROUP_BYTES];
    let mut a = [0f32; GROUP];
    let mut amax = 0f32;
    for (d, &v) in a.iter_mut().zip(group) {
        *d = v.abs() * inv_global;
        amax = amax.max(*d);
    }
    if amax == 0.0 {
        return (codes, 0);
    }
    let t = amax / 6.0;
    // the codes are monotonic: 0x01..=0x7E
    let first = (1u8..0x7E).find(|&c| UE4M3[c as usize] >= 0.5 * t).unwrap_or(0x7E);
    let (mut best, mut best_err) = (first, f32::INFINITY);
    for c in first..=0x7E {
        let s = UE4M3[c as usize];
        if c > first && s > 4.0 * t {
            break;
        }
        let inv = 1.0 / s;
        let mut e = [0f32; GROUP];
        for (e, &x) in e.iter_mut().zip(&a) {
            let d = x - nearest_e2m1(x * inv) * s;
            *e = d * d;
        }
        let err: f32 = e.iter().sum();
        if err < best_err {
            (best, best_err) = (c, err);
        }
    }
    let inv = 1.0 / UE4M3[best as usize];
    for (j, (&x, &v)) in a.iter().zip(group).enumerate() {
        let m = e2m1_index(nearest_e2m1(x * inv));
        let code = if m != 0 && v < 0.0 { m | 8 } else { m };
        codes[j / 2] |= if j % 2 == 0 { code } else { code << 4 };
    }
    (codes, best)
}

/// Quantize a row-major `[rows, cols]` f32 matrix into the `nvfp4` payload: the tensor factor of [`global_for`]
/// and [`encode_group`] for every 16 elements of a row. `cols % 16 == 0`; a value that is not finite is refused.
pub fn quantize(vals: &[f32], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    quantize_threads(vals, rows, cols, 1)
}

/// [`quantize`] spread over up to `threads` threads, a share of the groups each: the bytes are the same, no group
/// reads another. A small matrix takes fewer threads.
pub fn quantize_threads(vals: &[f32], rows: usize, cols: usize, threads: usize) -> Result<Vec<u8>, String> {
    let n = nbytes(rows, cols).ok_or_else(|| format!("nvfp4: [{rows}, {cols}] is not a shape of the format"))?;
    if vals.len() != rows * cols {
        return Err(format!("nvfp4: {} values for [{rows}, {cols}]", vals.len()));
    }
    let mut amax = 0f32;
    for &v in vals {
        if !v.is_finite() {
            return Err("nvfp4: a weight is not finite".into());
        }
        amax = amax.max(v.abs());
    }
    let g = global_for(amax);
    let inv = 1.0 / g;
    if !inv.is_finite() {
        return Err(format!("nvfp4: weights up to {amax:e} are below the format's range"));
    }
    let mut out = vec![0u8; n];
    let (codes, rest) = out.split_at_mut(scale_offset(rows, cols));
    let (scales, tail) = rest.split_at_mut(rows * cols / GROUP);
    let encode = |vals: &[f32], codes: &mut [u8], scales: &mut [u8]| {
        for ((v, c), s) in vals.as_chunks::<GROUP>().0.iter().zip(codes.chunks_exact_mut(GROUP_BYTES)).zip(scales) {
            let (cb, sb) = encode_group(v, inv);
            c.copy_from_slice(&cb);
            *s = sb;
        }
    };
    let encode = &encode;
    const GROUPS_PER_THREAD: usize = 1024;
    let per = scales.len().div_ceil(threads.max(1)).max(GROUPS_PER_THREAD);
    if per >= scales.len() {
        encode(vals, codes, scales);
    } else {
        std::thread::scope(|sc| {
            for ((v, c), s) in vals.chunks(per * GROUP).zip(codes.chunks_mut(per * GROUP_BYTES)).zip(scales.chunks_mut(per)) {
                sc.spawn(move || encode(v, c, s));
            }
        });
    }
    tail.copy_from_slice(&g.to_le_bytes());
    Ok(out)
}

/// Lossless re-pack of a row-major ggml `block_nvfp4` matrix (`rows` rows of
/// `cols / 64` blocks, each `{u8 d[4]; u8 qs[32]}`; sub-block `s` keeps its
/// element `j` in the low nibble of `qs[8s + j]` and element `j + 8` in the
/// high one) and its per-tensor f32 scale into the `nvfp4` payload. Only bits
/// move: codes and scale bytes are copied unchanged.
pub fn repack_ggml(blocks: &[u8], rows: usize, cols: usize, global: f32) -> Result<Vec<u8>, String> {
    if cols == 0 || !cols.is_multiple_of(GGML_BLOCK) {
        return Err(format!("nvfp4: cols {cols} not a positive multiple of {GGML_BLOCK}"));
    }
    let bpr = cols / GGML_BLOCK;
    if blocks.len() != rows * bpr * GGML_BLOCK_BYTES {
        return Err(format!(
            "nvfp4: {} bytes of ggml blocks do not fit [{rows}, {cols}] (want {})",
            blocks.len(),
            rows * bpr * GGML_BLOCK_BYTES
        ));
    }
    if !global.is_finite() {
        return Err(format!("nvfp4: global scale {global} is not finite"));
    }
    let n = rows * cols;
    let mut out = vec![0u8; n / 2 + n / GROUP + 4];
    let (codes, rest) = out.split_at_mut(n / 2);
    let (scales, tail) = rest.split_at_mut(n / GROUP);
    for r in 0..rows {
        for b in 0..bpr {
            let blk = &blocks[(r * bpr + b) * GGML_BLOCK_BYTES..(r * bpr + b + 1) * GGML_BLOCK_BYTES];
            let (d, qs) = blk.split_at(4);
            for s in 0..4 {
                let gi = r * (cols / GROUP) + b * 4 + s;
                scales[gi] = d[s];
                // elements 16s + j, j in 0..16, of this block
                let mut v = [0u8; GROUP];
                for j in 0..8 {
                    let q = qs[8 * s + j];
                    v[j] = q & 0x0F;
                    v[j + 8] = q >> 4;
                }
                let dst = &mut codes[gi * GROUP_BYTES..(gi + 1) * GROUP_BYTES];
                for k in 0..GROUP_BYTES {
                    dst[k] = v[2 * k] | (v[2 * k + 1] << 4);
                }
            }
        }
    }
    tail.copy_from_slice(&global.to_le_bytes());
    Ok(out)
}

/// The value ggml's reference dequantizer gives element `i` of a row of
/// `block_nvfp4` blocks, times the tensor scale: `kvalues_fp4[code] ·
/// (UE4M3/2) · global` — the contract [`repack_ggml`] preserves.
pub fn ggml_element(blocks_row: &[u8], i: usize, global: f32) -> f32 {
    let blk = &blocks_row[(i / GGML_BLOCK) * GGML_BLOCK_BYTES..];
    let within = i % GGML_BLOCK;
    let (s, j) = (within / GROUP, within % GROUP);
    let q = blk[4 + 8 * s + (j % 8)];
    let code = if j < 8 { q & 0x0F } else { q >> 4 };
    (E2M1_X2_I8[code as usize] as f32 * UE4M3_HALF[blk[s] as usize]) * global
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ue4m3_matches_ggml_formula() {
        for x in 0..256usize {
            let b = x & 0x7F;
            let want = if b == 0 || b == 0x7F {
                0.0
            } else {
                let e = ((b >> 3) & 0xF) as i32;
                let m = (b & 7) as f32;
                if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
            };
            assert_eq!(UE4M3[x], want, "byte {x:#x}");
            assert_eq!(UE4M3_HALF[x], want * 0.5, "byte {x:#x}");
        }
    }

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                let mut s = 0f32;
                for _ in 0..4 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    s += (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                }
                s * 0.02
            })
            .collect()
    }

    #[test]
    fn rounding_takes_the_nearest_level_and_the_even_code_on_a_tie() {
        let grid: Vec<f32> = E2M1_LUT[..8].to_vec();
        for i in 0..=8000 {
            let a = i as f32 * 0.001;
            let got = nearest_e2m1(a);
            let best = grid.iter().map(|g| (g - a).abs()).fold(f32::INFINITY, f32::min);
            assert!(((got - a).abs() - best).abs() < 1e-6, "{a}: {got}");
            assert_eq!(E2M1_LUT[e2m1_index(got) as usize], got);
        }
        for (a, want) in [(0.25, 0.0), (0.75, 1.0), (1.25, 1.0), (1.75, 2.0), (2.5, 2.0), (3.5, 4.0), (5.0, 4.0), (9.0, 6.0)] {
            assert_eq!(nearest_e2m1(a), want, "{a}");
        }
    }

    #[test]
    fn quantize_finds_the_best_scale_of_every_group() {
        let (rows, cols) = (3usize, 64usize);
        let vals = noise(rows * cols, 0x1234_5678_9abc);
        let p = quantize(&vals, rows, cols).unwrap();
        assert_eq!(p.len(), nbytes(rows, cols).unwrap());
        let (codes, scales, g) = planes(&p, rows, cols);
        let amax = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert_eq!(g, global_for(amax));
        let mut d = vec![0f32; rows * cols];
        dequant(&p, rows, cols, &mut d);
        for k in 0..rows * cols / GROUP {
            let v = &vals[k * GROUP..(k + 1) * GROUP];
            let err: f64 = v.iter().zip(&d[k * GROUP..]).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            // every scale byte, not only the searched range
            let mut best = f64::INFINITY;
            for &s in &UE4M3[1..0x7F] {
                let e: f64 = v
                    .iter()
                    .map(|&x| ((x.abs() - nearest_e2m1(x.abs() / g / s) * s * g) as f64).powi(2))
                    .sum();
                best = best.min(e);
            }
            assert!(err <= best * 1.0001 + 1e-18, "group {k}: {err:e} against {best:e}");
            assert!(scales[k] > 0 && scales[k] < 0x7F);
            assert!(codes[k * GROUP_BYTES..(k + 1) * GROUP_BYTES].iter().all(|b| b & 0x0F != 8 && b >> 4 != 8));
        }
        let (num, den) = vals.iter().zip(&d).fold((0f64, 0f64), |(n, q), (a, b)| (n + ((a - b) as f64).powi(2), q + (*a as f64).powi(2)));
        assert!((num / den).sqrt() < 0.1, "relative error {}", (num / den).sqrt());
    }

    #[test]
    fn quantize_writes_the_same_bytes_with_any_number_of_threads() {
        // 5 x 1 024 groups + 6: the last share is short
        let (rows, cols) = (2, 41 * 1000 / GROUP * GROUP + GROUP);
        let vals = noise(rows * cols, 11);
        let one = quantize(&vals, rows, cols).unwrap();
        for threads in [0, 2, 3, 7, 64] {
            assert!(quantize_threads(&vals, rows, cols, threads).unwrap() == one, "{threads} threads");
        }
    }

    #[test]
    fn quantize_keeps_values_that_are_on_the_grid_and_refuses_the_rest() {
        // one group a scale: 6 is present, so the scale is the exact one
        let mut v = vec![0f32; 32];
        for (i, x) in v.iter_mut().enumerate().take(16) {
            *x = E2M1_LUT[i] * 448.0;
        }
        for (i, x) in v[16..].iter_mut().enumerate() {
            *x = E2M1_LUT[(i + 5) % 16] * 0.75;
        }
        let p = quantize(&v, 1, 32).unwrap();
        let mut d = vec![0f32; 32];
        dequant(&p, 1, 32, &mut d);
        for (a, b) in v.iter().zip(&d) {
            assert_eq!(a, b);
        }
        let z = quantize(&[0f32; 16], 1, 16).unwrap();
        assert_eq!(global(&z, 1, 16), 1.0);
        assert!(z[..9].iter().all(|&b| b == 0));
        assert!(quantize(&[0f32; 24], 1, 24).is_err());
        let mut bad = [0f32; 16];
        bad[3] = f32::NAN;
        assert!(quantize(&bad, 1, 16).is_err());
    }

    #[test]
    fn repack_keeps_every_ggml_value() {
        let (rows, cols) = (3usize, 128usize);
        let bpr = cols / GGML_BLOCK;
        let mut blocks = vec![0u8; rows * bpr * GGML_BLOCK_BYTES];
        for (i, b) in blocks.iter_mut().enumerate() {
            *b = (i.wrapping_mul(2654435761) >> 9) as u8;
        }
        // keep scale bytes away from 0x7F / bit 7 noise, as real files do
        for r in 0..rows * bpr {
            for s in 0..4 {
                blocks[r * GGML_BLOCK_BYTES + s] &= 0x76;
            }
        }
        let g = 3.0e-4f32;
        let p = repack_ggml(&blocks, rows, cols, g).unwrap();
        assert_eq!(p.len(), nbytes(rows, cols).unwrap());
        let mut d = vec![0f32; rows * cols];
        dequant(&p, rows, cols, &mut d);
        for r in 0..rows {
            let row = &blocks[r * bpr * GGML_BLOCK_BYTES..(r + 1) * bpr * GGML_BLOCK_BYTES];
            for i in 0..cols {
                assert_eq!(d[r * cols + i], ggml_element(row, i, g), "row {r} elem {i}");
            }
        }
    }
}
