//! Plain encoders of the tiled codecs for synthetic weights (as in `nemochonk_fixture.rs`).
#![allow(dead_code)]

pub fn encode_q4tp_synth(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    use cortiq_core::quant::{f32_to_f16, q4tp_ladder, q4tp_put_code, q4tp_sections, GROUP_SIZE, Q4TP_NIB};
    assert_eq!(cols % GROUP_SIZE, 0);
    let gpr = cols / GROUP_SIZE;
    let (params_off, codes_off, stride) = q4tp_sections(rows, cols);
    let mut out = vec![0u8; codes_off + rows * stride];
    for r in 0..rows {
        let mut g_scales = vec![0.0f32; gpr];
        let (mut lo_l, mut hi_l) = (f32::INFINITY, f32::NEG_INFINITY);
        for (g, gs) in g_scales.iter_mut().enumerate() {
            let base = r * cols + g * GROUP_SIZE;
            let amax = vals[base..base + GROUP_SIZE].iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let s = (amax / 7.0).max(1e-6);
            *gs = s;
            let lv = s.log2();
            lo_l = lo_l.min(lv);
            hi_l = hi_l.max(lv);
        }
        let step = ((hi_l - lo_l) / 31.0).max(1e-4);
        let lo_h = f32_to_f16(lo_l);
        let st_h = f32_to_f16(step);
        out[params_off + r * 4..params_off + r * 4 + 2].copy_from_slice(&lo_h.to_le_bytes());
        out[params_off + r * 4 + 2..params_off + r * 4 + 4].copy_from_slice(&st_h.to_le_bytes());
        let tab = q4tp_ladder(&out[params_off..params_off + rows * 4], r);
        for (g, &gs) in g_scales.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f32::INFINITY;
            for (c, &ts) in tab.iter().enumerate() {
                let d = (ts - gs).abs();
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            let s = tab[best_c].max(1e-12);
            q4tp_put_code(&mut out[codes_off + r * stride..codes_off + (r + 1) * stride], g, best_c);
            let base = r * cols + g * GROUP_SIZE;
            let tile = &mut out[(r * gpr + g) * Q4TP_NIB..(r * gpr + g + 1) * Q4TP_NIB];
            for k in 0..16 {
                let q0 = ((vals[base + k * 2] / s).round() + 8.0).clamp(0.0, 15.0) as u8;
                let q1 = ((vals[base + k * 2 + 1] / s).round() + 8.0).clamp(0.0, 15.0) as u8;
                tile[k] = q0 | (q1 << 4);
            }
        }
    }
    out
}

/// q2tp: the row's ladder as for q4tp, rung 0 an exact zero, weights `(code - 1.5) * scale`.
pub fn encode_q2tp_synth(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    use cortiq_core::quant::{f32_to_f16, q2tp_ladder, q2tp_sections, q4tp_put_code, GROUP_SIZE, Q2TP_CHUNK};
    assert_eq!(cols % GROUP_SIZE, 0);
    let gpr = cols / GROUP_SIZE;
    let (params_off, codes_off, stride) = q2tp_sections(rows, cols);
    let mut out = vec![0u8; codes_off + rows * stride];
    for (r, row) in vals.chunks_exact(cols).enumerate() {
        // the grid's outer level is 1.5 scales, the RMS of a group about one
        let scales: Vec<f32> =
            row.chunks_exact(GROUP_SIZE).map(|g| (g.iter().map(|v| v * v).sum::<f32>() / GROUP_SIZE as f32).sqrt().max(1e-6)).collect();
        let (lo, hi) = scales.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), s| (l.min(s.log2()), h.max(s.log2())));
        let at = params_off + r * 4;
        out[at..at + 2].copy_from_slice(&f32_to_f16(lo).to_le_bytes());
        out[at + 2..at + 4].copy_from_slice(&f32_to_f16(((hi - lo) / 30.0).max(1e-4)).to_le_bytes());
        let tab = q2tp_ladder(&out[params_off..params_off + rows * 4], r);
        for (g, (group, &want)) in row.chunks_exact(GROUP_SIZE).zip(&scales).enumerate() {
            let c = (1..32).min_by(|&a, &b| (tab[a] - want).abs().total_cmp(&(tab[b] - want).abs())).unwrap();
            q4tp_put_code(&mut out[codes_off + r * stride..codes_off + (r + 1) * stride], g, c);
            let chunk = &mut out[(r * gpr + g) * Q2TP_CHUNK..(r * gpr + g + 1) * Q2TP_CHUNK];
            for (byte, four) in chunk.iter_mut().zip(group.chunks_exact(4)) {
                *byte = four.iter().enumerate().fold(0, |b, (j, v)| b | ((v / tab[c] + 1.5).round().clamp(0.0, 3.0) as u8) << (2 * j));
            }
        }
    }
    out
}
