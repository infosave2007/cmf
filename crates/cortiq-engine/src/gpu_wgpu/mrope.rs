//! Single-token counterpart of the batch graph's absolute MRoPE angles.
//! MiniCPM-o's live video canvas can keep text behind the physical cursor
//! indefinitely. The token graph needs the current row, not the whole table.

use std::cell::Cell;
use std::marker::PhantomData;
use std::rc::Rc;

const SECTIONS: [usize; 3] = [11, 11, 10];
const PAIRS: usize = 32;

#[derive(Clone, Copy)]
pub(super) struct Row {
    position: usize,
    coords: [i64; 3],
}

thread_local! {
    static ROW: Cell<Option<Row>> = const { Cell::new(None) };
}

/// The graph and its device selection execute on this thread. A declined
/// graph must disarm the row too, before a different session can run.
#[must_use]
pub(crate) struct Guard(PhantomData<Rc<()>>);

impl Drop for Guard {
    fn drop(&mut self) {
        ROW.with(|slot| slot.set(None));
    }
}

pub(crate) fn token_mrope(
    prompt: &[[i64; 3]],
    sections: [usize; 3],
    position: usize,
) -> Option<Guard> {
    let coords = *prompt.get(position)?;
    ROW.with(|slot| {
        if sections != SECTIONS || slot.get().is_some() {
            return None;
        }
        slot.set(Some(Row { position, coords }));
        Some(Guard(PhantomData))
    })
}

pub(super) fn current() -> Option<Row> {
    ROW.with(Cell::get)
}

impl Row {
    pub(super) fn angles(
        self,
        position: usize,
        steps: usize,
        rd: usize,
        invf: &[f32],
    ) -> Option<[f32; PAIRS]> {
        if steps != 1 || position != self.position || rd != 2 * PAIRS || invf.len() < PAIRS {
            return None;
        }
        Some(std::array::from_fn(|i| {
            self.coords[crate::sensenova::mrope_axis(i, SECTIONS)] as f32 * invf[i]
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_mrope_uses_image_axes_then_shifted_text_and_clears() {
        let mut prompt = vec![[0; 3]; 73];
        prompt[71] = [9, 16, 13];
        prompt[72] = [17; 3];
        let invf: Vec<_> = (1..=PAIRS).map(|j| 1. / j as f32).collect();
        for p in [71, 72] {
            assert!(current().is_none());
            let _guard = token_mrope(&prompt, SECTIONS, p).unwrap();
            let angles = current().unwrap().angles(p, 1, 64, &invf).unwrap();
            for (i, &f) in invf.iter().enumerate() {
                assert_eq!(angles[i], prompt[p][i % 3] as f32 * f);
            }
        }
        assert!(current().is_none());
    }

    #[test]
    fn live_mrope_declines_stale_nested_and_multi_step_rows() {
        let prompt = [[0; 3], [1; 3]];
        assert!(token_mrope(&prompt, SECTIONS, 2).is_none());
        assert!(token_mrope(&prompt, [10, 11, 11], 1).is_none());
        let _guard = token_mrope(&prompt, SECTIONS, 1).unwrap();
        assert!(token_mrope(&prompt, SECTIONS, 0).is_none());
        let row = current().unwrap();
        assert!(row.angles(0, 1, 64, &[1.; PAIRS]).is_none());
        assert!(row.angles(1, 2, 64, &[1.; PAIRS]).is_none());
        assert!(row.angles(1, 1, 32, &[1.; PAIRS]).is_none());
        assert!(row.angles(1, 1, 64, &[1.; PAIRS - 1]).is_none());
        assert_eq!(row.angles(1, 1, 64, &[1.; PAIRS]), Some([1.; PAIRS]));
    }

    #[test]
    fn wgpu_live_mrope_rotates_qk_but_not_gate_or_partial_tail() {
        let _gpu_env = crate::gpu::test_gpu_env("wgpu");
        if super::super::ctx().is_none() {
            eprintln!("no wgpu adapter — skipping live MRoPE parity test");
            return;
        }
        let (nh, nkv, hd, rd) = (16, 2, 256, 64);
        let prompt = [[0; 3], [1; 3], [2, 9, 7], [10; 3]];
        let invf: Vec<_> = (1..=PAIRS).map(|j| 1. / j as f32).collect();
        let mut raw = vec![1.; 2 * nh * hd];
        for head in raw.chunks_exact_mut(2 * hd) {
            head[hd..].fill(3.);
        }
        let mut q = vec![0.; nh * hd];
        let mut k = vec![0.; nkv * hd];
        let mut gate = vec![0.; nh * hd];
        for p in [2, 3] {
            let _guard = token_mrope(&prompt, SECTIONS, p).unwrap();
            let angles = current().unwrap().angles(p, 1, rd, &invf).unwrap();
            // RMS(+1) and RMS(-1) are both 1. The same shader performs
            // Q/K norm, gate splitting and the partial half-split rotation.
            assert!(super::super::attn_rope_qkn_gpu(
                &raw,
                &vec![-1.; nkv * hd],
                &vec![1.; hd],
                &vec![1.; hd],
                &angles,
                nh,
                nkv,
                hd,
                rd,
                1,
                1 | 2 | 4,
                1e-6,
                &mut q,
                &mut k,
                &mut gate,
            ));
            assert!(gate.iter().all(|&v| v == 3.));
            for (rows, sign) in [(&q, 1.), (&k, -1.)] {
                for head in rows.chunks_exact(hd) {
                    for (i, &f) in invf.iter().enumerate() {
                        let (s, c) = (prompt[p][i % 3] as f32 * f).sin_cos();
                        assert!((head[i] - sign * (c - s)).abs() < 1e-4);
                        assert!((head[i + PAIRS] - sign * (s + c)).abs() < 1e-4);
                    }
                    assert!(head[rd..].iter().all(|&v| (v - sign).abs() < 1e-4));
                }
            }
        }
    }
}
