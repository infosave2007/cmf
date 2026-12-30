//! Interleaved MRoPE for prompt chunks on the CUDA hybrid graph. Only the
//! rotary table changes: KV writes, causal masks and GDN still use token
//! indices. The prompt builder shifts the text tail to plain decode indices.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;

struct Chunk {
    base: usize,
    rows: Vec<[i64; 3]>,
    sections: [usize; 3],
}

thread_local! {
    static CHUNK: RefCell<Option<Chunk>> = const { RefCell::new(None) };
}

/// CUDA card spans and the smaller pieces of a batch all run on this thread.
/// The guard must be dropped on this thread too, including on a graph decline.
#[must_use]
pub(crate) struct Guard(PhantomData<Rc<()>>);

impl Drop for Guard {
    fn drop(&mut self) {
        CHUNK.with(|slot| slot.replace(None));
    }
}

/// Keep only this batch's slice of the canonical prompt, indexed from its
/// absolute first row. Decline a malformed call before touching device state.
pub(crate) fn batch_mrope(
    prompt: &[[i64; 3]],
    sections: [usize; 3],
    positions: &[usize],
) -> Option<Guard> {
    let base = *positions.first()?;
    let end = base.checked_add(positions.len())?;
    let rows = prompt.get(base..end)?;
    if !positions.iter().copied().eq(base..end) {
        return None;
    }
    CHUNK.with(|slot| {
        let mut chunk = slot.borrow_mut();
        if chunk.is_some() {
            return None;
        }
        *chunk = Some(Chunk {
            base,
            rows: rows.to_vec(),
            sections,
        });
        Some(Guard(PhantomData))
    })
}

pub(super) fn armed() -> bool {
    CHUNK.with(|slot| slot.borrow().is_some())
}

pub(super) fn covers(positions: &[usize], rd: usize) -> bool {
    CHUNK.with(|slot| {
        slot.borrow().as_ref().is_some_and(|chunk| {
            let pairs = chunk
                .sections
                .iter()
                .copied()
                .try_fold(0usize, usize::checked_add);
            rd > 0
                && rd % 2 == 0
                && pairs == Some(rd / 2)
                && positions
                    .iter()
                    .copied()
                    .eq(chunk.base..chunk.base + chunk.rows.len())
        })
    })
}

/// The same [row][frequency][sin,cos] layout as a text chunk. Each small
/// launch (or a suffix moved to the big path) uses its own absolute indices.
pub(super) fn turns(invf: &[f32], positions: impl Iterator<Item = usize>) -> Option<Vec<f32>> {
    CHUNK.with(|slot| {
        let chunk = slot.borrow();
        let chunk = chunk.as_ref()?;
        let mut tab = Vec::with_capacity(positions.size_hint().0 * invf.len() * 2);
        for p in positions {
            let at = chunk.rows[p - chunk.base];
            for (j, &f) in invf.iter().enumerate() {
                let axis = crate::sensenova::mrope_axis(j, chunk.sections);
                let (s, c) = (at[axis] as f32 * f).sin_cos();
                tab.extend([s, c]);
            }
        }
        Some(tab)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrope_matches_host_across_pieces_and_clears_before_decode() {
        let prompt = [[0; 3], [1; 3], [2, 6, 4], [2, 5, 3], [4; 3]];
        let inv: Vec<_> = (1..=32).map(|i| 1.0 / i as f32).collect();
        let positions = [2, 3, 4];
        let guard = batch_mrope(&prompt, [11, 11, 10], &positions).unwrap();
        assert!(covers(&positions, 64));
        assert!(!covers(&positions, 128));
        assert!(!covers(&[3, 4], 64));
        let all = turns(&inv, 2..5).unwrap();
        assert_eq!(turns(&inv, 3..5).unwrap(), &all[64..]);
        for (row, coords) in prompt[2..].iter().enumerate() {
            for (j, &f) in inv.iter().enumerate() {
                let (s, c) = (coords[j % 3] as f32 * f).sin_cos();
                let offset = row * 64 + j * 2;
                assert_eq!(all[offset..offset + 2], [s, c]);
            }
        }
        drop(guard);
        assert!(turns(&inv, 5..6).is_none());
    }

    #[test]
    fn mrope_declines_incomplete_noncontiguous_or_nested_chunks() {
        let prompt = [[0; 3]; 4];
        let sections = [11, 11, 10];
        assert!(batch_mrope(&prompt, sections, &[]).is_none());
        assert!(batch_mrope(&prompt, sections, &[3, 4]).is_none());
        assert!(batch_mrope(&prompt, sections, &[0, 2]).is_none());
        assert!(!armed());
        let _guard = batch_mrope(&prompt, sections, &[2, 3]).unwrap();
        assert!(batch_mrope(&prompt, sections, &[0]).is_none());
        assert!(covers(&[2, 3], 64));
    }
}
