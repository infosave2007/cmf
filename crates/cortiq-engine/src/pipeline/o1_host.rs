//! The fixed memory of a turbo file on the CPU (`o1_host` in the header).
//!
//! A server without a card has its RAM to bound, so the CPU's way differs from a card's: every
//! layer holds a fixed set of rows from the first one on (`kept_rows`), in a prompt and in the
//! answer alike, and nothing is archived. This file decides when a conversation goes that way
//! and which rows all its layers share. The kept rows are the whole memory of a conversation, so
//! the next turn continues them and reads its own text only.

use super::{AttnKind, Pipeline};
use crate::dory::{self, FlatRows};
use crate::kept_rows::{self, Geometry, KeptRows};

/// A fact is found by what leads to it ("the access code is"), and each of its rows by its
/// neighbours: a row is as good as the best of the `LEAD` rows after it and the two before.
const LEAD: usize = 16;

/// Landmarks a key's residual is taken against when the waiting rows are ranked.
const LANDMARKS: usize = 32;

pub(crate) struct O1Host {
    geo: Geometry,
    /// The fit that ranks rows for the shared slots (`o1.host.weights`).
    weights: Vec<f32>,
    /// The shared rows' scores by slot.
    kept: Vec<f32>,
}

impl O1Host {
    /// `header` is the file's `o1_host`; `CMF_O1_HOST=window,sinks,shared,own` sets another
    /// geometry, on a plain file too, and `CMF_O1_HOST=0` reads with the whole K/V.
    pub(crate) fn new(header: Option<&serde_json::Value>, weights: Vec<f32>) -> Option<Self> {
        let n: Vec<usize> = match std::env::var("CMF_O1_HOST") {
            Ok(v) => v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
            Err(_) => ["window", "sinks", "shared", "own"].iter().filter_map(|k| header?.get(k)?.as_u64().map(|v| v as usize)).collect(),
        };
        let &[window, sinks, shared, own] = &n[..] else { return None };
        (window >= kept_rows::MIN_WINDOW).then(|| Self { geo: Geometry { window, sinks, shared, own }, weights, kept: Vec::new() })
    }
}

impl Pipeline {
    /// Takes the fixed memory when every layer can hold its rows that way.
    pub(crate) fn set_o1_host(&mut self, h: Option<O1Host>) {
        let same = |li: usize| self.kv_cache.layers[li].num_kv_heads == self.kv_cache.layers[0].num_kv_heads && self.kv_cache.layers[li].head_dim == self.kv_cache.layers[0].head_dim;
        self.o1_host = h.filter(|_| {
            self.mtp.is_none()
                && self.dyn_router.is_none()
                && self.attn_softcap == 0.0
                && !self.weights.layers.is_empty()
                && self.kv_cache.layers.len() == self.num_layers
                && (0..self.num_layers).all(|li| {
                    same(li)
                        && self.layer_window(li).is_none()
                        && self.kv_cache.layers[li].sinks.is_none()
                        && self.kv_cache.layers[li].mode == crate::kv_cache::KvMode::F32
                        && self.layer_v_dim(li) == self.layer_geom(li).1
                        && matches!(&self.weights.layers[self.phys_layer(li)].attn, AttnKind::Full { output_gate: false, softplus_gate: None, .. })
                })
        });
    }

    /// Conversations here run in the fixed memory: the file has one and no card runs it.
    pub fn o1_on_host(&self) -> bool {
        self.o1_host.is_some() && !self.o1_graph_backend()
    }

    /// Rows per layer the fixed memory holds, for a report.
    pub fn o1_host_rows(&self) -> Option<usize> {
        self.o1_host.as_ref().filter(|_| self.o1_on_host()).map(|h| h.geo.window + h.geo.sinks + h.geo.shared + h.geo.own)
    }

    /// The fixed memory goes on for a request it covers and off for another.
    pub(super) fn o1_host_gate(&mut self, covers: bool) {
        if !self.o1_on_host() || covers == self.o1_active() {
            return;
        }
        self.clear_sequence_state();
        let cfg = self.o1_host.as_ref().filter(|_| covers).map(|h| crate::nystrom::O1Cfg {
            layers: crate::nystrom::O1Layers::All,
            m: LANDMARKS,
            w: h.geo.window,
            sink: h.geo.sinks,
            rect: crate::nystrom::O1Rect::Fm,
        });
        if let Err(e) = self.try_set_o1(cfg) {
            tracing::warn!("turbo file: the fixed memory is off: {e}");
            self.o1_host = None;
        }
    }

    /// This sequence runs in the fixed memory.
    pub(super) fn o1_host_active(&self) -> bool {
        self.o1_on_host() && self.o1_active()
    }

    /// A fresh conversation starts with empty rows.
    pub(super) fn o1_host_begin(&mut self) {
        let heads = self.num_heads;
        let Some(h) = &mut self.o1_host else { return };
        h.kept.clear();
        self.kv_cache.layers.iter_mut().for_each(|l| l.keep_rows(h.geo, heads));
    }

    /// Rows `from..` of a prompt in chunks, the rows after the last layer read by `each`.
    pub(super) fn o1_host_read(&mut self, ids: &[u32], from: usize, mut each: impl FnMut(&mut Self, usize, &[f32])) -> Result<(), String> {
        let mut pos = from;
        while pos < ids.len() && !self.cancel.load(std::sync::atomic::Ordering::Relaxed) {
            let end = (pos + kept_rows::PROMPT_ROWS).min(ids.len());
            let rows = self.prefill_batch(&ids[pos..end], pos);
            self.check_o1_progress_failure("prompt")?;
            each(self, pos, &rows);
            pos = end;
        }
        Ok(())
    }

    /// The rows that left the window since the last time find their place: the best of them by the
    /// fit take the weakest shared slots in every layer, the others are up to each KV head.
    pub(super) fn o1_host_settle(&mut self) {
        let Some(h) = &mut self.o1_host else { return };
        let layers = &mut self.kv_cache.layers;
        // The last rows wait on: what they lead to has not been ranked yet.
        let Some(n) = layers[0].kept().map(|s| s.waiting().saturating_sub(LEAD)).filter(|&n| n >= kept_rows::SETTLE_ROWS) else { return };
        let (nk, hd) = (layers[0].num_kv_heads, layers[0].head_dim);
        let dump = std::env::var("CMF_O1_HOST_FEATURES").ok();
        let mut take = Vec::new();
        if h.geo.shared > 0 && (dump.is_some() || h.weights.len() == layers.len() * 2 * nk) {
            let kept: Vec<&KeptRows> = layers.iter().filter_map(|l| l.kept()).collect();
            let rows = kept[0].choice_rows();
            let (score, table) = dory::exact_row_scores(&h.weights, kept.len(), rows, nk, dump.is_some(), &|l, kh| {
                let (k, v) = kept[l].choice(kh);
                dory::exact_row_features(&FlatRows { k: &k, v: &v, nk: 1, hd }, rows, 0, hd, LANDMARKS)
            });
            if let Some(f) = dump {
                let first = layers[0].seq_len - h.geo.window - n - LEAD;
                append_features(&f, first, &table[..n * 2 * nk * layers.len()], n);
            }
            let best = |r: usize| score[r.saturating_sub(dory::EXACT_NEIGHBOURS)..=r + LEAD].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut new: Vec<(f32, usize)> = (0..n).map(|r| (best(r), r)).collect();
            new.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut weak: Vec<usize> = (0..h.kept.len()).collect();
            weak.sort_by(|&a, &b| h.kept[a].total_cmp(&h.kept[b]));
            let mut weak = weak.into_iter();
            for (s, r) in new {
                let slot = if h.kept.len() < h.geo.shared {
                    h.kept.push(s);
                    h.kept.len() - 1
                } else if let Some(slot) = weak.next().filter(|&i| h.kept[i] < s) {
                    h.kept[slot] = s;
                    slot
                } else {
                    break;
                };
                take.push((r, slot));
            }
        }
        layers.iter_mut().filter_map(|l| l.kept_mut()).for_each(|s| s.settle(n, &take));
    }

    /// Teacher-forced loss of `ids[score_from..]` as a conversation on the CPU reads them.
    pub(super) fn nll_ids_o1_host(&mut self, ids: &[u32], score_from: usize) -> Result<(f64, usize), String> {
        self.nll_begin()?;
        self.o1_host_gate(true);
        self.o1_host_begin();
        let (hs, n) = (self.hidden_size, ids.len().saturating_sub(1));
        let (mut nll, mut count) = (0f64, 0usize);
        let read = self.o1_host_read(&ids[..n], 0, |p, pos, rows| {
            for (r, row) in rows.chunks_exact(hs).enumerate().filter(|(r, _)| pos + r >= score_from) {
                nll += p.nll_from_hidden(row, ids[pos + r + 1], pos + r);
                count += 1;
            }
        });
        self.nll_end();
        self.o1_host_gate(false);
        read.map(|()| (nll, count))
    }
}

/// `CMF_O1_HOST_FEATURES=FILE`: every ranked row's position and features, for the fit
/// (`scripts/dory/router/host_feat.py`).
fn append_features(file: &str, first: usize, table: &[f32], n: usize) {
    use std::io::Write;
    let bytes: Vec<u8> = (0..n)
        .flat_map(|r| std::iter::once((first + r) as f32).chain(table[r * (table.len() / n)..(r + 1) * (table.len() / n)].iter().copied()))
        .flat_map(f32::to_le_bytes)
        .collect();
    let done = std::fs::OpenOptions::new().create(true).append(true).open(file).and_then(|mut f| f.write_all(&bytes));
    if let Err(e) = done {
        tracing::warn!("{file}: {e}");
    }
}
