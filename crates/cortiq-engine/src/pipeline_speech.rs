//! Step-by-step access to the language model for LFM3-Audio's speech
//! generation (`crate::lfm3_speech`): a speech frame enters the model as
//! an embedding row (the sum of its codebook embeddings), never as a token,
//! and the depth decoder reads the final-normed hidden state of every step.
//! A child module of `pipeline` so it drives the same layer walk the
//! generation loop runs.

use super::{Pipeline, PrefillIn};
use crate::inference;

impl Pipeline {
    /// Prefill a fresh sequence from `ids` (with their embedding `rows`
    /// when media replace some of them) and return the final-normed hidden
    /// state of the last position.
    pub fn speech_prefill(&mut self, ids: &[u32], rows: Option<&[f32]>) -> Result<Vec<f32>, String> {
        #[cfg(target_os = "macos")]
        crate::gpu_metal::set_io_namespace(self.graph_kv_id);
        if ids.is_empty() {
            return Err("speech: empty prompt".into());
        }
        let hs = self.hidden_size;
        self.clear_sequence_state();
        self.graph_want_logits = false;
        let input = match rows {
            Some(r) if r.len() == ids.len() * hs => PrefillIn::Hidden(r),
            Some(_) => return Err("speech: prompt rows and ids disagree".into()),
            None => PrefillIn::Ids(ids),
        };
        let hidden = self.prefill_input_rows(input, 0, None)?;
        let last = hidden
            .get(hidden.len().saturating_sub(hs)..)
            .filter(|l| l.len() == hs)
            .ok_or("speech: the prefill returned no rows")?;
        Ok(self.final_normed(last))
    }

    /// Prefill a fresh sequence from embedding rows `[n][hidden]` and return
    /// the final-normed hidden state of every one: a Drama 3 tower layer reads
    /// the states of the layer before it at each position.
    pub fn speech_prefill_rows(&mut self, rows: &[f32]) -> Result<Vec<f32>, String> {
        #[cfg(target_os = "macos")]
        crate::gpu_metal::set_io_namespace(self.graph_kv_id);
        let hs = self.hidden_size;
        if rows.is_empty() || !rows.len().is_multiple_of(hs) {
            return Err(format!("speech: {} values are no rows of {hs}", rows.len()));
        }
        self.clear_sequence_state();
        self.graph_want_logits = false;
        let chunk = self.prefill_chunk().max(1);
        let mut out = Vec::with_capacity(rows.len());
        for (i, part) in rows.chunks(chunk * hs).enumerate() {
            let h = self.prefill_input_rows(PrefillIn::Hidden(part), i * chunk, None)?;
            if h.len() != part.len() {
                return Err(format!("speech: the prefill returned {} values for {}", h.len(), part.len()));
            }
            for r in h.chunks_exact(hs) {
                out.extend(self.final_normed(r));
            }
        }
        Ok(out)
    }

    /// A one-layer dense stack as the card's graphs describe it, with the
    /// sequence it runs: Drama 3's tower takes 13 of them in one graph.
    #[cfg(any(feature = "cuda", feature = "gpu"))]
    pub(crate) fn speech_block(&self) -> Option<crate::drama3::card::Block<'_>> {
        use crate::gpu::{GraphAttn, GraphFfn, GraphLayer, GraphPrismOp, GraphW};
        fn gw(t: &crate::qtensor::QTensor) -> Option<GraphW<'_>> {
            let (_, i, kind, rs) = t.graph_weight()?;
            Some(GraphW { idx: i, kind, row_scale: rs, data: &[], prism: GraphPrismOp::None, affine: false })
        }
        let [lw] = self.weights.layers.as_slice() else { return None };
        let super::AttnKind::Full { wq, wk, wv, wo, q_norm, k_norm, output_gate, softplus_gate: None, bias: None } = &lw.attn else { return None };
        let super::FfnKind::Dense(f) = &lw.ffn else { return None };
        if !f.segs.is_empty() || self.graph_refused() || self.norm_style != cortiq_core::types::NormStyle::Gemma {
            return None;
        }
        let kv = &self.kv_cache.layers[0];
        Some(crate::drama3::card::Block {
            model: wq.graph_weight()?.0.clone(),
            kv_id: self.graph_kv_id,
            layer: GraphLayer {
                engram: None,
                mhc: None,
                input_norm: &lw.input_norm,
                attn: GraphAttn::Full {
                    wq: gw(wq)?,
                    wk: gw(wk)?,
                    wv: gw(wv)?,
                    wo: gw(wo)?,
                    q_norm: q_norm.as_deref(),
                    k_norm: k_norm.as_deref(),
                    late_qk_norm: self.qk_norm_after_rope,
                    bias: None,
                    output_gate: *output_gate,
                    cpu_k: kv.k_heads(),
                    cpu_v: kv.v_heads(),
                    cpu_base: kv.base(),
                    geom: None,
                    head_gate: None,
                },
                post_norm: &lw.post_norm,
                attn_out_norm: None,
                ffn_out_norm: None,
                layer_scale: None,
                ffn: GraphFfn::Dense { gate: gw(&f.gate_proj)?, up: gw(&f.up_proj)?, down: gw(&f.down_proj)?, act: f.act.graph_act()?, limit: 0.0, hot: None },
            },
        })
    }

    /// The numbers `speech_block`'s graph needs of the stack.
    #[cfg(any(feature = "cuda", feature = "gpu"))]
    pub(crate) fn speech_geometry(&self) -> crate::drama3::card::Geometry<'_> {
        let (nkv, hd, rd) = self.layer_geom(0);
        crate::drama3::card::Geometry { invf: &self.inv_freq, nh: self.num_heads, nkv, hd, rd, scale: self.attn_scale, eps: self.rms_eps as f32, cap: self.kv_cache.max_seq_len }
    }

    /// Run on `pool` instead of this pipeline's own: many small stacks taking
    /// turns (Drama 3's 13 tower layers) need one set of threads, not one each.
    pub(crate) fn speech_share_pool(&mut self, pool: Option<std::sync::Arc<crate::pool::Pool>>) {
        self.pool = pool;
    }

    /// One position: `row` (an embedding row) at `position`, the cache
    /// holding `[0, position)`; the final-normed hidden state out.
    pub fn speech_step(&mut self, row: &[f32], position: usize) -> Vec<f32> {
        #[cfg(target_os = "macos")]
        crate::gpu_metal::set_io_namespace(self.graph_kv_id);
        self.graph_want_logits = false;
        self.graph_logits = None;
        let hidden = self.forward_layers(row, position, None);
        self.final_normed(&hidden)
    }

    /// One position like [`Self::speech_step`], and the vocabulary logits
    /// of it (a Haru frame needs both). The token graph that folds the head
    /// in reads back the logits *instead of* the hidden state, so the
    /// hidden comes from the plain step and the head runs on its own.
    pub fn speech_step_logits(&mut self, row: &[f32], position: usize) -> (Vec<f32>, Vec<f32>) {
        let normed = self.speech_step(row, position);
        let logits = self.lm_head_forward(&normed);
        (normed, logits)
    }

    /// Start a fresh short sequence on the same buffers: the host caches
    /// emptied, every device K/V cursor back to row 0 (the rows stay
    /// allocated and the next steps overwrite them). The cheap reset of a
    /// stack that runs many tiny sequences — Qwen3-TTS's code predictor,
    /// sixteen positions a frame — where a full reset would free and
    /// rebuild the device mirrors every frame. Exact-attention stacks only:
    /// a recurrent state is not rewound this way.
    pub fn speech_rewind(&mut self) -> bool {
        if self.gdn_cfg.is_some() {
            return false;
        }
        self.kv_cache.clear();
        self.graph_logits = None;
        for li in 0..self.num_layers {
            crate::gpu::graph_kv_set_stored(self.graph_kv_id, li, 0);
        }
        true
    }

    /// The vocabulary logits of a final-normed hidden state.
    pub fn speech_logits(&self, normed: &[f32]) -> Vec<f32> {
        self.lm_head_forward(normed)
    }

    /// The final norm's weights, as the file holds them.
    #[cfg(any(feature = "cuda", feature = "gpu"))]
    pub(crate) fn speech_final_norm(&self) -> &[f32] {
        &self.weights.final_norm
    }

    fn final_normed(&self, hidden: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.hidden_size];
        inference::rms_norm_into(hidden, &self.weights.final_norm, self.rms_eps, self.norm_style, &mut out);
        out
    }
}
