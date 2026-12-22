//! Nemotron-H as a text model (`arch_name` `nemotron_h`: NVIDIA Nemotron 3
//! Nano 30B-A3B and its post-trained relatives, e.g. Nemotron-Labs
//! Cascade-3-30B-A3B), packed by `cortiq convert` (`nemotron_hpack`).
//!
//! The stack is [`crate::nemotron_h::NemotronH`]: the host path (CMF CPU
//! kernels) and, on the wgpu backend (Vulkan, DX12, Metal through wgpu), its
//! device frame — the whole token in one pass of ~190 dispatches, the prompt
//! in batched passes. A frame whose card holds only some routed experts
//! completes the missing ones on the host from the mapped file and admits the
//! busy ones as the decode goes.
//!
//! The pipeline keeps ONE sequence here. A prompt that extends the tokens the
//! state holds continues from them (a chat's next turn); any other prompt
//! starts over — a Mamba-2 state cannot go back.

use crate::nemotron_h::{NemotronH, State as HostState};
use crate::pool::Pool;
use cortiq_core::{CmfError, CmfModel, ModelArch};
use std::sync::Arc;

pub const ARCH_NAME: &str = "nemotron_h";

/// The language model and how the frame is sized.
pub struct Lm {
    pub stack: Arc<NemotronH>,
    /// on unified memory (`prep_on_load`): the frame built and warmed on a
    /// thread of its own from the load on
    prep: std::sync::Once,
}

/// The one sequence: the tokens fed so far, and where they live.
pub struct State {
    /// tokens whose rows the state holds, in order
    pub ids: Vec<u32>,
    /// the host recurrence (used when the frame is not)
    host: HostState,
    /// the device frame holds the sequence
    on_frame: bool,
}

impl State {
    pub fn pos(&self) -> usize {
        self.ids.len()
    }
}

/// KV capacity of the device frame: `CMF_MAX_SEQ`, else 65536 positions
/// (f32 K and V of the 6 attention blocks: 12 KB a position on the 30B).
pub fn context() -> usize {
    std::env::var("CMF_MAX_SEQ")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 64)
        .unwrap_or(65536)
}

/// The routing profile a partial device bank starts from: `CMF_NEMO_PROFILE`
/// (empty: none), else `<model>.profile` beside the file (Qwen4's format;
/// `CMF_NEMO_PROFILE_SAVE` writes one). Each MoE layer's bank is filled with
/// its most used experts, and the layers that use more experts get more slots.
#[cfg(feature = "gpu")]
fn load_profile(model: &CmfModel, stack: &mut NemotronH) {
    let path = match std::env::var("CMF_NEMO_PROFILE") {
        Ok(p) if p.trim().is_empty() => return,
        Ok(p) => std::path::PathBuf::from(p.trim()),
        Err(_) => model.path.with_extension("profile"),
    };
    let n_exp = stack.g.n_exp;
    let n_moe = stack
        .blocks
        .iter()
        .filter(|b| matches!(b.mixer, crate::nemotron_h::Mixer::Moe(_)))
        .count();
    let Some(p) = crate::qwen4_exp::ExpertProfile::load(&path.to_string_lossy(), n_moe, n_exp) else {
        return;
    };
    let c = p.counts();
    stack.hot = (0..n_moe)
        .map(|m| {
            let row = &c[m * n_exp..(m + 1) * n_exp];
            let mut e: Vec<usize> = (0..n_exp).filter(|&e| row[e] > 0).collect();
            e.sort_by(|&a, &b| row[b].cmp(&row[a]).then(a.cmp(&b)));
            e
        })
        .collect();
    stack.route_counts = Some(c.to_vec());
    tracing::info!("nemotron: routing profile {}", path.display());
}

pub fn load(model: &Arc<CmfModel>, arch: &ModelArch) -> Result<(Lm, State), CmfError> {
    let err = |e: String| CmfError::Parse(format!("{ARCH_NAME}: {e}"));
    let cfg = model
        .header
        .provenance
        .as_ref()
        .and_then(|p| p.get("nemotron_h"))
        .and_then(|v| v.get("config"))
        .cloned()
        .ok_or_else(|| err("no nemotron_h.config in the provenance".into()))?;
    let mut stack = NemotronH::load(model, &cfg).map_err(err)?;
    if stack.g.hidden != arch.hidden_size {
        return Err(err(format!(
            "hidden {} against the header's {}",
            stack.g.hidden, arch.hidden_size
        )));
    }
    stack.frame_cap = context();
    // a text model leaves the whole card to the frame but for its scratch
    stack.frame_reserve = std::env::var("CMF_NEMO_RESERVE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(256 << 20, |mb| mb << 20);
    if let Some(hot) = model
        .header
        .provenance
        .as_ref()
        .and_then(|p| p.get("nemotron_h"))
        .and_then(|v| v.get("expert_hot"))
        .and_then(|v| v.as_array())
    {
        stack.hot = hot
            .iter()
            .map(|l| {
                l.as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|e| e.as_u64())
                            .map(|e| e as usize)
                            .collect()
                    })
                    .unwrap_or_default()
            })
            .collect();
    }
    #[cfg(feature = "gpu")]
    load_profile(model, &mut stack);
    let host = stack.new_state();
    let lm = Lm {
        stack: Arc::new(stack),
        prep: std::sync::Once::new(),
    };
    if prep_on_load() {
        start_prep(&lm);
    }
    Ok((
        lm,
        State {
            ids: Vec::new(),
            host,
            on_frame: false,
        },
    ))
}

fn embed_rows(lm: &Lm, ids: &[u32]) -> Vec<f32> {
    let hd = lm.stack.g.hidden;
    let mut rows = vec![0.0f32; ids.len() * hd];
    for (t, &id) in ids.iter().enumerate() {
        lm.stack.embed_row(id, &mut rows[t * hd..(t + 1) * hd]);
    }
    rows
}

/// Whether the frame is built and warmed on a thread of its own from the
/// load on (`CMF_NEMO_PREP=1|0`, else on unified memory with the wgpu frame
/// on): its first pass makes the in-place experts resident, which a server
/// then pays before its first request instead of in it. The first prompt
/// waits for it on the frame's lock.
fn prep_on_load() -> bool {
    match std::env::var("CMF_NEMO_PREP").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => crate::gpu::wgpu_active() && !crate::gpu::discrete(),
    }
}

/// Start building the frame on a thread of its own (once); the build
/// makes the in-place experts resident under the frame's lock, which the
/// first prompt waits on.
fn start_prep(lm: &Lm) {
    lm.prep.call_once(|| {
        let s = Arc::clone(&lm.stack);
        std::thread::spawn(move || s.frame_seed(&s.new_state()));
    });
}

/// Forget the sequence.
pub fn reset(lm: &Lm, st: &mut State) {
    st.ids.clear();
    st.host = lm.stack.new_state();
    st.on_frame = false;
}

/// The host state of the tokens the state holds (after the frame failed
/// mid-sequence): the rows again from position 0 on the host.
fn host_catch_up(lm: &Lm, st: &mut State, pool: Option<&Pool>) {
    st.host = lm.stack.new_state();
    st.on_frame = false;
    if !st.ids.is_empty() {
        tracing::warn!(
            "{ARCH_NAME}: the device frame failed; {} positions again on the host",
            st.ids.len()
        );
        let rows = embed_rows(lm, &st.ids);
        let _ = lm.stack.forward_h(&mut st.host, &rows, pool);
    }
}

/// How many leading tokens of `ids` the state already holds: all of them
/// when `ids` extends the held sequence by at least one token, else 0 (and
/// the state is forgotten). `CMF_KV_REUSE=0` always starts over.
pub fn cached_prefix(lm: &Lm, st: &mut State, ids: &[u32]) -> usize {
    let on = std::env::var("CMF_KV_REUSE").as_deref() != Ok("0");
    let n = st.ids.len();
    if on && n > 0 && ids.len() > n && ids[..n] == st.ids[..] {
        tracing::info!("{ARCH_NAME}: {n} of {} prompt rows already held", ids.len());
        return n;
    }
    reset(lm, st);
    0
}

/// The rows of `ids` from position `start` (the state must hold exactly
/// `start` positions: else it starts over from 0 and `ids[..start]` are
/// fed first); the last position's logits into `logits`. Returns the
/// number of tokens taken (all of them).
pub fn forward_prompt(
    lm: &Lm,
    st: &mut State,
    ids: &[u32],
    start: usize,
    all: &[u32],
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
) -> usize {
    if ids.is_empty() {
        return 0;
    }
    let mut todo: Vec<u32> = ids.to_vec();
    if start != st.ids.len() || all.get(..start).is_some_and(|p| p != &st.ids[..]) {
        if start != 0 {
            tracing::warn!(
                "{ARCH_NAME}: prompt from {start} with {} positions held; the sequence restarts",
                st.ids.len()
            );
        }
        reset(lm, st);
        todo = all[..start.min(all.len())]
            .iter()
            .chain(ids)
            .copied()
            .collect();
    }
    let hd = lm.stack.g.hidden;
    let rows = embed_rows(lm, &todo);
    let n = todo.len();
    let t0 = std::time::Instant::now();
    let fresh = st.ids.is_empty();
    // the device frame: a fresh sequence prefills it from an empty state,
    // a held one extends it; the last row comes back with its logits
    if fresh || st.on_frame {
        let head = &rows[..(n - 1) * hd];
        let ok = if fresh {
            lm.stack.frame_prefill(head, None, pool)
        } else {
            lm.stack.frame_extend(head, pool)
        };
        if ok && lm.stack.frame_logits(&rows[(n - 1) * hd..], logits, pool) {
            st.on_frame = true;
            st.ids.extend_from_slice(&todo);
            tracing::info!(
                "{ARCH_NAME}: {n} prompt rows on the card in {:.2} s",
                t0.elapsed().as_secs_f64()
            );
            return ids.len();
        }
        if !fresh {
            host_catch_up(lm, st, pool);
        } else {
            st.on_frame = false;
            st.host = lm.stack.new_state();
        }
    }
    *logits = lm.stack.forward(&mut st.host, &rows, pool);
    st.ids.extend_from_slice(&todo);
    tracing::info!(
        "{ARCH_NAME}: {n} prompt rows on the host in {:.2} s",
        t0.elapsed().as_secs_f64()
    );
    ids.len()
}

/// One token at `position`; its logits when asked (the frame always reads
/// them back: the head is a small part of the pass).
#[allow(clippy::too_many_arguments)]
pub fn forward_token(
    lm: &Lm,
    st: &mut State,
    token: u32,
    position: usize,
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) {
    if position != st.ids.len() {
        if position != 0 {
            tracing::warn!(
                "{ARCH_NAME}: position {position} after {}; the sequence restarts",
                st.ids.len()
            );
        }
        reset(lm, st);
    }
    let row = embed_rows(lm, &[token]);
    if st.ids.is_empty() && !st.on_frame {
        // a sequence's first token: the frame from an empty state
        st.on_frame = lm.stack.frame_prefill(&[], None, pool);
    }
    if st.on_frame {
        let mut lg = Vec::new();
        if lm.stack.frame_logits(&row, &mut lg, pool) {
            st.ids.push(token);
            if want_logits {
                *logits = lg;
            }
            return;
        }
        host_catch_up(lm, st, pool);
    }
    let lg = lm.stack.forward(&mut st.host, &row, pool);
    st.ids.push(token);
    if want_logits {
        *logits = lg;
    }
}

/// Σ −log p(ids[p+1] | ids[..=p]) over `p ≥ from` and the count: a fresh
/// sequence through the frame a position at a time (the host when there is
/// no frame); the sequence is forgotten afterwards.
pub fn nll(
    lm: &Lm,
    st: &mut State,
    ids: &[u32],
    from: usize,
    pool: Option<&Pool>,
) -> Option<(f64, usize)> {
    if ids.len() < 2 {
        return None;
    }
    let t0 = std::time::Instant::now();
    reset(lm, st);
    let (mut nll, mut cnt) = (0f64, 0usize);
    let mut lg = Vec::new();
    for p in 0..ids.len() - 1 {
        forward_token(lm, st, ids[p], p, pool, &mut lg, p >= from);
        if p < from {
            continue;
        }
        let target = (ids[p + 1] as usize).min(lg.len().saturating_sub(1));
        let best = lg.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v)) as f64;
        let den: f64 = lg.iter().map(|&v| ((v as f64) - best).exp()).sum();
        nll += den.ln() - (lg[target] as f64 - best);
        cnt += 1;
    }
    let card = st.on_frame;
    reset(lm, st);
    tracing::info!(
        "{ARCH_NAME} nll: {} rows on the {} in {:.1} s",
        ids.len() - 1,
        if card { "card" } else { "host" },
        t0.elapsed().as_secs_f64()
    );
    Some((nll, cnt))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> (Lm, State) {
        let stack = crate::nemotron_h::tests::tiny();
        let host = stack.new_state();
        (
            Lm {
                stack: Arc::new(stack),
                prep: std::sync::Once::new(),
            },
            State {
                ids: Vec::new(),
                host,
                on_frame: false,
            },
        )
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
    }

    /// A prompt, then its tokens one at a time, ends where the whole prompt does.
    #[test]
    fn prompt_then_tokens_equals_the_whole_prompt() {
        let ids = [1u32, 3, 0, 2, 1];
        let (lm, mut a) = tiny();
        let mut la = Vec::new();
        assert_eq!(
            forward_prompt(&lm, &mut a, &ids[..2], 0, &ids[..2], None, &mut la),
            2
        );
        for (p, &t) in ids.iter().enumerate().skip(2) {
            forward_token(&lm, &mut a, t, p, None, &mut la, true);
        }
        let mut b = lm.stack.new_state();
        let rows = embed_rows(&lm, &ids);
        let lb = lm.stack.forward(&mut b, &rows, None);
        close(&la, &lb);
        assert_eq!(a.pos(), ids.len());
    }

    /// A chat's next turn continues the held tokens; any other prompt starts over.
    #[test]
    fn cached_prefix_continues_only_an_extension() {
        let (lm, mut st) = tiny();
        let mut lg = Vec::new();
        forward_prompt(&lm, &mut st, &[1, 2, 3], 0, &[1, 2, 3], None, &mut lg);
        let all = [1u32, 2, 3, 0, 2];
        assert_eq!(cached_prefix(&lm, &mut st, &all), 3);
        forward_prompt(&lm, &mut st, &all[3..], 3, &all, None, &mut lg);
        let mut whole = lm.stack.new_state();
        close(
            &lg,
            &lm.stack.forward(&mut whole, &embed_rows(&lm, &all), None),
        );
        // the same tokens again, a shorter prompt, a different one: from 0
        assert_eq!(cached_prefix(&lm, &mut st, &all), 0);
        assert_eq!(st.pos(), 0);
        forward_prompt(&lm, &mut st, &all, 0, &all, None, &mut lg);
        assert_eq!(cached_prefix(&lm, &mut st, &[1, 2]), 0);
        forward_prompt(&lm, &mut st, &all, 0, &all, None, &mut lg);
        assert_eq!(cached_prefix(&lm, &mut st, &[0, 2, 3, 0, 2, 1]), 0);
        // a prompt from a position the state does not hold starts over and feeds the head first
        forward_prompt(&lm, &mut st, &all[2..], 2, &all, None, &mut lg);
        assert_eq!(st.pos(), all.len());
        close(
            &lg,
            &lm.stack
                .forward(&mut lm.stack.new_state(), &embed_rows(&lm, &all), None),
        );
    }

    /// `nll` is −log softmax of each next token, from position `from` on.
    #[test]
    fn nll_sums_the_next_token_losses() {
        let ids = [2u32, 0, 3, 1, 1, 2];
        let (lm, mut st) = tiny();
        let (sum, n) = nll(&lm, &mut st, &ids, 2, None).unwrap();
        assert_eq!(n, ids.len() - 1 - 2);
        let mut want = 0f64;
        let mut h = lm.stack.new_state();
        for p in 0..ids.len() - 1 {
            let lg = lm
                .stack
                .forward(&mut h, &embed_rows(&lm, &ids[p..=p]), None);
            if p >= 2 {
                let m = lg.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v)) as f64;
                let z: f64 = lg.iter().map(|&v| (v as f64 - m).exp()).sum();
                want += z.ln() - (lg[ids[p + 1] as usize] as f64 - m);
            }
        }
        assert!((sum - want).abs() < 1e-6, "{sum} vs {want}");
        assert_eq!(st.pos(), 0);
        assert!(nll(&lm, &mut st, &ids[..1], 0, None).is_none());
    }
}
