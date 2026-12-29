//! Token sampling — temperature, top-p, top-k, min-p, repetition penalty.
//!
//! Randomness comes from an explicit SplitMix64 PRNG carried by the
//! caller: reproducible with a seed, unbiased across the whole CDF
//! (the v1 `subsec_nanos` source could never pick past ~23% of it).

use serde::{Deserialize, Serialize};

/// SplitMix64 — tiny, fast, statistically solid for sampling.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

/// Reusable per-pipeline sampling workspace. The epoch table lets the
/// repetition penalty visit each token id once without allocating a HashSet
/// or clearing a vocab-sized boolean vector on every decode step.
#[derive(Debug, Default)]
pub struct SamplerScratch {
    seen_epoch: Vec<u32>,
    epoch: u32,
    /// Distinct-token set for the presence penalty; reused per token.
    presence_seen: std::collections::HashSet<u32>,
    /// The working copy of the logits. At a 129k vocab that is half a
    /// megabyte allocated, filled and dropped per token; the struct that
    /// exists to hold scratch may as well hold this one too.
    probs: Vec<f32>,
    /// The SECOND whole-vocab copy — top-k's partition buffer. Qwen3.6's
    /// vocab is 248320, so this was another megabyte allocated, filled
    /// and dropped per token, on the same hot path and for the same
    /// reason. Same fix.
    topk: Vec<f32>,
    /// The sparse chain's candidate list and its per-grain partials.
    cand: Vec<(u32, f32)>,
    cand_parts: Vec<Vec<(u32, f32)>>,
    sum_parts: Vec<f32>,
    sparse: Sparse,
    /// Set by `sparse_distribution_into`: the top-p nucleus closed inside
    /// the candidates, or min-p did (false = the candidate cap cut it short).
    sparse_cut: bool,
    /// Draw rows alike one after another ([`near_topk`]): how far below its largest value the last row's k-th lay. 0: off.
    pub near: f32,
    /// Draw on this thread alone ([`row_alone`]).
    pub alone: bool,
    /// [`row_alone`]: the row's penalized values, by id.
    patch: Vec<(u32, f32)>,
    /// [`sample_beside`]: what the row's distribution has over the draft's.
    rest: Sparse,
}

impl SamplerScratch {
    fn begin_seen(&mut self, vocab_size: usize) -> u32 {
        if self.seen_epoch.len() < vocab_size {
            self.seen_epoch.resize(vocab_size, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_epoch.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Seed from OS entropy (address-space + time mix) when none given.
    pub fn from_entropy() -> Self {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        let addr = Box::into_raw(Box::new(0u8)) as u64;
        // SAFETY: pointer came from Box::into_raw just above.
        unsafe { drop(Box::from_raw(addr as *mut u8)) };
        Self::new(t.as_nanos() as u64 ^ addr.rotate_left(17) ^ 0x9E3779B97F4A7C15)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// Uniform f32 in [0, 1).
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Sampling configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub repetition_penalty: f32,
    pub min_p: f32,
    /// Flat additive penalty on every token that has appeared at least
    /// once (OpenAI-style presence penalty). Qwen3.8's instruct sampling
    /// asks for 1.5 here — the multiplicative repetition_penalty is a
    /// different curve and cannot stand in for it.
    #[serde(default)]
    pub presence_penalty: f32,
    /// Fixed seed for reproducible generation (None = entropy).
    #[serde(default)]
    pub seed: Option<u64>,
    /// Token IDs to suppress (force logit to -inf).
    #[serde(default)]
    pub suppress_tokens: Vec<u32>,
    /// How many of the most recent ids the repetition / presence
    /// penalties look at. 0 = the whole sequence (the historical
    /// behaviour). A natively bounded model (Embryo-O1 anchor) never
    /// scans unbounded history: the pipeline substitutes
    /// [`BOUNDED_PENALTY_WINDOW`] there when this is 0.
    #[serde(default)]
    pub penalty_window: usize,
    /// Stop the answer when its tail starts repeating itself
    /// ([`tail_repeats`], finish reason `loop`): the loop monitor of a small
    /// model, switched on by `sampling.loop_stop` in the file.
    #[serde(default)]
    pub loop_stop: bool,
}

/// Does `ids` end in a repeated block? Periods 4..=11 need three copies,
/// periods 12..=64 two: a phrase said twice in a row at that length is a loop,
/// not rhetoric.
pub fn tail_repeats(ids: &[u32]) -> bool {
    tail_repeat_excess(ids).is_some()
}

/// How many tail tokens repeat what came before them, when [`tail_repeats`]:
/// the answer without them says the block once.
pub fn tail_repeat_excess(ids: &[u32]) -> Option<usize> {
    let n = ids.len();
    (4..=64usize).find_map(|p| {
        let copies = if p < 12 { 3 } else { 2 };
        (n >= p * copies && (1..copies).all(|c| ids[n - p..] == ids[n - (c + 1) * p..n - c * p]))
            .then_some(p * (copies - 1))
    })
}

/// Penalty window a bounded-state model falls back to when
/// `penalty_window == 0` (`CMF_PENALTY_WINDOW` overrides).
pub const BOUNDED_PENALTY_WINDOW: usize = 128;

impl SamplerConfig {
    /// The slice of `past` the penalties may scan: the last
    /// `penalty_window` ids, or all of them when the window is 0 and the
    /// model is not bounded-native.
    pub fn penalty_past<'a>(&self, past: &'a [u32], bounded_native: bool) -> &'a [u32] {
        let mut w = self.penalty_window;
        if w == 0 && bounded_native {
            w = std::env::var("CMF_PENALTY_WINDOW")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(BOUNDED_PENALTY_WINDOW);
        }
        if w == 0 {
            past
        } else {
            &past[past.len().saturating_sub(w)..]
        }
    }
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: 1.1,
            presence_penalty: 0.0,
            min_p: 0.05,
            seed: None,
            suppress_tokens: Vec::new(),
            penalty_window: 0,
            loop_stop: false,
        }
    }
}

/// Keys a file may carry in `header.provenance.sampling`
/// (`cortiq convert --sampling`). `max_tokens` is the completion budget a
/// request gets when it names none (`run -n`, the server's `max_tokens`).
pub const FILE_SAMPLING_KEYS: [&str; 9] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "max_tokens",
    "loop_stop",
    "history_turns",
];

/// How many of the last user turns the network sees (`sampling.history_turns`):
/// a small model copies its earlier answers instead of using them.
pub fn file_history_turns(provenance: Option<&serde_json::Value>) -> Option<usize> {
    provenance
        .and_then(|p| p.get("sampling"))
        .and_then(|s| s.get("history_turns"))
        .and_then(|v| v.as_f64())
        .filter(|&n| n >= 1.0)
        .map(|n| n as usize)
}

/// Where the last `n` user turns start in a message list (by role).
pub fn last_turns_start<'a>(roles: impl DoubleEndedIterator<Item = &'a str> + ExactSizeIterator, n: usize) -> usize {
    let mut seen = 0;
    for (i, r) in roles.enumerate().rev() {
        if r == "user" {
            seen += 1;
            if seen == n {
                return i;
            }
        }
    }
    0
}

/// The file's default completion budget (`header.provenance.sampling.
/// max_tokens`), when it carries one.
pub fn file_max_tokens(provenance: Option<&serde_json::Value>) -> Option<u32> {
    provenance
        .and_then(|p| p.get("sampling"))
        .and_then(|s| s.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .filter(|&n| n > 0)
        .map(|n| n.min(u32::MAX as u64) as u32)
}

impl SamplerConfig {
    /// The engine defaults with the file's own sampling recommendation on
    /// top: `header.provenance.sampling` (written by `cortiq convert
    /// --sampling`, e.g. a rewriting model trained and evaluated at
    /// temperature 1.0 / top-p 0.95 / no top-k / no min-p / no repetition
    /// penalty). Keys the file does not set keep the engine default;
    /// explicit flags and request fields still override both.
    pub fn from_provenance(provenance: Option<&serde_json::Value>) -> Self {
        let mut c = Self::default();
        let Some(s) = provenance.and_then(|p| p.get("sampling")) else {
            return c;
        };
        let f = |k: &str| s.get(k).and_then(|v| v.as_f64()).filter(|v| v.is_finite());
        if let Some(v) = f("temperature") {
            c.temperature = v as f32;
        }
        if let Some(v) = f("top_p") {
            c.top_p = v as f32;
        }
        if let Some(v) = s.get("top_k").and_then(|v| v.as_u64()) {
            c.top_k = v.min(u32::MAX as u64) as u32;
        }
        if let Some(v) = f("min_p") {
            c.min_p = v as f32;
        }
        if let Some(v) = f("repetition_penalty") {
            c.repetition_penalty = v as f32;
        }
        if let Some(v) = f("presence_penalty") {
            c.presence_penalty = v as f32;
        }
        if let Some(v) = f("loop_stop") {
            c.loop_stop = v != 0.0;
        }
        c
    }

    /// True when the file carries a sampling recommendation.
    pub fn file_has_defaults(provenance: Option<&serde_json::Value>) -> bool {
        provenance
            .and_then(|p| p.get("sampling"))
            .is_some_and(|s| s.as_object().is_some_and(|o| !o.is_empty()))
    }
}

/// Sample next token from logits. Chain order is fixed:
/// rep-penalty → temperature → softmax → min-p → top-k → top-p → sample.
pub fn sample(
    logits: &[f32],
    config: &SamplerConfig,
    past_tokens: &[u32],
    rng: &mut SplitMix64,
) -> u32 {
    let mut scratch = SamplerScratch::default();
    sample_with_scratch(logits, config, past_tokens, rng, &mut scratch)
}

/// Sampling entry point for hot decode loops with reusable scratch storage.
pub fn sample_with_scratch(
    logits: &[f32],
    config: &SamplerConfig,
    past_tokens: &[u32],
    rng: &mut SplitMix64,
    scratch: &mut SamplerScratch,
) -> u32 {
    sample_with_scratch_pool(logits, config, past_tokens, rng, scratch, None)
}

/// The same chain with the whole-vocab passes spread over the CPU pool.
///
/// WHY: at Qwen3.8's 248 320-entry vocab the serial sampler is ~14 passes
/// over a megabyte plus 248k `exp` and a `select_nth` over a second copy
/// — measured on the RTX 5090 pod as the gap between `bench --core` and
/// the production loop (50.9 against 46.8 tok/s with penalty+confidence
/// alone; the temperature path pays the softmax and the partition on top).
/// The GPU graph owns the token, so during decode the pool sits idle —
/// this is free work.
///
/// WHAT IS PRESERVED: every value. The parallel passes are elementwise
/// (each output depends on its own input only), the sums that feed
/// divisions stay sequential in index order, and top-k's threshold is
/// the k-th largest VALUE — the same number `select_nth` returned. The
/// sampled token is bit-identical to the serial chain for the same seed.
/// Largest vocabulary sampled on the calling thread alone.
const SAMPLER_SERIAL_MAX: usize = 1 << 16;

pub fn sample_with_scratch_pool(
    logits: &[f32],
    config: &SamplerConfig,
    past_tokens: &[u32],
    rng: &mut SplitMix64,
    scratch: &mut SamplerScratch,
    pool: Option<&crate::pool::Pool>,
) -> u32 {
    // Waking the workers costs more than these passes over a small vocabulary.
    let pool = if logits.len() <= SAMPLER_SERIAL_MAX { None } else { pool };
    if config.temperature < 1e-6
        && config.repetition_penalty == 1.0
        && config.presence_penalty == 0.0
        && config.suppress_tokens.is_empty()
    {
        return argmax(logits);
    }
    // Borrowed from the scratch and handed back at the single exit: at a
    // 129k vocab this copy is half a megabyte allocated, filled and dropped
    // per token, and the struct that exists to hold scratch may as well
    // hold it. Every early return goes through `done` so the buffer never
    // leaks back to the allocator.
    if config.temperature < 1e-6 {
        // greedy over the penalized logits, no working copy
        return argmax_penalized(logits, config, past_tokens, scratch, pool);
    }
    if scratch.alone && row_alone(logits, config, past_tokens, scratch) {
        return draw_sparse(&scratch.sparse, rng);
    }
    if sparse_ok(config) {
        // The sparse chain: same distribution, a tenth of the passes.
        let mut sp = std::mem::take(&mut scratch.sparse);
        let ok = sparse_distribution_into(logits, config, past_tokens, scratch, pool, &mut sp);
        let t = if ok {
            draw_sparse(&sp, rng)
        } else {
            argmax(logits)
        };
        scratch.sparse = sp;
        return t;
    }
    // Top-p with top-k OFF (the humanizer's 0.95 over Gemma's 262k vocab):
    // the nucleus nearly always closes inside the SPARSE_TOPK_MAX largest
    // logits, and then top-k at that cap keeps exactly what top-k off keeps
    // — so the sparse chain serves it. A nucleus that does not close there
    // (a flat row) falls through to the dense chain. The dense pass over
    // the whole vocab was ~9 ms of a ~44 ms decode token.
    if nucleus_sparse_ok(config, logits.len()) {
        let capped = SamplerConfig {
            top_k: SPARSE_TOPK_MAX as u32,
            ..config.clone()
        };
        let mut sp = std::mem::take(&mut scratch.sparse);
        let ok = sparse_distribution_into(logits, &capped, past_tokens, scratch, pool, &mut sp);
        if ok && scratch.sparse_cut {
            let t = draw_sparse(&sp, rng);
            scratch.sparse = sp;
            return t;
        }
        scratch.sparse = sp;
    }
    let mut probs = std::mem::take(&mut scratch.probs);
    let normalized = chain(logits, config, past_tokens, scratch, pool, &mut probs);

    let mut done = |probs: Vec<f32>, tok: u32| -> u32 {
        scratch.probs = probs;
        tok
    };

    if !normalized {
        // Everything filtered out — fall back to greedy over original logits.
        let t = argmax(logits);
        return done(probs, t);
    }
    let t = categorical_sample(&probs, rng.next_f32());
    done(probs, t)
}

/// Greedy over the PENALIZED logits without the working copy: one pass
/// that applies the repetition / presence penalty and the suppress list
/// on the fly (a membership table over the vocab, built from the past
/// tokens) and keeps the argmax with the same tie rule as `argmax`
/// (highest index among equal maxima). Bit-identical to
/// `chain` + `argmax` for temperature 0 — the values compared are the
/// same expressions — and it is what a greedy decode with penalties pays
/// per token, and what a speculative round pays per draft and per
/// verified row (nine such passes a round at k=4).
pub fn argmax_penalized(
    logits: &[f32],
    config: &SamplerConfig,
    past_tokens: &[u32],
    scratch: &mut SamplerScratch,
    pool: Option<&crate::pool::Pool>,
) -> u32 {
    let n = logits.len();
    if config.repetition_penalty == 1.0
        && config.presence_penalty == 0.0
        && config.suppress_tokens.is_empty()
    {
        return argmax(logits);
    }
    // Membership: seen_epoch[i] == epoch for past tokens (each once).
    let epoch = scratch.begin_seen(n);
    for &tok in past_tokens {
        let idx = tok as usize;
        if idx < n {
            scratch.seen_epoch[idx] = epoch;
        }
    }
    let rep = config.repetition_penalty;
    let pres = config.presence_penalty;
    // Suppressed ids get -inf; a second, rarer set — keep it exact.
    let suppress = &config.suppress_tokens;
    let seen = &scratch.seen_epoch;
    let value = |i: usize| -> f32 {
        let mut v = logits[i];
        if suppress.iter().any(|&t| t as usize == i) {
            return f32::NEG_INFINITY;
        }
        if seen[i] == epoch {
            if rep != 1.0 {
                if v > 0.0 {
                    v /= rep;
                } else {
                    v *= rep;
                }
            }
            if pres != 0.0 {
                v -= pres;
            }
        }
        v
    };
    // The suppress list is scanned per element above; keep that path
    // serial and rare. The common (no suppress) case runs the pool.
    let best_in = |s: usize, e: usize| -> (usize, f32) {
        let mut bi = s;
        let mut bv = f32::NEG_INFINITY;
        for i in s..e {
            let v = value(i);
            if v >= bv {
                bv = v;
                bi = i;
            }
        }
        (bi, bv)
    };
    match pool {
        Some(p) if n >= PAR_MIN && suppress.is_empty() => {
            let m = std::sync::Mutex::new(Vec::<(usize, f32)>::new());
            p.run_rows(n, &|s, e| {
                let r = best_in(s, e);
                m.lock().unwrap().push(r);
            });
            let mut parts = m.into_inner().unwrap();
            // Same rule across chunks: the max value, and among equal
            // maxima the HIGHEST index — chunk order does not matter once
            // sorted by index.
            parts.sort_by_key(|(i, _)| *i);
            let mut bi = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, v) in parts {
                if v >= bv {
                    bv = v;
                    bi = i;
                }
            }
            bi as u32
        }
        _ => best_in(0, n).0 as u32,
    }
}

/// The chain up to the draw, into `probs`: penalties, temperature,
/// softmax, min-p, top-k, top-p, renormalize. Returns false when the
/// filters left nothing (the caller's greedy fallback); for a greedy
/// config it stops after the penalties (`probs` then holds penalized
/// logits, and argmax over them is the token).
fn chain(
    logits: &[f32],
    config: &SamplerConfig,
    past_tokens: &[u32],
    scratch: &mut SamplerScratch,
    pool: Option<&crate::pool::Pool>,
    probs: &mut Vec<f32>,
) -> bool {
    probs.clear();
    probs.extend_from_slice(logits);
    apply_penalties(probs, config, past_tokens, scratch);

    if config.temperature < 1e-6 {
        return true;
    }
    if config.temperature != 1.0 {
        let t = config.temperature;
        par_map(pool, probs, &move |p| p / t);
    }

    softmax_inplace_pool(pool, probs);

    if config.min_p > 0.0 {
        let max_prob = par_max(pool, probs, 0.0);
        let threshold = max_prob * config.min_p;
        par_map(pool, probs, &move |p| if p < threshold { 0.0 } else { p });
    }

    if config.top_k > 0 && (config.top_k as usize) < probs.len() {
        apply_top_k_pool(pool, probs, config.top_k as usize);
    }

    if config.top_p < 1.0 && config.top_p > 0.0 {
        apply_top_p(probs, config.top_p);
    }

    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        par_map(pool, probs, &move |p| p / sum);
        true
    } else {
        false
    }
}

/// The chain's first stage — suppress, repetition and presence penalties
/// — in place on a working copy of the logits. Every penalty only LOWERS
/// a logit, which is what lets the sparse chain below bound its
/// candidates.
fn apply_penalties(
    probs: &mut [f32],
    config: &SamplerConfig,
    past_tokens: &[u32],
    scratch: &mut SamplerScratch,
) {
    for &tok in &config.suppress_tokens {
        if (tok as usize) < probs.len() {
            probs[tok as usize] = f32::NEG_INFINITY;
        }
    }
    if config.repetition_penalty != 1.0 {
        apply_repetition_penalty(probs, past_tokens, config.repetition_penalty, scratch);
    }
    if config.presence_penalty != 0.0 {
        // Once per DISTINCT seen token — presence, not frequency. The
        // scratch set the repetition penalty uses would serve, but it is
        // only built on its own branch; a local pass stays correct when
        // rep-penalty is 1.0 (Qwen3.8's recommended pairing).
        let mut seen = std::mem::take(&mut scratch.presence_seen);
        seen.clear();
        seen.extend(past_tokens.iter().copied());
        for &tok in &seen {
            if (tok as usize) < probs.len() {
                probs[tok as usize] -= config.presence_penalty;
            }
        }
        scratch.presence_seen = seen;
    }
}

fn config_penalized(config: &SamplerConfig) -> bool {
    config.repetition_penalty != 1.0
        || config.presence_penalty != 0.0
        || !config.suppress_tokens.is_empty()
}

/// Largest top-k the sparse chain serves. Past this the dense chain is
/// the better tool anyway.
pub const SPARSE_TOPK_MAX: usize = 256;

/// Whether `config` can go through the sparse chain: a real temperature
/// and a top-k in 1..=256. Qwen's recommended instruct settings
/// (0.7 / top-p 0.8 / top-k 20 / presence 1.5) do.
/// Top-p without top-k over a vocabulary much larger than the sparse cap.
fn nucleus_sparse_ok(config: &SamplerConfig, vocab: usize) -> bool {
    config.top_k == 0
        && config.temperature >= 1e-6
        && config.top_p > 0.0
        && config.top_p < 1.0
        && vocab > SPARSE_TOPK_MAX * 4
        && {
            // `CMF_NUCLEUS_SPARSE=0` keeps the dense chain (A/B).
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var("CMF_NUCLEUS_SPARSE").as_deref() != Ok("0"))
        }
}

pub fn sparse_ok(config: &SamplerConfig) -> bool {
    config.temperature >= 1e-6 && config.top_k > 0 && (config.top_k as usize) <= SPARSE_TOPK_MAX
}

/// A distribution over at most `SPARSE_TOPK_MAX` tokens: `(id, prob)`
/// sorted by id, probs summing to 1.
pub type Sparse = Vec<(u32, f32)>;

/// The sampler chain's distribution as a SPARSE list — the same
/// distribution `chain` builds over the whole vocab, for configs with a
/// top-k, at a fraction of the cost. The dense chain copies the vocab,
/// exponentiates it, selects, filters and normalises it — six or seven
/// passes over 248k floats — and every one of them past the selection
/// touches only the k survivors. Here: penalties on a copy ONLY when
/// there are penalties, one pooled pass that selects the top-k penalized
/// logits, one pooled pass for the vocab-wide softmax denominator (top-p
/// is defined against the FULL normalisation, so the denominator must
/// see every token), and the rest over k entries.
///
/// Why it is the same distribution: softmax → min-p → top-k → top-p →
/// renormalise, in the dense order. Softmax is monotone in the logit, so
/// the top-k SET is the top-k of the penalized logits; min-p drops
/// tokens below `max_prob·min_p`, i.e. below `exp((l − l_max)/T) <
/// min_p` — every token outside the top-k that fails it is dropped
/// either way, and the ones inside are tested exactly as the dense chain
/// tests them; top-p cuts on the cumulative FULL-normalised probs of the
/// survivors sorted descending, computed here from the same terms. What
/// differs is floating-point: the denominator's summation order and the
/// exp of `(l − l_max)/T` against `l/T − max(l/T)`. Ties at the k-th
/// place resolve by lower id here where the dense chain keeps them all.
///
/// Returns false when the chain filtered everything (the dense chain's
/// `!normalized`) — the caller falls back to greedy the same way.
pub fn sparse_distribution_into(
    logits: &[f32],
    config: &SamplerConfig,
    past_tokens: &[u32],
    scratch: &mut SamplerScratch,
    pool: Option<&crate::pool::Pool>,
    out: &mut Sparse,
) -> bool {
    debug_assert!(sparse_ok(config));
    out.clear();
    let k = (config.top_k as usize).min(logits.len());
    if k == 0 {
        return false;
    }
    let penalized = config_penalized(config);
    let mut probs = std::mem::take(&mut scratch.probs);
    if penalized {
        probs.clear();
        probs.extend_from_slice(logits);
        apply_penalties(&mut probs, config, past_tokens, scratch);
    }
    let src: &[f32] = if penalized { &probs } else { logits };
    let t = if config.temperature > 0.0 {
        config.temperature
    } else {
        1.0
    };
    let mut cand = std::mem::take(&mut scratch.cand);
    if !(scratch.near > 0.0 && near_topk(pool, src, k, &mut cand, &mut scratch.cand_parts, &mut scratch.near)) {
        par_topk(pool, src, k, &mut cand, &mut scratch.cand_parts);
    }
    // `cand` is by value descending, ties by id — the top-k AND every tie
    // at the k-th place, as the dense chain keeps them.
    let ok = if let Some(&(_, lmax)) = cand.first().filter(|c| c.1.is_finite()) {
        let sum_all = par_sum_exp(pool, src, lmax, t, &mut scratch.sum_parts);
        let (ok, cut) = sparse_cut(&cand, lmax, sum_all, t, config, out);
        scratch.sparse_cut = cut;
        ok
    } else {
        false
    };
    scratch.cand = cand;
    scratch.probs = probs;
    ok
}

/// The end of [`sparse_distribution_into`]: min-p and top-p over the candidates (by value descending, the first is
/// `lmax`) against the whole row's `sum_all`, the survivors by id with probabilities that sum to 1. Whether anything is
/// left, and whether the row is closed inside the candidates: by the nucleus, or because the last of them fails min-p
/// already, as every token below it does.
fn sparse_cut(cand: &[(u32, f32)], lmax: f32, sum_all: f32, t: f32, config: &SamplerConfig, out: &mut Sparse) -> (bool, bool) {
    // e_i = exp((l_i − l_max)/T); min-p against e_i < min_p (max_prob
    // is e = 1 over the same denominator); probs e_i / sum_all.
    let min_p = config.min_p;
    let mut cum = 0.0f32;
    let mut cut = false;
    for &(id, l) in cand.iter() {
        if cut {
            break;
        }
        let e = ((l - lmax) / t).exp();
        if min_p > 0.0 && e < min_p {
            continue;
        }
        let pr = e / sum_all;
        if pr <= 0.0 {
            continue;
        }
        out.push((id, pr));
        cum += pr;
        if config.top_p < 1.0 && config.top_p > 0.0 && cum >= config.top_p {
            cut = true;
        }
    }
    let cut = cut || (min_p > 0.0 && cand.last().is_some_and(|c| ((c.1 - lmax) / t).exp() < min_p));
    // renormalise over the survivors and order by id
    let sum: f32 = out.iter().map(|c| c.1).sum();
    if sum > 0.0 {
        for c in out.iter_mut() {
            c.1 /= sum;
        }
        out.sort_unstable_by_key(|c| c.0);
        (true, cut)
    } else {
        out.clear();
        (false, cut)
    }
}

/// The values `apply_penalties` changes in `row`, by id.
fn penalty_patch(row: &[f32], config: &SamplerConfig, past_tokens: &[u32], scratch: &mut SamplerScratch, out: &mut Vec<(u32, f32)>) {
    out.clear();
    let epoch = scratch.begin_seen(row.len());
    let mut first = |id: u32| (id as usize) < row.len() && std::mem::replace(&mut scratch.seen_epoch[id as usize], epoch) != epoch;
    out.extend(config.suppress_tokens.iter().filter(|&&id| first(id)).map(|&id| (id, f32::NEG_INFINITY)));
    let (rep, pres) = (config.repetition_penalty, config.presence_penalty);
    if rep != 1.0 || pres != 0.0 {
        for &id in past_tokens.iter().filter(|&&id| first(id)) {
            let mut v = row[id as usize];
            if rep != 1.0 {
                v = if v > 0.0 { v / rep } else { v * rep };
            }
            if pres != 0.0 {
                v -= pres;
            }
            out.push((id, v));
        }
    }
    out.sort_unstable_by_key(|c| c.0);
}

/// `src` with the values of `patch` (by id) in their places, to `f` in order, `PIECE` values at a time.
fn patched(src: &[f32], patch: &[(u32, f32)], mut f: impl FnMut(usize, &[f32])) {
    const PIECE: usize = 1024;
    let mut buf = [0.0f32; PIECE];
    let mut at = 0;
    for (i, piece) in src.chunks(PIECE).enumerate() {
        let b = i * PIECE;
        let n = patch[at..].iter().take_while(|p| (p.0 as usize) < b + piece.len()).count();
        if n == 0 {
            f(b, piece);
            continue;
        }
        let v = &mut buf[..piece.len()];
        v.copy_from_slice(piece);
        for p in &patch[at..at + n] {
            v[p.0 as usize - b] = p.1;
        }
        at += n;
        f(b, v);
    }
}

/// `a * b + c`, in one rounding where the caller's processor has it (`F`).
#[inline(always)]
fn mad<const F: bool>(a: f32, b: f32, c: f32) -> f32 {
    if F { a.mul_add(b, c) } else { a * b + c }
}

/// e^x for x in -87..=1 to about an ulp, in a form the compiler makes vectors of.
#[inline(always)]
fn exp_lane<const F: bool>(x: f32) -> f32 {
    const ROUND: f32 = 12_582_912.0; // 1.5 * 2^23: the sum's low bits are the nearest whole number
    let m = mad::<F>(x, std::f32::consts::LOG2_E, ROUND);
    let n = m - ROUND;
    let r = mad::<F>(n, 2.121_944_4e-4, mad::<F>(n, -0.693_359_4, x));
    let p = mad::<F>(1.987_569_1e-4, r, 1.398_199_9e-3);
    let p = mad::<F>(p, r, 8.333_452e-3);
    let p = mad::<F>(p, r, 4.166_579_6e-2);
    let p = mad::<F>(p, r, 1.666_666_5e-1);
    let p = mad::<F>(p, r, 0.5);
    let e = mad::<F>(p, r * r, r) + 1.0;
    e * f32::from_bits(m.to_bits().wrapping_sub(ROUND.to_bits()).wrapping_add(127) << 23)
}

/// The values of a row that count, for [`piece_sum`].
#[derive(Clone, Copy)]
struct Near {
    lmax: f32,
    /// One over the temperature.
    inv: f32,
    /// Values below it do not count in the sum, those from `floor` up are candidates.
    far: f32,
    floor: f32,
}

#[inline(always)]
fn piece_max(v: &[f32], mut max: f32) -> f32 {
    let mut lanes = [max; 16];
    let mut chunks = v.chunks_exact(16);
    for c in &mut chunks {
        let c: &[f32; 16] = c.try_into().unwrap();
        for j in 0..16 {
            lanes[j] = if c[j] > lanes[j] { c[j] } else { lanes[j] };
        }
    }
    for &x in lanes.iter().chain(chunks.remainder()) {
        max = if x > max { x } else { max };
    }
    max
}

/// Sixteen values of [`piece_sum`]: added to `lanes`; whether one of them is a candidate.
// (a function and not a closure: a closure would be compiled without the vector instructions of its caller)
#[inline(always)]
fn group_sum<const F: bool>(c: &[f32; 16], n: Near, lanes: &mut [f32; 16]) -> bool {
    let (mut near, mut any) = (false, false);
    for &l in c {
        near |= l >= n.far;
    }
    if !near {
        return false;
    }
    for j in 0..16 {
        let l = c[j];
        any |= l >= n.floor;
        let e = exp_lane::<F>(if l >= n.far { ((l - n.lmax) * n.inv).max(-87.0) } else { -87.0 });
        lanes[j] += if l >= n.far { e } else { 0.0 };
    }
    any
}

/// The sum of exp((l - lmax) / t) over a piece of a row that begins at `at`, and its candidates.
#[inline(always)]
fn piece_sum<const F: bool>(v: &[f32], at: usize, n: Near, cand: &mut Vec<(u32, f32)>) -> f32 {
    let mut lanes = [0.0f32; 16];
    let mut last = [f32::NEG_INFINITY; 16];
    let chunks = v.chunks_exact(16);
    let rest = chunks.remainder();
    last[..rest.len()].copy_from_slice(rest);
    let mut b = at as u32;
    for c in chunks {
        let c: &[f32; 16] = c.try_into().unwrap();
        if group_sum::<F>(c, n, &mut lanes) {
            keep(c, b, n.floor, cand);
        }
        b += 16;
    }
    if !rest.is_empty() && group_sum::<F>(&last, n, &mut lanes) {
        keep(&last, b, n.floor, cand);
    }
    let mut sum = 0.0;
    for l in lanes {
        sum += l;
    }
    sum
}

/// The values of `c` from `floor` up, with their ids from `b` on.
#[inline(never)]
fn keep(c: &[f32; 16], b: u32, floor: f32, cand: &mut Vec<(u32, f32)>) {
    cand.extend(c.iter().zip(b..).filter(|&(&l, _)| l >= floor).map(|(&l, id)| (id, l)));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn piece_max_avx2(v: &[f32], max: f32) -> f32 {
    piece_max(v, max)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn piece_sum_avx2(v: &[f32], at: usize, n: Near, cand: &mut Vec<(u32, f32)>) -> f32 {
    piece_sum::<true>(v, at, n, cand)
}

/// The distribution of [`sparse_distribution_into`] into `scratch.sparse`, on this thread alone: the largest value, then in
/// one pass the sum and the candidates. A round of a fast card wants a few rows of 250k values every ten milliseconds,
/// and waking a pool for each of that chain's passes took 0.6 ms a row against 0.3 for two passes of vectors here.
/// The candidates are the same; the whole row's sum differs in its last bits, as that chain's own does with the number
/// of its threads. `false`: the row or the configuration is for the usual chain.
fn row_alone(row: &[f32], config: &SamplerConfig, past: &[u32], scratch: &mut SamplerScratch) -> bool {
    let nucleus = !sparse_ok(config);
    if nucleus && !nucleus_sparse_ok(config, row.len()) {
        return false;
    }
    let (k, t) = (if nucleus { SPARSE_TOPK_MAX } else { config.top_k as usize }.min(row.len()), config.temperature);
    let (mut patch, mut cand, mut sparse) = (std::mem::take(&mut scratch.patch), std::mem::take(&mut scratch.cand), std::mem::take(&mut scratch.sparse));
    penalty_patch(row, config, past, scratch, &mut patch);
    let ready = row_cut(row, &patch, config, k, t, nucleus, &mut scratch.near, &mut cand, &mut sparse);
    (scratch.patch, scratch.cand, scratch.sparse) = (patch, cand, sparse);
    ready
}

#[allow(clippy::too_many_arguments)]
fn row_cut(
    row: &[f32],
    patch: &[(u32, f32)],
    cfg: &SamplerConfig,
    k: usize,
    t: f32,
    nucleus: bool,
    near: &mut f32,
    cand: &mut Vec<(u32, f32)>,
    sparse: &mut Sparse,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    let wide = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    let mut lmax = f32::NEG_INFINITY;
    patched(row, patch, |_, v| {
        #[cfg(target_arch = "x86_64")]
        if wide {
            // SAFETY: the processor has both.
            lmax = unsafe { piece_max_avx2(v, lmax) };
            return;
        }
        lmax = piece_max(v, lmax);
    });
    let by_value_desc = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    let mut below = near.max(4.0);
    while lmax.is_finite() && below < 200.0 {
        // (250k values 30 t below the largest are 2e-8 of a sum that holds a 1)
        let floor = lmax - below;
        let n = Near { lmax, inv: 1.0 / t, far: floor.min(lmax - 30.0 * t), floor };
        cand.clear();
        let mut sum = 0.0f64;
        patched(row, patch, |at, v| {
            #[cfg(target_arch = "x86_64")]
            if wide {
                // SAFETY: as above.
                sum += unsafe { piece_sum_avx2(v, at, n, cand) } as f64;
                return;
            }
            sum += piece_sum::<{ cfg!(target_arch = "aarch64") }>(v, at, n, cand) as f64;
        });
        let whole = cand.len() >= k;
        if cand.len() > k {
            let kth = cand.select_nth_unstable_by(k - 1, by_value_desc).1.1;
            cand.retain(|c| c.1 >= kth);
            // (a row of ties: the usual chain, as `near_topk` leaves it to `par_topk`)
            if cand.len() >= k * 4 + 64 {
                return false;
            }
        }
        cand.sort_unstable_by(by_value_desc);
        sparse.clear();
        // fewer than k: all there is above the floor, so a nucleus that closes among them is the one of the top k
        let (ok, closed) = sparse_cut(cand, lmax, sum as f32, t, cfg, sparse);
        if closed || whole {
            // where the next row begins: as deep as this one had to go and a little more
            let low = sparse.iter().map(|c| c.1).fold(f32::INFINITY, f32::min);
            let top = sparse.iter().map(|c| c.1).fold(0.0, f32::max);
            let need = if closed && low > 0.0 { t * (top / low).ln() } else { lmax - cand[cand.len() - 1].1 };
            *near = (1.1 * need + 0.25).max(0.9 * below);
            return ok && (closed || !nucleus);
        }
        below *= 1.6;
    }
    false
}

/// The k largest of `src` as `(id, value)` sorted by value descending,
/// ties by id ascending — INCLUDING every value tied with the k-th, which
/// is what the dense chain's `p < threshold → 0` keeps. Two pooled passes:
/// a per-grain k-slot selection merged in grain order for the k-th value,
/// then a gather of everything at or above it. Nothing here depends on
/// scheduling, so a seed reproduces.
fn par_topk(
    pool: Option<&crate::pool::Pool>,
    src: &[f32],
    k: usize,
    out: &mut Vec<(u32, f32)>,
    parts: &mut Vec<Vec<(u32, f32)>>,
) {
    let better = |a: (u32, f32), b: (u32, f32)| a.1 > b.1 || (a.1 == b.1 && a.0 < b.0);
    // sorted insertion into a fixed k-slot list: the compare against the
    // current k-th is what nearly every element pays, and nothing else.
    let scan = |s: usize, e: usize, best: &mut Vec<(u32, f32)>| {
        best.clear();
        for i in s..e {
            let c = (i as u32, src[i]);
            if best.len() < k {
                let pos = best
                    .iter()
                    .position(|&b| better(c, b))
                    .unwrap_or(best.len());
                best.insert(pos, c);
            } else if better(c, best[k - 1]) {
                let pos = best.iter().position(|&b| better(c, b)).unwrap_or(k - 1);
                best.pop();
                best.insert(pos, c);
            }
        }
    };
    let by_value_desc = |a: &(u32, f32), b: &(u32, f32)| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    };
    // A degenerate row (thousands tied at the k-th place) is capped: the
    // dense chain would keep them all; nobody samples such a row on
    // purpose.
    let cap = k * 4 + 64;
    // gather everything ≥ kth into `slot`, at most `cap` entries
    let gather = |s: usize, e: usize, kth: f32, slot: &mut Vec<(u32, f32)>| {
        slot.clear();
        for i in s..e {
            let v = src[i];
            if v >= kth {
                slot.push((i as u32, v));
                if slot.len() >= cap {
                    break;
                }
            }
        }
    };
    out.clear();
    match pool {
        Some(p) if src.len() >= PAR_MIN => {
            let n = src.len();
            let grain = crate::pool::grain_for(n, p.n_workers() + 1);
            let ng = n.div_ceil(grain);
            parts.resize_with(ng, Vec::new);
            let pp = crate::pool::SendMutT::new(parts.as_mut_ptr());
            p.run_rows(n, &|s, e| {
                // SAFETY: grain g is written by exactly one range (start =
                // g·grain) and `parts` outlives the joined dispatch.
                let slot = unsafe { &mut *pp.at(s / grain) };
                scan(s, e, slot);
            });
            for g in 0..ng {
                out.extend_from_slice(&parts[g]);
            }
            out.sort_unstable_by(by_value_desc);
            out.truncate(k);
            let Some(&(_, kth)) = out.last() else {
                return;
            };
            if !kth.is_finite() {
                return; // -inf ties are the filtered-out set; keep the k
            }
            p.run_rows(n, &|s, e| {
                let slot = unsafe { &mut *pp.at(s / grain) };
                gather(s, e, kth, slot);
            });
            out.clear();
            for g in 0..ng {
                out.extend_from_slice(&parts[g]);
                if out.len() >= cap {
                    break;
                }
            }
            out.sort_unstable_by(by_value_desc);
            out.truncate(cap);
        }
        _ => {
            scan(0, src.len(), out);
            let Some(&(_, kth)) = out.last() else {
                return;
            };
            if !kth.is_finite() {
                return;
            }
            let mut all = std::mem::take(out);
            gather(0, src.len(), kth, &mut all);
            all.sort_unstable_by(by_value_desc);
            all.truncate(cap);
            *out = all;
        }
    }
}

/// What [`par_topk`] gives, for rows of one text: one pass gathers what lies no further below the largest value than the
/// last row's k-th did, and a little more, so that a few hundred values are ordered and not k of every grain (1 ms for
/// 131k values and fifteen threads). False: a row [`par_topk`] has rules for (ties past its cap, values that are no numbers).
fn near_topk(
    pool: Option<&crate::pool::Pool>,
    src: &[f32],
    k: usize,
    out: &mut Vec<(u32, f32)>,
    parts: &mut Vec<Vec<(u32, f32)>>,
    near: &mut f32,
) -> bool {
    let n = src.len();
    let grain = crate::pool::grain_for(n, pool.map_or(0, |p| p.n_workers()) + 1);
    let ng = n.div_ceil(grain);
    parts.resize_with(ng.max(parts.len()), Vec::new);
    let pp = crate::pool::SendMutT::new(parts.as_mut_ptr());
    let each = |f: &(dyn Fn(&[f32], usize, &mut Vec<(u32, f32)>) + Sync)| {
        let run = |s: usize, e: usize| {
            // SAFETY: grain g is written by exactly one range (start = g * grain) and `parts` outlives the joined dispatch.
            let slot = unsafe { &mut *pp.at(s / grain) };
            slot.clear();
            f(&src[s..e], s, slot);
        };
        match pool {
            Some(p) if n >= PAR_MIN => p.run_rows(n, &run),
            _ => (0..ng).for_each(|g| run(g * grain, ((g + 1) * grain).min(n))),
        }
    };
    each(&|v, s, slot| {
        let mut lanes = [f32::NEG_INFINITY; 16];
        let mut chunks = v.chunks_exact(16);
        for c in &mut chunks {
            for (m, &x) in lanes.iter_mut().zip(c) {
                *m = if x > *m { x } else { *m };
            }
        }
        let max = chunks.remainder().iter().chain(&lanes).fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
        slot.push((s as u32, max));
    });
    // SAFETY: the dispatch is joined; nobody else holds the slots.
    let slots = |g: usize| unsafe { &*pp.at(g) };
    let max = (0..ng).map(|g| slots(g)[0].1).fold(f32::NEG_INFINITY, f32::max);
    let mut below = 1.1 * *near + 0.25;
    while max.is_finite() && below < 200.0 {
        let floor = max - below;
        each(&|v, s, slot| {
            for (i, c) in v.chunks(16).enumerate() {
                if c.iter().fold(false, |any, &x| any | (x >= floor)) {
                    slot.extend(c.iter().zip((s + i * 16) as u32..).filter(|&(&x, _)| x >= floor).map(|(&x, id)| (id, x)));
                }
            }
        });
        if (0..ng).map(|g| slots(g).len()).sum::<usize>() < k {
            below *= 1.5;
            continue;
        }
        out.clear();
        (0..ng).for_each(|g| out.extend_from_slice(slots(g)));
        let by_value_desc = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        let kth = out.select_nth_unstable_by(k - 1, by_value_desc).1.1;
        out.retain(|c| c.1 >= kth);
        if out.len() >= k * 4 + 64 {
            break;
        }
        out.sort_unstable_by(by_value_desc);
        *near = (max - kth).max(1e-3);
        return true;
    }
    out.clear();
    false
}

/// Σ exp((l − lmax)/t) over the vocab, per-grain partials summed in
/// grain order (deterministic across runs, so a seed reproduces).
fn par_sum_exp(
    pool: Option<&crate::pool::Pool>,
    src: &[f32],
    lmax: f32,
    t: f32,
    parts: &mut Vec<f32>,
) -> f32 {
    // A term below e^-40 cannot move a sum that holds the largest term, whose
    // value is 1, and most of a vocabulary is there: no call to `exp` for them.
    let floor = lmax - 40.0 * t;
    let term = |s: usize, e: usize| -> f32 {
        let mut acc = 0.0f32;
        for &l in &src[s..e] {
            if l >= floor {
                acc += ((l - lmax) / t).exp();
            }
        }
        acc
    };
    match pool {
        Some(p) if src.len() >= PAR_MIN => {
            let n = src.len();
            let grain = crate::pool::grain_for(n, p.n_workers() + 1);
            let ng = n.div_ceil(grain);
            parts.clear();
            parts.resize(ng, 0.0);
            let pp = crate::pool::SendMut::new(parts.as_mut_ptr());
            p.run_rows(n, &|s, e| {
                // SAFETY: one writer per grain slot; joined before read.
                unsafe { *pp.at(s / grain) = term(s, e) };
            });
            parts.iter().sum()
        }
        _ => term(0, src.len()),
    }
}

/// Draw from a sparse distribution: inverse CDF in id order — the same
/// walk the dense `categorical_sample` makes over the vocab, so a seed
/// lands on the same token when the survivor set and probs agree.
pub fn draw_sparse(p: &[(u32, f32)], rng: &mut SplitMix64) -> u32 {
    let r = rng.next_f32();
    let mut cum = 0.0f32;
    for &(id, pr) in p {
        cum += pr;
        if r < cum {
            return id;
        }
    }
    p.iter().rev().find(|c| c.1 > 0.0).map(|c| c.0).unwrap_or(0)
}

fn sparse_get(p: &[(u32, f32)], id: u32) -> f32 {
    p.binary_search_by_key(&id, |c| c.0)
        .map(|i| p[i].1)
        .unwrap_or(0.0)
}

/// `spec_accept_or_correct` over sparse distributions: accept the draft
/// `d` with min(1, p[d]/q[d]); on rejection draw the correction from the
/// residual max(0, p − q) over p's support (q's support outside p
/// contributes nothing to the residual). Empty residual → a draw from p.
pub fn spec_accept_or_correct_sparse(
    p: &[(u32, f32)],
    q: &[(u32, f32)],
    d: u32,
    rng: &mut SplitMix64,
    res: &mut Sparse,
) -> Option<u32> {
    let (pd, qd) = (sparse_get(p, d), sparse_get(q, d));
    let r = rng.next_f32();
    if qd > 0.0 && r * qd < pd {
        return None;
    }
    res.clear();
    let mut total = 0.0f32;
    for &(id, pi) in p {
        let ri = pi - sparse_get(q, id);
        if ri > 0.0 {
            res.push((id, ri));
            total += ri;
        }
    }
    if total <= 0.0 {
        return Some(draw_sparse(p, rng));
    }
    for c in res.iter_mut() {
        c.1 /= total;
    }
    Some(draw_sparse(res, rng))
}

/// The plain sampler's draw at a row beside a draft `d` that was itself drawn from the shares `q` (sorted by id): `d`
/// with the chance min(1, p / q), otherwise a draw from what the sampler's own distribution `p` has over `q`. Whatever
/// `q` is, the token is distributed as `p` (Leviathan et al. 2023), and it is `d` more often than a draw made without
/// looking at it. A configuration without a sparse distribution takes that plain draw, which is right as well.
#[allow(clippy::too_many_arguments)]
pub fn sample_beside(
    logits: &[f32],
    config: &SamplerConfig,
    past_tokens: &[u32],
    q: &[(u32, f32)],
    d: u32,
    rng: &mut SplitMix64,
    scratch: &mut SamplerScratch,
    pool: Option<&crate::pool::Pool>,
) -> u32 {
    let ready = config.temperature >= 1e-6
        && (scratch.alone && row_alone(logits, config, past_tokens, scratch)
            || sparse_ok(config) && {
                let mut sp = std::mem::take(&mut scratch.sparse);
                let ok = sparse_distribution_into(logits, config, past_tokens, scratch, pool, &mut sp);
                scratch.sparse = sp;
                ok
            });
    if !ready {
        return sample_with_scratch_pool(logits, config, past_tokens, rng, scratch, pool);
    }
    let mut rest = std::mem::take(&mut scratch.rest);
    let t = spec_accept_or_correct_sparse(&scratch.sparse, q, d, rng, &mut rest).unwrap_or(d);
    scratch.rest = rest;
    t
}

/// A row of logits as a draw gets it.
pub enum Row<'a> {
    Whole(&'a [f32]),
    /// Its values from some depth up with their ids, without those the request bars; the largest; and the sum of
    /// exp((x - largest) / t) over all but the barred ones ([`sample_top`]).
    Top { cand: &'a mut Vec<(u32, f32)>, lmax: f32, sum: f32 },
}

/// Whether the draws of `config` need of a row only what [`Row::Top`] holds: a real temperature with a top-k or a
/// nucleus. Its penalties change the values with the text: they have to be on the row before it is cut.
pub fn cuts_rows(config: &SamplerConfig) -> bool {
    config.temperature >= 1e-2 && (sparse_ok(config) || nucleus_sparse_ok(config, usize::MAX))
}

/// The draw of [`sample_with_scratch_pool`], or beside a draft that of [`sample_beside`], from a row's largest values
/// ([`Row::Top`]), the penalties of `config` already on them. `None`, and nothing drawn: the cut of `config` lies deeper than they reach.
pub fn sample_top(
    cand: &mut Vec<(u32, f32)>,
    lmax: f32,
    sum: f32,
    config: &SamplerConfig,
    beside: Option<(&[(u32, f32)], u32)>,
    rng: &mut SplitMix64,
    scratch: &mut SamplerScratch,
) -> Option<u32> {
    let nucleus = !sparse_ok(config);
    let k = if nucleus { SPARSE_TOPK_MAX } else { config.top_k as usize };
    let whole = cand.len() >= k;
    cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if cand.len() > k {
        let kth = cand[k - 1].1;
        cand.truncate(k + cand[k..].iter().take_while(|c| c.1 >= kth).count());
    }
    scratch.sparse.clear();
    let (ok, closed) = sparse_cut(cand, lmax, sum, config.temperature, config, &mut scratch.sparse);
    if !ok || !(closed || whole && !nucleus) {
        return None;
    }
    let Some((q, d)) = beside else { return Some(draw_sparse(&scratch.sparse, rng)) };
    let mut rest = std::mem::take(&mut scratch.rest);
    let t = spec_accept_or_correct_sparse(&scratch.sparse, q, d, rng, &mut rest).unwrap_or(d);
    scratch.rest = rest;
    Some(t)
}

/// The distribution the sampler would draw from — the whole chain minus
/// the draw — as a normalized vector over the vocab, in `out`. Greedy
/// configs (and the filtered-out fallback) come back as a one-hot, so a
/// caller can treat every configuration uniformly. This is what
/// speculative SAMPLING needs from both the draft head and the verify:
/// accept-with-min(1, p/q), correct from max(0, p − q).
pub fn distribution_into(
    logits: &[f32],
    config: &SamplerConfig,
    past_tokens: &[u32],
    scratch: &mut SamplerScratch,
    pool: Option<&crate::pool::Pool>,
    out: &mut Vec<f32>,
) {
    let one_hot = |out: &mut Vec<f32>, t: usize, n: usize| {
        out.clear();
        out.resize(n, 0.0);
        if t < n {
            out[t] = 1.0;
        }
    };
    if config.temperature < 1e-6
        && config.repetition_penalty == 1.0
        && config.presence_penalty == 0.0
        && config.suppress_tokens.is_empty()
    {
        return one_hot(out, argmax(logits) as usize, logits.len());
    }
    let mut probs = std::mem::take(&mut scratch.probs);
    let normalized = chain(logits, config, past_tokens, scratch, pool, &mut probs);
    if config.temperature < 1e-6 {
        let t = argmax(&probs) as usize;
        scratch.probs = probs;
        return one_hot(out, t, logits.len());
    }
    if !normalized {
        scratch.probs = probs;
        return one_hot(out, argmax(logits) as usize, logits.len());
    }
    out.clear();
    out.extend_from_slice(&probs);
    scratch.probs = probs;
}

/// Draw from a normalized distribution with the caller's RNG.
pub fn draw(probs: &[f32], rng: &mut SplitMix64) -> u32 {
    categorical_sample(probs, rng.next_f32())
}

/// One step of speculative sampling (Leviathan et al. / Chen et al.):
/// the draft `d` was drawn from `q`; the target distribution at the same
/// position is `p`. Returns `None` when `d` is accepted (with probability
/// min(1, p[d]/q[d])) and `Some(c)` when it is rejected, `c` drawn from
/// the residual max(0, p − q) renormalized — which is exactly what makes
/// the emitted token stream distributed as `p`, draft or no draft. When
/// the residual is empty (p ⊆ q, so p == q on the support) the correction
/// falls back to a draw from `p` itself. `scratch` holds the residual;
/// the pool spreads the vocab-wide pass.
pub fn spec_accept_or_correct(
    p: &[f32],
    q: &[f32],
    d: u32,
    rng: &mut SplitMix64,
    scratch: &mut Vec<f32>,
    pool: Option<&crate::pool::Pool>,
) -> Option<u32> {
    let di = d as usize;
    let (pd, qd) = (
        p.get(di).copied().unwrap_or(0.0),
        q.get(di).copied().unwrap_or(0.0),
    );
    let r = rng.next_f32();
    // accept iff r < min(1, pd/qd)  ⇔  r·qd < pd (qd > 0 since d was drawn from q)
    if qd > 0.0 && r * qd < pd {
        return None;
    }
    let n = p.len().min(q.len());
    scratch.clear();
    scratch.extend_from_slice(&p[..n]);
    // residual = max(0, p − q), elementwise over the pool
    {
        let qp = q.as_ptr() as usize;
        let sm = crate::pool::SendMut::new(scratch.as_mut_ptr());
        let body = move |s: usize, e: usize| {
            // SAFETY: disjoint ranges; q outlives the (joined) dispatch.
            let qs = unsafe { std::slice::from_raw_parts(qp as *const f32, n) };
            for i in s..e {
                unsafe {
                    let x = sm.at(i);
                    *x = (*x - qs[i]).max(0.0);
                }
            }
        };
        match pool {
            Some(pl) if n >= PAR_MIN => pl.run_rows(n, &body),
            _ => body(0, n),
        }
    }
    let sum: f32 = scratch.iter().sum();
    if sum > 0.0 {
        let inv = 1.0 / sum;
        par_map(pool, scratch, &move |v| v * inv);
        Some(categorical_sample(scratch, rng.next_f32()))
    } else {
        Some(categorical_sample(&p[..n], rng.next_f32()))
    }
}

/// Greedy: index of the maximum value.
///
/// Four running maxima instead of one: the scalar `max_by` carried a loop
/// dependency through the comparison, which at a 129k vocab is a tenth of a
/// millisecond of pure serial work per token.
///
/// Ties resolve to the HIGHEST index — not an arbitrary choice, it is what
/// `Iterator::max_by` does (it keeps the last of several equal maxima) and
/// therefore what this has always returned. `explain`'s preview compares
/// its own argmax against what greedy emits, and that test is what catches
/// the flip.
pub fn argmax(values: &[f32]) -> u32 {
    if values.is_empty() {
        return 0;
    }
    let n = values.len();
    let mut best = [(0usize, f32::NEG_INFINITY); 4];
    for (l, b) in best.iter_mut().enumerate() {
        b.0 = l.min(n - 1);
    }
    let mut i = 0;
    while i + 4 <= n {
        for l in 0..4 {
            let v = values[i + l];
            if v >= best[l].1 {
                best[l] = (i + l, v);
            }
        }
        i += 4;
    }
    let mut bi = best[0].0;
    let mut bv = best[0].1;
    for b in &best[1..] {
        if b.1 > bv || (b.1 == bv && b.0 > bi) {
            bi = b.0;
            bv = b.1;
        }
    }
    while i < n {
        if values[i] >= bv {
            bv = values[i];
            bi = i;
        }
        i += 1;
    }
    bi as u32
}

fn softmax_inplace(logits: &mut [f32]) {
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in logits.iter_mut() {
            *v /= sum;
        }
    }
}

/// Below this length the pool's dispatch costs more than the pass.
const PAR_MIN: usize = 1 << 14;

/// Elementwise `buf[i] = f(buf[i])` over the pool (serial without one, or
/// for short buffers). Each output depends on its own input alone, so the
/// chunking cannot change a single bit.
fn par_map(pool: Option<&crate::pool::Pool>, buf: &mut [f32], f: &(dyn Fn(f32) -> f32 + Sync)) {
    match pool {
        Some(p) if buf.len() >= PAR_MIN => {
            let out = crate::pool::SendMut::new(buf.as_mut_ptr());
            p.run_rows(buf.len(), &move |s, e| {
                for i in s..e {
                    // SAFETY: ranges from run_rows are disjoint and the
                    // buffer outlives the (joined) dispatch.
                    unsafe {
                        let q = out.at(i);
                        *q = f(*q);
                    }
                }
            });
        }
        _ => {
            for v in buf.iter_mut() {
                *v = f(*v);
            }
        }
    }
}

/// `fold(init, f32::max)` over the pool. Max is order-free on non-NaN
/// input, so per-chunk maxima combined give the serial fold's answer.
fn par_max(pool: Option<&crate::pool::Pool>, buf: &[f32], init: f32) -> f32 {
    match pool {
        Some(p) if buf.len() >= PAR_MIN => {
            let m = std::sync::Mutex::new(init);
            p.run_rows(buf.len(), &|s, e| {
                let local = buf[s..e].iter().cloned().fold(init, f32::max);
                let mut g = m.lock().unwrap();
                *g = g.max(local);
            });
            m.into_inner().unwrap()
        }
        _ => buf.iter().cloned().fold(init, f32::max),
    }
}

/// `softmax_inplace` with the exp and the normalisation spread over the
/// pool. The max is order-free, the exp is elementwise, and the SUM stays
/// a sequential index-order fold — exactly the serial loop's accumulation
/// — so the probabilities are bit-identical.
fn softmax_inplace_pool(pool: Option<&crate::pool::Pool>, logits: &mut [f32]) {
    if pool.is_none() || logits.len() < PAR_MIN {
        return softmax_inplace(logits);
    }
    let max_val = par_max(pool, logits, f32::NEG_INFINITY);
    par_map(pool, logits, &move |v| (v - max_val).exp());
    let sum: f32 = logits.iter().sum();
    if sum > 0.0 {
        par_map(pool, logits, &move |v| v / sum);
    }
}

/// The k-th largest value of `probs` (k ≥ 1, k ≤ len), by the same
/// descending `partial_cmp` order `select_nth_unstable_by` used — one
/// streaming pass with a k-slot min-heap instead of a whole-vocab copy
/// and partition. Values, not indices, so ties give the same threshold.
fn kth_largest(probs: &[f32], k: usize) -> f32 {
    use std::cmp::Ordering;
    // Min-heap on the k largest seen so far: `heap[0]` is the smallest of
    // them, i.e. the running k-th largest.
    let mut heap: Vec<f32> = Vec::with_capacity(k);
    let desc = |a: f32, b: f32| b.partial_cmp(&a).unwrap_or(Ordering::Equal);
    let sift_down = |h: &mut [f32], mut i: usize| {
        let n = h.len();
        loop {
            let (l, r) = (2 * i + 1, 2 * i + 2);
            let mut m = i;
            // child "smaller" in the descending order = later in it
            if l < n && desc(h[l], h[m]) == Ordering::Greater {
                m = l;
            }
            if r < n && desc(h[r], h[m]) == Ordering::Greater {
                m = r;
            }
            if m == i {
                break;
            }
            h.swap(i, m);
            i = m;
        }
    };
    let sift_up = |h: &mut [f32], mut i: usize| {
        while i > 0 {
            let parent = (i - 1) / 2;
            if desc(h[i], h[parent]) == Ordering::Greater {
                h.swap(i, parent);
                i = parent;
            } else {
                break;
            }
        }
    };
    for &v in probs {
        if heap.len() < k {
            heap.push(v);
            let n = heap.len();
            sift_up(&mut heap, n - 1);
        } else if desc(v, heap[0]) == Ordering::Less {
            // v is larger than the current k-th largest: replace it.
            heap[0] = v;
            sift_down(&mut heap, 0);
        }
    }
    heap[0]
}

/// `apply_top_k` without the second vocab-sized copy: the threshold is
/// the k-th largest value from one streaming pass, the zeroing is an
/// elementwise pass over the pool. Same kept set, same values.
fn apply_top_k_pool(pool: Option<&crate::pool::Pool>, probs: &mut [f32], k: usize) {
    if k == 0 || k >= probs.len() {
        return;
    }
    let threshold = kth_largest(probs, k);
    par_map(pool, probs, &move |p| if p < threshold { 0.0 } else { p });
}

/// Top-1 probability of `id` under a softmax at temperature `temp` — the
/// per-token confidence — with the exp pass over the pool and the sum
/// sequential in index order (bit-identical to the serial fold). Uses
/// the scratch's partition buffer, idle now that top-k streams.
pub fn top1_prob_pool(
    pool: Option<&crate::pool::Pool>,
    scratch: &mut SamplerScratch,
    logits: &[f32],
    id: u32,
    temp: f32,
) -> f32 {
    let pool = if logits.len() <= SAMPLER_SERIAL_MAX { None } else { pool };
    let t = if temp > 1e-3 { temp } else { 1.0 };
    let max = par_max(pool, logits, f32::NEG_INFINITY);
    let sum = par_sum_exp(pool, logits, max, t, &mut scratch.sum_parts);
    if sum > 0.0 {
        (((logits[id as usize] - max) / t).exp()) / sum
    } else {
        0.0
    }
}

fn apply_repetition_penalty(
    logits: &mut [f32],
    past_tokens: &[u32],
    penalty: f32,
    scratch: &mut SamplerScratch,
) {
    let epoch = scratch.begin_seen(logits.len());
    for &tok in past_tokens {
        let idx = tok as usize;
        if idx < logits.len() && scratch.seen_epoch[idx] != epoch {
            scratch.seen_epoch[idx] = epoch;
            if logits[idx] > 0.0 {
                logits[idx] /= penalty;
            } else {
                logits[idx] *= penalty;
            }
        }
    }
}

/// Keep the k highest-probability tokens (plus exact ties at the
/// threshold), zero the rest. Selection, not a full vocab sort — the
/// old double `sort_by` over ~150k probs was ~1ms of pure per-token
/// overhead (roadmap §3 P0).
fn apply_top_k(probs: &mut [f32], k: usize, sel: &mut Vec<f32>) {
    if k == 0 || k >= probs.len() {
        return;
    }
    // `select_nth_unstable` permutes, so the partition needs its own
    // buffer — but not a FRESH one each token.
    sel.clear();
    sel.extend_from_slice(probs);
    // k-th largest = (k-1)-th index in a descending partition.
    let (_, kth, _) = sel.select_nth_unstable_by(k - 1, |a, b| {
        b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal)
    });
    let threshold = *kth;
    for p in probs.iter_mut() {
        if *p < threshold {
            *p = 0.0;
        }
    }
}

/// Nucleus: keep the smallest prefix of tokens whose cumulative
/// probability reaches top_p. Only surviving (non-zero) candidates are
/// sorted — after top-k that is ≤ k elements, not the whole vocab; the
/// kept set is marked in-place instead of a per-token HashSet.
fn apply_top_p(probs: &mut [f32], top_p: f32) {
    if apply_top_p_head(probs, top_p) {
        return;
    }
    apply_top_p_full(probs, top_p);
}

/// Top-p from the head of the distribution, without sorting the vocab:
/// partition out the `TOP_P_HEAD` largest probabilities, sort only those,
/// and find the cutoff there. Keeps exactly what `apply_top_p_full` keeps
/// — every probability above the cutoff value, and of those EQUAL to it
/// the lowest indices first (the stable sort's order) — and declines
/// (false, `probs` untouched) when the nucleus does not close inside the
/// head or a tie at the cutoff reaches past it. A 262k vocab with no top-k
/// (Gemma-4 humanizer: top-p 0.95, top-k off) paid a full 262k sort per
/// token on the host: ~40 ms of a ~70 ms token.
const TOP_P_HEAD: usize = 1024;

fn apply_top_p_head(probs: &mut [f32], top_p: f32) -> bool {
    let n = probs.len();
    if n <= TOP_P_HEAD * 4 {
        return false;
    }
    let mut head: Vec<(usize, f32)> = probs
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, p)| p > 0.0)
        .collect();
    if head.len() <= TOP_P_HEAD {
        return false;
    }
    let by_desc = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    };
    head.select_nth_unstable_by(TOP_P_HEAD - 1, by_desc);
    head.truncate(TOP_P_HEAD);
    head.sort_by(by_desc);
    let mut cumsum = 0.0f32;
    let mut cut = None;
    for (i, &(_, prob)) in head.iter().enumerate() {
        cumsum += prob;
        if cumsum >= top_p {
            cut = Some(i);
            break;
        }
    }
    let Some(cut) = cut else {
        return false;
    };
    let v = head[cut].1;
    // How many of the kept entries carry the cutoff value; the full sort
    // keeps exactly that many of the value's lowest indices.
    let keep_eq = head[..=cut].iter().filter(|&&(_, p)| p == v).count();
    // A tie group that spills past the head could hide lower indices the
    // partition left out: the full sort decides then.
    if head[TOP_P_HEAD - 1].1 == v {
        return false;
    }
    let mut eq_seen = 0usize;
    for p in probs.iter_mut() {
        if *p > v {
            continue;
        }
        if *p == v && eq_seen < keep_eq {
            eq_seen += 1;
            continue;
        }
        *p = 0.0;
    }
    true
}

fn apply_top_p_full(probs: &mut [f32], top_p: f32) {
    let mut indexed: Vec<(usize, f32)> = probs
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, p)| p > 0.0)
        .collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut cumsum = 0.0f32;
    let mut cutoff_idx = indexed.len();
    for (i, &(_, prob)) in indexed.iter().enumerate() {
        cumsum += prob;
        if cumsum >= top_p {
            cutoff_idx = i + 1;
            break;
        }
    }

    // Zero the dropped tail directly — indices, not membership tests.
    for &(i, _) in &indexed[cutoff_idx..] {
        probs[i] = 0.0;
    }
}

/// Inverse-CDF sampling with an externally supplied uniform r ∈ [0, 1).
fn categorical_sample(probs: &[f32], r: f32) -> u32 {
    let mut cumsum = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cumsum += p;
        if r < cumsum {
            return i as u32;
        }
    }
    probs.iter().rposition(|&p| p > 0.0).unwrap_or(0) as u32
}

#[cfg(test)]
mod tests {
    /// Draws from a row's largest values and its sum are those from the row, whatever the cut, and a row whose cut lies
    /// deeper than the values reach is given back undrawn.
    #[test]
    fn a_draw_from_the_largest_values_is_the_draw_from_the_row() {
        use super::*;
        let mut rng = SplitMix64::new(11);
        let (mut near, mut far) = (0, 0);
        for round in 0..60u64 {
            let wide = [3.0, 8.0, 20.0][round as usize % 3];
            let row: Vec<f32> = (0..20_000).map(|_| (rng.next_f32().max(1e-9).ln() * -wide).sqrt() * 2.0).collect();
            let barred = [argmax(&row) + 1, 77];
            for (top_k, top_p, min_p) in [(20, 0.95, 0.0), (0, 0.9, 0.0), (50, 1.0, 0.05), (0, 0.8, 0.1)] {
                let cfg = SamplerConfig {
                    temperature: 0.6,
                    top_k,
                    top_p,
                    min_p,
                    repetition_penalty: 1.0,
                    presence_penalty: 0.0,
                    suppress_tokens: barred.to_vec(),
                    ..Default::default()
                };
                assert!(cuts_rows(&cfg));
                let ok = |id: usize| !barred.contains(&(id as u32));
                let lmax = row.iter().enumerate().filter(|c| ok(c.0)).fold(f32::NEG_INFINITY, |m, c| m.max(*c.1));
                let sum = row.iter().enumerate().filter(|c| ok(c.0)).map(|c| ((*c.1 - lmax) as f64 / 0.6).exp()).sum::<f64>() as f32;
                let mut cand: Vec<(u32, f32)> =
                    row.iter().enumerate().filter(|c| ok(c.0) && *c.1 >= lmax - 8.0 * 0.6).map(|(i, &v)| (i as u32, v)).collect();
                let q: Sparse = vec![(3, 0.25), (argmax(&row), 0.75)];
                for beside in [None, Some((&q[..], 3))] {
                    let (mut a, mut b) = (SplitMix64::new(round), SplitMix64::new(round));
                    let (mut sa, mut sb) = (SamplerScratch::default(), SamplerScratch::default());
                    let was = a.clone().next_u64();
                    match sample_top(&mut cand.clone(), lmax, sum, &cfg, beside, &mut a, &mut sa) {
                        None => {
                            assert_eq!(a.next_u64(), was, "a row given back has drawn nothing");
                            far += 1;
                        }
                        Some(t) => {
                            let want = match beside {
                                None => sample_with_scratch_pool(&row, &cfg, &[], &mut b, &mut sb, None),
                                Some((q, d)) => {
                                    sb.alone = true;
                                    sample_beside(&row, &cfg, &[], q, d, &mut b, &mut sb, None)
                                }
                            };
                            assert_eq!(t, want, "round {round} {cfg:?}");
                            near += 1;
                        }
                    }
                }
                cand.clear();
            }
        }
        assert!(near > 100 && far > 0, "{near} drawn, {far} given back");
    }

    /// The same with penalties: put on the row before its largest values are taken, they need no text at the draw.
    #[test]
    fn a_draw_from_a_penalized_rows_values_is_the_draw_from_the_row() {
        use super::*;
        let mut rng = SplitMix64::new(5);
        for round in 0..40u64 {
            let row: Vec<f32> = (0..20_000).map(|_| (rng.next_f32().max(1e-9).ln() * -8.0).sqrt() * 2.0 - 3.0).collect();
            let mut by_size: Vec<u32> = (0..row.len() as u32).collect();
            by_size.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
            // the text: the largest, one twice, a few others
            let text: Vec<u32> = by_size[..3].iter().copied().chain([by_size[1], 9, 4_000, 19_999]).collect();
            let cfg = SamplerConfig {
                temperature: 0.7,
                top_k: 40,
                repetition_penalty: [1.1, 1.0, 1.3][round as usize % 3],
                presence_penalty: [0.0, 0.8][round as usize % 2],
                ..Default::default()
            };
            let mut on = row.clone();
            apply_penalties(&mut on, &cfg, &text, &mut SamplerScratch::default());
            let lmax = on.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum = on.iter().map(|&v| ((v - lmax) as f64 / 0.7).exp()).sum::<f64>() as f32;
            let mut cand: Vec<(u32, f32)> = on.iter().enumerate().filter(|c| *c.1 >= lmax - 8.0 * 0.7).map(|(i, &v)| (i as u32, v)).collect();
            let (mut a, mut b) = (SplitMix64::new(round), SplitMix64::new(round));
            let got = sample_top(&mut cand, lmax, sum, &cfg, None, &mut a, &mut SamplerScratch::default());
            let want = sample_with_scratch_pool(&row, &cfg, &text, &mut b, &mut SamplerScratch::default(), None);
            assert_eq!(got, Some(want), "round {round} {cfg:?}");
        }
    }

    #[test]
    fn the_quick_choice_of_the_largest_is_the_slow_one() {
        let pool = crate::pool::Pool::new(3);
        let mut rng = super::SplitMix64::new(7);
        let (mut near, mut parts) = (4.0f32, Vec::new());
        for round in 0..40 {
            let wide = if round % 3 == 0 { 30.0 } else { 6.0 };
            let mut row: Vec<f32> = (0..70_000 + round * 7).map(|_| (rng.next_f32().max(1e-9).ln() * -wide).sqrt()).collect();
            if round % 4 == 1 {
                // values that meet at the k-th place
                row.iter_mut().for_each(|x| *x = (*x * 200.0).round() / 200.0);
            }
            if round % 5 == 2 {
                row[100..300].fill(f32::NEG_INFINITY);
            }
            for (k, pool) in [(256, Some(&pool)), (20, Some(&pool)), (256, None)] {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                super::par_topk(pool, &row, k, &mut a, &mut parts);
                if super::near_topk(pool, &row, k, &mut b, &mut parts, &mut near) {
                    assert!(a == b, "round {round}, k {k}: {} and {}", a.len(), b.len());
                } else {
                    assert!(a.len() >= k * 4, "round {round}, k {k}: given up at {}", a.len());
                }
            }
        }
        let flat = vec![1.0f32; 70_000];
        assert!(!super::near_topk(None, &flat, 256, &mut Vec::new(), &mut parts, &mut near));
    }

    #[test]
    #[ignore = "a measurement"]
    fn the_quick_choice_takes_less() {
        let pool = crate::pool::Pool::new(7);
        let mut rng = super::SplitMix64::new(7);
        let row: Vec<f32> = (0..131_072).map(|_| (rng.next_f32().max(1e-9).ln() * -8.0).sqrt()).collect();
        let (mut near, mut parts, mut out) = (4.0f32, Vec::new(), Vec::new());
        let t = std::time::Instant::now();
        (0..200).for_each(|_| super::par_topk(Some(&pool), &row, 256, &mut out, &mut parts));
        let slow = t.elapsed();
        let t = std::time::Instant::now();
        (0..200).for_each(|_| assert!(super::near_topk(Some(&pool), &row, 256, &mut out, &mut parts, &mut near)));
        println!("{:.3} ms -> {:.3} ms", slow.as_secs_f64() * 5.0, t.elapsed().as_secs_f64() * 5.0);
    }

    /// The four-lane argmax against the obvious scalar one, including the
    /// tie rule: `max_by` keeps the LAST of several equal maxima, and a
    /// lane split that quietly picked the first would move greedy output on
    /// any model with two equally-likely tokens.
    #[test]
    fn argmax_lanes_match_the_scalar_one_ties_and_all() {
        // The reference IS the old implementation, `max_by` and all — the
        // point is that nothing observable changed, tie rule included.
        let scalar = |v: &[f32]| -> u32 {
            v.iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(0)
        };
        for n in 0..40usize {
            for seed in 0..8u64 {
                let mut r = super::SplitMix64::new(seed * 7 + n as u64);
                // Quantized to few distinct values on purpose: ties are the
                // case the lanes can get wrong and random floats never hit.
                let v: Vec<f32> = (0..n).map(|_| ((r.next_u64() % 5) as f32) - 2.0).collect();
                assert_eq!(super::argmax(&v), scalar(&v), "n={n} seed={seed} {v:?}");
            }
        }
        let flat = vec![f32::NEG_INFINITY; 13];
        assert_eq!(super::argmax(&flat), scalar(&flat));
    }

    use super::*;

    #[test]
    fn exp_lane_is_the_exponential() {
        for i in 0..=88_000 {
            let x = 1.0 - i as f32 * 1e-3;
            let (a, b) = (exp_lane::<{ cfg!(target_arch = "aarch64") }>(x), x.exp());
            assert!((a - b).abs() <= 3e-7 * b, "{x}: {a} against {b}");
        }
    }

    /// A candidate far below the largest value at a low temperature: its share is nothing, not a wrapped exponent.
    #[test]
    fn a_row_alone_at_a_low_temperature() {
        let mut row = vec![0.0f32; 1000];
        (row[0], row[1], row[2]) = (10.0, 9.98, 7.0);
        for (temperature, near) in [(0.01, 0.0), (0.03, 20.0), (0.2, 60.0)] {
            let cfg = SamplerConfig { temperature, top_k: 2, top_p: 0.7, repetition_penalty: 1.0, ..Default::default() };
            for seed in 0..200 {
                let (mut a, mut b) = (SplitMix64::new(seed), SplitMix64::new(seed));
                let want = sample_with_scratch_pool(&row, &cfg, &[], &mut a, &mut SamplerScratch::default(), None);
                let got = sample_with_scratch_pool(&row, &cfg, &[], &mut b, &mut SamplerScratch { alone: true, near, ..Default::default() }, None);
                assert_eq!(want, got, "temperature {temperature}, seed {seed}");
            }
        }
    }

    /// One thread's two passes over a row draw what the usual chain draws, whatever the configuration: the same tokens of
    /// a seed, and the generator left in the same place.
    #[test]
    fn a_row_alone_draws_the_same_tokens() {
        let n = 100_003;
        let pool = crate::pool::Pool::new(5);
        let mut g = SplitMix64::new(11);
        let rows: Vec<Vec<f32>> = (0..7)
            .map(|r| {
                let mut v: Vec<f32> = (0..n).map(|_| (0..4).map(|_| g.next_f32()).sum::<f32>() * 5.0 - 10.0).collect();
                // sharp rows, soft rows, a tie, a flat row, a row of -inf
                (0..40).for_each(|i| v[(i * 2477 + r) % n] = 14.0 - i as f32 * [0.1, 0.4, 2.0][r % 3]);
                match r {
                    4 => (0..9).for_each(|i| v[i * 11_000] = 14.5),
                    5 => v.fill(1.0),
                    6 => v.fill(f32::NEG_INFINITY),
                    _ => {}
                }
                v
            })
            .collect();
        let base = SamplerConfig { temperature: 0.7, top_p: 0.95, top_k: 0, repetition_penalty: 1.0, ..Default::default() };
        let configs = [
            base.clone(),
            SamplerConfig { suppress_tokens: vec![2477, 99_999_999], ..base.clone() },
            SamplerConfig { top_k: 20, top_p: 0.8, presence_penalty: 1.5, ..base.clone() },
            SamplerConfig { top_k: 40, min_p: 0.05, repetition_penalty: 1.1, presence_penalty: 0.3, suppress_tokens: vec![0, 4954], ..base.clone() },
            SamplerConfig { temperature: 0.0, presence_penalty: 1.0, ..base.clone() },
            SamplerConfig { temperature: 0.01, top_k: 2, top_p: 0.7, ..base.clone() },
            SamplerConfig { temperature: 0.1, ..base.clone() },
            SamplerConfig { temperature: 3.0, top_k: 200, top_p: 1.0, ..base.clone() },
        ];
        let past: Vec<u32> = (0..60).map(|i| (i * 2477 % n) as u32).chain([0, 0, 11_000, 5_000_000]).collect();
        for (c, cfg) in configs.iter().enumerate() {
            for seed in 0..30 {
                let (mut a, mut b) = (SplitMix64::new(seed), SplitMix64::new(seed));
                let (mut sa, mut sb) = (SamplerScratch::default(), SamplerScratch { alone: true, ..Default::default() });
                for (r, row) in rows.iter().enumerate() {
                    let past = &past[..past.len() - r];
                    let want = sample_with_scratch_pool(row, cfg, past, &mut a, &mut sa, Some(&pool));
                    let got = sample_with_scratch_pool(row, cfg, past, &mut b, &mut sb, Some(&pool));
                    assert_eq!(want, got, "config {c}, seed {seed}, row {r}");
                    let sharp = r == 1 || r == 2;
                    assert!(!sharp || row_alone(row, cfg, past, &mut sb) == (c != 4), "config {c}, row {r}: left to the chain");
                }
                assert_eq!(a.next_u64(), b.next_u64());
            }
        }
    }

    #[test]
    fn test_argmax() {
        let logits = vec![0.1, 0.5, 0.3, 0.9, 0.2];
        assert_eq!(argmax(&logits), 3);
    }

    #[test]
    fn test_greedy_sampling() {
        let logits = vec![1.0, 5.0, 2.0, 3.0];
        let config = SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let mut rng = SplitMix64::new(1);
        assert_eq!(sample(&logits, &config, &[], &mut rng), 1);
    }

    /// `argmax_penalized` must equal the copy-and-penalize chain's argmax
    /// — same values, same tie rule — with and without the pool.
    #[test]
    fn argmax_penalized_matches_chain_argmax() {
        let pool = crate::pool::Pool::new(3);
        let n = 40_000usize;
        for seed in 0..8u64 {
            let mut r = SplitMix64::new(seed + 3);
            // coarse values so ties happen
            let logits: Vec<f32> = (0..n)
                .map(|_| ((r.next_u64() % 41) as f32 - 20.0) / 4.0)
                .collect();
            let past: Vec<u32> = (0..2000)
                .map(|_| (r.next_u64() % n as u64) as u32)
                .collect();
            for cfg in [
                SamplerConfig {
                    temperature: 0.0,
                    repetition_penalty: 1.1,
                    ..Default::default()
                },
                SamplerConfig {
                    temperature: 0.0,
                    repetition_penalty: 1.0,
                    presence_penalty: 1.5,
                    ..Default::default()
                },
                SamplerConfig {
                    temperature: 0.0,
                    repetition_penalty: 1.3,
                    presence_penalty: 0.7,
                    suppress_tokens: vec![5, 77, 3000],
                    ..Default::default()
                },
            ] {
                let mut s1 = SamplerScratch::default();
                let mut probs = Vec::new();
                chain(&logits, &cfg, &past, &mut s1, None, &mut probs);
                let want = argmax(&probs);
                let mut s2 = SamplerScratch::default();
                let got_serial = argmax_penalized(&logits, &cfg, &past, &mut s2, None);
                let got_pool = argmax_penalized(&logits, &cfg, &past, &mut s2, Some(&pool));
                assert_eq!(want, got_serial, "serial, seed {seed} cfg {cfg:?}");
                assert_eq!(want, got_pool, "pool, seed {seed} cfg {cfg:?}");
            }
        }
    }

    /// The pool chain must sample the SAME token as the serial one on the
    /// same seed — that is the whole contract of the parallel passes.
    #[test]
    fn pool_chain_matches_serial_bit_for_bit() {
        let pool = crate::pool::Pool::new(3);
        let n = 40_000usize; // above PAR_MIN so the pool arm is exercised
        for seed in 0..6u64 {
            let mut r = SplitMix64::new(seed + 11);
            let logits: Vec<f32> = (0..n)
                .map(|i| ((r.next_u64() % 2001) as f32 - 1000.0) / 90.0 + (i % 7) as f32 * 0.01)
                .collect();
            let past: Vec<u32> = (0..500).map(|_| (r.next_u64() % n as u64) as u32).collect();
            for cfg in [
                SamplerConfig::default(),
                SamplerConfig {
                    temperature: 0.7,
                    top_p: 0.8,
                    top_k: 20,
                    min_p: 0.0,
                    presence_penalty: 1.5,
                    repetition_penalty: 1.0,
                    ..Default::default()
                },
                SamplerConfig {
                    temperature: 1.0,
                    top_p: 0.95,
                    top_k: 20,
                    min_p: 0.0,
                    ..Default::default()
                },
                SamplerConfig {
                    temperature: 1.3,
                    top_p: 1.0,
                    top_k: 0,
                    min_p: 0.02,
                    ..Default::default()
                },
            ] {
                let mut s1 = SamplerScratch::default();
                let mut s2 = SamplerScratch::default();
                for step in 0..5u64 {
                    let mut r1 = SplitMix64::new(seed * 100 + step);
                    let mut r2 = r1.clone();
                    let a = sample_with_scratch(&logits, &cfg, &past, &mut r1, &mut s1);
                    let b = sample_with_scratch_pool(
                        &logits,
                        &cfg,
                        &past,
                        &mut r2,
                        &mut s2,
                        Some(&pool),
                    );
                    assert_eq!(a, b, "seed {seed} step {step} cfg {cfg:?}");
                    // and the working copies agree value for value
                    assert_eq!(s1.probs, s2.probs, "probs differ seed {seed} step {step}");
                }
            }
        }
    }

    /// Speculative sampling must reproduce the TARGET distribution however
    /// good or bad the draft is: draw d ~ q, accept with min(1, p/q), else
    /// correct from max(0, p − q). Empirical law over many trials against
    /// p itself, for a sharp draft, a flat draft and a wrong draft.
    #[test]
    fn spec_accept_or_correct_reproduces_the_target() {
        let n = 40usize;
        let mk = |seed: u64, sharp: f32| -> Vec<f32> {
            let mut r = SplitMix64::new(seed);
            let mut v: Vec<f32> = (0..n)
                .map(|_| ((r.next_u64() % 1000) as f32 / 1000.0).powf(sharp))
                .collect();
            // a few exact zeros, like a top-k'd distribution
            for i in 0..n {
                if (i * 7 + seed as usize) % 5 == 0 {
                    v[i] = 0.0;
                }
            }
            let s: f32 = v.iter().sum();
            v.iter().map(|x| x / s).collect()
        };
        let p = mk(3, 3.0);
        for (qi, q) in [mk(3, 3.0), mk(11, 1.0), mk(29, 6.0)]
            .into_iter()
            .enumerate()
        {
            let mut rng = SplitMix64::new(77 + qi as u64);
            let mut counts = vec![0u64; n];
            let mut scratch = Vec::new();
            let trials = 400_000u64;
            for _ in 0..trials {
                let d = categorical_sample(&q, rng.next_f32());
                let t = match spec_accept_or_correct(&p, &q, d, &mut rng, &mut scratch, None) {
                    None => d,
                    Some(c) => c,
                };
                counts[t as usize] += 1;
            }
            let l1: f64 = (0..n)
                .map(|i| (counts[i] as f64 / trials as f64 - p[i] as f64).abs())
                .sum();
            eprintln!("spec q#{qi}: L1(empirical, p) = {l1:.4}");
            assert!(
                l1 < 0.01,
                "q#{qi}: empirical distribution drifted from p, L1 {l1}"
            );
            // and nothing outside p's support was ever emitted
            for i in 0..n {
                if p[i] == 0.0 {
                    assert_eq!(counts[i], 0, "q#{qi}: token {i} outside p emitted");
                }
            }
        }
    }

    /// The sparse chain is the dense chain: same survivor set, same
    /// probabilities (to fp), serial and pooled, with and without
    /// penalties, min-p, top-p — and a seed draws the same token.
    #[test]
    fn sparse_chain_matches_the_dense_chain() {
        let pool = crate::pool::Pool::new(3);
        let n = 40_000usize; // above PAR_MIN: the pooled arms run
        for seed in 0..5u64 {
            let mut r = SplitMix64::new(100 + seed);
            let logits: Vec<f32> = (0..n)
                .map(|_| ((r.next_u64() % 3000) as f32 - 1500.0) / 120.0)
                .collect();
            let past: Vec<u32> = (0..400).map(|_| (r.next_u64() % n as u64) as u32).collect();
            for cfg in [
                SamplerConfig {
                    temperature: 0.7,
                    top_p: 0.8,
                    top_k: 20,
                    min_p: 0.0,
                    presence_penalty: 1.5,
                    repetition_penalty: 1.0,
                    ..Default::default()
                },
                SamplerConfig {
                    temperature: 1.0,
                    top_p: 0.95,
                    top_k: 40,
                    min_p: 0.05,
                    presence_penalty: 0.0,
                    repetition_penalty: 1.1,
                    ..Default::default()
                },
                SamplerConfig {
                    temperature: 0.6,
                    top_p: 1.0,
                    top_k: 3,
                    min_p: 0.0,
                    presence_penalty: 0.0,
                    repetition_penalty: 1.0,
                    suppress_tokens: vec![5, 6, 7],
                    ..Default::default()
                },
            ] {
                assert!(sparse_ok(&cfg));
                let mut sd = SamplerScratch::default();
                let mut dense = Vec::new();
                distribution_into(&logits, &cfg, &past, &mut sd, None, &mut dense);
                for pl in [None, Some(&pool)] {
                    let mut ss = SamplerScratch::default();
                    let mut sp = Vec::new();
                    let ok = sparse_distribution_into(&logits, &cfg, &past, &mut ss, pl, &mut sp);
                    assert!(ok, "seed {seed} cfg {cfg:?}");
                    let dense_nz: Vec<(u32, f32)> = dense
                        .iter()
                        .enumerate()
                        .filter(|&(_, &v)| v > 0.0)
                        .map(|(i, &v)| (i as u32, v))
                        .collect();
                    assert_eq!(
                        dense_nz.len(),
                        sp.len(),
                        "seed {seed} pool {} cfg {cfg:?}: support {:?} vs {:?}",
                        pl.is_some(),
                        dense_nz,
                        sp
                    );
                    for (a, b) in dense_nz.iter().zip(sp.iter()) {
                        assert_eq!(a.0, b.0, "seed {seed} cfg {cfg:?}: ids differ");
                        assert!(
                            (a.1 - b.1).abs() <= 2e-5 * a.1.max(1e-3),
                            "seed {seed} cfg {cfg:?}: prob {} vs {}",
                            a.1,
                            b.1
                        );
                    }
                    // the seed lands on the same token (both walk the ids
                    // in order); allow a boundary rounding miss or two
                    let mut agree = 0usize;
                    let trials = 400usize;
                    for k in 0..trials as u64 {
                        let mut r1 = SplitMix64::new(500 + k);
                        let mut r2 = SplitMix64::new(500 + k);
                        let a = categorical_sample(&dense, r1.next_f32());
                        let b = draw_sparse(&sp, &mut r2);
                        agree += (a == b) as usize;
                    }
                    assert!(
                        agree >= trials - 2,
                        "seed {seed} cfg {cfg:?}: agree {agree}/{trials}"
                    );
                    // and the public entry uses it
                    let mut r1 = SplitMix64::new(9);
                    let mut r2 = SplitMix64::new(9);
                    let a = categorical_sample(&dense, r1.next_f32());
                    let mut s3 = SamplerScratch::default();
                    let b = sample_with_scratch_pool(&logits, &cfg, &past, &mut r2, &mut s3, pl);
                    assert_eq!(a, b, "seed {seed} cfg {cfg:?}: entry draw");
                }
            }
        }
    }

    /// The sparse accept/correct emits the target distribution, like its
    /// dense twin — the same 400k-trial law test over sparse p and q.
    #[test]
    fn spec_accept_or_correct_sparse_reproduces_the_target() {
        let n = 40usize;
        let mk = |seed: u64, sharp: f32| -> Vec<(u32, f32)> {
            let mut r = SplitMix64::new(seed);
            let mut v: Vec<f32> = (0..n)
                .map(|_| ((r.next_u64() % 1000) as f32 / 1000.0).powf(sharp))
                .collect();
            for i in 0..n {
                if (i * 7 + seed as usize) % 5 == 0 {
                    v[i] = 0.0;
                }
            }
            let s: f32 = v.iter().sum();
            v.iter()
                .enumerate()
                .filter(|&(_, &x)| x > 0.0)
                .map(|(i, &x)| (i as u32, x / s))
                .collect()
        };
        let p = mk(3, 3.0);
        for (qi, q) in [mk(3, 3.0), mk(11, 1.0), mk(29, 6.0)]
            .into_iter()
            .enumerate()
        {
            let mut rng = SplitMix64::new(77 + qi as u64);
            let mut counts = vec![0u64; n];
            let mut res = Vec::new();
            let trials = 400_000u64;
            for _ in 0..trials {
                let d = draw_sparse(&q, &mut rng);
                let t = match spec_accept_or_correct_sparse(&p, &q, d, &mut rng, &mut res) {
                    None => d,
                    Some(c) => c,
                };
                counts[t as usize] += 1;
            }
            let l1: f64 = (0..n)
                .map(|i| (counts[i] as f64 / trials as f64 - sparse_get(&p, i as u32) as f64).abs())
                .sum();
            eprintln!("sparse spec q#{qi}: L1(empirical, p) = {l1:.4}");
            assert!(l1 < 0.01, "q#{qi}: drifted, L1 {l1}");
            for i in 0..n {
                if sparse_get(&p, i as u32) == 0.0 {
                    assert_eq!(counts[i], 0, "q#{qi}: token {i} outside p emitted");
                }
            }
        }
    }

    /// `distribution_into` is the sampler's own chain: drawing from it
    /// with the same uniform lands on the same token as `sample_*`.
    #[test]
    fn distribution_matches_the_sampler_draw() {
        let n = 20_000usize;
        let mut r = SplitMix64::new(9);
        let logits: Vec<f32> = (0..n)
            .map(|_| ((r.next_u64() % 3000) as f32 - 1500.0) / 120.0)
            .collect();
        let past: Vec<u32> = (0..300).map(|_| (r.next_u64() % n as u64) as u32).collect();
        for cfg in [
            SamplerConfig::default(),
            SamplerConfig {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                min_p: 0.0,
                presence_penalty: 1.5,
                repetition_penalty: 1.0,
                ..Default::default()
            },
            SamplerConfig {
                temperature: 0.0,
                repetition_penalty: 1.1,
                ..Default::default()
            },
            SamplerConfig {
                temperature: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                ..Default::default()
            },
        ] {
            let mut s1 = SamplerScratch::default();
            let mut s2 = SamplerScratch::default();
            for step in 0..4u64 {
                let mut r1 = SplitMix64::new(step + 1);
                let mut r2 = r1.clone();
                let a = sample_with_scratch(&logits, &cfg, &past, &mut r1, &mut s1);
                let mut dist = Vec::new();
                distribution_into(&logits, &cfg, &past, &mut s2, None, &mut dist);
                assert!(
                    (dist.iter().sum::<f32>() - 1.0).abs() < 1e-3,
                    "not normalized: {}",
                    dist.iter().sum::<f32>()
                );
                let b = if cfg.temperature < 1e-6 {
                    argmax(&dist)
                } else {
                    draw(&dist, &mut r2)
                };
                assert_eq!(a, b, "cfg {cfg:?} step {step}");
            }
        }
    }

    /// The streaming k-th largest against `select_nth_unstable_by` — the
    /// value the old partition returned, ties and zeros included.
    #[test]
    fn kth_largest_equals_select_nth() {
        for seed in 0..20u64 {
            let mut r = SplitMix64::new(seed);
            let n = 50 + (r.next_u64() % 3000) as usize;
            let v: Vec<f32> = (0..n)
                .map(|_| {
                    if r.next_u64() % 3 == 0 {
                        0.0
                    } else {
                        (r.next_u64() % 97) as f32 / 97.0
                    }
                })
                .collect();
            for k in [1usize, 2, 5, 20, 40, n / 2, n - 1] {
                let mut sel = v.clone();
                let (_, kth, _) = sel.select_nth_unstable_by(k - 1, |a, b| {
                    b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal)
                });
                assert_eq!(kth_largest(&v, k), *kth, "seed {seed} k {k}");
            }
        }
    }

    /// The pooled confidence equals the serial formula, bit for bit.
    #[test]
    fn top1_prob_pool_matches_serial() {
        let pool = crate::pool::Pool::new(2);
        let n = 30_000usize;
        let mut r = SplitMix64::new(5);
        let logits: Vec<f32> = (0..n)
            .map(|_| ((r.next_u64() % 1000) as f32) / 37.0)
            .collect();
        let serial = |id: u32, temp: f32| -> f32 {
            let t = if temp > 1e-3 { temp } else { 1.0 };
            let max = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let sum: f32 = logits.iter().map(|&v| ((v - max) / t).exp()).sum();
            (((logits[id as usize] - max) / t).exp()) / sum
        };
        let mut sc = SamplerScratch::default();
        for (id, t) in [(3u32, 1.0f32), (777, 0.7), (29_999, 2.0), (12, 0.0)] {
            let a = serial(id, t);
            let b = top1_prob_pool(Some(&pool), &mut sc, &logits, id, t);
            assert_eq!(a.to_bits(), b.to_bits(), "id {id} t {t}: {a} vs {b}");
        }
    }

    #[test]
    fn test_softmax() {
        let mut logits = vec![1.0, 2.0, 3.0];
        softmax_inplace(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(logits[2] > logits[1] && logits[1] > logits[0]);
    }

    #[test]
    fn test_repetition_penalty() {
        let mut logits = vec![1.0, 2.0, 3.0, 4.0];
        let mut scratch = SamplerScratch::default();
        apply_repetition_penalty(&mut logits, &[1, 3], 2.0, &mut scratch);
        assert_eq!(logits, vec![1.0, 1.0, 3.0, 2.0]);
    }

    #[test]
    fn repetition_penalty_applies_once_per_unique_token() {
        let mut logits = vec![1.0, 4.0, -6.0];
        let mut scratch = SamplerScratch::default();
        apply_repetition_penalty(&mut logits, &[1, 1, 2, 1, 2], 2.0, &mut scratch);
        assert_eq!(logits, vec![1.0, 2.0, -12.0]);
    }

    /// Top-p with top-k off through the capped sparse chain: when the
    /// nucleus closes inside the cap, the support and probabilities are the
    /// dense chain's (top-k 0), as for the sparse chain proper.
    #[test]
    fn nucleus_sparse_matches_the_dense_top_p() {
        let n = 50_000usize;
        let mut closed = 0;
        for seed in 0..8u64 {
            let mut r = SplitMix64::new(500 + seed);
            let logits: Vec<f32> = (0..n)
                .map(|i| {
                    let base = ((r.next_u64() % 3000) as f32 - 1500.0) / 300.0;
                    if i % 997 == 0 { base + 14.0 } else { base }
                })
                .collect();
            let cfg = SamplerConfig {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                ..Default::default()
            };
            assert!(nucleus_sparse_ok(&cfg, n));
            let mut sd = SamplerScratch::default();
            let mut dense = Vec::new();
            distribution_into(&logits, &cfg, &[], &mut sd, None, &mut dense);
            let capped = SamplerConfig { top_k: SPARSE_TOPK_MAX as u32, ..cfg.clone() };
            let mut ss = SamplerScratch::default();
            let mut sp = Vec::new();
            let ok = sparse_distribution_into(&logits, &capped, &[], &mut ss, None, &mut sp);
            if !(ok && ss.sparse_cut) {
                continue;
            }
            closed += 1;
            let dense_nz: Vec<(u32, f32)> = dense
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v > 0.0)
                .map(|(i, &v)| (i as u32, v))
                .collect();
            assert_eq!(dense_nz.len(), sp.len(), "seed {seed}");
            for (a, b) in dense_nz.iter().zip(sp.iter()) {
                assert_eq!(a.0, b.0, "seed {seed}: ids differ");
                assert!((a.1 - b.1).abs() <= 2e-5 * a.1.max(1e-3), "seed {seed}: {} vs {}", a.1, b.1);
            }
        }
        assert!(closed >= 4, "the nucleus closed inside the cap only {closed} times");
    }

    /// The head-only top-p keeps exactly what the full sort keeps, ties at
    /// the cutoff included (few distinct values on purpose).
    #[test]
    fn top_p_head_matches_the_full_sort() {
        for seed in 0..40u64 {
            let mut r = SplitMix64::new(seed);
            let n = 20_000usize;
            let flat = seed % 3 == 0;
            let raw: Vec<f32> = (0..n)
                .map(|i| {
                    let u = r.next_f32();
                    if flat {
                        ((r.next_u64() % 7) as f32) * 0.5
                    } else if i % 97 == 0 {
                        8.0 + 4.0 * u
                    } else {
                        u * 3.0
                    }
                })
                .collect();
            let mut probs = raw.clone();
            softmax_inplace_pool(None, &mut probs);
            for &tp in &[0.5f32, 0.9, 0.95, 0.999] {
                let mut a = probs.clone();
                let mut b = probs.clone();
                apply_top_p(&mut a, tp);
                apply_top_p_full(&mut b, tp);
                assert_eq!(a, b, "seed {seed} top_p {tp}");
            }
        }
    }

    #[test]
    fn file_sampling_defaults_override_only_what_they_set() {
        let none = SamplerConfig::from_provenance(None);
        assert_eq!(none.top_k, SamplerConfig::default().top_k);
        let p = serde_json::json!({"sampling": {
            "temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0,
            "repetition_penalty": 1.0
        }});
        let c = SamplerConfig::from_provenance(Some(&p));
        assert_eq!(
            (c.temperature, c.top_p, c.top_k, c.min_p, c.repetition_penalty),
            (1.0, 0.95, 0, 0.0, 1.0)
        );
        assert_eq!(c.presence_penalty, SamplerConfig::default().presence_penalty);
        assert!(SamplerConfig::file_has_defaults(Some(&p)));
        assert!(!SamplerConfig::file_has_defaults(Some(&serde_json::json!({}))));
    }

    #[test]
    fn top_k_keeps_exactly_k() {
        let mut probs = vec![0.1, 0.4, 0.05, 0.3, 0.15];
        apply_top_k(&mut probs, 2, &mut Vec::new());
        let kept = probs.iter().filter(|&&p| p > 0.0).count();
        assert_eq!(kept, 2, "top-k must keep exactly k (was k+1 in v1)");
        assert!(probs[1] > 0.0 && probs[3] > 0.0);
    }

    #[test]
    fn rng_reaches_full_cdf() {
        // v1 bug: r < 0.233 always, so the CDF tail was unreachable.
        // With uniform probs the LAST index must be sampled sometimes.
        let probs = vec![0.25f32; 4];
        let mut rng = SplitMix64::new(42);
        let mut hits = [0usize; 4];
        for _ in 0..4000 {
            let i = categorical_sample(&probs, rng.next_f32()) as usize;
            hits[i] += 1;
        }
        for (i, &h) in hits.iter().enumerate() {
            assert!(h > 700, "index {i} sampled only {h}/4000 — biased RNG");
        }
    }

    /// A draw beside a drawn draft has the plain sampler's distribution, whatever the draft came from.
    #[test]
    fn a_draw_beside_a_drawn_draft_keeps_the_distribution() {
        let logits: Vec<f32> = (0..24).map(|i| 3.0 * (i as f32 * 0.61).sin()).collect();
        let config = SamplerConfig { temperature: 0.8, top_p: 0.95, top_k: 12, repetition_penalty: 1.0, ..Default::default() };
        // the draft's shares: some of the row's likely ids, one id the sampler never takes
        let never = (0..24u32).min_by(|&a, &b| logits[a as usize].total_cmp(&logits[b as usize])).unwrap();
        let mut q: Vec<(u32, f32)> = (0..24u32).filter(|i| i % 3 == 0 && *i != never).map(|i| (i, 1.0 + i as f32)).chain([(never, 9.0)]).collect();
        q.sort_by_key(|e| e.0);
        let all: f32 = q.iter().map(|e| e.1).sum();
        q.iter_mut().for_each(|e| e.1 /= all);
        const N: usize = 60_000;
        let (mut plain, mut beside, mut kept) = ([0f64; 24], [0f64; 24], 0usize);
        let (mut rng, mut scratch) = (SplitMix64::new(11), SamplerScratch::default());
        for _ in 0..N {
            plain[sample_with_scratch_pool(&logits, &config, &[], &mut rng, &mut scratch, None) as usize] += 1.0;
            let d = draw_sparse(&q, &mut rng);
            let t = sample_beside(&logits, &config, &[], &q, d, &mut rng, &mut scratch, None);
            beside[t as usize] += 1.0;
            kept += usize::from(t == d);
        }
        for i in 0..24 {
            // five standard deviations of the difference of two counts
            let far = 5.0 * (plain[i] + beside[i] + 1.0).sqrt();
            assert!((plain[i] - beside[i]).abs() <= far, "id {i}: {} plain draws, {} beside a draft", plain[i], beside[i]);
        }
        assert_eq!(beside[never as usize], 0.0);
        assert!(kept > N / 20, "a draft held {kept} times of {N}");
    }

    #[test]
    fn same_seed_same_sequence() {
        let logits: Vec<f32> = (0..32).map(|i| (i as f32 * 0.37).sin()).collect();
        let config = SamplerConfig {
            temperature: 1.0,
            seed: Some(7),
            ..Default::default()
        };
        let run = |seed: u64| -> Vec<u32> {
            let mut rng = SplitMix64::new(seed);
            (0..16)
                .map(|_| sample(&logits, &config, &[], &mut rng))
                .collect()
        };
        assert_eq!(run(7), run(7), "same seed must reproduce");
        assert_ne!(run(7), run(8), "different seed must differ");
    }
}

#[cfg(test)]
mod loop_monitor_tests {
    use super::tail_repeats;

    #[test]
    fn tail_repeats_needs_three_short_or_two_long_copies() {
        let short = [1u32, 2, 3, 4];
        let mut ids: Vec<u32> = short.iter().chain(&short).copied().collect();
        assert!(!tail_repeats(&ids), "two copies of a short block are rhetoric");
        ids.extend_from_slice(&short);
        assert!(tail_repeats(&ids));
        let long: Vec<u32> = (0..12).collect();
        let twice: Vec<u32> = long.iter().chain(&long).copied().collect();
        assert!(tail_repeats(&twice));
        let varied: Vec<u32> = (0..200).collect();
        assert!(!tail_repeats(&varied));
        assert_eq!(super::tail_repeat_excess(&twice), Some(12));
        let roles = ["system", "user", "assistant", "user", "assistant", "user"];
        assert_eq!(super::last_turns_start(roles.iter().copied(), 1), 5);
        assert_eq!(super::last_turns_start(roles.iter().copied(), 2), 3);
        assert_eq!(super::last_turns_start(roles.iter().copied(), 9), 0);
    }
}
