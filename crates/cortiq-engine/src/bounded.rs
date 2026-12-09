//! Natively bounded softmax anchor `swa_sink_v1` (Embryo-O1).
//!
//! Contract: `docs/EMBRYO_BOUNDED_ANCHOR.md`. The operator is a TRAINED
//! bounded attention, not a masked full attention: per token `t`
//!
//! ```text
//! window keys:  j ∈ (t − W, t]                (W keys INCLUDING the token)
//! window score: s_j = ( R(t − j) q̂_t ) · k̂_j / √hd
//! sink score:   s_s = q̂_t · k̂ˢ_s / √hd,   s ∈ [0, S)      (NoPE)
//! one softmax over {s_s} ∪ {s_j};   out_t = Σ_s p_s v̂ˢ_s + Σ_j p_j v_j
//! ```
//!
//! The ring stores RAW (unrotated) keys; the query is rotated by the
//! distance `Δ = t − j ∈ [0, W)` through a `[W][rd/2]` cos/sin table.
//! With absolute RoPE `q_rot(t) = R(t) q̂`, `k_rot(j) = R(j) k̂` one has
//! `q_rot(t)·k_rot(j) = q̂ᵀ R(t)ᵀ R(j) k̂ = (R(t−j) q̂)·k̂` (every 2-D block
//! of `R` is a plane rotation, so `R(t)ᵀ R(j) = R(j − t)`), which is why
//! the trainer may keep rotating by absolute positions and only mask,
//! while the served operator never sees an absolute position at all.
//!
//! State per layer: `ring_k, ring_v [kvh][W][hd]` + the insert counter —
//! a record of fixed size derived from the header, identical in prefill,
//! decode and across turns. Nothing here grows with the context.

use crate::qtensor::QTensor;

/// Rows of rollback history kept beside the ring so a speculative reject
/// (`truncate_last`) can restore the slots the rejected tokens overwrote.
/// Bounded by construction; not part of the wire state.
pub const UNDO_DEPTH: usize = 64;

/// Weights of one bounded-anchor layer.
pub struct BoundedWeights {
    pub wq: QTensor,
    pub wk: QTensor,
    pub wv: QTensor,
    pub wo: QTensor,
    /// Trained NoPE sink keys `[kvh][sink][hd]` (weights, not positions).
    pub sink_k: Vec<f32>,
    /// Trained sink values `[kvh][sink][hd]`.
    pub sink_v: Vec<f32>,
    pub sink: usize,
    /// Ring capacity: the widest group window.
    pub window: usize,
    /// `swa_sink_v2`: the exact window of every KV group (`[kvh]`, each
    /// `≤ window`); empty = every group attends to the whole `window` (v1).
    pub group_windows: Vec<usize>,
}

/// Relative-rotation table: `cos/sin[Δ][i] = cos/sin(Δ · inv_freq[i])`
/// for `Δ ∈ [0, W)`, built once per model from the layer's `inv_freq`
/// (same convention as `attention::rope_rotate_scaled`, angles computed
/// in f64 so the table carries only the final f32 rounding).
#[derive(Debug, Clone)]
pub struct BoundedRope {
    pub window: usize,
    /// `rotary_dim / 2`: dims `[0, half)` pair with `[half, 2·half)`;
    /// dims past `2·half` are copied unrotated (partial rotary).
    pub half: usize,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    /// The `half` rotary frequencies (the ring rounding of a key works in
    /// the frame of its absolute position, as the resident graph stores it).
    pub inv_freq: Vec<f32>,
    /// How the ring rows are stored (`CMF_EMBRYO_RING`, read at load).
    pub ring: RingMode,
}

/// How the anchor ring stores a key/value row. `F32` is exact; the other
/// modes are the resident Metal graph's compact storage, which the CPU path
/// reproduces by rounding each row to the same values on insert (the CPU
/// ring stays f32 in memory).
///
/// * `F16` — every value an IEEE half.
/// * `Q8` — 8-bit codes `−127..127`, one f32 scale a row (`amax / 127`).
/// * `Q8kQ4v` — keys as `Q8`; values as 4-bit codes `−7..7`, one f32 scale
///   per 32 values (`amax / 7`).
///
/// A key is rounded in the frame the device stores it in: rotated by its
/// absolute position (`R(pos)·k`), rounded, rotated back. Values carry no
/// rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RingMode {
    #[default]
    F32,
    F16,
    Q8,
    Q8kQ4v,
}

impl RingMode {
    /// `f32` | `f16` | `q8` | `q8k_q4v`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "f32" => Some(Self::F32),
            "f16" => Some(Self::F16),
            "q8" => Some(Self::Q8),
            "q8k_q4v" => Some(Self::Q8kQ4v),
            _ => None,
        }
    }

    /// `CMF_EMBRYO_RING`, unset = `F32`; an unknown value is refused loudly
    /// and keeps `F32`.
    pub fn from_env() -> Self {
        match std::env::var("CMF_EMBRYO_RING") {
            Err(_) => Self::F32,
            Ok(v) => Self::parse(&v).unwrap_or_else(|| {
                tracing::warn!("CMF_EMBRYO_RING={v:?}: expected f32, f16, q8 or q8k_q4v; keeping f32");
                Self::F32
            }),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8 => "q8",
            Self::Q8kQ4v => "q8k_q4v",
        }
    }

    /// The shader's `RQ` define.
    pub fn code(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q8 => 2,
            Self::Q8kQ4v => 3,
        }
    }

    /// Bytes of one layer's ring (K + V, scales included) in this storage,
    /// rounded up to 16: `[kvh][W][hd]` codes per plane, then the K scales
    /// `[kvh][W]` and the V scales (`[kvh][W]` or `[kvh][W][hd/32]`).
    pub fn layer_bytes(self, kv_heads: usize, window: usize, head_dim: usize) -> usize {
        let plane = kv_heads * window * head_dim;
        let rows = kv_heads * window;
        let b = match self {
            Self::F32 => 2 * plane * 4,
            Self::F16 => 2 * plane * 2,
            Self::Q8 => 2 * plane + 2 * rows * 4,
            Self::Q8kQ4v => plane + plane / 2 + rows * 4 + rows * head_dim.div_ceil(32) * 4,
        };
        b.next_multiple_of(16)
    }

    /// Round one key row (`hd` values) in place.
    pub fn round_key(self, x: &mut [f32]) {
        match self {
            Self::F32 => {}
            Self::F16 => round_f16(x),
            Self::Q8 | Self::Q8kQ4v => round_codes(x, 127.0),
        }
    }

    /// Round one value row (`hd` values) in place.
    pub fn round_value(self, x: &mut [f32]) {
        match self {
            Self::F32 => {}
            Self::F16 => round_f16(x),
            Self::Q8 => round_codes(x, 127.0),
            Self::Q8kQ4v => {
                for g in x.chunks_mut(32) {
                    round_codes(g, 7.0);
                }
            }
        }
    }
}

fn round_f16(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = cortiq_core::quant::f16_to_f32(cortiq_core::quant::f32_to_f16(*v));
    }
}

/// Symmetric codes `−levels..levels` with one scale `amax / levels` for
/// the slice (the shader's `ew_ring_commit`: `round(x / s)`, clamped).
fn round_codes(x: &mut [f32], levels: f32) {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    if amax > 0.0 {
        let s = amax / levels;
        for v in x.iter_mut() {
            *v = (*v / s).round().clamp(-levels, levels) * s;
        }
    }
}

impl BoundedRope {
    /// `rope_scale` is the YaRN attention factor the absolute path applies
    /// to BOTH q and k; the relative path rotates only q, so the window
    /// score carries `scale²` (`(s·R(t)q)·(s·R(j)k) = s²·(R(t−j)q)·k`).
    pub fn new(window: usize, inv_freq: &[f32], rope_scale: f32) -> Self {
        let half = inv_freq.len();
        let s2 = (rope_scale as f64) * (rope_scale as f64);
        let mut cos = Vec::with_capacity(window * half);
        let mut sin = Vec::with_capacity(window * half);
        for delta in 0..window {
            for &f in inv_freq {
                let (sn, cs) = ((delta as f64) * (f as f64)).sin_cos();
                cos.push((cs * s2) as f32);
                sin.push((sn * s2) as f32);
            }
        }
        Self {
            window,
            half,
            cos,
            sin,
            inv_freq: inv_freq.to_vec(),
            ring: RingMode::F32,
        }
    }

    /// The same table with `ring` as the ring storage.
    pub fn with_ring(mut self, ring: RingMode) -> Self {
        self.ring = ring;
        self
    }

    /// Round the `[kvh][hd]` key `k` and value `v` of absolute position
    /// `pos` to what `self.ring` stores. Each key row is rotated by
    /// `R(pos)` (the angle `pos · f` in f32, as the device forms it),
    /// rounded, and rotated back, so the CPU ring holds the device's
    /// values up to the rounding of the two rotations.
    pub fn round_row(&self, pos: usize, hd: usize, k: &mut [f32], v: &mut [f32]) {
        if self.ring == RingMode::F32 {
            return;
        }
        let half = self.half;
        let cs: Vec<(f32, f32)> = self.inv_freq[..half]
            .iter()
            .map(|&f| {
                let a = ((pos as f32) * f) as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .collect();
        for row in k.chunks_mut(hd) {
            for (i, &(c, s)) in cs.iter().enumerate() {
                let (x0, x1) = (row[i], row[i + half]);
                row[i] = x0 * c - x1 * s;
                row[i + half] = x0 * s + x1 * c;
            }
            self.ring.round_key(row);
            for (i, &(c, s)) in cs.iter().enumerate() {
                let (r0, r1) = (row[i], row[i + half]);
                row[i] = r0 * c + r1 * s;
                row[i + half] = r1 * c - r0 * s;
            }
        }
        for row in v.chunks_mut(hd) {
            self.ring.round_value(row);
        }
    }

    /// `out = R(Δ) x` (first `2·half` dims rotated, the rest copied).
    #[inline]
    pub fn rotate(&self, delta: usize, x: &[f32], out: &mut [f32]) {
        let half = self.half;
        let c = &self.cos[delta * half..(delta + 1) * half];
        let s = &self.sin[delta * half..(delta + 1) * half];
        for i in 0..half {
            let x0 = x[i];
            let x1 = x[i + half];
            out[i] = x0 * c[i] - x1 * s[i];
            out[i + half] = x0 * s[i] + x1 * c[i];
        }
        let r = 2 * half;
        if x.len() > r {
            out[r..x.len()].copy_from_slice(&x[r..]);
        }
    }
}

/// Bit-for-bit copy of everything the operator mutates (speculation).
#[derive(Debug, Clone)]
pub struct BoundedSnapshot {
    ring_k: Vec<f32>,
    ring_v: Vec<f32>,
    seen: usize,
}

/// Per-layer bounded state: the ring of the last `W` raw keys/values per
/// KV head plus the insert counter. `len = min(seen, W)`, next write slot
/// `head = seen mod W`, and the key of position `j` lives in slot
/// `j mod W` — so no absolute position is ever stored.
#[derive(Debug, Clone)]
pub struct BoundedState {
    pub window: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// `[kvh][W][hd]`, raw (unrotated) keys.
    pub ring_k: Vec<f32>,
    /// `[kvh][W][hd]`.
    pub ring_v: Vec<f32>,
    /// Tokens inserted since the last clear (= the next position).
    pub seen: usize,
    /// Rollback rows: the slot contents each of the last `UNDO_DEPTH`
    /// inserts overwrote (`[UNDO_DEPTH][kvh][hd]` for k and v).
    undo_k: Vec<f32>,
    undo_v: Vec<f32>,
    undo_len: usize,
    undo_head: usize,
}

impl BoundedState {
    pub fn new(num_kv_heads: usize, head_dim: usize, window: usize) -> Self {
        let n = num_kv_heads * window * head_dim;
        let u = UNDO_DEPTH * num_kv_heads * head_dim;
        Self {
            window,
            num_kv_heads,
            head_dim,
            ring_k: vec![0.0; n],
            ring_v: vec![0.0; n],
            seen: 0,
            undo_k: vec![0.0; u],
            undo_v: vec![0.0; u],
            undo_len: 0,
            undo_head: 0,
        }
    }

    /// Filled slots, `min(seen, W)`.
    #[inline]
    pub fn len(&self) -> usize {
        self.seen.min(self.window)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.seen == 0
    }

    /// Next write slot, `seen mod W`.
    #[inline]
    pub fn head(&self) -> usize {
        self.seen % self.window
    }

    /// Bytes of the wire-visible state (ring + counter). The undo rows
    /// are scratch of fixed size and are not state.
    pub fn state_bytes(&self) -> usize {
        (self.ring_k.len() + self.ring_v.len()) * std::mem::size_of::<f32>()
            + std::mem::size_of::<u64>()
    }

    /// Take `src`'s sequence (ring, counter, rollback rows) into this
    /// record's own buffers — the allocation stays, so a device view of it
    /// stays valid. False (nothing written) when the shapes differ.
    pub fn copy_from(&mut self, src: &BoundedState) -> bool {
        if (self.window, self.num_kv_heads, self.head_dim) != (src.window, src.num_kv_heads, src.head_dim)
            || self.ring_k.len() != src.ring_k.len()
            || self.undo_k.len() != src.undo_k.len()
        {
            return false;
        }
        self.ring_k.copy_from_slice(&src.ring_k);
        self.ring_v.copy_from_slice(&src.ring_v);
        self.undo_k.copy_from_slice(&src.undo_k);
        self.undo_v.copy_from_slice(&src.undo_v);
        (self.seen, self.undo_len, self.undo_head) = (src.seen, src.undo_len, src.undo_head);
        true
    }

    /// Zero the record (fresh sequence). Capacity never changes.
    pub fn clear(&mut self) {
        self.ring_k.fill(0.0);
        self.ring_v.fill(0.0);
        self.seen = 0;
        self.undo_len = 0;
        self.undo_head = 0;
    }

    /// Write `k, v` (`[kvh][hd]`, raw) into slot `seen mod W`, saving
    /// the overwritten rows for rollback.
    pub fn insert(&mut self, k: &[f32], v: &[f32]) {
        let (kvh, hd, w) = (self.num_kv_heads, self.head_dim, self.window);
        debug_assert_eq!(k.len(), kvh * hd);
        debug_assert_eq!(v.len(), kvh * hd);
        let slot = self.head();
        let u = self.undo_head;
        for h in 0..kvh {
            let r = (h * w + slot) * hd;
            let uo = (u * kvh + h) * hd;
            self.undo_k[uo..uo + hd].copy_from_slice(&self.ring_k[r..r + hd]);
            self.undo_v[uo..uo + hd].copy_from_slice(&self.ring_v[r..r + hd]);
            self.ring_k[r..r + hd].copy_from_slice(&k[h * hd..(h + 1) * hd]);
            self.ring_v[r..r + hd].copy_from_slice(&v[h * hd..(h + 1) * hd]);
        }
        self.undo_head = (u + 1) % UNDO_DEPTH;
        self.undo_len = (self.undo_len + 1).min(UNDO_DEPTH);
        self.seen += 1;
    }

    /// Undo the last `n` inserts exactly (restores the overwritten slots).
    /// Returns how many were rolled back — fewer than `n` only when the
    /// rollback history (`UNDO_DEPTH`) or the inserted count is shorter.
    pub fn rollback(&mut self, n: usize) -> usize {
        let (kvh, hd, w) = (self.num_kv_heads, self.head_dim, self.window);
        let n = n.min(self.undo_len).min(self.seen);
        for _ in 0..n {
            self.seen -= 1;
            let slot = self.seen % w;
            let u = (self.undo_head + UNDO_DEPTH - 1) % UNDO_DEPTH;
            for h in 0..kvh {
                let r = (h * w + slot) * hd;
                let uo = (u * kvh + h) * hd;
                self.ring_k[r..r + hd].copy_from_slice(&self.undo_k[uo..uo + hd]);
                self.ring_v[r..r + hd].copy_from_slice(&self.undo_v[uo..uo + hd]);
            }
            self.undo_head = u;
            self.undo_len -= 1;
        }
        n
    }

    pub fn snapshot(&self) -> BoundedSnapshot {
        BoundedSnapshot {
            ring_k: self.ring_k.clone(),
            ring_v: self.ring_v.clone(),
            seen: self.seen,
        }
    }

    /// Restore a snapshot taken on THIS state (same geometry). The undo
    /// history is discarded: it described inserts that no longer exist.
    pub fn restore(&mut self, s: &BoundedSnapshot) {
        debug_assert_eq!(s.ring_k.len(), self.ring_k.len());
        self.ring_k.copy_from_slice(&s.ring_k);
        self.ring_v.copy_from_slice(&s.ring_v);
        self.seen = s.seen;
        self.undo_len = 0;
        self.undo_head = 0;
    }

    /// Bit-for-bit equality of the wire-visible state.
    pub fn same_state(&self, other: &BoundedState) -> bool {
        self.window == other.window
            && self.seen == other.seen
            && self.ring_k == other.ring_k
            && self.ring_v == other.ring_v
    }

    /// Attend every Q head of every KV group over `sink ∪ window` and
    /// write `[nh][hd]` into `out`. `q` is `[nh][hd]` RAW (unrotated);
    /// the current token must already be inserted (the window includes
    /// it, matching the trainer's band `col == S + row`).
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        q: &[f32],
        num_heads: usize,
        sink_k: &[f32],
        sink_v: &[f32],
        sink: usize,
        group_windows: &[usize],
        rope: &BoundedRope,
        scale: f32,
        out: &mut [f32],
    ) {
        let (kvh, hd, w) = (self.num_kv_heads, self.head_dim, self.window);
        let nh = num_heads;
        let hpk = nh / kvh.max(1);
        debug_assert_eq!(hpk * kvh, nh);
        debug_assert_eq!(q.len(), nh * hd);
        debug_assert_eq!(out.len(), nh * hd);
        debug_assert_eq!(sink_k.len(), kvh * sink * hd);
        debug_assert_eq!(rope.window, w);
        debug_assert!(group_windows.is_empty() || group_windows.len() == kvh);
        let m = self.len();
        let n = sink + m;
        // keys group g attends to: its own window of the ring (v2), or all
        let mg = |g: usize| group_windows.get(g).map_or(m, |&gw| gw.min(m));
        let head = self.head();
        thread_local! {
            static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            let (scores, qrot) = &mut *s;
            scores.clear();
            scores.resize(nh * n, 0.0);
            qrot.clear();
            qrot.resize(nh * hd, 0.0);
            // Sink scores on the raw query (NoPE).
            for h in 0..nh {
                let g = h / hpk;
                let qh = &q[h * hd..(h + 1) * hd];
                for s in 0..sink {
                    let kr = &sink_k[(g * sink + s) * hd..(g * sink + s + 1) * hd];
                    scores[h * n + s] = crate::attention::dot_f32(qh, kr) * scale;
                }
            }
            // Window scores: Δ = 0 is the token itself; slot(Δ) walks the
            // ring backwards from the last written slot.
            for d in 0..m {
                let slot = (head + w - 1 - d) % w;
                for h in 0..nh {
                    if d >= mg(h / hpk) {
                        continue;
                    }
                    rope.rotate(d, &q[h * hd..(h + 1) * hd], &mut qrot[h * hd..(h + 1) * hd]);
                }
                for h in 0..nh {
                    let g = h / hpk;
                    if d >= mg(g) {
                        continue;
                    }
                    let kr = &self.ring_k[(g * w + slot) * hd..(g * w + slot + 1) * hd];
                    scores[h * n + sink + d] =
                        crate::attention::dot_f32(&qrot[h * hd..(h + 1) * hd], kr) * scale;
                }
            }
            // One softmax per head over sinks ∪ its group's window
            // (attention_head order).
            for h in 0..nh {
                let sc = &mut scores[h * n..h * n + sink + mg(h / hpk)];
                let max = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for v in sc.iter_mut() {
                    *v = (*v - max).exp();
                    sum += *v;
                }
                if sum > 0.0 {
                    for v in sc.iter_mut() {
                        *v /= sum;
                    }
                }
            }
            out.fill(0.0);
            for h in 0..nh {
                let g = h / hpk;
                let oh = &mut out[h * hd..(h + 1) * hd];
                let p = &scores[h * n..(h + 1) * n];
                for s in 0..sink {
                    let vr = &sink_v[(g * sink + s) * hd..(g * sink + s + 1) * hd];
                    if p[s].abs() >= 1e-12 {
                        crate::attention::axpy_f32(oh, vr, p[s]);
                    }
                }
                for d in 0..mg(g) {
                    let slot = (head + w - 1 - d) % w;
                    let vr = &self.ring_v[(g * w + slot) * hd..(g * w + slot + 1) * hd];
                    let pw = p[sink + d];
                    if pw.abs() >= 1e-12 {
                        crate::attention::axpy_f32(oh, vr, pw);
                    }
                }
            }
        });
    }
}

/// Per-token configuration of a bounded layer (geometry + the shared
/// rotation table). No position: the operator has none.
pub struct BoundedAttnCfg<'a> {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub hidden_size: usize,
    /// Score scale (1/√hd unless the arch overrides).
    pub scale: f32,
    pub rope: &'a BoundedRope,
    pub pool: Option<&'a crate::pool::Pool>,
}

/// One position: `q̂ k̂ v = W x`, insert, attend, `W_o`. The cache's
/// `bounded` record must exist (installed from the header at load).
pub fn bounded_attention(
    hidden: &[f32],
    w: &BoundedWeights,
    cache: &mut crate::kv_cache::LayerKvCache,
    cfg: &BoundedAttnCfg,
) -> Vec<f32> {
    let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let mut q = crate::attention::take_buf(nh * hd);
    let mut k = crate::attention::take_buf(nkv * hd);
    let mut v = crate::attention::take_buf(nkv * hd);
    w.wq.matvec(hidden, &mut q, cfg.pool);
    w.wk.matvec(hidden, &mut k, cfg.pool);
    w.wv.matvec(hidden, &mut v, cfg.pool);
    let mut ao = crate::attention::take_buf(nh * hd);
    cache.bounded_step(&q, &k, &v, w, cfg.rope, cfg.scale, nh, &mut ao);
    let mut out = crate::attention::take_buf(cfg.hidden_size);
    w.wo.matvec(&ao, &mut out, cfg.pool);
    crate::attention::recycle_buf(&mut q);
    crate::attention::recycle_buf(&mut k);
    crate::attention::recycle_buf(&mut v);
    crate::attention::recycle_buf(&mut ao);
    out
}

/// A prefill chunk of `b` positions: the projections run as chunk
/// GEMMs (each weight row streams once per chunk), the operator runs
/// per position over ring + chunk — the scores of a position are
/// against at most `S + W` keys whatever the chunk or the context, and
/// the per-position arithmetic is the same code as `bounded_attention`.
pub fn bounded_attention_batch(
    normed_all: &[f32],
    b: usize,
    w: &BoundedWeights,
    cache: &mut crate::kv_cache::LayerKvCache,
    cfg: &BoundedAttnCfg,
) -> Vec<f32> {
    let (nh, nkv, hd, hs) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.hidden_size);
    debug_assert_eq!(normed_all.len(), b * hs);
    let mut q_all = crate::attention::take_buf(b * nh * hd);
    let mut k_all = crate::attention::take_buf(b * nkv * hd);
    let mut v_all = crate::attention::take_buf(b * nkv * hd);
    w.wq.matmat(normed_all, b, &mut q_all, cfg.pool);
    w.wk.matmat(normed_all, b, &mut k_all, cfg.pool);
    w.wv.matmat(normed_all, b, &mut v_all, cfg.pool);
    let mut ao_all = crate::attention::take_buf(b * nh * hd);
    for bi in 0..b {
        let q = &q_all[bi * nh * hd..(bi + 1) * nh * hd];
        let k = &k_all[bi * nkv * hd..(bi + 1) * nkv * hd];
        let v = &v_all[bi * nkv * hd..(bi + 1) * nkv * hd];
        let ao = &mut ao_all[bi * nh * hd..(bi + 1) * nh * hd];
        cache.bounded_step(q, k, v, w, cfg.rope, cfg.scale, nh, ao);
    }
    let mut out = crate::attention::take_buf(b * hs);
    w.wo.matmat(&ao_all, b, &mut out, cfg.pool);
    crate::attention::recycle_buf(&mut q_all);
    crate::attention::recycle_buf(&mut k_all);
    crate::attention::recycle_buf(&mut v_all);
    crate::attention::recycle_buf(&mut ao_all);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(n: usize, salt: u64, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(salt.wrapping_mul(1442695040888963407) ^ 0x9E3779B97F4A7C15);
                let x = (x ^ (x >> 31)).wrapping_mul(0xBF58476D1CE4E5B9);
                (((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32) * scale
            })
            .collect()
    }

    /// `(R(t−j) q)·k == (R(t) q)·(R(j) k)` — the relative table against
    /// the absolute `rope_rotate_scaled` of the full-attention path, so
    /// the sign convention is the runtime's own, not assumed.
    #[test]
    fn ring_mode_sizes_match_the_device_layout() {
        // Embryo-340M: 2 KV heads × W 2048 × hd 128.
        assert_eq!(RingMode::F32.layer_bytes(2, 2048, 128), 4_194_304);
        assert_eq!(RingMode::F16.layer_bytes(2, 2048, 128), 2_097_152);
        assert_eq!(RingMode::Q8.layer_bytes(2, 2048, 128), 1_048_576 + 2 * 4096 * 4);
        assert_eq!(RingMode::Q8kQ4v.layer_bytes(2, 2048, 128), 524_288 + 262_144 + 4096 * 4 + 4096 * 4 * 4);
        for m in [RingMode::F32, RingMode::F16, RingMode::Q8, RingMode::Q8kQ4v] {
            assert_eq!(RingMode::parse(m.name()), Some(m));
        }
        assert_eq!(RingMode::parse("q4"), None);
    }

    #[test]
    fn ring_rounding_keeps_codes_and_scales() {
        let x = synth(128, 5, 3.0);
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let mut q8 = x.clone();
        RingMode::Q8.round_value(&mut q8);
        let s = amax / 127.0;
        for (a, b) in x.iter().zip(&q8) {
            assert!((a - b).abs() <= 0.5 * s * 1.0001, "q8 error {} > s/2", (a - b).abs());
            let code = b / s;
            assert!((code - code.round()).abs() < 1e-3 && code.abs() <= 127.0 + 1e-3);
        }
        let mut q4 = x.clone();
        RingMode::Q8kQ4v.round_value(&mut q4);
        for (g, (xa, xb)) in x.chunks(32).zip(q4.chunks(32)).enumerate() {
            let s = xa.iter().fold(0f32, |m, v| m.max(v.abs())) / 7.0;
            for (a, b) in xa.iter().zip(xb) {
                assert!((a - b).abs() <= 0.5 * s * 1.0001, "group {g}: q4 error {}", (a - b).abs());
            }
        }
        let mut h = x.clone();
        RingMode::F16.round_value(&mut h);
        for (a, b) in x.iter().zip(&h) {
            assert!((a - b).abs() <= a.abs() * 4.9e-4, "f16 error {} at {a}", (a - b).abs());
        }
        let mut z = vec![0.0f32; 64];
        RingMode::Q8.round_key(&mut z);
        assert!(z.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn ring_key_rounds_in_the_rotated_frame() {
        let hd = 64;
        let inv = crate::attention::rope_inv_freq(hd, 10_000.0);
        let rope = BoundedRope::new(128, &inv, 1.0).with_ring(RingMode::Q8);
        let k = synth(2 * hd, 9, 2.0);
        let v = synth(2 * hd, 10, 2.0);
        // F32 leaves the row as it is.
        let (mut k0, mut v0) = (k.clone(), v.clone());
        BoundedRope::new(128, &inv, 1.0).round_row(77, hd, &mut k0, &mut v0);
        assert_eq!((k0.as_slice(), v0.as_slice()), (k.as_slice(), v.as_slice()));
        // R(pos) with the device's angle `pos · f` formed in f32.
        let rot = |x: &[f32], pos: usize| -> Vec<f32> {
            let half = inv.len();
            let mut y = x.to_vec();
            for (i, &f) in inv.iter().enumerate() {
                let a = ((pos as f32) * f) as f64;
                let (c, s) = (a.cos(), a.sin());
                let (x0, x1) = (x[i] as f64, x[i + half] as f64);
                y[i] = (x0 * c - x1 * s) as f32;
                y[i + half] = (x0 * s + x1 * c) as f32;
            }
            y
        };
        for pos in [0usize, 1, 77, 5000, 32767] {
            let (mut kr, mut vr) = (k.clone(), v.clone());
            rope.round_row(pos, hd, &mut kr, &mut vr);
            for h in 0..2 {
                // Rotated by R(pos), the stored key is the q8 rounding of the rotated key.
                let want = rot(&k[h * hd..(h + 1) * hd], pos);
                let got = rot(&kr[h * hd..(h + 1) * hd], pos);
                let mut rounded = want.clone();
                RingMode::Q8.round_key(&mut rounded);
                let s = want.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
                let d = got.iter().zip(&rounded).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(d < 2e-3 * s.max(1e-3) + 1e-5, "pos {pos} head {h}: {d} (scale {s})");
                let mut vv = v[h * hd..(h + 1) * hd].to_vec();
                RingMode::Q8.round_value(&mut vv);
                assert_eq!(&vr[h * hd..(h + 1) * hd], vv.as_slice());
            }
        }
    }

    #[test]
    fn relative_rotation_equals_absolute_pair() {
        let hd = 16;
        let inv = crate::attention::rope_inv_freq(hd, 10_000.0);
        let rope = BoundedRope::new(64, &inv, 1.0);
        for (t, j) in [(0usize, 0usize), (5, 5), (7, 3), (63, 0), (300, 250), (1000, 990)] {
            let q = synth(hd, t as u64 + 1, 1.0);
            let k = synth(hd, j as u64 + 77, 1.0);
            let mut qa = q.clone();
            let mut ka = k.clone();
            crate::attention::rope_rotate_scaled(&mut qa, t, &inv, 1.0);
            crate::attention::rope_rotate_scaled(&mut ka, j, &inv, 1.0);
            let absolute: f64 = qa.iter().zip(&ka).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
            let mut qr = vec![0.0; hd];
            rope.rotate(t - j, &q, &mut qr);
            let relative: f64 = qr.iter().zip(&k).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
            assert!(
                (absolute - relative).abs() < 2e-4,
                "t={t} j={j}: absolute {absolute} vs relative {relative}"
            );
        }
    }

    #[test]
    fn rollback_restores_overwritten_slots_bit_for_bit() {
        let (kvh, hd, w) = (2, 4, 8);
        let mut st = BoundedState::new(kvh, hd, w);
        for p in 0..20 {
            st.insert(&synth(kvh * hd, p, 1.0), &synth(kvh * hd, 100 + p, 1.0));
        }
        let snap = st.snapshot();
        for p in 20..25 {
            st.insert(&synth(kvh * hd, p, 1.0), &synth(kvh * hd, 100 + p, 1.0));
        }
        assert_eq!(st.rollback(5), 5);
        assert!(st.same_state(&{
            let mut s = BoundedState::new(kvh, hd, w);
            s.restore(&snap);
            s
        }));
        assert_eq!(st.seen, 20);
        assert_eq!(st.len(), w);
    }
}
