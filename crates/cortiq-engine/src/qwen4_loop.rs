//! The recurrent-depth adapter of Looped-Qwen4-35B-A3B (a `qwen4_moe` base).
//!
//! The adapter lets the middle layers of the stack (the core, layers
//! `core_start..core_end`) run `T` times per token. One token's forward:
//!
//! 1. the prelude (layers `0..core_start`) once; the hyper state it leaves
//!    is the token's *anchor*;
//! 2. pass 0: the core exactly as the stock model runs it, on the stock
//!    state;
//! 3. every extra pass `p = 1..T-1`: the *entry* module builds the pass's
//!    input from the anchor and the previous pass's exit, then the core runs
//!    again on the pass's own state, a *cross-pass mixer* folding the
//!    previous exit into the running state before each mixer layer;
//! 4. the coda (`core_end..`) once, on the last pass's exit.
//!
//! Here is what belongs to the adapter alone: its sidecar file
//! (`<model stem>.loop.cmf`, architecture [`SIDECAR_ARCH`]), the checks
//! against the base model, the gates folded for the pass count in use, and
//! the two modules as pure functions over flat hyper states
//! (`[stream * hidden + d]`). The pass structure is in
//! `qwen4_exp::forward_token`.
//!
//! Everything is f32 on F32 planes, and the hyper state stays f32; the
//! reductions (a stream's mean of squares, the low-rank dot products)
//! accumulate in f64.

use crate::loader::{Overlay, load_f32};
use cortiq_core::{CmfModel, TensorDtype};
use serde::Deserialize;
use std::path::Path;

/// The architecture name a loop sidecar's header carries.
pub const SIDECAR_ARCH: &str = "qwen4_loop_sidecar";
/// Prefix of every tensor in a loop sidecar; the checkpoint's own name follows.
pub const NAMESPACE: &str = "loop.";
/// The key under the header's `provenance` that holds the loop record.
pub const RECORD_KEY: &str = "loop";
/// The checkpoint format the modules below compute.
pub const FORMAT: &str = "looped-qwen4-exp-v1";
/// Passes of the core per token (an integer >= 1; the CLI's `--loops N`).
pub const ENV_LOOPS: &str = "CMF_QWEN_LOOPS";
/// The cache policy of the extra passes (`per_loop` | `last_loop`; the CLI's `--kv-cache`).
pub const ENV_KV: &str = "CMF_QWEN_LOOP_KV";

/// The constant inside every square root of the loop modules. It is the
/// adapter's own (the checkpoint was trained with it), not the base
/// model's `rms_norm_eps`.
pub(crate) const EPS: f64 = 1e-6;

/// The loop record of a sidecar's header: the checkpoint's `loop_config`,
/// with the facts about its origin beside it. Keys the forward does not
/// read are left in the header.
#[derive(Clone, Debug, Deserialize)]
pub struct LoopRecord {
    /// First layer of the core.
    pub core_start: usize,
    /// One past the core's last layer.
    pub core_end: usize,
    /// The pass count the adapter runs at when none is asked for.
    pub num_passes: usize,
    /// The largest pass count the gate tables have slots for (`max_passes - 1` slots).
    pub max_passes: usize,
    /// The largest pass count seen in training; slots past it hold zeros.
    pub max_trained_passes: usize,
    pub hc_count: usize,
    pub hidden_size: usize,
    pub entry_rank: usize,
    pub mixer_rank: usize,
    /// The layers a cross-pass mixer acts before. A set: a mixer belongs to its layer (its planes carry the
    /// layer's number), so the order of the list says nothing.
    pub mixer_layers: Vec<usize>,
    pub per_pass_conditioning: bool,
    pub s_hat_mode: String,
    pub mixer_source: String,
    pub delta_rms_match: bool,
    pub loop_cd_omega: f64,
    #[serde(default)]
    pub format: Option<String>,
    /// The checkpoint's training step as its JSON gives it (a number, a string, nothing). Only the load line
    /// shows it, so no value of it makes the record unreadable.
    #[serde(default)]
    pub step: serde_json::Value,
}

/// What the loop has to know of the stack it is attached to.
pub(crate) struct Base<'a> {
    pub(crate) hidden: usize,
    pub(crate) hc: usize,
    pub(crate) layers: usize,
    /// The layers that carry a PLE module.
    pub(crate) ple_layers: &'a [usize],
}

impl LoopRecord {
    /// The record a loop sidecar declares.
    pub fn of(side: &CmfModel) -> Result<Self, String> {
        let arch = &side.arch().arch_name;
        if arch != SIDECAR_ARCH {
            return Err(format!("its architecture is {arch}, not a loop sidecar ({SIDECAR_ARCH})"));
        }
        let v = side.header.provenance.as_ref().and_then(|p| p.get(RECORD_KEY)).ok_or("its header has no loop record")?;
        serde_json::from_value(v.clone()).map_err(|e| format!("the loop record of its header: {e}"))
    }

    /// The largest slot index a gate table is read at: slots past the trained
    /// ones hold zeros, so a deeper pass reuses the last trained slot.
    pub fn slot_cap(&self) -> usize {
        self.max_passes.saturating_sub(2).min(self.max_trained_passes.saturating_sub(2))
    }

    /// The gate slots `(p_eff, r_eff)` of extra pass `p` (`1..t`) in a
    /// forward of `t` passes: how many extra passes came before it and how
    /// many remain after it, both capped at [`Self::slot_cap`].
    pub fn slots(&self, p: usize, t: usize) -> (usize, usize) {
        debug_assert!(p >= 1 && p < t);
        let cap = self.slot_cap();
        ((p - 1).min(cap), (t - 1 - p).min(cap))
    }

    /// Refuse a record whose forward is not the one written below, or that
    /// does not fit the base: every other value of these fields is another
    /// function, which would run without a word and give other numbers.
    fn check(&self, base: &Base<'_>) -> Result<(), String> {
        if let Some(f) = self.format.as_deref()
            && f != FORMAT
        {
            return Err(format!("format {f}: the loop reads {FORMAT}"));
        }
        if self.hc_count != base.hc || self.hidden_size != base.hidden {
            return Err(format!(
                "the adapter is for {} streams of {}, the model has {} of {}",
                self.hc_count, self.hidden_size, base.hc, base.hidden
            ));
        }
        if self.core_start == 0 || self.core_start >= self.core_end || self.core_end > base.layers {
            return Err(format!(
                "core {}..{} does not sit inside the model's {} layers behind a prelude",
                self.core_start, self.core_end, base.layers
            ));
        }
        let twice = |i: usize, l: usize| self.mixer_layers[..i].contains(&l);
        if self.mixer_layers.iter().enumerate().any(|(i, &l)| l < self.core_start || l >= self.core_end || twice(i, l)) {
            return Err(format!(
                "mixer layers {:?}: want layers of the core {}..{}, each once",
                self.mixer_layers, self.core_start, self.core_end
            ));
        }
        if self.max_passes < 2 || self.entry_rank == 0 || self.mixer_rank == 0 {
            return Err(format!(
                "max_passes {}, entry rank {}, mixer rank {}: nothing to loop with",
                self.max_passes, self.entry_rank, self.mixer_rank
            ));
        }
        if self.mixer_source != "core_exit" {
            return Err(format!("mixer_source {}: only core_exit is implemented", self.mixer_source));
        }
        if self.s_hat_mode != "rms_match" {
            return Err(format!("s_hat_mode {}: only rms_match is implemented", self.s_hat_mode));
        }
        if !self.delta_rms_match {
            return Err("delta_rms_match is off: only the RMS-matched low-rank terms are implemented".into());
        }
        if !self.per_pass_conditioning {
            return Err("per_pass_conditioning is off: only per-pass gate tables are implemented".into());
        }
        if self.loop_cd_omega != 0.0 {
            return Err(format!(
                "loop_cd_omega {}: LoopCD is not implemented; the adapter runs with omega 0 only",
                self.loop_cd_omega
            ));
        }
        // The extra passes would have to feed a PLE layer of the core its
        // n-gram history once per pass, and the reference gives PLE ids to
        // the prelude alone.
        if let Some(&l) = base.ple_layers.iter().find(|&&l| l >= self.core_start) {
            return Err(format!("the model has a PLE module at layer {l}, at or after the core's start {}", self.core_start));
        }
        Ok(())
    }

    /// The pass count of a run: the one asked for, else the adapter's own.
    fn passes(&self, asked: Asked) -> Result<usize, String> {
        let t = match asked {
            Asked::Passes(n) => n,
            Asked::Default => self.num_passes,
        };
        if t == 0 || t > self.max_passes {
            return Err(format!("{t} passes: this adapter's gate tables take 1 to {}", self.max_passes));
        }
        Ok(t)
    }
}

/// What [`ENV_LOOPS`] asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asked {
    /// Nothing: the adapter's own count when there is an adapter.
    Default,
    Passes(usize),
}

impl Asked {
    fn parse(raw: Option<&str>) -> Result<Self, String> {
        let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::Default);
        };
        if raw.eq_ignore_ascii_case("auto") {
            return Err(format!(
                "{ENV_LOOPS}=auto (--loops auto): a pass count chosen per token is not available for this model yet; give a number"
            ));
        }
        match raw.parse::<usize>() {
            Ok(n) if n >= 1 => Ok(Self::Passes(n)),
            _ => Err(format!("{ENV_LOOPS}={raw}: want an integer >= 1")),
        }
    }
}

/// Where the core layers of the extra passes keep their recurrent state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPolicy {
    /// A state set per pass: pass `p` of a token reads what pass `p` of the
    /// earlier tokens wrote. The function the adapter was trained as.
    PerLoop,
    /// One state set: every pass of a token starts from the state the token
    /// found, and only its last pass's writes stay. Memory does not grow
    /// with the pass count; pass 0 then reads last-pass writes, which is
    /// another function than the trained one.
    LastLoop,
}

impl KvPolicy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "per_loop" => Some(Self::PerLoop),
            "last_loop" => Some(Self::LastLoop),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::PerLoop => "per_loop",
            Self::LastLoop => "last_loop",
        }
    }
}

/// A gate as the checkpoint stores it: a base plane and two tables holding
/// one plane per slot (`[slot][stream * hidden + d]`).
struct GateTab {
    base: Vec<f32>,
    pass: Vec<f32>,
    rem: Vec<f32>,
}

impl GateTab {
    /// `base + pass[p_eff] + rem[r_eff]`, in f32 and in this order.
    fn sum(&self, (pe, re): (usize, usize)) -> Vec<f32> {
        let n = self.base.len();
        let (pt, rt) = (&self.pass[pe * n..(pe + 1) * n], &self.rem[re * n..(re + 1) * n]);
        (0..n).map(|i| self.base[i] + pt[i] + rt[i]).collect()
    }

    fn fold(&self, slots: (usize, usize)) -> Gate {
        Gate::of(&self.sum(slots))
    }
}

/// One gate of one extra pass, folded for the run's pass count.
pub(crate) struct Gate {
    /// `tanh` of the gate sum, `[stream * hidden + d]`.
    pub(crate) tanh: Vec<f32>,
    /// Every element of the sum is exactly zero. Decided on the sum itself:
    /// a module whose gates are all zero hands its input back untouched,
    /// where the computed form would turn `-0.0` into `+0.0` and a
    /// non-finite low-rank term into NaN.
    pub(crate) zero: bool,
}

impl Gate {
    fn of(sum: &[f32]) -> Self {
        Self { tanh: sum.iter().map(|g| g.tanh()).collect(), zero: sum.iter().all(|&g| g == 0.0) }
    }
}

/// The gates of extra pass `p`, in the order of the adapter's mixers.
pub(crate) struct LoopPass {
    /// `(p_eff, r_eff)` the tables were read at.
    pub(crate) slots: (usize, usize),
    /// Entry: the interpolation from the anchor towards the previous exit.
    pub(crate) gs: Gate,
    /// Entry: the low-rank term.
    pub(crate) gm: Gate,
    /// Per mixer: the low-rank term.
    pub(crate) g: Vec<Gate>,
    /// Per mixer: the residual scale of the running state.
    pub(crate) dk: Vec<Gate>,
}

/// The entry module's planes in checkpoint orientation (`y = W x`, rows
/// first): `a` is `[rank, 2 * hc * hidden]` and reads the normalized exit in
/// its first `hc * hidden` columns and the normalized anchor in the rest;
/// `b` is `[hc * hidden, rank]`. The norm weights are stored around zero
/// (the norm multiplies by `1 + w`).
#[derive(Clone, Copy)]
pub(crate) struct EntryW<'a> {
    pub(crate) norm_a: &'a [f32],
    pub(crate) norm_s: &'a [f32],
    pub(crate) a: &'a [f32],
    pub(crate) b: &'a [f32],
    pub(crate) rank: usize,
}

/// A cross-pass mixer's planes: `a` is `[rank, hc * hidden]`, `b` is
/// `[hc * hidden, rank]`, the norm weight is stored around zero.
#[derive(Clone, Copy)]
pub(crate) struct MixW<'a> {
    pub(crate) norm: &'a [f32],
    pub(crate) a: &'a [f32],
    pub(crate) b: &'a [f32],
    pub(crate) rank: usize,
}

struct EntryPlanes {
    norm_a: Vec<f32>,
    norm_s: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    g_state: GateTab,
    g_mix: GateTab,
}

struct MixerPlanes {
    norm: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    gamma: GateTab,
    dkappa: GateTab,
}

struct Mixer {
    norm: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
}

/// A loaded adapter with its gates folded for one pass count. The pass
/// count belongs to the sequence: the gates of a pass depend on how many
/// passes follow it, so state written under one count is not valid under
/// another, and the count is fixed when the stack loads.
pub(crate) struct LoopAdapter {
    rec: LoopRecord,
    passes: usize,
    kv: KvPolicy,
    /// The sidecar's file name, for the load line.
    source: String,
    norm_a: Vec<f32>,
    norm_s: Vec<f32>,
    entry_a: Vec<f32>,
    entry_b: Vec<f32>,
    mixers: Vec<Mixer>,
    /// The mixer acting before core layer `core_start + i`, if any.
    mixer_at: Vec<Option<usize>>,
    /// The gates of passes `1..passes`.
    folded: Vec<LoopPass>,
}

impl LoopAdapter {
    /// The adapter of the model at `main`, when a looped forward is to run:
    /// `Ok(None)` is the stock model (one pass asked for, or nothing asked
    /// and no sidecar). More than one pass without a usable sidecar is an
    /// error, never a stock run under a looped name.
    pub(crate) fn load(main: &CmfModel, base: &Base<'_>) -> Result<Option<Self>, String> {
        Self::load_at(&main.path, base, std::env::var(ENV_LOOPS).ok().as_deref(), std::env::var(ENV_KV).ok().as_deref())
    }

    /// [`Self::load`] with the two settings given instead of read from the environment.
    pub(crate) fn load_at(main: &Path, base: &Base<'_>, loops: Option<&str>, kv: Option<&str>) -> Result<Option<Self>, String> {
        let asked = Asked::parse(loops)?;
        let path = cortiq_core::loop_sidecar_path(main);
        let present = path != main && path.exists();
        match asked {
            Asked::Passes(1) => return Ok(None),
            Asked::Default if !present => return Ok(None),
            Asked::Passes(n) if !present => {
                return Err(format!(
                    "{ENV_LOOPS}={n} (--loops {n}): {n} passes need the loop adapter {}, and there is no such file",
                    path.display()
                ));
            }
            _ => {}
        }
        let kv = match kv.map(str::trim).filter(|v| !v.is_empty()) {
            Some(v) => KvPolicy::parse(v).ok_or_else(|| format!("{ENV_KV}={v}: want per_loop or last_loop"))?,
            None => KvPolicy::PerLoop,
        };
        let source = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let side = CmfModel::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let rec = LoopRecord::of(&side).map_err(|e| format!("{source}: {e}"))?;
        let passes = rec.passes(asked).map_err(|e| format!("{source}: {e}"))?;
        if passes == 1 {
            return Ok(None);
        }
        rec.check(base).map_err(|e| format!("{source}: {e}"))?;
        let (entry, mixers) = read_planes(&side, &rec).map_err(|e| format!("{source}: {e}"))?;
        Ok(Some(Self::assemble(rec, passes, kv, source, entry, mixers)))
    }

    /// Fold every gate for the passes of a `passes`-pass forward and keep
    /// the planes the modules read; the raw gate tables are dropped.
    fn assemble(
        rec: LoopRecord,
        passes: usize,
        kv: KvPolicy,
        source: String,
        entry: EntryPlanes,
        mixers: Vec<MixerPlanes>,
    ) -> Self {
        let folded = (1..passes)
            .map(|p| {
                let slots = rec.slots(p, passes);
                LoopPass {
                    slots,
                    gs: entry.g_state.fold(slots),
                    gm: entry.g_mix.fold(slots),
                    g: mixers.iter().map(|m| m.gamma.fold(slots)).collect(),
                    dk: mixers.iter().map(|m| m.dkappa.fold(slots)).collect(),
                }
            })
            .collect();
        let mut mixer_at = vec![None; rec.core_end - rec.core_start];
        for (m, &l) in rec.mixer_layers.iter().enumerate() {
            mixer_at[l - rec.core_start] = Some(m);
        }
        Self {
            passes,
            kv,
            source,
            norm_a: entry.norm_a,
            norm_s: entry.norm_s,
            entry_a: entry.a,
            entry_b: entry.b,
            mixers: mixers.into_iter().map(|m| Mixer { norm: m.norm, a: m.a, b: m.b }).collect(),
            mixer_at,
            folded,
            rec,
        }
    }

    /// Passes of the core per token (T, at least 2).
    pub(crate) fn passes(&self) -> usize {
        self.passes
    }

    /// The core: `(first layer, one past the last)`.
    pub(crate) fn core(&self) -> (usize, usize) {
        (self.rec.core_start, self.rec.core_end)
    }

    pub(crate) fn kv(&self) -> KvPolicy {
        self.kv
    }

    /// The state set pass `pass` reads and writes: 0 is the stack's own,
    /// `s >= 1` the extra set `s - 1`.
    pub(crate) fn state_set(&self, pass: usize) -> usize {
        match self.kv {
            KvPolicy::PerLoop => pass,
            KvPolicy::LastLoop => 0,
        }
    }

    /// The layers a mixer acts before, in mixer order.
    pub(crate) fn mixer_layers(&self) -> &[usize] {
        &self.rec.mixer_layers
    }

    /// The mixer (its ordinal) that acts before layer `li` in an extra pass.
    pub(crate) fn mixer_at(&self, li: usize) -> Option<usize> {
        li.checked_sub(self.rec.core_start).and_then(|i| self.mixer_at.get(i).copied().flatten())
    }

    pub(crate) fn entry_w(&self) -> EntryW<'_> {
        EntryW {
            norm_a: &self.norm_a,
            norm_s: &self.norm_s,
            a: &self.entry_a,
            b: &self.entry_b,
            rank: self.rec.entry_rank,
        }
    }

    pub(crate) fn mixer_w(&self, m: usize) -> MixW<'_> {
        let x = &self.mixers[m];
        MixW { norm: &x.norm, a: &x.a, b: &x.b, rank: self.rec.mixer_rank }
    }

    /// The folded gates of extra pass `p` (`1..passes`).
    pub(crate) fn pass(&self, p: usize) -> &LoopPass {
        &self.folded[p - 1]
    }

    /// The input of extra pass `p`: `out` from the token's anchor and the
    /// exit of pass `p - 1`.
    pub(crate) fn entry(&self, p: usize, anchor: &[f32], s_prev: &[f32], out: &mut [f32]) {
        let ps = self.pass(p);
        entry(self.rec.hidden_size, self.entry_w(), &ps.gs, &ps.gm, anchor, s_prev, out);
    }

    /// Mixer `m` of extra pass `p` on the running state `x`, with the exit
    /// of pass `p - 1` as its message.
    pub(crate) fn mix(&self, p: usize, m: usize, s_prev: &[f32], x: &mut [f32]) {
        let ps = self.pass(p);
        mix(self.rec.hidden_size, self.mixer_w(m), &ps.g[m], &ps.dk[m], s_prev, x);
    }

    /// The load line: what function this run computes.
    pub(crate) fn describe(&self) -> String {
        let (cs, ce) = self.core();
        let pairs: Vec<String> =
            self.folded.iter().enumerate().map(|(i, ps)| format!("p{} ({},{})", i + 1, ps.slots.0, ps.slots.1)).collect();
        let step = match &self.rec.step {
            serde_json::Value::Null => String::new(),
            serde_json::Value::String(s) => format!(" step {s}"),
            other => format!(" step {other}"),
        };
        format!(
            "qwen4 loop: T={} passes of layers {cs}..{} a token ({}{step}), mixers before layers {:?}, gate slots (p_eff,r_eff) {}, cache {}, LoopCD off",
            self.passes,
            ce - 1,
            self.source,
            self.mixer_layers(),
            pairs.join(" "),
            self.kv.name(),
        )
    }

    /// The pass count is past what the adapter was trained at.
    fn untrained(&self) -> Option<String> {
        (self.passes > self.rec.max_trained_passes).then(|| {
            format!(
                "qwen4 loop: warning: T={} is past the {} passes this adapter was trained at; its gate tables are read at the last trained slots, a combination no training pass used",
                self.passes, self.rec.max_trained_passes
            )
        })
    }

    /// The load line (and the note on an untrained pass count) on stderr,
    /// once for a run of equal loads: a server builds a stack per slot.
    /// `place` is where the passes run and whether drafts do, the caller's
    /// to say.
    pub(crate) fn announce(&self, place: &str) {
        static LAST: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
        let line = format!("{}; {place}", self.describe());
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if *last != line {
            eprintln!("{line}");
            if let Some(w) = self.untrained() {
                eprintln!("{w}");
            }
            *last = line;
        }
    }
}

/// What a run that is one arm of a pass-count comparison is told about the other arm. One pass is the stock
/// model, which a build with a device path puts on the card where one is in use; more passes run on the card
/// under the CUDA backend and under the wgpu one with the per-loop cache, and keep to the host path anywhere
/// else. There the two are the same code only with every op on the host (`CMF_GPU=0` on both runs), and the
/// effect of a second pass is small enough to be lost in a device-against-host difference.
///
/// `looped`: the run has more than one pass. `stock_arm`: one pass was asked for by name beside an adapter.
/// `same_path`: both arms take one path: nothing of this run can go to a card, or the backend in use walks the
/// passes on the card itself.
fn arms_note(looped: bool, stock_arm: bool, same_path: bool) -> Option<&'static str> {
    if same_path {
        None
    } else if looped {
        Some(
            "qwen4 loop: note: this run keeps to the host path, and a one-pass run of this build takes the card where one is in use; the two are the same code only when both set CMF_GPU=0",
        )
    } else if stock_arm {
        Some(
            "qwen4 loop: note: one pass is the stock model, on the card where this build has one in use, and a looped run keeps to the host path; the two are the same code only when both set CMF_GPU=0",
        )
    } else {
        None
    }
}

/// One pass asked for by name while the model at `main` has an adapter beside it: the stock arm of a
/// comparison of pass counts.
fn stock_arm(main: &Path, loops: Option<&str>) -> bool {
    let path = cortiq_core::loop_sidecar_path(main);
    Asked::parse(loops) == Ok(Asked::Passes(1)) && path != main && path.exists()
}

/// [`arms_note`] on stderr for the stack loaded from `main`, once a process. The device frames exist only in a
/// build with the `gpu` feature, and `CMF_GPU=0` (or `off`) keeps such a build on the host. `on_card`: the
/// backend in use runs a looped stack on the card (`qwen4_exp::loop_on_card`).
pub(crate) fn announce_arms(main: &Path, looped: bool, on_card: bool) {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let cards_off = !cfg!(feature = "gpu") || matches!(std::env::var("CMF_GPU").as_deref(), Ok("0" | "off"));
    let stock = !looped && stock_arm(main, std::env::var(ENV_LOOPS).ok().as_deref());
    if let Some(note) = arms_note(looped, stock, cards_off || on_card)
        && !SAID.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        eprintln!("{note}");
    }
}

/// The planes of a sidecar, each with the shape the record implies and in
/// F32: the modules compute on the checkpoint's own values, and a plane in
/// another precision or orientation is another function.
fn read_planes(side: &CmfModel, rec: &LoopRecord) -> Result<(EntryPlanes, Vec<MixerPlanes>), String> {
    let (hc, hidden) = (rec.hc_count, rec.hidden_size);
    let n = hc * hidden;
    let slots = rec.max_passes - 1;
    let plane = |name: &str, shape: &[usize]| -> Result<Vec<f32>, String> {
        let full = format!("{NAMESPACE}{name}");
        let e = side.tensor(&full).ok_or_else(|| format!("tensor {full} is missing"))?;
        if e.dtype != TensorDtype::F32 {
            return Err(format!("tensor {full} is stored as {:?}; the loop reads F32 planes", e.dtype));
        }
        if e.shape != shape {
            return Err(format!("tensor {full} has shape {:?}, the record implies {shape:?}", e.shape));
        }
        load_f32(side, &full, &Overlay::None)
    };
    let gate = |base: &str, pass: &str, rem: &str| -> Result<GateTab, String> {
        Ok(GateTab {
            base: plane(base, &[hc, hidden])?,
            pass: plane(pass, &[slots, hc, hidden])?,
            rem: plane(rem, &[slots, hc, hidden])?,
        })
    };
    let e = "workspace_entry.";
    let entry = EntryPlanes {
        norm_a: plane(&format!("{e}norm_a.weight"), &[hc, hidden])?,
        norm_s: plane(&format!("{e}norm_s.weight"), &[hc, hidden])?,
        a: plane(&format!("{e}entry_a"), &[rec.entry_rank, 2 * n])?,
        b: plane(&format!("{e}entry_b"), &[n, rec.entry_rank])?,
        g_state: gate(&format!("{e}g_state_base"), &format!("{e}g_state_pass"), &format!("{e}g_state_rem"))?,
        g_mix: gate(&format!("{e}g_mix_base"), &format!("{e}g_mix_pass"), &format!("{e}g_mix_rem"))?,
    };
    let mut mixers = Vec::with_capacity(rec.mixer_layers.len());
    for &l in &rec.mixer_layers {
        let m = format!("cross_pass_mixers.{l}.");
        mixers.push(MixerPlanes {
            norm: plane(&format!("{m}norm.weight"), &[hc, hidden])?,
            a: plane(&format!("{m}mix_a"), &[rec.mixer_rank, n])?,
            b: plane(&format!("{m}mix_b"), &[n, rec.mixer_rank])?,
            gamma: gate(&format!("{m}gamma"), &format!("{m}gamma_pass"), &format!("{m}gamma_rem"))?,
            dkappa: gate(&format!("{m}delta_kappa"), &format!("{m}dkappa_pass"), &format!("{m}dkappa_rem"))?,
        });
    }
    // Ten planes of the entry, nine of every mixer. A plane beyond them
    // (a LoRA term, a LoopCD table) is part of some other forward, and
    // running without it would change the function in silence.
    let want = 10 + 9 * mixers.len();
    if side.tensors.len() != want {
        return Err(format!("{} tensors where the loop reads {want}", side.tensors.len()));
    }
    Ok((entry, mixers))
}

/// `sqrt(mean(v^2) + eps)` of one stream.
fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / v.len() as f64 + EPS).sqrt()
}

/// The grouped RMS norm with a `1 + w` weight, stream by stream:
/// `out = x * rsqrt(mean(x^2) + eps) * (1 + w)`.
fn norm_into(x: &[f32], w: &[f32], hidden: usize, out: &mut [f32]) {
    for ((xs, ws), os) in x.chunks_exact(hidden).zip(w.chunks_exact(hidden)).zip(out.chunks_exact_mut(hidden)) {
        let inv = rms(xs).recip() as f32;
        for ((o, &v), &wv) in os.iter_mut().zip(xs).zip(ws) {
            *o = v * inv * (1.0 + wv);
        }
    }
}

/// A row of a plane times `x`, the sum carried in f64 (four running sums,
/// so the order does not depend on the machine or the thread count).
fn dot(w: &[f32], x: &[f32]) -> f32 {
    let mut acc = [0f64; 4];
    let (mut wc, mut xc) = (w.chunks_exact(4), x.chunks_exact(4));
    for (a, b) in (&mut wc).zip(&mut xc) {
        for (sum, (&wv, &xv)) in acc.iter_mut().zip(a.iter().zip(b)) {
            *sum += wv as f64 * xv as f64;
        }
    }
    let tail: f64 = wc.remainder().iter().zip(xc.remainder()).map(|(&a, &b)| a as f64 * b as f64).sum();
    ((acc[0] + acc[1]) + (acc[2] + acc[3]) + tail) as f32
}

/// `out = W x` for a row-major `[out.len(), x.len()]` plane.
fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), out.len() * x.len());
    for (o, row) in out.iter_mut().zip(w.chunks_exact(x.len())) {
        *o = dot(row, x);
    }
}

/// The entry module: the input of an extra pass from the token's anchor
/// `a` and the previous pass's exit `s`, per stream
///
/// ```text
/// na = norm(a; norm_a)      ns = norm(s; norm_s)
/// s_hat = ns * rms(a) / rms(ns)
/// delta = B (A [ns, na])                      (2n -> rank -> n)
/// out = a + tanh(gs) * (s_hat - a) + tanh(gm) * delta * rms(a) / rms(delta)
/// ```
///
/// With both gates exactly zero `out` is `a`, bit for bit.
pub(crate) fn entry(hidden: usize, w: EntryW<'_>, gs: &Gate, gm: &Gate, anchor: &[f32], s_prev: &[f32], out: &mut [f32]) {
    let n = anchor.len();
    debug_assert!(s_prev.len() == n && out.len() == n && n.is_multiple_of(hidden));
    if gs.zero && gm.zero {
        out.copy_from_slice(anchor);
        return;
    }
    // the low-rank map reads the normalized exit first, the normalized anchor second
    let mut cat = vec![0f32; 2 * n];
    {
        let (ns, na) = cat.split_at_mut(n);
        norm_into(s_prev, w.norm_s, hidden, ns);
        norm_into(anchor, w.norm_a, hidden, na);
    }
    let mut low = vec![0f32; w.rank];
    matvec(w.a, &cat, &mut low);
    let mut delta = vec![0f32; n];
    matvec(w.b, &low, &mut delta);
    for s0 in (0..n).step_by(hidden) {
        let r = s0..s0 + hidden;
        let ra = rms(&anchor[r.clone()]);
        let ks = (ra / rms(&cat[r.clone()])) as f32;
        let kd = (ra / rms(&delta[r.clone()])) as f32;
        for i in r {
            let a = anchor[i];
            out[i] = a + gs.tanh[i] * (cat[i] * ks - a) + gm.tanh[i] * (delta[i] * kd);
        }
    }
}

/// A cross-pass mixer: the running state `x` of an extra pass takes in the
/// previous pass's exit `m` before a mixer layer, per stream
///
/// ```text
/// u = norm(m; norm)         d = B (A u)       (n -> rank -> n)
/// x = x + tanh(dk) * x + tanh(g) * d * rms(x) / rms(d)
/// ```
///
/// `rms(x)` is that of the state coming in. With both gates exactly zero
/// `x` is left as it is, bit for bit.
pub(crate) fn mix(hidden: usize, w: MixW<'_>, g: &Gate, dk: &Gate, m: &[f32], x: &mut [f32]) {
    let n = x.len();
    debug_assert!(m.len() == n && n.is_multiple_of(hidden));
    if g.zero && dk.zero {
        return;
    }
    let mut u = vec![0f32; n];
    norm_into(m, w.norm, hidden, &mut u);
    let mut low = vec![0f32; w.rank];
    matvec(w.a, &u, &mut low);
    let mut d = u;
    matvec(w.b, &low, &mut d);
    for s0 in (0..n).step_by(hidden) {
        let r = s0..s0 + hidden;
        let k = (rms(&x[r.clone()]) / rms(&d[r.clone()])) as f32;
        for i in r {
            let v = x[i];
            x[i] = v + dk.tanh[i] * v + g.tanh[i] * (d[i] * k);
        }
    }
}

/// One step of a looped token's walk over a run of the stack's layers
/// ([`LoopAdapter::schedule`]): a layer on a pass's state, or one of the
/// loop's own acts between two layers. Every act but `Layer` reads or writes
/// the whole hyper state, so a backend that leaves a block's inject for the
/// next layer's norm launch lands it before the act.
// the walk and what follows are the device paths' (`gpu_cuda::qwen4`, the wgpu frames through `device_slots`)
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Visit {
    /// Layer `li` (counted from the run's first layer) in pass `pass`; pass 0
    /// is the stock visit.
    Layer { li: usize, pass: usize },
    /// The hyper state entering the core is kept as the token's anchor.
    Anchor,
    /// The core's last layer has run in pass `pass`: the hyper state is that
    /// pass's exit, the message of the pass after it when one follows.
    Exit { pass: usize },
    /// The entry module writes the input of extra pass `pass`.
    Entry { pass: usize },
    /// Mixer `mixer` (its ordinal) acts on the running state of extra pass
    /// `pass` before layer `li`.
    Mix { pass: usize, mixer: usize, li: usize },
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl LoopAdapter {
    /// The walk of one token (or of a chunk, pass by pass) over the layers
    /// `l0..l0 + len` of the stack, which hold the whole core: the layers
    /// before the core once, the anchor, the core once per pass (the entry
    /// before every extra pass, a mixer before its layer in an extra pass,
    /// the exit after the core's last layer), the layers after the core once.
    /// The same order as `qwen4_exp::loop_token` runs on the host.
    pub(crate) fn schedule(&self, l0: usize, len: usize) -> Vec<Visit> {
        let (cs, ce) = self.core();
        debug_assert!(l0 <= cs && ce <= l0 + len);
        let mut walk = Vec::with_capacity(len + 2 + (self.passes - 1) * (ce - cs + self.mixers.len() + 2));
        walk.extend((l0..cs).map(|li| Visit::Layer { li: li - l0, pass: 0 }));
        walk.push(Visit::Anchor);
        for pass in 0..self.passes {
            if pass > 0 {
                walk.push(Visit::Entry { pass });
            }
            for li in cs..ce {
                if pass > 0
                    && let Some(mixer) = self.mixer_at(li)
                {
                    walk.push(Visit::Mix { pass, mixer, li: li - l0 });
                }
                walk.push(Visit::Layer { li: li - l0, pass });
            }
            walk.push(Visit::Exit { pass });
        }
        walk.extend((ce..l0 + len).map(|li| Visit::Layer { li: li - l0, pass: 0 }));
        walk
    }

    /// State sets the core layers keep beside the stack's own: one per
    /// extra pass under the per-loop cache, none under the last-loop one.
    pub(crate) fn extra_sets(&self) -> usize {
        match self.kv {
            KvPolicy::PerLoop => self.passes - 1,
            KvPolicy::LastLoop => 0,
        }
    }

    /// Whether the visit of stack layer `li` in pass `pass` leaves the
    /// layer's recurrent state as it found it: under the last-loop cache,
    /// a core layer in every pass before the token's last. Each pass of the
    /// token then starts from what the token found (`loop_rewind` on the
    /// host) and the last pass's writes alone stay. A layer outside the core
    /// is visited once and always keeps what it wrote.
    pub(crate) fn sets_aside(&self, li: usize, pass: usize) -> bool {
        self.kv == KvPolicy::LastLoop && (self.rec.core_start..self.rec.core_end).contains(&li) && pass + 1 < self.passes
    }

    /// Whether the entry of extra pass `p` hands the anchor back untouched,
    /// and whether mixer `m` of that pass leaves the running state as it is:
    /// both gates of the module exactly zero (the test of [`entry`], [`mix`]).
    pub(crate) fn entry_idle(&self, p: usize) -> bool {
        let ps = self.pass(p);
        ps.gs.zero && ps.gm.zero
    }

    pub(crate) fn mix_idle(&self, p: usize, m: usize) -> bool {
        let ps = self.pass(p);
        ps.g[m].zero && ps.dk[m].zero
    }
}

/// One slot of a looped stack laid out on a device that keeps a layer's
/// recurrent state, caches and cached launches by the layer's place in the
/// token's walk: the layers before the core, the core once per pass, the
/// layers after it. Slot `i` runs stack layer `phys` (its weights, experts,
/// n-gram rows and routing) on a state of its own, which is the per-loop
/// cache: pass `p` of a core layer reads and extends what pass `p` of the
/// earlier tokens left. The flags name what the loop does to the hyper state
/// before the slot's layer runs, in this order: the anchor is kept, the
/// previous pass's exit is kept and the entry module writes the pass's input,
/// a mixer acts on the running state.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DevSlot {
    /// The stack layer this slot runs.
    pub(crate) phys: usize,
    /// The pass of the core the slot belongs to; 0 outside the core.
    pub(crate) pass: usize,
    /// The hyper state entering the slot is the token's anchor.
    pub(crate) anchor: bool,
    /// The hyper state entering the slot is the exit of pass `pass - 1`,
    /// and the slot's layer reads the entry module's output for `pass`.
    pub(crate) entry: bool,
    /// The mixer (its ordinal) that acts before the slot's layer. A mixer
    /// whose gates are all zero leaves the state as it is and is not named:
    /// the slot is then a stock visit of its layer.
    pub(crate) mixer: Option<usize>,
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
impl DevSlot {
    /// Whether the loop reads or writes the hyper state before the slot's
    /// layer: the block the layer before left pending has to be in the
    /// state by then.
    pub(crate) fn acts(&self) -> bool {
        self.anchor || self.entry || self.mixer.is_some()
    }
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
impl LoopAdapter {
    /// The device slots of a stack of `n_layers` layers under this adapter:
    /// the layer visits of [`LoopAdapter::schedule`] in its order, each with
    /// the acts the walk puts in front of it. An exit needs no act of its
    /// own: the state after the core's last layer of a pass is what the next
    /// pass's entry slot finds, and nothing reads the last pass's exit.
    pub(crate) fn device_slots(&self, n_layers: usize) -> Vec<DevSlot> {
        let mut slots = Vec::with_capacity(n_layers + (self.passes - 1) * (self.rec.core_end - self.rec.core_start));
        let (mut anchor, mut entry, mut mixer) = (false, false, None);
        for v in self.schedule(0, n_layers) {
            match v {
                // one pass has no extra pass to start from the anchor
                Visit::Anchor => anchor = self.passes > 1,
                Visit::Exit { .. } => {}
                Visit::Entry { .. } => entry = true,
                Visit::Mix { pass, mixer: m, .. } => mixer = (!self.mix_idle(pass, m)).then_some(m),
                Visit::Layer { li, pass } => {
                    slots.push(DevSlot { phys: li, pass, anchor, entry, mixer });
                    (anchor, entry, mixer) = (false, false, None);
                }
            }
        }
        slots
    }

    /// State slots a device stack holds beyond the stock one: the core's
    /// layers once per extra pass.
    pub(crate) fn extra_slots(&self) -> usize {
        (self.passes - 1) * (self.rec.core_end - self.rec.core_start)
    }
}

/// A stack cut in runs of layers `cut[i]..cut[i + 1]` (one a card): the run
/// that holds the whole core `core.0..core.1`, `None` when the core lies
/// over two runs or more. The anchor, the exits and every pass's state are
/// one card's, so only a run with the whole core can walk the passes.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn core_run(cut: &[usize], core: (usize, usize)) -> Option<usize> {
    cut.windows(2).position(|r| r[0] <= core.0 && core.1 <= r[1])
}

/// The bytes a card keeps free for its attention caches to grow into as a
/// sequence lengthens: `base`, what a stock stack of `stock` caches keeps,
/// scaled to the `stock + extra` caches of a looped one. Every extra pass's
/// cache grows with the positions exactly as the stock ones do.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn grow_reserve(base: u64, stock: usize, extra: usize) -> u64 {
    if stock == 0 || extra == 0 {
        return base;
    }
    (base as u128 * (stock + extra) as u128).div_ceil(stock as u128) as u64
}

/// Made-up adapters over small geometries, for the tests here and those of
/// the stack that runs them.
#[cfg(test)]
pub(crate) mod testkit {
    use super::*;

    /// Deterministic values in `(-scale, scale)`.
    pub(crate) struct Rng(pub(crate) u64);

    impl Rng {
        pub(crate) fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }

        pub(crate) fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    pub(crate) fn record(hc: usize, hidden: usize, core: (usize, usize), mixer_layers: &[usize], rank: usize) -> LoopRecord {
        LoopRecord {
            core_start: core.0,
            core_end: core.1,
            num_passes: 3,
            max_passes: 8,
            max_trained_passes: 3,
            hc_count: hc,
            hidden_size: hidden,
            entry_rank: rank,
            mixer_rank: rank,
            mixer_layers: mixer_layers.to_vec(),
            per_pass_conditioning: true,
            s_hat_mode: "rms_match".into(),
            mixer_source: "core_exit".into(),
            delta_rms_match: true,
            loop_cd_omega: 0.0,
            format: Some(FORMAT.into()),
            step: serde_json::json!(40),
        }
    }

    /// The raw planes of an adapter for `rec`, in sidecar order and with
    /// sidecar names and shapes. `gates` scales every gate plane: 0 gives
    /// the all-zero-gate adapter (exact zeros).
    pub(crate) fn planes(rec: &LoopRecord, gates: f32, seed: u64) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut rng = Rng(seed);
        let (hc, hidden) = (rec.hc_count, rec.hidden_size);
        let n = hc * hidden;
        let slots = rec.max_passes - 1;
        let mut out = Vec::new();
        let mut put = |name: String, shape: Vec<usize>, scale: f32| {
            let len = shape.iter().product();
            let data = if scale == 0.0 { vec![0f32; len] } else { rng.vec(len, scale) };
            out.push((format!("{NAMESPACE}{name}"), shape, data));
        };
        let e = "workspace_entry.";
        put(format!("{e}norm_a.weight"), vec![hc, hidden], 0.1);
        put(format!("{e}norm_s.weight"), vec![hc, hidden], 0.1);
        put(format!("{e}entry_a"), vec![rec.entry_rank, 2 * n], 0.3);
        put(format!("{e}entry_b"), vec![n, rec.entry_rank], 0.3);
        for g in ["g_state", "g_mix"] {
            put(format!("{e}{g}_base"), vec![hc, hidden], gates);
            put(format!("{e}{g}_pass"), vec![slots, hc, hidden], gates);
            put(format!("{e}{g}_rem"), vec![slots, hc, hidden], gates);
        }
        for &l in &rec.mixer_layers {
            let m = format!("cross_pass_mixers.{l}.");
            put(format!("{m}norm.weight"), vec![hc, hidden], 0.1);
            put(format!("{m}mix_a"), vec![rec.mixer_rank, n], 0.3);
            put(format!("{m}mix_b"), vec![n, rec.mixer_rank], 0.3);
            put(format!("{m}gamma"), vec![hc, hidden], gates);
            put(format!("{m}gamma_pass"), vec![slots, hc, hidden], gates);
            put(format!("{m}gamma_rem"), vec![slots, hc, hidden], gates);
            put(format!("{m}delta_kappa"), vec![hc, hidden], gates);
            put(format!("{m}dkappa_pass"), vec![slots, hc, hidden], gates);
            put(format!("{m}dkappa_rem"), vec![slots, hc, hidden], gates);
        }
        out
    }

    /// An adapter over `planes(rec, gates, seed)`, folded for `passes`.
    pub(crate) fn adapter(rec: LoopRecord, passes: usize, kv: KvPolicy, gates: f32, seed: u64) -> LoopAdapter {
        let all = planes(&rec, gates, seed);
        fn tab(next: &mut dyn FnMut() -> Vec<f32>) -> GateTab {
            GateTab { base: next(), pass: next(), rem: next() }
        }
        let mut it = all.into_iter().map(|(_, _, d)| d);
        let mut take = || it.next().expect("a plane");
        let entry = EntryPlanes {
            norm_a: take(),
            norm_s: take(),
            a: take(),
            b: take(),
            g_state: tab(&mut take),
            g_mix: tab(&mut take),
        };
        let mixers = (0..rec.mixer_layers.len())
            .map(|_| MixerPlanes { norm: take(), a: take(), b: take(), gamma: tab(&mut take), dkappa: tab(&mut take) })
            .collect();
        LoopAdapter::assemble(rec, passes, kv, "test.loop.cmf".into(), entry, mixers)
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::{Rng, adapter, planes, record};
    use super::*;
    use cortiq_core::types::{ModelArch, QuantType};
    use cortiq_core::{CMF_VERSION, CmfHeader, TensorSpec};

    const HC: usize = 2;
    const HIDDEN: usize = 8;
    const N: usize = HC * HIDDEN;
    const RANK: usize = 3;

    fn rec() -> LoopRecord {
        record(HC, HIDDEN, (2, 5), &[3], RANK)
    }

    fn base(ple: &[usize]) -> Base<'_> {
        Base { hidden: HIDDEN, hc: HC, layers: 6, ple_layers: ple }
    }

    fn rms64(v: &[f64]) -> f64 {
        (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64 + 1e-6).sqrt()
    }

    /// `x / rms(x) * (1 + w)` per stream, all in f64.
    fn norm64(x: &[f32], w: &[f32]) -> Vec<f64> {
        let mut out = Vec::with_capacity(x.len());
        for (xs, ws) in x.chunks(HIDDEN).zip(w.chunks(HIDDEN)) {
            let xs: Vec<f64> = xs.iter().map(|&v| v as f64).collect();
            let r = rms64(&xs);
            out.extend(xs.iter().zip(ws).map(|(v, &wv)| v / r * (1.0 + wv as f64)));
        }
        out
    }

    fn matvec64(w: &[f32], x: &[f64]) -> Vec<f64> {
        w.chunks(x.len()).map(|row| row.iter().zip(x).map(|(&a, b)| a as f64 * b).sum()).collect()
    }

    /// `src * rms(ref) / rms(src)` per stream.
    fn match64(src: &[f64], reference: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(src.len());
        for (s, r) in src.chunks(HIDDEN).zip(reference.chunks(HIDDEN)) {
            let k = rms64(r) / rms64(s);
            out.extend(s.iter().map(|v| v * k));
        }
        out
    }

    /// The gate of the planes named `base`/`pass`/`rem` at `slots`, by the
    /// definition: tanh of the three planes' sum.
    fn gate64(planes: &[(String, Vec<usize>, Vec<f32>)], base: &str, pass: &str, rem: &str, slots: (usize, usize)) -> Vec<f64> {
        let (b, p, r) = (plane(planes, base), plane(planes, pass), plane(planes, rem));
        (0..N).map(|i| ((b[i] + p[slots.0 * N + i] + r[slots.1 * N + i]) as f64).tanh()).collect()
    }

    fn plane<'a>(planes: &'a [(String, Vec<usize>, Vec<f32>)], name: &str) -> &'a [f32] {
        &planes.iter().find(|p| p.0 == format!("{NAMESPACE}{name}")).unwrap().2
    }

    /// Within 1e-5 of the stream's RMS, element by element.
    fn assert_close(got: &[f32], want: &[f64], what: &str) {
        for (g, w) in got.chunks(HIDDEN).zip(want.chunks(HIDDEN)) {
            let tol = 1e-5 * rms64(w);
            for (i, (&a, &b)) in g.iter().zip(w).enumerate() {
                assert!((a as f64 - b).abs() <= tol, "{what}: element {i}: {a} against {b} (tolerance {tol:e})");
            }
        }
    }

    #[test]
    fn slot_table_for_two_to_eight_passes() {
        let r = rec();
        assert_eq!((r.max_passes, r.max_trained_passes, r.slot_cap()), (8, 3, 1));
        assert_eq!(r.slots(1, 2), (0, 0));
        assert_eq!((r.slots(1, 3), r.slots(2, 3)), ((0, 1), (1, 0)));
        assert_eq!((r.slots(1, 4), r.slots(2, 4), r.slots(3, 4)), ((0, 1), (1, 1), (1, 0)));
        for t in 2..=8usize {
            for p in 1..t {
                // extra passes before this one and after it, each capped at the last trained slot
                let want = ((p - 1).min(1), (t - 1 - p).min(1));
                assert_eq!(r.slots(p, t), want, "T={t} p={p}");
            }
        }
        // an adapter trained deeper keeps more slots apart, up to its tables' size
        let deep = LoopRecord { max_trained_passes: 5, ..rec() };
        assert_eq!(deep.slot_cap(), 3);
        assert_eq!((deep.slots(1, 8), deep.slots(4, 8), deep.slots(7, 8)), ((0, 3), (3, 3), (3, 0)));
        let short = LoopRecord { max_passes: 3, max_trained_passes: 5, ..rec() };
        assert_eq!(short.slot_cap(), 1);
        // one trained pass count below three leaves a single slot
        assert_eq!(LoopRecord { max_trained_passes: 2, ..rec() }.slot_cap(), 0);
    }

    #[test]
    fn gate_folding_takes_base_plus_pass_slot_plus_remaining_slot() {
        // exact in f32, and every (slot, element) cell has a value of its own
        let slots = 7usize;
        let tab = GateTab {
            base: (0..N).map(|i| 64.0 + i as f32).collect(),
            pass: (0..slots * N).map(|j| 0.25 * (1 + j / N) as f32).collect(),
            rem: (0..slots * N).map(|j| 0.015625 * (1 + j / N) as f32).collect(),
        };
        for (pe, re) in [(0, 0), (0, 1), (1, 0), (1, 1), (6, 3)] {
            let sum = tab.sum((pe, re));
            for (i, &g) in sum.iter().enumerate() {
                assert_eq!(g, 64.0 + i as f32 + 0.25 * (pe + 1) as f32 + 0.015625 * (re + 1) as f32, "slots ({pe},{re}) element {i}");
            }
            let folded = tab.fold((pe, re));
            assert!(!folded.zero);
            assert!(folded.tanh.iter().zip(&sum).all(|(t, g)| t.to_bits() == g.tanh().to_bits()));
        }
        // through an adapter: pass 1 of three reads (0,1), pass 2 reads (1,0)
        let r = rec();
        let raw = planes(&r, 0.05, 7);
        let a = adapter(r, 3, KvPolicy::PerLoop, 0.05, 7);
        for (p, slots) in [(1usize, (0usize, 1usize)), (2, (1, 0))] {
            assert_eq!(a.pass(p).slots, slots);
            let e = "workspace_entry.";
            for (gate, base, pass, rem) in [
                (&a.pass(p).gs, format!("{e}g_state_base"), format!("{e}g_state_pass"), format!("{e}g_state_rem")),
                (&a.pass(p).gm, format!("{e}g_mix_base"), format!("{e}g_mix_pass"), format!("{e}g_mix_rem")),
                (&a.pass(p).g[0], "cross_pass_mixers.3.gamma".into(), "cross_pass_mixers.3.gamma_pass".into(), "cross_pass_mixers.3.gamma_rem".into()),
                (&a.pass(p).dk[0], "cross_pass_mixers.3.delta_kappa".into(), "cross_pass_mixers.3.dkappa_pass".into(), "cross_pass_mixers.3.dkappa_rem".into()),
            ] {
                let (b, pt, rt) = (plane(&raw, &base), plane(&raw, &pass), plane(&raw, &rem));
                for i in 0..N {
                    let sum = b[i] + pt[slots.0 * N + i] + rt[slots.1 * N + i];
                    assert_eq!(gate.tanh[i].to_bits(), sum.tanh().to_bits(), "pass {p} {base} element {i}");
                }
                assert!(!gate.zero);
            }
        }
    }

    #[test]
    fn zero_flag_is_decided_on_the_sum_before_the_tanh() {
        assert!(Gate::of(&[0.0, -0.0, 0.0]).zero);
        // tanh of the smallest subnormal is itself, not zero: the sum decides
        assert!(!Gate::of(&[0.0, f32::from_bits(1), 0.0]).zero);
        // planes that cancel are a zero gate, planes that do not are not
        let tab = GateTab { base: vec![0.5, -0.25], pass: vec![-0.5, 0.25], rem: vec![0.0, 0.0] };
        assert!(tab.fold((0, 0)).zero);
        let tab = GateTab { base: vec![0.5, -0.25], pass: vec![-0.5, 0.25], rem: vec![0.0, 1e-30] };
        assert!(!tab.fold((0, 0)).zero);
    }

    #[test]
    fn entry_matches_a_plain_f64_evaluation() {
        let r = rec();
        let raw = planes(&r, 0.4, 11);
        let a = adapter(r.clone(), 3, KvPolicy::PerLoop, 0.4, 11);
        let mut rng = Rng(5);
        // streams of unlike size, as the stack's are
        let anchor: Vec<f32> = (0..N).map(|i| rng.next() * if i < HIDDEN { 20.0 } else { 3.0 }).collect();
        let s_prev: Vec<f32> = (0..N).map(|i| rng.next() * if i < HIDDEN { 25.0 } else { 2.0 }).collect();
        let e = "workspace_entry.";
        for p in 1..3 {
            let slots = r.slots(p, 3);
            let a64: Vec<f64> = anchor.iter().map(|&v| v as f64).collect();
            let na = norm64(&anchor, plane(&raw, &format!("{e}norm_a.weight")));
            let ns = norm64(&s_prev, plane(&raw, &format!("{e}norm_s.weight")));
            let s_hat = match64(&ns, &a64);
            let cat: Vec<f64> = ns.iter().chain(&na).copied().collect();
            let low = matvec64(plane(&raw, &format!("{e}entry_a")), &cat);
            let delta = match64(&matvec64(plane(&raw, &format!("{e}entry_b")), &low), &a64);
            let gs = gate64(&raw, &format!("{e}g_state_base"), &format!("{e}g_state_pass"), &format!("{e}g_state_rem"), slots);
            let gm = gate64(&raw, &format!("{e}g_mix_base"), &format!("{e}g_mix_pass"), &format!("{e}g_mix_rem"), slots);
            let want: Vec<f64> = (0..N).map(|i| a64[i] + gs[i] * (s_hat[i] - a64[i]) + gm[i] * delta[i]).collect();
            let mut got = vec![0f32; N];
            a.entry(p, &anchor, &s_prev, &mut got);
            assert_close(&got, &want, &format!("entry of pass {p}"));
            // the gates are far from zero here: the module moved the state
            assert!(got.iter().zip(&anchor).any(|(g, a)| (g - a).abs() > 0.1));
        }
    }

    #[test]
    fn mixer_matches_a_plain_f64_evaluation() {
        let r = rec();
        let raw = planes(&r, 0.4, 13);
        let a = adapter(r.clone(), 3, KvPolicy::PerLoop, 0.4, 13);
        let mut rng = Rng(9);
        let x0: Vec<f32> = (0..N).map(|i| rng.next() * if i < HIDDEN { 18.0 } else { 4.0 }).collect();
        let m: Vec<f32> = (0..N).map(|i| rng.next() * if i < HIDDEN { 22.0 } else { 1.5 }).collect();
        let mx = "cross_pass_mixers.3.";
        for p in 1..3 {
            let slots = r.slots(p, 3);
            let x64: Vec<f64> = x0.iter().map(|&v| v as f64).collect();
            let u = norm64(&m, plane(&raw, &format!("{mx}norm.weight")));
            let low = matvec64(plane(&raw, &format!("{mx}mix_a")), &u);
            // matched to the state coming in
            let d = match64(&matvec64(plane(&raw, &format!("{mx}mix_b")), &low), &x64);
            let g = gate64(&raw, &format!("{mx}gamma"), &format!("{mx}gamma_pass"), &format!("{mx}gamma_rem"), slots);
            let dk = gate64(&raw, &format!("{mx}delta_kappa"), &format!("{mx}dkappa_pass"), &format!("{mx}dkappa_rem"), slots);
            let want: Vec<f64> = (0..N).map(|i| x64[i] + dk[i] * x64[i] + g[i] * d[i]).collect();
            let mut got = x0.clone();
            a.mix(p, 0, &m, &mut got);
            assert_close(&got, &want, &format!("mixer of pass {p}"));
            assert!(got.iter().zip(&x0).any(|(g, x)| (g - x).abs() > 0.1));
        }
    }

    #[test]
    fn zero_gates_hand_the_inputs_back_bit_for_bit() {
        let a = adapter(rec(), 5, KvPolicy::PerLoop, 0.0, 17);
        let mut rng = Rng(3);
        let mut anchor = rng.vec(N, 10.0);
        // values the computed form would not give back: a negative zero, a subnormal
        anchor[1] = -0.0;
        anchor[2] = f32::from_bits(3);
        // a previous exit whose low-rank term is not finite must not reach the output
        let mut s_prev = rng.vec(N, 10.0);
        s_prev[4] = f32::INFINITY;
        s_prev[9] = f32::NAN;
        for p in 1..5 {
            assert!(a.pass(p).gs.zero && a.pass(p).gm.zero && a.pass(p).g[0].zero && a.pass(p).dk[0].zero);
            let mut out = vec![1f32; N];
            a.entry(p, &anchor, &s_prev, &mut out);
            assert!(out.iter().zip(&anchor).all(|(o, a)| o.to_bits() == a.to_bits()), "entry of pass {p}");
            let mut x = anchor.clone();
            a.mix(p, 0, &s_prev, &mut x);
            assert!(x.iter().zip(&anchor).all(|(o, a)| o.to_bits() == a.to_bits()), "mixer of pass {p}");
        }
        // one gate of a module at zero is not the short-circuit
        let ps = adapter(rec(), 2, KvPolicy::PerLoop, 0.4, 19);
        let zero = Gate::of(&[0.0; N]);
        let mut out = vec![0f32; N];
        entry(HIDDEN, ps.entry_w(), &ps.pass(1).gs, &zero, &anchor, &rng.vec(N, 10.0), &mut out);
        assert!(out.iter().zip(&anchor).any(|(o, a)| o.to_bits() != a.to_bits()));
    }

    #[test]
    fn mixer_table_follows_the_record() {
        let r = record(HC, HIDDEN, (2, 6), &[3, 5], RANK);
        let a = adapter(r, 2, KvPolicy::LastLoop, 0.1, 23);
        assert_eq!(a.core(), (2, 6));
        assert_eq!((0..7).map(|l| a.mixer_at(l)).collect::<Vec<_>>(), [None, None, None, Some(0), None, Some(1), None]);
        assert_eq!(a.mixer_layers(), [3, 5]);
        assert_eq!((a.passes(), a.kv()), (2, KvPolicy::LastLoop));
        // one state set under the last-loop policy, a set per pass otherwise
        assert_eq!((a.state_set(0), a.state_set(1)), (0, 0));
        let b = adapter(rec(), 3, KvPolicy::PerLoop, 0.1, 23);
        assert_eq!((b.state_set(0), b.state_set(1), b.state_set(2)), (0, 1, 2));
    }

    #[test]
    fn pass_count_requests() {
        assert_eq!(Asked::parse(None), Ok(Asked::Default));
        assert_eq!(Asked::parse(Some("  ")), Ok(Asked::Default));
        assert_eq!(Asked::parse(Some("1")), Ok(Asked::Passes(1)));
        assert_eq!(Asked::parse(Some(" 3 ")), Ok(Asked::Passes(3)));
        for bad in ["0", "-1", "2.5", "two"] {
            assert!(Asked::parse(Some(bad)).unwrap_err().contains("integer >= 1"), "{bad}");
        }
        assert!(Asked::parse(Some("auto")).unwrap_err().contains("not available for this model yet"));
        let r = rec();
        assert_eq!(r.passes(Asked::Default), Ok(3));
        assert_eq!(r.passes(Asked::Passes(8)), Ok(8));
        assert!(r.passes(Asked::Passes(9)).unwrap_err().contains("1 to 8"));
        assert_eq!(KvPolicy::parse("per_loop"), Some(KvPolicy::PerLoop));
        assert_eq!(KvPolicy::parse("last_loop"), Some(KvPolicy::LastLoop));
        assert_eq!(KvPolicy::parse("auto"), None);
    }

    #[test]
    fn records_of_another_function_are_refused() {
        assert_eq!(rec().check(&base(&[1])), Ok(()));
        let refused = |r: LoopRecord, ple: &[usize], word: &str| {
            let e = r.check(&base(ple)).unwrap_err();
            assert!(e.contains(word), "{e:?} does not name {word:?}");
        };
        refused(LoopRecord { hidden_size: 16, ..rec() }, &[], "streams");
        refused(LoopRecord { hc_count: 4, ..rec() }, &[], "streams");
        refused(LoopRecord { core_start: 0, ..rec() }, &[], "core");
        refused(LoopRecord { core_end: 7, ..rec() }, &[], "core");
        refused(LoopRecord { core_end: 2, ..rec() }, &[], "core");
        refused(LoopRecord { mixer_layers: vec![5], ..rec() }, &[], "mixer layers");
        refused(LoopRecord { mixer_layers: vec![1], ..rec() }, &[], "mixer layers");
        refused(LoopRecord { mixer_layers: vec![3, 4, 3], ..rec() }, &[], "each once");
        // the list is a set: its order is not part of the function
        assert_eq!(LoopRecord { mixer_layers: vec![4, 3], ..rec() }.check(&base(&[])), Ok(()));
        assert_eq!(LoopRecord { mixer_layers: Vec::new(), ..rec() }.check(&base(&[])), Ok(()));
        refused(LoopRecord { mixer_source: "layer_tap".into(), ..rec() }, &[], "mixer_source");
        refused(LoopRecord { s_hat_mode: "mul_ref_rms".into(), ..rec() }, &[], "s_hat_mode");
        refused(LoopRecord { delta_rms_match: false, ..rec() }, &[], "delta_rms_match");
        refused(LoopRecord { per_pass_conditioning: false, ..rec() }, &[], "per_pass_conditioning");
        refused(LoopRecord { loop_cd_omega: 0.15, ..rec() }, &[], "LoopCD is not implemented");
        refused(LoopRecord { format: Some("looped-qwen4-exp-v0".into()), ..rec() }, &[], "format");
        // a PLE module in the core or the coda; one in the prelude is the base model's own
        refused(rec(), &[2], "PLE");
        refused(rec(), &[1, 5], "PLE");
    }

    #[test]
    fn load_line_names_the_function() {
        let a = adapter(rec(), 3, KvPolicy::PerLoop, 0.1, 29);
        let line = a.describe();
        for part in ["T=3", "layers 2..4", "mixers before layers [3]", "p1 (0,1) p2 (1,0)", "cache per_loop", "LoopCD off", "step 40"] {
            assert!(line.contains(part), "{line:?} lacks {part:?}");
        }
        assert_eq!(a.untrained(), None);
        let deep = adapter(rec(), 4, KvPolicy::LastLoop, 0.1, 29);
        assert!(deep.describe().contains("p1 (0,1) p2 (1,1) p3 (1,0)") && deep.describe().contains("cache last_loop"));
        assert!(deep.untrained().unwrap().contains("T=4 is past the 3 passes"));
        // the step is shown as the checkpoint wrote it, and left out when it wrote none
        let line = |step: serde_json::Value| adapter(LoopRecord { step, ..rec() }, 2, KvPolicy::PerLoop, 0.1, 29).describe();
        assert!(line(serde_json::json!(40.0)).contains("(test.loop.cmf step 40.0)"));
        assert!(line(serde_json::json!("final")).contains("(test.loop.cmf step final)"));
        assert!(line(serde_json::Value::Null).contains("(test.loop.cmf)"));
    }

    #[test]
    fn arms_of_a_comparison_are_told_of_each_other() {
        // a looped run and a one-pass run beside an adapter, on a backend whose card runs one pass only
        assert!(arms_note(true, false, false).unwrap().contains("keeps to the host path"));
        assert!(arms_note(false, true, false).unwrap().contains("one pass is the stock model"));
        for note in [arms_note(true, false, false), arms_note(false, true, false)] {
            assert!(note.unwrap().contains("both set CMF_GPU=0"));
        }
        // a stock run of a model without an adapter is not an arm, and arms on one path (no card at all, or a
        // card that walks the passes) need no note
        assert_eq!(arms_note(false, false, false), None);
        assert_eq!((arms_note(true, false, true), arms_note(false, true, true)), (None, None));

        // the stock arm: one pass by name, and an adapter beside the model
        let (dir, main) = write_sidecar("arms", rec_json(), &rec(), |_| {});
        assert!(stock_arm(&main, Some("1")) && stock_arm(&main, Some(" 1 ")));
        assert!(!stock_arm(&main, None) && !stock_arm(&main, Some("2")) && !stock_arm(&main, Some("auto")));
        assert!(!stock_arm(&dir.join("other.cmf"), Some("1")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A sidecar file for `rec` beside a main file that need not exist;
    /// `edit` may change the tensors before they are written.
    fn write_sidecar(
        tag: &str,
        rec_json: serde_json::Value,
        rec: &LoopRecord,
        edit: impl FnOnce(&mut Vec<TensorSpec>),
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let arch: ModelArch = serde_json::from_value(serde_json::json!({
            "arch_name": SIDECAR_ARCH,
            "hidden_size": rec.hidden_size,
            "intermediate_size": 0,
            "num_layers": 0,
            "num_attention_heads": 1,
            "num_kv_heads": 1,
            "head_dim": 1,
            "vocab_size": 0,
            "layer_types": Vec::<String>::new(),
            "rms_norm_eps": 0.000001,
            "max_position_embeddings": 0,
            "linear_conv_kernel_dim": 0,
            "linear_num_key_heads": 0,
            "linear_num_value_heads": 0,
        }))
        .unwrap();
        let header = CmfHeader {
            format: "cmf".into(),
            version: CMF_VERSION,
            arch,
            quant_type: QuantType::F32,
            provenance: Some(serde_json::json!({ RECORD_KEY: rec_json })),
            tokenizer_config: None,
            section_hashes: None,
            skills: Vec::new(),
            shard: None,
            calibration: None,
            routing: None,
            genome: None,
            lineage: Vec::new(),
            router: None,
            segments: Vec::new(),
        };
        let mut specs: Vec<TensorSpec> = planes(rec, 0.2, 31)
            .into_iter()
            .map(|(name, shape, data)| TensorSpec {
                name,
                dtype: TensorDtype::F32,
                shape,
                data: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            })
            .collect();
        edit(&mut specs);
        let dir = std::env::temp_dir().join(format!("cortiq-qwen4-loop-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let main = dir.join("base-q4tp.cmf");
        CmfModel::write(cortiq_core::loop_sidecar_path(&main), &header, &specs, None, None).unwrap();
        (dir, main)
    }

    fn rec_json() -> serde_json::Value {
        // the checkpoint's `loop_config` shape: keys the forward does not read ride along
        serde_json::json!({
            "core_start": 2, "core_end": 5, "num_passes": 3, "max_passes": 8, "max_trained_passes": 3,
            "hc_count": HC, "hidden_size": HIDDEN, "entry_rank": RANK, "mixer_rank": RANK, "mixer_layers": [3],
            "lora_rank": 16, "lora_alpha": 32.0, "per_pass_conditioning": true, "s_hat_mode": "rms_match",
            "mixer_source": "core_exit", "loop_cd_omega": 0.0, "loop_cd_ref": "first", "loop_cd_rms_match": true,
            "loop_cd_rms_mode": "per_stream", "delta_rms_match": true, "anchor_dropout": 0.2,
            "format": FORMAT, "step": 40, "source_repo": "example/adapter", "source_file": "ckpt_best.safetensors",
            "source_sha256": "00",
        })
    }

    #[test]
    fn sidecar_loads_and_the_pass_count_follows_the_request() {
        let (dir, main) = write_sidecar("ok", rec_json(), &rec(), |_| {});
        let b = base(&[1]);
        let load = |loops: Option<&str>, kv: Option<&str>| LoopAdapter::load_at(&main, &b, loops, kv);
        // nothing asked: the adapter's own count, a state set per pass
        let a = load(None, None).unwrap().expect("an adapter");
        assert_eq!((a.passes(), a.kv(), a.core()), (3, KvPolicy::PerLoop, (2, 5)));
        assert_eq!(a.source, "base-q4tp.loop.cmf");
        // the planes are the file's, in its orientation
        let raw = planes(&rec(), 0.2, 31);
        assert_eq!(a.entry_w().a, plane(&raw, "workspace_entry.entry_a"));
        assert_eq!(a.entry_w().b, plane(&raw, "workspace_entry.entry_b"));
        assert_eq!(a.entry_w().norm_s, plane(&raw, "workspace_entry.norm_s.weight"));
        assert_eq!(a.mixer_w(0).a, plane(&raw, "cross_pass_mixers.3.mix_a"));
        assert_eq!((a.entry_w().a.len(), a.entry_w().b.len(), a.mixer_w(0).b.len()), (RANK * 2 * N, N * RANK, N * RANK));
        // one pass is the stock model, whatever the sidecar says
        assert!(load(Some("1"), None).unwrap().is_none());
        let a = load(Some("2"), Some("last_loop")).unwrap().unwrap();
        assert_eq!((a.passes(), a.kv(), a.pass(1).slots), (2, KvPolicy::LastLoop, (0, 0)));
        assert_eq!(load(Some("8"), None).unwrap().unwrap().passes(), 8);
        assert!(load(Some("9"), None).err().unwrap().contains("1 to 8"));
        assert!(load(Some("auto"), None).err().unwrap().contains("not available"));
        assert!(load(Some("2"), Some("sliding")).err().unwrap().contains("per_loop or last_loop"));
        // a base the adapter does not fit
        let other = Base { hidden: HIDDEN, hc: HC, layers: 4, ple_layers: &[] };
        assert!(LoopAdapter::load_at(&main, &other, None, None).err().unwrap().contains("core 2..5"));
        // no sidecar: stock unless more than one pass is asked for
        let bare = dir.join("other.cmf");
        assert!(LoopAdapter::load_at(&bare, &b, None, None).unwrap().is_none());
        assert!(LoopAdapter::load_at(&bare, &b, Some("1"), None).unwrap().is_none());
        assert!(LoopAdapter::load_at(&bare, &b, Some("2"), None).err().unwrap().contains("other.loop.cmf"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecars_with_other_planes_are_refused() {
        let b = base(&[]);
        let refused = |tag: &str, json: serde_json::Value, edit: &dyn Fn(&mut Vec<TensorSpec>), word: &str| {
            let (dir, main) = write_sidecar(tag, json, &rec(), edit);
            let e = LoopAdapter::load_at(&main, &b, None, None).err().expect("a refusal");
            assert!(e.contains(word), "{e:?} does not name {word:?}");
            let _ = std::fs::remove_dir_all(&dir);
        };
        // a plane in another precision
        refused(
            "f16",
            rec_json(),
            &|s| {
                let t = s.iter_mut().find(|t| t.name == "loop.workspace_entry.entry_b").unwrap();
                t.dtype = TensorDtype::F16;
                t.data.truncate(t.data.len() / 2);
            },
            "F32 planes",
        );
        // a transposed low-rank plane
        refused("shape", rec_json(), &|s| s.iter_mut().find(|t| t.name == "loop.cross_pass_mixers.3.mix_a").unwrap().shape = vec![N, RANK], "shape");
        refused("missing", rec_json(), &|s| s.retain(|t| t.name != "loop.workspace_entry.g_mix_rem"), "missing");
        // a plane the forward would not apply
        refused(
            "extra",
            rec_json(),
            &|s| s.push(TensorSpec { name: "loop.layers.12.lora_b".into(), dtype: TensorDtype::F32, shape: vec![1], data: vec![0; 4] }),
            "20 tensors where the loop reads 19",
        );
        let mut cd = rec_json();
        cd["loop_cd_omega"] = serde_json::json!(0.15);
        refused("cd", cd, &|_| {}, "LoopCD is not implemented");
        let mut short = rec_json();
        short.as_object_mut().unwrap().remove("mixer_source");
        refused("record", short, &|_| {}, "loop record");
    }

    #[test]
    fn sidecar_with_mixers_in_any_order_gives_each_layer_its_own() {
        // What a converter writes for a checkpoint that lists its mixers out of order: the planes are named
        // by layer, and the forward finds each layer's mixer whatever its place in the list.
        let r = LoopRecord { mixer_layers: vec![4, 3], ..rec() };
        let mut json = rec_json();
        json["mixer_layers"] = serde_json::json!([4, 3]);
        let (dir, main) = write_sidecar("order", json, &r, |_| {});
        let a = LoopAdapter::load_at(&main, &base(&[]), Some("3"), None).unwrap().expect("an adapter");
        let raw = planes(&r, 0.2, 31);
        for layer in [3usize, 4] {
            let m = a.mixer_at(layer).unwrap_or_else(|| panic!("no mixer before layer {layer}"));
            let mx = format!("cross_pass_mixers.{layer}.");
            assert_eq!(a.mixer_w(m).a, plane(&raw, &format!("{mx}mix_a")), "layer {layer}");
            assert_eq!(a.mixer_w(m).b, plane(&raw, &format!("{mx}mix_b")), "layer {layer}");
            assert_eq!(a.mixer_w(m).norm, plane(&raw, &format!("{mx}norm.weight")), "layer {layer}");
            for p in 1..3 {
                let slots = a.pass(p).slots;
                let g = gate64(&raw, &format!("{mx}gamma"), &format!("{mx}gamma_pass"), &format!("{mx}gamma_rem"), slots);
                let dk = gate64(&raw, &format!("{mx}delta_kappa"), &format!("{mx}dkappa_pass"), &format!("{mx}dkappa_rem"), slots);
                for i in 0..N {
                    assert!((a.pass(p).g[m].tanh[i] as f64 - g[i]).abs() < 1e-6, "layer {layer} pass {p} gamma {i}");
                    assert!((a.pass(p).dk[m].tanh[i] as f64 - dk[i]).abs() < 1e-6, "layer {layer} pass {p} delta_kappa {i}");
                }
            }
        }
        assert_eq!((a.mixer_at(2), a.mixer_layers()), (None, &[4usize, 3][..]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecar_step_of_any_kind_does_not_stop_the_load() {
        // the converter copies the checkpoint's step as it finds it
        for (tag, step, shown) in [
            ("step-float", serde_json::json!(40.0), " step 40.0)"),
            ("step-text", serde_json::json!("final"), " step final)"),
            ("step-null", serde_json::Value::Null, "(base-q4tp.loop.cmf)"),
        ] {
            let mut json = rec_json();
            json["step"] = step;
            let (dir, main) = write_sidecar(tag, json, &rec(), |_| {});
            let a = LoopAdapter::load_at(&main, &base(&[]), None, None).unwrap().expect("an adapter");
            assert!(a.describe().contains(shown), "{:?} lacks {shown:?}", a.describe());
            let _ = std::fs::remove_dir_all(&dir);
        }
        let mut json = rec_json();
        json.as_object_mut().unwrap().remove("step");
        let (dir, main) = write_sidecar("step-none", json, &rec(), |_| {});
        assert!(LoopAdapter::load_at(&main, &base(&[]), None, None).unwrap().unwrap().describe().contains("(base-q4tp.loop.cmf)"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The walk a backend follows ([`LoopAdapter::schedule`]) and the counts it
/// sizes its state by.
#[cfg(test)]
mod walk_tests {
    use super::testkit::{adapter, record};
    use super::*;

    /// Six layers, the core 2..5, one mixer before layer 3.
    fn looped(passes: usize, kv: KvPolicy, gates: f32) -> LoopAdapter {
        adapter(record(2, 8, (2, 5), &[3], 3), passes, kv, gates, 31)
    }

    fn layer(li: usize, pass: usize) -> Visit {
        Visit::Layer { li, pass }
    }

    #[test]
    fn walk_of_three_passes() {
        let a = looped(3, KvPolicy::PerLoop, 0.1);
        let want = vec![
            layer(0, 0),
            layer(1, 0),
            Visit::Anchor,
            layer(2, 0),
            layer(3, 0),
            layer(4, 0),
            Visit::Exit { pass: 0 },
            Visit::Entry { pass: 1 },
            layer(2, 1),
            Visit::Mix { pass: 1, mixer: 0, li: 3 },
            layer(3, 1),
            layer(4, 1),
            Visit::Exit { pass: 1 },
            Visit::Entry { pass: 2 },
            layer(2, 2),
            Visit::Mix { pass: 2, mixer: 0, li: 3 },
            layer(3, 2),
            layer(4, 2),
            Visit::Exit { pass: 2 },
            layer(5, 0),
        ];
        assert_eq!(a.schedule(0, 6), want);
        // the cache policy changes where a pass keeps its state, not the walk
        assert_eq!(looped(3, KvPolicy::LastLoop, 0.1).schedule(0, 6), want);
    }

    #[test]
    fn walk_visits_every_layer_once_and_the_core_once_a_pass() {
        for passes in 2..=5 {
            let a = looped(passes, KvPolicy::PerLoop, 0.1);
            let walk = a.schedule(0, 6);
            let visits = |li: usize| walk.iter().filter(|v| matches!(v, Visit::Layer { li: l, .. } if *l == li)).count();
            for li in 0..6 {
                assert_eq!(visits(li), if (2..5).contains(&li) { passes } else { 1 }, "T={passes} layer {li}");
            }
            let layers = walk.iter().filter(|v| matches!(v, Visit::Layer { .. })).count();
            assert_eq!(layers, 2 + 3 * passes + 1, "T={passes}");
            // pass 0 of the core has no entry and no mixer; a layer outside the core is a stock visit
            let first_extra = walk.iter().position(|v| matches!(v, Visit::Entry { .. })).unwrap();
            assert!(walk[..first_extra].iter().all(|v| !matches!(v, Visit::Mix { .. })));
            assert!(walk.iter().all(|v| !matches!(v, Visit::Layer { li, pass } if *pass > 0 && !(2..5).contains(li))));
            // one anchor, an exit a pass, an entry and a mixer an extra pass
            let count = |f: &dyn Fn(&Visit) -> bool| walk.iter().filter(|v| f(v)).count();
            assert_eq!(count(&|v| *v == Visit::Anchor), 1);
            assert_eq!(count(&|v| matches!(v, Visit::Exit { .. })), passes);
            assert_eq!(count(&|v| matches!(v, Visit::Entry { .. })), passes - 1);
            assert_eq!(count(&|v| matches!(v, Visit::Mix { .. })), passes - 1);
            // an exit directly follows the core's last layer of its pass, an entry directly follows an exit
            for (i, v) in walk.iter().enumerate() {
                match *v {
                    Visit::Exit { pass } => assert_eq!(walk[i - 1], layer(4, pass)),
                    Visit::Entry { pass } => assert_eq!(walk[i - 1], Visit::Exit { pass: pass - 1 }),
                    Visit::Mix { pass, li, .. } => assert_eq!(walk[i + 1], layer(li, pass)),
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn walk_of_a_run_of_layers_counts_from_its_first() {
        // layers 1..6 of the stack on one card: the core is its layers 1..4, the mixer acts before its layer 2
        let a = looped(2, KvPolicy::PerLoop, 0.1);
        let want = vec![
            layer(0, 0),
            Visit::Anchor,
            layer(1, 0),
            layer(2, 0),
            layer(3, 0),
            Visit::Exit { pass: 0 },
            Visit::Entry { pass: 1 },
            layer(1, 1),
            Visit::Mix { pass: 1, mixer: 0, li: 2 },
            layer(2, 1),
            layer(3, 1),
            Visit::Exit { pass: 1 },
            layer(4, 0),
        ];
        assert_eq!(a.schedule(1, 5), want);
        // the core alone
        let walk = a.schedule(2, 3);
        assert_eq!(walk.first(), Some(&Visit::Anchor));
        assert_eq!(walk.last(), Some(&Visit::Exit { pass: 1 }));
    }

    #[test]
    fn state_sets_follow_the_cache_policy() {
        for passes in 2..=4 {
            let per = looped(passes, KvPolicy::PerLoop, 0.1);
            assert_eq!(per.extra_sets(), passes - 1);
            assert!((0..passes).all(|p| per.state_set(p) == p));
            let last = looped(passes, KvPolicy::LastLoop, 0.1);
            assert_eq!(last.extra_sets(), 0);
            assert!((0..passes).all(|p| last.state_set(p) == 0));
        }
    }

    #[test]
    fn last_loop_sets_the_core_aside_before_the_last_pass() {
        // the core is layers 2..5 of six
        for passes in 2..=4 {
            let last = looped(passes, KvPolicy::LastLoop, 0.1);
            for li in 0..6 {
                for pass in 0..passes {
                    let want = (2..5).contains(&li) && pass + 1 < passes;
                    assert_eq!(last.sets_aside(li, pass), want, "T={passes} layer {li} pass {pass}");
                }
            }
            // a layer before or after the core is visited in pass 0 alone and keeps its state
            assert!(!last.sets_aside(0, 0) && !last.sets_aside(1, 0) && !last.sets_aside(5, 0));
            // every pass of the per-loop cache keeps its own
            let per = looped(passes, KvPolicy::PerLoop, 0.1);
            assert!((0..6).all(|li| (0..passes).all(|p| !per.sets_aside(li, p))));
        }
    }

    #[test]
    fn idle_modules_are_the_zero_gate_ones() {
        let zero = looped(3, KvPolicy::PerLoop, 0.0);
        assert!((1..3).all(|p| zero.entry_idle(p) && zero.mix_idle(p, 0)));
        let live = looped(3, KvPolicy::PerLoop, 0.1);
        assert!((1..3).all(|p| !live.entry_idle(p) && !live.mix_idle(p, 0)));
    }

    #[test]
    fn device_slots_of_three_passes() {
        let slot = |phys: usize, pass: usize| DevSlot { phys, pass, anchor: false, entry: false, mixer: None };
        let a = looped(3, KvPolicy::PerLoop, 0.1);
        let want = vec![
            slot(0, 0),
            slot(1, 0),
            DevSlot { anchor: true, ..slot(2, 0) },
            slot(3, 0),
            slot(4, 0),
            DevSlot { entry: true, ..slot(2, 1) },
            DevSlot { mixer: Some(0), ..slot(3, 1) },
            slot(4, 1),
            DevSlot { entry: true, ..slot(2, 2) },
            DevSlot { mixer: Some(0), ..slot(3, 2) },
            slot(4, 2),
            slot(5, 0),
        ];
        assert_eq!(a.device_slots(6), want);
        assert_eq!(a.extra_slots(), 6);
    }

    #[test]
    fn device_slots_are_the_unrolled_stack() {
        // six layers, the core 2..5 (three layers), the mixer before layer 3
        let (n, cs, nc) = (6usize, 2usize, 3usize);
        for passes in 1..=5 {
            let a = looped(passes, KvPolicy::PerLoop, 0.1);
            let slots = a.device_slots(n);
            assert_eq!(slots.len(), n + (passes - 1) * nc, "T={passes}");
            assert_eq!(a.extra_slots(), (passes - 1) * nc);
            for (d, s) in slots.iter().enumerate() {
                // prelude, the core pass after pass, coda
                let (phys, pass) = if d < cs {
                    (d, 0)
                } else if d < cs + passes * nc {
                    (cs + (d - cs) % nc, (d - cs) / nc)
                } else {
                    (d - (passes - 1) * nc, 0)
                };
                assert_eq!((s.phys, s.pass), (phys, pass), "T={passes} slot {d}");
                // the anchor is kept where the core starts, when an extra pass will read it
                assert_eq!(s.anchor, passes > 1 && d == cs, "T={passes} slot {d}");
                // every extra pass enters at the core's first layer, its mixer acts before layer 3
                assert_eq!(s.entry, pass > 0 && phys == cs, "T={passes} slot {d}");
                assert_eq!(s.mixer, (pass > 0 && phys == 3).then_some(0), "T={passes} slot {d}");
                assert_eq!(s.acts(), s.anchor || s.entry || s.mixer.is_some());
            }
            // every layer once, a core layer once a pass, in stack order within a pass
            for li in 0..n {
                let visits = slots.iter().filter(|s| s.phys == li).count();
                assert_eq!(visits, if (cs..cs + nc).contains(&li) { passes } else { 1 }, "T={passes} layer {li}");
            }
        }
        // one pass: the stock stack, slot by slot, with no act
        let one = looped(1, KvPolicy::PerLoop, 0.1).device_slots(n);
        assert!(one.iter().enumerate().all(|(d, s)| s.phys == d && s.pass == 0 && !s.acts()));
    }

    #[test]
    fn device_slots_leave_idle_mixers_out() {
        // all gates zero: a mixer leaves the state as it is, so its slot is a stock visit; the entry still has
        // to hand the anchor back, and the anchor is still kept for it
        let zero = looped(3, KvPolicy::PerLoop, 0.0).device_slots(6);
        assert!(zero.iter().all(|s| s.mixer.is_none()));
        assert_eq!(zero.iter().filter(|s| s.entry).count(), 2);
        assert_eq!(zero.iter().filter(|s| s.anchor).count(), 1);
        // the slots are the walk's, whatever the cache policy keeps of a pass
        let live = looped(3, KvPolicy::PerLoop, 0.1).device_slots(6);
        assert_eq!(looped(3, KvPolicy::LastLoop, 0.1).device_slots(6), live);
        assert_eq!(live.iter().filter(|s| s.mixer.is_some()).count(), 2);
    }

    #[test]
    fn core_run_is_the_run_with_the_whole_core() {
        // one card holds everything
        assert_eq!(core_run(&[0, 40], (12, 28)), Some(0));
        // an even cut of 40 layers over two cards goes through the core
        assert_eq!(core_run(&[0, 20, 40], (12, 28)), None);
        // cuts at the core's edges leave it whole on the middle card
        assert_eq!(core_run(&[0, 12, 28, 40], (12, 28)), Some(1));
        assert_eq!(core_run(&[0, 10, 30, 40], (12, 28)), Some(1));
        assert_eq!(core_run(&[0, 12, 27, 40], (12, 28)), None);
        assert_eq!(core_run(&[0, 13, 40], (12, 28)), None);
        assert_eq!(core_run(&[0, 28, 40], (12, 28)), Some(0));
    }

    #[test]
    fn grow_reserve_scales_with_the_caches() {
        const MIB: u64 = 1 << 20;
        // a stock stack keeps its reserve whatever its cache count
        assert_eq!(grow_reserve(1024 * MIB, 11, 0), 1024 * MIB);
        assert_eq!(grow_reserve(1024 * MIB, 0, 0), 1024 * MIB);
        // Qwen4-35B-A3B with its draft head: 11 caches; T = 2 adds 4, T = 3 adds 8
        assert_eq!(grow_reserve(1024 * MIB, 11, 4), (1024 * MIB * 15).div_ceil(11));
        assert_eq!(grow_reserve(1024 * MIB, 11, 8), (1024 * MIB * 19).div_ceil(11));
        assert!(grow_reserve(1024 * MIB, 11, 8) > 1768 * MIB && grow_reserve(1024 * MIB, 11, 8) < 1769 * MIB);
        assert_eq!(grow_reserve(0, 11, 8), 0);
    }
}
