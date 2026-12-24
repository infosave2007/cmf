//! NVIDIA Nemotron Labs Dory 2.0: a looped hybrid of gated DeltaProduct and attention.
//!
//! Three blocks as in Dory 1.0 ([`crate::dory`]), input, recurrent and output, the recurrent
//! one run `n` times per token. A physical layer is one pre-norm sub-layer:
//!
//! ```text
//! every layer   c = rms(x)·w;  x += g ⊙ mixer(c)
//! conditioned   c = c ⊙ (1+γ) + β;  c += U((D·c) ⊙ a);  g = 1 + gate     (recurrent and output)
//! MLP           D·relu(U·c)²
//! attention     no positions, 24 query heads over 8 key heads, scale 1/√hd
//! GDP           [v,k,q] = silu(conv(W·c)), k̂ and q̂ on the unit sphere (per key head)
//!               S *= exp(−e^A · softplus(a·c + dt));  m times: S += b_j (v_j − S·k̂_j) k̂_jᵀ
//!               y = S·q̂/√sk ⊙ silu(z);  y = rms(y, per key head)·w;  O·y
//! loop pass k   in = state + h₀;  x = in, from the second pass on rms(in)·w ⊙ (1+γₑ) + βₑ + h₀ ⊙ mix
//!               x = R(x);  s = state + σ(P·in + p) ⊙ softplus(α) ⊙ (x − state)
//!               state += (s − state) ⊙ (exit + [k = 0])
//! logits        H·(rms(x)·w)
//! ```
//!
//! γ, β, the gates and the seam's vectors depend on the pass and the loop count alone; the
//! file carries them as tables (`cortiq convert`). `per_loop` keeps an attention KV cache per
//! pass, `last_loop` one per recurrent attention layer. The recurrent states are per pass in both.

use crate::dory::{Attend, DoryCfg, DoryO1, ExactRows, FarCtx, KvMode, KvSlot, Want, attend, exact_from_var, finish_exact, for_rows, seal_far, store_chunk};
use crate::pool::Pool;
use crate::qtensor::QTensor;
use cortiq_core::{CmfModel, Dory2Config, ModelArch};
use std::collections::HashMap;
use std::sync::Arc;

pub const ARCH: &str = "dory2";
/// Inside the root of a key's norm in the reference.
pub const KEY_EPS: f32 = 1e-6;

/// Geometry of the gated DeltaProduct layers.
#[derive(Clone, Copy, Debug)]
pub struct GdpCfg {
    /// Value heads and their width.
    pub hv: usize,
    pub sv: usize,
    /// Key heads and their width; a key head serves `hv / hk` value heads in a row.
    pub hk: usize,
    pub sk: usize,
    /// Householder steps per token.
    pub m: usize,
    /// Taps of the causal convolution.
    pub kc: usize,
}

impl GdpCfg {
    pub fn kd(&self) -> usize {
        self.hk * self.sk
    }
    pub fn vd(&self) -> usize {
        self.hv * self.sv
    }
    /// Channels of the convolution: `v` and `k` of every step, then `q`.
    pub fn conv(&self) -> usize {
        self.m * self.vd() + (self.m + 1) * self.kd()
    }
    /// `S`, `[hv][sv][sk]`.
    pub fn state(&self) -> usize {
        self.vd() * self.sk
    }
}

pub struct GdpWeights {
    pub q: QTensor,
    pub k: QTensor,
    pub v: QTensor,
    pub z: QTensor,
    pub out: QTensor,
    /// `[hv][hidden]`, `[m][hv][hidden]`
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    /// `−exp(A_log)`
    pub fac: Vec<f32>,
    pub dt: Vec<f32>,
    /// `[kc][channels]`, oldest tap first
    pub conv: Vec<f32>,
    pub norm: Vec<f32>,
    /// Position among the GDP layers.
    pub ordinal: usize,
}

pub struct AttnWeights {
    pub q: QTensor,
    pub k: QTensor,
    pub v: QTensor,
    pub o: QTensor,
    /// Position among the attention layers: the KV slot table's row.
    pub ordinal: usize,
}

pub enum Mixer {
    Gdp(Box<GdpWeights>),
    Attn(Box<AttnWeights>),
    Mlp { up: QTensor, down: QTensor },
}

/// What conditioning a layer has: its table and the adapter.
pub struct Conditioned {
    /// `[passes][1+γ | β | 1+gate | adapter gate]`
    pub table: Vec<f32>,
    pub down: QTensor,
    pub up: QTensor,
}

pub struct Layer {
    pub norm: Vec<f32>,
    pub cond: Option<Conditioned>,
    pub mixer: Mixer,
}

/// The loop's seam. `cond`: `[passes][1+γ | β | mix | exit + first]`.
pub struct Seam {
    pub cond: Vec<f32>,
    pub norm: Vec<f32>,
    pub proj: QTensor,
    pub bias: Vec<f32>,
    /// `softplus(base_alpha_raw)`
    pub alpha: Vec<f32>,
}

pub struct Dory2 {
    /// The file, for a device that binds its mapping as it is.
    pub file: Option<Arc<CmfModel>>,
    /// The geometry shared with Dory 1.0 (`window` is not used: every layer is full).
    pub cfg: DoryCfg,
    pub g: GdpCfg,
    pub eps: f32,
    pub rank: usize,
    pub max_loops: usize,
    pub embed: QTensor,
    pub head: QTensor,
    pub norm: Vec<f32>,
    pub layers: Vec<Layer>,
    pub seam: Seam,
    pub attn_layers: usize,
    pub gdp_layers: usize,
    pub o1: Option<DoryO1>,
    /// Rows of a sealed prompt the far field would lose (`CMF_DORY_EXACT=FILE:rows`).
    pub exact: Option<ExactRows>,
    /// A prompt's last rows that take every loop; those before them take one (`CMF_DORY_TAIL`). 0: all of them do.
    pub full_tail: usize,
    /// A long prompt's rows go to files here, and to RAM without it (`CMF_O1_SPILL`).
    pub spill: Option<std::path::PathBuf>,
}

/// The recurrent state of one GDP layer in one pass.
#[derive(Clone, Default)]
pub struct RecState {
    /// The last `kc − 1` rows before the convolution, oldest first.
    pub conv: Vec<f32>,
    /// `[hv][sv][sk]`
    pub s: Vec<f32>,
}

/// The host's sequence.
#[derive(Default)]
pub struct Dory2State {
    /// `[attention ordinal][pass]`
    pub slots: Vec<Vec<KvSlot>>,
    /// `[GDP ordinal][pass]`
    pub rec: Vec<Vec<RecState>>,
    pub pos: usize,
    /// The recurrent states at a position a later turn may go back to.
    pub mark: Option<(usize, Vec<Vec<RecState>>)>,
    /// The sequence's tokens: what the host reads again when a device gives up halfway.
    pub fed: Vec<u32>,
    pub drafts: Drafts,
    scratch: Scratch,
}

impl Dory2State {
    pub fn clear(&mut self) {
        self.slots.clear();
        self.rec.clear();
        self.mark = None;
        self.pos = 0;
        self.fed.clear();
        self.drafts.forget();
        self.drafts = Drafts::default();
    }

    /// Go back to the mark at `n`; the rows after it are forgotten. False: no mark is there.
    pub fn rewind(&mut self, n: usize, kv_row: usize) -> bool {
        let Some((at, rec)) = &self.mark else { return false };
        if *at != n || self.slots.iter().flatten().any(|s| !s.far.is_empty()) {
            return false;
        }
        self.rec.clone_from(rec);
        for s in self.slots.iter_mut().flatten() {
            let keep = n.saturating_sub(s.first) * kv_row;
            s.k.truncate(keep);
            s.v.truncate(keep);
        }
        self.pos = n;
        true
    }
}

/// Rows after a guess: a device's pass costs the same for up to four rows, so an answer's step takes along what
/// followed the last tokens where they stood before. A guess that holds is an answer already computed: the row's logits
/// are those of the plain step, sampled or not.
#[derive(Default)]
pub struct Drafts {
    /// The last place after two and after three tokens, over `seen` tokens of the text.
    pairs: HashMap<[u32; 2], usize>,
    triples: HashMap<[u32; 3], usize>,
    seen: usize,
    /// The guessed tokens from position `at` on, and the logits after each.
    at: usize,
    ids: Vec<u32>,
    logits: Vec<f32>,
    pub asked: usize,
    pub held: usize,
    /// The last guess held to its end: the text repeats itself, the next guess may be longer.
    whole: bool,
}

impl Drafts {
    /// The logits after `id` at `pos` when it was guessed.
    pub fn take(&mut self, id: u32, pos: usize) -> Option<Vec<f32>> {
        let i = pos.checked_sub(self.at)?;
        if self.ids.get(i) != Some(&id) {
            self.ids.clear();
            return None;
        }
        let v = self.logits.len() / self.ids.len();
        self.held += 1;
        self.whole = i + 1 == self.ids.len();
        Some(self.logits[i * v..(i + 1) * v].to_vec())
    }

    /// What a pass from position `at` on said after the guesses.
    pub fn put(&mut self, at: usize, ids: &[u32], logits: Vec<f32>) {
        self.asked += ids.len();
        self.whole = false;
        (self.at, self.ids, self.logits) = (at, ids.to_vec(), logits);
    }

    pub fn forget(&mut self) {
        if self.asked > 0 {
            tracing::info!("dory2: {} of {} guessed rows held", self.held, self.asked);
        }
        self.ids.clear();
        (self.asked, self.held, self.whole) = (0, 0, false);
    }

    /// Up to `n` tokens that may follow `text`; `more` when the last guess held to its end.
    pub fn guess(&mut self, text: &[u32], n: usize, more: usize) -> Vec<u32> {
        let n = if self.whole { more } else { n };
        if self.seen > text.len() {
            self.pairs.clear();
            self.triples.clear();
            self.seen = 0;
        }
        let len = text.len();
        // the places before the last token: what follows it is the question
        for i in self.seen.max(2)..len {
            self.pairs.insert([text[i - 2], text[i - 1]], i);
            if i > 2 {
                self.triples.insert([text[i - 3], text[i - 2], text[i - 1]], i);
            }
        }
        self.seen = len;
        let mut out: Vec<u32> = Vec::with_capacity(n);
        if len < 3 {
            return out;
        }
        let last = [text[len - 3], text[len - 2], text[len - 1]];
        if let Some(&p) = self.triples.get(&last).or_else(|| self.pairs.get(&[last[1], last[2]])) {
            // a place near the end repeats what is between
            out.extend((0..n).map(|i| text[p + i % (len - p)]));
        }
        out
    }
}

/// The row of a pass in a table over every `(n, k)`.
#[inline]
pub fn pass_row(n: usize, k: usize) -> usize {
    n * (n - 1) / 2 + k
}

fn load_vec(model: &CmfModel, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let v = crate::loader::load_f32(model, name, &crate::loader::Overlay::None)?;
    if v.len() != n {
        return Err(format!("{name}: {} values, wanted {n}", v.len()));
    }
    Ok(v)
}

impl Dory2 {
    pub fn from_model(model: &Arc<CmfModel>) -> Result<Self, String> {
        let arch: &ModelArch = model.arch();
        let rec: &Dory2Config = arch.dory2.as_ref().ok_or("dory2: no arch record")?;
        let kv = KvMode::parse(&rec.recurrent_kv_cache_mode).ok_or_else(|| format!("dory2: KV mode {}", rec.recurrent_kv_cache_mode))?;
        let hidden = arch.hidden_size;
        let g = GdpCfg { hv: rec.value_heads, sv: rec.value_head_dim, hk: rec.key_heads, sk: rec.key_head_dim, m: rec.householder, kc: rec.conv_kernel };
        if g.hk == 0 || g.hv % g.hk != 0 || g.m == 0 || g.kc < 2 {
            return Err(format!("dory2: geometry {g:?}"));
        }
        let (n_in, n_rec, n_out) = (rec.n_input_layers, rec.n_recurrent_layers, rec.n_output_layers);
        let t = |name: String| QTensor::from_model_text(model, &name);
        let passes = pass_row(rec.max_loops + 1, 0);
        let mut layers = Vec::with_capacity(arch.num_layers);
        let (mut attn_layers, mut gdp_layers) = (0usize, 0usize);
        for (li, kind) in rec.layer_pattern.chars().enumerate() {
            let p = format!("model.layers.{li}");
            let m = format!("{p}.mixer");
            let v = |name: &str, n: usize| load_vec(model, &format!("{m}.{name}"), n);
            let cond = if li < n_in {
                None
            } else {
                let rows = if li < n_in + n_rec { passes } else { rec.max_loops };
                let width = 3 * hidden + rec.adapter_rank;
                let mut table = load_vec(model, &format!("{p}.cond"), rows * width)?;
                for r in table.chunks_exact_mut(width) {
                    r[..hidden].iter_mut().for_each(|x| *x += 1.0);
                    r[2 * hidden..3 * hidden].iter_mut().for_each(|x| *x += 1.0);
                }
                Some(Conditioned { table, down: t(format!("{p}.adapter.down.weight"))?, up: t(format!("{p}.adapter.up.weight"))? })
            };
            let mixer = match kind {
                '-' => Mixer::Mlp { up: t(format!("{m}.up_proj.weight"))?, down: t(format!("{m}.down_proj.weight"))? },
                '*' => {
                    attn_layers += 1;
                    Mixer::Attn(Box::new(AttnWeights {
                        q: t(format!("{m}.q_proj.weight"))?,
                        k: t(format!("{m}.k_proj.weight"))?,
                        v: t(format!("{m}.v_proj.weight"))?,
                        o: t(format!("{m}.o_proj.weight"))?,
                        ordinal: attn_layers - 1,
                    }))
                }
                'M' => {
                    gdp_layers += 1;
                    let ch = g.conv();
                    let taps = v("conv1d.weight", ch * g.kc)?;
                    let mut conv = vec![0f32; ch * g.kc];
                    for c in 0..ch {
                        for j in 0..g.kc {
                            conv[j * ch + c] = taps[c * g.kc + j];
                        }
                    }
                    let mut fac = v("A_log", g.hv)?;
                    fac.iter_mut().for_each(|x| *x = -x.exp());
                    Mixer::Gdp(Box::new(GdpWeights {
                        q: t(format!("{m}.q_proj.weight"))?,
                        k: t(format!("{m}.k_proj.weight"))?,
                        v: t(format!("{m}.v_proj.weight"))?,
                        z: t(format!("{m}.z_proj.weight"))?,
                        out: t(format!("{m}.out_proj.weight"))?,
                        a: v("a_proj.weight", g.hv * hidden)?,
                        b: v("b_proj.weight", g.m * g.hv * hidden)?,
                        fac,
                        dt: v("dt_bias", g.hv)?,
                        conv,
                        norm: v("norm.weight", g.vd())?,
                        ordinal: gdp_layers - 1,
                    }))
                }
                other => return Err(format!("dory2: layer kind {other:?}")),
            };
            layers.push(Layer { norm: load_vec(model, &format!("{p}.norm.weight"), hidden)?, cond, mixer });
        }
        if layers.len() != n_in + n_rec + n_out {
            return Err("dory2: layer counts disagree".into());
        }
        let mut seam_cond = load_vec(model, "model.loop_seam.cond", passes * 4 * hidden)?;
        for n in 1..=rec.max_loops {
            for k in 0..n {
                let r = &mut seam_cond[pass_row(n, k) * 4 * hidden..][..4 * hidden];
                r[..hidden].iter_mut().for_each(|x| *x += 1.0);
                if k == 0 {
                    r[3 * hidden..].iter_mut().for_each(|x| *x += 1.0);
                }
            }
        }
        let mut alpha = load_vec(model, "model.state_update.base_alpha_raw", hidden)?;
        alpha.iter_mut().for_each(|x| *x = softplus(*x));
        let mut cfg = DoryCfg {
            hidden,
            ffn: arch.intermediate_size,
            vocab: arch.vocab_size,
            nh: arch.num_attention_heads,
            nk: arch.num_kv_heads,
            hd: arch.head_dim,
            window: 0,
            n_in,
            n_rec,
            n_out,
            loops: rec.n_recurrent_loops,
            kv,
            attn_scale: 1.0 / (arch.head_dim as f32).sqrt(),
            full_window: None,
        };
        if std::env::var_os("CMF_DORY_FULL_WINDOW").is_some() {
            return Err("--full-window cuts Dory 1.0's full attention; a Dory 2.0 file takes `cortiq dory-turbo` or CMF_DORY_O1 instead".into());
        }
        let asked = std::env::var("CMF_DORY_LOOPS").ok().and_then(|v| v.parse::<usize>().ok());
        if let Some(n) = asked {
            if n == 0 || n > rec.max_loops {
                return Err(format!("CMF_DORY_LOOPS={n}: this model runs 1 to {} loops", rec.max_loops));
            }
            cfg.loops = n;
        }
        if let Ok(v) = std::env::var("CMF_DORY_KV") {
            cfg.kv = KvMode::parse(&v).ok_or_else(|| format!("CMF_DORY_KV={v}: want per_loop or last_loop"))?;
        }
        let mut o1 = DoryO1::from_env();
        let mut exact = exact_from_var("CMF_DORY_EXACT");
        if let Some(t) = &rec.turbo {
            if std::env::var_os("CMF_DORY_KV").is_none() {
                cfg.kv = KvMode::LastLoop;
            }
            if o1.is_none() && std::env::var("CMF_DORY_O1").as_deref() != Ok("off") {
                let [m, w, sink, seal] = t.o1;
                o1 = Some(DoryO1 { m, w, sink, seal: seal.max(w + sink + 16) });
            }
            if t.exact_rows > 0 && exact.is_none() && o1.is_some() {
                exact = Some(ExactRows { weights: Arc::new(crate::loader::load_f32(model, "dory.exact.weights", &crate::loader::Overlay::None)?), budget: t.exact_rows });
            }
        }
        if let (Some(x), Some(o)) = (&exact, &o1) {
            if o.w + o.sink + x.budget > crate::dory::MAX_NEAR {
                return Err(format!("dory2: window {} + sinks {} + exact rows {} go over the near field's {}", o.w, o.sink, x.budget, crate::dory::MAX_NEAR));
            }
        }
        Ok(Self {
            file: Some(model.clone()),
            cfg,
            g,
            eps: arch.rms_norm_eps as f32,
            rank: rec.adapter_rank,
            max_loops: rec.max_loops,
            embed: t("model.embed_tokens.weight".into())?,
            head: t("lm_head.weight".into())?,
            norm: load_vec(model, "model.norm.weight", hidden)?,
            layers,
            seam: Seam {
                cond: seam_cond,
                norm: load_vec(model, "model.loop_seam.entry_norm.weight", hidden)?,
                proj: t("model.state_update.proj.weight".into())?,
                bias: load_vec(model, "model.state_update.proj.bias", hidden)?,
                alpha,
            },
            attn_layers,
            gdp_layers,
            o1,
            exact,
            full_tail: match std::env::var("CMF_DORY_TAIL") {
                Ok(v) => v.parse().map_err(|_| format!("CMF_DORY_TAIL={v}: rows, or 0"))?,
                Err(_) => rec.turbo.as_ref().map_or(0, |t| t.full_tail),
            },
            spill: std::env::var_os("CMF_O1_SPILL").map(Into::into),
        })
    }

    /// Is `li` a layer of the looped block?
    #[inline]
    pub fn recurrent(&self, li: usize) -> bool {
        li >= self.cfg.n_in && li < self.cfg.n_in + self.cfg.n_rec
    }

    /// How many of a prompt call's `n` rows, from its first on, go through the loop once: all but the last `full_tail`.
    /// The model is trained for every loop count, and what the rows leave behind (keys, values, states) serves the
    /// others: over 1024 tokens of wikitext the perplexity of the next 512 is 11.58 after such a prompt, 11.53 after a
    /// whole one, 12.24 with one loop to the end. A cache per loop has nothing to put in the later loops' rows.
    pub fn quick_rows(&self, n: usize, loops: usize, want: Want) -> usize {
        let on = self.full_tail > 0 && loops > 1 && want != Want::All && self.cfg.kv == KvMode::LastLoop;
        // fewer rows than this are not worth a chunk of their own
        if on && n > self.full_tail + 32 { n - self.full_tail } else { 0 }
    }

    /// A conditioned layer's row for pass `k` of `n`: `1+γ`, `β`, `1+gate`, the adapter's gate.
    pub fn cond_row(&self, li: usize, n: usize, k: usize) -> Option<[&[f32]; 4]> {
        let c = self.layers[li].cond.as_ref()?;
        let (h, w) = (self.cfg.hidden, 3 * self.cfg.hidden + self.rank);
        let r = if self.recurrent(li) { pass_row(n, k) } else { n - 1 };
        let r = &c.table[r * w..(r + 1) * w];
        Some([&r[..h], &r[h..2 * h], &r[2 * h..3 * h], &r[3 * h..]])
    }

    /// The seam's row for pass `k` of `n`: `1+γ`, `β`, the input's mix, the exit gate.
    pub fn seam_row(&self, n: usize, k: usize) -> [&[f32]; 4] {
        let h = self.cfg.hidden;
        let r = &self.seam.cond[pass_row(n, k) * 4 * h..][..4 * h];
        [&r[..h], &r[h..2 * h], &r[2 * h..3 * h], &r[3 * h..]]
    }

    pub(crate) fn far(&self) -> FarCtx<'_> {
        FarCtx { cfg: &self.cfg, full: (0..self.attn_layers).collect(), o1: self.o1, exact: self.exact.as_ref(), spill: self.spill.as_deref() }
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 30.0 { x } else { x.exp().ln_1p() }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `out = rms(x)·w`
fn rms_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let s = 1.0 / (crate::attention::dot_f32(x, x) / x.len() as f32 + eps).sqrt();
    for ((o, a), b) in out.iter_mut().zip(x).zip(w) {
        *o = *a * s * *b;
    }
}

#[derive(Default)]
struct Scratch {
    /// The normed and conditioned rows.
    c: Vec<f32>,
    r: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    z: Vec<f32>,
    y: Vec<f32>,
    out: Vec<f32>,
    /// `[kc − 1 + t][channels]`
    conv: Vec<f32>,
    mix: Vec<f32>,
}

fn fit(v: &mut Vec<f32>, n: usize) {
    v.resize(n, 0.0);
}

struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    /// # Safety: the ranges tasks take do not overlap.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, at: usize, n: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at), n) }
    }
}

/// Products of the same rows with several matrices: together for one row.
fn products<const N: usize>(w: [&QTensor; N], x: &[f32], t: usize, out: [&mut Vec<f32>; N], pool: Option<&Pool>) {
    let mut out = out;
    for (o, w) in out.iter_mut().zip(&w) {
        fit(o, t * w.rows());
    }
    if t == 1 && !crate::gptq_capture::capturing() {
        QTensor::matvec_many(w, x, out.map(|o| &mut o[..]), pool);
    } else {
        for (o, w) in out.into_iter().zip(w) {
            product(w, x, t, o, pool);
        }
    }
}

fn product(w: &QTensor, x: &[f32], t: usize, out: &mut [f32], pool: Option<&Pool>) {
    if t == 1 && !crate::gptq_capture::capturing() {
        w.matvec(x, out, pool);
    } else {
        w.matmat(x, t, out, pool);
    }
}

/// A GDP layer over the rows `sc.c`, into `sc.out`.
fn gdp_layer(m: &Dory2, w: &GdpWeights, st: &mut RecState, t: usize, pool: Option<&Pool>, sc: &mut Scratch) {
    let (g, hidden) = (&m.g, m.cfg.hidden);
    let (kd, vd, ch, hist) = (g.kd(), g.vd(), g.conv(), g.kc - 1);
    if st.s.is_empty() {
        st.s = vec![0.0; g.state()];
        st.conv = vec![0.0; hist * ch];
    }
    products([&w.q, &w.k, &w.v, &w.z], &sc.c, t, [&mut sc.q, &mut sc.k, &mut sc.v, &mut sc.z], pool);
    // The rows behind the convolution, then this chunk's.
    fit(&mut sc.conv, (hist + t) * ch);
    sc.conv[..hist * ch].copy_from_slice(&st.conv);
    for r in 0..t {
        let row = &mut sc.conv[(hist + r) * ch..(hist + r + 1) * ch];
        row[..g.m * vd].copy_from_slice(&sc.v[r * g.m * vd..(r + 1) * g.m * vd]);
        row[g.m * vd..g.m * (vd + kd)].copy_from_slice(&sc.k[r * g.m * kd..(r + 1) * g.m * kd]);
        row[g.m * (vd + kd)..].copy_from_slice(&sc.q[r * kd..(r + 1) * kd]);
    }
    st.conv.copy_from_slice(&sc.conv[t * ch..]);
    fit(&mut sc.mix, t * ch);
    let (conv, mix) = (&sc.conv, SendPtr(sc.mix.as_mut_ptr()));
    for_rows(pool, t, &|r| {
        let o = unsafe { mix.row(r * ch, ch) };
        o.fill(0.0);
        for j in 0..g.kc {
            for ((o, x), w) in o.iter_mut().zip(&conv[(r + j) * ch..(r + j + 1) * ch]).zip(&w.conv[j * ch..(j + 1) * ch]) {
                *o += *x * *w;
            }
        }
        crate::dory::silu_rows_plain(o);
        // Keys and the query on the unit sphere; the query takes its 1/√sk here.
        let (_, kq) = o.split_at_mut(g.m * vd);
        let rs = 1.0 / (g.sk as f32).sqrt();
        for (i, key) in kq.chunks_exact_mut(g.sk).enumerate() {
            let s = if i < g.m * g.hk { 1.0 } else { rs };
            let s = s / (crate::attention::dot_f32(key, key) + KEY_EPS).sqrt();
            key.iter_mut().for_each(|x| *x *= s);
        }
    });
    // The state of a value head over the chunk's rows, one after another.
    fit(&mut sc.y, t * vd);
    let (c, mix) = (&sc.c, &sc.mix);
    let (sp, y) = (SendPtr(st.s.as_mut_ptr()), SendPtr(sc.y.as_mut_ptr()));
    let per = g.sv * g.sk;
    for_rows(pool, g.hv, &|h| {
        let s = unsafe { sp.row(h * per, per) };
        let kh = h / (g.hv / g.hk);
        for r in 0..t {
            let x = &c[r * hidden..(r + 1) * hidden];
            let row = &mix[r * ch..(r + 1) * ch];
            let a = crate::attention::dot_f32(&w.a[h * hidden..(h + 1) * hidden], x);
            let decay = (w.fac[h] * softplus(a + w.dt[h])).exp();
            s.iter_mut().for_each(|v| *v *= decay);
            for j in 0..g.m {
                let bi = (j * g.hv + h) * hidden;
                let b = sigmoid(crate::attention::dot_f32(&w.b[bi..bi + hidden], x));
                let v = &row[j * vd + h * g.sv..j * vd + (h + 1) * g.sv];
                let k = &row[g.m * vd + j * kd + kh * g.sk..][..g.sk];
                for (sr, vi) in s.chunks_exact_mut(g.sk).zip(v) {
                    let e = b * (*vi - crate::attention::dot_f32(sr, k));
                    crate::attention::axpy_f32(sr, k, e);
                }
            }
            let q = &row[g.m * (vd + kd) + kh * g.sk..][..g.sk];
            let o = unsafe { y.row(r * vd + h * g.sv, g.sv) };
            for (o, sr) in o.iter_mut().zip(s.chunks_exact(g.sk)) {
                *o = crate::attention::dot_f32(sr, q);
            }
        }
    });
    let group = vd / g.hk;
    for (y, z) in sc.y.chunks_exact_mut(vd).zip(sc.z.chunks_exact_mut(vd)) {
        crate::dory::silu_rows_plain(z);
        y.iter_mut().zip(z.iter()).for_each(|(a, b)| *a *= *b);
        for (y, w) in y.chunks_exact_mut(group).zip(w.norm.chunks_exact(group)) {
            let s = 1.0 / (crate::attention::dot_f32(y, y) / group as f32 + m.eps).sqrt();
            y.iter_mut().zip(w).for_each(|(a, b)| *a *= s * *b);
        }
    }
    fit(&mut sc.out, t * hidden);
    product(&w.out, &sc.y, t, &mut sc.out, pool);
}

/// The rows `h[t][hidden]` through one physical layer in pass `k` of `n`.
#[allow(clippy::too_many_arguments)]
fn run_layer(m: &Dory2, st: &mut Dory2State, sc: &mut Scratch, li: usize, n: usize, k: usize, h: &mut [f32], t: usize, pos0: usize, pool: Option<&Pool>) {
    let c = &m.cfg;
    let hidden = c.hidden;
    let layer = &m.layers[li];
    let recurrent = m.recurrent(li);
    let k = if recurrent { k } else { 0 };
    fit(&mut sc.c, t * hidden);
    for (x, o) in h.chunks_exact(hidden).zip(sc.c.chunks_exact_mut(hidden)) {
        rms_into(x, &layer.norm, m.eps, o);
    }
    let cond = m.cond_row(li, n, k);
    if let (Some([gamma, beta, _, ag]), Some(w)) = (cond, &layer.cond) {
        for row in sc.c.chunks_exact_mut(hidden) {
            for ((x, a), b) in row.iter_mut().zip(gamma).zip(beta) {
                *x = *x * *a + *b;
            }
        }
        fit(&mut sc.r, t * m.rank);
        fit(&mut sc.out, t * hidden);
        product(&w.down, &sc.c, t, &mut sc.r, pool);
        for row in sc.r.chunks_exact_mut(m.rank) {
            row.iter_mut().zip(ag).for_each(|(x, a)| *x *= *a);
        }
        product(&w.up, &sc.r, t, &mut sc.out, pool);
        sc.c.iter_mut().zip(&sc.out).for_each(|(x, a)| *x += *a);
    }
    match &layer.mixer {
        Mixer::Mlp { up, down } => {
            fit(&mut sc.y, t * c.ffn);
            fit(&mut sc.out, t * hidden);
            product(up, &sc.c, t, &mut sc.y, pool);
            sc.y.iter_mut().for_each(|x| *x = x.max(0.0) * x.max(0.0));
            product(down, &sc.y, t, &mut sc.out, pool);
        }
        Mixer::Attn(w) => {
            products([&w.q, &w.k, &w.v], &sc.c, t, [&mut sc.q, &mut sc.k, &mut sc.v], pool);
            let row = &mut st.slots[w.ordinal];
            let sl = if c.kv == KvMode::PerLoop { k } else { 0 };
            if row.len() <= sl {
                row.resize_with(sl + 1, KvSlot::default);
            }
            let a = Attend { nh: c.nh, nk: c.nk, hd: c.hd, scale: c.attn_scale, window: usize::MAX, trace: m.o1.is_some(), gate: None };
            fit(&mut sc.y, t * c.nh * c.hd);
            attend(&a, &mut row[sl], [&sc.q, &sc.k, &sc.v], &mut sc.y, t, pos0, c.kv == KvMode::LastLoop && k > 0, pool);
            fit(&mut sc.out, t * hidden);
            product(&w.o, &sc.y, t, &mut sc.out, pool);
        }
        Mixer::Gdp(w) => {
            let row = &mut st.rec[w.ordinal];
            if row.len() <= k {
                row.resize_with(k + 1, RecState::default);
            }
            gdp_layer(m, w, &mut row[k], t, pool, sc);
        }
    }
    if let Some([_, _, gate, _]) = cond {
        for row in sc.out.chunks_exact_mut(hidden) {
            row.iter_mut().zip(gate).for_each(|(x, g)| *x *= *g);
        }
    }
    h.iter_mut().zip(&sc.out).for_each(|(x, o)| *x += *o);
}

/// The rows' final hidden states through `n` passes of the recurrent block.
fn stack(m: &Dory2, st: &mut Dory2State, h: &mut Vec<f32>, t: usize, pos0: usize, n: usize, pool: Option<&Pool>) {
    let c = &m.cfg;
    let hidden = c.hidden;
    let mut sc = std::mem::take(&mut st.scratch);
    for li in 0..c.n_in {
        run_layer(m, st, &mut sc, li, n, 0, h, t, pos0, pool);
    }
    let input = h.clone();
    let mut state = input.clone();
    let mut entry = vec![0f32; t * hidden];
    let mut beta = vec![0f32; t * hidden];
    for k in 0..n {
        let [gamma, shift, mix, exit] = m.seam_row(n, k);
        for ((x, s), a) in entry.iter_mut().zip(&state).zip(&input) {
            *x = *s + *a;
        }
        if k == 0 {
            h.copy_from_slice(&entry);
        } else {
            for ((o, x), a) in h.chunks_exact_mut(hidden).zip(entry.chunks_exact(hidden)).zip(input.chunks_exact(hidden)) {
                rms_into(x, &m.seam.norm, m.eps, o);
                for i in 0..hidden {
                    o[i] = o[i] * gamma[i] + shift[i] + a[i] * mix[i];
                }
            }
        }
        for li in c.n_in..c.n_in + c.n_rec {
            run_layer(m, st, &mut sc, li, n, k, h, t, pos0, pool);
        }
        product(&m.seam.proj, &entry, t, &mut beta, pool);
        for ((s, x), b) in state.chunks_exact_mut(hidden).zip(h.chunks_exact(hidden)).zip(beta.chunks_exact(hidden)) {
            for i in 0..hidden {
                s[i] += sigmoid(b[i] + m.seam.bias[i]) * m.seam.alpha[i] * (x[i] - s[i]) * exit[i];
            }
        }
    }
    h.copy_from_slice(&state);
    for li in c.n_in + c.n_rec..m.layers.len() {
        run_layer(m, st, &mut sc, li, n, 0, h, t, pos0, pool);
    }
    st.scratch = sc;
    if st.slots.iter().flatten().any(|s| s.arch) {
        store_chunk(c, &mut st.slots, pos0);
    }
    if let Some(o1) = m.o1.filter(|o| pos0 + t >= o.seal) {
        seal_far(&m.far(), &mut st.slots, o1);
    }
}

/// The states one pass left are what the later passes of the same layers go on from.
fn spread_states(m: &Dory2, st: &mut Dory2State, loops: usize) {
    for (li, l) in m.layers.iter().enumerate() {
        if let Mixer::Gdp(w) = &l.mixer
            && m.recurrent(li)
        {
            let row = &mut st.rec[w.ordinal];
            row.truncate(1);
            row.resize_with(loops, RecState::default);
            let (one, rest) = row.split_at_mut(1);
            rest.iter_mut().for_each(|r| r.clone_from(&one[0]));
        }
    }
}

/// Host forward of a chunk. `mark`: a position in it to keep the recurrent states of.
#[allow(clippy::too_many_arguments)]
pub fn forward_host(m: &Dory2, st: &mut Dory2State, ids: &[u32], pos0: usize, loops: usize, want: Want, mark: Option<usize>, pool: Option<&Pool>, logits: &mut Vec<f32>) {
    let c = &m.cfg;
    if st.slots.is_empty() {
        st.slots.resize_with(m.attn_layers, Vec::new);
        st.rec.resize_with(m.gdp_layers, Vec::new);
    }
    logits.clear();
    let end = pos0 + ids.len();
    let tail_from = end.saturating_sub(crate::dory::EXACT_TAIL);
    let quick = m.quick_rows(ids.len(), loops, want);
    let mut done = 0usize;
    while done < ids.len() {
        let at = pos0 + done;
        if mark == Some(at) {
            st.mark = Some((at, st.rec.clone()));
        }
        let mut to = (done + crate::dory::HOST_CHUNK).min(if done < quick { quick } else { ids.len() });
        if let Some(p) = mark.filter(|&p| p > at && p < pos0 + to) {
            to = p - pos0;
        }
        if at >= tail_from {
            finish_exact(&m.far(), &mut st.slots);
        }
        let chunk = &ids[done..to];
        let t = chunk.len();
        let mut h = vec![0f32; t * c.hidden];
        for (id, row) in chunk.iter().zip(h.chunks_exact_mut(c.hidden)) {
            if (*id as usize) < m.embed.rows() {
                m.embed.row_f32(*id as usize, row);
            }
        }
        if done < quick {
            stack(m, st, &mut h, t, at, 1, pool);
            spread_states(m, st, loops);
        } else {
            stack(m, st, &mut h, t, at, loops, pool);
        }
        done = to;
        st.pos = pos0 + done;
        match want {
            Want::All => head(m, &h, t, pool, logits),
            Want::Last if done == ids.len() => head(m, &h[(t - 1) * c.hidden..], 1, pool, logits),
            _ => {}
        }
    }
    finish_exact(&m.far(), &mut st.slots);
}

/// The final norm and the head over `t` rows: `logits` grows.
pub fn head(m: &Dory2, h: &[f32], t: usize, pool: Option<&Pool>, logits: &mut Vec<f32>) {
    let c = &m.cfg;
    let mut x = vec![0f32; t * c.hidden];
    for (o, h) in x.chunks_exact_mut(c.hidden).zip(h.chunks_exact(c.hidden)) {
        rms_into(h, &m.norm, m.eps, o);
    }
    let at = logits.len();
    logits.resize(at + t * c.vocab, 0.0);
    product(&m.head, &x, t, &mut logits[at..], pool);
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A random model of the family: `M-*-` in, `M-*M` looped, `*M-` out.
    pub(crate) fn tiny(kv: KvMode, loops: usize) -> Dory2 {
        let (hidden, ffn, nh, nk, hd, vocab, rank) = (16usize, 24usize, 4usize, 2usize, 8usize, 11usize, 4usize);
        let g = GdpCfg { hv: 4, sv: 6, hk: 2, sk: 8, m: 3, kc: 4 };
        let max_loops = 3;
        let mut seed = 1u32;
        let mut rnd = move |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.7
                })
                .collect()
        };
        let mat = |v: Vec<f32>, r: usize, c: usize| QTensor::from_f32(v, r, c);
        let (n_in, n_rec, n_out) = (4, 4, 3);
        let passes = pass_row(max_loops + 1, 0);
        let (mut layers, mut attn_layers, mut gdp_layers) = (Vec::new(), 0, 0);
        for (li, ch) in "M-*-M-*M*M-".chars().enumerate() {
            let cond = (li >= n_in).then(|| {
                let rows = if li < n_in + n_rec { passes } else { max_loops };
                let mut table = rnd(rows * (3 * hidden + rank));
                for r in table.chunks_exact_mut(3 * hidden + rank) {
                    r[..hidden].iter_mut().for_each(|x| *x += 1.0);
                    r[2 * hidden..3 * hidden].iter_mut().for_each(|x| *x += 1.0);
                }
                Conditioned { table, down: mat(rnd(rank * hidden), rank, hidden), up: mat(rnd(hidden * rank), hidden, rank) }
            });
            let mixer = match ch {
                '-' => Mixer::Mlp { up: mat(rnd(ffn * hidden), ffn, hidden), down: mat(rnd(hidden * ffn), hidden, ffn) },
                '*' => {
                    attn_layers += 1;
                    Mixer::Attn(Box::new(AttnWeights {
                        q: mat(rnd(nh * hd * hidden), nh * hd, hidden),
                        k: mat(rnd(nk * hd * hidden), nk * hd, hidden),
                        v: mat(rnd(nk * hd * hidden), nk * hd, hidden),
                        o: mat(rnd(hidden * nh * hd), hidden, nh * hd),
                        ordinal: attn_layers - 1,
                    }))
                }
                _ => {
                    gdp_layers += 1;
                    Mixer::Gdp(Box::new(GdpWeights {
                        q: mat(rnd(g.kd() * hidden), g.kd(), hidden),
                        k: mat(rnd(g.m * g.kd() * hidden), g.m * g.kd(), hidden),
                        v: mat(rnd(g.m * g.vd() * hidden), g.m * g.vd(), hidden),
                        z: mat(rnd(g.vd() * hidden), g.vd(), hidden),
                        out: mat(rnd(hidden * g.vd()), hidden, g.vd()),
                        a: rnd(g.hv * hidden),
                        b: rnd(g.m * g.hv * hidden),
                        fac: rnd(g.hv).iter().map(|x| -x.exp() * 0.1).collect(),
                        dt: rnd(g.hv),
                        conv: rnd(g.kc * g.conv()),
                        norm: rnd(g.vd()).iter().map(|x| x + 1.0).collect(),
                        ordinal: gdp_layers - 1,
                    }))
                }
            };
            layers.push(Layer { norm: rnd(hidden).iter().map(|x| x + 1.0).collect(), cond, mixer });
        }
        Dory2 {
            file: None,
            cfg: DoryCfg { hidden, ffn, vocab, nh, nk, hd, window: 0, n_in, n_rec, n_out, loops, kv, attn_scale: 1.0 / (hd as f32).sqrt(), full_window: None },
            g,
            eps: 1e-5,
            rank,
            max_loops,
            embed: mat(rnd(vocab * hidden), vocab, hidden),
            head: mat(rnd(vocab * hidden), vocab, hidden),
            norm: vec![1.0; hidden],
            layers,
            seam: Seam {
                cond: rnd(passes * 4 * hidden).iter().map(|x| x + 0.5).collect(),
                norm: vec![1.1; hidden],
                proj: mat(rnd(hidden * hidden), hidden, hidden),
                bias: rnd(hidden),
                alpha: vec![0.7; hidden],
            },
            attn_layers,
            gdp_layers,
            o1: None,
            exact: None,
            full_tail: 0,
            spill: None,
        }
    }

    fn run(m: &Dory2, ids: &[u32], chunk: usize) -> Vec<f32> {
        let (mut st, mut lg, mut at) = (Dory2State::default(), Vec::new(), 0);
        for c in ids.chunks(chunk) {
            forward_host(m, &mut st, c, at, m.cfg.loops, Want::Last, None, None, &mut lg);
            at += c.len();
        }
        lg
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!(x.is_finite() && (x - y).abs() < 3e-4, "{x} {y}");
        }
    }

    #[test]
    fn a_chunk_and_its_rows_give_the_same_logits() {
        let ids: Vec<u32> = (0..23).map(|i| (i * 7 % 11) as u32).collect();
        for loops in 1..=3 {
            let m = tiny(KvMode::PerLoop, loops);
            let one = run(&m, &ids, 1);
            close(&one, &run(&m, &ids, 4));
            close(&one, &run(&m, &ids, 64));
        }
    }

    #[test]
    fn a_turn_goes_back_to_the_mark() {
        let ids: Vec<u32> = (0..20).map(|i| (i * 3 % 11) as u32).collect();
        let m = tiny(KvMode::PerLoop, 2);
        let (mut st, mut lg) = (Dory2State::default(), Vec::new());
        forward_host(&m, &mut st, &ids[..9], 0, 2, Want::Last, Some(6), None, &mut lg);
        forward_host(&m, &mut st, &[1], 9, 2, Want::Last, None, None, &mut lg);
        let kv_row = m.cfg.nk * m.cfg.hd;
        assert!(!st.rewind(5, kv_row), "no mark there");
        assert!(st.rewind(6, kv_row));
        forward_host(&m, &mut st, &ids[6..], 6, 2, Want::Last, None, None, &mut lg);
        close(&lg, &run(&m, &ids, 1));
    }

    #[test]
    fn the_last_loop_cache_keeps_one_slot_and_a_state_per_pass() {
        let m = tiny(KvMode::LastLoop, 3);
        let (mut st, mut lg) = (Dory2State::default(), Vec::new());
        forward_host(&m, &mut st, &[1, 2, 3, 4, 5], 0, 3, Want::Last, None, None, &mut lg);
        assert!(st.slots.iter().all(|r| r.len() == 1 && r[0].k.len() == 5 * m.cfg.nk * m.cfg.hd));
        // The looped block's GDP layers are the second and the third.
        assert_eq!(st.rec.iter().map(|r| r.len()).collect::<Vec<_>>(), [1, 3, 3, 1]);
        assert!(lg.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_far_field_seals_and_goes_on() {
        let mut m = tiny(KvMode::LastLoop, 2);
        m.o1 = Some(DoryO1 { m: 4, w: 6, sink: 1, seal: 24 });
        m.exact = Some(ExactRows { weights: Arc::new(vec![1.0; m.attn_layers * 2 * m.cfg.nk]), budget: 3 });
        let ids: Vec<u32> = (0..40).map(|i| (i * 5 % 11) as u32).collect();
        let (mut st, mut lg) = (Dory2State::default(), Vec::new());
        forward_host(&m, &mut st, &ids[..30], 0, 2, Want::Last, None, None, &mut lg);
        for (at, id) in ids.iter().enumerate().skip(30) {
            forward_host(&m, &mut st, std::slice::from_ref(id), at, 2, Want::Last, None, None, &mut lg);
            assert!(lg.iter().all(|v| v.is_finite()));
        }
        assert!(st.slots.iter().flatten().all(|s| !s.far.is_empty() && !s.arch && s.k.is_empty()));
    }
}
