//! Metric genesis in Rust — the port of `tools/quant/metric_refit.py`.
//!
//! A q4tp / q2tp file stores, per output row of every linear, two f16
//! fields: `lo` (the row's scale, an exact row gain) and `step` (the
//! ratio between neighbouring group rungs). Genesis trains only those and
//! the RMSNorm gains, codes frozen, under KL(teacher ‖ student) on the
//! teacher's top-K tokens plus a tail bucket. The output is the same file
//! with new f16 fields: same size, same kernels.
//!
//! Parameters (log2 units, init 0), as in the Python tool:
//! - per row of a tiled linear: `lo += a`, with `step` also `step += b`
//!   (`b ≥ −step/2`, lr / `step_lr_div`); the weight of group g in row r
//!   becomes `Ŵ·2^(a_r + k_rg·b_r)`, `k_rg` the group's rung power;
//! - per channel of every RMSNorm gain: `(γ + o)·2^n − o` (o = 1 for
//!   zero-centred norms).
//!
//! Gradients: with `W` the current effective weight and `dW` its full
//! gradient for one micro-batch, `∂L/∂a_r = ln2·Σ_j dW_rj·W_rj` and
//! `∂L/∂b_r = ln2·Σ_g k_rg Σ_{j∈g} dW_rj·W_rj`; `dW` lives only for the
//! reduction. A norm gain `n_c`: `ln2·(γ_c + o)·∂L/∂γ_c`. After each Adam
//! step the f32 replica is rescaled in place (`FcdModel::mats_mut`), so
//! forward and backward always see the weights the file would decode.
//!
//! Scope of this port: dense full-attention stacks without an attention
//! output gate (the llama family: llama, mistral, MiniCPM5, qwen2/3).
//! GDN hybrids, looped stacks and q8_2f / float linears are refused or
//! left frozen (said in the log). Embedding and head stay frozen.

use crate::fcd::{FcdModel, LayerMats, LnFfn, act_bwd_rows, rmsnorm_fwd_pooled};
use crate::fcd_ops as ops;
use crate::nystrom::O1Cfg;
use crate::pool::Pool;
use cortiq_core::{CmfModel, TensorDtype};
use std::sync::Arc;

const LN2: f64 = std::f64::consts::LN_2;
/// Positions per head chunk (logits `[chunk, vocab]` at a time).
const HEAD_CHUNK: usize = 64;

/// Training hyper-parameters (defaults = metric_refit.py's).
#[derive(Clone, Debug)]
pub struct GenesisHyper {
    pub steps: usize,
    /// Windows per optimizer step.
    pub bs: usize,
    /// Windows per micro-batch (gradients accumulate over `bs / mb`).
    pub mb: usize,
    pub lr: f64,
    pub step_lr_div: f64,
    pub warmup: usize,
    pub eval_every: usize,
    pub train_step: bool,
    pub train_norms: bool,
    pub seed: u64,
}

impl Default for GenesisHyper {
    fn default() -> Self {
        Self {
            steps: 0,
            bs: 8,
            mb: 4,
            lr: 1e-3,
            step_lr_div: 16.0,
            warmup: 8,
            eval_every: 16,
            train_step: true,
            train_norms: true,
            seed: 0,
        }
    }
}

/// Teacher top-K per scored position: `[windows][seq − 1][k]`.
#[derive(Clone, Debug, Default)]
pub struct TopK {
    pub k: usize,
    pub seq: usize,
    /// log-probabilities
    pub lp: Vec<f32>,
    pub ix: Vec<u32>,
    /// the teacher's own CE on these windows (mean nats per scored token)
    pub ce: f64,
}

impl TopK {
    fn per_window(&self) -> usize {
        (self.seq - 1) * self.k
    }
}

/// What genesis trained, per tensor, at the best held-out checkpoint.
#[derive(Clone, Debug)]
pub struct GenesisOut {
    /// (tensor, a per row, b per row (empty without step training))
    pub rows: Vec<(String, Vec<f32>, Vec<f32>)>,
    /// (norm tensor, n per channel in log2 units)
    pub norms: Vec<(String, Vec<f32>)>,
    pub report: serde_json::Value,
}

fn o1_off() -> O1Cfg {
    O1Cfg::from_spec("all", Some(4), Some(1 << 20), Some(0), None).expect("o1 spec")
}

fn refuse_unsupported(fm: &FcdModel) -> Result<(), String> {
    if fm.loops > 1 {
        return Err("genesis: looped stacks are not supported".into());
    }
    for li in 0..fm.nl {
        if fm.attn_plain_qrows(li).is_none() {
            return Err(format!(
                "genesis: layer {li} is not a plain full-attention layer (GDN / output-gated attention are not ported yet)"
            ));
        }
    }
    Ok(())
}

/// Frozen weights of layer `li` (teacher / evaluation): the file's norms.
fn frozen_wts<'a>(fm: &'a FcdModel, li: usize, m: &'a LayerMats) -> LnFfn<'a> {
    LnFfn {
        iln: &fm.layers[li].iln,
        pln: &fm.layers[li].pln,
        gate: &[],
        up: &[],
        down: &m.down,
        gu: Some(&m.gu),
    }
}

fn embed_rows(fm: &FcdModel, ids: &[u32]) -> Vec<f32> {
    let h = fm.hidden;
    let mut x = vec![0f32; ids.len() * h];
    for (r, &id) in ids.iter().enumerate() {
        x[r * h..(r + 1) * h].copy_from_slice(&fm.embed[id as usize * h..(id as usize + 1) * h]);
    }
    x
}

/// log-sum-exp of a row (f64 accumulation).
fn lse_row(z: &[f32]) -> f64 {
    let mx = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = z.iter().map(|&v| ((v as f64) - mx).exp()).sum();
    mx + s.ln()
}

struct PtrF32(*mut f32);
unsafe impl Send for PtrF32 {}
unsafe impl Sync for PtrF32 {}
impl PtrF32 {
    #[inline]
    fn at(&self, i: usize) -> *mut f32 {
        // SAFETY: callers stay inside the buffer the pointer came from.
        unsafe { self.0.add(i) }
    }
}
struct PtrF64(*mut f64);
unsafe impl Send for PtrF64 {}
unsafe impl Sync for PtrF64 {}
impl PtrF64 {
    #[inline]
    fn at(&self, i: usize) -> *mut f64 {
        // SAFETY: callers stay inside the buffer the pointer came from.
        unsafe { self.0.add(i) }
    }
}

fn par_rows(n: usize, pool: Option<&Pool>, f: &(dyn Fn(usize, usize) + Sync)) {
    crate::fcd::pooled_rows(n, pool, f)
}

/// Teacher pass: top-K log-probabilities of every scored position (the
/// last position of a window has no target).
pub fn teacher_topk(
    model: &Arc<CmfModel>,
    windows: &[Vec<u32>],
    k: usize,
    mb: usize,
    log: &dyn Fn(&str),
) -> Result<TopK, String> {
    let fm = FcdModel::from_cmf(model, &o1_off(), true)?;
    refuse_unsupported(&fm)?;
    let seq = windows.first().map(Vec::len).ok_or("no windows")?;
    let mut out = TopK {
        k,
        seq,
        lp: Vec::with_capacity(windows.len() * (seq - 1) * k),
        ix: Vec::with_capacity(windows.len() * (seq - 1) * k),
        ce: 0.0,
    };
    let (mut ce, mut cnt) = (0f64, 0usize);
    let t0 = std::time::Instant::now();
    for (ci, chunk) in windows.chunks(mb.max(1)).enumerate() {
        let b = chunk.len();
        let ids: Vec<u32> = chunk.iter().flatten().copied().collect();
        let h = forward_frozen(&fm, &ids, b, seq)?;
        let (xn, _) = final_norm(&fm, &h, &fm.final_norm);
        for w in 0..b {
            let rows: Vec<usize> = (0..seq - 1).map(|p| w * seq + p).collect();
            head_scan(&fm, &xn, &rows, &mut |r, z| {
                let lse = lse_row(z);
                let tgt = ids[r + 1] as usize;
                ce += lse - z[tgt] as f64;
                cnt += 1;
                let mut idx: Vec<u32> = (0..z.len() as u32).collect();
                idx.select_nth_unstable_by(k - 1, |&a, &b| {
                    z[b as usize].partial_cmp(&z[a as usize]).unwrap()
                });
                let mut top: Vec<u32> = idx[..k].to_vec();
                top.sort_unstable_by(|&a, &b| z[b as usize].partial_cmp(&z[a as usize]).unwrap());
                for &v in &top {
                    out.lp.push((z[v as usize] as f64 - lse) as f32);
                    out.ix.push(v);
                }
            });
        }
        if ci % 8 == 7 || (ci + 1) * mb.max(1) >= windows.len() {
            log(&format!(
                "teacher: {} / {} windows ({:.0} s)",
                ((ci + 1) * mb.max(1)).min(windows.len()),
                windows.len(),
                t0.elapsed().as_secs_f64()
            ));
        }
    }
    out.ce = ce / cnt.max(1) as f64;
    Ok(out)
}

fn forward_frozen(fm: &FcdModel, ids: &[u32], b: usize, t: usize) -> Result<Vec<f32>, String> {
    let mut h = embed_rows(fm, ids);
    for li in 0..fm.nl {
        let m = fm.mats(li)?;
        let w = frozen_wts(fm, li, &m);
        h = fm.layer_forward(li, &h, b, t, &w, false, false).0;
    }
    Ok(h)
}

fn final_norm(fm: &FcdModel, h: &[f32], g: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = h.len() / fm.hidden;
    let mut xn = vec![0f32; h.len()];
    let mut inv = vec![0f32; n];
    rmsnorm_fwd_pooled(
        h,
        g,
        fm.eps,
        fm.gemma,
        &mut xn,
        &mut inv,
        fm.pool.as_deref(),
    );
    (xn, inv)
}

/// Logits of the given rows of `xn`, `HEAD_CHUNK` rows per GEMM; `f(row, z)`
/// sees each row's logits.
fn head_scan(fm: &FcdModel, xn: &[f32], rows: &[usize], f: &mut dyn FnMut(usize, &[f32])) {
    let (h, v) = (fm.hidden, fm.vocab);
    let w = fm.head_weight();
    let pool = fm.pool.as_deref();
    let mut x = vec![0f32; HEAD_CHUNK * h];
    let mut z = vec![0f32; HEAD_CHUNK * v];
    for c in rows.chunks(HEAD_CHUNK) {
        for (i, &r) in c.iter().enumerate() {
            x[i * h..(i + 1) * h].copy_from_slice(&xn[r * h..(r + 1) * h]);
        }
        let zc = &mut z[..c.len() * v];
        zc.iter_mut().for_each(|e| *e = 0.0);
        ops::gemm_nt(&x[..c.len() * h], w, zc, c.len(), h, v, pool);
        for (i, &r) in c.iter().enumerate() {
            f(r, &zc[i * v..(i + 1) * v]);
        }
    }
}

/// Where a linear's rows sit inside the layer's cached matrices.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mat {
    Qkv,
    O,
    Gu,
    Down,
}

struct Lin {
    name: String,
    li: usize,
    mat: Mat,
    row0: usize,
    rows: usize,
    cols: usize,
    trained: bool,
    /// rung power per (row, group); 0 for an exact-zero q2tp group
    k: Vec<u8>,
    /// the file's step per row (for the b ≥ −step/2 bound)
    step0: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    ga: Vec<f64>,
    gb: Vec<f64>,
    adam_a: Adam,
    adam_b: Adam,
}

struct Norm {
    name: String,
    g0: Vec<f32>,
    n: Vec<f32>,
    g: Vec<f64>,
    adam: Adam,
}

impl Norm {
    fn eff(&self, gemma: bool) -> Vec<f32> {
        let o = if gemma { 1.0 } else { 0.0 };
        self.g0
            .iter()
            .zip(&self.n)
            .map(|(&g, &n)| ((g as f64 + o) * (n as f64).exp2() - o) as f32)
            .collect()
    }
}

/// Adam (β 0.9 / 0.99, eps 1e-8, no weight decay) — torch's defaults with
/// metric_refit's betas.
#[derive(Clone)]
struct Adam {
    m: Vec<f64>,
    v: Vec<f64>,
}

impl Adam {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }
    /// One step on `p` with gradient `g`; returns nothing, `p` updated.
    fn step(&mut self, p: &mut [f32], g: &[f64], lr: f64, t: u64) {
        const B1: f64 = 0.9;
        const B2: f64 = 0.99;
        let bc1 = 1.0 - B1.powi(t as i32);
        let bc2 = 1.0 - B2.powi(t as i32);
        for i in 0..p.len() {
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * g[i];
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * g[i] * g[i];
            let upd = (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + 1e-8);
            p[i] = (p[i] as f64 - lr * upd) as f32;
        }
    }
}

/// The student: the replica plus every trainable field.
pub struct Student {
    fm: FcdModel,
    lins: Vec<Lin>,
    /// per layer: (iln norm index, pln norm index)
    norms_of: Vec<(usize, usize)>,
    norms: Vec<Norm>,
    fin: usize,
    hy: GenesisHyper,
}

fn tiled_fields(model: &CmfModel, name: &str) -> Option<(Vec<u8>, Vec<f32>)> {
    use cortiq_core::quant::{q2tp_sections, q4tp_code, q4tp_sections};
    let e = model.tensor(name)?;
    let (rows, cols) = (e.shape[0], e.shape[1]);
    let two = match e.dtype {
        TensorDtype::Q2TiledP => true,
        TensorDtype::Q4TiledP => false,
        _ => return None,
    };
    let bytes = model.entry_bytes(e);
    let (po, co, stride) = if two {
        q2tp_sections(rows, cols)
    } else {
        q4tp_sections(rows, cols)
    };
    let gpr = cols / 32;
    let mut k = vec![0u8; rows * gpr];
    let mut step = vec![0f32; rows];
    for r in 0..rows {
        let p = &bytes[po + 4 * r..po + 4 * r + 4];
        step[r] = cortiq_core::quant::f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
        let crow = &bytes[co + r * stride..co + (r + 1) * stride];
        for g in 0..gpr {
            let c = q4tp_code(crow, g) as u8;
            // q2tp: rung 0 is the exact zero, rung c ≥ 1 is 2^(lo + (c−1)·step)
            k[r * gpr + g] = if two { c.saturating_sub(1) } else { c };
        }
    }
    Some((k, step))
}

impl Student {
    pub fn new(
        model: &Arc<CmfModel>,
        hy: GenesisHyper,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        Self::build(model, hy, log, false)
    }

    /// Test build: F32 linears are trained as if tiled, with synthetic rung
    /// powers `(r + g) % 4` and step 1 (the gradient check's model).
    #[doc(hidden)]
    pub fn new_virtual(model: &Arc<CmfModel>, hy: GenesisHyper) -> Result<Self, String> {
        Self::build(model, hy, &|_| {}, true)
    }

    fn build(
        model: &Arc<CmfModel>,
        hy: GenesisHyper,
        log: &dyn Fn(&str),
        virt: bool,
    ) -> Result<Self, String> {
        let fm = FcdModel::from_cmf(model, &o1_off(), true)?;
        refuse_unsupported(&fm)?;
        if fm.mats_window() != 0 {
            return Err(format!(
                "genesis needs the whole replica resident (it streams {} layers here); set CMF_BAKE_MATS_LAYERS=0 on a machine with the RAM",
                fm.mats_window()
            ));
        }
        let (h, nh, nkv, hd) = (fm.hidden, fm.nh, fm.nkv, fm.hd);
        let mut lins = Vec::new();
        let mut frozen = Vec::new();
        for li in 0..fm.nl {
            let qrows = fm.attn_plain_qrows(li).unwrap();
            let kv = nkv * hd;
            let inter = fm.layers[li].inter;
            let p = format!("model.layers.{li}.");
            let spec = [
                ("self_attn.q_proj", Mat::Qkv, 0, qrows, h),
                ("self_attn.k_proj", Mat::Qkv, qrows, kv, h),
                ("self_attn.v_proj", Mat::Qkv, qrows + kv, kv, h),
                ("self_attn.o_proj", Mat::O, 0, h, nh * hd),
                ("mlp.gate_proj", Mat::Gu, 0, inter, h),
                ("mlp.up_proj", Mat::Gu, inter, inter, h),
                ("mlp.down_proj", Mat::Down, 0, h, inter),
            ];
            for (nm, mat, row0, rows, cols) in spec {
                let name = format!("{p}{nm}.weight");
                let virt_fields = || {
                    let gpr = cols / 32;
                    let k: Vec<u8> = (0..rows * gpr)
                        .map(|i| ((i / gpr + i % gpr) % 4) as u8)
                        .collect();
                    (k, vec![1.0f32; rows])
                };
                let (k, step0, trained) = match tiled_fields(model, &name) {
                    Some((k, s)) => (k, s, true),
                    None if virt && cols % 32 == 0 => {
                        let (k, s) = virt_fields();
                        (k, s, true)
                    }
                    None => {
                        frozen.push(name.clone());
                        (Vec::new(), Vec::new(), false)
                    }
                };
                lins.push(Lin {
                    name,
                    li,
                    mat,
                    row0,
                    rows,
                    cols,
                    trained,
                    k,
                    step0,
                    a: vec![0.0; rows],
                    b: vec![0.0; rows],
                    ga: vec![0.0; rows],
                    gb: vec![0.0; rows],
                    adam_a: Adam::new(rows),
                    adam_b: Adam::new(rows),
                });
            }
        }
        if !frozen.is_empty() {
            log(&format!(
                "genesis: {} linears are not q4tp/q2tp and stay frozen (e.g. {})",
                frozen.len(),
                frozen[0]
            ));
        }
        let mut norms = Vec::new();
        let mut norms_of = Vec::new();
        let mk = |name: String, g0: &[f32]| Norm {
            name,
            g0: g0.to_vec(),
            n: vec![0.0; g0.len()],
            g: vec![0.0; g0.len()],
            adam: Adam::new(g0.len()),
        };
        for li in 0..fm.nl {
            norms.push(mk(
                format!("model.layers.{li}.input_layernorm.weight"),
                &fm.layers[li].iln,
            ));
            norms.push(mk(
                format!("model.layers.{li}.post_attention_layernorm.weight"),
                &fm.layers[li].pln,
            ));
            norms_of.push((2 * li, 2 * li + 1));
        }
        norms.push(mk("model.norm.weight".into(), &fm.final_norm));
        let fin = norms.len() - 1;
        // Touch every layer once so the replica is resident before training.
        for li in 0..fm.nl {
            drop(fm.mats(li)?);
        }
        let n_rows: usize = lins.iter().filter(|l| l.trained).map(|l| l.rows).sum();
        let n_ch: usize = norms.iter().map(|n| n.g0.len()).sum();
        log(&format!(
            "genesis student: {} layers, {} trained linears ({n_rows} rows), {} norms ({n_ch} channels), step {}, norms {}",
            fm.nl,
            lins.iter().filter(|l| l.trained).count(),
            norms.len(),
            hy.train_step,
            hy.train_norms
        ));
        let _ = (h, nh);
        Ok(Self {
            fm,
            lins,
            norms_of,
            norms,
            fin,
            hy,
        })
    }

    fn zero_grads(&mut self) {
        for l in &mut self.lins {
            l.ga.iter_mut().for_each(|x| *x = 0.0);
            l.gb.iter_mut().for_each(|x| *x = 0.0);
        }
        for n in &mut self.norms {
            n.g.iter_mut().for_each(|x| *x = 0.0);
        }
    }

    /// Reduce a linear's full `dW` (same layout as its rows of the cached
    /// matrix) into its a / b gradients.
    fn reduce(&mut self, li: usize, mat: Mat, row0: usize, w: &[f32], dw: &[f32]) {
        let pool = self.fm.pool.clone();
        let train_step = self.hy.train_step;
        let Some(l) = self
            .lins
            .iter_mut()
            .find(|l| l.li == li && l.mat == mat && l.row0 == row0)
        else {
            return;
        };
        if !l.trained {
            return;
        }
        let (rows, cols) = (l.rows, l.cols);
        let gpr = cols / 32;
        let ga = PtrF64(l.ga.as_mut_ptr());
        let gb = PtrF64(l.gb.as_mut_ptr());
        let k = &l.k;
        par_rows(rows, pool.as_deref(), &|lo, hi| {
            for r in lo..hi {
                let wr = &w[r * cols..(r + 1) * cols];
                let dr = &dw[r * cols..(r + 1) * cols];
                let (mut sa, mut sb) = (0f64, 0f64);
                for g in 0..gpr {
                    let mut s = 0f64;
                    for j in g * 32..(g + 1) * 32 {
                        s += dr[j] as f64 * wr[j] as f64;
                    }
                    sa += s;
                    if train_step {
                        sb += k[r * gpr + g] as f64 * s;
                    }
                }
                // SAFETY: disjoint rows per worker.
                unsafe {
                    *ga.at(r) += LN2 * sa;
                    *gb.at(r) += LN2 * sb;
                }
            }
        });
    }

    /// The trained norms of layer `li` (effective gains).
    fn layer_norms(&self, li: usize) -> (Vec<f32>, Vec<f32>) {
        let (a, b) = self.norms_of[li];
        (
            self.norms[a].eff(self.fm.gemma),
            self.norms[b].eff(self.fm.gemma),
        )
    }

    /// Forward + backward of one micro-batch; returns the KL sum. `tk` holds
    /// the teacher rows of these windows (`[b][seq − 1][k]`); every gradient
    /// is scaled by `1 / count`.
    fn fwd_bwd(
        &mut self,
        ids: &[u32],
        b: usize,
        seq: usize,
        tk_lp: &[f32],
        tk_ix: &[u32],
        k: usize,
        count: f64,
    ) -> Result<f64, String> {
        let hsz = self.fm.hidden;
        let n = b * seq;
        let pool = self.fm.pool.clone();
        let pool = pool.as_deref();
        let gemma = self.fm.gemma;
        let norms: Vec<(Vec<f32>, Vec<f32>)> =
            (0..self.fm.nl).map(|li| self.layer_norms(li)).collect();
        let fin = self.norms[self.fin].eff(gemma);
        // forward, keeping every layer's input
        let mut hs: Vec<Vec<f32>> = Vec::with_capacity(self.fm.nl + 1);
        hs.push(embed_rows(&self.fm, ids));
        for li in 0..self.fm.nl {
            let m = self.fm.mats(li)?;
            let w = LnFfn {
                iln: &norms[li].0,
                pln: &norms[li].1,
                gate: &[],
                up: &[],
                down: &m.down,
                gu: Some(&m.gu),
            };
            let out = self
                .fm
                .layer_forward(li, hs.last().unwrap(), b, seq, &w, false, false)
                .0;
            hs.push(out);
        }
        // head: KL to the teacher's top-K + tail
        let hl = hs.last().unwrap();
        let (xn, inv) = final_norm(&self.fm, hl, &fin);
        let mut dxn = vec![0f32; n * hsz];
        let mut kl = 0f64;
        let rows: Vec<usize> = (0..b)
            .flat_map(|w| (0..seq - 1).map(move |p| w * seq + p))
            .collect();
        {
            let (v, wh) = (self.fm.vocab, self.fm.head_weight());
            let mut dz = vec![0f32; HEAD_CHUNK * v];
            let mut x = vec![0f32; HEAD_CHUNK * hsz];
            let mut z = vec![0f32; HEAD_CHUNK * v];
            let mut dxc = vec![0f32; HEAD_CHUNK * hsz];
            for c in rows.chunks(HEAD_CHUNK) {
                let cn = c.len();
                for (i, &r) in c.iter().enumerate() {
                    x[i * hsz..(i + 1) * hsz].copy_from_slice(&xn[r * hsz..(r + 1) * hsz]);
                }
                let zc = &mut z[..cn * v];
                zc.iter_mut().for_each(|e| *e = 0.0);
                ops::gemm_nt(&x[..cn * hsz], wh, zc, cn, hsz, v, pool);
                for (i, &r) in c.iter().enumerate() {
                    let (w_, p) = (r / seq, r % seq);
                    let o = (w_ * (seq - 1) + p) * k;
                    let (lp, ix) = (&tk_lp[o..o + k], &tk_ix[o..o + k]);
                    let zr = &zc[i * v..(i + 1) * v];
                    let lse = lse_row(zr);
                    let dzr = &mut dz[i * v..(i + 1) * v];
                    let mut pk = 0f64;
                    let mut qk = 0f64;
                    for j in 0..k {
                        pk += (lp[j] as f64).exp();
                        qk += (zr[ix[j] as usize] as f64 - lse).exp();
                    }
                    let p_tail = (1.0 - pk).max(0.0);
                    let q_tail = (1.0 - qk).max(1e-30);
                    let mut klr = 0f64;
                    for j in 0..k {
                        let p_ = (lp[j] as f64).exp();
                        klr += p_ * (lp[j] as f64 - (zr[ix[j] as usize] as f64 - lse));
                    }
                    if p_tail > 0.0 {
                        klr += p_tail * (p_tail.ln() - q_tail.ln());
                    }
                    kl += klr;
                    // dz = q − target; target = p on the top-K, p_tail·q/q_tail elsewhere
                    let tail_f = 1.0 - p_tail / q_tail;
                    for (d, &zv) in dzr.iter_mut().zip(zr) {
                        *d = (((zv as f64 - lse).exp()) * tail_f / count) as f32;
                    }
                    for j in 0..k {
                        let q = (zr[ix[j] as usize] as f64 - lse).exp();
                        dzr[ix[j] as usize] = ((q - (lp[j] as f64).exp()) / count) as f32;
                    }
                }
                let dxv = &mut dxc[..cn * hsz];
                dxv.iter_mut().for_each(|e| *e = 0.0);
                ops::gemm_dx(&dz[..cn * v], wh, dxv, cn, hsz, v, pool);
                for (i, &r) in c.iter().enumerate() {
                    dxn[r * hsz..(r + 1) * hsz].copy_from_slice(&dxv[i * hsz..(i + 1) * hsz]);
                }
            }
        }
        let mut dh = vec![0f32; n * hsz];
        let mut gfin = vec![0f32; hsz];
        ops::rmsnorm_bwd(hl, &fin, &inv, &dxn, gemma, &mut dh, Some(&mut gfin));
        self.norm_grad(self.fin, &gfin);
        // backward, layer by layer (recomputing each layer's activations)
        for li in (0..self.fm.nl).rev() {
            dh = self.layer_bwd(li, &hs[li], b, seq, &norms[li], &dh, pool)?;
            hs.truncate(li + 1);
        }
        Ok(kl)
    }

    fn norm_grad(&mut self, idx: usize, dgamma: &[f32]) {
        let o = if self.fm.gemma { 1.0 } else { 0.0 };
        let nrm = &mut self.norms[idx];
        for c in 0..nrm.g.len() {
            let eff = (nrm.g0[c] as f64 + o) * (nrm.n[c] as f64).exp2();
            nrm.g[c] += LN2 * eff * dgamma[c] as f64;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_bwd(
        &mut self,
        li: usize,
        h_in: &[f32],
        b: usize,
        t: usize,
        nrm: &(Vec<f32>, Vec<f32>),
        dh2: &[f32],
        pool: Option<&Pool>,
    ) -> Result<Vec<f32>, String> {
        let fm = &self.fm;
        let (hsz, nh, nkv, hd) = (fm.hidden, fm.nh, fm.nkv, fm.hd);
        let n = b * t;
        let inter = fm.layers[li].inter;
        let gemma = fm.gemma;
        let m = fm.mats(li)?;
        let w = LnFfn {
            iln: &nrm.0,
            pln: &nrm.1,
            gate: &[],
            up: &[],
            down: &m.down,
            gu: Some(&m.gu),
        };
        let (_, acts) =
            fm.layer_forward_scaled(li, h_in, b, t, &w, false, true, None, true, None, true);
        let acts = acts.ok_or("layer forward kept no activations")?;
        // ── FFN ──
        let mut dact = vec![0f32; n * inter];
        ops::gemm_dx(dh2, &m.down, &mut dact, n, inter, hsz, pool);
        let mut dw = vec![0f32; hsz * inter];
        ops::gemm_dw(dh2, &acts.act, &mut dw, n, inter, hsz, pool);
        let mut dg = vec![0f32; n * inter];
        let mut du = vec![0f32; n * inter];
        act_bwd_rows(
            fm.act, &acts.gpre, &acts.upre, &dact, None, &mut dg, &mut du, n, inter, pool,
        );
        drop(dact);
        let mut dwg = vec![0f32; inter * hsz];
        let mut dwu = vec![0f32; inter * hsz];
        ops::gemm_dw(&dg, &acts.n2, &mut dwg, n, hsz, inter, pool);
        ops::gemm_dw(&du, &acts.n2, &mut dwu, n, hsz, inter, pool);
        let mut dgu = vec![0f32; n * 2 * inter];
        for r in 0..n {
            let row = &mut dgu[r * 2 * inter..(r + 1) * 2 * inter];
            row[..inter].copy_from_slice(&dg[r * inter..(r + 1) * inter]);
            row[inter..].copy_from_slice(&du[r * inter..(r + 1) * inter]);
        }
        drop((dg, du));
        let mut dn2 = vec![0f32; n * hsz];
        ops::gemm_dx(&dgu, &m.gu, &mut dn2, n, hsz, 2 * inter, pool);
        drop(dgu);
        let mut dh1 = dh2.to_vec();
        let mut gpln = vec![0f32; hsz];
        ops::rmsnorm_bwd(
            &acts.h1,
            &nrm.1,
            &acts.inv2,
            &dn2,
            gemma,
            &mut dh1,
            Some(&mut gpln),
        );
        drop(dn2);
        // ── attention ──
        let (dn1, dqkv) = fm.attn_bwd_with_dqkv(li, &acts, &dh1, b, t);
        let qdim = nh * hd;
        let ao = acts
            .attn_full()
            .ok_or("attention activations missing")?
            .3
            .to_vec();
        let mut dwo = vec![0f32; hsz * qdim];
        ops::gemm_dw(&dh1, &ao, &mut dwo, n, qdim, hsz, pool);
        drop(ao);
        let mut n1 = vec![0f32; n * hsz];
        let mut inv1 = vec![0f32; n];
        rmsnorm_fwd_pooled(h_in, &nrm.0, fm.eps, gemma, &mut n1, &mut inv1, pool);
        let fused = dqkv.len() / n;
        let mut dwqkv = vec![0f32; fused * hsz];
        ops::gemm_dw(&dqkv, &n1, &mut dwqkv, n, hsz, fused, pool);
        drop((n1, dqkv));
        let mut dh_in = dh1.clone();
        let mut giln = vec![0f32; hsz];
        ops::rmsnorm_bwd(
            h_in,
            &nrm.0,
            &acts.inv1,
            &dn1,
            gemma,
            &mut dh_in,
            Some(&mut giln),
        );
        drop(acts);
        // ── reductions (the matrices are read through the same Arc) ──
        let qrows = fm.attn_plain_qrows(li).unwrap();
        let kv = nkv * hd;
        let m2 = m.clone();
        drop(m);
        self.reduce(li, Mat::Down, 0, &m2.down, &dw);
        self.reduce(li, Mat::Gu, 0, &m2.gu[..inter * hsz], &dwg);
        self.reduce(li, Mat::Gu, inter, &m2.gu[inter * hsz..], &dwu);
        self.reduce(li, Mat::O, 0, &m2.wo, &dwo);
        self.reduce(
            li,
            Mat::Qkv,
            0,
            &m2.wqkv[..qrows * hsz],
            &dwqkv[..qrows * hsz],
        );
        self.reduce(
            li,
            Mat::Qkv,
            qrows,
            &m2.wqkv[qrows * hsz..(qrows + kv) * hsz],
            &dwqkv[qrows * hsz..(qrows + kv) * hsz],
        );
        self.reduce(
            li,
            Mat::Qkv,
            qrows + kv,
            &m2.wqkv[(qrows + kv) * hsz..],
            &dwqkv[(qrows + kv) * hsz..],
        );
        drop(m2);
        let (ni, np) = self.norms_of[li];
        if self.hy.train_norms {
            self.norm_grad(np, &gpln);
            self.norm_grad(ni, &giln);
        }
        Ok(dh_in)
    }

    /// One Adam step on every trainable field, then the replica rescaled in
    /// place to the new fields.
    fn apply(&mut self, lr: f64, t: u64) -> Result<(), String> {
        let train_step = self.hy.train_step;
        let lr_b = lr / self.hy.step_lr_div;
        let pool = self.fm.pool.clone();
        for l in &mut self.lins {
            if !l.trained {
                continue;
            }
            let a_old = l.a.clone();
            let b_old = l.b.clone();
            l.adam_a.step(&mut l.a, &l.ga, lr, t);
            if train_step {
                l.adam_b.step(&mut l.b, &l.gb, lr_b, t);
                for (bv, &s) in l.b.iter_mut().zip(&l.step0) {
                    *bv = bv.max(-0.5 * s);
                }
            }
            let da: Vec<f32> = l.a.iter().zip(&a_old).map(|(x, y)| x - y).collect();
            let db: Vec<f32> = l.b.iter().zip(&b_old).map(|(x, y)| x - y).collect();
            let (rows, cols, row0, mat) = (l.rows, l.cols, l.row0, l.mat);
            let k = &l.k;
            let gpr = cols / 32;
            self.fm.mats_mut(l.li, |m| {
                let buf: &mut Vec<f32> = match mat {
                    Mat::Qkv => &mut m.wqkv,
                    Mat::O => &mut m.wo,
                    Mat::Gu => &mut m.gu,
                    Mat::Down => &mut m.down,
                };
                let base = PtrF32(buf.as_mut_ptr());
                par_rows(rows, pool.as_deref(), &|lo, hi| {
                    for r in lo..hi {
                        // SAFETY: disjoint rows per worker.
                        let row = unsafe {
                            std::slice::from_raw_parts_mut(base.at((row0 + r) * cols), cols)
                        };
                        for g in 0..gpr {
                            let f =
                                (da[r] as f64 + k[r * gpr + g] as f64 * db[r] as f64).exp2() as f32;
                            for x in &mut row[g * 32..(g + 1) * 32] {
                                *x *= f;
                            }
                        }
                    }
                });
            })?;
        }
        if self.hy.train_norms {
            for nrm in &mut self.norms {
                nrm.adam.step(&mut nrm.n, &nrm.g, lr, t);
            }
        }
        Ok(())
    }

    /// Held-out CE (mean nats per scored token) and KL to the teacher rows.
    fn evaluate(&self, windows: &[Vec<u32>], tk: &TopK, mb: usize) -> Result<(f64, f64), String> {
        let seq = tk.seq;
        let k = tk.k;
        let norms: Vec<(Vec<f32>, Vec<f32>)> =
            (0..self.fm.nl).map(|li| self.layer_norms(li)).collect();
        let fin = self.norms[self.fin].eff(self.fm.gemma);
        let (mut ce, mut kl, mut cnt) = (0f64, 0f64, 0usize);
        for (ci, chunk) in windows.chunks(mb.max(1)).enumerate() {
            let b = chunk.len();
            let ids: Vec<u32> = chunk.iter().flatten().copied().collect();
            let mut h = embed_rows(&self.fm, &ids);
            for li in 0..self.fm.nl {
                let m = self.fm.mats(li)?;
                let w = LnFfn {
                    iln: &norms[li].0,
                    pln: &norms[li].1,
                    gate: &[],
                    up: &[],
                    down: &m.down,
                    gu: Some(&m.gu),
                };
                h = self.fm.layer_forward(li, &h, b, seq, &w, false, false).0;
            }
            let (xn, _) = final_norm(&self.fm, &h, &fin);
            let rows: Vec<usize> = (0..b)
                .flat_map(|w| (0..seq - 1).map(move |p| w * seq + p))
                .collect();
            head_scan(&self.fm, &xn, &rows, &mut |r, z| {
                let lse = lse_row(z);
                ce += lse - z[ids[r + 1] as usize] as f64;
                let (w_, p) = (r / seq, r % seq);
                let o = ((ci * mb + w_) * (seq - 1) + p) * k;
                let (lp, ix) = (&tk.lp[o..o + k], &tk.ix[o..o + k]);
                let mut pk = 0f64;
                let mut qk = 0f64;
                let mut klr = 0f64;
                for j in 0..k {
                    let p_ = (lp[j] as f64).exp();
                    let lq = z[ix[j] as usize] as f64 - lse;
                    pk += p_;
                    qk += lq.exp();
                    klr += p_ * (lp[j] as f64 - lq);
                }
                let p_tail = (1.0 - pk).max(0.0);
                if p_tail > 0.0 {
                    klr += p_tail * (p_tail.ln() - (1.0 - qk).max(1e-30).ln());
                }
                kl += klr;
                cnt += 1;
            });
        }
        Ok((ce / cnt.max(1) as f64, kl / cnt.max(1) as f64))
    }

    fn snapshot(&self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        (
            self.lins.iter().map(|l| l.a.clone()).collect(),
            self.lins.iter().map(|l| l.b.clone()).collect(),
            self.norms.iter().map(|n| n.n.clone()).collect(),
        )
    }
}

impl Student {
    /// Held-out CE / KL of the current fields (e.g. a written file reopened:
    /// the snapped check).
    pub fn held_scores(&self, windows: &[Vec<u32>], tk: &TopK) -> Result<(f64, f64), String> {
        self.evaluate(windows, tk, self.hy.mb)
    }
}

/// Gradient-check access (tests only).
#[doc(hidden)]
impl Student {
    pub fn n_lins(&self) -> usize {
        self.lins.len()
    }
    pub fn n_norms(&self) -> usize {
        self.norms.len()
    }
    pub fn lin_rows(&self, i: usize) -> usize {
        self.lins[i].rows
    }
    pub fn norm_len(&self, i: usize) -> usize {
        self.norms[i].g0.len()
    }
    /// Loss (KL sum, unscaled) and fresh gradients of one batch.
    pub fn loss_and_grads(
        &mut self,
        ids: &[u32],
        b: usize,
        seq: usize,
        lp: &[f32],
        ix: &[u32],
        k: usize,
    ) -> Result<f64, String> {
        self.zero_grads();
        self.fwd_bwd(ids, b, seq, lp, ix, k, 1.0)
    }
    pub fn grad(&self, kind: u8, i: usize, j: usize) -> f64 {
        match kind {
            0 => self.lins[i].ga[j],
            1 => self.lins[i].gb[j],
            _ => self.norms[i].g[j],
        }
    }
    /// Move one parameter by `d` (log2 units) and rescale the replica.
    pub fn nudge(&mut self, kind: u8, i: usize, j: usize, d: f32) -> Result<(), String> {
        if kind == 2 {
            self.norms[i].n[j] += d;
            return Ok(());
        }
        let l = &mut self.lins[i];
        let (cols, row0, mat, gpr) = (l.cols, l.row0, l.mat, l.cols / 32);
        let k: Vec<u8> = l.k[j * gpr..(j + 1) * gpr].to_vec();
        if kind == 0 {
            l.a[j] += d;
        } else {
            l.b[j] += d;
        }
        self.fm.mats_mut(l.li, |m| {
            let buf = match mat {
                Mat::Qkv => &mut m.wqkv,
                Mat::O => &mut m.wo,
                Mat::Gu => &mut m.gu,
                Mat::Down => &mut m.down,
            };
            let row = &mut buf[(row0 + j) * cols..(row0 + j + 1) * cols];
            for g in 0..gpr {
                let f = if kind == 0 {
                    (d as f64).exp2()
                } else {
                    (k[g] as f64 * d as f64).exp2()
                } as f32;
                for x in &mut row[g * 32..(g + 1) * 32] {
                    *x *= f;
                }
            }
        })
    }
}

fn lr_factor(step: usize, total: usize, warm: usize) -> f64 {
    if step < warm {
        return (step + 1) as f64 / warm as f64;
    }
    0.1 + 0.9
        * 0.5
        * (1.0 + (std::f64::consts::PI * (step - warm) as f64 / (total - warm).max(1) as f64).cos())
}

/// Train. `train` / `held` windows of equal length; `tk_train` / `tk_held`
/// their teacher rows. Returns the best held-out checkpoint's fields.
pub fn run_genesis(
    student: &mut Student,
    train: &[Vec<u32>],
    held: &[Vec<u32>],
    tk_train: &TopK,
    tk_held: &TopK,
    log: &dyn Fn(&str),
) -> Result<GenesisOut, String> {
    let hy = student.hy.clone();
    let seq = tk_train.seq;
    let k = tk_train.k;
    if hy.bs % hy.mb != 0 {
        return Err("--bs must be a multiple of --mb".into());
    }
    let total = hy.steps.max(1);
    let count = (hy.bs * (seq - 1)) as f64;
    let mut rng = crate::sampler::SplitMix64::new(hy.seed);
    let mut perm: Vec<usize> = Vec::new();
    let mut cursor = 0usize;
    let t0 = std::time::Instant::now();
    let (ce0, kl0) = student.evaluate(held, tk_held, hy.mb)?;
    log(&format!(
        "step 0: held-out CE {ce0:.5} KL {kl0:.5} (teacher CE {:.5})",
        tk_held.ce
    ));
    let mut hist = vec![serde_json::json!({"step": 0, "held_ce": ce0, "held_kl": kl0})];
    let mut best = (ce0, 0usize, student.snapshot());
    let mut run_kl = 0f64;
    let mut since = 0usize;
    for step in 0..total {
        let f = lr_factor(step, total, hy.warmup);
        student.zero_grads();
        let mut kl_step = 0f64;
        for _ in 0..hy.bs / hy.mb {
            let mut idx = Vec::with_capacity(hy.mb);
            for _ in 0..hy.mb {
                if cursor >= perm.len() {
                    perm = (0..train.len()).collect();
                    for i in (1..perm.len()).rev() {
                        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                        perm.swap(i, j);
                    }
                    cursor = 0;
                }
                idx.push(perm[cursor]);
                cursor += 1;
            }
            let ids: Vec<u32> = idx.iter().flat_map(|&i| train[i].iter().copied()).collect();
            let pw = tk_train.per_window();
            let lp: Vec<f32> = idx
                .iter()
                .flat_map(|&i| tk_train.lp[i * pw..(i + 1) * pw].iter().copied())
                .collect();
            let ix: Vec<u32> = idx
                .iter()
                .flat_map(|&i| tk_train.ix[i * pw..(i + 1) * pw].iter().copied())
                .collect();
            kl_step += student.fwd_bwd(&ids, hy.mb, seq, &lp, &ix, k, count)?;
        }
        student.apply(hy.lr * f, (step + 1) as u64)?;
        run_kl += kl_step / count;
        since += 1;
        let done = step + 1;
        if done % hy.eval_every == 0 || done == total {
            let (ce, kl) = student.evaluate(held, tk_held, hy.mb)?;
            log(&format!(
                "step {done}/{total}: train KL {:.5}, held-out CE {ce:.5} KL {kl:.5} ({:.0} s, {:.1} s/step)",
                run_kl / since as f64,
                t0.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64() / done as f64
            ));
            hist.push(serde_json::json!({"step": done, "train_kl": run_kl / since as f64, "held_ce": ce, "held_kl": kl}));
            run_kl = 0.0;
            since = 0;
            if ce < best.0 {
                best = (ce, done, student.snapshot());
            }
        }
    }
    log(&format!(
        "best held-out CE {:.5} at step {} (step 0: {ce0:.5}, teacher {:.5})",
        best.0, best.1, tk_held.ce
    ));
    let (a, b, nn) = best.2;
    let rows = student
        .lins
        .iter()
        .zip(a.into_iter().zip(b))
        .filter(|(l, _)| l.trained)
        .map(|(l, (a, b))| {
            (
                l.name.clone(),
                a,
                if hy.train_step { b } else { Vec::new() },
            )
        })
        .collect();
    let norms = if hy.train_norms {
        student
            .norms
            .iter()
            .zip(nn)
            .map(|(n, v)| (n.name.clone(), v))
            .collect()
    } else {
        Vec::new()
    };
    Ok(GenesisOut {
        rows,
        norms,
        report: serde_json::json!({
            "best_held_ce": best.0, "best_step": best.1, "held_ce_step0": ce0, "teacher_held_ce": tk_held.ce,
            "steps": total, "bs": hy.bs, "mb": hy.mb, "lr": hy.lr, "train_step": hy.train_step,
            "train_norms": hy.train_norms, "seconds": t0.elapsed().as_secs_f64(), "hist": hist,
        }),
    })
}
