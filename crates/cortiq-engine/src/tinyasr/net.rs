//! The encoders of TinyASR as a short list of operations over frame rows,
//! and the host that runs it.
//!
//! The packs come in two architectures — Zipformer2 (six stacks) and a
//! causal Zapformer (four stacks) — with little in common but their parts:
//! matrix products, attention with relative positions, gates, depthwise
//! convolutions, norms, blends. [`Program`] spells a pack's encoder out in
//! those parts, so a device needs one small set of kernels for both.
//!
//! A plane ([`Reg`]) holds `cols` values for every frame at `1/ds` of the
//! encoder's frame rate, segments back to back: products see all the
//! segments of a batch at once, everything that looks along time stays
//! inside a segment, and nothing is padded.

use super::grid::{Body, Isa};
use super::pack::{Data, Weights};
use crate::gigaam::ops::{self, Shared, par};
use crate::pool::Pool;
use crate::qtensor::sgemm_public;
use cortiq_core::quant::f16_to_f32;
use std::sync::Arc;

pub(crate) const N_MEL: usize = 80;
/// Mel bins left after the front end's convolutions.
pub(crate) const BINS: usize = 19;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Act {
    None,
    Silu,
    /// ln(1 + e^(x−4)) − 0.08x − 0.035
    SwooshL,
    /// ln(1 + e^(x−1)) − 0.08x − 0.313261687
    SwooshR,
    /// SwooshR(4x) / 4
    Swash,
    /// x·Φ(x)
    Gelu,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Gate {
    One,
    Sigmoid,
    Tanh,
}

/// A plane of frames: rows at `1/ds` of the frame rate, `cols` wide, in storage `buf`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reg {
    pub ds: usize,
    pub cols: usize,
    pub buf: usize,
}

/// A matrix of the pack: `[rows][cols]`, transposed from the stored one if `t`.
pub(crate) struct Mat {
    pub tensor: usize,
    pub t: bool,
    pub rows: usize,
    pub cols: usize,
    pub bias: Vec<f32>,
}

/// Relative-position keys: `[heads][dims][2·reach − 1]`, the middle one for "the same frame".
pub(crate) struct Positions {
    pub reach: usize,
    pub keys: Vec<f32>,
}

/// Convolution along time by channel: `out[t] = bias + Σ_k taps[k]·x[t − back + k]`.
pub(crate) struct Taps {
    pub k: usize,
    pub back: usize,
    /// `[k][c]`
    pub w: Vec<f32>,
    pub bias: Vec<f32>,
}

pub(crate) type R = usize;

pub(crate) enum Op {
    /// `dst = act(pre·src)·Wᵀ + b`
    Lin { dst: R, src: R, w: usize, act: Act, pre: f32 },
    /// `dst = ka·a + kb·b` (dst may be either)
    Add { dst: R, a: R, ka: f32, b: R, kb: f32 },
    /// `dst = a + (b − a)·s` by channel; `b` may run at a slower rate: its row serves all the frames it stands for
    Mix { dst: R, a: R, b: R, s: usize },
    /// attention weights by segment, `[heads][n][n]`, from rows `[q | k | p]` of `heads × (qd, qd, pd)`:
    /// softmax of `scale·q·k + p·positions`
    Attn { src: R, heads: usize, qd: usize, pd: usize, scale: f32, pos: usize },
    /// `dst` = the first `heads` attention maps applied to `heads` equal shares of `src`
    Apply { dst: R, src: R, heads: usize },
    /// `dst = (a[.., a_at..] + add)·f(g[.., g_at..])`
    Gate { dst: R, a: R, a_at: usize, add: Option<R>, g: R, g_at: usize, f: Gate },
    /// mean over the segment's frames so far, times `w` by channel, of the first columns of `src`
    CumMean { dst: R, src: R, w: usize },
    /// `dst = conv(src)`, plus `chunk(src)·(1 + edges)` when there is a second convolution:
    /// `edges` = `[k][c]` scales counted from the segment's first frame, then from its last
    Conv { dst: R, src: R, taps: usize, chunk: Option<(usize, usize)> },
    /// `x·scale / √(mean((x − bias)²) + eps²)` by row, in place; `bias` may be absent
    RowNorm { dst: R, src: R, bias: Option<usize>, eps: f32, scale: f32 },
    /// `(x − mean)/√(variance + 1e-5)·w + b` by row
    LayerNorm { dst: R, src: R, w: usize, b: usize },
    /// `x·(scale·√((f + t) / (f·r² + Σ mean x²)) + offset)` over the frames so far, clamped to ±5, in place
    CausalNorm { x: R, scale: f32, offset: f32, frames: f32, rms: f32 },
    /// zero the first `n` columns of the rows a segment was rounded up with
    Blank { x: R, n: usize },
    /// `dst[t] = Σ_i w[i]·src[ds·t + i]`, the last frame repeated past the end
    Down { dst: R, src: R, w: usize },
    /// copy `n` columns; the rest of `dst` is left alone (`clear`: zeroed)
    Cols { dst: R, dst_at: usize, src: R, src_at: usize, n: usize, clear: bool },
}

/// The convolutional front end: `[frames, 80]` log-mel → `[(frames − 7) / 2, dim]`.
/// Weights are kept channel-last: a patch is `[time][bin][channel]`.
pub(crate) struct Front {
    /// `[co][kt·kf·ci]`, bias, co, stride in time and in bins, zero bins on both sides
    pub conv: [(Vec<f32>, Vec<f32>, usize, usize, usize, usize); 3],
    /// `[7·7][c]`, bias, zero frames before the first (three or six of the seven)
    pub dw: (Vec<f32>, Vec<f32>),
    pub pw1: usize,
    pub pw2: usize,
    pub act: Act,
    /// over `[channel][bin]`
    pub out: usize,
    pub scale: f32,
    /// a bias norm after the projection
    pub norm: Option<(Vec<f32>, f32)>,
}

/// An operation as a device runs it ([`Program::steps`]).
pub(crate) enum Step<'a> {
    Op(&'a Op),
    /// `act(src)` in place
    Act { x: R, act: Act, pre: f32 },
    /// `y = act(alpha·src·Wᵀ + b)`, and `dst = ka·a + kb·y` when the next operation only adds it to something
    Lin { y: R, src: R, w: usize, alpha: f32, act: Act, pre: f32, add: Option<(R, R, f32, f32)> },
}

/// Segments of a batch at one rate: first row, rows, rows that stand for real frames, first value of its attention maps for one head.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Spans {
    pub segs: Vec<[i32; 4]>,
    /// the segment of every row
    pub of: Vec<i32>,
    /// attention map values for one head
    pub maps: usize,
}

impl Spans {
    pub(crate) fn new(rows: impl Iterator<Item = (usize, usize)>) -> Self {
        let mut out = Self::default();
        for (i, (n, real)) in rows.enumerate() {
            out.segs.push([out.of.len() as i32, n as i32, real as i32, out.maps as i32]);
            out.of.extend(std::iter::repeat_n(i as i32, n));
            out.maps += n * n;
        }
        out
    }
}

pub(crate) struct Program {
    /// tells one program from another
    pub key: u64,
    pub weights: Arc<Weights>,
    pub regs: Vec<Reg>,
    pub bufs: usize,
    pub mats: Vec<Mat>,
    pub vecs: Vec<Vec<f32>>,
    pub pos: Vec<Positions>,
    pub taps: Vec<Taps>,
    pub ops: Vec<Op>,
    /// none in the language listener, whose rows come ready
    pub front: Option<Front>,
    /// the plane the front end's rows go to and the one the result is read from
    pub input: R,
    pub output: R,
    /// a segment's frame count is rounded up to this many, its last frame repeated
    pub round: usize,
    /// what each language adds to every frame, `[languages][dim]`
    pub lang: Vec<f32>,
    pub dim: usize,
    bodies: std::sync::OnceLock<Vec<Body>>,
}

/// Encoder frames of `mel` mel frames.
pub(crate) fn front_frames(mel: usize) -> usize {
    mel.saturating_sub(7) / 2
}

// ---------------------------------------------------------------------
// the two architectures
// ---------------------------------------------------------------------

struct Build<'a> {
    w: &'a Weights,
    regs: Vec<Reg>,
    bufs: usize,
    mats: Vec<Mat>,
    vecs: Vec<Vec<f32>>,
    pos: Vec<Positions>,
    taps: Vec<Taps>,
    ops: Vec<Op>,
}

impl Build<'_> {
    fn floats(&self, name: &str) -> Result<Vec<f32>, String> {
        self.w.get(name).map(|t| t.floats()).ok_or_else(|| format!("TinyASR pack: no tensor {name}"))
    }

    fn scalar(&self, name: &str) -> Result<f32, String> {
        self.floats(name)?.first().copied().ok_or_else(|| format!("{name} is empty"))
    }

    fn reg(&mut self, ds: usize, cols: usize) -> R {
        self.regs.push(Reg { ds, cols, buf: self.bufs });
        self.bufs += 1;
        self.regs.len() - 1
    }

    /// The same storage seen as rows of `by` neighbouring frames.
    fn fold(&mut self, r: R, by: usize) -> R {
        let Reg { ds, cols, buf } = self.regs[r];
        self.regs.push(Reg { ds: ds * by, cols: cols * by, buf });
        self.regs.len() - 1
    }

    fn mat(&mut self, prefix: &str) -> Result<usize, String> {
        let name = format!("{prefix}.weight");
        let tensor = self.w.index(&name).ok_or_else(|| format!("TinyASR pack: no tensor {name}"))?;
        let shape = &self.w.tensors[tensor].shape;
        let (rows, cols) = (shape[0], shape[1..].iter().product());
        let bias = if self.w.index(&format!("{prefix}.bias")).is_some() { self.floats(&format!("{prefix}.bias"))? } else { Vec::new() };
        if !bias.is_empty() && bias.len() != rows {
            return Err(format!("{prefix}: a bias of {} for {rows} rows", bias.len()));
        }
        self.mats.push(Mat { tensor, t: false, rows, cols, bias });
        Ok(self.mats.len() - 1)
    }

    fn vec(&mut self, v: Vec<f32>) -> usize {
        self.vecs.push(v);
        self.vecs.len() - 1
    }

    fn named(&mut self, name: &str) -> Result<usize, String> {
        let v = self.floats(name)?;
        Ok(self.vec(v))
    }

    fn lin(&mut self, dst: R, src: R, prefix: &str, act: Act, pre: f32) -> Result<(), String> {
        let w = self.mat(prefix)?;
        let (m, d, s) = (&self.mats[w], self.regs[dst], self.regs[src]);
        if m.rows != d.cols || m.cols != s.cols || d.ds != s.ds {
            return Err(format!("{prefix}: {}×{} between planes of {} and {}", m.rows, m.cols, s.cols, d.cols));
        }
        self.ops.push(Op::Lin { dst, src, w, act, pre });
        Ok(())
    }

    /// `[c][1][k]` as taps reaching `back` frames into the past.
    fn conv(&mut self, prefix: &str, back: impl Fn(usize) -> usize) -> Result<usize, String> {
        let w = self.floats(&format!("{prefix}.weight"))?;
        let shape = &self.w.get(&format!("{prefix}.weight")).unwrap().shape;
        let (c, k) = (shape[0], w.len() / shape[0]);
        let name = format!("{prefix}.bias");
        let bias = if self.w.index(&name).is_some() { self.floats(&name)? } else { vec![0.0; c] };
        self.taps.push(Taps { k, back: back(k), w: flip(&w, c, k), bias });
        Ok(self.taps.len() - 1)
    }

    /// Its 7×7 convolution looks three frames ahead in both, in the causal Zapformer too.
    fn front(&mut self, zap: bool) -> Result<Front, String> {
        let p = "encoder_embed";
        let mut conv = Vec::new();
        // the activations sit between the convolutions, at different indices in the two files
        let ids: Vec<usize> = (0..12).filter(|i| self.w.index(&format!("{p}.conv.{i}.weight")).is_some()).collect();
        if ids.len() != 3 {
            return Err("TinyASR pack: a front end of three convolutions is expected".into());
        }
        for (n, i) in ids.into_iter().enumerate() {
            let name = format!("{p}.conv.{i}.weight");
            let w = self.floats(&name)?;
            let s = self.w.get(&name).unwrap().shape.clone();
            let (co, ci) = (s[0], s[1]);
            let mut last = vec![0f32; w.len()];
            for o in 0..co {
                for c in 0..ci {
                    for k in 0..9 {
                        last[(o * 9 + k) * ci + c] = w[(o * ci + c) * 9 + k];
                    }
                }
            }
            let (st, sf) = [(1, 1), (2, 2), (1, 2)][n];
            conv.push((last, self.floats(&format!("{p}.conv.{i}.bias"))?, co, st, sf, (n == 0) as usize));
        }
        let dw = self.floats(&format!("{p}.convnext.depthwise_conv.weight"))?;
        let c = conv[2].2;
        let norm = match self.w.index(&format!("{p}.out_norm.bias")) {
            Some(_) => Some((self.floats(&format!("{p}.out_norm.bias"))?, self.scalar(&format!("{p}.out_norm.log_scale"))?.exp())),
            None => None,
        };
        Ok(Front {
            conv: conv.try_into().map_err(|_| "three convolutions")?,
            dw: (flip(&dw, c, 49), self.floats(&format!("{p}.convnext.depthwise_conv.bias"))?),
            pw1: self.mat(&format!("{p}.convnext.pointwise_conv1"))?,
            pw2: self.mat(&format!("{p}.convnext.pointwise_conv2"))?,
            act: if zap { Act::Swash } else { Act::SwooshL },
            out: self.mat(&format!("{p}.out"))?,
            scale: if zap { 0.15 } else { 1.0 },
            norm,
        })
    }

    fn finish(self, weights: Arc<Weights>, front: Option<Front>, input: R, output: R, round: usize) -> Result<Program, String> {
        let lang = if front.is_some() { self.floats("lang_embed.weight")? } else { Vec::new() };
        let dim = self.regs[input].cols;
        let Build { regs, bufs, mats, vecs, pos, taps, ops, .. } = self;
        static KEY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let key = KEY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Program { key, weights, regs, bufs, mats, vecs, pos, taps, ops, front, input, output, round, lang, dim, bodies: Default::default() })
    }
}

/// `[c][k]` → `[k][c]`.
fn flip(w: &[f32], c: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0f32; c * k];
    for i in 0..c {
        for j in 0..k {
            out[j * c + i] = w[i * k + j];
        }
    }
    out
}

/// Settings of a pack by name, one integer each.
pub(crate) type Cfg = std::collections::BTreeMap<String, i64>;

fn stacks(cfg: &Cfg, key: &str) -> Result<Vec<usize>, String> {
    let n = cfg.get("n_stacks").copied().unwrap_or(0).clamp(0, 16);
    (0..n).map(|i| cfg.get(&format!("{key}.{i}")).map(|v| *v as usize).ok_or_else(|| format!("TinyASR pack: no setting {key}.{i}"))).collect()
}

impl Program {
    /// The language listener: Whisper's encoder without its convolutions, its
    /// rows after the last norm. Attention looks both ways and knows no
    /// positions but those already in its input.
    pub(crate) fn listener(w: Arc<Weights>, max_frames: usize) -> Result<Self, String> {
        const HEAD: usize = 64;
        let mut b = Build { w: &w, regs: vec![], bufs: 0, mats: vec![], vecs: vec![], pos: vec![], taps: vec![], ops: vec![] };
        let dim = b.floats("norm.weight")?.len();
        let wide = b.floats("layers.0.fc1.bias")?.len();
        let (x, t, qk, v, y, f, o) = (b.reg(1, dim), b.reg(1, dim), b.reg(1, 2 * dim), b.reg(1, dim), b.reg(1, dim), b.reg(1, wide), b.reg(1, dim));
        let norm = |b: &mut Build, name: &str| -> Result<(), String> {
            let (w, bias) = (b.named(&format!("{name}.weight"))?, b.named(&format!("{name}.bias"))?);
            b.ops.push(Op::LayerNorm { dst: t, src: x, w, b: bias });
            Ok(())
        };
        for l in (0..).take_while(|l| w.index(&format!("layers.{l}.qk.weight")).is_some()) {
            let p = format!("layers.{l}");
            norm(&mut b, &format!("{p}.norm1"))?;
            b.lin(qk, t, &format!("{p}.qk"), Act::None, 1.0)?;
            b.lin(v, t, &format!("{p}.v"), Act::None, 1.0)?;
            b.pos.push(Positions { reach: max_frames, keys: vec![0.0] });
            b.ops.push(Op::Attn { src: qk, heads: dim / HEAD, qd: HEAD, pd: 0, scale: (HEAD as f32).powf(-0.5), pos: b.pos.len() - 1 });
            b.ops.push(Op::Apply { dst: y, src: v, heads: dim / HEAD });
            b.lin(o, y, &format!("{p}.o"), Act::None, 1.0)?;
            b.ops.push(Op::Add { dst: x, a: x, ka: 1.0, b: o, kb: 1.0 });
            norm(&mut b, &format!("{p}.norm2"))?;
            b.lin(f, t, &format!("{p}.fc1"), Act::None, 1.0)?;
            b.lin(o, f, &format!("{p}.fc2"), Act::Gelu, 1.0)?;
            b.ops.push(Op::Add { dst: x, a: x, ka: 1.0, b: o, kb: 1.0 });
        }
        norm(&mut b, "norm")?;
        b.finish(w.clone(), None, x, t, 1)
    }

    pub(crate) fn new(w: Arc<Weights>, cfg: &Cfg, max_frames: usize) -> Result<Self, String> {
        if cfg.contains_key("arch") { zapformer(w, cfg, max_frames) } else { zipformer(w, cfg, max_frames) }
    }

    /// The operations with what a device does in one pass put together: an
    /// activation goes with the product before it, a sum with the product it adds.
    pub(crate) fn steps(&self) -> Vec<Step<'_>> {
        let mut out: Vec<Step> = Vec::new();
        let mut i = 0;
        while i < self.ops.len() {
            let Op::Lin { dst, src, w, act, pre } = self.ops[i] else {
                out.push(Step::Op(&self.ops[i]));
                i += 1;
                continue;
            };
            let mut alpha = pre;
            if act != Act::None {
                alpha = 1.0;
                match out.last_mut() {
                    Some(Step::Lin { y, act: a, pre: p, add: None, .. }) if self.regs[*y].buf == self.regs[src].buf => (*a, *p) = (act, pre),
                    _ => out.push(Step::Act { x: src, act, pre }),
                }
            }
            let mut add = None;
            if let Some(Op::Add { dst: d, a, ka, b, kb }) = self.ops.get(i + 1) {
                if *b == dst && self.regs[*a].buf != self.regs[dst].buf && self.regs[*d].buf != self.regs[dst].buf && self.overwritten(i + 2, dst) {
                    add = Some((*d, *a, *ka, *kb));
                    i += 1;
                }
            }
            out.push(Step::Lin { y: dst, src, w, alpha, act: Act::None, pre: 1.0, add });
            i += 1;
        }
        out
    }

    /// Is plane `r` written anew after operation `from` before anything reads it (or never read again)?
    fn overwritten(&self, from: usize, r: R) -> bool {
        let same = |x: R| self.regs[x].buf == self.regs[r].buf;
        for op in &self.ops[from..] {
            let (reads, writes): (Vec<R>, R) = match *op {
                Op::Lin { dst, src, .. } | Op::Down { dst, src, .. } | Op::Apply { dst, src, .. } | Op::CumMean { dst, src, .. } | Op::Conv { dst, src, .. } | Op::RowNorm { dst, src, .. } | Op::LayerNorm { dst, src, .. } => (vec![src], dst),
                Op::Add { dst, a, b, .. } | Op::Mix { dst, a, b, .. } => (vec![a, b], dst),
                Op::Attn { src, .. } => (vec![src], src),
                Op::Gate { dst, a, add, g, .. } => (vec![a, g, add.unwrap_or(a)], dst),
                Op::CausalNorm { x, .. } | Op::Blank { x, .. } => (vec![x], x),
                // a part of the plane is written
                Op::Cols { dst, src, .. } => (vec![src, dst], dst),
            };
            if reads.into_iter().any(same) {
                return false;
            }
            if same(writes) {
                return true;
            }
        }
        !same(self.output)
    }

    /// Where the segments of `frames` lie in a plane at `1/ds`.
    pub(crate) fn spans(&self, frames: &[usize], ds: usize) -> Spans {
        Spans::new(frames.iter().map(|&n| (self.rows(n, ds), n.div_ceil(ds))))
    }

    /// Rows of a segment of `frames` encoder frames in a plane at `1/ds`.
    pub(crate) fn rows(&self, frames: usize, ds: usize) -> usize {
        (frames.div_ceil(self.round) * self.round).div_ceil(ds)
    }
}

/// The causal Zapformer. A stack at `1/ds` folds `ds` frames into a row,
/// works in its own width behind an orthogonal projection, and adds its
/// result back through the same matrix.
fn zapformer(w: Arc<Weights>, cfg: &Cfg, max_frames: usize) -> Result<Program, String> {
    let (dims, layers, ds) = (stacks(cfg, "encoder_dim")?, stacks(cfg, "num_encoder_layers")?, stacks(cfg, "downsampling_factor")?);
    let (heads, qd, vd, pd) = (stacks(cfg, "num_heads")?, stacks(cfg, "query_head_dim")?, stacks(cfg, "value_head_dim")?, stacks(cfg, "pos_head_dim")?);
    let round = ds.iter().copied().max().unwrap_or(1);
    let max_frames = max_frames.div_ceil(round) * round;
    let mut b = Build { w: &w, regs: vec![], bufs: 0, mats: vec![], vecs: vec![], pos: vec![], taps: vec![], ops: vec![] };
    let front = b.front(true)?;
    let x = b.reg(1, *dims.first().ok_or("no stacks")?);
    for i in 0..dims.len() {
        let p = format!("encoder.encoders.{i}");
        let (dim, ds, h, qd, nv, pd) = (dims[i], ds[i], heads[i], qd[i], heads[i] * vd[i], pd[i]);
        let ff = b.w.get(&format!("{p}.layers.0.feed_forward1.in_proj.weight")).ok_or("no feed-forward")?.shape[0];
        let full = if ds == 1 { x } else { b.fold(x, ds) };
        let (src, h0, sum, t1, t2) = (b.reg(ds, dim), b.reg(ds, dim), b.reg(ds, dim), b.reg(ds, dim), b.reg(ds, dim));
        let (wide, qkp, vg) = (b.reg(ds, ff), b.reg(ds, h * (2 * qd + pd)), b.reg(ds, 3 * nv));
        let (v1, v2, v3) = (b.reg(ds, nv), b.reg(ds, nv), b.reg(ds, nv));
        let conv = b.reg(ds, 2 * dim);
        b.lin(src, full, &format!("{p}.proj"), Act::None, 1.0)?;
        let proj = b.mats.len() - 1;
        let scales = b.floats(&format!("{p}.residual_scales"))?;
        let input = b.scalar(&format!("{p}.input_scale"))?.clamp(0.5, 2.0);
        let n = layers[i];
        b.ops.push(Op::Add { dst: sum, a: src, ka: scales[0].clamp(-1.0, -0.5), b: src, kb: 0.0 });
        b.ops.push(Op::Add { dst: src, a: src, ka: input, b: src, kb: 0.0 });
        for l in 0..n {
            let p = format!("{p}.layers.{l}");
            let a = format!("{p}.self_attn");
            // s = h + ff1(h)
            b.lin(wide, src, &format!("{p}.feed_forward1.in_proj"), Act::None, 1.0)?;
            b.lin(t1, wide, &format!("{p}.feed_forward1.out_proj"), Act::Silu, 1.0)?;
            b.ops.push(Op::Add { dst: h0, a: src, ka: 1.0, b: t1, kb: 1.0 });
            // attention: queries and keys from the layer's input, values from s
            let (scale, eps) = (b.scalar(&format!("{a}.in_norm.scale"))?, b.scalar(&format!("{a}.in_norm.eps"))?);
            b.ops.push(Op::RowNorm { dst: t1, src, bias: None, eps, scale });
            b.lin(qkp, t1, &format!("{a}.qkp_in_proj"), Act::None, 1.0)?;
            let pos = {
                let w = b.floats(&format!("{a}.rel_pos.weight"))?;
                b.pos.push(zap_positions(&w, h, pd, max_frames / ds));
                b.pos.len() - 1
            };
            b.ops.push(Op::Attn { src: qkp, heads: h, qd, pd, scale: (qd as f32).powf(-0.5), pos });
            b.lin(vg, h0, &format!("{a}.vg_in_proj"), Act::None, 1.0)?;
            b.ops.push(Op::Gate { dst: v1, a: vg, a_at: 0, add: None, g: vg, g_at: nv, f: Gate::Sigmoid });
            b.ops.push(Op::Apply { dst: v2, src: v1, heads: h });
            let m = b.named(&format!("{a}.weighted_mean.weights"))?;
            b.ops.push(Op::CumMean { dst: v3, src: v1, w: m });
            b.ops.push(Op::Gate { dst: v1, a: v2, a_at: 0, add: Some(v3), g: vg, g_at: 2 * nv, f: Gate::Sigmoid });
            b.lin(t1, v1, &format!("{a}.out_proj"), Act::None, 1.0)?;
            b.ops.push(Op::Add { dst: h0, a: h0, ka: 1.0, b: t1, kb: 1.0 });
            if b.w.index(&format!("{p}.conv_module.in_proj.weight")).is_some() {
                let c = format!("{p}.conv_module");
                b.lin(conv, h0, &format!("{c}.in_proj"), Act::None, 3.0)?;
                b.ops.push(Op::Blank { x: conv, n: dim });
                let taps = b.conv(&format!("{c}.depthwise_conv"), |k| k - 1)?;
                b.ops.push(Op::Conv { dst: t1, src: conv, taps, chunk: None });
                let m = b.named(&format!("{c}.weighted_mean.weights"))?;
                b.ops.push(Op::CumMean { dst: t2, src: conv, w: m });
                b.ops.push(Op::Gate { dst: t1, a: t1, a_at: 0, add: Some(t2), g: conv, g_at: dim, f: Gate::Sigmoid });
                b.lin(t2, t1, &format!("{c}.out_proj"), Act::Silu, 1.0)?;
                b.ops.push(Op::Add { dst: h0, a: h0, ka: 1.0, b: t2, kb: 1.0 });
                b.lin(wide, h0, &format!("{p}.feed_forward2.in_proj"), Act::None, 1.0)?;
                b.lin(t1, wide, &format!("{p}.feed_forward2.out_proj"), Act::Silu, 1.0)?;
                b.ops.push(Op::Add { dst: h0, a: h0, ka: 1.0, b: t1, kb: 1.0 });
            }
            // a quarter of the way from the layer's input, then the norm over the frames so far
            b.ops.push(Op::Add { dst: src, a: src, ka: 0.75, b: h0, kb: 0.25 });
            let s = |b: &Build, k: &str| b.scalar(&format!("{p}.norm.{k}"));
            b.ops.push(Op::CausalNorm {
                x: src,
                scale: s(&b, "scale")?.clamp(0.05, 2.0),
                offset: s(&b, "offset")?.clamp(0.0, 10.0),
                frames: 100.0 * s(&b, "ballast_frames")?.clamp(0.0, 5.0),
                rms: s(&b, "ballast_rms")?.clamp(0.0, 10.0),
            });
            let lo = if l + 1 < n { 0.0 } else { (1.0 / n as f32).min(0.5) };
            b.ops.push(Op::Add { dst: sum, a: sum, ka: 1.0, b: src, kb: scales[l + 1].clamp(lo, 1.0) });
        }
        let back = b.reg(ds, dims[0] * ds);
        let (tensor, rows, cols) = (b.mats[proj].tensor, b.mats[proj].cols, b.mats[proj].rows);
        b.mats.push(Mat { tensor, t: true, rows, cols, bias: Vec::new() });
        b.ops.push(Op::Lin { dst: back, src: sum, w: b.mats.len() - 1, act: Act::None, pre: 1.0 });
        b.ops.push(Op::Add { dst: full, a: full, ka: 1.0, b: back, kb: 1.0 });
    }
    let od = cfg.get("output_downsampling_factor").copied().unwrap_or(2) as usize;
    let last = b.fold(x, od);
    let out = b.reg(od, dims[0] * od);
    let (scale, eps) = (b.scalar("encoder.out_norm.scale")?, b.scalar("encoder.out_norm.eps")?);
    b.ops.push(Op::RowNorm { dst: out, src: last, bias: None, eps: eps.clamp(0.0, 10.0), scale: scale.clamp(0.05, 1.0) });
    b.finish(w.clone(), Some(front), x, out, round)
}

/// Zipformer2: stacks at their own rates and widths, each blended with its
/// input; a layer shares one set of attention maps between three uses.
fn zipformer(w: Arc<Weights>, cfg: &Cfg, max_frames: usize) -> Result<Program, String> {
    let (dims, layers, ds) = (stacks(cfg, "encoder_dim")?, stacks(cfg, "num_encoder_layers")?, stacks(cfg, "downsampling_factor")?);
    let (heads, qd, vd, pd) = (stacks(cfg, "num_heads")?, stacks(cfg, "query_head_dim")?, stacks(cfg, "value_head_dim")?, stacks(cfg, "pos_head_dim")?);
    let pos_dim = cfg.get("pos_dim").copied().unwrap_or(48) as usize;
    let mut b = Build { w: &w, regs: vec![], bufs: 0, mats: vec![], vecs: vec![], pos: vec![], taps: vec![], ops: vec![] };
    let front = b.front(false)?;
    let input = b.reg(1, *dims.first().ok_or("no stacks")?);
    let mut at = input;
    let mut outputs = Vec::new();
    for i in 0..dims.len() {
        let (dim, ds, h, qd, nv, pd) = (dims[i], ds[i], heads[i], qd[i], heads[i] * vd[i], pd[i]);
        // the width changes by cutting or by zeros
        let full = b.reg(1, dim);
        let n = dim.min(b.regs[at].cols);
        b.ops.push(Op::Cols { dst: full, dst_at: 0, src: at, src_at: 0, n, clear: true });
        let base = format!("encoder.encoders.{i}");
        let p = if ds > 1 { format!("{base}.encoder") } else { base.clone() };
        let src = if ds > 1 {
            let src = b.reg(ds, dim);
            let mut s = b.floats(&format!("{base}.downsample.bias"))?;
            softmax(&mut s);
            let s = b.vec(s);
            b.ops.push(Op::Down { dst: src, src: full, w: s });
            src
        } else {
            full
        };
        let rel = zip_positions(pos_dim, max_frames.div_ceil(ds));
        let (s, t1, t2) = (b.reg(ds, dim), b.reg(ds, dim), b.reg(ds, dim));
        let qkp = b.reg(ds, h * (2 * qd + pd));
        let (v1, v2) = (b.reg(ds, nv), b.reg(ds, nv));
        let conv = b.reg(ds, 2 * dim);
        let wide: Vec<R> = (1..4)
            .map(|k| {
                let c = b.w.get(&format!("{p}.layers.0.feed_forward{k}.in_proj.weight")).map_or(0, |t| t.shape[0]);
                b.reg(ds, c)
            })
            .collect();
        let nh = b.w.get(&format!("{p}.layers.0.nonlin_attention.in_proj.weight")).ok_or("no nonlinear attention")?.shape[0] / 3;
        let (n3, n1, n2) = (b.reg(ds, 3 * nh), b.reg(ds, nh), b.reg(ds, nh));
        for l in 0..layers[i] {
            let p = format!("{p}.layers.{l}");
            let feed = |b: &mut Build, k: usize, from: R, to: R| -> Result<(), String> {
                b.lin(wide[k - 1], from, &format!("{p}.feed_forward{k}.in_proj"), Act::None, 1.0)?;
                b.lin(t1, wide[k - 1], &format!("{p}.feed_forward{k}.out_proj"), Act::SwooshL, 1.0)?;
                b.ops.push(Op::Add { dst: to, a: from, ka: 1.0, b: t1, kb: 1.0 });
                Ok(())
            };
            let attend = |b: &mut Build, k: usize| -> Result<(), String> {
                b.lin(v1, s, &format!("{p}.self_attn{k}.in_proj"), Act::None, 1.0)?;
                b.ops.push(Op::Apply { dst: v2, src: v1, heads: h });
                b.lin(t1, v2, &format!("{p}.self_attn{k}.out_proj"), Act::None, 1.0)?;
                b.ops.push(Op::Add { dst: s, a: s, ka: 1.0, b: t1, kb: 1.0 });
                Ok(())
            };
            let convolve = |b: &mut Build, k: usize| -> Result<(), String> {
                let c = format!("{p}.conv_module{k}");
                b.lin(conv, s, &format!("{c}.in_proj"), Act::None, 1.0)?;
                b.ops.push(Op::Gate { dst: t2, a: conv, a_at: 0, add: None, g: conv, g_at: dim, f: Gate::Sigmoid });
                let past = b.conv(&format!("{c}.depthwise_conv.causal_conv"), |k| k - 1)?;
                let around = b.conv(&format!("{c}.depthwise_conv.chunkwise_conv"), |k| k / 2)?;
                let e = b.floats(&format!("{c}.depthwise_conv.chunkwise_conv_scale"))?;
                let k = b.taps[around].k;
                let mut edges = flip(&e[..dim * k], dim, k);
                edges.extend(flip(&e[dim * k..], dim, k));
                let edges = b.vec(edges);
                b.ops.push(Op::Conv { dst: t1, src: t2, taps: past, chunk: Some((around, edges)) });
                b.lin(t2, t1, &format!("{c}.out_proj"), Act::SwooshR, 1.0)?;
                b.ops.push(Op::Add { dst: s, a: s, ka: 1.0, b: t2, kb: 1.0 });
                Ok(())
            };
            let a = format!("{p}.self_attn_weights");
            b.lin(qkp, src, &format!("{a}.in_proj"), Act::None, 1.0)?;
            let lp = b.floats(&format!("{a}.linear_pos.weight"))?;
            b.pos.push(Positions { reach: max_frames.div_ceil(ds), keys: product(&lp, h * pd, pos_dim, &rel) });
            b.ops.push(Op::Attn { src: qkp, heads: h, qd, pd, scale: 1.0, pos: b.pos.len() - 1 });
            feed(&mut b, 1, src, s)?;
            b.lin(n3, s, &format!("{p}.nonlin_attention.in_proj"), Act::None, 1.0)?;
            b.ops.push(Op::Gate { dst: n1, a: n3, a_at: nh, add: None, g: n3, g_at: 0, f: Gate::Tanh });
            b.ops.push(Op::Apply { dst: n2, src: n1, heads: 1 });
            b.ops.push(Op::Gate { dst: n1, a: n2, a_at: 0, add: None, g: n3, g_at: 2 * nh, f: Gate::One });
            b.lin(t1, n1, &format!("{p}.nonlin_attention.out_proj"), Act::None, 1.0)?;
            b.ops.push(Op::Add { dst: s, a: s, ka: 1.0, b: t1, kb: 1.0 });
            attend(&mut b, 1)?;
            convolve(&mut b, 1)?;
            feed(&mut b, 2, s, s)?;
            let mid = b.named(&format!("{p}.bypass_mid.bypass_scale"))?;
            b.ops.push(Op::Mix { dst: s, a: src, b: s, s: mid });
            attend(&mut b, 2)?;
            convolve(&mut b, 2)?;
            feed(&mut b, 3, s, s)?;
            let (bias, scale) = (b.named(&format!("{p}.norm.bias"))?, b.scalar(&format!("{p}.norm.log_scale"))?.exp());
            b.ops.push(Op::RowNorm { dst: s, src: s, bias: Some(bias), eps: 0.0, scale });
            let end = b.named(&format!("{p}.bypass.bypass_scale"))?;
            b.ops.push(Op::Mix { dst: src, a: src, b: s, s: end });
        }
        if ds > 1 {
            let c = b.named(&format!("{base}.out_combiner.bypass_scale"))?;
            b.ops.push(Op::Mix { dst: full, a: full, b: src, s: c });
        }
        outputs.push(full);
        at = full;
    }
    // every channel from the last stack that has it
    let widest = dims.iter().copied().max().unwrap_or(0);
    let all = b.reg(1, widest);
    let mut have = 0;
    for i in (0..dims.len()).rev() {
        if dims[i] > have {
            b.ops.push(Op::Cols { dst: all, dst_at: have, src: outputs[i], src_at: have, n: dims[i] - have, clear: false });
            have = dims[i];
        }
    }
    let mut s = b.floats("encoder.downsample_output.bias")?;
    softmax(&mut s);
    let out = b.reg(s.len(), widest);
    let s = b.vec(s);
    b.ops.push(Op::Down { dst: out, src: all, w: s });
    b.finish(w.clone(), Some(front), input, out, 1)
}

fn softmax(v: &mut [f32]) {
    let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = v.iter().map(|x| (x - m).exp()).sum();
    v.iter_mut().for_each(|x| *x = (*x - m).exp() / z);
}

/// `[rows][k]·[k][n]`.
fn product(a: &[f32], rows: usize, k: usize, b: &[f32]) -> Vec<f32> {
    let n = b.len() / k;
    let mut out = vec![0f32; rows * n];
    sgemm_public(rows, n, k, 1.0, a, k, b, n, false, &mut out, n);
    out
}

/// Zipformer's position encoding, `[dim][2·reach − 1]`.
fn zip_positions(dim: usize, reach: usize) -> Vec<f32> {
    let n = 2 * reach - 1;
    let mut out = vec![0f32; dim * n];
    let squeeze = (dim as f64).sqrt();
    let stretch = dim as f64 / (2.0 * std::f64::consts::PI);
    for j in 0..n {
        let x = j as f64 - (reach as f64 - 1.0);
        let y = squeeze * x.signum() * if x == 0.0 { 0.0 } else { (x.abs() + squeeze).ln() - squeeze.ln() };
        let angle = (y / stretch).atan();
        for f in 0..dim / 2 {
            let a = angle * (f + 1) as f64;
            out[2 * f * n + j] = a.cos() as f32;
            out[(2 * f + 1) * n + j] = a.sin() as f32;
        }
        out[(dim - 1) * n + j] = 1.0;
    }
    out
}

/// Zapformer's: `[heads][dims][2F]` weights over the transforms of `F`
/// triangular frequency bins, cosines first.
fn zap_positions(w: &[f32], heads: usize, dims: usize, reach: usize) -> Positions {
    let nf = w.len() / (heads * dims * 2);
    let (lo, hi) = (0.001f64.ln(), 1.001f64.ln());
    let mut freqs: Vec<f64> = (0..nf).map(|i| std::f64::consts::PI * ((lo + (hi - lo) * i as f64 / (nf - 1) as f64).exp() - 0.001)).collect();
    freqs[0] = 0.0;
    let gap: Vec<f64> = freqs.windows(2).map(|p| p[1] - p[0]).collect();
    let n = 2 * reach - 1;
    let mut basis = vec![0f32; 2 * nf * n];
    for (f, &c) in freqs.iter().enumerate() {
        let (wl, wr) = (gap[f.max(1) - 1], gap[f.min(nf - 2)]);
        let whole = 0.5 * (wl + wr);
        for j in 0..n {
            let t = j as f64 - (reach as f64 - 1.0);
            let (re, im) = if t == 0.0 {
                (whole, 0.0)
            } else {
                let (a, r, l, t2) = (c * t, (c - wr) * t, (c + wl) * t, t * t);
                ((a.cos() - r.cos()) / (wr * t2) + (a.cos() - l.cos()) / (wl * t2), (a.sin() - r.sin()) / (wr * t2) + (a.sin() - l.sin()) / (wl * t2))
            };
            basis[f * n + j] = (re / whole) as f32;
            basis[(nf + f) * n + j] = (im / whole) as f32;
        }
    }
    Positions { reach, keys: product(w, heads * dims, 2 * nf, &basis) }
}

// ---------------------------------------------------------------------
// the host
// ---------------------------------------------------------------------

/// `a·b + c`, fused where every processor of the kind has it.
#[inline(always)]
fn ma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_arch = "aarch64") { a.mul_add(b, c) } else { a * b + c }
}

/// ln(1 + eˣ): x or 0, and the eighth power of a polynomial in |x| for
/// ln(1 + e^−|x|), within 5e-5 everywhere — a hundredth of the step the
/// products after it round to.
#[inline(always)]
fn softplus(x: f32) -> f32 {
    let a = if x > 0.0 { x } else { -x };
    let a = if a < 11.0 { a } else { 11.0 };
    let q = ma(a, 6.572_345_5e-6, -2.110_391_4e-4);
    let q = ma(a, ma(a, ma(a, ma(a, q, 2.249_351_9e-3), -6.395_164_3e-3), -0.085_925_86), 0.955_211_2);
    let q = q * q;
    let q = q * q;
    ma(q, q, if x > 0.0 { x } else { 0.0 })
}

#[inline(always)]
fn swoosh_body(x: &mut [f32], pre: f32, shift: f32, off: f32, post: f32) {
    for v in x {
        let z = *v * pre;
        *v = (ma(z, -0.08, softplus(z - shift)) - off) * post;
    }
}

#[inline(always)]
fn tanh_mul_body(x: &mut [f32], g: &[f32]) {
    for (v, g) in x.iter_mut().zip(g) {
        let e = ops::exp_f(-2.0 * *g);
        *v *= (1.0 - e) / (1.0 + e);
    }
}

/// `y += a·x` over the four position queries at once.
#[inline(always)]
fn axpy4_body(y: &mut [f32], a: &[f32], x: &[f32], stride: usize) {
    let n = y.len();
    let (x0, x1, x2, x3) = (&x[..n], &x[stride..stride + n], &x[2 * stride..2 * stride + n], &x[3 * stride..3 * stride + n]);
    for i in 0..n {
        y[i] = ma(a[3], x3[i], ma(a[2], x2[i], ma(a[1], x1[i], ma(a[0], x0[i], y[i]))));
    }
}

/// `y += Σ x[p..]·w[q..]` over the pairs `(p, q)`, four of them a pass.
#[inline(always)]
fn taps_body(y: &mut [f32], x: &[f32], w: &[f32], at: &[(usize, usize)]) {
    let n = y.len();
    let mut four = at.chunks_exact(4);
    for p in &mut four {
        let (x0, x1, x2, x3) = (&x[p[0].0..][..n], &x[p[1].0..][..n], &x[p[2].0..][..n], &x[p[3].0..][..n]);
        let (w0, w1, w2, w3) = (&w[p[0].1..][..n], &w[p[1].1..][..n], &w[p[2].1..][..n], &w[p[3].1..][..n]);
        for i in 0..n {
            y[i] = ma(x3[i], w3[i], ma(x2[i], w2[i], ma(x1[i], w1[i], ma(x0[i], w0[i], y[i]))));
        }
    }
    for p in four.remainder() {
        let (x, w) = (&x[p.0..][..n], &w[p.1..][..n]);
        for i in 0..n {
            y[i] = ma(x[i], w[i], y[i]);
        }
    }
}

/// x·Φ(x), the error function by Abramowitz and Stegun's 7.1.26 (1.5e-7).
#[inline(always)]
fn gelu_body(x: &mut [f32]) {
    for v in x {
        let z = v.abs() * std::f32::consts::FRAC_1_SQRT_2;
        let t = 1.0 / (1.0 + 0.327_591_1 * z);
        let p = t * ma(t, ma(t, ma(t, ma(t, 1.061_405_4, -1.453_152), 1.421_413_7), -0.284_496_74), 0.254_829_6);
        let tail = 0.5 * p * ops::exp_f(-z * z);
        *v *= if *v < 0.0 { tail } else { 1.0 - tail };
    }
}

#[inline(always)]
fn layer_norm_body(y: &mut [f32], x: &[f32], w: &[f32], b: &[f32]) {
    let n = x.len() as f32;
    let (mut sums, mut squares) = ([0f32; 16], [0f32; 16]);
    for x in x.chunks_exact(16) {
        for i in 0..16 {
            sums[i] += x[i];
        }
    }
    let rest = x.chunks_exact(16).remainder();
    let mean = (sums.iter().sum::<f32>() + rest.iter().sum::<f32>()) / n;
    for x in x.chunks_exact(16) {
        for i in 0..16 {
            squares[i] = ma(x[i] - mean, x[i] - mean, squares[i]);
        }
    }
    let var = (squares.iter().sum::<f32>() + rest.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>()) / n;
    let k = 1.0 / (var + 1e-5).sqrt();
    for (((y, x), w), b) in y.iter_mut().zip(x).zip(w).zip(b) {
        *y = ma((*x - mean) * k, *w, *b);
    }
}

ops::simd_fn!(gelu, gelu_body, (x: &mut [f32]));
ops::simd_fn!(layer_norm, layer_norm_body, (y: &mut [f32], x: &[f32], w: &[f32], b: &[f32]));
ops::simd_fn!(swoosh, swoosh_body, (x: &mut [f32], pre: f32, shift: f32, off: f32, post: f32));
ops::simd_fn!(tanh_mul, tanh_mul_body, (x: &mut [f32], g: &[f32]));
ops::simd_fn!(axpy4, axpy4_body, (y: &mut [f32], a: &[f32], x: &[f32], stride: usize));
ops::simd_fn!(taps, taps_body, (y: &mut [f32], x: &[f32], w: &[f32], at: &[(usize, usize)]));

pub(crate) fn activate(x: &mut [f32], act: Act, pre: f32) {
    if act != Act::SwooshL && act != Act::SwooshR && act != Act::Swash && pre != 1.0 {
        ops::scale(x, pre);
    }
    match act {
        Act::None => {}
        Act::Silu => ops::silu(x),
        Act::Gelu => gelu(x),
        Act::SwooshL => swoosh(x, pre, 4.0, 0.035, 1.0),
        Act::SwooshR => swoosh(x, pre, 1.0, 0.313_261_7, 1.0),
        Act::Swash => swoosh(x, 4.0 * pre, 1.0, 0.313_261_7, 0.25),
    }
}

/// A row of a stored matrix, or of its transpose.
fn fill_rows(p: &Program, m: &Mat, r0: usize, r1: usize, out: &mut [f32]) {
    let t = &p.weights.tensors[m.tensor];
    if m.t {
        // only the small stack projections are used both ways
        let d = t.floats();
        for (r, row) in (r0..r1).zip(out.chunks_exact_mut(m.cols)) {
            for (c, v) in row.iter_mut().enumerate() {
                *v = d[c * m.rows + r];
            }
        }
        return;
    }
    match &t.data {
        Data::Codes(c) => {
            for (r, row) in (r0..r1).zip(out.chunks_exact_mut(m.cols)) {
                c.row(r, row);
            }
        }
        Data::F16(v) => {
            for (o, b) in out.iter_mut().zip(&v[r0 * m.cols..r1 * m.cols]) {
                *o = f16_to_f32(*b);
            }
        }
    }
}

impl Program {
    /// Matrix `m` as floats.
    pub(crate) fn dense(&self, m: usize) -> Vec<f32> {
        let m = &self.mats[m];
        let mut out = vec![0f32; m.rows * m.cols];
        fill_rows(self, m, 0, m.rows, &mut out);
        out
    }

    /// The front end's projection for rows of `[bin][channel]` instead of `[channel][bin]`.
    pub(crate) fn front_projection(&self) -> Vec<f32> {
        let Some(front) = &self.front else { return Vec::new() };
        let m = &self.mats[front.out];
        let (w, c) = (self.dense(front.out), m.cols / BINS);
        let mut out = vec![0f32; w.len()];
        for (o, w) in out.chunks_exact_mut(m.cols).zip(w.chunks_exact(m.cols)) {
            for (i, v) in w.iter().enumerate() {
                o[i % BINS * c + i / BINS] = *v;
            }
        }
        out
    }

    /// `y[n, rows] = x[n, cols]·Wᵀ + b`.
    fn mul(&self, m: usize, x: &[f32], n: usize, y: &mut [f32], pool: Option<&Pool>) {
        self.bodies.get_or_init(|| self.lay_out(pool))[m].mul(x, n, &self.mats[m].bias, y, pool);
    }

    /// Every matrix the way the host reads it.
    fn lay_out(&self, pool: Option<&Pool>) -> Vec<Body> {
        let mut out: Vec<Option<Body>> = self.mats.iter().map(|_| None).collect();
        let op = Shared(out.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        par(pool, pool.map_or(1, |p| p.n_workers() + 1), 1, &|_, _| {
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(m) = self.mats.get(i) else { break };
                let body = if m.t { Body::Wide { w: self.dense(i), rows: m.rows, cols: m.cols } } else { Body::of(&self.weights.tensors[m.tensor], None, Isa::best()) };
                // SAFETY: slot `i` is written by the one thread that drew it.
                unsafe { *op.ptr().add(i) = Some(body) };
            }
        });
        out.into_iter().map(|b| b.expect("every matrix was laid out")).collect()
    }

    /// The front end over one segment's mel frames, `[frames, 80]`.
    pub(crate) fn front_host(&self, mel: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let f = self.front.as_ref().expect("a pack has a front end");
        let (mut x, mut t, mut nf, mut c) = (mel.to_vec(), mel.len() / N_MEL, N_MEL, 1usize);
        let act = if f.act == Act::Swash { Act::Swash } else { Act::SwooshR };
        let (t0, mut prof) = (std::time::Instant::now(), Vec::new());
        for (w, bias, co, st, sf, pad) in &f.conv {
            let (co, st, sf, pad) = (*co, *st, *sf, *pad);
            let (to, fo, k) = ((t - 3) / st + 1, (nf + 2 * pad - 3) / sf + 1, 9 * c);
            let mut y = vec![0f32; to * fo * co];
            let yp = Shared(y.as_mut_ptr());
            par(pool, to, 8, &|a, b| {
                let mut patch = vec![0f32; fo * k];
                for tt in a..b {
                    for (ff, p) in patch.chunks_exact_mut(k).enumerate() {
                        for kt in 0..3 {
                            for kf in 0..3 {
                                let slot = &mut p[(kt * 3 + kf) * c..][..c];
                                let sf = (ff * sf + kf) as isize - pad as isize;
                                if sf >= 0 && (sf as usize) < nf {
                                    slot.copy_from_slice(&x[((tt * st + kt) * nf + sf as usize) * c..][..c]);
                                } else {
                                    slot.fill(0.0);
                                }
                            }
                        }
                    }
                    // SAFETY: frame `tt` belongs to this range alone.
                    let out = unsafe { yp.slice(tt * fo * co, fo * co) };
                    sgemm_public(fo, co, k, 1.0, &patch, k, w, k, true, out, co);
                    for row in out.chunks_exact_mut(co) {
                        ops::axpy(row, 1.0, bias);
                    }
                    activate(out, act, 1.0);
                }
            });
            (x, t, nf, c) = (y, to, fo, co);
            prof.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        // the rest a few frames at a time, start to end: a 7×7 depthwise convolution, two products by position, the projection
        const TILE: usize = 8;
        let (w, bias) = (&f.dw.0, &f.dw.1);
        let wide = self.mats[f.pw1].rows;
        let mut out = vec![0f32; t * self.dim];
        let op = Shared(out.as_mut_ptr());
        let bodies = self.bodies.get_or_init(|| self.lay_out(pool));
        let mul = |m: usize, x: &[f32], n: usize, y: &mut [f32]| bodies[m].mul(x, n, &self.mats[m].bias, y, None);
        let work = |a: usize, b: usize| {
            let (mut y, mut h) = (vec![0f32; TILE * nf * c], vec![0f32; TILE * nf * wide]);
            let (mut z, mut flat) = (y.clone(), y.clone());
            let mut near = Vec::with_capacity(49);
            for tile in a..b {
                let (from, n) = (tile * TILE, (t - tile * TILE).min(TILE));
                for (i, o) in y[..n * nf * c].chunks_exact_mut(c).enumerate() {
                    let (tt, ff) = (from + i / nf, i % nf);
                    o.copy_from_slice(bias);
                    near.clear();
                    for kt in 3usize.saturating_sub(tt)..7.min(t + 3 - tt) {
                        let st = tt + kt - 3;
                        for kf in 3usize.saturating_sub(ff)..7.min(nf + 3 - ff) {
                            near.push(((st * nf + ff + kf - 3) * c, (kt * 7 + kf) * c));
                        }
                    }
                    taps(o, &x, w, &near);
                }
                let rows = n * nf;
                mul(f.pw1, &y[..rows * c], rows, &mut h[..rows * wide]);
                h[..rows * wide].chunks_exact_mut(wide).for_each(|row| activate(row, f.act, 1.0));
                mul(f.pw2, &h[..rows * wide], rows, &mut z[..rows * c]);
                ops::axpy(&mut z[..rows * c], 1.0, &x[from * nf * c..][..rows * c]);
                // the projection reads [channel][bin]
                for (flat, z) in flat.chunks_exact_mut(nf * c).zip(z.chunks_exact(nf * c)).take(n) {
                    for (ff, z) in z.chunks_exact(c).enumerate() {
                        for (cc, z) in z.iter().enumerate() {
                            flat[cc * nf + ff] = *z;
                        }
                    }
                }
                // SAFETY: these frames belong to this tile alone.
                let out = unsafe { op.slice(from * self.dim, n * self.dim) };
                mul(f.out, &flat[..rows * c], n, out);
                for row in out.chunks_exact_mut(self.dim) {
                    match &f.norm {
                        Some((bias, scale)) => row_norm(row, Some(bias), 0.0, *scale),
                        None => ops::scale(row, f.scale),
                    }
                }
            }
        };
        let tiles = t.div_ceil(TILE);
        match pool {
            Some(p) if tiles > 1 => p.run_rows_grain(tiles, 1, &work),
            _ => work(0, tiles),
        }
        if std::env::var("CMF_TINYASR_PROF").is_ok_and(|v| v == "1") {
            eprintln!("tinyasr front end, ms from its start: convolutions {prof:.1?}, all {:.1}", t0.elapsed().as_secs_f64() * 1e3);
        }
        out
    }

    /// Run the stacks: `x` holds the front end's rows of `segs` segments
    /// (`segs[i]` frames each) with the language already added. Returns the
    /// output rows, `⌈frames / 2⌉` a segment.
    pub(crate) fn run_host(&self, x: Vec<f32>, segs: &[usize], pool: Option<&Pool>) -> Vec<f32> {
        // every segment to whole rows of the slowest stack
        let padded: Vec<usize> = segs.iter().map(|n| n.div_ceil(self.round) * self.round).collect();
        let x = if padded == segs { x } else { repeat_last(&x, segs, &padded, self.dim) };
        let mut st = Host { p: self, real: segs, segs: &padded, bufs: (0..self.bufs).map(|_| Vec::new()).collect(), att: Vec::new(), pool, act_ms: 0.0, macs: 0 };
        st.bufs[self.regs[self.input].buf] = x;
        let prof = std::env::var("CMF_TINYASR_PROF").is_ok_and(|v| v == "1");
        let mut times = std::collections::BTreeMap::<&str, f64>::new();
        for op in &self.ops {
            let t0 = std::time::Instant::now();
            st.step(op);
            if prof {
                *times.entry(op.name()).or_default() += t0.elapsed().as_secs_f64() * 1e3;
            }
        }
        if prof {
            let ops = times.iter().map(|(k, v)| format!("{k} {v:.1}")).collect::<Vec<_>>().join(" | ");
            let g = st.macs as f64 / 1e6 / (times["product"] - st.act_ms);
            eprintln!("tinyasr encoder, ms: {ops} (activations {:.1} of it, {:.1} GMAC at {g:.0} a second)", st.act_ms, st.macs as f64 / 1e9);
        }
        let r = self.regs[self.output];
        let out = std::mem::take(&mut st.bufs[r.buf]);
        cut_rows(&out, segs, &padded, r)
    }
}

/// Rows of the output plane that stand for real frames.
pub(crate) fn cut_rows(out: &[f32], segs: &[usize], padded: &[usize], r: Reg) -> Vec<f32> {
    let mut kept = Vec::with_capacity(out.len());
    let mut at = 0;
    for (n, p) in segs.iter().zip(padded) {
        kept.extend_from_slice(&out[at * r.cols..(at + n.div_ceil(r.ds)) * r.cols]);
        at += p.div_ceil(r.ds);
    }
    kept
}

/// Every segment stretched to `padded` rows by its last one.
pub(crate) fn repeat_last(x: &[f32], segs: &[usize], padded: &[usize], dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(padded.iter().sum::<usize>() * dim);
    let mut at = 0;
    for (&n, &p) in segs.iter().zip(padded) {
        out.extend_from_slice(&x[at * dim..(at + n) * dim]);
        for _ in n..p {
            out.extend_from_slice(&x[(at + n - 1) * dim..(at + n) * dim]);
        }
        at += n;
    }
    out
}

fn each(x: &mut [f32], cols: usize, pool: Option<&Pool>, f: impl Fn(&mut [f32]) + Sync) {
    let n = x.len() / cols.max(1);
    let xp = Shared(x.as_mut_ptr());
    par(pool, n, 32, &|a, b| {
        for i in a..b {
            // SAFETY: row `i` belongs to this range alone.
            f(unsafe { xp.slice(i * cols, cols) });
        }
    });
}

fn row_norm(row: &mut [f32], bias: Option<&[f32]>, eps: f32, scale: f32) {
    let sq = match bias {
        Some(b) => row.iter().zip(b).map(|(x, b)| (x - b) * (x - b)).sum::<f32>(),
        None => ops::sumsq(row),
    };
    ops::scale(row, scale / (sq / row.len() as f32 + eps * eps).sqrt());
}

impl Op {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Op::Lin { .. } => "product",
            Op::Add { .. } | Op::Mix { .. } | Op::Cols { .. } | Op::Down { .. } | Op::Blank { .. } => "blend",
            Op::Attn { .. } => "attention maps",
            Op::Apply { .. } => "attention",
            Op::Gate { .. } => "gate",
            Op::CumMean { .. } => "running mean",
            Op::Conv { .. } => "convolution",
            Op::RowNorm { .. } | Op::LayerNorm { .. } | Op::CausalNorm { .. } => "norm",
        }
    }
}

/// A head of a segment: its first row, rows, first map value, head, rows that stand for real frames.
type Job = (usize, usize, usize, usize, usize);

struct Host<'a> {
    p: &'a Program,
    /// frames of every segment, before and after rounding up
    real: &'a [usize],
    segs: &'a [usize],
    bufs: Vec<Vec<f32>>,
    /// attention maps by segment, `[heads][n][n]` each
    att: Vec<f32>,
    pool: Option<&'a Pool>,
    /// time of the activations, counted within their products
    act_ms: f64,
    /// multiplications of the products
    macs: usize,
}

impl Host<'_> {
    fn rows(&self, ds: usize) -> usize {
        self.segs.iter().map(|n| n.div_ceil(ds)).sum()
    }

    /// The storage of `r`, taken out to be written; put back with [`Self::put`].
    fn take(&mut self, r: R) -> Vec<f32> {
        let Reg { ds, cols, buf } = self.p.regs[r];
        let mut v = std::mem::take(&mut self.bufs[buf]);
        v.resize(self.rows(ds) * cols, 0.0);
        v
    }

    fn put(&mut self, r: R, v: Vec<f32>) {
        self.bufs[self.p.regs[r].buf] = v;
    }

    fn get(&self, r: R) -> &[f32] {
        &self.bufs[self.p.regs[r].buf]
    }

    fn step(&mut self, op: &Op) {
        let (p, pool) = (self.p, self.pool);
        match *op {
            Op::Lin { dst, src, w, act, pre } => {
                let mut y = self.take(dst);
                // the source is a scratch plane whenever something is applied to it first
                let n = self.rows(p.regs[src].ds);
                let cols = p.regs[src].cols;
                self.macs += n * cols * p.mats[w].rows;
                if act != Act::None {
                    let mut x = self.take(src);
                    let t0 = std::time::Instant::now();
                    each(&mut x, cols, pool, |row| activate(row, act, pre));
                    self.act_ms += t0.elapsed().as_secs_f64() * 1e3;
                    p.mul(w, &x, n, &mut y, pool);
                    self.put(src, x);
                } else {
                    p.mul(w, self.get(src), n, &mut y, pool);
                    if pre != 1.0 {
                        // (pre·x)·Wᵀ + b = pre·(x·Wᵀ + b) + (1 − pre)·b
                        let (rows, b) = (p.mats[w].rows, &p.mats[w].bias);
                        each(&mut y, rows, pool, |row| {
                            ops::scale(row, pre);
                            if !b.is_empty() {
                                ops::axpy(row, 1.0 - pre, b);
                            }
                        });
                    }
                }
                self.put(dst, y);
            }
            Op::Add { dst, a, ka, b, kb } => {
                let cols = p.regs[dst].cols;
                let mut y = self.take(dst);
                let same = |r: R| p.regs[r].buf == p.regs[dst].buf;
                let n = y.len() / cols;
                let yp = Shared(y.as_mut_ptr());
                let (xa, xb) = (if same(a) { &[][..] } else { self.get(a) }, if same(b) { &[][..] } else { self.get(b) });
                par(pool, n, 64, &|lo, hi| {
                    // SAFETY: disjoint row ranges.
                    let y = unsafe { yp.slice(lo * cols, (hi - lo) * cols) };
                    let at = lo * cols;
                    for (i, y) in y.iter_mut().enumerate() {
                        let old = *y;
                        let u = if xa.is_empty() { old } else { xa[at + i] };
                        let v = if xb.is_empty() { old } else { xb[at + i] };
                        *y = if kb == 0.0 { ka * u } else { ka * u + kb * v };
                    }
                });
                self.put(dst, y);
            }
            Op::Mix { dst, a, b, s } => {
                let (cols, slow) = (p.regs[dst].cols, p.regs[b].ds / p.regs[a].ds);
                let ds = p.regs[a].ds;
                let mut y = self.take(dst);
                let (xa, xb, s) = (
                    if p.regs[a].buf == p.regs[dst].buf { &[][..] } else { self.get(a) },
                    if p.regs[b].buf == p.regs[dst].buf { &[][..] } else { self.get(b) },
                    &p.vecs[s],
                );
                let (mut at, mut bt) = (0, 0);
                for &n in self.segs {
                    let n = n.div_ceil(ds);
                    for t in 0..n {
                        let row = &mut y[(at + t) * cols..(at + t + 1) * cols];
                        let (ra, rb) = ((at + t) * cols, (bt + t / slow) * cols);
                        if xa.is_empty() {
                            for ((y, v), s) in row.iter_mut().zip(&xb[rb..rb + cols]).zip(s) {
                                *y += (v - *y) * s;
                            }
                        } else if xb.is_empty() {
                            for ((y, u), s) in row.iter_mut().zip(&xa[ra..ra + cols]).zip(s) {
                                *y = u + (*y - u) * s;
                            }
                        } else {
                            for (((y, u), v), s) in row.iter_mut().zip(&xa[ra..ra + cols]).zip(&xb[rb..rb + cols]).zip(s) {
                                *y = u + (v - u) * s;
                            }
                        }
                    }
                    at += n;
                    bt += n.div_ceil(slow);
                }
                self.put(dst, y);
            }
            Op::Attn { src, heads, qd, pd, scale, pos } => {
                let mut att = std::mem::take(&mut self.att);
                let Reg { ds, cols, .. } = p.regs[src];
                let total: usize = self.segs.iter().map(|n| heads * n.div_ceil(ds).pow(2)).sum();
                att.resize(total, 0.0);
                let x = self.get(src);
                let jobs = self.jobs(ds, heads);
                let ap = Shared(att.as_mut_ptr());
                let pos = &p.pos[pos];
                let width = 2 * pos.reach - 1;
                let one = |&(row0, n, at, h, real): &Job, pool: Option<&Pool>| {
                    // SAFETY: map `h` of this segment belongs to this job alone.
                    let map = unsafe { ap.slice(at + h * n * n, n * n) };
                    let mut q = vec![0f32; n * qd];
                    let mut k = vec![0f32; n * qd];
                    for t in 0..n {
                        let row = &x[(row0 + t) * cols..(row0 + t + 1) * cols];
                        q[t * qd..(t + 1) * qd].copy_from_slice(&row[h * qd..(h + 1) * qd]);
                        k[t * qd..(t + 1) * qd].copy_from_slice(&row[(heads + h) * qd..(heads + h + 1) * qd]);
                    }
                    sgemm_public(n, n, qd, scale, &q, qd, &k, qd, true, map, n);
                    let mp = Shared(map.as_mut_ptr());
                    let keys = &pos.keys[h * pd * width..(h + 1) * pd * width];
                    par(pool, n, 32, &|a, b| {
                        for t in a..b {
                            // SAFETY: row `t` belongs to this range alone.
                            let row = unsafe { mp.slice(t * n, n) };
                            let pq = &x[(row0 + t) * cols + 2 * heads * qd + h * pd..][..pd];
                            let from = pos.reach - 1 - t;
                            if pd == 4 {
                                axpy4(row, pq, &keys[from..], width);
                            } else {
                                for (d, &w) in pq.iter().enumerate() {
                                    ops::axpy(row, w, &keys[d * width + from..d * width + from + n]);
                                }
                            }
                            // nobody looks at the frames a segment was rounded up with
                            let (seen, past) = row.split_at_mut(real);
                            ops::softmax_scaled(seen, 1.0);
                            past.fill(0.0);
                        }
                    });
                };
                self.run_jobs(&jobs, &one);
                self.att = att;
            }
            Op::Apply { dst, src, heads } => {
                let mut y = self.take(dst);
                let Reg { ds, cols, .. } = p.regs[src];
                let share = cols / heads;
                let x = self.get(src);
                // the maps in use were made for every head of the layer
                let made: usize = self.segs.iter().map(|n| n.div_ceil(ds).pow(2)).sum();
                let all = self.att.len() / made.max(1);
                let jobs = self.jobs(ds, heads);
                let yp = Shared(y.as_mut_ptr());
                let att = &self.att;
                let one = |&(row0, n, at, h, _): &Job, _: Option<&Pool>| {
                    let map = &att[at / heads * all + h * n * n..][..n * n];
                    // SAFETY: columns h·share.. of this segment's rows belong to this job alone.
                    let out = unsafe { yp.slice(row0 * cols + h * share, (n - 1) * cols + share) };
                    sgemm_public(n, share, n, 1.0, map, n, &x[row0 * cols + h * share..], cols, false, out, cols);
                };
                self.run_jobs(&jobs, &one);
                self.put(dst, y);
            }
            Op::Gate { dst, a, a_at, add, g, g_at, f } => {
                let cols = p.regs[dst].cols;
                let mut y = self.take(dst);
                let own = p.regs[a].buf == p.regs[dst].buf;
                let (ac, gc) = (p.regs[a].cols, p.regs[g].cols);
                let (xa, xg, xs) = (if own { &[][..] } else { self.get(a) }, self.get(g), add.map(|r| self.get(r)));
                let yp = Shared(y.as_mut_ptr());
                par(pool, y.len() / cols, 32, &|lo, hi| {
                    for t in lo..hi {
                        // SAFETY: row `t` belongs to this range alone.
                        let row = unsafe { yp.slice(t * cols, cols) };
                        if !own {
                            row.copy_from_slice(&xa[t * ac + a_at..][..cols]);
                        }
                        if let Some(s) = xs {
                            ops::axpy(row, 1.0, &s[t * cols..(t + 1) * cols]);
                        }
                        let g = &xg[t * gc + g_at..][..cols];
                        match f {
                            Gate::One => ops::mul(row, g),
                            Gate::Sigmoid => ops::mul_sigmoid(row, g),
                            Gate::Tanh => tanh_mul(row, g),
                        }
                    }
                });
                self.put(dst, y);
            }
            Op::CumMean { dst, src, w } => {
                let Reg { ds, cols, .. } = p.regs[dst];
                let sc = p.regs[src].cols;
                let mut y = self.take(dst);
                let (x, w) = (self.get(src), &p.vecs[w]);
                let mut at = 0;
                let mut sum = vec![0f32; cols];
                for &n in self.segs {
                    let n = n.div_ceil(ds);
                    sum.fill(0.0);
                    for t in 0..n {
                        ops::axpy(&mut sum, 1.0, &x[(at + t) * sc..][..cols]);
                        let k = 1.0 / (t + 1) as f32;
                        for ((y, s), w) in y[(at + t) * cols..(at + t + 1) * cols].iter_mut().zip(&sum).zip(w) {
                            *y = s * k * w;
                        }
                    }
                    at += n;
                }
                self.put(dst, y);
            }
            Op::Conv { dst, src, taps, chunk } => {
                let Reg { ds, cols, .. } = p.regs[dst];
                let sc = p.regs[src].cols;
                let mut y = self.take(dst);
                let x = self.get(src);
                let yp = Shared(y.as_mut_ptr());
                let mut row0 = 0;
                for &n in self.segs {
                    let n = n.div_ceil(ds);
                    par(pool, n, 32, &|a, b| {
                        let mut second = vec![0f32; cols];
                        let mut near = Vec::new();
                        let mut run = |c: &Taps, t: usize, out: &mut [f32]| {
                            out.copy_from_slice(&c.bias);
                            near.clear();
                            near.extend((c.back.saturating_sub(t)..c.k.min(n + c.back - t)).map(|k| ((row0 + t + k - c.back) * sc, k * cols)));
                            self::taps(out, x, &c.w, &near);
                        };
                        for t in a..b {
                            // SAFETY: row `t` belongs to this range alone.
                            let out = unsafe { yp.slice((row0 + t) * cols, cols) };
                            run(&p.taps[taps], t, out);
                            if let Some((c, e)) = chunk {
                                let (c, e) = (&p.taps[c], &p.vecs[e]);
                                run(c, t, &mut second);
                                // the last frame of the segment takes the last row of the second table
                                let (first, last) = (t, c.k as isize - (n - t) as isize);
                                for i in 0..cols {
                                    let mut s = 1.0;
                                    if first < c.k {
                                        s += e[first * cols + i];
                                    }
                                    if last >= 0 {
                                        s += e[(c.k + last as usize) * cols + i];
                                    }
                                    out[i] += second[i] * s;
                                }
                            }
                        }
                    });
                    row0 += n;
                }
                self.put(dst, y);
            }
            Op::LayerNorm { dst, src, w, b } => {
                let cols = p.regs[dst].cols;
                let mut y = self.take(dst);
                let (x, w, b) = (self.get(src), &p.vecs[w], &p.vecs[b]);
                let yp = Shared(y.as_mut_ptr());
                par(pool, y.len() / cols, 64, &|lo, hi| {
                    for t in lo..hi {
                        // SAFETY: row `t` belongs to this range alone.
                        layer_norm(unsafe { yp.slice(t * cols, cols) }, &x[t * cols..(t + 1) * cols], w, b);
                    }
                });
                self.put(dst, y);
            }
            Op::RowNorm { dst, src, bias, eps, scale } => {
                let cols = p.regs[dst].cols;
                let mut y = self.take(dst);
                if p.regs[src].buf != p.regs[dst].buf {
                    y.copy_from_slice(self.get(src));
                }
                let bias = bias.map(|b| p.vecs[b].as_slice());
                each(&mut y, cols, pool, |row| row_norm(row, bias, eps, scale));
                self.put(dst, y);
            }
            Op::CausalNorm { x, scale, offset, frames, rms } => {
                let Reg { ds, cols, .. } = p.regs[x];
                let mut y = self.take(x);
                let mut at = 0;
                for &n in self.segs {
                    let n = n.div_ceil(ds);
                    let mut sum = frames * rms * rms;
                    for t in 0..n {
                        let row = &mut y[(at + t) * cols..(at + t + 1) * cols];
                        sum += ops::sumsq(row) / cols as f32;
                        let k = scale * ((frames + (t + 1) as f32) / sum).sqrt() + offset;
                        for v in row {
                            *v = (*v * k).clamp(-5.0, 5.0);
                        }
                    }
                    at += n;
                }
                self.put(x, y);
            }
            Op::Blank { x, n } => {
                let Reg { ds, cols, .. } = p.regs[x];
                let mut y = self.take(x);
                let mut at = 0;
                for (&all, &real) in self.segs.iter().zip(self.real) {
                    let (all, real) = (all.div_ceil(ds), real.div_ceil(ds));
                    for t in real..all {
                        y[(at + t) * cols..(at + t) * cols + n].fill(0.0);
                    }
                    at += all;
                }
                self.put(x, y);
            }
            Op::Down { dst, src, w } => {
                let cols = p.regs[dst].cols;
                let (from, to) = (p.regs[src].ds, p.regs[dst].ds);
                let mut y = self.take(dst);
                let (x, w) = (self.get(src), &p.vecs[w]);
                let (mut at, mut bt) = (0, 0);
                for &n in self.segs {
                    let (n, m) = (n.div_ceil(from), n.div_ceil(to));
                    for t in 0..m {
                        let row = &mut y[(bt + t) * cols..(bt + t + 1) * cols];
                        row.fill(0.0);
                        for (i, &w) in w.iter().enumerate() {
                            let s = (t * w_len(to, from) + i).min(n - 1);
                            ops::axpy(row, w, &x[(at + s) * cols..(at + s + 1) * cols]);
                        }
                    }
                    at += n;
                    bt += m;
                }
                self.put(dst, y);
            }
            Op::Cols { dst, dst_at, src, src_at, n, clear } => {
                let (dc, sc) = (p.regs[dst].cols, p.regs[src].cols);
                let mut y = self.take(dst);
                if clear && n < dc {
                    y.fill(0.0);
                }
                for (y, x) in y.chunks_exact_mut(dc).zip(self.get(src).chunks_exact(sc)) {
                    y[dst_at..dst_at + n].copy_from_slice(&x[src_at..src_at + n]);
                }
                self.put(dst, y);
            }
        }
    }

    fn jobs(&self, ds: usize, heads: usize) -> Vec<Job> {
        let (mut row, mut at, mut out) = (0, 0, Vec::new());
        for (&n, &real) in self.segs.iter().zip(self.real) {
            let (n, real) = (n.div_ceil(ds), real.div_ceil(ds));
            for h in 0..heads {
                out.push((row, n, at, h, real));
            }
            row += n;
            at += heads * n * n;
        }
        out
    }

    /// Jobs spread over the pool; on macOS, where the products are threaded
    /// by the system, one after another with the pool given to each.
    fn run_jobs<J: Sync>(&self, jobs: &[J], f: &(dyn Fn(&J, Option<&Pool>) + Sync)) {
        if cfg!(target_os = "macos") {
            jobs.iter().for_each(|j| f(j, self.pool));
        } else {
            par(self.pool, jobs.len(), 1, &|a, b| jobs[a..b].iter().for_each(|j| f(j, None)));
        }
    }
}

fn w_len(to: usize, from: usize) -> usize {
    to / from
}
