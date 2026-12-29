//! The transducer half of TinyASR: the prediction network, the joint with
//! its duration head (TDT — a step says which unit comes and how many
//! frames to skip), greedy and beam search, and the way from units to text.

use super::net::Cfg;
use super::grid::{Body, Isa};
use super::pack::Weights;
use crate::gigaam::ops;
use crate::pool::Pool;

/// Written by no language: control pieces and the place holders of a block.
fn control(piece: &str) -> bool {
    piece.len() > 2 && piece.starts_with('<') && piece.ends_with('>')
}

fn tensor<'a>(w: &'a Weights, name: &str) -> Result<&'a super::pack::Tensor, String> {
    w.get(name).ok_or_else(|| format!("TinyASR pack: no tensor {name}"))
}

fn floats(w: &Weights, name: &str) -> Result<Vec<f32>, String> {
    Ok(tensor(w, name)?.floats())
}

/// A product and what is added to it.
struct Linear {
    w: Body,
    b: Vec<f32>,
}

impl Linear {
    fn new(w: &Weights, name: &str, keep: Option<&[u32]>) -> Result<Self, String> {
        let b = match w.get(&format!("{name}.bias")) {
            Some(b) => {
                let b = b.floats();
                keep.map(|k| k.iter().map(|i| b[*i as usize]).collect()).unwrap_or(b)
            }
            None => Vec::new(),
        };
        Ok(Self { w: Body::of(tensor(w, &format!("{name}.weight"))?, keep, Isa::few()), b })
    }

    /// `n` rows at once, on this thread.
    fn mul(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut y = vec![0f32; n * self.w.rows()];
        self.w.mul(x, n, &self.b, &mut y, None);
        y
    }
}

/// What a pack's decoder keeps for all its languages.
struct Lstm {
    hidden: usize,
    /// `[4h][dim]` and `[4h][h]`, gates input, forget, cell, output
    ih: Linear,
    hh: Linear,
    proj: Linear,
    gate: f32,
}

struct Second {
    k: usize,
    /// `[c][k]`
    dw: Vec<f32>,
    dw_b: Vec<f32>,
    inp: Linear,
    out: Linear,
    gate: f32,
}

/// The decoder of one language of a pack.
pub(crate) struct Decoder {
    dim: usize,
    joint: usize,
    context: usize,
    /// units this language may write: ids, embeddings `[n][dim]`, joint rows `[n][joint]`, biases; unit 0 is blank
    ids: Vec<u32>,
    embed: Vec<f32>,
    out: Linear,
    /// first convolution: kernel, `[dim][4][k]` in groups of four channels
    k1: usize,
    conv: Vec<f32>,
    second: Option<Second>,
    lstm: Option<Lstm>,
    lang: Vec<f32>,
    enc: Linear,
    dec: Linear,
    dur: Option<Linear>,
    durations: usize,
}

/// The prediction network after some units.
#[derive(Clone)]
struct Pred {
    last: Vec<Option<u32>>,
    h: Vec<f32>,
    c: Vec<f32>,
    /// projected to the joint
    out: Vec<f32>,
}

/// A recognized unit: which, at which output frame, for how many, with what probability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Unit {
    pub id: u32,
    pub at: u32,
    pub len: u32,
    pub logp: f32,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Decoded {
    pub units: Vec<Unit>,
    /// natural log of the best path's probability
    pub score: f32,
}

impl Decoder {
    pub(crate) fn new(w: &Weights, cfg: &Cfg, text: &super::Text, pieces: &[String], lang: usize) -> Result<Self, String> {
        let num = |k: &str, d: i64| cfg.get(k).copied().unwrap_or(d) as usize;
        let (shared, size) = (num("shared", 32), num("lang_size", 0));
        let own: Vec<char> = text.get(lang, "own").unwrap_or("").chars().collect();
        let foreign: Vec<char> = (0..num("n_langs", 1))
            .filter(|k| *k != lang)
            .flat_map(|k| text.get(k, "own").unwrap_or("").chars().collect::<Vec<_>>())
            .filter(|c| !own.contains(c))
            .collect();
        let foreign: std::collections::HashSet<char> = foreign.into_iter().collect();
        // the first language's pieces (English in most packs) serve all of them unless the pack says otherwise
        let open = num("first_block_all", 1) == 1;
        let block = |i: usize| {
            i < shared || size > 0 && ((i - shared) / size == lang || open && (i - shared) / size == 0)
        };
        let ids: Vec<u32> = (0..pieces.len())
            .filter(|&i| i == 0 || block(i) && !control(&pieces[i]) && !pieces[i].chars().any(|c| foreign.contains(&c)))
            .map(|i| i as u32)
            .collect();
        for name in ["decoder.embedding.weight", "joiner.output_linear.weight"] {
            if tensor(w, name)?.shape[0] < pieces.len() {
                return Err(format!("{name}: {} rows for {} units", tensor(w, name)?.shape[0], pieces.len()));
            }
        }
        let e = tensor(w, "decoder.embedding.weight")?;
        let (d, dim) = (e.floats(), e.len() / e.shape[0]);
        let embed = ids.iter().flat_map(|i| &d[*i as usize * dim..(*i as usize + 1) * dim]).copied().collect();
        let out = Linear::new(w, "joiner.output_linear", Some(&ids))?;
        let conv = floats(w, "decoder.conv.weight")?;
        let per = conv.len() / dim;
        let second = match w.get("decoder.conv2_dw.weight") {
            Some(t) => Some(Second {
                k: t.len() / dim,
                dw: t.floats(),
                dw_b: floats(w, "decoder.conv2_dw.bias")?,
                inp: Linear::new(w, "decoder.conv2_in", None)?,
                out: Linear::new(w, "decoder.conv2_out", None)?,
                gate: floats(w, "decoder.conv2_gate.g")?[0],
            }),
            None => None,
        };
        let lstm = match w.get("decoder.lstm.weight_ih_l0") {
            Some(t) => {
                let mut bias = floats(w, "decoder.lstm.bias_ih_l0")?;
                ops::axpy(&mut bias, 1.0, &floats(w, "decoder.lstm.bias_hh_l0")?);
                Some(Lstm {
                    hidden: t.shape[0] / 4,
                    ih: Linear { w: Body::of(t, None, Isa::few()), b: bias },
                    hh: Linear { w: Body::of(tensor(w, "decoder.lstm.weight_hh_l0")?, None, Isa::few()), b: Vec::new() },
                    proj: Linear::new(w, "decoder.lstm_proj", None)?,
                    gate: floats(w, "decoder.lstm_gate_m.g")?[0],
                })
            }
            None => None,
        };
        let vectors = w.get("lang_dec.weight").map(|t| t.floats()).unwrap_or_default();
        // a pack without durations is a plain transducer: a unit stays at its frame, a blank moves on by one
        let dur = w.get("joiner.duration_linear.weight").map(|_| Linear::new(w, "joiner.duration_linear", None)).transpose()?;
        Ok(Self {
            dim,
            joint: out.w.cols(),
            context: num("context", 2),
            ids,
            embed,
            out,
            k1: per / 4,
            conv,
            second,
            lstm,
            lang: vectors.get(lang * dim..(lang + 1) * dim).unwrap_or(&[]).to_vec(),
            enc: Linear::new(w, "joiner.encoder_proj", None)?,
            dec: Linear::new(w, "joiner.decoder_proj", None)?,
            durations: dur.as_ref().map_or(0, |d| d.w.rows()),
            dur,
        })
    }

    pub(crate) fn width(&self) -> usize {
        self.enc.w.cols()
    }

    fn start(&self) -> Pred {
        let hidden = self.lstm.as_ref().map_or(0, |l| l.hidden);
        let mut last = vec![None; self.context];
        last[self.context - 1] = Some(0);
        let mut p = [Pred { last, h: vec![0.0; hidden], c: vec![0.0; hidden], out: Vec::new() }];
        self.advance(&mut p);
        let [p] = p;
        p
    }

    /// Feed every state the last unit of its `last` and refresh its output, all at once.
    fn advance(&self, preds: &mut [Pred]) {
        let (dim, n) = (self.dim, preds.len());
        let emb = |u: u32| &self.embed[u as usize * dim..(u as usize + 1) * dim];
        // the context's convolution in groups of four channels, then ReLU
        let steps = self.context - self.k1 + 1;
        let mut h1 = vec![0f32; n * steps * dim];
        for (p, h1) in preds.iter().zip(h1.chunks_exact_mut(steps * dim)) {
            for (s, h) in h1.chunks_exact_mut(dim).enumerate() {
                for (j, u) in p.last[s..s + self.k1].iter().enumerate() {
                    let Some(u) = u else { continue };
                    for (g, (h, e)) in h.chunks_exact_mut(4).zip(emb(*u).chunks_exact(4)).enumerate() {
                        for (o, h) in h.iter_mut().enumerate() {
                            let w = &self.conv[(g * 4 + o) * 4 * self.k1..][..4 * self.k1];
                            for (i, e) in e.iter().enumerate() {
                                *h += w[i * self.k1 + j] * e;
                            }
                        }
                    }
                }
                h.iter_mut().for_each(|v| *v = v.max(0.0));
            }
        }
        let mut d: Vec<f32> = h1.chunks_exact(steps * dim).flat_map(|h| &h[(steps - 1) * dim..]).copied().collect();
        if let Some(s) = &self.second {
            let mut c2 = Vec::with_capacity(n * dim);
            for h1 in h1.chunks_exact(steps * dim) {
                let at = c2.len();
                c2.extend_from_slice(&s.dw_b);
                for (j, h) in h1[(steps - s.k) * dim..].chunks_exact(dim).enumerate() {
                    for (c, v) in c2[at..].iter_mut().enumerate() {
                        *v += s.dw[c * s.k + j] * h[c];
                    }
                }
            }
            let mut v = Vec::with_capacity(n * dim / 2);
            for vg in s.inp.mul(&c2, n).chunks_exact_mut(dim) {
                let (a, g) = vg.split_at_mut(dim / 2);
                ops::silu(g);
                ops::mul(a, g);
                v.extend_from_slice(a);
            }
            ops::axpy(&mut d, s.gate, &s.out.mul(&v, n));
        }
        if let Some(l) = &self.lstm {
            let h = l.hidden;
            let x: Vec<f32> = preds.iter().flat_map(|p| emb(p.last[self.context - 1].unwrap_or(0))).copied().collect();
            let before: Vec<f32> = preds.iter().flat_map(|p| &p.h).copied().collect();
            let mut a = l.ih.mul(&x, n);
            ops::axpy(&mut a, 1.0, &l.hh.mul(&before, n));
            let mut hs = Vec::with_capacity(n * h);
            for (p, a) in preds.iter_mut().zip(a.chunks_exact(4 * h)) {
                lstm_step(&mut p.c, &mut p.h, a);
                hs.extend_from_slice(&p.h);
            }
            ops::axpy(&mut d, l.gate, &l.proj.mul(&hs, n));
        }
        if !self.lang.is_empty() {
            d.chunks_exact_mut(dim).for_each(|d| ops::axpy(d, 1.0, &self.lang));
        }
        for (p, o) in preds.iter_mut().zip(self.dec.mul(&d, n).chunks_exact(self.joint)) {
            p.out.clear();
            p.out.extend_from_slice(o);
        }
    }

    /// The states after one more unit each.
    fn push(&self, from: &[(&Pred, u32)]) -> Vec<Pred> {
        let mut new: Vec<Pred> = from.iter().map(|(p, u)| {
            let mut p = (*p).clone();
            p.last.rotate_left(1);
            p.last[self.context - 1] = Some(*u);
            p
        }).collect();
        if !new.is_empty() {
            self.advance(&mut new);
        }
        new
    }

    /// Durations a step can have: `(frames, log-probability)`.
    fn steps<'a>(&self, unit: usize, dur: &'a [f32]) -> impl Iterator<Item = (usize, f32)> + 'a {
        let plain = dur.is_empty().then_some(((unit == 0) as usize, 0.0));
        dur.iter().copied().enumerate().filter(move |(d, _)| unit != 0 || *d > 0).chain(plain)
    }

    /// Log-probabilities of the units and of the durations for pairs of a frame and a state.
    fn joint<'a>(&self, pairs: impl Iterator<Item = (&'a [f32], &'a Pred)>) -> (Vec<f32>, Vec<f32>) {
        let mut h = Vec::new();
        for (enc, p) in pairs {
            let at = h.len();
            h.extend_from_slice(enc);
            tanh_sum(&mut h[at..], &p.out);
        }
        let n = h.len() / self.joint;
        let mut units = self.out.mul(&h, n);
        units.chunks_exact_mut(self.ids.len()).for_each(log_softmax);
        let mut dur = self.dur.as_ref().map(|d| d.mul(&h, n)).unwrap_or_default();
        dur.chunks_exact_mut(self.durations.max(1)).for_each(log_softmax);
        (units, dur)
    }

    /// Encoder rows of a segment projected to the joint.
    pub(crate) fn project(&self, enc: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let n = enc.len() / self.width();
        let mut out = vec![0f32; n * self.joint];
        if n > 0 {
            self.enc.w.mul(enc, n, &self.enc.b, &mut out, pool);
        }
        out
    }

    /// The units of a segment; `enc` comes from [`Self::project`].
    pub(crate) fn search(&self, enc: &[f32], beam: usize) -> Decoded {
        let mut d = if beam > 1 { self.beam(enc, beam) } else { self.greedy(enc) };
        d.units.iter_mut().for_each(|u| u.id = self.ids[u.id as usize]);
        d
    }

    fn greedy(&self, enc: &[f32]) -> Decoded {
        let (n, v, nd) = (enc.len() / self.joint, self.ids.len(), self.durations);
        // with durations the frames in between are skipped, without them they are read one by one
        let ahead = if nd > 0 { 2 } else { 8 };
        let mut p = self.start();
        let mut out = Decoded::default();
        // the next frames are looked at together: until a unit is written the state stays
        let (mut lu, mut ld, mut first, mut last) = (Vec::new(), Vec::new(), 0, 0);
        let (mut t, mut here) = (0, 0);
        while t < n {
            if t >= last {
                (first, last) = (t, (t + ahead).min(n));
                (lu, ld) = self.joint(enc[first * self.joint..last * self.joint].chunks_exact(self.joint).map(|e| (e, &p)));
            }
            let (lu, ld) = (&lu[(t - first) * v..][..v], &ld[(t - first) * nd..][..nd]);
            let u = best(lu);
            let (d, l) = if ld.is_empty() { ((u == 0) as usize, 0.0) } else { (best(ld), ld[best(ld)]) };
            out.score += lu[u] + l;
            let mut skip = d;
            if u != 0 {
                out.units.push(Unit { id: u as u32, at: t as u32, len: d as u32, logp: lu[u] });
                p = self.push(&[(&p, u as u32)]).remove(0);
                here += 1;
                last = 0;
            }
            // a blank always moves on, and so does a frame that has written enough
            if skip == 0 && (u == 0 || here >= MAX_PER_FRAME) {
                skip = 1;
            }
            if skip > 0 {
                here = 0;
            }
            t += skip;
        }
        out
    }

    /// Time-synchronous beam search: hypotheses wait at the frame they
    /// jumped to; equal texts meeting at a frame are merged.
    fn beam(&self, enc: &[f32], beam: usize) -> Decoded {
        #[derive(Clone)]
        struct Hyp {
            units: Vec<Unit>,
            score: f32,
            pred: std::rc::Rc<Pred>,
            here: usize,
        }
        let n = enc.len() / self.joint;
        let mut at: Vec<Vec<Hyp>> = vec![Vec::new(); n + self.durations.max(2)];
        at[0].push(Hyp { units: Vec::new(), score: 0.0, pred: std::rc::Rc::new(self.start()), here: 0 });
        fn put(list: &mut Vec<Hyp>, h: Hyp) {
            match list.iter_mut().find(|o| o.units.len() == h.units.len() && o.units.iter().zip(&h.units).all(|(a, b)| a.id == b.id)) {
                Some(o) => {
                    let (hi, lo) = if o.score >= h.score { (o.score, h.score) } else { (h.score, o.score) };
                    let sum = hi + (lo - hi).exp().ln_1p();
                    if h.score > o.score {
                        *o = h;
                    }
                    o.score = sum;
                }
                None => list.push(h),
            }
        }
        for t in 0..n {
            let mut now = std::mem::take(&mut at[t]);
            let frame = &enc[t * self.joint..(t + 1) * self.joint];
            // hypotheses that stay at this frame are taken up again
            let mut rounds = 0;
            while !now.is_empty() && rounds <= MAX_PER_FRAME {
                rounds += 1;
                now.sort_by(|a, b| b.score.total_cmp(&a.score));
                now.truncate(beam);
                let mut cand: Vec<(f32, usize, usize, usize)> = Vec::new();
                let (lu, ld) = self.joint(now.iter().map(|h| (frame, &*h.pred)));
                for (i, (h, lu)) in now.iter().zip(lu.chunks_exact(self.ids.len())).enumerate() {
                    let ld = &ld[i * self.durations..(i + 1) * self.durations];
                    for u in top(lu, beam) {
                        for (d, l) in self.steps(u, ld) {
                            cand.push((h.score + lu[u] + l, i, u, d));
                        }
                    }
                }
                cand.sort_by(|a, b| b.0.total_cmp(&a.0));
                cand.truncate(beam);
                let mut stay: Vec<Hyp> = Vec::new();
                // one new state for every (hypothesis, unit) that made it
                let mut keys: Vec<(usize, usize)> = cand.iter().filter(|c| c.2 != 0).map(|c| (c.1, c.2)).collect();
                keys.sort_unstable();
                keys.dedup();
                let made = self.push(&keys.iter().map(|(i, u)| (&*now[*i].pred, *u as u32)).collect::<Vec<_>>());
                let made: Vec<_> = made.into_iter().map(std::rc::Rc::new).collect();
                for (score, i, u, d) in cand {
                    let h = &now[i];
                    let mut new = Hyp { units: h.units.clone(), score, pred: h.pred.clone(), here: h.here };
                    let mut skip = d;
                    if u != 0 {
                        new.pred = made[keys.binary_search(&(i, u)).expect("made above")].clone();
                        new.units.push(Unit { id: u as u32, at: t as u32, len: d as u32, logp: 0.0 });
                        new.here += 1;
                        if skip == 0 && new.here >= MAX_PER_FRAME {
                            skip = 1;
                        }
                    }
                    if skip == 0 {
                        put(&mut stay, new);
                    } else {
                        new.here = 0;
                        put(&mut at[(t + skip).min(n)], new);
                    }
                }
                now = stay;
            }
            // what waits ahead competes with what comes next
            let ahead: Vec<f32> = {
                let mut s: Vec<f32> = at[t + 1..].iter().take(self.durations).flatten().map(|h| h.score).collect();
                s.sort_by(|a, b| b.total_cmp(a));
                s
            };
            if let Some(&cut) = ahead.get(2 * beam) {
                at[t + 1..].iter_mut().take(self.durations).for_each(|l| l.retain(|h| h.score > cut));
            }
        }
        let best = std::mem::take(&mut at[n]).into_iter().max_by(|a, b| a.score.total_cmp(&b.score));
        best.map(|h| Decoded { units: h.units, score: h.score }).unwrap_or_default()
    }
}

/// Units one frame may write.
const MAX_PER_FRAME: usize = 5;

#[inline(always)]
fn tanh(x: f32) -> f32 {
    let e = ops::exp_f(-2.0 * x);
    (1.0 - e) / (1.0 + e)
}

#[inline(always)]
fn tanh_sum_body(x: &mut [f32], y: &[f32]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x = tanh(*x + *y);
    }
}
ops::simd_fn!(
    /// `x ← tanh(x + y)`
    tanh_sum, tanh_sum_body, (x: &mut [f32], y: &[f32])
);

/// `c`, `h` one step on; `a` holds the input, forget, cell and output gates before their curves.
#[inline(always)]
fn lstm_body(c: &mut [f32], h: &mut [f32], a: &[f32]) {
    let n = c.len();
    let (i, f, g, o) = (&a[..n], &a[n..2 * n], &a[2 * n..3 * n], &a[3 * n..4 * n]);
    let sig = |x: f32| 1.0 / (1.0 + ops::exp_f(-x));
    for (k, (c, h)) in c.iter_mut().zip(h).enumerate() {
        *c = sig(f[k]) * *c + sig(i[k]) * tanh(g[k]);
        *h = sig(o[k]) * tanh(*c);
    }
}
ops::simd_fn!(lstm_step, lstm_body, (c: &mut [f32], h: &mut [f32], a: &[f32]));

fn best(v: &[f32]) -> usize {
    let mut b = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[b] {
            b = i;
        }
    }
    b
}

fn top(v: &[f32], n: usize) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::with_capacity(n + 1);
    for (i, x) in v.iter().enumerate() {
        if out.len() == n && *x <= v[out[n - 1]] {
            continue;
        }
        let at = out.iter().position(|&o| v[o] < *x).unwrap_or(out.len());
        out.insert(at, i);
        out.truncate(n);
    }
    out
}

fn log_softmax(v: &mut [f32]) {
    log_softmax_wide(v)
}

#[inline(always)]
fn log_softmax_body(v: &mut [f32]) {
    const L: usize = 16;
    let mut m = [f32::NEG_INFINITY; L];
    for c in v.chunks(L) {
        for (m, x) in m.iter_mut().zip(c) {
            *m = if *x > *m { *x } else { *m };
        }
    }
    let m = m.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut z = [0f32; L];
    let c = v.chunks_exact(L);
    z[0] = c.remainder().iter().map(|x| ops::exp_f(x - m)).sum();
    for c in c {
        for i in 0..L {
            z[i] += ops::exp_f(c[i] - m);
        }
    }
    let z = m + z.iter().sum::<f32>().ln();
    v.iter_mut().for_each(|x| *x -= z);
}
ops::simd_fn!(log_softmax_wide, log_softmax_body, (v: &mut [f32]));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_best_units_come_in_order() {
        assert_eq!(top(&[0.1, 3.0, -1.0, 2.0, 3.0], 3), vec![1, 4, 3]);
        assert_eq!(top(&[1.0], 4), vec![0]);
        assert_eq!(best(&[1.0, 5.0, 5.0]), 1);
    }

    #[test]
    fn control_pieces_are_never_written() {
        assert!(control("<blk>") && control("<dup:en:,>") && !control("<") && !control("▁a"));
    }
}
