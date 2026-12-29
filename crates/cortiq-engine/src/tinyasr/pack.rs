//! The weights of one language pack and the compact form they are stored in.
//!
//! The packs of TinyASR were fine-tuned from two common ancestors (one per
//! encoder architecture), so a weight of one pack says a lot about the same
//! weight of another. A pack is therefore stored *against* up to two packs
//! that come earlier in the file: every 4-bit code is entropy-coded in the
//! context of the value its parents predict for it. Nothing is lost — the
//! codes and scales come back bit for bit — and a pack takes about 40 % less
//! than its plain 4-bit form.
//!
//! The coder is a static range coder (rANS, four interleaved 32-bit states,
//! 16-bit renormalization, 12-bit probabilities). The tables are shared by
//! the whole pack; every tensor is a stream of its own, so a pack unpacks on
//! all threads at once.

use crate::gigaam::ops::{Shared, par};
use crate::pool::Pool;
use cortiq_core::quant::{f16_to_f32, f32_to_f16};
use std::sync::Arc;

/// Rows of integer codes with a half-precision scale per group of `group`
/// consecutive weights of a row (the last group of a row may be short).
#[derive(Clone, Debug, PartialEq)]
pub struct Codes {
    pub bits: u8,
    pub rows: usize,
    pub cols: usize,
    pub group: usize,
    /// `[rows][cols]`
    pub q: Vec<i8>,
    /// `[rows][groups]`, f16 bits
    pub scale: Vec<u16>,
}

impl Codes {
    /// Codes of `bits` with a step for `group` weights, the greatest of them
    /// over the greatest code: how the released grids were made.
    pub fn round(v: &[f32], rows: usize, bits: u8, group: usize) -> Codes {
        let cols = v.len() / rows;
        let most = ((1i32 << (bits - 1)) - 1) as f32;
        let (mut q, mut scale) = (Vec::with_capacity(v.len()), Vec::new());
        for g in v.chunks_exact(cols).flat_map(|row| row.chunks(group)) {
            let bits = f16_bits(&[g.iter().fold(0f32, |a, b| a.max(b.abs())) / most])[0];
            let s = cortiq_core::quant::f16_to_f32(bits);
            scale.push(bits);
            q.extend(g.iter().map(|x| if s > 0.0 { (x / s).round().clamp(-most, most) as i8 } else { 0 }));
        }
        Codes { bits, rows, cols, group, q, scale }
    }

    pub fn groups(&self) -> usize {
        self.cols.div_ceil(self.group)
    }

    /// Row `r` as floats.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let g = self.groups();
        let q = &self.q[r * self.cols..(r + 1) * self.cols];
        for ((o, q), s) in out.chunks_mut(self.group).zip(q.chunks(self.group)).zip(&self.scale[r * g..(r + 1) * g]) {
            let s = f16_to_f32(*s);
            for (o, q) in o.iter_mut().zip(q) {
                *o = *q as f32 * s;
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    /// half-precision values (f16 bits)
    F16(Vec<u16>),
    Codes(Codes),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn floats(&self) -> Vec<f32> {
        match &self.data {
            Data::F16(v) => v.iter().map(|b| f16_to_f32(*b)).collect(),
            Data::Codes(c) => {
                let mut out = vec![0f32; c.rows * c.cols];
                for (r, row) in out.chunks_exact_mut(c.cols.max(1)).enumerate() {
                    c.row(r, row);
                }
                out
            }
        }
    }
}

/// Every tensor of a pack, sorted by name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Weights {
    pub tensors: Vec<Tensor>,
}

impl Weights {
    pub fn new(mut tensors: Vec<Tensor>) -> Self {
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        Self { tensors }
    }

    pub fn index(&self, name: &str) -> Option<usize> {
        self.tensors.binary_search_by(|t| t.name.as_str().cmp(name)).ok()
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.index(name).map(|i| &self.tensors[i])
    }

    /// The tensor of `name` when it is coded on the same grid as `c`.
    fn twin(&self, name: &str, c: &Codes) -> Option<&Codes> {
        match &self.get(name)?.data {
            Data::Codes(o) if (o.bits, o.rows, o.cols, o.group) == (c.bits, c.rows, c.cols, c.group) => Some(o),
            _ => None,
        }
    }
}

pub fn f16_bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| f32_to_f16(*x)).collect()
}

// ---------------------------------------------------------------------
// the range coder
// ---------------------------------------------------------------------

const PROB: u32 = 12;
const ONE: u32 = 1 << PROB;
const LANES: usize = 4;
const LOW: u32 = 1 << 16;

/// Symbol frequencies of a set of contexts, `[contexts][symbols]`, each row summing to `ONE`.
struct Model {
    symbols: usize,
    freq: Vec<u16>,
    /// decoder: per context and 12-bit slot, `symbol << 24 | (freq − 1) << 12 | slot − start`
    slots: Vec<u32>,
}

impl Model {
    /// Fit to counts; a context never seen gets a flat row (it is never used).
    fn fit(counts: &[u64], symbols: usize) -> Self {
        let mut freq = vec![0u16; counts.len()];
        for (c, f) in counts.chunks_exact(symbols).zip(freq.chunks_exact_mut(symbols)) {
            let total: u64 = c.iter().sum();
            if total == 0 {
                f[0] = (ONE - 1) as u16;
                f[1] = 1;
                continue;
            }
            let mut left = ONE as i64;
            for (f, &c) in f.iter_mut().zip(c) {
                if c > 0 {
                    *f = ((c as u128 * ONE as u128 / total as u128) as u64).clamp(1, ONE as u64 - 1) as u16;
                    left -= *f as i64;
                }
            }
            // the rounding rest goes to (or comes from) the most frequent symbols
            while left != 0 {
                let best = (0..symbols).filter(|&i| left > 0 || f[i] > 1).max_by_key(|&i| (f[i], std::cmp::Reverse(i))).unwrap();
                let step = if left > 0 { left.min((ONE - 1) as i64 - f[best] as i64) } else { left.max(-(f[best] as i64 / 2).max(1)) };
                if step == 0 {
                    // one symbol holds everything: a neighbour takes the last slot
                    let other = if best == 0 { 1 } else { 0 };
                    f[other] += 1;
                    left -= 1;
                    continue;
                }
                f[best] = (f[best] as i64 + step) as u16;
                left -= step;
            }
        }
        Self { symbols, freq, slots: Vec::new() }
    }

    fn write(&self, out: &mut Vec<u8>) {
        // 12-bit rows, runs of zeros as one marker: 0xF000 | run
        let mut words: Vec<u16> = Vec::new();
        let mut run = 0u16;
        for &f in &self.freq {
            if f == 0 && run < 0xFFF {
                run += 1;
                continue;
            }
            if run > 0 {
                words.push(0xF000 | run);
                run = 0;
            }
            if f == 0 {
                run = 1;
            } else {
                words.push(f);
            }
        }
        if run > 0 {
            words.push(0xF000 | run);
        }
        out.extend_from_slice(&(words.len() as u32).to_le_bytes());
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    fn read(r: &mut Reader, contexts: usize, symbols: usize) -> Result<Self, String> {
        let n = r.u32()? as usize;
        let mut freq = Vec::with_capacity(contexts * symbols);
        for _ in 0..n {
            let w = r.u16()?;
            if w >= 0xF000 {
                freq.resize(freq.len() + (w & 0xFFF) as usize, 0);
            } else {
                freq.push(w);
            }
        }
        if freq.len() != contexts * symbols {
            return Err("TinyASR pack: a damaged probability table".into());
        }
        let mut slots = vec![0u32; contexts * ONE as usize];
        for (f, s) in freq.chunks_exact(symbols).zip(slots.chunks_exact_mut(ONE as usize)) {
            if f.iter().map(|x| *x as u32).sum::<u32>() != ONE {
                return Err("TinyASR pack: a damaged probability table".into());
            }
            let mut at = 0usize;
            for (sym, &f) in f.iter().enumerate() {
                for i in 0..f as usize {
                    s[at + i] = (sym as u32) << 24 | (f as u32 - 1) << 12 | i as u32;
                }
                at += f as usize;
            }
        }
        Ok(Self { symbols, freq, slots })
    }

    /// `(freq, start)` of every symbol of every context.
    fn spans(&self) -> Vec<(u32, u32)> {
        let mut out = Vec::with_capacity(self.freq.len());
        for row in self.freq.chunks_exact(self.symbols) {
            let mut at = 0u32;
            for &f in row {
                out.push((f as u32, at));
                at += f as u32;
            }
        }
        out
    }
}

/// Encode `n` symbols, `at(i) = (context, symbol)`.
fn encode(model: &Model, spans: &[(u32, u32)], n: usize, at: impl Fn(usize) -> (usize, usize)) -> Vec<u8> {
    let mut state = [LOW; LANES];
    let mut words: Vec<u16> = Vec::with_capacity(n / 4 + 8);
    for i in (0..n).rev() {
        let (c, s) = at(i);
        let (f, start) = spans[c * model.symbols + s];
        debug_assert!(f > 0, "symbol {s} of context {c} has no probability");
        let x = &mut state[i % LANES];
        if *x as u64 >= (f as u64) << (32 - PROB) {
            words.push(*x as u16);
            *x >>= 16;
        }
        *x = ((*x / f) << PROB) + *x % f + start;
    }
    let mut out = Vec::with_capacity(words.len() * 2 + 16);
    for s in state {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for w in words.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Decode `out.len()` symbols; `ctx(i)` names the context of symbol `i`.
#[inline(always)]
fn decode(model: &Model, bytes: &[u8], out: &mut [u8], ctx: impl Fn(usize) -> usize) -> Result<(), String> {
    if bytes.len() < 4 * LANES || bytes.len() % 2 != 0 {
        return Err("TinyASR pack: a stream is cut short".into());
    }
    let mut state = [0u32; LANES];
    for (s, b) in state.iter_mut().zip(bytes.chunks_exact(4)) {
        *s = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }
    let words = &bytes[4 * LANES..];
    let mut at = 0usize;
    let contexts = model.slots.len() >> PROB;
    for (i, o) in out.iter_mut().enumerate() {
        let x = &mut state[i % LANES];
        let slot = *x & (ONE - 1);
        let e = model.slots[(ctx(i).min(contexts - 1) << PROB) + slot as usize];
        *o = (e >> 24) as u8;
        *x = ((e >> 12 & 0xFFF) + 1).wrapping_mul(*x >> PROB).wrapping_add(e & 0xFFF);
        if *x < LOW {
            // a damaged stream reads zeros past its end; the final check reports it
            let w = if at + 2 <= words.len() { u16::from_le_bytes([words[at], words[at + 1]]) } else { 0 };
            at += 2;
            *x = *x << 16 | w as u32;
        }
    }
    if at != words.len() || state != [LOW; LANES] {
        return Err("TinyASR pack: a damaged stream".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------
// contexts
// ---------------------------------------------------------------------

/// Quarter steps of the 4-bit grid, ±8.5.
const HALF: i32 = 34;
const CTX4: usize = 2 * HALF as usize + 2;
const NO_PARENT: usize = CTX4 - 1;

/// One row of predictions in units of the row's own grid, times four:
/// `ctx = round(4·(a·x + b·y) / s) + HALF`, clamped.
fn contexts(c: &Codes, twins: [Option<&Codes>; 2], mix: [f32; 2], r: usize, ctx: &mut [u8]) {
    let g = c.groups();
    if twins[0].is_none() && twins[1].is_none() {
        ctx.fill(NO_PARENT as u8);
        return;
    }
    let zero = [0i8; 256];
    for k in 0..g {
        let (lo, hi) = (k * c.group, ((k + 1) * c.group).min(c.cols));
        let s = f16_to_f32(c.scale[r * g + k]);
        let inv = if s > 0.0 { 4.0 / s } else { 0.0 };
        let part = |t: usize| match twins[t] {
            Some(o) => (mix[t] * f16_to_f32(o.scale[r * g + k]) * inv, &o.q[r * c.cols + lo..r * c.cols + hi]),
            None => (0.0, &zero[..hi - lo]),
        };
        let ((a, x), (b, y)) = (part(0), part(1));
        for ((o, x), y) in ctx[lo..hi].iter_mut().zip(x).zip(y) {
            let p = a * *x as f32 + b * *y as f32;
            // round half away from zero through a truncating cast: the same on every machine
            let p = p.clamp(-(HALF as f32), HALF as f32);
            *o = ((p + if p >= 0.0 { 0.5 } else { -0.5 }) as i32 + HALF) as u8;
        }
    }
}

/// Least-squares weights of the parents' values for `c`.
fn regress(c: &Codes, twins: [Option<&Codes>; 2]) -> [f32; 2] {
    let (mut xx, mut xy, mut yy, mut xt, mut yt) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let (mut t, mut x, mut y) = (vec![0f32; c.cols], vec![0f32; c.cols], vec![0f32; c.cols]);
    for r in 0..c.rows {
        c.row(r, &mut t);
        if let Some(o) = twins[0] {
            o.row(r, &mut x);
        }
        if let Some(o) = twins[1] {
            o.row(r, &mut y);
        }
        for i in 0..c.cols {
            let (t, x, y) = (t[i] as f64, x[i] as f64, y[i] as f64);
            xx += x * x;
            xy += x * y;
            yy += y * y;
            xt += x * t;
            yt += y * t;
        }
    }
    let det = xx * yy - xy * xy;
    if det > 1e-6 * xx * yy && det > 0.0 {
        [((xt * yy - yt * xy) / det) as f32, ((yt * xx - xt * xy) / det) as f32]
    } else if xx > 0.0 {
        [(xt / xx) as f32, 0.0]
    } else if yy > 0.0 {
        [0.0, (yt / yy) as f32]
    } else {
        [0.0, 0.0]
    }
}

/// f16 bits as an integer that grows with the value.
fn ordered(b: u16) -> u16 {
    if b & 0x8000 != 0 { !b } else { b | 0x8000 }
}

fn unordered(o: u16) -> u16 {
    if o & 0x8000 != 0 { o & 0x7FFF } else { !o }
}

// ---------------------------------------------------------------------
// a pack
// ---------------------------------------------------------------------

const MAGIC: &[u8; 4] = b"TAP1";
/// 4-bit codes, 8-bit code residuals, scale bytes (high, low), value bytes (high, low)
const M_Q4: usize = 0;
const M_Q8: usize = 1;
const M_SH: usize = 2;
const M_SL: usize = 3;
const M_VH: usize = 4;
const M_VL: usize = 5;
const MODELS: [(usize, usize); 6] = [(CTX4, 16), (2, 256), (2, 256), (2, 256), (2, 256), (2, 256)];

struct Plan<'a> {
    t: &'a Tensor,
    twins: [Option<&'a Codes>; 2],
    /// the parent's values of the same shape, for a half-precision tensor
    values: Option<&'a [u16]>,
    mix: [f32; 2],
}

/// The symbols of one tensor: `(model, contexts, symbols)` streams in decoding order.
fn symbols(p: &Plan) -> Vec<(usize, Vec<u8>, Vec<u8>)> {
    let delta = |v: &[u16], from: Option<&[u16]>| -> (u8, Vec<u8>, Vec<u8>) {
        let d: Vec<u16> = match from {
            Some(o) => v.iter().zip(o).map(|(a, b)| ordered(*a).wrapping_sub(ordered(*b)).wrapping_add(0x8000)).collect(),
            None => v.iter().map(|a| ordered(*a)).collect(),
        };
        (from.is_some() as u8, d.iter().map(|x| (x >> 8) as u8).collect(), d.iter().map(|x| *x as u8).collect())
    };
    match &p.t.data {
        Data::F16(v) => {
            let (c, hi, lo) = delta(v, p.values);
            vec![(M_VH, vec![c; hi.len()], hi), (M_VL, vec![c; lo.len()], lo)]
        }
        Data::Codes(c) => {
            let near = p.twins[0].or(p.twins[1]);
            let (sc, hi, lo) = delta(&c.scale, near.map(|o| o.scale.as_slice()));
            let mut out = vec![(M_SH, vec![sc; hi.len()], hi), (M_SL, vec![sc; lo.len()], lo)];
            let mut ctx = vec![0u8; c.q.len()];
            for (r, row) in ctx.chunks_exact_mut(c.cols.max(1)).enumerate() {
                contexts_any(c, p.twins, p.mix, r, row);
            }
            if c.bits == 4 {
                out.push((M_Q4, ctx, c.q.iter().map(|q| (*q + 8) as u8).collect()));
            } else {
                let has = near.is_some() as u8;
                let sym = c.q.iter().zip(&ctx).map(|(q, p)| (*q as u8).wrapping_sub(*p).wrapping_add(128)).collect();
                out.push((M_Q8, vec![has; c.q.len()], sym));
            }
            out
        }
    }
}

/// Contexts of a 4-bit row, or the predicted code (as a byte) of an 8-bit one.
fn contexts_any(c: &Codes, twins: [Option<&Codes>; 2], mix: [f32; 2], r: usize, out: &mut [u8]) {
    if c.bits == 4 {
        return contexts(c, twins, mix, r, out);
    }
    let g = c.groups();
    let zero = vec![0i8; c.group];
    for k in 0..g {
        let (lo, hi) = (k * c.group, ((k + 1) * c.group).min(c.cols));
        let s = f16_to_f32(c.scale[r * g + k]);
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        let part = |t: usize| match twins[t] {
            Some(o) => (mix[t] * f16_to_f32(o.scale[r * g + k]) * inv, &o.q[r * c.cols + lo..r * c.cols + hi]),
            None => (0.0, &zero[..hi - lo]),
        };
        let ((a, x), (b, y)) = (part(0), part(1));
        for ((o, x), y) in out[lo..hi].iter_mut().zip(x).zip(y) {
            let p = (a * *x as f32 + b * *y as f32).clamp(-127.0, 127.0);
            *o = (p + if p >= 0.0 { 0.5 } else { -0.5 }) as i32 as i8 as u8;
        }
    }
}

/// The compact form of `w` against `parents` (at most two, in the order the
/// reader will pass them). `names` is the file's shared list of tensor names.
pub fn encode_pack(w: &Weights, parents: &[&Weights], names: &[String]) -> Result<Vec<u8>, String> {
    let plans: Vec<Plan> = w
        .tensors
        .iter()
        .map(|t| {
            let (twins, values) = twins_of(t, parents);
            let mix = match &t.data {
                Data::Codes(c) if twins.iter().any(|t| t.is_some()) => regress(c, twins),
                _ => [0.0; 2],
            };
            Plan { t, twins, values, mix }
        })
        .collect();
    let streams: Vec<Vec<(usize, Vec<u8>, Vec<u8>)>> = plans.iter().map(symbols).collect();
    let mut counts: Vec<Vec<u64>> = MODELS.iter().map(|(c, s)| vec![0u64; c * s]).collect();
    for (m, ctx, sym) in streams.iter().flatten() {
        for (c, s) in ctx.iter().zip(sym) {
            counts[*m][*c as usize * MODELS[*m].1 + *s as usize] += 1;
        }
    }
    let models: Vec<Model> = counts.iter().zip(MODELS).map(|(c, (_, s))| Model::fit(c, s)).collect();
    let spans: Vec<_> = models.iter().map(Model::spans).collect();
    let mut out = MAGIC.to_vec();
    for m in &models {
        m.write(&mut out);
    }
    let mut dir: Vec<u8> = (plans.len() as u32).to_le_bytes().to_vec();
    let mut body: Vec<u8> = Vec::new();
    for (p, streams) in plans.iter().zip(&streams) {
        let id = names.iter().position(|n| *n == p.t.name).ok_or_else(|| format!("{}: not in the list of names", p.t.name))?;
        dir.extend_from_slice(&(id as u16).to_le_bytes());
        let (bits, group) = match &p.t.data {
            Data::F16(_) => (16u8, 0usize),
            Data::Codes(c) => (c.bits, c.group),
        };
        dir.push(bits);
        dir.push(p.t.shape.len() as u8);
        for d in &p.t.shape {
            dir.extend_from_slice(&(*d as u32).to_le_bytes());
        }
        if bits != 16 {
            dir.extend_from_slice(&(group as u16).to_le_bytes());
            dir.extend_from_slice(&p.mix[0].to_le_bytes());
            dir.extend_from_slice(&p.mix[1].to_le_bytes());
        }
        for (m, ctx, sym) in streams {
            let b = encode(&models[*m], &spans[*m], sym.len(), |i| (ctx[i] as usize, sym[i] as usize));
            dir.extend_from_slice(&(b.len() as u32).to_le_bytes());
            body.extend_from_slice(&b);
        }
    }
    out.extend_from_slice(&(dir.len() as u32).to_le_bytes());
    out.extend_from_slice(&dir);
    out.extend_from_slice(&body);
    Ok(out)
}

type Twins<'a> = ([Option<&'a Codes>; 2], Option<&'a [u16]>);

fn twins_of<'a>(t: &Tensor, parents: &[&'a Weights]) -> Twins<'a> {
    let mut twins = [None; 2];
    let mut values = None;
    match &t.data {
        Data::Codes(c) => {
            for (slot, p) in twins.iter_mut().zip(parents) {
                *slot = p.twin(&t.name, c);
            }
        }
        Data::F16(v) => {
            values = parents.iter().find_map(|p| match &p.get(&t.name)?.data {
                Data::F16(o) if o.len() == v.len() => Some(o.as_slice()),
                _ => None,
            });
        }
    }
    (twins, values)
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self.b.get(self.at..self.at.saturating_add(n)).ok_or("TinyASR pack: cut short")?;
        self.at += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

struct Entry<'a> {
    name: usize,
    bits: u8,
    group: usize,
    shape: Vec<usize>,
    mix: [f32; 2],
    streams: Vec<&'a [u8]>,
}

/// Unpack a pack written by [`encode_pack`] with the same parents and names.
pub fn decode_pack(bytes: &[u8], parents: &[Arc<Weights>], names: &[String], pool: Option<&Pool>) -> Result<Weights, String> {
    let mut r = Reader { b: bytes, at: 0 };
    if r.take(4)? != MAGIC {
        return Err("not a TinyASR pack".into());
    }
    let mut models = Vec::with_capacity(MODELS.len());
    for (c, s) in MODELS {
        models.push(Model::read(&mut r, c, s)?);
    }
    let dir_len = r.u32()? as usize;
    let mut d = Reader { b: r.take(dir_len)?, at: 0 };
    let n = d.u32()? as usize;
    if n > 1 << 16 {
        return Err("TinyASR pack: a damaged directory".into());
    }
    let mut entries = Vec::with_capacity(n);
    for _ in 0..n {
        let name = d.u16()? as usize;
        let (bits, nd) = (d.u8()?, d.u8()? as usize);
        let mut shape = Vec::with_capacity(nd);
        for _ in 0..nd {
            shape.push(d.u32()? as usize);
        }
        let len = shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).filter(|n| *n <= 1 << 28);
        if name >= names.len() || len.is_none() || !matches!(bits, 4 | 8 | 16) {
            return Err("TinyASR pack: a damaged directory".into());
        }
        let (mut group, mut mix) = (0, [0f32; 2]);
        if bits != 16 {
            group = d.u16()? as usize;
            mix = [d.f32()?, d.f32()?];
            if group == 0 || nd < 2 || shape[0] == 0 || (bits == 4 && group > 256) {
                return Err("TinyASR pack: a damaged directory".into());
            }
        }
        let mut streams = Vec::with_capacity(3);
        for _ in 0..if bits == 16 { 2 } else { 3 } {
            let n = d.u32()? as usize;
            streams.push(r.take(n)?);
        }
        entries.push(Entry { name, bits, group, shape, mix, streams });
    }
    let mut out: Vec<Option<Result<Tensor, String>>> = (0..n).map(|_| None).collect();
    let op = Shared(out.as_mut_ptr());
    let next = std::sync::atomic::AtomicUsize::new(0);
    // big tensors first, one at a time to whichever thread is free
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(entries[i].streams.iter().map(|s| s.len()).sum::<usize>()));
    let workers = pool.map_or(1, |p| p.n_workers() + 1);
    let parents: Vec<&Weights> = parents.iter().map(|p| p.as_ref()).collect();
    par(pool, workers, 1, &|_, _| {
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(&i) = order.get(i) else { break };
            let t = unpack(&entries[i], &names[entries[i].name], &models, &parents);
            // SAFETY: slot `i` is written by the one thread that drew it.
            unsafe { *op.ptr().add(i) = Some(t) };
        }
    });
    let tensors = out.into_iter().map(|t| t.unwrap_or_else(|| Err("TinyASR pack: a tensor was skipped".into()))).collect::<Result<Vec<_>, _>>()?;
    Ok(Weights::new(tensors))
}

fn unpack(e: &Entry, name: &str, models: &[Model], parents: &[&Weights]) -> Result<Tensor, String> {
    let words = |hi: &[u8], lo: &[u8], from: Option<&[u16]>, n: usize, mh: usize, ml: usize| -> Result<Vec<u16>, String> {
        let c = from.is_some() as usize;
        let (mut h, mut l) = (vec![0u8; n], vec![0u8; n]);
        decode(&models[mh], hi, &mut h, |_| c)?;
        decode(&models[ml], lo, &mut l, |_| c)?;
        Ok((0..n)
            .map(|i| {
                let d = (h[i] as u16) << 8 | l[i] as u16;
                unordered(match from {
                    Some(o) => d.wrapping_sub(0x8000).wrapping_add(ordered(o[i])),
                    None => d,
                })
            })
            .collect())
    };
    let len: usize = e.shape.iter().product();
    let mut t = Tensor { name: name.to_string(), shape: e.shape.clone(), data: Data::F16(Vec::new()) };
    if e.bits == 16 {
        t.data = Data::F16(vec![0; len]);
        let (_, from) = twins_of(&t, parents);
        t.data = Data::F16(words(e.streams[0], e.streams[1], from, len, M_VH, M_VL)?);
        return Ok(t);
    }
    let (rows, cols) = (e.shape[0], len / e.shape[0]);
    t.data = Data::Codes(Codes { bits: e.bits, rows, cols, group: e.group, q: Vec::new(), scale: Vec::new() });
    let (twins, _) = twins_of(&t, parents);
    let Data::Codes(c) = &mut t.data else { unreachable!() };
    let near = twins[0].or(twins[1]).map(|o| o.scale.as_slice());
    c.scale = words(e.streams[0], e.streams[1], near, rows * cols.div_ceil(e.group), M_SH, M_SL)?;
    let mut ctx = vec![0u8; len];
    for (r, row) in ctx.chunks_exact_mut(cols.max(1)).enumerate() {
        contexts_any(c, twins, e.mix, r, row);
    }
    let mut sym = vec![0u8; len];
    if e.bits == 4 {
        decode(&models[M_Q4], e.streams[2], &mut sym, |i| ctx[i] as usize)?;
        c.q = sym.iter().map(|s| *s as i8 - 8).collect();
    } else {
        let has = near.is_some() as usize;
        decode(&models[M_Q8], e.streams[2], &mut sym, |_| has)?;
        c.q = sym.iter().zip(&ctx).map(|(s, p)| s.wrapping_sub(128).wrapping_add(*p) as i8).collect();
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        }
    }

    fn quantize(v: &[f32], rows: usize, bits: u8, group: usize) -> Data {
        let cols = v.len() / rows;
        let top = if bits == 4 { 7.0 } else { 127.0 };
        let (mut q, mut scale) = (Vec::new(), Vec::new());
        for row in v.chunks_exact(cols) {
            for g in row.chunks(group) {
                let s = f32_to_f16(g.iter().fold(0f32, |a, b| a.max(b.abs())) / top);
                scale.push(s);
                q.extend(g.iter().map(|x| (x / f16_to_f32(s).max(1e-9)).round().clamp(-top, top) as i8));
            }
        }
        Data::Codes(Codes { bits, rows, cols, group, q, scale })
    }

    fn sample(seed: u64, near: Option<&[Vec<f32>]>) -> (Weights, Vec<Vec<f32>>) {
        let mut r = rng(seed);
        let mut raw = Vec::new();
        let mut make = |n: usize, k: usize| -> Vec<f32> {
            let v: Vec<f32> = (0..n).map(|i| (r() + r() + r()) * 0.1 + near.map_or(0.0, |o| o[k][i])).collect();
            raw.push(v.clone());
            v
        };
        let (a, b, c, d) = (make(40 * 144, 0), make(9 * 130, 1), make(77, 2), make(3 * 200, 3));
        let t = |name: &str, shape: Vec<usize>, data: Data| Tensor { name: name.into(), shape, data };
        let mut list = vec![
            t("z.weight", vec![40, 144], quantize(&a, 40, 4, 64)),
            t("emb", vec![9, 130], quantize(&b, 9, 8, 130)),
            t("bias", vec![77], Data::F16(f16_bits(&c))),
            t("dead", vec![4, 64], Data::Codes(Codes { bits: 4, rows: 4, cols: 64, group: 64, q: vec![0; 256], scale: vec![0; 4] })),
        ];
        if near.is_none() {
            list.push(t("only.here", vec![3, 200], quantize(&d, 3, 4, 64)));
        }
        (Weights::new(list), raw)
    }

    #[test]
    fn a_pack_comes_back_bit_for_bit() {
        let (base, raw) = sample(1, None);
        let small: Vec<Vec<f32>> = raw.iter().map(|v| v.iter().map(|x| x * 4.0).collect()).collect();
        let (child, _) = sample(2, Some(&small));
        let names: Vec<String> = base.tensors.iter().map(|t| t.name.clone()).collect();
        let b = encode_pack(&base, &[], &names).unwrap();
        let base2 = Arc::new(decode_pack(&b, &[], &names, None).unwrap());
        assert_eq!(*base2, base);
        for parents in [vec![], vec![base2.clone()], vec![base2.clone(), base2.clone()]] {
            let refs: Vec<&Weights> = parents.iter().map(|p| p.as_ref()).collect();
            let c = encode_pack(&child, &refs, &names).unwrap();
            assert_eq!(decode_pack(&c, &parents, &names, None).unwrap(), child);
        }
    }

    #[test]
    fn a_damaged_pack_is_an_error_not_a_crash() {
        let (base, _) = sample(3, None);
        let names: Vec<String> = base.tensors.iter().map(|t| t.name.clone()).collect();
        let good = encode_pack(&base, &[], &names).unwrap();
        for cut in [0, 3, 10, good.len() / 2, good.len() - 1] {
            assert!(decode_pack(&good[..cut], &[], &names, None).is_err());
        }
        for at in (0..good.len()).step_by(97) {
            let mut bad = good.clone();
            bad[at] ^= 0x41;
            let _ = decode_pack(&bad, &[], &names, None);
        }
    }

    #[test]
    fn half_floats_keep_their_order() {
        for b in [0u16, 1, 0x3C00, 0x7BFF, 0x8000, 0x8001, 0xBC00, 0xFBFF] {
            assert_eq!(unordered(ordered(b)), b);
        }
        assert!(ordered(0xBC00) < ordered(0x8001) && ordered(0x0001) < ordered(0x3C00));
    }
}
