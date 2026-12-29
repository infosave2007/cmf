//! A batch of segments through a pack's encoder as a list of dispatches over
//! two buffers — the pack's weights as f32, and one arena for every plane of
//! the batch — for the devices whose kernels are `device.wgsl`: wgpu, and
//! Metal, which reads the same bodies. One set of bindings serves the whole
//! list, and a dispatch differs by its numbers alone.

use super::net::{Act, BINS, Gate, N_MEL, Op, Program, R, Spans, Step};
use std::collections::BTreeMap;

const SRC: &str = include_str!("device.wgsl");
/// Rows of a running mean's stretch.
const RUN: usize = 32;
/// Bytes from the numbers of one dispatch to the next's, and bytes they take at most.
pub(crate) const SLOT: usize = 256;
pub(crate) const NUMBERS: usize = 128;
/// The numbers of the products `tile0` … `tile2`.
pub(crate) const TILE: &str = "x w y nb rows k cx cy jobs seg heads share alpha:f";

/// Where a pack's weights lie in their block, in vec4s.
pub(crate) struct Stock {
    /// weight and bias
    mats: Vec<(u32, Option<u32>)>,
    vecs: Vec<u32>,
    /// `[head][distance][dims]`
    keys: Vec<u32>,
    taps: Vec<(u32, u32)>,
    front: Option<FrontStock>,
}

struct FrontStock {
    conv: Vec<(u32, u32)>,
    seven: (u32, u32),
    out: (u32, Option<u32>),
    norm: Option<u32>,
    lang: u32,
}

/// The sections of the kernel file: name, kind, its numbers' names, text.
pub(crate) fn sections() -> impl Iterator<Item = (&'static str, &'static str, &'static str, &'static str)> {
    SRC.split("\n//# ").map(|s| {
        let (head, body) = s.split_once('\n').unwrap_or((s, ""));
        let (name, words) = head.split_once(": ").unwrap_or((head, ""));
        let (name, kind) = name.split_once(' ').unwrap_or((name, ""));
        (name, kind, words, body)
    })
}

/// The weights of a pack as one block of f32, and where each lies in it.
pub(crate) fn stock(p: &Program) -> Result<(Vec<f32>, Stock), String> {
    let mut all: Vec<f32> = Vec::new();
    let mut put = |v: &[f32]| {
        let at = all.len() / 4;
        all.extend_from_slice(v);
        all.resize(all.len().next_multiple_of(4), 0.0);
        at as u32
    };
    let projection = p.front.as_ref().map(|f| f.out);
    let mut mats = Vec::with_capacity(p.mats.len());
    for (i, m) in p.mats.iter().enumerate() {
        if Some(i) != projection && (m.rows % 4 != 0 || m.cols % 4 != 0) {
            return Err("a matrix whose sides are no multiples of four".into());
        }
        // the front end's projection has an order of its own
        let w = if Some(i) == projection { put(&p.front_projection()) } else { put(&p.dense(i)) };
        mats.push((w, (!m.bias.is_empty()).then(|| put(&m.bias))));
    }
    let keys = p
        .pos
        .iter()
        .zip(p.ops.iter().filter_map(|o| if let Op::Attn { heads, pd, .. } = o { Some((*heads, *pd)) } else { None }))
        .map(|(k, (heads, pd))| {
            let wide = 2 * k.reach - 1;
            let mut near = vec![0f32; k.keys.len()];
            for h in 0..heads {
                for d in 0..pd {
                    for j in 0..wide {
                        near[(h * wide + j) * pd + d] = k.keys[(h * pd + d) * wide + j];
                    }
                }
            }
            put(&near)
        })
        .collect();
    let (vecs, taps) = (p.vecs.iter().map(|v| put(v)).collect(), p.taps.iter().map(|t| (put(&t.w), put(&t.bias))).collect());
    let front = p.front.as_ref().map(|fr| {
        let conv = fr
            .conv
            .iter()
            .map(|(w, b, co, ..)| {
                // nine values of the first convolution's patch take twelve lanes
                let (from, to) = (w.len() / co, (w.len() / co).next_multiple_of(4));
                let wide: Vec<f32> = w.chunks_exact(from).flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(0.0, to - from))).collect();
                (put(&wide), put(b))
            })
            .collect();
        FrontStock {
            conv,
            seven: (put(&fr.dw.0), put(&fr.dw.1)),
            out: mats[fr.out],
            norm: fr.norm.as_ref().map(|(b, _)| put(b)),
            lang: put(if p.lang.is_empty() { &[0.0] } else { &p.lang }),
        }
    });
    Ok((all, Stock { mats, vecs, keys, taps, front }))
}

/// The segments at one rate, their tables placed in `t` (places in vec4s).
#[derive(Clone, Default)]
struct Rate {
    rows: usize,
    /// vec4s of the attention maps for one head
    maps: usize,
    segs: usize,
    seg: u32,
    of: u32,
    runs: usize,
    run: u32,
    first: u32,
    /// tiles of a map (scores) and of its rows (values), and how many
    scores: (u32, usize),
    values: (u32, usize),
}

fn place(table: &mut Vec<i32>, v: impl IntoIterator<Item = i32>) -> u32 {
    let at = table.len() / 4;
    table.extend(v);
    table.resize(table.len().next_multiple_of(4), 0);
    at as u32
}

fn rate(s: &Spans, table: &mut Vec<i32>, stacks: bool) -> Rate {
    let mut r = Rate { rows: s.of.len(), segs: s.segs.len(), ..Default::default() };
    let mut segs = s.segs.clone();
    for g in &mut segs {
        g[3] = r.maps as i32;
        r.maps += g[1] as usize * (g[1] as usize).div_ceil(4);
    }
    r.seg = place(table, segs.iter().flatten().copied());
    r.of = place(table, s.of.iter().copied());
    if stacks {
        let (mut run, mut first, mut scores, mut values) = (Vec::new(), vec![0], Vec::new(), Vec::new());
        for (i, g) in segs.iter().enumerate() {
            for t in (0..g[1]).step_by(RUN) {
                run.extend([g[0] + t, (g[1] - t).min(RUN as i32), t, 0]);
            }
            first.push(run.len() as i32 / 4);
            for m in (0..g[1]).step_by(64) {
                values.extend([i as i32, m, 0, 0]);
                scores.extend((0..g[1]).step_by(64).flat_map(|n| [i as i32, m, n, 0]));
            }
        }
        r.runs = run.len() / 4;
        r.scores.1 = scores.len() / 4;
        r.values.1 = values.len() / 4;
        r.run = place(table, run);
        r.first = place(table, first);
        r.scores.0 = place(table, scores);
        r.values.0 = place(table, values);
    }
    r
}

/// The dispatches of a batch.
#[derive(Default)]
pub(crate) struct Plan {
    /// kernel and workgroups; the numbers of step `i` begin at word `i · SLOT / 4` of `numbers`
    pub steps: Vec<(&'static str, [u32; 3])>,
    pub numbers: Vec<u32>,
    pub table: Vec<i32>,
    /// the arena's size and where the log-mel goes, in vec4s; the output is its beginning
    pub arena: usize,
    pub mel: usize,
    pub feats: Vec<f32>,
    /// floats of the output, and what [`Plan::cut`] needs
    pub out: usize,
    frames: Vec<usize>,
}

impl Plan {
    /// More workgroups in a dispatch than a device has to take?
    pub(crate) fn too_wide(&self) -> bool {
        self.steps.iter().any(|(_, d)| d.iter().any(|d| *d > 65_535))
    }

    /// The segments' rows out of the output plane.
    pub(crate) fn cut(&self, p: &Program, out: &[f32]) -> Result<Vec<f32>, String> {
        if !out.iter().all(|v| v.is_finite()) {
            return Err("the encoder came back with a value that is not finite".into());
        }
        let padded: Vec<usize> = self.frames.iter().map(|n| p.rows(*n, 1)).collect();
        Ok(super::net::cut_rows(out, &self.frames, &padded, p.regs[p.output]))
    }

    fn step(&mut self, name: &'static str, words: &[u32], dims: [usize; 3]) {
        self.steps.push((name, dims.map(|d| d as u32)));
        let at = self.numbers.len();
        self.numbers.extend_from_slice(words);
        self.numbers.resize(at + SLOT / 4, 0);
    }

    /// `n` vec4s, an invocation each.
    fn each(&mut self, name: &'static str, n: usize, words: &[u32]) {
        let groups = n.div_ceil(256).max(1);
        let x = groups.min(65_535);
        self.step(name, &[&[n as u32], words].concat(), [x, groups.div_ceil(x), 1]);
    }

    /// `n` jobs, a workgroup each.
    fn rows(&mut self, name: &'static str, n: usize, words: &[u32]) {
        let x = n.clamp(1, 65_535);
        self.step(name, &[&[n as u32], words].concat(), [x, n.div_ceil(x), 1]);
    }

    /// `y [nb][rows] = alpha · x [nb][cols] · wᵀ`.
    fn product(&mut self, y: u32, x: u32, w: u32, nb: usize, rows: usize, cols: usize, alpha: f32) {
        let words = [x, w, y, nb as u32, rows as u32, cols as u32, (cols / 4) as u32, (rows / 4) as u32, 0, 0, 0, 0, alpha.to_bits()];
        self.step("tile0", &words, [rows.div_ceil(64), nb.div_ceil(64), 1]);
    }

    fn end(&mut self, y: u32, b: Option<u32>, rows: usize, cols: usize, act: Act, pre: f32) {
        if b.is_some() || act != Act::None || pre != 1.0 {
            // the bias comes before the scale in no caller that has both
            self.each("end", rows * cols / 4, &[y, b.unwrap_or(0), (cols / 4) as u32, b.is_some() as u32, act_code(act), pre.to_bits()]);
        }
    }
}

fn act_code(a: Act) -> u32 {
    match a {
        Act::None => 0,
        Act::Silu => 1,
        Act::SwooshL => 2,
        Act::SwooshR => 3,
        Act::Swash => 4,
        Act::Gelu => 5,
    }
}

/// A batch — log-mel `[frames, 80]` and a language a segment, ready rows for a
/// program without a front end — as a list of dispatches.
pub(crate) fn plan(p: &Program, dev: &Stock, mels: &[&[f32]], langs: &[usize]) -> Result<Plan, String> {
    // where every segment lies at every rate: the front end's four, then the planes'
    if p.regs.iter().any(|r| r.cols % 4 != 0) {
        return Err("a plane whose width is no multiple of four".into());
    }
    let same = |n: Vec<usize>| Spans::new(n.into_iter().map(|n| (n, n)));
    let mut table: Vec<i32> = Vec::new();
    let (mut frames, mut stage) = (mels.iter().map(|m| m.len() / p.dim).collect::<Vec<usize>>(), Vec::new());
    if p.front.is_some() {
        let mel: Vec<usize> = mels.iter().map(|m| m.len() / N_MEL).collect();
        if mel.iter().any(|t| *t < 9) {
            return Err("a segment shorter than the front end".into());
        }
        frames = mel.iter().map(|t| super::net::front_frames(*t)).collect();
        stage = [same(mel.clone()), same(mel.iter().map(|t| t - 2).collect()), same(mel.iter().map(|t| (t - 5) / 2 + 1).collect()), same(frames.clone())]
            .iter()
            .map(|s| rate(s, &mut table, false))
            .collect();
    }
    let mut rates: BTreeMap<usize, Rate> = BTreeMap::new();
    for r in &p.regs {
        rates.entry(r.ds).or_insert_with(|| rate(&p.spans(&frames, r.ds), &mut table, true));
    }
    let lang_at = place(&mut table, langs.iter().map(|l| *l as i32));

    // the arena: the plane that is read back first, then the input's, then the
    // front end's own planes and, over them, everything the stacks use
    let mut at = 0usize;
    let take = |at: &mut usize, vec4s: usize| {
        let a = *at;
        *at += vec4s.next_multiple_of(16);
        a as u32
    };
    let size = |b: usize| p.regs.iter().filter(|r| r.buf == b).map(|r| rates[&r.ds].rows * r.cols / 4).max().unwrap_or(0);
    let mut planes = vec![0u32; p.bufs];
    let (out_buf, in_buf) = (p.regs[p.output].buf, p.regs[p.input].buf);
    planes[out_buf] = take(&mut at, size(out_buf));
    if in_buf != out_buf {
        planes[in_buf] = take(&mut at, size(in_buf));
    }
    let shared = at;
    for (b, plane) in planes.iter_mut().enumerate().filter(|(b, _)| *b != out_buf && *b != in_buf) {
        *plane = take(&mut at, size(b));
    }
    let heads = p.ops.iter().map(|o| if let Op::Attn { src, heads, .. } = o { rates[&p.regs[*src].ds].maps * heads } else { 0 }).max().unwrap_or(0);
    let maps = take(&mut at, heads);
    let widest = p.regs.iter().map(|r| r.cols).max().unwrap_or(4);
    let sums = take(&mut at, rates.values().map(|r| r.runs).max().unwrap_or(1) * widest / 4);
    let energy = take(&mut at, rates[&1].rows);
    let mut end = at;

    let one = 1f32.to_bits();
    let mut b = Plan::default();
    let mut mel_place = planes[in_buf];
    if let (Some(fr), Some(df)) = (&p.front, &dev.front) {
        at = shared;
        mel_place = take(&mut at, stage[0].rows * N_MEL / 4);
        let (mut x, mut nf, mut ci) = (mel_place, N_MEL, 1usize);
        let front_act = if fr.act == Act::Swash { Act::Swash } else { Act::SwooshR };
        for (n, (_, _, co, st, sf, pad)) in fr.conv.iter().enumerate() {
            let (co, fo, i, o) = (*co, (nf + 2 * pad - 3) / sf + 1, &stage[n], &stage[n + 1]);
            let cells = o.rows * fo;
            let y = take(&mut at, cells * co / 4);
            let (keep, wide) = (at, (9 * ci).next_multiple_of(4));
            let patch = take(&mut at, cells * wide / 4);
            end = end.max(at);
            // the patches are done with once the product is
            at = keep;
            let place = [nf as u32, fo as u32, *st as u32, *sf as u32, *pad as u32];
            match ci {
                1 => b.each("patch1", cells * 3, &[&[x, patch, i.seg, o.seg, o.of][..], &place].concat()),
                _ if ci % 4 == 0 => b.each("patch", cells * 9 * ci / 4, &[&[x, patch, i.seg, o.seg, o.of, ci as u32 / 4][..], &place].concat()),
                _ => return Err("a front end of an unexpected width".into()),
            }
            b.product(y, patch, df.conv[n].0, cells, co, wide, 1.0);
            b.end(y, Some(df.conv[n].1), cells, co, front_act, 1.0);
            (x, nf, ci) = (y, fo, co);
        }
        let t = &stage[3];
        let (rows, wide, dim) = (t.rows * nf, p.mats[fr.pw1].rows, p.dim);
        let (y, sum) = (take(&mut at, rows * ci / 4), take(&mut at, t.rows * dim / 4));
        let up = take(&mut at, rows * wide / 4);
        end = end.max(at);
        debug_assert_eq!(nf, BINS);
        let c4 = (ci / 4) as u32;
        b.each("seven", rows * ci / 4, &[x, y, df.seven.0, df.seven.1, t.seg, t.of, c4, nf as u32]);
        let (m1, m2) = (dev.mats[fr.pw1], dev.mats[fr.pw2]);
        b.product(up, y, m1.0, rows, wide, ci, 1.0);
        b.end(up, m1.1, rows, wide, fr.act, 1.0);
        b.product(y, up, m2.0, rows, ci, wide, 1.0);
        b.each("add", rows * ci / 4, &[y, x, y, m2.1.unwrap_or(0), c4, m2.1.is_some() as u32, one, one]);
        b.product(sum, y, df.out.0, t.rows, dim, nf * ci, 1.0);
        b.end(sum, df.out.1, t.rows, dim, Act::None, 1.0);
        let d4 = (dim / 4) as u32;
        match (&df.norm, &fr.norm) {
            (Some(bias), Some((_, scale))) => b.rows("norm", t.rows, &[sum, sum, *bias, d4, 1, 0, scale.to_bits()]),
            _ => b.end(sum, None, t.rows, dim, Act::None, fr.scale),
        }
        let r1 = &rates[&1];
        b.each("input", r1.rows * dim / 4, &[planes[in_buf], sum, df.lang, lang_at, r1.seg, r1.of, t.seg, d4, !p.lang.is_empty() as u32]);
        b.feats = mels.iter().flat_map(|m| &m[..m.len() / N_MEL * N_MEL]).copied().collect();
    } else {
        b.feats = super::net::repeat_last(&mels.concat(), &frames, &frames.iter().map(|n| p.rows(*n, 1)).collect::<Vec<_>>(), p.dim);
    }

    // the stacks
    let at = |r: R| planes[p.regs[r].buf];
    let c4 = |r: R| (p.regs[r].cols / 4) as u32;
    let mut made = 1;
    for step in p.steps() {
        match step {
            Step::Act { x, act, pre } => b.end(at(x), None, rates[&p.regs[x].ds].rows, p.regs[x].cols, act, pre),
            Step::Lin { y, src, w, alpha, act, pre, add } => {
                let (n, m, (wb, bias)) = (rates[&p.regs[src].ds].rows, &p.mats[w], dev.mats[w]);
                b.product(at(y), at(src), wb, n, m.rows, m.cols, alpha);
                match add {
                    None => b.end(at(y), bias, n, m.rows, act, pre),
                    Some((dst, a, ka, kb)) => {
                        let words = [at(dst), at(a), at(y), bias.unwrap_or(0), (m.rows / 4) as u32, bias.is_some() as u32, ka.to_bits(), kb.to_bits()];
                        b.each("add", n * m.rows / 4, &words);
                    }
                }
            }
            Step::Op(op) => match *op {
                Op::Lin { .. } => unreachable!("products are steps of their own"),
                Op::Add { dst, a, ka, b: y, kb } => {
                    let n = rates[&p.regs[dst].ds].rows * p.regs[dst].cols / 4;
                    b.each("add", n, &[at(dst), at(a), at(y), 0, c4(dst), 0, ka.to_bits(), kb.to_bits()]);
                }
                Op::Mix { dst, a, b: y, s } => {
                    let (r, ry) = (p.regs[a], p.regs[y]);
                    let (t, ty) = (&rates[&r.ds], &rates[&ry.ds]);
                    b.each("mix", t.rows * r.cols / 4, &[at(dst), at(a), at(y), dev.vecs[s], t.seg, t.of, ty.seg, c4(a), (ry.ds / r.ds) as u32]);
                }
                Op::Attn { src, heads, qd, pd, scale, pos } => {
                    let (r, t) = (p.regs[src], &rates[&p.regs[src].ds]);
                    if qd % 4 != 0 || pd % 4 != 0 {
                        return Err("attention of an unexpected width".into());
                    }
                    let (hq, c) = ((heads * qd / 4) as u32, c4(src));
                    let words = [at(src), at(src) + hq, maps, 0, 0, qd as u32, c, 0, t.scores.0, t.seg, heads as u32, (qd / 4) as u32, scale.to_bits()];
                    b.step("tile1", &words, [t.scores.1, heads, 1]);
                    let reach = p.pos[pos].reach as u32;
                    b.rows("softmax", t.rows * heads, &[maps, at(src), c, 2 * hq, (pd / 4) as u32, dev.keys[pos], 2 * reach - 1, reach, heads as u32, t.seg, t.of]);
                    debug_assert_eq!(r.cols, heads * (2 * qd + pd));
                    made = heads;
                }
                Op::Apply { dst, src, heads } => {
                    let (r, t) = (p.regs[src], &rates[&p.regs[src].ds]);
                    let share = r.cols / heads;
                    if share % 4 != 0 {
                        return Err("attention values of an unexpected width".into());
                    }
                    let words = [maps, at(src), at(dst), 0, 0, 0, 0, c4(src), t.values.0, t.seg, made as u32, (share / 4) as u32, one];
                    b.step("tile2", &words, [t.values.1, heads, share.div_ceil(64)]);
                }
                Op::Gate { dst, a, a_at, add, g, g_at, f } => {
                    if a_at % 4 != 0 || g_at % 4 != 0 {
                        return Err("a gate at an unexpected place".into());
                    }
                    let kind = match f {
                        Gate::One => 0,
                        Gate::Sigmoid => 1,
                        Gate::Tanh => 2,
                    };
                    let n = rates[&p.regs[dst].ds].rows * p.regs[dst].cols / 4;
                    let words = [at(dst), at(a) + a_at as u32 / 4, add.map_or(0, at), at(g) + g_at as u32 / 4, c4(dst), c4(a), c4(g), add.is_some() as u32, kind];
                    b.each("gate", n, &words);
                }
                Op::CumMean { dst, src, w } => {
                    let (t, c) = (&rates[&p.regs[dst].ds], c4(dst));
                    let n = t.runs * c as usize;
                    b.each("run_sum", n, &[at(src), sums, t.run, c, c4(src)]);
                    b.each("run_scan", t.segs * c as usize, &[sums, t.first, c]);
                    b.each("run_mean", n, &[at(dst), at(src), sums, dev.vecs[w], t.run, c, c4(src)]);
                }
                Op::Conv { dst, src, taps, chunk } => {
                    let (t, (w, bias)) = (&rates[&p.regs[dst].ds], dev.taps[taps]);
                    let (w2, b2, e, k2, back2) = chunk.map_or((0, 0, 0, 0, 0), |(c, e)| (dev.taps[c].0, dev.taps[c].1, dev.vecs[e], p.taps[c].k as u32, p.taps[c].back as u32));
                    let words = [at(dst), at(src), w, bias, w2, b2, e, t.seg, t.of, c4(dst), c4(src), p.taps[taps].k as u32, p.taps[taps].back as u32, k2, back2];
                    b.each("conv", t.rows * p.regs[dst].cols / 4, &words);
                }
                Op::RowNorm { dst, src, bias, eps, scale } => {
                    let words = [at(dst), at(src), bias.map_or(0, |v| dev.vecs[v]), c4(dst), bias.is_some() as u32, eps.to_bits(), scale.to_bits()];
                    b.rows("norm", rates[&p.regs[dst].ds].rows, &words);
                }
                Op::LayerNorm { dst, src, w, b: bias } => {
                    b.rows("layer", rates[&p.regs[dst].ds].rows, &[at(dst), at(src), dev.vecs[w], dev.vecs[bias], c4(dst)]);
                }
                Op::CausalNorm { x, scale, offset, frames, rms } => {
                    let t = &rates[&p.regs[x].ds];
                    b.rows("energy", t.rows, &[at(x), energy, c4(x)]);
                    b.each("causal", t.segs, &[energy, t.seg, scale.to_bits(), offset.to_bits(), frames.to_bits(), rms.to_bits()]);
                    b.each("clamp", t.rows * p.regs[x].cols / 4, &[at(x), energy, c4(x)]);
                }
                Op::Blank { x, n } => {
                    if n % 4 != 0 {
                        return Err("padding of an unexpected width".into());
                    }
                    let t = &rates[&p.regs[x].ds];
                    if frames.iter().any(|f| f % p.round != 0) {
                        b.each("blank", t.rows * n / 4, &[at(x), t.seg, t.of, c4(x), (n / 4) as u32]);
                    }
                }
                Op::Down { dst, src, w } => {
                    let (r, u) = (p.regs[dst], &rates[&p.regs[src].ds]);
                    let t = &rates[&r.ds];
                    b.each("down", t.rows * r.cols / 4, &[at(dst), at(src), dev.vecs[w], t.seg, t.of, u.seg, c4(dst), (r.ds / p.regs[src].ds) as u32]);
                }
                Op::Cols { dst, dst_at, src, src_at, n, clear } => {
                    if dst_at % 4 != 0 || src_at % 4 != 0 || n % 4 != 0 {
                        return Err("columns at an unexpected place".into());
                    }
                    let words = [at(dst), at(src) + src_at as u32 / 4, c4(dst), dst_at as u32 / 4, c4(src), n as u32 / 4, clear as u32];
                    b.each("cols", rates[&p.regs[dst].ds].rows * p.regs[dst].cols / 4, &words);
                }
            },
        }
    }
    let r = p.regs[p.output];
    (b.table, b.arena, b.mel, b.out, b.frames) = (table, end, mel_place as usize, rates[&r.ds].rows * r.cols, frames);
    Ok(b)
}
