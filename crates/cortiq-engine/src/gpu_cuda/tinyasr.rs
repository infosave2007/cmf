//! The encoders of TinyASR on CUDA (`gpu::tinyasr_encode`): a batch of
//! segments from log-mel to the output rows with everything on the card, one
//! upload and one readback. [`Program`] is walked as it stands: the products
//! are cuBLAS GEMMs on the tensor cores (TF32 inside, plain f32 under
//! `CMF_CUDA_PREC=exact`) over all the segments at once, attention two
//! batched GEMMs a segment, the rest the kernels of `tinyasr.cu`. The packs
//! used last stay on the card as f32 planes.

use super::*;
use crate::tinyasr::net::{Act, BINS, Gate, N_MEL, Op, Program, R, Spans, Step};
use std::collections::BTreeMap;

const SRC: &str = include_str!("tinyasr.cu");
/// Rows of a running mean's stretch (`RUN` of the kernels).
const RUN: usize = 32;

#[derive(Clone, Copy)]
struct Funcs {
    end: cs::CUfunction,
    add: cs::CUfunction,
    mix: cs::CUfunction,
    softmax: cs::CUfunction,
    gate: cs::CUfunction,
    run_sum: cs::CUfunction,
    run_scan: cs::CUfunction,
    run_mean: cs::CUfunction,
    conv: cs::CUfunction,
    norm: cs::CUfunction,
    layer: cs::CUfunction,
    energy: cs::CUfunction,
    causal: cs::CUfunction,
    clamp: cs::CUfunction,
    blank: cs::CUfunction,
    down: cs::CUfunction,
    cols: cs::CUfunction,
    patch: cs::CUfunction,
    seven: cs::CUfunction,
    input: cs::CUfunction,
}

/// A pack on the card, its buffers in the order of the program's lists.
struct Dev {
    mats: Vec<(Buf, Option<Buf>)>,
    vecs: Vec<Buf>,
    keys: Vec<Buf>,
    /// taps and bias
    taps: Vec<(Buf, Buf)>,
    front: Option<DevFront>,
}

struct DevFront {
    conv: Vec<(Buf, Buf)>,
    seven: (Buf, Buf),
    /// the front end's projection over `[bin][channel]`
    out: Buf,
    out_b: Option<Buf>,
    norm: Option<Buf>,
    lang: Buf,
}

struct State {
    f: Option<Funcs>,
    /// by [`Program::key`], the last used at the end
    packs: Vec<(u64, Dev)>,
    /// working buffers; they only grow
    work: BTreeMap<String, Buf>,
}

// SAFETY: the functions and allocations are used under the context's state lock.
unsafe impl Send for State {}

static STATE: Mutex<State> = Mutex::new(State { f: None, packs: Vec::new(), work: BTreeMap::new() });

fn funcs(c: &Ctx, s: &mut State) -> Res<Funcs> {
    if let Some(f) = s.f {
        return Ok(f);
    }
    let m = compile(SRC, Vec::new(), c.arch)?;
    let f = Funcs {
        end: func(m, "ta_end")?,
        add: func(m, "ta_add")?,
        mix: func(m, "ta_mix")?,
        softmax: func(m, "ta_softmax")?,
        gate: func(m, "ta_gate")?,
        run_sum: func(m, "ta_run_sum")?,
        run_scan: func(m, "ta_run_scan")?,
        run_mean: func(m, "ta_run_mean")?,
        conv: func(m, "ta_conv")?,
        norm: func(m, "ta_norm")?,
        layer: func(m, "ta_layer")?,
        energy: func(m, "ta_energy")?,
        causal: func(m, "ta_causal")?,
        clamp: func(m, "ta_clamp")?,
        blank: func(m, "ta_blank")?,
        down: func(m, "ta_down")?,
        cols: func(m, "ta_cols")?,
        patch: func(m, "ta_patch")?,
        seven: func(m, "ta_seven")?,
        input: func(m, "ta_input")?,
    };
    s.f = Some(f);
    Ok(f)
}

fn bias(b: &[f32]) -> Res<Option<Buf>> {
    if b.is_empty() { Ok(None) } else { Buf::from_slice(b).map(Some) }
}

fn upload(p: &Program) -> Res<Dev> {
    let slices = |v: &[Vec<f32>]| v.iter().map(|v| Buf::from_slice(v)).collect::<Res<Vec<_>>>();
    let out = p.front.as_ref().map(|f| f.out);
    let mut mats = Vec::with_capacity(p.mats.len());
    for (i, m) in p.mats.iter().enumerate() {
        // the front end's projection has an order of its own
        mats.push(if Some(i) == out { (Buf::new(64)?, None) } else { (Buf::from_slice(&p.dense(i))?, bias(&m.bias)?) });
    }
    Ok(Dev {
        mats,
        vecs: slices(&p.vecs)?,
        keys: p.pos.iter().map(|k| Buf::from_slice(&k.keys)).collect::<Res<Vec<_>>>()?,
        taps: p.taps.iter().map(|t| Ok((Buf::from_slice(&t.w)?, Buf::from_slice(&t.bias)?))).collect::<Res<Vec<_>>>()?,
        front: match &p.front {
            Some(f) => Some(front(p, f)?),
            None => None,
        },
    })
}

fn front(p: &Program, f: &crate::tinyasr::net::Front) -> Res<DevFront> {
    Ok(DevFront {
        conv: f.conv.iter().map(|c| Ok((Buf::from_slice(&c.0)?, Buf::from_slice(&c.1)?))).collect::<Res<Vec<_>>>()?,
        seven: (Buf::from_slice(&f.dw.0)?, Buf::from_slice(&f.dw.1)?),
        out: Buf::from_slice(&p.front_projection())?,
        out_b: bias(&p.mats[f.out].bias)?,
        norm: match &f.norm {
            Some((b, _)) => Some(Buf::from_slice(b)?),
            None => None,
        },
        lang: Buf::from_slice(if p.lang.is_empty() { &[0.0] } else { &p.lang })?,
    })
}

/// The working buffer `name` of at least `bytes`.
fn work(c: &Ctx, bufs: &mut BTreeMap<String, Buf>, name: &str, bytes: usize) -> Res<u64> {
    if let Some(b) = bufs.get(name) {
        if b.bytes >= bytes {
            return Ok(b.ptr);
        }
        // queued work may still read the old one
        c.sync()?;
        bufs.remove(name);
    }
    let b = Buf::new(bytes.next_multiple_of(1 << 20))?;
    let p = b.ptr;
    bufs.insert(name.to_string(), b);
    Ok(p)
}

/// The spans of one rate on the card.
#[derive(Clone, Default)]
struct Rate {
    segs: Vec<[i32; 4]>,
    rows: usize,
    maps: usize,
    seg: u64,
    of: u64,
    /// stretches of a running mean: their number, the table, each segment's first
    runs: usize,
    run: u64,
    first: u64,
}

fn act_code(a: Act) -> i32 {
    match a {
        Act::None => 0,
        Act::Silu => 1,
        Act::SwooshL => 2,
        Act::SwooshR => 3,
        Act::Swash => 4,
        Act::Gelu => 5,
    }
}

fn blocks(total: usize) -> (u32, u32) {
    (total.div_ceil(256).max(1) as u32, 1)
}

fn lines(rows: usize) -> (u32, u32) {
    (rows.clamp(1, 65_535) as u32, rows.div_ceil(65_535).max(1) as u32)
}

/// Output rows of the segments `mels` (log-mel, `[frames, 80]` each) in the
/// languages `langs`, back to back; `None` = declined (said once).
pub(crate) fn tinyasr_encode(p: &Program, mels: &[&[f32]], langs: &[usize]) -> Option<Vec<f32>> {
    let c = ctx()?;
    c.current().ok()?;
    let _st = c.st.lock().unwrap();
    let mut s = STATE.lock().unwrap();
    // `CMF_TINYASR_KT=1`: the card's time by kernel and by product
    let timed = std::env::var("CMF_TINYASR_KT").as_deref() == Ok("1");
    if timed {
        kt_start();
    }
    let ran = unsafe { run(c, &mut s, p, mels, langs) };
    if timed {
        kt_stop_as("tinyasr encoder");
    }
    match ran {
        Ok(out) => Some(out),
        Err(e) => {
            let _ = c.sync();
            decline("tinyasr encode", &e);
            None
        }
    }
}

unsafe fn run(c: &Ctx, s: &mut State, p: &Program, mels: &[&[f32]], langs: &[usize]) -> Res<Vec<f32>> {
    let f = funcs(c, s)?;
    match s.packs.iter().position(|(k, _)| *k == p.key) {
        Some(i) => {
            let d = s.packs.remove(i);
            s.packs.push(d);
        }
        None => {
            while s.packs.len() >= 4 {
                c.sync()?;
                s.packs.remove(0);
            }
            s.packs.push((p.key, upload(p)?));
        }
    }
    let State { packs, work: bufs, .. } = s;
    let dev = &packs.last().expect("added above").1;
    let mode = if prec().1 == Gemm::F32 { Gemm::F32 } else { Gemm::Tf32 };
    let full = |rows: usize| if rows < 32 { Gemm::F32 } else { mode };
    let four = |b: &Option<Buf>, or: u64| b.as_ref().map_or(or, |b| b.ptr);

    // where every segment lies at every rate: the front end's four, then the planes'
    let same = |n: Vec<usize>| Spans::new(n.into_iter().map(|n| (n, n)));
    let (mut mel, mut frames, mut stages) = (Vec::new(), mels.iter().map(|m| m.len() / p.dim).collect::<Vec<usize>>(), Vec::new());
    if p.front.is_some() {
        mel = mels.iter().map(|m| m.len() / N_MEL).collect();
        if mel.iter().any(|t| *t < 9) {
            return Err("a segment shorter than the front end".into());
        }
        frames = mel.iter().map(|t| crate::tinyasr::net::front_frames(*t)).collect();
        stages = vec![same(mel.clone()), same(mel.iter().map(|t| t - 2).collect()), same(mel.iter().map(|t| (t - 5) / 2 + 1).collect()), same(frames.clone())];
    }
    let mut table: Vec<i32> = Vec::new();
    let put = |table: &mut Vec<i32>, v: &mut dyn Iterator<Item = i32>| {
        table.resize(table.len().next_multiple_of(4), 0);
        let at = table.len();
        table.extend(v);
        at as u64 * 4
    };
    let place = |s: &Spans, table: &mut Vec<i32>, runs: bool| {
        let mut r = Rate { segs: s.segs.clone(), rows: s.of.len(), maps: s.maps, ..Default::default() };
        r.seg = put(table, &mut s.segs.iter().flatten().copied());
        r.of = put(table, &mut s.of.iter().copied());
        if runs {
            let (mut run, mut first) = (Vec::new(), vec![0]);
            for g in &s.segs {
                for t in (0..g[1]).step_by(RUN) {
                    run.extend([g[0] + t, (g[1] - t).min(RUN as i32), t, 0]);
                }
                first.push(run.len() as i32 / 4);
            }
            r.runs = run.len() / 4;
            r.run = put(table, &mut run.into_iter());
            r.first = put(table, &mut first.into_iter());
        }
        r
    };
    let mut stage: Vec<Rate> = stages.iter().map(|s| place(s, &mut table, false)).collect();
    let mut rates: BTreeMap<usize, Rate> = BTreeMap::new();
    for r in &p.regs {
        rates.entry(r.ds).or_insert_with(|| place(&p.spans(&frames, r.ds), &mut table, true));
    }
    let lang_at = put(&mut table, &mut langs.iter().map(|l| *l as i32));
    let tb = work(c, bufs, "table", table.len() * 4)?;
    unsafe { cu::memcpy_htod_async(tb, table.as_slice(), c.stream).map_err(derr)? };
    for r in stage.iter_mut().chain(rates.values_mut()) {
        for a in [&mut r.seg, &mut r.of, &mut r.run, &mut r.first] {
            *a += tb;
        }
    }
    // planes
    let mut planes = Vec::with_capacity(p.bufs);
    for b in 0..p.bufs {
        let size = p.regs.iter().filter(|r| r.buf == b).map(|r| rates[&r.ds].rows * r.cols).max().unwrap_or(0);
        planes.push(work(c, bufs, &format!("plane{b}"), size * 4)?);
    }
    let heads = p.ops.iter().map(|o| if let Op::Attn { src, heads, .. } = o { rates[&p.regs[*src].ds].maps * heads } else { 0 }).max().unwrap_or(0);
    let maps = work(c, bufs, "maps", heads * 4)?;
    let widest = p.regs.iter().map(|r| r.cols).max().unwrap_or(1);
    let runs = rates.values().map(|r| r.runs).max().unwrap_or(1);
    let sums = work(c, bufs, "sums", runs * widest * 4)?;
    let energy = work(c, bufs, "energy", rates[&1].rows * 4)?;

    let end = |y: u64, b: &Option<Buf>, total: usize, cols: usize, act: Act, pre: f32| -> Res<()> {
        if b.is_none() && act == Act::None && pre == 1.0 {
            return Ok(());
        }
        let (tot, c_i, has, bp, a) = (total as u64, cols as i32, b.is_some() as i32, four(b, y), act_code(act));
        unsafe { c.launch(f.end, blocks(total), 256, 0, kargs!(y, bp, tot, c_i, has, a, pre)) }
    };
    let first = planes[p.regs[p.input].buf];
    if let (Some(fr), Some(df)) = (&p.front, &dev.front) {
        let mut x = work(c, bufs, "mel", stage[0].rows * N_MEL * 4)?;
        let flat: Vec<f32> = mels.iter().zip(&mel).flat_map(|(m, t)| &m[..t * N_MEL]).copied().collect();
        unsafe { cu::memcpy_htod_async(x, flat.as_slice(), c.stream).map_err(derr)? };
        let (mut nf, mut ci) = (N_MEL, 1usize);
        let front_act = if fr.act == Act::Swash { Act::Swash } else { Act::SwooshR };
        for (n, (_, b, co, st, sf, pad)) in fr.conv.iter().enumerate() {
            let (co, fo, rows) = (*co, (nf + 2 * pad - 3) / sf + 1, stage[n + 1].rows);
            let patch = work(c, bufs, "patch", rows * fo * 9 * ci * 4)?;
            let y = work(c, bufs, &format!("front{n}"), rows * fo * co * 4)?;
            let (i, o) = (&stage[n], &stage[n + 1]);
            let (tot, c_i, nf_i, fo_i, st_i, sf_i, pad_i) = ((rows * fo * 9 * ci) as u64, ci as i32, nf as i32, fo as i32, *st as i32, *sf as i32, *pad as i32);
            let (tot2, co_i, has, a, one, bp) = ((rows * fo * co) as u64, co as i32, !b.is_empty() as i32, act_code(front_act), 1f32, df.conv[n].1.ptr);
            unsafe {
                c.launch(f.patch, blocks(tot as usize), 256, 0, kargs!(x, patch, i.seg, o.seg, o.of, tot, c_i, nf_i, fo_i, st_i, sf_i, pad_i))?;
                c.gemm(true, false, co, rows * fo, 9 * ci, 1.0, df.conv[n].0.ptr, 9 * ci, patch, 9 * ci, 0.0, y, co, mode)?;
                c.launch(f.end, blocks(tot2 as usize), 256, 0, kargs!(y, bp, tot2, co_i, has, a, one))?;
            }
            (x, nf, ci) = (y, fo, co);
        }
        let t = &stage[3];
        let rows = t.rows * nf;
        let wide = p.mats[fr.pw1].rows;
        let (y, up, sum) = (work(c, bufs, "front_y", rows * ci * 4)?, work(c, bufs, "front_up", rows * wide * 4)?, work(c, bufs, "front_sum", t.rows * p.dim * 4)?);
        debug_assert_eq!(nf, BINS);
        let (tot, c_i, nf_i) = ((rows * ci) as u64, ci as i32, nf as i32);
        let r1 = &rates[&1];
        let (tot_in, d_i, has_lang, langs_p) = ((r1.rows * p.dim) as u64, p.dim as i32, !p.lang.is_empty() as i32, tb + lang_at);
        unsafe {
            c.launch(f.seven, blocks(rows * ci), 256, 0, kargs!(x, y, df.seven.0.ptr, df.seven.1.ptr, t.seg, t.of, tot, c_i, nf_i))?;
            let (m1, m2) = (&dev.mats[fr.pw1], &dev.mats[fr.pw2]);
            c.gemm(true, false, wide, rows, ci, 1.0, m1.0.ptr, ci, y, ci, 0.0, up, wide, mode)?;
            end(up, &m1.1, rows * wide, wide, fr.act, 1.0)?;
            c.gemm(true, false, ci, rows, wide, 1.0, m2.0.ptr, wide, up, wide, 0.0, y, ci, mode)?;
            let (has, bp, one) = (m2.1.is_some() as i32, four(&m2.1, y), 1f32);
            c.launch(f.add, blocks(rows * ci), 256, 0, kargs!(y, x, y, bp, tot, c_i, has, one, one))?;
            c.gemm(true, false, p.dim, t.rows, nf * ci, 1.0, df.out.ptr, nf * ci, y, nf * ci, 0.0, sum, p.dim, full(t.rows))?;
            end(sum, &df.out_b, t.rows * p.dim, p.dim, Act::None, 1.0)?;
            let (n_i, zero) = (t.rows as i32, 0f32);
            match (&df.norm, &fr.norm) {
                (Some(b), Some((_, scale))) => {
                    let has = 1i32;
                    c.launch(f.norm, lines(t.rows), 256, 0, kargs!(sum, sum, b.ptr, n_i, d_i, has, zero, *scale))?;
                }
                _ if fr.scale != 1.0 => {
                    let (tot, none) = ((t.rows * p.dim) as u64, 0i32);
                    c.launch(f.add, blocks(tot as usize), 256, 0, kargs!(sum, sum, sum, sum, tot, d_i, none, fr.scale, zero))?;
                }
                _ => {}
            }
            c.launch(f.input, blocks(tot_in as usize), 256, 0, kargs!(first, sum, df.lang.ptr, langs_p, r1.seg, r1.of, t.seg, tot_in, d_i, has_lang))?;
        }
    } else {
        // the rows come ready
        let flat = crate::tinyasr::net::repeat_last(&mels.concat(), &frames, &frames.iter().map(|n| p.rows(*n, 1)).collect::<Vec<_>>(), p.dim);
        unsafe { cu::memcpy_htod_async(first, flat.as_slice(), c.stream).map_err(derr)? };
    }

    // the stacks
    let at = |r: R| planes[p.regs[r].buf];
    let mut made = 1;
    for step in p.steps() {
        match step {
            Step::Act { x, act, pre } => {
                let (r, x) = (p.regs[x], at(x));
                end(x, &None, rates[&r.ds].rows * r.cols, r.cols, act, pre)?;
            }
            Step::Lin { y, src, w, alpha, act, pre, add } => {
                let (n, m) = (rates[&p.regs[src].ds].rows, &p.mats[w]);
                let (wb, b) = &dev.mats[w];
                let out = at(y);
                unsafe { c.gemm(true, false, m.rows, n, m.cols, alpha, wb.ptr, m.cols, at(src), m.cols, 0.0, out, m.rows, full(n))? };
                match add {
                    None => end(out, b, n * m.rows, m.rows, act, pre)?,
                    Some((dst, a, ka, kb)) => {
                        let (tot, c_i, has, bp, d, a) = ((n * m.rows) as u64, m.rows as i32, b.is_some() as i32, four(b, out), at(dst), at(a));
                        unsafe { c.launch(f.add, blocks(n * m.rows), 256, 0, kargs!(d, a, out, bp, tot, c_i, has, ka, kb))? };
                    }
                }
            }
            Step::Op(op) => unsafe {
                match *op {
                    Op::Lin { .. } => unreachable!("products are steps of their own"),
                    Op::Add { dst, a, ka, b, kb } => {
                        let r = p.regs[dst];
                        let (tot, c_i, none) = ((rates[&r.ds].rows * r.cols) as u64, r.cols as i32, 0i32);
                        c.launch(f.add, blocks(tot as usize), 256, 0, kargs!(at(dst), at(a), at(b), at(b), tot, c_i, none, ka, kb))?;
                    }
                    Op::Mix { dst, a, b, s } => {
                        let (r, rb) = (p.regs[a], p.regs[b]);
                        let (t, tb) = (&rates[&r.ds], &rates[&rb.ds]);
                        let (tot, c_i, slow) = ((t.rows * r.cols) as u64, r.cols as i32, (rb.ds / r.ds) as i32);
                        c.launch(f.mix, blocks(tot as usize), 256, 0, kargs!(at(dst), at(a), at(b), dev.vecs[s].ptr, t.seg, t.of, tb.seg, tot, c_i, slow))?;
                    }
                    Op::Attn { src, heads, qd, pd, scale, pos } => {
                        let r = p.regs[src];
                        let t = &rates[&r.ds];
                        let q = at(src);
                        for g in &t.segs {
                            let n = g[1] as usize;
                            let (x, m) = (q + (g[0] as usize * r.cols * 4) as u64, maps + (g[3] as usize * heads * 4) as u64);
                            c.gemm_batched(true, n, n, qd, scale, x + (heads * qd * 4) as u64, r.cols, qd, x, r.cols, qd, m, n, n * n, heads, full(n))?;
                        }
                        let (rows, h_i, c_i, p_at, pd_i, reach) = (t.rows as i32, heads as i32, r.cols as i32, (2 * heads * qd) as i32, pd as i32, p.pos[pos].reach as i32);
                        c.launch(f.softmax, lines(t.rows * heads), 256, 0, kargs!(maps, q, dev.keys[pos].ptr, t.seg, t.of, rows, h_i, c_i, p_at, pd_i, reach))?;
                        made = heads;
                    }
                    Op::Apply { dst, src, heads } => {
                        let r = p.regs[src];
                        let share = r.cols / heads;
                        for g in &rates[&r.ds].segs {
                            let n = g[1] as usize;
                            let (at_row, m) = ((g[0] as usize * r.cols * 4) as u64, maps + (g[3] as usize * made * 4) as u64);
                            c.gemm_batched(false, share, n, n, 1.0, at(src) + at_row, r.cols, share, m, n, n * n, at(dst) + at_row, r.cols, share, heads, full(n))?;
                        }
                    }
                    Op::Gate { dst, a, a_at, add, g, g_at, f: kind } => {
                        let r = p.regs[dst];
                        let (tot, c_i, ac, gc) = ((rates[&r.ds].rows * r.cols) as u64, r.cols as i32, p.regs[a].cols as i32, p.regs[g].cols as i32);
                        let (a_i, g_i, has, s) = (a_at as i32, g_at as i32, add.is_some() as i32, add.map_or(at(a), at));
                        let k = match kind {
                            Gate::One => 0i32,
                            Gate::Sigmoid => 1,
                            Gate::Tanh => 2,
                        };
                        c.launch(f.gate, blocks(tot as usize), 256, 0, kargs!(at(dst), at(a), s, at(g), tot, c_i, ac, a_i, gc, g_i, has, k))?;
                    }
                    Op::CumMean { dst, src, w } => {
                        let r = p.regs[dst];
                        let t = &rates[&r.ds];
                        let (tot, c_i, sc) = ((t.runs * r.cols) as u64, r.cols as i32, p.regs[src].cols as i32);
                        let segs = (t.segs.len() * r.cols) as u64;
                        c.launch(f.run_sum, blocks(tot as usize), 256, 0, kargs!(at(src), sums, t.run, tot, c_i, sc))?;
                        c.launch(f.run_scan, blocks(segs as usize), 256, 0, kargs!(sums, t.first, segs, c_i))?;
                        c.launch(f.run_mean, blocks(tot as usize), 256, 0, kargs!(at(dst), at(src), sums, dev.vecs[w].ptr, t.run, tot, c_i, sc))?;
                    }
                    Op::Conv { dst, src, taps, chunk } => {
                        let r = p.regs[dst];
                        let t = &rates[&r.ds];
                        let (tot, c_i, sc, k, back) = ((t.rows * r.cols) as u64, r.cols as i32, p.regs[src].cols as i32, p.taps[taps].k as i32, p.taps[taps].back as i32);
                        let (w, b) = (&dev.taps[taps].0, &dev.taps[taps].1);
                        let (w2, b2, e, k2, back2) = match chunk {
                            Some((c, e)) => (dev.taps[c].0.ptr, dev.taps[c].1.ptr, dev.vecs[e].ptr, p.taps[c].k as i32, p.taps[c].back as i32),
                            None => (w.ptr, b.ptr, w.ptr, 0, 0),
                        };
                        c.launch(f.conv, blocks(tot as usize), 256, 0, kargs!(at(dst), at(src), w.ptr, b.ptr, w2, b2, e, t.seg, t.of, tot, c_i, sc, k, back, k2, back2))?;
                    }
                    Op::RowNorm { dst, src, bias, eps, scale } => {
                        let r = p.regs[dst];
                        let rows = rates[&r.ds].rows;
                        let (n_i, c_i, has, b) = (rows as i32, r.cols as i32, bias.is_some() as i32, bias.map_or(at(src), |b| dev.vecs[b].ptr));
                        c.launch(f.norm, lines(rows), 256, 0, kargs!(at(dst), at(src), b, n_i, c_i, has, eps, scale))?;
                    }
                    Op::LayerNorm { dst, src, w, b } => {
                        let r = p.regs[dst];
                        let rows = rates[&r.ds].rows;
                        let (n_i, c_i) = (rows as i32, r.cols as i32);
                        c.launch(f.layer, lines(rows), 256, 0, kargs!(at(dst), at(src), dev.vecs[w].ptr, dev.vecs[b].ptr, n_i, c_i))?;
                    }
                    Op::CausalNorm { x, scale, offset, frames, rms } => {
                        let r = p.regs[x];
                        let t = &rates[&r.ds];
                        let (n_i, c_i, segs, tot) = (t.rows as i32, r.cols as i32, t.segs.len() as i32, (t.rows * r.cols) as u64);
                        c.launch(f.energy, lines(t.rows), 256, 0, kargs!(at(x), energy, n_i, c_i))?;
                        c.launch(f.causal, blocks(t.segs.len()), 256, 0, kargs!(energy, t.seg, segs, scale, offset, frames, rms))?;
                        c.launch(f.clamp, blocks(tot as usize), 256, 0, kargs!(at(x), energy, tot, c_i))?;
                    }
                    Op::Blank { x, n } => {
                        let r = p.regs[x];
                        let t = &rates[&r.ds];
                        if t.segs.iter().any(|g| g[1] != g[2]) {
                            let (tot, c_i, n_i) = ((t.rows * n) as u64, r.cols as i32, n as i32);
                            c.launch(f.blank, blocks(tot as usize), 256, 0, kargs!(at(x), t.seg, t.of, tot, c_i, n_i))?;
                        }
                    }
                    Op::Down { dst, src, w } => {
                        let r = p.regs[dst];
                        let (t, u) = (&rates[&r.ds], &rates[&p.regs[src].ds]);
                        let (tot, c_i, by) = ((t.rows * r.cols) as u64, r.cols as i32, (r.ds / p.regs[src].ds) as i32);
                        c.launch(f.down, blocks(tot as usize), 256, 0, kargs!(at(dst), at(src), dev.vecs[w].ptr, t.seg, t.of, u.seg, tot, c_i, by))?;
                    }
                    Op::Cols { dst, dst_at, src, src_at, n, clear } => {
                        let r = p.regs[dst];
                        let (tot, dc, da, sc, sa, n_i, cl) = ((rates[&r.ds].rows * r.cols) as u64, r.cols as i32, dst_at as i32, p.regs[src].cols as i32, src_at as i32, n as i32, clear as i32);
                        c.launch(f.cols, blocks(tot as usize), 256, 0, kargs!(at(dst), at(src), tot, dc, da, sc, sa, n_i, cl))?;
                    }
                }
            },
        }
    }
    let r = p.regs[p.output];
    let mut out = vec![0f32; rates[&r.ds].rows * r.cols];
    unsafe { cu::memcpy_dtoh_async(&mut out, at(p.output), c.stream).map_err(derr)? };
    c.sync()?;
    if !out.iter().all(|v| v.is_finite()) {
        return Err("the encoder came back with a value that is not finite".into());
    }
    let padded: Vec<usize> = frames.iter().map(|n| p.rows(*n, 1)).collect();
    Ok(crate::tinyasr::net::cut_rows(&out, &frames, &padded, r))
}
