//! NVIDIA Nemotron Labs Dory 2.0 on CUDA (`dory2` has the semantics), beside the hybrid arm whose kernels it
//! borrows and Dory 1.0's arm whose attention it shares (`dory_kv`).
//!
//! Every quantized matrix (q4tp or q8_2f) goes through the arm's tensor-core matvec, up to 16 rows a call; a
//! prompt's rows before its last ones go BIG at a time by GEMMs over weights expanded to f16. The stages between
//! are `dory2.cu`. What depends on the pass is a table: a conditioned layer's γ is folded into its norm's gain,
//! the adapter's gate and its sum into the ends of its two matvecs. A layer's residual goes in with the next
//! layer's norm, so a layer costs five launches (MLP) to eight (attention).
//!
//! The card holds the weights and the working buffers once ([`Card`]); a conversation ([`Seq`]) is its keys and
//! values, its recurrent states and a copy of those at the mark, the position a chat's next turn may return to. The
//! matvec reads four rows for the price of one, so the answers of several conversations are decoded in common
//! passes (`passes`), and those passes go on between the layers of somebody else's prompt.
//!
//! A pass takes parts: consecutive rows of one conversation each. Rows that may be taken back (drafts) leave the
//! recurrent state after every one of them in a slot of its own, and the next call says how many stay.

use super::dory_kv::{AttFx, AttLayer, AttWork, CHUNK, FarCopy, Kv, RowCall};
use super::*;
use crate::dory::{KvMode, QT_STRIDE, Want};
use crate::dory2::{Dory2, Mixer};
use crate::passes::{Passes, Step, Talk, Talks};
use crate::qtensor::QTensor;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::time::Instant;

const SRC: &str = concat!(include_str!("../dory.cu"), "\n", include_str!("../dory2.cu"));

/// `HyJob::kind` bits of `put_as` in `hyb.cu`: how a matvec writes the next launch's planes.
const RELU2: i32 = 6 | 0x8000;
const TIMES: i32 = 6 | 0x20000;
const PLUS: i32 = 6 | 0x40000;
/// `RNG` of `dory2.cu`: rows a state keeps before the taps.
const RING: usize = 12;
/// Rows of a prompt chunk: its GEMMs share one expansion of the weights to f16. RTX 3060, 512 rows of a prompt: 326 ms in
/// a chunk of their own, 275 in one of 1024 (150 MB more on the card).
const BIG: usize = 1024;
/// Loop counts a file has tables for.
const LOOPS: usize = 16;

struct Fx {
    norm: cs::CUfunction,
    enter: cs::CUfunction,
    leave: cs::CUfunction,
    ab: cs::CUfunction,
    ab_act: cs::CUfunction,
    gdp: cs::CUfunction,
    taps: cs::CUfunction,
    taps_keep: cs::CUfunction,
    scan: cs::CUfunction,
    gdp_out: cs::CUfunction,
    half: cs::CUfunction,
    qk: cs::CUfunction,
    rqk: cs::CUfunction,
    attn: cs::CUfunction,
    finish: cs::CUfunction,
}

/// `struct D2Part` of `dory2.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PartRec {
    first: i32,
    count: i32,
    pos: i32,
    cur: i32,
    slots: i32,
    snap: i32,
    pad: [i32; 2],
}

/// `struct D2Row` of `dory2.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RowRec {
    k: u64,
    v: u64,
    qtr: u64,
    at: i32,
    pos: i32,
    first: i32,
    count: i32,
    exact: i32,
    pad: i32,
}

struct GdpD {
    qkvz: MmaSet,
    out: MmaSet,
    /// q, k, v, z, out for the prompt's GEMMs.
    mats: [Arc<DevMat>; 5],
    /// `a` then the steps' `b`, `[hv (1 + m)][hidden]`: bf16 as in the file, f16 for the GEMM.
    ab: Buf,
    abh: Buf,
    fac: Buf,
    dt: Buf,
    conv: Buf,
    norm: Buf,
    ord: usize,
}

struct AttnD {
    qkv: MmaSet,
    o: MmaSet,
    mats: [Arc<DevMat>; 4],
    at: AttLayer,
}

struct MlpD {
    up: MmaSet,
    down: MmaSet,
    mats: [Arc<DevMat>; 2],
}

enum MixD {
    Gdp(Box<GdpD>),
    Attn(Box<AttnD>),
    Mlp(Box<MlpD>),
}

struct LayerD {
    norm: Buf,
    /// The adapter of a conditioned layer: down, up.
    adapter: Option<[Arc<DevMat>; 2]>,
    mix: MixD,
}

/// A conditioned layer in one pass: `w (1 + γ)`, `β`, `1 + gate`, the adapter's gate and its two matvecs.
struct CondD {
    a: Buf,
    b: Buf,
    g: Buf,
    ag: Buf,
    down: MmaSet,
    up: MmaSet,
}

/// The loop's seam before and after one pass: `w (1 + γ)`, `β`, the input's mix, the exit gate.
struct SeamD {
    a: Buf,
    b: Buf,
    mix: Buf,
    exit: Buf,
}

/// Everything that depends on the loop count: the conditioned layers by (layer, pass), the seams.
struct LoopD {
    cond: HashMap<(usize, usize), CondD>,
    seam: Vec<SeamD>,
}


/// The model on the card, and the buffers of a call of up to CHUNK rows.
struct Com {
    fx: Fx,
    afx: AttFx,
    hfx: Arc<HFuncs>,
    layers: Vec<LayerD>,
    att: Vec<AttLayer>,
    loops: RefCell<HashMap<usize, Arc<LoopD>>>,
    proj: MmaSet,
    proj_m: Arc<DevMat>,
    bias: Buf,
    alpha: Buf,
    norm: Buf,
    head: MmaSet,
    h: Buf,
    input: Buf,
    state: Buf,
    /// The normed rows before the adapter.
    c: Buf,
    o: Buf,
    be: Buf,
    p: [Buf; 2],
    rp: [Buf; 2],
    zp: [Buf; 2],
    mp: [Buf; 2],
    yq: Buf,
    yk: Buf,
    yv: Buf,
    yz: Buf,
    ab: Buf,
    logits: Buf,
    /// The call's records: its parts; `[GDP layer * loops + pass][part]` states; `[attention layer * loops + pass][row]`.
    tab: Buf,
    work: RefCell<AttWork>,
    graphs: RefCell<HashMap<(usize, u8, usize, usize), GraphRec>>,
}

/// The prompt path's buffers: a chunk's rows, the f16 operands of its GEMMs, the expanded weight.
struct Big {
    h: Buf,
    input: Buf,
    state: Buf,
    c: Buf,
    o: Buf,
    be: Buf,
    yq: Buf,
    yk: Buf,
    yv: Buf,
    yz: Buf,
    ab: Buf,
    xh: Buf,
    r: Buf,
    rh: Buf,
    zh: Buf,
    yu: Buf,
    mh: Buf,
    mix: Buf,
    y: Buf,
    wd: Buf,
    work: AttWork,
}

struct Dev {
    com: Com,
    big: Option<Big>,
}
unsafe impl Send for Dev {}

/// What a conversation goes back to when its next turn leaves out what it had thought: a position, the recurrent
/// states there and a sealed one's far fields.
struct Mark {
    pos: usize,
    rec: Vec<Vec<Buf>>,
    far: Vec<FarCopy>,
}

/// One conversation on the card.
struct Seq {
    kv: Kv,
    /// `[GDP ordinal][pass]`: `slots` states, then the ring before the taps.
    rec: Vec<Vec<Buf>>,
    slots: usize,
    /// The slot that holds the state at `pos`.
    cur: usize,
    pos: usize,
    /// Rows past `pos` the last call read as drafts: how many stay is for the next one to say.
    ahead: usize,
    /// The states at a position a later turn may go back to, one slot each.
    mark: Option<Mark>,
}
unsafe impl Send for Seq {}

/// A value that came from bf16 as its bits.
fn bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

fn mat(c: &Ctx, st: &mut State, t: &QTensor) -> Res<Arc<DevMat>> {
    let (model, idx) = t.mapped().ok_or("a Dory 2.0 matrix that is not in the file")?;
    let gw = GraphW { idx, kind: 6, row_scale: &[], data: &[], prism: crate::gpu::GraphPrismOp::None, affine: false };
    hmat(c, st, model, &gw, t.rows(), t.cols())
}

/// Can the card run this file? Decided before anything moves.
fn admits(m: &Dory2) -> bool {
    use cortiq_core::TensorDtype as T;
    let (c, g) = (&m.cfg, &m.g);
    if c.nh % c.nk != 0 || c.hd % 32 != 0 || c.hidden % 256 != 0 || c.hidden > 6 * 1024 || c.ffn % 32 != 0 || m.rank % 32 != 0 {
        return false;
    }
    if g.sv != 32 || g.sk != 64 || g.hv / g.hk > 16 || (g.hv / g.hk) % 4 != 0 || g.kc > 8 || g.m > 3 || g.m * g.hv * g.sv % 64 != 0 {
        return false;
    }
    let q = |t: &QTensor| t.mapped().is_some_and(|(f, i)| matches!(f.tensors[i].dtype, T::Q4TiledP | T::Q8_2f | T::Q8Row));
    q(&m.head)
        && q(&m.seam.proj)
        && m.layers.iter().all(|l| {
            l.cond.as_ref().is_none_or(|c| q(&c.down) && q(&c.up))
                && match &l.mixer {
                    Mixer::Gdp(w) => q(&w.q) && q(&w.k) && q(&w.v) && q(&w.z) && q(&w.out),
                    Mixer::Attn(w) => q(&w.q) && q(&w.k) && q(&w.v) && q(&w.o),
                    Mixer::Mlp { up, down } => q(up) && q(down),
                }
        })
}


fn build(c: &Ctx, st: &mut State, m: &Dory2) -> Res<Dev> {
    let (cf, g) = (&m.cfg, &m.g);
    let t0 = Instant::now();
    let (hidden, ffn, nh, nk, hd, vocab) = (cf.hidden, cf.ffn, cf.nh, cf.nk, cf.hd, cf.vocab);
    let hpk = nh / nk;
    // RTX 3060, a pass of one row and of four: 22.4 and 23.9 ms with the arm's own reads, 19.0 and 21.1 so (q4tp 13.6
    // and 14.6, 11.8 and 13.8)
    let reads = (super::super::cc_major() == 8).then_some(Reads { groups: 1, ahead: false });
    let hfx = match st.hyb.funcs.get(&(hpk, hd)) {
        Some(f) => f.clone(),
        None => {
            let f = Arc::new(load_funcs_as(c, hpk, hd, reads)?);
            st.hyb.funcs.insert((hpk, hd), f.clone());
            f
        }
    };
    let defs = [("HPK", hpk), ("HD", hd), ("NH", hidden), ("GHV", g.hv), ("GSV", g.sv), ("GHK", g.hk), ("GSK", g.sk), ("GM", g.m), ("GKC", g.kc)];
    let module = compile(SRC, defs.iter().map(|(k, v)| format!("-D{k}={v}")).collect(), c.arch)?;
    let fx = Fx {
        norm: func(module, "d2_norm")?,
        enter: func(module, "d2_enter")?,
        leave: func(module, "d2_leave")?,
        ab: func(module, "d2_ab")?,
        ab_act: func(module, "d2_ab_act")?,
        gdp: func(module, "d2_gdp")?,
        taps: func(module, "d2_taps")?,
        taps_keep: func(module, "d2_taps_keep")?,
        scan: func(module, "d2_scan")?,
        gdp_out: func(module, "d2_gdp_out")?,
        half: func(module, "d2_half")?,
        qk: func(module, "d2_qk")?,
        rqk: func(module, "d2_rqk")?,
        attn: func(module, "d2_attn")?,
        finish: func(module, "d2_finish")?,
    };
    let afx = AttFx { softmax_w: func(module, "dk_softmax_w")?, attn: func(module, "dk_attn")?, finish_m: func(module, "dk_finish_m")? };
    let (qs, kvs, kd, vd) = (nh * hd, nk * hd, g.kd(), g.vd());
    let f4 = |n: usize| Buf::new(CHUNK * n * 4);
    let h2 = |n: usize| Buf::new(CHUNK * n * 2);
    let up = |v: &[f32]| Buf::from_slice(v);
    // a projection's rows: the GDP's and the attention's share them
    let (yq, yk, yv) = (f4(qs.max(kd))?, f4(kvs.max(g.m * kd))?, f4(kvs.max(g.m * vd))?);
    let (yz, o, logits) = (f4(vd)?, f4(hidden)?, f4(vocab)?);
    let zp = [h2(vd.max(qs))?, h2(vd.max(qs))?];
    let mp = [h2(ffn)?, h2(ffn)?];
    let mut layers = Vec::with_capacity(m.layers.len());
    let mut att = Vec::new();
    for (li, l) in m.layers.iter().enumerate() {
        let mix = match &l.mixer {
            Mixer::Gdp(w) => {
                let [q, k, v, z, om] = [mat(c, st, &w.q)?, mat(c, st, &w.k)?, mat(c, st, &w.v)?, mat(c, st, &w.z)?, mat(c, st, &w.out)?];
                let ab: Vec<f32> = w.a.iter().chain(&w.b).copied().collect();
                let bf: Vec<u16> = ab.iter().map(|x| bf16(*x)).collect();
                let hf: Vec<u16> = ab.iter().map(|x| cortiq_core::quant::f32_to_f16(*x)).collect();
                MixD::Gdp(Box::new(GdpD {
                    qkvz: mmaset(&[(&q, yq.ptr, 0, kd, kd), (&k, yk.ptr, 0, g.m * kd, g.m * kd), (&v, yv.ptr, 0, g.m * vd, g.m * vd), (&z, yz.ptr, 0, vd, vd)])?,
                    out: mmaset(&[(&om, o.ptr, 0, hidden, hidden)])?,
                    mats: [q, k, v, z, om],
                    ab: Buf::from_slice(&bf)?,
                    abh: Buf::from_slice(&hf)?,
                    fac: up(&w.fac)?,
                    dt: up(&w.dt)?,
                    conv: up(&w.conv)?,
                    norm: up(&w.norm)?,
                    ord: w.ordinal,
                }))
            }
            Mixer::Attn(w) => {
                let [q, k, v, om] = [mat(c, st, &w.q)?, mat(c, st, &w.k)?, mat(c, st, &w.v)?, mat(c, st, &w.o)?];
                let at = AttLayer { ord: w.ordinal, rec: m.recurrent(li), window: 0, ring: 0 };
                att.push(at);
                MixD::Attn(Box::new(AttnD {
                    qkv: mmaset(&[(&q, yq.ptr, 0, qs, qs), (&k, yk.ptr, 0, kvs, kvs), (&v, yv.ptr, 0, kvs, kvs)])?,
                    o: mmaset(&[(&om, o.ptr, 0, hidden, hidden)])?,
                    mats: [q, k, v, om],
                    at,
                }))
            }
            Mixer::Mlp { up, down } => {
                let [u, d] = [mat(c, st, up)?, mat(c, st, down)?];
                MixD::Mlp(Box::new(MlpD {
                    up: mmaset_kind(&[(&u, mp[0].ptr, mp[1].ptr, ffn, ffn)], RELU2)?,
                    down: mmaset(&[(&d, o.ptr, 0, hidden, hidden)])?,
                    mats: [u, d],
                }))
            }
        };
        let adapter = match &l.cond {
            Some(a) => Some([mat(c, st, &a.down)?, mat(c, st, &a.up)?]),
            None => None,
        };
        layers.push(LayerD { norm: up(&l.norm)?, adapter, mix });
    }
    let be = f4(hidden)?;
    let proj_m = mat(c, st, &m.seam.proj)?;
    let hm = mat(c, st, &m.head)?;
    let tab = CHUNK * (size_of::<PartRec>() + LOOPS * (m.gdp_layers * 8 + m.attn_layers * size_of::<RowRec>()));
    let com = Com {
        fx,
        afx,
        hfx,
        layers,
        att,
        loops: RefCell::new(HashMap::new()),
        proj: mmaset(&[(&proj_m, be.ptr, 0, hidden, hidden)])?,
        proj_m,
        bias: up(&m.seam.bias)?,
        alpha: up(&m.seam.alpha)?,
        norm: up(&m.norm)?,
        head: mmaset(&[(&hm, logits.ptr, 0, vocab, vocab)])?,
        h: f4(hidden)?,
        input: f4(hidden)?,
        state: f4(hidden)?,
        c: f4(hidden)?,
        o,
        be,
        p: [h2(hidden)?, h2(hidden)?],
        rp: [h2(m.rank)?, h2(m.rank)?],
        zp,
        mp,
        yq,
        yk,
        yv,
        yz,
        ab: f4(g.hv * (1 + g.m))?,
        logits,
        tab: Buf::new(tab)?,
        work: RefCell::new(AttWork::new(cf, CHUNK, true)?),
        graphs: RefCell::new(HashMap::new()),
    };
    tracing::info!("dory2 on CUDA: {} layers resident, {:.1} GB of weights, built in {:.1} s", com.layers.len(), c.resident.load(Ordering::Relaxed) as f64 / 1e9, t0.elapsed().as_secs_f64());
    Ok(Dev { com, big: None })
}

impl Com {
    /// The tables of `n` loops.
    fn for_loops(&self, m: &Dory2, n: usize) -> Res<Arc<LoopD>> {
        if let Some(l) = self.loops.borrow().get(&n) {
            return Ok(l.clone());
        }
        let hidden = m.cfg.hidden;
        let up = |v: &[f32]| Buf::from_slice(v);
        let by = |x: &[f32], y: &[f32]| -> Vec<f32> { x.iter().zip(y).map(|(a, b)| a * b).collect() };
        let mut cond = HashMap::new();
        for (li, l) in self.layers.iter().enumerate() {
            let Some([down, upm]) = &l.adapter else { continue };
            for k in 0..if m.recurrent(li) { n } else { 1 } {
                let [ga, b, g, ag] = m.cond_row(li, n, k).ok_or("a conditioned layer without its table")?;
                let ag = up(ag)?;
                cond.insert(
                    (li, k),
                    CondD {
                        a: up(&by(&m.layers[li].norm, ga))?,
                        b: up(b)?,
                        g: up(g)?,
                        down: mmaset_kind_(&[(&**down, self.rp[0].ptr, self.rp[1].ptr, m.rank, m.rank)], TIMES, 0.0, ag.ptr)?,
                        up: mmaset_kind_(&[(&**upm, self.p[0].ptr, self.p[1].ptr, hidden, hidden)], PLUS, 0.0, self.c.ptr)?,
                        ag,
                    },
                );
            }
        }
        let mut seam = Vec::with_capacity(n);
        for k in 0..n {
            let [ga, b, mix, exit] = m.seam_row(n, k);
            seam.push(SeamD { a: up(&by(&m.seam.norm, ga))?, b: up(b)?, mix: up(mix)?, exit: up(exit)? });
        }
        let l = Arc::new(LoopD { cond, seam });
        self.loops.borrow_mut().insert(n, l.clone());
        Ok(l)
    }
}

/// Bytes of one state `S`, and of the ring behind a buffer's states.
fn state_bytes(m: &Dory2) -> (usize, usize) {
    (m.g.state() * 4, RING * m.g.conv() * 4)
}

impl Seq {
    fn new(c: &Ctx, com: &Com, m: &Dory2, id: u64) -> Res<Self> {
        let cf = &m.cfg;
        let slots: usize = com.att.iter().map(|a| if a.rec && cf.kv == KvMode::PerLoop { cf.loops.max(1) } else { 1 }).sum();
        // a prompt row's bytes on the card before the seal: every slot's K and V in f16 and its query trace
        let row_bytes = (slots * (cf.nk * cf.hd * 4 + cf.nh * cf.hd * 4 / QT_STRIDE)) as u64;
        let mut kv = Kv::new(com.afx, com.hfx.clone(), m.attn_layers, (0..m.attn_layers).collect(), row_bytes, BIG, c)?;
        kv.id = id;
        Ok(Self { kv, rec: (0..m.gdp_layers).map(|_| Vec::new()).collect(), slots: 1, cur: 0, pos: 0, ahead: 0, mark: None })
    }

    /// A buffer for every GDP layer and pass of `loops`, with room for `slots` states.
    fn states(&mut self, c: &Ctx, m: &Dory2, loops: usize, slots: usize) -> Res<()> {
        let (sb, rb) = state_bytes(m);
        if slots > self.slots {
            for b in self.rec.iter_mut().flatten() {
                let n = Buf::new(slots * sb + rb)?;
                unsafe {
                    cu::memcpy_dtod_async(n.ptr, b.ptr + (self.cur * sb) as u64, sb, c.stream).map_err(derr)?;
                    cu::memcpy_dtod_async(n.ptr + (slots * sb) as u64, b.ptr + (self.slots * sb) as u64, rb, c.stream).map_err(derr)?;
                }
                c.kv_bytes.fetch_add((n.bytes - b.bytes) as u64, Ordering::Relaxed);
                // the copy reads the old buffer
                c.sync()?;
                *b = n;
            }
            (self.slots, self.cur) = (slots, 0);
        }
        for (li, l) in m.layers.iter().enumerate() {
            let Mixer::Gdp(w) = &l.mixer else { continue };
            let row = &mut self.rec[w.ordinal];
            while row.len() < if m.recurrent(li) { loops } else { 1 } {
                let b = Buf::new(self.slots * sb + rb)?;
                unsafe { cu::memset_d8_async(b.ptr, 0, b.bytes, c.stream).map_err(derr)? };
                c.kv_bytes.fetch_add(b.bytes as u64, Ordering::Relaxed);
                row.push(b);
            }
        }
        Ok(())
    }

    /// A new text.
    fn clear(&mut self, c: &Ctx) -> Res<()> {
        self.kv.reset(c);
        self.mark = None;
        (self.cur, self.pos, self.ahead) = (0, 0, 0);
        for b in self.rec.iter().flatten() {
            unsafe { cu::memset_d8_async(b.ptr, 0, b.bytes, c.stream).map_err(derr)? };
        }
        Ok(())
    }

    /// The call goes on at `pos`: of the rows read ahead those before it stay.
    fn settle(&mut self, c: &Ctx, work: &mut AttWork, m: &Dory2, pos: usize) -> Res<()> {
        let n = pos.wrapping_sub(self.pos);
        let known = if self.ahead > 0 { 1..=self.ahead } else { 0..=0 };
        if !known.contains(&n) {
            return Err(format!("rows from {pos} on after {} rows", self.pos));
        }
        if self.ahead > 0 {
            let st = self.kv.plan(m.o1, false, self.pos, n);
            self.kv.rows_enter(c, &m.cfg, n)?;
            self.cur = (self.cur + n) % self.slots;
            (self.pos, self.ahead) = (pos, 0);
            self.kv.after(c, work, &m.far(), &st, pos);
        }
        Ok(())
    }

    /// The states one pass left are what the later passes of the same layers go on from.
    fn spread_states(&self, c: &Ctx, m: &Dory2) -> Res<()> {
        for (li, l) in m.layers.iter().enumerate() {
            let Mixer::Gdp(w) = &l.mixer else { continue };
            if !m.recurrent(li) {
                continue;
            }
            let [one, rest @ ..] = &self.rec[w.ordinal][..] else { continue };
            for b in rest {
                unsafe { cu::memcpy_dtod_async(b.ptr, one.ptr, one.bytes, c.stream).map_err(derr)? };
            }
        }
        Ok(())
    }

    /// The states as they stand become the mark at `pos`.
    fn set_mark(&mut self, c: &Ctx, m: &Dory2) -> Res<()> {
        let (sb, rb) = state_bytes(m);
        let (held, far) = self.mark.take().map_or((Vec::new(), Vec::new()), |m| (m.rec, m.far));
        let mut held = match held {
            b if b.iter().map(Vec::len).eq(self.rec.iter().map(Vec::len)) => b,
            _ => self.rec.iter().map(|r| r.iter().map(|_| Buf::new(sb + rb)).collect::<Res<Vec<_>>>()).collect::<Res<Vec<_>>>()?,
        };
        for (d, s) in held.iter_mut().flatten().zip(self.rec.iter().flatten()) {
            unsafe {
                cu::memcpy_dtod_async(d.ptr, s.ptr + (self.cur * sb) as u64, sb, c.stream).map_err(derr)?;
                cu::memcpy_dtod_async(d.ptr + sb as u64, s.ptr + (self.slots * sb) as u64, rb, c.stream).map_err(derr)?;
            }
        }
        // the far field does not give a row back: a sealed conversation's window and sums are copied
        let far = self.kv.far_copy(c, far)?;
        self.mark = Some(Mark { pos: self.pos, rec: held, far });
        Ok(())
    }

    /// Back to the mark at `n` rows. False: no such mark, or it is from before the far field.
    fn rewind(&mut self, c: &Ctx, m: &Dory2, n: usize) -> Res<bool> {
        let Some(Mark { pos, rec: held, far }) = &self.mark else { return Ok(false) };
        if *pos != n || !held.iter().map(Vec::len).eq(self.rec.iter().map(Vec::len)) || !self.kv.far_back(c, far)? {
            return Ok(false);
        }
        let (sb, rb) = state_bytes(m);
        for (s, d) in held.iter().flatten().zip(self.rec.iter().flatten()) {
            unsafe {
                cu::memcpy_dtod_async(d.ptr, s.ptr, sb, c.stream).map_err(derr)?;
                cu::memcpy_dtod_async(d.ptr + (self.slots * sb) as u64, s.ptr + sb as u64, rb, c.stream).map_err(derr)?;
            }
        }
        (self.cur, self.pos, self.ahead) = (0, n, 0);
        Ok(true)
    }

    fn rec_bytes(&self) -> u64 {
        self.rec.iter().flatten().chain(self.mark.iter().flat_map(|m| m.rec.iter().flatten().chain(m.far.iter().flat_map(|f| &f.bufs)))).map(|b| b.bytes as u64).sum()
    }

    /// Its rows and states leave the card.
    fn release(&mut self, c: &Ctx) {
        self.kv.reset(c);
        let kv: u64 = self.kv.slots.iter_mut().flat_map(|r| r.drain(..)).map(|s| s.bytes()).sum();
        let rec: u64 = self.rec.iter_mut().flat_map(|r| r.drain(..)).map(|b| b.bytes as u64).sum();
        c.kv_bytes.fetch_sub(kv + rec, Ordering::Relaxed);
        self.mark = None;
        (self.cur, self.pos, self.ahead) = (0, 0, 0);
    }
}

// ------------------------------------------------------------- whose turn it is

static TALKS: Talks<Dev, Seq> = Talks::new();

fn open(c: &Ctx, m: &Dory2, id: u64) -> Res<Talk<Dev, Seq>> {
    let uid = m.head.mapped().ok_or("a head that is not in the file")?.0.uid();
    TALKS.open(id, uid, || Passes::new(CHUNK, m.cfg.vocab), || build(c, &mut c.st.lock().unwrap(), m), |d| Seq::new(c, &d.com, m, id))
}

/// The steps of several conversations in one pass.
fn pass(c: &Ctx, com: &Com, m: &Dory2, steps: &[Step<Seq>]) -> Res<Vec<f32>> {
    c.current()?;
    let mut seqs: Vec<_> = steps.iter().map(|s| s.seq.lock().unwrap()).collect();
    let mut parts: Vec<Part> = seqs.iter_mut().zip(steps).map(|(q, s)| Part { seq: q, ids: &s.ids, pos: s.pos, snap: s.snap }).collect();
    let mut out = Vec::new();
    run(c, com, m, &mut parts, steps[0].loops, Want::All, true, &mut out)?;
    Ok(out)
}

/// `true` when this forward ran on the card. `mark`: a position in it to keep the recurrent states of. `drafts`: the rows
/// after the first are guesses, every row's logits are wanted, and the next call's position says how many held.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward(id: u64, m: &Dory2, ids: &[u32], pos0: usize, loops: usize, want: Want, mark: Option<usize>, drafts: bool, logits: &mut Vec<f32>) -> bool {
    let Some(c) = super::super::ctx() else { return false };
    if !admits(m) || std::env::var("CMF_DORY_CUDA").as_deref() == Ok("0") || TALKS.declined(id) || c.current().is_err() {
        return false;
    }
    let r = open(c, m, id).and_then(|t| {
        let few = ids.len() <= CHUNK && mark.is_none();
        if few && pos0 > 0 && (drafts || (ids.len() == 1 && want == Want::Last)) {
            let step = Step { id, seq: t.seq.clone(), ids: ids.to_vec(), pos: pos0, loops, snap: drafts };
            *logits = t.card.passes.step(step, &t.card.dev, |d, s| pass(c, &d.com, m, s))?;
            return Ok(());
        }
        prompt(c, &t, m, id, ids, pos0, loops, want, mark, logits)
    });
    if let Err(e) = &r {
        tracing::warn!("dory2 on CUDA: {e}; the host runs this sequence");
        TALKS.decline(id);
        drop_talk(id);
    }
    r.is_ok()
}

#[allow(clippy::too_many_arguments)]
fn prompt(c: &Ctx, t: &Talk<Dev, Seq>, m: &Dory2, id: u64, ids: &[u32], pos0: usize, loops: usize, want: Want, mark: Option<usize>, logits: &mut Vec<f32>) -> Res<()> {
    let n = ids.len();
    let mut seq = t.seq.lock().unwrap();
    let seq = &mut *seq;
    let gemms = std::env::var("CMF_DORY_BIG").as_deref() != Ok("0") && want != Want::All;
    // the last rows by the tensor-core kernels, which leave the logits
    let tail = (n - 1) % CHUNK + 1;
    let far = m.far();
    {
        let dev = t.card.dev.lock().unwrap();
        if pos0 == 0 {
            seq.clear(c)?;
        }
        seq.settle(c, &mut dev.com.work.borrow_mut(), m, pos0)?;
        seq.states(c, m, loops, 1)?;
    }
    // a far field that is due by the prompt's end comes at the mark, which then holds it
    let st = seq.kv.plan(m.o1, gemms, pos0, mark.filter(|&p| pos0 + n - p <= 64).map_or(n, |p| p - pos0));
    let quick = m.quick_rows(n, loops, want);
    logits.clear();
    let mut at = 0usize;
    while at < n {
        // others that wait for the card get it between two chunks
        let mut dev = t.card.dev.lock().unwrap();
        let dev = &mut *dev;
        c.current()?;
        let (left, pos) = (n - at, pos0 + at);
        if mark == Some(pos) {
            seq.set_mark(c, m)?;
        }
        let gemm = gemms && left > tail;
        seq.kv.before(c, &far, &st, pos, gemm);
        let mut k = if gemm { seq.kv.cut(&st, pos, (left - tail).min(BIG)) } else { left.min(CHUNK) };
        if let Some(p) = mark.filter(|&p| p > pos && p < pos + k) {
            k = p - pos;
        }
        let lp = if at < quick { 1 } else { loops };
        if at < quick {
            k = k.min(quick - at);
        }
        // a cut leaves few rows: 32 cost the GEMMs, whose weights expand once a chunk, what they cost two calls
        if gemm && k > 32 {
            if dev.big.is_none() {
                dev.big = Some(make_big(m, &dev.com)?);
            }
            run_big(c, &dev.com, dev.big.as_mut().unwrap(), m, seq, &ids[at..at + k], pos, lp, &|| t.card.passes.between(id, || c.sync(), |s| pass(c, &dev.com, m, s)))?;
            seq.pos = pos + k;
            seq.kv.after(c, &mut dev.big.as_mut().unwrap().work, &far, &st, pos + k);
        } else {
            k = k.min(CHUNK);
            let w = if at + k == n || want == Want::All { want } else { Want::None };
            run(c, &dev.com, m, &mut [Part { seq, ids: &ids[at..at + k], pos, snap: false }], lp, w, false, logits)?;
            seq.kv.after(c, &mut dev.com.work.borrow_mut(), &far, &st, pos + k);
        }
        if lp < loops {
            seq.spread_states(c, m)?;
        }
        at += k;
    }
    seq.kv.before(c, &far, &st, pos0 + n, false);
    Ok(())
}

fn embed(m: &Dory2, ids: impl Iterator<Item = u32>) -> Vec<f32> {
    let hidden = m.cfg.hidden;
    let mut rows = Vec::new();
    for id in ids {
        let at = rows.len();
        rows.resize(at + hidden, 0f32);
        if (id as usize) < m.embed.rows() {
            m.embed.row_f32(id as usize, &mut rows[at..]);
        }
    }
    rows
}

/// A residual waiting for the next stage: the last mixer's rows are in `o`, under this gate (0: none).
type Pending = Cell<Option<u64>>;

/// Threads of a kernel that takes a row a block.
fn row_threads(hidden: usize) -> u32 {
    hidden.div_ceil(3).next_multiple_of(32).min(1024) as u32
}

/// Consecutive rows of one conversation. `snap`: those after the first are drafts.
struct Part<'a> {
    seq: &'a mut Seq,
    ids: &'a [u32],
    pos: usize,
    snap: bool,
}

/// Up to CHUNK rows by the tensor-core kernels; the wanted rows' logits are put after `logits`. `replay`: the call's
/// shape comes again, so its launches are recorded.
#[allow(clippy::too_many_arguments)]
fn run(c: &Ctx, com: &Com, m: &Dory2, parts: &mut [Part], loops: usize, want: Want, replay: bool, logits: &mut Vec<f32>) -> Res<()> {
    let (cf, g) = (&m.cfg, &m.g);
    let (hidden, nh, nk, hd, vocab) = (cf.hidden, cf.nh, cf.nk, cf.hd, cf.vocab);
    let (qs, per_loop) = (nh * hd, cf.kv == KvMode::PerLoop);
    let ld = com.for_loops(m, loops)?;
    let k: usize = parts.iter().map(|p| p.ids.len()).sum();
    let work = &mut *com.work.borrow_mut();
    let far = m.far();
    // each conversation's rows find their places
    let mut recs = Vec::with_capacity(parts.len());
    let mut calls: Vec<Option<RowCall>> = Vec::with_capacity(parts.len());
    let mut plans = Vec::with_capacity(parts.len());
    let mut first = 0usize;
    for p in parts.iter_mut() {
        let n = p.ids.len();
        if replay {
            p.seq.settle(c, work, m, p.pos)?;
            p.seq.states(c, m, loops, if p.snap { n } else { 1 })?;
            let st = p.seq.kv.plan(m.o1, false, p.pos, n);
            p.seq.kv.before(c, &far, &st, p.pos, false);
            plans.push(st);
        }
        p.seq.kv.prepare(c, cf, &com.att, m.o1.is_some(), p.pos, n, loops)?;
        calls.push(if p.seq.kv.sealed { Some(p.seq.kv.rows_begin(c, work, cf, 0, p.pos, n)?) } else { None });
        recs.push(PartRec { first: first as i32, count: n as i32, pos: p.pos as i32, cur: p.seq.cur as i32, slots: p.seq.slots as i32, snap: p.snap as i32, pad: [0; 2] });
        first += n;
    }
    let np = parts.len();
    // the call's records
    let (at_st, at_row) = (CHUNK * size_of::<PartRec>(), CHUNK * (size_of::<PartRec>() + m.gdp_layers * loops * 8));
    let mut tab = vec![0u8; at_row + m.attn_layers * loops * CHUNK * size_of::<RowRec>()];
    let put = |tab: &mut [u8], at: usize, b: &[u8]| tab[at..at + b.len()].copy_from_slice(b);
    let bytes = |p: *const u8, n: usize| unsafe { std::slice::from_raw_parts(p, n) };
    put(&mut tab, 0, bytes(recs.as_ptr().cast(), std::mem::size_of_val(&recs[..])));
    let mut keys = 0usize;
    for (pi, p) in parts.iter().enumerate() {
        for (o, r) in p.seq.rec.iter().enumerate() {
            for (l, b) in r.iter().take(loops).enumerate() {
                put(&mut tab, at_st + ((o * loops + l) * CHUNK + pi) * 8, &b.ptr.to_ne_bytes());
            }
        }
        for a in &com.att {
            for l in 0..if a.rec { loops } else { 1 } {
                let sl = if per_loop { l } else { 0 };
                let (kp, vp, qtr, at, exact) = p.seq.kv.rows_place(calls[pi].as_ref(), a, sl, p.pos)?;
                if exact {
                    keys = keys.max(p.seq.kv.slots[a.ord][sl].cap);
                }
                for i in 0..p.ids.len() {
                    let r = RowRec { k: kp, v: vp, qtr, at: (at + i) as i32, pos: (p.pos + i) as i32, first: recs[pi].first, count: recs[pi].count, exact: exact as i32, pad: 0 };
                    let to = at_row + ((a.ord * loops + l) * CHUNK + recs[pi].first as usize + i) * size_of::<RowRec>();
                    put(&mut tab, to, bytes((&raw const r).cast(), size_of::<RowRec>()));
                }
            }
        }
    }
    unsafe {
        cu::memcpy_htod_async(com.tab.ptr, &tab, c.stream).map_err(derr)?;
        cu::memcpy_htod_async(com.h.ptr, &embed(m, parts.iter().flat_map(|p| p.ids.iter().copied())), c.stream).map_err(derr)?;
    }
    // smaller key blocks than the arm's, more of them (at most 128)
    let rb = (attn_rb(keys.max(1)) / 2).max(32).max(keys.div_ceil(128));
    let nblk = keys.div_ceil(rb) as u32;
    let (aw, parts_r) = (&*work, &*parts);
    let run_stack = || -> Res<()> {
        let (fx, hfx) = (&com.fx, &*com.hfx);
        let nul = 0u64;
        let (k_i, nh_i, nk_i, eps) = (k as i32, nh as i32, nk as i32, m.eps);
        let planes = |p: &[Buf; 2], stride: usize| Planes { p0: p[0].ptr, p1: p[1].ptr, p2: p[1].ptr, stride };
        let (pl, rpl, zpl, mpl) = (planes(&com.p, hidden), planes(&com.rp, m.rank), planes(&com.zp, g.vd()), planes(&com.mp, cf.ffn));
        let qpl = planes(&com.zp, qs);
        let pending: Pending = Cell::new(None);
        let threads = row_threads(hidden);
        let norm = |a: u64, b: u64, keep: bool| -> Res<()> {
            let (o, gate) = pending.take().map_or((nul, nul), |g| (com.o.ptr, g));
            let cr = if keep { com.c.ptr } else { nul };
            unsafe { c.launch(fx.norm, (k as u32, 1), threads, 0, kargs!(com.h.ptr, o, gate, a, b, cr, com.p[0].ptr, com.p[1].ptr, nul, eps)) }
        };
        let layer = |li: usize, pass: usize| -> Res<()> {
            let l = &com.layers[li];
            let looped = m.recurrent(li);
            let pass = if looped { pass } else { 0 };
            let gate = match ld.cond.get(&(li, pass)) {
                Some(cd) => {
                    norm(cd.a.ptr, cd.b.ptr, true)?;
                    unsafe {
                        cd.down.run(c, hfx, &pl, hidden, k)?;
                        cd.up.run(c, hfx, &rpl, m.rank, k)?;
                    }
                    cd.g.ptr
                }
                None => {
                    norm(l.norm.ptr, nul, false)?;
                    nul
                }
            };
            match &l.mix {
                MixD::Gdp(w) => unsafe {
                    let st = com.tab.ptr + (at_st + (w.ord * loops + pass) * CHUNK * 8) as u64;
                    w.qkvz.run(c, hfx, &pl, hidden, k)?;
                    c.launch(fx.ab, ((g.hv * (1 + g.m)).div_ceil(8) as u32, k as u32), 256, 0, kargs!(com.p[0].ptr, com.p[1].ptr, w.ab.ptr, w.fac.ptr, w.dt.ptr, com.ab.ptr))?;
                    c.launch(
                        fx.gdp,
                        (g.hk as u32, np as u32),
                        1024,
                        0,
                        kargs!(com.yq.ptr, com.yk.ptr, com.yv.ptr, com.yz.ptr, com.ab.ptr, w.conv.ptr, st, com.tab.ptr, w.norm.ptr, com.zp[0].ptr, com.zp[1].ptr, eps),
                    )?;
                    w.out.run(c, hfx, &zpl, g.vd(), k)?;
                },
                MixD::Attn(a) => {
                    let sl = if looped && per_loop { pass } else { 0 };
                    let rows = com.tab.ptr + (at_row + (a.at.ord * loops + pass) * CHUNK * size_of::<RowRec>()) as u64;
                    unsafe { a.qkv.run(c, hfx, &pl, hidden, k)? };
                    for (p, call) in parts_r.iter().zip(&calls) {
                        if let Some(call) = call {
                            // the row a full window gives up goes into its far sums
                            p.seq.kv.rows_target(c, cf, call, &a.at, sl, pass == 0 || per_loop)?;
                        }
                    }
                    unsafe {
                        c.launch(fx.rqk, ((nh + nk) as u32, k as u32), hd as u32, 0, kargs!(com.yq.ptr, com.yk.ptr, com.yv.ptr, aw.qg.ptr, rows, nh_i, nk_i))?;
                        if nblk > 0 {
                            let (rb_i, nbcap_i, scale) = (rb as i32, super::dory_kv::NBCAP as i32, cf.attn_scale);
                            c.launch_3d(fx.attn, (k as u32, nblk, nk as u32), 256, 0, kargs!(aw.qg.ptr, rows, aw.pp.ptr, aw.ee.ptr, aw.mx.ptr, nk_i, scale, rb_i, nbcap_i))?;
                            c.launch(fx.finish, (nh as u32, k as u32), 256, 0, kargs!(aw.pp.ptr, aw.ee.ptr, aw.mx.ptr, rows, com.zp[0].ptr, com.zp[1].ptr, rb_i, nh_i, nbcap_i))?;
                        }
                    }
                    for ((p, call), r) in parts_r.iter().zip(&calls).zip(&recs) {
                        if let Some(call) = call {
                            let f = r.first as u64;
                            let to = Planes { p0: qpl.p0 + f * qs as u64 * 2, p1: qpl.p1 + f * qs as u64 * 2, p2: qpl.p2 + f * qs as u64 * 2, stride: qs };
                            p.seq.kv.rows_attend(c, aw, cf, call, &a.at, sl, aw.qg.ptr + f * qs as u64 * 4, nul, &to)?;
                        }
                    }
                    unsafe { a.o.run(c, hfx, &qpl, qs, k)? };
                }
                MixD::Mlp(w) => unsafe {
                    w.up.run(c, hfx, &pl, hidden, k)?;
                    w.down.run(c, hfx, &mpl, cf.ffn, k)?;
                },
            }
            pending.set(Some(gate));
            Ok(())
        };
        for li in 0..cf.n_in {
            layer(li, 0)?;
        }
        for (i, s) in ld.seam.iter().enumerate() {
            let first = (i == 0) as i32;
            if first == 1 {
                pending.take().ok_or("an input block without a layer")?;
            }
            unsafe {
                c.launch(fx.enter, (k as u32, 1), threads, 0, kargs!(com.h.ptr, com.o.ptr, com.input.ptr, com.state.ptr, first, s.a.ptr, s.b.ptr, s.mix.ptr, com.p[0].ptr, com.p[1].ptr, nul, eps))?;
                com.proj.run(c, hfx, &pl, hidden, k)?;
            }
            for li in cf.n_in..cf.n_in + cf.n_rec {
                layer(li, i)?;
            }
            let (gate, last) = (pending.take().ok_or("a loop without a layer")?, (i + 1 == loops) as i32);
            let n = (k * hidden) as u32;
            unsafe { c.launch(fx.leave, (n.div_ceil(256), 1), 256, 0, kargs!(com.h.ptr, com.o.ptr, gate, com.state.ptr, com.be.ptr, com.bias.ptr, com.alpha.ptr, s.exit.ptr, last, k_i))? };
        }
        for li in cf.n_in + cf.n_rec..com.layers.len() {
            layer(li, 0)?;
        }
        if want == Want::None {
            return Ok(());
        }
        norm(com.norm.ptr, nul, false)?;
        let (from, rows) = if want == Want::All { (0, k) } else { (k - 1, 1) };
        let off = (from * hidden * 2) as u64;
        unsafe { com.head.run(c, hfx, &Planes { p0: pl.p0 + off, p1: pl.p1 + off, p2: pl.p2 + off, stride: hidden }, hidden, rows) }
    };
    // `CMF_DORY_KT=N`: the kernel times of the N-th recorded call
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let kt = replay && std::env::var("CMF_DORY_KT").ok().and_then(|v| v.parse::<usize>().ok()) == Some(CALLS.fetch_add(1, Ordering::Relaxed));
    if kt {
        super::super::kt_start();
    }
    if replay && graphs_on() && !kt {
        // what a recorded call depends on beside its records: the blocks of keys, and the sealed slots' own buffers
        let mut sg = vec![nblk as u64, rb as u64, aw.s.ptr];
        for ((p, call), r) in parts.iter().zip(&calls).zip(&recs) {
            if let Some(call) = call {
                sg.push(r.first as u64);
                sg.extend(p.seq.kv.sig(aw, call));
            }
        }
        let key = (loops, want as u8, k, np);
        let mut graphs = com.graphs.borrow_mut();
        if !graphs.get(&key).is_some_and(|g| g.sig == sg) {
            let exec = unsafe { capture(c, run_stack)? };
            graphs.insert(key, GraphRec { exec, sig: sg });
        }
        unsafe { curesult(cs::cuGraphLaunch(graphs[&key].exec, c.stream), "graph launch")? };
    } else {
        run_stack()?;
    }
    if kt {
        c.sync()?;
        super::super::kt_stop();
    }
    let rows = match want {
        Want::None => 0,
        Want::Last => 1,
        Want::All => k,
    };
    let from = logits.len();
    logits.resize(from + rows * vocab, 0.0);
    if rows > 0 {
        unsafe { cu::memcpy_dtoh_async(&mut logits[from..], com.logits.ptr, c.stream).map_err(derr)? };
    }
    c.sync()?;
    for (i, (p, call)) in parts.iter_mut().zip(&calls).enumerate() {
        if p.snap {
            p.seq.ahead = p.ids.len();
            continue;
        }
        if let Some(call) = call {
            p.seq.kv.rows_end(c, cf, call)?;
        }
        p.seq.pos = p.pos + p.ids.len();
        if let Some(st) = plans.get(i) {
            p.seq.kv.after(c, work, &far, st, p.seq.pos);
        }
    }
    Ok(())
}

fn make_big(m: &Dory2, com: &Com) -> Res<Big> {
    let (cf, g) = (&m.cfg, &m.g);
    let sizes = |l: &LayerD| -> usize {
        let of = |m: &[Arc<DevMat>]| m.iter().map(|m| m.rows * m.cols).max().unwrap_or(0);
        match &l.mix {
            MixD::Gdp(w) => of(&w.mats),
            MixD::Attn(w) => of(&w.mats),
            MixD::Mlp(w) => of(&w.mats),
        }
    };
    let wmax = com.layers.iter().map(sizes).max().unwrap_or(0).max(cf.hidden * cf.hidden);
    let h2 = |n: usize| Buf::new(BIG * n * 2);
    let f4 = |n: usize| Buf::new(BIG * n * 4);
    let (qs, kvs, hidden) = (cf.nh * cf.hd, cf.nk * cf.hd, cf.hidden);
    Ok(Big {
        h: f4(hidden)?,
        input: f4(hidden)?,
        state: f4(hidden)?,
        c: f4(hidden)?,
        o: f4(hidden)?,
        be: f4(hidden)?,
        yq: f4(qs.max(g.kd()))?,
        yk: f4(kvs.max(g.m * g.kd()))?,
        yv: f4(kvs.max(g.m * g.vd()))?,
        yz: f4(g.vd())?,
        ab: f4(g.hv * (1 + g.m))?,
        xh: h2(hidden)?,
        r: f4(m.rank)?,
        rh: h2(m.rank)?,
        zh: h2(g.vd().max(qs))?,
        yu: f4(cf.ffn)?,
        mh: h2(cf.ffn)?,
        mix: f4(g.conv())?,
        y: f4(g.vd())?,
        wd: Buf::new(wmax * 2)?,
        work: AttWork::new(cf, BIG, false)?,
    })
}

/// A prompt chunk of up to BIG rows by GEMMs: each weight expanded to f16 once for the chunk. `between`: called
/// before every layer.
#[allow(clippy::too_many_arguments)]
fn run_big(c: &Ctx, com: &Com, bg: &mut Big, m: &Dory2, seq: &mut Seq, ids: &[u32], pos: usize, loops: usize, between: &dyn Fn() -> Res<()>) -> Res<()> {
    let (cf, g) = (&m.cfg, &m.g);
    let b = ids.len();
    let (hidden, nh, nk, hd) = (cf.hidden, cf.nh, cf.nk, cf.hd);
    let per_loop = cf.kv == KvMode::PerLoop;
    let ld = com.for_loops(m, loops)?;
    seq.kv.prepare(c, cf, &com.att, m.o1.is_some(), pos, b, loops)?;
    let call = seq.kv.big_begin(c, &mut bg.work, cf, 0, pos, b)?;
    let kt = std::env::var("CMF_DORY_KT_AT").ok().and_then(|v| v.parse::<usize>().ok()).is_some_and(|p| p >= pos && p < pos + b);
    if kt {
        super::super::kt_start();
    }
    let (bg, kv, fx) = (&*bg, &seq.kv, &com.fx);
    let cur = (seq.cur * state_bytes(m).0) as u64;
    let ring = (seq.slots * state_bytes(m).0) as u64;
    let hfx = &*com.hfx;
    let (nul, eps) = (0u64, m.eps);
    let (b_i, nh_i, nk_i, pos_i) = (b as i32, nh as i32, nk as i32, pos as i32);
    let threads = row_threads(hidden);
    unsafe { cu::memcpy_htod_async(bg.h.ptr, &embed(m, ids.iter().copied()), c.stream).map_err(derr)? };
    // y [b][ldy] = beta y + W x: W expanded to f16, one GEMM
    let mul = |mm: &DevMat, x: u64, y: u64, beta: f32| -> Res<()> {
        let (rows_i, cols_i) = (mm.rows as i32, mm.cols as i32);
        let tiles = mm.rows.div_ceil(16);
        let grid = ((tiles * mm.cols).div_ceil(256) as u32, 1);
        unsafe {
            if mm.kind == 6 {
                c.launch(hfx.expand_p, grid, 256, 0, kargs!(mm.w.ptr, mm.aux0(), mm.aux1(), bg.wd.ptr, rows_i, cols_i))?;
            } else {
                let (t0, nt, one_field) = (0i32, tiles as i32, 0i32);
                c.launch(hfx.expand_i8, grid, 256, 0, kargs!(mm.w.ptr, mm.aux1(), mm.aux0(), bg.wd.ptr, rows_i, cols_i, t0, nt, one_field))?;
            }
            c.gemm(true, false, mm.rows, b, mm.cols, 1.0, bg.wd.ptr, mm.cols, x, mm.cols, beta, y, mm.rows, Gemm::Half)
        }
    };
    let each = |x: u64, by: u64, out: u64, cols: usize, mode: i32| -> Res<()> {
        let (n, cols_i) = ((b * cols) as u64, cols as i32);
        unsafe { c.launch(fx.half, (n.div_ceil(256) as u32, 1), 256, 0, kargs!(x, by, out, cols_i, n, mode)) }
    };
    let pending: Pending = Cell::new(None);
    let norm = |a: u64, bt: u64, keep: bool| -> Res<()> {
        let (o, gate) = pending.take().map_or((nul, nul), |g| (bg.o.ptr, g));
        let cr = if keep { bg.c.ptr } else { nul };
        unsafe { c.launch(fx.norm, (b as u32, 1), threads, 0, kargs!(bg.h.ptr, o, gate, a, bt, cr, nul, nul, bg.xh.ptr, eps)) }
    };
    let layer = |li: usize, pass: usize| -> Res<()> {
        between()?;
        let l = &com.layers[li];
        let looped = m.recurrent(li);
        let pass = if looped { pass } else { 0 };
        let gate = match (ld.cond.get(&(li, pass)), &l.adapter) {
            (Some(cd), Some([down, up])) => {
                norm(cd.a.ptr, cd.b.ptr, true)?;
                mul(down, bg.xh.ptr, bg.r.ptr, 0.0)?;
                each(bg.r.ptr, cd.ag.ptr, bg.rh.ptr, m.rank, 1)?;
                mul(up, bg.rh.ptr, bg.c.ptr, 1.0)?;
                each(bg.c.ptr, nul, bg.xh.ptr, hidden, 2)?;
                cd.g.ptr
            }
            _ => {
                norm(l.norm.ptr, nul, false)?;
                nul
            }
        };
        match &l.mix {
            MixD::Gdp(w) => {
                let [q, k, v, z, out] = &w.mats;
                let buf = seq.rec[w.ord][pass].ptr;
                let (s, taps) = (buf + cur, buf + ring);
                for (mm, y) in [(q, &bg.yq), (k, &bg.yk), (v, &bg.yv), (z, &bg.yz)] {
                    mul(mm, bg.xh.ptr, y.ptr, 0.0)?;
                }
                let na = g.hv * (1 + g.m);
                unsafe {
                    c.gemm(true, false, na, b, hidden, 1.0, w.abh.ptr, hidden, bg.xh.ptr, hidden, 0.0, bg.ab.ptr, na, Gemm::Half)?;
                    c.launch(fx.ab_act, ((b * na).div_ceil(256) as u32, 1), 256, 0, kargs!(bg.ab.ptr, w.fac.ptr, w.dt.ptr, b_i))?;
                    c.launch(fx.taps, ((b * g.conv() / 64).div_ceil(8) as u32, 1), 256, 0, kargs!(bg.yq.ptr, bg.yk.ptr, bg.yv.ptr, w.conv.ptr, taps, bg.mix.ptr, b_i, pos_i))?;
                    c.launch(fx.scan, ((g.hv / 4) as u32, 1), 1024, 0, kargs!(bg.mix.ptr, bg.ab.ptr, s, bg.y.ptr, b_i))?;
                    c.launch(fx.taps_keep, (g.conv().div_ceil(256) as u32, 1), 256, 0, kargs!(bg.yq.ptr, bg.yk.ptr, bg.yv.ptr, taps, b_i, pos_i))?;
                    c.launch(fx.gdp_out, (g.hk as u32, b as u32), 128, 0, kargs!(bg.y.ptr, bg.yz.ptr, w.norm.ptr, bg.zh.ptr, eps))?;
                }
                mul(out, bg.zh.ptr, bg.o.ptr, 0.0)?;
            }
            MixD::Attn(a) => {
                let [q, k, v, o] = &a.mats;
                for (mm, y) in [(q, &bg.yq), (k, &bg.yk), (v, &bg.yv)] {
                    mul(mm, bg.xh.ptr, y.ptr, 0.0)?;
                }
                let sl = if looped && per_loop { pass } else { 0 };
                let t = kv.big_target(&call, &a.at, sl);
                let qgh = bg.work.big.as_ref().unwrap().qgh.ptr;
                unsafe {
                    c.launch(fx.qk, ((nh + nk) as u32, b as u32), hd as u32, 0, kargs!(bg.yq.ptr, bg.yk.ptr, bg.yv.ptr, bg.work.qg.ptr, qgh, t.k, t.v, t.qtr, pos_i, t.at, nh_i, nk_i, b_i))?;
                }
                kv.big_attend(c, &bg.work, cf, &call, &a.at, sl, !looped || per_loop || pass + 1 == loops, nul, bg.zh.ptr)?;
                mul(o, bg.zh.ptr, bg.o.ptr, 0.0)?;
            }
            MixD::Mlp(w) => {
                let [up, down] = &w.mats;
                mul(up, bg.xh.ptr, bg.yu.ptr, 0.0)?;
                each(bg.yu.ptr, nul, bg.mh.ptr, cf.ffn, 0)?;
                mul(down, bg.mh.ptr, bg.o.ptr, 0.0)?;
            }
        }
        pending.set(Some(gate));
        Ok(())
    };
    for li in 0..cf.n_in {
        layer(li, 0)?;
    }
    for (i, s) in ld.seam.iter().enumerate() {
        let first = (i == 0) as i32;
        if first == 1 {
            pending.take().ok_or("an input block without a layer")?;
        }
        unsafe {
            c.launch(fx.enter, (b as u32, 1), threads, 0, kargs!(bg.h.ptr, bg.o.ptr, bg.input.ptr, bg.state.ptr, first, s.a.ptr, s.b.ptr, s.mix.ptr, nul, nul, bg.xh.ptr, eps))?;
        }
        mul(&com.proj_m, bg.xh.ptr, bg.be.ptr, 0.0)?;
        for li in cf.n_in..cf.n_in + cf.n_rec {
            layer(li, i)?;
        }
        let (gate, last) = (pending.take().ok_or("a loop without a layer")?, (i + 1 == loops) as i32);
        let n = (b * hidden) as u32;
        unsafe { c.launch(fx.leave, (n.div_ceil(256), 1), 256, 0, kargs!(bg.h.ptr, bg.o.ptr, gate, bg.state.ptr, bg.be.ptr, com.bias.ptr, com.alpha.ptr, s.exit.ptr, last, b_i))? };
    }
    // the output block keeps its rows and states; nobody reads what comes after its last layer that has either
    let is_mlp = |li: &usize| matches!(com.layers[*li].mix, MixD::Mlp(_));
    let end = (cf.n_in + cf.n_rec..com.layers.len()).rev().find(|li| !is_mlp(li)).map_or(0, |li| li + 1);
    for li in cf.n_in + cf.n_rec..end {
        layer(li, 0)?;
    }
    c.sync()?;
    if kt {
        super::super::kt_stop();
    }
    seq.kv.big_end(c, cf, call)
}

// ------------------------------------------------------------- the sequences from outside

/// A new text: the far fields go, the states start from nothing with its first rows.
pub(crate) fn reset(id: u64) {
    TALKS.forgive(id);
    let (Some(c), Some(t)) = (super::super::ctx(), TALKS.get(id)) else { return };
    if c.current().is_err() {
        return;
    }
    let mut s = t.seq.lock().unwrap();
    s.kv.reset(c);
    s.mark = None;
    (s.cur, s.pos, s.ahead) = (0, 0, 0);
}

/// The conversation leaves the card, with everything it holds there.
pub(crate) fn drop_talk(id: u64) {
    let (Some(t), Some(c)) = (TALKS.remove(id), super::super::ctx()) else { return };
    if c.current().is_ok() {
        let _ = c.sync();
        // called while a panic unwinds too: a poisoned lock is no reason to abort
        t.seq.lock().unwrap_or_else(|e| e.into_inner()).release(c);
    }
}

/// Back to the mark at `n` rows; false: this text cannot go on from there.
pub(crate) fn rewind(id: u64, m: &Dory2, n: usize) -> bool {
    let (Some(c), Some(t)) = (super::super::ctx(), TALKS.get(id)) else { return false };
    c.current().is_ok() && t.seq.lock().unwrap().rewind(c, m, n).unwrap_or(false)
}

/// The position of the mark a sequence on the card holds.
pub(crate) fn mark(id: u64) -> Option<usize> {
    TALKS.get(id)?.seq.lock().unwrap().mark.as_ref().map(|m| m.pos)
}

/// How many others are being answered on the card now.
pub(crate) fn others(id: u64) -> usize {
    TALKS.get(id).map_or(0, |t| t.card.passes.others(id))
}

pub(crate) fn on_card(id: u64) -> bool {
    TALKS.get(id).is_some()
}

/// The bytes of a sequence on the card: the recurrent states, K and V (exact rows and far fields).
pub(crate) fn kv_bytes(id: u64) -> Option<(u64, u64)> {
    let c = super::super::ctx()?;
    let t = TALKS.get(id)?;
    let s = t.seq.lock().unwrap();
    Some((s.rec_bytes(), s.kv.bytes(c)))
}
