//! NVIDIA Nemotron Labs Dory 2.0 on CUDA (`dory2` has the semantics), beside the hybrid arm whose kernels it
//! borrows and Dory 1.0's arm whose attention state it shares (`dory_kv`).
//!
//! Every quantized matrix (q4tp or q8_2f) goes through the arm's tensor-core matvec, up to 16 rows a call; a
//! prompt's rows before its last ones go BIG at a time by GEMMs over weights expanded to f16. The stages between
//! are `dory2.cu`. What depends on the pass is a table: a conditioned layer's γ is folded into its norm's gain,
//! the adapter's gate and its sum into the ends of its two matvecs. A layer's residual goes in with the next
//! layer's norm, so a layer costs five launches (MLP) to eight (attention).
//!
//! The gated DeltaProduct's state (`S` and the last rows before its taps) is one buffer a layer and pass. It goes
//! back only to the mark: a copy of every buffer at the position a chat's next turn may return to.

use super::dory_kv::{AttFx, AttLayer, BIG, CHUNK, Kv};
use super::*;
use crate::dory::{KvMode, QT_STRIDE, Want};
use crate::dory2::{Dory2, Mixer};
use crate::qtensor::QTensor;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

const SRC: &str = concat!(include_str!("../dory.cu"), "\n", include_str!("../dory2.cu"));

/// `HyJob::kind` bits of `put_as` in `hyb.cu`: how a matvec writes the next launch's planes.
const RELU2: i32 = 6 | 0x8000;
const TIMES: i32 = 6 | 0x20000;
const PLUS: i32 = 6 | 0x40000;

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

struct Dev {
    kv: Kv,
    fx: Fx,
    layers: Vec<LayerD>,
    att: Vec<AttLayer>,
    loops: HashMap<usize, LoopD>,
    proj: MmaSet,
    proj_m: Arc<DevMat>,
    bias: Buf,
    alpha: Buf,
    norm: Buf,
    head: MmaSet,
    /// `[GDP ordinal][pass]`: `S`, then the taps' rows.
    rec: Vec<Vec<Buf>>,
    /// The states at a position a later turn may go back to.
    mark: Option<(usize, Vec<Vec<Buf>>)>,
    /// The position the states stand at.
    pos: usize,
    h: Buf,
    input: Buf,
    state: Buf,
    /// The normed rows before the adapter, and a GEMM chunk's after it.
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
    graphs: HashMap<(usize, u8), GraphRec>,
    big: Option<Big>,
}
unsafe impl Send for Dev {}

/// The prompt path's buffers: f16 operands of the GEMMs, the expanded weight, the GDP's rows.
struct Big {
    xh: Buf,
    r: Buf,
    rh: Buf,
    zh: Buf,
    yu: Buf,
    mh: Buf,
    mix: Buf,
    y: Buf,
    wd: Buf,
}

static DEVICES: Mutex<Option<HashMap<u64, Dev>>> = Mutex::new(None);
/// Sequences whose build on the card failed (as in `dory`).
static DECLINED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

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
    if g.sv != 32 || g.sk != 64 || g.hv / g.hk > 16 || (g.hv / g.hk) % 3 != 0 || g.kc > 8 || g.m > 3 || g.m * g.hv * g.sv % 64 != 0 {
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
    let t0 = std::time::Instant::now();
    let (hidden, ffn, nh, nk, hd, vocab) = (cf.hidden, cf.ffn, cf.nh, cf.nk, cf.hd, cf.vocab);
    let hpk = nh / nk;
    let hfx = match st.hyb.funcs.get(&(hpk, hd)) {
        Some(f) => f.clone(),
        None => {
            let f = Arc::new(load_funcs(c, hpk, hd)?);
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
    };
    let afx = AttFx { softmax_w: func(module, "dk_softmax_w")?, attn: func(module, "dk_attn")?, finish_m: func(module, "dk_finish_m")? };
    let (qs, kvs, kd, vd) = (nh * hd, nk * hd, g.kd(), g.vd());
    let f4 = |n: usize| Buf::new(n * 4);
    let h2 = |n: usize| Buf::new(n * 2);
    let up = |v: &[f32]| Buf::from_slice(v);
    // a projection's rows: the GDP's and the attention's share them
    let (yq, yk, yv) = (f4(BIG * qs.max(kd))?, f4(BIG * kvs.max(g.m * kd))?, f4(BIG * kvs.max(g.m * vd))?);
    let (yz, o, logits) = (f4(BIG * vd)?, f4(BIG * hidden)?, f4(CHUNK * vocab)?);
    let zp = [h2(CHUNK * vd.max(qs))?, h2(CHUNK * vd.max(qs))?];
    let mp = [h2(CHUNK * ffn)?, h2(CHUNK * ffn)?];
    let mut layers = Vec::with_capacity(m.layers.len());
    let (mut att, mut full_slots) = (Vec::new(), 0usize);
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
                full_slots += if at.rec && cf.kv == KvMode::PerLoop { cf.loops.max(1) } else { 1 };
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
    let be = f4(BIG * hidden)?;
    let proj_m = mat(c, st, &m.seam.proj)?;
    let hm = mat(c, st, &m.head)?;
    // a prompt row's bytes on the card before the seal: every slot's K and V in f16 and its query trace
    let row_bytes = (full_slots * (kvs * 4 + qs * 4 / QT_STRIDE)) as u64;
    tracing::info!("dory2 on CUDA: {} layers resident, {:.1} GB of weights, built in {:.1} s", layers.len(), c.resident.load(Ordering::Relaxed) as f64 / 1e9, t0.elapsed().as_secs_f64());
    Ok(Dev {
        kv: Kv::new(afx, hfx, cf, m.attn_layers, (0..m.attn_layers).collect(), row_bytes, c)?,
        fx,
        layers,
        att,
        loops: HashMap::new(),
        proj: mmaset(&[(&proj_m, be.ptr, 0, hidden, hidden)])?,
        proj_m,
        bias: up(&m.seam.bias)?,
        alpha: up(&m.seam.alpha)?,
        norm: up(&m.norm)?,
        head: mmaset(&[(&hm, logits.ptr, 0, vocab, vocab)])?,
        rec: (0..m.gdp_layers).map(|_| Vec::new()).collect(),
        mark: None,
        pos: 0,
        h: f4(BIG * hidden)?,
        input: f4(BIG * hidden)?,
        state: f4(BIG * hidden)?,
        c: f4(BIG * hidden)?,
        o,
        be,
        p: [h2(CHUNK * hidden)?, h2(CHUNK * hidden)?],
        rp: [h2(CHUNK * m.rank)?, h2(CHUNK * m.rank)?],
        zp,
        mp,
        yq,
        yk,
        yv,
        yz,
        ab: f4(BIG * g.hv * (1 + g.m))?,
        logits,
        graphs: HashMap::new(),
        big: None,
    })
}

/// Bytes of a layer's state in one pass: `S`, then the taps' rows.
fn rec_bytes(m: &Dory2) -> usize {
    (m.g.state() + (m.g.kc - 1) * m.g.conv()) * 4
}

impl Dev {
    /// The tables of `n` loops, and a state buffer for every GDP layer and pass.
    fn for_loops(&mut self, c: &Ctx, m: &Dory2, n: usize) -> Res<()> {
        for l in &m.layers {
            let Mixer::Gdp(w) = &l.mixer else { continue };
            let looped = m.layers.iter().position(|x| std::ptr::eq(x, l)).is_some_and(|li| m.recurrent(li));
            let row = &mut self.rec[w.ordinal];
            while row.len() < if looped { n } else { 1 } {
                let b = Buf::new(rec_bytes(m))?;
                unsafe { cu::memset_d8_async(b.ptr, 0, b.bytes, c.stream).map_err(derr)? };
                c.kv_bytes.fetch_add(b.bytes as u64, Ordering::Relaxed);
                row.push(b);
            }
        }
        if self.loops.contains_key(&n) {
            return Ok(());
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
        self.loops.insert(n, LoopD { cond, seam });
        Ok(())
    }

    fn clear_states(&mut self, c: &Ctx) -> Res<()> {
        for b in self.rec.iter().flatten() {
            unsafe { cu::memset_d8_async(b.ptr, 0, b.bytes, c.stream).map_err(derr)? };
        }
        self.mark = None;
        self.pos = 0;
        Ok(())
    }

    /// The states as they stand become the mark at `self.pos`.
    fn set_mark(&mut self, c: &Ctx) -> Res<()> {
        let mut held = match self.mark.take() {
            Some((_, b)) if b.iter().map(Vec::len).eq(self.rec.iter().map(Vec::len)) => b,
            _ => self.rec.iter().map(|r| r.iter().map(|b| Buf::new(b.bytes)).collect::<Res<Vec<_>>>()).collect::<Res<Vec<_>>>()?,
        };
        for (d, s) in held.iter_mut().flatten().zip(self.rec.iter().flatten()) {
            unsafe { cu::memcpy_dtod_async(d.ptr, s.ptr, s.bytes, c.stream).map_err(derr)? };
        }
        self.mark = Some((self.pos, held));
        Ok(())
    }
}

/// `true` when this forward ran on the card. `mark`: a position in it to keep the recurrent states of.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward(id: u64, m: &Dory2, ids: &[u32], pos0: usize, loops: usize, want: Want, mark: Option<usize>, logits: &mut Vec<f32>) -> bool {
    let Some(c) = super::super::ctx() else { return false };
    if !admits(m) || std::env::var("CMF_DORY_CUDA").as_deref() == Ok("0") || DECLINED.lock().unwrap().contains(&id) {
        return false;
    }
    let mut guard = DEVICES.lock().unwrap();
    let map = guard.get_or_insert_with(HashMap::new);
    if c.current().is_err() {
        return false;
    }
    let d = match map.entry(id) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => {
            let built = {
                let mut st = c.st.lock().unwrap();
                build(c, &mut st, m)
            };
            match built {
                Ok(mut d) => {
                    d.kv.id = id;
                    e.insert(d)
                }
                Err(e) => {
                    tracing::warn!("dory2 on CUDA declined: {e}; the host runs this sequence");
                    DECLINED.lock().unwrap().push(id);
                    return false;
                }
            }
        }
    };
    match forward_(c, d, m, ids, pos0, loops, want, mark, logits) {
        Ok(()) => true,
        Err(e) => {
            tracing::error!("dory2 on CUDA: {e}; the host goes on");
            DECLINED.lock().unwrap().push(id);
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_(c: &Ctx, d: &mut Dev, m: &Dory2, ids: &[u32], pos0: usize, loops: usize, want: Want, mark: Option<usize>, logits: &mut Vec<f32>) -> Res<()> {
    let n = ids.len();
    d.for_loops(c, m, loops)?;
    if pos0 == 0 {
        d.clear_states(c)?;
    }
    if d.pos != pos0 {
        return Err(format!("rows from {pos0} on after {} rows", d.pos));
    }
    let gemms = std::env::var("CMF_DORY_BIG").as_deref() != Ok("0") && want != Want::All;
    // the last rows (and a decode step) by the tensor-core kernels, which leave the logits
    let tail = (n - 1) % CHUNK + 1;
    let far = m.far();
    let st = d.kv.plan(m.o1, gemms, pos0, n);
    let mut at = 0usize;
    while at < n {
        let (left, pos) = (n - at, pos0 + at);
        if mark == Some(pos) {
            d.set_mark(c)?;
        }
        let gemm = gemms && left > tail;
        d.kv.before(c, &far, &st, pos, gemm);
        let mut k = if gemm { d.kv.cut(&st, pos, (left - tail).min(BIG)) } else { left.min(CHUNK) };
        if let Some(p) = mark.filter(|&p| p > pos && p < pos + k) {
            k = p - pos;
        }
        // a cut leaves few rows: 32 cost the GEMMs, whose weights expand once a chunk, what they cost two calls
        if gemm && k > 32 {
            run_big(c, d, m, &ids[at..at + k], pos, loops)?;
        } else {
            k = k.min(CHUNK);
            let w = if at + k == n || want == Want::All { want } else { Want::None };
            run(c, d, m, &ids[at..at + k], pos, loops, w, logits)?;
        }
        at += k;
        d.pos = pos0 + at;
        d.kv.after(c, &far, &st, d.pos);
    }
    d.kv.before(c, &far, &st, pos0 + n, false);
    Ok(())
}

fn embed(m: &Dory2, ids: &[u32]) -> Vec<f32> {
    let hidden = m.cfg.hidden;
    let mut rows = vec![0f32; ids.len() * hidden];
    for (id, row) in ids.iter().zip(rows.chunks_exact_mut(hidden)) {
        if (*id as usize) < m.embed.rows() {
            m.embed.row_f32(*id as usize, row);
        }
    }
    rows
}

/// A residual waiting for the next stage: the last mixer's rows are in `Dev::o`, under this gate (0: none).
type Pending = Cell<Option<u64>>;

/// Threads of a kernel that takes a row a block.
fn row_threads(hidden: usize) -> u32 {
    hidden.div_ceil(3).next_multiple_of(32).min(1024) as u32
}

/// Up to CHUNK rows by the tensor-core kernels.
#[allow(clippy::too_many_arguments)]
fn run(c: &Ctx, d: &mut Dev, m: &Dory2, ids: &[u32], pos: usize, loops: usize, want: Want, logits: &mut Vec<f32>) -> Res<()> {
    let (cf, g) = (&m.cfg, &m.g);
    let k = ids.len();
    let (hidden, nh, nk, hd, vocab) = (cf.hidden, cf.nh, cf.nk, cf.hd, cf.vocab);
    let per_loop = cf.kv == KvMode::PerLoop;
    d.kv.prepare(c, cf, &d.att, m.o1.is_some(), pos, k, loops)?;
    unsafe { cu::memcpy_htod_async(d.h.ptr, &embed(m, ids), c.stream).map_err(derr)? };
    let call = d.kv.rows_begin(c, cf, 0, pos, k)?;
    let run_stack = |d: &Dev| -> Res<()> {
        let (fx, kv, hfx) = (&d.fx, &d.kv, &*d.kv.hfx);
        let ld = &d.loops[&loops];
        let nul = 0u64;
        let (k_i, nh_i, nk_i, eps) = (k as i32, nh as i32, nk as i32, m.eps);
        let planes = |p: &[Buf; 2], stride: usize| Planes { p0: p[0].ptr, p1: p[1].ptr, p2: p[1].ptr, stride };
        let (pl, rpl, zpl, mpl) = (planes(&d.p, hidden), planes(&d.rp, m.rank), planes(&d.zp, g.vd()), planes(&d.mp, cf.ffn));
        let pending: Pending = Cell::new(None);
        let threads = row_threads(hidden);
        let norm = |a: u64, b: u64, keep: bool| -> Res<()> {
            let (o, gate) = pending.take().map_or((nul, nul), |g| (d.o.ptr, g));
            let cr = if keep { d.c.ptr } else { nul };
            unsafe { c.launch(fx.norm, (k as u32, 1), threads, 0, kargs!(d.h.ptr, o, gate, a, b, cr, d.p[0].ptr, d.p[1].ptr, nul, eps)) }
        };
        let layer = |li: usize, pass: usize| -> Res<()> {
            let l = &d.layers[li];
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
                    let s = d.rec[w.ord][pass].ptr;
                    let taps = s + (g.state() * 4) as u64;
                    w.qkvz.run(c, hfx, &pl, hidden, k)?;
                    c.launch(fx.ab, ((g.hv * (1 + g.m)).div_ceil(8) as u32, k as u32), 256, 0, kargs!(d.p[0].ptr, d.p[1].ptr, w.ab.ptr, w.fac.ptr, w.dt.ptr, d.ab.ptr))?;
                    c.launch(
                        fx.gdp,
                        (g.hk as u32, 1),
                        1024,
                        0,
                        kargs!(d.yq.ptr, d.yk.ptr, d.yv.ptr, d.yz.ptr, d.ab.ptr, w.conv.ptr, taps, s, w.norm.ptr, d.zp[0].ptr, d.zp[1].ptr, eps, k_i),
                    )?;
                    w.out.run(c, hfx, &zpl, g.vd(), k)?;
                },
                MixD::Attn(a) => {
                    let sl = if looped && per_loop { pass } else { 0 };
                    unsafe { a.qkv.run(c, hfx, &pl, hidden, k)? };
                    let t = kv.rows_target(c, cf, &call, &a.at, sl, pass == 0 || per_loop)?;
                    let crp = if t.fci != 0 { nul } else { kv.cr.ptr };
                    unsafe {
                        c.launch(fx.qk, ((nh + nk) as u32, k as u32), hd as u32, 0, kargs!(d.yq.ptr, d.yk.ptr, d.yv.ptr, kv.qg.ptr, nul, t.k, t.v, t.qtr, t.at, t.ring, nh_i, nk_i, k_i, crp, t.fci))?;
                    }
                    kv.rows_attend(c, cf, &call, &a.at, sl, nul, &Planes { stride: nh * hd, ..zpl })?;
                    unsafe { a.o.run(c, hfx, &Planes { stride: nh * hd, ..zpl }, nh * hd, k)? };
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
                c.launch(fx.enter, (k as u32, 1), threads, 0, kargs!(d.h.ptr, d.o.ptr, d.input.ptr, d.state.ptr, first, s.a.ptr, s.b.ptr, s.mix.ptr, d.p[0].ptr, d.p[1].ptr, nul, eps))?;
                d.proj.run(c, hfx, &pl, hidden, k)?;
            }
            for li in cf.n_in..cf.n_in + cf.n_rec {
                layer(li, i)?;
            }
            let (gate, last) = (pending.take().ok_or("a loop without a layer")?, (i + 1 == loops) as i32);
            let n = (k * hidden) as u32;
            unsafe { c.launch(fx.leave, (n.div_ceil(256), 1), 256, 0, kargs!(d.h.ptr, d.o.ptr, gate, d.state.ptr, d.be.ptr, d.bias.ptr, d.alpha.ptr, s.exit.ptr, last, k_i))? };
        }
        for li in cf.n_in + cf.n_rec..d.layers.len() {
            layer(li, 0)?;
        }
        if want == Want::None {
            return Ok(());
        }
        norm(d.norm.ptr, nul, false)?;
        let (from, rows) = if want == Want::All { (0, k) } else { (k - 1, 1) };
        let off = (from * hidden * 2) as u64;
        unsafe { d.head.run(c, hfx, &Planes { p0: pl.p0 + off, p1: pl.p1 + off, p2: pl.p2 + off, stride: hidden }, hidden, rows) }
    };
    // `CMF_DORY_KT=N`: the kernel times of the N-th one-row call
    static ONE_ROW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let kt = k == 1 && std::env::var("CMF_DORY_KT").ok().and_then(|v| v.parse::<usize>().ok()) == Some(ONE_ROW.fetch_add(1, Ordering::Relaxed));
    if kt {
        super::super::kt_start();
    }
    if k == 1 && graphs_on() && !kt {
        // a one-row call replays its recorded graph while the pointers it was recorded with hold
        let (key, mut sg) = ((loops, want as u8), d.kv.sig(&call));
        sg.extend(d.rec.iter().flatten().map(|b| b.ptr));
        if !d.graphs.get(&key).is_some_and(|g| g.sig == sg) {
            let exec = unsafe { capture(c, || run_stack(d))? };
            d.graphs.insert(key, GraphRec { exec, sig: sg });
        }
        unsafe { curesult(cs::cuGraphLaunch(d.graphs[&key].exec, c.stream), "graph launch")? };
    } else {
        run_stack(d)?;
    }
    if kt {
        c.sync()?;
        super::super::kt_stop();
    }
    d.kv.rows_end(c, cf, &call)?;
    let rows = match want {
        Want::None => return c.sync(),
        Want::Last => {
            logits.clear();
            1
        }
        Want::All => k,
    };
    let from = logits.len();
    logits.resize(from + rows * vocab, 0.0);
    unsafe { cu::memcpy_dtoh_async(&mut logits[from..], d.logits.ptr, c.stream).map_err(derr)? };
    c.sync()
}

fn make_big(m: &Dory2, d: &Dev) -> Res<Big> {
    let (cf, g) = (&m.cfg, &m.g);
    let sizes = |l: &LayerD| -> usize {
        let of = |m: &[Arc<DevMat>]| m.iter().map(|m| m.rows * m.cols).max().unwrap_or(0);
        match &l.mix {
            MixD::Gdp(w) => of(&w.mats),
            MixD::Attn(w) => of(&w.mats),
            MixD::Mlp(w) => of(&w.mats),
        }
    };
    let wmax = d.layers.iter().map(sizes).max().unwrap_or(0).max(cf.hidden * cf.hidden);
    let h2 = |n: usize| Buf::new(BIG * n * 2);
    let f4 = |n: usize| Buf::new(BIG * n * 4);
    Ok(Big {
        xh: h2(cf.hidden)?,
        r: f4(m.rank)?,
        rh: h2(m.rank)?,
        zh: h2(g.vd().max(cf.nh * cf.hd))?,
        yu: f4(cf.ffn)?,
        mh: h2(cf.ffn)?,
        mix: f4(g.conv())?,
        y: f4(g.vd())?,
        wd: Buf::new(wmax * 2)?,
    })
}

/// A prompt chunk of up to BIG rows by GEMMs: each weight expanded to f16 once for the chunk.
fn run_big(c: &Ctx, d: &mut Dev, m: &Dory2, ids: &[u32], pos: usize, loops: usize) -> Res<()> {
    let (cf, g) = (&m.cfg, &m.g);
    let b = ids.len();
    let (hidden, nh, nk, hd) = (cf.hidden, cf.nh, cf.nk, cf.hd);
    let per_loop = cf.kv == KvMode::PerLoop;
    d.kv.prepare(c, cf, &d.att, m.o1.is_some(), pos, b, loops)?;
    if d.big.is_none() {
        d.big = Some(make_big(m, d)?);
    }
    let call = d.kv.big_begin(c, cf, 0, pos, b)?;
    let kt = std::env::var("CMF_DORY_KT_AT").ok().and_then(|v| v.parse::<usize>().ok()).is_some_and(|p| p >= pos && p < pos + b);
    if kt {
        super::super::kt_start();
    }
    let (bg, kv, fx, ld) = (d.big.as_ref().unwrap(), &d.kv, &d.fx, &d.loops[&loops]);
    let hfx = &*kv.hfx;
    let (nul, eps) = (0u64, m.eps);
    let (b_i, nh_i, nk_i) = (b as i32, nh as i32, nk as i32);
    let threads = row_threads(hidden);
    unsafe { cu::memcpy_htod_async(d.h.ptr, &embed(m, ids), c.stream).map_err(derr)? };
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
        let (o, gate) = pending.take().map_or((nul, nul), |g| (d.o.ptr, g));
        let (cr, xh) = if keep { (d.c.ptr, bg.xh.ptr) } else { (nul, bg.xh.ptr) };
        unsafe { c.launch(fx.norm, (b as u32, 1), threads, 0, kargs!(d.h.ptr, o, gate, a, bt, cr, nul, nul, xh, eps)) }
    };
    let layer = |li: usize, pass: usize| -> Res<()> {
        let l = &d.layers[li];
        let looped = m.recurrent(li);
        let pass = if looped { pass } else { 0 };
        let gate = match (ld.cond.get(&(li, pass)), &l.adapter) {
            (Some(cd), Some([down, up])) => {
                norm(cd.a.ptr, cd.b.ptr, true)?;
                mul(down, bg.xh.ptr, bg.r.ptr, 0.0)?;
                each(bg.r.ptr, cd.ag.ptr, bg.rh.ptr, m.rank, 1)?;
                mul(up, bg.rh.ptr, d.c.ptr, 1.0)?;
                each(d.c.ptr, nul, bg.xh.ptr, hidden, 2)?;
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
                let s = d.rec[w.ord][pass].ptr;
                let taps = s + (g.state() * 4) as u64;
                for (mm, y) in [(q, &d.yq), (k, &d.yk), (v, &d.yv), (z, &d.yz)] {
                    mul(mm, bg.xh.ptr, y.ptr, 0.0)?;
                }
                let na = g.hv * (1 + g.m);
                unsafe {
                    c.gemm(true, false, na, b, hidden, 1.0, w.abh.ptr, hidden, bg.xh.ptr, hidden, 0.0, d.ab.ptr, na, Gemm::Half)?;
                    c.launch(fx.ab_act, ((b * na).div_ceil(256) as u32, 1), 256, 0, kargs!(d.ab.ptr, w.fac.ptr, w.dt.ptr, b_i))?;
                    c.launch(fx.taps, ((b * g.conv() / 64).div_ceil(8) as u32, 1), 256, 0, kargs!(d.yq.ptr, d.yk.ptr, d.yv.ptr, w.conv.ptr, taps, bg.mix.ptr, b_i))?;
                    c.launch(fx.scan, ((g.hv / 3) as u32, 1), 1024, 0, kargs!(bg.mix.ptr, d.ab.ptr, s, bg.y.ptr, b_i))?;
                    c.launch(fx.taps_keep, (g.conv().div_ceil(256) as u32, 1), 256, 0, kargs!(d.yq.ptr, d.yk.ptr, d.yv.ptr, taps, b_i))?;
                    c.launch(fx.gdp_out, (g.hk as u32, b as u32), 128, 0, kargs!(bg.y.ptr, d.yz.ptr, w.norm.ptr, bg.zh.ptr, eps))?;
                }
                mul(out, bg.zh.ptr, d.o.ptr, 0.0)?;
            }
            MixD::Attn(a) => {
                let [q, k, v, o] = &a.mats;
                for (mm, y) in [(q, &d.yq), (k, &d.yk), (v, &d.yv)] {
                    mul(mm, bg.xh.ptr, y.ptr, 0.0)?;
                }
                let sl = if looped && per_loop { pass } else { 0 };
                let t = kv.big_target(&call, &a.at, sl);
                let qgh = kv.big.as_ref().unwrap().qgh.ptr;
                unsafe {
                    c.launch(fx.qk, ((nh + nk) as u32, b as u32), hd as u32, 0, kargs!(d.yq.ptr, d.yk.ptr, d.yv.ptr, kv.qg.ptr, qgh, t.k, t.v, t.qtr, t.at, t.ring, nh_i, nk_i, b_i, nul, nul))?;
                }
                kv.big_attend(c, cf, &call, &a.at, sl, !looped || per_loop || pass + 1 == loops, nul, bg.zh.ptr)?;
                mul(o, bg.zh.ptr, d.o.ptr, 0.0)?;
            }
            MixD::Mlp(w) => {
                let [up, down] = &w.mats;
                mul(up, bg.xh.ptr, bg.yu.ptr, 0.0)?;
                each(bg.yu.ptr, nul, bg.mh.ptr, cf.ffn, 0)?;
                mul(down, bg.mh.ptr, d.o.ptr, 0.0)?;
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
            c.launch(fx.enter, (b as u32, 1), threads, 0, kargs!(d.h.ptr, d.o.ptr, d.input.ptr, d.state.ptr, first, s.a.ptr, s.b.ptr, s.mix.ptr, nul, nul, bg.xh.ptr, eps))?;
        }
        mul(&d.proj_m, bg.xh.ptr, d.be.ptr, 0.0)?;
        for li in cf.n_in..cf.n_in + cf.n_rec {
            layer(li, i)?;
        }
        let (gate, last) = (pending.take().ok_or("a loop without a layer")?, (i + 1 == loops) as i32);
        let n = (b * hidden) as u32;
        unsafe { c.launch(fx.leave, (n.div_ceil(256), 1), 256, 0, kargs!(d.h.ptr, d.o.ptr, gate, d.state.ptr, d.be.ptr, d.bias.ptr, d.alpha.ptr, s.exit.ptr, last, b_i))? };
    }
    // the output block's last mixer has no reader, but its attention keeps the rows
    for li in cf.n_in + cf.n_rec..d.layers.len() {
        layer(li, 0)?;
    }
    c.sync()?;
    if kt {
        super::super::kt_stop();
    }
    d.kv.big_end(c, cf, call)
}

/// A new sequence: the far fields go, the states start from nothing.
pub(crate) fn reset(id: u64) {
    DECLINED.lock().unwrap().retain(|&x| x != id);
    let Some(c) = super::super::ctx() else { return };
    let mut g = DEVICES.lock().unwrap();
    let Some(d) = g.as_mut().and_then(|g| g.get_mut(&id)) else { return };
    if c.current().is_err() {
        return;
    }
    d.kv.reset(c);
    d.mark = None;
    d.pos = 0;
}

/// Back to the mark at `n` rows. `None`: no sequence here; `Some(false)`: no such mark, or rows past it are in a far field.
pub(crate) fn rewind(id: u64, n: usize) -> Option<bool> {
    let c = super::super::ctx()?;
    let mut g = DEVICES.lock().unwrap();
    let d = g.as_mut()?.get_mut(&id)?;
    let Some((at, held)) = &d.mark else { return Some(false) };
    if *at != n || d.kv.sealed || c.current().is_err() || !held.iter().map(Vec::len).eq(d.rec.iter().map(Vec::len)) {
        return Some(false);
    }
    for (s, b) in held.iter().flatten().zip(d.rec.iter().flatten()) {
        if unsafe { cu::memcpy_dtod_async(b.ptr, s.ptr, s.bytes, c.stream) }.is_err() {
            return Some(false);
        }
    }
    d.pos = n;
    Some(true)
}

/// The position of the mark a sequence on the card holds.
pub(crate) fn mark(id: u64) -> Option<usize> {
    DEVICES.lock().unwrap().as_ref()?.get(&id)?.mark.as_ref().map(|m| m.0)
}

/// The bytes of a sequence on the card: K and V (exact rows and far fields), the recurrent states.
pub(crate) fn kv_bytes(id: u64) -> Option<(u64, u64)> {
    let c = super::super::ctx()?;
    let g = DEVICES.lock().unwrap();
    let d = g.as_ref()?.get(&id)?;
    Some((d.rec.iter().flatten().map(|b| b.bytes as u64).sum(), d.kv.bytes(c)))
}
