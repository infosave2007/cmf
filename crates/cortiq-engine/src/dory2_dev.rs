//! NVIDIA Nemotron Labs Dory 2.0 on a device that takes a list of dispatches: wgpu (`gpu_wgpu/dory2.rs`) and Metal
//! (`gpu_metal/dory2.rs`). `dory2` has the semantics; CUDA has a path of its own (`gpu_cuda/hyb/dory2.rs`).
//!
//! A forward is a recorded plan of dispatches ([`record`]) that a [`Board`] runs in one submission. The board holds
//! the weights and the working buffers once ([`Dev`]), a conversation ([`Seq`]) its K and V (f16) and its recurrent
//! states. A plan's matvecs read the rows of every conversation of the call at once; what a conversation has for
//! itself (its states, its keys) it has dispatches of its own for. So the answers of several conversations share a
//! pass (`passes`), and an answer's step takes along rows that may be taken back: the state after each goes to a slot
//! of its own, and the next call says how many stay.

use crate::dory::{KvMode, Want};
use crate::dory2::{Dory2, Mixer};
use crate::passes::{Passes, Step, Talk, Talks};
use crate::qtensor::QTensor;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) type Res<T> = Result<T, String>;

/// Rows of a pass of answers.
pub(crate) const PASS: usize = 16;
/// Rows whose scores stand side by side.
const SCORED: usize = 16;
/// Conversations of a dispatch they have together (`Board::joint`).
pub(crate) const JOINT: usize = 8;
/// `RNG` of the shaders: rows a state keeps before the taps.
const RING: usize = 12;
/// Pieces of a value sum at most, and the keys a piece has at least: a thread waits for its keys one after another.
const PIECES: usize = 64;
fn pieces(keys: usize) -> usize {
    (keys / 64).clamp(8, PIECES)
}
/// Query heads of a KV head the shaders are written for.
const REP: usize = 3;

/// What a matvec does with its products beside giving them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Fuse<B> {
    No,
    /// x times this field first, the products added to what stands there.
    Onto(B),
    /// `max(0, y)²`
    Relu2,
}
impl<B> Fuse<B> {
    pub(crate) fn kind(&self) -> Fuse<()> {
        match self {
            Fuse::No => Fuse::No,
            Fuse::Onto(_) => Fuse::Onto(()),
            Fuse::Relu2 => Fuse::Relu2,
        }
    }
}

/// A device that runs lists of dispatches. A dispatch is a kernel of `dory2.wgsl` / `dory2_msl.metal` by its name with
/// its buffers in the order of the pair list; the first of a pair is its binding in the WGSL.
pub(crate) trait Board: Copy + Send + Sync + 'static {
    type Buf: Clone + Send;
    type Mat: Send;
    type Disp: Send + Sync;
    type Kernels: Send;
    /// Recorded dispatches the device can be given.
    type Cmd: Send;
    const NAME: &'static str;
    fn talks() -> &'static Talks<Dev<Self>, Seq<Self>>;
    /// Rows of a prompt's call.
    fn chunk(self, m: &Dory2) -> usize;
    fn kernels(self, m: &Dory2) -> Res<Self::Kernels>;
    /// Zeros.
    fn buf(self, bytes: usize) -> Self::Buf;
    /// A buffer the host reads from.
    fn staging(self, bytes: usize) -> Self::Buf;
    fn size(b: &Self::Buf) -> u64;
    fn write(self, b: &Self::Buf, v: &[u8]);
    fn mat(self, t: &QTensor) -> Option<Self::Mat>;
    /// A matrix of floats for the products of a prompt's rows (`mul` past [`PASS`] rows), where the device has them.
    fn dense(self, _v: &[f32], _cols: usize) -> Option<Self::Mat> {
        None
    }
    fn disp(self, ks: &Self::Kernels, name: &'static str, pairs: &[(u32, &Self::Buf)]) -> Self::Disp;
    /// A stage of up to [`JOINT`] conversations with a row each in one dispatch, `z` the conversation: the buffers they
    /// share, and each one's own.
    fn joint(self, _ks: &Self::Kernels, _name: &'static str, _shared: &[(u32, &Self::Buf)], _own: &[Vec<(u32, &Self::Buf)>]) -> Option<Self::Disp> {
        None
    }
    /// Whether a pass of a few rows costs about what one of a single row does.
    fn few_rows(self) -> bool;
    /// `W x` for `k` rows, for every matrix of the list.
    #[allow(clippy::type_complexity)]
    fn mul(self, ks: &Self::Kernels, k: usize, x: &Self::Buf, mats: &[(&Self::Mat, &Self::Buf)]) -> Option<Vec<(Self::Disp, u32, u32)>>;
    /// `W x` for `k` rows with the step after it, where the device has that in one kernel: a dispatch of its own costs
    /// more than such a step's work.
    #[allow(clippy::type_complexity)]
    fn fused(self, _ks: &Self::Kernels, _k: usize, _x: &Self::Buf, _w: &Self::Mat, _y: &Self::Buf, _fuse: Fuse<&Self::Buf>) -> Option<Vec<(Self::Disp, u32, u32)>> {
        None
    }
    /// The attention of a conversation's rows of a prompt in one go, where the device has a kernel for it: of its place
    /// record, the queries, its K and V, to the output projection's rows.
    #[allow(clippy::type_complexity)]
    fn attend(self, _ks: &Self::Kernels, _m: &Dory2, _k: usize, _bufs: [&Self::Buf; 5]) -> Option<Vec<(Self::Disp, u32, u32)>> {
        None
    }
    /// Bytes of one buffer to another: (from, at, to, at, how many).
    fn copy(self, list: &[(&Self::Buf, u64, &Self::Buf, u64, u64)]);
    fn zero(self, list: &[&Self::Buf]);
    /// The dispatches in order, and the first bytes of a buffer into its staging: (from, staging, how many).
    #[allow(clippy::type_complexity)]
    fn cmd(self, steps: &mut dyn Iterator<Item = (&Self::Disp, [u32; 3])>, copy: Option<(&Self::Buf, &Self::Buf, u64)>) -> Res<Self::Cmd>;
    /// Gives the device a list. With `read` the numbers of the staging buffer are waited for, and `meanwhile` is what
    /// the host does until then.
    fn go(self, cmd: Self::Cmd, read: Option<(&Self::Buf, &mut [f32])>, meanwhile: &mut dyn FnMut()) -> Res<()>;
    /// Until what was submitted is done.
    fn wait(self);
}

fn store<B: Board>(b: B, v: &[f32]) -> B::Buf {
    let r = b.buf(v.len() * 4);
    b.write(&r, bytes(v));
    r
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// `k` rows in dispatches of two to `most`: (from, how many). 5 = 3 + 2 under four, no row is left alone.
pub(crate) fn split(k: usize, most: usize) -> impl Iterator<Item = (usize, usize)> {
    let parts = k.div_ceil(most).max(1);
    (0..parts).map(move |i| (i * k / parts, (i + 1) * k / parts - i * k / parts))
}

/// A shader's text for a model: its sizes as constants (`line` writes one), `//@each I SK4: text` as a copy a vec4 of a
/// key, `//@steps .. //@end` as a copy a step of the DeltaProduct.
pub(crate) fn expand(src: &str, m: &Dory2, int: impl Fn(&str, usize) -> String, float: impl Fn(&str, f32) -> String) -> String {
    let (cf, g) = (&m.cfg, &m.g);
    let (vd, kd) = (g.vd(), g.kd());
    let mut out = String::new();
    for (k, v) in [
        ("HID", cf.hidden),
        ("HID4", cf.hidden / 4),
        ("HID8", cf.hidden / 8),
        ("RANK4", m.rank / 4),
        ("FFN4", cf.ffn / 4),
        ("NH", cf.nh),
        ("NK", cf.nk),
        ("REP", REP),
        ("HD4", cf.hd / 4),
        ("HD8", cf.hd / 8),
        ("HV", g.hv),
        ("SV", g.sv),
        ("HK", g.hk),
        ("SK", g.sk),
        ("SK4", g.sk / 4),
        ("GM", g.m),
        ("VD", vd),
        ("VD4", vd / 4),
        ("KD4", kd / 4),
        ("CH4", g.conv() / 4),
        ("S4", g.state() / 4),
        ("NAB", g.hv * (1 + g.m)),
        ("GRP4", vd / g.hk / 4),
        ("RNG", RING),
        ("PCH", PIECES),
    ] {
        out += &int(k, v);
    }
    for (k, v) in [("EPS", m.eps), ("KEPS", 1e-6), ("SCALE", cf.attn_scale)] {
        out += &float(k, v);
    }
    let each = |out: &mut String, line: &str| match line.trim_start().strip_prefix("//@each I SK4: ") {
        Some(text) => (0..g.sk / 4).for_each(|i| *out += &format!("{}\n", text.replace("{I}", &i.to_string()))),
        None => *out += &format!("{line}\n"),
    };
    let mut steps: Option<Vec<&str>> = None;
    for line in src.lines() {
        match line.trim() {
            "//@steps" => steps = Some(Vec::new()),
            "//@end" => {
                let body = steps.take().unwrap_or_default();
                for j in 0..g.m {
                    body.iter().for_each(|l| each(&mut out, &l.replace("{J}", &j.to_string())));
                }
            }
            _ => match &mut steps {
                Some(b) => b.push(line),
                None => each(&mut out, line),
            },
        }
    }
    out
}

struct GdpD<B: Board> {
    q: B::Mat,
    k: B::Mat,
    v: B::Mat,
    z: B::Mat,
    out: B::Mat,
    ab: B::Buf,
    abm: Option<B::Mat>,
    fac: B::Buf,
    dt: B::Buf,
    conv: B::Buf,
    norm: B::Buf,
    ord: usize,
}

struct AttnD<B: Board> {
    q: B::Mat,
    k: B::Mat,
    v: B::Mat,
    o: B::Mat,
    ord: usize,
}

enum MixD<B: Board> {
    Gdp(Box<GdpD<B>>),
    Attn(Box<AttnD<B>>),
    Mlp(Box<[B::Mat; 2]>),
}

struct LayerD<B: Board> {
    norm: B::Buf,
    adapter: Option<[B::Mat; 2]>,
    mix: MixD<B>,
}

/// A conditioned layer in one pass: its norm's gain times `1 + γ`, β, the residual's gate, the adapter's.
struct CondD<B: Board> {
    a: B::Buf,
    b: B::Buf,
    g: B::Buf,
    ag: B::Buf,
}

struct SeamD<B: Board> {
    a: B::Buf,
    b: B::Buf,
    mix: B::Buf,
    exit: B::Buf,
}

struct LoopD<B: Board> {
    cond: HashMap<(usize, usize), CondD<B>>,
    seam: Vec<SeamD<B>>,
}

struct Scratch<B: Board> {
    h: B::Buf,
    x: B::Buf,
    o: B::Buf,
    input: B::Buf,
    state: B::Buf,
    be: B::Buf,
    ar: B::Buf,
    au: B::Buf,
    yq: B::Buf,
    yk: B::Buf,
    yv: B::Buf,
    yz: B::Buf,
    ab: B::Buf,
    mix: B::Buf,
    y: B::Buf,
    z: B::Buf,
    fu: B::Buf,
    sinv: B::Buf,
    pz: B::Buf,
    /// `[SCORED][nk][ncap]` of four scores.
    scores: B::Buf,
    ncap: usize,
    ones: B::Buf,
    zeros: B::Buf,
    /// One row for the head; the logits and their way to the host, of one row and of all.
    last: B::Buf,
    logits: [B::Buf; 2],
    logits_k: Option<[B::Buf; 2]>,
}

/// Which rows a plan is for: its loops, its conversations with their rows and the age of their buffers, whose logits.
type PlanKey = (usize, Vec<(u64, usize, u64)>, u8);

/// A dispatch whose size the position gives: the keys its longest row reads.
#[derive(Clone, Copy)]
enum Keys {
    None,
    Score,
    Sum,
}

struct PlanStep<B: Board> {
    d: B::Disp,
    x: u32,
    y: u32,
    z: u32,
    /// Its conversations in the call, and the rows of its share: `from` on, `n` of them.
    part: std::ops::Range<usize>,
    from: usize,
    n: usize,
    keys: Keys,
}

/// A list recorded before its call came: that of the call before it, at the next position.
struct Next<B: Board> {
    plan: Arc<Vec<PlanStep<B>>>,
    grids: Vec<[u32; 3]>,
    cmd: B::Cmd,
}

pub(crate) struct Dev<B: Board> {
    ks: B::Kernels,
    chunk: usize,
    layers: Vec<LayerD<B>>,
    head: B::Mat,
    proj: B::Mat,
    norm: B::Buf,
    bias: B::Buf,
    alpha: B::Buf,
    loops: HashMap<usize, Arc<LoopD<B>>>,
    s: Scratch<B>,
    plans: HashMap<PlanKey, Arc<Vec<PlanStep<B>>>>,
    next: Option<Next<B>>,
}

struct Slot<B: Board> {
    k: B::Buf,
    v: B::Buf,
    cap: usize,
}

/// One conversation on the card.
pub(crate) struct Seq<B: Board> {
    id: u64,
    /// `[attention ordinal][pass]`
    kv: Vec<Vec<Slot<B>>>,
    /// `[GDP ordinal][pass]`: `slots` states, then the ring before the taps.
    rec: Vec<Vec<B::Buf>>,
    slots: usize,
    cur: usize,
    pos: usize,
    /// Rows past `pos` read as drafts: the next call says how many stay.
    ahead: usize,
    /// Its place in the call, for all its rows and for every SCORED of them.
    u: Vec<B::Buf>,
    /// Counts the changes of its buffers: an older plan does not fit.
    epoch: u64,
    mark: Option<(usize, Vec<Vec<B::Buf>>)>,
}

/// Can this path run the file? Decided before anything moves.
fn admits(m: &Dory2) -> bool {
    let (c, g) = (&m.cfg, &m.g);
    let plain = |t: &QTensor| t.q4tp_mapped().is_some() || t.q8_2f_codes().is_some();
    c.nh == c.nk * REP
        && c.hd % 32 == 0
        && c.hidden % 64 == 0
        && c.ffn % 64 == 0
        && m.rank % 4 == 0
        && g.kc == 4
        && g.sk % 4 == 0
        && g.vd() / g.hk % 4 == 0
        && g.hv * (1 + g.m) % 32 == 0
        // the far field is not here yet
        && m.o1.is_none()
        && plain(&m.head)
        && plain(&m.seam.proj)
        && m.layers.iter().all(|l| {
            l.cond.as_ref().is_none_or(|a| plain(&a.down) && plain(&a.up))
                && match &l.mixer {
                    Mixer::Gdp(w) => [&w.q, &w.k, &w.v, &w.z, &w.out].into_iter().all(plain),
                    Mixer::Attn(w) => [&w.q, &w.k, &w.v, &w.o].into_iter().all(plain),
                    Mixer::Mlp { up, down } => plain(up) && plain(down),
                }
        })
}

fn build<B: Board>(b: B, m: &Dory2) -> Res<Dev<B>> {
    let (cf, g) = (&m.cfg, &m.g);
    let t0 = std::time::Instant::now();
    let ks = b.kernels(m)?;
    let t1 = t0.elapsed();
    let put = |t: &QTensor| -> Res<B::Mat> { b.mat(t).ok_or("a matrix the device cannot take".into()) };
    let mut layers = Vec::with_capacity(m.layers.len());
    for l in &m.layers {
        let mix = match &l.mixer {
            Mixer::Gdp(w) => {
                let ab: Vec<f32> = w.a.iter().chain(&w.b).copied().collect();
                let abm = b.dense(&ab, cf.hidden);
                let ab: Vec<u16> = ab.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
                let abw = b.buf(ab.len() * 2);
                b.write(&abw, bytes(&ab));
                MixD::Gdp(Box::new(GdpD {
                    q: put(&w.q)?,
                    k: put(&w.k)?,
                    v: put(&w.v)?,
                    z: put(&w.z)?,
                    out: put(&w.out)?,
                    ab: abw,
                    abm,
                    fac: store(b, &w.fac),
                    dt: store(b, &w.dt),
                    conv: store(b, &w.conv),
                    norm: store(b, &w.norm),
                    ord: w.ordinal,
                }))
            }
            Mixer::Attn(w) => MixD::Attn(Box::new(AttnD { q: put(&w.q)?, k: put(&w.k)?, v: put(&w.v)?, o: put(&w.o)?, ord: w.ordinal })),
            Mixer::Mlp { up, down } => MixD::Mlp(Box::new([put(up)?, put(down)?])),
        };
        let adapter = match &l.cond {
            Some(a) => Some([put(&a.down)?, put(&a.up)?]),
            None => None,
        };
        layers.push(LayerD { norm: store(b, &l.norm), adapter, mix });
    }
    let (head, proj) = (put(&m.head)?, put(&m.seam.proj)?);
    let chunk = b.chunk(m);
    let rows = |n: usize| b.buf(chunk * n * 4);
    let (qs, kvs, hidden) = (cf.nh * cf.hd, cf.nk * cf.hd, cf.hidden);
    let ncap = 1024;
    let s = Scratch {
        h: rows(hidden),
        x: rows(hidden),
        o: rows(hidden),
        input: rows(hidden),
        state: rows(hidden),
        be: rows(hidden),
        ar: rows(m.rank),
        au: rows(hidden),
        yq: rows(qs.max(g.kd())),
        yk: rows(kvs.max(g.m * g.kd())),
        yv: rows(kvs.max(g.m * g.vd())),
        yz: rows(g.vd()),
        ab: rows(g.hv * (1 + g.m)),
        mix: rows(g.conv()),
        y: rows(g.vd()),
        z: rows(g.vd().max(qs)),
        fu: rows(cf.ffn),
        sinv: rows(cf.nk * 4),
        pz: b.buf(SCORED * qs * PIECES * 4),
        scores: b.buf(SCORED * cf.nk * ncap * 16),
        ncap,
        ones: store(b, &vec![1.0; hidden]),
        zeros: store(b, &vec![0.0; hidden]),
        last: b.buf(hidden * 4),
        logits: [b.buf(cf.vocab * 4), b.staging(cf.vocab * 4)],
        logits_k: None,
    };
    b.wait();
    tracing::info!("dory2 on {}: {} layers in {:.1} s, {:.1} s of it the kernels", B::NAME, layers.len(), t0.elapsed().as_secs_f64(), t1.as_secs_f64());
    Ok(Dev {
        ks,
        chunk,
        layers,
        head,
        proj,
        norm: store(b, &m.norm),
        bias: store(b, &m.seam.bias),
        alpha: store(b, &m.seam.alpha),
        loops: HashMap::new(),
        s,
        plans: HashMap::new(),
        next: None,
    })
}

/// Bytes of one state `S`, and of the ring behind a buffer's states.
fn state_bytes(m: &Dory2) -> (u64, u64) {
    ((m.g.state() * 4) as u64, (RING * m.g.conv() * 4) as u64)
}

impl<B: Board> Seq<B> {
    fn new(b: B, m: &Dory2, id: u64, chunk: usize) -> Self {
        Self {
            id,
            kv: (0..m.attn_layers).map(|_| Vec::new()).collect(),
            rec: (0..m.gdp_layers).map(|_| Vec::new()).collect(),
            slots: 1,
            cur: 0,
            pos: 0,
            ahead: 0,
            u: (0..=chunk.div_ceil(SCORED)).map(|_| b.buf(32)).collect(),
            epoch: 0,
            mark: None,
        }
    }

    /// Room for `rows` rows of the text and `slots` states of every GDP layer and pass of `loops`.
    fn room(&mut self, b: B, m: &Dory2, loops: usize, slots: usize, rows: usize) {
        let cf = &m.cfg;
        let (sb, rb) = state_bytes(m);
        if slots > self.slots {
            for r in self.rec.iter_mut().flatten() {
                let n = b.buf((slots as u64 * sb + rb) as usize);
                b.copy(&[(r, self.cur as u64 * sb, &n, 0, sb), (r, self.slots as u64 * sb, &n, slots as u64 * sb, rb)]);
                *r = n;
            }
            (self.slots, self.cur) = (slots, 0);
            self.epoch += 1;
        }
        let kv_row = (cf.nk * cf.hd * 2) as u64;
        for (li, l) in m.layers.iter().enumerate() {
            let looped = m.recurrent(li);
            match &l.mixer {
                Mixer::Gdp(w) => {
                    while self.rec[w.ordinal].len() < if looped { loops } else { 1 } {
                        self.rec[w.ordinal].push(b.buf((self.slots as u64 * sb + rb) as usize));
                        self.epoch += 1;
                    }
                }
                Mixer::Attn(w) => {
                    let n = if looped && cf.kv == KvMode::PerLoop { loops } else { 1 };
                    for sl in 0..n {
                        let have = self.kv[w.ordinal].get(sl).map_or(0, |s| s.cap);
                        if have >= rows {
                            continue;
                        }
                        let cap = rows.max(1024).next_power_of_two();
                        let s = Slot { k: b.buf(cap * kv_row as usize), v: b.buf(cap * kv_row as usize), cap };
                        self.epoch += 1;
                        if have == 0 {
                            self.kv[w.ordinal].push(s);
                            continue;
                        }
                        let old = &mut self.kv[w.ordinal][sl];
                        let n = have as u64 * kv_row;
                        b.copy(&[(&old.k, 0, &s.k, 0, n), (&old.v, 0, &s.v, 0, n)]);
                        *old = s;
                    }
                }
                Mixer::Mlp { .. } => {}
            }
        }
    }

    /// The call goes on at `pos`: of the rows read ahead those before it stay.
    fn settle(&mut self, pos: usize) -> Res<()> {
        let n = pos.wrapping_sub(self.pos);
        let known = if self.ahead > 0 { 1..=self.ahead } else { 0..=0 };
        if !known.contains(&n) {
            return Err(format!("rows from {pos} on after {} rows", self.pos));
        }
        if self.ahead > 0 {
            self.cur = (self.cur + n) % self.slots;
            (self.pos, self.ahead) = (pos, 0);
        }
        Ok(())
    }

    /// The states one pass left are what the later passes of the same layers go on from.
    fn spread_states(&self, b: B, m: &Dory2) {
        let looped = m.layers.iter().enumerate().filter(|(li, _)| m.recurrent(*li)).filter_map(|(_, l)| if let Mixer::Gdp(w) = &l.mixer { Some(&self.rec[w.ordinal]) } else { None });
        let list: Vec<_> = looped.flat_map(|r| r[1..].iter().map(|to| (&r[0], 0, to, 0, B::size(to)))).collect();
        b.copy(&list);
    }

    /// The states as they stand become the mark at `pos`.
    fn set_mark(&mut self, b: B, m: &Dory2) {
        let (sb, rb) = state_bytes(m);
        let held = match self.mark.take() {
            Some((_, h)) if h.iter().map(Vec::len).eq(self.rec.iter().map(Vec::len)) => h,
            _ => self.rec.iter().map(|r| r.iter().map(|_| b.buf((sb + rb) as usize)).collect()).collect(),
        };
        let (cur, ring) = (self.cur as u64 * sb, self.slots as u64 * sb);
        let list: Vec<_> = held.iter().flatten().zip(self.rec.iter().flatten()).flat_map(|(d, s)| [(s, cur, d, 0, sb), (s, ring, d, sb, rb)]).collect();
        b.copy(&list);
        self.mark = Some((self.pos, held));
    }

    /// Back to the mark at `n` rows. False: no such mark.
    fn rewind(&mut self, b: B, m: &Dory2, n: usize) -> bool {
        let Some((at, held)) = &self.mark else { return false };
        if *at != n || !held.iter().map(Vec::len).eq(self.rec.iter().map(Vec::len)) {
            return false;
        }
        let (sb, rb) = state_bytes(m);
        let ring = self.slots as u64 * sb;
        let list: Vec<_> = held.iter().flatten().zip(self.rec.iter().flatten()).flat_map(|(s, d)| [(s, 0, d, 0, sb), (s, sb, d, ring, rb)]).collect();
        b.copy(&list);
        (self.cur, self.pos, self.ahead) = (0, n, 0);
        true
    }

    /// A new text: its rows are forgotten, the states start from nothing.
    fn clear(&mut self, b: B) {
        b.zero(&self.rec.iter().flatten().collect::<Vec<_>>());
        self.mark = None;
        (self.cur, self.pos, self.ahead) = (0, 0, 0);
    }
}

/// Consecutive rows of one conversation. `snap`: those after the first are drafts.
struct Part<'a, B: Board> {
    seq: &'a mut Seq<B>,
    ids: &'a [u32],
    pos: usize,
    snap: bool,
}

fn loop_tables<B: Board>(b: B, m: &Dory2, n: usize) -> LoopD<B> {
    let by = |x: &[f32], y: &[f32]| -> Vec<f32> { x.iter().zip(y).map(|(a, b)| a * b).collect() };
    let up = |v: &[f32]| store(b, v);
    let mut cond = HashMap::new();
    for (li, l) in m.layers.iter().enumerate() {
        for k in 0..if m.recurrent(li) { n } else { 1 } {
            if let Some([ga, bt, g, ag]) = m.cond_row(li, n, k) {
                cond.insert((li, k), CondD { a: up(&by(&l.norm, ga)), b: up(bt), g: up(g), ag: up(ag) });
            }
        }
    }
    let seam = (0..n)
        .map(|k| {
            let [ga, bt, mix, exit] = m.seam_row(n, k);
            SeamD { a: up(&by(&m.seam.norm, ga)), b: up(bt), mix: up(mix), exit: up(exit) }
        })
        .collect();
    LoopD { cond, seam }
}

/// The dispatches of one call.
fn record<B: Board>(b: B, d: &Dev<B>, m: &Dory2, parts: &[Part<B>], loops: usize, want: Want) -> Option<Vec<PlanStep<B>>> {
    let (cf, g, s) = (&m.cfg, &m.g, &d.s);
    let ld = &d.loops[&loops];
    let k: usize = parts.iter().map(|p| p.ids.len()).sum();
    let kx = k as u32;
    let mut out: Vec<PlanStep<B>> = Vec::with_capacity(12 * m.layers.len() * loops);
    let disp = |name: &'static str, pairs: &[(u32, &B::Buf)], x: u32, y: u32| PlanStep { d: b.disp(&d.ks, name, pairs), x, y, z: 1, part: 0..0, from: 0, n: 0, keys: Keys::None };
    let plain = |(d, x, y): (B::Disp, u32, u32)| PlanStep { d, x, y, z: 1, part: 0..0, from: 0, n: 0, keys: Keys::None };
    // W x for `k` rows
    let mul_k = |out: &mut Vec<PlanStep<B>>, k: usize, x: &B::Buf, mats: &[(&B::Mat, &B::Buf)]| -> Option<()> {
        out.extend(b.mul(&d.ks, k, x, mats)?.into_iter().map(plain));
        Some(())
    };
    let mul = |out: &mut Vec<PlanStep<B>>, x: &B::Buf, mats: &[(&B::Mat, &B::Buf)]| mul_k(out, k, x, mats);
    let by32 = |n: usize| (n as u32).div_ceil(32);
    // conversations with a row each have their stages together: a dispatch each would wait for the one before it
    let groups: Vec<_> = if parts.len() > 1 && k == parts.len() { (0..k).step_by(JOINT).map(|i| i..(i + JOINT).min(k)).collect() } else { Vec::new() };
    let joint = |name: &'static str, g: &std::ops::Range<usize>, shared: &[(u32, &B::Buf)], own: &dyn Fn(&Part<B>) -> Vec<(u32, B::Buf)>, x: u32, y: u32, keys: Keys| -> Option<PlanStep<B>> {
        let own: Vec<_> = parts[g.clone()].iter().map(own).collect();
        let own: Vec<Vec<(u32, &B::Buf)>> = own.iter().map(|l| l.iter().map(|(i, b)| (*i, b)).collect()).collect();
        Some(PlanStep { d: b.joint(&d.ks, name, shared, &own)?, x, y, z: g.len() as u32, part: g.clone(), from: 0, n: 1, keys })
    };
    let mut pending: Option<&B::Buf> = None;
    let norm = |out: &mut Vec<PlanStep<B>>, pending: &mut Option<&B::Buf>, a: &B::Buf, bt: &B::Buf| {
        out.push(match pending.take() {
            Some(g) => disp("d2_norm", &[(1, &s.h), (2, &s.o), (3, g), (4, a), (5, bt), (6, &s.x)], kx, 1),
            None => disp("d2_norm0", &[(1, &s.h), (4, a), (5, bt), (6, &s.x)], kx, 1),
        });
    };
    macro_rules! layer {
        ($li:expr, $pass:expr) => {{
            let li: usize = $li;
            let l = &d.layers[li];
            let looped = m.recurrent(li);
            let pass: usize = if looped { $pass } else { 0 };
            let gate = match (ld.cond.get(&(li, pass)), &l.adapter) {
                (Some(cd), Some([down, up])) => {
                    norm(&mut out, &mut pending, &cd.a, &cd.b);
                    mul(&mut out, &s.x, &[(down, &s.ar)])?;
                    if let Some(list) = b.fused(&d.ks, k, &s.ar, up, &s.x, Fuse::Onto(&cd.ag)) {
                        out.extend(list.into_iter().map(plain));
                    } else {
                        out.push(disp("d2_mulg", &[(7, &s.ar), (8, &cd.ag)], by32(m.rank / 4), kx));
                        mul(&mut out, &s.ar, &[(up, &s.au)])?;
                        out.push(disp("d2_add", &[(6, &s.x), (9, &s.au)], by32(cf.hidden / 4), kx));
                    }
                    &cd.g
                }
                _ => {
                    norm(&mut out, &mut pending, &l.norm, &s.zeros);
                    &s.ones
                }
            };
            match &l.mix {
                MixD::Gdp(w) => {
                    let mut mats = vec![(&w.q, &s.yq), (&w.k, &s.yk), (&w.v, &s.yv), (&w.z, &s.yz)];
                    let nab = g.hv * (1 + g.m);
                    if let (Some(ab), true) = (&w.abm, k > PASS) {
                        mats.push((ab, &s.ab));
                        mul(&mut out, &s.x, &mats)?;
                        out.push(disp("d2_abact", &[(20, &w.fac), (21, &w.dt), (22, &s.ab)], by32(nab), kx));
                    } else {
                        mul(&mut out, &s.x, &mats)?;
                        out.push(disp("d2_ab", &[(18, &s.x), (19, &w.ab), (20, &w.fac), (21, &w.dt), (22, &s.ab)], nab.div_ceil(4) as u32, kx));
                    }
                    let at = out.len();
                    for g in &groups {
                        let own = |p: &Part<B>| vec![(0, p.seq.u[0].clone()), (27, p.seq.rec[w.ord][pass].clone())];
                        let list = [
                            joint("d2_taps", g, &[(23, &s.yv), (24, &s.yk), (25, &s.yq), (26, &w.conv), (28, &s.mix)], &own, by32(m.g.conv() / 4), 1, Keys::None),
                            joint("d2_scan", g, &[(29, &s.mix), (30, &s.ab), (31, &s.y)], &own, by32(m.g.vd()), 1, Keys::None),
                        ];
                        out.extend(list.into_iter().collect::<Option<Vec<_>>>().unwrap_or_default());
                    }
                    let alone = if out.len() > at { &[] } else { parts };
                    for p in alone {
                        let rec = &p.seq.rec[w.ord][pass];
                        out.push(disp("d2_taps", &[(0, &p.seq.u[0]), (23, &s.yv), (24, &s.yk), (25, &s.yq), (26, &w.conv), (27, rec), (28, &s.mix)], by32(g.conv() / 4), 1));
                    }
                    for p in alone {
                        let rec = &p.seq.rec[w.ord][pass];
                        out.push(disp("d2_scan", &[(0, &p.seq.u[0]), (27, rec), (29, &s.mix), (30, &s.ab), (31, &s.y)], by32(g.vd()), 1));
                    }
                    out.push(disp("d2_gout", &[(32, &s.y), (33, &s.yz), (34, &w.norm), (35, &s.z)], g.hk as u32, kx));
                    mul(&mut out, &s.z, &[(&w.out, &s.o)])?;
                }
                MixD::Attn(w) => {
                    mul(&mut out, &s.x, &[(&w.q, &s.yq), (&w.k, &s.yk), (&w.v, &s.yv)])?;
                    let sl = if looped && cf.kv == KvMode::PerLoop { pass } else { 0 };
                    let at = out.len();
                    for g in &groups {
                        if parts[g.clone()].iter().any(|p| p.seq.kv[w.ord].len() <= sl) {
                            return None;
                        }
                        let own = |of: fn(&Slot<B>) -> Vec<(u32, B::Buf)>| move |p: &Part<B>| [vec![(0, p.seq.u[0].clone())], of(&p.seq.kv[w.ord][sl])].concat();
                        let (nk, by) = (cf.nk as u32, by32(cf.nk * cf.hd / 8));
                        let list = [
                            joint("d2_push", g, &[(24, &s.yk), (23, &s.yv)], &own(|s| vec![(36, s.k.clone()), (37, s.v.clone())]), by, 1, Keys::None),
                            joint("d2_score", g, &[(25, &s.yq), (39, &s.scores)], &own(|s| vec![(38, s.k.clone())]), 0, nk, Keys::Score),
                            joint("d2_soft", g, &[(39, &s.scores), (40, &s.sinv)], &own(|_| vec![]), nk, 1, Keys::None),
                            joint("d2_sum", g, &[(42, &s.scores), (43, &s.pz)], &own(|s| vec![(41, s.v.clone())]), 0, 1, Keys::Sum),
                            joint("d2_fin", g, &[(44, &s.pz), (45, &s.sinv), (35, &s.z)], &own(|_| vec![]), by32(cf.nh * cf.hd / 4), 1, Keys::None),
                        ];
                        out.extend(list.into_iter().collect::<Option<Vec<_>>>().unwrap_or_default());
                    }
                    let alone = if out.len() > at { &[] } else { parts };
                    for p in alone {
                        let slot = p.seq.kv[w.ord].get(sl)?;
                        out.push(disp("d2_push", &[(0, &p.seq.u[0]), (24, &s.yk), (23, &s.yv), (36, &slot.k), (37, &slot.v)], by32(cf.nk * cf.hd / 8), p.ids.len() as u32));
                    }
                    for (pi, p) in alone.iter().enumerate() {
                        let slot = &p.seq.kv[w.ord][sl];
                        if p.ids.len() > SCORED
                            && let Some(list) = b.attend(&d.ks, m, k, [&p.seq.u[0], &s.yq, &slot.k, &slot.v, &s.z])
                        {
                            out.extend(list.into_iter().map(plain));
                            continue;
                        }
                        for (i, from) in (0..p.ids.len()).step_by(SCORED).enumerate() {
                            let (u, n) = (&p.seq.u[1 + i], (p.ids.len() - from).min(SCORED));
                            let own = |d: PlanStep<B>, keys: Keys| PlanStep { part: pi..pi + 1, from, n, keys, z: if matches!(keys, Keys::Score) { n as u32 } else { 1 }, ..d };
                            out.push(own(disp("d2_score", &[(0, u), (25, &s.yq), (38, &slot.k), (39, &s.scores)], 0, cf.nk as u32), Keys::Score));
                            out.push(own(disp("d2_soft", &[(0, u), (39, &s.scores), (40, &s.sinv)], cf.nk as u32, n as u32), Keys::None));
                            out.push(own(disp("d2_sum", &[(0, u), (41, &slot.v), (42, &s.scores), (43, &s.pz)], 0, n as u32), Keys::Sum));
                            out.push(own(disp("d2_fin", &[(0, u), (44, &s.pz), (45, &s.sinv), (35, &s.z)], by32(cf.nh * cf.hd / 4), n as u32), Keys::None));
                        }
                    }
                    mul(&mut out, &s.z, &[(&w.o, &s.o)])?;
                }
                MixD::Mlp(w) => {
                    if let Some(list) = b.fused(&d.ks, k, &s.x, &w[0], &s.fu, Fuse::Relu2) {
                        out.extend(list.into_iter().map(plain));
                    } else {
                        mul(&mut out, &s.x, &[(&w[0], &s.fu)])?;
                        out.push(disp("d2_relu2", &[(17, &s.fu)], (cf.ffn / 4).div_ceil(64) as u32, kx));
                    }
                    mul(&mut out, &s.fu, &[(&w[1], &s.o)])?;
                }
            }
            pending = Some(gate);
        }};
    }
    for li in 0..cf.n_in {
        layer!(li, 0);
    }
    for (i, t) in ld.seam.iter().enumerate() {
        out.push(if i == 0 {
            pending.take()?;
            disp("d2_enter0", &[(1, &s.h), (2, &s.o), (10, &s.input), (11, &s.state), (6, &s.x)], by32(cf.hidden / 4), kx)
        } else {
            disp("d2_enter", &[(1, &s.h), (4, &t.a), (5, &t.b), (6, &s.x), (10, &s.input), (11, &s.state), (12, &t.mix)], kx, 1)
        });
        mul(&mut out, &s.x, &[(&d.proj, &s.be)])?;
        for li in cf.n_in..cf.n_in + cf.n_rec {
            layer!(li, i);
        }
        out.push(disp(
            "d2_leave",
            &[(1, &s.h), (2, &s.o), (3, pending.take()?), (11, &s.state), (13, &s.be), (14, &d.bias), (15, &d.alpha), (16, &t.exit)],
            by32(cf.hidden / 4),
            kx,
        ));
    }
    // nobody reads what comes after the last layer that keeps something, when no logits are wanted
    let keeps = |li: &usize| !matches!(d.layers[*li].mix, MixD::Mlp(_));
    let end = if want == Want::None { (cf.n_in + cf.n_rec..d.layers.len()).rev().find(keeps).map_or(0, |li| li + 1) } else { d.layers.len() };
    for li in cf.n_in + cf.n_rec..end {
        layer!(li, 0);
    }
    if want == Want::None {
        return Some(out);
    }
    norm(&mut out, &mut pending, &d.norm, &s.zeros);
    if want == Want::All {
        mul(&mut out, &s.x, &[(&d.head, &s.logits_k.as_ref()?[0])])?;
    } else {
        out.push(disp("d2_last", &[(0, &parts[0].seq.u[0]), (18, &s.x), (35, &s.last)], by32(cf.hidden / 4), 1));
        mul_k(&mut out, 1, &s.last, &[(&d.head, &s.logits[0])])?;
    }
    Some(out)
}

/// A call of up to a chunk of rows; the wanted rows' logits are put after `logits`.
fn run<B: Board>(b: B, d: &mut Dev<B>, m: &Dory2, parts: &mut [Part<B>], loops: usize, want: Want, logits: &mut Vec<f32>) -> Res<()> {
    let cf = &m.cfg;
    let k: usize = parts.iter().map(|p| p.ids.len()).sum();
    let mut longest = 0;
    for p in parts.iter_mut() {
        p.seq.settle(p.pos)?;
        let rows = p.pos + p.ids.len();
        p.seq.room(b, m, loops, if p.snap { p.ids.len() } else { 1 }, rows);
        longest = longest.max(rows);
    }
    if longest > d.s.ncap {
        d.s.ncap = longest.next_power_of_two();
        d.s.scores = b.buf(SCORED * cf.nk * d.s.ncap * 16);
        d.plans.clear();
    }
    if want == Want::All && d.s.logits_k.is_none() {
        let bytes = d.chunk * cf.vocab * 4;
        d.s.logits_k = Some([b.buf(bytes), b.staging(bytes)]);
    }
    d.loops.entry(loops).or_insert_with(|| Arc::new(loop_tables(b, m, loops)));
    // the records of the call
    let mut first = 0;
    for p in parts.iter() {
        let n = p.ids.len();
        let place = |from: usize, n: usize| -> [u32; 8] {
            [(first + from) as u32, n as u32, (p.pos + from) as u32, p.seq.cur as u32, p.seq.slots as u32, p.snap as u32, pieces(p.pos + from + n) as u32, d.s.ncap as u32]
        };
        b.write(&p.seq.u[0], bytes(&place(0, n)));
        for (i, from) in (0..n).step_by(SCORED).enumerate() {
            b.write(&p.seq.u[1 + i], bytes(&place(from, (n - from).min(SCORED))));
        }
        first += n;
    }
    let mut rows = vec![0f32; k * cf.hidden];
    for (&id, row) in parts.iter().flat_map(|p| p.ids).zip(rows.chunks_exact_mut(cf.hidden)) {
        if (id as usize) < m.embed.rows() {
            m.embed.row_f32(id as usize, row);
        }
    }
    b.write(&d.s.h, bytes(&rows));
    let key: PlanKey = (loops, parts.iter().map(|p| (p.seq.id, p.ids.len(), p.seq.epoch)).collect(), want as u8);
    let plan = match d.plans.get(&key) {
        Some(p) => p.clone(),
        None => {
            // plans of buffers that are no more, and more of them than a few talkers need
            d.plans.retain(|o, _| !o.1.iter().any(|x| key.1.iter().any(|y| x.0 == y.0 && x.2 != y.2)));
            if d.plans.len() > 64 {
                d.plans.clear();
            }
            let p = Arc::new(record(b, d, m, parts, loops, want).ok_or("a matvec the device has no kernel for")?);
            d.plans.insert(key, p.clone());
            p
        }
    };
    let from = logits.len();
    let read = match want {
        Want::None => None,
        Want::Last => Some((&d.s.logits, 1)),
        Want::All => d.s.logits_k.as_ref().map(|l| (l, k)),
    };
    logits.resize(from + read.map_or(0, |r| r.1) * cf.vocab, 0.0);
    // as many keys as the longest row has: the plan outlives a position, `ahead` rows on. The workgroups of the scores
    // by eights, so that a list recorded ahead fits most calls: a key past a row's own is none of its business
    let grids = |ahead: usize| -> Vec<[u32; 3]> {
        plan.iter()
            .map(|st| {
                let keys = parts[st.part.clone()].iter().map(|p| p.pos + ahead + st.from + st.n).max().unwrap_or(0);
                let x = match st.keys {
                    Keys::None => st.x,
                    Keys::Score => (keys as u32).div_ceil(256) * 8,
                    Keys::Sum => ((cf.nk * pieces(keys) * cf.hd / 8) as u32).div_ceil(32),
                };
                [x, st.y, st.z]
            })
            .collect()
    };
    let cmd = |grids: &[[u32; 3]]| b.cmd(&mut plan.iter().map(|s| &s.d).zip(grids.iter().copied()), read.map(|(l, k)| (&l[0], &l[1], (k * cf.vocab * 4) as u64)));
    let now = grids(0);
    let list = match d.next.take() {
        Some(n) if Arc::ptr_eq(&n.plan, &plan) && n.grids == now => n.cmd,
        _ => cmd(&now)?,
    };
    // an answer's next step is most often this one a row on: its list is recorded while the device works on this one
    let mut next = None;
    b.go(list, read.map(|(l, _)| (&l[1], &mut logits[from..])), &mut || {
        let g = grids(1);
        next = cmd(&g).ok().map(|cmd| Next { plan: plan.clone(), grids: g, cmd });
    })?;
    d.next = next;
    for p in parts.iter_mut() {
        if p.snap {
            p.seq.ahead = p.ids.len();
        } else {
            p.seq.pos = p.pos + p.ids.len();
        }
    }
    Ok(())
}

/// The steps of several conversations in one pass.
fn pass<B: Board>(b: B, d: &mut Dev<B>, m: &Dory2, steps: &[Step<Seq<B>>]) -> Res<Vec<f32>> {
    let mut seqs: Vec<_> = steps.iter().map(|s| s.seq.lock().unwrap()).collect();
    let mut parts: Vec<Part<B>> = seqs.iter_mut().zip(steps).map(|(q, s)| Part { seq: q, ids: &s.ids, pos: s.pos, snap: s.snap }).collect();
    let mut out = Vec::new();
    run(b, d, m, &mut parts, steps[0].loops, Want::All, &mut out)?;
    Ok(out)
}

/// `true` when this forward ran on the device (`gpu::dory2_forward`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward<B: Board>(b: B, id: u64, m: &Dory2, ids: &[u32], pos0: usize, loops: usize, want: Want, mark: Option<usize>, drafts: bool, logits: &mut Vec<f32>) -> bool {
    let talks = B::talks();
    if !admits(m) || talks.declined(id) {
        return false;
    }
    let r = (|| -> Res<()> {
        let uid = m.head.mapped().ok_or("a head that is not in the file")?.0.uid();
        let t = talks.open(id, uid, || Passes::new(if b.few_rows() { PASS.min(b.chunk(m)) } else { 1 }, m.cfg.vocab), || build(b, m), |d| Ok(Seq::new(b, m, id, d.chunk)))?;
        if drafts || (ids.len() == 1 && want == Want::Last && mark.is_none()) {
            let step = Step { id, seq: t.seq.clone(), ids: ids.to_vec(), pos: pos0, loops, snap: drafts };
            *logits = t.card.passes.step(step, &t.card.dev, |d, s| pass(b, d, m, s))?;
            return Ok(());
        }
        prompt(b, &t, m, id, ids, pos0, loops, want, mark, logits)
    })();
    if let Err(e) = &r {
        tracing::warn!("dory2 on {}: {e}; the host runs this sequence", B::NAME);
        talks.decline(id);
        drop_talk::<B>(id);
    }
    r.is_ok()
}

#[allow(clippy::too_many_arguments)]
fn prompt<B: Board>(b: B, t: &Talk<Dev<B>, Seq<B>>, m: &Dory2, id: u64, ids: &[u32], pos0: usize, loops: usize, want: Want, mark: Option<usize>, logits: &mut Vec<f32>) -> Res<()> {
    let mut seq = t.seq.lock().unwrap();
    let seq = &mut *seq;
    if pos0 == 0 {
        seq.clear(b);
    }
    seq.settle(pos0)?;
    logits.clear();
    let quick = m.quick_rows(ids.len(), loops, want);
    seq.room(b, m, loops, 1, pos0);
    let mut at = 0;
    while at < ids.len() {
        let pos = pos0 + at;
        if mark == Some(pos) {
            seq.room(b, m, loops, 1, pos);
            seq.set_mark(b, m);
        }
        let mut d = t.card.dev.lock().unwrap();
        // the answers of others wait for a chunk: a shorter one while there are any
        let most = if t.card.passes.others(id) > 0 { (d.chunk / 4).clamp(d.chunk.min(32), d.chunk) } else { d.chunk };
        let mut k = (ids.len() - at).min(most);
        if let Some(p) = mark.filter(|&p| p > pos && p < pos + k) {
            k = p - pos;
        }
        let lp = if at < quick { 1 } else { loops };
        if at < quick {
            k = k.min(quick - at);
        }
        let w = if at + k == ids.len() || want == Want::All { want } else { Want::None };
        run(b, &mut d, m, &mut [Part { seq, ids: &ids[at..at + k], pos, snap: false }], lp, w, logits)?;
        if lp < loops {
            seq.spread_states(b, m);
        }
        // the others' answers get their pass between two chunks
        let wait = || {
            b.wait();
            Ok(())
        };
        t.card.passes.between(id, wait, |s| pass(b, &mut d, m, s))?;
        at += k;
    }
    Ok(())
}

/// A new text: the states start from nothing with its first rows.
pub(crate) fn reset<B: Board>(id: u64) {
    B::talks().forgive(id);
    if let Some(t) = B::talks().get(id) {
        let mut s = t.seq.lock().unwrap();
        s.mark = None;
        (s.cur, s.pos, s.ahead) = (0, 0, 0);
    }
}

/// The conversation leaves the device, with everything it holds there.
pub(crate) fn drop_talk<B: Board>(id: u64) {
    if let Some(t) = B::talks().remove(id) {
        // called while a panic unwinds too: a poisoned lock is no reason to abort
        let mut d = t.card.dev.lock().unwrap_or_else(|e| e.into_inner());
        d.next = None;
        d.plans.retain(|k, _| k.1.iter().all(|x| x.0 != id));
    }
}

/// Back to the mark at `n` rows; false: this text cannot go on from there.
pub(crate) fn rewind<B: Board>(b: B, id: u64, m: &Dory2, n: usize) -> bool {
    B::talks().get(id).is_some_and(|t| t.seq.lock().unwrap().rewind(b, m, n))
}

/// The position of the mark a sequence on the device holds.
pub(crate) fn mark<B: Board>(id: u64) -> Option<usize> {
    B::talks().get(id)?.seq.lock().unwrap().mark.as_ref().map(|m| m.0)
}

pub(crate) fn others<B: Board>(id: u64) -> usize {
    B::talks().get(id).map_or(0, |t| t.card.passes.others(id))
}

pub(crate) fn on_card<B: Board>(id: u64) -> bool {
    B::talks().get(id).is_some()
}

/// The bytes of a sequence on the device: the recurrent states, K and V.
pub(crate) fn kv_bytes<B: Board>(id: u64) -> Option<(u64, u64)> {
    let t = B::talks().get(id)?;
    let s = t.seq.lock().unwrap();
    let marks = s.mark.iter().flat_map(|m| m.1.iter().flatten());
    Some((s.rec.iter().flatten().chain(marks).map(B::size).sum(), s.kv.iter().flatten().map(|s| B::size(&s.k) + B::size(&s.v)).sum()))
}

/// Whether an answer's step may take guessed rows along.
pub(crate) fn drafts<B: Board>(b: B, id: u64) -> bool {
    b.few_rows() && on_card::<B>(id)
}
