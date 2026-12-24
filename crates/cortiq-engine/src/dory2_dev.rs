//! NVIDIA Nemotron Labs Dory 2.0 on a device that takes a list of dispatches: wgpu (`gpu_wgpu/dory2.rs`) and Metal
//! (`gpu_metal/dory2.rs`). `dory2` has the semantics; CUDA has a path of its own (`gpu_cuda/hyb/dory2.rs`).
//!
//! A forward is a recorded plan of dispatches ([`record`]) that a [`Board`] runs in one submission. The board holds
//! the weights and the working buffers once ([`Dev`]), a conversation ([`Seq`]) its K and V (f16) and its recurrent
//! states. A plan's matvecs read the rows of every conversation of the call at once; what a conversation has for
//! itself (its states, its keys) it has dispatches of its own for. So the answers of several conversations share a
//! pass (`passes`), and an answer's step takes along rows that may be taken back: the state after each goes to a slot
//! of its own, and the next call says how many stay.
//!
//! A turbo file's conversation past `DoryO1::seal` rows is sealed ([`seal`]): K and V become a ring of the last rows
//! behind the ones kept for good, and what leaves the ring goes to a far field of [`MARKS`] landmarks a KV head
//! (`nystrom`). From then on its memory and the time of a step do not grow.

use crate::dory::{KvMode, QT_STRIDE, Want};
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
/// Landmarks of a far field.
const MARKS: usize = 32;
/// Rows a sealed ring has beyond its window: a call writes that many before the ones they replace are asked for.
const SLACK: usize = 512;
/// Bytes of a place record (`Pt` of the shaders). Boards give a buffer of this size as a uniform.
pub(crate) const PLACE: usize = 64;

/// vec4s of a KV head's far field: `(whole, query landmarks at, value sums at, inverse at, exponents at, masses at)`,
/// the key landmarks first.
fn far_words(hd: usize) -> (usize, usize, usize, usize, usize, usize) {
    let (keys, rep) = (MARKS * hd / 4, REP * MARKS * hd / 4);
    let (fq, ft, fm) = (keys, keys + rep, keys + 2 * rep);
    let fx = fm + MARKS * MARKS;
    (fx + 2 * MARKS, fq, ft, fm, fx, fx + MARKS)
}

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
    /// Where the word `e` (eight f16) of a row's key stands in K, for `nk` KV heads of `hd8` words.
    fn key_word(row: usize, kh: usize, e: usize, nk: usize, hd8: usize) -> usize {
        (row * nk + kh) * hd8 + e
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
/// key, `//@steps .. //@end` as a copy a step of the DeltaProduct, `//@twice .. //@end` as a copy without the lines
/// behind `//@far ` and one with them, `{F}` in its name.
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
        ("MK", MARKS),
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
    let mut block: Option<(bool, Vec<&str>)> = None;
    for line in src.lines() {
        match line.trim() {
            "//@steps" => block = Some((false, Vec::new())),
            "//@twice" => block = Some((true, Vec::new())),
            "//@end" => match block.take() {
                Some((true, body)) => {
                    for far in [false, true] {
                        for l in &body {
                            match l.trim_start().strip_prefix("//@far ") {
                                Some(_) if !far => {}
                                Some(l) => each(&mut out, l),
                                None => each(&mut out, &l.replace("{F}", if far { "f" } else { "" })),
                            }
                        }
                    }
                }
                Some((false, body)) => (0..g.m).for_each(|j| body.iter().for_each(|l| each(&mut out, &l.replace("{J}", &j.to_string())))),
                None => {}
            },
            _ => match &mut block {
                Some((_, b)) => b.push(line),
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
    /// What the landmarks weigh, `[SCORED][nk][2][MARKS]`.
    fg: B::Buf,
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
    /// One in [`QT_STRIDE`] of its queries, for a seal to come.
    qt: Option<B::Buf>,
    /// The far field of a sealed conversation.
    far: Option<B::Buf>,
}

/// What a conversation goes back to when its next turn leaves out what it had thought.
struct Mark<B: Board> {
    pos: usize,
    /// The recurrent states of `Seq::rec`.
    rec: Vec<Vec<B::Buf>>,
    /// A sealed one's K, V and far field, slot by slot, and where their rows stand.
    kv: Option<(Ring, Vec<[B::Buf; 3]>)>,
}

/// Where a sealed conversation's rows stand in K and V: `ns` for good, behind them `cap` in turns, of which the first
/// had the position `base`. The window of `w` rows begins at position `from`; what was before it is in the far field.
#[derive(Clone, Copy)]
struct Ring {
    ns: usize,
    cap: usize,
    base: usize,
    w: usize,
    from: usize,
}

/// One conversation on the card.
pub(crate) struct Seq<B: Board> {
    id: u64,
    /// `[attention ordinal][pass]`
    kv: Vec<Vec<Slot<B>>>,
    ring: Option<Ring>,
    /// A seal did not work out: the rows stay as they are.
    whole: bool,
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
    mark: Option<Mark<B>>,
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
        fg: b.buf(SCORED * cf.nk * 2 * MARKS * 16),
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
            ring: None,
            whole: false,
            rec: (0..m.gdp_layers).map(|_| Vec::new()).collect(),
            slots: 1,
            cur: 0,
            pos: 0,
            ahead: 0,
            u: (0..=chunk.div_ceil(SCORED)).map(|_| b.buf(PLACE)).collect(),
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
        let trace = m.o1.is_some() && !self.whole;
        let qt_row = (cf.nh * cf.hd * 2) as u64;
        for (li, l) in m.layers.iter().enumerate() {
            let looped = m.recurrent(li);
            match &l.mixer {
                Mixer::Gdp(w) => {
                    while self.rec[w.ordinal].len() < if looped { loops } else { 1 } {
                        self.rec[w.ordinal].push(b.buf((self.slots as u64 * sb + rb) as usize));
                        self.epoch += 1;
                    }
                }
                Mixer::Attn(_) if self.ring.is_some() => {}
                Mixer::Attn(w) => {
                    let n = if looped && cf.kv == KvMode::PerLoop { loops } else { 1 };
                    for sl in 0..n {
                        let have = self.kv[w.ordinal].get(sl).map_or(0, |s| s.cap);
                        if have >= rows {
                            continue;
                        }
                        // rows that will be sealed have no use for room to grow
                        let cap = match m.o1.filter(|_| trace) {
                            Some(o) => rows.next_multiple_of(1024).max(rows.max(1024).next_power_of_two().min(o.seal + 32)),
                            None => rows.max(1024).next_power_of_two(),
                        };
                        let cap = cap.next_multiple_of(32);
                        let qt = trace.then(|| b.buf(cap.div_ceil(QT_STRIDE) * qt_row as usize));
                        let s = Slot { k: b.buf(cap * kv_row as usize), v: b.buf(cap * kv_row as usize), cap, qt, far: None };
                        self.epoch += 1;
                        if have == 0 {
                            self.kv[w.ordinal].push(s);
                            continue;
                        }
                        let old = &mut self.kv[w.ordinal][sl];
                        let n = have as u64 * kv_row;
                        b.copy(&[(&old.k, 0, &s.k, 0, n), (&old.v, 0, &s.v, 0, n)]);
                        if let (Some(from), Some(to)) = (&old.qt, &s.qt) {
                            b.copy(&[(from, 0, to, 0, B::size(from))]);
                        }
                        *old = s;
                    }
                }
                Mixer::Mlp { .. } => {}
            }
        }
    }

    /// The keys a row looks through that ends at `end`.
    fn keys(&self, end: usize) -> usize {
        self.ring.map_or(end, |r| r.ns + (end - r.base).min(r.cap))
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
        let (held, kv) = self.mark.take().map_or((Vec::new(), None), |m| (m.rec, m.kv));
        let held: Vec<Vec<B::Buf>> = match held {
            h if h.iter().map(Vec::len).eq(self.rec.iter().map(Vec::len)) => h,
            _ => self.rec.iter().map(|r| r.iter().map(|_| b.buf((sb + rb) as usize)).collect()).collect(),
        };
        let (cur, ring) = (self.cur as u64 * sb, self.slots as u64 * sb);
        let mut list: Vec<_> = held.iter().flatten().zip(self.rec.iter().flatten()).flat_map(|(d, s)| [(s, cur, d, 0, sb), (s, ring, d, sb, rb)]).collect();
        // the far field does not give a row back: a sealed conversation's rows are copied
        let now = self.sealed();
        let kv = self.ring.map(|r| match kv {
            Some((_, old)) if old.len() == now.len() => (r, old),
            _ => (r, now.iter().map(|s| s.map(|x| b.buf(B::size(x) as usize))).collect()),
        });
        if let Some((_, to)) = &kv {
            list.extend(now.iter().flatten().zip(to.iter().flatten()).map(|(&s, d)| (s, 0, d, 0, B::size(s))));
        }
        b.copy(&list);
        self.mark = Some(Mark { pos: self.pos, rec: held, kv });
    }

    /// K, V and the far field of every slot of a sealed conversation.
    fn sealed(&self) -> Vec<[&B::Buf; 3]> {
        self.kv.iter().flatten().filter_map(|s| Some([&s.k, &s.v, s.far.as_ref()?])).collect()
    }

    /// Back to the mark at `n` rows. False: no such mark.
    fn rewind(&mut self, b: B, m: &Dory2, n: usize) -> bool {
        let Some(Mark { pos, rec: held, kv }) = &self.mark else { return false };
        if *pos != n || self.ring.is_some() != kv.is_some() || !held.iter().map(Vec::len).eq(self.rec.iter().map(Vec::len)) {
            return false;
        }
        let (sb, rb) = state_bytes(m);
        let ring = self.slots as u64 * sb;
        let mut list: Vec<_> = held.iter().flatten().zip(self.rec.iter().flatten()).flat_map(|(s, d)| [(s, 0, d, 0, sb), (s, sb, d, ring, rb)]).collect();
        if let Some((_, from)) = kv {
            list.extend(from.iter().flatten().zip(self.sealed().into_iter().flatten()).map(|(s, d)| (s, 0, d, 0, B::size(s))));
        }
        b.copy(&list);
        self.ring = kv.as_ref().map(|k| k.0);
        (self.cur, self.pos, self.ahead) = (0, n, 0);
        true
    }

    /// A new text: its rows are forgotten, the states start from nothing.
    fn clear(&mut self, b: B) {
        b.zero(&self.rec.iter().flatten().collect::<Vec<_>>());
        if self.ring.take().is_some() {
            self.kv.iter_mut().for_each(Vec::clear);
            self.epoch += 1;
        }
        self.whole = false;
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
    let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
    if parts.len() > 1 && k == parts.len() {
        // sealed ones and others apart
        let mut at = 0;
        for alike in parts.chunk_by(|a, b| a.seq.ring.is_some() == b.seq.ring.is_some()) {
            groups.extend((0..alike.len()).step_by(JOINT).map(|i| at + i..at + (i + JOINT).min(alike.len())));
            at += alike.len();
        }
    }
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
                        let sealed = parts[g.start].seq.ring.is_some();
                        let far = |s: &Slot<B>| s.far.iter().map(|f| (54, f.clone())).collect::<Vec<_>>();
                        let mut list = Vec::new();
                        if sealed && (pass == 0 || sl > 0) {
                            let of = |s: &Slot<B>| s.far.iter().flat_map(|f| [(38, s.k.clone()), (41, s.v.clone()), (52, f.clone())]).collect();
                            list.push(joint("d2_evict", g, &[], &own(of), nk * MARKS as u32, 1, Keys::None));
                        }
                        if parts[g.clone()].iter().all(|p| p.seq.kv[w.ord][sl].qt.is_some()) {
                            let of = |s: &Slot<B>| s.qt.iter().map(|q| (55, q.clone())).collect();
                            list.push(joint("d2_qtr", g, &[(25, &s.yq)], &own(of), by32(cf.nh * cf.hd / 8), 1, Keys::None));
                        }
                        list.extend([
                            joint("d2_push", g, &[(24, &s.yk), (23, &s.yv)], &own(|s| vec![(36, s.k.clone()), (37, s.v.clone())]), by, 1, Keys::None),
                            joint("d2_score", g, &[(25, &s.yq), (39, &s.scores)], &own(|s| vec![(38, s.k.clone())]), 0, nk, Keys::Score),
                        ]);
                        let by = by32(cf.nh * cf.hd / 4);
                        let sum = joint("d2_sum", g, &[(42, &s.scores), (43, &s.pz)], &own(|s| vec![(41, s.v.clone())]), 0, 1, Keys::Sum);
                        list.extend(if sealed {
                            vec![
                                joint("d2_far", g, &[(25, &s.yq), (53, &s.fg)], &own(far), nk, 1, Keys::None),
                                joint("d2_softf", g, &[(39, &s.scores), (40, &s.sinv), (53, &s.fg)], &own(far), nk, 1, Keys::None),
                                sum,
                                joint("d2_finf", g, &[(44, &s.pz), (45, &s.sinv), (35, &s.z), (53, &s.fg)], &own(far), by, 1, Keys::None),
                            ]
                        } else {
                            vec![
                                joint("d2_soft", g, &[(39, &s.scores), (40, &s.sinv)], &own(|_| vec![]), nk, 1, Keys::None),
                                sum,
                                joint("d2_fin", g, &[(44, &s.pz), (45, &s.sinv), (35, &s.z)], &own(|_| vec![]), by, 1, Keys::None),
                            ]
                        });
                        out.extend(list.into_iter().collect::<Option<Vec<_>>>().unwrap_or_default());
                    }
                    let alone = if out.len() > at { &[] } else { parts };
                    for p in alone {
                        let slot = p.seq.kv[w.ord].get(sl)?;
                        if let Some(far) = slot.far.as_ref().filter(|_| pass == 0 || sl > 0) {
                            out.push(disp("d2_evict", &[(0, &p.seq.u[0]), (38, &slot.k), (41, &slot.v), (52, far)], (cf.nk * MARKS) as u32, 1));
                        }
                        if let Some(qt) = &slot.qt {
                            out.push(disp("d2_qtr", &[(0, &p.seq.u[0]), (25, &s.yq), (55, qt)], by32(cf.nh * cf.hd / 8), p.ids.len().div_ceil(QT_STRIDE) as u32));
                        }
                        out.push(disp("d2_push", &[(0, &p.seq.u[0]), (24, &s.yk), (23, &s.yv), (36, &slot.k), (37, &slot.v)], by32(cf.nk * cf.hd / 8), p.ids.len() as u32));
                    }
                    for (pi, p) in alone.iter().enumerate() {
                        let slot = &p.seq.kv[w.ord][sl];
                        if p.ids.len() > SCORED
                            && slot.far.is_none()
                            && let Some(list) = b.attend(&d.ks, m, k, [&p.seq.u[0], &s.yq, &slot.k, &slot.v, &s.z])
                        {
                            out.extend(list.into_iter().map(plain));
                            continue;
                        }
                        for (i, from) in (0..p.ids.len()).step_by(SCORED).enumerate() {
                            let (u, n) = (&p.seq.u[1 + i], (p.ids.len() - from).min(SCORED));
                            let own = |d: PlanStep<B>, keys: Keys| PlanStep { part: pi..pi + 1, from, n, keys, z: if matches!(keys, Keys::Score) { n as u32 } else { 1 }, ..d };
                            out.push(own(disp("d2_score", &[(0, u), (25, &s.yq), (38, &slot.k), (39, &s.scores)], 0, cf.nk as u32), Keys::Score));
                            let sum = own(disp("d2_sum", &[(0, u), (41, &slot.v), (42, &s.scores), (43, &s.pz)], 0, n as u32), Keys::Sum);
                            let (nk, by, ny) = (cf.nk as u32, by32(cf.nh * cf.hd / 4), n as u32);
                            if let Some(far) = &slot.far {
                                out.push(disp("d2_far", &[(0, u), (25, &s.yq), (53, &s.fg), (54, far)], nk, ny));
                                out.push(disp("d2_softf", &[(0, u), (39, &s.scores), (40, &s.sinv), (53, &s.fg), (54, far)], nk, ny));
                                out.push(sum);
                                out.push(disp("d2_finf", &[(0, u), (44, &s.pz), (45, &s.sinv), (35, &s.z), (53, &s.fg), (54, far)], by, ny));
                            } else {
                                out.push(disp("d2_soft", &[(0, u), (39, &s.scores), (40, &s.sinv)], nk, ny));
                                out.push(sum);
                                out.push(disp("d2_fin", &[(0, u), (44, &s.pz), (45, &s.sinv), (35, &s.z)], by, ny));
                            }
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
        if p.seq.ring.is_some_and(|_| p.ids.len() > SLACK) {
            return Err(format!("{} rows for a sealed conversation", p.ids.len()));
        }
        longest = longest.max(p.seq.keys(rows));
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
        // the first row of the call sees a whole window; what that leaves out goes to the far field
        let [ns, ring, base, ev, gone] = p.seq.ring.map_or([0; 5], |r| {
            let from = (p.pos + 1).saturating_sub(r.w).max(r.from);
            [r.ns, r.cap, r.base, from, from - r.from]
        });
        let place = |from: usize, n: usize| -> [u32; PLACE / 4] {
            let keys = p.seq.keys(p.pos + from + n);
            [first + from, n, p.pos + from, p.seq.cur, p.seq.slots, p.snap as usize, pieces(keys), d.s.ncap, ns, ring, base, ev, gone, 0, 0, 0].map(|x| x as u32)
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
                let keys = parts[st.part.clone()].iter().map(|p| p.seq.keys(p.pos + ahead + st.from + st.n)).max().unwrap_or(0);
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
        if let Some(r) = &mut p.seq.ring {
            r.from = (p.pos + 1).saturating_sub(r.w).max(r.from);
        }
        if p.snap {
            p.seq.ahead = p.ids.len();
        } else {
            p.seq.pos = p.pos + p.ids.len();
        }
    }
    Ok(())
}

/// The first `n` words of eight f16 of a buffer.
fn pull<B: Board>(b: B, staging: &B::Buf, from: &B::Buf, n: usize) -> Res<Vec<[u16; 8]>> {
    let mut out = vec![[0u16; 8]; n];
    let cmd = b.cmd(&mut std::iter::empty(), Some((from, staging, n as u64 * 16)))?;
    // SAFETY: the same bytes; every pattern of them is a number of either type, and [u16; 8] is aligned for one of them
    let (head, all, tail) = unsafe { out.align_to_mut::<f32>() };
    if !head.is_empty() || !tail.is_empty() {
        return Err("a buffer off its words".into());
    }
    b.go(cmd, Some((staging, all)), &mut || {})?;
    Ok(out)
}

/// The far field of a conversation that has the rows for it: its K and V shrink to a ring of the last ones behind the
/// sinks and the ones the far field would lose (`pick_rows_by`). Where that does not work out all rows stay.
fn seal<B: Board>(b: B, d: &mut Dev<B>, m: &Dory2, seq: &mut Seq<B>) {
    let Some(o1) = m.o1.filter(|o| seq.ring.is_none() && !seq.whole && seq.ahead == 0 && seq.pos >= o.seal) else { return };
    b.wait();
    let t0 = std::time::Instant::now();
    match seal_(b, m, seq, o1) {
        Ok(kept) => {
            d.next = None;
            d.plans.retain(|k, _| k.1.iter().all(|x| x.0 != seq.id));
            // the scores of a long prompt's keys had more room than anyone needs now
            let keys = seq.ring.map_or(0, |r| r.ns + r.cap).next_power_of_two();
            if d.s.ncap > 2 * keys {
                d.s.ncap = keys;
                d.s.scores = b.buf(SCORED * m.cfg.nk * keys * 16);
                d.plans.clear();
            }
            tracing::info!("dory2 on {}: far field over {} rows, {kept} kept exact, in {:.2} s", B::NAME, seq.pos, t0.elapsed().as_secs_f64());
        }
        Err(e) => {
            tracing::warn!("dory2 on {}: no far field ({e}), the rows stay exact", B::NAME);
            seq.whole = true;
        }
    }
}

fn seal_<B: Board>(b: B, m: &Dory2, seq: &mut Seq<B>, o1: crate::dory::DoryO1) -> Res<usize> {
    let (cf, rows) = (&m.cfg, seq.pos);
    let (nh, nk, hd8) = (cf.nh, cf.nk, cf.hd / 8);
    if o1.m != MARKS || cf.hd != 128 || rows < o1.w + o1.sink + 8 * MARKS {
        return Err(format!("{} landmarks and a window of {} for {rows} rows", o1.m, o1.w));
    }
    // every slot's rows on the host, as they are
    let traced = rows.div_ceil(QT_STRIDE);
    let kv_words = rows.next_multiple_of(32) * nk * hd8;
    let staging = b.staging(kv_words.max(traced * nh * hd8) * 16);
    let mut held = Vec::new();
    for (ord, sl, s) in seq.kv.iter().enumerate().flat_map(|(o, l)| l.iter().enumerate().map(move |(i, s)| (o, i, s))) {
        let qt = s.qt.as_ref().ok_or("a slot without its queries")?;
        held.push((ord, sl, pull(b, &staging, &s.k, kv_words)?, pull(b, &staging, &s.v, rows * nk * hd8)?, pull(b, &staging, qt, traced * nh * hd8)?));
    }
    drop(staging);
    // one row of a head
    let wide = |out: &mut [f32], word: &dyn Fn(usize) -> [u16; 8]| {
        let mut raw = [[0u16; 8]; 16];
        raw[..hd8].iter_mut().enumerate().for_each(|(e, w)| *w = word(e));
        crate::qtensor::f16_row_to_f32(bytes(&raw[..hd8]), out);
    };
    let head = |k: &[[u16; 8]], v: &[[u16; 8]], kh: usize| -> (Vec<f32>, Vec<f32>) {
        let (mut ks, mut vs) = (vec![0f32; rows * cf.hd], vec![0f32; rows * cf.hd]);
        for (r, (kr, vr)) in ks.chunks_exact_mut(cf.hd).zip(vs.chunks_exact_mut(cf.hd)).enumerate() {
            wide(kr, &|e| k[B::key_word(r, kh, e, nk, hd8)]);
            wide(vr, &|e| v[(r * nk + kh) * hd8 + e]);
        }
        (ks, vs)
    };
    let keep = match &m.exact {
        Some(x) => {
            let first: Vec<_> = held.iter().filter(|h| h.1 == 0).collect();
            crate::dory::pick_rows_by(x, first.len(), rows, nk, o1.sink..rows - o1.w, &|l, kh| {
                let (ks, vs) = head(&first[l].2, &first[l].3, kh);
                crate::dory::exact_row_features(&crate::dory::FlatRows { k: &ks, v: &vs, nk: 1, hd: cf.hd }, rows, 0, cf.hd, o1.m)
            })
        }
        None => Vec::new(),
    };
    let order = crate::dory::seal_order(rows, o1.sink, &keep);
    let ring = Ring { ns: o1.sink + keep.len(), cap: o1.w + SLACK, base: rows - o1.w, w: o1.w, from: rows - o1.w };
    // a KV head of a slot a task
    let tasks: Vec<(usize, usize)> = (0..held.len()).flat_map(|i| (0..nk).map(move |kh| (i, kh))).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done: Vec<std::sync::OnceLock<crate::nystrom::NystromState>> = tasks.iter().map(|_| std::sync::OnceLock::new()).collect();
    std::thread::scope(|sc| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(16) {
            sc.spawn(|| {
                while let Some((at, &(i, kh))) = Some(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)).and_then(|at| Some((at, tasks.get(at)?))) {
                    let (_, _, k, v, q) = &held[i];
                    let (ks, vs) = head(k, v, kh);
                    let mut qs = vec![0f32; traced * REP * cf.hd];
                    qs.chunks_exact_mut(cf.hd).enumerate().for_each(|(j, o)| wide(o, &|e| q[(j / REP * nh + kh * REP + j % REP) * hd8 + e]));
                    if let Some(s) = crate::dory::far_state(o1, REP, &ks, &vs, &qs, QT_STRIDE, cf.hd, &order, keep.len()) {
                        let _ = done[at].set(s);
                    }
                }
            });
        }
    });
    let states = done.into_iter().map(|s| s.into_inner()).collect::<Option<Vec<_>>>().ok_or("no skeleton")?;
    let cap = (ring.ns + ring.cap).next_multiple_of(32);
    let mut slots = Vec::with_capacity(held.len());
    for ((ord, sl, k, v, _), states) in held.iter().zip(states.chunks(nk)) {
        let far = store(b, &far_text(states, cf.hd)?);
        let (mut kn, mut vn) = (vec![[0u16; 8]; cap * nk * hd8], vec![[0u16; 8]; cap * nk * hd8]);
        for (i, r) in order[..ring.ns].iter().map(|&r| r as usize).chain(ring.base..rows).enumerate() {
            for (kh, e) in (0..nk).flat_map(|kh| (0..hd8).map(move |e| (kh, e))) {
                kn[B::key_word(i, kh, e, nk, hd8)] = k[B::key_word(r, kh, e, nk, hd8)];
                vn[(i * nk + kh) * hd8 + e] = v[(r * nk + kh) * hd8 + e];
            }
        }
        let put = |x: &[[u16; 8]]| {
            let r = b.buf(x.len() * 16);
            b.write(&r, bytes(x));
            r
        };
        slots.push((*ord, *sl, Slot { k: put(&kn), v: put(&vn), cap, qt: None, far: Some(far) }));
    }
    for (ord, sl, s) in slots {
        seq.kv[ord][sl] = s;
    }
    seq.ring = Some(ring);
    seq.mark = None;
    seq.epoch += 1;
    Ok(keep.len())
}

/// The far fields of a slot's KV heads as the shaders read them ([`far_words`]).
fn far_text(states: &[crate::nystrom::NystromState], hd: usize) -> Res<Vec<f32>> {
    let (whole, fq, ft, fm, fx, fz) = far_words(hd);
    let mut out = vec![0f32; states.len() * whole * 4];
    for (s, o) in states.iter().zip(out.chunks_exact_mut(whole * 4)) {
        let v = s.device_view();
        if v.m_eff != MARKS || v.exact_only || v.heads.len() != REP || v.heads.iter().any(|h| h.rect_fm) {
            return Err(format!("a skeleton of {} landmarks", v.m_eff));
        }
        o[..MARKS * hd].copy_from_slice(v.k_tilde);
        for (i, h) in v.heads.iter().enumerate() {
            let at = |words: usize| words * 4 + i * MARKS * hd;
            o[at(fq)..at(fq) + MARKS * hd].copy_from_slice(h.q_tilde);
            o[at(ft)..at(ft) + MARKS * hd].copy_from_slice(h.t_hat);
            h.mu.iter().enumerate().for_each(|(j, x)| o[(fm + j) * 4 + i] = *x);
            h.m_max.iter().enumerate().for_each(|(j, x)| o[(fx + j) * 4 + i] = x.max(-1e30));
            h.z_hat.iter().enumerate().for_each(|(j, x)| o[(fz + j) * 4 + i] = *x);
        }
    }
    Ok(out)
}

/// The steps of several conversations in one pass.
fn pass<B: Board>(b: B, d: &mut Dev<B>, m: &Dory2, steps: &[Step<Seq<B>>]) -> Res<Vec<f32>> {
    let mut seqs: Vec<_> = steps.iter().map(|s| s.seq.lock().unwrap()).collect();
    for (q, s) in seqs.iter_mut().zip(steps) {
        q.settle(s.pos)?;
        seal(b, d, m, q);
    }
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
        if pos0 > 0 && (drafts || (ids.len() == 1 && want == Want::Last && mark.is_none())) {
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
    seq.room(b, m, loops, 1, pos0 + ids.len());
    let mut at = 0;
    while at < ids.len() {
        let pos = pos0 + at;
        let mut d = t.card.dev.lock().unwrap();
        if mark == Some(pos) {
            seq.room(b, m, loops, 1, pos);
            // a far field that is due by the prompt's end comes before the mark, which then holds it
            if ids.len() - at <= 64 {
                seal(b, &mut d, m, seq);
            }
            seq.set_mark(b, m);
        }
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
    seal(b, &mut t.card.dev.lock().unwrap(), m, seq);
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
    B::talks().get(id)?.seq.lock().unwrap().mark.as_ref().map(|m| m.pos)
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
    let marks = s.mark.iter().flat_map(|m| m.rec.iter().flatten());
    let kept = s.mark.iter().flat_map(|m| m.kv.iter().flat_map(|k| k.1.iter().flatten())).map(B::size).sum::<u64>();
    let slot = |s: &Slot<B>| [Some(&s.k), Some(&s.v), s.qt.as_ref(), s.far.as_ref()].into_iter().flatten().map(B::size).sum::<u64>();
    Some((s.rec.iter().flatten().chain(marks).map(B::size).sum(), s.kv.iter().flatten().map(slot).sum::<u64>() + kept))
}

/// Whether an answer's step may take guessed rows along.
pub(crate) fn drafts<B: Board>(b: B, id: u64) -> bool {
    b.few_rows() && on_card::<B>(id)
}
