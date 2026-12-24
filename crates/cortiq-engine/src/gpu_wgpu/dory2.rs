//! NVIDIA Nemotron Labs Dory 2.0 on wgpu: every matrix in VRAM, a forward is a recorded plan of dispatches replayed
//! in one pass. `dory2` has the semantics, `dory2.wgsl` the stages between the matvecs.
//!
//! The card holds the weights and the working buffers once ([`Dev`]), a conversation ([`Seq`]) its K and V (f16) and
//! its recurrent states. A plan's matvecs read the rows of every conversation of the call at once; what a
//! conversation has for itself (its states, its keys) it has dispatches of its own for. So the answers of several
//! conversations share a pass (`passes`), and an answer's step takes along rows that may be taken back: the state
//! after each goes to a slot of its own, and the next call says how many stay.

use super::dory::{Mat, STORE, Step as Disp, buf, mm_one, mv_one, mv_steps, store_f32, upload};
use super::*;
use crate::dory::{KvMode, Want};
use crate::dory2::{Dory2, Mixer};
use crate::passes::{Passes, Step, Talk, Talks};
use std::collections::HashMap;
use std::sync::Arc;

type Res<T> = Result<T, String>;

const SRC: &str = include_str!("dory2.wgsl");
/// Rows of a prompt's call, and of a pass of answers.
const CHUNK: usize = 64;
const PASS: usize = 16;
/// Rows whose scores stand side by side.
const SCORED: usize = 16;
/// `RNG` of the shader: rows a state keeps before the taps.
const RING: usize = 12;
/// `PCH` of the shader: pieces of a value sum.
const PIECES: usize = 8;
const REP: usize = 3;

/// `//@each I N: text` as N copies, `//@steps .. //@end` as a copy a step.
fn expand(src: &str, m: &Dory2) -> String {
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
    ] {
        out += &format!("const {k}: u32 = {v}u;\n");
    }
    out += &format!("const EPS: f32 = {:e};\nconst KEPS: f32 = 1e-6;\nconst SCALE: f32 = {:e};\n", m.eps, cf.attn_scale);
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

struct Pipe {
    p: wgpu::ComputePipeline,
    l: wgpu::BindGroupLayout,
}

const KERNELS: [&str; 17] = [
    "d2_norm", "d2_norm0", "d2_mulg", "d2_add", "d2_enter0", "d2_enter", "d2_leave", "d2_relu2", "d2_ab", "d2_taps", "d2_scan", "d2_gout", "d2_push", "d2_score", "d2_soft", "d2_sum", "d2_fin",
];

fn kernels(c: &Ctx, m: &Dory2) -> Res<HashMap<&'static str, Pipe>> {
    let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let sg = c.device.features().contains(wgpu::Features::SUBGROUP) && c.adapter_info.subgroup_min_size == 32 && c.adapter_info.subgroup_max_size == 32;
    let source = super::dory::reductions(sg) + &expand(SRC, m);
    let module = c.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("dory2"), source: wgpu::ShaderSource::Wgsl(source.into()) });
    let out = KERNELS
        .iter()
        .map(|&k| {
            let p = c.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(k),
                layout: None,
                module: &module,
                entry_point: Some(k),
                compilation_options: pco(),
                cache: None,
            });
            let l = p.get_bind_group_layout(0);
            (k, Pipe { p, l })
        })
        .collect();
    match pollster::block_on(scope.pop()) {
        Some(e) => Err(format!("kernels rejected: {e}")),
        None => Ok(out),
    }
}

struct GdpD {
    q: Mat,
    k: Mat,
    v: Mat,
    z: Mat,
    out: Mat,
    ab: wgpu::Buffer,
    fac: wgpu::Buffer,
    dt: wgpu::Buffer,
    conv: wgpu::Buffer,
    norm: wgpu::Buffer,
    ord: usize,
}

struct AttnD {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    ord: usize,
}

enum MixD {
    Gdp(Box<GdpD>),
    Attn(Box<AttnD>),
    Mlp(Box<[Mat; 2]>),
}

struct LayerD {
    norm: wgpu::Buffer,
    adapter: Option<[Mat; 2]>,
    mix: MixD,
}

/// A conditioned layer in one pass: its norm's gain times `1 + γ`, β, the residual's gate, the adapter's.
struct CondD {
    a: wgpu::Buffer,
    b: wgpu::Buffer,
    g: wgpu::Buffer,
    ag: wgpu::Buffer,
}

struct SeamD {
    a: wgpu::Buffer,
    b: wgpu::Buffer,
    mix: wgpu::Buffer,
    exit: wgpu::Buffer,
}

struct LoopD {
    cond: HashMap<(usize, usize), CondD>,
    seam: Vec<SeamD>,
}

struct Scratch {
    h: wgpu::Buffer,
    x: wgpu::Buffer,
    o: wgpu::Buffer,
    input: wgpu::Buffer,
    state: wgpu::Buffer,
    be: wgpu::Buffer,
    ar: wgpu::Buffer,
    au: wgpu::Buffer,
    yq: wgpu::Buffer,
    yk: wgpu::Buffer,
    yv: wgpu::Buffer,
    yz: wgpu::Buffer,
    ab: wgpu::Buffer,
    mix: wgpu::Buffer,
    y: wgpu::Buffer,
    z: wgpu::Buffer,
    fu: wgpu::Buffer,
    sinv: wgpu::Buffer,
    pz: wgpu::Buffer,
    /// `[SCORED][nk][ncap]` of four scores.
    scores: wgpu::Buffer,
    ncap: usize,
    ones: wgpu::Buffer,
    zeros: wgpu::Buffer,
    /// One row for the head, its logits; every row's.
    last: wgpu::Buffer,
    logits: wgpu::Buffer,
    logits_k: Option<(wgpu::Buffer, wgpu::Buffer)>,
    staging: wgpu::Buffer,
}

/// Which rows a plan is for: its loops, its conversations with their rows and the age of their buffers, all rows' logits.
type PlanKey = (usize, Vec<(u64, usize, u64)>, bool);

/// A dispatch whose size the position gives: the keys its longest row reads.
#[derive(Clone, Copy)]
enum Keys {
    None,
    Score,
    Sum,
}

struct PlanStep {
    d: Disp,
    /// Its conversation in the call, and the rows of its share: `from` on, `n` of them.
    part: usize,
    from: usize,
    n: usize,
    keys: Keys,
}

pub(crate) struct Dev {
    pipes: HashMap<&'static str, Pipe>,
    layers: Vec<LayerD>,
    head: Mat,
    proj: Mat,
    norm: wgpu::Buffer,
    bias: wgpu::Buffer,
    alpha: wgpu::Buffer,
    loops: HashMap<usize, Arc<LoopD>>,
    s: Scratch,
    plans: HashMap<PlanKey, Arc<Vec<PlanStep>>>,
}

struct Slot {
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    cap: usize,
}

/// One conversation on the card.
pub(crate) struct Seq {
    id: u64,
    /// `[attention ordinal][pass]`
    kv: Vec<Vec<Slot>>,
    /// `[GDP ordinal][pass]`: `slots` states, then the ring before the taps.
    rec: Vec<Vec<wgpu::Buffer>>,
    slots: usize,
    cur: usize,
    pos: usize,
    /// Rows past `pos` read as drafts: the next call says how many stay.
    ahead: usize,
    /// Its place in the call, for all its rows and for every SCORED of them.
    u: Vec<wgpu::Buffer>,
    /// Counts the changes of its buffers: an older plan does not fit.
    epoch: u64,
    mark: Option<(usize, Vec<Vec<wgpu::Buffer>>)>,
}

static TALKS: Talks<Dev, Seq> = Talks::new();

/// Can this path run the file? Decided before anything moves.
fn admits(m: &Dory2) -> bool {
    let (c, g) = (&m.cfg, &m.g);
    let plain = |t: &crate::qtensor::QTensor| t.q4tp_mapped().is_some() || t.q8_2f_codes().is_some();
    c.nh == c.nk * REP
        && c.hd % 32 == 0
        && c.hidden % 64 == 0
        && c.ffn % 64 == 0
        && m.rank % 4 == 0
        && g.kc == 4
        && g.sk % 4 == 0
        && g.vd() / g.hk % 4 == 0
        && g.hv * (1 + g.m) % 4 == 0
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

fn build(c: &Ctx, m: &Dory2) -> Res<Dev> {
    let (cf, g) = (&m.cfg, &m.g);
    let t0 = std::time::Instant::now();
    let pipes = kernels(c, m)?;
    let t1 = t0.elapsed();
    let mut pending = 0u64;
    let mut bytes = 0u64;
    let mut put = |t: &crate::qtensor::QTensor| -> Res<Mat> {
        let r = upload(c, t, &mut pending).ok_or("a matrix the card cannot take")?;
        bytes += r.buf.size();
        Ok(r)
    };
    let mut layers = Vec::with_capacity(m.layers.len());
    for l in &m.layers {
        let mix = match &l.mixer {
            Mixer::Gdp(w) => {
                let ab: Vec<u16> = w.a.iter().chain(&w.b).map(|x| (x.to_bits() >> 16) as u16).collect();
                let abw = buf(c, "dory2-ab", ab.len() * 2, STORE);
                c.queue.write_buffer(&abw, 0, bytemuck::cast_slice(&ab));
                MixD::Gdp(Box::new(GdpD {
                    q: put(&w.q)?,
                    k: put(&w.k)?,
                    v: put(&w.v)?,
                    z: put(&w.z)?,
                    out: put(&w.out)?,
                    ab: abw,
                    fac: store_f32(c, "dory2-fac", &w.fac),
                    dt: store_f32(c, "dory2-dt", &w.dt),
                    conv: store_f32(c, "dory2-conv", &w.conv),
                    norm: store_f32(c, "dory2-norm", &w.norm),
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
        layers.push(LayerD { norm: store_f32(c, "dory2-norm", &l.norm), adapter, mix });
    }
    let (head, proj) = (put(&m.head)?, put(&m.seam.proj)?);
    let rows = |label: &str, n: usize| buf(c, label, CHUNK * n * 4, STORE);
    let (qs, kvs, hidden) = (cf.nh * cf.hd, cf.nk * cf.hd, cf.hidden);
    let ncap = 1024;
    let s = Scratch {
        h: rows("dory2-h", hidden),
        x: rows("dory2-x", hidden),
        o: rows("dory2-o", hidden),
        input: rows("dory2-input", hidden),
        state: rows("dory2-state", hidden),
        be: rows("dory2-be", hidden),
        ar: rows("dory2-ar", m.rank),
        au: rows("dory2-au", hidden),
        yq: rows("dory2-yq", qs.max(g.kd())),
        yk: rows("dory2-yk", kvs.max(g.m * g.kd())),
        yv: rows("dory2-yv", kvs.max(g.m * g.vd())),
        yz: rows("dory2-yz", g.vd()),
        ab: rows("dory2-abr", g.hv * (1 + g.m)),
        mix: rows("dory2-mix", g.conv()),
        y: rows("dory2-y", g.vd()),
        z: rows("dory2-z", g.vd().max(qs)),
        fu: rows("dory2-fu", cf.ffn),
        sinv: rows("dory2-sinv", cf.nk * 4),
        pz: rows("dory2-pz", qs * PIECES),
        scores: buf(c, "dory2-scores", SCORED * cf.nk * ncap * 16, STORE),
        ncap,
        ones: store_f32(c, "dory2-ones", &vec![1.0; hidden]),
        zeros: store_f32(c, "dory2-zeros", &vec![0.0; hidden]),
        last: buf(c, "dory2-last", hidden * 4, STORE),
        logits: buf(c, "dory2-logits", cf.vocab * 4, STORE),
        logits_k: None,
        staging: buf(c, "dory2-staging", cf.vocab * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
    };
    c.queue.submit(None);
    tracing::info!("dory2 on wgpu: {:.2} GB of weights in {:.1} s, {:.1} s of it the kernels", bytes as f64 / 1e9, t0.elapsed().as_secs_f64(), t1.as_secs_f64());
    Ok(Dev {
        pipes,
        layers,
        head,
        proj,
        norm: store_f32(c, "dory2-norm", &m.norm),
        bias: store_f32(c, "dory2-bias", &m.seam.bias),
        alpha: store_f32(c, "dory2-alpha", &m.seam.alpha),
        loops: HashMap::new(),
        s,
        plans: HashMap::new(),
    })
}

/// Bytes of one state `S`, and of the ring behind a buffer's states.
fn state_bytes(m: &Dory2) -> (u64, u64) {
    ((m.g.state() * 4) as u64, (RING * m.g.conv() * 4) as u64)
}

impl Seq {
    fn new(c: &Ctx, m: &Dory2, id: u64) -> Self {
        let unif = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        Self {
            id,
            kv: (0..m.attn_layers).map(|_| Vec::new()).collect(),
            rec: (0..m.gdp_layers).map(|_| Vec::new()).collect(),
            slots: 1,
            cur: 0,
            pos: 0,
            ahead: 0,
            u: (0..=CHUNK.div_ceil(SCORED)).map(|_| buf(c, "dory2-part", 32, unif)).collect(),
            epoch: 0,
            mark: None,
        }
    }

    /// Room for `rows` rows of the text and `slots` states of every GDP layer and pass of `loops`.
    fn room(&mut self, c: &Ctx, m: &Dory2, loops: usize, slots: usize, rows: usize) {
        let cf = &m.cfg;
        let (sb, rb) = state_bytes(m);
        let mut enc: Option<wgpu::CommandEncoder> = None;
        let new = |enc: &mut Option<wgpu::CommandEncoder>| {
            enc.get_or_insert_with(|| c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dory2-grow") }));
        };
        if slots > self.slots {
            for b in self.rec.iter_mut().flatten() {
                let n = buf(c, "dory2-rec", (slots as u64 * sb + rb) as usize, STORE);
                new(&mut enc);
                let e = enc.as_mut().unwrap();
                e.copy_buffer_to_buffer(b, self.cur as u64 * sb, &n, 0, sb);
                e.copy_buffer_to_buffer(b, self.slots as u64 * sb, &n, slots as u64 * sb, rb);
                *b = n;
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
                        // a new buffer is zeros
                        self.rec[w.ordinal].push(buf(c, "dory2-rec", (self.slots as u64 * sb + rb) as usize, STORE));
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
                        let s = Slot { k: buf(c, "dory2-k", cap * kv_row as usize, STORE), v: buf(c, "dory2-v", cap * kv_row as usize, STORE), cap };
                        self.epoch += 1;
                        if have == 0 {
                            self.kv[w.ordinal].push(s);
                            continue;
                        }
                        let old = &mut self.kv[w.ordinal][sl];
                        new(&mut enc);
                        let e = enc.as_mut().unwrap();
                        e.copy_buffer_to_buffer(&old.k, 0, &s.k, 0, have as u64 * kv_row);
                        e.copy_buffer_to_buffer(&old.v, 0, &s.v, 0, have as u64 * kv_row);
                        *old = s;
                    }
                }
                Mixer::Mlp { .. } => {}
            }
        }
        if let Some(e) = enc {
            submit(c, e.finish());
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

    /// The states as they stand become the mark at `pos`.
    fn set_mark(&mut self, c: &Ctx, m: &Dory2) {
        let (sb, rb) = state_bytes(m);
        let held = match self.mark.take() {
            Some((_, b)) if b.iter().map(Vec::len).eq(self.rec.iter().map(Vec::len)) => b,
            _ => self.rec.iter().map(|r| r.iter().map(|_| buf(c, "dory2-mark", (sb + rb) as usize, STORE)).collect()).collect(),
        };
        let mut e = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dory2-mark") });
        for (d, s) in held.iter().flatten().zip(self.rec.iter().flatten()) {
            e.copy_buffer_to_buffer(s, self.cur as u64 * sb, d, 0, sb);
            e.copy_buffer_to_buffer(s, self.slots as u64 * sb, d, sb, rb);
        }
        submit(c, e.finish());
        self.mark = Some((self.pos, held));
    }

    /// Back to the mark at `n` rows. False: no such mark.
    fn rewind(&mut self, c: &Ctx, m: &Dory2, n: usize) -> bool {
        let Some((at, held)) = &self.mark else { return false };
        if *at != n || !held.iter().map(Vec::len).eq(self.rec.iter().map(Vec::len)) {
            return false;
        }
        let (sb, rb) = state_bytes(m);
        let mut e = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dory2-rewind") });
        for (s, d) in held.iter().flatten().zip(self.rec.iter().flatten()) {
            e.copy_buffer_to_buffer(s, 0, d, 0, sb);
            e.copy_buffer_to_buffer(s, sb, d, self.slots as u64 * sb, rb);
        }
        submit(c, e.finish());
        (self.cur, self.pos, self.ahead) = (0, n, 0);
        true
    }

    /// A new text: its rows are forgotten, the states start from nothing.
    fn clear(&mut self, c: &Ctx) {
        let mut e = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dory2-clear") });
        self.rec.iter().flatten().for_each(|b| e.clear_buffer(b, 0, None));
        submit(c, e.finish());
        self.mark = None;
        (self.cur, self.pos, self.ahead) = (0, 0, 0);
    }
}

/// Consecutive rows of one conversation. `snap`: those after the first are drafts.
struct Part<'a> {
    seq: &'a mut Seq,
    ids: &'a [u32],
    pos: usize,
    snap: bool,
}

fn loop_tables(c: &Ctx, m: &Dory2, n: usize) -> LoopD {
    let by = |x: &[f32], y: &[f32]| -> Vec<f32> { x.iter().zip(y).map(|(a, b)| a * b).collect() };
    let up = |v: &[f32]| store_f32(c, "dory2-cond", v);
    let mut cond = HashMap::new();
    for (li, l) in m.layers.iter().enumerate() {
        for k in 0..if m.recurrent(li) { n } else { 1 } {
            if let Some([ga, b, g, ag]) = m.cond_row(li, n, k) {
                cond.insert((li, k), CondD { a: up(&by(&l.norm, ga)), b: up(b), g: up(g), ag: up(ag) });
            }
        }
    }
    let seam = (0..n)
        .map(|k| {
            let [ga, b, mix, exit] = m.seam_row(n, k);
            SeamD { a: up(&by(&m.seam.norm, ga)), b: up(b), mix: up(mix), exit: up(exit) }
        })
        .collect();
    LoopD { cond, seam }
}

/// The dispatches of one call.
fn record(c: &'static Ctx, d: &Dev, m: &Dory2, parts: &[Part], loops: usize, all: bool) -> Option<Vec<PlanStep>> {
    let (cf, g, s) = (&m.cfg, &m.g, &d.s);
    let ld = &d.loops[&loops];
    let k: usize = parts.iter().map(|p| p.ids.len()).sum();
    let kx = k as u32;
    let mut out: Vec<PlanStep> = Vec::with_capacity(12 * m.layers.len() * loops);
    let plain = |d: Disp| PlanStep { d, part: 0, from: 0, n: 0, keys: Keys::None };
    let disp = |name: &str, pairs: &[(u32, &wgpu::Buffer)], x: u32, y: u32| -> Disp {
        let p = &d.pipes[name];
        Disp::new(p.p.clone(), bind_pairs(c, &p.l, pairs), x, y)
    };
    // W x for the call's rows
    let mul = |out: &mut Vec<PlanStep>, x: &wgpu::Buffer, mats: &[(&Mat, &wgpu::Buffer)]| -> Option<()> {
        if k == 1 {
            for group in mats.chunks(3) {
                out.extend(mv_steps(c, x, group[0].0.cols, group)?.into_iter().map(plain));
            }
        } else {
            for (w, y) in mats {
                out.push(plain(mm_one(c, w, x, y, k)?));
            }
        }
        Some(())
    };
    let by32 = |n: usize| (n as u32).div_ceil(32);
    let mut pending: Option<&wgpu::Buffer> = None;
    let norm = |out: &mut Vec<PlanStep>, pending: &mut Option<&wgpu::Buffer>, a: &wgpu::Buffer, b: &wgpu::Buffer| {
        out.push(plain(match pending.take() {
            Some(g) => disp("d2_norm", &[(1, &s.h), (2, &s.o), (3, g), (4, a), (5, b), (6, &s.x)], kx, 1),
            None => disp("d2_norm0", &[(1, &s.h), (4, a), (5, b), (6, &s.x)], kx, 1),
        }));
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
                    out.push(plain(disp("d2_mulg", &[(7, &s.ar), (8, &cd.ag)], by32(m.rank / 4), kx)));
                    mul(&mut out, &s.ar, &[(up, &s.au)])?;
                    out.push(plain(disp("d2_add", &[(6, &s.x), (9, &s.au)], by32(cf.hidden / 4), kx)));
                    &cd.g
                }
                _ => {
                    norm(&mut out, &mut pending, &l.norm, &s.zeros);
                    &s.ones
                }
            };
            match &l.mix {
                MixD::Gdp(w) => {
                    mul(&mut out, &s.x, &[(&w.q, &s.yq), (&w.k, &s.yk), (&w.v, &s.yv), (&w.z, &s.yz)])?;
                    out.push(plain(disp("d2_ab", &[(18, &s.x), (19, &w.ab), (20, &w.fac), (21, &w.dt), (22, &s.ab)], (g.hv * (1 + g.m)).div_ceil(4) as u32, kx)));
                    for p in parts {
                        let rec = &p.seq.rec[w.ord][pass];
                        out.push(plain(disp("d2_taps", &[(0, &p.seq.u[0]), (23, &s.yv), (24, &s.yk), (25, &s.yq), (26, &w.conv), (27, rec), (28, &s.mix)], by32(g.conv() / 4), 1)));
                    }
                    for p in parts {
                        let rec = &p.seq.rec[w.ord][pass];
                        out.push(plain(disp("d2_scan", &[(0, &p.seq.u[0]), (27, rec), (29, &s.mix), (30, &s.ab), (31, &s.y)], by32(g.vd()), 1)));
                    }
                    out.push(plain(disp("d2_gout", &[(32, &s.y), (33, &s.yz), (34, &w.norm), (35, &s.z)], g.hk as u32, kx)));
                    mul(&mut out, &s.z, &[(&w.out, &s.o)])?;
                }
                MixD::Attn(w) => {
                    mul(&mut out, &s.x, &[(&w.q, &s.yq), (&w.k, &s.yk), (&w.v, &s.yv)])?;
                    let sl = if looped && cf.kv == KvMode::PerLoop { pass } else { 0 };
                    for p in parts {
                        let slot = p.seq.kv[w.ord].get(sl)?;
                        out.push(plain(disp("d2_push", &[(0, &p.seq.u[0]), (24, &s.yk), (23, &s.yv), (36, &slot.k), (37, &slot.v)], by32(cf.nk * cf.hd / 8), p.ids.len() as u32)));
                    }
                    for (pi, p) in parts.iter().enumerate() {
                        let slot = &p.seq.kv[w.ord][sl];
                        for (i, from) in (0..p.ids.len()).step_by(SCORED).enumerate() {
                            let (u, n) = (&p.seq.u[1 + i], (p.ids.len() - from).min(SCORED));
                            let own = |d: Disp, keys: Keys| PlanStep { d, part: pi, from, n, keys };
                            out.push(own(disp("d2_score", &[(0, u), (25, &s.yq), (38, &slot.k), (39, &s.scores)], 0, cf.nk as u32), Keys::Score));
                            out.push(own(disp("d2_soft", &[(0, u), (39, &s.scores), (40, &s.sinv)], cf.nk as u32, n as u32), Keys::None));
                            out.push(own(disp("d2_sum", &[(0, u), (41, &slot.v), (42, &s.scores), (43, &s.pz)], 0, n as u32), Keys::Sum));
                            out.push(own(disp("d2_fin", &[(0, u), (44, &s.pz), (45, &s.sinv), (35, &s.z)], by32(cf.nh * cf.hd / 4), n as u32), Keys::None));
                        }
                    }
                    mul(&mut out, &s.z, &[(&w.o, &s.o)])?;
                }
                MixD::Mlp(w) => {
                    mul(&mut out, &s.x, &[(&w[0], &s.fu)])?;
                    out.push(plain(disp("d2_relu2", &[(17, &s.fu)], (cf.ffn / 4).div_ceil(64) as u32, kx)));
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
        out.push(plain(if i == 0 {
            pending.take()?;
            disp("d2_enter0", &[(1, &s.h), (2, &s.o), (10, &s.input), (11, &s.state), (6, &s.x)], by32(cf.hidden / 4), kx)
        } else {
            disp("d2_enter", &[(1, &s.h), (4, &t.a), (5, &t.b), (6, &s.x), (10, &s.input), (11, &s.state), (12, &t.mix)], kx, 1)
        }));
        mul(&mut out, &s.x, &[(&d.proj, &s.be)])?;
        for li in cf.n_in..cf.n_in + cf.n_rec {
            layer!(li, i);
        }
        out.push(plain(disp(
            "d2_leave",
            &[(1, &s.h), (2, &s.o), (3, pending.take()?), (11, &s.state), (13, &s.be), (14, &d.bias), (15, &d.alpha), (16, &t.exit)],
            by32(cf.hidden / 4),
            kx,
        )));
    }
    for li in cf.n_in + cf.n_rec..d.layers.len() {
        layer!(li, 0);
    }
    norm(&mut out, &mut pending, &d.norm, &s.zeros);
    if all {
        let (y, _) = s.logits_k.as_ref()?;
        mul(&mut out, &s.x, &[(&d.head, y)])?;
    }
    Some(out)
}

/// A call of up to CHUNK rows; the wanted rows' logits are put after `logits`.
fn run(c: &'static Ctx, d: &mut Dev, m: &Dory2, parts: &mut [Part], loops: usize, want: Want, logits: &mut Vec<f32>) -> Res<()> {
    let cf = &m.cfg;
    let k: usize = parts.iter().map(|p| p.ids.len()).sum();
    let mut longest = 0;
    for p in parts.iter_mut() {
        p.seq.settle(p.pos)?;
        let rows = p.pos + p.ids.len();
        p.seq.room(c, m, loops, if p.snap { p.ids.len() } else { 1 }, rows);
        longest = longest.max(rows);
    }
    if longest > d.s.ncap {
        d.s.ncap = longest.next_power_of_two();
        d.s.scores = buf(c, "dory2-scores", SCORED * cf.nk * d.s.ncap * 16, STORE);
        d.plans.clear();
    }
    if want == Want::All && d.s.logits_k.is_none() {
        let bytes = CHUNK * cf.vocab * 4;
        d.s.logits_k = Some((buf(c, "dory2-logits-k", bytes, STORE), buf(c, "dory2-staging-k", bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)));
    }
    d.loops.entry(loops).or_insert_with(|| Arc::new(loop_tables(c, m, loops)));
    // the records of the call
    let mut first = 0;
    for p in parts.iter() {
        let n = p.ids.len();
        let place = |from: usize, n: usize| -> [u32; 8] {
            let pieces = ((p.pos + from + n) / 8).clamp(1, PIECES);
            [(first + from) as u32, n as u32, (p.pos + from) as u32, p.seq.cur as u32, p.seq.slots as u32, p.snap as u32, pieces as u32, d.s.ncap as u32]
        };
        c.queue.write_buffer(&p.seq.u[0], 0, bytemuck::cast_slice(&place(0, n)));
        for (i, from) in (0..n).step_by(SCORED).enumerate() {
            c.queue.write_buffer(&p.seq.u[1 + i], 0, bytemuck::cast_slice(&place(from, (n - from).min(SCORED))));
        }
        first += n;
    }
    let mut rows = vec![0f32; k * cf.hidden];
    for (&id, row) in parts.iter().flat_map(|p| p.ids).zip(rows.chunks_exact_mut(cf.hidden)) {
        if (id as usize) < m.embed.rows() {
            m.embed.row_f32(id as usize, row);
        }
    }
    c.queue.write_buffer(&d.s.h, 0, bytemuck::cast_slice(&rows));
    let key: PlanKey = (loops, parts.iter().map(|p| (p.seq.id, p.ids.len(), p.seq.epoch)).collect(), want == Want::All);
    let plan = match d.plans.get(&key) {
        Some(p) => p.clone(),
        None => {
            // plans of buffers that are no more, and more of them than a few talkers need
            d.plans.retain(|o, _| !o.1.iter().any(|x| key.1.iter().any(|y| x.0 == y.0 && x.2 != y.2)));
            if d.plans.len() > 64 {
                d.plans.clear();
            }
            let p = Arc::new(record(c, d, m, parts, loops, want == Want::All).ok_or("a matvec the card has no kernel for")?);
            d.plans.insert(key, p.clone());
            p
        }
    };
    let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("dory2") });
    let _merge = PassMergeGuard::new(&enc);
    {
        let mut pass = begin_pass(&mut enc);
        for st in plan.iter() {
            pass.set_pipeline(&st.d.pipe);
            pass.set_bind_group(0, &st.d.bg, &[]);
            // as many keys as the longest row has: the plan outlives a position
            let keys = || parts[st.part].pos + st.from + st.n;
            match st.keys {
                Keys::None => pass.dispatch_workgroups(st.d.x, st.d.y, 1),
                Keys::Score => pass.dispatch_workgroups((keys() as u32).div_ceil(32), st.d.y, st.n as u32),
                Keys::Sum => {
                    let threads = cf.nk * (keys() / 8).clamp(1, PIECES) * cf.hd / 8;
                    pass.dispatch_workgroups((threads as u32).div_ceil(32), st.d.y, 1);
                }
            }
        }
    }
    let from = logits.len();
    let said = match want {
        Want::None => {
            flush_pass(&enc);
            submit(c, finish_enc(enc));
            let _ = c.device.poll(wgpu::PollType::Poll);
            true
        }
        Want::Last => {
            let st = mv_one(c, &d.head, &d.s.last, &d.s.logits).ok_or("a head the card has no kernel for")?;
            flush_pass(&enc);
            enc.copy_buffer_to_buffer(&d.s.x, ((k - 1) * cf.hidden * 4) as u64, &d.s.last, 0, (cf.hidden * 4) as u64);
            {
                let mut pass = begin_pass(&mut enc);
                pass.set_pipeline(&st.pipe);
                pass.set_bind_group(0, &st.bg, &[]);
                pass.dispatch_workgroups(st.x, st.y, 1);
            }
            logits.resize(from + cf.vocab, 0.0);
            readback(c, enc, &d.s.logits, &d.s.staging, (cf.vocab * 4) as u64, &mut logits[from..])
        }
        Want::All => {
            let (y, staging) = d.s.logits_k.as_ref().unwrap();
            logits.resize(from + k * cf.vocab, 0.0);
            readback(c, enc, y, staging, (k * cf.vocab * 4) as u64, &mut logits[from..])
        }
    };
    if !said {
        return Err("no answer from the card".into());
    }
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
fn pass(c: &'static Ctx, d: &mut Dev, m: &Dory2, steps: &[Step<Seq>]) -> Res<Vec<f32>> {
    let mut seqs: Vec<_> = steps.iter().map(|s| s.seq.lock().unwrap()).collect();
    let mut parts: Vec<Part> = seqs.iter_mut().zip(steps).map(|(q, s)| Part { seq: q, ids: &s.ids, pos: s.pos, snap: s.snap }).collect();
    let mut out = Vec::new();
    run(c, d, m, &mut parts, steps[0].loops, Want::All, &mut out)?;
    Ok(out)
}

/// `true` when this forward ran on the card (`gpu::dory2_forward`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward(id: u64, m: &Dory2, ids: &[u32], pos0: usize, loops: usize, want: Want, mark: Option<usize>, drafts: bool, logits: &mut Vec<f32>) -> bool {
    let Some(c) = ctx() else { return false };
    if !admits(m) || !selected() || TALKS.declined(id) {
        return false;
    }
    let r = (|| -> Res<()> {
        let uid = m.head.mapped().ok_or("a head that is not in the file")?.0.uid();
        let t = TALKS.open(id, uid, || Passes::new(PASS, m.cfg.vocab), || build(c, m), |_| Ok(Seq::new(c, m, id)))?;
        if drafts || (ids.len() == 1 && want == Want::Last && mark.is_none()) {
            let step = Step { id, seq: t.seq.clone(), ids: ids.to_vec(), pos: pos0, loops, snap: drafts };
            *logits = t.card.passes.step(step, &t.card.dev, |d, s| pass(c, d, m, s))?;
            return Ok(());
        }
        prompt(c, &t, m, id, ids, pos0, loops, want, mark, logits)
    })();
    if let Err(e) = &r {
        tracing::warn!("dory2 on wgpu: {e}; the host runs this sequence");
        TALKS.decline(id);
        drop_talk(id);
    }
    r.is_ok()
}

#[allow(clippy::too_many_arguments)]
fn prompt(c: &'static Ctx, t: &Talk<Dev, Seq>, m: &Dory2, id: u64, ids: &[u32], pos0: usize, loops: usize, want: Want, mark: Option<usize>, logits: &mut Vec<f32>) -> Res<()> {
    let mut seq = t.seq.lock().unwrap();
    let seq = &mut *seq;
    if pos0 == 0 {
        seq.clear(c);
    }
    seq.settle(pos0)?;
    logits.clear();
    let mut at = 0;
    while at < ids.len() {
        let pos = pos0 + at;
        if mark == Some(pos) {
            seq.room(c, m, loops, 1, pos);
            seq.set_mark(c, m);
        }
        let mut k = (ids.len() - at).min(CHUNK);
        if let Some(p) = mark.filter(|&p| p > pos && p < pos + k) {
            k = p - pos;
        }
        let w = if at + k == ids.len() || want == Want::All { want } else { Want::None };
        let mut d = t.card.dev.lock().unwrap();
        run(c, &mut d, m, &mut [Part { seq, ids: &ids[at..at + k], pos, snap: false }], loops, w, logits)?;
        // the others' answers get their pass between two chunks
        t.card.passes.between(
            id,
            || {
                let _ = c.device.poll(wgpu::PollType::wait_indefinitely());
                Ok(())
            },
            |s| pass(c, &mut d, m, s),
        )?;
        at += k;
    }
    Ok(())
}

/// A new text: the states start from nothing with its first rows.
pub(crate) fn reset(id: u64) {
    TALKS.forgive(id);
    if let Some(t) = TALKS.get(id) {
        let mut s = t.seq.lock().unwrap();
        s.mark = None;
        (s.cur, s.pos, s.ahead) = (0, 0, 0);
    }
}

/// The conversation leaves the card, with everything it holds there.
pub(crate) fn drop_talk(id: u64) {
    if let Some(t) = TALKS.remove(id) {
        t.card.dev.lock().unwrap().plans.retain(|k, _| k.1.iter().all(|x| x.0 != id));
    }
}

/// Back to the mark at `n` rows; false: this text cannot go on from there.
pub(crate) fn rewind(id: u64, m: &Dory2, n: usize) -> bool {
    let (Some(c), Some(t)) = (ctx(), TALKS.get(id)) else { return false };
    t.seq.lock().unwrap().rewind(c, m, n)
}

/// The position of the mark a sequence on the card holds.
pub(crate) fn mark(id: u64) -> Option<usize> {
    TALKS.get(id)?.seq.lock().unwrap().mark.as_ref().map(|m| m.0)
}

pub(crate) fn others(id: u64) -> usize {
    TALKS.get(id).map_or(0, |t| t.card.passes.others(id))
}

pub(crate) fn on_card(id: u64) -> bool {
    TALKS.get(id).is_some()
}

/// The bytes of a sequence on the card: the recurrent states, K and V.
pub(crate) fn kv_bytes(id: u64) -> Option<(u64, u64)> {
    let t = TALKS.get(id)?;
    let s = t.seq.lock().unwrap();
    let marks = s.mark.iter().flat_map(|m| m.1.iter().flatten());
    Some((s.rec.iter().flatten().chain(marks).map(|b| b.size()).sum(), s.kv.iter().flatten().map(|s| s.k.size() + s.v.size()).sum()))
}
