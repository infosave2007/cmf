//! What Ling-3.3-flash (`crate::ling3`) has beside GLM-5.4 on this stack: the layers of Kimi delta attention, the index over blocks
//! of positions, and the state behind a conversation's last token, which no position keeps.
//!
//! A seat has the delta layers' states and the last rows of their convolutions (4.3 MB a layer), and what the index knows of a
//! block that is not complete. A conversation goes on from where that stands, or from its [`Mark`]: how it was behind its last
//! prompt, in the host's memory.

use super::*;
use crate::glm_loop::{Blocks, Mix};
use crate::linear_core::{KdaOutGate, KdaWeights};

/// Key channels of a head (`XK` in `glm_loop.cu`).
const XK: usize = 128;
/// Rows of a prompt that go through a delta layer at once.
pub(super) const TOGETHER: usize = 1024;
/// Seats beside those of the conversations that are answered at once: one is dearer than GLM's.
const BESIDE: usize = 2;

/// Seats of the stack.
pub(super) fn seats(cfg: &Cfg) -> usize {
    crate::glm_loop_talks::talks() + if cfg.kda.is_some() { BESIDE } else { SPARE }
}

/// Numbers a head's values have, all heads together.
pub(super) fn said(cfg: &Cfg) -> usize {
    cfg.kda.map_or(0, |k| k.num_heads * k.head_v_dim)
}

/// The kernels' names for what this model has.
pub(super) fn defs(cfg: &Cfg, maps: bool) -> Vec<(&'static str, usize)> {
    let mut d = vec![("BL", cfg.block)];
    if maps {
        d.push(("MAPS", 1));
    }
    if cfg.groups.1 < cfg.groups.0 {
        d.extend([("XG", cfg.groups.0), ("XGK", cfg.groups.1)]);
    }
    if let Some(k) = cfg.kda {
        d.extend([("XH", k.num_heads), ("XV", k.head_v_dim), ("XT", k.conv_kernel)]);
    }
    d
}

/// The model fits these kernels.
pub(super) fn admits(cfg: &Cfg, layers: &[Layer]) -> Res<()> {
    if let Some(k) = cfg.kda
        && (k.head_k_dim != XK || k.head_v_dim % 32 != 0 || k.num_heads * k.head_v_dim % XK != 0 || !(2..=16).contains(&k.conv_kernel))
    {
        return Err(format!("delta heads of {} and {} channels over {} rows", k.head_k_dim, k.head_v_dim, k.conv_kernel));
    }
    let uneven = |l: &Layer| matches!(&l.ffn, Ffn::Moe(m) if cfg.groups.1 < cfg.groups.0 && !m.experts.len().is_multiple_of(cfg.groups.0 * 32));
    if layers.iter().any(uneven) || cfg.groups.0 > 32 {
        return Err(format!("experts in {} groups", cfg.groups.0));
    }
    Ok(())
}

pub(super) struct Fd {
    /// The index over blocks: their keys, the unfinished one's positions.
    pub blocks: Option<[cs::CUfunction; 2]>,
    /// A delta layer: its convolutions, the rule, what the heads say.
    pub delta: Option<[cs::CUfunction; 3]>,
}

impl Fd {
    pub(super) fn new(m: cs::CUmodule, cfg: &Cfg) -> Res<Self> {
        let f = |n: &str| func(m, &format!("hy_gl_{n}"));
        Ok(Self {
            blocks: if cfg.block > 1 { Some([f("iblock")?, f("iring")?]) } else { None },
            delta: if cfg.kda.is_some() { Some([f("kfront")?, f("kscan")?, f("kout")?]) } else { None },
        })
    }
}

/// The index's gate, and by seat the positions of the block that is not complete.
pub(super) struct BlockD {
    pub gate: Arc<DevMat>,
    ape: Buf,
    ring: Buf,
}

impl BlockD {
    pub(super) fn new(c: &Ctx, st: &mut State, b: &Blocks, cfg: &Cfg) -> Res<Self> {
        let gate = tiles(c, st, &b.gate)?;
        if gate.rows != cfg.ix_hd || b.ape.len() != cfg.block * cfg.ix_hd {
            return Err("the index's gate outside the geometry".into());
        }
        Ok(Self { gate, ape: f32b(&b.ape)?, ring: Buf::new(seats(cfg) * ring_bytes(cfg) + 64)? })
    }
}

fn ring_bytes(cfg: &Cfg) -> usize {
    cfg.block * (2 * cfg.ix_hd + cfg.rope) * 4
}

/// A delta layer on the card.
pub(super) struct DeltaD {
    q: Arc<DevMat>,
    k: Arc<DevMat>,
    v: Arc<DevMat>,
    f: Arc<DevMat>,
    /// As many rows as heads: the file has them uncompressed.
    beta: Buf,
    g: Arc<DevMat>,
    pub o: Arc<DevMat>,
    set_in: MmaSet,
    set_o: MmaSet,
    /// q | k | v, a channel's weights side by side, the oldest row's first.
    taps: Buf,
    a_log: Buf,
    dt: Buf,
    norm: Buf,
    lower: f32,
    /// By seat: the state, the last rows of q | k | v.
    s: Buf,
    ring: Buf,
}

impl DeltaD {
    pub(super) fn mats(&self) -> Vec<&DevMat> {
        [&self.q, &self.k, &self.v, &self.f, &self.g, &self.o].map(|m| &**m).to_vec()
    }
}

/// Bytes of a delta layer's state and of its ring, a seat.
fn state_bytes(cfg: &Cfg) -> [usize; 2] {
    cfg.kda.map_or([0; 2], |k| [k.num_heads * k.head_k_dim * k.head_v_dim * 4, (k.conv_kernel - 1) * channels(cfg) * 4])
}

fn channels(cfg: &Cfg) -> usize {
    cfg.kda.map_or(0, |k| k.num_heads * (2 * k.head_k_dim + k.head_v_dim))
}

/// The matrices of a delta layer.
pub(super) fn mats_of(w: &KdaWeights) -> Vec<&QTensor> {
    let mut m = vec![&w.q_proj, &w.k_proj, &w.v_proj, &w.f_a, &w.o_proj];
    m.extend(&w.f_b);
    match &w.gate {
        KdaOutGate::Full(g) => m.push(g),
        KdaOutGate::LowRank(a, b) => m.extend([a, b]),
    }
    m
}

/// Bytes of a layer's states, all seats.
pub(super) fn states(cfg: &Cfg) -> usize {
    seats(cfg) * state_bytes(cfg).iter().sum::<usize>()
}

/// Where a few rows' launches of a delta layer write to; for a prompt's rows the same.
pub(super) struct DeskD {
    yc: Buf,
    cq: Buf,
    yf: Buf,
    yg: Buf,
    yb: Buf,
    o: Buf,
}

impl DeskD {
    pub(super) fn new(cfg: &Cfg, rows: usize, pool: &mut BufPool) -> Res<Option<Self>> {
        let Some(k) = cfg.kda else { return Ok(None) };
        let n = rows.min(TOGETHER).max(STEP);
        let mut f4 = |x: usize| pool.alloc(n * x * 4 + 64);
        Ok(Some(Self { yc: f4(channels(cfg))?, cq: f4(channels(cfg))?, yf: f4(k.num_heads * XK)?, yg: f4(said(cfg))?, yb: f4(k.num_heads)?, o: f4(said(cfg))? }))
    }
}

pub(super) fn delta_dev(c: &Ctx, st: &mut State, w: &KdaWeights, cfg: &Cfg, desk: Option<&DeskD>, ya: u64) -> Res<DeltaD> {
    let (Some(kc), Some(o)) = (cfg.kda, desk) else { return Err("a delta layer without its heads".into()) };
    let (KdaOutGate::Full(g), None, Some(lower)) = (&w.gate, &w.f_b, w.gate_lower_bound) else { return Err("a delta layer of another kind".into()) };
    let (nh, kd, vd, cd, dim) = (kc.num_heads, kc.num_heads * XK, said(cfg), channels(cfg), cfg.dim);
    let [q, k, v, f, g, out] = [&w.q_proj, &w.k_proj, &w.v_proj, &w.f_a, g, &w.o_proj].map(|t| tiles(c, st, t));
    let (q, k, v, f, g, out) = (q?, k?, v?, f?, g?, out?);
    let rows = [(&q, kd), (&k, kd), (&v, vd), (&f, kd), (&g, vd)];
    let b = &w.b_proj;
    if rows.iter().any(|(m, r)| m.rows != *r || m.cols != dim) || (b.rows(), b.cols()) != (nh, dim) || out.rows != dim || out.cols != vd || w.a_log.len() != nh || w.dt_bias.len() != kd || w.o_norm.len() != kc.head_v_dim {
        return Err("a delta layer outside the geometry".into());
    }
    let taps: Vec<f32> = [&w.conv_q, &w.conv_k, &w.conv_v].into_iter().flatten().copied().collect();
    if taps.len() != cd * kc.conv_kernel {
        return Err("a delta layer's convolutions outside the geometry".into());
    }
    let mut beta = vec![0f32; nh * dim];
    beta.chunks_exact_mut(dim).enumerate().for_each(|(r, row)| b.row_f32(r, row));
    let row = |b: &Buf, at: usize| b.ptr + (at * 4) as u64;
    // 16 warps a tile: RTX PRO 6000, a decode row of the five matrices 82 -> 73 us, of the output one 36 -> 21
    let wide = |s: MmaSet| MmaSet { ks16: true, ..s };
    let [s, ring] = state_bytes(cfg).map(|n| Buf::new(seats(cfg) * n + 64));
    Ok(DeltaD {
        set_in: wide(mmaset(&[(&q, row(&o.yc, 0), 0, cd, kd), (&k, row(&o.yc, kd), 0, cd, kd), (&v, row(&o.yc, 2 * kd), 0, cd, vd), (&f, o.yf.ptr, 0, kd, kd), (&g, o.yg.ptr, 0, vd, vd)])?),
        set_o: wide(mmaset(&[(&out, ya, 0, dim, dim)])?),
        q,
        k,
        v,
        f,
        beta: f32b(&beta)?,
        g,
        o: out,
        taps: f32b(&taps)?,
        a_log: f32b(&w.a_log)?,
        dt: f32b(&w.dt_bias)?,
        norm: f32b(&w.o_norm)?,
        lower,
        s: s?,
        ring: ring?,
    })
}

/// The kernels of a delta layer over `n` rows from row `q0` of a pass on, whose products lie in `o`: what its output projection reads,
/// as planes `p` or f16. `segs` conversations are listed from `sg` on. `x`: the rows the heads' gates are still
/// to be made from, 0: they are in `o`.
#[allow(clippy::too_many_arguments)]
unsafe fn rule(c: &Ctx, d: &Dev, cfg: &Cfg, l: &DeltaD, o: &DeskD, at: &Pass, (q0, n): (usize, usize), (sg, segs): (u64, usize), x: u64, p: [u64; 2], o16: u64) -> Res<()> {
    let ([front, scan, out], Some(k)) = (d.fx.own.delta.ok_or("no kernels for a delta layer")?, cfg.kda) else { return Err("no delta layers".into()) };
    let (cd, q0_i, eps) = (channels(cfg), q0 as i32, k.rms_eps as f32);
    unsafe {
        let gates = if x != 0 { k.num_heads } else { 0 };
        c.launch(front, ((cd / XK + gates) as u32, n as u32), 128, 0, kargs!(o.yc.ptr, l.taps.ptr, l.ring.ptr, o.cq.ptr, at.sr, q0_i, l.beta.ptr, x, o.yb.ptr))?;
        let blocks = said(cfg) / 32 + cd / 128;
        c.launch(scan, (blocks as u32, segs as u32), 128, 0, kargs!(o.cq.ptr, o.yf.ptr, o.yb.ptr, l.a_log.ptr, l.dt.ptr, l.lower, l.s.ptr, o.o.ptr, l.ring.ptr, o.yc.ptr, sg, q0_i))?;
        c.launch(out, (k.num_heads as u32, n as u32), k.head_v_dim as u32, 0, kargs!(o.o.ptr, o.yg.ptr, l.norm.ptr, eps, p[0], p[1], o16))
    }
}

/// A delta layer over a few rows, from their planes `p`; what it adds to the stream is left in `ya`.
pub(super) unsafe fn delta(c: &Ctx, d: &Dev, cfg: &Cfg, l: &DeltaD, at: &Pass) -> Res<()> {
    let o = d.few.delta.as_ref().ok_or("a delta layer without its room")?;
    let vd = said(cfg);
    unsafe {
        l.set_in.run(c, &d.hfx, &d.px(cfg.dim), cfg.dim, at.n)?;
        rule(c, d, cfg, l, o, at, (0, at.n), (at.sg, at.segs), d.few.x.ptr, [d.po[0].ptr, d.po[1].ptr], 0)?;
        l.set_o.run(c, &d.hfx, &Planes { p0: d.po[0].ptr, p1: d.po[1].ptr, p2: d.po[1].ptr, stride: vd }, vd, at.n)
    }
}

/// [`delta`] for a prompt's rows, from their f16 rows.
pub(super) unsafe fn delta_big(c: &Ctx, d: &Dev, b: &Big, cfg: &Cfg, l: &DeltaD, at: &Pass, parts: &[Part]) -> Res<()> {
    let o = b.desk.delta.as_ref().ok_or("a delta layer without its room")?;
    let (dim, cd, kd) = (cfg.dim, channels(cfg), l.k.rows);
    let mut sg = at.sg;
    for r0 in (0..at.n).step_by(TOGETHER) {
        let n = TOGETHER.min(at.n - r0);
        let x = b.x16.ptr + (r0 * dim * 2) as u64;
        let segs = pieces(parts, r0, n, n).len();
        unsafe {
            for (m, y, wide) in [(&l.q, o.yc.ptr, cd), (&l.k, o.yc.ptr + (kd * 4) as u64, cd), (&l.v, o.yc.ptr + (2 * kd * 4) as u64, cd), (&l.f, o.yf.ptr, kd), (&l.g, o.yg.ptr, l.g.rows)] {
                wmul_in(c, d, b, m, x, (y, wide), n, 1.0, 0.0)?;
            }
            c.gemm(true, false, cfg.nh, n, dim, 1.0, l.beta.ptr, dim, b.desk.x.ptr + (r0 * dim * 4) as u64, dim, 0.0, o.yb.ptr, cfg.nh, Gemm::F32)?;
            rule(c, d, cfg, l, o, at, (r0, n), (sg, segs), 0, [0; 2], b.o16.ptr)?;
            wmul(c, d, b, &l.o, b.o16.ptr, b.desk.ya.ptr + (r0 * dim * 4) as u64, n, 1.0, 0.0)?;
        }
        sg += (segs * 12) as u64;
    }
    Ok(())
}

/// The keys of the blocks that a pass completes, from its positions' keys and gates, and what it leaves of an unfinished one.
pub(super) unsafe fn blocks(c: &Ctx, d: &Dev, o: &Desk, i: &IdxD, b: &BlockD, at: &Pass) -> Res<()> {
    let [block, ring] = d.fx.own.blocks.ok_or("no kernels for an index over blocks")?;
    let yg = o.ykg.as_ref().ok_or("an index over blocks without its room")?.ptr;
    unsafe {
        if at.whole {
            c.launch(block, (at.n as u32, 1), 256, 0, kargs!(o.yk.ptr, yg, b.ape.ptr, i.kn_w.ptr, i.kn_b.ptr, b.ring.ptr, i.keys.ptr, at.cs, at.cr, at.sr))?;
        }
        c.launch(ring, (at.n as u32, 1), 256, 0, kargs!(o.yk.ptr, yg, b.ring.ptr, at.cs, at.cr, at.sr))
    }
}

/// Bytes of [`table`] for `rows` rows.
pub(super) fn table_bytes(rows: usize) -> usize {
    rows * 16 + (rows.div_ceil(TOGETHER) + 64) * 12
}

/// What the kernels here ask of a row (`sr` in `glm_loop.cu`), then the conversations of every [`TOGETHER`] rows (`sg`): 4 numbers a
/// row, 3 a conversation.
pub(super) fn table(parts: &[Part]) -> Vec<i32> {
    let n: usize = parts.iter().map(|p| p.n).sum();
    let (mut rows, mut segs, mut head) = (Vec::with_capacity(n * 4), Vec::new(), 0);
    for p in parts {
        for r in head..head + p.n {
            let first = head.max(r / TOGETHER * TOGETHER);
            rows.extend([p.seat, first, p.pos0 + p.n, head].map(|x| x as i32));
            if r == first {
                segs.extend([p.seat, first, (head + p.n).min((r / TOGETHER + 1) * TOGETHER) - first].map(|x| x as i32));
            }
        }
        head += p.n;
    }
    rows.extend(segs);
    rows
}

/// How a conversation's state was behind the first `pos` tokens; the bytes of every card.
#[derive(Default)]
pub(super) struct Mark {
    pos: Option<usize>,
    host: Vec<HostArena>,
}

/// Where the states of the seats stand, and to where they can go back.
pub(super) struct Stands {
    now: Vec<Option<usize>>,
    marks: Vec<Mark>,
}

impl Stands {
    pub(super) fn new(cfg: &Cfg) -> Self {
        let n = if cfg.kda.is_some() || cfg.block > 1 { seats(cfg) } else { 0 };
        Self { now: vec![None; n], marks: (0..n).map(|_| Mark::default()).collect() }
    }

    /// Seat `seat` is about to go on at `pos`: its state is brought there, and is nowhere until [`Self::went`]. False: it cannot be.
    pub(super) fn go(&mut self, devs: &[Dev], cfg: &Cfg, seat: usize, pos: usize) -> Res<bool> {
        if self.now.is_empty() {
            return Ok(true);
        }
        let stood = self.now[seat].take();
        if pos == 0 {
            self.marks[seat].pos = None;
            for d in devs {
                let _on = CardGuard::enter(d.c);
                for (at, len) in d.state(cfg, seat) {
                    unsafe { cu::memset_d8_async(at, 0, len, d.c.stream).map_err(derr)? };
                }
            }
            return Ok(true);
        }
        if stood == Some(pos) {
            return Ok(true);
        }
        let mark = &self.marks[seat];
        if mark.pos != Some(pos) {
            return Ok(false);
        }
        for (d, host) in devs.iter().zip(&mark.host) {
            let _on = CardGuard::enter(d.c);
            let mut from = 0;
            for (at, len) in d.state(cfg, seat) {
                unsafe { put_async(at, host.host_read(from, len).ok_or("a mark shorter than the state")?, d.c.stream)? };
                from += len;
            }
        }
        Ok(true)
    }

    /// A pass has taken seat `seat` to `pos`; `mark`: it can come back there. The copies are through with the cards' streams.
    pub(super) fn went(&mut self, devs: &[Dev], cfg: &Cfg, seat: usize, pos: usize, mark: bool) -> Res<()> {
        if self.now.is_empty() {
            return Ok(());
        }
        self.now[seat] = Some(pos);
        if !mark {
            return Ok(());
        }
        let m = &mut self.marks[seat];
        m.pos = None;
        for (i, d) in devs.iter().enumerate() {
            let _on = CardGuard::enter(d.c);
            let state = d.state(cfg, seat);
            if m.host.len() == i {
                m.host.push(HostArena::new(state.iter().map(|s| s.1).sum::<usize>().max(1))?);
            }
            let mut to = 0;
            for (at, len) in state {
                // SAFETY: nobody reads it before the stream is through.
                unsafe { get_async(m.host[i].host_mut(to, len).ok_or("no room for a mark")?, at, d.c.stream)? };
                to += len;
            }
        }
        m.pos = Some(pos);
        Ok(())
    }
}

impl Dev {
    /// What a seat has beside its keys and values: where it lies, and its bytes.
    fn state(&self, cfg: &Cfg, seat: usize) -> Vec<(u64, usize)> {
        let [s, ring] = state_bytes(cfg);
        let of = |l: &LayerD| match &l.mix {
            MixD::Delta(x) => vec![(x.s.ptr, s), (x.ring.ptr, ring)],
            MixD::Latent(x) => x.ix.iter().filter_map(|i| i.blocks.as_ref()).map(|b| (b.ring.ptr, ring_bytes(cfg))).collect(),
        };
        self.layers.iter().flatten().flat_map(of).map(|(b, len)| (b + (seat * len) as u64, len)).collect()
    }
}

/// The heads' maps of a layer as f16 rows, for the kernels compiled with `MAPS`.
pub(super) fn maps(a: &Attn, cfg: &Cfg) -> Res<Buf> {
    let w = a.maps(cfg, Some(crate::nemochonk_host::host_pool())).map_err(|e| e.to_string())?;
    let b: Vec<u8> = w.iter().flat_map(|&x| cortiq_core::quant::f32_to_f16(x).to_le_bytes()).collect();
    Buf::from_slice(&b)
}

/// The layer's mixer has a state of its own.
pub(super) fn is_delta(l: &Layer) -> bool {
    matches!(l.mix, Mix::Delta(_))
}
