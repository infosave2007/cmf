//! What Ling-3.3-flash (`crate::ling3`) has beside GLM-5.4 on this stack (`glm_loop_delta.wgsl`; the CUDA twin is
//! `gpu_cuda::hyb::glm_loop::delta`): the layers of Kimi delta attention, the index over blocks of positions, and the state behind a
//! conversation's last token, which no position keeps.
//!
//! A seat has the delta layers' states and the last rows of their convolutions, and what the index knows of a block that is not
//! complete, in one stretch of `S`. A conversation goes on from where that stands, or from its mark: a copy of how it was behind
//! its last prompt, in the host's memory where the card can reach it.

use super::*;
use crate::linear_core::{KdaOutGate, KdaWeights};

/// Key channels of a head.
pub(super) const XK: usize = 128;
/// Seats beside those of the conversations that are answered at once: one is dearer than GLM's.
const BESIDE: usize = 2;
const TEXT: &str = include_str!("../glm_loop_delta.wgsl");

/// The model has any of it.
pub(super) fn own(cfg: &Cfg) -> bool {
    cfg.kda.is_some() || cfg.block > 1 || cfg.groups.1 < cfg.groups.0
}

/// Seats of the stack.
pub(super) fn seats(cfg: &Cfg) -> usize {
    crate::glm_loop_talks::talks() + if cfg.kda.is_some() { BESIDE } else { SPARE }
}

/// The model fits these kernels.
pub(super) fn admits(cfg: &Cfg, layers: &[Layer]) -> Res<()> {
    if let Some(k) = cfg.kda
        && (k.head_k_dim != XK || !matches!(k.head_v_dim, 64 | 128) || k.num_heads % 8 != 0 || channels(cfg) % 1024 != 0 || !(2..=16).contains(&k.conv_kernel))
    {
        return Err(format!("{} delta heads of {} and {} channels over {} rows", k.num_heads, k.head_k_dim, k.head_v_dim, k.conv_kernel));
    }
    if cfg.block > 1 && (cfg.ix_hd > 1024 || !cfg.topk.is_multiple_of(cfg.block)) {
        return Err(format!("an index over blocks of {}", cfg.block));
    }
    let uneven = |l: &Layer| matches!(&l.ffn, Ffn::Moe(m) if m.experts.len() != cfg.experts);
    if cfg.groups.1 < cfg.groups.0 && (cfg.experts % cfg.groups.0 != 0 || cfg.groups.0 > 256 || layers.iter().any(uneven)) {
        return Err(format!("{} experts in {} groups", cfg.experts, cfg.groups.0));
    }
    Ok(())
}

/// The kernels' text, with the sum over four threads in a row.
pub(super) fn source(sg: bool) -> String {
    let quad = if sg {
        "fn quad_sum(lid: u32, v: f32) -> f32 {\n    let t = v + subgroupShuffleXor(v, 2u);\n    return t + subgroupShuffleXor(t, 1u);\n}\n"
    } else {
        "fn quad_sum(lid: u32, v: f32) -> f32 {\n    ws[lid] = v;\n    workgroupBarrier();\n    let b = lid & ~3u;\n    let t = ws[b] + ws[b + 1u] + ws[b + 2u] + ws[b + 3u];\n    \
         workgroupBarrier();\n    return t;\n}\n"
    };
    quad.to_string() + TEXT
}

fn channels(cfg: &Cfg) -> usize {
    cfg.kda.map_or(0, |k| k.num_heads * (2 * k.head_k_dim + k.head_v_dim))
}

/// 16-byte words of a delta layer's state and of its ring.
fn layer_words(cfg: &Cfg) -> [usize; 2] {
    cfg.kda.map_or([0; 2], |k| [k.num_heads * k.head_k_dim * k.head_v_dim / 4, (k.conv_kernel - 1) * channels(cfg) / 4])
}

fn block_words(cfg: &Cfg) -> usize {
    cfg.block * (2 * cfg.ix_hd + cfg.rope) / 4
}

/// 16-byte words of a conversation's state.
pub(super) fn seat_words(cfg: &Cfg, layers: &[Layer]) -> usize {
    let of = |l: &Layer| match &l.mix {
        Mix::Delta(_) => layer_words(cfg).iter().sum(),
        Mix::Latent(a) => a.ix.as_ref().and_then(|i| i.blocks.as_ref()).map_or(0, |_| block_words(cfg)),
    };
    layers.iter().map(of).sum()
}

/// Bytes of all the seats' states.
pub(super) fn states(cfg: &Cfg, layers: &[Layer]) -> u64 {
    (seats(cfg) * seat_words(cfg, layers) * 16) as u64
}

/// The next `words` of a conversation's state are a layer's; where they lie of the first seat's.
fn take(own: &mut u32, words: usize) -> u32 {
    let at = *own;
    *own += words as u32;
    at
}

/// The heads' maps of a layer as f16 rows, for the kernels with `MAPS`.
pub(super) fn maps(lay: &mut Lay, a: &Attn, cfg: &Cfg) -> Res<At> {
    if cfg.block == 1 {
        return Err("heads' maps apart".into());
    }
    let half = |x: f32| u32::from(cortiq_core::quant::f32_to_f16(x));
    let w = a.maps(cfg, Some(crate::nemochonk_host::host_pool())).map_err(|e| e.to_string())?;
    // two finite f16 never look like a NaN of f32
    lay.data(w.chunks_exact(2).map(|p| f32::from_bits(half(p[0]) | half(p[1]) << 16)).collect())
}

/// The index's gate, and where a seat keeps the positions of the block that is not complete.
pub(super) struct BlockD {
    pub gate: Mat,
    ape: At,
    ring: u32,
}

impl BlockD {
    pub(super) fn new(lay: &mut Lay, b: &crate::glm_loop::Blocks, cfg: &Cfg, own: &mut u32) -> Res<Self> {
        if b.gate.rows() != cfg.ix_hd || b.ape.len() != cfg.block * cfg.ix_hd {
            return Err("the index's gate outside the geometry".into());
        }
        Ok(Self { gate: lay.qt(&b.gate)?, ape: lay.vec(&b.ape)?, ring: take(own, block_words(cfg)) })
    }
}

/// A delta layer on the card.
pub(super) struct DeltaD {
    q: Mat,
    k: Mat,
    v: Mat,
    f: Mat,
    b: Mat,
    g: Mat,
    o: Mat,
    /// q | k | v by row, the oldest one first: a weight a channel.
    taps: At,
    a_log: At,
    dt: At,
    norm: At,
    lower: f32,
    state: u32,
    ring: u32,
}

impl DeltaD {
    pub(super) fn new(lay: &mut Lay, w: &KdaWeights, cfg: &Cfg, own: &mut u32) -> Res<Self> {
        let k = cfg.kda.ok_or("a delta layer without its heads")?;
        let (KdaOutGate::Full(g), None, Some(lower)) = (&w.gate, &w.f_b, w.gate_lower_bound) else { return Err("a delta layer of another kind".into()) };
        let (nh, kd, vd, cd) = (k.num_heads, k.num_heads * XK, k.num_heads * k.head_v_dim, channels(cfg));
        let rows = [(&w.q_proj, kd), (&w.k_proj, kd), (&w.v_proj, vd), (&w.f_a, kd), (&w.b_proj, nh), (g, vd)];
        let odd = rows.iter().any(|(m, r)| m.rows() != *r || m.cols() != cfg.dim) || w.o_proj.rows() != cfg.dim || w.o_proj.cols() != vd;
        let own_taps: Vec<f32> = [&w.conv_q, &w.conv_k, &w.conv_v].into_iter().flatten().copied().collect();
        if odd || w.a_log.len() != nh || w.dt_bias.len() != kd || w.o_norm.len() != k.head_v_dim || own_taps.len() != cd * k.conv_kernel {
            return Err("a delta layer outside the geometry".into());
        }
        let taps = (0..k.conv_kernel).flat_map(|j| own_taps.iter().skip(j).step_by(k.conv_kernel).copied()).collect();
        let [state, ring] = layer_words(cfg).map(|n| take(own, n));
        Ok(Self {
            q: lay.qt(&w.q_proj)?,
            k: lay.qt(&w.k_proj)?,
            v: lay.qt(&w.v_proj)?,
            f: lay.qt(&w.f_a)?,
            b: lay.qt(&w.b_proj)?,
            g: lay.qt(g)?,
            o: lay.qt(&w.o_proj)?,
            taps: lay.data(taps)?,
            a_log: lay.vec(&w.a_log)?,
            dt: lay.vec(&w.dt_bias)?,
            norm: lay.vec(&w.o_norm)?,
            lower,
            state,
            ring,
        })
    }
}

/// Working memory of a pass for all this: vec4 offsets in `A`, words in `U`.
#[derive(Default)]
pub(super) struct Desk {
    /// the heads' gates and those of the index
    pub hg: u32,
    pub ikg: u32,
    yc: u32,
    cq: u32,
    yf: u32,
    yg: u32,
    yb: u32,
    o: u32,
    /// the blocks a row has chosen; by row two words of which the second is the last complete block it has
    pub blocks: u32,
    pub kr: u32,
    /// a row's conversation, the conversations (`sr` and `sg` in `glm_loop_delta.wgsl`)
    sr: u32,
    sg: u32,
}

impl Desk {
    pub(super) fn new(cfg: &Cfg, rows: usize, take_a: &mut dyn FnMut(usize) -> u32, take_u: &mut dyn FnMut(usize) -> u32) -> Self {
        if !own(cfg) {
            return Self::default();
        }
        let (kd, vd, nh) = cfg.kda.map_or((0, 0, 0), |k| (k.num_heads * XK, k.num_heads * k.head_v_dim, k.num_heads));
        Self {
            hg: take_a(rows * cfg.nh),
            ikg: take_a(rows * cfg.ix_hd),
            yc: take_a(rows * channels(cfg)),
            cq: take_a(rows * channels(cfg)),
            yf: take_a(rows * kd),
            yg: take_a(rows * vd),
            yb: take_a(rows * nh),
            o: take_a(rows * vd),
            blocks: take_u(rows * cfg.topk / cfg.block),
            kr: take_u(rows * 2),
            sr: take_u(rows * 4),
            sg: take_u(rows * 4),
        }
    }

    /// Whose rows a pass has.
    pub(super) fn tell(&self, c: &Ctx, d: &Dev, cfg: &Cfg, parts: &[Part]) {
        let (mut kr, mut sr, mut sg, mut head) = (Vec::new(), Vec::new(), Vec::new(), 0);
        for p in parts {
            let own = [p.seat, p.pos0 + p.n, head, p.n].map(|x| x as u32);
            for i in 0..p.n {
                kr.extend([0, (((p.pos0 + i + 1) / cfg.block) as u32).wrapping_sub(1)]);
                sr.extend(own);
            }
            sg.extend([own[0], own[2], own[3], 0]);
            head += p.n;
        }
        for (at, v) in [(self.kr, kr), (self.sr, sr), (self.sg, sg)] {
            c.queue.write_buffer(&d.u, u64::from(at) * 4, bytemuck::cast_slice(&v));
        }
    }
}

/// A delta layer over a pass's rows from `x`; what it adds to the stream is left in `ya`.
pub(super) fn go_through(d: &Dev, cfg: &Cfg, l: &DeltaD, at: &Pass, out: &mut Vec<Go>) {
    let Some(k) = cfg.kda else { return };
    let (m, o, n, cd) = (&d.room, &d.room.own, at.n, channels(cfg));
    let (kd, vd) = (l.k.rows, l.v.rows);
    let into = |w, y_f, ys_f| Mv { m: w, x_f: m.x, xs_f: cfg.dim / 4, y_f, ys_f };
    let list = [
        into(&l.q, o.yc, cd / 4),
        into(&l.k, o.yc + (kd / 4) as u32, cd / 4),
        into(&l.v, o.yc + (kd / 2) as u32, cd / 4),
        into(&l.f, o.yf, kd / 4),
        into(&l.g, o.yg, vd / 4),
        into(&l.b, o.yb, l.b.rows / 4),
    ];
    products(d, &list, n, out);
    let [ts, tw] = seg(l.taps);
    out.push(go(G::Kfront, &[[o.yc, o.cq, l.ring, o.sr], [ts, tw, 0, 0]], [cd / 1024, n, 1]));
    let ([asg, aw], [ds, dw], [ns, nw]) = (seg(l.a_log), seg(l.dt), seg(l.norm));
    out.push(go(G::Kscan, &[[o.cq, o.yf, o.yb, o.o], [asg, aw, ds, dw], [l.lower.to_bits(), l.state, o.sg, 0]], [vd / 64, at.talks, 1]));
    out.push(go(G::Kring, &[[o.yc, l.ring, o.sg, 0]], [cd / 1024, at.talks, 1]));
    out.push(go(G::Kout, &[[o.o, o.yg, ns, nw], [(k.rms_eps as f32).to_bits(), 0, 0, 0]], [k.num_heads / 8, n, 1]));
    push(d, &[(&l.o, o.o, m.ya)], n, out);
}

/// The keys of the blocks that a pass completes, from its positions' keys and gates, and what it leaves of an unfinished one.
pub(super) fn blocks(m: &Room, i: &IdxD, b: &BlockD, at: &Pass, out: &mut Vec<Go>) {
    if at.whole {
        let p = [[m.ik, m.own.ikg, b.ring, i.keys], [i.kn_w.seg, i.kn_w.w, i.kn_b.seg, i.kn_b.w], [b.ape.seg, b.ape.w, at.cs, at.cr], [m.own.sr, 0, 0, 0]];
        out.push(go(G::Iblock, &p, [at.n, 1, 1]));
    }
    out.push(go(G::Iring, &[[m.ik, m.own.ikg, b.ring, at.cs], [at.cr, m.own.sr, 0, 0]], [at.n, 1, 1]));
}

/// Where the states of the seats stand, and to where they can go back.
pub(super) struct Stands {
    now: Vec<Option<usize>>,
    marks: Vec<(Option<usize>, Option<wgpu::Buffer>)>,
    /// the first seat's words in `S`, and how many bytes each has
    first: u32,
    bytes: u64,
}

impl Stands {
    pub(super) fn new(cfg: &Cfg, layers: &[Layer], first: u32) -> Self {
        let bytes = seat_words(cfg, layers) as u64 * 16;
        let n = if bytes > 0 { seats(cfg) } else { 0 };
        Self { now: vec![None; n], marks: (0..n).map(|_| (None, None)).collect(), first, bytes }
    }

    fn at(&self, seat: usize) -> u64 {
        u64::from(self.first) * 16 + seat as u64 * self.bytes
    }

    /// Seat `seat` is about to go on at `pos`: its state is brought there, and is nowhere until [`Self::went`]. False: it cannot be.
    pub(super) fn go(&mut self, c: &Ctx, s: &wgpu::Buffer, seat: usize, pos: usize) -> bool {
        if self.now.is_empty() {
            return true;
        }
        let stood = self.now[seat].take();
        if pos > 0 && stood == Some(pos) {
            return true;
        }
        let at = self.at(seat);
        let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gl-state") });
        if pos == 0 {
            self.marks[seat].0 = None;
            enc.clear_buffer(s, at, Some(self.bytes));
        } else {
            match &self.marks[seat] {
                (Some(p), Some(b)) if *p == pos => enc.copy_buffer_to_buffer(b, 0, s, at, self.bytes),
                _ => return false,
            }
        }
        c.queue.submit(Some(enc.finish()));
        true
    }

    /// A pass has taken seat `seat` to `pos`; `mark`: it can come back there.
    pub(super) fn went(&mut self, c: &Ctx, s: &wgpu::Buffer, seat: usize, pos: usize, mark: bool) -> Res<()> {
        if self.now.is_empty() {
            return Ok(());
        }
        self.now[seat] = Some(pos);
        if !mark {
            return Ok(());
        }
        let (at, bytes) = (self.at(seat), self.bytes);
        let m = &mut self.marks[seat];
        let buf = m.1.get_or_insert_with(|| {
            let usage = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
            host_mem::sysmem_buffer(&c.device, bytes, false).map_or_else(|| c.device.create_buffer(&wgpu::BufferDescriptor { label: Some("gl-mark"), size: bytes, usage, mapped_at_creation: false }), |b| b.buffer)
        });
        let mut enc = c.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gl-state") });
        enc.copy_buffer_to_buffer(s, at, buf, 0, bytes);
        c.queue.submit(Some(enc.finish()));
        m.0 = Some(pos);
        Ok(())
    }
}
