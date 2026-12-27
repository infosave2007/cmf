//! The DFlash 2 block drafter of a Qwen4 stack, on the stack's own card (`qwen4_dflash.cu`).
//!
//! The sidecar (`<stem>.dflash.cmf`, `cortiq convert --dflash-sidecar`) holds a few Qwen3-shaped layers that draft a
//! block of tokens in one pass (`crate::dflash` has the host block and the arithmetic). What differs on a Qwen4 target:
//!
//! - the tap of target layer `t` is the row its successor's attention half takes, the hyper-connection's fold of the
//!   state after layer `t` (`Core::hc_mix_inj` leaves it in `s.folded`), since the streams themselves are no row;
//! - the block may be causal (`Geometry::causal`), and it then runs only the rows a round asks for.
//!
//! Nothing but the anchor's embedding row and the drafted ids crosses the bus: the taps are copied inside the target's
//! pass, every pass that stands or may stand turns its rows into keys and values of the drafter's rings (`flash_keep`),
//! and the target's head, the top candidates and the selector's walk run on the card. A window's refused rows land at
//! positions the next round writes before it reads them, so the rings need no rollback.

use super::*;
use crate::dflash::Parts;

/// Rows of a chunk whose taps are kept: the last ones, as far back as a window reads.
/// Context rows tapped into the draft attention rings (`q4_df_tap`).
pub(super) const TAP_ROWS: usize = 2048;
/// Parts of a logits row for the top candidates' first stage (`q4_tk_part`).
const TK_PARTS: usize = 64;

struct Lay {
    in_norm: Buf,
    post_norm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    base_a: Buf,
    base_m: Buf,
    conv_a: DevMat,
    conv_m: DevMat,
    q: DevMat,
    k: DW,
    v: DW,
    o: DevMat,
    gate: DevMat,
    up: DevMat,
    down: DevMat,
    /// The context's keys and values `[key head][cap][head dim]`, a position at `position % cap`.
    ck: Buf,
    cv: Buf,
    window: usize,
    rotary: bool,
}

/// The drafter on the card.
pub(super) struct Flash {
    layers: Vec<Lay>,
    /// `slot_of[layer]`: the tap slot that reads the fold of this target layer's attention half (the output of the
    /// layer before it).
    slot_of: Vec<Option<usize>>,
    pub(super) block: usize,
    causal: bool,
    tw: usize,
    ffn: usize,
    nh: usize,
    kv: usize,
    hd: usize,
    kn: usize,
    gs: usize,
    rank: usize,
    top: usize,
    cap: usize,
    eps: f32,
    fc: DW,
    hidden_norm: Buf,
    norm: Buf,
    inv: Buf,
    sel: DevMat,
    pred: Buf,
    succ: Buf,
    /// The embedding rows of the mask token, `block - 1` of them.
    mask: Buf,
    /// The positions the rings hold: `from .. to`.
    from: usize,
    to: usize,
    // scratch: the joined taps (f16 and small-row f32), the context rows, a block's rows
    taps: Buf,
    taps_f: Buf,
    t: Buf,
    tn: Buf,
    tnh: Buf,
    kvt: Buf,
    h: Buf,
    x: Buf,
    xc: Buf,
    dyn_: Buf,
    qx: Buf,
    kx: Buf,
    vx: Buf,
    y: Buf,
    blk: Buf,
    g: Buf,
    u: Buf,
    hp: Buf,
    cand: Buf,
    ms: Buf,
    rec: Buf,
    res: Buf,
    res_pin: Option<Pinned>,
    meta: Buf,
    graphs: HashMap<(usize, usize, usize), Graph>,
    keep_meta: Buf,
    keep_graphs: HashMap<usize, Graph>,
}

/// Local tap staging on an earlier card in a multi-GPU stack (`CMF_QWEN_MULTI_DFLASH=1`).
pub(super) struct TapRelay {
    pub(super) local_slot_of: Vec<Option<usize>>,
    pub(super) global_slots: Vec<i32>,
    pub(super) tw_local: usize,
    pub(super) stride_bytes: usize,
    pub(super) stage: Buf,
    pub(super) ack_ev: cs::CUevent,
    pub(super) ack_armed: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

unsafe impl Send for TapRelay {}

/// Upstream tap receiver bound on the last card (holds DFlash).
pub(super) struct TapRecv {
    pub(super) src_ctx: cs::CUcontext,
    pub(super) src_ptr: u64,
    pub(super) src_stride_bytes: usize,
    pub(super) done_ev: cs::CUevent,
    pub(super) k_local: usize,
    pub(super) tw_local: usize,
    pub(super) dst: Buf,
    pub(super) slots_dev: Buf,
    pub(super) ack_ev: cs::CUevent,
    pub(super) ack_armed: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

unsafe impl Send for TapRecv {}

impl Drop for TapRecv {
    fn drop(&mut self) {
        if !self.ack_ev.is_null() {
            let _ = unsafe { cu::event::destroy(self.ack_ev) };
        }
    }
}

impl Build {
    /// The drafter's weights, rings and scratch on the card; `mask`: the target's embedding row of the mask token.
    pub(super) fn flash(&mut self, p: &Parts, d: &Dims, n_layers: usize, mask: &[f32]) -> Res<Flash> {
        let g = &p.g;
        let refuse = [
            (!self.half || !small_on(), "the fast precision and the small path (CMF_CUDA_PRECISION, CMF_QWEN_CUDA_SMALL)"),
            (g.hidden != d.h || g.vocab != d.vocab, "a target of its width and vocabulary"),
            (g.block > SMALL_ROWS, "blocks of at most eight rows"),
            (g.taps.iter().any(|&t| t + 1 >= n_layers), "taps before the target's last layer"),
            (g.head_dim > 256 || !g.head_dim.is_multiple_of(32) || !g.selector_rank.is_multiple_of(32), "heads and a selector rank of whole warps"),
            (g.selector_top > 32 || g.conv_kernel == 0, "at most 32 candidates a row"),
            ((0..g.layers).any(|l| g.window_of(l) == 0 || g.window_of(l) > TAP_ROWS), "sliding windows of at most 2048 positions"),
            (mask.len() != d.h, "the mask token's embedding row"),
        ];
        if let Some((_, what)) = refuse.iter().find(|(bad, _)| *bad) {
            return Err(format!("the DFlash drafter takes {what}"));
        }
        let h0 = self.held;
        let (hs, tw, ffn, qd, kd) = (g.hidden, g.tap_width(), g.intermediate, g.heads * g.head_dim, g.kv_heads * g.head_dim);
        let cap = (TAP_ROWS + SMALL_ROWS).next_power_of_two();
        let mut layers = Vec::with_capacity(g.layers);
        for (li, l) in p.layers.iter().enumerate() {
            let mut mat = |t: &QTensor, what: &str| -> Res<DevMat> {
                match self.dw(t, what)? {
                    DW::Q8(m) if m.kind == 7 => Ok(m),
                    DW::Q4(m) => Ok(m),
                    _ => Err(format!("the DFlash drafter's {what} is not q8_2f or q4tp: write the sidecar with --quant q8_2f")),
                }
            };
            let (conv_a, conv_m) = (mat(&l.attn_proj, "kernel projection")?, mat(&l.mlp_proj, "kernel projection")?);
            let (q, o) = (mat(&l.q, "q_proj")?, mat(&l.o, "o_proj")?);
            let (gate, up, down) = (mat(&l.gate, "gate_proj")?, mat(&l.up, "up_proj")?, mat(&l.down, "down_proj")?);
            let (k, v) = (DW::of(mat(&l.k, "k_proj")?), DW::of(mat(&l.v, "v_proj")?));
            layers.push(Lay {
                in_norm: self.f32buf(&l.in_norm)?,
                post_norm: self.f32buf(&l.post_norm)?,
                q_norm: self.f32buf(&l.q_norm)?,
                k_norm: self.f32buf(&l.k_norm)?,
                base_a: self.f32buf(&l.attn_base)?,
                base_m: self.f32buf(&l.mlp_base)?,
                conv_a,
                conv_m,
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
                ck: self.zeroed(cap * kd)?,
                cv: self.zeroed(cap * kd)?,
                window: g.window_of(li),
                rotary: g.rotary(li),
            });
        }
        let mut slot_of = vec![None; n_layers];
        for (j, &t) in g.taps.iter().enumerate() {
            slot_of[t + 1] = Some(j);
        }
        let bytes_of = |b: &[u8]| -> Res<Buf> { Buf::from_slice(b) };
        let (pred, succ) = (bytes_of(p.pred())?, bytes_of(p.succ())?);
        self.held += (pred.bytes + succ.bytes) as u64;
        let rows: Vec<f32> = (1..g.block).flat_map(|_| mask.iter().copied()).collect();
        let conv_rows = 2 * g.conv_kernel * (hs / g.conv_group);
        let n = SMALL_ROWS;
        let f = Flash {
            slot_of,
            block: g.block,
            causal: g.causal,
            tw,
            ffn,
            nh: g.heads,
            kv: g.kv_heads,
            hd: g.head_dim,
            kn: g.conv_kernel,
            gs: g.conv_group,
            rank: g.selector_rank,
            top: g.selector_top,
            cap,
            eps: g.eps as f32,
            fc: self.dw(&p.fc, "fc")?,
            hidden_norm: self.f32buf(&p.hidden_norm)?,
            norm: self.f32buf(&p.norm)?,
            inv: self.f32buf(&p.inv_freq)?,
            sel: match self.dw(&p.sel, "the selector's projection")? {
                DW::Q8(m) if m.kind == 7 => m,
                _ => return Err("the DFlash selector's projection is not q8_2f".into()),
            },
            pred,
            succ,
            mask: self.f32buf(&rows)?,
            from: 0,
            to: 0,
            taps: self.buf(TAP_ROWS * tw * 2)?,
            taps_f: self.buf(SMALL_ROWS * tw * 4)?,
            t: self.buf(TAP_ROWS * hs * 4)?,
            tn: self.buf(TAP_ROWS * hs * 4)?,
            tnh: self.buf(TAP_ROWS * hs * 2)?,
            kvt: self.buf((2 * TAP_ROWS).max(2 * g.layers * n) * kd * 4)?,
            h: self.buf(n * hs * 4)?,
            x: self.buf(n * hs * 4)?,
            xc: self.buf(n * hs * 4)?,
            dyn_: self.buf(n * conv_rows * 4)?,
            qx: self.buf(n * qd * 4)?,
            kx: self.buf(n * kd * 4)?,
            vx: self.buf(n * kd * 4)?,
            y: self.buf(n * qd * 4)?,
            blk: self.buf(n * hs * 4)?,
            g: self.buf(n * ffn * 4)?,
            u: self.buf(n * ffn * 4)?,
            hp: self.buf(n * g.selector_rank * 4)?,
            cand: self.buf(n * TK_PARTS * 2 * g.selector_top * 4)?,
            ms: self.buf(n * TK_PARTS * 3 * 4)?,
            rec: self.buf(n * (2 * g.selector_top + 1) * 4)?,
            res: self.buf((2 * n + n * 2 * g.selector_top) * 4)?,
            res_pin: Pinned::new((2 * n + n * 2 * g.selector_top) * 4),
            meta: self.buf((2 + g.layers + 1 + n) * 4)?,
            graphs: HashMap::new(),
            keep_meta: self.buf(4)?,
            keep_graphs: HashMap::new(),
            layers,
        };
        eprintln!(
            "qwen4 cuda: DFlash drafter on: {} layers on the target's layers {:?}, blocks of {}, {:.0} MiB",
            g.layers,
            g.taps,
            g.block,
            (self.held - h0) as f64 / (1u64 << 20) as f64
        );
        Ok(f)
    }

    /// Build a tap relay on an earlier card (`lo..hi`) if any DFlash tap target layer lies inside it.
    pub(super) fn flash_relay(&mut self, p: &Parts, d: &Dims, n_layers: usize, lo: usize, hi: usize, ring_slots: usize) -> Res<Option<TapRelay>> {
        let g = &p.g;
        if !self.half
            || !small_on()
            || g.hidden != d.h
            || g.vocab != d.vocab
            || g.block > SMALL_ROWS
            || g.taps.iter().any(|&t| t + 1 >= n_layers)
        {
            return Ok(None);
        }
        let n_seg = hi.saturating_sub(lo);
        let mut local_slot_of = vec![None; n_seg];
        let mut global_slots = Vec::new();
        for (j, &t) in g.taps.iter().enumerate() {
            let gl = t + 1;
            if gl >= lo && gl < hi {
                local_slot_of[gl - lo] = Some(global_slots.len());
                global_slots.push(j as i32);
            }
        }
        if global_slots.is_empty() {
            return Ok(None);
        }
        let tw_local = global_slots.len() * d.h;
        let stride_bytes = TAP_ROWS * tw_local * 2;
        let stage = self.buf(ring_slots.max(1) * stride_bytes)?;
        Ok(Some(TapRelay {
            local_slot_of,
            global_slots,
            tw_local,
            stride_bytes,
            stage,
            ack_ev: std::ptr::null_mut(),
            ack_armed: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }))
    }
}

impl DW {
    fn of(m: DevMat) -> Self {
        if m.kind == 7 { DW::Q8(m) } else { DW::Q4(m) }
    }
}

impl Flash {
    /// A new sequence: the rings hold nothing.
    pub(super) fn forget(&mut self) {
        (self.from, self.to) = (0, 0);
    }

    /// The pass's rows that stand end at `pos`.
    pub(super) fn stand(&mut self, pos: usize) {
        self.to = self.to.min(pos);
    }

    /// The rows of a pass of `n` that are kept, from its end.
    fn kept(n: usize) -> usize {
        n.min(TAP_ROWS)
    }
}

impl Core {
    /// The fold of target layer `li`'s attention half, as it lies in `s.folded`, into the joined taps when the drafter
    /// reads it.
    pub(super) fn flash_tap(&self, f: &Flash, li: usize, n: usize) -> Res<()> {
        let m = Flash::kept(n);
        self.flash_tap_slice(f, li, self.s.folded.ptr + ((n - m) * self.d.h * 4) as u64, m, 0)
    }

    /// Write `m` tapped rows starting at `src` into `f.taps[dst_off..dst_off + m]`.
    pub(super) fn flash_tap_slice(&self, f: &Flash, li: usize, src: u64, m: usize, dst_off: usize) -> Res<()> {
        let Some(slot) = f.slot_of.get(li).copied().flatten() else { return Ok(()) };
        let d = &self.d;
        go!(self.c, self.q.df_tap, (blocks(m * d.h), 1), 256;
            src, f.taps.ptr + (dst_off * f.tw * 2) as u64, m as i32, d.h as i32, f.tw as i32, slot as i32);
        Ok(())
    }

    /// Capture local tap rows from `s.folded` on an earlier card into `TapRelay` (`slot_idx` in `0..ring_slots`).
    pub(super) fn flash_tap_relay(&self, r: &TapRelay, li: usize, n: usize, slot_idx: usize) -> Res<()> {
        let Some(slot) = r.local_slot_of.get(li).copied().flatten() else { return Ok(()) };
        let m = Flash::kept(n);
        let d = &self.d;
        let src = self.s.folded.ptr + ((n - m) * d.h * 4) as u64;
        let dst = r.stage.ptr + (slot_idx * r.stride_bytes) as u64;
        go!(self.c, self.q.df_tap, (blocks(m * d.h), 1), 256;
            src, dst, m as i32, d.h as i32, r.tw_local as i32, slot as i32);
        Ok(())
    }

    /// Gather upstream cards' tapped f16 channels over NVLink/Peer into `f.taps` on the last card before `flash_keep`.
    pub(super) fn flash_recv_taps(&self, f: &Flash, rx: &[TapRecv], n: usize, slot_idx: usize, wait_done_ev: bool) -> Res<()> {
        if rx.is_empty() {
            return Ok(());
        }
        let m = Flash::kept(n);
        let c = self.c;
        let h = self.d.h;
        for r in rx {
            if wait_done_ev {
                unsafe { cs::cuStreamWaitEvent(c.stream, r.done_ev, 0) }.result().map_err(derr)?;
            }
            let bytes = m * r.tw_local * 2;
            let src = r.src_ptr + (slot_idx * r.src_stride_bytes) as u64;
            unsafe { cs::cuMemcpyPeerAsync(r.dst.ptr, c.cuctx, src, r.src_ctx, bytes, c.stream) }.result().map_err(derr)?;
            go!(c, self.q.df_tap_scatter, (blocks(m * r.tw_local), 1), 256;
                r.dst.ptr, f.taps.ptr, r.slots_dev.ptr, m as i32, h as i32, r.k_local as i32, f.tw as i32);
            if wait_done_ev {
                unsafe { cs::cuEventRecord(r.ack_ev, c.stream) }.result().map_err(derr)?;
                r.ack_armed.store(true, Ordering::Release);
            }
        }
        Ok(())
    }

    /// `y [n][h]` = the RMS-normed rows `x` times `w` (an f16 copy into `yh` unless it is 0).
    fn flash_norm(&self, f: &Flash, n: usize, x: u64, w: &Buf, y: u64, yh: u64) -> Res<()> {
        let (h, t4) = (self.d.h, self.d.h.div_ceil(4).next_multiple_of(32));
        if h.is_multiple_of(4) && t4 <= 1024 {
            go!(self.c, self.q.df_norm4, (n as u32, 1), t4; x, w.ptr, y, yh, h as i32, f.eps);
        } else {
            go!(self.c, self.q.df_norm, (n as u32, 1), 256; x, w.ptr, y, yh, h as i32, f.eps);
        }
        Ok(())
    }

    /// Small-row kernel sequence for `flash_keep`, capturing cleanly when `g_mode` reads `at` from `f.keep_meta`.
    fn flash_keep_small_body(&self, f: &Flash, m: usize, at: usize, g_mode: bool) -> Res<()> {
        let (d, c, q) = (&self.d, self.c, self.q);
        let (h, kd) = (d.h, f.kv * f.hd);
        let fc_m = f.fc.mv().ok_or("qwen4 cuda: DFlash fc out of its file form")?;
        go!(c, q.h17_f32, (blocks(f.tw / 8), m as u32), 256; f.taps.ptr, f.taps_f.ptr, m as i32, f.tw as i32);
        self.mvb(&[SOp::mat(fc_m, f.t.ptr)], f.taps_f.ptr, f.tw, f.tw, m)?;
        self.flash_norm(f, m, f.t.ptr, &f.hidden_norm, f.tn.ptr, f.tnh.ptr)?;
        let at_of = |i: usize| f.kvt.ptr + (i * SMALL_ROWS * kd * 4) as u64;
        // the same input for every layer's two projections: up to five of them a launch
        let mut ops: Vec<SOp> = Vec::with_capacity(2 * f.layers.len());
        for (li, l) in f.layers.iter().enumerate() {
            for (j, w) in [&l.k, &l.v].into_iter().enumerate() {
                ops.push(SOp::mat(w.mv().ok_or("qwen4 cuda: a DFlash projection out of its file form")?, at_of(2 * li + j)));
            }
        }
        for part in ops.chunks(5) {
            self.mvb(part, f.tn.ptr, h, h, m)?;
        }
        for (li, l) in f.layers.iter().enumerate() {
            let (ko, vo) = (at_of(2 * li), at_of(2 * li + 1));
            if g_mode {
                go!(c, q.df_ctx_g, (f.kv as u32, m as u32), f.hd;
                    ko, vo, l.k_norm.ptr, f.inv.ptr, l.ck.ptr, l.cv.ptr, f.kv as i32, f.hd as i32, f.cap as i32, f.keep_meta.ptr, l.rotary as i32, f.eps);
            } else {
                go!(c, q.df_ctx, (f.kv as u32, m as u32), f.hd;
                    ko, vo, l.k_norm.ptr, f.inv.ptr, l.ck.ptr, l.cv.ptr, f.kv as i32, f.hd as i32, f.cap as i32, at as i32, l.rotary as i32, f.eps);
            }
        }
        Ok(())
    }

    /// After a pass of `n` rows at `pos0`: its last rows' taps become keys and values of every draft layer.
    pub(super) fn flash_keep(&self, f: &mut Flash, pos0: usize, n: usize) -> Res<()> {
        let (d, c, q) = (&self.d, self.c, self.q);
        let m = Flash::kept(n);
        let at = pos0 + n - m;
        let (h, kd) = (d.h, f.kv * f.hd);
        let small = self.small(m);
        if small && m <= SMALL_ROWS && f.fc.mv().is_some() && f.tw.is_multiple_of(64) && h.is_multiple_of(4) {
            let use_graph = dflash_graph_on() && graph_on() && !crate::gpu_cuda::KT_ON.load(Ordering::Relaxed);
            if use_graph {
                self.put_u32_pin(f.keep_meta.ptr, &[at as u32])?;
                if let Some(g) = f.keep_graphs.get(&m) {
                    unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
                } else {
                    let cap = CaptureGuard::begin(c.stream)?;
                    self.flash_keep_small_body(f, m, at, true)?;
                    let g = cap.end()?;
                    unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
                    f.keep_graphs.insert(m, g);
                }
            } else {
                self.flash_keep_small_body(f, m, at, false)?;
            }
        } else {
            if m <= SMALL_ROWS && let Some(fc_m) = f.fc.mv() && f.tw.is_multiple_of(64) && h.is_multiple_of(4) {
                go!(c, q.h17_f32, (blocks(f.tw / 8), m as u32), 256; f.taps.ptr, f.taps_f.ptr, m as i32, f.tw as i32);
                self.mvb(&[SOp::mat(fc_m, f.t.ptr)], f.taps_f.ptr, f.tw, f.tw, m)?;
            } else {
                let w = self.plane(&f.fc, h, f.tw)?;
                self.gemm_w(w, h, f.tw, f.taps.ptr, m, f.t.ptr, self.gw)?;
            }
            self.flash_norm(f, m, f.t.ptr, &f.hidden_norm, f.tn.ptr, f.tnh.ptr)?;
            let at_of = |i: usize| if small { f.kvt.ptr + (i * SMALL_ROWS * kd * 4) as u64 } else { f.kvt.ptr + ((i & 1) * TAP_ROWS * kd * 4) as u64 };
            if small {
                let mut ops: Vec<SOp> = Vec::with_capacity(2 * f.layers.len());
                for (li, l) in f.layers.iter().enumerate() {
                    for (j, w) in [&l.k, &l.v].into_iter().enumerate() {
                        ops.push(SOp::mat(w.mv().ok_or("qwen4 cuda: a DFlash projection out of its file form")?, at_of(2 * li + j)));
                    }
                }
                for part in ops.chunks(5) {
                    self.mvb(part, f.tn.ptr, h, h, m)?;
                }
            }
            for (li, l) in f.layers.iter().enumerate() {
                let (ko, vo) = (at_of(2 * li), at_of(2 * li + 1));
                if !small {
                    for (w, out) in [(&l.k, ko), (&l.v, vo)] {
                        let p = self.plane(w, kd, h)?;
                        self.gemm_w(p, kd, h, f.tnh.ptr, m, out, self.gw)?;
                    }
                }
                go!(c, q.df_ctx, (f.kv as u32, m as u32), f.hd;
                    ko, vo, l.k_norm.ptr, f.inv.ptr, l.ck.ptr, l.cv.ptr, f.kv as i32, f.hd as i32, f.cap as i32, at as i32, l.rotary as i32, f.eps);
            }
        }
        // the rows join what the rings hold, or start them anew after a gap
        if f.from == f.to || at > f.to || at < f.from {
            f.from = at;
        }
        f.to = pos0 + n;
        Ok(())
    }

    /// The drafter's kernel sequence for `flash_draft`. With `g_mode`, reads `pos`, `anchor`, and `lo[li]` from
    /// `f.meta` so the launches capture and replay unchanged as a CUDA graph.
    #[allow(clippy::too_many_arguments)]
    fn flash_draft_body(&self, f: &Flash, lm: &DevMat, pos: usize, anchor: u32, rows: usize, k: usize, vocab: usize, sm_strides: &[(usize, usize)], g_mode: bool) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let (h, hd, conv) = (d.h, f.hd, 2 * f.kn * (d.h / f.gs));
        let (qd, kd) = (f.nh * hd, f.kv * hd);
        unsafe { cu::memcpy_dtod_async(f.h.ptr + (h * 4) as u64, f.mask.ptr, (rows - 1) * h * 4, c.stream) }.map_err(derr)?;
        let scale = (hd as f32).powf(-0.5);
        let conv4 = h.is_multiple_of(4) && f.gs.is_multiple_of(4) && f.kn <= 8;
        // x = norm(h), then the row convolution before a half
        let pre = |norm: &Buf, proj: &DevMat, base: &Buf| -> Res<()> {
            self.flash_norm(f, rows, f.h.ptr, norm, f.x.ptr, 0)?;
            self.mvb(&[SOp::mat(proj, f.dyn_.ptr)], f.x.ptr, h, h, rows)?;
            debug_assert_eq!(proj.rows, conv);
            if conv4 {
                go!(c, q.df_conv4, ((h / 4).div_ceil(64) as u32, rows as u32), 64;
                    f.x.ptr, f.dyn_.ptr, base.ptr, f.xc.ptr, h as i32, f.kn as i32, f.gs as i32, 0i32, rows as i32, 0i32);
            } else {
                go!(c, q.df_conv, (h.div_ceil(256) as u32, rows as u32), 256;
                    f.x.ptr, f.dyn_.ptr, base.ptr, f.xc.ptr, h as i32, f.kn as i32, f.gs as i32, 0i32, rows as i32, 0i32);
            }
            Ok(())
        };
        // and after it, onto the residual stream
        let post = |base: &Buf| -> Res<()> {
            if conv4 {
                go!(c, q.df_conv4, ((h / 4).div_ceil(64) as u32, rows as u32), 64;
                    f.blk.ptr, f.dyn_.ptr, base.ptr, f.h.ptr, h as i32, f.kn as i32, f.gs as i32, 1i32, rows as i32, 1i32);
            } else {
                go!(c, q.df_conv, (h.div_ceil(256) as u32, rows as u32), 256;
                    f.blk.ptr, f.dyn_.ptr, base.ptr, f.h.ptr, h as i32, f.kn as i32, f.gs as i32, 1i32, rows as i32, 1i32);
            }
            Ok(())
        };
        for (li, l) in f.layers.iter().enumerate() {
            pre(&l.in_norm, &l.conv_a, &l.base_a)?;
            let (kw, vw) = l.k.mv().zip(l.v.mv()).ok_or("qwen4 cuda: a DFlash projection out of its file form")?;
            self.mvb(&[SOp::mat(&l.q, f.qx.ptr), SOp::mat(kw, f.kx.ptr), SOp::mat(vw, f.vx.ptr)], f.xc.ptr, h, h, rows)?;
            for (x, w, heads) in [(f.qx.ptr, l.q_norm.ptr, f.nh), (f.kx.ptr, l.k_norm.ptr, f.kv)] {
                if g_mode {
                    go!(c, q.df_qk_g, (heads as u32, rows as u32), hd; x, w, f.inv.ptr, heads as i32, hd as i32, f.meta.ptr, l.rotary as i32, f.eps);
                } else {
                    go!(c, q.df_qk, (heads as u32, rows as u32), hd; x, w, f.inv.ptr, heads as i32, hd as i32, pos as i32, l.rotary as i32, f.eps);
                }
            }
            if g_mode {
                let (sm_stride, shared) = sm_strides[li];
                unsafe {
                    c.launch(
                        q.df_attn4_g,
                        (f.nh as u32, rows as u32),
                        512,
                        shared,
                        kargs!(
                            f.qx.ptr,
                            f.kx.ptr,
                            f.vx.ptr,
                            l.ck.ptr,
                            l.cv.ptr,
                            f.y.ptr,
                            rows as i32,
                            f.nh as i32,
                            f.kv as i32,
                            hd as i32,
                            f.meta.ptr,
                            li as i32,
                            sm_stride as i32,
                            f.cap as i32,
                            l.window as i32,
                            f.causal as i32,
                            scale
                        ),
                    )
                }?;
            } else {
                let lo = f.from.max((pos + 1).saturating_sub(l.window));
                unsafe {
                    // heads of up to 32 float4: the warps' sums lie after the scores
                    let wide = hd.is_multiple_of(4) && hd <= 128;
                    let score = (pos - lo + rows) * 4;
                    let (kernel, threads, shared) = if wide { (q.df_attn4, 512, score.next_multiple_of(16) + 16 * hd * 4) } else { (q.df_attn, 128, score) };
                    c.launch(
                        kernel,
                        (f.nh as u32, rows as u32),
                        threads,
                        shared,
                        kargs!(
                            f.qx.ptr,
                            f.kx.ptr,
                            f.vx.ptr,
                            l.ck.ptr,
                            l.cv.ptr,
                            f.y.ptr,
                            rows as i32,
                            f.nh as i32,
                            f.kv as i32,
                            hd as i32,
                            lo as i32,
                            pos as i32,
                            f.cap as i32,
                            l.window as i32,
                            f.causal as i32,
                            scale
                        ),
                    )
                }?;
            }
            debug_assert_eq!(kw.rows, kd);
            self.mvb(&[SOp::mat(&l.o, f.blk.ptr)], f.y.ptr, qd, qd, rows)?;
            post(&l.base_a)?;
            pre(&l.post_norm, &l.conv_m, &l.base_m)?;
            self.mvb(&[SOp::mat(&l.gate, f.g.ptr), SOp::mat(&l.up, f.u.ptr)], f.xc.ptr, h, h, rows)?;
            go!(c, q.df_glu, (blocks(rows * f.ffn), 1), 256; f.g.ptr, f.u.ptr, f.g.ptr, (rows * f.ffn) as u64);
            self.mvb(&[SOp::mat(&l.down, f.blk.ptr)], f.g.ptr, f.ffn, f.ffn, rows)?;
            post(&l.base_m)?;
        }
        // the rows after the anchor: the target's head, their top candidates, the selector's walk
        self.flash_norm(f, k, f.h.ptr + (h * 4) as u64, &f.norm, f.x.ptr, 0)?;
        if lm.kind == 7 {
            self.mvb_x(&[SOp { rows: vocab, ..SOp::q8(lm, s.out.ptr) }, SOp::mat(&f.sel, f.hp.ptr)], f.x.ptr, h, h, k, false)?;
        } else {
            for r in 0..k {
                self.head_mv(lm, f.x.ptr + (r * h * 4) as u64, r)?;
            }
            self.mvb(&[SOp::mat(&f.sel, f.hp.ptr)], f.x.ptr, h, h, k)?;
        }
        if fast_df_tk_on() && TK_PARTS <= 64 {
            go!(c, q.df_tk_part, (TK_PARTS as u32, k as u32), 256; s.out.ptr, f.cand.ptr, vocab as i32, TK_PARTS as i32, f.top as i32);
            go!(c, q.df_tk_merge, (k as u32, 1), 64; f.cand.ptr, f.rec.ptr, TK_PARTS as i32, f.top as i32);
        } else {
            go!(c, q.tk_part, (TK_PARTS as u32, k as u32), 256; s.out.ptr, f.cand.ptr, f.ms.ptr, vocab as i32, TK_PARTS as i32, f.top as i32);
            go!(c, q.tk_merge, (k as u32, 1), 256; f.cand.ptr, f.ms.ptr, f.rec.ptr, TK_PARTS as i32, f.top as i32);
        }
        let cp = f.res.ptr + (SMALL_ROWS * 4) as u64;
        if g_mode {
            go!(c, q.df_walk_g, (1u32, 1), 512;
                f.rec.ptr, f.hp.ptr, f.pred.ptr, f.succ.ptr, f.res.ptr, cp, f.meta.ptr, k as i32, f.top as i32, f.rank as i32, d.vocab as i32,
                (2 + f.layers.len()) as i32, f.res.ptr + (2 * SMALL_ROWS * 4) as u64);
        } else {
            go!(c, q.df_walk, (1u32, 1), 512;
                f.rec.ptr, f.hp.ptr, f.pred.ptr, f.succ.ptr, f.res.ptr, cp, anchor as i32, k as i32, f.top as i32, f.rank as i32, d.vocab as i32);
        }
        Ok(())
    }

    /// Up to `kmax` drafts for the tokens after `anchor` (the token at `pos`), with each one's share of its row's
    /// candidates. `emb`: the anchor's embedding row; `recent`: the last accepted tokens. `false`: the rings do not
    /// reach `pos`. `draw`: the drafts are drawn, and `dist` is what each came from (`DraftDraw`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn flash_draft(
        &self,
        f: &mut Flash,
        lm: &DevMat,
        anchor: u32,
        emb: &[f32],
        pos: usize,
        kmax: usize,
        recent: &[u32],
        draw: Option<&DraftDraw>,
        out: &mut Vec<u32>,
        conf: &mut Vec<f32>,
        dist: &mut Vec<crate::sampler::Sparse>,
    ) -> Res<bool> {
        let (d, c) = (&self.d, self.c);
        out.clear();
        conf.clear();
        dist.clear();
        let k = kmax.min(f.block - 1);
        if k == 0 || f.to != pos || f.from >= pos {
            return Ok(false);
        }
        // a causal block's rows do not see the ones after them: only those asked for run
        let rows = if f.causal { k + 1 } else { f.block };
        // the ids the draft chooses among: the MTP head's rule, twice its prefix by default (or 1x via
        // `CMF_QWEN_DFLASH_VOCAB_MUL=1`)
        static MUL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let mul = *MUL.get_or_init(|| {
            std::env::var("CMF_QWEN_DFLASH_VOCAB_MUL")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&v| v == 1 || v == 2)
                .unwrap_or(1)
        });
        let prefix = if lm.kind == 7 { mul * draft_vocab(recent, d.vocab) } else { 0 };
        let vocab = if prefix > 0 && prefix < d.vocab { prefix } else { d.vocab };

        let mut sm_strides = Vec::with_capacity(f.layers.len());
        let mut max_smem = 0usize;
        for l in &f.layers {
            let max_n = if l.window > 0 { l.window.min(f.cap) } else { f.cap };
            let sm_stride = (max_n + rows + 3) & !3;
            let shared = (sm_stride * 4).next_multiple_of(16) + 16 * f.hd * 4;
            max_smem = max_smem.max(shared);
            sm_strides.push((sm_stride, shared));
        }
        let use_graph = dflash_graph_on()
            && graph_on()
            && f.hd.is_multiple_of(4)
            && f.hd <= 128
            && lm.kind == 7
            && max_smem <= 48 * 1024
            && !crate::gpu_cuda::KT_ON.load(Ordering::Relaxed);

        self.put_pin(f.h.ptr, emb)?;
        if use_graph {
            let mut meta = Vec::with_capacity(2 + f.layers.len());
            meta.push(pos as i32);
            meta.push(anchor as i32);
            for l in &f.layers {
                meta.push(f.from.max((pos + 1).saturating_sub(l.window)) as i32);
            }
            // (the walk's numbers as they lie: the best candidate is the draft where the first of them is 0)
            meta.push(draw.map_or(0.0, |d| d.sharp).to_bits() as i32);
            meta.extend((0..SMALL_ROWS).map(|r| draw.map_or(0.0, |d| d.at[r]).to_bits() as i32));
            self.put_pin(f.meta.ptr, &meta)?;
            let key = (rows, k, vocab);
            if let Some(g) = f.graphs.get(&key) {
                unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
            } else {
                let cap = CaptureGuard::begin(c.stream)?;
                self.flash_draft_body(f, lm, pos, anchor, rows, k, vocab, &sm_strides, true)?;
                let g = cap.end()?;
                unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
                f.graphs.insert(key, g);
            }
        } else {
            self.flash_draft_body(f, lm, pos, anchor, rows, k, vocab, &sm_strides, false)?;
        }
        let drawn = draw.is_some() && use_graph;
        let words = 2 * SMALL_ROWS + if drawn { k * 2 * f.top } else { 0 };
        let mut own = Vec::new();
        let got: &[u32] = if let Some(pin) = f.res_pin.as_ref() {
            // SAFETY: `pin` is owned by `Flash`, holds as many bytes as `Flash::res`, and is idle after `c.sync()`.
            let dst = unsafe { std::slice::from_raw_parts_mut(pin.ptr as *mut u32, words) };
            unsafe { cu::memcpy_dtoh_async(dst, f.res.ptr, c.stream) }.map_err(derr)?;
            c.sync()?;
            dst
        } else {
            own.resize(words, 0u32);
            unsafe { cu::memcpy_dtoh_async(&mut own[..], f.res.ptr, c.stream) }.map_err(derr)?;
            c.sync()?;
            &own
        };
        out.extend_from_slice(&got[..k]);
        conf.extend(got[SMALL_ROWS..SMALL_ROWS + k].iter().map(|&b| f32::from_bits(b)));
        if drawn {
            for row in got[2 * SMALL_ROWS..].chunks_exact(2 * f.top) {
                let (ids, share) = row.split_at(f.top);
                let mut q: crate::sampler::Sparse = ids.iter().zip(share).map(|(&i, &s)| (i, f32::from_bits(s))).filter(|c| c.1 > 0.0).collect();
                q.sort_unstable_by_key(|c| c.0);
                dist.push(q);
            }
        }
        Ok(true)
    }
}
