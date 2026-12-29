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
/// The slices of `q4_df_win`: the block's own rows, then 32 positions each of a full window.
const WIN_SLICES: usize = TAP_ROWS / 32 + 1;
/// Those of `q4_df_att`: 64 positions each (`DF_AP`).
const ATT_SLICES: usize = TAP_ROWS / 64 + 1;
/// Rows whose taps wait while the block rests (`Flash::rest`).
const LATE_ROWS: usize = 64;
/// Where the walks and the rings lie in `Joint::tab` after its rows (`DfRowJ` of 16 bytes, `DfWalkJ` of 48, `DfPartJ` of 32),
/// and the layers and the rings in `Joint::keep` after its own (`DfKeepJ` of 16, `DfLayJ` of 32, `DfRingJ` of 16).
const TAB_WALKS: usize = SMALL_ROWS * 16;
const TAB_PARTS: usize = TAB_WALKS + SMALL_ROWS * 48;
const KEEP_LAYS: usize = SMALL_ROWS * 16;

struct Lay {
    /// The norms before the halves; None where a mix of the hyper state stands there (`BehindW`).
    in_norm: Option<Buf>,
    post_norm: Option<Buf>,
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
    /// The context's keys and values `[key head][cap][head dim]`, a position at `position % cap` (`Flash::half`: in f16).
    ck: Buf,
    cv: Buf,
    window: usize,
    /// The dimensions of a head that turn with the position, from its first on.
    turn: usize,
}

/// What a drafter behind the MTP head (`dflash::Behind`) has on the card beside a plain block's parts.
struct BehindW {
    /// Per layer: the mix before attention, the one before the MLP, the attention's output gate.
    halves: Vec<(Hc, Hc, DevMat)>,
    mixer: Hc,
    /// T1's residual: the norm of the row the head read, the map down and up.
    norm: Buf,
    down: DevMat,
    up: DevMat,
    clip: f32,
    /// The block's hyper state, and the scratch of the residual, the gate and the attention's slices.
    hyper: Buf,
    low: Buf,
    add: Buf,
    og: Buf,
    part_ml: Buf,
    part_o: Buf,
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
    norm: Option<Buf>,
    behind: Option<BehindW>,
    /// The slices of `q4_df_att`, their maxima and sums and their outputs; None where a block runs a launch block a head
    /// and row over f32 rings (`q4_df_attn4`).
    parts: Option<(Buf, Buf)>,
    inv: Buf,
    sel: DevMat,
    pred: Buf,
    succ: Buf,
    /// The embedding rows of the mask token, `block - 1` of them.
    mask: Buf,
    /// The positions the rings hold, the last `late_n` of them still as taps in `late`: `from .. to`.
    from: usize,
    to: usize,
    /// Another drafter writes the rounds for now: a window's taps are put aside, and become keys and values eight rows at a
    /// time (`Core::flash_late`).
    rest: bool,
    late: Buf,
    late_n: usize,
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
    graphs: HashMap<(usize, usize, head::Ids), Graph>,
    keep_meta: Buf,
    keep_graphs: HashMap<usize, Graph>,
    joint: Option<Joint>,
}

/// What a pass over the blocks of several conversations has beside the scratch of one (`Core::flash_joint`): the tables its
/// kernels read, whose words are all that tells the conversations apart, so a graph is one for all of them.
struct Joint {
    tab: Buf,
    keep: Buf,
    anchors: Buf,
    graphs: HashMap<(usize, usize, usize, head::Ids), Graph>,
    keep_graphs: HashMap<usize, Graph>,
}

/// A conversation's block in such a pass: `k` drafts after `anchor` at `pos`, its rings and the first position of each.
pub(super) struct Block {
    anchor: u32,
    pos: usize,
    k: usize,
    ids: head::Ids,
    draw: Option<DraftDraw>,
    rings: Vec<(u64, u64)>,
    los: Vec<usize>,
}

/// Rows of a common window whose keys and values go into a conversation's rings: `n` from row `row0` and position `pos0` on.
pub(super) struct Kept {
    pub(super) row0: usize,
    pub(super) pos0: usize,
    pub(super) n: usize,
    pub(super) rings: Vec<(u64, u64)>,
}

/// A block's drafts, their shares, and what each was drawn from.
pub(crate) type Drafted = (Vec<u32>, Vec<f32>, Vec<crate::sampler::Sparse>);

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

/// What the drafter keeps of a conversation (`talks`): its rings and where they stand, and the launches recorded over them.
pub(super) struct Rings {
    kv: Vec<(Buf, Buf)>,
    from: usize,
    to: usize,
    rest: bool,
    late: Buf,
    late_n: usize,
    graphs: HashMap<(usize, usize, head::Ids), Graph>,
    keep_graphs: HashMap<usize, Graph>,
}

/// The rows that end at `pos0 + n` join the positions `from .. to` of a ring, or start it anew after a gap.
fn joined(from: &mut usize, to: &mut usize, pos0: usize, n: usize) {
    if from == to || pos0 > *to || pos0 < *from {
        *from = pos0;
    }
    *to = pos0 + n;
}

impl Rings {
    /// Whether the rows of a window at `pos0` may go into the rings with the others' (`Core::flash_keep_joint`): the rings, and
    /// from here on they hold them.
    pub(super) fn take(&mut self, pos0: usize, n: usize) -> Option<Vec<(u64, u64)>> {
        if self.rest || self.late_n > 0 {
            return None;
        }
        joined(&mut self.from, &mut self.to, pos0, n);
        Some(self.kv.iter().map(|(k, v)| (k.ptr, v.ptr)).collect())
    }

    /// The rows that stand end at `pos`.
    pub(super) fn stand(&mut self, pos: usize) {
        self.to = self.to.min(pos);
    }
}

impl Flash {
    /// See [`Rings::take`], for the rings the drafter has in hand.
    pub(super) fn take(&mut self, pos0: usize, n: usize) -> Option<Vec<(u64, u64)>> {
        if self.rest || self.late_n > 0 {
            return None;
        }
        joined(&mut self.from, &mut self.to, pos0, n);
        Some(self.rings())
    }

    fn rings(&self) -> Vec<(u64, u64)> {
        self.layers.iter().map(|l| (l.ck.ptr, l.cv.ptr)).collect()
    }

    /// Whether the blocks of several conversations go in one pass here (`CMF_QWEN_DFLASH_JOINT=0`: one after another).
    pub(super) fn joins(&self) -> bool {
        self.joint.is_some()
    }

    /// The place of the rings the drafter has in hand.
    pub(super) fn hollow(&self) -> Rings {
        let none = || Buf { ptr: 0, bytes: 0, owned: false, slab: None };
        Rings { kv: self.layers.iter().map(|_| (none(), none())).collect(), from: 0, to: 0, rest: false, late: none(), late_n: 0, graphs: HashMap::new(), keep_graphs: HashMap::new() }
    }

    pub(super) fn trade(&mut self, r: &mut Rings) {
        use std::mem::swap;
        for (l, (k, v)) in self.layers.iter_mut().zip(&mut r.kv) {
            swap(&mut l.ck, k);
            swap(&mut l.cv, v);
        }
        swap(&mut self.from, &mut r.from);
        swap(&mut self.to, &mut r.to);
        swap(&mut self.rest, &mut r.rest);
        swap(&mut self.late, &mut r.late);
        swap(&mut self.late_n, &mut r.late_n);
        swap(&mut self.graphs, &mut r.graphs);
        swap(&mut self.keep_graphs, &mut r.keep_graphs);
    }

    /// The joined taps, f16, and the bytes of a row.
    pub(super) fn taps(&self) -> (u64, usize) {
        (self.taps.ptr, self.tw * 2)
    }
}

impl Build {
    /// Empty rings for another conversation.
    pub(super) fn rings(&mut self, f: &Flash) -> Res<Rings> {
        let mut r = f.hollow();
        for (l, (k, v)) in f.layers.iter().zip(&mut r.kv) {
            *k = self.zeroed(l.ck.bytes / 4)?;
            *v = self.zeroed(l.cv.bytes / 4)?;
        }
        r.late = self.buf(f.late.bytes)?;
        Ok(r)
    }

    /// The drafter's weights, rings and scratch on the card; `mask`: the target's embedding rows of the mask tokens, one
    /// a row after the anchor.
    pub(super) fn flash(&mut self, p: &Parts, d: &Dims, n_layers: usize, mask: &[f32]) -> Res<Flash> {
        let g = &p.g;
        let hyper = g.behind.is_some();
        let refuse = [
            (!self.half || !small_on(), "the fast precision and the small path (CMF_CUDA_PRECISION, CMF_QWEN_CUDA_SMALL)"),
            (g.hidden != d.h || g.vocab != d.vocab, "a target of its width and vocabulary"),
            (g.block > SMALL_ROWS, "blocks of at most eight rows"),
            (g.taps.iter().any(|&t| t + 1 >= n_layers + usize::from(hyper)), "taps before the target's last layer"),
            (g.head_dim > 256 || !g.head_dim.is_multiple_of(32) || !g.selector_rank.is_multiple_of(32), "heads and a selector rank of whole warps"),
            (g.selector_top > 32 || g.conv_kernel == 0, "at most 32 candidates a row"),
            (!hyper && (0..g.layers).any(|l| g.window_of(l) == 0 || g.window_of(l) > TAP_ROWS), "sliding windows of at most 2048 positions"),
            (mask.len() != (g.block - 1) * d.h, "the mask tokens' embedding rows"),
            (hyper && (g.heads, g.kv_heads, g.head_dim, d.h % 64) != (16, 2, 256, 0), "16 heads of 256 over two behind an MTP head"),
            (g.behind.as_ref().is_some_and(|b| b.streams != d.hc), "the target's hyper-connection streams"),
            (hyper && self.q.sm.df_win.is_none(), "a card with 70 KB of shared memory a block behind an MTP head"),
            (g.conv_kernel > 8 || !g.conv_group.is_multiple_of(4) || !g.hidden.is_multiple_of(4), "convolutions of at most eight rows in groups of four"),
        ];
        if let Some((_, what)) = refuse.iter().find(|(bad, _)| *bad) {
            return Err(format!("the DFlash drafter takes {what}"));
        }
        let h0 = self.held;
        let (hs, tw, ffn, qd, kd) = (g.hidden, g.tap_width(), g.intermediate, g.heads * g.head_dim, g.kv_heads * g.head_dim);
        let cap = (TAP_ROWS + SMALL_ROWS).next_power_of_two();
        let att = !hyper && self.q.sm.df_att.is_some() && (g.heads, g.kv_heads, g.head_dim, SMALL_ROWS) == (16, 2, 128, 8);
        let half = hyper || att;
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
            let window = g.window_of(li);
            layers.push(Lay {
                in_norm: if hyper { None } else { Some(self.f32buf(&l.in_norm)?) },
                post_norm: if hyper { None } else { Some(self.f32buf(&l.post_norm)?) },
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
                ck: self.zeroed(if half { cap * kd / 2 } else { cap * kd })?,
                cv: self.zeroed(if half { cap * kd / 2 } else { cap * kd })?,
                // a layer that sees everything there sees as much as the rings are filled with from a prompt
                window: if hyper && (window == 0 || window > TAP_ROWS) { TAP_ROWS } else { window },
                turn: if !g.rotary(li) { 0 } else { g.behind.as_ref().map_or(g.head_dim, |b| b.rotary_dims) },
            });
        }
        // (the slot past the last layer: the final mix, the row the target's own head reads)
        let mut slot_of = vec![None; n_layers + 1];
        for (j, &t) in g.taps.iter().enumerate() {
            slot_of[t + 1] = Some(j);
        }
        let bytes_of = |b: &[u8]| -> Res<Buf> { Buf::from_slice(b) };
        let (pred, succ) = (bytes_of(p.pred())?, bytes_of(p.succ())?);
        self.held += (pred.bytes + succ.bytes) as u64;
        let conv_rows = 2 * g.conv_kernel * (hs / g.conv_group);
        let n = SMALL_ROWS;
        let behind = match (&g.behind, &p.behind) {
            (Some(b), Some(w)) => {
                let mut mat = |t: &QTensor, what: &str| -> Res<DevMat> {
                    match self.dw(t, what)? {
                        DW::Q8(m) if m.kind == 7 => Ok(m),
                        _ => Err(format!("the DMTP drafter's {what} is not q8_2f: write the sidecar with --quant q8_2f")),
                    }
                };
                let gates = w.layers.iter().map(|l| mat(&l.2, "output gate")).collect::<Res<Vec<_>>>()?;
                let (down, up) = (mat(&w.down, "residual map")?, mat(&w.up, "residual map")?);
                let halves = w.layers.iter().zip(gates).map(|(l, gate)| Ok((self.hc(&l.0, d, true)?, self.hc(&l.1, d, true)?, gate))).collect::<Res<Vec<_>>>()?;
                Some(BehindW {
                    halves,
                    mixer: self.hc(&w.mixer, d, false)?,
                    norm: self.f32buf(&w.norm)?,
                    down,
                    up,
                    clip: b.clip,
                    hyper: self.buf(n * d.w * 4)?,
                    low: self.buf(b.residual_rank * 4)?,
                    add: self.buf(hs * 4)?,
                    og: self.buf(n * qd * 4)?,
                    part_ml: self.buf(n * g.heads * WIN_SLICES * 2 * 4)?,
                    part_o: self.buf(n * qd * WIN_SLICES * 4)?,
                })
            }
            _ => None,
        };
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
            norm: if hyper { None } else { Some(self.f32buf(&p.norm)?) },
            behind,
            parts: if att { Some((self.buf(n * g.heads * ATT_SLICES * 2 * 4)?, self.buf(n * qd * ATT_SLICES * 4)?)) } else { None },
            inv: self.f32buf(&p.inv_freq)?,
            sel: match self.dw(&p.sel, "the selector's projection")? {
                DW::Q8(m) if m.kind == 7 => m,
                _ => return Err("the DFlash selector's projection is not q8_2f".into()),
            },
            pred,
            succ,
            mask: self.f32buf(mask)?,
            from: 0,
            to: 0,
            rest: false,
            late: self.buf((LATE_ROWS + SMALL_ROWS) * tw * 2)?,
            late_n: 0,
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
            // position, anchor, a first position a layer, the walk's draws; behind an MTP head the block's own draws
            // and the attention's slices a layer (`flash_behind_body`)
            meta: self.buf((2 + g.layers + 2 * (1 + n) + g.layers) * 4)?,
            graphs: HashMap::new(),
            keep_meta: self.buf(4)?,
            keep_graphs: HashMap::new(),
            joint: if att && g.causal && g.conv_group.is_multiple_of(4) && hs.is_multiple_of(4) && tw.is_multiple_of(64) && env_default_on("CMF_QWEN_DFLASH_JOINT") {
                Some(Joint {
                    tab: self.buf(TAB_PARTS + g.layers * n * 32)?,
                    keep: self.buf(KEEP_LAYS + g.layers * (32 + n * 16))?,
                    anchors: self.buf(n * hs * 4)?,
                    graphs: HashMap::new(),
                    keep_graphs: HashMap::new(),
                })
            } else {
                None
            },
            layers,
        };
        eprintln!(
            "qwen4 cuda: {} drafter on: {} layers on the target's layers {:?}, blocks of {}, {:.0} MiB",
            if hyper { "DMTP" } else { "DFlash" },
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
            || g.taps.iter().any(|&t| t + 1 >= n_layers + usize::from(g.behind.is_some()))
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
    /// Whether the rings are f16.
    fn half(&self) -> bool {
        self.behind.is_some() || self.parts.is_some()
    }

    /// Whether the block starts from the MTP head's draft (`Core::flash_draft_behind`).
    pub(super) fn is_behind(&self) -> bool {
        self.behind.is_some()
    }

    /// Where the record of a row's candidates goes, and how many it holds.
    pub(super) fn first_row(&self) -> (u64, usize) {
        (self.rec.ptr, self.top)
    }

    /// The largest rank of the block's mixes, 0 without them: the mix scratch has to hold it.
    pub(super) fn ranks(&self) -> (usize, usize) {
        let all = self.behind.iter().flat_map(|b| b.halves.iter().flat_map(|h| [&h.0, &h.1]).chain([&b.mixer]));
        all.fold((0, 0), |(r, lr), h| (r.max(h.r), lr.max(h.lr)))
    }

    /// A new sequence: the rings hold nothing.
    pub(super) fn forget(&mut self) {
        (self.from, self.to, self.late_n) = (0, 0, 0);
    }

    /// The pass's rows that stand end at `pos`.
    pub(super) fn stand(&mut self, pos: usize) {
        let gone = self.to.saturating_sub(pos);
        self.to -= gone;
        self.late_n = self.late_n.saturating_sub(gone);
    }

    /// Whether another drafter writes the rounds from here on.
    pub(super) fn rest(&mut self, rest: bool) {
        self.rest = rest;
    }

    /// The rows of a pass of `n` that are kept, from its end.
    pub(super) fn kept(n: usize) -> usize {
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

    /// The rows the target's head reads, where the drafter taps them: the final mix `head` of the last rows of the hyper
    /// state `hyper [n]` into the joined taps from row `dst_off` on. `mixed`: that mix of all `n` rows lies in `s.folded`.
    pub(super) fn flash_tap_head(&self, f: &Flash, head: Option<&Hc>, hyper: u64, n: usize, dst_off: usize, mixed: bool) -> Res<()> {
        let Some(last) = f.slot_of.len().checked_sub(1).filter(|&l| f.slot_of[l].is_some()) else { return Ok(()) };
        let m = Flash::kept(n);
        let skip = if mixed {
            n - m
        } else {
            let head = head.ok_or("qwen4 cuda: this card does not hold the model's head")?;
            self.hc_mix(head, hyper + ((n - m) * self.d.w * 4) as u64, m)?;
            0
        };
        self.flash_tap_slice(f, last, self.s.folded.ptr + (skip * self.d.h * 4) as u64, m, dst_off)
    }

    /// Write `m` tapped rows starting at `src` into `f.taps[dst_off..dst_off + m]`.
    pub(super) fn flash_tap_slice(&self, f: &Flash, li: usize, src: u64, m: usize, dst_off: usize) -> Res<()> {
        self.flash_tap_to(f, li, src, m, f.taps.ptr, dst_off)
    }

    /// The same into rows `dst_off..dst_off + m` of taps kept at `to`.
    pub(super) fn flash_tap_to(&self, f: &Flash, li: usize, src: u64, m: usize, to: u64, dst_off: usize) -> Res<()> {
        let Some(slot) = f.slot_of.get(li).copied().flatten() else { return Ok(()) };
        let d = &self.d;
        go!(self.c, self.q.df_tap, (blocks(m * d.h), 1), 256;
            src, to + (dst_off * f.tw * 2) as u64, m as i32, d.h as i32, f.tw as i32, slot as i32);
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
                go!(c, if f.half() { q.df_ctx16_g } else { q.df_ctx_g }, (f.kv as u32, m as u32), f.hd;
                    ko, vo, l.k_norm.ptr, f.inv.ptr, l.ck.ptr, l.cv.ptr, f.kv as i32, f.hd as i32, f.cap as i32, f.keep_meta.ptr, l.turn as i32, f.eps);
            } else {
                go!(c, if f.half() { q.df_ctx16 } else { q.df_ctx }, (f.kv as u32, m as u32), f.hd;
                    ko, vo, l.k_norm.ptr, f.inv.ptr, l.ck.ptr, l.cv.ptr, f.kv as i32, f.hd as i32, f.cap as i32, at as i32, l.turn as i32, f.eps);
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
        let few = small && f.fc.mv().is_some() && f.tw.is_multiple_of(64) && h.is_multiple_of(4);
        if f.late_n > 0 || f.rest && few {
            if few && pos0 == f.to && f.from < f.to {
                let row = f.tw * 2;
                unsafe { cu::memcpy_dtod_async(f.late.ptr + (f.late_n * row) as u64, f.taps.ptr, m * row, c.stream) }.map_err(derr)?;
                f.late_n += m;
                f.to = pos0 + n;
                return if f.rest && f.late_n <= LATE_ROWS - SMALL_ROWS { Ok(()) } else { self.flash_late(f) };
            }
            // rows that do not go on from the ones that wait: those are lost, and the rings start anew after the gap
            if f.late_n > 0 {
                (f.late_n, f.from) = (0, f.to);
            }
        }
        if few {
            self.flash_keep_small(f, m, at)?;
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
                go!(c, if f.half() { q.df_ctx16 } else { q.df_ctx }, (f.kv as u32, m as u32), f.hd;
                    ko, vo, l.k_norm.ptr, f.inv.ptr, l.ck.ptr, l.cv.ptr, f.kv as i32, f.hd as i32, f.cap as i32, at as i32, l.turn as i32, f.eps);
            }
        }
        // the rows join what the rings hold, or start them anew after a gap
        if f.from == f.to || at > f.to || at < f.from {
            f.from = at;
        }
        f.to = pos0 + n;
        Ok(())
    }

    /// The keys and values of `m <= SMALL_ROWS` rows from position `at` on whose taps lie in `f.taps`.
    fn flash_keep_small(&self, f: &mut Flash, m: usize, at: usize) -> Res<()> {
        let c = self.c;
        if !(dflash_graph_on() && graph_on() && !crate::gpu_cuda::KT_ON.load(Ordering::Relaxed)) {
            return self.flash_keep_small_body(f, m, at, false);
        }
        self.put_u32_pin(f.keep_meta.ptr, &[at as u32])?;
        if let Some(g) = f.keep_graphs.get(&m) {
            return unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr);
        }
        let cap = CaptureGuard::begin(c.stream)?;
        self.flash_keep_small_body(f, m, at, true)?;
        let g = cap.end()?;
        unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
        f.keep_graphs.insert(m, g);
        Ok(())
    }

    /// The rows whose taps wait (`Flash::late`) into the rings.
    pub(super) fn flash_late(&self, f: &mut Flash) -> Res<()> {
        let (n, row) = (std::mem::take(&mut f.late_n), f.tw * 2);
        let first = f.to - n;
        for i in (0..n).step_by(SMALL_ROWS) {
            let m = SMALL_ROWS.min(n - i);
            unsafe { cu::memcpy_dtod_async(f.taps.ptr, f.late.ptr + (i * row) as u64, m * row, self.c.stream) }.map_err(derr)?;
            self.flash_keep_small(f, m, first + i)?;
        }
        Ok(())
    }

    /// The drafter's kernel sequence for `flash_draft`. With `g_mode`, reads `pos`, `anchor`, and `lo[li]` from
    /// `f.meta` so the launches capture and replay unchanged as a CUDA graph. `joint`: the blocks of so many conversations
    /// after one another, `rows` and `k` of them together, as the tables of `Flash::joint` say.
    #[allow(clippy::too_many_arguments)]
    fn flash_draft_body(&self, f: &Flash, lm: &DevMat, pos: usize, anchor: u32, rows: usize, k: usize, ids: head::Ids, sm_strides: &[(usize, usize)], g_mode: bool, joint: Option<(&Joint, usize)>) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let (h, hd, conv) = (d.h, f.hd, 2 * f.kn * (d.h / f.gs));
        let (qd, kd) = (f.nh * hd, f.kv * hd);
        if let Some((j, _)) = joint {
            go!(c, q.df_fill_j, (blocks(rows * h / 4), 1), 256; j.anchors.ptr, f.mask.ptr, f.h.ptr, j.tab.ptr, rows as i32, (h / 4) as i32);
        } else {
            unsafe { cu::memcpy_dtod_async(f.h.ptr + (h * 4) as u64, f.mask.ptr, (rows - 1) * h * 4, c.stream) }.map_err(derr)?;
        }
        let scale = (hd as f32).powf(-0.5);
        let conv4 = h.is_multiple_of(4) && f.gs.is_multiple_of(4) && f.kn <= 8;
        // x = norm(h), then the row convolution before a half
        let pre = |norm: &Option<Buf>, proj: &DevMat, base: &Buf| -> Res<()> {
            let norm = norm.as_ref().ok_or("qwen4 cuda: a DFlash layer without its norm")?;
            self.flash_norm(f, rows, f.h.ptr, norm, f.x.ptr, 0)?;
            self.mvb(&[SOp::mat(proj, f.dyn_.ptr)], f.x.ptr, h, h, rows)?;
            debug_assert_eq!(proj.rows, conv);
            if let Some((j, _)) = joint {
                go!(c, q.df_conv4_j, ((h / 4).div_ceil(64) as u32, rows as u32), 64;
                    f.x.ptr, f.dyn_.ptr, base.ptr, f.xc.ptr, h as i32, f.kn as i32, f.gs as i32, 0i32, rows as i32, 0i32, j.tab.ptr);
            } else if conv4 {
                go!(c, q.df_conv4, ((h / 4).div_ceil(64) as u32, rows as u32), 64;
                    f.x.ptr, f.dyn_.ptr, base.ptr, f.xc.ptr, h as i32, f.kn as i32, f.gs as i32, 0i32, rows as i32, 0i32, 0.0f32);
            } else {
                go!(c, q.df_conv, (h.div_ceil(256) as u32, rows as u32), 256;
                    f.x.ptr, f.dyn_.ptr, base.ptr, f.xc.ptr, h as i32, f.kn as i32, f.gs as i32, 0i32, rows as i32, 0i32);
            }
            Ok(())
        };
        // and after it, onto the residual stream
        let post = |base: &Buf| -> Res<()> {
            if let Some((j, _)) = joint {
                go!(c, q.df_conv4_j, ((h / 4).div_ceil(64) as u32, rows as u32), 64;
                    f.blk.ptr, f.dyn_.ptr, base.ptr, f.h.ptr, h as i32, f.kn as i32, f.gs as i32, 1i32, rows as i32, 1i32, j.tab.ptr);
            } else if conv4 {
                go!(c, q.df_conv4, ((h / 4).div_ceil(64) as u32, rows as u32), 64;
                    f.blk.ptr, f.dyn_.ptr, base.ptr, f.h.ptr, h as i32, f.kn as i32, f.gs as i32, 1i32, rows as i32, 1i32, 0.0f32);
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
                if let Some((j, _)) = joint {
                    go!(c, q.df_qk_j, (heads as u32, rows as u32), hd; x, w, f.inv.ptr, heads as i32, hd as i32, j.tab.ptr, l.turn as i32, f.eps);
                } else if g_mode {
                    go!(c, q.df_qk_g, (heads as u32, rows as u32), hd; x, w, f.inv.ptr, heads as i32, hd as i32, f.meta.ptr, l.turn as i32, f.eps);
                } else {
                    go!(c, q.df_qk, (heads as u32, rows as u32), hd; x, w, f.inv.ptr, heads as i32, hd as i32, pos as i32, l.turn as i32, f.eps);
                }
            }
            if let (Some((j, talks)), Some((ml, o)), Some([att, join])) = (joint, &f.parts, q.sm.df_att_j) {
                let of = j.tab.ptr + (TAB_PARTS + li * SMALL_ROWS * 32) as u64;
                go!(c, att, ((talks * f.kv) as u32, ATT_SLICES as u32), 128;
                    f.qx.ptr, f.kx.ptr, f.vx.ptr, ml.ptr, o.ptr, of, ATT_SLICES as i32, f.cap as i32, l.window as i32, scale);
                go!(c, join, ((rows * f.nh) as u32, 1), 32; ml.ptr, o.ptr, f.y.ptr, of, j.tab.ptr, (rows * f.nh) as i32, ATT_SLICES as i32);
            } else if joint.is_some() {
                return Err("qwen4 cuda: no attention kernel for the blocks of several conversations".into());
            } else if let (Some((ml, o)), Some([att, join])) = (&f.parts, q.sm.df_att) {
                go!(c, att, (f.kv as u32, ATT_SLICES as u32), 128;
                    f.qx.ptr, f.kx.ptr, f.vx.ptr, l.ck.ptr, l.cv.ptr, ml.ptr, o.ptr, f.meta.ptr, li as i32, rows as i32,
                    ATT_SLICES as i32, f.cap as i32, l.window as i32, f.causal as i32, scale);
                go!(c, join, ((rows * f.nh) as u32, 1), 32; ml.ptr, o.ptr, f.y.ptr, f.meta.ptr, li as i32, (rows * f.nh) as i32, ATT_SLICES as i32);
            } else if g_mode {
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
        let norm = f.norm.as_ref().ok_or("qwen4 cuda: a DFlash block without its last norm")?;
        if let Some((j, _)) = joint {
            go!(c, q.df_norm4_j, (k as u32, 1), h.div_ceil(4).next_multiple_of(32); f.h.ptr, norm.ptr, f.x.ptr, j.tab.ptr, h as i32, f.eps);
        } else {
            self.flash_norm(f, k, f.h.ptr + (h * 4) as u64, norm, f.x.ptr, 0)?;
        }
        let scanned = lm.kind == 7 && self.head_best(lm, f.x.ptr, h, k, ids, f.top, f.rec.ptr)?;
        let vocab = ids.plain(d.vocab);
        if scanned {
            self.mvb(&[SOp::mat(&f.sel, f.hp.ptr)], f.x.ptr, h, h, k)?;
        } else if lm.kind == 7 {
            self.mvb_x(&[SOp { rows: vocab, ..SOp::q8(lm, s.out.ptr) }, SOp::mat(&f.sel, f.hp.ptr)], f.x.ptr, h, h, k, false)?;
        } else {
            for r in 0..k {
                self.head_mv(lm, f.x.ptr + (r * h * 4) as u64, r)?;
            }
            self.mvb(&[SOp::mat(&f.sel, f.hp.ptr)], f.x.ptr, h, h, k)?;
        }
        if scanned {
            // (the record is there)
        } else if fast_df_tk_on() && TK_PARTS <= 64 {
            go!(c, q.df_tk_part, (TK_PARTS as u32, k as u32), 256; s.out.ptr, f.cand.ptr, vocab as i32, TK_PARTS as i32, f.top as i32);
            go!(c, q.df_tk_merge, (k as u32, 1), 64; f.cand.ptr, f.rec.ptr, TK_PARTS as i32, f.top as i32);
        } else {
            go!(c, q.tk_part, (TK_PARTS as u32, k as u32), 256; s.out.ptr, f.cand.ptr, f.ms.ptr, vocab as i32, TK_PARTS as i32, f.top as i32);
            go!(c, q.tk_merge, (k as u32, 1), 256; f.cand.ptr, f.ms.ptr, f.rec.ptr, TK_PARTS as i32, f.top as i32);
        }
        let cp = f.res.ptr + (SMALL_ROWS * 4) as u64;
        if let Some((j, talks)) = joint {
            go!(c, q.df_walk_j, (talks as u32, 1), 512;
                f.rec.ptr, f.hp.ptr, f.pred.ptr, f.succ.ptr, f.res.ptr, cp, f.res.ptr + (2 * SMALL_ROWS * 4) as u64, j.tab.ptr + TAB_WALKS as u64,
                f.top as i32, f.rank as i32, d.vocab as i32);
        } else if g_mode {
            go!(c, q.df_walk_g, (1u32, 1), 512;
                f.rec.ptr, f.hp.ptr, f.pred.ptr, f.succ.ptr, f.res.ptr, cp, f.meta.ptr, k as i32, f.top as i32, f.rank as i32, d.vocab as i32,
                (2 + f.layers.len()) as i32, f.res.ptr + (2 * SMALL_ROWS * 4) as u64);
        } else {
            go!(c, q.df_walk, (1u32, 1), 512;
                f.rec.ptr, f.hp.ptr, f.pred.ptr, f.succ.ptr, f.res.ptr, cp, anchor as i32, k as i32, f.top as i32, f.rank as i32, d.vocab as i32);
        }
        Ok(())
    }

    /// The ids a block chooses among after the tokens `recent`: the MTP head's rule (`CMF_QWEN_DFLASH_VOCAB_MUL=2`: twice its
    /// prefix).
    fn flash_ids(&self, lm: &DevMat, recent: &[u32]) -> head::Ids {
        static MUL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let mul = *MUL.get_or_init(|| {
            std::env::var("CMF_QWEN_DFLASH_VOCAB_MUL")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&v| v == 1 || v == 2)
                .unwrap_or(1)
        });
        let vocab = self.d.vocab;
        let mut ids = if lm.kind == 7 { self.draft_ids(recent) } else { head::Ids { rows: vocab, jump: 0 } };
        if ids.jump == 0 {
            ids.rows = (mul * ids.rows).min(vocab);
        }
        ids
    }

    /// The block of the conversation whose rings the drafter has in hand, for a pass with others' (`flash_joint`); None where
    /// they do not reach `pos` or there is nothing to draft.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn flash_block(&self, f: &mut Flash, lm: &DevMat, anchor: u32, pos: usize, kmax: usize, recent: &[u32], draw: Option<&DraftDraw>) -> Res<Option<Block>> {
        let k = kmax.min(f.block - 1);
        if k == 0 || lm.kind != 7 || f.joint.is_none() || f.to != pos || f.from >= pos {
            return Ok(None);
        }
        self.flash_late(f)?;
        let los = f.layers.iter().map(|l| f.from.max((pos + 1).saturating_sub(l.window))).collect();
        Ok(Some(Block { anchor, pos, k, ids: self.flash_ids(lm, recent), draw: draw.copied(), rings: f.rings(), los }))
    }

    /// The drafts of several conversations' blocks out of one pass, eight rows together at most. `embs`: the anchors'
    /// embedding rows one after another. `beside`: what the processor does while the pass runs.
    pub(super) fn flash_joint(&self, f: &mut Flash, lm: &DevMat, of: &[Block], embs: &[f32], beside: &mut dyn FnMut() -> Res<()>) -> Res<Vec<Drafted>> {
        let (d, c) = (&self.d, self.c);
        let k: usize = of.iter().map(|b| b.k).sum();
        let (rows, talks) = (k + of.len(), of.len());
        if talks == 0 || rows > SMALL_ROWS || embs.len() != talks * d.h {
            return Err(format!("qwen4 cuda: a drafter's pass of {rows} rows for {talks} conversations"));
        }
        // the ids all of them choose among
        let ids = of.iter().skip(1).fold(of[0].ids, |a, b| match (a, b.ids) {
            (a, b) if a == b => a,
            (a, b) if a.jump == 0 && b.jump == 0 => head::Ids { rows: a.rows.max(b.rows), jump: 0 },
            _ => head::Ids { rows: d.vocab, jump: 0 },
        });
        let j = f.joint.as_ref().ok_or("qwen4 cuda: no common pass for this drafter")?;
        // the tables, 32-bit words: a row's first one, position, conversation; the row the head reads
        let mut tab = vec![0u32; (TAB_PARTS + f.layers.len() * SMALL_ROWS * 32) / 4];
        let (mut r0, mut from) = (0, 0);
        for (t, b) in of.iter().enumerate() {
            for r in 0..=b.k {
                tab[4 * (r0 + r)..][..3].copy_from_slice(&[r0 as u32, (b.pos + r) as u32, t as u32]);
            }
            for r in 0..b.k {
                tab[4 * (from + r) + 3] = (r0 + 1 + r) as u32;
            }
            let w = &mut tab[TAB_WALKS / 4 + 12 * t..][..12];
            w[..3].copy_from_slice(&[from as u32, b.k as u32, b.anchor]);
            if let Some(draw) = &b.draw {
                w[3] = draw.sharp.to_bits();
                w[4..].iter_mut().zip(draw.at).for_each(|(w, a)| *w = a.to_bits());
            }
            for (li, (&(ck, cv), &lo)) in b.rings.iter().zip(&b.los).enumerate() {
                let p = &mut tab[(TAB_PARTS + (li * SMALL_ROWS + t) * 32) / 4..][..8];
                p.copy_from_slice(&[ck as u32, (ck >> 32) as u32, cv as u32, (cv >> 32) as u32, b.pos as u32, lo as u32, r0 as u32, b.k as u32 + 1]);
            }
            r0 += b.k + 1;
            from += b.k;
        }
        self.put_pin(j.tab.ptr, &tab)?;
        self.put_pin(j.anchors.ptr, embs)?;
        let key = (rows, talks, k, ids);
        if !(dflash_graph_on() && graph_on()) || crate::gpu_cuda::KT_ON.load(Ordering::Relaxed) {
            self.flash_draft_body(f, lm, 0, 0, rows, k, ids, &[], true, Some((j, talks)))?;
        } else if let Some(g) = j.graphs.get(&key) {
            unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
        } else {
            let cap = CaptureGuard::begin(c.stream)?;
            self.flash_draft_body(f, lm, 0, 0, rows, k, ids, &[], true, Some((j, talks)))?;
            let g = cap.end()?;
            unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
            if let Some(j) = f.joint.as_mut() {
                j.graphs.insert(key, g);
            }
        }
        beside()?;
        let (mut out, mut conf, mut dist) = (Vec::new(), Vec::new(), Vec::new());
        self.flash_read(f, k, of.iter().any(|b| b.draw.is_some()), &mut out, &mut conf, &mut dist)?;
        let mut from = 0;
        Ok(of
            .iter()
            .map(|b| {
                let at = from..from + b.k;
                from += b.k;
                (out[at.clone()].to_vec(), conf[at.clone()].to_vec(), if b.draw.is_some() { dist[at].to_vec() } else { Vec::new() })
            })
            .collect())
    }

    /// The rows `of` a common window, whose taps lie in `taps`, into the rings of their conversations (`flash_keep`) in one pass.
    pub(super) fn flash_keep_joint(&self, f: &mut Flash, taps: u64, of: &[Kept]) -> Res<()> {
        let c = self.c;
        let (m, layers, kd) = (of.iter().map(|o| o.n).sum::<usize>(), f.layers.len(), f.kv * f.hd);
        if m == 0 {
            return Ok(());
        }
        let j = f.joint.as_ref().ok_or("qwen4 cuda: no common pass for this drafter")?;
        if m > SMALL_ROWS {
            return Err(format!("qwen4 cuda: {m} rows for the drafter's rings at once"));
        }
        let mut tab = vec![0u32; (KEEP_LAYS + layers * (32 + SMALL_ROWS * 16)) / 4];
        let mut r = 0;
        for (t, o) in of.iter().enumerate() {
            for i in 0..o.n {
                tab[4 * r..][..3].copy_from_slice(&[(o.row0 + i) as u32, (o.pos0 + i) as u32, t as u32]);
                r += 1;
            }
            for (li, &(ck, cv)) in o.rings.iter().enumerate() {
                tab[(KEEP_LAYS + layers * 32 + (li * SMALL_ROWS + t) * 16) / 4..][..4].copy_from_slice(&[ck as u32, (ck >> 32) as u32, cv as u32, (cv >> 32) as u32]);
            }
        }
        let at_of = |i: usize| f.kvt.ptr + (i * SMALL_ROWS * kd * 4) as u64;
        for (li, l) in f.layers.iter().enumerate() {
            let (k, v, w) = (at_of(2 * li), at_of(2 * li + 1), l.k_norm.ptr);
            tab[(KEEP_LAYS + li * 32) / 4..][..7].copy_from_slice(&[k as u32, (k >> 32) as u32, v as u32, (v >> 32) as u32, w as u32, (w >> 32) as u32, l.turn as u32]);
        }
        self.put_pin(j.keep.ptr, &tab)?;
        if !(dflash_graph_on() && graph_on()) || crate::gpu_cuda::KT_ON.load(Ordering::Relaxed) {
            return self.flash_keep_joint_body(f, j, taps, m);
        }
        // (the taps of common windows lie in one place, so the count of rows is all a graph goes by)
        if let Some(g) = j.keep_graphs.get(&m) {
            return unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr);
        }
        let cap = CaptureGuard::begin(c.stream)?;
        self.flash_keep_joint_body(f, j, taps, m)?;
        let g = cap.end()?;
        unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
        if let Some(j) = f.joint.as_mut() {
            j.keep_graphs.insert(m, g);
        }
        Ok(())
    }

    fn flash_keep_joint_body(&self, f: &Flash, j: &Joint, taps: u64, m: usize) -> Res<()> {
        let (d, c, q) = (&self.d, self.c, self.q);
        let (h, kd, layers) = (d.h, f.kv * f.hd, f.layers.len());
        let fc = f.fc.mv().ok_or("qwen4 cuda: DFlash fc out of its file form")?;
        go!(c, q.df_taps_j, (blocks(m * f.tw / 4), 1), 256; taps, f.taps_f.ptr, j.keep.ptr, m as i32, (f.tw / 4) as i32);
        self.mvb(&[SOp::mat(fc, f.t.ptr)], f.taps_f.ptr, f.tw, f.tw, m)?;
        self.flash_norm(f, m, f.t.ptr, &f.hidden_norm, f.tn.ptr, 0)?;
        let mut ops: Vec<SOp> = Vec::with_capacity(2 * layers);
        for (li, l) in f.layers.iter().enumerate() {
            for (i, w) in [&l.k, &l.v].into_iter().enumerate() {
                ops.push(SOp::mat(w.mv().ok_or("qwen4 cuda: a DFlash projection out of its file form")?, f.kvt.ptr + ((2 * li + i) * SMALL_ROWS * kd * 4) as u64));
            }
        }
        for part in ops.chunks(5) {
            self.mvb(part, f.tn.ptr, h, h, m)?;
        }
        go!(c, q.df_ctx16_j, ((layers * f.kv) as u32, m as u32), f.hd;
            j.keep.ptr + KEEP_LAYS as u64, j.keep.ptr + (KEEP_LAYS + layers * 32) as u64, j.keep.ptr, f.inv.ptr, f.kv as i32, f.hd as i32, f.cap as i32, f.eps);
        Ok(())
    }

    /// Up to `kmax` drafts for the tokens after `anchor` (the token at `pos`), with each one's share of its row's
    /// candidates. `emb`: the anchor's embedding row; `recent`: the last accepted tokens. `false`: the rings do not
    /// reach `pos`. `draw`: the drafts are drawn, and `dist` is what each came from (`DraftDraw`). `beside`: what the
    /// processor does while the block runs.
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
        beside: &mut dyn FnMut() -> Res<()>,
        out: &mut Vec<u32>,
        conf: &mut Vec<f32>,
        dist: &mut Vec<crate::sampler::Sparse>,
    ) -> Res<bool> {
        let c = self.c;
        out.clear();
        conf.clear();
        dist.clear();
        let k = kmax.min(f.block - 1);
        if k == 0 || f.is_behind() || f.to != pos || f.from >= pos {
            return Ok(false);
        }
        self.flash_late(f)?;
        // a causal block's rows do not see the ones after them: only those asked for run
        let rows = if f.causal { k + 1 } else { f.block };
        let ids = self.flash_ids(lm, recent);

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
        if use_graph || f.parts.is_some() {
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
        }
        if use_graph {
            let key = (rows, k, ids);
            if let Some(g) = f.graphs.get(&key) {
                unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
            } else {
                let cap = CaptureGuard::begin(c.stream)?;
                self.flash_draft_body(f, lm, pos, anchor, rows, k, ids, &sm_strides, true, None)?;
                let g = cap.end()?;
                unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
                f.graphs.insert(key, g);
            }
        } else {
            self.flash_draft_body(f, lm, pos, anchor, rows, k, ids, &sm_strides, false, None)?;
        }
        beside()?;
        self.flash_read(f, k, draw.is_some() && use_graph, out, conf, dist)?;
        Ok(true)
    }

    /// The `k` drafts of the block that just ran, their shares and, where they were `drawn`, what each came from.
    fn flash_read(&self, f: &Flash, k: usize, drawn: bool, out: &mut Vec<u32>, conf: &mut Vec<f32>, dist: &mut Vec<crate::sampler::Sparse>) -> Res<()> {
        let c = self.c;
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
        Ok(())
    }

    /// The block behind the MTP head's draft, as a graph: the head's cell has just left its logits (over `ids`)
    /// in `s.out` and the row it read in `s.folded`. Row 0 of `f.h` holds the anchor's embedding; `f.meta` the
    /// position, the anchor, every layer's first position, the draws of T1 and of the walk, the slices of every layer's
    /// attention. The first draft is T1, the `k` after it come from the block's rows 1..=k.
    fn flash_behind_body(&self, f: &Flash, b: &BehindW, lm: &DevMat, embed: &DevMat, k: usize, ids: head::Ids) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let (h, hd, rows, nl) = (d.h, f.hd, f.block, f.layers.len());
        let qd = f.nh * hd;
        // (then the head's cell has left the record of its best ones in place of its logits)
        let scan = self.head_scans(lm, ids);
        let vocab = ids.plain(d.vocab);
        let win = q.sm.df_win.ok_or("qwen4 cuda: no attention kernel for the DMTP drafter here")?;
        let scale = (hd as f32).powf(-0.5);
        let at = |i: usize| (i * 4) as u64;
        let (conf, dist) = (f.res.ptr + at(SMALL_ROWS), f.res.ptr + at(2 * SMALL_ROWS));
        let (draw1, draw2) = (2 + nl, 2 + nl + 1 + SMALL_ROWS);
        let slices = draw2 + 1 + SMALL_ROWS;
        let top = |rows: usize| -> Res<()> {
            go!(c, q.df_tk_part, (TK_PARTS as u32, rows as u32), 256; s.out.ptr, f.cand.ptr, vocab as i32, TK_PARTS as i32, f.top as i32);
            go!(c, q.df_tk_merge, (rows as u32, 1), 64; f.cand.ptr, f.rec.ptr, TK_PARTS as i32, f.top as i32);
            Ok(())
        };
        // T1, the head's best candidate or a draw from its first ones (a walk of rank 0): the walk's first `previous`
        if !scan {
            top(1)?;
        }
        go!(c, q.df_walk_g, (1u32, 1), 512;
            f.rec.ptr, f.hp.ptr, f.pred.ptr, f.succ.ptr, f.res.ptr, conf, f.meta.ptr, 1i32, f.top as i32, 0i32, d.vocab as i32, draw1 as i32, dist);
        unsafe { cu::memcpy_dtod_async(f.meta.ptr + at(1), f.res.ptr, 4, c.stream) }.map_err(derr)?;
        // the rows: T1's embedding with what the head's row adds to it, the mask tokens
        unsafe { cu::memcpy_dtod_async(f.h.ptr + at(2 * h), f.mask.ptr + at(h), (rows - 2) * h * 4, c.stream) }.map_err(derr)?;
        go!(c, q.embed_q8, (1u32, 1), 256;
            embed.w.ptr, embed.aux0(), embed.aux1(), f.res.ptr, 0i32, f.h.ptr + at(h), embed.rows as i32, embed.cols as i32);
        self.flash_norm(f, 1, s.folded.ptr, &b.norm, f.x.ptr, 0)?;
        self.mvb(&[SOp::mat(&b.down, b.low.ptr)], f.x.ptr, h, h, 1)?;
        self.mvb(&[SOp::mat(&b.up, b.add.ptr)], b.low.ptr, b.down.rows, b.down.rows, 1)?;
        go!(c, q.df_spread, (blocks(rows * h), 1), 256; f.h.ptr, b.add.ptr, b.hyper.ptr, rows as i32, h as i32, d.hc as i32);
        // a half's input lies in `s.folded` after its mix and goes through the row convolution into `f.xc`; its output
        // through the second one into `s.blk`, which the next mix adds to the hyper state
        let conv = |proj: &DevMat, base: &Buf| -> Res<()> {
            self.mvb(&[SOp::mat(proj, f.dyn_.ptr)], s.folded.ptr, h, h, rows)?;
            go!(c, q.df_conv4, ((h / 4).div_ceil(64) as u32, rows as u32), 64;
                s.folded.ptr, f.dyn_.ptr, base.ptr, f.xc.ptr, h as i32, f.kn as i32, f.gs as i32, 0i32, rows as i32, 0i32, 0.0f32);
            Ok(())
        };
        let done = |base: &Buf, clip: f32| -> Res<()> {
            go!(c, q.df_conv4, ((h / 4).div_ceil(64) as u32, rows as u32), 64;
                f.blk.ptr, f.dyn_.ptr, base.ptr, s.blk.ptr, h as i32, f.kn as i32, f.gs as i32, 1i32, rows as i32, 0i32, clip);
            Ok(())
        };
        for (li, (l, (mix_a, mix_m, gate))) in f.layers.iter().zip(&b.halves).enumerate() {
            self.hc_mix_inj(mix_a, b.hyper.ptr, rows, li > 0)?;
            conv(&l.conv_a, &l.base_a)?;
            let (kw, vw) = l.k.mv().zip(l.v.mv()).ok_or("qwen4 cuda: a DFlash projection out of its file form")?;
            self.mvb(&[SOp::mat(&l.q, f.qx.ptr), SOp::mat(kw, f.kx.ptr), SOp::mat(vw, f.vx.ptr), SOp::mat(gate, b.og.ptr)], f.xc.ptr, h, h, rows)?;
            for (x, w, heads) in [(f.qx.ptr, l.q_norm.ptr, f.nh), (f.kx.ptr, l.k_norm.ptr, f.kv)] {
                go!(c, q.df_qk_g, (heads as u32, rows as u32), hd; x, w, f.inv.ptr, heads as i32, hd as i32, f.meta.ptr, l.turn as i32, f.eps);
            }
            unsafe {
                c.launch(
                    win,
                    ((2 * rows.div_ceil(4)) as u32, WIN_SLICES as u32),
                    256,
                    QSA_WIN_SMEM,
                    kargs!(
                        f.qx.ptr,
                        f.kx.ptr,
                        f.vx.ptr,
                        l.ck.ptr,
                        l.cv.ptr,
                        b.part_ml.ptr,
                        b.part_o.ptr,
                        f.meta.ptr,
                        (2 + li) as i32,
                        rows as i32,
                        WIN_SLICES as i32,
                        f.cap as i32,
                        l.window as i32,
                        f.causal as i32,
                        scale
                    ),
                )
            }?;
            go!(c, q.qsa_wsum, ((rows * f.nh) as u32, 1), 256;
                b.part_ml.ptr, b.part_o.ptr, f.y.ptr, f.meta.ptr + at(slices + li), f.meta.ptr, WIN_SLICES as i32);
            go!(c, q.df_gate, (blocks(rows * qd), 1), 256; f.y.ptr, b.og.ptr, (rows * qd) as u64);
            self.mvb(&[SOp::mat(&l.o, f.blk.ptr)], f.y.ptr, qd, qd, rows)?;
            done(&l.base_a, 0.0)?;
            self.hc_mix_inj(mix_m, b.hyper.ptr, rows, true)?;
            conv(&l.conv_m, &l.base_m)?;
            self.mvb(&[SOp::mat(&l.gate, f.g.ptr), SOp::mat(&l.up, f.u.ptr)], f.xc.ptr, h, h, rows)?;
            go!(c, q.df_glu, (blocks(rows * f.ffn), 1), 256; f.g.ptr, f.u.ptr, f.g.ptr, (rows * f.ffn) as u64);
            self.mvb(&[SOp::mat(&l.down, f.blk.ptr)], f.g.ptr, f.ffn, f.ffn, rows)?;
            done(&l.base_m, b.clip)?;
        }
        self.inject_at(b.hyper.ptr, s.iw.ptr, rows)?;
        // the rows from T1 on: the last mix, the target's head, the selector's walk
        self.hc_mix(&b.mixer, b.hyper.ptr + at(d.w), k)?;
        if self.head_best(lm, s.folded.ptr, h, k, ids, f.top, f.rec.ptr)? {
            self.mvb(&[SOp::mat(&f.sel, f.hp.ptr)], s.folded.ptr, h, h, k)?;
        } else {
            self.mvb_x(&[SOp { rows: vocab, ..SOp::q8(lm, s.out.ptr) }, SOp::mat(&f.sel, f.hp.ptr)], s.folded.ptr, h, h, k, false)?;
            top(k)?;
        }
        go!(c, q.df_walk_g, (1u32, 1), 512;
            f.rec.ptr, f.hp.ptr, f.pred.ptr, f.succ.ptr, f.res.ptr + at(1), conf + at(1), f.meta.ptr, k as i32, f.top as i32, f.rank as i32,
            d.vocab as i32, draw2 as i32, dist + at(2 * f.top));
        Ok(())
    }

    /// `flash_draft` of a drafter behind the MTP head, right after the head's cell for the token after `anchor`
    /// (`Seg::draft_behind`) with its logits over `ids`: the head's draft first, then the block's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn flash_draft_behind(
        &self,
        f: &mut Flash,
        lm: &DevMat,
        embed: &DevMat,
        anchor: u32,
        emb: &[f32],
        pos: usize,
        kmax: usize,
        ids: head::Ids,
        draw: Option<&DraftDraw>,
        out: &mut Vec<u32>,
        conf: &mut Vec<f32>,
        dist: &mut Vec<crate::sampler::Sparse>,
    ) -> Res<()> {
        let c = self.c;
        out.clear();
        conf.clear();
        dist.clear();
        let nl = f.layers.len();
        // the head's draft and at least one of the block's, whatever the round takes of them
        let k = kmax.clamp(2, f.block - 1) - 1;
        self.put_pin(f.h.ptr, emb)?;
        let los: Vec<usize> = f.layers.iter().map(|l| f.from.max((pos + 1).saturating_sub(l.window))).collect();
        let (sharp, at) = draw.map_or((0.0, [0.0; SMALL_ROWS]), |d| (d.sharp, d.at));
        let mut meta: Vec<i32> = vec![pos as i32, anchor as i32];
        meta.extend(los.iter().map(|&lo| lo as i32));
        // T1's draw is the first number, the walk's are the ones after it
        for skip in [0, 1] {
            meta.push(sharp.to_bits() as i32);
            meta.extend((0..SMALL_ROWS).map(|r| at.get(r + skip).copied().unwrap_or(0.0).to_bits() as i32));
        }
        // `q4_qsa_wsum` counts eight entries a slice past its first
        meta.extend(los.iter().map(|&lo| 8 * (pos - lo).div_ceil(32) as i32));
        debug_assert_eq!(meta.len(), 2 + 2 * nl + 2 * (1 + SMALL_ROWS));
        self.put_pin(f.meta.ptr, &meta)?;
        let key = (f.block, k, ids);
        if !(dflash_graph_on() && graph_on()) || crate::gpu_cuda::KT_ON.load(Ordering::Relaxed) {
            let b = f.behind.as_ref().ok_or("qwen4 cuda: a plain DFlash block")?;
            self.flash_behind_body(f, b, lm, embed, k, ids)?;
        } else if let Some(g) = f.graphs.get(&key) {
            unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
        } else {
            let cap = CaptureGuard::begin(c.stream)?;
            let b = f.behind.as_ref().ok_or("qwen4 cuda: a plain DFlash block")?;
            self.flash_behind_body(f, b, lm, embed, k, ids)?;
            let g = cap.end()?;
            unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
            f.graphs.insert(key, g);
        }
        self.flash_read(f, (k + 1).min(kmax), draw.is_some(), out, conf, dist)
    }

    /// Whether the rings of a drafter behind the MTP head reach `pos`.
    pub(super) fn flash_behind_at(&self, f: &Flash, pos: usize) -> bool {
        f.is_behind() && f.to == pos && f.from < pos
    }
}
