//! What the two Dory arms on CUDA keep of a sequence's attention, and its launches: the K/V slots, the far
//! fields past a seal with the archive they are built again from (`dory` has the semantics), a prompt chunk's
//! attention by GEMMs and a few rows' by the split-K kernels. K and V rows are f16: a windowed layer's in a ring
//! by position, a full layer's at their position. A caller's own kernel writes the queries (`Kv::qg`, and
//! `AttBig::qgh` for the GEMMs) and the K and V rows where [`Kv::big_target`] or [`Kv::rows_target`] says.

use super::*;
use crate::dory::{DoryCfg, FarCtx, KvMode, QT_STRIDE};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::Ordering;

/// Rows of a call: the tensor-core kernel takes 16.
pub(super) const CHUNK: usize = NMAX;
/// Rows of a prompt chunk on the GEMM path: the weights expand to f16 once
/// for them.
pub(super) const BIG: usize = 512;

/// Key blocks a row's attention may split into (`attn_rb` keeps it under 130),
/// and one more for a far field's.
pub(super) const NBCAP: usize = 192;

/// A prompt read whole (`CMF_DORY_BIG=0`, or every row's logits wanted) seals
/// before it ends at this length: its full layers' rows are on the card until
/// the seal, 36 KB a row for the nine of Dory 1.0.
const SEAL_MAX: usize = 131072;

/// Rows of a long prompt read exact before its first seal, on a card with
/// room (the wgpu path's prefix; `CMF_O1_PREFIX_MAX`, and less on a small
/// card: `o1_seal_for_card_rows`). Past them the rows leave the card.
const PREFIX_MAX: usize = 8192;

/// Rows of a sealed prompt the archive holds: a longer one has its exact rows
/// chosen there, and the rows after it go to the window and the far field.
const ARCH_MAX: usize = 131072;

/// One layer's (and loop's) K/V rows, f16 `[row][kv head][hd]`; `ring` > 0:
/// a ring of that many rows by position.
pub(super) struct Slot {
    pub k: Buf,
    pub v: Buf,
    pub cap: usize,
    pub ring: usize,
}

impl Slot {
    fn new(cap: usize, ring: usize, kv_row: usize) -> Res<Self> {
        Ok(Self { k: Buf::new(cap * kv_row * 2)?, v: Buf::new(cap * kv_row * 2)?, cap, ring })
    }
    pub fn bytes(&self) -> u64 {
        (self.k.bytes + self.v.bytes) as u64
    }
}

/// One full slot's rows past the first seal, off the card: keys and values
/// `[row][kv head][hd]`, queries one row in QT_STRIDE `[row][nh][hd]`.
struct ArchSlot {
    ord: usize,
    sl: usize,
    k: crate::pipeline::ArchStore,
    v: crate::pipeline::ArchStore,
    q: crate::pipeline::ArchStore,
}

/// A long prompt's rows from position 0 (in RAM, or in files under
/// `CMF_O1_SPILL`), and the card's staging for one chunk of every slot: K
/// and V (f16, BIG rows each) then the kept queries (f32).
pub(super) struct Archive {
    /// Rows of a chunk at most: where V and the queries of a staged slot begin.
    big: usize,
    slots: Vec<ArchSlot>,
    rows: usize,
    staging: Buf,
    /// Bytes of one slot's part of the staging.
    per: usize,
}

/// A sealed slot's far field as a prompt chunk reads it: the buffers (near K,
/// near V, key landmarks, query landmarks, inverse, maxima and masses,
/// numerators), the geometry and the window's cursor, moved by `commit`.
#[derive(Clone, Copy)]
struct FarCur {
    p: [u64; 7],
    ns: usize,
    w: usize,
    m: usize,
    scale: f32,
    rect: bool,
    win_len: usize,
    win_head: usize,
    far_len: usize,
}

impl FarCur {
    fn of(o: &HO1) -> Self {
        Self {
            p: [o.nk.ptr, o.nv.ptr, o.kt.ptr, o.qt.ptr, o.mu.ptr, o.mz.ptr, o.th.ptr],
            ns: o.ns,
            w: o.w,
            m: o.m,
            scale: o.scale,
            rect: o.rect_fm,
            win_len: o.win_len,
            win_head: o.win_head,
            far_len: o.far_len,
        }
    }

    fn store(&self, o: &mut HO1) {
        o.win_len = self.win_len;
        o.win_head = self.win_head;
        o.far_len = self.far_len;
    }

    /// The mirror's rows before a chunk: the sinks with the kept rows, then
    /// the window (unwrapped until it is full).
    fn near(&self) -> usize {
        self.ns + self.win_len
    }

    /// The chunk of `b` rows written after the near rows goes into the
    /// window: the first fill its room where they are; past a full window
    /// each takes the oldest's slot, which goes into the far sums first (the
    /// hybrid arm's prompt commit).
    unsafe fn commit(&mut self, c: &Ctx, hfx: &HFuncs, b: usize, nh: usize, nk: usize, kv_row: usize) -> Res<()> {
        let (n0, w) = (self.near(), self.w);
        if b > w {
            return Err(format!("a chunk of {b} rows over a window of {w}"));
        }
        let fill = b.min(w - self.win_len);
        let rest = b - fill;
        let head0 = if self.win_len == w { self.win_head } else { 0 };
        if rest > 0 {
            let [kp, vp, _, qt, _, mz, th] = self.p;
            let (m_i, nk_i, ns_i, w_i, h0_i, e_i) = (self.m as i32, nk as i32, self.ns as i32, w as i32, head0 as i32, rest as i32);
            let warps = nh * self.m;
            let row_b = kv_row * 2;
            unsafe {
                c.launch(hfx.far_insert_n, ((warps * 32).div_ceil(256) as u32, 1), 256, 0, kargs!(kp, vp, qt, mz, th, m_i, nk_i, self.scale, ns_i, w_i, h0_i, e_i))?;
                // the rows past the window's room into the freed slots: two runs at most
                let src = n0 + fill;
                let r1 = rest.min(w - head0);
                for (dst, from, n) in [(self.ns + head0, src, r1), (self.ns, src + r1, rest - r1)] {
                    if n == 0 {
                        continue;
                    }
                    cu::memcpy_dtod_async(kp + (dst * row_b) as u64, kp + (from * row_b) as u64, n * row_b, c.stream).map_err(derr)?;
                    cu::memcpy_dtod_async(vp + (dst * row_b) as u64, vp + (from * row_b) as u64, n * row_b, c.stream).map_err(derr)?;
                }
            }
            self.win_head = (head0 + rest) % w;
            self.far_len += rest;
        }
        self.win_len = (self.win_len + b).min(w);
        Ok(())
    }
}

/// A sealed slot's far field at a mark: near K, near V, masses, numerators, and its cursors.
pub(super) struct FarCopy {
    key: (u64, usize),
    epoch: u64,
    pub bufs: [Buf; 4],
    next_pos: Option<usize>,
    /// Rows in the window, its oldest, rows in the far field.
    at: [usize; 3],
}

/// A sealed slot's far field for the launches: its buffers (near K, near V,
/// key landmarks, query landmarks, inverse, maxima and masses, numerators),
/// landmarks, scale and rectification.
type FarDev = ([u64; 7], usize, f32, bool);

/// A full slot's rows on the host for its seal: ordinal, slot, keys, values
/// and the queries kept one in QT_STRIDE.
type SlotRows = (usize, usize, Vec<f32>, Vec<f32>, Vec<f32>);

/// The kernels of `dory.cu` the launches here use (its HPK and HD are the model's).
#[derive(Clone, Copy)]
pub(super) struct AttFx {
    pub attn: cs::CUfunction,
    pub finish_m: cs::CUfunction,
    pub softmax_w: cs::CUfunction,
}

/// An attention layer as its launches see it.
#[derive(Clone, Copy)]
pub(super) struct AttLayer {
    pub ord: usize,
    /// In the looped block.
    pub rec: bool,
    /// 0: every position.
    pub window: usize,
    /// Rows of its ring (0: rows at their position).
    pub ring: usize,
}

/// Where a call's K and V rows go, and what the kernel that writes them needs beside.
#[derive(Clone, Copy)]
pub(super) struct Target {
    pub k: u64,
    pub v: u64,
    /// The kept queries of a full slot (0: none).
    pub qtr: u64,
    /// Row b goes to `at + b`, in a ring of `ring` rows when that is not 0.
    pub at: i32,
    pub ring: i32,
    /// A sealed slot's call record instead: row b at `fci[1] + b`.
    pub fci: u64,
}

/// The prompt path's attention scratch.
pub(super) struct AttBig {
    pub qgh: Buf,
    aog: Buf,
    isum: Buf,
    /// full layers' scores and exponentials, grown as the context does
    bs: Buf,
    bp: Buf,
    bcap: usize,
    /// a windowed layer's keys and values unwrapped from its ring
    kc: Buf,
    vc: Buf,
    /// past the seal, per row and head: the near part's factor, the far
    /// numerator's, the far scale and mass, then the far numerators
    fa: Buf,
    fc: Buf,
    fm: Buf,
    fz: Buf,
    fnum: Buf,
}

/// The attention's working buffers: of no sequence, whoever has the card uses them.
pub(super) struct AttWork {
    /// The rows' queries `[kv head][row][head of the group][hd]`.
    pub qg: Buf,
    pub s: Buf,
    pub s_keys: usize,
    pub mx: Buf,
    pub pp: Buf,
    pub ee: Buf,
    pub big: Option<AttBig>,
}

impl AttWork {
    /// For calls of up to `rows` rows; `few`: the split-K kernels' buffers too.
    pub fn new(cf: &DoryCfg, rows: usize, few: bool) -> Res<Self> {
        let qs = cf.nh * cf.hd;
        let f4 = |n: usize| Buf::new(n * 4);
        let k = if few { CHUNK * NBCAP } else { 1 };
        Ok(Self { qg: f4(rows * qs)?, s: f4(64)?, s_keys: 0, mx: f4(k * cf.nh)?, pp: f4(k * qs)?, ee: f4(k * cf.nh)?, big: None })
    }
}

/// One sequence's attention on the card.
pub(super) struct Kv {
    pub id: u64,
    /// Rows of a prompt chunk at most.
    pub big: usize,
    pub fx: AttFx,
    pub hfx: Arc<HFuncs>,
    pub slots: Vec<Vec<Slot>>,
    /// The full layers' ordinals.
    pub full: Vec<usize>,
    /// A sealed layer's call record.
    pub ci: Buf,
    /// The call's record the kernels read their positions from: [0] pos0.
    pub cr: Buf,
    pub sealed: bool,
    pub o1_refused: bool,
    pub seal_epoch: u64,
    /// The queries of a full slot, one row in QT_STRIDE, until the seal.
    pub qtrace: HashMap<(usize, usize), (Buf, usize)>,
    /// The sealed slots (their far fields are the arm's, keyed (id, ordinal
    /// * 16 + slot)).
    pub far: Vec<(usize, usize)>,
    /// A long prompt's rows past its first seal, until its far field is
    /// built again over all of them.
    pub arch: Option<Archive>,
    /// Rows a long prompt reads exact before it seals on this card.
    pub prefix: usize,
    /// The rows a prompt ends at (0 for a decode step): a full slot grows to
    /// them and no further while the prompt is read.
    pub rows_hint: usize,
}

/// A prompt chunk's attention: its rows, the far fields' cursors as the chunk moves them, the archive's staged parts.
pub(super) struct BigCall {
    pos: usize,
    b: usize,
    bn_max: usize,
    far: RefCell<HashMap<(usize, usize), FarCur>>,
    /// (slot, rows, query rows)
    caps: RefCell<Vec<(usize, usize, usize)>>,
}

/// The attention of a call of a few rows.
pub(super) struct RowCall {
    pos: usize,
    k: usize,
    /// A sealed slot's call record: its bytes' place, its fields, does the oldest row leave the window.
    far_ci: HashMap<(usize, usize), (u64, [i32; 8], bool)>,
    o1: HashMap<(usize, usize), FarDev>,
}

impl Kv {
    /// `held` rows' bytes of every full slot (K, V and the query trace) set how long a prompt reads exact.
    pub fn new(fx: AttFx, hfx: Arc<HFuncs>, attn_layers: usize, full: Vec<usize>, row_bytes: u64, big: usize, c: &Ctx) -> Res<Self> {
        Ok(Self {
            id: 0,
            big,
            fx,
            hfx,
            slots: (0..attn_layers).map(|_| Vec::new()).collect(),
            full,
            ci: Buf::new(64)?,
            cr: Buf::new(64)?,
            sealed: false,
            o1_refused: false,
            seal_epoch: 0,
            qtrace: HashMap::new(),
            far: Vec::new(),
            arch: None,
            prefix: crate::pipeline::o1_seal_for_card_rows(PREFIX_MAX, c.resident.load(Ordering::Relaxed), row_bytes),
            rows_hint: 0,
        })
    }

    /// Room for `need` rows in a slot; a full layer's grows, keeping its rows.
    fn ensure_slot(&mut self, c: &Ctx, ord: usize, sl: usize, need: usize, ring: usize, kv_row: usize) -> Res<()> {
        let row = &mut self.slots[ord];
        while row.len() <= sl {
            let s = Slot::new(if ring > 0 { ring } else { need.max(4096) }, ring, kv_row)?;
            c.kv_bytes.fetch_add(s.bytes(), Ordering::Relaxed);
            row.push(s);
        }
        let s = &mut row[sl];
        if s.cap >= need || s.ring > 0 {
            return Ok(());
        }
        // doubling, but no further than the prompt's end while one is read
        let hint = self.rows_hint;
        let cap = need.max(s.cap * 2);
        let cap = if hint >= need { cap.min(hint) } else { cap };
        let n = Slot::new(cap, 0, kv_row)?;
        let old = s.cap * kv_row * 2;
        unsafe {
            cu::memcpy_dtod_async(n.k.ptr, s.k.ptr, old, c.stream).map_err(derr)?;
            cu::memcpy_dtod_async(n.v.ptr, s.v.ptr, old, c.stream).map_err(derr)?;
        }
        c.sync()?;
        c.kv_bytes.fetch_add(n.bytes(), Ordering::Relaxed);
        c.kv_bytes.fetch_sub(s.bytes(), Ordering::Relaxed);
        *s = n;
        Ok(())
    }

    /// The slots a call of `k` rows at `pos` writes, and the queries a seal will want.
    pub fn prepare(&mut self, c: &Ctx, cf: &DoryCfg, layers: &[AttLayer], o1: bool, pos: usize, k: usize, loops: usize) -> Res<()> {
        let (nh, hd) = (cf.nh, cf.hd);
        let kv_row = cf.nk * hd;
        for a in layers {
            let n = if a.rec && cf.kv == KvMode::PerLoop { loops } else { 1 };
            for sl in 0..n {
                if a.ring > 0 {
                    self.ensure_slot(c, a.ord, sl, a.ring, a.ring, kv_row)?;
                    continue;
                }
                if self.sealed {
                    continue;
                }
                self.ensure_slot(c, a.ord, sl, pos + k, 0, kv_row)?;
                if o1 && !self.o1_refused {
                    let need = (pos + k).div_ceil(QT_STRIDE) * nh * hd;
                    let hint = self.rows_hint.div_ceil(QT_STRIDE) * nh * hd;
                    let e = self.qtrace.entry((a.ord, sl)).or_insert_with(|| (Buf::new(64).unwrap(), 0));
                    if e.1 < need {
                        let cap = need.max(e.1 * 2).max(4096 / QT_STRIDE * nh * hd);
                        let cap = if hint >= need { cap.min(hint.max(4096 / QT_STRIDE * nh * hd)) } else { cap };
                        let nb = Buf::new(cap * 4)?;
                        if e.1 > 0 {
                            unsafe { cu::memcpy_dtod_async(nb.ptr, e.0.ptr, e.1 * 4, c.stream).map_err(derr)? };
                            c.sync()?;
                        }
                        *e = (nb, cap);
                    }
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------- a prompt chunk by GEMMs

    /// Opens a chunk of `b` rows at `pos` ([`Self::prepare`] first). `window`: the widest windowed layer's.
    pub fn big_begin(&self, c: &Ctx, w: &mut AttWork, cf: &DoryCfg, window: usize, pos: usize, b: usize) -> Res<BigCall> {
        let (nh, qs) = (cf.nh, cf.nh * cf.hd);
        if w.big.is_none() {
            let big = self.big;
            let win = window + big;
            w.big = Some(AttBig {
                qgh: Buf::new(big * qs * 2)?,
                aog: Buf::new(big * qs * 4)?,
                isum: Buf::new(big * nh * 4)?,
                bs: Buf::new(64)?,
                bp: Buf::new(64)?,
                bcap: 0,
                kc: Buf::new(if window > 0 { win * cf.nk * cf.hd * 2 } else { 64 })?,
                vc: Buf::new(if window > 0 { win * cf.nk * cf.hd * 2 } else { 64 })?,
                fa: Buf::new(big * nh * 4)?,
                fc: Buf::new(big * nh * 4)?,
                fm: Buf::new(big * nh * 4)?,
                fz: Buf::new(big * nh * 4)?,
                fnum: Buf::new(big * qs * 4)?,
            });
        }
        // the sealed slots' far fields, their cursors moved as the chunk commits
        let mut far = HashMap::new();
        if self.sealed {
            let st = c.st.lock().unwrap();
            for &(ord, sl) in &self.far {
                let o = st.hyb.o1.get(&(self.id, ord * 16 + sl)).ok_or("a sealed slot without its far field")?;
                if o.win_len + b > o.w + SEAL_ROWS {
                    return Err(format!("a chunk of {b} rows after {} near rows", o.ns + o.win_len));
                }
                far.insert((ord, sl), FarCur::of(o));
            }
        }
        let near_max = far.values().map(|f| f.ns + f.w).max().unwrap_or(0);
        // the full layers' scores of this chunk: hy's budget, halved rows past it
        let win_keys = window + b;
        let keys = if self.sealed { (near_max + b).max(win_keys) } else { (pos + b).max(win_keys) };
        let fit = |n: usize| keys * n * nh * 4 <= 384 << 20;
        let mut bn_max = b.min(att_rows());
        while bn_max > 16 && !fit(bn_max) {
            bn_max = bn_max.div_ceil(2);
        }
        let bg = w.big.as_mut().unwrap();
        let need = keys * bn_max * nh;
        if need > bg.bcap {
            c.sync()?;
            let cap = need.max(bg.bcap + bg.bcap / 2);
            bg.bs = Buf::new(cap * 4)?;
            bg.bp = Buf::new(cap * 2)?;
            bg.bcap = cap;
        }
        Ok(BigCall { pos, b, bn_max, far: RefCell::new(far), caps: RefCell::new(Vec::new()) })
    }

    /// Where slot `sl` of a layer takes the chunk's K and V rows: a slot's at their position (a ring's by it), or a
    /// far field's mirror after its near rows.
    pub fn big_target(&self, call: &BigCall, a: &AttLayer, sl: usize) -> Target {
        let sealed = if a.ring > 0 { None } else { call.far.borrow().get(&(a.ord, sl)).copied() };
        match sealed {
            Some(f) => Target { k: f.p[0], v: f.p[1], qtr: 0, at: f.near() as i32, ring: 0, fci: 0 },
            None => {
                let slot = &self.slots[a.ord][sl];
                Target { k: slot.k.ptr, v: slot.v.ptr, qtr: self.qtrace.get(&(a.ord, sl)).map_or(0, |x| x.0.ptr), at: call.pos as i32, ring: slot.ring as i32, fci: 0 }
            }
        }
    }

    /// The chunk's attention into `ao` (f16 `[row][nh * hd]`) once the queries and K, V are written. `last`: this
    /// pass's rows stay in the slot (a last-loop cache writes the earlier passes' over). `gate` 0: none.
    #[allow(clippy::too_many_arguments)]
    pub fn big_attend(&self, c: &Ctx, w: &AttWork, cf: &DoryCfg, call: &BigCall, a: &AttLayer, sl: usize, last: bool, gate: u64, ao: u64) -> Res<()> {
        let (nh, nk, hd) = (cf.nh, cf.nk, cf.hd);
        let (qs, kvs, hpk) = (nh * hd, nk * hd, nh / nk);
        let (pos, b, bn_max) = (call.pos, call.b, call.bn_max);
        let (hfx, bg) = (&*self.hfx, w.big.as_ref().unwrap());
        let (nh_i, b_i, one) = (nh as i32, b as i32, 1i32);
        let (lda, grow) = (kvs, hpk * hd);
        let n_ao = (b * qs) as u64;
        let sealed = if a.ring > 0 { None } else { call.far.borrow().get(&(a.ord, sl)).copied() };
        if let Some(mut f) = sealed {
            // past the seal: the near rows before the chunk all
            // visible, the chunk's causally (a near row r sits at
            // position col_base + r for the mask), and the far part
            let n0 = f.near();
            let [kp, vp, kt, _, mu, mz, th] = f.p;
            let far_on = f.far_len > 0;
            if far_on {
                let (m_i, rf) = (f.m as i32, f.rect as i32);
                unsafe {
                    c.launch(hfx.far_rows, (nh as u32, b as u32), 256, 0, kargs!(w.qg.ptr, kt, mu, mz, th, bg.fm.ptr, bg.fz.ptr, bg.fnum.ptr, m_i, nh_i, f.scale, rf, b_i))?;
                }
            }
            let col_base = pos - n0;
            let mut b0 = 0usize;
            while b0 < b {
                let bn = (b - b0).min(bn_max);
                let p0 = pos + b0;
                let l_rows = n0 + b0 + bn;
                let cols = bn * hpk;
                let (l_i, p0_i, cb_i, hpk_i, cols_i, istride) = (l_rows as i32, p0 as i32, col_base as i32, hpk as i32, cols as i32, (b * hpk) as i32);
                let off = (b0 * hpk * 4) as u64;
                let (fmp, fzp) = if far_on { (bg.fm.ptr + (b0 * nh * 4) as u64, bg.fz.ptr + (b0 * nh * 4) as u64) } else { (0u64, 0u64) };
                unsafe {
                    gemm_batched_h(c, true, l_rows, cols, hd, cf.attn_scale, kp, lda, hd, bg.qgh.ptr + (b0 * grow * 2) as u64, hd, b * grow, bg.bs.ptr, l_rows, l_rows * cols, nk)?;
                    c.launch(
                        hfx.softmax_hf,
                        ((nk * cols) as u32, 1),
                        256,
                        0,
                        kargs!(bg.bs.ptr, bg.bp.ptr, bg.isum.ptr + off, bg.fa.ptr + off, bg.fc.ptr + off, l_i, p0_i, cb_i, hpk_i, cols_i, istride, fmp, fzp, nh_i),
                    )?;
                    gemm_batched_h(c, false, hd, cols, l_rows, 1.0, vp, lda, hd, bg.bp.ptr, l_rows, l_rows * cols, bg.aog.ptr + (b0 * grow * 4) as u64, hd, b * grow, nk)?;
                }
                b0 += bn;
            }
            let fnp = if far_on { bg.fnum.ptr } else { 0u64 };
            unsafe {
                c.launch(hfx.attn_out_f, (n_ao.div_ceil(256) as u32, 1), 256, 0, kargs!(bg.aog.ptr, bg.isum.ptr, bg.fa.ptr, bg.fc.ptr, fnp, gate, ao, nh_i, b_i, one))?;
            }
            if last {
                if let Some(ar) = self.arch.as_ref() {
                    let i = ar.slots.iter().position(|s| (s.ord, s.sl) == (a.ord, sl)).ok_or("an archived slot missing")?;
                    unsafe { stage_rows(c, ar, i, kp, vp, n0, b, w.qg.ptr, nh, nk, hd, pos)? };
                    call.caps.borrow_mut().push((i, b, kept_queries(pos, b)));
                }
                unsafe { f.commit(c, hfx, b, nh, nk, kvs)? };
                call.far.borrow_mut().insert((a.ord, sl), f);
            }
            return Ok(());
        }
        let slot = &self.slots[a.ord][sl];
        if a.window > 0 {
            // a window: its keys unwrapped from the ring (two copies
            // at most), then the full layer's GEMMs with a windowed
            // softmax
            let win_i = a.window as i32;
            let lo_min = (pos + 1).saturating_sub(a.window);
            let l_rows = pos + b - lo_min;
            let row_b = kvs * 2;
            let ring = slot.ring;
            let mut at = 0usize;
            while at < l_rows {
                let src = (lo_min + at) % ring;
                let n = (l_rows - at).min(ring - src);
                unsafe {
                    cu::memcpy_dtod_async(bg.kc.ptr + (at * row_b) as u64, slot.k.ptr + (src * row_b) as u64, n * row_b, c.stream).map_err(derr)?;
                    cu::memcpy_dtod_async(bg.vc.ptr + (at * row_b) as u64, slot.v.ptr + (src * row_b) as u64, n * row_b, c.stream).map_err(derr)?;
                }
                at += n;
            }
            let mut b0 = 0usize;
            while b0 < b {
                let bn = (b - b0).min(bn_max);
                let cols = bn * hpk;
                let (l_i, p0_i, cb_i, cols_i, istride) = (l_rows as i32, (pos + b0) as i32, lo_min as i32, cols as i32, (b * hpk) as i32);
                let isum = bg.isum.ptr + (b0 * hpk * 4) as u64;
                unsafe {
                    gemm_batched_h(c, true, l_rows, cols, hd, cf.attn_scale, bg.kc.ptr, lda, hd, bg.qgh.ptr + (b0 * grow * 2) as u64, hd, b * grow, bg.bs.ptr, l_rows, l_rows * cols, nk)?;
                    c.launch(self.fx.softmax_w, ((nk * cols) as u32, 1), 256, 0, kargs!(bg.bs.ptr, bg.bp.ptr, isum, l_i, p0_i, cb_i, cols_i, istride, win_i))?;
                    gemm_batched_h(c, false, hd, cols, l_rows, 1.0, bg.vc.ptr, lda, hd, bg.bp.ptr, l_rows, l_rows * cols, bg.aog.ptr + (b0 * grow * 4) as u64, hd, b * grow, nk)?;
                }
                b0 += bn;
            }
        } else {
            // a full layer: scores of every key by GEMM, the masked
            // softmax, values by GEMM (rows from position 0)
            let mut b0 = 0usize;
            while b0 < b {
                let bn = (b - b0).min(bn_max);
                let p0 = pos + b0;
                let l_rows = p0 + bn;
                let cols = bn * hpk;
                let (l_i, p0_i, cb_i, hpk_i, cols_i, istride) = (l_rows as i32, p0 as i32, 0i32, hpk as i32, cols as i32, (b * hpk) as i32);
                let isum = bg.isum.ptr + (b0 * hpk * 4) as u64;
                unsafe {
                    gemm_batched_h(c, true, l_rows, cols, hd, cf.attn_scale, slot.k.ptr, lda, hd, bg.qgh.ptr + (b0 * grow * 2) as u64, hd, b * grow, bg.bs.ptr, l_rows, l_rows * cols, nk)?;
                    // no window, no sinks, no block route: the kernel's every argument, the unused ones zero
                    let (no_i, no_p, nk_i) = (0i32, 0u64, nk as i32);
                    c.launch(hfx.softmax_h, ((nk * cols) as u32, 1), 256, 0, kargs!(bg.bs.ptr, bg.bp.ptr, isum, l_i, p0_i, cb_i, hpk_i, cols_i, istride, no_i, no_p, no_p, no_i, no_i, no_i, nk_i))?;
                    gemm_batched_h(c, false, hd, cols, l_rows, 1.0, slot.v.ptr, lda, hd, bg.bp.ptr, l_rows, l_rows * cols, bg.aog.ptr + (b0 * grow * 4) as u64, hd, b * grow, nk)?;
                }
                b0 += bn;
            }
        }
        unsafe { c.launch(hfx.attn_out, (n_ao.div_ceil(256) as u32, 1), 256, 0, kargs!(bg.aog.ptr, bg.isum.ptr, gate, ao, nh_i, b_i, one)) }
    }

    /// The chunk is through the stack: the far fields' cursors kept, the staged rows into the archive.
    pub fn big_end(&mut self, c: &Ctx, cf: &DoryCfg, call: BigCall) -> Res<()> {
        if self.sealed {
            let mut st = c.st.lock().unwrap();
            for (&(ord, sl), f) in call.far.borrow().iter() {
                if let Some(o) = st.hyb.o1.get_mut(&(self.id, ord * 16 + sl)) {
                    f.store(o);
                }
            }
        }
        let caps = call.caps.into_inner();
        if !caps.is_empty()
            && let Err(e) = archive_take(c, self, cf, &caps, call.pos, call.b)
        {
            give_up_rows(self, &e);
        }
        Ok(())
    }

    // ------------------------------------------- a few rows, the split-K kernels

    /// Opens a call of `k` rows at `pos` ([`Self::prepare`] first): the scores' room, the position record, and the
    /// far fields' call records, made once per sealed slot: a token's row takes its window slot now (the oldest row
    /// into the far sums first, once the window is full); several rows (a prompt's last ones) go after the near rows,
    /// read by the rows after them as a verify window's on the hybrid arm, and enter the window once the call is done.
    pub fn rows_begin(&mut self, c: &Ctx, w: &mut AttWork, cf: &DoryCfg, window: usize, pos: usize, k: usize) -> Res<RowCall> {
        // a row's keys are bounded by its slot: a sliding layer's window, a full
        // layer's capacity (or the near field once sealed), so a recorded graph
        // covers every position up to them
        let full_bound = self.slots.iter().flatten().filter(|s| s.ring == 0).map(|s| s.cap).max().unwrap_or(0);
        let keys = full_bound.max(window).max(if self.sealed { crate::dory::MAX_NEAR } else { 0 });
        if keys > w.s_keys {
            let cap = keys.next_multiple_of(4096).max(w.s_keys * 2);
            c.sync()?;
            w.s = Buf::new(CHUNK * cf.nh * cap * 4)?;
            w.s_keys = cap;
        }
        unsafe { cu::memcpy_htod_async(self.cr.ptr, &[pos as i32, k as i32], c.stream).map_err(derr)? };
        let mut call = RowCall { pos, k, far_ci: HashMap::new(), o1: HashMap::new() };
        if !self.sealed {
            return Ok(call);
        }
        let mut ci_host: Vec<i32> = Vec::new();
        let mut st = c.st.lock().unwrap();
        for &(ord, sl) in &self.far {
            let o = st.hyb.o1.get_mut(&(self.id, ord * 16 + sl)).ok_or("a sealed slot without its far field")?;
            let at = (ci_host.len() * 4) as u64;
            let (rec, evict) = if k > 1 {
                let base = o.ns + o.win_len;
                if o.win_len + k > o.w + SEAL_ROWS || k > o.w {
                    return Err(format!("{k} rows after {base} near rows of a far field"));
                }
                ([base as i32, base as i32, attn_rb(base + k) as i32, w.s_keys as i32, NBCAP as i32, 1, base as i32, (o.far_len > 0) as i32], false)
            } else {
                let full = o.win_len == o.w;
                let row = o.ns + if full { o.win_head } else { o.win_len };
                if full {
                    o.far_len += 1;
                    o.win_head = (o.win_head + 1) % o.w;
                } else {
                    o.win_len += 1;
                }
                let keys = o.ns + o.win_len;
                // a full ring's evicted row goes into the far sums first
                ([(keys - 1) as i32, row as i32, attn_rb(keys) as i32, w.s_keys as i32, NBCAP as i32, 1, row as i32, (o.far_len > 0) as i32], full)
            };
            call.far_ci.insert((ord, sl), (at, rec, evict));
            ci_host.extend_from_slice(&rec);
            call.o1.insert((ord, sl), (FarCur::of(o).p, o.m, o.scale, o.rect_fm));
        }
        drop(st);
        if ci_host.len() * 4 > self.ci.bytes {
            self.ci = Buf::new(ci_host.len() * 4 * 2)?;
        }
        unsafe { cu::memcpy_htod_async(self.ci.ptr, &ci_host, c.stream).map_err(derr)? };
        Ok(call)
    }

    /// Before a layer's K and V rows are written: the row the window gives up goes into the far sums. `first`: not a
    /// later pass of the same position (on the last-loop cache it writes its row over: no second eviction).
    pub fn rows_target(&self, c: &Ctx, cf: &DoryCfg, call: &RowCall, a: &AttLayer, sl: usize, first: bool) -> Res<Target> {
        if !self.sealed || a.ring > 0 {
            let slot = &self.slots[a.ord][sl];
            return Ok(Target { k: slot.k.ptr, v: slot.v.ptr, qtr: self.qtrace.get(&(a.ord, sl)).map_or(0, |b| b.0.ptr), at: call.pos as i32, ring: slot.ring as i32, fci: 0 });
        }
        let (cio, _, evict) = call.far_ci.get(&(a.ord, sl)).ok_or("no call record for a sealed slot")?;
        let (lb, fm, scale, _) = call.o1.get(&(a.ord, sl)).ok_or("a sealed slot without its far field")?;
        let cip = self.ci.ptr + cio;
        if first && *evict {
            let (fm_i, nk_i) = (*fm as i32, cf.nk as i32);
            unsafe { c.launch(self.hfx.far_insert, ((cf.nh * fm).div_ceil(8) as u32, 1), 256, 0, kargs!(lb[0], lb[1], lb[3], lb[5], lb[6], cip, fm_i, nk_i, *scale))? };
        }
        Ok(Target { k: lb[0], v: lb[1], qtr: 0, at: 0, ring: 0, fci: cip })
    }

    /// Where rows from position `pos` on go in slot `sl` of a full layer: K, V, the kept queries (0: none), the first row's
    /// place, and whether the slot holds every row (false: a far field, `call` its call).
    pub fn rows_place(&self, call: Option<&RowCall>, a: &AttLayer, sl: usize, pos: usize) -> Res<(u64, u64, u64, usize, bool)> {
        let Some(call) = call else {
            let s = &self.slots[a.ord][sl];
            return Ok((s.k.ptr, s.v.ptr, self.qtrace.get(&(a.ord, sl)).map_or(0, |b| b.0.ptr), pos, true));
        };
        let rec = call.far_ci.get(&(a.ord, sl)).ok_or("no call record for a sealed slot")?.1;
        let lb = call.o1.get(&(a.ord, sl)).ok_or("a sealed slot without its far field")?.0;
        Ok((lb[0], lb[1], 0, rec[1] as usize, false))
    }

    /// The rows' attention as the output projection's planes `out` (`[row][nh * hd]`).
    /// `qg`: the queries of its first row in the work buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn rows_attend(&self, c: &Ctx, w: &AttWork, cf: &DoryCfg, call: &RowCall, a: &AttLayer, sl: usize, qg: u64, gate: u64, out: &Planes) -> Res<()> {
        let (hfx, k) = (&*self.hfx, call.k);
        let (nh, nk) = (cf.nh, cf.nk);
        let (k_i, nh_i, nk_i, st_i, scale) = (k as i32, nh as i32, nk as i32, out.stride as i32, cf.attn_scale);
        if self.sealed && a.ring == 0 {
            let (cio, rec, _) = call.far_ci.get(&(a.ord, sl)).ok_or("no call record for a sealed slot")?;
            let (lb, fm, fscale, frect) = call.o1.get(&(a.ord, sl)).ok_or("a sealed slot without its far field")?;
            let cip = self.ci.ptr + cio;
            let (fm_i, frect_i, r0, nul) = (*fm as i32, *frect as i32, 0i32, 0u64);
            let (n0_i, rb_i, ncap_i, nbcap_i) = (rec[0], rec[2], rec[3], rec[4]);
            let nblk = (w.s_keys / rb_i as usize).min(NBCAP - 1) as u32;
            return unsafe {
                c.launch_3d(hfx.scores, (nblk, nk as u32, k as u32), 256, 0, kargs!(qg, lb[0], w.s.ptr, w.mx.ptr, n0_i, r0, nk_i, scale, rb_i, ncap_i, nbcap_i, k_i, cip, nul, r0, r0))?;
                if k == 1 {
                    c.launch(hfx.far_prep, (nh as u32, 1), 256, 0, kargs!(qg, lb[2], lb[4], lb[5], lb[6], w.mx.ptr, w.pp.ptr, w.ee.ptr, cip, fm_i, nh_i, *fscale, frect_i))?;
                } else {
                    c.launch(hfx.far_prep_b, (nh as u32, k as u32), 256, 0, kargs!(qg, lb[2], lb[4], lb[5], lb[6], w.mx.ptr, w.pp.ptr, w.ee.ptr, cip, fm_i, nh_i, *fscale, frect_i, k_i))?;
                }
                c.launch_3d(hfx.values, (nblk, nk as u32, k as u32), 256, 0, kargs!(w.s.ptr, w.mx.ptr, lb[1], w.pp.ptr, w.ee.ptr, n0_i, r0, nk_i, rb_i, ncap_i, nbcap_i, k_i, cip, nul, nul, r0, r0))?;
                c.launch(hfx.finish, (nh as u32, k as u32), 256, 0, kargs!(w.pp.ptr, w.ee.ptr, gate, out.p0, out.p1, out.p1, st_i, n0_i, rb_i, nh_i, nbcap_i, cip, nul))
            };
        }
        let slot = &self.slots[a.ord][sl];
        let bound = if a.window > 0 { a.window } else { slot.cap };
        // smaller key blocks than the arm's, more of them (at most 128)
        let rb = (attn_rb(bound) / 2).max(32).max(bound.div_ceil(128));
        let nblk = bound.div_ceil(rb) as u32;
        let (pos_i, cap_i, win_i, rb_i, nbcap_i, crp) = (call.pos as i32, slot.ring as i32, a.window as i32, rb as i32, NBCAP as i32, self.cr.ptr);
        unsafe {
            c.launch_3d(self.fx.attn, (k as u32, nblk, nk as u32), 256, 0, kargs!(qg, slot.k.ptr, slot.v.ptr, w.pp.ptr, w.ee.ptr, w.mx.ptr, pos_i, cap_i, win_i, nk_i, scale, rb_i, nbcap_i, k_i, crp))?;
            c.launch(self.fx.finish_m, (nh as u32, k as u32), 256, 0, kargs!(w.pp.ptr, w.ee.ptr, w.mx.ptr, gate, out.p0, out.p1, st_i, pos_i, win_i, rb_i, nh_i, nbcap_i, crp))
        }
    }

    /// Several rows written after the near rows go into the window (the last pass's on the last-loop cache: the
    /// earlier ones were written over).
    pub fn rows_end(&self, c: &Ctx, cf: &DoryCfg, call: &RowCall) -> Res<()> {
        if call.k == 1 { Ok(()) } else { self.rows_enter(c, cf, call.k) }
    }

    /// The first `k` of the rows that lie after a sealed slot's near rows enter its window.
    pub fn rows_enter(&self, c: &Ctx, cf: &DoryCfg, k: usize) -> Res<()> {
        if !self.sealed {
            return Ok(());
        }
        let mut st = c.st.lock().unwrap();
        for &(ord, sl) in &self.far {
            let o = st.hyb.o1.get_mut(&(self.id, ord * 16 + sl)).ok_or("a sealed slot without its far field")?;
            let mut f = FarCur::of(o);
            unsafe { f.commit(c, &self.hfx, k, cf.nh, cf.nk, cf.nk * cf.hd)? };
            f.store(o);
        }
        Ok(())
    }

    /// The pointers a recorded call holds: a graph replays while they do.
    pub fn sig(&self, w: &AttWork, call: &RowCall) -> Vec<u64> {
        let mut v: Vec<u64> = self.slots.iter().flatten().flat_map(|s| [s.k.ptr, s.v.ptr, s.cap as u64]).collect();
        let mut tr: Vec<_> = self.qtrace.iter().map(|(&(o, s), b)| ((o * 16 + s) as u64, b.0.ptr)).collect();
        tr.sort_unstable();
        v.extend(tr.into_iter().flat_map(|(a, b)| [a, b]));
        v.extend([w.s.ptr, w.s_keys as u64, self.ci.ptr, self.sealed as u64]);
        let mut fc: Vec<_> = call.far_ci.iter().map(|(&(o, s), &(off, _, ins))| ((o * 16 + s) as u64, off, ins as u64)).collect();
        fc.sort_unstable();
        v.extend(fc.into_iter().flat_map(|(a, b, i)| [a, b, i]));
        // a far field built again (a long prompt's rebuild, a new sequence's
        // seal) has buffers of its own
        let mut fp: Vec<_> = call.o1.iter().map(|(&(o, s), f)| ((o * 16 + s) as u64, f.0)).collect();
        fp.sort_unstable();
        v.extend(fp.into_iter().flat_map(|(a, p)| std::iter::once(a).chain(p)));
        v
    }

    /// Does a prompt call of `n` rows at `pos0` go in stages: the prefix exact, a seal, the rest past it, and the far
    /// field built again with its exact rows before the last EXACT_TAIL rows (they read the chosen ones)?
    pub fn plan(&mut self, o1: Option<crate::dory::DoryO1>, gemm: bool, pos0: usize, n: usize) -> Stages {
        let end = pos0 + n;
        // a prompt shorter than this stays exact; a longer one seals at its end,
        // or after its first `seal_at` rows when they are not the most of it
        let seal_at = o1.map_or(usize::MAX, |o| o.seal.min(self.prefix));
        let staged = o1.is_some() && far_chunks_on() && gemm && !self.sealed && !self.o1_refused && pos0 < seal_at && end > seal_at + crate::dory::EXACT_TAIL;
        // a full slot grows to the rows it will hold before the seal and no
        // further (a prompt that stays exact doubles it, for its decode)
        self.rows_hint = match () {
            _ if n <= 1 => 0,
            _ if staged => seal_at,
            _ if end >= seal_at => end,
            _ => 0,
        };
        Stages { o1, seal_at, staged, end, rebuild_at: end.saturating_sub(crate::dory::EXACT_TAIL).min(ARCH_MAX) }
    }

    /// Before the rows from `pos` on: the far field built again when its time has come (`gemm`: a prompt chunk).
    pub fn before(&mut self, c: &Ctx, m: &FarCtx, s: &Stages, pos: usize, gemm: bool) {
        if self.arch.is_some()
            && (!gemm || pos >= s.rebuild_at)
            && let Some(o1) = s.o1
        {
            rebuild(c, self, m, o1, pos);
        }
    }

    /// Rows a prompt chunk of at most `k` takes at `pos`: no further than the seal, or the far field's second building.
    pub fn cut(&self, s: &Stages, pos: usize, k: usize) -> usize {
        let k = if s.staged && !self.sealed { k.min(s.seal_at - pos) } else { k };
        if self.arch.is_some() { k.min(s.rebuild_at - pos) } else { k }
    }

    /// After the rows up to `rows`: the seal when it is due. At a prompt's end its rows go exact first; a long one
    /// seals after its prefix (or, read whole, before its rows outgrow the card). A refused seal only costs the
    /// layers their far field: they stay exact.
    pub fn after(&mut self, c: &Ctx, w: &mut AttWork, m: &FarCtx, s: &Stages, rows: usize) {
        let Some(o1) = s.o1.filter(|_| !self.sealed && !self.o1_refused) else { return };
        let early = s.staged && rows == s.seal_at;
        if (early || rows == s.end || rows >= SEAL_MAX)
            && rows >= s.seal_at
            && let Err(e) = seal(c, self, w, m, o1, rows, early)
        {
            tracing::warn!("dory on CUDA: no far field ({e}), the full layers stay exact");
            self.o1_refused = true;
            self.qtrace.clear();
        }
    }

    /// The far fields as they stand: what a row changes in them (none: not sealed). `old`: a former copy's buffers.
    pub fn far_copy(&self, c: &Ctx, mut old: Vec<FarCopy>) -> Res<Vec<FarCopy>> {
        if !self.sealed {
            return Ok(Vec::new());
        }
        let st = c.st.lock().unwrap();
        let mut out = Vec::with_capacity(self.far.len());
        for &(ord, sl) in &self.far {
            let key = (self.id, ord * 16 + sl);
            let o = st.hyb.o1.get(&key).ok_or("a sealed slot without its far field")?;
            let from = [&o.nk, &o.nv, &o.mz, &o.th];
            let bufs = match old.iter().position(|f| f.key == key && f.bufs.iter().map(|b| b.bytes).eq(from.iter().map(|b| b.bytes))) {
                Some(i) => old.swap_remove(i).bufs,
                None => [Buf::new(o.nk.bytes)?, Buf::new(o.nv.bytes)?, Buf::new(o.mz.bytes)?, Buf::new(o.th.bytes)?],
            };
            for (d, s) in bufs.iter().zip(from) {
                unsafe { cu::memcpy_dtod_async(d.ptr, s.ptr, s.bytes, c.stream).map_err(derr)? };
            }
            out.push(FarCopy { key, epoch: o.epoch, bufs, next_pos: o.next_pos, at: [o.win_len, o.win_head, o.far_len] });
        }
        Ok(out)
    }

    /// The far fields as `copies` have them. False: these are not of the far fields there are now.
    pub fn far_back(&self, c: &Ctx, copies: &[FarCopy]) -> Res<bool> {
        if copies.len() != if self.sealed { self.far.len() } else { 0 } {
            return Ok(false);
        }
        let mut st = c.st.lock().unwrap();
        if copies.iter().any(|f| st.hyb.o1.get(&f.key).is_none_or(|o| o.epoch != f.epoch)) {
            return Ok(false);
        }
        for f in copies {
            let Some(o) = st.hyb.o1.get_mut(&f.key) else { continue };
            for (s, d) in f.bufs.iter().zip([&o.nk, &o.nv, &o.mz, &o.th]) {
                unsafe { cu::memcpy_dtod_async(d.ptr, s.ptr, s.bytes, c.stream).map_err(derr)? };
            }
            (o.next_pos, o.spec, [o.win_len, o.win_head, o.far_len]) = (f.next_pos, None, f.at);
        }
        Ok(true)
    }

    /// A new sequence: the far fields go, and exact slots come back on demand.
    pub fn reset(&mut self, c: &Ctx) {
        if self.sealed {
            let mut st = c.st.lock().unwrap();
            for &(ord, sl) in &self.far {
                if let Some(o) = st.hyb.o1.remove(&(self.id, ord * 16 + sl)) {
                    c.kv_bytes.fetch_sub(o.bytes, Ordering::Relaxed);
                }
            }
            drop(st);
            for row in self.slots.iter_mut() {
                for s in row.drain(..) {
                    c.kv_bytes.fetch_sub(s.bytes(), Ordering::Relaxed);
                }
            }
            self.far.clear();
            self.sealed = false;
        }
        self.arch = None;
        self.qtrace.clear();
        self.o1_refused = false;
    }

    /// The K/V bytes on the card (exact rows and far fields).
    pub fn bytes(&self, c: &Ctx) -> u64 {
        let exact: u64 = self.slots.iter().flatten().map(|s| s.bytes()).sum();
        let st = c.st.lock().unwrap();
        exact + self.far.iter().filter_map(|&(o, sl)| st.hyb.o1.get(&(self.id, o * 16 + sl)).map(|x| x.bytes)).sum::<u64>()
    }
}

/// How a prompt call goes to the far field ([`Kv::plan`]).
pub(super) struct Stages {
    o1: Option<crate::dory::DoryO1>,
    seal_at: usize,
    staged: bool,
    end: usize,
    rebuild_at: usize,
}

/// Rows of a prompt chunk one attention GEMM pass takes at most
/// (`CMF_DORY_ATT_ROWS`): the score and weight buffers grow with rows x keys,
/// and at the exact prefix's last chunk they set the card's peak. 128 rows
/// against the chunk's 512: 412 MiB less at the peak, the same first token
/// within 1.5 % from 4 000 to 32 000 tokens (RTX 2000 Ada).
fn att_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_DORY_ATT_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n >= 16).unwrap_or(128))
}

/// The queries of `b` rows from `pos` the archive keeps: one in QT_STRIDE by position.
fn kept_queries(pos: usize, b: usize) -> usize {
    let first = (QT_STRIDE - pos % QT_STRIDE) % QT_STRIDE;
    if first < b { (b - first).div_ceil(QT_STRIDE) } else { 0 }
}

/// A sealed chunk's rows of slot `i` into the archive's staging: `b` K and V
/// rows from row `n0` of the far field's mirror, and the kept queries of
/// `qg` (`[kv head][b][head of the group][hd]`).
#[allow(clippy::too_many_arguments)]
unsafe fn stage_rows(c: &Ctx, ar: &Archive, i: usize, kp: u64, vp: u64, n0: usize, b: usize, qg: u64, nh: usize, nk: usize, hd: usize, pos: usize) -> Res<()> {
    let kv_row = nk * hd;
    let base = ar.staging.ptr + (i * ar.per) as u64;
    let (bytes, at) = (b * kv_row * 2, (n0 * kv_row * 2) as u64);
    let kept = kept_queries(pos, b);
    unsafe {
        cu::memcpy_dtod_async(base, kp + at, bytes, c.stream).map_err(derr)?;
        cu::memcpy_dtod_async(base + (ar.big * kv_row * 2) as u64, vp + at, bytes, c.stream).map_err(derr)?;
        if kept > 0 {
            let first = (QT_STRIDE - pos % QT_STRIDE) % QT_STRIDE;
            let (nh_i, nk_i, hd_i, b_i, first_i, stride_i) = (nh as i32, nk as i32, hd as i32, b as i32, first as i32, QT_STRIDE as i32);
            let qd = base + (2 * ar.big * kv_row * 2) as u64;
            c.launch(c.f.q_rows_strided, (kept as u32, 1), 256, 0, kargs!(qg, qd, nh_i, nk_i, hd_i, b_i, first_i, stride_i))?;
        }
    }
    Ok(())
}

/// One slot's rows of a chunk off the card: K and V in f16, the kept queries.
type Staged = (Vec<u16>, Vec<u16>, Vec<f32>);

/// The staged rows of a chunk (the stream is done with it) into the archive's
/// stores, the slots on threads of their own.
fn archive_take(c: &Ctx, d: &mut Kv, cf: &DoryCfg, caps: &[(usize, usize, usize)], pos: usize, b: usize) -> Res<()> {
    let Some(ar) = d.arch.as_mut() else { return Ok(()) };
    let (kv_row, qs) = (cf.nk * cf.hd, cf.nh * cf.hd);
    if ar.rows != pos || caps.len() != ar.slots.len() || caps.iter().any(|&(_, n, _)| n != b) {
        return Err(format!("the archive holds {} rows, a chunk of {b} at {pos} staged {} of {} slots", ar.rows, caps.len(), ar.slots.len()));
    }
    let mut got: Vec<Staged> = Vec::with_capacity(caps.len());
    for &(i, n, kept) in caps {
        let base = ar.staging.ptr + (i * ar.per) as u64;
        let (mut k, mut v, mut q) = (vec![0u16; n * kv_row], vec![0u16; n * kv_row], vec![0f32; kept * qs]);
        unsafe {
            cu::memcpy_dtoh_async(k.as_mut_slice(), base, c.stream).map_err(derr)?;
            cu::memcpy_dtoh_async(v.as_mut_slice(), base + (ar.big * kv_row * 2) as u64, c.stream).map_err(derr)?;
            if kept > 0 {
                cu::memcpy_dtoh_async(q.as_mut_slice(), base + (2 * ar.big * kv_row * 2) as u64, c.stream).map_err(derr)?;
            }
        }
        got.push((k, v, q));
    }
    c.sync()?;
    let mut order: Vec<usize> = caps.iter().map(|x| x.0).collect();
    let mut slots: Vec<Option<&mut ArchSlot>> = ar.slots.iter_mut().map(Some).collect();
    let jobs: Vec<(&mut ArchSlot, Staged)> = order.drain(..).zip(got).map(|(i, g)| (slots[i].take().expect("a slot staged twice"), g)).collect();
    let errs: Vec<String> = std::thread::scope(|sc| {
        let hs: Vec<_> = jobs
            .into_iter()
            .map(|(s, (k, v, q))| {
                sc.spawn(move || -> Result<(), String> {
                    let wide = |h: &[u16]| -> Vec<f32> { h.iter().map(|&x| cortiq_core::quant::f16_to_f32(x)).collect() };
                    s.k.push(&wide(&k))?;
                    s.v.push(&wide(&v))?;
                    s.q.push(&q)
                })
            })
            .collect();
        hs.into_iter().filter_map(|h| h.join().unwrap_or_else(|_| Err("an archive thread panicked".into())).err()).collect()
    });
    if let Some(e) = errs.into_iter().next() {
        return Err(e);
    }
    ar.rows = pos + b;
    Ok(())
}

/// The rows did not fit where they were going: the far field stays as first
/// sealed, and no row stays exact past it.
fn give_up_rows(d: &mut Kv, why: &str) {
    tracing::warn!("dory on CUDA: {why}: the prompt's rows are dropped, and none stays exact past the seal");
    d.arch = None;
}

/// The full slots of the card's layers: (ordinal, slot).
fn full_slots(d: &Kv) -> Vec<(usize, usize)> {
    d.full.iter().flat_map(|&o| (0..d.slots[o].len()).map(move |sl| (o, sl))).collect()
}

/// The full layers go over to the far field (`early`: after a long prompt's
/// prefix, the rest still to come): the slots' rows come to the host, the
/// rows the far field would lose are chosen and kept exact at a prompt's end
/// (`pick_exact_rows`), the far fields go up (`far_up`) and the exact rows are
/// freed. After a prefix whose file chooses exact rows the rows go on to an
/// archive, for the far field to be built again over all of them (`rebuild`).
fn seal(c: &Ctx, d: &mut Kv, w: &mut AttWork, m: &FarCtx, o1: crate::dory::DoryO1, rows: usize, early: bool) -> Res<()> {
    let cf = m.cfg;
    let (nh, nk, hd) = (cf.nh, cf.nk, cf.hd);
    if cf.full_window.is_some() {
        return Err("full layers cut to a window".into());
    }
    let t0 = std::time::Instant::now();
    let kv_row = nk * hd;
    let pull = |b: &Buf, n: usize| -> Res<Vec<f32>> {
        let mut h = vec![0u16; n];
        unsafe { cu::memcpy_dtoh_async(&mut h, b.ptr, c.stream).map_err(derr)? };
        c.sync()?;
        let mut out = vec![0f32; n];
        let per = n.div_ceil(16).max(1 << 16);
        std::thread::scope(|sc| {
            for (o, i) in out.chunks_mut(per).zip(h.chunks(per)) {
                sc.spawn(move || {
                    for (a, b) in o.iter_mut().zip(i) {
                        *a = cortiq_core::quant::f16_to_f32(*b);
                    }
                });
            }
        });
        Ok(out)
    };
    // every full slot's rows and queries on the host
    let mut slots: Vec<SlotRows> = Vec::new();
    for (ord, sl) in full_slots(d) {
        let s = &d.slots[ord][sl];
        if s.cap < rows {
            return Err(format!("a full slot of {} rows sealed at {rows}", s.cap));
        }
        let (ks, vs) = (pull(&s.k, rows * kv_row)?, pull(&s.v, rows * kv_row)?);
        let (tr, have) = d.qtrace.get(&(ord, sl)).ok_or("a full slot without its queries")?;
        let nq = rows.div_ceil(QT_STRIDE) * nh * hd;
        if *have < nq {
            return Err("a full slot's queries short of its rows".into());
        }
        let mut qs = vec![0f32; nq];
        unsafe { cu::memcpy_dtoh_async(&mut qs, tr.ptr, c.stream).map_err(derr)? };
        c.sync()?;
        slots.push((ord, sl, ks, vs, qs));
    }
    let t_pull = t0.elapsed().as_secs_f64();
    let keep: Vec<usize> = match (m.exact, early) {
        (Some(x), false) => {
            let views: Vec<crate::dory::FlatRows> = slots.iter().filter(|s| s.1 == 0).map(|s| crate::dory::FlatRows { k: &s.2, v: &s.3, nk, hd }).collect();
            let layers: Vec<&dyn crate::dory::LayerRows> = views.iter().map(|v| v as &dyn crate::dory::LayerRows).collect();
            crate::dory::pick_exact_rows(x, &layers, rows, nk, hd, o1.m, o1.sink, rows.saturating_sub(o1.w))
        }
        _ => Vec::new(),
    };
    let t_pick = t0.elapsed().as_secs_f64() - t_pull;
    let order = crate::dory::seal_order(rows, o1.sink, &keep);
    let epoch = d.seal_epoch + 1;
    // the rows are on the host now: they leave the card before the far fields
    // come up (the two never sit there together), with the prompt's score
    // buffers, which a sealed chunk needs far less of
    c.sync()?;
    let far: Vec<(usize, usize)> = slots.iter().map(|s| (s.0, s.1)).collect();
    for &(ord, sl) in &far {
        let s = &mut d.slots[ord][sl];
        let n = Slot::new(0, 0, kv_row)?;
        c.kv_bytes.fetch_add(n.bytes(), Ordering::Relaxed);
        c.kv_bytes.fetch_sub(s.bytes(), Ordering::Relaxed);
        *s = n;
    }
    d.qtrace.clear();
    if let Some(bg) = w.big.as_mut() {
        bg.bs = Buf::new(64)?;
        bg.bp = Buf::new(64)?;
        bg.bcap = 0;
    }
    {
        let refs: Vec<RowsRef> = slots.iter().map(|(o, sl, k, v, q)| (*o, *sl, &k[..], &v[..], &q[..])).collect();
        if let Err(e) = far_up(c, d, m, o1, &refs, rows, &order, keep.len(), epoch) {
            far_drop(c, d);
            // the layers stay exact: their rows go back
            restore_slots(c, d, &slots, rows, kv_row)?;
            return Err(e);
        }
    }
    let t_far = t0.elapsed().as_secs_f64();
    d.far = far;
    d.sealed = true;
    d.seal_epoch = epoch;
    if early && m.exact.is_some() {
        // the prefix's rows open the archive the prompt's rows go on to
        let dir = m.spill;
        let qs_w = nh * hd;
        let per = (2 * d.big * kv_row * 2 + (d.big / QT_STRIDE + 1) * qs_w * 4).next_multiple_of(256);
        let opened = (|| -> Result<Archive, String> {
            let mut out = Vec::with_capacity(slots.len());
            for (ord, sl, ks, vs, qs) in slots {
                let name = |kind: &str| format!("dory-cuda{}-{ord}-{sl}-{kind}", d.id);
                let put = |kind: &str, rows: Vec<f32>| -> Result<crate::pipeline::ArchStore, String> {
                    if dir.is_none() {
                        return Ok(crate::pipeline::ArchStore::Ram(rows));
                    }
                    let mut s = crate::pipeline::ArchStore::new(dir, name(kind))?;
                    s.push(&rows)?;
                    Ok(s)
                };
                out.push(ArchSlot { ord, sl, k: put("k", ks)?, v: put("v", vs)?, q: put("q", qs)? });
            }
            let staging = Buf::new(out.len().max(1) * per).map_err(|e| e.to_string())?;
            Ok(Archive { big: d.big, slots: out, rows, staging, per })
        })();
        match opened {
            Ok(a) => d.arch = Some(a),
            Err(e) => give_up_rows(d, &e),
        }
    }
    hyb_mem(c, &format!("dory's seal of {rows} rows"));
    tracing::info!(
        "dory on CUDA: far field over {rows} rows{}, {} kept exact (rows read {t_pull:.2} s, chosen {t_pick:.2} s, far fields by {t_far:.2} s), {:.2} s in all",
        if d.arch.is_some() { ", the rest to come past it" } else { "" },
        keep.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// A failed seal's rows back on the card, as they were before it.
fn restore_slots(c: &Ctx, d: &mut Kv, slots: &[SlotRows], rows: usize, kv_row: usize) -> Res<()> {
    let h16 = cortiq_core::quant::f32_to_f16;
    for (ord, sl, ks, vs, qs) in slots {
        let n = Slot::new(rows.max(4096), 0, kv_row)?;
        let (kh, vh): (Vec<u16>, Vec<u16>) = (ks.iter().map(|&x| h16(x)).collect(), vs.iter().map(|&x| h16(x)).collect());
        unsafe {
            cu::memcpy_htod_async(n.k.ptr, &kh, c.stream).map_err(derr)?;
            cu::memcpy_htod_async(n.v.ptr, &vh, c.stream).map_err(derr)?;
        }
        let q = Buf::from_slice(qs)?;
        c.sync()?;
        c.kv_bytes.fetch_add(n.bytes(), Ordering::Relaxed);
        let s = &mut d.slots[*ord][*sl];
        c.kv_bytes.fetch_sub(s.bytes(), Ordering::Relaxed);
        *s = n;
        d.qtrace.insert((*ord, *sl), (q, qs.len()));
    }
    Ok(())
}

/// The far field built again over every row of the archive, the rows it
/// would lose chosen and kept exact (they leave it), before a prompt's last
/// rows. On a failure the far field stays as first sealed, with no exact rows.
fn rebuild(c: &Ctx, d: &mut Kv, m: &FarCtx, o1: crate::dory::DoryO1, rows: usize) {
    let Some(a) = d.arch.take() else { return };
    if let Err(e) = rebuild_(c, d, m, o1, rows, a) {
        tracing::warn!("dory on CUDA: no far field over the whole prompt ({e}); it stays as sealed after the prefix, with no exact rows");
    }
}

fn rebuild_(c: &Ctx, d: &mut Kv, m: &FarCtx, o1: crate::dory::DoryO1, rows: usize, a: Archive) -> Res<()> {
    let cf = m.cfg;
    let (nh, nk, hd) = (cf.nh, cf.nk, cf.hd);
    let t0 = std::time::Instant::now();
    if a.rows != rows {
        return Err(format!("the archive holds {} rows of {rows}", a.rows));
    }
    drop(a.staging);
    let mut frozen = Vec::with_capacity(a.slots.len());
    for s in a.slots {
        frozen.push((s.ord, s.sl, s.k.freeze()?, s.v.freeze()?, s.q.freeze()?));
    }
    let kv_row = nk * hd;
    for f in &frozen {
        if f.2.as_slice().len() != rows * kv_row || f.3.as_slice().len() != rows * kv_row || f.4.as_slice().len() != rows.div_ceil(QT_STRIDE) * nh * hd {
            return Err(format!("the archive of layer {}: {} {} {} values for {rows} rows", f.0, f.2.as_slice().len(), f.3.as_slice().len(), f.4.as_slice().len()));
        }
    }
    // the chosen rows leave the far field: a copy of a fact there drowns the exact one
    let keep = match m.exact {
        Some(x) => {
            let views: Vec<crate::dory::FlatRows> = frozen.iter().filter(|e| e.1 == 0).map(|e| crate::dory::FlatRows { k: e.2.as_slice(), v: e.3.as_slice(), nk, hd }).collect();
            let layers: Vec<&dyn crate::dory::LayerRows> = views.iter().map(|v| v as &dyn crate::dory::LayerRows).collect();
            crate::dory::pick_exact_rows(x, &layers, rows, nk, hd, o1.m, o1.sink, rows.saturating_sub(o1.w))
        }
        None => Vec::new(),
    };
    let t_pick = t0.elapsed().as_secs_f64();
    let order = crate::dory::seal_order(rows, o1.sink, &keep);
    let epoch = d.seal_epoch + 1;
    let refs: Vec<RowsRef> = frozen.iter().map(|(o, sl, k, v, q)| (*o, *sl, k.as_slice(), v.as_slice(), q.as_slice())).collect();
    far_up(c, d, m, o1, &refs, rows, &order, keep.len(), epoch)?;
    d.seal_epoch = epoch;
    hyb_mem(c, &format!("dory's far field rebuilt over {rows} rows"));
    tracing::info!("dory on CUDA: far field rebuilt over {rows} rows, {} kept exact, chosen in {t_pick:.2} s, {:.2} s in all", keep.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

/// A full slot's rows for its far field: ordinal, slot, keys, values, queries.
type RowsRef<'a> = (usize, usize, &'a [f32], &'a [f32], &'a [f32]);

/// The far fields of full slots over `rows` rows taken in `order` (`kept`
/// rows after the sinks stay exact), up on the card under `epoch`. A slot's
/// rows are `[row][kv head][hd]`, its queries one row in QT_STRIDE. The
/// landmarks and skeletons come from the rows by index on the host (the
/// slots side by side, `seal_gathered_rows`), the far sums from the card
/// (`far_sums`, `CMF_O1_FAR_GPU=0`: the host's replay); a slot the gathered
/// seal does not take seals over ordered copies (`far_states`).
#[allow(clippy::too_many_arguments)]
fn far_up(c: &Ctx, d: &Kv, m: &FarCtx, o1: crate::dory::DoryO1, slots: &[RowsRef], rows: usize, order: &[u32], kept: usize, epoch: u64) -> Res<()> {
    let cf = m.cfg;
    let (nh, nk, hd) = (cf.nh, cf.nk, cf.hd);
    let hpk = nh / nk;
    let kv_row = nk * hd;
    let t0 = std::time::Instant::now();
    type Gathered = (Vec<crate::nystrom::NystromState>, Option<std::ops::Range<usize>>);
    let states: Vec<Gathered> = std::thread::scope(|sc| {
        let hs: Vec<_> = slots
            .iter()
            .map(|&(_, _, ks, vs, qs)| {
                sc.spawn(move || -> Gathered {
                    let mut groups = Vec::with_capacity(nk);
                    let mut range: Option<std::ops::Range<usize>> = None;
                    for g in 0..nk {
                        let mut st = crate::nystrom::NystromState::new_group(o1.m, o1.w, o1.sink + kept, hpk);
                        let r = st.seal_gathered_rows(&ks[g * hd..], kv_row, &vs[g * hd..], kv_row, qs, QT_STRIDE, nh, g * hpk, order, rows, hd, hd);
                        match (r, &range) {
                            (Some(r), None) if g == 0 => range = Some(r),
                            (Some(r), Some(r0)) if r == *r0 => {}
                            _ => return (crate::dory::far_states(cf, o1, ks, vs, qs, QT_STRIDE, rows, order, kept), None),
                        }
                        groups.push(st);
                    }
                    (groups, range)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("a far state's thread")).collect()
    });
    let t_host = t0.elapsed().as_secs_f64();
    let card = crate::gpu::o1_far_sums_on();
    for (&(ord, sl, ks, vs, _), (mut groups, range)) in slots.iter().zip(states) {
        if let Some(range) = range {
            let (m_eff, _, scale) = groups[0].far_geometry();
            let mut done = false;
            if card && groups.iter().all(|g| g.far_geometry().0 == m_eff) {
                let mut qt = Vec::with_capacity(nh * m_eff * hd);
                for g in &groups {
                    for h in 0..hpk {
                        qt.extend_from_slice(g.far_q_tilde(h));
                    }
                }
                let kg: Vec<&[f32]> = (0..nk).map(|g| &ks[g * hd..]).collect();
                let vg: Vec<&[f32]> = (0..nk).map(|g| &vs[g * hd..]).collect();
                match far_sums(c, nk, hpk, hd, m_eff, scale, &qt, &order[range.clone()], &kg, &vg, kv_row, None) {
                    Ok((mz, th)) => {
                        for (gi, g) in groups.iter_mut().enumerate() {
                            for h in 0..hpk {
                                let hh = gi * hpk + h;
                                let z = &mz[hh * 2 * m_eff..(hh + 1) * 2 * m_eff];
                                g.set_far_sums(h, &z[..m_eff], &z[m_eff..], &th[hh * m_eff * hd..(hh + 1) * m_eff * hd], range.len());
                            }
                        }
                        done = true;
                    }
                    Err(e) => tracing::warn!("dory on CUDA: far sums on the host ({e})"),
                }
            }
            if !done {
                let idx = &order[range];
                std::thread::scope(|sc| {
                    for (gi, g) in groups.iter_mut().enumerate() {
                        let (k, v) = (&ks[gi * hd..], &vs[gi * hd..]);
                        sc.spawn(move || g.replay_far_idx_rows(k, kv_row, v, kv_row, idx));
                    }
                });
            }
        }
        let views: Vec<_> = groups.iter().map(|n| n.device_view()).collect();
        let mut st = c.st.lock().unwrap();
        o1_ensure(c, &mut st, (d.id, ord * 16 + sl), &views, epoch, hpk, nk, hd)?;
    }
    if std::env::var_os("CMF_PREFILL_PROF").is_some() {
        eprintln!("dory seal: {} slots over {rows} rows, landmarks {t_host:.2} s, far sums and uploads {:.2} s ({})", slots.len(), t0.elapsed().as_secs_f64() - t_host, if card { "card" } else { "host" });
    }
    Ok(())
}

/// A seal that failed half way: the far fields it put up go.
fn far_drop(c: &Ctx, d: &Kv) {
    let mut st = c.st.lock().unwrap();
    for (ord, sl) in full_slots(d) {
        if let Some(o) = st.hyb.o1.remove(&(d.id, ord * 16 + sl)) {
            c.kv_bytes.fetch_sub(o.bytes, Ordering::Relaxed);
        }
    }
}

/// `CMF_CUDA_MEM=1`: what the card holds.
fn hyb_mem(c: &Ctx, what: &str) {
    let st = c.st.lock().unwrap();
    mem_report(c, &st, what);
}
