//! Several conversations on one placed model (`CMF_QWEN_TALKS`, set by `serve --slots`).
//!
//! The weights, the arena and the scratch are the card's; a conversation has its recurrent states, its attention caches and
//! the MTP head's. The layers hold one conversation's at a time, the others' lie in `Talks` and are traded in by pointer
//! (`Seg::select`), so a prompt, a round or a settle of one conversation runs as it does alone. Conversations that are
//! answered at the same time decode in one window (`Seg::run_joint`): every matvec, the routes, the experts and the head
//! read all rows at once, and only the scan, the caches and the histories run a conversation at a time, on its own rows.
//! Each then keeps the rows that stand (`Seg::settle_part`).

use super::*;

/// The most conversations of a card: a row each in a window.
pub(crate) const MOST: usize = SMALL_ROWS;

/// `CMF_QWEN_TALKS`: the conversations a card holds at once.
pub(crate) fn talks_asked() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_TALKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1).clamp(1, MOST))
}

/// What a mixer keeps of a conversation.
enum MixP {
    Gdn { ring: Buf, s: Buf, ring2: Buf, s2: Buf },
    Qsa { keys: Buf, vals: Buf, ikraw: Buf, bkey: Buf, cap: usize },
}

/// What a layer keeps of a conversation: its mixer's state, and the two histories of its n-gram input.
struct LayerP {
    mix: MixP,
    hist: Option<(Buf, Buf)>,
}

impl LayerP {
    fn trade(&mut self, l: &mut LayerW) {
        self.mix.trade(&mut l.mix);
        if let (Some((a, b)), Some(w)) = (&mut self.hist, &mut l.ple) {
            std::mem::swap(&mut w.hist, a);
            std::mem::swap(&mut w.hist2, b);
        }
    }
}

/// What the MTP head keeps of one (`MtpW`).
struct HeadP {
    mix: Option<MixP>,
    r_last: Buf,
    r_pos: Option<usize>,
    filled: usize,
}

struct Talk {
    layers: Vec<LayerP>,
    head: Option<HeadP>,
    flash: Option<dflash::Rings>,
    pos: usize,
}

/// A conversation's rows of the last joint window, not settled yet.
#[derive(Clone, Copy, Debug)]
struct Open {
    talk: usize,
    row0: usize,
    n: usize,
    pos0: usize,
    /// Its rows are in the block drafter's rings already (`Core::flash_keep_joint`).
    kept: bool,
}

/// What a conversation asks of a common pass of the block drafter (`Dev::flash_joint`): up to `kmax` drafts after `anchor`,
/// the token at `pos`, whose embedding row is `emb`; `recent` and `draw` as in `Dev::flash_draft`.
pub(crate) struct Want<'a> {
    pub talk: usize,
    pub anchor: u32,
    pub pos: usize,
    pub kmax: usize,
    pub recent: &'a [u32],
    pub draw: Option<&'a DraftDraw>,
    pub emb: Vec<f32>,
}

/// The conversations of a card's run of layers.
pub(super) struct Talks {
    /// Every conversation's state but the one the layers hold: the entry of `cur` is empty.
    all: Vec<Talk>,
    cur: usize,
    open: Vec<Open>,
    /// Rows of the last joint window while one of its parts is open.
    rows: usize,
    /// The final hyper state and the embedding rows of that window, for the MTP head's fill: it writes over both.
    keep: Option<(Buf, Buf)>,
    /// Its rows of the taps the block drafter reads.
    taps: Option<Buf>,
    /// The first row of the part that is being settled.
    row0: Option<usize>,
    /// The addresses a settle of a part moves in three launches (`settle_table`), a stretch a conversation.
    table: Option<Buf>,
    /// Common windows recorded as CUDA graphs, the last used at the end, by what they read and write; the marks of windows
    /// seen without one: a window is recorded when it comes a second time.
    graphs: Vec<(Vec<u64>, Vec<Graph>)>,
    seen: VecDeque<u64>,
    /// The windows of so many rows whose experts' halves all ran without the host the last time.
    lean: [bool; SMALL_ROWS + 1],
    /// The last common window ran as a graph that had been recorded.
    replayed: bool,
    /// Milliseconds of its launch: the inputs, the n-gram rows, the graph.
    spent: [f64; 3],
}

/// Common windows kept as graphs: the states of four conversations trade places one by one, so the same rows come in up to
/// sixteen arrangements. `CMF_QWEN_TALKS_GRAPH=0`: none.
const JOINT_GRAPHS: usize = 24;

fn joint_graphs_most() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_TALKS_GRAPHS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(JOINT_GRAPHS).max(1))
}

/// The layers a window's graph is cut before. A graph starts only when the whole of it has been handed over, some
/// 9 us a layer, the card idle: with all 40 in one graph it waited 330 us a window (an A100, four conversations). The first
/// layer goes alone, the next five while it runs, the rest while those do.
pub(super) const GRAPH_CUTS: [usize; 2] = [1, 6];

/// Set while a common window must not be recorded or replayed (the check of the graphs, `CMF_QWEN_TALKS_CHECK=3`).
pub(crate) static NO_GRAPH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn joint_graphs() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| graph_on() && !std::env::var("CMF_QWEN_TALKS_GRAPH").is_ok_and(|v| v.trim() == "0"))
}

/// Words of `Talks::table` a layer takes at most: three of its ring and four of its state, three of its n-gram history.
const TABLE_WORDS: usize = 10;

impl Talks {
    pub(super) fn cur(&self) -> usize {
        self.cur
    }

    /// Conversation `t`'s state of layer `li` into the layer, and back out again: one call before its rows and one after.
    pub(super) fn trade_layer(&mut self, t: usize, li: usize, lw: &mut LayerW) {
        if t != self.cur {
            self.all[t].layers[li].trade(lw);
        }
    }

    /// Where the conversation in hand writes its settle's addresses, `layers` of them at most.
    pub(super) fn settle_table(&self, layers: usize) -> Option<u64> {
        self.table.as_ref().map(|t| t.ptr + (self.cur * layers * TABLE_WORDS * 8) as u64)
    }

    /// The place of the graph of a window that reads and writes `sig`, moved to the end. `None` and `true`: record it.
    fn graph_of(&mut self, sig: &[u64]) -> (Option<usize>, bool) {
        if let Some(i) = self.graphs.iter().position(|(s, _)| s == sig) {
            let g = self.graphs.remove(i);
            self.graphs.push(g);
            return (Some(self.graphs.len() - 1), false);
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        sig.hash(&mut h);
        let mark = h.finish();
        if let Some(i) = self.seen.iter().position(|&m| m == mark) {
            self.seen.remove(i);
            return (None, true);
        }
        if self.seen.len() >= 4 * joint_graphs_most() {
            self.seen.pop_front();
        }
        self.seen.push_back(mark);
        (None, false)
    }
}

fn none() -> Buf {
    Buf { ptr: 0, bytes: 0, owned: false, slab: None }
}

impl MixP {
    fn hollow(mix: &Mix) -> Self {
        match mix {
            Mix::Gdn(_) => MixP::Gdn { ring: none(), s: none(), ring2: none(), s2: none() },
            Mix::Qsa(_) => MixP::Qsa { keys: none(), vals: none(), ikraw: none(), bkey: none(), cap: 0 },
        }
    }

    fn trade(&mut self, mix: &mut Mix) {
        use std::mem::swap;
        match (mix, self) {
            (Mix::Gdn(g), MixP::Gdn { ring, s, ring2, s2 }) => {
                swap(&mut g.ring, ring);
                swap(&mut g.s, s);
                swap(&mut g.ring2, ring2);
                swap(&mut g.s2, s2);
            }
            (Mix::Qsa(a), MixP::Qsa { keys, vals, ikraw, bkey, cap }) => {
                swap(&mut a.keys, keys);
                swap(&mut a.vals, vals);
                swap(&mut a.ikraw, ikraw);
                swap(&mut a.bkey, bkey);
                swap(&mut a.cap, cap);
            }
            _ => unreachable!("a conversation's state of another mixer"),
        }
    }
}

impl Talk {
    /// The place of the conversation whose state the layers hold.
    fn hollow(lws: &[LayerW], mtp: Option<&MtpW>, flash: Option<&dflash::Flash>) -> Self {
        Self {
            layers: lws.iter().map(|l| LayerP { mix: MixP::hollow(&l.mix), hist: l.ple.as_ref().map(|_| (none(), none())) }).collect(),
            head: mtp.map(|m| HeadP { mix: Some(MixP::hollow(&m.lw.mix)), r_last: none(), r_pos: None, filled: 0 }),
            flash: flash.map(|f| f.hollow()),
            pos: 0,
        }
    }

    fn trade(&mut self, lws: &mut [LayerW], mtp: Option<&mut MtpW>, flash: Option<&mut dflash::Flash>, pos: &mut usize) {
        use std::mem::swap;
        for (p, l) in self.layers.iter_mut().zip(lws) {
            p.trade(l);
        }
        if let (Some(h), Some(m)) = (&mut self.head, mtp) {
            if let Some(mix) = &mut h.mix {
                mix.trade(&mut m.lw.mix);
            }
            swap(&mut m.r_last, &mut h.r_last);
            swap(&mut m.r_pos, &mut h.r_pos);
            swap(&mut m.filled, &mut h.filled);
        }
        if let (Some(r), Some(f)) = (&mut self.flash, flash) {
            f.trade(r);
        }
        swap(pos, &mut self.pos);
    }
}

impl Build {
    /// An empty mixer state, of the sizes the layer's own has.
    fn talk_mix(&mut self, mix: &Mix, d: &Dims) -> Res<MixP> {
        Ok(match mix {
            Mix::Gdn(_) => {
                let (ring, s) = ((d.kk - 1).max(1) * d.c_dim, d.nv * d.dk * d.dv);
                MixP::Gdn { ring: self.zeroed(ring)?, s: self.zeroed(s)?, ring2: self.zeroed(ring)?, s2: self.zeroed(s)? }
            }
            Mix::Qsa(_) => {
                let (kv, cap) = (d.kvh * d.hd, qsa_init_cap());
                MixP::Qsa {
                    keys: self.zeroed_direct(cap * kv)?,
                    vals: self.zeroed_direct(cap * kv)?,
                    ikraw: self.zeroed_direct(cap * d.idim)?,
                    bkey: self.zeroed_direct(ix_blocks(cap, d.cr) * d.idim)?,
                    cap,
                }
            }
        })
    }

    /// The states of `n` conversations: the layers hold the first one's, the others get their own.
    pub(super) fn talks(&mut self, lws: &[LayerW], mtp: Option<&MtpW>, flash: Option<&dflash::Flash>, d: &Dims, n: usize) -> Res<Talks> {
        let mut all = vec![Talk::hollow(lws, mtp, flash)];
        for _ in 1..n {
            let mut layers = Vec::with_capacity(lws.len());
            for l in lws {
                let hist = match &l.ple {
                    Some(_) => {
                        let v = ((d.ple_k - 1) * d.ple_dil).max(1) * d.w;
                        Some((self.zeroed(v)?, self.zeroed(v)?))
                    }
                    None => None,
                };
                layers.push(LayerP { mix: self.talk_mix(&l.mix, d)?, hist });
            }
            let head = match mtp {
                Some(m) => Some(HeadP { mix: Some(self.talk_mix(&m.lw.mix, d)?), r_last: self.zeroed(d.w)?, r_pos: None, filled: 0 }),
                None => None,
            };
            let flash = flash.map(|f| self.rings(f)).transpose()?;
            all.push(Talk { layers, head, flash, pos: 0 });
        }
        let keep = if n > 1 && mtp.is_some() { Some((self.buf(SMALL_ROWS * d.w * 4)?, self.buf(SMALL_ROWS * d.h * 4)?)) } else { None };
        let taps = flash.filter(|_| n > 1).map(|f| self.buf(SMALL_ROWS * f.taps().1)).transpose()?;
        let table = if n > 1 { Some(self.buf(n * lws.len() * TABLE_WORDS * 8)?) } else { None };
        Ok(Talks { all, cur: 0, open: Vec::new(), rows: 0, keep, taps, row0: None, table, graphs: Vec::new(), seen: VecDeque::new(), lean: [false; SMALL_ROWS + 1], replayed: false, spent: [0.0; 3] })
    }
}

impl Talks {
    pub(super) fn count(&self) -> usize {
        self.all.len()
    }

    /// The part that is being settled starts at this row of the window; None: a window of one conversation.
    pub(super) fn part_row(&self) -> Option<usize> {
        self.row0
    }

    /// Rows of the joint window whose logits the scratch holds.
    pub(super) fn window(&self) -> Option<usize> {
        (!self.open.is_empty()).then_some(self.rows)
    }

    pub(super) fn pos_of(&self, t: usize, live: usize) -> usize {
        if t == self.cur { live } else { self.all[t].pos }
    }

    fn gdn_at(&self, li: usize, g: &GdnW, o: &Open) -> Res<GdnAt> {
        let (row0, n) = (o.row0, o.n);
        if o.talk == self.cur {
            return Ok(GdnAt { row0, n, ring: g.ring.ptr, s: g.s.ptr, ring2: g.ring2.ptr, s2: g.s2.ptr });
        }
        match &self.all[o.talk].layers[li].mix {
            MixP::Gdn { ring, s, ring2, s2 } => Ok(GdnAt { row0, n, ring: ring.ptr, s: s.ptr, ring2: ring2.ptr, s2: s2.ptr }),
            MixP::Qsa { .. } => Err("qwen4 cuda: a conversation's state of another mixer".into()),
        }
    }

    fn qsa_at(&self, li: usize, a: &QsaW, o: &Open, at: u64, long: Option<usize>) -> Res<QsaAt> {
        let (row0, n) = (o.row0, o.n);
        let (keys, vals, ikraw, bkey, cap) = if o.talk == self.cur {
            (&a.keys, &a.vals, &a.ikraw, &a.bkey, a.cap)
        } else {
            match &self.all[o.talk].layers[li].mix {
                MixP::Qsa { keys, vals, ikraw, bkey, cap } => (keys, vals, ikraw, bkey, *cap),
                MixP::Gdn { .. } => return Err("qwen4 cuda: a conversation's state of another mixer".into()),
            }
        };
        if o.pos0 + n > cap {
            return Err(format!("qwen4 cuda: a window to position {} past a cache of {cap}", o.pos0 + n));
        }
        Ok(QsaAt { row0, n, at, long, keys: keys.ptr, vals: vals.ptr, ikraw: ikraw.ptr, bkey: bkey.ptr })
    }

    fn ple_at(&self, li: usize, p: &PleW, o: &Open) -> Res<PleAt> {
        let (hist, hist2) = if o.talk == self.cur {
            (p.hist.ptr, p.hist2.ptr)
        } else {
            self.all[o.talk].layers[li].hist.as_ref().map(|h| (h.0.ptr, h.1.ptr)).ok_or("qwen4 cuda: a conversation without its n-gram history")?
        };
        Ok(PleAt { row0: o.row0, n: o.n, hist, hist2 })
    }
}

/// One conversation's rows of a joint window: `n` from position `pos0` on, and what its draws ask of them. `whole`: it draws
/// from whole rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rows<'a> {
    pub talk: usize,
    pub pos0: usize,
    pub n: usize,
    pub ask: Option<TopAsk>,
    /// The penalties its draws put on the rows, where `ask` names a cut.
    pub pen: Option<&'a Penalty>,
    pub whole: bool,
}

impl Seg {
    /// The layers take up conversation `t`.
    pub(super) fn select(&mut self, t: usize) {
        let Self { layers, mtp, pos, pending, talks, flash, .. } = self;
        if t == talks.cur {
            return;
        }
        if pending.take().is_some() {
            // a window nobody settled: the state is as it was before it
            void(layers);
        }
        // the empty entry goes where the state that comes in was
        talks.all[t].trade(layers, mtp.as_mut(), flash.as_mut(), pos);
        talks.all.swap(t, talks.cur);
        talks.cur = t;
    }

    /// Whether this run's layers have the kernels a joint window needs.
    pub(super) fn joins(&self) -> bool {
        let (k, d) = (&self.k, &self.k.d);
        self.talks.count() > 1
            && k.small(SMALL_ROWS)
            && k.tape >= SMALL_ROWS
            && !k.range
            && qsa_graph_on()
            && d.groups <= 8
            && d.hd <= 256
            && d.hd.is_multiple_of(32)
            && (d.kvh * d.hd).is_multiple_of(4)
            && self.lp.is_none()
            && self.lat.is_none()
            && self.teacher.is_none()
            && self.layers.iter().all(|l| {
                l.lat.is_none()
                    && l.alt.is_empty()
                    && match &l.mix {
                        Mix::Gdn(g) => g.qkv.mv().is_some() && g.z.mv().is_some() && g.out.mv().is_some(),
                        Mix::Qsa(a) => [&a.q, &a.k, &a.v, &a.iqk, &a.o].iter().all(|m| m.mv().is_some()),
                    }
            })
    }

    /// Whether the attention of `n` rows that end at `end` runs in a joint window.
    pub(super) fn reaches(&self, end: usize, n: usize) -> bool {
        let d = &self.k.d;
        end < (d.keep + 1) * d.cr || self.k.qsa_long(end, n).is_some()
    }

    /// Room in the caches of conversation `t` for the positions below `end`; an elastic arena gives up slots for it.
    pub(super) fn room(&mut self, t: usize, end: usize) -> Res<()> {
        let caps = |mix: Option<&MixP>| matches!(mix, Some(MixP::Qsa { cap, .. }) if *cap < end);
        let live = |mix: &Mix| matches!(mix, Mix::Qsa(a) if a.cap < end);
        let short = if t == self.talks.cur {
            self.layers.iter().any(|l| live(&l.mix))
        } else {
            self.talks.all[t].layers.iter().any(|l| caps(Some(&l.mix)))
        };
        if !short {
            return Ok(());
        }
        self.select(t);
        let Self { k, layers, mtp, arena, held, pos, .. } = self;
        let c = k.c;
        let _st = c.st.lock().unwrap();
        c.current()?;
        elastic_room(k, layers, mtp.as_ref(), arena, held, end + 16, end)?;
        let mut grown = 0u64;
        for lw in layers.iter_mut().chain(mtp.as_mut().map(|m| &mut m.lw)) {
            if let Mix::Qsa(a) = &mut lw.mix {
                grown += k.qsa_room(a, *pos, end.saturating_sub(*pos))?;
            }
        }
        *held += grown;
        c.resident.fetch_add(grown, Ordering::Relaxed);
        Ok(())
    }

    /// One window of several conversations' rows, each at its own position: `parts` in the order of the rows of `input`,
    /// eight rows together at most. Every state is left as it was until `settle_part` keeps the rows that stand; until all
    /// parts are settled nothing else may run on the card. `ple(layer)`: the n-gram rows of all rows in order. With `ids`
    /// (the card of the head) every row's most likely token comes back, and what `Rows::ask` and `Rows::whole` name.
    pub(super) fn run_joint(&mut self, layers: &[Layer], input: In, ple: &dyn Fn(usize) -> Vec<Vec<f32>>, parts: &[Rows], ids: Option<&mut Vec<u32>>) -> Res<()> {
        if self.pending.take().is_some() {
            void(&mut self.layers);
        }
        let Self { k, layers: lws, head, lm, arena, pos, mtp, l0, flash, tap_rx, rows_pin, rows_top, ids_pin, head_ev, done_ev, launch_ms, talks, ple_slot, ple_stride, .. } = self;
        // (the taps of a stack over several cards lie on all of them: the drafter's rings then have a gap here)
        let mut drafter = flash.as_mut().filter(|_| *l0 == 0 && tap_rx.is_empty());
        let flash = drafter.as_deref();
        let t0 = Instant::now();
        let k = &*k;
        let (d, s, c, q) = (&k.d, &k.s, k.c, k.q);
        let n: usize = parts.iter().map(|p| p.n).sum();
        if n == 0 || n > SMALL_ROWS || layers.len() != lws.len() || !talks.open.is_empty() {
            return Err(format!("qwen4 cuda: a joint window of {n} rows ({} parts still open)", talks.open.len()));
        }
        let mut open: Vec<Open> = Vec::with_capacity(parts.len());
        let mut row0 = 0;
        for p in parts {
            if p.n == 0 || p.talk >= talks.count() || open.iter().any(|o| o.talk == p.talk) || talks.pos_of(p.talk, *pos) != p.pos0 {
                return Err(format!("qwen4 cuda: {} rows of conversation {} at {} in a joint window", p.n, p.talk, p.pos0));
            }
            open.push(Open { talk: p.talk, row0, n: p.n, pos0: p.pos0, kept: false });
            row0 += p.n;
        }
        let long: Vec<Option<usize>> = parts.iter().map(|p| if p.pos0 + p.n < (d.keep + 1) * d.cr { None } else { k.qsa_long(p.pos0 + p.n, p.n) }).collect();
        let _st = c.st.lock().unwrap();
        c.current()?;
        if arena.zc_full && arena.zc_use.is_some() && !std::mem::take(&mut arena.adapted) {
            arena.zc_adapt(c, layers, d, q)?;
        }
        if let Some(rp) = rows_pin.as_mut() {
            rp.n = 0;
        }
        if let Some(rt) = rows_top.as_mut() {
            rt.n = 0;
        }
        arena.pass += 1;
        if let Some(p) = &k.prof {
            p.lock().unwrap().t0 = Instant::now();
        }
        // the rows' embeddings, or the state the card before left
        let mut peer_emb: Option<&[f32]> = None;
        match input {
            In::Emb(emb) if emb.len() == n * d.h => {
                k.put_rows(s.emb.ptr, emb)?;
                go!(c, q.tile, (blocks(n * d.h), 1), 256; s.emb.ptr, s.hyper.ptr, n as i32, d.h as i32, d.hc as i32);
            }
            In::Peer { from, ptr, ev, emb, n: rows } if rows == n => {
                peer_emb = Some(emb);
                if let Some(ev) = ev {
                    c.wait_event(ev)?;
                }
                c.copy_from(s.hyper.ptr, from, ptr, n * d.w * 4)?;
            }
            _ => return Err("qwen4 cuda: a joint window without its rows".into()),
        }
        k.put_u32_pin(s.qsa_pos.ptr, &parts.iter().map(|p| p.pos0 as u32).collect::<Vec<_>>())?;
        k.lap(0)?;
        talks.spent = [t0.elapsed().as_secs_f64() * 1e3, 0.0, 0.0];
        // the pass as one graph, where nothing in it waits for the host (as `Seg::run`'s)
        let tubes_lean = tube_lean_on() && k.tube_tbl.is_some() && lws.iter().all(|l| l.moe.all_tubes);
        let swaps = arena.zc_full && arena.zc_use.is_some();
        let graph = joint_graphs()
            && !NO_GRAPH.load(Ordering::Relaxed)
            && k.prof.is_none()
            && !k.range
            && k.lean_mode == 1
            && !super::super::KT_ON.load(Ordering::Relaxed)
            && std::env::var_os("CMF_QWEN_LEAN_CHECK").is_none()
            && (arena.inflight.is_empty() || swaps)
            && (arena.zc_full || tubes_lean || (arena.zc.is_empty() && arena.whole()))
            && (whole_route() || tubes_lean)
            && talks.lean[n]
            && lws.iter().zip(&*ple_slot).all(|(l, slot)| {
                l.lat.is_none()
                    && (l.ple.is_none() || slot.is_some())
                    && (!l.moe.has_tubes || tubes_lean)
                    && !matches!(&l.mix, Mix::Gdn(g) if g.qkv.q8().is_none() || g.z.q8().is_none() || g.out.q8().is_none())
            });
        let mut sig: Vec<u64> = Vec::new();
        let mut on_card = vec![false; lws.len()];
        // layer li's n-gram rows onto the card, if it has any
        let bring = |li: usize, p: &PleW, spent: &mut f64| -> Res<bool> {
            let t0 = Instant::now();
            let rows = ple(li);
            *spent += t0.elapsed().as_secs_f64() * 1e3;
            if rows.is_empty() {
                return Ok(false);
            }
            if rows.len() != n || rows.iter().any(|r| r.len() != p.pin) {
                return Err("qwen4 cuda: unexpected PLE rows".into());
            }
            k.put_rows(s.ple_all.ptr + (ple_slot[li].unwrap_or(0) * *ple_stride * 4) as u64, &rows.concat())?;
            Ok(true)
        };
        if graph {
            // the address table is current before a capture or a replay: its refresh is a pageable upload
            arena.refresh_table(c)?;
            sig.extend([ids.is_some() as u64, if swaps { 0 } else { arena.epoch }]);
            for (o, l) in open.iter().zip(&long) {
                sig.extend([o.n as u64, l.map_or(0, |l| l as u64 + 1)]);
            }
            for (li, lw) in lws.iter().enumerate() {
                if let Some(p) = &lw.ple {
                    // those behind the graph's first cut are read while its first piece runs
                    if li >= GRAPH_CUTS[0] || bring(li, p, &mut talks.spent[1])? {
                        on_card[li] = true;
                        sig.push((1u64 << 63) | li as u64);
                        for o in &open {
                            let a = talks.ple_at(li, p, o)?;
                            sig.extend([a.hist, a.hist2]);
                        }
                    }
                }
                for (i, o) in open.iter().enumerate() {
                    match &lw.mix {
                        Mix::Gdn(g) => {
                            let a = talks.gdn_at(li, g, o)?;
                            sig.extend([a.ring, a.s, a.ring2, a.s2]);
                        }
                        Mix::Qsa(a) => {
                            let a = talks.qsa_at(li, a, o, 0, long[i])?;
                            sig.extend([a.keys, a.vals, a.ikraw, a.bkey]);
                        }
                    }
                }
            }
        }
        let (have, mut record) = if graph { talks.graph_of(&sig) } else { (None, false) };
        if graph && have.is_none() {
            for (li, lw) in lws.iter().enumerate().skip(GRAPH_CUTS[0]) {
                if let Some(p) = &lw.ple {
                    on_card[li] = bring(li, p, &mut talks.spent[1])?;
                    record &= on_card[li];
                }
            }
        }
        let whole_pass = ids.is_some();
        let hh = if whole_pass { Some(head.as_ref().zip(lm.as_ref()).ok_or("qwen4 cuda: this card does not hold the model's head")?) } else { None };
        let hits0 = k.lean_hits.load(Ordering::Relaxed);
        talks.replayed = have.is_some();
        if let Some(i) = have {
            let t0 = Instant::now();
            for (at, g) in talks.graphs[i].1.iter().enumerate() {
                if at == 1 {
                    for (li, lw) in lws.iter().enumerate().skip(GRAPH_CUTS[0]) {
                        if let Some(p) = &lw.ple
                            && !bring(li, p, &mut talks.spent[1])?
                        {
                            return Err("qwen4 cuda: a recorded window without its n-gram rows".into());
                        }
                    }
                }
                unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
            }
            talks.spent[2] = t0.elapsed().as_secs_f64() * 1e3;
        } else {
            let mut cap = if record { Some(CaptureGuard::begin(c.stream)?) } else { None };
            let mut made = Vec::new();
            k.forking.store(record, Ordering::Relaxed);
            let mut pend = false;
            for (li, (lw, layer)) in lws.iter().zip(layers).enumerate() {
                if cap.is_some() && GRAPH_CUTS.contains(&li) {
                    made.push(cap.take().map(CaptureGuard::end).transpose()?.ok_or("qwen4 cuda: no capture to end")?);
                    unsafe { cs::cuGraphLaunch(made[made.len() - 1].0, c.stream) }.result().map_err(derr)?;
                    cap = Some(CaptureGuard::begin(c.stream)?);
                }
                if let Some(p) = &lw.ple {
                    let rows = if graph { Vec::new() } else { ple(li) };
                    if on_card[li] || !rows.is_empty() {
                        if !on_card[li] && (rows.len() != n || rows.iter().any(|r| r.len() != p.pin)) {
                            return Err("qwen4 cuda: unexpected PLE rows".into());
                        }
                        if std::mem::take(&mut pend) {
                            k.inject(n)?;
                        }
                        let from = if on_card[li] {
                            s.ple_all.ptr + (ple_slot[li].unwrap_or(0) * *ple_stride * 4) as u64
                        } else {
                            k.put_rows(s.ple_in.ptr, &rows.concat())?;
                            s.ple_in.ptr
                        };
                        let at = open.iter().map(|o| talks.ple_at(li, p, o)).collect::<Res<Vec<_>>>()?;
                        k.ple_parts(p, from, n, true, s.hyper.ptr, &at)?;
                    }
                    k.lap(1)?;
                }
                // the block before's output lands with the norm that opens this one
                let late = k.lands_late(&lw.attn, &lw.mlp, n);
                k.hc_mix_land(&lw.attn, s.hyper.ptr, n, pend, if late { Land::Later } else { Land::Now })?;
                if let Some(f) = flash {
                    k.flash_tap(f, *l0 + li, n)?;
                }
                k.lap(2)?;
                match &lw.mix {
                    Mix::Gdn(g) => {
                        let at = open.iter().map(|o| talks.gdn_at(li, g, o)).collect::<Res<Vec<_>>>()?;
                        k.gdn_parts(g, n, true, &at)?;
                        k.lap(3)?;
                    }
                    Mix::Qsa(a) => {
                        let mut at = Vec::with_capacity(open.len());
                        for (i, o) in open.iter().enumerate() {
                            at.push(talks.qsa_at(li, a, o, s.qsa_pos.ptr + 4 * i as u64, long[i])?);
                        }
                        k.qsa_parts(a, n, &at)?;
                        k.lap(4)?;
                    }
                }
                if late {
                    k.hc_mix_land(&lw.mlp, s.hyper.ptr, n, pend, Land::Both)?;
                } else {
                    k.hc_mix_inj(&lw.mlp, s.hyper.ptr, n, true)?;
                }
                k.lap(2)?;
                k.moe(&lw.moe, layer, li, arena, n, true)?;
                pend = true;
            }
            if pend {
                k.inject(n)?;
            }
            if let Some((hh, lmh)) = hh {
                k.head_rows_launch(hh, lmh, n, 0, false)?;
                if let (Some(f), Some(keep)) = (flash, &talks.taps) {
                    k.flash_tap_head(f, None, 0, n, 0, true)?;
                    let (taps, row) = f.taps();
                    unsafe { cu::memcpy_dtod_async(keep.ptr, taps, n * row, c.stream) }.map_err(derr)?;
                }
            }
            k.forking.store(false, Ordering::Relaxed);
            if let Some(cap) = cap {
                let g = cap.end()?;
                unsafe { cs::cuGraphLaunch(g.0, c.stream) }.result().map_err(derr)?;
                if talks.graphs.len() >= joint_graphs_most() {
                    talks.graphs.remove(0);
                }
                made.push(g);
                talks.graphs.push((sig, made));
            }
            talks.lean[n] = k.lean_hits.load(Ordering::Relaxed) - hits0 == lws.len();
        }
        *launch_ms = t0.elapsed().as_secs_f64() * 1e3;
        arena.tier_ship()?;
        let Some(ids) = ids else {
            c.record_event(*done_ev)?;
            (talks.open, talks.rows) = (open, n);
            return Ok(());
        };
        // the draws' few values, a part at a time: each has a temperature and barred tokens of its own
        if parts.iter().any(|p| p.ask.is_some()) {
            if rows_top.is_none() {
                *rows_top = RowsTop::new();
            }
            if let Some(rt) = rows_top.as_mut() {
                rt.tag += 1;
                let of: Vec<_> = parts.iter().zip(&open).map(|(p, o)| (o.row0, o.n, p.pen.filter(|_| p.ask.is_some()))).collect();
                let (rows, best) = k.rows_drawn(rt, n, &of)?;
                let bytes = std::mem::size_of::<TopRow>();
                for (p, o) in parts.iter().zip(&open) {
                    let Some(ask) = p.ask else { continue };
                    let (t, [b0, b1, b2, b3]) = (ask.temperature, ask.bar);
                    go!(c, q.rows_top, (TOP_PARTS as u32, o.n as u32), 256;
                        rows + (o.row0 * d.vocab * 4) as u64, best + (o.row0 * 4) as u64, rt.dev.ptr + (o.row0 * bytes) as u64,
                        d.vocab as i32, 1.0f32 / t, rt.deep * t, 30.0f32 * t, rt.tag, b0, b1, b2, b3);
                    rt.asks[o.row0..o.row0 + o.n].fill(Some(ask));
                }
                // SAFETY: the block holds `ROWS_KEPT` rows; `head_ev` below is waited for before they are read
                let to = unsafe { std::slice::from_raw_parts_mut(rt.pin.ptr as *mut u8, n * bytes) };
                unsafe { cu::memcpy_dtoh_async(to, rt.dev.ptr, c.stream) }.map_err(derr)?;
                rt.n = n;
            }
        }
        for (p, o) in parts.iter().zip(&open) {
            if p.ask.is_none()
                && let Some(rt) = rows_top.as_mut()
            {
                rt.asks[o.row0..o.row0 + o.n].fill(None);
            }
        }
        let pin = ids_pin.as_ref().ok_or("qwen4 cuda: no page-locked block for a window's ids")?;
        // SAFETY: `pin` holds `SMALL_ROWS * 4` page-locked bytes, and `head_ev` is waited for below before they are read
        let dst = unsafe { std::slice::from_raw_parts_mut(pin.ptr as *mut i32, n) };
        unsafe { cu::memcpy_dtoh_async(&mut *dst, s.ids.ptr, c.stream) }.map_err(derr)?;
        unsafe { cu::event::record(*head_ev, c.stream) }.map_err(derr)?;
        if parts.iter().any(|p| p.whole) {
            if rows_pin.is_none() {
                *rows_pin = RowsPin::new(d.vocab);
            }
            if let Some(rp) = rows_pin.as_mut() {
                unsafe { cs::cuStreamWaitEvent(k.dma.stream, *head_ev, 0) }.result().map_err(derr)?;
                for (p, o) in parts.iter().zip(&open) {
                    for r in o.row0..o.row0 + if p.whole { o.n } else { 0 } {
                        // SAFETY: row r of the block; the copies of the window before ended ahead of these on the same stream
                        let dst = unsafe { std::slice::from_raw_parts_mut((rp.pin.ptr as *mut f32).add(r * d.vocab), d.vocab) };
                        unsafe { cu::memcpy_dtoh_async(dst, s.out.ptr + (r * d.vocab * 4) as u64, k.dma.stream) }.map_err(derr)?;
                        unsafe { cu::event::record(rp.ev[r], k.dma.stream) }.map_err(derr)?;
                    }
                }
                rp.n = n;
                rp.held = parts.iter().zip(&open).filter(|(p, _)| p.whole).map(|(_, o)| ((1u32 << o.n) - 1) << o.row0).sum();
            }
        }
        if mtp.is_some()
            && let Some((hyper, emb)) = &talks.keep
        {
            if let Some(e) = peer_emb.filter(|e| e.len() >= n * d.h) {
                k.put_rows(s.emb.ptr, &e[..n * d.h])?;
            }
            unsafe { cu::memcpy_dtod_async(hyper.ptr, s.hyper.ptr, n * d.w * 4, c.stream) }.map_err(derr)?;
            unsafe { cu::memcpy_dtod_async(emb.ptr, s.emb.ptr, n * d.h * 4, c.stream) }.map_err(derr)?;
        }
        // where the conversations draft, the rows' keys and values go into the drafter's rings while the host draws from the
        // rows: those of a refused draft are written over before anything reads them (`Seg::settle_part` moves the end back)
        if n > open.len()
            && let (Some(f), Some(taps)) = (drafter.as_deref_mut().filter(|f| f.joins()), &talks.taps)
        {
            let mut rows = Vec::with_capacity(open.len());
            for o in &mut open {
                let rings = if o.talk == talks.cur { f.take(o.pos0, o.n) } else { talks.all[o.talk].flash.as_mut().and_then(|r| r.take(o.pos0, o.n)) };
                if let Some(rings) = rings {
                    o.kept = true;
                    rows.push(dflash::Kept { row0: o.row0, pos0: o.pos0, n: o.n, rings });
                }
            }
            k.flash_keep_joint(f, taps.ptr, &rows)?;
        }
        k.lap(9)?;
        unsafe { cu::event::synchronize(*head_ev) }.map_err(derr)?;
        ids.clear();
        ids.extend(dst.iter().map(|&i| i.max(0) as u32));
        (talks.open, talks.rows) = (open, n);
        if let Some(p) = &k.prof {
            p.lock().unwrap().report(arena, format!("{n} rows of {} conversations (window)", parts.len()));
        }
        Ok(())
    }

    /// None of the rows `o` stands: the drafter's rings end where they did.
    fn unkeep(&mut self, o: &Open) {
        if o.talk == self.talks.cur {
            if let Some(f) = &mut self.flash {
                f.stand(o.pos0);
            }
        } else if let Some(r) = &mut self.talks.all[o.talk].flash {
            r.stand(o.pos0);
        }
    }

    /// Keep the first `m` rows of conversation `t` in the joint window; 0: none, its state is as it was.
    pub(super) fn settle_part(&mut self, t: usize, m: usize) -> Res<()> {
        let i = self.talks.open.iter().position(|o| o.talk == t).ok_or("qwen4 cuda: no rows of this conversation to settle")?;
        let o = self.talks.open.remove(i);
        if m == 0 {
            if o.kept {
                self.unkeep(&o);
            }
            return Ok(());
        }
        self.select(t);
        for lw in &mut self.layers {
            match &mut lw.mix {
                Mix::Gdn(g) => g.dirty = true,
                Mix::Qsa(_) => {}
            }
            if let Some(p) = &mut lw.ple {
                p.dirty = (self.k.d.ple_k - 1) * self.k.d.ple_dil > 0;
            }
        }
        // the MTP head's fill reads the rows from the first on
        if self.mtp.is_some()
            && let Some((hyper, emb)) = &self.talks.keep
        {
            let (d, s, c) = (&self.k.d, &self.k.s, self.k.c);
            let _st = c.st.lock().unwrap();
            c.current()?;
            for (to, from, row) in [(s.hyper.ptr, hyper.ptr, d.w * 4), (s.emb.ptr, emb.ptr, d.h * 4)] {
                unsafe { cu::memcpy_dtod_async(to, from + (o.row0 * row) as u64, m * row, c.stream) }.map_err(derr)?;
            }
        }
        if !o.kept
            && self.l0 == 0
            && self.tap_rx.is_empty()
            && let (Some(f), Some(keep)) = (&mut self.flash, &self.talks.taps)
        {
            let c = self.k.c;
            let _st = c.st.lock().unwrap();
            c.current()?;
            let (taps, row) = f.taps();
            unsafe { cu::memcpy_dtod_async(taps, keep.ptr + (o.row0 * row) as u64, m * row, c.stream) }.map_err(derr)?;
            self.k.flash_keep(f, o.pos0, m)?;
        }
        self.pending = Some((o.pos0, o.n));
        self.talks.row0 = Some(o.row0);
        let kept = self.settle(m, None, false);
        self.talks.row0 = None;
        kept.map(|_| ())
    }
}

/// A window nobody settled: the layers' states are as they were before it.
fn void(lws: &mut [LayerW]) {
    for lw in lws {
        if let Mix::Gdn(g) = &mut lw.mix {
            g.dirty = false;
        }
        if let Some(p) = &mut lw.ple {
            p.dirty = false;
        }
    }
}

impl Dev {
    /// The conversations the cards hold, and whether their steps go in one window.
    pub(crate) fn talks(&self) -> (usize, bool) {
        (self.segs.iter().map(|s| s.talks.count()).min().unwrap_or(1), self.segs.iter().all(Seg::joins) && !self.want_trace)
    }

    /// Common windows kept as graphs, on all the cards together.
    pub(crate) fn joint_graphs(&self) -> usize {
        self.segs.iter().map(|s| s.talks.graphs.len()).sum()
    }

    /// What the last common window's launch took: the inputs, the n-gram rows, the graph (ms).
    pub(crate) fn joint_spent(&self) -> [f64; 3] {
        self.segs.iter().fold([0.0; 3], |a, s| std::array::from_fn(|i| a[i] + s.talks.spent[i]))
    }

    /// Whether the last common window was a recorded graph on every card.
    pub(crate) fn joint_replayed(&self) -> bool {
        self.segs.iter().all(|s| s.talks.replayed)
    }

    /// Where conversation `t` stands.
    pub(crate) fn pos_of(&self, t: usize) -> usize {
        let s = self.last();
        s.talks.pos_of(t, s.pos)
    }

    /// The calls to come are conversation `t`'s.
    pub(crate) fn select(&mut self, t: usize) -> Res<()> {
        if self.segs.iter().all(|s| s.talks.cur == t) {
            return Ok(());
        }
        // another one's picture positions: past its prompt the table says nothing, below it speaks of that prompt
        if self.mrope_key != 0 {
            self.set_mrope(0, None)?;
        }
        for seg in &mut self.segs {
            super::super::on_card(seg.k.c, || seg.select(t));
        }
        self.pos = self.last().pos;
        Ok(())
    }

    /// The rows of the last `spec` do not stand: the state is as it was before it.
    pub(crate) fn drop_window(&mut self) {
        for seg in &mut self.segs {
            if seg.pending.take().is_some() {
                void(&mut seg.layers);
            }
        }
    }

    /// Whether `n` rows of a conversation that end at position `end` go in a joint window.
    pub(crate) fn reaches(&self, end: usize, n: usize) -> bool {
        self.segs.iter().all(|s| s.reaches(end, n))
    }

    /// Room for conversation `t` to position `end`, on every card.
    pub(crate) fn room(&mut self, t: usize, end: usize) -> Res<()> {
        for seg in &mut self.segs {
            super::super::on_card(seg.k.c, || seg.room(t, end))?;
        }
        self.pos = self.last().pos;
        Ok(())
    }

    /// Whether the blocks of several conversations go in one pass of the drafter.
    pub(crate) fn flash_joins(&self) -> bool {
        self.last().flash.as_ref().is_some_and(|f| f.joins())
    }

    /// What `flash_draft` gives each of these conversations, out of one pass of the drafter: eight rows together at most, an
    /// anchor's and `kmax` drafts' each. None: its rings do not reach its position.
    pub(crate) fn flash_joint(&mut self, wants: &[Want]) -> Res<Vec<Option<dflash::Drafted>>> {
        let (mut blocks, mut embs, mut has) = (Vec::new(), Vec::new(), Vec::new());
        for w in wants {
            self.select(w.talk)?;
            let Seg { k, flash, lm, pos, .. } = self.last_mut();
            let block = match (flash.as_mut(), lm.as_ref()) {
                (Some(f), Some(lm)) if *pos == w.pos => super::super::on_card(k.c, || {
                    let _st = k.c.st.lock().unwrap();
                    k.c.current()?;
                    k.flash_block(f, lm, w.anchor, w.pos, w.kmax, w.recent, w.draw)
                })?,
                _ => None,
            };
            has.push(block.is_some());
            if let Some(b) = block {
                blocks.push(b);
                embs.extend_from_slice(&w.emb);
            }
        }
        let mut made = Vec::new();
        if !blocks.is_empty() {
            let Seg { k, flash, lm, arena, layers, .. } = self.last_mut();
            let (f, lm) = flash.as_mut().zip(lm.as_ref()).ok_or("qwen4 cuda: no drafter on the last card")?;
            made = super::super::on_card(k.c, || {
                let _st = k.c.st.lock().unwrap();
                k.c.current()?;
                let soon = arena.adapt_soon(k.c, layers.len())?;
                k.flash_joint(f, lm, &blocks, &embs, &mut || if soon { arena.adapt_early(k.c, layers.len(), &k.q) } else { Ok(()) })
            })?;
        }
        let mut made = made.into_iter();
        Ok(has.into_iter().map(|h| if h { made.next() } else { None }).collect())
    }

    /// One window of several conversations (`Seg::run_joint`) through the cards in order; `ids`: every row's most likely token.
    pub(crate) fn joint(&mut self, layers: &[Layer], emb: &[f32], ple: &dyn Fn(usize) -> Vec<Vec<f32>>, parts: &[Rows], ids: &mut Vec<u32>) -> Res<()> {
        if self.mrope_key != 0 {
            self.set_mrope(0, None)?;
        }
        let ns = self.segs.len();
        let Self { segs, cut, launch_ms, .. } = self;
        if layers.len() != cut[ns] {
            return Err(format!("qwen4 cuda: {} layers for a device of {}", layers.len(), cut[ns]));
        }
        *launch_ms = 0.0;
        let mut ids = Some(ids);
        let mut prev: Option<(&'static Ctx, u64, cs::CUevent)> = None;
        for (i, seg) in segs.iter_mut().enumerate() {
            let (lo, hi) = (cut[i], cut[i + 1]);
            let input = match prev {
                None => In::Emb(emb),
                Some((from, ptr, ev)) => In::Peer { from, ptr, ev: Some(ev), n: emb.len() / seg.k.d.h, emb },
            };
            let own = |li: usize| ple(li + lo);
            let to = if i + 1 == ns { ids.take() } else { None };
            super::super::on_card(seg.k.c, || seg.run_joint(&layers[lo..hi], input, &own, parts, to))?;
            *launch_ms += seg.launch_ms;
            prev = Some((seg.k.c, seg.k.s.hyper.ptr, seg.done_ev));
        }
        Ok(())
    }

    /// See `Seg::settle_part`, on every card.
    pub(crate) fn settle_part(&mut self, t: usize, m: usize) -> Res<()> {
        for seg in &mut self.segs {
            super::super::on_card(seg.k.c, || seg.settle_part(t, m))?;
        }
        self.pos = self.last().pos;
        Ok(())
    }
}
