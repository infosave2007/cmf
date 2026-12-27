//! A prompt read in spans of thousands of rows: a layer takes all of them before the next layer starts, so an expert that no
//! card holds is needed once a span and not once a block of 128 rows. The layer's rows are routed first (the router reads
//! the streams as they are before the mixer); then, while the first card runs the mixers block by block, every card
//! computes the experts it holds over all the span's rows, and those nobody holds come from both ends of one list: the
//! cards bring the most used ones over the bus, the processor computes the least used ones, until they meet. A brought
//! expert that this text uses more than one in the card's cache takes its place there.

use super::*;
use super::super::super::bl;

/// `CMF_NC_SPAN=N`: rows of a span; 0: a prompt goes in blocks of `bmax()` rows, each through all layers. By default
/// 16384 over several cards under 40 GB (measured on four V100), 0 elsewhere.
fn asked() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let set = std::env::var("CMF_NC_SPAN").ok().and_then(|v| v.trim().parse::<usize>().ok());
        set.unwrap_or_else(|| if by_default() { 16_384 } else { 0 })
    })
}

/// Several cards under 40 GB, where prompts go in spans unless told otherwise.
pub(super) fn by_default() -> bool {
    cards_on() && super::super::super::device_list().len() > 1 && super::super::super::card_total() >> 30 < 40
}

/// Rows of a block when prompts go in spans, unless `CMF_NC_ROWS` says.
pub(super) fn block_rows() -> Option<usize> {
    (asked() > 0).then_some(1024)
}

pub(super) fn span_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| if asked() == 0 || bmax() <= NMAX { 0 } else { asked().min(32_768).next_multiple_of(bmax()) })
}

/// Rows the attention's index is asked for at a time: the scores of a row are one number for every position there is room
/// for, so a longer block of a span asks in parts.
pub(super) fn score_rows(block: usize) -> usize {
    if span_rows() > 0 { block.min(128) } else { block }
}

/// Tokens whose picks are computed at a time, for blocks of `block`: in spans the experts take their rows from anywhere in
/// the span, and longer lists of them would only take room from the experts on the cards (0.6 GB a card for 1024).
pub(super) fn expert_rows(block: usize) -> usize {
    if span_rows() > 0 { block.min(256) } else { block }
}

/// `CMF_NC_SPAN_KEEP=0`: brought experts never take a place in the caches.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_SPAN_KEEP").as_deref() != Ok("0"))
}

/// Experts on their way to a card: one being copied to pinned memory, one on the bus, one in the kernels.
/// A stream whose kernels go before those of the card's other streams: an expert is five short kernels one after another,
/// each of which would wait for a whole product of the trunk that shares the card. `CMF_NC_SPAN_FIRST=0`: a plain one.
fn first_stream() -> Res<cs::CUstream> {
    let most = match std::env::var("CMF_NC_SPAN_FIRST").as_deref() {
        Ok("0") => 0,
        _ => cu::stream::get_priority_range().map_err(derr)?.1,
    };
    cu::stream::create_with_priority(cu::stream::StreamKind::NonBlocking, most).map_err(derr)
}

/// `CMF_NC_SPAN_SEATS=N`.
fn seats() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_NC_SPAN_SEATS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).clamp(1, 16))
}
/// Rows a job of `hy_mmp_16_1_8` takes.
const JOB_ROWS: usize = 64;

/// An expert with this many rows and more has its matrices unpacked to f16 and multiplied by the tensor cores; one with
/// fewer is computed off its tiles. `CMF_NC_SPAN_WIDE=N`.
fn wide_from() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_NC_SPAN_WIDE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4).max(1))
}

/// f16 bytes of the largest matrix of an expert.
fn unpacked(cfg: &Cfg) -> usize {
    cfg.exp_hidden_dim.next_multiple_of(16) * cfg.latent_dim.next_multiple_of(16) * 2
}

/// Whether card `card` of `n` brings experts: two cards fill the bus, and the first one has the trunk to run.
fn brings(card: usize, n: usize) -> bool {
    n < 3 || card > 0
}

/// The largest expert of the model: its bytes on a card and in the file.
fn largest(layers: &[Layer]) -> (usize, usize) {
    let mut top = (0usize, 0usize);
    for l in layers {
        let FfnBlock::Moe(m) = &l.ffn else { continue };
        for pair in &m.experts {
            let file: usize = pair
                .iter()
                .filter_map(|w| Some(gw_of(w)?.0.tensors.get(w.model_idx()?)?.nbytes as usize))
                .sum();
            top = (top.0.max(dev_bytes(&pair[0]) + dev_bytes(&pair[1]) + 4096), top.1.max(file + 4096));
        }
    }
    top
}

/// The experts in the host's memory pinned for every card, so that the bus takes them from where they are.
pub(super) fn pin(model: &std::sync::Arc<cortiq_core::CmfModel>) {
    let Some(c) = super::super::super::ctx() else { return };
    // 1: for every card's context; 2: for their threads as well; 8: the cards only read them, but for the shelf, where a card
    // lays back the experts that leave it
    let flags = 1 | 2 | if crate::expert_shelf::of(model.uid()).is_some() { 0 } else { 8 };
    let pin = move |at: *mut u8, len: usize| {
        if let Err(e) = c.current() {
            tracing::warn!("pin_experts: cuCtxSetCurrent failed: {e}");
            return false;
        }
        let rc = unsafe { cs::cuMemHostRegister_v2(at.cast(), len, flags) };
        if rc != cs::cudaError_enum::CUDA_SUCCESS {
            tracing::warn!("pin_experts: cuMemHostRegister_v2({len} bytes, flags={flags}) failed: {rc:?}");
            return false;
        }
        true
    };
    crate::nemochonk_host::pin_experts(model.uid(), pin, |at| {
        if let Some(c) = super::super::super::ctx() {
            let _on = super::super::super::CardGuard::enter(c);
            let _ = unsafe { cs::cuMemHostUnregister(at.cast()) };
        }
    });
}

/// Bytes the spans take on card `card` of `n`.
pub(super) fn room(cfg: &Cfg, layers: &[Layer], block: usize, card: usize, n: usize) -> usize {
    let s = pool::first_rows(span_rows());
    if s == 0 {
        return 0;
    }
    let lat = s * cfg.latent_dim * 4;
    let own = if card == 0 {
        let take = if products(cfg) { Take::sizes(cfg, block).iter().sum() } else { 0 };
        let ahead = if n > 1 && ahead_on() { Ahead::bytes(cfg, block) } else { 0 };
        s * ((cfg.num_residuals + 1) * cfg.dim * 4 + cfg.top_k * 8) + lat + take + ahead
    } else {
        expert_rows(block) * cfg.top_k * cfg.latent_dim * 4
    };
    let (slot, raw) = largest(layers);
    let seats = if brings(card, n) { seats() * (slot + raw) } else { 0 };
    own + 2 * lat + seats + unpacked(cfg) + (32 << 20)
}

/// Tokens whose attention is one batch of products.
const TAKE: usize = 32;

/// Whether attention over chosen keys goes by matrix products: one head of keys of 256, as in the published models.
fn products(cfg: &Cfg) -> bool {
    cfg.mqa_hd == 256 && cfg.mqa_kv_heads == 1 && cfg.ix_topk.is_multiple_of(8) && cfg.ix_topk > 0
}

/// Attention by matrix products (`TAKE` tokens at a time): the queries in f16, the keys and values each token attends to,
/// the scores, their softmax, the sums.
struct Take {
    q: Buf,
    k: Buf,
    v: Buf,
    s: Buf,
    w: Buf,
    o: Buf,
    /// The index: its queries in f16, their products with the keys of `KEYS` positions.
    iq: Buf,
    is: Buf,
}

/// Positions whose keys are one product of the index.
const KEYS: usize = 4096;

impl Take {
    /// Bytes of each buffer for blocks of `rows`.
    fn sizes(cfg: &Cfg, rows: usize) -> [usize; 8] {
        let (q, kv, s) = (cfg.mqa_heads * cfg.mqa_hd, TAKE * cfg.ix_topk * cfg.mqa_hd, TAKE * cfg.mqa_heads * cfg.ix_topk);
        let (iq, is) = (rows * cfg.ix_nh * cfg.ix_hd * 2, score_rows(rows) * cfg.ix_nh * KEYS * 4);
        [rows * q * 2, kv * 2, kv * 2, s * 4, s * 2, rows * q * 4, iq, is]
    }

    fn new(cfg: &Cfg, rows: usize) -> Res<Self> {
        let [q, k, v, s, w, o, iq, is] = Self::sizes(cfg, rows).map(|n| Buf::direct(n + 64));
        let t = Self { q: q?, k: k?, v: v?, s: s?, w: w?, o: o?, iq: iq?, is: is? };
        // rows past a token's keys have weight 0 and must be numbers
        for b in [&t.k, &t.v] {
            unsafe { cu::memset_d8_sync(b.ptr, 0, b.bytes) }.map_err(derr)?;
        }
        Ok(t)
    }
}

/// A place an expert is brought to: pinned bytes, the same bytes on the card, and the tiles made of them.
struct Seat {
    /// The bytes of an expert as the file has them, then its two jobs.
    host: HostArena,
    raw: usize,
    stage: Buf,
    slot: Buf,
    tab: Buf,
    landed: cs::CUevent,
    done: cs::CUevent,
    /// `CMF_NC_PROF=1`: before the bus, after the wait for it, after the repacking (with `landed` and `done`); set once used.
    marks: [cs::CUevent; 3],
    marked: std::sync::atomic::AtomicBool,
}

impl Seat {
    /// The clocks of the expert this seat had last, which is done; `line`: the layer's first event, for a timeline.
    fn count(&self, line: Option<(usize, cs::CUevent)>) -> Res<()> {
        if self.marked.swap(false, Ordering::Relaxed) {
            let [a, b, c] = self.marks;
            if let Some((card, base)) = line {
                let at = [a, self.landed, b, c, self.done].map(|e| between(base, e).unwrap_or(-1.0));
                eprintln!("expert on card {card}: bus {:.2} .. {:.2}, ready {:.2}, repacked {:.2}, done {:.2}", at[0], at[1], at[2], at[3], at[4]);
            }
            for (i, ms) in [between(a, self.landed)?, between(b, c)?, between(c, self.done)?].into_iter().enumerate() {
                BRING_NS[i].fetch_add((ms * 1e6) as u64, Ordering::Relaxed);
            }
        }
        Ok(())
    }
}

/// A card's part in the spans. The products run on `run`, the experts come on `up`, both beside the trunk's stream.
struct Card {
    card: usize,
    c: &'static Ctx,
    run: cs::CUstream,
    up: cs::CUstream,
    /// The span's latent rows (the first card's are the span's own).
    lat: u64,
    _lat: Option<Buf>,
    acc: Buf,
    xg: [u64; 2],
    y1: u64,
    qp: [u64; 2],
    y2: u64,
    _y2: Option<Buf>,
    act: [u64; 2],
    /// cuBLAS on `run`, and room for a matrix in f16.
    blas: bl::cublasHandle_t,
    wd: Buf,
    /// The lists of a launch, `lot_bytes` each: `lots` for the experts the card holds, then each seat's.
    lists: Buf,
    lists_host: HostArena,
    lot_bytes: usize,
    lots: usize,
    seat_lots: usize,
    seats: Vec<Seat>,
    /// The lists of the launch at hand are on the card.
    listed: cs::CUevent,
    /// The last launch of the card's own experts.
    own: cs::CUevent,
    done: cs::CUevent,
}

pub(super) struct Span {
    pub(super) rows: usize,
    /// Rows and jobs of one launch of experts.
    lot_rows: usize,
    lot_jobs: usize,
    streams: Buf,
    sh: Buf,
    lat: Buf,
    pidx: Buf,
    pwt: Buf,
    extra: Buf,
    /// Position and number of rows of every block, and of the parts its rows ask the index in.
    at: Buf,
    parts: Buf,
    accs: Buf,
    host: HostArena,
    routed: cs::CUevent,
    take: Option<Take>,
    ahead: Option<Ahead>,
    cards: Vec<Card>,
}

// SAFETY: buffers and handles of contexts that live as long as the process; used under `DEVICES`' lock, by the threads of
// one layer at a time, each of which has its own card.
unsafe impl Send for Span {}
unsafe impl Sync for Span {}
unsafe impl Send for Card {}
unsafe impl Sync for Card {}

impl Drop for Card {
    fn drop(&mut self) {
        let _on = super::super::super::CardGuard::enter(self.c);
        unsafe {
            let _ = cu::stream::synchronize(self.run);
            let _ = bl::cublasDestroy_v2(self.blas);
            for s in [self.run, self.up] {
                let _ = cu::stream::synchronize(s);
                let _ = cu::stream::destroy(s);
            }
        }
        for s in self.seats.drain(..) {
            s.marks.into_iter().for_each(|e| destroy_event(Some(e)));
            destroy_event(Some(s.landed));
            destroy_event(Some(s.done));
        }
        destroy_event(Some(self.done));
        self._lat = None;
        self._y2 = None;
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        self.cards.clear();
        destroy_event(Some(self.routed));
    }
}

fn event() -> Res<cs::CUevent> {
    let kind = if prof() { cs::CUevent_flags::CU_EVENT_DEFAULT } else { cs::CUevent_flags::CU_EVENT_DISABLE_TIMING };
    cu::event::create(kind).map_err(derr)
}

/// Milliseconds between two events that have passed.
fn between(a: cs::CUevent, b: cs::CUevent) -> Res<f64> {
    let mut ms = 0f32;
    curesult(unsafe { cs::cuEventElapsedTime(&mut ms, a, b) }, "a card's clock")?;
    Ok(ms as f64)
}

/// cuBLAS on `stream`.
fn blas_on(stream: cs::CUstream) -> Res<bl::cublasHandle_t> {
    let mut h: bl::cublasHandle_t = std::ptr::null_mut();
    unsafe {
        if bl::cublasCreate_v2(&mut h) as u32 != 0 || bl::cublasSetStream_v2(h, stream.cast()) as u32 != 0 {
            return Err("cuBLAS: no handle for the experts' stream".into());
        }
    }
    Ok(h)
}

/// `n` f16 rows of `cols` at `x` (`ldx` apart) times the f16 matrix `w` of `rows` x `cols`: f32 rows at `y`, `ldy` apart.
unsafe fn gemm16(blas: bl::cublasHandle_t, w: u64, rows: usize, cols: usize, x: u64, ldx: usize, n: usize, y: u64, ldy: usize) -> Res<()> {
    unsafe { gemm(blas, bl::cudaDataType::CUDA_R_16F, 1.0, w, rows, cols, x, ldx, n, y, ldy) }
}

/// The f32 matrix `w` (`rows` x `cols`) over the `n` f32 rows at `x`, times `scale`: what `nc_fmv` computes, which reads the
/// whole matrix again for every row.
unsafe fn gemm32(c: &Ctx, scale: f32, w: u64, rows: usize, cols: usize, x: u64, n: usize, y: u64) -> Res<()> {
    unsafe { gemm(c.blas, bl::cudaDataType::CUDA_R_32F, scale, w, rows, cols, x, cols, n, y, rows) }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm(
    blas: bl::cublasHandle_t,
    of: bl::cudaDataType,
    scale: f32,
    w: u64,
    rows: usize,
    cols: usize,
    x: u64,
    ldx: usize,
    n: usize,
    y: u64,
    ldy: usize,
) -> Res<()> {
    let zero = 0.0f32;
    let s = unsafe {
        bl::cublasGemmEx(
            blas,
            bl::cublasOperation_t::CUBLAS_OP_T,
            bl::cublasOperation_t::CUBLAS_OP_N,
            rows as i32,
            n as i32,
            cols as i32,
            std::ptr::from_ref(&scale).cast(),
            w as *const std::ffi::c_void,
            of,
            cols as i32,
            x as *const std::ffi::c_void,
            of,
            ldx as i32,
            std::ptr::from_ref(&zero).cast(),
            y as *mut std::ffi::c_void,
            bl::cudaDataType::CUDA_R_32F,
            ldy as i32,
            bl::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            bl::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    };
    if s as u32 != 0 {
        return Err(format!("cuBLAS: {rows}x{cols} over {n} rows: {s:?}"));
    }
    Ok(())
}

/// A matrix of an expert where it lies on a card.
#[derive(Clone, Copy)]
pub(super) struct Mat {
    pub(super) job: HyJob,
    pub(super) cols: usize,
}

/// Expert `pair` in the slot at `base`, laid out as the uploads do it (`repack_tiledp_on_stream`), and its bytes there.
pub(super) fn placed(base: u64, pair: &[QTensor; 2]) -> Res<([Mat; 2], usize)> {
    use cortiq_core::TensorDtype::{Q2TiledP, Q4TiledP};
    let mut used = 0usize;
    let mut out = [Mat { job: job_zero(), cols: 0 }; 2];
    for (w, m) in pair.iter().zip(&mut out) {
        let (rows, cols) = (w.rows(), w.cols());
        let q2 = match w.model_dtype() {
            Some(Q4TiledP) => false,
            Some(Q2TiledP) => true,
            other => return Err(format!("a {other:?} expert has no place in a span")),
        };
        let groups = rows.div_ceil(16) * (cols / cortiq_core::quant::GROUP_SIZE);
        let (cc_at, lad_at) = plane_offsets(groups * if q2 { 128 } else { 256 }, groups * 16);
        let w = base + used as u64;
        used += (lad_at + rows * 8 + 64).next_multiple_of(256);
        let job = HyJob {
            w,
            aux0: w + cc_at as u64,
            aux1: w + lad_at as u64,
            rows: rows as i32,
            kind: if q2 { 1 } else { 6 },
            ..job_zero()
        };
        *m = Mat { job, cols };
    }
    Ok((out, used))
}

/// Rows of the experts in one launch, and for unpacked ones where these are.
#[derive(Default)]
struct Lot {
    jobs: Vec<[u32; 3]>,
    mats: Vec<[Mat; 2]>,
    tok: Vec<u32>,
    wt: Vec<f32>,
}

/// A layer's picks by expert, and the experts no card holds, the most used first.
struct Picks {
    off: Vec<u32>,
    rows: Vec<(u32, f32)>,
    score: Vec<u32>,
    away: Vec<u32>,
    /// What is left of `away`.
    left: Mutex<(usize, usize)>,
}

impl Picks {
    fn of(&self, e: usize) -> &[(u32, f32)] {
        &self.rows[self.off[e] as usize..self.off[e + 1] as usize]
    }

    fn most_used(&self) -> Option<usize> {
        let mut l = self.left.lock().unwrap();
        (l.0 < l.1).then(|| {
            l.0 += 1;
            self.away[l.0 - 1] as usize
        })
    }

    fn least_used(&self) -> Option<usize> {
        let mut l = self.left.lock().unwrap();
        (l.0 < l.1).then(|| {
            l.1 -= 1;
            self.away[l.1] as usize
        })
    }
}

/// A slot of the card's cache that a brought expert may take: the use of the expert in it, the slot, its place and bytes.
struct Room {
    score: u32,
    slot: usize,
    at: u64,
    bytes: usize,
    prev: Option<usize>,
}

/// Slot `slot`, from `prev` to `new`.
struct Swap {
    slot: usize,
    prev: Option<usize>,
    new: usize,
}

fn words<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers (and `HyJob`, `repr(C)` without padding) read as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

impl Span {
    pub(super) fn new(d: &Dev, layers: &[Layer], cfg: &Cfg, pools: &mut [pool::Pool]) -> Res<Self> {
        let c = super::super::super::ctx().ok_or("no card")?;
        let b = d.big.as_ref().ok_or("a span needs the blocks' buffers")?;
        let (s, lat_dim) = (span_rows(), cfg.latent_dim);
        let (lot_rows, lot_jobs) = (b.nk_max, b.jmax);
        let lat = pools[0].prompt(c, lat_dim * 4, s)?;
        let (slot, raw) = largest(layers);
        let n_cards = 1 + d.remotes.len();
        if n_cards > 8 {
            return Err("spans take eight cards at most".into());
        }
        let lot_bytes = ((3 * lot_jobs + 5 * lot_rows + 1) * 4).next_multiple_of(256);
        // every launch but the last is full of rows or of jobs
        let nk = s * cfg.top_k;
        let lots = 2 * (nk / lot_rows + (cfg.num_experts + nk / JOB_ROWS) / lot_jobs + 3);
        let seat_lots = s.div_ceil(lot_rows) + 1;
        let mut cards = Vec::with_capacity(n_cards);
        for card in 0..n_cards {
            let rc: &'static Ctx = if card == 0 { c } else { d.remotes[card - 1].c };
            let _on = super::super::super::CardGuard::enter(rc);
            let stream = first_stream;
            let _lat = (card > 0).then(|| pools[card].prompt(rc, lat_dim * 4, s)).transpose()?;
            let _y2 = (card > 0).then(|| Buf::direct(lot_rows * lat_dim * 4 + 64)).transpose()?;
            let (xg, y1, qp, act) = if card == 0 {
                ([b.xg[0].ptr, b.xg[1].ptr], d.y1.ptr, [d.qp[0].ptr, d.qp[1].ptr], [b.w1_act.ptr, b.w2_act.ptr])
            } else {
                let rm = &d.remotes[card - 1];
                let xg = rm.xg.as_ref().ok_or("a card without the blocks' buffers")?;
                ([xg[0].ptr, xg[1].ptr], rm.y1.ptr, [rm.qp[0].ptr, rm.qp[1].ptr], [rm.w1_act.ptr, rm.w2_act.ptr])
            };
            let mut seats = Vec::new();
            if d.cache_arena.is_some() && brings(card, n_cards) {
                // with the ladders of both matrices
                let raw = raw + (cfg.exp_hidden_dim + lat_dim) * 4 + 1024;
                for _ in 0..self::seats() {
                    seats.push(Seat {
                        host: HostArena::new(raw + 2 * std::mem::size_of::<HyJob>())?,
                        raw,
                        stage: Buf::direct(raw)?,
                        slot: Buf::direct(slot)?,
                        tab: Buf::direct(2 * std::mem::size_of::<HyJob>())?,
                        landed: event()?,
                        done: event()?,
                        marks: [event()?, event()?, event()?],
                        marked: Default::default(),
                    });
                }
            }
            let bytes = lot_bytes * (lots + seats.len() * seat_lots);
            let run = stream()?;
            cards.push(Card {
                card,
                c: rc,
                run,
                up: stream()?,
                lat: _lat.as_ref().map_or(lat.ptr, |b| b.ptr),
                acc: pools[card].prompt(rc, lat_dim * 4, s)?,
                xg,
                y1,
                qp,
                y2: _y2.as_ref().map_or(d.y2.ptr, |b| b.ptr),
                _lat,
                _y2,
                act,
                blas: blas_on(run)?,
                wd: Buf::direct(unpacked(cfg) + 64)?,
                lists: Buf::direct(bytes)?,
                lists_host: HostArena::new(bytes)?,
                lot_bytes,
                lots,
                seat_lots,
                seats,
                listed: event()?,
                own: event()?,
                done: event()?,
            });
        }
        c.current()?;
        let accs: Vec<u64> = cards.iter().map(|k| k.acc.ptr).collect();
        Ok(Self {
            rows: s,
            lot_rows,
            lot_jobs,
            streams: pools[0].prompt(c, cfg.num_residuals * cfg.dim * 4, s)?,
            sh: pools[0].prompt(c, cfg.dim * 4, s)?,
            lat,
            pidx: pools[0].prompt(c, cfg.top_k * 4, s)?,
            pwt: pools[0].prompt(c, cfg.top_k * 4, s)?,
            extra: pools[0].prompt(c, lat_dim * 4, s)?,
            // a conversation begins a block of its own
            at: Buf::direct((s.div_ceil(d.rows) + talks::talks()) * 8 + 64)?,
            parts: Buf::direct((s.div_ceil(d.rows) + talks::talks()) * d.rows.div_ceil(score_rows(d.rows)) * 8 + 64)?,
            accs: buf_direct_slice(&accs)?,
            host: HostArena::new(nk * 8 + s * lat_dim * 8)?,
            routed: event()?,
            take: products(cfg).then(|| Take::new(cfg, d.rows)).transpose()?,
            ahead: (ahead_on() && !d.remotes.is_empty()).then(|| Ahead::new(c, d, cfg)).transpose()?,
            cards,
        })
    }

    /// The host's copies: picks, their weights, the latent rows, the processor's sums.
    fn host_at(&self, cfg: &Cfg) -> [usize; 4] {
        let nk = self.rows * cfg.top_k * 4;
        let lat = self.rows * cfg.latent_dim * 4;
        [0, nk, 2 * nk, 2 * nk + lat]
    }
}

/// What a layer's threads share.
#[derive(Clone, Copy)]
struct Shared<'a> {
    d: &'a Dev,
    sp: &'a Span,
    m: &'a MoeD,
    m_cpu: &'a crate::nemochonk::MoeLayer,
    cfg: &'a Cfg,
    li: usize,
    n: usize,
}

// SAFETY: the threads read `Dev` and launch on streams of their own; the trunk's thread alone uses the first card's.
unsafe impl Send for Shared<'_> {}
unsafe impl Sync for Shared<'_> {}

impl Card {
    fn fx<'a>(&self, d: &'a Dev) -> (&'a Fx, &'a HFuncs) {
        match self.card {
            0 => (&d.fx, &d.hfx),
            k => (&d.remotes[k - 1].fx, &d.remotes[k - 1].hfx),
        }
    }

    /// Launches `lot` with its lists at `region`, its rows' sums into `acc`, and empties it. `tabs`: where the jobs of experts
    /// computed off their tiles are; a lot with matrices has these unpacked.
    fn launch(&self, x: Shared<'_>, region: usize, lot: &mut Lot, tabs: [u64; 2]) -> Res<()> {
        let (nj, nr) = (lot.jobs.len(), lot.tok.len());
        if nr == 0 {
            return Ok(());
        }
        let (rcap, jcap) = (x.sp.lot_rows, x.sp.lot_jobs);
        let (src_at, wt_at) = (3 * jcap, 3 * jcap + rcap);
        let (tok_at, off_at, row_at) = (wt_at + rcap, wt_at + 2 * rcap, wt_at + 3 * rcap + 1);
        let from = region * self.lot_bytes;
        let bytes = self.lists_host.host_mut(from, self.lot_bytes).ok_or("span lists")?;
        // SAFETY: the region is this launch's alone and of whole words.
        let w = unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<u32>(), self.lot_bytes / 4) };
        for (dst, j) in w.chunks_exact_mut(3).zip(&lot.jobs) {
            dst.copy_from_slice(j);
        }
        w[src_at..src_at + nr].copy_from_slice(&lot.tok);
        for (dst, v) in w[wt_at..].iter_mut().zip(&lot.wt) {
            *dst = v.to_bits();
        }
        let mut by: Vec<(u32, u32)> = lot.tok.iter().copied().zip(0u32..).collect();
        by.sort_unstable();
        let mut nt = 0usize;
        for (i, &(t, row)) in by.iter().enumerate() {
            if i == 0 || by[i - 1].0 != t {
                w[tok_at + nt] = t;
                w[off_at + nt] = i as u32;
                nt += 1;
            }
            w[row_at + i] = row;
        }
        w[off_at + nt] = nr as u32;

        let f = self.fx(x.d).0;
        let p = self.lists.ptr + from as u64;
        let word = |at: usize| p + (at * 4) as u64;
        let (nt_i, lat_i) = (nt as i32, x.cfg.latent_dim as i32);
        unsafe {
            // on the experts' own stream: a copy on `run` waits for the products before it, and the experts behind that copy
            put_async(p, bytes, self.up)?;
            cu::event::record(self.listed, self.up).map_err(derr)?;
            curesult(cs::cuStreamWaitEvent(self.run, self.listed, 0), "wait for a launch's lists")?;
            if lot.mats.is_empty() {
                self.off_tiles(x, p, word(src_at), nj, nr, tabs)?;
            } else {
                self.unpacked(x, word(src_at), lot)?;
            }
            self.c.launch_on(
                self.run,
                f.span_acc,
                (nt as u32, 1),
                256,
                0,
                kargs!(self.y2, word(tok_at), word(off_at), word(row_at), word(wt_at), self.acc.ptr, nt_i, lat_i),
            )?;
        }
        lot.jobs.clear();
        lot.mats.clear();
        lot.tok.clear();
        lot.wt.clear();
        Ok(())
    }

    /// `nr` rows of `nj` jobs listed at `list` by the experts' tiles as they are.
    unsafe fn off_tiles(&self, x: Shared<'_>, list: u64, src: u64, nj: usize, nr: usize, tabs: [u64; 2]) -> Res<()> {
        let (f, hfx) = self.fx(x.d);
        let (lat_dim, exp_dim) = (x.cfg.latent_dim, x.cfg.exp_hidden_dim);
        let (bpj1, bpj2) = (exp_dim.div_ceil(16), lat_dim.div_ceil(16));
        let (nj_i, nr_i, rmax_i) = (nj as i32, nr as i32, JOB_ROWS as i32);
        let (lat_i, exp_i, bpj1_i, bpj2_i) = (lat_dim as i32, exp_dim as i32, bpj1 as i32, bpj2 as i32);
        let nul = 0u64;
        let grid = |tot: usize| (tot.div_ceil(256) as u32, 1);
        unsafe {
            self.c.launch_on(
                self.run,
                f.span_jobs,
                (nj.div_ceil(64) as u32, 1),
                64,
                0,
                kargs!(list, nj_i, tabs[0], tabs[1], self.act[0], self.act[1], self.y1, self.y2, lat_i, exp_i, bpj1_i, bpj2_i),
            )?;
            self.c.launch_on(
                self.run,
                f.moe_gather_planes,
                grid(nr * lat_dim),
                256,
                0,
                kargs!(self.lat, src, self.xg[0], self.xg[1], nr_i, lat_i),
            )?;
            self.c.launch_on(
                self.run,
                hfx.mmp_g[1],
                ((nj * bpj1) as u32, 1),
                256,
                0,
                kargs!(self.act[0], nj_i, self.xg[0], self.xg[1], self.xg[1], lat_i, rmax_i, lat_i),
            )?;
            let tot = (nr * exp_dim) as u64;
            self.c.launch_on(
                self.run,
                f.clamped_relu2,
                grid(nr * exp_dim),
                256,
                0,
                kargs!(self.y1, x.cfg.clamp_scale, nul, self.qp[0], self.qp[1], nul, tot),
            )?;
            self.c.launch_on(
                self.run,
                hfx.mmp_g[1],
                ((nj * bpj2) as u32, 1),
                256,
                0,
                kargs!(self.act[1], nj_i, self.qp[0], self.qp[1], self.qp[1], exp_i, rmax_i, exp_i),
            )
        }
    }

    /// The lot's experts by the tensor cores: every matrix unpacked to f16 in `wd` in its turn on the stream.
    unsafe fn unpacked(&self, x: Shared<'_>, src: u64, lot: &Lot) -> Res<()> {
        let (f, hfx) = self.fx(x.d);
        let expand = expander(f, hfx);
        let (lat_dim, exp_dim, nr) = (x.cfg.latent_dim, x.cfg.exp_hidden_dim, lot.tok.len());
        let (nr_i, lat_i, nul) = (nr as i32, lat_dim as i32, 0u64);
        let grid = |tot: usize| (tot.div_ceil(256) as u32, 1);
        let one = |m: &Mat, x: u64, ldx: usize, n: usize, y: u64, ldy: usize| -> Res<()> {
            let (rows, cols) = (m.job.rows as usize, m.cols);
            let (rows_i, cols_i, t0, nt, wd) = (m.job.rows, cols as i32, 0i32, rows.div_ceil(16) as i32, self.wd.ptr);
            let threads = grid(rows.div_ceil(16) * cols);
            unsafe {
                if m.job.kind & 0xff == 1 {
                    let aff = 0i32;
                    let args = kargs!(m.job.w, m.job.aux0, m.job.aux1, wd, rows_i, cols_i, t0, nt, aff);
                    self.c.launch_on(self.run, hfx.expand_q2, threads, 256, 0, args)?;
                } else {
                    let args = kargs!(m.job.w, m.job.aux0, m.job.aux1, wd, rows_i, cols_i, t0, nt);
                    self.c.launch_on(self.run, expand, threads, 256, 0, args)?;
                }
                gemm16(self.blas, wd, rows, cols, x, ldx, n, y, ldy)
            }
        };
        unsafe {
            self.c.launch_on(self.run, f.span_gather, grid(nr * lat_dim), 256, 0, kargs!(self.lat, src, self.xg[0], nr_i, lat_i))?;
            for (&[_, r0, n], [w1, _]) in lot.jobs.iter().zip(&lot.mats) {
                let r0 = r0 as usize;
                one(w1, self.xg[0] + (r0 * lat_dim * 2) as u64, lat_dim, n as usize, self.y1 + (r0 * exp_dim * 4) as u64, exp_dim)?;
            }
            let tot = (nr * exp_dim) as u64;
            self.c.launch_on(
                self.run,
                f.clamped_relu2,
                grid(nr * exp_dim),
                256,
                0,
                kargs!(self.y1, x.cfg.clamp_scale, nul, nul, nul, self.qp[0], tot),
            )?;
            for (&[_, r0, n], [_, w2]) in lot.jobs.iter().zip(&lot.mats) {
                let r0 = r0 as usize;
                one(w2, self.qp[0] + (r0 * exp_dim * 2) as u64, exp_dim, n as usize, self.y2 + (r0 * lat_dim * 4) as u64, lat_dim)?;
            }
        }
        Ok(())
    }

    /// Puts the rows of the expert at row `e` of the tables into `lot`, launching it whenever it is full. `mats`: it is to be
    /// unpacked (a lot holds experts of one kind).
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        x: Shared<'_>,
        region: &mut usize,
        last: usize,
        lot: &mut Lot,
        tabs: [u64; 2],
        e: usize,
        mats: Option<[Mat; 2]>,
        rows: &[(u32, f32)],
    ) -> Res<()> {
        let mut rest = rows;
        while !rest.is_empty() {
            if lot.tok.len() == x.sp.lot_rows || lot.jobs.len() == x.sp.lot_jobs {
                self.flush(x, region, last, lot, tabs)?;
            }
            let k = rest.len().min(x.sp.lot_rows - lot.tok.len()).min(if mats.is_some() { usize::MAX } else { JOB_ROWS });
            lot.jobs.push([e as u32, lot.tok.len() as u32, k as u32]);
            lot.mats.extend(mats);
            lot.tok.extend(rest[..k].iter().map(|r| r.0));
            lot.wt.extend(rest[..k].iter().map(|r| r.1));
            rest = &rest[k..];
        }
        Ok(())
    }

    /// Launches what `lot` holds with the next of the lists up to `last`.
    fn flush(&self, x: Shared<'_>, region: &mut usize, last: usize, lot: &mut Lot, tabs: [u64; 2]) -> Res<()> {
        if lot.tok.is_empty() {
            return Ok(());
        }
        if *region > last {
            return Err("a span's launches outran their lists".into());
        }
        self.launch(x, *region, lot, tabs)?;
        *region += 1;
        Ok(())
    }

    /// Queues expert `pair` from the host's memory to `to` on the card (its place and bytes): its matrices there.
    fn bring(&self, x: Shared<'_>, seat: &Seat, to: (u64, usize), held: &ExpertBytes<'_>, pair: &[QTensor; 2]) -> Res<[Mat; 2]> {
        use cortiq_core::quant::{GROUP_SIZE, q2tp_sections, q4tp_sections};
        let (f, hfx) = self.fx(x.d);
        let (mats, bytes) = placed(to.0, pair)?;
        if bytes > to.1 {
            return Err("a brought expert outgrew its slot".into());
        }
        let mut tiles = Vec::with_capacity(2);
        let mut direct = Vec::with_capacity(2);
        let whole = pair.iter().all(|w| w.model_idx().is_some_and(|i| held.pinned(i).is_some()));
        let mut raw = 0usize;
        for (w, Mat { job, .. }) in pair.iter().zip(&mats) {
            let (idx, rows, cols) = (w.model_idx().ok_or("a brought expert outside the file")?, w.rows(), w.cols());
            let (q2, (params_off, codes_off, stride)) = match w.model_dtype() {
                Some(cortiq_core::TensorDtype::Q4TiledP) => (false, q4tp_sections(rows, cols)),
                Some(cortiq_core::TensorDtype::Q2TiledP) => (true, q2tp_sections(rows, cols)),
                other => return Err(format!("a {other:?} expert is not brought to a card")),
            };
            let bytes = held.get(idx).get(..codes_off + rows * stride).ok_or("a brought expert's bytes")?;
            let at = raw;
            raw = (at + bytes.len() + 64).next_multiple_of(256);
            if raw > seat.raw {
                return Err("a brought expert outgrew its bytes".into());
            }
            if whole {
                direct.push((at, bytes));
            } else {
                seat.host.host_mut(at, bytes.len()).ok_or("seat")?.copy_from_slice(bytes);
            }
            let from = |off: usize| seat.stage.ptr + (at + off) as u64;
            tiles.push((q2, from(0), from(params_off), from(codes_off), stride as i32, *job, rows, cols));
        }
        let jobs = [mats[0].job, own_cols(mats[1].job, mats[1].cols, x.cfg.exp_hidden_dim)];
        unsafe {
            if prof() {
                cu::event::record(seat.marks[0], self.up).map_err(derr)?;
            }
            for &(at, bytes) in &direct {
                put_async(seat.stage.ptr + at as u64, bytes, self.up)?;
            }
            if !whole {
                put_async(seat.stage.ptr, seat.host.host_read(0, raw).ok_or("seat")?, self.up)?;
            }
            // the seat's own table: the expert is row 0 of it
            let jobs_len = std::mem::size_of_val(&jobs);
            seat.host.host_mut(seat.raw, jobs_len).ok_or("seat jobs")?.copy_from_slice(words(&jobs));
            put_async(seat.tab.ptr, seat.host.host_read(seat.raw, jobs_len).ok_or("seat jobs")?, self.up)?;
            cu::event::record(seat.landed, self.up).map_err(derr)?;
            curesult(cs::cuStreamWaitEvent(self.run, seat.landed, 0), "wait for an expert")?;
            if prof() {
                cu::event::record(seat.marks[1], self.run).map_err(derr)?;
            }
            for (q2, nibs, params, codes, stride_i, job, rows, cols) in tiles {
                let (pair_i, rows_i, cols_i) = (0i32, rows as i32, cols as i32);
                self.c.launch_on(self.run, f.span_ladder, (rows.div_ceil(256) as u32, 1), 256, 0, kargs!(params, job.aux1, rows_i))?;
                let threads = rows.div_ceil(16) * (cols / GROUP_SIZE) * 32;
                self.c.launch_on(
                    self.run,
                    if q2 { hfx.repack2 } else { hfx.repack },
                    (threads.div_ceil(256) as u32, 1),
                    256,
                    0,
                    kargs!(nibs, codes, nibs, codes, stride_i, pair_i, job.w, job.aux0, rows_i, cols_i),
                )?;
            }
            if prof() {
                cu::event::record(seat.marks[2], self.run).map_err(derr)?;
                seat.marked.store(true, Ordering::Relaxed);
            }
        }
        Ok(mats)
    }

    /// The card's part of a layer: the experts it holds (`mine`), then those it brings. What took a slot goes to `swaps`.
    fn work(&self, x: Shared<'_>, picks: &Picks, mine: &[(u32, u64)], rooms: Vec<Room>, need: &[usize], swaps: &mut Vec<Swap>) -> Res<()> {
        let _on = super::super::super::CardGuard::enter(self.c);
        let done = self.compute(x, picks, mine, rooms, need, swaps);
        if done.is_err() {
            // the bus may still read the experts' memory
            for s in [self.up, self.run] {
                let _ = unsafe { cu::stream::synchronize(s) };
            }
        }
        done
    }

    fn compute(&self, x: Shared<'_>, picks: &Picks, mine: &[(u32, u64)], mut rooms: Vec<Room>, need: &[usize], swaps: &mut Vec<Swap>) -> Res<()> {
        let hj = std::mem::size_of::<HyJob>();
        let tabs = match self.card {
            0 => [x.m.w1_tab.ptr, x.m.w2_tab.ptr],
            k => x.d.remotes[k - 1].layers[x.li].as_ref().map_or([0; 2], |rl| [rl.w1_tab.ptr, rl.w2_tab.ptr]),
        };
        let bytes = x.n * x.cfg.latent_dim * 4;
        unsafe {
            if self.card > 0 {
                curesult(cs::cuStreamWaitEvent(self.run, x.sp.routed, 0), "wait for the router")?;
                let from = x.sp.cards[0].c;
                curesult(cs::cuMemcpyPeerAsync(self.lat, self.c.cuctx, x.sp.lat.ptr, from.cuctx, bytes, self.run), "the span's rows")?;
            }
            cu::memset_d8_async(self.acc.ptr, 0, bytes, self.run).map_err(derr)?;
        }
        let clocks = prof().then(|| cu::event::create(cs::CUevent_flags::CU_EVENT_DEFAULT).and_then(|a| Ok([a, cu::event::create(cs::CUevent_flags::CU_EVENT_DEFAULT)?])));
        let clocks = clocks.transpose().map_err(derr)?;
        if let Some([a, _]) = clocks {
            unsafe { cu::event::record(a, self.run) }.map_err(derr)?;
        }
        let line = clocks.filter(|_| x.n > 4096 && timeline() == Some(x.li)).map(|[a, _]| (self.card, a));
        let whole = std::time::Instant::now();
        // the experts here, a launch of them at a time: with many rows unpacked, the rest off their tiles
        let (mut wide, mut tiles, mut region, last) = (Lot::default(), Lot::default(), 0usize, self.lots - 1);
        let (mut mine, mut here) = (mine.iter(), true);
        let mut own = || -> Res<bool> {
            let t = std::time::Instant::now();
            let from = region;
            while region == from {
                let Some(&(e, base)) = mine.next() else {
                    self.flush(x, &mut region, last, &mut wide, tabs)?;
                    self.flush(x, &mut region, last, &mut tiles, tabs)?;
                    if let Some([_, b]) = clocks {
                        unsafe { cu::event::record(b, self.run) }.map_err(derr)?;
                    }
                    took_bring(3, t);
                    return Ok(false);
                };
                let rows = picks.of(e as usize);
                let mats = (base != 0 && rows.len() >= wide_from()).then(|| placed(base, &x.m_cpu.experts[e as usize])).transpose()?;
                CARD_NS[if mats.is_some() { 4 } else { 5 }].fetch_add(rows.len() as u64, Ordering::Relaxed);
                let to = if mats.is_some() { &mut wide } else { &mut tiles };
                self.add(x, &mut region, last, to, tabs, e as usize, mats.map(|m| m.0), rows)?;
            }
            unsafe { cu::event::record(self.own, self.run) }.map_err(derr)?;
            took_bring(3, t);
            Ok(true)
        };
        let passed = |e: cs::CUevent| matches!(unsafe { cs::cuEventQuery(e) }, cs::cudaError_enum::CUDA_SUCCESS);

        // a short span's are one launch, which the first ones brought wait for on the bus anyway
        here = here && own()?;
        let held = ExpertBytes::of(&x.d.model);
        let (mut turn, mut kept, mut lot) = (0usize, Vec::new(), Lot::default());
        while !self.seats.is_empty()
            && let Some(e) = picks.most_used()
        {
            let k = turn % self.seats.len();
            let seat = &self.seats[k];
            turn += 1;
            // the card's own experts go in the pauses of the bus: all of them first would hold up the first ones brought
            while here && !passed(seat.done) {
                if passed(self.own) {
                    here = own()?;
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
            }
            let t = std::time::Instant::now();
            unsafe { cu::event::synchronize(seat.done) }.map_err(derr)?;
            took_card(1, t);
            seat.count(line)?;
            // not the place of an expert the card has yet to compute (1: one no row of the span asks for)
            let own = rooms
                .iter()
                .position(|r| (r.score <= 1 || !here) && r.score < picks.score[e] && r.bytes >= need[e])
                .map(|i| rooms.remove(i));
            let to = own.as_ref().map_or((seat.slot.ptr, seat.slot.bytes), |r| (r.at, r.bytes));
            if let Some(r) = &own {
                swaps.push(Swap { slot: r.slot, prev: r.prev, new: e });
            }
            let t = std::time::Instant::now();
            let mats = self.bring(x, seat, to, &held, &x.m_cpu.experts[e])?;
            took_card(2, t);
            if let Some(r) = &own {
                kept.push((r.prev, e, [mats[0].job, own_cols(mats[1].job, mats[1].cols, x.cfg.exp_hidden_dim)]));
            }
            let rows = picks.of(e);
            let mats = (rows.len() >= wide_from()).then_some(mats);
            let first = self.lots + k * self.seat_lots;
            let mut region = first;
            let seat_tabs = [seat.tab.ptr, seat.tab.ptr + hj as u64];
            let last = first + self.seat_lots - 1;
            self.add(x, &mut region, last, &mut lot, seat_tabs, 0, mats, rows)?;
            self.flush(x, &mut region, last, &mut lot, seat_tabs)?;
            unsafe { cu::event::record(seat.done, self.run) }.map_err(derr)?;
            SPAN_N[0].fetch_add(1, Ordering::Relaxed);
            SPAN_N[2].fetch_add(rows.len() as u64, Ordering::Relaxed);
        }
        while here {
            here = own()?;
        }
        unsafe { cu::event::record(self.done, self.run) }.map_err(derr)?;
        // the lists and the caches' tables are free again
        let t = std::time::Instant::now();
        unsafe { cu::stream::synchronize(self.run) }.map_err(derr)?;
        // the tables of the experts that stay, now that nothing reads them
        for (prev, e, jobs) in kept {
            for (tab, job) in tabs.into_iter().zip(jobs) {
                if let Some(prev) = prev {
                    unsafe { htod(tab + (prev * hj) as u64, &[job_zero()])? };
                }
                unsafe { htod(tab + (e * hj) as u64, &[job])? };
            }
        }
        took_card(3, t);
        BRING_NS[4].fetch_add(whole.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.seats.iter().try_for_each(|s| s.count(line))?;
        if let Some([a, b]) = clocks {
            CARD_NS[0].fetch_add((between(a, b)? * 1e6) as u64, Ordering::Relaxed);
            unsafe {
                let _ = (cu::event::destroy(a), cu::event::destroy(b));
            }
        }
        Ok(())
    }
}

/// `CMF_NC_PROF=1`: experts brought, experts on the processor, the rows of both, experts kept.
static SPAN_N: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
/// Routing, the experts (from the picks on), the processor's part of them, the mixers, the rest of the wait for the
/// experts, the tail; nanoseconds.
static SPAN_NS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// `CMF_NC_SPAN_PROF=1`: the first card waited for after every stage of the trunk, nanoseconds of each.
static STAGE_NS: [std::sync::atomic::AtomicU64; STAGES.len()] = [const { std::sync::atomic::AtomicU64::new(0) }; STAGES.len()];
const STAGES: [&str; 9] =
    ["reads", "gdp in", "gdp conv", "gdp steps", "gdp out", "dsa in", "dsa index", "dsa attention", "dsa out, ffn"];

/// `CMF_NC_SPAN_LINE=L`: when the experts brought for layer `L` crossed the bus and were computed, on stderr.
fn timeline() -> Option<usize> {
    static L: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *L.get_or_init(|| std::env::var("CMF_NC_SPAN_LINE").ok().and_then(|v| v.trim().parse().ok()))
}

fn stages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_SPAN_PROF").as_deref() == Ok("1"))
}

/// The end of stage `i`, begun at `from`.
fn lap(c: &Ctx, i: usize, from: &mut std::time::Instant) -> Res<()> {
    if stages() {
        c.sync()?;
        let now = std::time::Instant::now();
        STAGE_NS[i].fetch_add((now - *from).as_nanos() as u64, Ordering::Relaxed);
        *from = now;
    }
    Ok(())
}

/// The cards' threads, all cards together: their own experts on the card, the wait for a free seat, the copy to pinned
/// memory, the end after the last expert (nanoseconds); rows of the cards' own experts unpacked and off the tiles.
static CARD_NS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// The experts brought: on the bus, repacked, computed; the threads' launches of the cards' own experts; the threads whole.
static BRING_NS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn took_bring(i: usize, t: std::time::Instant) {
    BRING_NS[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

fn took_card(i: usize, t: std::time::Instant) {
    CARD_NS[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

fn took(i: usize, t: std::time::Instant) {
    SPAN_NS[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// A layer's experts over the span's rows. The cards' sums are in their `acc` when it returns; `true`: the processor's are
/// in `sp.extra`.
fn experts(x: Shared<'_>) -> Res<bool> {
    let Shared { d, sp, m, m_cpu, cfg, n, li, .. } = x;
    let first = &sp.cards[0];
    let _on = super::super::super::CardGuard::enter(first.c);
    unsafe { cu::event::synchronize(sp.routed) }.map_err(derr)?;
    let t0 = std::time::Instant::now();
    let (k, lat_dim, e_cnt) = (cfg.top_k, cfg.latent_dim, cfg.num_experts);
    let nk = n * k;
    let [idx_at, wt_at, lat_at, extra_at] = sp.host_at(cfg);
    let host = |at: usize, len: usize| -> Res<&[f32]> {
        let b = sp.host.host_read(at, len * 4).ok_or("the span's host rows")?;
        // SAFETY: whole words the card has finished writing.
        Ok(unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<f32>(), len) })
    };
    let (idx, wt, lat) = (host(idx_at, nk)?, host(wt_at, nk)?, host(lat_at, n * lat_dim)?);

    // the picks by expert, a token's rows in order
    let pick = |i: usize| (idx[i].to_bits() as usize).min(e_cnt - 1);
    let mut off = vec![0u32; e_cnt + 1];
    (0..nk).for_each(|i| off[pick(i) + 1] += 1);
    (0..e_cnt).for_each(|e| off[e + 1] += off[e]);
    let mut next = off.clone();
    let mut rows = vec![(0u32, 0f32); nk];
    for i in 0..nk {
        let at = &mut next[pick(i)];
        rows[*at as usize] = ((i / k) as u32, wt[i]);
        *at += 1;
    }
    let count = |e: usize| off[e + 1] - off[e];

    let mut cache = m.cache.as_ref().map(|c| c.lock().unwrap());
    let mut rooms: Vec<Vec<Room>> = sp.cards.iter().map(|_| Vec::new()).collect();
    let mut score: Vec<u32> = (0..e_cnt).map(count).collect();
    if let Some(cache) = &mut cache {
        cache.tick += 1;
        let tick = cache.tick;
        if let Some(t) = &d.topics {
            t.prompt(li, (0..e_cnt).map(|e| (e, count(e))), n);
            let cache = &mut **cache;
            t.tell(li, &mut cache.told, &mut cache.ahead);
        }
        cache.fade(n as f32 / HEAT_ROWS);
        for e in 0..e_cnt.min(cache.freq.len()) {
            // eight for every 128 tokens at most, as in blocks: a short question says little about the answer
            let used = count(e).min(8 * n.div_ceil(128) as u32);
            cache.freq[e] = cache.freq[e].saturating_add(used.min(u16::MAX as u32) as u16);
            cache.hit_count[e] = cache.hit_count[e].saturating_add(used);
            cache.warm(e, used, n);
            // one already on its way to a slot takes no second one
            score[e] = if cache.inflight_exps.get(e) == Some(&true) { 0 } else { cache.worth(e) };
            if used > 0
                && let Some(s) = cache.exp_to_slot[e]
            {
                cache.slots[s].last_used = tick;
            }
        }
        let period = (cache.slots.len() as u32 * cache_age()).max(512);
        cache.age_ops = cache.age_ops.saturating_add(nk as u32);
        while cache.age_ops >= period {
            cache.freq.iter_mut().for_each(|f| *f >>= 1);
            cache.age_ops -= period;
        }
        if keeps() {
            for (slot, s) in cache.slots.iter().enumerate() {
                if !s.promoting && !cache.stays(s) && s.card < rooms.len() {
                    let score = s.resident.map_or(0, |e| score[e] + 1);
                    rooms[s.card].push(Room { score, slot, at: s.base_ptr, bytes: s.bytes, prev: s.resident });
                }
            }
            rooms.iter_mut().for_each(|r| r.sort_by_key(|r| (r.score, r.bytes)));
        }
    }
    let homes: &[ExpHome] = cache.as_ref().map_or(&m.homes, |c| &c.homes);
    // with where they lie, for an expert in a slot of the cache
    let at = |e: usize| cache.as_ref().and_then(|c| Some(c.slots[c.exp_to_slot[e]?].base_ptr)).unwrap_or(0);
    let mut mine: Vec<Vec<(u32, u64)>> = sp.cards.iter().map(|_| Vec::new()).collect();
    let mut away: Vec<u32> = Vec::new();
    for e in (0..e_cnt).filter(|&e| count(e) > 0) {
        match homes[e] {
            ExpHome::PrimaryVram | ExpHome::HostArena => mine[0].push((e as u32, at(e))),
            ExpHome::Peer(p) => mine[p + 1].push((e as u32, at(e))),
            ExpHome::CpuPool => away.push(e as u32),
        }
    }
    away.sort_by_key(|&e| std::cmp::Reverse(count(e as usize)));
    if d.file.is_some() && prefault_on(false) && !away.is_empty() {
        let cold: Vec<usize> = away.iter().map(|&e| e as usize).collect();
        prefault_cold_experts(&d.model, d.file.as_ref(), m_cpu, &cold);
    }
    let left = Mutex::new((0, away.len()));
    let picks = Picks { off, rows, score, away, left };
    let need: &[usize] = cache.as_ref().map_or(&[], |c| &c.need);

    let done: Mutex<Vec<(usize, Vec<f32>)>> = Mutex::new(Vec::new());
    let mut swaps: Vec<Vec<Swap>> = sp.cards.iter().map(|_| Vec::new()).collect();
    let ran: Vec<Res<()>> = std::thread::scope(|s| {
        let threads: Vec<_> = sp
            .cards
            .iter()
            .zip(&mine)
            .zip(rooms)
            .zip(&mut swaps)
            .map(|(((card, mine), rooms), swaps)| {
                let picks = &picks;
                let x = x;
                s.spawn(move || {
                    let x = x;
                    card.work(x, picks, mine, rooms, need, swaps)
                })
            })
            .collect();
        if !picks.away.is_empty() {
            let t = std::time::Instant::now();
            let (held, exact) = (ExpertBytes::of(&d.model), cpu_exact_decode());
            let model = &d.model;
            host_pool().run(&|_, _| {
                let (mut rows_x, mut hidden) = (Vec::new(), Vec::new());
                while let Some(e) = picks.least_used() {
                    let rows = picks.of(e);
                    let mut y = vec![0f32; rows.len() * lat_dim];
                    rows_x.clear();
                    for &(t, _) in rows {
                        rows_x.extend_from_slice(&lat[t as usize * lat_dim..(t as usize + 1) * lat_dim]);
                    }
                    host_expert(model, &held, &m_cpu.experts[e], cfg, exact, &rows_x, &mut hidden, &mut y);
                    done.lock().unwrap().push((e, y));
                }
            });
            took(2, t);
        }
        threads.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("a card's thread panicked".into()))).collect()
    });

    let failed = ran.into_iter().find_map(Result::err);
    if let Some(cache) = &mut cache {
        let hj = std::mem::size_of::<HyJob>();
        let tick = cache.tick;
        for (card, swaps) in swaps.iter().enumerate() {
            for w in swaps {
                if let Some(prev) = w.prev {
                    cache.homes[prev] = ExpHome::CpuPool;
                    cache.exp_to_slot[prev] = None;
                } else {
                    cache.free_count -= 1;
                }
                cache.slots[w.slot].resident = None;
                if failed.is_some() {
                    // what the slot holds is unknown: nobody's until the next upload
                    cache.free_count += 1;
                    let k = &sp.cards[card];
                    let _on = super::super::super::CardGuard::enter(k.c);
                    let tabs = match card {
                        0 => [m.w1_tab.ptr, m.w2_tab.ptr],
                        c => d.remotes[c - 1].layers[x.li].as_ref().map_or([0; 2], |rl| [rl.w1_tab.ptr, rl.w2_tab.ptr]),
                    };
                    for e in w.prev.into_iter().chain([w.new]) {
                        for tab in tabs {
                            let _ = unsafe { htod(tab + (e * hj) as u64, &[job_zero()]) };
                        }
                    }
                    continue;
                }
                cache.slots[w.slot].resident = Some(w.new);
                cache.slots[w.slot].last_used = tick;
                cache.slots[w.slot].prefetched_unused = false;
                cache.exp_to_slot[w.new] = Some(w.slot);
                cache.homes[w.new] = if card == 0 { ExpHome::PrimaryVram } else { ExpHome::Peer(card - 1) };
                cache.promotions += 1;
                SPAN_N[4].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    drop(cache);
    if let Some(e) = failed {
        return Err(e);
    }

    let mut done = done.into_inner().unwrap();
    if done.is_empty() {
        took(1, t0);
        return Ok(false);
    }
    // the processor's rows by token, in the experts' order whoever computed them
    done.sort_unstable_by_key(|r| r.0);
    let mut start = vec![0u32; n + 1];
    done.iter().flat_map(|(e, _)| picks.of(*e)).for_each(|r| start[r.0 as usize + 1] += 1);
    (0..n).for_each(|t| start[t + 1] += start[t]);
    let mut next = start.clone();
    let mut from: Vec<(u32, u32, f32)> = vec![(0, 0, 0.0); start[n] as usize];
    for (i, (e, _)) in done.iter().enumerate() {
        for (j, &(t, w)) in picks.of(*e).iter().enumerate() {
            let at = &mut next[t as usize];
            from[*at as usize] = (i as u32, j as u32, w);
            *at += 1;
        }
        SPAN_N[3].fetch_add(picks.of(*e).len() as u64, Ordering::Relaxed);
    }
    SPAN_N[1].fetch_add(done.len() as u64, Ordering::Relaxed);
    let bytes = n * lat_dim * 4;
    let out = sp.host.host_mut(extra_at, bytes).ok_or("the span's host sums")?;
    let to = SendPtr(out.as_mut_ptr().cast::<f32>());
    host_pool().run_rows(n, &|a, b| {
        for t in a..b {
            // SAFETY: a token's row is one thread's.
            let row = unsafe { std::slice::from_raw_parts_mut(to.get().add(t * lat_dim), lat_dim) };
            row.fill(0.0);
            for &(i, j, w) in &from[start[t] as usize..start[t + 1] as usize] {
                let y = &done[i as usize].1[j as usize * lat_dim..(j as usize + 1) * lat_dim];
                row.iter_mut().zip(y).for_each(|(a, &v)| *a += w * v);
            }
        }
    });
    unsafe {
        put_async(sp.extra.ptr, sp.host.host_read(extra_at, bytes).ok_or("the span's host sums")?, first.up)?;
        cu::stream::synchronize(first.up).map_err(derr)?;
    }
    took(1, t0);
    Ok(true)
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: the threads write rows of their own.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

impl SendPtr {
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// The matrices of `tp` over the `n` rows at `x16`, on the cards they are cut over. The first card is waited for before: with
/// the trunk launched whole layers ahead, the other cards' queues are full of waits for it, and the short kernels of the
/// experts brought there get their turn milliseconds later (four V100, 8192 tokens: 524 tok/s so, 646 waited for).
unsafe fn cut(c: &Ctx, d: &Dev, b: &Big, tp: &Tp4Set, x16: u64, cols: usize, n: usize) -> Res<()> {
    if !tp.on_first() {
        c.sync()?;
    }
    unsafe { tp.run_big(c, &d.hfx, b, &d.remotes, d.ev_tp, x16, cols, n) }
}

/// What a block's first projections read and write: the rows after their norm in f32 and f16, and the results.
#[derive(Clone, Copy)]
struct Side {
    x: u64,
    x16: u64,
    q: u64,
    k: u64,
    v: u64,
    gate: u64,
    mq: u64,
    mk: u64,
    mv: u64,
}

impl Side {
    fn of(d: &Dev, b: &Big) -> Self {
        let [q, k, v, gate, mq, mk, mv] = Self::outs(d).map(|b| b.ptr);
        Self { x: d.x.ptr, x16: b.x16.ptr, q, k, v, gate, mq, mk, mv }
    }

    fn outs(d: &Dev) -> [&Buf; 7] {
        [&d.q_f, &d.k_f, &d.v_f, &d.gate_f, &d.mq_f, &d.mk_f, &d.mv_f]
    }

    /// Where this side has what the matrices write to `y`.
    fn moved(&self, d: &Dev, y: u64) -> u64 {
        let here = [self.q, self.k, self.v, self.gate, self.mq, self.mk, self.mv];
        Self::outs(d).iter().zip(here).find(|(b, _)| b.ptr == y).map_or(y, |(_, to)| to)
    }
}

/// The second side of a block and the shared expert's rows, two each: while the first card is at one block, the others
/// project the next one and compute the shared expert of the last.
struct Ahead {
    side: Side,
    _bufs: Vec<Buf>,
    /// The shared expert's input, its first matrix' rows, those after the activation.
    sh_x: [Buf; 2],
    sh_h: [Buf; 2],
    sh_m: [Buf; 2],
    /// Per card: a block's projections are done, a block's first shared matrix, the last second one.
    projected: [Vec<cs::CUevent>; 2],
    first: [Vec<cs::CUevent>; 2],
    second: Vec<cs::CUevent>,
}

/// `CMF_NC_SPAN_AHEAD=0`: one block at a time.
fn ahead_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_SPAN_AHEAD").as_deref() != Ok("0"))
}

impl Ahead {
    /// Bytes on the first card for blocks of `rows`, about: the buffers of [`Self::new`].
    fn bytes(cfg: &Cfg, rows: usize) -> usize {
        let gdp = (1 + cfg.gdp_nh) * (cfg.gdp_v_heads * cfg.gdp_v_hd + cfg.gdp_qk_heads * cfg.gdp_qk_hd);
        let dsa = (cfg.mqa_heads + 2 * cfg.mqa_kv_heads) * cfg.mqa_hd;
        rows * (6 * cfg.dim + 4 * gdp.max(dsa) + 4 * cfg.dim + 12 * cfg.exp_hidden_dim) + (4 << 20)
    }

    fn new(c: &'static Ctx, d: &Dev, cfg: &Cfg) -> Res<Self> {
        let events = || -> Res<Vec<cs::CUevent>> {
            d.remotes
                .iter()
                .map(|rm| {
                    let _on = super::super::super::CardGuard::enter(rm.c);
                    event()
                })
                .collect()
        };
        let evs = ([events()?, events()?], [events()?, events()?], events()?);
        let _on = super::super::super::CardGuard::enter(c);
        let rows = d.rows;
        let (x, x16) = (Buf::new(rows * cfg.dim * 4)?, Buf::new(rows * cfg.dim * 2)?);
        // a layer has one mixer: both kinds' results share the room
        let outs = Side::outs(d);
        let (gdp, dsa) = outs.split_at(4);
        let of = |bufs: &[&Buf]| bufs.iter().map(|b| b.bytes.next_multiple_of(256)).sum::<usize>();
        let out = Buf::new(of(gdp).max(of(dsa)))?;
        let at = |bufs: &[&Buf], i: usize| out.ptr + of(&bufs[..i]) as u64;
        let side = Side {
            x: x.ptr,
            x16: x16.ptr,
            q: at(gdp, 0),
            k: at(gdp, 1),
            v: at(gdp, 2),
            gate: at(gdp, 3),
            mq: at(dsa, 0),
            mk: at(dsa, 1),
            mv: at(dsa, 2),
        };
        let two = |bytes: usize| Ok::<_, String>([Buf::new(bytes)?, Buf::new(bytes)?]);
        let exp = rows * cfg.exp_hidden_dim;
        Ok(Self {
            side,
            _bufs: vec![x, x16, out],
            sh_x: two(rows * cfg.dim * 2)?,
            sh_h: two(exp * 4)?,
            sh_m: two(exp * 2)?,
            projected: evs.0,
            first: evs.1,
            second: evs.2,
        })
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        let evs = self.projected.iter().chain(&self.first).chain([&self.second]);
        evs.flatten().for_each(|&e| destroy_event(Some(e)));
    }
}

/// `tp` over the `n` rows of side `s`; `sent`: the other cards' part is under way, and what says it is done.
#[allow(clippy::too_many_arguments)]
unsafe fn project(c: &Ctx, d: &Dev, b: &Big, tp: &Tp4Set, s: &Side, sent: Option<&[cs::CUevent]>, cols: usize, n: usize) -> Res<()> {
    match sent {
        Some(done) => unsafe { tp.take_big(c, &d.hfx, b, &|card| done[card - 1], &|y| s.moved(d, y), s.x16, n) },
        None => unsafe { cut(c, d, b, tp, s.x16, cols, n) },
    }
}

/// The other cards' part of `tp` over `n` rows at `x16`, which the first card has been waited for to finish.
#[allow(clippy::too_many_arguments)]
unsafe fn send(c: &Ctx, d: &Dev, tp: &Tp4Set, done: &[cs::CUevent], to: &dyn Fn(u64) -> u64, x16: u64, cols: usize, n: usize) -> Res<()> {
    c.record_event(d.ev_tp)?;
    unsafe { tp.send_big(c, &d.remotes, d.ev_tp, &|card| done[card - 1], to, x16, cols, n) }
}

/// The rows of block `bl` on side `s` through layer `l`'s mixer into `d.mix_out`; `cr`: where their position
/// and number are, `parts`: where those of their parts are.
#[allow(clippy::too_many_arguments)]
unsafe fn mixer(c: &Ctx, d: &Dev, b: &Big, l: &LayerD, cfg: &Cfg, cr: u64, parts: u64, bl: &Seg, s: &Side, sent: Option<&[cs::CUevent]>) -> Res<()> {
    let (pos, n) = (bl.pos, bl.n);
    let end = pos + n;
    let (f, hfx) = (&d.fx, &d.hfx);
    let (n_i, dim_i, nul) = (n as i32, cfg.dim as i32, 0u64);
    let mut t = std::time::Instant::now();
    lap(c, 0, &mut t)?;
    unsafe {
        match &l.mixer {
            MixerD::Gdp(g) => {
                let (qkh, vh, nh) = (cfg.gdp_qk_heads, cfg.gdp_v_heads, cfg.gdp_nh);
                let hist = cfg.gdp_conv_k.saturating_sub(1) * 4;
                let own = |b: &Buf, bytes: usize| b.ptr + (d.state_at[bl.seat] * bytes) as u64;
                let (conv_q, conv_k) = (own(&g.conv_q, qkh * cfg.gdp_qk_hd * hist), own(&g.conv_k, qkh * nh * cfg.gdp_qk_hd * hist));
                let conv_v = own(&g.conv_v, vh * nh * cfg.gdp_v_hd * hist);
                let state = own(&g.s, vh * cfg.gdp_v_hd * cfg.gdp_qk_hd * 4);
                let (qkh_i, vh_i, nh_i) = (qkh as i32, vh as i32, nh as i32);
                project(c, d, b, &g.proj, s, sent, cfg.dim, n)?;
                gemm32(c, 1.0, g.w_decay.ptr, vh, cfg.dim, s.x, n, d.decay_raw.ptr)?;
                gemm32(c, 1.0, g.w_beta.ptr, vh * nh, cfg.dim, s.x, n, d.beta_raw.ptr)?;
                lap(c, 1, &mut t)?;
                let (qd, kd, vd) = (qkh * cfg.gdp_qk_hd, qkh * nh * cfg.gdp_qk_hd, vh * nh * cfg.gdp_v_hd);
                let (qd_i, kd_i, vd_i, ck_i) = (qd as i32, kd as i32, vd as i32, cfg.gdp_conv_k as i32);
                let (has_lb, lb) = cfg.decay_lower_bound.map_or((0i32, 0.0f32), |v| (1, v));
                let eps = cfg.eps as f32;
                if (nh, cfg.gdp_qk_hd, cfg.gdp_v_hd) == (3, 128, 64) && n >= cfg.gdp_conv_k {
                    let all = qd + kd + vd;
                    c.launch(
                        f.gdp_conv_rows,
                        ((n * all).div_ceil(256) as u32, 1),
                        256,
                        0,
                        kargs!(
                            s.q,
                            g.q_conv.ptr,
                            conv_q,
                            d.qc_f.ptr,
                            qd_i,
                            s.k,
                            g.k_conv.ptr,
                            conv_k,
                            d.kc_f.ptr,
                            kd_i,
                            s.v,
                            g.v_conv.ptr,
                            conv_v,
                            d.vc_f.ptr,
                            vd_i,
                            n_i,
                            ck_i
                        ),
                    )?;
                    c.launch(
                        f.gdp_conv_keep,
                        (all.div_ceil(256) as u32, 1),
                        256,
                        0,
                        kargs!(s.q, conv_q, qd_i, s.k, conv_k, kd_i, s.v, conv_v, vd_i, n_i, ck_i),
                    )?;
                    lap(c, 2, &mut t)?;
                    c.launch(
                        f.gdp_steps,
                        (vh as u32, 1),
                        512,
                        0,
                        kargs!(
                            d.qc_f.ptr,
                            d.kc_f.ptr,
                            d.vc_f.ptr,
                            s.gate,
                            d.decay_raw.ptr,
                            d.beta_raw.ptr,
                            g.a_log.ptr,
                            g.dt_bias.ptr,
                            g.o_norm.ptr,
                            state,
                            b.m16.ptr,
                            n_i,
                            qkh_i,
                            vh_i,
                            eps,
                            has_lb,
                            lb
                        ),
                    )?;
                } else {
                    c.launch(
                        f.gdp_conv_silu_qkv,
                        ((qd + kd + vd).div_ceil(256) as u32, 1),
                        256,
                        0,
                        kargs!(
                            s.q,
                            g.q_conv.ptr,
                            conv_q,
                            d.qc_f.ptr,
                            qd_i,
                            s.k,
                            g.k_conv.ptr,
                            conv_k,
                            d.kc_f.ptr,
                            kd_i,
                            s.v,
                            g.v_conv.ptr,
                            conv_v,
                            d.vc_f.ptr,
                            vd_i,
                            n_i,
                            ck_i,
                            nul,
                            nul,
                            nul,
                            nul
                        ),
                    )?;
                    c.launch(
                        f.gdp_scan,
                        (vh as u32, 1),
                        512,
                        0,
                        kargs!(
                            d.qc_f.ptr,
                            d.kc_f.ptr,
                            d.vc_f.ptr,
                            s.gate,
                            d.decay_raw.ptr,
                            d.beta_raw.ptr,
                            g.a_log.ptr,
                            g.dt_bias.ptr,
                            g.o_norm.ptr,
                            state,
                            d.gdp_o.ptr,
                            nul,
                            nul,
                            b.m16.ptr,
                            n_i,
                            qkh_i,
                            vh_i,
                            nh_i,
                            eps,
                            has_lb,
                            lb,
                            nul,
                            nul
                        ),
                    )?;
                }
                lap(c, 3, &mut t)?;
                cut(c, d, b, &g.wo, b.m16.ptr, vh * cfg.gdp_v_hd, n)?;
                lap(c, 4, &mut t)
            }
            MixerD::Dsa(ds) => {
                let (q_dim, kv_dim) = (cfg.mqa_heads * cfg.mqa_hd, cfg.mqa_kv_heads * cfg.mqa_hd);
                let (cap_i, ix_eps) = (d.held.positions as i32, cfg.ix_eps as f32);
                let own = |b: &Buf, width: usize| b.ptr + (bl.base * width * 2) as u64;
                let (k_cache, v_cache) = (own(&ds.k_cache, kv_dim), own(&ds.v_cache, kv_dim));
                project(c, d, b, &ds.qkv, s, sent, cfg.dim, n)?;
                lap(c, 5, &mut t)?;
                let sparse = ds.use_sparse && ds.indexer.is_some() && end > cfg.ix_topk;
                let (ihd_i, inh_i, topk_i) = (cfg.ix_hd as i32, cfg.ix_nh as i32, cfg.ix_topk as i32);
                if let Some(ix) = &ds.indexer {
                    if sparse {
                        c.launch(
                            f.layernorm,
                            (n as u32, 1),
                            256,
                            0,
                            kargs!(s.x, ix.q_in_norm_w.ptr, ix.q_in_norm_b.ptr, ix_eps, d.q_in_f.ptr, nul, nul, b.m16.ptr, n_i, dim_i),
                        )?;
                        wmul(c, hfx, b, &ix.wq_b_mat, b.m16.ptr, d.iq_f.ptr, n)?;
                    }
                    gemm32(c, 1.0, ix.wk.ptr, cfg.ix_hd, cfg.dim, s.x, n, d.ik_f.ptr)?;
                    c.launch(
                        f.layernorm,
                        (n as u32, 1),
                        256,
                        0,
                        kargs!(d.ik_f.ptr, ix.k_norm_w.ptr, ix.k_norm_b.ptr, ix_eps, d.ik_n_f.ptr, nul, nul, nul, n_i, ihd_i),
                    )?;
                }
                let (hd_i, has_i, ik, ik_cache) =
                    ds.indexer.as_ref().map_or((0i32, 0i32, nul, nul), |ix| (ihd_i, 1, d.ik_n_f.ptr, own(&ix.ik_cache, cfg.ix_hd)));
                let kv_i = kv_dim as i32;
                c.launch(
                    f.dsa_kv_put,
                    ((n * kv_dim.max(cfg.ix_hd)).div_ceil(256) as u32, 1),
                    256,
                    0,
                    kargs!(s.mk, s.mv, ik, k_cache, v_cache, ik_cache, cr, n_i, kv_i, hd_i, has_i),
                )?;
                if let Some(ix) = ds.indexer.as_ref().filter(|_| sparse) {
                    let scale = ((cfg.ix_nh * cfg.ix_hd) as f32).sqrt().recip();
                    gemm32(c, scale, ix.weights_proj.ptr, cfg.ix_nh, cfg.dim, s.x, n, d.iw_f.ptr)?;
                    let step = score_rows(d.rows);
                    let take = d.span.as_ref().and_then(|s| s.take.as_ref());
                    if let Some(t) = take {
                        let tot = (n * cfg.ix_nh * cfg.ix_hd) as u64;
                        c.launch(f.to_half, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(d.iq_f.ptr, t.iq.ptr, tot))?;
                    }
                    for (j, r0) in (0..n).step_by(step).enumerate() {
                        let k = step.min(n - r0);
                        let (k_i, cr) = (k as i32, parts + (j * 8) as u64);
                        let at = |b: &Buf, len: usize| b.ptr + (r0 * len * 4) as u64;
                        if let Some(t) = take {
                            let (q, w) = (t.iq.ptr + (r0 * cfg.ix_nh * cfg.ix_hd * 2) as u64, at(&d.iw_f, cfg.ix_nh));
                            let end = pos + r0 + k;
                            for p0 in (0..end).step_by(KEYS) {
                                let m = KEYS.min(end - p0);
                                let keys = ik_cache + (p0 * cfg.ix_hd * 2) as u64;
                                gemm16(c.blas, keys, m, cfg.ix_hd, q, cfg.ix_hd, k * cfg.ix_nh, t.is.ptr, m)?;
                                let (p0_i, m_i) = (p0 as i32, m as i32);
                                c.launch(
                                    f.dsa_index_sum,
                                    (m.div_ceil(256) as u32, k as u32),
                                    256,
                                    0,
                                    kargs!(t.is.ptr, w, d.ix_scores.ptr, k_i, p0_i, m_i, cap_i, inh_i),
                                )?;
                            }
                        } else {
                            c.launch(
                                f.dsa_indexer_score,
                                ((pos + r0 + k).div_ceil(8) as u32, k as u32),
                                256,
                                0,
                                kargs!(
                                    at(&d.iq_f, cfg.ix_nh * cfg.ix_hd),
                                    at(&d.iw_f, cfg.ix_nh),
                                    ik_cache,
                                    d.ix_scores.ptr,
                                    cr,
                                    k_i,
                                    cap_i,
                                    inh_i,
                                    ihd_i
                                ),
                            )?;
                        }
                        c.launch(
                            f.dsa_indexer_select,
                            (k as u32, 1),
                            256,
                            0,
                            kargs!(d.ix_scores.ptr, at(&d.sel_pos, cfg.ix_topk), at(&d.sel_cnt, 1), cr, k_i, cap_i, topk_i),
                        )?;
                    }
                }
                lap(c, 6, &mut t)?;
                let (nh_i, kvh_i, sparse_i) = (cfg.mqa_heads as i32, cfg.mqa_kv_heads as i32, sparse as i32);
                if let Some(t) = d.span.as_ref().and_then(|s| s.take.as_ref()).filter(|_| sparse || end <= cfg.ix_topk) {
                    let (nh, hd, topk, tot) = (cfg.mqa_heads, cfg.mqa_hd, cfg.ix_topk, (n * q_dim) as u64);
                    let half = |from: u64, to: u64| c.launch(f.to_half, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(from, to, tot));
                    half(s.mq, t.q.ptr)?;
                    for t0 in (0..n).step_by(TAKE) {
                        let (m, t0_i) = (TAKE.min(n - t0), t0 as i32);
                        let (sel, cnt) = (d.sel_pos.ptr, d.sel_cnt.ptr);
                        c.launch(
                            f.dsa_take,
                            ((topk / 8) as u32, m as u32),
                            256,
                            0,
                            kargs!(k_cache, v_cache, sel, cnt, cr, t.k.ptr, t.v.ptr, t0_i, topk_i, sparse_i),
                        )?;
                        let (q, o) = (t.q.ptr + (t0 * q_dim * 2) as u64, t.o.ptr + (t0 * q_dim * 4) as u64);
                        let scale = (hd as f32).sqrt().recip();
                        gemm_batched_h(c, true, topk, nh, hd, scale, t.k.ptr, hd, topk * hd, q, hd, q_dim, t.s.ptr, topk, nh * topk, m)?;
                        c.launch(f.dsa_weights, (nh as u32, m as u32), 256, 0, kargs!(t.s.ptr, cnt, cr, t.w.ptr, t0_i, nh_i, topk_i, sparse_i))?;
                        gemm_batched_h(c, false, hd, nh, topk, 1.0, t.v.ptr, hd, topk * hd, t.w.ptr, topk, nh * topk, o, hd, q_dim, m)?;
                    }
                    half(t.o.ptr, b.m16.ptr)?;
                } else if cfg.mqa_hd == 256 && (cfg.mqa_heads / cfg.mqa_kv_heads.max(1)).is_multiple_of(4) {
                    c.launch(
                        f.dsa_attn4,
                        ((cfg.mqa_heads / 4) as u32, n as u32),
                        256,
                        0,
                        kargs!(
                            s.mq,
                            k_cache,
                            v_cache,
                            d.sel_pos.ptr,
                            d.sel_cnt.ptr,
                            b.m16.ptr,
                            cr,
                            n_i,
                            nh_i,
                            kvh_i,
                            topk_i,
                            sparse_i
                        ),
                    )?;
                } else {
                    c.launch(
                        f.dsa_attn,
                        (cfg.mqa_heads as u32, n as u32),
                        256,
                        0,
                        kargs!(
                            s.mq,
                            k_cache,
                            v_cache,
                            d.sel_pos.ptr,
                            d.sel_cnt.ptr,
                            d.dsa_o.ptr,
                            nul,
                            nul,
                            b.m16.ptr,
                            cr,
                            n_i,
                            nh_i,
                            kvh_i,
                            topk_i,
                            sparse_i
                        ),
                    )?;
                }
                lap(c, 7, &mut t)?;
                cut(c, d, b, &ds.wo, b.m16.ptr, q_dim, n)?;
                lap(c, 8, &mut t)
            }
        }
    }
}

/// Nothing runs on any card, and the cards' job tables are as the last uploads leave them.
pub(super) fn still(c: &Ctx, d: &Dev) -> Res<()> {
    for rm in &d.remotes {
        let _on = super::super::super::CardGuard::enter(rm.c);
        rm.c.sync()?;
    }
    c.sync()
}

/// The span's rows `emb`, those of `segs`, through all layers. The streams it leaves are in [`Span::streams`]. `between` two
/// layers the cards may do something else: only the streams have to stay.
pub(super) unsafe fn run(c: &Ctx, d: &mut Dev, layers: &[Layer], cfg: &Cfg, emb: &[f32], segs: &[Seg], between: &mut dyn FnMut(&mut Dev) -> Res<()>) -> Res<()> {
    let t_all = std::time::Instant::now();
    let n = emb.len() / cfg.dim;
    still(c, d)?;
    // the blocks the first card takes the rows in, each of one conversation
    let most = d.rows;
    let blocks: Vec<Seg> = segs
        .iter()
        .flat_map(|s| (0..s.n).step_by(most).map(move |r| Seg { row: s.row + r, n: most.min(s.n - r), pos: s.pos + r, ..*s }))
        .collect();
    unsafe { begin(c, d, cfg, emb, &blocks)? };
    for li in 0..d.layers.len() {
        if li > 0 {
            between(d)?;
            if std::mem::take(&mut d.mixed) {
                still(c, d)?;
            }
        }
        unsafe { layer(c, d, layers, cfg, &blocks, n, li)? };
    }
    report(c, n, t_all)
}

/// The rows' embeddings as the streams of the first layer, and where the blocks and their parts stand.
unsafe fn begin(c: &Ctx, d: &Dev, cfg: &Cfg, emb: &[f32], blocks: &[Seg]) -> Res<()> {
    let sp = d.span.as_ref().ok_or("no span")?;
    let (f, dim, nr) = (&d.fx, cfg.dim, cfg.num_residuals);
    let (dim_i, nr_i) = (dim as i32, nr as i32);
    let at: Vec<[i32; 2]> = blocks.iter().map(|b| [b.pos as i32, b.n as i32]).collect();
    let (step, per) = (score_rows(d.rows), d.rows.div_ceil(score_rows(d.rows)));
    let mut parts = vec![[0i32; 2]; blocks.len() * per];
    if at.len() * 8 > sp.at.bytes || parts.len() * 8 > sp.parts.bytes {
        return Err(format!("{} blocks in a span", blocks.len()));
    }
    for (i, b) in blocks.iter().enumerate() {
        for (j, s) in (0..b.n).step_by(step).enumerate() {
            parts[i * per + j] = [(b.pos + s) as i32, step.min(b.n - s) as i32];
        }
    }
    unsafe {
        cu::memcpy_htod_async(sp.at.ptr, &at, c.stream).map_err(derr)?;
        cu::memcpy_htod_async(sp.parts.ptr, &parts, c.stream).map_err(derr)?;
        for b in blocks {
            cu::memcpy_htod_async(d.emb.ptr, &emb[b.row * dim..(b.row + b.n) * dim], c.stream).map_err(derr)?;
            let (n_i, to) = (b.n as i32, sp.streams.ptr + (b.row * nr * dim * 4) as u64);
            c.launch(f.wide_init, ((b.n * nr * dim).div_ceil(256) as u32, 1), 256, 0, kargs!(d.emb.ptr, to, n_i, dim_i, nr_i))?;
        }
    }
    Ok(())
}

/// The `n` rows of `segs` through layer `li`.
unsafe fn layer(c: &Ctx, d: &Dev, layers: &[Layer], cfg: &Cfg, segs: &[Seg], n: usize, li: usize) -> Res<()> {
    let (sp, b) = (d.span.as_ref().ok_or("no span")?, d.big.as_ref().ok_or("no blocks")?);
    let (dim, nr, k, lat_dim) = (cfg.dim, cfg.num_residuals, cfg.top_k, cfg.latent_dim);
    let (f, hfx, eps, nul) = (&d.fx, &d.hfx, cfg.eps as f32, 0u64);
    let (dim_i, nr_i, lat_i) = (dim as i32, nr as i32, lat_dim as i32);
    if let Some(e) = d.keeper.as_ref().and_then(|k| k.failed.lock().unwrap().take()) {
        return Err(e);
    }
    let blocks: Vec<(usize, usize)> = segs.iter().map(|s| (s.row, s.n)).collect();
    let per = d.rows.div_ceil(score_rows(d.rows));
    let row = |b: &Buf, r0: usize, len: usize| b.ptr + (r0 * len * 4) as u64;
    let st_at = |r0: usize| row(&sp.streams, r0, nr * dim);
    let wt = if dim % 4 == 0 { dim / 4 } else { dim };
    let (l, l_cpu) = (&d.layers[li], &layers[li]);
        let moe = match (&l.ffn, &l_cpu.ffn) {
            (FfnD::Moe(m), FfnBlock::Moe(m_cpu)) => Some((&**m, m_cpu)),
            _ => None,
        };
        let t = std::time::Instant::now();
        if let Some((m, _)) = moe {
            // the router and the latent rows, from the streams before the mixer
            let (e_i, k_i, exp_i, bias_i) =
                (cfg.num_experts as i32, k as i32, cfg.exp_hidden_dim as i32, cfg.router_bias_in_score_space as i32);
            unsafe {
                for &(r0, n) in &blocks {
                    let n_i = n as i32;
                    c.launch(
                        f.wide_read_norm,
                        (n as u32, 1),
                        1024,
                        0,
                        kargs!(st_at(r0), m.shortcut_read.ptr, m.shortcut_norm.ptr, eps, d.sc_x.ptr, nul, nul, b.m16.ptr, n_i, dim_i, nr_i),
                    )?;
                    gemm32(c, 1.0, m.gate.ptr, cfg.num_experts, dim, d.sc_x.ptr, n, d.lg.ptr)?;
                    wmul(c, hfx, b, &m.mats[0], b.m16.ptr, row(&sp.lat, r0, lat_dim), n)?;
                    let zero = 0i32;
                    c.launch(
                        f.router_topk_jobs,
                        (n as u32, 1),
                        256,
                        0,
                        kargs!(
                            d.lg.ptr,
                            m.bias.ptr,
                            m.w1_tab.ptr,
                            m.w2_tab.ptr,
                            row(&sp.pidx, r0, k),
                            row(&sp.pwt, r0, k),
                            nul,
                            nul,
                            nul,
                            nul,
                            nul,
                            n_i,
                            e_i,
                            k_i,
                            cfg.routed_scale,
                            bias_i,
                            lat_i,
                            exp_i,
                            zero,
                            zero,
                            cfg.clamp_scale
                        ),
                    )?;
                }
                let at = sp.host_at(cfg);
                for (at, from, len) in [(at[0], &sp.pidx, k), (at[1], &sp.pwt, k), (at[2], &sp.lat, lat_dim)] {
                    get_async(sp.host.host_mut(at, n * len * 4).ok_or("the span's host rows")?, from.ptr, c.stream)?;
                }
            }
            c.record_event(sp.routed)?;
            took(0, t);
        }

        let mix = || -> Res<()> {
            let t = std::time::Instant::now();
            // two blocks at a time where the other cards have a part in both the mixer and the shared expert
            let tp = match &l.mixer {
                MixerD::Gdp(g) => &g.proj,
                MixerD::Dsa(ds) => &ds.qkv,
            };
            let whole = matches!(&l.ffn, FfnD::Moe(m) if !matches!(m.shared, SharedD::Split(_)));
            let ahead = sp.ahead.as_ref().filter(|_| !tp.on_first() && !whole);
            let sides = [Side::of(d, b), ahead.map_or_else(|| Side::of(d, b), |a| a.side)];
            let open = |i: usize| -> Res<()> {
                let ((r0, n), s) = (blocks[i], &sides[i % 2]);
                let n_i = n as i32;
                unsafe {
                    c.launch(
                        f.wide_read_norm,
                        (n as u32, 1),
                        1024,
                        0,
                        kargs!(st_at(r0), l.attn_wr.read.ptr, l.input_norm.ptr, eps, s.x, nul, nul, s.x16, n_i, dim_i, nr_i),
                    )?;
                    if let Some(a) = ahead {
                        c.sync()?;
                        send(c, d, tp, &a.projected[i % 2], &|y| s.moved(d, y), s.x16, dim, n)?;
                    }
                }
                Ok(())
            };
            // the second half of block `i`'s shared expert up to where the other cards take it over
            let act = |a: &Ahead, i: usize| -> Res<()> {
                a.first[i % 2].iter().try_for_each(|&e| c.wait_event(e))?;
                let tot = (blocks[i].1 * cfg.exp_hidden_dim) as u64;
                let (from, to) = (a.sh_h[i % 2].ptr, a.sh_m[i % 2].ptr);
                unsafe {
                    c.launch(f.clamped_relu2, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(from, cfg.clamp_scale, nul, nul, nul, to, tot))
                }
            };
            let finish = |a: &Ahead, s: &[Tp4Set; 2], i: usize| -> Res<()> {
                let (r0, n) = blocks[i];
                let to = |y: u64| if y == d.sh_out.ptr { row(&sp.sh, r0, dim) } else { y };
                unsafe { send(c, d, &s[1], &a.second, &to, a.sh_m[i % 2].ptr, cfg.exp_hidden_dim, n) }
            };
            for (i, &(r0, n)) in blocks.iter().enumerate() {
                let n_i = n as i32;
                if ahead.is_none() || i == 0 {
                    open(i)?;
                }
                if ahead.is_some() && i + 1 < blocks.len() {
                    open(i + 1)?;
                }
                let s = &sides[i % 2];
                let sent = ahead.map(|a| &a.projected[i % 2][..]);
                unsafe {
                    mixer(c, d, b, l, cfg, sp.at.ptr + (i * 8) as u64, sp.parts.ptr + (i * per * 8) as u64, &segs[i], s, sent)?;
                    let (Some(ffn_wr), Some(post_norm)) = (&l.ffn_wr, &l.post_norm) else {
                        c.launch(
                            f.wide_write,
                            ((n * nr * wt).div_ceil(256) as u32, 1),
                            256,
                            0,
                            kargs!(st_at(r0), d.mix_out.ptr, nul, l.attn_wr.write.ptr, l.attn_wr.ret.ptr, cfg.max_forget, n_i, dim_i, nr_i),
                        )?;
                        continue;
                    };
                    let split = match (&l.ffn, ahead) {
                        (FfnD::Moe(m), Some(a)) => match &m.shared {
                            SharedD::Split(w) => Some((a, &**w)),
                            SharedD::Whole { .. } => None,
                        },
                        _ => None,
                    };
                    let x16 = split.map_or(s.x16, |(a, _)| a.sh_x[i % 2].ptr);
                    c.launch(
                        f.wide_write_read_norm,
                        (n as u32, 1),
                        1024,
                        0,
                        kargs!(
                            st_at(r0),
                            d.mix_out.ptr,
                            l.attn_wr.write.ptr,
                            l.attn_wr.ret.ptr,
                            cfg.max_forget,
                            ffn_wr.read.ptr,
                            post_norm.ptr,
                            eps,
                            s.x,
                            nul,
                            nul,
                            x16,
                            n_i,
                            dim_i,
                            nr_i
                        ),
                    )?;
                    if let Some((a, w)) = split {
                        if i > 0 {
                            act(a, i - 1)?;
                        }
                        c.sync()?;
                        if i > 0 {
                            finish(a, w, i - 1)?;
                        }
                        let to = |y: u64| if y == d.sh_h.ptr { a.sh_h[i % 2].ptr } else { y };
                        send(c, d, &w[0], &a.first[i % 2], &to, x16, dim, n)?;
                        if i + 1 == blocks.len() {
                            act(a, i)?;
                            c.sync()?;
                            finish(a, w, i)?;
                            a.second.iter().try_for_each(|&e| c.wait_event(e))?;
                        }
                        continue;
                    }
                    match &l.ffn {
                        FfnD::Moe(m) => {
                            let mut t = std::time::Instant::now();
                            run_shared_big(c, d, m, cfg, b, n)?;
                            lap(c, 8, &mut t)?;
                            curesult(cs::cuMemcpyDtoDAsync_v2(row(&sp.sh, r0, dim), d.sh_out.ptr, n * dim * 4, c.stream), "shared rows")?;
                            continue;
                        }
                        FfnD::Dense { w1, w2 } => {
                            cut(c, d, b, w1, s.x16, dim, n)?;
                            let tot = (n * cfg.hidden_dim) as u64;
                            c.launch(
                                f.clamped_relu2,
                                (tot.div_ceil(256) as u32, 1),
                                256,
                                0,
                                kargs!(d.dh.ptr, cfg.clamp_scale, nul, nul, nul, b.m16.ptr, tot),
                            )?;
                            cut(c, d, b, w2, b.m16.ptr, cfg.hidden_dim, n)?;
                        }
                        FfnD::None => {}
                    }
                    c.launch(
                        f.wide_write,
                        ((n * nr * wt).div_ceil(256) as u32, 1),
                        256,
                        0,
                        kargs!(st_at(r0), d.ffn_out.ptr, nul, ffn_wr.write.ptr, ffn_wr.ret.ptr, cfg.max_forget, n_i, dim_i, nr_i),
                    )?;
                }
            }
            if prof() {
                c.sync()?;
            }
            took(3, t);
            Ok(())
        };
        let Some((m, m_cpu)) = moe else {
            return mix();
        };
        let x = Shared { d, sp, m, m_cpu, cfg, li, n };
        let extra = std::thread::scope(|s| {
            let ex = s.spawn(move || {
                let x = x;
                experts(x)
            });
            let mixed = mix();
            let t = std::time::Instant::now();
            let ex = ex.join().unwrap_or_else(|_| Err("the experts' thread panicked".into()));
            took(4, t);
            mixed.and(ex)
        })?;
        let t = std::time::Instant::now();
        let ffn_wr = l.ffn_wr.as_ref().ok_or("a layer of experts without its residual gates")?;
        let (extra, na_i) = (if extra { sp.extra.ptr } else { 0 }, sp.cards.len() as i32);
        unsafe {
            for &(r0, n) in &blocks {
                let (r0_i, n_i) = (r0 as i32, n as i32);
                c.launch(
                    f.span_norm,
                    (n as u32, 1),
                    256,
                    0,
                    kargs!(sp.accs.ptr, na_i, extra, m.norm.ptr, eps, d.acc_norm.ptr, b.m16.ptr, r0_i, n_i, lat_i),
                )?;
                wmul(c, hfx, b, &m.mats[1], b.m16.ptr, d.ffn_out.ptr, n)?;
                c.launch(
                    f.wide_write,
                    ((n * nr * wt).div_ceil(256) as u32, 1),
                    256,
                    0,
                    kargs!(st_at(r0), d.ffn_out.ptr, row(&sp.sh, r0, dim), ffn_wr.write.ptr, ffn_wr.ret.ptr, cfg.max_forget, n_i, dim_i, nr_i),
                )?;
            }
        }
        if prof() {
            c.sync()?;
        }
        took(5, t);
    Ok(())
}

/// What a span of `n` rows took.
fn report(c: &Ctx, n: usize, t_all: std::time::Instant) -> Res<()> {
    if prof() {
        c.sync()?;
        let ms: Vec<f64> = SPAN_NS.iter().map(|v| v.swap(0, Ordering::Relaxed) as f64 / 1e6).collect();
        let cnt: Vec<u64> = SPAN_N.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
        let brought = BRING_NS.each_ref().map(|v| v.swap(0, Ordering::Relaxed) as f64 / 1e6);
        let card: Vec<u64> = CARD_NS.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
        let all = t_all.elapsed().as_secs_f64() * 1e3;
        tracing::info!(
            "mistral_large5 CUDA span ({n} tok, {all:.0} ms, {:.0} tok/s): queue routing {:.0} | experts {:.0} (processor {:.0}) | \
             mixers {:.0} | wait for experts {:.0} | tail {:.0} | brought {} experts, {} rows ({} kept); processor {} experts, {} rows; \
             all cards: own experts {:.0} ms, {} rows unpacked, {} off tiles; seats {:.0}, copies {:.0}, ends {:.0}; \
             bus {:.0}, repacking {:.0}, products {:.0}; launches {:.0} of {:.0}",
            1e3 * n as f64 / all,
            ms[0],
            ms[1],
            ms[2],
            ms[3],
            ms[4],
            ms[5],
            cnt[0],
            cnt[2],
            cnt[4],
            cnt[1],
            cnt[3],
            card[0] as f64 / 1e6,
            card[4],
            card[5],
            card[1] as f64 / 1e6,
            card[2] as f64 / 1e6,
            card[3] as f64 / 1e6,
            brought[0],
            brought[1],
            brought[2],
            brought[3],
            brought[4],
        );
        if stages() {
            let ms = STAGE_NS.iter().map(|v| v.swap(0, Ordering::Relaxed) as f64 / 1e6);
            tracing::info!("mistral_large5 CUDA span: {}", STAGES.iter().zip(ms).map(|(s, v)| format!("{s} {v:.0}")).collect::<Vec<_>>().join(" | "));
        }
    }
    Ok(())
}

/// The streams of the span's row `r0` on.
pub(super) fn streams_at(d: &Dev, cfg: &Cfg, r0: usize) -> u64 {
    d.span.as_ref().map_or(0, |s| s.streams.ptr + (r0 * cfg.num_residuals * cfg.dim * 4) as u64)
}
