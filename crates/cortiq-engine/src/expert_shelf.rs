//! Experts of a model that neither its cards nor the memory hold in full. The warmest of those without a place on a card lie on a
//! shelf of equal places in this process's memory; any other comes from the disk when it is asked for, past the page cache, to
//! the place of the coldest one. An expert is as warm as it was often asked for, a use of long ago counting less.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};

const PAGE: usize = 4096;
const NONE: u32 = u32::MAX;
/// Tokens after which a use counts half.
const HALF_LIFE: f32 = 60.0;
/// What the driver pins in one call, about: whole places, as one copy of the bus reads from one such piece only.
const PIECE: usize = 1 << 30;
/// The coldest places looked at for one that nobody uses.
const SPARE: usize = 4;
/// Tokens between two lines of the log.
const TELL: usize = 64;

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// A matrix of an expert: where it begins in the file, its bytes, where they lie in the expert's place.
#[derive(Clone, Copy, Default)]
struct Part {
    abs: usize,
    len: usize,
    at: usize,
}

/// A stretch of the file in whole pages, and where it goes in the memory.
#[derive(Clone, Copy)]
struct Block {
    place: u32,
    to: usize,
    abs: usize,
    len: usize,
    /// How many of them must be there: the file ends within the last page.
    want: usize,
}

/// Where a matrix lies in a place: each begins where it does in its first page, as direct reads want it.
fn lay_out(mats: [(usize, usize); 3]) -> ([Part; 3], usize) {
    let mut end = 0;
    let parts = mats.map(|(abs, len)| {
        let p = Part { abs, len, at: end + abs % PAGE };
        end = (p.at + len).next_multiple_of(PAGE);
        p
    });
    (parts, end)
}

struct Book {
    /// By place: whose it is, there or on the way.
    owner: Vec<u32>,
    /// By expert: its place, there or on the way.
    at: Vec<u32>,
    heat: Vec<f32>,
    step: f32,
    on_card: Vec<bool>,
    /// By expert: kept by `CMF_GLM_KEEP=fit`, so rare disk guests evict other guests before these.
    keep: Vec<bool>,
    /// By expert: a prompt that is being read still comes by its layer.
    due: Vec<bool>,
    /// The heat of the coldest one that has its place here alone.
    floor: f32,
    count: Count,
}

#[derive(Default)]
struct Count {
    tokens: usize,
    asked: u64,
    carded: u64,
    read: u64,
    back: u64,
    /// Read because somebody waited for it already; on its way when somebody came to wait for it.
    sudden: u64,
    chased: u64,
    waited: std::time::Duration,
}

#[derive(Default)]
struct Queue {
    /// Somebody waits for these; somebody will most likely ask for these soon; the first fill.
    urgent: VecDeque<Block>,
    ahead: VecDeque<Block>,
    lazy: VecDeque<Block>,
}

pub(crate) struct Shelf {
    base: *mut u8,
    bytes: usize,
    /// Bytes of a place.
    size: usize,
    experts: Vec<[Part; 3]>,
    /// By expert: its place once it is there.
    here: Vec<AtomicU32>,
    /// By place: how many use what is in it; blocks still on their way and one more, 0 once it is through.
    lent: Vec<AtomicU32>,
    left: Vec<AtomicU32>,
    book: Mutex<Book>,
    queue: Mutex<Queue>,
    work: Condvar,
    came: Mutex<()>,
    news: Condvar,
    /// Bytes of a piece the driver pins, and which of them it has: the cards read those by themselves.
    piece: usize,
    pinned: Vec<AtomicBool>,
    unpin: std::sync::OnceLock<fn(*mut u8)>,
    stop: AtomicBool,
    block: usize,
    files: (Option<std::fs::File>, std::fs::File),
}

// SAFETY: a place's bytes are written by the threads that read its blocks before `here` names it, and only read while it is lent.
unsafe impl Send for Shelf {}
unsafe impl Sync for Shelf {}

/// A place for an expert a card gives up, for whoever writes its bytes there. Whoever asks for the expert meanwhile waits for them;
/// let go before [`Self::landed`], it is nobody's again.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct Room {
    loan: Loan,
    landed: bool,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl Room {
    /// Where matrix `j` goes, and its bytes.
    pub(crate) fn matrix(&self, j: usize) -> (*mut u8, usize) {
        let (s, m) = (&self.loan.shelf, self.loan.shelf.experts[self.loan.expert as usize][j]);
        // SAFETY: inside the expert's place.
        (unsafe { s.base.add(self.loan.place as usize * s.size + m.at) }, m.len)
    }

    /// Whether the cards write there by themselves.
    pub(crate) fn pinned(&self) -> bool {
        self.loan.shelf.pinned(self.loan.place as usize)
    }

    /// All its bytes are there.
    pub(crate) fn landed(mut self) {
        self.loan.shelf.here[self.loan.expert as usize].store(self.loan.place, Ordering::SeqCst);
        self.landed = true;
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        let (s, p) = (&self.loan.shelf, self.loan.place as usize);
        if !self.landed {
            let mut b = s.book();
            (b.owner[p], b.at[self.loan.expert as usize]) = (NONE, NONE);
        }
        s.left[p].store(0, Ordering::SeqCst);
        let _g = s.came.lock().unwrap();
        s.news.notify_all();
    }
}

/// An expert somebody uses: its place stays its own meanwhile. It may still be on its way.
pub(crate) struct Loan {
    shelf: Arc<Shelf>,
    expert: u32,
    place: u32,
}

impl Drop for Loan {
    fn drop(&mut self) {
        self.shelf.lent[self.place as usize].fetch_sub(1, Ordering::SeqCst);
    }
}

impl Loan {
    /// Whether it is there; an error when the disk did not give it.
    fn there(&self) -> Result<bool, String> {
        if self.shelf.here[self.expert as usize].load(Ordering::SeqCst) == self.place {
            return Ok(true);
        }
        if self.shelf.left[self.place as usize].load(Ordering::SeqCst) == 0 && self.shelf.here[self.expert as usize].load(Ordering::SeqCst) != self.place {
            return Err("an expert did not come from the disk".into());
        }
        Ok(false)
    }
}

impl Shelf {
    /// Room for experts whose matrices (offset, bytes) are `mats`, `budget` bytes of it; `heat`: how warm each is, `on_card`: who
    /// needs no place for now. The warmest of the others start on their way, but for `spare` places. None: not a machine for it.
    pub(crate) fn new(path: &std::path::Path, mats: &[[(usize, usize); 3]], heat: Vec<f32>, on_card: Vec<bool>, budget: u64, spare: usize) -> Option<Arc<Self>> {
        let laid: Vec<([Part; 3], usize)> = mats.iter().map(|&m| lay_out(m)).collect();
        let size = laid.iter().map(|l| l.1).max().filter(|&s| s > 0)?;
        let n = ((budget / size as u64) as usize).min(mats.len());
        if n == 0 {
            return None;
        }
        let bytes = n * size;
        let piece = (PIECE / size).max(1) * size;
        let plain = std::fs::File::open(path).ok()?;
        let base = map(bytes)?;
        let zeros = |n: usize| (0..n).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
        let shelf = Arc::new(Self {
            base,
            bytes,
            size,
            here: mats.iter().map(|_| AtomicU32::new(NONE)).collect(),
            lent: zeros(n),
            left: zeros(n),
            book: Mutex::new(Book { owner: vec![NONE; n], at: vec![NONE; mats.len()], heat, step: 1.0, on_card, keep: vec![false; mats.len()], due: vec![false; mats.len()], floor: 0.0, count: Count::default() }),
            experts: laid.into_iter().map(|l| l.0).collect(),
            queue: Mutex::default(),
            work: Condvar::new(),
            came: Mutex::new(()),
            news: Condvar::new(),
            piece,
            pinned: (0..bytes.div_ceil(piece)).map(|_| AtomicBool::new(false)).collect(),
            unpin: std::sync::OnceLock::new(),
            stop: AtomicBool::new(false),
            block: (env("CMF_SHELF_BLOCK_KB", 1024) << 10).next_multiple_of(PAGE),
            files: (direct(path), plain),
        });
        shelf.first_fill(spare);
        for _ in 0..env("CMF_SHELF_THREADS", 16).clamp(1, 64) {
            let s = shelf.clone();
            std::thread::Builder::new().name("shelf-read".into()).spawn(move || s.serve()).ok()?;
        }
        Some(shelf)
    }

    /// The warmest without a place on a card, in the file's order.
    fn first_fill(&self, spare: usize) {
        let mut b = self.book();
        let mut first: Vec<usize> = (0..self.experts.len()).filter(|&e| !b.on_card[e] && self.experts[e][0].len > 0).collect();
        first.sort_by(|&x, &y| b.heat[y].total_cmp(&b.heat[x]).then(x.cmp(&y)));
        first.truncate(b.owner.len().saturating_sub(spare));
        first.sort_by_key(|&e| self.experts[e][0].abs);
        let mut q = self.queue.lock().unwrap();
        for (p, &e) in first.iter().enumerate() {
            (b.owner[p], b.at[e]) = (e as u32, p as u32);
            let blocks = self.blocks(e, p);
            self.left[p].store(blocks.len() as u32 + 1, Ordering::SeqCst);
            q.lazy.extend(blocks);
        }
    }

    fn book(&self) -> MutexGuard<'_, Book> {
        self.book.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// By expert: whether it has a place here, or will have once it is read.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn holds(&self) -> Vec<bool> {
        self.book().at.iter().map(|&p| p != NONE).collect()
    }

    pub(crate) fn places(&self) -> usize {
        self.lent.len()
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// The first places are still being read.
    pub(crate) fn filling(&self) -> bool {
        !self.queue.lock().unwrap().lazy.is_empty()
    }

    fn blocks(&self, e: usize, p: usize) -> Vec<Block> {
        let mut out = Vec::new();
        for m in self.experts[e].iter().filter(|m| m.len > 0) {
            let skip = m.abs % PAGE;
            let (from, to, want) = (m.abs - skip, p * self.size + m.at - skip, skip + m.len);
            for at in (0..want).step_by(self.block) {
                let want = (want - at).min(self.block);
                out.push(Block { place: p as u32, to: to + at, abs: from + at, len: want.next_multiple_of(PAGE), want });
            }
        }
        out
    }

    /// The matrix `j` of expert `e`, whoever holds a loan of it.
    fn matrix(&self, e: usize, p: usize, j: usize) -> &[u8] {
        let m = self.experts[e][j];
        // SAFETY: inside the expert's place, written in full before `here` named it; it stays while it is lent.
        unsafe { std::slice::from_raw_parts(self.base.add(p * self.size + m.at), m.len) }
    }

    /// Whether the cards read an expert at `p` by themselves.
    fn pinned(&self, p: usize) -> bool {
        self.pinned[p * self.size / self.piece].load(Ordering::Acquire)
    }

    /// Expert `e` if it is there.
    pub(crate) fn lend(self: &Arc<Self>, e: usize) -> Option<Loan> {
        let p = self.here[e].load(Ordering::SeqCst);
        if p == NONE {
            return None;
        }
        self.lent[p as usize].fetch_add(1, Ordering::SeqCst);
        let loan = Loan { shelf: self.clone(), expert: e as u32, place: p };
        // whoever takes the place away first says so and then looks for loans
        (self.here[e].load(Ordering::SeqCst) == p).then_some(loan)
    }

    /// Expert `e`, from the disk when it is not there: on its way from now on, when somebody waits for it (`now`) ahead of all
    /// others. None: every place is in use; or nobody waits for it, and a card has it.
    pub(crate) fn fetch(self: &Arc<Self>, e: usize, now: bool) -> Option<Loan> {
        let mut b = self.book();
        if !now && b.on_card[e] {
            return None;
        }
        let mut p = b.at[e];
        if p == NONE {
            p = self.clear(&mut b)? as u32;
            (b.owner[p as usize], b.at[e]) = (e as u32, p);
            b.count.read += 1;
            b.count.sudden += u64::from(now);
            let blocks = self.blocks(e, p as usize);
            self.left[p as usize].store(blocks.len() as u32 + 1, Ordering::SeqCst);
            self.lent[p as usize].fetch_add(1, Ordering::SeqCst);
            let mut q = self.queue.lock().unwrap();
            if now { &mut q.urgent } else { &mut q.ahead }.extend(blocks);
            drop(q);
            self.work.notify_all();
        } else {
            self.lent[p as usize].fetch_add(1, Ordering::SeqCst);
            if self.here[e].load(Ordering::SeqCst) == NONE {
                b.count.chased += u64::from(now);
                let mut q = self.queue.lock().unwrap();
                let mut mine = VecDeque::new();
                let Queue { ahead, lazy, .. } = &mut *q;
                for from in [ahead, lazy] {
                    let (its, others) = std::mem::take(from).into_iter().partition::<VecDeque<_>, _>(|x| x.place == p);
                    *from = others;
                    mine.extend(its);
                }
                if now { &mut q.urgent } else { &mut q.ahead }.extend(mine);
            }
        }
        Some(Loan { shelf: self.clone(), expert: e as u32, place: p })
    }

    /// Room for expert `e`, which a card gives up and which is not here: the place of one a card has too, or of the coldest. None:
    /// it is on its way from the disk, every place is in use, or the first ones are still being read.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn take_back(self: &Arc<Self>, e: usize) -> Option<Room> {
        if self.filling() {
            return None;
        }
        let mut b = self.book();
        if b.at[e] != NONE {
            return None;
        }
        let p = self.clear(&mut b)?;
        (b.owner[p], b.at[e]) = (e as u32, p as u32);
        b.count.back += 1;
        self.left[p].store(1, Ordering::SeqCst);
        self.lent[p].fetch_add(1, Ordering::SeqCst);
        Some(Room { loan: Loan { shelf: self.clone(), expert: e as u32, place: p as u32 }, landed: false })
    }

    /// A place for somebody else: a free one, that of an expert a card has too, or that of the coldest, of those not kept by
    /// `Keep::Fit` and those a prompt still comes by the last.
    fn clear(&self, b: &mut Book) -> Option<usize> {
        let mut found: Vec<((bool, bool, bool, f32), usize)> = Vec::new();
        for (p, &o) in b.owner.iter().enumerate() {
            if self.lent[p].load(Ordering::SeqCst) > 0 || self.left[p].load(Ordering::SeqCst) > 0 {
                continue;
            }
            if o == NONE {
                return Some(p);
            }
            let worth = (!b.on_card[o as usize], b.keep[o as usize], b.due[o as usize], b.heat[o as usize]);
            // a few of the coldest, in case one is lent just now
            let at = found.partition_point(|f| f.0 <= worth);
            if at < SPARE {
                found.insert(at, (worth, p));
                found.truncate(SPARE);
            }
        }
        for (_, p) in found {
            let old = b.owner[p] as usize;
            self.here[old].store(NONE, Ordering::SeqCst);
            if self.lent[p].load(Ordering::SeqCst) > 0 {
                self.here[old].store(p as u32, Ordering::SeqCst);
                continue;
            }
            (b.owner[p], b.at[old]) = (NONE, NONE);
            return Some(p);
        }
        // the first fill is still going on: the place of the last one in its line, whom nobody has begun to read
        let mut q = self.queue.lock().unwrap();
        let p = q.lazy.back()?.place;
        let begun = q.lazy.iter().rev().take_while(|x| x.place == p).count() as u32 + 1 != self.left[p as usize].load(Ordering::SeqCst);
        if begun || self.lent[p as usize].load(Ordering::SeqCst) > 0 {
            return None;
        }
        while q.lazy.back().is_some_and(|x| x.place == p) {
            q.lazy.pop_back();
        }
        let old = std::mem::replace(&mut b.owner[p as usize], NONE);
        b.at[old as usize] = NONE;
        Some(p as usize)
    }

    /// Waits until one of `loans` or more are there, and says which by their numbers.
    pub(crate) fn arrived(&self, loans: &[&Loan]) -> Result<Vec<usize>, String> {
        let look = || -> Result<Vec<usize>, String> {
            let mut v = Vec::new();
            for (i, l) in loans.iter().enumerate() {
                if l.there()? {
                    v.push(i);
                }
            }
            Ok(v)
        };
        let v = look()?;
        if !v.is_empty() || loans.is_empty() {
            return Ok(v);
        }
        let t = std::time::Instant::now();
        let mut g = self.came.lock().unwrap();
        loop {
            let v = look()?;
            if !v.is_empty() {
                drop(g);
                self.book().count.waited += t.elapsed();
                return Ok(v);
            }
            if self.stop.load(Ordering::Relaxed) {
                return Err("the model is gone".into());
            }
            g = self.news.wait_timeout(g, std::time::Duration::from_millis(200)).unwrap().0;
        }
    }

    /// Expert `e` is asked for `uses` times in this step.
    pub(crate) fn ask(&self, e: usize, uses: f32) {
        let mut b = self.book();
        b.heat[e] += b.step * uses;
        b.count.asked += 1;
        b.count.carded += u64::from(b.on_card[e]);
    }

    /// A prompt that is being read will still come by `experts`, or not any more: most of a layer's are asked for by it, so the
    /// layers behind it give their places up first.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn due(&self, experts: std::ops::Range<usize>, on: bool) {
        self.book().due[experts].fill(on);
    }

    /// Marks the experts kept by `CMF_GLM_KEEP=fit` so rare disk guests do not evict them.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn protect(&self, stays: &[bool]) {
        let mut b = self.book();
        if b.keep.len() == stays.len() {
            b.keep.copy_from_slice(stays);
        }
    }

    /// Expert `e` has a place on a card from now on, or has lost it.
    pub(crate) fn on_card(&self, e: usize, on: bool) {
        self.book().on_card[e] = on;
    }

    /// A card may give expert `e` up: it is here as well, or (if not kept) colder than everybody who is here alone.
    pub(crate) fn spares(&self, e: usize) -> bool {
        let b = self.book();
        self.here[e].load(Ordering::SeqCst) != NONE || (!b.keep[e] && b.heat[e] < b.floor)
    }

    /// After a step of `tokens` tokens.
    pub(crate) fn turn(&self, tokens: usize) {
        let mut b = self.book();
        b.step *= 0.5f32.powf(-(tokens as f32) / HALF_LIFE);
        if b.step > 1e15 {
            let down = 1.0 / b.step;
            b.heat.iter_mut().for_each(|h| *h *= down);
            b.step = 1.0;
        }
        let alone = b.owner.iter().filter(|&&o| o != NONE && !b.on_card[o as usize]).map(|&o| b.heat[o as usize]);
        b.floor = alone.fold(f32::INFINITY, f32::min);
        if b.floor == f32::INFINITY {
            b.floor = 0.0;
        }
        b.count.tokens += tokens;
        if b.count.tokens >= TELL {
            let c = std::mem::take(&mut b.count);
            let (n, share) = (c.tokens as f64, |x: u64| x as f64 / c.asked.max(1) as f64 * 100.0);
            tracing::info!(
                "experts, over {} tokens: {:.1} % of {:.0} a token on the cards, {:.1} a token read from the disk ({:.2} GB), {:.1} of them nobody saw coming and {:.1} still on their way when asked for, waited for {:.0} ms a token; {:.1} a token back from the cards",
                c.tokens,
                share(c.carded),
                c.asked as f64 / n,
                c.read as f64 / n,
                c.read as f64 / n * self.size as f64 / 1e9,
                c.sudden as f64 / n,
                c.chased as f64 / n,
                c.waited.as_secs_f64() * 1e3 / n,
                c.back as f64 / n
            );
        }
    }

    /// Whom a place waits for, until the shelf is let go.
    fn serve(&self) {
        loop {
            let next = {
                let mut q = self.queue.lock().unwrap();
                loop {
                    if self.stop.load(Ordering::Relaxed) {
                        return;
                    }
                    if let Some(b) = q.urgent.pop_front().or_else(|| q.ahead.pop_front()).or_else(|| q.lazy.pop_front()) {
                        break b;
                    }
                    q = self.work.wait_timeout(q, std::time::Duration::from_millis(500)).unwrap().0;
                }
            };
            let p = next.place as usize;
            // SAFETY: a piece of a place nobody reads before its last block is there, and of this block alone.
            let buf = unsafe { std::slice::from_raw_parts_mut(self.base.add(next.to), next.len) };
            let ok = crate::nemochonk_host::read_span(self.files.0.as_ref(), &self.files.1, buf, next.abs, next.want);
            if !ok {
                tracing::error!("{} bytes at {} of the model's file cannot be read", next.want, next.abs);
                let mut b = self.book();
                // whoever waits is told by the missing name; the place is free once its other blocks are through
                let o = std::mem::replace(&mut b.owner[p], NONE);
                if o != NONE {
                    b.at[o as usize] = NONE;
                }
            }
            // one more than the blocks: the thread with the last of them names the place, and then says that it is through
            if self.left[p].fetch_sub(1, Ordering::SeqCst) == 2 {
                let o = self.book().owner[p];
                if o != NONE {
                    self.here[o as usize].store(p as u32, Ordering::SeqCst);
                }
                self.left[p].store(0, Ordering::SeqCst);
                let _g = self.came.lock().unwrap();
                self.news.notify_all();
            }
        }
    }

    /// Pins the shelf for the cards, piece after piece, in the background, as `nemochonk_host::pin_experts`; `may`: whether up to
    /// that many bytes of so many.
    #[cfg_attr(not(all(target_os = "linux", feature = "cuda")), allow(dead_code))]
    pub(crate) fn pin(
        self: &Arc<Self>,
        pin: impl Fn(*mut u8, usize) -> bool + Send + 'static,
        unpin: fn(*mut u8),
        may: impl Fn(usize, usize) -> bool + Send + 'static,
    ) {
        let _ = self.unpin.set(unpin);
        let s = self.clone();
        let run = move || {
            let t = std::time::Instant::now();
            let mut done = 0;
            for i in 0..s.pinned.len() {
                let at = i * s.piece;
                let len = s.piece.min(s.bytes - at);
                // wait for active direct reads in this piece to finish before registering pages
                let (p0, p1) = (at / s.size, (at + len).div_ceil(s.size).min(s.left.len()));
                while !s.stop.load(Ordering::Relaxed) && s.left[p0..p1].iter().any(|l| l.load(Ordering::Acquire) > 0) {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                if s.stop.load(Ordering::Relaxed) || !may(at + len, s.bytes) {
                    break;
                }
                let mut ok = false;
                for attempt in 0..3 {
                    // SAFETY: inside the mapping, whole pages.
                    if pin(unsafe { s.base.add(at) }, len) {
                        ok = true;
                        break;
                    }
                    if attempt < 2 && !s.stop.load(Ordering::Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(500));
                    }
                }
                if !ok {
                    break;
                }
                s.pinned[i].store(true, Ordering::Release);
                done += len;
            }
            tracing::info!("{:.1} of {:.1} GB of the experts' shelf pinned for the cards in {:.0} s", done as f64 / 1e9, s.bytes as f64 / 1e9, t.elapsed().as_secs_f64());
        };
        let _ = std::thread::Builder::new().name("shelf-pin".into()).spawn(run);
    }
}

impl Drop for Shelf {
    fn drop(&mut self) {
        if let Some(unpin) = self.unpin.get() {
            for i in (0..self.pinned.len()).filter(|&i| self.pinned[i].load(Ordering::Acquire)) {
                // SAFETY: inside the mapping.
                unpin(unsafe { self.base.add(i * self.piece) });
            }
        }
        // SAFETY: the mapping `new` made; no loan outlives the last `Arc`.
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.base.cast(), self.bytes)
        };
    }
}

/// Memory of its own for the shelf, untouched yet.
#[cfg(unix)]
fn map(bytes: usize) -> Option<*mut u8> {
    #[cfg(target_os = "linux")]
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
    #[cfg(not(target_os = "linux"))]
    let flags = libc::MAP_PRIVATE | libc::MAP_ANON;
    // SAFETY: a fresh anonymous mapping, checked below, unmapped by `Shelf`'s drop.
    let base = unsafe { libc::mmap(std::ptr::null_mut(), bytes, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
    if base == libc::MAP_FAILED {
        return None;
    }
    // SAFETY: the whole mapping just made; a refusal leaves small pages.
    #[cfg(target_os = "linux")]
    unsafe {
        libc::madvise(base, bytes, libc::MADV_HUGEPAGE)
    };
    Some(base.cast())
}

#[cfg(not(unix))]
fn map(_: usize) -> Option<*mut u8> {
    None
}

#[cfg(target_os = "linux")]
fn direct(path: &std::path::Path) -> Option<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path).ok()
}

#[cfg(not(target_os = "linux"))]
fn direct(_: &std::path::Path) -> Option<std::fs::File> {
    None
}

/// The shelf of a model, and by the tensors' numbers in its file whose matrix each is.
pub(crate) struct Kept {
    uid: u64,
    pub(crate) shelf: Arc<Shelf>,
    of: Vec<u32>,
}

impl Kept {
    /// The expert and which of its matrices tensor `idx` is.
    pub(crate) fn expert(&self, idx: usize) -> Option<(usize, usize)> {
        self.of.get(idx).filter(|&&x| x != NONE).map(|&x| ((x / 3) as usize, (x % 3) as usize))
    }
}

static SHELF: RwLock<Option<Arc<Kept>>> = RwLock::new(None);

/// The shelf of the model `uid`.
pub(crate) fn of(uid: u64) -> Option<Arc<Kept>> {
    SHELF.read().unwrap().as_ref().filter(|k| k.uid == uid).cloned()
}

/// A shelf's first places are still being read: answers are slower than they will be.
pub(crate) fn filling() -> bool {
    SHELF.read().unwrap().as_ref().is_some_and(|k| k.shelf.filling())
}

/// Lets go of the shelf of the model `uid`.
pub(crate) fn release(uid: u64) {
    let mut g = SHELF.write().unwrap();
    if g.as_ref().is_some_and(|k| k.uid == uid)
        && let Some(k) = g.take()
    {
        k.shelf.stop.store(true, Ordering::Relaxed);
        k.shelf.work.notify_all();
    }
}

/// A shelf of `budget` bytes for the experts of `model`: their matrices' numbers, how warm they are, whether a card has them;
/// `spare` places stay free at first.
pub(crate) fn set_up(model: &cortiq_core::CmfModel, experts: &[[usize; 3]], heat: Vec<f32>, on_card: Vec<bool>, budget: u64, spare: usize) -> Option<Arc<Kept>> {
    let mut of = vec![NONE; model.tensors.len()];
    let mut mats = Vec::with_capacity(experts.len());
    for (e, ids) in experts.iter().enumerate() {
        let mut m = [(0, 0); 3];
        // one the file does not have has nothing to lie anywhere
        for (j, &idx) in ids.iter().enumerate().filter(|i| *i.1 != usize::MAX) {
            let t = model.tensors.get(idx)?;
            m[j] = (model.entry_abs_offset(t)?, t.nbytes as usize);
            of[idx] = (e * 3 + j) as u32;
        }
        mats.push(m);
    }
    let shelf = Shelf::new(&model.path, &mats, heat, on_card, budget, spare)?;
    let kept = Arc::new(Kept { uid: model.uid(), shelf, of });
    *SHELF.write().unwrap() = Some(kept.clone());
    Some(kept)
}

/// The bytes of a tensor's matrix out of a loan of its expert.
pub(crate) fn bytes(loan: &Loan, j: usize) -> &[u8] {
    loan.shelf.matrix(loan.expert as usize, loan.place as usize, j)
}

pub(crate) fn seen_by_cards(loan: &Loan) -> bool {
    loan.shelf.pinned(loan.place as usize)
}

pub(crate) fn whose(loan: &Loan) -> usize {
    loan.expert as usize
}

/// `CMF_GLM_KEEP`: the experts the routers choose among. A file larger than cards and memory waits for the disk at every token;
/// without the coldest of its experts, by the profile, it does not.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Keep {
    /// `fit`: those the cards and the memory hold.
    Fit,
    /// `card`: as many as have a place on the cards, the warmest, so that the processor and the bus have little to do.
    Card,
    /// `N`: these and the next warmest, N in all.
    Most(usize),
}

/// Places the shelf keeps free for experts that change places with the cards', so that nobody goes to the disk for it.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const FREE: usize = 64;

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl Keep {
    pub(crate) fn asked() -> Result<Option<Self>, String> {
        match std::env::var("CMF_GLM_KEEP").as_deref().map(str::trim) {
            Err(_) | Ok("" | "all") => Ok(None),
            Ok("fit") => Ok(Some(Self::Fit)),
            Ok("card") => Ok(Some(Self::Card)),
            Ok(n) => n.parse().map(|n| Some(Self::Most(n))).map_err(|_| format!("CMF_GLM_KEEP={n}: card, fit, all or a number of experts")),
        }
    }
}

/// Who stays of experts with these `heat`s, `each` a layer, of whom `home` have a place on a card or in the memory. An error when
/// a layer keeps fewer than twice the `k` its router chooses.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn stay(keep: Keep, heat: &[f32], home: &[bool], each: usize, k: usize) -> Result<Vec<bool>, String> {
    let mut stays = home.to_vec();
    if let Keep::Most(n) = keep {
        let mut by: Vec<usize> = (0..heat.len()).collect();
        by.sort_by(|&a, &b| home[b].cmp(&home[a]).then(heat[b].total_cmp(&heat[a])).then(a.cmp(&b)));
        stays = vec![false; heat.len()];
        by.iter().take(n).for_each(|&e| stays[e] = true);
    }
    match stays.chunks(each).position(|l| l.iter().filter(|&&s| s).count() < 2 * k) {
        Some(l) => Err(format!("CMF_GLM_KEEP leaves layer {l} of those with experts fewer than {}", 2 * k)),
        None => Ok(stays),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_routers_keep_the_warmest() {
        // two layers of eight; the first three of each at home
        let heat: Vec<f32> = (0..16).map(|e| if e < 8 { 80.0 - e as f32 } else { 20.0 - e as f32 }).collect();
        let home: Vec<bool> = (0..16).map(|e| e % 8 < 3).collect();
        assert_eq!(stay(Keep::Fit, &heat, &home, 8, 1).unwrap(), home);
        let more = stay(Keep::Most(8), &heat, &home, 8, 1).unwrap();
        assert_eq!(more.iter().filter(|&&s| s).count(), 8);
        assert!(more[3] && more[4] && !more[11], "the next ones by warmth");
        assert!(stay(Keep::Fit, &heat, &home, 8, 2).is_err(), "a layer needs four");
    }

    /// A size given by hand leaves the machine what it needs: the server that stood still with 136 GB gets 129.
    #[test]
    fn a_shelf_leaves_the_machine_its_memory() {
        let most = crate::nemochonk_host::most_pinned(188_774 << 20, 149_811 << 20);
        assert!((129_000_000_000..130_000_000_000).contains(&most), "{most}");
        assert_eq!(crate::nemochonk_host::most_pinned(1 << 40, 900 << 30), 874 << 30);
        assert_eq!(crate::nemochonk_host::most_pinned(64 << 30, 4 << 30), 0);
    }

    /// A store a little too large to be pinned whole keeps most of it pinned; a machine short of memory pins no more of it.
    #[test]
    fn a_large_store_is_pinned_as_far_as_it_goes() {
        let may = |ends: u64, all: u64, avail: u64| crate::nemochonk_host::may_pin(ends << 30, all << 30, 176 << 30, || avail << 30);
        assert!(may(130, 130, 0) && may(132, 132, 0));
        assert!(may(1, 135, 35) && may(132, 135, 35) && !may(133, 135, 35));
        assert!(!may(1, 135, 20));
        assert!(!crate::nemochonk_host::may_pin(1, 1, 0, || u64::MAX));
    }

    /// A file of `n` experts, matrix `j` of expert `e` full of its own number, and where they are.
    fn file(name: &str, n: usize) -> (std::path::PathBuf, Vec<[(usize, usize); 3]>) {
        let path = std::env::temp_dir().join(format!("shelf_{}_{name}", std::process::id()));
        let (mut all, mut mats) = (vec![0xEEu8; 777], Vec::new());
        for e in 0..n {
            mats.push([0, 1, 2].map(|j| {
                let len = 9000 + 1000 * j;
                let at = all.len();
                all.extend((0..len).map(|i| (e * 3 + j + i / 512) as u8));
                (at, len)
            }));
        }
        std::fs::write(&path, all).unwrap();
        (path, mats)
    }

    fn right(l: &Loan) {
        let e = whose(l);
        for j in 0..3 {
            let b = bytes(l, j);
            assert_eq!(b.len(), 9000 + 1000 * j);
            assert!(b.iter().enumerate().all(|(i, &v)| v == (e * 3 + j + i / 512) as u8), "expert {e}, matrix {j}");
        }
    }

    fn get(s: &Arc<Shelf>, e: usize) -> Loan {
        let l = s.fetch(e, true).unwrap();
        while s.arrived(&[&l]).unwrap().is_empty() {}
        l
    }

    #[test]
    fn the_coldest_goes_and_what_is_lent_stays() {
        let (path, mats) = file("coldest", 8);
        let heat = vec![8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        // the first two have a place on a card, three places here: 2, 3 and 4 begin
        let size = lay_out(mats[0]).1.max(mats.iter().map(|&m| lay_out(m).1).max().unwrap());
        let s = Shelf::new(&path, &mats, heat, (0..8).map(|e| e < 2).collect(), 3 * size as u64, 0).unwrap();
        for e in 2..5 {
            right(&get(&s, e));
        }
        assert!(s.lend(5).is_none() && s.lend(0).is_none());
        let kept = get(&s, 4);
        // the coldest is lent: the next one goes
        right(&get(&s, 5));
        right(&kept);
        assert!(s.lend(3).is_none() && s.lend(2).is_some());
        drop(kept);
        // whom a card has goes before anybody
        s.on_card(2, true);
        right(&get(&s, 3));
        assert!(s.lend(2).is_none() && s.lend(4).is_some() && s.lend(5).is_some());
        // uses make warm, and age makes them count less
        s.ask(5, 4.0);
        s.turn(1);
        right(&get(&s, 7));
        assert!(s.lend(4).is_none() && s.lend(5).is_some());
        // all three in use: no room
        let all: Vec<_> = [3, 5, 7].map(|e| s.lend(e).unwrap()).into();
        assert!(s.fetch(6, true).is_none());
        drop(all);
        s.stop.store(true, Ordering::Relaxed);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn what_a_card_gives_back_has_a_place() {
        let (path, mats) = file("back", 6);
        let size = mats.iter().map(|&m| lay_out(m).1).max().unwrap();
        // 0 and 1 are on a card, 2, 3 and 4 here
        let s = Shelf::new(&path, &mats, vec![6.0, 5.0, 4.0, 3.0, 2.0, 1.0], (0..6).map(|e| e < 2).collect(), 3 * size as u64, 0).unwrap();
        while s.filling() || (2..5).any(|e| s.lend(e).is_none()) {
            std::thread::yield_now();
        }
        s.turn(1);
        assert!(!s.spares(0) && s.spares(2));
        // 2 goes to the card in the place of 0, for which the coldest goes
        s.on_card(2, true);
        s.on_card(0, false);
        let room = s.take_back(0).unwrap();
        assert!(s.lend(2).is_none() && s.lend(3).is_some() && s.lend(4).is_some(), "the one the card has goes first");
        assert!(s.lend(0).is_none() && s.take_back(0).is_none());
        // whoever asks for it meanwhile waits, and reads nothing from the disk
        let asked = s.fetch(0, true).unwrap();
        assert!(!asked.there().unwrap());
        let whole = std::fs::read(&path).unwrap();
        for j in 0..3 {
            let ((to, n), (abs, len)) = (room.matrix(j), mats[0][j]);
            assert_eq!(n, len);
            // SAFETY: the room is this test's.
            unsafe { std::slice::from_raw_parts_mut(to, n) }.copy_from_slice(&whole[abs..abs + len]);
        }
        room.landed();
        assert_eq!(s.arrived(&[&asked]).unwrap(), [0]);
        right(&asked);
        // one that never lands is nobody's again, and whoever waits is told
        s.on_card(1, false);
        let room = s.take_back(1).unwrap();
        let asked = s.fetch(1, true).unwrap();
        drop(room);
        assert!(s.arrived(&[&asked]).is_err());
        drop(asked);
        right(&get(&s, 1));
        // while a prompt is read, the layers behind it go first, whoever is colder
        let left: Vec<usize> = (0..6).filter(|&e| s.lend(e).is_some()).collect();
        let coldest = *left.iter().max().unwrap();
        s.due(coldest..coldest + 1, true);
        let new = (0..6).find(|e| !left.contains(e)).unwrap();
        right(&get(&s, new));
        assert!(s.lend(coldest).is_some());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn many_at_once_read_what_is_theirs() {
        let (path, mats) = file("many", 40);
        let size = mats.iter().map(|&m| lay_out(m).1).max().unwrap();
        let s = Shelf::new(&path, &mats, vec![1.0; 40], vec![false; 40], 20 * size as u64, 0).unwrap();
        std::thread::scope(|t| {
            for k in 0..4usize {
                let s = &s;
                t.spawn(move || {
                    let mut x = 7 + k * 13;
                    for i in 0..400 {
                        x = (x * 1103515245 + 12345) % (1 << 31);
                        let e = x / 7 % 40;
                        if k == 3 {
                            // a reader that takes only what is there, as the thread that brings experts to a card
                            if let Some(l) = s.lend(e) {
                                right(&l);
                            }
                            continue;
                        }
                        let loans: Vec<_> = (0..3).filter_map(|j| s.fetch((e + j * 11) % 40, j != 1)).collect();
                        let mut left: Vec<&Loan> = loans.iter().collect();
                        while !left.is_empty() {
                            for i in s.arrived(&left).unwrap().into_iter().rev() {
                                right(left.remove(i));
                            }
                        }
                        s.ask(e, 1.0);
                        if i % 10 == 0 {
                            s.turn(1);
                        }
                    }
                });
            }
        });
        s.stop.store(true, Ordering::Relaxed);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_file_that_ends_too_early_is_an_error() {
        let (path, mut mats) = file("short", 3);
        mats[2][2].1 += 100_000;
        let size = mats.iter().map(|&m| lay_out(m).1).max().unwrap();
        let s = Shelf::new(&path, &mats, vec![1.0; 3], vec![false, false, true], 2 * size as u64, 0).unwrap();
        right(&get(&s, 0));
        let l = s.fetch(2, true).unwrap();
        assert!(loop {
            match s.arrived(&[&l]) {
                Err(_) => break true,
                Ok(v) if !v.is_empty() => break false,
                Ok(_) => {}
            }
        });
        drop(l);
        right(&get(&s, 1));
        s.stop.store(true, Ordering::Relaxed);
        let _ = std::fs::remove_file(path);
    }
}
