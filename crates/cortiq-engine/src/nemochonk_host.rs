//! NemoChonk's routed experts on the host, shared by the CUDA and the wgpu (Vulkan) paths: the thread pool that computes
//! the experts a card does not hold, the exact q4tp rows over all its threads, and the routing profile that tells a card
//! which experts to take first.

#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

use crate::expert_shelf::{self, Kept, Loan};
use crate::nemochonk::{Cfg, MoeLayer, clamped_relu2};
use crate::pool::Pool;
use cortiq_core::CmfModel;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

pub(crate) fn nc_profile_load_path(model_path: &std::path::Path) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("CMF_NC_PROFILE") {
        let p = p.trim();
        if p.is_empty() || p == "0" {
            return None;
        }
        return Some(std::path::PathBuf::from(p));
    }
    let mut auto = model_path.as_os_str().to_os_string();
    auto.push(".nc_profile");
    let pb = std::path::PathBuf::from(auto);
    pb.exists().then_some(pb)
}

pub(crate) fn load_nc_profile(path: &std::path::Path, n_layers: usize, n_experts: usize) -> Option<Vec<Vec<u64>>> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut counts = vec![vec![0u64; n_experts]; n_layers];
    let mut total = 0u64;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let (Some(li_s), Some(e_s), Some(c_s)) = (it.next(), it.next(), it.next()) else { continue };
        let (Ok(li), Ok(e), Ok(cnt)) = (li_s.parse::<usize>(), e_s.parse::<usize>(), c_s.parse::<u64>()) else { continue };
        if li < n_layers && e < n_experts && cnt > 0 {
            counts[li][e] = counts[li][e].saturating_add(cnt);
            total = total.saturating_add(cnt);
        }
    }
    if total == 0 {
        None
    } else {
        tracing::info!("mistral_large5: loaded routing profile {} ({total} picks)", path.display());
        Some(counts)
    }
}

pub(crate) fn host_pool() -> &'static Pool {
    static P: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        // From 40 threads on, a worker for every core but the caller's: on a G4 (48 threads, 24 cores) 23 workers took
        // a step from 43.8 to 33.2 ms (the same answers), 47 lost to both. Below that ten at most: the 4x V100 server
        // (28 threads) went down once with 14, cause unknown.
        let auto = if n >= 40 {
            n / 2 - 1
        } else if n >= 16 {
            10.min(n / 2)
        } else {
            n.saturating_sub(1)
        };
        // the number chosen for the whole program (`CMF_THREADS`, the settings page) holds here too
        let chosen = Pool::threads_explicit().then(|| Pool::effective_threads().clamp(1, n.max(2) - 1));
        let workers = std::env::var("CMF_NC_CPU_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(chosen.unwrap_or(auto), |k| k.clamp(1, n));
        Pool::with_spin(workers.max(1), 400_000)
    })
}

pub(crate) fn cpu_exact_decode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("CMF_NC_CPU_EXACT").ok().as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => {
            #[cfg(target_arch = "x86_64")]
            {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        }
    })
}

/// The experts `active` (number, first row of its output, rows) in output order, on all the threads
/// together, into `y_e`. For a single token `by_exp` may be empty. q4tp ones as float rows (`exact`), q2tp ones
/// by the integer rows of `QTensor::matmat`, to the bit. False: another or a mixed codec, or no kernel here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_host_split(
    model: &CmfModel,
    m_cpu: &crate::nemochonk::MoeLayer,
    active: &[(usize, usize, usize)],
    by_exp: &[Vec<(usize, f32)>],
    lat: &[f32],
    cfg: &Cfg,
    exact: bool,
    pool: &Pool,
    h_e: &mut Vec<f32>,
    y_e: &mut Vec<f32>,
) -> bool {
    use crate::qtensor::{HostBatch, float_activations_scope, tiledp_matmat_host_own_then};
    let lat_dim = cfg.latent_dim;
    let width = |e: usize| m_cpu.experts[e][0].rows();
    use cortiq_core::TensorDtype::{Q2TiledP, Q4TiledP};
    let Some(dt @ (Q4TiledP | Q2TiledP)) = m_cpu.experts[active[0].0][0].model_dtype() else { return false };
    let q4 = dt == Q4TiledP;
    if q4 && !exact {
        return false;
    }
    let held = ExpertBytes::of(model);
    let bytes = |e: usize, i: usize| {
        let w = &m_cpu.experts[e][i];
        w.model_idx().filter(|_| w.model_dtype() == Some(dt)).map(|idx| held.get(idx))
    };
    let rows: usize = active.iter().map(|a| a.2).sum();
    let hidden: usize = active.iter().map(|&(e, _, b)| b * width(e)).sum();
    h_e.resize(hidden, 0.0);
    y_e.resize(rows * lat_dim, 0.0);
    // Both projections use the same contiguous row ranges. Avoid allocating
    // two index lists per expert, especially for single-token misses.
    let toks: Vec<usize> = if by_exp.is_empty() {
        debug_assert_eq!(lat.len(), lat_dim);
        vec![0; rows]
    } else {
        let mut toks = Vec::with_capacity(rows);
        for &(e, _, _) in active {
            toks.extend(by_exp[e].iter().map(|&(t, _)| t));
        }
        toks
    };
    let at: Vec<usize> = (0..rows).collect();
    let relu2 = |row: &mut [f32]| row.iter_mut().for_each(|v| *v = clamped_relu2(*v, cfg.clamp_scale));
    let one = |i: usize, xs: &[&[f32]], offs: &[usize], out: &mut [f32]| {
        let mut sets = Vec::with_capacity(active.len());
        let mut rest = out;
        for &(e, first, b) in active {
            let x_offs = &offs[first..first + b];
            let Some(bytes) = bytes(e, i) else { return false };
            let n_out = if i == 0 { width(e) } else { lat_dim };
            let (out, tail) = rest.split_at_mut(b * n_out);
            rest = tail;
            sets.push(HostBatch { dtype: dt, bytes, rows: n_out, x_offs, out });
        }
        let then: Option<&(dyn Fn(&mut [f32]) + Sync)> = if i == 0 { Some(&relu2) } else { None };
        if !q4 {
            return tiledp_matmat_host_own_then(&mut sets, xs, Some(pool), false, then);
        }
        // Let the costlier rows go first, so a wide expert shared by
        // several tokens doesn't leave most threads idle at the barrier.
        // The output slices move with the jobs, not the final reduction.
        sets.sort_unstable_by_key(|s| {
            let cols = s.x_offs.first().and_then(|&j| xs.get(j)).map_or(0, |x| x.len());
            std::cmp::Reverse(cols * s.x_offs.len())
        });
        float_activations_scope(|| tiledp_matmat_host_own_then(&mut sets, xs, Some(pool), true, then))
    };
    let xs: Vec<&[f32]> = lat.chunks_exact(lat_dim).collect();
    if !one(0, &xs, &toks, &mut h_e[..hidden]) {
        return false;
    }
    let mut xs: Vec<&[f32]> = Vec::with_capacity(rows);
    let mut rest = &h_e[..hidden];
    for &(e, _, b) in active {
        let (own, tail) = rest.split_at(b * width(e));
        xs.extend(own.chunks_exact(width(e)));
        rest = tail;
    }
    one(1, &xs, &at, &mut y_e[..rows * lat_dim])
}

/// Which pages of `b`, a piece of the mapped file, the page cache has (bit 0 of each); empty when the system does not say.
#[cfg(target_os = "linux")]
fn page_states(b: &[u8]) -> Vec<u8> {
    let at = b.as_ptr() as usize;
    let first = at & !(PAGE - 1);
    let span = (at + b.len()).next_multiple_of(PAGE) - first;
    let mut state = vec![0u8; span / PAGE];
    // SAFETY: whole pages of a live mapping, a byte of `state` for each.
    let known = unsafe { libc::mincore(first as *mut libc::c_void, span, state.as_mut_ptr().cast()) } == 0;
    if known { state } else { Vec::new() }
}

/// Tensors (`idxs`: their numbers in the file) with a place in the [`HostStore`] are read into it ahead of its loader. Of the
/// others, those that are not wholly in the page cache are read into it over the threads of
/// [`host_pool`], by `mincore` and `pread` of whole stretches instead of one 4 KiB fault of the mapping after another.
pub(crate) fn read_cold(model: &CmfModel, file: &std::fs::File, idxs: &[usize]) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::FileExt;
        let held = ExpertBytes::of(model);
        if let Some(store) = &held.store {
            store.fetch(idxs);
        }
        let here = |idx: usize| held.store.as_ref().is_some_and(|s| s.get(idx).is_some());
        let mut tensors: Vec<(usize, usize, usize)> = idxs
            .iter()
            .filter(|&&idx| !here(idx))
            .filter_map(|&idx| {
                let entry = model.tensors.get(idx)?;
                Some((model.entry_abs_offset(entry)?, entry.nbytes as usize, idx))
            })
            .collect();
        if tensors.is_empty() {
            return;
        }
        tensors.sort_unstable_by_key(|&(abs, _, _)| abs);
        let run = |i: usize| {
            let (abs, len, idx) = tensors[i];
            let b = model.entry_bytes(&model.tensors[idx]);
            if b.is_empty() {
                return;
            }
            let ptr = b.as_ptr() as usize;
            let page_start = ptr & !(PAGE - 1);
            let state = page_states(b);
            let n_pages = state.len();
            if state.iter().any(|&s| (s & 1) == 0) {
                thread_local! {
                    static PREFAULT_SCR: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                PREFAULT_SCR.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    if scratch.len() < (2 << 20) {
                        scratch.resize(2 << 20, 0);
                    }
                    let mut pi = 0usize;
                    while pi < n_pages {
                        if (state[pi] & 1) != 0 {
                            pi += 1;
                            continue;
                        }
                        let mut end = pi + 1;
                        while end < n_pages {
                            if (state[end] & 1) == 0 {
                                end += 1;
                            } else if let Some(rel) = (end + 1..n_pages.min(end + 16))
                                .position(|q| (state[q] & 1) == 0)
                            {
                                end += 1 + rel + 1;
                            } else {
                                break;
                            }
                        }
                        let byte_s = (pi * PAGE).saturating_sub(ptr - page_start);
                        let byte_e = (end * PAGE).saturating_sub(ptr - page_start).min(len);
                        let mut pos = byte_s;
                        while pos < byte_e {
                            let n = (byte_e - pos).min(scratch.len());
                            let _ = file.read_exact_at(&mut scratch[..n], (abs + pos) as u64);
                            pos += n;
                        }
                        pi = end;
                    }
                });
                let mut p = 0usize;
                while p < b.len() {
                    let _ = unsafe { std::ptr::read_volatile(b.as_ptr().add(p)) };
                    p += PAGE;
                }
            }
        };
        if tensors.len() == 1 {
            run(0);
        } else {
            host_pool().run_rows(tensors.len(), &|a, b| (a..b).for_each(run));
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (model, file, idxs);
}

/// The bytes of experts kept in this process's own memory, beside the mapped file. A file larger than the memory goes round
/// the page cache at every change of subject, and a loop device without direct I/O (Colab) keeps every page twice; with the
/// experts no card holds in here, a step reads nothing from the disk.
pub(crate) struct HostStore {
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    model: Arc<CmfModel>,
    base: *mut u8,
    len: usize,
    held: Vec<Held>,
    /// Calls waiting for a tensor: the loader lets them have the disk.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    waiting: AtomicUsize,
    stop: AtomicBool,
    /// The mapping in pieces of whole tensors, each pinned for the cards once its tensors are there ([`pin_experts`]).
    pieces: Vec<Piece>,
    unpin: std::sync::OnceLock<fn(*mut u8)>,
    #[cfg(target_os = "linux")]
    files: (Option<std::fs::File>, std::fs::File),
}

/// A part of the store the driver pins in one call.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct Piece {
    at: usize,
    len: usize,
    pinned: AtomicBool,
}

/// Bytes of a [`Piece`], about.
#[cfg(target_os = "linux")]
const PIECE: usize = 1 << 30;

/// A tensor of the store: its bytes in the file and its pages in the mapping, none of these for a tensor without a place.
#[derive(Default)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct Held {
    abs: usize,
    len: usize,
    page: usize,
    piece: usize,
    state: AtomicU8,
}

/// [`Held::state`]: not read yet, being read, there, not readable.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const AWAY: u8 = 0;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const COMING: u8 = 1;
const HERE: u8 = 2;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const LOST: u8 = 3;

// SAFETY: a tensor's bytes are written by the one thread that took it from AWAY to COMING, and only read once it is HERE.
unsafe impl Send for HostStore {}
unsafe impl Sync for HostStore {}

impl HostStore {
    fn get(&self, idx: usize) -> Option<&[u8]> {
        let h = self.held.get(idx).filter(|h| h.state.load(Ordering::Acquire) == HERE)?;
        // SAFETY: written in full before HERE, inside the mapping, which lives as long as `self`.
        Some(unsafe { std::slice::from_raw_parts(self.base.add(h.page + h.abs % PAGE), h.len) })
    }

    /// Places for the tensors `idxs`, as many of them from the first on as `budget` bytes hold, and which these are.
    #[cfg(target_os = "linux")]
    fn new(model: &Arc<CmfModel>, idxs: impl Iterator<Item = usize>, budget: u64) -> Option<(Self, Vec<usize>)> {
        use std::os::unix::fs::OpenOptionsExt;
        // a place starts where the tensor's first page would, as direct reads want it
        let mut held: Vec<Held> = model.tensors.iter().map(|_| Held::default()).collect();
        let mut plan = Vec::new();
        let mut pieces: Vec<Piece> = Vec::new();
        let mut len = 0usize;
        for idx in idxs {
            let Some(abs) = model.entry_abs_offset(&model.tensors[idx]) else { continue };
            let n = model.tensors[idx].nbytes as usize;
            let span = (abs % PAGE + n).next_multiple_of(PAGE);
            if (len + span) as u64 > budget {
                break;
            }
            if pieces.last().is_none_or(|p| p.len >= PIECE) {
                pieces.push(Piece { at: len, len: 0, pinned: AtomicBool::new(false) });
            }
            let piece = pieces.len() - 1;
            pieces[piece].len += span;
            held[idx] = Held { abs, len: n, page: len, piece, state: AtomicU8::new(AWAY) };
            plan.push(idx);
            len += span;
        }
        if plan.is_empty() {
            return None;
        }
        let open = |flags: i32| std::fs::OpenOptions::new().read(true).custom_flags(flags).open(&model.path).ok();
        let files = (open(libc::O_DIRECT), open(0)?);
        // SAFETY: a fresh anonymous mapping, checked below, unmapped by `drop`.
        let base = unsafe {
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
            libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0)
        };
        if base == libc::MAP_FAILED {
            return None;
        }
        // SAFETY: the whole mapping just made; a refusal leaves small pages.
        unsafe { libc::madvise(base, len, libc::MADV_HUGEPAGE) };
        let (waiting, stop) = (AtomicUsize::new(0), AtomicBool::new(false));
        let unpin = std::sync::OnceLock::new();
        Some((Self { model: model.clone(), base: base.cast(), len, held, waiting, stop, pieces, unpin, files }, plan))
    }

    /// Reads tensor `idx` into its place, unless it is there, another thread is at it, or it has none.
    #[cfg(target_os = "linux")]
    fn load(&self, idx: usize) {
        let h = &self.held[idx];
        if h.len == 0 || h.state.compare_exchange(AWAY, COMING, Ordering::Acquire, Ordering::Relaxed).is_err() {
            return;
        }
        let skip = h.abs % PAGE;
        // SAFETY: these pages are this tensor's alone, inside the mapping, and nobody else touches them while it is COMING.
        let buf = unsafe { std::slice::from_raw_parts_mut(self.base.add(h.page), (skip + h.len).next_multiple_of(PAGE)) };
        let mapped = self.model.entry_bytes(&self.model.tensors[idx]);
        let pages = page_states(mapped);
        let ok = if mapped.len() == h.len && !pages.is_empty() && pages.iter().all(|p| p & 1 == 1) {
            buf[skip..skip + h.len].copy_from_slice(mapped);
            true
        } else {
            read_span(self.files.0.as_ref(), &self.files.1, buf, h.abs - skip, skip + h.len)
        };
        h.state.store(if ok { HERE } else { LOST }, Ordering::Release);
    }

    /// The tensors `plan` in turn, many at a time as a drive wants it, until the store is let go; calls that wait go first.
    #[cfg(target_os = "linux")]
    fn load_all(&self, plan: &[usize]) {
        let next = AtomicUsize::new(0);
        let one = || {
            while !self.stop.load(Ordering::Relaxed) {
                if self.waiting.load(Ordering::Relaxed) > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                }
                let Some(&idx) = plan.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                self.load(idx);
            }
        };
        let nt = std::thread::available_parallelism().map_or(8, |n| n.get()).min(24);
        std::thread::scope(|s| (0..nt).for_each(|_| drop(s.spawn(one))));
    }

    /// The tensors `idxs` a call is about to use, read ahead of the loader's order.
    #[cfg(target_os = "linux")]
    fn fetch(&self, idxs: &[usize]) {
        let state = |idx: usize| self.held[idx].state.load(Ordering::Acquire);
        let away: Vec<usize> = idxs.iter().copied().filter(|&i| self.held[i].len > 0 && state(i) < HERE).collect();
        if away.is_empty() {
            return;
        }
        self.waiting.fetch_add(1, Ordering::Relaxed);
        host_pool().run_rows(away.len(), &|a, b| away[a..b].iter().for_each(|&i| self.load(i)));
        // the loader may have been at some of them
        while away.iter().any(|&i| state(i) == COMING) {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        self.waiting.fetch_sub(1, Ordering::Relaxed);
    }
}

const PAGE: usize = 4096;

impl Drop for HostStore {
    fn drop(&mut self) {
        if let Some(unpin) = self.unpin.get() {
            for p in self.pieces.iter().filter(|p| p.pinned.load(Ordering::Acquire)) {
                // SAFETY: inside the mapping.
                unpin(unsafe { self.base.add(p.at) });
            }
        }
        // SAFETY: the mapping `hold_experts` made; no borrow outlives the last `Arc`.
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.base.cast(), self.len);
        }
    }
}

static STORE: RwLock<Option<(u64, Arc<HostStore>)>> = RwLock::new(None);

/// A model's expert bytes: out of [`HostStore`] where it has them, else the mapped file.
pub(crate) struct ExpertBytes<'a> {
    model: &'a CmfModel,
    store: Option<Arc<HostStore>>,
    shelf: Option<Arc<Kept>>,
    /// The experts of the shelf somebody has asked this for: they stay there as long as it lives.
    loans: std::sync::Mutex<Vec<Loan>>,
}

impl<'a> ExpertBytes<'a> {
    pub(crate) fn of(model: &'a CmfModel) -> Self {
        let g = STORE.read().unwrap();
        let store = g.as_ref().filter(|(uid, _)| *uid == model.uid()).map(|(_, s)| s.clone());
        Self { model, store, shelf: expert_shelf::of(model.uid()), loans: Default::default() }
    }

    /// Tensor `idx` out of the shelf, whether the cards read it there by themselves.
    fn shelved(&self, idx: usize) -> Option<(&[u8], bool)> {
        let kept = self.shelf.as_ref()?;
        let (e, j) = kept.expert(idx)?;
        let mut loans = self.loans.lock().unwrap();
        let i = match loans.iter().position(|l| expert_shelf::whose(l) == e) {
            Some(i) => i,
            None => {
                loans.push(kept.shelf.lend(e)?);
                loans.len() - 1
            }
        };
        let (b, seen) = (expert_shelf::bytes(&loans[i], j), expert_shelf::seen_by_cards(&loans[i]));
        // SAFETY: the loan stays in the list as long as `self`, and the bytes where they are as long as the loan.
        Some((unsafe { std::slice::from_raw_parts(b.as_ptr(), b.len()) }, seen))
    }

    /// The expert tensor `idx` belongs to, kept on the shelf for whoever reads it after this is gone. None: it is not there, or
    /// there is no shelf.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn lend(&self, idx: usize) -> Option<Loan> {
        let kept = self.shelf.as_ref()?;
        kept.shelf.lend(kept.expert(idx)?.0)
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn shelved_any(&self) -> bool {
        self.shelf.is_some()
    }

    /// Tensor `idx` is in the memory, or the page cache has to do.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn here(&self, idx: usize) -> bool {
        self.shelf.is_none() || self.shelved(idx).is_some()
    }

    /// The expert of tensor `idx` when it is on its way from the disk to the shelf, from now on at the latest, ahead of the others
    /// when somebody waits for it (`now`). None: it need not come, or has no room there.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn coming(&self, idx: usize, now: bool) -> Option<Loan> {
        let kept = self.shelf.as_ref()?;
        if self.shelved(idx).is_some() {
            return None;
        }
        kept.shelf.fetch(kept.expert(idx)?.0, now)
    }

    /// Waits until some of `loans`, which came from [`Self::coming`], are there, and says which.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn arrived(&self, loans: &[&Loan]) -> Result<Vec<usize>, String> {
        self.shelf.as_ref().map_or(Ok(Vec::new()), |k| k.shelf.arrived(loans))
    }

    /// Whether a card may give tensor `idx` up without a read from the disk to follow: the store has a place for it, or
    /// there is no store and the page cache serves them all.
    pub(crate) fn spares(&self, idx: usize) -> bool {
        if let Some(k) = &self.shelf {
            return k.expert(idx).is_none_or(|(e, _)| k.shelf.spares(e));
        }
        self.store.as_ref().is_none_or(|s| s.held[idx].len > 0)
    }

    /// Tensor `idx` out of memory the cards read by themselves ([`pin_experts`]), if it is there.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn pinned(&self, idx: usize) -> Option<&[u8]> {
        if self.shelf.is_some() {
            return self.shelved(idx).filter(|b| b.1).map(|b| b.0);
        }
        let s = self.store.as_ref()?;
        let bytes = s.get(idx)?;
        s.pieces[s.held[idx].piece].pinned.load(Ordering::Acquire).then_some(bytes)
    }

    pub(crate) fn get(&self, idx: usize) -> &[u8] {
        if let Some((b, _)) = self.shelved(idx) {
            return b;
        }
        let held = self.store.as_ref().and_then(|s| s.get(idx));
        held.unwrap_or_else(|| self.model.entry_bytes(&self.model.tensors[idx]))
    }
}

/// How many tensors [`hold_experts`] has in memory by now.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn held_tensors() -> u64 {
    let g = STORE.read().unwrap();
    g.as_ref().map_or(0, |(_, s)| s.held.iter().filter(|h| h.state.load(Ordering::Relaxed) == HERE).count() as u64)
}

/// [`hold_experts`] still reads: answers are slower than they will be.
pub(crate) fn holding() -> bool {
    if expert_shelf::filling() {
        return true;
    }
    let store = STORE.read().unwrap().as_ref().map(|(_, s)| s.clone());
    store.is_some_and(|s| s.held.iter().any(|h| h.len > 0 && h.state.load(Ordering::Relaxed) < HERE))
}

/// Lets go of the experts [`hold_experts`] keeps for the model `uid`: its loader stops at the tensor it is at.
pub(crate) fn release_experts(uid: u64) {
    expert_shelf::release(uid);
    let mut g = STORE.write().unwrap();
    if g.as_ref().is_some_and(|(u, _)| *u == uid) {
        g.take().unwrap().1.stop.store(true, Ordering::Relaxed);
    }
}

/// Bytes of memory for a shelf of experts (`expert_shelf`), when the memory cannot hold the `need` bytes no card has: what a
/// model may take of it, or `CMF_NC_HOST_GB` as far as the machine bears it. `CMF_GLM_SHELF=0`: the page cache serves instead; `=1`: a shelf in any case.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn shelf_budget(need: u64) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let own = std::env::var("CMF_NC_HOST_GB").ok().and_then(|v| v.trim().parse::<f64>().ok()).map(|gb| (gb * 1e9) as u64);
        let room = match own {
            Some(own) => {
                let (total, avail) = (crate::fcd::physical_total_bytes(), crate::fcd::available_ram_bytes());
                let most = most_pinned(total.unwrap_or(0), avail.unwrap_or(u64::MAX));
                if own > most {
                    tracing::warn!("CMF_NC_HOST_GB={:.0} would leave too little memory for the machine; {:.0} GB taken", own as f64 / 1e9, most as f64 / 1e9);
                }
                own.min(most)
            }
            None => memory_room(),
        };
        let wanted = match std::env::var("CMF_GLM_SHELF").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => need > room,
        };
        (wanted && room > 0).then_some(room)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = need;
        None
    }
}

/// Bytes [`hold_experts`] may take. `CMF_NC_HOST_GB=N`: N GB, 0 turns it off. By default everything the cards do not hold
/// (`need`), when the page cache could not hold the file but the memory holds these and leaves a fifth of the machine,
/// 16 GB at least, to everything else; otherwise nothing. `beside`: bytes of what the cards hold to be here too, as far as
/// that goes: only an expert with a copy here may leave its card.
#[cfg(target_os = "linux")]
fn store_budget(need: u64, beside: u64, file: u64) -> u64 {
    if let Some(gb) = std::env::var("CMF_NC_HOST_GB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        return gb * 1_000_000_000;
    }
    let room = memory_room();
    if file <= room || need > room { 0 } else { room.min(need + beside) }
}

/// The most memory a shelf may pin when its size is given by hand: a seventh of the machine, 26 GB at most, stays. The kernel
/// cannot take pinned pages back, and it counts pages as available that it cannot free either: with 20 of 184 GB left a
/// server stood still for 85 minutes, with 24 GB it ran for hours.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn most_pinned(total: u64, avail: u64) -> u64 {
    avail.saturating_sub((total / 7).min(26 << 30))
}

/// Whether a memory of `all` bytes may be pinned up to `ends`: whole when it leaves a quarter of the machine to everything else,
/// otherwise as far as that goes, while a seventh of the machine is `avail`able, 26 GB at most. An expert out of memory that is
/// not pinned takes twice as long to the card and holds up the thread that sends it: a store 2 % too large for the whole of it
/// to be pinned must not lose the rest.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn may_pin(ends: u64, all: u64, total: u64, avail: impl Fn() -> u64) -> bool {
    let most = total / 4 * 3;
    all <= most || ends <= most && avail() >= (total / 7).min(26 << 30)
}

/// Memory a model may take: what is available, less a fifth of the machine, 16 GB at least.
#[cfg(target_os = "linux")]
fn memory_room() -> u64 {
    let (total, avail) = (crate::fcd::physical_total_bytes(), crate::fcd::available_ram_bytes());
    avail.unwrap_or(0).saturating_sub((total.unwrap_or(0) / 5).max(16 << 30))
}

/// The tensors `idxs` made ready for a copy to the card, as [`read_cold`]. When the page cache cannot hold the file, those it
/// does not have come past it, into a [`HostStore`] of their own that serves until the next batch or [`release_experts`].
pub(crate) fn stage_tensors(model: &Arc<CmfModel>, file: &std::fs::File, idxs: &[usize]) {
    if past_the_cache(model) {
        release_experts(model.uid());
    }
    if let Some(store) = read_stage(model, file, idxs) {
        *STORE.write().unwrap() = Some((model.uid(), Arc::new(store)));
    }
}

/// The page cache cannot hold the model's file.
fn past_the_cache(model: &CmfModel) -> bool {
    #[cfg(target_os = "linux")]
    return model.tensors.iter().map(|t| t.nbytes).sum::<u64>() > memory_room();
    #[cfg(not(target_os = "linux"))]
    {
        let _ = model;
        false
    }
}

/// The tensors `idxs` read: into a store of their own, or None and into the page cache.
fn read_stage(model: &Arc<CmfModel>, file: &std::fs::File, idxs: &[usize]) -> Option<HostStore> {
    #[cfg(target_os = "linux")]
    if past_the_cache(model)
        && let Some((store, plan)) = HostStore::new(model, idxs.iter().copied(), u64::MAX)
    {
        store.load_all(&plan);
        return Some(store);
    }
    read_cold(model, file, idxs);
    None
}

/// [`stage_tensors`] for `batches` one after another, `copy(i)` once batch `i` is ready: the next one is read meanwhile.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn stage_in_turn(model: &Arc<CmfModel>, file: Option<&std::fs::File>, batches: &[Vec<usize>], mut copy: impl FnMut(usize)) {
    let Some(file) = file else { return (0..batches.len()).for_each(copy) };
    std::thread::scope(|s| {
        // one batch waits, one is being read, one is copied
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        s.spawn(move || batches.iter().all(|idxs| tx.send(read_stage(model, file, idxs)).is_ok()));
        for i in 0..batches.len() {
            release_experts(model.uid());
            if let Some(store) = rx.recv().ok().flatten() {
                *STORE.write().unwrap() = Some((model.uid(), Arc::new(store)));
            }
            copy(i);
        }
    });
}

/// Reads the experts no card holds (`missed`: tensor numbers, the most used experts first) and then those the cards would
/// give up first (`spare`), a fifth of the size of the others or with `half` half of them all, into this process's memory, in
/// the background: until a tensor is there, the mapped file serves.
#[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
pub(crate) fn hold_experts(model: &Arc<CmfModel>, missed: &[usize], spare: &[usize], half: bool) {
    release_experts(model.uid());
    #[cfg(target_os = "linux")]
    {
        use cortiq_core::TensorDtype::{Q2TiledP, Q4TiledP};
        // what the block kernels of `eval_host_split` compute; mixed codecs go through the tensors' own matvec, over the mapping
        let dt = missed.first().map(|&i| model.tensors[i].dtype);
        if !(dt == Some(Q2TiledP) || dt == Some(Q4TiledP) && cpu_exact_decode())
            || missed.iter().any(|&i| Some(model.tensors[i].dtype) != dt)
        {
            return;
        }
        hold_tensors(model, missed, spare, half);
    }
}

/// [`hold_experts`] whatever the tensors' codecs are.
#[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
pub(crate) fn hold_tensors(model: &Arc<CmfModel>, missed: &[usize], spare: &[usize], half: bool) {
    release_experts(model.uid());
    #[cfg(target_os = "linux")]
    {
        let size = |idx: usize| model.tensors[idx].nbytes;
        let need: u64 = missed.iter().map(|&i| size(i)).sum();
        let beside = if half { spare.iter().map(|&i| size(i)).sum::<u64>() / 2 } else { need / 5 };
        let budget = store_budget(need, beside, model.tensors.iter().map(|t| t.nbytes).sum());
        let Some((store, plan)) = HostStore::new(model, missed.iter().chain(spare).copied(), budget) else { return };
        let store = Arc::new(store);
        *STORE.write().unwrap() = Some((model.uid(), store.clone()));
        let load = move || {
            let t0 = std::time::Instant::now();
            store.load_all(&plan);
            if !store.stop.load(Ordering::Relaxed) {
                let lost = plan.iter().filter(|&&i| store.held[i].state.load(Ordering::Relaxed) == LOST).count();
                tracing::info!(
                    "{:.1} GB of experts held in memory for the host ({} tensors, {lost} unread), read in {:.0} s",
                    store.len as f64 / 1e9,
                    plan.len(),
                    t0.elapsed().as_secs_f64()
                );
            }
        };
        if std::thread::Builder::new().name("nc-hold".into()).spawn(load).is_err() {
            release_experts(model.uid());
        }
    }
}

/// Pins the memory of [`hold_experts`] for the cards, piece after piece as they are read, in the background: `pin` takes an
/// address and a length and says whether it did, `unpin` an address. Pinned pages stay in memory for good, so a quarter of
/// the machine is left to everything else: of a larger memory the first pieces are pinned, the most used experts
/// ([`may_pin`]). `CMF_NC_DMA=0` turns it off.
#[cfg_attr(not(all(target_os = "linux", feature = "cuda")), allow(dead_code, unused_variables))]
pub(crate) fn pin_experts(uid: u64, pin: impl Fn(*mut u8, usize) -> bool + Send + 'static, unpin: fn(*mut u8)) {
    #[cfg(target_os = "linux")]
    {
        if std::env::var("CMF_NC_DMA").as_deref() == Ok("0") {
            return;
        }
        let total = crate::fcd::physical_total_bytes().unwrap_or(0);
        let may = move |ends: usize, all: usize| may_pin(ends as u64, all as u64, total, || crate::fcd::available_ram_bytes().unwrap_or(0));
        if let Some(k) = expert_shelf::of(uid) {
            k.shelf.pin(pin, unpin, may);
            return;
        }
        let store = STORE.read().unwrap().as_ref().filter(|(u, _)| *u == uid).map(|(_, s)| s.clone());
        let Some(store) = store else { return };
        let _ = store.unpin.set(unpin);
        let run = move || {
            let (mut done, mut bytes) = (0usize, 0usize);
            let t0 = std::time::Instant::now();
            for (i, p) in store.pieces.iter().enumerate() {
                let waits = |h: &Held| h.len > 0 && h.piece == i && h.state.load(Ordering::Acquire) < HERE;
                while !store.stop.load(Ordering::Relaxed) && store.held.iter().any(waits) {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                if store.stop.load(Ordering::Relaxed) {
                    return;
                }
                // SAFETY: inside the mapping, whole pages.
                if !may(p.at + p.len, store.len) || !pin(unsafe { store.base.add(p.at) }, p.len) {
                    break;
                }
                p.pinned.store(true, Ordering::Release);
                (done, bytes) = (done + 1, bytes + p.len);
            }
            let s = t0.elapsed().as_secs_f64();
            tracing::info!("{:.1} GB of experts pinned for the cards ({done} of {} parts) in {s:.0} s", bytes as f64 / 1e9, store.pieces.len());
        };
        let _ = std::thread::Builder::new().name("nc-pin".into()).spawn(run);
    }
}

/// `buf` from `file` at `at` (whole pages), of which the first `want` bytes must be there: directly, else through the page cache.
#[cfg(not(unix))]
pub(crate) fn read_span(_: Option<&std::fs::File>, _: &std::fs::File, _: &mut [u8], _: usize, _: usize) -> bool {
    false
}

#[cfg(unix)]
pub(crate) fn read_span(direct: Option<&std::fs::File>, plain: &std::fs::File, buf: &mut [u8], at: usize, want: usize) -> bool {
    use std::os::unix::fs::FileExt;
    let mut got = 0usize;
    if let Some(f) = direct {
        while got < want {
            match f.read_at(&mut buf[got..], (at + got) as u64) {
                // a direct read ends short of a page only at the end of the file
                Ok(k) if k > 0 && (k % 4096 == 0 || got + k >= want) => got += k,
                _ => break,
            }
        }
    }
    got >= want || plain.read_exact_at(&mut buf[got..want], (at + got) as u64).is_ok()
}

/// Buffers [`host_experts`] keeps between calls.
#[derive(Default)]
pub(crate) struct HostScratch {
    file: Option<Option<std::fs::File>>,
    by_exp: Vec<Vec<(usize, f32)>>,
    active: Vec<(usize, usize, usize)>,
    order: Vec<usize>,
    h_e: Vec<f32>,
    y_e: Vec<f32>,
}

impl HostScratch {
    /// [`read_cold`] with a file handle of its own.
    pub(crate) fn read_cold(&mut self, model: &CmfModel, idxs: &[usize]) {
        if let Some(file) = self.file.get_or_insert_with(|| std::fs::File::open(&model.path).ok()) {
            read_cold(model, file, idxs);
        }
    }
}

/// Routed experts a card does not hold, on the host: job `i` = (expert, row) of the layer `m_cpu`, its output
/// (`latent_dim` values, before the routing weight) into `out[i * latent_dim..]`. The rows of one expert share one
/// pass over its weights, on all the threads of [`host_pool`].
pub(crate) fn host_experts(
    model: &CmfModel,
    m_cpu: &MoeLayer,
    jobs: &[(usize, usize)],
    lat: &[f32],
    cfg: &Cfg,
    out: &mut [f32],
    scr: &mut HostScratch,
) {
    let lat_dim = cfg.latent_dim;
    if jobs.is_empty() {
        return;
    }
    if scr.by_exp.len() < cfg.num_experts {
        scr.by_exp.resize_with(cfg.num_experts, Vec::new);
    }
    scr.order.clear();
    scr.order.extend(0..jobs.len());
    scr.order.sort_by_key(|&i| (jobs[i].0, i));
    scr.active.clear();
    let mut row_off = 0usize;
    let mut k = 0usize;
    while k < scr.order.len() {
        let e = jobs[scr.order[k]].0;
        let first = k;
        while k < scr.order.len() && jobs[scr.order[k]].0 == e {
            scr.by_exp[e].push((jobs[scr.order[k]].1, 1.0));
            k += 1;
        }
        scr.active.push((e, row_off, k - first));
        row_off += k - first;
    }
    let idxs: Vec<usize> = scr.active.iter().flat_map(|&(e, ..)| &m_cpu.experts[e]).filter_map(|w| w.model_idx()).collect();
    scr.read_cold(model, &idxs);
    let pool = host_pool();
    let done = eval_host_split(
        model,
        m_cpu,
        &scr.active,
        &scr.by_exp,
        lat,
        cfg,
        cpu_exact_decode(),
        pool,
        &mut scr.h_e,
        &mut scr.y_e,
    );
    if done {
        for (pos, &i) in scr.order.iter().enumerate() {
            out[i * lat_dim..(i + 1) * lat_dim].copy_from_slice(&scr.y_e[pos * lat_dim..(pos + 1) * lat_dim]);
        }
    } else {
        // another or a mixed codec, a width the block kernels do not take, or no exact kernel on this processor: a job a
        // thread by the tensors' own matvec, with float activations as the card has (the pool hands the mode to its workers)
        let one = |e: usize, t: usize, h: &mut Vec<f32>, y: &mut [f32], pool: Option<&Pool>| {
            let [w1, w2] = &m_cpu.experts[e];
            h.resize(w1.rows(), 0.0);
            w1.matvec(&lat[t * lat_dim..(t + 1) * lat_dim], h, pool);
            h.iter_mut().for_each(|v| *v = clamped_relu2(*v, cfg.clamp_scale));
            w2.matvec(h, y, pool);
        };
        crate::qtensor::float_activations_scope(|| {
            if jobs.len() < 4 {
                for (y, &(e, t)) in out.chunks_exact_mut(lat_dim).zip(jobs) {
                    one(e, t, &mut scr.h_e, y, Some(pool));
                }
                return;
            }
            let rows: Vec<std::sync::Mutex<&mut [f32]>> =
                out.chunks_exact_mut(lat_dim).take(jobs.len()).map(std::sync::Mutex::new).collect();
            let next = AtomicUsize::new(0);
            pool.run(&|_, _| {
                let mut h = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(e, t)) = jobs.get(i) else { break };
                    one(e, t, &mut h, &mut rows[i].lock().unwrap(), None);
                }
            });
        });
    }
    for &(e, _, _) in &scr.active {
        scr.by_exp[e].clear();
    }
}
