//! Attention over a fixed number of rows on the CPU: the conversation's whole memory.
//!
//! A server with little RAM pays for K/V by the row, so a layer here holds a fixed set of them and
//! reads each one exactly: `[sinks | shared rows | a group's own rows | waiting rows | window]`.
//! A row that leaves the window waits until [`KeptRows::settle`] finds its place:
//!
//! - **shared rows** are the same in every layer: the pipeline ranks the waiting rows by what a
//!   stated fact looks like (`dory::exact_row_scores`), so a name or a number stays readable
//!   before anybody has asked for it;
//! - **own rows** are each KV group's choice: the rows its heads went back to from at least half a
//!   window away, which is what running text leans on.
//!
//! The rest is forgotten. Nothing is stored per position, so a conversation of any length holds
//! the same memory and a token costs the same. Until the window is full every row is read. The
//! rows are stored as f16, half the memory again.

use crate::attention::{axpy_f32, dot_f32, exp_shift_sum};
use crate::pool::{Pool, SendMut, SendMutT};
use crate::qtensor::{f16_row_to_f32, f16_rows_add, f16_rows_dot};

/// Rows that wait for a place before it is chosen.
pub(crate) const SETTLE_ROWS: usize = 64;

/// Rows attended at once.
const CHUNK_ROWS: usize = 128;

/// Rows a prompt goes by: the matrix products of a wider chunk cost less a row. 1 024 is no faster and
/// holds more waiting rows.
pub(crate) const PROMPT_ROWS: usize = 512;

/// The shortest window: no row of a chunk may meet it twice.
pub(crate) const MIN_WINDOW: usize = CHUNK_ROWS;

/// Chunks this narrow go row by row.
const GEMM_ROWS: usize = 8;

/// Window rows the waiting ones are ranked against.
const RANK_ROWS: usize = 256;

/// Queries the running mean of a kept row's attention looks back over.
const RATE_ROWS: f32 = 2048.0;

pub(crate) const DEN_EPS: f32 = 1e-30;

/// Rows a part of a single row's attention has: keys and values of one stay in a core's cache.
const PART_ROWS: usize = 160;

/// How many rows of each kind a layer keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub window: usize,
    pub sinks: usize,
    pub shared: usize,
    pub own: usize,
}

/// Keys and values as f16, row after row.
#[derive(Clone, Debug, Default)]
struct Rows {
    k: Vec<u16>,
    v: Vec<u16>,
}

impl Rows {
    /// Room for `n` rows; the pages are touched as rows come.
    fn room(n: usize, d: usize) -> Self {
        Self { k: Vec::with_capacity(n * d), v: Vec::with_capacity(n * d) }
    }
    fn push(&mut self, (k, v): (&[u16], &[u16])) {
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
    }
    fn set(&mut self, r: usize, (k, v): (&[u16], &[u16])) {
        let d = k.len();
        self.k[r * d..(r + 1) * d].copy_from_slice(k);
        self.v[r * d..(r + 1) * d].copy_from_slice(v);
    }
    fn row(&self, r: usize, d: usize) -> (&[u16], &[u16]) {
        (&self.k[r * d..(r + 1) * d], &self.v[r * d..(r + 1) * d])
    }
    /// Row `a` here and row `b` there change places.
    fn swap(&mut self, a: usize, other: &mut Rows, b: usize, d: usize) {
        self.k[a * d..(a + 1) * d].swap_with_slice(&mut other.k[b * d..(b + 1) * d]);
        self.v[a * d..(a + 1) * d].swap_with_slice(&mut other.v[b * d..(b + 1) * d]);
    }
    fn truncate(&mut self, n: usize, d: usize) {
        self.k.truncate(n * d);
        self.v.truncate(n * d);
    }
    fn bytes(&self) -> usize {
        2 * (self.k.len() + self.v.len())
    }
}

/// f16 values as the bytes the kernels of `qtensor` read.
fn raw(x: &[u16]) -> &[u8] {
    // SAFETY: any two bytes of a u16 are two u8, and the length is that of the same memory.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), 2 * x.len()) }
}

/// f32 to f16, the nearest, a value past the largest f16 stopped there.
fn half(src: &[f32], out: &mut Vec<u16>) {
    out.clear();
    #[cfg(target_arch = "x86_64")]
    if src.len() % 8 == 0 && std::arch::is_x86_feature_detected!("f16c") && std::arch::is_x86_feature_detected!("avx") {
        #[target_feature(enable = "f16c,avx")]
        fn go(src: &[f32], out: &mut Vec<u16>) {
            use std::arch::x86_64::*;
            let top = _mm256_set1_ps(65504.0);
            for c in src.chunks_exact(8) {
                let mut h = [0u16; 8];
                // SAFETY: eight f32 in, eight u16 out.
                unsafe {
                    let x = _mm256_max_ps(_mm256_min_ps(_mm256_loadu_ps(c.as_ptr()), top), _mm256_sub_ps(_mm256_setzero_ps(), top));
                    _mm_storeu_si128(h.as_mut_ptr().cast(), _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(x));
                }
                out.extend_from_slice(&h);
            }
        }
        // SAFETY: both features were just detected on this CPU.
        return unsafe { go(src, out) };
    }
    #[cfg(target_arch = "aarch64")]
    if src.len() % 4 == 0 {
        use core::arch::aarch64::*;
        for c in src.chunks_exact(4) {
            let mut h = [0u16; 4];
            // SAFETY: four f32 in, four u16 out; `fcvtn` to f16 is in every aarch64.
            unsafe {
                let x = vmaxq_f32(vminq_f32(vld1q_f32(c.as_ptr()), vdupq_n_f32(65504.0)), vdupq_n_f32(-65504.0));
                let y: uint16x4_t;
                core::arch::asm!("fcvtn {y:v}.4h, {x:v}.4s", x = in(vreg) x, y = out(vreg) y, options(pure, nomem, nostack));
                vst1_u16(h.as_mut_ptr(), y);
            }
            out.extend_from_slice(&h);
        }
        return;
    }
    out.extend(src.iter().map(|x| cortiq_core::quant::f32_to_f16(x.clamp(-65504.0, 65504.0))));
}

/// Attention a row got from afar, and the queries it was open to.
type Got = (f32, f32);

fn rate(g: Got) -> f32 {
    g.0 / g.1.max(1.0)
}

/// One KV head's rows.
#[derive(Clone, Debug, Default)]
struct Group {
    /// The sinks, then the shared rows by slot.
    head: Rows,
    own: Rows,
    /// Attention per query to each own row, a running mean.
    own_rate: Vec<f32>,
    wait: Rows,
    wait_got: Vec<Got>,
    /// The ring: `win_len` rows from slot `win_at` on.
    win: Rows,
    win_got: Vec<Got>,
}

/// One layer's rows.
#[derive(Clone, Debug)]
pub struct KeptRows {
    geo: Geometry,
    /// Head width, query heads per KV head.
    d: usize,
    per_kv: usize,
    win_at: usize,
    win_len: usize,
    groups: Vec<Group>,
}

/// What [`KeptRows::one_row`] writes: the weights, and every part's sums.
#[derive(Default)]
struct Single {
    w: Vec<f32>,
    o: Vec<f32>,
}

#[derive(Default)]
struct Scratch {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    s: Vec<f32>,
    o: Vec<f32>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
    static SINGLE: std::cell::RefCell<Single> = std::cell::RefCell::new(Single::default());
}

/// `f` of every one of `n` tasks, each taken by whoever is free.
fn each(pool: Option<&Pool>, n: usize, f: &(dyn Fn(usize) + Sync)) {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let run = || loop {
        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i);
    };
    match pool {
        Some(p) if n > 1 => p.run(&|_, _| run()),
        _ => run(),
    }
}

fn grow(x: &mut Vec<f32>, n: usize) {
    if x.len() < n {
        x.resize(n, 0.0);
    }
}

pub(crate) fn row_max(row: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; 8];
    let mut it = row.chunks_exact(8);
    for c in &mut it {
        for (l, &x) in lanes.iter_mut().zip(c) {
            *l = if x > *l { x } else { *l };
        }
    }
    it.remainder().iter().chain(&lanes).copied().fold(f32::NEG_INFINITY, f32::max)
}

impl KeptRows {
    pub(crate) fn new(geo: Geometry, kv_heads: usize, per_kv: usize, d: usize) -> Self {
        assert!(geo.window >= MIN_WINDOW, "a window shorter than a chunk");
        let group = || Group {
            head: Rows::room(geo.sinks + geo.shared, d),
            own: Rows::room(geo.own, d),
            win: Rows::room(geo.window, d),
            ..Group::default()
        };
        Self { geo, d, per_kv, win_at: 0, win_len: 0, groups: (0..kv_heads).map(|_| group()).collect() }
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        let one = |g: &Group| g.head.bytes() + g.own.bytes() + g.wait.bytes() + g.win.bytes() + 4 * g.own_rate.len() + 8 * (g.wait_got.len() + g.win_got.len());
        self.groups.iter().map(one).sum()
    }

    /// Rows out of the window without a place yet.
    pub(crate) fn waiting(&self) -> usize {
        self.groups[0].wait.k.len() / self.d
    }

    /// The last `n` rows can be taken back: they are all in the window.
    pub(crate) fn can_drop(&self, n: usize) -> bool {
        n <= self.win_len
    }

    pub(crate) fn drop_last(&mut self, n: usize) {
        assert!(self.can_drop(n), "rows out of the window cannot be taken back");
        self.win_len -= n;
        if self.win_at == 0 {
            for g in &mut self.groups {
                g.win.truncate(self.win_len, self.d);
                g.win_got.truncate(self.win_len);
            }
        }
    }

    /// Slot of the window's `i`-th row, oldest first.
    fn slot(&self, i: usize) -> usize {
        (self.win_at + i) % self.geo.window
    }

    /// The rows a query of group `g` reads, but for those of its own chunk.
    fn segments(&self, g: usize) -> [(&[u16], &[u16]); 5] {
        let (g, d) = (&self.groups[g], self.d);
        let held = g.win.k.len() / d;
        let first = self.win_len.min(held - self.win_at.min(held));
        let part = |a: usize, n: usize| (&g.win.k[a * d..(a + n) * d], &g.win.v[a * d..(a + n) * d]);
        [
            (&g.head.k, &g.head.v),
            (&g.own.k, &g.own.v),
            (&g.wait.k, &g.wait.v),
            part(self.win_at.min(held), first),
            part(0, self.win_len - first),
        ]
    }

    /// `b` rows: `q` is `[b][heads][d]`, `k` and `v` `[b][kv heads][d]`, `out` `[b][heads][d]`.
    pub(crate) fn rows(&mut self, q: &[f32], k: &[f32], v: &[f32], b: usize, out: &mut [f32], pool: Option<&Pool>) {
        let (nkv, per_kv, d) = (self.groups.len(), self.per_kv, self.d);
        let nh = nkv * per_kv;
        let (qr, kr) = (nh * d, nkv * d);
        assert!(q.len() == b * qr && k.len() == b * kr && v.len() == b * kr && out.len() == b * qr);
        let gemm = b >= GEMM_ROWS && cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) && crate::qtensor::accel_gemm_enabled();
        let step = if gemm { CHUNK_ROWS } else { 1 };
        let mut got: Vec<Vec<f32>> = vec![Vec::new(); nh];
        let mut at = 0;
        while at < b {
            let n = step.min(b - at);
            let (q, k, v) = (&q[at * qr..(at + n) * qr], &k[at * kr..(at + n) * kr], &v[at * kr..(at + n) * kr]);
            let out = &mut out[at * qr..(at + n) * qr];
            at += n;
            if n == 1 {
                self.one_row(q, k, v, out, pool);
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            if d % 8 == 0 && half_products() {
                self.chunk_in_half(q, k, v, n, out, pool);
                continue;
            }
            let out_p = SendMut::new(out.as_mut_ptr());
            let got_p = SendMutT::new(got.as_mut_ptr());
            let me = &*self;
            let run = |h0: usize, h1: usize| {
                for h in h0..h1 {
                    let g = h / per_kv;
                    SCRATCH.with(|s| {
                        let s = &mut *s.borrow_mut();
                        // SAFETY: head h alone writes its counts.
                        let got = unsafe { &mut *got_p.at(h) };
                        me.many_rows(g, h, q, k, v, n, s, got);
                        for r in 0..n {
                            // SAFETY: head h alone writes its `d` values of every row.
                            unsafe { std::slice::from_raw_parts_mut(out_p.at(r * qr + h * d), d) }.copy_from_slice(&s.o[r * d..(r + 1) * d]);
                        }
                    });
                }
            };
            match pool {
                Some(p) if nh > 1 => p.run_rows(nh, &run),
                _ => run(0, nh),
            }
            self.count(&got, n);
            (0..n).for_each(|r| self.take_row(&k[r * kr..(r + 1) * kr], &v[r * kr..(r + 1) * kr]));
        }
    }

    /// A chunk of `n` rows in half precision: a group's rows are laid out once for all its heads.
    #[cfg(target_arch = "aarch64")]
    fn chunk_in_half(&mut self, q: &[f32], k: &[f32], v: &[f32], n: usize, out: &mut [f32], pool: Option<&Pool>) {
        use crate::half_rows::Laid;
        thread_local! {
            static LAID: std::cell::RefCell<Vec<Laid>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let (nkv, per_kv, d) = (self.groups.len(), self.per_kv, self.d);
        let nh = nkv * per_kv;
        let mut got: Vec<Vec<f32>> = vec![Vec::new(); nh];
        LAID.with(|laid| {
            let laid = &mut *laid.borrow_mut();
            laid.resize_with(nkv.max(laid.len()), Laid::default);
            let (laid_p, me) = (SendMutT::new(laid.as_mut_ptr()), &*self);
            each(pool, nkv, &|g| {
                let (mut nk, mut nv, mut h) = (Vec::with_capacity(n * d), Vec::with_capacity(n * d), Vec::new());
                for r in 0..n {
                    let at = (r * nkv + g) * d;
                    half(&k[at..at + d], &mut h);
                    nk.extend_from_slice(&h);
                    half(&v[at..at + d], &mut h);
                    nv.extend_from_slice(&h);
                }
                let segs = me.segments(g);
                let rows = |k, v| <[u16]>::chunks_exact(k, d).zip(<[u16]>::chunks_exact(v, d));
                let all: Vec<(&[u16], &[u16])> = segs.iter().flat_map(|(k, v)| rows(k, v)).chain(rows(&nk, &nv)).collect();
                // SAFETY: group g alone is laid out here.
                unsafe { &mut *laid_p.at(g) }.lay(&all, d);
            });
            let (out_p, got_p, laid) = (SendMut::new(out.as_mut_ptr()), SendMutT::new(got.as_mut_ptr()), &laid[..nkv]);
            each(pool, nh, &|h| {
                let mut o = vec![0f32; n * d];
                let g = h / per_kv;
                let held = me.segments(g).iter().map(|(k, _)| k.len() / d).sum();
                // SAFETY: head h alone writes its counts.
                let got = unsafe { &mut *got_p.at(h) };
                got.resize(held, 0.0);
                laid[g].read(held, n, d, |r| &q[(r * nh + h) * d..][..d], &mut o, got);
                for (r, o) in o.chunks_exact(d).enumerate() {
                    // SAFETY: head h alone writes its `d` values of every row.
                    unsafe { std::slice::from_raw_parts_mut(out_p.at((r * nh + h) * d), d) }.copy_from_slice(o);
                }
            });
        });
        self.count(&got, n);
        let kr = nkv * d;
        (0..n).for_each(|r| self.take_row(&k[r * kr..(r + 1) * kr], &v[r * kr..(r + 1) * kr]));
    }

    /// One row of every head. The stored rows are read where they lie, [`PART_ROWS`] at a time and
    /// by all the heads of a group together: more than a token's attention can compute, it waits
    /// for memory, and a head that went over its group's rows alone read them anew. A part has its
    /// own largest score; the parts meet once all are in.
    fn one_row(&mut self, q: &[f32], k: &[f32], v: &[f32], out: &mut [f32], pool: Option<&Pool>) {
        let (nkv, per, d) = (self.groups.len(), self.per_kv, self.d);
        let scale = 1.0 / (d as f32).sqrt();
        SINGLE.with(|s| {
            let s = &mut *s.borrow_mut();
            let held: Vec<usize> = (0..nkv).map(|g| self.segments(g).iter().map(|(k, _)| k.len() / d).sum()).collect();
            let most = held.iter().copied().max().unwrap_or(0) + 1;
            let tasks = pool.map_or(1, |p| 3 * (p.n_workers() + 1)).div_ceil(nkv);
            let rows = PART_ROWS.min(most.div_ceil(tasks).next_multiple_of(8).max(16));
            let parts: Vec<(usize, usize)> = (0..nkv).flat_map(|g| (0..=held[g]).step_by(rows).map(move |a| (g, a))).collect();
            // Of head `h` of group `g`: a weight per row, the new one last.
            let w_at = |g: usize, h: usize| (g * per + h) * most;
            grow(&mut s.w, nkv * per * most);
            // Of head `h` of part `i`: the sum of its values, the largest score, the sum of the weights.
            let o_at = |i: usize, h: usize| (i * per + h) * (d + 2);
            grow(&mut s.o, parts.len() * per * (d + 2));
            let (w_p, o_p, me) = (SendMut::new(s.w.as_mut_ptr()), SendMut::new(s.o.as_mut_ptr()), &*self);
            each(pool, parts.len(), &|i| {
                let (g, a) = parts[i];
                let b = (a + rows).min(held[g] + 1);
                // What of `a..b` each segment has: its rows, and their place in the part.
                let mut at = 0;
                let mine = me.segments(g).map(|(k, v)| {
                    let n = k.len() / d;
                    let (lo, hi) = (a.clamp(at, at + n), b.clamp(at, at + n));
                    let r = (&k[(lo - at) * d..(hi - at) * d], &v[(lo - at) * d..(hi - at) * d], lo.max(a) - a);
                    at += n;
                    r
                });
                let new = b == held[g] + 1;
                // SAFETY: part `i` alone writes the weights of its rows and its own sums.
                let w = |h: usize| unsafe { std::slice::from_raw_parts_mut(w_p.at(w_at(g, h) + a), b - a) };
                for h in 0..per {
                    let (q, w) = (&q[(g * per + h) * d..][..d], w(h));
                    for (ks, _, at) in mine.iter().filter(|m| !m.0.is_empty()) {
                        f16_rows_dot(raw(ks), q, &mut w[*at..*at + ks.len() / d]);
                    }
                    if new {
                        w[b - a - 1] = dot_f32(q, &k[g * d..][..d]);
                    }
                }
                for h in 0..per {
                    let w = w(h);
                    w.iter_mut().for_each(|x| *x *= scale);
                    let max = row_max(w);
                    let sum = exp_shift_sum(w, max);
                    // SAFETY: as above.
                    let o = unsafe { std::slice::from_raw_parts_mut(o_p.at(o_at(i, h)), d + 2) };
                    o.fill(0.0);
                    (o[d], o[d + 1]) = (max, sum);
                    for (_, vs, at) in mine.iter().filter(|m| !m.0.is_empty()) {
                        f16_rows_add(raw(vs), &w[*at..*at + vs.len() / d], &mut o[..d]);
                    }
                    if new {
                        axpy_f32(&mut o[..d], &v[g * d..][..d], w[b - a - 1]);
                    }
                }
            });
            out.fill(0.0);
            let mut got: Vec<Vec<f32>> = held.iter().map(|&n| vec![0f32; n]).collect();
            for h in 0..per {
                let mut first = 0;
                for (g, got) in got.iter_mut().enumerate() {
                    let n = parts[first..].iter().take_while(|p| p.0 == g).count();
                    let o = |i: usize| &s.o[o_at(first + i, h)..][..d + 2];
                    let max = (0..n).map(|i| o(i)[d]).fold(f32::NEG_INFINITY, f32::max);
                    let inv = 1.0 / (0..n).map(|i| o(i)[d + 1] * (o(i)[d] - max).exp()).sum::<f32>().max(DEN_EPS);
                    for i in 0..n {
                        let by = (o(i)[d] - max).exp() * inv;
                        axpy_f32(&mut out[(g * per + h) * d..][..d], &o(i)[..d], by);
                        let a = parts[first + i].1;
                        let b = (a + rows).min(got.len());
                        axpy_f32(&mut got[a..b], &s.w[w_at(g, h) + a..w_at(g, h) + b], by);
                    }
                    first += n;
                }
            }
            self.count(&got, 1);
        });
        self.take_row(k, v);
    }

    /// `n` rows of head `h` through two matrix products.
    #[allow(clippy::too_many_arguments)]
    fn many_rows(&self, g: usize, h: usize, q: &[f32], k: &[f32], v: &[f32], n: usize, s: &mut Scratch, got: &mut Vec<f32>) {
        let (d, kr) = (self.d, self.groups.len() * self.d);
        let qr = kr * self.per_kv;
        let segs = self.segments(g);
        let held: usize = segs.iter().map(|(k, _)| k.len() / d).sum();
        let cols = held + n;
        grow(&mut s.q, n * d);
        grow(&mut s.k, cols * d);
        grow(&mut s.v, cols * d);
        grow(&mut s.s, n * cols);
        grow(&mut s.o, n * d);
        for r in 0..n {
            s.q[r * d..(r + 1) * d].copy_from_slice(&q[r * qr + h * d..r * qr + (h + 1) * d]);
        }
        let mine = |x: &[f32], r: usize, out: &mut [f32]| out.copy_from_slice(&x[r * kr + g * d..r * kr + (g + 1) * d]);
        // Accelerate and the NEON kernel multiply by the rows as they are; the x86 one wants them
        // transposed, so they are decoded where the values go next.
        let flat = cfg!(target_arch = "aarch64") || (cfg!(target_os = "macos") && !force_portable());
        let keys = if flat { &mut s.k } else { &mut s.v };
        let mut at = 0;
        for (ks, _) in &segs {
            f16_row_to_f32(raw(ks), &mut keys[at..at + ks.len()]);
            at += ks.len();
        }
        (0..n).for_each(|r| mine(k, r, &mut keys[at + r * d..at + (r + 1) * d]));
        if !flat {
            for (at, row) in s.v[..cols * d].chunks_exact(d).enumerate() {
                for (c, &x) in row.iter().enumerate() {
                    s.k[c * cols + at] = x;
                }
            }
        }
        let mut at = 0;
        for (_, vs) in &segs {
            f16_row_to_f32(raw(vs), &mut s.v[at..at + vs.len()]);
            at += vs.len();
        }
        (0..n).for_each(|r| mine(v, r, &mut s.v[at + r * d..at + (r + 1) * d]));
        gemm(n, cols, d, 1.0 / (d as f32).sqrt(), &s.q[..n * d], &s.k[..cols * d], flat, &mut s.s[..n * cols]);
        got.clear();
        got.resize(held, 0.0);
        for (r, row) in s.s[..n * cols].chunks_exact_mut(cols).enumerate() {
            let (seen, later) = row.split_at_mut(held + r + 1);
            let max = row_max(seen);
            let inv = 1.0 / exp_shift_sum(seen, max).max(DEN_EPS);
            seen.iter_mut().for_each(|x| *x *= inv);
            later.fill(0.0);
            axpy_f32(got, &seen[..held], 1.0);
        }
        gemm(n, d, cols, 1.0, &s.s[..n * cols], &s.v[..cols * d], false, &mut s.o[..n * d]);
    }

    /// The attention the last `n` queries gave, by head or by group, goes to the rows' counts. A row in the younger half
    /// of the window gets none: what reads it there reads it for being near.
    fn count(&mut self, got: &[Vec<f32>], n: usize) {
        if self.geo.own == 0 {
            return;
        }
        let nkv = self.groups.len();
        let far = (self.win_len + 1).saturating_sub(self.geo.window / 2);
        let slots: Vec<usize> = (0..far).map(|i| self.slot(i)).collect();
        let keep = (1.0 - 1.0 / RATE_ROWS).powi(n as i32);
        let part = (1.0 - keep) / n as f32;
        for (g, got) in self.groups.iter_mut().zip(got.chunks_exact(got.len() / nkv)) {
            g.own_rate.iter_mut().for_each(|x| *x *= keep);
            g.wait_got.iter_mut().for_each(|c| c.1 += n as f32);
            slots.iter().for_each(|&s| g.win_got[s].1 += n as f32);
            for got in got {
                let (_, got) = got.split_at(g.head.k.len() / self.d);
                let (own, got) = got.split_at(g.own_rate.len());
                let (wait, win) = got.split_at(g.wait_got.len());
                axpy_f32(&mut g.own_rate, own, part);
                g.wait_got.iter_mut().zip(wait).for_each(|(c, x)| c.0 += x);
                slots.iter().zip(win).for_each(|(&s, x)| g.win_got[s].0 += x);
            }
        }
    }

    /// One row, every group's: the first ones are the sinks, the others enter the window, whose
    /// oldest row then waits.
    fn take_row(&mut self, k: &[f32], v: &[f32]) {
        let (d, w) = (self.d, self.geo.window);
        let sink = self.win_len == 0 && self.groups[0].head.k.len() < self.geo.sinks * d;
        let (at, full) = (self.slot(self.win_len), self.win_len == w);
        let (mut hk, mut hv) = (Vec::with_capacity(k.len()), Vec::with_capacity(v.len()));
        half(k, &mut hk);
        half(v, &mut hv);
        for (g, row) in self.groups.iter_mut().zip(hk.chunks_exact(d).zip(hv.chunks_exact(d))) {
            if sink {
                g.head.push(row);
                continue;
            }
            if full {
                g.wait.push(g.win.row(at, d));
                g.wait_got.push(g.win_got[at]);
            }
            if at < g.win_got.len() {
                g.win.set(at, row);
                g.win_got[at] = (0.0, 0.0);
            } else {
                g.win.push(row);
                g.win_got.push((0.0, 0.0));
            }
        }
        match (sink, full) {
            (true, _) => {}
            (_, true) => self.win_at = self.slot(1),
            _ => self.win_len += 1,
        }
    }

    /// The first `n` waiting rows leave: `take[i] = (row, slot)` puts waiting row `row` into shared
    /// slot `slot` (the next free one, or one whose row then waits in its place); of the others
    /// each group keeps those its heads read most.
    pub(crate) fn settle(&mut self, n: usize, take: &[(usize, usize)]) {
        let (d, own) = (self.d, self.geo.own);
        for g in &mut self.groups {
            let mut gone = vec![false; n];
            for &(r, slot) in take {
                let at = self.geo.sinks + slot;
                if at * d >= g.head.k.len() {
                    debug_assert_eq!(at * d, g.head.k.len());
                    g.head.push(g.wait.row(r, d));
                    gone[r] = true;
                } else {
                    // The row a better one displaced got its attention as a shared row, uncounted.
                    g.head.swap(at, &mut g.wait, r, d);
                    g.wait_got[r] = (0.0, 0.0);
                }
            }
            if own > 0 {
                g.keep_own(gone, own, d);
            }
            g.wait.k.drain(..n * d);
            g.wait.v.drain(..n * d);
            g.wait_got.drain(..n);
        }
    }
}

impl Group {
    /// Waiting rows this group's heads read more than the weakest of its own take their slots.
    fn keep_own(&mut self, gone: Vec<bool>, budget: usize, d: usize) {
        let mut new: Vec<usize> = (0..gone.len()).filter(|&r| !gone[r]).collect();
        new.sort_by(|&a, &b| rate(self.wait_got[b]).total_cmp(&rate(self.wait_got[a])));
        let mut weak: Vec<usize> = (0..self.own_rate.len()).collect();
        weak.sort_by(|&a, &b| self.own_rate[a].total_cmp(&self.own_rate[b]));
        let mut weak = weak.into_iter();
        for r in new {
            let row = self.wait.row(r, d);
            let x = rate(self.wait_got[r]);
            if self.own_rate.len() < budget {
                self.own.push(row);
                self.own_rate.push(x);
            } else if let Some(i) = weak.next().filter(|&i| self.own_rate[i] < x) {
                self.own.set(i, row);
                self.own_rate[i] = x;
            } else {
                break;
            }
        }
    }
}

impl KeptRows {
    /// One KV head's waiting rows, then window rows to rank them against,
    /// oldest first: keys and values.
    pub(crate) fn choice(&self, kh: usize) -> (Vec<f32>, Vec<f32>) {
        let (g, d) = (&self.groups[kh], self.d);
        let stride = self.win_len.div_ceil(RANK_ROWS).max(1);
        let rows = self.choice_rows();
        let (mut k, mut v) = (vec![0f32; rows * d], vec![0f32; rows * d]);
        let n = self.waiting();
        f16_row_to_f32(raw(&g.wait.k), &mut k[..n * d]);
        f16_row_to_f32(raw(&g.wait.v), &mut v[..n * d]);
        for r in n..rows {
            let (wk, wv) = g.win.row(self.slot((r - n) * stride), d);
            f16_row_to_f32(raw(wk), &mut k[r * d..(r + 1) * d]);
            f16_row_to_f32(raw(wv), &mut v[r * d..(r + 1) * d]);
        }
        (k, v)
    }

    /// Rows of a [`Self::choice`].
    pub(crate) fn choice_rows(&self) -> usize {
        let stride = self.win_len.div_ceil(RANK_ROWS).max(1);
        self.waiting() + self.win_len.div_ceil(stride)
    }
}

/// Chunks go through [`crate::half_rows`]; Accelerate is faster still.
#[cfg(target_arch = "aarch64")]
fn half_products() -> bool {
    crate::half_rows::on() && (!cfg!(target_os = "macos") || force_portable())
}

fn force_portable() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_FORCE_NEON_GEMM").as_deref() == Ok("1"))
}

/// `c[m][n] = alpha · a[m][k] × b`, `b` as `[k][n]`, or as `[n][k]` with `t`.
#[allow(clippy::too_many_arguments)]
fn gemm(m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], t: bool, c: &mut [f32]) {
    #[cfg(target_os = "macos")]
    if !force_portable() {
        return crate::qtensor::sgemm_rm(m, n, k, alpha, a, k, b, if t { k } else { n }, t, c, n);
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    return crate::qtensor::micro_gemm_rm(m, n, k, alpha, a, k, b, if t { k } else { n }, t, c, n);
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    unreachable!("a chunk goes row by row here ({m}x{n}x{k}, {alpha}, {t}, {}, {}, {})", a.len(), b.len(), c.len());
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: usize = 16;
    const KV: usize = 2;
    const PER: usize = 3;
    const GEO: Geometry = Geometry { window: 160, sinks: 4, shared: 8, own: 24 };

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
            })
            .collect()
    }

    fn close(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            // Sums in half precision are rounder (`half_rows`).
            let near = if cfg!(target_arch = "aarch64") { 8e-3 } else { 3e-3 };
            assert!((x - y).abs() <= near * (1.0 + x.abs()), "{what}: value {i}: {x} against {y}");
        }
    }

    #[test]
    fn rows_at_once_equal_rows_one_by_one() {
        // Half precision rounds by a share of what was added up, not of what came out.
        let near = |want: f32, got: f32, size: f32, what: &str| {
            assert!((want - got).abs() <= 2e-3 * size + 1e-6, "{what}: {got} against {want}, {size} added up");
        };
        for d in [8, 16, 32, 48, 64, 80, 96, 128] {
            for n in [0, 1, 3, 4, 7, 33] {
                let (x, w, f) = (noise(d, 1), noise(n, 2), noise(n * d, 3));
                let mut rows = Vec::new();
                half(&f, &mut rows);
                let mut wide = vec![0f32; n * d];
                f16_row_to_f32(raw(&rows), &mut wide);
                let mut got = vec![0f32; n];
                f16_rows_dot(raw(&rows), &x, &mut got);
                for (r, got) in wide.chunks_exact(d).zip(&got) {
                    let sum = |f: fn(f32) -> f32| r.iter().zip(&x).map(|(a, b)| f(a * b)).sum::<f32>();
                    near(sum(|v| v), *got, sum(f32::abs), &format!("{n} products of {d}"));
                }
                let (mut sum, mut plain, mut size) = (x.clone(), x.clone(), x.iter().map(|x| x.abs()).collect::<Vec<_>>());
                f16_rows_add(raw(&rows), &w, &mut sum);
                for (r, p) in wide.chunks_exact(d).zip(&w) {
                    plain.iter_mut().zip(r).for_each(|(o, v)| *o += p * v);
                    size.iter_mut().zip(r).for_each(|(o, v)| *o += (p * v).abs());
                }
                for ((want, got), size) in plain.iter().zip(&sum).zip(&size) {
                    near(*want, *got, *size, &format!("the sum of {n} rows of {d}"));
                }
                // Keys far past anything a model has: still the f32 answer.
                let big: Vec<f32> = x.iter().map(|x| 4e4 * x.signum()).collect();
                half(&big, &mut rows);
                let mut got = [0f32];
                f16_rows_dot(raw(&rows), &x, &mut got);
                let want: f32 = big.iter().zip(&x).map(|(a, b)| a * b).sum();
                near(want, got[0], want, "large keys");
            }
        }
    }

    /// Causal attention over every row, the plain way.
    fn whole(q: &[f32], k: &[f32], v: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * KV * PER * D];
        for r in 0..n {
            for h in 0..KV * PER {
                let at = |x: &[f32], i: usize| x[(i * KV + h / PER) * D..][..D].to_vec();
                let qr = &q[(r * KV * PER + h) * D..][..D];
                let s: Vec<f64> = (0..=r).map(|i| at(k, i).iter().zip(qr).map(|(a, b)| (a * b) as f64).sum::<f64>() / (D as f64).sqrt()).collect();
                let m = s.iter().copied().fold(f64::MIN, f64::max);
                let den: f64 = s.iter().map(|x| (x - m).exp()).sum();
                for (i, x) in s.iter().enumerate() {
                    let p = ((x - m).exp() / den) as f32;
                    for (o, y) in out[(r * KV * PER + h) * D..][..D].iter_mut().zip(at(v, i)) {
                        *o += p * y;
                    }
                }
            }
        }
        out
    }

    struct Text {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
    }

    impl Text {
        fn new(n: usize) -> Self {
            Self { q: noise(n * KV * PER * D, 1), k: noise(n * KV * D, 2), v: noise(n * KV * D, 3) }
        }
        fn read(&self, s: &mut KeptRows, a: usize, b: usize) -> Vec<f32> {
            let mut out = vec![0f32; (b - a) * KV * PER * D];
            let part = |x: &[f32], row: usize| x[a * row..b * row].to_vec();
            s.rows(&part(&self.q, KV * PER * D), &part(&self.k, KV * D), &part(&self.v, KV * D), b - a, &mut out, None);
            out
        }
    }

    /// Until a row is given up, chunks and single rows alike give the whole attention, the rows
    /// that wait outside the window included.
    #[test]
    fn nothing_is_lost_before_a_row_is_given_up() {
        let n = 300;
        let t = Text::new(n);
        let want = whole(&t.q, &t.k, &t.v, n);
        let mut a = KeptRows::new(GEO, KV, PER, D);
        close(&t.read(&mut a, 0, n), &want, "one call");
        assert_eq!(a.waiting(), n - GEO.sinks - GEO.window);
        let mut b = KeptRows::new(GEO, KV, PER, D);
        let mut got = Vec::new();
        for (x, y) in [(0, 1), (1, 3), (3, 140), (140, 141), (141, 170), (170, 299), (299, 300)] {
            got.extend(t.read(&mut b, x, y));
        }
        close(&got, &want, "uneven calls");
        assert_eq!(a.memory_bytes(), b.memory_bytes());
    }

    /// The state stops growing, and a shared row is read by every group after the window passed it.
    #[test]
    fn the_state_has_a_ceiling_and_shared_rows_stay() {
        let t = Text::new(1200);
        let mut s = KeptRows::new(GEO, KV, PER, D);
        let (mut most, mut slots) = (0, 0);
        let mut marked = Vec::new();
        for c in 0..9 {
            t.read(&mut s, c * 128, (c + 1) * 128);
            let n = s.waiting();
            most = most.max(n);
            if n > 0 {
                let take: Vec<_> = if slots < GEO.shared { vec![(1, slots), (2, slots + 1)] } else { vec![(1, 0)] };
                let key: Vec<u16> = s.groups[1].wait.row(1, D).0.to_vec();
                if slots < GEO.shared {
                    slots += 2;
                    marked.push(key);
                } else {
                    marked[0] = key;
                }
                s.settle(n, &take);
                assert_eq!(s.waiting(), 0);
            }
            for (i, key) in marked.iter().enumerate() {
                assert_eq!(s.groups[1].head.row(GEO.sinks + 2 * i, D).0, &key[..], "chunk {c}");
            }
        }
        assert!(most <= CHUNK_ROWS);
        let held: usize = s.segments(0).iter().map(|(k, _)| k.len() / D).sum();
        assert_eq!(held, GEO.sinks + GEO.shared + GEO.own + GEO.window);
        let before = s.memory_bytes();
        t.read(&mut s, 0, 128);
        s.settle(s.waiting(), &[]);
        assert_eq!(s.memory_bytes(), before);
    }

    /// The row a group's heads keep going back to is the one it keeps; the other group, whose
    /// heads never ask for it, does not have to.
    #[test]
    fn a_group_keeps_what_its_heads_read() {
        let n = 1100;
        let mut t = Text::new(n);
        t.k.iter_mut().chain(&mut t.q).for_each(|x| *x *= 0.2);
        let mark: Vec<f32> = (0..D).map(|i| if i % 2 == 0 { 3.0 } else { -3.0 }).collect();
        t.k[40 * KV * D..][..D].copy_from_slice(&mark);
        for r in 41..n {
            t.q[r * KV * PER * D..][..D].copy_from_slice(&mark);
        }
        let mark: Vec<u16> = mark.iter().map(|&x| cortiq_core::quant::f32_to_f16(x)).collect();
        let mut s = KeptRows::new(GEO, KV, PER, D);
        for c in 0..n / 100 {
            t.read(&mut s, c * 100, (c + 1) * 100);
            s.settle(s.waiting(), &[]);
        }
        assert!(s.groups[0].own.k.chunks_exact(D).any(|k| k == &mark[..]), "the row is still there");
        assert_eq!(s.groups[0].own_rate.len(), GEO.own);
        let at = s.groups[0].own.k.chunks_exact(D).position(|k| k == &mark[..]).unwrap();
        let best = s.groups[0].own_rate.iter().copied().fold(0.0, f32::max);
        assert_eq!(s.groups[0].own_rate[at], best, "and it is the most read one");
    }

    /// Rows taken back leave no trace, before the ring has turned and after.
    #[test]
    fn rows_taken_back_are_gone() {
        let t = Text::new(400);
        for end in [100usize, 350] {
            let mut a = KeptRows::new(GEO, KV, PER, D);
            t.read(&mut a, 0, end);
            let mut b = a.clone();
            // Other text, taken back, then the text as it was.
            let waiting = a.waiting();
            b.rows(&noise(KV * PER * D, 9), &noise(KV * D, 8), &noise(KV * D, 7), 1, &mut vec![0f32; KV * PER * D], None);
            assert!(b.can_drop(1) && !b.can_drop(GEO.window + 1));
            b.drop_last(1);
            let (x, y) = (t.read(&mut a, end, end + 1), t.read(&mut b, end, end + 1));
            close(&x, &y, "after a row was taken back");
            assert_eq!(a.waiting() - waiting, usize::from(end > GEO.window + GEO.sinks));
        }
    }

    /// The vector encoder rounds as the plain one does and stops at the largest f16.
    #[test]
    fn halves_are_the_nearest() {
        let mut x = noise(256, 6);
        x.iter_mut().enumerate().for_each(|(i, x)| *x *= [1e-7, 1e-3, 1.0, 1e4][i % 4]);
        x[..4].copy_from_slice(&[1e9, -1e9, 0.0, -0.0]);
        let mut h = Vec::new();
        half(&x, &mut h);
        for (x, &h) in x.iter().zip(&h) {
            let (x, y) = (x.clamp(-65504.0, 65504.0), cortiq_core::quant::f16_to_f32(h));
            assert!((x - y).abs() <= x.abs() * 4.9e-4 + 3e-8, "{x} became {y}");
        }
    }

    /// Both kernels behind a chunk multiply alike.
    #[test]
    fn the_chunk_products_agree_with_loops() {
        let (m, n, k) = (9, 133, 16);
        let (a, b) = (noise(m * k, 4), noise(n * k, 5));
        let mut bt = vec![0f32; n * k];
        for i in 0..n {
            for j in 0..k {
                bt[j * n + i] = b[i * k + j];
            }
        }
        let want: Vec<f32> = (0..m * n).map(|x| dot_f32(&a[x / n * k..][..k], &b[x % n * k..][..k]) * 0.5).collect();
        let mut c = vec![0f32; m * n];
        gemm(m, n, k, 0.5, &a, &bt, false, &mut c);
        close(&c, &want, "columns");
        #[cfg(target_os = "macos")]
        {
            gemm(m, n, k, 0.5, &a, &b, true, &mut c);
            close(&c, &want, "rows");
            crate::qtensor::micro_gemm_rm(m, n, k, 0.5, &a, k, &bt, n, false, &mut c, n);
            close(&c, &want, "portable");
        }
    }
}
