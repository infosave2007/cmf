//! Muse Glimmer's vision tower on CUDA (`gpu::muse_vit`): f16 matrices as the sidecar stores them, an f32 residual, the
//! attention on the tensor cores without a stored score matrix (`dsv41_vit`'s, for 96-wide heads and windows).
//!
//! The matrices of a block are 74 MB, the tower 3.7 GB. A card with room for it beside the model keeps it; else two slots
//! take the blocks in turn, the next one on its way while the last computes.

use super::*;
use crate::gpu::{MuseVitArgs, MuseVitLayer};
use std::sync::Mutex;

const SRC: &str = include_str!("muse_vit.cu");
/// Rows a wide product (q, k and v; the MLP) takes at once: its f16 output stays within the L2 cache's reach.
const TILE: usize = 2048;

#[derive(Clone, Copy)]
struct Fx {
    hd: usize,
    ln: cs::CUfunction,
    split: cs::CUfunction,
    attend: cs::CUfunction,
    gelu: cs::CUfunction,
    merge: cs::CUfunction,
}

/// What stays on the card between pictures.
struct Tower {
    key: u64,
    card: i32,
    blocks: Vec<Buf>,
    tail: [Buf; 3],
}

#[derive(Default)]
struct State {
    fx: Option<(i32, Fx)>,
    tower: Option<Tower>,
}

// SAFETY: used under `c.st` and the state's lock with the card current.
unsafe impl Send for State {}

static STATE: Mutex<State> = Mutex::new(State { fx: None, tower: None });

fn funcs(c: &Ctx, s: &mut State, hd: usize) -> Res<Fx> {
    if let Some((card, fx)) = s.fx.filter(|(card, fx)| *card == c.ordinal && fx.hd == hd) {
        let _ = card;
        return Ok(fx);
    }
    let m = compile(SRC, vec![format!("-DHD={hd}")], c.arch)?;
    let fx = Fx {
        hd,
        ln: func(m, "mv_ln")?,
        split: func(m, "mv_split")?,
        attend: func(m, "mv_attend")?,
        gelu: func(m, "mv_gelu")?,
        merge: func(m, "mv_merge")?,
    };
    s.fx = Some((c.ordinal, fx));
    Ok(fx)
}

/// A block's matrices one after another: where each starts, and their length.
fn places(l: &MuseVitLayer<'_>) -> ([usize; 4], usize) {
    let mut at = 0;
    let off = [l.qkv, l.proj, l.fc1, l.fc2].map(|m| {
        let o = at;
        at += m.len().next_multiple_of(256);
        o
    });
    (off, at)
}

/// Two staging buffers in pinned memory and a stream that copies beside the computing one.
struct Feed {
    host: [*mut u8; 2],
    stream: cs::CUstream,
    up: [cs::CUevent; 2],
    done: [cs::CUevent; 2],
}

impl Feed {
    fn new(bytes: usize) -> Res<Self> {
        let host = || unsafe { cu::malloc_host(bytes, 0) }.map(|p| p.cast::<u8>()).map_err(|e| format!("{bytes} pinned bytes: {e:?}"));
        let ev = || cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr);
        let mut f = Self { host: [std::ptr::null_mut(); 2], stream: cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?, up: [ev()?, ev()?], done: [ev()?, ev()?] };
        f.host[0] = host()?;
        f.host[1] = host()?;
        Ok(f)
    }

    /// Block `i`'s matrices on their way to `dst`: after the copy before it left this staging buffer and, with `reuse`,
    /// after the block that computes from `dst` is done.
    unsafe fn send(&self, i: usize, l: &MuseVitLayer<'_>, dst: u64, reuse: bool) -> Res<()> {
        let (off, len) = places(l);
        let k = i & 1;
        unsafe {
            if i >= 2 {
                cs::cuEventSynchronize(self.up[k]).result().map_err(derr)?;
            }
            let to = std::slice::from_raw_parts_mut(self.host[k], len);
            let mut rest = to;
            let mut jobs = Vec::new();
            for (m, o) in [l.qkv, l.proj, l.fc1, l.fc2].into_iter().zip(off) {
                let skip = rest.len() - (len - o);
                let (head, tail) = std::mem::take(&mut rest)[skip..].split_at_mut(m.len());
                rest = tail;
                jobs.extend(head.chunks_mut(8 << 20).zip(m.chunks(8 << 20)));
            }
            let next = Mutex::new(jobs.into_iter());
            std::thread::scope(|sc| {
                for _ in 0..4 {
                    sc.spawn(|| {
                        loop {
                            let Some((d, s)) = next.lock().unwrap().next() else { break };
                            d.copy_from_slice(s);
                        }
                    });
                }
            });
            if reuse && i >= 2 {
                cs::cuStreamWaitEvent(self.stream, self.done[k], 0).result().map_err(derr)?;
            }
            cu::memcpy_htod_async(dst, std::slice::from_raw_parts(self.host[k], len), self.stream).map_err(derr)?;
            cs::cuEventRecord(self.up[k], self.stream).result().map_err(derr)
        }
    }
}

impl Drop for Feed {
    fn drop(&mut self) {
        // SAFETY: both streams are idle before anything they use goes away.
        unsafe {
            let _ = cu::ctx::synchronize();
            let _ = cu::stream::destroy(self.stream);
            for e in self.up.into_iter().chain(self.done) {
                let _ = cu::event::destroy(e);
            }
            for p in self.host {
                if !p.is_null() {
                    let _ = cu::free_host(p.cast());
                }
            }
        }
    }
}

/// `y = x · wᵀ` (f16 operands): into f16, or added to the f32 `y`.
#[allow(clippy::too_many_arguments)]
unsafe fn mm(c: &Ctx, w: u64, x: u64, y: u64, rows: usize, k: usize, m: usize, add: bool) -> Res<()> {
    unsafe { super::nemochonk_vit::gemm_f16(c, true, false, m, rows, k, 1.0, w, k, x, k, if add { 1.0 } else { 0.0 }, y, m, add) }
}

pub fn forward(a: &MuseVitArgs<'_>) -> Option<Vec<f32>> {
    let c = ctx()?;
    c.current().ok()?;
    let _st = c.st.lock().unwrap();
    let mut s = STATE.lock().unwrap();
    match unsafe { run(c, &mut s, a) } {
        Ok(v) => Some(v),
        Err(e) => {
            let _ = c.sync();
            s.tower = None;
            decline("muse vision", &e);
            None
        }
    }
}

unsafe fn run(c: &Ctx, s: &mut State, a: &MuseVitArgs<'_>) -> Res<Vec<f32>> {
    let (d, nh, hd, inter) = (a.hidden, a.heads, a.head_dim, a.inter);
    let n = a.x.len() / d.max(1);
    let tokens = a.cells.len() / 4;
    if n == 0 || tokens * 4 != n || a.bounds.last() != Some(&n) || a.cos.len() != n * hd / 2 || a.sin.len() != n * hd / 2 || a.layers.is_empty() {
        return Err("a shape these kernels do not take".into());
    }
    let t0 = std::time::Instant::now();
    let fx = funcs(c, s, hd)?;
    let (_, block) = places(&a.layers[0]);
    if s.tower.as_ref().is_some_and(|t| t.key != a.key || t.card != c.ordinal || !a.keep) {
        c.sync()?;
        s.tower = None;
    }

    // norms and biases; the biases that land in the residual are summed over the blocks here (`mv_ln`)
    let mut small = Vec::with_capacity(a.layers.len() * (9 * d + inter) + 3 * d);
    let mut sum = vec![0f32; d];
    let grow = |sum: &mut [f32], b: &[f32]| sum.iter_mut().zip(b).for_each(|(s, b)| *s += b);
    for l in &a.layers {
        small.extend_from_slice(&sum);
        grow(&mut sum, l.proj_b);
        small.extend_from_slice(&sum);
        grow(&mut sum, l.fc2_b);
        for v in [l.ln1[0], l.ln1[1], l.ln2[0], l.ln2[1], l.qkv_b, l.fc1_b] {
            small.extend_from_slice(v);
        }
    }
    small.extend_from_slice(&sum);
    small.extend_from_slice(a.ln_post[0]);
    small.extend_from_slice(a.ln_post[1]);
    let small = Buf::from_slice(&small)?;
    let at = |i: usize, values: usize| small.ptr + ((i * (9 * d + inter) + values) * 4) as u64;

    // 64 query rows a block of the attention: its first row and the rows it may see
    let spans = |b: &[usize]| b.windows(2).flat_map(|w| (w[0]..w[1]).step_by(64).flat_map(|q| [q as i32, w[0] as i32, w[1] as i32])).collect::<Vec<i32>>();
    let (near, far) = (spans(a.bounds), spans(&[0, n]));
    let (near_at, far_at) = (Buf::from_slice(&near)?, Buf::from_slice(&far)?);
    let (cs, sn, cells) = (Buf::from_slice(a.cos)?, Buf::from_slice(a.sin)?, Buf::from_slice(a.cells)?);

    let x = Buf::from_slice(a.x)?;
    let x16 = Buf::new(n * d * 2)?;
    let wide = Buf::new(TILE.min(n) * inter.max(3 * d) * 2)?;
    let planes = [Buf::new(n * d * 2)?, Buf::new(n * d * 2)?, Buf::new(n * d * 2)?];

    // the matrices: on the card already, on their way to stay, or through two slots
    let kept = s.tower.is_some();
    let stay = kept || (a.keep && card_free() >= a.layers.len() * block + a.tail.iter().map(|t| t.len()).sum::<usize>() + (1 << 30));
    let feed = if kept { None } else { Some(Feed::new(block)?) };
    let mut own: Vec<Buf> = Vec::new();
    if !kept {
        for _ in 0..if stay { a.layers.len() } else { 2.min(a.layers.len()) } {
            own.push(Buf::new(block)?);
        }
    }
    let place = |s: &State, i: usize| match &s.tower {
        Some(t) => t.blocks[i].ptr,
        None => own[i % own.len()].ptr,
    };
    let scale = (hd as f32).powf(-0.5);
    let (n_i, d_i, nh_i, inter_i) = (n as i32, d as i32, nh as i32, inter as i32);
    unsafe {
        if let Some(f) = &feed {
            f.send(0, &a.layers[0], place(s, 0), false)?;
        }
        for (i, l) in a.layers.iter().enumerate() {
            if let Some(f) = &feed {
                if let Some(next) = a.layers.get(i + 1) {
                    f.send(i + 1, next, place(s, i + 1), !stay)?;
                }
                cs::cuStreamWaitEvent(c.stream, f.up[i & 1], 0).result().map_err(derr)?;
            }
            let (off, _) = places(l);
            let w = off.map(|o| place(s, i) + o as u64);
            c.launch(fx.ln, (n as u32, 1), 256, 0, kargs!(x.ptr, at(i, 0), at(i, 2 * d), at(i, 3 * d), a.eps, x16.ptr, n_i, d_i))?;
            for r in (0..n).step_by(TILE) {
                let rows = (n - r).min(TILE);
                mm(c, w[0], x16.ptr + (r * d * 2) as u64, wide.ptr, rows, d, 3 * d, false)?;
                c.launch(
                    fx.split,
                    (rows as u32, nh as u32),
                    hd as u32,
                    0,
                    kargs!(wide.ptr, at(i, 6 * d), cs.ptr, sn.ptr, scale, planes[0].ptr, planes[1].ptr, planes[2].ptr, r as i32, n_i, nh_i),
                )?;
            }
            let (tbl, blocks) = if l.full { (far_at.ptr, far.len() / 3) } else { (near_at.ptr, near.len() / 3) };
            let threads = if cc_major() >= 8 && hd.is_multiple_of(16) { 128 } else { 256 };
            c.launch(fx.attend, (blocks as u32, nh as u32), threads, 0, kargs!(planes[0].ptr, planes[1].ptr, planes[2].ptr, x16.ptr, tbl, n_i, nh_i))?;
            mm(c, w[1], x16.ptr, x.ptr, n, d, d, true)?;
            c.launch(fx.ln, (n as u32, 1), 256, 0, kargs!(x.ptr, at(i, d), at(i, 4 * d), at(i, 5 * d), a.eps, x16.ptr, n_i, d_i))?;
            for r in (0..n).step_by(TILE) {
                let rows = (n - r).min(TILE);
                mm(c, w[2], x16.ptr + (r * d * 2) as u64, wide.ptr, rows, d, inter, false)?;
                c.launch(fx.gelu, ((rows * inter).div_ceil(256) as u32, 1), 256, 0, kargs!(wide.ptr, at(i, 9 * d), (rows * inter) as u64, inter_i))?;
                mm(c, w[3], wide.ptr, x.ptr + (r * d * 4) as u64, rows, inter, d, true)?;
            }
            if let Some(f) = &feed {
                cs::cuEventRecord(f.done[i & 1], c.stream).result().map_err(derr)?;
            }
        }
        let end = a.layers.len();
        c.launch(fx.ln, (n as u32, 1), 256, 0, kargs!(x.ptr, at(end, 0), at(end, d), at(end, 2 * d), a.eps, x16.ptr, n_i, d_i))?;
        c.sync()?;
        drop(planes);
        drop(wide);
        let tail = match s.tower.take() {
            Some(t) => t,
            None => Tower { key: a.key, card: c.ordinal, blocks: own, tail: [Buf::from_slice(a.tail[0])?, Buf::from_slice(a.tail[1])?, Buf::from_slice(a.tail[2])?] },
        };
        let (ad, th) = (a.adapter, a.text_hidden);
        let h: [Buf; 3] = [Buf::new(tokens * 4 * d * 2)?, Buf::new(tokens * ad * 2)?, Buf::new(tokens * ad * 2)?];
        let rows = Buf::new(tokens * th * 4)?;
        c.launch(fx.merge, (tokens as u32, 4), 256, 0, kargs!(x16.ptr, cells.ptr, h[0].ptr, d_i))?;
        for (k, from) in [(0usize, 4 * d), (1, ad)] {
            mm(c, tail.tail[k].ptr, h[k].ptr, h[k + 1].ptr, tokens, from, ad, false)?;
            c.launch(fx.gelu, ((tokens * ad).div_ceil(256) as u32, 1), 256, 0, kargs!(h[k + 1].ptr, 0u64, (tokens * ad) as u64, ad as i32))?;
        }
        super::nemochonk_vit::gemm_f16(c, true, false, th, tokens, ad, 1.0, tail.tail[2].ptr, ad, h[2].ptr, ad, 0.0, rows.ptr, th, true)?;
        let mut out = vec![0f32; tokens * th];
        cu::memcpy_dtoh_async(&mut out, rows.ptr, c.stream).map_err(derr)?;
        c.sync()?;
        drop(feed);
        if stay {
            s.tower = Some(tail);
        }
        if a.prof {
            let how = if kept { "on the card" } else if stay { "read and kept" } else { "through two slots" };
            eprintln!("muse vision cuda: {n} patches in {:.3} s, the matrices {how}", t0.elapsed().as_secs_f64());
        }
        Ok(out)
    }
}
