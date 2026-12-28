//! Drama 3's codebook tower on CUDA: a frame in one graph.
//!
//! The tower's 13 layers are 13 one-layer plans of the hybrid arm, each with
//! its own K/V mirror. Between them lie a norm, a projection of the hidden
//! state and a row of a table; after a residual layer a head and a draw whose
//! code the next layer reads. All of it is recorded into one CUDA graph with
//! the frame's main token in front (`drama3.cu`): the trunk's state and a few
//! numbers go up, ten codes come back. Without it the same frame is 13 round
//! trips and 90 M multiplications on the host.

use super::*;
use crate::drama3::card::{Block, Geometry, PARAMS, TowerIn};

const SRC: &str = include_str!("../drama3.cu");
struct Fx {
    norm: cs::CUfunction,
    first: cs::CUfunction,
    mv: cs::CUfunction,
    pick: cs::CUfunction,
}

struct Layer {
    hnorm: Buf,
    final_norm: Buf,
    hidden_proj: Buf,
    table: Buf,
    head: Option<(Buf, usize)>,
}

pub struct Tower {
    d: usize,
    fx: Fx,
    layers: Vec<Layer>,
    enorm: Buf,
    embed_proj: Buf,
    main_head: (Buf, usize),
    h0: Buf,
    own: Buf,
    params: Buf,
    codes: Buf,
    x: Buf,
    a: Buf,
    t: Buf,
    logits: Buf,
    ci: Buf,
    tab: Buf,
    bytes: u64,
}
unsafe impl Send for Tower {}

impl Tower {
    pub fn new(w: &TowerIn) -> Res<Self> {
        let c = super::super::ctx().ok_or("no CUDA context")?;
        let _st = c.st.lock().unwrap();
        c.current()?;
        let d = w.hidden;
        // `d3_mv` keeps the row it multiplies in the block's shared memory
        if d % 256 != 0 || d > 2048 {
            return Err(format!("a tower of width {d}"));
        }
        let module = compile(SRC, Vec::new(), c.arch)?;
        let fx = Fx { norm: func(module, "d3_norm")?, first: func(module, "d3_first")?, mv: func(module, "d3_mv")?, pick: func(module, "d3_pick")? };
        let layers = w
            .layers
            .iter()
            .map(|l| {
                Ok(Layer {
                    hnorm: Buf::from_slice(&l.hnorm)?,
                    final_norm: Buf::from_slice(&l.final_norm)?,
                    hidden_proj: Buf::from_slice(&l.hidden_proj)?,
                    table: Buf::from_slice(&l.table)?,
                    head: l.head.as_ref().map(|h| Ok::<_, String>((Buf::from_slice(h)?, h.len() / d))).transpose()?,
                })
            })
            .collect::<Res<Vec<_>>>()?;
        let rows = w.main_head.len() / d;
        let words = w.layers.iter().map(|l| l.hidden_proj.len() + l.table.len() + l.head.as_ref().map_or(0, Vec::len)).sum::<usize>() + w.embed_proj.len() + w.main_head.len();
        let f4 = |n: usize| Buf::new(n * 4);
        let me = Self {
            d,
            fx,
            enorm: Buf::from_slice(&w.enorm)?,
            embed_proj: Buf::from_slice(&w.embed_proj)?,
            main_head: (Buf::from_slice(&w.main_head)?, rows),
            h0: f4(d)?,
            own: f4(d)?,
            params: f4(PARAMS)?,
            codes: f4(layers.len())?,
            x: f4(d)?,
            a: f4(d)?,
            t: f4(d)?,
            logits: f4(rows.max(4096))?,
            ci: f4(8 * layers.len())?,
            tab: f4(d)?,
            layers,
            bytes: 2 * words as u64,
        };
        c.resident.fetch_add(me.bytes, Ordering::Relaxed);
        Ok(me)
    }

    /// The frame behind the row at `position`: `h0` is the trunk's state of
    /// it, `own` the sum of its other codes' embeddings, `params` the call's
    /// numbers. The main token's code is -1 at the end of speech. Err(false):
    /// declined before any cache moved.
    pub fn frame(&self, blocks: &[Block], g: &Geometry, h0: &[f32], own: &[f32], params: &[f32; PARAMS], position: usize, hint: usize) -> Result<Vec<i32>, bool> {
        let c = super::super::ctx().ok_or(false)?;
        let (d, n) = (self.d, self.layers.len());
        if blocks.len() != n || h0.len() != d || own.len() != d || position + 1 >= g.cap || g.invf.len() * 2 > d {
            return Err(false);
        }
        let mut st = c.st.lock().unwrap();
        c.current().map_err(|_| false)?;
        let st = &mut *st;
        let no = |hard: bool, e: String| {
            decline("Drama 3's tower", &e);
            hard
        };
        st.prompt_scratch_drop(c).map_err(|e| no(false, e))?;
        let mut plans = Vec::with_capacity(n);
        for b in blocks {
            let one = std::slice::from_ref(&b.layer);
            let p = plan_for(c, st, &b.model, one, 0, None, &[], g.nh, g.nkv, g.hd, g.rd, d, true, g.eps, g.scale, g.invf, position, position + 1, &[]).map_err(|e| no(false, e))?;
            if !matches!(p.layers[0].mix, Mix::Attn(_)) || !p.invf_local.is_empty() || p.own_geom || p.mhc.is_some() || p.stream.is_some() || p.turns.is_some() {
                return Err(no(false, "a layer that is no plain block".into()));
            }
            plans.push(p);
        }
        let mut moved = false;
        for (b, p) in blocks.iter().zip(&plans) {
            admit(c, st, p, std::slice::from_ref(&b.layer), b.kv_id, 0, position, 1, hint, &[false]).map_err(|(hard, e)| no(hard || moved, e))?;
            moved = true;
        }
        self.run(c, st, &plans, blocks, g, h0, own, params, position).map_err(|e| {
            tracing::error!("cuda: Drama 3's tower failed: {e}");
            let _ = c.sync();
            true
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run(&self, c: &'static Ctx, st: &mut State, plans: &[Arc<HPlan>], blocks: &[Block], g: &Geometry, h0: &[f32], own: &[f32], params: &[f32; PARAMS], position: usize) -> Res<Vec<i32>> {
        let n = plans.len();
        let mut books = Vec::with_capacity(n);
        for (p, b) in plans.iter().zip(blocks) {
            books.push(book(c, st, p, b.kv_id, 0, position, 1, false, g.cap, &[false])?);
        }
        // the shared scratch may have moved while the later layers were booked
        let scratch = books[n - 1].scratch;
        // the attention's grid in blocks of keys is recorded with the graph:
        // room for later frames, and in the signature, as `gpu_cuda::hyb` has it
        let grid = books.iter().map(|b| b.grid).max().unwrap_or(1).next_power_of_two().clamp(4, ATTN_NBLK);
        books.iter_mut().for_each(|b| (b.scratch, b.grid) = (scratch, grid));
        let ci: Vec<i32> = books.iter().flat_map(|b| b.ci.iter().copied()).collect();
        let tab = rope_rows(g.invf, std::iter::once(position));
        unsafe {
            cu::memcpy_htod_async(self.ci.ptr, &ci, c.stream).map_err(derr)?;
            cu::memcpy_htod_async(self.tab.ptr, &tab, c.stream).map_err(derr)?;
            cu::memcpy_htod_async(self.h0.ptr, h0, c.stream).map_err(derr)?;
            cu::memcpy_htod_async(self.own.ptr, own, c.stream).map_err(derr)?;
            cu::memcpy_htod_async(self.params.ptr, params, c.stream).map_err(derr)?;
        }
        let body = || unsafe { self.launches(c, plans, &books, g.eps) };
        if graphs_on() {
            let key = (plans[0].id, blocks[0].kv_id, 0, n, true, true, 0xD3A3_0000u64);
            let mut sig: Vec<u64> = vec![self.h0.ptr, grid as u64, scratch[0], scratch[1], scratch[2], scratch[3]];
            for (p, b) in plans.iter().zip(&books) {
                sig.push(p.id);
                sig.extend(b.layers.iter().flatten().copied());
            }
            if st.hyb.graphs.get(&key).is_none_or(|r| r.sig != sig) {
                GRAPH_REC.fetch_add(1, Ordering::Relaxed);
                let exec = unsafe { capture(c, body)? };
                st.hyb.graphs.insert(key, GraphRec { exec, sig });
            }
            GRAPH_RUN.fetch_add(1, Ordering::Relaxed);
            curesult(unsafe { cs::cuGraphLaunch(st.hyb.graphs[&key].exec, c.stream) }, "graph launch")?;
        } else {
            body()?;
        }
        let mut codes = vec![0i32; n - self.shared() + 1];
        unsafe { cu::memcpy_dtoh_async(codes.as_mut_slice(), self.codes.ptr, c.stream).map_err(derr)? };
        c.sync()?;
        Ok(codes)
    }

    /// Layers without a head, all of which read the main token's code.
    fn shared(&self) -> usize {
        self.layers.iter().take_while(|l| l.head.is_none()).count()
    }

    unsafe fn launches(&self, c: &Ctx, plans: &[Arc<HPlan>], books: &[Book], eps: f32) -> Res<()> {
        let (d_i, nul, zero) = (self.d as i32, 0u64, 0i32);
        let (codes, shared, fx) = (self.codes.ptr, self.shared(), &self.fx);
        let mv = |w: &Buf, x: &Buf, rows: usize, add: u64, table: u64, slot: i32, y: u64| -> Res<()> {
            let rows_i = rows as i32;
            unsafe { c.launch(fx.mv, (rows.div_ceil(16) as u32, 1), 256, 0, kargs!(w.ptr, x.ptr, rows_i, d_i, add, table, codes, slot, y)) }
        };
        let pick = |rows: usize, slot: i32| -> Res<()> {
            let rows_i = rows as i32;
            unsafe { c.launch(fx.pick, (1, 1), 1024, 0, kargs!(self.logits.ptr, rows_i, self.params.ptr, codes, slot)) }
        };
        let norm = |h: u64, w1: u64, w2: u64| -> Res<()> { unsafe { c.launch(fx.norm, (1, 1), 512, 0, kargs!(h, w1, w2, self.a.ptr, self.x.ptr, d_i, eps)) } };
        mv(&self.main_head.0, &self.h0, self.main_head.1, nul, nul, zero, self.logits.ptr)?;
        pick(self.main_head.1, 0)?;
        let l0 = &self.layers[0];
        unsafe { c.launch(fx.first, (1, 1), 512, 0, kargs!(l0.table.ptr, codes, self.own.ptr, self.enorm.ptr, self.a.ptr, d_i, eps))? };
        mv(&self.embed_proj, &self.a, self.d, nul, nul, zero, self.t.ptr)?;
        norm(self.h0.ptr, nul, l0.hnorm.ptr)?;
        mv(&l0.hidden_proj, &self.x, self.d, self.t.ptr, nul, zero, plans[0].h.ptr)?;
        for (l, (p, b)) in plans.iter().zip(books).enumerate() {
            unsafe { launch(c, p, b, 1, false, self.ci.ptr + (l * 32) as u64, self.tab.ptr, &[])? };
            let next = self.layers.get(l + 1);
            norm(p.h.ptr, self.layers[l].final_norm.ptr, next.map_or(nul, |n| n.hnorm.ptr))?;
            if let Some((w, rows)) = &self.layers[l].head {
                mv(w, &self.a, *rows, nul, nul, zero, self.logits.ptr)?;
                pick(*rows, (l - shared + 1) as i32)?;
            }
            if let Some(n) = next {
                // (the end of speech reads row 0: its frame is not used)
                mv(&n.hidden_proj, &self.x, self.d, nul, n.table.ptr, (l + 1).saturating_sub(shared) as i32, plans[l + 1].h.ptr)?;
            }
        }
        Ok(())
    }
}

impl Drop for Tower {
    fn drop(&mut self) {
        if let Some(c) = super::super::ctx() {
            c.resident.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}
