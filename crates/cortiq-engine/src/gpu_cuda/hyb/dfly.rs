//! DFly2.1 on CUDA, the block drafter in Hy4.1-flash's file, beside the hybrid
//! arm whose kernels it uses (`hy4::spec_round`).
//!
//! Its five layers keep no cache of their own past: each reads the latent
//! cache of one of the target's sparse layers (`DsaState::lat`) at the
//! positions that layer's indexer chose for the last row that held
//! (`DsaState::sel`), and the block's rows before its own. The matrices go
//! through the tensor-core matvec, the scores over the chosen positions and
//! their mixture through cuBLAS in f16, the rest is `dfly.cu`.

use super::*;

const SRC: &str = include_str!("../dfly.cu");
/// The block's rows: the last token and a mask for each further draft.
pub const ROWS: usize = 7;

pub struct LayerIn<'a> {
    /// The target's layer whose cache and choice it reads.
    pub target: usize,
    pub in_norm: &'a [f32],
    pub post_norm: &'a [f32],
    pub q_a: GraphW<'a>,
    pub q_a_norm: &'a [f32],
    pub q_b: GraphW<'a>,
    pub kv_a: GraphW<'a>,
    pub kv_a_norm: &'a [f32],
    /// kv_b `[nh (nope + v)][lora]` in f32.
    pub kv_b: &'a [f32],
    pub gate: GraphW<'a>,
    pub o: GraphW<'a>,
    pub o_norm: &'a [f32],
    pub sinks: &'a [f32],
    pub mlp: [GraphW<'a>; 3],
}

pub struct SpecIn<'a> {
    pub hs: usize,
    pub nh: usize,
    pub rope: usize,
    pub nope: usize,
    pub vd: usize,
    pub lora: usize,
    pub scale: f32,
    pub eps: f32,
    pub inv_freq: &'a [f32],
    pub ffn: usize,
    pub layers: Vec<LayerIn<'a>>,
    pub norm: &'a [f32],
    pub enorm: &'a [f32],
    pub hnorm: &'a [f32],
    pub eh: GraphW<'a>,
    /// The three gates of the fused row, one after another.
    pub gates: &'a [f32],
    pub hidden_norm: &'a [f32],
    pub embed_norm: &'a [f32],
    /// The correction's gate, up, down and out.
    pub fix: [GraphW<'a>; 4],
    pub fix_ffn: usize,
    pub rank: usize,
    pub slot_scale: &'a [f32],
    /// The confidence head over `[hidden | low]`, and its bias.
    pub conf: &'a [f32],
    pub conf_b: f32,
    pub head: GraphW<'a>,
    pub vocab: usize,
}

struct Fx {
    fuse: cs::CUfunction,
    plus: cs::CUfunction,
    add: cs::CUfunction,
    own: cs::CUfunction,
    query: cs::CUfunction,
    gather: cs::CUfunction,
    soft: cs::CUfunction,
    out: cs::CUfunction,
    norm: cs::CUfunction,
    low: cs::CUfunction,
}

struct Layer {
    target: usize,
    in_norm: Buf,
    post_norm: Buf,
    qa_norm: Buf,
    kva_norm: Buf,
    wk: Buf,
    o_norm: Buf,
    sinks: Buf,
    /// q_a, kv_a and the output gate over the layer's input.
    ms_in: MmaSet,
    ms_qb: MmaSet,
    ms_o: MmaSet,
    ms_gu: MmaSet,
    ms_down: MmaSet,
}

pub struct Dev {
    hs: usize,
    nh: usize,
    rope: usize,
    nope: usize,
    vd: usize,
    lora: usize,
    qa: usize,
    scale: f32,
    eps: f32,
    ffn: usize,
    fix_ffn: usize,
    rank: usize,
    vocab: usize,
    inv: Vec<f32>,
    slot_scale: Vec<f32>,
    conf_b: f32,
    fx: Fx,
    hfx: Arc<HFuncs>,
    layers: Vec<Layer>,
    norms: [Buf; 5],
    gates: Buf,
    conf_w: Buf,
    ms_eh: MmaSet,
    ms_fgu: MmaSet,
    ms_fdown: MmaSet,
    /// The correction's own product, a place's row of the logits each.
    ms_fout: Vec<MmaSet>,
    ms_head: MmaSet,
    /// The rows as the matvec reads them, and the middle of an FFN.
    p: [Buf; 2],
    pstride: usize,
    mid: [Buf; 2],
    h: Buf,
    /// Two embeddings from the host: what a round trip brings.
    e: Buf,
    fused: Buf,
    qab: Buf,
    kva: Buf,
    gate: Buf,
    q: Buf,
    qs: Buf,
    own: Buf,
    tab: Buf,
    lat16: Buf,
    s: Buf,
    pr: Buf,
    o: Buf,
    y: Buf,
    low: Buf,
    logits: Buf,
    /// A place's draft and its confidence, side by side.
    said: Buf,
}
unsafe impl Send for Dev {}

impl Dev {
    /// The drafter's matrices onto the card. Needs the hybrid arm's kernels
    /// (a call of the target before it). `most`: positions a row reads at most.
    pub fn new(model: &Arc<CmfModel>, s: &SpecIn, most: usize) -> Res<Self> {
        let c = super::super::ctx().ok_or("no CUDA context")?;
        let mut st = c.st.lock().unwrap();
        c.current()?;
        let st = &mut *st;
        let hfx = st.hyb.funcs.values().next().cloned().ok_or("the hybrid kernels are not built yet")?;
        st.prompt_scratch_drop(c)?;
        let (hs, nh, lora, rope, nope, vd) = (s.hs, s.nh, s.lora, s.rope, s.nope, s.vd);
        let qa = s.layers.first().map_or(0, |l| l.q_a_norm.len());
        if qa == 0 || rope % 2 != 0 || s.inv_freq.len() < rope / 2 || s.gates.len() != 3 * hs || s.conf.len() != hs + s.rank || s.slot_scale.len() < ROWS
            || s.layers.iter().any(|l| l.q_a_norm.len() != qa || l.kv_a_norm.len() != lora || l.kv_b.len() != nh * (nope + vd) * lora || l.sinks.len() != nh)
        {
            return Err("a DFly geometry the CUDA block does not take".into());
        }
        let module = compile(SRC, Vec::new(), c.arch)?;
        let fx = Fx {
            fuse: func(module, "fy_fuse")?,
            plus: func(module, "fy_plus")?,
            add: func(module, "fy_add")?,
            own: func(module, "fy_own")?,
            query: func(module, "fy_query")?,
            gather: func(module, "fy_gather")?,
            soft: func(module, "fy_soft")?,
            out: func(module, "fy_out")?,
            norm: func(module, "fy_norm")?,
            low: func(module, "fy_low")?,
        };
        let f4 = |n: usize| Buf::new(n * 4);
        let pstride = (2 * hs).max(nh * vd).max(qa);
        let midw = s.ffn.max(s.fix_ffn);
        let (p, mid) = ([Buf::new(ROWS * pstride * 2)?, Buf::new(ROWS * pstride * 2)?], [Buf::new(ROWS * midw * 2)?, Buf::new(ROWS * midw * 2)?]);
        let (qab, kva, gate, q) = (f4(ROWS * qa)?, f4(ROWS * (lora + rope))?, f4(ROWS * nh * vd)?, f4(ROWS * nh * (rope + nope))?);
        let (y, fused, low, logits) = (f4(ROWS * hs)?, f4(hs)?, f4(s.rank)?, f4(ROWS * s.vocab)?);
        // the drafter's matrices in one allocation
        let one = |w: &GraphW, rows: usize, cols: usize| laid_bytes(model, w.idx, rows, cols, 1);
        let pair = |w: &GraphW, rows: usize, cols: usize| laid_bytes(model, w.idx, 2 * rows, cols, 2);
        let need = s
            .layers
            .iter()
            .map(|l| {
                one(&l.q_a, qa, hs) + one(&l.kv_a, lora + rope, hs) + one(&l.gate, nh * vd, hs) + one(&l.q_b, nh * (rope + nope), qa) + one(&l.o, hs, nh * vd)
                    + pair(&l.mlp[0], s.ffn, hs) + one(&l.mlp[2], hs, s.ffn)
            })
            .sum::<usize>()
            + one(&s.eh, hs, 2 * hs)
            + pair(&s.fix[0], s.fix_ffn, 2 * hs)
            + one(&s.fix[2], s.rank, s.fix_ffn)
            + one(&s.fix[3], s.vocab, s.rank);
        let _arena = arena_open(st, need)?;
        let mut layers = Vec::with_capacity(s.layers.len());
        for l in &s.layers {
            let qam = hmat(c, st, model, &l.q_a, qa, hs)?;
            let kvm = hmat(c, st, model, &l.kv_a, lora + rope, hs)?;
            let gm = hmat(c, st, model, &l.gate, nh * vd, hs)?;
            let qbm = hmat(c, st, model, &l.q_b, nh * (rope + nope), qa)?;
            let om = hmat(c, st, model, &l.o, hs, nh * vd)?;
            let gum = hmat_pair(c, st, model, &l.mlp[0], &l.mlp[1], s.ffn, hs)?;
            let dm = hmat(c, st, model, &l.mlp[2], hs, s.ffn)?;
            let wk: Vec<u16> = l.kv_b.iter().map(|&x| cortiq_core::quant::f32_to_f16(x)).collect();
            layers.push(Layer {
                target: l.target,
                in_norm: Buf::from_slice(l.in_norm)?,
                post_norm: Buf::from_slice(l.post_norm)?,
                qa_norm: Buf::from_slice(l.q_a_norm)?,
                kva_norm: Buf::from_slice(l.kv_a_norm)?,
                wk: Buf::from_slice(&wk)?,
                o_norm: Buf::from_slice(l.o_norm)?,
                sinks: Buf::from_slice(l.sinks)?,
                ms_in: mmaset(&[(&qam, qab.ptr, 0, qa, qa), (&kvm, kva.ptr, 0, lora + rope, lora + rope), (&gm, gate.ptr, 0, nh * vd, nh * vd)])?,
                ms_qb: mmaset(&[(&qbm, q.ptr, 0, nh * (rope + nope), nh * (rope + nope))])?,
                ms_o: mmaset(&[(&om, y.ptr, 0, hs, hs)])?,
                ms_gu: mmaset_pair(&gum, mid[0].ptr, mid[1].ptr, s.ffn)?,
                ms_down: mmaset(&[(&dm, y.ptr, 0, hs, hs)])?,
            });
        }
        let ehm = hmat(c, st, model, &s.eh, hs, 2 * hs)?;
        let fgu = hmat_pair(c, st, model, &s.fix[0], &s.fix[1], s.fix_ffn, 2 * hs)?;
        let fdm = hmat(c, st, model, &s.fix[2], s.rank, s.fix_ffn)?;
        let fom = hmat(c, st, model, &s.fix[3], s.vocab, s.rank)?;
        let hm = hmat(c, st, model, &s.head, s.vocab, hs)?;
        let at = |r: usize| logits.ptr + (r * s.vocab * 4) as u64;
        Ok(Self {
            hs,
            nh,
            rope,
            nope,
            vd,
            lora,
            qa,
            scale: s.scale,
            eps: s.eps,
            ffn: s.ffn,
            fix_ffn: s.fix_ffn,
            rank: s.rank,
            vocab: s.vocab,
            inv: s.inv_freq[..rope / 2].to_vec(),
            slot_scale: s.slot_scale.to_vec(),
            conf_b: s.conf_b,
            fx,
            hfx,
            layers,
            norms: [Buf::from_slice(s.norm)?, Buf::from_slice(s.enorm)?, Buf::from_slice(s.hnorm)?, Buf::from_slice(s.hidden_norm)?, Buf::from_slice(s.embed_norm)?],
            gates: Buf::from_slice(s.gates)?,
            conf_w: Buf::from_slice(s.conf)?,
            ms_eh: mmaset(&[(&ehm, fused.ptr, 0, hs, hs)])?,
            ms_fgu: mmaset_pair(&fgu, mid[0].ptr, mid[1].ptr, s.fix_ffn)?,
            ms_fdown: mmaset(&[(&fdm, low.ptr, 0, s.rank, s.rank)])?,
            ms_fout: (0..ROWS).map(|r| mmaset(&[(&fom, at(r), at(r), s.vocab, s.vocab)])).collect::<Res<_>>()?,
            ms_head: mmaset(&[(&hm, logits.ptr, 0, s.vocab, s.vocab)])?,
            p,
            pstride,
            mid,
            h: f4(ROWS * hs)?,
            e: f4(2 * hs)?,
            fused,
            qab,
            kva,
            gate,
            q,
            qs: Buf::new(ROWS * nh * (lora + rope) * 2)?,
            own: f4(ROWS * (lora + rope))?,
            tab: f4(ROWS * rope)?,
            lat16: Buf::new(most * (lora + rope) * 2)?,
            s: f4(ROWS * nh * most)?,
            pr: Buf::new(ROWS * nh * most * 2)?,
            o: f4(ROWS * nh * lora)?,
            y,
            low,
            logits,
            said: f4(2)?,
        })
    }

    /// The drafts behind `last`, the token at position `pos`: `target` is the
    /// target's state (after its final norm) at `pos - 1`, row `row` of its
    /// last call; `embed` writes a token's embedding, `mask` is the mask's.
    /// After each draft `more` hears all of them with their chances and says
    /// whether to go on.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        kv_id: u64,
        pos: usize,
        row: usize,
        last: u32,
        target: &[f32],
        mask: &[f32],
        embed: &dyn Fn(u32, &mut [f32]),
        n: usize,
        mut more: impl FnMut(&[(u32, f32)]) -> bool,
    ) -> Res<Vec<(u32, f32)>> {
        let c = super::super::ctx().ok_or("no CUDA context")?;
        let (hs, nh, w, n) = (self.hs, self.nh, self.lora + self.rope, n.min(ROWS));
        if n == 0 || target.len() != hs || mask.len() != hs {
            return Err("a DFly block of no rows".into());
        }
        let st = c.st.lock().unwrap();
        c.current()?;
        let (fx, fy) = (&self.hfx, &self.fx);
        let (hs_i, eps, zero, nul) = (hs as i32, self.eps, 0i32, 0u64);
        let (nh_i, rope_i, nope_i, vd_i, lora_i, w_i, rows_i) = (nh as i32, self.rope as i32, self.nope as i32, self.vd as i32, self.lora as i32, w as i32, n as i32);
        let pl = |stride: usize| Planes { p0: self.p[0].ptr, p1: self.p[1].ptr, p2: self.p[1].ptr, stride };
        let mid = |stride: usize| Planes { p0: self.mid[0].ptr, p1: self.mid[1].ptr, p2: self.mid[1].ptr, stride };
        let grid = (hs.div_ceil(256) as u32, n as u32);
        // the block: the last token, then masks; behind it what the fusion reads
        let mut first = vec![0f32; 2 * hs];
        embed(last, &mut first[..hs]);
        first[hs..].copy_from_slice(target);
        let mut block = Vec::with_capacity(n * hs);
        block.extend_from_slice(&first[..hs]);
        for _ in 1..n {
            block.extend_from_slice(mask);
        }
        let tab = super::rope_rows(&self.inv, pos..pos + n);
        let half = |at: usize, x: u64, nw: &Buf| -> Res<()> {
            let off = (at * hs * 2) as u64;
            unsafe { c.launch(fy.norm, (1, 1), 1024, 0, kargs!(x, nw.ptr, hs_i, eps, self.p[0].ptr + off, self.p[1].ptr + off)) }
        };
        unsafe {
            cu::memcpy_htod_async(self.h.ptr, &block, c.stream).map_err(derr)?;
            cu::memcpy_htod_async(self.e.ptr, &first, c.stream).map_err(derr)?;
            cu::memcpy_htod_async(self.tab.ptr, &tab, c.stream).map_err(derr)?;
            half(0, self.e.ptr, &self.norms[1])?;
            half(1, self.e.ptr + (hs * 4) as u64, &self.norms[2])?;
            self.ms_eh.run(c, fx, &pl(2 * hs), 2 * hs, 1)?;
            c.launch(fy.fuse, (hs.div_ceil(256) as u32, n.min(3) as u32), 256, 0, kargs!(self.h.ptr, self.fused.ptr, self.gates.ptr, hs_i))?;
            for l in &self.layers {
                let d = st.hyb.dsa.get(&(kv_id, l.target)).ok_or("the target's sparse cache is not on this card")?;
                let kept = d.kept.as_ref().ok_or("the target's choice of positions was not kept")?;
                let (sel, ns) = kept.row(row, pos)?;
                if ns * w * 2 > self.lat16.bytes {
                    return Err(format!("{ns} positions past the block's room"));
                }
                let ns_i = ns as i32;
                let norm = |nw: &Buf| -> Res<()> {
                    let ps_i = self.pstride as i32;
                    c.launch(fx.rmsnorm2, (hs.div_ceil(1024) as u32, n as u32), 256, 0, kargs!(self.h.ptr, nw.ptr, nul, hs_i, eps, zero, self.p[0].ptr, self.p[1].ptr, self.p[1].ptr, ps_i))
                };
                norm(&l.in_norm)?;
                l.ms_in.run(c, fx, &pl(self.pstride), hs, n)?;
                let (qa_i, sc) = (self.qa as i32, self.scale);
                c.launch(fx.mla_lat, (n as u32, 1), 256, 0, kargs!(self.qab.ptr, qa_i, l.qa_norm.ptr, qa_i, eps, self.p[0].ptr, self.p[1].ptr, qa_i))?;
                l.ms_qb.run(c, fx, &pl(self.qa), self.qa, n)?;
                c.launch(fy.own, (n as u32, 1), 256, 0, kargs!(self.kva.ptr, l.kva_norm.ptr, lora_i, rope_i, eps, self.tab.ptr, self.own.ptr))?;
                c.launch(fy.query, (nh as u32, n as u32), 256, 0, kargs!(self.q.ptr, l.wk.ptr, self.tab.ptr, nh_i, rope_i, nope_i, vd_i, lora_i, sc, self.qs.ptr))?;
                c.launch(fy.gather, (ns.div_ceil(8) as u32, 1), 256, 0, kargs!(d.lat.ptr, sel, ns_i, w_i, self.lat16.ptr))?;
                let nq = n * nh;
                c.gemm(true, false, ns, nq, w, 1.0, self.lat16.ptr, w, self.qs.ptr, w, 0.0, self.s.ptr, ns, Gemm::Half)?;
                c.launch(fy.soft, (nq as u32, 1), 256, 0, kargs!(self.s.ptr, ns_i, self.qs.ptr, self.own.ptr, l.sinks.ptr, nh_i, lora_i, rope_i, self.pr.ptr, self.o.ptr))?;
                c.gemm(false, false, self.lora, nq, ns, 1.0, self.lat16.ptr, w, self.pr.ptr, ns, 1.0, self.o.ptr, self.lora, Gemm::Half)?;
                let ow = nh * self.vd;
                let ow_i = ow as i32;
                c.launch(fy.out, ((n * ow).div_ceil(8) as u32, 1), 256, 0, kargs!(self.o.ptr, l.wk.ptr, self.gate.ptr, rows_i, nh_i, nope_i, vd_i, lora_i, self.p[0].ptr, self.p[1].ptr, ow_i))?;
                l.ms_o.run(c, fx, &pl(ow), ow, n)?;
                c.launch(fy.add, (n as u32, 1), 256, 0, kargs!(self.h.ptr, self.y.ptr, l.o_norm.ptr, hs_i, eps))?;
                norm(&l.post_norm)?;
                l.ms_gu.run(c, fx, &pl(self.pstride), hs, n)?;
                l.ms_down.run(c, fx, &mid(self.ffn), self.ffn, n)?;
                c.launch(fy.plus, grid, 256, 0, kargs!(self.h.ptr, self.y.ptr, hs_i))?;
            }
            // the last norm in place, the target's head over every row
            let ps_i = self.pstride as i32;
            c.launch(fx.rmsnorm2, (hs.div_ceil(1024) as u32, n as u32), 256, 0, kargs!(self.h.ptr, self.norms[0].ptr, self.y.ptr, hs_i, eps, zero, self.p[0].ptr, self.p[1].ptr, self.p[1].ptr, ps_i))?;
            self.ms_head.run(c, fx, &pl(self.pstride), hs, n)?;
            let mut out: Vec<(u32, f32)> = Vec::with_capacity(n);
            let mut prev = first;
            for s in 0..n {
                if s > 0 {
                    embed(out[s - 1].0, &mut prev[..hs]);
                    cu::memcpy_htod_async(self.e.ptr, &prev[..hs], c.stream).map_err(derr)?;
                }
                let h = self.y.ptr + (s * hs * 4) as u64;
                half(0, h, &self.norms[3])?;
                half(1, self.e.ptr, &self.norms[4])?;
                self.ms_fgu.run(c, fx, &pl(2 * hs), 2 * hs, 1)?;
                self.ms_fdown.run(c, fx, &mid(self.fix_ffn), self.fix_ffn, 1)?;
                let (sc, rank_i, cb, conf) = (self.slot_scale[s], self.rank as i32, self.conf_b, self.said.ptr + 4);
                c.launch(fy.low, (1, 1), 256, 0, kargs!(self.low.ptr, sc, rank_i, h, hs_i, self.conf_w.ptr, cb, self.p[0].ptr, self.p[1].ptr, conf))?;
                self.ms_fout[s].run(c, fx, &pl(self.rank), self.rank, 1)?;
                let (at, vo_i, zero) = (self.logits.ptr + (s * self.vocab * 4) as u64, self.vocab as i32, 0i32);
                c.launch(fx.argmax, (1, 1), 1024, 0, kargs!(at, vo_i, vo_i, self.said.ptr, zero))?;
                let mut said = [0u32; 2];
                cu::memcpy_dtoh_async(&mut said, self.said.ptr, c.stream).map_err(derr)?;
                c.sync()?;
                out.push((said[0], f32::from_bits(said[1])));
                if s + 1 < n && !more(&out) {
                    break;
                }
            }
            Ok(out)
        }
    }
}
