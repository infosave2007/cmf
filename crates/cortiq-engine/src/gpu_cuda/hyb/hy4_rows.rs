//! Hy4-flash's rows many at a time on CUDA: the arms the hybrid prompt path
//! (`big`) needs for it, and its sparse layers past the positions they read
//! whole (`attend`), for a prompt chunk and for a decode step alike.
//!
//! The small path took a prompt 16 rows a call and a sparse layer a row at a
//! time, a block a head over the whole selection: 315 rows a second on an RTX
//! PRO 6000, and past position 2048 a token took 35 ms instead of 14. Here the
//! index scores, the attention's scores and mixtures and the values are GEMMs,
//! a row a batch of them. `CMF_HY4_ROWS=0`: the small path as it was.

use super::*;

const SRC: &str = include_str!("../hy4_rows.cu");

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HY4_ROWS").as_deref() != Ok("0"))
}

/// A layer whose arms the prompt path has kernels for here: Hy4-flash's identity streams.
pub fn layer(l: &HLayer) -> bool {
    on() && l.mhc.as_ref().is_some_and(|m| m.ihc.is_some())
}

pub struct Fx {
    query: cs::CUfunction,
    score: cs::CUfunction,
    pick: cs::CUfunction,
    gather: cs::CUfunction,
    soft: cs::CUfunction,
    out: cs::CUfunction,
    out2: cs::CUfunction,
    gate: cs::CUfunction,
}
unsafe impl Send for Fx {}
unsafe impl Sync for Fx {}

impl Fx {
    pub fn new(c: &Ctx) -> Res<Self> {
        let m = compile(SRC, Vec::new(), c.arch)?;
        Ok(Fx {
            query: func(m, "hr_query")?,
            score: func(m, "hr_score")?,
            pick: func(m, "hr_pick")?,
            gather: func(m, "hr_gather")?,
            soft: func(m, "hr_soft")?,
            out: func(m, "hr_out")?,
            out2: func(m, "hr_out2")?,
            gate: func(m, "hr_gate")?,
        })
    }

    /// f16 rows `x` (`n` values) times the sigmoid of `gate`.
    pub unsafe fn gated(&self, c: &Ctx, x: u64, gate: u64, n: usize) -> Res<()> {
        let n64 = n as u64;
        unsafe { c.launch(self.gate, (n.div_ceil(256) as u32, 1), 256, 0, kargs!(x, gate, n64)) }
    }
}

/// The widths of a stack's sparse layers.
#[derive(Clone, Copy)]
pub struct Geo {
    pub nh: usize,
    pub lora: usize,
    pub rope: usize,
    pub vd: usize,
    pub ih: usize,
    pub topk: usize,
}

/// Room for `m` rows of `attend` at a time, `n` in a call.
#[derive(Clone, Copy)]
pub struct Room {
    m: usize,
    /// Index scores (f32) a pass may hold, all heads.
    scores: usize,
    heads: u64,
    sc: u64,
    c32: u64,
    q: u64,
    g: u64,
    s: u64,
    p: u64,
    inv: u64,
    o: u64,
    v: u64,
}

/// A pass's index scores: every group of a million positions, a row's heads.
const GROUPS: usize = 1 << 18;

impl Room {
    fn sizes(g: &Geo, n: usize, m: usize, groups: usize) -> [usize; 10] {
        let w = g.lora + g.rope;
        [
            groups * g.ih * 4,
            groups * 4,
            n * g.nh * w * 4,
            n * g.nh * w * 2,
            m * g.topk * w * 2,
            m * g.nh * g.topk * 4,
            m * g.nh * g.topk * 2,
            m * g.nh * 4,
            m * g.nh * g.lora * 4,
            m * g.nh * g.vd * 4,
        ]
    }

    fn at(m: usize, scores: usize, p: [u64; 10]) -> Self {
        let [heads, sc, c32, q, g, s, pr, inv, o, v] = p;
        Room { m, scores, heads, sc, c32, q, g, s, p: pr, inv, o, v }
    }

    /// The prompt path's, among its other buffers: a chunk of `b` rows ending at `upto`.
    pub fn prompt(c: &Ctx, st: &mut State, g: &Geo, b: usize, upto: usize, kp: usize) -> Res<Self> {
        let m = if crate::gpu::tight_card() { 16 } else { 64 }.min(b);
        // the groups a pass scores: `m` rows' while they fit, one row's at least
        let np = (upto / kp).max(1);
        let groups = (np * m).min(GROUPS.max(np));
        let z = Self::sizes(g, b, m, groups);
        let names = ["hb_r_h", "hb_r_c", "hb_r_l", "hb_r_q", "hb_r_g", "hb_r_s", "hb_r_p", "hb_r_i", "hb_r_o", "hb_r_v"];
        let mut p = [0u64; 10];
        for k in 0..10 {
            p[k] = st.scr(c, names[k], z[k])?;
        }
        Ok(Self::at(m, groups * g.ih, p))
    }
}

/// The small path's room, held by its plan.
pub struct Held {
    pub fx: Arc<Fx>,
    pub room: Room,
    _all: Buf,
}

impl Held {
    pub fn new(fx: Arc<Fx>, g: &Geo) -> Res<Self> {
        let m = if crate::gpu::tight_card() { 2 } else { 8 };
        let z = Self::pad(Room::sizes(g, NMAX, m, GROUPS));
        let all = Buf::new(z.iter().sum())?;
        let (mut p, mut at) = ([0u64; 10], all.ptr);
        for k in 0..10 {
            p[k] = at;
            at += z[k] as u64;
        }
        Ok(Held { fx, room: Room::at(m, GROUPS * g.ih, p), _all: all })
    }

    fn pad(z: [usize; 10]) -> [usize; 10] {
        z.map(|b| b.next_multiple_of(256))
    }
}

/// A call's rows of one sparse layer.
pub struct Rows {
    pub n: usize,
    pub pos0: usize,
    /// The heads' queries (f32), a row `qs` apart, a head `hd`: `[rope | nope]`.
    pub q: u64,
    pub qs: usize,
    pub hd: usize,
    /// The index queries `[n][ih][id]` (turned here) and the rows that hold the heads' weights.
    pub iq: u64,
    pub xk: u64,
    pub xs: usize,
    pub tab: u64,
    pub gate: u64,
    pub lat: u64,
    pub pooled: u64,
    /// Where the choices go, a row `topk + kp` apart, and their counts.
    pub sel: u64,
    pub nsel: u64,
}

/// The heads' rows for the output product.
pub enum Out {
    Half(u64),
    Planes(u64, u64, usize),
}

/// A strided batch of GEMMs, `a` and `b` both f16 or both f32, f32 out.
#[allow(clippy::too_many_arguments)]
unsafe fn gemms(c: &Ctx, half: bool, ta: bool, (m, n, k): (usize, usize, usize), alpha: f32, a: (u64, usize, usize), b: (u64, usize, usize), y: (u64, usize, usize), count: usize) -> Res<()> {
    use super::super::bl;
    let op = |t| if t { bl::cublasOperation_t::CUBLAS_OP_T } else { bl::cublasOperation_t::CUBLAS_OP_N };
    let ty = if half { bl::cudaDataType::CUDA_R_16F } else { bl::cudaDataType::CUDA_R_32F };
    let beta = 0.0f32;
    let st = unsafe {
        bl::cublasGemmStridedBatchedEx(
            c.blas,
            op(ta),
            op(false),
            m as i32,
            n as i32,
            k as i32,
            std::ptr::from_ref(&alpha).cast(),
            a.0 as *const c_void,
            ty,
            a.1 as i32,
            a.2 as i64,
            b.0 as *const c_void,
            ty,
            b.1 as i32,
            b.2 as i64,
            std::ptr::from_ref(&beta).cast(),
            y.0 as *mut c_void,
            bl::cudaDataType::CUDA_R_32F,
            y.1 as i32,
            y.2 as i64,
            count as i32,
            bl::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            bl::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    };
    match st as u32 {
        0 => Ok(()),
        _ => Err(format!("cuBLAS batched gemm {count} x {m}x{n}x{k}: {st:?}")),
    }
}

/// The indexer's caches at the call's rows and the groups they complete: `kva`
/// the latent and the shared key (`ks` apart), `xk` the token keys.
#[allow(clippy::too_many_arguments)]
pub unsafe fn caches(c: &Ctx, st: &mut State, fx: &HFuncs, ml: &MlaL, ds: &DsaL, hx: &HyIx, key: (u64, usize), kva: u64, ks: usize, xk: u64, xs: usize, tab: u64, eps: f32, pos0: usize, n: usize) -> Res<()> {
    let s = st.hyb.dsa.get_mut(&key).ok_or("DSA caches missing")?;
    if s.next_pos != pos0 && pos0 != 0 {
        return Err(format!("DSA state of layer {} is at row {}, the chunk at {pos0}", key.1, s.next_pos));
    }
    s.next_pos = pos0 + n;
    if let Some(k) = &mut s.kept {
        // the drafter reads the choice of a step or a check, not of a chunk
        k.n = 0;
    }
    let (lat, ikc, pooled) = (s.lat.ptr, s.ikc.ptr, s.pooled.ptr);
    let (ks_i, lora_i, rope_i, xs_i, id_i, pos_i) = (ks as i32, ml.lora as i32, hx.rope as i32, xs as i32, ds.id as i32, pos0 as i32);
    unsafe { c.launch(fx.hy4_put, (n as u32, 1), 256, 0, kargs!(kva, ks_i, ml.kv_a_norm.ptr, lora_i, rope_i, eps, xk, xs_i, ds.k_norm.ptr, id_i, tab, lat, ikc, pos_i))? };
    let (p0, p1) = (pos0 / ds.kp, (pos0 + n) / ds.kp);
    if p1 > p0 {
        let (p0_i, kp_i) = (p0 as i32, ds.kp as i32);
        let turns = match crate::hy4::picture_turns(&hx.inv, (p0..p1).map(|g| g * ds.kp)) {
            Some(t) => {
                let at = st.scr(c, "hb_r_t", t.len() * 4)?;
                unsafe { cu::memcpy_htod_async(at, &t, c.stream).map_err(derr)? };
                at
            }
            None => 0u64,
        };
        unsafe {
            let pthr = if ds.id == 128 && ds.kp <= 8 { 512 } else { ds.id as u32 };
            c.launch(
                fx.hy4_pool,
                ((p1 - p0) as u32, 1),
                pthr,
                ds.id * 4,
                kargs!(ikc, hx.kv.ptr, hx.kg.ptr, ds.ape.ptr, hx.knw.ptr, eps, hx.invf.ptr, turns, rope_i, pooled, p0_i, kp_i, id_i),
            )?;
        }
    }
    Ok(())
}

/// Whether a pass over `plan` may hold rows of several conversations: every layer Hy4-flash's attention, in this form.
pub fn shares(plan: &HPlan) -> bool {
    let held = plan.dsa.as_ref().is_none_or(|d| d.held.is_some());
    held && plan.dash.is_none() && plan.vres.is_none() && plan.layers.iter().all(|l| matches!(&l.mix, Mix::Attn(a) if a.ogate && a.mla.as_ref().is_some_and(|m| m.dsa.as_ref().is_none_or(|d| d.hy.is_some()))))
}

/// A call's rows into the caches: the latents and the rotated shared keys, the token keys, and the groups they complete.
/// When `cip` is `Some(ci)` (and there are no vision turns), launches graph-safe `hy_hy4_put_ci` + `hy_hy4_pool_ci`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn keys(c: &Ctx, fx: &HFuncs, (ml, ds, hx): (&MlaL, &DsaL, &HyIx), dc: &DsaCall, kva: u64, xk: u64, xs: usize, tab: u64, eps: f32, n: usize, cip: Option<u64>) -> Res<()> {
    let (st_i, lora_i, rope_i) = ((ml.lora + ml.rope) as i32, ml.lora as i32, hx.rope as i32);
    let (xs_i, id_i, pos_i) = (xs as i32, ds.id as i32, dc.pos0 as i32);
    let pthr = if ds.id == 128 && ds.kp <= 8 { 512 } else { ds.id as u32 };
    unsafe {
        if let Some(ci) = cip {
            let (n_i, kp_i, zero_u) = (n as i32, ds.kp as i32, 0u64);
            let grid = ((n.div_ceil(ds.kp) + 1) as u32, 1);
            c.launch(fx.hy4_put_ci, (n as u32, 1), 256, 0, kargs!(kva, st_i, ml.kv_a_norm.ptr, lora_i, rope_i, eps, xk, xs_i, ds.k_norm.ptr, id_i, tab, dc.lat, dc.ikc, ci))?;
            return c.launch(
                fx.hy4_pool_ci,
                grid,
                pthr,
                ds.id * 4,
                kargs!(dc.ikc, hx.kv.ptr, hx.kg.ptr, ds.ape.ptr, hx.knw.ptr, eps, hx.invf.ptr, zero_u, rope_i, dc.pooled, ci, n_i, kp_i, id_i),
            );
        }
        c.launch(fx.hy4_put, (n as u32, 1), 256, 0, kargs!(kva, st_i, ml.kv_a_norm.ptr, lora_i, rope_i, eps, xk, xs_i, ds.k_norm.ptr, id_i, tab, dc.lat, dc.ikc, pos_i))?;
        let (p0, p1) = (dc.pos0 / ds.kp, (dc.pos0 + n) / ds.kp);
        if p1 == p0 {
            return Ok(());
        }
        let (p0_i, kp_i) = (p0 as i32, ds.kp as i32);
        // beside pictures a group turns by its first position's place
        let turns = match crate::hy4::picture_turns(&hx.inv, (p0..p1).map(|g| g * ds.kp)) {
            Some(t) => {
                cu::memcpy_htod_async(hx.turns.ptr, &t, c.stream).map_err(derr)?;
                hx.turns.ptr
            }
            None => 0u64,
        };
        c.launch(
            fx.hy4_pool,
            ((p1 - p0) as u32, 1),
            pthr,
            ds.id * 4,
            kargs!(dc.ikc, hx.kv.ptr, hx.kg.ptr, ds.ape.ptr, hx.knw.ptr, eps, hx.invf.ptr, turns, rope_i, dc.pooled, p0_i, kp_i, id_i),
        )
    }
}

/// The attention of a call that holds several conversations: the index's products over all the rows, then each one's
/// rows into its own caches and over them, the heads' rows into the output planes. `at`: the layer, and its record.
#[allow(clippy::too_many_arguments)]
pub unsafe fn parts(c: &Ctx, fx: &HFuncs, plan: &HPlan, a: &AttnL, (ml, mb): (&MlaL, &MlaBufs), parts: &[Part], at: (usize, usize), tab: u64, qk_g: i32) -> Res<()> {
    let (nh, nkv, hd, od, eps) = (a.nh, a.nkv, a.hd, a.nh * ml.vd, plan.eps);
    let all: usize = parts.iter().map(|p| p.n).sum();
    let index = match (&ml.dsa, &plan.dsa) {
        (Some(ds), Some(db)) => {
            let hx = ds.hy.as_ref().ok_or("an index of another kind")?;
            let (Some(qa), Some((_, qp))) = (&ml.qa, &mb.qa) else { return Err("a compressed indexer without the low-rank query".into()) };
            unsafe {
                hx.over_input(c, false, plan.hidden, ds.id, ds.ih, plan.xn.ptr, db.xk.ptr, db.xstride, all)?;
                ds.ms_iq.run(c, fx, &Planes { p0: qp[0].ptr, p1: qp[1].ptr, p2: qp[1].ptr, stride: qa.rank }, qa.rank, all)?;
            }
            Some((ds, db, hx))
        }
        _ => None,
    };
    let (nh_i, nkv_i, hd_i, half_i, vd_i, od_i) = (nh as i32, nkv as i32, hd as i32, a.half as i32, ml.vd as i32, od as i32);
    let (qs_i, kvs_i, ps_i, nul) = (plan.qrow as i32, (nkv * hd) as i32, plan.pstride as i32, 0u64);
    let sink = a.sink.as_ref().map_or(0u64, |b| b.ptr);
    for p in parts {
        // `buf` from the conversation's first row on, `row` bytes a row
        let from = |buf: u64, row: usize| buf + (p.row * row) as u64;
        let (n, tab) = (p.n, from(tab, a.half * 8));
        let (q, gate) = (from(plan.q.ptr, plan.qrow * 4), from(plan.gate.ptr, od * 4));
        let (o0, o1) = (from(mb.op[0].ptr, od * 2), from(mb.op[1].ptr, od * 2));
        if let (Some((ds, db, hx)), Some(dc)) = (index, p.bk.dsa[at.0]) {
            let xk = from(db.xk.ptr, db.xstride * 4);
            unsafe { keys(c, fx, (ml, ds, hx), &dc, from(mb.kva.ptr, (ml.lora + ml.rope) * 4), xk, db.xstride, tab, eps, n, None)? };
            if dc.mode {
                let held = db.held.as_ref().ok_or("no room for the rows of an index")?;
                let (sel, nsel) = if dc.sel == 0 { (db.sel.ptr, db.nsel.ptr) } else { (dc.sel, dc.nsel) };
                let iq = from(db.iq.ptr, ds.ih * ds.id * 4);
                let rows = Rows { n, pos0: dc.pos0, q, qs: plan.qrow, hd, iq, xk, xs: db.xstride, tab, gate, lat: dc.lat, pooled: dc.pooled, sel, nsel };
                unsafe { attend(c, fx, &held.fx, &held.room, nh, ml, ds, hx, &rows, &Out::Planes(o0, o1, od))? };
                continue;
            }
        }
        let [kp, vp, ..] = p.bk.layers[at.0];
        let [s, mx, pv, e] = p.bk.scratch;
        let ci = p.cib + (at.1 * 8 * 4) as u64;
        let w = &p.bk.ci[at.1 * 8..at.1 * 8 + 8];
        let (n0, slot0, rb, ncap, nbcap, r0, n_i) = (w[0], w[1], w[2], w[3], w[4], 0i32, n as i32);
        let (k, v) = (from(plan.k.ptr, nkv * hd * 4), from(plan.v.ptr, nkv * hd * 4));
        let (p0, p1, p2) = (from(plan.pp[0].ptr, plan.pstride * 2), from(plan.pp[1].ptr, plan.pstride * 2), from(plan.pp[2].ptr, plan.pstride * 2));
        let (zero, grid) = (0i32, (p.bk.grid as u32, nkv as u32, n as u32));
        unsafe {
            c.launch(
                fx.qk,
                ((nh + nkv) as u32, n as u32),
                hd as u32,
                0,
                kargs!(q, qs_i, k, v, kvs_i, nul, nul, plan.qg.ptr, plan.gate.ptr, kp, vp, tab, nh_i, nkv_i, half_i, eps, qk_g, zero, slot0, n_i, ci, nul, nul, nul, nul),
            )?;
            c.launch_3d(fx.scores, grid, 256, 0, kargs!(plan.qg.ptr, kp, s, mx, n0, r0, nkv_i, ml.scale, rb, ncap, nbcap, n_i, ci, nul, zero, zero))?;
            c.launch_3d(fx.values, grid, 256, 0, kargs!(s, mx, vp, pv, e, n0, r0, nkv_i, rb, ncap, nbcap, n_i, ci, sink, nul, zero, zero))?;
            c.launch(fx.finish, (nh as u32, n as u32), 256, 0, kargs!(pv, e, gate, p0, p1, p2, ps_i, n0, rb, nh_i, nbcap, ci, nul))?;
            c.launch(fx.mla_cut, ((n * od).div_ceil(256) as u32, 1), 256, 0, kargs!(p0, p1, ps_i, o0, o1, od_i, n_i, nh_i, hd_i, vd_i))?;
        }
    }
    Ok(())
}

/// The rows' own choice of positions and the attention over them.
pub unsafe fn attend(c: &Ctx, hfx: &HFuncs, fx: &Fx, room: &Room, nh: usize, ml: &MlaL, ds: &DsaL, hx: &HyIx, r: &Rows, out: &Out) -> Res<()> {
    let (rope, lora, vd, nope) = (hx.rope, ml.lora, ml.vd, ml.nope);
    let (ih, id, kp, w, half) = (ds.ih, ds.id, ds.kp, lora + rope, rope / 2);
    let (nh_i, rope_i, lora_i, w_i, half_i) = (nh as i32, rope as i32, lora as i32, w as i32, half as i32);
    let (iqs_i, id_i, ioff_i, ih_i) = ((ih * id) as i32, id as i32, (id - rope) as i32, ih as i32);
    let (qs_i, hd_i, xs_i, off_i) = (r.qs as i32, r.hd as i32, r.xs as i32, 2 * id as i32);
    let (keep_i, kp_i, width) = (hx.keep as i32, kp as i32, ds.topk + kp);
    let (width_i, vd_i, ow) = (width as i32, vd as i32, nh * vd);
    let ow_i = ow as i32;
    let head = (nope + vd) * lora;
    unsafe {
        c.launch(hfx.rope_rows, (r.n as u32, ih as u32), half.max(32) as u32, 0, kargs!(r.iq, iqs_i, id_i, ioff_i, half_i, r.tab))?;
        gemms(c, false, false, (lora, r.n, nope), ml.scale, (ds.wkv.ptr, lora, head), (r.q + (rope * 4) as u64, r.qs, r.hd), (room.c32, nh * w, w), nh)?;
        c.launch(fx.query, (nh as u32, r.n as u32), 256, 0, kargs!(room.c32, r.q, qs_i, hd_i, r.tab, nh_i, rope_i, lora_i, ml.scale, room.q))?;
    }
    let mut at = 0usize;
    while at < r.n {
        let groups = |m: usize| (r.pos0 + at + m - 1) / kp;
        let mut m = room.m.min(r.n - at);
        while m > 1 && m * groups(m) * ih > room.scores {
            m = m.div_ceil(2);
        }
        let (np, first) = (groups(m), r.pos0 + at);
        if np * ih > room.scores {
            return Err(format!("{np} groups past the indexer's room"));
        }
        let (np_i, m_i, first_i) = (np as i32, m as i32, first as i32);
        let xk = r.xk + (at * r.xs * 4) as u64;
        let sel = r.sel + (at * width * 4) as u64;
        let nsel = r.nsel + (at * 4) as u64;
        // the positions the longest row of the pass reads
        let wide = ds.topk.min(first + m).next_multiple_of(16).min(ds.topk);
        let wide_i = wide as i32;
        unsafe {
            if np > 0 && np > hx.keep {
                let iq = r.iq + (at * ih * id * 4) as u64;
                c.gemm(true, false, np, m * ih, id, 1.0 / (id as f32).sqrt(), r.pooled, id, iq, id, 0.0, room.heads, np, Gemm::F32)?;
                c.launch(fx.score, ((m * np).div_ceil(256) as u32, 1), 256, 0, kargs!(room.heads, xk, xs_i, off_i, ih_i, m_i, np_i, room.sc))?;
            }
            c.launch(fx.pick, (m as u32, 1), 1024, 0, kargs!(room.sc, np_i, first_i, keep_i, kp_i, width_i, sel, nsel))?;
            c.launch(fx.gather, ((m * wide).div_ceil(8) as u32, 1), 256, 0, kargs!(r.lat, sel, nsel, width_i, m_i, wide_i, w_i, room.g))?;
            let q = room.q + (at * nh * w * 2) as u64;
            gemms(c, true, true, (wide, nh, w), 1.0, (room.g, w, wide * w), (q, w, nh * w), (room.s, wide, nh * wide), m)?;
            c.launch(fx.soft, ((m * nh) as u32, 1), 256, 0, kargs!(room.s, nsel, hx.sink.ptr, nh_i, wide_i, room.p, room.inv))?;
            gemms(c, true, false, (lora, nh, wide), 1.0, (room.g, w, wide * w), (room.p, wide, nh * wide), (room.o, lora, nh * lora), m)?;
            gemms(c, false, true, (vd, m, lora), 1.0, (ds.wkv.ptr + (nope * lora * 4) as u64, lora, head), (room.o, nh * lora, lora), (room.v, ow, vd), nh)?;
            let gate = r.gate + (at * ow * 4) as u64;
            let grid = ((m * ow).div_ceil(256) as u32, 1);
            match *out {
                Out::Half(o) => {
                    let o = o + (at * ow * 2) as u64;
                    c.launch(fx.out, grid, 256, 0, kargs!(room.v, room.inv, gate, m_i, ow_i, vd_i, o))?;
                }
                Out::Planes(p0, p1, ps) => {
                    let (p0, p1, ps_i) = (p0 + (at * ps * 2) as u64, p1 + (at * ps * 2) as u64, ps as i32);
                    c.launch(fx.out2, grid, 256, 0, kargs!(room.v, room.inv, gate, m_i, ow_i, vd_i, p0, p1, ps_i))?;
                }
            }
        }
        at += m;
    }
    Ok(())
}

/// The Engram residual onto the streams `r` of the call's rows `from..from + b`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn engram(c: &Ctx, plan: &HPlan, e: &EngL, rows: &crate::gpu::GraphEngram, r: u64, ns: usize, from: usize, b: usize) -> Res<()> {
    let eb = plan.engram.as_ref().ok_or("Engram rows missing")?;
    let d = rows.mem_dim;
    if d != eb.dim || rows.mem.len() < (from + b) * d || rows.on.len() < from + b || e.idx >= eb.mem.len() {
        return Err(format!("Engram: {} memory values for rows {from}..{}", rows.mem.len(), from + b));
    }
    for at in (0..b).step_by(NMAX) {
        let (n, r0) = (NMAX.min(b - at), from + at);
        let on: Vec<f32> = rows.on[r0..r0 + n].iter().map(|&b| b as u8 as f32).collect();
        unsafe {
            cu::memcpy_htod_async(eb.mem[e.idx].ptr, &rows.mem[r0 * d..(r0 + n) * d], c.stream).map_err(derr)?;
            cu::memcpy_htod_async(eb.on[e.idx].ptr, &on, c.stream).map_err(derr)?;
            engram_step(c, &plan.fx, plan, e, r + (at * ns * plan.hidden * 4) as u64, ns, n)?;
        }
    }
    Ok(())
}
