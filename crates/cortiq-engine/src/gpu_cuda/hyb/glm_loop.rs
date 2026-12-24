//! GLM-5.4 (`glm_loop`) on CUDA, beside the hybrid arm whose matvecs and routed-expert launches it borrows
//! (`crate::glm_loop` has the semantics).
//!
//! A whole token runs on the card: the latent attention with its index, the loop's gate, the router and the experts. An
//! expert the card does not hold is computed by the host while the card is at the others (its router tells the host by
//! mapped memory), and starts on its way to the card after the step (`places`). A prompt goes a visit of a layer at a time
//! over up to `CMF_GLM_ROWS` rows: the dense weights expanded to f16 and multiplied by cuBLAS, the experts' rows grouped by
//! expert, those without a place brought over the bus for the visit.
//!
//! Every state a later token reads is stored by position, so a sequence goes back by its position alone.
//!
//! The file's draft layer keeps its keys and values beside the stack's: a pass leaves its hidden rows, the draft layer reads
//! them with the next tokens, and `draft` goes on from the last one.

use super::*;
use crate::glm_loop::{Attn, Cfg, Ffn, Globals, Glu, Layer, Media, Moe};
use crate::nemochonk_host::ExpertBytes;
use crate::qtensor::QTensor;
use std::sync::Mutex;

mod places;
use places::{Bus, Places, Shape};

const SRC: &str = include_str!("../glm_loop.cu");
/// Rows of a decode step: a token and its drafts.
pub(in crate::gpu_cuda) const STEP: usize = 8;
/// Keys an attention tile takes, heads a block of it, positions an index block scores (`KT`, `IT` in `glm_loop.cu`).
const KT: usize = 128;
const HG: usize = 4;
/// `RT` of glm_loop.cu: the threads of a block that holds a row.
const RT: u32 = 1024;
const IT: usize = 64;
/// Rows of a prompt whose queries are on the card at once, and rows of one attention launch.
const ATT: usize = 512;
const PART: usize = 32;
/// Positions the index scores at once for them.
const BAND: usize = 8192;
/// Rows of a prompt's expert batch, and rows of one of its jobs.
const LOT: usize = 2048;
const JOB: usize = 64;
/// Rows from which a prompt's expert is worth expanding to f16 for cuBLAS (`CMF_GLM_MANY`).
const MANY: usize = 32;
/// Experts without a place that a prompt has on the card at once, in two halves: one computes while the other comes.
const GUESTS: usize = 16;
/// `Told` in `glm_loop.cu`: a sequence number, then (expert, weight) pairs.
const TOLD: usize = 64 + 64 * 8;

fn env(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

fn span_rows() -> usize {
    env("CMF_GLM_ROWS").unwrap_or(2048).clamp(STEP, 8192)
}

struct Fx {
    norm: cs::CUfunction,
    out: cs::CUfunction,
    gate: cs::CUfunction,
    pair: cs::CUfunction,
    fmv: cs::CUfunction,
    lat: cs::CUfunction,
    iscore: cs::CUfunction,
    isel: cs::CUfunction,
    kvb: cs::CUfunction,
    qhalf: cs::CUfunction,
    iq: cs::CUfunction,
    iband: cs::CUfunction,
    join: cs::CUfunction,
    half: cs::CUfunction,
    qlat_few: cs::CUfunction,
    attn: cs::CUfunction,
    attn_few: cs::CUfunction,
    merge: cs::CUfunction,
    route: cs::CUfunction,
    gather: cs::CUfunction,
    topk: cs::CUfunction,
    rows: cs::CUfunction,
    sum: cs::CUfunction,
    pick: cs::CUfunction,
}

struct IdxD {
    wq: Arc<DevMat>,
    wk: Arc<DevMat>,
    set_q: MmaSet,
    set_k: MmaSet,
    wp: Buf,
    kn_w: Buf,
    kn_b: Buf,
    /// The index keys by position, f16.
    keys: Buf,
}

struct MoeD {
    /// The layer's number among those with experts.
    at: usize,
    e: usize,
    router: Buf,
    bias: Buf,
    pair: Arc<DevMat>,
    down: Arc<DevMat>,
    /// The `KDS` index of the launches of the routed experts and of the shared one.
    kd: [Option<usize>; 2],
    kd_shared: [Option<usize>; 2],
}

struct DenseD {
    pair: Arc<DevMat>,
    down: Arc<DevMat>,
    set_gu: MmaSet,
    set_dn: MmaSet,
}

enum FfnD {
    Dense(DenseD),
    Moe(MoeD),
}

struct LayerD {
    in_norm: Buf,
    post_norm: Buf,
    qn: Buf,
    kvn: Buf,
    qa: Arc<DevMat>,
    kva: Arc<DevMat>,
    qb: Arc<DevMat>,
    o: Arc<DevMat>,
    /// kv_b as the file has it: a row's nibbles, a scale a group of 32.
    kvb: (Buf, Buf),
    set_a: MmaSet,
    set_b: MmaSet,
    set_o: MmaSet,
    ix: Option<IdxD>,
    ffn: FfnD,
}

struct MtpD {
    eh: Arc<DevMat>,
    set_eh: MmaSet,
    enorm: Buf,
    hnorm: Buf,
    norm: Buf,
    layer: LayerD,
    /// The rows of its own stream, their positions and angles.
    h: Buf,
    pair: [Buf; 2],
    cr: Buf,
    cs: Buf,
    /// The first draft's picks.
    picks: Buf,
    /// Whom the draft layer has read as the token at a position: (position, token).
    read: Option<(usize, u32)>,
}

/// What only a prompt's passes need.
struct Big {
    x16: Buf,
    q16: Buf,
    o16: Buf,
    wd: Buf,
    wd_elems: usize,
    yp: Buf,
    xh: Buf,
    xg: [Buf; 2],
    qq: [Buf; 2],
    ys: Buf,
    logits: Buf,
    pidx: Buf,
    pwt: Buf,
    /// A batch's lists: jobs, rows, sums.
    list: Buf,
    /// Of the experts that go through cuBLAS: their rows, then the weights of those, then 0, 1, 2, ..
    many: Buf,
    pair16: Option<Buf>,
    guests: Option<Guests>,
    /// kv_b of the layer at work, the heads' mixed latents (before them, their queries), the index's queries and products.
    kvb: Buf,
    mix: Buf,
    iq: Buf,
    prod: Buf,
}

struct Guests {
    bus: Bus,
    mem: Buf,
    slot: usize,
    /// By half: its experts are there, its experts are done with.
    here: [cs::CUevent; 2],
    done: [cs::CUevent; 2],
    turn: usize,
}

struct Dev {
    // before the memory its thread writes to
    places: Places,
    fx: Fx,
    hfx: Arc<HFuncs>,
    layers: Vec<LayerD>,
    mtp: Option<MtpD>,
    norm: Buf,
    gates: Vec<(Buf, f32)>,
    head_set: MmaSet,
    vocab: usize,
    ctx: usize,
    rows: usize,
    /// The keys and values of a visit by position; the draft layer's last.
    banks: Vec<Buf>,
    /// The index's picks of a pass: for the layers outside the region, then for each layer of the region with an index.
    picks: Vec<Buf>,
    h: Buf,
    start: Buf,
    /// The pass's embeddings as they came, for the draft layer.
    emb: Option<Buf>,
    /// Hidden rows after the output norm: of the position before the pass, then of the pass; and that first position.
    hid: Option<Buf>,
    hid_at: Option<(usize, usize)>,
    x: Buf,
    p: [Buf; 2],
    ya: Buf,
    yqa: Buf,
    ykv: Buf,
    yk: Buf,
    q: [Buf; 2],
    yq: Buf,
    yiq: Buf,
    yw: Buf,
    ql: Buf,
    score: Buf,
    part: Buf,
    po: [Buf; 2],
    xg: [Buf; 2],
    qq: [Buf; 2],
    ys: Buf,
    logits_e: Buf,
    pwt: Buf,
    pos: Buf,
    src: Buf,
    gu_a: Buf,
    dn_a: Buf,
    gu_t: Buf,
    dn_t: Buf,
    counter: Buf,
    cr: Buf,
    cs: Buf,
    logits: Buf,
    picked: Buf,
    big: Option<Big>,
    // memory both sides see
    up: HostArena,
    hx: HostArena,
    extra: HostArena,
    told: HostArena,
    out: HostArena,
    seq: u32,
}

// SAFETY: driver handles and memory of one context, used under the lock of `DEVICES`.
unsafe impl Send for Dev {}

/// (model, sequence whose caches it holds, the stack on the card)
static DEVICES: Mutex<Option<(u64, u64, Dev)>> = Mutex::new(None);
/// Models the card does not take.
static DECLINED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
const NOBODY: u64 = 0;

/// The positions the caches hold: `CMF_GLM_CTX`, else `CMF_MAX_SEQ`, 32768 by default.
fn context() -> usize {
    crate::glm_loop::context().next_multiple_of(1024)
}

fn f32b(v: &[f32]) -> Res<Buf> {
    Buf::from_slice(v)
}

fn gw_of(t: &QTensor) -> Res<(Arc<CmfModel>, GraphW<'static>)> {
    use cortiq_core::TensorDtype as D;
    let idx = t.model_idx().ok_or("a weight outside the file")?;
    let model = t.model_arc().ok_or("a weight outside the file")?;
    let dtype = model.tensors.get(idx).ok_or("a weight outside the file")?.dtype;
    if !matches!(dtype, D::Q4TiledP | D::Q2TiledP | D::Q8_2f | D::Q8Row) || t.cols() % 32 != 0 {
        return Err(format!("{} is in {dtype:?}, {} columns", model.tensors[idx].name, t.cols()));
    }
    let kind = if matches!(dtype, D::Q8_2f | D::Q8Row) { 7 } else { 6 };
    Ok((model, GraphW { idx, kind, row_scale: &[], data: &[], prism: crate::gpu::GraphPrismOp::None, affine: false }))
}

fn tiles(c: &Ctx, st: &mut State, t: &QTensor) -> Res<Arc<DevMat>> {
    let (model, gw) = gw_of(t)?;
    hmat(c, st, &model, &gw, t.rows(), t.cols())
}

fn pair(c: &Ctx, st: &mut State, w: &Glu) -> Res<Arc<DevMat>> {
    let ((model, g), (_, u)) = (gw_of(&w[0])?, gw_of(&w[1])?);
    hmat_pair(c, st, &model, &g, &u, w[0].rows(), w[0].cols())
}

fn job(m: &DevMat, kind: i32) -> HyJob {
    HyJob { w: m.w.ptr, aux0: m.aux0(), aux1: m.aux1(), rows: m.rows as i32, kind: m.kind as i32 | kind, ..job_zero() }
}

/// kv_b for the kernels that read it by head: its nibbles as they are, its scales out of their ladders.
fn kvb(t: &QTensor) -> Res<(Buf, Buf)> {
    use cortiq_core::quant::{q4tp_code, q4tp_ladder, q4tp_sections};
    let (model, gw) = gw_of(t)?;
    let e = &model.tensors[gw.idx];
    if e.dtype != cortiq_core::TensorDtype::Q4TiledP {
        return Err(format!("{} is in {:?}, not q4tp", e.name, e.dtype));
    }
    let (rows, groups) = (t.rows(), t.cols() / 32);
    let b = model.entry_bytes(e);
    let (params, codes, stride) = q4tp_sections(rows, t.cols());
    let b = b.get(..codes + rows * stride).ok_or("kv_b is short")?;
    let mut sc = vec![0f32; rows * groups];
    for (r, sc) in sc.chunks_exact_mut(groups).enumerate() {
        let ladder = q4tp_ladder(&b[params..], r);
        for (g, s) in sc.iter_mut().enumerate() {
            *s = ladder[q4tp_code(&b[codes + r * stride..codes + (r + 1) * stride], g)];
        }
    }
    Ok((Buf::from_slice(&b[..params])?, f32b(&sc)?))
}

/// The stack fits the kernels.
fn admits(g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<()> {
    let d = cfg.lora + cfg.rope;
    let geom = cfg.dim % 64 == 0
        && (32..=2048).contains(&cfg.lora)
        && cfg.lora.is_power_of_two()
        && d % 64 == 0
        && cfg.nh % HG == 0
        && cfg.q_lora % 32 == 0
        && cfg.nh * cfg.v % 32 == 0
        && cfg.ix_nh <= 32
        && cfg.ix_hd <= 256
        && cfg.rope <= cfg.ix_hd
        && cfg.experts <= 1024
        && cfg.top_k * STEP <= 64
        && cfg.window % KT == 0
        && cfg.dim.div_ceil(256) <= 64;
    if !geom {
        return Err("a geometry outside the kernels'".into());
    }
    for l in layers.iter().chain(g.mtp.iter().map(|m| &m.layer)) {
        if let Ffn::Moe(m) = &l.ffn
            && (m.gate.len() != m.experts.len() * cfg.dim || m.bias.len() != m.experts.len() || m.experts.len() > cfg.experts)
        {
            return Err(format!("a router of {} numbers for {} experts", m.gate.len(), m.experts.len()));
        }
    }
    Ok(())
}

fn funcs(c: &Ctx, cfg: &Cfg) -> Res<Fx> {
    let defs = [("H", cfg.dim), ("NH", cfg.nh), ("NP", cfg.nope), ("RD", cfg.rope), ("VD", cfg.v), ("LR", cfg.lora), ("QL", cfg.q_lora), ("NI", cfg.ix_nh), ("ID", cfg.ix_hd)];
    let defs = defs.iter().map(|(k, v)| format!("-D{k}={v}")).chain(["-std=c++17".to_string()]).collect();
    let m = compile(SRC, defs, c.arch)?;
    let f = |n: &str| func(m, &format!("hy_gl_{n}"));
    Ok(Fx {
        norm: f("norm")?,
        out: f("out")?,
        gate: f("gate")?,
        pair: f("pair")?,
        fmv: f("fmv")?,
        lat: f("lat")?,
        iscore: f("iscore")?,
        isel: f("isel")?,
        kvb: f("kvb")?,
        qhalf: f("qhalf")?,
        iq: f("iq")?,
        iband: f("iband")?,
        join: f("join")?,
        half: f("half")?,
        qlat_few: f("qlat_few")?,
        attn: f("attn")?,
        attn_few: f("attn_few")?,
        merge: f("merge")?,
        route: f("route")?,
        gather: f("gather")?,
        topk: f("topk")?,
        rows: f("rows")?,
        sum: f("sum")?,
        pick: f("pick")?,
    })
}

/// The buffers the layers' own launches write to.
struct Outs {
    yqa: u64,
    ykv: u64,
    yk: u64,
    yq: u64,
    yiq: u64,
    ya: u64,
    qq: [u64; 2],
}

#[allow(clippy::too_many_arguments)]
fn attn_dev(c: &Ctx, st: &mut State, a: &Attn, cfg: &Cfg, ctx: usize, o: &Outs) -> Res<([Arc<DevMat>; 4], (Buf, Buf), [MmaSet; 3], Option<IdxD>)> {
    let d = cfg.lora + cfg.rope;
    let mats = [tiles(c, st, &a.qa)?, tiles(c, st, &a.kva)?, tiles(c, st, &a.qb)?, tiles(c, st, &a.o)?];
    let [qa, kva, qb, out] = &mats;
    let hk = cfg.nh * cfg.hd();
    if qa.rows != cfg.q_lora || kva.rows != d || qb.rows != hk || out.rows != cfg.dim || out.cols != cfg.nh * cfg.v || a.kvb.rows() != cfg.nh * (cfg.nope + cfg.v) || a.kvb.cols() != cfg.lora {
        return Err("attention matrices outside the geometry".into());
    }
    let sets = [
        mmaset(&[(qa, o.yqa, 0, cfg.q_lora, cfg.q_lora), (kva, o.ykv, 0, d, d)])?,
        mmaset(&[(qb, o.yq, 0, hk, hk)])?,
        mmaset(&[(out, o.ya, 0, cfg.dim, cfg.dim)])?,
    ];
    let ix = match &a.ix {
        Some(i) => {
            let (wq, wk) = (tiles(c, st, &i.wq)?, tiles(c, st, &i.wk)?);
            let nq = cfg.ix_nh * cfg.ix_hd;
            if wq.rows != nq || wk.rows != cfg.ix_hd || i.wp.len() != cfg.ix_nh * cfg.dim {
                return Err("index matrices outside the geometry".into());
            }
            Some(IdxD {
                set_q: mmaset(&[(&wq, o.yiq, 0, nq, nq)])?,
                set_k: mmaset(&[(&wk, o.yk, 0, cfg.ix_hd, cfg.ix_hd)])?,
                wq,
                wk,
                wp: f32b(&i.wp)?,
                kn_w: f32b(&i.kn_w)?,
                kn_b: f32b(&i.kn_b)?,
                keys: Buf::new(ctx * cfg.ix_hd * 2 + 64)?,
            })
        }
        None => None,
    };
    Ok((mats, kvb(&a.kvb)?, sets, ix))
}

fn layer_dev(c: &Ctx, st: &mut State, l: &Layer, cfg: &Cfg, ctx: usize, o: &Outs, moes: &mut usize) -> Res<LayerD> {
    let ([qa, kva, qb, out], kvb, [set_a, set_b, set_o], ix) = attn_dev(c, st, &l.attn, cfg, ctx, o)?;
    let ffn = match &l.ffn {
        Ffn::Dense(w) => {
            let (pm, dm) = (pair(c, st, w)?, tiles(c, st, &w[2])?);
            let inter = dm.cols;
            FfnD::Dense(DenseD { set_gu: mmaset_pair(&pm, o.qq[0], o.qq[1], inter)?, set_dn: mmaset(&[(&dm, o.ya, 0, cfg.dim, cfg.dim)])?, pair: pm, down: dm })
        }
        Ffn::Moe(m) => {
            let (pm, dm) = (pair(c, st, &m.shared)?, tiles(c, st, &m.shared[2])?);
            let kd_shared = [kd_of(pm.kind as i32), kd_of(dm.kind as i32)];
            *moes += 1;
            FfnD::Moe(MoeD { at: *moes - 1, e: m.experts.len(), router: f32b(&m.gate)?, bias: f32b(&m.bias)?, pair: pm, down: dm, kd: kd_shared, kd_shared })
        }
    };
    Ok(LayerD { in_norm: f32b(&l.in_norm)?, post_norm: f32b(&l.post_norm)?, qn: f32b(&l.attn.qn)?, kvn: f32b(&l.attn.kvn)?, qa, kva, qb, o: out, kvb, set_a, set_b, set_o, ix, ffn })
}

fn event() -> Res<cs::CUevent> {
    cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)
}

/// The routed layers in the order of their numbers: the stack's, then the draft layer.
fn moes<'a>(g: &'a Globals, layers: &'a [Layer]) -> Vec<&'a Moe> {
    let all = layers.iter().chain(g.mtp.iter().map(|m| &m.layer));
    all.filter_map(|l| if let Ffn::Moe(m) = &l.ffn { Some(m) } else { None }).collect()
}

/// How often each expert was chosen (`CMF_GLM_PROFILE`, else `<model>.profile`), as the first warmth of the places.
fn profile(model: &CmfModel, n: usize, each: usize) -> Vec<f32> {
    let path = std::env::var("CMF_GLM_PROFILE").map_or_else(|_| model.path.with_extension("profile"), std::path::PathBuf::from);
    let Some(counts) = crate::nemochonk_host::load_nc_profile(&path, n, each) else { return vec![0.0; n * each] };
    // as warm as after a few half-lives of such picks; the looped layers are asked twice a token and stay twice as warm
    let mean = (counts.iter().flatten().sum::<u64>() as f32 / n as f32).max(1.0);
    counts.iter().flatten().map(|&k| k as f32 / mean * 2000.0).collect()
}

#[allow(clippy::too_many_lines)]
fn build(c: &'static Ctx, st: &mut State, g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<Dev> {
    let t0 = std::time::Instant::now();
    admits(g, layers, cfg)?;
    let slabs = super::super::SlabScope::enter();
    let hfx = match st.hyb.funcs.values().next() {
        Some(f) => f.clone(),
        None => {
            let f = Arc::new(load_funcs(c, 1, 128)?);
            st.hyb.funcs.insert((1, 128), f.clone());
            f
        }
    };
    let fx = funcs(c, cfg)?;
    let f4 = |n: usize| Buf::new(n * 4 + 64);
    let h2 = |n: usize| Buf::new(n * 2 + 64);
    let (dim, nh, v, d, ql, k) = (cfg.dim, cfg.nh, cfg.v, cfg.lora + cfg.rope, cfg.q_lora, cfg.top_k);
    let (ctx, rows) = (context(), span_rows());
    // rows whose queries are there at once
    let att = rows.min(ATT).max(STEP);
    let part = rows.min(PART).max(STEP);
    let nk = STEP * (k + 1);
    let mid = (STEP * cfg.inter).max(nk * cfg.moe_inter);
    let qq = [h2(mid)?, h2(mid)?];
    let (yqa, ykv, yk, yq, yiq, ya) = (f4(rows * ql)?, f4(rows * d)?, f4(rows * cfg.ix_hd)?, f4(att * nh * cfg.hd())?, f4(att * cfg.ix_nh * cfg.ix_hd)?, f4(rows * dim)?);
    let outs = Outs { yqa: yqa.ptr, ykv: ykv.ptr, yk: yk.ptr, yq: yq.ptr, yiq: yiq.ptr, ya: ya.ptr, qq: [qq[0].ptr, qq[1].ptr] };

    let mut nmoe = 0usize;
    let mut dl = layers.iter().map(|l| layer_dev(c, st, l, cfg, ctx, &outs, &mut nmoe)).collect::<Res<Vec<_>>>()?;
    let mut mtp = match g.mtp.as_ref().filter(|_| spec_on()) {
        Some(m) => {
            let eh = tiles(c, st, &m.eh)?;
            let h = f4(ATT.max(STEP) * dim)?;
            if eh.rows != dim || eh.cols != 2 * dim {
                return Err("the draft layer's input outside the geometry".into());
            }
            Some(MtpD {
                set_eh: mmaset(&[(&eh, h.ptr, 0, dim, dim)])?,
                eh,
                enorm: f32b(&m.enorm)?,
                hnorm: f32b(&m.hnorm)?,
                norm: f32b(&m.norm)?,
                layer: layer_dev(c, st, &m.layer, cfg, ctx, &outs, &mut nmoe)?,
                h,
                pair: [h2(STEP * 2 * dim)?, h2(STEP * 2 * dim)?],
                cr: Buf::new(64)?,
                cs: f4(cfg.rope)?,
                picks: f4(cfg.topk)?,
                read: None,
            })
        }
        None => None,
    };
    let head = tiles(c, st, &g.lm_head)?;
    let vocab = head.rows;
    let logits = f4(STEP * vocab)?;
    let head_set = mmaset(&[(&head, logits.ptr, 0, vocab, vocab)])?;
    let banks = (0..cfg.visits.len() + usize::from(mtp.is_some())).map(|_| h2(ctx * d)).collect::<Res<Vec<_>>>()?;
    let ixs = 1 + (cfg.prelude..cfg.prelude + cfg.region).filter(|&l| layers[l].attn.ix.is_some()).count();
    let picks = (0..ixs).map(|_| f4(rows * cfg.topk)).collect::<Res<Vec<_>>>()?;
    let tiles_most = cfg.topk.div_ceil(KT) + cfg.window.div_ceil(KT);

    // the experts: their numbers in the file, how they lie on the card
    let list = moes(g, layers);
    let list = &list[..nmoe];
    let each = list.iter().map(|m| m.experts.len()).max().unwrap_or(1);
    let (mut ids, mut shapes) = (Vec::with_capacity(nmoe * each), Vec::with_capacity(nmoe * each));
    for m in list {
        for e in 0..each {
            match m.experts.get(e) {
                Some(w) => {
                    let i = [0, 1, 2].map(|j| w[j].model_idx().unwrap_or(usize::MAX));
                    if w[0].rows() != cfg.moe_inter || i.contains(&usize::MAX) {
                        return Err("an expert outside the file or the geometry".into());
                    }
                    ids.push(i);
                    shapes.push(Shape::of(&g.model, i, cfg.moe_inter, dim)?);
                }
                None => {
                    ids.push([usize::MAX; 3]);
                    shapes.push(*shapes.last().ok_or("a layer without experts")?);
                }
            }
        }
    }
    let slot = shapes.iter().map(Shape::bytes).max().unwrap_or(0);
    // one codec a launch when all of a layer's experts have it
    for f in dl.iter_mut().chain(mtp.iter_mut().map(|m| &mut m.layer)) {
        if let FfnD::Moe(m) = &mut f.ffn {
            let s = &shapes[m.at * each..m.at * each + m.e];
            m.kd = [0, 1].map(|i| s[0].kds()[i].filter(|_| s.iter().all(|x| x.kds()[i] == s[0].kds()[i])));
        }
    }
    let hj = std::mem::size_of::<HyJob>();
    let table = nmoe * (each + 1);
    let (mut gu_t, mut dn_t) = (vec![job_zero(); table], vec![job_zero(); table]);
    for f in dl.iter().chain(mtp.iter().map(|m| &m.layer)) {
        if let FfnD::Moe(m) = &f.ffn {
            (gu_t[m.at * (each + 1) + m.e], dn_t[m.at * (each + 1) + m.e]) = (job(&m.pair, 0x100), job(&m.down, 0));
        }
    }
    let (gu_t, dn_t) = (Buf::from_slice(&gu_t)?, Buf::from_slice(&dn_t)?);
    let want = ids.iter().filter(|i| i[0] != usize::MAX).count();

    let mut big = if rows > STEP {
        let widest = [&dl[0].qa, &dl[0].kva, &dl[0].qb, &dl[0].o].iter().map(|m| m.rows * m.cols * 2).max().unwrap_or(0);
        let wd = widest.min(128 << 20);
        let inter = cfg.inter.max(cfg.moe_inter);
        Some(Big {
            x16: h2(rows * dim)?,
            q16: h2(rows * ql)?,
            o16: h2(att * nh * v)?,
            wd: Buf::new(wd + 64)?,
            wd_elems: wd / 2,
            yp: f4(att * 2 * inter)?,
            xh: h2(att * inter)?,
            xg: [h2(LOT * dim)?, h2(LOT * dim)?],
            qq: [h2(LOT * cfg.moe_inter)?, h2(LOT * cfg.moe_inter)?],
            ys: f4(LOT * dim)?,
            logits: f4(rows * each)?,
            pidx: f4(rows * k)?,
            pwt: f4(rows * k)?,
            list: Buf::new((each + LOT / JOB + 2) * 2 * hj + LOT * 24 + 4096)?,
            many: {
                let b = Buf::new((rows * k * 2 + LOT + 1) * 4)?;
                let count: Vec<u8> = (0..=LOT as i32).flat_map(i32::to_le_bytes).collect();
                unsafe { put_async(b.ptr + (rows * k * 8) as u64, &count, c.stream)? };
                b
            },
            pair16: if mtp.is_some() { Some(h2(ATT * 2 * dim)?) } else { None },
            guests: None,
            kvb: h2(nh * (cfg.nope + v) * cfg.lora)?,
            mix: h2(att * nh * cfg.lora.max(cfg.nope))?,
            iq: h2(att * cfg.ix_nh * cfg.ix_hd)?,
            prod: f4(part * cfg.ix_nh * BAND.min(ctx.next_multiple_of(IT)))?,
        })
    } else {
        None
    };
    let counter = Buf::new(64)?;
    unsafe { cu::memset_d8_async(counter.ptr, 0, 64, c.stream).map_err(derr)? };
    let two = |n: usize| -> Res<[Buf; 2]> { Ok([h2(n)?, h2(n)?]) };
    let spec = mtp.is_some();
    let (h, start, x) = (f4(rows * dim)?, f4(rows * dim)?, f4(rows * dim)?);
    let (emb, hid) = if spec { (Some(f4(rows * dim)?), Some(f4((rows + 1) * dim)?)) } else { (None, None) };
    let (p, q, po, xg) = (two(STEP * dim)?, two(STEP * ql)?, two(STEP * nh * v)?, two(nk * dim)?);
    let (yw, qlb, score, partb) = (f4(att * cfg.ix_nh)?, f4(att * nh * d)?, f4(part * ctx)?, f4(part * nh * tiles_most * (cfg.lora + 2))?);
    let (ys, logits_e, pwt, pos, src) = (f4(nk * dim)?, f4(STEP * each)?, f4(nk)?, f4(nk)?, f4(nk)?);
    let (gu_a, dn_a) = (Buf::new((nk + 1) * hj)?, Buf::new((nk + 1) * hj)?);
    let (cr, csb, picked) = (Buf::new(64)?, f4(rows * cfg.rope)?, Buf::new(STEP * 8)?);
    let norm = f32b(&g.norm)?;
    let gates = g.gates.iter().map(|(w, b)| Ok((f32b(w)?, *b))).collect::<Res<Vec<_>>>()?;
    c.sync()?;
    drop(slabs);

    // the places take what is left
    let spare = env("CMF_HYB_RESERVE_MB").map_or(1 << 30, |mb| mb << 20);
    let guests = |on: bool| if on && big.is_some() { GUESTS * slot * 2 } else { 0 };
    let free = super::super::card_free().saturating_sub(spare);
    let cap = env("CMF_GLM_SLOTS").unwrap_or(usize::MAX);
    let mut n = (free / slot).min(want).min(cap);
    if n < want {
        n = (free.saturating_sub(guests(true)) / slot).min(cap);
    }
    // several blocks: the driver gives no single one of most of the card
    let mut mem = Vec::new();
    let mut left = n;
    while left > 0 {
        let m = left.min(((8usize << 30) / slot).max(1));
        match Buf::direct(m * slot) {
            Ok(b) => mem.push(b),
            Err(e) => {
                tracing::warn!("glm_loop on CUDA: places for {left} more experts refused ({e})");
                break;
            }
        }
        left -= m;
    }
    let mut places = Places::new(each, ids, shapes, profile(&g.model, nmoe, each), mem, slot, (gu_t.ptr, dn_t.ptr));
    places.fill(c, &hfx, &g.model)?;
    if !places.all() {
        // what has no place here goes into the host's memory, the warmest first, then what may leave the card first
        let ranked = places.ranked();
        let (here, away) = ranked.split_at(places.slots().min(ranked.len()));
        let flat = |v: &mut dyn Iterator<Item = &usize>| v.flat_map(|&k| places.ids[k]).collect::<Vec<_>>();
        let (away, spare) = (flat(&mut away.iter()), flat(&mut here.iter().rev()));
        crate::nemochonk_host::hold_tensors(&g.model, &away, &spare, true);
        super::nemochonk::pin_held(&g.model);
        if let Some(b) = &mut big {
            let shape = places.shapes.iter().max_by_key(|s| s.bytes()).ok_or("no experts")?;
            b.guests = Some(Guests { bus: Bus::new(shape, GUESTS / 2)?, mem: Buf::direct(GUESTS * slot)?, slot, here: [event()?, event()?], done: [event()?, event()?], turn: 0 });
        }
        places.start(c, &hfx, &g.model)?;
    }
    let nvis = cfg.visits.len() + 1;
    let up = HostArena::new(rows * (dim + cfg.rope) * 4 + 4096)?;
    let told = HostArena::new(nvis * TOLD)?;
    told.host_mut(0, nvis * TOLD).ok_or("no room for the picks")?.fill(0);
    let dev = Dev {
        places,
        fx,
        hfx,
        layers: dl,
        mtp,
        norm,
        gates,
        head_set,
        vocab,
        ctx,
        rows,
        banks,
        picks,
        h,
        start,
        emb,
        hid,
        hid_at: None,
        x,
        p,
        ya,
        yqa,
        ykv,
        yk,
        q,
        yq,
        yiq,
        yw,
        ql: qlb,
        score,
        part: partb,
        po,
        xg,
        qq,
        ys,
        logits_e,
        pwt,
        pos,
        src,
        gu_a,
        dn_a,
        gu_t,
        dn_t,
        counter,
        cr,
        cs: csb,
        logits,
        picked,
        big,
        up,
        hx: HostArena::new(STEP * dim * 4)?,
        extra: HostArena::new(STEP * dim * 4)?,
        told,
        out: HostArena::new(STEP * vocab * 4)?,
        seq: 0,
    };
    tracing::info!(
        "glm_loop on CUDA: {} of {want} experts on the card ({:.1} MB each), {ctx} positions, prompts by {rows} rows, drafts {}, ready in {:.0} s",
        dev.places.slots().min(want),
        slot as f64 / 1e6,
        if dev.mtp.is_some() { "on" } else { "off" },
        t0.elapsed().as_secs_f64()
    );
    Ok(dev)
}

/// `CMF_GLM_SPEC=0` or `CMF_MTP=0`: the draft layer stays off the card.
pub(crate) fn spec_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_GLM_SPEC").as_deref() != Ok("0") && std::env::var("CMF_MTP").as_deref() != Ok("0"))
}

/// Tiles a decode row's expert launches sum over: 16 warps from Turing on.
fn k16() -> usize {
    (super::super::cc_major() >= 7) as usize
}

/// Where a pass's rows are: the stream they add to, their first position (host's and card's), their angles.
#[derive(Clone, Copy)]
struct Pass {
    h: u64,
    cr: u64,
    cs: u64,
    pos0: usize,
    n: usize,
}

/// The banks and picks a visit reads.
#[derive(Clone, Copy)]
struct Reads {
    own: u64,
    /// The first cycle's bank, for a later cycle's visit.
    first: Option<u64>,
    picks: u64,
    /// The visit makes the picks with its layer's index.
    choose: bool,
}

/// What the row's next stage takes: its norm's weights.
type Next<'a> = Option<&'a Buf>;

impl Dev {
    fn px(&self, dim: usize) -> Planes {
        Planes { p0: self.p[0].ptr, p1: self.p[1].ptr, p2: self.p[1].ptr, stride: dim }
    }

    fn table(&self, m: &MoeD) -> u64 {
        (m.at * (self.places.each + 1) * std::mem::size_of::<HyJob>()) as u64
    }
}

/// Tiles of keys the rows up to position `end` (exclusive) read: of the picked bank, of all.
fn tiles_of(cfg: &Cfg, end: usize, first: bool) -> (i32, i32) {
    let wt = end.min(cfg.topk).div_ceil(KT);
    (wt as i32, (wt + if first { cfg.window.div_ceil(KT) } else { 0 }) as i32)
}

/// h += y (none: as it is), then its norm into x, the planes, f16 rows and the host's memory (0: not there).
#[allow(clippy::too_many_arguments)]
unsafe fn norm(c: &Ctx, d: &Dev, cfg: &Cfg, h: u64, y: u64, w: Next, x: u64, p: [u64; 2], x16: u64, hx: u64, n: usize) -> Res<()> {
    let (nw, eps) = (w.map_or(0, |b| b.ptr), cfg.eps as f32);
    unsafe { c.launch(d.fx.norm, (n as u32, 1), RT, 0, kargs!(h, y, nw, eps, x, p[0], p[1], x16, hx)) }
}

/// The attention of a few rows, from their planes `p`; what it adds to the stream is left in `ya`.
unsafe fn attend(c: &Ctx, d: &Dev, cfg: &Cfg, l: &LayerD, at: &Pass, r: &Reads) -> Res<()> {
    let (f, fx, n) = (&d.fx, &d.hfx, at.n);
    let (dim, nu, end) = (cfg.dim, n as u32, at.pos0 + n);
    let px = d.px(dim);
    let ix = l.ix.as_ref().filter(|_| r.choose);
    let choose = ix.filter(|_| end > cfg.topk);
    let (eps, zero, nul, topk) = (cfg.eps as f32, 0i32, 0u64, cfg.topk as i32);
    unsafe {
        l.set_a.run(c, fx, &px, dim, n)?;
        let (mut yk, mut iw, mut ib, mut keys) = (0, 0, 0, 0);
        if let Some(i) = ix {
            i.set_k.run(c, fx, &px, dim, n)?;
            (yk, iw, ib, keys) = (d.yk.ptr, i.kn_w.ptr, i.kn_b.ptr, i.keys.ptr);
        }
        let blocks = 2 + u32::from(ix.is_some());
        c.launch(f.lat, (blocks, nu), RT, 0, kargs!(d.yqa.ptr, l.qn.ptr, d.q[0].ptr, d.q[1].ptr, nul, d.ykv.ptr, l.kvn.ptr, r.own, yk, iw, ib, keys, at.cs, at.cr, eps, zero))?;
        let pq = Planes { p0: d.q[0].ptr, p1: d.q[1].ptr, p2: d.q[1].ptr, stride: cfg.q_lora };
        if let Some(i) = choose {
            i.set_q.run(c, fx, &pq, cfg.q_lora, n)?;
            let (ni, di, cap) = (cfg.ix_nh as i32, dim as i32, d.ctx as i32);
            c.launch(f.fmv, (cfg.ix_nh.div_ceil(8) as u32, nu), 256, 0, kargs!(i.wp.ptr, ni, di, d.x.ptr, d.yw.ptr))?;
            c.launch(f.iscore, (end.div_ceil(IT) as u32, nu), 256, 0, kargs!(d.yiq.ptr, d.yw.ptr, i.keys.ptr, at.cs, d.score.ptr, cap, at.cr, zero, zero))?;
            c.launch(f.isel, (nu, 1), 1024, 0, kargs!(d.score.ptr, cap, topk, r.picks, at.cr, zero))?;
        }
        l.set_b.run(c, fx, &pq, cfg.q_lora, n)?;
        c.launch(f.qlat_few, (cfg.nh as u32, nu), 1024, 0, kargs!(d.yq.ptr, l.kvb.0.ptr, l.kvb.1.ptr, at.cs, d.ql.ptr, zero))?;
        look(c, d, cfg, at, r, end, (0, n), 0)?;
        let (_, nt) = tiles_of(cfg, end, r.first.is_some());
        c.launch(f.merge, (cfg.nh as u32, nu), 1024, 0, kargs!(d.part.ptr, nt, l.kvb.0.ptr, l.kvb.1.ptr, d.po[0].ptr, d.po[1].ptr, nul, zero))?;
        let qs = cfg.nh * cfg.v;
        l.set_o.run(c, fx, &Planes { p0: d.po[0].ptr, p1: d.po[1].ptr, p2: d.po[1].ptr, stride: qs }, qs, n)
    }
}

/// The keys of rows `r0 .. r0 + n` of a pass, whose queries begin with row `q0` in `ql`, up to position `end`.
#[allow(clippy::too_many_arguments)]
unsafe fn look(c: &Ctx, d: &Dev, cfg: &Cfg, at: &Pass, r: &Reads, end: usize, (r0, n): (usize, usize), q0: usize) -> Res<()> {
    let scale = (cfg.hd() as f32).powf(-0.5);
    let (wt, nt) = tiles_of(cfg, end, r.first.is_some());
    let (topk, win, r0, q0) = (cfg.topk as i32, cfg.window as i32, r0 as i32, q0 as i32);
    let bank = r.first.unwrap_or(r.own);
    let (f, heads, threads) = if at.n <= STEP { (d.fx.attn_few, 2, 1024) } else { (d.fx.attn, HG, 256) };
    unsafe {
        c.launch_3d(f, ((cfg.nh / heads) as u32, n as u32, nt as u32), threads, 0, kargs!(d.ql.ptr, bank, r.picks, topk, r.own, win, wt, scale, d.part.ptr, nt, at.cr, r0, q0))
    }
}

/// The feed-forward part of a few rows; the stream after it goes on into `next`'s norm.
#[allow(clippy::too_many_arguments)]
unsafe fn ffn(c: &Ctx, d: &Dev, cfg: &Cfg, l: &LayerD, at: &Pass, visit: usize, next: Next, host: Option<&Moe>) -> Res<()> {
    let (f, fx, n, dim) = (&d.fx, &d.hfx, at.n, cfg.dim);
    let px = d.px(dim);
    let m = match &l.ffn {
        FfnD::Dense(w) => unsafe {
            let inter = w.down.cols;
            w.set_gu.run(c, fx, &px, dim, n)?;
            w.set_dn.run(c, fx, &Planes { p0: d.qq[0].ptr, p1: d.qq[1].ptr, p2: d.qq[1].ptr, stride: inter }, inter, n)?;
            return norm(c, d, cfg, at.h, d.ya.ptr, next, d.x.ptr, [d.p[0].ptr, d.p[1].ptr], 0, 0, n);
        },
        FfnD::Moe(m) => m,
    };
    let (inter, nk) = (cfg.moe_inter, n * cfg.top_k);
    let (bg, bd) = ((2 * inter).div_ceil(16), dim.div_ceil(16));
    let apart = [0, 1].map(|i| m.kd[i] != m.kd_shared[i]);
    let flags = i32::from(apart[0]) | i32::from(apart[1]) << 1;
    let (e_i, n_i, k_i, in_i, bg_i, bd_i, nk_i, dim_i) = (m.e as i32, n as i32, cfg.top_k as i32, inter as i32, bg as i32, bd as i32, nk as i32, dim as i32);
    let tab = d.table(m);
    let (gu_t, dn_t, told) = (d.gu_t.ptr + tab, d.dn_t.ptr + tab, d.told.dev + (visit * TOLD) as u64);
    let hj = std::mem::size_of::<HyJob>();
    unsafe {
        c.launch(
            f.route,
            (m.e as u32, n as u32),
            256,
            0,
            kargs!(
                d.x.ptr, m.router.ptr, m.bias.ptr, d.logits_e.ptr, e_i, n_i, k_i, cfg.route_scale, gu_t, dn_t, d.gu_a.ptr, d.dn_a.ptr, d.pwt.ptr, d.pos.ptr, d.src.ptr, d.qq[0].ptr, d.qq[1].ptr,
                d.ys.ptr, in_i, bg_i, bd_i, flags, d.counter.ptr, told, d.seq
            ),
        )?;
        let (x0, x1) = if n > 1 {
            c.launch(f.gather, ((nk + n) as u32, 1), 256, 0, kargs!(d.p[0].ptr, d.p[1].ptr, d.src.ptr, nk_i, d.xg[0].ptr, d.xg[1].ptr))?;
            (d.xg[0].ptr, d.xg[1].ptr)
        } else {
            (px.p0, px.p1)
        };
        let (ks, nt) = (if k16() == 1 { 16 } else { 8 }, nt_of(n));
        // the routed experts, and the shared one behind them or in a launch of its own codec
        let go = |i: usize, jobs: u64, p: (u64, u64), cols: i32, blocks: usize| -> Res<()> {
            let of = |kd: Option<usize>| kd.map_or(fx.mmp[nt][0][k16()], |q| fx.mmpk[nt][0][k16()][q]);
            let count = nk + usize::from(!apart[i]);
            let (count_i, one) = (count as i32, 1i32);
            c.launch(of(m.kd[i]), ((count * blocks) as u32, 1), 32 * ks, 0, kargs!(jobs, count_i, p.0, p.1, p.1, cols, n_i, cols))?;
            if apart[i] {
                let own = jobs + (nk * hj) as u64;
                c.launch(of(m.kd_shared[i]), (blocks as u32, 1), 32 * ks, 0, kargs!(own, one, p.0, p.1, p.1, cols, n_i, cols))?;
            }
            Ok(())
        };
        go(0, d.gu_a.ptr, (x0, x1), dim_i, bg)?;
        go(1, d.dn_a.ptr, (d.qq[0].ptr, d.qq[1].ptr), in_i, bd)?;
        // what the card does not hold, the host adds meanwhile
        let mut extra = 0u64;
        if let Some(moe) = host {
            let picks = told_of(c, d, visit, nk)?;
            let away: Vec<(usize, usize, f32)> = picks.iter().enumerate().filter(|(_, p)| p.0 < 0).map(|(i, p)| (!p.0 as usize, i / cfg.top_k, p.1)).collect();
            if !away.is_empty() {
                host_experts(d, cfg, moe, away, n)?;
                extra = d.extra.dev;
            }
        }
        let (nw, eps) = (next.map_or(0, |b| b.ptr), cfg.eps as f32);
        c.launch(f.out, (n as u32, 1), RT, 0, kargs!(at.h, d.ys.ptr, d.pwt.ptr, d.pos.ptr, n_i, k_i, extra, nw, eps, d.x.ptr, d.p[0].ptr, d.p[1].ptr))
    }
}

/// The picks of a visit in this step, (expert, weight), `!expert` for one the card does not hold: once the card has told them.
fn told_of(c: &Ctx, d: &Dev, visit: usize, nk: usize) -> Res<Vec<(i32, f32)>> {
    let b = d.told.host_read(visit * TOLD, TOLD).ok_or("no such visit")?;
    let at = b.as_ptr();
    let mut spins = 0u32;
    // SAFETY: the card writes the number last, after a fence.
    while unsafe { at.cast::<u32>().read_volatile() } != d.seq {
        spins = spins.wrapping_add(1);
        if spins % (1 << 16) == 0 {
            // a card that has stopped, or is through without a word, tells nothing any more
            let rc = unsafe { cs::cuStreamQuery(c.stream) };
            if rc != cs::cudaError_enum::CUDA_ERROR_NOT_READY && unsafe { at.cast::<u32>().read_volatile() } != d.seq {
                return Err(format!("the router told nothing ({rc:?})"));
            }
        }
        std::hint::spin_loop();
    }
    std::sync::atomic::fence(Ordering::Acquire);
    // SAFETY: plain numbers within the visit's part.
    Ok((0..nk).map(|i| unsafe { at.add(64 + i * 8).cast::<(i32, f32)>().read_volatile() }).collect())
}

/// `away` (expert, row, weight) of the rows the card has just put into `hx`, summed by row into `extra`.
fn host_experts(d: &Dev, cfg: &Cfg, moe: &Moe, mut away: Vec<(usize, usize, f32)>, n: usize) -> Res<()> {
    let dim = cfg.dim;
    away.sort_unstable_by_key(|a| (a.0, a.1));
    let hx = d.hx.host_read(0, n * dim * 4).ok_or("no rows for the host")?;
    // SAFETY: plain numbers in a block of the driver's, which begins on a page.
    let hx: &[f32] = unsafe { std::slice::from_raw_parts(hx.as_ptr().cast(), n * dim) };
    let xs: Vec<&[f32]> = hx.chunks_exact(dim).collect();
    let y = crate::glm_loop::host_experts(cfg, moe, &away.iter().map(|a| (a.0, a.1)).collect::<Vec<_>>(), &xs)?;
    let out = d.extra.host_mut(0, n * dim * 4).ok_or("no room for the host's rows")?;
    // SAFETY: as above; the card reads it only in a launch queued after this.
    let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<f32>(), n * dim) };
    out.fill(0.0);
    for (&(_, r, w), y) in away.iter().zip(y.chunks_exact(dim)) {
        out[r * dim..(r + 1) * dim].iter_mut().zip(y).for_each(|(o, &v)| *o += w * v);
    }
    Ok(())
}

/// After visit `vi`: the end of a cycle, whether another one follows, and the norm the stream goes on with.
struct Step<'a> {
    cycle_ends: Option<(usize, bool)>,
    next: &'a Buf,
}

fn after<'a>(d: &'a Dev, cfg: &Cfg, vi: usize) -> Step<'a> {
    let (li, cy) = cfg.visits[vi];
    let next = cfg.visits.get(vi + 1).map_or(&d.norm, |&(l, _)| &d.layers[l].in_norm);
    let last = cfg.region > 0 && li + 1 == cfg.prelude + cfg.region;
    Step { cycle_ends: last.then_some((cy, cy + 1 < cfg.cycles)), next }
}

fn reads(d: &Dev, cfg: &Cfg, vi: usize, picks: &mut usize) -> Reads {
    let (li, cy) = cfg.visits[vi];
    let has = |l: usize| d.layers[l].ix.is_some();
    let inside = (cfg.prelude..cfg.prelude + cfg.region).contains(&li);
    // the picks of the region's `li`: of the last layer of the region with an index, else what the prelude left
    let of = |li: usize| (cfg.prelude..=li).filter(|&l| has(l)).count();
    if cy > 0 {
        return Reads { own: d.banks[vi].ptr, first: Some(d.banks[li].ptr), picks: d.picks[of(li)].ptr, choose: false };
    }
    if inside {
        *picks = of(li);
    } else if has(li) {
        *picks = 0;
    }
    Reads { own: d.banks[vi].ptr, first: None, picks: d.picks[*picks].ptr, choose: true }
}

/// A few rows, already in `h`, through the whole stack: their normed hidden rows are left in `x` and `p`.
unsafe fn small(c: &Ctx, d: &Dev, layers: &[Layer], cfg: &Cfg, at: &Pass) -> Res<()> {
    let (n, dim) = (at.n, cfg.dim);
    let p = [d.p[0].ptr, d.p[1].ptr];
    let all = d.places.all();
    let mut kept = 0usize;
    unsafe {
        norm(c, d, cfg, at.h, 0, Some(&d.layers[0].in_norm), d.x.ptr, p, 0, 0, n)?;
        for (vi, &(li, cy)) in cfg.visits.iter().enumerate() {
            let l = &d.layers[li];
            if cfg.region > 0 && li == cfg.prelude && cy == 0 {
                cu::memcpy_dtod_async(d.start.ptr, at.h, n * dim * 4, c.stream).map_err(derr)?;
            }
            attend(c, d, cfg, l, at, &reads(d, cfg, vi, &mut kept))?;
            let host = match &layers[li].ffn {
                Ffn::Moe(m) if !all => Some(m),
                _ => None,
            };
            norm(c, d, cfg, at.h, d.ya.ptr, Some(&l.post_norm), d.x.ptr, p, 0, if host.is_some() { d.hx.dev } else { 0 }, n)?;
            let s = after(d, cfg, vi);
            ffn(c, d, cfg, l, at, vi, if s.cycle_ends.is_some() { None } else { Some(s.next) }, host)?;
            if let Some((cy, more)) = s.cycle_ends {
                gate(c, d, cfg, at.h, cy, more, s.next, p, 0, n)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn gate(c: &Ctx, d: &Dev, cfg: &Cfg, h: u64, cycle: usize, more: bool, next: &Buf, p: [u64; 2], x16: u64, n: usize) -> Res<()> {
    let ((w, b), more, eps) = (&d.gates[cycle], i32::from(more), cfg.eps as f32);
    unsafe { c.launch(d.fx.gate, (n as u32, 1), RT, 0, kargs!(h, d.start.ptr, w.ptr, *b, more, next.ptr, eps, d.x.ptr, p[0], p[1], x16)) }
}

/// A matrix's tiles on the card, wherever they lie.
struct Tiles {
    kind: i32,
    w: u64,
    aux0: u64,
    aux1: u64,
    rows: usize,
    cols: usize,
}

impl Tiles {
    fn of_job(j: &HyJob, cols: usize) -> Self {
        Self { kind: j.kind & 0xff, w: j.w, aux0: j.aux0, aux1: j.aux1, rows: j.rows as usize, cols }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn wmul(c: &Ctx, d: &Dev, b: &Big, m: &DevMat, x: u64, y: u64, n: usize, alpha: f32, beta: f32) -> Res<()> {
    let t = Tiles { kind: i32::from(m.kind), w: m.w.ptr, aux0: m.aux0(), aux1: m.aux1(), rows: m.rows, cols: m.cols };
    unsafe { tmul(c, d, b, &t, x, y, n, alpha, beta) }
}

/// c = alpha W x + beta c for a prompt's f16 rows: the weight's tiles expanded a band at a time, and cuBLAS.
#[allow(clippy::too_many_arguments)]
unsafe fn tmul(c: &Ctx, d: &Dev, b: &Big, m: &Tiles, x: u64, y: u64, n: usize, alpha: f32, beta: f32) -> Res<()> {
    let fx = &d.hfx;
    let (rows_i, cols_i, wd) = (m.rows as i32, m.cols as i32, b.wd.ptr);
    let ntile = m.rows.div_ceil(16);
    let band = (b.wd_elems / m.cols / 16).max(1);
    let mut t0 = 0usize;
    while t0 < ntile {
        let nt = band.min(ntile - t0);
        let (r0, nr) = (t0 * 16, (nt * 16).min(m.rows - t0 * 16));
        let grid = (((nt * m.cols) as u64).div_ceil(256) as u32, 1);
        let (t0_i, nt_i, zero) = (t0 as i32, nt as i32, 0i32);
        unsafe {
            match m.kind {
                5 => c.launch(fx.expand_i8, grid, 256, 0, kargs!(m.w, m.aux1, m.aux0, wd, rows_i, cols_i, t0_i, nt_i, zero))?,
                15 => {
                    let one = 1i32;
                    c.launch(fx.expand_i8, grid, 256, 0, kargs!(m.w, m.aux1, m.aux0, wd, rows_i, cols_i, t0_i, nt_i, one))?;
                }
                1 => c.launch(fx.expand_q2, grid, 256, 0, kargs!(m.w, m.aux0, m.aux1, wd, rows_i, cols_i, t0_i, nt_i, zero))?,
                6 => c.launch(fx.expand_pr, grid, 256, 0, kargs!(m.w, m.aux0, m.aux1, wd, rows_i, cols_i, t0_i, nt_i))?,
                k => return Err(format!("a prompt over tiles of kind {k}")),
            }
            c.gemm(true, false, nr, n, m.cols, alpha, wd, m.cols, x, m.cols, beta, y + (r0 * 4) as u64, m.rows, Gemm::Half)?;
        }
        t0 += nt;
    }
    Ok(())
}

/// [`attend`] for a prompt's rows, from their f16 rows.
unsafe fn attend_big(c: &Ctx, d: &Dev, b: &Big, cfg: &Cfg, l: &LayerD, at: &Pass, r: &Reads) -> Res<()> {
    let (f, n, dim) = (&d.fx, at.n, cfg.dim);
    let ix = l.ix.as_ref().filter(|_| r.choose);
    let choose = ix.filter(|_| at.pos0 + n > cfg.topk);
    let (nul, topk, cap) = (0u64, cfg.topk as i32, d.ctx as i32);
    let qs = cfg.nh * cfg.v;
    unsafe {
        wmul(c, d, b, &l.qa, b.x16.ptr, d.yqa.ptr, n, 1.0, 0.0)?;
        keys_big(c, d, b, cfg, l, at, r.own, ix.is_some(), (d.yqa.ptr, b.q16.ptr), n)?;
        let (nh, np, lr, v, hv) = (cfg.nh, cfg.nope, cfg.lora, cfg.v, cfg.nope + cfg.v);
        c.launch(f.kvb, ((nh * hv).div_ceil(8) as u32, 1), 256, 0, kargs!(l.kvb.0.ptr, l.kvb.1.ptr, b.kvb.ptr))?;
        for r0 in (0..n).step_by(ATT) {
            let cn = ATT.min(n - r0);
            let q16 = b.q16.ptr + (r0 * cfg.q_lora * 2) as u64;
            if let Some(i) = choose {
                wmul(c, d, b, &i.wq, q16, d.yiq.ptr, cn, 1.0, 0.0)?;
                c.gemm(true, false, cfg.ix_nh, cn, dim, 1.0, i.wp.ptr, dim, d.x.ptr + (r0 * dim * 4) as u64, dim, 0.0, d.yw.ptr, cfg.ix_nh, Gemm::F32)?;
                let q0 = r0 as i32;
                c.launch(f.iq, (cn as u32, 1), 256, 0, kargs!(d.yiq.ptr, at.cs, b.iq.ptr, q0))?;
            }
            wmul(c, d, b, &l.qb, q16, d.yq.ptr, cn, 1.0, 0.0)?;
            let q0 = r0 as i32;
            c.launch(f.qhalf, (nh as u32, cn as u32), 256, 0, kargs!(d.yq.ptr, at.cs, b.mix.ptr, d.ql.ptr, q0))?;
            // every head's own part of kv_b: the keys' rows, transposed, against the queries
            gemm_batched_h(c, false, lr, cn, np, 1.0, b.kvb.ptr, lr, hv * lr, b.mix.ptr, nh * np, np, d.ql.ptr, nh * (lr + cfg.rope), lr + cfg.rope, nh)?;
            for p in (0..cn).step_by(PART) {
                let pn = PART.min(cn - p);
                let (row, end) = ((r0 + p) as i32, at.pos0 + r0 + p + pn);
                if let Some(i) = choose.filter(|_| end > cfg.topk) {
                    let (ni, di) = (cfg.ix_nh, cfg.ix_hd);
                    let band = b.prod.bytes / (4 * PART * ni);
                    for t0 in (0..end).step_by(band) {
                        let nt = band.min(end - t0);
                        c.gemm(true, false, pn * ni, nt, di, 1.0, b.iq.ptr + (p * ni * di * 2) as u64, di, i.keys.ptr + (t0 * di * 2) as u64, di, 0.0, b.prod.ptr, pn * ni, Gemm::Half)?;
                        let (t0, nt_i, pn_i) = (t0 as i32, nt as i32, pn as i32);
                        c.launch(f.iband, (nt.div_ceil(256) as u32, pn as u32), 256, 0, kargs!(b.prod.ptr, d.yw.ptr, d.score.ptr, cap, at.cr, row, q0, t0, nt_i, pn_i))?;
                    }
                    c.launch(f.isel, (pn as u32, 1), 1024, 0, kargs!(d.score.ptr, cap, topk, r.picks, at.cr, row))?;
                }
                look(c, d, cfg, at, r, end, (r0 + p, pn), r0)?;
                let ((_, nt), p_i) = (tiles_of(cfg, end, r.first.is_some()), p as i32);
                c.launch(f.join, (nh as u32, pn as u32), 256, 0, kargs!(d.part.ptr, nt, b.mix.ptr, p_i))?;
            }
            // the values' rows against what the heads mixed, where the queries were
            gemm_batched_h(c, true, v, cn, lr, 1.0, b.kvb.ptr + (np * lr * 2) as u64, lr, hv * lr, b.mix.ptr, nh * lr, lr, d.yq.ptr, nh * v, v, nh)?;
            let all = (cn * qs) as i32;
            c.launch(f.half, ((cn * qs).div_ceil(2048) as u32, 1), 256, 0, kargs!(d.yq.ptr, b.o16.ptr, all))?;
            debug_assert_eq!(l.o.cols, qs);
            wmul(c, d, b, &l.o, b.o16.ptr, d.ya.ptr + (r0 * dim * 4) as u64, cn, 1.0, 0.0)?;
        }
    }
    Ok(())
}

/// The keys and values of a prompt's rows (their f16 rows in `x16`) into the bank `own`, with the index's; `q`: the queries'
/// latents and where their normed rows go (0: none).
#[allow(clippy::too_many_arguments)]
unsafe fn keys_big(c: &Ctx, d: &Dev, b: &Big, cfg: &Cfg, l: &LayerD, at: &Pass, own: u64, index: bool, q: (u64, u64), n: usize) -> Res<()> {
    let (mut yk, mut iw, mut ib, mut keys) = (0u64, 0u64, 0u64, 0u64);
    let (eps, zero, nul) = (cfg.eps as f32, 0i32, 0u64);
    unsafe {
        wmul(c, d, b, &l.kva, b.x16.ptr, d.ykv.ptr, n, 1.0, 0.0)?;
        if let Some(i) = l.ix.as_ref().filter(|_| index) {
            wmul(c, d, b, &i.wk, b.x16.ptr, d.yk.ptr, n, 1.0, 0.0)?;
            (yk, iw, ib, keys) = (d.yk.ptr, i.kn_w.ptr, i.kn_b.ptr, i.keys.ptr);
        }
        let blocks = 2 + u32::from(yk != 0);
        c.launch(d.fx.lat, (blocks, n as u32), 256, 0, kargs!(q.0, l.qn.ptr, nul, nul, q.1, d.ykv.ptr, l.kvn.ptr, own, yk, iw, ib, keys, at.cs, at.cr, eps, zero))
    }
}

/// h += W2 (silu(W0 x) * W1 x) for a prompt's f16 rows.
unsafe fn glu_big(c: &Ctx, d: &Dev, b: &Big, pair: &DevMat, down: &DevMat, h: u64, n: usize) -> Res<()> {
    let (dim, inter) = (pair.cols, down.cols);
    for r0 in (0..n).step_by(ATT) {
        let cn = ATT.min(n - r0);
        let (in_i, cn_i, act, lim) = (inter as i32, cn as i32, 0i32, 0f32);
        unsafe {
            wmul(c, d, b, pair, b.x16.ptr + (r0 * dim * 2) as u64, b.yp.ptr, cn, 1.0, 0.0)?;
            // the product over 16, so that f16 holds it
            c.launch(d.hfx.silu_pair, ((cn * inter).div_ceil(256) as u32, 1), 256, 0, kargs!(b.yp.ptr, b.xh.ptr, in_i, cn_i, act, lim))?;
            wmul(c, d, b, down, b.xh.ptr, h + (r0 * dim * 4) as u64, cn, 16.0, 1.0)?;
        }
    }
    Ok(())
}

/// A batch of a prompt's experts: their jobs, whom each of its rows is of, and where it is added with which weight.
#[derive(Default)]
struct Lot {
    gu: Vec<HyJob>,
    dn: Vec<HyJob>,
    src: Vec<i32>,
    wt: Vec<f32>,
}

impl Lot {
    /// `uses` (row, weight) of the expert with `jobs`.
    fn add(&mut self, d: &Big, cfg: &Cfg, jobs: [HyJob; 2], uses: &[(u32, f32)]) {
        let (dim, inter) = (cfg.dim, cfg.moe_inter);
        let (bg, bd) = ((2 * inter).div_ceil(16), dim.div_ceil(16));
        for part in uses.chunks(JOB) {
            let (at, j) = (self.src.len(), self.gu.len());
            let two = |b: &[Buf; 2], i: usize| b[i].ptr + (at * inter * 2) as u64;
            self.gu.push(HyJob { y: two(&d.qq, 0), res: two(&d.qq, 1), ystride: inter as i32, blk0: (j * bg) as i32, xoff: (at * dim) as i32, nr: part.len() as i32, ..jobs[0] });
            self.dn.push(HyJob { y: d.ys.ptr + (at * dim * 4) as u64, res: 0, ystride: dim as i32, blk0: (j * bd) as i32, xoff: (at * inter) as i32, nr: part.len() as i32, ..jobs[1] });
            self.src.extend(part.iter().map(|u| u.0 as i32));
            self.wt.extend(part.iter().map(|u| u.1));
        }
    }

    /// The batch through the card, its sums into `h`.
    unsafe fn run(&mut self, c: &Ctx, d: &Dev, b: &Big, cfg: &Cfg, h: u64) -> Res<()> {
        if self.src.is_empty() {
            return Ok(());
        }
        let (dim, inter, fx) = (cfg.dim, cfg.moe_inter, &d.hfx);
        // the sums by the row they go to
        let mut order: Vec<i32> = (0..self.src.len() as i32).collect();
        order.sort_by_key(|&q| self.src[q as usize]);
        let (mut to, mut off) = (Vec::new(), Vec::new());
        for (i, &q) in order.iter().enumerate() {
            let r = self.src[q as usize];
            if to.last() != Some(&r) {
                to.push(r);
                off.push(i as i32);
            }
        }
        off.push(order.len() as i32);
        let w: Vec<f32> = order.iter().map(|&q| self.wt[q as usize]).collect();
        // SAFETY: plain numbers.
        let raw = |p: *const u8, n: usize| unsafe { std::slice::from_raw_parts(p, n) };
        let hj = std::mem::size_of::<HyJob>();
        let parts = [
            raw(self.gu.as_ptr().cast(), self.gu.len() * hj),
            raw(self.dn.as_ptr().cast(), self.dn.len() * hj),
            raw(self.src.as_ptr().cast(), self.src.len() * 4),
            raw(to.as_ptr().cast(), to.len() * 4),
            raw(off.as_ptr().cast(), off.len() * 4),
            raw(order.as_ptr().cast(), order.len() * 4),
            raw(w.as_ptr().cast(), w.len() * 4),
        ];
        let mut all = Vec::with_capacity(b.list.bytes);
        let at = parts.map(|p| {
            all.resize(all.len().next_multiple_of(64), 0);
            let at = b.list.ptr + all.len() as u64;
            all.extend_from_slice(p);
            at
        });
        if all.len() > b.list.bytes {
            return Err("a batch of experts larger than its lists".into());
        }
        let (one, nj, rows) = (1f32, self.gu.len(), self.src.len());
        let (nj_i, dim_i, in_i, job_i) = (nj as i32, dim as i32, inter as i32, JOB as i32);
        let (bg, bd) = ((2 * inter).div_ceil(16), dim.div_ceil(16));
        unsafe {
            put_async(b.list.ptr, &all, c.stream)?;
            c.launch(d.fx.rows, (rows as u32, 1), 256, 0, kargs!(d.x.ptr, at[2], b.xg[0].ptr, b.xg[1].ptr))?;
            c.launch(fx.mmp_g[1], ((nj * bg) as u32, 1), 256, 0, kargs!(at[0], nj_i, b.xg[0].ptr, b.xg[1].ptr, b.xg[1].ptr, dim_i, job_i, dim_i))?;
            c.launch(fx.mmp_g[1], ((nj * bd) as u32, 1), 256, 0, kargs!(at[1], nj_i, b.qq[0].ptr, b.qq[1].ptr, b.qq[1].ptr, in_i, job_i, in_i))?;
            c.launch(d.fx.sum, (to.len() as u32, 1), 256, 0, kargs!(h, b.ys.ptr, at[3], at[4], at[5], at[6], one))?;
        }
        *self = Self::default();
        Ok(())
    }
}

/// The routed experts of a prompt's rows: those on the card first, the others brought for it, half of the guests' room at a time.
#[allow(clippy::too_many_arguments)]
unsafe fn moe_big(c: &Ctx, d: &mut Dev, b: &mut Big, cfg: &Cfg, li: usize, h: u64, n: usize, model: &CmfModel) -> Res<()> {
    let (dim, k) = (cfg.dim, cfg.top_k);
    let (at, e) = match &d.layers[li].ffn {
        FfnD::Moe(m) => (m.at, m.e),
        FfnD::Dense(m) => return unsafe { glu_big(c, d, b, &m.pair, &m.down, h, n) },
    };
    let mut raw = vec![0u8; n * k * 8];
    unsafe {
        let FfnD::Moe(m) = &d.layers[li].ffn else { return Ok(()) };
        c.gemm(true, false, e, n, dim, 1.0, m.router.ptr, dim, d.x.ptr, dim, 0.0, b.logits.ptr, e, Gemm::F32)?;
        let (n_i, e_i, k_i) = (n as i32, e as i32, k as i32);
        c.launch(d.fx.topk, (n.div_ceil(8) as u32, 1), 256, 0, kargs!(b.logits.ptr, m.bias.ptr, n_i, e_i, k_i, cfg.route_scale, b.pidx.ptr, b.pwt.ptr))?;
        let (idx, wt) = raw.split_at_mut(n * k * 4);
        get_async(idx, b.pidx.ptr, c.stream)?;
        get_async(wt, b.pwt.ptr, c.stream)?;
        glu_big(c, d, b, &m.pair, &m.down, h, n)?;
    }
    c.sync()?;
    let num = |i: usize| [raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]];
    let mut uses: Vec<Vec<(u32, f32)>> = vec![Vec::new(); e];
    for i in 0..n * k {
        let x = i32::from_le_bytes(num(i)) as usize;
        uses.get_mut(x).ok_or("the router chose nobody")?.push(((i / k) as u32, f32::from_le_bytes(num(n * k + i))));
    }
    let key = at * d.places.each;
    let mut lot = Lot::default();
    // the experts of many rows: each one's place in the lists
    let least = env("CMF_GLM_MANY").unwrap_or(MANY).max(1);
    let (mut rows, mut wts, mut many) = (Vec::with_capacity(n * k * 4), Vec::with_capacity(n * k * 4), vec![None; e]);
    for (x, u) in uses.iter().enumerate().filter(|(_, u)| u.len() >= least) {
        many[x] = Some(rows.len() / 4);
        for &(r, w) in u {
            rows.extend_from_slice(&r.to_le_bytes());
            wts.extend_from_slice(&w.to_le_bytes());
        }
    }
    if !rows.is_empty() {
        unsafe {
            put_async(b.many.ptr, &rows, c.stream)?;
            put_async(b.many.ptr + (d.rows * k * 4) as u64, &wts, c.stream)?;
        }
    }
    let mut away = Vec::new();
    for (x, u) in uses.iter().enumerate().filter(|(_, u)| !u.is_empty()) {
        // a prompt's rows say less about the answer than its own tokens
        d.places.ask(key + x, u.len() as f32 * 0.1);
        match d.places.at(key + x) {
            Some(jobs) => unsafe { feed(c, d, b, cfg, &mut lot, jobs, u, many[x], h)? },
            None => away.push(x),
        }
    }
    unsafe { lot.run(c, d, b, cfg, h)? };
    if away.is_empty() {
        return Ok(());
    }
    let mut g = b.guests.take().ok_or("experts without a place, and no room for guests")?;
    let went = (|| -> Res<()> {
        let held = ExpertBytes::of(model);
        for some in away.chunks(GUESTS / 2) {
            let half = g.turn;
            g.turn ^= 1;
            let base = |i: usize| g.mem.ptr + ((half * GUESTS / 2 + i) * g.slot) as u64;
            // nobody computes with what was there any more
            unsafe { cs::cuStreamWaitEvent(g.bus.stream, g.done[half], 0) }.result().map_err(derr)?;
            for (i, &x) in some.iter().enumerate() {
                g.bus.send(c, &d.hfx, &held, d.places.ids[key + x], &d.places.shapes[key + x], base(i))?;
            }
            unsafe { cu::event::record(g.here[half], g.bus.stream) }.map_err(derr)?;
            c.wait_event(g.here[half])?;
            for (i, &x) in some.iter().enumerate() {
                unsafe { feed(c, d, b, cfg, &mut lot, d.places.shapes[key + x].jobs(base(i)), &uses[x], many[x], h)? };
            }
            unsafe { lot.run(c, d, b, cfg, h)? };
            c.record_event(g.done[half])?;
        }
        Ok(())
    })();
    b.guests = Some(g);
    went
}

/// An expert's many rows (`n` of them from `at` in the lists of `many`), as [`glu_big`] has a matrix every row goes through.
#[allow(clippy::too_many_arguments)]
unsafe fn expert_big(c: &Ctx, d: &Dev, b: &Big, cfg: &Cfg, jobs: &[HyJob; 2], at: usize, n: usize, h: u64) -> Res<()> {
    let (dim, inter) = (cfg.dim, cfg.moe_inter);
    let (pair, down) = (Tiles::of_job(&jobs[0], dim), Tiles::of_job(&jobs[1], inter));
    let list = |i: usize, at: usize| b.many.ptr + ((d.rows * cfg.top_k * i + at) * 4) as u64;
    let most = LOT.min(ATT * cfg.inter.max(inter) / inter);
    let (in_i, act, lim, one, nul) = (inter as i32, 0i32, 0f32, 1f32, 0u64);
    for r0 in (0..n).step_by(most) {
        let cn = most.min(n - r0);
        let (cn_i, to, w, count) = (cn as i32, list(0, at + r0), list(1, at + r0), list(2, 0));
        unsafe {
            c.launch(d.fx.rows, (cn as u32, 1), 256, 0, kargs!(d.x.ptr, to, b.xg[0].ptr, nul))?;
            tmul(c, d, b, &pair, b.xg[0].ptr, b.yp.ptr, cn, 1.0, 0.0)?;
            c.launch(d.hfx.silu_pair, ((cn * inter).div_ceil(256) as u32, 1), 256, 0, kargs!(b.yp.ptr, b.xh.ptr, in_i, cn_i, act, lim))?;
            tmul(c, d, b, &down, b.xh.ptr, b.ys.ptr, cn, 16.0, 0.0)?;
            c.launch(d.fx.sum, (cn as u32, 1), 256, 0, kargs!(h, b.ys.ptr, to, count, count, w, one))?;
        }
    }
    Ok(())
}

/// An expert's rows into the batch, which runs whenever it is full; those of `many`, at its place in the lists, at once.
#[allow(clippy::too_many_arguments)]
unsafe fn feed(c: &Ctx, d: &Dev, b: &Big, cfg: &Cfg, lot: &mut Lot, jobs: [HyJob; 2], mut uses: &[(u32, f32)], many: Option<usize>, h: u64) -> Res<()> {
    if let Some(at) = many {
        return unsafe { expert_big(c, d, b, cfg, &jobs, at, uses.len(), h) };
    }
    while !uses.is_empty() {
        let room = LOT - lot.src.len();
        let (now, rest) = uses.split_at(room.min(uses.len()));
        lot.add(b, cfg, jobs, now);
        uses = rest;
        if lot.src.len() == LOT {
            unsafe { lot.run(c, d, b, cfg, h)? };
        }
    }
    Ok(())
}

/// A prompt's rows, already in `h`, through the whole stack: their normed hidden rows are left in `x`.
unsafe fn large(c: &Ctx, d: &mut Dev, b: &mut Big, cfg: &Cfg, at: &Pass, model: &CmfModel) -> Res<()> {
    let (n, none) = (at.n, [0u64; 2]);
    let mut kept = 0usize;
    unsafe {
        norm(c, d, cfg, at.h, 0, Some(&d.layers[0].in_norm), d.x.ptr, none, b.x16.ptr, 0, n)?;
        for (vi, &(li, cy)) in cfg.visits.iter().enumerate() {
            if cfg.region > 0 && li == cfg.prelude && cy == 0 {
                cu::memcpy_dtod_async(d.start.ptr, at.h, n * cfg.dim * 4, c.stream).map_err(derr)?;
            }
            let r = reads(d, cfg, vi, &mut kept);
            attend_big(c, d, b, cfg, &d.layers[li], at, &r)?;
            norm(c, d, cfg, at.h, d.ya.ptr, Some(&d.layers[li].post_norm), d.x.ptr, none, b.x16.ptr, 0, n)?;
            moe_big(c, d, b, cfg, li, at.h, n, model)?;
            let s = after(d, cfg, vi);
            match s.cycle_ends {
                Some((cy, more)) => gate(c, d, cfg, at.h, cy, more, s.next, none, b.x16.ptr, n)?,
                None => norm(c, d, cfg, at.h, 0, Some(s.next), d.x.ptr, none, b.x16.ptr, 0, n)?,
            }
        }
    }
    Ok(())
}

/// The embeddings, angles and first position of `ids` on their way to the card.
fn enter(c: &Ctx, d: &Dev, g: &Globals, cfg: &Cfg, ids: &[u32], pos0: usize, pics: Option<&Media>) -> Res<Pass> {
    let (n, dim) = (ids.len(), cfg.dim);
    let (hb, cb) = (n * dim * 4, n * cfg.rope * 4);
    let buf = d.up.host_mut(0, hb + cb + 64).ok_or("a pass larger than its room")?;
    // SAFETY: plain numbers in a block of the driver's, which begins on a page; the steps before are through.
    let v = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<f32>(), (hb + cb) / 4) };
    let (rows, cs) = v.split_at_mut(n * dim);
    for (r, (&t, row)) in ids.iter().zip(rows.chunks_exact_mut(dim)).enumerate() {
        match pics.and_then(|p| p.row(pos0 + r, dim)) {
            Some(e) => row.copy_from_slice(e),
            None => g.embed.row_f32(t as usize, row),
        }
        crate::glm_loop::turns(cfg, crate::glm_loop::place_of(pics, pos0 + r), &mut cs[r * cfg.rope..(r + 1) * cfg.rope]);
    }
    buf[hb + cb..hb + cb + 4].copy_from_slice(&(pos0 as i32).to_le_bytes());
    let to = d.emb.as_ref().map_or(d.h.ptr, |b| b.ptr);
    unsafe {
        put_async(to, &buf[..hb], c.stream)?;
        put_async(d.cs.ptr, &buf[hb..hb + cb], c.stream)?;
        put_async(d.cr.ptr, &buf[hb + cb..hb + cb + 4], c.stream)?;
        if to != d.h.ptr {
            cu::memcpy_dtod_async(d.h.ptr, to, hb, c.stream).map_err(derr)?;
        }
    }
    Ok(Pass { h: d.h.ptr, cr: d.cr.ptr, cs: d.cs.ptr, pos0, n })
}

/// Before a pass at `pos0`: the hidden row of the position before it to the front of `hid`, if it is still there.
fn hidden_before(c: &Ctx, d: &mut Dev, dim: usize, pos0: usize) -> Res<bool> {
    let (Some(hid), Some((first, count))) = (&d.hid, d.hid_at) else { return Ok(false) };
    // row 0 is of position first - 1, or of none
    let Some(row) = pos0.checked_sub(first).filter(|&r| r > 0 && r <= count) else { return Ok(false) };
    unsafe { cu::memcpy_dtod_async(hid.ptr, hid.ptr + (row * dim * 4) as u64, dim * 4, c.stream).map_err(derr)? };
    Ok(true)
}

/// After a pass: its normed hidden rows are kept, and the draft layer reads the pass's tokens with the hidden rows before
/// them. `before`: the row before the first is there and not read yet with this token.
unsafe fn read_along(c: &Ctx, d: &mut Dev, cfg: &Cfg, at: &Pass, before: bool) -> Res<()> {
    let (Some(m), Some(hid), Some(emb)) = (&d.mtp, &d.hid, &d.emb) else { return Ok(()) };
    let (dim, n) = (cfg.dim, at.n);
    let own = d.banks.last().ok_or("no bank")?.ptr;
    let eps = cfg.eps as f32;
    unsafe {
        cu::memcpy_dtod_async(hid.ptr + (dim * 4) as u64, d.x.ptr, n * dim * 4, c.stream).map_err(derr)?;
        let from = usize::from(!before);
        let pos = at.pos0 as i32 - 1;
        // (a few bytes: the driver has copied them when the call returns)
        put_async(m.cr.ptr, &pos.to_le_bytes(), c.stream)?;
        let mut r0 = from;
        while r0 < n {
            let cn = (n - r0).min(if n > STEP { ATT } else { STEP });
            let (e, h) = (emb.ptr + (r0 * dim * 4) as u64, hid.ptr + (r0 * dim * 4) as u64);
            // the angles of the rows' tokens; the bank a position before them
            let row = Pass { h: m.h.ptr, cr: m.cr.ptr, cs: at.cs, pos0: at.pos0 + r0, n: cn };
            let (nul, r_i) = (0u64, r0 as i32);
            if n > STEP {
                let b = d.big.as_ref().ok_or("a prompt without its room")?;
                let pair = b.pair16.as_ref().ok_or("a prompt without its room")?;
                c.launch(d.fx.pair, (2, cn as u32), RT, 0, kargs!(e, h, m.enorm.ptr, m.hnorm.ptr, eps, nul, nul, pair.ptr))?;
                wmul(c, d, b, &m.eh, pair.ptr, m.h.ptr, cn, 1.0, 0.0)?;
                norm(c, d, cfg, m.h.ptr, 0, Some(&m.layer.in_norm), 0, [0; 2], b.x16.ptr, 0, cn)?;
                wmul(c, d, b, &m.layer.kva, b.x16.ptr, d.ykv.ptr, cn, 1.0, 0.0)?;
                if let Some(i) = &m.layer.ix {
                    wmul(c, d, b, &i.wk, b.x16.ptr, d.yk.ptr, cn, 1.0, 0.0)?;
                }
            } else {
                c.launch(d.fx.pair, (2, cn as u32), RT, 0, kargs!(e, h, m.enorm.ptr, m.hnorm.ptr, eps, m.pair[0].ptr, m.pair[1].ptr, nul))?;
                m.set_eh.run(c, &d.hfx, &Planes { p0: m.pair[0].ptr, p1: m.pair[1].ptr, p2: m.pair[1].ptr, stride: 2 * dim }, 2 * dim, cn)?;
                norm(c, d, cfg, m.h.ptr, 0, Some(&m.layer.in_norm), 0, [d.p[0].ptr, d.p[1].ptr], 0, 0, cn)?;
                let px = d.px(dim);
                m.layer.set_a.run(c, &d.hfx, &px, dim, cn)?;
                if let Some(i) = &m.layer.ix {
                    i.set_k.run(c, &d.hfx, &px, dim, cn)?;
                }
            }
            let (yk, iw, ib, keys) = m.layer.ix.as_ref().map_or((0, 0, 0, 0), |i| (d.yk.ptr, i.kn_w.ptr, i.kn_b.ptr, i.keys.ptr));
            let blocks = 2 + u32::from(yk != 0);
            c.launch(d.fx.lat, (blocks, cn as u32), 256, 0, kargs!(nul, m.layer.qn.ptr, nul, nul, nul, d.ykv.ptr, m.layer.kvn.ptr, own, yk, iw, ib, keys, row.cs, row.cr, eps, r_i))?;
            r0 += cn;
        }
    }
    d.hid_at = Some((at.pos0, n));
    Ok(())
}

/// The heat of what a pass asked for, and the experts it asked for in vain on their way.
fn settle(c: &Ctx, d: &mut Dev, cfg: &Cfg, visits: std::ops::Range<usize>, n: usize, tokens: usize, model: &CmfModel) -> Res<()> {
    if d.places.all() {
        return Ok(());
    }
    let mut missed = Vec::new();
    for vi in visits {
        let l = match cfg.visits.get(vi) {
            Some(&(li, _)) => &d.layers[li],
            None => &d.mtp.as_ref().ok_or("no draft layer")?.layer,
        };
        let FfnD::Moe(m) = &l.ffn else { continue };
        let key = m.at * d.places.each;
        for (e, _) in told_of(c, d, vi, n * cfg.top_k)? {
            let x = key + if e < 0 { !e } else { e } as usize;
            d.places.ask(x, 1.0);
            if e < 0 {
                missed.push(x);
            }
        }
    }
    d.places.turn(c, model, tokens, &mut missed)
}

fn forward_(c: &Ctx, d: &mut Dev, g: &Globals, layers: &[Layer], cfg: &Cfg, ids: &[u32], pos0: usize, want: usize, logits: &mut Vec<f32>, pics: Option<&Media>) -> Res<()> {
    let dim = cfg.dim;
    let mut at = pos0;
    let mut left = ids;
    while !left.is_empty() {
        let n = left.len().min(d.rows);
        let (now, rest) = left.split_at(n);
        left = rest;
        // the draft layer has read this pass's first token already when it drafted from it
        let read = d.mtp.as_ref().and_then(|m| m.read) == Some((at, now[0]));
        let before = hidden_before(c, d, dim, at)? && !read;
        let pass = enter(c, d, g, cfg, now, at, pics)?;
        d.seq = d.seq.wrapping_add(1).max(1);
        let last = left.is_empty();
        let w = if last { want.min(n) } else { 0 };
        if n > STEP {
            let mut b = d.big.take().ok_or("a prompt without its room")?;
            let ran = unsafe { large(c, d, &mut b, cfg, &pass, &g.model) };
            d.big = Some(b);
            ran?;
            if w > 0 {
                let off = ((n - w) * dim * 4) as u64;
                unsafe { norm(c, d, cfg, pass.h + off, 0, Some(&d.norm), 0, [d.p[0].ptr, d.p[1].ptr], 0, 0, w)? };
            }
        } else {
            unsafe { small(c, d, layers, cfg, &pass)? };
        }
        if w > 0 {
            let skip = if n > STEP { 0 } else { ((n - w) * dim * 2) as u64 };
            let p = Planes { p0: d.p[0].ptr + skip, p1: d.p[1].ptr + skip, p2: d.p[1].ptr + skip, stride: dim };
            unsafe {
                d.head_set.run(c, &d.hfx, &p, dim, w)?;
                get_async(d.out.host_mut(0, w * d.vocab * 4).ok_or("no room for the logits")?, d.logits.ptr, c.stream)?;
            }
        }
        unsafe { read_along(c, d, cfg, &pass, before)? };
        if let Some(m) = &mut d.mtp {
            m.read = None;
        }
        c.sync()?;
        if w > 0 {
            let b = d.out.host_read(0, w * d.vocab * 4).ok_or("no room for the logits")?;
            logits.clear();
            // SAFETY: plain numbers in a block of the driver's, which begins on a page.
            logits.extend_from_slice(unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<f32>(), w * d.vocab) });
        }
        if n > STEP {
            d.places.turn(c, &g.model, 0, &mut Vec::new())?;
        } else {
            settle(c, d, cfg, 0..cfg.visits.len(), n, 1, &g.model)?;
        }
        at += n;
    }
    Ok(())
}

/// Runs `f` on the stack of `g`'s model, which holds sequence `seq` (`fresh`: from its first token on). None: it is not there.
fn with<T>(g: &Globals, layers: &[Layer], cfg: &Cfg, seq: u64, fresh: bool, f: impl FnOnce(&'static Ctx, &mut Dev) -> Res<T>) -> Option<T> {
    if !super::super::enabled() {
        return None;
    }
    let c = super::super::ctx()?;
    c.current().ok()?;
    let uid = g.model.uid();
    if DECLINED.lock().unwrap().contains(&uid) {
        return None;
    }
    let mut guard = DEVICES.lock().unwrap();
    if !fresh && !guard.as_ref().is_some_and(|(m, s, _)| *m == uid && *s == seq) {
        return None;
    }
    if guard.as_ref().is_none_or(|(m, ..)| *m != uid) {
        *guard = None;
        let built = build(c, &mut c.st.lock().unwrap(), g, layers, cfg);
        match built {
            Ok(d) => *guard = Some((uid, NOBODY, d)),
            Err(e) => {
                tracing::warn!("glm_loop on CUDA declined: {e}; the processor goes on");
                DECLINED.lock().unwrap().push(uid);
                return None;
            }
        }
    }
    let (_, holder, d) = guard.as_mut()?;
    // a call that fails leaves the caches to nobody
    *holder = NOBODY;
    if fresh {
        d.hid_at = None;
    }
    match f(c, d) {
        Ok(v) => {
            *holder = seq;
            Some(v)
        }
        Err(e) => {
            tracing::error!("glm_loop on CUDA: {e}");
            let _ = c.sync();
            None
        }
    }
}

/// `ids` at `pos0` of sequence `seq`; the logits of the last `want` rows (at most [`STEP`]). False: the host runs them.
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu_cuda) fn forward(g: &Globals, layers: &[Layer], cfg: &Cfg, seq: u64, ids: &[u32], pos0: usize, want: usize, logits: &mut Vec<f32>, pics: Option<&Media>) -> bool {
    if ids.is_empty() || want > STEP {
        return false;
    }
    let end = pos0 + ids.len();
    if end > context() {
        tracing::warn!("glm_loop on CUDA: position {end} of {} (CMF_GLM_CTX)", context());
        return false;
    }
    with(g, layers, cfg, seq, pos0 == 0, |c, d| {
        let timed = timed(ids.len());
        if timed {
            super::super::kt_start();
        }
        let ran = forward_(c, d, g, layers, cfg, ids, pos0, want, logits, pics);
        if timed {
            super::super::kt_stop_as(&format!("glm_loop cuda, {} rows at {pos0}", ids.len()));
        }
        ran
    })
    .is_some()
}

/// `CMF_GLM_PROF=N`: the time of every kernel of each prompt and of each Nth call of a few rows. It slows the call down.
fn timed(n: usize) -> bool {
    static EACH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let each = *EACH.get_or_init(|| env("CMF_GLM_PROF").unwrap_or(0));
    each > 0 && (n > STEP || CALLS.fetch_add(1, Ordering::Relaxed) % each == each - 1)
}

/// What the draft layer expects after `token`, which stands at `pos` and has not been read: up to `k` tokens with their
/// chances, as long as `go_on` says so after each.
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu_cuda) fn draft(g: &Globals, layers: &[Layer], cfg: &Cfg, seq: u64, token: u32, pos: usize, k: usize, pics: Option<&Media>, mut go_on: impl FnMut(&[(u32, f32)]) -> bool) -> Vec<(u32, f32)> {
    let mut out = Vec::new();
    if pos == 0 || pos + k >= context() {
        return out;
    }
    let moe = g.mtp.as_ref().and_then(|m| if let Ffn::Moe(m) = &m.layer.ffn { Some(m) } else { None });
    let ran = with(g, layers, cfg, seq, false, |c, d| {
        if d.mtp.is_none() || !hidden_before(c, d, cfg.dim, pos)? {
            return Ok(());
        }
        let mut now = token;
        for j in 0..k.min(STEP - 1) {
            let last = unsafe { draft_step(c, d, g, cfg, now, pos, j, pics, moe)? };
            out.push(last);
            now = last.0;
            if !go_on(&out) {
                break;
            }
        }
        if let Some(m) = &mut d.mtp {
            m.read = out.first().map(|_| (pos, token));
        }
        Ok(())
    });
    if ran.is_none() {
        out.clear();
    }
    out
}

/// One token of the draft layer: from `token` at `pos + j` and the hidden row before it (the stack's, then its own).
#[allow(clippy::too_many_arguments)]
unsafe fn draft_step(c: &Ctx, d: &mut Dev, g: &Globals, cfg: &Cfg, token: u32, pos: usize, j: usize, pics: Option<&Media>, moe: Option<&Moe>) -> Res<(u32, f32)> {
    let dim = cfg.dim;
    d.seq = d.seq.wrapping_add(1).max(1);
    let vi = cfg.visits.len();
    let all = d.places.all();
    {
        let (m, hid, emb) = (d.mtp.as_ref().ok_or("no draft layer")?, d.hid.as_ref().ok_or("no draft layer")?, d.emb.as_ref().ok_or("no draft layer")?);
        let (hb, cb) = (dim * 4, cfg.rope * 4);
        let buf = d.up.host_mut(0, hb + cb + 4).ok_or("no room for a token")?;
        // SAFETY: plain numbers in a block of the driver's, which begins on a page; the step before is through.
        let v = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<f32>(), dim + cfg.rope) };
        g.embed.row_f32(token as usize, &mut v[..dim]);
        crate::glm_loop::turns(cfg, crate::glm_loop::place_of(pics, pos + j), &mut v[dim..]);
        // its keys lie at the position of the hidden row
        let row = pos + j - 1;
        buf[hb + cb..hb + cb + 4].copy_from_slice(&(row as i32).to_le_bytes());
        let own = d.banks.last().ok_or("no bank")?.ptr;
        let at = Pass { h: m.h.ptr, cr: m.cr.ptr, cs: m.cs.ptr, pos0: row, n: 1 };
        let (eps, nul) = (cfg.eps as f32, 0u64);
        let p = [d.p[0].ptr, d.p[1].ptr];
        let host = moe.filter(|_| !all);
        unsafe {
            put_async(emb.ptr, &buf[..hb], c.stream)?;
            put_async(m.cs.ptr, &buf[hb..hb + cb], c.stream)?;
            put_async(m.cr.ptr, &buf[hb + cb..hb + cb + 4], c.stream)?;
            // the first draft's hidden row is the stack's, the others' the layer's own, left in x
            let h = if j == 0 { hid.ptr } else { d.x.ptr };
            c.launch(d.fx.pair, (2, 1), RT, 0, kargs!(emb.ptr, h, m.enorm.ptr, m.hnorm.ptr, eps, m.pair[0].ptr, m.pair[1].ptr, nul))?;
            m.set_eh.run(c, &d.hfx, &Planes { p0: m.pair[0].ptr, p1: m.pair[1].ptr, p2: m.pair[1].ptr, stride: 2 * dim }, 2 * dim, 1)?;
            norm(c, d, cfg, m.h.ptr, 0, Some(&m.layer.in_norm), d.x.ptr, p, 0, 0, 1)?;
            attend(c, d, cfg, &m.layer, &at, &Reads { own, first: None, picks: m.picks.ptr, choose: true })?;
            norm(c, d, cfg, m.h.ptr, d.ya.ptr, Some(&m.layer.post_norm), d.x.ptr, p, 0, if host.is_some() { d.hx.dev } else { 0 }, 1)?;
            ffn(c, d, cfg, &m.layer, &at, vi, Some(&m.norm), host)?;
            d.head_set.run(c, &d.hfx, &d.px(dim), dim, 1)?;
            let vocab = d.vocab as i32;
            c.launch(d.fx.pick, (1, 1), 1024, 0, kargs!(d.logits.ptr, vocab, d.picked.ptr))?;
            get_async(d.out.host_mut(0, 8).ok_or("no room for a draft")?, d.picked.ptr, c.stream)?;
        }
    }
    c.sync()?;
    let b = d.out.host_read(0, 8).ok_or("no room for a draft")?;
    let got = (u32::from_le_bytes([b[0], b[1], b[2], b[3]]), f32::from_le_bytes([b[4], b[5], b[6], b[7]]));
    settle(c, d, cfg, vi..vi + 1, 1, 0, &g.model)?;
    Ok(got)
}

/// Whether the card has sequence `seq`'s caches.
pub(in crate::gpu_cuda) fn holds(seq: u64) -> bool {
    DEVICES.lock().unwrap().as_ref().is_some_and(|(_, s, _)| *s == seq)
}

/// Uses of experts, uses the host computed, experts brought since the start; places and experts.
pub(in crate::gpu_cuda) fn stats() -> Option<([u64; 3], usize, usize)> {
    DEVICES.lock().unwrap().as_ref().map(|(_, _, d)| (d.places.seen, d.places.slots(), d.places.ids.len() - d.places.none))
}
