//! The skill bake's resident Phase-A step for the Qwen4 MoE family (`qwen4_bake.rs`): the frozen stack of
//! `qwen4_exp` over a whole record, teacher-forced, with one gain σ(m) per expert neuron, and the gains'
//! gradient. The GDN branch is the Qwen3.5 step's own (`bake.rs`: the delta rule and its BPTT, the output gate a
//! sigmoid here); this module adds the hyper-connection of the residual streams, the routed experts
//! (`bake_q4.cu`) and the sparse full attention (QSA) with its index.
//!
//! The routed experts stay on the card in their stored codes (q8_2f / q8_row / q4tp / q2tp; any other storage as
//! bf16 or f32 values): a layer's planes are decoded right before its products, into one pair of planes the
//! layers share, with the values `QTensor::row_f32` gives, bit for bit. A 35B q8_2f model's experts take 32 GB
//! there instead of 65 GB of bf16 planes. A layer's routing (the router's softmax, the top-k) is done on the host
//! from the layer's logits; the token-expert pairs are then sorted by expert, so an expert's rows are contiguous
//! and each expert is one product per matrix.
//!
//! Long records. The full attention runs in tiles of queries against the keys before them (no `t × t` plane):
//! per key head, `S = K·Qᵀ` for a run of queries, the runtime's masked softmax (`q4_qsa_softmax`: the key blocks
//! the index keeps, chosen by the runtime's own kernels, plus the tail of the last incomplete block), then `P·V`;
//! the backward recomputes each tile's `P`. The experts run in bands of tokens (`CMF_BAKE_Q4_BAND`, 8192), so
//! their gathered rows do not grow with the record. When the per-layer saves of a record do not fit
//! (`CMF_BAKE_Q4_SAVES_GB`, 12), only each layer's input is kept, in pinned host memory, copied beside the
//! layers on a stream of its own; the backward takes it back a layer ahead and recomputes the layer's forward
//! (connections, branch, experts) before its backward.

use super::*;

const BQ_SRC: &str = include_str!("bake_q4.cu");

#[derive(Clone, Copy)]
struct QF {
    hc_norm: cs::CUfunction,
    hc_norm_bwd: cs::CUfunction,
    silu_scale: cs::CUfunction,
    silu_scale_bwd: cs::CUfunction,
    hc_fold: cs::CUfunction,
    hc_fold_bwd: cs::CUfunction,
    inj_act: cs::CUfunction,
    inject: cs::CUfunction,
    inject_bwd_y: cs::CUfunction,
    inject_bwd_z: cs::CUfunction,
    gather_pad: cs::CUfunction,
    moe_act: cs::CUfunction,
    moe_combine: cs::CUfunction,
    moe_act_bwd: cs::CUfunction,
    moe_dgain: cs::CUfunction,
    ple_gate: cs::CUfunction,
    ple_gated: cs::CUfunction,
    ple_conv_add: cs::CUfunction,
    plane_decode: cs::CUfunction,
    qperm: cs::CUfunction,
    soft_bwd_cols: cs::CUfunction,
    scale_cols: cs::CUfunction,
    col_dot: cs::CUfunction,
    ple_conv_da: cs::CUfunction,
    ple_conv_dx: cs::CUfunction,
    ple_dval: cs::CUfunction,
    ple_gate_bwd: cs::CUfunction,
}

/// One plane of a layer's experts in its stored codes: the bytes of every tensor (codes, then their f32
/// scales) and the table `bq_plane_decode` reads, four words a tensor.
struct Coded {
    arena: Buf,
    desc: Buf,
    tensors: usize,
}

#[derive(Default)]
struct QState {
    f: Option<Result<QF, String>>,
    /// Per layer: the experts' `[gate; up]` plane (tensors gate₀, up₀, gate₁, …, `inter × hsz` each) and down
    /// plane (down₀, down₁, …, `hsz × inter` each), the shared expert last, in their codes.
    coded: Vec<[Coded; 2]>,
    /// The decoded planes of one layer: `[gate; up]` `[e1][2·inter][hsz]` and down `[e1][hsz][inter]`.
    plane: Option<(Buf, Buf)>,
    /// The layer `plane` holds.
    plane_of: Option<usize>,
    /// (e1, inter, hsz, bf16 planes).
    geom: (usize, usize, usize, bool),
    /// Per layer, for a step with a gradient whose saves fit: the layer's input, the experts' gate/up rows, the
    /// attention branch's output, the experts' output.
    saves: Vec<[Buf; 4]>,
    /// A long record's layer inputs on the host.
    ck: Option<Ck>,
}

// SAFETY: used under the context's state lock.
unsafe impl Send for QState {}

static QSTATE: Mutex<Option<QState>> = Mutex::new(None);

fn qfuncs(c: &Ctx, q: &mut QState) -> Res<QF> {
    q.f.get_or_insert_with(|| {
        let m = compile(BQ_SRC, Vec::new(), c.arch)?;
        Ok(QF {
            hc_norm: func(m, "bq_hc_norm")?,
            hc_norm_bwd: func(m, "bq_hc_norm_bwd")?,
            silu_scale: func(m, "bq_silu_scale")?,
            silu_scale_bwd: func(m, "bq_silu_scale_bwd")?,
            hc_fold: func(m, "bq_hc_fold")?,
            hc_fold_bwd: func(m, "bq_hc_fold_bwd")?,
            inj_act: func(m, "bq_inj_act")?,
            inject: func(m, "bq_inject")?,
            inject_bwd_y: func(m, "bq_inject_bwd_y")?,
            inject_bwd_z: func(m, "bq_inject_bwd_z")?,
            gather_pad: func(m, "bq_gather_pad")?,
            moe_act: func(m, "bq_moe_act")?,
            moe_combine: func(m, "bq_moe_combine")?,
            moe_act_bwd: func(m, "bq_moe_act_bwd")?,
            moe_dgain: func(m, "bq_moe_dgain")?,
            ple_gate: func(m, "bq_ple_gate")?,
            ple_gated: func(m, "bq_ple_gated")?,
            ple_conv_add: func(m, "bq_ple_conv_add")?,
            plane_decode: func(m, "bq_plane_decode")?,
            qperm: func(m, "bq_qperm")?,
            soft_bwd_cols: func(m, "bq_soft_bwd_cols")?,
            scale_cols: func(m, "bq_scale_cols")?,
            col_dot: func(m, "bq_col_dot")?,
            ple_conv_da: func(m, "bq_ple_conv_da")?,
            ple_conv_dx: func(m, "bq_ple_conv_dx")?,
            ple_dval: func(m, "bq_ple_dval")?,
            ple_gate_bwd: func(m, "bq_ple_gate_bwd")?,
        })
    })
    .clone()
}

/// The start of a model's experts on the card: `layers` layers of `e1` experts each (the shared one last), each
/// `[gate; up]` `[2·inter × hsz]` and down `[hsz × inter]`; then `q4_plane_layer` once a layer. The planes a layer
/// decodes into are bf16 under `CMF_BAKE_RES_BF16=1`, f32 otherwise. Returns whether they are bf16.
pub fn q4_planes_begin(layers: usize, e1: usize, inter: usize, hsz: usize) -> Result<bool, String> {
    let c = ctx().ok_or("no CUDA device")?;
    let _g = c.st.lock().unwrap();
    c.current()?;
    let half = res_mode() == Gemm::Bf16;
    let mut qg = QSTATE.lock().unwrap();
    let q = qg.get_or_insert_with(QState::default);
    q.coded.clear();
    q.coded.reserve(layers);
    q.saves.clear();
    q.plane = None;
    q.plane_of = None;
    q.ck = None;
    q.geom = (e1, inter, hsz, half);
    Ok(half)
}

/// An expert matrix for `q4_plane_layer`: its codes as the file stores them, or its values (row-major f32).
pub enum Q4Mat<'a> {
    Form(crate::qtensor::DevForm<'a>),
    Values(Vec<f32>),
}

/// The bytes of one plane's tensors and their table (`bq_plane_decode`).
fn code_plane(mats: &[Q4Mat], rows: usize, cols: usize, half: bool) -> Result<(Vec<u8>, Vec<u64>), String> {
    let mut arena: Vec<u8> = Vec::new();
    let mut desc: Vec<u64> = Vec::with_capacity(mats.len() * 4);
    let put = |arena: &mut Vec<u8>, bytes: &[u8]| -> u64 {
        let at = arena.len().next_multiple_of(16);
        arena.resize(at, 0);
        arena.extend_from_slice(bytes);
        at as u64
    };
    let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let gpr = cols / 32;
    for m in mats {
        let (kind, center, codes, sc, col) = match m {
            Q4Mat::Form(crate::qtensor::DevForm::Q8 { codes, row, col }) => {
                if codes.len() != rows * cols || row.len() != rows || col.len() != cols {
                    return Err("expert planes: a q8 matrix of another shape".into());
                }
                (1u64, 0f32, put(&mut arena, codes), put(&mut arena, &floats(row)), put(&mut arena, &floats(col)))
            }
            Q4Mat::Form(crate::qtensor::DevForm::Q4 { nib, scales }) => {
                if cols % 32 != 0 || nib.len() != rows * gpr * 16 || scales.len() != rows * gpr {
                    return Err("expert planes: a q4tp matrix of another shape".into());
                }
                (2, 0.0, put(&mut arena, nib), put(&mut arena, &floats(scales)), 0)
            }
            Q4Mat::Form(crate::qtensor::DevForm::Q2 { chunks, scales, center }) => {
                if cols % 32 != 0 || chunks.len() != rows * gpr * 8 || scales.len() != rows * gpr {
                    return Err("expert planes: a q2tp matrix of another shape".into());
                }
                (3, *center, put(&mut arena, chunks), put(&mut arena, &floats(scales)), 0)
            }
            Q4Mat::Values(v) => {
                if v.len() != rows * cols {
                    return Err("expert planes: a matrix of another shape".into());
                }
                let bytes: Vec<u8> = if half { v.iter().flat_map(|&x| bf16_bits(x).to_le_bytes()).collect() } else { floats(v) };
                (0, 0.0, put(&mut arena, &bytes), 0, 0)
            }
        };
        desc.extend_from_slice(&[kind | ((center.to_bits() as u64) << 32), codes, sc, col]);
    }
    arena.resize(arena.len().next_multiple_of(16) + 16, 0);
    Ok((arena, desc))
}

/// Layer `li`'s experts onto the card in their codes: `gu` = gate₀, up₀, gate₁, up₁, … (`inter × hsz` each),
/// `down` = down₀, down₁, … (`hsz × inter` each), the shared expert last. Layers come in order.
pub fn q4_plane_layer(li: usize, gu: &[Q4Mat], down: &[Q4Mat]) -> Result<(), String> {
    let c = ctx().ok_or("no CUDA device")?;
    let _g = c.st.lock().unwrap();
    c.current()?;
    let mut qg = QSTATE.lock().unwrap();
    let q = qg.as_mut().ok_or("expert planes: not started")?;
    let (e1, inter, hsz, half) = q.geom;
    if li != q.coded.len() || gu.len() != 2 * e1 || down.len() != e1 {
        return Err(format!("expert planes: layer {li} out of order or of another expert count"));
    }
    let mut pair: Vec<Coded> = Vec::with_capacity(2);
    for (mats, rows, cols) in [(gu, inter, hsz), (down, hsz, inter)] {
        let (arena, desc) = code_plane(mats, rows, cols, half).map_err(|e| format!("layer {li}: {e}"))?;
        let ab = Buf::new(arena.len()).map_err(|e| format!("layer {li} expert codes: {e}"))?;
        let db = Buf::new(desc.len() * 8)?;
        unsafe {
            htod(ab.ptr, &arena)?;
            htod(db.ptr, &desc)?;
        }
        pair.push(Coded { arena: ab, desc: db, tensors: mats.len() });
    }
    let dn = pair.pop().expect("two planes");
    let g = pair.pop().expect("two planes");
    q.coded.push([g, dn]);
    Ok(())
}

/// The card's bytes of the experts' codes, all layers.
pub fn q4_planes_bytes() -> usize {
    QSTATE.lock().unwrap().as_ref().map_or(0, |q| q.coded.iter().flat_map(|p| p.iter().map(|c| c.arena.bytes + c.desc.bytes)).sum())
}

/// Layer `li`'s planes decoded (once a layer in a row of uses): `(gate/up, down)` device addresses.
unsafe fn layer_planes(c: &Ctx, q: &mut QState, qf: &QF, li: usize) -> Res<(u64, u64)> {
    let (e1, inter, hsz, half) = q.geom;
    let es = if half { 2 } else { 4 };
    if q.plane.is_none() {
        q.plane = Some((Buf::new(e1 * 2 * inter * hsz * es + 64)?, Buf::new(e1 * hsz * inter * es + 64)?));
    }
    let (pg, pd) = q.plane.as_ref().map(|(g, d)| (g.ptr, d.ptr)).expect("made above");
    if q.plane_of != Some(li) {
        let cd = q.coded.get(li).ok_or("expert planes: a layer without codes")?;
        let h = half as i32;
        for (k, (out, rpt, cols)) in [(pg, inter, hsz), (pd, hsz, inter)].into_iter().enumerate() {
            let p = &cd[k];
            let (rpt_i, cols_i) = (rpt as i32, cols as i32);
            unsafe { c.launch(qf.plane_decode, ((p.tensors * rpt) as u32, 1), 256, 0, kargs!(p.arena.ptr, p.desc.ptr, out, rpt_i, cols_i, h))? };
        }
        q.plane_of = Some(li);
    }
    Ok((pg, pd))
}

/// The plane `bq_plane_decode` makes of `mats` (`rows × cols` each, as for `q4_plane_layer`), widened to f32: a
/// test's view of the card's decode.
#[cfg(test)]
pub fn q4_plane_probe(mats: &[Q4Mat], rows: usize, cols: usize, half: bool) -> Result<Vec<f32>, String> {
    let c = ctx().ok_or("no CUDA device")?;
    let _g = c.st.lock().unwrap();
    c.current()?;
    let mut qg = QSTATE.lock().unwrap();
    let q = qg.get_or_insert_with(QState::default);
    let qf = qfuncs(c, q)?;
    let (arena, desc) = code_plane(mats, rows, cols, half)?;
    let n = mats.len() * rows * cols;
    let ab = Buf::new(arena.len())?;
    let db = Buf::new(desc.len() * 8)?;
    let out = Buf::new(n * 4 + 64)?;
    let (rpt, cols_i, h) = (rows as i32, cols as i32, half as i32);
    unsafe {
        htod(ab.ptr, &arena)?;
        htod(db.ptr, &desc)?;
        c.launch(qf.plane_decode, ((mats.len() * rows) as u32, 1), 256, 0, kargs!(ab.ptr, db.ptr, out.ptr, rpt, cols_i, h))?;
    }
    if !half {
        return dtoh(c, out.ptr, n);
    }
    let words = dtoh(c, out.ptr, n.div_ceil(2))?;
    Ok(words.iter().flat_map(|w| {
        let b = w.to_bits();
        [f32::from_bits(b << 16), f32::from_bits(b & 0xFFFF_0000)]
    }).take(n).collect())
}

/// The planes and the step's saves off the card.
pub fn q4_planes_free() {
    if let Some(c) = ctx() {
        let _g = c.st.lock().unwrap();
        if c.current().is_ok() {
            *QSTATE.lock().unwrap() = None;
        }
    }
}

/// A hyper-connection's frozen weights (row-major f32).
pub struct Q4Hc<'a> {
    /// `hc_norm.weight` `[hc·hsz]`, zero-centred (the scale is 1 + w).
    pub norm: &'a [f32],
    /// `input_mix_weight_down` `[rank × hc·hsz]`.
    pub down: &'a [f32],
    /// `input_mix_weight_up` `[hc·hsz × rank]`.
    pub up: &'a [f32],
    /// `block_inject_weight` `[hc × hc·hsz]`; None: the head's mixer.
    pub inject: Option<&'a [f32]>,
}

/// The index of a sparse full attention (QSA): a query keeps its `budget / cr` best blocks of `cr` keys (by the
/// index heads' ReLU dot products against the blocks' mean keys) and the tail past the last complete block.
pub struct Q4Ix<'a> {
    /// `index_qk_proj` `[(heads + 1)·dim × hsz]`: the query heads' rows, then the key head's.
    pub wqk: &'a [f32],
    /// The zero-centred head norms `[dim]`.
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub heads: usize,
    pub dim: usize,
    pub budget: usize,
    pub cr: usize,
    /// Rotary width and frequencies `[rot / 2]`.
    pub rot: usize,
    pub inv_freq: &'a [f32],
    pub eps: f64,
}

pub struct Q4Layer<'a> {
    /// The index of a full-attention layer (None for GDN layers).
    pub ix: Option<Q4Ix<'a>>,
    pub attn_hc: Q4Hc<'a>,
    pub mlp_hc: Q4Hc<'a>,
    pub attn: BkAttn<'a>,
    /// The router's rows `[experts × hsz]`, then the shared expert's gate row.
    pub router: &'a [f32],
    /// σ(m) per expert neuron `[(experts + 1) × inter]`, the shared expert last.
    pub gain: &'a [f32],
}

/// The n-gram features a layer adds to its input before anything else (the PLE addend).
pub struct Q4Ple<'a> {
    /// The record's n-gram embeddings `[t × pdim]`.
    pub emb: &'a [f32],
    /// `key_proj` `[hc·hsz × pdim]`, `value_proj` `[hsz × pdim]`.
    pub key: &'a [f32],
    pub value: &'a [f32],
    /// The three grouped norms' weights `[hc·hsz]`, zero-centred.
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    /// The depthwise conv's taps `[hc·hsz × kernel]`, the last tap at lag 0.
    pub conv: &'a [f32],
    pub kernel: usize,
    pub dilation: usize,
    /// Gains on the table's channels `[pdim]` (the embedding becomes `emb ⊙ gain`); with a gradient, the step
    /// returns theirs in `Q4Out::dple`.
    pub gain: Option<&'a [f32]>,
}

/// One record through the frozen stack: the scored rows' loss and, with `grad`, the gains' gradient.
pub struct Q4Step<'a> {
    pub layers: Vec<Q4Layer<'a>>,
    pub head_hc: Q4Hc<'a>,
    /// The record's embedding rows `[t × hsz]`.
    pub embed: &'a [f32],
    pub t: usize,
    pub hsz: usize,
    pub hc: usize,
    pub eps: f32,
    pub experts: usize,
    pub inter: usize,
    pub top_k: usize,
    /// The top-k weights are renormalized to sum to one.
    pub norm_topk: bool,
    /// The GDN output gate is a sigmoid (`GdnCfg::output_gate_sigmoid`), not a SiLU.
    pub gdn_sigmoid: bool,
    /// The LM head `[vocab × hsz]`.
    pub lm: &'a [f32],
    /// Scored rows (the token at row r, predicted from row r − 1) and their token ids.
    pub targets: &'a [usize],
    pub target_ids: &'a [u32],
    /// The loss is `scale`·Σ nll.
    pub scale: f32,
    pub grad: bool,
    /// (layer, its addend): the layer with the n-gram features. The gradient does not pass through the
    /// addend's own dependence on the state (its gate reads the layer's input): the state's direct path
    /// carries it.
    pub ple: Option<(usize, Q4Ple<'a>)>,
}

pub struct Q4Out {
    pub nll: Vec<f32>,
    pub argmax: Vec<u32>,
    /// With `grad`: d loss / d gain per layer, laid out as `Q4Layer::gain`.
    pub dgain: Vec<Vec<f32>>,
    /// With `grad` and the table's gains: d loss / d gain per channel (`Q4Ple::gain`); empty otherwise.
    pub dple: Vec<f32>,
}

/// A layer's routing on the host: the pairs (token, expert) sorted by expert, the shared expert's rows last.
struct Route {
    /// Row → token.
    rtok: Vec<i32>,
    /// Row → expert (`experts` = the shared one).
    rexp: Vec<i32>,
    /// Row → routing weight.
    rw: Vec<f32>,
    /// Token → its rows `[t][top_k + 1]`.
    rows_of: Vec<i32>,
    /// Expert → its first row, `[experts + 2]`.
    eoff: Vec<i32>,
    /// The layer's logits `[t][experts + 1]` (the router's backward reads them).
    logits: Vec<f32>,
}

fn softmax_row(row: &[f32], p: &mut [f64]) {
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut z = 0f64;
    for (o, &v) in p.iter_mut().zip(row) {
        *o = (v as f64 - m).exp();
        z += *o;
    }
    for o in p.iter_mut() {
        *o /= z;
    }
}

fn route(logits: Vec<f32>, n: usize, e: usize, top_k: usize, norm: bool) -> Route {
    let (e1, k1) = (e + 1, top_k + 1);
    let mut sel = vec![0u32; n * top_k];
    let mut wsel = vec![0f32; n * top_k];
    let mut count = vec![0i32; e1];
    let mut p = vec![0f64; e];
    let mut order: Vec<u32> = Vec::with_capacity(e);
    for t in 0..n {
        softmax_row(&logits[t * e1..t * e1 + e], &mut p);
        order.clear();
        order.extend(0..e as u32);
        // the k largest, ties to the lower index
        order.select_nth_unstable_by(top_k - 1, |&a, &b| p[b as usize].total_cmp(&p[a as usize]).then(a.cmp(&b)));
        let top = &mut order[..top_k];
        top.sort_unstable_by(|&a, &b| p[b as usize].total_cmp(&p[a as usize]).then(a.cmp(&b)));
        let z: f64 = if norm { top.iter().map(|&i| p[i as usize]).sum() } else { 1.0 };
        for (k, &i) in top.iter().enumerate() {
            sel[t * top_k + k] = i;
            wsel[t * top_k + k] = (p[i as usize] / z) as f32;
            count[i as usize] += 1;
        }
    }
    count[e] = n as i32;
    let mut eoff = vec![0i32; e1 + 1];
    for i in 0..e1 {
        eoff[i + 1] = eoff[i] + count[i];
    }
    let rows = n * k1;
    let (mut rtok, mut rexp, mut rw, mut rows_of) = (vec![0i32; rows], vec![0i32; rows], vec![0f32; rows], vec![-1i32; rows]);
    let mut cur: Vec<i32> = eoff[..e1].to_vec();
    for t in 0..n {
        for k in 0..top_k {
            let ex = sel[t * top_k + k] as usize;
            let r = cur[ex] as usize;
            cur[ex] += 1;
            rtok[r] = t as i32;
            rexp[r] = ex as i32;
            rw[r] = wsel[t * top_k + k];
            rows_of[t * k1 + k] = r as i32;
        }
        let r = cur[e] as usize;
        cur[e] += 1;
        rtok[r] = t as i32;
        rexp[r] = e as i32;
        let z = logits[t * e1 + e];
        rw[r] = 1.0 / (1.0 + (-z).exp());
        rows_of[t * k1 + top_k] = r as i32;
    }
    Route { rtok, rexp, rw, rows_of, eoff, logits }
}

/// The router's backward: `dp` per row (the gradient of the row's routing weight) → the logits' gradient
/// `[t][experts + 1]`.
fn route_bwd(r: &Route, dp: &[f32], n: usize, e: usize, top_k: usize, norm: bool) -> Vec<f32> {
    let (e1, k1) = (e + 1, top_k + 1);
    let mut dl = vec![0f32; n * e1];
    let mut p = vec![0f64; e];
    for t in 0..n {
        let rows = &r.rows_of[t * k1..(t + 1) * k1];
        let out = &mut dl[t * e1..(t + 1) * e1];
        if norm {
            // the weights are a softmax over the chosen logits alone
            let s: f64 = rows[..top_k].iter().map(|&q| r.rw[q as usize] as f64 * dp[q as usize] as f64).sum();
            for &q in &rows[..top_k] {
                let q = q as usize;
                out[r.rexp[q] as usize] = (r.rw[q] as f64 * (dp[q] as f64 - s)) as f32;
            }
        } else {
            softmax_row(&r.logits[t * e1..t * e1 + e], &mut p);
            let s: f64 = rows[..top_k].iter().map(|&q| r.rw[q as usize] as f64 * dp[q as usize] as f64).sum();
            for (j, o) in out[..e].iter_mut().enumerate() {
                *o = (-p[j] * s) as f32;
            }
            for &q in &rows[..top_k] {
                let q = q as usize;
                out[r.rexp[q] as usize] += r.rw[q] * dp[q];
            }
        }
        let q = rows[top_k] as usize;
        let sg = r.rw[q];
        out[e] = dp[q] * sg * (1.0 - sg);
    }
    dl
}

/// A hyper-connection's forward buffers.
#[derive(Clone, Copy)]
struct HcB {
    hn: u64,
    inv: u64,
    low: u64,
    u: u64,
    mix: u64,
    x: u64,
    inj: u64,
}

#[derive(Clone, Copy)]
struct Dims {
    n: usize,
    hsz: usize,
    hc: usize,
    eps: f32,
}

fn g1(cnt: usize) -> (u32, u32) {
    ((cnt as u64).div_ceil(256) as u32, 1)
}

fn hc_bufs(s: &mut BkState, names: [&'static str; 7], d: &Dims, rank: usize) -> Res<HcB> {
    let hw = d.hc * d.hsz;
    Ok(HcB {
        hn: s.scr(names[0], d.n * hw * 4)?,
        inv: s.scr(names[1], d.n * d.hc * 4)?,
        low: s.scr(names[2], d.n * rank * 4)?,
        u: s.scr(names[3], d.n * rank * 4)?,
        mix: s.scr(names[4], d.n * hw * 4)?,
        x: s.scr(names[5], d.n * d.hsz * 4)?,
        inj: s.scr(names[6], d.n * d.hc * 4)?,
    })
}

const HC1: [&str; 7] = ["x4_1hn", "x4_1inv", "x4_1low", "x4_1u", "x4_1mix", "x4_1x", "x4_1inj"];
const HC2: [&str; 7] = ["x4_2hn", "x4_2inv", "x4_2low", "x4_2u", "x4_2mix", "x4_2x", "x4_2inj"];

/// The connection's forward from the hyper state `h` `[n][hc][hsz]`: the block's input `b.x` and, with an
/// injection projection, the injection weights `b.inj`.
unsafe fn hc_fwd(c: &Ctx, s: &mut BkState, qf: &QF, w: &Q4Hc, h: u64, b: &HcB, d: &Dims, amode: Gemm) -> Res<()> {
    let (n, hsz, hc) = (d.n, d.hsz, d.hc);
    let hw = hc * hsz;
    let rank = w.down.len() / hw;
    if w.norm.len() != hw || w.down.len() != rank * hw || w.up.len() != hw * rank || w.inject.is_some_and(|i| i.len() != hc * hw) {
        return Err("hyper-connection geometry".into());
    }
    let (wn, wd, wu) = (s.weight(w.norm)?, s.weight(w.down)?, s.weight(w.up)?);
    let (hsz_i, hc_i, eps, k) = (hsz as i32, hc as i32, d.eps, 1.0f32 / hc as f32);
    let (n_l, low_n) = (n as i64, (n * rank) as i64);
    unsafe {
        c.launch(qf.hc_norm, ((n * hc) as u32, 1), 256, 0, kargs!(h, wn, b.hn, b.inv, hsz_i, hc_i, eps))?;
        c.gemm(true, false, rank, n, hw, 1.0, wd, hw, b.hn, hw, 0.0, b.low, rank, amode)?;
        c.launch(qf.silu_scale, g1(n * rank), 256, 0, kargs!(b.low, b.u, k, low_n))?;
        c.gemm(true, false, hw, n, rank, 1.0, wu, rank, b.u, rank, 0.0, b.mix, hw, amode)?;
        c.launch(qf.hc_fold, g1(n * hsz), 256, 0, kargs!(b.mix, b.hn, b.x, n_l, hsz_i, hc_i))?;
        if let Some(iw) = w.inject {
            let wi = s.weight(iw)?;
            let cnt = (n * hc) as i64;
            c.gemm(true, false, hc, n, hw, 1.0, wi, hw, b.hn, hw, 0.0, b.inj, hc, Gemm::F32)?;
            c.launch(qf.inj_act, g1(n * hc), 256, 0, kargs!(b.inj, k, cnt))?;
        }
    }
    Ok(())
}

/// The connection's backward: `dx` at the block's input, `dz` at the injection projection's output (with
/// one), into `dh` (added) at the connection's input `h`; `b` is its forward.
#[allow(clippy::too_many_arguments)]
unsafe fn hc_bwd(c: &Ctx, s: &mut BkState, qf: &QF, w: &Q4Hc, h: u64, b: &HcB, dx: u64, dz: Option<u64>, dh: u64, d: &Dims, amode: Gemm) -> Res<()> {
    let (n, hsz, hc) = (d.n, d.hsz, d.hc);
    let hw = hc * hsz;
    let rank = w.down.len() / hw;
    let (wn, wd, wu) = (s.weight(w.norm)?, s.weight(w.down)?, s.weight(w.up)?);
    let (dmix, dhn, dlow) = (s.scr("x4_dmix", n * hw * 4)?, s.scr("x4_dhn", n * hw * 4)?, s.scr("x4_dlow", n * rank * 4)?);
    let (hsz_i, hc_i, k) = (hsz as i32, hc as i32, 1.0f32 / hc as f32);
    let (n_l, low_n) = (n as i64, (n * rank) as i64);
    unsafe {
        c.launch(qf.hc_fold_bwd, g1(n * hw), 256, 0, kargs!(b.mix, b.hn, dx, dmix, dhn, n_l, hsz_i, hc_i))?;
        c.gemm(false, false, rank, n, hw, 1.0, wu, rank, dmix, hw, 0.0, dlow, rank, amode)?;
        c.launch(qf.silu_scale_bwd, g1(n * rank), 256, 0, kargs!(b.low, dlow, k, low_n))?;
        c.gemm(false, false, hw, n, rank, 1.0, wd, hw, dlow, rank, 1.0, dhn, hw, amode)?;
        if let (Some(iw), Some(dz)) = (w.inject, dz) {
            let wi = s.weight(iw)?;
            c.gemm(false, false, hw, n, hc, 1.0, wi, hw, dz, hc, 1.0, dhn, hw, Gemm::F32)?;
        }
        c.launch(qf.hc_norm_bwd, ((n * hc) as u32, 1), 256, 0, kargs!(h, wn, b.inv, dhn, dh, hsz_i, hc_i))?;
    }
    Ok(())
}

/// A GDN layer's forward on the card: `x` `[n × hsz]` → `y` (the projections, conv + recurrence, out_proj).
unsafe fn gdn_fwd_dev(c: &'static Ctx, s: &mut BkState, f: &BkFuncs, g: &BakeGdn, w: &BakeGdnW, x: u64, y: u64, b: usize, t: usize, hsz: usize) -> Res<()> {
    let (n, cdim, vd, nv) = (b * t, g.c_dim(), g.nv * g.dv, g.nv);
    let mode = res_mode();
    let (wq, wz, wa, wb, wo) = (s.wm(w.wqkv, mode)?, s.wm(w.wz, mode)?, s.weight(w.wa)?, s.weight(w.wb)?, s.wm(w.wout, mode)?);
    let (qkv, z, a, bb) = (s.scr("qkv", n * cdim * 4)?, s.scr("z", n * vd * 4)?, s.scr("a", n * nv * 4)?, s.scr("b", n * nv * 4)?);
    let (taps, alog, dtb, nw) = (s.up(c, "taps", g.conv)?, s.up(c, "alog", g.a_log)?, s.up(c, "dtb", g.dt_bias)?, s.up(c, "nw", g.norm)?);
    let (pre, cq, of) = (s.scr("pre", n * cdim * 4)?, s.scr("cq", n * cdim * 4)?, s.scr("of", n * vd * 4)?);
    let (n_i, t_i, cd_i, kk_i, nv_i, nk_i, seq0) = (n as i32, t as i32, cdim as i32, g.kk as i32, nv as i32, g.nk as i32, 0i32);
    let geps = g.eps;
    unsafe {
        let xo = bop(c, s, f, x, n * hsz, "bfx", mode)?;
        c.gemm(true, false, cdim, n, hsz, 1.0, wq, hsz, xo, hsz, 0.0, qkv, cdim, mode)?;
        c.gemm(true, false, vd, n, hsz, 1.0, wz, hsz, xo, hsz, 0.0, z, vd, mode)?;
        c.gemm(true, false, nv, n, hsz, 1.0, wa, hsz, x, hsz, 0.0, a, nv, Gemm::F32)?;
        c.gemm(true, false, nv, n, hsz, 1.0, wb, hsz, x, hsz, 0.0, bb, nv, Gemm::F32)?;
        if g.dk == 128 && g.dv == 128 && std::env::var("CMF_BAKE_GDN_NVG").as_deref() != Ok("0") {
            super::super::nvgt::bake_gdn_fwd_dev(c, (b, t, nv, g.nk, g.kk, geps), [alog, dtb, nw, taps], qkv, z, a, bb, pre, cq, of)
                .map_err(|e| format!("nvg gdn forward: {e}"))?;
        } else {
            let tot = (n * cdim) as u64;
            c.launch(f.conv_fwd, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(qkv, taps, pre, cq, n_i, t_i, cd_i, kk_i))?;
            c.launch(f.gdn_fwd, (nv as u32, b as u32), g.dv as u32, 0, kargs!(cq, z, a, bb, alog, dtb, nw, of, t_i, nv_i, nk_i, geps, seq0))?;
        }
        let oo = bop(c, s, f, of, n * vd, "bfy", mode)?;
        c.gemm(true, false, hsz, n, vd, 1.0, wo, vd, oo, vd, 0.0, y, hsz, mode)?;
    }
    Ok(())
}

/// A tile's score plane (and its gradient's) at most: `CMF_BAKE_Q4_TILE_KB` (512 MB).
fn qsa_tile_bytes() -> usize {
    std::env::var("CMF_BAKE_Q4_TILE_KB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(512 << 10) << 10
}

/// The index's scores of a run of query rows at most.
const QSA_DS: usize = 256 << 20;

/// What the masked softmax needs of a record's index: the first row the index acts on (the rows before keep
/// every complete block), the words of a mask row, the blocks kept.
#[derive(Clone, Copy)]
struct QsaMask {
    maskb: u64,
    p0: usize,
    mwords: usize,
    keep: usize,
    cr: usize,
}

/// The runtime's index of a record on the card (`qwen4.rs`: `q4_norm_rope`, `q4_idx_reduce`, `q4_idx_topk`):
/// the query and block keys of the index heads from the normed input `x`, then per row the kept blocks as bits.
unsafe fn qsa_mask(c: &'static Ctx, s: &mut BkState, rk: &[cs::CUfunction; 4], ix: &Q4Ix, x: u64, n: usize, hsz: usize) -> Res<QsaMask> {
    let (ih, idim, cr) = (ix.heads, ix.dim, ix.cr);
    let keep = ix.budget / cr;
    let p0 = (keep + 1) * cr - 1;
    if keep == 0 || p0 >= n {
        return Ok(QsaMask { maskb: 0, p0: n, mwords: 0, keep, cr });
    }
    let (qi, w) = (ih * idim, (ih + 1) * idim);
    if ix.wqk.len() != w * hsz || ix.q_norm.len() != idim || ix.k_norm.len() != idim || idim > 256 || ix.inv_freq.is_empty() {
        return Err("sparse attention index geometry".into());
    }
    let [norm_rope, idx_reduce, idx_topk, _] = *rk;
    let wix = s.weight(ix.wqk)?;
    let (qn, kn, invf) = (s.up(c, "qa_iqn", ix.q_norm)?, s.up(c, "qa_ikn", ix.k_norm)?, s.up(c, "qa_invf", ix.inv_freq)?);
    let nb = n / cr;
    let (ixo, iq, bkey) = (s.scr("qa_ix", n * w * 4)?, s.scr("qa_iq", n * qi * 4)?, s.scr("qa_bkey", nb * idim * 4)?);
    let mwords = nb.div_ceil(32);
    let nact = n - p0;
    let maskb = s.scr("qa_mask", nact * mwords * 4)?;
    let rmax = (QSA_DS / (ih * nb * 4)).max(1).min(nact);
    let (ds, sc) = (s.scr("qa_ds", rmax * ih * nb * 4)?, s.scr("qa_sc", rmax * nb * 4)?);
    let per = nb.div_ceil(256).next_multiple_of(32);
    let bi = idim.next_power_of_two() as u32;
    let (ih_i, idim_i, rot_i, nf_i, nb_i, mw_i, keep_i, cr_i, per_i) =
        (ih as i32, idim as i32, ix.rot as i32, ix.inv_freq.len() as i32, nb as i32, mwords as i32, keep as i32, cr as i32, per as i32);
    let (w_u, idim_u, qi_u, zero_u, one_i, zero_i) = (w as u64, idim as u64, qi as u64, 0u64, 1i32, 0i32);
    let inv = 1.0f32 / (idim as f32).sqrt();
    let eps = ix.eps;
    unsafe {
        c.gemm(true, false, w, n, hsz, 1.0, wix, hsz, x, hsz, 0.0, ixo, w, Gemm::F32)?;
        // the index queries at their positions; a block's key is the mean of its raw keys, at its first position
        // no MRoPE table: a record is text
        let (no_mpos, no_msec) = (0u64, 0i32);
        c.launch(norm_rope, ((n * ih) as u32, 1), bi, 0, kargs!(ixo, iq, qn, invf, ih_i, idim_i, w_u, idim_u, qi_u, idim_u, ih_i, zero_u, rot_i, nf_i, zero_i, one_i, one_i, eps, no_mpos, no_msec))?;
        let (kraw, one_u) = (ixo + (qi * 4) as u64, 1i32);
        c.launch(norm_rope, (nb as u32, 1), bi, 0, kargs!(kraw, bkey, kn, invf, one_u, idim_i, w_u, zero_u, idim_u, idim_u, one_u, zero_u, rot_i, nf_i, zero_i, cr_i, cr_i, eps, no_mpos, no_msec))?;
        let mut row = 0usize;
        while row < nact {
            let r = rmax.min(nact - row);
            let t = p0 + row;
            c.gemm(true, false, nb, r * ih, idim, 1.0, bkey, idim, iq + (t * qi * 4) as u64, idim, 0.0, ds, nb, Gemm::F32)?;
            let r_i = r as i32;
            c.launch(idx_reduce, g1(r * nb), 256, 0, kargs!(ds, sc, nb_i, ih_i, r_i, inv))?;
            let (mrow, t_i) = (maskb + (row * mwords * 4) as u64, t as i32);
            c.launch(idx_topk, (r as u32, 1), 256, 0, kargs!(sc, mrow, nb_i, mw_i, keep_i, t_i, cr_i, per_i))?;
            row += r;
        }
    }
    Ok(QsaMask { maskb, p0, mwords, keep, cr })
}

/// The tiles of a record's queries: `(t0, r)`, the rows `t0..t0 + r` against the keys `0..t0 + r`, as many rows
/// as keep a tile's `r·g × (t0 + r)` plane within `qsa_tile_bytes()`; and the largest plane's bytes.
fn qsa_tiles(n: usize, g: usize) -> (Vec<(usize, usize)>, usize) {
    let budget = qsa_tile_bytes() / (4 * g);
    let (mut out, mut most, mut t0) = (Vec::new(), 0usize, 0usize);
    while t0 < n {
        let mut r = (n - t0).min(4096);
        while r > 1 && r * (t0 + r) > budget {
            r -= r.div_ceil(8);
        }
        most = most.max(r * g * (t0 + r) * 4);
        out.push((t0, r));
        t0 += r;
    }
    (out, most)
}

/// A full-attention layer's projections (`[q | gate]` per head, k, v), q/k norm and rotary from the normed input
/// `x`, into the layer's scratch.
unsafe fn qsa_prep(c: &Ctx, s: &mut BkState, f: &BkFuncs, a: &BkFull, x: u64, n: usize, hsz: usize, eps: f32) -> Res<()> {
    let (nh, nkv, hd) = (a.nh, a.nkv, a.hd);
    let (qdim, kvdim) = (nh * hd, nkv * hd);
    let fused = 2 * qdim + 2 * kvdim;
    if !a.gated || nkv == 0 || nh % nkv != 0 || a.wqkv.len() != fused * hsz || a.wo.len() != hsz * qdim || hd > 512 || a.rope.len() < n * a.half * 2 {
        return Err("sparse attention geometry".into());
    }
    let mode = res_mode();
    let wq = s.wm(a.wqkv, mode)?;
    let rope = s.up(c, "rope", a.rope)?;
    let (qn, kn) = (match a.q_norm { Some(w) => s.up(c, "qn", w)?, None => s.scr("qn", 4)? }, match a.k_norm { Some(w) => s.up(c, "kn", w)?, None => s.scr("kn", 4)? });
    let qkv = s.scr("qa_qkv", n * fused * 4)?;
    let (qr, kr, vp, gt) = (s.scr("qa_qr", n * qdim * 4)?, s.scr("qa_kr", n * kvdim * 4)?, s.scr("qa_vp", n * kvdim * 4)?, s.scr("qa_gt", n * qdim * 4)?);
    let (t_i, nh_i, nkv_i, hd_i, half_i, gated_i, gm_i, hq, hk) = (n as i32, nh as i32, nkv as i32, hd as i32, a.half as i32, 1i32, 1i32, a.q_norm.is_some() as i32, a.k_norm.is_some() as i32);
    unsafe {
        let xo = bop(c, s, f, x, n * hsz, "bfx", mode)?;
        c.gemm(true, false, fused, n, hsz, 1.0, wq, hsz, xo, hsz, 0.0, qkv, fused, mode)?;
        c.launch(f.attn_prep, (n as u32, (nh + nkv) as u32), hd.min(512) as u32, 0, kargs!(qkv, qn, kn, rope, qr, kr, vp, gt, t_i, nh_i, nkv_i, hd_i, half_i, gated_i, eps, gm_i, hq, hk))?;
    }
    Ok(())
}

/// A sparse full-attention layer's forward on the card, in tiles: the normed input `x` `[n × hsz]` → `y`. Its
/// scratch (`qa_*`: the projections, the pre-gate output, the index mask) stays for `qsa_bwd` on the same layer.
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_fwd(c: &'static Ctx, s: &mut BkState, f: &BkFuncs, qf: &QF, rk: &[cs::CUfunction; 4], a: &BkFull, ix: &Q4Ix, x: u64, y: u64, n: usize, hsz: usize, eps: f32) -> Res<QsaMask> {
    let (nh, nkv, hd) = (a.nh, a.nkv, a.hd);
    let (qdim, kvdim, g) = (nh * hd, nkv * hd, nh / nkv);
    unsafe { qsa_prep(c, s, f, a, x, n, hsz, eps)? };
    let m = unsafe { qsa_mask(c, s, rk, ix, x, n, hsz)? };
    let (mode, amode) = (res_mode(), gemm_mode());
    let wo = s.wm(a.wo, mode)?;
    let (qr, kr, vp, gt) = (s.scr("qa_qr", n * qdim * 4)?, s.scr("qa_kr", n * kvdim * 4)?, s.scr("qa_vp", n * kvdim * 4)?, s.scr("qa_gt", n * qdim * 4)?);
    let (qq, qo, ao) = (s.scr("qa_qq", n * qdim * 4)?, s.scr("qa_qo", n * qdim * 4)?, s.scr("qa_ao", n * qdim * 4)?);
    let (tiles, most) = qsa_tiles(n, g);
    let sp = s.scr("qa_S", most)?;
    let scale = 1.0 / (hd as f32).sqrt();
    let (n_l, nkv_i, ghd_i, g_i, mw_i, keep_i, cr_i, p0_i) = (n as i64, nkv as i32, (g * hd) as i32, g as i32, m.mwords as i32, m.keep as i32, m.cr as i32, m.p0 as i32);
    let (fwd, back) = (0i32, 1i32);
    unsafe {
        c.launch(qf.qperm, g1(n * qdim), 256, 0, kargs!(qr, qq, n_l, nkv_i, ghd_i, fwd))?;
        for kh in 0..nkv {
            let (kp, vpk) = (kr + (kh * hd * 4) as u64, vp + (kh * hd * 4) as u64);
            for &(t0, r) in &tiles {
                let l = t0 + r;
                let off = (((kh * n + t0) * g * hd) * 4) as u64;
                c.gemm(true, false, l, r * g, hd, scale, kp, kvdim, qq + off, hd, 0.0, sp, l, amode)?;
                let (l_i, t0_i) = (l as i32, t0 as i32);
                c.launch(rk[3], ((r * g) as u32, 1), 256, 0, kargs!(sp, m.maskb, l_i, g_i, t0_i, p0_i, mw_i, keep_i, cr_i))?;
                c.gemm(false, false, hd, r * g, l, 1.0, vpk, kvdim, sp, l, 0.0, qo + off, hd, amode)?;
            }
        }
        c.launch(qf.qperm, g1(n * qdim), 256, 0, kargs!(qo, ao, n_l, nkv_i, ghd_i, back))?;
        // the gated output (into qo, free now), then o_proj
        cu::memcpy_dtod_async(qo, ao, n * qdim * 4, c.stream).map_err(derr)?;
        let tot = (n * qdim) as i64;
        c.launch(f.gate_mul, g1(n * qdim), 256, 0, kargs!(qo, gt, tot))?;
        let aoo = bop(c, s, f, qo, n * qdim, "bfy", mode)?;
        c.gemm(true, false, hsz, n, qdim, 1.0, wo, qdim, aoo, qdim, 0.0, y, hsz, mode)?;
    }
    Ok(m)
}

/// The backward of the layer `qsa_fwd` ran last (`m` its mask): `dy` at the branch's output → `dx` (stored) at
/// its normed input. Each tile's `P` is recomputed; dK and dV add up over the tiles.
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_bwd(c: &'static Ctx, s: &mut BkState, f: &BkFuncs, qf: &QF, rk: &[cs::CUfunction; 4], a: &BkFull, m: &QsaMask, dy: u64, dx: u64, n: usize, hsz: usize, eps: f32) -> Res<()> {
    let (nh, nkv, hd) = (a.nh, a.nkv, a.hd);
    let (qdim, kvdim, g) = (nh * hd, nkv * hd, nh / nkv);
    let fused = 2 * qdim + 2 * kvdim;
    let (mode, amode) = (res_mode(), gemm_mode());
    let (wq, wo) = (s.wm(a.wqkv, mode)?, s.wm(a.wo, mode)?);
    let rope = s.up(c, "rope", a.rope)?;
    let (qn, kn) = (match a.q_norm { Some(w) => s.up(c, "qn", w)?, None => s.scr("qn", 4)? }, match a.k_norm { Some(w) => s.up(c, "kn", w)?, None => s.scr("kn", 4)? });
    let qkv = s.scr("qa_qkv", n * fused * 4)?;
    let (qr, kr, vp, gt) = (s.scr("qa_qr", n * qdim * 4)?, s.scr("qa_kr", n * kvdim * 4)?, s.scr("qa_vp", n * kvdim * 4)?, s.scr("qa_gt", n * qdim * 4)?);
    let (qq, qo, ao) = (s.scr("qa_qq", n * qdim * 4)?, s.scr("qa_qo", n * qdim * 4)?, s.scr("qa_ao", n * qdim * 4)?);
    let (dao, dgt, dqq) = (s.scr("qa_dao", n * qdim * 4)?, s.scr("qa_dgt", n * qdim * 4)?, s.scr("qa_dqq", n * qdim * 4)?);
    let (dk, dv) = (s.scr("qa_dk", n * kvdim * 4)?, s.scr("qa_dv", n * kvdim * 4)?);
    let dqkv = s.scr("qa_dqkv", n * fused * 4)?;
    let (tiles, most) = qsa_tiles(n, g);
    let (sp, dp) = (s.scr("qa_S", most)?, s.scr("qa_dP", most)?);
    let scale = 1.0 / (hd as f32).sqrt();
    let (n_l, nkv_i, ghd_i, g_i, mw_i, keep_i, cr_i, p0_i) = (n as i64, nkv as i32, (g * hd) as i32, g as i32, m.mwords as i32, m.keep as i32, m.cr as i32, m.p0 as i32);
    let (fwd, back) = (0i32, 1i32);
    let (t_i, nh_i, hd_i, half_i, gated_i, gm_i, hq, hk) = (n as i32, nh as i32, hd as i32, a.half as i32, 1i32, 1i32, a.q_norm.is_some() as i32, a.k_norm.is_some() as i32);
    unsafe {
        // dy·Wo, through the output gate (ao: the pre-gate output qsa_fwd left)
        let dyo = bop(c, s, f, dy, n * hsz, "bfy", mode)?;
        c.gemm(false, false, qdim, n, hsz, 1.0, wo, qdim, dyo, hsz, 0.0, dao, qdim, mode)?;
        let tot = (n * qdim) as i64;
        c.launch(f.gate_bwd, g1(n * qdim), 256, 0, kargs!(dao, ao, gt, dgt, tot))?;
        // the core per key head and tile: dP = dO·Vᵀ, dV += Pᵀ·dO, dS = P ⊙ (dP − Σ P·dP), dQ = dS·K/√hd,
        // dK += dSᵀ·Q/√hd (dO in qo's place, the key-head-major layout)
        c.launch(qf.qperm, g1(n * qdim), 256, 0, kargs!(dao, qo, n_l, nkv_i, ghd_i, fwd))?;
        cu::memset_d8_async(dk, 0, n * kvdim * 4, c.stream).map_err(derr)?;
        cu::memset_d8_async(dv, 0, n * kvdim * 4, c.stream).map_err(derr)?;
        for kh in 0..nkv {
            let (kp, vpk, dkp, dvp) = (kr + (kh * hd * 4) as u64, vp + (kh * hd * 4) as u64, dk + (kh * hd * 4) as u64, dv + (kh * hd * 4) as u64);
            for &(t0, r) in &tiles {
                let l = t0 + r;
                let off = (((kh * n + t0) * g * hd) * 4) as u64;
                c.gemm(true, false, l, r * g, hd, scale, kp, kvdim, qq + off, hd, 0.0, sp, l, amode)?;
                let (l_i, t0_i) = (l as i32, t0 as i32);
                c.launch(rk[3], ((r * g) as u32, 1), 256, 0, kargs!(sp, m.maskb, l_i, g_i, t0_i, p0_i, mw_i, keep_i, cr_i))?;
                c.gemm(true, false, l, r * g, hd, 1.0, vpk, kvdim, qo + off, hd, 0.0, dp, l, amode)?;
                c.gemm(false, true, hd, l, r * g, 1.0, qo + off, hd, sp, l, 1.0, dvp, kvdim, amode)?;
                c.launch(qf.soft_bwd_cols, ((r * g) as u32, 1), 256, 0, kargs!(sp, dp, l_i))?;
                c.gemm(false, false, hd, r * g, l, scale, kp, kvdim, dp, l, 0.0, dqq + off, hd, amode)?;
                c.gemm(false, true, hd, l, r * g, scale, qq + off, hd, dp, l, 1.0, dkp, kvdim, amode)?;
            }
        }
        // dQ token-major (into qr's place), then rotary and the q/k norm back to the projections, their transpose
        c.launch(qf.qperm, g1(n * qdim), 256, 0, kargs!(dqq, qr, n_l, nkv_i, ghd_i, back))?;
        c.launch(f.attn_prep_bwd, (n as u32, (nh + nkv) as u32), hd.min(512) as u32, 0, kargs!(qkv, qn, kn, rope, qr, dk, dv, dgt, dqkv, t_i, nh_i, nkv_i, hd_i, half_i, gated_i, eps, gm_i, hq, hk))?;
        let dqo = bop(c, s, f, dqkv, n * fused, "bfx", mode)?;
        c.gemm(false, false, hsz, n, fused, 1.0, wq, hsz, dqo, fused, 0.0, dx, hsz, mode)?;
    }
    Ok(())
}

/// The n-gram addend into the hyper state `h` (in place).
unsafe fn ple_fwd(c: &Ctx, s: &mut BkState, qf: &QF, p: &Q4Ple, h: u64, d: &Dims, amode: Gemm) -> Res<()> {
    let (n, hsz, hc) = (d.n, d.hsz, d.hc);
    let hw = hc * hsz;
    let pdim = p.value.len() / hsz;
    if pdim == 0 || p.emb.len() != n * pdim || p.key.len() != hw * pdim || p.value.len() != hsz * pdim || p.conv.len() != hw * p.kernel || [p.norm_key, p.norm_query, p.norm_conv].iter().any(|w| w.len() != hw) {
        return Err("n-gram addend geometry".into());
    }
    let emb = unsafe { ple_emb(c, s, qf, p, n, pdim)? };
    let (wk, wv, taps) = (s.weight(p.key)?, s.weight(p.value)?, s.weight(p.conv)?);
    let (nk, nq, nc) = (s.weight(p.norm_key)?, s.weight(p.norm_query)?, s.weight(p.norm_conv)?);
    let (key, keyn, qn, val) = (s.scr("x4_pk", n * hw * 4)?, s.scr("x4_pkn", n * hw * 4)?, s.scr("x4_pq", n * hw * 4)?, s.scr("x4_pv", n * hsz * 4)?);
    let (gate, inv) = (s.scr("x4_pg", n * hc * 4)?, s.scr("x4_pinv", n * hc * 4)?);
    // the raw key plane is free once normed: the gated values and their norm take its place
    let (gated, gn) = (key, qn);
    let (hsz_i, hc_i, eps, n_l, hw_i, k_i, dil_i) = (hsz as i32, hc as i32, d.eps, n as i64, hw as i32, p.kernel as i32, p.dilation as i32);
    let rows = ((n * hc) as u32, 1);
    unsafe {
        c.gemm(true, false, hw, n, pdim, 1.0, wk, pdim, emb, pdim, 0.0, key, hw, amode)?;
        c.gemm(true, false, hsz, n, pdim, 1.0, wv, pdim, emb, pdim, 0.0, val, hsz, amode)?;
        c.launch(qf.hc_norm, rows, 256, 0, kargs!(key, nk, keyn, inv, hsz_i, hc_i, eps))?;
        c.launch(qf.hc_norm, rows, 256, 0, kargs!(h, nq, qn, inv, hsz_i, hc_i, eps))?;
        c.launch(qf.ple_gate, rows, 256, 0, kargs!(keyn, qn, gate, 0u64, hsz_i))?;
        c.launch(qf.ple_gated, g1(n * hw), 256, 0, kargs!(gate, val, gated, n_l, hsz_i, hc_i))?;
        c.launch(qf.hc_norm, rows, 256, 0, kargs!(gated, nc, gn, inv, hsz_i, hc_i, eps))?;
        c.launch(qf.ple_conv_add, g1(n * hw), 256, 0, kargs!(gated, gn, taps, h, n_l, hw_i, k_i, dil_i))?;
    }
    Ok(())
}

/// The record's n-gram embeddings on the card (`x4_pemb`), and with gains the gained ones (`x4_pemg`): the
/// address the projections read.
unsafe fn ple_emb(c: &Ctx, s: &mut BkState, qf: &QF, p: &Q4Ple, n: usize, pdim: usize) -> Res<u64> {
    let emb = s.up(c, "x4_pemb", p.emb)?;
    let Some(g) = p.gain else { return Ok(emb) };
    if g.len() != pdim {
        return Err(format!("n-gram gains: {} against {pdim} channels", g.len()));
    }
    let gb = s.up(c, "x4_pgain", g)?;
    let out = s.scr("x4_pemg", n * pdim * 4)?;
    let (n_l, pd_i) = (n as i64, pdim as i32);
    unsafe { c.launch(qf.scale_cols, g1(n * pdim), 256, 0, kargs!(emb, gb, out, n_l, pd_i))? };
    Ok(out)
}

/// The gradient of the table's channel gains (`[pdim]`, read back) from `dh`, the loss's gradient at the state
/// the addend went into, and `hin`, the state before it: the addend again from the gained embeddings (`x4_pemg`,
/// left by the forward), then back through the conv, the gated values' norm, the gate and the key norm to the
/// gained embeddings, d gain[j] = Σ_t d emb'[t][j]·emb[t][j]. The gate's dependence on the state stays out, as
/// for the layers below. The idle planes of the layer (`x4_hm`, the forward's `x4_pk`/`x4_pkn`/`x4_pq`) hold the
/// way; two more state-sized planes are the cost.
unsafe fn ple_gain_bwd(c: &Ctx, s: &mut BkState, qf: &QF, p: &Q4Ple, hin: u64, dh: u64, d: &Dims, amode: Gemm) -> Res<Vec<f32>> {
    let (n, hsz, hc) = (d.n, d.hsz, d.hc);
    let hw = hc * hsz;
    let pdim = p.value.len() / hsz;
    let emb = s.scr("x4_pemb", n * pdim * 4)?;
    let embg = s.scr("x4_pemg", n * pdim * 4)?;
    let (wk, wv, taps) = (s.weight(p.key)?, s.weight(p.value)?, s.weight(p.conv)?);
    let (nk, nq, nc) = (s.weight(p.norm_key)?, s.weight(p.norm_query)?, s.weight(p.norm_conv)?);
    let (key, keyn, qn, gated) = (s.scr("x4_pk", n * hw * 4)?, s.scr("x4_pkn", n * hw * 4)?, s.scr("x4_pq", n * hw * 4)?, s.scr("x4_hm", n * hw * 4)?);
    let (dgated, da) = (s.scr("x4_pd1", n * hw * 4)?, s.scr("x4_pd2", n * hw * 4)?);
    let (val, dval) = (s.scr("x4_pv", n * hsz * 4)?, s.scr("x4_pdv", n * hsz * 4)?);
    let (gate, vlog) = (s.scr("x4_pg", n * hc * 4)?, s.scr("x4_pvl", n * hc * 4)?);
    let (inv_k, inv_q, inv_c) = (s.scr("x4_pinvk", n * hc * 4)?, s.scr("x4_pinv", n * hc * 4)?, s.scr("x4_pinvc", n * hc * 4)?);
    let de = s.scr("x4_pde", n * pdim * 4)?;
    let dg = s.scr("x4_pdg", pdim * 4)?;
    let (hsz_i, hc_i, eps, n_l, hw_i, k_i, dil_i, pd_i) = (hsz as i32, hc as i32, d.eps, n as i64, hw as i32, p.kernel as i32, p.dilation as i32, pdim as i32);
    let rows = ((n * hc) as u32, 1);
    unsafe {
        // the addend again, every plane kept
        c.gemm(true, false, hw, n, pdim, 1.0, wk, pdim, embg, pdim, 0.0, key, hw, amode)?;
        c.gemm(true, false, hsz, n, pdim, 1.0, wv, pdim, embg, pdim, 0.0, val, hsz, amode)?;
        c.launch(qf.hc_norm, rows, 256, 0, kargs!(key, nk, keyn, inv_k, hsz_i, hc_i, eps))?;
        c.launch(qf.hc_norm, rows, 256, 0, kargs!(hin, nq, qn, inv_q, hsz_i, hc_i, eps))?;
        c.launch(qf.ple_gate, rows, 256, 0, kargs!(keyn, qn, gate, vlog, hsz_i))?;
        c.launch(qf.ple_gated, g1(n * hw), 256, 0, kargs!(gate, val, gated, n_l, hsz_i, hc_i))?;
        // the normed key is spent: its plane takes the gated values' norm
        let gn = keyn;
        c.launch(qf.hc_norm, rows, 256, 0, kargs!(gated, nc, gn, inv_c, hsz_i, hc_i, eps))?;
        // h += gated + silu(conv(gn)): back through the conv into the norm's output (gn's plane)
        c.launch(qf.ple_conv_da, g1(n * hw), 256, 0, kargs!(gn, taps, dh, da, n_l, hw_i, k_i, dil_i))?;
        let dgn = gn;
        c.launch(qf.ple_conv_dx, g1(n * hw), 256, 0, kargs!(da, taps, dgn, n_l, hw_i, k_i, dil_i))?;
        cu::memcpy_dtod_async(dgated, dh, n * hw * 4, c.stream).map_err(derr)?;
        c.launch(qf.hc_norm_bwd, rows, 256, 0, kargs!(gated, nc, inv_c, dgn, dgated, hsz_i, hc_i))?;
        // gated = gate·value: the value's gradient, then the gate's into the normed key (qn's plane)
        c.launch(qf.ple_dval, g1(n * hsz), 256, 0, kargs!(gate, dgated, dval, n_l, hsz_i, hc_i))?;
        c.launch(qf.ple_gate_bwd, rows, 256, 0, kargs!(dgated, val, gate, vlog, qn, hsz_i, hc_i))?;
        let dkey = da;
        cu::memset_d8_async(dkey, 0, n * hw * 4, c.stream).map_err(derr)?;
        c.launch(qf.hc_norm_bwd, rows, 256, 0, kargs!(key, nk, inv_k, qn, dkey, hsz_i, hc_i))?;
        // the projections back to the gained embeddings, then the gains
        c.gemm(false, false, pdim, n, hw, 1.0, wk, pdim, dkey, hw, 0.0, de, pdim, amode)?;
        c.gemm(false, false, pdim, n, hsz, 1.0, wv, pdim, dval, hsz, 1.0, de, pdim, amode)?;
        cu::memset_d8_async(dg, 0, pdim * 4, c.stream).map_err(derr)?;
        c.launch(qf.col_dot, (pdim.div_ceil(256) as u32, n.div_ceil(256) as u32), 256, 0, kargs!(de, emb, dg, n_l, pd_i))?;
    }
    let out = dtoh(c, dg, pdim)?;
    c.sync()?;
    Ok(out)
}

/// An i32 table into scratch `name`.
unsafe fn up_i32(c: &Ctx, s: &mut BkState, name: &'static str, data: &[i32]) -> Res<u64> {
    let p = s.scr(name, data.len() * 4)?;
    unsafe { cu::memcpy_htod_async(p, data, c.stream).map_err(derr)? };
    Ok(p)
}

/// The experts' geometry of a step and their planes.
#[derive(Clone, Copy)]
struct Moe {
    e: usize,
    inter: usize,
    top_k: usize,
    norm: bool,
    half: bool,
    gu: u64,
    dn: u64,
}

impl Moe {
    fn rows(&self, n: usize) -> usize {
        n * (self.top_k + 1)
    }
    /// The planes' element and the operands beside them, in bytes; the products' mode.
    fn es(&self) -> usize {
        if self.half { 2 } else { 4 }
    }
    fn mode(&self, amode: Gemm) -> Gemm {
        if self.half { Gemm::Bf16 } else { amode }
    }
}

/// The route's tables on the card: (rtok, rexp, rw, rows_of, eoff).
unsafe fn route_up(c: &Ctx, s: &mut BkState, r: &Route) -> Res<(u64, u64, u64, u64, u64)> {
    unsafe {
        Ok((
            up_i32(c, s, "x4_rtok", &r.rtok)?,
            up_i32(c, s, "x4_rexp", &r.rexp)?,
            s.up(c, "x4_rw", &r.rw)?,
            up_i32(c, s, "x4_rof", &r.rows_of)?,
            up_i32(c, s, "x4_eoff", &r.eoff)?,
        ))
    }
}

/// The routed experts' forward: `x` `[n × hsz]` → `y`; the experts' gate/up rows go to `both`
/// `[rows × 2·inter]`. Returns the layer's routing.
#[allow(clippy::too_many_arguments)]
unsafe fn moe_fwd(c: &Ctx, s: &mut BkState, f: &BkFuncs, qf: &QF, m: &Moe, l: &Q4Layer, x: u64, y: u64, both: u64, d: &Dims, amode: Gemm) -> Res<Route> {
    let (n, hsz, e1, inter) = (d.n, d.hsz, m.e + 1, m.inter);
    let rows = m.rows(n);
    let wr = s.weight(l.router)?;
    let lg = s.scr("x4_lg", n * e1 * 4)?;
    unsafe { c.gemm(true, false, e1, n, hsz, 1.0, wr, hsz, x, hsz, 0.0, lg, e1, Gemm::F32)? };
    let logits = dtoh(c, lg, n * e1)?;
    c.sync()?;
    let r = route(logits, n, m.e, m.top_k, m.norm);
    let (rtok, rexp, rw, rof, _) = unsafe { route_up(c, s, &r)? };
    let gain = s.up(c, "x4_gain", l.gain)?;
    let (xg, act, yd) = (s.scr("x4_xg", rows * hsz * 4)?, s.scr("x4_act", rows * inter * 4)?, s.scr("x4_yd", rows * hsz * 4)?);
    let (rows_l, n_l, hsz_i, in_i, k1_i, zero) = (rows as i64, n as i64, hsz as i32, inter as i32, (m.top_k + 1) as i32, 0i32);
    let (mode, es) = (m.mode(amode), m.es());
    unsafe {
        c.launch(qf.gather_pad, g1(rows * hsz), 256, 0, kargs!(x, rtok, xg, rows_l, hsz_i))?;
        let xo = bop(c, s, f, xg, rows * hsz, "x4_bx", mode)?;
        for e in 0..e1 {
            let (r0, cnt) = (r.eoff[e] as usize, (r.eoff[e + 1] - r.eoff[e]) as usize);
            if cnt == 0 {
                continue;
            }
            let w = m.gu + (e * 2 * inter * hsz * es) as u64;
            c.gemm(true, false, 2 * inter, cnt, hsz, 1.0, w, hsz, xo + (r0 * hsz * es) as u64, hsz, 0.0, both + (r0 * 2 * inter * 4) as u64, 2 * inter, mode)?;
        }
        c.launch(qf.moe_act, g1(rows * inter), 256, 0, kargs!(both, gain, rexp, act, rows_l, in_i))?;
        let ao = bop(c, s, f, act, rows * inter, "x4_by", mode)?;
        for e in 0..e1 {
            let (r0, cnt) = (r.eoff[e] as usize, (r.eoff[e + 1] - r.eoff[e]) as usize);
            if cnt == 0 {
                continue;
            }
            let w = m.dn + (e * hsz * inter * es) as u64;
            c.gemm(true, false, hsz, cnt, inter, 1.0, w, inter, ao + (r0 * inter * es) as u64, inter, 0.0, yd + (r0 * hsz * 4) as u64, hsz, mode)?;
        }
        c.launch(qf.moe_combine, g1(n * hsz), 256, 0, kargs!(yd, rw, rof, y, n_l, hsz_i, k1_i, zero))?;
    }
    Ok(r)
}

/// The routed experts' backward: `dy` at the block's output → `dx` at its input (stored) and the gains'
/// gradient `dgain` `[(experts + 1) × inter]` (stored); `both` is the forward's gate/up rows.
#[allow(clippy::too_many_arguments)]
unsafe fn moe_bwd(c: &Ctx, s: &mut BkState, f: &BkFuncs, qf: &QF, m: &Moe, l: &Q4Layer, r: &Route, both: u64, dy: u64, dx: u64, dgain: u64, d: &Dims, amode: Gemm) -> Res<()> {
    let (n, hsz, e1, inter) = (d.n, d.hsz, m.e + 1, m.inter);
    let rows = m.rows(n);
    let wr = s.weight(l.router)?;
    let (rtok, rexp, rw, rof, eoff) = unsafe { route_up(c, s, r)? };
    let gain = s.up(c, "x4_gain", l.gain)?;
    let (g, dhu, dboth, dxg, dp) = (s.scr("x4_xg", rows * hsz * 4)?, s.scr("x4_act", rows * inter * 4)?, s.scr("x4_dboth", rows * 2 * inter * 4)?, s.scr("x4_yd", rows * hsz * 4)?, s.scr("x4_dp", rows * 4)?);
    let (rows_l, n_l, hsz_i, in_i, k1_i, zero, null) = (rows as i64, n as i64, hsz as i32, inter as i32, (m.top_k + 1) as i32, 0i32, 0u64);
    let (mode, es) = (m.mode(amode), m.es());
    unsafe {
        c.launch(qf.gather_pad, g1(rows * hsz), 256, 0, kargs!(dy, rtok, g, rows_l, hsz_i))?;
        let go = bop(c, s, f, g, rows * hsz, "x4_bx", mode)?;
        for e in 0..e1 {
            let (r0, cnt) = (r.eoff[e] as usize, (r.eoff[e + 1] - r.eoff[e]) as usize);
            if cnt == 0 {
                continue;
            }
            let w = m.dn + (e * hsz * inter * es) as u64;
            c.gemm(false, false, inter, cnt, hsz, 1.0, w, inter, go + (r0 * hsz * es) as u64, hsz, 0.0, dhu + (r0 * inter * 4) as u64, inter, mode)?;
        }
        c.launch(qf.moe_act_bwd, (rows as u32, 1), 256, 0, kargs!(both, gain, rexp, dhu, rw, dboth, dp, in_i))?;
        c.launch(qf.moe_dgain, (inter.div_ceil(256) as u32, e1 as u32), 256, 0, kargs!(both, dhu, rw, rexp, eoff, dgain, in_i))?;
        let dbo = bop(c, s, f, dboth, rows * 2 * inter, "x4_by", mode)?;
        for e in 0..e1 {
            let (r0, cnt) = (r.eoff[e] as usize, (r.eoff[e + 1] - r.eoff[e]) as usize);
            if cnt == 0 {
                continue;
            }
            let w = m.gu + (e * 2 * inter * hsz * es) as u64;
            c.gemm(false, false, hsz, cnt, 2 * inter, 1.0, w, hsz, dbo + (r0 * 2 * inter * es) as u64, 2 * inter, 0.0, dxg + (r0 * hsz * 4) as u64, hsz, mode)?;
        }
        c.launch(qf.moe_combine, g1(n * hsz), 256, 0, kargs!(dxg, null, rof, dx, n_l, hsz_i, k1_i, zero))?;
    }
    // the routing weights' gradient through the router (and the shared expert's gate)
    let dpv = dtoh(c, dp, rows)?;
    c.sync()?;
    let dl = route_bwd(r, &dpv, n, m.e, m.top_k, m.norm);
    let dlp = s.up(c, "x4_dl", &dl)?;
    unsafe { c.gemm(false, false, hsz, n, e1, 1.0, wr, hsz, dlp, e1, 1.0, dx, hsz, Gemm::F32)? };
    Ok(())
}

/// One record through the stack on the card. The experts' planes must be loaded.
pub fn bake_q4_step(st: &Q4Step) -> Result<Q4Out, String> {
    let c = ctx().ok_or("no CUDA device")?;
    let (n, hsz) = (st.t, st.hsz);
    let (nl, k) = (st.layers.len(), st.targets.len());
    if n == 0 || hsz == 0 || st.embed.len() != n * hsz || st.lm.len() % hsz != 0 || k == 0 || st.target_ids.len() != k || st.targets.iter().any(|&r| r == 0 || r >= n) {
        return Err("bake q4 step: record geometry".into());
    }
    let vocab = st.lm.len() / hsz;
    if st.target_ids.iter().any(|&i| i as usize >= vocab) || st.layers.iter().any(|l| l.router.len() != (st.experts + 1) * hsz || l.gain.len() != (st.experts + 1) * st.inter) {
        return Err("bake q4 step: head or expert geometry".into());
    }
    let _g = c.st.lock().unwrap();
    c.current()?;
    // the GDN kernels of this step, and the dense bake's again after it
    struct Gate(bool);
    impl Drop for Gate {
        fn drop(&mut self) {
            GDN_OUT_SIGMOID.store(self.0, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let _gate = Gate(GDN_OUT_SIGMOID.swap(st.gdn_sigmoid, std::sync::atomic::Ordering::Relaxed));
    let mut gs = STATE.lock().unwrap();
    let s = gs.get_or_insert_with(BkState::default);
    let mut qg = QSTATE.lock().unwrap();
    let q = qg.as_mut().ok_or("bake q4 step: the expert planes are not loaded")?;
    if q.coded.len() != nl || (q.geom.0, q.geom.1, q.geom.2) != (st.experts + 1, st.inter, hsz) {
        return Err("bake q4 step: the expert planes are another model's".into());
    }
    let mut prof = StepProf::new();
    let mut res = unsafe { run(c, s, q, st, &mut prof) };
    if matches!(&res, Err(e) if e.contains("OUT_OF_MEMORY")) {
        // a longer record: the scratch of the shorter ones goes, the weights stay
        let _ = c.sync();
        s.scr.clear();
        q.saves.clear();
        res = unsafe { run(c, s, q, st, &mut prof) };
    }
    if res.is_err() {
        let _ = c.sync();
    }
    prof.report();
    res
}

/// Bytes of per-layer saves past which a record keeps only its layer inputs, on the host: `CMF_BAKE_Q4_SAVES_GB`
/// (12).
fn saves_cap() -> usize {
    std::env::var("CMF_BAKE_Q4_SAVES_GB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(12) << 30
}

/// Tokens of one band of the experts: `CMF_BAKE_Q4_BAND` (8192).
fn moe_band() -> usize {
    std::env::var("CMF_BAKE_Q4_BAND").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(8192).max(1)
}

fn drv(rc: cs::CUresult, what: &str) -> Res<()> {
    if rc == cs::cudaError_enum::CUDA_SUCCESS { Ok(()) } else { Err(format!("{what}: {rc:?}")) }
}

/// A long record's layer inputs on the host: a pinned block a layer, two staging buffers on the card and a stream
/// of copies with its events, so the copies run beside the layers. The forward copies a layer's input out while the
/// layer runs; the backward takes it back into the staging buffer of its parity a layer ahead of its use (the last
/// two layers' inputs never leave the card).
struct Ck {
    host: Vec<(*mut std::ffi::c_void, usize)>,
    stage: [Buf; 2],
    /// The layer whose input a staging buffer holds.
    stage_of: [Option<usize>; 2],
    copy: cs::CUstream,
    /// On the step's stream: a staging buffer filled (forward) or done with (backward).
    main_ev: [cs::CUevent; 2],
    /// On the copy stream: a staging buffer's copy done.
    copy_ev: [cs::CUevent; 2],
}

// SAFETY: used under the context's state lock.
unsafe impl Send for Ck {}

impl Ck {
    fn new() -> Res<Self> {
        let copy = cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?;
        let ev = || cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr);
        Ok(Self { host: Vec::new(), stage: [Buf::new(4)?, Buf::new(4)?], stage_of: [None; 2], copy, main_ev: [ev()?, ev()?], copy_ev: [ev()?, ev()?] })
    }

    /// Room for `nl` layer inputs of `bytes` each (pinned blocks grow, never shrink).
    fn room(&mut self, nl: usize, bytes: usize) -> Res<()> {
        for b in self.stage.iter_mut() {
            if b.bytes < bytes {
                *b = Buf::new(bytes)?;
            }
        }
        self.stage_of = [None; 2];
        while self.host.len() < nl {
            self.host.push((std::ptr::null_mut(), 0));
        }
        for h in self.host.iter_mut().take(nl) {
            if h.1 < bytes {
                if !h.0.is_null() {
                    let _ = unsafe { cu::free_host(h.0) };
                }
                *h = (std::ptr::null_mut(), 0);
                let p = unsafe { cu::malloc_host(bytes, 0) }.map_err(|e| format!("pinned host memory for a layer input ({bytes} bytes): {e:?}"))?;
                *h = (p, bytes);
            }
        }
        Ok(())
    }

    /// Forward: layer `li`'s input `h` out to the host, through staging buffer `li % 2`.
    unsafe fn put(&mut self, c: &Ctx, li: usize, h: u64, bytes: usize) -> Res<()> {
        let k = li % 2;
        unsafe {
            // the buffer's last copy out (layer li − 2) is done
            drv(cs::cuStreamWaitEvent(c.stream, self.copy_ev[k], 0), "wait for a copy")?;
            cu::memcpy_dtod_async(self.stage[k].ptr, h, bytes, c.stream).map_err(derr)?;
            drv(cs::cuEventRecord(self.main_ev[k], c.stream), "record")?;
            drv(cs::cuStreamWaitEvent(self.copy, self.main_ev[k], 0), "wait for the step")?;
            drv(cs::cuMemcpyDtoHAsync_v2(self.host[li].0, self.stage[k].ptr, bytes, self.copy), "layer input to the host")?;
            drv(cs::cuEventRecord(self.copy_ev[k], self.copy), "record")?;
        }
        self.stage_of[k] = Some(li);
        Ok(())
    }

    /// Into staging buffer `li % 2`, once the step is done with what it held.
    unsafe fn fetch(&mut self, li: usize, bytes: usize) -> Res<()> {
        let k = li % 2;
        unsafe {
            drv(cs::cuStreamWaitEvent(self.copy, self.main_ev[k], 0), "wait for the step")?;
            drv(cs::cuMemcpyHtoDAsync_v2(self.stage[k].ptr, self.host[li].0, bytes, self.copy), "layer input to the card")?;
            drv(cs::cuEventRecord(self.copy_ev[k], self.copy), "record")?;
        }
        self.stage_of[k] = Some(li);
        Ok(())
    }

    /// Backward: layer `li`'s input on the card, ready for the step's stream; layer `li − 1`'s on its way.
    unsafe fn take(&mut self, c: &Ctx, li: usize, bytes: usize) -> Res<u64> {
        let k = li % 2;
        unsafe {
            if self.stage_of[k] != Some(li) {
                self.fetch(li, bytes)?;
            }
            drv(cs::cuStreamWaitEvent(c.stream, self.copy_ev[k], 0), "wait for a copy")?;
            if li > 0 && self.stage_of[1 - k] != Some(li - 1) {
                self.fetch(li - 1, bytes)?;
            }
        }
        Ok(self.stage[k].ptr)
    }

    /// Backward: the step is done with layer `li`'s input.
    unsafe fn done(&mut self, c: &Ctx, li: usize) -> Res<()> {
        drv(unsafe { cs::cuEventRecord(self.main_ev[li % 2], c.stream) }, "record")
    }
}

impl Drop for Ck {
    fn drop(&mut self) {
        unsafe {
            let _ = cs::cuStreamSynchronize(self.copy);
            for h in &self.host {
                if !h.0.is_null() {
                    let _ = cu::free_host(h.0);
                }
            }
            for e in self.main_ev.iter().chain(&self.copy_ev) {
                let _ = cs::cuEventDestroy_v2(*e);
            }
            let _ = cs::cuStreamDestroy_v2(self.copy);
        }
    }
}

/// The experts of a record in bands of tokens: `x` → `y`, the gate/up rows of band b at `both` past the rows of
/// the bands before it. Returns each band's routing.
#[allow(clippy::too_many_arguments)]
unsafe fn moe_fwd_bands(c: &Ctx, s: &mut BkState, f: &BkFuncs, qf: &QF, m: &Moe, l: &Q4Layer, x: u64, y: u64, both: u64, bands: &[(usize, usize)], d: &Dims, amode: Gemm) -> Res<Vec<Route>> {
    let mut out = Vec::with_capacity(bands.len());
    for &(b0, bn) in bands {
        let db = Dims { n: bn, ..*d };
        let (xo, yo, bo) = ((b0 * d.hsz * 4) as u64, (b0 * d.hsz * 4) as u64, (m.rows(b0) * 2 * m.inter * 4) as u64);
        out.push(unsafe { moe_fwd(c, s, f, qf, m, l, x + xo, y + yo, both + bo, &db, amode)? });
    }
    Ok(out)
}

/// The experts' backward band by band (the gains' gradient `dgain` adds up over the bands).
#[allow(clippy::too_many_arguments)]
unsafe fn moe_bwd_bands(c: &Ctx, s: &mut BkState, f: &BkFuncs, qf: &QF, m: &Moe, l: &Q4Layer, routes: &[Route], both: u64, dy: u64, dx: u64, dgain: u64, bands: &[(usize, usize)], d: &Dims, amode: Gemm) -> Res<()> {
    for (&(b0, bn), r) in bands.iter().zip(routes) {
        let db = Dims { n: bn, ..*d };
        let (to, bo) = ((b0 * d.hsz * 4) as u64, (m.rows(b0) * 2 * m.inter * 4) as u64);
        unsafe { moe_bwd(c, s, f, qf, m, l, r, both + bo, dy + to, dx + to, dgain, &db, amode)? };
    }
    Ok(())
}

unsafe fn run(c: &'static Ctx, s: &mut BkState, q: &mut QState, st: &Q4Step, prof: &mut StepProf) -> Res<Q4Out> {
    let (n, hsz, hc) = (st.t, st.hsz, st.hc);
    let hw = hc * hsz;
    let (nl, k) = (st.layers.len(), st.targets.len());
    let vocab = st.lm.len() / hsz;
    let d = Dims { n, hsz, hc, eps: st.eps };
    let amode = gemm_mode();
    let gdn_dims = st.layers.iter().find_map(|l| match &l.attn {
        BkAttn::Gdn(g, _) => Some((g.dk, g.dv)),
        _ => None,
    });
    let f = match gdn_dims {
        Some((dk, dv)) => funcs(c, s, dk, dv)?,
        None => funcs(c, s, 128, 128)?,
    };
    let qf = qfuncs(c, q)?;
    let rk = match st.layers.iter().any(|l| matches!(l.attn, BkAttn::Full(_))) {
        true => super::super::qwen4::qsa_index_kernels(c)?,
        false => [std::ptr::null_mut(); 4],
    };
    let m = Moe { e: st.experts, inter: st.inter, top_k: st.top_k, norm: st.norm_topk, half: q.geom.3, gu: 0, dn: 0 };
    let (e1, inter, rows) = (m.e + 1, m.inter, m.rows(n));
    let band = moe_band();
    let bands: Vec<(usize, usize)> = (0..n).step_by(band).map(|b0| (b0, band.min(n - b0))).collect();
    let rank_of = |w: &Q4Hc| w.down.len() / hw;
    let max_rank = st.layers.iter().flat_map(|l| [rank_of(&l.attn_hc), rank_of(&l.mlp_hc)]).chain([rank_of(&st.head_hc)]).max().unwrap_or(1);
    // with a gradient: the per-layer saves on the card when they fit, else the layer inputs on the host
    let need = [n * hw * 4, rows * 2 * inter * 4, n * hsz * 4, n * hsz * 4];
    let ck_on = st.grad && nl * need.iter().sum::<usize>() > saves_cap();
    if st.grad && !ck_on {
        while q.saves.len() < nl {
            q.saves.push([Buf::new(4)?, Buf::new(4)?, Buf::new(4)?, Buf::new(4)?]);
        }
        for sv in q.saves.iter_mut().take(nl) {
            for (b, &bytes) in sv.iter_mut().zip(&need) {
                if b.bytes < bytes {
                    *b = Buf::new(bytes)?;
                }
            }
        }
    }
    let mut ck = match ck_on {
        true => {
            // a long record: the short ones' saves leave the card
            q.saves.clear();
            let mut k = q.ck.take().map_or_else(Ck::new, Ok)?;
            k.room(nl, need[0])?;
            Some(k)
        }
        false => None,
    };
    let saves: Vec<[u64; 4]> = if st.grad && !ck_on { q.saves.iter().take(nl).map(|sv| [sv[0].ptr, sv[1].ptr, sv[2].ptr, sv[3].ptr]).collect() } else { Vec::new() };
    // the hyper state: every stream starts as the token's embedding
    let mut h0 = vec![0f32; n * hw];
    for (row, e) in h0.chunks_exact_mut(hw).zip(st.embed.chunks_exact(hsz)) {
        for sidx in 0..hc {
            row[sidx * hsz..(sidx + 1) * hsz].copy_from_slice(e);
        }
    }
    let h = s.up(c, "x4_h", &h0)?;
    drop(h0);
    let hm = s.scr("x4_hm", n * hw * 4)?;
    let b1 = hc_bufs(s, HC1, &d, max_rank)?;
    let b2 = hc_bufs(s, HC2, &d, max_rank)?;
    let (ya_s, ym_s) = (s.scr("x4_ya", n * hsz * 4)?, s.scr("x4_ym", n * hsz * 4)?);
    let both_s = if st.grad && !ck_on { 0 } else { s.scr("x4_both", rows * 2 * inter * 4)? };
    let (n_l, hsz_i, hc_i) = (n as i64, hsz as i32, hc as i32);
    let ix_of = |l: &Q4Layer| -> Res<()> { if l.ix.is_none() { Err("bake q4 step: a full-attention layer without its index".into()) } else { Ok(()) } };
    let mut routes: Vec<Vec<Route>> = Vec::with_capacity(nl);
    // CMF_BAKE_Q4_PLE_OFF=1 leaves the n-gram table out (a measurement of what the table gives a task)
    let ple_on = std::env::var("CMF_BAKE_Q4_PLE_OFF").as_deref() != Ok("1");
    // the table's gains learn: the state the addend goes into, kept for the way back
    let ple_grad = st.grad && ple_on && st.ple.as_ref().is_some_and(|(_, p)| p.gain.is_some());
    let ph = if ple_grad { s.scr("x4_ph", n * hw * 4)? } else { 0 };
    for (li, l) in st.layers.iter().enumerate() {
        if let Some((pl, p)) = &st.ple
            && *pl == li
            && ple_on
        {
            unsafe {
                if ple_grad {
                    cu::memcpy_dtod_async(ph, h, n * hw * 4, c.stream).map_err(derr)?;
                }
                ple_fwd(c, s, &qf, p, h, &d, amode)?
            };
            prof.mark(c, "fwd.ple");
        }
        let (ya, ym, both) = if saves.is_empty() { (ya_s, ym_s, both_s) } else { (saves[li][2], saves[li][3], saves[li][1]) };
        unsafe {
            if let Some(k) = ck.as_mut() {
                k.put(c, li, h, need[0])?;
            } else if !saves.is_empty() {
                cu::memcpy_dtod_async(saves[li][0], h, n * hw * 4, c.stream).map_err(derr)?;
            }
            hc_fwd(c, s, &qf, &l.attn_hc, h, &b1, &d, amode)?;
            prof.mark(c, "fwd.hc");
            match &l.attn {
                BkAttn::Full(fa) => {
                    ix_of(l)?;
                    qsa_fwd(c, s, &f, &qf, &rk, fa, l.ix.as_ref().expect("checked"), b1.x, ya, n, hsz, st.eps)?;
                }
                BkAttn::Gdn(g, w) => gdn_fwd_dev(c, s, &f, g, w, b1.x, ya, 1, n, hsz)?,
            }
            prof.mark(c, if matches!(l.attn, BkAttn::Full(_)) { "fwd.full" } else { "fwd.gdn" });
            c.launch(qf.inject, g1(n * hw), 256, 0, kargs!(h, ya, b1.inj, hm, n_l, hsz_i, hc_i))?;
            hc_fwd(c, s, &qf, &l.mlp_hc, hm, &b2, &d, amode)?;
            prof.mark(c, "fwd.hc");
            let (pg, pd) = layer_planes(c, q, &qf, li)?;
            let mq = Moe { gu: pg, dn: pd, ..m };
            let rs = moe_fwd_bands(c, s, &f, &qf, &mq, l, b2.x, ym, both, &bands, &d, amode)?;
            if st.grad && ck.is_none() {
                routes.push(rs);
            }
            c.launch(qf.inject, g1(n * hw), 256, 0, kargs!(hm, ym, b2.inj, h, n_l, hsz_i, hc_i))?;
            prof.mark(c, "fwd.moe");
        }
    }
    // the head: the mixer's fold, the scored rows' cross-entropy
    let src: Vec<i32> = st.targets.iter().map(|&r| (r - 1) as i32).collect();
    let tg: Vec<i32> = st.target_ids.iter().map(|&i| i as i32).collect();
    let (srcb, tgb) = unsafe { (up_i32(c, s, "x4_src", &src)?, up_i32(c, s, "x4_tg", &tg)?) };
    let wl = s.weight(st.lm)?;
    let hs = s.scr("x4_hs", k * hsz * 4)?;
    let band_h = ((512usize << 20) / (vocab * 4)).clamp(1, k);
    let logits = s.scr("logits", band_h * vocab * 4)?;
    let (nll, arg, dhs) = (s.scr("nll", k * 4)?, s.scr("arg", k * 4)?, s.scr("x4_dhs", k * hsz * 4)?);
    let (k_i, v_i, gr, scale) = (k as i32, vocab as i32, st.grad as i32, st.scale);
    unsafe {
        hc_fwd(c, s, &qf, &st.head_hc, h, &b1, &d, amode)?;
        c.launch(f.gather, g1(k * hsz), 256, 0, kargs!(b1.x, srcb, hs, k_i, hsz_i))?;
        let mut r0 = 0usize;
        while r0 < k {
            let nb = band_h.min(k - r0);
            let xp = hs + (r0 * hsz * 4) as u64;
            c.gemm(true, false, vocab, nb, hsz, 1.0, wl, hsz, xp, hsz, 0.0, logits, vocab, amode)?;
            let (tp, np, ap) = (tgb + (r0 * 4) as u64, nll + (r0 * 4) as u64, arg + (r0 * 4) as u64);
            c.launch(f.ce_rows, (nb as u32, 1), 1024, 0, kargs!(logits, tp, np, ap, v_i, scale, gr))?;
            if st.grad {
                let dp = dhs + (r0 * hsz * 4) as u64;
                c.gemm(false, false, hsz, nb, vocab, 1.0, wl, hsz, logits, vocab, 0.0, dp, hsz, amode)?;
            }
            r0 += nb;
        }
    }
    let nl_v = dtoh(c, nll, k)?;
    let mut am = vec![0i32; k];
    unsafe { cu::memcpy_dtoh_async(am.as_mut_slice(), arg, c.stream).map_err(derr)? };
    c.sync()?;
    prof.mark(c, "head");
    let mut dgain = Vec::new();
    let mut dple = Vec::new();
    if st.grad {
        let dh = s.scr("x4_dh", n * hw * 4)?;
        let dxh = s.scr("x4_dxh", n * hsz * 4)?;
        let dg = s.scr("x4_dg", nl * e1 * inter * 4)?;
        let (dy, dz, dx) = (s.scr("x4_dy", n * hsz * 4)?, s.scr("x4_dz", n * hc * 4)?, s.scr("x4_dx", n * hsz * 4)?);
        let yq = s.scr("x4_yq", n * hsz * 4)?;
        let k_inv = 1.0f32 / hc as f32;
        unsafe {
            cu::memset_d8_async(dh, 0, n * hw * 4, c.stream).map_err(derr)?;
            cu::memset_d8_async(dxh, 0, n * hsz * 4, c.stream).map_err(derr)?;
            cu::memset_d8_async(dg, 0, nl * e1 * inter * 4, c.stream).map_err(derr)?;
            c.launch(f.scatter_add, g1(k * hsz), 256, 0, kargs!(dhs, srcb, dxh, k_i, hsz_i))?;
            hc_bwd(c, s, &qf, &st.head_hc, h, &b1, dxh, None, dh, &d, amode)?;
        }
        prof.mark(c, "bwd.head");
        for (li, l) in st.layers.iter().enumerate().rev() {
            let dgl = dg + (li * e1 * inter * 4) as u64;
            unsafe {
                // the layer's connections (and, for a long record, the whole layer) again, from its input
                let (hin, both, ya, ym, mask, rs_now) = match ck.as_mut() {
                    Some(kp) => {
                        let hin = kp.take(c, li, need[0])?;
                        hc_fwd(c, s, &qf, &l.attn_hc, hin, &b1, &d, amode)?;
                        let mask = match &l.attn {
                            BkAttn::Full(fa) => Some(qsa_fwd(c, s, &f, &qf, &rk, fa, l.ix.as_ref().expect("checked in the forward"), b1.x, ya_s, n, hsz, st.eps)?),
                            BkAttn::Gdn(g, w) => {
                                gdn_fwd_dev(c, s, &f, g, w, b1.x, ya_s, 1, n, hsz)?;
                                None
                            }
                        };
                        c.launch(qf.inject, g1(n * hw), 256, 0, kargs!(hin, ya_s, b1.inj, hm, n_l, hsz_i, hc_i))?;
                        hc_fwd(c, s, &qf, &l.mlp_hc, hm, &b2, &d, amode)?;
                        let (pg, pd) = layer_planes(c, q, &qf, li)?;
                        let rs = moe_fwd_bands(c, s, &f, &qf, &Moe { gu: pg, dn: pd, ..m }, l, b2.x, ym_s, both_s, &bands, &d, amode)?;
                        prof.mark(c, "bwd.refwd");
                        (hin, both_s, ya_s, ym_s, mask, Some(rs))
                    }
                    None => {
                        let sv = saves[li];
                        hc_fwd(c, s, &qf, &l.attn_hc, sv[0], &b1, &d, amode)?;
                        c.launch(qf.inject, g1(n * hw), 256, 0, kargs!(sv[0], sv[2], b1.inj, hm, n_l, hsz_i, hc_i))?;
                        hc_fwd(c, s, &qf, &l.mlp_hc, hm, &b2, &d, amode)?;
                        prof.mark(c, "bwd.hc");
                        (sv[0], sv[1], sv[2], sv[3], None, None)
                    }
                };
                let rs: &[Route] = match &rs_now {
                    Some(r) => r,
                    None => &routes[li],
                };
                let (pg, pd) = layer_planes(c, q, &qf, li)?;
                let mq = Moe { gu: pg, dn: pd, ..m };
                // the experts' injection, the experts, their connection: dh is then at the mid state
                c.launch(qf.inject_bwd_y, g1(n * hsz), 256, 0, kargs!(dh, b2.inj, dy, n_l, hsz_i, hc_i))?;
                c.launch(qf.inject_bwd_z, ((n * hc) as u32, 1), 256, 0, kargs!(dh, ym, b2.inj, dz, hsz_i, hc_i, k_inv))?;
                moe_bwd_bands(c, s, &f, &qf, &mq, l, rs, both, dy, dx, dgl, &bands, &d, amode)?;
                prof.mark(c, "bwd.moe");
                hc_bwd(c, s, &qf, &l.mlp_hc, hm, &b2, dx, Some(dz), dh, &d, amode)?;
                prof.mark(c, "bwd.hc");
                // the attention's injection, the branch, its connection: dh is then at the layer's input
                c.launch(qf.inject_bwd_y, g1(n * hsz), 256, 0, kargs!(dh, b1.inj, dy, n_l, hsz_i, hc_i))?;
                c.launch(qf.inject_bwd_z, ((n * hc) as u32, 1), 256, 0, kargs!(dh, ya, b1.inj, dz, hsz_i, hc_i, k_inv))?;
                match &l.attn {
                    BkAttn::Full(fa) => {
                        let mk = match mask {
                            Some(mk) => mk,
                            None => qsa_fwd(c, s, &f, &qf, &rk, fa, l.ix.as_ref().expect("checked in the forward"), b1.x, yq, n, hsz, st.eps)?,
                        };
                        qsa_bwd(c, s, &f, &qf, &rk, fa, &mk, dy, dx, n, hsz, st.eps)?;
                    }
                    BkAttn::Gdn(g, w) => gdn_bwd_dev(c, s, &f, g, w, b1.x, dy, dx, 1, n, hsz, None)?,
                }
                prof.mark(c, if matches!(l.attn, BkAttn::Full(_)) { "bwd.full" } else { "bwd.gdn" });
                hc_bwd(c, s, &qf, &l.attn_hc, hin, &b1, dx, Some(dz), dh, &d, amode)?;
                if let Some(kp) = ck.as_mut() {
                    kp.done(c, li)?;
                }
                prof.mark(c, "bwd.hc");
                // dh is at the state the n-gram addend went into
                if ple_grad
                    && let Some((pl, p)) = &st.ple
                    && *pl == li
                {
                    dple = ple_gain_bwd(c, s, &qf, p, ph, dh, &d, amode)?;
                    prof.mark(c, "bwd.ple");
                }
            }
        }
        let all = dtoh(c, dg, nl * e1 * inter)?;
        c.sync()?;
        dgain = all.chunks_exact(e1 * inter).map(<[f32]>::to_vec).collect();
        prof.mark(c, "readback");
    }
    q.ck = ck;
    Ok(Q4Out { nll: nl_v, argmax: am.into_iter().map(|a| a as u32).collect(), dgain, dple })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a product per expert costs: 257 products of `rows` token rows against an expert's gate/up plane
    /// (the real model's 1024 × 2048), a call each, against one product over all the rows.
    #[test]
    #[ignore]
    fn expert_product_call_cost() {
        let Some(c) = ctx() else { return };
        let _g = c.st.lock().unwrap();
        c.current().unwrap();
        let (hsz, m, e1) = (2048usize, 1024usize, 257usize);
        for mode in [Gemm::F32, Gemm::Bf16] {
            let es = if mode == Gemm::Bf16 { 2 } else { 4 };
            let w = Buf::new(8 * m * hsz * es).unwrap();
            unsafe {
                for rows in [4usize, 16, 64, 256] {
                    let x = Buf::new(e1 * rows * hsz * es).unwrap();
                    let y = Buf::new(e1 * rows * m * 4).unwrap();
                    let run = |per_expert: bool| {
                        let t0 = std::time::Instant::now();
                        for _ in 0..4 {
                            if per_expert {
                                for e in 0..e1 {
                                    let we = w.ptr + ((e % 8) * m * hsz * es) as u64;
                                    c.gemm(true, false, m, rows, hsz, 1.0, we, hsz, x.ptr + (e * rows * hsz * es) as u64, hsz, 0.0, y.ptr + (e * rows * m * 4) as u64, m, mode).unwrap();
                                }
                            } else {
                                c.gemm(true, false, m, e1 * rows, hsz, 1.0, w.ptr, hsz, x.ptr, hsz, 0.0, y.ptr, m, mode).unwrap();
                            }
                        }
                        c.sync().unwrap();
                        t0.elapsed().as_secs_f64() / 4.0 * 1e3
                    };
                    let _ = run(true);
                    let (a, b) = (run(true), run(false));
                    eprintln!("{} rows {rows:3}: {e1} calls {a:7.2} ms ({:.1} us a call), one product {b:7.2} ms", if es == 2 { "bf16" } else { "f32" }, a * 1e3 / e1 as f64);
                }
            }
        }
    }
}
